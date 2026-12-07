//
// NVDisplayAndMemory.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <string.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>

#include "NVGeForce/NVDisplayAndMemory.hpp"
#include "NVGeForce/NVAccelerator.hpp"

// Verified base object layouts for IOAccelMemoryMap, IOAccelMemory, and IOAccelResource2.
static constexpr size_t kAccelMemMapFlagsByte1Off = 0x11;
static constexpr size_t kAccelMemMapMemoryOff     = 0x18;
static constexpr size_t kAccelMemMapAlignOff      = 0x80;
static constexpr size_t kAccelMemMapTaskOff       = 0x90;
static constexpr size_t kAccelMemMapGpuVaOff      = 0x98;
static constexpr size_t kAccelResMemoryOff        = 0x88;
static constexpr size_t kAccelMemGetPhysSegSlot   = 0x158 / sizeof(void *);

using AccelMemGetPhysSegFn = uint64_t (*)(const void *memObj, uint64_t offset, uint64_t *outLen);

static bool extractPagesFromAccelMemory(
    const IOAccelMemory *memObj, uint64_t totalBytes,
    uint64_t **outPages, uint32_t *outPageCount)
{
    if (memObj == nullptr || totalBytes == 0 || outPages == nullptr || outPageCount == nullptr) {
        return false;
    }
    *outPages     = nullptr;
    *outPageCount = 0;

    const uint64_t alignedBytes = (totalBytes + 4095ULL) & ~4095ULL;
    const uint64_t pageCount64  = alignedBytes >> 12;
    if (pageCount64 == 0 || pageCount64 > (256ULL * 1024ULL)) {
        return false;
    }
    const uint32_t pageCount = static_cast<uint32_t>(pageCount64);

    auto *pages = static_cast<uint64_t *>(IOMallocZero(sizeof(uint64_t) * pageCount));
    if (pages == nullptr) {
        return false;
    }

    auto *vtable = *reinterpret_cast<void *const *const *>(memObj);
    auto getPhysSeg = reinterpret_cast<AccelMemGetPhysSegFn>(vtable[kAccelMemGetPhysSegSlot]);
    if (getPhysSeg == nullptr) {
        IOFree(pages, sizeof(uint64_t) * pageCount);
        return false;
    }

    uint64_t offset = 0;
    uint32_t idx    = 0;
    while (idx < pageCount) {
        uint64_t segLen = 0;
        const uint64_t segPhys = getPhysSeg(memObj, offset, &segLen);
        if (segPhys == 0 || segLen < 4096ULL) {
            IOFree(pages, sizeof(uint64_t) * pageCount);
            return false;
        }
        uint64_t segPages = segLen >> 12;
        if (segPages == 0) {
            segPages = 1;
        }
        for (uint64_t p = 0; p < segPages && idx < pageCount; ++p) {
            pages[idx++] = (segPhys & ~4095ULL) + (p << 12);
            offset += 4096ULL;
        }
    }

    *outPages     = pages;
    *outPageCount = pageCount;
    return true;
}

OSDefineMetaClassAndStructors(NVDisplayMachine, super)

NVDisplayMachine *NVDisplayMachine::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    // IOAcceleratorFamily2 calls init() on objects returned by new* factories.
    auto *dm = OSTypeAlloc(NVDisplayMachine);
    if (dm == nullptr) {
        return nullptr;
    }
    dm->_accel = accel;
    return dm;
}

void NVDisplayMachine::free() {
    _accel = nullptr;
    super::free();
}

void NVDisplayMachine::displayModeWillChange() {}
void NVDisplayMachine::displayModeDidChange() {}

OSDefineMetaClassAndStructors(NVDisplayPipe, super)

NVDisplayPipe *NVDisplayPipe::withAccelerator(NVAccelerator *accel, IOFramebuffer *fb, uint32_t pipeIndex) {
    if (accel == nullptr) {
        return nullptr;
    }
    auto *pipe = OSTypeAlloc(NVDisplayPipe);
    if (pipe == nullptr) {
        return nullptr;
    }
    if (!pipe->OSObject::init()) {
        pipe->release();
        return nullptr;
    }
    pipe->_accel     = accel;
    pipe->_fb        = fb;
    pipe->_pipeIndex = pipeIndex;
    return pipe;
}

void NVDisplayPipe::free() {
    _accel = nullptr;
    _fb    = nullptr;
    super::free();
}

bool NVDisplayPipe::initFramebufferResource(unsigned int width, IOAccelResource2 *res) {
    return super::initFramebufferResource(width, res);
}

IOReturn NVDisplayPipe::executeTransaction(IOAccelDisplayPipeTransaction2 *txn, bool commit) {
    if (txn == nullptr) {
        return kIOReturnBadArgument;
    }
    if (_accel == nullptr || _accel->getRmAdapter() == nullptr) {
        return kIOReturnNotReady;
    }

    NVRMDisplayFlipRequest req = {};
    req.headIndex   = _pipeIndex;
    req.pixelFormat = 0;
    req.flags       = commit ? 1U : 0U;
    if ((txn->getTransactionOptions() & 0x2U) != 0) {
        req.flags |= 2U;
    }

    uint64_t *physPages = nullptr;
    uint32_t  pageCount = 0;

    IOAccelResource2 *planeRes = txn->getPlaneResource(0, 0);
    if (planeRes != nullptr) {
        auto *nvRes = OSDynamicCast(NVResource, planeRes);
        if (nvRes != nullptr) {
            req.width    = nvRes->getWidth();
            req.height   = nvRes->getHeight();
            req.pitch    = nvRes->getPitch();
            req.rmMemory = nvRes->getRmMemory();
            if (nvRes->extractPhysicalPages(&physPages, &pageCount)) {
                req.pagePhysAddrs = physPages;
                req.pageCount     = pageCount;
            }
        }
    }

    const IOReturn rc = nvrm_kpi_display_flip(_accel->getRmAdapter(), &req);
    if (physPages != nullptr && pageCount > 0) {
        IOFree(physPages, sizeof(uint64_t) * pageCount);
    }

    // If NVKMS display head is not yet active (headless or console fallback), avoid failing WindowServer.
    if (rc == kIOReturnNotReady) {
        return kIOReturnSuccess;
    }
    return rc;
}

IOReturn NVDisplayPipe::validateTransaction(IOAccelDisplayPipeTransaction2 *txn) {
    return executeTransaction(txn, false);
}

IOReturn NVDisplayPipe::performTransaction(IOAccelDisplayPipeTransaction2 *txn) {
    const IOReturn rc = executeTransaction(txn, true);
    if (rc == kIOReturnSuccess) {
        completeTransaction(txn);
    }
    return rc;
}

bool NVDisplayPipe::isTransactionComplete(IOAccelDisplayPipeTransaction2 *txn) {
    (void)txn;
    if (_accel == nullptr || _accel->getRmAdapter() == nullptr) {
        return true;
    }
    return !nvrm_kpi_display_is_flip_pending(_accel->getRmAdapter(), _pipeIndex);
}

IOReturn NVDisplayPipe::submitTransaction(IOAccelDisplayPipeTransaction2 *txn) {
    return performTransaction(txn);
}

OSDefineMetaClassAndStructors(NVShared, super)

NVShared *NVShared::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    auto *s = OSTypeAlloc(NVShared);
    if (s == nullptr) {
        return nullptr;
    }
    s->_accel = accel;
    return s;
}

void NVShared::free() {
    _accel = nullptr;
    super::free();
}

OSDefineMetaClassAndStructors(NVTask, super)

NVTask *NVTask::withAccelerator(NVAccelerator *accel, bool isKernel) {
    if (accel == nullptr) {
        return nullptr;
    }
    auto *t = OSTypeAlloc(NVTask);
    if (t == nullptr) {
        return nullptr;
    }
    if (!t->OSObject::init()) {
        t->release();
        return nullptr;
    }
    t->_vaLock = IOLockAlloc();
    if (t->_vaLock == nullptr) {
        t->release();
        return nullptr;
    }
    t->_accel        = accel;
    t->_isKernelTask = isKernel;

    if (!isKernel && accel->getRmAdapter() != nullptr) {
        if (nvrm_kpi_vaspace_alloc(accel->getRmAdapter(), 0, 0, &t->_rmVaspace) != kIOReturnSuccess) {
            t->_rmVaspace = nullptr;
        } else if (accel->getStampRmMemory() != nullptr && accel->getStampMemSize() > 0) {
            uint64_t mappedVa = 0;
            if (nvrm_kpi_map_gpu_va(
                    accel->getRmAdapter(),
                    t->_rmVaspace,
                    accel->getStampRmMemory(),
                    0,
                    0,
                    accel->getStampMemSize(),
                    0,
                    &mappedVa) == kIOReturnSuccess) {
                t->_stampGpuVa = mappedVa;
            }
        }
    }
    return t;
}

void NVTask::free() {
    if (_rmVaspace != nullptr && _accel != nullptr && _accel->getRmAdapter() != nullptr) {
        if (_stampGpuVa != 0 && _accel->getStampRmMemory() != nullptr) {
            nvrm_kpi_unmap_gpu_va(_accel->getRmAdapter(), _rmVaspace, _accel->getStampRmMemory(), _stampGpuVa);
            _stampGpuVa = 0;
        }
        nvrm_kpi_vaspace_free(_accel->getRmAdapter(), _rmVaspace);
        _rmVaspace = nullptr;
    }
    if (_vaLock != nullptr) {
        IOLockLock(_vaLock);
        NVVaFreeNode *cur = _freeHead;
        _freeHead = nullptr;
        IOLockUnlock(_vaLock);
        while (cur != nullptr) {
            NVVaFreeNode *next = cur->next;
            IOFree(cur, sizeof(NVVaFreeNode));
            cur = next;
        }
        IOLockFree(_vaLock);
        _vaLock = nullptr;
    }
    _accel = nullptr;
    super::free();
}

uint64_t NVTask::allocGpuVaRange(uint64_t sizeBytes, uint64_t alignBytes) {
    if (_vaLock == nullptr || sizeBytes == 0) {
        return 0;
    }
    const uint64_t align       = (alignBytes >= 4096ULL) ? alignBytes : 65536ULL;
    const uint64_t alignedSize = (sizeBytes + 4095ULL) & ~4095ULL;

    IOLockLock(_vaLock);

    NVVaFreeNode **pp = &_freeHead;
    while (*pp != nullptr) {
        NVVaFreeNode *node = *pp;
        const uint64_t alignedBase = (node->base + (align - 1ULL)) & ~(align - 1ULL);
        const uint64_t prefix      = alignedBase - node->base;
        if (alignedBase >= node->base && node->size >= prefix && (node->size - prefix) >= alignedSize) {
            const uint64_t suffix = (node->size - prefix) - alignedSize;
            if (prefix == 0 && suffix == 0) {
                *pp = node->next;
                IOFree(node, sizeof(NVVaFreeNode));
            } else if (prefix == 0) {
                node->base += alignedSize;
                node->size  = suffix;
            } else if (suffix == 0) {
                node->size  = prefix;
            } else {
                auto *tail = static_cast<NVVaFreeNode *>(IOMallocZero(sizeof(NVVaFreeNode)));
                if (tail != nullptr) {
                    tail->base = alignedBase + alignedSize;
                    tail->size = suffix;
                    tail->next = node->next;
                    node->size = prefix;
                    node->next = tail;
                } else {
                    pp = &node->next;
                    continue;
                }
            }
            IOLockUnlock(_vaLock);
            return alignedBase;
        }
        pp = &node->next;
    }

    const uint64_t base = (_nextGpuVa + (align - 1ULL)) & ~(align - 1ULL);
    if (base < _nextGpuVa || base + alignedSize < base || base + alignedSize > kGpuVaLimit) {
        IOLockUnlock(_vaLock);
        return 0;
    }
    _nextGpuVa = base + alignedSize;
    IOLockUnlock(_vaLock);
    return base;
}

void NVTask::freeGpuVaRange(uint64_t base, uint64_t sizeBytes) {
    if (_vaLock == nullptr || base < kGpuVaStart || sizeBytes == 0) {
        return;
    }
    const uint64_t alignedSize = (sizeBytes + 4095ULL) & ~4095ULL;
    auto *node = static_cast<NVVaFreeNode *>(IOMallocZero(sizeof(NVVaFreeNode)));
    if (node == nullptr) {
        return;
    }
    node->base = base;
    node->size = alignedSize;

    IOLockLock(_vaLock);
    NVVaFreeNode **pp = &_freeHead;
    while (*pp != nullptr && (*pp)->base < base) {
        pp = &(*pp)->next;
    }
    node->next = *pp;
    *pp        = node;

    // Coalesce adjacent free ranges to bound list length.
    NVVaFreeNode *cur = _freeHead;
    while (cur != nullptr && cur->next != nullptr) {
        if (cur->base + cur->size == cur->next->base) {
            NVVaFreeNode *merged = cur->next;
            cur->size += merged->size;
            cur->next  = merged->next;
            IOFree(merged, sizeof(NVVaFreeNode));
        } else {
            cur = cur->next;
        }
    }
    IOLockUnlock(_vaLock);
}

uint64_t NVTask::allocate(const IOAccelMemoryMap *map) {
    if (map == nullptr) {
        return 0;
    }
    const auto *raw = reinterpret_cast<const uint8_t *>(map);

    // Fixed-address reservation sets bit 0x40 in flags byte +0x11 with requested VA at +0x98.
    if ((raw[kAccelMemMapFlagsByte1Off] & 0x40U) != 0) {
        return *reinterpret_cast<const uint64_t *>(raw + kAccelMemMapGpuVaOff);
    }

    const uint64_t length = map->getLength();
    const uint64_t align  = *reinterpret_cast<const uint64_t *>(raw + kAccelMemMapAlignOff);
    if (length == 0) {
        return 0;
    }
    return allocGpuVaRange(length, align);
}

void NVTask::deallocate(const IOAccelMemoryMap *map, unsigned long long gpuVa) {
    if (map == nullptr || gpuVa == 0) {
        return;
    }
    const uint64_t length = map->getLength();
    if (length != 0) {
        freeGpuVaRange(gpuVa, length);
    }
}

OSDefineMetaClassAndStructors(NVResource, super)

NVResource *NVResource::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    auto *r = OSTypeAlloc(NVResource);
    if (r == nullptr) {
        return nullptr;
    }
    r->_accel = accel;
    return r;
}

void NVResource::free() {
    OSSafeReleaseNULL(_apertureDesc);
    if (_rmMem != nullptr && _accel != nullptr && _accel->getRmAdapter() != nullptr) {
        nvrm_kpi_free_memory(_accel->getRmAdapter(), _rmMem);
        _rmMem = nullptr;
    }
    _accel = nullptr;
    super::free();
}

IOReturn NVResource::allocVramBacking(
    uint64_t sizeBytes, uint32_t width, uint32_t height, uint32_t pitch)
{
    if (_accel == nullptr || _accel->getRmAdapter() == nullptr || sizeBytes == 0) {
        return kIOReturnBadArgument;
    }
    if (_rmMem != nullptr) {
        nvrm_kpi_free_memory(_accel->getRmAdapter(), _rmMem);
        _rmMem = nullptr;
        memset(&_rmMemDesc, 0, sizeof(_rmMemDesc));
    }

    const IOReturn rc = nvrm_kpi_alloc_memory(
        _accel->getRmAdapter(), sizeBytes,
        NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_WRITE_COMB,
        &_rmMem, &_rmMemDesc);
    if (rc == kIOReturnSuccess) {
        _width  = width;
        _height = height;
        _pitch  = pitch;
    }
    return rc;
}

bool NVResource::extractPhysicalPages(uint64_t **outPages, uint32_t *outPageCount) const {
    const auto *raw = reinterpret_cast<const uint8_t *>(this);
    const auto *memObj = *reinterpret_cast<const IOAccelMemory *const *>(raw + kAccelResMemoryOff);
    uint64_t bytes = _rmMemDesc.sizeBytes;
    if (bytes == 0 && _pitch != 0 && _height != 0) {
        bytes = static_cast<uint64_t>(_pitch) * static_cast<uint64_t>(_height);
    }
    if (memObj == nullptr || bytes == 0) {
        return false;
    }
    return extractPagesFromAccelMemory(memObj, bytes, outPages, outPageCount);
}

void NVResource::rebuildPagingBuffer() {}

uint64_t NVResource::getLevelOffset(unsigned char face, unsigned char level, int *outPitch) {
    (void)face;
    (void)level;
    if (outPitch != nullptr) {
        *outPitch = static_cast<int>(_pitch);
    }
    return 0;
}

uint64_t NVResource::getBackingLevelOffset(unsigned char face, unsigned char level, int *outPitch) {
    return getLevelOffset(face, level, outPitch);
}

void NVResource::calculateIOSurfaceDeviceCacheVRAMBytes(
    unsigned long long *outVram, unsigned long long *outCache)
{
    if (outVram != nullptr)  *outVram  = _rmMemDesc.sizeBytes;
    if (outCache != nullptr) *outCache = 0;
}

IOReturn NVResource::addToAperture() {
    if (_apertureDesc != nullptr || _accel == nullptr || _rmMem == nullptr || _rmMemDesc.sizeBytes == 0) {
        return kIOReturnSuccess;
    }
    const NVRMGpuInfo &info = _accel->getGpuInfo();
    if (info.bar1PhysAddr == 0 || _rmMemDesc.physOrDmaAddr + _rmMemDesc.sizeBytes > info.bar1Length) {
        return kIOReturnSuccess;
    }
    _apertureDesc = IOMemoryDescriptor::withPhysicalAddress(
        static_cast<IOPhysicalAddress>(info.bar1PhysAddr + _rmMemDesc.physOrDmaAddr),
        static_cast<IOByteCount>(_rmMemDesc.sizeBytes),
        kIODirectionInOut);
    return (_apertureDesc != nullptr) ? kIOReturnSuccess : kIOReturnNoMemory;
}

void NVResource::removeFromAperture() {
    OSSafeReleaseNULL(_apertureDesc);
}

IOMemoryDescriptor *NVResource::getApertureMemoryDescriptor(unsigned long long *outOffset) {
    if (outOffset != nullptr) {
        *outOffset = 0;
    }
    if (_apertureDesc != nullptr) {
        _apertureDesc->retain();
    }
    return _apertureDesc;
}

OSDefineMetaClassAndStructors(NVSysMemory, super)

NVSysMemory *NVSysMemory::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    // IOAcceleratorFamily2 calls init(IOGraphicsAccelerator2*) on the returned object.
    auto *m = OSTypeAlloc(NVSysMemory);
    if (m == nullptr) {
        return nullptr;
    }
    m->_accel = accel;
    return m;
}

void NVSysMemory::free() {
    _accel = nullptr;
    super::free();
}

OSDefineMetaClassAndStructors(NVVidMemory, super)

NVVidMemory *NVVidMemory::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    // IOAcceleratorFamily2 calls init(accel, shared, res, size, priv) on the returned object.
    auto *m = OSTypeAlloc(NVVidMemory);
    if (m == nullptr) {
        return nullptr;
    }
    m->_accel = accel;
    return m;
}

void NVVidMemory::free() {
    deallocPhysical();
    _accel = nullptr;
    super::free();
}

bool NVVidMemory::allocPhysical() {
    if (_rmMem != nullptr) {
        return true;
    }
    if (_accel == nullptr || _accel->getRmAdapter() == nullptr) {
        return false;
    }
    const uint64_t len = getLength();
    if (len == 0) {
        return false;
    }
    const IOReturn rc = nvrm_kpi_alloc_memory(
        _accel->getRmAdapter(), len,
        NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_WRITE_COMB,
        &_rmMem, &_rmMemDesc);
    if (rc != kIOReturnSuccess || _rmMem == nullptr) {
        _rmMem = nullptr;
        memset(&_rmMemDesc, 0, sizeof(_rmMemDesc));
        return false;
    }
    return true;
}

void NVVidMemory::deallocPhysical() {
    if (_rmMem != nullptr && _accel != nullptr && _accel->getRmAdapter() != nullptr) {
        nvrm_kpi_free_memory(_accel->getRmAdapter(), _rmMem);
    }
    _rmMem = nullptr;
    memset(&_rmMemDesc, 0, sizeof(_rmMemDesc));
}

uint64_t NVVidMemory::getPhysicalSegment(unsigned long long offset, unsigned long long *outLen) {
    if (_rmMem == nullptr || offset >= _rmMemDesc.sizeBytes) {
        if (outLen != nullptr) {
            *outLen = 0;
        }
        return 0;
    }
    if (outLen != nullptr) {
        *outLen = _rmMemDesc.sizeBytes - offset;
    }
    if (_accel != nullptr) {
        const NVRMGpuInfo &info = _accel->getGpuInfo();
        if (info.bar1PhysAddr != 0 && _rmMemDesc.physOrDmaAddr + offset < info.bar1Length) {
            return info.bar1PhysAddr + _rmMemDesc.physOrDmaAddr + offset;
        }
    }
    return _rmMemDesc.physOrDmaAddr + offset;
}

OSDefineMetaClassAndStructors(NVMemoryMap, super)

NVMemoryMap *NVMemoryMap::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    auto *m = OSTypeAlloc(NVMemoryMap);
    if (m == nullptr) {
        return nullptr;
    }
    m->_accel = accel;
    return m;
}

void NVMemoryMap::free() {
    releaseFromGPUPageTable();
    _accel = nullptr;
    super::free();
}

bool NVMemoryMap::commitIntoGPUPageTable() {
    if (_accel == nullptr || _accel->getRmAdapter() == nullptr) {
        return false;
    }

    releaseFromGPUPageTable();

    const uint64_t gpuVa  = getGPUVirtualAddress();
    const uint64_t length = getLength();
    if (gpuVa == 0 || length == 0) {
        return false;
    }

    const auto *raw = reinterpret_cast<const uint8_t *>(this);
    const auto *memObj  = *reinterpret_cast<const IOAccelMemory *const *>(raw + kAccelMemMapMemoryOff);
    auto       *taskObj = *reinterpret_cast<IOAccelTask *const *>(raw + kAccelMemMapTaskOff);

    auto *nvTask = OSDynamicCast(NVTask, taskObj);
    NVRMVASpaceHandle *vas = (nvTask != nullptr) ? nvTask->getRmVASpace() : nullptr;

    // VidMemory already owns an RM VIDMEM allocation; map it directly without host page import.
    const auto *vidMem = OSDynamicCast(NVVidMemory, const_cast<IOAccelMemory *>(memObj));
    if (vidMem != nullptr && vidMem->getRmMemory() != nullptr) {
        uint64_t mappedVa = 0;
        const IOReturn mapRc = nvrm_kpi_map_gpu_va(
            _accel->getRmAdapter(), vas, vidMem->getRmMemory(), gpuVa, 0, length, 0, &mappedVa);
        if (mapRc != kIOReturnSuccess || mappedVa == 0) {
            return false;
        }
        _rmMem        = nullptr;
        _boundVidMem  = vidMem->getRmMemory();
        _boundVaspace = vas;
        _mappedGpuVa  = mappedVa;
        return true;
    }

    uint64_t *physPages = nullptr;
    uint32_t  pageCount = 0;
    if (!extractPagesFromAccelMemory(memObj, length, &physPages, &pageCount)) {
        return false;
    }

    NVRMMemoryHandle *rmMem = nullptr;
    const IOReturn importRc = nvrm_kpi_import_phys_memory(
        _accel->getRmAdapter(), physPages, pageCount,
        NVRM_MEM_FLAG_SYSMEM | NVRM_MEM_FLAG_CACHED | NVRM_MEM_FLAG_GPU_CACHED,
        &rmMem);
    IOFree(physPages, sizeof(uint64_t) * pageCount);
    if (importRc != kIOReturnSuccess || rmMem == nullptr) {
        return false;
    }

    uint64_t mappedVa = 0;
    const IOReturn mapRc = nvrm_kpi_map_gpu_va(
        _accel->getRmAdapter(), vas, rmMem, gpuVa, 0,
        static_cast<uint64_t>(pageCount) << 12, 0, &mappedVa);
    if (mapRc != kIOReturnSuccess || mappedVa == 0) {
        nvrm_kpi_free_memory(_accel->getRmAdapter(), rmMem);
        return false;
    }

    _rmMem        = rmMem;
    _boundVidMem  = nullptr;
    _boundVaspace = vas;
    _mappedGpuVa  = mappedVa;
    return true;
}

void NVMemoryMap::releaseFromGPUPageTable() {
    if (_accel != nullptr && _accel->getRmAdapter() != nullptr) {
        NVRMMemoryHandle *mappedHandle = (_rmMem != nullptr) ? _rmMem : _boundVidMem;
        if (mappedHandle != nullptr && _mappedGpuVa != 0) {
            nvrm_kpi_unmap_gpu_va(_accel->getRmAdapter(), _boundVaspace, mappedHandle, _mappedGpuVa);
        }
        if (_rmMem != nullptr) {
            nvrm_kpi_free_memory(_accel->getRmAdapter(), _rmMem);
        }
    }
    _rmMem        = nullptr;
    _boundVidMem  = nullptr;
    _boundVaspace = nullptr;
    _mappedGpuVa  = 0;
}

void NVMemoryMap::updateGPUPageTable() {
    commitIntoGPUPageTable();
}

OSDefineMetaClassAndStructors(NVVideoContext, super)

NVVideoContext *NVVideoContext::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    auto *vc = OSTypeAlloc(NVVideoContext);
    if (vc == nullptr) {
        return nullptr;
    }
    vc->_accel = accel;
    return vc;
}

void NVVideoContext::free() {
    _accel = nullptr;
    super::free();
}
