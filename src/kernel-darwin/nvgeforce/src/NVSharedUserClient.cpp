//
// NVSharedUserClient.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//
// Lock-safe, O(1) NVK virtual-memory & device-info user client over IOAccelSharedUserClient2.
//
// INVARIANT:
//   NVSharedUserClient::externalMethod() (selectors >= 0x100) and teardownVmState() NEVER call
//   into IOAcceleratorFamily2 (no lookupResource, no prepare/complete, no wire, no eviction) and
//   NEVER take acceleratorLock. Resource pinning & RM handle registration happen exclusively inside
//   NVResource::allocMemory() / NVResource::sharedRelease() under IOAcceleratorFamily2's own
//   acceleratorLock, publishing into NVShared's leaf-locked O(1) registry.
//

#include <stdint.h>
#include <string.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>

#include "NVGeForce/NVSharedUserClient.hpp"
#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVDisplayAndMemory.hpp"

OSDefineMetaClassAndStructors(NVSharedUserClient, super);

static constexpr size_t kAccelSharedUcSharedOff = 0x100U;
static constexpr size_t kAccelSharedGpuTaskOff = 0x88U;

static inline IOAccelShared2 *accelSharedUcShared(const IOAccelSharedUserClient2 *uc) {
    return *reinterpret_cast<IOAccelShared2 *const *>(reinterpret_cast<const uint8_t *>(uc) + kAccelSharedUcSharedOff);
}

static inline IOAccelTask *accelSharedGpuTask(const IOAccelShared2 *shared) {
    return *reinterpret_cast<IOAccelTask *const *>(reinterpret_cast<const uint8_t *>(shared) + kAccelSharedGpuTaskOff);
}

NVSharedUserClient *NVSharedUserClient::withAccelerator(NVAccelerator *accel) {
    if (!accel) {
        return nullptr;
    }
    auto *uc = OSTypeAlloc(NVSharedUserClient);
    if (!uc) {
        return nullptr;
    }
    uc->_accel = accel;
    return uc;
}

bool NVSharedUserClient::start(IOService *provider) {
    if (!super::start(provider)) {
        return false;
    }
    if (!_accel) {
        _accel = OSDynamicCast(NVAccelerator, provider);
    }
    if (!_vmLock) {
        _vmLock = IOLockAlloc();
        if (!_vmLock) {
            super::stop(provider);
            return false;
        }
    }
    __atomic_store_n(&_active, 1U, __ATOMIC_RELEASE);
    return true;
}

bool NVSharedUserClient::ensureClientBoundLocked() {
    if (__atomic_load_n(&_active, __ATOMIC_ACQUIRE) == 0U || !_accel) {
        return false;
    }
    if (!_nvShared) {
        _nvShared = OSDynamicCast(NVShared, accelSharedUcShared(this));
    }
    if (_nvShared && !_nvTask) {
        _nvTask = OSDynamicCast(NVTask, accelSharedGpuTask(_nvShared));
    }
    return (_nvShared != nullptr && _nvTask != nullptr && _nvTask->getRmVASpace() != nullptr);
}

NVSharedUserClient::VaNode *NVSharedUserClient::findVaNodeLocked(uint32_t handleId) {
    const uint32_t bucket = handleId & (kVaBuckets - 1U);
    for (VaNode *cur = _vaBuckets[bucket]; cur; cur = cur->next) {
        if (cur->handleId == handleId) {
            return cur;
        }
    }
    return nullptr;
}

NVSharedUserClient::VaNode *NVSharedUserClient::removeVaNodeLocked(uint32_t handleId) {
    const uint32_t bucket = handleId & (kVaBuckets - 1U);
    VaNode **pp = &_vaBuckets[bucket];
    while (*pp) {
        if ((*pp)->handleId == handleId) {
            VaNode *found = *pp;
            *pp = found->next;
            found->next = nullptr;
            if (_vaCount > 0) {
                --_vaCount;
            }
            return found;
        }
        pp = &(*pp)->next;
    }
    return nullptr;
}

void NVSharedUserClient::teardownVmState() {
    if (!_vmLock) {
        return;
    }
    __atomic_store_n(&_active, 0U, __ATOMIC_RELEASE);

    // Detach all VA nodes under _vmLock and release _vmLock immediately so channel draining
    // and RM unmaps never contend with _vmLock or touch IOAcceleratorFamily2 state.
    VaNode *drainedHead = nullptr;
    uint32_t drainedCount = 0;

    IOLockLock(_vmLock);
    for (uint32_t b = 0; b < kVaBuckets; ++b) {
        VaNode *cur = _vaBuckets[b];
        _vaBuckets[b] = nullptr;
        while (cur) {
            VaNode *next = cur->next;
            cur->next = drainedHead;
            drainedHead = cur;
            ++drainedCount;
            cur = next;
        }
    }
    _vaCount = 0;
    NVTask *task = _nvTask;
    if (task) {
        task->retain();
    }
    _nvShared = nullptr;
    _nvTask = nullptr;
    IOLockUnlock(_vmLock);

    if (drainedCount == 0 && !drainedHead) {
        OSSafeReleaseNULL(task);
        return;
    }

    // Drain this client's GPU channels first so hardware never reads unmapped page tables.
    if (task) {
        task->waitIdleChannels();
    }

    NVRMOpenAdapter *adapter = _accel ? _accel->getRmAdapter() : nullptr;
    NVRMVASpaceHandle *rmVas = task ? task->getRmVASpace() : nullptr;

    VaNode *cur = drainedHead;
    while (cur) {
        VaNode *next = cur->next;
        if (cur->rmRange && adapter) {
            nvrm_kpi_vaspace_free_va(adapter, rmVas, cur->rmRange);
            cur->rmRange = nullptr;
        }
        if (task && cur->gpuVa && cur->sizeBytes) {
            task->freeNvkVaRange(cur->gpuVa, cur->sizeBytes, (cur->flags & NV_KABI_VA_FLAG_REPLAY) != 0);
        }
        IOFree(cur, sizeof(VaNode));
        cur = next;
    }

    OSSafeReleaseNULL(task);
}

void NVSharedUserClient::sharedStop() {
    // sharedStop() runs under IOAcceleratorFamily2's acceleratorLock; never touch _vmLock here.
    __atomic_store_n(&_active, 0U, __ATOMIC_RELEASE);
    super::sharedStop();
}

IOReturn NVSharedUserClient::clientClose(void) {
    __atomic_store_n(&_active, 0U, __ATOMIC_RELEASE);
    if (_accel && !_accel->isAcceleratorLockedByCurrentThread()) {
        // Wait briefly for any in-flight NVK externalMethod to finish before draining VA mappings,
        // so all explicit GPU VAs are unmapped before super::clientClose() releases IOAccelShared2.
        for (uint32_t spins = 0; spins < 500U && __atomic_load_n(&_inFlightOps, __ATOMIC_ACQUIRE) != 0U; ++spins) {
            IOSleep(1);
        }
        if (__atomic_load_n(&_inFlightOps, __ATOMIC_ACQUIRE) == 0U) {
            teardownVmState();
        }
    }
    return super::clientClose();
}

void NVSharedUserClient::stop(IOService *provider) {
    __atomic_store_n(&_active, 0U, __ATOMIC_RELEASE);
    super::stop(provider);
}

void NVSharedUserClient::free() {
    teardownVmState();
    if (_vmLock) {
        IOLockFree(_vmLock);
        _vmLock = nullptr;
    }
    _accel = nullptr;
    super::free();
}

IOReturn NVSharedUserClient::handleGetDeviceInfo(IOExternalMethodArguments *args) {
    if (!args || !args->structureOutput || args->structureOutputSize < sizeof(NVKernelDeviceInfoOut)) {
        return kIOReturnBadArgument;
    }
    const NVRMGpuInfo &gi = _accel->getGpuInfo();
    NVKernelDeviceInfoOut out {};
    out.abiVersion = NV_KERNEL_DARWIN_ABI_VERSION;
    out.kpiVersion = gi.kpiVersion;
    out.gpuIndex = gi.gpuIndex;
    out.gpuId = gi.gpuId;
    out.pciVendorId = gi.pciVendorId;
    out.pciDeviceId = gi.pciDeviceId;
    out.pciSubVendorId = gi.pciSubVendorId;
    out.pciSubDeviceId = gi.pciSubDeviceId;
    out.pciDomain = gi.pciDomain;
    out.pciBus = gi.pciBus;
    out.pciDevice = gi.pciDevice;
    out.pciFunction = gi.pciFunction;
    out.pciRevisionId = 0;
    out.pmcBoot0 = gi.pmcBoot0;
    out.arch = static_cast<uint32_t>(gi.arch);
    out.chipset = gi.chipset;
    out.smVersion = gi.smVersion;
    out.extendedBaseSupported = gi.extendedBaseSupported;
    out.compressionSupported = gi.compressionSupported;
    out.asyncComputeSupported = gi.asyncComputeSupported;
    out.nvdecEngineCount = gi.nvdecEngineCount;
    out.nvencEngineCount = gi.nvencEngineCount;
    out.gpcCount = gi.gpcCount;
    out.tpcCount = gi.tpcCount;
    out.rtCoreCount = gi.rtCoreCount;
    out.rtCoreCountValid = gi.rtCoreCountValid;
    out.clsGpfifo = gi.classes.clsGpfifo;
    out.clsEng3D = gi.classes.clsEng3D;
    out.clsCompute = gi.classes.clsCompute;
    out.clsCopy = gi.classes.clsCopy;
    out.clsEng2D = gi.classes.clsEng2D;
    out.clsM2mf = gi.classes.clsM2mf;
    out.clsNvdec = gi.classes.clsNvdec;
    out.clsNvenc = gi.classes.clsNvenc;
    out.vramSizeBytes = gi.vramSizeBytes;
    out.bar1LengthBytes = gi.bar1Length;
    out.bar1WcBudgetBytes = gi.bar1WcBudgetBytes;
    out.vaStart = NVTask::kNvkVaStart;
    out.vaEnd = NVTask::kNvkVaEnd;
    out.replayVaStart = NVTask::kNvkReplayVaStart;
    out.replayVaEnd = NVTask::kNvkReplayVaEnd;
    out.zcullWidthAlignPixels = gi.zcull.widthAlignPixels;
    out.zcullHeightAlignPixels = gi.zcull.heightAlignPixels;
    out.zcullPixelSquaresByAliquots = gi.zcull.pixelSquaresByAliquots;
    out.zcullAliquotTotal = gi.zcull.aliquotTotal;
    out.zcullRegionByteMultiplier = gi.zcull.zcullRegionByteMultiplier;
    out.zcullRegionHeaderSize = gi.zcull.zcullRegionHeaderSize;
    out.zcullSubregionHeaderSize = gi.zcull.zcullSubregionHeaderSize;
    out.zcullSubregionCount = gi.zcull.subregionCount;
    out.zcullSubregionWidthAlignPixels = gi.zcull.subregionWidthAlignPixels;
    out.zcullSubregionHeightAlignPixels = gi.zcull.subregionHeightAlignPixels;
    memcpy(out.chipName, gi.chipName, sizeof(out.chipName));
    out.chipName[sizeof(out.chipName) - 1] = '\0';

    memcpy(args->structureOutput, &out, sizeof(out));
    args->structureOutputSize = sizeof(out);
    return kIOReturnSuccess;
}

IOReturn NVSharedUserClient::handleVaReserve(IOExternalMethodArguments *args) {
    if (!args ||
        !args->structureInput ||
        args->structureInputSize < sizeof(NVKernelVaReserveIn) ||
        !args->structureOutput ||
        args->structureOutputSize < sizeof(NVKernelVaReserveOut)) {
        return kIOReturnBadArgument;
    }
    NVKernelVaReserveIn in {};
    memcpy(&in, args->structureInput, sizeof(in));

    if (in.sizeBytes == 0 || (in.sizeBytes & 4095ULL) != 0) {
        return kIOReturnBadArgument;
    }
    uint64_t align = in.alignBytes ? in.alignBytes : 4096ULL;
    if (align < 4096ULL || (align & (align - 1ULL)) != 0) {
        return kIOReturnBadArgument;
    }
    const bool isReplay = (in.flags & NV_KABI_VA_FLAG_REPLAY) != 0;
    const bool isFixed = (in.flags & NV_KABI_VA_FLAG_FIXED) != 0;
    if (isFixed && !isReplay) {
        return kIOReturnBadArgument;
    }
    if (_vaCount >= kMaxVaCount) {
        return kIOReturnNoResources;
    }

    // Enforce GMMU page-size alignment for non-fixed non-GART VAs so OGKM virtmemAllocResources
    // never rounds RangeLo down into an adjacent VA reservation.
    uint32_t effFlags = in.flags;
    if (!isFixed && !(effFlags & (NV_KABI_VA_FLAG_GART | NV_KABI_VA_FLAG_PAGE_4KB))) {
        if (in.sizeBytes >= (2ULL << 20) && (in.sizeBytes & ((2ULL << 20) - 1ULL)) == 0) {
            if (align < (2ULL << 20)) {
                align = (2ULL << 20);
            }
        } else if (in.sizeBytes >= (64ULL << 10) && (in.sizeBytes & ((64ULL << 10) - 1ULL)) == 0) {
            if (align < (64ULL << 10)) {
                align = (64ULL << 10);
            }
            effFlags |= NV_KABI_VA_FLAG_PAGE_BIG;
        } else {
            effFlags |= NV_KABI_VA_FLAG_PAGE_4KB;
        }
    }

    NVRMOpenAdapter *adapter = _accel->getRmAdapter();
    NVRMVASpaceHandle *vas = _nvTask->getRmVASpace();
    if (!adapter || !vas) {
        return kIOReturnNotReady;
    }

    auto *node = static_cast<VaNode *>(IOMallocZero(sizeof(VaNode)));
    if (!node) {
        return kIOReturnNoMemory;
    }

    uint64_t gpuVa = 0;
    const IOReturn allocRc = _nvTask->allocNvkVaRange(in.fixedGpuVa, in.sizeBytes, align, isReplay, isFixed, &gpuVa);
    if (allocRc != kIOReturnSuccess || gpuVa == 0) {
        IOFree(node, sizeof(VaNode));
        return allocRc;
    }

    uint32_t rmFlags = NVRM_VA_FLAG_FIXED;
    if (effFlags & NV_KABI_VA_FLAG_SPARSE) {
        rmFlags |= NVRM_VA_FLAG_SPARSE;
    }
    if ((effFlags & NV_KABI_VA_FLAG_PAGE_4KB) || in.sizeBytes < (64ULL << 10)) {
        rmFlags |= NVRM_VA_FLAG_PAGE_4KB;
    } else if (effFlags & NV_KABI_VA_FLAG_PAGE_HUGE) {
        rmFlags |= NVRM_VA_FLAG_PAGE_HUGE;
    } else if (effFlags & NV_KABI_VA_FLAG_PAGE_BIG) {
        rmFlags |= NVRM_VA_FLAG_PAGE_BIG;
    }

    uint64_t reservedVa = 0;
    NVRMVaRangeHandle *rmRange = nullptr;
    const IOReturn rmRc =
        nvrm_kpi_vaspace_reserve_va(adapter, vas, gpuVa, in.sizeBytes, align, rmFlags, &reservedVa, &rmRange);
    if (rmRc != kIOReturnSuccess || !rmRange || reservedVa != gpuVa) {
        if (rmRange) {
            nvrm_kpi_vaspace_free_va(adapter, vas, rmRange);
        }
        _nvTask->freeNvkVaRange(gpuVa, in.sizeBytes, isReplay);
        IOFree(node, sizeof(VaNode));
        return (rmRc != kIOReturnSuccess) ? rmRc : kIOReturnIOError;
    }

    uint32_t handleId = _nextVaHandleId++;
    if (handleId == 0) {
        handleId = _nextVaHandleId++;
    }
    const uint32_t bucket = handleId & (kVaBuckets - 1U);
    node->next = _vaBuckets[bucket];
    node->handleId = handleId;
    node->flags = in.flags;
    node->gpuVa = gpuVa;
    node->sizeBytes = in.sizeBytes;
    node->rmRange = rmRange;
    _vaBuckets[bucket] = node;
    ++_vaCount;

    NVKernelVaReserveOut out {};
    out.gpuVa = gpuVa;
    out.sizeBytes = in.sizeBytes;
    out.vaHandleId = handleId;
    memcpy(args->structureOutput, &out, sizeof(out));
    args->structureOutputSize = sizeof(out);
    return kIOReturnSuccess;
}

IOReturn NVSharedUserClient::handleVaFree(IOExternalMethodArguments *args) {
    if (!args || !args->structureInput || args->structureInputSize < sizeof(NVKernelVaFreeIn)) {
        return kIOReturnBadArgument;
    }
    NVKernelVaFreeIn in {};
    memcpy(&in, args->structureInput, sizeof(in));

    VaNode *node = removeVaNodeLocked(in.vaHandleId);
    if (!node) {
        return kIOReturnNotFound;
    }

    NVRMOpenAdapter *adapter = _accel->getRmAdapter();
    NVRMVASpaceHandle *vas = _nvTask->getRmVASpace();
    if (node->rmRange && adapter) {
        nvrm_kpi_vaspace_free_va(adapter, vas, node->rmRange);
        node->rmRange = nullptr;
    }
    _nvTask->freeNvkVaRange(node->gpuVa, node->sizeBytes, (node->flags & NV_KABI_VA_FLAG_REPLAY) != 0);
    IOFree(node, sizeof(VaNode));
    return kIOReturnSuccess;
}

IOReturn NVSharedUserClient::handleVaBind(IOExternalMethodArguments *args) {
    if (!args || !args->structureInput || args->structureInputSize < sizeof(NVKernelVaBindIn)) {
        return kIOReturnBadArgument;
    }
    NVKernelVaBindIn in {};
    memcpy(&in, args->structureInput, sizeof(in));

    VaNode *va = findVaNodeLocked(in.vaHandleId);
    if (!va || !va->rmRange) {
        return kIOReturnNotFound;
    }
    if (in.rangeBytes == 0 ||
        (in.vaOffsetBytes & 4095ULL) != 0 ||
        (in.memOffsetBytes & 4095ULL) != 0 ||
        (in.rangeBytes & 4095ULL) != 0 ||
        in.vaOffsetBytes > va->sizeBytes ||
        in.rangeBytes > va->sizeBytes - in.vaOffsetBytes) {
        return kIOReturnBadArgument;
    }

    NVRMMemoryHandle *rmMem = nullptr;
    uint64_t subOffset = 0;
    uint64_t logicalSize = 0;
    bool isVid = false;
    if (!_nvShared->lookupNvkResource(in.resourceId, &rmMem, &subOffset, &logicalSize, &isVid) || !rmMem) {
        return kIOReturnNotFound;
    }
    if (in.memOffsetBytes > logicalSize || in.rangeBytes > logicalSize - in.memOffsetBytes) {
        nvrm_kpi_release_memory(_accel->getRmAdapter(), rmMem);
        return kIOReturnBadArgument;
    }

    uint32_t rmMapFlags = 0;
    if (in.flags & NV_KABI_BIND_FLAG_READ_ONLY) {
        rmMapFlags |= NVRM_MAP_EX_FLAG_READ_ONLY;
    }
    if (in.flags & NV_KABI_BIND_FLAG_PTE_KIND_OVERRIDE) {
        rmMapFlags |= NVRM_MAP_EX_FLAG_PTE_KIND_OVERRIDE;
    }
    if (!isVid || (in.flags & NV_KABI_BIND_FLAG_PAGE_4KB)) {
        rmMapFlags |= NVRM_MAP_EX_FLAG_PAGE_4KB;
    } else if (in.flags & NV_KABI_BIND_FLAG_PAGE_HUGE) {
        rmMapFlags |= NVRM_MAP_EX_FLAG_PAGE_HUGE;
    } else if (in.flags & NV_KABI_BIND_FLAG_PAGE_BIG) {
        rmMapFlags |= NVRM_MAP_EX_FLAG_PAGE_BIG;
    }

    const uint64_t targetVa = va->gpuVa + in.vaOffsetBytes;
    uint64_t mappedVa = 0;
    const IOReturn mapRc = nvrm_kpi_map_gpu_va_ex(_accel->getRmAdapter(),
                                                  _nvTask->getRmVASpace(),
                                                  va->rmRange,
                                                  rmMem,
                                                  targetVa,
                                                  subOffset + in.memOffsetBytes,
                                                  in.rangeBytes,
                                                  rmMapFlags,
                                                  in.pteKind,
                                                  &mappedVa);
    nvrm_kpi_release_memory(_accel->getRmAdapter(), rmMem);
    if (mapRc != kIOReturnSuccess || mappedVa != targetVa) {
        return (mapRc != kIOReturnSuccess) ? mapRc : kIOReturnIOError;
    }
    return kIOReturnSuccess;
}

IOReturn NVSharedUserClient::handleVaUnbind(IOExternalMethodArguments *args) {
    if (!args || !args->structureInput || args->structureInputSize < sizeof(NVKernelVaUnbindIn)) {
        return kIOReturnBadArgument;
    }
    NVKernelVaUnbindIn in {};
    memcpy(&in, args->structureInput, sizeof(in));

    VaNode *va = findVaNodeLocked(in.vaHandleId);
    if (!va || !va->rmRange) {
        return kIOReturnNotFound;
    }
    if (in.rangeBytes == 0 ||
        (in.vaOffsetBytes & 4095ULL) != 0 ||
        (in.rangeBytes & 4095ULL) != 0 ||
        in.vaOffsetBytes > va->sizeBytes ||
        in.rangeBytes > va->sizeBytes - in.vaOffsetBytes) {
        return kIOReturnBadArgument;
    }

    const uint64_t targetVa = va->gpuVa + in.vaOffsetBytes;
    return nvrm_kpi_unmap_gpu_va_range(
        _accel->getRmAdapter(), _nvTask->getRmVASpace(), va->rmRange, targetVa, in.rangeBytes);
}

IOReturn NVSharedUserClient::handleResidencyPin(IOExternalMethodArguments *args, bool pin) {
    if (!args || !args->structureInput || args->structureInputSize < sizeof(NVKernelResidencyBatchIn)) {
        return kIOReturnBadArgument;
    }
    NVKernelResidencyBatchIn in {};
    memcpy(&in, args->structureInput, sizeof(in));
    if (in.count == 0 || in.count > NV_KABI_MAX_RESIDENCY_BATCH) {
        return kIOReturnBadArgument;
    }
    if (!pin) {
        // Resident lifetime is bound to NVResource::allocMemory/sharedRelease under acceleratorLock.
        return kIOReturnSuccess;
    }
    for (uint32_t i = 0; i < in.count; ++i) {
        if (!_nvShared->hasNvkResource(in.resourceIds[i])) {
            return kIOReturnNotFound;
        }
    }
    return kIOReturnSuccess;
}

IOReturn NVSharedUserClient::handleReadPtimer(IOExternalMethodArguments *args) {
    if (!args || !args->structureOutput || args->structureOutputSize < sizeof(NVKernelReadPtimerOut)) {
        return kIOReturnBadArgument;
    }
    uint64_t gpuNs = 0;
    const IOReturn rc = nvrm_kpi_read_ptimer(_accel->getRmAdapter(), &gpuNs);
    if (rc != kIOReturnSuccess) {
        return rc;
    }
    NVKernelReadPtimerOut out {gpuNs};
    memcpy(args->structureOutput, &out, sizeof(out));
    args->structureOutputSize = sizeof(out);
    return kIOReturnSuccess;
}

IOReturn NVSharedUserClient::externalMethod(uint32_t selector,
                                            IOExternalMethodArguments *arguments,
                                            IOExternalMethodDispatch *dispatch,
                                            OSObject *target,
                                            void *reference) {
    if (selector < kNVSharedExtMethodBase) {
        return super::externalMethod(selector, arguments, dispatch, target, reference);
    }
    if (!_accel || !_vmLock) {
        return kIOReturnNotReady;
    }
    NVAccelerator::GpuUse use(_accel);
    if (!use) {
        return kIOReturnNotReady;
    }

    __atomic_add_fetch(&_inFlightOps, 1U, __ATOMIC_ACQ_REL);
    IOReturn rc = kIOReturnNotReady;
    if (__atomic_load_n(&_active, __ATOMIC_ACQUIRE) != 0U) {
        if (selector == kNVSharedSelGetDeviceInfo) {
            rc = handleGetDeviceInfo(arguments);
        } else if (selector == kNVSharedSelReadPtimer) {
            rc = handleReadPtimer(arguments);
        } else {
            NVScopedLock guard(_vmLock);
            if (ensureClientBoundLocked()) {
                switch (selector) {
                case kNVSharedSelVaReserve:
                    rc = handleVaReserve(arguments);
                    break;
                case kNVSharedSelVaFree:
                    rc = handleVaFree(arguments);
                    break;
                case kNVSharedSelVaBind:
                    rc = handleVaBind(arguments);
                    break;
                case kNVSharedSelVaUnbind:
                    rc = handleVaUnbind(arguments);
                    break;
                case kNVSharedSelResidencyPin:
                    rc = handleResidencyPin(arguments, true);
                    break;
                case kNVSharedSelResidencyUnpin:
                    rc = handleResidencyPin(arguments, false);
                    break;
                default:
                    rc = kIOReturnUnsupported;
                    break;
                }
            }
        }
    }

    const uint32_t rem = __atomic_sub_fetch(&_inFlightOps, 1U, __ATOMIC_ACQ_REL);
    if (rem == 0U && __atomic_load_n(&_active, __ATOMIC_ACQUIRE) == 0U &&
        !_accel->isAcceleratorLockedByCurrentThread()) {
        teardownVmState();
    }
    return rc;
}
