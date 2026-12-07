//
// NVAccelerator.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <string.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <pexpert/pexpert.h>

#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVCommandQueue.hpp"
#include "NVGeForce/NVEventMachine.hpp"
#include "NVGeForce/NVDisplayAndMemory.hpp"

OSDefineMetaClassAndStructors(NVAccelerator, super)

static constexpr uint32_t kNVStampMemorySize = 16384U;

bool NVAccelerator::mapStampMemoryToGpu() {
    if (_stampMem == nullptr || _rmAdapter == nullptr || _stampMemSize == 0) {
        return false;
    }
    const uint32_t pageCount = _stampMemSize >> 12;
    if (pageCount == 0 || pageCount > 16U) {
        return false;
    }

    uint64_t physPages[16] = {};
    for (uint32_t i = 0; i < pageCount; ++i) {
        IOByteCount segLen = 0;
        const addr64_t pa = _stampMem->getPhysicalSegment(static_cast<IOByteCount>(i) << 12, &segLen, kIOMemoryMapperNone);
        if (pa == 0 || segLen < 4096U) {
            return false;
        }
        physPages[i] = static_cast<uint64_t>(pa);
    }

    if (nvrm_kpi_import_phys_memory(
            _rmAdapter, physPages, pageCount,
            NVRM_MEM_FLAG_SYSMEM | NVRM_MEM_FLAG_CACHED,
            &_stampRmMem) != kIOReturnSuccess) {
        _stampRmMem = nullptr;
        return false;
    }

    if (nvrm_kpi_map_gpu_va(
            _rmAdapter, nullptr, _stampRmMem, 0, 0, _stampMemSize, 0, &_stampGpuVa) != kIOReturnSuccess) {
        nvrm_kpi_free_memory(_rmAdapter, _stampRmMem);
        _stampRmMem = nullptr;
        _stampGpuVa = 0;
        return false;
    }
    return true;
}

void NVAccelerator::unmapStampMemoryFromGpu() {
    if (_rmAdapter != nullptr && _stampRmMem != nullptr) {
        if (_stampGpuVa != 0) {
            nvrm_kpi_unmap_gpu_va(_rmAdapter, nullptr, _stampRmMem, _stampGpuVa);
            _stampGpuVa = 0;
        }
        nvrm_kpi_free_memory(_rmAdapter, _stampRmMem);
        _stampRmMem = nullptr;
    }
}

bool NVAccelerator::start(IOService *provider) {
    _pciDevice = OSDynamicCast(IOPCIDevice, provider);
    if (_pciDevice == nullptr) {
        NVGFX_LOG("Provider is not IOPCIDevice");
        return false;
    }

    const uint32_t kpiVer = nvrm_kpi_get_version();
    if (kpiVer != NVRM_OPEN_KPI_VERSION) {
        NVGFX_LOG("NVRMOpen KPI version mismatch (got %u, expected %u)", kpiVer, NVRM_OPEN_KPI_VERSION);
        return false;
    }

    const uint8_t bus = _pciDevice->getBusNumber();
    const uint8_t dev = _pciDevice->getDeviceNumber();
    const uint8_t fn  = _pciDevice->getFunctionNumber();

    _rmAdapter = nvrm_kpi_lookup_adapter_by_bdf(0, bus, dev, fn);
    if (_rmAdapter == nullptr) {
        NVGFX_LOG("NVRMOpen adapter not found for PCI %02x:%02x.%x", bus, dev, fn);
        return false;
    }

    if (nvrm_kpi_get_gpu_info(_rmAdapter, &_gpuInfo) != kIOReturnSuccess) {
        NVGFX_LOG("Failed to query NVRMGpuInfo from NVRMOpen");
        return false;
    }

    if (_gpuInfo.arch == NVRM_ARCH_UNSUPPORTED) {
        NVGFX_LOG("Rejecting unsupported architecture");
        return false;
    }

    _stampMem = IOBufferMemoryDescriptor::inTaskWithOptions(
        kernel_task,
        kIODirectionInOut | kIOMemoryKernelUserShared | kIOMemoryPhysicallyContiguous,
        kNVStampMemorySize,
        4096);
    if (_stampMem == nullptr || _stampMem->prepare(kIODirectionInOut) != kIOReturnSuccess) {
        OSSafeReleaseNULL(_stampMem);
        NVGFX_LOG("Failed to allocate lock-free stamp memory");
        return false;
    }
    memset(_stampMem->getBytesNoCopy(), 0, kNVStampMemorySize);
    _stampMemSize = kNVStampMemorySize;

    if (!mapStampMemoryToGpu()) {
        NVGFX_LOG("Warning: failed to map stamp page into GMMU (continuing without GPU stamp VA)");
    }

    if (!super::start(provider)) {
        NVGFX_LOG("IOGraphicsAccelerator2::start() returned false");
        unmapStampMemoryFromGpu();
        _stampMem->complete(kIODirectionInOut);
        OSSafeReleaseNULL(_stampMem);
        return false;
    }

    nvrm_kpi_register_event_cb(_rmAdapter, &NVAccelerator::rmCompletionCallback, this);
    applyAcceleratorProperties();

    NVGFX_LOG("Started NVAccelerator for %s (SM%u, 3D=0x%04X, Comp=0x%04X, Copy=0x%04X, GPFIFO=0x%04X, stampVA=0x%llx)",
        _gpuInfo.chipName,
        _gpuInfo.smVersion,
        _gpuInfo.classes.clsEng3D,
        _gpuInfo.classes.clsCompute,
        _gpuInfo.classes.clsCopy,
        _gpuInfo.classes.clsGpfifo,
        _stampGpuVa);
    return true;
}

void NVAccelerator::stop(IOService *provider) {
    if (_rmAdapter != nullptr) {
        nvrm_kpi_unregister_event_cb(_rmAdapter, &NVAccelerator::rmCompletionCallback, this);
    }

    super::stop(provider);

    unmapStampMemoryFromGpu();
    if (_stampMem != nullptr) {
        _stampMem->complete(kIODirectionInOut);
        OSSafeReleaseNULL(_stampMem);
    }
    _eventMachine = nullptr;
    _rmAdapter    = nullptr;
    _pciDevice    = nullptr;
}

void NVAccelerator::free() {
    super::free();
}

void *NVAccelerator::getStampCpuPtr() const {
    return (_stampMem != nullptr) ? _stampMem->getBytesNoCopy() : nullptr;
}

uint32_t NVAccelerator::getStampOffset(int stampIndex) const {
    if (stampIndex < 0) {
        return UINT32_MAX;
    }
    uint32_t offset = static_cast<uint32_t>(stampIndex) * 4U;
    if (_eventMachine != nullptr) {
        offset = _eventMachine->getStampOffset(stampIndex);
    }
    if (offset + sizeof(uint32_t) > _stampMemSize) {
        return UINT32_MAX;
    }
    return offset;
}

uint64_t NVAccelerator::getStampGpuVa(int stampIndex) const {
    if (_stampGpuVa == 0) {
        return 0;
    }
    const uint32_t offset = getStampOffset(stampIndex);
    if (offset == UINT32_MAX) {
        return 0;
    }
    return _stampGpuVa + static_cast<uint64_t>(offset);
}

void NVAccelerator::rmCompletionCallback(void *context, uint32_t engineMask) {
    auto *self = static_cast<NVAccelerator *>(context);
    if (self != nullptr && self->_eventMachine != nullptr) {
        self->_eventMachine->onHardwareInterrupt(engineMask);
    }
}

void NVAccelerator::applyAcceleratorProperties() {
    setProperty("IODVDBundleName",        "NVVADriver");
    setProperty("NVChipName",             _gpuInfo.chipName);
    setProperty("VRAM,totalMB",           static_cast<uint64_t>(_gpuInfo.vramSizeBytes >> 20), 32);
    setProperty("NVDisplayConnectedMask", static_cast<uint64_t>(_gpuInfo.displayConnectedMask), 32);
    setProperty("NVSMVersion",            static_cast<uint64_t>(_gpuInfo.smVersion), 32);
    setProperty("NVClassGpfifo",          static_cast<uint64_t>(_gpuInfo.classes.clsGpfifo), 32);
    setProperty("NVClassEng3D",           static_cast<uint64_t>(_gpuInfo.classes.clsEng3D), 32);
    setProperty("NVClassCompute",         static_cast<uint64_t>(_gpuInfo.classes.clsCompute), 32);
    setProperty("NVClassCopy",            static_cast<uint64_t>(_gpuInfo.classes.clsCopy), 32);

    int disableMetal = (_pciDevice != nullptr && _pciDevice->getProperty("disable-metal") != nullptr) ? 1 : 0;
    PE_parse_boot_argn("-nvnomtl", &disableMetal, sizeof(disableMetal));
    if (disableMetal) {
        removeProperty("MetalPluginClassName");
        removeProperty("MetalPluginName");
    } else {
        setProperty("MetalPluginName",      "NVMTLDriver");
        setProperty("MetalPluginClassName", "NVMTLDevice");
    }
}

IOMemoryDescriptor *NVAccelerator::getStampMemory(unsigned int *outSize) {
    if (outSize != nullptr) {
        *outSize = _stampMemSize;
    }
    if (_stampMem != nullptr) {
        _stampMem->retain();
    }
    return _stampMem;
}

IOAccelEventMachine2 *NVAccelerator::newEventMachine() {
    NVEventMachine *em = NVEventMachine::withAccelerator(this);
    _eventMachine = em;
    return em;
}

IOAccelTask *NVAccelerator::createUserGPUTask() {
    return NVTask::withAccelerator(this, false);
}

IOAccelTask *NVAccelerator::createKernelGPUTask() {
    return NVTask::withAccelerator(this, true);
}

void NVAccelerator::populateAccelConfig(IOAccelConfig *config) {
    if (config == nullptr) {
        return;
    }
    // Preserve IOGraphicsAccelerator2 defaults; only populate verified capability/limit fields.
    auto *raw = reinterpret_cast<uint8_t *>(config);
    *reinterpret_cast<const char **>(raw + 0x00)  = _gpuInfo.chipName;
    *reinterpret_cast<uint32_t *>(raw + 0x08)    |= 0x00040100U;
    *reinterpret_cast<uint64_t *>(raw + 0x20)     = _gpuInfo.vramSizeBytes;
    *reinterpret_cast<uint16_t *>(raw + 0x30)     = 16384U;
    *reinterpret_cast<uint16_t *>(raw + 0x32)     = 16384U;
    raw[0x46]                                     = 1;
    raw[0x47]                                     = (_gpuInfo.displayConnectedMask != 0) ? 1 : 0;
}

bool NVAccelerator::configureDevice(IOPCIDevice *pci) {
    (void)pci;
    return (_rmAdapter != nullptr);
}

void NVAccelerator::teardownDevice(IOPCIDevice *pci) {
    (void)pci;
}

IOAccelDisplayMachine *NVAccelerator::newDisplayMachine() {
    return NVDisplayMachine::withAccelerator(this);
}

IOAccelDisplayPipe *NVAccelerator::createDisplayPipe(IOFramebuffer *fb, unsigned int pipeIndex) {
    return NVDisplayPipe::withAccelerator(this, fb, pipeIndex);
}

IOAccelShared2 *NVAccelerator::newShared() {
    return NVShared::withAccelerator(this);
}

IOAccelCommandQueue *NVAccelerator::newCommandQueue() {
    return NVCommandQueue::withAccelerator(this);
}

IOAccelGLContext2 *NVAccelerator::newGLContext() {
    return nullptr;
}

IOAccelCLContext2 *NVAccelerator::newCLContext() {
    return nullptr;
}

IOAccelSurface *NVAccelerator::newSurface() {
    return nullptr;
}

IOAccel2DContext2 *NVAccelerator::new2DContext() {
    return nullptr;
}

IOAccelVideoContext2 *NVAccelerator::newVideoContext() {
    return NVVideoContext::withAccelerator(this);
}

IOAccelSysMemory *NVAccelerator::newSysMemory() {
    return NVSysMemory::withAccelerator(this);
}

IOAccelVidMemory *NVAccelerator::newVidMemory() {
    return NVVidMemory::withAccelerator(this);
}

IOAccelResource2 *NVAccelerator::newResource() {
    return NVResource::withAccelerator(this);
}

IOAccelMemoryMap *NVAccelerator::newMemoryMap() {
    return NVMemoryMap::withAccelerator(this);
}
