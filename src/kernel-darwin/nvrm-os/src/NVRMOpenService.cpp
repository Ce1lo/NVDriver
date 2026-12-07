//
// NVRMOpenService.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <string.h>

#include <libkern/libkern.h>
#include <libkern/OSAtomic.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOPlatformExpert.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <pexpert/pexpert.h>

#include "NVRMOpen/NVRMOpenService.hpp"
#include "NVRMOpen/NVDisplayFramebuffer.hpp"

namespace NVRMOpenRegistry {

bool gDebugLogging = false;

static IOLock          *gRegistryLock  = nullptr;
static IOLock          *gKernelMapLock = nullptr;
static IOLock          *gNvkmsLock     = nullptr;
static NVRMOpenAdapter *gAdapters[kNVRMMaxAdapters] = {};
static nv_state_t       gControlState  = {};
static uint32_t         gRmRefCount    = 0;
static uint32_t         gNvkmsRefCount = 0;
static bool             gInitialized   = false;

bool initialize() {
    if (gInitialized) {
        return true;
    }
    gRegistryLock  = IOLockAlloc();
    gKernelMapLock = IOLockAlloc();
    gNvkmsLock     = IOLockAlloc();
    if (gRegistryLock == nullptr || gKernelMapLock == nullptr || gNvkmsLock == nullptr) {
        if (gNvkmsLock != nullptr)     { IOLockFree(gNvkmsLock);     gNvkmsLock     = nullptr; }
        if (gKernelMapLock != nullptr) { IOLockFree(gKernelMapLock); gKernelMapLock = nullptr; }
        if (gRegistryLock != nullptr)  { IOLockFree(gRegistryLock);  gRegistryLock  = nullptr; }
        return false;
    }
    memset(gAdapters, 0, sizeof(gAdapters));
    memset(&gControlState, 0, sizeof(gControlState));
    gControlState.flags = NV_FLAG_CONTROL;

    int dbgFlag = 0;
    if (PE_parse_boot_argn("-nvrmdbg", &dbgFlag, sizeof(dbgFlag))) {
        gDebugLogging = true;
    }
    gInitialized = true;
    return true;
}

void shutdown() {
    if (!gInitialized) {
        return;
    }
    if (gNvkmsLock != nullptr)     { IOLockFree(gNvkmsLock);     gNvkmsLock     = nullptr; }
    if (gKernelMapLock != nullptr) { IOLockFree(gKernelMapLock); gKernelMapLock = nullptr; }
    if (gRegistryLock != nullptr)  { IOLockFree(gRegistryLock);  gRegistryLock  = nullptr; }
    gInitialized = false;
}

bool retainGlobalRm() {
    if (!initialize()) {
        return false;
    }
    IOLockLock(gRegistryLock);
    bool ok = true;
    if (gRmRefCount == 0) {
        ok = (rm_init_rm(nullptr) != NV_FALSE);
    }
    if (ok) {
        gRmRefCount++;
    }
    IOLockUnlock(gRegistryLock);
    return ok;
}

void releaseGlobalRm() {
    if (gRegistryLock == nullptr) {
        return;
    }
    IOLockLock(gRegistryLock);
    if (gRmRefCount > 0) {
        gRmRefCount--;
        if (gRmRefCount == 0) {
            rm_shutdown_rm(nullptr);
        }
    }
    IOLockUnlock(gRegistryLock);
}

bool retainGlobalNvkms() {
    if (!initialize()) {
        return false;
    }
    IOLockLock(gRegistryLock);
    bool ok = true;
    if (gNvkmsRefCount == 0) {
        ok = (nvKmsModuleLoad() != NV_FALSE);
    }
    if (ok) {
        gNvkmsRefCount++;
    }
    IOLockUnlock(gRegistryLock);
    return ok;
}

void releaseGlobalNvkms() {
    if (gRegistryLock == nullptr) {
        return;
    }
    IOLockLock(gRegistryLock);
    if (gNvkmsRefCount > 0) {
        gNvkmsRefCount--;
        if (gNvkmsRefCount == 0) {
            nvKmsModuleUnload();
        }
    }
    IOLockUnlock(gRegistryLock);
}

IOLock *getKernelMapLock() {
    return gKernelMapLock;
}

IOLock *getNvkmsLock() {
    return gNvkmsLock;
}

bool registerAdapter(NVRMOpenAdapter *adapter) {
    if (!initialize() || adapter == nullptr) {
        return false;
    }
    IOLockLock(gRegistryLock);
    for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
        if (gAdapters[i] == nullptr) {
            adapter->info.gpuIndex = i;
            gAdapters[i] = adapter;
            IOLockUnlock(gRegistryLock);
            return true;
        }
    }
    IOLockUnlock(gRegistryLock);
    return false;
}

void unregisterAdapter(NVRMOpenAdapter *adapter) {
    if (gRegistryLock == nullptr || adapter == nullptr) {
        return;
    }
    IOLockLock(gRegistryLock);
    for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
        if (gAdapters[i] == adapter) {
            gAdapters[i] = nullptr;
            break;
        }
    }
    IOLockUnlock(gRegistryLock);
}

NVRMOpenAdapter *findByBDF(uint32_t domain, uint8_t bus, uint8_t dev, uint8_t func) {
    if (gRegistryLock == nullptr) {
        return nullptr;
    }
    NVRMOpenAdapter *found = nullptr;
    IOLockLock(gRegistryLock);
    for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
        NVRMOpenAdapter *a = gAdapters[i];
        if (a != nullptr &&
            a->info.pciDomain == domain &&
            a->info.pciBus == bus &&
            a->info.pciDevice == dev &&
            a->info.pciFunction == func) {
            found = a;
            break;
        }
    }
    IOLockUnlock(gRegistryLock);
    return found;
}

NVRMOpenAdapter *findByIndex(uint32_t index) {
    if (gRegistryLock == nullptr || index >= kNVRMMaxAdapters) {
        return nullptr;
    }
    IOLockLock(gRegistryLock);
    NVRMOpenAdapter *found = gAdapters[index];
    IOLockUnlock(gRegistryLock);
    return found;
}

NVRMOpenAdapter *findByGpuId(uint32_t gpuId) {
    if (gRegistryLock == nullptr) {
        return nullptr;
    }
    NVRMOpenAdapter *found = nullptr;
    IOLockLock(gRegistryLock);
    for (uint32_t i = 0; i < kNVRMMaxAdapters; ++i) {
        if (gAdapters[i] != nullptr && gAdapters[i]->nv.gpu_id == gpuId) {
            found = gAdapters[i];
            break;
        }
    }
    IOLockUnlock(gRegistryLock);
    return found;
}

uint32_t enumerateAdapters(nv_gpu_info_t *outInfo, uint32_t maxEntries) {
    if (gRegistryLock == nullptr || outInfo == nullptr || maxEntries == 0) {
        return 0;
    }
    uint32_t count = 0;
    IOLockLock(gRegistryLock);
    for (uint32_t i = 0; i < kNVRMMaxAdapters && count < maxEntries; ++i) {
        NVRMOpenAdapter *a = gAdapters[i];
        if (a == nullptr) {
            continue;
        }
        memset(&outInfo[count], 0, sizeof(nv_gpu_info_t));
        outInfo[count].gpu_id            = a->nv.gpu_id;
        outInfo[count].pci_info.domain   = a->nv.pci_info.domain;
        outInfo[count].pci_info.bus      = a->nv.pci_info.bus;
        outInfo[count].pci_info.slot     = a->nv.pci_info.slot;
        outInfo[count].pci_info.function = a->nv.pci_info.function;
        outInfo[count].needs_numa_setup  = NV_FALSE;
        outInfo[count].is_soc_disp       = NV_FALSE;
        outInfo[count].os_device_ptr     = a->pciDevice;
        count++;
    }
    IOLockUnlock(gRegistryLock);
    return count;
}

nv_state_t *getControlState() {
    initialize();
    return &gControlState;
}

// NV_PMC_BOOT_0: architecture in [28:24], implementation in [23:20]; reject pre-Turing.
bool classifyTuringThroughBlackwell(
    uint32_t           pmcBoot0,
    uint16_t           pciDeviceId,
    NVRMGpuArch       *outArch,
    uint8_t           *outSmVersion,
    NVRMGpuClassTable *outClasses,
    char              *outChipName,
    size_t             chipNameLen)
{
    if (pmcBoot0 == 0 || pmcBoot0 == 0xFFFFFFFFU) {
        return false;
    }

    const uint32_t archField = (pmcBoot0 >> 24) & 0x1FU;
    const uint32_t implField = (pmcBoot0 >> 20) & 0x0FU;

    NVRMGpuClassTable cls = {};
    NVRMGpuArch arch;
    uint8_t sm;
    const char *familyStr;

    switch (archField) {
        case 0x16:
            arch        = NVRM_ARCH_TURING;
            sm          = 75;
            cls.clsGpfifo   = 0xC46F;
            cls.clsUsermode = 0xC461;
            cls.clsEng3D    = 0xC597;
            cls.clsCompute  = 0xC5C0;
            cls.clsCopy     = 0xC5B5;
            cls.clsNvdec    = 0xC5B0;
            cls.clsNvenc    = 0xC5B7;
            cls.clsDisplay  = 0xC570;
            familyStr   = "Turing";
            break;

        case 0x17:
            arch        = NVRM_ARCH_AMPERE;
            sm          = (implField == 0) ? 80 : 86;
            cls.clsGpfifo   = 0xC56F;
            cls.clsUsermode = 0xC561;
            cls.clsEng3D    = (implField == 0) ? 0xC697 : 0xC797;
            cls.clsCompute  = (implField == 0) ? 0xC6C0 : 0xC7C0;
            cls.clsCopy     = 0xC7B5;
            cls.clsNvdec    = 0xC7B0;
            cls.clsNvenc    = 0xC7B7;
            cls.clsDisplay  = 0xC670;
            familyStr   = "Ampere";
            break;

        case 0x19:
            arch        = NVRM_ARCH_ADA;
            sm          = 89;
            cls.clsGpfifo   = 0xC56F;
            cls.clsUsermode = 0xC561;
            cls.clsEng3D    = 0xC997;
            cls.clsCompute  = 0xC9C0;
            cls.clsCopy     = 0xC8B5;
            cls.clsNvdec    = 0xC9B0;
            cls.clsNvenc    = 0xC9B7;
            cls.clsDisplay  = 0xC770;
            familyStr   = "Ada Lovelace";
            break;

        case 0x1B:
            arch        = NVRM_ARCH_BLACKWELL;
            sm          = (implField >= 2) ? 120 : 100;
            cls.clsGpfifo   = (implField >= 2) ? 0xCA6F : 0xC96F;
            cls.clsUsermode = 0xC761;
            cls.clsEng3D    = (implField >= 2) ? 0xCE97 : 0xCD97;
            cls.clsCompute  = (implField >= 2) ? 0xCEC0 : 0xCDC0;
            cls.clsCopy     = 0xCAB5;
            cls.clsNvdec    = 0xCEB0;
            cls.clsNvenc    = 0xCEB7;
            cls.clsDisplay  = 0xCB70;
            familyStr   = "Blackwell";
            break;

        default:
            return false;
    }

    if (outArch)      *outArch      = arch;
    if (outSmVersion) *outSmVersion = sm;
    if (outClasses)   *outClasses   = cls;
    if (outChipName && chipNameLen > 0) {
        snprintf(outChipName, chipNameLen, "NVIDIA %s (0x%04X, SM%u)", familyStr, pciDeviceId, sm);
    }
    return true;
}

void notifyAdapterEvents(NVRMOpenAdapter *adapter, uint32_t engineMask) {
    if (adapter == nullptr || adapter->eventLock == nullptr) {
        return;
    }
    NVRMEventSlot snapshot[kNVRMMaxEventCallbacks] = {};
    const IOInterruptState state = IOSimpleLockLockDisableInterrupt(adapter->eventLock);
    memcpy(snapshot, adapter->eventSlots, sizeof(snapshot));
    IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, state);

    for (uint32_t i = 0; i < kNVRMMaxEventCallbacks; ++i) {
        if (snapshot[i].callback != nullptr) {
            snapshot[i].callback(snapshot[i].context, engineMask);
        }
    }
}

}

OSDefineMetaClassAndStructors(NVRMOpen, super)

static constexpr uint16_t kNVIDIAPciVendorId = 0x10DE;

IOService *NVRMOpen::probe(IOService *provider, SInt32 *score) {
    int disableFlag = 0;
    if (PE_parse_boot_argn("-nvrmoff", &disableFlag, sizeof(disableFlag))) {
        NVRM_LOG("Disabled by -nvrmoff boot-arg");
        return nullptr;
    }

    IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider);
    if (pci == nullptr) {
        return nullptr;
    }

    const uint16_t vendorId = pci->configRead16(kIOPCIConfigVendorID);
    const uint8_t  baseCls  = pci->configRead8(kIOPCIConfigClassCode + 2);
    if (vendorId != kNVIDIAPciVendorId || baseCls != 0x03) {
        return nullptr;
    }

    if (score != nullptr) {
        *score = 60000;
    }
    return super::probe(provider, score);
}

bool NVRMOpen::start(IOService *provider) {
    if (!super::start(provider)) {
        return false;
    }
    if (!NVRMOpenRegistry::initialize()) {
        return false;
    }

    _pciDevice = OSDynamicCast(IOPCIDevice, provider);
    if (_pciDevice == nullptr) {
        return false;
    }
    _pciDevice->retain();

    if (!_pciDevice->open(this)) {
        NVRM_LOG("Failed to open IOPCIDevice provider");
        OSSafeReleaseNULL(_pciDevice);
        return false;
    }

    _pciDevice->setMemoryEnable(true);
    _pciDevice->setBusMasterEnable(true);
    _pciDevice->enablePCIPowerManagement(kPCIPMCSPowerStateD0);

    _adapter = static_cast<NVRMOpenAdapter *>(IOMallocZero(sizeof(NVRMOpenAdapter)));
    if (_adapter == nullptr) {
        teardown();
        return false;
    }

    _adapter->pciDevice   = _pciDevice;
    _adapter->adapterLock = IOLockAlloc();
    _adapter->eventLock   = IOSimpleLockAlloc();
    _adapter->workLoop    = IOWorkLoop::workLoop();
    _adapter->workQueue   = NVRMOpenRegistry::allocWorkQueue();
    if (_adapter->adapterLock == nullptr || _adapter->eventLock == nullptr ||
        _adapter->workLoop == nullptr || _adapter->workQueue == nullptr) {
        teardown();
        return false;
    }

    const uint16_t vendorId    = _pciDevice->configRead16(kIOPCIConfigVendorID);
    const uint16_t deviceId    = _pciDevice->configRead16(kIOPCIConfigDeviceID);
    const uint16_t subVendorId = _pciDevice->configRead16(kIOPCIConfigSubSystemVendorID);
    const uint16_t subDeviceId = _pciDevice->configRead16(kIOPCIConfigSubSystemID);
    const uint8_t  bus         = _pciDevice->getBusNumber();
    const uint8_t  dev         = _pciDevice->getDeviceNumber();
    const uint8_t  fn          = _pciDevice->getFunctionNumber();

    _adapter->info.kpiVersion     = NVRM_OPEN_KPI_VERSION;
    _adapter->info.pciVendorId    = vendorId;
    _adapter->info.pciDeviceId    = deviceId;
    _adapter->info.pciSubVendorId = subVendorId;
    _adapter->info.pciSubDeviceId = subDeviceId;
    _adapter->info.pciDomain      = 0;
    _adapter->info.pciBus         = bus;
    _adapter->info.pciDevice      = dev;
    _adapter->info.pciFunction    = fn;
    _adapter->info.gpuId          = (static_cast<uint32_t>(bus) << 8) |
                                    (static_cast<uint32_t>(dev) << 3) |
                                    static_cast<uint32_t>(fn);

    nv_state_t *nv         = &_adapter->nv;
    nv->os_state           = _adapter;
    nv->handle             = _pciDevice;
    nv->gpu_id             = _adapter->info.gpuId;
    nv->pci_info.domain    = 0;
    nv->pci_info.bus       = bus;
    nv->pci_info.slot      = dev;
    nv->pci_info.function  = fn;
    nv->pci_info.vendor_id = vendorId;
    nv->pci_info.device_id = deviceId;
    nv->subsystem_vendor   = subVendorId;
    nv->subsystem_id       = subDeviceId;
    nv->dma_mask           = 0x00007FFFFFFFFFFFULL;
    nv->queue              = _adapter->workQueue;
    nv->cpu_numa_node_id   = -1;
    nv->request_firmware   = NV_TRUE;
    nv->request_fw_client_rm = NV_TRUE;
    nv->allow_fallback_to_monolithic_rm = NV_FALSE;

    if (!mapPciBars()) {
        NVRM_LOG("Failed to map PCI BARs");
        teardown();
        return false;
    }

    const volatile uint32_t *regs = _adapter->nv.bars[NV_GPU_BAR_INDEX_REGS].map;
    const uint32_t pmcBoot0 = (regs != nullptr) ? regs[0] : 0;
    _adapter->info.pmcBoot0 = pmcBoot0;
    if (!NVRMOpenRegistry::classifyTuringThroughBlackwell(
            pmcBoot0, deviceId,
            &_adapter->info.arch, &_adapter->info.smVersion,
            &_adapter->info.classes,
            _adapter->info.chipName, sizeof(_adapter->info.chipName))) {
        NVRM_LOG("Skipping unsupported non-GSP GPU PCI 10DE:%04X (PMC_BOOT_0=0x%08X)", deviceId, pmcBoot0);
        teardown();
        return false;
    }

    if (!NVRMOpenRegistry::registerAdapter(_adapter)) {
        NVRM_LOG("Failed to register adapter in NVRMOpenRegistry");
        teardown();
        return false;
    }

    if (!setupInterrupts()) {
        NVRM_LOG("Failed to configure PCIe MSI/MSI-X interrupts");
        teardown();
        return false;
    }

    if (!bringupGspRm()) {
        NVRM_LOG("GSP-RM initialization failed for %s", _adapter->info.chipName);
        teardown();
        return false;
    }

    if (!bringupNvkmsAndDisplay()) {
        NVRM_LOG("NVKMS display initialization warning (continuing headless/fallback)");
    }

    publishGpuRegistryProperties();

    // Signal IOAccelerator matching (NVGeForce) and re-trigger IOPCIDevice matching.
    _pciDevice->setProperty("LoadAccelerator", kOSBooleanTrue);
    _pciDevice->registerService();

    registerService();
    NVRM_LOG("Started %s at PCI %02x:%02x.%x (BAR0=0x%llx, BAR1=0x%llx [%llu MiB], GSP-RM=%u)",
        _adapter->info.chipName, bus, dev, fn,
        _adapter->info.bar0PhysAddr,
        _adapter->info.bar1PhysAddr,
        _adapter->info.bar1Length >> 20,
        _adapter->info.gspRmActive);
    return true;
}

void NVRMOpen::teardown() {
    if (_pciDevice != nullptr) {
        _pciDevice->removeProperty("LoadAccelerator");
    }

    teardownNvkmsAndDisplay();
    teardownGspRm();
    teardownInterrupts();

    if (_adapter != nullptr) {
        NVRMOpenRegistry::unregisterAdapter(_adapter);
    }

    unmapPciBars();

    if (_adapter != nullptr) {
        if (_adapter->workQueue != nullptr) {
            _adapter->nv.queue = nullptr;
            NVRMOpenRegistry::freeWorkQueue(_adapter->workQueue);
            _adapter->workQueue = nullptr;
        }
        OSSafeReleaseNULL(_adapter->workLoop);
        if (_adapter->eventLock != nullptr) {
            IOSimpleLockFree(_adapter->eventLock);
            _adapter->eventLock = nullptr;
        }
        if (_adapter->adapterLock != nullptr) {
            IOLockFree(_adapter->adapterLock);
            _adapter->adapterLock = nullptr;
        }
        IOFree(_adapter, sizeof(NVRMOpenAdapter));
        _adapter = nullptr;
    }

    if (_pciDevice != nullptr) {
        if (_pciDevice->isOpen(this)) {
            _pciDevice->close(this);
        }
        OSSafeReleaseNULL(_pciDevice);
    }
}

void NVRMOpen::stop(IOService *provider) {
    teardown();
    super::stop(provider);
}

void NVRMOpen::free() {
    super::free();
}

IOReturn NVRMOpen::setPowerState(unsigned long powerStateOrdinal, IOService *whatDevice) {
    (void)whatDevice;
    if (_adapter != nullptr && _adapter->rmAdapterInit) {
        if (powerStateOrdinal == 0) {
            rm_power_management(nullptr, &_adapter->nv, NV_PM_ACTION_STANDBY);
        } else {
            rm_power_management(nullptr, &_adapter->nv, NV_PM_ACTION_RESUME);
        }
    }
    return kIOPMAckImplied;
}

bool NVRMOpen::mapPciBars() {
    static const UInt8 kBarRegs[NV_GPU_NUM_BARS] = {
        kIOPCIConfigBaseAddress0,
        kIOPCIConfigBaseAddress1,
        kIOPCIConfigBaseAddress3,
    };
    static const IOOptionBits kBarCache[NV_GPU_NUM_BARS] = {
        kIOMapInhibitCache,
        kIOMapWriteCombineCache,
        kIOMapWriteCombineCache,
    };

    for (uint32_t i = 0; i < NV_GPU_NUM_BARS; ++i) {
        IOMemoryMap *map = _pciDevice->mapDeviceMemoryWithRegister(kBarRegs[i], kBarCache[i]);
        if (map == nullptr) {
            if (i == NV_GPU_BAR_INDEX_REGS || i == NV_GPU_BAR_INDEX_FB) {
                return false;
            }
            continue;
        }
        _adapter->barMaps[i] = map;
        nv_aperture_t *ap    = &_adapter->nv.bars[i];
        ap->cpu_address      = map->getPhysicalAddress();
        ap->size             = map->getLength();
        ap->offset           = kBarRegs[i];
        ap->map              = reinterpret_cast<NvU32 *>(map->getVirtualAddress());
        ap->map_u            = reinterpret_cast<nv_phwreg_t>(map->getVirtualAddress());
    }

    _adapter->nv.regs          = &_adapter->nv.bars[NV_GPU_BAR_INDEX_REGS];
    _adapter->nv.fb            = &_adapter->nv.bars[NV_GPU_BAR_INDEX_FB];
    _adapter->info.bar0PhysAddr = _adapter->nv.bars[NV_GPU_BAR_INDEX_REGS].cpu_address;
    _adapter->info.bar0Length   = _adapter->nv.bars[NV_GPU_BAR_INDEX_REGS].size;
    _adapter->info.bar1PhysAddr = _adapter->nv.bars[NV_GPU_BAR_INDEX_FB].cpu_address;
    _adapter->info.bar1Length   = _adapter->nv.bars[NV_GPU_BAR_INDEX_FB].size;
    _adapter->info.bar2PhysAddr = _adapter->nv.bars[NV_GPU_BAR_INDEX_IMEM].cpu_address;
    _adapter->info.bar2Length   = _adapter->nv.bars[NV_GPU_BAR_INDEX_IMEM].size;
    _adapter->info.vramSizeBytes = _adapter->info.bar1Length;
    return true;
}

void NVRMOpen::unmapPciBars() {
    if (_adapter == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < NV_GPU_NUM_BARS; ++i) {
        OSSafeReleaseNULL(_adapter->barMaps[i]);
        memset(&_adapter->nv.bars[i], 0, sizeof(nv_aperture_t));
    }
}

bool NVRMOpen::setupInterrupts() {
    int msiIndex = -1;
    for (int idx = 0; idx < 16; ++idx) {
        int intrType = 0;
        if (_pciDevice->getInterruptType(idx, &intrType) != kIOReturnSuccess) {
            break;
        }
        if ((intrType & kIOInterruptTypePCIMessaged) != 0) {
            msiIndex = idx;
            break;
        }
    }

    const int selectedIdx = (msiIndex >= 0) ? msiIndex : 0;
    if (msiIndex >= 0) {
        _adapter->nv.flags |= NV_FLAG_USES_MSI;
    }

    IOFilterInterruptEventSource *src = IOFilterInterruptEventSource::filterInterruptEventSource(
        this,
        &NVRMOpen::interruptHandler,
        &NVRMOpen::interruptFilter,
        _pciDevice,
        selectedIdx);
    if (src == nullptr) {
        return false;
    }
    if (_adapter->workLoop->addEventSource(src) != kIOReturnSuccess) {
        src->release();
        return false;
    }
    _adapter->intrSources[0] = src;
    _adapter->intrCount      = 1;
    src->enable();

    _adapter->rcTimer = IOTimerEventSource::timerEventSource(this, &NVRMOpen::rcTimerHandler);
    if (_adapter->rcTimer != nullptr) {
        _adapter->workLoop->addEventSource(_adapter->rcTimer);
    }
    return true;
}

void NVRMOpen::teardownInterrupts() {
    if (_adapter == nullptr) {
        return;
    }
    if (_adapter->rcTimer != nullptr) {
        _adapter->rcTimer->cancelTimeout();
        if (_adapter->workLoop != nullptr) {
            _adapter->workLoop->removeEventSource(_adapter->rcTimer);
        }
        OSSafeReleaseNULL(_adapter->rcTimer);
    }
    for (uint32_t i = 0; i < _adapter->intrCount; ++i) {
        if (_adapter->intrSources[i] != nullptr) {
            _adapter->intrSources[i]->disable();
            if (_adapter->workLoop != nullptr) {
                _adapter->workLoop->removeEventSource(_adapter->intrSources[i]);
            }
            OSSafeReleaseNULL(_adapter->intrSources[i]);
        }
    }
    _adapter->intrCount = 0;
}

bool NVRMOpen::interruptFilter(OSObject *owner, IOFilterInterruptEventSource *sender) {
    (void)sender;
    auto *self = OSDynamicCast(NVRMOpen, owner);
    // Allow interrupts as soon as RM private state and event locks exist so GSP boot RPCs work.
    if (self == nullptr || self->_adapter == nullptr || !self->_adapter->rmPrivateInit) {
        return false;
    }
    NvU32 needBottomHalf = 0;
    const NvBool handled = rm_isr(nullptr, &self->_adapter->nv, &needBottomHalf);
    return (handled != NV_FALSE && needBottomHalf != 0);
}

void NVRMOpen::interruptHandler(OSObject *owner, IOInterruptEventSource *sender, int count) {
    (void)sender;
    (void)count;
    auto *self = OSDynamicCast(NVRMOpen, owner);
    if (self == nullptr || self->_adapter == nullptr || !self->_adapter->rmPrivateInit) {
        return;
    }
    rm_isr_bh(nullptr, &self->_adapter->nv);
    rm_isr_bh_unlocked(nullptr, &self->_adapter->nv);
    if (self->_adapter->rmAdapterInit) {
        NVRMOpenRegistry::notifyAdapterEvents(self->_adapter, 0xFFFFFFFFU);
    }
}

void NVRMOpen::rcTimerHandler(OSObject *owner, IOTimerEventSource *sender) {
    auto *self = OSDynamicCast(NVRMOpen, owner);
    if (self == nullptr || self->_adapter == nullptr || !self->_adapter->rmAdapterInit) {
        return;
    }
    rm_run_rc_callback(nullptr, &self->_adapter->nv);
    if (self->_adapter->nv.rc_timer_enabled && sender != nullptr) {
        sender->setTimeoutMS(1000);
    }
}

bool NVRMOpen::bringupGspRm() {
    if (!NVRMOpenRegistry::retainGlobalRm()) {
        NVRM_LOG("rm_init_rm() failed");
        return false;
    }
    _rmGlobalRef = true;

    if (!rm_init_private_state(nullptr, &_adapter->nv)) {
        NVRM_LOG("rm_init_private_state() failed");
        return false;
    }
    rm_init_event_locks(nullptr, &_adapter->nv);
    _adapter->rmPrivateInit = true;

    if (!rm_init_adapter(nullptr, &_adapter->nv)) {
        NVRM_LOG("rm_init_adapter() failed (verify gsp_tu10x.bin/gsp_ga10x.bin in Contents/Resources)");
        return false;
    }
    _adapter->rmAdapterInit    = true;
    _adapter->nv.flags        |= NV_FLAG_INITIALIZED;
    _adapter->info.gspRmActive = 1;

    if (!NVRMOpenRegistry::rmClientInit(_adapter)) {
        NVRM_LOG("RMAPI kernel client initialization failed");
        return false;
    }
    return true;
}

void NVRMOpen::teardownGspRm() {
    if (_adapter != nullptr) {
        NVRMOpenRegistry::rmClientShutdown(_adapter);
        if (_adapter->rmAdapterInit) {
            rm_disable_adapter(nullptr, &_adapter->nv);
            rm_shutdown_adapter(nullptr, &_adapter->nv);
            _adapter->rmAdapterInit = false;
        }
        if (_adapter->rmPrivateInit) {
            rm_destroy_event_locks(nullptr, &_adapter->nv);
            rm_free_private_state(nullptr, &_adapter->nv);
            _adapter->rmPrivateInit = false;
        }
    }
    if (_rmGlobalRef) {
        NVRMOpenRegistry::releaseGlobalRm();
        _rmGlobalRef = false;
    }
}

void NVRMOpen::nvkmsEventCallback(const struct NvKmsKapiEvent *event) {
    if (event == nullptr || event->privateData == nullptr) {
        return;
    }
    auto *adapter = static_cast<NVRMOpenAdapter *>(event->privateData);
    switch (event->type) {
        case NVKMS_EVENT_TYPE_DPY_CHANGED:
        case NVKMS_EVENT_TYPE_DYNAMIC_DPY_CONNECTED:
            for (uint32_t i = 0; i < adapter->numHeads && i < NVKMS_KAPI_MAX_HEADS; ++i) {
                if (adapter->heads[i].framebuffer != nullptr) {
                    adapter->heads[i].framebuffer->handleHotplugEvent();
                }
            }
            break;

        case NVKMS_EVENT_TYPE_FLIP_OCCURRED:
            NVRMOpenRegistry::notifyAdapterEvents(adapter, 0xFFFFFFFFU);
            break;

        default:
            break;
    }
}

bool NVRMOpen::bringupNvkmsAndDisplay() {
    uint32_t headCount = 0;

    if (NVRMOpenRegistry::retainGlobalNvkms()) {
        _nvkmsRef = true;
        memset(&_adapter->nvkmsKapiTable, 0, sizeof(_adapter->nvkmsKapiTable));
        _adapter->nvkmsKapiTable.versionString = "";
        // libnv_modeset_kernel.a is statically linked; an initial mismatch writes its
        // compiled version string back into versionString for the second call.
        NvBool kapiOk = nvKmsKapiGetFunctionsTableInternal(&_adapter->nvkmsKapiTable);
        if (!kapiOk && _adapter->nvkmsKapiTable.versionString != nullptr) {
            kapiOk = nvKmsKapiGetFunctionsTableInternal(&_adapter->nvkmsKapiTable);
        }
        if (kapiOk) {
            struct NvKmsKapiAllocateDeviceParams devParams = {};
            devParams.gpuId         = _adapter->nv.gpu_id;
            devParams.privateData   = _adapter;
            devParams.eventCallback = &NVRMOpen::nvkmsEventCallback;
            _adapter->nvkmsKapiDevice = _adapter->nvkmsKapiTable.allocateDevice(&devParams);
            _adapter->nvkmsKapiReady  = (_adapter->nvkmsKapiDevice != nullptr);

            if (_adapter->nvkmsKapiReady) {
                const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
                struct NvKmsKapiDevice *dev = _adapter->nvkmsKapiDevice;

                if (kapi.grabOwnership != nullptr && kapi.grabOwnership(dev)) {
                    _adapter->nvkmsOwnerHeld = true;
                }
                if (kapi.getDeviceResourcesInfo != nullptr) {
                    struct NvKmsKapiDeviceResourcesInfo resInfo = {};
                    if (kapi.getDeviceResourcesInfo(dev, &resInfo) && resInfo.numHeads > 0) {
                        headCount = (resInfo.numHeads <= NVKMS_KAPI_MAX_HEADS)
                            ? resInfo.numHeads
                            : NVKMS_KAPI_MAX_HEADS;
                    }
                }
            }
        }
    }

    // Fall back to a single framebuffer head if NVKMS is unavailable but this GPU owns the boot console.
    if (headCount == 0 && _adapter->info.bar1PhysAddr != 0 && _adapter->info.bar1Length != 0) {
        PE_Video consoleInfo = {};
        IOPlatformExpert *platform = getPlatform();
        if (platform != nullptr && platform->getConsoleInfo(&consoleInfo) == kIOReturnSuccess &&
            consoleInfo.v_baseAddr != 0) {
            const uint64_t cBase = static_cast<uint64_t>(consoleInfo.v_baseAddr);
            const uint64_t bar1  = _adapter->info.bar1PhysAddr;
            if (cBase >= bar1 && cBase < (bar1 + _adapter->info.bar1Length)) {
                headCount = 1;
            }
        }
    }

    _adapter->info.displayConnectedMask = 0;
    if (headCount == 0) {
        _adapter->numHeads = 0;
        NVRM_LOG("Display bringup: heads=0 (no display engine or console aperture)");
        return _adapter->nvkmsKapiReady;
    }

    // Attach all hardware heads; heads without a connected display stay in kOfflineModeId until hotplug.
    _adapter->numHeads = headCount;
    for (uint32_t h = 0; h < headCount && h < NVKMS_KAPI_MAX_HEADS; ++h) {
        NVDisplayFramebuffer *fb = NVDisplayFramebuffer::withAdapter(_adapter, h);
        if (fb != nullptr) {
            if (fb->attach(this)) {
                if (fb->start(this)) {
                    _framebuffers[_fbCount++]      = fb;
                    _adapter->heads[h].framebuffer = fb;
                    fb->registerService();
                } else {
                    fb->detach(this);
                    fb->release();
                }
            } else {
                fb->release();
            }
        }
    }

    if (_adapter->nvkmsKapiReady && _adapter->nvkmsKapiDevice != nullptr &&
        _adapter->nvkmsKapiTable.declareEventInterest != nullptr) {
        const NvU32 mask =
            (1U << NVKMS_EVENT_TYPE_DPY_CHANGED) |
            (1U << NVKMS_EVENT_TYPE_DYNAMIC_DPY_CONNECTED) |
            (1U << NVKMS_EVENT_TYPE_FLIP_OCCURRED);
        _adapter->nvkmsKapiTable.declareEventInterest(_adapter->nvkmsKapiDevice, mask);
    }

    NVRM_LOG("Display bringup: heads=%u, connectedMask=0x%x",
        _fbCount, _adapter->info.displayConnectedMask);
    return _adapter->nvkmsKapiReady;
}

void NVRMOpen::teardownNvkmsAndDisplay() {
    if (_adapter != nullptr) {
        for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
            _adapter->heads[h].framebuffer = nullptr;
        }
        _adapter->numHeads = 0;
    }

    for (uint32_t i = 0; i < _fbCount; ++i) {
        if (_framebuffers[i] != nullptr) {
            _framebuffers[i]->stop(this);
            _framebuffers[i]->detach(this);
            OSSafeReleaseNULL(_framebuffers[i]);
        }
    }
    _fbCount = 0;

    if (_adapter != nullptr && _adapter->nvkmsKapiReady) {
        const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
        struct NvKmsKapiDevice *dev = _adapter->nvkmsKapiDevice;
        if (dev != nullptr) {
            for (uint32_t h = 0; h < NVKMS_KAPI_MAX_HEADS; ++h) {
                if (_adapter->heads[h].flipSurf != nullptr && kapi.destroySurface != nullptr) {
                    kapi.destroySurface(dev, _adapter->heads[h].flipSurf);
                    _adapter->heads[h].flipSurf = nullptr;
                }
                if (_adapter->heads[h].flipMem != nullptr && kapi.freeMemory != nullptr) {
                    kapi.freeMemory(dev, _adapter->heads[h].flipMem);
                    _adapter->heads[h].flipMem = nullptr;
                }
                if (_adapter->heads[h].scanoutSurf != nullptr && kapi.destroySurface != nullptr) {
                    kapi.destroySurface(dev, _adapter->heads[h].scanoutSurf);
                    _adapter->heads[h].scanoutSurf = nullptr;
                }
                if (_adapter->heads[h].scanoutMem != nullptr && kapi.freeMemory != nullptr) {
                    kapi.freeMemory(dev, _adapter->heads[h].scanoutMem);
                    _adapter->heads[h].scanoutMem = nullptr;
                }
                _adapter->heads[h].modeActive = false;
            }
            if (_adapter->nvkmsOwnerHeld && kapi.releaseOwnership != nullptr) {
                kapi.releaseOwnership(dev);
                _adapter->nvkmsOwnerHeld = false;
            }
            if (kapi.freeDevice != nullptr) {
                kapi.freeDevice(dev);
            }
        }
        _adapter->nvkmsKapiDevice = nullptr;
        _adapter->nvkmsKapiReady  = false;
    }
    if (_nvkmsRef) {
        NVRMOpenRegistry::releaseGlobalNvkms();
        _nvkmsRef = false;
    }
}

void NVRMOpen::publishGpuRegistryProperties() {
    _pciDevice->setProperty("model", _adapter->info.chipName);
    _pciDevice->setProperty("VRAM,totalMB", static_cast<uint64_t>(_adapter->info.vramSizeBytes >> 20), 32);
    _pciDevice->setProperty("NVDisplayConnectedMask", static_cast<uint64_t>(_adapter->info.displayConnectedMask), 32);
    _pciDevice->setProperty("NVRMArch", static_cast<uint64_t>(_adapter->info.arch), 32);
    _pciDevice->setProperty("NVRMSMVersion", static_cast<uint64_t>(_adapter->info.smVersion), 32);
    _pciDevice->setProperty("NVRMGspActive", _adapter->info.gspRmActive ? kOSBooleanTrue : kOSBooleanFalse);
}
