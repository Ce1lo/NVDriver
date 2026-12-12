//
// NVDisplayFramebuffer.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <string.h>
#include <kern/clock.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOPlatformExpert.h>
#include <IOKit/graphics/IOGraphicsInterfaceTypes.h>
#include <IOKit/pwr_mgt/IOPM.h>
#include <libkern/c++/OSArray.h>
#include <libkern/c++/OSData.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>
#include <pexpert/pexpert.h>

#include "NVRMOpen/NVDisplayFramebuffer.hpp"
#include "NVRMOpen/NVAGDC.hpp"

OSDefineMetaClassAndStructors(NVDADisplayFramebuffer, super);

static constexpr const char kNVPixelFormats[] = IO32BitDirectPixels "\0" kIO30BitDirectPixels "\0"
                                                                    "-16FR16FG16FB16\0";

static IOPMPowerState kNVFBPowerStates[3] {
    {kIOPMPowerStateVersion1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {kIOPMPowerStateVersion1, 0, 0, kIOPMPowerOn, 0, 0, 0, 0, 0, 0, 0, 0},
    {kIOPMPowerStateVersion1, kIOPMDeviceUsable, kIOPMPowerOn, kIOPMPowerOn, 0, 0, 0, 0, 0, 0, 0, 0},
};

static inline uint32_t alignPitch256(uint32_t width, uint32_t bytesPerPixel) {
    return ((width * bytesPerPixel) + 255U) & ~255U;
}

static inline NvS16 clampToS16(int32_t v) {
    if (v < -32768) {
        return -32768;
    }
    if (v > 32767) {
        return 32767;
    }
    return static_cast<NvS16>(v);
}

static inline uint16_t colorBpcToMask(uint32_t bpc) {
    if (bpc >= 12U) {
        return static_cast<uint16_t>(kIOBitsPerColorComponent12);
    }
    if (bpc >= 10U) {
        return static_cast<uint16_t>(kIOBitsPerColorComponent10);
    }
    return static_cast<uint16_t>(kIOBitsPerColorComponent8);
}

static void writeIdentityCscMatrix(struct NvKmsCscMatrix *out) {
    memset(out, 0, sizeof(*out));
    out->m[0][0] = 0x10000;
    out->m[1][1] = 0x10000;
    out->m[2][2] = 0x10000;
}

static void writeSwapRbCscMatrix(struct NvKmsCscMatrix *out) {
    memset(out, 0, sizeof(*out));
    out->m[0][2] = 0x10000;
    out->m[1][1] = 0x10000;
    out->m[2][0] = 0x10000;
}

static __attribute__((noinline)) void initHeadLayerCscDefaults(struct NvKmsKapiHeadRequestedConfig &hc,
                                                               const NVRMHeadDisplayState *preserveHead) {
    for (uint32_t l = 0U; l < NVKMS_KAPI_LAYER_MAX; ++l) {
        if (preserveHead != nullptr && l < NVRM_DISPLAY_MAX_FLIP_LAYERS && preserveHead->layerCscActive[l]) {
            hc.layerRequestedConfig[l].config.csc = preserveHead->layerCscMatrix[l];
        } else {
            writeIdentityCscMatrix(&hc.layerRequestedConfig[l].config.csc);
        }
        hc.layerRequestedConfig[l].config.cscUseMain = NV_FALSE;
    }
}

static __attribute__((noinline)) IOReturn allocAndMapScanoutSurface(NVRMOpenAdapter *adapter,
                                                                    struct NvKmsKapiDevice *dev,
                                                                    uint32_t width,
                                                                    uint32_t height,
                                                                    IOIndex depth,
                                                                    struct NvKmsKapiMemory **outMem,
                                                                    struct NvKmsKapiSurface **outSurf,
                                                                    void **outMapCpu,
                                                                    uint64_t *outBar1Phys,
                                                                    uint64_t *outBar1Len) {
    const struct NvKmsKapiFunctionsTable &kapi = adapter->nvkmsKapiTable;
    const uint32_t bytesPerPixel = (depth == 2) ? 8U : 4U;
    const uint32_t pitch = alignPitch256(width, bytesPerPixel);
    const enum NvKmsSurfaceMemoryFormat format =
        (depth == 2) ? NvKmsSurfaceMemoryFormatRF16GF16BF16AF16
                     : ((depth == 1) ? NvKmsSurfaceMemoryFormatA2B10G10R10 : NvKmsSurfaceMemoryFormatA8R8G8B8);
    const uint64_t surfSize = static_cast<uint64_t>(pitch) * static_cast<uint64_t>(height);
    NvU8 compressible = 0;
    struct NvKmsKapiAllocateMemoryParams memParams {};
    memParams.layout = NvKmsSurfaceMemoryLayoutPitch;
    memParams.type = NVKMS_KAPI_ALLOCATION_TYPE_SCANOUT;
    memParams.size = (surfSize + 4095ULL) & ~4095ULL;
    memParams.noDisplayCaching = NV_FALSE;
    memParams.useVideoMemory = NV_TRUE;
    memParams.compressible = &compressible;

    struct NvKmsKapiMemory *newMem = kapi.allocateMemory(dev, &memParams);
    if (newMem == nullptr) {
        return kIOReturnNoMemory;
    }

    struct NvKmsKapiCreateSurfaceParams surfParams {};
    surfParams.planes[0].memory = newMem;
    surfParams.planes[0].offset = 0;
    surfParams.planes[0].pitch = pitch;
    surfParams.width = width;
    surfParams.height = height;
    surfParams.format = format;
    surfParams.explicit_layout = NV_TRUE;
    surfParams.layout = NvKmsSurfaceMemoryLayoutPitch;

    struct NvKmsKapiSurface *newSurf = kapi.createSurface(dev, &surfParams);
    if (newSurf == nullptr) {
        if (kapi.freeMemory != nullptr) {
            kapi.freeMemory(dev, newMem);
        }
        return kIOReturnNoResources;
    }

    // Keep linear scanout BAR1-mapped across active modes so kIOFBVRAMMemory + fVramMapOffset remains valid.
    void *newMapCpu = nullptr;
    uint64_t newBar1Phys = 0;
    uint64_t newBar1Len = 0;
    if (kapi.mapMemory != nullptr &&
        kapi.mapMemory(dev, newMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, &newMapCpu) &&
        newMapCpu != nullptr) {
        if (!NVRMOpenRegistry::lookupKernelMappingPhys(newMapCpu, &newBar1Phys, &newBar1Len) ||
            newBar1Phys < adapter->info.bar1PhysAddr ||
            memParams.size > adapter->info.bar1Length ||
            (newBar1Phys - adapter->info.bar1PhysAddr) > (adapter->info.bar1Length - memParams.size)) {
            if (kapi.unmapMemory != nullptr) {
                kapi.unmapMemory(dev, newMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, newMapCpu);
            }
            newMapCpu = nullptr;
            newBar1Phys = 0;
            newBar1Len = 0;
        } else {
            const size_t zeroBytes = static_cast<size_t>((memParams.size <= newBar1Len) ? memParams.size : newBar1Len);
            memset(newMapCpu, 0, zeroBytes);
            __asm__ volatile("sfence" ::: "memory");
            newBar1Len = zeroBytes;
        }
    }

    *outMem = newMem;
    *outSurf = newSurf;
    *outMapCpu = newMapCpu;
    *outBar1Phys = newBar1Phys;
    *outBar1Len = newBar1Len;
    return kIOReturnSuccess;
}

static __attribute__((noinline)) void populatePreservedHeadsForModeset(NVRMOpenAdapter *adapter,
                                                                       uint32_t targetHead,
                                                                       NVRMDisplayFlipScratch *scratch) {
    scratch->cfg.headsMask = (1U << adapter->numHwHeads) - 1U;
    for (uint32_t h = 0; h < adapter->numHwHeads && h < NVKMS_KAPI_MAX_HEADS; ++h) {
        if (h == targetHead) {
            continue;
        }
        struct NvKmsKapiHeadRequestedConfig &ohc = scratch->cfg.headRequestedConfig[h];
        const NVRMHeadDisplayState &oh = adapter->heads[h];
        if (oh.modeActive && !oh.dpmsOff && oh.activeDisplay != 0) {
            initHeadLayerCscDefaults(ohc, &oh);
            ohc.modeSetConfig.bActive = NV_TRUE;
            ohc.modeSetConfig.numDisplays = 1;
            ohc.modeSetConfig.displays[0] = oh.activeDisplay;
            ohc.modeSetConfig.mode = oh.activeMode;
            ohc.modeSetConfig.vrrEnabled = oh.vrrEnabled ? NV_TRUE : NV_FALSE;
            ohc.modeSetConfig.olutFpNormScale = NVKMS_OLUT_FP_NORM_SCALE_DEFAULT;
            ohc.modeSetConfig.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
            ohc.modeSetConfig.colorBpc =
                (oh.colorBpc != 0U) ? oh.colorBpc : NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_UNKNOWN;
            ohc.flags.activeChanged = NV_TRUE;
            ohc.flags.displaysChanged = NV_TRUE;
            ohc.flags.modeChanged = NV_TRUE;
            ohc.flags.olutFpNormScaleChanged = NV_TRUE;
            if (oh.olutEnabled && oh.olutSurf[oh.olutSlot] != nullptr) {
                ohc.modeSetConfig.olut.enabled = NV_TRUE;
                ohc.modeSetConfig.olut.lutSurface = oh.olutSurf[oh.olutSlot];
                ohc.modeSetConfig.olut.offset = 0;
                ohc.modeSetConfig.olut.vssSegments = oh.olutVssSegments;
                ohc.modeSetConfig.olut.lutEntries = oh.olutEntries;
                ohc.flags.olutChanged = NV_TRUE;
            }
            if (oh.cursorValid && oh.cursorVisible && oh.cursorSurf[oh.cursorSlot] != nullptr) {
                ohc.cursorRequestedConfig.surface = oh.cursorSurf[oh.cursorSlot];
                ohc.cursorRequestedConfig.compParams.compMode = NVKMS_COMPOSITION_BLENDING_MODE_PREMULT_ALPHA;
                ohc.cursorRequestedConfig.compParams.surfaceAlpha = 0U;
                ohc.cursorRequestedConfig.dstX = clampToS16(oh.cursorX);
                ohc.cursorRequestedConfig.dstY = clampToS16(oh.cursorY);
                ohc.cursorRequestedConfig.flags.surfaceChanged = NV_TRUE;
                ohc.cursorRequestedConfig.flags.dstXYChanged = NV_TRUE;
            }
            struct NvKmsKapiSurface *ohSurf = (oh.flipSurf != nullptr) ? oh.flipSurf : oh.scanoutSurf;
            if (ohSurf != nullptr) {
                struct NvKmsKapiLayerRequestedConfig &op = ohc.layerRequestedConfig[NVKMS_KAPI_LAYER_PRIMARY_IDX];
                const uint32_t ohSrcW =
                    (oh.activeScanoutWidth > 0U) ? oh.activeScanoutWidth : oh.activeMode.timings.hVisible;
                const uint32_t ohSrcH =
                    (oh.activeScanoutHeight > 0U) ? oh.activeScanoutHeight : oh.activeMode.timings.vVisible;
                const uint32_t ohDstW = (oh.activeMode.timings.hVisible > 0U) ? oh.activeMode.timings.hVisible : ohSrcW;
                const uint32_t ohDstH = (oh.activeMode.timings.vVisible > 0U) ? oh.activeMode.timings.vVisible : ohSrcH;
                op.config.surface = ohSurf;
                op.config.compParams.compMode = NVKMS_COMPOSITION_BLENDING_MODE_OPAQUE;
                op.config.minPresentInterval = 1;
                op.config.srcWidth = static_cast<NvU16>(ohSrcW);
                op.config.srcHeight = static_cast<NvU16>(ohSrcH);
                op.config.dstWidth = static_cast<NvU16>(ohDstW);
                op.config.dstHeight = static_cast<NvU16>(ohDstH);
                op.flags.surfaceChanged = NV_TRUE;
                op.flags.srcXYChanged = NV_TRUE;
                op.flags.srcWHChanged = NV_TRUE;
                op.flags.dstXYChanged = NV_TRUE;
                op.flags.dstWHChanged = NV_TRUE;
                op.flags.cscChanged = NV_TRUE;
                if (oh.layerFmtSwapActive[NVKMS_KAPI_LAYER_PRIMARY_IDX]) {
                    writeSwapRbCscMatrix(&op.config.matrixOverrides.fmtCtm);
                    op.config.matrixOverrides.enabled.fmtCtm = NV_TRUE;
                } else {
                    op.config.matrixOverrides.enabled.fmtCtm = NV_FALSE;
                }
                op.flags.matrixOverridesChanged = NV_TRUE;
                if (oh.layerWasFp16[NVKMS_KAPI_LAYER_PRIMARY_IDX]) {
                    op.config.inputTf = NVKMS_INPUT_TF_LINEAR;
                    op.flags.inputTfChanged = NV_TRUE;
                }
            }
        } else {
            initHeadLayerCscDefaults(ohc, nullptr);
            ohc.modeSetConfig.bActive = NV_FALSE;
            ohc.modeSetConfig.numDisplays = 0;
            ohc.modeSetConfig.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
            ohc.flags.activeChanged = NV_TRUE;
            ohc.flags.displaysChanged = NV_TRUE;
        }
    }
}

class NVNvkmsDeviceRef {
public:
    explicit NVNvkmsDeviceRef(NVRMOpenAdapter *adapter) : _adapter(adapter), _dev(nullptr) {
        if (_adapter != nullptr) {
            _dev = NVRMOpenRegistry::retainNvkmsDevice(_adapter);
        }
    }

    ~NVNvkmsDeviceRef() { release(); }

    void release() {
        if (_dev != nullptr && _adapter != nullptr) {
            _dev = nullptr;
            NVRMOpenRegistry::releaseNvkmsDevice(_adapter);
        }
    }

    struct NvKmsKapiDevice *get() const { return _dev; }

    NVNvkmsDeviceRef(const NVNvkmsDeviceRef &) = delete;
    NVNvkmsDeviceRef &operator=(const NVNvkmsDeviceRef &) = delete;

private:
    NVRMOpenAdapter *_adapter;
    struct NvKmsKapiDevice *_dev;
};

struct NVProbeTopologyScratch {
    struct NvKmsKapiDynamicDisplayParams dyn;
    struct NvKmsKapiStaticDisplayInfo prevSi;
    struct NvKmsKapiStaticDisplayInfo filtSi;
    struct NvKmsKapiStaticDisplayInfo si;
    struct NvKmsKapiStaticDisplayInfo chosenStatic;
    struct NvKmsKapiDisplayMode kapiMode;
    NvKmsKapiDisplay displays[16];
    NvKmsKapiConnector otherConnectors[NVKMS_KAPI_MAX_HEADS];
};

static uint32_t findConnectorInfo(const NVRMOpenAdapter *adapter,
                                  NvKmsKapiConnector handle,
                                  const NVRMConnectorEntry **outEntry) {
    if (adapter == nullptr || handle == 0) {
        return 0U;
    }
    for (uint32_t i = 0; i < adapter->connectorCount; ++i) {
        if (adapter->connectors[i].handle == handle) {
            if (outEntry != nullptr) {
                *outEntry = &adapter->connectors[i];
            }
            return adapter->connectors[i].portId;
        }
    }
    return 0U;
}

static bool connectorsIncompatible(const NVRMOpenAdapter *adapter, NvKmsKapiConnector a, NvKmsKapiConnector b) {
    if (adapter == nullptr || a == 0 || b == 0) {
        return false;
    }
    if (a == b) {
        return true;
    }
    const NVRMConnectorEntry *ea = nullptr;
    const NVRMConnectorEntry *eb = nullptr;
    (void)findConnectorInfo(adapter, a, &ea);
    (void)findConnectorInfo(adapter, b, &eb);
    if (ea != nullptr && eb != nullptr) {
        if (ea->physicalIndex == eb->physicalIndex) {
            return true;
        }
        for (uint32_t i = 0; i < ea->numIncompatible; ++i) {
            if (ea->incompatibleHandles[i] == b) {
                return true;
            }
        }
        for (uint32_t i = 0; i < eb->numIncompatible; ++i) {
            if (eb->incompatibleHandles[i] == a) {
                return true;
            }
        }
    }
    return false;
}

NVDADisplayFramebuffer *NVDADisplayFramebuffer::withAdapter(NVRMOpenAdapter *adapter, uint32_t headIndex) {
    if (adapter == nullptr || headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return nullptr;
    }
    auto *fb = OSTypeAlloc(NVDADisplayFramebuffer);
    if (fb == nullptr) {
        return nullptr;
    }
    if (!fb->init()) {
        fb->release();
        return nullptr;
    }
    fb->_fbLock = IOLockAlloc();
    fb->_vblLock = IOSimpleLockAlloc();
    fb->_modes = static_cast<NVDisplayModeEntry *>(IOMallocZero(sizeof(NVDisplayModeEntry) * kMaxDisplayModes));
    fb->_detailedModes =
        static_cast<NVDetailedModeEntry *>(IOMallocZero(sizeof(NVDetailedModeEntry) * kMaxDetailedModes));
    fb->_gammaCache = static_cast<uint16_t *>(IOMallocZero(sizeof(uint16_t) * 3U * kMaxGammaEntries));
    if (fb->_fbLock == nullptr ||
        fb->_vblLock == nullptr ||
        fb->_modes == nullptr ||
        fb->_detailedModes == nullptr ||
        fb->_gammaCache == nullptr) {
        fb->release();
        return nullptr;
    }
    fb->_adapter = adapter;
    fb->_headIndex = headIndex;
    return fb;
}

void NVDADisplayFramebuffer::free() {
    if (_offlineVramMem != nullptr && _adapter != nullptr) {
        NVRMOpenRegistry::rmMemoryRelease(_adapter, _offlineVramMem);
        _offlineVramMem = nullptr;
    }
    _offlineVramPhys = 0;
    _offlineVramSize = 0;
    if (_gammaCache != nullptr) {
        IOFree(_gammaCache, sizeof(uint16_t) * 3U * kMaxGammaEntries);
        _gammaCache = nullptr;
    }
    if (_detailedModes != nullptr) {
        IOFree(_detailedModes, sizeof(NVDetailedModeEntry) * kMaxDetailedModes);
        _detailedModes = nullptr;
    }
    if (_modes != nullptr) {
        IOFree(_modes, sizeof(NVDisplayModeEntry) * kMaxDisplayModes);
        _modes = nullptr;
    }
    if (_vblLock != nullptr) {
        IOSimpleLockFree(_vblLock);
        _vblLock = nullptr;
    }
    if (_fbLock != nullptr) {
        IOLockFree(_fbLock);
        _fbLock = nullptr;
    }
    _adapter = nullptr;
    super::free();
}

unsigned long NVDADisplayFramebuffer::initialPowerStateForDomainState(IOPMPowerFlags domainState) {
    return (domainState & kIOPMPowerOn) ? 2UL : 0UL;
}

unsigned long NVDADisplayFramebuffer::powerStateForDomainState(IOPMPowerFlags capabilities) {
    return (capabilities & kIOPMPowerOn) ? getPowerState() : 0UL;
}

bool NVDADisplayFramebuffer::start(IOService *provider) {
    if (provider) {
        // Publish dependent ID/index before IOFramebuffer::start() links the shared IOFBController.
        setProperty(kIOFBDependentIDKey, provider->getRegistryEntryID(), 64);
        setProperty(kIOFBDependentIndexKey, static_cast<uint64_t>(_headIndex), 32);
    }
    if (_adapter && !_offlineVramMem) {
        // Dedicated immutable 64 KiB BAR1 backing keeps getVRAMRange() valid across mode changes without PAT aliasing.
        NVRMMemoryDesc desc {};
        NVRMMemoryHandle *mem = nullptr;
        const uint32_t memFlags = NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_CPU_VISIBLE | NVRM_MEM_FLAG_CONTIGUOUS;
        if (NVRMOpenRegistry::rmMemoryAlloc(_adapter, kOfflineVramBytes, memFlags, &mem, &desc) == kIOReturnSuccess &&
            mem &&
            desc.bar1BusAddr != 0 &&
            desc.sizeBytes != 0) {
            _offlineVramMem = mem;
            _offlineVramPhys = static_cast<IOPhysicalAddress>(desc.bar1BusAddr);
            _offlineVramSize = desc.sizeBytes;
        } else if (mem) {
            NVRMOpenRegistry::rmMemoryRelease(_adapter, mem);
        }
    }

    // Detect UEFI boot console ownership independently of NVKMS mode count so head 0 reports isConsoleDevice().
    if (_headIndex == 0 && _adapter != nullptr) {
        PE_Video consoleInfo {};
        if (NVRMOpenRegistry::adapterOwnsBootConsole(_adapter, &consoleInfo)) {
            _ownsBootConsole = true;
        }
    }

    refreshDisplayState(0, false);

    if (!super::start(provider)) {
        if (_offlineVramMem && _adapter) {
            NVRMOpenRegistry::rmMemoryRelease(_adapter, _offlineVramMem);
            _offlineVramMem = nullptr;
            _offlineVramPhys = 0;
            _offlineVramSize = 0;
        }
        return false;
    }
    return true;
}

void NVDADisplayFramebuffer::stop(IOService *provider) {
    NVHeadTeardownHandles td {};
    {
        NVScopedLock fbGuard(_fbLock);
        unregisterVblankLocked();
        if (_vblLock != nullptr) {
            const IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
            _vblIntr.proc = nullptr;
            _vblIntr.target = nullptr;
            _vblIntr.ref = nullptr;
            _vblIntr.enabled = false;
            IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
        }
        _connectIntr.proc = nullptr;
        _connectIntr.target = nullptr;
        _connectIntr.ref = nullptr;
        _connectIntr.enabled = false;
        disableNvkmsHeadLocked(&td);
    }
    releaseHeadTeardownHandles(td);

    // Let IOFramebuffer and accelerator tear down any fVramMap before freeing _offlineVramMem.
    super::stop(provider);
    NVRMMemoryHandle *dropMem = nullptr;
    {
        NVScopedLock fbGuard(_fbLock);
        dropMem = _offlineVramMem;
        _offlineVramMem = nullptr;
        _offlineVramPhys = 0;
        _offlineVramSize = 0;
    }
    if (dropMem && _adapter) {
        NVRMOpenRegistry::rmMemoryRelease(_adapter, dropMem);
    }
}

void NVDADisplayFramebuffer::dispatchVblankInterrupt(uint64_t timestamp) {
    if (_vblLock == nullptr) {
        return;
    }
    IOFBInterruptProc proc = nullptr;
    OSObject *target = nullptr;
    void *ref = nullptr;
    bool enabled = false;
    const IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
    proc = _vblIntr.proc;
    target = _vblIntr.target;
    ref = _vblIntr.ref;
    enabled = _vblIntr.enabled;
    IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
    if (enabled && proc != nullptr) {
        proc(target, ref);
    }
    if (_adapter != nullptr) {
        NVRMOpenRegistry::nvkmsNotifyHeadEvent(_adapter, _headIndex, NVRM_DISPLAY_EVENT_VBLANK, timestamp);
    }
}

void NVDADisplayFramebuffer::nvkmsVblankCallback(NvU64 clientData, NvU64 timestamp) {
    auto *self = reinterpret_cast<NVDADisplayFramebuffer *>(static_cast<uintptr_t>(clientData));
    if (self != nullptr) {
        self->dispatchVblankInterrupt(timestamp);
    }
}

void NVDADisplayFramebuffer::rmVblankCallback(void *parm1, void *parm2) {
    (void)parm2;
    auto *self = static_cast<NVDADisplayFramebuffer *>(parm1);
    if (self != nullptr) {
        uint64_t nowNs = 0;
        clock_get_uptime(&nowNs);
        self->dispatchVblankInterrupt(nowNs);
    }
}

void NVDADisplayFramebuffer::unregisterVblankLocked() {
    struct NvKmsKapiVblankIntrCallback *handle = _vblIntr.vblankHandle;
    _vblIntr.vblankHandle = nullptr;
    const NvHandle rmHandle = _vblIntr.rmVblankHandle;
    _vblIntr.rmVblankHandle = 0;
    if (_vblLock != nullptr) {
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
        _vblIntr.enabled = false;
        IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
    }
    if (handle != nullptr && _adapter != nullptr) {
        NVNvkmsDeviceRef devRef(_adapter);
        struct NvKmsKapiDevice *dev = devRef.get();
        if (dev != nullptr &&
            !__atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE) &&
            _adapter->nvkmsKapiTable.unregisterVblankIntrCallback != nullptr) {
            _adapter->nvkmsKapiTable.unregisterVblankIntrCallback(dev, _headIndex, handle);
        }
    }
    if (rmHandle != 0 && _adapter != nullptr) {
        NVRMOpenRegistry::rmUnregisterVblankCallback(_adapter, rmHandle);
    }
}

bool NVDADisplayFramebuffer::probeTopologyFromNvkms(NvKmsKapiDisplay filterDisplay,
                                                    NVDisplayTopologySnapshot *outSnap) {
    if (_adapter == nullptr ||
        outSnap == nullptr ||
        _headIndex >= _adapter->numHwHeads ||
        _adapter->displayTopologyLock == nullptr) {
        return false;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return false;
    }
    memset(outSnap, 0, sizeof(*outSnap));

    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    if (kapi.getDisplays == nullptr || kapi.getDynamicDisplayInfo == nullptr) {
        return false;
    }

    auto *scratch = static_cast<NVProbeTopologyScratch *>(IOMallocZero(sizeof(NVProbeTopologyScratch)));
    if (scratch == nullptr) {
        return false;
    }

    bool probed = false;
    do {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        if (!_adapter->nvkmsKapiReady ||
            _adapter->nvkmsKapiDevice != dev ||
            __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
            break;
        }
        const NvKmsKapiDisplay prevAssigned = _adapter->headAssignedDisplay[_headIndex];

        // Skip untouched active heads when an unrelated display fires a hotplug event.
        if (filterDisplay != 0 && prevAssigned != 0 && prevAssigned != filterDisplay) {
            if (kapi.getStaticDisplayInfo != nullptr &&
                kapi.getStaticDisplayInfo(dev, prevAssigned, &scratch->prevSi) &&
                kapi.getStaticDisplayInfo(dev, filterDisplay, &scratch->filtSi) &&
                !connectorsIncompatible(_adapter, scratch->prevSi.connectorHandle, scratch->filtSi.connectorHandle)) {
                break;
            }
        }

        NvU32 numDisplays = 0;
        if (!kapi.getDisplays(dev, &numDisplays, nullptr) || numDisplays == 0) {
            _adapter->headAssignedDisplay[_headIndex] = 0;
            for (uint32_t p = 0; p < _adapter->physicalPortCount; ++p) {
                NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[p];
                if (pe.boundHead == static_cast<int32_t>(_headIndex)) {
                    pe.boundHead = -1;
                    pe.connected = false;
                    pe.connectedDisplay = 0;
                    pe.activeSignalFormat = NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
                }
            }
            probed = true;
            break;
        }
        if (numDisplays > 16U) {
            numDisplays = 16U;
        }
        if (!kapi.getDisplays(dev, &numDisplays, scratch->displays)) {
            break;
        }

        // Check which connector handles are currently claimed by other heads to avoid DP++ / resource conflicts.
        for (uint32_t h = 0; h < _adapter->numHwHeads && h < NVKMS_KAPI_MAX_HEADS; ++h) {
            if (h == _headIndex) {
                continue;
            }
            const NvKmsKapiDisplay otherDpy = _adapter->headAssignedDisplay[h];
            if (otherDpy != 0 && kapi.getStaticDisplayInfo != nullptr) {
                memset(&scratch->si, 0, sizeof(scratch->si));
                if (kapi.getStaticDisplayInfo(dev, otherDpy, &scratch->si)) {
                    scratch->otherConnectors[h] = scratch->si.connectorHandle;
                }
            }
        }

        NvKmsKapiDisplay chosenDisplay = 0;
        bool chosenValid = false;

        for (uint32_t pass = 0; pass < 2U && !chosenValid; ++pass) {
            for (NvU32 i = 0; i < numDisplays; ++i) {
                const NvKmsKapiDisplay dpy = scratch->displays[i];
                if (pass == 0 && (prevAssigned == 0 || dpy != prevAssigned)) {
                    continue;
                }
                if (pass == 1 && dpy == prevAssigned) {
                    continue;
                }

                // Skip displays already bound to another head.
                bool claimedByOther = false;
                for (uint32_t h = 0; h < _adapter->numHwHeads && h < NVKMS_KAPI_MAX_HEADS; ++h) {
                    if (h != _headIndex && _adapter->headAssignedDisplay[h] == dpy) {
                        claimedByOther = true;
                        break;
                    }
                }
                if (claimedByOther) {
                    continue;
                }

                memset(&scratch->si, 0, sizeof(scratch->si));
                if (kapi.getStaticDisplayInfo != nullptr) {
                    if (!kapi.getStaticDisplayInfo(dev, dpy, &scratch->si)) {
                        continue;
                    }
                    if (scratch->si.headMask != 0 && (scratch->si.headMask & (1U << _headIndex)) == 0) {
                        continue;
                    }
                    bool conflict = false;
                    for (uint32_t h = 0; h < _adapter->numHwHeads && h < NVKMS_KAPI_MAX_HEADS; ++h) {
                        if (h != _headIndex &&
                            scratch->otherConnectors[h] != 0 &&
                            connectorsIncompatible(
                                _adapter, scratch->si.connectorHandle, scratch->otherConnectors[h])) {
                            conflict = true;
                            break;
                        }
                    }
                    if (conflict) {
                        continue;
                    }
                }

                memset(&scratch->dyn, 0, sizeof(scratch->dyn));
                scratch->dyn.handle = dpy;
                if (!kapi.getDynamicDisplayInfo(dev, &scratch->dyn) || !scratch->dyn.connected) {
                    continue;
                }

                chosenDisplay = dpy;
                scratch->chosenStatic = scratch->si;
                chosenValid = true;
                break;
            }
        }

        if (chosenValid) {
            _adapter->headAssignedDisplay[_headIndex] = chosenDisplay;
            outSnap->connected = true;
            outSnap->displayHandle = chosenDisplay;
            outSnap->connectorHandle = scratch->chosenStatic.connectorHandle;
            outSnap->vrrSupported = (scratch->dyn.vrrSupported != NV_FALSE);
            outSnap->maxWidth = scratch->dyn.maxWidthInPixels;
            outSnap->maxHeight = scratch->dyn.maxHeightInPixels;
            if (scratch->dyn.edid.bufferSize > 0) {
                outSnap->edidLength = (scratch->dyn.edid.bufferSize <= NVKMS_KAPI_EDID_BUFFER_SIZE)
                                          ? scratch->dyn.edid.bufferSize
                                          : NVKMS_KAPI_EDID_BUFFER_SIZE;
                memcpy(outSnap->edidData, scratch->dyn.edid.buffer, outSnap->edidLength);
            }

            const NVRMConnectorEntry *ce = nullptr;
            outSnap->portId = findConnectorInfo(_adapter, scratch->chosenStatic.connectorHandle, &ce);
            if (ce != nullptr) {
                outSnap->physicalIndex = ce->physicalIndex;
                outSnap->signalFormat = ce->signalFormat;
                outSnap->connectorType = ce->type;
            }

            for (uint32_t p = 0; p < _adapter->physicalPortCount; ++p) {
                NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[p];
                if (pe.boundHead == static_cast<int32_t>(_headIndex) && pe.portId != outSnap->portId) {
                    pe.boundHead = -1;
                    pe.connected = false;
                    pe.connectedDisplay = 0;
                    pe.activeSignalFormat = NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
                }
                if (pe.portId == outSnap->portId) {
                    pe.boundHead = static_cast<int32_t>(_headIndex);
                    pe.connected = true;
                    pe.connectedDisplay = chosenDisplay;
                    pe.activeSignalFormat = outSnap->signalFormat;
                }
            }

            if (kapi.getDisplayMode != nullptr) {
                for (NvU32 idx = 0; outSnap->modeCount < kMaxDisplayModes; ++idx) {
                    memset(&scratch->kapiMode, 0, sizeof(scratch->kapiMode));
                    NvBool valid = NV_FALSE;
                    NvBool preferred = NV_FALSE;
                    const int more =
                        kapi.getDisplayMode(dev, chosenDisplay, idx, &scratch->kapiMode, &valid, &preferred);
                    if (more < 0) {
                        break;
                    }
                    if (valid && scratch->kapiMode.timings.hVisible > 0 && scratch->kapiMode.timings.vVisible > 0) {
                        NVDisplayModeEntry &m = outSnap->modes[outSnap->modeCount];
                        memset(&m, 0, sizeof(m));
                        m.modeId = static_cast<IODisplayModeID>(outSnap->modeCount + 1U);
                        m.width = scratch->kapiMode.timings.hVisible;
                        m.height = scratch->kapiMode.timings.vVisible;
                        // NVKMS refreshRate is in milli-Hz; convert to 16.16 fixed-point Hz.
                        const uint64_t hz16_16 =
                            (static_cast<uint64_t>(scratch->kapiMode.timings.refreshRate) << 16) / 1000ULL;
                        m.refreshHz16_16 = (hz16_16 != 0) ? static_cast<uint32_t>(hz16_16) : (60U << 16);
                        m.pixelClockHz = scratch->kapiMode.timings.pixelClockHz;
                        m.strideBytes = alignPitch256(m.width, 4U);
                        m.hasKapiMode = true;
                        m.preferred = (preferred != NV_FALSE);
                        m.kapiMode = scratch->kapiMode;
                        outSnap->modeCount++;
                    }
                    if (more == 0) {
                        break;
                    }
                }
            }
            NVRM_DBG("head[%u]: display=0x%x port=%u fmt=%u edid=%uB modes=%u vrr=%u max=%ux%u",
                     _headIndex,
                     outSnap->displayHandle,
                     outSnap->portId,
                     static_cast<uint32_t>(outSnap->signalFormat),
                     outSnap->edidLength,
                     outSnap->modeCount,
                     outSnap->vrrSupported ? 1U : 0U,
                     outSnap->maxWidth,
                     outSnap->maxHeight);
        } else {
            _adapter->headAssignedDisplay[_headIndex] = 0;
            for (uint32_t p = 0; p < _adapter->physicalPortCount; ++p) {
                NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[p];
                if (pe.boundHead == static_cast<int32_t>(_headIndex)) {
                    pe.boundHead = -1;
                    pe.connected = false;
                    pe.connectedDisplay = 0;
                    pe.activeSignalFormat = NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
                }
            }
        }

        probed = true;
    } while (false);

    IOFree(scratch, sizeof(NVProbeTopologyScratch));
    return probed;
}

void NVDADisplayFramebuffer::applyTopologySnapshot(const NVDisplayTopologySnapshot &snap, bool *outChanged) {
    const bool prevConnected = _connected;
    const NvKmsKapiDisplay prevDisplay = _displayHandle;

    _connected = snap.connected;
    _vrrSupported = snap.vrrSupported;
    if (!_vrrSupported) {
        _vrrEnabled = false;
    }
    if (!_connected || prevDisplay != snap.displayHandle) {
        _detailedModeCount = 0;
    }
    _displayHandle = snap.displayHandle;
    _connectorHandle = snap.connectorHandle;
    _portId = snap.portId;
    _physicalIndex = snap.physicalIndex;
    _signalFormat = snap.signalFormat;
    _connectorType = snap.connectorType;
    _edidLength = snap.edidLength;
    if (_edidLength > 0) {
        memcpy(_edidData, snap.edidData, _edidLength);
    }
    _modeCount = (snap.modeCount <= kMaxDisplayModes) ? snap.modeCount : kMaxDisplayModes;
    if (_modeCount > 0) {
        memcpy(_modes, snap.modes, sizeof(NVDisplayModeEntry) * _modeCount);
    }
    _usingBootConsoleFallback = false;

    // Fall back to UEFI boot console geometry on head 0 only if NVKMS found no modes on a console-owning GPU.
    if (_modeCount == 0 && _ownsBootConsole && _adapter != nullptr) {
        PE_Video consoleInfo {};
        if (NVRMOpenRegistry::adapterOwnsBootConsole(_adapter, &consoleInfo)) {
            _usingBootConsoleFallback = true;
            _vramPhysBase = static_cast<IOPhysicalAddress>(consoleInfo.v_baseAddr);
            _vramApertureSz =
                static_cast<uint64_t>(consoleInfo.v_height) * static_cast<uint64_t>(consoleInfo.v_rowBytes);

            NVDisplayModeEntry &m = _modes[_modeCount++];
            memset(&m, 0, sizeof(m));
            m.modeId = 1;
            m.width = static_cast<uint32_t>(consoleInfo.v_width);
            m.height = static_cast<uint32_t>(consoleInfo.v_height);
            m.refreshHz16_16 = (60U << 16);
            m.pixelClockHz = m.width * m.height * 60U;
            m.strideBytes = (consoleInfo.v_rowBytes != 0) ? static_cast<uint32_t>(consoleInfo.v_rowBytes)
                                                          : alignPitch256(m.width, 4U);
            m.preferred = true;
        }
    }

    if (_modeCount > 0) {
        IODisplayModeID nextMode = _modes[0].modeId;
        for (uint32_t i = 0; i < _modeCount; ++i) {
            if (_modes[i].preferred) {
                nextMode = _modes[i].modeId;
                break;
            }
        }
        // Preserve the current mode ID when the same display remains attached and the mode still exists.
        if (prevConnected && prevDisplay == _displayHandle && findModeLocked(_currentModeId) != nullptr) {
            nextMode = _currentModeId;
        }
        _currentModeId = nextMode;
    } else {
        _currentModeId = kOfflineModeId;
        _vramPhysBase = 0;
        _vramApertureSz = 0;
    }

    if (_adapter != nullptr && _headIndex < NVKMS_KAPI_MAX_HEADS) {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
        head.activeConnector = _connectorHandle;
        head.activePortId = _portId;
        head.activePhysicalIndex = _physicalIndex;
        head.activeSignalFormat = _signalFormat;
        head.activeConnectorType = _connectorType;
        head.vrrSupported = _vrrSupported;
        if (!_vrrSupported) {
            head.vrrEnabled = false;
        }
    }

    if (outChanged != nullptr) {
        *outChanged = (prevConnected != _connected) || (prevDisplay != _displayHandle);
    }
}

void NVDADisplayFramebuffer::refreshDisplayState(NvKmsKapiDisplay filterDisplay,
                                                 bool notifyListeners,
                                                 bool forceNotify) {
    auto *snap = static_cast<NVDisplayTopologySnapshot *>(IOMallocZero(sizeof(NVDisplayTopologySnapshot)));
    if (snap == nullptr) {
        return;
    }

    const bool probed = probeTopologyFromNvkms(filterDisplay, snap);
    if (!probed) {
        IOFree(snap, sizeof(NVDisplayTopologySnapshot));
        return;
    }

    NVHeadTeardownHandles td {};
    IOFBInterruptProc proc = nullptr;
    OSObject *target = nullptr;
    void *ref = nullptr;
    bool intrEnabled = false;
    bool changed = false;
    uint8_t connectedMask = 0;
    bool updateAdapterMask = false;

    {
        NVScopedLock fbGuard(_fbLock);
        applyTopologySnapshot(*snap, &changed);
        if (!_connected && !_usingBootConsoleFallback) {
            disableNvkmsHeadLocked(&td);
        }
        proc = _connectIntr.proc;
        target = _connectIntr.target;
        ref = _connectIntr.ref;
        intrEnabled = _connectIntr.enabled;

        if (_adapter != nullptr) {
            NVScopedLock adapterGuard(_adapter->adapterLock);
            uint8_t nextMask = _adapter->info.displayConnectedMask;
            if (_connected || _usingBootConsoleFallback) {
                nextMask |= static_cast<uint8_t>(1U << _headIndex);
            } else {
                nextMask &= static_cast<uint8_t>(~(1U << _headIndex));
            }
            __atomic_store_n(&_adapter->info.displayConnectedMask, nextMask, __ATOMIC_RELEASE);
            connectedMask = nextMask;
            updateAdapterMask = true;
        }
    }

    IOFree(snap, sizeof(NVDisplayTopologySnapshot));
    releaseHeadTeardownHandles(td);

    if (updateAdapterMask && _adapter != nullptr) {
        if (_adapter->pciDevice != nullptr) {
            _adapter->pciDevice->setProperty("NVDisplayConnectedMask", static_cast<uint64_t>(connectedMask), 32);
        }
        if (notifyListeners && changed) {
            NVRMOpenRegistry::notifyAdapterEvents(_adapter, NVRM_EVENT_MASK_DISPLAY_HOTPLUG);
            NVRMOpenRegistry::nvkmsNotifyHeadEvent(_adapter, _headIndex, NVRM_DISPLAY_EVENT_HOTPLUG, connectedMask);
        }
    }
    if (notifyListeners && (changed || forceNotify) && intrEnabled && proc != nullptr) {
        proc(target, ref);
    }
}

void NVDADisplayFramebuffer::handleHotplugEvent(NvKmsKapiDisplay changedDisplay) {
    if (!_fbLock) {
        return;
    }
    refreshDisplayState(changedDisplay, true);
}

void NVDADisplayFramebuffer::clearTopologyAssignment() {
    if (_adapter == nullptr || _headIndex >= NVKMS_KAPI_MAX_HEADS || _adapter->displayTopologyLock == nullptr) {
        return;
    }
    NVScopedLock topoGuard(_adapter->displayTopologyLock);
    _adapter->headAssignedDisplay[_headIndex] = 0;
    for (uint32_t p = 0; p < _adapter->physicalPortCount; ++p) {
        NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[p];
        if (pe.boundHead == static_cast<int32_t>(_headIndex)) {
            pe.boundHead = -1;
            pe.connected = false;
            pe.connectedDisplay = 0;
            pe.activeSignalFormat = NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
        }
    }
}

void NVDADisplayFramebuffer::handleSystemWake() {
    if (!_fbLock) {
        return;
    }
    // nvKmsResume does not restore modes or re-probe HDMI; re-probe all displays and restore active mode.
    refreshDisplayState(0, true, true);
    NVScopedLock fbGuard(_fbLock);
    if (!_dpmsOff && _connected && _currentModeId != kOfflineModeId) {
        const NVDisplayModeEntry *m = findModeLocked(_currentModeId);
        if (m != nullptr) {
            (void)applyNvkmsMode(*m, _currentDepth);
        }
    }
}

bool NVDADisplayFramebuffer::isDisplayConnected() const {
    if (_fbLock == nullptr) {
        return false;
    }
    NVScopedLock fbGuard(_fbLock);
    return _connected || _usingBootConsoleFallback;
}

bool NVDADisplayFramebuffer::isVrrSupported() const {
    if (_fbLock == nullptr) {
        return false;
    }
    NVScopedLock fbGuard(_fbLock);
    return _vrrSupported;
}

NvKmsKapiDisplay NVDADisplayFramebuffer::getAssignedDisplayHandle() const {
    if (_fbLock == nullptr) {
        return 0;
    }
    NVScopedLock fbGuard(_fbLock);
    return _displayHandle;
}

bool NVDADisplayFramebuffer::copyAgdcLinkInfo(IODisplayModeID *outModeId,
                                              uint32_t *outPortId,
                                              bool *outActive,
                                              bool *outIsDp,
                                              struct NvKmsKapiDisplayModeTimings *outTimings,
                                              NvKmsKapiDisplay *outDisplayHandle,
                                              uint32_t *outColorBpc,
                                              bool *outHdrEnabled) {
    if (_fbLock == nullptr) {
        return false;
    }
    NVScopedLock fbGuard(_fbLock);
    const bool online = _connected || _usingBootConsoleFallback;
    if (outModeId != nullptr) {
        *outModeId = online ? _currentModeId : -1;
    }
    if (outPortId != nullptr) {
        *outPortId = _portId;
    }
    if (outActive != nullptr) {
        *outActive = online && (_currentModeId != kOfflineModeId) && !_dpmsOff;
    }
    if (outIsDp != nullptr) {
        *outIsDp = (_signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP);
    }
    if (outTimings != nullptr) {
        memset(outTimings, 0, sizeof(*outTimings));
        const NVDisplayModeEntry *m = findModeLocked(_currentModeId);
        if (m != nullptr && m->hasKapiMode) {
            *outTimings = m->kapiMode.timings;
        }
    }
    if (outDisplayHandle != nullptr) {
        *outDisplayHandle = _displayHandle;
    }
    if (outColorBpc != nullptr) {
        *outColorBpc = _colorBpc;
    }
    if (outHdrEnabled != nullptr) {
        *outHdrEnabled = _hdrEnabled;
    }
    return online;
}

bool NVDADisplayFramebuffer::copyEdidBlock(uint32_t blockIndex, uint8_t outBlock[128]) {
    if (_fbLock == nullptr || outBlock == nullptr) {
        return false;
    }
    NVScopedLock fbGuard(_fbLock);
    const uint32_t offset = blockIndex * 128U;
    if (!_connected || offset + 128U > _edidLength) {
        return false;
    }
    memcpy(outBlock, _edidData + offset, 128U);
    return true;
}

IOReturn NVDADisplayFramebuffer::applyAgdcHdrSdp(uint32_t sdpType, const uint8_t *payload, uint32_t length) {
    if (sdpType != 1U) {
        return kIOReturnUnsupported;
    }
    if (_fbLock == nullptr) {
        return kIOReturnNotReady;
    }
    NVScopedLock fbGuard(_fbLock);
    if (payload == nullptr || length < 12U) {
        _hdrEnabled = false;
        _hdrEotf = NVKMS_INFOFRAME_EOTF_SDR_GAMMA;
        memset(&_hdrMeta, 0, sizeof(_hdrMeta));
        return commitHdrUpdate();
    }

    if (payload[0] == 1U) {
        const uint8_t eotf = payload[1];
        if (eotf == 2U) {
            _hdrEnabled = true;
            _hdrEotf = NVKMS_INFOFRAME_EOTF_ST2084;
        } else if (eotf == 3U) {
            _hdrEnabled = true;
            _hdrEotf = NVKMS_INFOFRAME_EOTF_HLG;
        } else {
            _hdrEnabled = false;
            _hdrEotf = NVKMS_INFOFRAME_EOTF_SDR_GAMMA;
            memset(&_hdrMeta, 0, sizeof(_hdrMeta));
        }
    }
    if (payload[2] == 1U) {
        _hdrMeta.maxDisplayMasteringLuminance =
            static_cast<NvU16>(static_cast<uint16_t>(payload[3]) | (static_cast<uint16_t>(payload[4]) << 8));
    }
    if (payload[5] == 1U) {
        _hdrMeta.maxCLL =
            static_cast<NvU16>(static_cast<uint16_t>(payload[6]) | (static_cast<uint16_t>(payload[7]) << 8));
    }
    if (payload[8] == 1U) {
        _hdrMeta.maxFALL =
            static_cast<NvU16>(static_cast<uint16_t>(payload[9]) | (static_cast<uint16_t>(payload[10]) << 8));
    }
    return commitHdrUpdate();
}

const NVDADisplayFramebuffer::NVDetailedModeEntry *NVDADisplayFramebuffer::findDetailedModeLocked(
    IODisplayModeID displayMode) const {
    if (displayMode == 0 || displayMode == -1 || displayMode == kOfflineModeId || _detailedModes == nullptr) {
        return nullptr;
    }
    for (uint32_t i = 0; i < _detailedModeCount; ++i) {
        if (_detailedModes[i].mode.modeId == displayMode) {
            return &_detailedModes[i];
        }
    }
    return nullptr;
}

const NVDisplayModeEntry *NVDADisplayFramebuffer::findModeLocked(IODisplayModeID displayMode) const {
    if (displayMode == 0 || displayMode == -1 || displayMode == kOfflineModeId) {
        return nullptr;
    }
    if (displayMode > 0) {
        const uint32_t idx = static_cast<uint32_t>(displayMode) - 1U;
        if (idx < _modeCount) {
            return &_modes[idx];
        }
    }
    const NVDetailedModeEntry *dm = findDetailedModeLocked(displayMode);
    return (dm != nullptr) ? &dm->mode : nullptr;
}

void NVDADisplayFramebuffer::disableNvkmsHeadLocked(NVHeadTeardownHandles *outTd) {
    if (_adapter == nullptr || _headIndex >= _adapter->numHwHeads) {
        return;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;

    {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        if (dev != nullptr &&
            head.modeActive &&
            !__atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE) &&
            kapi.applyModeSetConfig != nullptr &&
            _adapter->displayFlipScratch != nullptr) {
            NVRMDisplayFlipScratch *scratch = _adapter->displayFlipScratch;
            memset(scratch, 0, sizeof(*scratch));
            scratch->cfg.headsMask = (1U << _headIndex);
            struct NvKmsKapiHeadRequestedConfig &hc = scratch->cfg.headRequestedConfig[_headIndex];
            initHeadLayerCscDefaults(hc, nullptr);
            hc.modeSetConfig.bActive = NV_FALSE;
            hc.modeSetConfig.numDisplays = 0;
            hc.modeSetConfig.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
            hc.flags.activeChanged = NV_TRUE;
            hc.flags.displaysChanged = NV_TRUE;
            (void)kapi.applyModeSetConfig(dev, &scratch->cfg, &scratch->reply, NV_TRUE);
        }
        if (outTd != nullptr) {
            outTd->dev = dev;
            outTd->retireSurf = head.retireSurf;
            outTd->retireMem = head.retireMem;
            outTd->flipSurf = head.flipSurf;
            outTd->flipMem = head.flipMem;
            outTd->scanoutSurf = head.scanoutSurf;
            outTd->scanoutMapCpu = head.scanoutMapCpu;
            outTd->scanoutMem = head.scanoutMem;
            for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
                outTd->activeCachedSurf[i] = head.activeCachedSurf[i];
                outTd->retireCachedSurf[i] = head.retireCachedSurf[i];
            }
        }
        head.retireSurf = nullptr;
        head.retireMem = nullptr;
        head.flipSurf = nullptr;
        head.flipMem = nullptr;
        head.scanoutSurf = nullptr;
        head.scanoutMapCpu = nullptr;
        head.scanoutMem = nullptr;
        for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
            head.activeCachedSurf[i] = nullptr;
            head.retireCachedSurf[i] = nullptr;
            head.layerCscActive[i] = false;
            head.layerFmtSwapActive[i] = false;
            head.layerWasFp16[i] = false;
            writeIdentityCscMatrix(&head.layerCscMatrix[i]);
        }
        head.activeDisplay = 0;
        head.activeScanoutWidth = 0U;
        head.activeScanoutHeight = 0U;
        head.activeScanoutSwapRB = false;
        head.colorBpc = 0U;
        head.modeActive = false;
        head.dpmsOff = false;
        __atomic_store_n(&head.flipPending, 0U, __ATOMIC_RELEASE);
    }
    _vramPhysBase = 0;
    _vramApertureSz = 0;
}

void NVDADisplayFramebuffer::releaseHeadTeardownHandles(const NVHeadTeardownHandles &td) {
    if (_adapter == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
        if (td.retireCachedSurf[i] != nullptr) {
            NVRMOpenRegistry::nvkmsDisplaySurfaceDestroy(_adapter, td.retireCachedSurf[i]);
        }
        if (td.activeCachedSurf[i] != nullptr) {
            NVRMOpenRegistry::nvkmsDisplaySurfaceDestroy(_adapter, td.activeCachedSurf[i]);
        }
    }
    if (td.dev == nullptr) {
        return;
    }
    if (td.retireSurf == nullptr &&
        td.retireMem == nullptr &&
        td.flipSurf == nullptr &&
        td.flipMem == nullptr &&
        td.scanoutSurf == nullptr &&
        td.scanoutMapCpu == nullptr &&
        td.scanoutMem == nullptr) {
        return;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr || dev != td.dev) {
        return;
    }
    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    if (td.retireSurf != nullptr && kapi.destroySurface != nullptr) {
        kapi.destroySurface(dev, td.retireSurf);
    }
    if (td.retireMem != nullptr && kapi.freeMemory != nullptr) {
        kapi.freeMemory(dev, td.retireMem);
    }
    if (td.flipSurf != nullptr && kapi.destroySurface != nullptr) {
        kapi.destroySurface(dev, td.flipSurf);
    }
    if (td.flipMem != nullptr && kapi.freeMemory != nullptr) {
        kapi.freeMemory(dev, td.flipMem);
    }
    if (td.scanoutSurf != nullptr && kapi.destroySurface != nullptr) {
        kapi.destroySurface(dev, td.scanoutSurf);
    }
    if (td.scanoutMapCpu != nullptr && td.scanoutMem != nullptr && kapi.unmapMemory != nullptr) {
        kapi.unmapMemory(dev, td.scanoutMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, td.scanoutMapCpu);
    }
    if (td.scanoutMem != nullptr && kapi.freeMemory != nullptr) {
        kapi.freeMemory(dev, td.scanoutMem);
    }
}

IOReturn NVDADisplayFramebuffer::applyNvkmsMode(const NVDisplayModeEntry &entry, IOIndex depth) {
    if (_adapter == nullptr ||
        _headIndex >= _adapter->numHwHeads ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE) ||
        _adapter->displayFlipScratch == nullptr ||
        !entry.hasKapiMode ||
        _displayHandle == 0) {
        return kIOReturnSuccess;
    }

    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return kIOReturnSuccess;
    }

    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    if (kapi.allocateMemory == nullptr || kapi.createSurface == nullptr || kapi.applyModeSetConfig == nullptr) {
        return kIOReturnSuccess;
    }

    struct NvKmsKapiMemory *newMem = nullptr;
    struct NvKmsKapiSurface *newSurf = nullptr;
    void *newMapCpu = nullptr;
    uint64_t newBar1Phys = 0;
    uint64_t newBar1Len = 0;
    const IOReturn allocRc = allocAndMapScanoutSurface(
        _adapter, dev, entry.width, entry.height, depth, &newMem, &newSurf, &newMapCpu, &newBar1Phys, &newBar1Len);
    if (allocRc != kIOReturnSuccess) {
        return allocRc;
    }

    struct NvKmsKapiSurface *oldSurf = nullptr;
    struct NvKmsKapiMemory *oldMem = nullptr;
    void *oldMapCpu = nullptr;
    NVRMDisplaySurfaceHandle *dropActive[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    NVRMDisplaySurfaceHandle *dropRetire[NVRM_DISPLAY_MAX_FLIP_LAYERS] {};
    bool needDisableConsole = false;
    NvBool ok = NV_FALSE;
    // Legacy kIOFBSystemAperture 30-bit depth packs A2B10G10R10 natively; keep FMT identity.
    const bool swapRb = false;

    bool aborted = false;
    {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        if (!_adapter->nvkmsKapiReady ||
            _adapter->nvkmsKapiDevice != dev ||
            __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
            aborted = true;
        }
        if (!aborted) {
            NVRMDisplayFlipScratch *scratch = _adapter->displayFlipScratch;
            memset(scratch, 0, sizeof(*scratch));

            // The first committed modeset after grabOwnership() must describe all heads so inactive heads stay shut
            // down cleanly.
            if (!_adapter->firstModesetCommitted) {
                populatePreservedHeadsForModeset(_adapter, _headIndex, scratch);
            } else {
                scratch->cfg.headsMask = (1U << _headIndex);
            }

            NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
            struct NvKmsKapiHeadRequestedConfig &hc = scratch->cfg.headRequestedConfig[_headIndex];
            // KmsSetMode unconditionally loads every layer's CSC11 matrix; identity prevents black scanout.
            initHeadLayerCscDefaults(hc, nullptr);
            hc.modeSetConfig.bActive = NV_TRUE;
            hc.modeSetConfig.numDisplays = 1;
            hc.modeSetConfig.displays[0] = _displayHandle;
            hc.modeSetConfig.mode = entry.kapiMode;
            hc.modeSetConfig.vrrEnabled = (_vrrSupported && _vrrEnabled) ? NV_TRUE : NV_FALSE;
            hc.modeSetConfig.olutFpNormScale = NVKMS_OLUT_FP_NORM_SCALE_DEFAULT;
            hc.modeSetConfig.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
            hc.modeSetConfig.colorBpc = NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_UNKNOWN;
            hc.flags.activeChanged = NV_TRUE;
            hc.flags.displaysChanged = NV_TRUE;
            hc.flags.modeChanged = NV_TRUE;
            hc.flags.vrrEnabledChanged = NV_TRUE;
            hc.flags.olutFpNormScaleChanged = NV_TRUE;

            if (_hdrEnabled) {
                hc.modeSetConfig.hdrInfoFrame.enabled = NV_TRUE;
                hc.modeSetConfig.hdrInfoFrame.eotf = _hdrEotf;
                hc.modeSetConfig.hdrInfoFrame.staticMetadata = _hdrMeta;
                hc.modeSetConfig.colorimetry = NVKMS_OUTPUT_COLORIMETRY_BT2100;
                hc.modeSetConfig.colorBpc = (_signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP)
                                                ? NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_10
                                                : NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_UNKNOWN;
                hc.flags.hdrInfoFrameChanged = NV_TRUE;
                hc.flags.colorimetryChanged = NV_TRUE;
                hc.flags.colorBpcChanged = NV_TRUE;
            }

            if (_gammaLoaded && _gammaCache != nullptr) {
                if (_gammaDirty || !head.olutEnabled || head.olutSurf[head.olutSlot] == nullptr) {
                    struct NvKmsKapiSurface *olutSurf = nullptr;
                    uint32_t vssSegs = 0U;
                    uint32_t lutEntries = 0U;
                    const uint16_t *r = _gammaCache;
                    const uint16_t *g = _gammaCache + kMaxGammaEntries;
                    const uint16_t *b = _gammaCache + (2U * kMaxGammaEntries);
                    if (NVRMOpenRegistry::nvkmsUploadLutSurface(_adapter,
                                                                _headIndex,
                                                                true,
                                                                r,
                                                                g,
                                                                b,
                                                                _gammaCount,
                                                                16U,
                                                                true,
                                                                &olutSurf,
                                                                &vssSegs,
                                                                &lutEntries)) {
                        _gammaDirty = false;
                    }
                }
                if (head.olutEnabled && head.olutSurf[head.olutSlot] != nullptr) {
                    hc.modeSetConfig.olut.enabled = NV_TRUE;
                    hc.modeSetConfig.olut.lutSurface = head.olutSurf[head.olutSlot];
                    hc.modeSetConfig.olut.offset = 0;
                    hc.modeSetConfig.olut.vssSegments = head.olutVssSegments;
                    hc.modeSetConfig.olut.lutEntries = head.olutEntries;
                    hc.flags.olutChanged = NV_TRUE;
                }
            }

            if (head.cursorValid && head.cursorVisible && head.cursorSurf[head.cursorSlot] != nullptr) {
                hc.cursorRequestedConfig.surface = head.cursorSurf[head.cursorSlot];
                hc.cursorRequestedConfig.compParams.compMode = NVKMS_COMPOSITION_BLENDING_MODE_PREMULT_ALPHA;
                hc.cursorRequestedConfig.compParams.surfaceAlpha = 0U;
                hc.cursorRequestedConfig.dstX = clampToS16(head.cursorX);
                hc.cursorRequestedConfig.dstY = clampToS16(head.cursorY);
                hc.cursorRequestedConfig.flags.surfaceChanged = NV_TRUE;
                hc.cursorRequestedConfig.flags.dstXYChanged = NV_TRUE;
            }

            struct NvKmsKapiLayerRequestedConfig &primary = hc.layerRequestedConfig[NVKMS_KAPI_LAYER_PRIMARY_IDX];
            primary.config.surface = newSurf;
            primary.config.compParams.compMode = NVKMS_COMPOSITION_BLENDING_MODE_OPAQUE;
            primary.config.minPresentInterval = 1;
            primary.config.srcX = 0;
            primary.config.srcY = 0;
            primary.config.srcWidth = static_cast<NvU16>(entry.width);
            primary.config.srcHeight = static_cast<NvU16>(entry.height);
            primary.config.dstX = 0;
            primary.config.dstY = 0;
            const uint32_t wireW =
                (entry.kapiMode.timings.hVisible > 0U) ? entry.kapiMode.timings.hVisible : entry.width;
            const uint32_t wireH =
                (entry.kapiMode.timings.vVisible > 0U) ? entry.kapiMode.timings.vVisible : entry.height;
            primary.config.dstWidth = static_cast<NvU16>(wireW);
            primary.config.dstHeight = static_cast<NvU16>(wireH);
            writeIdentityCscMatrix(&primary.config.csc);
            primary.config.cscUseMain = NV_FALSE;
            primary.flags.surfaceChanged = NV_TRUE;
            primary.flags.srcXYChanged = NV_TRUE;
            primary.flags.srcWHChanged = NV_TRUE;
            primary.flags.dstXYChanged = NV_TRUE;
            primary.flags.dstWHChanged = NV_TRUE;
            primary.flags.cscChanged = NV_TRUE;
            if (swapRb) {
                writeSwapRbCscMatrix(&primary.config.matrixOverrides.fmtCtm);
                primary.config.matrixOverrides.enabled.fmtCtm = NV_TRUE;
            } else {
                primary.config.matrixOverrides.enabled.fmtCtm = NV_FALSE;
            }
            primary.flags.matrixOverridesChanged = NV_TRUE;
            if (depth == 2) {
                primary.config.inputTf = NVKMS_INPUT_TF_LINEAR;
                primary.config.ilut.enabled = NV_FALSE;
                primary.flags.inputTfChanged = NV_TRUE;
                primary.flags.ilutChanged = NV_TRUE;
            }

            ok = kapi.applyModeSetConfig(dev, &scratch->cfg, &scratch->reply, NV_TRUE);
            if (ok) {
                _adapter->firstModesetCommitted = true;
                if (!_adapter->consoleDisabled) {
                    _adapter->consoleDisabled = true;
                    needDisableConsole = true;
                }
                oldSurf = head.scanoutSurf;
                oldMem = head.scanoutMem;
                oldMapCpu = head.scanoutMapCpu;
                for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
                    dropActive[i] = head.activeCachedSurf[i];
                    dropRetire[i] = head.retireCachedSurf[i];
                    head.activeCachedSurf[i] = nullptr;
                    head.retireCachedSurf[i] = nullptr;
                    head.layerCscActive[i] = false;
                    writeIdentityCscMatrix(&head.layerCscMatrix[i]);
                    head.layerFmtSwapActive[i] = (i == NVKMS_KAPI_LAYER_PRIMARY_IDX) && swapRb;
                    head.layerWasFp16[i] = (i == NVKMS_KAPI_LAYER_PRIMARY_IDX) && (depth == 2);
                }
                head.activeDisplay = _displayHandle;
                head.activeMode = entry.kapiMode;
                head.scanoutSurf = newSurf;
                head.scanoutMem = newMem;
                head.scanoutMapCpu = newMapCpu;
                head.activeScanoutWidth = entry.width;
                head.activeScanoutHeight = entry.height;
                head.activeScanoutSwapRB = swapRb;
                head.vrrEnabled = (_vrrSupported && _vrrEnabled);
                head.hdrEnabled = _hdrEnabled;
                head.hdrEotf = _hdrEotf;
                head.hdrMeta = _hdrMeta;
                head.colorBpc = hc.modeSetConfig.colorBpc;
                head.colorimetry = hc.modeSetConfig.colorimetry;
                head.modeActive = true;
                head.dpmsOff = false;
                __atomic_store_n(&head.flipPending, 0U, __ATOMIC_RELEASE);
            }
        }
    }

    if (!ok) {
        NVRM_DBG("head[%u]: modeset %ux%u depth=%d %s",
                 _headIndex,
                 entry.width,
                 entry.height,
                 depth,
                 aborted ? "ABORTED" : "FAILED");
        if (kapi.destroySurface != nullptr) {
            kapi.destroySurface(dev, newSurf);
        }
        if (newMapCpu != nullptr && kapi.unmapMemory != nullptr) {
            kapi.unmapMemory(dev, newMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, newMapCpu);
        }
        if (kapi.freeMemory != nullptr) {
            kapi.freeMemory(dev, newMem);
        }
        return aborted ? kIOReturnNotReady : kIOReturnIOError;
    }

    for (uint32_t i = 0; i < NVRM_DISPLAY_MAX_FLIP_LAYERS; ++i) {
        if (dropRetire[i] != nullptr) {
            NVRMOpenRegistry::nvkmsDisplaySurfaceDestroy(_adapter, dropRetire[i]);
        }
        if (dropActive[i] != nullptr) {
            NVRMOpenRegistry::nvkmsDisplaySurfaceDestroy(_adapter, dropActive[i]);
        }
    }
    if (oldSurf != nullptr && kapi.destroySurface != nullptr) {
        kapi.destroySurface(dev, oldSurf);
    }
    if (oldMapCpu != nullptr && oldMem != nullptr && kapi.unmapMemory != nullptr) {
        kapi.unmapMemory(dev, oldMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, oldMapCpu);
    }
    if (oldMem != nullptr && kapi.freeMemory != nullptr) {
        kapi.freeMemory(dev, oldMem);
    }

    if (needDisableConsole && kapi.framebufferConsoleDisabled != nullptr) {
        kapi.framebufferConsoleDisabled(dev);
    }
    devRef.release();

    _dpmsOff = false;
    if (newBar1Phys != 0 && newBar1Len != 0) {
        _vramPhysBase = static_cast<IOPhysicalAddress>(newBar1Phys);
        _vramApertureSz = newBar1Len;
    } else {
        _vramPhysBase = 0;
        _vramApertureSz = 0;
    }
    NVRM_DBG("head[%u]: modeset %ux%u depth=%d ok bar1Off=0x%llx",
             _headIndex,
             entry.width,
             entry.height,
             depth,
             (newBar1Phys >= _adapter->info.bar1PhysAddr) ? (newBar1Phys - _adapter->info.bar1PhysAddr) : 0ULL);

    int64_t bpcVal = 8;
    if (NVRMOpenRegistry::nvkmsQueryDpyAttribute(
            _adapter, _displayHandle, NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC, &bpcVal) &&
        bpcVal >= 6 &&
        bpcVal <= 16) {
        _colorBpc = static_cast<uint32_t>(bpcVal);
    }
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::applyNvkmsDpms(bool dpmsOff) {
    if (_adapter == nullptr ||
        _headIndex >= _adapter->numHwHeads ||
        _adapter->displayFlipScratch == nullptr ||
        _adapter->nvkmsKapiTable.applyModeSetConfig == nullptr) {
        return kIOReturnSuccess;
    }
    if (!_connected || _displayHandle == 0) {
        return kIOReturnSuccess;
    }
    if (!dpmsOff) {
        bool alreadyActive = false;
        {
            NVScopedLock flipGuard(_adapter->displayFlipLock);
            const NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
            alreadyActive = head.modeActive && !head.dpmsOff && head.activeDisplay == _displayHandle;
        }
        _dpmsOff = false;
        if (alreadyActive) {
            return kIOReturnSuccess;
        }
        NVRM_DBG("head[%u]: dpms wake", _headIndex);
        const NVDisplayModeEntry *cur = findModeLocked(_currentModeId);
        if (cur != nullptr) {
            return applyNvkmsMode(*cur, _currentDepth);
        }
        return kIOReturnSuccess;
    }

    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return kIOReturnSuccess;
    }
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    if (!_adapter->nvkmsKapiReady ||
        _adapter->nvkmsKapiDevice != dev ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnSuccess;
    }
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    if (!head.modeActive || head.dpmsOff) {
        _dpmsOff = true;
        return kIOReturnSuccess;
    }
    NVRM_DBG("head[%u]: dpms off", _headIndex);
    NVRMDisplayFlipScratch *scratch = _adapter->displayFlipScratch;
    memset(scratch, 0, sizeof(*scratch));
    scratch->cfg.headsMask = (1U << _headIndex);
    struct NvKmsKapiHeadRequestedConfig &hc = scratch->cfg.headRequestedConfig[_headIndex];
    initHeadLayerCscDefaults(hc, &head);
    hc.modeSetConfig.bActive = NV_FALSE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = head.activeDisplay;
    hc.modeSetConfig.mode = head.activeMode;
    hc.modeSetConfig.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
    hc.flags.activeChanged = NV_TRUE;
    (void)_adapter->nvkmsKapiTable.applyModeSetConfig(dev, &scratch->cfg, &scratch->reply, NV_TRUE);
    head.dpmsOff = true;
    _dpmsOff = true;
    __atomic_store_n(&head.flipPending, 0U, __ATOMIC_RELEASE);
    return kIOReturnSuccess;
}

void NVDADisplayFramebuffer::updateScanoutBar1MappingLocked(bool mapNow) {
    if (_adapter == nullptr || _headIndex >= _adapter->numHwHeads) {
        return;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return;
    }

    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];

    if (!mapNow) {
        void *oldMapCpu = nullptr;
        struct NvKmsKapiMemory *mem = nullptr;
        {
            NVScopedLock flipGuard(_adapter->displayFlipLock);
            oldMapCpu = head.scanoutMapCpu;
            mem = head.scanoutMem;
            head.scanoutMapCpu = nullptr;
        }
        if (oldMapCpu != nullptr && mem != nullptr && kapi.unmapMemory != nullptr) {
            kapi.unmapMemory(dev, mem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, oldMapCpu);
        }
        if (!_usingBootConsoleFallback) {
            _vramPhysBase = 0;
            _vramApertureSz = 0;
        }
        return;
    }

    struct NvKmsKapiMemory *mem = nullptr;
    {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        if (head.modeActive && head.scanoutMem != nullptr && head.scanoutMapCpu == nullptr) {
            mem = head.scanoutMem;
        }
    }
    if (mem == nullptr || kapi.mapMemory == nullptr) {
        return;
    }

    void *newMapCpu = nullptr;
    uint64_t newBar1Phys = 0;
    uint64_t newBar1Len = 0;
    if (kapi.mapMemory(dev, mem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, &newMapCpu) && newMapCpu != nullptr) {
        if (!NVRMOpenRegistry::lookupKernelMappingPhys(newMapCpu, &newBar1Phys, &newBar1Len) ||
            newBar1Len == 0ULL ||
            newBar1Phys < _adapter->info.bar1PhysAddr ||
            newBar1Len > _adapter->info.bar1Length ||
            (newBar1Phys - _adapter->info.bar1PhysAddr) > (_adapter->info.bar1Length - newBar1Len)) {
            if (kapi.unmapMemory != nullptr) {
                kapi.unmapMemory(dev, mem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, newMapCpu);
            }
            return;
        }
        {
            NVScopedLock flipGuard(_adapter->displayFlipLock);
            if (head.scanoutMem == mem && head.scanoutMapCpu == nullptr) {
                head.scanoutMapCpu = newMapCpu;
                newMapCpu = nullptr;
            }
        }
        if (newMapCpu != nullptr) {
            if (kapi.unmapMemory != nullptr) {
                kapi.unmapMemory(dev, mem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, newMapCpu);
            }
            return;
        }
        _vramPhysBase = static_cast<IOPhysicalAddress>(newBar1Phys);
        _vramApertureSz = newBar1Len;
    }
}

IOReturn NVDADisplayFramebuffer::commitCursorUpdate(bool surfaceChanged, bool posChanged) {
    if (_adapter == nullptr ||
        _headIndex >= _adapter->numHwHeads ||
        _adapter->displayFlipScratch == nullptr ||
        _adapter->nvkmsKapiTable.applyModeSetConfig == nullptr) {
        return kIOReturnSuccess;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return kIOReturnSuccess;
    }
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    if (!_adapter->nvkmsKapiReady ||
        _adapter->nvkmsKapiDevice != dev ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnSuccess;
    }
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    if (!head.modeActive || head.dpmsOff || head.activeDisplay == 0) {
        return kIOReturnSuccess;
    }
    NVRMDisplayFlipScratch *scratch = _adapter->displayFlipScratch;
    memset(scratch, 0, sizeof(*scratch));
    scratch->cfg.headsMask = (1U << _headIndex);
    struct NvKmsKapiHeadRequestedConfig &hc = scratch->cfg.headRequestedConfig[_headIndex];
    initHeadLayerCscDefaults(hc, &head);
    hc.modeSetConfig.bActive = NV_TRUE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = head.activeDisplay;
    hc.modeSetConfig.mode = head.activeMode;
    hc.modeSetConfig.vrrEnabled = head.vrrEnabled ? NV_TRUE : NV_FALSE;
    hc.modeSetConfig.olutFpNormScale = NVKMS_OLUT_FP_NORM_SCALE_DEFAULT;
    hc.modeSetConfig.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;

    struct NvKmsKapiCursorRequestedConfig &cc = hc.cursorRequestedConfig;
    cc.surface = (head.cursorVisible && head.cursorValid) ? head.cursorSurf[head.cursorSlot] : nullptr;
    cc.compParams.compMode = NVKMS_COMPOSITION_BLENDING_MODE_PREMULT_ALPHA;
    cc.compParams.surfaceAlpha = 0U;
    cc.dstX = clampToS16(head.cursorX);
    cc.dstY = clampToS16(head.cursorY);
    cc.flags.surfaceChanged = surfaceChanged ? NV_TRUE : NV_FALSE;
    cc.flags.dstXYChanged = posChanged ? NV_TRUE : NV_FALSE;

    const NvBool ok = _adapter->nvkmsKapiTable.applyModeSetConfig(dev, &scratch->cfg, &scratch->reply, NV_TRUE);
    return ok ? kIOReturnSuccess : kIOReturnIOError;
}

IOReturn NVDADisplayFramebuffer::commitOlutUpdate(bool enabled) {
    if (_adapter == nullptr ||
        _headIndex >= _adapter->numHwHeads ||
        _adapter->displayFlipScratch == nullptr ||
        _adapter->nvkmsKapiTable.applyModeSetConfig == nullptr) {
        return kIOReturnSuccess;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return kIOReturnSuccess;
    }
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    if (!_adapter->nvkmsKapiReady ||
        _adapter->nvkmsKapiDevice != dev ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnSuccess;
    }
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    if (!head.modeActive || head.dpmsOff || head.activeDisplay == 0) {
        return kIOReturnSuccess;
    }
    struct NvKmsKapiSurface *olutSurf = nullptr;
    uint32_t vssSegs = 0U;
    uint32_t lutEntries = 0U;
    const uint16_t *r = _gammaCache;
    const uint16_t *g = _gammaCache + kMaxGammaEntries;
    const uint16_t *b = _gammaCache + (2U * kMaxGammaEntries);
    if (!NVRMOpenRegistry::nvkmsUploadLutSurface(
            _adapter, _headIndex, true, r, g, b, _gammaCount, 16U, enabled, &olutSurf, &vssSegs, &lutEntries)) {
        return kIOReturnUnsupported;
    }

    NVRMDisplayFlipScratch *scratch = _adapter->displayFlipScratch;
    memset(scratch, 0, sizeof(*scratch));
    scratch->cfg.headsMask = (1U << _headIndex);
    struct NvKmsKapiHeadRequestedConfig &hc = scratch->cfg.headRequestedConfig[_headIndex];
    initHeadLayerCscDefaults(hc, &head);
    hc.modeSetConfig.bActive = NV_TRUE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = head.activeDisplay;
    hc.modeSetConfig.mode = head.activeMode;
    hc.modeSetConfig.vrrEnabled = head.vrrEnabled ? NV_TRUE : NV_FALSE;
    hc.modeSetConfig.olut.enabled = (enabled && olutSurf != nullptr) ? NV_TRUE : NV_FALSE;
    hc.modeSetConfig.olut.lutSurface = olutSurf;
    hc.modeSetConfig.olut.offset = 0;
    hc.modeSetConfig.olut.vssSegments = vssSegs;
    hc.modeSetConfig.olut.lutEntries = lutEntries;
    hc.modeSetConfig.olutFpNormScale = NVKMS_OLUT_FP_NORM_SCALE_DEFAULT;
    hc.modeSetConfig.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
    hc.flags.olutChanged = NV_TRUE;
    hc.flags.olutFpNormScaleChanged = NV_TRUE;

    const NvBool ok = _adapter->nvkmsKapiTable.applyModeSetConfig(dev, &scratch->cfg, &scratch->reply, NV_TRUE);
    if (ok) {
        _gammaDirty = false;
    }
    return ok ? kIOReturnSuccess : kIOReturnIOError;
}

IOReturn NVDADisplayFramebuffer::commitHdrUpdate() {
    if (_adapter == nullptr ||
        _headIndex >= _adapter->numHwHeads ||
        _adapter->displayFlipScratch == nullptr ||
        _adapter->nvkmsKapiTable.applyModeSetConfig == nullptr) {
        return kIOReturnSuccess;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return kIOReturnSuccess;
    }
    NVScopedLock flipGuard(_adapter->displayFlipLock);
    if (!_adapter->nvkmsKapiReady ||
        _adapter->nvkmsKapiDevice != dev ||
        __atomic_load_n(&_adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnSuccess;
    }
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    head.hdrEnabled = _hdrEnabled;
    head.hdrEotf = _hdrEotf;
    head.hdrMeta = _hdrMeta;
    if (!head.modeActive || head.dpmsOff || head.activeDisplay == 0) {
        return kIOReturnSuccess;
    }

    const uint32_t desiredBpc = (_hdrEnabled && _signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP)
                                    ? NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_10
                                    : NV_KMS_DPY_ATTRIBUTE_CURRENT_COLOR_BPC_UNKNOWN;
    const bool bpcChanged = (desiredBpc != head.colorBpc);

    NVRMDisplayFlipScratch *scratch = _adapter->displayFlipScratch;
    memset(scratch, 0, sizeof(*scratch));
    scratch->cfg.headsMask = (1U << _headIndex);
    struct NvKmsKapiHeadRequestedConfig &hc = scratch->cfg.headRequestedConfig[_headIndex];
    initHeadLayerCscDefaults(hc, &head);
    hc.modeSetConfig.bActive = NV_TRUE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = head.activeDisplay;
    hc.modeSetConfig.mode = head.activeMode;
    hc.modeSetConfig.vrrEnabled = head.vrrEnabled ? NV_TRUE : NV_FALSE;
    hc.modeSetConfig.olutFpNormScale = NVKMS_OLUT_FP_NORM_SCALE_DEFAULT;
    hc.modeSetConfig.colorFormat = NV_KMS_DPY_ATTRIBUTE_REQUESTED_COLOR_FORMAT_UNKNOWN;
    hc.modeSetConfig.colorBpc = desiredBpc;
    hc.modeSetConfig.hdrInfoFrame.enabled = _hdrEnabled ? NV_TRUE : NV_FALSE;
    hc.modeSetConfig.hdrInfoFrame.eotf = _hdrEotf;
    hc.modeSetConfig.hdrInfoFrame.staticMetadata = _hdrMeta;
    hc.modeSetConfig.colorimetry = _hdrEnabled ? NVKMS_OUTPUT_COLORIMETRY_BT2100 : NVKMS_OUTPUT_COLORIMETRY_DEFAULT;
    hc.flags.hdrInfoFrameChanged = NV_TRUE;
    hc.flags.colorimetryChanged = NV_TRUE;
    hc.flags.colorBpcChanged = bpcChanged ? NV_TRUE : NV_FALSE;
    hc.flags.olutFpNormScaleChanged = NV_TRUE;

    // Populate complete head state so a KmsSetMode fallback preserves scanout, OLUT, cursor, and CSC.
    if (head.olutEnabled && head.olutSurf[head.olutSlot] != nullptr) {
        hc.modeSetConfig.olut.enabled = NV_TRUE;
        hc.modeSetConfig.olut.lutSurface = head.olutSurf[head.olutSlot];
        hc.modeSetConfig.olut.offset = 0;
        hc.modeSetConfig.olut.vssSegments = head.olutVssSegments;
        hc.modeSetConfig.olut.lutEntries = head.olutEntries;
    }
    if (head.cursorValid && head.cursorVisible && head.cursorSurf[head.cursorSlot] != nullptr) {
        hc.cursorRequestedConfig.surface = head.cursorSurf[head.cursorSlot];
        hc.cursorRequestedConfig.compParams.compMode = NVKMS_COMPOSITION_BLENDING_MODE_PREMULT_ALPHA;
        hc.cursorRequestedConfig.compParams.surfaceAlpha = 0U;
        hc.cursorRequestedConfig.dstX = clampToS16(head.cursorX);
        hc.cursorRequestedConfig.dstY = clampToS16(head.cursorY);
    }
    struct NvKmsKapiSurface *primarySurf = (head.flipSurf != nullptr) ? head.flipSurf : head.scanoutSurf;
    if (primarySurf != nullptr) {
        struct NvKmsKapiLayerRequestedConfig &primary = hc.layerRequestedConfig[NVKMS_KAPI_LAYER_PRIMARY_IDX];
        const uint32_t srcW =
            (head.activeScanoutWidth > 0U) ? head.activeScanoutWidth : head.activeMode.timings.hVisible;
        const uint32_t srcH =
            (head.activeScanoutHeight > 0U) ? head.activeScanoutHeight : head.activeMode.timings.vVisible;
        const uint32_t dstW = (head.activeMode.timings.hVisible > 0U) ? head.activeMode.timings.hVisible : srcW;
        const uint32_t dstH = (head.activeMode.timings.vVisible > 0U) ? head.activeMode.timings.vVisible : srcH;
        primary.config.surface = primarySurf;
        primary.config.compParams.compMode = NVKMS_COMPOSITION_BLENDING_MODE_OPAQUE;
        primary.config.minPresentInterval = 1;
        primary.config.srcX = 0;
        primary.config.srcY = 0;
        primary.config.srcWidth = static_cast<NvU16>(srcW);
        primary.config.srcHeight = static_cast<NvU16>(srcH);
        primary.config.dstX = 0;
        primary.config.dstY = 0;
        primary.config.dstWidth = static_cast<NvU16>(dstW);
        primary.config.dstHeight = static_cast<NvU16>(dstH);
        if (head.layerFmtSwapActive[NVKMS_KAPI_LAYER_PRIMARY_IDX]) {
            writeSwapRbCscMatrix(&primary.config.matrixOverrides.fmtCtm);
            primary.config.matrixOverrides.enabled.fmtCtm = NV_TRUE;
        }
        if (head.layerWasFp16[NVKMS_KAPI_LAYER_PRIMARY_IDX]) {
            primary.config.inputTf = NVKMS_INPUT_TF_LINEAR;
            primary.config.ilut.enabled = NV_FALSE;
        } else if (head.ilutEnabled && head.ilutSurf[head.ilutSlot] != nullptr) {
            primary.config.ilut.enabled = NV_TRUE;
            primary.config.ilut.lutSurface = head.ilutSurf[head.ilutSlot];
            primary.config.ilut.offset = 0;
            primary.config.ilut.vssSegments = head.ilutVssSegments;
            primary.config.ilut.lutEntries = head.ilutEntries;
        }
    }

    const NvBool ok = _adapter->nvkmsKapiTable.applyModeSetConfig(dev, &scratch->cfg, &scratch->reply, NV_TRUE);
    if (ok) {
        head.colorBpc = desiredBpc;
        head.colorimetry = hc.modeSetConfig.colorimetry;
    }
    return ok ? kIOReturnSuccess : kIOReturnIOError;
}

void NVDADisplayFramebuffer::publishControllerProperties() {
    setProperty("IOFBGammaHeaderSize", 0ULL, 32);
    setProperty(kIOFBGammaWidthKey, 12ULL, 32);
    setProperty(kIOFBGammaCountKey, 256ULL, 32);
    setProperty(kIOFBProbeOptionsKey, 0ULL, 32);

    const uint32_t maxW =
        (_adapter != nullptr && _adapter->nvkmsResInfo != nullptr && _adapter->nvkmsResInfo->caps.maxWidthInPixels > 0U)
            ? _adapter->nvkmsResInfo->caps.maxWidthInPixels
            : 7680U;
    const uint32_t maxH = (_adapter != nullptr &&
                           _adapter->nvkmsResInfo != nullptr &&
                           _adapter->nvkmsResInfo->caps.maxHeightInPixels > 0U)
                              ? _adapter->nvkmsResInfo->caps.maxHeightInPixels
                              : 4320U;

    auto *range = static_cast<IODisplayTimingRange *>(IOMallocZero(sizeof(IODisplayTimingRange)));
    if (range != nullptr) {
        range->version = kIOTimingRangeV1;
        range->minPixelClock = 40000ULL;
        range->maxPixelClock = 1500000000ULL;
        range->maxPixelError = 1000000U;
        range->supportedSyncFlags = kIORangeSupportsSeparateSyncs;
        range->supportedSignalLevels = 0;
        range->supportedSignalConfigs = kIORangeSupportsInterlacedCEATiming;
        range->minFrameRate = 10U;
        range->maxFrameRate = 500U;
        range->minLineRate = 10000U;
        range->maxLineRate = 500000U;
        range->maxHorizontalTotal = maxW + 4096U;
        range->maxVerticalTotal = maxH + 1024U;
        range->charSizeHorizontalActive = 1U;
        range->charSizeHorizontalBlanking = 1U;
        range->charSizeHorizontalSyncOffset = 1U;
        range->charSizeHorizontalSyncPulse = 1U;
        range->charSizeVerticalActive = 1U;
        range->charSizeVerticalBlanking = 1U;
        range->charSizeVerticalSyncOffset = 1U;
        range->charSizeVerticalSyncPulse = 1U;
        range->charSizeHorizontalBorderLeft = 1U;
        range->charSizeHorizontalBorderRight = 1U;
        range->charSizeVerticalBorderTop = 1U;
        range->charSizeVerticalBorderBottom = 1U;
        range->charSizeHorizontalTotal = 1U;
        range->charSizeVerticalTotal = 1U;
        range->minHorizontalActiveClocks = 320U;
        range->maxHorizontalActiveClocks = maxW;
        range->minHorizontalBlankingClocks = 8U;
        range->maxHorizontalBlankingClocks = 4096U;
        range->minHorizontalSyncOffsetClocks = 1U;
        range->maxHorizontalSyncOffsetClocks = 1024U;
        range->minHorizontalPulseWidthClocks = 1U;
        range->maxHorizontalPulseWidthClocks = 1024U;
        range->minVerticalActiveClocks = 200U;
        range->maxVerticalActiveClocks = maxH;
        range->minVerticalBlankingClocks = 1U;
        range->maxVerticalBlankingClocks = 1024U;
        range->minVerticalSyncOffsetClocks = 1U;
        range->maxVerticalSyncOffsetClocks = 256U;
        range->minVerticalPulseWidthClocks = 1U;
        range->maxVerticalPulseWidthClocks = 256U;
        range->maxNumLinks = 1U;
        range->minLink0PixelClock = static_cast<UInt32>(range->minPixelClock / 1000ULL);
        range->maxLink0PixelClock = static_cast<UInt32>(range->maxPixelClock / 1000ULL);
        range->minLink1PixelClock = range->minLink0PixelClock;
        range->maxLink1PixelClock = range->maxLink0PixelClock;
        range->supportedPixelEncoding = kIORangePixelEncodingRGB444 |
                                        kIORangePixelEncodingYCbCr444 |
                                        kIORangePixelEncodingYCbCr422 |
                                        kIORangePixelEncodingYCbCr420;
        range->supportedBitsPerColorComponent =
            kIORangeBitsPerColorComponent8 | kIORangeBitsPerColorComponent10 | kIORangeBitsPerColorComponent12;
        range->supportedColorimetryModes = kIORangeColorimetryNativeRGB |
                                           kIORangeColorimetrysRGB |
                                           kIORangeColorimetryDCIP3 |
                                           kIORangeColorimetryBT601 |
                                           kIORangeColorimetryBT709 |
                                           kIORangeColorimetryBT2020;
        range->supportedDynamicRangeModes = kIORangeDynamicRangeSDR | kIORangeDynamicRangeHDR10;
        if (OSData *data = OSData::withBytes(range, sizeof(IODisplayTimingRange))) {
            setProperty(kIOFBTimingRangeKey, data);
            data->release();
        }
        IOFree(range, sizeof(IODisplayTimingRange));
    }

    IODisplayScalerInformation scaler {};
    scaler.scalerFeatures = kIOScaleCanUpSamplePixels | kIOScaleCanDownSamplePixels | kIOScaleCanSupportInset;
    scaler.maxHorizontalPixels = maxW;
    scaler.maxVerticalPixels = maxH;
    if (OSData *scalerData = OSData::withBytes(&scaler, sizeof(scaler))) {
        setProperty(kIOFBScalerInfoKey, scalerData);
        scalerData->release();
    }

    // Publish IOFBI2CInterfaceInfo before IOFramebuffer::open() instantiates IOFramebufferI2CInterface.
    if (OSArray *busArray = OSArray::withCapacity(1)) {
        if (OSDictionary *busDict = OSDictionary::withCapacity(4)) {
            const uint32_t busType =
                (_signalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP) ? kIOI2CBusTypeDisplayPort : kIOI2CBusTypeI2C;
            const uint32_t supportedTypes = (1U << kIOI2CNoTransactionType) |
                                            (1U << kIOI2CSimpleTransactionType) |
                                            (1U << kIOI2CDDCciReplyTransactionType) |
                                            (1U << kIOI2CCombinedTransactionType) |
                                            (1U << kIOI2CDisplayPortNativeTransactionType);
            if (OSNumber *nId = OSNumber::withNumber(0ULL, 32)) {
                busDict->setObject(kIOI2CInterfaceIDKey, nId);
                nId->release();
            }
            if (OSNumber *nType = OSNumber::withNumber(static_cast<uint64_t>(busType), 32)) {
                busDict->setObject(kIOI2CBusTypeKey, nType);
                nType->release();
            }
            if (OSNumber *nTx = OSNumber::withNumber(static_cast<uint64_t>(supportedTypes), 32)) {
                busDict->setObject(kIOI2CTransactionTypesKey, nTx);
                nTx->release();
            }
            if (OSNumber *nFlags = OSNumber::withNumber(static_cast<uint64_t>(kIOI2CUseSubAddressCommFlag), 32)) {
                busDict->setObject(kIOI2CSupportedCommFlagsKey, nFlags);
                nFlags->release();
            }
            busArray->setObject(busDict);
            busDict->release();
        }
        setProperty(kIOFBI2CInterfaceInfoKey, busArray);
        busArray->release();
    }
}

IOReturn NVDADisplayFramebuffer::enableController() {
    publishControllerProperties();
    if (!_pmRegistered) {
        _pmRegistered = true;
        registerPowerDriver(this, kNVFBPowerStates, 3);
        temporaryPowerClampOn();
        changePowerStateTo(1);
        if (IOService *prov = getProvider()) {
            prov->setProperty("IOPMIsPowerManaged", kOSBooleanTrue);
        }
    }
    NVScopedLock fbGuard(_fbLock);
    const NVDisplayModeEntry *cur = findModeLocked(_currentModeId);
    if (_connected && cur != nullptr) {
        return applyNvkmsMode(*cur, _currentDepth);
    }
    return kIOReturnSuccess;
}

bool NVDADisplayFramebuffer::isConsoleDevice() {
    NVScopedLock fbGuard(_fbLock);
    return _ownsBootConsole;
}

IODeviceMemory *NVDADisplayFramebuffer::getApertureRange(IOPixelAperture aperture) {
    if (aperture != kIOFBSystemAperture) {
        return nullptr;
    }
    bool online = false;
    IOPhysicalAddress base = 0;
    uint64_t size = 0;
    {
        NVScopedLock fbGuard(_fbLock);
        online = (_currentModeId != kOfflineModeId) && (_connected || _usingBootConsoleFallback);
        base = _vramPhysBase;
        size = _vramApertureSz;
    }
    if (!online || base == 0 || size == 0) {
        return nullptr;
    }
    return IODeviceMemory::withRange(base, static_cast<IOByteCount>(size));
}

IODeviceMemory *NVDADisplayFramebuffer::getVRAMRange() {
    // Return the immutable PCI BAR1 aperture (WC) so fVramMapOffset and kIOFBVRAMMemory cover every active scanout.
    if (_adapter != nullptr &&
        _adapter->info.bar1PhysAddr != 0ULL &&
        _adapter->info.bar1Length != 0ULL &&
        _adapter->info.bar1Length <= (1ULL << 30)) {
        return IODeviceMemory::withRange(static_cast<IOPhysicalAddress>(_adapter->info.bar1PhysAddr),
                                         static_cast<IOByteCount>(_adapter->info.bar1Length));
    }
    if (IODeviceMemory *ap = getApertureRange(kIOFBSystemAperture)) {
        return ap;
    }
    IOPhysicalAddress base = 0;
    uint64_t size = 0;
    {
        NVScopedLock fbGuard(_fbLock);
        base = _offlineVramPhys;
        size = _offlineVramSize;
    }
    if (base == 0 || size == 0) {
        return nullptr;
    }
    return IODeviceMemory::withRange(base, static_cast<IOByteCount>(size));
}

const char *NVDADisplayFramebuffer::getPixelFormats() { return kNVPixelFormats; }

IOItemCount NVDADisplayFramebuffer::getDisplayModeCount() {
    NVScopedLock fbGuard(_fbLock);
    return (_modeCount > 0) ? static_cast<IOItemCount>(_modeCount) : 1;
}

IOReturn NVDADisplayFramebuffer::getDisplayModes(IODisplayModeID *allDisplayModes) {
    if (!allDisplayModes) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    if (_modeCount == 0) {
        allDisplayModes[0] = kOfflineModeId;
    } else {
        for (uint32_t i = 0; i < _modeCount; ++i) {
            allDisplayModes[i] = _modes[i].modeId;
        }
    }
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::getInformationForDisplayMode(IODisplayModeID displayMode,
                                                              IODisplayModeInformation *info) {
    if (!info || displayMode == 0 || displayMode == -1) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    if (displayMode == kOfflineModeId) {
        memset(info, 0, sizeof(*info));
        return kIOReturnSuccess;
    }
    const NVDisplayModeEntry *m = findModeLocked(displayMode);
    if (!m) {
        return kIOReturnBadArgument;
    }
    memset(info, 0, sizeof(*info));
    info->nominalWidth = m->width;
    info->nominalHeight = m->height;
    info->refreshRate = m->refreshHz16_16;
    info->maxDepthIndex = 2;
    info->flags = kDisplayModeValidFlag | kDisplayModeSafeFlag | (m->preferred ? kDisplayModeDefaultFlag : 0U);
    return kIOReturnSuccess;
}

UInt64 NVDADisplayFramebuffer::getPixelFormatsForDisplayMode(IODisplayModeID displayMode, IOIndex depth) {
    (void)displayMode;
    (void)depth;
    return 0;
}

IOReturn NVDADisplayFramebuffer::getPixelInformation(IODisplayModeID displayMode,
                                                     IOIndex depth,
                                                     IOPixelAperture aperture,
                                                     IOPixelInformation *pixelInfo) {
    if (!pixelInfo || depth < 0 || depth > 2 || displayMode == 0 || displayMode == -1) {
        return kIOReturnBadArgument;
    }
    if (aperture != kIOFBSystemAperture) {
        return kIOReturnUnsupportedMode;
    }
    NVScopedLock fbGuard(_fbLock);
    memset(pixelInfo, 0, sizeof(*pixelInfo));
    uint32_t bppBytes = 4U;
    if (depth == 0) {
        pixelInfo->bitsPerPixel = 32;
        pixelInfo->pixelType = kIORGBDirectPixels;
        pixelInfo->componentCount = 3;
        pixelInfo->bitsPerComponent = 8;
        pixelInfo->componentMasks[0] = 0x00FF0000;
        pixelInfo->componentMasks[1] = 0x0000FF00;
        pixelInfo->componentMasks[2] = 0x000000FF;
        strlcpy(pixelInfo->pixelFormat, IO32BitDirectPixels, sizeof(pixelInfo->pixelFormat));
    } else if (depth == 1) {
        pixelInfo->bitsPerPixel = 32;
        pixelInfo->pixelType = kIORGBDirectPixels;
        pixelInfo->componentCount = 3;
        pixelInfo->bitsPerComponent = 10;
        pixelInfo->componentMasks[0] = 0x3FF00000;
        pixelInfo->componentMasks[1] = 0x000FFC00;
        pixelInfo->componentMasks[2] = 0x000003FF;
        strlcpy(pixelInfo->pixelFormat, kIO30BitDirectPixels, sizeof(pixelInfo->pixelFormat));
    } else {
        bppBytes = 8U;
        pixelInfo->bitsPerPixel = 64;
        pixelInfo->pixelType = 6; // kIORGBSignedFloatingPointPixels
        pixelInfo->componentCount = 3;
        pixelInfo->bitsPerComponent = 16;
        strlcpy(pixelInfo->pixelFormat, "-16FR16FG16FB16", sizeof(pixelInfo->pixelFormat));
    }

    if (displayMode == kOfflineModeId) {
        return kIOReturnSuccess;
    }
    const NVDisplayModeEntry *m = findModeLocked(displayMode);
    if (!m) {
        return kIOReturnBadArgument;
    }
    pixelInfo->bytesPerRow = (depth == 0) ? m->strideBytes : alignPitch256(m->width, bppBytes);
    pixelInfo->activeWidth = m->width;
    pixelInfo->activeHeight = m->height;
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::getCurrentDisplayMode(IODisplayModeID *displayMode, IOIndex *depth) {
    NVScopedLock fbGuard(_fbLock);
    if (displayMode) {
        *displayMode = _currentModeId;
    }
    if (depth) {
        *depth = _currentDepth;
    }
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::setDisplayMode(IODisplayModeID displayMode, IOIndex depth) {
    if (depth < 0 || depth > 2 || displayMode == 0 || displayMode == -1) {
        return kIOReturnBadArgument;
    }
    if (displayMode == kOfflineModeId) {
        NVHeadTeardownHandles td {};
        {
            NVScopedLock fbGuard(_fbLock);
            bool headActive = false;
            if (_adapter != nullptr && _headIndex < NVKMS_KAPI_MAX_HEADS) {
                NVScopedLock flipGuard(_adapter->displayFlipLock);
                headActive = _adapter->heads[_headIndex].modeActive;
            }
            if (_currentModeId == kOfflineModeId && !headActive) {
                return kIOReturnSuccess;
            }
            disableNvkmsHeadLocked(&td);
            _currentModeId = kOfflineModeId;
            _currentDepth = 0;
        }
        releaseHeadTeardownHandles(td);
        return kIOReturnSuccess;
    }
    NVScopedLock fbGuard(_fbLock);
    const NVDisplayModeEntry *m = findModeLocked(displayMode);
    if (!m) {
        return kIOReturnBadArgument;
    }
    bool headActive = false;
    if (_adapter != nullptr && _headIndex < NVKMS_KAPI_MAX_HEADS) {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        headActive = _adapter->heads[_headIndex].modeActive && !_adapter->heads[_headIndex].dpmsOff;
    }
    if (displayMode == _currentModeId && depth == _currentDepth && !_dpmsOff && _vramPhysBase != 0 && headActive) {
        return kIOReturnSuccess;
    }
    const IOReturn rc = applyNvkmsMode(*m, depth);
    if (rc == kIOReturnSuccess) {
        _currentModeId = displayMode;
        _currentDepth = depth;
    }
    return rc;
}

IOReturn NVDADisplayFramebuffer::getStartupDisplayMode(IODisplayModeID *displayMode, IOIndex *depth) {
    return getCurrentDisplayMode(displayMode, depth);
}

IOReturn NVDADisplayFramebuffer::setStartupDisplayMode(IODisplayModeID displayMode, IOIndex depth) {
    (void)displayMode;
    (void)depth;
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::getTimingInfoForDisplayMode(IODisplayModeID displayMode, IOTimingInformation *info) {
    if (!info || displayMode == 0 || displayMode == -1) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    memset(info, 0, sizeof(*info));
    if (displayMode == kOfflineModeId) {
        // IOGraphicsFamily identifies the offline mode by kIOTimingIDApple_0x0_0hz_Offline.
        info->appleTimingID = kIOTimingIDApple_0x0_0hz_Offline;
        return kIOReturnSuccess;
    }
    info->appleTimingID = kIOTimingIDInvalid;
    if (const NVDetailedModeEntry *dm = findDetailedModeLocked(displayMode)) {
        info->flags = kIODetailedTimingValid;
        info->detailedInfo.v2 = dm->timing;
        return kIOReturnSuccess;
    }
    const NVDisplayModeEntry *m = findModeLocked(displayMode);
    if (!m) {
        return kIOReturnBadArgument;
    }
    if (m->hasKapiMode) {
        const struct NvKmsKapiDisplayModeTimings &t = m->kapiMode.timings;
        info->flags = kIODetailedTimingValid;
        IODetailedTimingInformationV2 &d = info->detailedInfo.v2;
        d.pixelClock = t.pixelClockHz;
        d.minPixelClock = t.pixelClockHz;
        d.maxPixelClock = t.pixelClockHz;
        d.signalConfig = kIODigitalSignal;
        d.horizontalActive = t.hVisible;
        d.horizontalBlanking = (t.hTotal > t.hVisible) ? (t.hTotal - t.hVisible) : 0U;
        d.horizontalSyncOffset = (t.hSyncStart > t.hVisible) ? (t.hSyncStart - t.hVisible) : 0U;
        d.horizontalSyncPulseWidth = (t.hSyncEnd > t.hSyncStart) ? (t.hSyncEnd - t.hSyncStart) : 0U;
        d.horizontalSyncConfig = t.flags.hSyncPos ? kIOSyncPositivePolarity : 0U;
        d.verticalActive = t.vVisible;
        d.verticalBlanking = (t.vTotal > t.vVisible) ? (t.vTotal - t.vVisible) : 0U;
        d.verticalSyncOffset = (t.vSyncStart > t.vVisible) ? (t.vSyncStart - t.vVisible) : 0U;
        d.verticalSyncPulseWidth = (t.vSyncEnd > t.vSyncStart) ? (t.vSyncEnd - t.vSyncStart) : 0U;
        d.verticalSyncConfig = t.flags.vSyncPos ? kIOSyncPositivePolarity : 0U;
        d.pixelEncoding = kIOPixelEncodingRGB444;
        d.bitsPerColorComponent = colorBpcToMask(_colorBpc);
        d.colorimetry = _hdrEnabled ? kIOColorimetryBT2100 : kIOColorimetryNativeRGB;
        d.dynamicRange = _hdrEnabled ? kIODynamicRangeHDR10 : kIODynamicRangeSDR;
    }
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::validateDetailedTiming(void *description, IOByteCount descripSize) {
    if (description == nullptr) {
        return kIOReturnBadArgument;
    }
    const IODetailedTimingInformationV2 *dt = nullptr;
    if (descripSize == sizeof(IODetailedTimingInformationV2)) {
        dt = static_cast<const IODetailedTimingInformationV2 *>(description);
    } else if (descripSize == sizeof(IOFBDisplayModeDescription)) {
        const auto *modeDesc = static_cast<const IOFBDisplayModeDescription *>(description);
        dt = &modeDesc->timingInfo.detailedInfo.v2;
    } else {
        return kIOReturnBadArgument;
    }

    if (dt->horizontalActive == 0U || dt->verticalActive == 0U || dt->pixelClock == 0ULL) {
        return kIOReturnUnsupportedMode;
    }

    NvKmsKapiDisplay dpy = 0;
    {
        NVScopedLock fbGuard(_fbLock);
        if (!_connected || _displayHandle == 0) {
            return kIOReturnUnsupportedMode;
        }
        dpy = _displayHandle;
    }

    if (_adapter == nullptr || _adapter->nvkmsKapiTable.validateDisplayMode == nullptr) {
        return kIOReturnUnsupportedMode;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        return kIOReturnUnsupportedMode;
    }

    struct NvKmsKapiDisplayMode mode {};
    mode.timings.pixelClockHz = static_cast<NvU32>(dt->pixelClock);
    mode.timings.hVisible = dt->horizontalActive;
    mode.timings.hSyncStart = dt->horizontalActive + dt->horizontalSyncOffset;
    mode.timings.hSyncEnd = mode.timings.hSyncStart + dt->horizontalSyncPulseWidth;
    mode.timings.hTotal = dt->horizontalActive + dt->horizontalBlanking;
    mode.timings.vVisible = dt->verticalActive;
    mode.timings.vSyncStart = dt->verticalActive + dt->verticalSyncOffset;
    mode.timings.vSyncEnd = mode.timings.vSyncStart + dt->verticalSyncPulseWidth;
    mode.timings.vTotal = dt->verticalActive + dt->verticalBlanking;
    const uint64_t totalPx = static_cast<uint64_t>(mode.timings.hTotal) * static_cast<uint64_t>(mode.timings.vTotal);
    if (totalPx > 0ULL) {
        mode.timings.refreshRate = static_cast<NvU32>((dt->pixelClock * 1000ULL) / totalPx);
    }
    if ((dt->horizontalSyncConfig & kIOSyncPositivePolarity) != 0U) {
        mode.timings.flags.hSyncPos = 1;
    } else {
        mode.timings.flags.hSyncNeg = 1;
    }
    if ((dt->verticalSyncConfig & kIOSyncPositivePolarity) != 0U) {
        mode.timings.flags.vSyncPos = 1;
    } else {
        mode.timings.flags.vSyncNeg = 1;
    }

    const NvBool valid = _adapter->nvkmsKapiTable.validateDisplayMode(dev, dpy, &mode);
    return valid ? kIOReturnSuccess : kIOReturnUnsupportedMode;
}

IOReturn NVDADisplayFramebuffer::setDetailedTimings(OSArray *array) {
    if (_fbLock == nullptr || _detailedModes == nullptr) {
        return kIOReturnNotReady;
    }
    if (array != nullptr) {
        setProperty(kIOFBDetailedTimingsKey, array);
    } else {
        removeProperty(kIOFBDetailedTimingsKey);
    }

    NVScopedLock fbGuard(_fbLock);
    _detailedModeCount = 0;
    if (array == nullptr) {
        return kIOReturnSuccess;
    }

    const unsigned int count = array->getCount();
    for (unsigned int i = 0; i < count && _detailedModeCount < kMaxDetailedModes; ++i) {
        OSData *data = OSDynamicCast(OSData, array->getObject(i));
        if (data == nullptr || data->getLength() < sizeof(IODetailedTimingInformationV2)) {
            continue;
        }
        const void *bytes = data->getBytesNoCopy();
        if (bytes == nullptr) {
            continue;
        }
        NVDetailedModeEntry &dst = _detailedModes[_detailedModeCount];
        memset(&dst, 0, sizeof(dst));
        memcpy(&dst.timing, bytes, sizeof(IODetailedTimingInformationV2));

        const IODetailedTimingInformationV2 &dt = dst.timing;
        // Public headers name offset 0 __reservedA[0]; IOGraphicsFamily stores detailedTimingModeID there.
        const auto modeId = static_cast<IODisplayModeID>(dt.__reservedA[0]);
        if (modeId == 0 ||
            modeId == -1 ||
            modeId == kOfflineModeId ||
            dt.horizontalActive == 0U ||
            dt.verticalActive == 0U ||
            dt.pixelClock == 0ULL) {
            continue;
        }

        const uint32_t logicalW = (dt.horizontalScaled > 0U) ? dt.horizontalScaled : dt.horizontalActive;
        const uint32_t logicalH = (dt.verticalScaled > 0U) ? dt.verticalScaled : dt.verticalActive;
        dst.mode.modeId = modeId;
        dst.mode.width = logicalW;
        dst.mode.height = logicalH;
        dst.mode.strideBytes = alignPitch256(logicalW, 4U);
        dst.mode.pixelClockHz = static_cast<uint32_t>(dt.pixelClock);
        dst.mode.preferred = false;
        dst.mode.hasKapiMode = true;

        struct NvKmsKapiDisplayModeTimings &t = dst.mode.kapiMode.timings;
        t.pixelClockHz = static_cast<NvU32>(dt.pixelClock);
        t.hVisible = dt.horizontalActive;
        t.hSyncStart = dt.horizontalActive + dt.horizontalSyncOffset;
        t.hSyncEnd = t.hSyncStart + dt.horizontalSyncPulseWidth;
        t.hTotal = dt.horizontalActive + dt.horizontalBlanking;
        t.vVisible = dt.verticalActive;
        t.vSyncStart = dt.verticalActive + dt.verticalSyncOffset;
        t.vSyncEnd = t.vSyncStart + dt.verticalSyncPulseWidth;
        t.vTotal = dt.verticalActive + dt.verticalBlanking;
        const uint64_t totalPx = static_cast<uint64_t>(t.hTotal) * static_cast<uint64_t>(t.vTotal);
        if (totalPx > 0ULL) {
            t.refreshRate = static_cast<NvU32>((dt.pixelClock * 1000ULL) / totalPx);
            dst.mode.refreshHz16_16 = static_cast<uint32_t>((dt.pixelClock << 16) / totalPx);
        } else {
            t.refreshRate = 60000U;
            dst.mode.refreshHz16_16 = (60U << 16);
        }
        if ((dt.horizontalSyncConfig & kIOSyncPositivePolarity) != 0U) {
            t.flags.hSyncPos = 1;
        } else {
            t.flags.hSyncNeg = 1;
        }
        if ((dt.verticalSyncConfig & kIOSyncPositivePolarity) != 0U) {
            t.flags.vSyncPos = 1;
        } else {
            t.flags.vSyncNeg = 1;
        }
        ++_detailedModeCount;
    }
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::getAttribute(IOSelect attribute, uintptr_t *value) {
    if (!value) {
        return kIOReturnBadArgument;
    }
    switch (attribute) {
    case kIOHardwareCursorAttribute:
        *value = (_adapter != nullptr &&
                  _adapter->nvkmsResInfo != nullptr &&
                  _adapter->nvkmsResInfo->caps.maxCursorSizeInPixels > 0U)
                     ? 1U
                     : 0U;
        return kIOReturnSuccess;
    case kIOMirrorAttribute:
    case kIOMirrorDefaultAttribute:
    case kIOVRAMSaveAttribute:
        *value = 0U;
        return kIOReturnSuccess;
    case kIOFBDisplayState: {
        NVScopedLock fbGuard(_fbLock);
        *value = (_connected && _currentModeId != kOfflineModeId && !_dpmsOff) ? kIOFBDisplayState_AlreadyActive : 0U;
        return kIOReturnSuccess;
    }
    case kIOFBVariableRefreshRate: {
        NVScopedLock fbGuard(_fbLock);
        *value = _vrrSupported ? 1U : 0U;
        return kIOReturnSuccess;
    }
    case kIOWindowServerActiveAttribute: {
        NVScopedLock fbGuard(_fbLock);
        *value = _wsaaState;
        return kIOReturnSuccess;
    }
    case kIOPowerStateAttribute:
    case kIOPowerAttribute: {
        NVScopedLock fbGuard(_fbLock);
        *value = _powerState;
        return kIOReturnSuccess;
    }
    default:
        return super::getAttribute(attribute, value);
    }
}

IOReturn NVDADisplayFramebuffer::setAttribute(IOSelect attribute, uintptr_t value) {
    switch (attribute) {
    case kIOWindowServerActiveAttribute: {
        const uint32_t state = static_cast<uint32_t>(value) & kIOWSAA_StateMask;
        NVScopedLock fbGuard(_fbLock);
        _wsaaState = static_cast<uint32_t>(value);
        if (state == kIOWSAA_Accelerated) {
            _wsaaAccelerated = true;
        } else if (state == kIOWSAA_From_Accelerated || state == kIOWSAA_Unaccelerated) {
            _wsaaAccelerated = false;
            updateScanoutBar1MappingLocked(true);
        }
        return kIOReturnSuccess;
    }

    case kIOFBVariableRefreshRate: {
        NVScopedLock fbGuard(_fbLock);
        _vrrEnabled = _vrrSupported && (value != 0U);
        if (_adapter != nullptr && _headIndex < NVKMS_KAPI_MAX_HEADS) {
            NVScopedLock flipGuard(_adapter->displayFlipLock);
            _adapter->heads[_headIndex].vrrEnabled = _vrrEnabled;
        }
        return kIOReturnSuccess;
    }

    case kIOFBHDRMetaDataAttribute: {
        NVScopedLock fbGuard(_fbLock);
        const auto *hdr = reinterpret_cast<const IOFBHDRMetaData *>(value);
        if (hdr == nullptr) {
            _hdrEnabled = false;
            _hdrEotf = NVKMS_INFOFRAME_EOTF_SDR_GAMMA;
            memset(&_hdrMeta, 0, sizeof(_hdrMeta));
        } else {
            _hdrEnabled = true;
            _hdrEotf = NVKMS_INFOFRAME_EOTF_ST2084;
            _hdrMeta.displayPrimaries[0].x = hdr->v1.displayPrimary_X0;
            _hdrMeta.displayPrimaries[0].y = hdr->v1.displayPrimary_Y0;
            _hdrMeta.displayPrimaries[1].x = hdr->v1.displayPrimary_X1;
            _hdrMeta.displayPrimaries[1].y = hdr->v1.displayPrimary_Y1;
            _hdrMeta.displayPrimaries[2].x = hdr->v1.displayPrimary_X2;
            _hdrMeta.displayPrimaries[2].y = hdr->v1.displayPrimary_Y2;
            _hdrMeta.whitePoint.x = hdr->v1.displayPrimary_X;
            _hdrMeta.whitePoint.y = hdr->v1.displayPrimary_Y;
            _hdrMeta.maxDisplayMasteringLuminance = hdr->v1.desiredLuminance_Max;
            _hdrMeta.minDisplayMasteringLuminance = hdr->v1.desiredLuminance_Min;
            _hdrMeta.maxCLL = hdr->v1.desiredLightLevel_Max;
            _hdrMeta.maxFALL = hdr->v1.desiredLightLevel_Avg;
        }
        return commitHdrUpdate();
    }

    case kIOPowerAttribute: {
        const unsigned long newState = static_cast<unsigned long>(value);
        unsigned long oldState = 0UL;
        {
            NVScopedLock fbGuard(_fbLock);
            oldState = _powerState;
        }
        if (newState == oldState) {
            return kIOReturnSuccess;
        }
        NVRM_DBG("head[%u]: power %lu -> %lu", _headIndex, oldState, newState);
        // States 0 (sleep) and 1 (doze) blank the display; only state >= 2 drives scanout.
        const bool wasOn = (oldState >= 2UL);
        const bool wantOn = (newState >= 2UL);
        // IOFramebuffer::handleEvent() checks controller->onPowerThread(); invoke synchronously outside _fbLock.
        if (wasOn && !wantOn) {
            (void)handleEvent(kIOFBNotifyWillPowerOff, nullptr);
            (void)handleEvent(kIOFBNotifyWillPowerOff, reinterpret_cast<void *>(1));
            {
                NVScopedLock fbGuard(_fbLock);
                _powerState = newState;
                (void)applyNvkmsDpms(true);
            }
        } else if (!wasOn && wantOn) {
            {
                NVScopedLock fbGuard(_fbLock);
                _powerState = newState;
                (void)applyNvkmsDpms(false);
            }
            (void)handleEvent(kIOFBNotifyDidPowerOn, reinterpret_cast<void *>(1));
        } else {
            NVScopedLock fbGuard(_fbLock);
            _powerState = newState;
        }
        return kIOReturnSuccess;
    }

    case kIOSystemPowerAttribute: {
        if (value == 0U) {
            (void)handleEvent(kIOFBNotifyWillSleep, nullptr);
            (void)handleEvent(kIOFBNotifyWillSleep, reinterpret_cast<void *>(1));
        } else {
            (void)handleEvent(kIOFBNotifyWillWake, reinterpret_cast<void *>(1));
            (void)handleEvent(kIOFBNotifyDidWake, reinterpret_cast<void *>(1));
        }
        return kIOReturnSuccess;
    }

    case kIOVRAMSaveAttribute:
        return kIOReturnSuccess;

    default:
        return super::setAttribute(attribute, value);
    }
}

IOReturn NVDADisplayFramebuffer::getAttributeForConnection(IOIndex connectIndex, IOSelect attribute, uintptr_t *value) {
    if (connectIndex != 0) {
        return kIOReturnBadArgument;
    }
    switch (attribute) {
    case kConnectionSupportsHLDDCSense:
        return kIOReturnSuccess;
    case kConnectionFlags:
        if (value) {
            *value = 0U;
        }
        return kIOReturnSuccess;
    case kConnectionChanged:
        return kIOReturnSuccess;
    case kConnectionEnable:
    case kConnectionCheckEnable:
        if (value) {
            NVScopedLock fbGuard(_fbLock);
            *value = (_connected || _usingBootConsoleFallback) ? 1U : 0U;
        }
        return kIOReturnSuccess;
    case kConnectionColorModesSupported:
        if (value) {
            *value = 0x00000111U; // RGB | YCbCr422 | YCbCr444
        }
        return kIOReturnSuccess;
    case kConnectionColorMode:
        if (value) {
            *value = 0x00000001U; // RGB
        }
        return kIOReturnSuccess;
    case kConnectionColorDepthsSupported:
    case kConnectionControllerDepthsSupported:
        if (value) {
            *value = kIODisplayRGBColorComponentBits8 |
                     kIODisplayRGBColorComponentBits10 |
                     kIODisplayRGBColorComponentBits12;
        }
        return kIOReturnSuccess;
    case kConnectionControllerColorDepth:
        if (value) {
            NVScopedLock fbGuard(_fbLock);
            if (_colorBpc >= 12U) {
                *value = kIODisplayRGBColorComponentBits12;
            } else if (_colorBpc >= 10U) {
                *value = kIODisplayRGBColorComponentBits10;
            } else {
                *value = kIODisplayRGBColorComponentBits8;
            }
        }
        return kIOReturnSuccess;
    case kConnectionControllerDitherControl:
        if (value) {
            *value = kIODisplayDitherDefault;
        }
        return kIOReturnSuccess;
    case kConnectionEnableAudio:
        if (value) {
            *value = 1U;
        }
        return kIOReturnSuccess;
    default:
        return super::getAttributeForConnection(connectIndex, attribute, value);
    }
}

IOReturn NVDADisplayFramebuffer::setAttributeForConnection(IOIndex connectIndex, IOSelect attribute, uintptr_t value) {
    if (connectIndex != 0) {
        return kIOReturnBadArgument;
    }
    switch (attribute) {
    case kConnectionPower: {
        NVScopedLock fbGuard(_fbLock);
        return applyNvkmsDpms(value == kIODisplayPowerStateOff);
    }
    case kConnectionProbe:
        refreshDisplayState(0, true, true);
        return kIOReturnSuccess;
    case kConnectionHandleDisplayPortEvent:
        if (value == kIODPEventStart || value == kIODPEventForceRetrain) {
            refreshDisplayState(0, true);
        }
        return kIOReturnSuccess;
    case kConnectionPostWake:
    case kConnectionEnableAudio:
    case kConnectionColorMode:
    case kConnectionControllerColorDepth:
    case kConnectionControllerDitherControl:
        return kIOReturnSuccess;
    default:
        return super::setAttributeForConnection(connectIndex, attribute, value);
    }
}

IOReturn NVDADisplayFramebuffer::connectFlags(IOIndex connectIndex, IODisplayModeID displayMode, IOOptionBits *flags) {
    if (connectIndex != 0 || !flags || displayMode == 0 || displayMode == -1) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    if (displayMode == kOfflineModeId) {
        *flags = 0U;
        return kIOReturnSuccess;
    }
    const NVDisplayModeEntry *m = findModeLocked(displayMode);
    if (!m) {
        return kIOReturnBadArgument;
    }
    *flags = kDisplayModeValidFlag | kDisplayModeSafeFlag | (m->preferred ? kDisplayModeDefaultFlag : 0U);
    return kIOReturnSuccess;
}

bool NVDADisplayFramebuffer::hasDDCConnect(IOIndex connectIndex) {
    if (connectIndex != 0) {
        return false;
    }
    NVScopedLock fbGuard(_fbLock);
    return _connected && _edidLength >= 128U;
}

IOReturn NVDADisplayFramebuffer::getDDCBlock(IOIndex connectIndex,
                                             UInt32 blockNumber,
                                             IOSelect blockType,
                                             IOOptionBits options,
                                             UInt8 *data,
                                             IOByteCount *length) {
    (void)options;
    if (connectIndex != 0 || blockType != kIODDCBlockTypeEDID || blockNumber == 0 || !data || !length) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    const uint32_t offset = (blockNumber - 1U) * 128U;
    if (!_connected || offset + 128U > _edidLength || *length < 128U) {
        return kIOReturnUnsupported;
    }
    memcpy(data, _edidData + offset, 128U);
    *length = 128U;
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::doI2CRequest(UInt32 bus, struct IOI2CBusTiming *timing, struct IOI2CRequest *request) {
    (void)timing;
    if (bus != 0 || request == nullptr) {
        return kIOReturnBadArgument;
    }

    NvKmsKapiDisplay dpy = 0;
    NvKmsConnectorSignalFormat sigFmt = NVKMS_CONNECTOR_SIGNAL_FORMAT_UNKNOWN;
    {
        NVScopedLock fbGuard(_fbLock);
        if (!_connected || _displayHandle == 0) {
            request->result = kIOReturnNoDevice;
            return kIOReturnNoDevice;
        }
        dpy = _displayHandle;
        sigFmt = _signalFormat;
    }

    const bool isDp = (sigFmt == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP);
    const bool useSubAddr = ((request->commFlags & kIOI2CUseSubAddressCommFlag) != 0U);
    auto *sendPtr = reinterpret_cast<uint8_t *>(request->sendBuffer);
    auto *replyPtr = reinterpret_cast<uint8_t *>(request->replyBuffer);
    IOReturn rc = kIOReturnSuccess;

    // Native DisplayPort AUX (DPCD 20-bit address).
    if (request->sendTransactionType == kIOI2CDisplayPortNativeTransactionType ||
        request->replyTransactionType == kIOI2CDisplayPortNativeTransactionType) {
        if (!isDp) {
            request->result = kIOReturnUnsupportedMode;
            return kIOReturnUnsupportedMode;
        }
        if (request->sendTransactionType == kIOI2CDisplayPortNativeTransactionType && request->sendBytes > 0U) {
            uint32_t len = request->sendBytes;
            rc = NVRMOpenRegistry::rmDisplayDpAuxNative(_adapter, dpy, request->sendAddress, true, sendPtr, &len);
            request->sendBytes = len;
        }
        if (rc == kIOReturnSuccess &&
            request->replyTransactionType == kIOI2CDisplayPortNativeTransactionType &&
            request->replyBytes > 0U) {
            uint32_t len = request->replyBytes;
            rc = NVRMOpenRegistry::rmDisplayDpAuxNative(_adapter, dpy, request->replyAddress, false, replyPtr, &len);
            request->replyBytes = len;
        }
        request->result = rc;
        if (rc == kIOReturnSuccess && request->completion != nullptr) {
            request->completion(request);
        }
        return rc;
    }

    // Copy send payload if sendBuffer and replyBuffer overlap so write phase does not corrupt read phase.
    uint8_t *sendStage = sendPtr;
    uint32_t sendStageSize = 0U;
    if (request->sendTransactionType != kIOI2CNoTransactionType &&
        request->replyTransactionType != kIOI2CNoTransactionType &&
        sendPtr != nullptr &&
        replyPtr != nullptr &&
        request->sendBytes > 0U &&
        request->replyBytes > 0U &&
        request->sendBytes <= 4096U) {
        const uintptr_t sendStart = reinterpret_cast<uintptr_t>(sendPtr);
        const uintptr_t replyStart = reinterpret_cast<uintptr_t>(replyPtr);
        const bool rangesOverlap = (sendStart <= replyStart)
                                       ? ((replyStart - sendStart) < static_cast<uintptr_t>(request->sendBytes))
                                       : ((sendStart - replyStart) < static_cast<uintptr_t>(request->replyBytes));
        if (rangesOverlap) {
            sendStage = static_cast<uint8_t *>(IOMalloc(request->sendBytes));
            if (sendStage == nullptr) {
                request->result = kIOReturnNoMemory;
                return kIOReturnNoMemory;
            }
            memcpy(sendStage, sendPtr, request->sendBytes);
            sendStageSize = request->sendBytes;
        }
    }

    const bool combined = (request->sendTransactionType == kIOI2CCombinedTransactionType) ||
                          (request->replyTransactionType == kIOI2CCombinedTransactionType);

    if (isDp) {
        // I2C-over-AUX uses 7-bit slave address (macOS IOI2CRequest stores 8-bit shifted address).
        if (request->sendTransactionType != kIOI2CNoTransactionType) {
            const uint32_t addr7 = (request->sendAddress >> 1) & 0x7FU;
            const bool mot = combined && (request->replyTransactionType != kIOI2CNoTransactionType);
            if (useSubAddr) {
                uint8_t sub = request->sendSubAddress;
                uint32_t one = 1U;
                rc = NVRMOpenRegistry::rmDisplayDpAuxI2c(
                    _adapter, dpy, addr7, true, (request->sendBytes > 0U) || mot, &sub, &one);
            }
            if (rc == kIOReturnSuccess && (request->sendBytes > 0U || !useSubAddr)) {
                uint32_t len = request->sendBytes;
                rc = NVRMOpenRegistry::rmDisplayDpAuxI2c(_adapter, dpy, addr7, true, mot, sendStage, &len);
                request->sendBytes = len;
            }
        }
        if (rc == kIOReturnSuccess && request->replyTransactionType != kIOI2CNoTransactionType) {
            if (request->minReplyDelay > 0ULL) {
                uint64_t delayNs = 0ULL;
                absolutetime_to_nanoseconds(request->minReplyDelay, &delayNs);
                if (delayNs >= 1000000ULL) {
                    IOSleep(static_cast<unsigned int>(delayNs / 1000000ULL));
                } else if (delayNs >= 1000ULL) {
                    IODelay(static_cast<unsigned int>(delayNs / 1000ULL));
                }
            }
            const uint32_t addr7 = (request->replyAddress >> 1) & 0x7FU;
            if (useSubAddr && request->sendTransactionType == kIOI2CNoTransactionType) {
                uint8_t sub = request->replySubAddress;
                uint32_t one = 1U;
                rc = NVRMOpenRegistry::rmDisplayDpAuxI2c(_adapter, dpy, addr7, true, true, &sub, &one);
            }
            if (rc == kIOReturnSuccess) {
                uint32_t len = request->replyBytes;
                rc = NVRMOpenRegistry::rmDisplayDpAuxI2c(_adapter, dpy, addr7, false, false, replyPtr, &len);
                request->replyBytes = len;
            }
        }
    } else {
        // Native HDMI/TMDS I2C via NV40_I2C.
        if (combined &&
            request->sendTransactionType != kIOI2CNoTransactionType &&
            request->replyTransactionType != kIOI2CNoTransactionType &&
            request->sendBytes == 1U &&
            sendStage != nullptr &&
            (request->sendAddress & 0xFEU) == (request->replyAddress & 0xFEU)) {
            rc = NVRMOpenRegistry::rmDisplayI2cTransfer(_adapter,
                                                        dpy,
                                                        static_cast<uint8_t>(request->replyAddress & 0xFEU),
                                                        true,
                                                        sendStage[0],
                                                        false,
                                                        replyPtr,
                                                        request->replyBytes);
        } else {
            if (request->sendTransactionType != kIOI2CNoTransactionType) {
                rc = NVRMOpenRegistry::rmDisplayI2cTransfer(_adapter,
                                                            dpy,
                                                            static_cast<uint8_t>(request->sendAddress & 0xFEU),
                                                            useSubAddr,
                                                            request->sendSubAddress,
                                                            true,
                                                            sendStage,
                                                            request->sendBytes);
            }
            if (rc == kIOReturnSuccess && request->replyTransactionType != kIOI2CNoTransactionType) {
                if (request->minReplyDelay > 0ULL) {
                    uint64_t delayNs = 0ULL;
                    absolutetime_to_nanoseconds(request->minReplyDelay, &delayNs);
                    if (delayNs >= 1000000ULL) {
                        IOSleep(static_cast<unsigned int>(delayNs / 1000000ULL));
                    } else if (delayNs >= 1000ULL) {
                        IODelay(static_cast<unsigned int>(delayNs / 1000ULL));
                    }
                }
                rc = NVRMOpenRegistry::rmDisplayI2cTransfer(
                    _adapter,
                    dpy,
                    static_cast<uint8_t>(request->replyAddress & 0xFEU),
                    useSubAddr && (request->sendTransactionType == kIOI2CNoTransactionType),
                    request->replySubAddress,
                    false,
                    replyPtr,
                    request->replyBytes);
            }
        }
    }

    if (sendStageSize > 0U && sendStage != nullptr) {
        IOFree(sendStage, sendStageSize);
    }

    if (rc == kIOReturnSuccess &&
        request->replyTransactionType == kIOI2CDDCciReplyTransactionType &&
        replyPtr != nullptr &&
        request->replyBytes >= 2U) {
        const uint32_t ddcLen = (static_cast<uint32_t>(replyPtr[1]) & 0x7FU) + 3U;
        if (ddcLen < request->replyBytes) {
            request->replyBytes = ddcLen;
        }
    }

    request->result = rc;
    if (rc == kIOReturnSuccess && request->completion != nullptr) {
        request->completion(request);
    }
    return rc;
}

IOReturn NVDADisplayFramebuffer::setGammaTable(UInt32 channelCount, UInt32 dataCount, UInt32 dataWidth, void *data) {
    return setGammaTable(channelCount, dataCount, dataWidth, data, false);
}

IOReturn NVDADisplayFramebuffer::setGammaTable(
    UInt32 channelCount, UInt32 dataCount, UInt32 dataWidth, void *data, bool syncToVBL) {
    (void)syncToVBL;
    if (data == nullptr ||
        dataCount == 0U ||
        dataCount > kMaxGammaEntries ||
        (channelCount != 1U && channelCount != 3U) ||
        dataWidth == 0U ||
        dataWidth > 16U) {
        return kIOReturnBadArgument;
    }

    NVScopedLock fbGuard(_fbLock);
    if (_gammaCache == nullptr) {
        return kIOReturnNoMemory;
    }

    uint16_t *dstR = _gammaCache;
    uint16_t *dstG = _gammaCache + kMaxGammaEntries;
    uint16_t *dstB = _gammaCache + (2U * kMaxGammaEntries);
    const uint32_t maxRaw = (1U << dataWidth) - 1U;

    if (dataWidth <= 8U) {
        const auto *src = static_cast<const uint8_t *>(data);
        for (uint32_t i = 0; i < dataCount; ++i) {
            uint32_t rRaw = src[i];
            uint32_t gRaw = (channelCount == 3U) ? src[dataCount + i] : rRaw;
            uint32_t bRaw = (channelCount == 3U) ? src[(2U * dataCount) + i] : rRaw;
            if (rRaw > maxRaw) {
                rRaw = maxRaw;
            }
            if (gRaw > maxRaw) {
                gRaw = maxRaw;
            }
            if (bRaw > maxRaw) {
                bRaw = maxRaw;
            }
            dstR[i] = static_cast<uint16_t>((rRaw * 65535U + (maxRaw >> 1)) / maxRaw);
            dstG[i] = static_cast<uint16_t>((gRaw * 65535U + (maxRaw >> 1)) / maxRaw);
            dstB[i] = static_cast<uint16_t>((bRaw * 65535U + (maxRaw >> 1)) / maxRaw);
        }
    } else {
        const auto *src = static_cast<const uint16_t *>(data);
        for (uint32_t i = 0; i < dataCount; ++i) {
            uint32_t rRaw = src[i];
            uint32_t gRaw = (channelCount == 3U) ? src[dataCount + i] : rRaw;
            uint32_t bRaw = (channelCount == 3U) ? src[(2U * dataCount) + i] : rRaw;
            if (rRaw > maxRaw) {
                rRaw = maxRaw;
            }
            if (gRaw > maxRaw) {
                gRaw = maxRaw;
            }
            if (bRaw > maxRaw) {
                bRaw = maxRaw;
            }
            dstR[i] = static_cast<uint16_t>((rRaw * 65535U + (maxRaw >> 1)) / maxRaw);
            dstG[i] = static_cast<uint16_t>((gRaw * 65535U + (maxRaw >> 1)) / maxRaw);
            dstB[i] = static_cast<uint16_t>((bRaw * 65535U + (maxRaw >> 1)) / maxRaw);
        }
    }

    _gammaCount = dataCount;
    _gammaLoaded = true;
    _gammaDirty = true;
    return commitOlutUpdate(true);
}

IOReturn NVDADisplayFramebuffer::setCursorImage(void *cursorImage) {
    if (_adapter == nullptr ||
        _headIndex >= _adapter->numHwHeads ||
        !_adapter->nvkmsKapiReady ||
        _adapter->nvkmsKapiDevice == nullptr ||
        _adapter->nvkmsResInfo == nullptr) {
        return kIOReturnUnsupported;
    }
    const uint32_t maxCursor = _adapter->nvkmsResInfo->caps.maxCursorSizeInPixels;
    if (maxCursor == 0U) {
        return kIOReturnUnsupported;
    }
    const uint32_t cursorDim = (maxCursor >= 256U) ? 256U : ((maxCursor >= 64U) ? 64U : maxCursor);

    IOHardwareCursorDescriptor desc {};
    desc.majorVersion = kHardwareCursorDescriptorMajorVersion;
    desc.minorVersion = kHardwareCursorDescriptorMinorVersion;
    desc.width = cursorDim;
    desc.height = cursorDim;
    desc.bitDepth = kIO32ARGBPixelFormat;
    desc.supportedSpecialEncodings = kTransparentEncodedPixel;
    desc.specialEncodings[kTransparentEncoding] = 0U;

    IOHardwareCursorInfo info {};
    info.majorVersion = kHardwareCursorInfoMajorVersion;
    info.minorVersion = kHardwareCursorInfoMinorVersion;

    // IOFramebuffer probes hardware cursor support with cursorImage == NULL; always call convertCursorImage().
    if (cursorImage == nullptr) {
        return convertCursorImage(nullptr, &desc, &info) ? kIOReturnSuccess : kIOReturnUnsupported;
    }

    const size_t stagingBytes = static_cast<size_t>(cursorDim) * static_cast<size_t>(cursorDim) * 4U;
    auto *staging = static_cast<uint8_t *>(IOMallocZero(stagingBytes));
    if (staging == nullptr) {
        return kIOReturnNoMemory;
    }

    info.hardwareCursorData = staging;
    if (!convertCursorImage(cursorImage, &desc, &info)) {
        IOFree(staging, stagingBytes);
        return kIOReturnUnsupported;
    }

    const uint32_t srcW = (info.cursorWidth > 0U && info.cursorWidth <= cursorDim) ? info.cursorWidth : cursorDim;
    const uint32_t srcH = (info.cursorHeight > 0U && info.cursorHeight <= cursorDim) ? info.cursorHeight : cursorDim;
    const uint32_t pitchBytes = alignPitch256(cursorDim, 4U);
    const uint64_t allocBytes = (static_cast<uint64_t>(pitchBytes) * cursorDim + 4095ULL) & ~4095ULL;

    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    if (kapi.allocateMemory == nullptr || kapi.createSurface == nullptr || kapi.mapMemory == nullptr) {
        IOFree(staging, stagingBytes);
        return kIOReturnUnsupported;
    }
    NVNvkmsDeviceRef devRef(_adapter);
    struct NvKmsKapiDevice *dev = devRef.get();
    if (dev == nullptr) {
        IOFree(staging, stagingBytes);
        return kIOReturnUnsupported;
    }

    NVScopedLock fbGuard(_fbLock);
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    uint32_t nextSlot = 0U;
    bool needAlloc = false;
    void *slotCpu = nullptr;
    {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        nextSlot = head.cursorSlot ^ 1U;
        needAlloc = (head.cursorSurf[nextSlot] == nullptr);
        slotCpu = head.cursorCpu[nextSlot];
    }

    struct NvKmsKapiMemory *newMem = nullptr;
    struct NvKmsKapiSurface *newSurf = nullptr;
    void *newCpu = nullptr;
    if (needAlloc) {
        NvU8 compressible = 0;
        struct NvKmsKapiAllocateMemoryParams memParams {};
        memParams.layout = NvKmsSurfaceMemoryLayoutPitch;
        memParams.type = NVKMS_KAPI_ALLOCATION_TYPE_SCANOUT;
        memParams.size = allocBytes;
        memParams.noDisplayCaching = NV_FALSE;
        memParams.useVideoMemory = NV_TRUE;
        memParams.compressible = &compressible;
        newMem = kapi.allocateMemory(dev, &memParams);
        if (newMem == nullptr) {
            IOFree(staging, stagingBytes);
            return kIOReturnNoMemory;
        }
        if (!kapi.mapMemory(dev, newMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, &newCpu) || newCpu == nullptr) {
            if (kapi.freeMemory != nullptr) {
                kapi.freeMemory(dev, newMem);
            }
            IOFree(staging, stagingBytes);
            return kIOReturnNoMemory;
        }
        struct NvKmsKapiCreateSurfaceParams surfParams {};
        surfParams.planes[0].memory = newMem;
        surfParams.planes[0].offset = 0;
        surfParams.planes[0].pitch = pitchBytes;
        surfParams.width = cursorDim;
        surfParams.height = cursorDim;
        surfParams.format = NvKmsSurfaceMemoryFormatA8R8G8B8;
        surfParams.explicit_layout = NV_TRUE;
        surfParams.layout = NvKmsSurfaceMemoryLayoutPitch;
        newSurf = kapi.createSurface(dev, &surfParams);
        if (newSurf == nullptr) {
            if (kapi.unmapMemory != nullptr) {
                kapi.unmapMemory(dev, newMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, newCpu);
            }
            if (kapi.freeMemory != nullptr) {
                kapi.freeMemory(dev, newMem);
            }
            IOFree(staging, stagingBytes);
            return kIOReturnNoResources;
        }
        slotCpu = newCpu;
    }

    auto *dst = static_cast<uint8_t *>(slotCpu);
    memset(dst, 0, static_cast<size_t>(pitchBytes) * cursorDim);
    for (uint32_t y = 0; y < srcH; ++y) {
        memcpy(dst + (static_cast<size_t>(y) * pitchBytes), staging + (static_cast<size_t>(y) * srcW * 4U), srcW * 4U);
    }
    __asm__ __volatile__("sfence" ::: "memory");
    IOFree(staging, stagingBytes);

    bool visible = false;
    {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        if (needAlloc) {
            head.cursorMem[nextSlot] = newMem;
            head.cursorCpu[nextSlot] = newCpu;
            head.cursorSurf[nextSlot] = newSurf;
        }
        head.cursorSize = cursorDim;
        head.cursorSlot = nextSlot;
        head.cursorValid = true;
        visible = head.cursorVisible;
    }

    if (visible) {
        const IOReturn rc = commitCursorUpdate(true, false);
        if (rc != kIOReturnSuccess) {
            NVScopedLock flipGuard(_adapter->displayFlipLock);
            head.cursorValid = false;
        }
        return rc;
    }
    return kIOReturnSuccess;
}

IOReturn NVDADisplayFramebuffer::setCursorState(SInt32 x, SInt32 y, bool visible) {
    if (_adapter == nullptr || _headIndex >= _adapter->numHwHeads) {
        return kIOReturnUnsupported;
    }
    NVScopedLock fbGuard(_fbLock);
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    bool visChanged = false;
    bool posChanged = false;
    {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        visChanged = (head.cursorVisible != visible);
        posChanged = (head.cursorX != x) || (head.cursorY != y);
        head.cursorX = x;
        head.cursorY = y;
        head.cursorVisible = visible;
    }
    if (!visChanged && !posChanged) {
        return kIOReturnSuccess;
    }
    return commitCursorUpdate(visChanged, posChanged || visChanged);
}

IOReturn NVDADisplayFramebuffer::registerForInterruptType(
    IOSelect interruptType, IOFBInterruptProc proc, OSObject *target, void *ref, void **interruptRef) {
    if (!proc || !interruptRef) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    if (interruptType == kIOFBVBLInterruptType) {
        if (!_adapter || _headIndex >= _adapter->numHwHeads) {
            return kIOReturnUnsupported;
        }
        unregisterVblankLocked();
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
        _vblIntr.type = interruptType;
        _vblIntr.proc = proc;
        _vblIntr.target = target;
        _vblIntr.ref = ref;
        _vblIntr.enabled = true;
        IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
        if (!_adapter->vblankRgIntrUnsupported && _adapter->nvkmsKapiTable.registerVblankIntrCallback != nullptr) {
            NVNvkmsDeviceRef devRef(_adapter);
            struct NvKmsKapiDevice *dev = devRef.get();
            if (dev != nullptr) {
                _vblIntr.vblankHandle = _adapter->nvkmsKapiTable.registerVblankIntrCallback(
                    dev,
                    _headIndex,
                    &NVDADisplayFramebuffer::nvkmsVblankCallback,
                    static_cast<NvU64>(reinterpret_cast<uintptr_t>(this)));
                if (_vblIntr.vblankHandle == nullptr) {
                    _adapter->vblankRgIntrUnsupported = true;
                }
            }
        }
        if (_vblIntr.vblankHandle == nullptr) {
            (void)NVRMOpenRegistry::rmRegisterVblankCallback(_adapter,
                                                             _headIndex,
                                                             &NVDADisplayFramebuffer::rmVblankCallback,
                                                             this,
                                                             nullptr,
                                                             &_vblIntr.rmVblankHandle);
        }
        NVRM_DBG("head[%u]: VBL IRQ registered (%s)",
                 _headIndex,
                 (_vblIntr.vblankHandle != nullptr) ? "nvkms-rg"
                                                    : ((_vblIntr.rmVblankHandle != 0) ? "rm-nv9010" : "none"));
        *interruptRef = &_vblIntr;
        return kIOReturnSuccess;
    }
    if (interruptType == kIOFBConnectInterruptType) {
        _connectIntr.type = interruptType;
        _connectIntr.proc = proc;
        _connectIntr.target = target;
        _connectIntr.ref = ref;
        _connectIntr.enabled = true;
        *interruptRef = &_connectIntr;
        return kIOReturnSuccess;
    }
    return kIOReturnUnsupported;
}

IOReturn NVDADisplayFramebuffer::unregisterInterrupt(void *interruptRef) {
    if (!interruptRef) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    if (interruptRef == &_vblIntr) {
        unregisterVblankLocked();
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
        _vblIntr.proc = nullptr;
        _vblIntr.target = nullptr;
        _vblIntr.ref = nullptr;
        _vblIntr.enabled = false;
        IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
        return kIOReturnSuccess;
    }
    if (interruptRef == &_connectIntr) {
        _connectIntr.proc = nullptr;
        _connectIntr.target = nullptr;
        _connectIntr.ref = nullptr;
        _connectIntr.enabled = false;
        return kIOReturnSuccess;
    }
    return kIOReturnBadArgument;
}

IOReturn NVDADisplayFramebuffer::setInterruptState(void *interruptRef, UInt32 state) {
    if (!interruptRef) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    if (interruptRef == &_vblIntr) {
        const IOInterruptState s = IOSimpleLockLockDisableInterrupt(_vblLock);
        _vblIntr.enabled = (state != kDisabledInterruptState);
        IOSimpleLockUnlockEnableInterrupt(_vblLock, s);
        return kIOReturnSuccess;
    }
    if (interruptRef == &_connectIntr) {
        _connectIntr.enabled = (state != kDisabledInterruptState);
        return kIOReturnSuccess;
    }
    return kIOReturnBadArgument;
}

OSDefineMetaClassAndStructors(NVDC, AppleGraphicsDeviceControl);

NVDC *NVDC::withAdapter(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr) {
        return nullptr;
    }
    auto *agdc = OSTypeAlloc(NVDC);
    if (agdc == nullptr) {
        return nullptr;
    }
    if (!agdc->init()) {
        agdc->release();
        return nullptr;
    }
    agdc->_adapter = adapter;
    agdc->_controllerEnabled = 1U;
    return agdc;
}

bool NVDC::start(IOService *provider) {
    if (_adapter == nullptr || provider == nullptr) {
        return false;
    }
    setProperty("NeedsPolicyDriver", kOSBooleanFalse);
    return super::start(provider);
}

void NVDC::stop(IOService *provider) {
    super::stop(provider);
    _adapter = nullptr;
}

void NVDC::free() {
    _adapter = nullptr;
    super::free();
}

static void fillAgdcDpLinkConfig(NVRMOpenAdapter *adapter,
                                 NvKmsKapiDisplay displayHandle,
                                 bool connected,
                                 bool active,
                                 bool isDp,
                                 AGDCDPLinkConfig_t *outCfg) {
    memset(outCfg, 0, sizeof(*outCfg));
    outCfg->version = 0x0102U;
    outCfg->maxLinkRate = 0x1EU; // HBR3 (8.1 Gbps)
    outCfg->maxLaneCount = 4U;
    outCfg->maxBpcMask = 0x06U; // 10-bit (0x04) + 12-bit (0x02)
    outCfg->active = active ? 1U : 0U;

    if (!connected || displayHandle == 0 || adapter == nullptr) {
        return;
    }
    if (isDp) {
        int64_t rate10Mhz = 0;
        if (NVRMOpenRegistry::nvkmsQueryDpyAttribute(
                adapter, displayHandle, NV_KMS_DPY_ATTRIBUTE_DISPLAYPORT_LINK_RATE_10MHZ, &rate10Mhz) &&
            rate10Mhz > 0) {
            outCfg->curLinkRate = static_cast<uint8_t>(rate10Mhz / 27LL);
        } else {
            outCfg->curLinkRate = 0x14U; // HBR2 default
        }
        int64_t linkType = 0;
        if (NVRMOpenRegistry::nvkmsQueryDpyAttribute(
                adapter, displayHandle, NV_KMS_DPY_ATTRIBUTE_DIGITAL_LINK_TYPE, &linkType)) {
            if (linkType == NV_KMS_DPY_ATTRIBUTE_DIGITAL_LINK_TYPE_QUAD) {
                outCfg->curLaneCount = 4U;
            } else if (linkType == NV_KMS_DPY_ATTRIBUTE_DIGITAL_LINK_TYPE_DUAL) {
                outCfg->curLaneCount = 2U;
            } else {
                outCfg->curLaneCount = 1U;
            }
        } else {
            outCfg->curLaneCount = 4U;
        }
    }
}

IOReturn NVDC::handleVendorInfo(void *outBuf, unsigned long *outSize) {
    if (outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCVendorInfo_t)) {
        return kIOReturnBadArgument;
    }
    auto *vi = static_cast<AGDCVendorInfo_t *>(outBuf);
    memset(vi, 0, sizeof(*vi));
    vi->version = 0x00030000U;
    strlcpy(vi->name, "NVIDIA", sizeof(vi->name));
    vi->vendorID = 0x10DEU;
    vi->vendorType = 2U;
    *outSize = sizeof(AGDCVendorInfo_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleGPUCapability(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCGPUCapability_t)) {
        return kIOReturnBadArgument;
    }
    auto *cap = static_cast<AGDCGPUCapability_t *>(outBuf);
    memset(cap, 0, sizeof(*cap));

    uint64_t portMap = 0ULL;
    uint64_t dpPortMap = 0ULL;
    uint64_t nonDpPortMap = 0ULL;
    uint32_t dpCount = 0U;
    uint32_t nonDpCount = 0U;

    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount && i < 63U; ++i) {
            const NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[i];
            const uint64_t bit = 1ULL << pe.portId;
            portMap |= bit;
            if (pe.hasDp) {
                dpPortMap |= bit;
                dpCount++;
            }
            if (pe.hasNonDp) {
                nonDpPortMap |= bit;
                nonDpCount++;
            }
        }
    }

    cap->portMap = portMap;
    cap->mstPortMap = dpPortMap;
    cap->nonDpPortMap = nonDpPortMap;
    cap->dpPortMap = dpPortMap;
    cap->maxNonDpStreams = (nonDpCount > 0U) ? _adapter->numHwHeads : 0U;
    cap->maxDpStreams = (dpCount > 0U) ? _adapter->numHwHeads : 0U;
    cap->maxMstStreams = (dpCount > 0U) ? _adapter->numHwHeads : 0U;
    cap->maxTotalStreams = _adapter->numHwHeads;
    cap->fbCount = (_adapter->numHeads <= 8U) ? _adapter->numHeads : 8U;
    cap->gpuProviderPtr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(_adapter->pciDevice));
    for (uint32_t h = 0; h < cap->fbCount && h < NVKMS_KAPI_MAX_HEADS; ++h) {
        cap->fbPtrs[h] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(_adapter->heads[h].framebuffer));
    }
    *outSize = sizeof(AGDCGPUCapability_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleLinkConfig(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCLinkConfig_t)) {
        return kIOReturnBadArgument;
    }
    auto *lc = static_cast<AGDCLinkConfig_t *>(outBuf);
    const uint32_t fbIndex = lc->fbIndex;
    if (fbIndex >= _adapter->numHeads ||
        fbIndex >= NVKMS_KAPI_MAX_HEADS ||
        _adapter->heads[fbIndex].framebuffer == nullptr) {
        return kIOReturnBadArgument;
    }

    IODisplayModeID modeId = -1;
    uint32_t portId = 0U;
    bool active = false;
    bool isDp = false;
    uint32_t colorBpc = 8U;
    bool hdrEnabled = false;
    struct NvKmsKapiDisplayModeTimings t {};
    const bool online = _adapter->heads[fbIndex].framebuffer->copyAgdcLinkInfo(
        &modeId, &portId, &active, &isDp, &t, nullptr, &colorBpc, &hdrEnabled);

    memset(lc, 0, sizeof(*lc));
    lc->fbIndex = fbIndex;
    if (!online || modeId <= 0) {
        lc->modeID = -1;
        lc->flags = 0x0AULL;
        lc->streamState = 0x80000000U;
    } else {
        lc->modeID = modeId;
        lc->flags = active ? 0x1DULL : (0x01ULL | 0x04ULL | ((t.hVisible > 0U) ? 0x10ULL : 0ULL));
        lc->pixelClockHz = t.pixelClockHz;
        lc->minPixelClockHz = t.pixelClockHz;
        lc->maxPixelClockHz = t.pixelClockHz;
        lc->hActive = t.hVisible;
        lc->hBlank = (t.hTotal > t.hVisible) ? (t.hTotal - t.hVisible) : 0U;
        lc->hSyncOffset = (t.hSyncStart > t.hVisible) ? (t.hSyncStart - t.hVisible) : 0U;
        lc->hSyncWidth = (t.hSyncEnd > t.hSyncStart) ? (t.hSyncEnd - t.hSyncStart) : 0U;
        lc->vActive = t.vVisible;
        lc->vBlank = (t.vTotal > t.vVisible) ? (t.vTotal - t.vVisible) : 0U;
        lc->vSyncOffset = (t.vSyncStart > t.vVisible) ? (t.vSyncStart - t.vVisible) : 0U;
        lc->vSyncWidth = (t.vSyncEnd > t.vSyncStart) ? (t.vSyncEnd - t.vSyncStart) : 0U;
        lc->pixelEncoding = kIOPixelEncodingRGB444;
        lc->bitsPerColorComponent = colorBpcToMask(colorBpc);
        lc->colorimetry = hdrEnabled ? kIOColorimetryBT2100 : kIOColorimetryNativeRGB;
        lc->dynamicRange = hdrEnabled ? kIODynamicRangeHDR10 : kIODynamicRangeSDR;
        lc->streamAddr.port = portId;
        lc->streamAddr.stream = 0U;
        lc->streamState = active ? 1U : 0x80000000U;
    }
    *outSize = sizeof(AGDCLinkConfig_t);
    return kIOReturnSuccess;
}

static inline void writeU32(uint8_t *base, size_t off, uint32_t v) { memcpy(base + off, &v, sizeof(v)); }
static inline void writeU64(uint8_t *base, size_t off, uint64_t v) { memcpy(base + off, &v, sizeof(v)); }

IOReturn NVDC::handleExtendedCapability(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr ||
        outBuf == nullptr ||
        outSize == nullptr ||
        *outSize < sizeof(AGDCFBGetExtendedCapability_t)) {
        return kIOReturnBadArgument;
    }
    auto *ext = static_cast<AGDCFBGetExtendedCapability_t *>(outBuf);
    const uint32_t fbIndex = ext->fbIndex;
    const uint32_t capType = ext->capType;
    if (fbIndex >= _adapter->numHeads || fbIndex >= NVKMS_KAPI_MAX_HEADS) {
        return kIOReturnBadArgument;
    }
    memset(ext->entries, 0, sizeof(ext->entries));
    ext->count = 0U;

    const uint32_t maxW = (_adapter->nvkmsResInfo != nullptr && _adapter->nvkmsResInfo->caps.maxWidthInPixels > 0U)
                              ? _adapter->nvkmsResInfo->caps.maxWidthInPixels
                              : 7680U;
    const uint32_t maxH = (_adapter->nvkmsResInfo != nullptr && _adapter->nvkmsResInfo->caps.maxHeightInPixels > 0U)
                              ? _adapter->nvkmsResInfo->caps.maxHeightInPixels
                              : 4320U;
    const uint32_t maxCursor =
        (_adapter->nvkmsResInfo != nullptr && _adapter->nvkmsResInfo->caps.maxCursorSizeInPixels > 0U)
            ? _adapter->nvkmsResInfo->caps.maxCursorSizeInPixels
            : 256U;
    const uint32_t ilutEntries =
        (_adapter->nvkmsResInfo != nullptr &&
         _adapter->nvkmsResInfo->lutCaps.layer[NVKMS_KAPI_LAYER_PRIMARY_IDX].ilut.lutEntries > 0U)
            ? _adapter->nvkmsResInfo->lutCaps.layer[NVKMS_KAPI_LAYER_PRIMARY_IDX].ilut.lutEntries
            : 1025U;

    // IEEE-754 bit patterns avoid floating-point instructions in kernel mode.
    static constexpr uint32_t kF32Zero = 0x00000000U;
    static constexpr uint32_t kF32One = 0x3F800000U;
    static constexpr uint32_t kF32NegOne = 0xBF800000U;
    static constexpr uint32_t kF32PqMin = 0x33000000U;   // 2^-25
    static constexpr uint32_t kF32PqMax = 0x43000000U;   // 128.0
    static constexpr uint32_t kFmtMaskAll = 0x01070007U; // 8b + 10b + 16F

    switch (capType) {
    case kAGDCExtCapPlaneScaler: {
        ext->count = 1U;
        uint8_t *e = ext->entries[0];
        writeU64(e, 0x00, 0x80004ULL);
        writeU64(e, 0x1C, 3ULL);  // src sub-entries count
        writeU64(e, 0x1A4, 1ULL); // dst sub-entries count

        const uint32_t srcMasks[3] {0x00050005U, 0x00020002U, 0x01000000U};
        for (uint32_t i = 0; i < 3U; ++i) {
            uint8_t *s = e + 0x24 + (i * 0x20U);
            writeU32(s, 0x00, 16U);
            writeU32(s, 0x04, 16U);
            writeU32(s, 0x08, maxH);
            writeU32(s, 0x0C, maxW);
            writeU32(s, 0x10, srcMasks[i]);
            writeU32(s, 0x14, 0x4U); // scaling supported
        }
        uint8_t *d = e + 0x1AC;
        writeU32(d, 0x00, 16U);
        writeU32(d, 0x04, 16U);
        writeU32(d, 0x08, maxH);
        writeU32(d, 0x0C, maxW);
        writeU32(d, 0x10, kFmtMaskAll);
        writeU32(d, 0x14, 0x4U);
        break;
    }

    case kAGDCExtCapCSC: {
        ext->count = 1U;
        uint8_t *e = ext->entries[0];
        writeU32(e, 0x00, 0x80005U);
        writeU64(e, 0x04, 1ULL);
        writeU64(e, 0x0C, 0x800000000ULL);
        writeU32(e, 0x20, kFmtMaskAll);
        writeU32(e, 0x24, kF32NegOne);
        writeU32(e, 0x28, kF32One);
        break;
    }

    case kAGDCExtCapGamma: {
        ext->count = 2U;
        uint8_t *e0 = ext->entries[0];
        writeU32(e0, 0x00, 0x88005U);
        writeU64(e0, 0x04, 1ULL);
        writeU64(e0, 0x0C, 0x1000000000ULL);
        writeU32(e0, 0x20, kF32Zero);
        writeU32(e0, 0x24, kF32One);
        writeU64(e0, 0x28, 256ULL);

        uint8_t *e1 = ext->entries[1];
        writeU32(e1, 0x00, 0x88005U);
        writeU64(e1, 0x04, 1ULL);
        writeU32(e1, 0x10, 1U);
        writeU64(e1, 0x18, 0x40ULL);
        writeU32(e1, 0x20, kF32PqMin);
        writeU32(e1, 0x24, kF32PqMax);
        writeU64(e1, 0x28, 512ULL);
        break;
    }

    case kAGDCExtCapDegamma: {
        ext->count = 1U;
        uint8_t *e = ext->entries[0];
        writeU32(e, 0x00, 0x88005U);
        writeU64(e, 0x04, 1ULL);
        writeU64(e, 0x0C, 0x1000000000ULL);
        writeU32(e, 0x20, kF32Zero);
        writeU32(e, 0x24, kF32One);
        writeU64(e, 0x28, ilutEntries);
        break;
    }

    case kAGDCExtCapCursor: {
        ext->count = 1U;
        uint8_t *e = ext->entries[0];
        writeU32(e, 0x00, 0xE5U);
        writeU32(e, 0x14, maxCursor);
        writeU32(e, 0x18, maxCursor);
        break;
    }

    default:
        return kIOReturnUnsupported;
    }

    *outSize = sizeof(AGDCFBGetExtendedCapability_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handlePortStatus(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCPortStatus_t)) {
        return kIOReturnBadArgument;
    }
    auto *ps = static_cast<AGDCPortStatus_t *>(outBuf);
    ps->status = 0U;
    bool found = false;
    bool connected = false;
    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount; ++i) {
            if (_adapter->physicalPorts[i].portId == ps->addr.port) {
                found = true;
                connected = _adapter->physicalPorts[i].connected;
                break;
            }
        }
    }
    if (!found) {
        return kIOReturnNotFound;
    }
    ps->status = connected ? 1U : 0U;
    *outSize = sizeof(AGDCPortStatus_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleCallbackCapabilities(void *outBuf, unsigned long *outSize) {
    if (outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCCallbackCapabilityFlags_t)) {
        return kIOReturnBadArgument;
    }
    auto *cb = static_cast<AGDCCallbackCapabilityFlags_t *>(outBuf);
    cb->flags = 0x1FU;
    *outSize = sizeof(AGDCCallbackCapabilityFlags_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handlePortEnableStatus(void *inOutBuf, unsigned long *inOutSize, bool isSet) {
    if (_adapter == nullptr || inOutBuf == nullptr || inOutSize == nullptr || *inOutSize < sizeof(AGDCPortEnable_t)) {
        return kIOReturnBadArgument;
    }
    auto *pe = static_cast<AGDCPortEnable_t *>(inOutBuf);
    bool found = false;
    bool connected = false;
    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount; ++i) {
            if (_adapter->physicalPorts[i].portId == pe->addr.port) {
                found = true;
                connected = _adapter->physicalPorts[i].connected;
                break;
            }
        }
    }
    if (!found) {
        return kIOReturnNotFound;
    }
    if (!isSet) {
        pe->enabled = connected ? 1U : 0U;
        *inOutSize = sizeof(AGDCPortEnable_t);
    }
    return kIOReturnSuccess;
}

IOReturn NVDC::handlePortCapability(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCPortCapability_t)) {
        return kIOReturnBadArgument;
    }
    auto *pc = static_cast<AGDCPortCapability_t *>(outBuf);
    const AGDCStreamAddress_t addr = pc->addr;
    memset(pc, 0, sizeof(*pc));
    pc->addr = addr;
    bool found = false;
    bool hasDp = false;
    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount; ++i) {
            if (_adapter->physicalPorts[i].portId == addr.port) {
                found = true;
                hasDp = _adapter->physicalPorts[i].hasDp;
                break;
            }
        }
    }
    if (!found) {
        return kIOReturnNotFound;
    }
    if (hasDp) {
        pc->flags = 0x0003141BU;
        pc->flags2 = 0U;
    } else {
        pc->flags = 0x01000000U;
        pc->flags2 = 0x0000000DU;
    }
    *outSize = sizeof(AGDCPortCapability_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handlePortEnabledFeature(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCPortEnabledFeature_t)) {
        return kIOReturnBadArgument;
    }
    auto *pf = static_cast<AGDCPortEnabledFeature_t *>(outBuf);
    const AGDCStreamAddress_t addr = pf->addr;
    memset(pf, 0, sizeof(*pf));
    pf->addr = addr;

    bool found = false;
    bool connected = false;
    int32_t boundHead = -1;
    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount; ++i) {
            const NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[i];
            if (pe.portId == addr.port) {
                found = true;
                connected = pe.connected;
                boundHead = pe.boundHead;
                break;
            }
        }
    }
    if (!found) {
        return kIOReturnNotFound;
    }
    bool modeActive = false;
    if (connected && boundHead >= 0 && static_cast<uint32_t>(boundHead) < NVKMS_KAPI_MAX_HEADS) {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        const NVRMHeadDisplayState &head = _adapter->heads[boundHead];
        modeActive = head.modeActive && !head.dpmsOff;
    }
    pf->featureFlags = (connected && modeActive) ? 1U : 0U;
    *outSize = sizeof(AGDCPortEnabledFeature_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleDPStreamConfig(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCDPStreamConfig_t)) {
        return kIOReturnBadArgument;
    }
    auto *cfg = static_cast<AGDCDPStreamConfig_t *>(outBuf);
    bool found = false;
    bool connected = false;
    bool isDp = false;
    NvKmsKapiDisplay dpy = 0;
    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount; ++i) {
            const NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[i];
            if (pe.portId == cfg->addr.port) {
                found = true;
                connected = pe.connected;
                isDp = (pe.activeSignalFormat == NVKMS_CONNECTOR_SIGNAL_FORMAT_DP);
                dpy = pe.connectedDisplay;
                break;
            }
        }
    }
    if (!found) {
        return kIOReturnNotFound;
    }
    fillAgdcDpLinkConfig(_adapter, dpy, connected, connected, isDp, &cfg->link);
    *outSize = sizeof(AGDCDPStreamConfig_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleFBDPLinkConfig(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCFBDPLinkConfig_t)) {
        return kIOReturnBadArgument;
    }
    auto *cfg = static_cast<AGDCFBDPLinkConfig_t *>(outBuf);
    if (cfg->fbIndex >= _adapter->numHeads ||
        cfg->fbIndex >= NVKMS_KAPI_MAX_HEADS ||
        _adapter->heads[cfg->fbIndex].framebuffer == nullptr) {
        return kIOReturnBadArgument;
    }
    NVDADisplayFramebuffer *fb = _adapter->heads[cfg->fbIndex].framebuffer;
    IODisplayModeID modeId = -1;
    uint32_t portId = 0U;
    bool active = false;
    bool isDp = false;
    NvKmsKapiDisplay displayHandle = 0;
    const bool online = fb->copyAgdcLinkInfo(&modeId, &portId, &active, &isDp, nullptr, &displayHandle);
    fillAgdcDpLinkConfig(_adapter, displayHandle, online, active, isDp, &cfg->link);
    *outSize = sizeof(AGDCFBDPLinkConfig_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleSDPPacket(void *inOutBuf, unsigned long bufSize) {
    if (_adapter == nullptr || inOutBuf == nullptr || bufSize < sizeof(AGDCFBSDPPacket_t)) {
        return kIOReturnBadArgument;
    }
    const auto *sdp = static_cast<const AGDCFBSDPPacket_t *>(inOutBuf);
    if (sdp->fbIndex >= _adapter->numHeads ||
        sdp->fbIndex >= NVKMS_KAPI_MAX_HEADS ||
        _adapter->heads[sdp->fbIndex].framebuffer == nullptr) {
        return kIOReturnBadArgument;
    }
    return _adapter->heads[sdp->fbIndex].framebuffer->applyAgdcHdrSdp(sdp->type, sdp->payload, sizeof(sdp->payload));
}

IOReturn NVDC::handleVrrCapability(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCVrrCapability_t)) {
        return kIOReturnBadArgument;
    }
    auto *vrr = static_cast<AGDCVrrCapability_t *>(outBuf);
    const uint32_t fbIndex = vrr->fbIndex;
    memset(vrr, 0, sizeof(*vrr));
    vrr->fbIndex = fbIndex;
    for (uint32_t h = 0; h < _adapter->numHeads && h < NVKMS_KAPI_MAX_HEADS; ++h) {
        NVDADisplayFramebuffer *fb = _adapter->heads[h].framebuffer;
        if (fb != nullptr && fb->isDisplayConnected() && fb->isVrrSupported()) {
            vrr->vrrCapFlags = 1U;
            break;
        }
    }
    *outSize = sizeof(AGDCVrrCapability_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleStreamAssociate(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCStreamAssociate_t)) {
        return kIOReturnBadArgument;
    }
    auto *sa = static_cast<AGDCStreamAssociate_t *>(outBuf);
    if (sa->fbIndex >= _adapter->numHeads ||
        sa->fbIndex >= NVKMS_KAPI_MAX_HEADS ||
        _adapter->heads[sa->fbIndex].framebuffer == nullptr) {
        return kIOReturnBadArgument;
    }
    uint32_t portId = 0U;
    (void)_adapter->heads[sa->fbIndex].framebuffer->copyAgdcLinkInfo(nullptr, &portId, nullptr, nullptr, nullptr);
    sa->addr.port = portId;
    sa->addr.stream = 0U;
    *outSize = sizeof(AGDCStreamAssociate_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleStreamGetEDID(void *outBuf, unsigned long *outSize) {
    if (_adapter == nullptr || outBuf == nullptr || outSize == nullptr || *outSize < sizeof(AGDCStreamGetEDID_t)) {
        return kIOReturnBadArgument;
    }
    auto *req = static_cast<AGDCStreamGetEDID_t *>(outBuf);
    memset(req->edid, 0, sizeof(req->edid));
    req->status = 1U;

    bool portFound = false;
    NVDADisplayFramebuffer *fb = nullptr;
    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount; ++i) {
            const NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[i];
            if (pe.portId == req->addr.port) {
                portFound = true;
                if (pe.boundHead >= 0 && static_cast<uint32_t>(pe.boundHead) < NVKMS_KAPI_MAX_HEADS) {
                    fb = _adapter->heads[pe.boundHead].framebuffer;
                }
                break;
            }
        }
    }
    if (!portFound) {
        return kIOReturnBadArgument;
    }
    if (fb != nullptr && fb->copyEdidBlock(req->blockIndex, req->edid)) {
        req->status = 0U;
    }
    *outSize = sizeof(AGDCStreamGetEDID_t);
    return kIOReturnSuccess;
}

IOReturn NVDC::handleStreamState(void *inOutBuf, unsigned long *inOutSize, bool isSet) {
    if (_adapter == nullptr ||
        inOutBuf == nullptr ||
        inOutSize == nullptr ||
        *inOutSize < sizeof(AGDCStreamSetState_t)) {
        return kIOReturnBadArgument;
    }
    auto *ss = static_cast<AGDCStreamSetState_t *>(inOutBuf);
    bool found = false;
    bool connected = false;
    int32_t boundHead = -1;
    {
        NVScopedLock topoGuard(_adapter->displayTopologyLock);
        for (uint32_t i = 0; i < _adapter->physicalPortCount; ++i) {
            const NVRMPhysicalPortEntry &pe = _adapter->physicalPorts[i];
            if (pe.portId == ss->addr.port) {
                found = true;
                connected = pe.connected;
                boundHead = pe.boundHead;
                break;
            }
        }
    }
    if (!found) {
        return kIOReturnNotFound;
    }
    if (!isSet) {
        bool modeActive = false;
        if (connected && boundHead >= 0 && static_cast<uint32_t>(boundHead) < NVKMS_KAPI_MAX_HEADS) {
            NVScopedLock flipGuard(_adapter->displayFlipLock);
            const NVRMHeadDisplayState &head = _adapter->heads[boundHead];
            modeActive = head.modeActive && !head.dpmsOff;
        }
        ss->state = (connected && modeActive) ? 1U : 0U;
        *inOutSize = sizeof(AGDCStreamSetState_t);
    }
    return kIOReturnSuccess;
}

IOReturn NVDC::vendor_doDeviceAttribute(uint32_t attribute,
                                        unsigned long *inBuf,
                                        unsigned long inSize,
                                        unsigned long *outBuf,
                                        unsigned long *outSize,
                                        IOExternalMethodArguments *args) {
    (void)args;
    if (_adapter == nullptr) {
        return kIOReturnNotReady;
    }

    // Copy input buffer into output buffer for bidirectional commands.
    if (inBuf != nullptr &&
        outBuf != nullptr &&
        inBuf != outBuf &&
        outSize != nullptr &&
        inSize > 0UL &&
        inSize <= *outSize) {
        memcpy(outBuf, inBuf, inSize);
    }

    switch (attribute) {
    case kAGDCVendorInfo:
        return handleVendorInfo(outBuf, outSize);

    case kAGDCVendorControllerEnable:
        if (inBuf != nullptr && inSize >= sizeof(uint32_t)) {
            uint32_t val = 0U;
            memcpy(&val, inBuf, sizeof(val));
            _controllerEnabled = val;
        }
        if (outBuf != nullptr && outSize != nullptr && *outSize >= sizeof(uint32_t)) {
            memcpy(outBuf, &_controllerEnabled, sizeof(_controllerEnabled));
            *outSize = sizeof(uint32_t);
        }
        return kIOReturnSuccess;

    case kAGDCGPUCapability:
        return handleGPUCapability(outBuf, outSize);

    case kAGDCLinkConfig:
        return handleLinkConfig(outBuf, outSize);

    case kAGDCFBGetExtendedCapability:
        return handleExtendedCapability(outBuf, outSize);

    case kAGDCPortStatus:
        return handlePortStatus(outBuf, outSize);

    case kAGDCCallbackCapabilities:
        return handleCallbackCapabilities(outBuf, outSize);

    case kAGDCPortEnableStatus: {
        const bool isSet = (outBuf == nullptr || outSize == nullptr || *outSize == 0UL);
        unsigned long localSize = inSize;
        return handlePortEnableStatus(isSet ? inBuf : outBuf, isSet ? &localSize : outSize, isSet);
    }

    case kAGDCPortCapability:
        return handlePortCapability(outBuf, outSize);

    case kAGDCPortEnabledFeature:
        return handlePortEnabledFeature(outBuf, outSize);

    case kAGDCDPStreamConfig:
        return handleDPStreamConfig(outBuf, outSize);

    case kAGDCFBDPLinkConfig:
        return handleFBDPLinkConfig(outBuf, outSize);

    case kAGDCFBSDPPacket:
        return handleSDPPacket((outBuf != nullptr) ? outBuf : inBuf,
                               (outBuf != nullptr && outSize != nullptr) ? *outSize : inSize);

    case kAGDCVrrCapability:
        return handleVrrCapability(outBuf, outSize);

    case kAGDCStreamAssociate:
    case kAGDCStreamAssociation: {
        if (outBuf == nullptr || outSize == nullptr || *outSize == 0UL) {
            if (inBuf == nullptr || inSize < sizeof(AGDCStreamAssociate_t)) {
                return kIOReturnBadArgument;
            }
            const auto *sa = reinterpret_cast<const AGDCStreamAssociate_t *>(inBuf);
            if (sa->fbIndex >= _adapter->numHeads ||
                sa->fbIndex >= NVKMS_KAPI_MAX_HEADS ||
                _adapter->heads[sa->fbIndex].framebuffer == nullptr) {
                return kIOReturnBadArgument;
            }
            return kIOReturnSuccess;
        }
        return handleStreamAssociate(outBuf, outSize);
    }

    case kAGDCStreamGetEDID:
        return handleStreamGetEDID(outBuf, outSize);

    case kAGDCStreamState: {
        const bool isSet = (outBuf == nullptr || outSize == nullptr || *outSize == 0UL);
        unsigned long localSize = inSize;
        return handleStreamState(isSet ? inBuf : outBuf, isSet ? &localSize : outSize, isSet);
    }

    default:
        return kIOReturnUnsupported;
    }
}
