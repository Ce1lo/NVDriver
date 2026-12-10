//
// NVDisplayFramebuffer.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <string.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOPlatformExpert.h>
#include <pexpert/pexpert.h>

#include "NVRMOpen/NVDisplayFramebuffer.hpp"

OSDefineMetaClassAndStructors(NVDisplayFramebuffer, super);

static inline uint32_t alignPitch256(uint32_t width) { return ((width * 4U) + 255U) & ~255U; }

NVDisplayFramebuffer *NVDisplayFramebuffer::withAdapter(NVRMOpenAdapter *adapter, uint32_t headIndex) {
    if (adapter == nullptr || headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return nullptr;
    }
    auto *fb = OSTypeAlloc(NVDisplayFramebuffer);
    if (fb == nullptr) {
        return nullptr;
    }
    if (!fb->init()) {
        fb->release();
        return nullptr;
    }
    fb->_fbLock = IOLockAlloc();
    fb->_modes = static_cast<NVDisplayModeEntry *>(IOMallocZero(sizeof(NVDisplayModeEntry) * kMaxDisplayModes));
    if (fb->_fbLock == nullptr || fb->_modes == nullptr) {
        fb->release();
        return nullptr;
    }
    fb->_adapter = adapter;
    fb->_headIndex = headIndex;
    fb->_vramPhysBase = 0;
    fb->_vramApertureSz = 0;
    return fb;
}

void NVDisplayFramebuffer::free() {
    if (_offlineVramMem != nullptr && _adapter != nullptr) {
        NVRMOpenRegistry::rmMemoryRelease(_adapter, _offlineVramMem);
        _offlineVramMem = nullptr;
    }
    _offlineVramPhys = 0;
    _offlineVramSize = 0;
    if (_modes != nullptr) {
        IOFree(_modes, sizeof(NVDisplayModeEntry) * kMaxDisplayModes);
        _modes = nullptr;
    }
    if (_fbLock != nullptr) {
        IOLockFree(_fbLock);
        _fbLock = nullptr;
    }
    _adapter = nullptr;
    super::free();
}

bool NVDisplayFramebuffer::start(IOService *provider) {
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
    {
        NVScopedLock fbGuard(_fbLock);
        populateModesFromNvkmsOrConsole();
    }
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

void NVDisplayFramebuffer::stop(IOService *provider) {
    {
        NVScopedLock fbGuard(_fbLock);
        unregisterVblankLocked();
        _vblIntr.proc = nullptr;
        _vblIntr.target = nullptr;
        _vblIntr.enabled = false;
        _connectIntr.proc = nullptr;
        _connectIntr.target = nullptr;
        _connectIntr.enabled = false;
    }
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

void NVDisplayFramebuffer::nvkmsVblankCallback(NvU64 clientData, NvU64 timestamp) {
    (void)timestamp;
    auto *self = reinterpret_cast<NVDisplayFramebuffer *>(static_cast<uintptr_t>(clientData));
    if (!self) {
        return;
    }
    IOFBInterruptProc proc = self->_vblIntr.proc;
    OSObject *target = self->_vblIntr.target;
    void *ref = self->_vblIntr.ref;
    if (self->_vblIntr.enabled && proc) {
        proc(target, ref);
    }
}

void NVDisplayFramebuffer::unregisterVblankLocked() {
    if (_vblIntr.vblankHandle &&
        _adapter &&
        _adapter->nvkmsKapiReady &&
        _adapter->nvkmsKapiDevice &&
        _adapter->nvkmsKapiTable.unregisterVblankIntrCallback) {
        _adapter->nvkmsKapiTable.unregisterVblankIntrCallback(
            _adapter->nvkmsKapiDevice, _headIndex, _vblIntr.vblankHandle);
    }
    _vblIntr.vblankHandle = nullptr;
}

void NVDisplayFramebuffer::handleHotplugEvent() {
    if (!_fbLock) {
        return;
    }
    NVHeadTeardownHandles td {};
    IOFBInterruptProc proc = nullptr;
    OSObject *target = nullptr;
    void *ref = nullptr;
    bool enabled = false;
    {
        NVScopedLock fbGuard(_fbLock);
        populateModesFromNvkmsOrConsole();
        if (!_connected && !_isConsole) {
            disableNvkmsHeadLocked(&td);
        }
        proc = _connectIntr.proc;
        target = _connectIntr.target;
        ref = _connectIntr.ref;
        enabled = _connectIntr.enabled;
    }

    releaseHeadTeardownHandles(td);
    if (enabled && proc) {
        proc(target, ref);
    }
}

const NVDisplayModeEntry *NVDisplayFramebuffer::findModeLocked(IODisplayModeID displayMode) const {
    if (displayMode <= 0 || displayMode == kOfflineModeId) {
        return nullptr;
    }
    const uint32_t idx = static_cast<uint32_t>(displayMode) - 1U;
    if (idx >= _modeCount) {
        return nullptr;
    }
    return &_modes[idx];
}

void NVDisplayFramebuffer::populateModesFromNvkmsOrConsole() {
    _modeCount = 0;
    _connected = false;
    _isConsole = false;
    _displayHandle = 0;
    _edidLength = 0;
    _vrrSupported = false;
    _currentModeId = kOfflineModeId;

    if (_adapter != nullptr &&
        _headIndex < _adapter->numHwHeads &&
        _adapter->nvkmsKapiReady &&
        _adapter->nvkmsKapiDevice != nullptr) {
        const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
        struct NvKmsKapiDevice *dev = _adapter->nvkmsKapiDevice;

        if (kapi.getDisplays != nullptr && kapi.getDynamicDisplayInfo != nullptr) {
            NvU32 numDisplays = 0;
            if (kapi.getDisplays(dev, &numDisplays, nullptr) && numDisplays > 0) {
                if (numDisplays > 16U) {
                    numDisplays = 16U;
                }
                NvKmsKapiDisplay displays[16] {};
                auto *dyn = static_cast<struct NvKmsKapiDynamicDisplayParams *>(
                    IOMallocZero(sizeof(struct NvKmsKapiDynamicDisplayParams)));
                if (dyn != nullptr && kapi.getDisplays(dev, &numDisplays, displays)) {
                    uint32_t connectedIdx = 0;
                    for (NvU32 i = 0; i < numDisplays; ++i) {
                        memset(dyn, 0, sizeof(*dyn));
                        dyn->handle = displays[i];
                        if (!kapi.getDynamicDisplayInfo(dev, dyn) || !dyn->connected) {
                            continue;
                        }
                        if (connectedIdx == _headIndex) {
                            _connected = true;
                            _displayHandle = displays[i];
                            _vrrSupported = (dyn->vrrSupported != NV_FALSE);
                            if (dyn->edid.bufferSize > 0) {
                                _edidLength = (dyn->edid.bufferSize <= NVKMS_KAPI_EDID_BUFFER_SIZE)
                                                  ? dyn->edid.bufferSize
                                                  : NVKMS_KAPI_EDID_BUFFER_SIZE;
                                memcpy(_edidData, dyn->edid.buffer, _edidLength);
                            }
                            NVRM_LOG("head[%u]: display=0x%x edid=%uB vrr=%u max=%ux%u",
                                     _headIndex,
                                     _displayHandle,
                                     _edidLength,
                                     _vrrSupported ? 1U : 0U,
                                     dyn->maxWidthInPixels,
                                     dyn->maxHeightInPixels);
                            break;
                        }
                        connectedIdx++;
                    }
                }
                if (dyn != nullptr) {
                    IOFree(dyn, sizeof(struct NvKmsKapiDynamicDisplayParams));
                }
            }
        }

        if (_connected && _displayHandle != 0 && kapi.getDisplayMode != nullptr) {
            for (NvU32 idx = 0; _modeCount < kMaxDisplayModes; ++idx) {
                struct NvKmsKapiDisplayMode kapiMode {};
                NvBool valid = NV_FALSE;
                NvBool preferred = NV_FALSE;
                const int more = kapi.getDisplayMode(dev, _displayHandle, idx, &kapiMode, &valid, &preferred);
                if (more < 0) {
                    break;
                }
                if (valid && kapiMode.timings.hVisible > 0 && kapiMode.timings.vVisible > 0) {
                    NVDisplayModeEntry &m = _modes[_modeCount];
                    memset(&m, 0, sizeof(m));
                    m.modeId = static_cast<IODisplayModeID>(_modeCount + 1U);
                    m.width = kapiMode.timings.hVisible;
                    m.height = kapiMode.timings.vVisible;
                    // NVKMS refreshRate is in milli-Hz; convert to 16.16 fixed-point Hz.
                    const uint64_t hz16_16 = (static_cast<uint64_t>(kapiMode.timings.refreshRate) << 16) / 1000ULL;
                    m.refreshHz16_16 = (hz16_16 != 0) ? static_cast<uint32_t>(hz16_16) : (60U << 16);
                    m.pixelClockHz = kapiMode.timings.pixelClockHz;
                    m.strideBytes = alignPitch256(m.width);
                    m.hasKapiMode = true;
                    m.preferred = (preferred != NV_FALSE);
                    m.kapiMode = kapiMode;
                    _modeCount++;
                }
                if (more == 0) {
                    break;
                }
            }
        }
    }

    // Only adopt boot console geometry on head 0 when this GPU genuinely owns the boot console.
    if (_modeCount == 0 && _headIndex == 0 && _adapter != nullptr) {
        PE_Video consoleInfo {};
        if (NVRMOpenRegistry::adapterOwnsBootConsole(_adapter, &consoleInfo)) {
            _isConsole = true;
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
            m.strideBytes =
                (consoleInfo.v_rowBytes != 0) ? static_cast<uint32_t>(consoleInfo.v_rowBytes) : alignPitch256(m.width);
            m.preferred = true;
        }
    }

    if (_modeCount > 0) {
        if (!_isConsole && _adapter != nullptr) {
            _vramPhysBase = static_cast<IOPhysicalAddress>(_adapter->info.bar1PhysAddr);
            _vramApertureSz = _adapter->info.bar1Length;
        }
        _currentModeId = _modes[0].modeId;
        for (uint32_t i = 0; i < _modeCount; ++i) {
            if (_modes[i].preferred) {
                _currentModeId = _modes[i].modeId;
                break;
            }
        }
    } else {
        // No display attached to this head: stay offline so IOGraphics does not bring up a phantom desktop.
        _currentModeId = kOfflineModeId;
        _vramPhysBase = 0;
        _vramApertureSz = 0;
    }

    if (_adapter) {
        uint8_t connectedMask = 0;
        {
            NVScopedLock adapterGuard(_adapter->adapterLock);
            uint8_t nextMask = _adapter->info.displayConnectedMask;
            if (_connected || _isConsole) {
                nextMask |= static_cast<uint8_t>(1U << _headIndex);
            } else {
                nextMask &= static_cast<uint8_t>(~(1U << _headIndex));
            }
            __atomic_store_n(&_adapter->info.displayConnectedMask, nextMask, __ATOMIC_RELEASE);
            connectedMask = nextMask;
        }
        if (_adapter->pciDevice) {
            _adapter->pciDevice->setProperty("NVDisplayConnectedMask", static_cast<uint64_t>(connectedMask), 32);
        }
        NVRMOpenRegistry::notifyAdapterEvents(_adapter, NVRM_EVENT_MASK_DISPLAY_HOTPLUG);
    }
}

void NVDisplayFramebuffer::disableNvkmsHeadLocked(NVHeadTeardownHandles *outTd) {
    if (_adapter == nullptr ||
        _headIndex >= _adapter->numHwHeads ||
        !_adapter->nvkmsKapiReady ||
        _adapter->nvkmsKapiDevice == nullptr) {
        return;
    }
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    struct NvKmsKapiDevice *dev = _adapter->nvkmsKapiDevice;

    if (head.modeActive && kapi.applyModeSetConfig != nullptr) {
        auto *cfg = static_cast<struct NvKmsKapiRequestedModeSetConfig *>(
            IOMallocZero(sizeof(struct NvKmsKapiRequestedModeSetConfig)));
        auto *reply =
            static_cast<struct NvKmsKapiModeSetReplyConfig *>(IOMallocZero(sizeof(struct NvKmsKapiModeSetReplyConfig)));
        if (cfg != nullptr && reply != nullptr) {
            cfg->headsMask = (1U << _headIndex);
            struct NvKmsKapiHeadRequestedConfig &hc = cfg->headRequestedConfig[_headIndex];
            hc.modeSetConfig.bActive = NV_FALSE;
            hc.modeSetConfig.numDisplays = 0;
            hc.flags.activeChanged = NV_TRUE;
            hc.flags.displaysChanged = NV_TRUE;
            kapi.applyModeSetConfig(dev, cfg, reply, NV_TRUE);
        }
        if (cfg != nullptr)
            IOFree(cfg, sizeof(struct NvKmsKapiRequestedModeSetConfig));
        if (reply != nullptr)
            IOFree(reply, sizeof(struct NvKmsKapiModeSetReplyConfig));
    }

    {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        if (outTd) {
            outTd->dev = dev;
            outTd->retireSurf = head.retireSurf;
            outTd->retireMem = head.retireMem;
            outTd->flipSurf = head.flipSurf;
            outTd->flipMem = head.flipMem;
            outTd->scanoutSurf = head.scanoutSurf;
            outTd->scanoutMapCpu = head.scanoutMapCpu;
            outTd->scanoutMem = head.scanoutMem;
        }
        head.retireSurf = nullptr;
        head.retireMem = nullptr;
        head.flipSurf = nullptr;
        head.flipMem = nullptr;
        head.scanoutSurf = nullptr;
        head.scanoutMapCpu = nullptr;
        head.scanoutMem = nullptr;
        head.activeDisplay = 0;
        head.modeActive = false;
    }
    _vramPhysBase = 0;
    _vramApertureSz = 0;
}

void NVDisplayFramebuffer::releaseHeadTeardownHandles(const NVHeadTeardownHandles &td) {
    if (_adapter == nullptr || td.dev == nullptr) {
        return;
    }
    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    if (td.retireSurf != nullptr && kapi.destroySurface != nullptr) {
        kapi.destroySurface(td.dev, td.retireSurf);
    }
    if (td.retireMem != nullptr && kapi.freeMemory != nullptr) {
        kapi.freeMemory(td.dev, td.retireMem);
    }
    if (td.flipSurf != nullptr && kapi.destroySurface != nullptr) {
        kapi.destroySurface(td.dev, td.flipSurf);
    }
    if (td.flipMem != nullptr && kapi.freeMemory != nullptr) {
        kapi.freeMemory(td.dev, td.flipMem);
    }
    if (td.scanoutSurf != nullptr && kapi.destroySurface != nullptr) {
        kapi.destroySurface(td.dev, td.scanoutSurf);
    }
    if (td.scanoutMapCpu != nullptr && td.scanoutMem != nullptr && kapi.unmapMemory != nullptr) {
        kapi.unmapMemory(td.dev, td.scanoutMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, td.scanoutMapCpu);
    }
    if (td.scanoutMem != nullptr && kapi.freeMemory != nullptr) {
        kapi.freeMemory(td.dev, td.scanoutMem);
    }
}

IOReturn NVDisplayFramebuffer::applyNvkmsMode(const NVDisplayModeEntry &entry) {
    if (_adapter == nullptr ||
        _headIndex >= _adapter->numHwHeads ||
        !_adapter->nvkmsKapiReady ||
        _adapter->nvkmsKapiDevice == nullptr ||
        !entry.hasKapiMode ||
        _displayHandle == 0) {
        return kIOReturnSuccess;
    }

    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    struct NvKmsKapiDevice *dev = _adapter->nvkmsKapiDevice;
    if (kapi.allocateMemory == nullptr || kapi.createSurface == nullptr || kapi.applyModeSetConfig == nullptr) {
        return kIOReturnSuccess;
    }

    const uint64_t surfSize = static_cast<uint64_t>(entry.strideBytes) * static_cast<uint64_t>(entry.height);
    struct NvKmsKapiAllocateMemoryParams memParams {};
    memParams.layout = NvKmsSurfaceMemoryLayoutPitch;
    memParams.type = NVKMS_KAPI_ALLOCATION_TYPE_SCANOUT;
    memParams.size = (surfSize + 4095ULL) & ~4095ULL;
    memParams.noDisplayCaching = NV_FALSE;
    memParams.useVideoMemory = NV_TRUE;

    struct NvKmsKapiMemory *newMem = kapi.allocateMemory(dev, &memParams);
    if (newMem == nullptr) {
        return kIOReturnNoMemory;
    }

    struct NvKmsKapiCreateSurfaceParams surfParams {};
    surfParams.planes[0].memory = newMem;
    surfParams.planes[0].offset = 0;
    surfParams.planes[0].pitch = entry.strideBytes;
    surfParams.width = entry.width;
    surfParams.height = entry.height;
    surfParams.format = NvKmsSurfaceMemoryFormatA8R8G8B8;
    surfParams.explicit_layout = NV_TRUE;
    surfParams.layout = NvKmsSurfaceMemoryLayoutPitch;

    struct NvKmsKapiSurface *newSurf = kapi.createSurface(dev, &surfParams);
    if (newSurf == nullptr) {
        if (kapi.freeMemory != nullptr) {
            kapi.freeMemory(dev, newMem);
        }
        return kIOReturnNoResources;
    }

    auto *cfg = static_cast<struct NvKmsKapiRequestedModeSetConfig *>(
        IOMallocZero(sizeof(struct NvKmsKapiRequestedModeSetConfig)));
    auto *reply =
        static_cast<struct NvKmsKapiModeSetReplyConfig *>(IOMallocZero(sizeof(struct NvKmsKapiModeSetReplyConfig)));
    if (cfg == nullptr || reply == nullptr) {
        if (cfg != nullptr)
            IOFree(cfg, sizeof(struct NvKmsKapiRequestedModeSetConfig));
        if (reply != nullptr)
            IOFree(reply, sizeof(struct NvKmsKapiModeSetReplyConfig));
        if (kapi.destroySurface != nullptr)
            kapi.destroySurface(dev, newSurf);
        if (kapi.freeMemory != nullptr)
            kapi.freeMemory(dev, newMem);
        return kIOReturnNoMemory;
    }

    cfg->headsMask = (1U << _headIndex);
    struct NvKmsKapiHeadRequestedConfig &hc = cfg->headRequestedConfig[_headIndex];
    hc.modeSetConfig.bActive = NV_TRUE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = _displayHandle;
    hc.modeSetConfig.mode = entry.kapiMode;
    hc.flags.activeChanged = NV_TRUE;
    hc.flags.displaysChanged = NV_TRUE;
    hc.flags.modeChanged = NV_TRUE;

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
    primary.config.dstWidth = static_cast<NvU16>(entry.width);
    primary.config.dstHeight = static_cast<NvU16>(entry.height);
    primary.flags.surfaceChanged = NV_TRUE;
    primary.flags.srcXYChanged = NV_TRUE;
    primary.flags.srcWHChanged = NV_TRUE;
    primary.flags.dstXYChanged = NV_TRUE;
    primary.flags.dstWHChanged = NV_TRUE;

    const NvBool ok = kapi.applyModeSetConfig(dev, cfg, reply, NV_TRUE);
    IOFree(cfg, sizeof(struct NvKmsKapiRequestedModeSetConfig));
    IOFree(reply, sizeof(struct NvKmsKapiModeSetReplyConfig));

    if (!ok) {
        if (kapi.destroySurface != nullptr)
            kapi.destroySurface(dev, newSurf);
        if (kapi.freeMemory != nullptr)
            kapi.freeMemory(dev, newMem);
        return kIOReturnIOError;
    }

    // Map the new scanout VRAM into BAR1 so getApertureRange() returns its true BAR1 physical offset.
    void *newMapCpu = nullptr;
    uint64_t newBar1Phys = 0;
    uint64_t newBar1Len = 0;
    if (kapi.mapMemory != nullptr &&
        kapi.mapMemory(dev, newMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, &newMapCpu) &&
        newMapCpu != nullptr) {
        if (!NVRMOpenRegistry::lookupKernelMappingPhys(newMapCpu, &newBar1Phys, &newBar1Len) ||
            newBar1Phys < _adapter->info.bar1PhysAddr ||
            newBar1Phys + memParams.size > _adapter->info.bar1PhysAddr + _adapter->info.bar1Length) {
            if (kapi.unmapMemory != nullptr) {
                kapi.unmapMemory(dev, newMem, NVKMS_KAPI_MAPPING_TYPE_KERNEL, newMapCpu);
            }
            newMapCpu = nullptr;
            newBar1Phys = 0;
            newBar1Len = 0;
        }
    }

    // Release prior scanout resources only after the new mode is committed.
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    struct NvKmsKapiSurface *oldSurf = nullptr;
    struct NvKmsKapiMemory *oldMem = nullptr;
    void *oldMapCpu = nullptr;
    {
        NVScopedLock flipGuard(_adapter->displayFlipLock);
        oldSurf = head.scanoutSurf;
        oldMem = head.scanoutMem;
        oldMapCpu = head.scanoutMapCpu;
        head.activeDisplay = _displayHandle;
        head.activeMode = entry.kapiMode;
        head.scanoutSurf = newSurf;
        head.scanoutMem = newMem;
        head.scanoutMapCpu = newMapCpu;
        head.modeActive = true;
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

    if (!_consoleDisabled && kapi.framebufferConsoleDisabled != nullptr) {
        kapi.framebufferConsoleDisabled(dev);
        _consoleDisabled = true;
    }
    if (newBar1Phys != 0 && newBar1Len != 0) {
        _vramPhysBase = static_cast<IOPhysicalAddress>(newBar1Phys);
        _vramApertureSz = (memParams.size <= newBar1Len) ? memParams.size : newBar1Len;
    } else if (_adapter->info.bar1PhysAddr != 0 && _adapter->info.bar1Length != 0) {
        _vramPhysBase = static_cast<IOPhysicalAddress>(_adapter->info.bar1PhysAddr);
        _vramApertureSz = (memParams.size <= _adapter->info.bar1Length) ? memParams.size : _adapter->info.bar1Length;
    }
    return kIOReturnSuccess;
}

IOReturn NVDisplayFramebuffer::enableController() {
    NVScopedLock fbGuard(_fbLock);
    const NVDisplayModeEntry *cur = findModeLocked(_currentModeId);
    if (_connected && cur) {
        return applyNvkmsMode(*cur);
    }
    return kIOReturnSuccess;
}

bool NVDisplayFramebuffer::isConsoleDevice() {
    NVScopedLock fbGuard(_fbLock);
    return _isConsole;
}

IODeviceMemory *NVDisplayFramebuffer::getApertureRange(IOPixelAperture aperture) {
    if (aperture != kIOFBSystemAperture) {
        return nullptr;
    }
    bool online = false;
    IOPhysicalAddress base = 0;
    uint64_t size = 0;
    {
        NVScopedLock fbGuard(_fbLock);
        online = (_currentModeId != kOfflineModeId) && (_connected || _isConsole);
        base = _vramPhysBase;
        size = _vramApertureSz;
    }
    if (!online || base == 0 || size == 0) {
        return nullptr;
    }
    return IODeviceMemory::withRange(base, static_cast<IOByteCount>(size));
}

IODeviceMemory *NVDisplayFramebuffer::getVRAMRange() {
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

const char *NVDisplayFramebuffer::getPixelFormats() { return IO32BitDirectPixels; }

IOItemCount NVDisplayFramebuffer::getDisplayModeCount() {
    NVScopedLock fbGuard(_fbLock);
    return (_modeCount > 0) ? static_cast<IOItemCount>(_modeCount) : 1;
}

IOReturn NVDisplayFramebuffer::getDisplayModes(IODisplayModeID *allDisplayModes) {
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

IOReturn NVDisplayFramebuffer::getInformationForDisplayMode(IODisplayModeID displayMode,
                                                            IODisplayModeInformation *info) {
    if (!info || displayMode <= 0) {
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
    info->maxDepthIndex = 0;
    info->flags = kDisplayModeValidFlag | kDisplayModeSafeFlag | (m->preferred ? kDisplayModeDefaultFlag : 0U);
    return kIOReturnSuccess;
}

UInt64 NVDisplayFramebuffer::getPixelFormatsForDisplayMode(IODisplayModeID displayMode, IOIndex depth) {
    (void)displayMode;
    (void)depth;
    return 0;
}

IOReturn NVDisplayFramebuffer::getPixelInformation(IODisplayModeID displayMode,
                                                   IOIndex depth,
                                                   IOPixelAperture aperture,
                                                   IOPixelInformation *pixelInfo) {
    if (!pixelInfo || depth != 0 || displayMode <= 0) {
        return kIOReturnBadArgument;
    }
    if (aperture != kIOFBSystemAperture) {
        return kIOReturnUnsupportedMode;
    }
    NVScopedLock fbGuard(_fbLock);
    memset(pixelInfo, 0, sizeof(*pixelInfo));
    pixelInfo->bitsPerPixel = 32;
    pixelInfo->pixelType = kIORGBDirectPixels;
    pixelInfo->componentCount = 3;
    pixelInfo->bitsPerComponent = 8;
    pixelInfo->componentMasks[0] = 0x00FF0000;
    pixelInfo->componentMasks[1] = 0x0000FF00;
    pixelInfo->componentMasks[2] = 0x000000FF;
    strncpy(pixelInfo->pixelFormat, IO32BitDirectPixels, sizeof(pixelInfo->pixelFormat) - 1);
    if (displayMode == kOfflineModeId) {
        return kIOReturnSuccess;
    }
    const NVDisplayModeEntry *m = findModeLocked(displayMode);
    if (!m) {
        return kIOReturnBadArgument;
    }
    pixelInfo->bytesPerRow = m->strideBytes;
    pixelInfo->activeWidth = m->width;
    pixelInfo->activeHeight = m->height;
    return kIOReturnSuccess;
}

IOReturn NVDisplayFramebuffer::getCurrentDisplayMode(IODisplayModeID *displayMode, IOIndex *depth) {
    NVScopedLock fbGuard(_fbLock);
    if (displayMode) {
        *displayMode = _currentModeId;
    }
    if (depth) {
        *depth = 0;
    }
    return kIOReturnSuccess;
}

IOReturn NVDisplayFramebuffer::setDisplayMode(IODisplayModeID displayMode, IOIndex depth) {
    if (depth != 0 || displayMode <= 0) {
        return kIOReturnBadArgument;
    }
    if (displayMode == kOfflineModeId) {
        NVHeadTeardownHandles td {};
        {
            NVScopedLock fbGuard(_fbLock);
            disableNvkmsHeadLocked(&td);
            _currentModeId = kOfflineModeId;
        }
        releaseHeadTeardownHandles(td);
        return kIOReturnSuccess;
    }
    NVScopedLock fbGuard(_fbLock);
    const NVDisplayModeEntry *m = findModeLocked(displayMode);
    if (!m) {
        return kIOReturnBadArgument;
    }
    const IOReturn rc = applyNvkmsMode(*m);
    if (rc == kIOReturnSuccess) {
        _currentModeId = displayMode;
    }
    return rc;
}

IOReturn NVDisplayFramebuffer::getTimingInfoForDisplayMode(IODisplayModeID displayMode, IOTimingInformation *info) {
    if (!info || displayMode <= 0) {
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
        d.horizontalActive = t.hVisible;
        d.horizontalBlanking = (t.hTotal > t.hVisible) ? (t.hTotal - t.hVisible) : 0U;
        d.horizontalSyncOffset = (t.hSyncStart > t.hVisible) ? (t.hSyncStart - t.hVisible) : 0U;
        d.horizontalSyncPulseWidth = (t.hSyncEnd > t.hSyncStart) ? (t.hSyncEnd - t.hSyncStart) : 0U;
        d.verticalActive = t.vVisible;
        d.verticalBlanking = (t.vTotal > t.vVisible) ? (t.vTotal - t.vVisible) : 0U;
        d.verticalSyncOffset = (t.vSyncStart > t.vVisible) ? (t.vSyncStart - t.vVisible) : 0U;
        d.verticalSyncPulseWidth = (t.vSyncEnd > t.vSyncStart) ? (t.vSyncEnd - t.vSyncStart) : 0U;
        d.pixelEncoding = kIOPixelEncodingRGB444;
        d.bitsPerColorComponent = 8;
    }
    return kIOReturnSuccess;
}

IOReturn NVDisplayFramebuffer::getAttribute(IOSelect attribute, uintptr_t *value) {
    if (!value) {
        return kIOReturnBadArgument;
    }
    switch (attribute) {
    case kIOHardwareCursorAttribute:
        *value = 0;
        return kIOReturnSuccess;
    case kIOMirrorAttribute:
        *value = 0;
        return kIOReturnSuccess;
    default:
        return super::getAttribute(attribute, value);
    }
}

IOReturn NVDisplayFramebuffer::getAttributeForConnection(IOIndex connectIndex, IOSelect attribute, uintptr_t *value) {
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
            *value = (_connected || _isConsole) ? 1U : 0U;
        }
        return kIOReturnSuccess;
    default:
        return super::getAttributeForConnection(connectIndex, attribute, value);
    }
}

IOReturn NVDisplayFramebuffer::connectFlags(IOIndex connectIndex, IODisplayModeID displayMode, IOOptionBits *flags) {
    if (connectIndex != 0 || !flags || displayMode <= 0) {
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

bool NVDisplayFramebuffer::hasDDCConnect(IOIndex connectIndex) {
    if (connectIndex != 0) {
        return false;
    }
    NVScopedLock fbGuard(_fbLock);
    return _connected && _edidLength >= 128U;
}

IOReturn NVDisplayFramebuffer::getDDCBlock(IOIndex connectIndex,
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

IOReturn NVDisplayFramebuffer::registerForInterruptType(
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
        _vblIntr.type = interruptType;
        _vblIntr.proc = proc;
        _vblIntr.target = target;
        _vblIntr.ref = ref;
        _vblIntr.enabled = true;
        if (_adapter->nvkmsKapiReady &&
            _adapter->nvkmsKapiDevice &&
            _adapter->nvkmsKapiTable.registerVblankIntrCallback) {
            _vblIntr.vblankHandle = _adapter->nvkmsKapiTable.registerVblankIntrCallback(
                _adapter->nvkmsKapiDevice,
                _headIndex,
                &NVDisplayFramebuffer::nvkmsVblankCallback,
                static_cast<NvU64>(reinterpret_cast<uintptr_t>(this)));
        }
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

IOReturn NVDisplayFramebuffer::unregisterInterrupt(void *interruptRef) {
    if (!interruptRef) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    if (interruptRef == &_vblIntr) {
        unregisterVblankLocked();
        _vblIntr.proc = nullptr;
        _vblIntr.target = nullptr;
        _vblIntr.ref = nullptr;
        _vblIntr.enabled = false;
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

IOReturn NVDisplayFramebuffer::setInterruptState(void *interruptRef, UInt32 state) {
    if (!interruptRef) {
        return kIOReturnBadArgument;
    }
    NVScopedLock fbGuard(_fbLock);
    if (interruptRef == &_vblIntr) {
        _vblIntr.enabled = (state != kDisabledInterruptState);
        return kIOReturnSuccess;
    }
    if (interruptRef == &_connectIntr) {
        _connectIntr.enabled = (state != kDisabledInterruptState);
        return kIOReturnSuccess;
    }
    return kIOReturnBadArgument;
}
