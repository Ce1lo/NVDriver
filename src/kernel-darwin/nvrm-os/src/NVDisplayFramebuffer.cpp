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

OSDefineMetaClassAndStructors(NVDisplayFramebuffer, super)

static inline uint32_t alignPitch256(uint32_t width) {
    return ((width * 4U) + 255U) & ~255U;
}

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
    fb->_modes  = static_cast<NVDisplayModeEntry *>(
        IOMallocZero(sizeof(NVDisplayModeEntry) * kMaxDisplayModes));
    if (fb->_fbLock == nullptr || fb->_modes == nullptr) {
        fb->release();
        return nullptr;
    }
    fb->_adapter        = adapter;
    fb->_headIndex      = headIndex;
    fb->_vramPhysBase   = 0;
    fb->_vramApertureSz = 0;
    return fb;
}

void NVDisplayFramebuffer::free() {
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
    if (!super::start(provider)) {
        return false;
    }
    IOLockLock(_fbLock);
    populateModesFromNvkmsOrConsole();
    IOLockUnlock(_fbLock);
    return true;
}

void NVDisplayFramebuffer::stop(IOService *provider) {
    if (_fbLock != nullptr) {
        IOLockLock(_fbLock);
        unregisterVblankLocked();
        _vblIntr.proc        = nullptr;
        _vblIntr.target      = nullptr;
        _vblIntr.enabled     = false;
        _connectIntr.proc    = nullptr;
        _connectIntr.target  = nullptr;
        _connectIntr.enabled = false;
        IOLockUnlock(_fbLock);
    }
    super::stop(provider);
}

void NVDisplayFramebuffer::nvkmsVblankCallback(NvU64 clientData, NvU64 timestamp) {
    (void)timestamp;
    auto *self = reinterpret_cast<NVDisplayFramebuffer *>(static_cast<uintptr_t>(clientData));
    if (self == nullptr) {
        return;
    }
    IOFBInterruptProc proc   = self->_vblIntr.proc;
    OSObject         *target = self->_vblIntr.target;
    void             *ref    = self->_vblIntr.ref;
    if (self->_vblIntr.enabled && proc != nullptr) {
        proc(target, ref);
    }
}

void NVDisplayFramebuffer::unregisterVblankLocked() {
    if (_vblIntr.vblankHandle != nullptr &&
        _adapter != nullptr && _adapter->nvkmsKapiReady && _adapter->nvkmsKapiDevice != nullptr &&
        _adapter->nvkmsKapiTable.unregisterVblankIntrCallback != nullptr) {
        _adapter->nvkmsKapiTable.unregisterVblankIntrCallback(
            _adapter->nvkmsKapiDevice, _headIndex, _vblIntr.vblankHandle);
    }
    _vblIntr.vblankHandle = nullptr;
}

void NVDisplayFramebuffer::handleHotplugEvent() {
    if (_fbLock == nullptr) {
        return;
    }
    IOLockLock(_fbLock);
    populateModesFromNvkmsOrConsole();
    if (!_connected && !_isConsole) {
        disableNvkmsHeadLocked();
    }
    IOFBInterruptProc proc    = _connectIntr.proc;
    OSObject         *target  = _connectIntr.target;
    void             *ref     = _connectIntr.ref;
    const bool        enabled = _connectIntr.enabled;
    IOLockUnlock(_fbLock);

    if (enabled && proc != nullptr) {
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
    _modeCount     = 0;
    _connected     = false;
    _isConsole     = false;
    _displayHandle = 0;
    _edidLength    = 0;
    _vrrSupported  = false;
    _currentModeId = kOfflineModeId;

    if (_adapter != nullptr && _adapter->nvkmsKapiReady && _adapter->nvkmsKapiDevice != nullptr) {
        const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
        struct NvKmsKapiDevice *dev = _adapter->nvkmsKapiDevice;

        if (kapi.getDisplays != nullptr && kapi.getDynamicDisplayInfo != nullptr) {
            NvU32 numDisplays = 0;
            if (kapi.getDisplays(dev, &numDisplays, nullptr) && numDisplays > 0) {
                if (numDisplays > 16U) {
                    numDisplays = 16U;
                }
                NvKmsKapiDisplay displays[16] = {};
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
                            _connected     = true;
                            _displayHandle = displays[i];
                            _vrrSupported  = (dyn->vrrSupported != NV_FALSE);
                            if (dyn->edid.bufferSize > 0) {
                                _edidLength = (dyn->edid.bufferSize <= NVKMS_KAPI_EDID_BUFFER_SIZE)
                                    ? dyn->edid.bufferSize
                                    : NVKMS_KAPI_EDID_BUFFER_SIZE;
                                memcpy(_edidData, dyn->edid.buffer, _edidLength);
                            }
                            NVRM_LOG("head[%u]: display=0x%x edid=%uB vrr=%u max=%ux%u",
                                _headIndex, _displayHandle, _edidLength,
                                _vrrSupported ? 1U : 0U,
                                dyn->maxWidthInPixels, dyn->maxHeightInPixels);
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
                struct NvKmsKapiDisplayMode kapiMode = {};
                NvBool valid     = NV_FALSE;
                NvBool preferred = NV_FALSE;
                const int more = kapi.getDisplayMode(dev, _displayHandle, idx, &kapiMode, &valid, &preferred);
                if (more < 0) {
                    break;
                }
                if (valid && kapiMode.timings.hVisible > 0 && kapiMode.timings.vVisible > 0) {
                    NVDisplayModeEntry &m = _modes[_modeCount];
                    memset(&m, 0, sizeof(m));
                    m.modeId       = static_cast<IODisplayModeID>(_modeCount + 1U);
                    m.width        = kapiMode.timings.hVisible;
                    m.height       = kapiMode.timings.vVisible;
                    // NVKMS refreshRate is in milli-Hz; convert to 16.16 fixed-point Hz.
                    const uint64_t hz16_16 = (static_cast<uint64_t>(kapiMode.timings.refreshRate) << 16) / 1000ULL;
                    m.refreshHz16_16 = (hz16_16 != 0) ? static_cast<uint32_t>(hz16_16) : (60U << 16);
                    m.pixelClockHz   = kapiMode.timings.pixelClockHz;
                    m.strideBytes    = alignPitch256(m.width);
                    m.hasKapiMode    = true;
                    m.preferred      = (preferred != NV_FALSE);
                    m.kapiMode       = kapiMode;
                    _modeCount++;
                }
                if (more == 0) {
                    break;
                }
            }
        }
    }

    // Only adopt boot console geometry on head 0 when the console aperture lies in our BAR1.
    if (_modeCount == 0 && _headIndex == 0 && _adapter != nullptr &&
        _adapter->info.bar1PhysAddr != 0 && _adapter->info.bar1Length != 0) {
        PE_Video consoleInfo = {};
        IOPlatformExpert *platform = getPlatform();
        if (platform != nullptr && platform->getConsoleInfo(&consoleInfo) == kIOReturnSuccess &&
            consoleInfo.v_width > 0 && consoleInfo.v_height > 0 && consoleInfo.v_baseAddr != 0) {
            const uint64_t cBase = static_cast<uint64_t>(consoleInfo.v_baseAddr);
            const uint64_t bar1  = _adapter->info.bar1PhysAddr;
            if (cBase >= bar1 && cBase < (bar1 + _adapter->info.bar1Length)) {
                _isConsole      = true;
                _vramPhysBase   = static_cast<IOPhysicalAddress>(consoleInfo.v_baseAddr);
                _vramApertureSz = static_cast<uint64_t>(consoleInfo.v_height) *
                                  static_cast<uint64_t>(consoleInfo.v_rowBytes);

                NVDisplayModeEntry &m = _modes[_modeCount++];
                memset(&m, 0, sizeof(m));
                m.modeId         = 1;
                m.width          = static_cast<uint32_t>(consoleInfo.v_width);
                m.height         = static_cast<uint32_t>(consoleInfo.v_height);
                m.refreshHz16_16 = (60U << 16);
                m.pixelClockHz   = m.width * m.height * 60U;
                m.strideBytes    = (consoleInfo.v_rowBytes != 0)
                    ? static_cast<uint32_t>(consoleInfo.v_rowBytes)
                    : alignPitch256(m.width);
                m.preferred      = true;
            }
        }
    }

    if (_modeCount > 0) {
        if (!_isConsole && _adapter != nullptr) {
            _vramPhysBase   = static_cast<IOPhysicalAddress>(_adapter->info.bar1PhysAddr);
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
        _currentModeId  = kOfflineModeId;
        _vramPhysBase   = 0;
        _vramApertureSz = 0;
    }

    if (_adapter != nullptr) {
        uint8_t connectedMask = 0;
        if (_adapter->adapterLock != nullptr) {
            IOLockLock(_adapter->adapterLock);
        }
        if (_connected || _isConsole) {
            _adapter->info.displayConnectedMask |= static_cast<uint8_t>(1U << _headIndex);
        } else {
            _adapter->info.displayConnectedMask &= static_cast<uint8_t>(~(1U << _headIndex));
        }
        connectedMask = _adapter->info.displayConnectedMask;
        if (_adapter->adapterLock != nullptr) {
            IOLockUnlock(_adapter->adapterLock);
        }
        if (_adapter->pciDevice != nullptr) {
            _adapter->pciDevice->setProperty(
                "NVDisplayConnectedMask",
                static_cast<uint64_t>(connectedMask),
                32);
        }
    }
}

void NVDisplayFramebuffer::disableNvkmsHeadLocked() {
    if (_adapter == nullptr || !_adapter->nvkmsKapiReady || _adapter->nvkmsKapiDevice == nullptr) {
        return;
    }
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    struct NvKmsKapiDevice *dev = _adapter->nvkmsKapiDevice;

    if (head.modeActive && kapi.applyModeSetConfig != nullptr) {
        auto *cfg = static_cast<struct NvKmsKapiRequestedModeSetConfig *>(
            IOMallocZero(sizeof(struct NvKmsKapiRequestedModeSetConfig)));
        auto *reply = static_cast<struct NvKmsKapiModeSetReplyConfig *>(
            IOMallocZero(sizeof(struct NvKmsKapiModeSetReplyConfig)));
        if (cfg != nullptr && reply != nullptr) {
            cfg->headsMask = (1U << _headIndex);
            struct NvKmsKapiHeadRequestedConfig &hc = cfg->headRequestedConfig[_headIndex];
            hc.modeSetConfig.bActive     = NV_FALSE;
            hc.modeSetConfig.numDisplays = 0;
            hc.flags.activeChanged       = NV_TRUE;
            hc.flags.displaysChanged     = NV_TRUE;
            kapi.applyModeSetConfig(dev, cfg, reply, NV_TRUE);
        }
        if (cfg != nullptr)   IOFree(cfg, sizeof(struct NvKmsKapiRequestedModeSetConfig));
        if (reply != nullptr) IOFree(reply, sizeof(struct NvKmsKapiModeSetReplyConfig));
    }

    if (head.flipSurf != nullptr && kapi.destroySurface != nullptr) {
        kapi.destroySurface(dev, head.flipSurf);
        head.flipSurf = nullptr;
    }
    if (head.flipMem != nullptr && kapi.freeMemory != nullptr) {
        kapi.freeMemory(dev, head.flipMem);
        head.flipMem = nullptr;
    }
    if (head.scanoutSurf != nullptr && kapi.destroySurface != nullptr) {
        kapi.destroySurface(dev, head.scanoutSurf);
        head.scanoutSurf = nullptr;
    }
    if (head.scanoutMem != nullptr && kapi.freeMemory != nullptr) {
        kapi.freeMemory(dev, head.scanoutMem);
        head.scanoutMem = nullptr;
    }
    head.activeDisplay = 0;
    head.modeActive    = false;
    _vramPhysBase      = 0;
    _vramApertureSz    = 0;
}

IOReturn NVDisplayFramebuffer::applyNvkmsMode(const NVDisplayModeEntry &entry) {
    if (_adapter == nullptr || !_adapter->nvkmsKapiReady || _adapter->nvkmsKapiDevice == nullptr ||
        !entry.hasKapiMode || _displayHandle == 0) {
        return kIOReturnSuccess;
    }

    const struct NvKmsKapiFunctionsTable &kapi = _adapter->nvkmsKapiTable;
    struct NvKmsKapiDevice *dev = _adapter->nvkmsKapiDevice;
    if (kapi.allocateMemory == nullptr || kapi.createSurface == nullptr ||
        kapi.applyModeSetConfig == nullptr) {
        return kIOReturnSuccess;
    }

    const uint64_t surfSize = static_cast<uint64_t>(entry.strideBytes) * static_cast<uint64_t>(entry.height);
    struct NvKmsKapiAllocateMemoryParams memParams = {};
    memParams.layout           = NvKmsSurfaceMemoryLayoutPitch;
    memParams.type             = NVKMS_KAPI_ALLOCATION_TYPE_SCANOUT;
    memParams.size             = (surfSize + 4095ULL) & ~4095ULL;
    memParams.noDisplayCaching = NV_FALSE;
    memParams.useVideoMemory   = NV_TRUE;

    struct NvKmsKapiMemory *newMem = kapi.allocateMemory(dev, &memParams);
    if (newMem == nullptr) {
        return kIOReturnNoMemory;
    }

    struct NvKmsKapiCreateSurfaceParams surfParams = {};
    surfParams.planes[0].memory = newMem;
    surfParams.planes[0].offset = 0;
    surfParams.planes[0].pitch  = entry.strideBytes;
    surfParams.width            = entry.width;
    surfParams.height           = entry.height;
    surfParams.format           = NvKmsSurfaceMemoryFormatA8R8G8B8;
    surfParams.explicit_layout  = NV_TRUE;
    surfParams.layout           = NvKmsSurfaceMemoryLayoutPitch;

    struct NvKmsKapiSurface *newSurf = kapi.createSurface(dev, &surfParams);
    if (newSurf == nullptr) {
        if (kapi.freeMemory != nullptr) {
            kapi.freeMemory(dev, newMem);
        }
        return kIOReturnNoResources;
    }

    auto *cfg = static_cast<struct NvKmsKapiRequestedModeSetConfig *>(
        IOMallocZero(sizeof(struct NvKmsKapiRequestedModeSetConfig)));
    auto *reply = static_cast<struct NvKmsKapiModeSetReplyConfig *>(
        IOMallocZero(sizeof(struct NvKmsKapiModeSetReplyConfig)));
    if (cfg == nullptr || reply == nullptr) {
        if (cfg != nullptr)   IOFree(cfg, sizeof(struct NvKmsKapiRequestedModeSetConfig));
        if (reply != nullptr) IOFree(reply, sizeof(struct NvKmsKapiModeSetReplyConfig));
        if (kapi.destroySurface != nullptr) kapi.destroySurface(dev, newSurf);
        if (kapi.freeMemory != nullptr)     kapi.freeMemory(dev, newMem);
        return kIOReturnNoMemory;
    }

    cfg->headsMask = (1U << _headIndex);
    struct NvKmsKapiHeadRequestedConfig &hc = cfg->headRequestedConfig[_headIndex];
    hc.modeSetConfig.bActive     = NV_TRUE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = _displayHandle;
    hc.modeSetConfig.mode        = entry.kapiMode;
    hc.flags.activeChanged       = NV_TRUE;
    hc.flags.displaysChanged     = NV_TRUE;
    hc.flags.modeChanged         = NV_TRUE;

    struct NvKmsKapiLayerRequestedConfig &primary = hc.layerRequestedConfig[NVKMS_KAPI_LAYER_PRIMARY_IDX];
    primary.config.surface             = newSurf;
    primary.config.compParams.compMode = NVKMS_COMPOSITION_BLENDING_MODE_OPAQUE;
    primary.config.minPresentInterval  = 1;
    primary.config.srcX                = 0;
    primary.config.srcY                = 0;
    primary.config.srcWidth            = static_cast<NvU16>(entry.width);
    primary.config.srcHeight           = static_cast<NvU16>(entry.height);
    primary.config.dstX                = 0;
    primary.config.dstY                = 0;
    primary.config.dstWidth            = static_cast<NvU16>(entry.width);
    primary.config.dstHeight           = static_cast<NvU16>(entry.height);
    primary.flags.surfaceChanged       = NV_TRUE;
    primary.flags.srcXYChanged         = NV_TRUE;
    primary.flags.srcWHChanged         = NV_TRUE;
    primary.flags.dstXYChanged         = NV_TRUE;
    primary.flags.dstWHChanged         = NV_TRUE;

    const NvBool ok = kapi.applyModeSetConfig(dev, cfg, reply, NV_TRUE);
    IOFree(cfg, sizeof(struct NvKmsKapiRequestedModeSetConfig));
    IOFree(reply, sizeof(struct NvKmsKapiModeSetReplyConfig));

    if (!ok) {
        if (kapi.destroySurface != nullptr) kapi.destroySurface(dev, newSurf);
        if (kapi.freeMemory != nullptr)     kapi.freeMemory(dev, newMem);
        return kIOReturnIOError;
    }

    // Release prior scanout resources only after the new mode is committed.
    NVRMHeadDisplayState &head = _adapter->heads[_headIndex];
    struct NvKmsKapiSurface *oldSurf = head.scanoutSurf;
    struct NvKmsKapiMemory  *oldMem  = head.scanoutMem;
    head.activeDisplay = _displayHandle;
    head.activeMode    = entry.kapiMode;
    head.scanoutSurf   = newSurf;
    head.scanoutMem    = newMem;
    head.modeActive    = true;

    if (oldSurf != nullptr && kapi.destroySurface != nullptr) {
        kapi.destroySurface(dev, oldSurf);
    }
    if (oldMem != nullptr && kapi.freeMemory != nullptr) {
        kapi.freeMemory(dev, oldMem);
    }

    if (!_consoleDisabled && kapi.framebufferConsoleDisabled != nullptr) {
        kapi.framebufferConsoleDisabled(dev);
        _consoleDisabled = true;
    }
    if (_adapter->info.bar1PhysAddr != 0 && _adapter->info.bar1Length != 0) {
        _vramPhysBase   = static_cast<IOPhysicalAddress>(_adapter->info.bar1PhysAddr);
        _vramApertureSz = (memParams.size <= _adapter->info.bar1Length)
            ? memParams.size
            : _adapter->info.bar1Length;
    }
    return kIOReturnSuccess;
}

IOReturn NVDisplayFramebuffer::enableController() {
    IOLockLock(_fbLock);
    IOReturn rc = kIOReturnSuccess;
    const NVDisplayModeEntry *cur = findModeLocked(_currentModeId);
    if (_connected && cur != nullptr) {
        rc = applyNvkmsMode(*cur);
    }
    IOLockUnlock(_fbLock);
    return rc;
}

bool NVDisplayFramebuffer::isConsoleDevice() {
    IOLockLock(_fbLock);
    const bool console = _isConsole;
    IOLockUnlock(_fbLock);
    return console;
}

IODeviceMemory *NVDisplayFramebuffer::getApertureRange(IOPixelAperture aperture) {
    if (aperture != kIOFBSystemAperture) {
        return nullptr;
    }
    IOLockLock(_fbLock);
    const bool              online = (_currentModeId != kOfflineModeId) && (_connected || _isConsole);
    const IOPhysicalAddress base   = _vramPhysBase;
    const uint64_t          size   = _vramApertureSz;
    IOLockUnlock(_fbLock);
    if (!online || base == 0 || size == 0) {
        return nullptr;
    }
    return IODeviceMemory::withRange(base, static_cast<IOByteCount>(size));
}

const char *NVDisplayFramebuffer::getPixelFormats() {
    return IO32BitDirectPixels;
}

IOItemCount NVDisplayFramebuffer::getDisplayModeCount() {
    IOLockLock(_fbLock);
    const IOItemCount count = (_modeCount > 0) ? static_cast<IOItemCount>(_modeCount) : 1;
    IOLockUnlock(_fbLock);
    return count;
}

IOReturn NVDisplayFramebuffer::getDisplayModes(IODisplayModeID *allDisplayModes) {
    if (allDisplayModes == nullptr) {
        return kIOReturnBadArgument;
    }
    IOLockLock(_fbLock);
    if (_modeCount == 0) {
        allDisplayModes[0] = kOfflineModeId;
    } else {
        for (uint32_t i = 0; i < _modeCount; ++i) {
            allDisplayModes[i] = _modes[i].modeId;
        }
    }
    IOLockUnlock(_fbLock);
    return kIOReturnSuccess;
}

IOReturn NVDisplayFramebuffer::getInformationForDisplayMode(
    IODisplayModeID displayMode, IODisplayModeInformation *info)
{
    if (info == nullptr || displayMode <= 0) {
        return kIOReturnBadArgument;
    }
    IOLockLock(_fbLock);
    if (displayMode == kOfflineModeId) {
        memset(info, 0, sizeof(*info));
        IOLockUnlock(_fbLock);
        return kIOReturnSuccess;
    }
    const NVDisplayModeEntry *m = findModeLocked(displayMode);
    if (m == nullptr) {
        IOLockUnlock(_fbLock);
        return kIOReturnBadArgument;
    }
    memset(info, 0, sizeof(*info));
    info->nominalWidth  = m->width;
    info->nominalHeight = m->height;
    info->refreshRate   = m->refreshHz16_16;
    info->maxDepthIndex = 0;
    info->flags         = kDisplayModeValidFlag | kDisplayModeSafeFlag |
                          (m->preferred ? kDisplayModeDefaultFlag : 0U);
    IOLockUnlock(_fbLock);
    return kIOReturnSuccess;
}

UInt64 NVDisplayFramebuffer::getPixelFormatsForDisplayMode(IODisplayModeID displayMode, IOIndex depth) {
    (void)displayMode;
    (void)depth;
    return 0;
}

IOReturn NVDisplayFramebuffer::getPixelInformation(
    IODisplayModeID displayMode, IOIndex depth, IOPixelAperture aperture, IOPixelInformation *pixelInfo)
{
    if (pixelInfo == nullptr || depth != 0 || displayMode <= 0) {
        return kIOReturnBadArgument;
    }
    if (aperture != kIOFBSystemAperture) {
        return kIOReturnUnsupportedMode;
    }
    IOLockLock(_fbLock);
    memset(pixelInfo, 0, sizeof(*pixelInfo));
    pixelInfo->bitsPerPixel      = 32;
    pixelInfo->pixelType         = kIORGBDirectPixels;
    pixelInfo->componentCount    = 3;
    pixelInfo->bitsPerComponent  = 8;
    pixelInfo->componentMasks[0] = 0x00FF0000;
    pixelInfo->componentMasks[1] = 0x0000FF00;
    pixelInfo->componentMasks[2] = 0x000000FF;
    strncpy(pixelInfo->pixelFormat, IO32BitDirectPixels, sizeof(pixelInfo->pixelFormat) - 1);
    if (displayMode == kOfflineModeId) {
        IOLockUnlock(_fbLock);
        return kIOReturnSuccess;
    }
    const NVDisplayModeEntry *m = findModeLocked(displayMode);
    if (m == nullptr) {
        IOLockUnlock(_fbLock);
        return kIOReturnBadArgument;
    }
    pixelInfo->bytesPerRow  = m->strideBytes;
    pixelInfo->activeWidth  = m->width;
    pixelInfo->activeHeight = m->height;
    IOLockUnlock(_fbLock);
    return kIOReturnSuccess;
}

IOReturn NVDisplayFramebuffer::getCurrentDisplayMode(IODisplayModeID *displayMode, IOIndex *depth) {
    IOLockLock(_fbLock);
    if (displayMode != nullptr) {
        *displayMode = _currentModeId;
    }
    if (depth != nullptr) {
        *depth = 0;
    }
    IOLockUnlock(_fbLock);
    return kIOReturnSuccess;
}

IOReturn NVDisplayFramebuffer::setDisplayMode(IODisplayModeID displayMode, IOIndex depth) {
    if (depth != 0 || displayMode <= 0) {
        return kIOReturnBadArgument;
    }
    IOLockLock(_fbLock);
    if (displayMode == kOfflineModeId) {
        disableNvkmsHeadLocked();
        _currentModeId = kOfflineModeId;
        IOLockUnlock(_fbLock);
        return kIOReturnSuccess;
    }
    const NVDisplayModeEntry *m = findModeLocked(displayMode);
    if (m == nullptr) {
        IOLockUnlock(_fbLock);
        return kIOReturnBadArgument;
    }
    const IOReturn rc = applyNvkmsMode(*m);
    if (rc == kIOReturnSuccess) {
        _currentModeId = displayMode;
    }
    IOLockUnlock(_fbLock);
    return rc;
}

IOReturn NVDisplayFramebuffer::getTimingInfoForDisplayMode(
    IODisplayModeID displayMode, IOTimingInformation *info)
{
    if (info == nullptr || displayMode <= 0) {
        return kIOReturnBadArgument;
    }
    IOLockLock(_fbLock);
    memset(info, 0, sizeof(*info));
    if (displayMode == kOfflineModeId) {
        // IOGraphicsFamily identifies the offline mode by kIOTimingIDApple_0x0_0hz_Offline.
        info->appleTimingID = kIOTimingIDApple_0x0_0hz_Offline;
        IOLockUnlock(_fbLock);
        return kIOReturnSuccess;
    }
    info->appleTimingID = kIOTimingIDInvalid;
    const NVDisplayModeEntry *m = findModeLocked(displayMode);
    if (m == nullptr) {
        IOLockUnlock(_fbLock);
        return kIOReturnBadArgument;
    }
    if (m->hasKapiMode) {
        const struct NvKmsKapiDisplayModeTimings &t = m->kapiMode.timings;
        info->flags = kIODetailedTimingValid;
        IODetailedTimingInformationV2 &d = info->detailedInfo.v2;
        d.pixelClock               = t.pixelClockHz;
        d.minPixelClock            = t.pixelClockHz;
        d.maxPixelClock            = t.pixelClockHz;
        d.horizontalActive         = t.hVisible;
        d.horizontalBlanking       = (t.hTotal > t.hVisible) ? (t.hTotal - t.hVisible) : 0U;
        d.horizontalSyncOffset     = (t.hSyncStart > t.hVisible) ? (t.hSyncStart - t.hVisible) : 0U;
        d.horizontalSyncPulseWidth = (t.hSyncEnd > t.hSyncStart) ? (t.hSyncEnd - t.hSyncStart) : 0U;
        d.verticalActive           = t.vVisible;
        d.verticalBlanking         = (t.vTotal > t.vVisible) ? (t.vTotal - t.vVisible) : 0U;
        d.verticalSyncOffset       = (t.vSyncStart > t.vVisible) ? (t.vSyncStart - t.vVisible) : 0U;
        d.verticalSyncPulseWidth   = (t.vSyncEnd > t.vSyncStart) ? (t.vSyncEnd - t.vSyncStart) : 0U;
        d.pixelEncoding            = kIOPixelEncodingRGB444;
        d.bitsPerColorComponent    = 8;
    }
    IOLockUnlock(_fbLock);
    return kIOReturnSuccess;
}

IOReturn NVDisplayFramebuffer::getAttribute(IOSelect attribute, uintptr_t *value) {
    if (value == nullptr) {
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

IOReturn NVDisplayFramebuffer::getAttributeForConnection(
    IOIndex connectIndex, IOSelect attribute, uintptr_t *value)
{
    if (connectIndex != 0) {
        return kIOReturnBadArgument;
    }
    switch (attribute) {
        case kConnectionSupportsHLDDCSense:
            return kIOReturnSuccess;
        case kConnectionFlags:
            if (value != nullptr) {
                *value = 0U;
            }
            return kIOReturnSuccess;
        case kConnectionChanged:
            return kIOReturnSuccess;
        case kConnectionEnable:
        case kConnectionCheckEnable:
            if (value != nullptr) {
                IOLockLock(_fbLock);
                *value = (_connected || _isConsole) ? 1U : 0U;
                IOLockUnlock(_fbLock);
            }
            return kIOReturnSuccess;
        default:
            return super::getAttributeForConnection(connectIndex, attribute, value);
    }
}

IOReturn NVDisplayFramebuffer::connectFlags(
    IOIndex connectIndex, IODisplayModeID displayMode, IOOptionBits *flags)
{
    if (connectIndex != 0 || flags == nullptr || displayMode <= 0) {
        return kIOReturnBadArgument;
    }
    IOLockLock(_fbLock);
    if (displayMode == kOfflineModeId) {
        *flags = 0U;
        IOLockUnlock(_fbLock);
        return kIOReturnSuccess;
    }
    const NVDisplayModeEntry *m = findModeLocked(displayMode);
    if (m == nullptr) {
        IOLockUnlock(_fbLock);
        return kIOReturnBadArgument;
    }
    *flags = kDisplayModeValidFlag | kDisplayModeSafeFlag |
             (m->preferred ? kDisplayModeDefaultFlag : 0U);
    IOLockUnlock(_fbLock);
    return kIOReturnSuccess;
}

bool NVDisplayFramebuffer::hasDDCConnect(IOIndex connectIndex) {
    if (connectIndex != 0) {
        return false;
    }
    IOLockLock(_fbLock);
    const bool connected = (_connected && _edidLength >= 128U);
    IOLockUnlock(_fbLock);
    return connected;
}

IOReturn NVDisplayFramebuffer::getDDCBlock(
    IOIndex connectIndex, UInt32 blockNumber, IOSelect blockType,
    IOOptionBits options, UInt8 *data, IOByteCount *length)
{
    (void)options;
    if (connectIndex != 0 || blockType != kIODDCBlockTypeEDID ||
        blockNumber == 0 || data == nullptr || length == nullptr) {
        return kIOReturnBadArgument;
    }
    IOLockLock(_fbLock);
    const uint32_t offset = (blockNumber - 1U) * 128U;
    if (!_connected || offset + 128U > _edidLength || *length < 128U) {
        IOLockUnlock(_fbLock);
        return kIOReturnUnsupported;
    }
    memcpy(data, _edidData + offset, 128U);
    *length = 128U;
    IOLockUnlock(_fbLock);
    return kIOReturnSuccess;
}

IOReturn NVDisplayFramebuffer::registerForInterruptType(
    IOSelect interruptType, IOFBInterruptProc proc, OSObject *target, void *ref, void **interruptRef)
{
    if (proc == nullptr || interruptRef == nullptr) {
        return kIOReturnBadArgument;
    }
    IOLockLock(_fbLock);
    if (interruptType == kIOFBVBLInterruptType) {
        unregisterVblankLocked();
        _vblIntr.type    = interruptType;
        _vblIntr.proc    = proc;
        _vblIntr.target  = target;
        _vblIntr.ref     = ref;
        _vblIntr.enabled = true;
        if (_adapter != nullptr && _adapter->nvkmsKapiReady && _adapter->nvkmsKapiDevice != nullptr &&
            _adapter->nvkmsKapiTable.registerVblankIntrCallback != nullptr) {
            _vblIntr.vblankHandle = _adapter->nvkmsKapiTable.registerVblankIntrCallback(
                _adapter->nvkmsKapiDevice,
                _headIndex,
                &NVDisplayFramebuffer::nvkmsVblankCallback,
                static_cast<NvU64>(reinterpret_cast<uintptr_t>(this)));
        }
        *interruptRef = &_vblIntr;
        IOLockUnlock(_fbLock);
        return kIOReturnSuccess;
    }
    if (interruptType == kIOFBConnectInterruptType) {
        _connectIntr.type    = interruptType;
        _connectIntr.proc    = proc;
        _connectIntr.target  = target;
        _connectIntr.ref     = ref;
        _connectIntr.enabled = true;
        *interruptRef        = &_connectIntr;
        IOLockUnlock(_fbLock);
        return kIOReturnSuccess;
    }
    IOLockUnlock(_fbLock);
    return kIOReturnUnsupported;
}

IOReturn NVDisplayFramebuffer::unregisterInterrupt(void *interruptRef) {
    if (interruptRef == nullptr) {
        return kIOReturnBadArgument;
    }
    IOLockLock(_fbLock);
    if (interruptRef == &_vblIntr) {
        unregisterVblankLocked();
        _vblIntr.proc    = nullptr;
        _vblIntr.target  = nullptr;
        _vblIntr.ref     = nullptr;
        _vblIntr.enabled = false;
        IOLockUnlock(_fbLock);
        return kIOReturnSuccess;
    }
    if (interruptRef == &_connectIntr) {
        _connectIntr.proc    = nullptr;
        _connectIntr.target  = nullptr;
        _connectIntr.ref     = nullptr;
        _connectIntr.enabled = false;
        IOLockUnlock(_fbLock);
        return kIOReturnSuccess;
    }
    IOLockUnlock(_fbLock);
    return kIOReturnBadArgument;
}

IOReturn NVDisplayFramebuffer::setInterruptState(void *interruptRef, UInt32 state) {
    if (interruptRef == nullptr) {
        return kIOReturnBadArgument;
    }
    IOLockLock(_fbLock);
    if (interruptRef == &_vblIntr) {
        _vblIntr.enabled = (state != kDisabledInterruptState);
        IOLockUnlock(_fbLock);
        return kIOReturnSuccess;
    }
    if (interruptRef == &_connectIntr) {
        _connectIntr.enabled = (state != kDisabledInterruptState);
        IOLockUnlock(_fbLock);
        return kIOReturnSuccess;
    }
    IOLockUnlock(_fbLock);
    return kIOReturnBadArgument;
}
