//
// NVDisplayFramebuffer.hpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvrmopen_display_framebuffer_hpp
#define nvrmopen_display_framebuffer_hpp

#include <IOKit/graphics/IOFramebuffer.h>
#include <IOKit/IODeviceMemory.h>
#include <IOKit/IOLocks.h>
#include "NVRMOpenInternal.hpp"

struct NVDisplayModeEntry {
    IODisplayModeID             modeId;
    uint32_t                    width;
    uint32_t                    height;
    uint32_t                    refreshHz16_16; // 16.16 fixed-point Hz
    uint32_t                    pixelClockHz;
    uint32_t                    strideBytes;
    bool                        hasKapiMode;
    bool                        preferred;
    struct NvKmsKapiDisplayMode kapiMode;
};

struct NVDisplayInterruptSlot {
    IOSelect                          type;
    IOFBInterruptProc                 proc;
    OSObject                         *target;
    void                             *ref;
    bool                              enabled;
    struct NvKmsKapiVblankIntrCallback *vblankHandle;
};

class NVDisplayFramebuffer : public IOFramebuffer {
    OSDeclareDefaultStructors(NVDisplayFramebuffer)
    typedef IOFramebuffer super;

private:
    static constexpr uint32_t        kMaxDisplayModes = 64;
    static constexpr IODisplayModeID kOfflineModeId   = 0x3000;

    NVRMOpenAdapter       *_adapter          = nullptr;
    IOLock                *_fbLock           = nullptr;
    uint32_t               _headIndex        = 0;
    IOPhysicalAddress      _vramPhysBase     = 0;
    uint64_t               _vramApertureSz   = 0;
    NVDisplayModeEntry    *_modes            = nullptr;
    uint32_t               _modeCount        = 0;
    IODisplayModeID        _currentModeId    = kOfflineModeId;
    NvKmsKapiDisplay       _displayHandle    = 0;
    uint8_t                _edidData[NVKMS_KAPI_EDID_BUFFER_SIZE] = {};
    uint32_t               _edidLength       = 0;
    bool                   _connected        = false;
    bool                   _vrrSupported     = false;
    bool                   _isConsole        = false;
    bool                   _consoleDisabled  = false;
    NVDisplayInterruptSlot _vblIntr          = {};
    NVDisplayInterruptSlot _connectIntr      = {};

    void                       populateModesFromNvkmsOrConsole();
    const NVDisplayModeEntry  *findModeLocked(IODisplayModeID displayMode) const;
    IOReturn                   applyNvkmsMode(const NVDisplayModeEntry &entry);
    void                       disableNvkmsHeadLocked();
    void                       unregisterVblankLocked();

    static void nvkmsVblankCallback(NvU64 clientData, NvU64 timestamp);

public:
    static NVDisplayFramebuffer *withAdapter(NVRMOpenAdapter *adapter, uint32_t headIndex);

    void handleHotplugEvent();

    virtual bool            start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void            stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void            free() APPLE_KEXT_OVERRIDE;

    virtual IOReturn        enableController() APPLE_KEXT_OVERRIDE;
    virtual bool            isConsoleDevice() APPLE_KEXT_OVERRIDE;
    virtual IODeviceMemory *getApertureRange(IOPixelAperture aperture) APPLE_KEXT_OVERRIDE;
    virtual const char     *getPixelFormats() APPLE_KEXT_OVERRIDE;
    virtual IOItemCount     getDisplayModeCount() APPLE_KEXT_OVERRIDE;
    virtual IOReturn        getDisplayModes(IODisplayModeID *allDisplayModes) APPLE_KEXT_OVERRIDE;
    virtual IOReturn        getInformationForDisplayMode(
                                IODisplayModeID displayMode,
                                IODisplayModeInformation *info) APPLE_KEXT_OVERRIDE;
    virtual UInt64          getPixelFormatsForDisplayMode(
                                IODisplayModeID displayMode,
                                IOIndex depth) APPLE_KEXT_OVERRIDE;
    virtual IOReturn        getPixelInformation(
                                IODisplayModeID displayMode,
                                IOIndex depth,
                                IOPixelAperture aperture,
                                IOPixelInformation *pixelInfo) APPLE_KEXT_OVERRIDE;
    virtual IOReturn        getCurrentDisplayMode(
                                IODisplayModeID *displayMode,
                                IOIndex *depth) APPLE_KEXT_OVERRIDE;
    virtual IOReturn        setDisplayMode(
                                IODisplayModeID displayMode,
                                IOIndex depth) APPLE_KEXT_OVERRIDE;
    virtual IOReturn        getTimingInfoForDisplayMode(
                                IODisplayModeID displayMode,
                                IOTimingInformation *info) APPLE_KEXT_OVERRIDE;
    virtual IOReturn        getAttribute(
                                IOSelect attribute,
                                uintptr_t *value) APPLE_KEXT_OVERRIDE;
    virtual IOReturn        getAttributeForConnection(
                                IOIndex connectIndex,
                                IOSelect attribute,
                                uintptr_t *value) APPLE_KEXT_OVERRIDE;
    virtual IOReturn        connectFlags(
                                IOIndex connectIndex,
                                IODisplayModeID displayMode,
                                IOOptionBits *flags) APPLE_KEXT_OVERRIDE;
    virtual bool            hasDDCConnect(IOIndex connectIndex) APPLE_KEXT_OVERRIDE;
    virtual IOReturn        getDDCBlock(
                                IOIndex connectIndex,
                                UInt32 blockNumber,
                                IOSelect blockType,
                                IOOptionBits options,
                                UInt8 *data,
                                IOByteCount *length) APPLE_KEXT_OVERRIDE;
    virtual IOReturn        registerForInterruptType(
                                IOSelect interruptType,
                                IOFBInterruptProc proc,
                                OSObject *target,
                                void *ref,
                                void **interruptRef) APPLE_KEXT_OVERRIDE;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverloaded-virtual"
    virtual IOReturn        unregisterInterrupt(void *interruptRef) APPLE_KEXT_OVERRIDE;
#pragma clang diagnostic pop
    virtual IOReturn        setInterruptState(void *interruptRef, UInt32 state) APPLE_KEXT_OVERRIDE;
};

#endif
