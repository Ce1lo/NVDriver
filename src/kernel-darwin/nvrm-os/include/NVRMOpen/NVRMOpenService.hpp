//
// NVRMOpenService.hpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvrmopen_service_hpp
#define nvrmopen_service_hpp

#include <IOKit/IOService.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <IOKit/IOWorkLoop.h>
#include <IOKit/IOFilterInterruptEventSource.h>
#include <IOKit/IOTimerEventSource.h>

#include "NVRMOpenInternal.hpp"

class NVDisplayFramebuffer;

class NVRMOpen : public IOService {
    OSDeclareDefaultStructors(NVRMOpen)
    typedef IOService super;

private:
    NVRMOpenAdapter      *_adapter      = nullptr;
    IOPCIDevice          *_pciDevice    = nullptr;
    NVDisplayFramebuffer *_framebuffers[NVKMS_KAPI_MAX_HEADS] = {};
    uint32_t              _fbCount      = 0;
    bool                  _rmGlobalRef  = false;
    bool                  _nvkmsRef     = false;

    void teardown();
    bool mapPciBars();
    void unmapPciBars();
    bool setupInterrupts();
    void teardownInterrupts();
    bool bringupGspRm();
    void teardownGspRm();
    bool bringupNvkmsAndDisplay();
    void teardownNvkmsAndDisplay();
    void publishGpuRegistryProperties();

    static bool interruptFilter(OSObject *owner, IOFilterInterruptEventSource *sender);
    static void interruptHandler(OSObject *owner, IOInterruptEventSource *sender, int count);
    static void rcTimerHandler(OSObject *owner, IOTimerEventSource *sender);
    static void nvkmsEventCallback(const struct NvKmsKapiEvent *event);

public:
    virtual IOService *probe(IOService *provider, SInt32 *score) APPLE_KEXT_OVERRIDE;
    virtual bool       start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void       stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void       free() APPLE_KEXT_OVERRIDE;
    virtual IOReturn   setPowerState(unsigned long powerStateOrdinal, IOService *whatDevice) APPLE_KEXT_OVERRIDE;
};

#endif
