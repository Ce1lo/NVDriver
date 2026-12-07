//
// NVAccelerator.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvaccelerator_hpp
#define nvgeforce_nvaccelerator_hpp

#include <IOKit/IOLib.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/pci/IOPCIDevice.h>

#include "ioaccel_abi/ioaccel_family2.hpp"
#include "NVRMOpen/NVRMOpenKPI.h"

class NVEventMachine;
class NVDisplayMachine;

class NVAccelerator : public IOGraphicsAccelerator2 {
    OSDeclareDefaultStructors(NVAccelerator)
    typedef IOGraphicsAccelerator2 super;

private:
    IOPCIDevice              *_pciDevice     = nullptr;
    NVRMOpenAdapter          *_rmAdapter     = nullptr;
    NVRMGpuInfo               _gpuInfo       = {};
    IOBufferMemoryDescriptor *_stampMem      = nullptr;
    uint32_t                  _stampMemSize  = 0;
    NVRMMemoryHandle         *_stampRmMem    = nullptr;
    uint64_t                  _stampGpuVa    = 0;
    NVEventMachine           *_eventMachine  = nullptr;

    void applyAcceleratorProperties();
    bool mapStampMemoryToGpu();
    void unmapStampMemoryFromGpu();
    static void rmCompletionCallback(void *context, uint32_t engineMask);

public:
    NVRMOpenAdapter    *getRmAdapter() const { return _rmAdapter; }
    const NVRMGpuInfo  &getGpuInfo() const   { return _gpuInfo; }
    NVRMMemoryHandle   *getStampRmMemory() const { return _stampRmMem; }
    uint32_t            getStampMemSize() const  { return _stampMemSize; }
    uint64_t            getStampBaseGpuVa() const { return _stampGpuVa; }
    uint32_t            getStampOffset(int stampIndex) const;
    void               *getStampCpuPtr() const;
    uint64_t            getStampGpuVa(int stampIndex) const;

    virtual bool     start(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void     stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual void     free() APPLE_KEXT_OVERRIDE;

    virtual IOMemoryDescriptor    *getStampMemory(unsigned int *outSize) APPLE_KEXT_OVERRIDE;
    virtual IOAccelEventMachine2  *newEventMachine() APPLE_KEXT_OVERRIDE;
    virtual IOAccelTask           *createUserGPUTask() APPLE_KEXT_OVERRIDE;
    virtual void                   populateAccelConfig(IOAccelConfig *config) APPLE_KEXT_OVERRIDE;
    virtual bool                   configureDevice(IOPCIDevice *pci) APPLE_KEXT_OVERRIDE;
    virtual void                   teardownDevice(IOPCIDevice *pci) APPLE_KEXT_OVERRIDE;
    virtual IOAccelTask           *createKernelGPUTask() APPLE_KEXT_OVERRIDE;
    virtual IOAccelDisplayMachine *newDisplayMachine() APPLE_KEXT_OVERRIDE;
    virtual IOAccelGLContext2     *newGLContext() APPLE_KEXT_OVERRIDE;
    virtual IOAccelCLContext2     *newCLContext() APPLE_KEXT_OVERRIDE;
    virtual IOAccelSurface        *newSurface() APPLE_KEXT_OVERRIDE;
    virtual IOAccel2DContext2     *new2DContext() APPLE_KEXT_OVERRIDE;
    virtual IOAccelVideoContext2  *newVideoContext() APPLE_KEXT_OVERRIDE;
    virtual IOAccelSysMemory      *newSysMemory() APPLE_KEXT_OVERRIDE;
    virtual IOAccelVidMemory      *newVidMemory() APPLE_KEXT_OVERRIDE;
    virtual IOAccelResource2      *newResource() APPLE_KEXT_OVERRIDE;
    virtual IOAccelMemoryMap      *newMemoryMap() APPLE_KEXT_OVERRIDE;

    virtual IOAccelShared2        *newShared() APPLE_KEXT_OVERRIDE;
    virtual IOAccelCommandQueue   *newCommandQueue() APPLE_KEXT_OVERRIDE;
    virtual IOAccelDisplayPipe    *createDisplayPipe(IOFramebuffer *fb, unsigned int pipeIndex) APPLE_KEXT_OVERRIDE;
};

#define NVGFX_LOG(fmt, ...) IOLog("NVGeForce: " fmt "\n", ##__VA_ARGS__)

#endif
