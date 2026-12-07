//
// NVCommandQueue.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nvcommandqueue_hpp
#define nvgeforce_nvcommandqueue_hpp

#include <stdint.h>
#include <IOKit/IOLocks.h>

#include "ioaccel_abi/ioaccel_family2.hpp"
#include "NVRMOpen/NVRMOpenKPI.h"

class NVAccelerator;

// Vendor-private IOAccelKernelCommand types start at 0x10000.
static constexpr uint32_t kNVKernelCmdGpfifoSubmit = 0x00010000U;
static constexpr uint32_t kNVKernelCmdStampRelease = 0x00010001U;

struct NVGpfifoWireEntry {
    uint64_t gpuVa;      // 4-byte aligned GPU VA (up to 49-bit with Blackwell extended base)
    uint32_t dwordCount;
    uint32_t flags;      // bit 0: sync
};

struct NVKernelCmdGpfifoSubmit {
    IOAccelKernelCommand header;
    uint32_t             entryCount;
    uint32_t             reserved;
    NVGpfifoWireEntry    entries[1];
};

struct NVKernelCmdStampRelease {
    IOAccelKernelCommand header;
    int32_t              stampIndex;
    uint32_t             stampValue;
};

class NVChannel : public IOAccelChannel2 {
    OSDeclareDefaultStructors(NVChannel)
    typedef IOAccelChannel2 super;

private:
    NVAccelerator     *_accel         = nullptr;
    NVRMChannelHandle *_rmChannel     = nullptr;
    NVRMChannelInfo    _chanInfo      = {};
    IOLock            *_ringLock      = nullptr;
    uint64_t           _stampBaseVa   = 0;
    uint32_t           _gpPut         = 0;
    uint32_t           _pbPutDwords   = 0;
    uint32_t           _extendedBase  = 0;
    bool               _extBaseValid  = false;

    void     appendGpfifoLocked(uint64_t gpuVa, uint32_t dwordCount, bool sync);
    uint64_t resolveStampGpuVa(int stampIndex) const;

public:
    static NVChannel *withAccelerator(
        NVAccelerator *accel, uint32_t engineType, uint32_t entries,
        NVRMVASpaceHandle *vaspace = nullptr, uint64_t stampBaseGpuVa = 0);

    IOReturn submitGpfifoEntries(const NVGpfifoWireEntry *entries, uint32_t count);
    IOReturn emitBarrierAndStamp(const vendevtBarrierRec *barrier, const vendevtCommandRec *stamp);

    virtual void     free() APPLE_KEXT_OVERRIDE;
    virtual void     getFirstPendingEvent() APPLE_KEXT_OVERRIDE;
    virtual IOReturn submitCommands(IOAccelCommandDescriptor *desc) APPLE_KEXT_OVERRIDE;
    virtual void     restart() APPLE_KEXT_OVERRIDE;
};

class NVCommandQueue : public IOAccelCommandQueue {
    OSDeclareDefaultStructors(NVCommandQueue)
    typedef IOAccelCommandQueue super;

private:
    NVAccelerator *_accel   = nullptr;
    NVChannel     *_channel = nullptr;

public:
    static NVCommandQueue *withAccelerator(NVAccelerator *accel);

    virtual void     free() APPLE_KEXT_OVERRIDE;
    virtual IOReturn commandQueueStart() APPLE_KEXT_OVERRIDE;
    virtual void     commandQueueStop() APPLE_KEXT_OVERRIDE;
    virtual void     processSegmentKernelCommand(
                         IOAccelSegmentResourceList *resourceList,
                         const IOAccelKernelCommand *cmdStart,
                         const IOAccelKernelCommand *cmdEnd) APPLE_KEXT_OVERRIDE;
};

#endif
