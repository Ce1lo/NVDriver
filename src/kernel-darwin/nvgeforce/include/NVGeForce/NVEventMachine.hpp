//
// NVEventMachine.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_nveventmachine_hpp
#define nvgeforce_nveventmachine_hpp

#include <stdint.h>
#include "ioaccel_abi/ioaccel_family2.hpp"

class NVAccelerator;

class NVEventMachine : public IOAccelEventMachineFast2 {
    OSDeclareDefaultStructors(NVEventMachine);
    typedef IOAccelEventMachineFast2 super;

private:
    NVAccelerator *_accel = nullptr;

public:
    static NVEventMachine *withAccelerator(NVAccelerator *accel);

    void onHardwareInterrupt(uint32_t engineMask);

    virtual void free() APPLE_KEXT_OVERRIDE;
    virtual bool init(IOGraphicsAccelerator2 *accel, unsigned int timeoutMs, int numStamps) APPLE_KEXT_OVERRIDE;
    virtual IOAccelChannel2 *eventTimeout(int stampIndex) APPLE_KEXT_OVERRIDE;
    virtual void writeStamp(int stampIndex, vendevtCommandRec *cmdRec, unsigned int value) APPLE_KEXT_OVERRIDE;
    virtual void prepareBarrier(vendevtBarrierRec *barrierRec) APPLE_KEXT_OVERRIDE;
    virtual bool completeBarrier(vendevtBarrierRec *barrierRec) APPLE_KEXT_OVERRIDE;
    virtual void writeBarrierElement(vendevtBarrierRec *barrierRec,
                                     int stampIndex,
                                     unsigned int value) APPLE_KEXT_OVERRIDE;
};

#endif
