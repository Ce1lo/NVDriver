//
// NVEventMachine.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <IOKit/IOLib.h>

#include "NVGeForce/NVEventMachine.hpp"
#include "NVGeForce/NVAccelerator.hpp"

OSDefineMetaClassAndStructors(NVEventMachine, super)

NVEventMachine *NVEventMachine::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    // IOAcceleratorFamily2 calls init() on the object returned by newEventMachine().
    auto *em = OSTypeAlloc(NVEventMachine);
    if (em == nullptr) {
        return nullptr;
    }
    em->_accel = accel;
    return em;
}

void NVEventMachine::free() {
    _accel = nullptr;
    super::free();
}

void NVEventMachine::onHardwareInterrupt(uint32_t engineMask) {
    (void)engineMask;
    if (_accel != nullptr) {
        _accel->signalStampsUpdated();
    }
}

void NVEventMachine::writeStamp(int stampIndex, vendevtCommandRec *cmdRec, unsigned int value) {
    // Record target stamp for GPU host semaphore release; never fake CPU completion.
    if (cmdRec != nullptr) {
        cmdRec->value      = value;
        cmdRec->stampIndex = stampIndex;
    }
}

void NVEventMachine::prepareBarrier(vendevtBarrierRec *barrierRec) {
    if (barrierRec != nullptr) {
        barrierRec->count = 0;
    }
}

bool NVEventMachine::completeBarrier(vendevtBarrierRec *barrierRec) {
    return (barrierRec != nullptr);
}

void NVEventMachine::writeBarrierElement(
    vendevtBarrierRec *barrierRec, int stampIndex, unsigned int value)
{
    if (barrierRec == nullptr || barrierRec->count >= 8U) {
        return;
    }
    const uint32_t idx = barrierRec->count;
    barrierRec->entries[idx].stampIndex = stampIndex;
    barrierRec->entries[idx].value      = value;
    barrierRec->count                   = idx + 1U;
}
