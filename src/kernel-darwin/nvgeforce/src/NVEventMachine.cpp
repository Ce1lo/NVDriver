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
#include "NVGeForce/NVCommandQueue.hpp"

OSDefineMetaClassAndStructors(NVEventMachine, super);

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

bool NVEventMachine::init(IOGraphicsAccelerator2 *accel, unsigned int timeoutMs, int numStamps) {
    if (!super::init(accel, timeoutMs, numStamps)) {
        return false;
    }
    NVAccelerator *nvAccel = (_accel != nullptr) ? _accel : OSDynamicCast(NVAccelerator, accel);
    if (nvAccel != nullptr && nvAccel->getStampCpuPtr() != nullptr) {
        setStampBaseAddress(static_cast<volatile unsigned int *>(nvAccel->getStampCpuPtr()));
    }
    return true;
}

IOAccelChannel2 *NVEventMachine::eventTimeout(int stampIndex) {
    NVGFX_LOG("NVEventMachine: stamp %d timed out; scheduling channel restart", stampIndex);
    if (_accel == nullptr) {
        return nullptr;
    }
    NVChannel *ch = _accel->lookupChannelForStamp(stampIndex);
    if (ch != nullptr) {
        ch->restart();
        ch->release();
        return nullptr;
    }
    return super::eventTimeout(stampIndex);
}

void NVEventMachine::onHardwareInterrupt(uint32_t engineMask) {
    if (_accel == nullptr) {
        return;
    }
    // Wake userspace waiters before scanning sleeping GPFIFO channels or RC errors.
    _accel->signalStampsUpdated();
    _accel->wakeAllChannels();
    if ((engineMask & NVRM_EVENT_MASK_RC_ERROR) != 0) {
        _accel->scheduleRcRecovery();
    }
}

void NVEventMachine::writeStamp(int stampIndex, vendevtCommandRec *cmdRec, unsigned int value) {
    // Record target stamp for GPU host semaphore release; never fake CPU completion.
    if (cmdRec != nullptr) {
        cmdRec->value = value;
        cmdRec->stampIndex = stampIndex;
    }
}

void NVEventMachine::prepareBarrier(vendevtBarrierRec *barrierRec) {
    if (barrierRec != nullptr) {
        barrierRec->count = 0;
    }
}

bool NVEventMachine::completeBarrier(vendevtBarrierRec *barrierRec) { return (barrierRec != nullptr); }

void NVEventMachine::writeBarrierElement(vendevtBarrierRec *barrierRec, int stampIndex, unsigned int value) {
    if (barrierRec == nullptr || barrierRec->count >= 8U) {
        return;
    }
    const uint32_t idx = barrierRec->count;
    barrierRec->entries[idx].stampIndex = stampIndex;
    barrierRec->entries[idx].value = value;
    barrierRec->count = idx + 1U;
}
