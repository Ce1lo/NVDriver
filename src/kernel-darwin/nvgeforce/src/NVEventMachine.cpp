//
// NVEventMachine.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <string.h>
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
    static_assert(kMaxTrackedStamps == NVAccelerator::kNVNumStamps, "NVEventMachine stamp capacity mismatch");
    if (!super::init(accel, timeoutMs, numStamps)) {
        return false;
    }
    NVAccelerator *nvAccel = (_accel != nullptr) ? _accel : OSDynamicCast(NVAccelerator, accel);
    if (nvAccel != nullptr && nvAccel->getStampCpuPtr() != nullptr) {
        setStampBaseAddress(static_cast<volatile unsigned int *>(nvAccel->getStampCpuPtr()));
    }
    return true;
}

bool NVEventMachine::getLastWrittenStamp(int stampIndex, uint32_t *outValue) const {
    if (outValue == nullptr || stampIndex < 0 || static_cast<uint32_t>(stampIndex) >= kMaxTrackedStamps) {
        return false;
    }
    const uint32_t idx = static_cast<uint32_t>(stampIndex);
    if (__atomic_load_n(&_hasWrittenStamp[idx], __ATOMIC_ACQUIRE) == 0) {
        return false;
    }
    *outValue = __atomic_load_n(&_lastWrittenStamp[idx], __ATOMIC_ACQUIRE);
    return true;
}

void NVEventMachine::advanceStampSlotToAtLeast(int stampIndex, uint32_t targetStamp) {
    if (_accel == nullptr || stampIndex < 0 || static_cast<uint32_t>(stampIndex) >= kMaxTrackedStamps) {
        return;
    }
    const uint32_t off = _accel->getStampOffset(stampIndex);
    auto *base = static_cast<volatile uint8_t *>(_accel->getStampCpuPtr());
    if (base == nullptr || off == UINT32_MAX) {
        return;
    }
    auto *slot = const_cast<uint32_t *>(reinterpret_cast<volatile uint32_t *>(base + off));
    uint32_t cur = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    while (static_cast<int32_t>(targetStamp - cur) > 0) {
        if (__atomic_compare_exchange_n(slot, &cur, targetStamp, false, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
            __asm__ __volatile__("sfence" ::: "memory");
            break;
        }
    }
    const uint32_t idx = static_cast<uint32_t>(stampIndex);
    if ((__atomic_load_n(&_waiterMask[idx >> 6], __ATOMIC_ACQUIRE) & (1ULL << (idx & 63U))) != 0ULL) {
        signalStamp(stampIndex, targetStamp);
    }
}

void NVEventMachine::enableStampInterrupt(int stampIndex) {
    if (stampIndex >= 0 && static_cast<uint32_t>(stampIndex) < kMaxTrackedStamps) {
        const uint32_t idx = static_cast<uint32_t>(stampIndex);
        __atomic_fetch_or(&_waiterMask[idx >> 6], 1ULL << (idx & 63U), __ATOMIC_ACQ_REL);
    }
    super::enableStampInterrupt(stampIndex);
}

void NVEventMachine::disableStampInterrupt(int stampIndex) {
    if (stampIndex >= 0 && static_cast<uint32_t>(stampIndex) < kMaxTrackedStamps) {
        const uint32_t idx = static_cast<uint32_t>(stampIndex);
        __atomic_fetch_and(&_waiterMask[idx >> 6], ~(1ULL << (idx & 63U)), __ATOMIC_ACQ_REL);
    }
    super::disableStampInterrupt(stampIndex);
}

void NVEventMachine::signalWaitingStamps() {
    if (_accel == nullptr) {
        return;
    }
    auto *base = static_cast<volatile uint8_t *>(_accel->getStampCpuPtr());
    for (uint32_t word = 0; word < 2U; ++word) {
        uint64_t mask = __atomic_load_n(&_waiterMask[word], __ATOMIC_ACQUIRE);
        while (mask != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(mask));
            mask &= mask - 1ULL;
            const int idx = static_cast<int>((word << 6) | bit);
            uint32_t cur = 0;
            if (base != nullptr) {
                const uint32_t off = _accel->getStampOffset(idx);
                if (off != UINT32_MAX) {
                    cur = *reinterpret_cast<volatile uint32_t *>(base + off);
                }
            }
            // Lock-free wakeup for IOAccelEventMachine2::waitForStamp/waitForAnyStamp even while the
            // accelerator lock is held during eviction or pageoff.
            signalStamp(idx, cur);
        }
    }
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
    }
    // Advance orphaned or failed-submit stamps so IOAccelEventMachineFast2::finishEvent cannot loop forever.
    uint32_t lastWritten = 0;
    if (getLastWrittenStamp(stampIndex, &lastWritten)) {
        advanceStampSlotToAtLeast(stampIndex, lastWritten);
        _accel->signalStampsUpdated();
    }
    signalWaitingStamps();
    return nullptr;
}

void NVEventMachine::onHardwareInterrupt(uint32_t engineMask) {
    if (_accel == nullptr) {
        return;
    }
    // Wake waitForStamp/finishEvent waiters lock-free before fence_collector and channel scans.
    signalWaitingStamps();
    if ((engineMask & NVRM_EVENT_MASK_RC_ERROR) != 0U) {
        signalAllStamps();
    }
    _accel->signalStampsUpdated();
    _accel->wakeAllChannels();
    if ((engineMask & NVRM_EVENT_MASK_RC_ERROR) != 0U) {
        _accel->scheduleRcRecovery();
    }
}

void NVEventMachine::writeStamp(int stampIndex, vendevtCommandRec *cmdRec, unsigned int value) {
    // Record target stamp for GPU host semaphore release; never fake CPU completion.
    if (stampIndex >= 0 && static_cast<uint32_t>(stampIndex) < kMaxTrackedStamps) {
        const uint32_t idx = static_cast<uint32_t>(stampIndex);
        if (__atomic_load_n(&_hasWrittenStamp[idx], __ATOMIC_ACQUIRE) == 0) {
            __atomic_store_n(&_lastWrittenStamp[idx], value, __ATOMIC_RELEASE);
            __atomic_store_n(&_hasWrittenStamp[idx], 1U, __ATOMIC_RELEASE);
        } else {
            uint32_t cur = __atomic_load_n(&_lastWrittenStamp[idx], __ATOMIC_ACQUIRE);
            while (static_cast<int32_t>(value - cur) > 0) {
                if (__atomic_compare_exchange_n(
                        &_lastWrittenStamp[idx], &cur, value, false, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
                    break;
                }
            }
        }
    }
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
