//
// NVCommandQueue.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>

#include "NVGeForce/NVCommandQueue.hpp"
#include "NVGeForce/NVAccelerator.hpp"
#include "NVGeForce/NVDisplayAndMemory.hpp"
#include "NVGeForce/NVEventMachine.hpp"

OSDefineMetaClassAndStructors(NVChannel, super)

static constexpr uint32_t kHostMethodNonStallIntr = 0x0020U;
static constexpr uint32_t kHostMethodSemAddrLo    = 0x005CU;

static constexpr uint32_t kSemExecReleaseWfi32 =
    0x1U | (1U << 20); // OPERATION_RELEASE | RELEASE_WFI_EN | PAYLOAD_SIZE_32BIT
static constexpr uint32_t kSemExecAcqCircGeq32 =
    0x3U | (1U << 12); // OPERATION_ACQ_CIRC_GEQ | ACQUIRE_SWITCH_TSG_EN | PAYLOAD_SIZE_32BIT

static constexpr uint32_t kGpEntry1OpcodeSetPbExtBase = 0x4U;

static inline uint32_t makeIncMethodHeader(uint32_t subch, uint32_t byteOffset, uint32_t count) {
    return (0x1U << 29) | ((count & 0x1FFFU) << 16) | ((subch & 0x7U) << 13) | ((byteOffset >> 2) & 0xFFFU);
}

static inline uint32_t makeImmdMethodHeader(uint32_t subch, uint32_t byteOffset, uint32_t immVal) {
    return (0x4U << 29) | ((immVal & 0x1FFFU) << 16) | ((subch & 0x7U) << 13) | ((byteOffset >> 2) & 0xFFFU);
}

NVChannel *NVChannel::withAccelerator(
    NVAccelerator *accel, uint32_t engineType, uint32_t entries,
    NVRMVASpaceHandle *vaspace, uint64_t stampBaseGpuVa)
{
    if (accel == nullptr || accel->getRmAdapter() == nullptr) {
        return nullptr;
    }
    auto *ch = OSTypeAlloc(NVChannel);
    if (ch == nullptr) {
        return nullptr;
    }
    if (!ch->init(accel, static_cast<int>(engineType))) {
        ch->release();
        return nullptr;
    }

    ch->_accel       = accel;
    ch->_stampBaseVa = (stampBaseGpuVa != 0) ? stampBaseGpuVa : accel->getStampBaseGpuVa();
    ch->_ringLock    = IOLockAlloc();
    if (ch->_ringLock == nullptr) {
        ch->release();
        return nullptr;
    }

    NVRMChannelCreateParams params = {};
    params.gpfifoEntries = entries;
    params.engineType    = engineType;
    params.vaspace       = vaspace;

    if (nvrm_kpi_channel_alloc(accel->getRmAdapter(), &params, &ch->_rmChannel, &ch->_chanInfo) != kIOReturnSuccess) {
        ch->release();
        return nullptr;
    }
    return ch;
}

void NVChannel::free() {
    if (_rmChannel != nullptr && _accel != nullptr && _accel->getRmAdapter() != nullptr) {
        nvrm_kpi_channel_free(_accel->getRmAdapter(), _rmChannel);
        _rmChannel = nullptr;
    }
    if (_ringLock != nullptr) {
        IOLockFree(_ringLock);
        _ringLock = nullptr;
    }
    _accel = nullptr;
    super::free();
}

void NVChannel::appendGpfifoLocked(uint64_t gpuVa, uint32_t dwordCount, bool sync) {
    auto *ring = static_cast<volatile uint64_t *>(_chanInfo.gpfifoCpuAddr);
    const uint32_t mask = _chanInfo.gpfifoEntries - 1U;

    if (_chanInfo.extendedBaseSupported != 0) {
        const uint32_t extBase = static_cast<uint32_t>((gpuVa >> 40) & 0x1FFFFULL);
        if (!_extBaseValid || extBase != _extendedBase) {
            // SET_PB_SEGMENT_EXTENDED_BASE: entry0[24:8] = gpuVa[56:40], entry1[7:0] = 0x4, length = 0.
            const uint32_t extLo = (extBase & 0x1FFFFU) << 8;
            const uint32_t extHi = kGpEntry1OpcodeSetPbExtBase;
            ring[_gpPut & mask] = static_cast<uint64_t>(extLo) | (static_cast<uint64_t>(extHi) << 32);
            _gpPut = (_gpPut + 1U) & mask;
            _extendedBase = extBase;
            _extBaseValid = true;
        }
    }

    // GP_ENTRY0: FETCH_UNCONDITIONAL(0) | gpuVa[31:2].
    // GP_ENTRY1: gpuVa[39:32] | LEVEL_MAIN(0<<9) | dwords[30:10] | sync(1<<31).
    const uint32_t lo = static_cast<uint32_t>(gpuVa & 0xFFFFFFFCULL);
    const uint32_t hi = static_cast<uint32_t>((gpuVa >> 32) & 0xFFULL) |
                        ((dwordCount & 0x1FFFFFU) << 10) |
                        (sync ? (1U << 31) : 0U);
    ring[_gpPut & mask] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    _gpPut = (_gpPut + 1U) & mask;
}

IOReturn NVChannel::submitGpfifoEntries(const NVGpfifoWireEntry *entries, uint32_t count) {
    if (entries == nullptr || count == 0 || _rmChannel == nullptr || _chanInfo.gpfifoCpuAddr == nullptr) {
        return kIOReturnBadArgument;
    }
    if (_chanInfo.gpfifoEntries == 0) {
        return kIOReturnNotReady;
    }

    IOLockLock(_ringLock);
    for (uint32_t i = 0; i < count; ++i) {
        const NVGpfifoWireEntry &e = entries[i];
        if (e.gpuVa == 0 || e.dwordCount == 0) {
            continue;
        }
        appendGpfifoLocked(e.gpuVa, e.dwordCount, (e.flags & 1U) != 0);
    }
    nvrm_kpi_channel_kick_doorbell(_accel->getRmAdapter(), _rmChannel, _gpPut);
    IOLockUnlock(_ringLock);
    return kIOReturnSuccess;
}

uint64_t NVChannel::resolveStampGpuVa(int stampIndex) const {
    if (_accel == nullptr || _stampBaseVa == 0) {
        return 0;
    }
    const uint32_t off = _accel->getStampOffset(stampIndex);
    if (off == UINT32_MAX) {
        return 0;
    }
    return _stampBaseVa + static_cast<uint64_t>(off);
}

IOReturn NVChannel::emitBarrierAndStamp(
    const vendevtBarrierRec *barrier, const vendevtCommandRec *stamp)
{
    if (_rmChannel == nullptr || _accel == nullptr ||
        _chanInfo.pushbufCpuAddr == nullptr || _chanInfo.pushbufGpuVa == 0 ||
        _chanInfo.gpfifoCpuAddr == nullptr || _chanInfo.gpfifoEntries == 0) {
        return kIOReturnNotReady;
    }

    const uint32_t barrierCount = (barrier != nullptr && barrier->count <= 8U) ? barrier->count : 0U;
    const bool hasStamp = (stamp != nullptr && stamp->stampIndex >= 0);
    if (barrierCount == 0 && !hasStamp) {
        return kIOReturnSuccess;
    }

    // Each semaphore op uses 6 dwords (header + 5 args); stamp adds 1 dword for NON_STALL_INTERRUPT.
    const uint32_t maxDwords = (barrierCount * 6U) + (hasStamp ? 7U : 0U);
    if (maxDwords == 0 || maxDwords > _chanInfo.pushbufDwords) {
        return kIOReturnBadArgument;
    }

    IOLockLock(_ringLock);
    if (_pbPutDwords + maxDwords > _chanInfo.pushbufDwords) {
        _pbPutDwords = 0;
    }

    const uint32_t startDword = _pbPutDwords;
    uint32_t *pb = _chanInfo.pushbufCpuAddr + startDword;
    uint32_t n   = 0;

    for (uint32_t i = 0; i < barrierCount; ++i) {
        const uint64_t semVa = resolveStampGpuVa(barrier->entries[i].stampIndex);
        if (semVa == 0) {
            continue;
        }
        pb[n++] = makeIncMethodHeader(0, kHostMethodSemAddrLo, 5);
        pb[n++] = static_cast<uint32_t>(semVa & 0xFFFFFFFFULL);
        pb[n++] = static_cast<uint32_t>(semVa >> 32);
        pb[n++] = barrier->entries[i].value;
        pb[n++] = 0U;
        pb[n++] = kSemExecAcqCircGeq32;
    }

    if (hasStamp) {
        const uint64_t semVa = resolveStampGpuVa(stamp->stampIndex);
        if (semVa != 0) {
            pb[n++] = makeIncMethodHeader(0, kHostMethodSemAddrLo, 5);
            pb[n++] = static_cast<uint32_t>(semVa & 0xFFFFFFFFULL);
            pb[n++] = static_cast<uint32_t>(semVa >> 32);
            pb[n++] = stamp->value;
            pb[n++] = 0U;
            pb[n++] = kSemExecReleaseWfi32;
            pb[n++] = makeImmdMethodHeader(0, kHostMethodNonStallIntr, 0U);
        }
    }

    if (n > 0) {
        _pbPutDwords = startDword + n;
        const uint64_t segGpuVa = _chanInfo.pushbufGpuVa + static_cast<uint64_t>(startDword) * sizeof(uint32_t);
        appendGpfifoLocked(segGpuVa, n, true);
        nvrm_kpi_channel_kick_doorbell(_accel->getRmAdapter(), _rmChannel, _gpPut);
    }

    IOLockUnlock(_ringLock);
    return kIOReturnSuccess;
}

void NVChannel::getFirstPendingEvent() {}

IOReturn NVChannel::submitCommands(IOAccelCommandDescriptor *desc) {
    (void)desc;
    vendevtCommandRec stampRec = {};
    stampRec.stampIndex = -1;
    writeStampCommand(nullptr, &stampRec);
    if (stampRec.stampIndex >= 0) {
        return emitBarrierAndStamp(nullptr, &stampRec);
    }
    return kIOReturnSuccess;
}

void NVChannel::restart() {
    if (_ringLock != nullptr) {
        IOLockLock(_ringLock);
        _gpPut        = 0;
        _pbPutDwords  = 0;
        _extBaseValid = false;
        IOLockUnlock(_ringLock);
    }
}

OSDefineMetaClassAndStructors(NVCommandQueue, super)

NVCommandQueue *NVCommandQueue::withAccelerator(NVAccelerator *accel) {
    if (accel == nullptr) {
        return nullptr;
    }
    // IOAcceleratorFamily2 calls init() on the object returned by newCommandQueue().
    auto *q = OSTypeAlloc(NVCommandQueue);
    if (q == nullptr) {
        return nullptr;
    }
    q->_accel = accel;
    return q;
}

void NVCommandQueue::free() {
    OSSafeReleaseNULL(_channel);
    _accel = nullptr;
    super::free();
}

IOReturn NVCommandQueue::commandQueueStart() {
    const IOReturn rc = super::commandQueueStart();
    if (rc != kIOReturnSuccess) {
        return rc;
    }
    if (_channel == nullptr && _accel != nullptr) {
        auto *nvTask = OSDynamicCast(NVTask, getGPUTask());
        NVRMVASpaceHandle *vas = (nvTask != nullptr) ? nvTask->getRmVASpace() : nullptr;
        const uint64_t stampBaseVa = (nvTask != nullptr) ? nvTask->getStampBaseGpuVa() : 0;
        _channel = NVChannel::withAccelerator(_accel, 0, 1024, vas, stampBaseVa);
        if (_channel == nullptr) {
            return kIOReturnNoResources;
        }
    }
    return kIOReturnSuccess;
}

void NVCommandQueue::commandQueueStop() {
    OSSafeReleaseNULL(_channel);
    super::commandQueueStop();
}

void NVCommandQueue::processSegmentKernelCommand(
    IOAccelSegmentResourceList *resourceList,
    const IOAccelKernelCommand *cmdStart,
    const IOAccelKernelCommand *cmdEnd)
{
    if (cmdStart == nullptr || cmdEnd == nullptr || cmdStart >= cmdEnd) {
        return;
    }

    if (cmdStart->type < kNVKernelCmdGpfifoSubmit) {
        super::processSegmentKernelCommand(resourceList, cmdStart, cmdEnd);
        return;
    }

    if (_channel == nullptr) {
        return;
    }

    const uint64_t availBytes = static_cast<uint64_t>(
        reinterpret_cast<const uint8_t *>(cmdEnd) -
        reinterpret_cast<const uint8_t *>(cmdStart));

    if (cmdStart->type == kNVKernelCmdGpfifoSubmit) {
        if (cmdStart->size >= sizeof(NVKernelCmdGpfifoSubmit) && cmdStart->size <= availBytes) {
            const auto *pkt = reinterpret_cast<const NVKernelCmdGpfifoSubmit *>(cmdStart);
            const uint64_t maxEntries = (cmdStart->size - offsetof(NVKernelCmdGpfifoSubmit, entries)) /
                                        sizeof(NVGpfifoWireEntry);
            const uint32_t count = (pkt->entryCount <= maxEntries)
                ? pkt->entryCount
                : static_cast<uint32_t>(maxEntries);
            if (count > 0) {
                _channel->submitGpfifoEntries(pkt->entries, count);
            }
        }
    } else if (cmdStart->type == kNVKernelCmdStampRelease) {
        if (cmdStart->size >= sizeof(NVKernelCmdStampRelease) && cmdStart->size <= availBytes) {
            const auto *pkt = reinterpret_cast<const NVKernelCmdStampRelease *>(cmdStart);
            vendevtCommandRec rec = {};
            rec.stampIndex = pkt->stampIndex;
            rec.value      = pkt->stampValue;
            _channel->emitBarrierAndStamp(nullptr, &rec);
        }
    }
}
