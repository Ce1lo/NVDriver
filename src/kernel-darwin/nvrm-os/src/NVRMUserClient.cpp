//
// NVRMUserClient.cpp
// NVRMOpen
//
// Parallel native Vulkan (Mesa NVK) userspace RMAPI bridge inside NVRMOpen.kext.
// Implements IOKit service "NVRM" + "NVRMUserClient" matching Mesa NVK's
// nvrm_xnu protocol (selectors 0..8, hub mmap tokens, OS events, user page pin)
// while keeping NVGeForce, NVRMOpenKPI, and NVMTLDriver 100% untouched.
//

#include <stdint.h>
#include <string.h>

#include <libkern/libkern.h>
#include <libkern/OSAtomic.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/IOSubMemoryDescriptor.h>
#include <kern/clock.h>
#include <kern/sched_prim.h>
#include <kern/thread.h>
#include <sys/kauth.h>
#include <sys/proc.h>

#include "NVRMOpen/NVRMUserClient.hpp"

extern "C" {
#include <os-interface.h>
#include <nv-ioctl.h>
}

#pragma push_macro("NVRM")
#ifdef NVRM
#undef NVRM
#endif

namespace {

static constexpr uint32_t kMaxClients = 32768U;
static constexpr uint32_t kNonSystemLimit = 28672U; // Reserve 4096 slots for system accounts (uid < 500)
static constexpr uint32_t kPerProcessLimit = 4096U;
static constexpr uint32_t kMaxEscapeBytes = 0x100000U; // 1 MiB
static constexpr uint32_t kMaxBarRanges = 4096U;
static constexpr uint32_t kMaxHubTokens = 4096U;
static constexpr uint64_t kMaxEventWaitUs = 100000ULL; // 100 ms
static constexpr SInt32 kMaxEventSleepers = 256;

static IOLock *gClientsLock = nullptr;
static NVRMUserClient *gClients[kMaxClients] {};

// PM gate: blocks new NVRMUserClient RM calls during adapter suspend/shutdown
// and waits for active calls to drain before RM tears down channels/GSP.
static IOLock *gPmLock = nullptr;
static bool gPmClosed[kNVRMMaxAdapters] {};
static uint32_t gPmActive[kNVRMMaxAdapters] {};

static volatile SInt32 gEventSleepers = 0;

struct MapPendingSlot {
    thread_t thread;
    NVRMUserClient *client;
    nv_alloc_mapping_list_node_t *prevHead;
    nv_alloc_mapping_list_node_t *newNode;
    uint64_t pendingLen;
    bool inVa;
    bool hasLen;
};

static constexpr uint32_t kMaxMapPending = 64U;
static IOLock *gMapPendingLock = nullptr;
static MapPendingSlot gMapPending[kMaxMapPending] {};

static IOLock *ensureLock(IOLock *&slot) {
    IOLock *cur = __atomic_load_n(&slot, __ATOMIC_ACQUIRE);
    if (cur != nullptr) {
        return cur;
    }
    IOLock *cand = IOLockAlloc();
    if (cand == nullptr) {
        return nullptr;
    }
    if (__atomic_compare_exchange_n(&slot, &cur, cand, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        return cand;
    }
    IOLockFree(cand);
    return cur;
}

static bool pmEnterAdapter(NVRMOpenAdapter *adapter, uint32_t *outIdx) {
    if (outIdx != nullptr) {
        *outIdx = kNVRMMaxAdapters;
    }
    if (adapter == nullptr || adapter->info.gpuIndex >= kNVRMMaxAdapters) {
        return false;
    }
    IOLock *lock = ensureLock(gPmLock);
    if (lock == nullptr) {
        return false;
    }
    const uint32_t idx = adapter->info.gpuIndex;
    NVScopedLock guard(lock);
    if (gPmClosed[idx] ||
        !adapter->rmAdapterInit ||
        adapter->stopping ||
        __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&adapter->nv.is_shutdown, __ATOMIC_ACQUIRE) != NV_FALSE) {
        return false;
    }
    ++gPmActive[idx];
    if (outIdx != nullptr) {
        *outIdx = idx;
    }
    return true;
}

static void pmExitAdapter(uint32_t idx) {
    if (idx >= kNVRMMaxAdapters) {
        return;
    }
    IOLock *lock = __atomic_load_n(&gPmLock, __ATOMIC_ACQUIRE);
    if (lock == nullptr) {
        return;
    }
    NVScopedLock guard(lock);
    if (gPmActive[idx] > 0 && --gPmActive[idx] == 0 && gPmClosed[idx]) {
        IOLockWakeup(lock, &gPmActive[idx], false);
    }
}

static MapPendingSlot *findOrAllocPendingLocked(thread_t thr, bool create) {
    MapPendingSlot *freeSlot = nullptr;
    for (uint32_t i = 0; i < kMaxMapPending; ++i) {
        if (gMapPending[i].thread == thr) {
            return &gMapPending[i];
        }
        if (freeSlot == nullptr && gMapPending[i].thread == THREAD_NULL) {
            freeSlot = &gMapPending[i];
        }
    }
    if (create && freeSlot != nullptr) {
        memset(freeSlot, 0, sizeof(*freeSlot));
        freeSlot->thread = thr;
        return freeSlot;
    }
    return nullptr;
}

static void clearMapPendingForThread() {
    IOLock *lock = __atomic_load_n(&gMapPendingLock, __ATOMIC_ACQUIRE);
    if (lock == nullptr) {
        return;
    }
    NVRMUserClient *dropClient = nullptr;
    const thread_t thr = current_thread();
    {
        NVScopedLock guard(lock);
        if (MapPendingSlot *slot = findOrAllocPendingLocked(thr, false)) {
            dropClient = slot->client;
            memset(slot, 0, sizeof(*slot));
        }
    }
    OSSafeReleaseNULL(dropClient);
}

static NVRMUserClient *clientFromNvfp(nv_file_private_t *nvfp) {
    if (nvfp == nullptr) {
        return nullptr;
    }
    auto *wrap = reinterpret_cast<NVRMFilePrivateWrap *>(nvfp);
    if (wrap->magic != NVRMUserClient::kMagic || wrap->owner == nullptr) {
        return nullptr;
    }
    return wrap->owner;
}

static void freeSingleMapNode(nv_alloc_mapping_list_node_t *node) {
    if (node == nullptr) {
        return;
    }
    if (node->context.memArea.pRanges != nullptr) {
        os_free_mem(node->context.memArea.pRanges);
        node->context.memArea.pRanges = nullptr;
    }
    os_free_mem(node);
}

static IOExternalMethodDispatch sMethods[9] = {
    // 0: sGo (adapter bringup no-op; NVRMOpen already brings up GSP-RM)
    {nullptr, 1, 0, 0, 0},
    // 1: sEsc (RM escape / ioctl)
    {nullptr, 1, kIOUCVariableStructureSize, 0, kIOUCVariableStructureSize},
    // 2: sGetFd
    {nullptr, 0, 0, 1, 0},
    // 3: sBindFd
    {nullptr, 1, 0, 0, 0},
    // 4: sRetired
    {nullptr, 0, 0, 0, 0},
    // 5: sRetired
    {nullptr, 0, 0, 0, 0},
    // 6: sWaitEvent (lastSeenSeq, timeoutUs -> curSeq)
    {nullptr, 2, 0, 1, 0},
    // 7: sCaps (-> 1: hub token mmap + sForgetToken supported)
    {nullptr, 0, 0, 1, 0},
    // 8: sForgetToken (token)
    {nullptr, 1, 0, 0, 0},
};

} // namespace

// ============================================================================
// NVRM (child IOService published by NVRMOpen for Mesa NVK userspace)
// ============================================================================

OSDefineMetaClassAndStructors(NVRM, IOService);

NVRM *NVRM::withAdapter(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr) {
        return nullptr;
    }
    auto *svc = OSTypeAlloc(NVRM);
    if (svc == nullptr) {
        return nullptr;
    }
    if (!svc->init()) {
        svc->release();
        return nullptr;
    }
    svc->_adapter = adapter;
    svc->_stopped = 0;
    return svc;
}

bool NVRM::isActive() const {
    return _adapter != nullptr &&
           __atomic_load_n(&_stopped, __ATOMIC_ACQUIRE) == 0 &&
           _adapter->rmAdapterInit &&
           !_adapter->stopping &&
           __atomic_load_n(&_adapter->nv.is_shutdown, __ATOMIC_ACQUIRE) == NV_FALSE;
}

void NVRM::markStopping() { __atomic_store_n(&_stopped, 1, __ATOMIC_RELEASE); }

bool NVRM::start(IOService *provider) {
    if (!super::start(provider)) {
        return false;
    }
    if (_adapter == nullptr) {
        return false;
    }
    setName("NVRM");
    setProperty("IOUserClientClass", "NVRMUserClient");
    setProperty("NVRMBridgeVersion", 1ULL, 32);
    setProperty("NVRMGpuIndex", static_cast<uint64_t>(_adapter->info.gpuIndex), 32);
    setProperty("NVRMChipName", _adapter->info.chipName);
    return true;
}

void NVRM::stop(IOService *provider) {
    markStopping();
    super::stop(provider);
}

IOReturn NVRM::newUserClient(
    task_t owningTask, void *securityID, UInt32 type, OSDictionary *properties, IOUserClient **handler) {
    if (handler == nullptr) {
        return kIOReturnBadArgument;
    }
    *handler = nullptr;
    if (!isActive() || type > 1U) {
        return type > 1U ? kIOReturnBadArgument : kIOReturnNotReady;
    }
    auto *uc = OSTypeAlloc(NVRMUserClient);
    if (uc == nullptr) {
        return kIOReturnNoMemory;
    }
    if (!uc->initWithTask(owningTask, securityID, type, properties)) {
        uc->release();
        return kIOReturnNoResources;
    }
    if (!uc->attach(this)) {
        uc->release();
        return kIOReturnError;
    }
    if (!uc->start(this)) {
        uc->detach(this);
        uc->release();
        return kIOReturnNotReady;
    }
    *handler = uc;
    return kIOReturnSuccess;
}

// ============================================================================
// NVRMUserClient
// ============================================================================

OSDefineMetaClassAndStructors(NVRMUserClient, IOUserClient);

bool NVRMUserClient::initWithTask(task_t owningTask, void *securityID, UInt32 type, OSDictionary *properties) {
    if (type > 1U) {
        return false;
    }
    if (!super::initWithTask(owningTask, securityID, type, properties)) {
        return false;
    }
    _owningTask = owningTask;
    _isCtl = (type == 0U);
    _ioLock = IOLockAlloc();
    _mapLock = IOLockAlloc();
    if (_ioLock == nullptr || _mapLock == nullptr) {
        return false;
    }

    memset(&_fpWrap, 0, sizeof(_fpWrap));
    _fpWrap.magic = kMagic;
    _fpWrap.owner = this;

    IOLock *clientsLock = ensureLock(gClientsLock);
    if (clientsLock == nullptr) {
        return false;
    }

    const int32_t curPid = proc_selfpid();
    const uid_t curUid = kauth_getuid();
    int32_t chosenSlot = -1;
    uint32_t totalInUse = 0;
    uint32_t procCount = 0;
    bool refused = false;

    {
        NVScopedLock guard(clientsLock);
        for (uint32_t i = 0; i < kMaxClients; ++i) {
            if (gClients[i] != nullptr) {
                ++totalInUse;
                if (gClients[i]->_pid == curPid) {
                    ++procCount;
                }
            } else if (chosenSlot < 0) {
                chosenSlot = static_cast<int32_t>(i);
            }
        }
        const bool reservedExceeded = (curUid >= 500U && totalInUse >= kNonSystemLimit);
        if (chosenSlot < 0 || procCount >= kPerProcessLimit || reservedExceeded) {
            refused = true;
        } else {
            _clientId = chosenSlot;
            _pid = curPid;
            gClients[chosenSlot] = this;
        }
    }

    if (refused) {
        NVRM_LOG("NVRMUserClient refused for pid %d (proc=%u total=%u/%u)",
                 curPid,
                 procCount,
                 totalInUse,
                 kMaxClients);
        return false;
    }

    return true;
}

bool NVRMUserClient::start(IOService *provider) {
    auto *nvrm = OSDynamicCast(NVRM, provider);
    if (nvrm == nullptr || !nvrm->isActive()) {
        return false;
    }
    if (!super::start(provider)) {
        return false;
    }
    _provider = nvrm;
    _adapter = nvrm->adapter();
    return true;
}

void NVRMUserClient::stop(IOService *provider) { super::stop(provider); }

void NVRMUserClient::freeMapListLocked() {
    while (_mapList != nullptr) {
        nv_alloc_mapping_list_node_t *node = _mapList;
        _mapList = node->pNext;
        node->pNext = nullptr;
        node->pPrev = nullptr;
        freeSingleMapNode(node);
    }
    _validatedNode = nullptr;
    _validatedLen = 0;
    ++_mapGen;
}

void NVRMUserClient::freeTokensLocked() {
    if (_tokens != nullptr) {
        for (uint32_t i = 0; i < _tokenCount; ++i) {
            OSSafeReleaseNULL(_tokens[i].memory);
        }
        IOFree(_tokens, static_cast<size_t>(_tokenCap) * sizeof(NVRMHubTokenEntry));
        _tokens = nullptr;
        _tokenCount = 0;
        _tokenCap = 0;
    }
}

IOReturn NVRMUserClient::clientClose() {
    if (!OSCompareAndSwap(0, 1, &_closing)) {
        terminate();
        return kIOReturnSuccess;
    }

    NVScopedLock ioGuard(_ioLock);

    // Unpublish from lookup table before RM cleanup.
    if (IOLock *clientsLock = __atomic_load_n(&gClientsLock, __ATOMIC_ACQUIRE)) {
        if (_clientId >= 0 && static_cast<uint32_t>(_clientId) < kMaxClients) {
            NVScopedLock guard(clientsLock);
            if (gClients[_clientId] == this) {
                gClients[_clientId] = nullptr;
            }
        }
    }

    // Wake any waiters on _eventSeq so exiting threads unblock immediately.
    OSIncrementAtomic(&_eventSeq);
    thread_wakeup_prim(const_cast<SInt32 *>(&_eventSeq), FALSE, THREAD_AWAKENED);

    if (_adapter != nullptr) {
        uint32_t pmIdx = kNVRMMaxAdapters;
        if (pmEnterAdapter(_adapter, &pmIdx)) {
            nv_state_t *nv = nvState();
            if (nv != nullptr) {
                rm_cleanup_file_private(nullptr, nv, &_fpWrap.nvfp);
            }
            pmExitAdapter(pmIdx);
        }
    }

    {
        NVScopedLock mapGuard(_mapLock);
        freeMapListLocked();
        freeTokensLocked();
    }

    ioGuard.unlock();
    terminate();
    return kIOReturnSuccess;
}

void NVRMUserClient::free() {
    // Safety net if initWithTask failed before clientClose ran.
    if (IOLock *clientsLock = __atomic_load_n(&gClientsLock, __ATOMIC_ACQUIRE)) {
        if (_clientId >= 0 && static_cast<uint32_t>(_clientId) < kMaxClients) {
            NVScopedLock guard(clientsLock);
            if (gClients[_clientId] == this) {
                gClients[_clientId] = nullptr;
            }
        }
    }

    if (_mapLock != nullptr) {
        NVScopedLock mapGuard(_mapLock);
        freeMapListLocked();
        freeTokensLocked();
    }

    _fpWrap.magic = 0;
    _fpWrap.owner = nullptr;

    if (_mapLock != nullptr) {
        IOLockFree(_mapLock);
        _mapLock = nullptr;
    }
    if (_ioLock != nullptr) {
        IOLockFree(_ioLock);
        _ioLock = nullptr;
    }
    _provider = nullptr;
    _adapter = nullptr;
    super::free();
}

nv_state_t *NVRMUserClient::nvState() const {
    if (_isCtl) {
        return NVRMOpenRegistry::getControlState();
    }
    return (_adapter != nullptr) ? &_adapter->nv : nullptr;
}

bool NVRMUserClient::isGpuBarRange(uint64_t addr, uint64_t len) const {
    if (_adapter == nullptr || len == 0) {
        return false;
    }
    const uint64_t end = addr + len;
    if (end < addr) {
        return false;
    }
    for (uint32_t i = 0; i < NV_GPU_NUM_BARS; ++i) {
        const nv_aperture_t &bar = _adapter->nv.bars[i];
        if (bar.size == 0 || bar.cpu_address == 0) {
            continue;
        }
        const uint64_t barEnd = bar.cpu_address + bar.size;
        if (barEnd >= bar.cpu_address && addr >= bar.cpu_address && end <= barEnd) {
            return true;
        }
    }
    return false;
}

IOReturn NVRMUserClient::externalMethod(uint32_t selector,
                                        IOExternalMethodArguments *arguments,
                                        IOExternalMethodDispatch *dispatch,
                                        OSObject *target,
                                        void *reference) {
    static const IOExternalMethodAction kActions[9] = {
        &NVRMUserClient::sGo,
        &NVRMUserClient::sEsc,
        &NVRMUserClient::sGetFd,
        &NVRMUserClient::sBindFd,
        &NVRMUserClient::sRetired,
        &NVRMUserClient::sRetired,
        &NVRMUserClient::sWaitEvent,
        &NVRMUserClient::sCaps,
        &NVRMUserClient::sForgetToken,
    };
    if (selector >= 9U) {
        return kIOReturnBadArgument;
    }
    IOExternalMethodDispatch localDispatch = sMethods[selector];
    localDispatch.function = kActions[selector];
    return super::externalMethod(selector, arguments, &localDispatch, this, reference);
}

IOReturn NVRMUserClient::sGo(OSObject *target, void *, IOExternalMethodArguments *) {
    auto *self = OSDynamicCast(NVRMUserClient, target);
    if (self == nullptr || self->_adapter == nullptr) {
        return kIOReturnNotOpen;
    }
    return self->_adapter->rmAdapterInit ? kIOReturnSuccess : kIOReturnNotReady;
}

IOReturn NVRMUserClient::sGetFd(OSObject *target, void *, IOExternalMethodArguments *args) {
    auto *self = OSDynamicCast(NVRMUserClient, target);
    if (self == nullptr || args == nullptr || args->scalarOutput == nullptr) {
        return kIOReturnNotOpen;
    }
    args->scalarOutput[0] = static_cast<uint64_t>(static_cast<int64_t>(self->_clientId));
    return kIOReturnSuccess;
}

IOReturn NVRMUserClient::sBindFd(OSObject *target, void *, IOExternalMethodArguments *args) {
    auto *self = OSDynamicCast(NVRMUserClient, target);
    if (self == nullptr || args == nullptr || args->scalarInput == nullptr) {
        return kIOReturnNotOpen;
    }
    const uint64_t raw = args->scalarInput[0];
    const int32_t fd32 = static_cast<int32_t>(raw);
    if (static_cast<uint64_t>(static_cast<int64_t>(fd32)) != raw) {
        return kIOReturnBadArgument;
    }
    NVScopedLock ioGuard(self->_ioLock);
    self->_boundFd = fd32;
    self->_hasBoundFd = true;
    if (fd32 >= 0) {
        NVScopedLock mapGuard(self->_mapLock);
        if (self->_mapList != nullptr) {
            self->freeMapListLocked();
        }
    }
    return kIOReturnSuccess;
}

IOReturn NVRMUserClient::sRetired(OSObject *, void *, IOExternalMethodArguments *) { return kIOReturnUnsupported; }

IOReturn NVRMUserClient::sCaps(OSObject *target, void *, IOExternalMethodArguments *args) {
    auto *self = OSDynamicCast(NVRMUserClient, target);
    if (self == nullptr || args == nullptr || args->scalarOutput == nullptr) {
        return kIOReturnNotOpen;
    }
    // Bit 0: hub token mmap (negative memoryType tokens) + selector 8 (sForgetToken)
    args->scalarOutput[0] = 1ULL;
    return kIOReturnSuccess;
}

IOReturn NVRMUserClient::sForgetToken(OSObject *target, void *, IOExternalMethodArguments *args) {
    auto *self = OSDynamicCast(NVRMUserClient, target);
    if (self == nullptr || args == nullptr || args->scalarInput == nullptr) {
        return kIOReturnNotOpen;
    }
    const uint64_t raw = args->scalarInput[0];
    if ((raw >> 32) != 0 || static_cast<int32_t>(raw) >= 0) {
        return kIOReturnBadArgument;
    }
    const uint32_t token = static_cast<uint32_t>(raw);

    NVScopedLock ioGuard(self->_ioLock);
    IOMemoryDescriptor *dropMd = nullptr;
    NVRMHubTokenEntry *dropArr = nullptr;
    uint32_t dropCap = 0;

    {
        NVScopedLock mapGuard(self->_mapLock);
        for (uint32_t i = 0; i < self->_tokenCount; ++i) {
            if (self->_tokens[i].token == token) {
                dropMd = self->_tokens[i].memory;
                --self->_tokenCount;
                self->_tokens[i] = self->_tokens[self->_tokenCount];
                if (self->_tokenCount == 0 && self->_tokenCap > 8U) {
                    dropArr = self->_tokens;
                    dropCap = self->_tokenCap;
                    self->_tokens = nullptr;
                    self->_tokenCap = 0;
                }
                break;
            }
        }
    }

    OSSafeReleaseNULL(dropMd);
    if (dropArr != nullptr) {
        IOFree(dropArr, static_cast<size_t>(dropCap) * sizeof(NVRMHubTokenEntry));
    }
    return kIOReturnSuccess;
}

IOReturn NVRMUserClient::sWaitEvent(OSObject *target, void *, IOExternalMethodArguments *args) {
    auto *self = OSDynamicCast(NVRMUserClient, target);
    if (self == nullptr || args == nullptr || args->scalarInput == nullptr || args->scalarOutput == nullptr) {
        return kIOReturnNotOpen;
    }
    const uint32_t lastSeen = static_cast<uint32_t>(args->scalarInput[0]);
    const uint64_t reqUs = args->scalarInput[1];
    const uint32_t timeoutUs =
        static_cast<uint32_t>((reqUs > kMaxEventWaitUs) ? kMaxEventWaitUs : reqUs);

    if (timeoutUs > 0 &&
        !self->isClosing() &&
        static_cast<uint32_t>(__atomic_load_n(&self->_eventSeq, __ATOMIC_ACQUIRE)) == lastSeen) {
        if (OSIncrementAtomic(&gEventSleepers) < kMaxEventSleepers) {
            assert_wait_timeout(const_cast<SInt32 *>(&self->_eventSeq),
                                THREAD_ABORTSAFE,
                                timeoutUs,
                                NSEC_PER_USEC);
            if (self->isClosing() ||
                static_cast<uint32_t>(__atomic_load_n(&self->_eventSeq, __ATOMIC_ACQUIRE)) != lastSeen) {
                thread_wakeup_prim(const_cast<SInt32 *>(&self->_eventSeq), FALSE, THREAD_AWAKENED);
            }
            thread_block(THREAD_CONTINUE_NULL);
        }
        OSDecrementAtomic(&gEventSleepers);
    }

    args->scalarOutput[0] =
        static_cast<uint64_t>(static_cast<uint32_t>(__atomic_load_n(&self->_eventSeq, __ATOMIC_ACQUIRE)));
    return kIOReturnSuccess;
}

IOReturn NVRMUserClient::sEsc(OSObject *target, void *, IOExternalMethodArguments *args) {
    auto *self = OSDynamicCast(NVRMUserClient, target);
    if (self == nullptr || self->_adapter == nullptr || args == nullptr || args->scalarInput == nullptr) {
        return kIOReturnNotOpen;
    }

    const uint32_t cmd = static_cast<uint32_t>(args->scalarInput[0]);
    uint64_t size64 = 0;
    if (args->structureInputDescriptor != nullptr) {
        size64 = args->structureInputDescriptor->getLength();
    } else {
        size64 = args->structureInputSize;
    }
    if (size64 == 0 || size64 > kMaxEscapeBytes) {
        return kIOReturnBadArgument;
    }
    if (args->structureInputDescriptor == nullptr && args->structureInput == nullptr) {
        return kIOReturnBadArgument;
    }

    const uint32_t size = static_cast<uint32_t>(size64);
    void *buf = IOMallocZero(size);
    if (buf == nullptr) {
        return kIOReturnNoMemory;
    }

    IOReturn ret = kIOReturnSuccess;
    if (args->structureInputDescriptor != nullptr) {
        IOMemoryDescriptor *inMd = args->structureInputDescriptor;
        if (inMd->prepare(kIODirectionOut) != kIOReturnSuccess) {
            IOFree(buf, size);
            return kIOReturnVMError;
        }
        const IOByteCount got = inMd->readBytes(0, buf, size);
        inMd->complete(kIODirectionOut);
        if (got != size) {
            IOFree(buf, size);
            return kIOReturnUnderrun;
        }
    } else {
        memcpy(buf, args->structureInput, size);
    }

    ret = self->handleEscape(cmd, buf, size);

    if (args->structureOutputDescriptor != nullptr) {
        IOMemoryDescriptor *outMd = args->structureOutputDescriptor;
        if (outMd->prepare(kIODirectionIn) == kIOReturnSuccess) {
            const uint64_t outLen = outMd->getLength();
            const uint64_t copyLen = (outLen < size) ? outLen : size;
            const IOByteCount wrote = outMd->writeBytes(0, buf, copyLen);
            outMd->complete(kIODirectionIn);
            if (wrote != copyLen && ret == kIOReturnSuccess) {
                ret = kIOReturnUnderrun;
            }
        }
    } else if (args->structureOutput != nullptr && args->structureOutputSize >= size) {
        memcpy(args->structureOutput, buf, size);
        args->structureOutputSize = size;
    }

    IOFree(buf, size);
    return ret;
}

IOReturn NVRMUserClient::handleEscape(uint32_t cmd, void *buf, uint32_t size) {
    if (isClosing()) {
        return kIOReturnNotOpen;
    }

    NVScopedLock ioGuard(_ioLock);
    clearMapPendingForThread();

    if (_adapter == nullptr || !_adapter->rmAdapterInit || isClosing()) {
        return kIOReturnNotReady;
    }

    uint32_t pmIdx = kNVRMMaxAdapters;
    if (!pmEnterAdapter(_adapter, &pmIdx)) {
        return kIOReturnNotReady;
    }

    IOReturn ret = kIOReturnSuccess;

    if (cmd == 0xE2U || cmd == 0xE3U) {
        // Private surface-share escapes are not needed on NVDriver
        // (presentation uses clean IOSurface host-page import via VK_EXT_external_memory_host).
        ret = kIOReturnUnsupported;
    } else if (cmd == NV_ESC_CHECK_VERSION_STR) {
        if (!_isCtl) {
            ret = kIOReturnBadArgument;
        } else {
            const NV_STATUS st = rm_perform_version_check(nullptr, buf, size);
            ret = (st == NV_OK) ? kIOReturnSuccess : kIOReturnBadArgument;
        }
    } else if (cmd == NV_ESC_CARD_INFO) {
        if (!_isCtl || size < sizeof(nv_ioctl_card_info_t)) {
            ret = kIOReturnBadArgument;
        } else {
            memset(buf, 0, size);
            auto *ci = static_cast<nv_ioctl_card_info_t *>(buf);
            const uid_t uid = kauth_getuid();
            const bool privileged = (uid == 0U || uid == 88U);
            const uint32_t maxSlots = size / static_cast<uint32_t>(sizeof(nv_ioctl_card_info_t));
            uint32_t outIdx = 0;

            for (uint32_t i = 0; i < kNVRMMaxAdapters && outIdx < maxSlots; ++i) {
                NVRMOpenAdapter *a = NVRMOpenRegistry::findByIndex(i);
                if (a == nullptr || !a->rmAdapterInit) {
                    continue;
                }
                nv_ioctl_card_info_t &dst = ci[outIdx++];
                dst.valid = NV_TRUE;
                dst.pci_info = a->nv.pci_info;
                dst.gpu_id = a->nv.gpu_id;
                dst.interrupt_line = static_cast<NvU16>(a->nv.interrupt_line);
                if (privileged) {
                    dst.reg_address = a->nv.bars[NV_GPU_BAR_INDEX_REGS].cpu_address;
                    dst.reg_size = a->nv.bars[NV_GPU_BAR_INDEX_REGS].size;
                    dst.fb_address = a->nv.bars[NV_GPU_BAR_INDEX_FB].cpu_address;
                    dst.fb_size = a->nv.bars[NV_GPU_BAR_INDEX_FB].size;
                }
                dst.minor_number = a->info.gpuIndex;
            }
            ret = kIOReturnSuccess;
        }
    } else {
        nv_state_t *nv = nvState();
        if (nv == nullptr) {
            ret = kIOReturnNotReady;
        } else {
            const NV_STATUS st = rm_ioctl(nullptr, nv, &_fpWrap.nvfp, cmd, buf, size);
            if (st != NV_OK) {
                NVRM_DBG("NVRMUserClient esc 0x%x size %u -> RM status 0x%x", cmd, size, st);
                ret = kIOReturnError;
            }
        }
    }

    pmExitAdapter(pmIdx);
    clearMapPendingForThread();
    return ret;
}

IOReturn NVRMUserClient::clientMemoryForType(UInt32 type, IOOptionBits *options, IOMemoryDescriptor **memory) {
    if (options == nullptr || memory == nullptr) {
        return kIOReturnBadArgument;
    }
    *memory = nullptr;
    if (isClosing() || _adapter == nullptr) {
        return kIOReturnNotOpen;
    }

    NVScopedLock ioGuard(_ioLock);
    const bool isToken = (static_cast<int32_t>(type) < 0);

    // 1. Hub token cache hit path (re-mapping an existing token).
    if (isToken) {
        NVScopedLock mapGuard(_mapLock);
        for (uint32_t i = 0; i < _tokenCount; ++i) {
            if (_tokens[i].token == type && _tokens[i].memory != nullptr) {
                IOMemoryDescriptor *hit = _tokens[i].memory;
                hit->retain();
                *options |= _tokens[i].options;
                *memory = hit;
                return kIOReturnSuccess;
            }
        }
    }

    // 2. Snapshot current head mapping context under _mapLock.
    nv_alloc_mapping_list_node_t *node = nullptr;
    void *allocPriv = nullptr;
    uint64_t pageIndex = 0;
    uint64_t validatedLen = 0;
    uint64_t snapGen = 0;
    uint64_t numRanges = 0;
    uint32_t prot = 0;
    uint32_t caching = 0;
    MemoryRange *rangesCopy = nullptr;

    {
        NVScopedLock mapGuard(_mapLock);
        node = _mapList;
        if (node == nullptr || !node->context.valid) {
            NVRM_LOG("NVRMUserClient: map on fd %d with no mapping context", _clientId);
            return kIOReturnBadArgument;
        }
        allocPriv = node->context.alloc;
        pageIndex = node->context.page_index;
        prot = node->context.prot;
        caching = node->context.caching;
        validatedLen = (_validatedNode == node) ? _validatedLen : 0;
        snapGen = _mapGen;

        if (!_isCtl) {
            numRanges = node->context.memArea.numRanges;
            if (numRanges == 0 || numRanges > kMaxBarRanges || node->context.memArea.pRanges == nullptr) {
                return kIOReturnBadArgument;
            }
            const size_t copyBytes = static_cast<size_t>(numRanges) * sizeof(MemoryRange);
            rangesCopy = static_cast<MemoryRange *>(IOMalloc(copyBytes));
            if (rangesCopy == nullptr) {
                return kIOReturnNoMemory;
            }
            memcpy(rangesCopy, node->context.memArea.pRanges, copyBytes);
        }
    }

    // 3. Build IOMemoryDescriptor outside _mapLock.
    IOMemoryDescriptor *outMd = nullptr;
    IOReturn ret = kIOReturnSuccess;

    if (_isCtl) {
        uint64_t allocTotalBytes = 0;
        uint32_t allocCacheType = caching;
        IOMemoryDescriptor *baseMd =
            NVRMOpenRegistry::lookupDmaAllocMemory(allocPriv, &allocTotalBytes, &allocCacheType);
        if (baseMd == nullptr) {
            return kIOReturnBadArgument;
        }
        const uint64_t byteOffset = pageIndex << os_page_shift;
        if (byteOffset >= allocTotalBytes) {
            baseMd->release();
            return kIOReturnBadArgument;
        }
        if (validatedLen == 0) {
            baseMd->release();
            NVRM_LOG("NVRMUserClient: map on ctl fd %d refused (no validated length)", _clientId);
            return kIOReturnNotPrivileged;
        }
        const uint64_t avail = allocTotalBytes - byteOffset;
        uint64_t mapLen = (validatedLen + (os_page_size - 1ULL)) & ~(os_page_size - 1ULL);
        if (mapLen == 0 || mapLen > avail) {
            mapLen = avail;
        }
        outMd = IOSubMemoryDescriptor::withSubRange(baseMd, byteOffset, mapLen, kIODirectionInOut);
        baseMd->release();
        caching = allocCacheType;
        if (outMd == nullptr) {
            return kIOReturnNoMemory;
        }
    } else {
        // Strict BAR0/BAR1/BAR2 physical address gate; if single-range falls outside BARs,
        // allow mapping ONLY if it strictly matches a live RM sysmem DMA allocation.
        if (numRanges == 1U && !isGpuBarRange(rangesCopy[0].start, rangesCopy[0].size)) {
            const uint64_t r0Start = rangesCopy[0].start;
            const uint64_t r0Size = rangesCopy[0].size;
            uint32_t ramCache = caching;
            outMd = NVRMOpenRegistry::lookupDmaAllocSubMemoryByPhys(r0Start, r0Size, &ramCache);
            IOFree(rangesCopy, static_cast<size_t>(numRanges) * sizeof(MemoryRange));
            if (outMd == nullptr) {
                NVRM_LOG("NVRMUserClient: refused non-BAR/non-RM physical map 0x%llx+0x%llx (pid %d)",
                         r0Start,
                         r0Size,
                         _pid);
                return kIOReturnNotPrivileged;
            }
            caching = ramCache;
        } else {
            for (uint64_t i = 0; i < numRanges; ++i) {
                if (!isGpuBarRange(rangesCopy[i].start, rangesCopy[i].size)) {
                    NVRM_LOG("NVRMUserClient: refused non-BAR physical map 0x%llx+0x%llx (pid %d)",
                             rangesCopy[i].start,
                             rangesCopy[i].size,
                             _pid);
                    IOFree(rangesCopy, static_cast<size_t>(numRanges) * sizeof(MemoryRange));
                    return kIOReturnNotPrivileged;
                }
            }
            if (numRanges == 1U) {
                outMd = IOMemoryDescriptor::withPhysicalAddress(
                    static_cast<IOPhysicalAddress>(rangesCopy[0].start),
                    static_cast<IOByteCount>(rangesCopy[0].size),
                    kIODirectionInOut);
            } else {
                const size_t prBytes = static_cast<size_t>(numRanges) * sizeof(IOPhysicalRange);
                auto *physRanges = static_cast<IOPhysicalRange *>(IOMalloc(prBytes));
                if (physRanges != nullptr) {
                    for (uint64_t i = 0; i < numRanges; ++i) {
                        physRanges[i].address = static_cast<IOPhysicalAddress>(rangesCopy[i].start);
                        physRanges[i].length = static_cast<IOByteCount>(rangesCopy[i].size);
                    }
                    outMd = IOMemoryDescriptor::withOptions(physRanges,
                                                            static_cast<UInt32>(numRanges),
                                                            0,
                                                            TASK_NULL,
                                                            kIOMemoryTypePhysical64 | kIODirectionInOut,
                                                            nullptr);
                    IOFree(physRanges, prBytes);
                }
            }
            IOFree(rangesCopy, static_cast<size_t>(numRanges) * sizeof(MemoryRange));
            if (outMd == nullptr) {
                return kIOReturnNoMemory;
            }
        }
    }

    // 4. Compute cache & protection option bits.
    IOOptionBits optBits = 0;
    if (caching == NV_MEMORY_UNCACHED) {
        optBits |= kIOMapInhibitCache;
    } else if (caching == NV_MEMORY_WRITECOMBINED) {
        optBits |= kIOMapWriteCombineCache;
    }
    if ((prot & NV_PROTECT_WRITEABLE) == 0U) {
        optBits |= kIOMapReadOnly;
    }

    // 5. Commit: one-shot or hub token table.
    if (!isToken) {
        *options |= optBits;
        *memory = outMd;
        return kIOReturnSuccess;
    }

    nv_alloc_mapping_list_node_t *poppedNode = nullptr;
    {
        NVScopedLock mapGuard(_mapLock);
        if (_mapList != node || _mapGen != snapGen) {
            ret = kIOReturnAborted; // 0xe00002d5 (matches nvrm_xnu hub retry logic)
        } else if (_tokenCount >= kMaxHubTokens) {
            ret = kIOReturnNoSpace; // 0xe00002be (matches nvrm_xnu token table full)
        } else {
            if (_tokenCount >= _tokenCap) {
                uint32_t newCap = (_tokenCap == 0U) ? 8U : (_tokenCap * 2U);
                if (newCap > kMaxHubTokens) {
                    newCap = kMaxHubTokens;
                }
                auto *newArr = static_cast<NVRMHubTokenEntry *>(
                    IOMalloc(static_cast<size_t>(newCap) * sizeof(NVRMHubTokenEntry)));
                if (newArr == nullptr) {
                    ret = kIOReturnNoMemory;
                } else {
                    if (_tokens != nullptr) {
                        memcpy(newArr, _tokens, static_cast<size_t>(_tokenCount) * sizeof(NVRMHubTokenEntry));
                        IOFree(_tokens, static_cast<size_t>(_tokenCap) * sizeof(NVRMHubTokenEntry));
                    }
                    _tokens = newArr;
                    _tokenCap = newCap;
                }
            }
            if (ret == kIOReturnSuccess) {
                // Pop head node and store token -> (optBits, retained outMd).
                poppedNode = _mapList;
                _mapList = poppedNode->pNext;
                if (_mapList != nullptr) {
                    _mapList->pPrev = nullptr;
                }
                poppedNode->pNext = nullptr;
                poppedNode->pPrev = nullptr;
                _validatedNode = nullptr;
                _validatedLen = 0;
                ++_mapGen;

                outMd->retain();
                _tokens[_tokenCount].token = type;
                _tokens[_tokenCount].options = static_cast<uint32_t>(optBits);
                _tokens[_tokenCount].memory = outMd;
                ++_tokenCount;
            }
        }
    }

    if (poppedNode != nullptr) {
        freeSingleMapNode(poppedNode);
    }

    if (ret != kIOReturnSuccess) {
        outMd->release();
        return ret;
    }

    *options |= optBits;
    *memory = outMd;
    return kIOReturnSuccess;
}

nv_alloc_mapping_list_node_t **NVRMUserClient::acquireFileVa(bool write) {
    if (_mapLock == nullptr) {
        return nullptr;
    }
    IOLockLock(_mapLock);
    if (write) {
        if (IOLock *pLock = ensureLock(gMapPendingLock)) {
            NVRMUserClient *dropOld = nullptr;
            const thread_t thr = current_thread();
            {
                NVScopedLock guard(pLock);
                if (MapPendingSlot *slot = findOrAllocPendingLocked(thr, true)) {
                    if (slot->client != this) {
                        dropOld = slot->client;
                        retain();
                        slot->client = this;
                    }
                    slot->prevHead = _mapList;
                    slot->newNode = nullptr;
                    slot->inVa = true;
                }
            }
            OSSafeReleaseNULL(dropOld);
        }
    }
    return &_mapList;
}

void NVRMUserClient::releaseFileVa(bool write) {
    if (_mapLock == nullptr) {
        return;
    }
    if (write) {
        if (IOLock *pLock = __atomic_load_n(&gMapPendingLock, __ATOMIC_ACQUIRE)) {
            nv_alloc_mapping_list_node_t *newHead = nullptr;
            uint64_t pendingLen = 0;
            bool applyLen = false;
            const thread_t thr = current_thread();
            {
                NVScopedLock guard(pLock);
                if (MapPendingSlot *slot = findOrAllocPendingLocked(thr, false)) {
                    if (slot->client == this) {
                        if (_mapList != slot->prevHead && _mapList != nullptr) {
                            newHead = _mapList;
                            slot->newNode = newHead;
                            if (slot->hasLen) {
                                pendingLen = slot->pendingLen;
                                applyLen = true;
                                slot->hasLen = false;
                            }
                        }
                        slot->inVa = false;
                    }
                }
            }
            if (applyLen && newHead != nullptr) {
                applyValidatedLengthLocked(newHead, pendingLen);
            }
        }
    }
    IOLockUnlock(_mapLock);
}

void NVRMUserClient::applyValidatedLengthLocked(nv_alloc_mapping_list_node_t *node, uint64_t len) {
    if (node != nullptr && _mapList == node && len > 0) {
        _validatedNode = node;
        _validatedLen = len;
    }
}

void NVRMUserClient::noteValidatedLength(nv_alloc_mapping_list_node_t *node, uint64_t len) {
    if (_mapLock == nullptr || node == nullptr || len == 0) {
        return;
    }
    NVScopedLock guard(_mapLock);
    applyValidatedLengthLocked(node, len);
}

void NVRMUserClient::postEvent() {
    OSIncrementAtomic(&_eventSeq);
    thread_wakeup_prim(const_cast<SInt32 *>(&_eventSeq), FALSE, THREAD_AWAKENED);
}

// ============================================================================
// Registry hooks consumed by nvrm_nv_interface.cpp and NVRMOpenService.cpp
// ============================================================================

namespace NVRMOpenRegistry {

nv_file_private_t *lookupUserClientFd(NvS32 fd, void **outOsPriv) {
    if (outOsPriv != nullptr) {
        *outOsPriv = nullptr;
    }
    IOLock *lock = __atomic_load_n(&gClientsLock, __ATOMIC_ACQUIRE);
    if (lock == nullptr || fd < 0) {
        return nullptr;
    }
    const int32_t curPid = proc_selfpid();
    NVRMUserClient *found = nullptr;

    {
        NVScopedLock guard(lock);
        // Pass 1: exact match on (pid, boundFd)
        for (uint32_t i = 0; i < kMaxClients; ++i) {
            NVRMUserClient *c = gClients[i];
            if (c != nullptr && c->pid() == curPid && c->hasBoundFd() && c->boundFd() == fd) {
                found = c;
                break;
            }
        }
        // Pass 2: fallback match on (pid, clientId) for unbound clients
        if (found == nullptr && static_cast<uint32_t>(fd) < kMaxClients) {
            NVRMUserClient *c = gClients[fd];
            if (c != nullptr && c->pid() == curPid && !c->hasBoundFd()) {
                found = c;
            }
        }
        if (found != nullptr && !found->isClosing()) {
            found->retain();
        } else {
            found = nullptr;
        }
    }

    if (found == nullptr) {
        return nullptr;
    }
    if (outOsPriv != nullptr) {
        *outOsPriv = found;
    }
    return found->nvfp();
}

void releaseUserClientOsPriv(void *osPriv) {
    if (auto *c = OSDynamicCast(NVRMUserClient, static_cast<OSObject *>(osPriv))) {
        c->release();
    }
}

nv_state_t *getUserClientStateFromNvfp(nv_file_private_t *nvfp) {
    if (NVRMUserClient *c = clientFromNvfp(nvfp)) {
        return c->nvState();
    }
    return nullptr;
}

nv_alloc_mapping_list_node_t **acquireUserClientFileVa(nv_file_private_t *nvfp, NvBool write) {
    if (NVRMUserClient *c = clientFromNvfp(nvfp)) {
        return c->acquireFileVa(write != NV_FALSE);
    }
    return nullptr;
}

void releaseUserClientFileVa(nv_file_private_t *nvfp, NvBool write) {
    if (NVRMUserClient *c = clientFromNvfp(nvfp)) {
        c->releaseFileVa(write != NV_FALSE);
    }
}

void noteUserClientMapLength(uint64_t len) {
    if (len == 0) {
        return;
    }
    IOLock *pLock = ensureLock(gMapPendingLock);
    if (pLock == nullptr) {
        return;
    }
    NVRMUserClient *postClient = nullptr;
    nv_alloc_mapping_list_node_t *postNode = nullptr;
    const thread_t thr = current_thread();
    {
        NVScopedLock guard(pLock);
        if (MapPendingSlot *slot = findOrAllocPendingLocked(thr, true)) {
            if (slot->client != nullptr && slot->newNode != nullptr && !slot->inVa) {
                postClient = slot->client;
                postClient->retain();
                postNode = slot->newNode;
            } else {
                slot->pendingLen = len;
                slot->hasLen = true;
            }
        }
    }
    if (postClient != nullptr) {
        postClient->noteValidatedLength(postNode, len);
        postClient->release();
    }
}

void postUserClientEvent(nv_file_private_t *nvfp) {
    if (NVRMUserClient *c = clientFromNvfp(nvfp)) {
        c->postEvent();
    }
}

void quiesceUserClients(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr || adapter->info.gpuIndex >= kNVRMMaxAdapters) {
        return;
    }
    IOLock *lock = ensureLock(gPmLock);
    if (lock == nullptr) {
        return;
    }
    const uint32_t idx = adapter->info.gpuIndex;
    uint64_t deadline = 0;
    clock_interval_to_deadline(2000U, kMillisecondScale, &deadline);

    NVScopedLock guard(lock);
    gPmClosed[idx] = true;
    while (gPmActive[idx] > 0) {
        const int rc = IOLockSleepDeadline(lock, &gPmActive[idx], deadline, THREAD_UNINT);
        if (rc == THREAD_TIMED_OUT) {
            NVRM_LOG("quiesceUserClients(gpu %u): %u active call(s) timed out after 2000 ms",
                     idx,
                     gPmActive[idx]);
            break;
        }
    }
}

void resumeUserClients(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr || adapter->info.gpuIndex >= kNVRMMaxAdapters) {
        return;
    }
    IOLock *lock = __atomic_load_n(&gPmLock, __ATOMIC_ACQUIRE);
    if (lock == nullptr) {
        return;
    }
    NVScopedLock guard(lock);
    gPmClosed[adapter->info.gpuIndex] = false;
}

} // namespace NVRMOpenRegistry

#pragma pop_macro("NVRM")
