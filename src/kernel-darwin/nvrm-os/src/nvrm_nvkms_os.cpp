//
// nvrm_nvkms_os.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <stdarg.h>
#include <string.h>

#include <libkern/libkern.h>
#include <libkern/OSAtomic.h>
#include <libkern/OSDebug.h>
#include <libkern/copyio.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <kern/clock.h>
#include <kern/thread.h>
#include <kern/thread_call.h>
#include <kern/sched_prim.h>

#include "NVRMOpen/NVRMOpenInternal.hpp"

extern "C" {
#include <os-interface.h>
#include <nvidia-modeset-os-interface.h>
#include <nv-modeset-interface.h>
}

struct nvkms_ref_ptr {
    IOLock *lock;
    void *ptr;
    int32_t refCount;
};

struct nvkms_timer_t {
    IOSimpleLock *stateLock;
    thread_call_t call;
    nvkms_timer_proc_t *proc;
    void *dataPtr;
    struct nvkms_ref_ptr *refPtr;
    NvU32 dataU32;
    bool selfFree;
    bool canceled;
    bool complete;
    bool ownerFreed;
};

struct nvkms_sema_t {
    IOLock *lock;
    int32_t count;
};

struct nvkms_per_open {
    void *nvkmsData;
    struct NvKmsKapiDevice *kapiDevice;
    IOSimpleLock *eventLock;
    thread_call_t eventCall;
    bool eventPending;
    bool eventRunning;
    bool closing;
};

static void nvkmsDestroyTimerObj(nvkms_timer_t *timer) {
    if (timer == nullptr) {
        return;
    }
    if (timer->call != nullptr) {
        thread_call_free(timer->call);
    }
    if (timer->stateLock != nullptr) {
        IOSimpleLockFree(timer->stateLock);
    }
    IOFree(timer, sizeof(nvkms_timer_t));
}

static void nvkmsEventQueueWorker(thread_call_param_t p0, thread_call_param_t p1) {
    (void)p1;
    auto *popen = static_cast<nvkms_per_open *>(p0);
    if (popen == nullptr || popen->eventLock == nullptr) {
        return;
    }

    for (;;) {
        const IOInterruptState s0 = IOSimpleLockLockDisableInterrupt(popen->eventLock);
        if (popen->closing || !popen->eventPending || popen->kapiDevice == nullptr) {
            popen->eventPending = false;
            popen->eventRunning = false;
            IOSimpleLockUnlockEnableInterrupt(popen->eventLock, s0);
            return;
        }
        popen->eventPending = false;
        struct NvKmsKapiDevice *dev = popen->kapiDevice;
        IOSimpleLockUnlockEnableInterrupt(popen->eventLock, s0);

        nvKmsKapiHandleEventQueueChange(dev);
    }
}

static void nvkmsTimerTrampoline(thread_call_param_t p0, thread_call_param_t p1) {
    (void)p1;
    auto *timer = static_cast<nvkms_timer_t *>(p0);
    if (timer == nullptr || timer->stateLock == nullptr) {
        return;
    }

    IOLock *kmsLock = NVRMOpenRegistry::getNvkmsLock();
    if (kmsLock != nullptr) {
        IOLockLock(kmsLock);
        const IOInterruptState s0 = IOSimpleLockLockDisableInterrupt(timer->stateLock);
        const bool canceled = timer->canceled;
        nvkms_timer_proc_t *proc = timer->proc;
        void *dataPtr = timer->dataPtr;
        struct nvkms_ref_ptr *refPtr = timer->refPtr;
        const NvU32 dataU32 = timer->dataU32;
        IOSimpleLockUnlockEnableInterrupt(timer->stateLock, s0);

        if (!canceled && proc != nullptr) {
            if (refPtr != nullptr) {
                void *livePtr = nvkms_dec_ref(refPtr);
                if (livePtr != nullptr) {
                    proc(livePtr, dataU32);
                }
            } else {
                proc(dataPtr, dataU32);
            }
        } else if (refPtr != nullptr) {
            (void)nvkms_dec_ref(refPtr);
        }
        IOLockUnlock(kmsLock);
    }

    const IOInterruptState s1 = IOSimpleLockLockDisableInterrupt(timer->stateLock);
    timer->complete = true;
    const bool doFree = timer->selfFree || timer->ownerFreed;
    IOSimpleLockUnlockEnableInterrupt(timer->stateLock, s1);

    if (doFree) {
        nvkmsDestroyTimerObj(timer);
    }
}

extern "C" {

NvBool nvkms_test_fail_alloc_core_channel(enum NvKmsFailAllocCoreChannelMethod method) {
    (void)method;
    return NV_FALSE;
}
enum NvKmsFrlRateForce nvkms_force_frl_rate(void) { return NVKMS_FRL_RATE_FORCE_NONE; }
NvBool nvkms_conceal_vrr_caps(void) { return NV_FALSE; }
NvBool nvkms_enhanced_pcon_support(void) { return NV_FALSE; }
NvBool nvkms_output_rounding_fix(void) { return NV_TRUE; }
NvBool nvkms_disable_hdmi_frl(void) { return NV_FALSE; }
NvBool nvkms_disable_vrr_memclk_switch(void) { return NV_FALSE; }
NvBool nvkms_hdmi_deepcolor(void) { return NV_TRUE; }
NvU32 nvkms_max_output_color_bpc(void) { return 10; }
NvBool nvkms_opportunistic_display_sync(void) { return NV_TRUE; }
enum NvKmsDebugForceColorSpace nvkms_debug_force_color_space(void) { return NVKMS_DEBUG_FORCE_COLOR_SPACE_NONE; }
NvBool nvkms_enable_overlay_layers(void) { return NV_TRUE; }
NvBool nvkms_opportunistic_flip_sync(void) { return NV_TRUE; }
NvBool nvkms_debug_logging(void) { return NVRMOpenRegistry::gDebugLogging ? NV_TRUE : NV_FALSE; }
void nvkms_extcon_report_hdmi(NvBool state) { (void)state; }
void nvkms_extcon_report_hdmi_audio(NvBool state) { (void)state; }

void nvkms_call_rm(void *ops) {
    if (ops != nullptr) {
        rm_kernel_rmapi_op(nullptr, ops);
    }
}

void *nvkms_alloc(size_t size, NvBool zero) {
    if (size == 0) {
        return nullptr;
    }
    return zero ? IOMallocZero(static_cast<vm_size_t>(size)) : IOMalloc(static_cast<vm_size_t>(size));
}

void nvkms_free(void *ptr, size_t size) {
    if (ptr != nullptr && size > 0) {
        IOFree(ptr, static_cast<vm_size_t>(size));
    }
}

void *nvkms_memset(void *ptr, NvU8 c, size_t size) { return memset(ptr, static_cast<int>(c), size); }
void *nvkms_memcpy(void *dst, const void *src, size_t n) { return memcpy(dst, src, n); }
void *nvkms_memmove(void *dst, const void *src, size_t n) { return memmove(dst, src, n); }
int nvkms_memcmp(const void *s1, const void *s2, size_t n) { return memcmp(s1, s2, n); }
size_t nvkms_strlen(const char *s) { return strlen(s); }
int nvkms_strcmp(const char *s1, const char *s2) { return strcmp(s1, s2); }

void nvkms_usleep(NvU64 usec) { os_delay_us(static_cast<NvU32>(usec)); }

NvU64 nvkms_get_usec(void) { return os_get_monotonic_time_ns() / 1000ULL; }

static volatile uintptr_t gKernelCopyinAddr = 0;
static volatile size_t gKernelCopyinSize = 0;
}

namespace NVRMOpenRegistry {

void setKernelKapiCopyinRange(const void *ptr, size_t len) {
    __atomic_store_n(&gKernelCopyinSize, len, __ATOMIC_RELAXED);
    __atomic_store_n(&gKernelCopyinAddr, reinterpret_cast<uintptr_t>(ptr), __ATOMIC_RELEASE);
}

void clearKernelKapiCopyinRange() {
    __atomic_store_n(&gKernelCopyinAddr, 0U, __ATOMIC_RELEASE);
    __atomic_store_n(&gKernelCopyinSize, 0U, __ATOMIC_RELAXED);
}

}

extern "C" {

int nvkms_copyin(void *kptr, NvU64 uaddr, size_t n) {
    const uintptr_t activeAddr = __atomic_load_n(&gKernelCopyinAddr, __ATOMIC_ACQUIRE);
    if (activeAddr != 0 &&
        static_cast<uintptr_t>(uaddr) == activeAddr &&
        n == __atomic_load_n(&gKernelCopyinSize, __ATOMIC_RELAXED)) {
        memcpy(kptr, reinterpret_cast<const void *>(activeAddr), n);
        return 0;
    }
    return copyin(static_cast<user_addr_t>(uaddr), kptr, n);
}

int nvkms_copyout(NvU64 uaddr, const void *kptr, size_t n) { return copyout(kptr, static_cast<user_addr_t>(uaddr), n); }

void nvkms_yield(void) { os_schedule(); }

void nvkms_dump_stack(void) { os_dump_stack(); }

NvBool nvkms_syncpt_op(enum NvKmsSyncPtOp op, NvKmsSyncPtOpParams *params) {
    (void)op;
    (void)params;
    return NV_FALSE;
}

int nvkms_snprintf(char *str, size_t size, const char *format, ...) {
    va_list ap;
    va_start(ap, format);
    const int n = vsnprintf(str, size, format, ap);
    va_end(ap);
    return n;
}

int nvkms_vsnprintf(char *str, size_t size, const char *format, va_list ap) { return vsnprintf(str, size, format, ap); }

void nvkms_log(const int level, const char *gpuPrefix, const char *msg) {
    const char *tag = (level == NVKMS_LOG_LEVEL_ERROR) ? "ERR" : (level == NVKMS_LOG_LEVEL_WARN) ? "WARN" : "INFO";
    IOLog("NVRMOpen [NVKMS %s]%s%s\n", tag, gpuPrefix != nullptr ? gpuPrefix : " ", msg != nullptr ? msg : "");
}

struct nvkms_ref_ptr *nvkms_alloc_ref_ptr(void *ptr) {
    auto *rp = static_cast<nvkms_ref_ptr *>(IOMalloc(sizeof(nvkms_ref_ptr)));
    if (rp == nullptr) {
        return nullptr;
    }
    rp->lock = IOLockAlloc();
    if (rp->lock == nullptr) {
        IOFree(rp, sizeof(nvkms_ref_ptr));
        return nullptr;
    }
    rp->ptr = ptr;
    rp->refCount = 1;
    return rp;
}

void nvkms_free_ref_ptr(struct nvkms_ref_ptr *ref_ptr) {
    if (ref_ptr == nullptr) {
        return;
    }
    IOLockLock(ref_ptr->lock);
    ref_ptr->ptr = nullptr;
    const int32_t rem = --ref_ptr->refCount;
    IOLockUnlock(ref_ptr->lock);
    if (rem <= 0) {
        IOLockFree(ref_ptr->lock);
        IOFree(ref_ptr, sizeof(nvkms_ref_ptr));
    }
}

void nvkms_inc_ref(struct nvkms_ref_ptr *ref_ptr) {
    if (ref_ptr == nullptr) {
        return;
    }
    IOLockLock(ref_ptr->lock);
    ref_ptr->refCount++;
    IOLockUnlock(ref_ptr->lock);
}

void *nvkms_dec_ref(struct nvkms_ref_ptr *ref_ptr) {
    if (ref_ptr == nullptr) {
        return nullptr;
    }
    IOLockLock(ref_ptr->lock);
    void *ptr = ref_ptr->ptr;
    const int32_t rem = --ref_ptr->refCount;
    IOLockUnlock(ref_ptr->lock);
    if (rem <= 0) {
        IOLockFree(ref_ptr->lock);
        IOFree(ref_ptr, sizeof(nvkms_ref_ptr));
    }
    return ptr;
}

static nvkms_timer_handle_t *allocNvkmsTimerCommon(
    nvkms_timer_proc_t *proc, void *dataPtr, struct nvkms_ref_ptr *refPtr, NvU32 dataU32, NvU64 usec, bool selfFree) {
    auto *timer = static_cast<nvkms_timer_t *>(IOMallocZero(sizeof(nvkms_timer_t)));
    if (timer == nullptr) {
        return nullptr;
    }
    timer->stateLock = IOSimpleLockAlloc();
    timer->proc = proc;
    timer->dataPtr = dataPtr;
    timer->refPtr = refPtr;
    timer->dataU32 = dataU32;
    timer->selfFree = selfFree;
    timer->call = thread_call_allocate(nvkmsTimerTrampoline, timer);
    if (timer->stateLock == nullptr || timer->call == nullptr) {
        nvkmsDestroyTimerObj(timer);
        return nullptr;
    }

    if (usec == 0) {
        thread_call_enter(timer->call);
    } else {
        uint64_t now = 0;
        uint64_t deltaAbs = 0;
        clock_get_uptime(&now);
        nanoseconds_to_absolutetime(usec * 1000ULL, &deltaAbs);
        thread_call_enter_delayed(timer->call, now + deltaAbs);
    }
    return timer;
}

nvkms_timer_handle_t *nvkms_alloc_timer(nvkms_timer_proc_t *proc, void *dataPtr, NvU32 dataU32, NvU64 usec) {
    return allocNvkmsTimerCommon(proc, dataPtr, nullptr, dataU32, usec, false);
}

NvBool nvkms_alloc_timer_with_ref_ptr(nvkms_timer_proc_t *proc,
                                      struct nvkms_ref_ptr *ref_ptr,
                                      NvU32 dataU32,
                                      NvU64 usec) {
    if (ref_ptr != nullptr) {
        nvkms_inc_ref(ref_ptr);
    }
    nvkms_timer_handle_t *h = allocNvkmsTimerCommon(proc, nullptr, ref_ptr, dataU32, usec, true);
    if (h == nullptr && ref_ptr != nullptr) {
        nvkms_dec_ref(ref_ptr);
        return NV_FALSE;
    }
    return (h != nullptr) ? NV_TRUE : NV_FALSE;
}

void nvkms_free_timer(nvkms_timer_handle_t *handle) {
    if (handle == nullptr || handle->stateLock == nullptr) {
        return;
    }

    // Cancel before transferring free ownership so the trampoline cannot free handle concurrently.
    const IOInterruptState s0 = IOSimpleLockLockDisableInterrupt(handle->stateLock);
    handle->canceled = true;
    IOSimpleLockUnlockEnableInterrupt(handle->stateLock, s0);

    const boolean_t canceledPending = (handle->call != nullptr) ? thread_call_cancel(handle->call) : TRUE;

    const IOInterruptState s1 = IOSimpleLockLockDisableInterrupt(handle->stateLock);
    const bool freeNow = (canceledPending != FALSE) || handle->complete;
    if (!freeNow) {
        handle->ownerFreed = true;
    }
    IOSimpleLockUnlockEnableInterrupt(handle->stateLock, s1);

    if (freeNow) {
        nvkmsDestroyTimerObj(handle);
    }
}

void nvkms_event_queue_changed(nvkms_per_open_handle_t *pOpenKernel, NvBool eventsAvailable) {
    // Dispatch asynchronously so KAPI event drain does not re-enter kmsLock from inside nvKmsIoctl().
    if (pOpenKernel == nullptr ||
        !eventsAvailable ||
        pOpenKernel->eventLock == nullptr ||
        pOpenKernel->eventCall == nullptr) {
        return;
    }
    bool needKick = false;
    const IOInterruptState s = IOSimpleLockLockDisableInterrupt(pOpenKernel->eventLock);
    if (!pOpenKernel->closing) {
        pOpenKernel->eventPending = true;
        if (!pOpenKernel->eventRunning) {
            pOpenKernel->eventRunning = true;
            needKick = true;
        }
    }
    IOSimpleLockUnlockEnableInterrupt(pOpenKernel->eventLock, s);
    if (needKick) {
        thread_call_enter(pOpenKernel->eventCall);
    }
}

void *nvkms_get_per_open_data(int fd) {
    (void)fd;
    return nullptr;
}

NvBool nvkms_open_gpu(NvU32 gpuId, NvBool reset_aware) {
    (void)reset_aware;
    NVRMOpenAdapter *adapter = NVRMOpenRegistry::findByGpuId(gpuId);
    if (adapter == nullptr) {
        return NV_FALSE;
    }
    adapter->openRefCount++;
    return NV_TRUE;
}

void nvkms_close_gpu(NvU32 gpuId, NvBool reset_aware) {
    (void)reset_aware;
    NVRMOpenAdapter *adapter = NVRMOpenRegistry::findByGpuId(gpuId);
    if (adapter != nullptr && adapter->openRefCount > 0) {
        adapter->openRefCount--;
    }
}

NvU32 nvkms_enumerate_gpus(nv_gpu_info_t *gpu_info) {
    return NVRMOpenRegistry::enumerateAdapters(gpu_info, kNVRMMaxAdapters);
}

NvBool nvkms_allow_write_combining(void) { return NV_TRUE; }
NvBool nvkms_kernel_supports_syncpts(void) { return NV_FALSE; }
NvBool nvkms_fd_is_nvidia_chardev(int fd) {
    (void)fd;
    return NV_FALSE;
}

struct nvkms_per_open *nvkms_open_from_kapi(struct NvKmsKapiDevice *device) {
    IOLock *kmsLock = NVRMOpenRegistry::getNvkmsLock();
    if (kmsLock == nullptr) {
        return nullptr;
    }
    auto *popen = static_cast<nvkms_per_open *>(IOMallocZero(sizeof(nvkms_per_open)));
    if (popen == nullptr) {
        return nullptr;
    }
    popen->kapiDevice = device;
    popen->eventLock = IOSimpleLockAlloc();
    popen->eventCall = thread_call_allocate(nvkmsEventQueueWorker, popen);
    if (popen->eventLock == nullptr || popen->eventCall == nullptr) {
        if (popen->eventCall != nullptr) {
            thread_call_free(popen->eventCall);
        }
        if (popen->eventLock != nullptr) {
            IOSimpleLockFree(popen->eventLock);
        }
        IOFree(popen, sizeof(nvkms_per_open));
        return nullptr;
    }
    IOLockLock(kmsLock);
    popen->nvkmsData = nvKmsOpen(0, NVKMS_CLIENT_KERNEL_SPACE, popen);
    IOLockUnlock(kmsLock);
    if (popen->nvkmsData == nullptr) {
        thread_call_free(popen->eventCall);
        IOSimpleLockFree(popen->eventLock);
        IOFree(popen, sizeof(nvkms_per_open));
        return nullptr;
    }
    return popen;
}

void nvkms_close_from_kapi(struct nvkms_per_open *popen) {
    if (popen == nullptr) {
        return;
    }
    if (popen->eventLock != nullptr && popen->eventCall != nullptr) {
        const IOInterruptState s0 = IOSimpleLockLockDisableInterrupt(popen->eventLock);
        popen->closing = true;
        popen->eventPending = false;
        IOSimpleLockUnlockEnableInterrupt(popen->eventLock, s0);

        if (thread_call_cancel(popen->eventCall)) {
            const IOInterruptState s1 = IOSimpleLockLockDisableInterrupt(popen->eventLock);
            popen->eventRunning = false;
            IOSimpleLockUnlockEnableInterrupt(popen->eventLock, s1);
        } else {
            for (uint32_t waitedMs = 0; waitedMs < 5000U; ++waitedMs) {
                const IOInterruptState s1 = IOSimpleLockLockDisableInterrupt(popen->eventLock);
                const bool running = popen->eventRunning;
                IOSimpleLockUnlockEnableInterrupt(popen->eventLock, s1);
                if (!running) {
                    break;
                }
                IOSleep(1);
            }
        }
        thread_call_free(popen->eventCall);
        popen->eventCall = nullptr;
    }
    if (popen->eventLock != nullptr) {
        IOSimpleLockFree(popen->eventLock);
        popen->eventLock = nullptr;
    }
    IOLock *kmsLock = NVRMOpenRegistry::getNvkmsLock();
    if (kmsLock != nullptr) {
        IOLockLock(kmsLock);
        if (popen->nvkmsData != nullptr) {
            nvKmsClose(popen->nvkmsData);
        }
        IOLockUnlock(kmsLock);
    }
    IOFree(popen, sizeof(nvkms_per_open));
}

NvBool nvkms_ioctl_from_kapi(struct nvkms_per_open *popen, NvU32 cmd, void *params_address, const size_t params_size) {
    IOLock *kmsLock = NVRMOpenRegistry::getNvkmsLock();
    if (popen == nullptr || popen->nvkmsData == nullptr || kmsLock == nullptr) {
        return NV_FALSE;
    }
    IOLockLock(kmsLock);
    const NvBool ok = nvKmsIoctl(popen->nvkmsData, cmd, reinterpret_cast<NvU64>(params_address), params_size);
    IOLockUnlock(kmsLock);
    return ok;
}

NvBool nvkms_ioctl_from_kapi_try_pmlock(struct nvkms_per_open *popen,
                                        NvU32 cmd,
                                        void *params_address,
                                        const size_t params_size) {
    return nvkms_ioctl_from_kapi(popen, cmd, params_address, params_size);
}

nvkms_sema_handle_t *nvkms_sema_alloc(void) {
    auto *s = static_cast<nvkms_sema_t *>(IOMalloc(sizeof(nvkms_sema_t)));
    if (s == nullptr) {
        return nullptr;
    }
    s->lock = IOLockAlloc();
    if (s->lock == nullptr) {
        IOFree(s, sizeof(nvkms_sema_t));
        return nullptr;
    }
    s->count = 1;
    return s;
}

void nvkms_sema_free(nvkms_sema_handle_t *sema) {
    if (sema == nullptr) {
        return;
    }
    if (sema->lock != nullptr) {
        IOLockFree(sema->lock);
    }
    IOFree(sema, sizeof(nvkms_sema_t));
}

void nvkms_sema_down(nvkms_sema_handle_t *sema) {
    if (sema == nullptr || sema->lock == nullptr) {
        return;
    }
    IOLockLock(sema->lock);
    while (sema->count <= 0) {
        IOLockSleep(sema->lock, &sema->count, THREAD_UNINT);
    }
    sema->count--;
    IOLockUnlock(sema->lock);
}

void nvkms_sema_up(nvkms_sema_handle_t *sema) {
    if (sema == nullptr || sema->lock == nullptr) {
        return;
    }
    IOLockLock(sema->lock);
    sema->count++;
    IOLockWakeup(sema->lock, &sema->count, true);
    IOLockUnlock(sema->lock);
}

struct nvkms_backlight_device *nvkms_register_backlight(NvU32 gpu_id,
                                                        NvU32 display_id,
                                                        void *drv_priv,
                                                        NvU32 current_brightness) {
    (void)gpu_id;
    (void)display_id;
    (void)drv_priv;
    (void)current_brightness;
    return nullptr;
}

void nvkms_unregister_backlight(struct nvkms_backlight_device *nvkms_bd) { (void)nvkms_bd; }
}
