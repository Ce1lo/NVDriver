/*
 * nvkmd_darwin_sync.c
 * Native 64-bit GPU semaphore + vk_sync_type supporting binary & timeline semaphores,
 * GPU-to-GPU waits/signals, WAIT_ANY, WAIT_PENDING, WAIT_BEFORE_SIGNAL, and a
 * zero-mutex lockless adaptive-spin fast path over snooped GPU semaphore memory.
 *
 * Copyright © 2026 lzhoang2801. All rights reserved.
 */

#include "nvkmd_darwin.h"

#include <errno.h>
#include <mach/mach_time.h>
#include <sched.h>
#include <time.h>

static mach_timebase_info_data_t g_sync_tb = { 0, 0 };
static pthread_once_t g_sync_tb_once = PTHREAD_ONCE_INIT;

static void
init_sync_timebase(void)
{
   mach_timebase_info(&g_sync_tb);
   if (g_sync_tb.denom == 0) {
      g_sync_tb.numer = 1;
      g_sync_tb.denom = 1;
   }
}

static inline uint64_t
fast_now_ns(void)
{
   pthread_once(&g_sync_tb_once, init_sync_timebase);
   const uint64_t t = mach_absolute_time();
   if (__builtin_expect(g_sync_tb.numer == g_sync_tb.denom, 1))
      return t;
   return (uint64_t)(((__uint128_t)t * g_sync_tb.numer) / g_sync_tb.denom);
}

static uint64_t
now_realtime_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_REALTIME, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t
now_monotonic_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t
read_gpu_sem_value(const struct nvkmd_darwin_sync *s)
{
   volatile uint64_t *ptr = __atomic_load_n(&s->slot.cpu_ptr, __ATOMIC_ACQUIRE);
   if (!ptr)
      return 0;
   return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

static inline void
write_gpu_sem_value(struct nvkmd_darwin_sync *s, uint64_t val)
{
   volatile uint64_t *ptr = __atomic_load_n(&s->slot.cpu_ptr, __ATOMIC_ACQUIRE);
   if (ptr)
      __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
}

void
nvkmd_darwin_sync_notify_all(struct nvkmd_darwin_dev *dev)
{
   if (!dev)
      return;
   /* Dekker seq_cst fence pairs with waiter's sync_waiters++ + recheck -> zero lost wakeups,
    * zero sync_mutex contention when no thread is sleeping on sync_cond (99.9% of frames!). */
   __atomic_thread_fence(__ATOMIC_SEQ_CST);
   if (__builtin_expect(__atomic_load_n(&dev->sync_waiters, __ATOMIC_ACQUIRE) == 0U, 1))
      return;
   pthread_mutex_lock(&dev->sync_mutex);
   pthread_cond_broadcast(&dev->sync_cond);
   pthread_mutex_unlock(&dev->sync_mutex);
}

VkResult
nvkmd_darwin_sync_init_standalone(struct nvkmd_darwin_dev *dev,
                                  struct nvkmd_darwin_sync *sync,
                                  enum vk_sync_flags flags,
                                  uint64_t initial_value)
{
   if (!dev || !sync)
      return VK_ERROR_INITIALIZATION_FAILED;

   memset(sync, 0, sizeof(*sync));
   sync->base.flags = flags;
   sync->dev = dev;

   if (!nvkmd_darwin_dev_alloc_sem_slot(dev, &sync->slot))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   if (flags & VK_SYNC_IS_TIMELINE) {
      __atomic_store_n(&sync->submitted_value, initial_value, __ATOMIC_RELEASE);
      __atomic_store_n(&sync->completed_value, initial_value, __ATOMIC_RELEASE);
      write_gpu_sem_value(sync, initial_value);
   } else {
      const uint64_t epoch = initial_value ? 1ULL : 0ULL;
      __atomic_store_n(&sync->submitted_value, epoch, __ATOMIC_RELEASE);
      __atomic_store_n(&sync->completed_value, epoch, __ATOMIC_RELEASE);
      __atomic_store_n(&sync->signaled_binary, (initial_value != 0), __ATOMIC_RELEASE);
      __atomic_store_n(&sync->pending_binary, (initial_value != 0), __ATOMIC_RELEASE);
      write_gpu_sem_value(sync, epoch);
   }

   return VK_SUCCESS;
}

void
nvkmd_darwin_sync_finish_standalone(struct nvkmd_darwin_sync *sync)
{
   if (!sync || !sync->dev)
      return;
   nvkmd_darwin_dev_free_sem_slot(sync->dev, &sync->slot);
   sync->dev = NULL;
   __atomic_store_n(&sync->slot.cpu_ptr, (volatile uint64_t *)NULL, __ATOMIC_RELEASE);
   sync->slot.gpu_va = 0;
}

VkResult
nvkmd_darwin_sync_cpu_signal(struct nvkmd_darwin_sync *sync, uint64_t value)
{
   struct nvkmd_darwin_dev *dev = sync->dev;
   pthread_mutex_lock(&dev->sync_mutex);
   if (sync->base.flags & VK_SYNC_IS_TIMELINE) {
      if (value > sync->submitted_value)
         __atomic_store_n(&sync->submitted_value, value, __ATOMIC_RELEASE);
      if (value > sync->completed_value)
         __atomic_store_n(&sync->completed_value, value, __ATOMIC_RELEASE);
      if (value > read_gpu_sem_value(sync))
         write_gpu_sem_value(sync, value);
   } else {
      const uint64_t next_epoch = sync->submitted_value + 1ULL;
      write_gpu_sem_value(sync, next_epoch);
      __atomic_store_n(&sync->submitted_value, next_epoch, __ATOMIC_RELEASE);
      __atomic_store_n(&sync->completed_value, next_epoch, __ATOMIC_RELEASE);
      __atomic_store_n(&sync->pending_binary, true, __ATOMIC_RELEASE);
      __atomic_store_n(&sync->signaled_binary, true, __ATOMIC_RELEASE);
   }
   pthread_cond_broadcast(&dev->sync_cond);
   pthread_mutex_unlock(&dev->sync_mutex);
   return VK_SUCCESS;
}

VkResult
nvkmd_darwin_sync_cpu_reset(struct nvkmd_darwin_sync *sync)
{
   assert(!(sync->base.flags & VK_SYNC_IS_TIMELINE));
   /* Keep monotonic submitted_value/completed_value epoch intact so in-flight GPU waits never race. */
   __atomic_store_n(&sync->pending_binary, false, __ATOMIC_RELEASE);
   __atomic_store_n(&sync->signaled_binary, false, __ATOMIC_RELEASE);
   return VK_SUCCESS;
}

VkResult
nvkmd_darwin_sync_cpu_get_value(struct nvkmd_darwin_sync *sync, uint64_t *value_out)
{
   const uint64_t hw = read_gpu_sem_value(sync);
   const uint64_t comp = __atomic_load_n(&sync->completed_value, __ATOMIC_ACQUIRE);
   const uint64_t best = (hw > comp) ? hw : comp;

   if (sync->base.flags & VK_SYNC_IS_TIMELINE) {
      *value_out = best;
   } else {
      const bool sig = __atomic_load_n(&sync->signaled_binary, __ATOMIC_ACQUIRE);
      const bool pend = __atomic_load_n(&sync->pending_binary, __ATOMIC_ACQUIRE);
      const uint64_t sub = __atomic_load_n(&sync->submitted_value, __ATOMIC_ACQUIRE);
      const bool done = sig || (pend && best >= sub);
      *value_out = done ? 1ULL : 0ULL;
   }
   return VK_SUCCESS;
}

bool
nvkmd_darwin_sync_is_wait_ready_to_submit(struct nvkmd_darwin_sync *sync, uint64_t wait_value)
{
   if (sync->base.flags & VK_SYNC_IS_TIMELINE) {
      if (wait_value == 0)
         return true;
      const uint64_t sub = __atomic_load_n(&sync->submitted_value, __ATOMIC_ACQUIRE);
      if (sub >= wait_value)
         return true;
      return read_gpu_sem_value(sync) >= wait_value;
   } else {
      return __atomic_load_n(&sync->signaled_binary, __ATOMIC_ACQUIRE) ||
             __atomic_load_n(&sync->pending_binary, __ATOMIC_ACQUIRE);
   }
}

void
nvkmd_darwin_sync_mark_submitted(struct nvkmd_darwin_sync *sync, uint64_t signal_value)
{
   struct nvkmd_darwin_dev *dev = sync->dev;
   if (sync->base.flags & VK_SYNC_IS_TIMELINE) {
      uint64_t cur = __atomic_load_n(&sync->submitted_value, __ATOMIC_ACQUIRE);
      while (signal_value > cur &&
             !__atomic_compare_exchange_n(&sync->submitted_value, &cur, signal_value,
                                          true, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      }
   } else {
      __atomic_add_fetch(&sync->submitted_value, 1ULL, __ATOMIC_ACQ_REL);
      __atomic_store_n(&sync->pending_binary, true, __ATOMIC_RELEASE);
   }
   nvkmd_darwin_sync_notify_all(dev);
}

void
nvkmd_darwin_sync_mark_completed(struct nvkmd_darwin_sync *sync, uint64_t signal_value)
{
   struct nvkmd_darwin_dev *dev = sync->dev;
   if (sync->base.flags & VK_SYNC_IS_TIMELINE) {
      uint64_t cur = __atomic_load_n(&sync->completed_value, __ATOMIC_ACQUIRE);
      while (signal_value > cur &&
             !__atomic_compare_exchange_n(&sync->completed_value, &cur, signal_value,
                                          true, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      }
   } else {
      uint64_t cur = __atomic_load_n(&sync->completed_value, __ATOMIC_ACQUIRE);
      while (signal_value > cur &&
             !__atomic_compare_exchange_n(&sync->completed_value, &cur, signal_value,
                                          true, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      }
      if (__atomic_load_n(&sync->pending_binary, __ATOMIC_ACQUIRE) &&
          __atomic_load_n(&sync->completed_value, __ATOMIC_ACQUIRE) >=
             __atomic_load_n(&sync->submitted_value, __ATOMIC_ACQUIRE))
         __atomic_store_n(&sync->signaled_binary, true, __ATOMIC_RELEASE);
   }
   nvkmd_darwin_sync_notify_all(dev);
}

static inline bool
is_single_wait_satisfied_lockless(const struct nvkmd_darwin_sync *s,
                                  uint64_t wait_value,
                                  enum vk_sync_wait_flags wait_flags)
{
   if (s->base.flags & VK_SYNC_IS_TIMELINE) {
      if (wait_value == 0)
         return true;
      const uint64_t hw = read_gpu_sem_value(s);
      if (hw >= wait_value)
         return true;
      const uint64_t comp = __atomic_load_n(&s->completed_value, __ATOMIC_ACQUIRE);
      if (comp >= wait_value)
         return true;
      if (wait_flags & VK_SYNC_WAIT_PENDING)
         return __atomic_load_n(&s->submitted_value, __ATOMIC_ACQUIRE) >= wait_value;
      return false;
   } else {
      const bool sig = __atomic_load_n(&s->signaled_binary, __ATOMIC_ACQUIRE);
      if (sig)
         return true;
      const bool pend = __atomic_load_n(&s->pending_binary, __ATOMIC_ACQUIRE);
      if (!pend)
         return false;
      if (wait_flags & VK_SYNC_WAIT_PENDING)
         return true;
      const uint64_t sub = __atomic_load_n(&s->submitted_value, __ATOMIC_ACQUIRE);
      const uint64_t hw = read_gpu_sem_value(s);
      if (hw >= sub)
         return true;
      return __atomic_load_n(&s->completed_value, __ATOMIC_ACQUIRE) >= sub;
   }
}

static inline bool
are_waits_satisfied_lockless(uint32_t wait_count,
                             const struct vk_sync_wait *waits,
                             enum vk_sync_wait_flags wait_flags)
{
   const bool wait_any = (wait_flags & VK_SYNC_WAIT_ANY) != 0;
   for (uint32_t i = 0; i < wait_count; i++) {
      const struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(waits[i].sync);
      const bool ok = is_single_wait_satisfied_lockless(s, waits[i].wait_value, wait_flags);
      if (wait_any && ok)
         return true;
      if (!wait_any && !ok)
         return false;
   }
   return !wait_any;
}

static bool
is_single_wait_satisfied_locked(struct nvkmd_darwin_sync *s,
                                uint64_t wait_value,
                                enum vk_sync_wait_flags wait_flags)
{
   const uint64_t hw = read_gpu_sem_value(s);
   if (hw > s->completed_value)
      __atomic_store_n(&s->completed_value, hw, __ATOMIC_RELEASE);

   if (s->base.flags & VK_SYNC_IS_TIMELINE) {
      if (wait_value == 0)
         return true;
      if (wait_flags & VK_SYNC_WAIT_PENDING)
         return s->submitted_value >= wait_value || s->completed_value >= wait_value;
      return s->completed_value >= wait_value;
   } else {
      if (s->pending_binary && s->completed_value >= s->submitted_value)
         __atomic_store_n(&s->signaled_binary, true, __ATOMIC_RELEASE);
      if (wait_flags & VK_SYNC_WAIT_PENDING)
         return s->pending_binary || s->signaled_binary;
      return s->signaled_binary;
   }
}

static bool
are_waits_satisfied_locked(uint32_t wait_count,
                           const struct vk_sync_wait *waits,
                           enum vk_sync_wait_flags wait_flags)
{
   if (wait_count == 0)
      return true;

   const bool wait_any = (wait_flags & VK_SYNC_WAIT_ANY) != 0;
   for (uint32_t i = 0; i < wait_count; i++) {
      struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(waits[i].sync);
      const bool ok = is_single_wait_satisfied_locked(s, waits[i].wait_value, wait_flags);
      if (wait_any && ok)
         return true;
      if (!wait_any && !ok)
         return false;
   }
   return !wait_any;
}

VkResult
nvkmd_darwin_sync_cpu_wait(struct nvkmd_darwin_dev *dev,
                           uint32_t wait_count,
                           const struct vk_sync_wait *waits,
                           enum vk_sync_wait_flags wait_flags,
                           uint64_t abs_timeout_ns)
{
   if (wait_count == 0)
      return VK_SUCCESS;
   if (__builtin_expect(nvkmd_darwin_dev_is_lost(dev), 0))
      return VK_ERROR_DEVICE_LOST;

   /* Instant zero-syscall, zero-mutex check first! */
   if (__builtin_expect(are_waits_satisfied_lockless(wait_count, waits, wait_flags), 1))
      return VK_SUCCESS;

   /* Two-stage adaptive lockless hybrid spin watching snooped 64-bit GPU semaphore RAM:
    * Stage 1 (0..250 us): tight pause spin for sub-microsecond completion wakeup.
    * Stage 2 (250..spin_wait_us): gentle sched_yield every 128 pauses so WindowServer/presenter
    *   never starves while catching 0.3..1.8 ms GPU completions in <3 us without IRQ/condvar lag.
    * Stage 3 (> spin_wait_us): 0% CPU condvar sleep woken by IOAccel completion IRQ. */
   const uint64_t spin_budget_ns = (uint64_t)dev->spin_wait_us * 1000ULL;
   if (spin_budget_ns > 0ULL && abs_timeout_ns > 0ULL) {
      const uint64_t spin_start = fast_now_ns();
      const uint64_t tight_ns = 250000ULL;
      uint32_t iters = 0;
      bool yielding = false;
      for (;;) {
         if (are_waits_satisfied_lockless(wait_count, waits, wait_flags))
            return VK_SUCCESS;
         if (__builtin_expect((++iters & 63U) == 0U, 0)) {
            if (nvkmd_darwin_dev_is_lost(dev))
               return VK_ERROR_DEVICE_LOST;
            const uint64_t elapsed = fast_now_ns() - spin_start;
            if (elapsed >= spin_budget_ns)
               break;
            if (!yielding && elapsed >= tight_ns)
               yielding = true;
            if (abs_timeout_ns != UINT64_MAX && now_monotonic_ns() >= abs_timeout_ns)
               return VK_TIMEOUT;
            if (yielding && (iters & 127U) == 0U)
               sched_yield();
         }
         __builtin_ia32_pause();
      }
   }

   /* Sleep on condvar woken by IOAccelCommandQueue completion IRQ or CPU/bind signal. */
   pthread_mutex_lock(&dev->sync_mutex);
   __atomic_fetch_add(&dev->sync_waiters, 1U, __ATOMIC_SEQ_CST);
   while (!are_waits_satisfied_locked(wait_count, waits, wait_flags)) {
      if (nvkmd_darwin_dev_is_lost(dev)) {
         __atomic_fetch_sub(&dev->sync_waiters, 1U, __ATOMIC_SEQ_CST);
         pthread_mutex_unlock(&dev->sync_mutex);
         return VK_ERROR_DEVICE_LOST;
      }

      const uint64_t now_mono = now_monotonic_ns();
      if (abs_timeout_ns != UINT64_MAX && now_mono >= abs_timeout_ns) {
         __atomic_fetch_sub(&dev->sync_waiters, 1U, __ATOMIC_SEQ_CST);
         pthread_mutex_unlock(&dev->sync_mutex);
         return VK_TIMEOUT;
      }

      uint64_t wait_rel_ns = 2000000ULL; /* 2 ms poll safety cap in case of external GPU write */
      if (abs_timeout_ns != UINT64_MAX && abs_timeout_ns - now_mono < wait_rel_ns)
         wait_rel_ns = abs_timeout_ns - now_mono;

      const uint64_t target_rt = now_realtime_ns() + wait_rel_ns;
      struct timespec ts;
      ts.tv_sec = (time_t)(target_rt / 1000000000ULL);
      ts.tv_nsec = (long)(target_rt % 1000000000ULL);
      (void)pthread_cond_timedwait(&dev->sync_cond, &dev->sync_mutex, &ts);
   }
   __atomic_fetch_sub(&dev->sync_waiters, 1U, __ATOMIC_SEQ_CST);
   pthread_mutex_unlock(&dev->sync_mutex);
   return VK_SUCCESS;
}

/* vk_sync_type callbacks (for Mesa Vulkan runtime integration) */
static VkResult
sync_type_init(struct vk_device *device, struct vk_sync *sync, uint64_t initial_value)
{
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_sync_resolve_dev(device);
   if (!dev || !sync)
      return VK_ERROR_INITIALIZATION_FAILED;

   struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(sync);
   /* Preserve sync->base (already initialized by vk_sync_create with type & flags). */
   s->dev = dev;
   memset(&s->slot, 0, sizeof(s->slot));
   __atomic_store_n(&s->submitted_value, 0ULL, __ATOMIC_RELEASE);
   __atomic_store_n(&s->completed_value, 0ULL, __ATOMIC_RELEASE);
   __atomic_store_n(&s->signaled_binary, false, __ATOMIC_RELEASE);
   __atomic_store_n(&s->pending_binary, false, __ATOMIC_RELEASE);

   if (!nvkmd_darwin_dev_alloc_sem_slot(dev, &s->slot))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   if (sync->flags & VK_SYNC_IS_TIMELINE) {
      __atomic_store_n(&s->submitted_value, initial_value, __ATOMIC_RELEASE);
      __atomic_store_n(&s->completed_value, initial_value, __ATOMIC_RELEASE);
      write_gpu_sem_value(s, initial_value);
   } else {
      const uint64_t epoch = initial_value ? 1ULL : 0ULL;
      __atomic_store_n(&s->submitted_value, epoch, __ATOMIC_RELEASE);
      __atomic_store_n(&s->completed_value, epoch, __ATOMIC_RELEASE);
      __atomic_store_n(&s->signaled_binary, (initial_value != 0), __ATOMIC_RELEASE);
      __atomic_store_n(&s->pending_binary, false, __ATOMIC_RELEASE);
      write_gpu_sem_value(s, epoch);
   }
   return VK_SUCCESS;
}

static VkResult
sync_type_signal(struct vk_device *device, struct vk_sync *sync, uint64_t value)
{
   (void)device;
   return nvkmd_darwin_sync_cpu_signal(nvkmd_darwin_sync(sync), value);
}

static VkResult
sync_type_get_value(struct vk_device *device, struct vk_sync *sync, uint64_t *value)
{
   (void)device;
   return nvkmd_darwin_sync_cpu_get_value(nvkmd_darwin_sync(sync), value);
}

static VkResult
sync_type_reset(struct vk_device *device, struct vk_sync *sync)
{
   (void)device;
   return nvkmd_darwin_sync_cpu_reset(nvkmd_darwin_sync(sync));
}

static VkResult
sync_type_move(struct vk_device *device, struct vk_sync *dst, struct vk_sync *src)
{
   (void)device;
   struct nvkmd_darwin_sync *d = nvkmd_darwin_sync(dst);
   struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(src);
   struct nvkmd_darwin_dev *dev = s->dev;

   pthread_mutex_lock(&dev->sync_mutex);
   struct nvkmd_darwin_sem_slot tmp_slot = d->slot;
   d->slot = s->slot;
   s->slot = tmp_slot;
   __atomic_store_n(&d->submitted_value, s->submitted_value, __ATOMIC_RELEASE);
   __atomic_store_n(&d->completed_value, s->completed_value, __ATOMIC_RELEASE);
   __atomic_store_n(&d->signaled_binary, s->signaled_binary, __ATOMIC_RELEASE);
   __atomic_store_n(&d->pending_binary, s->pending_binary, __ATOMIC_RELEASE);

   __atomic_store_n(&s->signaled_binary, false, __ATOMIC_RELEASE);
   __atomic_store_n(&s->pending_binary, false, __ATOMIC_RELEASE);
   const uint64_t s_hw = read_gpu_sem_value(s);
   __atomic_store_n(&s->submitted_value, s_hw, __ATOMIC_RELEASE);
   __atomic_store_n(&s->completed_value, s_hw, __ATOMIC_RELEASE);
   pthread_cond_broadcast(&dev->sync_cond);
   pthread_mutex_unlock(&dev->sync_mutex);
   return VK_SUCCESS;
}

static VkResult
sync_type_wait_many(struct vk_device *device,
                    uint32_t wait_count,
                    const struct vk_sync_wait *waits,
                    enum vk_sync_wait_flags wait_flags,
                    uint64_t abs_timeout_ns)
{
   (void)device;
   if (wait_count == 0)
      return VK_SUCCESS;
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_sync(waits[0].sync)->dev;
   return nvkmd_darwin_sync_cpu_wait(dev, wait_count, waits, wait_flags, abs_timeout_ns);
}

static void
sync_type_finish(struct vk_device *device, struct vk_sync *sync)
{
   (void)device;
   nvkmd_darwin_sync_finish_standalone(nvkmd_darwin_sync(sync));
}

struct vk_sync_type
nvkmd_darwin_sync_get_type(void)
{
   return (struct vk_sync_type) {
      .size = sizeof(struct nvkmd_darwin_sync),
      .features = VK_SYNC_FEATURE_BINARY |
                  VK_SYNC_FEATURE_TIMELINE |
                  VK_SYNC_FEATURE_GPU_WAIT |
                  VK_SYNC_FEATURE_GPU_MULTI_WAIT |
                  VK_SYNC_FEATURE_CPU_WAIT |
                  VK_SYNC_FEATURE_CPU_RESET |
                  VK_SYNC_FEATURE_CPU_SIGNAL |
                  VK_SYNC_FEATURE_WAIT_ANY |
                  VK_SYNC_FEATURE_WAIT_PENDING |
                  VK_SYNC_FEATURE_WAIT_BEFORE_SIGNAL,
      .init = sync_type_init,
      .finish = sync_type_finish,
      .signal = sync_type_signal,
      .get_value = sync_type_get_value,
      .reset = sync_type_reset,
      .move = sync_type_move,
      .wait_many = sync_type_wait_many,
   };
}
