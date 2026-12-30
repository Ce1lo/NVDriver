/*
 * nvkmd_darwin_dev.c
 * Logical GPU device over IOAccelerator.framework + NVSharedUserClient.
 * Owns StatusPage mapping, GPU semaphore slab, BAR1 WC budget, and device-lost state.
 *
 * Copyright © 2026 lzhoang2801. All rights reserved.
 */

#include "nvkmd_darwin.h"

#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t
host_monotonic_ns(void)
{
   static mach_timebase_info_data_t tb = { 0, 0 };
   if (tb.denom == 0)
      mach_timebase_info(&tb);
   const uint64_t t = mach_absolute_time();
   return (uint64_t)(((__uint128_t)t * tb.numer) / tb.denom);
}

void
nvkmd_darwin_dev_mark_lost(struct nvkmd_darwin_dev *dev)
{
   if (!dev)
      return;
   __atomic_store_n(&dev->device_lost, 1U, __ATOMIC_RELEASE);
   nvkmd_darwin_sync_notify_all(dev);
}

bool
nvkmd_darwin_dev_is_lost(struct nvkmd_darwin_dev *dev)
{
   if (!dev)
      return true;
   if (__atomic_load_n(&dev->device_lost, __ATOMIC_ACQUIRE) != 0U)
      return true;
   if (dev->status_page && dev->status_page->magic == NV_STATUS_PAGE_MAGIC) {
      const uint32_t gen = __atomic_load_n(&dev->status_page->channel_reset_gen, __ATOMIC_ACQUIRE);
      if (gen != dev->initial_reset_gen) {
         /* Lock-free store only: callers may hold dev->sync_mutex! */
         __atomic_store_n(&dev->device_lost, 1U, __ATOMIC_RELEASE);
         return true;
      }
   }
   return false;
}

bool
nvkmd_darwin_dev_alloc_sem_slot(struct nvkmd_darwin_dev *dev,
                                struct nvkmd_darwin_sem_slot *out_slot)
{
   if (!dev || !out_slot || !dev->sem_slab_cpu || !dev->sem_slab_gpu_va)
      return false;

   pthread_mutex_lock(&dev->sem_lock);
   const uint32_t word_count = NVKMD_DARWIN_SEM_SLAB_SLOTS / 64U;
   for (uint32_t w = 0; w < word_count; w++) {
      uint64_t free_mask = ~dev->sem_slot_bitmap[w];
      if (free_mask == 0ULL)
         continue;
      const uint32_t bit = (uint32_t)__builtin_ctzll(free_mask);
      dev->sem_slot_bitmap[w] |= (1ULL << bit);
      const uint32_t idx = w * 64U + bit;
      pthread_mutex_unlock(&dev->sem_lock);

      const uint64_t byte_off = (uint64_t)idx * 16ULL;
      volatile uint64_t *cpu = (volatile uint64_t *)(dev->sem_slab_cpu + byte_off);
      cpu[0] = 0ULL;
      cpu[1] = 0ULL;
      out_slot->slot_index = idx;
      out_slot->gpu_va = dev->sem_slab_gpu_va + byte_off;
      out_slot->cpu_ptr = cpu;
      return true;
   }
   pthread_mutex_unlock(&dev->sem_lock);
   return false;
}

void
nvkmd_darwin_dev_free_sem_slot(struct nvkmd_darwin_dev *dev,
                               const struct nvkmd_darwin_sem_slot *slot)
{
   if (!dev || !slot || slot->slot_index >= NVKMD_DARWIN_SEM_SLAB_SLOTS)
      return;
   pthread_mutex_lock(&dev->sem_lock);
   const uint32_t w = slot->slot_index / 64U;
   const uint32_t bit = slot->slot_index & 63U;
   dev->sem_slot_bitmap[w] &= ~(1ULL << bit);
   pthread_mutex_unlock(&dev->sem_lock);
}

VkResult
nvkmd_darwin_create_dev(struct nvkmd_pdev *_pdev,
                        struct vk_object_base *log_obj,
                        struct nvkmd_dev **dev_out)
{
   (void)log_obj;
   struct nvkmd_darwin_pdev *pdev = nvkmd_darwin_pdev(_pdev);
   const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();
   if (!ioa->available)
      return VK_ERROR_INITIALIZATION_FAILED;

   struct nvkmd_darwin_dev *dev = calloc(1, sizeof(*dev));
   if (!dev)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   dev->base.ops = &nvkmd_darwin_dev_ops;
   dev->base.pdev = &pdev->base;
   dev->base.va_start = pdev->hw_info.vaStart;
   dev->base.va_end = pdev->hw_info.replayVaEnd;

   list_inithead(&dev->base.mems);
   simple_mtx_init(&dev->base.mems_mutex, mtx_plain);
   pthread_mutex_init(&dev->sem_lock, NULL);
   pthread_mutex_init(&dev->sync_mutex, NULL);
   pthread_cond_init(&dev->sync_cond, NULL);

   /* Leave 25% BAR1 WC headroom for WindowServer / Metal compositor clients. */
   dev->bar1_wc_budget_B = (pdev->hw_info.bar1WcBudgetBytes * 3ULL) / 4ULL;
   dev->abi_version = pdev->hw_info.abiVersion;
   dev->spin_wait_us = 2000U;
   dev->l2_flush_mode = -1; /* auto: preserve Ada 24 MiB L2 on pure VRAM/BAR1 3D submits */
   {
      const char *env_spin = getenv("NVK_SPIN_WAIT_US");
      if (env_spin && env_spin[0]) {
         long v = strtol(env_spin, NULL, 10);
         if (v < 0)
            v = 0;
         if (v > 5000)
            v = 5000;
         dev->spin_wait_us = (uint32_t)v;
      }
      const char *env_l2 = getenv("NVK_L2_FLUSH");
      if (env_l2 && env_l2[0]) {
         if (strcmp(env_l2, "0") == 0)
            dev->l2_flush_mode = 0;
         else if (strcmp(env_l2, "1") == 0)
            dev->l2_flush_mode = 1;
      }
   }

   dev->service = nvkmd_darwin_find_accelerator_service(pdev->gpu_index, NULL);
   if (dev->service == IO_OBJECT_NULL) {
      fprintf(stderr, "nvkmd_darwin_create_dev: find_accelerator_service(%u) failed\n", pdev->gpu_index);
      goto fail;
   }

   dev->accel_dev = ioa->device_create_with_api(dev->service, "Vulkan");
   if (!dev->accel_dev) {
      fprintf(stderr, "nvkmd_darwin_create_dev: device_create_with_api failed\n");
      goto fail;
   }

   dev->accel_shared = ioa->shared_create(dev->accel_dev);
   if (!dev->accel_shared) {
      fprintf(stderr, "nvkmd_darwin_create_dev: shared_create failed\n");
      goto fail;
   }

   dev->shared_conn = ioa->shared_get_connect(dev->accel_shared);

   /* Map read-only NVSharedStatusPage for zero-syscall resetGen and PTIMER calibration. */
   NVAccelNewResourceArgsDarwin st_args;
   memset(&st_args, 0, sizeof(st_args));
   st_args.base.type = NV_IOACCEL_RES_TYPE_SYSMEM;
   st_args.base.sysmem_size = 4096;
   st_args.base.num_faces = 1;
   st_args.base.virtual_size = 4096;
   st_args.base.resident_size = 4096;
   st_args.nv_magic = NV_RES_ARGS_MAGIC;
   st_args.nv_flags = NV_RES_FLAG_STATUS_PAGE;

   dev->status_res = ioa->resource_create(dev->accel_shared, &st_args, sizeof(st_args));
   if (dev->status_res) {
      NVResourceInfoReturnDarwin info;
      memset(&info, 0, sizeof(info));
      if (ioa->resource_get_info(dev->status_res, &info, sizeof(info)) &&
          info.magic == NV_RES_INFO_MAGIC &&
          (info.flags & NV_RES_INFO_FLAG_STATUS_MAP) &&
          info.bar1_user_va != 0) {
         const NVSharedStatusPageDarwin *sp = (const NVSharedStatusPageDarwin *)(uintptr_t)info.bar1_user_va;
         if (sp->magic == NV_STATUS_PAGE_MAGIC && sp->version == NV_STATUS_PAGE_VERSION) {
            dev->status_page = sp;
            dev->initial_reset_gen = __atomic_load_n(&sp->channel_reset_gen, __ATOMIC_ACQUIRE);
         }
      }
   }

   /* Allocate & pin the 64 KiB GPU-visible 64-bit semaphore slab (4096 x 16-byte slots). */
   const uint64_t sem_bytes = NVKMD_DARWIN_SEM_SLAB_SLOTS * 16ULL;
   NVAccelNewResourceArgsDarwin sem_args;
   memset(&sem_args, 0, sizeof(sem_args));
   sem_args.base.type = NV_IOACCEL_RES_TYPE_SYSMEM;
   sem_args.base.cache_mode = NV_IOACCEL_CACHE_MODE_WB;
   sem_args.base.width = 1;
   sem_args.base.height = 1;
   sem_args.base.depth = 1;
   sem_args.base.sysmem_size = sem_bytes;
   sem_args.base.num_faces = 1;
   sem_args.base.num_levels = 1;
   sem_args.base.bpp = 1;
   sem_args.base.flags = NV_IOACCEL_RES_FLAGS_DEFAULT;
   sem_args.base.alignment = 0;
   sem_args.base.resident_size = sem_bytes;
   if (dev->abi_version >= 2U) {
      sem_args.nv_magic = NV_RES_ARGS_MAGIC;
      sem_args.nv_flags = NV_RES_FLAG_PIN_RESIDENT;
   }

   dev->sem_slab_res = ioa->resource_create(dev->accel_shared, &sem_args,
                                            dev->abi_version >= 2U ? sizeof(sem_args) : sizeof(sem_args.base));
   if (!dev->sem_slab_res) {
      fprintf(stderr, "nvkmd_darwin_create_dev: sem_slab resource_create failed\n");
      goto fail;
   }

   dev->sem_slab_res_id = nvkmd_darwin_resource_get_id(dev->sem_slab_res);
   dev->sem_slab_cpu = (uint8_t *)ioa->resource_get_data_bytes(dev->sem_slab_res);
   if (!dev->sem_slab_res_id || !dev->sem_slab_cpu) {
      fprintf(stderr, "nvkmd_darwin_create_dev: sem_slab fields invalid (id=%u cpu=%p)\n",
              dev->sem_slab_res_id, dev->sem_slab_cpu);
      goto fail;
   }

   memset(dev->sem_slab_cpu, 0, sem_bytes);
   if (dev->abi_version < 2U) {
      IOReturn pin_kr = nvkmd_darwin_kabi_residency_pin(dev->shared_conn, &dev->sem_slab_res_id, 1U);
      if (pin_kr != kIOReturnSuccess) {
         fprintf(stderr, "nvkmd_darwin_create_dev: sem_slab residency_pin(id=%u) failed kr=0x%x\n",
                 dev->sem_slab_res_id, pin_kr);
         goto fail;
      }
   }

   /* Permanently map sem_slab into the explicit NVK VA space so GMMU PTEs stay committed
    * across all queues without relying on IOAccelResource::prepare() of the automatic VA. */
   {
      NVKernelVaReserveIn vreq;
      memset(&vreq, 0, sizeof(vreq));
      vreq.sizeBytes = sem_bytes;
      vreq.alignBytes = 4096ULL;
      vreq.flags = NV_KABI_VA_FLAG_GART | NV_KABI_VA_FLAG_PAGE_4KB;
      NVKernelVaReserveOut vresp;
      memset(&vresp, 0, sizeof(vresp));
      IOReturn vkr = nvkmd_darwin_kabi_va_reserve(dev->shared_conn, &vreq, &vresp);
      if (vkr != kIOReturnSuccess || !vresp.gpuVa || !vresp.vaHandleId) {
         fprintf(stderr, "nvkmd_darwin_create_dev: sem_slab va_reserve failed kr=0x%x\n", vkr);
         goto fail;
      }
      dev->sem_slab_va_handle = vresp.vaHandleId;
      dev->sem_slab_gpu_va = vresp.gpuVa;

      NVKernelVaBindIn breq;
      memset(&breq, 0, sizeof(breq));
      breq.vaHandleId = dev->sem_slab_va_handle;
      breq.resourceId = dev->sem_slab_res_id;
      breq.rangeBytes = sem_bytes;
      breq.flags = NV_KABI_BIND_FLAG_PAGE_4KB;
      IOReturn bkr = nvkmd_darwin_kabi_va_bind(dev->shared_conn, &breq);
      if (bkr != kIOReturnSuccess) {
         fprintf(stderr, "nvkmd_darwin_create_dev: sem_slab va_bind failed kr=0x%x\n", bkr);
         goto fail;
      }
   }

   dev->completion_dq = dispatch_queue_create("com.lzhoang2801.nvkmd_darwin.completion",
                                              DISPATCH_QUEUE_SERIAL);
   if (!dev->completion_dq)
      goto fail;

   *dev_out = &dev->base;
   return VK_SUCCESS;

fail:
   if (dev->completion_dq)
      dispatch_release(dev->completion_dq);
   if (dev->sem_slab_va_handle && dev->shared_conn) {
      (void)nvkmd_darwin_kabi_va_free(dev->shared_conn, dev->sem_slab_va_handle);
      dev->sem_slab_va_handle = 0;
   }
   if (dev->sem_slab_res) {
      if (dev->abi_version < 2U && dev->shared_conn && dev->sem_slab_res_id)
         (void)nvkmd_darwin_kabi_residency_unpin(dev->shared_conn, &dev->sem_slab_res_id, 1U);
      ioa->resource_release(dev->sem_slab_res);
   }
   if (dev->status_res)
      ioa->resource_release(dev->status_res);
   if (dev->accel_shared)
      ioa->shared_release(dev->accel_shared);
   if (dev->accel_dev)
      ioa->device_release(dev->accel_dev);
   if (dev->service != IO_OBJECT_NULL)
      IOObjectRelease(dev->service);
   pthread_cond_destroy(&dev->sync_cond);
   pthread_mutex_destroy(&dev->sync_mutex);
   pthread_mutex_destroy(&dev->sem_lock);
   simple_mtx_destroy(&dev->base.mems_mutex);
   free(dev);
   return VK_ERROR_INITIALIZATION_FAILED;
}

static void
nvkmd_darwin_dev_destroy(struct nvkmd_dev *_dev)
{
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_dev);
   const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();

   nvkmd_darwin_dev_mark_lost(dev);

   if (dev->completion_dq) {
      dispatch_sync(dev->completion_dq, ^{});
      dispatch_release(dev->completion_dq);
   }
   if (dev->sem_slab_va_handle && dev->shared_conn) {
      (void)nvkmd_darwin_kabi_va_free(dev->shared_conn, dev->sem_slab_va_handle);
      dev->sem_slab_va_handle = 0;
   }
   if (dev->sem_slab_res) {
      if (dev->abi_version < 2U && dev->shared_conn && dev->sem_slab_res_id)
         (void)nvkmd_darwin_kabi_residency_unpin(dev->shared_conn, &dev->sem_slab_res_id, 1U);
      ioa->resource_release(dev->sem_slab_res);
   }
   if (dev->status_res)
      ioa->resource_release(dev->status_res);
   if (dev->accel_shared)
      ioa->shared_release(dev->accel_shared);
   if (dev->accel_dev)
      ioa->device_release(dev->accel_dev);
   if (dev->service != IO_OBJECT_NULL)
      IOObjectRelease(dev->service);

   pthread_cond_destroy(&dev->sync_cond);
   pthread_mutex_destroy(&dev->sync_mutex);
   pthread_mutex_destroy(&dev->sem_lock);
   simple_mtx_destroy(&dev->base.mems_mutex);
   free(dev);
}

static uint64_t
nvkmd_darwin_dev_get_gpu_timestamp(struct nvkmd_dev *_dev)
{
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_dev);

   /* Ultra-fast lockless seqlock read from calibrated NVSharedStatusPage when valid. */
   if (dev->status_page && dev->status_page->magic == NV_STATUS_PAGE_MAGIC) {
      for (int tries = 0; tries < 4; tries++) {
         const uint32_t s1 = __atomic_load_n(&dev->status_page->ptimer_seq, __ATOMIC_ACQUIRE);
         if (s1 & 1U)
            continue;
         const uint64_t calib_host = dev->status_page->ptimer_calib_host_ns;
         const uint64_t calib_gpu = dev->status_page->ptimer_calib_gpu_ns;
         __atomic_thread_fence(__ATOMIC_ACQUIRE);
         const uint32_t s2 = __atomic_load_n(&dev->status_page->ptimer_seq, __ATOMIC_ACQUIRE);
         if (s1 == s2 && calib_gpu != 0 && calib_host != 0) {
            const uint64_t now_host = host_monotonic_ns();
            if (now_host >= calib_host)
               return calib_gpu + (now_host - calib_host);
            return calib_gpu;
         }
      }
   }

   /* Direct kernel PTIMER read fallback. */
   uint64_t gpu_ns = 0;
   if (nvkmd_darwin_kabi_read_ptimer(dev->shared_conn, &gpu_ns) == kIOReturnSuccess)
      return gpu_ns;
   return host_monotonic_ns();
}

static int
nvkmd_darwin_dev_get_drm_fd(struct nvkmd_dev *_dev)
{
   (void)_dev;
   return -1;
}

const struct nvkmd_dev_ops nvkmd_darwin_dev_ops = {
   .destroy = nvkmd_darwin_dev_destroy,
   .get_gpu_timestamp = nvkmd_darwin_dev_get_gpu_timestamp,
   .get_drm_fd = nvkmd_darwin_dev_get_drm_fd,
   .alloc_mem = nvkmd_darwin_alloc_mem,
   .alloc_tiled_mem = nvkmd_darwin_alloc_tiled_mem,
   .import_dma_buf = nvkmd_darwin_import_dma_buf,
   .alloc_va = nvkmd_darwin_alloc_va,
   .create_ctx = nvkmd_darwin_create_ctx,
};
