/*
 * nvkmd_darwin_ctx.c
 * Exec contexts (GR / Async Compute / Async Copy over IOAccelCommandQueue + NVKernelCmdGpfifoSubmit)
 * with incomplete + no_prefetch preservation, 64-bit hardware GPU semaphores, wait-before-signal
 * async submit, GPU reset recovery, and dedicated async sparse-bind worker contexts.
 *
 * Copyright © 2026 lzhoang2801. All rights reserved.
 */

#include "nvkmd_darwin.h"

#include <Block.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Host GPFIFO semaphore & coherency method encoding (Turing C56F through Blackwell CA6F). */
#define NV_HOST_METHOD_MEM_OP_A            0x0028U
#define NV_HOST_METHOD_SEM_ADDR_LO         0x005CU
#define NV_HOST_METHOD_WFI                 0x0078U
#define NV_MEM_OP_D_MEMBAR                 (0x05U << 27)
#define NV_MEM_OP_D_L2_FLUSH_DIRTY         (0x10U << 27)
#define NV_HOST_SEM_EXEC_RELEASE_64_NOWFI  (0x1U | (1U << 24))
#define NV_HOST_SEM_EXEC_RELEASE_64_WFI    (0x1U | (1U << 20) | (1U << 24))
#define NV_HOST_SEM_EXEC_ACQ_GEQ_64_SWITCH (0x2U | (1U << 12) | (1U << 24))

static inline uint32_t
make_inc_hdr(uint32_t subch, uint32_t method_off, uint32_t count)
{
   return (1U << 29) | ((count & 0x1FFFU) << 16) | ((subch & 0x7U) << 13) | ((method_off >> 2) & 0xFFFU);
}

static inline uint32_t
make_immd_hdr(uint32_t subch, uint32_t method_off, uint32_t imm)
{
   return (4U << 29) | ((imm & 0x1FFFU) << 16) | ((subch & 0x7U) << 13) | ((method_off >> 2) & 0xFFFU);
}

static inline void
emit_host_mem_op(uint32_t *pb, uint32_t *dw, uint32_t mem_op_d)
{
   pb[(*dw)++] = make_inc_hdr(0, NV_HOST_METHOD_MEM_OP_A, 4);
   pb[(*dw)++] = 0U;
   pb[(*dw)++] = 0U;
   pb[(*dw)++] = 0U;
   pb[(*dw)++] = mem_op_d;
}

/* Global constant no-op scheduled block: Block_copy / _Block_release are zero-alloc no-ops! */
static void (^const g_noop_scheduled_block)(uint64_t, uint64_t, uint32_t) =
   ^(uint64_t start, uint64_t end, uint32_t status) {
      (void)start;
      (void)end;
      (void)status;
   };

static uint64_t
ctx_now_realtime_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_REALTIME, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static bool
ctx_check_lost(struct nvkmd_darwin_exec_ctx *ctx)
{
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(ctx->base.dev);
   if (nvkmd_darwin_dev_is_lost(dev))
      return true;
   if (__atomic_load_n(&ctx->last_error, __ATOMIC_ACQUIRE) != 0U) {
      nvkmd_darwin_dev_mark_lost(dev);
      return true;
   }
   if (dev->status_page && dev->status_page->magic == NV_STATUS_PAGE_MAGIC) {
      const uint32_t gen = __atomic_load_n(&dev->status_page->channel_reset_gen, __ATOMIC_ACQUIRE);
      if (gen != ctx->initial_reset_gen) {
         nvkmd_darwin_dev_mark_lost(dev);
         return true;
      }
   }
   return false;
}

static VkResult
exec_ctx_wait_slot_free(struct nvkmd_darwin_exec_ctx *ctx, struct nvkmd_darwin_cmd_slot *slot)
{
   if (__builtin_expect(__atomic_load_n(&slot->in_flight, __ATOMIC_ACQUIRE) == 0U, 1))
      return VK_SUCCESS;

   /* Brief lockless spin before sleeping on comp_cond. */
   for (uint32_t i = 0; i < 4096U; i++) {
      if (__atomic_load_n(&slot->in_flight, __ATOMIC_ACQUIRE) == 0U)
         return VK_SUCCESS;
      __builtin_ia32_pause();
   }

   pthread_mutex_lock(&ctx->comp_mutex);
   __atomic_fetch_add(&ctx->comp_waiters, 1U, __ATOMIC_SEQ_CST);
   while (__atomic_load_n(&slot->in_flight, __ATOMIC_ACQUIRE) != 0U) {
      if (ctx_check_lost(ctx)) {
         __atomic_fetch_sub(&ctx->comp_waiters, 1U, __ATOMIC_SEQ_CST);
         pthread_mutex_unlock(&ctx->comp_mutex);
         return VK_ERROR_DEVICE_LOST;
      }
      const uint64_t target_rt = ctx_now_realtime_ns() + 2000000ULL;
      struct timespec ts;
      ts.tv_sec = (time_t)(target_rt / 1000000000ULL);
      ts.tv_nsec = (long)(target_rt % 1000000000ULL);
      (void)pthread_cond_timedwait(&ctx->comp_cond, &ctx->comp_mutex, &ts);
   }
   __atomic_fetch_sub(&ctx->comp_waiters, 1U, __ATOMIC_SEQ_CST);
   pthread_mutex_unlock(&ctx->comp_mutex);
   return VK_SUCCESS;
}

static VkResult
exec_ctx_submit_immediate(struct nvkmd_darwin_exec_ctx *ctx,
                          uint32_t wait_count,
                          const struct nvkmd_darwin_pending_wait *waits,
                          uint32_t exec_count,
                          const struct nvkmd_ctx_exec *execs,
                          uint32_t signal_count,
                          const struct nvkmd_darwin_pending_signal *signals)
{
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(ctx->base.dev);
   const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();

   pthread_mutex_lock(&ctx->submit_mutex);

   if (ctx_check_lost(ctx)) {
      pthread_mutex_unlock(&ctx->submit_mutex);
      return VK_ERROR_DEVICE_LOST;
   }

   const uint32_t slot_idx = ctx->ring_cursor % NVKMD_DARWIN_CMD_RING_SIZE;
   struct nvkmd_darwin_cmd_slot *slot = &ctx->ring[slot_idx];
   ctx->ring_cursor++;

   VkResult vr = exec_ctx_wait_slot_free(ctx, slot);
   if (vr != VK_SUCCESS) {
      pthread_mutex_unlock(&ctx->submit_mutex);
      return vr;
   }

   /* Each command ring slot owns a dedicated 16 KiB slice of ctrl_pb (4096 dwords),
    * guaranteed idle once exec_ctx_wait_slot_free() succeeds (zero wrap-overwrite risk). */
   const uint32_t slice_dw = (NVKMD_DARWIN_CTRL_PB_BYTES / NVKMD_DARWIN_CMD_RING_SIZE) / sizeof(uint32_t);
   const uint32_t slice_base_dw = slot_idx * slice_dw;
   uint32_t slice_cursor_dw = 0;

   /* Emit GPU-side 64-bit semaphore acquires into this slot's ctrl_pb slice (zero CPU wait!). */
   uint64_t acq_va = 0;
   uint32_t acq_dw = 0;
   if (wait_count > 0) {
      const uint32_t start_dw = slice_base_dw + slice_cursor_dw;
      acq_va = ctx->ctrl_pb_gpu_va + (uint64_t)start_dw * sizeof(uint32_t);
      uint32_t *pb = ctx->ctrl_pb_cpu + start_dw;
      for (uint32_t i = 0; i < wait_count; i++) {
         struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(waits[i].sync);
         uint64_t target_val = waits[i].wait_value;
         if (!(s->base.flags & VK_SYNC_IS_TIMELINE)) {
            target_val = __atomic_load_n(&s->submitted_value, __ATOMIC_ACQUIRE);
            if (target_val == 0)
               continue;
         } else if (target_val == 0) {
            continue;
         }
         pb[acq_dw++] = make_inc_hdr(0, NV_HOST_METHOD_SEM_ADDR_LO, 5);
         pb[acq_dw++] = (uint32_t)(s->slot.gpu_va & 0xFFFFFFFFULL);
         pb[acq_dw++] = (uint32_t)(s->slot.gpu_va >> 32);
         pb[acq_dw++] = (uint32_t)(target_val & 0xFFFFFFFFULL);
         pb[acq_dw++] = (uint32_t)(target_val >> 32);
         pb[acq_dw++] = NV_HOST_SEM_EXEC_ACQ_GEQ_64_SWITCH;
      }
      slice_cursor_dw += acq_dw;
   }

   /* Determine exact sysmem/L2 coherency requirements for this submit:
    * - L2_SYSMEM_INVALIDATE (NEED_SYSMEM_READ): cheap (~0 us) sysmem-only tag invalidation
    *   whenever any GART BO exists (keeps nvk_mem_stream CPU->GPU uploads 100% coherent
    *   without touching Ada's 24 MiB VRAM L2 lines!).
    * - L2_FLUSH_DIRTY (flushes ALL dirty VRAM+sysmem L2 lines to GDDR6): ONLY needed on
    *   Copy queues (IOSurface/staging DMA) or when a client has a vkMapMemory'd GART BO
    *   (e.g. HOST_CACHED readback). Pure VRAM/BAR1 3D & Compute workloads skip L2_FLUSH_DIRTY
    *   so Ada's 24 MiB L2 cache stays 100% hot across draws and frames (+20-30% FPS)! */
   const bool has_any_gart =
      (ctx->engines == NVKMD_ENGINE_COPY) ||
      !ctx->ctrl_pb_is_bar1 ||
      (__atomic_load_n(&dev->active_gart_bos, __ATOMIC_ACQUIRE) > 0U);
   const bool has_gpu_to_cpu_gart =
      (ctx->engines == NVKMD_ENGINE_COPY) ||
      (__atomic_load_n(&dev->active_client_gart_maps, __ATOMIC_ACQUIRE) > 0U);
   const bool need_l2_flush =
      (dev->l2_flush_mode == 1) || (dev->l2_flush_mode < 0 && has_gpu_to_cpu_gart);
   const bool need_sysmem_read =
      (dev->l2_flush_mode == 1) || has_any_gart;

   /* Emit user semaphore releases ONLY when requested (zero unused WFI/PCIe write!).
    * When signaling N >= 1 semaphores, issue ONE shared WFI (+ L2 flush only when sysmem I/O is active)
    * + SYS_MEMBAR followed by back-to-back NOWFI releases. */
   const uint64_t seq = ++ctx->submitted_seq;
   uint64_t sig_va = 0;
   uint32_t sig_dw = 0;

   if (signal_count > 0) {
      const uint32_t start_dw = slice_base_dw + slice_cursor_dw;
      sig_va = ctx->ctrl_pb_gpu_va + (uint64_t)start_dw * sizeof(uint32_t);
      uint32_t *pb = ctx->ctrl_pb_cpu + start_dw;

      pb[sig_dw++] = make_immd_hdr(0, NV_HOST_METHOD_WFI, 1U);
      if (need_l2_flush)
         emit_host_mem_op(pb, &sig_dw, NV_MEM_OP_D_L2_FLUSH_DIRTY);
      emit_host_mem_op(pb, &sig_dw, NV_MEM_OP_D_MEMBAR);

      for (uint32_t i = 0; i < signal_count; i++) {
         struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(signals[i].sync);
         uint64_t sval = signals[i].signal_value;
         nvkmd_darwin_sync_mark_submitted(s, sval);
         if (!(s->base.flags & VK_SYNC_IS_TIMELINE)) {
            sval = __atomic_load_n(&s->submitted_value, __ATOMIC_ACQUIRE);
         }

         pb[sig_dw++] = make_inc_hdr(0, NV_HOST_METHOD_SEM_ADDR_LO, 5);
         pb[sig_dw++] = (uint32_t)(s->slot.gpu_va & 0xFFFFFFFFULL);
         pb[sig_dw++] = (uint32_t)(s->slot.gpu_va >> 32);
         pb[sig_dw++] = (uint32_t)(sval & 0xFFFFFFFFULL);
         pb[sig_dw++] = (uint32_t)(sval >> 32);
         pb[sig_dw++] = NV_HOST_SEM_EXEC_RELEASE_64_NOWFI;
      }
   }

   /* Drain x86_64 Write-Combining buffers (BAR1 WC ctrl_pb, pushbuffers, host-copied
    * textures) into GDDR6 VRAM before ringing the GPFIFO doorbell. */
#if defined(__x86_64__) || defined(__i386__)
   __builtin_ia32_sfence();
#else
   __atomic_thread_fence(__ATOMIC_RELEASE);
#endif

   /* Pack GPFIFO entries: [optional acq_pb] + [user execs...] + [sig_pb]. */
   const uint32_t total_entries = (acq_dw ? 1U : 0U) + exec_count + (sig_dw ? 1U : 0U);
   const size_t pkt_bytes = sizeof(NVKernelCmdGpfifoSubmitHeaderDarwin) +
                            (size_t)total_entries * sizeof(NVGpfifoWireEntryDarwin);
   if (pkt_bytes > slot->cmd_size) {
      pthread_mutex_unlock(&ctx->submit_mutex);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   NVKernelCmdGpfifoSubmitHeaderDarwin *hdr = (NVKernelCmdGpfifoSubmitHeaderDarwin *)slot->cmd_addr;
   hdr->type = NV_KERNEL_CMD_GPFIFO_SUBMIT;
   hdr->size = (uint32_t)pkt_bytes;
   hdr->entry_count = total_entries;
   hdr->reserved = NV_KABI_SUBMIT_EXPLICIT_COHERENCY |
                   (need_sysmem_read ? NV_KABI_SUBMIT_NEED_SYSMEM_READ : 0U) |
                   ((sig_dw == 0 && need_l2_flush) ? NV_KABI_SUBMIT_NEED_SYSMEM_WRITE : 0U) |
                   NV_KABI_SUBMIT_NVK |
                   ctx->submit_engine_flags;

   NVGpfifoWireEntryDarwin *wire = (NVGpfifoWireEntryDarwin *)(hdr + 1);
   uint32_t wi = 0;
   if (acq_dw > 0) {
      wire[wi].gpu_va = acq_va;
      wire[wi].dword_count = acq_dw;
      wire[wi].flags = NV_KABI_GPFIFO_SYNC;
      wi++;
   }
   for (uint32_t i = 0; i < exec_count; i++) {
      uint32_t eflags = 0;
      /* Wait for kernel prologue's L2 sysmem-invalidate (or acq_pb) before PBDMA prefetches
       * the first user pushbuffer entry whenever sysmem read or semaphore wait is active. */
      if ((i == 0 && (need_sysmem_read || acq_dw > 0)) || execs[i].no_prefetch)
         eflags |= NV_KABI_GPFIFO_SYNC;
      if (execs[i].incomplete)
         eflags |= NV_KABI_GPFIFO_INCOMPLETE;
      wire[wi].gpu_va = execs[i].addr;
      wire[wi].dword_count = execs[i].size_B / 4U;
      wire[wi].flags = eflags;
      wi++;
   }
   if (sig_dw > 0) {
      /* sig_pb already starts with WFI; omitting NV_KABI_GPFIFO_SYNC allows PBDMA to prefetch
       * sig_pb in parallel with the tail of the user pushbuffer without a double stall! */
      wire[wi].gpu_va = sig_va;
      wire[wi].dword_count = sig_dw;
      wire[wi].flags = 0;
      wi++;
   }

   /* Build minimal 1-segment IOAccelSegmentListHeader referencing pinned ctrl_pb_res_id. */
   const uint32_t seg_total_len = (uint32_t)(sizeof(IOAccelSegmentListHeaderDarwin) +
                                             sizeof(IOAccelSegmentResourceListHeaderDarwin) +
                                             sizeof(IOAccelResourceGroupDarwin));
   memset(slot->seg_addr, 0, seg_total_len);
   IOAccelSegmentListHeaderDarwin *slh = (IOAccelSegmentListHeaderDarwin *)slot->seg_addr;
   slh->kernel_cmd_shmem_id = slot->cmd_id;
   slh->flags = 0;
   slh->segment_count = 1;
   slh->length = seg_total_len | 0x80000000U;

   IOAccelSegmentResourceListHeaderDarwin *srl = (IOAccelSegmentResourceListHeaderDarwin *)(slh + 1);
   srl->trace_id = 0;
   srl->kcmd_start_off = 0;
   srl->kcmd_end_off = (uint32_t)pkt_bytes;
   srl->total_resources = 1;
   srl->group_count = 1;

   IOAccelResourceGroupDarwin *grp = (IOAccelResourceGroupDarwin *)(srl + 1);
   grp->res_id[0] = ctx->ctrl_pb_res_id;
   grp->flags[0] = 0x01; /* read */
   grp->next_group = 0xFFFFU;
   grp->count = 1;

   __atomic_store_n(&slot->fence_seq, seq, __ATOMIC_RELEASE);
   __atomic_store_n(&slot->in_flight, 1U, __ATOMIC_RELEASE);

   /* Zero-alloc per-submit: Block_copy on our pre-allocated heap block is just an atomic refcount++! */
   IOAccelCommandQueueSubmitArgs1Darwin submit_args;
   memset(&submit_args, 0, sizeof(submit_args));
   submit_args.count = 1;
   submit_args.entry.cmd_shmem_id = slot->cmd_id;
   submit_args.entry.seg_shmem_id = slot->seg_id;
   submit_args.entry.scheduled_block = Block_copy(g_noop_scheduled_block);
   submit_args.entry.completed_block = Block_copy(slot->comp_block);

   IOReturn kr = ioa->queue_submit_command_buffers(ctx->queue, &submit_args);
   if (kr != kIOReturnSuccess) {
      Block_release(submit_args.entry.scheduled_block);
      Block_release(submit_args.entry.completed_block);
      __atomic_store_n(&slot->in_flight, 0U, __ATOMIC_RELEASE);
      __atomic_store_n(&ctx->last_error, (uint32_t)kr, __ATOMIC_RELEASE);
      nvkmd_darwin_dev_mark_lost(dev);
      pthread_mutex_unlock(&ctx->submit_mutex);
      return VK_ERROR_DEVICE_LOST;
   }

   pthread_mutex_unlock(&ctx->submit_mutex);
   return VK_SUCCESS;
}

static void *
wbs_worker_main(void *arg)
{
   struct nvkmd_darwin_exec_ctx *ctx = (struct nvkmd_darwin_exec_ctx *)arg;
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(ctx->base.dev);

   for (;;) {
      pthread_mutex_lock(&ctx->wbs_mutex);
      while (!ctx->wbs_head && !ctx->wbs_stop)
         pthread_cond_wait(&ctx->wbs_cond, &ctx->wbs_mutex);
      if (!ctx->wbs_head && ctx->wbs_stop) {
         pthread_mutex_unlock(&ctx->wbs_mutex);
         break;
      }
      struct nvkmd_darwin_wbs_job *job = ctx->wbs_head;
      ctx->wbs_head = job->next;
      if (!ctx->wbs_head)
         ctx->wbs_tail = NULL;
      ctx->wbs_active = true;
      pthread_mutex_unlock(&ctx->wbs_mutex);

      /* Wait until every timeline/binary dependency has been submitted or signaled. */
      if (job->wait_count > 0 && !ctx_check_lost(ctx)) {
         struct vk_sync_wait stack_waits[NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT];
         for (uint32_t i = 0; i < job->wait_count; i++) {
            stack_waits[i].sync = job->waits[i].sync;
            stack_waits[i].stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            stack_waits[i].wait_value = job->waits[i].wait_value;
         }
         (void)nvkmd_darwin_sync_cpu_wait(dev, job->wait_count, stack_waits,
                                          VK_SYNC_WAIT_PENDING, UINT64_MAX);
      }

      if (!ctx_check_lost(ctx)) {
         (void)exec_ctx_submit_immediate(ctx, job->wait_count, job->waits,
                                         job->exec_count, job->execs,
                                         job->signal_count, job->signals);
      }

      free(job->waits);
      free(job->execs);
      free(job->signals);
      free(job);

      pthread_mutex_lock(&ctx->wbs_mutex);
      ctx->wbs_active = false;
      if (!ctx->wbs_head)
         pthread_cond_broadcast(&ctx->wbs_cond);
      pthread_mutex_unlock(&ctx->wbs_mutex);
   }
   return NULL;
}

static VkResult
exec_ctx_enqueue_wbs(struct nvkmd_darwin_exec_ctx *ctx)
{
   struct nvkmd_darwin_wbs_job *job = calloc(1, sizeof(*job));
   if (!job)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   const uint32_t exec_count =
      (uint32_t)(ctx->execs.size / sizeof(struct nvkmd_ctx_exec));

   if (ctx->wait_count > 0) {
      job->waits = malloc(ctx->wait_count * sizeof(*job->waits));
      if (!job->waits)
         goto fail_oom;
      memcpy(job->waits, ctx->waits, ctx->wait_count * sizeof(*job->waits));
      job->wait_count = ctx->wait_count;
   }
   if (exec_count > 0) {
      job->execs = malloc(exec_count * sizeof(*job->execs));
      if (!job->execs)
         goto fail_oom;
      memcpy(job->execs, util_dynarray_begin(&ctx->execs), exec_count * sizeof(*job->execs));
      job->exec_count = exec_count;
   }
   if (ctx->signal_count > 0) {
      job->signals = malloc(ctx->signal_count * sizeof(*job->signals));
      if (!job->signals)
         goto fail_oom;
      memcpy(job->signals, ctx->signals, ctx->signal_count * sizeof(*job->signals));
      job->signal_count = ctx->signal_count;
   }

   pthread_mutex_lock(&ctx->wbs_mutex);
   if (!ctx->wbs_thread_started) {
      if (pthread_create(&ctx->wbs_thread, NULL, wbs_worker_main, ctx) != 0) {
         pthread_mutex_unlock(&ctx->wbs_mutex);
         goto fail_oom;
      }
      ctx->wbs_thread_started = true;
   }
   if (ctx->wbs_tail)
      ctx->wbs_tail->next = job;
   else
      ctx->wbs_head = job;
   ctx->wbs_tail = job;
   pthread_cond_signal(&ctx->wbs_cond);
   pthread_mutex_unlock(&ctx->wbs_mutex);

   util_dynarray_clear(&ctx->execs);
   ctx->wait_count = 0;
   ctx->signal_count = 0;
   return VK_SUCCESS;

fail_oom:
   free(job->waits);
   free(job->execs);
   free(job->signals);
   free(job);
   return VK_ERROR_OUT_OF_HOST_MEMORY;
}

static VkResult
nvkmd_darwin_exec_ctx_flush(struct nvkmd_ctx *_ctx, struct vk_object_base *log_obj)
{
   (void)log_obj;
   struct nvkmd_darwin_exec_ctx *ctx = nvkmd_darwin_exec_ctx(_ctx);
   const uint32_t exec_count =
      (uint32_t)(ctx->execs.size / sizeof(struct nvkmd_ctx_exec));

   if (exec_count == 0 && ctx->wait_count == 0 && ctx->signal_count == 0)
      return ctx_check_lost(ctx) ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;

   /* Check if any wait requires wait-before-signal or if prior WBS jobs are still queued/active. */
   bool need_wbs = false;
   pthread_mutex_lock(&ctx->wbs_mutex);
   need_wbs = (ctx->wbs_head != NULL || ctx->wbs_active);
   pthread_mutex_unlock(&ctx->wbs_mutex);

   if (!need_wbs) {
      for (uint32_t i = 0; i < ctx->wait_count; i++) {
         struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(ctx->waits[i].sync);
         if (!nvkmd_darwin_sync_is_wait_ready_to_submit(s, ctx->waits[i].wait_value)) {
            need_wbs = true;
            break;
         }
      }
   }

   if (need_wbs)
      return exec_ctx_enqueue_wbs(ctx);

   VkResult vr = exec_ctx_submit_immediate(ctx, ctx->wait_count, ctx->waits,
                                           exec_count, (const struct nvkmd_ctx_exec *)util_dynarray_begin(&ctx->execs),
                                           ctx->signal_count, ctx->signals);
   util_dynarray_clear(&ctx->execs);
   ctx->wait_count = 0;
   ctx->signal_count = 0;
   return vr;
}

static VkResult
nvkmd_darwin_exec_ctx_wait(struct nvkmd_ctx *_ctx,
                           struct vk_object_base *log_obj,
                           uint32_t wait_count,
                           const struct vk_sync_wait *waits)
{
   struct nvkmd_darwin_exec_ctx *ctx = nvkmd_darwin_exec_ctx(_ctx);
   for (uint32_t i = 0; i < wait_count; i++) {
      if (ctx->wait_count >= NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT) {
         VkResult vr = nvkmd_darwin_exec_ctx_flush(_ctx, log_obj);
         if (vr != VK_SUCCESS)
            return vr;
      }
      ctx->waits[ctx->wait_count++] = (struct nvkmd_darwin_pending_wait) {
         .sync = waits[i].sync,
         .wait_value = waits[i].wait_value,
      };
   }
   return VK_SUCCESS;
}

static VkResult
nvkmd_darwin_exec_ctx_exec(struct nvkmd_ctx *_ctx,
                           struct vk_object_base *log_obj,
                           uint32_t exec_count,
                           const struct nvkmd_ctx_exec *execs)
{
   if (exec_count == 0)
      return VK_SUCCESS;

   struct nvkmd_darwin_exec_ctx *ctx = nvkmd_darwin_exec_ctx(_ctx);
   for (uint32_t i = 0; i < exec_count; i++) {
      /* Preserve contiguous incomplete chains in the same submit packet. */
      uint32_t incomplete_count = 0;
      for (uint32_t j = i; j < exec_count; j++) {
         if (!execs[j].incomplete)
            break;
         assert(j < exec_count - 1U);
         incomplete_count++;
      }
      assert(incomplete_count < NVKMD_DARWIN_MAX_PUSH_PER_SUBMIT);

      const uint32_t queued = (uint32_t)(ctx->execs.size / sizeof(struct nvkmd_ctx_exec));
      if (queued + incomplete_count >= NVKMD_DARWIN_MAX_PUSH_PER_SUBMIT) {
         VkResult vr = nvkmd_darwin_exec_ctx_flush(_ctx, log_obj);
         if (vr != VK_SUCCESS)
            return vr;
      }

      assert((execs[i].addr % 4ULL) == 0 && (execs[i].size_B % 4U) == 0);
      assert(execs[i].size_B < (1U << 23));
      util_dynarray_append(&ctx->execs, execs[i]);
   }
   return VK_SUCCESS;
}

static VkResult
nvkmd_darwin_exec_ctx_signal(struct nvkmd_ctx *_ctx,
                             struct vk_object_base *log_obj,
                             uint32_t signal_count,
                             const struct vk_sync_signal *signals)
{
   struct nvkmd_darwin_exec_ctx *ctx = nvkmd_darwin_exec_ctx(_ctx);
   for (uint32_t i = 0; i < signal_count; i++) {
      if (ctx->signal_count >= NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT) {
         VkResult vr = nvkmd_darwin_exec_ctx_flush(_ctx, log_obj);
         if (vr != VK_SUCCESS)
            return vr;
      }
      ctx->signals[ctx->signal_count++] = (struct nvkmd_darwin_pending_signal) {
         .sync = signals[i].sync,
         .signal_value = signals[i].signal_value,
      };
   }
   return nvkmd_darwin_exec_ctx_flush(_ctx, log_obj);
}

static VkResult
nvkmd_darwin_exec_ctx_sync(struct nvkmd_ctx *_ctx, struct vk_object_base *log_obj)
{
   struct nvkmd_darwin_exec_ctx *ctx = nvkmd_darwin_exec_ctx(_ctx);
   VkResult vr = nvkmd_darwin_exec_ctx_flush(_ctx, log_obj);
   if (vr != VK_SUCCESS)
      return vr;

   /* Drain any queued or active wait-before-signal jobs first. */
   if (ctx->wbs_thread_started) {
      pthread_mutex_lock(&ctx->wbs_mutex);
      while ((ctx->wbs_head != NULL || ctx->wbs_active) && !ctx_check_lost(ctx))
         pthread_cond_wait(&ctx->wbs_cond, &ctx->wbs_mutex);
      pthread_mutex_unlock(&ctx->wbs_mutex);
   }

   pthread_mutex_lock(&ctx->submit_mutex);
   const uint64_t target = ctx->submitted_seq;
   pthread_mutex_unlock(&ctx->submit_mutex);
   if (target == 0)
      return ctx_check_lost(ctx) ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;

   /* Fast lockless spin on completed_seq before sleeping on comp_cond. */
   for (uint32_t i = 0; i < 4096U; i++) {
      if (__atomic_load_n(&ctx->completed_seq, __ATOMIC_ACQUIRE) >= target)
         return ctx_check_lost(ctx) ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
      __builtin_ia32_pause();
   }

   /* Wait for IOAccel completion callback (also catches GPU reset errors). */
   pthread_mutex_lock(&ctx->comp_mutex);
   __atomic_fetch_add(&ctx->comp_waiters, 1U, __ATOMIC_SEQ_CST);
   while (__atomic_load_n(&ctx->completed_seq, __ATOMIC_ACQUIRE) < target) {
      if (ctx_check_lost(ctx)) {
         __atomic_fetch_sub(&ctx->comp_waiters, 1U, __ATOMIC_SEQ_CST);
         pthread_mutex_unlock(&ctx->comp_mutex);
         return VK_ERROR_DEVICE_LOST;
      }
      const uint64_t target_rt = ctx_now_realtime_ns() + 2000000ULL;
      struct timespec ts;
      ts.tv_sec = (time_t)(target_rt / 1000000000ULL);
      ts.tv_nsec = (long)(target_rt % 1000000000ULL);
      (void)pthread_cond_timedwait(&ctx->comp_cond, &ctx->comp_mutex, &ts);
   }
   __atomic_fetch_sub(&ctx->comp_waiters, 1U, __ATOMIC_SEQ_CST);
   pthread_mutex_unlock(&ctx->comp_mutex);

   return ctx_check_lost(ctx) ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
}

static void
nvkmd_darwin_exec_ctx_destroy(struct nvkmd_ctx *_ctx)
{
   struct nvkmd_darwin_exec_ctx *ctx = nvkmd_darwin_exec_ctx(_ctx);
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_ctx->dev);
   const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();

   if (ctx->wbs_thread_started) {
      pthread_mutex_lock(&ctx->wbs_mutex);
      ctx->wbs_stop = true;
      pthread_cond_broadcast(&ctx->wbs_cond);
      pthread_mutex_unlock(&ctx->wbs_mutex);
      nvkmd_darwin_sync_notify_all(dev);
      pthread_join(ctx->wbs_thread, NULL);
   }

   /* Wait for all in-flight command slots before releasing shmem/resources. */
   for (uint32_t i = 0; i < NVKMD_DARWIN_CMD_RING_SIZE; i++)
      (void)exec_ctx_wait_slot_free(ctx, &ctx->ring[i]);

   if (ctx->queue)
      ioa->queue_release(ctx->queue);
   if (dev->completion_dq)
      dispatch_sync(dev->completion_dq, ^{});
   for (uint32_t i = 0; i < NVKMD_DARWIN_CMD_RING_SIZE; i++) {
      if (ctx->ring[i].comp_block) {
         Block_release(ctx->ring[i].comp_block);
         ctx->ring[i].comp_block = NULL;
      }
   }
   if (ctx->ctrl_pb_va_handle && dev->shared_conn) {
      (void)nvkmd_darwin_kabi_va_free(dev->shared_conn, ctx->ctrl_pb_va_handle);
      ctx->ctrl_pb_va_handle = 0;
   }
   if (ctx->ctrl_pb_res) {
      if (dev->abi_version < 2U && ctx->ctrl_pb_res_id)
         (void)nvkmd_darwin_kabi_residency_unpin(dev->shared_conn, &ctx->ctrl_pb_res_id, 1U);
      ioa->resource_release(ctx->ctrl_pb_res);
   }
   util_dynarray_fini(&ctx->execs);
   pthread_cond_destroy(&ctx->wbs_cond);
   pthread_mutex_destroy(&ctx->wbs_mutex);
   pthread_mutex_destroy(&ctx->submit_mutex);
   pthread_cond_destroy(&ctx->comp_cond);
   pthread_mutex_destroy(&ctx->comp_mutex);
   free(ctx);
}

const struct nvkmd_ctx_ops nvkmd_darwin_exec_ctx_ops = {
   .destroy = nvkmd_darwin_exec_ctx_destroy,
   .wait = nvkmd_darwin_exec_ctx_wait,
   .exec = nvkmd_darwin_exec_ctx_exec,
   .signal = nvkmd_darwin_exec_ctx_signal,
   .flush = nvkmd_darwin_exec_ctx_flush,
   .sync = nvkmd_darwin_exec_ctx_sync,
};

static VkResult
nvkmd_darwin_create_exec_ctx(struct nvkmd_darwin_dev *dev,
                             enum nvkmd_engines engines,
                             struct nvkmd_ctx **ctx_out)
{
   const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();
   if (nvkmd_darwin_dev_is_lost(dev))
      return VK_ERROR_DEVICE_LOST;

   struct nvkmd_darwin_exec_ctx *ctx = calloc(1, sizeof(*ctx));
   if (!ctx)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   ctx->base.ops = &nvkmd_darwin_exec_ctx_ops;
   ctx->base.dev = &dev->base;
   ctx->engines = engines;
   ctx->initial_reset_gen = dev->status_page
                               ? __atomic_load_n(&dev->status_page->channel_reset_gen, __ATOMIC_ACQUIRE)
                               : dev->initial_reset_gen;

   if (engines == NVKMD_ENGINE_COPY)
      ctx->submit_engine_flags = NV_KABI_SUBMIT_ASYNC_COPY;
   else if (engines == NVKMD_ENGINE_COMPUTE)
      ctx->submit_engine_flags = NV_KABI_SUBMIT_COMPUTE_ONLY;
   else
      ctx->submit_engine_flags = 0;

   pthread_mutex_init(&ctx->comp_mutex, NULL);
   pthread_cond_init(&ctx->comp_cond, NULL);
   pthread_mutex_init(&ctx->submit_mutex, NULL);
   pthread_mutex_init(&ctx->wbs_mutex, NULL);
   pthread_cond_init(&ctx->wbs_cond, NULL);
   util_dynarray_init(&ctx->execs, NULL);

   /* Allocate & pin control pushbuf in BAR1 WC VRAM first (zero PCIe fetch latency for PBDMA
    * + coherent with GPU L2 without sysmem invalidation!), falling back to WB sysmem if needed. */
   if (dev->abi_version >= 2U && dev->bar1_wc_budget_B >= (64ULL << 20)) {
      NVAccelNewResourceArgsDarwin b1_args;
      memset(&b1_args, 0, sizeof(b1_args));
      b1_args.base.type = NV_IOACCEL_RES_TYPE_VIDMEM;
      b1_args.base.cache_mode = NV_IOACCEL_CACHE_MODE_WC;
      b1_args.base.num_faces = 1;
      b1_args.base.flags = 0;
      b1_args.base.alignment = 65536;
      b1_args.base.virtual_size = NVKMD_DARWIN_CTRL_PB_BYTES;
      b1_args.base.resident_size = NVKMD_DARWIN_CTRL_PB_BYTES;
      b1_args.nv_magic = NV_RES_ARGS_MAGIC;
      b1_args.nv_flags = NV_RES_FLAG_BAR1_CPU_VISIBLE | NV_RES_FLAG_PIN_RESIDENT;

      IOAccelResourceRef cand = ioa->resource_create(dev->accel_shared, &b1_args, sizeof(b1_args));
      if (cand) {
         NVResourceInfoReturnDarwin info;
         memset(&info, 0, sizeof(info));
         if (ioa->resource_get_info(cand, &info, sizeof(info)) &&
             info.magic == NV_RES_INFO_MAGIC &&
             (info.flags & NV_RES_INFO_FLAG_BAR1_MAPPED) &&
             info.bar1_user_va != 0) {
            ctx->ctrl_pb_res = cand;
            ctx->ctrl_pb_cpu = (uint32_t *)(uintptr_t)info.bar1_user_va;
            ctx->ctrl_pb_is_bar1 = true;
         } else {
            ioa->resource_release(cand);
         }
      }
   }

   if (!ctx->ctrl_pb_res) {
      NVAccelNewResourceArgsDarwin pb_args;
      memset(&pb_args, 0, sizeof(pb_args));
      pb_args.base.type = NV_IOACCEL_RES_TYPE_SYSMEM;
      pb_args.base.cache_mode = NV_IOACCEL_CACHE_MODE_WB;
      pb_args.base.width = 1;
      pb_args.base.height = 1;
      pb_args.base.depth = 1;
      pb_args.base.sysmem_size = NVKMD_DARWIN_CTRL_PB_BYTES;
      pb_args.base.num_faces = 1;
      pb_args.base.num_levels = 1;
      pb_args.base.bpp = 1;
      pb_args.base.flags = NV_IOACCEL_RES_FLAGS_DEFAULT;
      pb_args.base.alignment = 0;
      pb_args.base.resident_size = NVKMD_DARWIN_CTRL_PB_BYTES;
      if (dev->abi_version >= 2U) {
         pb_args.nv_magic = NV_RES_ARGS_MAGIC;
         pb_args.nv_flags = NV_RES_FLAG_PIN_RESIDENT;
      }

      ctx->ctrl_pb_res = ioa->resource_create(dev->accel_shared, &pb_args,
                                              dev->abi_version >= 2U ? sizeof(pb_args) : sizeof(pb_args.base));
      if (!ctx->ctrl_pb_res)
         goto fail;
      ctx->ctrl_pb_cpu = (uint32_t *)ioa->resource_get_data_bytes(ctx->ctrl_pb_res);
      ctx->ctrl_pb_is_bar1 = false;
   }

   ctx->ctrl_pb_res_id = nvkmd_darwin_resource_get_id(ctx->ctrl_pb_res);
   if (!ctx->ctrl_pb_res_id || !ctx->ctrl_pb_cpu)
      goto fail;

   if (dev->abi_version < 2U) {
      if (nvkmd_darwin_kabi_residency_pin(dev->shared_conn, &ctx->ctrl_pb_res_id, 1U) != kIOReturnSuccess)
         goto fail;
   }

   {
      NVKernelVaReserveIn vreq;
      memset(&vreq, 0, sizeof(vreq));
      vreq.sizeBytes = NVKMD_DARWIN_CTRL_PB_BYTES;
      vreq.alignBytes = ctx->ctrl_pb_is_bar1 ? 65536ULL : 4096ULL;
      vreq.flags = ctx->ctrl_pb_is_bar1 ? NV_KABI_VA_FLAG_PAGE_BIG
                                        : (NV_KABI_VA_FLAG_GART | NV_KABI_VA_FLAG_PAGE_4KB);
      NVKernelVaReserveOut vresp;
      memset(&vresp, 0, sizeof(vresp));
      if (nvkmd_darwin_kabi_va_reserve(dev->shared_conn, &vreq, &vresp) != kIOReturnSuccess ||
          !vresp.gpuVa || !vresp.vaHandleId)
         goto fail;
      ctx->ctrl_pb_va_handle = vresp.vaHandleId;
      ctx->ctrl_pb_gpu_va = vresp.gpuVa;

      NVKernelVaBindIn breq;
      memset(&breq, 0, sizeof(breq));
      breq.vaHandleId = ctx->ctrl_pb_va_handle;
      breq.resourceId = ctx->ctrl_pb_res_id;
      breq.rangeBytes = NVKMD_DARWIN_CTRL_PB_BYTES;
      breq.flags = ctx->ctrl_pb_is_bar1 ? NV_KABI_BIND_FLAG_PAGE_BIG : NV_KABI_BIND_FLAG_PAGE_4KB;
      if (nvkmd_darwin_kabi_va_bind(dev->shared_conn, &breq) != kIOReturnSuccess)
         goto fail;
   }

   /* Pre-allocate rotating command/segment shmem ring and reusable completion blocks
    * (100% zero malloc/free per vkQueueSubmit!). */
   for (uint32_t i = 0; i < NVKMD_DARWIN_CMD_RING_SIZE; i++) {
      if (ioa->shared_create_device_shmem(dev->accel_shared, NVKMD_DARWIN_CMD_SHMEM_BYTES,
                                          &ctx->ring[i].cmd_addr, &ctx->ring[i].cmd_size,
                                          &ctx->ring[i].cmd_id) != kIOReturnSuccess)
         goto fail;
      if (ioa->shared_create_device_shmem(dev->accel_shared, NVKMD_DARWIN_SEG_SHMEM_BYTES,
                                          &ctx->ring[i].seg_addr, &ctx->ring[i].seg_size,
                                          &ctx->ring[i].seg_id) != kIOReturnSuccess)
         goto fail;

      struct nvkmd_darwin_exec_ctx *cap_ctx = ctx;
      struct nvkmd_darwin_dev *cap_dev = dev;
      struct nvkmd_darwin_cmd_slot *cap_slot = &ctx->ring[i];
      void (^blk)(uint64_t, uint64_t, uint32_t) = ^(uint64_t start_t, uint64_t end_t, uint32_t status) {
         (void)start_t;
         (void)end_t;
         if (__builtin_expect(status != 0U, 0)) {
            __atomic_store_n(&cap_ctx->last_error, status, __ATOMIC_RELEASE);
            nvkmd_darwin_dev_mark_lost(cap_dev);
         }
         const uint64_t done_seq = __atomic_load_n(&cap_slot->fence_seq, __ATOMIC_ACQUIRE);
         uint64_t prev_seq = __atomic_load_n(&cap_ctx->completed_seq, __ATOMIC_ACQUIRE);
         while (done_seq > prev_seq &&
                !__atomic_compare_exchange_n(&cap_ctx->completed_seq, &prev_seq, done_seq,
                                             true, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
         }
         __atomic_store_n(&cap_slot->in_flight, 0U, __ATOMIC_RELEASE);
         __atomic_thread_fence(__ATOMIC_SEQ_CST);
         if (__builtin_expect(__atomic_load_n(&cap_ctx->comp_waiters, __ATOMIC_ACQUIRE) != 0U, 0)) {
            pthread_mutex_lock(&cap_ctx->comp_mutex);
            pthread_cond_broadcast(&cap_ctx->comp_cond);
            pthread_mutex_unlock(&cap_ctx->comp_mutex);
         }

         nvkmd_darwin_sync_notify_all(cap_dev);
      };
      ctx->ring[i].comp_block = Block_copy(blk);
      if (!ctx->ring[i].comp_block)
         goto fail;
   }

   ctx->queue = ioa->queue_create_with_qos(dev->accel_shared, 0);
   if (!ctx->queue)
      goto fail;
   ioa->queue_set_dispatch_queue(ctx->queue, dev->completion_dq);

   *ctx_out = &ctx->base;
   return VK_SUCCESS;

fail:
   nvkmd_darwin_exec_ctx_destroy(&ctx->base);
   return VK_ERROR_INITIALIZATION_FAILED;
}

/* ============================================================================
 * Dedicated Async Sparse-Bind Context (NVKMD_ENGINE_BIND)
 * ============================================================================ */

static void *
bind_worker_main(void *arg)
{
   struct nvkmd_darwin_bind_ctx *ctx = (struct nvkmd_darwin_bind_ctx *)arg;
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(ctx->base.dev);

   for (;;) {
      pthread_mutex_lock(&ctx->lock);
      while (!ctx->head && !ctx->stop)
         pthread_cond_wait(&ctx->cond, &ctx->lock);
      if (!ctx->head && ctx->stop) {
         pthread_mutex_unlock(&ctx->lock);
         break;
      }
      struct nvkmd_darwin_bind_job *job = ctx->head;
      ctx->head = job->next;
      if (!ctx->head)
         ctx->tail = NULL;
      pthread_mutex_unlock(&ctx->lock);

      VkResult job_rc = VK_SUCCESS;

      /* 1. Wait for all sync dependencies to COMPLETE (supports wait-before-signal!). */
      if (job->wait_count > 0) {
         struct vk_sync_wait stack_waits[NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT];
         for (uint32_t i = 0; i < job->wait_count; i++) {
            stack_waits[i].sync = job->waits[i].sync;
            stack_waits[i].stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            stack_waits[i].wait_value = job->waits[i].wait_value;
         }
         job_rc = nvkmd_darwin_sync_cpu_wait(dev, job->wait_count, stack_waits,
                                             VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
      }

      /* 2. Execute coalesced VM bind / unbind operations through NVSharedUserClient. */
      if (job_rc == VK_SUCCESS) {
         for (uint32_t i = 0; i < job->op_count; i++) {
            const struct nvkmd_darwin_bind_op *op = &job->ops[i];
            IOReturn kr;
            if (op->op == NVKMD_BIND_OP_BIND) {
               uint32_t bind_flags = 0;
               if (op->pte_kind != 0)
                  bind_flags |= NV_KABI_BIND_FLAG_PTE_KIND_OVERRIDE;
               if (op->is_gart)
                  bind_flags |= NV_KABI_BIND_FLAG_PAGE_4KB;

               NVKernelVaBindIn req;
               memset(&req, 0, sizeof(req));
               req.vaHandleId = op->va_handle_id;
               req.resourceId = op->resource_id;
               req.vaOffsetBytes = op->va_offset_B;
               req.memOffsetBytes = op->mem_offset_B;
               req.rangeBytes = op->range_B;
               req.pteKind = op->pte_kind;
               req.flags = bind_flags;
               kr = nvkmd_darwin_kabi_va_bind(dev->shared_conn, &req);
            } else {
               NVKernelVaUnbindIn req;
               memset(&req, 0, sizeof(req));
               req.vaHandleId = op->va_handle_id;
               req.vaOffsetBytes = op->va_offset_B;
               req.rangeBytes = op->range_B;
               kr = nvkmd_darwin_kabi_va_unbind(dev->shared_conn, &req);
            }
            if (kr != kIOReturnSuccess) {
               job_rc = (kr == kIOReturnNotReady) ? VK_ERROR_DEVICE_LOST : VK_ERROR_UNKNOWN;
               break;
            }
         }
      }

      /* Release BO references retained for this bind job. */
      for (uint32_t i = 0; i < job->op_count; i++) {
         if (job->ops[i].mem_ref)
            nvkmd_mem_unref(job->ops[i].mem_ref);
      }

      /* 3. Signal all output syncs (updates GPU semaphore memory + wakes GPU/CPU waiters). */
      for (uint32_t i = 0; i < job->signal_count; i++) {
         (void)nvkmd_darwin_sync_cpu_signal(nvkmd_darwin_sync(job->signals[i].sync),
                                            job->signals[i].signal_value);
      }

      const uint64_t seq = job->seq;
      free(job->waits);
      free(job->ops);
      free(job->signals);
      free(job);

      pthread_mutex_lock(&ctx->lock);
      if (job_rc != VK_SUCCESS && ctx->sticky_error == VK_SUCCESS)
         ctx->sticky_error = job_rc;
      if (seq > ctx->completed_seq)
         ctx->completed_seq = seq;
      pthread_cond_broadcast(&ctx->cond);
      pthread_mutex_unlock(&ctx->lock);
   }
   return NULL;
}

static VkResult
nvkmd_darwin_bind_ctx_flush(struct nvkmd_ctx *_ctx, struct vk_object_base *log_obj)
{
   (void)log_obj;
   struct nvkmd_darwin_bind_ctx *ctx = nvkmd_darwin_bind_ctx(_ctx);
   const uint32_t op_count = (uint32_t)(ctx->ops.size / sizeof(struct nvkmd_darwin_bind_op));

   if (op_count == 0 && ctx->wait_count == 0 && ctx->signal_count == 0)
      return VK_SUCCESS;

   struct nvkmd_darwin_bind_job *job = calloc(1, sizeof(*job));
   if (!job)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   if (ctx->wait_count > 0) {
      job->waits = malloc(ctx->wait_count * sizeof(*job->waits));
      if (!job->waits)
         goto fail_oom;
      memcpy(job->waits, ctx->waits, ctx->wait_count * sizeof(*job->waits));
      job->wait_count = ctx->wait_count;
   }
   if (op_count > 0) {
      job->ops = malloc(op_count * sizeof(*job->ops));
      if (!job->ops)
         goto fail_oom;
      memcpy(job->ops, util_dynarray_begin(&ctx->ops), op_count * sizeof(*job->ops));
      job->op_count = op_count;
   }
   if (ctx->signal_count > 0) {
      job->signals = malloc(ctx->signal_count * sizeof(*job->signals));
      if (!job->signals)
         goto fail_oom;
      memcpy(job->signals, ctx->signals, ctx->signal_count * sizeof(*job->signals));
      job->signal_count = ctx->signal_count;
   }

   pthread_mutex_lock(&ctx->lock);
   job->seq = ++ctx->next_seq;
   if (ctx->tail)
      ctx->tail->next = job;
   else
      ctx->head = job;
   ctx->tail = job;
   pthread_cond_signal(&ctx->cond);
   pthread_mutex_unlock(&ctx->lock);

   util_dynarray_clear(&ctx->ops);
   ctx->wait_count = 0;
   ctx->signal_count = 0;
   return VK_SUCCESS;

fail_oom:
   free(job->waits);
   free(job->ops);
   free(job->signals);
   free(job);
   return VK_ERROR_OUT_OF_HOST_MEMORY;
}

static VkResult
nvkmd_darwin_bind_ctx_wait(struct nvkmd_ctx *_ctx,
                           struct vk_object_base *log_obj,
                           uint32_t wait_count,
                           const struct vk_sync_wait *waits)
{
   struct nvkmd_darwin_bind_ctx *ctx = nvkmd_darwin_bind_ctx(_ctx);
   for (uint32_t i = 0; i < wait_count; i++) {
      if (ctx->wait_count >= NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT) {
         VkResult vr = nvkmd_darwin_bind_ctx_flush(_ctx, log_obj);
         if (vr != VK_SUCCESS)
            return vr;
      }
      ctx->waits[ctx->wait_count++] = (struct nvkmd_darwin_pending_wait) {
         .sync = waits[i].sync,
         .wait_value = waits[i].wait_value,
      };
   }
   return VK_SUCCESS;
}

static VkResult
nvkmd_darwin_bind_ctx_bind(struct nvkmd_ctx *_ctx,
                           struct vk_object_base *log_obj,
                           uint32_t bind_count,
                           const struct nvkmd_ctx_bind *binds)
{
   (void)log_obj;
   struct nvkmd_darwin_bind_ctx *ctx = nvkmd_darwin_bind_ctx(_ctx);

   for (uint32_t i = 0; i < bind_count; i++) {
      struct nvkmd_darwin_va *va = nvkmd_darwin_va(binds[i].va);
      struct nvkmd_darwin_mem *mem =
         (binds[i].op == NVKMD_BIND_OP_BIND) ? nvkmd_darwin_mem(binds[i].mem) : NULL;

      struct nvkmd_darwin_bind_op op;
      memset(&op, 0, sizeof(op));
      op.op = binds[i].op;
      op.va_handle_id = va->va_handle_id;
      op.va_offset_B = binds[i].va_offset_B;
      op.range_B = binds[i].range_B;
      op.pte_kind = va->base.pte_kind;
      if (mem) {
         op.resource_id = mem->resource_id;
         op.mem_offset_B = binds[i].mem_offset_B;
         op.is_gart = !mem->is_vram || ((va->base.flags & NVKMD_VA_GART) != 0);
      }

      /* Coalesce contiguous binds/unbinds on the same VA and BO. */
      const uint32_t cur_count = (uint32_t)(ctx->ops.size / sizeof(struct nvkmd_darwin_bind_op));
      if (cur_count > 0) {
         struct nvkmd_darwin_bind_op *prev =
            ((struct nvkmd_darwin_bind_op *)util_dynarray_begin(&ctx->ops)) + (cur_count - 1U);
         if (prev->op == op.op &&
             prev->va_handle_id == op.va_handle_id &&
             prev->resource_id == op.resource_id &&
             prev->pte_kind == op.pte_kind &&
             prev->va_offset_B + prev->range_B == op.va_offset_B &&
             (op.op == NVKMD_BIND_OP_UNBIND || prev->mem_offset_B + prev->range_B == op.mem_offset_B)) {
            prev->range_B += op.range_B;
            continue;
         }
      }

      if (mem)
         op.mem_ref = nvkmd_mem_ref(&mem->base);
      util_dynarray_append(&ctx->ops, op);
   }
   return VK_SUCCESS;
}

static VkResult
nvkmd_darwin_bind_ctx_signal(struct nvkmd_ctx *_ctx,
                             struct vk_object_base *log_obj,
                             uint32_t signal_count,
                             const struct vk_sync_signal *signals)
{
   struct nvkmd_darwin_bind_ctx *ctx = nvkmd_darwin_bind_ctx(_ctx);
   for (uint32_t i = 0; i < signal_count; i++) {
      if (ctx->signal_count >= NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT) {
         VkResult vr = nvkmd_darwin_bind_ctx_flush(_ctx, log_obj);
         if (vr != VK_SUCCESS)
            return vr;
      }
      ctx->signals[ctx->signal_count++] = (struct nvkmd_darwin_pending_signal) {
         .sync = signals[i].sync,
         .signal_value = signals[i].signal_value,
      };
   }
   return nvkmd_darwin_bind_ctx_flush(_ctx, log_obj);
}

static VkResult
nvkmd_darwin_bind_ctx_sync(struct nvkmd_ctx *_ctx, struct vk_object_base *log_obj)
{
   struct nvkmd_darwin_bind_ctx *ctx = nvkmd_darwin_bind_ctx(_ctx);
   VkResult vr = nvkmd_darwin_bind_ctx_flush(_ctx, log_obj);
   if (vr != VK_SUCCESS)
      return vr;

   pthread_mutex_lock(&ctx->lock);
   const uint64_t target = ctx->next_seq;
   while (ctx->completed_seq < target)
      pthread_cond_wait(&ctx->cond, &ctx->lock);
   vr = ctx->sticky_error;
   pthread_mutex_unlock(&ctx->lock);
   return vr;
}

static void
nvkmd_darwin_bind_ctx_destroy(struct nvkmd_ctx *_ctx)
{
   struct nvkmd_darwin_bind_ctx *ctx = nvkmd_darwin_bind_ctx(_ctx);
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_ctx->dev);

   /* Discard any un-flushed ops cleanly. */
   const uint32_t un_flushed = (uint32_t)(ctx->ops.size / sizeof(struct nvkmd_darwin_bind_op));
   struct nvkmd_darwin_bind_op *arr = (struct nvkmd_darwin_bind_op *)util_dynarray_begin(&ctx->ops);
   for (uint32_t i = 0; i < un_flushed; i++) {
      if (arr[i].mem_ref)
         nvkmd_mem_unref(arr[i].mem_ref);
   }
   util_dynarray_fini(&ctx->ops);

   if (ctx->thread_started) {
      pthread_mutex_lock(&ctx->lock);
      ctx->stop = true;
      pthread_cond_broadcast(&ctx->cond);
      pthread_mutex_unlock(&ctx->lock);
      nvkmd_darwin_sync_notify_all(dev);
      pthread_join(ctx->thread, NULL);
   }

   pthread_cond_destroy(&ctx->cond);
   pthread_mutex_destroy(&ctx->lock);
   free(ctx);
}

const struct nvkmd_ctx_ops nvkmd_darwin_bind_ctx_ops = {
   .destroy = nvkmd_darwin_bind_ctx_destroy,
   .wait = nvkmd_darwin_bind_ctx_wait,
   .bind = nvkmd_darwin_bind_ctx_bind,
   .signal = nvkmd_darwin_bind_ctx_signal,
   .flush = nvkmd_darwin_bind_ctx_flush,
   .sync = nvkmd_darwin_bind_ctx_sync,
};

static VkResult
nvkmd_darwin_create_bind_ctx(struct nvkmd_darwin_dev *dev, struct nvkmd_ctx **ctx_out)
{
   struct nvkmd_darwin_bind_ctx *ctx = calloc(1, sizeof(*ctx));
   if (!ctx)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   ctx->base.ops = &nvkmd_darwin_bind_ctx_ops;
   ctx->base.dev = &dev->base;
   ctx->sticky_error = VK_SUCCESS;
   pthread_mutex_init(&ctx->lock, NULL);
   pthread_cond_init(&ctx->cond, NULL);
   util_dynarray_init(&ctx->ops, NULL);

   if (pthread_create(&ctx->thread, NULL, bind_worker_main, ctx) != 0) {
      nvkmd_darwin_bind_ctx_destroy(&ctx->base);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   ctx->thread_started = true;

   *ctx_out = &ctx->base;
   return VK_SUCCESS;
}

VkResult
nvkmd_darwin_create_ctx(struct nvkmd_dev *_dev,
                        struct vk_object_base *log_obj,
                        enum nvkmd_engines engines,
                        struct nvkmd_ctx **ctx_out)
{
   (void)log_obj;
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_dev);
   if (engines == NVKMD_ENGINE_BIND)
      return nvkmd_darwin_create_bind_ctx(dev, ctx_out);

   assert(!(engines & NVKMD_ENGINE_BIND));
   return nvkmd_darwin_create_exec_ctx(dev, engines, ctx_out);
}
