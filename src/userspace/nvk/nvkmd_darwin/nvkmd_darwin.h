/*
 * nvkmd_darwin.h
 * Native macOS NVKMD backend on IOAccelerator.framework -> NVGeForce -> NVRMOpenKPI.
 *
 * Copyright © 2026 lzhoang2801. All rights reserved.
 */
#ifndef NVKMD_DARWIN_H
#define NVKMD_DARWIN_H 1

#include "nvkmd/nvkmd.h"
#include "vk_sync.h"
#include "util/u_dynarray.h"
#include "util/list.h"

#include "NVGeForce/NVKernelDarwinABI.h"
#include "nvkmd_darwin_ioaccel.h"

#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NVKMD_DARWIN_MAX_PUSH_PER_SUBMIT 512U
#define NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT 64U
#define NVKMD_DARWIN_CMD_RING_SIZE 32U
#define NVKMD_DARWIN_SEM_SLAB_SLOTS 4096U
#define NVKMD_DARWIN_CTRL_PB_BYTES (512U * 1024U)
#define NVKMD_DARWIN_CMD_SHMEM_BYTES (64U * 1024U)
#define NVKMD_DARWIN_SEG_SHMEM_BYTES (16U * 1024U)

struct nvkmd_darwin_pdev {
   struct nvkmd_pdev base;

   uint32_t gpu_index;
   uint64_t registry_id;
   NVKernelDeviceInfoOut hw_info;

   struct vk_sync_type sync_type;
   const struct vk_sync_type *sync_types[2];
};

NVKMD_DECL_SUBCLASS(pdev, darwin);

struct nvkmd_darwin_sem_slot {
   uint32_t slot_index;
   uint64_t gpu_va;
   volatile uint64_t *cpu_ptr;
};

struct nvkmd_darwin_dev {
   struct nvkmd_dev base;

   io_service_t service;
   IOAccelDeviceRef accel_dev;
   IOAccelSharedRef accel_shared;
   io_connect_t shared_conn;

   /* Read-only kernel-updated status page (reset gen, PM gen, PTIMER calib) */
   IOAccelResourceRef status_res;
   const NVSharedStatusPageDarwin *status_page;
   uint32_t initial_reset_gen;

   /* BAR1 WC aperture budgeting (leaves headroom for WindowServer/Metal) */
   uint64_t bar1_wc_budget_B;
   uint64_t bar1_wc_used_B;

   /* Pinned GPU-visible 64-bit semaphore slab (NVSysMemory WB, snooped DMA, explicit VA) */
   IOAccelResourceRef sem_slab_res;
   uint32_t sem_slab_res_id;
   uint32_t sem_slab_va_handle;
   uint64_t sem_slab_gpu_va;
   uint8_t *sem_slab_cpu;
   uint64_t sem_slot_bitmap[NVKMD_DARWIN_SEM_SLAB_SLOTS / 64U];
   pthread_mutex_t sem_lock;

   /* Global sync condition variable for CPU/timeline/wait-before-signal wakeups */
   pthread_mutex_t sync_mutex;
   pthread_cond_t sync_cond;
   uint32_t sync_waiters;

   /* Atomic device-lost flag triggered by channel reset or kernel error */
   uint32_t device_lost;

   /* Kernel NVSharedUserClient ABI version, adaptive spin budget, and live GART tracking */
   uint32_t abi_version;
   uint32_t spin_wait_us;
   uint32_t active_gart_bos;         /* Any GART BO -> keep L2 sysmem-invalidate on prologue */
   uint32_t active_client_gart_maps; /* Client-mapped GART BOs -> flush dirty L2 on epilogue */
   int32_t l2_flush_mode; /* -1 = auto (preserve Ada 24 MiB L2 on pure VRAM/BAR1 3D), 0 = off, 1 = always */

   /* Dedicated serial dispatch queue for IOAccelCommandQueue completion IRQs */
   dispatch_queue_t completion_dq;
};

NVKMD_DECL_SUBCLASS(dev, darwin);

struct nvkmd_darwin_va {
   struct nvkmd_va base;
   uint32_t va_handle_id;
   uint32_t kabi_flags;
};

NVKMD_DECL_SUBCLASS(va, darwin);

struct nvkmd_darwin_mem {
   struct nvkmd_mem base;

   IOAccelResourceRef resource;
   uint32_t resource_id;
   uint64_t default_gpu_va;
   void *native_cpu_ptr;
   bool is_vram;
   bool is_bar1_wc;
   bool is_cpu_gart;
   uint32_t client_gart_map_count;
   bool pinned_resident;
   uint64_t bar1_charge_B;
   uint8_t pte_kind;
   uint16_t tile_mode;
};

NVKMD_DECL_SUBCLASS(mem, darwin);

struct nvkmd_darwin_sync {
   struct vk_sync base;

   struct nvkmd_darwin_dev *dev;
   struct nvkmd_darwin_sem_slot slot;

   /* submitted_value tracks the highest timeline value already submitted to a GPU
    * queue or signaled on CPU; completed_value tracks confirmed completion.
    * For binary syncs, value 0 = unsignaled, 1 = signaled. */
   uint64_t submitted_value;
   uint64_t completed_value;
   bool signaled_binary;
   bool pending_binary;
};

static inline struct nvkmd_darwin_sync *
nvkmd_darwin_sync(struct vk_sync *sync)
{
   return container_of(sync, struct nvkmd_darwin_sync, base);
}

struct nvkmd_darwin_cmd_slot {
   void *cmd_addr;
   uint32_t cmd_size;
   uint32_t cmd_id;

   void *seg_addr;
   uint32_t seg_size;
   uint32_t seg_id;

   uint64_t fence_seq;
   uint32_t in_flight;
   void *comp_block; /* Pre-allocated reusable completion block (zero alloc per submit) */
};

struct nvkmd_darwin_pending_wait {
   struct vk_sync *sync;
   uint64_t wait_value;
};

struct nvkmd_darwin_pending_signal {
   struct vk_sync *sync;
   uint64_t signal_value;
};

struct nvkmd_darwin_wbs_job {
   struct nvkmd_darwin_wbs_job *next;

   uint32_t wait_count;
   struct nvkmd_darwin_pending_wait *waits;

   uint32_t exec_count;
   struct nvkmd_ctx_exec *execs;

   uint32_t signal_count;
   struct nvkmd_darwin_pending_signal *signals;
};

struct nvkmd_darwin_exec_ctx {
   struct nvkmd_ctx base;

   enum nvkmd_engines engines;
   uint32_t submit_engine_flags;
   IOAccelCommandQueueRef queue;

   /* Pinned control pushbuf for GPU semaphore wait/signal packets (BAR1 WC VRAM preferred) */
   IOAccelResourceRef ctrl_pb_res;
   uint32_t ctrl_pb_res_id;
   uint32_t ctrl_pb_va_handle;
   uint64_t ctrl_pb_gpu_va;
   uint32_t *ctrl_pb_cpu;
   uint32_t ctrl_pb_cursor_dw;
   bool ctrl_pb_is_bar1;

   /* Rotating IOAccelDeviceShmem pairs */
   struct nvkmd_darwin_cmd_slot ring[NVKMD_DARWIN_CMD_RING_SIZE];
   uint32_t ring_cursor;

   /* Context completion sequence (driven by IOAccel completion IRQ) */
   uint64_t submitted_seq;
   uint64_t completed_seq;
   uint32_t last_error;
   uint32_t initial_reset_gen;
   uint32_t comp_waiters;
   pthread_mutex_t comp_mutex;
   pthread_cond_t comp_cond;

   /* Queued ops prior to flush() */
   struct nvkmd_darwin_pending_wait waits[NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT];
   uint32_t wait_count;
   struct nvkmd_darwin_pending_signal signals[NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT];
   uint32_t signal_count;
   struct util_dynarray execs;

   /* Serializes exec_ctx_submit_immediate() between main thread and WBS worker */
   pthread_mutex_t submit_mutex;

   /* Lazy wait-before-signal async submit worker */
   pthread_mutex_t wbs_mutex;
   pthread_cond_t wbs_cond;
   pthread_t wbs_thread;
   bool wbs_thread_started;
   bool wbs_active;
   bool wbs_stop;
   struct nvkmd_darwin_wbs_job *wbs_head;
   struct nvkmd_darwin_wbs_job *wbs_tail;
};

NVKMD_DECL_SUBCLASS(ctx, darwin_exec);

struct nvkmd_darwin_bind_op {
   enum nvkmd_bind_op op;
   uint32_t va_handle_id;
   uint32_t resource_id;
   uint64_t va_offset_B;
   uint64_t mem_offset_B;
   uint64_t range_B;
   uint8_t pte_kind;
   bool is_gart;
   struct nvkmd_mem *mem_ref; /* Retained until bind executes */
};

struct nvkmd_darwin_bind_job {
   struct nvkmd_darwin_bind_job *next;
   uint64_t seq;

   uint32_t wait_count;
   struct nvkmd_darwin_pending_wait *waits;

   uint32_t op_count;
   struct nvkmd_darwin_bind_op *ops;

   uint32_t signal_count;
   struct nvkmd_darwin_pending_signal *signals;
};

struct nvkmd_darwin_bind_ctx {
   struct nvkmd_ctx base;

   /* Pending batch prior to flush() */
   struct nvkmd_darwin_pending_wait waits[NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT];
   uint32_t wait_count;
   struct nvkmd_darwin_pending_signal signals[NVKMD_DARWIN_MAX_SYNCS_PER_SUBMIT];
   uint32_t signal_count;
   struct util_dynarray ops;

   /* Dedicated async bind worker thread (eliminates synchronous sparse-bind deadlocks) */
   pthread_mutex_t lock;
   pthread_cond_t cond;
   pthread_t thread;
   bool thread_started;
   bool stop;
   uint64_t next_seq;
   uint64_t completed_seq;
   VkResult sticky_error;
   struct nvkmd_darwin_bind_job *head;
   struct nvkmd_darwin_bind_job *tail;
};

NVKMD_DECL_SUBCLASS(ctx, darwin_bind);

/* Public entry points */
uint32_t nvkmd_darwin_enumerate_gpu_count(void);

/* Zero-copy WSI import staging (consumed by nvkmd_darwin_import_dma_buf via VkImportMemoryFdInfoKHR) */
int nvkmd_darwin_stage_userptr_fd(void *host_ptr, uint64_t size_B);
int nvkmd_darwin_stage_iosurface_fd(uint32_t surface_id, uint64_t size_B);
void nvkmd_darwin_unstage_fd(int fd);

VkResult nvkmd_darwin_try_create_pdev(uint32_t gpu_index,
                                      struct vk_object_base *log_obj,
                                      enum nvk_debug debug_flags,
                                      struct nvkmd_pdev **pdev_out);

/* Internal cross-file prototypes */
VkResult nvkmd_darwin_create_dev(struct nvkmd_pdev *pdev,
                                 struct vk_object_base *log_obj,
                                 struct nvkmd_dev **dev_out);

VkResult nvkmd_darwin_alloc_mem(struct nvkmd_dev *dev,
                                struct vk_object_base *log_obj,
                                uint64_t size_B, uint64_t align_B,
                                enum nvkmd_mem_flags flags,
                                struct nvkmd_mem **mem_out);

VkResult nvkmd_darwin_alloc_tiled_mem(struct nvkmd_dev *dev,
                                      struct vk_object_base *log_obj,
                                      uint64_t size_B, uint64_t align_B,
                                      uint8_t pte_kind, uint16_t tile_mode,
                                      enum nvkmd_mem_flags flags,
                                      struct nvkmd_mem **mem_out);

VkResult nvkmd_darwin_import_dma_buf(struct nvkmd_dev *dev,
                                     struct vk_object_base *log_obj,
                                     int fd, uint64_t va_align_B,
                                     struct nvkmd_mem **mem_out);

VkResult nvkmd_darwin_alloc_va(struct nvkmd_dev *dev,
                               struct vk_object_base *log_obj,
                               enum nvkmd_va_flags flags, uint8_t pte_kind,
                               uint64_t size_B, uint64_t align_B,
                               uint64_t fixed_addr, struct nvkmd_va **va_out);

VkResult nvkmd_darwin_create_ctx(struct nvkmd_dev *dev,
                                 struct vk_object_base *log_obj,
                                 enum nvkmd_engines engines,
                                 struct nvkmd_ctx **ctx_out);

/* Sync & semaphore slab helpers */
struct vk_device;
struct nvkmd_darwin_dev *nvkmd_darwin_sync_resolve_dev(struct vk_device *vk_dev);
struct vk_sync_type nvkmd_darwin_sync_get_type(void);
bool nvkmd_darwin_dev_alloc_sem_slot(struct nvkmd_darwin_dev *dev,
                                     struct nvkmd_darwin_sem_slot *out_slot);
void nvkmd_darwin_dev_free_sem_slot(struct nvkmd_darwin_dev *dev,
                                    const struct nvkmd_darwin_sem_slot *slot);

void nvkmd_darwin_release_va(struct nvkmd_darwin_dev *dev, uint32_t handle);
void nvkmd_darwin_dev_mark_lost(struct nvkmd_darwin_dev *dev);
bool nvkmd_darwin_dev_is_lost(struct nvkmd_darwin_dev *dev);

VkResult nvkmd_darwin_sync_init_standalone(struct nvkmd_darwin_dev *dev,
                                           struct nvkmd_darwin_sync *sync,
                                           enum vk_sync_flags flags,
                                           uint64_t initial_value);
void nvkmd_darwin_sync_finish_standalone(struct nvkmd_darwin_sync *sync);
VkResult nvkmd_darwin_sync_cpu_signal(struct nvkmd_darwin_sync *sync, uint64_t value);
VkResult nvkmd_darwin_sync_cpu_reset(struct nvkmd_darwin_sync *sync);
VkResult nvkmd_darwin_sync_cpu_get_value(struct nvkmd_darwin_sync *sync, uint64_t *value_out);
VkResult nvkmd_darwin_sync_cpu_wait(struct nvkmd_darwin_dev *dev,
                                    uint32_t wait_count,
                                    const struct vk_sync_wait *waits,
                                    enum vk_sync_wait_flags wait_flags,
                                    uint64_t abs_timeout_ns);
bool nvkmd_darwin_sync_is_wait_ready_to_submit(struct nvkmd_darwin_sync *sync, uint64_t wait_value);
void nvkmd_darwin_sync_mark_submitted(struct nvkmd_darwin_sync *sync, uint64_t signal_value);
void nvkmd_darwin_sync_mark_completed(struct nvkmd_darwin_sync *sync, uint64_t signal_value);
void nvkmd_darwin_sync_notify_all(struct nvkmd_darwin_dev *dev);

#ifdef __cplusplus
}
#endif

#endif /* NVKMD_DARWIN_H */
