/*
 * nvkmd_darwin_ioaccel.h
 * Typed C interface to Apple's IOAccelerator.framework and NVGeForce's NVSharedUserClient.
 *
 * Copyright © 2026 lzhoang2801. All rights reserved.
 */
#ifndef NVKMD_DARWIN_IOACCEL_H
#define NVKMD_DARWIN_IOACCEL_H 1

#include <dispatch/dispatch.h>
#include <IOKit/IOKitLib.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "NVGeForce/NVKernelDarwinABI.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void *IOAccelDeviceRef;
typedef void *IOAccelSharedRef;
typedef void *IOAccelResourceRef;
typedef void *IOAccelCommandQueueRef;

/* IOAccelerator.framework resource creation args (0x68 bytes base + 0x10 bytes NV vendor trailer). */
typedef struct IOAccelNewResourceArgsDarwin {
   uint32_t type;          /* +0x00: 0x00 = sysmem, 0x40 = vidmem, 0x80 = userptr sysmem, 0x82 = IOSurface */
   uint32_t cache_mode;    /* +0x04: 0x000 = default WB, 0x400 = WC (kIOMapWriteCombineCache) */
   uint16_t width;         /* +0x08: 1 for linear buffers */
   uint16_t height;        /* +0x0A: 1 for linear buffers */
   uint16_t depth;         /* +0x0C: 1 for linear buffers */
   uint16_t pad0e;         /* +0x0E */
   uint64_t vidmem_size;   /* +0x10 */
   uint64_t sysmem_size;   /* +0x18 */
   uint8_t num_faces;      /* +0x20: 1 */
   uint8_t num_levels;     /* +0x21: 1 */
   uint8_t bpp;            /* +0x22: 1 */
   uint8_t pad23;          /* +0x23 */
   uint32_t flags;         /* +0x24: 0x430 normal, |0x2000 private VRAM (no sysmem CPU map) */
   uint64_t alignment;     /* +0x28 */
   uint64_t fixed_gpu_va;  /* +0x30 */
   uint64_t fixed_gpu_len; /* +0x38 */
   union {
      struct {
         uint64_t user_ptr_0; /* +0x40 */
         uint64_t user_ptr_1; /* +0x48 */
      };
      struct {
         uint32_t surface_id;    /* +0x40 */
         uint32_t surface_plane; /* +0x44 */
         uint64_t surface_flags; /* +0x48 */
      };
   };
   uint64_t virtual_size;  /* +0x50 */
   uint64_t resident_size; /* +0x58 */
   uint64_t extra;         /* +0x60 */
} IOAccelNewResourceArgsDarwin;
_Static_assert(sizeof(IOAccelNewResourceArgsDarwin) == 0x68, "IOAccelNewResourceArgsDarwin must be 0x68 bytes");

#define NV_IOACCEL_RES_TYPE_SYSMEM    0x00U
#define NV_IOACCEL_RES_TYPE_VIDMEM    0x40U
#define NV_IOACCEL_RES_TYPE_USERPTR   0x80U
#define NV_IOACCEL_RES_TYPE_IOSURFACE 0x82U
#define NV_IOACCEL_CACHE_MODE_WB      0x000U
#define NV_IOACCEL_CACHE_MODE_WC      0x400U
#define NV_IOACCEL_RES_FLAGS_DEFAULT  0x0430U
#define NV_IOACCEL_RES_FLAGS_PRIVATE  0x2000U

#define NV_RES_ARGS_MAGIC             0x4E565231U
#define NV_RES_FLAG_BAR1_CPU_VISIBLE  (1U << 0)
#define NV_RES_FLAG_COMPRESSED        (1U << 1)
#define NV_RES_FLAG_DEPTH_Z16         (1U << 3)
#define NV_RES_FLAG_DEPTH_Z24S8       (1U << 4)
#define NV_RES_FLAG_DEPTH_Z32F        (1U << 5)
#define NV_RES_FLAG_DEPTH_Z32FS8      (1U << 6)
#define NV_RES_FLAG_STENCIL_S8        (1U << 7)
#define NV_RES_FLAG_STATUS_PAGE       (1U << 8)
#define NV_RES_FLAG_BLOCK_LINEAR      (1U << 10)
#define NV_RES_FLAG_PIN_RESIDENT      NV_KABI_RES_FLAG_PIN_RESIDENT

typedef struct NVAccelNewResourceArgsDarwin {
   IOAccelNewResourceArgsDarwin base;
   uint32_t nv_magic;
   uint32_t nv_flags;
   uint64_t nv_reserved;
} NVAccelNewResourceArgsDarwin;
_Static_assert(sizeof(NVAccelNewResourceArgsDarwin) == 0x78, "NVAccelNewResourceArgsDarwin must be 0x78 bytes");

#define NV_RES_INFO_MAGIC             0x4E564931U
#define NV_RES_INFO_FLAG_BAR1_MAPPED  (1U << 0)
#define NV_RES_INFO_FLAG_COMPRESSED   (1U << 1)
#define NV_RES_INFO_FLAG_VRAM         (1U << 2)
#define NV_RES_INFO_FLAG_STATUS_MAP   (1U << 4)

typedef struct NVResourceInfoReturnDarwin {
   uint32_t magic;
   uint32_t flags;
   uint64_t bar1_user_va;
   uint64_t size_bytes;
   uint32_t pte_kind;
   uint32_t reserved[5];
} NVResourceInfoReturnDarwin;
_Static_assert(sizeof(NVResourceInfoReturnDarwin) == 0x30, "NVResourceInfoReturnDarwin must be 0x30 bytes");

#define NV_STATUS_PAGE_MAGIC   0x4E565350U
#define NV_STATUS_PAGE_VERSION 1U

typedef struct NVSharedStatusPageDarwin {
   uint32_t magic;
   uint32_t version;
   uint32_t channel_reset_gen;
   uint32_t reserved_display_mask;
   uint32_t ptimer_seq;
   uint32_t pm_resume_gen;
   uint64_t ptimer_calib_host_ns;
   uint64_t ptimer_calib_gpu_ns;
} NVSharedStatusPageDarwin;
_Static_assert(sizeof(NVSharedStatusPageDarwin) == 40U, "NVSharedStatusPageDarwin must be 40 bytes");

/* IOAccelCommandQueue segment & command buffer shmem wire structs */
typedef struct IOAccelSegmentListHeaderDarwin {
   uint32_t kernel_cmd_shmem_id;
   uint32_t flags;
   uint32_t segment_count;
   uint32_t length; /* bit 31 = finalized (0x80000000) */
} IOAccelSegmentListHeaderDarwin;

typedef struct IOAccelSegmentResourceListHeaderDarwin {
   uint64_t trace_id;
   uint32_t kcmd_start_off;
   uint32_t kcmd_end_off;
   uint32_t total_resources;
   uint32_t group_count;
} IOAccelSegmentResourceListHeaderDarwin;

typedef struct IOAccelResourceGroupDarwin {
   uint32_t res_id[6];
   uint32_t pad[12];
   uint16_t flags[6];
   uint16_t next_group;
   uint16_t count;
} IOAccelResourceGroupDarwin;
_Static_assert(sizeof(IOAccelResourceGroupDarwin) == 0x58, "IOAccelResourceGroupDarwin must be 0x58 bytes");

typedef struct IOAccelCommandQueueSubmitEntryDarwin {
   uint32_t cmd_shmem_id;
   uint32_t seg_shmem_id;
   void *scheduled_block;
   void *completed_block;
} IOAccelCommandQueueSubmitEntryDarwin;
_Static_assert(sizeof(IOAccelCommandQueueSubmitEntryDarwin) == 0x18, "Submit entry must be 0x18 bytes");

typedef struct IOAccelCommandQueueSubmitArgs1Darwin {
   uint32_t reserved;
   uint32_t count;
   IOAccelCommandQueueSubmitEntryDarwin entry;
} IOAccelCommandQueueSubmitArgs1Darwin;

#define NV_KERNEL_CMD_GPFIFO_SUBMIT 0x00010000U

typedef struct NVGpfifoWireEntryDarwin {
   uint64_t gpu_va;
   uint32_t dword_count;
   uint32_t flags;
} NVGpfifoWireEntryDarwin;

typedef struct NVKernelCmdGpfifoSubmitHeaderDarwin {
   uint32_t type;
   uint32_t size;
   uint32_t entry_count;
   uint32_t reserved; /* submit flags */
} NVKernelCmdGpfifoSubmitHeaderDarwin;

typedef struct IOAccelFns {
   bool initialized;
   bool available;

   IOAccelDeviceRef (*device_create_with_api)(io_service_t service, const char *api_prop);
   void (*device_release)(IOAccelDeviceRef dev);

   IOAccelSharedRef (*shared_create)(IOAccelDeviceRef dev);
   void (*shared_release)(IOAccelSharedRef shared);
   io_connect_t (*shared_get_connect)(IOAccelSharedRef shared);
   IOReturn (*shared_create_device_shmem)(IOAccelSharedRef shared,
                                          uint32_t size,
                                          void **out_addr,
                                          uint32_t *out_size,
                                          uint32_t *out_id);

   IOAccelResourceRef (*resource_create)(IOAccelSharedRef shared, void *args, size_t args_size);
   void (*resource_release)(IOAccelResourceRef res);
   uint64_t (*resource_get_gpu_va)(IOAccelResourceRef res);
   void *(*resource_get_data_bytes)(IOAccelResourceRef res);
   void *(*resource_get_client_shared)(IOAccelResourceRef res, void **out_rw);
   bool (*resource_get_info)(IOAccelResourceRef res, void *out_buf, size_t out_size);

   IOAccelCommandQueueRef (*queue_create_with_qos)(IOAccelSharedRef shared, uint32_t qos);
   void (*queue_release)(IOAccelCommandQueueRef queue);
   void (*queue_set_dispatch_queue)(IOAccelCommandQueueRef queue, dispatch_queue_t dq);
   IOReturn (*queue_submit_command_buffers)(IOAccelCommandQueueRef queue, const void *args);
} IOAccelFns;

const IOAccelFns *nvkmd_darwin_ioaccel_fns(void);
uint32_t nvkmd_darwin_resource_get_id(IOAccelResourceRef res);

/* NVSharedUserClient vendor-private selector helpers */
IOReturn nvkmd_darwin_kabi_get_device_info(io_connect_t shared_conn, NVKernelDeviceInfoOut *out_info);
IOReturn nvkmd_darwin_kabi_va_reserve(io_connect_t shared_conn,
                                      const NVKernelVaReserveIn *in_req,
                                      NVKernelVaReserveOut *out_resp);
IOReturn nvkmd_darwin_kabi_va_free(io_connect_t shared_conn, uint32_t va_handle_id);
IOReturn nvkmd_darwin_kabi_va_bind(io_connect_t shared_conn, const NVKernelVaBindIn *in_req);
IOReturn nvkmd_darwin_kabi_va_unbind(io_connect_t shared_conn, const NVKernelVaUnbindIn *in_req);
IOReturn nvkmd_darwin_kabi_residency_pin(io_connect_t shared_conn, const uint32_t *resource_ids, uint32_t count);
IOReturn nvkmd_darwin_kabi_residency_unpin(io_connect_t shared_conn, const uint32_t *resource_ids, uint32_t count);
IOReturn nvkmd_darwin_kabi_read_ptimer(io_connect_t shared_conn, uint64_t *out_gpu_ns);

/* Service enumeration helper */
io_service_t nvkmd_darwin_find_accelerator_service(uint32_t gpu_index, uint64_t *out_registry_id);
uint64_t nvkmd_darwin_query_vram_used_bytes(io_service_t service);
uint32_t nvkmd_darwin_query_abi_version(io_service_t service);

#ifdef __cplusplus
}
#endif

#endif /* NVKMD_DARWIN_IOACCEL_H */
