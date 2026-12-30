/*
 * nvkmd_darwin_mem.c
 * Memory allocations (Private VRAM, BAR1 WC VRAM, WB GART), residency pinning for
 * bindless/BDA, and CPU mapping (including MAP_FIXED and overmap via mach_vm_remap).
 *
 * Copyright © 2026 lzhoang2801. All rights reserved.
 */

#include "nvkmd_darwin.h"

#include "util/u_math.h"

#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

enum nvkmd_darwin_staged_kind {
   NVKMD_STAGED_NONE = 0,
   NVKMD_STAGED_USERPTR = 1,
   NVKMD_STAGED_IOSURFACE = 2,
};

struct nvkmd_darwin_staged_import {
   int fd;
   enum nvkmd_darwin_staged_kind kind;
   void *host_ptr;
   uint32_t surface_id;
   uint64_t size_B;
};

#define NVKMD_STAGED_MAX 128U
static pthread_mutex_t g_staged_lock = PTHREAD_MUTEX_INITIALIZER;
static struct nvkmd_darwin_staged_import g_staged[NVKMD_STAGED_MAX];

__attribute__((visibility("default"))) int
nvkmd_darwin_stage_userptr_fd(void *host_ptr, uint64_t size_B)
{
   if (!host_ptr || size_B == 0 || (((uintptr_t)host_ptr) & 4095U) != 0)
      return -1;
   int fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   if (fd < 0)
      return -1;
   pthread_mutex_lock(&g_staged_lock);
   for (uint32_t i = 0; i < NVKMD_STAGED_MAX; i++) {
      if (g_staged[i].kind == NVKMD_STAGED_NONE) {
         g_staged[i].fd = fd;
         g_staged[i].kind = NVKMD_STAGED_USERPTR;
         g_staged[i].host_ptr = host_ptr;
         g_staged[i].surface_id = 0;
         g_staged[i].size_B = align64(size_B, 4096ULL);
         pthread_mutex_unlock(&g_staged_lock);
         return fd;
      }
   }
   pthread_mutex_unlock(&g_staged_lock);
   close(fd);
   return -1;
}

__attribute__((visibility("default"))) int
nvkmd_darwin_stage_iosurface_fd(uint32_t surface_id, uint64_t size_B)
{
   if (surface_id == 0 || size_B == 0)
      return -1;
   int fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   if (fd < 0)
      return -1;
   pthread_mutex_lock(&g_staged_lock);
   for (uint32_t i = 0; i < NVKMD_STAGED_MAX; i++) {
      if (g_staged[i].kind == NVKMD_STAGED_NONE) {
         g_staged[i].fd = fd;
         g_staged[i].kind = NVKMD_STAGED_IOSURFACE;
         g_staged[i].host_ptr = NULL;
         g_staged[i].surface_id = surface_id;
         g_staged[i].size_B = align64(size_B, 4096ULL);
         pthread_mutex_unlock(&g_staged_lock);
         return fd;
      }
   }
   pthread_mutex_unlock(&g_staged_lock);
   close(fd);
   return -1;
}

__attribute__((visibility("default"))) void
nvkmd_darwin_unstage_fd(int fd)
{
   if (fd < 0)
      return;
   bool found = false;
   pthread_mutex_lock(&g_staged_lock);
   for (uint32_t i = 0; i < NVKMD_STAGED_MAX; i++) {
      if (g_staged[i].kind != NVKMD_STAGED_NONE && g_staged[i].fd == fd) {
         g_staged[i].kind = NVKMD_STAGED_NONE;
         g_staged[i].fd = -1;
         found = true;
         break;
      }
   }
   pthread_mutex_unlock(&g_staged_lock);
   if (found)
      close(fd);
}

static bool
reserve_bar1_wc_budget(struct nvkmd_darwin_dev *dev, uint64_t bytes)
{
   /* Scale single-allocation BAR1 cap with ReBAR budget (64 MiB on 256M BAR1 up to 512 MiB on full ReBAR)
    * so large Vulkan/Minecraft/DXVK host-visible vertex & chunk arenas stay in full-speed VRAM. */
   uint64_t max_single = dev->bar1_wc_budget_B / 4ULL;
   if (max_single < (64ULL << 20))
      max_single = 64ULL << 20;
   if (max_single > (512ULL << 20))
      max_single = 512ULL << 20;
   if (bytes == 0 || bytes > max_single)
      return false;

   uint64_t cur = __atomic_load_n(&dev->bar1_wc_used_B, __ATOMIC_ACQUIRE);
   while (cur <= dev->bar1_wc_budget_B && bytes <= dev->bar1_wc_budget_B - cur) {
      if (__atomic_compare_exchange_n(&dev->bar1_wc_used_B, &cur, cur + bytes, true,
                                      __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
         return true;
   }
   return false;
}

static uint32_t
compressed_nv_flags_for_pte_kind(uint8_t pte_kind)
{
   /* Exact Turing/Ampere/Ada/Blackwell compressed PTE kinds from Mesa NIL / dev_mmu.h */
   switch (pte_kind) {
   case 0x08: /* NV_MMU_PTE_KIND_GENERIC_MEMORY_COMPRESSIBLE */
   case 0x09: /* NV_MMU_PTE_KIND_GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC */
      return NV_RES_FLAG_COMPRESSED | NV_RES_FLAG_BLOCK_LINEAR;
   case 0x0A: /* NV_MMU_PTE_KIND_S8_COMPRESSIBLE_DISABLE_PLC */
      return NV_RES_FLAG_COMPRESSED | NV_RES_FLAG_BLOCK_LINEAR | NV_RES_FLAG_STENCIL_S8;
   case 0x0B: /* NV_MMU_PTE_KIND_Z16_COMPRESSIBLE_DISABLE_PLC */
      return NV_RES_FLAG_COMPRESSED | NV_RES_FLAG_BLOCK_LINEAR | NV_RES_FLAG_DEPTH_Z16;
   case 0x0C: /* NV_MMU_PTE_KIND_S8Z24_COMPRESSIBLE_DISABLE_PLC */
   case 0x0E: /* NV_MMU_PTE_KIND_Z24S8_COMPRESSIBLE_DISABLE_PLC */
      return NV_RES_FLAG_COMPRESSED | NV_RES_FLAG_BLOCK_LINEAR | NV_RES_FLAG_DEPTH_Z24S8;
   case 0x0D: /* NV_MMU_PTE_KIND_ZF32_X24S8_COMPRESSIBLE_DISABLE_PLC */
      return NV_RES_FLAG_COMPRESSED | NV_RES_FLAG_BLOCK_LINEAR | NV_RES_FLAG_DEPTH_Z32FS8;
   default:
      return 0U;
   }
}

static void
release_bar1_wc_budget(struct nvkmd_darwin_dev *dev, uint64_t bytes)
{
   if (bytes == 0)
      return;
   __atomic_sub_fetch(&dev->bar1_wc_used_B, bytes, __ATOMIC_RELEASE);
}

VkResult
nvkmd_darwin_alloc_mem(struct nvkmd_dev *dev,
                       struct vk_object_base *log_obj,
                       uint64_t size_B, uint64_t align_B,
                       enum nvkmd_mem_flags flags,
                       struct nvkmd_mem **mem_out)
{
   return nvkmd_darwin_alloc_tiled_mem(dev, log_obj, size_B, align_B,
                                       0 /* pte_kind */, 0 /* tile_mode */,
                                       flags, mem_out);
}

VkResult
nvkmd_darwin_alloc_tiled_mem(struct nvkmd_dev *_dev,
                             struct vk_object_base *log_obj,
                             uint64_t size_B, uint64_t align_B,
                             uint8_t pte_kind, uint16_t tile_mode,
                             enum nvkmd_mem_flags flags,
                             struct nvkmd_mem **mem_out)
{
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_dev);
   const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();

   if (nvkmd_darwin_dev_is_lost(dev))
      return VK_ERROR_DEVICE_LOST;

   assert(util_bitcount(flags & NVKMD_MEM_PLACEMENT_FLAGS) == 1);
   assert(util_is_power_of_two_or_zero64(align_B));

   const bool force_gart = (_dev->pdev->debug_flags & NVK_DEBUG_FORCE_GART) != 0;
   const bool want_map = (flags & NVKMD_MEM_CAN_MAP) != 0;
   const bool want_gart = force_gart || ((flags & NVKMD_MEM_GART) != 0);
   const bool want_vram_only = !force_gart && ((flags & NVKMD_MEM_VRAM) != 0);
   const bool want_local = !force_gart && ((flags & NVKMD_MEM_LOCAL) != 0);

   const uint64_t min_align_B = _dev->pdev->bind_align_B;
   uint64_t eff_align_B = MAX2(align_B, min_align_B);
   /* Promote VRAM allocations to 64 KiB BIG pages (>= 64 KiB) and 2 MiB HUGE pages
    * (private VRAM >= 2 MiB with <= 12.5% padding or >= 16 MiB) for 32x fewer GMMU TLB misses. */
   if (!want_gart) {
      if (!want_map && size_B >= (2ULL << 20)) {
         const uint64_t huge_sz = align64(size_B, 2ULL << 20);
         if (size_B >= (16ULL << 20) || (huge_sz - size_B) * 8ULL <= size_B) {
            if (eff_align_B < (2ULL << 20))
               eff_align_B = 2ULL << 20;
         }
      }
      if (size_B >= (64ULL << 10) && eff_align_B < (64ULL << 10))
         eff_align_B = 64ULL << 10;
   }
   const uint64_t alloc_size_B = align64(size_B, eff_align_B);

   /* Discrete GPU mappings (WB sysmem & WC BAR1) are coherent with host/GPU via NVChannel barriers. */
   flags |= NVKMD_MEM_COHERENT;

   IOAccelResourceRef res = NULL;
   void *native_cpu = NULL;
   bool is_vram = false;
   bool is_bar1_wc = false;
   uint64_t bar1_charge = 0;

   /* Tier 1: Mappable VRAM via BAR1 Write-Combined (6.7 ns CPU write + L2-cached VRAM GPU reads). */
   if (!want_gart && want_map && (want_local || want_vram_only)) {
      const uint64_t bar1_align_size = align64(alloc_size_B, 64ULL << 10);
      if (reserve_bar1_wc_budget(dev, bar1_align_size)) {
         NVAccelNewResourceArgsDarwin args;
         memset(&args, 0, sizeof(args));
         args.base.type = NV_IOACCEL_RES_TYPE_VIDMEM;
         args.base.cache_mode = NV_IOACCEL_CACHE_MODE_WC;
         args.base.num_faces = 1; /* +0x20 version_tag = 1 */
         args.base.flags = 0;
         args.base.alignment = eff_align_B;
         args.base.virtual_size = alloc_size_B;
         args.base.resident_size = alloc_size_B;
         args.nv_magic = NV_RES_ARGS_MAGIC;
         args.nv_flags = NV_RES_FLAG_BAR1_CPU_VISIBLE |
                         (dev->abi_version >= 2U ? NV_RES_FLAG_PIN_RESIDENT : 0U);

         IOAccelResourceRef cand = ioa->resource_create(dev->accel_shared, &args, sizeof(args));
         if (cand) {
            NVResourceInfoReturnDarwin info;
            memset(&info, 0, sizeof(info));
            if (ioa->resource_get_info(cand, &info, sizeof(info)) &&
                info.magic == NV_RES_INFO_MAGIC &&
                (info.flags & NV_RES_INFO_FLAG_BAR1_MAPPED) &&
                info.bar1_user_va != 0) {
               res = cand;
               native_cpu = (void *)(uintptr_t)info.bar1_user_va;
               is_vram = true;
               is_bar1_wc = true;
               bar1_charge = bar1_align_size;
            } else {
               ioa->resource_release(cand);
               release_bar1_wc_budget(dev, bar1_align_size);
            }
         } else {
            release_bar1_wc_budget(dev, bar1_align_size);
         }
      }
   }

   /* Tier 2: Device-local private VRAM (zero sysmem waste, 64 KiB BIG / 2 MiB HUGE pages). */
   if (!res && !want_gart && !want_map) {
      NVAccelNewResourceArgsDarwin args;
      memset(&args, 0, sizeof(args));
      args.base.type = NV_IOACCEL_RES_TYPE_VIDMEM;
      args.base.cache_mode = NV_IOACCEL_CACHE_MODE_WB;
      args.base.num_faces = 1; /* +0x20 version_tag = 1 */
      args.base.flags = NV_IOACCEL_RES_FLAGS_PRIVATE;
      args.base.alignment = eff_align_B;
      args.base.virtual_size = alloc_size_B;
      args.base.resident_size = alloc_size_B;

      size_t args_sz = sizeof(args.base);
      uint32_t nv_flags = 0;
      if (dev->abi_version >= 2U)
         nv_flags |= NV_RES_FLAG_PIN_RESIDENT;
      if (pte_kind != 0) {
         const uint32_t comp_flags =
            (_dev->pdev->kmd_info.has_compression && alloc_size_B >= (64ULL << 10))
               ? compressed_nv_flags_for_pte_kind(pte_kind)
               : 0U;
         if (comp_flags != 0U)
            nv_flags |= comp_flags;
         else
            nv_flags |= NV_RES_FLAG_BLOCK_LINEAR;
      }
      if (nv_flags != 0) {
         args.nv_magic = NV_RES_ARGS_MAGIC;
         args.nv_flags = nv_flags;
         args_sz = sizeof(args);
      }

      res = ioa->resource_create(dev->accel_shared, &args, args_sz);
      if (res)
         is_vram = true;
   }

   /* Tier 3: Host-cached WB Copyback GART (1.0 ns CPU writes + snooped GPU DMA). */
   if (!res && (!want_vram_only || want_map)) {
      NVAccelNewResourceArgsDarwin args;
      memset(&args, 0, sizeof(args));
      args.base.type = NV_IOACCEL_RES_TYPE_SYSMEM;
      args.base.cache_mode = NV_IOACCEL_CACHE_MODE_WB;
      args.base.width = 1;
      args.base.height = 1;
      args.base.depth = 1;
      args.base.sysmem_size = alloc_size_B;
      args.base.num_faces = 1;
      args.base.num_levels = 1;
      args.base.bpp = 1;
      args.base.flags = NV_IOACCEL_RES_FLAGS_DEFAULT;
      args.base.alignment = 0;
      args.base.resident_size = alloc_size_B;
      if (dev->abi_version >= 2U) {
         args.nv_magic = NV_RES_ARGS_MAGIC;
         args.nv_flags = NV_RES_FLAG_PIN_RESIDENT;
      }

      res = ioa->resource_create(dev->accel_shared, &args,
                                 dev->abi_version >= 2U ? sizeof(args) : sizeof(args.base));
      if (res) {
         native_cpu = ioa->resource_get_data_bytes(res);
         is_vram = false;
      }
   }

   if (!res)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   const uint32_t res_id = nvkmd_darwin_resource_get_id(res);
   const uint64_t def_gpu_va = ioa->resource_get_gpu_va(res);
   if (res_id == 0) {
      ioa->resource_release(res);
      release_bar1_wc_budget(dev, bar1_charge);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   /* On ABI v2+, NV_RES_FLAG_PIN_RESIDENT already pinned & registered this BO inside
    * NVResource::allocMemory() under acceleratorLock (eliminates 2 syscalls per BO!). */
   if (dev->abi_version < 2U) {
      if (nvkmd_darwin_kabi_residency_pin(dev->shared_conn, &res_id, 1U) != kIOReturnSuccess) {
         ioa->resource_release(res);
         release_bar1_wc_budget(dev, bar1_charge);
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }
   }

   struct nvkmd_darwin_mem *mem = calloc(1, sizeof(*mem));
   if (!mem) {
      if (dev->abi_version < 2U)
         (void)nvkmd_darwin_kabi_residency_unpin(dev->shared_conn, &res_id, 1U);
      ioa->resource_release(res);
      release_bar1_wc_budget(dev, bar1_charge);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   nvkmd_mem_init(&dev->base, &mem->base, &nvkmd_darwin_mem_ops,
                  flags, alloc_size_B, (uint32_t)min_align_B);
   mem->resource = res;
   mem->resource_id = res_id;
   mem->default_gpu_va = def_gpu_va;
   mem->native_cpu_ptr = native_cpu;
   mem->is_vram = is_vram;
   mem->is_bar1_wc = is_bar1_wc;
   mem->is_cpu_gart = !is_vram;
   mem->pinned_resident = (dev->abi_version < 2U);
   mem->bar1_charge_B = bar1_charge;
   mem->pte_kind = pte_kind;
   mem->tile_mode = tile_mode;
   if (mem->is_cpu_gart)
      __atomic_add_fetch(&dev->active_gart_bos, 1U, __ATOMIC_RELEASE);

   /* Allocate and bind the default VA for this BO (matching nvkmd_nouveau_mem contract).
    * If a 2 MiB HUGE VA bind or compressed PTE kind fails due to VRAM fragmentation or
    * comptag exhaustion, fall back cleanly to 64 KiB BIG / generic block-linear kind 0x06. */
   enum nvkmd_va_flags va_flags = is_vram ? 0 : NVKMD_VA_GART;
   VkResult vr = nvkmd_dev_alloc_va(&dev->base, log_obj, va_flags, pte_kind,
                                    alloc_size_B, eff_align_B, 0, &mem->base.va);
   if (vr != VK_SUCCESS)
      goto fail_mem;

   vr = nvkmd_va_bind_mem(mem->base.va, log_obj, 0, &mem->base, 0, alloc_size_B);
   if (vr != VK_SUCCESS && is_vram &&
       (eff_align_B >= (2ULL << 20) || compressed_nv_flags_for_pte_kind(pte_kind) != 0U)) {
      nvkmd_va_free(mem->base.va);
      mem->base.va = NULL;
      const uint8_t fb_kind = compressed_nv_flags_for_pte_kind(pte_kind) ? 0x06U : pte_kind;
      const uint64_t fb_align = MIN2(eff_align_B, 64ULL << 10);
      vr = nvkmd_dev_alloc_va(&dev->base, log_obj, va_flags, fb_kind,
                              alloc_size_B, fb_align, 0, &mem->base.va);
      if (vr == VK_SUCCESS) {
         vr = nvkmd_va_bind_mem(mem->base.va, log_obj, 0, &mem->base, 0, alloc_size_B);
         if (vr == VK_SUCCESS)
            mem->pte_kind = fb_kind;
      }
   }
   if (vr != VK_SUCCESS)
      goto fail_va;

   *mem_out = &mem->base;
   return VK_SUCCESS;

fail_va:
   if (mem->base.va)
      nvkmd_va_free(mem->base.va);
fail_mem:
   if (mem->is_cpu_gart)
      __atomic_sub_fetch(&dev->active_gart_bos, 1U, __ATOMIC_RELEASE);
   if (mem->pinned_resident)
      (void)nvkmd_darwin_kabi_residency_unpin(dev->shared_conn, &mem->resource_id, 1U);
   ioa->resource_release(mem->resource);
   release_bar1_wc_budget(dev, mem->bar1_charge_B);
   simple_mtx_destroy(&mem->base.map_mutex);
   free(mem);
   return vr;
}

VkResult
nvkmd_darwin_import_dma_buf(struct nvkmd_dev *_dev,
                            struct vk_object_base *log_obj,
                            int fd, uint64_t va_align_B,
                            struct nvkmd_mem **mem_out)
{
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_dev);
   const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();
   if (nvkmd_darwin_dev_is_lost(dev))
      return VK_ERROR_DEVICE_LOST;

   struct nvkmd_darwin_staged_import req = { 0 };
   pthread_mutex_lock(&g_staged_lock);
   for (uint32_t i = 0; i < NVKMD_STAGED_MAX; i++) {
      if (g_staged[i].kind != NVKMD_STAGED_NONE && g_staged[i].fd == fd) {
         req = g_staged[i];
         g_staged[i].kind = NVKMD_STAGED_NONE;
         g_staged[i].fd = -1;
         break;
      }
   }
   pthread_mutex_unlock(&g_staged_lock);

   if (req.kind == NVKMD_STAGED_NONE || req.size_B == 0)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   const uint64_t min_align_B = _dev->pdev->bind_align_B;
   const uint64_t eff_align_B = MAX2(va_align_B, min_align_B);
   const uint64_t alloc_size_B = align64(req.size_B, min_align_B);

   NVAccelNewResourceArgsDarwin args;
   memset(&args, 0, sizeof(args));
   void *native_cpu = NULL;
   bool is_vram = false;
   uint8_t pte_kind = 0;

   if (req.kind == NVKMD_STAGED_USERPTR) {
      args.base.type = NV_IOACCEL_RES_TYPE_USERPTR;
      args.base.cache_mode = NV_IOACCEL_CACHE_MODE_WB;
      args.base.width = 1;
      args.base.height = 1;
      args.base.depth = 1;
      args.base.sysmem_size = alloc_size_B;
      args.base.num_faces = 1;
      args.base.num_levels = 1;
      args.base.bpp = 1;
      args.base.flags = NV_IOACCEL_RES_FLAGS_DEFAULT;
      args.base.alignment = 0;
      args.base.user_ptr_0 = (uint64_t)(uintptr_t)req.host_ptr;
      args.base.user_ptr_1 = (uint64_t)(uintptr_t)req.host_ptr;
      args.base.resident_size = alloc_size_B;
      native_cpu = req.host_ptr;
   } else {
      args.base.type = NV_IOACCEL_RES_TYPE_IOSURFACE;
      args.base.num_faces = 1; /* +0x20 version_tag = 1 */
      args.base.surface_id = req.surface_id;
      args.base.surface_plane = 0;
      args.base.virtual_size = alloc_size_B;
      args.base.resident_size = alloc_size_B;
   }
   if (dev->abi_version >= 2U) {
      args.nv_magic = NV_RES_ARGS_MAGIC;
      args.nv_flags = NV_RES_FLAG_PIN_RESIDENT;
   }

   IOAccelResourceRef res = ioa->resource_create(dev->accel_shared, &args,
                                                 dev->abi_version >= 2U ? sizeof(args) : sizeof(args.base));
   if (!res)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   if (req.kind == NVKMD_STAGED_IOSURFACE) {
      NVResourceInfoReturnDarwin info;
      memset(&info, 0, sizeof(info));
      if (ioa->resource_get_info(res, &info, sizeof(info)) && info.magic == NV_RES_INFO_MAGIC) {
         is_vram = (info.flags & NV_RES_INFO_FLAG_VRAM) != 0;
         pte_kind = (uint8_t)info.pte_kind;
      }
   }

   const uint32_t res_id = nvkmd_darwin_resource_get_id(res);
   const uint64_t def_gpu_va = ioa->resource_get_gpu_va(res);
   if (res_id == 0) {
      ioa->resource_release(res);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   if (dev->abi_version < 2U) {
      if (nvkmd_darwin_kabi_residency_pin(dev->shared_conn, &res_id, 1U) != kIOReturnSuccess) {
         ioa->resource_release(res);
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }
   }

   struct nvkmd_darwin_mem *mem = calloc(1, sizeof(*mem));
   if (!mem) {
      if (dev->abi_version < 2U)
         (void)nvkmd_darwin_kabi_residency_unpin(dev->shared_conn, &res_id, 1U);
      ioa->resource_release(res);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   enum nvkmd_mem_flags mem_flags = (is_vram ? NVKMD_MEM_VRAM : NVKMD_MEM_GART) |
                                    NVKMD_MEM_COHERENT |
                                    NVKMD_MEM_SHARED |
                                    (native_cpu ? NVKMD_MEM_CAN_MAP : 0);
   nvkmd_mem_init(&dev->base, &mem->base, &nvkmd_darwin_mem_ops,
                  mem_flags, alloc_size_B, (uint32_t)min_align_B);
   mem->resource = res;
   mem->resource_id = res_id;
   mem->default_gpu_va = def_gpu_va;
   mem->native_cpu_ptr = native_cpu;
   mem->is_vram = is_vram;
   mem->is_bar1_wc = false;
   mem->pinned_resident = (dev->abi_version < 2U);
   mem->pte_kind = pte_kind;

   enum nvkmd_va_flags va_flags = is_vram ? 0 : NVKMD_VA_GART;
   VkResult vr = nvkmd_dev_alloc_va(&dev->base, log_obj, va_flags, pte_kind,
                                    alloc_size_B, eff_align_B, 0, &mem->base.va);
   if (vr != VK_SUCCESS) {
      if (mem->pinned_resident)
         (void)nvkmd_darwin_kabi_residency_unpin(dev->shared_conn, &res_id, 1U);
      ioa->resource_release(res);
      simple_mtx_destroy(&mem->base.map_mutex);
      free(mem);
      return vr;
   }

   vr = nvkmd_va_bind_mem(mem->base.va, log_obj, 0, &mem->base, 0, alloc_size_B);
   if (vr != VK_SUCCESS) {
      nvkmd_va_free(mem->base.va);
      if (mem->pinned_resident)
         (void)nvkmd_darwin_kabi_residency_unpin(dev->shared_conn, &res_id, 1U);
      ioa->resource_release(res);
      simple_mtx_destroy(&mem->base.map_mutex);
      free(mem);
      return vr;
   }

   *mem_out = &mem->base;
   return VK_SUCCESS;
}

static void
nvkmd_darwin_mem_free(struct nvkmd_mem *_mem)
{
   struct nvkmd_darwin_mem *mem = nvkmd_darwin_mem(_mem);
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_mem->dev);
   const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();

   if (mem->base.va) {
      nvkmd_va_free(mem->base.va);
      mem->base.va = NULL;
   }
   if (mem->pinned_resident && mem->resource_id != 0) {
      (void)nvkmd_darwin_kabi_residency_unpin(dev->shared_conn, &mem->resource_id, 1U);
      mem->pinned_resident = false;
   }
   if (mem->resource) {
      ioa->resource_release(mem->resource);
      mem->resource = NULL;
   }
   if (mem->is_cpu_gart) {
      const uint32_t leaked_maps = __atomic_exchange_n(&mem->client_gart_map_count, 0U, __ATOMIC_ACQ_REL);
      if (leaked_maps > 0U)
         __atomic_sub_fetch(&dev->active_client_gart_maps, leaked_maps, __ATOMIC_RELEASE);
      __atomic_sub_fetch(&dev->active_gart_bos, 1U, __ATOMIC_RELEASE);
      mem->is_cpu_gart = false;
   }
   release_bar1_wc_budget(dev, mem->bar1_charge_B);
   simple_mtx_destroy(&mem->base.map_mutex);
   free(mem);
}

static VkResult
nvkmd_darwin_mem_map(struct nvkmd_mem *_mem,
                     struct vk_object_base *log_obj,
                     enum nvkmd_mem_map_flags map_flags,
                     void *fixed_addr,
                     void **map_out)
{
   (void)log_obj;
   struct nvkmd_darwin_mem *mem = nvkmd_darwin_mem(_mem);
   if (!mem->native_cpu_ptr)
      return VK_ERROR_MEMORY_MAP_FAILED;

   if (map_flags & NVKMD_MEM_MAP_FIXED) {
      mach_vm_address_t target = (mach_vm_address_t)(uintptr_t)fixed_addr;
      vm_prot_t cur_prot = VM_PROT_NONE;
      vm_prot_t max_prot = VM_PROT_NONE;
      kern_return_t kr = mach_vm_remap(mach_task_self(),
                                       &target,
                                       mem->base.size_B,
                                       0,
                                       VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
                                       mach_task_self(),
                                       (mach_vm_address_t)(uintptr_t)mem->native_cpu_ptr,
                                       FALSE,
                                       &cur_prot,
                                       &max_prot,
                                       VM_INHERIT_NONE);
      if (kr != KERN_SUCCESS || target != (mach_vm_address_t)(uintptr_t)fixed_addr)
         return VK_ERROR_MEMORY_MAP_FAILED;
      *map_out = (void *)(uintptr_t)target;
      return VK_SUCCESS;
   }

   if (map_flags & NVKMD_MEM_MAP_CLIENT) {
      struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_mem->dev);
      /* Create an independent VM alias so client unmap/overmap never disturbs internal maps. */
      mach_vm_address_t target = 0;
      vm_prot_t cur_prot = VM_PROT_NONE;
      vm_prot_t max_prot = VM_PROT_NONE;
      kern_return_t kr = mach_vm_remap(mach_task_self(),
                                       &target,
                                       mem->base.size_B,
                                       0,
                                       VM_FLAGS_ANYWHERE,
                                       mach_task_self(),
                                       (mach_vm_address_t)(uintptr_t)mem->native_cpu_ptr,
                                       FALSE,
                                       &cur_prot,
                                       &max_prot,
                                       VM_INHERIT_NONE);
      if (mem->is_cpu_gart) {
         __atomic_add_fetch(&mem->client_gart_map_count, 1U, __ATOMIC_RELEASE);
         __atomic_add_fetch(&dev->active_client_gart_maps, 1U, __ATOMIC_RELEASE);
      }
      if (kr != KERN_SUCCESS) {
         /* Fall back to native pointer if mach_vm_remap is unavailable on this mapping type. */
         *map_out = mem->native_cpu_ptr;
         return VK_SUCCESS;
      }
      *map_out = (void *)(uintptr_t)target;
      return VK_SUCCESS;
   }

   *map_out = mem->native_cpu_ptr;
   return VK_SUCCESS;
}

static void
nvkmd_darwin_mem_unmap(struct nvkmd_mem *_mem,
                       enum nvkmd_mem_map_flags map_flags,
                       void *map)
{
   struct nvkmd_darwin_mem *mem = nvkmd_darwin_mem(_mem);
   if ((map_flags & NVKMD_MEM_MAP_CLIENT) && mem->is_cpu_gart) {
      struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_mem->dev);
      uint32_t cur = __atomic_load_n(&mem->client_gart_map_count, __ATOMIC_ACQUIRE);
      while (cur > 0U && !__atomic_compare_exchange_n(&mem->client_gart_map_count, &cur, cur - 1U,
                                                      true, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      }
      if (cur > 0U)
         __atomic_sub_fetch(&dev->active_client_gart_maps, 1U, __ATOMIC_RELEASE);
   }
   if (mem->is_bar1_wc) {
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_sfence();
#else
      __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
   }
   if (map && map != mem->native_cpu_ptr) {
      (void)mach_vm_deallocate(mach_task_self(), (mach_vm_address_t)(uintptr_t)map, mem->base.size_B);
   }
}

static VkResult
nvkmd_darwin_mem_overmap(struct nvkmd_mem *_mem,
                         struct vk_object_base *log_obj,
                         enum nvkmd_mem_map_flags map_flags,
                         void *map)
{
   (void)log_obj;
   (void)map_flags;
   struct nvkmd_darwin_mem *mem = nvkmd_darwin_mem(_mem);
   if (!map || map == mem->native_cpu_ptr)
      return VK_ERROR_MEMORY_MAP_FAILED;

   void *res = mmap(map, mem->base.size_B, PROT_NONE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
   if (res == MAP_FAILED)
      return VK_ERROR_MEMORY_MAP_FAILED;
   assert(res == map);
   return VK_SUCCESS;
}

static void
nvkmd_darwin_mem_sync_to_gpu(struct nvkmd_mem *_mem, uint64_t offset_B, uint64_t range_B)
{
   struct nvkmd_darwin_mem *mem = nvkmd_darwin_mem(_mem);
   (void)offset_B;
   (void)range_B;
   if (mem->is_bar1_wc) {
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_sfence();
#else
      __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
   } else {
      __atomic_thread_fence(__ATOMIC_RELEASE);
   }
}

static void
nvkmd_darwin_mem_sync_from_gpu(struct nvkmd_mem *_mem, uint64_t offset_B, uint64_t range_B)
{
   (void)_mem;
   (void)offset_B;
   (void)range_B;
   __atomic_thread_fence(__ATOMIC_ACQUIRE);
}

static VkResult
nvkmd_darwin_mem_export_dma_buf(struct nvkmd_mem *_mem,
                                struct vk_object_base *log_obj,
                                int *fd_out)
{
   (void)_mem;
   (void)log_obj;
   (void)fd_out;
   return VK_ERROR_TOO_MANY_OBJECTS;
}

static uint32_t
nvkmd_darwin_mem_log_handle(struct nvkmd_mem *_mem)
{
   return nvkmd_darwin_mem(_mem)->resource_id;
}

const struct nvkmd_mem_ops nvkmd_darwin_mem_ops = {
   .free = nvkmd_darwin_mem_free,
   .map = nvkmd_darwin_mem_map,
   .unmap = nvkmd_darwin_mem_unmap,
   .overmap = nvkmd_darwin_mem_overmap,
   .sync_to_gpu = nvkmd_darwin_mem_sync_to_gpu,
   .sync_from_gpu = nvkmd_darwin_mem_sync_from_gpu,
   .export_dma_buf = nvkmd_darwin_mem_export_dma_buf,
   .log_handle = nvkmd_darwin_mem_log_handle,
};
