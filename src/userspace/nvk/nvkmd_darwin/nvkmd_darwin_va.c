/*
 * nvkmd_darwin_va.c
 * Independent GPU VA reservation, sparse VA, offset binding, VA aliasing,
 * PTE kind override, and partial unmapping via NVSharedUserClient.
 *
 * Copyright © 2026 lzhoang2801. All rights reserved.
 */

#include "nvkmd_darwin.h"

#include "util/u_math.h"

#include <stdlib.h>
#include <string.h>

VkResult
nvkmd_darwin_alloc_va(struct nvkmd_dev *_dev,
                      struct vk_object_base *log_obj,
                      enum nvkmd_va_flags flags, uint8_t pte_kind,
                      uint64_t size_B, uint64_t align_B,
                      uint64_t fixed_addr, struct nvkmd_va **va_out)
{
   (void)log_obj;
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_dev);
   if (nvkmd_darwin_dev_is_lost(dev))
      return VK_ERROR_DEVICE_LOST;

   const uint64_t min_align_B = _dev->pdev->bind_align_B;
   assert(util_is_power_of_two_or_zero64(align_B));
   align_B = MAX2(align_B, min_align_B);
   size_B = align64(size_B, min_align_B);
   assert((fixed_addr == 0) == !(flags & NVKMD_VA_ALLOC_FIXED));

   uint32_t kabi_flags = 0;
   if (flags & NVKMD_VA_SPARSE)
      kabi_flags |= NV_KABI_VA_FLAG_SPARSE;
   if (flags & NVKMD_VA_REPLAY)
      kabi_flags |= NV_KABI_VA_FLAG_REPLAY;
   if (flags & NVKMD_VA_ALLOC_FIXED)
      kabi_flags |= NV_KABI_VA_FLAG_FIXED;

   /* Match NVIDIA GMMU page-size granularity (4 KiB / 64 KiB BIG / 2 MiB HUGE) without
    * inflating size_B. Only lock a VA range to 2 MiB HUGE when caller requested >= 2 MiB
    * alignment (Private VRAM huge allocations & dedicated compressed images), so >= 2 MiB
    * BAR1 WC buffers (which use 64 KiB BIG pages) always bind cleanly without PDE mismatch. */
   if (flags & NVKMD_VA_GART) {
      kabi_flags |= NV_KABI_VA_FLAG_GART | NV_KABI_VA_FLAG_PAGE_4KB;
   } else if (!(flags & NVKMD_VA_ALLOC_FIXED)) {
      if (align_B >= (2ULL << 20) && size_B >= (2ULL << 20) && (size_B & ((2ULL << 20) - 1ULL)) == 0) {
         kabi_flags |= NV_KABI_VA_FLAG_PAGE_HUGE;
      } else if (size_B >= (64ULL << 10) && (size_B & ((64ULL << 10) - 1ULL)) == 0) {
         if (align_B < (64ULL << 10))
            align_B = (64ULL << 10);
         kabi_flags |= NV_KABI_VA_FLAG_PAGE_BIG;
      } else {
         kabi_flags |= NV_KABI_VA_FLAG_PAGE_4KB;
      }
   } else {
      if (size_B < (64ULL << 10) || ((fixed_addr | size_B) & ((64ULL << 10) - 1ULL)) != 0)
         kabi_flags |= NV_KABI_VA_FLAG_PAGE_4KB;
      else if (align_B >= (2ULL << 20) && ((fixed_addr | size_B) & ((2ULL << 20) - 1ULL)) == 0)
         kabi_flags |= NV_KABI_VA_FLAG_PAGE_HUGE;
      else
         kabi_flags |= NV_KABI_VA_FLAG_PAGE_BIG;
   }

   NVKernelVaReserveIn req;
   memset(&req, 0, sizeof(req));
   req.fixedGpuVa = fixed_addr;
   req.sizeBytes = size_B;
   req.alignBytes = align_B;
   req.flags = kabi_flags;

   NVKernelVaReserveOut resp;
   memset(&resp, 0, sizeof(resp));
   IOReturn kr = nvkmd_darwin_kabi_va_reserve(dev->shared_conn, &req, &resp);
   if (kr != kIOReturnSuccess || resp.gpuVa == 0 || resp.vaHandleId == 0) {
      if (flags & NVKMD_VA_ALLOC_FIXED)
         return VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS;
      if (kr == kIOReturnNotReady)
         return VK_ERROR_DEVICE_LOST;
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   struct nvkmd_darwin_va *va = calloc(1, sizeof(*va));
   if (!va) {
      (void)nvkmd_darwin_kabi_va_free(dev->shared_conn, resp.vaHandleId);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   va->base.ops = &nvkmd_darwin_va_ops;
   va->base.dev = &dev->base;
   va->base.flags = flags;
   va->base.pte_kind = pte_kind;
   va->base.addr = resp.gpuVa;
   va->base.size_B = size_B;
   va->va_handle_id = resp.vaHandleId;
   va->kabi_flags = kabi_flags;

   *va_out = &va->base;
   return VK_SUCCESS;
}

static void
nvkmd_darwin_va_free(struct nvkmd_va *_va)
{
   struct nvkmd_darwin_va *va = nvkmd_darwin_va(_va);
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_va->dev);

   if (va->va_handle_id != 0)
      (void)nvkmd_darwin_kabi_va_free(dev->shared_conn, va->va_handle_id);

   free(va);
}

static VkResult
nvkmd_darwin_va_bind_mem(struct nvkmd_va *_va,
                         struct vk_object_base *log_obj,
                         uint64_t va_offset_B,
                         struct nvkmd_mem *_mem,
                         uint64_t mem_offset_B,
                         uint64_t range_B)
{
   (void)log_obj;
   struct nvkmd_darwin_va *va = nvkmd_darwin_va(_va);
   struct nvkmd_darwin_mem *mem = nvkmd_darwin_mem(_mem);
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_va->dev);

   if (nvkmd_darwin_dev_is_lost(dev))
      return VK_ERROR_DEVICE_LOST;

   assert(_mem->dev == _va->dev);

   uint32_t bind_flags = 0;
   if (va->base.pte_kind != 0)
      bind_flags |= NV_KABI_BIND_FLAG_PTE_KIND_OVERRIDE;
   if (!mem->is_vram || (va->base.flags & NVKMD_VA_GART)) {
      bind_flags |= NV_KABI_BIND_FLAG_PAGE_4KB;
   } else {
      const uint64_t geom = (va->base.addr + va_offset_B) | mem_offset_B | range_B;
      if ((va->kabi_flags & NV_KABI_VA_FLAG_PAGE_HUGE) && !mem->is_bar1_wc &&
          (geom & ((2ULL << 20) - 1ULL)) == 0)
         bind_flags |= NV_KABI_BIND_FLAG_PAGE_HUGE;
      else if ((geom & ((64ULL << 10) - 1ULL)) == 0)
         bind_flags |= NV_KABI_BIND_FLAG_PAGE_BIG;
      else
         bind_flags |= NV_KABI_BIND_FLAG_PAGE_4KB;
   }

   NVKernelVaBindIn req;
   memset(&req, 0, sizeof(req));
   req.vaHandleId = va->va_handle_id;
   req.resourceId = mem->resource_id;
   req.vaOffsetBytes = va_offset_B;
   req.memOffsetBytes = mem_offset_B;
   req.rangeBytes = range_B;
   req.pteKind = va->base.pte_kind;
   req.flags = bind_flags;

   IOReturn kr = nvkmd_darwin_kabi_va_bind(dev->shared_conn, &req);
   if (kr != kIOReturnSuccess)
      return (kr == kIOReturnNotReady) ? VK_ERROR_DEVICE_LOST : VK_ERROR_UNKNOWN;

   return VK_SUCCESS;
}

static VkResult
nvkmd_darwin_va_unbind(struct nvkmd_va *_va,
                       struct vk_object_base *log_obj,
                       uint64_t va_offset_B,
                       uint64_t range_B)
{
   (void)log_obj;
   struct nvkmd_darwin_va *va = nvkmd_darwin_va(_va);
   struct nvkmd_darwin_dev *dev = nvkmd_darwin_dev(_va->dev);

   if (nvkmd_darwin_dev_is_lost(dev))
      return VK_ERROR_DEVICE_LOST;

   NVKernelVaUnbindIn req;
   memset(&req, 0, sizeof(req));
   req.vaHandleId = va->va_handle_id;
   req.vaOffsetBytes = va_offset_B;
   req.rangeBytes = range_B;

   IOReturn kr = nvkmd_darwin_kabi_va_unbind(dev->shared_conn, &req);
   if (kr != kIOReturnSuccess)
      return (kr == kIOReturnNotReady) ? VK_ERROR_DEVICE_LOST : VK_ERROR_UNKNOWN;

   return VK_SUCCESS;
}

const struct nvkmd_va_ops nvkmd_darwin_va_ops = {
   .free = nvkmd_darwin_va_free,
   .bind_mem = nvkmd_darwin_va_bind_mem,
   .unbind = nvkmd_darwin_va_unbind,
};
