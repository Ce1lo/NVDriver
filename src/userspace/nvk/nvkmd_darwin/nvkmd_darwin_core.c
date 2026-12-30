/*
 * nvkmd_darwin_core.c
 * Platform-neutral nvkmd.h wrapper entry points for standalone Stage 1 builds/tests
 * without modifying upstream mesa/src/nouveau/vulkan/nvkmd/nvkmd.c.
 * (Excluded when linked into full Mesa NVK ICD in Stage 2.)
 *
 * Copyright © 2026 lzhoang2801. All rights reserved.
 */

#include "nvkmd_darwin.h"
#include "util/cache_ops.h"
#include "util/u_math.h"

#include <inttypes.h>
#include <stdio.h>

struct nvkmd_darwin_dev *
nvkmd_darwin_sync_resolve_dev(struct vk_device *vk_dev)
{
   (void)vk_dev;
   return NULL;
}

static void
dev_add_mem(struct nvkmd_dev *dev, struct nvkmd_mem *mem)
{
   simple_mtx_lock(&dev->mems_mutex);
   list_addtail(&mem->link, &dev->mems);
   simple_mtx_unlock(&dev->mems_mutex);
}

static void
dev_remove_mem(struct nvkmd_dev *dev, struct nvkmd_mem *mem)
{
   simple_mtx_lock(&dev->mems_mutex);
   list_del(&mem->link);
   simple_mtx_unlock(&dev->mems_mutex);
}

struct nvkmd_mem *
nvkmd_dev_lookup_mem_by_va(struct nvkmd_dev *dev, uint64_t addr, uint64_t *offset_out)
{
   simple_mtx_lock(&dev->mems_mutex);
   list_for_each_entry(struct nvkmd_mem, mem, &dev->mems, link) {
      if (!mem->va || addr < mem->va->addr)
         continue;
      const uint64_t off = addr - mem->va->addr;
      if (off < mem->va->size_B) {
         if (offset_out)
            *offset_out = off;
         struct nvkmd_mem *ret = nvkmd_mem_ref(mem);
         simple_mtx_unlock(&dev->mems_mutex);
         return ret;
      }
   }
   simple_mtx_unlock(&dev->mems_mutex);
   return NULL;
}

void
nvkmd_mem_init(struct nvkmd_dev *dev,
               struct nvkmd_mem *mem,
               const struct nvkmd_mem_ops *ops,
               enum nvkmd_mem_flags flags,
               uint64_t size_B,
               uint32_t bind_align_B)
{
   *mem = (struct nvkmd_mem) {
      .ops = ops,
      .dev = dev,
      .refcnt = 1,
      .flags = flags,
      .bind_align_B = bind_align_B,
      .size_B = size_B,
   };
   simple_mtx_init(&mem->map_mutex, mtx_plain);
}

VkResult
nvkmd_dev_alloc_mem(struct nvkmd_dev *dev,
                    struct vk_object_base *log_obj,
                    uint64_t size_B, uint64_t align_B,
                    enum nvkmd_mem_flags flags,
                    struct nvkmd_mem **mem_out)
{
   VkResult res = dev->ops->alloc_mem(dev, log_obj, size_B, align_B, flags, mem_out);
   if (res == VK_SUCCESS)
      dev_add_mem(dev, *mem_out);
   return res;
}

VkResult
nvkmd_dev_alloc_tiled_mem(struct nvkmd_dev *dev,
                          struct vk_object_base *log_obj,
                          uint64_t size_B, uint64_t align_B,
                          uint8_t pte_kind, uint16_t tile_mode,
                          enum nvkmd_mem_flags flags,
                          struct nvkmd_mem **mem_out)
{
   VkResult res = dev->ops->alloc_tiled_mem(dev, log_obj, size_B, align_B,
                                            pte_kind, tile_mode, flags, mem_out);
   if (res == VK_SUCCESS)
      dev_add_mem(dev, *mem_out);
   return res;
}

VkResult
nvkmd_dev_alloc_mapped_mem(struct nvkmd_dev *dev,
                           struct vk_object_base *log_obj,
                           uint64_t size_B, uint64_t align_B,
                           enum nvkmd_mem_flags flags,
                           enum nvkmd_mem_map_flags map_flags,
                           struct nvkmd_mem **mem_out)
{
   struct nvkmd_mem *mem = NULL;
   VkResult res = nvkmd_dev_alloc_mem(dev, log_obj, size_B, align_B, flags | NVKMD_MEM_CAN_MAP, &mem);
   if (res != VK_SUCCESS)
      return res;

   assert(!(map_flags & NVKMD_MEM_MAP_FIXED));
   res = nvkmd_mem_map(mem, log_obj, map_flags, NULL, NULL);
   if (res != VK_SUCCESS) {
      nvkmd_mem_unref(mem);
      return res;
   }
   *mem_out = mem;
   return VK_SUCCESS;
}

VkResult
nvkmd_dev_import_dma_buf(struct nvkmd_dev *dev,
                         struct vk_object_base *log_obj,
                         int fd, uint64_t va_align_B,
                         struct nvkmd_mem **mem_out)
{
   VkResult res = dev->ops->import_dma_buf(dev, log_obj, fd, va_align_B, mem_out);
   if (res == VK_SUCCESS)
      dev_add_mem(dev, *mem_out);
   return res;
}

VkResult
nvkmd_dev_alloc_va(struct nvkmd_dev *dev,
                   struct vk_object_base *log_obj,
                   enum nvkmd_va_flags flags, uint8_t pte_kind,
                   uint64_t size_B, uint64_t align_B,
                   uint64_t fixed_addr, struct nvkmd_va **va_out)
{
   return dev->ops->alloc_va(dev, log_obj, flags, pte_kind, size_B, align_B, fixed_addr, va_out);
}

void
nvkmd_va_free(struct nvkmd_va *va)
{
   va->ops->free(va);
}

VkResult
nvkmd_va_bind_mem(struct nvkmd_va *va,
                  struct vk_object_base *log_obj,
                  uint64_t va_offset_B,
                  struct nvkmd_mem *mem,
                  uint64_t mem_offset_B,
                  uint64_t range_B)
{
   assert(va_offset_B <= va->size_B && va_offset_B + range_B <= va->size_B);
   assert(mem_offset_B <= mem->size_B && mem_offset_B + range_B <= mem->size_B);
   assert(va->addr % mem->bind_align_B == 0);
   assert(va_offset_B % mem->bind_align_B == 0);
   assert(mem_offset_B % mem->bind_align_B == 0);
   assert(range_B % mem->bind_align_B == 0);
   return va->ops->bind_mem(va, log_obj, va_offset_B, mem, mem_offset_B, range_B);
}

VkResult
nvkmd_va_unbind(struct nvkmd_va *va,
                struct vk_object_base *log_obj,
                uint64_t va_offset_B,
                uint64_t range_B)
{
   assert(va_offset_B <= va->size_B && va_offset_B + range_B <= va->size_B);
   return va->ops->unbind(va, log_obj, va_offset_B, range_B);
}

VkResult
nvkmd_ctx_exec(struct nvkmd_ctx *ctx,
               struct vk_object_base *log_obj,
               uint32_t exec_count,
               const struct nvkmd_ctx_exec *execs)
{
   VkResult res = ctx->ops->exec(ctx, log_obj, exec_count, execs);
   if (res == VK_SUCCESS && (ctx->dev->pdev->debug_flags & NVK_DEBUG_PUSH_SYNC))
      res = ctx->ops->sync(ctx, log_obj);
   return res;
}

VkResult
nvkmd_ctx_bind(struct nvkmd_ctx *ctx,
               struct vk_object_base *log_obj,
               uint32_t bind_count,
               const struct nvkmd_ctx_bind *binds)
{
   for (uint32_t i = 0; i < bind_count; i++) {
      assert(binds[i].va_offset_B <= binds[i].va->size_B);
      assert(binds[i].va_offset_B + binds[i].range_B <= binds[i].va->size_B);
      if (binds[i].op == NVKMD_BIND_OP_BIND) {
         assert(binds[i].mem_offset_B <= binds[i].mem->size_B);
         assert(binds[i].mem_offset_B + binds[i].range_B <= binds[i].mem->size_B);
      } else {
         assert(binds[i].mem == NULL);
      }
   }
   return ctx->ops->bind(ctx, log_obj, bind_count, binds);
}

void
nvkmd_mem_unref(struct nvkmd_mem *mem)
{
   assert(p_atomic_read(&mem->refcnt) > 0);
   if (!p_atomic_dec_zero(&mem->refcnt))
      return;

   if (mem->client_map)
      mem->ops->unmap(mem, NVKMD_MEM_MAP_CLIENT, mem->client_map);
   if (mem->map)
      mem->ops->unmap(mem, 0, mem->map);

   dev_remove_mem(mem->dev, mem);
   mem->ops->free(mem);
}

VkResult
nvkmd_mem_map(struct nvkmd_mem *mem, struct vk_object_base *log_obj,
              enum nvkmd_mem_map_flags flags, void *fixed_addr, void **map_out)
{
   void *map = NULL;
   assert((fixed_addr == NULL) == !(flags & NVKMD_MEM_MAP_FIXED));

   if (flags & NVKMD_MEM_MAP_CLIENT) {
      assert(mem->client_map == NULL);
      VkResult res = mem->ops->map(mem, log_obj, flags, fixed_addr, &map);
      if (res != VK_SUCCESS)
         return res;
      mem->client_map = map;
   } else {
      assert(!(flags & NVKMD_MEM_MAP_FIXED));
      simple_mtx_lock(&mem->map_mutex);
      VkResult res = VK_SUCCESS;
      if (!mem->map) {
         res = mem->ops->map(mem, log_obj, NVKMD_MEM_MAP_RDWR, NULL, &map);
         if (res == VK_SUCCESS)
            mem->map = map;
      } else {
         map = mem->map;
      }
      if (res == VK_SUCCESS)
         mem->map_cnt++;
      simple_mtx_unlock(&mem->map_mutex);
      if (res != VK_SUCCESS)
         return res;
   }

   if (map_out)
      *map_out = map;
   return VK_SUCCESS;
}

void
nvkmd_mem_unmap(struct nvkmd_mem *mem, enum nvkmd_mem_map_flags flags)
{
   if (flags & NVKMD_MEM_MAP_CLIENT) {
      assert(mem->client_map != NULL);
      mem->ops->unmap(mem, flags, mem->client_map);
      mem->client_map = NULL;
   } else {
      assert(mem->map != NULL);
      simple_mtx_lock(&mem->map_mutex);
      if (--mem->map_cnt == 0) {
         mem->ops->unmap(mem, flags, mem->map);
         mem->map = NULL;
      }
      simple_mtx_unlock(&mem->map_mutex);
   }
}

void
nvkmd_mem_sync_to_gpu(struct nvkmd_mem *mem, bool client_map, uint64_t offset_B, uint64_t range_B)
{
   if (mem->flags & NVKMD_MEM_COHERENT)
      return;
   if (mem->ops->sync_to_gpu)
      mem->ops->sync_to_gpu(mem, offset_B, range_B);
   (void)client_map;
}

void
nvkmd_mem_sync_from_gpu(struct nvkmd_mem *mem, bool client_map, uint64_t offset_B, uint64_t range_B)
{
   if (mem->flags & NVKMD_MEM_COHERENT)
      return;
   if (mem->ops->sync_from_gpu)
      mem->ops->sync_from_gpu(mem, offset_B, range_B);
   (void)client_map;
}
