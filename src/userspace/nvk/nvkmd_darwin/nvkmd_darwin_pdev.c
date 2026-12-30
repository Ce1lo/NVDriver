/*
 * nvkmd_darwin_pdev.c
 * Physical device enumeration & nv_device_info population via NVAccelerator + NVSharedUserClient.
 *
 * Copyright © 2026 lzhoang2801. All rights reserved.
 */

#include "nvkmd_darwin.h"

#include "util/cache_ops.h"
#include "util/os_misc.h"

#include <CoreFoundation/CoreFoundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void
populate_sm_topology(struct nv_device_info *info)
{
   /* Per-architecture SM topology matching Mesa's nouveau_ws_device / NVIDIA architectural limits. */
   if (info->sm >= 120) {
      /* Blackwell (SM 12.0) */
      info->mp_per_tpc = 2;
      info->max_warps_per_mp = 48;
      info->max_blocks_per_mp = 24;
      info->max_smem_per_wg_kB = 99;
      static const uint16_t smem[] = { 0, 8, 16, 32, 64, 100 };
      memcpy(info->sm_smem_sizes_kB, smem, sizeof(smem));
      info->sm_smem_size_count = ARRAY_SIZE(smem);
   } else if (info->sm >= 89) {
      /* Ada Lovelace (SM 8.9) */
      info->mp_per_tpc = 2;
      info->max_warps_per_mp = 48;
      info->max_blocks_per_mp = 24;
      info->max_smem_per_wg_kB = 99;
      static const uint16_t smem[] = { 0, 8, 16, 32, 64, 100 };
      memcpy(info->sm_smem_sizes_kB, smem, sizeof(smem));
      info->sm_smem_size_count = ARRAY_SIZE(smem);
   } else if (info->sm >= 86) {
      /* Ampere GA10x (SM 8.6) */
      info->mp_per_tpc = 2;
      info->max_warps_per_mp = 48;
      info->max_blocks_per_mp = 16;
      info->max_smem_per_wg_kB = 99;
      static const uint16_t smem[] = { 0, 8, 16, 32, 64, 100 };
      memcpy(info->sm_smem_sizes_kB, smem, sizeof(smem));
      info->sm_smem_size_count = ARRAY_SIZE(smem);
   } else if (info->sm >= 80) {
      /* Ampere GA100 (SM 8.0) */
      info->mp_per_tpc = 2;
      info->max_warps_per_mp = 64;
      info->max_blocks_per_mp = 32;
      info->max_smem_per_wg_kB = 163;
      static const uint16_t smem[] = { 0, 8, 16, 32, 64, 100, 132, 164 };
      memcpy(info->sm_smem_sizes_kB, smem, sizeof(smem));
      info->sm_smem_size_count = ARRAY_SIZE(smem);
   } else {
      /* Turing (SM 7.5) */
      info->mp_per_tpc = 2;
      info->max_warps_per_mp = 32;
      info->max_blocks_per_mp = 16;
      info->max_smem_per_wg_kB = 64;
      static const uint16_t smem[] = { 32, 64 };
      memcpy(info->sm_smem_sizes_kB, smem, sizeof(smem));
      info->sm_smem_size_count = ARRAY_SIZE(smem);
   }
}

uint32_t
nvkmd_darwin_enumerate_gpu_count(void)
{
   io_iterator_t iter = IO_OBJECT_NULL;
   CFMutableDictionaryRef match = IOServiceMatching("NVAccelerator");
   if (!match)
      return 0;
   if (IOServiceGetMatchingServices(kIOMainPortDefault, match, &iter) != KERN_SUCCESS)
      return 0;

   uint32_t count = 0;
   io_service_t svc;
   while ((svc = IOIteratorNext(iter)) != IO_OBJECT_NULL) {
      count++;
      IOObjectRelease(svc);
   }
   IOObjectRelease(iter);
   return count;
}

VkResult
nvkmd_darwin_try_create_pdev(uint32_t gpu_index,
                             struct vk_object_base *log_obj,
                             enum nvk_debug debug_flags,
                             struct nvkmd_pdev **pdev_out)
{
   (void)log_obj;
   if (!pdev_out)
      return VK_ERROR_INITIALIZATION_FAILED;
   *pdev_out = NULL;

   const IOAccelFns *ioa = nvkmd_darwin_ioaccel_fns();
   if (!ioa->available)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   uint64_t registry_id = 0;
   io_service_t svc = nvkmd_darwin_find_accelerator_service(gpu_index, &registry_id);
   if (svc == IO_OBJECT_NULL)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   /* Require NVGeForce with NVSharedUserClient ABI support (v1+ / v2 lock-safe pin-at-create). */
   const uint32_t abi_ver = nvkmd_darwin_query_abi_version(svc);
   if (abi_ver < NV_KERNEL_DARWIN_ABI_MIN_VERSION) {
      IOObjectRelease(svc);
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }

   IOAccelDeviceRef accel_dev = ioa->device_create_with_api(svc, "Vulkan");
   if (!accel_dev) {
      IOObjectRelease(svc);
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }
   IOAccelSharedRef accel_shared = ioa->shared_create(accel_dev);
   if (!accel_shared) {
      ioa->device_release(accel_dev);
      IOObjectRelease(svc);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   io_connect_t shared_conn = ioa->shared_get_connect(accel_shared);
   NVKernelDeviceInfoOut hw_info;
   memset(&hw_info, 0, sizeof(hw_info));
   IOReturn kr = nvkmd_darwin_kabi_get_device_info(shared_conn, &hw_info);

   ioa->shared_release(accel_shared);
   ioa->device_release(accel_dev);
   IOObjectRelease(svc);

   if (kr != kIOReturnSuccess || hw_info.abiVersion < NV_KERNEL_DARWIN_ABI_MIN_VERSION || hw_info.clsEng3D == 0)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   struct nvkmd_darwin_pdev *pdev = calloc(1, sizeof(*pdev));
   if (!pdev)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   pdev->base.ops = &nvkmd_darwin_pdev_ops;
   pdev->base.debug_flags = debug_flags;
   pdev->gpu_index = gpu_index;
   pdev->registry_id = registry_id;
   pdev->hw_info = hw_info;

   struct nv_device_info *di = &pdev->base.dev_info;
   di->type = NV_DEVICE_TYPE_DIS;
   di->device_id = hw_info.pciDeviceId;
   di->chipset = hw_info.chipset;
   snprintf(di->device_name, sizeof(di->device_name), "%s", hw_info.chipName);
   snprintf(di->chipset_name, sizeof(di->chipset_name), "NV%X", hw_info.chipset);

   di->pci.domain = (uint16_t)hw_info.pciDomain;
   di->pci.bus = hw_info.pciBus;
   di->pci.dev = hw_info.pciDevice;
   di->pci.func = hw_info.pciFunction;
   di->pci.revision_id = hw_info.pciRevisionId;

   di->sm = hw_info.smVersion;
   di->gpc_count = (uint8_t)(hw_info.gpcCount ? hw_info.gpcCount : 1U);
   di->tpc_count = (uint16_t)(hw_info.tpcCount ? hw_info.tpcCount : 1U);
   populate_sm_topology(di);

   di->has_transfer_queue = (hw_info.clsCopy != 0);
   di->has_video = false;
   di->nc_atom_size_B = (uint16_t)util_cache_granularity();
   if (di->nc_atom_size_B == 0)
      di->nc_atom_size_B = 64;

   di->cls_copy = (uint16_t)hw_info.clsCopy;
   di->cls_eng2d = (uint16_t)hw_info.clsEng2D;
   di->cls_eng3d = (uint16_t)hw_info.clsEng3D;
   di->cls_m2mf = (uint16_t)hw_info.clsM2mf;
   di->cls_compute = (uint16_t)hw_info.clsCompute;
   di->cls_gpfifo = (uint16_t)hw_info.clsGpfifo;
   di->cls_vdec = 0;

   di->vram_size_B = hw_info.vramSizeBytes;
   /* Expose the true mappable BAR1 WC budget (strictly < vram_size_B) so Mesa NVK's
    * VK_EXT_host_image_copy restricts HOST_TRANSFER images to HOST_VISIBLE memory types
    * (BAR1 WC / GART) rather than non-mappable private VRAM (mt[0]), while render targets
    * and depth buffers still get private VRAM with 2 MiB huge pages and CBC/DCC compression. */
   uint64_t bar_budget = (hw_info.bar1WcBudgetBytes * 3ULL) / 4ULL;
   if (bar_budget == 0 || bar_budget > hw_info.bar1LengthBytes)
      bar_budget = hw_info.bar1LengthBytes;
   if (di->vram_size_B > (64ULL << 20) && bar_budget >= di->vram_size_B)
      bar_budget = di->vram_size_B - (64ULL << 20);
   di->bar_size_B = bar_budget;

   if (hw_info.zcullSubregionCount > 0) {
      di->has_zcull_info = true;
      di->zcull_info.width_align_pixels = hw_info.zcullWidthAlignPixels;
      di->zcull_info.height_align_pixels = hw_info.zcullHeightAlignPixels;
      di->zcull_info.pixel_squares_by_aliquots = hw_info.zcullPixelSquaresByAliquots;
      di->zcull_info.aliquot_total = hw_info.zcullAliquotTotal;
      di->zcull_info.zcull_region_byte_multiplier = hw_info.zcullRegionByteMultiplier;
      di->zcull_info.zcull_region_header_size = hw_info.zcullRegionHeaderSize;
      di->zcull_info.zcull_subregion_header_size = hw_info.zcullSubregionHeaderSize;
      di->zcull_info.subregion_count = hw_info.zcullSubregionCount;
      di->zcull_info.subregion_width_align_pixels = hw_info.zcullSubregionWidthAlignPixels;
      di->zcull_info.subregion_height_align_pixels = hw_info.zcullSubregionHeightAlignPixels;
   }

   pdev->base.kmd_info = (struct nvkmd_info) {
      .has_dma_buf = false,
      .has_get_vram_used = true,
      .has_alloc_tiled = true,
      .has_map_fixed = true,
      .has_overmap = true,
      .has_compression = (hw_info.compressionSupported != 0) &&
                         !(debug_flags & NVK_DEBUG_NO_COMPRESSION),
   };

   uint64_t os_page_size = 4096;
   os_get_page_size(&os_page_size);
   pdev->base.bind_align_B = (uint32_t)os_page_size;

   pdev->sync_type = nvkmd_darwin_sync_get_type();
   pdev->sync_types[0] = &pdev->sync_type;
   pdev->sync_types[1] = NULL;
   pdev->base.sync_types = pdev->sync_types;

   *pdev_out = &pdev->base;
   return VK_SUCCESS;
}

static void
nvkmd_darwin_pdev_destroy(struct nvkmd_pdev *_pdev)
{
   struct nvkmd_darwin_pdev *pdev = nvkmd_darwin_pdev(_pdev);
   free(pdev);
}

static uint64_t
nvkmd_darwin_pdev_get_vram_used(struct nvkmd_pdev *_pdev)
{
   struct nvkmd_darwin_pdev *pdev = nvkmd_darwin_pdev(_pdev);
   io_service_t svc = nvkmd_darwin_find_accelerator_service(pdev->gpu_index, NULL);
   if (svc == IO_OBJECT_NULL)
      return 0;
   const uint64_t used = nvkmd_darwin_query_vram_used_bytes(svc);
   IOObjectRelease(svc);
   return used;
}

static int
nvkmd_darwin_pdev_get_drm_primary_fd(struct nvkmd_pdev *_pdev)
{
   (void)_pdev;
   return -1;
}

const struct nvkmd_pdev_ops nvkmd_darwin_pdev_ops = {
   .destroy = nvkmd_darwin_pdev_destroy,
   .get_vram_used = nvkmd_darwin_pdev_get_vram_used,
   .get_drm_primary_fd = nvkmd_darwin_pdev_get_drm_primary_fd,
   .create_dev = nvkmd_darwin_create_dev,
};
