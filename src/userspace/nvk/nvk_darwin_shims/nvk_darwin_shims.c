/* SPDX-License-Identifier: MIT
 * Clean Darwin link-time shims enabling unmodified upstream Mesa NVK sources
 * to bind directly to nvkmd_darwin (IOAccelerator -> NVGeForce -> NVRMOpenKPI)
 * with zero submodule modifications and zero build-time source rewriting.
 */

#include "nvkmd_darwin/nvkmd_darwin.h"
#include "nvk_device.h"
#include "nvk_rust.h"
#include "vk_drm_syncobj.h"
#include "wsi_common.h"
#include "xf86drm.h"

#include "util/build_id.h"
#include "util/hex.h"

#include <dlfcn.h>
#include <mach-o/loader.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ============================================================================
 * 1. Physical device enumeration shim (called by unmodified vk_instance.c)
 * ============================================================================ */

int
drmGetDevices2(uint32_t flags, drmDevicePtr devices[], int max_devices)
{
   (void)flags;
   if (!devices || max_devices <= 0)
      return 0;

   const uint32_t count = nvkmd_darwin_enumerate_gpu_count();
   const int n = (int)(count < (uint32_t)max_devices ? count : (uint32_t)max_devices);
   for (int i = 0; i < n; i++) {
      drmDevicePtr d = (drmDevicePtr)calloc(1, sizeof(*d));
      if (!d)
         return i;
      d->darwin_gpu_index = (uint32_t)i;
      devices[i] = d;
   }
   return n;
}

void
drmFreeDevices(drmDevicePtr devices[], int count)
{
   if (!devices)
      return;
   for (int i = 0; i < count; i++) {
      free(devices[i]);
      devices[i] = NULL;
   }
}

/* Called by unmodified mesa/src/nouveau/vulkan/nvkmd/nvkmd.c */
VkResult
nvkmd_nouveau_try_create_pdev(struct _drmDevice *drm_device,
                              struct vk_object_base *log_obj,
                              enum nvk_debug debug_flags,
                              struct nvkmd_pdev **pdev_out)
{
   const uint32_t gpu_index = drm_device ? drm_device->darwin_gpu_index : 0U;
   return nvkmd_darwin_try_create_pdev(gpu_index, log_obj, debug_flags, pdev_out);
}

/* ============================================================================
 * 2. Sync device resolver & payload copy shim (called by Mesa runtime & nvk_device.c)
 * ============================================================================ */

struct nvkmd_darwin_dev *
nvkmd_darwin_sync_resolve_dev(struct vk_device *vk_dev)
{
   if (!vk_dev)
      return NULL;
   struct nvk_device *dev = container_of(vk_dev, struct nvk_device, vk);
   return dev->nvkmd ? nvkmd_darwin_dev(dev->nvkmd) : NULL;
}

void
vk_drm_syncobj_finish(struct vk_device *device, struct vk_sync *sync)
{
   (void)device;
   (void)sync;
}

struct util_sync_provider;
struct util_sync_provider *
util_sync_provider_drm(int drm_fd)
{
   (void)drm_fd;
   return NULL;
}

VkResult
vk_drm_syncobj_copy_payloads(struct vk_device *device,
                             uint32_t wait_count,
                             const struct vk_sync_wait *waits,
                             uint32_t signal_count,
                             const struct vk_sync_signal *signals)
{
   (void)device;
   if (wait_count > 0 && waits != NULL) {
      struct nvkmd_darwin_sync *first = nvkmd_darwin_sync(waits[0].sync);
      struct timespec ts;
      clock_gettime(CLOCK_MONOTONIC, &ts);
      const uint64_t deadline = (uint64_t)ts.tv_sec * 1000000000ULL +
                                (uint64_t)ts.tv_nsec + 10000000000ULL;
      VkResult vr = nvkmd_darwin_sync_cpu_wait(first->dev, wait_count, waits,
                                               VK_SYNC_WAIT_COMPLETE, deadline);
      if (vr != VK_SUCCESS)
         return vr;
   }
   for (uint32_t i = 0; i < signal_count; i++) {
      struct nvkmd_darwin_sync *s = nvkmd_darwin_sync(signals[i].sync);
      VkResult vr = nvkmd_darwin_sync_cpu_signal(s, signals[i].signal_value);
      if (vr != VK_SUCCESS)
         return vr;
   }
   return VK_SUCCESS;
}

/* ============================================================================
 * 3. Mach-O LC_UUID build-id shim (20-byte length expected by nvk_instance.c)
 * ============================================================================ */

struct build_id_note {
   uint8_t padded_id[20];
};

static struct build_id_note g_darwin_build_id;
static bool g_darwin_build_id_init = false;

const struct build_id_note *
build_id_find_nhdr_for_addr(const void *addr)
{
   if (g_darwin_build_id_init)
      return &g_darwin_build_id;

   memset(&g_darwin_build_id, 0, sizeof(g_darwin_build_id));
   Dl_info info;
   if (dladdr(addr, &info) && info.dli_fbase) {
      const struct mach_header *hdr = (const struct mach_header *)info.dli_fbase;
      const struct load_command *cmd = NULL;
      if (hdr->magic == MH_MAGIC_64 || hdr->magic == MH_CIGAM_64)
         cmd = (const struct load_command *)((const struct mach_header_64 *)hdr + 1);
      else if (hdr->magic == MH_MAGIC || hdr->magic == MH_CIGAM)
         cmd = (const struct load_command *)(hdr + 1);

      if (cmd) {
         for (uint32_t i = 0; i < hdr->ncmds; i++) {
            if (cmd->cmd == LC_UUID) {
               const struct uuid_command *uc = (const struct uuid_command *)cmd;
               memcpy(g_darwin_build_id.padded_id, uc->uuid, 16);
               g_darwin_build_id_init = true;
               return &g_darwin_build_id;
            }
            cmd = (const struct load_command *)((const char *)cmd + cmd->cmdsize);
         }
      }
   }

   /* Deterministic fallback tag if LC_UUID was stripped */
   memcpy(g_darwin_build_id.padded_id, "NVKMD-DARWIN-ABI-V01", 20);
   g_darwin_build_id_init = true;
   return &g_darwin_build_id;
}

unsigned
build_id_length(const struct build_id_note *note)
{
   (void)note;
   return 20U;
}

const uint8_t *
build_id_data(const struct build_id_note *note)
{
   return note ? note->padded_id : g_darwin_build_id.padded_id;
}

void
copy_build_id_to_sha1(uint8_t sha1[BLAKE3_KEY_LEN], const struct build_id_note *note)
{
   memset(sha1, 0, BLAKE3_KEY_LEN);
   memcpy(sha1, build_id_data(note), 20U);
}

void
_mesa_sha1_format(char *buf, const unsigned char *sha1)
{
   mesa_bytes_to_hex(buf, sha1, BLAKE3_KEY_LEN);
}

/* ============================================================================
 * 4. Optional NVDEC video decode stubs (disabled on macOS)
 * ============================================================================ */

void
nvk_video_create_video_session(struct nvk_video_session *vid)
{
   if (vid)
      vid->rust = NULL;
}

void
nvk_video_destroy_video_session(struct nvk_video_session *vid)
{
   if (vid)
      vid->rust = NULL;
}

VkResult
nvk_push_video_decode_state_init(struct nvk_queue *queue, struct nv_push *p)
{
   (void)queue;
   (void)p;
   return VK_SUCCESS;
}

void
nvk_cmd_buffer_begin_video_decode(struct nvk_cmd_buffer *cmd,
                                  const VkCommandBufferBeginInfo *begin_info)
{
   (void)cmd;
   (void)begin_info;
}

void
nvk_video_cmd_begin_video_coding_khr(struct nvk_cmd_buffer *cmd,
                                     const VkVideoBeginCodingInfoKHR *begin_info)
{
   (void)cmd;
   (void)begin_info;
}

VkResult
nvk_video_cmd_decode_video_khr(struct nvk_cmd_buffer *cmd,
                               const VkVideoDecodeInfoKHR *frame_info)
{
   (void)cmd;
   (void)frame_info;
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

/* ============================================================================
 * 5. Minimal WSI stubs (full Darwin Metal/IOSurface WSI is in libnvk_darwin_wsi)
 * ============================================================================ */

const struct vk_instance_entrypoint_table wsi_instance_entrypoints = { 0 };
const struct vk_physical_device_entrypoint_table wsi_physical_device_entrypoints = { 0 };
const struct vk_device_entrypoint_table wsi_device_entrypoints = { 0 };

VkResult
wsi_common_create_swapchain_image(const struct wsi_device *wsi,
                                  const VkImageCreateInfo *pCreateInfo,
                                  VkImage *pImage)
{
   (void)wsi;
   (void)pCreateInfo;
   (void)pImage;
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VkDeviceMemory
wsi_common_get_memory(VkSwapchainKHR _swapchain, uint32_t index)
{
   (void)_swapchain;
   (void)index;
   return VK_NULL_HANDLE;
}
