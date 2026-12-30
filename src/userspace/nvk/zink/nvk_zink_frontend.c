// SPDX-License-Identifier: MIT
// Clean macOS Gallium/Zink OpenGL frontend for libnvk_zink.dylib.
// Primary path: renders into regular Gallium offscreen VRAM render targets and
// streams frames directly onto CAMetalLayer via libnvk_nvdriver_wsi's hardware
// Async Copy Engine zero-CPU-copy IOSurface presenter (zero Kopper lockstep).
// Fallback path: Zink KOPPER_METAL (VK_EXT_metal_surface) when NVKZINK_USE_KOPPER=1.

#include "nvk_zink_api.h"

#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_dl.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/simple_mtx.h"
#include "util/xmlconfig.h"
#include "util/driconf.h"

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "frontend/api.h"
#include "frontend/sw_winsys.h"
#include "sw/null/null_sw_winsys.h"
#include "kopper_interface.h"

#include "zink_public.h"
#include "zink_types.h"
#include "zink_fence.h"
#include "zink_resource.h"
#include "zink_screen.h"
#include "zink_kopper.h"

#include "main/glthread.h"
#include "state_tracker/st_context.h"
#include "glapi/glapi.h"

#include <vulkan/vulkan.h>

#include <sched.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void *(*pfn_nvk_wsi_direct_create_t)(VkDevice device, void *ca_metal_layer,
                                             uint32_t width, uint32_t height,
                                             VkFormat format, int swap_interval);
typedef void (*pfn_nvk_wsi_direct_destroy_t)(void *p);
typedef void (*pfn_nvk_wsi_direct_drain_t)(void *p);
typedef void (*pfn_nvk_wsi_direct_set_swap_interval_t)(void *p, int swap_interval);
typedef void (*pfn_nvk_wsi_direct_resize_t)(void *p, uint32_t width, uint32_t height);
typedef uint64_t (*pfn_nvk_wsi_direct_get_pace_us_t)(void *p);
typedef bool (*pfn_nvk_wsi_direct_present_t)(void *p, VkImage src_image,
                                             VkImageLayout src_layout,
                                             uint32_t width, uint32_t height,
                                             VkSemaphore timeline_sem,
                                             uint64_t timeline_val,
                                             volatile uint32_t *busy_flag,
                                             bool sync_now);

struct nvk_zink_screen {
   struct pipe_frontend_screen fscreen;
   struct sw_winsys *sw_winsys;
   struct driOptionCache option_info;
   struct driOptionCache option_cache;
   int refcnt;

   bool use_direct_present;
   pfn_nvk_wsi_direct_create_t direct_create;
   pfn_nvk_wsi_direct_destroy_t direct_destroy;
   pfn_nvk_wsi_direct_drain_t direct_drain;
   pfn_nvk_wsi_direct_set_swap_interval_t direct_set_swap_interval;
   pfn_nvk_wsi_direct_resize_t direct_resize;
   pfn_nvk_wsi_direct_get_pace_us_t direct_get_pace_us;
   pfn_nvk_wsi_direct_present_t direct_present;
};

#define NVK_ZINK_DIRECT_RING_SIZE  3
#define NVK_ZINK_SWAP_FENCE_SLOTS  4
#define NVK_ZINK_GPU_FENCE_SLOTS   4

struct nvk_zink_drawable {
   struct pipe_frontend_drawable base;
   struct st_visual visual;
   struct nvk_zink_screen *zscreen_wrap;
   struct pipe_screen *screen;
   struct kopper_loader_info info;
   struct pipe_resource *textures[ST_ATTACHMENT_COUNT];
   struct pipe_resource *msaa_textures[ST_ATTACHMENT_COUNT];

   /* Direct zero-copy presenter ring (non-Kopper primary path) */
   bool direct_mode;
   void *direct_presenter;
   struct util_queue async_pres_queue;
   bool async_pres_queue_init;
   struct pipe_resource *ring[NVK_ZINK_DIRECT_RING_SIZE];
   volatile uint32_t ring_busy[NVK_ZINK_DIRECT_RING_SIZE];
   uint32_t cur_ring;
   uint64_t last_present_ns;
   uint64_t present_pace_ns;
   uint64_t swap_count;

   void *metal_layer;
   uint32_t width;
   uint32_t height;
   uint32_t new_width;
   uint32_t new_height;
   unsigned mask;
   int swap_interval;
   bool layer_dirty;
   bool flushing;
};

struct nvk_zink_context {
   struct nvk_zink_screen *screen;
   struct st_context *st;
   struct nvk_zink_drawable *drawable;
   struct util_queue_fence swap_fences[NVK_ZINK_SWAP_FENCE_SLOTS];
   uint32_t swap_fence_idx;
   uint64_t max_inflight;
   uint64_t cached_gpu_done;
   uint32_t flush_batch;
   uint32_t frames_since_flush;
   bool double_buffered;
   bool async_swap;
};

static simple_mtx_t g_screen_mtx = SIMPLE_MTX_INITIALIZER;
static struct nvk_zink_screen *g_shared_screen = NULL;
static uint32_t g_drawable_id = 0;

static __thread char t_last_error[256] = "";

static void
set_last_error(const char *fmt, ...)
{
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(t_last_error, sizeof(t_last_error), fmt, ap);
   va_end(ap);
}

static inline struct nvk_zink_drawable *
as_drawable(struct pipe_frontend_drawable *d)
{
   return (struct nvk_zink_drawable *)d;
}

static void
drawable_drain_direct(struct nvk_zink_drawable *dr)
{
   if (!dr)
      return;
   if (dr->async_pres_queue_init)
      util_queue_finish(&dr->async_pres_queue);
   if (dr->direct_presenter && dr->zscreen_wrap && dr->zscreen_wrap->direct_drain)
      dr->zscreen_wrap->direct_drain(dr->direct_presenter);
   for (int i = 0; i < NVK_ZINK_DIRECT_RING_SIZE; i++)
      __atomic_store_n(&dr->ring_busy[i], 0u, __ATOMIC_RELEASE);
}

static void
drawable_release_textures(struct nvk_zink_drawable *dr)
{
   drawable_drain_direct(dr);
   for (int i = 0; i < NVK_ZINK_DIRECT_RING_SIZE; i++)
      pipe_resource_reference(&dr->ring[i], NULL);
   for (int i = 0; i < ST_ATTACHMENT_COUNT; i++) {
      pipe_resource_reference(&dr->textures[i], NULL);
      pipe_resource_reference(&dr->msaa_textures[i], NULL);
   }
   dr->cur_ring = 0;
   dr->mask = 0;
}

static void
drawable_resolve_msaa(struct pipe_context *pipe,
                      struct pipe_resource *dst,
                      struct pipe_resource *src)
{
   if (!pipe || !dst || !src)
      return;
   struct pipe_blit_info blit;
   memset(&blit, 0, sizeof(blit));
   blit.dst.resource = dst;
   blit.dst.box.width = dst->width0;
   blit.dst.box.height = dst->height0;
   blit.dst.box.depth = 1;
   blit.dst.format = dst->format;
   blit.src.resource = src;
   blit.src.box.width = src->width0;
   blit.src.box.height = src->height0;
   blit.src.box.depth = 1;
   blit.src.format = src->format;
   blit.mask = PIPE_MASK_RGBA;
   blit.filter = PIPE_TEX_FILTER_NEAREST;
   pipe->blit(pipe, &blit);
}

struct swap_before_flush_args {
   struct st_context *st;
   struct nvk_zink_drawable *dr;
   enum st_attachment_type att;
   bool on_glthread;
};

static void
swap_before_flush_cb(void *opaque)
{
   struct swap_before_flush_args *args = (struct swap_before_flush_args *)opaque;
   struct pipe_context *pipe = args->st->pipe;
   struct nvk_zink_drawable *dr = args->dr;
   struct pipe_resource *ptex = dr->textures[args->att];
   if (!pipe || !ptex)
      return;
   if (!args->on_glthread && args->st->ctx)
      _mesa_glthread_finish(args->st->ctx);
   if (dr->visual.samples > 1 && dr->msaa_textures[args->att])
      drawable_resolve_msaa(pipe, ptex, dr->msaa_textures[args->att]);
   if (pipe->flush_resource)
      pipe->flush_resource(pipe, ptex);
}

static void
direct_present_resource(struct st_context *st,
                        struct nvk_zink_drawable *dr,
                        struct pipe_resource *ptex,
                        volatile uint32_t *busy_flag,
                        bool sync_now)
{
   if (!st || !dr || !ptex || !dr->direct_presenter)
      return;
   struct nvk_zink_screen *sw = dr->zscreen_wrap;
   struct zink_screen *zscreen = zink_screen(dr->screen);

   if (dr->visual.samples > 1) {
      enum st_attachment_type ms_att = dr->msaa_textures[ST_ATTACHMENT_BACK_LEFT]
                                          ? ST_ATTACHMENT_BACK_LEFT
                                          : ST_ATTACHMENT_FRONT_LEFT;
      if (dr->msaa_textures[ms_att])
         drawable_resolve_msaa(st->pipe, ptex, dr->msaa_textures[ms_att]);
   }

   /* Synchronous Gallium TC flush (CPU-only: submits batch to zscreen->flush_queue,
    * does NOT stall on GPU completion!). Then wait for flush_queue so vkQueueSubmit
    * has rung the doorbell and updated zscreen->last_submit_id. */
   st_context_flush(st, ST_FLUSH_END_OF_FRAME, NULL, NULL, NULL);
   if (zscreen->threaded_submit)
      util_queue_finish(&zscreen->flush_queue);

   uint64_t wait_val = 0;
   simple_mtx_lock(zscreen->queue_lock);
   wait_val = zscreen->last_submit_id;
   simple_mtx_unlock(zscreen->queue_lock);

   struct zink_resource *zres = zink_resource(ptex);
   if (!zres || !zres->obj || zres->obj->image == VK_NULL_HANDLE ||
       zres->layout == VK_IMAGE_LAYOUT_UNDEFINED) {
      return;
   }

   if (busy_flag) {
      /* Wait briefly if the Async CE copy on this ring slot is still finishing */
      while (__atomic_load_n(busy_flag, __ATOMIC_ACQUIRE) != 0u)
         sched_yield();
      __atomic_store_n(busy_flag, 1u, __ATOMIC_RELEASE);
   }

   sw->direct_present(dr->direct_presenter,
                      zres->obj->image,
                      zres->layout,
                      dr->width, dr->height,
                      zscreen->sem,
                      wait_val,
                      busy_flag,
                      sync_now);
}

static bool
drawable_flush_front(struct st_context *st,
                     struct pipe_frontend_drawable *drawable,
                     enum st_attachment_type statt)
{
   struct nvk_zink_drawable *dr = as_drawable(drawable);
   if (!st || !dr->metal_layer || statt != ST_ATTACHMENT_FRONT_LEFT)
      return true;
   if (dr->flushing)
      return true;
   struct pipe_resource *ptex = dr->textures[statt];
   if (!ptex)
      return true;
   dr->flushing = true;
   if (st->ctx)
      _mesa_glthread_finish(st->ctx);
   if (dr->direct_mode && dr->direct_presenter) {
      direct_present_resource(st, dr, ptex, NULL, true);
   } else {
      if (dr->visual.samples > 1 && dr->msaa_textures[statt])
         drawable_resolve_msaa(st->pipe, ptex, dr->msaa_textures[statt]);
      if (st->pipe && st->pipe->flush_resource)
         st->pipe->flush_resource(st->pipe, ptex);
      st_context_flush(st, ST_FLUSH_END_OF_FRAME, NULL, NULL, NULL);
      dr->screen->flush_frontbuffer(dr->screen, st->pipe,
                                    ptex, 0, 0, dr, 0, NULL);
   }
   dr->flushing = false;
   return true;
}

static bool
drawable_validate(struct st_context *st,
                  struct pipe_frontend_drawable *drawable,
                  const enum st_attachment_type *statts,
                  unsigned count,
                  struct pipe_resource **out,
                  struct pipe_resource **resolve)
{
   (void)st;
   if (resolve)
      *resolve = NULL;

   struct nvk_zink_drawable *dr = as_drawable(drawable);
   struct nvk_zink_screen *sw = dr->zscreen_wrap;
   uint32_t w = dr->new_width ? dr->new_width : 1u;
   uint32_t h = dr->new_height ? dr->new_height : 1u;

   unsigned req_mask = 0;
   for (unsigned i = 0; i < count; i++)
      req_mask |= (1u << statts[i]);

   bool resized = (dr->width != w || dr->height != h);
   if (dr->layer_dirty) {
      drawable_release_textures(dr);
      if (dr->direct_presenter && sw->direct_destroy) {
         sw->direct_destroy(dr->direct_presenter);
         dr->direct_presenter = NULL;
      }
      dr->width = w;
      dr->height = h;
      dr->layer_dirty = false;
      dr->direct_mode = (sw->use_direct_present && dr->metal_layer != NULL);
      if (dr->direct_mode) {
         struct zink_screen *zs = zink_screen(dr->screen);
         dr->direct_presenter = sw->direct_create(zs->dev, dr->metal_layer, w, h,
                                                  VK_FORMAT_B8G8R8A8_UNORM,
                                                  dr->swap_interval);
         if (dr->direct_presenter) {
            uint64_t pace_us = sw->direct_get_pace_us ? sw->direct_get_pace_us(dr->direct_presenter) : 6000ULL;
            dr->present_pace_ns = pace_us * 1000ULL;
         } else {
            dr->direct_mode = false;
         }
      }
   } else if (resized) {
      if (dr->direct_mode) {
         drawable_release_textures(dr);
         if (dr->direct_presenter && sw->direct_resize)
            sw->direct_resize(dr->direct_presenter, w, h);
      } else {
         for (int i = 0; i < ST_ATTACHMENT_COUNT; i++) {
            if (dr->textures[i] && i < ST_ATTACHMENT_DEPTH_STENCIL && dr->metal_layer) {
               dr->textures[i]->width0 = w;
               dr->textures[i]->height0 = h;
            } else {
               pipe_resource_reference(&dr->textures[i], NULL);
            }
            pipe_resource_reference(&dr->msaa_textures[i], NULL);
         }
      }
      dr->width = w;
      dr->height = h;
   }

   bool front_only = (req_mask & ST_ATTACHMENT_FRONT_LEFT_MASK) &&
                     !(req_mask & ST_ATTACHMENT_BACK_LEFT_MASK);

   struct pipe_resource templ;
   memset(&templ, 0, sizeof(templ));
   templ.target = PIPE_TEXTURE_2D;
   templ.width0 = w;
   templ.height0 = h;
   templ.depth0 = 1;
   templ.array_size = 1;
   templ.last_level = 0;
   templ.nr_samples = dr->visual.samples > 1 ? dr->visual.samples : 0;
   templ.nr_storage_samples = templ.nr_samples;

   if (dr->direct_mode) {
      /* Direct zero-copy mode: allocate a 3-slot regular VRAM render-target ring
       * (no Kopper swapchain, no per-frame VkSemaphore or AcquireNextImageKHR!). */
      if (!dr->ring[0]) {
         struct pipe_resource rt_templ = templ;
         rt_templ.format = dr->visual.color_format;
         rt_templ.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_DISPLAY_TARGET;
         rt_templ.nr_samples = 0;
         rt_templ.nr_storage_samples = 0;
         for (int r = 0; r < NVK_ZINK_DIRECT_RING_SIZE; r++) {
            dr->ring[r] = dr->screen->resource_create(dr->screen, &rt_templ);
            if (!dr->ring[r]) {
               set_last_error("Zink failed to allocate direct RT ring[%d] (%ux%u)", r, w, h);
               return false;
            }
            __atomic_store_n(&dr->ring_busy[r], 0u, __ATOMIC_RELEASE);
         }
         dr->cur_ring = 0;
      }

      for (unsigned i = 0; i < count; i++) {
         enum st_attachment_type att = statts[i];
         if (!dr->textures[att]) {
            switch (att) {
            case ST_ATTACHMENT_BACK_LEFT:
               pipe_resource_reference(&dr->textures[att], dr->ring[dr->cur_ring]);
               break;
            case ST_ATTACHMENT_FRONT_LEFT:
               pipe_resource_reference(&dr->textures[att], dr->ring[dr->cur_ring]);
               break;
            case ST_ATTACHMENT_FRONT_RIGHT:
            case ST_ATTACHMENT_BACK_RIGHT:
               pipe_resource_reference(&dr->textures[att], dr->ring[dr->cur_ring]);
               break;
            case ST_ATTACHMENT_DEPTH_STENCIL:
               if (dr->visual.depth_stencil_format != PIPE_FORMAT_NONE) {
                  templ.format = dr->visual.depth_stencil_format;
                  templ.bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_DISPLAY_TARGET;
                  dr->textures[att] = dr->screen->resource_create(dr->screen, &templ);
                  if (!dr->textures[att]) {
                     set_last_error("Zink failed to allocate depth-stencil (%ux%u)", w, h);
                     return false;
                  }
               }
               break;
            default:
               break;
            }
         }
         if (dr->visual.samples > 1 && att != ST_ATTACHMENT_DEPTH_STENCIL &&
             dr->textures[att] && dr->textures[att]->nr_samples <= 1 &&
             !dr->msaa_textures[att]) {
            struct pipe_resource msaa_templ = templ;
            msaa_templ.format = dr->visual.color_format;
            msaa_templ.bind = PIPE_BIND_RENDER_TARGET;
            msaa_templ.nr_samples = dr->visual.samples;
            msaa_templ.nr_storage_samples = dr->visual.samples;
            dr->msaa_textures[att] = dr->screen->resource_create(dr->screen, &msaa_templ);
         }
      }
   } else {
      /* Kopper fallback path (NVKZINK_USE_KOPPER=1 or headless offscreen) */
      for (int pass = 0; pass < 2; pass++) {
         for (unsigned i = 0; i < count; i++) {
            enum st_attachment_type att = statts[i];
            bool is_primary = (att == ST_ATTACHMENT_BACK_LEFT ||
                               (att == ST_ATTACHMENT_FRONT_LEFT && front_only));
            if ((pass == 0 && !is_primary) || (pass == 1 && is_primary))
               continue;
            if (!dr->textures[att]) {
               enum pipe_format fmt = PIPE_FORMAT_NONE;
               unsigned bind = 0;

               switch (att) {
               case ST_ATTACHMENT_FRONT_LEFT:
               case ST_ATTACHMENT_BACK_LEFT:
               case ST_ATTACHMENT_FRONT_RIGHT:
               case ST_ATTACHMENT_BACK_RIGHT:
                  fmt = dr->visual.color_format;
                  bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
                  if (is_primary)
                     bind |= PIPE_BIND_DISPLAY_TARGET;
                  break;
               case ST_ATTACHMENT_DEPTH_STENCIL:
                  fmt = dr->visual.depth_stencil_format;
                  bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_DISPLAY_TARGET;
                  break;
               default:
                  break;
               }

               if (fmt != PIPE_FORMAT_NONE) {
                  templ.format = fmt;
                  templ.bind = bind;

                  if (dr->metal_layer != NULL && is_primary && dr->screen->resource_create_drawable) {
                     struct pipe_resource sc_templ = templ;
                     sc_templ.nr_samples = 0;
                     sc_templ.nr_storage_samples = 0;
                     dr->textures[att] = dr->screen->resource_create_drawable(
                        dr->screen, &sc_templ, &dr->info);
                     if (dr->textures[att] && (req_mask & ST_ATTACHMENT_FRONT_LEFT_MASK))
                        zink_kopper_set_front(dr->textures[att], att == ST_ATTACHMENT_FRONT_LEFT);
                  } else if (dr->metal_layer != NULL &&
                             att < ST_ATTACHMENT_DEPTH_STENCIL &&
                             dr->textures[ST_ATTACHMENT_BACK_LEFT] &&
                             dr->screen->resource_create_drawable) {
                     struct pipe_resource sc_templ = templ;
                     sc_templ.nr_samples = 0;
                     sc_templ.nr_storage_samples = 0;
                     dr->textures[att] = dr->screen->resource_create_drawable(
                        dr->screen, &sc_templ, dr->textures[ST_ATTACHMENT_BACK_LEFT]);
                     if (dr->textures[att])
                        zink_kopper_set_front(dr->textures[att], att == ST_ATTACHMENT_FRONT_LEFT);
                  }

                  if (!dr->textures[att])
                     dr->textures[att] = dr->screen->resource_create(dr->screen, &templ);
                  if (!dr->textures[att]) {
                     set_last_error("Zink failed to allocate framebuffer attachment %d (%ux%u)", att, w, h);
                     return false;
                  }
               }
            }
            if (dr->visual.samples > 1 && att != ST_ATTACHMENT_DEPTH_STENCIL &&
                dr->textures[att] && dr->textures[att]->nr_samples <= 1 &&
                !dr->msaa_textures[att]) {
               struct pipe_resource msaa_templ = templ;
               msaa_templ.format = dr->visual.color_format;
               msaa_templ.bind = PIPE_BIND_RENDER_TARGET;
               msaa_templ.nr_samples = dr->visual.samples;
               msaa_templ.nr_storage_samples = dr->visual.samples;
               dr->msaa_textures[att] = dr->screen->resource_create(dr->screen, &msaa_templ);
            }
         }
      }
   }

   for (unsigned i = 0; i < count; i++) {
      enum st_attachment_type att = statts[i];
      struct pipe_resource *ret_tex = (dr->visual.samples > 1 && dr->msaa_textures[att])
                                         ? dr->msaa_textures[att]
                                         : dr->textures[att];
      pipe_resource_reference(&out[i], ret_tex);
   }

   dr->mask |= req_mask;
   return true;
}

static void
drawable_set_metal_layer(struct nvk_zink_drawable *dr, void *metal_layer, int swap_interval)
{
   memset(&dr->info, 0, sizeof(dr->info));
   dr->metal_layer = metal_layer;
   dr->swap_interval = swap_interval >= 0 ? swap_interval : 0;
   if (metal_layer) {
      VkMetalSurfaceCreateInfoEXT *m = (VkMetalSurfaceCreateInfoEXT *)&dr->info.bos;
      m->sType = VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT;
      m->pNext = NULL;
      m->flags = 0;
      m->pLayer = (const CAMetalLayer *)metal_layer;
      dr->info.has_alpha = 1;
      dr->info.initial_swap_interval = dr->swap_interval;
      dr->info.present_opaque = false;
   }
   dr->layer_dirty = true;
   dr->swap_count = 0;
   dr->last_present_ns = 0;
   p_atomic_inc(&dr->base.stamp);
}

static struct nvk_zink_drawable *
drawable_create(struct nvk_zink_screen *screen,
                const struct st_visual *visual,
                void *metal_layer,
                uint32_t width,
                uint32_t height,
                int swap_interval)
{
   struct nvk_zink_drawable *dr = CALLOC_STRUCT(nvk_zink_drawable);
   if (!dr)
      return NULL;

   dr->visual = *visual;
   dr->zscreen_wrap = screen;
   dr->screen = screen->fscreen.screen;
   dr->new_width = width ? width : 1280u;
   dr->new_height = height ? height : 720u;
   dr->present_pace_ns = 6000000ULL;

   dr->base.visual = &dr->visual;
   dr->base.flush_front = drawable_flush_front;
   dr->base.validate = drawable_validate;
   dr->base.fscreen = &screen->fscreen;
   dr->base.ID = p_atomic_inc_return(&g_drawable_id);
   p_atomic_set(&dr->base.stamp, 1);

   dr->async_pres_queue_init = util_queue_init(&dr->async_pres_queue, "nvkpres", 8, 1, 0, NULL);

   drawable_set_metal_layer(dr, metal_layer, swap_interval);
   return dr;
}

static void
drawable_destroy(struct nvk_zink_drawable *dr)
{
   if (!dr)
      return;
   drawable_drain_direct(dr);
   if (dr->async_pres_queue_init) {
      util_queue_destroy(&dr->async_pres_queue);
      dr->async_pres_queue_init = false;
   }
   st_api_destroy_drawable(&dr->base);
   drawable_release_textures(dr);
   if (dr->direct_presenter && dr->zscreen_wrap && dr->zscreen_wrap->direct_destroy) {
      dr->zscreen_wrap->direct_destroy(dr->direct_presenter);
      dr->direct_presenter = NULL;
   }
   FREE(dr);
}

static void
screen_set_background_context(struct st_context *st,
                              struct util_queue_monitoring *queue_info)
{
   (void)st;
   (void)queue_info;
}

static bool
env_flag_enabled(const char *name, bool default_val)
{
   const char *v = getenv(name);
   if (!v || !v[0])
      return default_val;
   return strcmp(v, "0") != 0 && strcmp(v, "false") != 0 && strcmp(v, "FALSE") != 0;
}

NVK_ZINK_EXPORT nvk_zink_screen_t *
nvk_zink_screen_acquire(void)
{
   simple_mtx_lock(&g_screen_mtx);
   if (g_shared_screen) {
      g_shared_screen->refcnt++;
      simple_mtx_unlock(&g_screen_mtx);
      return g_shared_screen;
   }

   /* Default to ZINK_DESCRIPTORS=lazy on NVK: +50% faster uniform/draw updates
    * via inline push descriptors and immune to descriptor-buffer TBO edge cases.
    * overwrite=0 preserves any explicit user override (e.g. ZINK_DESCRIPTORS=db). */
   setenv("ZINK_DESCRIPTORS", "lazy", 0);

   struct nvk_zink_screen *s = CALLOC_STRUCT(nvk_zink_screen);
   if (!s) {
      simple_mtx_unlock(&g_screen_mtx);
      set_last_error("Out of memory allocating nvk_zink_screen");
      return NULL;
   }

   s->sw_winsys = null_sw_create();

   struct pipe_screen *pscreen = zink_create_screen(s->sw_winsys, NULL);
   if (!pscreen) {
      if (s->sw_winsys && s->sw_winsys->destroy)
         s->sw_winsys->destroy(s->sw_winsys);
      FREE(s);
      simple_mtx_unlock(&g_screen_mtx);
      set_last_error("zink_create_screen() failed (check NVK_ZINK_VULKAN_LIB / libnvk_nvdriver_wsi.dylib)");
      return NULL;
   }

   s->fscreen.screen = pscreen;
   s->fscreen.broken_invalidate = true;
   s->fscreen.set_background_context = screen_set_background_context;

   struct zink_screen *zs = zink_screen(pscreen);
   if (zs && zs->loader_lib && !env_flag_enabled("NVKZINK_USE_KOPPER", false)) {
      s->direct_create = (pfn_nvk_wsi_direct_create_t)
         util_dl_get_proc_address(zs->loader_lib, "nvk_wsi_direct_create");
      s->direct_destroy = (pfn_nvk_wsi_direct_destroy_t)
         util_dl_get_proc_address(zs->loader_lib, "nvk_wsi_direct_destroy");
      s->direct_drain = (pfn_nvk_wsi_direct_drain_t)
         util_dl_get_proc_address(zs->loader_lib, "nvk_wsi_direct_drain");
      s->direct_set_swap_interval = (pfn_nvk_wsi_direct_set_swap_interval_t)
         util_dl_get_proc_address(zs->loader_lib, "nvk_wsi_direct_set_swap_interval");
      s->direct_resize = (pfn_nvk_wsi_direct_resize_t)
         util_dl_get_proc_address(zs->loader_lib, "nvk_wsi_direct_resize");
      s->direct_get_pace_us = (pfn_nvk_wsi_direct_get_pace_us_t)
         util_dl_get_proc_address(zs->loader_lib, "nvk_wsi_direct_get_pace_us");
      s->direct_present = (pfn_nvk_wsi_direct_present_t)
         util_dl_get_proc_address(zs->loader_lib, "nvk_wsi_direct_present");
      s->use_direct_present = (s->direct_create && s->direct_destroy &&
                               s->direct_drain && s->direct_present);
   }

   s->refcnt = 1;
   g_shared_screen = s;
   simple_mtx_unlock(&g_screen_mtx);
   return s;
}

NVK_ZINK_EXPORT void
nvk_zink_screen_release(nvk_zink_screen_t *screen)
{
   if (!screen)
      return;
   simple_mtx_lock(&g_screen_mtx);
   if (--screen->refcnt > 0) {
      simple_mtx_unlock(&g_screen_mtx);
      return;
   }
   if (g_shared_screen == screen)
      g_shared_screen = NULL;
   simple_mtx_unlock(&g_screen_mtx);

   st_screen_destroy(&screen->fscreen);
   if (screen->fscreen.screen)
      screen->fscreen.screen->destroy(screen->fscreen.screen);
   if (screen->sw_winsys && screen->sw_winsys->destroy)
      screen->sw_winsys->destroy(screen->sw_winsys);
   FREE(screen);
}

NVK_ZINK_EXPORT nvk_zink_context_t *
nvk_zink_context_create(nvk_zink_screen_t *screen,
                        const nvk_zink_context_desc_t *desc)
{
   if (!screen) {
      screen = nvk_zink_screen_acquire();
      if (!screen)
         return NULL;
   } else {
      simple_mtx_lock(&g_screen_mtx);
      screen->refcnt++;
      simple_mtx_unlock(&g_screen_mtx);
   }

   struct nvk_zink_context *ctx = CALLOC_STRUCT(nvk_zink_context);
   if (!ctx) {
      nvk_zink_screen_release(screen);
      set_last_error("Out of memory allocating nvk_zink_context");
      return NULL;
   }
   ctx->screen = screen;

   bool core = desc ? desc->core_profile : true;
   bool dbl = desc ? desc->double_buffered : true;
   int depth_bits = desc ? desc->depth_bits : 24;
   int stencil_bits = desc ? desc->stencil_bits : 8;
   int samples = (desc && desc->samples > 1) ? desc->samples : 1;
   uint32_t w = (desc && desc->width) ? desc->width : 1280u;
   uint32_t h = (desc && desc->height) ? desc->height : 720u;
   int swap_interval = desc ? desc->swap_interval : 0;
   void *metal_layer = desc ? desc->metal_layer : NULL;

   struct st_visual vis;
   memset(&vis, 0, sizeof(vis));
   vis.color_format = PIPE_FORMAT_BGRA8888_UNORM;
   if (depth_bits > 0 || stencil_bits > 0)
      vis.depth_stencil_format = PIPE_FORMAT_Z24_UNORM_S8_UINT;
   else
      vis.depth_stencil_format = PIPE_FORMAT_NONE;
   vis.accum_format = PIPE_FORMAT_NONE;
   vis.samples = samples;
   vis.buffer_mask = ST_ATTACHMENT_FRONT_LEFT_MASK;
   if (dbl)
      vis.buffer_mask |= ST_ATTACHMENT_BACK_LEFT_MASK;
   if (vis.depth_stencil_format != PIPE_FORMAT_NONE)
      vis.buffer_mask |= ST_ATTACHMENT_DEPTH_STENCIL_MASK;

   struct st_context_attribs attribs;
   memset(&attribs, 0, sizeof(attribs));
   attribs.profile = core ? API_OPENGL_CORE : API_OPENGL_COMPAT;
   attribs.major = (desc && desc->major_version > 0) ? desc->major_version : (core ? 4 : 2);
   attribs.minor = (desc && desc->major_version > 0) ? desc->minor_version : (core ? 1 : 1);
   if (env_flag_enabled("NVKZINK_NO_ERROR", false))
      attribs.flags |= ST_CONTEXT_FLAG_NO_ERROR;
   attribs.visual = vis;
   attribs.options.force_glsl_extensions_warn = false;
   attribs.options.allow_glsl_extension_directive_midshader = true;
   attribs.options.allow_glsl_120_subset_in_110 = true;
   attribs.options.glsl_zero_init = false;

   enum st_context_error err = ST_CONTEXT_SUCCESS;
   struct st_context *share_st = (desc && desc->share) ? desc->share->st : NULL;
   ctx->st = st_api_create_context(&screen->fscreen, &attribs, &err, share_st);
   if (!ctx->st) {
      FREE(ctx);
      nvk_zink_screen_release(screen);
      set_last_error("st_api_create_context failed (err=%d core=%d)", (int)err, (int)core);
      return NULL;
   }
   ctx->st->frontend_context = ctx;
   ctx->double_buffered = dbl;
   ctx->async_swap = env_flag_enabled("NVKZINK_ASYNC_SWAP", true);
   ctx->max_inflight = 16;
   {
      const char *mi = getenv("NVKZINK_MAX_INFLIGHT");
      if (mi) {
         int v = atoi(mi);
         if (v >= 2 && v <= 32)
            ctx->max_inflight = (uint64_t)v;
      }
   }
   /* For uncapped frames (swap_interval == 0) exceeding display refresh, coalesce
    * intermediate Gallium flushes (still flushing every frame immediately when
    * running <= display Hz or when swap_interval > 0). */
   ctx->flush_batch = 8;
   {
      const char *fb = getenv("NVKZINK_FLUSH_BATCH");
      if (fb) {
         int v = atoi(fb);
         if (v >= 1 && v <= 16)
            ctx->flush_batch = (uint32_t)v;
      }
   }
   for (unsigned i = 0; i < NVK_ZINK_SWAP_FENCE_SLOTS; i++)
      util_queue_fence_init(&ctx->swap_fences[i]);

   ctx->drawable = drawable_create(screen, &vis, metal_layer, w, h, swap_interval);
   if (!ctx->drawable) {
      for (unsigned i = 0; i < NVK_ZINK_SWAP_FENCE_SLOTS; i++)
         util_queue_fence_destroy(&ctx->swap_fences[i]);
      st_destroy_context(ctx->st);
      FREE(ctx);
      nvk_zink_screen_release(screen);
      set_last_error("Failed to create Zink drawable");
      return NULL;
   }

   /* Enable Mesa glthread (matching DRI/WGL) so GL calls marshal off the app thread. */
   if (ctx->st->ctx &&
       env_flag_enabled("NVKZINK_GLTHREAD", true) &&
       env_flag_enabled("mesa_glthread", true)) {
      _mesa_glthread_init(ctx->st->ctx);
   }

   return ctx;
}

NVK_ZINK_EXPORT void
nvk_zink_context_destroy(nvk_zink_context_t *ctx)
{
   if (!ctx)
      return;
   if (ctx->st) {
      if (ctx->st->ctx)
         _mesa_glthread_finish(ctx->st->ctx);
      for (unsigned i = 0; i < NVK_ZINK_SWAP_FENCE_SLOTS; i++) {
         util_queue_fence_wait(&ctx->swap_fences[i]);
         util_queue_fence_destroy(&ctx->swap_fences[i]);
      }
      st_context_flush(ctx->st, 0, NULL, NULL, NULL);
   }
   /* Drain async present worker & direct presenter BEFORE tearing down st_context
    * or releasing the Vulkan device so background copy threads never see freed state. */
   if (ctx->drawable) {
      drawable_drain_direct(ctx->drawable);
      if (ctx->drawable->direct_presenter && ctx->screen && ctx->screen->direct_destroy) {
         ctx->screen->direct_destroy(ctx->drawable->direct_presenter);
         ctx->drawable->direct_presenter = NULL;
      }
   }
   if (ctx->st) {
      if (st_api_get_current() == ctx->st)
         st_api_make_current(NULL, NULL, NULL);
      st_destroy_context(ctx->st);
      ctx->st = NULL;
   }
   if (ctx->drawable) {
      drawable_destroy(ctx->drawable);
      ctx->drawable = NULL;
   }
   struct nvk_zink_screen *s = ctx->screen;
   FREE(ctx);
   nvk_zink_screen_release(s);
}

NVK_ZINK_EXPORT bool
nvk_zink_context_make_current(nvk_zink_context_t *ctx)
{
   struct st_context *cur = st_api_get_current();
   if (cur && cur->ctx && (!ctx || cur != ctx->st))
      _mesa_glthread_finish(cur->ctx);
   if (!ctx)
      return st_api_make_current(NULL, NULL, NULL);
   if (!ctx->st || !ctx->drawable) {
      set_last_error("Invalid nvk_zink_context");
      return false;
   }
   return st_api_make_current(ctx->st, &ctx->drawable->base, &ctx->drawable->base);
}

NVK_ZINK_EXPORT bool
nvk_zink_context_set_layer(nvk_zink_context_t *ctx,
                           void *metal_layer,
                           uint32_t width,
                           uint32_t height,
                           int swap_interval)
{
   if (!ctx || !ctx->drawable)
      return false;
   if (ctx->st && ctx->st->ctx)
      _mesa_glthread_finish(ctx->st->ctx);
   struct nvk_zink_drawable *dr = ctx->drawable;
   bool same_layer = (dr->metal_layer == metal_layer);
   if (width > 0)
      dr->new_width = width;
   if (height > 0)
      dr->new_height = height;
   if (!same_layer) {
      for (unsigned i = 0; i < NVK_ZINK_SWAP_FENCE_SLOTS; i++)
         util_queue_fence_wait(&ctx->swap_fences[i]);
      if (ctx->st) {
         st_context_invalidate_state(ctx->st, ST_INVALIDATE_FB_STATE);
         st_context_flush(ctx->st, 0, NULL, NULL, NULL);
      }
      drawable_drain_direct(dr);
      if (dr->direct_presenter && ctx->screen && ctx->screen->direct_destroy) {
         ctx->screen->direct_destroy(dr->direct_presenter);
         dr->direct_presenter = NULL;
      }
      drawable_set_metal_layer(dr, metal_layer, swap_interval);
   } else {
      nvk_zink_context_set_swap_interval(ctx, swap_interval);
      if (dr->width != dr->new_width || dr->height != dr->new_height) {
         p_atomic_inc(&dr->base.stamp);
         if (ctx->st)
            st_context_invalidate_state(ctx->st, ST_INVALIDATE_FB_STATE);
      }
   }
   return true;
}

NVK_ZINK_EXPORT bool
nvk_zink_context_resize(nvk_zink_context_t *ctx,
                        uint32_t width,
                        uint32_t height)
{
   if (!ctx || !ctx->drawable || width == 0 || height == 0)
      return false;
   struct nvk_zink_drawable *dr = ctx->drawable;
   if (dr->new_width == width && dr->new_height == height)
      return true;
   if (ctx->st && ctx->st->ctx)
      _mesa_glthread_finish(ctx->st->ctx);
   dr->new_width = width;
   dr->new_height = height;
   p_atomic_inc(&dr->base.stamp);
   if (ctx->st)
      st_context_invalidate_state(ctx->st, ST_INVALIDATE_FB_STATE);
   return true;
}

NVK_ZINK_EXPORT void
nvk_zink_context_set_swap_interval(nvk_zink_context_t *ctx, int swap_interval)
{
   if (!ctx || !ctx->drawable)
      return;
   if (swap_interval < 0)
      swap_interval = 0;
   struct nvk_zink_drawable *dr = ctx->drawable;
   if (dr->swap_interval == swap_interval)
      return;
   if (ctx->st && ctx->st->ctx)
      _mesa_glthread_finish(ctx->st->ctx);
   dr->swap_interval = swap_interval;
   dr->info.initial_swap_interval = swap_interval;
   if (dr->direct_mode && dr->direct_presenter && ctx->screen->direct_set_swap_interval) {
      ctx->screen->direct_set_swap_interval(dr->direct_presenter, swap_interval);
      return;
   }
   struct pipe_resource *ptex = dr->textures[ST_ATTACHMENT_BACK_LEFT]
                                   ? dr->textures[ST_ATTACHMENT_BACK_LEFT]
                                   : dr->textures[ST_ATTACHMENT_FRONT_LEFT];
   if (ptex && ctx->st && ctx->st->pipe && dr->metal_layer)
      zink_kopper_set_swap_interval(ctx->st->pipe, ptex, swap_interval);
}

static void
async_flush_on_owner_thread(struct nvk_zink_context *ctx)
{
   /* Pure non-blocking Gallium async flush: never stalls gl0 or gdrv0 on GPU! */
   st_context_flush(ctx->st, ST_FLUSH_END_OF_FRAME | ST_FLUSH_ASYNC,
                    NULL, NULL, NULL);
}

static inline void
pace_app_to_gpu_timeline(struct nvk_zink_context *ctx)
{
   struct zink_screen *zs = zink_screen(ctx->screen->fscreen.screen);
   if (__builtin_expect(!zs || zs->sem == VK_NULL_HANDLE || !zs->vk.GetSemaphoreCounterValue ||
       !zs->vk.WaitSemaphores, 0))
      return;
   const uint64_t sub_id = __atomic_load_n(&zs->last_submit_id, __ATOMIC_ACQUIRE);
   if (sub_id <= ctx->max_inflight)
      return;
   const uint64_t want = sub_id - ctx->max_inflight;
   if (__builtin_expect(ctx->cached_gpu_done >= want, 1))
      return;
   uint64_t done = 0;
   if (zs->vk.GetSemaphoreCounterValue(zs->dev, zs->sem, &done) == VK_SUCCESS) {
      ctx->cached_gpu_done = done;
      if (done < want) {
         VkSemaphoreWaitInfo wi;
         memset(&wi, 0, sizeof(wi));
         wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
         wi.semaphoreCount = 1;
         wi.pSemaphores = &zs->sem;
         wi.pValues = &want;
         (void)zs->vk.WaitSemaphores(zs->dev, &wi, UINT64_MAX);
         ctx->cached_gpu_done = want;
      }
   }
}

struct direct_async_pres_job {
   struct util_queue_fence qfence;
   struct nvk_zink_drawable *dr;
   struct pipe_resource *ptex;
   struct pipe_fence_handle *pfence;
   void *presenter;
   uint32_t slot;
   uint32_t width;
   uint32_t height;
};

static void
direct_async_pres_worker(void *opaque, void *gdata, int thread_index)
{
   (void)gdata;
   (void)thread_index;
   struct direct_async_pres_job *job = (struct direct_async_pres_job *)opaque;
   struct nvk_zink_drawable *dr = job->dr;
   struct nvk_zink_screen *sw = dr->zscreen_wrap;
   struct pipe_screen *ps = dr->screen;
   struct zink_screen *zs = zink_screen(ps);

   uint64_t wait_val = 0;
   if (job->pfence) {
      struct zink_tc_fence *mfence = zink_tc_fence(job->pfence);
      /* CPU-only wait until gdrv0 executes zink_flush for this exact frame */
      util_queue_fence_wait(&mfence->ready);
      if (mfence->fence)
         wait_val = __atomic_load_n(&mfence->fence->batch_id, __ATOMIC_ACQUIRE);
      if (wait_val == 0)
         wait_val = __atomic_load_n(&zs->last_submit_id, __ATOMIC_ACQUIRE);
      /* Wait until zfq0 submits wait_val to Vulkan queue (~2us, never waits on GPU) */
      if (zs->threaded_submit && wait_val > 0) {
         uint32_t spin = 0;
         while (__atomic_load_n(&zs->last_submit_id, __ATOMIC_ACQUIRE) < wait_val &&
                !zs->device_lost) {
            if (++spin < 128u)
               __builtin_ia32_pause();
            else
               sched_yield();
         }
      }
   }

   struct zink_resource *zres = zink_resource(job->ptex);
   if (zres && zres->obj && zres->obj->image != VK_NULL_HANDLE &&
       zres->layout != VK_IMAGE_LAYOUT_UNDEFINED && job->presenter) {
      sw->direct_present(job->presenter,
                         zres->obj->image,
                         zres->layout,
                         job->width, job->height,
                         zs->sem,
                         wait_val,
                         &dr->ring_busy[job->slot],
                         false);
   } else {
      __atomic_store_n(&dr->ring_busy[job->slot], 0u, __ATOMIC_RELEASE);
   }

   if (job->pfence)
      ps->fence_reference(ps, &job->pfence, NULL);
   pipe_resource_reference(&job->ptex, NULL);
   util_queue_fence_destroy(&job->qfence);
   FREE(job);
}

static void
execute_direct_present_on_owner_thread(struct nvk_zink_context *ctx, bool sync_now)
{
   struct nvk_zink_drawable *dr = ctx->drawable;
   if (!dr || dr->flushing || !dr->direct_presenter)
      return;
   uint32_t slot = dr->cur_ring;
   struct pipe_resource *ptex = dr->ring[slot];
   if (!ptex)
      return;

   dr->flushing = true;

   /* Zero-stall async 165 Hz present: NEVER drains gdrv0 or zfq0 on main/gl0! */
   if (!sync_now && dr->async_pres_queue_init) {
      /* Pick a free next ring slot first; if all 3 slots are busy copying, skip this scanout tick. */
      uint32_t next = (slot + 1u) % NVK_ZINK_DIRECT_RING_SIZE;
      if (__atomic_load_n(&dr->ring_busy[next], __ATOMIC_ACQUIRE) != 0u) {
         uint32_t alt = (slot + 2u) % NVK_ZINK_DIRECT_RING_SIZE;
         if (__atomic_load_n(&dr->ring_busy[alt], __ATOMIC_ACQUIRE) == 0u)
            next = alt;
         else {
            st_context_flush(ctx->st, ST_FLUSH_END_OF_FRAME | ST_FLUSH_ASYNC, NULL, NULL, NULL);
            dr->flushing = false;
            return;
         }
      }
      if (__atomic_load_n(&dr->ring_busy[slot], __ATOMIC_ACQUIRE) != 0u) {
         st_context_flush(ctx->st, ST_FLUSH_END_OF_FRAME | ST_FLUSH_ASYNC, NULL, NULL, NULL);
         dr->flushing = false;
         return;
      }

      if (dr->visual.samples > 1) {
         enum st_attachment_type ms_att = dr->msaa_textures[ST_ATTACHMENT_BACK_LEFT]
                                             ? ST_ATTACHMENT_BACK_LEFT
                                             : ST_ATTACHMENT_FRONT_LEFT;
         if (dr->msaa_textures[ms_att])
            drawable_resolve_msaa(ctx->st->pipe, ptex, dr->msaa_textures[ms_att]);
      }

      struct pipe_fence_handle *pfence = NULL;
      st_context_flush(ctx->st, ST_FLUSH_END_OF_FRAME | ST_FLUSH_ASYNC,
                       &pfence, NULL, NULL);

      struct direct_async_pres_job *job = CALLOC_STRUCT(direct_async_pres_job);
      if (job) {
         __atomic_store_n(&dr->ring_busy[slot], 1u, __ATOMIC_RELEASE);
         util_queue_fence_init(&job->qfence);
         job->dr = dr;
         pipe_resource_reference(&job->ptex, ptex);
         job->pfence = pfence;
         job->presenter = dr->direct_presenter;
         job->slot = slot;
         job->width = dr->width;
         job->height = dr->height;

         pipe_resource_reference(&dr->textures[ST_ATTACHMENT_FRONT_LEFT], ptex);
         pipe_resource_reference(&dr->textures[ST_ATTACHMENT_BACK_LEFT], dr->ring[next]);
         dr->cur_ring = next;
         p_atomic_inc(&dr->base.stamp);
         st_context_invalidate_state(ctx->st, ST_INVALIDATE_FB_STATE);

         util_queue_add_job(&dr->async_pres_queue, job, &job->qfence,
                            direct_async_pres_worker, NULL, 0);
      } else if (pfence) {
         dr->screen->fence_reference(dr->screen, &pfence, NULL);
      }
      dr->flushing = false;
      return;
   }

   direct_present_resource(ctx->st, dr, ptex, &dr->ring_busy[slot], sync_now);

   uint32_t next = (slot + 1u) % NVK_ZINK_DIRECT_RING_SIZE;
   if (__atomic_load_n(&dr->ring_busy[next], __ATOMIC_ACQUIRE) != 0u) {
      uint32_t alt = (slot + 2u) % NVK_ZINK_DIRECT_RING_SIZE;
      if (__atomic_load_n(&dr->ring_busy[alt], __ATOMIC_ACQUIRE) == 0u)
         next = alt;
   }
   pipe_resource_reference(&dr->textures[ST_ATTACHMENT_FRONT_LEFT], ptex);
   pipe_resource_reference(&dr->textures[ST_ATTACHMENT_BACK_LEFT], dr->ring[next]);
   dr->cur_ring = next;
   p_atomic_inc(&dr->base.stamp);
   st_context_invalidate_state(ctx->st, ST_INVALIDATE_FB_STATE);
   dr->flushing = false;
}

static void
execute_kopper_swap_on_owner_thread(struct nvk_zink_context *ctx, bool on_glthread)
{
   struct nvk_zink_drawable *dr = ctx->drawable;
   if (!dr || dr->flushing)
      return;

   enum st_attachment_type att = dr->textures[ST_ATTACHMENT_BACK_LEFT]
                                    ? ST_ATTACHMENT_BACK_LEFT
                                    : ST_ATTACHMENT_FRONT_LEFT;
   struct pipe_resource *ptex = dr->textures[att];

   dr->flushing = true;
   if (ptex && dr->metal_layer) {
      struct swap_before_flush_args args;
      args.st = ctx->st;
      args.dr = dr;
      args.att = att;
      args.on_glthread = on_glthread;
      st_context_flush(ctx->st, ST_FLUSH_END_OF_FRAME | ST_FLUSH_ASYNC,
                       NULL, swap_before_flush_cb, &args);
      dr->screen->flush_frontbuffer(dr->screen, ctx->st->pipe, ptex, 0, 0, dr, 0, NULL);

      if (att == ST_ATTACHMENT_BACK_LEFT && dr->textures[ST_ATTACHMENT_FRONT_LEFT]) {
         dr->textures[ST_ATTACHMENT_BACK_LEFT] = dr->textures[ST_ATTACHMENT_FRONT_LEFT];
         dr->textures[ST_ATTACHMENT_FRONT_LEFT] = ptex;
         zink_kopper_set_front(dr->textures[ST_ATTACHMENT_BACK_LEFT], false);
         zink_kopper_set_front(ptex, true);
         if (dr->msaa_textures[ST_ATTACHMENT_FRONT_LEFT] && dr->msaa_textures[ST_ATTACHMENT_BACK_LEFT]) {
            struct pipe_resource *tmp = dr->msaa_textures[ST_ATTACHMENT_BACK_LEFT];
            dr->msaa_textures[ST_ATTACHMENT_BACK_LEFT] = dr->msaa_textures[ST_ATTACHMENT_FRONT_LEFT];
            dr->msaa_textures[ST_ATTACHMENT_FRONT_LEFT] = tmp;
         }
         p_atomic_inc(&dr->base.stamp);
         st_context_invalidate_state(ctx->st, ST_INVALIDATE_FB_STATE);
      }
   } else {
      st_context_flush(ctx->st, ST_FLUSH_END_OF_FRAME, NULL, NULL, NULL);
   }
   dr->flushing = false;
}

static void
glthread_flush_only_job(void *job, void *gdata, int thread_index)
{
   (void)gdata;
   (void)thread_index;
   async_flush_on_owner_thread((struct nvk_zink_context *)job);
}

static void
glthread_direct_present_job(void *job, void *gdata, int thread_index)
{
   (void)gdata;
   (void)thread_index;
   execute_direct_present_on_owner_thread((struct nvk_zink_context *)job, false);
}

static void
glthread_kopper_swap_job(void *job, void *gdata, int thread_index)
{
   (void)gdata;
   (void)thread_index;
   execute_kopper_swap_on_owner_thread((struct nvk_zink_context *)job, true);
}

NVK_ZINK_EXPORT bool
nvk_zink_context_swap_buffers(nvk_zink_context_t *ctx)
{
   if (!ctx || !ctx->st || !ctx->drawable) {
      set_last_error("swap_buffers called on invalid context");
      return false;
   }
   struct nvk_zink_drawable *dr = ctx->drawable;
   struct gl_context *glctx = ctx->st->ctx;

   /* Primary path: Direct zero-copy offscreen RT ring + Async CE presenter */
   if (dr->direct_mode && dr->direct_presenter && !dr->layer_dirty &&
       dr->width == dr->new_width && dr->height == dr->new_height &&
       dr->ring[0] != NULL) {
      const uint64_t now_ns = (uint64_t)os_time_get_nano();
      const bool startup = (dr->swap_count < 6ULL);
      const bool need_present = (dr->swap_interval > 0) || startup ||
                                (now_ns - dr->last_present_ns >= dr->present_pace_ns);
      const bool sync_now = (dr->swap_interval > 0) || (dr->swap_count < 4ULL);
      dr->swap_count++;

      if (!need_present) {
         /* Uncapped intermediate frame within display vblank interval:
          * 100% of GL draws still execute on RTX GPU in FIFO order.
          * Keep gl0 & gdrv0 100% unstarved; bound GPU queue depth cleanly on
          * the app thread via lock-free 64-bit timeline semaphore check! */
         pace_app_to_gpu_timeline(ctx);
         if (++ctx->frames_since_flush >= ctx->flush_batch) {
            ctx->frames_since_flush = 0;
            if (ctx->async_swap && glctx && glctx->GLThread.enabled) {
               _mesa_glthread_flush_batch(glctx);
               uint32_t slot = ctx->swap_fence_idx++ & (NVK_ZINK_SWAP_FENCE_SLOTS - 1u);
               util_queue_fence_wait(&ctx->swap_fences[slot]);
               util_queue_add_job(&glctx->GLThread.queue, ctx, &ctx->swap_fences[slot],
                                  glthread_flush_only_job, NULL, 0);
            } else {
               if (glctx)
                  _mesa_glthread_finish(glctx);
               async_flush_on_owner_thread(ctx);
            }
         }
         return true;
      }

      ctx->frames_since_flush = 0;
      dr->last_present_ns = now_ns;

      if (!sync_now && ctx->async_swap && glctx && glctx->GLThread.enabled) {
         _mesa_glthread_flush_batch(glctx);
         uint32_t slot = ctx->swap_fence_idx++ & (NVK_ZINK_SWAP_FENCE_SLOTS - 1u);
         util_queue_fence_wait(&ctx->swap_fences[slot]);
         util_queue_add_job(&glctx->GLThread.queue, ctx, &ctx->swap_fences[slot],
                            glthread_direct_present_job, NULL, 0);
         return true;
      }

      if (glctx)
         _mesa_glthread_finish(glctx);
      execute_direct_present_on_owner_thread(ctx, sync_now);
      return true;
   }

   /* Kopper fallback path (NVKZINK_USE_KOPPER=1 or first-frame layer validation) */
   if (ctx->async_swap && glctx && glctx->GLThread.enabled &&
       dr->metal_layer && dr->swap_interval == 0 && !dr->layer_dirty &&
       dr->width == dr->new_width && dr->height == dr->new_height &&
       dr->textures[ST_ATTACHMENT_BACK_LEFT] != NULL) {
      _mesa_glthread_flush_batch(glctx);
      uint32_t slot = ctx->swap_fence_idx++ & (NVK_ZINK_SWAP_FENCE_SLOTS - 1u);
      util_queue_fence_wait(&ctx->swap_fences[slot]);
      util_queue_add_job(&glctx->GLThread.queue, ctx, &ctx->swap_fences[slot],
                         glthread_kopper_swap_job, NULL, 0);
      return true;
   }

   if (glctx)
      _mesa_glthread_finish(glctx);
   if (dr->direct_mode && dr->direct_presenter)
      execute_direct_present_on_owner_thread(ctx, true);
   else
      execute_kopper_swap_on_owner_thread(ctx, false);
   return true;
}

NVK_ZINK_EXPORT void *
nvk_zink_get_proc_address(const char *func_name)
{
   if (!func_name || !func_name[0])
      return NULL;
   return (void *)_mesa_glapi_get_proc_address(func_name);
}

NVK_ZINK_EXPORT const char *
nvk_zink_last_error(void)
{
   return t_last_error;
}
