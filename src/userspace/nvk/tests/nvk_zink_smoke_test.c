/* SPDX-License-Identifier: MIT
 * End-to-end OpenGL 4.6 (Mesa Zink -> Mesa NVK -> nvkmd_darwin -> IOAccelerator -> NVGeForce)
 * offscreen GPU clear + readback verification test.
 */
#include "zink/nvk_zink_api.h"

#include <stdio.h>

typedef const unsigned char *(*pfn_get_string)(unsigned int);
typedef void (*pfn_clear_color)(float, float, float, float);
typedef void (*pfn_clear)(unsigned int);
typedef void (*pfn_read_pixels)(int, int, int, int, unsigned int, unsigned int, void *);

int
main(void)
{
   nvk_zink_screen_t *scr = nvk_zink_screen_acquire();
   if (!scr) {
      fprintf(stderr, "FAIL: nvk_zink_screen_acquire: %s\n", nvk_zink_last_error());
      return 1;
   }

   nvk_zink_context_desc_t desc = {
      .core_profile = true,
      .major_version = 4,
      .minor_version = 1,
      .color_bits = 24,
      .alpha_bits = 8,
      .depth_bits = 24,
      .stencil_bits = 8,
      .samples = 1,
      .double_buffered = true,
      .width = 128,
      .height = 128,
   };
   nvk_zink_context_t *ctx = nvk_zink_context_create(scr, &desc);
   if (!ctx) {
      fprintf(stderr, "FAIL: nvk_zink_context_create: %s\n", nvk_zink_last_error());
      nvk_zink_screen_release(scr);
      return 2;
   }

   if (!nvk_zink_context_make_current(ctx)) {
      fprintf(stderr, "FAIL: nvk_zink_context_make_current\n");
      nvk_zink_context_destroy(ctx);
      nvk_zink_screen_release(scr);
      return 3;
   }

   pfn_get_string glGetString = (pfn_get_string)nvk_zink_get_proc_address("glGetString");
   pfn_clear_color glClearColor = (pfn_clear_color)nvk_zink_get_proc_address("glClearColor");
   pfn_clear glClear = (pfn_clear)nvk_zink_get_proc_address("glClear");
   pfn_read_pixels glReadPixels = (pfn_read_pixels)nvk_zink_get_proc_address("glReadPixels");

   printf("GL_VENDOR   = %s\n", (const char *)glGetString(0x1F00U));
   printf("GL_RENDERER = %s\n", (const char *)glGetString(0x1F01U));
   printf("GL_VERSION  = %s\n", (const char *)glGetString(0x1F02U));
   printf("GLSL        = %s\n", (const char *)glGetString(0x8B8CU));

   glClearColor(0.2f, 0.6f, 0.8f, 1.0f);
   glClear(0x00004000U);
   unsigned char px[4] = { 0 };
   glReadPixels(64, 64, 1, 1, 0x1908U /* GL_RGBA */, 0x1401U /* GL_UNSIGNED_BYTE */, px);
   printf("ZINK_GPU_READBACK RGBA=(%u,%u,%u,%u) [expect ~51,153,204,255]\n",
          px[0], px[1], px[2], px[3]);

   nvk_zink_context_destroy(ctx);
   nvk_zink_screen_release(scr);

   if (px[0] >= 48 && px[0] <= 55 && px[1] >= 150 && px[1] <= 156 &&
       px[2] >= 200 && px[2] <= 208 && px[3] == 255) {
      printf("PASS: Zink OpenGL 4.6 GPU clear + readback verified!\n");
      return 0;
   }
   return 4;
}
