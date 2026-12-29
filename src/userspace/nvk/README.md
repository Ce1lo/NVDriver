# Native Vulkan (Mesa NVK) & Per-App OpenGL (Zink) on NVDriver

This module adds an opt-in, parallel native Vulkan (Mesa NVK) and per-app OpenGL (Mesa Zink) execution path on top of `NVRMOpen.kext` without modifying `NVRMOpenKPI`, `NVGeForce.kext`, `NVMTLDriver.bundle`, `NVVADriver.bundle`, or macOS system OpenGL.

## Architecture

```
  Vulkan app / Wine (DXVK, vkd3d-proton) / LWJGL Vulkan
      │
      ▼
  libnvk_nvdriver_wsi.dylib   (WSI bridge: VK_KHR_surface / VK_EXT_metal_surface /
      │                        VK_KHR_swapchain, zero-CPU-copy IOSurface DMA present)
      ▼
  libnvk_renderer.dylib       (Mesa NVK Vulkan 1.4 renderer)
      │
      ▼
  IOKit "NVRM" / NVRMUserClient (parallel RMAPI channel inside NVRMOpen.kext)
      │
      ▼
  GSP-RM / NVIDIA GPU VRAM    (Metal/WindowServer remain untouched on NVGeForce + NVMTLDriver)
```

For per-app OpenGL games (e.g. Minecraft, SDL2/GLFW apps):

```
  OpenGL App ──(DYLD_INSERT_LIBRARIES)──▶ libnvk_zink_interpose.dylib
      │                                        │ (CGL/NSOpenGL hooks + IOSurfaceGetSeed sync)
      │                                        ▼
      │                                   libnvk_cgl.dylib ──▶ libnvk_zink.dylib
      │                                                            │
      └──────────────────────────────────────────▶ libnvk_nvdriver_wsi.dylib ──▶ NVK ──▶ NVRM
```

## Components

| Component | Role |
|---|---|
| `NVRMOpen` (`NVRM` / `NVRMUserClient`) | Parallel IOKit RMAPI user client (`ctl=0`, `device=1`) directly over `NVRMOpen`'s OGKM RM state, with full S3 sleep/wake quiesce/resume lifecycle and `-nvnomtl` / `disable-metal` awareness. |
| `libnvk_nvdriver_wsi.mm` | Native Vulkan WSI wrapper with GPU-to-IOSurface DMA presentation (`VK_EXT_external_memory_host`), zero-overhead direct tail-call on `vkQueueSubmit`/`vkQueueSubmit2` when no swapchain is active (Zink / compute / offscreen) and on intermediate submits, zero-alloc `vkQueueSubmit2`, earliest-retiring mailbox acquire, and cached FIFO copy command buffers. |
| `libnvk_zink_interpose.mm` | Per-app opt-in OpenGL CGL/NSOpenGL interposer (dynamically loads `libnvk_cgl.dylib`, redirects `NVAccel` queries to `NVAccelerator` on NVDriver, maintains `IOSurfaceGetSeed` coherence before `[CAMetalDrawable present]`, enables safe `ZINK_DEBUG=msaaopt` by default). |
| `nvk_probe.c` | Live diagnostic probe verifying the `NVRM` service, Vulkan physical devices, VRAM heaps, and `VK_EXT_external_memory_host` IOSurface import. |
| `bin/run-*` | Relocatable per-app wrappers (`run-vulkan-nvk`, `run-opengl-zink`, `run-minecraft-nvk`). |

## Building

1. Build `NVRMOpen.kext` normally via `NVDriver.xcodeproj` (the `NVRMUserClient` sources are automatically included in `NVRMOpen`).
2. Build the userspace WSI bridge, OpenGL Zink interposer, and probe:
   ```sh
   tools/build_nvk_wsi.sh --out build/nvk --install-prefix /Library/NVDriver/nvk
   ```
3. Pair with compatible macOS Mesa NVK/Zink userspace libraries (`libnvk_renderer.dylib`, `libvulkan_nouveau.dylib`, `libnvk_zink.dylib`, `libnvk_cgl.dylib`) by placing them in the same directory or passing `--runtime-dir <dir>` to `tools/build_nvk_wsi.sh`.

## Usage & Opt-In Tuning

```sh
# Verify kernel NVRM bridge + Vulkan device + IOSurface DMA
/Library/NVDriver/nvk/bin/nvk_probe

# Run a native Vulkan app / Wine (DXVK / vkd3d-proton)
/Library/NVDriver/nvk/bin/run-vulkan-nvk <command> [args...]

# Run a Java/LWJGL Vulkan game
/Library/NVDriver/nvk/bin/run-minecraft-nvk java -jar Launcher.jar

# Run an OpenGL game on Mesa Zink -> NVK (per-app only; system OpenGL untouched)
/Library/NVDriver/nvk/bin/run-opengl-zink <command> [args...]
```

Optional environment variables (explicit user settings always override defaults):

- `ZINK_DEBUG=msaaopt`: enabled by default for Zink MSAA/resolve performance.
- `ZINK_DESCRIPTORS=db`: opt-in descriptor-buffer mode (`+35–60%` FPS on draw-heavy OpenGL scenes). **Note:** kept off by default because `GL_TEXTURE_BUFFER` (`samplerBuffer`/`isamplerBuffer`, e.g. vanilla Minecraft 1.21.6+ clouds) can sample zeros under descriptor buffers on Mesa 26.3.1 NVK; works well with custom shaderpacks or games without TBOs.
- `NVKZINK_NO_ERROR=1`: opt-in fast path skipping `glGetError()` validation.
- `MESA_VK_ENABLE_SUBMIT_THREAD=1`: opt-in async Vulkan submit thread to smooth heavy `p99` frame-time spikes.
- `NVK_RENDERER_LIB` / `NVK_CGL_LIB`: explicit library path overrides.
