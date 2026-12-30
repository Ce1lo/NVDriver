# NVDriver Native Vulkan (Mesa NVK) & OpenGL 4.6 (Mesa Zink + CGL) on `nvkmd_darwin`

## Architecture

```
Vulkan / DXVK / vkd3d-proton / OpenGL (Zink + CGL)
  -> Mesa NVK 1.4 + Zero-CPU-Copy Metal/IOSurface WSI
    -> nvkmd_darwin (src/userspace/nvk/nvkmd_darwin/)
      -> Apple IOAccelerator.framework
        -> NVGeForce.kext (NVSharedUserClient ABI v2, NVCommandQueue, NVTask)
          -> NVRMOpen.kext (NVRMOpenKPI v20)
            -> OGKM / GSP-RM
```

- **Zero submodule edits** (`mesa/` and `open-gpu-kernel-modules/` remain 100% clean).
- **Zero build-time rewriting** of Mesa C/H/Py driver sources.
- **Zero `NVRMUserClient` bypass**: all GPU memory, VA ranges, channels, residency, eviction, and GPU reset recovery flow through `IOAccelerator.framework` → `NVGeForce.kext` → `NVRMOpenKPI` → `OGKM/GSP`.
- **100% non-invasive** to `NVMTLDriver`, Display, Video, and WindowServer across macOS 13 (Ventura) → 14 (Sonoma) → 15 (Sequoia) → 26 (Tahoe)+.

## Kernel & Userspace Capabilities (`NVRMOpenKPI` v20 + `NVSharedUserClient` ABI v2)

- Lock-safe `NVSharedUserClient` ABI v2: O(1) hash-indexed VA table and pin-at-create (`NV_KABI_RES_FLAG_PIN_RESIDENT`) executed under `IOAcceleratorFamily2`'s `acceleratorLock` inside `NVResource::allocMemory()` / `sharedRelease()` with zero unlocked `IOAcceleratorFamily2` calls
- Independent VA space reservation & free (`NVOS32_ALLOC_FLAGS_SPARSE`, normal heap `[512 GiB, 896 GiB)` + capture/replay fixed-VA heap `[896 GiB, 1016 GiB)`)
- Offset-based binding, VA aliasing, per-mapping PTE kind override (`kindOverride`), partial unmap / hole-punch (`NVOS47_PARAMETERS::size`), 2 MiB GMMU huge pages, and hardware CBC/DCC color & depth compression (`0x08`..`0x0E`)
- Bindless / BDA residency pinning (`NV_KABI_RES_FLAG_PIN_RESIDENT` + ABI v1 `ResidencyPin`/`ResidencyUnpin`) for BOs omitted from per-segment resource lists
- `incomplete` + `no_prefetch` GPFIFO push-chain preservation across ring wrap and Blackwell extended base
- Subchannel 2 (`M2MF` `A140`/`A040`) and Subchannel 3 (`2D` `902D`) bound on `NVRM_ENGINE_GR` channels
- Isolated NVK fallback channel on hardware channel exhaustion
- 64-bit hardware GPU semaphores, wait-before-signal submission, non-deadlocking async sparse-bind worker, Dekker lockless sync wakeup, L2 cache preservation on pure VRAM/BAR1 3D submits, and `NVSharedStatusPage` GPU reset recovery (`VK_ERROR_DEVICE_LOST`)

## Build

```bash
# Requires NVMesaNAK static libs (tools/build_mesa_nak.py) and Python 3 with mako/pyyaml
tools/build_nvk_stack.sh --python /path/to/python3
```

## Verification Tests

- `src/userspace/nvk/tests/nvkmd_darwin_stage1_test.c` (full VA/sparse/alias/kind/partial-unmap/BDA/WBS/async-bind/incomplete-chain/GPU reset recovery suite)
- `src/userspace/nvk/tests/nvk_seus_stress_test.c` (8-thread concurrent VRAM/BAR1/GART allocation + GPU-verified submit stress suite)
- `src/userspace/nvk/tests/nvk_zink_smoke_test.c` (OpenGL 4.6 Zink -> NVK -> `nvkmd_darwin` offscreen GPU render + readback)
