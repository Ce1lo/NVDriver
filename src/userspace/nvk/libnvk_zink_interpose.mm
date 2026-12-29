//
// libnvk_zink_interpose.mm
// Per-app opt-in OpenGL -> Mesa Zink -> Mesa NVK interposer for NVDriver (macOS 13+).
// Loaded ONLY via DYLD_INSERT_LIBRARIES in run-opengl-zink; NEVER modifies system OpenGL.
//
// Features:
//   - Dynamically loads companion libnvk_cgl.dylib from @loader_path (or NVK_CGL_LIB /
//     /Library/NVDriver/nvk) so this library builds standalone with zero link-time prebuilts
//     and falls back cleanly to system OpenGL if the Zink runtime is not installed.
//   - Bridges libnvk_cgl's IOKit "NVAccel" query to NVDriver's "NVAccelerator" when running
//     on NVDriver, unlocking native zero-CPU-copy async CAMetalLayer mailbox presentation.
//   - Bumps IOSurfaceGetSeed (balanced IOSurfaceLock/Unlock) before [CAMetalDrawable present]
//     so NVMTLDriver / WindowServer immediately displays updated host-DMA pixels with 0 CPU copy.
//   - Thread-local fast-path context lookup (0 mutex locks per flushBuffer / CGLFlushDrawable).
//   - Safe default Mesa shader disk cache, command-pool recycling, and ZINK_DEBUG=msaaopt
//     (overwrite=0 so explicit user env vars always take precedence).
//

#define GL_SILENCE_DEPRECATION 1
#import <Cocoa/Cocoa.h>
#import <IOKit/IOKitLib.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <OpenGL/OpenGL.h>
#import <QuartzCore/CAMetalLayer.h>
#import <objc/runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define DYLD_INTERPOSE(_replacement, _replacee) \
    __attribute__((used)) static struct { const void *replacement; const void *replacee; } \
    _interpose_##_replacee __attribute__((section("__DATA,__interpose"))) = { \
        (const void *)(unsigned long)&_replacement, \
        (const void *)(unsigned long)&_replacee \
    };

namespace {

using PFN_nvk_cgl_attach = int (*)(CGLContextObj ctx, uint32_t width, uint32_t height);
using PFN_nvk_cgl_resize = int (*)(CGLContextObj ctx, uint32_t width, uint32_t height);
using PFN_nvk_cgl_present = int (*)(CGLContextObj ctx);
using PFN_nvk_cgl_detach = int (*)(CGLContextObj ctx);
using PFN_nvk_cgl_last_error = const char *(*)(void);

static std::once_flag gCglLoadOnce;
static bool gCglAvailable = false;
static PFN_nvk_cgl_attach gCglAttach = nullptr;
static PFN_nvk_cgl_resize gCglResize = nullptr;
static PFN_nvk_cgl_present gCglPresent = nullptr;
static PFN_nvk_cgl_detach gCglDetach = nullptr;
static PFN_nvk_cgl_last_error gCglLastError = nullptr;
static uintptr_t gCglImageBase = 0;
static uintptr_t gCglImageEnd = 0;

static std::mutex gCtxLock;
static std::unordered_set<CGLContextObj> gAttached;
static std::unordered_set<CGLContextObj> gFailed;
static std::unordered_map<CGLContextObj, std::pair<uint32_t, uint32_t>> gPendingSize;
static thread_local bool gInHook = false;
static thread_local CGLContextObj tLastAttachedCtx = nullptr;
static thread_local uint64_t tLastAttachedGen = 0;
static std::atomic<uint64_t> gAttachGen {1};

// Cached detection of NVDriver ("NVAccelerator") vs alternate "NVAccel" service
static std::once_flag gAccelDetectOnce;
static bool gIsNVDriver = false;

static void initSafeEnvDefaults();

static void loadCglRuntimeOnce() {
    initSafeEnvDefaults();

    std::vector<std::string> candidates;
    if (const char *envPath = getenv("NVK_CGL_LIB")) {
        if (envPath[0] != '\0') {
            candidates.emplace_back(envPath);
        }
    }

    Dl_info selfDli {};
    if (dladdr(reinterpret_cast<const void *>(&loadCglRuntimeOnce), &selfDli) && selfDli.dli_fname != nullptr) {
        std::string selfPath(selfDli.dli_fname);
        const size_t slash = selfPath.find_last_of('/');
        if (slash != std::string::npos) {
            candidates.emplace_back(selfPath.substr(0, slash) + "/libnvk_cgl.dylib");
        }
    }
    candidates.emplace_back("/Library/NVDriver/nvk/libnvk_cgl.dylib");

    for (const std::string &path : candidates) {
        void *h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (h == nullptr) {
            continue;
        }
        auto pAttach = reinterpret_cast<PFN_nvk_cgl_attach>(dlsym(h, "nvk_cgl_attach"));
        auto pResize = reinterpret_cast<PFN_nvk_cgl_resize>(dlsym(h, "nvk_cgl_resize"));
        auto pPresent = reinterpret_cast<PFN_nvk_cgl_present>(dlsym(h, "nvk_cgl_present"));
        auto pDetach = reinterpret_cast<PFN_nvk_cgl_detach>(dlsym(h, "nvk_cgl_detach"));
        auto pLastErr = reinterpret_cast<PFN_nvk_cgl_last_error>(dlsym(h, "nvk_cgl_last_error"));
        if (!pAttach || !pResize || !pPresent || !pDetach) {
            dlclose(h);
            continue;
        }
        gCglAttach = pAttach;
        gCglResize = pResize;
        gCglPresent = pPresent;
        gCglDetach = pDetach;
        gCglLastError = pLastErr;

        Dl_info cglDli {};
        if (dladdr(reinterpret_cast<const void *>(pAttach), &cglDli) && cglDli.dli_fbase != nullptr) {
            gCglImageBase = reinterpret_cast<uintptr_t>(cglDli.dli_fbase);
            gCglImageEnd = gCglImageBase + 0x200000ULL;
        }
        gCglAvailable = true;
        return;
    }
    fprintf(stderr, "NVK-Zink CGL: libnvk_cgl.dylib not found; falling back to system OpenGL\n");
}

static bool ensureCglLoaded() {
    std::call_once(gCglLoadOnce, loadCglRuntimeOnce);
    return gCglAvailable;
}

static const char *cglLastErrorString() {
    if (gCglLastError == nullptr) {
        return "unknown";
    }
    const char *err = gCglLastError();
    return (err != nullptr && err[0] != '\0') ? err : "unknown";
}

static void detectAcceleratorClass() {
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("NVAccel"));
    if (svc != IO_OBJECT_NULL) {
        IOObjectRelease(svc);
        gIsNVDriver = false;
        return;
    }
    io_service_t nvdrv = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("NVAccelerator"));
    if (nvdrv != IO_OBJECT_NULL) {
        IOObjectRelease(nvdrv);
        gIsNVDriver = true;
    }
}

static bool isCallerInLibNvkCgl(void *retAddr) {
    const uintptr_t pc = reinterpret_cast<uintptr_t>(retAddr);
    if (gCglImageBase != 0 && pc >= gCglImageBase && pc < gCglImageEnd) {
        return true;
    }
    Dl_info dli {};
    if (dladdr(retAddr, &dli) && dli.dli_fname != nullptr) {
        return strstr(dli.dli_fname, "libnvk_cgl") != nullptr;
    }
    return false;
}

static CFMutableDictionaryRef my_IOServiceMatching(const char *name) {
    if (name != nullptr && strcmp(name, "NVAccel") == 0) {
        std::call_once(gAccelDetectOnce, detectAcceleratorClass);
        if (gIsNVDriver && isCallerInLibNvkCgl(__builtin_return_address(0))) {
            return IOServiceMatching("NVAccelerator");
        }
    }
    return IOServiceMatching(name);
}

DYLD_INTERPOSE(my_IOServiceMatching, IOServiceMatching)

// ----------------------------------------------------------------------------
// CAMetalLayerDrawable present swizzle:
// libnvk_zink keeps the imported IOSurface locked across frames until frame
// release. On NVDriver (NVMTLDriver), WindowServer only re-uploads host-DMA
// IOSurface pixels when IOSurfaceGetSeed increments (which happens on
// IOSurfaceUnlock). A balanced Lock+Unlock before [drawable present] keeps
// lock counts balanced and ensures 100% coherent async presentation.
// ----------------------------------------------------------------------------
static IMP gOrigDrawablePresent = nullptr;

static void swiz_drawablePresent(id self, SEL _cmd) {
    std::call_once(gAccelDetectOnce, detectAcceleratorClass);
    if (gIsNVDriver) {
        id<CAMetalDrawable> drawable = static_cast<id<CAMetalDrawable>>(self);
        id<MTLTexture> tex = drawable.texture;
        IOSurfaceRef surf = tex ? tex.iosurface : nullptr;
        if (surf != nullptr) {
            if (IOSurfaceLock(surf, 0, nullptr) == kIOReturnSuccess) {
                IOSurfaceUnlock(surf, 0, nullptr);
            }
        }
    }
    reinterpret_cast<void (*)(id, SEL)>(gOrigDrawablePresent)(self, _cmd);
}

static void installDrawablePresentHook() {
    const char *classNames[] = {"CAMetalDrawable", "CAMetalLayerDrawable", "_CAMetalDrawable"};
    for (const char *cn : classNames) {
        Class cls = objc_lookUpClass(cn);
        if (!cls) continue;
        if (Method m = class_getInstanceMethod(cls, @selector(present))) {
            gOrigDrawablePresent = method_setImplementation(m, reinterpret_cast<IMP>(&swiz_drawablePresent));
            return;
        }
    }
}

static bool zinkDisabled() {
    const char *v = getenv("NVKZINK_DISABLE");
    return (v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0);
}

static void initSafeEnvDefaults() {
    // overwrite=0 everywhere so explicit user/launcher env vars ALWAYS take precedence.
    setenv("NVK_VRAM_SPILL", "1", 0);
    setenv("NVK_CMDMEM_RECYCLE", "32", 0);
    setenv("NVKZINK_PRESENT", "auto", 0);
    setenv("NVKZINK_ASYNC_PRESENT", "1", 0);
    setenv("NVKZINK_GLTHREAD", "1", 0);
    setenv("ZINK_DEBUG", "msaaopt", 0);

    // Ensure Mesa shader disk cache uses a valid macOS Caches directory across launches
    if (getenv("MESA_SHADER_CACHE_DIR") == nullptr && getenv("MESA_GLSL_CACHE_DIR") == nullptr) {
        if (const char *home = getenv("HOME")) {
            if (home[0] != '\0') {
                std::string cacheBase = std::string(home) + "/Library/Caches";
                mkdir(cacheBase.c_str(), 0755);
                std::string cacheDir = cacheBase + "/NVK-MesaShaderCache";
                mkdir(cacheDir.c_str(), 0755);
                setenv("MESA_SHADER_CACHE_DIR", cacheDir.c_str(), 0);
                setenv("MESA_SHADER_CACHE_MAX_SIZE", "2G", 0);
            }
        }
    }
}

static void queryViewPixelSize(NSOpenGLContext *nsCtx, uint32_t *outW, uint32_t *outH) {
    uint32_t w = 1280U, h = 720U;
    if (nsCtx != nil) {
        @autoreleasepool {
            NSView *view = nsCtx.view;
            if (view != nil) {
                NSRect b = view.bounds;
                NSRect pb = [view convertRectToBacking:b];
                if (pb.size.width > 1.0 && pb.size.height > 1.0) {
                    w = static_cast<uint32_t>(pb.size.width + 0.5);
                    h = static_cast<uint32_t>(pb.size.height + 0.5);
                } else if (b.size.width > 1.0 && b.size.height > 1.0) {
                    w = static_cast<uint32_t>(b.size.width + 0.5);
                    h = static_cast<uint32_t>(b.size.height + 0.5);
                }
            }
        }
    }
    if (outW) *outW = w;
    if (outH) *outH = h;
}

static void ensureAttached(CGLContextObj ctx, uint32_t w, uint32_t h) {
    if (ctx == nullptr || zinkDisabled() || gInHook || !ensureCglLoaded()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(gCtxLock);
        if (gAttached.count(ctx) || gFailed.count(ctx)) {
            return;
        }
        auto it = gPendingSize.find(ctx);
        if (it != gPendingSize.end() && it->second.first > 0 && it->second.second > 0) {
            w = it->second.first;
            h = it->second.second;
        }
    }
    gInHook = true;
    const int ok = gCglAttach(ctx, w ? w : 1280U, h ? h : 720U);
    gInHook = false;

    std::lock_guard<std::mutex> lk(gCtxLock);
    if (ok) {
        gAttached.insert(ctx);
        const uint64_t gen = gAttachGen.fetch_add(1, std::memory_order_acq_rel) + 1;
        tLastAttachedCtx = ctx;
        tLastAttachedGen = gen;
    } else {
        gFailed.insert(ctx);
        fprintf(stderr, "NVK-Zink CGL: attach skipped (%s)\n", cglLastErrorString());
    }
}

static inline bool isAttached(CGLContextObj ctx) {
    if (ctx == nullptr) return false;
    const uint64_t gen = gAttachGen.load(std::memory_order_acquire);
    if (tLastAttachedCtx == ctx && tLastAttachedGen == gen) {
        return true;
    }
    std::lock_guard<std::mutex> lk(gCtxLock);
    const bool found = (gAttached.count(ctx) != 0);
    if (found) {
        tLastAttachedCtx = ctx;
        tLastAttachedGen = gen;
    }
    return found;
}

// ----------------------------------------------------------------------------
// CGL interpositions
// ----------------------------------------------------------------------------
static CGLError my_CGLSetCurrentContext(CGLContextObj ctx) {
    CGLError err = CGLSetCurrentContext(ctx);
    if (err == kCGLNoError && ctx != nullptr && !gInHook) {
        ensureAttached(ctx, 1280U, 720U);
    }
    return err;
}

static CGLError my_CGLFlushDrawable(CGLContextObj ctx) {
    if (ctx != nullptr && !gInHook && isAttached(ctx) && gCglPresent != nullptr) {
        gInHook = true;
        const int ok = gCglPresent(ctx);
        gInHook = false;
        if (ok) {
            return kCGLNoError;
        }
    }
    return CGLFlushDrawable(ctx);
}

static CGLError my_CGLDestroyContext(CGLContextObj ctx) {
    if (ctx != nullptr && !gInHook) {
        bool wasAttached = false;
        {
            std::lock_guard<std::mutex> lk(gCtxLock);
            wasAttached = (gAttached.erase(ctx) != 0);
            gFailed.erase(ctx);
            gPendingSize.erase(ctx);
            if (wasAttached) {
                gAttachGen.fetch_add(1, std::memory_order_acq_rel);
                if (tLastAttachedCtx == ctx) {
                    tLastAttachedCtx = nullptr;
                }
            }
        }
        if (wasAttached && gCglDetach != nullptr) {
            CGLContextObj prev = CGLGetCurrentContext();
            gInHook = true;
            if (prev != ctx) {
                CGLSetCurrentContext(ctx);
            }
            gCglDetach(ctx);
            if (prev != ctx) {
                CGLSetCurrentContext(prev);
            }
            gInHook = false;
        }
    }
    return CGLDestroyContext(ctx);
}

DYLD_INTERPOSE(my_CGLSetCurrentContext, CGLSetCurrentContext)
DYLD_INTERPOSE(my_CGLFlushDrawable, CGLFlushDrawable)
DYLD_INTERPOSE(my_CGLDestroyContext, CGLDestroyContext)

// ----------------------------------------------------------------------------
// NSOpenGLContext swizzles (for GLFW / LWJGL / SDL2 / Cocoa OpenGL games)
// ----------------------------------------------------------------------------
static IMP gOrigMakeCurrent = nullptr;
static IMP gOrigFlushBuffer = nullptr;
static IMP gOrigUpdate = nullptr;
static IMP gOrigSetView = nullptr;

static void swiz_makeCurrentContext(id self, SEL _cmd) {
    reinterpret_cast<void (*)(id, SEL)>(gOrigMakeCurrent)(self, _cmd);
    if (gInHook || zinkDisabled()) return;
    NSOpenGLContext *nsCtx = static_cast<NSOpenGLContext *>(self);
    CGLContextObj cgl = nsCtx.CGLContextObj;
    if (cgl != nullptr) {
        uint32_t w = 1280U, h = 720U;
        queryViewPixelSize(nsCtx, &w, &h);
        ensureAttached(cgl, w, h);
    }
}

static void swiz_flushBuffer(id self, SEL _cmd) {
    NSOpenGLContext *nsCtx = static_cast<NSOpenGLContext *>(self);
    CGLContextObj cgl = nsCtx.CGLContextObj;
    if (cgl != nullptr && !gInHook && isAttached(cgl) && gCglPresent != nullptr) {
        gInHook = true;
        const int ok = gCglPresent(cgl);
        gInHook = false;
        if (ok) return;
        static int sErrLog = 0;
        if (sErrLog++ < 5) {
            fprintf(stderr, "NVK-Zink CGL: flushBuffer present failed (%s)\n", cglLastErrorString());
        }
    }
    reinterpret_cast<void (*)(id, SEL)>(gOrigFlushBuffer)(self, _cmd);
}

static void handleResize(NSOpenGLContext *nsCtx) {
    if (gInHook || zinkDisabled()) return;
    CGLContextObj cgl = nsCtx.CGLContextObj;
    if (cgl == nullptr) return;
    uint32_t w = 0, h = 0;
    queryViewPixelSize(nsCtx, &w, &h);
    if (w > 0 && h > 0) {
        std::lock_guard<std::mutex> lk(gCtxLock);
        gPendingSize[cgl] = {w, h};
    }
    if (isAttached(cgl) && w > 0 && h > 0 && gCglResize != nullptr) {
        CGLContextObj prev = CGLGetCurrentContext();
        gInHook = true;
        if (prev != cgl) CGLSetCurrentContext(cgl);
        gCglResize(cgl, w, h);
        if (prev != cgl) CGLSetCurrentContext(prev);
        gInHook = false;
    }
}

static void swiz_update(id self, SEL _cmd) {
    reinterpret_cast<void (*)(id, SEL)>(gOrigUpdate)(self, _cmd);
    handleResize(static_cast<NSOpenGLContext *>(self));
}

static void swiz_setView(id self, SEL _cmd, NSView *view) {
    reinterpret_cast<void (*)(id, SEL, NSView *)>(gOrigSetView)(self, _cmd, view);
    handleResize(static_cast<NSOpenGLContext *>(self));
}

__attribute__((constructor))
static void installNsOpenGLSwizzles() {
    if (zinkDisabled()) return;
    initSafeEnvDefaults();
    installDrawablePresentHook();
    Class cls = [NSOpenGLContext class];
    if (!cls) return;
    if (Method m = class_getInstanceMethod(cls, @selector(makeCurrentContext))) {
        gOrigMakeCurrent = method_setImplementation(m, reinterpret_cast<IMP>(&swiz_makeCurrentContext));
    }
    if (Method m = class_getInstanceMethod(cls, @selector(flushBuffer))) {
        gOrigFlushBuffer = method_setImplementation(m, reinterpret_cast<IMP>(&swiz_flushBuffer));
    }
    if (Method m = class_getInstanceMethod(cls, @selector(update))) {
        gOrigUpdate = method_setImplementation(m, reinterpret_cast<IMP>(&swiz_update));
    }
    if (Method m = class_getInstanceMethod(cls, @selector(setView:))) {
        gOrigSetView = method_setImplementation(m, reinterpret_cast<IMP>(&swiz_setView));
    }
}

} // namespace
