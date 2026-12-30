// SPDX-License-Identifier: MIT
// Clean per-app opt-in OpenGL -> Mesa Zink -> Mesa NVK interposer for NVDriver (macOS 13+ x86_64).
// Loaded ONLY via DYLD_INSERT_LIBRARIES; never modifies global system OpenGL.

#define GL_SILENCE_DEPRECATION 1

#import <Cocoa/Cocoa.h>
#import <OpenGL/OpenGL.h>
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

using PfnCglAttach = int (*)(CGLContextObj, uint32_t, uint32_t);
using PfnCglResize = int (*)(CGLContextObj, uint32_t, uint32_t);
using PfnCglSetView = int (*)(CGLContextObj, void *, uint32_t, uint32_t);
using PfnCglPresent = int (*)(CGLContextObj);
using PfnCglDetach = int (*)(CGLContextObj);
using PfnCglGetProcAddr = void *(*)(const char *);
using PfnCglLastError = const char *(*)(void);

struct CglBridgeApi {
    void *handle = nullptr;
    PfnCglAttach attach = nullptr;
    PfnCglResize resize = nullptr;
    PfnCglSetView setView = nullptr;
    PfnCglPresent present = nullptr;
    PfnCglDetach detach = nullptr;
    PfnCglGetProcAddr getProcAddr = nullptr;
    PfnCglLastError lastError = nullptr;
    bool attempted = false;
};

static std::mutex gApiLock;
static CglBridgeApi gApi;

static std::mutex gCtxLock;
static std::unordered_set<CGLContextObj> gAttached;
static std::unordered_set<CGLContextObj> gFailed;
static std::unordered_map<CGLContextObj, std::pair<uint32_t, uint32_t>> gPendingSize;
static thread_local bool gInHook = false;
static thread_local CGLContextObj tLastAttachedCtx = nullptr;
static thread_local uint64_t tLastAttachedGen = 0;
static thread_local void *tLastBoundView = nullptr;
static std::atomic<uint64_t> gAttachGen {1};

static bool zinkDisabled() {
    const char *v = getenv("NVKZINK_DISABLE");
    return (v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0);
}

static void initSafeEnvDefaults() {
    setenv("ZINK_DEBUG", "msaaopt", 0);
    if (getenv("MESA_SHADER_CACHE_DIR") == nullptr && getenv("MESA_GLSL_CACHE_DIR") == nullptr) {
        if (const char *home = getenv("HOME")) {
            if (home[0] != '\0') {
                std::string cacheBase = std::string(home) + "/Library/Caches";
                mkdir(cacheBase.c_str(), 0755);
                std::string cacheDir = cacheBase + "/NVDriver-MesaShaderCache";
                mkdir(cacheDir.c_str(), 0755);
                setenv("MESA_SHADER_CACHE_DIR", cacheDir.c_str(), 0);
                setenv("MESA_SHADER_CACHE_MAX_SIZE", "2G", 0);
            }
        }
    }
}

static bool ensureCglBridgeLoaded() {
    std::lock_guard<std::mutex> lk(gApiLock);
    if (gApi.attach != nullptr) {
        return true;
    }
    if (gApi.attempted) {
        return false;
    }
    gApi.attempted = true;

    std::vector<std::string> candidates;
    if (const char *e = getenv("NVK_ZINK_CGL_LIB")) {
        if (e[0] != '\0') candidates.emplace_back(e);
    }
    if (const char *e = getenv("NVK_CGL_LIB")) {
        if (e[0] != '\0') candidates.emplace_back(e);
    }

    Dl_info dli {};
    if (dladdr(reinterpret_cast<const void *>(&ensureCglBridgeLoaded), &dli) && dli.dli_fname != nullptr) {
        std::string selfPath(dli.dli_fname);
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
        auto fnAttach = reinterpret_cast<PfnCglAttach>(dlsym(h, "nvk_cgl_attach"));
        auto fnResize = reinterpret_cast<PfnCglResize>(dlsym(h, "nvk_cgl_resize"));
        auto fnSetView = reinterpret_cast<PfnCglSetView>(dlsym(h, "nvk_cgl_set_view"));
        auto fnPresent = reinterpret_cast<PfnCglPresent>(dlsym(h, "nvk_cgl_present"));
        auto fnDetach = reinterpret_cast<PfnCglDetach>(dlsym(h, "nvk_cgl_detach"));
        auto fnGetProc = reinterpret_cast<PfnCglGetProcAddr>(dlsym(h, "nvk_cgl_get_proc_address"));
        auto fnLastErr = reinterpret_cast<PfnCglLastError>(dlsym(h, "nvk_cgl_last_error"));
        if (fnAttach && fnResize && fnPresent && fnDetach) {
            gApi.handle = h;
            gApi.attach = fnAttach;
            gApi.resize = fnResize;
            gApi.setView = fnSetView;
            gApi.present = fnPresent;
            gApi.detach = fnDetach;
            gApi.getProcAddr = fnGetProc;
            gApi.lastError = fnLastErr;
            return true;
        }
        dlclose(h);
    }

    if (getenv("NVK_ZINK_LOG") != nullptr) {
        fprintf(stderr, "NVK-Zink CGL: failed to load libnvk_cgl.dylib (%s)\n", dlerror() ?: "not found");
    }
    return false;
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

static void ensureAttached(CGLContextObj ctx, uint32_t w, uint32_t h) {
    if (ctx == nullptr || zinkDisabled() || gInHook) {
        return;
    }
    if (!ensureCglBridgeLoaded()) {
        return;
    }
    bool alreadyAttached = false;
    {
        std::lock_guard<std::mutex> lk(gCtxLock);
        if (gFailed.count(ctx)) {
            return;
        }
        alreadyAttached = (gAttached.count(ctx) != 0);
        auto it = gPendingSize.find(ctx);
        if (it != gPendingSize.end() && it->second.first > 0 && it->second.second > 0) {
            w = it->second.first;
            h = it->second.second;
        }
    }

    gInHook = true;
    const int ok = gApi.attach(ctx, w ? w : 1280U, h ? h : 720U);
    gInHook = false;

    if (alreadyAttached) {
        return;
    }

    std::lock_guard<std::mutex> lk(gCtxLock);
    if (ok) {
        gAttached.insert(ctx);
        const uint64_t gen = gAttachGen.fetch_add(1, std::memory_order_acq_rel) + 1;
        tLastAttachedCtx = ctx;
        tLastAttachedGen = gen;
    } else {
        gFailed.insert(ctx);
        const char *err = gApi.lastError ? gApi.lastError() : nullptr;
        if (err && err[0]) {
            fprintf(stderr, "NVK-Zink CGL: attach skipped (%s)\n", err);
        }
    }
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
    if (ctx != nullptr && !gInHook && isAttached(ctx) && gApi.present != nullptr) {
        gInHook = true;
        const int ok = gApi.present(ctx);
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
                    tLastBoundView = nullptr;
                }
            }
        }
        if (wasAttached && gApi.detach != nullptr) {
            CGLContextObj prev = CGLGetCurrentContext();
            gInHook = true;
            if (prev != ctx) {
                CGLSetCurrentContext(ctx);
            }
            gApi.detach(ctx);
            if (prev != ctx) {
                CGLSetCurrentContext(prev);
            }
            gInHook = false;
        }
    }
    return CGLDestroyContext(ctx);
}

static void *my_dlsym(void *handle, const char *symbol) {
    void *sym = dlsym(handle, symbol);
    if (sym != nullptr || symbol == nullptr || gInHook || zinkDisabled()) {
        return sym;
    }
    /* Expose OpenGL 4.2-4.6 & modern extension entrypoints (e.g. DSA, glBufferStorage,
     * glTexStorage2D, compute) to SDL_GL_GetProcAddress / GLFW / LWJGL when Apple's
     * OpenGL.framework 4.1 returns NULL. */
    if (symbol[0] == 'g' && symbol[1] == 'l' &&
        symbol[2] >= 'A' && symbol[2] <= 'Z' &&
        gAttachGen.load(std::memory_order_acquire) > 1 &&
        gApi.getProcAddr != nullptr) {
        gInHook = true;
        void *glSym = gApi.getProcAddr(symbol);
        gInHook = false;
        if (glSym != nullptr) {
            return glSym;
        }
    }
    return nullptr;
}

DYLD_INTERPOSE(my_CGLSetCurrentContext, CGLSetCurrentContext)
DYLD_INTERPOSE(my_CGLFlushDrawable, CGLFlushDrawable)
DYLD_INTERPOSE(my_CGLDestroyContext, CGLDestroyContext)
DYLD_INTERPOSE(my_dlsym, dlsym)

// ----------------------------------------------------------------------------
// NSOpenGLContext swizzles (GLFW / LWJGL / SDL2 / Cocoa OpenGL apps)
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
        NSView *view = nsCtx.view;
        if (isAttached(cgl) && view != nil && gApi.setView != nullptr &&
            (tLastAttachedCtx != cgl || tLastBoundView != (__bridge void *)view)) {
            gInHook = true;
            gApi.setView(cgl, (__bridge void *)view, w, h);
            gInHook = false;
            tLastBoundView = (__bridge void *)view;
        }
    }
}

static void swiz_flushBuffer(id self, SEL _cmd) {
    NSOpenGLContext *nsCtx = static_cast<NSOpenGLContext *>(self);
    CGLContextObj cgl = nsCtx.CGLContextObj;
    if (cgl != nullptr && !gInHook && isAttached(cgl) && gApi.present != nullptr) {
        NSView *view = nsCtx.view;
        if (__builtin_expect(view != nil && gApi.setView != nullptr &&
                             tLastBoundView != (__bridge void *)view, 0)) {
            uint32_t w = 1280U, h = 720U;
            queryViewPixelSize(nsCtx, &w, &h);
            gInHook = true;
            gApi.setView(cgl, (__bridge void *)view, w, h);
            gInHook = false;
            tLastBoundView = (__bridge void *)view;
        }
        gInHook = true;
        const int ok = gApi.present(cgl);
        gInHook = false;
        if (ok) return;
        static int sErrLog = 0;
        if (sErrLog++ < 5) {
            const char *err = gApi.lastError ? gApi.lastError() : nullptr;
            fprintf(stderr, "NVK-Zink CGL: flushBuffer present failed (%s)\n", (err && err[0]) ? err : "unknown");
        }
    }
    reinterpret_cast<void (*)(id, SEL)>(gOrigFlushBuffer)(self, _cmd);
}

static void handleResize(NSOpenGLContext *nsCtx, bool viewChanged) {
    if (gInHook || zinkDisabled()) return;
    CGLContextObj cgl = nsCtx.CGLContextObj;
    if (cgl == nullptr) return;
    NSView *view = nsCtx.view;
    uint32_t w = 0, h = 0;
    queryViewPixelSize(nsCtx, &w, &h);
    if (w > 0 && h > 0) {
        std::lock_guard<std::mutex> lk(gCtxLock);
        gPendingSize[cgl] = {w, h};
    }
    if (isAttached(cgl)) {
        CGLContextObj prev = CGLGetCurrentContext();
        gInHook = true;
        if (prev != cgl) CGLSetCurrentContext(cgl);
        if (gApi.setView != nullptr && (viewChanged || view != nil)) {
            gApi.setView(cgl, (__bridge void *)view, w, h);
            if (tLastAttachedCtx == cgl) {
                tLastBoundView = (__bridge void *)view;
            }
        } else if (w > 0 && h > 0 && gApi.resize != nullptr) {
            gApi.resize(cgl, w, h);
        }
        if (prev != cgl) CGLSetCurrentContext(prev);
        gInHook = false;
    }
}

static void swiz_update(id self, SEL _cmd) {
    reinterpret_cast<void (*)(id, SEL)>(gOrigUpdate)(self, _cmd);
    handleResize(static_cast<NSOpenGLContext *>(self), false);
}

static void swiz_setView(id self, SEL _cmd, NSView *view) {
    reinterpret_cast<void (*)(id, SEL, NSView *)>(gOrigSetView)(self, _cmd, view);
    handleResize(static_cast<NSOpenGLContext *>(self), true);
}

__attribute__((constructor))
static void installNsOpenGLSwizzles() {
    if (zinkDisabled()) return;
    initSafeEnvDefaults();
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
