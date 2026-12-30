// SPDX-License-Identifier: MIT
// Clean macOS CGL / NSOpenGL -> libnvk_zink.dylib bridge (macOS 13+ x86_64).
// Exports: nvk_cgl_attach, nvk_cgl_resize, nvk_cgl_present, nvk_cgl_detach, nvk_cgl_last_error.
// Preserves Apple CGLContextObj->rend / priv / stak untouched and patches ONLY CGLContextObj->disp,
// routing all OpenGL calls directly into Mesa Zink + NVDriver's zero-CPU-copy CAMetalLayer WSI.

#define GL_SILENCE_DEPRECATION 1

#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <OpenGL/CGLContext.h>
#import <OpenGL/OpenGL.h>
#import <QuartzCore/CAMetalLayer.h>
#import <QuartzCore/CATransaction.h>

#include "nvk_zink_api.h"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

extern "C" {
__thread GLIContext g_nvk_cgl_tls_rend = nullptr;
void nvk_cgl_fill_gli_dispatch(GLIFunctionDispatch *disp);
void nvk_cgl_ensure_current_from_rend(GLIContext rend);
void nvk_cgl_swap_from_rend(GLIContext rend);

__attribute__((visibility("default"))) int nvk_cgl_attach(CGLContextObj ctx, uint32_t width, uint32_t height);
__attribute__((visibility("default"))) int nvk_cgl_resize(CGLContextObj ctx, uint32_t width, uint32_t height);
__attribute__((visibility("default"))) int nvk_cgl_set_view(CGLContextObj ctx, void *ns_view, uint32_t width, uint32_t height);
__attribute__((visibility("default"))) int nvk_cgl_present(CGLContextObj ctx);
__attribute__((visibility("default"))) int nvk_cgl_detach(CGLContextObj ctx);
__attribute__((visibility("default"))) void *nvk_cgl_get_proc_address(const char *func_name);
__attribute__((visibility("default"))) const char *nvk_cgl_last_error(void);
}

namespace {

static thread_local char tLastError[256] = "";

static void setLastError(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tLastError, sizeof(tLastError), fmt, ap);
    va_end(ap);
}

struct NVKCGLRecord {
    CGLContextObj cgl = nullptr;
    GLIContext origRend = nullptr;
    GLIFunctionDispatch origDisp {};
    nvk_zink_context_t *zctx = nullptr;
    __weak NSView *boundView = nil;
    CAMetalLayer *metalLayer = nil;
    uint32_t width = 0;
    uint32_t height = 0;
    int swapInterval = 0;
    uint32_t presentCount = 0;
};

static std::mutex gLock;
static std::unordered_map<CGLContextObj, NVKCGLRecord *> gByCgl;
static std::unordered_map<GLIContext, NVKCGLRecord *> gByRend;
static std::atomic<uint64_t> gGen {1};
static thread_local GLIContext tCurRend = nullptr;
static thread_local CGLContextObj tCurCgl = nullptr;
static thread_local NVKCGLRecord *tCurRec = nullptr;
static thread_local uint64_t tCurGen = 0;

static void runOnMainSync(dispatch_block_t block) {
    if ([NSThread isMainThread]) {
        block();
    } else {
        dispatch_sync(dispatch_get_main_queue(), block);
    }
}

static NSView *findViewForCgl(CGLContextObj ctx) {
    NSOpenGLContext *cur = [NSOpenGLContext currentContext];
    if (cur != nil && cur.CGLContextObj == ctx && cur.view != nil) {
        return cur.view;
    }
    return nil;
}

static id<MTLDevice> pickPreferredMetalDevice() {
    static id<MTLDevice> sDev = nil;
    static std::once_flag sOnce;
    std::call_once(sOnce, []() {
        NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
        for (id<MTLDevice> d in devs) {
            if (d.name && [d.name rangeOfString:@"NVIDIA" options:NSCaseInsensitiveSearch].location != NSNotFound) {
                sDev = d;
                return;
            }
        }
        sDev = MTLCreateSystemDefaultDevice();
    });
    return sDev;
}

static CAMetalLayer *attachMetalLayerToView(NSView *view, uint32_t w, uint32_t h, int swapInterval) {
    if (view == nil) return nil;
    __block CAMetalLayer *layer = nil;
    runOnMainSync(^{
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        view.wantsLayer = YES;
        CALayer *host = view.layer;
        if (host == nil) {
            host = [CALayer layer];
            view.layer = host;
        }
        layer = [CAMetalLayer layer];
        layer.name = @"NVKZinkPresentLayer";
        layer.device = pickPreferredMetalDevice();
        layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        layer.framebufferOnly = NO;
        layer.opaque = YES;
        layer.presentsWithTransaction = NO;
        layer.zPosition = 1000.0;
        if ([layer respondsToSelector:@selector(setDisplaySyncEnabled:)]) {
            layer.displaySyncEnabled = (swapInterval != 0);
        }
        NSRect b = view.bounds;
        CGFloat scale = (b.size.width > 1.0 && w > 0)
                            ? ((CGFloat)w / b.size.width)
                            : (view.window ? view.window.backingScaleFactor : 1.0);
        if (scale < 1.0) scale = 1.0;
        layer.contentsScale = scale;
        layer.frame = b;
        layer.drawableSize = CGSizeMake(w ? w : 1, h ? h : 1);
        layer.autoresizingMask = kCALayerWidthSizable | kCALayerHeightSizable;
        [host addSublayer:layer];
        [CATransaction commit];
    });
    return layer;
}

static void updateMetalLayerSize(NVKCGLRecord *rec, uint32_t w, uint32_t h) {
    if (!rec || rec->metalLayer == nil || w == 0 || h == 0) return;
    CAMetalLayer *layer = rec->metalLayer;
    NSView *view = rec->boundView;
    runOnMainSync(^{
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        if (view != nil) {
            view.wantsLayer = YES;
            CALayer *host = view.layer;
            if (host == nil) {
                host = [CALayer layer];
                view.layer = host;
            }
            if (layer.superlayer != host) {
                [layer removeFromSuperlayer];
                [host addSublayer:layer];
            }
            NSRect b = view.bounds;
            layer.frame = b;
            CGFloat scale = (b.size.width > 1.0)
                                ? ((CGFloat)w / b.size.width)
                                : (view.window ? view.window.backingScaleFactor : 1.0);
            if (scale < 1.0) scale = 1.0;
            layer.contentsScale = scale;
            layer.zPosition = 1000.0;
        }
        layer.drawableSize = CGSizeMake(w, h);
        [CATransaction commit];
    });
}

static void demoteLegacyCglSurface(CGLContextObj ctx) {
    /* Demote Apple's unused legacy CGL surface below the window so SDL3/GLFW
     * -[NSOpenGLContext update] can never occlude NVKZinkPresentLayer with a black surface. */
    GLint orderBelow = -1;
    GLint transparent = 0;
    CGLSetParameter(ctx, kCGLCPSurfaceOrder, &orderBelow);
    CGLSetParameter(ctx, kCGLCPSurfaceOpacity, &transparent);
}

static void syncRecordView(NVKCGLRecord *rec, CGLContextObj ctx, NSView *view, uint32_t w, uint32_t h) {
    if (!rec || !ctx) return;
    if (w == 0) w = rec->width ? rec->width : 1280u;
    if (h == 0) h = rec->height ? rec->height : 720u;

    NSView *oldView = rec->boundView;
    if (view == nil) {
        if (oldView != nil || rec->metalLayer != nil) {
            CAMetalLayer *oldLayer = rec->metalLayer;
            rec->boundView = nil;
            rec->metalLayer = nil;
            nvk_zink_context_set_layer(rec->zctx, nullptr, w, h, rec->swapInterval);
            if (oldLayer != nil) {
                runOnMainSync(^{ [oldLayer removeFromSuperlayer]; });
            }
        }
        return;
    }

    if (oldView != view || rec->metalLayer == nil) {
        CAMetalLayer *oldLayer = rec->metalLayer;
        CAMetalLayer *newLayer = attachMetalLayerToView(view, w, h, rec->swapInterval);
        rec->boundView = view;
        rec->metalLayer = newLayer;
        rec->width = w;
        rec->height = h;
        /* Drain and replace the presenter BEFORE detaching oldLayer from oldView. */
        nvk_zink_context_set_layer(rec->zctx, (__bridge void *)newLayer, w, h, rec->swapInterval);
        if (oldLayer != nil) {
            runOnMainSync(^{ [oldLayer removeFromSuperlayer]; });
        }
    } else {
        updateMetalLayerSize(rec, w, h);
        if (w != rec->width || h != rec->height) {
            nvk_zink_context_resize(rec->zctx, w, h);
            rec->width = w;
            rec->height = h;
        }
    }
    demoteLegacyCglSurface(ctx);
}

static void queryPixelFormatAttribs(CGLContextObj ctx, nvk_zink_context_desc_t *desc) {
    desc->core_profile = true;
    desc->major_version = 4;
    desc->minor_version = 1;
    desc->color_bits = 24;
    desc->alpha_bits = 8;
    desc->depth_bits = 24;
    desc->stencil_bits = 8;
    desc->samples = 1;
    desc->double_buffered = true;

    CGLPixelFormatObj pf = CGLGetPixelFormat(ctx);
    if (pf != nullptr) {
        GLint val = 0;
        if (CGLDescribePixelFormat(pf, 0, kCGLPFAOpenGLProfile, &val) == kCGLNoError) {
            if (val == kCGLOGLPVersion_Legacy) {
                desc->core_profile = false;
                desc->major_version = 2;
                desc->minor_version = 1;
            } else if (val == kCGLOGLPVersion_3_2_Core) {
                desc->core_profile = true;
                desc->major_version = 3;
                desc->minor_version = 2;
            } else {
                desc->core_profile = true;
                desc->major_version = 4;
                desc->minor_version = 1;
            }
        }
        if (CGLDescribePixelFormat(pf, 0, kCGLPFADepthSize, &val) == kCGLNoError)
            desc->depth_bits = val;
        if (CGLDescribePixelFormat(pf, 0, kCGLPFAStencilSize, &val) == kCGLNoError)
            desc->stencil_bits = val;
        if (CGLDescribePixelFormat(pf, 0, kCGLPFADoubleBuffer, &val) == kCGLNoError)
            desc->double_buffered = (val != 0);
        if (CGLDescribePixelFormat(pf, 0, kCGLPFASamples, &val) == kCGLNoError && val > 1)
            desc->samples = val;
    }

    GLint swapInt = 0;
    if (CGLGetParameter(ctx, kCGLCPSwapInterval, &swapInt) == kCGLNoError) {
        desc->swap_interval = swapInt > 0 ? swapInt : 0;
    }
}

static NVKCGLRecord *lookupByRendFast(GLIContext rend) {
    if (!rend) return nullptr;
    uint64_t gen = gGen.load(std::memory_order_acquire);
    if (tCurRend == rend && tCurGen == gen) {
        return tCurRec;
    }
    std::lock_guard<std::mutex> lk(gLock);
    auto it = gByRend.find(rend);
    if (it == gByRend.end()) return nullptr;
    tCurRend = rend;
    tCurCgl = it->second->cgl;
    tCurRec = it->second;
    tCurGen = gen;
    return it->second;
}

static inline NVKCGLRecord *lookupByCglFast(CGLContextObj ctx) {
    uint64_t gen = gGen.load(std::memory_order_relaxed);
    if (__builtin_expect(tCurCgl == ctx && tCurGen == gen && tCurRec != nullptr, 1)) {
        return tCurRec;
    }
    std::lock_guard<std::mutex> lk(gLock);
    auto it = gByCgl.find(ctx);
    if (it == gByCgl.end()) return nullptr;
    gen = gGen.load(std::memory_order_acquire);
    tCurCgl = ctx;
    tCurRend = it->second->origRend;
    tCurRec = it->second;
    tCurGen = gen;
    return it->second;
}

} // namespace

extern "C" void nvk_cgl_ensure_current_from_rend(GLIContext rend) {
    if (!rend) return;
    uint64_t gen = gGen.load(std::memory_order_acquire);
    if (tCurRend == rend && tCurGen == gen) {
        g_nvk_cgl_tls_rend = rend;
        return;
    }
    NVKCGLRecord *rec = lookupByRendFast(rend);
    if (rec && rec->zctx) {
        nvk_zink_context_make_current(rec->zctx);
        g_nvk_cgl_tls_rend = rend;
    }
}

extern "C" void nvk_cgl_swap_from_rend(GLIContext rend) {
    NVKCGLRecord *rec = lookupByRendFast(rend);
    if (rec && rec->cgl) {
        nvk_cgl_present(rec->cgl);
    }
}

extern "C" int nvk_cgl_attach(CGLContextObj ctx, uint32_t width, uint32_t height) {
    if (!ctx) {
        setLastError("null CGLContextObj");
        return 0;
    }
    {
        NVKCGLRecord *existing = nullptr;
        {
            std::lock_guard<std::mutex> lk(gLock);
            auto it = gByCgl.find(ctx);
            if (it != gByCgl.end()) {
                existing = it->second;
                tCurRend = existing->origRend;
                tCurCgl = ctx;
                tCurRec = existing;
                tCurGen = gGen.load(std::memory_order_acquire);
                g_nvk_cgl_tls_rend = existing->origRend;
            }
        }
        if (existing != nullptr) {
            nvk_zink_context_make_current(existing->zctx);
            @autoreleasepool {
                NSView *view = findViewForCgl(ctx);
                if (view != nil && (view != existing->boundView || existing->metalLayer == nil)) {
                    syncRecordView(existing, ctx, view, width, height);
                }
            }
            return 1;
        }
    }

    @autoreleasepool {
        nvk_zink_context_desc_t desc {};
        queryPixelFormatAttribs(ctx, &desc);
        desc.width = width ? width : 1280u;
        desc.height = height ? height : 720u;

        NSView *view = findViewForCgl(ctx);
        CAMetalLayer *layer = attachMetalLayerToView(view, desc.width, desc.height, desc.swap_interval);
        desc.metal_layer = (__bridge void *)layer;
        demoteLegacyCglSurface(ctx);

        nvk_zink_context_t *zctx = nvk_zink_context_create(nullptr, &desc);
        if (!zctx) {
            if (layer != nil) {
                runOnMainSync(^{ [layer removeFromSuperlayer]; });
            }
            const char *zerr = nvk_zink_last_error();
            setLastError("nvk_zink_context_create failed: %s", (zerr && zerr[0]) ? zerr : "unknown");
            return 0;
        }

        auto *rec = new NVKCGLRecord();
        rec->cgl = ctx;
        rec->origRend = ctx->rend;
        rec->origDisp = ctx->disp;
        rec->zctx = zctx;
        rec->boundView = view;
        rec->metalLayer = layer;
        rec->width = desc.width;
        rec->height = desc.height;
        rec->swapInterval = desc.swap_interval;

        // Patch ONLY ctx->disp (leaving ctx->rend, ctx->priv, ctx->stak 100% Apple-native)
        nvk_cgl_fill_gli_dispatch(&ctx->disp);

        {
            std::lock_guard<std::mutex> lk(gLock);
            gByCgl[ctx] = rec;
            if (rec->origRend) gByRend[rec->origRend] = rec;
            uint64_t gen = gGen.fetch_add(1, std::memory_order_acq_rel) + 1;
            tCurRend = rec->origRend;
            tCurCgl = ctx;
            tCurRec = rec;
            tCurGen = gen;
            g_nvk_cgl_tls_rend = rec->origRend;
        }

        if (!nvk_zink_context_make_current(zctx)) {
            setLastError("nvk_zink_context_make_current failed: %s", nvk_zink_last_error());
            nvk_cgl_detach(ctx);
            return 0;
        }
        return 1;
    }
}

extern "C" int nvk_cgl_resize(CGLContextObj ctx, uint32_t width, uint32_t height) {
    if (!ctx || width == 0 || height == 0) return 0;
    NVKCGLRecord *rec = nullptr;
    {
        std::lock_guard<std::mutex> lk(gLock);
        auto it = gByCgl.find(ctx);
        if (it == gByCgl.end()) return 0;
        rec = it->second;
    }

    @autoreleasepool {
        NSView *view = findViewForCgl(ctx);
        if (view != nil && (view != rec->boundView || rec->metalLayer == nil)) {
            syncRecordView(rec, ctx, view, width, height);
        } else if (rec->metalLayer != nil) {
            updateMetalLayerSize(rec, width, height);
            nvk_zink_context_resize(rec->zctx, width, height);
            rec->width = width;
            rec->height = height;
            demoteLegacyCglSurface(ctx);
        }
        return 1;
    }
}

extern "C" int nvk_cgl_set_view(CGLContextObj ctx, void *ns_view, uint32_t width, uint32_t height) {
    if (!ctx) return 0;
    NVKCGLRecord *rec = nullptr;
    {
        std::lock_guard<std::mutex> lk(gLock);
        auto it = gByCgl.find(ctx);
        if (it == gByCgl.end()) return 0;
        rec = it->second;
    }

    @autoreleasepool {
        NSView *view = ns_view ? (__bridge NSView *)ns_view : nil;
        syncRecordView(rec, ctx, view, width, height);
        return 1;
    }
}

extern "C" void *nvk_cgl_get_proc_address(const char *func_name) {
    return nvk_zink_get_proc_address(func_name);
}

extern "C" int nvk_cgl_present(CGLContextObj ctx) {
    if (__builtin_expect(!ctx, 0)) return 0;
    NVKCGLRecord *rec = lookupByCglFast(ctx);
    if (__builtin_expect(!rec, 0)) return 0;

    // Cold path: late-bind or reparent if setView: moved this context to a new NSView
    if (__builtin_expect(rec->metalLayer == nil || rec->boundView == nil, 0)) {
        @autoreleasepool {
            NSView *view = findViewForCgl(ctx);
            if (view != nil) {
                NSRect pb = [view convertRectToBacking:view.bounds];
                uint32_t w = pb.size.width > 1.0 ? (uint32_t)(pb.size.width + 0.5) : rec->width;
                uint32_t h = pb.size.height > 1.0 ? (uint32_t)(pb.size.height + 0.5) : rec->height;
                syncRecordView(rec, ctx, view, w, h);
            }
        }
    }

    // Periodically sync dynamic swap interval and verify layer attachment without per-frame overhead
    if (__builtin_expect((rec->presentCount++ & 63u) == 0u, 0)) {
        NSView *bv = rec->boundView;
        if (bv != nil && rec->metalLayer != nil && rec->metalLayer.superlayer != bv.layer) {
            @autoreleasepool {
                updateMetalLayerSize(rec, rec->width, rec->height);
                demoteLegacyCglSurface(ctx);
            }
        }
        GLint swapInt = rec->swapInterval;
        if (CGLGetParameter(ctx, kCGLCPSwapInterval, &swapInt) == kCGLNoError) {
            int norm = swapInt > 0 ? swapInt : 0;
            if (norm != rec->swapInterval) {
                rec->swapInterval = norm;
                if (rec->metalLayer != nil) {
                    @autoreleasepool {
                        if ([rec->metalLayer respondsToSelector:@selector(setDisplaySyncEnabled:)]) {
                            CAMetalLayer *layer = rec->metalLayer;
                            runOnMainSync(^{ layer.displaySyncEnabled = (norm != 0); });
                        }
                    }
                }
                nvk_zink_context_set_swap_interval(rec->zctx, norm);
            }
        }
    }

    if (__builtin_expect(!nvk_zink_context_swap_buffers(rec->zctx), 0)) {
        const char *zerr = nvk_zink_last_error();
        setLastError("swap_buffers failed: %s", (zerr && zerr[0]) ? zerr : "unknown");
        return 0;
    }
    return 1;
}

extern "C" int nvk_cgl_detach(CGLContextObj ctx) {
    if (!ctx) return 0;
    NVKCGLRecord *rec = nullptr;
    {
        std::lock_guard<std::mutex> lk(gLock);
        auto it = gByCgl.find(ctx);
        if (it == gByCgl.end()) return 0;
        rec = it->second;
        gByCgl.erase(it);
        if (rec->origRend) gByRend.erase(rec->origRend);
        gGen.fetch_add(1, std::memory_order_acq_rel);
        if (tCurRec == rec) {
            tCurRend = nullptr;
            tCurCgl = nullptr;
            tCurRec = nullptr;
        }
        if (g_nvk_cgl_tls_rend == rec->origRend) {
            g_nvk_cgl_tls_rend = nullptr;
        }
    }

    // Restore original Apple CGL dispatch table before Apple tears down the context
    ctx->disp = rec->origDisp;
    ctx->rend = rec->origRend;

    if (rec->zctx) {
        nvk_zink_context_destroy(rec->zctx);
        rec->zctx = nullptr;
    }
    if (rec->metalLayer != nil) {
        CAMetalLayer *layer = rec->metalLayer;
        rec->metalLayer = nil;
        runOnMainSync(^{ [layer removeFromSuperlayer]; });
    }
    delete rec;
    return 1;
}

extern "C" const char *nvk_cgl_last_error(void) {
    return tLastError;
}
