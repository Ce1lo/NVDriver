//
// nvk_darwin_wsi.mm
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#define VK_USE_PLATFORM_METAL_EXT 1
#define VK_USE_PLATFORM_MACOS_MVK 1
#define VK_NO_PROTOTYPES 1

#import <Cocoa/Cocoa.h>
#import <CoreFoundation/CoreFoundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include "nvk_darwin_wsi.h"
#include "util/stack_array.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

static constexpr uint32_t kMaxSwapImages = 8U;

static id<MTLDevice> findMetalDevice(uint64_t registryID) {
    for (id<MTLDevice> device in MTLCopyAllDevices()) {
        if (device.registryID == registryID)
            return device;
    }
    return nil;
}

struct SurfaceFormat {
    VkSurfaceFormatKHR vk;
    MTLPixelFormat metal;
    uint32_t bpp;
};

static constexpr SurfaceFormat kFormats[] {
    {{VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}, MTLPixelFormatBGRA8Unorm, 4},
    {{VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}, MTLPixelFormatBGRA8Unorm_sRGB, 4},
    {{VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT}, MTLPixelFormatRGBA16Float, 8},
};

struct SurfaceState {
    CAMetalLayer *layer = nil;
    bool ownsMetalLayer = false;
    const bool extended;

    explicit SurfaceState(VkInstance instance) : extended(nvk_darwin_swapchain_colorspace(instance)) {}

    bool supports(const SurfaceFormat &format) const {
        return extended || format.vk.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    }
};

struct SwapSlot {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    bool acquired = false;
};

struct SwapchainState {
    VkDevice device;
    SurfaceState *surface;
    VkExtent2D extent;
    const SurfaceFormat *format;
    std::vector<SwapSlot> slots;
    std::mutex lock;
    std::condition_variable available;
    uint32_t next = 0;
    bool retired = false;
    VkResult presentError = VK_SUCCESS;

    ~SwapchainState() {
        if (surface && surface->layer)
            nvk_wsi_drain_zink((__bridge void *)surface->layer);
        const auto *vk = nvk_darwin_dispatch(device);
        for (auto &slot : slots) {
            if (slot.image)
                vk->DestroyImage(device, slot.image, nullptr);
            if (slot.memory)
                vk->FreeMemory(device, slot.memory, nullptr);
        }
    }
};

template <typename T> static VkResult enumerate(const T *entries, uint32_t total, uint32_t *count, T *out) {
    if (!out) {
        *count = total;
        return VK_SUCCESS;
    }
    *count = std::min(*count, total);
    std::copy_n(entries, *count, out);
    return *count < total ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_CreateMetalSurfaceEXT(VkInstance instance,
                                                                   const VkMetalSurfaceCreateInfoEXT *info,
                                                                   const VkAllocationCallbacks *,
                                                                   VkSurfaceKHR *out) {
    if (!info || !out)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (![info->pLayer isKindOfClass:[CAMetalLayer class]])
        return VK_ERROR_SURFACE_LOST_KHR;
    auto *surface = new SurfaceState(instance);
    surface->layer = info->pLayer;
    *out = reinterpret_cast<VkSurfaceKHR>(surface);
    return VK_SUCCESS;
}

static void onMainThread(dispatch_block_t action) {
    if ([NSThread isMainThread])
        action();
    else
        dispatch_sync(dispatch_get_main_queue(), action);
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_CreateMacOSSurfaceMVK(VkInstance instance,
                                                                   const VkMacOSSurfaceCreateInfoMVK *info,
                                                                   const VkAllocationCallbacks *,
                                                                   VkSurfaceKHR *out) {
    if (!info || !out)
        return VK_ERROR_INITIALIZATION_FAILED;
    NSView *view = (__bridge NSView *)info->pView;
    if (![view isKindOfClass:[NSView class]])
        return VK_ERROR_SURFACE_LOST_KHR;
    auto *surface = new SurfaceState(instance);
    onMainThread(^{
        view.wantsLayer = YES;
        if ([view.layer isKindOfClass:[CAMetalLayer class]]) {
            surface->layer = static_cast<CAMetalLayer *>(view.layer);
            return;
        }
        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.frame = view.bounds;
        layer.contentsScale = view.window ? view.window.backingScaleFactor : view.layer.contentsScale;
        layer.autoresizingMask = kCALayerWidthSizable | kCALayerHeightSizable;
        [view.layer addSublayer:layer];
        surface->layer = layer;
        surface->ownsMetalLayer = true;
    });
    *out = reinterpret_cast<VkSurfaceKHR>(surface);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL darwin_DestroySurfaceKHR(VkInstance,
                                                           VkSurfaceKHR handle,
                                                           const VkAllocationCallbacks *) {
    auto *surface = reinterpret_cast<SurfaceState *>(handle);
    if (surface && surface->layer)
        nvk_wsi_drain_zink((__bridge void *)surface->layer);
    if (surface && surface->ownsMetalLayer) {
        CAMetalLayer *layer = surface->layer;
        dispatch_async(dispatch_get_main_queue(), ^{
            [layer removeFromSuperlayer];
        });
    }
    delete surface;
}

static VkExtent2D querySurfaceExtent(SurfaceState *surf) {
    VkExtent2D ext {};
    if (surf == nullptr || surf->layer == nil) {
        return ext;
    }
    @autoreleasepool {
        CAMetalLayer *layer = surf->layer;
        CGFloat scale = layer.contentsScale;
        if (scale <= 0.0) {
            scale = 1.0;
        }
        CGSize b = layer.bounds.size;
        if (b.width > 0.0 && b.height > 0.0) {
            ext.width = std::max<uint32_t>(1U, static_cast<uint32_t>(b.width * scale + 0.5));
            ext.height = std::max<uint32_t>(1U, static_cast<uint32_t>(b.height * scale + 0.5));
        } else if (layer.drawableSize.width > 0.0 && layer.drawableSize.height > 0.0) {
            ext.width = std::max<uint32_t>(1U, static_cast<uint32_t>(layer.drawableSize.width + 0.5));
            ext.height = std::max<uint32_t>(1U, static_cast<uint32_t>(layer.drawableSize.height + 0.5));
        }
    }
    return ext;
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_GetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice,
                                                                                     VkSurfaceKHR surface,
                                                                                     VkSurfaceCapabilitiesKHR *pCaps) {
    if (pCaps == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    auto *surf = reinterpret_cast<SurfaceState *>(surface);
    if (!surf || !surf->layer)
        return VK_ERROR_SURFACE_LOST_KHR;
    const VkExtent2D ext = querySurfaceExtent(surf);
    pCaps->minImageCount = 2;
    pCaps->maxImageCount = kMaxSwapImages;
    pCaps->currentExtent = ext;
    pCaps->minImageExtent = ext;
    pCaps->maxImageExtent = ext;
    pCaps->maxImageArrayLayers = 1;
    pCaps->supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    pCaps->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;

    pCaps->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR | VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR;
    pCaps->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                 VK_IMAGE_USAGE_SAMPLED_BIT |
                                 VK_IMAGE_USAGE_STORAGE_BIT;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_GetPhysicalDeviceSurfaceCapabilities2KHR(
    VkPhysicalDevice phys, const VkPhysicalDeviceSurfaceInfo2KHR *pInfo, VkSurfaceCapabilities2KHR *pCaps2) {
    if (pInfo == nullptr || pCaps2 == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return darwin_GetPhysicalDeviceSurfaceCapabilitiesKHR(phys, pInfo->surface, &pCaps2->surfaceCapabilities);
}

template <typename T> static VkResult surfaceFormats(VkSurfaceKHR handle, uint32_t *count, T *out) {
    const auto *surface = reinterpret_cast<SurfaceState *>(handle);
    if (!surface)
        return VK_ERROR_SURFACE_LOST_KHR;
    uint32_t n = 0;
    for (const auto &format : kFormats) {
        if (!surface->supports(format))
            continue;
        if (out) {
            if (n == *count)
                return VK_INCOMPLETE;
            if constexpr (std::is_same_v<T, VkSurfaceFormatKHR>)
                out[n] = format.vk;
            else
                out[n].surfaceFormat = format.vk;
        }
        ++n;
    }
    *count = n;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_GetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice,
                                                                                VkSurfaceKHR surface,
                                                                                uint32_t *count,
                                                                                VkSurfaceFormatKHR *out) {
    return surfaceFormats(surface, count, out);
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_GetPhysicalDeviceSurfaceFormats2KHR(
    VkPhysicalDevice, const VkPhysicalDeviceSurfaceInfo2KHR *info, uint32_t *count, VkSurfaceFormat2KHR *out) {
    return surfaceFormats(info->surface, count, out);
}

static const VkPresentModeKHR kSupportedPresentModes[] {
    VK_PRESENT_MODE_FIFO_KHR,
    VK_PRESENT_MODE_MAILBOX_KHR,
};

static VKAPI_ATTR VkResult VKAPI_CALL darwin_GetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice,
                                                                                     VkSurfaceKHR,
                                                                                     uint32_t *pCount,
                                                                                     VkPresentModeKHR *pModes) {
    return enumerate(kSupportedPresentModes, std::size(kSupportedPresentModes), pCount, pModes);
}

struct PresentQueue {
    VkQueue queue;
    simple_mtx_t *lock;
    const VkPresentInfoKHR *pending = nullptr;
    uint32_t family = 0;
    VkDevice device = nvk_darwin_queue_device(queue, &family);
    const vk_device_dispatch_table *vk = nvk_darwin_dispatch(device);

    VkResult submit(VkCommandBuffer cmd, VkFence fence) {
        VkSubmitInfo info {};
        info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.waitSemaphoreCount = pending ? pending->waitSemaphoreCount : 0;
        STACK_ARRAY(VkPipelineStageFlags, stages, info.waitSemaphoreCount);
        if (!stages)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        std::fill_n(stages, info.waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        info.pWaitSemaphores = pending ? pending->pWaitSemaphores : nullptr;
        info.pWaitDstStageMask = stages;
        info.commandBufferCount = cmd ? 1 : 0;
        info.pCommandBuffers = &cmd;
        if (lock)
            simple_mtx_lock(lock);
        VkResult result = vk->QueueSubmit(queue, 1, &info, fence);
        if (lock)
            simple_mtx_unlock(lock);
        STACK_ARRAY_FINISH(stages);
        if (result == VK_SUCCESS)
            pending = nullptr;
        return result;
    }
};

static constexpr uint32_t kPresentRingSlots = 2U;
static constexpr size_t kMaxCachedImports = 8U;

struct CachedSurfaceBuffer {
    IOSurfaceRef surface = nullptr;
    void *base = nullptr;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void *mapped = nullptr;
    size_t pitch = 0;
    size_t size = 0;
    uint64_t lastUse = 0;
    bool staging = false;
};

struct PresentSlot {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkBuffer stagingBuffer = VK_NULL_HANDLE;
    VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
    void *stagingMapped = nullptr;
    size_t stagingSize = 0;

    id<CAMetalDrawable> drawable = nil;
    IOSurfaceRef surface = nullptr;
    void *surfaceBase = nullptr;
    size_t pitch = 0;
    size_t rowBytes = 0;
    uint32_t height = 0;
    bool usedStaging = false;
    bool inFlight = false;
};

struct PresentRing {
    VkDevice device = VK_NULL_HANDLE;
    const vk_device_dispatch_table *vk = nullptr;
    uint32_t family = 0;
    VkExtent2D extent {};
    uint32_t bpp = 0;
    uint32_t next = 0;
    uint64_t tick = 0;
    std::array<PresentSlot, kPresentRingSlots> slots {};
    std::unordered_map<IOSurfaceID, CachedSurfaceBuffer> imports;

    void resetSlotResources(PresentSlot &slot) {
        if (!vk)
            return;
        if (slot.stagingMapped && slot.stagingMemory) {
            vk->UnmapMemory(device, slot.stagingMemory);
            slot.stagingMapped = nullptr;
        }
        if (slot.stagingBuffer) {
            vk->DestroyBuffer(device, slot.stagingBuffer, nullptr);
            slot.stagingBuffer = VK_NULL_HANDLE;
        }
        if (slot.stagingMemory) {
            vk->FreeMemory(device, slot.stagingMemory, nullptr);
            slot.stagingMemory = VK_NULL_HANDLE;
        }
        slot.stagingSize = 0;
        if (slot.fence) {
            vk->DestroyFence(device, slot.fence, nullptr);
            slot.fence = VK_NULL_HANDLE;
        }
        if (slot.pool) {
            vk->DestroyCommandPool(device, slot.pool, nullptr);
            slot.pool = VK_NULL_HANDLE;
            slot.cmd = VK_NULL_HANDLE;
        }
    }

    VkResult completeSlot(PresentSlot &slot, bool doPresent) {
        if (!slot.inFlight)
            return VK_SUCCESS;
        VkResult result = VK_SUCCESS;
        if (vk && slot.fence) {
            do {
                result = vk->WaitForFences(device, 1, &slot.fence, VK_TRUE, UINT64_MAX);
            } while (result == VK_TIMEOUT);
        }
        if (result == VK_SUCCESS && slot.usedStaging && slot.stagingMapped && slot.surfaceBase) {
            for (size_t i = 0; i < slot.height; ++i) {
                memcpy(static_cast<char *>(slot.surfaceBase) + slot.pitch * i,
                       static_cast<const char *>(slot.stagingMapped) + slot.pitch * i,
                       slot.rowBytes);
            }
        }
        IOReturn unlock = kIOReturnSuccess;
        if (slot.surface) {
            unlock = IOSurfaceUnlock(slot.surface, 0, nullptr);
            CFRelease(slot.surface);
            slot.surface = nullptr;
        }
        slot.surfaceBase = nullptr;
        id<CAMetalDrawable> drawable = slot.drawable;
        slot.drawable = nil;
        slot.usedStaging = false;
        slot.inFlight = false;
        if (drawable && doPresent && result == VK_SUCCESS && unlock == kIOReturnSuccess)
            [drawable present];
        if (result == VK_SUCCESS && unlock != kIOReturnSuccess)
            result = VK_ERROR_SURFACE_LOST_KHR;
        return result;
    }

    void releaseImport(CachedSurfaceBuffer &entry) {
        if (vk) {
            if (entry.buffer)
                vk->DestroyBuffer(device, entry.buffer, nullptr);
            if (entry.memory)
                vk->FreeMemory(device, entry.memory, nullptr);
        }
        if (entry.surface) {
            CFRelease(entry.surface);
            entry.surface = nullptr;
        }
        entry.base = nullptr;
    }

    void clearImports() {
        for (auto &kv : imports)
            releaseImport(kv.second);
        imports.clear();
    }

    void drainAll(bool doPresent) {
        for (auto &slot : slots)
            (void)completeSlot(slot, doPresent);
    }

    void destroyAll() {
        drainAll(false);
        clearImports();
        for (auto &slot : slots)
            resetSlotResources(slot);
        device = VK_NULL_HANDLE;
        vk = nullptr;
        extent = VkExtent2D {0, 0};
        bpp = 0;
        next = 0;
    }

    ~PresentRing() { destroyAll(); }

    void configure(VkDevice dev, const vk_device_dispatch_table *disp, uint32_t qfam, VkExtent2D ext, uint32_t bytesPerPx) {
        if (device != dev || family != qfam || extent.width != ext.width || extent.height != ext.height || bpp != bytesPerPx) {
            if (device != VK_NULL_HANDLE)
                destroyAll();
            device = dev;
            vk = disp;
            family = qfam;
            extent = ext;
            bpp = bytesPerPx;
        }
    }

    VkResult ensureSlot(PresentSlot &slot) {
        if (!slot.pool) {
            VkCommandPoolCreateInfo poolInfo {};
            poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            poolInfo.queueFamilyIndex = family;
            poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            VkResult r = vk->CreateCommandPool(device, &poolInfo, nullptr, &slot.pool);
            if (r != VK_SUCCESS)
                return r;
            VkCommandBufferAllocateInfo cmdInfo {};
            cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cmdInfo.commandPool = slot.pool;
            cmdInfo.commandBufferCount = 1;
            cmdInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            r = vk->AllocateCommandBuffers(device, &cmdInfo, &slot.cmd);
            if (r != VK_SUCCESS)
                return r;
        }
        if (!slot.fence) {
            VkFenceCreateInfo fenceInfo {};
            fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            VkResult r = vk->CreateFence(device, &fenceInfo, nullptr, &slot.fence);
            if (r != VK_SUCCESS)
                return r;
        }
        return VK_SUCCESS;
    }

    VkResult ensureStaging(PresentSlot &slot, size_t neededSize, VkBuffer *outBuf, void **outMapped) {
        if (slot.stagingBuffer && slot.stagingSize >= neededSize && slot.stagingMapped) {
            *outBuf = slot.stagingBuffer;
            *outMapped = slot.stagingMapped;
            return VK_SUCCESS;
        }
        if (slot.stagingMapped && slot.stagingMemory) {
            vk->UnmapMemory(device, slot.stagingMemory);
            slot.stagingMapped = nullptr;
        }
        if (slot.stagingBuffer) {
            vk->DestroyBuffer(device, slot.stagingBuffer, nullptr);
            slot.stagingBuffer = VK_NULL_HANDLE;
        }
        if (slot.stagingMemory) {
            vk->FreeMemory(device, slot.stagingMemory, nullptr);
            slot.stagingMemory = VK_NULL_HANDLE;
        }
        VkBufferCreateInfo buf {};
        buf.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buf.size = neededSize;
        buf.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkResult r = vk->CreateBuffer(device, &buf, nullptr, &slot.stagingBuffer);
        if (r != VK_SUCCESS)
            return r;
        VkMemoryRequirements req {};
        vk->GetBufferMemoryRequirements(device, slot.stagingBuffer, &req);
        VkMemoryAllocateInfo alloc {};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.memoryTypeIndex = nvk_darwin_memory_type(
            device,
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (alloc.memoryTypeIndex == UINT32_MAX)
            return VK_ERROR_FEATURE_NOT_PRESENT;
        alloc.allocationSize = req.size;
        r = vk->AllocateMemory(device, &alloc, nullptr, &slot.stagingMemory);
        if (r != VK_SUCCESS)
            return r;
        r = vk->BindBufferMemory(device, slot.stagingBuffer, slot.stagingMemory, 0);
        if (r != VK_SUCCESS)
            return r;
        r = vk->MapMemory(device, slot.stagingMemory, 0, neededSize, 0, &slot.stagingMapped);
        if (r != VK_SUCCESS)
            return r;
        slot.stagingSize = neededSize;
        *outBuf = slot.stagingBuffer;
        *outMapped = slot.stagingMapped;
        return VK_SUCCESS;
    }

    VkResult getOrImportSurface(IOSurfaceRef surface,
                                size_t pitch,
                                size_t allocSize,
                                size_t copySize,
                                PresentSlot &slot,
                                VkBuffer *outBuf,
                                bool *outStaging) {
        const IOSurfaceID sid = IOSurfaceGetID(surface);
        void *base = IOSurfaceGetBaseAddress(surface);
        auto it = imports.find(sid);
        if (it != imports.end()) {
            if (it->second.base == base && it->second.pitch == pitch && it->second.size >= copySize) {
                it->second.lastUse = ++tick;
                *outBuf = it->second.buffer;
                *outStaging = false;
                return VK_SUCCESS;
            }
            // Wait before retiring an import whose backing address or pitch changed.
            drainAll(true);
            releaseImport(it->second);
            imports.erase(it);
        }

        if (imports.size() >= kMaxCachedImports) {
            auto oldest = imports.begin();
            for (auto iter = imports.begin(); iter != imports.end(); ++iter) {
                if (iter->second.lastUse < oldest->second.lastUse)
                    oldest = iter;
            }
            // Wait for any in-flight work before retiring a cached IOSurface import.
            drainAll(true);
            releaseImport(oldest->second);
            imports.erase(oldest);
        }

        VkBufferCreateInfo buf {};
        buf.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buf.size = copySize;
        buf.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkResult r = vk->CreateBuffer(device, &buf, nullptr, &buffer);
        if (r != VK_SUCCESS)
            return r;
        VkMemoryRequirements req {};
        vk->GetBufferMemoryRequirements(device, buffer, &req);
        VkMemoryAllocateInfo alloc {};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.memoryTypeIndex = nvk_darwin_memory_type(
            device,
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (alloc.memoryTypeIndex == UINT32_MAX) {
            vk->DestroyBuffer(device, buffer, nullptr);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        alloc.allocationSize = req.size;
        r = req.size <= allocSize ? nvk_darwin_import_userptr(device, &alloc, base, &memory)
                                  : VK_ERROR_INVALID_EXTERNAL_HANDLE;
        if (r == VK_ERROR_INVALID_EXTERNAL_HANDLE) {
            vk->DestroyBuffer(device, buffer, nullptr);
            void *mapped = nullptr;
            r = ensureStaging(slot, copySize, outBuf, &mapped);
            if (r == VK_SUCCESS)
                *outStaging = true;
            return r;
        }
        if (r != VK_SUCCESS) {
            vk->DestroyBuffer(device, buffer, nullptr);
            return r;
        }
        r = vk->BindBufferMemory(device, buffer, memory, 0);
        if (r != VK_SUCCESS) {
            vk->DestroyBuffer(device, buffer, nullptr);
            vk->FreeMemory(device, memory, nullptr);
            return r;
        }
        CFRetain(surface);
        CachedSurfaceBuffer entry {};
        entry.surface = surface;
        entry.base = base;
        entry.buffer = buffer;
        entry.memory = memory;
        entry.pitch = pitch;
        entry.size = req.size;
        entry.lastUse = ++tick;
        entry.staging = false;
        imports.emplace(sid, entry);
        *outBuf = buffer;
        *outStaging = false;
        return VK_SUCCESS;
    }

    VkResult submitPresent(PresentQueue &queue,
                           CAMetalLayer *layer,
                           VkImage image,
                           VkImageLayout layout,
                           VkExtent2D ext,
                           uint32_t bytesPerPx) {
        @autoreleasepool {
            configure(queue.device, queue.vk, queue.family, ext, bytesPerPx);
            PresentSlot &slot = slots[next];
            next = (next + 1U) % kPresentRingSlots;

            // Complete and present the older frame on this slot BEFORE calling nextDrawable
            // so at most 1 un-presented drawable is ever held out of CA's pool.
            VkResult prevResult = completeSlot(slot, true);
            if (prevResult != VK_SUCCESS && prevResult != VK_ERROR_OUT_OF_DATE_KHR)
                return prevResult;

            id<CAMetalDrawable> drawable = [layer nextDrawable];
            IOSurfaceRef surface = drawable.texture.iosurface;
            if (!surface)
                return VK_ERROR_SURFACE_LOST_KHR;
            if (IOSurfaceGetWidth(surface) != ext.width || IOSurfaceGetHeight(surface) != ext.height)
                return VK_ERROR_OUT_OF_DATE_KHR;
            if (IOSurfaceLock(surface, 0, nullptr) != kIOReturnSuccess)
                return VK_ERROR_SURFACE_LOST_KHR;

            void *base = IOSurfaceGetBaseAddress(surface);
            size_t pitch = IOSurfaceGetBytesPerRow(surface);
            size_t allocSize = IOSurfaceGetAllocSize(surface);
            const size_t rowBytes = size_t(ext.width) * bytesPerPx;
            const size_t copySize = pitch * ext.height;
            if (!base ||
                !pitch ||
                pitch < rowBytes ||
                pitch % bytesPerPx ||
                pitch / bytesPerPx > UINT32_MAX ||
                ext.height > allocSize / pitch ||
                IOSurfaceGetBytesPerElement(surface) != bytesPerPx) {
                IOSurfaceUnlock(surface, 0, nullptr);
                return VK_ERROR_SURFACE_LOST_KHR;
            }

            VkResult result = ensureSlot(slot);
            VkBuffer dstBuffer = VK_NULL_HANDLE;
            bool useStaging = false;
            if (result == VK_SUCCESS)
                result = getOrImportSurface(surface, pitch, allocSize, copySize, slot, &dstBuffer, &useStaging);
            if (result == VK_SUCCESS)
                result = vk->ResetFences(device, 1, &slot.fence);
            if (result == VK_SUCCESS)
                result = vk->ResetCommandBuffer(slot.cmd, 0);
            if (result == VK_SUCCESS) {
                VkCommandBufferBeginInfo begin {};
                begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                result = vk->BeginCommandBuffer(slot.cmd, &begin);
            }
            if (result != VK_SUCCESS) {
                IOSurfaceUnlock(surface, 0, nullptr);
                return result;
            }

            VkImageMemoryBarrier barrier {};
            barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            barrier.oldLayout = layout;
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = image;
            barrier.subresourceRange = VkImageSubresourceRange {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vk->CmdPipelineBarrier(slot.cmd,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0,
                                   0,
                                   nullptr,
                                   0,
                                   nullptr,
                                   1,
                                   &barrier);
            VkBufferImageCopy region {};
            region.bufferRowLength = static_cast<uint32_t>(pitch / bytesPerPx);
            region.imageSubresource = VkImageSubresourceLayers {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = VkExtent3D {ext.width, ext.height, 1};
            vk->CmdCopyImageToBuffer(slot.cmd, image, barrier.newLayout, dstBuffer, 1, &region);
            std::swap(barrier.oldLayout, barrier.newLayout);
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            VkMemoryBarrier visible {};
            visible.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            visible.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            visible.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vk->CmdPipelineBarrier(slot.cmd,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                   0,
                                   1,
                                   &visible,
                                   0,
                                   nullptr,
                                   1,
                                   &barrier);
            result = vk->EndCommandBuffer(slot.cmd);
            if (result == VK_SUCCESS)
                result = queue.submit(slot.cmd, slot.fence);
            if (result != VK_SUCCESS) {
                IOSurfaceUnlock(surface, 0, nullptr);
                return result;
            }

            CFRetain(surface);
            slot.drawable = drawable;
            slot.surface = surface;
            slot.surfaceBase = base;
            slot.pitch = pitch;
            slot.rowBytes = rowBytes;
            slot.height = ext.height;
            slot.usedStaging = useStaging;
            slot.inFlight = true;
            return VK_SUCCESS;
        }
    }
};

static std::mutex g_zinkRingsMtx;
static std::unordered_map<void *, PresentRing *> g_zinkRings;

static PresentRing *getZinkRing(void *metalLayer) {
    std::lock_guard<std::mutex> guard(g_zinkRingsMtx);
    auto it = g_zinkRings.find(metalLayer);
    if (it != g_zinkRings.end())
        return it->second;
    auto *ring = new PresentRing();
    g_zinkRings.emplace(metalLayer, ring);
    return ring;
}

extern "C" __attribute__((visibility("default"))) void nvk_wsi_drain_zink(void *metalLayer) {
    if (!metalLayer)
        return;
    PresentRing *ring = nullptr;
    {
        std::lock_guard<std::mutex> guard(g_zinkRingsMtx);
        auto it = g_zinkRings.find(metalLayer);
        if (it == g_zinkRings.end())
            return;
        ring = it->second;
        g_zinkRings.erase(it);
    }
    delete ring;
}

extern "C" __attribute__((visibility("default"))) VkResult nvk_wsi_present_zink(VkQueue handle,
                                                                                simple_mtx_t *queueLock,
                                                                                void *metalLayer,
                                                                                VkImage image,
                                                                                VkImageLayout layout,
                                                                                uint32_t width,
                                                                                uint32_t height,
                                                                                int interval) {
    if (!handle || !queueLock || !metalLayer || !image)
        return VK_ERROR_INITIALIZATION_FAILED;
    PresentQueue queue {handle, queueLock};
    CAMetalLayer *layer = (__bridge CAMetalLayer *)metalLayer;
    if (!layer.device)
        layer.device = findMetalDevice(nvk_darwin_registry_id(queue.device));
    if (!layer.device)
        return VK_ERROR_SURFACE_LOST_KHR;
    if (layer.pixelFormat != MTLPixelFormatBGRA8Unorm)
        layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    if (layer.displaySyncEnabled != (interval > 0))
        layer.displaySyncEnabled = interval > 0;
    if (!CGSizeEqualToSize(layer.drawableSize, CGSizeMake(width, height)))
        layer.drawableSize = CGSizeMake(width, height);
    PresentRing *ring = getZinkRing(metalLayer);
    return ring->submitPresent(queue, layer, image, layout, VkExtent2D {width, height}, 4);
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_CreateSwapchainKHR(VkDevice device,
                                                                const VkSwapchainCreateInfoKHR *pCreateInfo,
                                                                const VkAllocationCallbacks *,
                                                                VkSwapchainKHR *pSwapchain) {
    if (!device || pCreateInfo == nullptr || pSwapchain == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    auto *surf = reinterpret_cast<SurfaceState *>(pCreateInfo->surface);
    if (surf == nullptr || surf->layer == nil) {
        return VK_ERROR_SURFACE_LOST_KHR;
    }

    if (auto *old = reinterpret_cast<SwapchainState *>(pCreateInfo->oldSwapchain)) {
        if (old->surface && old->surface->layer)
            nvk_wsi_drain_zink((__bridge void *)old->surface->layer);
        std::lock_guard<std::mutex> guard(old->lock);
        old->retired = true;
        old->available.notify_all();
    }
    const uint32_t imgCount = pCreateInfo->minImageCount;
    const bool validMode = pCreateInfo->presentMode == VK_PRESENT_MODE_FIFO_KHR ||
                           pCreateInfo->presentMode == VK_PRESENT_MODE_MAILBOX_KHR;
    if (!validMode ||
        imgCount < 2 ||
        imgCount > kMaxSwapImages ||
        pCreateInfo->imageArrayLayers != 1 ||
        pCreateInfo->flags ||
        !pCreateInfo->imageExtent.width ||
        !pCreateInfo->imageExtent.height)
        return VK_ERROR_INITIALIZATION_FAILED;
    const auto *format = std::find_if(std::begin(kFormats), std::end(kFormats), [&](const auto &f) {
        return surf->supports(f) &&
               f.vk.format == pCreateInfo->imageFormat &&
               f.vk.colorSpace == pCreateInfo->imageColorSpace;
    });
    if (format == std::end(kFormats))
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    CAMetalLayer *layer = surf->layer;
    if (!layer.device)
        layer.device = findMetalDevice(nvk_darwin_registry_id(device));
    if (!layer.device)
        return VK_ERROR_SURFACE_LOST_KHR;
    const auto *vk = nvk_darwin_dispatch(device);
    auto *sc = new SwapchainState();
    sc->device = device;
    sc->surface = surf;
    sc->format = format;
    sc->extent = pCreateInfo->imageExtent;
    sc->slots.resize(imgCount);

    for (uint32_t i = 0; i < imgCount; ++i) {
        VkImageCreateInfo ici {};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = format->vk.format;
        ici.extent = VkExtent3D {sc->extent.width, sc->extent.height, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = std::max<uint32_t>(1U, pCreateInfo->imageArrayLayers);
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = pCreateInfo->imageUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.sharingMode = pCreateInfo->imageSharingMode;
        ici.queueFamilyIndexCount = pCreateInfo->queueFamilyIndexCount;
        ici.pQueueFamilyIndices = pCreateInfo->pQueueFamilyIndices;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VkResult result = vk->CreateImage(device, &ici, nullptr, &sc->slots[i].image);
        if (result != VK_SUCCESS) {
            delete sc;
            return result;
        }

        VkMemoryRequirements req {};
        vk->GetImageMemoryRequirements(device, sc->slots[i].image, &req);
        uint32_t mt = nvk_darwin_memory_type(device, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        if (mt == UINT32_MAX) {
            mt = nvk_darwin_memory_type(device, req.memoryTypeBits, 0, 0);
        }
        if (mt == UINT32_MAX) {
            delete sc;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }

        VkMemoryDedicatedAllocateInfo dai {};
        dai.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        dai.image = sc->slots[i].image;

        VkMemoryAllocateInfo mai {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &dai;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mt;

        result = vk->AllocateMemory(device, &mai, nullptr, &sc->slots[i].memory);
        if (result == VK_SUCCESS)
            result = vk->BindImageMemory(device, sc->slots[i].image, sc->slots[i].memory, 0);
        if (result != VK_SUCCESS) {
            delete sc;
            return result;
        }
    }
    const bool extended = pCreateInfo->imageColorSpace == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT;
    CGColorSpaceRef colorspace =
        CGColorSpaceCreateWithName(extended ? kCGColorSpaceExtendedLinearSRGB : kCGColorSpaceSRGB);
    if (!colorspace) {
        delete sc;
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    layer.colorspace = colorspace;
    CGColorSpaceRelease(colorspace);
    layer.wantsExtendedDynamicRangeContent = extended;
    layer.pixelFormat = format->metal;
    layer.opaque = pCreateInfo->compositeAlpha == VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    layer.maximumDrawableCount = 3;
    layer.displaySyncEnabled = YES;
    layer.drawableSize = CGSizeMake(sc->extent.width, sc->extent.height);
    *pSwapchain = reinterpret_cast<VkSwapchainKHR>(sc);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL darwin_DestroySwapchainKHR(VkDevice,
                                                             VkSwapchainKHR handle,
                                                             const VkAllocationCallbacks *) {
    delete reinterpret_cast<SwapchainState *>(handle);
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_GetSwapchainImagesKHR(VkDevice,
                                                                   VkSwapchainKHR swapchain,
                                                                   uint32_t *pCount,
                                                                   VkImage *pImages) {
    auto *sc = reinterpret_cast<SwapchainState *>(swapchain);
    if (sc == nullptr || pCount == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const uint32_t total = static_cast<uint32_t>(sc->slots.size());
    if (pImages == nullptr) {
        *pCount = total;
        return VK_SUCCESS;
    }
    const uint32_t copyN = std::min<uint32_t>(*pCount, total);
    for (uint32_t i = 0; i < copyN; ++i) {
        pImages[i] = sc->slots[i].image;
    }
    *pCount = copyN;
    return (copyN < total) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_AcquireNextImageKHR(VkDevice device,
                                                                 VkSwapchainKHR swapchain,
                                                                 uint64_t timeout,
                                                                 VkSemaphore semaphore,
                                                                 VkFence fence,
                                                                 uint32_t *index) {
    auto *sc = reinterpret_cast<SwapchainState *>(swapchain);
    if (!sc || !index || sc->device != device)
        return VK_ERROR_INITIALIZATION_FAILED;
    std::unique_lock<std::mutex> guard(sc->lock);
    auto ready = [sc] {
        return sc->retired ||
               std::any_of(sc->slots.begin(), sc->slots.end(), [](auto &slot) { return !slot.acquired; });
    };
    if (!ready()) {
        if (!timeout)
            return VK_NOT_READY;
        if (timeout == UINT64_MAX)
            sc->available.wait(guard, ready);
        else if (!sc->available.wait_for(
                     guard, std::chrono::nanoseconds(std::min<uint64_t>(timeout, INT64_MAX)), ready))
            return VK_TIMEOUT;
    }
    if (sc->retired)
        return sc->presentError == VK_SUCCESS ? VK_ERROR_OUT_OF_DATE_KHR : sc->presentError;
    const VkExtent2D current = querySurfaceExtent(sc->surface);
    if (current.width != sc->extent.width || current.height != sc->extent.height)
        return VK_ERROR_OUT_OF_DATE_KHR;
    VkResult result = nvk_darwin_acquire(device, semaphore, fence);
    if (result != VK_SUCCESS)
        return result;
    while (sc->slots[sc->next].acquired)
        sc->next = (sc->next + 1) % sc->slots.size();
    *index = sc->next;
    sc->slots[*index].acquired = true;
    sc->next = (sc->next + 1) % sc->slots.size();
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_AcquireNextImage2KHR(VkDevice device,
                                                                  const VkAcquireNextImageInfoKHR *pInfo,
                                                                  uint32_t *pImageIndex) {
    if (pInfo == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return darwin_AcquireNextImageKHR(
        device, pInfo->swapchain, pInfo->timeout, pInfo->semaphore, pInfo->fence, pImageIndex);
}

static VkResult enqueuePresent(VkQueue queue, const VkPresentInfoKHR *info, VkResult *results) {
    PresentQueue present {queue, nullptr, info};
    VkResult overall = VK_SUCCESS;
    for (uint32_t i = 0; i < info->swapchainCount; ++i) {
        auto *sc = reinterpret_cast<SwapchainState *>(info->pSwapchains[i]);
        uint32_t idx = info->pImageIndices[i];
        if (!sc || sc->device != present.device || idx >= sc->slots.size())
            return VK_ERROR_INITIALIZATION_FAILED;
        VkResult result;
        {
            std::lock_guard<std::mutex> guard(sc->lock);
            result = sc->presentError;
            // Images acquired before replacement can still be presented on a compatible layer.
            if (result == VK_SUCCESS &&
                (!sc->slots[idx].acquired || (sc->retired && sc->surface->layer.pixelFormat != sc->format->metal)))
                result = VK_ERROR_OUT_OF_DATE_KHR;
        }
        if (result == VK_SUCCESS) {
            PresentRing *ring = getZinkRing((__bridge void *)sc->surface->layer);
            result = ring->submitPresent(present,
                                         sc->surface->layer,
                                         sc->slots[idx].image,
                                         VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                         sc->extent,
                                         sc->format->bpp);
        }
        if (result != VK_SUCCESS && result != VK_ERROR_OUT_OF_DATE_KHR && result != VK_ERROR_SURFACE_LOST_KHR) {
            if (!present.pending && result != VK_ERROR_DEVICE_LOST)
                result = nvk_darwin_present_lost(present.device);
            std::fill_n(results + i, info->swapchainCount - i, result);
            return result;
        }
        results[i] = result;
        if (overall == VK_SUCCESS || result == VK_ERROR_SURFACE_LOST_KHR)
            overall = result;
    }
    // A resize or lost surface can reject every image before the first copy consumes the waits.
    if (present.pending && info->waitSemaphoreCount) {
        VkResult result = present.submit(VK_NULL_HANDLE, VK_NULL_HANDLE);
        if (result != VK_SUCCESS)
            return result;
    }
    return overall;
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *info) {
    if (!info || !queue)
        return VK_ERROR_INITIALIZATION_FAILED;
    STACK_ARRAY(VkResult, scratch, info->pResults ? 0 : info->swapchainCount);
    if (!scratch)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    VkResult *results = info->pResults ? info->pResults : scratch;
    const VkResult overall = enqueuePresent(queue, info, results);
    // Pre-submit allocation failures leave every acquisition and wait intact.
    if (overall == VK_SUCCESS ||
        overall == VK_ERROR_OUT_OF_DATE_KHR ||
        overall == VK_ERROR_SURFACE_LOST_KHR ||
        overall == VK_ERROR_DEVICE_LOST) {
        for (uint32_t i = 0; i < info->swapchainCount; ++i) {
            auto *sc = reinterpret_cast<SwapchainState *>(info->pSwapchains[i]);
            std::lock_guard<std::mutex> guard(sc->lock);
            sc->slots[info->pImageIndices[i]].acquired = false;
            const VkResult result = overall == VK_ERROR_DEVICE_LOST ? overall : results[i];
            if (result == VK_SUCCESS) {
                sc->available.notify_one();
            } else {
                sc->retired = true;
                sc->presentError = result;
                sc->available.notify_all();
            }
        }
    }
    STACK_ARRAY_FINISH(scratch);
    return overall;
}

static VKAPI_ATTR VkResult VKAPI_CALL
darwin_GetDeviceGroupPresentCapabilitiesKHR(VkDevice, VkDeviceGroupPresentCapabilitiesKHR *pCaps) {
    if (pCaps == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    memset(pCaps->presentMask, 0, sizeof(pCaps->presentMask));
    pCaps->presentMask[0] = 1U;
    pCaps->modes = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
darwin_GetDeviceGroupSurfacePresentModesKHR(VkDevice, VkSurfaceKHR, VkDeviceGroupPresentModeFlagsKHR *pModes) {
    if (pModes != nullptr) {
        *pModes = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL darwin_GetPhysicalDevicePresentRectanglesKHR(VkPhysicalDevice,
                                                                                   VkSurfaceKHR surface,
                                                                                   uint32_t *pRectCount,
                                                                                   VkRect2D *pRects) {
    if (pRectCount == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pRects == nullptr) {
        *pRectCount = 1;
        return VK_SUCCESS;
    }
    if (*pRectCount == 0) {
        return VK_INCOMPLETE;
    }
    auto *surf = reinterpret_cast<SurfaceState *>(surface);
    pRects[0].offset = VkOffset2D {0, 0};
    pRects[0].extent = querySurfaceExtent(surf);
    *pRectCount = 1;
    return VK_SUCCESS;
}

extern "C" {
extern const vk_instance_entrypoint_table wsi_instance_entrypoints {
    .DestroySurfaceKHR = darwin_DestroySurfaceKHR,
    .CreateMacOSSurfaceMVK = darwin_CreateMacOSSurfaceMVK,
    .CreateMetalSurfaceEXT = darwin_CreateMetalSurfaceEXT,
};

extern const vk_physical_device_entrypoint_table wsi_physical_device_entrypoints {
    .GetPhysicalDeviceSurfaceSupportKHR = nvk_darwin_surface_support,
    .GetPhysicalDeviceSurfaceCapabilitiesKHR = darwin_GetPhysicalDeviceSurfaceCapabilitiesKHR,
    .GetPhysicalDeviceSurfaceFormatsKHR = darwin_GetPhysicalDeviceSurfaceFormatsKHR,
    .GetPhysicalDeviceSurfacePresentModesKHR = darwin_GetPhysicalDeviceSurfacePresentModesKHR,
    .GetPhysicalDevicePresentRectanglesKHR = darwin_GetPhysicalDevicePresentRectanglesKHR,
    .GetPhysicalDeviceSurfaceCapabilities2KHR = darwin_GetPhysicalDeviceSurfaceCapabilities2KHR,
    .GetPhysicalDeviceSurfaceFormats2KHR = darwin_GetPhysicalDeviceSurfaceFormats2KHR,
};

extern const vk_device_entrypoint_table wsi_device_entrypoints {
    .CreateSwapchainKHR = darwin_CreateSwapchainKHR,
    .DestroySwapchainKHR = darwin_DestroySwapchainKHR,
    .GetSwapchainImagesKHR = darwin_GetSwapchainImagesKHR,
    .AcquireNextImageKHR = darwin_AcquireNextImageKHR,
    .QueuePresentKHR = darwin_QueuePresentKHR,
    .GetDeviceGroupPresentCapabilitiesKHR = darwin_GetDeviceGroupPresentCapabilitiesKHR,
    .GetDeviceGroupSurfacePresentModesKHR = darwin_GetDeviceGroupSurfacePresentModesKHR,
    .AcquireNextImage2KHR = darwin_AcquireNextImage2KHR,
};
}
