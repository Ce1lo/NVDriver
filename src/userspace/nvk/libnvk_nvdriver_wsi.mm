//
// libnvk_nvdriver_wsi.mm
// Native Vulkan WSI Bridge for Mesa NVK on NVDriver (macOS x86_64)
//
// Wraps Mesa NVK (libvulkan_nouveau.dylib) to expose VK_KHR_surface,
// VK_EXT_metal_surface, VK_MVK_macos_surface, VK_KHR_get_surface_capabilities2,
// VK_EXT_swapchain_colorspace, and VK_KHR_swapchain on NVDriver (NVAccelerator + NVRM).
//
// Presentation path:
//   - Game renders natively into RTX VRAM VkImages via Mesa NVK (0% MoltenVK).
//   - Present executes a GPU-to-IOSurface DMA transfer (vkCmdCopyImageToBuffer)
//     directly into cached VK_EXT_external_memory_host-imported CAMetalDrawable
//     IOSurface host pages (0 bytes CPU pixel copy!), then unlocks IOSurface
//     (bumping IOSurfaceGetSeed for NVMTLDriver/WindowServer coherence) and
//     calls [drawable present].
//   - Automatic staging fallback if host-pointer import is unavailable.
//

#define VK_USE_PLATFORM_METAL_EXT 1
#define VK_USE_PLATFORM_MACOS_MVK 1
#define VK_NO_PROTOTYPES 1

#import <Cocoa/Cocoa.h>
#import <CoreFoundation/CoreFoundation.h>
#import <IOKit/IOKitLib.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include <vulkan/vk_icd.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

static constexpr uint32_t kMaxSwapImages = 8U;
static constexpr size_t kMaxHostCacheEntries = 8U;
static constexpr uint32_t kNoSlot = UINT32_MAX;

// ----------------------------------------------------------------------------
// Backend Mesa NVK loader (@loader_path/libvulkan_nouveau.dylib)
// ----------------------------------------------------------------------------
static std::mutex gBackendLock;
static void *gBackendHandle = nullptr;
static PFN_vkGetInstanceProcAddr gBackendGIPA = nullptr;
static PFN_vkGetDeviceProcAddr gBackendGDPA = nullptr;
static int (*gStageUserptrFd)(void *, uint64_t) = nullptr;
static void (*gUnstageFd)(int) = nullptr;

static bool ensureBackendLoaded() {
    std::lock_guard<std::mutex> lock(gBackendLock);
    if (gBackendGIPA != nullptr) {
        return true;
    }

    // Safe defaults before dlopen(libnvk_renderer.dylib) so direct launcher invocations
    // (e.g. TLauncher JVM arg without wrapper script) still get VRAM spill protection,
    // bounded command-pool chunk recycling, and persistent macOS Mesa shader disk caching.
    // overwrite=0 preserves any explicit user env var.
    setenv("NVK_VRAM_SPILL", "1", 0);
    setenv("NVK_CMDMEM_RECYCLE", "32", 0);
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

    std::vector<std::string> candidates;
    if (const char *envPath = getenv("NVK_WSI_BACKEND_LIB")) {
        if (envPath[0] != '\0') {
            candidates.emplace_back(envPath);
        }
    }
    if (const char *envPath = getenv("NVK_RENDERER_LIB")) {
        if (envPath[0] != '\0') {
            candidates.emplace_back(envPath);
        }
    }

    Dl_info dli {};
    if (dladdr(reinterpret_cast<const void *>(&ensureBackendLoaded), &dli) && dli.dli_fname != nullptr) {
        std::string selfPath(dli.dli_fname);
        const size_t slash = selfPath.find_last_of('/');
        if (slash != std::string::npos) {
            const std::string dir = selfPath.substr(0, slash);
            candidates.emplace_back(dir + "/libvulkan_nouveau.dylib");
            candidates.emplace_back(dir + "/libnvk_renderer.dylib");
        }
    }
    candidates.emplace_back("/Library/NVDriver/nvk/libvulkan_nouveau.dylib");
    candidates.emplace_back("/Library/NVDriver/nvk/libnvk_renderer.dylib");

    for (const std::string &path : candidates) {
        void *h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (h == nullptr) {
            continue;
        }
        auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(h, "vk_icdGetInstanceProcAddr"));
        if (gipa == nullptr) {
            gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(h, "vkGetInstanceProcAddr"));
        }
        if (gipa == nullptr) {
            dlclose(h);
            continue;
        }
        auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(dlsym(h, "vkGetDeviceProcAddr"));
        gStageUserptrFd = reinterpret_cast<int (*)(void *, uint64_t)>(dlsym(h, "nvkmd_darwin_stage_userptr_fd"));
        gUnstageFd = reinterpret_cast<void (*)(int)>(dlsym(h, "nvkmd_darwin_unstage_fd"));
        gBackendHandle = h;
        gBackendGIPA = gipa;
        gBackendGDPA = gdpa;
        return true;
    }
    fprintf(stderr, "NVK-NVDriver WSI: failed to load libvulkan_nouveau.dylib (%s)\n", dlerror() ?: "unknown");
    return false;
}

template <typename Fn>
static Fn loadInstFn(VkInstance inst, const char *name) {
    if (!ensureBackendLoaded()) {
        return nullptr;
    }
    return reinterpret_cast<Fn>(gBackendGIPA(inst, name));
}

// ----------------------------------------------------------------------------
// Match NVDriver's Metal device (NVAccelerator / NVIDIA PCI vendor 0x10DE)
// ----------------------------------------------------------------------------
static id<MTLDevice> findNvDriverMetalDevice(uint32_t vkVendorId, uint32_t vkDeviceId) {
    @autoreleasepool {
        NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
        if (!devices || devices.count == 0) {
            return MTLCreateSystemDefaultDevice();
        }

        // 1. Exact IORegistry match on NVAccelerator (NVDriver) or NVAccel -> parent IOPCIDevice device-id
        if (vkVendorId == 0x10DEU) {
            const char *accelClasses[] = {"NVAccelerator", "NVAccel"};
            for (const char *cls : accelClasses) {
                io_iterator_t it = IO_OBJECT_NULL;
                if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching(cls), &it) != KERN_SUCCESS) {
                    continue;
                }
                uint64_t matchedRegId = 0;
                io_service_t svc = IO_OBJECT_NULL;
                while ((svc = IOIteratorNext(it)) != IO_OBJECT_NULL) {
                    io_registry_entry_t parent = IO_OBJECT_NULL;
                    if (IORegistryEntryGetParentEntry(svc, kIOServicePlane, &parent) == KERN_SUCCESS) {
                        CFTypeRef devProp = IORegistryEntryCreateCFProperty(
                            parent, CFSTR("device-id"), kCFAllocatorDefault, 0);
                        uint32_t pciDevId = 0;
                        if (devProp && CFGetTypeID(devProp) == CFDataGetTypeID() &&
                            CFDataGetLength(static_cast<CFDataRef>(devProp)) >= 4) {
                            memcpy(&pciDevId, CFDataGetBytePtr(static_cast<CFDataRef>(devProp)), 4);
                        }
                        if (devProp) {
                            CFRelease(devProp);
                        }
                        IOObjectRelease(parent);
                        if (pciDevId == vkDeviceId || vkDeviceId == 0) {
                            IORegistryEntryGetRegistryEntryID(svc, &matchedRegId);
                            IOObjectRelease(svc);
                            break;
                        }
                    }
                    IOObjectRelease(svc);
                }
                IOObjectRelease(it);
                if (matchedRegId != 0) {
                    for (id<MTLDevice> dev in devices) {
                        if (dev.registryID == matchedRegId) {
                            return dev;
                        }
                    }
                }
            }
        }

        // 2. Fallback: first MTLDevice whose name mentions NVIDIA / GeForce / RTX
        for (id<MTLDevice> dev in devices) {
            NSString *n = dev.name;
            if (n && ([n rangeOfString:@"NVIDIA" options:NSCaseInsensitiveSearch].location != NSNotFound ||
                      [n rangeOfString:@"GeForce" options:NSCaseInsensitiveSearch].location != NSNotFound ||
                      [n rangeOfString:@"RTX" options:NSCaseInsensitiveSearch].location != NSNotFound)) {
                return dev;
            }
        }
        return devices.firstObject;
    }
}

// ----------------------------------------------------------------------------
// Bridge state structs
// ----------------------------------------------------------------------------
struct InstanceState {
    VkInstance instance = VK_NULL_HANDLE;
    PFN_vkDestroyInstance destroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices enumPhysDevs = nullptr;
    PFN_vkEnumeratePhysicalDeviceGroups enumPhysDevGroups = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties enumDevExts = nullptr;
    PFN_vkGetPhysicalDeviceProperties getPhysProps = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties getPhysMemProps = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties getQueueFamProps = nullptr;
    PFN_vkCreateDevice createDevice = nullptr;
    PFN_vkGetDeviceProcAddr getDeviceProcAddr = nullptr;
};

struct SurfaceState {
    VkInstance instance = VK_NULL_HANDLE;
    CAMetalLayer *layer = nil; // retained via ARC
    NSView *view = nil;
    bool ownsMetalLayer = false;
};

struct HostImportEntry {
    IOSurfaceID sid = 0;
    void *baseAddr = nullptr;
    size_t allocSize = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint64_t lastUsedSeq = 0;
};

enum SlotState : uint8_t {
    SLOT_FREE = 0,
    SLOT_ACQUIRED = 1,
    SLOT_PENDING = 2,
    SLOT_RETIRING = 3,
    SLOT_PRESENTING = 4,
};

struct SwapSlot {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;           // FIFO: copy fence; Mailbox fallback: renderDoneFence
    uint64_t readyTimelineVal = 0;            // Mailbox timeline fast-path value on dev->renderTimelineSem
    bool usesTimeline = false;
    bool fenceSubmitted = false;
    bool inPresenter = false;
    SlotState state = SLOT_FREE;
};

struct CopyCmdCacheEntry {
    uint32_t slotIdx = 0;
    VkBuffer dstBuf = VK_NULL_HANDLE;
    uint32_t copyW = 0;
    uint32_t copyH = 0;
    uint32_t rowPixels = 0;
    VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
};

struct SemTimelineRec {
    VkSemaphore sem = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint64_t val = 0;
};

struct PresentJob {
    uint32_t slotIdx = 0;
    VkFence fence = VK_NULL_HANDLE;
    IOSurfaceRef surf = nullptr;
    id<CAMetalDrawable> drawable = nil;
    void *stageDst = nullptr;
    size_t stageBytes = 0;
    bool locked = false;
    bool usedHostDma = false;
    uint32_t copyW = 0;
    uint32_t copyH = 0;
    std::chrono::steady_clock::time_point tStart {};
};

struct DeviceState {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice physDev = VK_NULL_HANDLE;
    InstanceState *inst = nullptr;
    VkPhysicalDeviceProperties physProps {};
    VkPhysicalDeviceMemoryProperties memProps {};
    id<MTLDevice> mtlDevice = nil;
    id<MTLCommandQueue> mtlQueue = nil;
    bool hasExternalHostMem = false;
    bool forceMetalCommit = false;
    bool hudEnabled = false;
    uint32_t presentQueueFamily = 0;
    VkQueue presentQueue = VK_NULL_HANDLE;
    uint32_t copyQueueFamily = 0;
    VkQueue copyQueue = VK_NULL_HANDLE;
    bool hasPrivateCopyQueue = false;
    bool copyQueueIsTransferOnly = false;
    bool hasTimeline = false;
    VkSemaphore renderTimelineSem = VK_NULL_HANDLE;
    std::atomic<uint64_t> renderTimelineSeq {0};
    std::atomic<uint32_t> activeSwapchainCount {0};
    std::mutex presentLock;
    std::mutex copyQueueLock;
    std::mutex semLock;
    std::atomic<uint32_t> virtAcqCount {0};
    std::array<VkSemaphore, 32> virtAcqSems {};
    uint32_t virtAcqLen = 0;
    std::array<SemTimelineRec, 64> semSignals {};
    uint32_t semSignalLen = 0;
    std::atomic<uint32_t> deferredConsumeCount {0};
    std::array<SemTimelineRec, 32> deferredConsume {};
    uint32_t deferredConsumeLen = 0;

    // Device function pointers loaded from Mesa NVK
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    PFN_vkDestroyDevice destroyDevice = nullptr;
    PFN_vkDeviceWaitIdle deviceWaitIdle = nullptr;
    PFN_vkGetDeviceQueue getDeviceQueue = nullptr;
    PFN_vkGetDeviceQueue2 getDeviceQueue2 = nullptr;
    PFN_vkCreateImage createImage = nullptr;
    PFN_vkDestroyImage destroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements getImageMemReq = nullptr;
    PFN_vkBindImageMemory bindImageMem = nullptr;
    PFN_vkCreateBuffer createBuffer = nullptr;
    PFN_vkDestroyBuffer destroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements getBufMemReq = nullptr;
    PFN_vkBindBufferMemory bindBufMem = nullptr;
    PFN_vkAllocateMemory allocMem = nullptr;
    PFN_vkFreeMemory freeMem = nullptr;
    PFN_vkMapMemory mapMem = nullptr;
    PFN_vkUnmapMemory unmapMem = nullptr;
    PFN_vkCreateCommandPool createCmdPool = nullptr;
    PFN_vkDestroyCommandPool destroyCmdPool = nullptr;
    PFN_vkAllocateCommandBuffers allocCmdBufs = nullptr;
    PFN_vkFreeCommandBuffers freeCmdBufs = nullptr;
    PFN_vkResetCommandBuffer resetCmdBuf = nullptr;
    PFN_vkBeginCommandBuffer beginCmdBuf = nullptr;
    PFN_vkEndCommandBuffer endCmdBuf = nullptr;
    PFN_vkCmdPipelineBarrier cmdBarrier = nullptr;
    PFN_vkCmdCopyImageToBuffer cmdCopyImgToBuf = nullptr;
    PFN_vkCreateFence createFence = nullptr;
    PFN_vkDestroyFence destroyFence = nullptr;
    PFN_vkWaitForFences waitForFences = nullptr;
    PFN_vkResetFences resetFences = nullptr;
    PFN_vkGetFenceStatus getFenceStatus = nullptr;
    PFN_vkCreateSemaphore createSemaphore = nullptr;
    PFN_vkDestroySemaphore destroySemaphore = nullptr;
    PFN_vkGetSemaphoreCounterValue getSemCounterVal = nullptr;
    PFN_vkWaitSemaphores waitSemaphores = nullptr;
    PFN_vkQueueSubmit queueSubmit = nullptr;
    PFN_vkQueueSubmit2 queueSubmit2 = nullptr;
    PFN_vkQueueBindSparse queueBindSparse = nullptr;
    PFN_vkQueueWaitIdle queueWaitIdle = nullptr;
    PFN_vkGetMemoryHostPointerPropertiesEXT getMemHostPtrProps = nullptr;
};

struct SwapchainState {
    DeviceState *dev = nullptr;
    SurfaceState *surface = nullptr;
    VkFormat format = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D extent {0, 0};
    VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR;
    uint32_t bpp = 4U;

    VkCommandPool cmdPool = VK_NULL_HANDLE;
    uint32_t cmdPoolQueueFamily = UINT32_MAX;
    std::vector<SwapSlot> slots;
    uint32_t nextAcquireIdx = 0;

    // Dedicated copy resources used solely by the mailbox presenter thread
    VkCommandPool copyCmdPool = VK_NULL_HANDLE;
    VkCommandBuffer copyCmdBuf = VK_NULL_HANDLE;
    VkFence copyFence = VK_NULL_HANDLE;
    bool copyFenceSubmitted = false;
    std::vector<CopyCmdCacheEntry> copyCmdCache;
    std::vector<CopyCmdCacheEntry> fifoCopyCmdCache;

    // Cached surface extent updated off the render hot path (avoids per-frame CALayer locks)
    std::atomic<uint64_t> cachedExtentPacked {0};
    uint32_t fifoExtentPollCounter = 0;

    // Host-memory IOSurface zero-copy import cache (owned by presenter thread in mailbox mode)
    std::vector<HostImportEntry> hostCache;
    uint64_t frameSeq = 0;
    uint64_t gpuCopyCount = 0;
    uint64_t fallbackCopyCount = 0;
    uint64_t coalescedCount = 0;

    // Reusable fallback staging buffer (only allocated if host-page import fails)
    VkBuffer stageBuf = VK_NULL_HANDLE;
    VkDeviceMemory stageMem = VK_NULL_HANDLE;
    void *stagePtr = nullptr;
    size_t stageSize = 0;

    // HUD timing
    std::chrono::steady_clock::time_point hudLastLog = std::chrono::steady_clock::now();
    uint64_t hudRenderFrames = 0;
    uint64_t hudDisplayFrames = 0;
    uint64_t hudCoalescedFrames = 0;
    double hudCopyMsAccum = 0.0;

    // Bounded async presenter worker (FIFO) or zero-stall latest-frame presenter (IMMEDIATE/MAILBOX)
    bool asyncPresent = true;
    bool mailboxMode = false;
    uint64_t mailboxMinUs = 0;
    uint32_t latestSlot = kNoSlot;
    bool presenterWaiting = false;
    std::chrono::steady_clock::time_point lastPresentTime {};
    bool hasLastPresentTime = false;
    std::mutex presMutex;
    std::condition_variable presCv;
    std::deque<PresentJob> presQueue;
    bool presStop = false;
    std::thread presThread;
};

static std::mutex gStateLock;
static std::unordered_map<VkInstance, InstanceState *> gInstances;
static std::unordered_map<VkPhysicalDevice, InstanceState *> gPhysToInst;
static std::unordered_map<VkDevice, DeviceState *> gDevices;
static std::unordered_map<VkQueue, std::pair<DeviceState *, uint32_t>> gQueueInfo;

// Lock-free single-device/primary-queue fast cache (eliminates gStateLock on every submit/acquire/present)
static std::atomic<VkDevice> gFastDevHandle {VK_NULL_HANDLE};
static std::atomic<DeviceState *> gFastDevPtr {nullptr};
static std::atomic<VkQueue> gFastQueueHandle {VK_NULL_HANDLE};
static std::atomic<DeviceState *> gFastQueueDevPtr {nullptr};
static std::atomic<uint32_t> gFastQueueFam {0};

static inline uint64_t packExtent(VkExtent2D e) {
    return (static_cast<uint64_t>(e.width) << 32) | static_cast<uint64_t>(e.height);
}
static inline VkExtent2D unpackExtent(uint64_t p) {
    return {static_cast<uint32_t>(p >> 32), static_cast<uint32_t>(p & 0xFFFFFFFFULL)};
}

static InstanceState *findInst(VkInstance inst) {
    std::lock_guard<std::mutex> lock(gStateLock);
    auto it = gInstances.find(inst);
    return (it != gInstances.end()) ? it->second : nullptr;
}

static InstanceState *findInstByPhys(VkPhysicalDevice phys) {
    std::lock_guard<std::mutex> lock(gStateLock);
    auto it = gPhysToInst.find(phys);
    return (it != gPhysToInst.end()) ? it->second : nullptr;
}

static inline DeviceState *findDev(VkDevice dev) {
    if (dev != VK_NULL_HANDLE && gFastDevHandle.load(std::memory_order_acquire) == dev) {
        DeviceState *p = gFastDevPtr.load(std::memory_order_acquire);
        if (p != nullptr) return p;
    }
    std::lock_guard<std::mutex> lock(gStateLock);
    auto it = gDevices.find(dev);
    return (it != gDevices.end()) ? it->second : nullptr;
}

static inline bool findQueue(VkQueue q, DeviceState **outDev, uint32_t *outFamily) {
    if (q != VK_NULL_HANDLE && gFastQueueHandle.load(std::memory_order_acquire) == q) {
        DeviceState *p = gFastQueueDevPtr.load(std::memory_order_acquire);
        if (p != nullptr) {
            if (outDev) *outDev = p;
            if (outFamily) *outFamily = gFastQueueFam.load(std::memory_order_acquire);
            return true;
        }
    }
    std::lock_guard<std::mutex> lock(gStateLock);
    auto it = gQueueInfo.find(q);
    if (it == gQueueInfo.end()) {
        return false;
    }
    if (outDev) {
        *outDev = it->second.first;
    }
    if (outFamily) {
        *outFamily = it->second.second;
    }
    return true;
}

static uint32_t findMemoryType(const VkPhysicalDeviceMemoryProperties &mp,
                               uint32_t typeBits,
                               VkMemoryPropertyFlags required,
                               VkMemoryPropertyFlags preferred = 0) {
    if (preferred != 0) {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((typeBits & (1U << i)) && ((mp.memoryTypes[i].propertyFlags & (required | preferred)) == (required | preferred))) {
                return i;
            }
        }
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((typeBits & (1U << i)) && ((mp.memoryTypes[i].propertyFlags & required) == required)) {
            return i;
        }
    }
    return UINT32_MAX;
}

static MTLPixelFormat vkFormatToMetal(VkFormat fmt, uint32_t *outBpp) {
    switch (fmt) {
        case VK_FORMAT_B8G8R8A8_UNORM:
            if (outBpp) *outBpp = 4U;
            return MTLPixelFormatBGRA8Unorm;
        case VK_FORMAT_B8G8R8A8_SRGB:
            if (outBpp) *outBpp = 4U;
            return MTLPixelFormatBGRA8Unorm_sRGB;
        case VK_FORMAT_R8G8B8A8_UNORM:
            if (outBpp) *outBpp = 4U;
            return MTLPixelFormatRGBA8Unorm;
        case VK_FORMAT_R8G8B8A8_SRGB:
            if (outBpp) *outBpp = 4U;
            return MTLPixelFormatRGBA8Unorm_sRGB;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            if (outBpp) *outBpp = 4U;
            return MTLPixelFormatRGB10A2Unorm;
        case VK_FORMAT_R16G16B16A16_SFLOAT:
            if (outBpp) *outBpp = 8U;
            return MTLPixelFormatRGBA16Float;
        default:
            if (outBpp) *outBpp = 4U;
            return MTLPixelFormatBGRA8Unorm;
    }
}

static bool isWsiInstanceExt(const char *name) {
    return strcmp(name, VK_KHR_SURFACE_EXTENSION_NAME) == 0 ||
           strcmp(name, VK_EXT_METAL_SURFACE_EXTENSION_NAME) == 0 ||
           strcmp(name, VK_MVK_MACOS_SURFACE_EXTENSION_NAME) == 0 ||
           strcmp(name, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME) == 0 ||
           strcmp(name, VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME) == 0 ||
           strcmp(name, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME) == 0;
}

static bool isWsiDeviceExt(const char *name) {
    return strcmp(name, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0 ||
           strcmp(name, VK_KHR_SWAPCHAIN_MUTABLE_FORMAT_EXTENSION_NAME) == 0;
}

// ----------------------------------------------------------------------------
// Instance-level intercepted entrypoints
// ----------------------------------------------------------------------------
static VKAPI_ATTR VkResult VKAPI_CALL bridge_EnumerateInstanceExtensionProperties(
    const char *pLayerName, uint32_t *pPropertyCount, VkExtensionProperties *pProperties) {
    if (!ensureBackendLoaded()) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    auto fn = loadInstFn<PFN_vkEnumerateInstanceExtensionProperties>(VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties");
    std::vector<VkExtensionProperties> exts;
    if (fn != nullptr) {
        uint32_t n = 0;
        if (fn(pLayerName, &n, nullptr) == VK_SUCCESS && n > 0) {
            exts.resize(n);
            fn(pLayerName, &n, exts.data());
            exts.resize(n);
        }
    }

    auto addIfMissing = [&](const char *name, uint32_t ver) {
        for (const auto &e : exts) {
            if (strcmp(e.extensionName, name) == 0) {
                return;
            }
        }
        VkExtensionProperties p {};
        strncpy(p.extensionName, name, VK_MAX_EXTENSION_NAME_SIZE - 1);
        p.specVersion = ver;
        exts.push_back(p);
    };

    if (pLayerName == nullptr) {
        addIfMissing(VK_KHR_SURFACE_EXTENSION_NAME, 25);
        addIfMissing(VK_EXT_METAL_SURFACE_EXTENSION_NAME, 1);
        addIfMissing(VK_MVK_MACOS_SURFACE_EXTENSION_NAME, 3);
        addIfMissing(VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME, 1);
        addIfMissing(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME, 1);
        addIfMissing(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME, 4);
    }

    if (pProperties == nullptr) {
        *pPropertyCount = static_cast<uint32_t>(exts.size());
        return VK_SUCCESS;
    }
    const uint32_t copyN = std::min<uint32_t>(*pPropertyCount, static_cast<uint32_t>(exts.size()));
    if (copyN > 0) {
        memcpy(pProperties, exts.data(), copyN * sizeof(VkExtensionProperties));
    }
    *pPropertyCount = copyN;
    return (copyN < exts.size()) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_CreateInstance(
    const VkInstanceCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator, VkInstance *pInstance) {
    if (!ensureBackendLoaded() || pCreateInfo == nullptr || pInstance == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    auto fn = loadInstFn<PFN_vkCreateInstance>(VK_NULL_HANDLE, "vkCreateInstance");
    if (fn == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    VkInstanceCreateInfo filtered = *pCreateInfo;
    std::vector<const char *> keepExts;
    for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i) {
        const char *ext = pCreateInfo->ppEnabledExtensionNames[i];
        if (ext != nullptr && !isWsiInstanceExt(ext)) {
            keepExts.push_back(ext);
        }
    }
    filtered.enabledExtensionCount = static_cast<uint32_t>(keepExts.size());
    filtered.ppEnabledExtensionNames = keepExts.empty() ? nullptr : keepExts.data();

    VkResult rc = fn(&filtered, pAllocator, pInstance);
    if (rc != VK_SUCCESS) {
        return rc;
    }

    auto *st = new InstanceState();
    st->instance = *pInstance;
    st->destroyInstance = loadInstFn<PFN_vkDestroyInstance>(*pInstance, "vkDestroyInstance");
    st->enumPhysDevs = loadInstFn<PFN_vkEnumeratePhysicalDevices>(*pInstance, "vkEnumeratePhysicalDevices");
    st->enumPhysDevGroups = loadInstFn<PFN_vkEnumeratePhysicalDeviceGroups>(*pInstance, "vkEnumeratePhysicalDeviceGroups");
    if (st->enumPhysDevGroups == nullptr) {
        st->enumPhysDevGroups = loadInstFn<PFN_vkEnumeratePhysicalDeviceGroups>(*pInstance, "vkEnumeratePhysicalDeviceGroupsKHR");
    }
    st->enumDevExts = loadInstFn<PFN_vkEnumerateDeviceExtensionProperties>(*pInstance, "vkEnumerateDeviceExtensionProperties");
    st->getPhysProps = loadInstFn<PFN_vkGetPhysicalDeviceProperties>(*pInstance, "vkGetPhysicalDeviceProperties");
    st->getPhysMemProps = loadInstFn<PFN_vkGetPhysicalDeviceMemoryProperties>(*pInstance, "vkGetPhysicalDeviceMemoryProperties");
    st->getQueueFamProps = loadInstFn<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(*pInstance, "vkGetPhysicalDeviceQueueFamilyProperties");
    st->createDevice = loadInstFn<PFN_vkCreateDevice>(*pInstance, "vkCreateDevice");
    st->getDeviceProcAddr = loadInstFn<PFN_vkGetDeviceProcAddr>(*pInstance, "vkGetDeviceProcAddr");
    if (st->getDeviceProcAddr == nullptr) {
        st->getDeviceProcAddr = gBackendGDPA;
    }

    std::lock_guard<std::mutex> lock(gStateLock);
    gInstances[*pInstance] = st;
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL bridge_DestroyInstance(
    VkInstance instance, const VkAllocationCallbacks *pAllocator) {
    if (instance == VK_NULL_HANDLE) {
        return;
    }
    InstanceState *st = nullptr;
    {
        std::lock_guard<std::mutex> lock(gStateLock);
        auto it = gInstances.find(instance);
        if (it != gInstances.end()) {
            st = it->second;
            gInstances.erase(it);
        }
        for (auto pit = gPhysToInst.begin(); pit != gPhysToInst.end();) {
            if (pit->second == st) {
                pit = gPhysToInst.erase(pit);
            } else {
                ++pit;
            }
        }
    }
    if (st != nullptr) {
        if (st->destroyInstance) {
            st->destroyInstance(instance, pAllocator);
        }
        delete st;
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_EnumeratePhysicalDevices(
    VkInstance instance, uint32_t *pPhysicalDeviceCount, VkPhysicalDevice *pPhysicalDevices) {
    InstanceState *st = findInst(instance);
    if (st == nullptr || st->enumPhysDevs == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult rc = st->enumPhysDevs(instance, pPhysicalDeviceCount, pPhysicalDevices);
    if ((rc == VK_SUCCESS || rc == VK_INCOMPLETE) && pPhysicalDevices != nullptr && pPhysicalDeviceCount != nullptr) {
        std::lock_guard<std::mutex> lock(gStateLock);
        for (uint32_t i = 0; i < *pPhysicalDeviceCount; ++i) {
            gPhysToInst[pPhysicalDevices[i]] = st;
        }
    }
    return rc;
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_EnumeratePhysicalDeviceGroups(
    VkInstance instance, uint32_t *pGroupCount, VkPhysicalDeviceGroupProperties *pGroupProperties) {
    InstanceState *st = findInst(instance);
    if (st == nullptr || st->enumPhysDevGroups == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkResult rc = st->enumPhysDevGroups(instance, pGroupCount, pGroupProperties);
    if ((rc == VK_SUCCESS || rc == VK_INCOMPLETE) && pGroupProperties != nullptr && pGroupCount != nullptr) {
        std::lock_guard<std::mutex> lock(gStateLock);
        for (uint32_t g = 0; g < *pGroupCount; ++g) {
            for (uint32_t i = 0; i < pGroupProperties[g].physicalDeviceCount; ++i) {
                gPhysToInst[pGroupProperties[g].physicalDevices[i]] = st;
            }
        }
    }
    return rc;
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_EnumerateDeviceExtensionProperties(
    VkPhysicalDevice physicalDevice, const char *pLayerName, uint32_t *pPropertyCount, VkExtensionProperties *pProperties) {
    InstanceState *st = findInstByPhys(physicalDevice);
    if (st == nullptr || st->enumDevExts == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::vector<VkExtensionProperties> exts;
    uint32_t n = 0;
    VkResult rc = st->enumDevExts(physicalDevice, pLayerName, &n, nullptr);
    if (rc != VK_SUCCESS) {
        return rc;
    }
    if (n > 0) {
        exts.resize(n);
        rc = st->enumDevExts(physicalDevice, pLayerName, &n, exts.data());
        if (rc != VK_SUCCESS && rc != VK_INCOMPLETE) {
            return rc;
        }
        exts.resize(n);
    }

    if (pLayerName == nullptr) {
        bool hasSwapchain = false;
        for (const auto &e : exts) {
            if (strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) {
                hasSwapchain = true;
                break;
            }
        }
        if (!hasSwapchain) {
            VkExtensionProperties sw {};
            strncpy(sw.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_MAX_EXTENSION_NAME_SIZE - 1);
            sw.specVersion = 70;
            exts.push_back(sw);
        }
    }

    if (pProperties == nullptr) {
        *pPropertyCount = static_cast<uint32_t>(exts.size());
        return VK_SUCCESS;
    }
    const uint32_t copyN = std::min<uint32_t>(*pPropertyCount, static_cast<uint32_t>(exts.size()));
    if (copyN > 0) {
        memcpy(pProperties, exts.data(), copyN * sizeof(VkExtensionProperties));
    }
    *pPropertyCount = copyN;
    return (copyN < exts.size()) ? VK_INCOMPLETE : VK_SUCCESS;
}

// ----------------------------------------------------------------------------
// Surface creation & queries (Metal / macOS)
// ----------------------------------------------------------------------------
static CAMetalLayer *resolveMetalLayer(id obj, bool *outOwned, NSView **outView) {
    if (outOwned) *outOwned = false;
    if (outView) *outView = nil;
    if (obj == nil) {
        return nil;
    }
    if ([obj isKindOfClass:[CAMetalLayer class]]) {
        return static_cast<CAMetalLayer *>(obj);
    }
    if ([obj isKindOfClass:[NSView class]]) {
        NSView *view = static_cast<NSView *>(obj);
        if (outView) *outView = view;
        if ([view.layer isKindOfClass:[CAMetalLayer class]]) {
            return static_cast<CAMetalLayer *>(view.layer);
        }
        CAMetalLayer *ml = [CAMetalLayer layer];
        ml.contentsScale = view.window ? view.window.backingScaleFactor : NSScreen.mainScreen.backingScaleFactor;
        ml.bounds = view.bounds;
        if ([NSThread isMainThread]) {
            view.wantsLayer = YES;
            view.layer = ml;
        } else {
            dispatch_sync(dispatch_get_main_queue(), ^{
                view.wantsLayer = YES;
                view.layer = ml;
            });
        }
        if (outOwned) *outOwned = true;
        return ml;
    }
    if ([obj isKindOfClass:[CALayer class]]) {
        CALayer *parent = static_cast<CALayer *>(obj);
        for (CALayer *sub in parent.sublayers) {
            if ([sub isKindOfClass:[CAMetalLayer class]]) {
                return static_cast<CAMetalLayer *>(sub);
            }
        }
        CAMetalLayer *ml = [CAMetalLayer layer];
        ml.frame = parent.bounds;
        ml.contentsScale = parent.contentsScale > 0 ? parent.contentsScale : 1.0;
        ml.autoresizingMask = kCALayerWidthSizable | kCALayerHeightSizable;
        [parent addSublayer:ml];
        if (outOwned) *outOwned = true;
        return ml;
    }
    return nil;
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_CreateMetalSurfaceEXT(
    VkInstance instance, const VkMetalSurfaceCreateInfoEXT *pCreateInfo,
    const VkAllocationCallbacks *, VkSurfaceKHR *pSurface) {
    if (pCreateInfo == nullptr || pSurface == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    @autoreleasepool {
        bool owned = false;
        NSView *view = nil;
        CAMetalLayer *layer = resolveMetalLayer(pCreateInfo->pLayer, &owned, &view);
        if (layer == nil) {
            return VK_ERROR_SURFACE_LOST_KHR;
        }
        auto *surf = new SurfaceState();
        surf->instance = instance;
        surf->layer = layer;
        surf->view = view;
        surf->ownsMetalLayer = owned;
        *pSurface = reinterpret_cast<VkSurfaceKHR>(surf);
        return VK_SUCCESS;
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_CreateMacOSSurfaceMVK(
    VkInstance instance, const VkMacOSSurfaceCreateInfoMVK *pCreateInfo,
    const VkAllocationCallbacks *, VkSurfaceKHR *pSurface) {
    if (pCreateInfo == nullptr || pSurface == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    @autoreleasepool {
        bool owned = false;
        NSView *view = nil;
        CAMetalLayer *layer = resolveMetalLayer((__bridge id)pCreateInfo->pView, &owned, &view);
        if (layer == nil) {
            return VK_ERROR_SURFACE_LOST_KHR;
        }
        auto *surf = new SurfaceState();
        surf->instance = instance;
        surf->layer = layer;
        surf->view = view;
        surf->ownsMetalLayer = owned;
        *pSurface = reinterpret_cast<VkSurfaceKHR>(surf);
        return VK_SUCCESS;
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_CreateHeadlessSurfaceEXT(
    VkInstance instance, const VkHeadlessSurfaceCreateInfoEXT *,
    const VkAllocationCallbacks *, VkSurfaceKHR *pSurface) {
    if (pSurface == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    auto *surf = new SurfaceState();
    surf->instance = instance;
    *pSurface = reinterpret_cast<VkSurfaceKHR>(surf);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL bridge_DestroySurfaceKHR(
    VkInstance, VkSurfaceKHR surface, const VkAllocationCallbacks *) {
    if (surface == VK_NULL_HANDLE) {
        return;
    }
    @autoreleasepool {
        auto *surf = reinterpret_cast<SurfaceState *>(surface);
        surf->layer = nil;
        surf->view = nil;
        delete surf;
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_GetPhysicalDeviceSurfaceSupportKHR(
    VkPhysicalDevice, uint32_t, VkSurfaceKHR, VkBool32 *pSupported) {
    if (pSupported != nullptr) {
        *pSupported = VK_TRUE;
    }
    return VK_SUCCESS;
}

static VkExtent2D querySurfaceExtent(SurfaceState *surf) {
    VkExtent2D ext {1280U, 720U};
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

static VKAPI_ATTR VkResult VKAPI_CALL bridge_GetPhysicalDeviceSurfaceCapabilitiesKHR(
    VkPhysicalDevice, VkSurfaceKHR surface, VkSurfaceCapabilitiesKHR *pCaps) {
    if (pCaps == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    auto *surf = reinterpret_cast<SurfaceState *>(surface);
    const VkExtent2D ext = querySurfaceExtent(surf);
    pCaps->minImageCount = 2;
    pCaps->maxImageCount = kMaxSwapImages;
    pCaps->currentExtent = ext;
    pCaps->minImageExtent = {1, 1};
    pCaps->maxImageExtent = {16384, 16384};
    pCaps->maxImageArrayLayers = 1;
    pCaps->supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    pCaps->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    pCaps->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR |
                                     VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR |
                                     VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR |
                                     VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    pCaps->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                 VK_IMAGE_USAGE_SAMPLED_BIT |
                                 VK_IMAGE_USAGE_STORAGE_BIT;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_GetPhysicalDeviceSurfaceCapabilities2KHR(
    VkPhysicalDevice phys, const VkPhysicalDeviceSurfaceInfo2KHR *pInfo, VkSurfaceCapabilities2KHR *pCaps2) {
    if (pInfo == nullptr || pCaps2 == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return bridge_GetPhysicalDeviceSurfaceCapabilitiesKHR(phys, pInfo->surface, &pCaps2->surfaceCapabilities);
}

static const VkSurfaceFormatKHR kSupportedFormats[] = {
    {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_R8G8B8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT},
};

static VKAPI_ATTR VkResult VKAPI_CALL bridge_GetPhysicalDeviceSurfaceFormatsKHR(
    VkPhysicalDevice, VkSurfaceKHR, uint32_t *pFormatCount, VkSurfaceFormatKHR *pFormats) {
    constexpr uint32_t total = sizeof(kSupportedFormats) / sizeof(kSupportedFormats[0]);
    if (pFormats == nullptr) {
        *pFormatCount = total;
        return VK_SUCCESS;
    }
    const uint32_t copyN = std::min<uint32_t>(*pFormatCount, total);
    memcpy(pFormats, kSupportedFormats, copyN * sizeof(VkSurfaceFormatKHR));
    *pFormatCount = copyN;
    return (copyN < total) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_GetPhysicalDeviceSurfaceFormats2KHR(
    VkPhysicalDevice, const VkPhysicalDeviceSurfaceInfo2KHR *, uint32_t *pFormatCount, VkSurfaceFormat2KHR *pFormats) {
    constexpr uint32_t total = sizeof(kSupportedFormats) / sizeof(kSupportedFormats[0]);
    if (pFormats == nullptr) {
        *pFormatCount = total;
        return VK_SUCCESS;
    }
    const uint32_t copyN = std::min<uint32_t>(*pFormatCount, total);
    for (uint32_t i = 0; i < copyN; ++i) {
        pFormats[i].sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR;
        pFormats[i].pNext = nullptr;
        pFormats[i].surfaceFormat = kSupportedFormats[i];
    }
    *pFormatCount = copyN;
    return (copyN < total) ? VK_INCOMPLETE : VK_SUCCESS;
}

static const VkPresentModeKHR kSupportedPresentModes[] = {
    VK_PRESENT_MODE_IMMEDIATE_KHR,
    VK_PRESENT_MODE_MAILBOX_KHR,
    VK_PRESENT_MODE_FIFO_KHR,
};

static VKAPI_ATTR VkResult VKAPI_CALL bridge_GetPhysicalDeviceSurfacePresentModesKHR(
    VkPhysicalDevice, VkSurfaceKHR, uint32_t *pCount, VkPresentModeKHR *pModes) {
    constexpr uint32_t total = sizeof(kSupportedPresentModes) / sizeof(kSupportedPresentModes[0]);
    if (pModes == nullptr) {
        *pCount = total;
        return VK_SUCCESS;
    }
    const uint32_t copyN = std::min<uint32_t>(*pCount, total);
    memcpy(pModes, kSupportedPresentModes, copyN * sizeof(VkPresentModeKHR));
    *pCount = copyN;
    return (copyN < total) ? VK_INCOMPLETE : VK_SUCCESS;
}

// ----------------------------------------------------------------------------
// Device lifecycle
// ----------------------------------------------------------------------------
static VKAPI_ATTR VkResult VKAPI_CALL bridge_CreateDevice(
    VkPhysicalDevice physicalDevice,
    const VkDeviceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator,
    VkDevice *pDevice) {
    InstanceState *inst = findInstByPhys(physicalDevice);
    if (inst == nullptr || inst->createDevice == nullptr || pCreateInfo == nullptr || pDevice == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    // Check if backend supports VK_EXT_external_memory_host
    bool supportsHostExt = false;
    bool supportsFdExt = false;
    if (inst->enumDevExts != nullptr) {
        uint32_t extCount = 0;
        if (inst->enumDevExts(physicalDevice, nullptr, &extCount, nullptr) == VK_SUCCESS && extCount > 0) {
            std::vector<VkExtensionProperties> exts(extCount);
            if (inst->enumDevExts(physicalDevice, nullptr, &extCount, exts.data()) == VK_SUCCESS) {
                for (uint32_t i = 0; i < extCount; ++i) {
                    if (strcmp(exts[i].extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
                        supportsHostExt = true;
                    } else if (strcmp(exts[i].extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) == 0) {
                        supportsFdExt = true;
                    }
                }
            }
        }
    }

    VkDeviceCreateInfo filtered = *pCreateInfo;
    std::vector<const char *> keepExts;
    bool hasHostExt = false;
    bool hasFdExt = false;
    for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; ++i) {
        const char *ext = pCreateInfo->ppEnabledExtensionNames[i];
        if (ext == nullptr || isWsiDeviceExt(ext)) {
            continue;
        }
        if (strcmp(ext, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
            hasHostExt = true;
        } else if (strcmp(ext, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) == 0) {
            hasFdExt = true;
        }
        keepExts.push_back(ext);
    }
    if (supportsFdExt && !hasFdExt && gStageUserptrFd != nullptr) {
        keepExts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
        hasFdExt = true;
    } else if (supportsHostExt && !hasHostExt) {
        keepExts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
        hasHostExt = true;
    }
    filtered.enabledExtensionCount = static_cast<uint32_t>(keepExts.size());
    filtered.ppEnabledExtensionNames = keepExts.empty() ? nullptr : keepExts.data();

    // Prefer a dedicated hardware Async Copy Engine queue family (TRANSFER without GRAPHICS)
    // so 8+ MB VRAM->IOSurface DMA copies execute in parallel with GR0 with zero 3D preemption!
    // Fallback to a secondary queue on the primary family if no transfer-only family exists.
    std::vector<VkDeviceQueueCreateInfo> modQueues;
    std::vector<std::vector<float>> modPrios;
    bool reservedPrivateQueue = false;
    bool reservedTransferOnly = false;
    uint32_t privCopyFam = 0;
    uint32_t privCopyIdx = 0;
    const bool allowAsyncCe = !(getenv("NVK_WSI_ASYNC_CE") && strcmp(getenv("NVK_WSI_ASYNC_CE"), "0") == 0);
    if (pCreateInfo->queueCreateInfoCount > 0 && pCreateInfo->pQueueCreateInfos != nullptr &&
        inst->getQueueFamProps != nullptr) {
        uint32_t qfCnt = 0;
        inst->getQueueFamProps(physicalDevice, &qfCnt, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfCnt);
        if (qfCnt > 0) {
            inst->getQueueFamProps(physicalDevice, &qfCnt, qfs.data());
        }
        modQueues.assign(pCreateInfo->pQueueCreateInfos,
                         pCreateInfo->pQueueCreateInfos + pCreateInfo->queueCreateInfoCount);
        modPrios.resize(modQueues.size());
        for (size_t i = 0; i < modQueues.size(); ++i) {
            const uint32_t reqN = modQueues[i].queueCount;
            if (modQueues[i].pQueuePriorities != nullptr && reqN > 0) {
                modPrios[i].assign(modQueues[i].pQueuePriorities, modQueues[i].pQueuePriorities + reqN);
            } else {
                modPrios[i].assign(reqN, 1.0f);
            }
            modQueues[i].pQueuePriorities = modPrios[i].data();
        }

        // Pass 1: Dedicated TRANSFER-only queue family (hardware Async Copy Engine)
        if (allowAsyncCe) {
            for (uint32_t f = 0; f < qfCnt && !reservedPrivateQueue; ++f) {
                const VkQueueFlags qf = qfs[f].queueFlags;
                if ((qf & VK_QUEUE_TRANSFER_BIT) != 0 && (qf & VK_QUEUE_GRAPHICS_BIT) == 0 &&
                    qfs[f].queueCount >= 1U) {
                    int existingIdx = -1;
                    for (size_t i = 0; i < modQueues.size(); ++i) {
                        if (modQueues[i].queueFamilyIndex == f) {
                            existingIdx = static_cast<int>(i);
                            break;
                        }
                    }
                    if (existingIdx >= 0) {
                        if (modQueues[existingIdx].queueCount < qfs[f].queueCount) {
                            privCopyFam = f;
                            privCopyIdx = modQueues[existingIdx].queueCount;
                            modPrios[existingIdx].push_back(0.5f);
                            modQueues[existingIdx].queueCount += 1U;
                            modQueues[existingIdx].pQueuePriorities = modPrios[existingIdx].data();
                            reservedPrivateQueue = true;
                            reservedTransferOnly = true;
                        }
                    } else {
                        privCopyFam = f;
                        privCopyIdx = 0;
                        modPrios.emplace_back(1, 0.5f);
                        VkDeviceQueueCreateInfo qci {};
                        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
                        qci.queueFamilyIndex = f;
                        qci.queueCount = 1;
                        qci.pQueuePriorities = modPrios.back().data();
                        modQueues.push_back(qci);
                        // Refresh pointers in case modPrios reallocated
                        for (size_t i = 0; i < modQueues.size(); ++i) {
                            modQueues[i].pQueuePriorities = modPrios[i].data();
                        }
                        reservedPrivateQueue = true;
                        reservedTransferOnly = true;
                    }
                }
            }
        }

        // Pass 2: Fallback secondary queue on an app-requested graphics/transfer family
        for (size_t i = 0; i < modQueues.size() && !reservedPrivateQueue; ++i) {
            const uint32_t fam = modQueues[i].queueFamilyIndex;
            const uint32_t reqN = modQueues[i].queueCount;
            if (fam < qfCnt &&
                (qfs[fam].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_TRANSFER_BIT)) != 0 &&
                reqN < qfs[fam].queueCount) {
                privCopyFam = fam;
                privCopyIdx = reqN;
                modPrios[i].push_back(0.5f);
                modQueues[i].queueCount = reqN + 1U;
                modQueues[i].pQueuePriorities = modPrios[i].data();
                reservedPrivateQueue = true;
            }
        }
        if (reservedPrivateQueue) {
            filtered.queueCreateInfoCount = static_cast<uint32_t>(modQueues.size());
            filtered.pQueueCreateInfos = modQueues.data();
        }
    }

    // Safely request Vulkan 1.2 timelineSemaphore feature so WSI can track render completion
    // on the app's own QueueSubmit (zero extra dummy QueueSubmit on Acquire & Present, GPU-to-GPU copy sync).
    VkPhysicalDeviceProperties preProps {};
    if (inst->getPhysProps) {
        inst->getPhysProps(physicalDevice, &preProps);
    }
    const bool allowTimeline =
        (preProps.apiVersion >= VK_API_VERSION_1_2) &&
        !(getenv("NVK_WSI_TIMELINE") && strcmp(getenv("NVK_WSI_TIMELINE"), "0") == 0);
    VkPhysicalDeviceTimelineSemaphoreFeatures injectedTimelineFeat {};
    bool timelineRequested = false;
    bool timelineInjected = false;
    if (allowTimeline) {
        bool hasVk12 = false;
        bool hasTsFeat = false;
        bool alreadyEnabled = false;
        const auto *cur = reinterpret_cast<const VkBaseInStructure *>(filtered.pNext);
        while (cur != nullptr) {
            if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
                hasVk12 = true;
                alreadyEnabled = (reinterpret_cast<const VkPhysicalDeviceVulkan12Features *>(cur)->timelineSemaphore == VK_TRUE);
            } else if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES) {
                hasTsFeat = true;
                alreadyEnabled = (reinterpret_cast<const VkPhysicalDeviceTimelineSemaphoreFeatures *>(cur)->timelineSemaphore == VK_TRUE);
            }
            cur = cur->pNext;
        }
        if (alreadyEnabled) {
            timelineRequested = true;
        } else if (!hasVk12 && !hasTsFeat) {
            injectedTimelineFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
            injectedTimelineFeat.pNext = const_cast<void *>(filtered.pNext);
            injectedTimelineFeat.timelineSemaphore = VK_TRUE;
            filtered.pNext = &injectedTimelineFeat;
            timelineRequested = true;
            timelineInjected = true;
        }
    }

    VkResult rc = inst->createDevice(physicalDevice, &filtered, pAllocator, pDevice);
    if (rc != VK_SUCCESS && timelineInjected) {
        timelineInjected = false;
        timelineRequested = false;
        filtered.pNext = pCreateInfo->pNext;
        rc = inst->createDevice(physicalDevice, &filtered, pAllocator, pDevice);
    }
    if (rc != VK_SUCCESS && reservedPrivateQueue) {
        // Fallback: retry without private copy queue
        reservedPrivateQueue = false;
        filtered.queueCreateInfoCount = pCreateInfo->queueCreateInfoCount;
        filtered.pQueueCreateInfos = pCreateInfo->pQueueCreateInfos;
        rc = inst->createDevice(physicalDevice, &filtered, pAllocator, pDevice);
    }
    if (rc != VK_SUCCESS) {
        return rc;
    }

    auto *dev = new DeviceState();
    dev->device = *pDevice;
    dev->physDev = physicalDevice;
    dev->inst = inst;
    dev->gdpa = inst->getDeviceProcAddr;
    dev->hasExternalHostMem = hasHostExt || (hasFdExt && gStageUserptrFd != nullptr);
    if (const char *hud = getenv("NVK_HUD")) {
        dev->hudEnabled = (hud[0] != '\0' && strcmp(hud, "0") != 0);
    } else if (const char *whud = getenv("WINE_NVK_HUD")) {
        dev->hudEnabled = (whud[0] != '\0' && strcmp(whud, "0") != 0);
    }
    if (const char *pmode = getenv("NVK_WSI_PRESENT_MODE")) {
        dev->forceMetalCommit = (strcmp(pmode, "metal") == 0);
    }

    if (inst->getPhysProps) {
        inst->getPhysProps(physicalDevice, &dev->physProps);
    }
    if (inst->getPhysMemProps) {
        inst->getPhysMemProps(physicalDevice, &dev->memProps);
    }

    dev->mtlDevice = findNvDriverMetalDevice(dev->physProps.vendorID, dev->physProps.deviceID);
    if (dev->mtlDevice != nil && dev->forceMetalCommit) {
        dev->mtlQueue = [dev->mtlDevice newCommandQueue];
    }

    auto loadDev = [dev](const char *name) -> PFN_vkVoidFunction {
        return dev->gdpa ? dev->gdpa(dev->device, name) : nullptr;
    };
    dev->destroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(loadDev("vkDestroyDevice"));
    dev->deviceWaitIdle = reinterpret_cast<PFN_vkDeviceWaitIdle>(loadDev("vkDeviceWaitIdle"));
    dev->getDeviceQueue = reinterpret_cast<PFN_vkGetDeviceQueue>(loadDev("vkGetDeviceQueue"));
    dev->getDeviceQueue2 = reinterpret_cast<PFN_vkGetDeviceQueue2>(loadDev("vkGetDeviceQueue2"));
    dev->createImage = reinterpret_cast<PFN_vkCreateImage>(loadDev("vkCreateImage"));
    dev->destroyImage = reinterpret_cast<PFN_vkDestroyImage>(loadDev("vkDestroyImage"));
    dev->getImageMemReq = reinterpret_cast<PFN_vkGetImageMemoryRequirements>(loadDev("vkGetImageMemoryRequirements"));
    dev->bindImageMem = reinterpret_cast<PFN_vkBindImageMemory>(loadDev("vkBindImageMemory"));
    dev->createBuffer = reinterpret_cast<PFN_vkCreateBuffer>(loadDev("vkCreateBuffer"));
    dev->destroyBuffer = reinterpret_cast<PFN_vkDestroyBuffer>(loadDev("vkDestroyBuffer"));
    dev->getBufMemReq = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(loadDev("vkGetBufferMemoryRequirements"));
    dev->bindBufMem = reinterpret_cast<PFN_vkBindBufferMemory>(loadDev("vkBindBufferMemory"));
    dev->allocMem = reinterpret_cast<PFN_vkAllocateMemory>(loadDev("vkAllocateMemory"));
    dev->freeMem = reinterpret_cast<PFN_vkFreeMemory>(loadDev("vkFreeMemory"));
    dev->mapMem = reinterpret_cast<PFN_vkMapMemory>(loadDev("vkMapMemory"));
    dev->unmapMem = reinterpret_cast<PFN_vkUnmapMemory>(loadDev("vkUnmapMemory"));
    dev->createCmdPool = reinterpret_cast<PFN_vkCreateCommandPool>(loadDev("vkCreateCommandPool"));
    dev->destroyCmdPool = reinterpret_cast<PFN_vkDestroyCommandPool>(loadDev("vkDestroyCommandPool"));
    dev->allocCmdBufs = reinterpret_cast<PFN_vkAllocateCommandBuffers>(loadDev("vkAllocateCommandBuffers"));
    dev->freeCmdBufs = reinterpret_cast<PFN_vkFreeCommandBuffers>(loadDev("vkFreeCommandBuffers"));
    dev->resetCmdBuf = reinterpret_cast<PFN_vkResetCommandBuffer>(loadDev("vkResetCommandBuffer"));
    dev->beginCmdBuf = reinterpret_cast<PFN_vkBeginCommandBuffer>(loadDev("vkBeginCommandBuffer"));
    dev->endCmdBuf = reinterpret_cast<PFN_vkEndCommandBuffer>(loadDev("vkEndCommandBuffer"));
    dev->cmdBarrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(loadDev("vkCmdPipelineBarrier"));
    dev->cmdCopyImgToBuf = reinterpret_cast<PFN_vkCmdCopyImageToBuffer>(loadDev("vkCmdCopyImageToBuffer"));
    dev->createFence = reinterpret_cast<PFN_vkCreateFence>(loadDev("vkCreateFence"));
    dev->destroyFence = reinterpret_cast<PFN_vkDestroyFence>(loadDev("vkDestroyFence"));
    dev->waitForFences = reinterpret_cast<PFN_vkWaitForFences>(loadDev("vkWaitForFences"));
    dev->resetFences = reinterpret_cast<PFN_vkResetFences>(loadDev("vkResetFences"));
    dev->getFenceStatus = reinterpret_cast<PFN_vkGetFenceStatus>(loadDev("vkGetFenceStatus"));
    dev->createSemaphore = reinterpret_cast<PFN_vkCreateSemaphore>(loadDev("vkCreateSemaphore"));
    dev->destroySemaphore = reinterpret_cast<PFN_vkDestroySemaphore>(loadDev("vkDestroySemaphore"));
    dev->getSemCounterVal = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(loadDev("vkGetSemaphoreCounterValue"));
    if (dev->getSemCounterVal == nullptr) {
        dev->getSemCounterVal = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(loadDev("vkGetSemaphoreCounterValueKHR"));
    }
    dev->waitSemaphores = reinterpret_cast<PFN_vkWaitSemaphores>(loadDev("vkWaitSemaphores"));
    if (dev->waitSemaphores == nullptr) {
        dev->waitSemaphores = reinterpret_cast<PFN_vkWaitSemaphores>(loadDev("vkWaitSemaphoresKHR"));
    }
    dev->queueSubmit = reinterpret_cast<PFN_vkQueueSubmit>(loadDev("vkQueueSubmit"));
    dev->queueSubmit2 = reinterpret_cast<PFN_vkQueueSubmit2>(loadDev("vkQueueSubmit2"));
    if (dev->queueSubmit2 == nullptr) {
        dev->queueSubmit2 = reinterpret_cast<PFN_vkQueueSubmit2>(loadDev("vkQueueSubmit2KHR"));
    }
    dev->queueBindSparse = reinterpret_cast<PFN_vkQueueBindSparse>(loadDev("vkQueueBindSparse"));
    dev->queueWaitIdle = reinterpret_cast<PFN_vkQueueWaitIdle>(loadDev("vkQueueWaitIdle"));
    dev->getMemHostPtrProps = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
        loadDev("vkGetMemoryHostPointerPropertiesEXT"));

    if (pCreateInfo->queueCreateInfoCount > 0 && pCreateInfo->pQueueCreateInfos != nullptr) {
        dev->presentQueueFamily = pCreateInfo->pQueueCreateInfos[0].queueFamilyIndex;
        if (dev->getDeviceQueue) {
            dev->getDeviceQueue(dev->device, dev->presentQueueFamily, 0, &dev->presentQueue);
        }
    }
    if (reservedPrivateQueue && dev->getDeviceQueue) {
        dev->copyQueueFamily = privCopyFam;
        dev->getDeviceQueue(dev->device, privCopyFam, privCopyIdx, &dev->copyQueue);
        dev->hasPrivateCopyQueue = (dev->copyQueue != VK_NULL_HANDLE);
        dev->copyQueueIsTransferOnly = dev->hasPrivateCopyQueue && reservedTransferOnly;
    }
    if (!dev->hasPrivateCopyQueue) {
        dev->copyQueueFamily = dev->presentQueueFamily;
        dev->copyQueue = dev->presentQueue;
    }

    if (timelineRequested && dev->createSemaphore && dev->destroySemaphore &&
        dev->getSemCounterVal && dev->waitSemaphores) {
        VkSemaphoreTypeCreateInfo stci {};
        stci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        stci.initialValue = 0;
        VkSemaphoreCreateInfo sci {};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &stci;
        if (dev->createSemaphore(dev->device, &sci, nullptr, &dev->renderTimelineSem) == VK_SUCCESS &&
            dev->renderTimelineSem != VK_NULL_HANDLE) {
            dev->hasTimeline = true;
        }
    }

    {
        std::lock_guard<std::mutex> lock(gStateLock);
        gDevices[dev->device] = dev;
        gFastDevPtr.store(dev, std::memory_order_release);
        gFastDevHandle.store(dev->device, std::memory_order_release);
        if (dev->presentQueue != VK_NULL_HANDLE) {
            gQueueInfo[dev->presentQueue] = {dev, dev->presentQueueFamily};
            gFastQueueDevPtr.store(dev, std::memory_order_release);
            gFastQueueFam.store(dev->presentQueueFamily, std::memory_order_release);
            gFastQueueHandle.store(dev->presentQueue, std::memory_order_release);
        }
    }

    fprintf(stderr,
            "NVK-NVDriver WSI: GPU=%s (0x%04x:0x%04x) Metal=%s hostDMA=%s copyQueue=%s timeline=%s\n",
            dev->physProps.deviceName,
            dev->physProps.vendorID,
            dev->physProps.deviceID,
            dev->mtlDevice ? dev->mtlDevice.name.UTF8String : "none",
            (dev->hasExternalHostMem && (gStageUserptrFd != nullptr || dev->getMemHostPtrProps != nullptr)) ? "IOSurface-zero-CPU-copy" : "staging",
            dev->hasPrivateCopyQueue ? (dev->copyQueueIsTransferOnly ? "async-ce" : "private") : "shared",
            dev->hasTimeline ? "on" : "off");
    return VK_SUCCESS;
}

static void flushDeferredConsumeOnQueue(DeviceState *dev, VkQueue queue, VkSemaphore matchOnlySem = VK_NULL_HANDLE) {
    if (dev == nullptr || dev->deferredConsumeCount.load(std::memory_order_acquire) == 0 ||
        dev->queueSubmit == nullptr || queue == VK_NULL_HANDLE) {
        return;
    }
    VkSemaphore toConsume[32];
    VkPipelineStageFlags stages[32];
    uint32_t count = 0;
    {
        std::lock_guard<std::mutex> slk(dev->semLock);
        uint32_t out = 0;
        for (uint32_t i = 0; i < dev->deferredConsumeLen; ++i) {
            const auto &r = dev->deferredConsume[i];
            const bool take = (r.queue == queue) && (matchOnlySem == VK_NULL_HANDLE || r.sem == matchOnlySem);
            if (take && count < 32U) {
                toConsume[count] = r.sem;
                stages[count] = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
                ++count;
            } else {
                dev->deferredConsume[out++] = r;
            }
        }
        dev->deferredConsumeLen = out;
        dev->deferredConsumeCount.store(out, std::memory_order_release);
    }
    if (count > 0) {
        VkSubmitInfo si {};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.waitSemaphoreCount = count;
        si.pWaitSemaphores = toConsume;
        si.pWaitDstStageMask = stages;
        if (dev->hasPrivateCopyQueue) {
            dev->queueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        } else {
            std::lock_guard<std::mutex> qlk(dev->presentLock);
            dev->queueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        }
    }
}

static void addVirtualAcquireSem(DeviceState *dev, VkSemaphore sem) {
    if (dev == nullptr || sem == VK_NULL_HANDLE) return;
    std::lock_guard<std::mutex> slk(dev->semLock);
    for (uint32_t i = 0; i < dev->virtAcqLen; ++i) {
        if (dev->virtAcqSems[i] == sem) return;
    }
    if (dev->virtAcqLen < dev->virtAcqSems.size()) {
        dev->virtAcqSems[dev->virtAcqLen++] = sem;
        dev->virtAcqCount.store(dev->virtAcqLen, std::memory_order_release);
    }
}

static bool consumeVirtualAcquireSemLocked(DeviceState *dev, VkSemaphore sem) {
    for (uint32_t i = 0; i < dev->virtAcqLen; ++i) {
        if (dev->virtAcqSems[i] == sem) {
            dev->virtAcqSems[i] = dev->virtAcqSems[--dev->virtAcqLen];
            dev->virtAcqCount.store(dev->virtAcqLen, std::memory_order_release);
            return true;
        }
    }
    return false;
}

static void recordSignaledSems(DeviceState *dev, VkQueue queue, uint64_t val,
                               const VkSemaphore *sems, uint32_t count) {
    if (dev == nullptr || sems == nullptr || count == 0) return;
    std::lock_guard<std::mutex> slk(dev->semLock);
    for (uint32_t k = 0; k < count; ++k) {
        VkSemaphore s = sems[k];
        if (s == VK_NULL_HANDLE || s == dev->renderTimelineSem) continue;
        bool updated = false;
        for (uint32_t i = 0; i < dev->semSignalLen; ++i) {
            if (dev->semSignals[i].sem == s) {
                dev->semSignals[i].queue = queue;
                dev->semSignals[i].val = val;
                updated = true;
                break;
            }
        }
        if (!updated) {
            if (dev->semSignalLen < dev->semSignals.size()) {
                dev->semSignals[dev->semSignalLen++] = {s, queue, val};
            } else {
                // Overwrite oldest entry
                uint32_t oldestIdx = 0;
                for (uint32_t i = 1; i < dev->semSignalLen; ++i) {
                    if (dev->semSignals[i].val < dev->semSignals[oldestIdx].val) oldestIdx = i;
                }
                dev->semSignals[oldestIdx] = {s, queue, val};
            }
        }
    }
}

static VKAPI_ATTR void VKAPI_CALL bridge_DestroySemaphore(
    VkDevice device, VkSemaphore semaphore, const VkAllocationCallbacks *pAllocator) {
    DeviceState *dev = findDev(device);
    if (dev == nullptr) return;
    if (semaphore != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> slk(dev->semLock);
        consumeVirtualAcquireSemLocked(dev, semaphore);
        uint32_t outS = 0;
        for (uint32_t i = 0; i < dev->semSignalLen; ++i) {
            if (dev->semSignals[i].sem != semaphore) dev->semSignals[outS++] = dev->semSignals[i];
        }
        dev->semSignalLen = outS;
        uint32_t outD = 0;
        for (uint32_t i = 0; i < dev->deferredConsumeLen; ++i) {
            if (dev->deferredConsume[i].sem != semaphore) dev->deferredConsume[outD++] = dev->deferredConsume[i];
        }
        dev->deferredConsumeLen = outD;
        dev->deferredConsumeCount.store(outD, std::memory_order_release);
    }
    if (dev->destroySemaphore) {
        dev->destroySemaphore(device, semaphore, pAllocator);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_DeviceWaitIdle(VkDevice device) {
    DeviceState *dev = findDev(device);
    if (dev == nullptr || dev->deviceWaitIdle == nullptr) {
        return VK_ERROR_DEVICE_LOST;
    }
    if (dev->presentQueue != VK_NULL_HANDLE) {
        flushDeferredConsumeOnQueue(dev, dev->presentQueue);
    }
    return dev->deviceWaitIdle(device);
}

static VKAPI_ATTR void VKAPI_CALL bridge_DestroyDevice(
    VkDevice device, const VkAllocationCallbacks *pAllocator) {
    if (device == VK_NULL_HANDLE) {
        return;
    }
    DeviceState *dev = nullptr;
    {
        std::lock_guard<std::mutex> lock(gStateLock);
        auto it = gDevices.find(device);
        if (it != gDevices.end()) {
            dev = it->second;
            gDevices.erase(it);
        }
        if (gFastDevHandle.load(std::memory_order_acquire) == device) {
            gFastDevHandle.store(VK_NULL_HANDLE, std::memory_order_release);
            gFastDevPtr.store(nullptr, std::memory_order_release);
        }
        if (gFastQueueDevPtr.load(std::memory_order_acquire) == dev) {
            gFastQueueHandle.store(VK_NULL_HANDLE, std::memory_order_release);
            gFastQueueDevPtr.store(nullptr, std::memory_order_release);
        }
        for (auto qit = gQueueInfo.begin(); qit != gQueueInfo.end();) {
            if (qit->second.first == dev) {
                qit = gQueueInfo.erase(qit);
            } else {
                ++qit;
            }
        }
    }
    if (dev != nullptr) {
        if (dev->presentQueue != VK_NULL_HANDLE) {
            flushDeferredConsumeOnQueue(dev, dev->presentQueue);
        }
        if (dev->renderTimelineSem != VK_NULL_HANDLE && dev->destroySemaphore != nullptr) {
            dev->destroySemaphore(device, dev->renderTimelineSem, nullptr);
            dev->renderTimelineSem = VK_NULL_HANDLE;
        }
        if (dev->destroyDevice) {
            dev->destroyDevice(device, pAllocator);
        }
        @autoreleasepool {
            dev->mtlQueue = nil;
            dev->mtlDevice = nil;
        }
        delete dev;
    }
}

static VKAPI_ATTR void VKAPI_CALL bridge_GetDeviceQueue(
    VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex, VkQueue *pQueue) {
    DeviceState *dev = findDev(device);
    if (dev == nullptr || dev->getDeviceQueue == nullptr) {
        return;
    }
    dev->getDeviceQueue(device, queueFamilyIndex, queueIndex, pQueue);
    if (pQueue != nullptr && *pQueue != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(gStateLock);
        gQueueInfo[*pQueue] = {dev, queueFamilyIndex};
        if (dev->presentQueue == VK_NULL_HANDLE) {
            dev->presentQueue = *pQueue;
            dev->presentQueueFamily = queueFamilyIndex;
        }
    }
}

static VKAPI_ATTR void VKAPI_CALL bridge_GetDeviceQueue2(
    VkDevice device, const VkDeviceQueueInfo2 *pQueueInfo, VkQueue *pQueue) {
    DeviceState *dev = findDev(device);
    if (dev == nullptr || dev->getDeviceQueue2 == nullptr || pQueueInfo == nullptr) {
        return;
    }
    dev->getDeviceQueue2(device, pQueueInfo, pQueue);
    if (pQueue != nullptr && *pQueue != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(gStateLock);
        gQueueInfo[*pQueue] = {dev, pQueueInfo->queueFamilyIndex};
        if (dev->presentQueue == VK_NULL_HANDLE) {
            dev->presentQueue = *pQueue;
            dev->presentQueueFamily = pQueueInfo->queueFamilyIndex;
        }
    }
}

// Optimized QueueSubmit:
//   1. Strips virtually-signaled acquire semaphores (eliminates dummy Acquire vkQueueSubmit!).
//   2. On presentQueue when timeline tracking is active, piggybacks renderTimelineSem signal
//      AND consumes already-completed deferred present-wait semaphores at zero GPU stall cost!
static VKAPI_ATTR VkResult VKAPI_CALL bridge_QueueSubmit(
    VkQueue queue, uint32_t submitCount, const VkSubmitInfo *pSubmits, VkFence fence) {
    DeviceState *dev = nullptr;
    if (!findQueue(queue, &dev, nullptr) || dev == nullptr || dev->queueSubmit == nullptr) {
        return VK_ERROR_DEVICE_LOST;
    }

    const bool hasSwapchain = (dev->activeSwapchainCount.load(std::memory_order_acquire) > 0);
    if (!hasSwapchain) {
        if (dev->hasPrivateCopyQueue) {
            return dev->queueSubmit(queue, submitCount, pSubmits, fence);
        }
        std::lock_guard<std::mutex> lk(dev->presentLock);
        return dev->queueSubmit(queue, submitCount, pSubmits, fence);
    }

    const bool hasVirt = (dev->virtAcqCount.load(std::memory_order_acquire) > 0);
    bool anySignalSem = false;
    if (dev->hasTimeline && queue == dev->presentQueue && submitCount > 0 && pSubmits != nullptr) {
        for (uint32_t s = 0; s < submitCount; ++s) {
            if (pSubmits[s].signalSemaphoreCount > 0 && pSubmits[s].pSignalSemaphores != nullptr) {
                anySignalSem = true;
                break;
            }
        }
    }
    const bool trackTimeline = anySignalSem;
    const bool hasDeferred = (trackTimeline && dev->deferredConsumeCount.load(std::memory_order_acquire) > 0);

    if (!hasVirt && !trackTimeline) {
        if (dev->hasPrivateCopyQueue) {
            return dev->queueSubmit(queue, submitCount, pSubmits, fence);
        }
        std::lock_guard<std::mutex> lk(dev->presentLock);
        return dev->queueSubmit(queue, submitCount, pSubmits, fence);
    }

    // Check if any pending deferred semaphore is being re-signaled in this submit (must consume first).
    VkSemaphore readyDeferred[32];
    uint32_t readyDeferredCount = 0;
    if (hasDeferred && dev->hasTimeline) {
        uint64_t completedVal = 0;
        if (dev->getSemCounterVal(dev->device, dev->renderTimelineSem, &completedVal) != VK_SUCCESS) {
            completedVal = 0;
        }
        bool needPreFlush = false;
        {
            std::lock_guard<std::mutex> slk(dev->semLock);
            for (uint32_t s = 0; s < submitCount && !needPreFlush; ++s) {
                for (uint32_t k = 0; k < pSubmits[s].signalSemaphoreCount; ++k) {
                    VkSemaphore sig = pSubmits[s].pSignalSemaphores[k];
                    for (uint32_t d = 0; d < dev->deferredConsumeLen; ++d) {
                        if (dev->deferredConsume[d].sem == sig) {
                            needPreFlush = true;
                            break;
                        }
                    }
                    if (needPreFlush) break;
                }
            }
            if (!needPreFlush) {
                uint32_t out = 0;
                for (uint32_t d = 0; d < dev->deferredConsumeLen; ++d) {
                    const auto &rec = dev->deferredConsume[d];
                    if (rec.queue == queue && rec.val <= completedVal && readyDeferredCount < 32U) {
                        readyDeferred[readyDeferredCount++] = rec.sem;
                    } else {
                        dev->deferredConsume[out++] = rec;
                    }
                }
                dev->deferredConsumeLen = out;
                dev->deferredConsumeCount.store(out, std::memory_order_release);
            }
        }
        if (needPreFlush) {
            flushDeferredConsumeOnQueue(dev, queue);
        }
    }

    // Fast stack buffers for common submitCount <= 4 (zero heap allocs on hot render loop!).
    VkSubmitInfo stackSubmits[4];
    std::vector<VkSubmitInfo> heapSubmits;
    VkSubmitInfo *modSubmits = (submitCount <= 4U) ? stackSubmits : (heapSubmits.resize(submitCount), heapSubmits.data());
    memcpy(modSubmits, pSubmits, submitCount * sizeof(VkSubmitInfo));

    std::vector<std::vector<VkSemaphore>> waitSemBufs;
    std::vector<std::vector<VkPipelineStageFlags>> waitStageBufs;
    std::vector<std::vector<uint64_t>> waitValBufs;
    std::vector<VkTimelineSemaphoreSubmitInfo> tlInfos;
    // Stack storage for single-submit common case (0 heap allocs when submitCount == 1!)
    VkSemaphore stackWaitSems[36];
    VkPipelineStageFlags stackWaitStages[36];
    uint64_t stackWaitVals[36];
    VkSemaphore stackSigSems[16];
    uint64_t stackSigVals[16];
    VkTimelineSemaphoreSubmitInfo stackTlInfo {};

    bool usedStackWait = false;
    bool usedStackTl = false;

    auto findTlInfo = [](const void *pNext) -> const VkTimelineSemaphoreSubmitInfo * {
        const auto *cur = reinterpret_cast<const VkBaseInStructure *>(pNext);
        while (cur != nullptr) {
            if (cur->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                return reinterpret_cast<const VkTimelineSemaphoreSubmitInfo *>(cur);
            }
            cur = cur->pNext;
        }
        return nullptr;
    };

    // Strip virtual acquire semaphores + attach readyDeferred onto submit 0.
    for (uint32_t s = 0; s < submitCount; ++s) {
        const uint32_t origWaitN = modSubmits[s].waitSemaphoreCount;
        const bool attachDef = (s == 0 && readyDeferredCount > 0);
        bool anyVirt = false;
        if (hasVirt && origWaitN > 0 && modSubmits[s].pWaitSemaphores != nullptr) {
            std::lock_guard<std::mutex> slk(dev->semLock);
            for (uint32_t i = 0; i < origWaitN; ++i) {
                VkSemaphore ws = modSubmits[s].pWaitSemaphores[i];
                for (uint32_t v = 0; v < dev->virtAcqLen; ++v) {
                    if (dev->virtAcqSems[v] == ws) {
                        anyVirt = true;
                        break;
                    }
                }
                if (anyVirt) break;
            }
        }
        if (!anyVirt && !attachDef) continue;

        const VkTimelineSemaphoreSubmitInfo *origTl = findTlInfo(modSubmits[s].pNext);
        const bool isOnlySubmit = (submitCount == 1U) && (origWaitN + readyDeferredCount <= 36U);
        VkSemaphore *wSems = nullptr;
        VkPipelineStageFlags *wStages = nullptr;
        uint64_t *wVals = nullptr;
        if (isOnlySubmit && !usedStackWait) {
            usedStackWait = true;
            wSems = stackWaitSems;
            wStages = stackWaitStages;
            wVals = stackWaitVals;
        } else {
            waitSemBufs.emplace_back(origWaitN + (attachDef ? readyDeferredCount : 0U));
            waitStageBufs.emplace_back(origWaitN + (attachDef ? readyDeferredCount : 0U));
            wSems = waitSemBufs.back().data();
            wStages = waitStageBufs.back().data();
            if (origTl != nullptr) {
                waitValBufs.emplace_back(origWaitN + (attachDef ? readyDeferredCount : 0U));
                wVals = waitValBufs.back().data();
            }
        }

        uint32_t outW = 0;
        if (origWaitN > 0 && modSubmits[s].pWaitSemaphores != nullptr) {
            std::lock_guard<std::mutex> slk(dev->semLock);
            for (uint32_t i = 0; i < origWaitN; ++i) {
                VkSemaphore ws = modSubmits[s].pWaitSemaphores[i];
                if (anyVirt && consumeVirtualAcquireSemLocked(dev, ws)) {
                    continue;
                }
                wSems[outW] = ws;
                wStages[outW] = modSubmits[s].pWaitDstStageMask ? modSubmits[s].pWaitDstStageMask[i] : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                if (wVals != nullptr && origTl != nullptr) {
                    wVals[outW] = (i < origTl->waitSemaphoreValueCount && origTl->pWaitSemaphoreValues) ? origTl->pWaitSemaphoreValues[i] : 0ULL;
                }
                ++outW;
            }
        }
        if (attachDef) {
            for (uint32_t d = 0; d < readyDeferredCount; ++d) {
                wSems[outW] = readyDeferred[d];
                wStages[outW] = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
                if (wVals != nullptr) wVals[outW] = 0ULL;
                ++outW;
            }
        }
        modSubmits[s].waitSemaphoreCount = outW;
        modSubmits[s].pWaitSemaphores = (outW > 0) ? wSems : nullptr;
        modSubmits[s].pWaitDstStageMask = (outW > 0) ? wStages : nullptr;

        if (origTl != nullptr && (s != submitCount - 1 || !trackTimeline)) {
            VkTimelineSemaphoreSubmitInfo patched = *origTl;
            patched.pNext = origTl->pNext;
            patched.waitSemaphoreValueCount = outW;
            patched.pWaitSemaphoreValues = (outW > 0) ? wVals : nullptr;
            if (isOnlySubmit && !usedStackTl) {
                usedStackTl = true;
                stackTlInfo = patched;
                if (modSubmits[s].pNext == origTl) modSubmits[s].pNext = &stackTlInfo;
            } else {
                tlInfos.push_back(patched);
                if (modSubmits[s].pNext == origTl) modSubmits[s].pNext = &tlInfos.back();
            }
        }
    }

    // Piggyback renderTimelineSem signal onto the last submit if safe (caller doesn't have nested non-head TimelineSubmitInfo).
    uint64_t newSeq = 0;
    bool piggybackedTimeline = false;
    std::vector<VkSemaphore> heapSigSems;
    std::vector<uint64_t> heapSigVals;
    if (trackTimeline) {
        VkSubmitInfo &last = modSubmits[submitCount - 1U];
        const VkTimelineSemaphoreSubmitInfo *origTl = findTlInfo(last.pNext);
        // Only patch pNext if there is no TimelineSubmitInfo OR it's directly at head of pNext
        if (origTl == nullptr || last.pNext == origTl) {
            newSeq = dev->renderTimelineSeq.fetch_add(1, std::memory_order_acq_rel) + 1ULL;
            const uint32_t origSigN = last.signalSemaphoreCount;
            const uint32_t newSigN = origSigN + 1U;
            VkSemaphore *sigPtr = nullptr;
            uint64_t *sigValPtr = nullptr;
            if (newSigN <= 16U) {
                sigPtr = stackSigSems;
                sigValPtr = stackSigVals;
            } else {
                heapSigSems.resize(newSigN);
                heapSigVals.resize(newSigN);
                sigPtr = heapSigSems.data();
                sigValPtr = heapSigVals.data();
            }
            for (uint32_t i = 0; i < origSigN; ++i) {
                sigPtr[i] = last.pSignalSemaphores[i];
                sigValPtr[i] = (origTl && i < origTl->signalSemaphoreValueCount && origTl->pSignalSemaphoreValues)
                    ? origTl->pSignalSemaphoreValues[i] : 0ULL;
            }
            sigPtr[origSigN] = dev->renderTimelineSem;
            sigValPtr[origSigN] = newSeq;

            stackTlInfo.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
            if (origTl != nullptr) {
                stackTlInfo.pNext = origTl->pNext;
                if (last.waitSemaphoreCount > 0 && usedStackWait && submitCount == 1U) {
                    stackTlInfo.waitSemaphoreValueCount = last.waitSemaphoreCount;
                    stackTlInfo.pWaitSemaphoreValues = stackWaitVals;
                } else {
                    stackTlInfo.waitSemaphoreValueCount = origTl->waitSemaphoreValueCount;
                    stackTlInfo.pWaitSemaphoreValues = origTl->pWaitSemaphoreValues;
                }
            } else {
                stackTlInfo.pNext = last.pNext;
                stackTlInfo.waitSemaphoreValueCount = 0;
                stackTlInfo.pWaitSemaphoreValues = nullptr;
            }
            stackTlInfo.signalSemaphoreValueCount = newSigN;
            stackTlInfo.pSignalSemaphoreValues = sigValPtr;

            last.signalSemaphoreCount = newSigN;
            last.pSignalSemaphores = sigPtr;
            last.pNext = &stackTlInfo;
            piggybackedTimeline = true;
        }
    }

    VkResult rc = VK_SUCCESS;
    if (dev->hasPrivateCopyQueue) {
        rc = dev->queueSubmit(queue, submitCount, modSubmits, fence);
    } else {
        std::lock_guard<std::mutex> lk(dev->presentLock);
        rc = dev->queueSubmit(queue, submitCount, modSubmits, fence);
    }

    if (rc == VK_SUCCESS && piggybackedTimeline) {
        for (uint32_t s = 0; s < submitCount; ++s) {
            recordSignaledSems(dev, queue, newSeq, pSubmits[s].pSignalSemaphores, pSubmits[s].signalSemaphoreCount);
        }
    }
    return rc;
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_QueueSubmit2(
    VkQueue queue, uint32_t submitCount, const VkSubmitInfo2 *pSubmits, VkFence fence) {
    DeviceState *dev = nullptr;
    if (!findQueue(queue, &dev, nullptr) || dev == nullptr || dev->queueSubmit2 == nullptr) {
        return VK_ERROR_DEVICE_LOST;
    }

    const bool hasSwapchain = (dev->activeSwapchainCount.load(std::memory_order_acquire) > 0);
    if (!hasSwapchain) {
        if (dev->hasPrivateCopyQueue) {
            return dev->queueSubmit2(queue, submitCount, pSubmits, fence);
        }
        std::lock_guard<std::mutex> lk(dev->presentLock);
        return dev->queueSubmit2(queue, submitCount, pSubmits, fence);
    }

    const bool hasVirt = (dev->virtAcqCount.load(std::memory_order_acquire) > 0);
    bool anySignalSem = false;
    if (dev->hasTimeline && queue == dev->presentQueue && submitCount > 0 && pSubmits != nullptr) {
        for (uint32_t s = 0; s < submitCount; ++s) {
            if (pSubmits[s].signalSemaphoreInfoCount > 0 && pSubmits[s].pSignalSemaphoreInfos != nullptr) {
                anySignalSem = true;
                break;
            }
        }
    }
    const bool trackTimeline = anySignalSem;
    const bool hasDeferred = (trackTimeline && dev->deferredConsumeCount.load(std::memory_order_acquire) > 0);

    if (!hasVirt && !trackTimeline) {
        if (dev->hasPrivateCopyQueue) {
            return dev->queueSubmit2(queue, submitCount, pSubmits, fence);
        }
        std::lock_guard<std::mutex> lk(dev->presentLock);
        return dev->queueSubmit2(queue, submitCount, pSubmits, fence);
    }

    VkSemaphore readyDeferred[32];
    uint32_t readyDeferredCount = 0;
    if (hasDeferred && dev->hasTimeline) {
        uint64_t completedVal = 0;
        if (dev->getSemCounterVal(dev->device, dev->renderTimelineSem, &completedVal) != VK_SUCCESS) {
            completedVal = 0;
        }
        bool needPreFlush = false;
        {
            std::lock_guard<std::mutex> slk(dev->semLock);
            for (uint32_t s = 0; s < submitCount && !needPreFlush; ++s) {
                for (uint32_t k = 0; k < pSubmits[s].signalSemaphoreInfoCount; ++k) {
                    VkSemaphore sig = pSubmits[s].pSignalSemaphoreInfos[k].semaphore;
                    for (uint32_t d = 0; d < dev->deferredConsumeLen; ++d) {
                        if (dev->deferredConsume[d].sem == sig) { needPreFlush = true; break; }
                    }
                    if (needPreFlush) break;
                }
            }
            if (!needPreFlush) {
                uint32_t out = 0;
                for (uint32_t d = 0; d < dev->deferredConsumeLen; ++d) {
                    const auto &rec = dev->deferredConsume[d];
                    if (rec.queue == queue && rec.val <= completedVal && readyDeferredCount < 32U) {
                        readyDeferred[readyDeferredCount++] = rec.sem;
                    } else {
                        dev->deferredConsume[out++] = rec;
                    }
                }
                dev->deferredConsumeLen = out;
                dev->deferredConsumeCount.store(out, std::memory_order_release);
            }
        }
        if (needPreFlush) {
            flushDeferredConsumeOnQueue(dev, queue);
        }
    }

    // Zero-heap-alloc fast path for common submitCount <= 4, waits <= 36, signals <= 16.
    VkSubmitInfo2 stackSubmits[4];
    std::vector<VkSubmitInfo2> heapSubmits;
    VkSubmitInfo2 *modSubmits = (submitCount <= 4U)
        ? stackSubmits
        : (heapSubmits.resize(submitCount), heapSubmits.data());
    memcpy(modSubmits, pSubmits, submitCount * sizeof(VkSubmitInfo2));

    VkSemaphoreSubmitInfo stackWaitBuf[36];
    bool usedStackWait = false;
    std::vector<std::vector<VkSemaphoreSubmitInfo>> heapWaitBufs;

    VkSemaphoreSubmitInfo stackSigBuf[16];
    std::vector<VkSemaphoreSubmitInfo> heapSigBuf;

    for (uint32_t s = 0; s < submitCount; ++s) {
        const uint32_t origW = modSubmits[s].waitSemaphoreInfoCount;
        const bool attachDef = (s == 0 && readyDeferredCount > 0);
        bool anyVirt = false;
        if (hasVirt && origW > 0 && modSubmits[s].pWaitSemaphoreInfos != nullptr) {
            std::lock_guard<std::mutex> slk(dev->semLock);
            for (uint32_t i = 0; i < origW; ++i) {
                VkSemaphore ws = modSubmits[s].pWaitSemaphoreInfos[i].semaphore;
                for (uint32_t v = 0; v < dev->virtAcqLen; ++v) {
                    if (dev->virtAcqSems[v] == ws) { anyVirt = true; break; }
                }
                if (anyVirt) break;
            }
        }
        if (!anyVirt && !attachDef) continue;

        const uint32_t capW = origW + (attachDef ? readyDeferredCount : 0U);
        VkSemaphoreSubmitInfo *dstW = nullptr;
        if (!usedStackWait && capW <= 36U) {
            usedStackWait = true;
            dstW = stackWaitBuf;
        } else {
            heapWaitBufs.emplace_back(capW);
            dstW = heapWaitBufs.back().data();
        }
        uint32_t outW = 0;
        if (origW > 0 && modSubmits[s].pWaitSemaphoreInfos != nullptr) {
            std::lock_guard<std::mutex> slk(dev->semLock);
            for (uint32_t i = 0; i < origW; ++i) {
                if (anyVirt && consumeVirtualAcquireSemLocked(dev, modSubmits[s].pWaitSemaphoreInfos[i].semaphore)) {
                    continue;
                }
                dstW[outW++] = modSubmits[s].pWaitSemaphoreInfos[i];
            }
        }
        if (attachDef) {
            for (uint32_t d = 0; d < readyDeferredCount; ++d) {
                VkSemaphoreSubmitInfo ssi {};
                ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
                ssi.semaphore = readyDeferred[d];
                ssi.stageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                dstW[outW++] = ssi;
            }
        }
        modSubmits[s].waitSemaphoreInfoCount = outW;
        modSubmits[s].pWaitSemaphoreInfos = (outW > 0) ? dstW : nullptr;
    }

    uint64_t newSeq = 0;
    if (trackTimeline) {
        newSeq = dev->renderTimelineSeq.fetch_add(1, std::memory_order_acq_rel) + 1ULL;
        VkSubmitInfo2 &last = modSubmits[submitCount - 1U];
        const uint32_t origSigN = last.signalSemaphoreInfoCount;
        const uint32_t newSigN = origSigN + 1U;
        VkSemaphoreSubmitInfo *dstS = (newSigN <= 16U)
            ? stackSigBuf
            : (heapSigBuf.resize(newSigN), heapSigBuf.data());
        for (uint32_t i = 0; i < origSigN; ++i) {
            dstS[i] = last.pSignalSemaphoreInfos[i];
        }
        VkSemaphoreSubmitInfo tlSig {};
        tlSig.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        tlSig.semaphore = dev->renderTimelineSem;
        tlSig.value = newSeq;
        tlSig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        dstS[origSigN] = tlSig;
        last.signalSemaphoreInfoCount = newSigN;
        last.pSignalSemaphoreInfos = dstS;
    }

    VkResult rc = VK_SUCCESS;
    if (dev->hasPrivateCopyQueue) {
        rc = dev->queueSubmit2(queue, submitCount, modSubmits, fence);
    } else {
        std::lock_guard<std::mutex> lk(dev->presentLock);
        rc = dev->queueSubmit2(queue, submitCount, modSubmits, fence);
    }

    if (rc == VK_SUCCESS && trackTimeline) {
        for (uint32_t s = 0; s < submitCount; ++s) {
            for (uint32_t k = 0; k < pSubmits[s].signalSemaphoreInfoCount; ++k) {
                VkSemaphore sem = pSubmits[s].pSignalSemaphoreInfos[k].semaphore;
                recordSignaledSems(dev, queue, newSeq, &sem, 1);
            }
        }
    }
    return rc;
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_QueueBindSparse(
    VkQueue queue, uint32_t bindInfoCount, const VkBindSparseInfo *pBindInfo, VkFence fence) {
    DeviceState *dev = nullptr;
    if (!findQueue(queue, &dev, nullptr) || dev == nullptr || dev->queueBindSparse == nullptr) {
        return VK_ERROR_DEVICE_LOST;
    }
    if (dev->virtAcqCount.load(std::memory_order_acquire) > 0 && bindInfoCount > 0 && pBindInfo != nullptr) {
        std::vector<VkBindSparseInfo> mod(pBindInfo, pBindInfo + bindInfoCount);
        std::vector<std::vector<VkSemaphore>> wBufs;
        for (uint32_t i = 0; i < bindInfoCount; ++i) {
            if (mod[i].waitSemaphoreCount == 0 || mod[i].pWaitSemaphores == nullptr) continue;
            wBufs.emplace_back();
            auto &wb = wBufs.back();
            std::lock_guard<std::mutex> slk(dev->semLock);
            for (uint32_t j = 0; j < mod[i].waitSemaphoreCount; ++j) {
                if (!consumeVirtualAcquireSemLocked(dev, mod[i].pWaitSemaphores[j])) {
                    wb.push_back(mod[i].pWaitSemaphores[j]);
                }
            }
            mod[i].waitSemaphoreCount = static_cast<uint32_t>(wb.size());
            mod[i].pWaitSemaphores = wb.empty() ? nullptr : wb.data();
        }
        if (dev->hasPrivateCopyQueue) {
            return dev->queueBindSparse(queue, bindInfoCount, mod.data(), fence);
        }
        std::lock_guard<std::mutex> lk(dev->presentLock);
        return dev->queueBindSparse(queue, bindInfoCount, mod.data(), fence);
    }
    if (dev->hasPrivateCopyQueue) {
        return dev->queueBindSparse(queue, bindInfoCount, pBindInfo, fence);
    }
    std::lock_guard<std::mutex> lk(dev->presentLock);
    return dev->queueBindSparse(queue, bindInfoCount, pBindInfo, fence);
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_QueueWaitIdle(VkQueue queue) {
    DeviceState *dev = nullptr;
    if (!findQueue(queue, &dev, nullptr) || dev == nullptr || dev->queueWaitIdle == nullptr) {
        return VK_ERROR_DEVICE_LOST;
    }
    flushDeferredConsumeOnQueue(dev, queue);
    if (dev->hasPrivateCopyQueue) {
        return dev->queueWaitIdle(queue);
    }
    std::lock_guard<std::mutex> lk(dev->presentLock);
    return dev->queueWaitIdle(queue);
}

// ----------------------------------------------------------------------------
// Swapchain helpers
// ----------------------------------------------------------------------------
static void destroyHostCache(SwapchainState *sc) {
    DeviceState *dev = sc->dev;
    for (auto &e : sc->hostCache) {
        if (e.buffer != VK_NULL_HANDLE) {
            dev->destroyBuffer(dev->device, e.buffer, nullptr);
        }
        if (e.memory != VK_NULL_HANDLE) {
            dev->freeMem(dev->device, e.memory, nullptr);
        }
    }
    sc->hostCache.clear();
}

static HostImportEntry *acquireHostImportBuffer(SwapchainState *sc, IOSurfaceRef surf, void *baseAddr, size_t allocSize) {
    DeviceState *dev = sc->dev;
    const bool useDarwinStagedFd = (gStageUserptrFd != nullptr && gUnstageFd != nullptr);
    if (!dev->hasExternalHostMem || (!useDarwinStagedFd && dev->getMemHostPtrProps == nullptr) || baseAddr == nullptr || allocSize == 0) {
        return nullptr;
    }
    if ((reinterpret_cast<uintptr_t>(baseAddr) & 4095ULL) != 0) {
        return nullptr;
    }
    const IOSurfaceID sid = IOSurfaceGetID(surf);
    const size_t alignedSize = (allocSize + 4095ULL) & ~4095ULL;

    for (auto &e : sc->hostCache) {
        if (e.sid == sid && e.baseAddr == baseAddr && e.allocSize >= alignedSize) {
            e.lastUsedSeq = sc->frameSeq;
            return &e;
        }
    }

    // Evict oldest entry if cache is full (only wait on copyFence in mailbox mode so game queue never stalls).
    if (sc->hostCache.size() >= kMaxHostCacheEntries) {
        if (sc->mailboxMode) {
            if (sc->copyFenceSubmitted && sc->copyFence != VK_NULL_HANDLE) {
                dev->waitForFences(dev->device, 1, &sc->copyFence, VK_TRUE, 2000000000ULL);
                sc->copyFenceSubmitted = false;
            }
        } else if (dev->deviceWaitIdle) {
            dev->deviceWaitIdle(dev->device);
        }
        auto oldest = std::min_element(sc->hostCache.begin(), sc->hostCache.end(),
                                       [](const HostImportEntry &a, const HostImportEntry &b) {
                                           return a.lastUsedSeq < b.lastUsedSeq;
                                       });
        if (oldest != sc->hostCache.end()) {
            VkBuffer evictedBuf = oldest->buffer;
            if (!sc->copyCmdCache.empty() && sc->copyCmdPool != VK_NULL_HANDLE) {
                for (auto cit = sc->copyCmdCache.begin(); cit != sc->copyCmdCache.end();) {
                    if (cit->dstBuf == evictedBuf) {
                        if (cit->cmdBuf != VK_NULL_HANDLE && dev->freeCmdBufs != nullptr) {
                            dev->freeCmdBufs(dev->device, sc->copyCmdPool, 1, &cit->cmdBuf);
                        }
                        cit = sc->copyCmdCache.erase(cit);
                    } else {
                        ++cit;
                    }
                }
            }
            if (!sc->fifoCopyCmdCache.empty() && sc->cmdPool != VK_NULL_HANDLE) {
                for (auto cit = sc->fifoCopyCmdCache.begin(); cit != sc->fifoCopyCmdCache.end();) {
                    if (cit->dstBuf == evictedBuf) {
                        if (cit->cmdBuf != VK_NULL_HANDLE && dev->freeCmdBufs != nullptr) {
                            dev->freeCmdBufs(dev->device, sc->cmdPool, 1, &cit->cmdBuf);
                        }
                        cit = sc->fifoCopyCmdCache.erase(cit);
                    } else {
                        ++cit;
                    }
                }
            }
            if (oldest->buffer != VK_NULL_HANDLE) {
                dev->destroyBuffer(dev->device, oldest->buffer, nullptr);
            }
            if (oldest->memory != VK_NULL_HANDLE) {
                dev->freeMem(dev->device, oldest->memory, nullptr);
            }
            sc->hostCache.erase(oldest);
        }
    }

    VkExternalMemoryBufferCreateInfo extBuf {};
    extBuf.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    extBuf.handleTypes = useDarwinStagedFd
                             ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
                             : VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

    VkBufferCreateInfo bci {};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &extBuf;
    bci.size = alignedSize;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buf = VK_NULL_HANDLE;
    if (dev->createBuffer(dev->device, &bci, nullptr, &buf) != VK_SUCCESS) {
        return nullptr;
    }

    VkMemoryRequirements memReq {};
    dev->getBufMemReq(dev->device, buf, &memReq);

    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (useDarwinStagedFd) {
        uint32_t gartBits = 0;
        for (uint32_t t = 0; t < dev->memProps.memoryTypeCount; ++t) {
            const VkMemoryPropertyFlags pf = dev->memProps.memoryTypes[t].propertyFlags;
            if ((pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && !(pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                gartBits |= (1U << t);
            }
        }
        const uint32_t combinedBits = memReq.memoryTypeBits & (gartBits ? gartBits : memReq.memoryTypeBits);
        uint32_t memType = findMemoryType(dev->memProps, combinedBits, 0, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (memType == UINT32_MAX) memType = findMemoryType(dev->memProps, combinedBits, 0, 0);
        if (memType == UINT32_MAX) {
            dev->destroyBuffer(dev->device, buf, nullptr);
            return nullptr;
        }
        const int importFd = gStageUserptrFd(baseAddr, alignedSize);
        if (importFd < 0) {
            dev->destroyBuffer(dev->device, buf, nullptr);
            return nullptr;
        }
        VkImportMemoryFdInfoKHR fdInfo {};
        fdInfo.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
        fdInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        fdInfo.fd = importFd;

        VkMemoryAllocateInfo mai {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &fdInfo;
        mai.allocationSize = std::max<VkDeviceSize>(alignedSize, memReq.size);
        mai.memoryTypeIndex = memType;

        if (dev->allocMem(dev->device, &mai, nullptr, &mem) != VK_SUCCESS) {
            gUnstageFd(importFd);
            dev->destroyBuffer(dev->device, buf, nullptr);
            return nullptr;
        }
    } else {
        VkMemoryHostPointerPropertiesEXT hostProps {};
        hostProps.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
        if (dev->getMemHostPtrProps(dev->device,
                                    VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                    baseAddr,
                                    &hostProps) != VK_SUCCESS) {
            dev->destroyBuffer(dev->device, buf, nullptr);
            return nullptr;
        }

        const uint32_t combinedBits = memReq.memoryTypeBits & hostProps.memoryTypeBits;
        uint32_t memType = findMemoryType(dev->memProps, combinedBits, 0, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (memType == UINT32_MAX) {
            memType = findMemoryType(dev->memProps, combinedBits, 0, 0);
        }
        if (memType == UINT32_MAX) {
            dev->destroyBuffer(dev->device, buf, nullptr);
            return nullptr;
        }

        VkImportMemoryHostPointerInfoEXT importInfo {};
        importInfo.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
        importInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        importInfo.pHostPointer = baseAddr;

        VkMemoryAllocateInfo mai {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &importInfo;
        mai.allocationSize = std::max<VkDeviceSize>(alignedSize, memReq.size);
        mai.memoryTypeIndex = memType;

        if (dev->allocMem(dev->device, &mai, nullptr, &mem) != VK_SUCCESS) {
            dev->destroyBuffer(dev->device, buf, nullptr);
            return nullptr;
        }
    }

    if (dev->bindBufMem(dev->device, buf, mem, 0) != VK_SUCCESS) {
        dev->freeMem(dev->device, mem, nullptr);
        dev->destroyBuffer(dev->device, buf, nullptr);
        return nullptr;
    }

    HostImportEntry entry {};
    entry.sid = sid;
    entry.baseAddr = baseAddr;
    entry.allocSize = alignedSize;
    entry.buffer = buf;
    entry.memory = mem;
    entry.lastUsedSeq = sc->frameSeq;
    sc->hostCache.push_back(entry);
    return &sc->hostCache.back();
}

static bool ensureStageBuffer(SwapchainState *sc, size_t needed) {
    DeviceState *dev = sc->dev;
    if (sc->stageBuf != VK_NULL_HANDLE && sc->stageSize >= needed) {
        return true;
    }
    if (sc->stageBuf != VK_NULL_HANDLE) {
        if (sc->stagePtr != nullptr) {
            dev->unmapMem(dev->device, sc->stageMem);
            sc->stagePtr = nullptr;
        }
        dev->destroyBuffer(dev->device, sc->stageBuf, nullptr);
        dev->freeMem(dev->device, sc->stageMem, nullptr);
        sc->stageBuf = VK_NULL_HANDLE;
        sc->stageMem = VK_NULL_HANDLE;
        sc->stageSize = 0;
    }

    VkBufferCreateInfo bci {};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = needed;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (dev->createBuffer(dev->device, &bci, nullptr, &sc->stageBuf) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements req {};
    dev->getBufMemReq(dev->device, sc->stageBuf, &req);
    const uint32_t mt = findMemoryType(dev->memProps,
                                       req.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (mt == UINT32_MAX) {
        dev->destroyBuffer(dev->device, sc->stageBuf, nullptr);
        sc->stageBuf = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryAllocateInfo mai {};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (dev->allocMem(dev->device, &mai, nullptr, &sc->stageMem) != VK_SUCCESS) {
        dev->destroyBuffer(dev->device, sc->stageBuf, nullptr);
        sc->stageBuf = VK_NULL_HANDLE;
        return false;
    }
    if (dev->bindBufMem(dev->device, sc->stageBuf, sc->stageMem, 0) != VK_SUCCESS ||
        dev->mapMem(dev->device, sc->stageMem, 0, req.size, 0, &sc->stagePtr) != VK_SUCCESS) {
        dev->freeMem(dev->device, sc->stageMem, nullptr);
        dev->destroyBuffer(dev->device, sc->stageBuf, nullptr);
        sc->stageBuf = VK_NULL_HANDLE;
        sc->stageMem = VK_NULL_HANDLE;
        sc->stagePtr = nullptr;
        return false;
    }
    sc->stageSize = needed;
    return true;
}

static bool ensureSwapchainCmdPool(SwapchainState *sc, uint32_t queueFamily) {
    if (sc->cmdPool != VK_NULL_HANDLE && sc->cmdPoolQueueFamily == queueFamily) {
        return true;
    }
    DeviceState *dev = sc->dev;
    if (sc->cmdPool != VK_NULL_HANDLE) {
        sc->fifoCopyCmdCache.clear();
        dev->destroyCmdPool(dev->device, sc->cmdPool, nullptr);
        sc->cmdPool = VK_NULL_HANDLE;
    }

    VkCommandPoolCreateInfo cpci {};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = queueFamily;
    if (dev->createCmdPool(dev->device, &cpci, nullptr, &sc->cmdPool) != VK_SUCCESS) {
        return false;
    }
    sc->cmdPoolQueueFamily = queueFamily;

    std::vector<VkCommandBuffer> cbs(sc->slots.size(), VK_NULL_HANDLE);
    VkCommandBufferAllocateInfo cbai {};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = sc->cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = static_cast<uint32_t>(cbs.size());
    if (dev->allocCmdBufs(dev->device, &cbai, cbs.data()) != VK_SUCCESS) {
        return false;
    }
    for (size_t i = 0; i < sc->slots.size(); ++i) {
        sc->slots[i].cmdBuf = cbs[i];
    }
    return true;
}

static uint64_t detectMailboxMinUs() {
    if (const char *env = getenv("NVK_MAILBOX_MIN_US")) {
        const long long v = atoll(env);
        return (v <= 0) ? 0ULL : static_cast<uint64_t>(v);
    }
    double hz = 0.0;
    const CGDirectDisplayID did = CGMainDisplayID();
    if (CGDisplayModeRef mode = CGDisplayCopyDisplayMode(did)) {
        hz = CGDisplayModeGetRefreshRate(mode);
        CGDisplayModeRelease(mode);
    }
    if (hz < 30.0 || hz > 480.0) {
        hz = 60.0;
    }
    // Pace display presentation worker just above panel refresh rate (~1.15x, e.g. ~165 Hz on 144 Hz,
    // ~70 Hz on 60 Hz) so frames stay ultra-fresh without wasting PCIe DMA / VRAM / WindowServer bandwidth
    // on unviewable intermediate copies. Still 100% overridable via NVK_MAILBOX_MIN_US.
    const double targetHz = std::clamp(hz * 1.15, 70.0, 240.0);
    return static_cast<uint64_t>(1000000.0 / targetHz);
}

static void recordImageCopyToBuf(DeviceState *dev,
                                 VkCommandBuffer cmdBuf,
                                 VkImage image,
                                 VkBuffer dstBuf,
                                 uint32_t copyW,
                                 uint32_t copyH,
                                 uint32_t rowPixels,
                                 bool reusable = false) {
    dev->resetCmdBuf(cmdBuf, 0);
    VkCommandBufferBeginInfo bi {};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = reusable ? VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT : VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    dev->beginCmdBuf(cmdBuf, &bi);

    const bool xferOnly = dev->copyQueueIsTransferOnly;
    VkImageMemoryBarrier toSrc {};
    toSrc.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toSrc.srcAccessMask = xferOnly ? 0 : (VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    toSrc.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    toSrc.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    toSrc.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    toSrc.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toSrc.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toSrc.image = image;
    toSrc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dev->cmdBarrier(cmdBuf,
                    xferOnly ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                             : (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT),
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 0, nullptr, 0, nullptr, 1, &toSrc);

    VkBufferImageCopy reg {};
    reg.bufferOffset = 0;
    reg.bufferRowLength = rowPixels;
    reg.bufferImageHeight = copyH;
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    reg.imageOffset = {0, 0, 0};
    reg.imageExtent = {copyW, copyH, 1};
    dev->cmdCopyImgToBuf(cmdBuf, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dstBuf, 1, &reg);

    VkImageMemoryBarrier toPresent {};
    toPresent.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toPresent.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    toPresent.dstAccessMask = xferOnly ? 0 : (VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    toPresent.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    toPresent.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    toPresent.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toPresent.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toPresent.image = image;
    toPresent.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    dev->cmdBarrier(cmdBuf,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    xferOnly ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT
                             : (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT),
                    0, 0, nullptr, 0, nullptr, 1, &toPresent);

    dev->endCmdBuf(cmdBuf);
}

static VkCommandBuffer acquireCachedCopyCmdBufFrom(DeviceState *dev,
                                                   VkCommandPool pool,
                                                   VkCommandBuffer fallbackCb,
                                                   std::vector<CopyCmdCacheEntry> &cache,
                                                   uint32_t slotIdx,
                                                   VkImage image,
                                                   VkBuffer dstBuf,
                                                   uint32_t copyW,
                                                   uint32_t copyH,
                                                   uint32_t rowPixels) {
    for (const auto &e : cache) {
        if (e.slotIdx == slotIdx && e.dstBuf == dstBuf &&
            e.copyW == copyW && e.copyH == copyH && e.rowPixels == rowPixels) {
            return e.cmdBuf;
        }
    }
    if (pool != VK_NULL_HANDLE && cache.size() < 64U) {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai {};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (dev->allocCmdBufs(dev->device, &cbai, &cb) == VK_SUCCESS && cb != VK_NULL_HANDLE) {
            recordImageCopyToBuf(dev, cb, image, dstBuf, copyW, copyH, rowPixels, true);
            cache.push_back({slotIdx, dstBuf, copyW, copyH, rowPixels, cb});
            return cb;
        }
    }
    recordImageCopyToBuf(dev, fallbackCb, image, dstBuf, copyW, copyH, rowPixels, false);
    return fallbackCb;
}

static VkCommandBuffer acquireCachedCopyCmdBuf(SwapchainState *sc,
                                               uint32_t slotIdx,
                                               VkImage image,
                                               VkBuffer dstBuf,
                                               uint32_t copyW,
                                               uint32_t copyH,
                                               uint32_t rowPixels) {
    return acquireCachedCopyCmdBufFrom(sc->dev, sc->copyCmdPool, sc->copyCmdBuf, sc->copyCmdCache,
                                       slotIdx, image, dstBuf, copyW, copyH, rowPixels);
}

// Must be called with sc->presMutex locked.
static void reapRetiringLocked(SwapchainState *sc) {
    DeviceState *dev = sc->dev;
    uint64_t completedTimeline = 0;
    bool queriedTimeline = false;
    for (auto &slot : sc->slots) {
        if (slot.state != SLOT_RETIRING) {
            continue;
        }
        if (slot.usesTimeline && dev->hasTimeline && dev->getSemCounterVal != nullptr) {
            if (!queriedTimeline) {
                if (dev->getSemCounterVal(dev->device, dev->renderTimelineSem, &completedTimeline) != VK_SUCCESS) {
                    completedTimeline = 0;
                }
                queriedTimeline = true;
            }
            if (completedTimeline >= slot.readyTimelineVal) {
                slot.usesTimeline = false;
                slot.readyTimelineVal = 0;
                slot.state = SLOT_FREE;
            }
            continue;
        }
        if (!slot.fenceSubmitted || slot.fence == VK_NULL_HANDLE || dev->getFenceStatus == nullptr) {
            slot.fenceSubmitted = false;
            slot.state = SLOT_FREE;
            continue;
        }
        const VkResult st = dev->getFenceStatus(dev->device, slot.fence);
        if (st == VK_SUCCESS || st == VK_ERROR_DEVICE_LOST) {
            slot.fenceSubmitted = false;
            slot.state = SLOT_FREE;
        }
    }
}

static void finishPresentJob(SwapchainState *sc, PresentJob &job) {
    DeviceState *dev = sc->dev;
    if (job.fence != VK_NULL_HANDLE) {
        dev->waitForFences(dev->device, 1, &job.fence, VK_TRUE, 2000000000ULL);
    }
    if (!job.usedHostDma && job.stageDst != nullptr && sc->stagePtr != nullptr && job.stageBytes > 0) {
        memcpy(job.stageDst, sc->stagePtr, job.stageBytes);
        ++sc->fallbackCopyCount;
    } else if (job.usedHostDma) {
        ++sc->gpuCopyCount;
    }
    if (job.locked && job.surf != nullptr) {
        IOSurfaceUnlock(job.surf, 0, nullptr);
    }
    if (job.surf != nullptr) {
        CFRelease(job.surf);
        job.surf = nullptr;
    }
    if (job.drawable != nil) {
        @autoreleasepool {
            if (dev->forceMetalCommit && dev->mtlQueue != nil) {
                id<MTLCommandBuffer> cb = [dev->mtlQueue commandBuffer];
                [cb presentDrawable:job.drawable];
                [cb commit];
            } else {
                [job.drawable present];
            }
            job.drawable = nil;
        }
    }
    if (dev->hudEnabled) {
        const auto t1 = std::chrono::steady_clock::now();
        ++sc->hudDisplayFrames;
        sc->hudCopyMsAccum += std::chrono::duration<double, std::milli>(t1 - job.tStart).count();
        const double elapsed = std::chrono::duration<double>(t1 - sc->hudLastLog).count();
        if (elapsed >= 2.0) {
            fprintf(stderr,
                    "NVK-HUD: %.1f FPS | gpu_copy+present=%.2f ms | path=%s (%ux%u)\n",
                    sc->hudDisplayFrames / elapsed,
                    sc->hudCopyMsAccum / static_cast<double>(sc->hudDisplayFrames),
                    job.usedHostDma ? "GPU-DMA-async" : "staging",
                    job.copyW,
                    job.copyH);
            sc->hudDisplayFrames = 0;
            sc->hudCopyMsAccum = 0.0;
            sc->hudLastLog = t1;
        }
    }
}

static void presenterWorkerMain(SwapchainState *sc) {
    for (;;) {
        PresentJob job {};
        {
            std::unique_lock<std::mutex> lk(sc->presMutex);
            sc->presCv.wait(lk, [sc] { return sc->presStop || !sc->presQueue.empty(); });
            if (sc->presQueue.empty()) {
                if (sc->presStop) break;
                continue;
            }
            job = std::move(sc->presQueue.front());
            sc->presQueue.pop_front();
        }
        finishPresentJob(sc, job);
        {
            std::lock_guard<std::mutex> lk(sc->presMutex);
            if (job.slotIdx < sc->slots.size()) {
                sc->slots[job.slotIdx].inPresenter = false;
                sc->slots[job.slotIdx].fenceSubmitted = false;
            }
        }
        sc->presCv.notify_all();
    }
}

// Zero-stall latest-frame presenter for IMMEDIATE / MAILBOX swapchains.
// Acquires [layer nextDrawable] OFF the game render thread, THEN pops the newest
// rendered slot so displayed frames are always fresh (<1 ms old) while the game
// renders uncapped with zero WindowServer / PCIe DMA backpressure.
static void mailboxPresenterWorkerMain(SwapchainState *sc) {
    DeviceState *dev = sc->dev;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(sc->presMutex);
            sc->presenterWaiting = true;
            sc->presCv.wait(lk, [sc] { return sc->presStop || sc->latestSlot != kNoSlot; });
            sc->presenterWaiting = false;
            if (sc->presStop) {
                break;
            }
            if (sc->mailboxMinUs > 0 && sc->hasLastPresentTime) {
                const auto nextDue = sc->lastPresentTime + std::chrono::microseconds(sc->mailboxMinUs);
                if (std::chrono::steady_clock::now() < nextDue) {
                    sc->presCv.wait_until(lk, nextDue, [sc] { return sc->presStop; });
                    if (sc->presStop) {
                        break;
                    }
                }
            }
        }

        @autoreleasepool {
            CAMetalLayer *layer = (sc->surface != nullptr) ? sc->surface->layer : nil;
            if (layer == nil) {
                std::lock_guard<std::mutex> lk(sc->presMutex);
                if (sc->latestSlot != kNoSlot) {
                    sc->slots[sc->latestSlot].state = SLOT_RETIRING;
                    sc->latestSlot = kNoSlot;
                    reapRetiringLocked(sc);
                }
                sc->presCv.notify_all();
                continue;
            }

            // Acquire drawable BEFORE popping latestSlot so we present the freshest possible frame.
            id<CAMetalDrawable> drawable = [layer nextDrawable];
            if (drawable == nil) {
                std::lock_guard<std::mutex> lk(sc->presMutex);
                if (sc->latestSlot != kNoSlot) {
                    sc->slots[sc->latestSlot].state = SLOT_RETIRING;
                    sc->latestSlot = kNoSlot;
                    reapRetiringLocked(sc);
                }
                sc->presCv.notify_all();
                continue;
            }

            uint32_t idx = kNoSlot;
            VkFence renderFence = VK_NULL_HANDLE;
            bool renderFenceSub = false;
            uint64_t readyTlVal = 0;
            bool usesTl = false;
            VkImage srcImage = VK_NULL_HANDLE;
            {
                std::lock_guard<std::mutex> lk(sc->presMutex);
                if (sc->presStop) {
                    drawable = nil;
                    break;
                }
                if (sc->latestSlot == kNoSlot) {
                    drawable = nil;
                    continue;
                }
                idx = sc->latestSlot;
                sc->latestSlot = kNoSlot;
                SwapSlot &slot = sc->slots[idx];
                slot.state = SLOT_PRESENTING;
                renderFence = slot.fence;
                renderFenceSub = slot.fenceSubmitted;
                readyTlVal = slot.readyTimelineVal;
                usesTl = slot.usesTimeline;
                srcImage = slot.image;
            }

            // Refresh cached surface extent off the render hot path (zero CALayer locks on game thread).
            sc->cachedExtentPacked.store(packExtent(querySurfaceExtent(sc->surface)), std::memory_order_release);

            const auto tCopyStart = std::chrono::steady_clock::now();
            if (!usesTl && renderFenceSub && renderFence != VK_NULL_HANDLE) {
                dev->waitForFences(dev->device, 1, &renderFence, VK_TRUE, 2000000000ULL);
            }

            id<MTLTexture> tex = drawable.texture;
            IOSurfaceRef surf = tex ? tex.iosurface : nullptr;
            bool usedHostDma = false;
            uint32_t copyW = 0, copyH = 0;

            if (surf != nullptr && sc->copyCmdBuf != VK_NULL_HANDLE && sc->copyFence != VK_NULL_HANDLE) {
                const size_t surfW = IOSurfaceGetWidth(surf);
                const size_t surfH = IOSurfaceGetHeight(surf);
                const size_t surfPitch = IOSurfaceGetBytesPerRow(surf);
                const size_t surfAlloc = IOSurfaceGetAllocSize(surf);
                copyW = std::min<uint32_t>(sc->extent.width, static_cast<uint32_t>(surfW));
                copyH = std::min<uint32_t>(sc->extent.height, static_cast<uint32_t>(surfH));
                const uint32_t rowPixels = static_cast<uint32_t>(surfPitch / sc->bpp);

                if (copyW > 0 && copyH > 0 && rowPixels >= copyW) {
                    const bool locked = (IOSurfaceLock(surf, 0, nullptr) == kIOReturnSuccess);
                    void *baseAddr = locked ? IOSurfaceGetBaseAddress(surf) : nullptr;
                    HostImportEntry *hostEntry =
                        locked ? acquireHostImportBuffer(sc, surf, baseAddr, surfAlloc) : nullptr;

                    VkBuffer dstBuf = VK_NULL_HANDLE;
                    if (hostEntry != nullptr) {
                        dstBuf = hostEntry->buffer;
                        usedHostDma = true;
                    } else if (ensureStageBuffer(sc, surfPitch * copyH)) {
                        dstBuf = sc->stageBuf;
                    }

                    if (dstBuf != VK_NULL_HANDLE) {
                        VkCommandBuffer copyCb = usedHostDma
                            ? acquireCachedCopyCmdBuf(sc, idx, srcImage, dstBuf, copyW, copyH, rowPixels)
                            : (recordImageCopyToBuf(dev, sc->copyCmdBuf, srcImage, dstBuf, copyW, copyH, rowPixels, false), sc->copyCmdBuf);
                        dev->resetFences(dev->device, 1, &sc->copyFence);

                        VkTimelineSemaphoreSubmitInfo copyTlWait {};
                        VkPipelineStageFlags copyWaitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
                        VkSubmitInfo csi {};
                        csi.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                        csi.commandBufferCount = 1;
                        csi.pCommandBuffers = &copyCb;
                        if (usesTl && dev->hasTimeline && dev->renderTimelineSem != VK_NULL_HANDLE) {
                            copyTlWait.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                            copyTlWait.waitSemaphoreValueCount = 1;
                            copyTlWait.pWaitSemaphoreValues = &readyTlVal;
                            csi.pNext = &copyTlWait;
                            csi.waitSemaphoreCount = 1;
                            csi.pWaitSemaphores = &dev->renderTimelineSem;
                            csi.pWaitDstStageMask = &copyWaitStage;
                        }

                        VkResult subRc = VK_ERROR_DEVICE_LOST;
                        if (dev->hasPrivateCopyQueue && dev->copyQueue != VK_NULL_HANDLE) {
                            std::lock_guard<std::mutex> clk(dev->copyQueueLock);
                            subRc = dev->queueSubmit(dev->copyQueue, 1, &csi, sc->copyFence);
                        } else if (dev->presentQueue != VK_NULL_HANDLE) {
                            std::lock_guard<std::mutex> qlk(dev->presentLock);
                            subRc = dev->queueSubmit(dev->presentQueue, 1, &csi, sc->copyFence);
                        }

                        if (subRc == VK_SUCCESS) {
                            sc->copyFenceSubmitted = true;
                            dev->waitForFences(dev->device, 1, &sc->copyFence, VK_TRUE, 2000000000ULL);
                            sc->copyFenceSubmitted = false;
                            if (!usedHostDma && baseAddr != nullptr && sc->stagePtr != nullptr) {
                                memcpy(baseAddr, sc->stagePtr, surfPitch * copyH);
                                ++sc->fallbackCopyCount;
                            } else if (usedHostDma) {
                                ++sc->gpuCopyCount;
                            }
                        }
                    }
                    if (locked) {
                        IOSurfaceUnlock(surf, 0, nullptr);
                    }
                }
            }

            if (dev->forceMetalCommit && dev->mtlQueue != nil) {
                id<MTLCommandBuffer> cb = [dev->mtlQueue commandBuffer];
                [cb presentDrawable:drawable];
                [cb commit];
            } else {
                [drawable present];
            }
            drawable = nil;

            const auto tCopyEnd = std::chrono::steady_clock::now();
            sc->lastPresentTime = tCopyEnd;
            sc->hasLastPresentTime = true;

            {
                std::lock_guard<std::mutex> lk(sc->presMutex);
                sc->slots[idx].fenceSubmitted = false;
                sc->slots[idx].usesTimeline = false;
                sc->slots[idx].readyTimelineVal = 0;
                sc->slots[idx].state = SLOT_FREE;
                reapRetiringLocked(sc);
                if (dev->hudEnabled) {
                    ++sc->hudDisplayFrames;
                    sc->hudCopyMsAccum += std::chrono::duration<double, std::milli>(tCopyEnd - tCopyStart).count();
                    const double elapsed = std::chrono::duration<double>(tCopyEnd - sc->hudLastLog).count();
                    if (elapsed >= 2.0) {
                        fprintf(stderr,
                                "NVK-HUD: render=%.1f FPS | display=%.1f FPS | coalesced=%llu | copy=%.2f ms | path=%s (%ux%u)\n",
                                sc->hudRenderFrames / elapsed,
                                sc->hudDisplayFrames / elapsed,
                                static_cast<unsigned long long>(sc->hudCoalescedFrames),
                                sc->hudCopyMsAccum / static_cast<double>(std::max<uint64_t>(1, sc->hudDisplayFrames)),
                                usedHostDma ? "GPU-DMA-mailbox" : "staging-mailbox",
                                copyW,
                                copyH);
                        sc->hudRenderFrames = 0;
                        sc->hudDisplayFrames = 0;
                        sc->hudCoalescedFrames = 0;
                        sc->hudCopyMsAccum = 0.0;
                        sc->hudLastLog = tCopyEnd;
                    }
                }
            }
            sc->presCv.notify_all();
        }
    }
}

static void stopPresenterWorker(SwapchainState *sc) {
    if (sc->presThread.joinable()) {
        {
            std::lock_guard<std::mutex> lk(sc->presMutex);
            sc->presStop = true;
        }
        sc->presCv.notify_all();
        sc->presThread.join();
    }
}

static void destroySwapchainResources(SwapchainState *sc) {
    stopPresenterWorker(sc);
    DeviceState *dev = sc->dev;
    if (dev != nullptr && dev->presentQueue != VK_NULL_HANDLE) {
        flushDeferredConsumeOnQueue(dev, dev->presentQueue);
    }
    if (dev != nullptr && dev->hasTimeline && dev->waitSemaphores != nullptr && dev->renderTimelineSem != VK_NULL_HANDLE) {
        uint64_t maxTl = 0;
        for (const auto &slot : sc->slots) {
            if (slot.usesTimeline && slot.readyTimelineVal > maxTl) {
                maxTl = slot.readyTimelineVal;
            }
        }
        if (maxTl > 0) {
            VkSemaphoreWaitInfo wi {};
            wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wi.semaphoreCount = 1;
            wi.pSemaphores = &dev->renderTimelineSem;
            wi.pValues = &maxTl;
            dev->waitSemaphores(dev->device, &wi, 2000000000ULL);
        }
    }
    if (sc->copyFence != VK_NULL_HANDLE) {
        if (sc->copyFenceSubmitted) {
            dev->waitForFences(dev->device, 1, &sc->copyFence, VK_TRUE, 2000000000ULL);
            sc->copyFenceSubmitted = false;
        }
        dev->destroyFence(dev->device, sc->copyFence, nullptr);
        sc->copyFence = VK_NULL_HANDLE;
    }
    sc->copyCmdCache.clear();
    if (sc->copyCmdPool != VK_NULL_HANDLE) {
        dev->destroyCmdPool(dev->device, sc->copyCmdPool, nullptr);
        sc->copyCmdPool = VK_NULL_HANDLE;
        sc->copyCmdBuf = VK_NULL_HANDLE;
    }
    for (auto &slot : sc->slots) {
        if (slot.fence != VK_NULL_HANDLE) {
            if (slot.fenceSubmitted) {
                dev->waitForFences(dev->device, 1, &slot.fence, VK_TRUE, 2000000000ULL);
            }
            dev->destroyFence(dev->device, slot.fence, nullptr);
        }
        if (slot.image != VK_NULL_HANDLE) {
            dev->destroyImage(dev->device, slot.image, nullptr);
        }
        if (slot.memory != VK_NULL_HANDLE) {
            dev->freeMem(dev->device, slot.memory, nullptr);
        }
    }
    sc->slots.clear();
    destroyHostCache(sc);
    if (sc->stageBuf != VK_NULL_HANDLE) {
        if (sc->stagePtr != nullptr) {
            dev->unmapMem(dev->device, sc->stageMem);
        }
        dev->destroyBuffer(dev->device, sc->stageBuf, nullptr);
        dev->freeMem(dev->device, sc->stageMem, nullptr);
    }
    sc->fifoCopyCmdCache.clear();
    if (sc->cmdPool != VK_NULL_HANDLE) {
        dev->destroyCmdPool(dev->device, sc->cmdPool, nullptr);
    }
}

// ----------------------------------------------------------------------------
// Swapchain API
// ----------------------------------------------------------------------------
static VKAPI_ATTR VkResult VKAPI_CALL bridge_CreateSwapchainKHR(
    VkDevice device, const VkSwapchainCreateInfoKHR *pCreateInfo,
    const VkAllocationCallbacks *, VkSwapchainKHR *pSwapchain) {
    DeviceState *dev = findDev(device);
    if (dev == nullptr || pCreateInfo == nullptr || pSwapchain == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    auto *surf = reinterpret_cast<SurfaceState *>(pCreateInfo->surface);
    if (surf == nullptr || surf->layer == nil) {
        return VK_ERROR_SURFACE_LOST_KHR;
    }

    auto *sc = new SwapchainState();
    sc->dev = dev;
    sc->surface = surf;
    sc->format = pCreateInfo->imageFormat;
    sc->extent = pCreateInfo->imageExtent;
    sc->cachedExtentPacked.store(packExtent(querySurfaceExtent(surf)), std::memory_order_release);
    sc->presentMode = pCreateInfo->presentMode;
    const MTLPixelFormat mtlFmt = vkFormatToMetal(sc->format, &sc->bpp);

    if (const char *ap = getenv("NVK_ASYNC_PRESENT")) {
        sc->asyncPresent = (strcmp(ap, "0") != 0);
    }
    const bool isUncappedMode =
        (sc->presentMode == VK_PRESENT_MODE_IMMEDIATE_KHR || sc->presentMode == VK_PRESENT_MODE_MAILBOX_KHR);
    bool allowMailbox = sc->asyncPresent && isUncappedMode;
    if (const char *mb = getenv("NVK_MAILBOX")) {
        if (strcmp(mb, "0") == 0) {
            allowMailbox = false;
        }
    }
    sc->mailboxMode = allowMailbox;
    if (sc->mailboxMode) {
        sc->mailboxMinUs = detectMailboxMinUs();
    }

    bool mailboxVsync = false;
    if (const char *mv = getenv("NVK_MAILBOX_VSYNC")) {
        mailboxVsync = (strcmp(mv, "1") == 0);
    }

    @autoreleasepool {
        CAMetalLayer *layer = surf->layer;
        if (dev->mtlDevice != nil && layer.device != dev->mtlDevice) {
            layer.device = dev->mtlDevice;
        }
        layer.pixelFormat = mtlFmt;
        layer.framebufferOnly = NO;
        layer.maximumDrawableCount = 3;
        layer.allowsNextDrawableTimeout = YES;
        layer.drawableSize = CGSizeMake(sc->extent.width, sc->extent.height);
        layer.displaySyncEnabled =
            (sc->presentMode == VK_PRESENT_MODE_FIFO_KHR || sc->presentMode == VK_PRESENT_MODE_FIFO_RELAXED_KHR ||
             (sc->mailboxMode && mailboxVsync));
    }

    // Mailbox mode allocates enough slots (default 5..8) so 2 in-flight game frames +
    // 1 presenting + 1 latestPending + 1 retiring never stall AcquireNextImageKHR.
    const uint32_t imgCount = sc->mailboxMode
        ? std::clamp<uint32_t>(std::max<uint32_t>(pCreateInfo->minImageCount + 2U, 5U), 5U, kMaxSwapImages)
        : std::clamp<uint32_t>(std::max<uint32_t>(pCreateInfo->minImageCount, 2U), 2U, 4U);
    sc->slots.resize(imgCount);

    for (uint32_t i = 0; i < imgCount; ++i) {
        VkImageCreateInfo ici {};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = sc->format;
        ici.extent = {sc->extent.width, sc->extent.height, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = std::max<uint32_t>(1U, pCreateInfo->imageArrayLayers);
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = pCreateInfo->imageUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.sharingMode = pCreateInfo->imageSharingMode;
        ici.queueFamilyIndexCount = pCreateInfo->queueFamilyIndexCount;
        ici.pQueueFamilyIndices = pCreateInfo->pQueueFamilyIndices;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        if (dev->createImage(device, &ici, nullptr, &sc->slots[i].image) != VK_SUCCESS) {
            destroySwapchainResources(sc);
            delete sc;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }

        VkMemoryRequirements req {};
        dev->getImageMemReq(device, sc->slots[i].image, &req);
        uint32_t mt = findMemoryType(dev->memProps, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) {
            mt = findMemoryType(dev->memProps, req.memoryTypeBits, 0);
        }
        if (mt == UINT32_MAX) {
            destroySwapchainResources(sc);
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
        if (dev->allocMem(device, &mai, nullptr, &sc->slots[i].memory) != VK_SUCCESS ||
            dev->bindImageMem(device, sc->slots[i].image, sc->slots[i].memory, 0) != VK_SUCCESS) {
            destroySwapchainResources(sc);
            delete sc;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }

        VkFenceCreateInfo fci {};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (dev->createFence(device, &fci, nullptr, &sc->slots[i].fence) != VK_SUCCESS) {
            destroySwapchainResources(sc);
            delete sc;
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
    }

    if (sc->mailboxMode) {
        VkCommandPoolCreateInfo cpci {};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = dev->copyQueueFamily;
        VkCommandBufferAllocateInfo cbai {};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkFenceCreateInfo cfci {};
        cfci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (dev->createCmdPool(device, &cpci, nullptr, &sc->copyCmdPool) != VK_SUCCESS ||
            (cbai.commandPool = sc->copyCmdPool,
             dev->allocCmdBufs(device, &cbai, &sc->copyCmdBuf) != VK_SUCCESS) ||
            dev->createFence(device, &cfci, nullptr, &sc->copyFence) != VK_SUCCESS) {
            destroySwapchainResources(sc);
            delete sc;
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        sc->presThread = std::thread(mailboxPresenterWorkerMain, sc);
        fprintf(stderr,
                "NVK-NVDriver WSI: swapchain %ux%u images=%u mode=latest-frame-mailbox (pace=%llu us, copyQueue=%s)\n",
                sc->extent.width, sc->extent.height, imgCount,
                static_cast<unsigned long long>(sc->mailboxMinUs),
                dev->hasPrivateCopyQueue ? "private" : "shared");
    } else if (sc->asyncPresent) {
        sc->presThread = std::thread(presenterWorkerMain, sc);
    }

    dev->activeSwapchainCount.fetch_add(1, std::memory_order_acq_rel);
    *pSwapchain = reinterpret_cast<VkSwapchainKHR>(sc);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL bridge_DestroySwapchainKHR(
    VkDevice, VkSwapchainKHR swapchain, const VkAllocationCallbacks *) {
    if (swapchain == VK_NULL_HANDLE) {
        return;
    }
    auto *sc = reinterpret_cast<SwapchainState *>(swapchain);
    if (sc->dev != nullptr) {
        sc->dev->activeSwapchainCount.fetch_sub(1, std::memory_order_acq_rel);
    }
    if (sc->dev && sc->dev->hudEnabled && sc->frameSeq > 0) {
        fprintf(stderr,
                "NVK-NVDriver WSI: swapchain destroyed (frames=%llu gpu_dma=%llu coalesced=%llu staging=%llu)\n",
                static_cast<unsigned long long>(sc->frameSeq),
                static_cast<unsigned long long>(sc->gpuCopyCount),
                static_cast<unsigned long long>(sc->coalescedCount),
                static_cast<unsigned long long>(sc->fallbackCopyCount));
    }
    destroySwapchainResources(sc);
    delete sc;
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_GetSwapchainImagesKHR(
    VkDevice, VkSwapchainKHR swapchain, uint32_t *pCount, VkImage *pImages) {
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

static VKAPI_ATTR VkResult VKAPI_CALL bridge_AcquireNextImageKHR(
    VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout,
    VkSemaphore semaphore, VkFence fence, uint32_t *pImageIndex) {
    auto *sc = reinterpret_cast<SwapchainState *>(swapchain);
    if (sc == nullptr || sc->dev == nullptr || pImageIndex == nullptr || sc->slots.empty()) {
        return VK_ERROR_SURFACE_LOST_KHR;
    }
    DeviceState *dev = sc->dev;
    uint32_t idx = 0;

    if (sc->mailboxMode) {
        const uint32_t n = static_cast<uint32_t>(sc->slots.size());
        const bool infinite = (timeout == UINT64_MAX);
        const auto deadline = infinite
            ? std::chrono::steady_clock::time_point::max()
            : (std::chrono::steady_clock::now() + std::chrono::nanoseconds(std::min<uint64_t>(timeout, 10000000000ULL)));

        bool acquired = false;
        while (!acquired) {
            VkFence retireFence = VK_NULL_HANDLE;
            uint64_t retireTimelineVal = 0;
            {
                std::unique_lock<std::mutex> lk(sc->presMutex);
                reapRetiringLocked(sc);
                for (uint32_t k = 0; k < n; ++k) {
                    const uint32_t cand = (sc->nextAcquireIdx + k) % n;
                    if (sc->slots[cand].state == SLOT_FREE) {
                        idx = cand;
                        sc->slots[idx].state = SLOT_ACQUIRED;
                        sc->nextAcquireIdx = (idx + 1U) % n;
                        acquired = true;
                        break;
                    }
                }
                if (!acquired) {
                    // Pick the EARLIEST-completing retiring slot (smallest readyTimelineVal) so
                    // Acquire wakes up on the oldest in-flight frame instead of stalling on a newer one.
                    for (uint32_t k = 0; k < n; ++k) {
                        const uint32_t cand = (sc->nextAcquireIdx + k) % n;
                        if (sc->slots[cand].state == SLOT_RETIRING) {
                            if (sc->slots[cand].usesTimeline && dev->hasTimeline && sc->slots[cand].readyTimelineVal > 0) {
                                if (retireTimelineVal == 0 || sc->slots[cand].readyTimelineVal < retireTimelineVal) {
                                    retireTimelineVal = sc->slots[cand].readyTimelineVal;
                                }
                            } else if (sc->slots[cand].fenceSubmitted && retireFence == VK_NULL_HANDLE) {
                                retireFence = sc->slots[cand].fence;
                            }
                        }
                    }
                    if (retireFence == VK_NULL_HANDLE && retireTimelineVal == 0) {
                        if (timeout == 0) {
                            return VK_NOT_READY;
                        }
                        if (infinite) {
                            sc->presCv.wait(lk);
                        } else {
                            if (std::chrono::steady_clock::now() >= deadline) {
                                return VK_TIMEOUT;
                            }
                            sc->presCv.wait_until(lk, deadline);
                        }
                    }
                }
            }
            if (!acquired && (retireFence != VK_NULL_HANDLE || retireTimelineVal > 0)) {
                uint64_t waitNs = 2000000ULL;
                if (!infinite) {
                    const auto now = std::chrono::steady_clock::now();
                    if (now >= deadline) {
                        return VK_TIMEOUT;
                    }
                    const auto rem = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
                    waitNs = std::min<uint64_t>(waitNs, static_cast<uint64_t>(std::max<int64_t>(0, rem)));
                }
                if (retireTimelineVal > 0 && dev->waitSemaphores != nullptr) {
                    VkSemaphoreWaitInfo wi {};
                    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
                    wi.semaphoreCount = 1;
                    wi.pSemaphores = &dev->renderTimelineSem;
                    wi.pValues = &retireTimelineVal;
                    dev->waitSemaphores(device, &wi, waitNs);
                } else if (retireFence != VK_NULL_HANDLE) {
                    dev->waitForFences(device, 1, &retireFence, VK_TRUE, waitNs);
                }
            }
        }
    } else {
        idx = sc->nextAcquireIdx % static_cast<uint32_t>(sc->slots.size());
        sc->nextAcquireIdx = idx + 1U;
        SwapSlot &slot = sc->slots[idx];

        // Wait for async presenter to finish with this slot before reusing its VkImage/cmdBuf/fence.
        if (sc->asyncPresent) {
            std::unique_lock<std::mutex> lk(sc->presMutex);
            sc->presCv.wait(lk, [&slot] { return !slot.inPresenter; });
        } else if (slot.fenceSubmitted && slot.fence != VK_NULL_HANDLE) {
            VkResult wrc = dev->waitForFences(device, 1, &slot.fence, VK_TRUE, timeout);
            if (wrc == VK_TIMEOUT) {
                return VK_TIMEOUT;
            }
            slot.fenceSubmitted = false;
        }
    }

    // Zero-submit virtual acquire semaphore fast path: slot is ALREADY idle on the GPU,
    // so skip submitting a dummy vkQueueSubmit on presentQueue when only a binary semaphore is given!
    if (semaphore != VK_NULL_HANDLE && fence == VK_NULL_HANDLE) {
        addVirtualAcquireSem(dev, semaphore);
    } else if ((semaphore != VK_NULL_HANDLE || fence != VK_NULL_HANDLE) && dev->presentQueue != VK_NULL_HANDLE) {
        VkSubmitInfo si {};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.signalSemaphoreCount = (semaphore != VK_NULL_HANDLE) ? 1U : 0U;
        si.pSignalSemaphores = (semaphore != VK_NULL_HANDLE) ? &semaphore : nullptr;
        if (dev->hasPrivateCopyQueue) {
            dev->queueSubmit(dev->presentQueue, 1, &si, fence);
        } else {
            std::lock_guard<std::mutex> qlock(dev->presentLock);
            dev->queueSubmit(dev->presentQueue, 1, &si, fence);
        }
    }

    *pImageIndex = idx;
    const VkExtent2D curExt = sc->mailboxMode
        ? unpackExtent(sc->cachedExtentPacked.load(std::memory_order_acquire))
        : (((++sc->fifoExtentPollCounter & 15U) == 0U)
            ? (sc->cachedExtentPacked.store(packExtent(querySurfaceExtent(sc->surface)), std::memory_order_release),
               unpackExtent(sc->cachedExtentPacked.load(std::memory_order_acquire)))
            : unpackExtent(sc->cachedExtentPacked.load(std::memory_order_acquire)));
    if (curExt.width != sc->extent.width || curExt.height != sc->extent.height) {
        return VK_SUBOPTIMAL_KHR;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_AcquireNextImage2KHR(
    VkDevice device, const VkAcquireNextImageInfoKHR *pInfo, uint32_t *pImageIndex) {
    if (pInfo == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    return bridge_AcquireNextImageKHR(device, pInfo->swapchain, pInfo->timeout, pInfo->semaphore, pInfo->fence, pImageIndex);
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_QueuePresentKHR(
    VkQueue queue, const VkPresentInfoKHR *pPresentInfo) {
    if (pPresentInfo == nullptr || pPresentInfo->swapchainCount == 0) {
        return VK_SUCCESS;
    }
    DeviceState *dev = nullptr;
    uint32_t qFamily = 0;
    if (!findQueue(queue, &dev, &qFamily)) {
        auto *sc0 = reinterpret_cast<SwapchainState *>(pPresentInfo->pSwapchains[0]);
        if (sc0 == nullptr || sc0->dev == nullptr) {
            return VK_ERROR_DEVICE_LOST;
        }
        dev = sc0->dev;
        qFamily = dev->presentQueueFamily;
    }

    VkResult overall = VK_SUCCESS;
    for (uint32_t s = 0; s < pPresentInfo->swapchainCount; ++s) {
        auto *sc = reinterpret_cast<SwapchainState *>(pPresentInfo->pSwapchains[s]);
        const uint32_t imgIdx = pPresentInfo->pImageIndices[s];
        VkResult res = VK_SUCCESS;

        if (sc == nullptr || sc->surface == nullptr || sc->surface->layer == nil || imgIdx >= sc->slots.size()) {
            res = VK_ERROR_SURFACE_LOST_KHR;
            if (pPresentInfo->pResults) pPresentInfo->pResults[s] = res;
            overall = res;
            continue;
        }

        // Fast zero-stall latest-frame mailbox path for IMMEDIATE / MAILBOX swapchains!
        // Timeline fast-path: when waitSemaphores were just signaled on presentQueue, skip dummy
        // vkQueueSubmit + vkResetFences completely (0 kernel ioctls on Present!), defer consuming
        // the binary waitSemaphore to a future QueueSubmit once GPU completes, and hand off
        // readyTimelineVal for GPU-to-GPU copy synchronization!
        if (sc->mailboxMode) {
            SwapSlot &slot = sc->slots[imgIdx];
            const uint32_t waitCount = (s == 0) ? pPresentInfo->waitSemaphoreCount : 0U;

            bool usedTimelineFast = false;
            uint64_t readyTlVal = 0;
            if (dev->hasTimeline && queue == dev->presentQueue && waitCount <= 8U) {
                std::lock_guard<std::mutex> slk(dev->semLock);
                bool allMatched = true;
                uint32_t realWaitCount = 0;
                VkSemaphore realWaits[8];
                uint64_t realVals[8];
                for (uint32_t i = 0; i < waitCount; ++i) {
                    VkSemaphore ws = pPresentInfo->pWaitSemaphores[i];
                    if (ws == VK_NULL_HANDLE || consumeVirtualAcquireSemLocked(dev, ws)) {
                        continue;
                    }
                    bool found = false;
                    for (uint32_t j = 0; j < dev->semSignalLen; ++j) {
                        if (dev->semSignals[j].sem == ws && dev->semSignals[j].queue == queue) {
                            realWaits[realWaitCount] = ws;
                            realVals[realWaitCount] = dev->semSignals[j].val;
                            if (dev->semSignals[j].val > readyTlVal) {
                                readyTlVal = dev->semSignals[j].val;
                            }
                            ++realWaitCount;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        allMatched = false;
                        break;
                    }
                }
                if (allMatched && realWaitCount > 0 && (dev->deferredConsumeLen + realWaitCount <= dev->deferredConsume.size())) {
                    for (uint32_t i = 0; i < realWaitCount; ++i) {
                        dev->deferredConsume[dev->deferredConsumeLen++] = {realWaits[i], queue, realVals[i]};
                    }
                    dev->deferredConsumeCount.store(dev->deferredConsumeLen, std::memory_order_release);
                    usedTimelineFast = true;
                }
            }

            if (usedTimelineFast) {
                bool shouldNotify = false;
                {
                    std::lock_guard<std::mutex> lk(sc->presMutex);
                    slot.fenceSubmitted = false;
                    slot.usesTimeline = true;
                    slot.readyTimelineVal = readyTlVal;
                    if (sc->latestSlot != kNoSlot && sc->latestSlot != imgIdx) {
                        sc->slots[sc->latestSlot].state = SLOT_RETIRING;
                        ++sc->coalescedCount;
                        ++sc->hudCoalescedFrames;
                    }
                    const bool wasEmpty = (sc->latestSlot == kNoSlot);
                    slot.state = SLOT_PENDING;
                    sc->latestSlot = imgIdx;
                    ++sc->frameSeq;
                    ++sc->hudRenderFrames;
                    reapRetiringLocked(sc);
                    shouldNotify = wasEmpty && sc->presenterWaiting;
                }
                if (shouldNotify)
                    sc->presCv.notify_one();
            } else {
                dev->resetFences(dev->device, 1, &slot.fence);

                VkSemaphore stackSems[8];
                std::vector<VkSemaphore> heapSems;
                VkPipelineStageFlags stackStages[8];
                std::vector<VkPipelineStageFlags> heapStages;
                uint32_t effWaitCount = 0;
                const VkSemaphore *effWaitSems = nullptr;
                VkPipelineStageFlags *waitStagesPtr = nullptr;
                if (waitCount > 0) {
                    VkSemaphore *dstSems = (waitCount <= 8U) ? stackSems : (heapSems.resize(waitCount), heapSems.data());
                    waitStagesPtr = (waitCount <= 8U) ? stackStages : (heapStages.resize(waitCount), heapStages.data());
                    std::lock_guard<std::mutex> slk(dev->semLock);
                    for (uint32_t i = 0; i < waitCount; ++i) {
                        VkSemaphore ws = pPresentInfo->pWaitSemaphores[i];
                        if (ws == VK_NULL_HANDLE || consumeVirtualAcquireSemLocked(dev, ws)) continue;
                        dstSems[effWaitCount] = ws;
                        waitStagesPtr[effWaitCount] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                        ++effWaitCount;
                    }
                    effWaitSems = (effWaitCount > 0) ? dstSems : nullptr;
                    if (effWaitCount == 0) waitStagesPtr = nullptr;
                }

                VkSubmitInfo si {};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.waitSemaphoreCount = effWaitCount;
                si.pWaitSemaphores = effWaitSems;
                si.pWaitDstStageMask = waitStagesPtr;

                VkResult subRc = VK_SUCCESS;
                if (dev->hasPrivateCopyQueue) {
                    subRc = dev->queueSubmit(queue, 1, &si, slot.fence);
                } else {
                    std::lock_guard<std::mutex> qlock(dev->presentLock);
                    subRc = dev->queueSubmit(queue, 1, &si, slot.fence);
                }

                if (subRc == VK_SUCCESS) {
                    bool shouldNotify = false;
                    {
                        std::lock_guard<std::mutex> lk(sc->presMutex);
                        slot.usesTimeline = false;
                        slot.readyTimelineVal = 0;
                        slot.fenceSubmitted = true;
                        if (sc->latestSlot != kNoSlot && sc->latestSlot != imgIdx) {
                            sc->slots[sc->latestSlot].state = SLOT_RETIRING;
                            ++sc->coalescedCount;
                            ++sc->hudCoalescedFrames;
                        }
                        const bool wasEmpty = (sc->latestSlot == kNoSlot);
                        slot.state = SLOT_PENDING;
                        sc->latestSlot = imgIdx;
                        ++sc->frameSeq;
                        ++sc->hudRenderFrames;
                        reapRetiringLocked(sc);
                        shouldNotify = wasEmpty && sc->presenterWaiting;
                    }
                    if (shouldNotify)
                        sc->presCv.notify_one();
                } else {
                    {
                        std::lock_guard<std::mutex> lk(sc->presMutex);
                        slot.usesTimeline = false;
                        slot.fenceSubmitted = false;
                        slot.state = SLOT_FREE;
                    }
                    sc->presCv.notify_all();
                    res = subRc;
                }
            }

            if (res == VK_SUCCESS) {
                const VkExtent2D curExt = unpackExtent(sc->cachedExtentPacked.load(std::memory_order_acquire));
                if (curExt.width != sc->extent.width || curExt.height != sc->extent.height) {
                    res = VK_SUBOPTIMAL_KHR;
                }
            }
            if (pPresentInfo->pResults != nullptr) {
                pPresentInfo->pResults[s] = res;
            }
            if (res != VK_SUCCESS && overall == VK_SUCCESS) {
                overall = res;
            }
            continue;
        }

        // Sequential FIFO / synchronous presentation path (never drops frames).
        @autoreleasepool {
            const auto t0 = std::chrono::steady_clock::now();
            ++sc->frameSeq;

            CAMetalLayer *layer = sc->surface->layer;
            id<CAMetalDrawable> drawable = [layer nextDrawable];
            if (drawable == nil) {
                if (pPresentInfo->pResults) pPresentInfo->pResults[s] = VK_SUCCESS;
                continue;
            }

            id<MTLTexture> tex = drawable.texture;
            IOSurfaceRef surf = tex ? tex.iosurface : nullptr;
            if (surf == nullptr) {
                [drawable present];
                if (pPresentInfo->pResults) pPresentInfo->pResults[s] = VK_SUCCESS;
                continue;
            }

            const size_t surfW = IOSurfaceGetWidth(surf);
            const size_t surfH = IOSurfaceGetHeight(surf);
            const size_t surfPitch = IOSurfaceGetBytesPerRow(surf);
            const size_t surfAlloc = IOSurfaceGetAllocSize(surf);
            const uint32_t copyW = std::min<uint32_t>(sc->extent.width, static_cast<uint32_t>(surfW));
            const uint32_t copyH = std::min<uint32_t>(sc->extent.height, static_cast<uint32_t>(surfH));
            const uint32_t rowPixels = static_cast<uint32_t>(surfPitch / sc->bpp);

            if (copyW == 0 || copyH == 0 || rowPixels < copyW) {
                res = VK_ERROR_OUT_OF_DATE_KHR;
                if (pPresentInfo->pResults) pPresentInfo->pResults[s] = res;
                overall = res;
                continue;
            }

            if (!ensureSwapchainCmdPool(sc, qFamily)) {
                res = VK_ERROR_OUT_OF_HOST_MEMORY;
                if (pPresentInfo->pResults) pPresentInfo->pResults[s] = res;
                overall = res;
                continue;
            }

            SwapSlot &slot = sc->slots[imgIdx];
            if (sc->asyncPresent) {
                std::unique_lock<std::mutex> lk(sc->presMutex);
                sc->presCv.wait(lk, [&slot, sc] { return !slot.inPresenter && sc->presQueue.size() < 2U; });
            } else if (slot.fenceSubmitted) {
                dev->waitForFences(dev->device, 1, &slot.fence, VK_TRUE, 2000000000ULL);
                slot.fenceSubmitted = false;
            }
            dev->resetFences(dev->device, 1, &slot.fence);

            const bool locked = (IOSurfaceLock(surf, 0, nullptr) == kIOReturnSuccess);
            void *baseAddr = locked ? IOSurfaceGetBaseAddress(surf) : nullptr;
            HostImportEntry *hostEntry = locked ? acquireHostImportBuffer(sc, surf, baseAddr, surfAlloc) : nullptr;

            VkBuffer dstBuf = VK_NULL_HANDLE;
            bool usedHostDma = false;
            if (hostEntry != nullptr) {
                dstBuf = hostEntry->buffer;
                usedHostDma = true;
            } else if (ensureStageBuffer(sc, surfPitch * copyH)) {
                dstBuf = sc->stageBuf;
            }

            if (dstBuf != VK_NULL_HANDLE) {
                VkCommandBuffer fifoCb = usedHostDma
                    ? acquireCachedCopyCmdBufFrom(dev, sc->cmdPool, slot.cmdBuf, sc->fifoCopyCmdCache,
                                                  imgIdx, slot.image, dstBuf, copyW, copyH, rowPixels)
                    : (recordImageCopyToBuf(dev, slot.cmdBuf, slot.image, dstBuf, copyW, copyH, rowPixels, false), slot.cmdBuf);

                VkSemaphore stackSems[8];
                std::vector<VkSemaphore> heapSems;
                VkPipelineStageFlags stackStages[8];
                std::vector<VkPipelineStageFlags> heapStages;
                const uint32_t rawWaitCount = (s == 0) ? pPresentInfo->waitSemaphoreCount : 0U;
                uint32_t waitCount = 0;
                const VkSemaphore *waitSemsPtr = nullptr;
                VkPipelineStageFlags *waitStagesPtr = nullptr;
                if (rawWaitCount > 0) {
                    VkSemaphore *dstSems = (rawWaitCount <= 8U) ? stackSems : (heapSems.resize(rawWaitCount), heapSems.data());
                    waitStagesPtr = (rawWaitCount <= 8U) ? stackStages : (heapStages.resize(rawWaitCount), heapStages.data());
                    std::lock_guard<std::mutex> slk(dev->semLock);
                    for (uint32_t i = 0; i < rawWaitCount; ++i) {
                        VkSemaphore ws = pPresentInfo->pWaitSemaphores[i];
                        if (consumeVirtualAcquireSemLocked(dev, ws)) continue;
                        dstSems[waitCount] = ws;
                        waitStagesPtr[waitCount] = VK_PIPELINE_STAGE_TRANSFER_BIT;
                        ++waitCount;
                    }
                    waitSemsPtr = (waitCount > 0) ? dstSems : nullptr;
                    if (waitCount == 0) waitStagesPtr = nullptr;
                }

                VkSubmitInfo si {};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.waitSemaphoreCount = waitCount;
                si.pWaitSemaphores = waitSemsPtr;
                si.pWaitDstStageMask = waitStagesPtr;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &fifoCb;

                VkResult subRc = VK_SUCCESS;
                if (dev->hasPrivateCopyQueue) {
                    subRc = dev->queueSubmit(queue, 1, &si, slot.fence);
                } else {
                    std::lock_guard<std::mutex> qlock(dev->presentLock);
                    subRc = dev->queueSubmit(queue, 1, &si, slot.fence);
                }
                if (subRc == VK_SUCCESS) {
                    PresentJob job {};
                    job.slotIdx = imgIdx;
                    job.fence = slot.fence;
                    job.surf = surf;
                    CFRetain(surf);
                    job.drawable = drawable;
                    job.stageDst = usedHostDma ? nullptr : baseAddr;
                    job.stageBytes = usedHostDma ? 0 : (surfPitch * copyH);
                    job.locked = locked;
                    job.usedHostDma = usedHostDma;
                    job.copyW = copyW;
                    job.copyH = copyH;
                    job.tStart = t0;

                    if (sc->asyncPresent && usedHostDma) {
                        {
                            std::lock_guard<std::mutex> lk(sc->presMutex);
                            slot.fenceSubmitted = true;
                            slot.inPresenter = true;
                            sc->presQueue.push_back(std::move(job));
                        }
                        sc->presCv.notify_one();
                    } else {
                        finishPresentJob(sc, job);
                        slot.fenceSubmitted = false;
                    }
                } else {
                    if (locked) {
                        IOSurfaceUnlock(surf, 0, nullptr);
                    }
                    res = subRc;
                }
            } else {
                if (locked) {
                    IOSurfaceUnlock(surf, 0, nullptr);
                }
                [drawable present];
            }
        }

        if (res == VK_SUCCESS) {
            const VkExtent2D curExt = (((++sc->fifoExtentPollCounter & 15U) == 0U)
                ? (sc->cachedExtentPacked.store(packExtent(querySurfaceExtent(sc->surface)), std::memory_order_release),
                   unpackExtent(sc->cachedExtentPacked.load(std::memory_order_acquire)))
                : unpackExtent(sc->cachedExtentPacked.load(std::memory_order_acquire)));
            if (curExt.width != sc->extent.width || curExt.height != sc->extent.height) {
                res = VK_SUBOPTIMAL_KHR;
            }
        }
        if (pPresentInfo->pResults != nullptr) {
            pPresentInfo->pResults[s] = res;
        }
        if (res != VK_SUCCESS && overall == VK_SUCCESS) {
            overall = res;
        }
    }
    return overall;
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_GetDeviceGroupPresentCapabilitiesKHR(
    VkDevice, VkDeviceGroupPresentCapabilitiesKHR *pCaps) {
    if (pCaps == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    memset(pCaps->presentMask, 0, sizeof(pCaps->presentMask));
    pCaps->presentMask[0] = 1U;
    pCaps->modes = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_GetDeviceGroupSurfacePresentModesKHR(
    VkDevice, VkSurfaceKHR, VkDeviceGroupPresentModeFlagsKHR *pModes) {
    if (pModes != nullptr) {
        *pModes = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_GetPhysicalDevicePresentRectanglesKHR(
    VkPhysicalDevice, VkSurfaceKHR surface, uint32_t *pRectCount, VkRect2D *pRects) {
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
    pRects[0].offset = {0, 0};
    pRects[0].extent = querySurfaceExtent(surf);
    *pRectCount = 1;
    return VK_SUCCESS;
}

// ----------------------------------------------------------------------------
// Proc address dispatch
// ----------------------------------------------------------------------------
static PFN_vkVoidFunction lookupDeviceOverride(const char *pName) {
    if (pName == nullptr) return nullptr;
    if (strcmp(pName, "vkDestroyDevice") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_DestroyDevice);
    if (strcmp(pName, "vkDeviceWaitIdle") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_DeviceWaitIdle);
    if (strcmp(pName, "vkDestroySemaphore") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_DestroySemaphore);
    if (strcmp(pName, "vkGetDeviceQueue") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_GetDeviceQueue);
    if (strcmp(pName, "vkGetDeviceQueue2") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_GetDeviceQueue2);
    if (strcmp(pName, "vkQueueSubmit") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_QueueSubmit);
    if (strcmp(pName, "vkQueueSubmit2") == 0 || strcmp(pName, "vkQueueSubmit2KHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_QueueSubmit2);
    if (strcmp(pName, "vkQueueBindSparse") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_QueueBindSparse);
    if (strcmp(pName, "vkQueueWaitIdle") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_QueueWaitIdle);
    if (strcmp(pName, "vkCreateSwapchainKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_CreateSwapchainKHR);
    if (strcmp(pName, "vkDestroySwapchainKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_DestroySwapchainKHR);
    if (strcmp(pName, "vkGetSwapchainImagesKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_GetSwapchainImagesKHR);
    if (strcmp(pName, "vkAcquireNextImageKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_AcquireNextImageKHR);
    if (strcmp(pName, "vkAcquireNextImage2KHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_AcquireNextImage2KHR);
    if (strcmp(pName, "vkQueuePresentKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_QueuePresentKHR);
    if (strcmp(pName, "vkGetDeviceGroupPresentCapabilitiesKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_GetDeviceGroupPresentCapabilitiesKHR);
    if (strcmp(pName, "vkGetDeviceGroupSurfacePresentModesKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_GetDeviceGroupSurfacePresentModesKHR);
    return nullptr;
}

static VKAPI_ATTR VkResult VKAPI_CALL bridge_EnumerateInstanceLayerProperties(
    uint32_t *pPropertyCount, VkLayerProperties *) {
    if (pPropertyCount != nullptr) {
        *pPropertyCount = 0;
    }
    return VK_SUCCESS;
}

static PFN_vkVoidFunction lookupInstanceOverride(const char *pName) {
    if (pName == nullptr) return nullptr;
    if (strcmp(pName, "vkEnumerateInstanceLayerProperties") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_EnumerateInstanceLayerProperties);
    if (strcmp(pName, "vkEnumerateInstanceExtensionProperties") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_EnumerateInstanceExtensionProperties);
    if (strcmp(pName, "vkCreateInstance") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_CreateInstance);
    if (strcmp(pName, "vkDestroyInstance") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_DestroyInstance);
    if (strcmp(pName, "vkEnumeratePhysicalDevices") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_EnumeratePhysicalDevices);
    if (strcmp(pName, "vkEnumeratePhysicalDeviceGroups") == 0 ||
        strcmp(pName, "vkEnumeratePhysicalDeviceGroupsKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_EnumeratePhysicalDeviceGroups);
    if (strcmp(pName, "vkEnumerateDeviceExtensionProperties") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_EnumerateDeviceExtensionProperties);
    if (strcmp(pName, "vkCreateDevice") == 0) return reinterpret_cast<PFN_vkVoidFunction>(&bridge_CreateDevice);
    if (strcmp(pName, "vkCreateMetalSurfaceEXT") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_CreateMetalSurfaceEXT);
    if (strcmp(pName, "vkCreateMacOSSurfaceMVK") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_CreateMacOSSurfaceMVK);
    if (strcmp(pName, "vkCreateHeadlessSurfaceEXT") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_CreateHeadlessSurfaceEXT);
    if (strcmp(pName, "vkDestroySurfaceKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_DestroySurfaceKHR);
    if (strcmp(pName, "vkGetPhysicalDeviceSurfaceSupportKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_GetPhysicalDeviceSurfaceSupportKHR);
    if (strcmp(pName, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_GetPhysicalDeviceSurfaceCapabilitiesKHR);
    if (strcmp(pName, "vkGetPhysicalDeviceSurfaceCapabilities2KHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_GetPhysicalDeviceSurfaceCapabilities2KHR);
    if (strcmp(pName, "vkGetPhysicalDeviceSurfaceFormatsKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_GetPhysicalDeviceSurfaceFormatsKHR);
    if (strcmp(pName, "vkGetPhysicalDeviceSurfaceFormats2KHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_GetPhysicalDeviceSurfaceFormats2KHR);
    if (strcmp(pName, "vkGetPhysicalDeviceSurfacePresentModesKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_GetPhysicalDeviceSurfacePresentModesKHR);
    if (strcmp(pName, "vkGetPhysicalDevicePresentRectanglesKHR") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&bridge_GetPhysicalDevicePresentRectanglesKHR);
    return nullptr;
}

} // namespace

// ============================================================================
// Public Vulkan / ICD exports
// ============================================================================
extern "C" {

__attribute__((visibility("default")))
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char *pName) {
    if (pName == nullptr) {
        return nullptr;
    }
    if (strcmp(pName, "vkGetDeviceProcAddr") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(&vkGetDeviceProcAddr);
    }
    if (auto ov = lookupDeviceOverride(pName)) {
        return ov;
    }
    if (DeviceState *dev = findDev(device)) {
        if (dev->gdpa) {
            return dev->gdpa(device, pName);
        }
    }
    if (ensureBackendLoaded() && gBackendGDPA) {
        return gBackendGDPA(device, pName);
    }
    return nullptr;
}

__attribute__((visibility("default")))
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char *pName) {
    if (pName == nullptr) {
        return nullptr;
    }
    if (strcmp(pName, "vkGetInstanceProcAddr") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(&vkGetInstanceProcAddr);
    }
    if (strcmp(pName, "vkGetDeviceProcAddr") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(&vkGetDeviceProcAddr);
    }
    if (auto ov = lookupInstanceOverride(pName)) {
        return ov;
    }
    if (instance != VK_NULL_HANDLE) {
        if (auto dov = lookupDeviceOverride(pName)) {
            return dov;
        }
    }
    if (!ensureBackendLoaded()) {
        return nullptr;
    }
    return gBackendGIPA(instance, pName);
}

__attribute__((visibility("default")))
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName) {
    return vkGetInstanceProcAddr(instance, pName);
}

__attribute__((visibility("default")))
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetPhysicalDeviceProcAddr(VkInstance instance, const char *pName) {
    if (pName == nullptr) {
        return nullptr;
    }
    if (auto ov = lookupInstanceOverride(pName)) {
        return ov;
    }
    if (!ensureBackendLoaded()) {
        return nullptr;
    }
    return gBackendGIPA(instance, pName);
}

__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t *pSupportedVersion) {
    if (pSupportedVersion == nullptr) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (*pSupportedVersion > 7U) {
        *pSupportedVersion = 7U;
    }
    return VK_SUCCESS;
}

// Direct C exports for apps/loaders (e.g. LWJGL) that dlsym top-level functions directly
__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL vkCreateInstance(
    const VkInstanceCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator, VkInstance *pInstance) {
    return bridge_CreateInstance(pCreateInfo, pAllocator, pInstance);
}

__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceExtensionProperties(
    const char *pLayerName, uint32_t *pPropertyCount, VkExtensionProperties *pProperties) {
    return bridge_EnumerateInstanceExtensionProperties(pLayerName, pPropertyCount, pProperties);
}

__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceVersion(uint32_t *pApiVersion) {
    auto fn = loadInstFn<PFN_vkEnumerateInstanceVersion>(VK_NULL_HANDLE, "vkEnumerateInstanceVersion");
    if (fn != nullptr) {
        return fn(pApiVersion);
    }
    if (pApiVersion != nullptr) {
        *pApiVersion = VK_API_VERSION_1_3;
    }
    return VK_SUCCESS;
}

__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL vkCreateMetalSurfaceEXT(
    VkInstance instance, const VkMetalSurfaceCreateInfoEXT *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkSurfaceKHR *pSurface) {
    return bridge_CreateMetalSurfaceEXT(instance, pCreateInfo, pAllocator, pSurface);
}

__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL vkCreateMacOSSurfaceMVK(
    VkInstance instance, const VkMacOSSurfaceCreateInfoMVK *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkSurfaceKHR *pSurface) {
    return bridge_CreateMacOSSurfaceMVK(instance, pCreateInfo, pAllocator, pSurface);
}

} // extern "C"

namespace {
// Compatibility probe exports for libnvk_zink's direct zero-CPU-copy CAMetalLayer presenter.
// Allows Zink to render into regular Gallium offscreen VRAM render targets and stream
// finished frames directly onto CAMetalLayer via the hardware Async Copy Engine without
// Kopper per-frame swapchain acquire/semaphore/queue lockstep.
struct DirectCopyCmdEntry {
    VkImage srcImage = VK_NULL_HANDLE;
    VkImageLayout srcLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkBuffer dstBuf = VK_NULL_HANDLE;
    uint32_t copyW = 0;
    uint32_t copyH = 0;
    uint32_t rowPixels = 0;
    VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
};

struct DirectPresentJob {
    VkImage srcImage = VK_NULL_HANDLE;
    VkImageLayout srcLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    VkSemaphore timelineSem = VK_NULL_HANDLE;
    uint64_t timelineVal = 0;
    volatile uint32_t *busyFlag = nullptr;
};

struct DirectPresenterState {
    DeviceState *dev = nullptr;
    CAMetalLayer *layer = nil;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t bpp = 4U;
    int swapInterval = 0;
    uint64_t paceUs = 0;

    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer fallbackCb = VK_NULL_HANDLE;
    VkFence copyFence = VK_NULL_HANDLE;
    bool copyFenceSubmitted = false;
    std::vector<DirectCopyCmdEntry> cmdCache;
    std::vector<HostImportEntry> hostCache;
    uint64_t frameSeq = 0;

    VkBuffer stageBuf = VK_NULL_HANDLE;
    VkDeviceMemory stageMem = VK_NULL_HANDLE;
    void *stagePtr = nullptr;
    size_t stageSize = 0;

    std::mutex mtx;
    std::condition_variable cv;
    bool hasPending = false;
    bool presenterWaiting = false;
    bool presenting = false;
    bool stop = false;
    DirectPresentJob pending {};
    std::chrono::steady_clock::time_point lastPresentTime {};
    bool hasLastPresent = false;
    std::thread worker;
};

static HostImportEntry *directAcquireHostBuf(DirectPresenterState *p, IOSurfaceRef surf, void *baseAddr, size_t allocSize) {
    DeviceState *dev = p->dev;
    const bool useDarwinStagedFd = (gStageUserptrFd != nullptr && gUnstageFd != nullptr);
    if (!dev->hasExternalHostMem || (!useDarwinStagedFd && dev->getMemHostPtrProps == nullptr) || baseAddr == nullptr || allocSize == 0) {
        return nullptr;
    }
    if ((reinterpret_cast<uintptr_t>(baseAddr) & 4095ULL) != 0) {
        return nullptr;
    }
    const IOSurfaceID sid = IOSurfaceGetID(surf);
    const size_t alignedSize = (allocSize + 4095ULL) & ~4095ULL;

    for (auto &e : p->hostCache) {
        if (e.sid == sid && e.baseAddr == baseAddr && e.allocSize >= alignedSize) {
            e.lastUsedSeq = p->frameSeq;
            return &e;
        }
    }

    if (p->hostCache.size() >= kMaxHostCacheEntries) {
        if (p->copyFenceSubmitted && p->copyFence != VK_NULL_HANDLE) {
            dev->waitForFences(dev->device, 1, &p->copyFence, VK_TRUE, 2000000000ULL);
            p->copyFenceSubmitted = false;
        }
        auto oldest = std::min_element(p->hostCache.begin(), p->hostCache.end(),
                                       [](const HostImportEntry &a, const HostImportEntry &b) {
                                           return a.lastUsedSeq < b.lastUsedSeq;
                                       });
        if (oldest != p->hostCache.end()) {
            VkBuffer evictedBuf = oldest->buffer;
            for (auto cit = p->cmdCache.begin(); cit != p->cmdCache.end();) {
                if (cit->dstBuf == evictedBuf) {
                    if (cit->cmdBuf != VK_NULL_HANDLE && dev->freeCmdBufs != nullptr) {
                        dev->freeCmdBufs(dev->device, p->cmdPool, 1, &cit->cmdBuf);
                    }
                    cit = p->cmdCache.erase(cit);
                } else {
                    ++cit;
                }
            }
            if (oldest->buffer != VK_NULL_HANDLE) dev->destroyBuffer(dev->device, oldest->buffer, nullptr);
            if (oldest->memory != VK_NULL_HANDLE) dev->freeMem(dev->device, oldest->memory, nullptr);
            p->hostCache.erase(oldest);
        }
    }

    VkExternalMemoryBufferCreateInfo extBuf {};
    extBuf.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    extBuf.handleTypes = useDarwinStagedFd
                             ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
                             : VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

    VkBufferCreateInfo bci {};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &extBuf;
    bci.size = alignedSize;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buf = VK_NULL_HANDLE;
    if (dev->createBuffer(dev->device, &bci, nullptr, &buf) != VK_SUCCESS) return nullptr;

    VkMemoryRequirements memReq {};
    dev->getBufMemReq(dev->device, buf, &memReq);

    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (useDarwinStagedFd) {
        uint32_t gartBits = 0;
        for (uint32_t t = 0; t < dev->memProps.memoryTypeCount; ++t) {
            const VkMemoryPropertyFlags pf = dev->memProps.memoryTypes[t].propertyFlags;
            if ((pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && !(pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                gartBits |= (1U << t);
            }
        }
        const uint32_t combinedBits = memReq.memoryTypeBits & (gartBits ? gartBits : memReq.memoryTypeBits);
        uint32_t memType = findMemoryType(dev->memProps, combinedBits, 0, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (memType == UINT32_MAX) memType = findMemoryType(dev->memProps, combinedBits, 0, 0);
        if (memType == UINT32_MAX) {
            dev->destroyBuffer(dev->device, buf, nullptr);
            return nullptr;
        }
        const int importFd = gStageUserptrFd(baseAddr, alignedSize);
        if (importFd < 0) {
            dev->destroyBuffer(dev->device, buf, nullptr);
            return nullptr;
        }
        VkImportMemoryFdInfoKHR fdInfo {};
        fdInfo.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
        fdInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        fdInfo.fd = importFd;

        VkMemoryAllocateInfo mai {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &fdInfo;
        mai.allocationSize = std::max<VkDeviceSize>(alignedSize, memReq.size);
        mai.memoryTypeIndex = memType;

        if (dev->allocMem(dev->device, &mai, nullptr, &mem) != VK_SUCCESS) {
            gUnstageFd(importFd);
            dev->destroyBuffer(dev->device, buf, nullptr);
            return nullptr;
        }
        if (dev->bindBufMem(dev->device, buf, mem, 0) != VK_SUCCESS) {
            dev->freeMem(dev->device, mem, nullptr);
            dev->destroyBuffer(dev->device, buf, nullptr);
            return nullptr;
        }
    } else {
        VkMemoryHostPointerPropertiesEXT hostProps {};
        hostProps.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
        if (dev->getMemHostPtrProps(dev->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                    baseAddr, &hostProps) != VK_SUCCESS) {
            dev->destroyBuffer(dev->device, buf, nullptr);
            return nullptr;
        }

        const uint32_t combinedBits = memReq.memoryTypeBits & hostProps.memoryTypeBits;
        uint32_t memType = findMemoryType(dev->memProps, combinedBits, 0, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (memType == UINT32_MAX) memType = findMemoryType(dev->memProps, combinedBits, 0, 0);
        if (memType == UINT32_MAX) {
            dev->destroyBuffer(dev->device, buf, nullptr);
            return nullptr;
        }

        VkImportMemoryHostPointerInfoEXT importInfo {};
        importInfo.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
        importInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        importInfo.pHostPointer = baseAddr;

        VkMemoryAllocateInfo mai {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &importInfo;
        mai.allocationSize = std::max<VkDeviceSize>(alignedSize, memReq.size);
        mai.memoryTypeIndex = memType;

        if (dev->allocMem(dev->device, &mai, nullptr, &mem) != VK_SUCCESS ||
            dev->bindBufMem(dev->device, buf, mem, 0) != VK_SUCCESS) {
            if (mem != VK_NULL_HANDLE) dev->freeMem(dev->device, mem, nullptr);
            dev->destroyBuffer(dev->device, buf, nullptr);
            return nullptr;
        }
    }

    HostImportEntry entry {};
    entry.sid = sid;
    entry.baseAddr = baseAddr;
    entry.allocSize = alignedSize;
    entry.buffer = buf;
    entry.memory = mem;
    entry.lastUsedSeq = p->frameSeq;
    p->hostCache.push_back(entry);
    return &p->hostCache.back();
}

static bool directEnsureStageBuf(DirectPresenterState *p, size_t needed) {
    DeviceState *dev = p->dev;
    if (p->stageBuf != VK_NULL_HANDLE && p->stageSize >= needed) return true;
    if (p->stageBuf != VK_NULL_HANDLE) {
        if (p->stagePtr) { dev->unmapMem(dev->device, p->stageMem); p->stagePtr = nullptr; }
        dev->destroyBuffer(dev->device, p->stageBuf, nullptr);
        dev->freeMem(dev->device, p->stageMem, nullptr);
        p->stageBuf = VK_NULL_HANDLE;
        p->stageMem = VK_NULL_HANDLE;
        p->stageSize = 0;
    }
    VkBufferCreateInfo bci {};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = needed;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (dev->createBuffer(dev->device, &bci, nullptr, &p->stageBuf) != VK_SUCCESS) return false;
    VkMemoryRequirements req {};
    dev->getBufMemReq(dev->device, p->stageBuf, &req);
    uint32_t mt = findMemoryType(dev->memProps, req.memoryTypeBits,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (mt == UINT32_MAX) {
        dev->destroyBuffer(dev->device, p->stageBuf, nullptr);
        p->stageBuf = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryAllocateInfo mai {};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (dev->allocMem(dev->device, &mai, nullptr, &p->stageMem) != VK_SUCCESS ||
        dev->bindBufMem(dev->device, p->stageBuf, p->stageMem, 0) != VK_SUCCESS ||
        dev->mapMem(dev->device, p->stageMem, 0, req.size, 0, &p->stagePtr) != VK_SUCCESS) {
        if (p->stageMem != VK_NULL_HANDLE) dev->freeMem(dev->device, p->stageMem, nullptr);
        dev->destroyBuffer(dev->device, p->stageBuf, nullptr);
        p->stageBuf = VK_NULL_HANDLE;
        p->stageMem = VK_NULL_HANDLE;
        p->stagePtr = nullptr;
        return false;
    }
    p->stageSize = needed;
    return true;
}

static void recordDirectImageCopy(DeviceState *dev,
                                  VkCommandBuffer cmdBuf,
                                  VkImage image,
                                  VkImageLayout srcLayout,
                                  VkBuffer dstBuf,
                                  uint32_t copyW,
                                  uint32_t copyH,
                                  uint32_t rowPixels,
                                  bool reusable) {
    dev->resetCmdBuf(cmdBuf, 0);
    VkCommandBufferBeginInfo bi {};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = reusable ? VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT : VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    dev->beginCmdBuf(cmdBuf, &bi);

    const bool xferOnly = dev->copyQueueIsTransferOnly;
    const bool needTrans = (srcLayout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
                            srcLayout != VK_IMAGE_LAYOUT_GENERAL);
    const VkImageLayout copyLayout = needTrans ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : srcLayout;

    if (needTrans) {
        VkImageMemoryBarrier toSrc {};
        toSrc.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        toSrc.srcAccessMask = xferOnly ? 0 : (VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        toSrc.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        toSrc.oldLayout = srcLayout;
        toSrc.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        toSrc.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toSrc.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toSrc.image = image;
        toSrc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        dev->cmdBarrier(cmdBuf,
                        xferOnly ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                                 : (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT),
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0, 0, nullptr, 0, nullptr, 1, &toSrc);
    }

    VkBufferImageCopy reg {};
    reg.bufferOffset = 0;
    reg.bufferRowLength = rowPixels;
    reg.bufferImageHeight = copyH;
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    reg.imageOffset = {0, 0, 0};
    reg.imageExtent = {copyW, copyH, 1};
    dev->cmdCopyImgToBuf(cmdBuf, image, copyLayout, dstBuf, 1, &reg);

    if (needTrans) {
        VkImageMemoryBarrier back {};
        back.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        back.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        back.dstAccessMask = xferOnly ? 0 : (VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        back.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        back.newLayout = srcLayout;
        back.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        back.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        back.image = image;
        back.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        dev->cmdBarrier(cmdBuf,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        xferOnly ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT
                                 : (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT),
                        0, 0, nullptr, 0, nullptr, 1, &back);
    }

    dev->endCmdBuf(cmdBuf);
}

static VkCommandBuffer directAcquireCopyCb(DirectPresenterState *p,
                                           VkImage srcImage,
                                           VkImageLayout srcLayout,
                                           VkBuffer dstBuf,
                                           uint32_t copyW,
                                           uint32_t copyH,
                                           uint32_t rowPixels) {
    for (const auto &e : p->cmdCache) {
        if (e.srcImage == srcImage && e.srcLayout == srcLayout && e.dstBuf == dstBuf &&
            e.copyW == copyW && e.copyH == copyH && e.rowPixels == rowPixels) {
            return e.cmdBuf;
        }
    }
    DeviceState *dev = p->dev;
    if (p->cmdPool != VK_NULL_HANDLE && p->cmdCache.size() < 64U) {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai {};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = p->cmdPool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (dev->allocCmdBufs(dev->device, &cbai, &cb) == VK_SUCCESS && cb != VK_NULL_HANDLE) {
            recordDirectImageCopy(dev, cb, srcImage, srcLayout, dstBuf, copyW, copyH, rowPixels, true);
            p->cmdCache.push_back({srcImage, srcLayout, dstBuf, copyW, copyH, rowPixels, cb});
            return cb;
        }
    }
    recordDirectImageCopy(dev, p->fallbackCb, srcImage, srcLayout, dstBuf, copyW, copyH, rowPixels, false);
    return p->fallbackCb;
}

static void directExecutePresent(DirectPresenterState *p, const DirectPresentJob &job) {
    DeviceState *dev = p->dev;
    if (p->layer == nil || job.srcImage == VK_NULL_HANDLE || job.width == 0 || job.height == 0) {
        if (job.busyFlag) __atomic_store_n(job.busyFlag, 0u, __ATOMIC_RELEASE);
        return;
    }

    @autoreleasepool {
        CAMetalLayer *layer = p->layer;
        if (static_cast<uint32_t>(layer.drawableSize.width + 0.5) != job.width ||
            static_cast<uint32_t>(layer.drawableSize.height + 0.5) != job.height) {
            layer.drawableSize = CGSizeMake(job.width, job.height);
        }
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        if (drawable == nil) {
            if (job.busyFlag) __atomic_store_n(job.busyFlag, 0u, __ATOMIC_RELEASE);
            return;
        }

        id<MTLTexture> tex = drawable.texture;
        IOSurfaceRef surf = tex ? tex.iosurface : nullptr;
        ++p->frameSeq;

        if (surf != nullptr && p->fallbackCb != VK_NULL_HANDLE && p->copyFence != VK_NULL_HANDLE) {
            const size_t surfW = IOSurfaceGetWidth(surf);
            const size_t surfH = IOSurfaceGetHeight(surf);
            const size_t surfPitch = IOSurfaceGetBytesPerRow(surf);
            const size_t surfAlloc = IOSurfaceGetAllocSize(surf);
            const uint32_t copyW = std::min<uint32_t>(job.width, static_cast<uint32_t>(surfW));
            const uint32_t copyH = std::min<uint32_t>(job.height, static_cast<uint32_t>(surfH));
            const uint32_t rowPixels = static_cast<uint32_t>(surfPitch / p->bpp);

            if (copyW > 0 && copyH > 0 && rowPixels >= copyW) {
                const bool locked = (IOSurfaceLock(surf, 0, nullptr) == kIOReturnSuccess);
                void *baseAddr = locked ? IOSurfaceGetBaseAddress(surf) : nullptr;
                HostImportEntry *hostEntry = locked ? directAcquireHostBuf(p, surf, baseAddr, surfAlloc) : nullptr;

                VkBuffer dstBuf = VK_NULL_HANDLE;
                bool usedHostDma = false;
                if (hostEntry != nullptr) {
                    dstBuf = hostEntry->buffer;
                    usedHostDma = true;
                } else if (directEnsureStageBuf(p, surfPitch * copyH)) {
                    dstBuf = p->stageBuf;
                }

                if (dstBuf != VK_NULL_HANDLE) {
                    VkCommandBuffer cb = usedHostDma
                        ? directAcquireCopyCb(p, job.srcImage, job.srcLayout, dstBuf, copyW, copyH, rowPixels)
                        : (recordDirectImageCopy(dev, p->fallbackCb, job.srcImage, job.srcLayout,
                                                 dstBuf, copyW, copyH, rowPixels, false), p->fallbackCb);
                    dev->resetFences(dev->device, 1, &p->copyFence);

                    VkTimelineSemaphoreSubmitInfo tlWait {};
                    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
                    VkSubmitInfo si {};
                    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    si.commandBufferCount = 1;
                    si.pCommandBuffers = &cb;
                    if (job.timelineSem != VK_NULL_HANDLE && job.timelineVal > 0) {
                        tlWait.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                        tlWait.waitSemaphoreValueCount = 1;
                        tlWait.pWaitSemaphoreValues = &job.timelineVal;
                        si.pNext = &tlWait;
                        si.waitSemaphoreCount = 1;
                        si.pWaitSemaphores = &job.timelineSem;
                        si.pWaitDstStageMask = &waitStage;
                    }

                    VkResult subRc = VK_ERROR_DEVICE_LOST;
                    if (dev->hasPrivateCopyQueue && dev->copyQueue != VK_NULL_HANDLE) {
                        std::lock_guard<std::mutex> clk(dev->copyQueueLock);
                        subRc = dev->queueSubmit(dev->copyQueue, 1, &si, p->copyFence);
                    } else if (dev->presentQueue != VK_NULL_HANDLE) {
                        std::lock_guard<std::mutex> qlk(dev->presentLock);
                        subRc = dev->queueSubmit(dev->presentQueue, 1, &si, p->copyFence);
                    }

                    if (subRc == VK_SUCCESS) {
                        p->copyFenceSubmitted = true;
                        dev->waitForFences(dev->device, 1, &p->copyFence, VK_TRUE, 2000000000ULL);
                        p->copyFenceSubmitted = false;
                        if (!usedHostDma && baseAddr != nullptr && p->stagePtr != nullptr) {
                            memcpy(baseAddr, p->stagePtr, surfPitch * copyH);
                        }
                    }
                }
                if (locked) {
                    IOSurfaceUnlock(surf, 0, nullptr);
                }
            }
        }

        // Release slot immediately after GPU DMA finishes (before QuartzCore present latency)
        if (job.busyFlag) {
            __atomic_store_n(job.busyFlag, 0u, __ATOMIC_RELEASE);
        }

        if (dev->forceMetalCommit && dev->mtlQueue != nil) {
            id<MTLCommandBuffer> cb = [dev->mtlQueue commandBuffer];
            [cb presentDrawable:drawable];
            [cb commit];
        } else {
            [drawable present];
        }
        drawable = nil;
    }
}

static void directPresenterWorkerMain(DirectPresenterState *p) {
    for (;;) {
        DirectPresentJob job {};
        {
            std::unique_lock<std::mutex> lk(p->mtx);
            p->presenterWaiting = true;
            p->cv.wait(lk, [p] { return p->stop || p->hasPending; });
            p->presenterWaiting = false;
            if (p->stop && !p->hasPending) {
                break;
            }
            if (!p->stop && p->swapInterval == 0 && p->paceUs > 0 && p->hasLastPresent) {
                const auto nextDue = p->lastPresentTime + std::chrono::microseconds(p->paceUs);
                if (std::chrono::steady_clock::now() < nextDue) {
                    p->cv.wait_until(lk, nextDue, [p] { return p->stop; });
                }
            }
            if (!p->hasPending) {
                if (p->stop) break;
                continue;
            }
            job = p->pending;
            p->hasPending = false;
            p->presenting = true;
        }

        directExecutePresent(p, job);

        {
            std::lock_guard<std::mutex> lk(p->mtx);
            p->lastPresentTime = std::chrono::steady_clock::now();
            p->hasLastPresent = true;
            p->presenting = false;
        }
        p->cv.notify_all();
    }
}

} // namespace

extern "C" {

__attribute__((visibility("default")))
void *nvk_wsi_direct_create(VkDevice device, void *ca_metal_layer,
                            uint32_t width, uint32_t height,
                            VkFormat format, int swap_interval) {
    DeviceState *dev = findDev(device);
    if (dev == nullptr || ca_metal_layer == nullptr) return nullptr;
    @autoreleasepool {
        CAMetalLayer *layer = resolveMetalLayer((__bridge id)ca_metal_layer, nullptr, nullptr);
        if (layer == nil) return nullptr;

        auto *p = new DirectPresenterState();
        p->dev = dev;
        p->layer = layer;
        p->width = width ? width : 1280U;
        p->height = height ? height : 720U;
        p->swapInterval = swap_interval > 0 ? swap_interval : 0;
        p->paceUs = detectMailboxMinUs();

        const MTLPixelFormat mtlFmt = vkFormatToMetal(format, &p->bpp);
        if (dev->mtlDevice != nil && layer.device != dev->mtlDevice) {
            layer.device = dev->mtlDevice;
        }
        layer.pixelFormat = mtlFmt;
        layer.framebufferOnly = NO;
        layer.maximumDrawableCount = 3;
        layer.allowsNextDrawableTimeout = YES;
        layer.drawableSize = CGSizeMake(p->width, p->height);
        layer.displaySyncEnabled = (p->swapInterval > 0);

        VkCommandPoolCreateInfo cpci {};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = dev->copyQueueFamily;
        VkCommandBufferAllocateInfo cbai {};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkFenceCreateInfo fci {};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (dev->createCmdPool(dev->device, &cpci, nullptr, &p->cmdPool) != VK_SUCCESS ||
            (cbai.commandPool = p->cmdPool, dev->allocCmdBufs(dev->device, &cbai, &p->fallbackCb) != VK_SUCCESS) ||
            dev->createFence(dev->device, &fci, nullptr, &p->copyFence) != VK_SUCCESS) {
            if (p->copyFence != VK_NULL_HANDLE) dev->destroyFence(dev->device, p->copyFence, nullptr);
            if (p->cmdPool != VK_NULL_HANDLE) dev->destroyCmdPool(dev->device, p->cmdPool, nullptr);
            p->layer = nil;
            delete p;
            return nullptr;
        }
        p->worker = std::thread(directPresenterWorkerMain, p);
        return p;
    }
}

__attribute__((visibility("default")))
void nvk_wsi_direct_drain(void *vp) {
    if (!vp) return;
    auto *p = static_cast<DirectPresenterState *>(vp);
    std::unique_lock<std::mutex> lk(p->mtx);
    p->cv.wait(lk, [p] { return !p->hasPending && !p->presenting; });
}

__attribute__((visibility("default")))
void nvk_wsi_direct_destroy(void *vp) {
    if (!vp) return;
    auto *p = static_cast<DirectPresenterState *>(vp);
    {
        std::lock_guard<std::mutex> lk(p->mtx);
        if (p->hasPending && p->pending.busyFlag) {
            __atomic_store_n(p->pending.busyFlag, 0u, __ATOMIC_RELEASE);
            p->pending.busyFlag = nullptr;
        }
        p->hasPending = false;
        p->stop = true;
    }
    p->cv.notify_all();
    if (p->worker.joinable()) p->worker.join();

    DeviceState *dev = p->dev;
    if (dev != nullptr) {
        if (p->copyFence != VK_NULL_HANDLE) {
            if (p->copyFenceSubmitted) {
                dev->waitForFences(dev->device, 1, &p->copyFence, VK_TRUE, 2000000000ULL);
            }
            dev->destroyFence(dev->device, p->copyFence, nullptr);
        }
        p->cmdCache.clear();
        if (p->cmdPool != VK_NULL_HANDLE) {
            dev->destroyCmdPool(dev->device, p->cmdPool, nullptr);
        }
        for (auto &e : p->hostCache) {
            if (e.buffer != VK_NULL_HANDLE) dev->destroyBuffer(dev->device, e.buffer, nullptr);
            if (e.memory != VK_NULL_HANDLE) dev->freeMem(dev->device, e.memory, nullptr);
        }
        p->hostCache.clear();
        if (p->stageBuf != VK_NULL_HANDLE) {
            if (p->stagePtr) dev->unmapMem(dev->device, p->stageMem);
            dev->destroyBuffer(dev->device, p->stageBuf, nullptr);
            dev->freeMem(dev->device, p->stageMem, nullptr);
        }
    }
    @autoreleasepool {
        p->layer = nil;
    }
    delete p;
}

__attribute__((visibility("default")))
void nvk_wsi_direct_set_swap_interval(void *vp, int swap_interval) {
    if (!vp) return;
    auto *p = static_cast<DirectPresenterState *>(vp);
    const int si = swap_interval > 0 ? swap_interval : 0;
    {
        std::lock_guard<std::mutex> lk(p->mtx);
        p->swapInterval = si;
    }
    @autoreleasepool {
        if (p->layer != nil) {
            p->layer.displaySyncEnabled = (si > 0);
        }
    }
}

__attribute__((visibility("default")))
void nvk_wsi_direct_resize(void *vp, uint32_t width, uint32_t height) {
    if (!vp || width == 0 || height == 0) return;
    auto *p = static_cast<DirectPresenterState *>(vp);
    nvk_wsi_direct_drain(vp);
    {
        std::lock_guard<std::mutex> lk(p->mtx);
        p->width = width;
        p->height = height;
        // Clear cached copy command buffers because VkImages are recreated on resize.
        DeviceState *dev = p->dev;
        if (dev != nullptr && p->cmdPool != VK_NULL_HANDLE) {
            for (auto &e : p->cmdCache) {
                if (e.cmdBuf != VK_NULL_HANDLE && dev->freeCmdBufs != nullptr) {
                    dev->freeCmdBufs(dev->device, p->cmdPool, 1, &e.cmdBuf);
                }
            }
        }
        p->cmdCache.clear();
    }
    @autoreleasepool {
        if (p->layer != nil) {
            p->layer.drawableSize = CGSizeMake(width, height);
        }
    }
}

__attribute__((visibility("default")))
uint64_t nvk_wsi_direct_get_pace_us(void *vp) {
    if (!vp) return 6000ULL;
    auto *p = static_cast<DirectPresenterState *>(vp);
    return p->paceUs;
}

__attribute__((visibility("default")))
bool nvk_wsi_direct_present(void *vp,
                            VkImage src_image,
                            VkImageLayout src_layout,
                            uint32_t width, uint32_t height,
                            VkSemaphore timeline_sem,
                            uint64_t timeline_val,
                            volatile uint32_t *busy_flag,
                            bool sync_now) {
    if (!vp || src_image == VK_NULL_HANDLE || src_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        if (busy_flag) __atomic_store_n(busy_flag, 0u, __ATOMIC_RELEASE);
        return false;
    }
    auto *p = static_cast<DirectPresenterState *>(vp);
    DirectPresentJob job {};
    job.srcImage = src_image;
    job.srcLayout = src_layout;
    job.width = width;
    job.height = height;
    job.timelineSem = timeline_sem;
    job.timelineVal = timeline_val;
    job.busyFlag = busy_flag;

    if (sync_now || p->swapInterval > 0) {
        nvk_wsi_direct_drain(vp);
        directExecutePresent(p, job);
        {
            std::lock_guard<std::mutex> lk(p->mtx);
            p->lastPresentTime = std::chrono::steady_clock::now();
            p->hasLastPresent = true;
        }
        return true;
    }

    bool shouldNotify = false;
    {
        std::lock_guard<std::mutex> lk(p->mtx);
        if (p->hasPending && p->pending.busyFlag && p->pending.busyFlag != busy_flag) {
            __atomic_store_n(p->pending.busyFlag, 0u, __ATOMIC_RELEASE);
        }
        const bool wasEmpty = !p->hasPending;
        p->pending = job;
        p->hasPending = true;
        shouldNotify = wasEmpty && p->presenterWaiting;
    }
    if (shouldNotify)
        p->cv.notify_one();
    return true;
}

__attribute__((visibility("default")))
void nvkbridgeSetPresentObserver(void *) {}

__attribute__((visibility("default")))
int nvkbridgeGetStats(void *out, size_t len) {
    if (out != nullptr && len > 0) memset(out, 0, len);
    return 0;
}

__attribute__((visibility("default")))
int nvkbridgeGetPresentStats(void *out, size_t len) {
    if (out != nullptr && len > 0) memset(out, 0, len);
    return 0;
}

} // extern "C"
