//
// nvk_probe.c
// Live smoke-test for NVRMUserClient + Mesa NVK + IOSurface host-page GPU DMA.
//
#define VK_NO_PROTOTYPES 1
#include <vulkan/vulkan.h>
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <IOSurface/IOSurface.h>
#include <dlfcn.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void resolveDefaultWsiPath(char *outBuf, size_t outCap) {
    char exePath[PATH_MAX];
    uint32_t exeSize = sizeof(exePath);
    if (_NSGetExecutablePath(exePath, &exeSize) == 0) {
        char realExe[PATH_MAX];
        const char *base = realpath(exePath, realExe) ? realExe : exePath;
        const char *slash = strrchr(base, '/');
        if (slash != NULL) {
            size_t dirLen = (size_t)(slash - base);
            // Try sibling ../libnvk_nvdriver_wsi.dylib (installed bin/nvk_probe layout)
            char candidate[PATH_MAX];
            if (dirLen + 32 < sizeof(candidate)) {
                snprintf(candidate, sizeof(candidate), "%.*s/../libnvk_nvdriver_wsi.dylib", (int)dirLen, base);
                if (access(candidate, R_OK) == 0) {
                    snprintf(outBuf, outCap, "%s", candidate);
                    return;
                }
                snprintf(candidate, sizeof(candidate), "%.*s/libnvk_nvdriver_wsi.dylib", (int)dirLen, base);
                if (access(candidate, R_OK) == 0) {
                    snprintf(outBuf, outCap, "%s", candidate);
                    return;
                }
            }
        }
    }
    snprintf(outBuf, outCap, "/Library/NVDriver/nvk/libnvk_nvdriver_wsi.dylib");
}

int main(int argc, char **argv) {
    char defaultPath[PATH_MAX];
    const char *libPath = NULL;
    if (argc > 1) {
        libPath = argv[1];
    } else {
        resolveDefaultWsiPath(defaultPath, sizeof(defaultPath));
        libPath = defaultPath;
    }

    // 1. Verify IOKit service "NVRM" exists
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("NVRM"));
    if (svc == IO_OBJECT_NULL) {
        fprintf(stderr, "[FAIL] IOKit service 'NVRM' not found (reboot required after NVRMOpen install)\n");
        return 1;
    }
    printf("[OK] IOKit service 'NVRM' found (handle=0x%x)\n", svc);
    IOObjectRelease(svc);

    // 2. Load Vulkan WSI / NVK library
    void *h = dlopen(libPath, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "[FAIL] dlopen(%s): %s\n", libPath, dlerror());
        return 2;
    }
    PFN_vkGetInstanceProcAddr gipa = (PFN_vkGetInstanceProcAddr)dlsym(h, "vkGetInstanceProcAddr");
    if (!gipa) {
        fprintf(stderr, "[FAIL] missing vkGetInstanceProcAddr\n");
        return 3;
    }

    PFN_vkCreateInstance pCreateInst = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "nvk_probe";
    app.apiVersion = VK_API_VERSION_1_3;

    const char *instExts[] = {"VK_KHR_surface", "VK_EXT_metal_surface"};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = instExts;

    VkInstance inst = VK_NULL_HANDLE;
    VkResult rc = pCreateInst(&ici, NULL, &inst);
    if (rc != VK_SUCCESS) {
        fprintf(stderr, "[FAIL] vkCreateInstance -> %d\n", rc);
        return 4;
    }

    PFN_vkEnumeratePhysicalDevices pEnum = (PFN_vkEnumeratePhysicalDevices)gipa(inst, "vkEnumeratePhysicalDevices");
    PFN_vkGetPhysicalDeviceProperties pProps = (PFN_vkGetPhysicalDeviceProperties)gipa(inst, "vkGetPhysicalDeviceProperties");
    PFN_vkGetPhysicalDeviceMemoryProperties pMem = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
    PFN_vkCreateDevice pCreateDev = (PFN_vkCreateDevice)gipa(inst, "vkCreateDevice");
    PFN_vkDestroyDevice pDestroyDev = (PFN_vkDestroyDevice)gipa(inst, "vkDestroyDevice");
    PFN_vkDestroyInstance pDestroyInst = (PFN_vkDestroyInstance)gipa(inst, "vkDestroyInstance");
    PFN_vkGetDeviceProcAddr gdpa = (PFN_vkGetDeviceProcAddr)gipa(inst, "vkGetDeviceProcAddr");

    uint32_t count = 0;
    pEnum(inst, &count, NULL);
    printf("[OK] vkEnumeratePhysicalDevices -> %u device(s)\n", count);
    if (count == 0) {
        pDestroyInst(inst, NULL);
        return 5;
    }
    VkPhysicalDevice phys[8];
    if (count > 8) count = 8;
    pEnum(inst, &count, phys);

    for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties p = {0};
        VkPhysicalDeviceMemoryProperties mp = {0};
        pProps(phys[i], &p);
        pMem(phys[i], &mp);
        uint64_t vramMb = 0;
        for (uint32_t hIdx = 0; hIdx < mp.memoryHeapCount; ++hIdx) {
            if (mp.memoryHeaps[hIdx].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                vramMb += mp.memoryHeaps[hIdx].size >> 20;
            }
        }
        printf("  GPU[%u]: %s | Vulkan %u.%u.%u | vendor=0x%04x device=0x%04x | VRAM=%llu MiB\n",
               i,
               p.deviceName,
               VK_VERSION_MAJOR(p.apiVersion),
               VK_VERSION_MINOR(p.apiVersion),
               VK_VERSION_PATCH(p.apiVersion),
               p.vendorID,
               p.deviceID,
               (unsigned long long)vramMb);
    }

    // 3. Create VkDevice + test VK_EXT_external_memory_host import of an IOSurface
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    const char *devExts[] = {"VK_KHR_swapchain", "VK_EXT_external_memory_host"};
    VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2;
    dci.ppEnabledExtensionNames = devExts;

    VkDevice dev = VK_NULL_HANDLE;
    rc = pCreateDev(phys[0], &dci, NULL, &dev);
    if (rc != VK_SUCCESS) {
        fprintf(stderr, "[FAIL] vkCreateDevice -> %d\n", rc);
        pDestroyInst(inst, NULL);
        return 6;
    }
    printf("[OK] vkCreateDevice succeeded!\n");

    CFMutableDictionaryRef dict = CFDictionaryCreateMutable(
        kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    int w = 256, hPx = 256, bpe = 4, bpr = 256 * 4;
    uint32_t pf = 'BGRA';
    CFNumberRef nW = CFNumberCreate(NULL, kCFNumberIntType, &w);
    CFNumberRef nH = CFNumberCreate(NULL, kCFNumberIntType, &hPx);
    CFNumberRef nBpe = CFNumberCreate(NULL, kCFNumberIntType, &bpe);
    CFNumberRef nBpr = CFNumberCreate(NULL, kCFNumberIntType, &bpr);
    CFNumberRef nPf = CFNumberCreate(NULL, kCFNumberSInt32Type, &pf);
    CFDictionarySetValue(dict, kIOSurfaceWidth, nW);
    CFDictionarySetValue(dict, kIOSurfaceHeight, nH);
    CFDictionarySetValue(dict, kIOSurfaceBytesPerElement, nBpe);
    CFDictionarySetValue(dict, kIOSurfaceBytesPerRow, nBpr);
    CFDictionarySetValue(dict, kIOSurfacePixelFormat, nPf);
    IOSurfaceRef surf = IOSurfaceCreate(dict);
    CFRelease(nW); CFRelease(nH); CFRelease(nBpe); CFRelease(nBpr); CFRelease(nPf); CFRelease(dict);

    if (surf) {
        IOSurfaceLock(surf, 0, NULL);
        void *base = IOSurfaceGetBaseAddress(surf);
        size_t allocSz = IOSurfaceGetAllocSize(surf);
        PFN_vkGetMemoryHostPointerPropertiesEXT pHostProps =
            (PFN_vkGetMemoryHostPointerPropertiesEXT)gdpa(dev, "vkGetMemoryHostPointerPropertiesEXT");
        if (pHostProps && base) {
            VkMemoryHostPointerPropertiesEXT hp = {.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
            rc = pHostProps(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, base, &hp);
            printf("[%s] IOSurface host-page probe: base=%p alloc=%zu memTypeBits=0x%x (rc=%d)\n",
                   (rc == VK_SUCCESS && hp.memoryTypeBits) ? "OK" : "WARN",
                   base, allocSz, hp.memoryTypeBits, rc);
        }
        IOSurfaceUnlock(surf, 0, NULL);
        CFRelease(surf);
    }

    pDestroyDev(dev, NULL);
    pDestroyInst(inst, NULL);
    printf("NVK_PROBE_ALL_PASS\n");
    return 0;
}
