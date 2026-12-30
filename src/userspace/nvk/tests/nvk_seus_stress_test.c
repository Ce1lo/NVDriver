// nvk_seus_stress_test.c
// Multi-threaded Vulkan 1.4 stress test simulating Minecraft 26.3 + SEUS Renewed shaders:
// 8 concurrent threads allocating/binding/destroying 2,500+ VRAM/BAR1/GART images & buffers
// while submitting live GPU copy/compute/barrier work concurrently with WindowServer.

#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static PFN_vkGetInstanceProcAddr pfn_vkGetInstanceProcAddr;
static PFN_vkCreateInstance pfn_vkCreateInstance;
static PFN_vkDestroyInstance pfn_vkDestroyInstance;
static PFN_vkEnumeratePhysicalDevices pfn_vkEnumeratePhysicalDevices;
static PFN_vkGetPhysicalDeviceProperties pfn_vkGetPhysicalDeviceProperties;
static PFN_vkGetPhysicalDeviceMemoryProperties pfn_vkGetPhysicalDeviceMemoryProperties;
static PFN_vkGetPhysicalDeviceQueueFamilyProperties pfn_vkGetPhysicalDeviceQueueFamilyProperties;
static PFN_vkCreateDevice pfn_vkCreateDevice;
static PFN_vkDestroyDevice pfn_vkDestroyDevice;
static PFN_vkGetDeviceQueue pfn_vkGetDeviceQueue;
static PFN_vkDeviceWaitIdle pfn_vkDeviceWaitIdle;
static PFN_vkCreateBuffer pfn_vkCreateBuffer;
static PFN_vkDestroyBuffer pfn_vkDestroyBuffer;
static PFN_vkGetBufferMemoryRequirements pfn_vkGetBufferMemoryRequirements;
static PFN_vkBindBufferMemory pfn_vkBindBufferMemory;
static PFN_vkCreateImage pfn_vkCreateImage;
static PFN_vkDestroyImage pfn_vkDestroyImage;
static PFN_vkGetImageMemoryRequirements pfn_vkGetImageMemoryRequirements;
static PFN_vkBindImageMemory pfn_vkBindImageMemory;
static PFN_vkAllocateMemory pfn_vkAllocateMemory;
static PFN_vkFreeMemory pfn_vkFreeMemory;
static PFN_vkMapMemory pfn_vkMapMemory;
static PFN_vkUnmapMemory pfn_vkUnmapMemory;
static PFN_vkCreateCommandPool pfn_vkCreateCommandPool;
static PFN_vkDestroyCommandPool pfn_vkDestroyCommandPool;
static PFN_vkAllocateCommandBuffers pfn_vkAllocateCommandBuffers;
static PFN_vkResetCommandBuffer pfn_vkResetCommandBuffer;
static PFN_vkBeginCommandBuffer pfn_vkBeginCommandBuffer;
static PFN_vkEndCommandBuffer pfn_vkEndCommandBuffer;
static PFN_vkCmdCopyBuffer pfn_vkCmdCopyBuffer;
static PFN_vkCmdPipelineBarrier pfn_vkCmdPipelineBarrier;
static PFN_vkQueueSubmit pfn_vkQueueSubmit;
static PFN_vkCreateFence pfn_vkCreateFence;
static PFN_vkDestroyFence pfn_vkDestroyFence;
static PFN_vkWaitForFences pfn_vkWaitForFences;
static PFN_vkResetFences pfn_vkResetFences;

static VkDevice g_dev;
static VkQueue g_queue;
static uint32_t g_qfam;
static VkPhysicalDeviceMemoryProperties g_mem_props;
static pthread_mutex_t g_queue_mtx = PTHREAD_MUTEX_INITIALIZER;
static volatile int g_errors = 0;
static volatile uint64_t g_total_allocs = 0;
static volatile uint64_t g_total_submits = 0;

static uint32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags avoid) {
   for (uint32_t i = 0; i < g_mem_props.memoryTypeCount; i++) {
      if ((type_bits & (1u << i)) &&
          (g_mem_props.memoryTypes[i].propertyFlags & req) == req &&
          (g_mem_props.memoryTypes[i].propertyFlags & avoid) == 0)
         return i;
   }
   for (uint32_t i = 0; i < g_mem_props.memoryTypeCount; i++) {
      if ((type_bits & (1u << i)) &&
          (g_mem_props.memoryTypes[i].propertyFlags & req) == req)
         return i;
   }
   return UINT32_MAX;
}

typedef struct {
   uint32_t tid;
   uint32_t iters;
} WorkerArg;

static void *worker_fn(void *arg) {
   WorkerArg *w = (WorkerArg *)arg;
   VkCommandPool pool = VK_NULL_HANDLE;
   VkCommandBuffer cb = VK_NULL_HANDLE;
   VkFence fence = VK_NULL_HANDLE;

   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = g_qfam,
   };
   if (pfn_vkCreateCommandPool(g_dev, &cpci, NULL, &pool) != VK_SUCCESS) {
      __atomic_add_fetch(&g_errors, 1, __ATOMIC_RELAXED);
      return NULL;
   }
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
   if (pfn_vkAllocateCommandBuffers(g_dev, &cbai, &cb) != VK_SUCCESS ||
       pfn_vkCreateFence(g_dev, &fci, NULL, &fence) != VK_SUCCESS) {
      __atomic_add_fetch(&g_errors, 1, __ATOMIC_RELAXED);
      pfn_vkDestroyCommandPool(g_dev, pool, NULL);
      return NULL;
   }

   /* Keep a live resident working set of 320 images + 32 buffers per thread (~2,816 total across 8 threads!) */
   const uint32_t N_IMG = 320;
   const uint32_t N_BUF = 32;
   VkImage *imgs = calloc(N_IMG, sizeof(VkImage));
   VkDeviceMemory *img_mems = calloc(N_IMG, sizeof(VkDeviceMemory));
   VkBuffer *bufs = calloc(N_BUF, sizeof(VkBuffer));
   VkDeviceMemory *buf_mems = calloc(N_BUF, sizeof(VkDeviceMemory));

   for (uint32_t i = 0; i < N_IMG; i++) {
      uint32_t dim = (i % 8 == 0) ? 256 : ((i % 3 == 0) ? 128 : 64);
      VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = (i % 5 == 0) ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM,
         .extent = { dim, dim, 1 },
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      VkMemoryRequirements mr;
      if (pfn_vkCreateImage(g_dev, &ici, NULL, &imgs[i]) != VK_SUCCESS) {
         __atomic_add_fetch(&g_errors, 1, __ATOMIC_RELAXED);
         break;
      }
      pfn_vkGetImageMemoryRequirements(g_dev, imgs[i], &mr);
      uint32_t mt = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
      VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = mr.size,
         .memoryTypeIndex = mt,
      };
      if (mt == UINT32_MAX ||
          pfn_vkAllocateMemory(g_dev, &mai, NULL, &img_mems[i]) != VK_SUCCESS ||
          pfn_vkBindImageMemory(g_dev, imgs[i], img_mems[i], 0) != VK_SUCCESS) {
         __atomic_add_fetch(&g_errors, 1, __ATOMIC_RELAXED);
         break;
      }
      __atomic_add_fetch(&g_total_allocs, 1, __ATOMIC_RELAXED);
   }

   for (uint32_t i = 0; i < N_BUF; i++) {
      VkBufferCreateInfo bci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = 65536,
         .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      };
      VkMemoryRequirements mr;
      if (pfn_vkCreateBuffer(g_dev, &bci, NULL, &bufs[i]) != VK_SUCCESS) {
         __atomic_add_fetch(&g_errors, 1, __ATOMIC_RELAXED);
         break;
      }
      pfn_vkGetBufferMemoryRequirements(g_dev, bufs[i], &mr);
      uint32_t mt = (i & 1)
         ? find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)
         : find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
      if (mt == UINT32_MAX)
         mt = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
      VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = mr.size,
         .memoryTypeIndex = mt,
      };
      if (pfn_vkAllocateMemory(g_dev, &mai, NULL, &buf_mems[i]) != VK_SUCCESS ||
          pfn_vkBindBufferMemory(g_dev, bufs[i], buf_mems[i], 0) != VK_SUCCESS) {
         __atomic_add_fetch(&g_errors, 1, __ATOMIC_RELAXED);
         break;
      }
      __atomic_add_fetch(&g_total_allocs, 1, __ATOMIC_RELAXED);
   }

   /* Now churn images/buffers + submit GPU copies concurrently across all 8 threads! */
   for (uint32_t it = 0; it < w->iters && !__atomic_load_n(&g_errors, __ATOMIC_RELAXED); it++) {
      uint32_t idx = (it * 7u + w->tid * 13u) % N_IMG;
      if (imgs[idx]) { pfn_vkDestroyImage(g_dev, imgs[idx], NULL); imgs[idx] = VK_NULL_HANDLE; }
      if (img_mems[idx]) { pfn_vkFreeMemory(g_dev, img_mems[idx], NULL); img_mems[idx] = VK_NULL_HANDLE; }

      VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = { (it & 1) ? 256u : 128u, (it & 1) ? 256u : 128u, 1u },
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      VkMemoryRequirements mr;
      if (pfn_vkCreateImage(g_dev, &ici, NULL, &imgs[idx]) != VK_SUCCESS) {
         __atomic_add_fetch(&g_errors, 1, __ATOMIC_RELAXED);
         break;
      }
      pfn_vkGetImageMemoryRequirements(g_dev, imgs[idx], &mr);
      uint32_t mt = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
      VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = mr.size,
         .memoryTypeIndex = mt,
      };
      if (pfn_vkAllocateMemory(g_dev, &mai, NULL, &img_mems[idx]) != VK_SUCCESS ||
          pfn_vkBindImageMemory(g_dev, imgs[idx], img_mems[idx], 0) != VK_SUCCESS) {
         __atomic_add_fetch(&g_errors, 1, __ATOMIC_RELAXED);
         break;
      }
      __atomic_add_fetch(&g_total_allocs, 1, __ATOMIC_RELAXED);

      /* Every 4 iterations, write to host buf, GPU-copy to BAR1/GART buf, wait fence, verify data! */
      if ((it & 3u) == 0 && bufs[0] && bufs[1]) {
         void *p0 = NULL, *p1 = NULL;
         uint32_t pattern = 0x5E050000u | (w->tid << 12) | (it & 0xFFFu);
         if (pfn_vkMapMemory(g_dev, buf_mems[1], 0, 4096, 0, &p1) == VK_SUCCESS) {
            uint32_t *u = (uint32_t *)p1;
            for (int k = 0; k < 256; k++) u[k] = pattern ^ (uint32_t)k;
            pfn_vkUnmapMemory(g_dev, buf_mems[1]);
         }
         pfn_vkResetCommandBuffer(cb, 0);
         VkCommandBufferBeginInfo cbbi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
         };
         pfn_vkBeginCommandBuffer(cb, &cbbi);
         VkBufferCopy cp = { 0, 0, 1024 };
         pfn_vkCmdCopyBuffer(cb, bufs[1], bufs[0], 1, &cp);
         VkMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
         };
         pfn_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  0, 1, &mb, 0, NULL, 0, NULL);
         pfn_vkCmdCopyBuffer(cb, bufs[0], bufs[3], 1, &cp);
         pfn_vkEndCommandBuffer(cb);

         pfn_vkResetFences(g_dev, 1, &fence);
         VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb,
         };
         pthread_mutex_lock(&g_queue_mtx);
         VkResult sr = pfn_vkQueueSubmit(g_queue, 1, &si, fence);
         pthread_mutex_unlock(&g_queue_mtx);
         if (sr != VK_SUCCESS ||
             pfn_vkWaitForFences(g_dev, 1, &fence, VK_TRUE, 5000000000ULL) != VK_SUCCESS) {
            __atomic_add_fetch(&g_errors, 1, __ATOMIC_RELAXED);
            break;
         }
         __atomic_add_fetch(&g_total_submits, 1, __ATOMIC_RELAXED);

         if (pfn_vkMapMemory(g_dev, buf_mems[3], 0, 4096, 0, &p0) == VK_SUCCESS) {
            uint32_t *u = (uint32_t *)p0;
            if (u[0] != pattern || u[255] != (pattern ^ 255u)) {
               fprintf(stderr, "DATA MISMATCH tid=%u it=%u got=0x%x/0x%x exp=0x%x/0x%x\n",
                       w->tid, it, u[0], u[255], pattern, pattern ^ 255u);
               __atomic_add_fetch(&g_errors, 1, __ATOMIC_RELAXED);
            }
            pfn_vkUnmapMemory(g_dev, buf_mems[3]);
         }
      }
   }

   for (uint32_t i = 0; i < N_IMG; i++) {
      if (imgs[i]) pfn_vkDestroyImage(g_dev, imgs[i], NULL);
      if (img_mems[i]) pfn_vkFreeMemory(g_dev, img_mems[i], NULL);
   }
   for (uint32_t i = 0; i < N_BUF; i++) {
      if (bufs[i]) pfn_vkDestroyBuffer(g_dev, bufs[i], NULL);
      if (buf_mems[i]) pfn_vkFreeMemory(g_dev, buf_mems[i], NULL);
   }
   free(imgs); free(img_mems); free(bufs); free(buf_mems);
   pfn_vkDestroyFence(g_dev, fence, NULL);
   pfn_vkDestroyCommandPool(g_dev, pool, NULL);
   return NULL;
}

int main(void) {
   const char *libpath = getenv("NVK_VK_LIB");
   if (!libpath) libpath = "/Library/NVDriver/nvk/libnvk_nvdriver_wsi.dylib";
   void *lib = dlopen(libpath, RTLD_NOW | RTLD_LOCAL);
   if (!lib) { fprintf(stderr, "dlopen(%s) failed: %s\n", libpath, dlerror()); return 1; }
   pfn_vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
   pfn_vkCreateInstance = (PFN_vkCreateInstance)pfn_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");

   VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 };
   VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
   VkInstance inst = VK_NULL_HANDLE;
   if (pfn_vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { fprintf(stderr, "vkCreateInstance failed\n"); return 1; }

#define LOAD(fn) pfn_##fn = (PFN_##fn)pfn_vkGetInstanceProcAddr(inst, #fn)
   LOAD(vkDestroyInstance);
   LOAD(vkEnumeratePhysicalDevices);
   LOAD(vkGetPhysicalDeviceProperties);
   LOAD(vkGetPhysicalDeviceMemoryProperties);
   LOAD(vkGetPhysicalDeviceQueueFamilyProperties);
   LOAD(vkCreateDevice);
   LOAD(vkDestroyDevice);
   LOAD(vkGetDeviceQueue);
   LOAD(vkDeviceWaitIdle);
   LOAD(vkCreateBuffer); LOAD(vkDestroyBuffer); LOAD(vkGetBufferMemoryRequirements); LOAD(vkBindBufferMemory);
   LOAD(vkCreateImage); LOAD(vkDestroyImage); LOAD(vkGetImageMemoryRequirements); LOAD(vkBindImageMemory);
   LOAD(vkAllocateMemory); LOAD(vkFreeMemory); LOAD(vkMapMemory); LOAD(vkUnmapMemory);
   LOAD(vkCreateCommandPool); LOAD(vkDestroyCommandPool); LOAD(vkAllocateCommandBuffers);
   LOAD(vkResetCommandBuffer); LOAD(vkBeginCommandBuffer); LOAD(vkEndCommandBuffer);
   LOAD(vkCmdCopyBuffer); LOAD(vkCmdPipelineBarrier); LOAD(vkQueueSubmit);
   LOAD(vkCreateFence); LOAD(vkDestroyFence); LOAD(vkWaitForFences); LOAD(vkResetFences);
#undef LOAD

   uint32_t cnt = 1;
   VkPhysicalDevice pd = VK_NULL_HANDLE;
   pfn_vkEnumeratePhysicalDevices(inst, &cnt, &pd);
   VkPhysicalDeviceProperties props;
   pfn_vkGetPhysicalDeviceProperties(pd, &props);
   pfn_vkGetPhysicalDeviceMemoryProperties(pd, &g_mem_props);
   printf("SEUS Multi-Threaded Stress Test on: %s (API %u.%u.%u)\n",
          props.deviceName, VK_VERSION_MAJOR(props.apiVersion),
          VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion));

   g_qfam = 0;
   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = g_qfam,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
   };
   if (pfn_vkCreateDevice(pd, &dci, NULL, &g_dev) != VK_SUCCESS) { fprintf(stderr, "vkCreateDevice failed\n"); return 1; }
   pfn_vkGetDeviceQueue(g_dev, g_qfam, 0, &g_queue);

   struct timespec t0, t1;
   clock_gettime(CLOCK_MONOTONIC, &t0);

   const int N_THREADS = 8;
   pthread_t th[N_THREADS];
   WorkerArg args[N_THREADS];
   for (int i = 0; i < N_THREADS; i++) {
      args[i].tid = (uint32_t)i;
      args[i].iters = 200;
      pthread_create(&th[i], NULL, worker_fn, &args[i]);
   }
   for (int i = 0; i < N_THREADS; i++)
      pthread_join(th[i], NULL);

   pfn_vkDeviceWaitIdle(g_dev);
   clock_gettime(CLOCK_MONOTONIC, &t1);
   double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;

   printf("SEUS_STRESS: threads=%d allocs=%llu submits=%llu errors=%d time=%.2fs (%.0f allocs/s)\n",
          N_THREADS, (unsigned long long)g_total_allocs, (unsigned long long)g_total_submits,
          g_errors, sec, (double)g_total_allocs / sec);

   pfn_vkDestroyDevice(g_dev, NULL);
   pfn_vkDestroyInstance(inst, NULL);
   return g_errors ? 1 : 0;
}
