//
// NVRMOpenInternal.hpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvrmopen_internal_hpp
#define nvrmopen_internal_hpp

#include <stdint.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IODMACommand.h>
#include <IOKit/IOWorkLoop.h>
#include <IOKit/IOFilterInterruptEventSource.h>
#include <IOKit/IOTimerEventSource.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <kern/thread_call.h>

#include "NVRMOpenKPI.h"

// C++ requires an explicit underlying type for forward-declared enums referenced by nv.h.
#ifdef __cplusplus
enum UvmPmaGpuMemoryType_tag : int;
#endif

extern "C" {
#include <nv.h>
#include <nvkms.h>
#include <nvkms-kapi.h>
}

struct os_work_queue;
class NVDisplayFramebuffer;

static constexpr uint32_t kNVRMMaxAdapters       = 8;
static constexpr uint32_t kNVRMMaxEventCallbacks = 8;
static constexpr uint32_t kNVRMMaxMsixVectors    = NV_RM_MAX_MSIX_LINES;

struct NVRMDmaAllocation {
    IOBufferMemoryDescriptor *memDesc;
    IODMACommand             *dmaCmd;
    void                     *kernelAddr;
    uint64_t                 *dmaAddrs;
    uint32_t                  pageCount;
    uint32_t                  cacheMode;
    bool                      contiguous;
    bool                      mappedToDevice;
    int32_t                   refCount;
};

struct NVRMSgtImport {
    uint64_t *physPages;
    uint32_t  pageCount;
    bool      ownsPages;
};

struct NVRMKernelMapping {
    IOMemoryDescriptor *memDesc;
    IOMemoryMap        *memMap;
    void               *virtualAddr;
    uint64_t            physAddr;
    uint64_t            length;
    NVRMKernelMapping  *next;
};

struct NVRMFirmwareBlob {
    void     *buffer;
    uint32_t  size;
    char      name[64];
};

struct NVRMEventSlot {
    NVRMEventCallbackFn callback;
    void               *context;
};

struct NVRMHeadDisplayState {
    NVDisplayFramebuffer        *framebuffer;
    NvKmsKapiDisplay             activeDisplay;
    struct NvKmsKapiDisplayMode  activeMode;
    struct NvKmsKapiMemory      *scanoutMem;
    struct NvKmsKapiSurface     *scanoutSurf;
    struct NvKmsKapiMemory      *flipMem;
    struct NvKmsKapiSurface     *flipSurf;
    bool                         modeActive;
};

struct NVRMOpenAdapter {
    nv_state_t                     nv;
    NVRMGpuInfo                    info;
    IOPCIDevice                   *pciDevice;
    IOMemoryMap                   *barMaps[NV_GPU_NUM_BARS];
    IOWorkLoop                    *workLoop;
    IOFilterInterruptEventSource  *intrSources[kNVRMMaxMsixVectors];
    uint32_t                       intrCount;
    IOTimerEventSource            *rcTimer;
    os_work_queue                 *workQueue;
    IOLock                        *adapterLock;
    IOSimpleLock                  *eventLock;
    NVRMEventSlot                  eventSlots[kNVRMMaxEventCallbacks];
    struct NvKmsKapiFunctionsTable nvkmsKapiTable;
    struct NvKmsKapiDevice        *nvkmsKapiDevice;
    NVRMHeadDisplayState           heads[NVKMS_KAPI_MAX_HEADS];
    uint32_t                       numHeads;
    bool                           nvkmsKapiReady;
    bool                           nvkmsOwnerHeld;
    bool                           rmPrivateInit;
    bool                           rmAdapterInit;
    uint32_t                       openRefCount;

    // Kernel RMAPI client hierarchy owned by NVRMOpen.
    NvHandle                       rmClient;
    NvHandle                       rmDevice;
    NvHandle                       rmSubDevice;
    NvHandle                       rmDefaultVirtMem;
    NvHandle                       rmUsermode;
    NvHandle                       rmNonStallEvent;
    void                          *rmNonStallCb;
    void                          *rmUsermodeMap;
    uint32_t                       rmNextHandle;
    uint32_t                       rmDeviceInstance;
    uint32_t                       rmSubDeviceInstance;
    bool                           rmClientReady;
};

namespace NVRMOpenRegistry {

bool initialize();
void shutdown();

bool retainGlobalRm();
void releaseGlobalRm();
bool retainGlobalNvkms();
void releaseGlobalNvkms();

IOLock *getKernelMapLock();
IOLock *getNvkmsLock();
os_work_queue *allocWorkQueue();
void           freeWorkQueue(os_work_queue *queue);

bool registerAdapter(NVRMOpenAdapter *adapter);
void unregisterAdapter(NVRMOpenAdapter *adapter);

NVRMOpenAdapter *findByBDF(uint32_t domain, uint8_t bus, uint8_t dev, uint8_t func);
NVRMOpenAdapter *findByIndex(uint32_t index);
NVRMOpenAdapter *findByGpuId(uint32_t gpuId);
uint32_t         enumerateAdapters(nv_gpu_info_t *outInfo, uint32_t maxEntries);
nv_state_t      *getControlState();

bool classifyTuringThroughBlackwell(
    uint32_t pmcBoot0,
    uint16_t pciDeviceId,
    NVRMGpuArch *outArch,
    uint8_t *outSmVersion,
    NVRMGpuClassTable *outClasses,
    char *outChipName,
    size_t chipNameLen);

NVRMFirmwareBlob *requestKextFirmware(const char *resourceName);
void              releaseKextFirmware(NVRMFirmwareBlob *blob);

void notifyAdapterEvents(NVRMOpenAdapter *adapter, uint32_t engineMask);

bool     rmClientInit(NVRMOpenAdapter *adapter);
void     rmClientShutdown(NVRMOpenAdapter *adapter);
NvHandle rmAllocHandle(NVRMOpenAdapter *adapter);

IOReturn rmVaspaceAlloc(
    NVRMOpenAdapter *adapter, uint64_t vaBase, uint64_t vaSize, NVRMVASpaceHandle **outVaspace);
void     rmVaspaceFree(NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace);

IOReturn rmMemoryAlloc(
    NVRMOpenAdapter *adapter, uint64_t sizeBytes, uint32_t flags,
    NVRMMemoryHandle **outHandle, NVRMMemoryDesc *outDesc);
IOReturn rmMemoryImportPhys(
    NVRMOpenAdapter *adapter, const uint64_t *pagePhysAddrs, uint32_t pageCount,
    uint32_t flags, NVRMMemoryHandle **outHandle);
void     rmMemoryFree(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle);

IOReturn rmMemoryMapGpuVa(
    NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace, NVRMMemoryHandle *memory,
    uint64_t fixedGpuVa, uint64_t offsetBytes, uint64_t sizeBytes, uint32_t flags,
    uint64_t *outGpuVa);
void     rmMemoryUnmapGpuVa(
    NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace, NVRMMemoryHandle *memory,
    uint64_t gpuVa);

IOReturn rmChannelAlloc(
    NVRMOpenAdapter *adapter, const NVRMChannelCreateParams *params,
    NVRMChannelHandle **outChannel, NVRMChannelInfo *outInfo);
void     rmChannelFree(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel);
void     rmChannelKickDoorbell(
    NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint32_t gpPut);

IOReturn nvkmsDisplayFlip(NVRMOpenAdapter *adapter, const NVRMDisplayFlipRequest *req);
bool     nvkmsDisplayIsFlipPending(NVRMOpenAdapter *adapter, uint32_t headIndex);

extern bool gDebugLogging;

}

#define NVRM_LOG(fmt, ...) \
    IOLog("NVRMOpen: " fmt "\n", ##__VA_ARGS__)

#define NVRM_DBG(fmt, ...) \
    do { \
        if (NVRMOpenRegistry::gDebugLogging) { \
            IOLog("NVRMOpen [DBG]: " fmt "\n", ##__VA_ARGS__); \
        } \
    } while (0)

#endif
