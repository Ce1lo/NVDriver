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
#include <pexpert/pexpert.h>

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

static constexpr uint32_t kNVRMMaxAdapters = 8;
static constexpr uint32_t kNVRMMaxEventCallbacks = 8;
static constexpr uint32_t kNVRMMaxMsixVectors = NV_RM_MAX_MSIX_LINES;
static constexpr uint32_t kNVRMMaxCopyEngines = 20;
static constexpr uint32_t kNVRMMaxGrEngines = 8;

class NVScopedLock {
public:
    explicit NVScopedLock(IOLock *lock) : _lock(lock), _locked(false) {
        if (_lock) {
            IOLockLock(_lock);
            _locked = true;
        }
    }

    ~NVScopedLock() { unlock(); }

    void lock() {
        if (_lock && !_locked) {
            IOLockLock(_lock);
            _locked = true;
        }
    }

    void unlock() {
        if (_lock && _locked) {
            _locked = false;
            IOLockUnlock(_lock);
        }
    }

    NVScopedLock(const NVScopedLock &) = delete;
    NVScopedLock &operator=(const NVScopedLock &) = delete;

private:
    IOLock *_lock;
    bool _locked;
};

struct NVRMOpenAdapter;

struct nv_dma_device {
    NVRMOpenAdapter *adapter;
    uint32_t addressBits;
};

struct NVRMDmaAllocation {
    IOBufferMemoryDescriptor *memDesc;
    IODMACommand *dmaCmd;
    void *kernelAddr;
    uint64_t *dmaAddrs;
    uint32_t pageCount;
    uint32_t cacheMode;
    bool contiguous;
    bool mappedToDevice;
    int32_t refCount;
};

struct NVRMSgtImport {
    uint64_t *physPages;
    uint32_t pageCount;
    bool ownsPages;
    volatile SInt32 refCount;
};

struct NVRMKernelMapping {
    IOMemoryDescriptor *memDesc;
    IOMemoryMap *memMap;
    void *virtualAddr;
    uint64_t physAddr;
    uint64_t length;
    NVRMKernelMapping *next;
};

struct NVRMFirmwareBlob {
    void *buffer;
    uint32_t size;
    char name[64];
};

struct NVRMEventSlot {
    NVRMEventCallbackFn callback;
    void *context;
};

struct NVRMCopyEngineCaps {
    uint32_t engineType;
    bool isGrce;
    bool isShared;
    bool sysmemRead;
    bool sysmemWrite;
    bool supportsSysmem;
};

struct NVRMHeadDisplayState {
    NVDisplayFramebuffer *framebuffer;
    NvKmsKapiDisplay activeDisplay;
    struct NvKmsKapiDisplayMode activeMode;
    struct NvKmsKapiMemory *scanoutMem;
    struct NvKmsKapiSurface *scanoutSurf;
    void *scanoutMapCpu;
    struct NvKmsKapiMemory *flipMem;
    struct NvKmsKapiSurface *flipSurf;
    struct NvKmsKapiMemory *retireMem;
    struct NvKmsKapiSurface *retireSurf;
    bool modeActive;
};

struct NVRMOpenAdapter {
    nv_state_t nv;
    nv_dma_device dmaDev;
    NVRMGpuInfo info;
    IOPCIDevice *pciDevice;
    IOWorkLoop *workLoop;
    IOFilterInterruptEventSource *intrSources[kNVRMMaxMsixVectors];
    uint32_t intrCount;
    IOTimerEventSource *rcTimer;
    os_work_queue *workQueue;
    IOLock *adapterLock;
    IOLock *pmTransitionLock;
    IOLock *pmHookLock;
    IOLock *mmapLock;
    IOLock *displayFlipLock;
    NVRMPmHookFn preSuspendHook;
    NVRMPmHookFn postResumeHook;
    void *pmHookContext;
    bool allMappingsRevoked;
    bool safeToMmap;
    IOSimpleLock *eventLock;
    NVRMEventSlot eventSlots[kNVRMMaxEventCallbacks];
    struct NvKmsKapiFunctionsTable nvkmsKapiTable;
    struct NvKmsKapiDevice *nvkmsKapiDevice;
    NVRMHeadDisplayState heads[NVKMS_KAPI_MAX_HEADS];
    uint32_t numHeads;
    uint32_t numHwHeads;
    uint8_t pciSubClass;
    bool nvkmsKapiReady;
    bool nvkmsOwnerHeld;
    bool rmEventLocksInit;
    bool rmPrivateInit;
    bool rmAdapterInit;
    uint32_t openRefCount;

    // Kernel RMAPI client hierarchy owned by NVRMOpen.
    NvHandle rmClient;
    NvHandle rmDevice;
    NvHandle rmSubDevice;
    NvHandle rmDefaultVirtMem;
    NvHandle rmUsermode;
    NvHandle rmNonStallEvent;
    void *rmNonStallCb;
    NvHandle rmRcErrorEvent;
    void *rmRcErrorCb;
    NvHandle rmRusd;
    NvHandle rmRusdMapParent;
    void *rmRusdMap;
    IOLock *rmTelemetryLock;
    NVRMGpuTelemetry rmLiveTelemetryCache;
    uint64_t rmLiveTelemetryNs;
    void *rmUsermodeMap;
    uint32_t rmNextHandle;
    uint32_t rmDeviceInstance;
    uint32_t rmSubDeviceInstance;
    bool rmClientReady;
    bool pmumonClkUnsupported;
    bool gpumonUtilUnsupported;
    bool rusdPollUnsupported;
    bool suspended;
    uint32_t copyEngines[kNVRMMaxCopyEngines];
    NVRMCopyEngineCaps copyEngineCaps[kNVRMMaxCopyEngines];
    uint32_t copyEngineCount;
    volatile uint32_t asyncCopyEngineCursor;
    uint32_t grEngines[kNVRMMaxGrEngines];
    uint32_t grEngineCount;
    volatile uint32_t asyncComputeGrCursor;
    uint32_t tpcCount;
    volatile uint32_t fifoNotifySeq;
    volatile uint64_t bar1WcAllocatedBytes;
    char vbiosVersion[32];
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
bool lookupKernelMappingPhys(const void *virtualAddr, uint64_t *outPhysAddr, uint64_t *outLength);
os_work_queue *allocWorkQueue();
void freeWorkQueue(os_work_queue *queue);

bool registerAdapter(NVRMOpenAdapter *adapter);
void unregisterAdapter(NVRMOpenAdapter *adapter);

NVRMOpenAdapter *findByBDF(uint32_t domain, uint8_t bus, uint8_t dev, uint8_t func);
IOPCIDevice *findPciDeviceByBDF(uint32_t domain, uint8_t bus, uint8_t dev, uint8_t func);
NVRMOpenAdapter *findByIndex(uint32_t index);
NVRMOpenAdapter *findByGpuId(uint32_t gpuId);
uint32_t enumerateAdapters(nv_gpu_info_t *outInfo, uint32_t maxEntries);
nv_state_t *getControlState();
bool adapterOwnsBootConsole(const NVRMOpenAdapter *adapter, PE_Video *outConsoleInfo);

bool classifyTuringThroughBlackwell(uint32_t pmcBoot0,
                                    uint32_t pmcBoot42,
                                    uint16_t pciDeviceId,
                                    NVRMGpuArch *outArch,
                                    uint8_t *outSmVersion,
                                    NVRMGpuClassTable *outClasses,
                                    char *outChipName,
                                    size_t chipNameLen);

NVRMFirmwareBlob *requestKextFirmware(const char *resourceName);
void releaseKextFirmware(NVRMFirmwareBlob *blob);

void notifyAdapterEvents(NVRMOpenAdapter *adapter, uint32_t engineMask);

void queryPowerSource(bool *outAcPlugged, bool *outBatteryPresent, bool forceRefresh = false);
bool updatePowerSourceCache(bool acPlugged, bool batteryPresent);

bool rmClientInit(NVRMOpenAdapter *adapter);
void rmClientShutdown(NVRMOpenAdapter *adapter);
NvHandle rmAllocHandle(NVRMOpenAdapter *adapter);

IOReturn rmVaspaceAlloc(NVRMOpenAdapter *adapter, uint64_t vaBase, uint64_t vaSize, NVRMVASpaceHandle **outVaspace);
void rmVaspaceFree(NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace);

void releaseSgtImport(NVRMSgtImport *imp);
NvS32 allocKernelExportFd(nv_file_private_t **outNvfp);
void releaseKernelExportFd(NvS32 fd);
void setKernelKapiCopyinRange(const void *ptr, size_t len);
void clearKernelKapiCopyinRange();

IOReturn rmMemoryAlloc(NVRMOpenAdapter *adapter,
                       uint64_t sizeBytes,
                       uint32_t flags,
                       NVRMMemoryHandle **outHandle,
                       NVRMMemoryDesc *outDesc);
IOReturn rmMemoryImportPhys(NVRMOpenAdapter *adapter,
                            const uint64_t *pagePhysAddrs,
                            uint32_t pageCount,
                            uint32_t flags,
                            NVRMMemoryHandle **outHandle);
IOReturn rmMemoryImportPhysOwned(NVRMOpenAdapter *adapter,
                                 uint64_t *pagePhysAddrs,
                                 uint32_t pageCount,
                                 uint32_t flags,
                                 NVRMMemoryHandle **outHandle);
void rmMemoryRetain(NVRMMemoryHandle *handle);
void rmMemoryRelease(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle);
void rmMemoryFree(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle);

IOReturn rmMemoryMapGpuVa(NVRMOpenAdapter *adapter,
                          NVRMVASpaceHandle *vaspace,
                          NVRMMemoryHandle *memory,
                          uint64_t fixedGpuVa,
                          uint64_t offsetBytes,
                          uint64_t sizeBytes,
                          uint32_t flags,
                          uint64_t *outGpuVa);
IOReturn rmMemoryUnmapGpuVa(NVRMOpenAdapter *adapter,
                            NVRMVASpaceHandle *vaspace,
                            NVRMMemoryHandle *memory,
                            uint64_t gpuVa);

IOReturn rmChannelAlloc(NVRMOpenAdapter *adapter,
                        const NVRMChannelCreateParams *params,
                        NVRMChannelHandle **outChannel,
                        NVRMChannelInfo *outInfo);
void rmChannelFree(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel);
void rmChannelKickDoorbell(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint32_t gpPut);
IOReturn rmChannelReset(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint32_t resetReason, uint32_t *outGpGet);
IOReturn rmChannelSetPriority(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint32_t priorityLevel);
bool rmChannelGetError(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint32_t *outErrorCode);
IOReturn rmReadPtimer(NVRMOpenAdapter *adapter, uint64_t *outGpuNs);
#ifdef DEBUG
bool rmGetBar1Usage(NVRMOpenAdapter *adapter, uint64_t *reserved, uint64_t *total, uint64_t *available);
#endif

IOReturn rmQueryTelemetry(NVRMOpenAdapter *adapter, NVRMGpuTelemetry *outTelemetry, bool allowRpcFallback = false);
IOReturn suspendAdapter(NVRMOpenAdapter *adapter);
IOReturn resumeAdapter(NVRMOpenAdapter *adapter);

IOReturn nvkmsDisplayFlip(NVRMOpenAdapter *adapter, const NVRMDisplayFlipRequest *req);
bool nvkmsDisplayIsFlipPending(NVRMOpenAdapter *adapter, uint32_t headIndex);

extern bool gDebugLogging;

}

#define NVRM_LOG(fmt, ...) IOLog("NVRMOpen: " fmt "\n", ##__VA_ARGS__)

#ifdef DEBUG
#define NVRM_DBG(fmt, ...)                                                                                             \
    do {                                                                                                               \
        if (NVRMOpenRegistry::gDebugLogging) {                                                                         \
            IOLog("NVRMOpen [DBG]: " fmt "\n", ##__VA_ARGS__);                                                         \
        }                                                                                                              \
    } while (0)
#else
#define NVRM_DBG(fmt, ...)                                                                                             \
    do {                                                                                                               \
    } while (0)
#endif

#endif
