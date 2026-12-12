//
// NVRMOpenKPI.h
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvrmopen_kpi_h
#define nvrmopen_kpi_h

#include <stdint.h>
#include <stdbool.h>
#include <IOKit/IOReturn.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef NVRM_EXPORT
#define NVRM_EXPORT __attribute__((visibility("default")))
#endif

#define NVRM_OPEN_KPI_VERSION 6U

#define NVRM_EVENT_MASK_FIFO_COMPLETE (1U << 0)
#define NVRM_EVENT_MASK_DISPLAY_HOTPLUG (1U << 1)
#define NVRM_EVENT_MASK_RC_ERROR (1U << 31)

typedef enum NVRMGpuArch {
    NVRM_ARCH_UNSUPPORTED = 0,
    NVRM_ARCH_TURING = 0x16,
    NVRM_ARCH_AMPERE = 0x17,
    NVRM_ARCH_ADA = 0x19,
    NVRM_ARCH_BLACKWELL = 0x1B,
} NVRMGpuArch;

typedef struct NVRMGpuClassTable {
    uint32_t clsGpfifo;
    uint32_t clsUsermode;
    uint32_t clsEng3D;
    uint32_t clsCompute;
    uint32_t clsCopy;
    uint32_t clsNvdec;
    uint32_t clsNvenc;
    uint32_t clsDisplay;
} NVRMGpuClassTable;

typedef struct NVRMGpuInfo {
    uint32_t kpiVersion;
    uint32_t gpuIndex;
    uint32_t gpuId;
    uint16_t pciVendorId;
    uint16_t pciDeviceId;
    uint16_t pciSubVendorId;
    uint16_t pciSubDeviceId;
    uint32_t pciDomain;
    uint8_t pciBus;
    uint8_t pciDevice;
    uint8_t pciFunction;
    uint8_t extendedBaseSupported;
    uint32_t pmcBoot0;
    NVRMGpuArch arch;
    uint8_t smVersion;
    uint8_t gspRmActive;
    uint8_t isExternalGpu;
    uint8_t displayConnectedMask;
    uint64_t vramSizeBytes;
    uint64_t bar0PhysAddr;
    uint64_t bar0Length;
    uint64_t bar1PhysAddr;
    uint64_t bar1Length;
    uint64_t bar2PhysAddr;
    uint64_t bar2Length;
    uint64_t bar1WcBudgetBytes;
    uint8_t compressionSupported;
    uint8_t asyncComputeSupported;
    uint8_t reservedCaps[2];
    NVRMGpuClassTable classes;
    char chipName[64];
} NVRMGpuInfo;

typedef struct NVRMOpenAdapter NVRMOpenAdapter;
typedef struct NVRMChannelHandle NVRMChannelHandle;
typedef struct NVRMMemoryHandle NVRMMemoryHandle;
typedef struct NVRMVASpaceHandle NVRMVASpaceHandle;

struct NvKmsKapiFunctionsTable;
struct NvKmsKapiDevice;

typedef void (*NVRMEventCallbackFn)(void *context, uint32_t engineMask);

#define NVRM_ENGINE_GR 0U
#define NVRM_ENGINE_COPY 1U
#define NVRM_ENGINE_NVDEC 2U
#define NVRM_ENGINE_NVENC 3U
#define NVRM_ENGINE_ASYNC_COMPUTE 4U

typedef struct NVRMChannelCreateParams {
    uint32_t gpfifoEntries;     // power of two
    uint32_t engineType;        // 0 = GR/Compute, 1 = Copy, 2 = NVDEC, 3 = NVENC, 4 = Async Compute
    NVRMVASpaceHandle *vaspace; // nullptr = default kernel GMMU VA space
} NVRMChannelCreateParams;

typedef struct NVRMChannelInfo {
    uint64_t gpfifoGpuVa;
    void *gpfifoCpuAddr;
    uint32_t gpfifoEntries;
    uint32_t doorbellToken;
    volatile uint32_t *userdCpuAddr;
    volatile uint32_t *doorbellCpuAddr;
    volatile uint32_t *workSubmitTokenNotif;
    uint64_t pushbufGpuVa;
    uint32_t *pushbufCpuAddr;
    uint32_t pushbufDwords;
    uint32_t clsGpfifo;
    uint8_t extendedBaseSupported;
} NVRMChannelInfo;

#define NVRM_MEM_FLAG_VIDMEM (1U << 0)
#define NVRM_MEM_FLAG_SYSMEM (1U << 1)
#define NVRM_MEM_FLAG_CONTIGUOUS (1U << 2)
#define NVRM_MEM_FLAG_WRITE_COMB (1U << 3)
#define NVRM_MEM_FLAG_CACHED (1U << 4)
#define NVRM_MEM_FLAG_GPU_CACHED (1U << 5)
#define NVRM_MEM_FLAG_READ_ONLY (1U << 6)
#define NVRM_MEM_FLAG_HUGE_PAGE (1U << 7)
#define NVRM_MEM_FLAG_CPU_VISIBLE (1U << 8)
#define NVRM_MEM_FLAG_COMPRESSED (1U << 9)
#define NVRM_MEM_FLAG_DEPTH_Z16 (1U << 10)
#define NVRM_MEM_FLAG_DEPTH_Z24S8 (1U << 11)
#define NVRM_MEM_FLAG_DEPTH_Z32F (1U << 12)
#define NVRM_MEM_FLAG_DEPTH_Z32FS8 (1U << 13)
#define NVRM_MEM_FLAG_STENCIL_S8 (1U << 14)
#define NVRM_MEM_FLAG_DEPTH_MASK (0x1FU << 10)

typedef struct NVRMMemoryDesc {
    uint64_t sizeBytes;
    uint64_t physOrDmaAddr;
    uint64_t bar1BusAddr;
    void *kernelCpuAddr;
    uint32_t flags;
    uint32_t pageCount;
    uint32_t rmMemoryHandle;
    uint32_t pteKind;
} NVRMMemoryDesc;

#define NVRM_DISPLAY_FLIP_FLAG_COMMIT (1U << 0)
#define NVRM_DISPLAY_FLIP_FLAG_TEARING (1U << 1)
#define NVRM_DISPLAY_FLIP_FLAG_BLOCK_LINEAR (1U << 2)
#define NVRM_DISPLAY_FLIP_LOG2_Y_SHIFT 8U
#define NVRM_DISPLAY_FLIP_LOG2_Y_MASK 0x0FU

typedef struct NVRMDisplayFlipRequest {
    uint32_t headIndex;
    uint32_t width;
    uint32_t height;
    uint32_t pitch;
    uint32_t pixelFormat; // 0 = A8R8G8B8, 1 = X8R8G8B8, 2 = A2B10G10R10
    uint32_t flags;       // bit 0: commit, bit 1: tearing, bit 2: block-linear, bits[11:8]: log2GobsPerBlockY
    const uint64_t *pagePhysAddrs;
    uint32_t pageCount;
    NVRMMemoryHandle *rmMemory;
} NVRMDisplayFlipRequest;

NVRM_EXPORT uint32_t nvrm_kpi_get_version(void);

NVRM_EXPORT NVRMOpenAdapter *nvrm_kpi_lookup_adapter_by_bdf(uint32_t domain,
                                                            uint8_t bus,
                                                            uint8_t device,
                                                            uint8_t function);

NVRM_EXPORT NVRMOpenAdapter *nvrm_kpi_lookup_adapter_by_index(uint32_t gpuIndex);

NVRM_EXPORT IOReturn nvrm_kpi_get_gpu_info(NVRMOpenAdapter *adapter, NVRMGpuInfo *outInfo);

NVRM_EXPORT uint8_t nvrm_kpi_get_display_connected_mask(NVRMOpenAdapter *adapter);

NVRM_EXPORT IOReturn nvrm_kpi_rmapi_op(NVRMOpenAdapter *adapter, void *opsCmd);

NVRM_EXPORT IOReturn nvrm_kpi_vaspace_alloc(NVRMOpenAdapter *adapter,
                                            uint64_t vaBase,
                                            uint64_t vaSize,
                                            NVRMVASpaceHandle **outVaspace);

NVRM_EXPORT void nvrm_kpi_vaspace_free(NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace);

NVRM_EXPORT IOReturn nvrm_kpi_alloc_memory(NVRMOpenAdapter *adapter,
                                           uint64_t sizeBytes,
                                           uint32_t flags,
                                           NVRMMemoryHandle **outHandle,
                                           NVRMMemoryDesc *outDesc);

NVRM_EXPORT IOReturn nvrm_kpi_import_phys_memory(NVRMOpenAdapter *adapter,
                                                 const uint64_t *pagePhysAddrs,
                                                 uint32_t pageCount,
                                                 uint32_t flags,
                                                 NVRMMemoryHandle **outHandle);

NVRM_EXPORT IOReturn nvrm_kpi_import_phys_memory_owned(NVRMOpenAdapter *adapter,
                                                       uint64_t *pagePhysAddrs,
                                                       uint32_t pageCount,
                                                       uint32_t flags,
                                                       NVRMMemoryHandle **outHandle);

NVRM_EXPORT void nvrm_kpi_retain_memory(NVRMMemoryHandle *handle);

NVRM_EXPORT void nvrm_kpi_release_memory(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle);

NVRM_EXPORT void nvrm_kpi_free_memory(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle);

NVRM_EXPORT IOReturn nvrm_kpi_map_gpu_va(NVRMOpenAdapter *adapter,
                                         NVRMVASpaceHandle *vaspace,
                                         NVRMMemoryHandle *memory,
                                         uint64_t fixedGpuVa,
                                         uint64_t offsetBytes,
                                         uint64_t sizeBytes,
                                         uint32_t flags,
                                         uint64_t *outGpuVa);

NVRM_EXPORT void nvrm_kpi_unmap_gpu_va(NVRMOpenAdapter *adapter,
                                       NVRMVASpaceHandle *vaspace,
                                       NVRMMemoryHandle *memory,
                                       uint64_t gpuVa);

NVRM_EXPORT IOReturn nvrm_kpi_unmap_gpu_va_checked(NVRMOpenAdapter *adapter,
                                                   NVRMVASpaceHandle *vaspace,
                                                   NVRMMemoryHandle *memory,
                                                   uint64_t gpuVa);

NVRM_EXPORT IOReturn nvrm_kpi_channel_alloc(NVRMOpenAdapter *adapter,
                                            const NVRMChannelCreateParams *params,
                                            NVRMChannelHandle **outChannel,
                                            NVRMChannelInfo *outInfo);

NVRM_EXPORT void nvrm_kpi_channel_free(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel);

NVRM_EXPORT void nvrm_kpi_channel_kick_doorbell(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint32_t gpPut);

NVRM_EXPORT IOReturn nvrm_kpi_channel_reset(NVRMOpenAdapter *adapter,
                                            NVRMChannelHandle *channel,
                                            uint32_t resetReason,
                                            uint32_t *outGpGet);

#define NVRM_CHANNEL_PRIORITY_LOW 0U
#define NVRM_CHANNEL_PRIORITY_MEDIUM 1U
#define NVRM_CHANNEL_PRIORITY_HIGH 2U

NVRM_EXPORT IOReturn nvrm_kpi_channel_set_priority(NVRMOpenAdapter *adapter,
                                                   NVRMChannelHandle *channel,
                                                   uint32_t priorityLevel);

NVRM_EXPORT bool nvrm_kpi_channel_get_error(NVRMOpenAdapter *adapter,
                                            NVRMChannelHandle *channel,
                                            uint32_t *outErrorCode);

NVRM_EXPORT IOReturn nvrm_kpi_read_ptimer(NVRMOpenAdapter *adapter, uint64_t *outGpuNs);

#define NVRM_TELEMETRY_VALID_PSTATE (1U << 0)
#define NVRM_TELEMETRY_VALID_CLOCKS (1U << 1)
#define NVRM_TELEMETRY_VALID_TEMP (1U << 2)
#define NVRM_TELEMETRY_VALID_POWER (1U << 3)
#define NVRM_TELEMETRY_VALID_UTIL (1U << 4)
#define NVRM_TELEMETRY_VALID_VRAM (1U << 5)

typedef struct NVRMGpuTelemetry {
    uint32_t validMask;
    uint32_t currentPstate;
    uint32_t gpcClkKHz;
    uint32_t dramClkKHz;
    int32_t gpuTempMilliC;
    uint32_t avgPowerMilliW;
    uint32_t powerLimitMilliW;
    uint32_t gpuUtilPct;
    uint32_t memUtilPct;
    uint64_t totalVramBytes;
    uint64_t freeVramBytes;
} NVRMGpuTelemetry;

NVRM_EXPORT void nvrm_kpi_get_power_source(NVRMOpenAdapter *adapter, bool *outAcPlugged, bool *outBatteryPresent);

NVRM_EXPORT IOReturn nvrm_kpi_get_telemetry(NVRMOpenAdapter *adapter, NVRMGpuTelemetry *outTelemetry);

#ifdef DEBUG
NVRM_EXPORT bool nvrm_kpi_get_bar1_usage(NVRMOpenAdapter *adapter,
                                         uint64_t *reserved,
                                         uint64_t *total,
                                         uint64_t *available);
#endif

NVRM_EXPORT IOReturn nvrm_kpi_get_live_telemetry(NVRMOpenAdapter *adapter, NVRMGpuTelemetry *outTelemetry);

typedef void (*NVRMPmHookFn)(void *context);

NVRM_EXPORT IOReturn nvrm_kpi_register_pm_hooks(NVRMOpenAdapter *adapter,
                                                NVRMPmHookFn preSuspend,
                                                NVRMPmHookFn postResume,
                                                void *context);

NVRM_EXPORT void nvrm_kpi_unregister_pm_hooks(NVRMOpenAdapter *adapter, void *context);

NVRM_EXPORT IOReturn nvrm_kpi_power_suspend(NVRMOpenAdapter *adapter);

NVRM_EXPORT IOReturn nvrm_kpi_power_resume(NVRMOpenAdapter *adapter);

NVRM_EXPORT IOReturn nvrm_kpi_register_event_cb(NVRMOpenAdapter *adapter, NVRMEventCallbackFn callback, void *context);

NVRM_EXPORT void nvrm_kpi_unregister_event_cb(NVRMOpenAdapter *adapter, NVRMEventCallbackFn callback, void *context);

NVRM_EXPORT IOReturn nvrm_kpi_get_nvkms_kapi(NVRMOpenAdapter *adapter,
                                             const struct NvKmsKapiFunctionsTable **outTable,
                                             struct NvKmsKapiDevice **outDevice);

NVRM_EXPORT IOReturn nvrm_kpi_display_flip(NVRMOpenAdapter *adapter, const NVRMDisplayFlipRequest *req);

NVRM_EXPORT bool nvrm_kpi_display_is_flip_pending(NVRMOpenAdapter *adapter, uint32_t headIndex);

#ifdef __cplusplus
}
#endif

#endif
