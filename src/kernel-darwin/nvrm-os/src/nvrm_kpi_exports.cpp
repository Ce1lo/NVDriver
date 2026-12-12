//
// nvrm_kpi_exports.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <string.h>

#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>

#include "NVRMOpen/NVRMOpenKPI.h"
#include "NVRMOpen/NVRMOpenInternal.hpp"

extern "C" {

NVRM_EXPORT uint32_t nvrm_kpi_get_version(void) { return NVRM_OPEN_KPI_VERSION; }

NVRM_EXPORT NVRMOpenAdapter *nvrm_kpi_lookup_adapter_by_bdf(uint32_t domain,
                                                            uint8_t bus,
                                                            uint8_t device,
                                                            uint8_t function) {
    return NVRMOpenRegistry::findByBDF(domain, bus, device, function);
}

NVRM_EXPORT NVRMOpenAdapter *nvrm_kpi_lookup_adapter_by_index(uint32_t gpuIndex) {
    return NVRMOpenRegistry::findByIndex(gpuIndex);
}

NVRM_EXPORT IOReturn nvrm_kpi_get_gpu_info(NVRMOpenAdapter *adapter, NVRMGpuInfo *outInfo) {
    if (adapter == nullptr || outInfo == nullptr) {
        return kIOReturnBadArgument;
    }
    *outInfo = adapter->info;
    return kIOReturnSuccess;
}

NVRM_EXPORT uint8_t nvrm_kpi_get_display_connected_mask(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr) {
        return 0U;
    }
    return __atomic_load_n(&adapter->info.displayConnectedMask, __ATOMIC_ACQUIRE);
}

NVRM_EXPORT IOReturn nvrm_kpi_rmapi_op(NVRMOpenAdapter *adapter, void *opsCmd) {
    if (adapter == nullptr || opsCmd == nullptr || !adapter->rmAdapterInit) {
        return kIOReturnNotReady;
    }
    rm_kernel_rmapi_op(nullptr, opsCmd);
    return kIOReturnSuccess;
}

NVRM_EXPORT IOReturn nvrm_kpi_vaspace_alloc(NVRMOpenAdapter *adapter,
                                            uint64_t vaBase,
                                            uint64_t vaSize,
                                            NVRMVASpaceHandle **outVaspace) {
    return NVRMOpenRegistry::rmVaspaceAlloc(adapter, vaBase, vaSize, outVaspace);
}

NVRM_EXPORT void nvrm_kpi_vaspace_free(NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace) {
    NVRMOpenRegistry::rmVaspaceFree(adapter, vaspace);
}

NVRM_EXPORT IOReturn nvrm_kpi_alloc_memory(NVRMOpenAdapter *adapter,
                                           uint64_t sizeBytes,
                                           uint32_t flags,
                                           NVRMMemoryHandle **outHandle,
                                           NVRMMemoryDesc *outDesc) {
    return NVRMOpenRegistry::rmMemoryAlloc(adapter, sizeBytes, flags, outHandle, outDesc);
}

NVRM_EXPORT IOReturn nvrm_kpi_import_phys_memory(NVRMOpenAdapter *adapter,
                                                 const uint64_t *pagePhysAddrs,
                                                 uint32_t pageCount,
                                                 uint32_t flags,
                                                 NVRMMemoryHandle **outHandle) {
    return NVRMOpenRegistry::rmMemoryImportPhys(adapter, pagePhysAddrs, pageCount, flags, outHandle);
}

NVRM_EXPORT IOReturn nvrm_kpi_import_phys_memory_owned(NVRMOpenAdapter *adapter,
                                                       uint64_t *pagePhysAddrs,
                                                       uint32_t pageCount,
                                                       uint32_t flags,
                                                       NVRMMemoryHandle **outHandle) {
    return NVRMOpenRegistry::rmMemoryImportPhysOwned(adapter, pagePhysAddrs, pageCount, flags, outHandle);
}

NVRM_EXPORT void nvrm_kpi_retain_memory(NVRMMemoryHandle *handle) { NVRMOpenRegistry::rmMemoryRetain(handle); }

NVRM_EXPORT void nvrm_kpi_release_memory(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle) {
    NVRMOpenRegistry::rmMemoryRelease(adapter, handle);
}

NVRM_EXPORT void nvrm_kpi_free_memory(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle) {
    NVRMOpenRegistry::rmMemoryFree(adapter, handle);
}

NVRM_EXPORT IOReturn nvrm_kpi_map_gpu_va(NVRMOpenAdapter *adapter,
                                         NVRMVASpaceHandle *vaspace,
                                         NVRMMemoryHandle *memory,
                                         uint64_t fixedGpuVa,
                                         uint64_t offsetBytes,
                                         uint64_t sizeBytes,
                                         uint32_t flags,
                                         uint64_t *outGpuVa) {
    return NVRMOpenRegistry::rmMemoryMapGpuVa(
        adapter, vaspace, memory, fixedGpuVa, offsetBytes, sizeBytes, flags, outGpuVa);
}

NVRM_EXPORT void nvrm_kpi_unmap_gpu_va(NVRMOpenAdapter *adapter,
                                       NVRMVASpaceHandle *vaspace,
                                       NVRMMemoryHandle *memory,
                                       uint64_t gpuVa) {
    if (nvrm_kpi_unmap_gpu_va_checked(adapter, vaspace, memory, gpuVa) == kIOReturnIOError) {
        NVRM_LOG("GPU VA unmap failed");
    }
}

NVRM_EXPORT IOReturn nvrm_kpi_unmap_gpu_va_checked(NVRMOpenAdapter *adapter,
                                                   NVRMVASpaceHandle *vaspace,
                                                   NVRMMemoryHandle *memory,
                                                   uint64_t gpuVa) {
    return NVRMOpenRegistry::rmMemoryUnmapGpuVa(adapter, vaspace, memory, gpuVa);
}

NVRM_EXPORT IOReturn nvrm_kpi_channel_alloc(NVRMOpenAdapter *adapter,
                                            const NVRMChannelCreateParams *params,
                                            NVRMChannelHandle **outChannel,
                                            NVRMChannelInfo *outInfo) {
    return NVRMOpenRegistry::rmChannelAlloc(adapter, params, outChannel, outInfo);
}

NVRM_EXPORT void nvrm_kpi_channel_free(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel) {
    NVRMOpenRegistry::rmChannelFree(adapter, channel);
}

NVRM_EXPORT void nvrm_kpi_channel_kick_doorbell(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint32_t gpPut) {
    NVRMOpenRegistry::rmChannelKickDoorbell(adapter, channel, gpPut);
}

NVRM_EXPORT IOReturn nvrm_kpi_channel_reset(NVRMOpenAdapter *adapter,
                                            NVRMChannelHandle *channel,
                                            uint32_t resetReason,
                                            uint32_t *outGpGet) {
    return NVRMOpenRegistry::rmChannelReset(adapter, channel, resetReason, outGpGet);
}

NVRM_EXPORT IOReturn nvrm_kpi_channel_set_priority(NVRMOpenAdapter *adapter,
                                                   NVRMChannelHandle *channel,
                                                   uint32_t priorityLevel) {
    return NVRMOpenRegistry::rmChannelSetPriority(adapter, channel, priorityLevel);
}

NVRM_EXPORT bool nvrm_kpi_channel_get_error(NVRMOpenAdapter *adapter,
                                            NVRMChannelHandle *channel,
                                            uint32_t *outErrorCode) {
    return NVRMOpenRegistry::rmChannelGetError(adapter, channel, outErrorCode);
}

NVRM_EXPORT IOReturn nvrm_kpi_read_ptimer(NVRMOpenAdapter *adapter, uint64_t *outGpuNs) {
    return NVRMOpenRegistry::rmReadPtimer(adapter, outGpuNs);
}

NVRM_EXPORT void nvrm_kpi_get_power_source(NVRMOpenAdapter *adapter, bool *outAcPlugged, bool *outBatteryPresent) {
    (void)adapter;
    NVRMOpenRegistry::queryPowerSource(outAcPlugged, outBatteryPresent, false);
}

NVRM_EXPORT IOReturn nvrm_kpi_get_telemetry(NVRMOpenAdapter *adapter, NVRMGpuTelemetry *outTelemetry) {
    return NVRMOpenRegistry::rmQueryTelemetry(adapter, outTelemetry, false);
}

#ifdef DEBUG
NVRM_EXPORT bool nvrm_kpi_get_bar1_usage(NVRMOpenAdapter *adapter,
                                         uint64_t *reserved,
                                         uint64_t *total,
                                         uint64_t *available) {
    return NVRMOpenRegistry::rmGetBar1Usage(adapter, reserved, total, available);
}
#endif

NVRM_EXPORT IOReturn nvrm_kpi_get_live_telemetry(NVRMOpenAdapter *adapter, NVRMGpuTelemetry *outTelemetry) {
    return NVRMOpenRegistry::rmQueryTelemetry(adapter, outTelemetry, true);
}

NVRM_EXPORT IOReturn nvrm_kpi_register_pm_hooks(NVRMOpenAdapter *adapter,
                                                NVRMPmHookFn preSuspend,
                                                NVRMPmHookFn postResume,
                                                void *context) {
    if (adapter == nullptr || adapter->pmHookLock == nullptr) {
        return kIOReturnBadArgument;
    }
    IOLockLock(adapter->pmHookLock);
    adapter->preSuspendHook = preSuspend;
    adapter->postResumeHook = postResume;
    adapter->pmHookContext = context;
    IOLockUnlock(adapter->pmHookLock);
    return kIOReturnSuccess;
}

NVRM_EXPORT void nvrm_kpi_unregister_pm_hooks(NVRMOpenAdapter *adapter, void *context) {
    if (adapter == nullptr || adapter->pmHookLock == nullptr) {
        return;
    }
    IOLockLock(adapter->pmHookLock);
    if (adapter->pmHookContext == context || context == nullptr) {
        adapter->preSuspendHook = nullptr;
        adapter->postResumeHook = nullptr;
        adapter->pmHookContext = nullptr;
    }
    IOLockUnlock(adapter->pmHookLock);
}

NVRM_EXPORT IOReturn nvrm_kpi_power_suspend(NVRMOpenAdapter *adapter) {
    return NVRMOpenRegistry::suspendAdapter(adapter);
}

NVRM_EXPORT IOReturn nvrm_kpi_power_resume(NVRMOpenAdapter *adapter) {
    return NVRMOpenRegistry::resumeAdapter(adapter);
}

NVRM_EXPORT IOReturn nvrm_kpi_register_event_cb(NVRMOpenAdapter *adapter, NVRMEventCallbackFn callback, void *context) {
    if (adapter == nullptr || adapter->eventLock == nullptr || callback == nullptr) {
        return kIOReturnBadArgument;
    }
    const IOInterruptState state = IOSimpleLockLockDisableInterrupt(adapter->eventLock);
    for (uint32_t i = 0; i < kNVRMMaxEventCallbacks; ++i) {
        if (adapter->eventSlots[i].callback == nullptr) {
            adapter->eventSlots[i].callback = callback;
            adapter->eventSlots[i].context = context;
            IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, state);
            return kIOReturnSuccess;
        }
    }
    IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, state);
    return kIOReturnNoResources;
}

NVRM_EXPORT void nvrm_kpi_unregister_event_cb(NVRMOpenAdapter *adapter, NVRMEventCallbackFn callback, void *context) {
    if (adapter == nullptr || adapter->eventLock == nullptr || callback == nullptr) {
        return;
    }
    const IOInterruptState state = IOSimpleLockLockDisableInterrupt(adapter->eventLock);
    for (uint32_t i = 0; i < kNVRMMaxEventCallbacks; ++i) {
        if (adapter->eventSlots[i].callback == callback && adapter->eventSlots[i].context == context) {
            adapter->eventSlots[i].callback = nullptr;
            adapter->eventSlots[i].context = nullptr;
            break;
        }
    }
    IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, state);
}

NVRM_EXPORT IOReturn nvrm_kpi_get_nvkms_kapi(NVRMOpenAdapter *adapter,
                                             const struct NvKmsKapiFunctionsTable **outTable,
                                             struct NvKmsKapiDevice **outDevice) {
    if (adapter == nullptr || outTable == nullptr || outDevice == nullptr) {
        return kIOReturnBadArgument;
    }
    if (!adapter->nvkmsKapiReady || adapter->nvkmsKapiDevice == nullptr) {
        *outTable = nullptr;
        *outDevice = nullptr;
        return kIOReturnNotReady;
    }
    *outTable = &adapter->nvkmsKapiTable;
    *outDevice = adapter->nvkmsKapiDevice;
    return kIOReturnSuccess;
}

NVRM_EXPORT IOReturn nvrm_kpi_display_flip(NVRMOpenAdapter *adapter, const NVRMDisplayFlipRequest *req) {
    return NVRMOpenRegistry::nvkmsDisplayFlip(adapter, req);
}

NVRM_EXPORT bool nvrm_kpi_display_is_flip_pending(NVRMOpenAdapter *adapter, uint32_t headIndex) {
    return NVRMOpenRegistry::nvkmsDisplayIsFlipPending(adapter, headIndex);
}
}
