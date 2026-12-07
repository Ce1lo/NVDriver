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

NVRM_EXPORT uint32_t nvrm_kpi_get_version(void) {
    return NVRM_OPEN_KPI_VERSION;
}

NVRM_EXPORT NVRMOpenAdapter *nvrm_kpi_lookup_adapter_by_bdf(
    uint32_t domain, uint8_t bus, uint8_t device, uint8_t function)
{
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

NVRM_EXPORT IOReturn nvrm_kpi_rmapi_op(NVRMOpenAdapter *adapter, void *opsCmd) {
    if (adapter == nullptr || opsCmd == nullptr || !adapter->rmAdapterInit) {
        return kIOReturnNotReady;
    }
    rm_kernel_rmapi_op(nullptr, opsCmd);
    return kIOReturnSuccess;
}

NVRM_EXPORT IOReturn nvrm_kpi_vaspace_alloc(
    NVRMOpenAdapter *adapter, uint64_t vaBase, uint64_t vaSize, NVRMVASpaceHandle **outVaspace)
{
    return NVRMOpenRegistry::rmVaspaceAlloc(adapter, vaBase, vaSize, outVaspace);
}

NVRM_EXPORT void nvrm_kpi_vaspace_free(NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace) {
    NVRMOpenRegistry::rmVaspaceFree(adapter, vaspace);
}

NVRM_EXPORT IOReturn nvrm_kpi_alloc_memory(
    NVRMOpenAdapter   *adapter,
    uint64_t           sizeBytes,
    uint32_t           flags,
    NVRMMemoryHandle **outHandle,
    NVRMMemoryDesc    *outDesc)
{
    return NVRMOpenRegistry::rmMemoryAlloc(adapter, sizeBytes, flags, outHandle, outDesc);
}

NVRM_EXPORT IOReturn nvrm_kpi_import_phys_memory(
    NVRMOpenAdapter   *adapter,
    const uint64_t    *pagePhysAddrs,
    uint32_t           pageCount,
    uint32_t           flags,
    NVRMMemoryHandle **outHandle)
{
    return NVRMOpenRegistry::rmMemoryImportPhys(adapter, pagePhysAddrs, pageCount, flags, outHandle);
}

NVRM_EXPORT void nvrm_kpi_free_memory(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle) {
    NVRMOpenRegistry::rmMemoryFree(adapter, handle);
}

NVRM_EXPORT IOReturn nvrm_kpi_map_gpu_va(
    NVRMOpenAdapter   *adapter,
    NVRMVASpaceHandle *vaspace,
    NVRMMemoryHandle  *memory,
    uint64_t           fixedGpuVa,
    uint64_t           offsetBytes,
    uint64_t           sizeBytes,
    uint32_t           flags,
    uint64_t          *outGpuVa)
{
    return NVRMOpenRegistry::rmMemoryMapGpuVa(
        adapter, vaspace, memory, fixedGpuVa, offsetBytes, sizeBytes, flags, outGpuVa);
}

NVRM_EXPORT void nvrm_kpi_unmap_gpu_va(
    NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace, NVRMMemoryHandle *memory, uint64_t gpuVa)
{
    NVRMOpenRegistry::rmMemoryUnmapGpuVa(adapter, vaspace, memory, gpuVa);
}

NVRM_EXPORT IOReturn nvrm_kpi_channel_alloc(
    NVRMOpenAdapter               *adapter,
    const NVRMChannelCreateParams *params,
    NVRMChannelHandle            **outChannel,
    NVRMChannelInfo               *outInfo)
{
    return NVRMOpenRegistry::rmChannelAlloc(adapter, params, outChannel, outInfo);
}

NVRM_EXPORT void nvrm_kpi_channel_free(NVRMOpenAdapter *adapter, NVRMChannelHandle *channel) {
    NVRMOpenRegistry::rmChannelFree(adapter, channel);
}

NVRM_EXPORT void nvrm_kpi_channel_kick_doorbell(
    NVRMOpenAdapter *adapter, NVRMChannelHandle *channel, uint32_t gpPut)
{
    NVRMOpenRegistry::rmChannelKickDoorbell(adapter, channel, gpPut);
}

NVRM_EXPORT IOReturn nvrm_kpi_register_event_cb(
    NVRMOpenAdapter *adapter, NVRMEventCallbackFn callback, void *context)
{
    if (adapter == nullptr || adapter->eventLock == nullptr || callback == nullptr) {
        return kIOReturnBadArgument;
    }
    const IOInterruptState state = IOSimpleLockLockDisableInterrupt(adapter->eventLock);
    for (uint32_t i = 0; i < kNVRMMaxEventCallbacks; ++i) {
        if (adapter->eventSlots[i].callback == nullptr) {
            adapter->eventSlots[i].callback = callback;
            adapter->eventSlots[i].context  = context;
            IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, state);
            return kIOReturnSuccess;
        }
    }
    IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, state);
    return kIOReturnNoResources;
}

NVRM_EXPORT void nvrm_kpi_unregister_event_cb(
    NVRMOpenAdapter *adapter, NVRMEventCallbackFn callback, void *context)
{
    if (adapter == nullptr || adapter->eventLock == nullptr || callback == nullptr) {
        return;
    }
    const IOInterruptState state = IOSimpleLockLockDisableInterrupt(adapter->eventLock);
    for (uint32_t i = 0; i < kNVRMMaxEventCallbacks; ++i) {
        if (adapter->eventSlots[i].callback == callback && adapter->eventSlots[i].context == context) {
            adapter->eventSlots[i].callback = nullptr;
            adapter->eventSlots[i].context  = nullptr;
            break;
        }
    }
    IOSimpleLockUnlockEnableInterrupt(adapter->eventLock, state);
}

NVRM_EXPORT IOReturn nvrm_kpi_get_nvkms_kapi(
    NVRMOpenAdapter                       *adapter,
    const struct NvKmsKapiFunctionsTable **outTable,
    struct NvKmsKapiDevice               **outDevice)
{
    if (adapter == nullptr || outTable == nullptr || outDevice == nullptr) {
        return kIOReturnBadArgument;
    }
    if (!adapter->nvkmsKapiReady || adapter->nvkmsKapiDevice == nullptr) {
        *outTable  = nullptr;
        *outDevice = nullptr;
        return kIOReturnNotReady;
    }
    *outTable  = &adapter->nvkmsKapiTable;
    *outDevice = adapter->nvkmsKapiDevice;
    return kIOReturnSuccess;
}

NVRM_EXPORT IOReturn nvrm_kpi_display_flip(
    NVRMOpenAdapter *adapter, const NVRMDisplayFlipRequest *req)
{
    return NVRMOpenRegistry::nvkmsDisplayFlip(adapter, req);
}

NVRM_EXPORT bool nvrm_kpi_display_is_flip_pending(
    NVRMOpenAdapter *adapter, uint32_t headIndex)
{
    return NVRMOpenRegistry::nvkmsDisplayIsFlipPending(adapter, headIndex);
}

}
