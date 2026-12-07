//
// nvrm_rmapi_client.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <string.h>

#include <libkern/OSAtomic.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>

#include "NVRMOpen/NVRMOpenInternal.hpp"
#include "NVRMOpen/NVDisplayFramebuffer.hpp"

extern "C" {
#include <os/nv_memory_type.h>
#include <nvos.h>
#include <nv-kernel-rmapi-ops.h>
#include <nvmisc.h>
#include <alloc/alloc_channel.h>
#include <class/cl0000.h>
#include <class/cl0002.h>
#include <class/cl0005.h>
#include <class/cl003e.h>
#include <class/cl0040.h>
#include <class/cl0070.h>
#include <class/cl0071.h>
#include <class/cl0080.h>
#include <class/cl2080.h>
#include <class/cl2080_notification.h>
#include <class/cl50a0.h>
#include <class/cl90f1.h>
#include <class/clb0b5sw.h>
#include <class/clc361.h>
#include <class/clc661.h>
#include <class/clc46f.h>
#include <class/clc56f.h>
#include <class/clc86f.h>
#include <class/clc96f.h>
#include <class/clca6f.h>
#include <ctrl/ctrl0000/ctrl0000gpu.h>
#include <ctrl/ctrl0080/ctrl0080gpu.h>
#include <ctrl/ctrl2080/ctrl2080event.h>
#include <ctrl/ctrl2080/ctrl2080fb.h>
#include <ctrl/ctrla06f/ctrla06fgpfifo.h>
#include <ctrl/ctrlc36f.h>
}

struct NVRMVASpaceHandle {
    NvHandle hVASpace;
    NvHandle hVirtMem;
    uint64_t vaBase;
    uint64_t vaSize;
};

struct NVRMMemoryHandle {
    NvHandle           hMemory;
    NVRMDmaAllocation *dmaAlloc;
    void              *kernelCpuAddr;
    uint64_t           sizeBytes;
    uint64_t           physOrDmaAddr;
    uint32_t           flags;
    uint32_t           pageCount;
    bool               rmOwned;
    bool               cpuMapped;
};

struct NVRMChannelHandle {
    NVRMOpenAdapter   *adapter;
    NvHandle           hChannel;
    NvHandle           hErrorMem;
    NvHandle           hErrorCtxDma;
    NvHandle           hPushbufMem;
    NvHandle           hPushbufVirt;
    NvHandle           hUserdMem;
    NvHandle           hEngineObjs[4];
    uint32_t           engineObjCount;
    NvHandle           hVirtCtx;
    void              *errorCpuAddr;
    uint64_t           errorGpuVa;
    void              *pushbufMapCpu;
    uint64_t           pushbufBaseGpuVa;
    uint64_t           gpfifoGpuVa;
    void              *gpfifoCpuAddr;
    uint32_t           gpfifoEntries;
    uint64_t           pushbufGpuVa;
    uint32_t          *pushbufCpuAddr;
    uint32_t           pushbufDwords;
    volatile uint32_t *userdCpuAddr;
    volatile uint32_t *doorbellCpuAddr;
    volatile uint32_t *workSubmitTokenNotif;
    uint32_t           doorbellToken;
    uint32_t           clsGpfifo;
};

namespace NVRMOpenRegistry {

static constexpr uint32_t kChannelPushbufBytes = 64U * 1024U;
static constexpr uint32_t kErrorNotifierBytes  = 4096U;
static constexpr uint64_t kExtendedBaseAlign   = 1ULL << 29;

static NV_STATUS rmAllocObj(
    NvHandle hRoot, NvHandle hParent, NvHandle hObject,
    NvV32 hClass, void *params, NvU32 paramsSize)
{
    nvidia_kernel_rmapi_ops_t ops = {};
    ops.op                    = NV04_ALLOC;
    ops.params.alloc.hRoot    = hRoot;
    ops.params.alloc.hObjectParent = hParent;
    ops.params.alloc.hObjectNew    = hObject;
    ops.params.alloc.hClass   = hClass;
    ops.params.alloc.pAllocParms   = NV_PTR_TO_NvP64(params);
    ops.params.alloc.paramsSize    = paramsSize;
    rm_kernel_rmapi_op(nullptr, &ops);
    return ops.params.alloc.status;
}

static NV_STATUS rmAllocMem64(
    NvHandle hRoot, NvHandle hParent, NvHandle hMemory,
    NvV32 hClass, NvU32 flags, void **outAddr, NvU64 *inOutLimit)
{
    nvidia_kernel_rmapi_ops_t ops = {};
    ops.op                                = NV01_ALLOC_MEMORY;
    ops.params.allocMemory64.hRoot        = hRoot;
    ops.params.allocMemory64.hObjectParent = hParent;
    ops.params.allocMemory64.hObjectNew   = hMemory;
    ops.params.allocMemory64.hClass       = hClass;
    ops.params.allocMemory64.flags        = flags;
    ops.params.allocMemory64.pMemory      = NV_PTR_TO_NvP64((outAddr != nullptr) ? *outAddr : nullptr);
    ops.params.allocMemory64.limit        = (inOutLimit != nullptr) ? *inOutLimit : 0;
    rm_kernel_rmapi_op(nullptr, &ops);
    if (ops.params.allocMemory64.status == NV_OK) {
        if (outAddr != nullptr) {
            *outAddr = NvP64_VALUE(ops.params.allocMemory64.pMemory);
        }
        if (inOutLimit != nullptr) {
            *inOutLimit = ops.params.allocMemory64.limit;
        }
    }
    return ops.params.allocMemory64.status;
}

static NV_STATUS rmAllocCtxDma(
    NvHandle hClient, NvHandle hDma, NvV32 hClass, NvU32 flags,
    NvHandle hMemory, NvU64 offset, NvU64 limit)
{
    nvidia_kernel_rmapi_ops_t ops = {};
    ops.op                             = NV04_ALLOC_CONTEXT_DMA;
    ops.params.allocContextDma2.hObjectParent = hClient;
    ops.params.allocContextDma2.hObjectNew    = hDma;
    ops.params.allocContextDma2.hClass = hClass;
    ops.params.allocContextDma2.flags  = flags;
    ops.params.allocContextDma2.hMemory = hMemory;
    ops.params.allocContextDma2.offset = offset;
    ops.params.allocContextDma2.limit  = limit;
    rm_kernel_rmapi_op(nullptr, &ops);
    return ops.params.allocContextDma2.status;
}

static NV_STATUS rmControl(
    NvHandle hClient, NvHandle hObject, NvV32 cmd, void *params, NvU32 paramsSize)
{
    nvidia_kernel_rmapi_ops_t ops = {};
    ops.op                        = NV04_CONTROL;
    ops.params.control.hClient    = hClient;
    ops.params.control.hObject    = hObject;
    ops.params.control.cmd        = cmd;
    ops.params.control.params     = NV_PTR_TO_NvP64(params);
    ops.params.control.paramsSize = paramsSize;
    rm_kernel_rmapi_op(nullptr, &ops);
    return ops.params.control.status;
}

static NV_STATUS rmFreeObj(NvHandle hRoot, NvHandle hParent, NvHandle hObject) {
    if (hRoot == 0 || hObject == 0) {
        return NV_OK;
    }
    nvidia_kernel_rmapi_ops_t ops = {};
    ops.op                       = NV01_FREE;
    ops.params.free.hRoot        = hRoot;
    ops.params.free.hObjectParent = hParent;
    ops.params.free.hObjectOld   = hObject;
    rm_kernel_rmapi_op(nullptr, &ops);
    return ops.params.free.status;
}

static NV_STATUS rmMapMem(
    NvHandle hClient, NvHandle hDevice, NvHandle hMemory,
    NvU64 offset, NvU64 length, void **outAddr, NvU32 flags)
{
    nvidia_kernel_rmapi_ops_t ops = {};
    ops.op                           = NV04_MAP_MEMORY;
    ops.params.mapMemory.hClient     = hClient;
    ops.params.mapMemory.hDevice     = hDevice;
    ops.params.mapMemory.hMemory     = hMemory;
    ops.params.mapMemory.offset      = offset;
    ops.params.mapMemory.length      = length;
    ops.params.mapMemory.flags       = flags;
    rm_kernel_rmapi_op(nullptr, &ops);
    if (ops.params.mapMemory.status == NV_OK && outAddr != nullptr) {
        *outAddr = NvP64_VALUE(ops.params.mapMemory.pLinearAddress);
    }
    return ops.params.mapMemory.status;
}

static void rmUnmapMem(
    NvHandle hClient, NvHandle hDevice, NvHandle hMemory, void *linearAddr, NvU32 flags)
{
    if (hClient == 0 || hMemory == 0 || linearAddr == nullptr) {
        return;
    }
    nvidia_kernel_rmapi_ops_t ops = {};
    ops.op                                = NV04_UNMAP_MEMORY;
    ops.params.unmapMemory.hClient        = hClient;
    ops.params.unmapMemory.hDevice        = hDevice;
    ops.params.unmapMemory.hMemory        = hMemory;
    ops.params.unmapMemory.pLinearAddress = NV_PTR_TO_NvP64(linearAddr);
    ops.params.unmapMemory.flags          = flags;
    rm_kernel_rmapi_op(nullptr, &ops);
}

static NV_STATUS rmMapMemDma(
    NvHandle hClient, NvHandle hDevice, NvHandle hDma, NvHandle hMemory,
    NvU64 offset, NvU64 length, NvU32 flags, NvU64 *inOutDmaOffset)
{
    nvidia_kernel_rmapi_ops_t ops = {};
    ops.op                            = NV04_MAP_MEMORY_DMA;
    ops.params.mapMemoryDma.hClient   = hClient;
    ops.params.mapMemoryDma.hDevice   = hDevice;
    ops.params.mapMemoryDma.hDma      = hDma;
    ops.params.mapMemoryDma.hMemory   = hMemory;
    ops.params.mapMemoryDma.offset    = offset;
    ops.params.mapMemoryDma.length    = length;
    ops.params.mapMemoryDma.flags     = flags;
    ops.params.mapMemoryDma.dmaOffset = (inOutDmaOffset != nullptr) ? *inOutDmaOffset : 0;
    rm_kernel_rmapi_op(nullptr, &ops);
    if (ops.params.mapMemoryDma.status == NV_OK && inOutDmaOffset != nullptr) {
        *inOutDmaOffset = ops.params.mapMemoryDma.dmaOffset;
    }
    return ops.params.mapMemoryDma.status;
}

static void rmUnmapMemDma(
    NvHandle hClient, NvHandle hDevice, NvHandle hDma, NvHandle hMemory,
    NvU32 flags, NvU64 dmaOffset)
{
    if (hClient == 0 || hDma == 0 || hMemory == 0 || dmaOffset == 0) {
        return;
    }
    nvidia_kernel_rmapi_ops_t ops = {};
    ops.op                              = NV04_UNMAP_MEMORY_DMA;
    ops.params.unmapMemoryDma.hClient   = hClient;
    ops.params.unmapMemoryDma.hDevice   = hDevice;
    ops.params.unmapMemoryDma.hDma      = hDma;
    ops.params.unmapMemoryDma.hMemory   = hMemory;
    ops.params.unmapMemoryDma.flags     = flags;
    ops.params.unmapMemoryDma.dmaOffset = dmaOffset;
    rm_kernel_rmapi_op(nullptr, &ops);
}

static void rmNonStallCallback(
    void *arg1, void *arg2, NvHandle hEvent, NvU32 data, NvU32 status)
{
    (void)arg2; (void)hEvent; (void)data; (void)status;
    auto *adapter = static_cast<NVRMOpenAdapter *>(arg1);
    if (adapter != nullptr) {
        notifyAdapterEvents(adapter, 0xFFFFFFFFU);
    }
}

static bool classListContains(const NvU32 *list, NvU32 count, NvU32 target) {
    for (NvU32 i = 0; i < count; ++i) {
        if (list[i] == target) {
            return true;
        }
    }
    return false;
}

static NvU32 selectFirstSupported(const NvU32 *list, NvU32 count, const NvU32 *candidates, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (classListContains(list, count, candidates[i])) {
            return candidates[i];
        }
    }
    return 0;
}

NvHandle rmAllocHandle(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr) {
        return 0;
    }
    volatile SInt32 *counter = reinterpret_cast<volatile SInt32 *>(&adapter->rmNextHandle);
    const SInt32 val = OSIncrementAtomic(counter);
    return static_cast<NvHandle>(0xCA000000U | (static_cast<uint32_t>(val) & 0x00FFFFFFU));
}

bool rmClientInit(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr || !adapter->rmAdapterInit) {
        return false;
    }
    if (adapter->rmClientReady) {
        return true;
    }

    adapter->rmNextHandle = 1;

    NvHandle hClient = 0;
    NV_STATUS st = rmAllocObj(0, 0, 0, NV01_ROOT, &hClient, sizeof(hClient));
    if (st != NV_OK || hClient == 0) {
        NVRM_LOG("rmClientInit: NV01_ROOT alloc failed (0x%x)", st);
        return false;
    }
    adapter->rmClient = hClient;

    NV0000_CTRL_GPU_GET_ID_INFO_PARAMS idInfo = {};
    idInfo.gpuId = adapter->nv.gpu_id;
    st = rmControl(hClient, hClient, NV0000_CTRL_CMD_GPU_GET_ID_INFO, &idInfo, sizeof(idInfo));
    if (st != NV_OK || idInfo.deviceInstance == NV0000_CTRL_GPU_INVALID_ID) {
        NV0000_CTRL_GPU_ATTACH_IDS_PARAMS attach = {};
        attach.gpuIds[0] = adapter->nv.gpu_id;
        attach.gpuIds[1] = NV0000_CTRL_GPU_INVALID_ID;
        rmControl(hClient, hClient, NV0000_CTRL_CMD_GPU_ATTACH_IDS, &attach, sizeof(attach));
        memset(&idInfo, 0, sizeof(idInfo));
        idInfo.gpuId = adapter->nv.gpu_id;
        st = rmControl(hClient, hClient, NV0000_CTRL_CMD_GPU_GET_ID_INFO, &idInfo, sizeof(idInfo));
        if (st != NV_OK) {
            NVRM_LOG("rmClientInit: GPU_GET_ID_INFO failed for gpuId=0x%x (0x%x)", adapter->nv.gpu_id, st);
            rmClientShutdown(adapter);
            return false;
        }
    }

    adapter->rmDeviceInstance    = idInfo.deviceInstance;
    adapter->rmSubDeviceInstance = idInfo.subDeviceInstance;

    const NvHandle hDevice = rmAllocHandle(adapter);
    NV0080_ALLOC_PARAMETERS devParams = {};
    devParams.deviceId     = adapter->rmDeviceInstance;
    devParams.hClientShare = hClient;
    st = rmAllocObj(hClient, hClient, hDevice, NV01_DEVICE_0, &devParams, sizeof(devParams));
    if (st != NV_OK) {
        NVRM_LOG("rmClientInit: NV01_DEVICE_0 alloc failed (0x%x)", st);
        rmClientShutdown(adapter);
        return false;
    }
    adapter->rmDevice = hDevice;

    const NvHandle hSubDevice = rmAllocHandle(adapter);
    NV2080_ALLOC_PARAMETERS subParams = {};
    subParams.subDeviceId = adapter->rmSubDeviceInstance;
    st = rmAllocObj(hClient, hDevice, hSubDevice, NV20_SUBDEVICE_0, &subParams, sizeof(subParams));
    if (st != NV_OK) {
        NVRM_LOG("rmClientInit: NV20_SUBDEVICE_0 alloc failed (0x%x)", st);
        rmClientShutdown(adapter);
        return false;
    }
    adapter->rmSubDevice = hSubDevice;

    // Refine GPU class table from the live hardware class list returned by GSP-RM.
    NV0080_CTRL_GPU_GET_CLASSLIST_PARAMS clsQuery = {};
    if (rmControl(hClient, hDevice, NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &clsQuery, sizeof(clsQuery)) == NV_OK &&
        clsQuery.numClasses > 0 && clsQuery.numClasses <= 512U) {
        auto *clsBuf = static_cast<NvU32 *>(IOMallocZero(sizeof(NvU32) * clsQuery.numClasses));
        if (clsBuf != nullptr) {
            clsQuery.classList = NV_PTR_TO_NvP64(clsBuf);
            if (rmControl(hClient, hDevice, NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &clsQuery, sizeof(clsQuery)) == NV_OK) {
                static const NvU32 kGpfifoCandidates[] = {
                    BLACKWELL_CHANNEL_GPFIFO_B,
                    BLACKWELL_CHANNEL_GPFIFO_A,
                    HOPPER_CHANNEL_GPFIFO_A,
                    AMPERE_CHANNEL_GPFIFO_A,
                    TURING_CHANNEL_GPFIFO_A,
                };
                static const NvU32 kUsermodeCandidates[] = {
                    HOPPER_USERMODE_A,
                    VOLTA_USERMODE_A,
                };
                const NvU32 gpCls = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kGpfifoCandidates, sizeof(kGpfifoCandidates) / sizeof(NvU32));
                if (gpCls != 0) {
                    adapter->info.classes.clsGpfifo = gpCls;
                    adapter->info.extendedBaseSupported =
                        (gpCls == BLACKWELL_CHANNEL_GPFIFO_A || gpCls == BLACKWELL_CHANNEL_GPFIFO_B) ? 1U : 0U;
                }
                const NvU32 umCls = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kUsermodeCandidates, sizeof(kUsermodeCandidates) / sizeof(NvU32));
                if (umCls != 0) {
                    adapter->info.classes.clsUsermode = umCls;
                }
            }
            IOFree(clsBuf, sizeof(NvU32) * clsQuery.numClasses);
        }
    }

    // Query actual VRAM size from GSP-RM rather than relying on BAR1 window size.
    auto *fbInfo = static_cast<NV2080_CTRL_FB_GET_INFO_V2_PARAMS *>(
        IOMallocZero(sizeof(NV2080_CTRL_FB_GET_INFO_V2_PARAMS)));
    if (fbInfo != nullptr) {
        fbInfo->fbInfoListSize      = 1;
        fbInfo->fbInfoList[0].index = NV2080_CTRL_FB_INFO_INDEX_RAM_SIZE;
        if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_FB_GET_INFO_V2, fbInfo, sizeof(*fbInfo)) == NV_OK &&
            fbInfo->fbInfoList[0].data > 0) {
            adapter->info.vramSizeBytes = static_cast<uint64_t>(fbInfo->fbInfoList[0].data) * 1024ULL;
        }
        IOFree(fbInfo, sizeof(NV2080_CTRL_FB_GET_INFO_V2_PARAMS));
    }

    const NvHandle hVirt = rmAllocHandle(adapter);
    NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS virtParams = {};
    st = rmAllocObj(hClient, hDevice, hVirt, NV01_MEMORY_VIRTUAL, &virtParams, sizeof(virtParams));
    if (st != NV_OK) {
        NVRM_LOG("rmClientInit: NV01_MEMORY_VIRTUAL alloc failed (0x%x)", st);
        rmClientShutdown(adapter);
        return false;
    }
    adapter->rmDefaultVirtMem = hVirt;

    const NvHandle hUsermode = rmAllocHandle(adapter);
    const NvU32 umClass = (adapter->info.classes.clsUsermode == HOPPER_USERMODE_A)
        ? HOPPER_USERMODE_A
        : VOLTA_USERMODE_A;
    NV_HOPPER_USERMODE_A_PARAMS hopperUm = {};
    hopperUm.bBar1Mapping = NV_TRUE;
    void *umParamsPtr  = (umClass == HOPPER_USERMODE_A) ? &hopperUm : nullptr;
    NvU32 umParamsSize = (umClass == HOPPER_USERMODE_A) ? sizeof(hopperUm) : 0;

    st = rmAllocObj(hClient, hSubDevice, hUsermode, umClass, umParamsPtr, umParamsSize);
    if (st != NV_OK && umClass == HOPPER_USERMODE_A) {
        st = rmAllocObj(hClient, hSubDevice, hUsermode, VOLTA_USERMODE_A, nullptr, 0);
    }
    if (st == NV_OK) {
        adapter->rmUsermode = hUsermode;
        void *umCpu = nullptr;
        if (rmMapMem(hClient, hSubDevice, hUsermode, 0, NVC361_NV_USERMODE__SIZE, &umCpu, 0) == NV_OK) {
            adapter->rmUsermodeMap = umCpu;
        } else {
            NVRM_LOG("rmClientInit: USERMODE BAR mapping failed");
        }
    } else {
        NVRM_LOG("rmClientInit: USERMODE alloc failed (0x%x)", st);
    }

    const NvHandle hNonStall = rmAllocHandle(adapter);
    auto *cb = static_cast<NVOS10_EVENT_KERNEL_CALLBACK_EX *>(
        IOMallocZero(sizeof(NVOS10_EVENT_KERNEL_CALLBACK_EX)));
    if (cb != nullptr) {
        cb->func = &rmNonStallCallback;
        cb->arg  = adapter;

        NV0005_ALLOC_PARAMETERS evParams = {};
        evParams.hParentClient = hClient;
        evParams.hSrcResource  = hSubDevice;
        evParams.hClass        = NV01_EVENT_KERNEL_CALLBACK_EX;
        evParams.notifyIndex   = NV2080_NOTIFIERS_FIFO_EVENT_MTHD | NV01_EVENT_NONSTALL_INTR;
        evParams.data          = NV_PTR_TO_NvP64(cb);

        if (rmAllocObj(hClient, hSubDevice, hNonStall, NV01_EVENT_KERNEL_CALLBACK_EX, &evParams, sizeof(evParams)) == NV_OK) {
            adapter->rmNonStallCb    = cb;
            adapter->rmNonStallEvent = hNonStall;
            NV2080_CTRL_EVENT_SET_NOTIFICATION_PARAMS notif = {};
            notif.event  = NV2080_NOTIFIERS_FIFO_EVENT_MTHD;
            notif.action = NV2080_CTRL_EVENT_SET_NOTIFICATION_ACTION_REPEAT;
            rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION, &notif, sizeof(notif));
        } else {
            IOFree(cb, sizeof(NVOS10_EVENT_KERNEL_CALLBACK_EX));
        }
    }

    adapter->rmClientReady = true;
    NVRM_LOG("RMAPI client ready (client=0x%x dev=%u gpfifo=0x%04X usermode=%p vram=%llu MiB)",
        adapter->rmClient, adapter->rmDeviceInstance,
        adapter->info.classes.clsGpfifo, adapter->rmUsermodeMap,
        adapter->info.vramSizeBytes >> 20);
    return true;
}

void rmClientShutdown(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr) {
        return;
    }
    adapter->rmClientReady = false;
    const NvHandle hClient = adapter->rmClient;
    if (hClient == 0) {
        return;
    }

    if (adapter->rmNonStallEvent != 0 && adapter->rmSubDevice != 0) {
        NV2080_CTRL_EVENT_SET_NOTIFICATION_PARAMS notif = {};
        notif.event  = NV2080_NOTIFIERS_FIFO_EVENT_MTHD;
        notif.action = NV2080_CTRL_EVENT_SET_NOTIFICATION_ACTION_DISABLE;
        rmControl(hClient, adapter->rmSubDevice, NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION, &notif, sizeof(notif));
        rmFreeObj(hClient, adapter->rmSubDevice, adapter->rmNonStallEvent);
        adapter->rmNonStallEvent = 0;
    }
    if (adapter->rmNonStallCb != nullptr) {
        IOFree(adapter->rmNonStallCb, sizeof(NVOS10_EVENT_KERNEL_CALLBACK_EX));
        adapter->rmNonStallCb = nullptr;
    }

    if (adapter->rmUsermodeMap != nullptr) {
        rmUnmapMem(hClient, adapter->rmSubDevice, adapter->rmUsermode, adapter->rmUsermodeMap, 0);
        adapter->rmUsermodeMap = nullptr;
    }
    if (adapter->rmUsermode != 0) {
        rmFreeObj(hClient, adapter->rmSubDevice, adapter->rmUsermode);
        adapter->rmUsermode = 0;
    }
    if (adapter->rmDefaultVirtMem != 0) {
        rmFreeObj(hClient, adapter->rmDevice, adapter->rmDefaultVirtMem);
        adapter->rmDefaultVirtMem = 0;
    }
    if (adapter->rmSubDevice != 0) {
        rmFreeObj(hClient, adapter->rmDevice, adapter->rmSubDevice);
        adapter->rmSubDevice = 0;
    }
    if (adapter->rmDevice != 0) {
        rmFreeObj(hClient, hClient, adapter->rmDevice);
        adapter->rmDevice = 0;
    }
    rmFreeObj(hClient, hClient, hClient);
    adapter->rmClient = 0;
}

IOReturn rmVaspaceAlloc(
    NVRMOpenAdapter *adapter, uint64_t vaBase, uint64_t vaSize, NVRMVASpaceHandle **outVaspace)
{
    if (adapter == nullptr || outVaspace == nullptr) {
        return kIOReturnBadArgument;
    }
    *outVaspace = nullptr;
    if (!adapter->rmClientReady) {
        return kIOReturnNotReady;
    }

    auto *vas = static_cast<NVRMVASpaceHandle *>(IOMallocZero(sizeof(NVRMVASpaceHandle)));
    if (vas == nullptr) {
        return kIOReturnNoMemory;
    }

    const NvHandle hVASpace = rmAllocHandle(adapter);
    NV_VASPACE_ALLOCATION_PARAMETERS vasParams = {};
    vasParams.index  = NV_VASPACE_ALLOCATION_INDEX_GPU_NEW;
    vasParams.flags  = NV_VASPACE_ALLOCATION_FLAGS_NONE;
    vasParams.vaBase = vaBase;
    vasParams.vaSize = vaSize;

    NV_STATUS st = rmAllocObj(
        adapter->rmClient, adapter->rmDevice, hVASpace, FERMI_VASPACE_A, &vasParams, sizeof(vasParams));
    if (st != NV_OK) {
        IOFree(vas, sizeof(NVRMVASpaceHandle));
        return kIOReturnNoResources;
    }

    const NvHandle hVirt = rmAllocHandle(adapter);
    NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS virtParams = {};
    virtParams.hVASpace = hVASpace;
    st = rmAllocObj(
        adapter->rmClient, adapter->rmDevice, hVirt, NV01_MEMORY_VIRTUAL, &virtParams, sizeof(virtParams));
    if (st != NV_OK) {
        rmFreeObj(adapter->rmClient, adapter->rmDevice, hVASpace);
        IOFree(vas, sizeof(NVRMVASpaceHandle));
        return kIOReturnNoResources;
    }

    vas->hVASpace = hVASpace;
    vas->hVirtMem = hVirt;
    vas->vaBase   = vasParams.vaBase;
    vas->vaSize   = vasParams.vaSize;
    *outVaspace   = vas;
    return kIOReturnSuccess;
}

void rmVaspaceFree(NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace) {
    if (adapter == nullptr || vaspace == nullptr) {
        return;
    }
    if (adapter->rmClientReady) {
        if (vaspace->hVirtMem != 0) {
            rmFreeObj(adapter->rmClient, adapter->rmDevice, vaspace->hVirtMem);
        }
        if (vaspace->hVASpace != 0) {
            rmFreeObj(adapter->rmClient, adapter->rmDevice, vaspace->hVASpace);
        }
    }
    IOFree(vaspace, sizeof(NVRMVASpaceHandle));
}

IOReturn rmMemoryAlloc(
    NVRMOpenAdapter *adapter, uint64_t sizeBytes, uint32_t flags,
    NVRMMemoryHandle **outHandle, NVRMMemoryDesc *outDesc)
{
    if (adapter == nullptr || sizeBytes == 0 || outHandle == nullptr || outDesc == nullptr) {
        return kIOReturnBadArgument;
    }
    *outHandle = nullptr;
    memset(outDesc, 0, sizeof(*outDesc));

    const uint64_t alignedSize = (sizeBytes + 4095ULL) & ~4095ULL;
    const uint32_t pageCount   = static_cast<uint32_t>(alignedSize >> 12);

    auto *handle = static_cast<NVRMMemoryHandle *>(IOMallocZero(sizeof(NVRMMemoryHandle)));
    if (handle == nullptr) {
        return kIOReturnNoMemory;
    }

    if (adapter->rmClientReady) {
        const NvHandle hMem = rmAllocHandle(adapter);
        NV_STATUS st = NV_ERR_GENERIC;

        if ((flags & NVRM_MEM_FLAG_VIDMEM) != 0) {
            NV_MEMORY_ALLOCATION_PARAMS memParams = {};
            memParams.owner     = 0x4E564F53U;
            memParams.type      = NVOS32_TYPE_IMAGE;
            memParams.size      = alignedSize;
            memParams.alignment = 65536ULL;
            memParams.flags     = NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE |
                                  NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT;
            memParams.attr      = DRF_DEF(OS32, _ATTR, _LOCATION, _VIDMEM) |
                                  DRF_DEF(OS32, _ATTR, _COHERENCY, _WRITE_COMBINE);
            if ((flags & NVRM_MEM_FLAG_CONTIGUOUS) != 0) {
                memParams.attr |= DRF_DEF(OS32, _ATTR, _PHYSICALITY, _CONTIGUOUS);
            }
            if ((flags & NVRM_MEM_FLAG_GPU_CACHED) != 0) {
                memParams.attr2 |= DRF_DEF(OS32, _ATTR2, _GPU_CACHEABLE, _YES);
            }
            st = rmAllocObj(
                adapter->rmClient, adapter->rmDevice, hMem, NV01_MEMORY_LOCAL_USER, &memParams, sizeof(memParams));
            if (st == NV_OK) {
                handle->hMemory       = hMem;
                handle->sizeBytes     = memParams.size;
                handle->physOrDmaAddr = memParams.offset;
                handle->flags         = flags;
                handle->pageCount     = static_cast<uint32_t>((memParams.size + 4095ULL) >> 12);
                handle->rmOwned       = true;
            }
        } else {
            NvU32 os02Flags = DRF_DEF(OS02, _FLAGS, _LOCATION, _PCI) |
                              DRF_DEF(OS02, _FLAGS, _KERNEL_MAPPING, _MAP);
            os02Flags |= ((flags & NVRM_MEM_FLAG_CONTIGUOUS) != 0)
                ? DRF_DEF(OS02, _FLAGS, _PHYSICALITY, _CONTIGUOUS)
                : DRF_DEF(OS02, _FLAGS, _PHYSICALITY, _NONCONTIGUOUS);
            if ((flags & NVRM_MEM_FLAG_WRITE_COMB) != 0) {
                os02Flags |= DRF_DEF(OS02, _FLAGS, _COHERENCY, _WRITE_COMBINE);
            } else if ((flags & NVRM_MEM_FLAG_CACHED) != 0) {
                os02Flags |= DRF_DEF(OS02, _FLAGS, _COHERENCY, _CACHED);
            } else {
                os02Flags |= DRF_DEF(OS02, _FLAGS, _COHERENCY, _UNCACHED);
            }
            if ((flags & NVRM_MEM_FLAG_GPU_CACHED) != 0) {
                os02Flags |= DRF_DEF(OS02, _FLAGS, _GPU_CACHEABLE, _YES);
            }

            void *cpuAddr = nullptr;
            NvU64 limit   = alignedSize - 1ULL;
            st = rmAllocMem64(
                adapter->rmClient, adapter->rmDevice, hMem, NV01_MEMORY_SYSTEM, os02Flags, &cpuAddr, &limit);
            if (st == NV_OK) {
                if (cpuAddr == nullptr) {
                    if (rmMapMem(adapter->rmClient, adapter->rmDevice, hMem, 0, alignedSize, &cpuAddr, 0) == NV_OK) {
                        handle->cpuMapped = true;
                    }
                }
                handle->hMemory       = hMem;
                handle->kernelCpuAddr = cpuAddr;
                handle->sizeBytes     = alignedSize;
                handle->flags         = flags;
                handle->pageCount     = pageCount;
                handle->rmOwned       = true;
            }
        }

        if (st == NV_OK) {
            outDesc->sizeBytes      = handle->sizeBytes;
            outDesc->physOrDmaAddr  = handle->physOrDmaAddr;
            outDesc->kernelCpuAddr  = handle->kernelCpuAddr;
            outDesc->flags          = handle->flags;
            outDesc->pageCount      = handle->pageCount;
            outDesc->rmMemoryHandle = handle->hMemory;
            *outHandle = handle;
            return kIOReturnSuccess;
        }
    }

    // Fallback to direct DMA pages when RM client is unavailable or sysmem-only.
    const NvBool contig = ((flags & NVRM_MEM_FLAG_CONTIGUOUS) != 0) ? NV_TRUE : NV_FALSE;
    const NvU32 cacheType = ((flags & NVRM_MEM_FLAG_WRITE_COMB) != 0) ? NV_MEMORY_WRITECOMBINED
                          : ((flags & NVRM_MEM_FLAG_CACHED) != 0)     ? NV_MEMORY_CACHED
                                                                      : NV_MEMORY_UNCACHED;
    auto *pteArray = static_cast<NvU64 *>(IOMallocZero(sizeof(NvU64) * pageCount));
    if (pteArray == nullptr) {
        IOFree(handle, sizeof(NVRMMemoryHandle));
        return kIOReturnNoMemory;
    }

    void *privData = nullptr;
    const NV_STATUS st = nv_alloc_pages(
        &adapter->nv, pageCount, 4096ULL, contig, cacheType, NV_TRUE, NV_FALSE, -1, pteArray, &privData);
    const uint64_t firstAddr = pteArray[0];
    IOFree(pteArray, sizeof(NvU64) * pageCount);

    if (st != NV_OK || privData == nullptr) {
        IOFree(handle, sizeof(NVRMMemoryHandle));
        return kIOReturnNoMemory;
    }

    auto *dmaAlloc        = static_cast<NVRMDmaAllocation *>(privData);
    handle->dmaAlloc      = dmaAlloc;
    handle->kernelCpuAddr = dmaAlloc->kernelAddr;
    handle->physOrDmaAddr = firstAddr;
    handle->sizeBytes     = alignedSize;
    handle->flags         = flags;
    handle->pageCount     = pageCount;

    outDesc->sizeBytes      = handle->sizeBytes;
    outDesc->physOrDmaAddr  = firstAddr;
    outDesc->kernelCpuAddr  = dmaAlloc->kernelAddr;
    outDesc->flags          = flags;
    outDesc->pageCount      = pageCount;
    outDesc->rmMemoryHandle = 0;
    *outHandle = handle;
    return kIOReturnSuccess;
}

IOReturn rmMemoryImportPhys(
    NVRMOpenAdapter *adapter, const uint64_t *pagePhysAddrs, uint32_t pageCount,
    uint32_t flags, NVRMMemoryHandle **outHandle)
{
    if (adapter == nullptr || pagePhysAddrs == nullptr || pageCount == 0 || outHandle == nullptr) {
        return kIOReturnBadArgument;
    }
    *outHandle = nullptr;
    if (!adapter->rmClientReady) {
        return kIOReturnNotReady;
    }

    bool contiguous = true;
    for (uint32_t i = 1; i < pageCount; ++i) {
        if (pagePhysAddrs[i] != pagePhysAddrs[i - 1] + 4096ULL) {
            contiguous = false;
            break;
        }
    }

    const uint64_t sizeBytes = static_cast<uint64_t>(pageCount) << 12;
    const NvHandle hMem      = rmAllocHandle(adapter);

    NV_OS_DESC_MEMORY_ALLOCATION_PARAMS osDesc = {};
    osDesc.type  = NVOS32_TYPE_IMAGE;
    osDesc.limit = sizeBytes - 1ULL;
    osDesc.attr  = DRF_DEF(OS32, _ATTR, _LOCATION, _PCI);
    if ((flags & NVRM_MEM_FLAG_WRITE_COMB) != 0) {
        osDesc.attr |= DRF_DEF(OS32, _ATTR, _COHERENCY, _WRITE_COMBINE);
    } else if ((flags & NVRM_MEM_FLAG_CACHED) != 0) {
        osDesc.attr |= DRF_DEF(OS32, _ATTR, _COHERENCY, _CACHED);
    } else {
        osDesc.attr |= DRF_DEF(OS32, _ATTR, _COHERENCY, _UNCACHED);
    }
    if ((flags & NVRM_MEM_FLAG_GPU_CACHED) != 0) {
        osDesc.attr2 |= DRF_DEF(OS32, _ATTR2, _GPU_CACHEABLE, _YES);
    }

    NV_STATUS st = NV_ERR_GENERIC;
    if (contiguous) {
        osDesc.attr          |= DRF_DEF(OS32, _ATTR, _PHYSICALITY, _CONTIGUOUS);
        // NVOS32_DESCRIPTOR_TYPE_OS_PHYS_ADDR expects the physical address value in descriptor.
        osDesc.descriptor     = NV_PTR_TO_NvP64(reinterpret_cast<void *>(static_cast<uintptr_t>(pagePhysAddrs[0])));
        osDesc.descriptorType = NVOS32_DESCRIPTOR_TYPE_OS_PHYS_ADDR;
        st = rmAllocObj(
            adapter->rmClient, adapter->rmDevice, hMem, NV01_MEMORY_SYSTEM_OS_DESCRIPTOR,
            &osDesc, sizeof(osDesc));
    } else {
        auto *imp = static_cast<NVRMSgtImport *>(IOMallocZero(sizeof(NVRMSgtImport)));
        if (imp == nullptr) {
            return kIOReturnNoMemory;
        }
        imp->physPages = static_cast<uint64_t *>(IOMallocZero(sizeof(uint64_t) * pageCount));
        if (imp->physPages == nullptr) {
            IOFree(imp, sizeof(NVRMSgtImport));
            return kIOReturnNoMemory;
        }
        memcpy(imp->physPages, pagePhysAddrs, sizeof(uint64_t) * pageCount);
        imp->pageCount = pageCount;
        imp->ownsPages = true;

        NVOS32_DESCRIPTOR_TYPE_OS_SGT_PTR_PARAMETERS sgtParams = {};
        sgtParams.sgt = NV_PTR_TO_NvP64(imp);
        sgtParams.gem = NvP64_NULL;

        osDesc.attr          |= DRF_DEF(OS32, _ATTR, _PHYSICALITY, _NONCONTIGUOUS);
        osDesc.descriptor     = NV_PTR_TO_NvP64(&sgtParams);
        osDesc.descriptorType = NVOS32_DESCRIPTOR_TYPE_OS_SGT_PTR;
        st = rmAllocObj(
            adapter->rmClient, adapter->rmDevice, hMem, NV01_MEMORY_SYSTEM_OS_DESCRIPTOR,
            &osDesc, sizeof(osDesc));
        if (st != NV_OK) {
            IOFree(imp->physPages, sizeof(uint64_t) * pageCount);
            IOFree(imp, sizeof(NVRMSgtImport));
            return kIOReturnIOError;
        }
    }

    if (st != NV_OK) {
        return kIOReturnIOError;
    }

    auto *handle = static_cast<NVRMMemoryHandle *>(IOMallocZero(sizeof(NVRMMemoryHandle)));
    if (handle == nullptr) {
        rmFreeObj(adapter->rmClient, adapter->rmDevice, hMem);
        return kIOReturnNoMemory;
    }
    handle->hMemory       = hMem;
    handle->physOrDmaAddr = pagePhysAddrs[0];
    handle->sizeBytes     = sizeBytes;
    handle->flags         = flags;
    handle->pageCount     = pageCount;
    handle->rmOwned       = true;
    *outHandle = handle;
    return kIOReturnSuccess;
}

void rmMemoryFree(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle) {
    if (adapter == nullptr || handle == nullptr) {
        return;
    }
    if (handle->rmOwned && adapter->rmClientReady) {
        if (handle->cpuMapped && handle->kernelCpuAddr != nullptr) {
            rmUnmapMem(adapter->rmClient, adapter->rmDevice, handle->hMemory, handle->kernelCpuAddr, 0);
        }
        if (handle->hMemory != 0) {
            rmFreeObj(adapter->rmClient, adapter->rmDevice, handle->hMemory);
        }
    } else if (handle->dmaAlloc != nullptr) {
        const NvBool contig = handle->dmaAlloc->contiguous ? NV_TRUE : NV_FALSE;
        nv_free_pages(&adapter->nv, handle->dmaAlloc->pageCount, contig, handle->dmaAlloc->cacheMode, handle->dmaAlloc);
    }
    IOFree(handle, sizeof(NVRMMemoryHandle));
}

IOReturn rmMemoryMapGpuVa(
    NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace, NVRMMemoryHandle *memory,
    uint64_t fixedGpuVa, uint64_t offsetBytes, uint64_t sizeBytes, uint32_t flags,
    uint64_t *outGpuVa)
{
    if (adapter == nullptr || memory == nullptr || outGpuVa == nullptr) {
        return kIOReturnBadArgument;
    }
    *outGpuVa = 0;
    if (!adapter->rmClientReady || !memory->rmOwned || memory->hMemory == 0) {
        return kIOReturnNotReady;
    }

    const NvHandle hDma = (vaspace != nullptr && vaspace->hVirtMem != 0)
        ? vaspace->hVirtMem
        : adapter->rmDefaultVirtMem;
    const uint64_t mapLen = (sizeBytes != 0) ? sizeBytes : memory->sizeBytes;

    NvU32 dmaFlags = DRF_DEF(OS46, _FLAGS, _CACHE_SNOOP, _ENABLE);
    if ((flags & NVRM_MEM_FLAG_READ_ONLY) != 0) {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_ONLY);
    } else {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_WRITE);
    }

    NvU64 gpuVa = fixedGpuVa;
    if (fixedGpuVa != 0) {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _DMA_OFFSET_FIXED, _TRUE);
    }

    const NV_STATUS st = rmMapMemDma(
        adapter->rmClient, adapter->rmDevice, hDma, memory->hMemory,
        offsetBytes, mapLen, dmaFlags, &gpuVa);
    if (st != NV_OK) {
        return kIOReturnIOError;
    }

    *outGpuVa = gpuVa;
    return kIOReturnSuccess;
}

void rmMemoryUnmapGpuVa(
    NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace, NVRMMemoryHandle *memory, uint64_t gpuVa)
{
    if (adapter == nullptr || memory == nullptr || gpuVa == 0 || !adapter->rmClientReady || !memory->rmOwned) {
        return;
    }
    const NvHandle hDma = (vaspace != nullptr && vaspace->hVirtMem != 0)
        ? vaspace->hVirtMem
        : adapter->rmDefaultVirtMem;
    rmUnmapMemDma(adapter->rmClient, adapter->rmDevice, hDma, memory->hMemory, 0, gpuVa);
}

static NvU32 translateEngineType(uint32_t engineType) {
    switch (engineType) {
        case 1:  return NV2080_ENGINE_TYPE_COPY0;
        case 2:  return NV2080_ENGINE_TYPE_NVDEC0;
        case 3:  return NV2080_ENGINE_TYPE_NVENC0;
        default: return NV2080_ENGINE_TYPE_GR0;
    }
}

IOReturn rmChannelAlloc(
    NVRMOpenAdapter *adapter, const NVRMChannelCreateParams *params,
    NVRMChannelHandle **outChannel, NVRMChannelInfo *outInfo)
{
    if (adapter == nullptr || params == nullptr || outChannel == nullptr || outInfo == nullptr) {
        return kIOReturnBadArgument;
    }
    *outChannel = nullptr;
    memset(outInfo, 0, sizeof(*outInfo));

    if (!adapter->rmClientReady) {
        return kIOReturnNotReady;
    }

    const uint32_t entries = (params->gpfifoEntries >= 64U && (params->gpfifoEntries & (params->gpfifoEntries - 1U)) == 0)
        ? params->gpfifoEntries
        : 1024U;
    const uint64_t gpfifoBytes = ((static_cast<uint64_t>(entries) * 8ULL) + 4095ULL) & ~4095ULL;
    const uint64_t totalPbBytes = gpfifoBytes + kChannelPushbufBytes;

    auto *ch = static_cast<NVRMChannelHandle *>(IOMallocZero(sizeof(NVRMChannelHandle)));
    if (ch == nullptr) {
        return kIOReturnNoMemory;
    }
    ch->adapter       = adapter;
    ch->gpfifoEntries = entries;
    ch->clsGpfifo     = adapter->info.classes.clsGpfifo;

    const NvHandle hClient = adapter->rmClient;
    const NvHandle hDevice = adapter->rmDevice;
    const NvHandle hVaspace = (params->vaspace != nullptr) ? params->vaspace->hVASpace : 0;
    const NvHandle hVirtCtx = (params->vaspace != nullptr && params->vaspace->hVirtMem != 0)
        ? params->vaspace->hVirtMem
        : adapter->rmDefaultVirtMem;
    ch->hVirtCtx = hVirtCtx;

    ch->hErrorMem = rmAllocHandle(adapter);
    NvU64 errLimit = kErrorNotifierBytes - 1ULL;
    void *errCpu   = nullptr;
    NV_STATUS st = rmAllocMem64(
        hClient, hDevice, ch->hErrorMem, NV01_MEMORY_SYSTEM,
        DRF_DEF(OS02, _FLAGS, _PHYSICALITY, _NONCONTIGUOUS) |
        DRF_DEF(OS02, _FLAGS, _LOCATION, _PCI) |
        DRF_DEF(OS02, _FLAGS, _COHERENCY, _CACHED) |
        DRF_DEF(OS02, _FLAGS, _KERNEL_MAPPING, _MAP),
        &errCpu, &errLimit);
    if (st != NV_OK) {
        rmChannelFree(adapter, ch);
        return kIOReturnNoMemory;
    }
    if (errCpu == nullptr) {
        st = rmMapMem(hClient, hDevice, ch->hErrorMem, 0, kErrorNotifierBytes, &errCpu, 0);
        if (st != NV_OK) {
            rmChannelFree(adapter, ch);
            return kIOReturnNoMemory;
        }
    }
    memset(errCpu, 0, kErrorNotifierBytes);
    ch->errorCpuAddr = errCpu;

    st = rmMapMemDma(
        hClient, hDevice, hVirtCtx, ch->hErrorMem, 0, kErrorNotifierBytes,
        DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_WRITE) | DRF_DEF(OS46, _FLAGS, _CACHE_SNOOP, _ENABLE),
        &ch->errorGpuVa);
    if (st != NV_OK) {
        rmChannelFree(adapter, ch);
        return kIOReturnIOError;
    }

    ch->hErrorCtxDma = rmAllocHandle(adapter);
    st = rmAllocCtxDma(
        hClient, ch->hErrorCtxDma, NV01_CONTEXT_DMA,
        DRF_DEF(OS03, _FLAGS, _ACCESS, _READ_WRITE) | DRF_DEF(OS03, _FLAGS, _HASH_TABLE, _DISABLE),
        ch->hErrorMem, 0, kErrorNotifierBytes - 1ULL);
    if (st != NV_OK) {
        rmChannelFree(adapter, ch);
        return kIOReturnIOError;
    }

    ch->hPushbufMem = rmAllocHandle(adapter);
    NvU64 pbLimit = totalPbBytes - 1ULL;
    void *pbCpu   = nullptr;
    st = rmAllocMem64(
        hClient, hDevice, ch->hPushbufMem, NV01_MEMORY_SYSTEM,
        DRF_DEF(OS02, _FLAGS, _PHYSICALITY, _NONCONTIGUOUS) |
        DRF_DEF(OS02, _FLAGS, _LOCATION, _PCI) |
        DRF_DEF(OS02, _FLAGS, _COHERENCY, _WRITE_COMBINE) |
        DRF_DEF(OS02, _FLAGS, _KERNEL_MAPPING, _MAP),
        &pbCpu, &pbLimit);
    if (st != NV_OK) {
        rmChannelFree(adapter, ch);
        return kIOReturnNoMemory;
    }
    if (pbCpu == nullptr) {
        st = rmMapMem(hClient, hDevice, ch->hPushbufMem, 0, totalPbBytes, &pbCpu, 0);
        if (st != NV_OK) {
            rmChannelFree(adapter, ch);
            return kIOReturnNoMemory;
        }
    }
    memset(pbCpu, 0, static_cast<size_t>(totalPbBytes));
    ch->pushbufMapCpu = pbCpu;

    // Reserve aligned GPU VA via NV50_MEMORY_VIRTUAL so GPFIFO+pushbuffer never straddle
    // a 512 MiB extended-base boundary on Blackwell.
    NvU64 pbGpuVa = 0;
    if (adapter->info.extendedBaseSupported != 0) {
        ch->hPushbufVirt = rmAllocHandle(adapter);
        NV_MEMORY_ALLOCATION_PARAMS virtAlloc = {};
        virtAlloc.owner     = 0x4E564348U;
        virtAlloc.type      = NVOS32_TYPE_IMAGE;
        virtAlloc.size      = totalPbBytes;
        virtAlloc.alignment = kExtendedBaseAlign;
        virtAlloc.hVASpace  = hVaspace;
        virtAlloc.flags     = NVOS32_ALLOC_FLAGS_VIRTUAL | NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;
        if (rmAllocObj(hClient, hDevice, ch->hPushbufVirt, NV50_MEMORY_VIRTUAL, &virtAlloc, sizeof(virtAlloc)) == NV_OK) {
            pbGpuVa = virtAlloc.offset;
        } else {
            ch->hPushbufVirt = 0;
        }
    }

    NvU32 pbMapFlags = DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_WRITE) |
                       DRF_DEF(OS46, _FLAGS, _CACHE_SNOOP, _ENABLE);
    if (pbGpuVa != 0) {
        pbMapFlags |= DRF_DEF(OS46, _FLAGS, _DMA_OFFSET_FIXED, _TRUE);
    }
    st = rmMapMemDma(hClient, hDevice, hVirtCtx, ch->hPushbufMem, 0, totalPbBytes, pbMapFlags, &pbGpuVa);
    if (st != NV_OK) {
        rmChannelFree(adapter, ch);
        return kIOReturnIOError;
    }

    ch->pushbufBaseGpuVa = pbGpuVa;
    ch->gpfifoGpuVa      = pbGpuVa;
    ch->gpfifoCpuAddr    = pbCpu;
    ch->pushbufGpuVa     = pbGpuVa + gpfifoBytes;
    ch->pushbufCpuAddr   = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(pbCpu) + gpfifoBytes);
    ch->pushbufDwords    = kChannelPushbufBytes / sizeof(uint32_t);

    // USERD lives in persistent uncached VIDMEM (sizeof(Nvc46fControl) == 512 bytes).
    ch->hUserdMem = rmAllocHandle(adapter);
    NV_MEMORY_ALLOCATION_PARAMS userdParams = {};
    userdParams.owner     = 0x4E565544U;
    userdParams.type      = NVOS32_TYPE_DMA;
    userdParams.size      = sizeof(Nvc46fControl);
    userdParams.alignment = sizeof(Nvc46fControl);
    userdParams.flags     = NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE |
                            NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM |
                            NVOS32_ALLOC_FLAGS_FORCE_MEM_GROWS_DOWN;
    userdParams.attr      = DRF_DEF(OS32, _ATTR, _LOCATION, _VIDMEM) |
                            DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _4KB) |
                            DRF_DEF(OS32, _ATTR, _COHERENCY, _UNCACHED);
    st = rmAllocObj(
        hClient, hDevice, ch->hUserdMem, NV01_MEMORY_LOCAL_USER, &userdParams, sizeof(userdParams));
    if (st != NV_OK) {
        rmChannelFree(adapter, ch);
        return kIOReturnNoMemory;
    }

    void *userdCpu = nullptr;
    st = rmMapMem(hClient, hDevice, ch->hUserdMem, 0, sizeof(Nvc46fControl), &userdCpu, 0);
    if (st != NV_OK || userdCpu == nullptr) {
        rmChannelFree(adapter, ch);
        return kIOReturnNoMemory;
    }
    ch->userdCpuAddr = static_cast<volatile uint32_t *>(userdCpu);

    const NvU32 nvEngine = translateEngineType(params->engineType);
    ch->hChannel = rmAllocHandle(adapter);
    NV_CHANNEL_ALLOC_PARAMS chParams = {};
    chParams.hObjectError    = ch->hErrorCtxDma;
    chParams.gpFifoOffset    = ch->gpfifoGpuVa;
    chParams.gpFifoEntries   = ch->gpfifoEntries;
    chParams.hVASpace        = hVaspace;
    chParams.hUserdMemory[0] = ch->hUserdMem;
    chParams.userdOffset[0]  = 0;
    chParams.engineType      = nvEngine;

    st = rmAllocObj(hClient, hDevice, ch->hChannel, ch->clsGpfifo, &chParams, sizeof(chParams));
    if (st != NV_OK) {
        NVRM_LOG("rmChannelAlloc: GPFIFO class 0x%04X alloc failed (0x%x)", ch->clsGpfifo, st);
        ch->hChannel = 0;
        rmChannelFree(adapter, ch);
        return kIOReturnNoResources;
    }

    NVA06F_CTRL_BIND_PARAMS bindParams = {};
    bindParams.engineType = nvEngine;
    st = rmControl(hClient, ch->hChannel, NVA06F_CTRL_CMD_BIND, &bindParams, sizeof(bindParams));
    if (st != NV_OK) {
        NVRM_LOG("rmChannelAlloc: NVA06F_CTRL_CMD_BIND failed (0x%x)", st);
        rmChannelFree(adapter, ch);
        return kIOReturnIOError;
    }

    NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS schedParams = {};
    schedParams.bEnable = NV_TRUE;
    st = rmControl(hClient, ch->hChannel, NVA06F_CTRL_CMD_GPFIFO_SCHEDULE, &schedParams, sizeof(schedParams));
    if (st != NV_OK) {
        NVRM_LOG("rmChannelAlloc: NVA06F_CTRL_CMD_GPFIFO_SCHEDULE failed (0x%x)", st);
        rmChannelFree(adapter, ch);
        return kIOReturnIOError;
    }

    NVC36F_CTRL_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX_PARAMS notifIdx = {};
    notifIdx.index = NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN;
    if (rmControl(hClient, ch->hChannel, NVC36F_CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX,
                  &notifIdx, sizeof(notifIdx)) == NV_OK) {
        auto *notifs = static_cast<volatile NvNotification *>(ch->errorCpuAddr);
        ch->workSubmitTokenNotif = &notifs[NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN].info32;
    }

    NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS tokenParams = {};
    st = rmControl(hClient, ch->hChannel, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
                   &tokenParams, sizeof(tokenParams));
    if (st != NV_OK) {
        NVRM_LOG("rmChannelAlloc: GET_WORK_SUBMIT_TOKEN failed (0x%x)", st);
        rmChannelFree(adapter, ch);
        return kIOReturnIOError;
    }
    ch->doorbellToken = tokenParams.workSubmitToken;
    if (adapter->rmUsermodeMap != nullptr) {
        ch->doorbellCpuAddr = reinterpret_cast<volatile uint32_t *>(
            static_cast<uint8_t *>(adapter->rmUsermodeMap) + NVC361_NOTIFY_CHANNEL_PENDING);
    }

    uint32_t engClasses[3] = {};
    uint32_t engCount      = 0;
    if (params->engineType == 0) {
        if (adapter->info.classes.clsEng3D != 0)   engClasses[engCount++] = adapter->info.classes.clsEng3D;
        if (adapter->info.classes.clsCompute != 0) engClasses[engCount++] = adapter->info.classes.clsCompute;
        if (adapter->info.classes.clsCopy != 0)    engClasses[engCount++] = adapter->info.classes.clsCopy;
    } else if (params->engineType == 1 && adapter->info.classes.clsCopy != 0) {
        engClasses[engCount++] = adapter->info.classes.clsCopy;
    } else if (params->engineType == 2 && adapter->info.classes.clsNvdec != 0) {
        engClasses[engCount++] = adapter->info.classes.clsNvdec;
    } else if (params->engineType == 3 && adapter->info.classes.clsNvenc != 0) {
        engClasses[engCount++] = adapter->info.classes.clsNvenc;
    }

    for (uint32_t i = 0; i < engCount && ch->engineObjCount < 4U; ++i) {
        const NvHandle hEng = rmAllocHandle(adapter);
        NV_STATUS engSt = NV_ERR_GENERIC;
        if (engClasses[i] == adapter->info.classes.clsCopy) {
            NVB0B5_ALLOCATION_PARAMETERS ceParams = {};
            ceParams.version    = NVB0B5_ALLOCATION_PARAMETERS_VERSION_1;
            ceParams.engineType = NV2080_ENGINE_TYPE_COPY0;
            engSt = rmAllocObj(hClient, ch->hChannel, hEng, engClasses[i], &ceParams, sizeof(ceParams));
        } else {
            engSt = rmAllocObj(hClient, ch->hChannel, hEng, engClasses[i], nullptr, 0);
        }
        if (engSt == NV_OK) {
            ch->hEngineObjs[ch->engineObjCount++] = hEng;
        }
    }

    outInfo->gpfifoGpuVa           = ch->gpfifoGpuVa;
    outInfo->gpfifoCpuAddr         = ch->gpfifoCpuAddr;
    outInfo->gpfifoEntries         = ch->gpfifoEntries;
    outInfo->doorbellToken         = ch->doorbellToken;
    outInfo->userdCpuAddr          = ch->userdCpuAddr;
    outInfo->doorbellCpuAddr       = ch->doorbellCpuAddr;
    outInfo->workSubmitTokenNotif  = ch->workSubmitTokenNotif;
    outInfo->pushbufGpuVa          = ch->pushbufGpuVa;
    outInfo->pushbufCpuAddr        = ch->pushbufCpuAddr;
    outInfo->pushbufDwords         = ch->pushbufDwords;
    outInfo->clsGpfifo             = ch->clsGpfifo;
    outInfo->extendedBaseSupported = adapter->info.extendedBaseSupported;

    *outChannel = ch;
    return kIOReturnSuccess;
}

void rmChannelFree(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch) {
    if (ch == nullptr) {
        return;
    }
    if (adapter != nullptr && adapter->rmClientReady) {
        const NvHandle hClient = adapter->rmClient;
        const NvHandle hDevice = adapter->rmDevice;

        for (uint32_t i = 0; i < ch->engineObjCount; ++i) {
            rmFreeObj(hClient, ch->hChannel, ch->hEngineObjs[i]);
        }
        if (ch->hChannel != 0) {
            rmFreeObj(hClient, hDevice, ch->hChannel);
        }
        if (ch->userdCpuAddr != nullptr) {
            rmUnmapMem(hClient, hDevice, ch->hUserdMem, const_cast<uint32_t *>(ch->userdCpuAddr), 0);
        }
        if (ch->hUserdMem != 0) {
            rmFreeObj(hClient, hDevice, ch->hUserdMem);
        }
        if (ch->pushbufBaseGpuVa != 0) {
            rmUnmapMemDma(hClient, hDevice, ch->hVirtCtx, ch->hPushbufMem, 0, ch->pushbufBaseGpuVa);
        }
        if (ch->hPushbufVirt != 0) {
            rmFreeObj(hClient, hDevice, ch->hPushbufVirt);
        }
        if (ch->pushbufMapCpu != nullptr) {
            rmUnmapMem(hClient, hDevice, ch->hPushbufMem, ch->pushbufMapCpu, 0);
        }
        if (ch->hPushbufMem != 0) {
            rmFreeObj(hClient, hDevice, ch->hPushbufMem);
        }
        if (ch->hErrorCtxDma != 0) {
            rmFreeObj(hClient, hClient, ch->hErrorCtxDma);
        }
        if (ch->errorGpuVa != 0) {
            rmUnmapMemDma(hClient, hDevice, ch->hVirtCtx, ch->hErrorMem, 0, ch->errorGpuVa);
        }
        if (ch->errorCpuAddr != nullptr) {
            rmUnmapMem(hClient, hDevice, ch->hErrorMem, ch->errorCpuAddr, 0);
        }
        if (ch->hErrorMem != 0) {
            rmFreeObj(hClient, hDevice, ch->hErrorMem);
        }
    }
    IOFree(ch, sizeof(NVRMChannelHandle));
}

void rmChannelKickDoorbell(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch, uint32_t gpPut) {
    (void)adapter;
    if (ch == nullptr) {
        return;
    }
    __asm__ __volatile__("sfence" ::: "memory");
    if (ch->userdCpuAddr != nullptr) {
        // NV_RAMUSERD_GP_PUT is at byte offset 0x8C (dword 0x23).
        ch->userdCpuAddr[0x23] = gpPut;
    }
    __asm__ __volatile__("sfence" ::: "memory");
    if (ch->doorbellCpuAddr != nullptr) {
        uint32_t token = ch->doorbellToken;
        if (ch->workSubmitTokenNotif != nullptr) {
            const uint32_t liveToken = *ch->workSubmitTokenNotif;
            if (liveToken != 0) {
                token = liveToken;
            }
        }
        *ch->doorbellCpuAddr = token;
    }
}

static enum NvKmsSurfaceMemoryFormat translatePixelFormat(uint32_t fmt) {
    switch (fmt) {
        case 1:  return NvKmsSurfaceMemoryFormatX8R8G8B8;
        case 2:  return NvKmsSurfaceMemoryFormatA2B10G10R10;
        default: return NvKmsSurfaceMemoryFormatA8R8G8B8;
    }
}

IOReturn nvkmsDisplayFlip(NVRMOpenAdapter *adapter, const NVRMDisplayFlipRequest *req) {
    if (adapter == nullptr || req == nullptr || req->headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return kIOReturnBadArgument;
    }
    if (!adapter->nvkmsKapiReady || adapter->nvkmsKapiDevice == nullptr) {
        return kIOReturnNotReady;
    }

    const struct NvKmsKapiFunctionsTable &kapi = adapter->nvkmsKapiTable;
    struct NvKmsKapiDevice *dev = adapter->nvkmsKapiDevice;
    if (kapi.applyModeSetConfig == nullptr || kapi.createSurface == nullptr || kapi.destroySurface == nullptr) {
        return kIOReturnUnsupported;
    }

    NVRMHeadDisplayState &head = adapter->heads[req->headIndex];
    if (!head.modeActive || head.activeDisplay == 0) {
        return kIOReturnNotReady;
    }

    const bool commit  = ((req->flags & 1U) != 0);
    const bool tearing = ((req->flags & 2U) != 0);

    struct NvKmsKapiMemory  *newMem  = nullptr;
    struct NvKmsKapiSurface *newSurf = nullptr;
    bool ownsNewMem  = false;
    bool ownsNewSurf = false;

    if (req->pagePhysAddrs != nullptr && req->pageCount > 0 && kapi.getSystemMemoryHandleFromSgt != nullptr) {
        auto *imp = static_cast<NVRMSgtImport *>(IOMallocZero(sizeof(NVRMSgtImport)));
        if (imp == nullptr) {
            return kIOReturnNoMemory;
        }
        imp->physPages = static_cast<uint64_t *>(IOMallocZero(sizeof(uint64_t) * req->pageCount));
        if (imp->physPages == nullptr) {
            IOFree(imp, sizeof(NVRMSgtImport));
            return kIOReturnNoMemory;
        }
        memcpy(imp->physPages, req->pagePhysAddrs, sizeof(uint64_t) * req->pageCount);
        imp->pageCount = req->pageCount;
        imp->ownsPages = true;

        const NvU32 limitBytes = static_cast<NvU32>((static_cast<uint64_t>(req->pageCount) << 12) - 1ULL);
        newMem = kapi.getSystemMemoryHandleFromSgt(dev, NV_PTR_TO_NvP64(imp), NvP64_NULL, limitBytes);
        if (newMem == nullptr) {
            IOFree(imp->physPages, sizeof(uint64_t) * req->pageCount);
            IOFree(imp, sizeof(NVRMSgtImport));
            return kIOReturnNoMemory;
        }
        ownsNewMem = true;
    } else if (head.scanoutMem != nullptr) {
        newMem = head.scanoutMem;
    } else {
        return kIOReturnNotReady;
    }

    const uint32_t width  = (req->width != 0)  ? req->width  : head.activeMode.timings.hVisible;
    const uint32_t height = (req->height != 0) ? req->height : head.activeMode.timings.vVisible;
    const uint32_t pitch  = (req->pitch != 0)  ? req->pitch  : ((width * 4U + 255U) & ~255U);

    if (ownsNewMem) {
        struct NvKmsKapiCreateSurfaceParams surfParams = {};
        surfParams.planes[0].memory = newMem;
        surfParams.planes[0].offset = 0;
        surfParams.planes[0].pitch  = pitch;
        surfParams.width            = width;
        surfParams.height           = height;
        surfParams.format           = translatePixelFormat(req->pixelFormat);
        surfParams.explicit_layout  = NV_TRUE;
        surfParams.layout           = NvKmsSurfaceMemoryLayoutPitch;
        newSurf = kapi.createSurface(dev, &surfParams);
        if (newSurf == nullptr) {
            if (kapi.freeMemory != nullptr) {
                kapi.freeMemory(dev, newMem);
            }
            return kIOReturnNoResources;
        }
        ownsNewSurf = true;
    } else {
        newSurf = head.scanoutSurf;
    }

    auto *cfg = static_cast<struct NvKmsKapiRequestedModeSetConfig *>(
        IOMallocZero(sizeof(struct NvKmsKapiRequestedModeSetConfig)));
    auto *reply = static_cast<struct NvKmsKapiModeSetReplyConfig *>(
        IOMallocZero(sizeof(struct NvKmsKapiModeSetReplyConfig)));
    if (cfg == nullptr || reply == nullptr) {
        if (cfg != nullptr)   IOFree(cfg, sizeof(struct NvKmsKapiRequestedModeSetConfig));
        if (reply != nullptr) IOFree(reply, sizeof(struct NvKmsKapiModeSetReplyConfig));
        if (ownsNewSurf) kapi.destroySurface(dev, newSurf);
        if (ownsNewMem && kapi.freeMemory != nullptr) kapi.freeMemory(dev, newMem);
        return kIOReturnNoMemory;
    }

    cfg->headsMask = (1U << req->headIndex);
    struct NvKmsKapiHeadRequestedConfig &hc = cfg->headRequestedConfig[req->headIndex];
    hc.modeSetConfig.bActive     = NV_TRUE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = head.activeDisplay;
    hc.modeSetConfig.mode        = head.activeMode;

    struct NvKmsKapiLayerRequestedConfig &primary = hc.layerRequestedConfig[NVKMS_KAPI_LAYER_PRIMARY_IDX];
    primary.config.surface            = newSurf;
    primary.config.compParams.compMode = NVKMS_COMPOSITION_BLENDING_MODE_OPAQUE;
    primary.config.minPresentInterval = tearing ? 0 : 1;
    primary.config.tearing            = tearing ? NV_TRUE : NV_FALSE;
    primary.config.srcX               = 0;
    primary.config.srcY               = 0;
    primary.config.srcWidth           = static_cast<NvU16>(width);
    primary.config.srcHeight          = static_cast<NvU16>(height);
    primary.config.dstX               = 0;
    primary.config.dstY               = 0;
    primary.config.dstWidth           = static_cast<NvU16>(head.activeMode.timings.hVisible);
    primary.config.dstHeight          = static_cast<NvU16>(head.activeMode.timings.vVisible);
    primary.flags.surfaceChanged      = NV_TRUE;
    primary.flags.srcXYChanged        = NV_TRUE;
    primary.flags.srcWHChanged        = NV_TRUE;
    primary.flags.dstXYChanged        = NV_TRUE;
    primary.flags.dstWHChanged        = NV_TRUE;

    const NvBool ok = kapi.applyModeSetConfig(dev, cfg, reply, commit ? NV_TRUE : NV_FALSE);

    IOFree(cfg, sizeof(struct NvKmsKapiRequestedModeSetConfig));
    IOFree(reply, sizeof(struct NvKmsKapiModeSetReplyConfig));

    if (!ok) {
        if (ownsNewSurf) kapi.destroySurface(dev, newSurf);
        if (ownsNewMem && kapi.freeMemory != nullptr) kapi.freeMemory(dev, newMem);
        return kIOReturnIOError;
    }

    if (commit && ownsNewSurf) {
        struct NvKmsKapiSurface *oldSurf = head.flipSurf;
        struct NvKmsKapiMemory  *oldMem  = head.flipMem;
        head.flipSurf = newSurf;
        head.flipMem  = newMem;
        if (oldSurf != nullptr) {
            kapi.destroySurface(dev, oldSurf);
        }
        if (oldMem != nullptr && kapi.freeMemory != nullptr) {
            kapi.freeMemory(dev, oldMem);
        }
    } else {
        if (ownsNewSurf) kapi.destroySurface(dev, newSurf);
        if (ownsNewMem && kapi.freeMemory != nullptr) kapi.freeMemory(dev, newMem);
    }

    return kIOReturnSuccess;
}

bool nvkmsDisplayIsFlipPending(NVRMOpenAdapter *adapter, uint32_t headIndex) {
    if (adapter == nullptr || headIndex >= NVKMS_KAPI_MAX_HEADS ||
        !adapter->nvkmsKapiReady || adapter->nvkmsKapiDevice == nullptr) {
        return false;
    }
    const struct NvKmsKapiFunctionsTable &kapi = adapter->nvkmsKapiTable;
    if (kapi.getFlipPendingStatus == nullptr) {
        return false;
    }
    NvBool pending = NV_FALSE;
    if (!kapi.getFlipPendingStatus(adapter->nvkmsKapiDevice, headIndex, NVKMS_KAPI_LAYER_PRIMARY_IDX, &pending)) {
        return false;
    }
    return (pending != NV_FALSE);
}

}
