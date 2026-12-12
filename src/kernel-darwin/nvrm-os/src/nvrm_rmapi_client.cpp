//
// nvrm_rmapi_client.cpp
// NVRMOpen
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include <stdint.h>
#include <string.h>

#include <libkern/OSAtomic.h>
#include <kern/clock.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>

#include "NVRMOpen/NVRMOpenInternal.hpp"
#include "NVRMOpen/NVDisplayFramebuffer.hpp"

extern "C" {
extern NvBool NV_API_CALL os_is_administrator(void);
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
#include <class/cla06c.h>
#include <class/clb0b5sw.h>
#include <class/clc361.h>
#include <class/clc461.h>
#include <class/clc561.h>
#include <class/clc661.h>
#include <class/clc761.h>
#include <class/clc46f.h>
#include <class/clc56f.h>
#include <class/clc86f.h>
#include <class/clc96f.h>
#include <class/clca6f.h>
#include <ctrl/ctrl0000/ctrl0000gpu.h>
#include <ctrl/ctrl0000/ctrl0000unix.h>
#include <ctrl/ctrl0080/ctrl0080fb.h>
#include <ctrl/ctrl0080/ctrl0080gpu.h>
#include <ctrl/ctrl2080/ctrl2080bios.h>
#include <ctrl/ctrl2080/ctrl2080ce.h>
#include <ctrl/ctrl2080/ctrl2080event.h>
#include <ctrl/ctrl2080/ctrl2080fb.h>
#include <ctrl/ctrl2080/ctrl2080gpu.h>
#include <ctrl/ctrl2080/ctrl2080gr.h>
#include <ctrl/ctrl2080/ctrl2080perf.h>
#include <ctrl/ctrl2080/ctrl2080gpumon.h>
#include <ctrl/ctrl2080/ctrl2080clk.h>
#include <ctrl/ctrl2080/ctrl2080thermal.h>
#include <ctrl/ctrl906f.h>
#include <ctrl/ctrla06c.h>
#include <ctrl/ctrla06f/ctrla06fgpfifo.h>
#include <ctrl/ctrlc36f.h>
#define RUSD_CUSTOM_INTRINSICS 1
static inline void RusdFenceFunction(void) { __atomic_thread_fence(__ATOMIC_ACQUIRE); }
static inline void RusdCopyFunction(void *pDst, const void *pSrc, NvLength size) { memcpy(pDst, pSrc, size); }
#include <class/cl00de.h>
#include <ctrl/ctrl00de.h>
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wshorten-64-to-32"
#include <nvkms-kapi-private.h>
#pragma clang diagnostic pop
}

struct NVRMVASpaceHandle {
    volatile SInt32 refCount;
    NvHandle hVASpace;
    NvHandle hVirtMem;
    uint64_t vaBase;
    uint64_t vaSize;
};

struct NVRMMemoryHandle {
    NvHandle hMemory;
    NVRMDmaAllocation *dmaAlloc;
    void *kernelCpuAddr;
    uint64_t sizeBytes;
    uint64_t physOrDmaAddr;
    uint64_t bar1BusAddr;
    uint64_t bar1AccountedBytes;
    uint32_t flags;
    uint32_t pageCount;
    uint32_t pteKind;
    volatile SInt32 refCount;
    bool rmOwned;
    bool cpuMapped;
    bool bar1UserMapped;
};

struct NVRMChannelHandle {
    NVRMVASpaceHandle *vaspace;
    NVRMOpenAdapter *adapter;
    NvHandle hTsg;
    NvHandle hChannel;
    NvHandle hErrorMem;
    NvHandle hErrorCtxDma;
    NvHandle hPushbufMem;
    NvHandle hPushbufVirt;
    NvHandle hUserdMem;
    NvHandle hEngineObjs[4];
    uint32_t engineObjCount;
    NvHandle hVirtCtx;
    NvHandle hVaspace;
    void *errorCpuAddr;
    uint64_t errorGpuVa;
    void *pushbufMapCpu;
    uint64_t pushbufBaseGpuVa;
    uint64_t gpfifoGpuVa;
    void *gpfifoCpuAddr;
    uint32_t gpfifoEntries;
    uint64_t pushbufGpuVa;
    uint32_t *pushbufCpuAddr;
    uint32_t pushbufDwords;
    volatile uint32_t *userdCpuAddr;
    volatile uint32_t *doorbellCpuAddr;
    volatile uint32_t *workSubmitTokenNotif;
    uint32_t doorbellToken;
    uint32_t clsGpfifo;
    uint32_t engineType;
    uint32_t priorityLevel;
    NvU32 nvEngine;
};

namespace NVRMOpenRegistry {

static constexpr uint32_t kChannelPushbufBytes = 256U * 1024U;
static constexpr uint32_t kErrorNotifierBytes = 4096U;
static constexpr uint64_t kExtendedBaseAlign = 1ULL << 29;
static constexpr uint64_t kHugePageSizeBytes = 2ULL << 20;
static constexpr uint64_t kHugePageMask = kHugePageSizeBytes - 1ULL;

static NV_STATUS rmAllocObj(
    NvHandle hRoot, NvHandle hParent, NvHandle hObject, NvV32 hClass, void *params, NvU32 paramsSize) {
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV04_ALLOC;
    ops.params.alloc.status = NV_ERR_GENERIC;
    ops.params.alloc.hRoot = hRoot;
    ops.params.alloc.hObjectParent = hParent;
    ops.params.alloc.hObjectNew = hObject;
    ops.params.alloc.hClass = hClass;
    ops.params.alloc.pAllocParms = NV_PTR_TO_NvP64(params);
    ops.params.alloc.paramsSize = paramsSize;
    rm_kernel_rmapi_op(nullptr, &ops);
    return ops.params.alloc.status;
}

static NV_STATUS rmAllocMem64(
    NvHandle hRoot, NvHandle hParent, NvHandle hMemory, NvV32 hClass, NvU32 flags, void **outAddr, NvU64 *inOutLimit) {
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV01_ALLOC_MEMORY;
    ops.params.allocMemory64.status = NV_ERR_GENERIC;
    ops.params.allocMemory64.hRoot = hRoot;
    ops.params.allocMemory64.hObjectParent = hParent;
    ops.params.allocMemory64.hObjectNew = hMemory;
    ops.params.allocMemory64.hClass = hClass;
    ops.params.allocMemory64.flags = flags;
    ops.params.allocMemory64.pMemory = NV_PTR_TO_NvP64((outAddr != nullptr) ? *outAddr : nullptr);
    ops.params.allocMemory64.limit = (inOutLimit != nullptr) ? *inOutLimit : 0;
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
    NvHandle hClient, NvHandle hDma, NvV32 hClass, NvU32 flags, NvHandle hMemory, NvU64 offset, NvU64 limit) {
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV04_ALLOC_CONTEXT_DMA;
    ops.params.allocContextDma2.status = NV_ERR_GENERIC;
    ops.params.allocContextDma2.hObjectParent = hClient;
    ops.params.allocContextDma2.hObjectNew = hDma;
    ops.params.allocContextDma2.hClass = hClass;
    ops.params.allocContextDma2.flags = flags;
    ops.params.allocContextDma2.hMemory = hMemory;
    ops.params.allocContextDma2.offset = offset;
    ops.params.allocContextDma2.limit = limit;
    rm_kernel_rmapi_op(nullptr, &ops);
    return ops.params.allocContextDma2.status;
}

static NV_STATUS rmControl(NvHandle hClient, NvHandle hObject, NvV32 cmd, void *params, NvU32 paramsSize) {
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV04_CONTROL;
    ops.params.control.status = NV_ERR_GENERIC;
    ops.params.control.hClient = hClient;
    ops.params.control.hObject = hObject;
    ops.params.control.cmd = cmd;
    ops.params.control.params = NV_PTR_TO_NvP64(params);
    ops.params.control.paramsSize = paramsSize;
    rm_kernel_rmapi_op(nullptr, &ops);
    return ops.params.control.status;
}

static NV_STATUS rmFreeObj(NvHandle hRoot, NvHandle hParent, NvHandle hObject) {
    if (hObject == 0) {
        return NV_OK;
    }
    if (hRoot == 0) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV01_FREE;
    ops.params.free.status = NV_ERR_GENERIC;
    ops.params.free.hRoot = hRoot;
    ops.params.free.hObjectParent = hParent;
    ops.params.free.hObjectOld = hObject;
    rm_kernel_rmapi_op(nullptr, &ops);
    return ops.params.free.status;
}

static NV_STATUS rmMapMem(
    NvHandle hClient, NvHandle hDevice, NvHandle hMemory, NvU64 offset, NvU64 length, void **outAddr, NvU32 flags) {
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV04_MAP_MEMORY;
    ops.params.mapMemory.status = NV_ERR_GENERIC;
    ops.params.mapMemory.hClient = hClient;
    ops.params.mapMemory.hDevice = hDevice;
    ops.params.mapMemory.hMemory = hMemory;
    ops.params.mapMemory.offset = offset;
    ops.params.mapMemory.length = length;
    ops.params.mapMemory.flags = flags;
    rm_kernel_rmapi_op(nullptr, &ops);
    if (ops.params.mapMemory.status == NV_OK && outAddr != nullptr) {
        *outAddr = NvP64_VALUE(ops.params.mapMemory.pLinearAddress);
    }
    return ops.params.mapMemory.status;
}

static void rmUnmapMem(NvHandle hClient, NvHandle hDevice, NvHandle hMemory, void *linearAddr, NvU32 flags) {
    if (hClient == 0 || hMemory == 0 || linearAddr == nullptr) {
        return;
    }
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV04_UNMAP_MEMORY;
    ops.params.unmapMemory.hClient = hClient;
    ops.params.unmapMemory.hDevice = hDevice;
    ops.params.unmapMemory.hMemory = hMemory;
    ops.params.unmapMemory.pLinearAddress = NV_PTR_TO_NvP64(linearAddr);
    ops.params.unmapMemory.flags = flags;
    rm_kernel_rmapi_op(nullptr, &ops);
}

static NV_STATUS rmMapMemDma(NvHandle hClient,
                             NvHandle hDevice,
                             NvHandle hDma,
                             NvHandle hMemory,
                             NvU64 offset,
                             NvU64 length,
                             NvU32 flags,
                             NvU64 *inOutDmaOffset) {
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV04_MAP_MEMORY_DMA;
    ops.params.mapMemoryDma.status = NV_ERR_GENERIC;
    ops.params.mapMemoryDma.hClient = hClient;
    ops.params.mapMemoryDma.hDevice = hDevice;
    ops.params.mapMemoryDma.hDma = hDma;
    ops.params.mapMemoryDma.hMemory = hMemory;
    ops.params.mapMemoryDma.offset = offset;
    ops.params.mapMemoryDma.length = length;
    ops.params.mapMemoryDma.flags = flags;
    ops.params.mapMemoryDma.dmaOffset = (inOutDmaOffset != nullptr) ? *inOutDmaOffset : 0;
    rm_kernel_rmapi_op(nullptr, &ops);
    if (ops.params.mapMemoryDma.status == NV_OK && inOutDmaOffset != nullptr) {
        *inOutDmaOffset = ops.params.mapMemoryDma.dmaOffset;
    }
    return ops.params.mapMemoryDma.status;
}

static NV_STATUS rmUnmapMemDma(
    NvHandle hClient, NvHandle hDevice, NvHandle hDma, NvHandle hMemory, NvU32 flags, NvU64 dmaOffset) {
    if (hClient == 0 || hDma == 0 || hMemory == 0 || dmaOffset == 0) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    nvidia_kernel_rmapi_ops_t ops {};
    ops.op = NV04_UNMAP_MEMORY_DMA;
    ops.params.unmapMemoryDma.hClient = hClient;
    ops.params.unmapMemoryDma.hDevice = hDevice;
    ops.params.unmapMemoryDma.hDma = hDma;
    ops.params.unmapMemoryDma.hMemory = hMemory;
    ops.params.unmapMemoryDma.flags = flags;
    ops.params.unmapMemoryDma.dmaOffset = dmaOffset;
    ops.params.unmapMemoryDma.status = NV_ERR_GENERIC;
    rm_kernel_rmapi_op(nullptr, &ops);
    return ops.params.unmapMemoryDma.status;
}

static constexpr uint64_t kLiveTelemetryCoalesceNs = 100ULL * 1000ULL * 1000ULL;

static uint64_t monotonicNowNs() {
    uint64_t uptime = 0;
    uint64_t ns = 0;
    clock_get_uptime(&uptime);
    absolutetime_to_nanoseconds(uptime, &ns);
    return ns;
}

#ifdef DEBUG
bool rmGetBar1Usage(NVRMOpenAdapter *adapter, uint64_t *reserved, uint64_t *total, uint64_t *available) {
    if (!adapter || !adapter->rmTelemetryLock || !reserved || !total || !available) {
        return false;
    }
    NVScopedLock guard(adapter->rmTelemetryLock);
    *reserved = __atomic_load_n(&adapter->bar1WcAllocatedBytes, __ATOMIC_ACQUIRE);
    auto *rusd = static_cast<NV00DE_SHARED_DATA *>(__atomic_load_n(&adapter->rmRusdMap, __ATOMIC_ACQUIRE));
    RUSD_BAR1_MEMORY_INFO stats {};
    if (!rusd ||
        !RUSD_READ_DATA(rusd, bar1MemoryInfo, &stats) ||
        !stats.bar1Size ||
        stats.bar1AvailSize > stats.bar1Size) {
        return false;
    }
    *total = static_cast<uint64_t>(stats.bar1Size) << 10;
    *available = static_cast<uint64_t>(stats.bar1AvailSize) << 10;
    return true;
}
#endif

static void readRusdNonPolling(NV00DE_SHARED_DATA *rusd, NVRMGpuTelemetry *outTelemetry) {
    if (rusd == nullptr || outTelemetry == nullptr) {
        return;
    }
    RUSD_PMA_MEMORY_INFO rusdPma {};
    if (RUSD_READ_DATA(rusd, pmaMemoryInfo, &rusdPma) && rusdPma.totalPmaMemory != 0) {
        outTelemetry->totalVramBytes = rusdPma.totalPmaMemory;
        outTelemetry->freeVramBytes = rusdPma.freePmaMemory;
        outTelemetry->validMask |= NVRM_TELEMETRY_VALID_VRAM;
    }
}

static void readRusdClockPower(NV00DE_SHARED_DATA *rusd, NVRMGpuTelemetry *outTelemetry) {
    if (rusd == nullptr || outTelemetry == nullptr) {
        return;
    }
    if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_CLOCKS) == 0) {
        RUSD_CLK_PUBLIC_DOMAIN_INFOS clkInfos {};
        if (RUSD_READ_DATA(rusd, clkPublicDomainInfos, &clkInfos)) {
            const RUSD_CLK_PUBLIC_DOMAIN_INFO &gfx = clkInfos.info[RUSD_CLK_PUBLIC_DOMAIN_GRAPHICS];
            const RUSD_CLK_PUBLIC_DOMAIN_INFO &sm = clkInfos.info[RUSD_CLK_PUBLIC_DOMAIN_SM];
            const RUSD_CLK_PUBLIC_DOMAIN_INFO &mem = clkInfos.info[RUSD_CLK_PUBLIC_DOMAIN_MEMORY];
            uint32_t gpcKHz = (gfx.actualClkKHz != 0U) ? gfx.actualClkKHz : (gfx.targetClkMHz * 1000U);
            if (gpcKHz == 0U) {
                gpcKHz = (sm.actualClkKHz != 0U) ? sm.actualClkKHz : (sm.targetClkMHz * 1000U);
            }
            const uint32_t dramKHz = (mem.actualClkKHz != 0U) ? mem.actualClkKHz : (mem.targetClkMHz * 1000U);
            if (gpcKHz != 0U) {
                outTelemetry->gpcClkKHz = gpcKHz;
                outTelemetry->validMask |= NVRM_TELEMETRY_VALID_CLOCKS;
            }
            if (dramKHz != 0U) {
                outTelemetry->dramClkKHz = dramKHz;
                outTelemetry->validMask |= NVRM_TELEMETRY_VALID_CLOCKS;
            }
        }
    }
    if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_POWER) == 0) {
        uint32_t pwrMw = 0U;
        RUSD_AVG_POWER_USAGE avgPwr {};
        if (RUSD_READ_DATA(rusd, avgPowerUsage, &avgPwr) && avgPwr.info.averageGpuPower != 0U) {
            pwrMw = avgPwr.info.averageGpuPower;
        }
        if (pwrMw == 0U) {
            RUSD_INST_POWER_USAGE instPwr {};
            if (RUSD_READ_DATA(rusd, instPowerUsage, &instPwr) && instPwr.info.instGpuPower != 0U) {
                pwrMw = instPwr.info.instGpuPower;
            }
        }
        if (pwrMw == 0U) {
            RUSD_POWER_POLICY_STATUS polPwr {};
            if (RUSD_READ_DATA(rusd, powerPolicyStatus, &polPwr) && polPwr.info.tgpmW != 0U) {
                pwrMw = polPwr.info.tgpmW;
            }
        }
        uint32_t limMw = 0U;
        RUSD_POWER_LIMITS pwrLim {};
        if (RUSD_READ_DATA(rusd, powerLimitGpu, &pwrLim)) {
            limMw = (pwrLim.info.enforcedmW != 0U) ? pwrLim.info.enforcedmW : pwrLim.info.requestedmW;
        }
        if (pwrMw != 0U || limMw != 0U) {
            outTelemetry->avgPowerMilliW = pwrMw;
            outTelemetry->powerLimitMilliW = limMw;
            outTelemetry->validMask |= NVRM_TELEMETRY_VALID_POWER;
        }
    }
}

IOReturn rmQueryTelemetry(NVRMOpenAdapter *adapter, NVRMGpuTelemetry *outTelemetry, bool allowRpcFallback) {
    if (adapter == nullptr || outTelemetry == nullptr) {
        return kIOReturnBadArgument;
    }
    memset(outTelemetry, 0, sizeof(*outTelemetry));
    if (!__atomic_load_n(&adapter->rmClientReady, __ATOMIC_ACQUIRE) ||
        adapter->rmSubDevice == 0 ||
        __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        return kIOReturnNotReady;
    }

    if (!allowRpcFallback) {
        // Lock-free fast path reads only event-driven non-polling RUSD fields.
        auto *rusd = static_cast<NV00DE_SHARED_DATA *>(__atomic_load_n(&adapter->rmRusdMap, __ATOMIC_ACQUIRE));
        readRusdNonPolling(rusd, outTelemetry);
        return kIOReturnSuccess;
    }

    if (adapter->rmTelemetryLock == nullptr) {
        return kIOReturnNotReady;
    }

    IOLockLock(adapter->rmTelemetryLock);
    if (!__atomic_load_n(&adapter->rmClientReady, __ATOMIC_ACQUIRE) ||
        adapter->rmSubDevice == 0 ||
        __atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE)) {
        IOLockUnlock(adapter->rmTelemetryLock);
        return kIOReturnNotReady;
    }

    auto *rusd = static_cast<NV00DE_SHARED_DATA *>(__atomic_load_n(&adapter->rmRusdMap, __ATOMIC_ACQUIRE));
    const uint64_t nowNs = monotonicNowNs();
    // Coalesce back-to-back statistics reads within 100 ms to avoid duplicate on-demand RPCs.
    if (adapter->rmLiveTelemetryNs != 0 &&
        nowNs >= adapter->rmLiveTelemetryNs &&
        (nowNs - adapter->rmLiveTelemetryNs) < kLiveTelemetryCoalesceNs) {
        *outTelemetry = adapter->rmLiveTelemetryCache;
        readRusdNonPolling(rusd, outTelemetry);
        IOLockUnlock(adapter->rmTelemetryLock);
        return kIOReturnSuccess;
    }

    const NvHandle hClient = adapter->rmClient;
    const NvHandle hSubDevice = adapter->rmSubDevice;

    // Query live P-state, clocks, temperature, power, and utilization strictly on demand.
    {
        NV2080_CTRL_PERF_GET_CURRENT_PSTATE_PARAMS ps {};
        if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE, &ps, sizeof(ps)) == NV_OK) {
            outTelemetry->currentPstate = ps.currPstate;
            outTelemetry->validMask |= NVRM_TELEMETRY_VALID_PSTATE;
        }
    }

    if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_CLOCKS) == 0 && !adapter->pmumonClkUnsupported) {
        auto *clk = static_cast<NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_GET_SAMPLES_PARAMS *>(
            IOMallocZero(sizeof(NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_GET_SAMPLES_PARAMS)));
        if (clk != nullptr) {
            clk->super.retrievalMode = NV2080_CTRL_PMUMON_RETRIEVAL_MODE_LATEST_SAMPLE_ONLY;
            const NV_STATUS clkSt =
                rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_CLK_PMUMON_CLK_DOMAINS_GET_SAMPLES, clk, sizeof(*clk));
            if (clkSt == NV_ERR_NOT_SUPPORTED) {
                adapter->pmumonClkUnsupported = true;
            } else if (clkSt == NV_OK && clk->super.numSamples > 0) {
                const uint32_t numSamples = clk->super.numSamples;
                const uint32_t last = (numSamples <= NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_SAMPLE_COUNT)
                                          ? (numSamples - 1U)
                                          : (NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_SAMPLE_COUNT - 1U);
                const NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_SAMPLE &s = clk->samples[last];
                if (s.activeGpcClkFreqKHz != NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_SAMPLE_INVALID &&
                    s.activeGpcClkFreqKHz != 0U) {
                    outTelemetry->gpcClkKHz = s.activeGpcClkFreqKHz;
                    outTelemetry->validMask |= NVRM_TELEMETRY_VALID_CLOCKS;
                } else if (s.gpcClkFreqKHz != NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_SAMPLE_INVALID &&
                           s.gpcClkFreqKHz != 0U) {
                    outTelemetry->gpcClkKHz = s.gpcClkFreqKHz;
                    outTelemetry->validMask |= NVRM_TELEMETRY_VALID_CLOCKS;
                }
                if (s.dramClkFreqKHz != NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_SAMPLE_INVALID && s.dramClkFreqKHz != 0U) {
                    outTelemetry->dramClkKHz = s.dramClkFreqKHz;
                    outTelemetry->validMask |= NVRM_TELEMETRY_VALID_CLOCKS;
                }
            }
            IOFree(clk, sizeof(NV2080_CTRL_CLK_PMUMON_CLK_DOMAINS_GET_SAMPLES_PARAMS));
        }
    }

    if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_TEMP) == 0) {
        auto *th = static_cast<NV2080_CTRL_THERMAL_SYSTEM_EXECUTE_V2_PARAMS *>(
            IOMallocZero(sizeof(NV2080_CTRL_THERMAL_SYSTEM_EXECUTE_V2_PARAMS)));
        if (th != nullptr) {
            th->clientAPIVersion = THERMAL_SYSTEM_API_VER;
            th->clientAPIRevision = THERMAL_SYSTEM_API_REV;
            th->clientInstructionSizeOf = sizeof(NV2080_CTRL_THERMAL_SYSTEM_INSTRUCTION);
            th->executeFlags = NV2080_CTRL_THERMAL_SYSTEM_EXECUTE_FLAGS_DEFAULT;
            th->instructionListSize = 1U;
            th->instructionList[0].opcode = NV2080_CTRL_THERMAL_SYSTEM_GET_STATUS_SENSOR_READING_OPCODE;
            th->instructionList[0].operands.getStatusSensorReading.sensorIndex = 0U;
            if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2, th, sizeof(*th)) == NV_OK &&
                th->instructionList[0].executed &&
                th->instructionList[0].result == NV_OK) {
                outTelemetry->gpuTempMilliC = th->instructionList[0].operands.getStatusSensorReading.value * 1000;
                outTelemetry->validMask |= NVRM_TELEMETRY_VALID_TEMP;
            }
            IOFree(th, sizeof(NV2080_CTRL_THERMAL_SYSTEM_EXECUTE_V2_PARAMS));
        }
    }

    if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_UTIL) == 0 && !adapter->gpumonUtilUnsupported) {
        auto *util = static_cast<NV2080_CTRL_PERF_GET_GPUMON_PERFMON_UTIL_SAMPLES_V2_PARAMS *>(
            IOMallocZero(sizeof(NV2080_CTRL_PERF_GET_GPUMON_PERFMON_UTIL_SAMPLES_V2_PARAMS)));
        if (util != nullptr) {
            util->type = NV2080_CTRL_GPUMON_SAMPLE_TYPE_PERFMON_UTIL;
            util->bufSize = NV2080_CTRL_PERF_GPUMON_PERFMON_UTIL_BUFFER_SIZE;
            const NV_STATUS utilSt = rmControl(
                hClient, hSubDevice, NV2080_CTRL_CMD_PERF_GET_GPUMON_PERFMON_UTIL_SAMPLES_V2, util, sizeof(*util));
            if (utilSt == NV_ERR_NOT_SUPPORTED) {
                adapter->gpumonUtilUnsupported = true;
            } else if (utilSt == NV_OK) {
                // Scan the full ring by timestamp rather than count, which GSP-RM may leave zero.
                uint64_t bestTs = 0;
                uint32_t bestIdx = NV2080_CTRL_PERF_GPUMON_SAMPLE_COUNT_PERFMON_UTIL;
                for (uint32_t i = 0; i < NV2080_CTRL_PERF_GPUMON_SAMPLE_COUNT_PERFMON_UTIL; ++i) {
                    const uint64_t ts = util->samples[i].base.timeStamp;
                    if (ts != 0 && ts >= bestTs) {
                        bestTs = ts;
                        bestIdx = i;
                    }
                }
                if (bestIdx < NV2080_CTRL_PERF_GPUMON_SAMPLE_COUNT_PERFMON_UTIL) {
                    // GPUMON engine util is reported in units of pct * 100.
                    const uint32_t grPct = util->samples[bestIdx].gr.util / 100U;
                    const uint32_t fbPct = util->samples[bestIdx].fb.util / 100U;
                    outTelemetry->gpuUtilPct = (grPct <= 100U) ? grPct : 100U;
                    outTelemetry->memUtilPct = (fbPct <= 100U) ? fbPct : 100U;
                    outTelemetry->validMask |= NVRM_TELEMETRY_VALID_UTIL;
                }
            }
            IOFree(util, sizeof(NV2080_CTRL_PERF_GET_GPUMON_PERFMON_UTIL_SAMPLES_V2_PARAMS));
        }
    }

    // Pulse RUSD strictly on demand for missing clock/power domains, then immediately clear back to 0 so idle stays
    // poll-free.
    if (adapter->rmRusd != 0 && rusd != nullptr && !adapter->rusdPollUnsupported) {
        uint64_t wantMask = 0ULL;
        if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_CLOCKS) == 0) {
            wantMask |= NV00DE_RUSD_POLL_CLOCK;
        }
        if ((outTelemetry->validMask & NVRM_TELEMETRY_VALID_POWER) == 0) {
            wantMask |= NV00DE_RUSD_POLL_POWER;
        }
        if (wantMask != 0ULL) {
            NV00DE_CTRL_REQUEST_DATA_POLL_PARAMS pollOn {};
            pollOn.polledDataMask = wantMask;
            const NV_STATUS pollSt =
                rmControl(hClient, adapter->rmRusd, NV00DE_CTRL_CMD_REQUEST_DATA_POLL, &pollOn, sizeof(pollOn));
            if (pollSt == NV_ERR_NOT_SUPPORTED) {
                adapter->rusdPollUnsupported = true;
            } else if (pollSt == NV_OK) {
                readRusdClockPower(rusd, outTelemetry);
                NV00DE_CTRL_REQUEST_DATA_POLL_PARAMS pollOff {};
                pollOff.polledDataMask = 0ULL;
                (void)rmControl(hClient, adapter->rmRusd, NV00DE_CTRL_CMD_REQUEST_DATA_POLL, &pollOff, sizeof(pollOff));
            }
        }
    }

    readRusdNonPolling(rusd, outTelemetry);
    adapter->rmLiveTelemetryCache = *outTelemetry;
    adapter->rmLiveTelemetryNs = monotonicNowNs();
    IOLockUnlock(adapter->rmTelemetryLock);
    return kIOReturnSuccess;
}

#ifdef DEBUG
static void logPerfTelemetryDebug(NVRMOpenAdapter *adapter, const char *tag, bool includePower) {
    if (!NVRMOpenRegistry::gDebugLogging || adapter == nullptr) {
        return;
    }
    NVRMGpuTelemetry tel {};
    (void)rmQueryTelemetry(adapter, &tel, true);

    const uint32_t gpcKHz = (tel.validMask & NVRM_TELEMETRY_VALID_CLOCKS) ? tel.gpcClkKHz : 0U;
    const uint32_t dramKHz = (tel.validMask & NVRM_TELEMETRY_VALID_CLOCKS) ? tel.dramClkKHz : 0U;
    const int32_t tempC = (tel.validMask & NVRM_TELEMETRY_VALID_TEMP) ? (tel.gpuTempMilliC / 1000) : -1;
    const uint32_t pwrMw = (tel.validMask & NVRM_TELEMETRY_VALID_POWER) ? tel.avgPowerMilliW : 0U;
    const uint32_t gpuPct = (tel.validMask & NVRM_TELEMETRY_VALID_UTIL) ? tel.gpuUtilPct : 0U;
    const uint32_t memPct = (tel.validMask & NVRM_TELEMETRY_VALID_UTIL) ? tel.memUtilPct : 0U;
    const uint64_t freeMb = (tel.validMask & NVRM_TELEMETRY_VALID_VRAM) ? (tel.freeVramBytes >> 20) : 0ULL;

    if (includePower) {
        bool acPlugged = true, batteryPresent = false;
        queryPowerSource(&acPlugged, &batteryPresent);
        NVRM_DBG("%s: mask=0x%x pstate=0x%x gpc=%u kHz dram=%u kHz temp=%d C pwr=%u mW util=%u/%u%% vramFree=%llu MiB "
                 "ac=%u batt=%u",
                 tag,
                 tel.validMask,
                 tel.currentPstate,
                 gpcKHz,
                 dramKHz,
                 tempC,
                 pwrMw,
                 gpuPct,
                 memPct,
                 freeMb,
                 acPlugged ? 1U : 0U,
                 batteryPresent ? 1U : 0U);
    } else {
        NVRM_DBG("%s: mask=0x%x pstate=0x%x gpc=%u kHz dram=%u kHz temp=%d C pwr=%u mW util=%u/%u%%",
                 tag,
                 tel.validMask,
                 tel.currentPstate,
                 gpcKHz,
                 dramKHz,
                 tempC,
                 pwrMw,
                 gpuPct,
                 memPct);
    }
}
#endif

static void rmNonStallCallback(void *arg1, void *arg2, NvHandle hEvent, NvU32 data, NvU32 status) {
    (void)arg2;
    (void)hEvent;
    (void)data;
    (void)status;
    auto *adapter = static_cast<NVRMOpenAdapter *>(arg1);
    if (adapter != nullptr) {
        __atomic_fetch_add(&adapter->fifoNotifySeq, 1U, __ATOMIC_RELEASE);
        notifyAdapterEvents(adapter, NVRM_EVENT_MASK_FIFO_COMPLETE);
    }
}

static void rmRcErrorCallback(void *arg1, void *arg2, NvHandle hEvent, NvU32 data, NvU32 status) {
    (void)arg2;
    (void)hEvent;
    (void)status;
    auto *adapter = static_cast<NVRMOpenAdapter *>(arg1);
    if (adapter != nullptr) {
        NVRM_LOG("RC error notification received (xid=%u)", data);
        notifyAdapterEvents(adapter, NVRM_EVENT_MASK_RC_ERROR);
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

void releaseSgtImport(NVRMSgtImport *imp) {
    if (imp == nullptr) {
        return;
    }
    if (OSDecrementAtomic(&imp->refCount) == 1) {
        if (imp->ownsPages && imp->physPages != nullptr && imp->pageCount > 0) {
            IOFree(imp->physPages, sizeof(uint64_t) * imp->pageCount);
        }
        IOFree(imp, sizeof(NVRMSgtImport));
    }
}

NvHandle rmAllocHandle(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr) {
        return 0;
    }
    volatile SInt32 *counter = reinterpret_cast<volatile SInt32 *>(&adapter->rmNextHandle);
    const uint32_t val = static_cast<uint32_t>(OSIncrementAtomic(counter));
    if (!adapter->rmClientReady) {
        // Reserve 0xCA000001..0xCA000FFF for permanent adapter-lifetime RM objects.
        return static_cast<NvHandle>(0xCA000000U | (val & 0x00000FFFU));
    }
    // Dynamic handles cycle over 0xCB000000..0xFEFFFFFF without colliding with permanent handles.
    static constexpr uint32_t kDynamicHandleSpan = 0x34000000U;
    return static_cast<NvHandle>(0xCB000000U + (val % kDynamicHandleSpan));
}

static uint64_t bar1WriteCombineBudget(uint64_t pciBytes, bool limitsKnown, uint64_t rmBytes, uint64_t heapBytes) {
    if (pciBytes < (128ULL << 20)) {
        return 0;
    }
    uint64_t budget = pciBytes >= (1ULL << 30)     ? pciBytes / 4
                      : pciBytes >= (256ULL << 20) ? (48ULL << 20)
                                                   : (16ULL << 20);
    if (!limitsKnown) {
        return budget < (512ULL << 20) ? budget : (512ULL << 20);
    }
    const uint64_t accessible = rmBytes < heapBytes ? rmBytes : heapBytes;
    if (budget > accessible / 4) {
        budget = accessible / 4;
    }
    return budget < (8ULL << 30) ? budget : (8ULL << 30);
}

static bool coversBar1Mapping(uint64_t base, uint64_t length, uint64_t address, uint64_t size) {
    return base != 0 &&
           length <= UINT64_MAX - base &&
           address >= base &&
           size != 0 &&
           size <= length &&
           address - base <= length - size;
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

    NV0000_CTRL_GPU_GET_ID_INFO_PARAMS idInfo {};
    idInfo.gpuId = adapter->nv.gpu_id;
    st = rmControl(hClient, hClient, NV0000_CTRL_CMD_GPU_GET_ID_INFO, &idInfo, sizeof(idInfo));
    if (st != NV_OK || idInfo.deviceInstance == NV0000_CTRL_GPU_INVALID_ID) {
        NV0000_CTRL_GPU_ATTACH_IDS_PARAMS attach {};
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

    adapter->rmDeviceInstance = idInfo.deviceInstance;
    adapter->rmSubDeviceInstance = idInfo.subDeviceInstance;

    const NvHandle hDevice = rmAllocHandle(adapter);
    NV0080_ALLOC_PARAMETERS devParams {};
    devParams.deviceId = adapter->rmDeviceInstance;
    devParams.hClientShare = hClient;
    st = rmAllocObj(hClient, hClient, hDevice, NV01_DEVICE_0, &devParams, sizeof(devParams));
    if (st != NV_OK) {
        NVRM_LOG("rmClientInit: NV01_DEVICE_0 alloc failed (0x%x)", st);
        rmClientShutdown(adapter);
        return false;
    }
    adapter->rmDevice = hDevice;

    const NvHandle hSubDevice = rmAllocHandle(adapter);
    NV2080_ALLOC_PARAMETERS subParams {};
    subParams.subDeviceId = adapter->rmSubDeviceInstance;
    st = rmAllocObj(hClient, hDevice, hSubDevice, NV20_SUBDEVICE_0, &subParams, sizeof(subParams));
    if (st != NV_OK) {
        NVRM_LOG("rmClientInit: NV20_SUBDEVICE_0 alloc failed (0x%x)", st);
        rmClientShutdown(adapter);
        return false;
    }
    adapter->rmSubDevice = hSubDevice;

    // Refine GPU class table from the live hardware class list returned by GSP-RM.
    NV0080_CTRL_GPU_GET_CLASSLIST_PARAMS clsQuery {};
    if (rmControl(hClient, hDevice, NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &clsQuery, sizeof(clsQuery)) == NV_OK &&
        clsQuery.numClasses > 0 &&
        clsQuery.numClasses <= 512U) {
        auto *clsBuf = static_cast<NvU32 *>(IOMallocZero(sizeof(NvU32) * clsQuery.numClasses));
        if (clsBuf != nullptr) {
            clsQuery.classList = NV_PTR_TO_NvP64(clsBuf);
            if (rmControl(hClient, hDevice, NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &clsQuery, sizeof(clsQuery)) == NV_OK) {
                static const NvU32 kGpfifoCandidates[] {
                    BLACKWELL_CHANNEL_GPFIFO_B,
                    BLACKWELL_CHANNEL_GPFIFO_A,
                    HOPPER_CHANNEL_GPFIFO_A,
                    AMPERE_CHANNEL_GPFIFO_A,
                    TURING_CHANNEL_GPFIFO_A,
                };
                static const NvU32 kUsermodeCandidates[] {
                    BLACKWELL_USERMODE_A,
                    HOPPER_USERMODE_A,
                    AMPERE_USERMODE_A,
                    TURING_USERMODE_A,
                    VOLTA_USERMODE_A,
                };
                static const NvU32 kEng3DCandidates[] {
                    0xCE97U,
                    0xCD97U,
                    0xCB97U,
                    0xC997U,
                    0xC797U,
                    0xC697U,
                    0xC597U,
                };
                static const NvU32 kComputeCandidates[] {
                    0xCEC0U,
                    0xCDC0U,
                    0xCBC0U,
                    0xC9C0U,
                    0xC7C0U,
                    0xC6C0U,
                    0xC5C0U,
                };
                static const NvU32 kCopyCandidates[] {
                    0xCAB5U,
                    0xC9B5U,
                    0xC8B5U,
                    0xC7B5U,
                    0xC6B5U,
                    0xC5B5U,
                };
                static const NvU32 kNvdecCandidates[] {
                    0xD2B0U,
                    0xD1B0U,
                    0xCFB0U,
                    0xCEB0U,
                    0xCDB0U,
                    0xC9B0U,
                    0xC7B0U,
                    0xC6B0U,
                    0xC4B0U,
                };
                static const NvU32 kNvencCandidates[] {
                    0xD1B7U,
                    0xCFB7U,
                    0xCEB7U,
                    0xC9B7U,
                    0xC7B7U,
                    0xC4B7U,
                };

                const NvU32 gpCls = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kGpfifoCandidates, sizeof(kGpfifoCandidates) / sizeof(NvU32));
                if (gpCls != 0) {
                    adapter->info.classes.clsGpfifo = gpCls;
                    adapter->info.extendedBaseSupported = (gpCls == BLACKWELL_CHANNEL_GPFIFO_B ||
                                                           gpCls == BLACKWELL_CHANNEL_GPFIFO_A ||
                                                           gpCls == HOPPER_CHANNEL_GPFIFO_A)
                                                              ? 1U
                                                              : 0U;
                }
                const NvU32 umCls = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kUsermodeCandidates, sizeof(kUsermodeCandidates) / sizeof(NvU32));
                if (umCls != 0) {
                    adapter->info.classes.clsUsermode = umCls;
                }
                const NvU32 eng3dCls = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kEng3DCandidates, sizeof(kEng3DCandidates) / sizeof(NvU32));
                if (eng3dCls != 0) {
                    adapter->info.classes.clsEng3D = eng3dCls;
                }
                const NvU32 compCls = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kComputeCandidates, sizeof(kComputeCandidates) / sizeof(NvU32));
                if (compCls != 0) {
                    adapter->info.classes.clsCompute = compCls;
                }
                const NvU32 copyCls = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kCopyCandidates, sizeof(kCopyCandidates) / sizeof(NvU32));
                if (copyCls != 0) {
                    adapter->info.classes.clsCopy = copyCls;
                }
                const NvU32 nvdecCls = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kNvdecCandidates, sizeof(kNvdecCandidates) / sizeof(NvU32));
                if (nvdecCls != 0) {
                    adapter->info.classes.clsNvdec = nvdecCls;
                }
                const NvU32 nvencCls = selectFirstSupported(
                    clsBuf, clsQuery.numClasses, kNvencCandidates, sizeof(kNvencCandidates) / sizeof(NvU32));
                if (nvencCls != 0) {
                    adapter->info.classes.clsNvenc = nvencCls;
                }
            }
            IOFree(clsBuf, sizeof(NvU32) * clsQuery.numClasses);
        }
    }

    // Query live engine list and SMC/MIG state from GSP-RM across Turing through Blackwell.
    adapter->copyEngineCount = 0;
    adapter->grEngineCount = 0;
    adapter->info.asyncComputeSupported = 0;
    auto *engParams = static_cast<NV2080_CTRL_GPU_GET_ENGINES_V2_PARAMS *>(
        IOMallocZero(sizeof(NV2080_CTRL_GPU_GET_ENGINES_V2_PARAMS)));
    if (engParams != nullptr) {
        if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_GPU_GET_ENGINES_V2, engParams, sizeof(*engParams)) ==
            NV_OK) {
            const uint32_t limit = (engParams->engineCount <= NV2080_GPU_MAX_ENGINES_LIST_SIZE)
                                       ? engParams->engineCount
                                       : NV2080_GPU_MAX_ENGINES_LIST_SIZE;
            for (uint32_t i = 0; i < limit; ++i) {
                const NvU32 eng = engParams->engineList[i];
                if (NV2080_ENGINE_TYPE_IS_COPY(eng) && adapter->copyEngineCount < kNVRMMaxCopyEngines) {
                    const uint32_t ceIdx = adapter->copyEngineCount++;
                    adapter->copyEngines[ceIdx] = eng;
                    NVRMCopyEngineCaps &caps = adapter->copyEngineCaps[ceIdx];
                    memset(&caps, 0, sizeof(caps));
                    caps.engineType = eng;
                    NV2080_CTRL_CE_GET_CAPS_V2_PARAMS ceCaps {};
                    ceCaps.ceEngineType = eng;
                    if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_CE_GET_CAPS_V2, &ceCaps, sizeof(ceCaps)) ==
                        NV_OK) {
                        caps.isGrce = (NV2080_CTRL_CE_GET_CAP(ceCaps.capsTbl, NV2080_CTRL_CE_CAPS_CE_GRCE) != 0);
                        caps.isShared = (NV2080_CTRL_CE_GET_CAP(ceCaps.capsTbl, NV2080_CTRL_CE_CAPS_CE_SHARED) != 0);
                        caps.sysmemRead =
                            (NV2080_CTRL_CE_GET_CAP(ceCaps.capsTbl, NV2080_CTRL_CE_CAPS_CE_SYSMEM_READ) != 0);
                        caps.sysmemWrite =
                            (NV2080_CTRL_CE_GET_CAP(ceCaps.capsTbl, NV2080_CTRL_CE_CAPS_CE_SYSMEM_WRITE) != 0);
                        caps.supportsSysmem =
                            (NV2080_CTRL_CE_GET_CAP(ceCaps.capsTbl, NV2080_CTRL_CE_CAPS_CE_SYSMEM) != 0);
                    } else {
                        caps.isGrce = (eng < NV2080_ENGINE_TYPE_COPY2);
                        caps.supportsSysmem = true;
                    }
                } else if (NV2080_ENGINE_TYPE_IS_GR(eng) && adapter->grEngineCount < kNVRMMaxGrEngines) {
                    adapter->grEngines[adapter->grEngineCount++] = eng;
                }
            }
        }
        IOFree(engParams, sizeof(NV2080_CTRL_GPU_GET_ENGINES_V2_PARAMS));
    }
    if (adapter->grEngineCount > 1U) {
        // Secondary GR engines require a MIG subscription when SMC mode is active; only expose when usable.
        auto *gpuInfoParams =
            static_cast<NV2080_CTRL_GPU_GET_INFO_V2_PARAMS *>(IOMallocZero(sizeof(NV2080_CTRL_GPU_GET_INFO_V2_PARAMS)));
        if (gpuInfoParams != nullptr) {
            gpuInfoParams->gpuInfoListSize = 1U;
            gpuInfoParams->gpuInfoList[0].index = NV2080_CTRL_GPU_INFO_INDEX_GPU_SMC_MODE;
            NvU32 smcMode = NV2080_CTRL_GPU_INFO_GPU_SMC_MODE_UNSUPPORTED;
            if (rmControl(
                    hClient, hSubDevice, NV2080_CTRL_CMD_GPU_GET_INFO_V2, gpuInfoParams, sizeof(*gpuInfoParams)) ==
                NV_OK) {
                smcMode = gpuInfoParams->gpuInfoList[0].data;
            }
            IOFree(gpuInfoParams, sizeof(NV2080_CTRL_GPU_GET_INFO_V2_PARAMS));
            if (smcMode == NV2080_CTRL_GPU_INFO_GPU_SMC_MODE_UNSUPPORTED ||
                smcMode == NV2080_CTRL_GPU_INFO_GPU_SMC_MODE_DISABLED) {
                adapter->info.asyncComputeSupported = 1U;
            }
        }
    }

    // Query actual VRAM size from GSP-RM rather than relying on BAR1 window size.
    bool limitsKnown = false;
    uint64_t rmBar1Bytes = 0;
    uint64_t heapBytes = 0;
    auto *fbInfo =
        static_cast<NV2080_CTRL_FB_GET_INFO_V2_PARAMS *>(IOMallocZero(sizeof(NV2080_CTRL_FB_GET_INFO_V2_PARAMS)));
    if (fbInfo != nullptr) {
        fbInfo->fbInfoListSize = 1;
        fbInfo->fbInfoList[0].index = NV2080_CTRL_FB_INFO_INDEX_RAM_SIZE;
        if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_FB_GET_INFO_V2, fbInfo, sizeof(*fbInfo)) == NV_OK &&
            fbInfo->fbInfoList[0].data > 0) {
            adapter->info.vramSizeBytes = static_cast<uint64_t>(fbInfo->fbInfoList[0].data) * 1024ULL;
        }
        fbInfo->fbInfoListSize = 2;
        fbInfo->fbInfoList[0].index = NV2080_CTRL_FB_INFO_INDEX_BAR1_SIZE;
        fbInfo->fbInfoList[0].data = 0;
        // RM can leave the legacy mappable RAM size at zero even with a valid BAR1 VA range and local heap.
        fbInfo->fbInfoList[1].index = NV2080_CTRL_FB_INFO_INDEX_HEAP_SIZE;
        if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_FB_GET_INFO_V2, fbInfo, sizeof(*fbInfo)) == NV_OK) {
            limitsKnown = true;
            rmBar1Bytes = static_cast<uint64_t>(fbInfo->fbInfoList[0].data) << 10;
            heapBytes = static_cast<uint64_t>(fbInfo->fbInfoList[1].data) << 10;
        }
        IOFree(fbInfo, sizeof(NV2080_CTRL_FB_GET_INFO_V2_PARAMS));
    }

    adapter->info.bar1WcBudgetBytes =
        bar1WriteCombineBudget(adapter->info.bar1Length, limitsKnown, rmBar1Bytes, heapBytes);
    NVRM_DBG("BAR1 limits: valid=%u PCI=%llu KiB RM=%llu KiB heap=%llu KiB",
             limitsKnown ? 1U : 0U,
             adapter->info.bar1Length >> 10,
             rmBar1Bytes >> 10,
             heapBytes >> 10);
    __atomic_store_n(&adapter->bar1WcAllocatedBytes, 0ULL, __ATOMIC_RELEASE);

    // Probe hardware lossless compression backing store (CBC) via GSP-RM across Turing through Blackwell.
    adapter->info.compressionSupported = 0;
    NV0080_CTRL_FB_GET_COMPBIT_STORE_INFO_PARAMS cbcInfo {};
    if (rmControl(hClient, hDevice, NV0080_CTRL_CMD_FB_GET_COMPBIT_STORE_INFO, &cbcInfo, sizeof(cbcInfo)) == NV_OK &&
        cbcInfo.Size > 0 &&
        cbcInfo.MaxCompbitLine > 0) {
        adapter->info.compressionSupported = 1U;
    }

    // Query live GPU product name from GSP-RM across Turing through Blackwell.
    auto *nameParams = static_cast<NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS *>(
        IOMallocZero(sizeof(NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS)));
    if (nameParams != nullptr) {
        nameParams->gpuNameStringFlags = NV2080_CTRL_GPU_GET_NAME_STRING_FLAGS_TYPE_ASCII;
        if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_GPU_GET_NAME_STRING, nameParams, sizeof(*nameParams)) ==
                NV_OK &&
            nameParams->gpuNameString.ascii[0] != '\0') {
            nameParams->gpuNameString.ascii[NV2080_GPU_MAX_NAME_STRING_LENGTH - 1] = '\0';
            const char *rawName = reinterpret_cast<const char *>(nameParams->gpuNameString.ascii);
            if (strncmp(rawName, "NVIDIA", 6) == 0) {
                snprintf(adapter->info.chipName, sizeof(adapter->info.chipName), "%s", rawName);
            } else {
                snprintf(adapter->info.chipName, sizeof(adapter->info.chipName), "NVIDIA %s", rawName);
            }
        }
        IOFree(nameParams, sizeof(NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS));
    }

    // Query live VBIOS revision from GSP-RM for Darwin rom-revision publication.
    auto *biosParams =
        static_cast<NV2080_CTRL_BIOS_GET_INFO_V2_PARAMS *>(IOMallocZero(sizeof(NV2080_CTRL_BIOS_GET_INFO_V2_PARAMS)));
    if (biosParams != nullptr) {
        biosParams->biosInfoListSize = 2;
        biosParams->biosInfoList[0].index = NV2080_CTRL_BIOS_INFO_INDEX_REVISION;
        biosParams->biosInfoList[1].index = NV2080_CTRL_BIOS_INFO_INDEX_OEM_REVISION;
        if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_BIOS_GET_INFO_V2, biosParams, sizeof(*biosParams)) ==
                NV_OK &&
            biosParams->biosInfoList[0].data != 0) {
            const NvU32 rev = biosParams->biosInfoList[0].data;
            const NvU32 oem = biosParams->biosInfoList[1].data;
            snprintf(adapter->vbiosVersion,
                     sizeof(adapter->vbiosVersion),
                     "%02x.%02x.%02x.%02x.%02x",
                     (rev >> 24) & 0xFFU,
                     (rev >> 16) & 0xFFU,
                     (rev >> 8) & 0xFFU,
                     rev & 0xFFU,
                     oem & 0xFFU);
        }
        IOFree(biosParams, sizeof(NV2080_CTRL_BIOS_GET_INFO_V2_PARAMS));
    }

    // Query live floorswept TPC count across all enabled GPCs for accurate SLM sizing.
    NV2080_CTRL_GR_GET_GPC_MASK_PARAMS gpcMaskParams {};
    if (rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_GR_GET_GPC_MASK, &gpcMaskParams, sizeof(gpcMaskParams)) ==
            NV_OK &&
        gpcMaskParams.gpcMask != 0) {
        uint32_t totalTpcs = 0;
        for (uint32_t gpcId = 0; gpcId < 32U; ++gpcId) {
            if ((gpcMaskParams.gpcMask & (1U << gpcId)) == 0) {
                continue;
            }
            NV2080_CTRL_GR_GET_TPC_MASK_PARAMS tpcMaskParams {};
            tpcMaskParams.gpcId = gpcId;
            if (rmControl(
                    hClient, hSubDevice, NV2080_CTRL_CMD_GR_GET_TPC_MASK, &tpcMaskParams, sizeof(tpcMaskParams)) ==
                NV_OK) {
                totalTpcs += static_cast<uint32_t>(__builtin_popcount(tpcMaskParams.tpcMask));
            }
        }
        adapter->tpcCount = totalTpcs;
    }

    const NvHandle hVirt = rmAllocHandle(adapter);
    NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS virtParams {};
    st = rmAllocObj(hClient, hDevice, hVirt, NV01_MEMORY_VIRTUAL, &virtParams, sizeof(virtParams));
    if (st != NV_OK) {
        NVRM_LOG("rmClientInit: NV01_MEMORY_VIRTUAL alloc failed (0x%x)", st);
        rmClientShutdown(adapter);
        return false;
    }
    adapter->rmDefaultVirtMem = hVirt;

    const NvHandle hUsermode = rmAllocHandle(adapter);
    const NvU32 umClass =
        (adapter->info.classes.clsUsermode != 0) ? adapter->info.classes.clsUsermode : VOLTA_USERMODE_A;
    NV_HOPPER_USERMODE_A_PARAMS hopperUm {};
    hopperUm.bBar1Mapping = NV_TRUE;
    const bool usesHopperParams = (umClass >= HOPPER_USERMODE_A);
    void *umParamsPtr = usesHopperParams ? &hopperUm : nullptr;
    NvU32 umParamsSize = usesHopperParams ? sizeof(hopperUm) : 0;

    st = rmAllocObj(hClient, hSubDevice, hUsermode, umClass, umParamsPtr, umParamsSize);
    if (st != NV_OK && umClass != VOLTA_USERMODE_A) {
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
    auto *cb = static_cast<NVOS10_EVENT_KERNEL_CALLBACK_EX *>(IOMallocZero(sizeof(NVOS10_EVENT_KERNEL_CALLBACK_EX)));
    if (cb != nullptr) {
        cb->func = &rmNonStallCallback;
        cb->arg = adapter;

        NV0005_ALLOC_PARAMETERS evParams {};
        evParams.hParentClient = hClient;
        evParams.hSrcResource = hSubDevice;
        evParams.hClass = NV01_EVENT_KERNEL_CALLBACK_EX;
        evParams.notifyIndex = NV2080_NOTIFIERS_FIFO_EVENT_MTHD | NV01_EVENT_NONSTALL_INTR;
        evParams.data = NV_PTR_TO_NvP64(cb);

        if (rmAllocObj(hClient, hSubDevice, hNonStall, NV01_EVENT_KERNEL_CALLBACK_EX, &evParams, sizeof(evParams)) ==
            NV_OK) {
            adapter->rmNonStallCb = cb;
            adapter->rmNonStallEvent = hNonStall;
            NV2080_CTRL_EVENT_SET_NOTIFICATION_PARAMS notif {};
            notif.event = NV2080_NOTIFIERS_FIFO_EVENT_MTHD;
            notif.action = NV2080_CTRL_EVENT_SET_NOTIFICATION_ACTION_REPEAT;
            rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION, &notif, sizeof(notif));
        } else {
            IOFree(cb, sizeof(NVOS10_EVENT_KERNEL_CALLBACK_EX));
        }
    }

    const NvHandle hRcErr = rmAllocHandle(adapter);
    auto *rcCb = static_cast<NVOS10_EVENT_KERNEL_CALLBACK_EX *>(IOMallocZero(sizeof(NVOS10_EVENT_KERNEL_CALLBACK_EX)));
    if (rcCb != nullptr) {
        rcCb->func = &rmRcErrorCallback;
        rcCb->arg = adapter;

        NV0005_ALLOC_PARAMETERS rcEvParams {};
        rcEvParams.hParentClient = hClient;
        rcEvParams.hSrcResource = hSubDevice;
        rcEvParams.hClass = NV01_EVENT_KERNEL_CALLBACK_EX;
        rcEvParams.notifyIndex = NV2080_NOTIFIERS_RC_ERROR;
        rcEvParams.data = NV_PTR_TO_NvP64(rcCb);

        if (rmAllocObj(hClient, hSubDevice, hRcErr, NV01_EVENT_KERNEL_CALLBACK_EX, &rcEvParams, sizeof(rcEvParams)) ==
            NV_OK) {
            adapter->rmRcErrorCb = rcCb;
            adapter->rmRcErrorEvent = hRcErr;
            NV2080_CTRL_EVENT_SET_NOTIFICATION_PARAMS rcNotif {};
            rcNotif.event = NV2080_NOTIFIERS_RC_ERROR;
            rcNotif.action = NV2080_CTRL_EVENT_SET_NOTIFICATION_ACTION_REPEAT;
            rmControl(hClient, hSubDevice, NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION, &rcNotif, sizeof(rcNotif));
        } else {
            IOFree(rcCb, sizeof(NVOS10_EVENT_KERNEL_CALLBACK_EX));
        }
    }

    // Allocate RUSD with polledDataMask=0 (zero background PMU polling); non-polling PMA VRAM stays live.
    const NvHandle hRusd = rmAllocHandle(adapter);
    NV00DE_ALLOC_PARAMETERS rusdParams {};
    rusdParams.polledDataMask = 0ULL;
    const NV_STATUS rusdSt =
        rmAllocObj(hClient, hSubDevice, hRusd, RM_USER_SHARED_DATA, &rusdParams, sizeof(rusdParams));
    if (rusdSt == NV_OK) {
        void *rusdCpu = nullptr;
        NvHandle mapParent = hSubDevice;
        NV_STATUS mapSt = rmMapMem(hClient, hSubDevice, hRusd, 0, sizeof(NV00DE_SHARED_DATA), &rusdCpu, 0);
        if (mapSt != NV_OK) {
            mapParent = hDevice;
            mapSt = rmMapMem(hClient, hDevice, hRusd, 0, sizeof(NV00DE_SHARED_DATA), &rusdCpu, 0);
        }
        if (mapSt == NV_OK && rusdCpu != nullptr) {
            adapter->rmRusd = hRusd;
            adapter->rmRusdMapParent = mapParent;
            __atomic_store_n(&adapter->rmRusdMap, rusdCpu, __ATOMIC_RELEASE);
        } else {
            rmFreeObj(hClient, hSubDevice, hRusd);
        }
    }

    adapter->rmLiveTelemetryNs = 0;
    adapter->pmumonClkUnsupported = false;
    adapter->gpumonUtilUnsupported = false;
    adapter->rusdPollUnsupported = false;
    __atomic_store_n(&adapter->rmClientReady, true, __ATOMIC_RELEASE);
    NVRM_DBG("RMAPI client ready (client=0x%x dev=%u gpfifo=0x%04X usermode=%p vram=%llu MiB bar1Wc=%llu MiB cbc=%u "
             "copyEngines=%u)",
             adapter->rmClient,
             adapter->rmDeviceInstance,
             adapter->info.classes.clsGpfifo,
             adapter->rmUsermodeMap,
             adapter->info.vramSizeBytes >> 20,
             adapter->info.bar1WcBudgetBytes >> 20,
             adapter->info.compressionSupported,
             adapter->copyEngineCount);
#ifdef DEBUG
    logPerfTelemetryDebug(adapter, "Perf telemetry (init)", true);
#endif
    return true;
}

void rmClientShutdown(NVRMOpenAdapter *adapter) {
    if (adapter == nullptr) {
        return;
    }
    __atomic_store_n(&adapter->rmClientReady, false, __ATOMIC_RELEASE);
    void *rusdMap = nullptr;
    if (adapter->rmTelemetryLock != nullptr) {
        IOLockLock(adapter->rmTelemetryLock);
        adapter->rmLiveTelemetryNs = 0;
        rusdMap = __atomic_exchange_n(&adapter->rmRusdMap, nullptr, __ATOMIC_ACQ_REL);
        IOLockUnlock(adapter->rmTelemetryLock);
    } else {
        rusdMap = __atomic_exchange_n(&adapter->rmRusdMap, nullptr, __ATOMIC_ACQ_REL);
    }
    const NvHandle hClient = adapter->rmClient;
    if (hClient == 0) {
        return;
    }

    if (adapter->rmRcErrorEvent != 0 && adapter->rmSubDevice != 0) {
        NV2080_CTRL_EVENT_SET_NOTIFICATION_PARAMS rcNotif {};
        rcNotif.event = NV2080_NOTIFIERS_RC_ERROR;
        rcNotif.action = NV2080_CTRL_EVENT_SET_NOTIFICATION_ACTION_DISABLE;
        rmControl(hClient, adapter->rmSubDevice, NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION, &rcNotif, sizeof(rcNotif));
        rmFreeObj(hClient, adapter->rmSubDevice, adapter->rmRcErrorEvent);
        adapter->rmRcErrorEvent = 0;
    }
    if (adapter->rmRcErrorCb != nullptr) {
        IOFree(adapter->rmRcErrorCb, sizeof(NVOS10_EVENT_KERNEL_CALLBACK_EX));
        adapter->rmRcErrorCb = nullptr;
    }

    if (adapter->rmNonStallEvent != 0 && adapter->rmSubDevice != 0) {
        NV2080_CTRL_EVENT_SET_NOTIFICATION_PARAMS notif {};
        notif.event = NV2080_NOTIFIERS_FIFO_EVENT_MTHD;
        notif.action = NV2080_CTRL_EVENT_SET_NOTIFICATION_ACTION_DISABLE;
        rmControl(hClient, adapter->rmSubDevice, NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION, &notif, sizeof(notif));
        rmFreeObj(hClient, adapter->rmSubDevice, adapter->rmNonStallEvent);
        adapter->rmNonStallEvent = 0;
    }
    if (adapter->rmNonStallCb != nullptr) {
        IOFree(adapter->rmNonStallCb, sizeof(NVOS10_EVENT_KERNEL_CALLBACK_EX));
        adapter->rmNonStallCb = nullptr;
    }

    if (rusdMap != nullptr && adapter->rmRusd != 0) {
        rmUnmapMem(hClient, adapter->rmRusdMapParent, adapter->rmRusd, rusdMap, 0);
        adapter->rmRusdMapParent = 0;
    }
    if (adapter->rmRusd != 0 && adapter->rmSubDevice != 0) {
        rmFreeObj(hClient, adapter->rmSubDevice, adapter->rmRusd);
        adapter->rmRusd = 0;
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

IOReturn rmVaspaceAlloc(NVRMOpenAdapter *adapter, uint64_t vaBase, uint64_t vaSize, NVRMVASpaceHandle **outVaspace) {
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
    NV_VASPACE_ALLOCATION_PARAMETERS vasParams {};
    vasParams.index = NV_VASPACE_ALLOCATION_INDEX_GPU_NEW;
    vasParams.flags = NV_VASPACE_ALLOCATION_FLAGS_NONE;
    vasParams.vaBase = vaBase;
    vasParams.vaSize = vaSize;

    NV_STATUS st =
        rmAllocObj(adapter->rmClient, adapter->rmDevice, hVASpace, FERMI_VASPACE_A, &vasParams, sizeof(vasParams));
    if (st != NV_OK) {
        IOFree(vas, sizeof(NVRMVASpaceHandle));
        return kIOReturnNoResources;
    }

    const NvHandle hVirt = rmAllocHandle(adapter);
    NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS virtParams {};
    virtParams.hVASpace = hVASpace;
    st = rmAllocObj(adapter->rmClient, adapter->rmDevice, hVirt, NV01_MEMORY_VIRTUAL, &virtParams, sizeof(virtParams));
    if (st != NV_OK) {
        rmFreeObj(adapter->rmClient, adapter->rmDevice, hVASpace);
        IOFree(vas, sizeof(NVRMVASpaceHandle));
        return kIOReturnNoResources;
    }

    vas->refCount = 1;
    vas->hVASpace = hVASpace;
    vas->hVirtMem = hVirt;
    vas->vaBase = vasParams.vaBase;
    vas->vaSize = vasParams.vaSize;
    *outVaspace = vas;
    return kIOReturnSuccess;
}

void rmVaspaceRetain(NVRMVASpaceHandle *vaspace) {
    if (vaspace) {
        OSIncrementAtomic(&vaspace->refCount);
    }
}

void rmVaspaceFree(NVRMOpenAdapter *adapter, NVRMVASpaceHandle *vaspace) {
    if (!adapter || !vaspace || OSDecrementAtomic(&vaspace->refCount) != 1) {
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

static bool reserveBar1WcBudget(NVRMOpenAdapter *adapter, uint64_t bytes) {
    if (adapter == nullptr || bytes == 0 || adapter->info.bar1WcBudgetBytes == 0) {
        return false;
    }
    const uint64_t limit = adapter->info.bar1WcBudgetBytes;
    uint64_t cur = __atomic_load_n(&adapter->bar1WcAllocatedBytes, __ATOMIC_ACQUIRE);
    while (cur <= limit && bytes <= (limit - cur)) {
        if (__atomic_compare_exchange_n(
                &adapter->bar1WcAllocatedBytes, &cur, cur + bytes, true, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            return true;
        }
    }
    return false;
}

static void releaseBar1WcBudget(NVRMOpenAdapter *adapter, uint64_t bytes) {
    if (adapter == nullptr || bytes == 0) {
        return;
    }
    uint64_t cur = __atomic_load_n(&adapter->bar1WcAllocatedBytes, __ATOMIC_RELAXED);
    while (cur > 0) {
        const uint64_t next = (cur > bytes) ? (cur - bytes) : 0ULL;
        if (__atomic_compare_exchange_n(
                &adapter->bar1WcAllocatedBytes, &cur, next, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            break;
        }
    }
}

static NV_STATUS allocVidmemObject(NVRMOpenAdapter *adapter,
                                   NvHandle hMem,
                                   uint64_t alignedSize,
                                   bool tryHuge,
                                   bool contiguous,
                                   bool gpuCached,
                                   bool compressed,
                                   uint32_t depthFlags,
                                   NV_MEMORY_ALLOCATION_PARAMS *outParams) {
    memset(outParams, 0, sizeof(*outParams));
    const uint64_t pageAlign = tryHuge ? kHugePageSizeBytes : 65536ULL;
    const uint64_t allocSize = (alignedSize + pageAlign - 1ULL) & ~(pageAlign - 1ULL);
    outParams->owner = 0x4E564F53U;
    outParams->type = NVOS32_TYPE_IMAGE;
    outParams->size = allocSize;
    outParams->alignment = pageAlign;
    outParams->flags = NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE | NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT;
    outParams->attr = DRF_DEF(OS32, _ATTR, _LOCATION, _VIDMEM) |
                      (tryHuge ? DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _HUGE) : DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _BIG)) |
                      DRF_DEF(OS32, _ATTR, _COHERENCY, _WRITE_COMBINE);
    if (tryHuge) {
        outParams->attr2 |= DRF_DEF(OS32, _ATTR2, _PAGE_SIZE_HUGE, _2MB);
    }
    // Prefer contiguous PMA blocks for locality, falling back to non-contiguous pages
    // under VRAM fragmentation unless physical contiguity is required.
    outParams->attr |= contiguous ? DRF_DEF(OS32, _ATTR, _PHYSICALITY, _CONTIGUOUS)
                                  : DRF_DEF(OS32, _ATTR, _PHYSICALITY, _ALLOW_NONCONTIGUOUS);
    if (gpuCached) {
        outParams->attr2 |= DRF_DEF(OS32, _ATTR2, _GPU_CACHEABLE, _YES);
    }
    // Delegate depth/stencil PTE kind selection to RM's per-architecture memmgrChooseKindZ HAL.
    if (depthFlags != 0) {
        if ((depthFlags & NVRM_MEM_FLAG_DEPTH_Z16) != 0) {
            outParams->type = NVOS32_TYPE_DEPTH;
            outParams->attr |= DRF_DEF(OS32, _ATTR, _FORMAT, _BLOCK_LINEAR) |
                               DRF_DEF(OS32, _ATTR, _Z_TYPE, _FIXED) |
                               DRF_DEF(OS32, _ATTR, _DEPTH, _16) |
                               DRF_DEF(OS32, _ATTR, _ZS_PACKING, _Z16);
        } else if ((depthFlags & NVRM_MEM_FLAG_DEPTH_Z24S8) != 0) {
            // Metal Depth24Unorm_Stencil8 places Z24 in LSB and S8 in MSB (hardware S8Z24 packing).
            outParams->type = NVOS32_TYPE_DEPTH;
            outParams->attr |= DRF_DEF(OS32, _ATTR, _FORMAT, _BLOCK_LINEAR) |
                               DRF_DEF(OS32, _ATTR, _Z_TYPE, _FIXED) |
                               DRF_DEF(OS32, _ATTR, _DEPTH, _32) |
                               DRF_DEF(OS32, _ATTR, _ZS_PACKING, _S8Z24);
        } else if ((depthFlags & NVRM_MEM_FLAG_DEPTH_Z32FS8) != 0) {
            outParams->type = NVOS32_TYPE_DEPTH;
            outParams->attr |= DRF_DEF(OS32, _ATTR, _FORMAT, _BLOCK_LINEAR) |
                               DRF_DEF(OS32, _ATTR, _Z_TYPE, _FLOAT) |
                               DRF_DEF(OS32, _ATTR, _DEPTH, _64) |
                               DRF_DEF(OS32, _ATTR, _ZS_PACKING, _Z32_X24S8);
        } else if ((depthFlags & NVRM_MEM_FLAG_STENCIL_S8) != 0) {
            outParams->type = NVOS32_TYPE_DEPTH;
            outParams->attr |= DRF_DEF(OS32, _ATTR, _FORMAT, _BLOCK_LINEAR) |
                               DRF_DEF(OS32, _ATTR, _DEPTH, _8) |
                               DRF_DEF(OS32, _ATTR, _ZS_PACKING, _S8);
        } else if ((depthFlags & NVRM_MEM_FLAG_DEPTH_Z32F) != 0) {
            outParams->type = NVOS32_TYPE_DEPTH;
            outParams->attr |= DRF_DEF(OS32, _ATTR, _FORMAT, _BLOCK_LINEAR) |
                               DRF_DEF(OS32, _ATTR, _Z_TYPE, _FLOAT) |
                               DRF_DEF(OS32, _ATTR, _DEPTH, _32) |
                               DRF_DEF(OS32, _ATTR, _ZS_PACKING, _Z32);
        }
    }
    if (compressed) {
        outParams->attr |= DRF_DEF(OS32, _ATTR, _FORMAT, _BLOCK_LINEAR) | DRF_DEF(OS32, _ATTR, _COMPR, _ANY);
    }
    return rmAllocObj(
        adapter->rmClient, adapter->rmDevice, hMem, NV01_MEMORY_LOCAL_USER, outParams, sizeof(*outParams));
}

IOReturn rmMemoryAlloc(NVRMOpenAdapter *adapter,
                       uint64_t sizeBytes,
                       uint32_t flags,
                       NVRMMemoryHandle **outHandle,
                       NVRMMemoryDesc *outDesc) {
    if (adapter == nullptr || sizeBytes == 0 || outHandle == nullptr || outDesc == nullptr) {
        return kIOReturnBadArgument;
    }
    *outHandle = nullptr;
    memset(outDesc, 0, sizeof(*outDesc));

    const uint64_t alignedSize = (sizeBytes + 4095ULL) & ~4095ULL;
    const uint32_t pageCount = static_cast<uint32_t>(alignedSize >> 12);

    auto *handle = static_cast<NVRMMemoryHandle *>(IOMallocZero(sizeof(NVRMMemoryHandle)));
    if (handle == nullptr) {
        return kIOReturnNoMemory;
    }

    if (adapter->rmClientReady) {
        const NvHandle hMem = rmAllocHandle(adapter);
        NV_STATUS st = NV_ERR_GENERIC;

        if ((flags & NVRM_MEM_FLAG_VIDMEM) != 0) {
            uint32_t effectiveFlags = flags;
            const bool wantBar1Cpu = ((flags & NVRM_MEM_FLAG_CPU_VISIBLE) != 0);
            // BAR1 CPU-visible VRAM must never use hardware compression.
            bool wantCompressed = (!wantBar1Cpu &&
                                   (flags & NVRM_MEM_FLAG_COMPRESSED) != 0 &&
                                   adapter->info.compressionSupported != 0 &&
                                   alignedSize >= 65536ULL);
            if (!wantCompressed) {
                effectiveFlags &= ~NVRM_MEM_FLAG_COMPRESSED;
            }
            const bool wantHuge = ((flags & NVRM_MEM_FLAG_HUGE_PAGE) != 0 && alignedSize >= kHugePageSizeBytes);
            const bool wantContig = ((flags & NVRM_MEM_FLAG_CONTIGUOUS) != 0);
            const bool wantGpuCached = ((flags & NVRM_MEM_FLAG_GPU_CACHED) != 0);
            const uint32_t depthFlags = wantBar1Cpu ? 0U : (flags & NVRM_MEM_FLAG_DEPTH_MASK);

            if (wantBar1Cpu && (__atomic_load_n(&adapter->suspended, __ATOMIC_ACQUIRE) || !adapter->safeToMmap)) {
                IOFree(handle, sizeof(NVRMMemoryHandle));
                return kIOReturnNotReady;
            }

            uint64_t reservedBar1 = 0;
            if (wantBar1Cpu) {
                const uint64_t bar1Reserve = wantHuge ? ((alignedSize + kHugePageMask) & ~kHugePageMask)
                                                      : ((alignedSize + 65535ULL) & ~65535ULL);
                if (!reserveBar1WcBudget(adapter, bar1Reserve)) {
                    IOFree(handle, sizeof(NVRMMemoryHandle));
                    return kIOReturnNoMemory;
                }
                reservedBar1 = bar1Reserve;
            }

            NV_MEMORY_ALLOCATION_PARAMS memParams {};
            if (wantHuge) {
                st = allocVidmemObject(adapter,
                                       hMem,
                                       alignedSize,
                                       true,
                                       wantContig,
                                       wantGpuCached,
                                       wantCompressed,
                                       depthFlags,
                                       &memParams);
                if (st != NV_OK) {
                    effectiveFlags &= ~NVRM_MEM_FLAG_HUGE_PAGE;
                }
            } else {
                effectiveFlags &= ~NVRM_MEM_FLAG_HUGE_PAGE;
            }

            if (st != NV_OK) {
                st = allocVidmemObject(adapter,
                                       hMem,
                                       alignedSize,
                                       false,
                                       wantContig,
                                       wantGpuCached,
                                       wantCompressed,
                                       depthFlags,
                                       &memParams);
            }

            // Fail-closed retry to uncompressed VRAM if CBC allocation is unavailable or exhausted.
            if (st != NV_OK && wantCompressed) {
                wantCompressed = false;
                effectiveFlags &= ~NVRM_MEM_FLAG_COMPRESSED;
                if (wantHuge) {
                    st = allocVidmemObject(
                        adapter, hMem, alignedSize, true, wantContig, wantGpuCached, false, depthFlags, &memParams);
                    if (st == NV_OK) {
                        effectiveFlags |= NVRM_MEM_FLAG_HUGE_PAGE;
                    }
                }
                if (st != NV_OK) {
                    st = allocVidmemObject(
                        adapter, hMem, alignedSize, false, wantContig, wantGpuCached, false, depthFlags, &memParams);
                }
            }

            if (st != NV_OK) {
                if (reservedBar1 != 0) {
                    releaseBar1WcBudget(adapter, reservedBar1);
                }
                IOFree(handle, sizeof(NVRMMemoryHandle));
                return kIOReturnNoMemory;
            }

            if (wantCompressed && DRF_VAL(OS32, _ATTR, _COMPR, memParams.attr) == NVOS32_ATTR_COMPR_NONE) {
                effectiveFlags &= ~NVRM_MEM_FLAG_COMPRESSED;
            }

            if (wantBar1Cpu) {
                // Adjust BAR1 budget reservation if actual size differed (e.g. huge -> big fallback).
                if (memParams.size < reservedBar1) {
                    releaseBar1WcBudget(adapter, reservedBar1 - memParams.size);
                    reservedBar1 = memParams.size;
                } else if (memParams.size > reservedBar1) {
                    if (!reserveBar1WcBudget(adapter, memParams.size - reservedBar1)) {
                        rmFreeObj(adapter->rmClient, adapter->rmDevice, hMem);
                        releaseBar1WcBudget(adapter, reservedBar1);
                        IOFree(handle, sizeof(NVRMMemoryHandle));
                        return kIOReturnNoMemory;
                    }
                    reservedBar1 = memParams.size;
                }

                // Map BAR1 with MEM_SPACE_USER so RM programs BAR1 PTEs and returns the raw
                // BAR1 bus address directly without consuming permanent kernel virtual address space.
                void *bar1BusPtr = nullptr;
                const NvU32 bar1MapFlags = DRF_DEF(OS33, _FLAGS, _MEM_SPACE, _USER);
                const NV_STATUS mapSt =
                    rmMapMem(adapter->rmClient, adapter->rmDevice, hMem, 0, memParams.size, &bar1BusPtr, bar1MapFlags);
                const uint64_t bar1Phys = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bar1BusPtr));
                const bool validBar1 =
                    mapSt == NV_OK &&
                    coversBar1Mapping(adapter->info.bar1PhysAddr, adapter->info.bar1Length, bar1Phys, memParams.size);
                if (!validBar1) {
                    if (mapSt == NV_OK && bar1BusPtr != nullptr) {
                        rmUnmapMem(adapter->rmClient, adapter->rmDevice, hMem, bar1BusPtr, bar1MapFlags);
                    }
                    rmFreeObj(adapter->rmClient, adapter->rmDevice, hMem);
                    releaseBar1WcBudget(adapter, reservedBar1);
                    IOFree(handle, sizeof(NVRMMemoryHandle));
                    return kIOReturnNoResources;
                }
                handle->kernelCpuAddr = nullptr;
                handle->bar1BusAddr = bar1Phys;
                handle->bar1AccountedBytes = reservedBar1;
                handle->cpuMapped = false;
                handle->bar1UserMapped = true;
            }

            handle->hMemory = hMem;
            handle->sizeBytes = memParams.size;
            handle->physOrDmaAddr = memParams.offset;
            handle->flags = effectiveFlags;
            handle->pageCount = static_cast<uint32_t>((memParams.size + 4095ULL) >> 12);
            handle->pteKind = memParams.format;
            handle->rmOwned = true;
        } else {
            NvU32 os02Flags = DRF_DEF(OS02, _FLAGS, _LOCATION, _PCI) | DRF_DEF(OS02, _FLAGS, _KERNEL_MAPPING, _MAP);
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
            NvU64 limit = alignedSize - 1ULL;
            st = rmAllocMem64(
                adapter->rmClient, adapter->rmDevice, hMem, NV01_MEMORY_SYSTEM, os02Flags, &cpuAddr, &limit);
            if (st == NV_OK) {
                if (cpuAddr == nullptr) {
                    if (rmMapMem(adapter->rmClient, adapter->rmDevice, hMem, 0, alignedSize, &cpuAddr, 0) == NV_OK) {
                        handle->cpuMapped = true;
                    }
                }
                handle->hMemory = hMem;
                handle->kernelCpuAddr = cpuAddr;
                handle->sizeBytes = alignedSize;
                handle->flags = flags;
                handle->pageCount = pageCount;
                handle->rmOwned = true;
            }
        }

        if (st == NV_OK) {
            handle->refCount = 1;
            outDesc->sizeBytes = handle->sizeBytes;
            outDesc->physOrDmaAddr = handle->physOrDmaAddr;
            outDesc->bar1BusAddr = handle->bar1BusAddr;
            outDesc->kernelCpuAddr = handle->kernelCpuAddr;
            outDesc->flags = handle->flags;
            outDesc->pageCount = handle->pageCount;
            outDesc->rmMemoryHandle = handle->hMemory;
            outDesc->pteKind = handle->pteKind;
            *outHandle = handle;
            return kIOReturnSuccess;
        }

        // Fail closed when RM client is active instead of returning an unmappable non-RM handle.
        IOFree(handle, sizeof(NVRMMemoryHandle));
        return kIOReturnNoMemory;
    }

    // Bootstrap fallback when RM client is not yet initialized.
    const NvBool contig = ((flags & NVRM_MEM_FLAG_CONTIGUOUS) != 0) ? NV_TRUE : NV_FALSE;
    const NvU32 cacheType = ((flags & NVRM_MEM_FLAG_WRITE_COMB) != 0) ? NV_MEMORY_WRITECOMBINED
                            : ((flags & NVRM_MEM_FLAG_CACHED) != 0)   ? NV_MEMORY_CACHED
                                                                      : NV_MEMORY_UNCACHED;
    auto *pteArray = static_cast<NvU64 *>(IOMallocZero(sizeof(NvU64) * pageCount));
    if (pteArray == nullptr) {
        IOFree(handle, sizeof(NVRMMemoryHandle));
        return kIOReturnNoMemory;
    }

    void *privData = nullptr;
    const NV_STATUS st =
        nv_alloc_pages(&adapter->nv, pageCount, 4096ULL, contig, cacheType, NV_TRUE, NV_FALSE, -1, pteArray, &privData);
    const uint64_t firstAddr = pteArray[0];
    IOFree(pteArray, sizeof(NvU64) * pageCount);

    if (st != NV_OK || privData == nullptr) {
        IOFree(handle, sizeof(NVRMMemoryHandle));
        return kIOReturnNoMemory;
    }

    auto *dmaAlloc = static_cast<NVRMDmaAllocation *>(privData);
    handle->dmaAlloc = dmaAlloc;
    handle->kernelCpuAddr = dmaAlloc->kernelAddr;
    handle->physOrDmaAddr = firstAddr;
    handle->sizeBytes = alignedSize;
    handle->flags = flags;
    handle->pageCount = pageCount;
    handle->refCount = 1;

    outDesc->sizeBytes = handle->sizeBytes;
    outDesc->physOrDmaAddr = firstAddr;
    outDesc->kernelCpuAddr = dmaAlloc->kernelAddr;
    outDesc->flags = flags;
    outDesc->pageCount = pageCount;
    outDesc->rmMemoryHandle = 0;
    *outHandle = handle;
    return kIOReturnSuccess;
}

static IOReturn rmMemoryImportPhysInternal(NVRMOpenAdapter *adapter,
                                           uint64_t *pagePhysAddrs,
                                           uint32_t pageCount,
                                           bool takeOwnership,
                                           uint32_t flags,
                                           NVRMMemoryHandle **outHandle) {
    auto releaseInputPages = [&]() {
        if (takeOwnership && pagePhysAddrs != nullptr && pageCount > 0) {
            IOFree(pagePhysAddrs, sizeof(uint64_t) * pageCount);
            pagePhysAddrs = nullptr;
        }
    };

    if (adapter == nullptr || pagePhysAddrs == nullptr || pageCount == 0 || outHandle == nullptr) {
        releaseInputPages();
        return kIOReturnBadArgument;
    }
    *outHandle = nullptr;
    if (!adapter->rmClientReady) {
        releaseInputPages();
        return kIOReturnNotReady;
    }

    bool contiguous = true;
    for (uint32_t i = 1; i < pageCount; ++i) {
        if (pagePhysAddrs[i] != pagePhysAddrs[i - 1] + 4096ULL) {
            contiguous = false;
            break;
        }
    }

    const uint64_t firstPagePhys = pagePhysAddrs[0];
    const uint64_t sizeBytes = static_cast<uint64_t>(pageCount) << 12;
    const NvHandle hMem = rmAllocHandle(adapter);

    NV_OS_DESC_MEMORY_ALLOCATION_PARAMS osDesc {};
    osDesc.type = NVOS32_TYPE_IMAGE;
    osDesc.limit = sizeBytes - 1ULL;
    osDesc.attr = DRF_DEF(OS32, _ATTR, _LOCATION, _PCI) | DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _4KB);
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
        osDesc.attr |= DRF_DEF(OS32, _ATTR, _PHYSICALITY, _CONTIGUOUS);
        // NVOS32_DESCRIPTOR_TYPE_OS_PHYS_ADDR expects the physical address value in descriptor.
        osDesc.descriptor = NV_PTR_TO_NvP64(reinterpret_cast<void *>(static_cast<uintptr_t>(firstPagePhys)));
        osDesc.descriptorType = NVOS32_DESCRIPTOR_TYPE_OS_PHYS_ADDR;
        st = rmAllocObj(
            adapter->rmClient, adapter->rmDevice, hMem, NV01_MEMORY_SYSTEM_OS_DESCRIPTOR, &osDesc, sizeof(osDesc));
        releaseInputPages();
    } else {
        auto *imp = static_cast<NVRMSgtImport *>(IOMallocZero(sizeof(NVRMSgtImport)));
        if (imp == nullptr) {
            releaseInputPages();
            return kIOReturnNoMemory;
        }
        if (takeOwnership) {
            imp->physPages = pagePhysAddrs;
            pagePhysAddrs = nullptr;
        } else {
            imp->physPages = static_cast<uint64_t *>(IOMallocZero(sizeof(uint64_t) * pageCount));
            if (imp->physPages == nullptr) {
                IOFree(imp, sizeof(NVRMSgtImport));
                return kIOReturnNoMemory;
            }
            memcpy(imp->physPages, pagePhysAddrs, sizeof(uint64_t) * pageCount);
        }
        imp->pageCount = pageCount;
        imp->ownsPages = true;
        imp->refCount = 1;

        NVOS32_DESCRIPTOR_TYPE_OS_SGT_PTR_PARAMETERS sgtParams {};
        sgtParams.sgt = NV_PTR_TO_NvP64(imp);
        sgtParams.gem = NvP64_NULL;

        osDesc.attr |= DRF_DEF(OS32, _ATTR, _PHYSICALITY, _NONCONTIGUOUS);
        osDesc.descriptor = NV_PTR_TO_NvP64(&sgtParams);
        osDesc.descriptorType = NVOS32_DESCRIPTOR_TYPE_OS_SGT_PTR;
        st = rmAllocObj(
            adapter->rmClient, adapter->rmDevice, hMem, NV01_MEMORY_SYSTEM_OS_DESCRIPTOR, &osDesc, sizeof(osDesc));
        // Drop caller's initial ref; OGKM holds its own ref if nv_dma_import_sgt succeeded.
        releaseSgtImport(imp);
        if (st != NV_OK) {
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
    handle->hMemory = hMem;
    handle->physOrDmaAddr = firstPagePhys;
    handle->sizeBytes = sizeBytes;
    handle->flags = flags;
    handle->pageCount = pageCount;
    handle->refCount = 1;
    handle->rmOwned = true;
    *outHandle = handle;
    return kIOReturnSuccess;
}

IOReturn rmMemoryImportPhys(NVRMOpenAdapter *adapter,
                            const uint64_t *pagePhysAddrs,
                            uint32_t pageCount,
                            uint32_t flags,
                            NVRMMemoryHandle **outHandle) {
    return rmMemoryImportPhysInternal(
        adapter, const_cast<uint64_t *>(pagePhysAddrs), pageCount, false, flags, outHandle);
}

IOReturn rmMemoryImportPhysOwned(NVRMOpenAdapter *adapter,
                                 uint64_t *pagePhysAddrs,
                                 uint32_t pageCount,
                                 uint32_t flags,
                                 NVRMMemoryHandle **outHandle) {
    return rmMemoryImportPhysInternal(adapter, pagePhysAddrs, pageCount, true, flags, outHandle);
}

void rmMemoryRetain(NVRMMemoryHandle *handle) {
    if (handle != nullptr) {
        OSIncrementAtomic(&handle->refCount);
    }
}

void rmMemoryRelease(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle) {
    if (adapter == nullptr || handle == nullptr) {
        return;
    }
    if (OSDecrementAtomic(&handle->refCount) > 1) {
        return;
    }
    if (handle->rmOwned && adapter->rmClientReady) {
        if (handle->bar1UserMapped && handle->bar1BusAddr != 0) {
            rmUnmapMem(adapter->rmClient,
                       adapter->rmDevice,
                       handle->hMemory,
                       reinterpret_cast<void *>(static_cast<uintptr_t>(handle->bar1BusAddr)),
                       DRF_DEF(OS33, _FLAGS, _MEM_SPACE, _USER));
        } else if (handle->cpuMapped && handle->kernelCpuAddr != nullptr) {
            rmUnmapMem(adapter->rmClient, adapter->rmDevice, handle->hMemory, handle->kernelCpuAddr, 0);
        }
        if (handle->hMemory != 0) {
            rmFreeObj(adapter->rmClient, adapter->rmDevice, handle->hMemory);
        }
    } else if (handle->dmaAlloc != nullptr) {
        const NvBool contig = handle->dmaAlloc->contiguous ? NV_TRUE : NV_FALSE;
        nv_free_pages(&adapter->nv, handle->dmaAlloc->pageCount, contig, handle->dmaAlloc->cacheMode, handle->dmaAlloc);
    }
    if (handle->bar1AccountedBytes != 0) {
        releaseBar1WcBudget(adapter, handle->bar1AccountedBytes);
        handle->bar1AccountedBytes = 0;
    }
    IOFree(handle, sizeof(NVRMMemoryHandle));
}

void rmMemoryFree(NVRMOpenAdapter *adapter, NVRMMemoryHandle *handle) { rmMemoryRelease(adapter, handle); }

IOReturn rmMemoryMapGpuVa(NVRMOpenAdapter *adapter,
                          NVRMVASpaceHandle *vaspace,
                          NVRMMemoryHandle *memory,
                          uint64_t fixedGpuVa,
                          uint64_t offsetBytes,
                          uint64_t sizeBytes,
                          uint32_t flags,
                          uint64_t *outGpuVa) {
    if (adapter == nullptr || memory == nullptr || outGpuVa == nullptr) {
        return kIOReturnBadArgument;
    }
    *outGpuVa = 0;
    if (!adapter->rmClientReady || !memory->rmOwned || memory->hMemory == 0) {
        return kIOReturnNotReady;
    }

    const NvHandle hDma = vaspace ? vaspace->hVirtMem : adapter->rmDefaultVirtMem;
    if (!hDma || (vaspace && !vaspace->hVASpace)) {
        return kIOReturnNotReady;
    }
    const uint64_t mapLen = (sizeBytes != 0) ? sizeBytes : memory->sizeBytes;

    NvU32 dmaFlags = DRF_DEF(OS46, _FLAGS, _CACHE_SNOOP, _ENABLE);
    const bool tryHugeMap = ((memory->flags & (NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_HUGE_PAGE)) ==
                             (NVRM_MEM_FLAG_VIDMEM | NVRM_MEM_FLAG_HUGE_PAGE)) &&
                            ((offsetBytes & kHugePageMask) == 0) &&
                            (fixedGpuVa == 0 || ((fixedGpuVa & kHugePageMask) == 0 && (mapLen & kHugePageMask) == 0));
    const bool allowBigMap = ((memory->flags & NVRM_MEM_FLAG_VIDMEM) != 0) &&
                             ((offsetBytes & 0xFFFFULL) == 0) &&
                             (fixedGpuVa == 0 || ((fixedGpuVa & 0xFFFFULL) == 0 && (mapLen & 0xFFFFULL) == 0));

    if (tryHugeMap) {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _HUGE);
    } else if (allowBigMap) {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _BIG);
    } else {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _4KB);
    }
    if ((flags & NVRM_MEM_FLAG_READ_ONLY) != 0) {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_ONLY);
    } else {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_WRITE);
    }

    NvU64 gpuVa = fixedGpuVa;
    if (fixedGpuVa != 0) {
        dmaFlags |= DRF_DEF(OS46, _FLAGS, _DMA_OFFSET_FIXED, _TRUE);
    }

    NV_STATUS st =
        rmMapMemDma(adapter->rmClient, adapter->rmDevice, hDma, memory->hMemory, offsetBytes, mapLen, dmaFlags, &gpuVa);
    if (st != NV_OK && tryHugeMap && allowBigMap) {
        NvU32 bigFlags = (dmaFlags & ~DRF_SHIFTMASK(NVOS46_FLAGS_PAGE_SIZE)) | DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _BIG);
        gpuVa = fixedGpuVa;
        st = rmMapMemDma(
            adapter->rmClient, adapter->rmDevice, hDma, memory->hMemory, offsetBytes, mapLen, bigFlags, &gpuVa);
    }
    if (st != NV_OK && (tryHugeMap || allowBigMap)) {
        // Fall back to 4 KiB PTEs when remapping at a fixed VA whose PDE block constrains page size.
        NvU32 smallFlags =
            (dmaFlags & ~DRF_SHIFTMASK(NVOS46_FLAGS_PAGE_SIZE)) | DRF_DEF(OS46, _FLAGS, _PAGE_SIZE, _4KB);
        gpuVa = fixedGpuVa;
        st = rmMapMemDma(
            adapter->rmClient, adapter->rmDevice, hDma, memory->hMemory, offsetBytes, mapLen, smallFlags, &gpuVa);
    }
    if (st != NV_OK) {
        return kIOReturnIOError;
    }

    *outGpuVa = gpuVa;
    return kIOReturnSuccess;
}

IOReturn rmMemoryUnmapGpuVa(NVRMOpenAdapter *adapter,
                            NVRMVASpaceHandle *vaspace,
                            NVRMMemoryHandle *memory,
                            uint64_t gpuVa) {
    if (adapter == nullptr || memory == nullptr || gpuVa == 0 || !adapter->rmClientReady || !memory->rmOwned) {
        return kIOReturnBadArgument;
    }
    const NvHandle hDma = vaspace ? vaspace->hVirtMem : adapter->rmDefaultVirtMem;
    if (vaspace && !vaspace->hVASpace) {
        return kIOReturnIOError;
    }
    const NV_STATUS status = rmUnmapMemDma(adapter->rmClient, adapter->rmDevice, hDma, memory->hMemory, 0, gpuVa);
    return status == NV_OK ? kIOReturnSuccess : kIOReturnIOError;
}

static NvU32 selectCopyEngine(NVRMOpenAdapter *adapter, bool preferAsync) {
    if (adapter != nullptr && adapter->copyEngineCount > 0) {
        if (preferAsync) {
            // Prefer non-GRCE copy engines with sysmem capability discovered via CE_GET_CAPS_V2
            // (handles Blackwell GB20x where COPY0..COPY3 are GRCEs).
            NvU32 preferredList[kNVRMMaxCopyEngines];
            NvU32 fallbackList[kNVRMMaxCopyEngines];
            uint32_t prefCount = 0;
            uint32_t fallCount = 0;
            for (uint32_t i = 0; i < adapter->copyEngineCount; ++i) {
                const NVRMCopyEngineCaps &c = adapter->copyEngineCaps[i];
                if (!c.isGrce) {
                    if (c.sysmemRead || c.sysmemWrite || c.supportsSysmem) {
                        preferredList[prefCount++] = c.engineType;
                    } else {
                        fallbackList[fallCount++] = c.engineType;
                    }
                }
            }
            if (prefCount > 0) {
                const uint32_t idx = __atomic_fetch_add(&adapter->asyncCopyEngineCursor, 1U, __ATOMIC_RELAXED);
                return preferredList[idx % prefCount];
            }
            if (fallCount > 0) {
                const uint32_t idx = __atomic_fetch_add(&adapter->asyncCopyEngineCursor, 1U, __ATOMIC_RELAXED);
                return fallbackList[idx % fallCount];
            }
        }
        return adapter->copyEngines[0];
    }
    return NV2080_ENGINE_TYPE_COPY0;
}

static NvU32 selectAsyncComputeEngine(NVRMOpenAdapter *adapter) {
    if (adapter != nullptr && adapter->info.asyncComputeSupported != 0 && adapter->grEngineCount > 1U) {
        const uint32_t idx = __atomic_fetch_add(&adapter->asyncComputeGrCursor, 1U, __ATOMIC_RELAXED);
        return adapter->grEngines[1U + (idx % (adapter->grEngineCount - 1U))];
    }
    if (adapter != nullptr && adapter->grEngineCount >= 1U) {
        return adapter->grEngines[0];
    }
    return NV2080_ENGINE_TYPE_GR0;
}

static NvU32 translateEngineType(NVRMOpenAdapter *adapter, uint32_t engineType) {
    switch (engineType) {
    case NVRM_ENGINE_COPY:
        return selectCopyEngine(adapter, true);
    case NVRM_ENGINE_NVDEC:
        return NV2080_ENGINE_TYPE_NVDEC0;
    case NVRM_ENGINE_NVENC:
        return NV2080_ENGINE_TYPE_NVENC0;
    case NVRM_ENGINE_ASYNC_COMPUTE:
        return selectAsyncComputeEngine(adapter);
    default:
        return NV2080_ENGINE_TYPE_GR0;
    }
}

static NvU32 translatePriorityToInterleave(uint32_t priorityLevel) {
    switch (priorityLevel) {
    case NVRM_CHANNEL_PRIORITY_HIGH:
        return NVA06C_CTRL_INTERLEAVE_LEVEL_HIGH;
    case NVRM_CHANNEL_PRIORITY_LOW:
        return NVA06C_CTRL_INTERLEAVE_LEVEL_LOW;
    default:
        return NVA06C_CTRL_INTERLEAVE_LEVEL_MEDIUM;
    }
}

static void applyTsgInterleaveLevel(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch) {
    if (adapter == nullptr || ch == nullptr || !adapter->rmClientReady || ch->hTsg == 0) {
        return;
    }
    NVA06C_CTRL_SET_INTERLEAVE_LEVEL_PARAMS ilParams {};
    ilParams.tsgInterleaveLevel = translatePriorityToInterleave(ch->priorityLevel);
    if (ilParams.tsgInterleaveLevel == NVA06C_CTRL_INTERLEAVE_LEVEL_HIGH && !os_is_administrator()) {
        ilParams.tsgInterleaveLevel = NVA06C_CTRL_INTERLEAVE_LEVEL_MEDIUM;
    }
    NV_STATUS st =
        rmControl(adapter->rmClient, ch->hTsg, NVA06C_CTRL_CMD_SET_INTERLEAVE_LEVEL, &ilParams, sizeof(ilParams));
    if (st != NV_OK && ilParams.tsgInterleaveLevel == NVA06C_CTRL_INTERLEAVE_LEVEL_HIGH) {
        ilParams.tsgInterleaveLevel = NVA06C_CTRL_INTERLEAVE_LEVEL_MEDIUM;
        (void)rmControl(adapter->rmClient, ch->hTsg, NVA06C_CTRL_CMD_SET_INTERLEAVE_LEVEL, &ilParams, sizeof(ilParams));
    }
}

static IOReturn bindChannelHwObjects(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch) {
    const NvHandle hClient = adapter->rmClient;
    const NvHandle hDevice = adapter->rmDevice;

    ch->hTsg = rmAllocHandle(adapter);
    NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS tsgParams {};
    tsgParams.hObjectError = ch->hErrorCtxDma;
    tsgParams.hVASpace = ch->hVaspace;
    tsgParams.engineType = ch->nvEngine;
    NV_STATUS tsgSt = rmAllocObj(hClient, hDevice, ch->hTsg, KEPLER_CHANNEL_GROUP_A, &tsgParams, sizeof(tsgParams));
    if (tsgSt != NV_OK) {
        ch->hTsg = 0;
    }

    const NvHandle chParent = (ch->hTsg != 0) ? ch->hTsg : hDevice;
    ch->hChannel = rmAllocHandle(adapter);
    NV_CHANNEL_ALLOC_PARAMS chParams {};
    chParams.hObjectError = ch->hErrorCtxDma;
    chParams.gpFifoOffset = ch->gpfifoGpuVa;
    chParams.gpFifoEntries = ch->gpfifoEntries;
    // TSG channels inherit hVASpace from the parent TSG; passing it explicitly is rejected by RM.
    chParams.hVASpace = (ch->hTsg != 0) ? 0U : ch->hVaspace;
    chParams.hUserdMemory[0] = ch->hUserdMem;
    chParams.userdOffset[0] = 0;
    chParams.engineType = ch->nvEngine;

    NV_STATUS st = rmAllocObj(hClient, chParent, ch->hChannel, ch->clsGpfifo, &chParams, sizeof(chParams));
    if (st != NV_OK && ch->hTsg != 0) {
        rmFreeObj(hClient, hDevice, ch->hTsg);
        ch->hTsg = 0;
        chParams.hVASpace = ch->hVaspace;
        st = rmAllocObj(hClient, hDevice, ch->hChannel, ch->clsGpfifo, &chParams, sizeof(chParams));
    }
    if (st != NV_OK) {
        NVRM_LOG("bindChannelHwObjects: GPFIFO class 0x%04X alloc failed (0x%x)", ch->clsGpfifo, st);
        ch->hChannel = 0;
        return kIOReturnNoResources;
    }

    if (ch->hTsg != 0) {
        NVA06C_CTRL_BIND_PARAMS tsgBind {};
        tsgBind.engineType = ch->nvEngine;
        st = rmControl(hClient, ch->hTsg, NVA06C_CTRL_CMD_BIND, &tsgBind, sizeof(tsgBind));
        if (st != NV_OK) {
            NVRM_LOG("bindChannelHwObjects: NVA06C_CTRL_CMD_BIND failed (0x%x)", st);
            return kIOReturnIOError;
        }
        applyTsgInterleaveLevel(adapter, ch);
        NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS tsgSched {};
        tsgSched.bEnable = NV_TRUE;
        st = rmControl(hClient, ch->hTsg, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, &tsgSched, sizeof(tsgSched));
        if (st != NV_OK) {
            NVRM_LOG("bindChannelHwObjects: NVA06C_CTRL_CMD_GPFIFO_SCHEDULE failed (0x%x)", st);
            return kIOReturnIOError;
        }
    } else {
        NVA06F_CTRL_BIND_PARAMS bindParams {};
        bindParams.engineType = ch->nvEngine;
        st = rmControl(hClient, ch->hChannel, NVA06F_CTRL_CMD_BIND, &bindParams, sizeof(bindParams));
        if (st != NV_OK) {
            NVRM_LOG("bindChannelHwObjects: NVA06F_CTRL_CMD_BIND failed (0x%x)", st);
            return kIOReturnIOError;
        }

        NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS schedParams {};
        schedParams.bEnable = NV_TRUE;
        st = rmControl(hClient, ch->hChannel, NVA06F_CTRL_CMD_GPFIFO_SCHEDULE, &schedParams, sizeof(schedParams));
        if (st != NV_OK) {
            NVRM_LOG("bindChannelHwObjects: NVA06F_CTRL_CMD_GPFIFO_SCHEDULE failed (0x%x)", st);
            return kIOReturnIOError;
        }
    }

    // Blackwell uses a static work-submit token from GET_WORK_SUBMIT_TOKEN without notifier updates.
    ch->workSubmitTokenNotif = nullptr;
    if (ch->clsGpfifo < BLACKWELL_CHANNEL_GPFIFO_A) {
        NVC36F_CTRL_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX_PARAMS notifIdx {};
        notifIdx.index = NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN;
        if (rmControl(hClient,
                      ch->hChannel,
                      NVC36F_CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX,
                      &notifIdx,
                      sizeof(notifIdx)) == NV_OK) {
            auto *notifs = static_cast<volatile NvNotification *>(ch->errorCpuAddr);
            ch->workSubmitTokenNotif = &notifs[NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN].info32;
        }
    }

    NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS tokenParams {};
    st = rmControl(
        hClient, ch->hChannel, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN, &tokenParams, sizeof(tokenParams));
    if (st != NV_OK) {
        NVRM_LOG("bindChannelHwObjects: GET_WORK_SUBMIT_TOKEN failed (0x%x)", st);
        return kIOReturnIOError;
    }
    ch->doorbellToken = tokenParams.workSubmitToken;

    if (adapter->rmUsermodeMap != nullptr) {
        ch->doorbellCpuAddr = reinterpret_cast<volatile uint32_t *>(static_cast<uint8_t *>(adapter->rmUsermodeMap) +
                                                                    NVC361_NOTIFY_CHANNEL_PENDING);
    }

    uint32_t engClasses[3] {};
    uint32_t engCount = 0;
    if (ch->engineType == NVRM_ENGINE_GR) {
        if (adapter->info.classes.clsEng3D != 0)
            engClasses[engCount++] = adapter->info.classes.clsEng3D;
        if (adapter->info.classes.clsCompute != 0)
            engClasses[engCount++] = adapter->info.classes.clsCompute;
        if (adapter->info.classes.clsCopy != 0)
            engClasses[engCount++] = adapter->info.classes.clsCopy;
    } else if (ch->engineType == NVRM_ENGINE_ASYNC_COMPUTE) {
        if (adapter->info.classes.clsCompute != 0)
            engClasses[engCount++] = adapter->info.classes.clsCompute;
        if (adapter->info.classes.clsCopy != 0)
            engClasses[engCount++] = adapter->info.classes.clsCopy;
    } else if (ch->engineType == NVRM_ENGINE_COPY && adapter->info.classes.clsCopy != 0) {
        engClasses[engCount++] = adapter->info.classes.clsCopy;
    } else if (ch->engineType == NVRM_ENGINE_NVDEC && adapter->info.classes.clsNvdec != 0) {
        engClasses[engCount++] = adapter->info.classes.clsNvdec;
    } else if (ch->engineType == NVRM_ENGINE_NVENC && adapter->info.classes.clsNvenc != 0) {
        engClasses[engCount++] = adapter->info.classes.clsNvenc;
    }

    ch->engineObjCount = 0;
    for (uint32_t i = 0; i < engCount && ch->engineObjCount < 4U; ++i) {
        const NvHandle hEng = rmAllocHandle(adapter);
        NV_STATUS engSt = NV_ERR_GENERIC;
        if (engClasses[i] == adapter->info.classes.clsCopy) {
            static const NvU32 kFallbackCopyEngines[] {
                NV2080_ENGINE_TYPE_COPY0,
                NV2080_ENGINE_TYPE_COPY1,
                NV2080_ENGINE_TYPE_COPY2,
            };
            const uint32_t *copyList = (adapter->copyEngineCount > 0) ? adapter->copyEngines : kFallbackCopyEngines;
            const uint32_t copyCount =
                (adapter->copyEngineCount > 0)
                    ? adapter->copyEngineCount
                    : static_cast<uint32_t>(sizeof(kFallbackCopyEngines) / sizeof(kFallbackCopyEngines[0]));

            if (ch->engineType == 1) {
                NVB0B5_ALLOCATION_PARAMETERS ceParams {};
                ceParams.version = NVB0B5_ALLOCATION_PARAMETERS_VERSION_1;
                ceParams.engineType = ch->nvEngine;
                engSt = rmAllocObj(hClient, ch->hChannel, hEng, engClasses[i], &ceParams, sizeof(ceParams));
            }
            for (uint32_t c = 0; engSt != NV_OK && c < copyCount; ++c) {
                NVB0B5_ALLOCATION_PARAMETERS ceParams {};
                ceParams.version = NVB0B5_ALLOCATION_PARAMETERS_VERSION_1;
                ceParams.engineType = copyList[c];
                engSt = rmAllocObj(hClient, ch->hChannel, hEng, engClasses[i], &ceParams, sizeof(ceParams));
            }
        } else {
            engSt = rmAllocObj(hClient, ch->hChannel, hEng, engClasses[i], nullptr, 0);
        }
        if (engSt == NV_OK) {
            ch->hEngineObjs[ch->engineObjCount++] = hEng;
        } else {
            NVRM_LOG("bindChannelHwObjects: failed to allocate engine class 0x%x (0x%x)", engClasses[i], engSt);
            if (engClasses[i] != adapter->info.classes.clsCopy || ch->engineType == 1) {
                return kIOReturnIOError;
            }
        }
    }
    return kIOReturnSuccess;
}

IOReturn rmChannelAlloc(NVRMOpenAdapter *adapter,
                        const NVRMChannelCreateParams *params,
                        NVRMChannelHandle **outChannel,
                        NVRMChannelInfo *outInfo) {
    if (adapter == nullptr || params == nullptr || outChannel == nullptr || outInfo == nullptr) {
        return kIOReturnBadArgument;
    }
    *outChannel = nullptr;
    memset(outInfo, 0, sizeof(*outInfo));

    if (!adapter->rmClientReady) {
        return kIOReturnNotReady;
    }

    if (params->vaspace ? (!params->vaspace->hVirtMem || !params->vaspace->hVASpace) : !adapter->rmDefaultVirtMem) {
        return kIOReturnNotReady;
    }

    const uint32_t entries =
        (params->gpfifoEntries >= 64U && (params->gpfifoEntries & (params->gpfifoEntries - 1U)) == 0)
            ? params->gpfifoEntries
            : 1024U;
    const uint64_t gpfifoBytes = ((static_cast<uint64_t>(entries) * 8ULL) + 4095ULL) & ~4095ULL;
    const uint64_t totalPbBytes = gpfifoBytes + kChannelPushbufBytes;

    auto *ch = static_cast<NVRMChannelHandle *>(IOMallocZero(sizeof(NVRMChannelHandle)));
    if (ch == nullptr) {
        return kIOReturnNoMemory;
    }
    ch->adapter = adapter;
    ch->vaspace = params->vaspace;
    rmVaspaceRetain(ch->vaspace);
    ch->gpfifoEntries = entries;
    ch->clsGpfifo = adapter->info.classes.clsGpfifo;

    const NvHandle hClient = adapter->rmClient;
    const NvHandle hDevice = adapter->rmDevice;
    const NvHandle hVaspace = (params->vaspace != nullptr) ? params->vaspace->hVASpace : 0;
    const NvHandle hVirtCtx = params->vaspace ? params->vaspace->hVirtMem : adapter->rmDefaultVirtMem;
    ch->hVirtCtx = hVirtCtx;
    ch->hVaspace = hVaspace;
    ch->engineType = params->engineType;
    ch->priorityLevel = NVRM_CHANNEL_PRIORITY_MEDIUM;

    ch->hErrorMem = rmAllocHandle(adapter);
    NvU64 errLimit = kErrorNotifierBytes - 1ULL;
    void *errCpu = nullptr;
    NV_STATUS st = rmAllocMem64(hClient,
                                hDevice,
                                ch->hErrorMem,
                                NV01_MEMORY_SYSTEM,
                                DRF_DEF(OS02, _FLAGS, _PHYSICALITY, _NONCONTIGUOUS) |
                                    DRF_DEF(OS02, _FLAGS, _LOCATION, _PCI) |
                                    DRF_DEF(OS02, _FLAGS, _COHERENCY, _CACHED) |
                                    DRF_DEF(OS02, _FLAGS, _KERNEL_MAPPING, _MAP),
                                &errCpu,
                                &errLimit);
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

    st = rmMapMemDma(hClient,
                     hDevice,
                     hVirtCtx,
                     ch->hErrorMem,
                     0,
                     kErrorNotifierBytes,
                     DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_WRITE) | DRF_DEF(OS46, _FLAGS, _CACHE_SNOOP, _ENABLE),
                     &ch->errorGpuVa);
    if (st != NV_OK) {
        rmChannelFree(adapter, ch);
        return kIOReturnIOError;
    }

    ch->hErrorCtxDma = rmAllocHandle(adapter);
    st = rmAllocCtxDma(hClient,
                       ch->hErrorCtxDma,
                       NV01_CONTEXT_DMA,
                       DRF_DEF(OS03, _FLAGS, _ACCESS, _READ_WRITE) | DRF_DEF(OS03, _FLAGS, _HASH_TABLE, _DISABLE),
                       ch->hErrorMem,
                       0,
                       kErrorNotifierBytes - 1ULL);
    if (st != NV_OK) {
        rmChannelFree(adapter, ch);
        return kIOReturnIOError;
    }

    ch->hPushbufMem = rmAllocHandle(adapter);
    NvU64 pbLimit = totalPbBytes - 1ULL;
    void *pbCpu = nullptr;
    st = rmAllocMem64(hClient,
                      hDevice,
                      ch->hPushbufMem,
                      NV01_MEMORY_SYSTEM,
                      DRF_DEF(OS02, _FLAGS, _PHYSICALITY, _NONCONTIGUOUS) |
                          DRF_DEF(OS02, _FLAGS, _LOCATION, _PCI) |
                          DRF_DEF(OS02, _FLAGS, _COHERENCY, _WRITE_COMBINE) |
                          DRF_DEF(OS02, _FLAGS, _KERNEL_MAPPING, _MAP),
                      &pbCpu,
                      &pbLimit);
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
        NV_MEMORY_ALLOCATION_PARAMS virtAlloc {};
        virtAlloc.owner = 0x4E564348U;
        virtAlloc.type = NVOS32_TYPE_IMAGE;
        virtAlloc.size = totalPbBytes;
        virtAlloc.alignment = kExtendedBaseAlign;
        virtAlloc.hVASpace = hVaspace;
        virtAlloc.flags = NVOS32_ALLOC_FLAGS_VIRTUAL | NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;
        if (rmAllocObj(hClient, hDevice, ch->hPushbufVirt, NV50_MEMORY_VIRTUAL, &virtAlloc, sizeof(virtAlloc)) ==
            NV_OK) {
            pbGpuVa = virtAlloc.offset;
        } else {
            ch->hPushbufVirt = 0;
        }
    }

    NvU32 pbMapFlags = DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_WRITE) | DRF_DEF(OS46, _FLAGS, _CACHE_SNOOP, _ENABLE);
    if (pbGpuVa != 0) {
        pbMapFlags |= DRF_DEF(OS46, _FLAGS, _DMA_OFFSET_FIXED, _TRUE);
    }
    st = rmMapMemDma(hClient, hDevice, hVirtCtx, ch->hPushbufMem, 0, totalPbBytes, pbMapFlags, &pbGpuVa);
    if (st != NV_OK) {
        rmChannelFree(adapter, ch);
        return kIOReturnIOError;
    }

    ch->pushbufBaseGpuVa = pbGpuVa;
    ch->gpfifoGpuVa = pbGpuVa;
    ch->gpfifoCpuAddr = pbCpu;
    ch->pushbufGpuVa = pbGpuVa + gpfifoBytes;
    ch->pushbufCpuAddr = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(pbCpu) + gpfifoBytes);
    ch->pushbufDwords = kChannelPushbufBytes / sizeof(uint32_t);

    // USERD lives in persistent uncached VIDMEM (sizeof(Nvc46fControl) == 512 bytes).
    ch->hUserdMem = rmAllocHandle(adapter);
    NV_MEMORY_ALLOCATION_PARAMS userdParams {};
    userdParams.owner = 0x4E565544U;
    userdParams.type = NVOS32_TYPE_DMA;
    userdParams.size = sizeof(Nvc46fControl);
    userdParams.alignment = sizeof(Nvc46fControl);
    userdParams.flags = NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE |
                        NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM |
                        NVOS32_ALLOC_FLAGS_FORCE_MEM_GROWS_DOWN;
    userdParams.attr = DRF_DEF(OS32, _ATTR, _LOCATION, _VIDMEM) |
                       DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _4KB) |
                       DRF_DEF(OS32, _ATTR, _COHERENCY, _UNCACHED);
    st = rmAllocObj(hClient, hDevice, ch->hUserdMem, NV01_MEMORY_LOCAL_USER, &userdParams, sizeof(userdParams));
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

    ch->nvEngine = translateEngineType(adapter, params->engineType);
    const IOReturn bindRc = bindChannelHwObjects(adapter, ch);
    if (bindRc != kIOReturnSuccess) {
        rmChannelFree(adapter, ch);
        return bindRc;
    }

    outInfo->gpfifoGpuVa = ch->gpfifoGpuVa;
    outInfo->gpfifoCpuAddr = ch->gpfifoCpuAddr;
    outInfo->gpfifoEntries = ch->gpfifoEntries;
    outInfo->doorbellToken = ch->doorbellToken;
    outInfo->userdCpuAddr = ch->userdCpuAddr;
    outInfo->doorbellCpuAddr = ch->doorbellCpuAddr;
    outInfo->workSubmitTokenNotif = ch->workSubmitTokenNotif;
    outInfo->pushbufGpuVa = ch->pushbufGpuVa;
    outInfo->pushbufCpuAddr = ch->pushbufCpuAddr;
    outInfo->pushbufDwords = ch->pushbufDwords;
    outInfo->clsGpfifo = ch->clsGpfifo;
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
            rmFreeObj(hClient, (ch->hTsg != 0) ? ch->hTsg : hDevice, ch->hChannel);
        }
        if (ch->hTsg != 0) {
            rmFreeObj(hClient, hDevice, ch->hTsg);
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
    rmVaspaceFree(ch->adapter, ch->vaspace);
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

bool rmChannelGetError(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch, uint32_t *outErrorCode) {
    (void)adapter;
    if (ch == nullptr || ch->errorCpuAddr == nullptr) {
        return false;
    }
    auto *notifs = static_cast<volatile NvNotification *>(ch->errorCpuAddr);
    const volatile NvNotification &err = notifs[NV_CHANNELGPFIFO_NOTIFICATION_TYPE_ERROR];
    const uint32_t info32 = err.info32;
    const uint16_t status = err.status;
    if (info32 == 0 && status == 0) {
        return false;
    }
    if (outErrorCode != nullptr) {
        *outErrorCode = (info32 != 0) ? info32 : static_cast<uint32_t>(status);
    }
    return true;
}

IOReturn rmChannelReset(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch, uint32_t resetReason, uint32_t *outGpGet) {
    if (adapter == nullptr || ch == nullptr) {
        return kIOReturnBadArgument;
    }
    if (!adapter->rmClientReady) {
        return kIOReturnNotReady;
    }

    const NvHandle hClient = adapter->rmClient;
    const NvHandle hDevice = adapter->rmDevice;

    if (ch->hChannel != 0) {
#ifdef DEBUG
        uint32_t rcErrCode = 0;
        if (rmChannelGetError(adapter, ch, &rcErrCode) && rcErrCode == 31U) {
            auto *faultInfo = static_cast<NV906F_CTRL_GET_MMU_FAULT_INFO_PARAMS *>(
                IOMallocZero(sizeof(NV906F_CTRL_GET_MMU_FAULT_INFO_PARAMS)));
            if (faultInfo != nullptr) {
                const NV_STATUS fiSt =
                    rmControl(hClient, ch->hChannel, NV906F_CTRL_CMD_GET_MMU_FAULT_INFO, faultInfo, sizeof(*faultInfo));
                if (fiSt == NV_OK) {
                    faultInfo->faultString[NV906F_CTRL_MMU_FAULT_STRING_LEN - 1] = '\0';
                    const uint64_t faultAddr =
                        (static_cast<uint64_t>(faultInfo->addrHi) << 32) | static_cast<uint64_t>(faultInfo->addrLo);
                    NVRM_LOG("rmChannelReset: Xid 31 MMU fault ch=0x%x eng=%u addr=0x%llx type=%u (%s) csVA=0x%llx "
                             "psVA=0x%llx vsVA=0x%llx",
                             ch->hChannel,
                             ch->nvEngine,
                             static_cast<unsigned long long>(faultAddr),
                             faultInfo->faultType,
                             faultInfo->faultString,
                             static_cast<unsigned long long>(
                                 faultInfo->shaderProgramVA[NV906F_CTRL_MMU_FAULT_SHADER_TYPE_COMPUTE]),
                             static_cast<unsigned long long>(
                                 faultInfo->shaderProgramVA[NV906F_CTRL_MMU_FAULT_SHADER_TYPE_PIXEL]),
                             static_cast<unsigned long long>(
                                 faultInfo->shaderProgramVA[NV906F_CTRL_MMU_FAULT_SHADER_TYPE_VERTEX]));
                } else {
                    NVRM_LOG("rmChannelReset: Xid 31 GET_MMU_FAULT_INFO failed (0x%x) ch=0x%x eng=%u",
                             fiSt,
                             ch->hChannel,
                             ch->nvEngine);
                }
                IOFree(faultInfo, sizeof(*faultInfo));
            }
        }
#endif
        NV906F_CTRL_CMD_RESET_CHANNEL_PARAMS resetParams {};
        resetParams.engineID = ch->nvEngine;
        resetParams.subdeviceInstance = adapter->rmSubDeviceInstance;
        resetParams.resetReason = (resetReason < NV906F_CTRL_CMD_RESET_CHANNEL_REASON_ENUM_MAX)
                                      ? resetReason
                                      : NV906F_CTRL_CMD_RESET_CHANNEL_REASON_DEFAULT;
        (void)rmControl(hClient, ch->hChannel, NV906F_CTRL_CMD_RESET_CHANNEL, &resetParams, sizeof(resetParams));

        for (uint32_t i = 0; i < ch->engineObjCount; ++i) {
            rmFreeObj(hClient, ch->hChannel, ch->hEngineObjs[i]);
            ch->hEngineObjs[i] = 0;
        }
        ch->engineObjCount = 0;
        rmFreeObj(hClient, (ch->hTsg != 0) ? ch->hTsg : hDevice, ch->hChannel);
        ch->hChannel = 0;
    }
    if (ch->hTsg != 0) {
        rmFreeObj(hClient, hDevice, ch->hTsg);
        ch->hTsg = 0;
    }

    ch->workSubmitTokenNotif = nullptr;
    if (ch->errorCpuAddr != nullptr) {
        memset(ch->errorCpuAddr, 0, kErrorNotifierBytes);
    }
    if (ch->userdCpuAddr != nullptr) {
        const size_t userdDwords = sizeof(Nvc46fControl) / sizeof(uint32_t);
        for (size_t i = 0; i < userdDwords; ++i) {
            ch->userdCpuAddr[i] = 0U;
        }
        __asm__ __volatile__("sfence" ::: "memory");
    }

    // GSP-RM permanently isolates RC-faulted channels; recreate hardware channel and engine objects in place.
    const IOReturn bindRc = bindChannelHwObjects(adapter, ch);
    if (outGpGet != nullptr) {
        // NV_RAMUSERD_GP_GET is at byte offset 0x88 (dword 0x22).
        *outGpGet = (bindRc == kIOReturnSuccess && ch->userdCpuAddr != nullptr) ? ch->userdCpuAddr[0x22] : 0U;
    }
    if (bindRc != kIOReturnSuccess) {
        NVRM_LOG("rmChannelReset: failed to recreate channel hardware objects (0x%x)", bindRc);
        return bindRc;
    }
    return kIOReturnSuccess;
}

IOReturn rmChannelSetPriority(NVRMOpenAdapter *adapter, NVRMChannelHandle *ch, uint32_t priorityLevel) {
    if (adapter == nullptr || ch == nullptr) {
        return kIOReturnBadArgument;
    }
    if (!adapter->rmClientReady) {
        return kIOReturnNotReady;
    }
    ch->priorityLevel = (priorityLevel <= NVRM_CHANNEL_PRIORITY_HIGH) ? priorityLevel : NVRM_CHANNEL_PRIORITY_MEDIUM;
    applyTsgInterleaveLevel(adapter, ch);
    return kIOReturnSuccess;
}

IOReturn rmReadPtimer(NVRMOpenAdapter *adapter, uint64_t *outGpuNs) {
    if (adapter == nullptr || outGpuNs == nullptr) {
        return kIOReturnBadArgument;
    }
    *outGpuNs = 0;
    if (!adapter->rmClientReady || adapter->suspended) {
        return kIOReturnNotReady;
    }

    const volatile uint32_t *time0 = nullptr;
    const volatile uint32_t *time1 = nullptr;
    if (adapter->rmUsermodeMap != nullptr) {
        // NVC361_TIME_0 (0x80) and NVC361_TIME_1 (0x84) mirror hardware PTIMER across Turing through Blackwell.
        auto *um = static_cast<const uint8_t *>(adapter->rmUsermodeMap);
        time0 = reinterpret_cast<const volatile uint32_t *>(um + NVC361_TIME_0);
        time1 = reinterpret_cast<const volatile uint32_t *>(um + NVC361_TIME_1);
    } else if (adapter->nv.regs != nullptr && adapter->nv.regs->map != nullptr) {
        auto *regs = reinterpret_cast<const uint8_t *>(adapter->nv.regs->map);
        time0 = reinterpret_cast<const volatile uint32_t *>(regs + 0x00009400U);
        time1 = reinterpret_cast<const volatile uint32_t *>(regs + 0x00009410U);
    } else {
        return kIOReturnNotReady;
    }

    uint32_t hi1 = 0;
    uint32_t lo = 0;
    uint32_t hi2 = 0;
    for (uint32_t tries = 0; tries < 8U; ++tries) {
        hi1 = *time1;
        lo = *time0;
        hi2 = *time1;
        if (hi1 == hi2) {
            break;
        }
    }
    *outGpuNs = (static_cast<uint64_t>(hi1) << 32) | static_cast<uint64_t>(lo);
    return kIOReturnSuccess;
}

static enum NvKmsSurfaceMemoryFormat translatePixelFormat(uint32_t fmt) {
    switch (fmt) {
    case 1:
        return NvKmsSurfaceMemoryFormatX8R8G8B8;
    case 2:
        return NvKmsSurfaceMemoryFormatA2B10G10R10;
    default:
        return NvKmsSurfaceMemoryFormatA8R8G8B8;
    }
}

IOReturn nvkmsDisplayFlip(NVRMOpenAdapter *adapter, const NVRMDisplayFlipRequest *req) {
    if (adapter == nullptr || req == nullptr || req->headIndex >= NVKMS_KAPI_MAX_HEADS) {
        return kIOReturnBadArgument;
    }
    if (!adapter->nvkmsKapiReady || adapter->nvkmsKapiDevice == nullptr || req->headIndex >= adapter->numHwHeads) {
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

    const bool commit = ((req->flags & NVRM_DISPLAY_FLIP_FLAG_COMMIT) != 0);
    const bool tearing = ((req->flags & NVRM_DISPLAY_FLIP_FLAG_TEARING) != 0);
    const bool blockLinear = ((req->flags & NVRM_DISPLAY_FLIP_FLAG_BLOCK_LINEAR) != 0);
    const uint32_t log2GobsY = (req->flags >> NVRM_DISPLAY_FLIP_LOG2_Y_SHIFT) & NVRM_DISPLAY_FLIP_LOG2_Y_MASK;

    struct NvKmsKapiMemory *newMem = nullptr;
    struct NvKmsKapiSurface *newSurf = nullptr;
    bool ownsNewMem = false;
    bool ownsNewSurf = false;

    if (req->rmMemory != nullptr &&
        req->rmMemory->rmOwned &&
        req->rmMemory->hMemory != 0 &&
        kapi.importMemory != nullptr) {
        nv_file_private_t *exportNvfp = nullptr;
        const NvS32 exportFd = allocKernelExportFd(&exportNvfp);
        if (exportFd >= 0 && exportNvfp != nullptr) {
            NV0000_CTRL_OS_UNIX_EXPORT_OBJECT_TO_FD_PARAMS expParams {};
            expParams.fd = exportFd;
            expParams.object.type = NV0000_CTRL_OS_UNIX_EXPORT_OBJECT_TYPE_RM;
            expParams.object.data.rmObject.hDevice = adapter->rmDevice;
            expParams.object.data.rmObject.hParent = adapter->rmDevice;
            expParams.object.data.rmObject.hObject = req->rmMemory->hMemory;
            if (rmControl(adapter->rmClient,
                          adapter->rmClient,
                          NV0000_CTRL_CMD_OS_UNIX_EXPORT_OBJECT_TO_FD,
                          &expParams,
                          sizeof(expParams)) == NV_OK) {
                struct NvKmsKapiPrivImportMemoryParams impParams {};
                impParams.memFd = exportFd;
                impParams.surfaceParams.layout =
                    blockLinear ? NvKmsSurfaceMemoryLayoutBlockLinear : NvKmsSurfaceMemoryLayoutPitch;
                if (blockLinear) {
                    impParams.surfaceParams.blockLinear.log2GobsPerBlock.y = log2GobsY;
                    impParams.surfaceParams.blockLinear.pitchInBlocks = (req->pitch >> 6);
                }
                if (adapter->displayFlipLock != nullptr) {
                    IOLockLock(adapter->displayFlipLock);
                }
                setKernelKapiCopyinRange(&impParams, sizeof(impParams));
                newMem = kapi.importMemory(dev,
                                           req->rmMemory->sizeBytes,
                                           static_cast<NvU64>(reinterpret_cast<uintptr_t>(&impParams)),
                                           sizeof(impParams));
                clearKernelKapiCopyinRange();
                if (adapter->displayFlipLock != nullptr) {
                    IOLockUnlock(adapter->displayFlipLock);
                }
                if (newMem != nullptr) {
                    ownsNewMem = true;
                }
            }
            rm_cleanup_file_private(nullptr, getControlState(), exportNvfp);
            releaseKernelExportFd(exportFd);
        }
    }

    if (newMem == nullptr &&
        req->pagePhysAddrs != nullptr &&
        req->pageCount > 0 &&
        kapi.getSystemMemoryHandleFromSgt != nullptr) {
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
        imp->refCount = 1;

        const NvU32 limitBytes = static_cast<NvU32>((static_cast<uint64_t>(req->pageCount) << 12) - 1ULL);
        newMem = kapi.getSystemMemoryHandleFromSgt(dev, NV_PTR_TO_NvP64(imp), NvP64_NULL, limitBytes);
        releaseSgtImport(imp);
        if (newMem == nullptr) {
            return kIOReturnNoMemory;
        }
        ownsNewMem = true;
    } else if (newMem == nullptr && head.scanoutMem != nullptr) {
        newMem = head.scanoutMem;
    } else if (newMem == nullptr) {
        return kIOReturnNotReady;
    }

    const uint32_t width = (req->width != 0) ? req->width : head.activeMode.timings.hVisible;
    const uint32_t height = (req->height != 0) ? req->height : head.activeMode.timings.vVisible;
    const uint32_t pitch = (req->pitch != 0) ? req->pitch : ((width * 4U + 255U) & ~255U);

    if (ownsNewMem) {
        struct NvKmsKapiCreateSurfaceParams surfParams {};
        surfParams.planes[0].memory = newMem;
        surfParams.planes[0].offset = 0;
        surfParams.planes[0].pitch = pitch;
        surfParams.width = width;
        surfParams.height = height;
        surfParams.format = translatePixelFormat(req->pixelFormat);
        surfParams.explicit_layout = NV_TRUE;
        surfParams.layout = (blockLinear && req->rmMemory != nullptr) ? NvKmsSurfaceMemoryLayoutBlockLinear
                                                                      : NvKmsSurfaceMemoryLayoutPitch;
        if (surfParams.layout == NvKmsSurfaceMemoryLayoutBlockLinear) {
            surfParams.log2GobsPerBlockY = log2GobsY;
        }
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
    auto *reply =
        static_cast<struct NvKmsKapiModeSetReplyConfig *>(IOMallocZero(sizeof(struct NvKmsKapiModeSetReplyConfig)));
    if (cfg == nullptr || reply == nullptr) {
        if (cfg != nullptr)
            IOFree(cfg, sizeof(struct NvKmsKapiRequestedModeSetConfig));
        if (reply != nullptr)
            IOFree(reply, sizeof(struct NvKmsKapiModeSetReplyConfig));
        if (ownsNewSurf)
            kapi.destroySurface(dev, newSurf);
        if (ownsNewMem && kapi.freeMemory != nullptr)
            kapi.freeMemory(dev, newMem);
        return kIOReturnNoMemory;
    }

    cfg->headsMask = (1U << req->headIndex);
    struct NvKmsKapiHeadRequestedConfig &hc = cfg->headRequestedConfig[req->headIndex];
    hc.modeSetConfig.bActive = NV_TRUE;
    hc.modeSetConfig.numDisplays = 1;
    hc.modeSetConfig.displays[0] = head.activeDisplay;
    hc.modeSetConfig.mode = head.activeMode;

    struct NvKmsKapiLayerRequestedConfig &primary = hc.layerRequestedConfig[NVKMS_KAPI_LAYER_PRIMARY_IDX];
    primary.config.surface = newSurf;
    primary.config.compParams.compMode = NVKMS_COMPOSITION_BLENDING_MODE_OPAQUE;
    primary.config.minPresentInterval = tearing ? 0 : 1;
    primary.config.tearing = tearing ? NV_TRUE : NV_FALSE;
    primary.config.srcX = 0;
    primary.config.srcY = 0;
    primary.config.srcWidth = static_cast<NvU16>(width);
    primary.config.srcHeight = static_cast<NvU16>(height);
    primary.config.dstX = 0;
    primary.config.dstY = 0;
    primary.config.dstWidth = static_cast<NvU16>(head.activeMode.timings.hVisible);
    primary.config.dstHeight = static_cast<NvU16>(head.activeMode.timings.vVisible);
    primary.flags.surfaceChanged = NV_TRUE;
    primary.flags.srcXYChanged = NV_TRUE;
    primary.flags.srcWHChanged = NV_TRUE;
    primary.flags.dstXYChanged = NV_TRUE;
    primary.flags.dstWHChanged = NV_TRUE;

    const NvBool ok = kapi.applyModeSetConfig(dev, cfg, reply, commit ? NV_TRUE : NV_FALSE);

    IOFree(cfg, sizeof(struct NvKmsKapiRequestedModeSetConfig));
    IOFree(reply, sizeof(struct NvKmsKapiModeSetReplyConfig));

    if (!ok) {
        if (ownsNewSurf)
            kapi.destroySurface(dev, newSurf);
        if (ownsNewMem && kapi.freeMemory != nullptr)
            kapi.freeMemory(dev, newMem);
        return kIOReturnIOError;
    }

    if (commit && ownsNewSurf) {
        // Keep the prior scanout surface alive in retireSurf until display HW switches off it at VBlank.
        struct NvKmsKapiSurface *dropSurf = nullptr;
        struct NvKmsKapiMemory *dropMem = nullptr;
        if (adapter->displayFlipLock != nullptr) {
            IOLockLock(adapter->displayFlipLock);
        }
        dropSurf = head.retireSurf;
        dropMem = head.retireMem;
        head.retireSurf = head.flipSurf;
        head.retireMem = head.flipMem;
        head.flipSurf = newSurf;
        head.flipMem = newMem;
        if (adapter->displayFlipLock != nullptr) {
            IOLockUnlock(adapter->displayFlipLock);
        }
        if (dropSurf != nullptr) {
            kapi.destroySurface(dev, dropSurf);
        }
        if (dropMem != nullptr && kapi.freeMemory != nullptr) {
            kapi.freeMemory(dev, dropMem);
        }
    } else {
        if (ownsNewSurf)
            kapi.destroySurface(dev, newSurf);
        if (ownsNewMem && kapi.freeMemory != nullptr)
            kapi.freeMemory(dev, newMem);
    }

    return kIOReturnSuccess;
}

bool nvkmsDisplayIsFlipPending(NVRMOpenAdapter *adapter, uint32_t headIndex) {
    if (adapter == nullptr ||
        headIndex >= NVKMS_KAPI_MAX_HEADS ||
        headIndex >= adapter->numHwHeads ||
        !adapter->nvkmsKapiReady ||
        adapter->nvkmsKapiDevice == nullptr) {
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
    if (pending == NV_FALSE) {
        struct NvKmsKapiSurface *dropSurf = nullptr;
        struct NvKmsKapiMemory *dropMem = nullptr;
        if (adapter->displayFlipLock != nullptr) {
            IOLockLock(adapter->displayFlipLock);
        }
        NVRMHeadDisplayState &head = adapter->heads[headIndex];
        dropSurf = head.retireSurf;
        dropMem = head.retireMem;
        head.retireSurf = nullptr;
        head.retireMem = nullptr;
        if (adapter->displayFlipLock != nullptr) {
            IOLockUnlock(adapter->displayFlipLock);
        }
        if (dropSurf != nullptr && kapi.destroySurface != nullptr) {
            kapi.destroySurface(adapter->nvkmsKapiDevice, dropSurf);
        }
        if (dropMem != nullptr && kapi.freeMemory != nullptr) {
            kapi.freeMemory(adapter->nvkmsKapiDevice, dropMem);
        }
    }
    return (pending != NV_FALSE);
}

}
