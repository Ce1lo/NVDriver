//
// ioaccel_types.hpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef nvgeforce_ioaccel_types_hpp
#define nvgeforce_ioaccel_types_hpp

#include <stdint.h>
#include <libkern/OSBase.h>
#include <libkern/c++/OSObject.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/IODMACommand.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <IOKit/graphics/IOAccelerator.h>
#include <IOKit/graphics/IOFramebuffer.h>

#ifndef APPLE_KEXT_OVERRIDE
#define APPLE_KEXT_OVERRIDE override
#endif

class IOSurface;

class IOGraphicsAccelerator2;
class IOAccelSubmitter2;
class IOAccelCommandQueue;
class IOAccelChannel2;
class IOAccelFIFOChannel2;
class IOAccelEventMachine2;
class IOAccelEventMachineFast2;
class IOAccelFenceMachine;
class IOAccelDisplayMachine;
class IOAccelDisplayPipe;
class IOAccelDisplayPipeTransaction2;
class IOAccelShared2;
class IOAccelSharedUserClient2;
class IOAccelResource2;
class IOAccelMemoryMap;
class IOAccelTask;
class IOAccelContext2;
class IOAccelVideoContext2;
class IOAccelSurface;
class IOAccelDevice2;

struct APPLE_KEXT_OVERRIDE;
struct Fn;
struct IOAccel2DContext2;
struct IOAccelAllocationInfo;
struct IOAccelBlockFence;
struct IOAccelCLContext2;
struct IOAccelClientSharedRO;
struct IOAccelClientSharedRW;
struct IOAccelCommandDescriptor;
struct IOAccelCommandStreamInfo;
struct IOAccelConfig;
struct IOAccelContextConfig;
struct IOAccelContextGetDataBufferIn;
struct IOAccelContextGetDataBufferOut;
struct IOAccelDeviceRegion;
struct IOAccelDeviceShmem;
struct IOAccelDisplayPipeScaler;
struct IOAccelDrawable2;
struct IOAccelEventFence;
struct IOAccelEventQueue;
struct IOAccelGLContext2;
struct IOAccelGetResourceInfoReturnData;
struct IOAccelMemory;
struct IOAccelNewResourceArgs;
struct IOAccelRemoteMemory;
struct IOAccelResourcePrivate;
struct IOAccelSegmentResourceListHeader;
struct IOAccelSidebandBufferHeader;
struct IOAccelStatistics2;
struct IOAccelSysMemory;
struct IOAccelVidMemory;
struct IORangeAllocator;
struct IOSleep;
struct OSSet;

enum IOAccelStereoMode : int32_t { IOAccelStereoMode_Default = 0 };
enum eIOAccelCommandQueuePriority : int32_t { eIOAccelCommandQueuePriority_Default = 0 };
enum eIOAccelSurfaceShapeBits : int32_t { eIOAccelSurfaceShapeBits_Default = 0 };
enum eLockType : int32_t { eLockType_Default = 0 };

struct IOAccelKernelCommand {
    uint32_t type; // < 0x10000: family, >= 0x10000: vendor-private
    uint32_t size; // total bytes including header (>= 8, 4-byte aligned)
};
static_assert(sizeof(IOAccelKernelCommand) == 8, "IOAccelKernelCommand must be 8 bytes");

struct IOAccelSegmentResourceList {
    uint32_t _reserved0;
    uint32_t _reserved1;
    uint32_t _reserved2;
    uint32_t resourceCount;
    IOAccelResource2** resources;
};

// Terminated by stampIndex == -1.
struct IOAccelEventEntry {
    int32_t  stampIndex;
    uint32_t targetStamp;
};
static_assert(sizeof(IOAccelEventEntry) == 8, "IOAccelEventEntry must be 8 bytes");

struct IOAccelEvent {
    IOAccelEventEntry entries[1];
};

struct vendevtCommandRec {
    uint32_t value;
    int32_t  stampIndex;
};

struct vendevtBarrierEntry {
    int32_t  stampIndex;
    uint32_t value;
};

struct vendevtBarrierRec {
    uint32_t            count;
    vendevtBarrierEntry entries[8];
};

#endif
