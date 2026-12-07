//
// nvmtl_private_abi.hpp
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVMTL_PRIVATE_ABI_HPP
#define NVMTL_PRIVATE_ABI_HPP

#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>

typedef struct __IOAccelDevice *IOAccelDeviceRef;
typedef struct __IOAccelShared *IOAccelSharedRef;
typedef struct __IOAccelCommandQueue *IOAccelCommandQueueRef;
typedef struct __IOAccelResource *IOAccelResourceRef;
typedef struct MTLIOAccelCommandBufferStorage MTLIOAccelCommandBufferStorage;

// Matches IOAccelSharedUserClient2::new_resource (minimum 0x68 bytes).
typedef struct IOAccelNewResourceData {
    uint32_t type;          // +0x00 (0x40 = buffer/sysmem, 0x82 = IOSurface)
    uint32_t cache_mode;    // +0x04
    uint16_t plane_width;   // +0x08
    uint16_t plane_height;  // +0x0A
    uint32_t plane_pitch;   // +0x0C
    uint32_t pad10[4];      // +0x10..+0x1F
    uint8_t  version_tag;   // +0x20 (must be 1 or 6)
    uint8_t  pad21[3];      // +0x21..+0x23
    uint32_t flags;         // +0x24
    uint64_t alignment;     // +0x28
    uint64_t map_address;   // +0x30
    uint64_t map_length;    // +0x38
    uint32_t surface_id;    // +0x40
    uint32_t surface_plane; // +0x44
    uint64_t surface_flags; // +0x48
    uint64_t virtual_size;  // +0x50
    uint64_t resident_size; // +0x58
    uint64_t extra;         // +0x60
} IOAccelNewResourceData;

typedef struct IOAccelNewResourceArgs {
    IOAccelNewResourceData data;
} IOAccelNewResourceArgs;

static_assert(sizeof(IOAccelNewResourceArgs) == 0x68, "IOAccelNewResourceArgs must be 0x68 bytes");

// Verified offsets within MTLIOAccelCommandBufferStorage and MTLIOAccelResource._res.
static constexpr size_t kNVMTLStorageKernelCmdStartOff = 0x28u;
static constexpr size_t kNVMTLStorageKernelCmdCurOff   = 0x30u;
static constexpr size_t kNVMTLStorageKernelCmdEndOff   = 0x38u;
static constexpr size_t kNVMTLResourcePrivateRefOff    = 0x70u;

typedef void (*NVMTLStorageBeginSegFn)(MTLIOAccelCommandBufferStorage *, void *);
typedef void (*NVMTLStorageEndSegFn)(MTLIOAccelCommandBufferStorage *);
typedef void (*NVMTLStorageGrowKCmdFn)(MTLIOAccelCommandBufferStorage *, uint32_t);
typedef void (*NVMTLStorageGetSegListFn)(MTLIOAccelCommandBufferStorage *, void **, void **, void **);
typedef void (*NVMTLStorageGrowSegListFn)(MTLIOAccelCommandBufferStorage *);
typedef void (*NVIOAccelResListAddFn)(void *, IOAccelResourceRef, uint32_t);
typedef uint64_t (*NVIOAccelResGpuVaFn)(IOAccelResourceRef);
typedef void *(*NVIOAccelResDataBytesFn)(IOAccelResourceRef);
typedef uint64_t (*NVIOAccelResDataSizeFn)(IOAccelResourceRef);
typedef void (*NVIOAccelResDirtyBufFn)(IOAccelResourceRef, uint64_t, uint64_t);

struct NVMTLDynamicABI {
    NVMTLStorageBeginSegFn    beginSegment;
    NVMTLStorageEndSegFn      endSegment;
    NVMTLStorageGrowKCmdFn    growKernelCommandBuffer;
    NVMTLStorageGetSegListFn  getSegmentListPointers;
    NVMTLStorageGrowSegListFn growSegmentList;
    NVIOAccelResListAddFn     resourceListAddResource;
    NVIOAccelResGpuVaFn       resourceGetGpuVa;
    NVIOAccelResDataBytesFn   resourceGetDataBytes;
    NVIOAccelResDataSizeFn    resourceGetDataSize;
    NVIOAccelResDirtyBufFn    resourceDirtyBufferRange;

    ptrdiff_t ivarCmdBufStorage;
    ptrdiff_t ivarDeviceRef;
    ptrdiff_t ivarSharedRef;
    ptrdiff_t ivarResourceRes;
    bool initialized;
};

static inline const NVMTLDynamicABI *nvmtl_get_abi(void)
{
    static NVMTLDynamicABI gAbi = {};
    static dispatch_once_t gOnce;
    dispatch_once(&gOnce, ^{
        void *ioa = dlopen("/System/Library/PrivateFrameworks/IOAccelerator.framework/IOAccelerator",
                           RTLD_LAZY | RTLD_LOCAL);
        void *symScope = RTLD_DEFAULT;

        gAbi.beginSegment = reinterpret_cast<NVMTLStorageBeginSegFn>(
            dlsym(symScope, "MTLIOAccelCommandBufferStorageBeginSegment"));
        gAbi.endSegment = reinterpret_cast<NVMTLStorageEndSegFn>(
            dlsym(symScope, "MTLIOAccelCommandBufferStorageEndSegment"));
        gAbi.growKernelCommandBuffer = reinterpret_cast<NVMTLStorageGrowKCmdFn>(
            dlsym(symScope, "MTLIOAccelCommandBufferStorageGrowKernelCommandBuffer"));
        gAbi.getSegmentListPointers = reinterpret_cast<NVMTLStorageGetSegListFn>(
            dlsym(symScope, "MTLIOAccelCommandBufferStorageGetSegmentListPointers"));
        gAbi.growSegmentList = reinterpret_cast<NVMTLStorageGrowSegListFn>(
            dlsym(symScope, "MTLIOAccelCommandBufferStorageGrowSegmentList"));

        void *ioaScope = ioa ? ioa : symScope;
        gAbi.resourceListAddResource = reinterpret_cast<NVIOAccelResListAddFn>(
            dlsym(ioaScope, "IOAccelResourceListAddResource"));
        gAbi.resourceGetGpuVa = reinterpret_cast<NVIOAccelResGpuVaFn>(
            dlsym(ioaScope, "IOAccelResourceGetGPUVirtualAddress"));
        gAbi.resourceGetDataBytes = reinterpret_cast<NVIOAccelResDataBytesFn>(
            dlsym(ioaScope, "IOAccelResourceGetDataBytes"));
        gAbi.resourceGetDataSize = reinterpret_cast<NVIOAccelResDataSizeFn>(
            dlsym(ioaScope, "IOAccelResourceGetDataSize"));
        gAbi.resourceDirtyBufferRange = reinterpret_cast<NVIOAccelResDirtyBufFn>(
            dlsym(ioaScope, "IOAccelResourceDirtyBufferRange"));

        // Resolve private ivar offsets dynamically so layout shifts across OS releases remain safe.
        gAbi.ivarCmdBufStorage = -1;
        gAbi.ivarDeviceRef = -1;
        gAbi.ivarSharedRef = -1;
        gAbi.ivarResourceRes = -1;

        Class clsCmdBuf = objc_lookUpClass("MTLIOAccelCommandBuffer");
        if (clsCmdBuf) {
            Ivar iv = class_getInstanceVariable(clsCmdBuf, "_storage");
            if (iv) {
                gAbi.ivarCmdBufStorage = ivar_getOffset(iv);
            }
        }
        Class clsDev = objc_lookUpClass("MTLIOAccelDevice");
        if (clsDev) {
            Ivar iv = class_getInstanceVariable(clsDev, "_deviceRef");
            if (iv) {
                gAbi.ivarDeviceRef = ivar_getOffset(iv);
            }
            Ivar ivs = class_getInstanceVariable(clsDev, "_sharedRef");
            if (ivs) {
                gAbi.ivarSharedRef = ivar_getOffset(ivs);
            }
        }
        Class clsRes = objc_lookUpClass("MTLIOAccelResource");
        if (clsRes) {
            Ivar iv = class_getInstanceVariable(clsRes, "_res");
            if (iv) {
                gAbi.ivarResourceRes = ivar_getOffset(iv);
            }
        }
        gAbi.initialized = true;
    });
    return &gAbi;
}

@interface MTLIOAccelDevice : NSObject
- (nullable instancetype)initWithAcceleratorPort:(io_service_t)acceleratorPort;
- (IOAccelDeviceRef)deviceRef;
- (IOAccelSharedRef)sharedRef;
- (uint64_t)registryID;
- (NSString *)name;
- (NSUInteger)maxBufferLength;
- (uint64_t)recommendedMaxWorkingSetSize;
- (void)setDeviceProfile:(uint32_t)profile;
- (unsigned long long)featureProfile;
- (nullable id<MTLLibrary>)newLibraryWithSource:(NSString *)source
                                        options:(nullable MTLCompileOptions *)options
                                          error:(NSError * _Nullable * _Nullable)error;
- (nullable id<MTLLibrary>)newDefaultLibrary;
- (nullable id<MTLLibrary>)newDefaultLibraryWithBundle:(NSBundle *)bundle
                                                 error:(NSError * _Nullable * _Nullable)error;
@end

@interface MTLIOAccelCommandQueue : NSObject
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device
                  maxCommandBufferCount:(NSUInteger)maxCommandBufferCount;
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device
                             descriptor:(MTLCommandQueueDescriptor *)descriptor;
@property (readonly) id device;
@property (nullable, copy) NSString *label;
@end

@interface MTLIOAccelCommandBuffer : NSObject
- (nullable instancetype)initWithQueue:(MTLIOAccelCommandQueue *)queue
                    retainedReferences:(BOOL)retainedReferences
                  synchronousDebugMode:(BOOL)synchronousDebugMode;
- (void)commit;
- (void)commitAndReset;
- (void)presentDrawable:(id<MTLDrawable>)drawable;
- (void)waitUntilScheduled;
- (void)waitUntilCompleted;
- (void)pushDebugGroup:(NSString *)string;
- (void)popDebugGroup;
- (void)setCurrentCommandEncoder:(nullable id)encoder;
- (void)getCurrentKernelCommandBufferStart:(void * _Nullable * _Nullable)start
                                   current:(void * _Nullable * _Nullable)current
                                       end:(void * _Nullable * _Nullable)end;
- (void)growKernelCommandBuffer:(NSUInteger)size;
- (nullable void *)akResourceList;
- (nullable void *)akPrivateResourceList;
- (nullable MTLIOAccelCommandBufferStorage *)commandBufferStorage;
@property (readonly) id device;
@property (readonly) id commandQueue;
@property (nullable, copy) NSString *label;
@end

@interface MTLIOAccelResource : NSObject
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device
                                options:(MTLResourceOptions)options
                                   args:(IOAccelNewResourceArgs *)args
                               argsSize:(uint32_t)argsSize;
- (IOAccelResourceRef)resourceRef;
- (nullable void *)virtualAddress;
- (uint64_t)gpuAddress;
- (NSUInteger)allocatedSize;
- (uint64_t)resourceID;
@property (readonly) id device;
@property (nullable, copy) NSString *label;
@property (readonly) MTLStorageMode storageMode;
@property (readonly) MTLCPUCacheMode cpuCacheMode;
@property (readonly) MTLHazardTrackingMode hazardTrackingMode;
@property (readonly) MTLResourceOptions resourceOptions;
@end

@interface MTLIOAccelBuffer : MTLIOAccelResource
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device
                                pointer:(nullable void *)pointer
                                 length:(NSUInteger)length
                                options:(MTLResourceOptions)options
                             sysMemSize:(NSUInteger)sysMemSize
                             vidMemSize:(NSUInteger)vidMemSize
                                   args:(IOAccelNewResourceArgs *)args
                               argsSize:(uint32_t)argsSize
                            deallocator:(nullable void (^)(void *, NSUInteger))deallocator;
- (nullable void *)contents;
- (NSUInteger)length;
- (void)didModifyRange:(NSRange)range;
@end

@interface MTLIOAccelTexture : MTLIOAccelResource
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device
                             descriptor:(MTLTextureDescriptor *)descriptor
                             sysMemSize:(NSUInteger)sysMemSize
                         sysMemRowBytes:(NSUInteger)sysMemRowBytes
                             vidMemSize:(NSUInteger)vidMemSize
                         vidMemRowBytes:(NSUInteger)vidMemRowBytes
                                   args:(IOAccelNewResourceArgs *)args
                               argsSize:(uint32_t)argsSize;
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device
                             descriptor:(MTLTextureDescriptor *)descriptor
                              iosurface:(IOSurfaceRef)iosurface
                                  plane:(NSUInteger)plane
                                  field:(NSUInteger)field
                                   args:(IOAccelNewResourceArgs *)args
                               argsSize:(uint32_t)argsSize;
- (nullable instancetype)initWithTexture:(MTLIOAccelTexture *)texture
                             pixelFormat:(MTLPixelFormat)pixelFormat
                             textureType:(MTLTextureType)textureType
                                  levels:(NSRange)levelRange
                                  slices:(NSRange)sliceRange;
- (nullable instancetype)initWithBuffer:(MTLIOAccelBuffer *)buffer
                             descriptor:(MTLTextureDescriptor *)descriptor
                           sysMemOffset:(NSUInteger)sysMemOffset
                         sysMemRowBytes:(NSUInteger)sysMemRowBytes
                             vidMemSize:(NSUInteger)vidMemSize
                         vidMemRowBytes:(NSUInteger)vidMemRowBytes
                                   args:(IOAccelNewResourceArgs *)args
                               argsSize:(uint32_t)argsSize
                        isStrideTexture:(BOOL)isStrideTexture;
@property (readonly) MTLTextureType textureType;
@property (readonly) MTLPixelFormat pixelFormat;
@property (readonly) NSUInteger width;
@property (readonly) NSUInteger height;
@property (readonly) NSUInteger depth;
@property (readonly) NSUInteger mipmapLevelCount;
@property (readonly) NSUInteger sampleCount;
@property (readonly) NSUInteger arrayLength;
@property (readonly) MTLTextureUsage usage;
@property (readonly, nullable) IOSurfaceRef iosurface;
@property (readonly) NSUInteger iosurfacePlane;
@property (readonly, nullable) id buffer;
@property (readonly) NSUInteger bufferOffset;
@property (readonly) NSUInteger bufferBytesPerRow;
@property (readonly, nullable) id parentTexture;
@property (readonly) NSUInteger parentRelativeLevel;
@property (readonly) NSUInteger parentRelativeSlice;
@end

@interface MTLIOAccelRenderCommandEncoder : NSObject
- (nullable instancetype)initWithCommandBuffer:(MTLIOAccelCommandBuffer *)commandBuffer
                                    descriptor:(MTLRenderPassDescriptor *)descriptor;
- (void)endEncoding;
@property (readonly) id device;
@property (nullable, copy) NSString *label;
@end

@interface MTLIOAccelComputeCommandEncoder : NSObject
- (nullable instancetype)initWithCommandBuffer:(MTLIOAccelCommandBuffer *)commandBuffer;
- (nullable instancetype)initWithCommandBuffer:(MTLIOAccelCommandBuffer *)commandBuffer
                                  dispatchType:(MTLDispatchType)dispatchType;
- (void)endEncoding;
@property (readonly) id device;
@property (nullable, copy) NSString *label;
@end

@interface MTLIOAccelBlitCommandEncoder : NSObject
- (nullable instancetype)initWithCommandBuffer:(MTLIOAccelCommandBuffer *)commandBuffer;
- (void)endEncoding;
@property (readonly) id device;
@property (nullable, copy) NSString *label;
@end

@interface _MTLSamplerState : NSObject
- (nullable instancetype)initWithDevice:(id)device
                      samplerDescriptor:(MTLSamplerDescriptor *)descriptor;
@property (readonly) id device;
@property (nullable, readonly) NSString *label;
@end

@interface _MTLDepthStencilState : NSObject
- (nullable instancetype)initWithDevice:(id)device
                 depthStencilDescriptor:(MTLDepthStencilDescriptor *)descriptor;
@property (readonly) id device;
@property (nullable, readonly) NSString *label;
@end

@interface _MTLRenderPipelineState : NSObject
- (nullable instancetype)initWithDevice:(id)device
                pipelineStateDescriptor:(MTLRenderPipelineDescriptor *)descriptor;
@property (readonly) id device;
@property (nullable, readonly) NSString *label;
@end

@interface _MTLComputePipelineState : NSObject
- (nullable instancetype)initWithDevice:(id)device
                pipelineStateDescriptor:(MTLComputePipelineDescriptor *)descriptor;
@property (readonly) id device;
@property (nullable, readonly) NSString *label;
@end

@interface _MTLHeap : NSObject
- (nullable instancetype)initWithType:(MTLHeapType)type options:(MTLResourceOptions)options;
@property (nullable, copy) NSString *label;
@end

@interface MTLIOAccelFence : NSObject
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device;
@property (readonly) id device;
@property (nullable, copy) NSString *label;
@end

#endif
