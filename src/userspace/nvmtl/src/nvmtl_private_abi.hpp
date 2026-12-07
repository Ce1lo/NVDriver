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

typedef struct IOAccelNewResourceData {
    uint32_t type;
    uint32_t cache_mode;
    uint32_t plane_width;
    uint32_t plane_height;
    uint32_t plane_bytes_per_row;
    uint32_t flags;
    uint32_t surface_id;
    uint32_t surface_plane;
    uint64_t resident_size;
    uint64_t virtual_size;
    uint64_t reserved[6];
} IOAccelNewResourceData;

typedef struct IOAccelNewResourceArgs {
    IOAccelNewResourceData data;
} IOAccelNewResourceArgs;

typedef void (*NVMTLStorageBeginSegFn)(MTLIOAccelCommandBufferStorage *);
typedef void (*NVMTLStorageEndSegFn)(MTLIOAccelCommandBufferStorage *);
typedef void (*NVMTLStorageBeginKCmdFn)(MTLIOAccelCommandBufferStorage *, void **, void **);
typedef void (*NVMTLStorageEndKCmdFn)(MTLIOAccelCommandBufferStorage *, void *);
typedef void (*NVMTLStorageGrowKCmdFn)(MTLIOAccelCommandBufferStorage *, uint32_t);
typedef uint32_t (*NVMTLStorageAllocResFn)(MTLIOAccelCommandBufferStorage *, id, uint32_t);
typedef void (*NVMTLStorageFinalizeFn)(MTLIOAccelCommandBufferStorage *);
typedef uint64_t (*NVIOAccelResGpuVaFn)(IOAccelResourceRef);
typedef void *(*NVIOAccelResDataBytesFn)(IOAccelResourceRef);
typedef uint64_t (*NVIOAccelResDataSizeFn)(IOAccelResourceRef);
typedef void (*NVIOAccelResDirtyBufFn)(IOAccelResourceRef, uint64_t, uint64_t);

struct NVMTLDynamicABI {
    NVMTLStorageBeginSegFn   beginSegment;
    NVMTLStorageEndSegFn     endSegment;
    NVMTLStorageBeginKCmdFn  beginKernelCommands;
    NVMTLStorageEndKCmdFn    endKernelCommands;
    NVMTLStorageGrowKCmdFn   growKernelCommandBuffer;
    NVMTLStorageAllocResFn   allocResourceAtIndex;
    NVMTLStorageFinalizeFn   finalizeShmemHeader;
    NVIOAccelResGpuVaFn      resourceGetGpuVa;
    NVIOAccelResDataBytesFn  resourceGetDataBytes;
    NVIOAccelResDataSizeFn   resourceGetDataSize;
    NVIOAccelResDirtyBufFn   resourceDirtyBufferRange;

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
        gAbi.beginKernelCommands = reinterpret_cast<NVMTLStorageBeginKCmdFn>(
            dlsym(symScope, "MTLIOAccelCommandBufferStorageBeginKernelCommands"));
        gAbi.endKernelCommands = reinterpret_cast<NVMTLStorageEndKCmdFn>(
            dlsym(symScope, "MTLIOAccelCommandBufferStorageEndKernelCommands"));
        gAbi.growKernelCommandBuffer = reinterpret_cast<NVMTLStorageGrowKCmdFn>(
            dlsym(symScope, "MTLIOAccelCommandBufferStorageGrowKernelCommandBuffer"));
        gAbi.allocResourceAtIndex = reinterpret_cast<NVMTLStorageAllocResFn>(
            dlsym(symScope, "MTLIOAccelCommandBufferStorageAllocResourceAtIndex"));
        gAbi.finalizeShmemHeader = reinterpret_cast<NVMTLStorageFinalizeFn>(
            dlsym(symScope, "MTLIOAccelCommandBufferStorageFinalizeShmemHeader"));

        void *ioaScope = ioa ? ioa : symScope;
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
- (nullable id<MTLLibrary>)newLibraryWithSource:(NSString *)source
                                        options:(nullable MTLCompileOptions *)options
                                          error:(NSError * _Nullable * _Nullable)error;
- (nullable id<MTLLibrary>)newDefaultLibrary;
- (nullable id<MTLLibrary>)newDefaultLibraryWithBundle:(NSBundle *)bundle
                                                 error:(NSError * _Nullable * _Nullable)error;
@end

@interface MTLIOAccelCommandQueue : NSObject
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
- (void)allocCommandBufferResourceAtIndex:(uint32_t)index;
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
                                   args:(IOAccelNewResourceArgs *)args;
- (nullable instancetype)initWithDevice:(MTLIOAccelDevice *)device
                             descriptor:(MTLTextureDescriptor *)descriptor
                              iosurface:(IOSurfaceRef)iosurface
                                  plane:(NSUInteger)plane
                                  field:(NSUInteger)field
                                   args:(IOAccelNewResourceArgs *)args;
- (nullable instancetype)initWithTexture:(MTLIOAccelTexture *)texture
                             pixelFormat:(MTLPixelFormat)pixelFormat
                             textureType:(MTLTextureType)textureType
                                  levels:(NSRange)levelRange
                                  slices:(NSRange)sliceRange;
- (nullable instancetype)initWithBuffer:(MTLIOAccelBuffer *)buffer
                             descriptor:(MTLTextureDescriptor *)descriptor
                                 offset:(NSUInteger)offset
                            bytesPerRow:(NSUInteger)bytesPerRow;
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
          renderPipelineStateDescriptor:(MTLRenderPipelineDescriptor *)descriptor;
@property (readonly) id device;
@property (nullable, readonly) NSString *label;
@end

@interface _MTLComputePipelineState : NSObject
- (nullable instancetype)initWithDevice:(id)device
         computePipelineStateDescriptor:(MTLComputePipelineDescriptor *)descriptor;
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
