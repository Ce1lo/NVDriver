//
// nvmtl_internal.hpp
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVMTL_INTERNAL_HPP
#define NVMTL_INTERNAL_HPP

#import "nvmtl_private_abi.hpp"
#include "nvmtl/nvmtl_hw.h"
#include "nvair2nir/nvair2nir.h"

#include <atomic>
#include <mutex>
#include <string>
#include <vector>

@class NVMTLDevice;
@class NVMTLBuffer;
@class NVMTLTexture;
@class NVMTLSamplerState;
@class NVMTLDepthStencilState;
@class NVMTLHeap;
@class NVMTLFence;
@class NVMTLLibrary;
@class NVMTLFunction;
@class NVMTLRenderPipelineState;
@class NVMTLComputePipelineState;
@class NVMTLCommandQueue;
@class NVMTLCommandBuffer;
@class NVMTLRenderCommandEncoder;
@class NVMTLComputeCommandEncoder;
@class NVMTLBlitCommandEncoder;

struct NVMTLShaderCodeSlice {
    uint64_t gpuVa;
    uint32_t totalSize;
    uint8_t  numGprs;
    uint32_t smemSize;
    uint16_t localSize[3];
    bool     valid;
};

struct NVMTLGpuSlabAlloc {
    uint64_t gpuVa;
    void    *cpuPtr;
    size_t   size;
    bool     valid;
};

@interface NVMTLDevice : MTLIOAccelDevice

@property (nonatomic, readonly) const NVMTLDeviceInfo *hwInfo;
@property (nonatomic, readonly) NVAirCompiler *airCompiler;
@property (nonatomic, readonly) const char *shaderCacheDir;
@property (nonatomic, readonly) uint64_t ticPoolGpuVa;
@property (nonatomic, readonly) uint32_t ticPoolCapacity;
@property (nonatomic, readonly) uint64_t tscPoolGpuVa;
@property (nonatomic, readonly) uint32_t tscPoolCapacity;
@property (nonatomic, readonly) uint64_t zeroPageGpuVa;
@property (nonatomic, readonly) uint64_t drawCb0GpuVa;

- (uint32_t)allocTicSlotWithDescriptor:(const NVMTLTicDesc *)tic;
- (void)freeTicSlot:(uint32_t)slot;
- (uint32_t)allocTscSlotWithDescriptor:(const NVMTLTscDesc *)tsc;
- (void)freeTscSlot:(uint32_t)slot;

- (NVMTLShaderCodeSlice)uploadShaderResult:(const NVAirShaderResult *)result
                               includeSph:(BOOL)includeSph;

- (NVMTLGpuSlabAlloc)allocTransientGpuBytes:(size_t)size align:(size_t)align;
- (NVMTLBuffer *)backingPoolBuffer;

- (nullable id<MTLBuffer>)newBufferWithLength:(NSUInteger)length
                                      options:(MTLResourceOptions)options;
- (nullable id<MTLBuffer>)newBufferWithBytes:(const void *)pointer
                                      length:(NSUInteger)length
                                     options:(MTLResourceOptions)options;
- (nullable id<MTLBuffer>)newBufferWithBytesNoCopy:(void *)pointer
                                            length:(NSUInteger)length
                                           options:(MTLResourceOptions)options
                                       deallocator:(nullable void (^)(void *, NSUInteger))deallocator;
- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor;
- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                          iosurface:(IOSurfaceRef)iosurface
                                              plane:(NSUInteger)plane;
- (nullable id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)descriptor;
- (nullable id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)descriptor;
- (nullable id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor *)descriptor;
- (nullable id<MTLFence>)newFence;
- (nullable id<MTLCommandQueue>)newCommandQueue;
- (nullable id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)maxCommandBufferCount;
- (nullable id<MTLCommandQueue>)newCommandQueueWithDescriptor:(MTLCommandQueueDescriptor *)descriptor;

- (nullable id<MTLLibrary>)newLibraryWithData:(dispatch_data_t)data
                                        error:(NSError * _Nullable * _Nullable)error;
- (nullable id<MTLLibrary>)newLibraryWithFile:(NSString *)filepath
                                        error:(NSError * _Nullable * _Nullable)error;
- (nullable id<MTLLibrary>)newLibraryWithURL:(NSURL *)url
                                       error:(NSError * _Nullable * _Nullable)error;

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                                      error:(NSError * _Nullable * _Nullable)error;
- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                                    options:(MTLPipelineOption)options
                                                                 reflection:(MTLAutoreleasedRenderPipelineReflection * _Nullable)reflection
                                                                      error:(NSError * _Nullable * _Nullable)error;
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler;
- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                                                      error:(NSError * _Nullable * _Nullable)error;
- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                                                    options:(MTLPipelineOption)options
                                                                 reflection:(MTLAutoreleasedComputePipelineReflection * _Nullable)reflection
                                                                      error:(NSError * _Nullable * _Nullable)error;
- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                                      options:(MTLPipelineOption)options
                                                                   reflection:(MTLAutoreleasedComputePipelineReflection * _Nullable)reflection
                                                                        error:(NSError * _Nullable * _Nullable)error;
- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                          completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler;

- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily;
- (BOOL)supportsFeatureSet:(MTLFeatureSet)featureSet;

@end

@interface NVMTLBuffer : MTLIOAccelBuffer
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                                 length:(NSUInteger)length
                                options:(MTLResourceOptions)options
                                  bytes:(nullable const void *)bytes
                                 noCopy:(BOOL)noCopy
                            deallocator:(nullable void (^)(void *, NSUInteger))deallocator;
- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                             offset:(NSUInteger)offset
                                        bytesPerRow:(NSUInteger)bytesPerRow;
@end

@interface NVMTLTexture : MTLIOAccelTexture
@property (nonatomic, readonly) const NVMTLTextureLayout *hwLayout;
@property (nonatomic, readonly) uint32_t ticSlot;
@property (nonatomic, readonly) uint64_t textureGpuVa;
@property (nonatomic, readonly, nullable) void *mappedCpuBase;

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLTextureDescriptor *)descriptor;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLTextureDescriptor *)descriptor
                              iosurface:(IOSurfaceRef)iosurface
                                  plane:(NSUInteger)plane;
- (nullable instancetype)initWithBuffer:(NVMTLBuffer *)buffer
                             descriptor:(MTLTextureDescriptor *)descriptor
                                 offset:(NSUInteger)offset
                            bytesPerRow:(NSUInteger)bytesPerRow;
- (nullable instancetype)initWithParentTexture:(NVMTLTexture *)parent
                                   pixelFormat:(MTLPixelFormat)pixelFormat
                                   textureType:(MTLTextureType)textureType
                                        levels:(NSRange)levelRange
                                        slices:(NSRange)sliceRange
                                       swizzle:(MTLTextureSwizzleChannels)swizzle;
- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
                slice:(NSUInteger)slice
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
        bytesPerImage:(NSUInteger)bytesPerImage;
- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow;
- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
   bytesPerImage:(NSUInteger)bytesPerImage
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level
           slice:(NSUInteger)slice;
- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level;
- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat;
- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                             textureType:(MTLTextureType)textureType
                                                  levels:(NSRange)levelRange
                                                  slices:(NSRange)sliceRange;
- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                             textureType:(MTLTextureType)textureType
                                                  levels:(NSRange)levelRange
                                                  slices:(NSRange)sliceRange
                                                 swizzle:(MTLTextureSwizzleChannels)swizzle;
@end

@interface NVMTLSamplerState : _MTLSamplerState
@property (nonatomic, readonly) uint32_t tscSlot;
@property (nonatomic, readonly) NVMTLTscDesc tscDesc;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLSamplerDescriptor *)descriptor;
@end

@interface NVMTLDepthStencilState : _MTLDepthStencilState
@property (nonatomic, readonly) NVMTLDepthStencilStateHW hwState;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLDepthStencilDescriptor *)descriptor;
@end

@interface NVMTLHeap : _MTLHeap
@property (nonatomic, readonly) NVMTLDevice *nvDevice;
@property (nonatomic, readonly) NSUInteger size;
@property (nonatomic, readonly) NSUInteger usedSize;
@property (nonatomic, readonly) NSUInteger currentAllocatedSize;
@property (nonatomic, readonly) MTLStorageMode storageMode;
@property (nonatomic, readonly) MTLCPUCacheMode cpuCacheMode;
@property (nonatomic, readonly) MTLHazardTrackingMode hazardTrackingMode;
@property (nonatomic, readonly) MTLHeapType type;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLHeapDescriptor *)descriptor;
- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment;
- (nullable id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options;
- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor;
@end

@interface NVMTLFence : MTLIOAccelFence
@end

@interface NVMTLFunction : NSObject
@property (nonatomic, readonly) NVMTLDevice *nvDevice;
@property (nonatomic, readonly) NSString *name;
@property (nonatomic, readonly) MTLFunctionType functionType;
@property (nonatomic, readonly) NSData *bitcodeData;
@property (nonatomic, readonly) BOOL isMetallib;
@property (nonatomic, readonly) const std::vector<NVAirFunctionConstant> *functionConstants;
@property (nullable, copy) NSString *label;

- (instancetype)initWithDevice:(NVMTLDevice *)device
                          name:(NSString *)name
                         stage:(NVAirStage)stage
                   bitcodeData:(NSData *)bitcodeData
                    isMetallib:(BOOL)isMetallib
             functionConstants:(const std::vector<NVAirFunctionConstant> *)constants;
@end

@interface NVMTLLibrary : NSObject
@property (nonatomic, readonly) NVMTLDevice *nvDevice;
@property (nonatomic, readonly) NSArray<NSString *> *functionNames;
@property (nullable, copy) NSString *label;

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                           metallibData:(NSData *)data
                                  error:(NSError * _Nullable * _Nullable)error;
- (nullable id<MTLFunction>)newFunctionWithName:(NSString *)functionName;
- (nullable id<MTLFunction>)newFunctionWithName:(NSString *)name
                                 constantValues:(MTLFunctionConstantValues *)constantValues
                                          error:(NSError * _Nullable * _Nullable)error;
@end

@interface NVMTLRenderPipelineState : _MTLRenderPipelineState
@property (nonatomic, readonly) NVMTLDevice *nvDevice;
@property (nonatomic, readonly) const NVMTLRenderPipelineHW *hwPipeline;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLRenderPipelineDescriptor *)descriptor
                                  error:(NSError * _Nullable * _Nullable)error;
@end

@interface NVMTLComputePipelineState : _MTLComputePipelineState
@property (nonatomic, readonly) NVMTLDevice *nvDevice;
@property (nonatomic, readonly) const NVAirShaderResult *airResult;
@property (nonatomic, readonly) NVMTLShaderCodeSlice codeSlice;
@property (nonatomic, readonly) NSUInteger maxTotalThreadsPerThreadgroup;
@property (nonatomic, readonly) NSUInteger threadExecutionWidth;
@property (nonatomic, readonly) NSUInteger staticThreadgroupMemoryLength;

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                               function:(id<MTLFunction>)function
                             descriptor:(nullable MTLComputePipelineDescriptor *)descriptor
                                  error:(NSError * _Nullable * _Nullable)error;
@end

@interface NVMTLCommandQueue : MTLIOAccelCommandQueue
@property (nonatomic, readonly) NVMTLDevice *nvDevice;
@property (nonatomic) BOOL channelInitialized;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                  maxCommandBufferCount:(NSUInteger)maxCommandBufferCount;
- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(nullable MTLCommandQueueDescriptor *)descriptor;
- (nullable id<MTLCommandBuffer>)commandBuffer;
- (nullable id<MTLCommandBuffer>)commandBufferWithUnretainedReferences;
- (nullable id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor *)descriptor;
@end

@interface NVMTLCommandBuffer : MTLIOAccelCommandBuffer
@property (nonatomic, readonly) NVMTLDevice *nvDevice;
@property (nonatomic, readonly) NVMTLCommandQueue *nvQueue;

- (nullable instancetype)initWithQueue:(NVMTLCommandQueue *)queue
                    retainedReferences:(BOOL)retainedReferences
                  synchronousDebugMode:(BOOL)synchronousDebugMode;
- (NVMTLPushBuf *)pushBuffer;
- (void)trackResource:(nullable id)resource;
- (void)flushPushBufferToGpfifoWithSync:(BOOL)sync;
- (NVMTLGpuSlabAlloc)allocTransientBytes:(size_t)size align:(size_t)align;

- (nullable id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor;
- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoder;
- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType;
- (nullable id<MTLBlitCommandEncoder>)blitCommandEncoder;
- (void)presentDrawable:(id<MTLDrawable>)drawable;
- (void)commit;
@end

@interface NVMTLRenderCommandEncoder : MTLIOAccelRenderCommandEncoder
- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                    descriptor:(MTLRenderPassDescriptor *)descriptor;
@end

@interface NVMTLComputeCommandEncoder : MTLIOAccelComputeCommandEncoder
- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                  dispatchType:(MTLDispatchType)dispatchType;
@end

@interface NVMTLBlitCommandEncoder : MTLIOAccelBlitCommandEncoder
- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer;
@end

#endif
