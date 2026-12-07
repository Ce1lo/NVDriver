//
// NVMTLResources.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "nvmtl_internal.hpp"

#include <cstring>

static uint32_t resourceCacheMode(MTLResourceOptions options)
{
    MTLCPUCacheMode mode = static_cast<MTLCPUCacheMode>(options & MTLResourceCPUCacheModeMask);
    // IOAccelNewResourceArgs::cache_mode uses IOKit map cache bits [11:8] (kIOMapWriteCombineCache = 0x400).
    return (mode == MTLCPUCacheModeWriteCombined) ? 0x400u : 0u;
}

static NVMTLTextureDim toHwTexDim(MTLTextureType type)
{
    switch (type) {
    case MTLTextureType1D:
    case MTLTextureType1DArray:
    case MTLTextureTypeTextureBuffer:
        return NVMTL_TEX_DIM_1D;
    case MTLTextureType3D:
        return NVMTL_TEX_DIM_3D;
    default:
        return NVMTL_TEX_DIM_2D;
    }
}

static NVMTLTextureViewType toHwViewType(MTLTextureType type)
{
    switch (type) {
    case MTLTextureType1D:
    case MTLTextureTypeTextureBuffer:
        return NVMTL_VIEW_1D;
    case MTLTextureType1DArray:
        return NVMTL_VIEW_1D_ARRAY;
    case MTLTextureType3D:
        return NVMTL_VIEW_3D;
    case MTLTextureTypeCube:
        return NVMTL_VIEW_CUBE;
    case MTLTextureTypeCubeArray:
        return NVMTL_VIEW_CUBE_ARRAY;
    case MTLTextureType2DArray:
    case MTLTextureType2DMultisampleArray:
        return NVMTL_VIEW_2D_ARRAY;
    default:
        return NVMTL_VIEW_2D;
    }
}

static NVMTLSwizzle toHwSwizzle(MTLTextureSwizzle sw)
{
    switch (sw) {
    case MTLTextureSwizzleZero:  return NVMTL_SWIZZLE_ZERO;
    case MTLTextureSwizzleOne:   return NVMTL_SWIZZLE_ONE;
    case MTLTextureSwizzleRed:   return NVMTL_SWIZZLE_R;
    case MTLTextureSwizzleGreen: return NVMTL_SWIZZLE_G;
    case MTLTextureSwizzleBlue:  return NVMTL_SWIZZLE_B;
    case MTLTextureSwizzleAlpha: return NVMTL_SWIZZLE_A;
    default:                     return NVMTL_SWIZZLE_R;
    }
}

static NVMTLAddressMode toHwAddressMode(MTLSamplerAddressMode mode)
{
    switch (mode) {
    case MTLSamplerAddressModeRepeat:             return NVMTL_ADDR_REPEAT;
    case MTLSamplerAddressModeMirrorRepeat:       return NVMTL_ADDR_MIRROR_REPEAT;
    case MTLSamplerAddressModeMirrorClampToEdge:  return NVMTL_ADDR_MIRROR_CLAMP_TO_EDGE;
    case MTLSamplerAddressModeClampToZero:        return NVMTL_ADDR_CLAMP_TO_ZERO;
    case MTLSamplerAddressModeClampToBorderColor: return NVMTL_ADDR_CLAMP_TO_BORDER;
    case MTLSamplerAddressModeClampToEdge:
    default:                                      return NVMTL_ADDR_CLAMP_TO_EDGE;
    }
}

static NVMTLCompareFunc toHwCompareFunc(MTLCompareFunction fn)
{
    switch (fn) {
    case MTLCompareFunctionNever:        return NVMTL_CMP_NEVER;
    case MTLCompareFunctionLess:         return NVMTL_CMP_LESS;
    case MTLCompareFunctionEqual:        return NVMTL_CMP_EQUAL;
    case MTLCompareFunctionLessEqual:    return NVMTL_CMP_LESS_EQUAL;
    case MTLCompareFunctionGreater:      return NVMTL_CMP_GREATER;
    case MTLCompareFunctionNotEqual:     return NVMTL_CMP_NOT_EQUAL;
    case MTLCompareFunctionGreaterEqual: return NVMTL_CMP_GREATER_EQUAL;
    case MTLCompareFunctionAlways:
    default:                             return NVMTL_CMP_ALWAYS;
    }
}

static NVMTLStencilOp toHwStencilOp(MTLStencilOperation op)
{
    switch (op) {
    case MTLStencilOperationZero:           return NVMTL_STENCIL_ZERO;
    case MTLStencilOperationReplace:        return NVMTL_STENCIL_REPLACE;
    case MTLStencilOperationIncrementClamp: return NVMTL_STENCIL_INCR_CLAMP;
    case MTLStencilOperationDecrementClamp: return NVMTL_STENCIL_DECR_CLAMP;
    case MTLStencilOperationInvert:         return NVMTL_STENCIL_INVERT;
    case MTLStencilOperationIncrementWrap:  return NVMTL_STENCIL_INCR_WRAP;
    case MTLStencilOperationDecrementWrap:  return NVMTL_STENCIL_DECR_WRAP;
    case MTLStencilOperationKeep:
    default:                                return NVMTL_STENCIL_KEEP;
    }
}

static IOAccelResourceRef resolveIOAccelResourceRef(MTLIOAccelResource *res)
{
    if (!res) {
        return nullptr;
    }
    if ([res respondsToSelector:@selector(resourceRef)]) {
        IOAccelResourceRef ref = [res resourceRef];
        if (ref) {
            return ref;
        }
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (abi->ivarResourceRes >= 0) {
        const uint8_t *raw = reinterpret_cast<const uint8_t *>((__bridge const void *)res);
        return *reinterpret_cast<const IOAccelResourceRef *>(
            raw + abi->ivarResourceRes + kNVMTLResourcePrivateRefOff);
    }
    return nullptr;
}

@implementation NVMTLBuffer {
    __weak NVMTLDevice *_nvDevice;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                                 length:(NSUInteger)length
                                options:(MTLResourceOptions)options
                                  bytes:(nullable const void *)bytes
                                 noCopy:(BOOL)noCopy
                            deallocator:(nullable void (^)(void *, NSUInteger))deallocator
{
    if (!device || length == 0u) {
        return nil;
    }

    NSUInteger alignedLen = (length + 4095u) & ~static_cast<NSUInteger>(4095u);
    IOAccelNewResourceArgs args = {};
    args.data.type = 0x40u;
    args.data.cache_mode = resourceCacheMode(options);
    args.data.version_tag = 1u;
    args.data.virtual_size = alignedLen;
    args.data.resident_size = alignedLen;

    void *ptrArg = noCopy ? const_cast<void *>(bytes) : nullptr;
    self = [super initWithDevice:device
                         pointer:ptrArg
                          length:length
                         options:options
                      sysMemSize:alignedLen
                      vidMemSize:0u
                            args:&args
                        argsSize:sizeof(args)
                     deallocator:deallocator];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    if (bytes && !noCopy) {
        void *dst = [self contents];
        if (dst) {
            memcpy(dst, bytes, length);
        }
    }
    return self;
}

- (void)didModifyRange:(NSRange)range
{
    [super didModifyRange:range];
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                             offset:(NSUInteger)offset
                                        bytesPerRow:(NSUInteger)bytesPerRow
{
    return static_cast<id<MTLTexture>>(
        [[NVMTLTexture alloc] initWithBuffer:self
                                  descriptor:descriptor
                                      offset:offset
                                 bytesPerRow:bytesPerRow]);
}

@end

@implementation NVMTLTexture {
    __weak NVMTLDevice *_nvDevice;
    NVMTLTextureLayout  _layout;
    uint32_t            _ticSlot;
    uint64_t            _baseGpuVa;
    void               *_cpuBase;
    IOSurfaceRef        _surfaceRef;
    NVMTLBuffer        *_backingBuffer;
    NVMTLTexture       *_parentTex;
}

- (const NVMTLTextureLayout *)hwLayout { return &_layout; }
- (uint32_t)ticSlot { return _ticSlot; }
- (uint64_t)textureGpuVa { return _baseGpuVa; }
- (nullable void *)mappedCpuBase { return _cpuBase; }

- (void)registerTicWithDevice:(NVMTLDevice *)device
                  pixelFormat:(MTLPixelFormat)fmt
                  textureType:(MTLTextureType)texType
                    baseLevel:(uint32_t)baseLevel
                    numLevels:(uint32_t)numLevels
                    baseSlice:(uint32_t)baseSlice
                   sliceCount:(uint32_t)sliceCount
                      swizzle:(MTLTextureSwizzleChannels)swizzle
{
    NVMTLTextureViewDesc view = {};
    view.mtl_pixel_format = static_cast<uint64_t>(fmt);
    view.view_type = toHwViewType(texType);
    view.storage_access = false;
    view.base_level = baseLevel;
    view.num_levels = numLevels;
    view.base_array_layer = baseSlice;
    view.array_len = sliceCount;
    view.swizzle[0] = toHwSwizzle(swizzle.red);
    view.swizzle[1] = toHwSwizzle(swizzle.green);
    view.swizzle[2] = toHwSwizzle(swizzle.blue);
    view.swizzle[3] = toHwSwizzle(swizzle.alpha);
    view.min_lod_clamp = 0.0f;

    NVMTLTicDesc tic = {};
    if (nvmtl_texture_pack_tic(device.hwInfo, &_layout, &view, _baseGpuVa, &tic)) {
        _ticSlot = [device allocTicSlotWithDescriptor:&tic];
    }
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLTextureDescriptor *)descriptor
{
    if (!device || !descriptor) {
        return nil;
    }

    NVMTLTextureDesc td = {};
    td.mtl_pixel_format = static_cast<uint64_t>(descriptor.pixelFormat);
    td.dim = toHwTexDim(descriptor.textureType);
    td.width = static_cast<uint32_t>(descriptor.width);
    td.height = static_cast<uint32_t>(descriptor.height ? descriptor.height : 1u);
    td.depth = static_cast<uint32_t>(descriptor.depth ? descriptor.depth : 1u);
    uint32_t faces = (descriptor.textureType == MTLTextureTypeCube ||
                      descriptor.textureType == MTLTextureTypeCubeArray) ? 6u : 1u;
    td.array_len = static_cast<uint32_t>((descriptor.arrayLength ? descriptor.arrayLength : 1u) * faces);
    td.mip_levels = static_cast<uint32_t>(descriptor.mipmapLevelCount ? descriptor.mipmapLevelCount : 1u);
    td.sample_count = static_cast<uint32_t>(descriptor.sampleCount ? descriptor.sampleCount : 1u);
    td.linear = false;

    NVMTLTextureLayout layout = {};
    if (!nvmtl_texture_layout_init(device.hwInfo, &td, &layout)) {
        return nil;
    }

    uint64_t alignedSize = (layout.size_bytes + 4095ull) & ~4095ull;
    IOAccelNewResourceArgs args = {};
    args.data.type = 0x40u;
    args.data.cache_mode = resourceCacheMode(descriptor.resourceOptions);
    args.data.plane_width = static_cast<uint16_t>(layout.width);
    args.data.plane_height = static_cast<uint16_t>(layout.height);
    args.data.plane_pitch = layout.levels[0].row_stride_bytes;
    args.data.version_tag = 1u;
    args.data.virtual_size = alignedSize;
    args.data.resident_size = alignedSize;

    self = [super initWithDevice:device
                      descriptor:descriptor
                      sysMemSize:static_cast<NSUInteger>(alignedSize)
                  sysMemRowBytes:layout.levels[0].row_stride_bytes
                      vidMemSize:0u
                  vidMemRowBytes:0u
                            args:&args
                        argsSize:sizeof(args)];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _layout = layout;
    _baseGpuVa = [self gpuAddress];

    if ([self respondsToSelector:@selector(virtualAddress)]) {
        _cpuBase = [self virtualAddress];
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    IOAccelResourceRef resRef = resolveIOAccelResourceRef(self);
    if (resRef) {
        if (!_cpuBase && abi->resourceGetDataBytes) {
            _cpuBase = abi->resourceGetDataBytes(resRef);
        }
        if (_baseGpuVa == 0u && abi->resourceGetGpuVa) {
            _baseGpuVa = abi->resourceGetGpuVa(resRef);
        }
    }

    [self registerTicWithDevice:device
                    pixelFormat:descriptor.pixelFormat
                    textureType:descriptor.textureType
                      baseLevel:0u
                      numLevels:_layout.mip_levels
                      baseSlice:0u
                     sliceCount:_layout.array_len
                        swizzle:descriptor.swizzle];
    return self;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLTextureDescriptor *)descriptor
                              iosurface:(IOSurfaceRef)iosurface
                                  plane:(NSUInteger)plane
{
    if (!device || !descriptor || !iosurface) {
        return nil;
    }

    size_t rowBytes = IOSurfaceGetBytesPerRowOfPlane(iosurface, plane);
    if (rowBytes == 0u) {
        rowBytes = IOSurfaceGetBytesPerRow(iosurface);
    }

    NVMTLTextureDesc td = {};
    td.mtl_pixel_format = static_cast<uint64_t>(descriptor.pixelFormat);
    td.dim = NVMTL_TEX_DIM_2D;
    td.width = static_cast<uint32_t>(descriptor.width);
    td.height = static_cast<uint32_t>(descriptor.height ? descriptor.height : 1u);
    td.depth = 1u;
    td.array_len = 1u;
    td.mip_levels = 1u;
    td.sample_count = 1u;
    td.linear = true;
    td.explicit_row_stride_bytes = static_cast<uint32_t>(rowBytes);

    NVMTLTextureLayout layout = {};
    if (!nvmtl_texture_layout_init(device.hwInfo, &td, &layout)) {
        return nil;
    }

    uint64_t alignedSize = (layout.size_bytes + 4095ull) & ~4095ull;
    IOAccelNewResourceArgs args = {};
    args.data.type = 0x82u;
    args.data.plane_width = static_cast<uint16_t>(layout.width);
    args.data.plane_height = static_cast<uint16_t>(layout.height);
    args.data.plane_pitch = static_cast<uint32_t>(rowBytes);
    args.data.version_tag = 1u;
    args.data.surface_id = IOSurfaceGetID(iosurface);
    args.data.surface_plane = static_cast<uint32_t>(plane);
    args.data.virtual_size = alignedSize;
    args.data.resident_size = alignedSize;

    self = [super initWithDevice:device
                      descriptor:descriptor
                       iosurface:iosurface
                           plane:plane
                           field:0u
                            args:&args
                        argsSize:sizeof(args)];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _layout = layout;
    CFRetain(iosurface);
    _surfaceRef = iosurface;
    _baseGpuVa = [self gpuAddress];

    [self registerTicWithDevice:device
                    pixelFormat:descriptor.pixelFormat
                    textureType:descriptor.textureType
                      baseLevel:0u
                      numLevels:1u
                      baseSlice:0u
                     sliceCount:1u
                        swizzle:descriptor.swizzle];
    return self;
}

- (nullable instancetype)initWithBuffer:(NVMTLBuffer *)buffer
                             descriptor:(MTLTextureDescriptor *)descriptor
                                 offset:(NSUInteger)offset
                            bytesPerRow:(NSUInteger)bytesPerRow
{
    NVMTLDevice *device = static_cast<NVMTLDevice *>(buffer.device);
    if (!buffer || !device || !descriptor) {
        return nil;
    }

    NVMTLTextureDesc td = {};
    td.mtl_pixel_format = static_cast<uint64_t>(descriptor.pixelFormat);
    td.dim = toHwTexDim(descriptor.textureType);
    td.width = static_cast<uint32_t>(descriptor.width);
    td.height = static_cast<uint32_t>(descriptor.height ? descriptor.height : 1u);
    td.depth = 1u;
    td.array_len = 1u;
    td.mip_levels = 1u;
    td.sample_count = 1u;
    td.linear = true;
    td.explicit_row_stride_bytes = static_cast<uint32_t>(bytesPerRow);

    NVMTLTextureLayout layout = {};
    if (!nvmtl_texture_layout_init(device.hwInfo, &td, &layout)) {
        return nil;
    }

    uint64_t alignedSize = (layout.size_bytes + 4095ull) & ~4095ull;
    IOAccelNewResourceArgs args = {};
    args.data.type = 0x40u;
    args.data.cache_mode = resourceCacheMode(descriptor.resourceOptions);
    args.data.plane_width = static_cast<uint16_t>(layout.width);
    args.data.plane_height = static_cast<uint16_t>(layout.height);
    args.data.plane_pitch = static_cast<uint32_t>(bytesPerRow);
    args.data.version_tag = 1u;
    args.data.virtual_size = alignedSize;
    args.data.resident_size = alignedSize;

    self = [super initWithBuffer:buffer
                      descriptor:descriptor
                    sysMemOffset:offset
                  sysMemRowBytes:bytesPerRow
                      vidMemSize:0u
                  vidMemRowBytes:0u
                            args:&args
                        argsSize:sizeof(args)
                 isStrideTexture:YES];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _layout = layout;
    _backingBuffer = buffer;
    _baseGpuVa = [buffer gpuAddress] + offset;
    void *bufPtr = [buffer contents];
    _cpuBase = bufPtr ? (static_cast<uint8_t *>(bufPtr) + offset) : nullptr;

    [self registerTicWithDevice:device
                    pixelFormat:descriptor.pixelFormat
                    textureType:descriptor.textureType
                      baseLevel:0u
                      numLevels:1u
                      baseSlice:0u
                     sliceCount:1u
                        swizzle:descriptor.swizzle];
    return self;
}

- (nullable instancetype)initWithParentTexture:(NVMTLTexture *)parent
                                   pixelFormat:(MTLPixelFormat)pixelFormat
                                   textureType:(MTLTextureType)textureType
                                        levels:(NSRange)levelRange
                                        slices:(NSRange)sliceRange
                                       swizzle:(MTLTextureSwizzleChannels)swizzle
{
    NVMTLDevice *device = static_cast<NVMTLDevice *>(parent.device);
    if (!parent || !device) {
        return nil;
    }

    self = [super initWithTexture:parent
                      pixelFormat:pixelFormat
                      textureType:textureType
                           levels:levelRange
                           slices:sliceRange];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _parentTex = parent;
    _layout = *parent.hwLayout;
    _baseGpuVa = parent.textureGpuVa;
    _cpuBase = parent.mappedCpuBase;

    [self registerTicWithDevice:device
                    pixelFormat:pixelFormat
                    textureType:textureType
                      baseLevel:static_cast<uint32_t>(levelRange.location)
                      numLevels:static_cast<uint32_t>(levelRange.length)
                      baseSlice:static_cast<uint32_t>(sliceRange.location)
                     sliceCount:static_cast<uint32_t>(sliceRange.length)
                        swizzle:swizzle];
    return self;
}

- (void)dealloc
{
    NVMTLDevice *dev = _nvDevice;
    if (dev && _ticSlot != 0u) {
        [dev freeTicSlot:_ticSlot];
        _ticSlot = 0u;
    }
    if (_surfaceRef) {
        CFRelease(_surfaceRef);
        _surfaceRef = nullptr;
    }
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
                slice:(NSUInteger)slice
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
        bytesPerImage:(NSUInteger)bytesPerImage
{
    if (!pixelBytes) {
        return;
    }
    if (_surfaceRef) {
        IOSurfaceLock(_surfaceRef, 0, nullptr);
        void *base = IOSurfaceGetBaseAddressOfPlane(_surfaceRef, [self iosurfacePlane]);
        if (!base) {
            base = IOSurfaceGetBaseAddress(_surfaceRef);
        }
        if (base) {
            nvmtl_texture_cpu_upload(
                &_layout, base,
                static_cast<uint32_t>(level), static_cast<uint32_t>(slice),
                static_cast<uint32_t>(region.origin.x),
                static_cast<uint32_t>(region.origin.y),
                static_cast<uint32_t>(region.origin.z),
                static_cast<uint32_t>(region.size.width),
                static_cast<uint32_t>(region.size.height),
                static_cast<uint32_t>(region.size.depth),
                pixelBytes, bytesPerRow, bytesPerImage);
        }
        IOSurfaceUnlock(_surfaceRef, 0, nullptr);
        return;
    }

    if (_cpuBase) {
        nvmtl_texture_cpu_upload(
            &_layout, _cpuBase,
            static_cast<uint32_t>(level), static_cast<uint32_t>(slice),
            static_cast<uint32_t>(region.origin.x),
            static_cast<uint32_t>(region.origin.y),
            static_cast<uint32_t>(region.origin.z),
            static_cast<uint32_t>(region.size.width),
            static_cast<uint32_t>(region.size.height),
            static_cast<uint32_t>(region.size.depth),
            pixelBytes, bytesPerRow, bytesPerImage);
    }
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
{
    [self replaceRegion:region
            mipmapLevel:level
                  slice:0u
              withBytes:pixelBytes
            bytesPerRow:bytesPerRow
          bytesPerImage:0u];
}

- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
   bytesPerImage:(NSUInteger)bytesPerImage
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level
           slice:(NSUInteger)slice
{
    if (!pixelBytes) {
        return;
    }
    if (_surfaceRef) {
        IOSurfaceLock(_surfaceRef, kIOSurfaceLockReadOnly, nullptr);
        const void *base = IOSurfaceGetBaseAddressOfPlane(_surfaceRef, [self iosurfacePlane]);
        if (!base) {
            base = IOSurfaceGetBaseAddress(_surfaceRef);
        }
        if (base) {
            nvmtl_texture_cpu_download(
                &_layout, base,
                static_cast<uint32_t>(level), static_cast<uint32_t>(slice),
                static_cast<uint32_t>(region.origin.x),
                static_cast<uint32_t>(region.origin.y),
                static_cast<uint32_t>(region.origin.z),
                static_cast<uint32_t>(region.size.width),
                static_cast<uint32_t>(region.size.height),
                static_cast<uint32_t>(region.size.depth),
                pixelBytes, bytesPerRow, bytesPerImage);
        }
        IOSurfaceUnlock(_surfaceRef, kIOSurfaceLockReadOnly, nullptr);
        return;
    }

    if (_cpuBase) {
        nvmtl_texture_cpu_download(
            &_layout, _cpuBase,
            static_cast<uint32_t>(level), static_cast<uint32_t>(slice),
            static_cast<uint32_t>(region.origin.x),
            static_cast<uint32_t>(region.origin.y),
            static_cast<uint32_t>(region.origin.z),
            static_cast<uint32_t>(region.size.width),
            static_cast<uint32_t>(region.size.height),
            static_cast<uint32_t>(region.size.depth),
            pixelBytes, bytesPerRow, bytesPerImage);
    }
}

- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level
{
    [self getBytes:pixelBytes
       bytesPerRow:bytesPerRow
     bytesPerImage:0u
        fromRegion:region
       mipmapLevel:level
             slice:0u];
}

- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
{
    MTLTextureSwizzleChannels defSwizzle = {
        MTLTextureSwizzleRed, MTLTextureSwizzleGreen,
        MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha
    };
    return [self newTextureViewWithPixelFormat:pixelFormat
                                   textureType:[self textureType]
                                        levels:NSMakeRange(0u, _layout.mip_levels)
                                        slices:NSMakeRange(0u, _layout.array_len)
                                       swizzle:defSwizzle];
}

- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                             textureType:(MTLTextureType)textureType
                                                  levels:(NSRange)levelRange
                                                  slices:(NSRange)sliceRange
{
    MTLTextureSwizzleChannels defSwizzle = {
        MTLTextureSwizzleRed, MTLTextureSwizzleGreen,
        MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha
    };
    return [self newTextureViewWithPixelFormat:pixelFormat
                                   textureType:textureType
                                        levels:levelRange
                                        slices:sliceRange
                                       swizzle:defSwizzle];
}

- (nullable id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                             textureType:(MTLTextureType)textureType
                                                  levels:(NSRange)levelRange
                                                  slices:(NSRange)sliceRange
                                                 swizzle:(MTLTextureSwizzleChannels)swizzle
{
    return static_cast<id<MTLTexture>>(
        [[NVMTLTexture alloc] initWithParentTexture:self
                                        pixelFormat:pixelFormat
                                        textureType:textureType
                                             levels:levelRange
                                             slices:sliceRange
                                            swizzle:swizzle]);
}

@end

@implementation NVMTLSamplerState {
    __weak NVMTLDevice *_nvDevice;
    uint32_t            _tscSlot;
    NVMTLTscDesc        _tscDesc;
}

- (uint32_t)tscSlot { return _tscSlot; }
- (NVMTLTscDesc)tscDesc { return _tscDesc; }

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLSamplerDescriptor *)descriptor
{
    if (!device || !descriptor) {
        return nil;
    }
    self = [super initWithDevice:device samplerDescriptor:descriptor];
    if (!self) {
        return nil;
    }

    _nvDevice = device;

    NVMTLSamplerDesc sd = {};
    sd.addr_u = toHwAddressMode(descriptor.sAddressMode);
    sd.addr_v = toHwAddressMode(descriptor.tAddressMode);
    sd.addr_w = toHwAddressMode(descriptor.rAddressMode);
    sd.mag_filter = (descriptor.magFilter == MTLSamplerMinMagFilterLinear)
        ? NVMTL_FILTER_LINEAR : NVMTL_FILTER_NEAREST;
    sd.min_filter = (descriptor.minFilter == MTLSamplerMinMagFilterLinear)
        ? NVMTL_FILTER_LINEAR : NVMTL_FILTER_NEAREST;
    if (descriptor.mipFilter == MTLSamplerMipFilterLinear) {
        sd.mip_filter = NVMTL_MIP_FILTER_LINEAR;
    } else if (descriptor.mipFilter == MTLSamplerMipFilterNearest) {
        sd.mip_filter = NVMTL_MIP_FILTER_NEAREST;
    } else {
        sd.mip_filter = NVMTL_MIP_FILTER_NONE;
    }
    sd.max_anisotropy = static_cast<uint32_t>(descriptor.maxAnisotropy ? descriptor.maxAnisotropy : 1u);
    sd.lod_min_clamp = descriptor.lodMinClamp;
    sd.lod_max_clamp = descriptor.lodMaxClamp;
    sd.normalized_coords = descriptor.normalizedCoordinates ? true : false;
    sd.compare_enable = (descriptor.compareFunction != MTLCompareFunctionNever);
    sd.compare_func = toHwCompareFunc(descriptor.compareFunction);
    if (descriptor.borderColor == MTLSamplerBorderColorOpaqueWhite) {
        sd.border_color = NVMTL_BORDER_OPAQUE_WHITE;
    } else if (descriptor.borderColor == MTLSamplerBorderColorOpaqueBlack) {
        sd.border_color = NVMTL_BORDER_OPAQUE_BLACK;
    } else {
        sd.border_color = NVMTL_BORDER_TRANSPARENT_BLACK;
    }

    nvmtl_sampler_pack_tsc(device.hwInfo, &sd, &_tscDesc);
    _tscSlot = [device allocTscSlotWithDescriptor:&_tscDesc];
    return self;
}

- (void)dealloc
{
    NVMTLDevice *dev = _nvDevice;
    if (dev && _tscSlot != 0u) {
        [dev freeTscSlot:_tscSlot];
        _tscSlot = 0u;
    }
}

@end

@implementation NVMTLDepthStencilState {
    NVMTLDepthStencilStateHW _hwState;
}

- (NVMTLDepthStencilStateHW)hwState { return _hwState; }

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLDepthStencilDescriptor *)descriptor
{
    if (!device || !descriptor) {
        return nil;
    }
    self = [super initWithDevice:device depthStencilDescriptor:descriptor];
    if (!self) {
        return nil;
    }

    memset(&_hwState, 0, sizeof(_hwState));
    _hwState.depth_compare = toHwCompareFunc(descriptor.depthCompareFunction);
    _hwState.depth_write_enable = descriptor.depthWriteEnabled ? true : false;
    _hwState.depth_test_enable =
        (descriptor.depthCompareFunction != MTLCompareFunctionAlways) || descriptor.depthWriteEnabled;

    MTLStencilDescriptor *f = descriptor.frontFaceStencil;
    MTLStencilDescriptor *b = descriptor.backFaceStencil;
    _hwState.stencil_enable = (f != nil || b != nil);

    if (f) {
        _hwState.front.compare = toHwCompareFunc(f.stencilCompareFunction);
        _hwState.front.stencil_fail = toHwStencilOp(f.stencilFailureOperation);
        _hwState.front.depth_fail = toHwStencilOp(f.depthFailureOperation);
        _hwState.front.depth_pass = toHwStencilOp(f.depthStencilPassOperation);
        _hwState.front.read_mask = static_cast<uint8_t>(f.readMask & 0xffu);
        _hwState.front.write_mask = static_cast<uint8_t>(f.writeMask & 0xffu);
    } else {
        _hwState.front.compare = NVMTL_CMP_ALWAYS;
        _hwState.front.read_mask = 0xffu;
        _hwState.front.write_mask = 0xffu;
    }

    if (b) {
        _hwState.back.compare = toHwCompareFunc(b.stencilCompareFunction);
        _hwState.back.stencil_fail = toHwStencilOp(b.stencilFailureOperation);
        _hwState.back.depth_fail = toHwStencilOp(b.depthFailureOperation);
        _hwState.back.depth_pass = toHwStencilOp(b.depthStencilPassOperation);
        _hwState.back.read_mask = static_cast<uint8_t>(b.readMask & 0xffu);
        _hwState.back.write_mask = static_cast<uint8_t>(b.writeMask & 0xffu);
    } else {
        _hwState.back = _hwState.front;
    }
    return self;
}

@end

@implementation NVMTLHeap {
    NVMTLDevice         *_nvDevice;
    NSUInteger           _size;
    NSUInteger           _usedSize;
    MTLStorageMode       _storageMode;
    MTLCPUCacheMode      _cpuCacheMode;
    MTLHazardTrackingMode _hazardTrackingMode;
    MTLHeapType          _heapType;
}

- (NVMTLDevice *)nvDevice { return _nvDevice; }
- (id)device { return _nvDevice; }
- (NSUInteger)size { return _size; }
- (NSUInteger)usedSize { return _usedSize; }
- (NSUInteger)currentAllocatedSize { return _size; }
- (MTLStorageMode)storageMode { return _storageMode; }
- (MTLCPUCacheMode)cpuCacheMode { return _cpuCacheMode; }
- (MTLHazardTrackingMode)hazardTrackingMode { return _hazardTrackingMode; }
- (MTLHeapType)type { return _heapType; }

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLHeapDescriptor *)descriptor
{
    if (!device || !descriptor) {
        return nil;
    }
    self = [super initWithType:descriptor.type options:descriptor.resourceOptions];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _size = descriptor.size;
    _usedSize = 0u;
    _storageMode = descriptor.storageMode;
    _cpuCacheMode = descriptor.cpuCacheMode;
    _hazardTrackingMode = descriptor.hazardTrackingMode;
    _heapType = descriptor.type;
    return self;
}

- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment
{
    (void)alignment;
    return (_size > _usedSize) ? (_size - _usedSize) : 0u;
}

- (nullable id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options
{
    id<MTLBuffer> buf = [_nvDevice newBufferWithLength:length options:options];
    if (buf) {
        _usedSize += length;
    }
    return buf;
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
{
    return [_nvDevice newTextureWithDescriptor:descriptor];
}

@end

@implementation NVMTLFence
@end
