//
// NVMTLDevice.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "nvmtl_internal.hpp"
#import <IOKit/IOKitKeys.h>

#include <cstdlib>
#include <cstring>
#include <sys/stat.h>

static constexpr uint32_t kTicPoolCapacity = 65536u;
static constexpr uint32_t kTscPoolCapacity = 4096u;
static constexpr size_t   kZeroPageOffset  = 0x00000000u;
static constexpr size_t   kDrawCb0Offset   = 0x00001000u;
static constexpr size_t   kTicPoolOffset   = 0x00002000u;
static constexpr size_t   kTscPoolOffset   = 0x00202000u;
static constexpr size_t   kShaderPoolOff   = 0x00400000u;
static constexpr size_t   kShaderPoolSize  = 0x01000000u;
static constexpr size_t   kRingPoolOff     = 0x01400000u;
static constexpr size_t   kRingPoolSize    = 0x00C00000u;
static constexpr size_t   kUnifiedPoolSize = 0x02000000u;

static uint32_t readIORegU32(io_service_t port, CFStringRef key, uint32_t fallback)
{
    if (port == IO_OBJECT_NULL) {
        return fallback;
    }
    CFTypeRef val = IORegistryEntryCreateCFProperty(port, key, kCFAllocatorDefault, 0);
    if (!val) {
        return fallback;
    }
    uint32_t out = fallback;
    if (CFGetTypeID(val) == CFNumberGetTypeID()) {
        uint64_t num = 0;
        if (CFNumberGetValue(static_cast<CFNumberRef>(val), kCFNumberSInt64Type, &num)) {
            out = static_cast<uint32_t>(num);
        }
    } else if (CFGetTypeID(val) == CFDataGetTypeID()) {
        CFDataRef data = static_cast<CFDataRef>(val);
        if (CFDataGetLength(data) >= 4) {
            memcpy(&out, CFDataGetBytePtr(data), sizeof(out));
        }
    }
    CFRelease(val);
    return out;
}

static std::string readIORegString(io_service_t port, CFStringRef key, const char *fallback)
{
    if (port == IO_OBJECT_NULL) {
        return fallback;
    }
    CFTypeRef val = IORegistryEntryCreateCFProperty(port, key, kCFAllocatorDefault, 0);
    if (!val) {
        return fallback;
    }
    std::string out = fallback;
    if (CFGetTypeID(val) == CFStringGetTypeID()) {
        char buf[128] = {};
        if (CFStringGetCString(static_cast<CFStringRef>(val), buf, sizeof(buf), kCFStringEncodingUTF8)) {
            out = buf;
        }
    }
    CFRelease(val);
    return out;
}

static size_t alignUp(size_t val, size_t align)
{
    if (align <= 1u) {
        return val;
    }
    return (val + align - 1u) & ~(align - 1u);
}

@implementation NVMTLDevice {
    NVMTLDeviceInfo _hwInfo;
    NVAirCompiler  *_airCompiler;
    std::string     _cacheDir;
    NSString       *_deviceName;
    io_service_t    _displayStatePort;

    NVMTLBuffer    *_poolBuffer;
    uint8_t        *_poolCpuBase;
    uint64_t        _poolGpuBase;
    bool            _poolHeapOwned;

    std::mutex            _poolLock;
    std::vector<uint32_t> _freeTicSlots;
    uint32_t              _nextTicSlot;
    std::vector<uint32_t> _freeTscSlots;
    uint32_t              _nextTscSlot;
    size_t                _shaderCursor;
    size_t                _ringCursor;
}

- (nullable instancetype)initWithAcceleratorPort:(io_service_t)acceleratorPort
{
    self = [super initWithAcceleratorPort:acceleratorPort];
    if (!self) {
        return nil;
    }

    (void)nvmtl_get_abi();

    uint32_t sm = readIORegU32(acceleratorPort, CFSTR("NVSMVersion"), 75u);
    uint32_t clsGpfifo = readIORegU32(acceleratorPort, CFSTR("NVClassGpfifo"), 0u);
    uint32_t clsEng3D = readIORegU32(acceleratorPort, CFSTR("NVClassEng3D"), 0u);
    uint32_t clsCompute = readIORegU32(acceleratorPort, CFSTR("NVClassCompute"), 0u);
    uint32_t clsCopy = readIORegU32(acceleratorPort, CFSTR("NVClassCopy"), 0u);
    uint32_t vramMb = readIORegU32(acceleratorPort, CFSTR("VRAM,totalMB"), 0u);
    std::string chip = readIORegString(acceleratorPort, CFSTR("NVChipName"), "NVIDIA GPU");

    // Track the parent IOPCIDevice so isHeadless reflects live NVDisplayConnectedMask hotplug updates.
    _displayStatePort = IO_OBJECT_NULL;
    if (acceleratorPort != IO_OBJECT_NULL) {
        io_service_t parent = IO_OBJECT_NULL;
        if (IORegistryEntryGetParentEntry(acceleratorPort, kIOServicePlane, &parent) == KERN_SUCCESS &&
            parent != IO_OBJECT_NULL) {
            _displayStatePort = parent;
        } else {
            IOObjectRetain(acceleratorPort);
            _displayStatePort = acceleratorPort;
        }
    }

    uint64_t vramBytes = vramMb ? (static_cast<uint64_t>(vramMb) * 1024ull * 1024ull)
                                : [super recommendedMaxWorkingSetSize];
    if (vramBytes == 0u) {
        vramBytes = 4ull * 1024ull * 1024ull * 1024ull;
    }

    if (!nvmtl_device_info_init(
            static_cast<uint8_t>(sm),
            static_cast<uint16_t>(clsGpfifo),
            static_cast<uint16_t>(clsEng3D),
            static_cast<uint16_t>(clsCompute),
            static_cast<uint16_t>(clsCopy),
            vramBytes,
            chip.c_str(),
            &_hwInfo)) {
        return nil;
    }

    _deviceName = [NSString stringWithUTF8String:_hwInfo.chip_name];
    if ([self respondsToSelector:@selector(setDeviceProfile:)]) {
        // Profile 10002 advertises Mac2 + Metal3 feature support in Metal.framework.
        [self setDeviceProfile:10002u];
    }

    _airCompiler = nvair_compiler_create(_hwInfo.sm);
    if (!_airCompiler) {
        return nil;
    }

    NSString *cachesDir = nil;
    NSArray<NSString *> *paths = NSSearchPathForDirectoriesInDomains(
        NSCachesDirectory, NSUserDomainMask, YES);
    if (paths.count > 0) {
        cachesDir = [paths[0] stringByAppendingPathComponent:@"com.lzhoang2801.NVMTLDriver"];
    } else {
        cachesDir = [NSTemporaryDirectory() stringByAppendingPathComponent:@"com.lzhoang2801.NVMTLDriver"];
    }
    if (cachesDir) {
        [[NSFileManager defaultManager] createDirectoryAtPath:cachesDir
                                  withIntermediateDirectories:YES
                                                   attributes:nil
                                                        error:nil];
        _cacheDir = cachesDir.UTF8String;
    }

    _poolBuffer = [[NVMTLBuffer alloc] initWithDevice:self
                                               length:kUnifiedPoolSize
                                              options:MTLResourceStorageModeShared
                                                bytes:nullptr
                                               noCopy:NO
                                          deallocator:nil];
    if (_poolBuffer && [_poolBuffer contents] && [_poolBuffer gpuAddress] != 0u) {
        _poolCpuBase = static_cast<uint8_t *>([_poolBuffer contents]);
        _poolGpuBase = [_poolBuffer gpuAddress];
        _poolHeapOwned = false;
    } else {
        void *mem = nullptr;
        if (posix_memalign(&mem, 4096u, kUnifiedPoolSize) != 0 || !mem) {
            nvair_compiler_destroy(_airCompiler);
            _airCompiler = nullptr;
            return nil;
        }
        _poolCpuBase = static_cast<uint8_t *>(mem);
        _poolGpuBase = reinterpret_cast<uint64_t>(mem);
        _poolHeapOwned = true;
    }
    memset(_poolCpuBase, 0, kShaderPoolOff);

    // Reserve slot 0 for null TIC and default nearest-clamp TSC.
    NVMTLTicDesc nullTic = {};
    nvmtl_null_pack_tic(&_hwInfo, _poolGpuBase + kZeroPageOffset, &nullTic);
    memcpy(_poolCpuBase + kTicPoolOffset, &nullTic, sizeof(nullTic));
    _nextTicSlot = 1u;

    NVMTLSamplerDesc defaultSamp = {};
    defaultSamp.addr_u = NVMTL_ADDR_CLAMP_TO_EDGE;
    defaultSamp.addr_v = NVMTL_ADDR_CLAMP_TO_EDGE;
    defaultSamp.addr_w = NVMTL_ADDR_CLAMP_TO_EDGE;
    defaultSamp.mag_filter = NVMTL_FILTER_NEAREST;
    defaultSamp.min_filter = NVMTL_FILTER_NEAREST;
    defaultSamp.mip_filter = NVMTL_MIP_FILTER_NONE;
    defaultSamp.max_anisotropy = 1u;
    defaultSamp.normalized_coords = true;
    NVMTLTscDesc defaultTsc = {};
    nvmtl_sampler_pack_tsc(&_hwInfo, &defaultSamp, &defaultTsc);
    memcpy(_poolCpuBase + kTscPoolOffset, &defaultTsc, sizeof(defaultTsc));
    _nextTscSlot = 1u;

    _shaderCursor = 0u;
    _ringCursor = 0u;
    return self;
}

- (void)dealloc
{
    if (_airCompiler) {
        nvair_compiler_destroy(_airCompiler);
        _airCompiler = nullptr;
    }
    if (_poolHeapOwned && _poolCpuBase) {
        free(_poolCpuBase);
        _poolCpuBase = nullptr;
    }
    if (_displayStatePort != IO_OBJECT_NULL) {
        IOObjectRelease(_displayStatePort);
        _displayStatePort = IO_OBJECT_NULL;
    }
}

- (const NVMTLDeviceInfo *)hwInfo { return &_hwInfo; }
- (NVAirCompiler *)airCompiler { return _airCompiler; }
- (const char *)shaderCacheDir { return _cacheDir.empty() ? nullptr : _cacheDir.c_str(); }
- (uint64_t)ticPoolGpuVa { return _poolGpuBase + kTicPoolOffset; }
- (uint32_t)ticPoolCapacity { return kTicPoolCapacity; }
- (uint64_t)tscPoolGpuVa { return _poolGpuBase + kTscPoolOffset; }
- (uint32_t)tscPoolCapacity { return kTscPoolCapacity; }
- (uint64_t)zeroPageGpuVa { return _poolGpuBase + kZeroPageOffset; }
- (uint64_t)drawCb0GpuVa { return _poolGpuBase + kDrawCb0Offset; }
- (NVMTLBuffer *)backingPoolBuffer { return _poolBuffer; }

- (uint32_t)allocTicSlotWithDescriptor:(const NVMTLTicDesc *)tic
{
    if (!tic || !_poolCpuBase) {
        return 0u;
    }
    std::lock_guard<std::mutex> lock(_poolLock);
    uint32_t slot = 0u;
    if (!_freeTicSlots.empty()) {
        slot = _freeTicSlots.back();
        _freeTicSlots.pop_back();
    } else if (_nextTicSlot < kTicPoolCapacity) {
        slot = _nextTicSlot++;
    } else {
        return 0u;
    }
    memcpy(_poolCpuBase + kTicPoolOffset + static_cast<size_t>(slot) * NVMTL_TIC_SIZE,
           tic, sizeof(*tic));
    return slot;
}

- (void)freeTicSlot:(uint32_t)slot
{
    if (slot == 0u || slot >= kTicPoolCapacity) {
        return;
    }
    std::lock_guard<std::mutex> lock(_poolLock);
    _freeTicSlots.push_back(slot);
}

- (uint32_t)allocTscSlotWithDescriptor:(const NVMTLTscDesc *)tsc
{
    if (!tsc || !_poolCpuBase) {
        return 0u;
    }
    std::lock_guard<std::mutex> lock(_poolLock);
    uint32_t slot = 0u;
    if (!_freeTscSlots.empty()) {
        slot = _freeTscSlots.back();
        _freeTscSlots.pop_back();
    } else if (_nextTscSlot < kTscPoolCapacity) {
        slot = _nextTscSlot++;
    } else {
        return 0u;
    }
    memcpy(_poolCpuBase + kTscPoolOffset + static_cast<size_t>(slot) * NVMTL_TSC_SIZE,
           tsc, sizeof(*tsc));
    return slot;
}

- (void)freeTscSlot:(uint32_t)slot
{
    if (slot == 0u || slot >= kTscPoolCapacity) {
        return;
    }
    std::lock_guard<std::mutex> lock(_poolLock);
    _freeTscSlots.push_back(slot);
}

- (NVMTLShaderCodeSlice)uploadShaderResult:(const NVAirShaderResult *)result
                                includeSph:(BOOL)includeSph
{
    NVMTLShaderCodeSlice slice = {};
    if (!result || !result->code || result->code_size == 0u || !_poolCpuBase) {
        return slice;
    }

    const size_t sphBytes = includeSph ? sizeof(result->sph) : 0u;
    const size_t totalBytes = sphBytes + static_cast<size_t>(result->code_size);

    std::lock_guard<std::mutex> lock(_poolLock);
    size_t off = alignUp(_shaderCursor, 256u);
    if (off + totalBytes > kShaderPoolSize) {
        off = 0u;
    }
    if (totalBytes > kShaderPoolSize) {
        return slice;
    }

    uint8_t *dst = _poolCpuBase + kShaderPoolOff + off;
    if (includeSph) {
        memcpy(dst, result->sph, sphBytes);
    }
    memcpy(dst + sphBytes, result->code, result->code_size);
    _shaderCursor = off + totalBytes;

    slice.gpuVa = _poolGpuBase + kShaderPoolOff + off;
    slice.totalSize = static_cast<uint32_t>(totalBytes);
    slice.numGprs = result->num_gprs;
    slice.smemSize = result->smem_size;
    slice.localSize[0] = result->local_size[0];
    slice.localSize[1] = result->local_size[1];
    slice.localSize[2] = result->local_size[2];
    slice.valid = true;
    return slice;
}

- (NVMTLGpuSlabAlloc)allocTransientGpuBytes:(size_t)size align:(size_t)align
{
    NVMTLGpuSlabAlloc out = {};
    if (size == 0u || size > kRingPoolSize || !_poolCpuBase) {
        return out;
    }
    if (align < 16u) {
        align = 16u;
    }

    std::lock_guard<std::mutex> lock(_poolLock);
    size_t off = alignUp(_ringCursor, align);
    if (off + size > kRingPoolSize) {
        off = 0u;
    }
    _ringCursor = off + size;

    out.gpuVa = _poolGpuBase + kRingPoolOff + off;
    out.cpuPtr = _poolCpuBase + kRingPoolOff + off;
    out.size = size;
    out.valid = true;
    return out;
}

- (NSString *)name { return _deviceName; }
- (unsigned long long)featureProfile { return 10002ull; }
- (BOOL)isLowPower { return NO; }
- (BOOL)isHeadless { return (readIORegU32(_displayStatePort, CFSTR("NVDisplayConnectedMask"), 0u) == 0u) ? YES : NO; }
- (BOOL)isRemovable { return NO; }
- (BOOL)hasUnifiedMemory { return NO; }
- (BOOL)isDepth24Stencil8PixelFormatSupported { return YES; }
- (BOOL)areProgrammableSamplePositionsSupported { return YES; }
- (BOOL)areRasterOrderGroupsSupported { return NO; }
- (BOOL)supports32BitFloatFiltering { return YES; }
- (BOOL)supports32BitMSAA { return YES; }
- (BOOL)supportsBCTextureCompression { return YES; }
- (BOOL)supportsPullModelInterpolation { return YES; }
- (BOOL)supportsShaderBarycentricCoordinates { return YES; }
- (BOOL)supportsQueryTextureLOD { return YES; }
- (MTLReadWriteTextureTier)readWriteTextureSupport { return MTLReadWriteTextureTier2; }
- (MTLArgumentBuffersTier)argumentBuffersSupport { return MTLArgumentBuffersTier2; }
- (NSUInteger)maxThreadgroupMemoryLength { return 32768u; }
- (MTLSize)maxThreadsPerThreadgroup { return MTLSizeMake(1024u, 1024u, 64u); }
- (NSUInteger)maxBufferLength
{
    NSUInteger superMax = [super maxBufferLength];
    return superMax ? superMax : static_cast<NSUInteger>(1024ull * 1024ull * 1024ull);
}
- (uint64_t)recommendedMaxWorkingSetSize { return _hwInfo.vram_bytes; }

- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily
{
    switch (gpuFamily) {
    case MTLGPUFamilyCommon1:
    case MTLGPUFamilyCommon2:
    case MTLGPUFamilyCommon3:
    case MTLGPUFamilyMac2:
    case MTLGPUFamilyMetal3:
        return YES;
    default:
        return NO;
    }
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-implementations"
- (BOOL)supportsFeatureSet:(MTLFeatureSet)featureSet
{
    switch (static_cast<NSUInteger>(featureSet)) {
    case 10000: // macOS_GPUFamily1_v1
    case 10001: // macOS_GPUFamily1_v2
    case 10002: // macOS_ReadWriteTextureTier2
    case 10003: // macOS_GPUFamily1_v3
    case 10004: // macOS_GPUFamily1_v4
    case 10005: // macOS_GPUFamily2_v1
        return YES;
    default:
        return NO;
    }
}
#pragma clang diagnostic pop

- (nullable id<MTLCommandQueue>)newCommandQueue
{
    return [self newCommandQueueWithMaxCommandBufferCount:64u];
}

- (nullable id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)maxCommandBufferCount
{
    return static_cast<id<MTLCommandQueue>>(
        [[NVMTLCommandQueue alloc] initWithDevice:self
                            maxCommandBufferCount:(maxCommandBufferCount ? maxCommandBufferCount : 64u)]);
}

- (nullable id<MTLCommandQueue>)newCommandQueueWithDescriptor:(MTLCommandQueueDescriptor *)descriptor
{
    return static_cast<id<MTLCommandQueue>>(
        [[NVMTLCommandQueue alloc] initWithDevice:self descriptor:descriptor]);
}

- (nullable id<MTLBuffer>)newBufferWithLength:(NSUInteger)length
                                      options:(MTLResourceOptions)options
{
    return static_cast<id<MTLBuffer>>(
        [[NVMTLBuffer alloc] initWithDevice:self
                                     length:length
                                    options:options
                                      bytes:nullptr
                                     noCopy:NO
                                deallocator:nil]);
}

- (nullable id<MTLBuffer>)newBufferWithBytes:(const void *)pointer
                                      length:(NSUInteger)length
                                     options:(MTLResourceOptions)options
{
    return static_cast<id<MTLBuffer>>(
        [[NVMTLBuffer alloc] initWithDevice:self
                                     length:length
                                    options:options
                                      bytes:pointer
                                     noCopy:NO
                                deallocator:nil]);
}

- (nullable id<MTLBuffer>)newBufferWithBytesNoCopy:(void *)pointer
                                            length:(NSUInteger)length
                                           options:(MTLResourceOptions)options
                                       deallocator:(nullable void (^)(void *, NSUInteger))deallocator
{
    return static_cast<id<MTLBuffer>>(
        [[NVMTLBuffer alloc] initWithDevice:self
                                     length:length
                                    options:options
                                      bytes:pointer
                                     noCopy:YES
                                deallocator:deallocator]);
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
{
    return static_cast<id<MTLTexture>>(
        [[NVMTLTexture alloc] initWithDevice:self descriptor:descriptor]);
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                          iosurface:(IOSurfaceRef)iosurface
                                              plane:(NSUInteger)plane
{
    return static_cast<id<MTLTexture>>(
        [[NVMTLTexture alloc] initWithDevice:self
                                  descriptor:descriptor
                                   iosurface:iosurface
                                       plane:plane]);
}

- (nullable id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)descriptor
{
    return static_cast<id<MTLSamplerState>>(
        [[NVMTLSamplerState alloc] initWithDevice:self descriptor:descriptor]);
}

- (nullable id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)descriptor
{
    return static_cast<id<MTLDepthStencilState>>(
        [[NVMTLDepthStencilState alloc] initWithDevice:self descriptor:descriptor]);
}

- (nullable id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor *)descriptor
{
    return static_cast<id<MTLHeap>>(
        [[NVMTLHeap alloc] initWithDevice:self descriptor:descriptor]);
}

- (nullable id<MTLFence>)newFence
{
    return static_cast<id<MTLFence>>([[NVMTLFence alloc] initWithDevice:self]);
}

- (nullable id<MTLLibrary>)newLibraryWithData:(dispatch_data_t)data
                                        error:(NSError * _Nullable * _Nullable)error
{
    if (!data) {
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:NVAIR_ERR_INVALID_ARG
                                     userInfo:@{NSLocalizedDescriptionKey: @"Empty metallib data"}];
        }
        return nil;
    }

    NSMutableData *buf = [NSMutableData dataWithCapacity:dispatch_data_get_size(data)];
    dispatch_data_apply(data, ^bool(dispatch_data_t, size_t, const void *ptr, size_t sz) {
        [buf appendBytes:ptr length:sz];
        return true;
    });

    return static_cast<id<MTLLibrary>>(
        [[NVMTLLibrary alloc] initWithDevice:self metallibData:buf error:error]);
}

- (nullable id<MTLLibrary>)newLibraryWithFile:(NSString *)filepath
                                        error:(NSError * _Nullable * _Nullable)error
{
    NSData *data = [NSData dataWithContentsOfFile:filepath options:0 error:error];
    if (!data) {
        return nil;
    }
    return static_cast<id<MTLLibrary>>(
        [[NVMTLLibrary alloc] initWithDevice:self metallibData:data error:error]);
}

- (nullable id<MTLLibrary>)newLibraryWithURL:(NSURL *)url
                                       error:(NSError * _Nullable * _Nullable)error
{
    NSData *data = [NSData dataWithContentsOfURL:url options:0 error:error];
    if (!data) {
        return nil;
    }
    return static_cast<id<MTLLibrary>>(
        [[NVMTLLibrary alloc] initWithDevice:self metallibData:data error:error]);
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                                      error:(NSError * _Nullable * _Nullable)error
{
    return static_cast<id<MTLRenderPipelineState>>(
        [[NVMTLRenderPipelineState alloc] initWithDevice:self descriptor:descriptor error:error]);
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                                    options:(MTLPipelineOption)options
                                                                 reflection:(MTLAutoreleasedRenderPipelineReflection * _Nullable)reflection
                                                                      error:(NSError * _Nullable * _Nullable)error
{
    (void)options;
    if (reflection) {
        *reflection = nil;
    }
    return [self newRenderPipelineStateWithDescriptor:descriptor error:error];
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler
{
    if (!completionHandler) {
        return;
    }
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descriptor error:&err];
    completionHandler(pso, err);
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                                                      error:(NSError * _Nullable * _Nullable)error
{
    return static_cast<id<MTLComputePipelineState>>(
        [[NVMTLComputePipelineState alloc] initWithDevice:self
                                                 function:computeFunction
                                               descriptor:nil
                                                    error:error]);
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                                                    options:(MTLPipelineOption)options
                                                                 reflection:(MTLAutoreleasedComputePipelineReflection * _Nullable)reflection
                                                                      error:(NSError * _Nullable * _Nullable)error
{
    (void)options;
    if (reflection) {
        *reflection = nil;
    }
    return [self newComputePipelineStateWithFunction:computeFunction error:error];
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                                      options:(MTLPipelineOption)options
                                                                   reflection:(MTLAutoreleasedComputePipelineReflection * _Nullable)reflection
                                                                        error:(NSError * _Nullable * _Nullable)error
{
    (void)options;
    if (reflection) {
        *reflection = nil;
    }
    return static_cast<id<MTLComputePipelineState>>(
        [[NVMTLComputePipelineState alloc] initWithDevice:self
                                                 function:descriptor.computeFunction
                                               descriptor:descriptor
                                                    error:error]);
}

- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                          completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler
{
    if (!completionHandler) {
        return;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [self newComputePipelineStateWithFunction:computeFunction error:&err];
    completionHandler(pso, err);
}

@end
