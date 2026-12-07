//
// NVMTLCommandQueue.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "nvmtl_internal.hpp"

#include <cstring>

static constexpr size_t kCmdBufPushBytes = 256u * 1024u;

static MTLIOAccelCommandBufferStorage *resolveCmdBufStorage(MTLIOAccelCommandBuffer *cb)
{
    if ([cb respondsToSelector:@selector(commandBufferStorage)]) {
        MTLIOAccelCommandBufferStorage *s = [cb commandBufferStorage];
        if (s) {
            return s;
        }
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (abi->ivarCmdBufStorage >= 0) {
        const uint8_t *raw = reinterpret_cast<const uint8_t *>((__bridge const void *)cb);
        return *reinterpret_cast<MTLIOAccelCommandBufferStorage *const *>(raw + abi->ivarCmdBufStorage);
    }
    return nullptr;
}

static IOAccelResourceRef extractResourceRef(id resource)
{
    if (!resource) {
        return nullptr;
    }
    if ([resource respondsToSelector:@selector(resourceRef)]) {
        IOAccelResourceRef ref = [static_cast<MTLIOAccelResource *>(resource) resourceRef];
        if (ref) {
            return ref;
        }
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (abi->ivarResourceRes >= 0 && [resource isKindOfClass:objc_lookUpClass("MTLIOAccelResource")]) {
        const uint8_t *raw = reinterpret_cast<const uint8_t *>((__bridge const void *)resource);
        return *reinterpret_cast<const IOAccelResourceRef *>(
            raw + abi->ivarResourceRes + kNVMTLResourcePrivateRefOff);
    }
    return nullptr;
}

@implementation NVMTLCommandQueue {
    NVMTLDevice *_nvDevice;
    BOOL         _channelInitialized;
}

- (NVMTLDevice *)nvDevice { return _nvDevice; }
- (BOOL)channelInitialized { return _channelInitialized; }
- (void)setChannelInitialized:(BOOL)v { _channelInitialized = v; }

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                  maxCommandBufferCount:(NSUInteger)maxCommandBufferCount
{
    if (!device) {
        return nil;
    }
    NSUInteger count = maxCommandBufferCount ? maxCommandBufferCount : 64u;
    self = [super initWithDevice:device maxCommandBufferCount:count];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _channelInitialized = NO;
    return self;
}

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(nullable MTLCommandQueueDescriptor *)descriptor
{
    if (!device) {
        return nil;
    }
    if (descriptor && [MTLIOAccelCommandQueue instancesRespondToSelector:@selector(initWithDevice:descriptor:)]) {
        self = [super initWithDevice:device descriptor:descriptor];
        if (!self) {
            return nil;
        }
        _nvDevice = device;
        _channelInitialized = NO;
        return self;
    }
    NSUInteger count = descriptor ? descriptor.maxCommandBufferCount : 64u;
    return [self initWithDevice:device maxCommandBufferCount:(count ? count : 64u)];
}

- (nullable id<MTLCommandBuffer>)commandBuffer
{
    return static_cast<id<MTLCommandBuffer>>(
        [[NVMTLCommandBuffer alloc] initWithQueue:self
                               retainedReferences:YES
                             synchronousDebugMode:NO]);
}

- (nullable id<MTLCommandBuffer>)commandBufferWithUnretainedReferences
{
    return static_cast<id<MTLCommandBuffer>>(
        [[NVMTLCommandBuffer alloc] initWithQueue:self
                               retainedReferences:NO
                             synchronousDebugMode:NO]);
}

- (nullable id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor *)descriptor
{
    BOOL retained = descriptor ? descriptor.retainedReferences : YES;
    return static_cast<id<MTLCommandBuffer>>(
        [[NVMTLCommandBuffer alloc] initWithQueue:self
                               retainedReferences:retained
                             synchronousDebugMode:NO]);
}

@end

@implementation NVMTLCommandBuffer {
    NVMTLDevice           *_nvDevice;
    NVMTLCommandQueue     *_nvQueue;
    BOOL                   _retainedRefs;
    BOOL                   _segmentActive;
    NSMutableArray        *_retainedObjects;
    NVMTLGpuSlabAlloc      _pushSlab;
    NVMTLPushBuf           _pb;
    size_t                 _flushedDwords;
    std::vector<uint8_t>   _fallbackPushBuf;
}

- (NVMTLDevice *)nvDevice { return _nvDevice; }
- (NVMTLCommandQueue *)nvQueue { return _nvQueue; }
- (NVMTLPushBuf *)pushBuffer { return &_pb; }

- (void)allocateFreshPushSlab
{
    _pushSlab = [_nvDevice allocTransientGpuBytes:kCmdBufPushBytes align:256u];
    _flushedDwords = 0u;
    if (_pushSlab.valid && _pushSlab.cpuPtr) {
        nvmtl_push_init(
            &_pb,
            static_cast<uint32_t *>(_pushSlab.cpuPtr),
            _pushSlab.size / sizeof(uint32_t),
            _pushSlab.gpuVa);
    } else {
        _fallbackPushBuf.resize(kCmdBufPushBytes);
        nvmtl_push_init(
            &_pb,
            reinterpret_cast<uint32_t *>(_fallbackPushBuf.data()),
            _fallbackPushBuf.size() / sizeof(uint32_t),
            reinterpret_cast<uint64_t>(_fallbackPushBuf.data()));
    }
}

- (nullable instancetype)initWithQueue:(NVMTLCommandQueue *)queue
                    retainedReferences:(BOOL)retainedReferences
                  synchronousDebugMode:(BOOL)synchronousDebugMode
{
    if (!queue) {
        return nil;
    }
    self = [super initWithQueue:queue
             retainedReferences:retainedReferences
           synchronousDebugMode:synchronousDebugMode];
    if (!self) {
        return nil;
    }

    _nvQueue = queue;
    _nvDevice = queue.nvDevice;
    _retainedRefs = retainedReferences;
    if (_retainedRefs) {
        _retainedObjects = [NSMutableArray arrayWithCapacity:32];
    }

    [self allocateFreshPushSlab];
    [self trackResource:[_nvDevice backingPoolBuffer]];

    if (!_nvQueue.channelInitialized) {
        nvmtl_emit_channel_init(
            _nvDevice.hwInfo,
            &_pb,
            _nvDevice.ticPoolGpuVa,
            _nvDevice.ticPoolCapacity,
            _nvDevice.tscPoolGpuVa,
            _nvDevice.tscPoolCapacity,
            _nvDevice.zeroPageGpuVa,
            _nvDevice.drawCb0GpuVa);
        _nvQueue.channelInitialized = YES;
    }

    return self;
}

- (NVMTLGpuSlabAlloc)allocTransientBytes:(size_t)size align:(size_t)align
{
    return [_nvDevice allocTransientGpuBytes:size align:align];
}

- (void)trackResource:(nullable id)resource
{
    if (!resource) {
        return;
    }
    if (_retainedRefs && _retainedObjects) {
        [_retainedObjects addObject:resource];
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (!abi->resourceListAddResource || ![self respondsToSelector:@selector(akResourceList)]) {
        return;
    }
    void *resList = [self akResourceList];
    IOAccelResourceRef resRef = extractResourceRef(resource);
    if (resList && resRef) {
        // Usage bitmask 0x3 = read | write residency tracking.
        abi->resourceListAddResource(resList, resRef, 3u);
    }
}

- (void)ensureSegmentBegunWithStorage:(MTLIOAccelCommandBufferStorage *)storage
{
    if (_segmentActive || !storage) {
        return;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (abi->beginSegment) {
        uint8_t *raw = reinterpret_cast<uint8_t *>(storage);
        void *cur = *reinterpret_cast<void **>(raw + kNVMTLStorageKernelCmdCurOff);
        abi->beginSegment(storage, cur);
        _segmentActive = YES;
    }
}

- (void)finishActiveSegmentWithStorage:(MTLIOAccelCommandBufferStorage *)storage
{
    if (!_segmentActive || !storage) {
        return;
    }
    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    if (abi->endSegment) {
        abi->endSegment(storage);
    }
    if (abi->getSegmentListPointers && abi->growSegmentList) {
        void *segStart = nullptr;
        void *segCur = nullptr;
        void *segEnd = nullptr;
        abi->getSegmentListPointers(storage, &segStart, &segCur, &segEnd);
        if (segCur && segEnd &&
            static_cast<size_t>(static_cast<uint8_t *>(segEnd) - static_cast<uint8_t *>(segCur)) <= 0x3ffu) {
            abi->growSegmentList(storage);
        }
    }
    _segmentActive = NO;
}

- (void)flushPushBufferToGpfifoWithSync:(BOOL)sync
{
    size_t totalDw = nvmtl_push_dwords(&_pb);
    if (totalDw <= _flushedDwords) {
        return;
    }

    size_t pendingDw = totalDw - _flushedDwords;
    NVMTLGpfifoWireEntry entry = {};
    entry.gpu_va = _pb.gpu_va + static_cast<uint64_t>(_flushedDwords) * sizeof(uint32_t);
    entry.dword_count = static_cast<uint32_t>(pendingDw);
    entry.flags = sync ? NVMTL_GPFIFO_FLAG_SYNC : 0u;

    uint8_t packet[32] = {};
    size_t pktSize = nvmtl_encode_gpfifo_kernel_cmd(packet, sizeof(packet), &entry, 1u);
    if (pktSize == 0u) {
        return;
    }

    const NVMTLDynamicABI *abi = nvmtl_get_abi();
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);

    if (storage) {
        [self ensureSegmentBegunWithStorage:storage];
        uint8_t *raw = reinterpret_cast<uint8_t *>(storage);
        void **curSlot = reinterpret_cast<void **>(raw + kNVMTLStorageKernelCmdCurOff);
        void **endSlot = reinterpret_cast<void **>(raw + kNVMTLStorageKernelCmdEndOff);
        uint8_t *cur = static_cast<uint8_t *>(*curSlot);
        uint8_t *end = static_cast<uint8_t *>(*endSlot);

        if ((!cur || !end || static_cast<size_t>(end - cur) < pktSize) && abi->growKernelCommandBuffer) {
            uint32_t growBytes = (pktSize > 1024u) ? static_cast<uint32_t>(pktSize) : 1024u;
            abi->growKernelCommandBuffer(storage, growBytes);
            cur = static_cast<uint8_t *>(*curSlot);
            end = static_cast<uint8_t *>(*endSlot);
        }
        if (cur && end && static_cast<size_t>(end - cur) >= pktSize) {
            memcpy(cur, packet, pktSize);
            *curSlot = cur + pktSize;
        }
    }

    _flushedDwords = totalDw;
    if (_pb.limit - _pb.cur < 4096) {
        [self allocateFreshPushSlab];
    }
}

- (nullable id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor
{
    NVMTLRenderCommandEncoder *enc =
        [[NVMTLRenderCommandEncoder alloc] initWithCommandBuffer:self descriptor:renderPassDescriptor];
    if (enc && [self respondsToSelector:@selector(setCurrentCommandEncoder:)]) {
        [self setCurrentCommandEncoder:enc];
    }
    return static_cast<id<MTLRenderCommandEncoder>>(enc);
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoder
{
    return [self computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType
{
    NVMTLComputeCommandEncoder *enc =
        [[NVMTLComputeCommandEncoder alloc] initWithCommandBuffer:self dispatchType:dispatchType];
    if (enc && [self respondsToSelector:@selector(setCurrentCommandEncoder:)]) {
        [self setCurrentCommandEncoder:enc];
    }
    return static_cast<id<MTLComputeCommandEncoder>>(enc);
}

- (nullable id<MTLBlitCommandEncoder>)blitCommandEncoder
{
    NVMTLBlitCommandEncoder *enc =
        [[NVMTLBlitCommandEncoder alloc] initWithCommandBuffer:self];
    if (enc && [self respondsToSelector:@selector(setCurrentCommandEncoder:)]) {
        [self setCurrentCommandEncoder:enc];
    }
    return static_cast<id<MTLBlitCommandEncoder>>(enc);
}

- (void)presentDrawable:(id<MTLDrawable>)drawable
{
    [self flushPushBufferToGpfifoWithSync:YES];
    if (drawable && _retainedRefs && _retainedObjects) {
        [_retainedObjects addObject:drawable];
    }
    [super presentDrawable:drawable];
}

- (void)commit
{
    [self flushPushBufferToGpfifoWithSync:YES];
    [self finishActiveSegmentWithStorage:resolveCmdBufStorage(self)];
    [super commit];
}

@end
