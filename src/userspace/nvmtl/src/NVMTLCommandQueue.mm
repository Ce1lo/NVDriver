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

@implementation NVMTLCommandQueue {
    NVMTLDevice *_nvDevice;
    BOOL         _channelInitialized;
}

- (NVMTLDevice *)nvDevice { return _nvDevice; }
- (BOOL)channelInitialized { return _channelInitialized; }
- (void)setChannelInitialized:(BOOL)v { _channelInitialized = v; }

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLCommandQueueDescriptor *)descriptor
{
    if (!device) {
        return nil;
    }
    self = [super initWithDevice:device descriptor:descriptor];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _channelInitialized = NO;
    return self;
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
    MTLIOAccelCommandBufferStorage *storage = resolveCmdBufStorage(self);
    if (storage && abi->allocResourceAtIndex) {
        (void)abi->allocResourceAtIndex(storage, resource, 0u);
    }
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

    if (storage && abi->beginKernelCommands && abi->endKernelCommands) {
        void *cur = nullptr;
        void *end = nullptr;
        abi->beginKernelCommands(storage, &cur, &end);
        if (cur && end && static_cast<size_t>(static_cast<uint8_t *>(end) - static_cast<uint8_t *>(cur)) < pktSize) {
            abi->endKernelCommands(storage, cur);
            if (abi->growKernelCommandBuffer) {
                abi->growKernelCommandBuffer(storage, static_cast<uint32_t>(pktSize));
            }
            cur = nullptr;
            end = nullptr;
            abi->beginKernelCommands(storage, &cur, &end);
        }
        if (cur && end && static_cast<size_t>(static_cast<uint8_t *>(end) - static_cast<uint8_t *>(cur)) >= pktSize) {
            memcpy(cur, packet, pktSize);
            abi->endKernelCommands(storage, static_cast<uint8_t *>(cur) + pktSize);
        } else if (cur) {
            abi->endKernelCommands(storage, cur);
        }
    } else if ([self respondsToSelector:@selector(getCurrentKernelCommandBufferStart:current:end:)]) {
        void *start = nullptr;
        void *cur = nullptr;
        void *end = nullptr;
        [self getCurrentKernelCommandBufferStart:&start current:&cur end:&end];
        if (cur && end && static_cast<size_t>(static_cast<uint8_t *>(end) - static_cast<uint8_t *>(cur)) < pktSize) {
            if ([self respondsToSelector:@selector(growKernelCommandBuffer:)]) {
                [self growKernelCommandBuffer:pktSize];
                [self getCurrentKernelCommandBufferStart:&start current:&cur end:&end];
            }
        }
        if (cur && end && static_cast<size_t>(static_cast<uint8_t *>(end) - static_cast<uint8_t *>(cur)) >= pktSize) {
            memcpy(cur, packet, pktSize);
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
    [super commit];
}

@end
