//
// NVMTLEncoders.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "nvmtl_internal.hpp"

#include <cstring>

static NVMTLLoadAction toHwLoadAction(MTLLoadAction a)
{
    switch (a) {
    case MTLLoadActionLoad:     return NVMTL_LOAD_LOAD;
    case MTLLoadActionClear:    return NVMTL_LOAD_CLEAR;
    case MTLLoadActionDontCare:
    default:                    return NVMTL_LOAD_DONT_CARE;
    }
}

static NVMTLPrimitiveType toHwPrimitiveType(MTLPrimitiveType p)
{
    switch (p) {
    case MTLPrimitiveTypePoint:         return NVMTL_PRIM_POINT;
    case MTLPrimitiveTypeLine:          return NVMTL_PRIM_LINE;
    case MTLPrimitiveTypeLineStrip:     return NVMTL_PRIM_LINE_STRIP;
    case MTLPrimitiveTypeTriangleStrip: return NVMTL_PRIM_TRIANGLE_STRIP;
    case MTLPrimitiveTypeTriangle:
    default:                            return NVMTL_PRIM_TRIANGLE;
    }
}

static uint64_t resolveBufferGpuVa(id<MTLBuffer> buf, NSUInteger offset)
{
    if (!buf) {
        return 0u;
    }
    if ([buf respondsToSelector:@selector(gpuAddress)]) {
        return [buf gpuAddress] + static_cast<uint64_t>(offset);
    }
    return 0u;
}

static uint32_t resolveTextureTicSlot(id<MTLTexture> tex)
{
    if (tex && [tex isKindOfClass:[NVMTLTexture class]]) {
        return static_cast<NVMTLTexture *>(tex).ticSlot;
    }
    return 0u;
}

static uint32_t resolveSamplerTscSlot(id<MTLSamplerState> samp)
{
    if (samp && [samp isKindOfClass:[NVMTLSamplerState class]]) {
        return static_cast<NVMTLSamplerState *>(samp).tscSlot;
    }
    return 0u;
}

@implementation NVMTLRenderCommandEncoder {
    NVMTLCommandBuffer        *_cmdBuf;
    NVMTLDevice               *_nvDevice;
    NVMTLRenderPipelineState  *_pipeline;
    NVMTLDepthStencilState    *_depthStencil;
    NVMTLRasterState           _raster;
    NVMTLRootCbuf              _vsCbuf;
    NVMTLRootCbuf              _fsCbuf;
    uint64_t                   _vsBufBaseVa[NV_ROOT_CBUF_MAX_BUFFERS];
    uint64_t                   _vsBufLen[NV_ROOT_CBUF_MAX_BUFFERS];
    uint64_t                   _fsBufBaseVa[NV_ROOT_CBUF_MAX_BUFFERS];
    uint64_t                   _fsBufLen[NV_ROOT_CBUF_MAX_BUFFERS];
    uint32_t                   _vsStreamDirtyMask;
    bool                       _hasDepth;
    bool                       _hasStencil;
    bool                       _rasterDirty;
    bool                       _dsDirty;
    bool                       _vsCbufDirty;
    bool                       _fsCbufDirty;
    uint32_t                   _frontStencilRef;
    uint32_t                   _backStencilRef;
    uint32_t                   _drawId;
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                    descriptor:(MTLRenderPassDescriptor *)descriptor
{
    if (!commandBuffer || !descriptor) {
        return nil;
    }
    self = [super initWithCommandBuffer:commandBuffer descriptor:descriptor];
    if (!self) {
        return nil;
    }

    _cmdBuf = commandBuffer;
    _nvDevice = commandBuffer.nvDevice;

    memset(&_raster, 0, sizeof(_raster));
    _raster.cull_mode = NVMTL_CULL_NONE;
    _raster.front_face = NVMTL_WINDING_CW;
    _raster.fill_mode = NVMTL_FILL_SOLID;
    _raster.depth_clip = true;
    _rasterDirty = true;
    _dsDirty = false;
    _vsCbufDirty = true;
    _fsCbufDirty = true;
    _frontStencilRef = 0u;
    _backStencilRef = 0u;
    _drawId = 0u;

    memset(&_vsCbuf, 0, sizeof(_vsCbuf));
    memset(&_fsCbuf, 0, sizeof(_fsCbuf));
    memset(_vsBufBaseVa, 0, sizeof(_vsBufBaseVa));
    memset(_vsBufLen, 0, sizeof(_vsBufLen));
    memset(_fsBufBaseVa, 0, sizeof(_fsBufBaseVa));
    memset(_fsBufLen, 0, sizeof(_fsBufLen));
    _vsStreamDirtyMask = 0u;

    NVMTLRenderPassDesc rp = {};
    uint32_t width = static_cast<uint32_t>(descriptor.renderTargetWidth);
    uint32_t height = static_cast<uint32_t>(descriptor.renderTargetHeight);
    uint32_t maxColor = 0u;

    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        MTLRenderPassColorAttachmentDescriptor *att = descriptor.colorAttachments[i];
        if (!att || !att.texture) {
            continue;
        }
        [_cmdBuf trackResource:att.texture];
        if ([att.texture isKindOfClass:[NVMTLTexture class]]) {
            NVMTLTexture *nvTex = static_cast<NVMTLTexture *>(att.texture);
            NVMTLColorAttachmentHW *dst = &rp.color[i];
            dst->enabled = true;
            dst->layout = nvTex.hwLayout;
            dst->gpu_va = nvTex.textureGpuVa;
            dst->mip_level = static_cast<uint32_t>(att.level);
            dst->base_slice = static_cast<uint32_t>(att.slice);
            dst->slice_count = 1u;
            dst->load_action = toHwLoadAction(att.loadAction);
            dst->clear_color[0] = static_cast<float>(att.clearColor.red);
            dst->clear_color[1] = static_cast<float>(att.clearColor.green);
            dst->clear_color[2] = static_cast<float>(att.clearColor.blue);
            dst->clear_color[3] = static_cast<float>(att.clearColor.alpha);
            maxColor = i + 1u;
            if (width == 0u) width = static_cast<uint32_t>(nvTex.width);
            if (height == 0u) height = static_cast<uint32_t>(nvTex.height);
            if (rp.sample_count == 0u) rp.sample_count = static_cast<uint32_t>(nvTex.sampleCount);
        }
    }

    MTLRenderPassDepthAttachmentDescriptor *datt = descriptor.depthAttachment;
    MTLRenderPassStencilAttachmentDescriptor *satt = descriptor.stencilAttachment;
    id<MTLTexture> dsTex = datt.texture ? datt.texture : satt.texture;
    if (dsTex && [dsTex isKindOfClass:[NVMTLTexture class]]) {
        [_cmdBuf trackResource:dsTex];
        NVMTLTexture *nvDs = static_cast<NVMTLTexture *>(dsTex);
        rp.depth_stencil.has_depth = (datt && datt.texture != nil);
        rp.depth_stencil.has_stencil = (satt && satt.texture != nil);
        rp.depth_stencil.layout = nvDs.hwLayout;
        rp.depth_stencil.gpu_va = nvDs.textureGpuVa;
        rp.depth_stencil.mip_level = static_cast<uint32_t>(datt.texture ? datt.level : satt.level);
        rp.depth_stencil.base_slice = static_cast<uint32_t>(datt.texture ? datt.slice : satt.slice);
        rp.depth_stencil.slice_count = 1u;
        rp.depth_stencil.depth_load_action = datt ? toHwLoadAction(datt.loadAction) : NVMTL_LOAD_DONT_CARE;
        rp.depth_stencil.stencil_load_action = satt ? toHwLoadAction(satt.loadAction) : NVMTL_LOAD_DONT_CARE;
        rp.depth_stencil.clear_depth = datt ? static_cast<float>(datt.clearDepth) : 1.0f;
        rp.depth_stencil.clear_stencil = satt ? static_cast<uint8_t>(satt.clearStencil & 0xffu) : 0u;
        _hasDepth = rp.depth_stencil.has_depth;
        _hasStencil = rp.depth_stencil.has_stencil;
        if (width == 0u) width = static_cast<uint32_t>(nvDs.width);
        if (height == 0u) height = static_cast<uint32_t>(nvDs.height);
        if (rp.sample_count == 0u) rp.sample_count = static_cast<uint32_t>(nvDs.sampleCount);
    }

    rp.render_width = width ? width : 1u;
    rp.render_height = height ? height : 1u;
    rp.layer_count = descriptor.renderTargetArrayLength
        ? static_cast<uint32_t>(descriptor.renderTargetArrayLength) : 1u;
    rp.sample_count = rp.sample_count ? rp.sample_count : 1u;
    rp.color_count = maxColor;

    nvmtl_emit_render_pass_begin(_nvDevice.hwInfo, [_cmdBuf pushBuffer], &rp);

    NVMTLViewport defaultVp = {0.0, 0.0, static_cast<double>(rp.render_width),
                               static_cast<double>(rp.render_height), 0.0, 1.0};
    NVMTLScissorRect defaultSc = {0u, 0u, rp.render_width, rp.render_height};
    nvmtl_emit_viewport(_nvDevice.hwInfo, [_cmdBuf pushBuffer], 0u, &defaultVp);
    nvmtl_emit_scissor(_nvDevice.hwInfo, [_cmdBuf pushBuffer], 0u, &defaultSc);
    return self;
}

- (void)flushDrawStateWithBaseVertex:(int32_t)baseVertex baseInstance:(uint32_t)baseInstance
{
    NVMTLPushBuf *pb = [_cmdBuf pushBuffer];
    if (_rasterDirty) {
        nvmtl_emit_raster_state(_nvDevice.hwInfo, pb, &_raster);
        _rasterDirty = false;
    }
    if (_dsDirty && _depthStencil) {
        NVMTLDepthStencilStateHW dshw = _depthStencil.hwState;
        nvmtl_emit_depth_stencil_state(
            _nvDevice.hwInfo, pb, &dshw, _frontStencilRef, _backStencilRef, _hasDepth, _hasStencil);
        _dsDirty = false;
    }
    if (_vsStreamDirtyMask != 0u && _pipeline) {
        const NVMTLRenderPipelineHW *hwPipe = _pipeline.hwPipeline;
        for (uint32_t i = 0u; i < NVMTL_MAX_VERTEX_STREAMS; ++i) {
            if ((_vsStreamDirtyMask & (1u << i)) == 0u) {
                continue;
            }
            const NVMTLVertexStreamLayoutHW &sl = hwPipe->vertex_streams[i];
            if (sl.enabled && _vsCbuf.buffers[i] != 0u) {
                nvmtl_emit_vertex_buffer(
                    _nvDevice.hwInfo, pb, i, _vsCbuf.buffers[i], _vsCbuf.buffer_sizes[i],
                    sl.stride, sl.per_instance, sl.divisor);
            }
        }
        _vsStreamDirtyMask = 0u;
    }

    _vsCbuf.base_draw[0] = static_cast<uint32_t>(baseVertex);
    _vsCbuf.base_draw[1] = baseInstance;
    _vsCbuf.base_draw[2] = _drawId;
    _vsCbuf.base_draw[3] = 0u;
    _fsCbuf.base_draw[2] = _drawId;
    ++_drawId;

    NVMTLGpuSlabAlloc vsSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
    uint64_t vsCbVa = vsSlab.valid ? vsSlab.gpuVa : _nvDevice.drawCb0GpuVa;
    nvmtl_emit_root_cbuf_graphics(
        _nvDevice.hwInfo, pb, vsCbVa, &_vsCbuf,
        NVMTL_STAGE_BIT_VERTEX | NVMTL_STAGE_BIT_OBJECT | NVMTL_STAGE_BIT_MESH);
    _vsCbufDirty = false;

    NVMTLGpuSlabAlloc fsSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
    uint64_t fsCbVa = fsSlab.valid ? fsSlab.gpuVa : _nvDevice.drawCb0GpuVa;
    nvmtl_emit_root_cbuf_graphics(
        _nvDevice.hwInfo, pb, fsCbVa, &_fsCbuf, NVMTL_STAGE_BIT_FRAGMENT);
    _fsCbufDirty = false;
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState
{
    if (!pipelineState || ![pipelineState isKindOfClass:[NVMTLRenderPipelineState class]]) {
        return;
    }
    _pipeline = static_cast<NVMTLRenderPipelineState *>(pipelineState);
    nvmtl_emit_render_pipeline(_nvDevice.hwInfo, [_cmdBuf pushBuffer], _pipeline.hwPipeline);
    _vsStreamDirtyMask = 0x7fffffffu;
}

- (void)setViewport:(MTLViewport)viewport
{
    NVMTLViewport vp = {
        viewport.originX, viewport.originY, viewport.width,
        viewport.height, viewport.znear, viewport.zfar
    };
    nvmtl_emit_viewport(_nvDevice.hwInfo, [_cmdBuf pushBuffer], 0u, &vp);
}

- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count
{
    for (NSUInteger i = 0u; i < count && i < 16u; ++i) {
        NVMTLViewport vp = {
            viewports[i].originX, viewports[i].originY, viewports[i].width,
            viewports[i].height, viewports[i].znear, viewports[i].zfar
        };
        nvmtl_emit_viewport(_nvDevice.hwInfo, [_cmdBuf pushBuffer], static_cast<uint32_t>(i), &vp);
    }
}

- (void)setScissorRect:(MTLScissorRect)rect
{
    NVMTLScissorRect sc = {
        static_cast<uint32_t>(rect.x), static_cast<uint32_t>(rect.y),
        static_cast<uint32_t>(rect.width), static_cast<uint32_t>(rect.height)
    };
    nvmtl_emit_scissor(_nvDevice.hwInfo, [_cmdBuf pushBuffer], 0u, &sc);
}

- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count
{
    for (NSUInteger i = 0u; i < count && i < 16u; ++i) {
        NVMTLScissorRect sc = {
            static_cast<uint32_t>(scissorRects[i].x), static_cast<uint32_t>(scissorRects[i].y),
            static_cast<uint32_t>(scissorRects[i].width), static_cast<uint32_t>(scissorRects[i].height)
        };
        nvmtl_emit_scissor(_nvDevice.hwInfo, [_cmdBuf pushBuffer], static_cast<uint32_t>(i), &sc);
    }
}

- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode
{
    _raster.fill_mode = (fillMode == MTLTriangleFillModeLines) ? NVMTL_FILL_LINES : NVMTL_FILL_SOLID;
    _rasterDirty = true;
}

- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding
{
    _raster.front_face = (frontFacingWinding == MTLWindingCounterClockwise)
        ? NVMTL_WINDING_CCW : NVMTL_WINDING_CW;
    _rasterDirty = true;
}

- (void)setCullMode:(MTLCullMode)cullMode
{
    if (cullMode == MTLCullModeFront) {
        _raster.cull_mode = NVMTL_CULL_FRONT;
    } else if (cullMode == MTLCullModeBack) {
        _raster.cull_mode = NVMTL_CULL_BACK;
    } else {
        _raster.cull_mode = NVMTL_CULL_NONE;
    }
    _rasterDirty = true;
}

- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode
{
    _raster.depth_clip = (depthClipMode == MTLDepthClipModeClip);
    _rasterDirty = true;
}

- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp
{
    _raster.depth_bias = depthBias;
    _raster.depth_slope_scale = slopeScale;
    _raster.depth_bias_clamp = clamp;
    _rasterDirty = true;
}

- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha
{
    _raster.blend_color[0] = red;
    _raster.blend_color[1] = green;
    _raster.blend_color[2] = blue;
    _raster.blend_color[3] = alpha;
    _rasterDirty = true;
}

- (void)setDepthStencilState:(nullable id<MTLDepthStencilState>)depthStencilState
{
    if (depthStencilState && [depthStencilState isKindOfClass:[NVMTLDepthStencilState class]]) {
        _depthStencil = static_cast<NVMTLDepthStencilState *>(depthStencilState);
        _dsDirty = true;
    }
}

- (void)setStencilReferenceValue:(uint32_t)referenceValue
{
    _frontStencilRef = referenceValue;
    _backStencilRef = referenceValue;
    _dsDirty = true;
}

- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue
                   backReferenceValue:(uint32_t)backReferenceValue
{
    _frontStencilRef = frontReferenceValue;
    _backStencilRef = backReferenceValue;
    _dsDirty = true;
}

- (void)setVertexBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    [_cmdBuf trackResource:buffer];
    uint64_t baseVa = resolveBufferGpuVa(buffer, 0u);
    uint64_t totalLen = buffer ? static_cast<uint64_t>(buffer.length) : 0u;
    _vsBufBaseVa[index] = baseVa;
    _vsBufLen[index] = totalLen;

    uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : 0u;
    uint64_t len = (totalLen > offset) ? (totalLen - offset) : 0u;
    _vsCbuf.buffers[index] = va;
    _vsCbuf.buffer_sizes[index] = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
    _vsCbufDirty = true;
    _vsStreamDirtyMask |= (1u << index);
}

- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index
{
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    uint64_t baseVa = _vsBufBaseVa[index];
    uint64_t totalLen = _vsBufLen[index];
    uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : 0u;
    uint64_t len = (totalLen > offset) ? (totalLen - offset) : 0u;
    _vsCbuf.buffers[index] = va;
    _vsCbuf.buffer_sizes[index] = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
    _vsCbufDirty = true;
    _vsStreamDirtyMask |= (1u << index);
}

- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
    if (!bytes || length == 0u || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    NVMTLGpuSlabAlloc slab = [_cmdBuf allocTransientBytes:length align:16u];
    if (!slab.valid || !slab.cpuPtr) {
        return;
    }
    memcpy(slab.cpuPtr, bytes, length);
    _vsCbuf.buffers[index] = slab.gpuVa;
    _vsCbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
    _vsCbufDirty = true;
}

- (void)setVertexTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index
{
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    [_cmdBuf trackResource:texture];
    _vsCbuf.textures[index] = resolveTextureTicSlot(texture);
    _vsCbufDirty = true;
}

- (void)setVertexTextures:(const id<MTLTexture> _Nullable * _Nonnull)textures withRange:(NSRange)range
{
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setVertexTexture:textures[i] atIndex:range.location + i];
    }
}

- (void)setVertexSamplerState:(nullable id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
    if (index >= NV_ROOT_CBUF_MAX_SAMPLERS) {
        return;
    }
    _vsCbuf.samplers[index] = resolveSamplerTscSlot(sampler);
    _vsCbufDirty = true;
}

- (void)setVertexSamplerStates:(const id<MTLSamplerState> _Nullable * _Nonnull)samplers withRange:(NSRange)range
{
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setVertexSamplerState:samplers[i] atIndex:range.location + i];
    }
}

- (void)setFragmentBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    [_cmdBuf trackResource:buffer];
    uint64_t baseVa = resolveBufferGpuVa(buffer, 0u);
    uint64_t totalLen = buffer ? static_cast<uint64_t>(buffer.length) : 0u;
    _fsBufBaseVa[index] = baseVa;
    _fsBufLen[index] = totalLen;

    uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : 0u;
    uint64_t len = (totalLen > offset) ? (totalLen - offset) : 0u;
    _fsCbuf.buffers[index] = va;
    _fsCbuf.buffer_sizes[index] = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
    _fsCbufDirty = true;
}

- (void)setFragmentBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index
{
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    uint64_t baseVa = _fsBufBaseVa[index];
    uint64_t totalLen = _fsBufLen[index];
    uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : 0u;
    uint64_t len = (totalLen > offset) ? (totalLen - offset) : 0u;
    _fsCbuf.buffers[index] = va;
    _fsCbuf.buffer_sizes[index] = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
    _fsCbufDirty = true;
}

- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
    if (!bytes || length == 0u || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    NVMTLGpuSlabAlloc slab = [_cmdBuf allocTransientBytes:length align:16u];
    if (!slab.valid || !slab.cpuPtr) {
        return;
    }
    memcpy(slab.cpuPtr, bytes, length);
    _fsCbuf.buffers[index] = slab.gpuVa;
    _fsCbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
    _fsCbufDirty = true;
}

- (void)setFragmentTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index
{
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    [_cmdBuf trackResource:texture];
    _fsCbuf.textures[index] = resolveTextureTicSlot(texture);
    _fsCbufDirty = true;
}

- (void)setFragmentTextures:(const id<MTLTexture> _Nullable * _Nonnull)textures withRange:(NSRange)range
{
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setFragmentTexture:textures[i] atIndex:range.location + i];
    }
}

- (void)setFragmentSamplerState:(nullable id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
    if (index >= NV_ROOT_CBUF_MAX_SAMPLERS) {
        return;
    }
    _fsCbuf.samplers[index] = resolveSamplerTscSlot(sampler);
    _fsCbufDirty = true;
}

- (void)setFragmentSamplerStates:(const id<MTLSamplerState> _Nullable * _Nonnull)samplers withRange:(NSRange)range
{
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setFragmentSamplerState:samplers[i] atIndex:range.location + i];
    }
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance
{
    [self flushDrawStateWithBaseVertex:static_cast<int32_t>(vertexStart)
                          baseInstance:static_cast<uint32_t>(baseInstance)];
    nvmtl_emit_draw_primitives(
        _nvDevice.hwInfo, [_cmdBuf pushBuffer],
        toHwPrimitiveType(primitiveType),
        static_cast<uint32_t>(vertexStart),
        static_cast<uint32_t>(vertexCount),
        static_cast<uint32_t>(instanceCount),
        static_cast<uint32_t>(baseInstance));
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
{
    [self drawPrimitives:primitiveType
             vertexStart:vertexStart
             vertexCount:vertexCount
           instanceCount:instanceCount
            baseInstance:0u];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
{
    [self drawPrimitives:primitiveType
             vertexStart:vertexStart
             vertexCount:vertexCount
           instanceCount:1u
            baseInstance:0u];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance
{
    [_cmdBuf trackResource:indexBuffer];
    uint64_t idxVa = resolveBufferGpuVa(indexBuffer, indexBufferOffset);
    uint64_t idxSz = (indexBuffer && indexBuffer.length > indexBufferOffset)
        ? (indexBuffer.length - indexBufferOffset) : 0u;

    [self flushDrawStateWithBaseVertex:static_cast<int32_t>(baseVertex)
                          baseInstance:static_cast<uint32_t>(baseInstance)];
    nvmtl_emit_draw_indexed(
        _nvDevice.hwInfo, [_cmdBuf pushBuffer],
        toHwPrimitiveType(primitiveType),
        idxVa, idxSz,
        (indexType == MTLIndexTypeUInt16) ? NVMTL_INDEX_UINT16 : NVMTL_INDEX_UINT32,
        static_cast<uint32_t>(indexCount),
        static_cast<uint32_t>(instanceCount),
        static_cast<int32_t>(baseVertex),
        static_cast<uint32_t>(baseInstance));
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
{
    [self drawIndexedPrimitives:primitiveType
                     indexCount:indexCount
                      indexType:indexType
                    indexBuffer:indexBuffer
              indexBufferOffset:indexBufferOffset
                  instanceCount:instanceCount
                     baseVertex:0
                   baseInstance:0u];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
{
    [self drawIndexedPrimitives:primitiveType
                     indexCount:indexCount
                      indexType:indexType
                    indexBuffer:indexBuffer
              indexBufferOffset:indexBufferOffset
                  instanceCount:1u
                     baseVertex:0
                   baseInstance:0u];
}

- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid
 threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
   threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup
{
    (void)threadsPerObjectThreadgroup;
    (void)threadsPerMeshThreadgroup;
    [self flushDrawStateWithBaseVertex:0 baseInstance:0u];
    nvmtl_emit_draw_mesh(
        _nvDevice.hwInfo, [_cmdBuf pushBuffer],
        static_cast<uint32_t>(threadgroupsPerGrid.width),
        static_cast<uint32_t>(threadgroupsPerGrid.height),
        static_cast<uint32_t>(threadgroupsPerGrid.depth));
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage
{
    (void)usage;
    [_cmdBuf trackResource:resource];
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages
{
    (void)usage;
    (void)stages;
    [_cmdBuf trackResource:resource];
}

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope
                   afterStages:(MTLRenderStages)after
                  beforeStages:(MTLRenderStages)before
{
    (void)scope;
    (void)after;
    (void)before;
    nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf pushBuffer]);
}

- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages
{
    (void)fence;
    (void)stages;
    nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf pushBuffer]);
}

- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages
{
    (void)fence;
    (void)stages;
    nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf pushBuffer]);
}

- (void)endEncoding
{
    [_cmdBuf flushPushBufferToGpfifoWithSync:NO];
    [super endEncoding];
}

@end

@implementation NVMTLComputeCommandEncoder {
    NVMTLCommandBuffer        *_cmdBuf;
    NVMTLDevice               *_nvDevice;
    NVMTLComputePipelineState *_pipeline;
    NVMTLRootCbuf              _cbuf;
    uint64_t                   _csBufBaseVa[NV_ROOT_CBUF_MAX_BUFFERS];
    uint64_t                   _csBufLen[NV_ROOT_CBUF_MAX_BUFFERS];
    uint32_t                   _tgMemLengths[NV_ROOT_CBUF_MAX_TG_BUFFERS];
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
                                  dispatchType:(MTLDispatchType)dispatchType
{
    if (!commandBuffer) {
        return nil;
    }
    self = [super initWithCommandBuffer:commandBuffer dispatchType:dispatchType];
    if (!self) {
        return nil;
    }
    _cmdBuf = commandBuffer;
    _nvDevice = commandBuffer.nvDevice;
    memset(&_cbuf, 0, sizeof(_cbuf));
    memset(_csBufBaseVa, 0, sizeof(_csBufBaseVa));
    memset(_csBufLen, 0, sizeof(_csBufLen));
    memset(_tgMemLengths, 0, sizeof(_tgMemLengths));
    return self;
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state
{
    if (state && [state isKindOfClass:[NVMTLComputePipelineState class]]) {
        _pipeline = static_cast<NVMTLComputePipelineState *>(state);
    }
}

- (void)setBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    [_cmdBuf trackResource:buffer];
    uint64_t baseVa = resolveBufferGpuVa(buffer, 0u);
    uint64_t totalLen = buffer ? static_cast<uint64_t>(buffer.length) : 0u;
    _csBufBaseVa[index] = baseVa;
    _csBufLen[index] = totalLen;

    uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : 0u;
    uint64_t len = (totalLen > offset) ? (totalLen - offset) : 0u;
    _cbuf.buffers[index] = va;
    _cbuf.buffer_sizes[index] = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
}

- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index
{
    if (index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    uint64_t baseVa = _csBufBaseVa[index];
    uint64_t totalLen = _csBufLen[index];
    uint64_t va = baseVa ? (baseVa + static_cast<uint64_t>(offset)) : 0u;
    uint64_t len = (totalLen > offset) ? (totalLen - offset) : 0u;
    _cbuf.buffers[index] = va;
    _cbuf.buffer_sizes[index] = static_cast<uint32_t>(len > 0xffffffffull ? 0xffffffffu : len);
}

- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
    if (!bytes || length == 0u || index >= NV_ROOT_CBUF_MAX_BUFFERS) {
        return;
    }
    NVMTLGpuSlabAlloc slab = [_cmdBuf allocTransientBytes:length align:16u];
    if (!slab.valid || !slab.cpuPtr) {
        return;
    }
    memcpy(slab.cpuPtr, bytes, length);
    _cbuf.buffers[index] = slab.gpuVa;
    _cbuf.buffer_sizes[index] = static_cast<uint32_t>(length);
}

- (void)setTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index
{
    if (index >= NV_ROOT_CBUF_MAX_TEXTURES) {
        return;
    }
    [_cmdBuf trackResource:texture];
    _cbuf.textures[index] = resolveTextureTicSlot(texture);
}

- (void)setTextures:(const id<MTLTexture> _Nullable * _Nonnull)textures withRange:(NSRange)range
{
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setTexture:textures[i] atIndex:range.location + i];
    }
}

- (void)setSamplerState:(nullable id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
    if (index >= NV_ROOT_CBUF_MAX_SAMPLERS) {
        return;
    }
    _cbuf.samplers[index] = resolveSamplerTscSlot(sampler);
}

- (void)setSamplerStates:(const id<MTLSamplerState> _Nullable * _Nonnull)samplers withRange:(NSRange)range
{
    for (NSUInteger i = 0u; i < range.length; ++i) {
        [self setSamplerState:samplers[i] atIndex:range.location + i];
    }
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index
{
    if (index >= NV_ROOT_CBUF_MAX_TG_BUFFERS) {
        return;
    }
    _tgMemLengths[index] = static_cast<uint32_t>((length + 15u) & ~static_cast<NSUInteger>(15u));
}

- (void)dispatchGridGroups:(MTLSize)groups
               gridThreads:(MTLSize)gridThreads
          threadsPerGroup:(MTLSize)threadsPerGroup
{
    if (!_pipeline || !_pipeline.airResult || !_pipeline.codeSlice.valid) {
        return;
    }

    const NVAirShaderResult *res = _pipeline.airResult;
    uint32_t smemCursor = (res->smem_size + 15u) & ~15u;
    for (uint32_t i = 0u; i < NV_ROOT_CBUF_MAX_TG_BUFFERS; ++i) {
        if (_tgMemLengths[i] > 0u) {
            _cbuf.tg_offsets[i] = smemCursor;
            smemCursor += _tgMemLengths[i];
        } else {
            _cbuf.tg_offsets[i] = 0u;
        }
    }

    _cbuf.grid_groups[0] = static_cast<uint32_t>(groups.width);
    _cbuf.grid_groups[1] = static_cast<uint32_t>(groups.height);
    _cbuf.grid_groups[2] = static_cast<uint32_t>(groups.depth);
    _cbuf.grid_groups[3] = 0u;

    _cbuf.grid_threads[0] = static_cast<uint32_t>(gridThreads.width);
    _cbuf.grid_threads[1] = static_cast<uint32_t>(gridThreads.height);
    _cbuf.grid_threads[2] = static_cast<uint32_t>(gridThreads.depth);
    _cbuf.grid_threads[3] = 0u;

    _cbuf.tg_threads[0] = static_cast<uint32_t>(threadsPerGroup.width);
    _cbuf.tg_threads[1] = static_cast<uint32_t>(threadsPerGroup.height);
    _cbuf.tg_threads[2] = static_cast<uint32_t>(threadsPerGroup.depth);
    _cbuf.tg_threads[3] = 0u;

    NVMTLGpuSlabAlloc cbSlab = [_cmdBuf allocTransientBytes:NV_ROOT_CBUF_TOTAL_SIZE align:256u];
    if (!cbSlab.valid || !cbSlab.cpuPtr) {
        return;
    }
    memcpy(cbSlab.cpuPtr, &_cbuf, sizeof(_cbuf));

    uint32_t qmdBytes = nvair_qmd_size(_nvDevice.airCompiler);
    NVMTLGpuSlabAlloc qmdSlab = [_cmdBuf allocTransientBytes:qmdBytes align:256u];
    if (!qmdSlab.valid || !qmdSlab.cpuPtr) {
        return;
    }

    NVAirQmdDesc qd = {};
    qd.program_addr = _pipeline.codeSlice.gpuVa;
    qd.smem_size = smemCursor;
    qd.grid_size[0] = static_cast<uint32_t>(groups.width);
    qd.grid_size[1] = static_cast<uint32_t>(groups.height);
    qd.grid_size[2] = static_cast<uint32_t>(groups.depth);
    qd.num_cbufs = 1u;
    qd.cbufs[0].index = NV_ROOT_CBUF_INDEX;
    qd.cbufs[0].size = NV_ROOT_CBUF_TOTAL_SIZE;
    qd.cbufs[0].addr = cbSlab.gpuVa;

    if (nvair_fill_qmd(_nvDevice.airCompiler, res, &qd, qmdSlab.cpuPtr, qmdBytes) != NVAIR_OK) {
        return;
    }

    nvmtl_emit_compute_dispatch(_nvDevice.hwInfo, [_cmdBuf pushBuffer], qmdSlab.gpuVa);
}

- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup
{
    MTLSize totalThreads = MTLSizeMake(
        threadgroupsPerGrid.width * threadsPerThreadgroup.width,
        threadgroupsPerGrid.height * threadsPerThreadgroup.height,
        threadgroupsPerGrid.depth * threadsPerThreadgroup.depth);
    [self dispatchGridGroups:threadgroupsPerGrid
                 gridThreads:totalThreads
             threadsPerGroup:threadsPerThreadgroup];
}

- (void)dispatchThreads:(MTLSize)threadsPerGrid
  threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup
{
    if (threadsPerThreadgroup.width == 0u ||
        threadsPerThreadgroup.height == 0u ||
        threadsPerThreadgroup.depth == 0u) {
        return;
    }
    MTLSize groups = MTLSizeMake(
        (threadsPerGrid.width + threadsPerThreadgroup.width - 1u) / threadsPerThreadgroup.width,
        (threadsPerGrid.height + threadsPerThreadgroup.height - 1u) / threadsPerThreadgroup.height,
        (threadsPerGrid.depth + threadsPerThreadgroup.depth - 1u) / threadsPerThreadgroup.depth);
    [self dispatchGridGroups:groups
                 gridThreads:threadsPerGrid
             threadsPerGroup:threadsPerThreadgroup];
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage
{
    (void)usage;
    [_cmdBuf trackResource:resource];
}

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope
{
    (void)scope;
    nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf pushBuffer]);
}

- (void)memoryBarrierWithResources:(const id<MTLResource> _Nonnull * _Nonnull)resources count:(NSUInteger)count
{
    for (NSUInteger i = 0u; i < count; ++i) {
        [_cmdBuf trackResource:resources[i]];
    }
    nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf pushBuffer]);
}

- (void)updateFence:(id<MTLFence>)fence
{
    (void)fence;
    nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf pushBuffer]);
}

- (void)waitForFence:(id<MTLFence>)fence
{
    (void)fence;
    nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf pushBuffer]);
}

- (void)endEncoding
{
    [_cmdBuf flushPushBufferToGpfifoWithSync:NO];
    [super endEncoding];
}

@end

@implementation NVMTLBlitCommandEncoder {
    NVMTLCommandBuffer *_cmdBuf;
    NVMTLDevice        *_nvDevice;
}

- (nullable instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)commandBuffer
{
    if (!commandBuffer) {
        return nil;
    }
    self = [super initWithCommandBuffer:commandBuffer];
    if (!self) {
        return nil;
    }
    _cmdBuf = commandBuffer;
    _nvDevice = commandBuffer.nvDevice;
    return self;
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size
{
    [_cmdBuf trackResource:sourceBuffer];
    [_cmdBuf trackResource:destinationBuffer];
    nvmtl_emit_copy_buffer(
        _nvDevice.hwInfo, [_cmdBuf pushBuffer],
        resolveBufferGpuVa(sourceBuffer, sourceOffset),
        resolveBufferGpuVa(destinationBuffer, destinationOffset),
        static_cast<uint64_t>(size));
}

- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value
{
    [_cmdBuf trackResource:buffer];
    nvmtl_emit_fill_buffer(
        _nvDevice.hwInfo, [_cmdBuf pushBuffer],
        resolveBufferGpuVa(buffer, range.location),
        static_cast<uint64_t>(range.length),
        value);
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin
{
    if (![destinationTexture isKindOfClass:[NVMTLTexture class]]) {
        return;
    }
    [_cmdBuf trackResource:sourceBuffer];
    [_cmdBuf trackResource:destinationTexture];
    NVMTLTexture *dstTex = static_cast<NVMTLTexture *>(destinationTexture);

    NVMTLCopySurface src = {};
    src.is_buffer = true;
    src.gpu_va = resolveBufferGpuVa(sourceBuffer, sourceOffset);
    src.row_stride_bytes = static_cast<uint32_t>(sourceBytesPerRow);
    src.image_stride_bytes = static_cast<uint32_t>(sourceBytesPerImage);

    NVMTLCopySurface dst = {};
    dst.is_buffer = false;
    dst.gpu_va = dstTex.textureGpuVa;
    dst.layout = dstTex.hwLayout;
    dst.mip_level = static_cast<uint32_t>(destinationLevel);
    dst.slice = static_cast<uint32_t>(destinationSlice);
    dst.x = static_cast<uint32_t>(destinationOrigin.x);
    dst.y = static_cast<uint32_t>(destinationOrigin.y);
    dst.z = static_cast<uint32_t>(destinationOrigin.z);

    nvmtl_emit_copy_texture(
        _nvDevice.hwInfo, [_cmdBuf pushBuffer], &src, &dst,
        static_cast<uint32_t>(sourceSize.width),
        static_cast<uint32_t>(sourceSize.height),
        static_cast<uint32_t>(sourceSize.depth ? sourceSize.depth : 1u));
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage
{
    if (![sourceTexture isKindOfClass:[NVMTLTexture class]]) {
        return;
    }
    [_cmdBuf trackResource:sourceTexture];
    [_cmdBuf trackResource:destinationBuffer];
    NVMTLTexture *srcTex = static_cast<NVMTLTexture *>(sourceTexture);

    NVMTLCopySurface src = {};
    src.is_buffer = false;
    src.gpu_va = srcTex.textureGpuVa;
    src.layout = srcTex.hwLayout;
    src.mip_level = static_cast<uint32_t>(sourceLevel);
    src.slice = static_cast<uint32_t>(sourceSlice);
    src.x = static_cast<uint32_t>(sourceOrigin.x);
    src.y = static_cast<uint32_t>(sourceOrigin.y);
    src.z = static_cast<uint32_t>(sourceOrigin.z);

    NVMTLCopySurface dst = {};
    dst.is_buffer = true;
    dst.gpu_va = resolveBufferGpuVa(destinationBuffer, destinationOffset);
    dst.row_stride_bytes = static_cast<uint32_t>(destinationBytesPerRow);
    dst.image_stride_bytes = static_cast<uint32_t>(destinationBytesPerImage);

    nvmtl_emit_copy_texture(
        _nvDevice.hwInfo, [_cmdBuf pushBuffer], &src, &dst,
        static_cast<uint32_t>(sourceSize.width),
        static_cast<uint32_t>(sourceSize.height),
        static_cast<uint32_t>(sourceSize.depth ? sourceSize.depth : 1u));
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin
{
    if (![sourceTexture isKindOfClass:[NVMTLTexture class]] ||
        ![destinationTexture isKindOfClass:[NVMTLTexture class]]) {
        return;
    }
    [_cmdBuf trackResource:sourceTexture];
    [_cmdBuf trackResource:destinationTexture];
    NVMTLTexture *srcTex = static_cast<NVMTLTexture *>(sourceTexture);
    NVMTLTexture *dstTex = static_cast<NVMTLTexture *>(destinationTexture);

    NVMTLCopySurface src = {};
    src.is_buffer = false;
    src.gpu_va = srcTex.textureGpuVa;
    src.layout = srcTex.hwLayout;
    src.mip_level = static_cast<uint32_t>(sourceLevel);
    src.slice = static_cast<uint32_t>(sourceSlice);
    src.x = static_cast<uint32_t>(sourceOrigin.x);
    src.y = static_cast<uint32_t>(sourceOrigin.y);
    src.z = static_cast<uint32_t>(sourceOrigin.z);

    NVMTLCopySurface dst = {};
    dst.is_buffer = false;
    dst.gpu_va = dstTex.textureGpuVa;
    dst.layout = dstTex.hwLayout;
    dst.mip_level = static_cast<uint32_t>(destinationLevel);
    dst.slice = static_cast<uint32_t>(destinationSlice);
    dst.x = static_cast<uint32_t>(destinationOrigin.x);
    dst.y = static_cast<uint32_t>(destinationOrigin.y);
    dst.z = static_cast<uint32_t>(destinationOrigin.z);

    nvmtl_emit_copy_texture(
        _nvDevice.hwInfo, [_cmdBuf pushBuffer], &src, &dst,
        static_cast<uint32_t>(sourceSize.width),
        static_cast<uint32_t>(sourceSize.height),
        static_cast<uint32_t>(sourceSize.depth ? sourceSize.depth : 1u));
}

- (void)synchronizeResource:(id<MTLResource>)resource
{
    [_cmdBuf trackResource:resource];
    nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf pushBuffer]);
}

- (void)synchronizeTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level
{
    (void)slice;
    (void)level;
    [_cmdBuf trackResource:texture];
    nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf pushBuffer]);
}

- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture
{
    [_cmdBuf trackResource:texture];
}

- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture
{
    [_cmdBuf trackResource:texture];
}

- (void)updateFence:(id<MTLFence>)fence
{
    (void)fence;
    nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf pushBuffer]);
}

- (void)waitForFence:(id<MTLFence>)fence
{
    (void)fence;
    nvmtl_emit_barrier(_nvDevice.hwInfo, [_cmdBuf pushBuffer]);
}

- (void)endEncoding
{
    [_cmdBuf flushPushBufferToGpfifoWithSync:NO];
    [super endEncoding];
}

@end
