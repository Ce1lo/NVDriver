//
// NVMTLPipeline.mm
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#import "nvmtl_internal.hpp"

#include <cstring>

static MTLFunctionType toMtlFunctionType(NVAirStage stage)
{
    switch (stage) {
    case NVAIR_STAGE_VERTEX:   return MTLFunctionTypeVertex;
    case NVAIR_STAGE_FRAGMENT: return MTLFunctionTypeFragment;
    case NVAIR_STAGE_COMPUTE:  return MTLFunctionTypeKernel;
    case NVAIR_STAGE_OBJECT:   return static_cast<MTLFunctionType>(6);
    case NVAIR_STAGE_MESH:     return static_cast<MTLFunctionType>(7);
    default:                   return MTLFunctionTypeKernel;
    }
}

static NVMTLBlendOp toHwBlendOp(MTLBlendOperation op)
{
    switch (op) {
    case MTLBlendOperationSubtract:        return NVMTL_BLEND_OP_SUBTRACT;
    case MTLBlendOperationReverseSubtract: return NVMTL_BLEND_OP_REVERSE_SUBTRACT;
    case MTLBlendOperationMin:             return NVMTL_BLEND_OP_MIN;
    case MTLBlendOperationMax:             return NVMTL_BLEND_OP_MAX;
    case MTLBlendOperationAdd:
    default:                               return NVMTL_BLEND_OP_ADD;
    }
}

static NVMTLBlendFactor toHwBlendFactor(MTLBlendFactor f)
{
    switch (f) {
    case MTLBlendFactorZero:                     return NVMTL_BLEND_ZERO;
    case MTLBlendFactorOne:                      return NVMTL_BLEND_ONE;
    case MTLBlendFactorSourceColor:              return NVMTL_BLEND_SRC_COLOR;
    case MTLBlendFactorOneMinusSourceColor:      return NVMTL_BLEND_ONE_MINUS_SRC_COLOR;
    case MTLBlendFactorSourceAlpha:              return NVMTL_BLEND_SRC_ALPHA;
    case MTLBlendFactorOneMinusSourceAlpha:      return NVMTL_BLEND_ONE_MINUS_SRC_ALPHA;
    case MTLBlendFactorDestinationColor:         return NVMTL_BLEND_DST_COLOR;
    case MTLBlendFactorOneMinusDestinationColor: return NVMTL_BLEND_ONE_MINUS_DST_COLOR;
    case MTLBlendFactorDestinationAlpha:         return NVMTL_BLEND_DST_ALPHA;
    case MTLBlendFactorOneMinusDestinationAlpha: return NVMTL_BLEND_ONE_MINUS_DST_ALPHA;
    case MTLBlendFactorSourceAlphaSaturated:     return NVMTL_BLEND_SRC_ALPHA_SATURATE;
    case MTLBlendFactorBlendColor:               return NVMTL_BLEND_BLEND_COLOR;
    case MTLBlendFactorOneMinusBlendColor:       return NVMTL_BLEND_ONE_MINUS_BLEND_COLOR;
    case MTLBlendFactorBlendAlpha:               return NVMTL_BLEND_BLEND_ALPHA;
    case MTLBlendFactorOneMinusBlendAlpha:       return NVMTL_BLEND_ONE_MINUS_BLEND_ALPHA;
    case MTLBlendFactorSource1Color:             return NVMTL_BLEND_SRC1_COLOR;
    case MTLBlendFactorOneMinusSource1Color:     return NVMTL_BLEND_ONE_MINUS_SRC1_COLOR;
    case MTLBlendFactorSource1Alpha:             return NVMTL_BLEND_SRC1_ALPHA;
    case MTLBlendFactorOneMinusSource1Alpha:     return NVMTL_BLEND_ONE_MINUS_SRC1_ALPHA;
    default:                                     return NVMTL_BLEND_ONE;
    }
}

@protocol NVMTLFunctionBitcodeSPI <NSObject>
@optional
- (nullable id)bitcodeData;
- (nullable id)precompiledOutput;
@end

static NSData *extractNSDataFromBitcodeObj(id obj)
{
    if (!obj) {
        return nil;
    }
    if ([obj isKindOfClass:[NSData class]]) {
        return static_cast<NSData *>(obj);
    }
    // dispatch_data_t returned by private Metal SPI can be copied safely via dispatch_data_apply.
    dispatch_data_t dd = static_cast<dispatch_data_t>(obj);
    size_t total = dispatch_data_get_size(dd);
    if (total == 0u) {
        return nil;
    }
    NSMutableData *buf = [NSMutableData dataWithCapacity:total];
    dispatch_data_apply(dd, ^bool(dispatch_data_t, size_t, const void *ptr, size_t sz) {
        [buf appendBytes:ptr length:sz];
        return true;
    });
    return buf;
}

static NVAirShaderResult *compileFunctionToAir(
    NVMTLDevice *device,
    id<MTLFunction> fn,
    NSError * _Nullable * _Nullable error)
{
    if (!device || !fn) {
        return nullptr;
    }

    NVAirCompileOptions opts = {};
    opts.cache_dir = device.shaderCacheDir;

    NSData *payload = nil;
    BOOL isMetallib = NO;
    NSString *entryName = [fn name];
    const std::vector<NVAirFunctionConstant> *fconsts = nullptr;

    if ([fn isKindOfClass:[NVMTLFunction class]]) {
        NVMTLFunction *nvfn = static_cast<NVMTLFunction *>(fn);
        payload = nvfn.bitcodeData;
        isMetallib = nvfn.isMetallib;
        entryName = nvfn.name;
        fconsts = nvfn.functionConstants;
    } else {
        id<NVMTLFunctionBitcodeSPI> spi = static_cast<id<NVMTLFunctionBitcodeSPI>>(fn);
        if ([fn respondsToSelector:@selector(bitcodeData)]) {
            payload = extractNSDataFromBitcodeObj([spi bitcodeData]);
        }
        if ((!payload || payload.length == 0u) && [fn respondsToSelector:@selector(precompiledOutput)]) {
            payload = extractNSDataFromBitcodeObj([spi precompiledOutput]);
        }
    }

    if (!payload || payload.length == 0u) {
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:NVAIR_ERR_PARSE_BITCODE
                                     userInfo:@{NSLocalizedDescriptionKey: @"Function has no AIR bitcode payload"}];
        }
        return nullptr;
    }

    if (entryName.length > 0u) {
        opts.entry_name = entryName.UTF8String;
    }
    if (fconsts && !fconsts->empty()) {
        opts.function_constants = fconsts->data();
        opts.num_function_constants = static_cast<uint32_t>(fconsts->size());
    }

    const uint8_t *bytes = static_cast<const uint8_t *>(payload.bytes);
    if (!isMetallib && payload.length >= 4u && memcmp(bytes, "MTLB", 4u) == 0) {
        isMetallib = YES;
    }

    NVAirShaderResult *result = nullptr;
    NVAirStatus st = isMetallib
        ? nvair_compile_metallib(device.airCompiler, payload.bytes, payload.length, &opts, &result)
        : nvair_compile_bitcode(device.airCompiler, payload.bytes, payload.length, &opts, &result);

    if (st != NVAIR_OK || !result) {
        NSString *msg = (result && result->error_msg[0])
            ? [NSString stringWithUTF8String:result->error_msg]
            : [NSString stringWithFormat:@"AIR-to-NAK compilation failed (%d)", static_cast<int>(st)];
        if (result) {
            nvair_result_destroy(result);
        }
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:static_cast<NSInteger>(st)
                                     userInfo:@{NSLocalizedDescriptionKey: msg}];
        }
        return nullptr;
    }

    return result;
}

@implementation NVMTLFunction {
    NVMTLDevice *_nvDevice;
    NSString    *_name;
    MTLFunctionType _functionType;
    NSData      *_bitcodeData;
    BOOL         _isMetallib;
    std::vector<NVAirFunctionConstant> _constants;
}

@synthesize label = _label;

- (NVMTLDevice *)nvDevice { return _nvDevice; }
- (id)device { return _nvDevice; }
- (NSString *)name { return _name; }
- (MTLFunctionType)functionType { return _functionType; }
- (NSData *)bitcodeData { return _bitcodeData; }
- (BOOL)isMetallib { return _isMetallib; }
- (const std::vector<NVAirFunctionConstant> *)functionConstants { return &_constants; }

- (instancetype)initWithDevice:(NVMTLDevice *)device
                          name:(NSString *)name
                         stage:(NVAirStage)stage
                   bitcodeData:(NSData *)bitcodeData
                    isMetallib:(BOOL)isMetallib
             functionConstants:(const std::vector<NVAirFunctionConstant> *)constants
{
    self = [super init];
    if (!self) {
        return nil;
    }
    _nvDevice = device;
    _name = [name copy];
    _functionType = toMtlFunctionType(stage);
    _bitcodeData = bitcodeData;
    _isMetallib = isMetallib;
    if (constants) {
        _constants = *constants;
    }
    return self;
}

@end

@implementation NVMTLLibrary {
    NVMTLDevice *_nvDevice;
    NSData      *_metallibData;
    std::vector<NVAirMetallibEntry> _entries;
    NSArray<NSString *> *_functionNames;
}

@synthesize label = _label;

- (NVMTLDevice *)nvDevice { return _nvDevice; }
- (id)device { return _nvDevice; }
- (NSArray<NSString *> *)functionNames { return _functionNames; }

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                           metallibData:(NSData *)data
                                  error:(NSError * _Nullable * _Nullable)error
{
    if (!device || !data || data.length == 0u) {
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:NVAIR_ERR_PARSE_METALLIB
                                     userInfo:@{NSLocalizedDescriptionKey: @"Invalid metallib payload"}];
        }
        return nil;
    }

    uint32_t total = 0u;
    NVAirStatus st = nvair_metallib_list(data.bytes, data.length, nullptr, 0u, &total);
    if (st != NVAIR_OK) {
        if (error) {
            *error = [NSError errorWithDomain:@"NVMTLDriver"
                                         code:static_cast<NSInteger>(st)
                                     userInfo:@{NSLocalizedDescriptionKey: @"Failed to parse metallib container"}];
        }
        return nil;
    }

    self = [super init];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _metallibData = [data copy];
    if (total > 0u) {
        _entries.resize(total);
        uint32_t readCount = 0u;
        st = nvair_metallib_list(
            _metallibData.bytes, _metallibData.length, _entries.data(), total, &readCount);
        if (st != NVAIR_OK) {
            if (error) {
                *error = [NSError errorWithDomain:@"NVMTLDriver"
                                             code:static_cast<NSInteger>(st)
                                         userInfo:@{NSLocalizedDescriptionKey: @"Failed to enumerate metallib entries"}];
            }
            return nil;
        }
        _entries.resize(readCount);
    }

    NSMutableArray<NSString *> *names = [NSMutableArray arrayWithCapacity:_entries.size()];
    for (const NVAirMetallibEntry &e : _entries) {
        [names addObject:[NSString stringWithUTF8String:e.name]];
    }
    _functionNames = [names copy];
    return self;
}

- (nullable id<MTLFunction>)newFunctionWithName:(NSString *)functionName
{
    return [self newFunctionWithName:functionName constantValues:nil error:nil];
}

- (nullable id<MTLFunction>)newFunctionWithName:(NSString *)name
                                 constantValues:(MTLFunctionConstantValues *)constantValues
                                          error:(NSError * _Nullable * _Nullable)error
{
    (void)constantValues;
    if (!name) {
        return nil;
    }

    const char *target = name.UTF8String;
    for (const NVAirMetallibEntry &e : _entries) {
        if (strcmp(e.name, target) == 0) {
            return static_cast<id<MTLFunction>>(
                [[NVMTLFunction alloc] initWithDevice:_nvDevice
                                                 name:name
                                                stage:e.stage
                                          bitcodeData:_metallibData
                                           isMetallib:YES
                                    functionConstants:nullptr]);
        }
    }

    if (error) {
        *error = [NSError errorWithDomain:@"NVMTLDriver"
                                     code:NVAIR_ERR_ENTRY_NOT_FOUND
                                 userInfo:@{NSLocalizedDescriptionKey:
                                                [NSString stringWithFormat:@"Function '%@' not found in library", name]}];
    }
    return nil;
}

@end

@implementation NVMTLRenderPipelineState {
    NVMTLDevice          *_nvDevice;
    NVMTLRenderPipelineHW _hwPipeline;
}

- (NVMTLDevice *)nvDevice { return _nvDevice; }
- (const NVMTLRenderPipelineHW *)hwPipeline { return &_hwPipeline; }

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                             descriptor:(MTLRenderPipelineDescriptor *)descriptor
                                  error:(NSError * _Nullable * _Nullable)error
{
    if (!device || !descriptor) {
        return nil;
    }

    self = [super initWithDevice:device pipelineStateDescriptor:descriptor];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    memset(&_hwPipeline, 0, sizeof(_hwPipeline));

    if (descriptor.vertexFunction) {
        NVAirShaderResult *vs = compileFunctionToAir(device, descriptor.vertexFunction, error);
        if (!vs) {
            return nil;
        }
        NVMTLShaderCodeSlice slice = [device uploadShaderResult:vs includeSph:YES];
        nvair_result_destroy(vs);
        if (!slice.valid) {
            return nil;
        }
        _hwPipeline.vertex_shader.enabled = true;
        _hwPipeline.vertex_shader.hdr_gpu_va = slice.gpuVa;
        _hwPipeline.vertex_shader.total_size = slice.totalSize;
        _hwPipeline.vertex_shader.num_gprs = slice.numGprs;
    }

    if (descriptor.fragmentFunction) {
        NVAirShaderResult *fs = compileFunctionToAir(device, descriptor.fragmentFunction, error);
        if (!fs) {
            return nil;
        }
        NVMTLShaderCodeSlice slice = [device uploadShaderResult:fs includeSph:YES];
        nvair_result_destroy(fs);
        if (!slice.valid) {
            return nil;
        }
        _hwPipeline.fragment_shader.enabled = true;
        _hwPipeline.fragment_shader.hdr_gpu_va = slice.gpuVa;
        _hwPipeline.fragment_shader.total_size = slice.totalSize;
        _hwPipeline.fragment_shader.num_gprs = slice.numGprs;
    }

    _hwPipeline.rasterization_enabled = descriptor.rasterizationEnabled ? true : false;
    _hwPipeline.alpha_to_coverage = descriptor.alphaToCoverageEnabled ? true : false;
    _hwPipeline.alpha_to_one = descriptor.alphaToOneEnabled ? true : false;
    _hwPipeline.sample_count = static_cast<uint32_t>(
        descriptor.rasterSampleCount ? descriptor.rasterSampleCount : 1u);

    uint32_t colorCount = 0u;
    for (uint32_t i = 0u; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        MTLRenderPipelineColorAttachmentDescriptor *att = descriptor.colorAttachments[i];
        if (!att) {
            continue;
        }
        if (att.pixelFormat != MTLPixelFormatInvalid) {
            colorCount = i + 1u;
        }
        NVMTLBlendAttachmentHW *dst = &_hwPipeline.blend[i];
        dst->blend_enable = att.blendingEnabled ? true : false;
        dst->rgb_op = toHwBlendOp(att.rgbBlendOperation);
        dst->alpha_op = toHwBlendOp(att.alphaBlendOperation);
        dst->src_rgb = toHwBlendFactor(att.sourceRGBBlendFactor);
        dst->dst_rgb = toHwBlendFactor(att.destinationRGBBlendFactor);
        dst->src_alpha = toHwBlendFactor(att.sourceAlphaBlendFactor);
        dst->dst_alpha = toHwBlendFactor(att.destinationAlphaBlendFactor);

        uint8_t mask = 0u;
        if (att.writeMask & MTLColorWriteMaskRed)   mask |= 0x1u;
        if (att.writeMask & MTLColorWriteMaskGreen) mask |= 0x2u;
        if (att.writeMask & MTLColorWriteMaskBlue)  mask |= 0x4u;
        if (att.writeMask & MTLColorWriteMaskAlpha) mask |= 0x8u;
        dst->write_mask = mask;
    }
    _hwPipeline.color_count = colorCount ? colorCount : 1u;

    MTLVertexDescriptor *vd = descriptor.vertexDescriptor;
    if (vd) {
        uint32_t maxAttr = 0u;
        for (uint32_t i = 0u; i < NVMTL_MAX_VERTEX_ATTRIBS; ++i) {
            MTLVertexAttributeDescriptor *ad = vd.attributes[i];
            if (ad && ad.format != MTLVertexFormatInvalid) {
                _hwPipeline.vertex_attribs[i].enabled = true;
                _hwPipeline.vertex_attribs[i].buffer_index = static_cast<uint32_t>(ad.bufferIndex);
                _hwPipeline.vertex_attribs[i].offset = static_cast<uint32_t>(ad.offset);
                _hwPipeline.vertex_attribs[i].mtl_vertex_format = static_cast<uint32_t>(ad.format);
                maxAttr = i + 1u;
            }
        }
        _hwPipeline.num_vertex_attribs = maxAttr;

        for (uint32_t b = 0u; b < NVMTL_MAX_VERTEX_STREAMS; ++b) {
            MTLVertexBufferLayoutDescriptor *ld = vd.layouts[b];
            if (ld && ld.stride > 0u) {
                _hwPipeline.vertex_streams[b].enabled = true;
                _hwPipeline.vertex_streams[b].stride = static_cast<uint32_t>(ld.stride);
                _hwPipeline.vertex_streams[b].per_instance =
                    (ld.stepFunction == MTLVertexStepFunctionPerInstance);
                _hwPipeline.vertex_streams[b].divisor =
                    static_cast<uint32_t>(ld.stepRate ? ld.stepRate : 1u);
            }
        }
    }

    return self;
}

@end

@implementation NVMTLComputePipelineState {
    NVMTLDevice         *_nvDevice;
    NVAirShaderResult   *_airResult;
    NVMTLShaderCodeSlice _codeSlice;
}

- (NVMTLDevice *)nvDevice { return _nvDevice; }
- (const NVAirShaderResult *)airResult { return _airResult; }
- (NVMTLShaderCodeSlice)codeSlice { return _codeSlice; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024u; }
- (NSUInteger)threadExecutionWidth { return 32u; }
- (NSUInteger)staticThreadgroupMemoryLength { return _airResult ? _airResult->smem_size : 0u; }

- (nullable instancetype)initWithDevice:(NVMTLDevice *)device
                               function:(id<MTLFunction>)function
                             descriptor:(nullable MTLComputePipelineDescriptor *)descriptor
                                  error:(NSError * _Nullable * _Nullable)error
{
    if (!device || !function) {
        return nil;
    }

    MTLComputePipelineDescriptor *desc = descriptor;
    if (!desc) {
        desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = function;
    }

    self = [super initWithDevice:device pipelineStateDescriptor:desc];
    if (!self) {
        return nil;
    }

    _nvDevice = device;
    _airResult = compileFunctionToAir(device, function, error);
    if (!_airResult) {
        return nil;
    }

    _codeSlice = [device uploadShaderResult:_airResult includeSph:NO];
    if (!_codeSlice.valid) {
        nvair_result_destroy(_airResult);
        _airResult = nullptr;
        return nil;
    }
    return self;
}

- (void)dealloc
{
    if (_airResult) {
        nvair_result_destroy(_airResult);
        _airResult = nullptr;
    }
}

@end
