//
// nvmtl_hw.h
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#ifndef NVMTL_HW_H
#define NVMTL_HW_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nvair2nir/nvair2nir.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NVMTL_MAX_COLOR_TARGETS       8u
#define NVMTL_MAX_MIP_LEVELS          16u
#define NVMTL_MAX_VERTEX_ATTRIBS      31u
#define NVMTL_MAX_VERTEX_STREAMS      31u
#define NVMTL_TIC_SIZE                32u
#define NVMTL_TSC_SIZE                32u

#define NVMTL_KERNEL_CMD_GPFIFO_SUBMIT 0x00010000u
#define NVMTL_KERNEL_CMD_STAMP_RELEASE 0x00010001u
#define NVMTL_GPFIFO_FLAG_SYNC         (1u << 0)

#define NVMTL_STAGE_BIT_VERTEX        (1u << 0)
#define NVMTL_STAGE_BIT_FRAGMENT      (1u << 1)
#define NVMTL_STAGE_BIT_MESH          (1u << 2)
#define NVMTL_STAGE_BIT_OBJECT        (1u << 3)
#define NVMTL_STAGE_BIT_COMPUTE       (1u << 4)

typedef enum NVMTLTextureDim {
    NVMTL_TEX_DIM_1D = 1,
    NVMTL_TEX_DIM_2D = 2,
    NVMTL_TEX_DIM_3D = 3,
} NVMTLTextureDim;

typedef enum NVMTLTextureViewType {
    NVMTL_VIEW_1D = 0,
    NVMTL_VIEW_2D = 1,
    NVMTL_VIEW_3D = 2,
    NVMTL_VIEW_3D_SLICED = 3,
    NVMTL_VIEW_CUBE = 4,
    NVMTL_VIEW_1D_ARRAY = 5,
    NVMTL_VIEW_2D_ARRAY = 6,
    NVMTL_VIEW_CUBE_ARRAY = 7,
} NVMTLTextureViewType;

typedef enum NVMTLSwizzle {
    NVMTL_SWIZZLE_ZERO = 0,
    NVMTL_SWIZZLE_ONE = 1,
    NVMTL_SWIZZLE_R = 2,
    NVMTL_SWIZZLE_G = 3,
    NVMTL_SWIZZLE_B = 4,
    NVMTL_SWIZZLE_A = 5,
} NVMTLSwizzle;

typedef enum NVMTLAddressMode {
    NVMTL_ADDR_CLAMP_TO_EDGE = 0,
    NVMTL_ADDR_MIRROR_CLAMP_TO_EDGE = 1,
    NVMTL_ADDR_REPEAT = 2,
    NVMTL_ADDR_MIRROR_REPEAT = 3,
    NVMTL_ADDR_CLAMP_TO_ZERO = 4,
    NVMTL_ADDR_CLAMP_TO_BORDER = 5,
} NVMTLAddressMode;

typedef enum NVMTLFilter {
    NVMTL_FILTER_NEAREST = 0,
    NVMTL_FILTER_LINEAR = 1,
} NVMTLFilter;

typedef enum NVMTLMipFilter {
    NVMTL_MIP_FILTER_NONE = 0,
    NVMTL_MIP_FILTER_NEAREST = 1,
    NVMTL_MIP_FILTER_LINEAR = 2,
} NVMTLMipFilter;

typedef enum NVMTLCompareFunc {
    NVMTL_CMP_NEVER = 0,
    NVMTL_CMP_LESS = 1,
    NVMTL_CMP_EQUAL = 2,
    NVMTL_CMP_LESS_EQUAL = 3,
    NVMTL_CMP_GREATER = 4,
    NVMTL_CMP_NOT_EQUAL = 5,
    NVMTL_CMP_GREATER_EQUAL = 6,
    NVMTL_CMP_ALWAYS = 7,
} NVMTLCompareFunc;

typedef enum NVMTLStencilOp {
    NVMTL_STENCIL_KEEP = 0,
    NVMTL_STENCIL_ZERO = 1,
    NVMTL_STENCIL_REPLACE = 2,
    NVMTL_STENCIL_INCR_CLAMP = 3,
    NVMTL_STENCIL_DECR_CLAMP = 4,
    NVMTL_STENCIL_INVERT = 5,
    NVMTL_STENCIL_INCR_WRAP = 6,
    NVMTL_STENCIL_DECR_WRAP = 7,
} NVMTLStencilOp;

typedef enum NVMTLBlendOp {
    NVMTL_BLEND_OP_ADD = 0,
    NVMTL_BLEND_OP_SUBTRACT = 1,
    NVMTL_BLEND_OP_REVERSE_SUBTRACT = 2,
    NVMTL_BLEND_OP_MIN = 3,
    NVMTL_BLEND_OP_MAX = 4,
} NVMTLBlendOp;

typedef enum NVMTLBlendFactor {
    NVMTL_BLEND_ZERO = 0,
    NVMTL_BLEND_ONE = 1,
    NVMTL_BLEND_SRC_COLOR = 2,
    NVMTL_BLEND_ONE_MINUS_SRC_COLOR = 3,
    NVMTL_BLEND_SRC_ALPHA = 4,
    NVMTL_BLEND_ONE_MINUS_SRC_ALPHA = 5,
    NVMTL_BLEND_DST_COLOR = 6,
    NVMTL_BLEND_ONE_MINUS_DST_COLOR = 7,
    NVMTL_BLEND_DST_ALPHA = 8,
    NVMTL_BLEND_ONE_MINUS_DST_ALPHA = 9,
    NVMTL_BLEND_SRC_ALPHA_SATURATE = 10,
    NVMTL_BLEND_BLEND_COLOR = 11,
    NVMTL_BLEND_ONE_MINUS_BLEND_COLOR = 12,
    NVMTL_BLEND_BLEND_ALPHA = 13,
    NVMTL_BLEND_ONE_MINUS_BLEND_ALPHA = 14,
    NVMTL_BLEND_SRC1_COLOR = 15,
    NVMTL_BLEND_ONE_MINUS_SRC1_COLOR = 16,
    NVMTL_BLEND_SRC1_ALPHA = 17,
    NVMTL_BLEND_ONE_MINUS_SRC1_ALPHA = 18,
} NVMTLBlendFactor;

typedef enum NVMTLPrimitiveType {
    NVMTL_PRIM_POINT = 0,
    NVMTL_PRIM_LINE = 1,
    NVMTL_PRIM_LINE_STRIP = 2,
    NVMTL_PRIM_TRIANGLE = 3,
    NVMTL_PRIM_TRIANGLE_STRIP = 4,
} NVMTLPrimitiveType;

typedef enum NVMTLIndexType {
    NVMTL_INDEX_UINT16 = 0,
    NVMTL_INDEX_UINT32 = 1,
} NVMTLIndexType;

typedef enum NVMTLCullMode {
    NVMTL_CULL_NONE = 0,
    NVMTL_CULL_FRONT = 1,
    NVMTL_CULL_BACK = 2,
} NVMTLCullMode;

typedef enum NVMTLWinding {
    NVMTL_WINDING_CW = 0,
    NVMTL_WINDING_CCW = 1,
} NVMTLWinding;

typedef enum NVMTLFillMode {
    NVMTL_FILL_SOLID = 0,
    NVMTL_FILL_LINES = 1,
} NVMTLFillMode;

typedef enum NVMTLLoadAction {
    NVMTL_LOAD_DONT_CARE = 0,
    NVMTL_LOAD_LOAD = 1,
    NVMTL_LOAD_CLEAR = 2,
} NVMTLLoadAction;

typedef enum NVMTLBorderColor {
    NVMTL_BORDER_TRANSPARENT_BLACK = 0,
    NVMTL_BORDER_OPAQUE_BLACK = 1,
    NVMTL_BORDER_OPAQUE_WHITE = 2,
} NVMTLBorderColor;

typedef struct NVMTLDeviceInfo {
    uint8_t sm;
    uint16_t cls_gpfifo;
    uint16_t cls_eng3d;
    uint16_t cls_compute;
    uint16_t cls_copy;
    uint16_t cls_eng2d;
    uint16_t cls_m2mf;
    uint32_t qmd_size;
    uint64_t vram_bytes;
    char chip_name[64];
    uint64_t nv_dev_raw[40];
} NVMTLDeviceInfo;

typedef struct NVMTLFormatInfo {
    uint64_t mtl_format;
    uint32_t pipe_format;
    uint32_t block_bytes;
    uint8_t block_width;
    uint8_t block_height;
    bool is_depth;
    bool is_stencil;
    bool is_srgb;
    bool is_compressed;
    bool is_integer;
    uint32_t rt_format;
    uint32_t zs_format;
} NVMTLFormatInfo;

typedef struct NVMTLTextureDesc {
    uint64_t mtl_pixel_format;
    NVMTLTextureDim dim;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t array_len;
    uint32_t mip_levels;
    uint32_t sample_count;
    bool linear;
    uint32_t explicit_row_stride_bytes;
} NVMTLTextureDesc;

typedef struct NVMTLTextureLevel {
    uint64_t offset_bytes;
    uint32_t row_stride_bytes;
    uint8_t gob_type;
    uint8_t x_log2;
    uint8_t y_log2;
    uint8_t z_log2;
} NVMTLTextureLevel;

typedef struct NVMTLTextureLayout {
    uint64_t mtl_pixel_format;
    uint32_t pipe_format;
    NVMTLTextureDim dim;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t array_len;
    uint32_t mip_levels;
    uint32_t sample_count;
    bool is_linear;
    uint64_t size_bytes;
    uint64_t array_stride_bytes;
    uint32_t align_bytes;
    uint16_t tile_mode;
    uint8_t pte_kind;
    uint8_t sample_layout;
    NVMTLTextureLevel levels[NVMTL_MAX_MIP_LEVELS];
    uint64_t nil_image_raw[64];
} NVMTLTextureLayout;

typedef struct NVMTLTextureViewDesc {
    uint64_t mtl_pixel_format;
    NVMTLTextureViewType view_type;
    bool storage_access;
    uint32_t base_level;
    uint32_t num_levels;
    uint32_t base_array_layer;
    uint32_t array_len;
    NVMTLSwizzle swizzle[4];
    float min_lod_clamp;
} NVMTLTextureViewDesc;

typedef struct NVMTLTicDesc {
    uint32_t bits[8];
} NVMTLTicDesc;

typedef struct NVMTLSamplerDesc {
    NVMTLAddressMode addr_u;
    NVMTLAddressMode addr_v;
    NVMTLAddressMode addr_w;
    NVMTLFilter mag_filter;
    NVMTLFilter min_filter;
    NVMTLMipFilter mip_filter;
    uint32_t max_anisotropy;
    float lod_min_clamp;
    float lod_max_clamp;
    bool normalized_coords;
    bool compare_enable;
    NVMTLCompareFunc compare_func;
    NVMTLBorderColor border_color;
} NVMTLSamplerDesc;

typedef struct NVMTLTscDesc {
    uint32_t bits[8];
} NVMTLTscDesc;

typedef struct NVMTLRootCbuf {
    uint64_t buffers[NV_ROOT_CBUF_MAX_BUFFERS];
    uint64_t pad0;
    uint32_t buffer_sizes[NV_ROOT_CBUF_MAX_BUFFERS];
    uint32_t pad1;
    uint32_t textures[NV_ROOT_CBUF_MAX_TEXTURES];
    uint32_t samplers[NV_ROOT_CBUF_MAX_SAMPLERS];
    uint32_t tg_offsets[NV_ROOT_CBUF_MAX_TG_BUFFERS];
    uint32_t pad2;
    uint32_t grid_threads[4];
    uint32_t grid_groups[4];
    uint32_t tg_threads[4];
    uint32_t base_draw[4];
    uint32_t sample_locs[4];
    uint32_t sample_masks[4];
    uint64_t printf_buf;
    uint8_t pad3[0x58];
} NVMTLRootCbuf;

typedef struct NVMTLViewport {
    double origin_x;
    double origin_y;
    double width;
    double height;
    double znear;
    double zfar;
} NVMTLViewport;

typedef struct NVMTLScissorRect {
    uint32_t x;
    uint32_t y;
    uint32_t width;
    uint32_t height;
} NVMTLScissorRect;

typedef struct NVMTLColorAttachmentHW {
    bool enabled;
    const NVMTLTextureLayout *layout;
    uint64_t gpu_va;
    uint32_t mip_level;
    uint32_t base_slice;
    uint32_t slice_count;
    NVMTLLoadAction load_action;
    float clear_color[4];
} NVMTLColorAttachmentHW;

typedef struct NVMTLDepthStencilAttachmentHW {
    bool has_depth;
    bool has_stencil;
    const NVMTLTextureLayout *layout;
    uint64_t gpu_va;
    uint32_t mip_level;
    uint32_t base_slice;
    uint32_t slice_count;
    NVMTLLoadAction depth_load_action;
    NVMTLLoadAction stencil_load_action;
    float clear_depth;
    uint8_t clear_stencil;
} NVMTLDepthStencilAttachmentHW;

typedef struct NVMTLRenderPassDesc {
    uint32_t render_width;
    uint32_t render_height;
    uint32_t layer_count;
    uint32_t sample_count;
    uint32_t color_count;
    NVMTLColorAttachmentHW color[NVMTL_MAX_COLOR_TARGETS];
    NVMTLDepthStencilAttachmentHW depth_stencil;
} NVMTLRenderPassDesc;

typedef struct NVMTLBlendAttachmentHW {
    bool blend_enable;
    NVMTLBlendOp rgb_op;
    NVMTLBlendOp alpha_op;
    NVMTLBlendFactor src_rgb;
    NVMTLBlendFactor dst_rgb;
    NVMTLBlendFactor src_alpha;
    NVMTLBlendFactor dst_alpha;
    uint8_t write_mask;
} NVMTLBlendAttachmentHW;

typedef struct NVMTLShaderBindHW {
    bool enabled;
    uint64_t hdr_gpu_va;
    uint32_t total_size;
    uint8_t num_gprs;
    uint16_t local_size;
    uint32_t smem_size;
} NVMTLShaderBindHW;

typedef struct NVMTLVertexAttribHW {
    bool enabled;
    uint32_t buffer_index;
    uint32_t offset;
    uint32_t mtl_vertex_format;
} NVMTLVertexAttribHW;

typedef struct NVMTLVertexStreamLayoutHW {
    bool enabled;
    uint32_t stride;
    bool per_instance;
    uint32_t divisor;
} NVMTLVertexStreamLayoutHW;

typedef struct NVMTLRenderPipelineHW {
    NVMTLShaderBindHW vertex_shader;
    NVMTLShaderBindHW fragment_shader;
    NVMTLShaderBindHW object_shader;
    NVMTLShaderBindHW mesh_shader;
    bool rasterization_enabled;
    bool alpha_to_coverage;
    bool alpha_to_one;
    uint32_t sample_count;
    uint32_t color_count;
    NVMTLBlendAttachmentHW blend[NVMTL_MAX_COLOR_TARGETS];
    uint32_t num_vertex_attribs;
    NVMTLVertexAttribHW vertex_attribs[NVMTL_MAX_VERTEX_ATTRIBS];
    NVMTLVertexStreamLayoutHW vertex_streams[NVMTL_MAX_VERTEX_STREAMS];
} NVMTLRenderPipelineHW;

typedef struct NVMTLStencilFaceHW {
    NVMTLCompareFunc compare;
    NVMTLStencilOp stencil_fail;
    NVMTLStencilOp depth_fail;
    NVMTLStencilOp depth_pass;
    uint8_t read_mask;
    uint8_t write_mask;
} NVMTLStencilFaceHW;

typedef struct NVMTLDepthStencilStateHW {
    bool depth_test_enable;
    bool depth_write_enable;
    NVMTLCompareFunc depth_compare;
    bool stencil_enable;
    NVMTLStencilFaceHW front;
    NVMTLStencilFaceHW back;
} NVMTLDepthStencilStateHW;

typedef struct NVMTLRasterState {
    NVMTLCullMode cull_mode;
    NVMTLWinding front_face;
    NVMTLFillMode fill_mode;
    bool depth_clip;
    float depth_bias;
    float depth_slope_scale;
    float depth_bias_clamp;
    float blend_color[4];
} NVMTLRasterState;

typedef struct NVMTLCopySurface {
    bool is_buffer;
    uint64_t gpu_va;
    uint32_t bpp;
    uint32_t row_stride_bytes;
    uint32_t image_stride_bytes;
    const NVMTLTextureLayout *layout;
    uint32_t mip_level;
    uint32_t slice;
    uint32_t x;
    uint32_t y;
    uint32_t z;
} NVMTLCopySurface;

typedef struct NVMTLPushBuf {
    uint32_t *base;
    uint32_t *cur;
    uint32_t *limit;
    uint64_t gpu_va;
    bool overflowed;
} NVMTLPushBuf;

typedef struct NVMTLGpfifoWireEntry {
    uint64_t gpu_va;
    uint32_t dword_count;
    uint32_t flags;
} NVMTLGpfifoWireEntry;

typedef struct NVMTLKernelCmdHeader {
    uint32_t type;
    uint32_t size;
} NVMTLKernelCmdHeader;

bool nvmtl_device_info_init(
    uint8_t sm,
    uint16_t cls_gpfifo,
    uint16_t cls_eng3d,
    uint16_t cls_compute,
    uint16_t cls_copy,
    uint64_t vram_bytes,
    const char *chip_name,
    NVMTLDeviceInfo *out);

bool nvmtl_format_lookup(uint64_t mtl_pixel_format, NVMTLFormatInfo *out);

bool nvmtl_texture_layout_init(
    const NVMTLDeviceInfo *dev,
    const NVMTLTextureDesc *desc,
    NVMTLTextureLayout *out);

bool nvmtl_texture_pack_tic(
    const NVMTLDeviceInfo *dev,
    const NVMTLTextureLayout *layout,
    const NVMTLTextureViewDesc *view,
    uint64_t gpu_va,
    NVMTLTicDesc *out);

bool nvmtl_buffer_pack_tic(
    const NVMTLDeviceInfo *dev,
    uint64_t gpu_va,
    uint64_t mtl_pixel_format,
    uint32_t num_elements,
    NVMTLTicDesc *out);

void nvmtl_null_pack_tic(
    const NVMTLDeviceInfo *dev,
    uint64_t zero_page_va,
    NVMTLTicDesc *out);

bool nvmtl_texture_cpu_upload(
    const NVMTLTextureLayout *layout,
    void *gpu_mapped_base,
    uint32_t mip_level,
    uint32_t slice,
    uint32_t x,
    uint32_t y,
    uint32_t z,
    uint32_t w,
    uint32_t h,
    uint32_t d,
    const void *src_linear,
    size_t bytes_per_row,
    size_t bytes_per_image);

bool nvmtl_texture_cpu_download(
    const NVMTLTextureLayout *layout,
    const void *gpu_mapped_base,
    uint32_t mip_level,
    uint32_t slice,
    uint32_t x,
    uint32_t y,
    uint32_t z,
    uint32_t w,
    uint32_t h,
    uint32_t d,
    void *dst_linear,
    size_t bytes_per_row,
    size_t bytes_per_image);

void nvmtl_sampler_pack_tsc(
    const NVMTLDeviceInfo *dev,
    const NVMTLSamplerDesc *desc,
    NVMTLTscDesc *out);

void nvmtl_push_init(NVMTLPushBuf *pb, uint32_t *buf, size_t max_dwords, uint64_t gpu_va);
size_t nvmtl_push_dwords(const NVMTLPushBuf *pb);
size_t nvmtl_push_bytes(const NVMTLPushBuf *pb);
bool nvmtl_push_validate(const NVMTLPushBuf *pb);

bool nvmtl_emit_channel_init(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint64_t tic_pool_va,
    uint32_t tic_count,
    uint64_t tsc_pool_va,
    uint32_t tsc_count,
    uint64_t zero_page_va,
    uint64_t draw_cb0_va);

bool nvmtl_emit_render_pass_begin(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    const NVMTLRenderPassDesc *rp);

bool nvmtl_emit_render_pipeline(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    const NVMTLRenderPipelineHW *pipe);

bool nvmtl_emit_viewport(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint32_t index,
    const NVMTLViewport *vp);

bool nvmtl_emit_scissor(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint32_t index,
    const NVMTLScissorRect *sc);

bool nvmtl_emit_raster_state(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    const NVMTLRasterState *rs);

bool nvmtl_emit_depth_stencil_state(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    const NVMTLDepthStencilStateHW *ds,
    uint32_t front_ref,
    uint32_t back_ref,
    bool has_depth,
    bool has_stencil);

bool nvmtl_emit_vertex_buffer(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint32_t stream,
    uint64_t gpu_va,
    uint64_t size_bytes,
    uint32_t stride,
    bool per_instance,
    uint32_t divisor);

bool nvmtl_emit_root_cbuf_graphics(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint64_t cbuf_gpu_va,
    const NVMTLRootCbuf *cbuf,
    uint32_t stage_mask);

bool nvmtl_emit_draw_primitives(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    NVMTLPrimitiveType prim_type,
    uint32_t vertex_start,
    uint32_t vertex_count,
    uint32_t instance_count,
    uint32_t base_instance);

bool nvmtl_emit_draw_indexed(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    NVMTLPrimitiveType prim_type,
    uint64_t index_buf_va,
    uint64_t index_buf_size,
    NVMTLIndexType index_type,
    uint32_t index_count,
    uint32_t instance_count,
    int32_t base_vertex,
    uint32_t base_instance);

bool nvmtl_emit_draw_mesh(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint32_t groups_x,
    uint32_t groups_y,
    uint32_t groups_z);

bool nvmtl_emit_compute_dispatch(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint64_t qmd_gpu_va);

bool nvmtl_emit_copy_buffer(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint64_t src_va,
    uint64_t dst_va,
    uint64_t size_bytes);

bool nvmtl_emit_fill_buffer(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint64_t dst_va,
    uint64_t size_bytes,
    uint8_t value);

bool nvmtl_emit_copy_texture(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    const NVMTLCopySurface *src,
    const NVMTLCopySurface *dst,
    uint32_t width_px,
    uint32_t height_px,
    uint32_t depth_or_layers);

bool nvmtl_emit_barrier(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb);

size_t nvmtl_encode_gpfifo_kernel_cmd(
    void *dst,
    size_t dst_cap,
    const NVMTLGpfifoWireEntry *entries,
    uint32_t entry_count);

size_t nvmtl_encode_stamp_kernel_cmd(
    void *dst,
    size_t dst_cap,
    int32_t stamp_index,
    uint32_t stamp_value);

#ifdef __cplusplus
}
#endif

#endif
