//
// nvmtl_hw_encoder.c
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvmtl/nvmtl_hw.h"

#include <string.h>

#ifndef HAVE_FUNC_ATTRIBUTE_UNUSED
#define HAVE_FUNC_ATTRIBUTE_UNUSED 1
#endif

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wshorten-64-to-32"
#endif

#include "cl906f.h"
#include "cl9097.h"
#include "cl90b5.h"
#include "cl90c0.h"
#include "clb197.h"
#include "clc1b5.h"
#include "clc397.h"
#include "clc3c0.h"
#include "clc597.h"
#include "clc5c0.h"
#include "clc6c0.h"
#include "clc797.h"
#include "clcab5.h"
#include "clcb97.h"
#include "clcbc0.h"
#include "clcd97.h"
#include "drf.h"
#include "nv_device_info.h"
#include "nv_push.h"
#include "nv_push_cl9097.h"
#include "nv_push_cl90b5.h"
#include "nv_push_cl90c0.h"
#include "nv_push_cla0c0.h"
#include "nv_push_clb197.h"
#include "nv_push_clb1c0.h"
#include "nv_push_clc1b5.h"
#include "nv_push_clc397.h"
#include "nv_push_clc3c0.h"
#include "nv_push_clc597.h"
#include "nv_push_clc6c0.h"
#include "nv_push_clc797.h"
#include "nv_push_clcab5.h"
#include "nv_push_clcb97.h"
#include "nv_push_clcd97.h"
#include "nil.h"
#include "util/format/u_format.h"
#include "util/u_math.h"

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#define NVMTL_CLS_TURING_3D       0xc597u
#define NVMTL_CLS_AMPERE_B_3D     0xc797u
#define NVMTL_CLS_HOPPER_3D       0xcb97u
#define NVMTL_CLS_BLACKWELL_3D    0xcd97u
#define NVMTL_CLS_TURING_COMP     0xc5c0u
#define NVMTL_CLS_HOPPER_COMP     0xcbc0u
#define NVMTL_CLS_BLACKWELL_COPY  0xcab5u

static inline const struct nv_device_info *get_nv_dev(const NVMTLDeviceInfo *dev)
{
    return (const struct nv_device_info *)(const void *)dev->nv_dev_raw;
}

static inline const struct nil_image *get_nil_image(const NVMTLTextureLayout *layout)
{
    return (const struct nil_image *)(const void *)layout->nil_image_raw;
}

static inline uint32_t float_bits(float f)
{
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static bool push_begin(NVMTLPushBuf *pb, size_t need_dw, struct nv_push *out)
{
    if (!pb || !pb->base || pb->overflowed) {
        return false;
    }
    size_t rem = (size_t)(pb->limit - pb->cur);
    if (rem < need_dw) {
        pb->overflowed = true;
        return false;
    }
    nv_push_init(out, pb->cur, rem, SUBC_MASK_ALL);
    return true;
}

static void push_end(NVMTLPushBuf *pb, struct nv_push *p)
{
    pb->cur = p->end;
}

void nvmtl_push_init(NVMTLPushBuf *pb, uint32_t *buf, size_t max_dwords, uint64_t gpu_va)
{
    if (!pb) {
        return;
    }
    pb->base = buf;
    pb->cur = buf;
    pb->limit = buf ? (buf + max_dwords) : NULL;
    pb->gpu_va = gpu_va;
    pb->overflowed = false;
}

size_t nvmtl_push_dwords(const NVMTLPushBuf *pb)
{
    if (!pb || !pb->base || pb->cur < pb->base) {
        return 0u;
    }
    return (size_t)(pb->cur - pb->base);
}

size_t nvmtl_push_bytes(const NVMTLPushBuf *pb)
{
    return nvmtl_push_dwords(pb) * sizeof(uint32_t);
}

bool nvmtl_push_validate(const NVMTLPushBuf *pb)
{
    if (!pb || !pb->base || pb->overflowed || pb->cur < pb->base || pb->cur > pb->limit) {
        return false;
    }

    const uint32_t *cur = pb->base;
    while (cur < pb->cur) {
        uint32_t hdr = *cur++;
        uint32_t sec_op = NVVAL_GET(hdr, NV906F, DMA, SEC_OP);
        uint32_t subc = NVVAL_GET(hdr, NV906F, DMA, METHOD_SUBCHANNEL);
        if (subc > 4u) {
            return false;
        }
        if (sec_op == NV906F_DMA_SEC_OP_IMMD_DATA_METHOD) {
            continue;
        }
        if (sec_op != NV906F_DMA_SEC_OP_INC_METHOD &&
            sec_op != NV906F_DMA_SEC_OP_NON_INC_METHOD &&
            sec_op != NV906F_DMA_SEC_OP_ONE_INC) {
            return false;
        }
        uint32_t count = NVVAL_GET(hdr, NV906F, DMA, METHOD_COUNT);
        if (count == 0u || (size_t)(pb->cur - cur) < (size_t)count) {
            return false;
        }
        cur += count;
    }

#ifndef NDEBUG
    struct nv_push check;
    nv_push_init(&check, pb->base, (size_t)(pb->limit - pb->base), SUBC_MASK_ALL);
    check.end = pb->cur;
    nv_push_validate(&check);
#endif

    return cur == pb->cur;
}

bool nvmtl_emit_channel_init(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint64_t tic_pool_va,
    uint32_t tic_count,
    uint64_t tsc_pool_va,
    uint32_t tsc_count,
    uint64_t zero_page_va,
    uint64_t draw_cb0_va)
{
    if (!dev || !pb || tic_count == 0u || tsc_count == 0u) {
        return false;
    }

    const struct nv_device_info *nvdev = get_nv_dev(dev);
    struct nv_push p;
    if (!push_begin(pb, 220u, &p)) {
        return false;
    }

    P_MTHD(&p, NV9097, SET_OBJECT);
    P_NV9097_SET_OBJECT(&p, {
        .class_id = dev->cls_eng3d,
        .engine_id = 0,
    });

    P_MTHD(&p, NV90C0, SET_OBJECT);
    P_NV90C0_SET_OBJECT(&p, {
        .class_id = dev->cls_compute,
        .engine_id = 0,
    });

    /* Hopper+ requires 4 GiB aligned shared memory window. */
    uint64_t smem_win = (dev->cls_compute >= NVMTL_CLS_HOPPER_COMP)
        ? (1ull << 32)
        : (0xfeull << 24);
    P_MTHD(&p, NVC3C0, SET_SHADER_SHARED_MEMORY_WINDOW_A);
    P_NVC3C0_SET_SHADER_SHARED_MEMORY_WINDOW_A(&p, (uint32_t)(smem_win >> 32));
    P_NVC3C0_SET_SHADER_SHARED_MEMORY_WINDOW_B(&p, (uint32_t)(smem_win & 0xffffffffu));

    uint64_t lmem_win = 0xffull << 24;
    P_MTHD(&p, NVC3C0, SET_SHADER_LOCAL_MEMORY_WINDOW_A);
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A(&p, (uint32_t)(lmem_win >> 32));
    P_NVC3C0_SET_SHADER_LOCAL_MEMORY_WINDOW_B(&p, (uint32_t)(lmem_win & 0xffffffffu));

    P_MTHD(&p, NVC3C0, SET_TEX_HEADER_POOL_A);
    P_NVC3C0_SET_TEX_HEADER_POOL_A(&p, (uint32_t)(tic_pool_va >> 32));
    P_NVC3C0_SET_TEX_HEADER_POOL_B(&p, (uint32_t)(tic_pool_va & 0xffffffffu));
    P_NVC3C0_SET_TEX_HEADER_POOL_C(&p, tic_count - 1u);

    P_MTHD(&p, NVC3C0, SET_TEX_SAMPLER_POOL_A);
    P_NVC3C0_SET_TEX_SAMPLER_POOL_A(&p, (uint32_t)(tsc_pool_va >> 32));
    P_NVC3C0_SET_TEX_SAMPLER_POOL_B(&p, (uint32_t)(tsc_pool_va & 0xffffffffu));
    P_NVC3C0_SET_TEX_SAMPLER_POOL_C(&p, tsc_count - 1u);

    P_MTHD(&p, NV9097, SET_TEX_HEADER_POOL_A);
    P_NV9097_SET_TEX_HEADER_POOL_A(&p, (uint32_t)(tic_pool_va >> 32));
    P_NV9097_SET_TEX_HEADER_POOL_B(&p, (uint32_t)(tic_pool_va & 0xffffffffu));
    P_NV9097_SET_TEX_HEADER_POOL_C(&p, tic_count - 1u);

    P_MTHD(&p, NV9097, SET_TEX_SAMPLER_POOL_A);
    P_NV9097_SET_TEX_SAMPLER_POOL_A(&p, (uint32_t)(tsc_pool_va >> 32));
    P_NV9097_SET_TEX_SAMPLER_POOL_B(&p, (uint32_t)(tsc_pool_va & 0xffffffffu));
    P_NV9097_SET_TEX_SAMPLER_POOL_C(&p, tsc_count - 1u);

    if (dev->cls_eng3d >= NVMTL_CLS_TURING_3D && dev->cls_eng3d < NVMTL_CLS_BLACKWELL_3D) {
        P_IMMD(&p, NVC597, SET_MME_DATA_FIFO_CONFIG, FIFO_SIZE_SIZE_4KB);
    }
    if (dev->cls_eng3d >= NVMTL_CLS_HOPPER_3D) {
        P_IMMD(&p, NVCB97, SET_TEXTURE_HEADER_VERSION, 1u);
    }

    P_IMMD(&p, NV9097, SET_RENDER_ENABLE_C, MODE_TRUE);
    P_IMMD(&p, NV9097, SET_SHADER_LOCAL_MEMORY_WINDOW, (uint32_t)lmem_win);
    P_IMMD(&p, NV9097, SET_VIEWPORT_SCALE_OFFSET, ENABLE_TRUE);
    P_IMMD(&p, NV9097, SET_BLEND_SEPARATE_FOR_ALPHA, ENABLE_TRUE);
    P_IMMD(&p, NV9097, SET_BLEND_STATE_PER_TARGET, ENABLE_TRUE);
    P_IMMD(&p, NV9097, SET_SINGLE_CT_WRITE_CONTROL, ENABLE_FALSE);
    P_IMMD(&p, NV9097, SET_SINGLE_ROP_CONTROL, ENABLE_FALSE);
    P_IMMD(&p, NV9097, SET_TWO_SIDED_STENCIL_TEST, ENABLE_TRUE);
    P_IMMD(&p, NV9097, SET_SHADE_MODE, V_OGL_SMOOTH);
    P_IMMD(&p, NV9097, SET_POINT_CENTER_MODE, V_OGL);
    P_IMMD(&p, NV9097, SET_EDGE_FLAG, V_TRUE);
    P_IMMD(&p, NV9097, SET_SAMPLER_BINDING, V_INDEPENDENTLY);
    P_IMMD(&p, NV9097, SET_PRIMITIVE_TOPOLOGY_CONTROL, OVERRIDE_USE_SEPARATE_TOPOLOGY_STATE);
    P_IMMD(&p, NV9097, SET_DA_PRIMITIVE_RESTART_VERTEX_ARRAY, ENABLE_FALSE);
    P_IMMD(&p, NV9097, SET_ALIASED_LINE_WIDTH_ENABLE, V_TRUE);

    P_IMMD(&p, NV9097, SET_PS_WARP_WATERMARKS, {
        .low = 0x8u,
        .high = (uint32_t)(nvdev->max_warps_per_mp * nvdev->mp_per_tpc),
    });
    P_IMMD(&p, NV9097, SET_PS_REGISTER_WATERMARKS, {
        .low = 0x80u,
        .high = 0x1000u,
    });

    P_MTHD(&p, NV9097, SET_VERTEX_STREAM_SUBSTITUTE_A);
    P_NV9097_SET_VERTEX_STREAM_SUBSTITUTE_A(&p, (uint32_t)(zero_page_va >> 32));
    P_NV9097_SET_VERTEX_STREAM_SUBSTITUTE_B(&p, (uint32_t)(zero_page_va & 0xffffffffu));

    if (draw_cb0_va != 0u) {
        P_MTHD(&p, NV9097, SET_CONSTANT_BUFFER_SELECTOR_A);
        P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_A(&p, NV_ROOT_CBUF_TOTAL_SIZE);
        P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_B(&p, (uint32_t)(draw_cb0_va >> 32));
        P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_C(&p, (uint32_t)(draw_cb0_va & 0xffffffffu));

        for (uint32_t g = 0; g < 5u; ++g) {
            P_IMMD(&p, NV9097, BIND_GROUP_CONSTANT_BUFFER(g), {
                .valid = VALID_TRUE,
                .shader_slot = NV_ROOT_CBUF_INDEX,
            });
        }
    }

    push_end(pb, &p);
    return true;
}

static uint32_t to_hw_anti_alias(uint32_t sample_count)
{
    switch (sample_count) {
    case 2:  return NV9097_SET_ANTI_ALIAS_SAMPLES_MODE_2X1_D3D;
    case 4:  return NV9097_SET_ANTI_ALIAS_SAMPLES_MODE_2X2;
    case 8:  return NV9097_SET_ANTI_ALIAS_SAMPLES_MODE_4X2_D3D;
    default: return NV9097_SET_ANTI_ALIAS_SAMPLES_MODE_1X1;
    }
}

bool nvmtl_emit_render_pass_begin(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    const NVMTLRenderPassDesc *rp)
{
    if (!dev || !pb || !rp) {
        return false;
    }

    uint32_t color_count = rp->color_count;
    if (color_count > NVMTL_MAX_COLOR_TARGETS) {
        color_count = NVMTL_MAX_COLOR_TARGETS;
    }
    uint32_t layer_count = rp->layer_count ? rp->layer_count : 1u;
    uint32_t sample_count = rp->sample_count ? rp->sample_count : 1u;

    struct nv_push p;
    if (!push_begin(pb, 260u + color_count * 24u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, SET_ANTI_ALIAS, to_hw_anti_alias(sample_count));
    P_IMMD(&p, NV9097, SET_CT_SELECT, {
        .target_count = color_count ? color_count : 1u,
        .target0 = 0,
        .target1 = 1,
        .target2 = 2,
        .target3 = 3,
        .target4 = 4,
        .target5 = 5,
        .target6 = 6,
        .target7 = 7,
    });

    for (uint32_t i = 0; i < NVMTL_MAX_COLOR_TARGETS; ++i) {
        const NVMTLColorAttachmentHW *att = &rp->color[i];
        if (i < color_count && att->enabled && att->layout && att->gpu_va != 0u) {
            const struct nil_image *img = get_nil_image(att->layout);
            uint32_t mip = att->mip_level < img->num_levels ? att->mip_level : 0u;
            const struct nil_image_level *lvl = &img->levels[mip];
            struct nil_Extent4D_Samples ext_sa = nil_image_level_extent_sa(img, mip);

            uint64_t addr = att->gpu_va + lvl->offset_B;
            if (img->dim == NIL_IMAGE_DIM_3D) {
                addr += nil_image_level_z_offset_B(img, mip, att->base_slice);
            } else {
                addr += (uint64_t)att->base_slice * img->array_stride_B;
            }

            uint32_t ct_fmt = nil_format_to_color_target(img->format.p_format);
            uint32_t bpp = util_format_get_blocksize(img->format.p_format);
            uint32_t slices = att->slice_count ? att->slice_count : layer_count;

            P_MTHD(&p, NV9097, SET_COLOR_TARGET_A(i));
            P_NV9097_SET_COLOR_TARGET_A(&p, i, (uint32_t)(addr >> 32));
            P_NV9097_SET_COLOR_TARGET_B(&p, i, (uint32_t)(addr & 0xffffffffu));

            if (lvl->tiling.gob_type != NIL_GOB_TYPE_LINEAR) {
                uint32_t row_stride_el = bpp ? (lvl->row_stride_B / bpp) : ext_sa.width;
                P_NV9097_SET_COLOR_TARGET_WIDTH(&p, i, row_stride_el);
                P_NV9097_SET_COLOR_TARGET_HEIGHT(&p, i, ext_sa.height);
                P_NV9097_SET_COLOR_TARGET_FORMAT(&p, i, ct_fmt);
                P_NV9097_SET_COLOR_TARGET_MEMORY(&p, i, {
                    .block_width = BLOCK_WIDTH_ONE_GOB,
                    .block_height = lvl->tiling.y_log2,
                    .block_depth = lvl->tiling.z_log2,
                    .layout = LAYOUT_BLOCKLINEAR,
                    .third_dimension_control = (img->dim == NIL_IMAGE_DIM_3D)
                        ? THIRD_DIMENSION_CONTROL_THIRD_DIMENSION_DEFINES_DEPTH_SIZE
                        : THIRD_DIMENSION_CONTROL_THIRD_DIMENSION_DEFINES_ARRAY_SIZE,
                });
                P_NV9097_SET_COLOR_TARGET_THIRD_DIMENSION(&p, i, slices);
                P_NV9097_SET_COLOR_TARGET_ARRAY_PITCH(&p, i, (uint32_t)(img->array_stride_B >> 2));
                P_NV9097_SET_COLOR_TARGET_LAYER(&p, i, 0u);
            } else {
                P_NV9097_SET_COLOR_TARGET_WIDTH(&p, i, lvl->row_stride_B);
                P_NV9097_SET_COLOR_TARGET_HEIGHT(&p, i, ext_sa.height);
                P_NV9097_SET_COLOR_TARGET_FORMAT(&p, i, ct_fmt);
                P_NV9097_SET_COLOR_TARGET_MEMORY(&p, i, {
                    .layout = LAYOUT_PITCH,
                    .third_dimension_control = THIRD_DIMENSION_CONTROL_THIRD_DIMENSION_DEFINES_ARRAY_SIZE,
                });
                P_NV9097_SET_COLOR_TARGET_THIRD_DIMENSION(&p, i, 1u);
                P_NV9097_SET_COLOR_TARGET_ARRAY_PITCH(&p, i, 0u);
                P_NV9097_SET_COLOR_TARGET_LAYER(&p, i, 0u);
            }
            P_IMMD(&p, NV9097, SET_COLOR_COMPRESSION(i), ENABLE_FALSE);
        } else {
            P_MTHD(&p, NV9097, SET_COLOR_TARGET_A(i));
            P_NV9097_SET_COLOR_TARGET_A(&p, i, 0u);
            P_NV9097_SET_COLOR_TARGET_B(&p, i, 0u);
            P_NV9097_SET_COLOR_TARGET_WIDTH(&p, i, 64u);
            P_NV9097_SET_COLOR_TARGET_HEIGHT(&p, i, 0u);
            P_NV9097_SET_COLOR_TARGET_FORMAT(&p, i, V_DISABLED);
            P_NV9097_SET_COLOR_TARGET_MEMORY(&p, i, { .layout = LAYOUT_BLOCKLINEAR });
            P_NV9097_SET_COLOR_TARGET_THIRD_DIMENSION(&p, i, layer_count);
            P_NV9097_SET_COLOR_TARGET_ARRAY_PITCH(&p, i, 0u);
            P_NV9097_SET_COLOR_TARGET_LAYER(&p, i, 0u);
            P_IMMD(&p, NV9097, SET_COLOR_COMPRESSION(i), ENABLE_FALSE);
        }
    }

    const NVMTLDepthStencilAttachmentHW *ds = &rp->depth_stencil;
    if ((ds->has_depth || ds->has_stencil) && ds->layout && ds->gpu_va != 0u) {
        const struct nil_image *img = get_nil_image(ds->layout);
        uint32_t mip = ds->mip_level < img->num_levels ? ds->mip_level : 0u;
        const struct nil_image_level *lvl = &img->levels[mip];
        struct nil_Extent4D_Samples ext_sa = nil_image_level_extent_sa(img, mip);
        uint64_t addr = ds->gpu_va + lvl->offset_B;
        uint32_t zs_fmt = nil_format_to_depth_stencil(img->format.p_format);
        uint32_t bpp = util_format_get_blocksize(img->format.p_format);
        uint32_t row_stride_el = bpp ? (lvl->row_stride_B / bpp) : ext_sa.width;
        uint32_t slices = ds->slice_count ? ds->slice_count : layer_count;

        P_MTHD(&p, NV9097, SET_ZT_A);
        P_NV9097_SET_ZT_A(&p, (uint32_t)(addr >> 32));
        P_NV9097_SET_ZT_B(&p, (uint32_t)(addr & 0xffffffffu));

        if (dev->cls_eng3d >= NVMTL_CLS_BLACKWELL_3D) {
            P_NVCD97_SET_ZT_FORMAT(&p, {
                .v = zs_fmt,
                .stencil_is_separate = false,
            });
        } else {
            P_NV9097_SET_ZT_FORMAT(&p, zs_fmt);
        }

        P_NV9097_SET_ZT_BLOCK_SIZE(&p, {
            .width = WIDTH_ONE_GOB,
            .height = lvl->tiling.y_log2,
            .depth = DEPTH_ONE_GOB,
        });
        P_NV9097_SET_ZT_ARRAY_PITCH(&p, (uint32_t)(img->array_stride_B >> 2));

        P_IMMD(&p, NV9097, SET_ZT_SELECT, 1u);

        P_MTHD(&p, NV9097, SET_ZT_SIZE_A);
        P_NV9097_SET_ZT_SIZE_A(&p, row_stride_el);
        P_NV9097_SET_ZT_SIZE_B(&p, ext_sa.height);
        P_NV9097_SET_ZT_SIZE_C(&p, {
            .third_dimension = ds->base_slice + slices,
            .control = CONTROL_THIRD_DIMENSION_DEFINES_ARRAY_SIZE,
        });
        P_IMMD(&p, NV9097, SET_ZT_LAYER, ds->base_slice);
        P_IMMD(&p, NV9097, SET_Z_COMPRESSION, ENABLE_FALSE);
        P_IMMD(&p, NVB197, SET_STENCIL_COMPRESSION, ENABLE_FALSE);
        P_IMMD(&p, NVC597, SET_ZT_SPARSE, { .enable = ENABLE_FALSE });
    } else {
        P_IMMD(&p, NV9097, SET_ZT_SELECT, 0u);
    }

    bool any_clear = false;
    bool clear_z = (ds->has_depth && ds->depth_load_action == NVMTL_LOAD_CLEAR);
    bool clear_s = (ds->has_stencil && ds->stencil_load_action == NVMTL_LOAD_CLEAR);
    for (uint32_t i = 0; i < color_count; ++i) {
        if (rp->color[i].enabled && rp->color[i].load_action == NVMTL_LOAD_CLEAR) {
            any_clear = true;
            break;
        }
    }

    if (any_clear || clear_z || clear_s) {
        P_IMMD(&p, NV9097, SET_CLEAR_SURFACE_CONTROL, {
            .respect_stencil_mask = RESPECT_STENCIL_MASK_FALSE,
            .use_clear_rect = USE_CLEAR_RECT_TRUE,
            .use_scissor0 = USE_SCISSOR0_FALSE,
            .use_viewport_clip0 = USE_VIEWPORT_CLIP0_FALSE,
        });

        P_MTHD(&p, NV9097, SET_CLEAR_RECT_HORIZONTAL);
        P_NV9097_SET_CLEAR_RECT_HORIZONTAL(&p, {
            .xmin = 0u,
            .xmax = rp->render_width,
        });
        P_NV9097_SET_CLEAR_RECT_VERTICAL(&p, {
            .ymin = 0u,
            .ymax = rp->render_height,
        });

        if (clear_z) {
            P_IMMD(&p, NV9097, SET_Z_CLEAR_VALUE, float_bits(ds->clear_depth));
        }
        if (clear_s) {
            P_IMMD(&p, NV9097, SET_STENCIL_CLEAR_VALUE, ds->clear_stencil);
        }

        bool pending_zs = (clear_z || clear_s);
        for (uint32_t i = 0; i < color_count; ++i) {
            const NVMTLColorAttachmentHW *att = &rp->color[i];
            if (!att->enabled || att->load_action != NVMTL_LOAD_CLEAR) {
                continue;
            }
            P_MTHD(&p, NV9097, SET_COLOR_CLEAR_VALUE(0));
            P_NV9097_SET_COLOR_CLEAR_VALUE(&p, 0, float_bits(att->clear_color[0]));
            P_NV9097_SET_COLOR_CLEAR_VALUE(&p, 1, float_bits(att->clear_color[1]));
            P_NV9097_SET_COLOR_CLEAR_VALUE(&p, 2, float_bits(att->clear_color[2]));
            P_NV9097_SET_COLOR_CLEAR_VALUE(&p, 3, float_bits(att->clear_color[3]));

            P_IMMD(&p, NV9097, CLEAR_SURFACE, {
                .z_enable = pending_zs && clear_z,
                .stencil_enable = pending_zs && clear_s,
                .r_enable = true,
                .g_enable = true,
                .b_enable = true,
                .a_enable = true,
                .mrt_select = i,
                .rt_array_index = 0u,
            });
            pending_zs = false;
        }

        if (pending_zs) {
            P_IMMD(&p, NV9097, CLEAR_SURFACE, {
                .z_enable = clear_z,
                .stencil_enable = clear_s,
                .r_enable = false,
                .g_enable = false,
                .b_enable = false,
                .a_enable = false,
                .mrt_select = 0u,
                .rt_array_index = 0u,
            });
        }
    }

    push_end(pb, &p);
    return true;
}

static void emit_shader_stage(
    const NVMTLDeviceInfo *dev,
    struct nv_push *p,
    uint32_t hw_type,
    uint32_t bind_group,
    const NVMTLShaderBindHW *sh)
{
    if (!sh || !sh->enabled || sh->hdr_gpu_va == 0u) {
        P_IMMD(p, NV9097, SET_PIPELINE_SHADER(hw_type), {
            .enable = ENABLE_FALSE,
            .type = hw_type,
        });
        return;
    }

    P_IMMD(p, NV9097, SET_PIPELINE_SHADER(hw_type), {
        .enable = ENABLE_TRUE,
        .type = hw_type,
    });

    P_MTHD(p, NVC397, SET_PIPELINE_PROGRAM_ADDRESS_A(hw_type));
    P_NVC397_SET_PIPELINE_PROGRAM_ADDRESS_A(p, hw_type, (uint32_t)(sh->hdr_gpu_va >> 32));
    P_NVC397_SET_PIPELINE_PROGRAM_ADDRESS_B(p, hw_type, (uint32_t)(sh->hdr_gpu_va & 0xffffffffu));

    if (dev->cls_eng3d >= NVMTL_CLS_AMPERE_B_3D && sh->total_size > 0u) {
        uint32_t blocks = (sh->total_size + 255u) / 256u;
        if (blocks > 127u) {
            blocks = 127u;
        }
        P_NVC797_SET_PIPELINE_PROGRAM_PREFETCH(p, hw_type, blocks);
    }

    P_MTHD(p, NVC397, SET_PIPELINE_REGISTER_COUNT(hw_type));
    P_NVC397_SET_PIPELINE_REGISTER_COUNT(p, hw_type, sh->num_gprs);
    P_NVC397_SET_PIPELINE_BINDING(p, hw_type, bind_group);
}

static uint32_t to_hw_blend_op(NVMTLBlendOp op)
{
    switch (op) {
    case NVMTL_BLEND_OP_SUBTRACT:         return NV9097_SET_BLEND_COLOR_OP_V_OGL_FUNC_SUBTRACT;
    case NVMTL_BLEND_OP_REVERSE_SUBTRACT: return NV9097_SET_BLEND_COLOR_OP_V_OGL_FUNC_REVERSE_SUBTRACT;
    case NVMTL_BLEND_OP_MIN:              return NV9097_SET_BLEND_COLOR_OP_V_OGL_MIN;
    case NVMTL_BLEND_OP_MAX:              return NV9097_SET_BLEND_COLOR_OP_V_OGL_MAX;
    case NVMTL_BLEND_OP_ADD:
    default:                              return NV9097_SET_BLEND_COLOR_OP_V_OGL_FUNC_ADD;
    }
}

static uint32_t to_hw_blend_factor(NVMTLBlendFactor f)
{
    switch (f) {
    case NVMTL_BLEND_ZERO:                     return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ZERO;
    case NVMTL_BLEND_ONE:                      return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ONE;
    case NVMTL_BLEND_SRC_COLOR:                return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_SRC_COLOR;
    case NVMTL_BLEND_ONE_MINUS_SRC_COLOR:      return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ONE_MINUS_SRC_COLOR;
    case NVMTL_BLEND_SRC_ALPHA:                return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_SRC_ALPHA;
    case NVMTL_BLEND_ONE_MINUS_SRC_ALPHA:      return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ONE_MINUS_SRC_ALPHA;
    case NVMTL_BLEND_DST_COLOR:                return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_DST_COLOR;
    case NVMTL_BLEND_ONE_MINUS_DST_COLOR:      return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ONE_MINUS_DST_COLOR;
    case NVMTL_BLEND_DST_ALPHA:                return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_DST_ALPHA;
    case NVMTL_BLEND_ONE_MINUS_DST_ALPHA:      return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ONE_MINUS_DST_ALPHA;
    case NVMTL_BLEND_SRC_ALPHA_SATURATE:       return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_SRC_ALPHA_SATURATE;
    case NVMTL_BLEND_BLEND_COLOR:              return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_CONSTANT_COLOR;
    case NVMTL_BLEND_ONE_MINUS_BLEND_COLOR:    return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ONE_MINUS_CONSTANT_COLOR;
    case NVMTL_BLEND_BLEND_ALPHA:              return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_CONSTANT_ALPHA;
    case NVMTL_BLEND_ONE_MINUS_BLEND_ALPHA:    return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ONE_MINUS_CONSTANT_ALPHA;
    case NVMTL_BLEND_SRC1_COLOR:               return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_SRC1COLOR;
    case NVMTL_BLEND_ONE_MINUS_SRC1_COLOR:     return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_INVSRC1COLOR;
    case NVMTL_BLEND_SRC1_ALPHA:               return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_SRC1ALPHA;
    case NVMTL_BLEND_ONE_MINUS_SRC1_ALPHA:     return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_INVSRC1ALPHA;
    default:                                   return NV9097_SET_BLEND_COLOR_SOURCE_COEFF_V_OGL_ONE;
    }
}

typedef struct VertexAttribFmt {
    uint32_t widths;
    uint32_t num_type;
    bool swap_rb;
} VertexAttribFmt;

static VertexAttribFmt decode_mtl_vertex_format(uint32_t fmt)
{
    VertexAttribFmt out = {
        NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32_A32,
        NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT,
        false,
    };

    switch (fmt) {
    case 1:  out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT; break;
    case 2:  out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT; break;
    case 3:  out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8_A8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT; break;
    case 4:  out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT; break;
    case 5:  out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT; break;
    case 6:  out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8_A8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT; break;
    case 7:  out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM; break;
    case 8:  out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM; break;
    case 9:  out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8_A8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM; break;
    case 10: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM; break;
    case 11: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM; break;
    case 12: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8_A8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM; break;
    case 13: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT; break;
    case 14: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT; break;
    case 15: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16_A16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT; break;
    case 16: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT; break;
    case 17: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT; break;
    case 18: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16_A16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT; break;
    case 19: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM; break;
    case 20: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM; break;
    case 21: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16_A16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM; break;
    case 22: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM; break;
    case 23: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM; break;
    case 24: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16_A16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM; break;
    case 25: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT; break;
    case 26: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT; break;
    case 27: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16_G16_B16_A16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT; break;
    case 28: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT; break;
    case 29: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT; break;
    case 30: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT; break;
    case 31: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32_A32; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT; break;
    case 32: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT; break;
    case 33: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT; break;
    case 34: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT; break;
    case 35: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32_A32; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT; break;
    case 36: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT; break;
    case 37: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT; break;
    case 38: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT; break;
    case 39: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R32_G32_B32_A32; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT; break;
    case 40: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_A2B10G10R10; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM; break;
    case 41: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_A2B10G10R10; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM; break;
    case 42: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8_G8_B8_A8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM; out.swap_rb = true; break;
    case 45: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT; break;
    case 46: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT; break;
    case 47: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM; break;
    case 48: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R8; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM; break;
    case 49: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UINT; break;
    case 50: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SINT; break;
    case 51: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_UNORM; break;
    case 52: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_SNORM; break;
    case 53: out.widths = NV9097_SET_VERTEX_ATTRIBUTE_A_COMPONENT_BIT_WIDTHS_R16; out.num_type = NV9097_SET_VERTEX_ATTRIBUTE_A_NUMERICAL_TYPE_NUM_FLOAT; break;
    default: break;
    }
    return out;
}

bool nvmtl_emit_render_pipeline(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    const NVMTLRenderPipelineHW *pipe)
{
    if (!dev || !pb || !pipe) {
        return false;
    }

    uint32_t color_count = pipe->color_count;
    if (color_count > NVMTL_MAX_COLOR_TARGETS) {
        color_count = NVMTL_MAX_COLOR_TARGETS;
    }

    struct nv_push p;
    if (!push_begin(pb, 220u, &p)) {
        return false;
    }

    bool mesh_pipe = pipe->mesh_shader.enabled;
    bool has_object = pipe->object_shader.enabled;

    if (mesh_pipe) {
        P_IMMD(&p, NVC597, SET_MESH_CONTROL, ENABLE_TRUE);
        if (has_object) {
            emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_VERTEX, 0u, &pipe->object_shader);
            emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_TESSELLATION, 2u, &pipe->mesh_shader);
            uint32_t smem_lines = (pipe->object_shader.smem_size + 127u) / 128u;
            P_IMMD(&p, NVC597, SET_MESH_INIT_SHADER, {
                .thread_count = pipe->object_shader.local_size ? pipe->object_shader.local_size : 32u,
                .local_buffer_lines = smem_lines,
                .output_to_m_s_lines = smem_lines,
            });
        } else {
            emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_VERTEX, 0u, &pipe->mesh_shader);
            emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_TESSELLATION, 2u, NULL);
        }
        emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_TESSELLATION_INIT, 1u, NULL);
        emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_GEOMETRY, 3u, NULL);
    } else {
        P_IMMD(&p, NVC597, SET_MESH_CONTROL, ENABLE_FALSE);
        emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_VERTEX, 0u, &pipe->vertex_shader);
        emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_TESSELLATION_INIT, 1u, NULL);
        emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_TESSELLATION, 2u, NULL);
        emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_GEOMETRY, 3u, NULL);
    }

    emit_shader_stage(dev, &p, NV9097_SET_PIPELINE_SHADER_TYPE_PIXEL, 4u, &pipe->fragment_shader);

    P_IMMD(&p, NV9097, SET_RASTER_ENABLE, pipe->rasterization_enabled ? V_TRUE : V_FALSE);
    P_IMMD(&p, NV9097, SET_ANTI_ALIAS_ENABLE, (pipe->sample_count > 1u) ? V_TRUE : V_FALSE);
    P_IMMD(&p, NV9097, SET_ANTI_ALIAS_ALPHA_CONTROL, {
        .alpha_to_coverage = pipe->alpha_to_coverage,
        .alpha_to_one = pipe->alpha_to_one,
    });

    for (uint32_t a = 0; a < color_count; ++a) {
        const NVMTLBlendAttachmentHW *b = &pipe->blend[a];
        P_IMMD(&p, NV9097, SET_BLEND(a), b->blend_enable ? ENABLE_TRUE : ENABLE_FALSE);
        if (b->blend_enable) {
            P_MTHD(&p, NV9097, SET_BLEND_PER_TARGET_SEPARATE_FOR_ALPHA(a));
            P_NV9097_SET_BLEND_PER_TARGET_SEPARATE_FOR_ALPHA(&p, a, ENABLE_TRUE);
            P_NV9097_SET_BLEND_PER_TARGET_COLOR_OP(&p, a, to_hw_blend_op(b->rgb_op));
            P_NV9097_SET_BLEND_PER_TARGET_COLOR_SOURCE_COEFF(&p, a, to_hw_blend_factor(b->src_rgb));
            P_NV9097_SET_BLEND_PER_TARGET_COLOR_DEST_COEFF(&p, a, to_hw_blend_factor(b->dst_rgb));
            P_NV9097_SET_BLEND_PER_TARGET_ALPHA_OP(&p, a, to_hw_blend_op(b->alpha_op));
            P_NV9097_SET_BLEND_PER_TARGET_ALPHA_SOURCE_COEFF(&p, a, to_hw_blend_factor(b->src_alpha));
            P_NV9097_SET_BLEND_PER_TARGET_ALPHA_DEST_COEFF(&p, a, to_hw_blend_factor(b->dst_alpha));
        }

        P_IMMD(&p, NV9097, SET_CT_WRITE(a), {
            .r_enable = (b->write_mask & 0x1u) != 0u,
            .g_enable = (b->write_mask & 0x2u) != 0u,
            .b_enable = (b->write_mask & 0x4u) != 0u,
            .a_enable = (b->write_mask & 0x8u) != 0u,
        });
    }

    if (!mesh_pipe && pipe->num_vertex_attribs > 0u) {
        uint32_t count = pipe->num_vertex_attribs;
        if (count > NVMTL_MAX_VERTEX_ATTRIBS) {
            count = NVMTL_MAX_VERTEX_ATTRIBS;
        }
        P_MTHD(&p, NV9097, SET_VERTEX_ATTRIBUTE_A(0));
        for (uint32_t i = 0; i < count; ++i) {
            const NVMTLVertexAttribHW *va = &pipe->vertex_attribs[i];
            if (va->enabled) {
                VertexAttribFmt vf = decode_mtl_vertex_format(va->mtl_vertex_format);
                P_NV9097_SET_VERTEX_ATTRIBUTE_A(&p, i, {
                    .stream = va->buffer_index,
                    .source = SOURCE_ACTIVE,
                    .offset = va->offset,
                    .component_bit_widths = vf.widths,
                    .numerical_type = vf.num_type,
                    .swap_r_and_b = vf.swap_rb,
                });
            } else {
                P_NV9097_SET_VERTEX_ATTRIBUTE_A(&p, i, {
                    .source = SOURCE_INACTIVE,
                    .component_bit_widths = COMPONENT_BIT_WIDTHS_R32_G32_B32_A32,
                    .numerical_type = NUMERICAL_TYPE_NUM_FLOAT,
                });
            }
        }
    }

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_viewport(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint32_t index,
    const NVMTLViewport *vp)
{
    (void)dev;
    if (!pb || !vp || index >= 16u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 20u, &p)) {
        return false;
    }

    float sx = (float)(0.5 * vp->width);
    float sy = (float)(-0.5 * vp->height);
    float sz = (float)(vp->zfar - vp->znear);
    float ox = (float)(vp->origin_x + 0.5 * vp->width);
    float oy = (float)(vp->origin_y + 0.5 * vp->height);
    float oz = (float)vp->znear;

    P_MTHD(&p, NV9097, SET_VIEWPORT_SCALE_X(index));
    P_NV9097_SET_VIEWPORT_SCALE_X(&p, index, float_bits(sx));
    P_NV9097_SET_VIEWPORT_SCALE_Y(&p, index, float_bits(sy));
    P_NV9097_SET_VIEWPORT_SCALE_Z(&p, index, float_bits(sz));
    P_NV9097_SET_VIEWPORT_OFFSET_X(&p, index, float_bits(ox));
    P_NV9097_SET_VIEWPORT_OFFSET_Y(&p, index, float_bits(oy));
    P_NV9097_SET_VIEWPORT_OFFSET_Z(&p, index, float_bits(oz));

    uint32_t x0 = vp->origin_x > 0.0 ? (uint32_t)vp->origin_x : 0u;
    uint32_t y0 = vp->origin_y > 0.0 ? (uint32_t)vp->origin_y : 0u;
    uint32_t w = vp->width > 0.0 ? (uint32_t)vp->width : 0u;
    uint32_t h = vp->height > 0.0 ? (uint32_t)vp->height : 0u;
    if (x0 > 0xffffu) x0 = 0xffffu;
    if (y0 > 0xffffu) y0 = 0xffffu;
    if (w > 0xffffu) w = 0xffffu;
    if (h > 0xffffu) h = 0xffffu;

    float zmin = (float)(vp->znear < vp->zfar ? vp->znear : vp->zfar);
    float zmax = (float)(vp->znear < vp->zfar ? vp->zfar : vp->znear);

    P_MTHD(&p, NV9097, SET_VIEWPORT_CLIP_HORIZONTAL(index));
    P_NV9097_SET_VIEWPORT_CLIP_HORIZONTAL(&p, index, {
        .x0 = x0,
        .width = w,
    });
    P_NV9097_SET_VIEWPORT_CLIP_VERTICAL(&p, index, {
        .y0 = y0,
        .height = h,
    });
    P_NV9097_SET_VIEWPORT_CLIP_MIN_Z(&p, index, float_bits(zmin));
    P_NV9097_SET_VIEWPORT_CLIP_MAX_Z(&p, index, float_bits(zmax));

    P_IMMD(&p, NVB197, SET_VIEWPORT_COORDINATE_SWIZZLE(index), {
        .x = X_POS_X,
        .y = Y_POS_Y,
        .z = Z_POS_Z,
        .w = W_POS_W,
    });

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_scissor(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint32_t index,
    const NVMTLScissorRect *sc)
{
    (void)dev;
    if (!pb || !sc || index >= 16u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 6u, &p)) {
        return false;
    }

    uint32_t xmin = sc->x > 0xffffu ? 0xffffu : sc->x;
    uint32_t ymin = sc->y > 0xffffu ? 0xffffu : sc->y;
    uint32_t xmax = (sc->x + sc->width) > 0xffffu ? 0xffffu : (sc->x + sc->width);
    uint32_t ymax = (sc->y + sc->height) > 0xffffu ? 0xffffu : (sc->y + sc->height);

    P_MTHD(&p, NV9097, SET_SCISSOR_ENABLE(index));
    P_NV9097_SET_SCISSOR_ENABLE(&p, index, V_TRUE);
    P_NV9097_SET_SCISSOR_HORIZONTAL(&p, index, {
        .xmin = xmin,
        .xmax = xmax,
    });
    P_NV9097_SET_SCISSOR_VERTICAL(&p, index, {
        .ymin = ymin,
        .ymax = ymax,
    });

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_raster_state(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    const NVMTLRasterState *rs)
{
    (void)dev;
    if (!pb || !rs) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 32u, &p)) {
        return false;
    }

    uint32_t poly_mode = (rs->fill_mode == NVMTL_FILL_LINES)
        ? NV9097_SET_FRONT_POLYGON_MODE_V_LINE
        : NV9097_SET_FRONT_POLYGON_MODE_V_FILL;
    P_MTHD(&p, NV9097, SET_FRONT_POLYGON_MODE);
    P_NV9097_SET_FRONT_POLYGON_MODE(&p, poly_mode);
    P_NV9097_SET_BACK_POLYGON_MODE(&p, poly_mode);

    P_IMMD(&p, NV9097, OGL_SET_CULL, rs->cull_mode != NVMTL_CULL_NONE);
    if (rs->cull_mode != NVMTL_CULL_NONE) {
        uint32_t face = (rs->cull_mode == NVMTL_CULL_FRONT)
            ? NV9097_OGL_SET_CULL_FACE_V_FRONT
            : NV9097_OGL_SET_CULL_FACE_V_BACK;
        P_IMMD(&p, NV9097, OGL_SET_CULL_FACE, face);
    }

    /* Metal Y-down viewport with negated viewport scale flips clip-space winding. */
    uint32_t front_face = (rs->front_face == NVMTL_WINDING_CW)
        ? NV9097_OGL_SET_FRONT_FACE_V_CCW
        : NV9097_OGL_SET_FRONT_FACE_V_CW;
    P_IMMD(&p, NV9097, OGL_SET_FRONT_FACE, front_face);

    P_IMMD(&p, NV9097, SET_VIEWPORT_CLIP_CONTROL, {
        .min_z_zero_max_z_one = MIN_Z_ZERO_MAX_Z_ONE_TRUE,
        .pixel_min_z = rs->depth_clip ? PIXEL_MIN_Z_CLIP : PIXEL_MIN_Z_CLAMP,
        .pixel_max_z = rs->depth_clip ? PIXEL_MAX_Z_CLIP : PIXEL_MAX_Z_CLAMP,
        .geometry_guardband_z = rs->depth_clip
            ? GEOMETRY_GUARDBAND_Z_SCALE_1
            : GEOMETRY_GUARDBAND_Z_SCALE_256,
    });

    bool bias_en = (rs->depth_bias != 0.0f || rs->depth_slope_scale != 0.0f);
    P_MTHD(&p, NV9097, SET_POLY_OFFSET_POINT);
    P_NV9097_SET_POLY_OFFSET_POINT(&p, bias_en);
    P_NV9097_SET_POLY_OFFSET_LINE(&p, bias_en);
    P_NV9097_SET_POLY_OFFSET_FILL(&p, bias_en);
    if (bias_en) {
        P_IMMD(&p, NV9097, SET_DEPTH_BIAS_CONTROL, DEPTH_FORMAT_DEPENDENT_TRUE);
        P_IMMD(&p, NV9097, SET_DEPTH_BIAS, float_bits(rs->depth_bias));
        P_IMMD(&p, NV9097, SET_SLOPE_SCALE_DEPTH_BIAS, float_bits(rs->depth_slope_scale));
        P_IMMD(&p, NV9097, SET_DEPTH_BIAS_CLAMP, float_bits(rs->depth_bias_clamp));
    }

    P_MTHD(&p, NV9097, SET_BLEND_CONST_RED);
    P_NV9097_SET_BLEND_CONST_RED(&p, float_bits(rs->blend_color[0]));
    P_NV9097_SET_BLEND_CONST_GREEN(&p, float_bits(rs->blend_color[1]));
    P_NV9097_SET_BLEND_CONST_BLUE(&p, float_bits(rs->blend_color[2]));
    P_NV9097_SET_BLEND_CONST_ALPHA(&p, float_bits(rs->blend_color[3]));

    push_end(pb, &p);
    return true;
}

static uint32_t to_hw_depth_func(NVMTLCompareFunc fn)
{
    switch (fn) {
    case NVMTL_CMP_NEVER:         return NV9097_SET_DEPTH_FUNC_V_OGL_NEVER;
    case NVMTL_CMP_LESS:          return NV9097_SET_DEPTH_FUNC_V_OGL_LESS;
    case NVMTL_CMP_EQUAL:         return NV9097_SET_DEPTH_FUNC_V_OGL_EQUAL;
    case NVMTL_CMP_LESS_EQUAL:    return NV9097_SET_DEPTH_FUNC_V_OGL_LEQUAL;
    case NVMTL_CMP_GREATER:       return NV9097_SET_DEPTH_FUNC_V_OGL_GREATER;
    case NVMTL_CMP_NOT_EQUAL:     return NV9097_SET_DEPTH_FUNC_V_OGL_NOTEQUAL;
    case NVMTL_CMP_GREATER_EQUAL: return NV9097_SET_DEPTH_FUNC_V_OGL_GEQUAL;
    case NVMTL_CMP_ALWAYS:
    default:                      return NV9097_SET_DEPTH_FUNC_V_OGL_ALWAYS;
    }
}

static uint32_t to_hw_stencil_op(NVMTLStencilOp op)
{
    switch (op) {
    case NVMTL_STENCIL_ZERO:       return NV9097_SET_STENCIL_OP_FAIL_V_OGL_ZERO;
    case NVMTL_STENCIL_REPLACE:    return NV9097_SET_STENCIL_OP_FAIL_V_OGL_REPLACE;
    case NVMTL_STENCIL_INCR_CLAMP: return NV9097_SET_STENCIL_OP_FAIL_V_OGL_INCRSAT;
    case NVMTL_STENCIL_DECR_CLAMP: return NV9097_SET_STENCIL_OP_FAIL_V_OGL_DECRSAT;
    case NVMTL_STENCIL_INVERT:     return NV9097_SET_STENCIL_OP_FAIL_V_OGL_INVERT;
    case NVMTL_STENCIL_INCR_WRAP:  return NV9097_SET_STENCIL_OP_FAIL_V_OGL_INCR;
    case NVMTL_STENCIL_DECR_WRAP:  return NV9097_SET_STENCIL_OP_FAIL_V_OGL_DECR;
    case NVMTL_STENCIL_KEEP:
    default:                       return NV9097_SET_STENCIL_OP_FAIL_V_OGL_KEEP;
    }
}

bool nvmtl_emit_depth_stencil_state(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    const NVMTLDepthStencilStateHW *ds,
    uint32_t front_ref,
    uint32_t back_ref,
    bool has_depth,
    bool has_stencil)
{
    (void)dev;
    if (!pb || !ds) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 32u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, SET_DEPTH_TEST, (ds->depth_test_enable && has_depth) ? ENABLE_TRUE : ENABLE_FALSE);
    P_IMMD(&p, NV9097, SET_DEPTH_WRITE, (ds->depth_write_enable && has_depth) ? ENABLE_TRUE : ENABLE_FALSE);
    P_IMMD(&p, NV9097, SET_DEPTH_FUNC, to_hw_depth_func(ds->depth_compare));

    bool st_en = (ds->stencil_enable && has_stencil);
    P_IMMD(&p, NV9097, SET_STENCIL_TEST, st_en ? ENABLE_TRUE : ENABLE_FALSE);
    if (st_en) {
        P_MTHD(&p, NV9097, SET_STENCIL_OP_FAIL);
        P_NV9097_SET_STENCIL_OP_FAIL(&p, to_hw_stencil_op(ds->front.stencil_fail));
        P_NV9097_SET_STENCIL_OP_ZFAIL(&p, to_hw_stencil_op(ds->front.depth_fail));
        P_NV9097_SET_STENCIL_OP_ZPASS(&p, to_hw_stencil_op(ds->front.depth_pass));
        P_NV9097_SET_STENCIL_FUNC(&p, to_hw_depth_func(ds->front.compare));

        P_MTHD(&p, NV9097, SET_BACK_STENCIL_OP_FAIL);
        P_NV9097_SET_BACK_STENCIL_OP_FAIL(&p, to_hw_stencil_op(ds->back.stencil_fail));
        P_NV9097_SET_BACK_STENCIL_OP_ZFAIL(&p, to_hw_stencil_op(ds->back.depth_fail));
        P_NV9097_SET_BACK_STENCIL_OP_ZPASS(&p, to_hw_stencil_op(ds->back.depth_pass));
        P_NV9097_SET_BACK_STENCIL_FUNC(&p, to_hw_depth_func(ds->back.compare));

        P_IMMD(&p, NV9097, SET_STENCIL_FUNC_MASK, ds->front.read_mask);
        P_IMMD(&p, NV9097, SET_BACK_STENCIL_FUNC_MASK, ds->back.read_mask);
        P_IMMD(&p, NV9097, SET_STENCIL_MASK, ds->front.write_mask);
        P_IMMD(&p, NV9097, SET_BACK_STENCIL_MASK, ds->back.write_mask);
        P_IMMD(&p, NV9097, SET_STENCIL_FUNC_REF, front_ref & 0xffu);
        P_IMMD(&p, NV9097, SET_BACK_STENCIL_FUNC_REF, back_ref & 0xffu);
    }

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_vertex_buffer(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint32_t stream,
    uint64_t gpu_va,
    uint64_t size_bytes,
    uint32_t stride,
    bool per_instance,
    uint32_t divisor)
{
    (void)dev;
    if (!pb || stream >= NVMTL_MAX_VERTEX_STREAMS) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 14u, &p)) {
        return false;
    }

    uint64_t limit_va = (size_bytes > 0u) ? (gpu_va + size_bytes - 1u) : gpu_va;

    P_IMMD(&p, NV9097, SET_VERTEX_STREAM_A_FORMAT(stream), {
        .stride = stride & 0xfffu,
        .enable = (gpu_va != 0u && size_bytes != 0u),
    });
    P_IMMD(&p, NV9097, SET_VERTEX_STREAM_INSTANCE_A(stream), per_instance);
    P_IMMD(&p, NV9097, SET_VERTEX_STREAM_A_FREQUENCY(stream), divisor ? divisor : 1u);

    P_MTHD(&p, NV9097, SET_VERTEX_STREAM_A_LOCATION_A(stream));
    P_NV9097_SET_VERTEX_STREAM_A_LOCATION_A(&p, stream, (uint32_t)(gpu_va >> 32));
    P_NV9097_SET_VERTEX_STREAM_A_LOCATION_B(&p, stream, (uint32_t)(gpu_va & 0xffffffffu));

    P_MTHD(&p, NV9097, SET_VERTEX_STREAM_LIMIT_A_A(stream));
    P_NV9097_SET_VERTEX_STREAM_LIMIT_A_A(&p, stream, (uint32_t)(limit_va >> 32));
    P_NV9097_SET_VERTEX_STREAM_LIMIT_A_B(&p, stream, (uint32_t)(limit_va & 0xffffffffu));

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_root_cbuf_graphics(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint64_t cbuf_gpu_va,
    const NVMTLRootCbuf *cbuf,
    uint32_t stage_mask)
{
    (void)dev;
    if (!pb || cbuf_gpu_va == 0u || !cbuf) {
        return false;
    }

    const uint32_t dwords = NV_ROOT_CBUF_TOTAL_SIZE / sizeof(uint32_t);
    struct nv_push p;
    if (!push_begin(pb, 24u + dwords, &p)) {
        return false;
    }

    P_MTHD(&p, NV9097, SET_CONSTANT_BUFFER_SELECTOR_A);
    P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_A(&p, NV_ROOT_CBUF_TOTAL_SIZE);
    P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_B(&p, (uint32_t)(cbuf_gpu_va >> 32));
    P_NV9097_SET_CONSTANT_BUFFER_SELECTOR_C(&p, (uint32_t)(cbuf_gpu_va & 0xffffffffu));

    P_1INC(&p, NV9097, LOAD_CONSTANT_BUFFER_OFFSET);
    P_NV9097_LOAD_CONSTANT_BUFFER_OFFSET(&p, 0u);
    P_INLINE_ARRAY(&p, (const uint32_t *)(const void *)cbuf, dwords);

    if (stage_mask & (NVMTL_STAGE_BIT_VERTEX | NVMTL_STAGE_BIT_OBJECT)) {
        P_IMMD(&p, NV9097, BIND_GROUP_CONSTANT_BUFFER(0), {
            .valid = VALID_TRUE,
            .shader_slot = NV_ROOT_CBUF_INDEX,
        });
    }
    if (stage_mask & NVMTL_STAGE_BIT_MESH) {
        P_IMMD(&p, NV9097, BIND_GROUP_CONSTANT_BUFFER(0), {
            .valid = VALID_TRUE,
            .shader_slot = NV_ROOT_CBUF_INDEX,
        });
        P_IMMD(&p, NV9097, BIND_GROUP_CONSTANT_BUFFER(2), {
            .valid = VALID_TRUE,
            .shader_slot = NV_ROOT_CBUF_INDEX,
        });
    }
    if (stage_mask & NVMTL_STAGE_BIT_FRAGMENT) {
        P_IMMD(&p, NV9097, BIND_GROUP_CONSTANT_BUFFER(4), {
            .valid = VALID_TRUE,
            .shader_slot = NV_ROOT_CBUF_INDEX,
        });
    }

    push_end(pb, &p);
    return true;
}

static uint32_t to_hw_topology(NVMTLPrimitiveType pt)
{
    switch (pt) {
    case NVMTL_PRIM_POINT:          return NV9097_SET_PRIMITIVE_TOPOLOGY_V_POINTLIST;
    case NVMTL_PRIM_LINE:           return NV9097_SET_PRIMITIVE_TOPOLOGY_V_LINELIST;
    case NVMTL_PRIM_LINE_STRIP:     return NV9097_SET_PRIMITIVE_TOPOLOGY_V_LINESTRIP;
    case NVMTL_PRIM_TRIANGLE_STRIP: return NV9097_SET_PRIMITIVE_TOPOLOGY_V_TRIANGLESTRIP;
    case NVMTL_PRIM_TRIANGLE:
    default:                        return NV9097_SET_PRIMITIVE_TOPOLOGY_V_TRIANGLELIST;
    }
}

bool nvmtl_emit_draw_primitives(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    NVMTLPrimitiveType prim_type,
    uint32_t vertex_start,
    uint32_t vertex_count,
    uint32_t instance_count,
    uint32_t base_instance)
{
    (void)dev;
    if (!pb || vertex_count == 0u || instance_count == 0u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 14u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, SET_PRIMITIVE_TOPOLOGY, to_hw_topology(prim_type));
    P_IMMD(&p, NV9097, SET_GLOBAL_BASE_VERTEX_INDEX, 0u);
    P_IMMD(&p, NV9097, SET_GLOBAL_BASE_INSTANCE_INDEX, base_instance);

    P_MTHD(&p, NVC597, SET_DRAW_CONTROL_A);
    P_NVC597_SET_DRAW_CONTROL_A(&p, {
        .primitive_id = PRIMITIVE_ID_FIRST,
        .instance_id = INSTANCE_ID_FIRST,
        .split_mode = SPLIT_MODE_NORMAL_BEGIN_NORMAL_END,
        .instance_iterate_enable = true,
    });
    P_NVC597_SET_DRAW_CONTROL_B(&p, instance_count);

    P_MTHD(&p, NVC597, DRAW_VERTEX_ARRAY_BEGIN_END_A);
    P_NVC597_DRAW_VERTEX_ARRAY_BEGIN_END_A(&p, vertex_start);
    P_NVC597_DRAW_VERTEX_ARRAY_BEGIN_END_B(&p, vertex_count);

    push_end(pb, &p);
    return true;
}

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
    uint32_t base_instance)
{
    (void)dev;
    if (!pb || index_buf_va == 0u || index_buf_size == 0u || index_count == 0u || instance_count == 0u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 22u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, SET_PRIMITIVE_TOPOLOGY, to_hw_topology(prim_type));
    P_IMMD(&p, NV9097, SET_GLOBAL_BASE_VERTEX_INDEX, (uint32_t)base_vertex);
    P_IMMD(&p, NV9097, SET_GLOBAL_BASE_INSTANCE_INDEX, base_instance);

    P_MTHD(&p, NV9097, SET_INDEX_BUFFER_A);
    P_NV9097_SET_INDEX_BUFFER_A(&p, (uint32_t)(index_buf_va >> 32));
    P_NV9097_SET_INDEX_BUFFER_B(&p, (uint32_t)(index_buf_va & 0xffffffffu));

    P_MTHD(&p, NVC597, SET_INDEX_BUFFER_SIZE_A);
    P_NVC597_SET_INDEX_BUFFER_SIZE_A(&p, (uint32_t)(index_buf_size >> 32));
    P_NVC597_SET_INDEX_BUFFER_SIZE_B(&p, (uint32_t)(index_buf_size & 0xffffffffu));

    uint32_t hw_idx_size = (index_type == NVMTL_INDEX_UINT16)
        ? NV9097_SET_INDEX_BUFFER_E_INDEX_SIZE_TWO_BYTES
        : NV9097_SET_INDEX_BUFFER_E_INDEX_SIZE_FOUR_BYTES;
    P_IMMD(&p, NV9097, SET_INDEX_BUFFER_E, hw_idx_size);

    P_MTHD(&p, NVC597, SET_DRAW_CONTROL_A);
    P_NVC597_SET_DRAW_CONTROL_A(&p, {
        .primitive_id = PRIMITIVE_ID_FIRST,
        .instance_id = INSTANCE_ID_FIRST,
        .split_mode = SPLIT_MODE_NORMAL_BEGIN_NORMAL_END,
        .instance_iterate_enable = true,
    });
    P_NVC597_SET_DRAW_CONTROL_B(&p, instance_count);
    P_NVC597_DRAW_INDEX_BUFFER_BEGIN_END_A(&p, 0u);
    P_NVC597_DRAW_INDEX_BUFFER_BEGIN_END_B(&p, index_count);

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_draw_mesh(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint32_t groups_x,
    uint32_t groups_y,
    uint32_t groups_z)
{
    (void)dev;
    if (!pb || groups_x == 0u || groups_y == 0u || groups_z == 0u) {
        return false;
    }

    uint64_t total_tasks = (uint64_t)groups_x * (uint64_t)groups_y * (uint64_t)groups_z;
    if (total_tasks > 0xffffffffull) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 10u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, SET_VERTEX_ID_BASE, 0u);
    P_IMMD(&p, NVC597, SET_DRAW_CONTROL_A, {
        .primitive_id = PRIMITIVE_ID_FIRST,
        .instance_id = INSTANCE_ID_FIRST,
        .split_mode = SPLIT_MODE_NORMAL_BEGIN_NORMAL_END,
        .instance_iterate_enable = false,
        .ignore_global_base_vertex_index = true,
        .ignore_global_base_instance_index = true,
    });
    P_MTHD(&p, NVC597, DRAW_VERTEX_ARRAY_BEGIN_END_A);
    P_NVC597_DRAW_VERTEX_ARRAY_BEGIN_END_A(&p, 0u);
    P_NVC597_DRAW_VERTEX_ARRAY_BEGIN_END_B(&p, (uint32_t)total_tasks);

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_compute_dispatch(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint64_t qmd_gpu_va)
{
    if (!dev || !pb || qmd_gpu_va == 0u || (qmd_gpu_va & 0xffu) != 0u) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 12u, &p)) {
        return false;
    }

    P_IMMD(&p, NVB1C0, INVALIDATE_SKED_CACHES, 0u);
    P_IMMD(&p, NVA0C0, INVALIDATE_SAMPLER_CACHE_NO_WFI, { .lines = LINES_ALL });
    P_IMMD(&p, NVA0C0, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, { .lines = LINES_ALL });

    P_MTHD(&p, NVA0C0, SEND_PCAS_A);
    P_NVA0C0_SEND_PCAS_A(&p, (uint32_t)(qmd_gpu_va >> 8));

    if (dev->cls_compute <= NVMTL_CLS_TURING_COMP) {
        P_IMMD(&p, NVA0C0, SEND_SIGNALING_PCAS_B, {
            .invalidate = INVALIDATE_TRUE,
            .schedule = SCHEDULE_TRUE,
        });
    } else {
        P_IMMD(&p, NVC6C0, SEND_SIGNALING_PCAS2_B, PCAS_ACTION_INVALIDATE_COPY_SCHEDULE);
    }

    push_end(pb, &p);
    return true;
}

bool nvmtl_emit_copy_buffer(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint64_t src_va,
    uint64_t dst_va,
    uint64_t size_bytes)
{
    (void)dev;
    if (!pb || src_va == 0u || dst_va == 0u) {
        return false;
    }

    while (size_bytes > 0u) {
        uint32_t chunk = (size_bytes > (1u << 17)) ? (1u << 17) : (uint32_t)size_bytes;
        struct nv_push p;
        if (!push_begin(pb, 12u, &p)) {
            return false;
        }

        P_MTHD(&p, NVC1B5, OFFSET_IN_UPPER);
        P_NVC1B5_OFFSET_IN_UPPER(&p, (uint32_t)(src_va >> 32));
        P_NVC1B5_OFFSET_IN_LOWER(&p, (uint32_t)(src_va & 0xffffffffu));
        P_NVC1B5_OFFSET_OUT_UPPER(&p, (uint32_t)(dst_va >> 32));
        P_NVC1B5_OFFSET_OUT_LOWER(&p, (uint32_t)(dst_va & 0xffffffffu));

        P_MTHD(&p, NV90B5, LINE_LENGTH_IN);
        P_NV90B5_LINE_LENGTH_IN(&p, chunk);
        P_NV90B5_LINE_COUNT(&p, 1u);

        P_IMMD(&p, NV90B5, LAUNCH_DMA, {
            .data_transfer_type = DATA_TRANSFER_TYPE_PIPELINED,
            .multi_line_enable = MULTI_LINE_ENABLE_TRUE,
            .flush_enable = FLUSH_ENABLE_TRUE,
            .src_memory_layout = SRC_MEMORY_LAYOUT_PITCH,
            .dst_memory_layout = DST_MEMORY_LAYOUT_PITCH,
        });

        push_end(pb, &p);
        src_va += chunk;
        dst_va += chunk;
        size_bytes -= chunk;
    }

    return true;
}

bool nvmtl_emit_fill_buffer(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    uint64_t dst_va,
    uint64_t size_bytes,
    uint8_t value)
{
    (void)dev;
    if (!pb || dst_va == 0u) {
        return false;
    }

    uint32_t fill32 = (uint32_t)value * 0x01010101u;
    while (size_bytes > 0u) {
        uint32_t chunk = (size_bytes > (1u << 17)) ? (1u << 17) : (uint32_t)size_bytes;
        struct nv_push p;
        if (!push_begin(pb, 16u, &p)) {
            return false;
        }

        P_MTHD(&p, NV90B5, SET_REMAP_CONST_A);
        P_NV90B5_SET_REMAP_CONST_A(&p, fill32);
        P_NV90B5_SET_REMAP_CONST_B(&p, fill32);
        P_NV90B5_SET_REMAP_COMPONENTS(&p, {
            .dst_x = DST_X_CONST_A,
            .dst_y = DST_Y_NO_WRITE,
            .dst_z = DST_Z_NO_WRITE,
            .dst_w = DST_W_NO_WRITE,
            .component_size = COMPONENT_SIZE_ONE,
            .num_src_components = NUM_SRC_COMPONENTS_ONE,
            .num_dst_components = NUM_DST_COMPONENTS_ONE,
        });

        P_MTHD(&p, NVC1B5, OFFSET_OUT_UPPER);
        P_NVC1B5_OFFSET_OUT_UPPER(&p, (uint32_t)(dst_va >> 32));
        P_NVC1B5_OFFSET_OUT_LOWER(&p, (uint32_t)(dst_va & 0xffffffffu));

        P_MTHD(&p, NV90B5, LINE_LENGTH_IN);
        P_NV90B5_LINE_LENGTH_IN(&p, chunk);
        P_NV90B5_LINE_COUNT(&p, 1u);

        P_IMMD(&p, NV90B5, LAUNCH_DMA, {
            .data_transfer_type = DATA_TRANSFER_TYPE_PIPELINED,
            .multi_line_enable = MULTI_LINE_ENABLE_TRUE,
            .flush_enable = FLUSH_ENABLE_TRUE,
            .src_memory_layout = SRC_MEMORY_LAYOUT_PITCH,
            .dst_memory_layout = DST_MEMORY_LAYOUT_PITCH,
            .remap_enable = REMAP_ENABLE_TRUE,
        });

        push_end(pb, &p);
        dst_va += chunk;
        size_bytes -= chunk;
    }

    return true;
}

static uint32_t to_blackwell_gob_kind(uint8_t gob_type)
{
    switch ((enum nil_gob_type)gob_type) {
    case NIL_GOB_TYPE_BLACKWELL8_BIT:  return NVCAB5_SET_SRC_BLOCK_SIZE_KIND_BPP_BL_8;
    case NIL_GOB_TYPE_BLACKWELL16_BIT: return NVCAB5_SET_SRC_BLOCK_SIZE_KIND_BPP_BL_16;
    case NIL_GOB_TYPE_BLACKWELL_Z24:   return NVCAB5_SET_SRC_BLOCK_SIZE_KIND_BPP_BL_24;
    case NIL_GOB_TYPE_TURING_COLOR2_D:
    default:                           return NVCAB5_SET_SRC_BLOCK_SIZE_KIND_BPP_BL_32;
    }
}

bool nvmtl_emit_copy_texture(
    const NVMTLDeviceInfo *dev,
    NVMTLPushBuf *pb,
    const NVMTLCopySurface *src,
    const NVMTLCopySurface *dst,
    uint32_t width_px,
    uint32_t height_px,
    uint32_t depth_or_layers)
{
    if (!dev || !pb || !src || !dst || width_px == 0u || height_px == 0u || depth_or_layers == 0u) {
        return false;
    }

    const struct nil_image *src_img = (!src->is_buffer && src->layout) ? get_nil_image(src->layout) : NULL;
    const struct nil_image *dst_img = (!dst->is_buffer && dst->layout) ? get_nil_image(dst->layout) : NULL;

    uint32_t bpp = src->bpp;
    if (bpp == 0u && src_img) bpp = util_format_get_blocksize(src_img->format.p_format);
    if (bpp == 0u && dst_img) bpp = util_format_get_blocksize(dst_img->format.p_format);
    if (bpp == 0u) bpp = dst->bpp;
    if (bpp == 0u) {
        return false;
    }

    uint32_t src_mip = (src_img && src->mip_level < src_img->num_levels) ? src->mip_level : 0u;
    uint32_t dst_mip = (dst_img && dst->mip_level < dst_img->num_levels) ? dst->mip_level : 0u;

    uint32_t src_bw = 1u;
    uint32_t src_bh = 1u;
    if (src_img) {
        src_bw = util_format_get_blockwidth(src_img->format.p_format);
        src_bh = util_format_get_blockheight(src_img->format.p_format);
    } else if (dst_img) {
        src_bw = util_format_get_blockwidth(dst_img->format.p_format);
        src_bh = util_format_get_blockheight(dst_img->format.p_format);
    }

    uint32_t copy_w_el = (width_px + src_bw - 1u) / src_bw;
    uint32_t copy_h_el = (height_px + src_bh - 1u) / src_bh;
    uint32_t line_bytes = copy_w_el * bpp;

    for (uint32_t z = 0u; z < depth_or_layers; ++z) {
        struct nv_push p;
        if (!push_begin(pb, 40u, &p)) {
            return false;
        }

        uint64_t src_addr = src->gpu_va;
        uint32_t src_pitch = src->row_stride_bytes;
        bool src_tiled = false;
        struct nil_tiling src_tiling;
        memset(&src_tiling, 0, sizeof(src_tiling));
        struct nil_Extent4D_Elements src_ext_el = { copy_w_el, copy_h_el, 1u, 1u };
        uint32_t src_ox = src->x / src_bw;
        uint32_t src_oy = src->y / src_bh;

        if (src_img) {
            const struct nil_image_level *lvl = &src_img->levels[src_mip];
            src_addr += lvl->offset_B;
            if (src_img->dim != NIL_IMAGE_DIM_3D) {
                src_addr += (uint64_t)(src->slice + z) * src_img->array_stride_B;
            }
            src_pitch = lvl->row_stride_B;
            src_tiling = lvl->tiling;
            src_tiled = (lvl->tiling.gob_type != NIL_GOB_TYPE_LINEAR);
            struct nil_Extent4D_Pixels ext_px = nil_image_level_extent_px(src_img, src_mip);
            src_ext_el = nil_extent4d_px_to_el(ext_px, src_img->format, src_img->sample_layout);
            if (!src_tiled) {
                src_addr += (uint64_t)src_ox * bpp + (uint64_t)src_oy * src_pitch;
            }
        } else {
            src_addr += (uint64_t)z * src->image_stride_bytes;
        }

        uint64_t dst_addr = dst->gpu_va;
        uint32_t dst_pitch = dst->row_stride_bytes;
        bool dst_tiled = false;
        struct nil_tiling dst_tiling;
        memset(&dst_tiling, 0, sizeof(dst_tiling));
        struct nil_Extent4D_Elements dst_ext_el = { copy_w_el, copy_h_el, 1u, 1u };
        uint32_t dst_ox = dst->x / src_bw;
        uint32_t dst_oy = dst->y / src_bh;

        if (dst_img) {
            const struct nil_image_level *lvl = &dst_img->levels[dst_mip];
            dst_addr += lvl->offset_B;
            if (dst_img->dim != NIL_IMAGE_DIM_3D) {
                dst_addr += (uint64_t)(dst->slice + z) * dst_img->array_stride_B;
            }
            dst_pitch = lvl->row_stride_B;
            dst_tiling = lvl->tiling;
            dst_tiled = (lvl->tiling.gob_type != NIL_GOB_TYPE_LINEAR);
            struct nil_Extent4D_Pixels ext_px = nil_image_level_extent_px(dst_img, dst_mip);
            dst_ext_el = nil_extent4d_px_to_el(ext_px, dst_img->format, dst_img->sample_layout);
            if (!dst_tiled) {
                dst_addr += (uint64_t)dst_ox * bpp + (uint64_t)dst_oy * dst_pitch;
            }
        } else {
            dst_addr += (uint64_t)z * dst->image_stride_bytes;
        }

        P_MTHD(&p, NVC1B5, OFFSET_IN_UPPER);
        P_NVC1B5_OFFSET_IN_UPPER(&p, (uint32_t)(src_addr >> 32));
        P_NVC1B5_OFFSET_IN_LOWER(&p, (uint32_t)(src_addr & 0xffffffffu));
        P_NVC1B5_OFFSET_OUT_UPPER(&p, (uint32_t)(dst_addr >> 32));
        P_NVC1B5_OFFSET_OUT_LOWER(&p, (uint32_t)(dst_addr & 0xffffffffu));
        P_NV90B5_PITCH_IN(&p, src_pitch);
        P_NV90B5_PITCH_OUT(&p, dst_pitch);
        P_NV90B5_LINE_LENGTH_IN(&p, line_bytes);
        P_NV90B5_LINE_COUNT(&p, copy_h_el);

        if (src_tiled) {
            P_MTHD(&p, NV90B5, SET_SRC_BLOCK_SIZE);
            if (dev->cls_copy >= NVMTL_CLS_BLACKWELL_COPY) {
                P_NVCAB5_SET_SRC_BLOCK_SIZE(&p, {
                    .width = 0u,
                    .height = src_tiling.y_log2,
                    .depth = src_tiling.z_log2,
                    .gob_height = GOB_HEIGHT_GOB_HEIGHT_FERMI_8,
                    .kind_bpp = to_blackwell_gob_kind(src_tiling.gob_type),
                });
            } else {
                P_NV90B5_SET_SRC_BLOCK_SIZE(&p, {
                    .width = 0u,
                    .height = src_tiling.y_log2,
                    .depth = src_tiling.z_log2,
                    .gob_height = GOB_HEIGHT_GOB_HEIGHT_FERMI_8,
                });
            }
            P_NV90B5_SET_SRC_WIDTH(&p, src_pitch);
            P_NV90B5_SET_SRC_HEIGHT(&p, src_ext_el.height);
            P_NV90B5_SET_SRC_DEPTH(&p, src_ext_el.depth);
            P_NV90B5_SET_SRC_LAYER(&p, (src_img && src_img->dim == NIL_IMAGE_DIM_3D) ? (src->z + z) : 0u);

            P_MTHD(&p, NVC1B5, SRC_ORIGIN_X);
            P_NVC1B5_SRC_ORIGIN_X(&p, src_ox * bpp);
            P_NVC1B5_SRC_ORIGIN_Y(&p, src_oy);
        }

        if (dst_tiled) {
            P_MTHD(&p, NV90B5, SET_DST_BLOCK_SIZE);
            if (dev->cls_copy >= NVMTL_CLS_BLACKWELL_COPY) {
                P_NVCAB5_SET_DST_BLOCK_SIZE(&p, {
                    .width = 0u,
                    .height = dst_tiling.y_log2,
                    .depth = dst_tiling.z_log2,
                    .gob_height = GOB_HEIGHT_GOB_HEIGHT_FERMI_8,
                    .kind_bpp = to_blackwell_gob_kind(dst_tiling.gob_type),
                });
            } else {
                P_NV90B5_SET_DST_BLOCK_SIZE(&p, {
                    .width = 0u,
                    .height = dst_tiling.y_log2,
                    .depth = dst_tiling.z_log2,
                    .gob_height = GOB_HEIGHT_GOB_HEIGHT_FERMI_8,
                });
            }
            P_NV90B5_SET_DST_WIDTH(&p, dst_pitch);
            P_NV90B5_SET_DST_HEIGHT(&p, dst_ext_el.height);
            P_NV90B5_SET_DST_DEPTH(&p, dst_ext_el.depth);
            P_NV90B5_SET_DST_LAYER(&p, (dst_img && dst_img->dim == NIL_IMAGE_DIM_3D) ? (dst->z + z) : 0u);

            P_MTHD(&p, NVC1B5, DST_ORIGIN_X);
            P_NVC1B5_DST_ORIGIN_X(&p, dst_ox * bpp);
            P_NVC1B5_DST_ORIGIN_Y(&p, dst_oy);
        }

        P_IMMD(&p, NV90B5, LAUNCH_DMA, {
            .data_transfer_type = DATA_TRANSFER_TYPE_PIPELINED,
            .multi_line_enable = MULTI_LINE_ENABLE_TRUE,
            .flush_enable = FLUSH_ENABLE_TRUE,
            .src_memory_layout = src_tiled
                ? NV90B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_BLOCKLINEAR
                : NV90B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH,
            .dst_memory_layout = dst_tiled
                ? NV90B5_LAUNCH_DMA_DST_MEMORY_LAYOUT_BLOCKLINEAR
                : NV90B5_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH,
            .remap_enable = REMAP_ENABLE_FALSE,
        });

        push_end(pb, &p);
    }

    return true;
}

bool nvmtl_emit_barrier(const NVMTLDeviceInfo *dev, NVMTLPushBuf *pb)
{
    (void)dev;
    if (!pb) {
        return false;
    }

    struct nv_push p;
    if (!push_begin(pb, 12u, &p)) {
        return false;
    }

    P_IMMD(&p, NV9097, WAIT_FOR_IDLE, 0u);
    P_IMMD(&p, NV9097, INVALIDATE_SHADER_CACHES, {
        .instruction = INSTRUCTION_TRUE,
        .data = DATA_TRUE,
        .constant = CONSTANT_TRUE,
        .flush_data = FLUSH_DATA_TRUE,
    });
    P_IMMD(&p, NV9097, INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI, {
        .lines = LINES_ALL,
    });
    P_IMMD(&p, NV9097, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, {
        .lines = LINES_ALL,
    });
    P_IMMD(&p, NV9097, INVALIDATE_SAMPLER_CACHE_NO_WFI, {
        .lines = LINES_ALL,
    });

    push_end(pb, &p);
    return true;
}

size_t nvmtl_encode_gpfifo_kernel_cmd(
    void *dst,
    size_t dst_cap,
    const NVMTLGpfifoWireEntry *entries,
    uint32_t entry_count)
{
    if (!entries || entry_count == 0u) {
        return 0u;
    }
    /* Header (8B) + entryCount/reserved (8B) + N * 16B entries. */
    size_t total = 16u + (size_t)entry_count * sizeof(NVMTLGpfifoWireEntry);
    if (!dst || dst_cap < total) {
        return 0u;
    }

    uint8_t *out = (uint8_t *)dst;
    NVMTLKernelCmdHeader hdr = {
        NVMTL_KERNEL_CMD_GPFIFO_SUBMIT,
        (uint32_t)total,
    };
    uint32_t counts[2] = { entry_count, 0u };
    memcpy(out, &hdr, sizeof(hdr));
    memcpy(out + 8u, counts, sizeof(counts));
    memcpy(out + 16u, entries, (size_t)entry_count * sizeof(NVMTLGpfifoWireEntry));
    return total;
}

size_t nvmtl_encode_stamp_kernel_cmd(
    void *dst,
    size_t dst_cap,
    int32_t stamp_index,
    uint32_t stamp_value)
{
    const size_t total = 16u;
    if (!dst || dst_cap < total) {
        return 0u;
    }

    uint8_t *out = (uint8_t *)dst;
    NVMTLKernelCmdHeader hdr = {
        NVMTL_KERNEL_CMD_STAMP_RELEASE,
        (uint32_t)total,
    };
    memcpy(out, &hdr, sizeof(hdr));
    memcpy(out + 8u, &stamp_index, sizeof(stamp_index));
    memcpy(out + 12u, &stamp_value, sizeof(stamp_value));
    return total;
}
