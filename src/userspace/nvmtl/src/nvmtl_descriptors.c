//
// nvmtl_descriptors.c
// NVMTLDriver
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvmtl/nvmtl_hw.h"

#include <stddef.h>
#include <string.h>

#include "cl9097tex.h"
#include "cla097tex.h"
#include "clb197tex.h"
#include "drf.h"
#include "nv_device_info.h"
#include "nil.h"
#include "util/bitpack_helpers.h"
#include "util/format/u_format.h"
#include "util/format_srgb.h"

_Static_assert(sizeof(struct nv_device_info) <= sizeof(((NVMTLDeviceInfo *)0)->nv_dev_raw),
               "nv_dev_raw buffer too small for nv_device_info");
_Static_assert(sizeof(struct nil_image) <= sizeof(((NVMTLTextureLayout *)0)->nil_image_raw),
               "nil_image_raw buffer too small for nil_image");

_Static_assert(offsetof(NVMTLRootCbuf, buffers) == NV_ROOT_CBUF_BUFFERS_OFFSET,
               "root cbuf buffers offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, buffer_sizes) == NV_ROOT_CBUF_BUFFER_SIZES_OFFSET,
               "root cbuf buffer_sizes offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, textures) == NV_ROOT_CBUF_TEXTURES_OFFSET,
               "root cbuf textures offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, samplers) == NV_ROOT_CBUF_SAMPLERS_OFFSET,
               "root cbuf samplers offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, tg_offsets) == NV_ROOT_CBUF_TG_OFFSETS_OFFSET,
               "root cbuf tg_offsets offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, grid_threads) == NV_ROOT_CBUF_GRID_THREADS_OFFSET,
               "root cbuf grid_threads offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, grid_groups) == NV_ROOT_CBUF_GRID_GROUPS_OFFSET,
               "root cbuf grid_groups offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, tg_threads) == NV_ROOT_CBUF_TG_THREADS_OFFSET,
               "root cbuf tg_threads offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, base_draw) == NV_ROOT_CBUF_BASE_DRAW_OFFSET,
               "root cbuf base_draw offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, sample_locs) == NV_ROOT_CBUF_SAMPLE_LOCS_OFFSET,
               "root cbuf sample_locs offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, sample_masks) == NV_ROOT_CBUF_SAMPLE_MASKS_OFFSET,
               "root cbuf sample_masks offset mismatch");
_Static_assert(offsetof(NVMTLRootCbuf, printf_buf) == NV_ROOT_CBUF_PRINTF_BUF_OFFSET,
               "root cbuf printf_buf offset mismatch");
_Static_assert(sizeof(NVMTLRootCbuf) == NV_ROOT_CBUF_TOTAL_SIZE,
               "root cbuf total size mismatch");

static inline const struct nv_device_info *get_nv_dev(const NVMTLDeviceInfo *dev)
{
    return (const struct nv_device_info *)(const void *)dev->nv_dev_raw;
}

static inline const struct nil_image *get_nil_image(const NVMTLTextureLayout *layout)
{
    return (const struct nil_image *)(const void *)layout->nil_image_raw;
}

bool nvmtl_device_info_init(
    uint8_t sm,
    uint16_t cls_gpfifo,
    uint16_t cls_eng3d,
    uint16_t cls_compute,
    uint16_t cls_copy,
    uint64_t vram_bytes,
    const char *chip_name,
    NVMTLDeviceInfo *out)
{
    if (!out) {
        return false;
    }
    memset(out, 0, sizeof(*out));

    struct nv_device_info dev;
    memset(&dev, 0, sizeof(dev));
    dev.sm = sm;
    dev.type = NV_DEVICE_TYPE_DIS;
    dev.mp_per_tpc = 2;
    dev.cls_eng2d = 0x902du;
    dev.cls_m2mf = 0x9039u;
    dev.vram_size_B = vram_bytes;

    uint32_t qmd_size = 256u;
    if (sm >= 120u) {
        static const uint16_t kSmem[6] = {0, 8, 16, 32, 64, 100};
        dev.chipset = 0x1b2u;
        dev.max_warps_per_mp = 48;
        dev.max_blocks_per_mp = 24;
        dev.cls_gpfifo = cls_gpfifo ? cls_gpfifo : 0xc96fu;
        dev.cls_eng3d = cls_eng3d ? cls_eng3d : 0xce97u;
        dev.cls_compute = cls_compute ? cls_compute : 0xcec0u;
        dev.cls_copy = cls_copy ? cls_copy : 0xcab5u;
        memcpy(dev.sm_smem_sizes_kB, kSmem, sizeof(kSmem));
        dev.sm_smem_size_count = 6;
        dev.max_smem_per_wg_kB = 100;
        qmd_size = 384u;
    } else if (sm >= 89u) {
        static const uint16_t kSmem[6] = {0, 8, 16, 32, 64, 100};
        dev.chipset = 0x192u;
        dev.max_warps_per_mp = 48;
        dev.max_blocks_per_mp = 24;
        dev.cls_gpfifo = cls_gpfifo ? cls_gpfifo : 0xc86fu;
        dev.cls_eng3d = cls_eng3d ? cls_eng3d : 0xc997u;
        dev.cls_compute = cls_compute ? cls_compute : 0xc9c0u;
        dev.cls_copy = cls_copy ? cls_copy : 0xc9b5u;
        memcpy(dev.sm_smem_sizes_kB, kSmem, sizeof(kSmem));
        dev.sm_smem_size_count = 6;
        dev.max_smem_per_wg_kB = 100;
    } else if (sm >= 80u) {
        static const uint16_t kSmem[6] = {0, 8, 16, 32, 64, 100};
        dev.chipset = 0x172u;
        dev.max_warps_per_mp = 48;
        dev.max_blocks_per_mp = 16;
        dev.cls_gpfifo = cls_gpfifo ? cls_gpfifo : 0xc56fu;
        dev.cls_eng3d = cls_eng3d ? cls_eng3d : 0xc797u;
        dev.cls_compute = cls_compute ? cls_compute : 0xc7c0u;
        dev.cls_copy = cls_copy ? cls_copy : 0xc7b5u;
        memcpy(dev.sm_smem_sizes_kB, kSmem, sizeof(kSmem));
        dev.sm_smem_size_count = 6;
        dev.max_smem_per_wg_kB = 100;
    } else if (sm >= 75u) {
        dev.chipset = 0x162u;
        dev.max_warps_per_mp = 32;
        dev.max_blocks_per_mp = 16;
        dev.cls_gpfifo = cls_gpfifo ? cls_gpfifo : 0xc46fu;
        dev.cls_eng3d = cls_eng3d ? cls_eng3d : 0xc597u;
        dev.cls_compute = cls_compute ? cls_compute : 0xc5c0u;
        dev.cls_copy = cls_copy ? cls_copy : 0xc5b5u;
        dev.sm_smem_sizes_kB[0] = 32;
        dev.sm_smem_sizes_kB[1] = 64;
        dev.sm_smem_size_count = 2;
        dev.max_smem_per_wg_kB = 64;
    } else {
        return false;
    }

    if (chip_name && chip_name[0]) {
        strncpy(out->chip_name, chip_name, sizeof(out->chip_name) - 1u);
        strncpy(dev.device_name, chip_name, sizeof(dev.device_name) - 1u);
    } else {
        strncpy(out->chip_name, "NVIDIA GPU", sizeof(out->chip_name) - 1u);
    }

    out->sm = sm;
    out->cls_gpfifo = dev.cls_gpfifo;
    out->cls_eng3d = dev.cls_eng3d;
    out->cls_compute = dev.cls_compute;
    out->cls_copy = dev.cls_copy;
    out->cls_eng2d = dev.cls_eng2d;
    out->cls_m2mf = dev.cls_m2mf;
    out->qmd_size = qmd_size;
    out->vram_bytes = vram_bytes;
    memcpy(out->nv_dev_raw, &dev, sizeof(dev));
    return true;
}

static enum pipe_swizzle to_pipe_swizzle(NVMTLSwizzle sw, enum pipe_swizzle identity)
{
    switch (sw) {
    case NVMTL_SWIZZLE_ZERO: return PIPE_SWIZZLE_0;
    case NVMTL_SWIZZLE_ONE:  return PIPE_SWIZZLE_1;
    case NVMTL_SWIZZLE_R:    return PIPE_SWIZZLE_X;
    case NVMTL_SWIZZLE_G:    return PIPE_SWIZZLE_Y;
    case NVMTL_SWIZZLE_B:    return PIPE_SWIZZLE_Z;
    case NVMTL_SWIZZLE_A:    return PIPE_SWIZZLE_W;
    default:                 return identity;
    }
}

static nil_view_type to_nil_view_type(NVMTLTextureViewType vt)
{
    switch (vt) {
    case NVMTL_VIEW_1D:         return NIL_VIEW_TYPE_1D;
    case NVMTL_VIEW_2D:         return NIL_VIEW_TYPE_2D;
    case NVMTL_VIEW_3D:         return NIL_VIEW_TYPE_3D;
    case NVMTL_VIEW_3D_SLICED:  return NIL_VIEW_TYPE_3D_SLICED;
    case NVMTL_VIEW_CUBE:       return NIL_VIEW_TYPE_CUBE;
    case NVMTL_VIEW_1D_ARRAY:   return NIL_VIEW_TYPE_1D_ARRAY;
    case NVMTL_VIEW_2D_ARRAY:   return NIL_VIEW_TYPE_2D_ARRAY;
    case NVMTL_VIEW_CUBE_ARRAY: return NIL_VIEW_TYPE_CUBE_ARRAY;
    default:                    return NIL_VIEW_TYPE_2D;
    }
}

static bool format_supported_by_nil(const struct nv_device_info *dev, enum pipe_format pf)
{
    return nil_format_supports_texturing(dev, pf) ||
           nil_format_supports_color_targets(dev, pf) ||
           nil_format_supports_depth_stencil(dev, pf) ||
           nil_format_supports_buffer(dev, pf);
}

bool nvmtl_texture_layout_init(
    const NVMTLDeviceInfo *dev,
    const NVMTLTextureDesc *desc,
    NVMTLTextureLayout *out)
{
    if (!dev || !desc || !out || desc->width == 0u || desc->mip_levels == 0u ||
        desc->mip_levels > NVMTL_MAX_MIP_LEVELS) {
        return false;
    }

    NVMTLFormatInfo fi;
    if (!nvmtl_format_lookup(desc->mtl_pixel_format, &fi)) {
        return false;
    }

    const struct nv_device_info *nvdev = get_nv_dev(dev);
    enum pipe_format pf = (enum pipe_format)fi.pipe_format;
    if (!format_supported_by_nil(nvdev, pf)) {
        return false;
    }

    memset(out, 0, sizeof(*out));

    struct nil_image_init_info info;
    memset(&info, 0, sizeof(info));
    info.dim = (nil_image_dim)desc->dim;
    info.format = nil_format(pf);
    info.extent_px.width = desc->width;
    info.extent_px.height = desc->height ? desc->height : 1u;
    info.extent_px.depth = desc->depth ? desc->depth : 1u;
    info.extent_px.array_len = desc->array_len ? desc->array_len : 1u;
    info.levels = desc->mip_levels;
    info.samples = desc->sample_count ? desc->sample_count : 1u;
    info.modifier = desc->linear ? nil_DRM_FORMAT_MOD_LINEAR : nil_DRM_FORMAT_MOD_INVALID;
    info.usage = desc->linear ? NIL_IMAGE_USAGE_LINEAR_BIT : 0u;
    info.explicit_row_stride_B = desc->explicit_row_stride_bytes;

    struct nil_image img;
    memset(&img, 0, sizeof(img));
    nil_image_error err = nil_image_init(get_nv_dev(dev), &img, &info);
    if (err != NIL_IMAGE_ERROR_SUCCESS) {
        return false;
    }

    out->mtl_pixel_format = desc->mtl_pixel_format;
    out->pipe_format = fi.pipe_format;
    out->dim = desc->dim;
    out->width = info.extent_px.width;
    out->height = info.extent_px.height;
    out->depth = info.extent_px.depth;
    out->array_len = info.extent_px.array_len;
    out->mip_levels = img.num_levels;
    out->sample_count = info.samples;
    out->is_linear = (img.levels[0].tiling.gob_type == NIL_GOB_TYPE_LINEAR);
    out->size_bytes = img.size_B;
    out->array_stride_bytes = img.array_stride_B;
    out->align_bytes = img.align_B;
    out->tile_mode = img.tile_mode;
    out->pte_kind = img.pte_kind;
    out->sample_layout = img.sample_layout;

    for (uint32_t i = 0; i < img.num_levels && i < NVMTL_MAX_MIP_LEVELS; ++i) {
        out->levels[i].offset_bytes = img.levels[i].offset_B;
        out->levels[i].row_stride_bytes = img.levels[i].row_stride_B;
        out->levels[i].gob_type = img.levels[i].tiling.gob_type;
        out->levels[i].x_log2 = img.levels[i].tiling.x_log2;
        out->levels[i].y_log2 = img.levels[i].tiling.y_log2;
        out->levels[i].z_log2 = img.levels[i].tiling.z_log2;
    }

    memcpy(out->nil_image_raw, &img, sizeof(img));
    return true;
}

bool nvmtl_texture_pack_tic(
    const NVMTLDeviceInfo *dev,
    const NVMTLTextureLayout *layout,
    const NVMTLTextureViewDesc *view,
    uint64_t gpu_va,
    NVMTLTicDesc *out)
{
    if (!dev || !layout || !view || !out) {
        return false;
    }

    NVMTLFormatInfo fi;
    if (!nvmtl_format_lookup(view->mtl_pixel_format ? view->mtl_pixel_format : layout->mtl_pixel_format, &fi)) {
        return false;
    }

    const struct nv_device_info *nvdev = get_nv_dev(dev);
    enum pipe_format pf = (enum pipe_format)fi.pipe_format;
    if (!format_supported_by_nil(nvdev, pf)) {
        return false;
    }

    struct nil_view nv;
    memset(&nv, 0, sizeof(nv));
    nv.view_type = to_nil_view_type(view->view_type);
    nv.access = view->storage_access ? NIL_VIEW_ACCESS_STORAGE : NIL_VIEW_ACCESS_TEXTURE;
    nv.format = nil_format(pf);
    nv.base_level = view->base_level;
    nv.num_levels = view->num_levels ? view->num_levels : (layout->mip_levels - view->base_level);
    nv.base_array_layer = view->base_array_layer;
    nv.array_len = view->array_len ? view->array_len : 1u;
    nv.swizzle[0] = to_pipe_swizzle(view->swizzle[0], PIPE_SWIZZLE_X);
    nv.swizzle[1] = to_pipe_swizzle(view->swizzle[1], PIPE_SWIZZLE_Y);
    nv.swizzle[2] = to_pipe_swizzle(view->swizzle[2], PIPE_SWIZZLE_Z);
    nv.swizzle[3] = to_pipe_swizzle(view->swizzle[3], PIPE_SWIZZLE_W);
    nv.min_lod_clamp = view->min_lod_clamp;

    struct nil_descriptor desc = nil_image_view_descriptor(
        get_nv_dev(dev), get_nil_image(layout), &nv, gpu_va);
    memcpy(out->bits, desc.bits, sizeof(out->bits));
    return true;
}

bool nvmtl_buffer_pack_tic(
    const NVMTLDeviceInfo *dev,
    uint64_t gpu_va,
    uint64_t mtl_pixel_format,
    uint32_t num_elements,
    NVMTLTicDesc *out)
{
    if (!dev || !out) {
        return false;
    }

    NVMTLFormatInfo fi;
    if (!nvmtl_format_lookup(mtl_pixel_format, &fi)) {
        return false;
    }

    const struct nv_device_info *nvdev = get_nv_dev(dev);
    enum pipe_format pf = (enum pipe_format)fi.pipe_format;
    if (!nil_format_supports_buffer(nvdev, pf)) {
        return false;
    }

    struct nil_descriptor desc = nil_buffer_descriptor(
        nvdev, gpu_va, nil_format(pf), num_elements);
    memcpy(out->bits, desc.bits, sizeof(out->bits));
    return true;
}

void nvmtl_null_pack_tic(
    const NVMTLDeviceInfo *dev,
    uint64_t zero_page_va,
    NVMTLTicDesc *out)
{
    if (!dev || !out) {
        return;
    }
    struct nil_descriptor desc = nil_null_descriptor(get_nv_dev(dev), zero_page_va);
    memcpy(out->bits, desc.bits, sizeof(out->bits));
}

static bool gob_supports_cpu_copy(nil_gob_type gob)
{
    switch ((enum nil_gob_type)gob) {
    case NIL_GOB_TYPE_FERMI_COLOR:
    case NIL_GOB_TYPE_TEGRA_COLOR:
    case NIL_GOB_TYPE_TURING_COLOR2_D:
    case NIL_GOB_TYPE_BLACKWELL8_BIT:
    case NIL_GOB_TYPE_BLACKWELL16_BIT:
        return true;
    default:
        return false;
    }
}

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
    size_t bytes_per_image)
{
    if (!layout || !gpu_mapped_base || !src_linear ||
        mip_level >= layout->mip_levels || slice >= layout->array_len ||
        w == 0u || h == 0u || d == 0u) {
        return false;
    }

    const struct nil_image *img = get_nil_image(layout);
    const struct nil_image_level *lvl = &img->levels[mip_level];
    const struct nil_Extent4D_Pixels lvl_px = nil_image_level_extent_px(img, mip_level);
    const struct nil_Extent4D_Bytes lvl_B = nil_extent4d_px_to_B(lvl_px, img->format, img->sample_layout);
    const struct nil_Offset4D_Pixels off_px = { x, y, z, 0u };
    const struct nil_Extent4D_Pixels ext_px = { w, h, d, 1u };
    const struct nil_Offset4D_Bytes off_B = nil_offset4d_px_to_B(off_px, img->format, img->sample_layout);
    const struct nil_Extent4D_Bytes ext_B = nil_extent4d_px_to_B(ext_px, img->format, img->sample_layout);

    uint64_t dst_off = nil_image_level_layer_offset_B(img, mip_level, slice);
    uint8_t *dst_base = (uint8_t *)gpu_mapped_base + dst_off;

    size_t src_row = bytes_per_row ? bytes_per_row : (size_t)ext_B.width;
    size_t src_plane = bytes_per_image ? bytes_per_image : (src_row * (size_t)ext_B.height);

    if (lvl->tiling.gob_type == NIL_GOB_TYPE_LINEAR) {
        for (uint32_t zi = 0; zi < ext_B.depth; ++zi) {
            for (uint32_t yi = 0; yi < ext_B.height; ++yi) {
                uint8_t *dst_row = dst_base +
                                   (size_t)(off_B.z + zi) * (size_t)lvl->row_stride_B * (size_t)lvl_B.height +
                                   (size_t)(off_B.y + yi) * (size_t)lvl->row_stride_B +
                                   (size_t)off_B.x;
                const uint8_t *src_row_ptr = (const uint8_t *)src_linear +
                                             (size_t)zi * src_plane +
                                             (size_t)yi * src_row;
                memcpy(dst_row, src_row_ptr, ext_B.width);
            }
        }
        return true;
    }

    if (!gob_supports_cpu_copy(lvl->tiling.gob_type)) {
        return false;
    }

    nil_copy_linear_to_tiled(
        dst_base, lvl_B, src_linear, src_row, src_plane, off_B, ext_B, &lvl->tiling);
    return true;
}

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
    size_t bytes_per_image)
{
    if (!layout || !gpu_mapped_base || !dst_linear ||
        mip_level >= layout->mip_levels || slice >= layout->array_len ||
        w == 0u || h == 0u || d == 0u) {
        return false;
    }

    const struct nil_image *img = get_nil_image(layout);
    const struct nil_image_level *lvl = &img->levels[mip_level];
    const struct nil_Extent4D_Pixels lvl_px = nil_image_level_extent_px(img, mip_level);
    const struct nil_Extent4D_Bytes lvl_B = nil_extent4d_px_to_B(lvl_px, img->format, img->sample_layout);
    const struct nil_Offset4D_Pixels off_px = { x, y, z, 0u };
    const struct nil_Extent4D_Pixels ext_px = { w, h, d, 1u };
    const struct nil_Offset4D_Bytes off_B = nil_offset4d_px_to_B(off_px, img->format, img->sample_layout);
    const struct nil_Extent4D_Bytes ext_B = nil_extent4d_px_to_B(ext_px, img->format, img->sample_layout);

    uint64_t src_off = nil_image_level_layer_offset_B(img, mip_level, slice);
    const uint8_t *src_base = (const uint8_t *)gpu_mapped_base + src_off;

    size_t dst_row = bytes_per_row ? bytes_per_row : (size_t)ext_B.width;
    size_t dst_plane = bytes_per_image ? bytes_per_image : (dst_row * (size_t)ext_B.height);

    if (lvl->tiling.gob_type == NIL_GOB_TYPE_LINEAR) {
        for (uint32_t zi = 0; zi < ext_B.depth; ++zi) {
            for (uint32_t yi = 0; yi < ext_B.height; ++yi) {
                const uint8_t *src_row_ptr = src_base +
                                             (size_t)(off_B.z + zi) * (size_t)lvl->row_stride_B * (size_t)lvl_B.height +
                                             (size_t)(off_B.y + yi) * (size_t)lvl->row_stride_B +
                                             (size_t)off_B.x;
                uint8_t *dst_row_ptr = (uint8_t *)dst_linear +
                                       (size_t)zi * dst_plane +
                                       (size_t)yi * dst_row;
                memcpy(dst_row_ptr, src_row_ptr, ext_B.width);
            }
        }
        return true;
    }

    if (!gob_supports_cpu_copy(lvl->tiling.gob_type)) {
        return false;
    }

    nil_copy_tiled_to_linear(
        dst_linear, dst_row, dst_plane, src_base, lvl_B, off_B, ext_B, &lvl->tiling);
    return true;
}

static inline void tsc_set_u32(uint32_t *word, uint32_t v, unsigned lo, unsigned hi)
{
    *word |= util_bitpack_uint(v, lo, hi);
}

static inline void tsc_set_ufixed(uint32_t *word, float v, unsigned lo, unsigned hi)
{
    *word |= util_bitpack_ufixed_clamp(v, lo, hi, 8);
}

static inline void tsc_set_sfixed(uint32_t *word, float v, unsigned lo, unsigned hi)
{
    *word |= util_bitpack_sfixed_clamp(v, lo, hi, 8);
}

#define TSC_U(out, NV, i, FIELD, val) \
    tsc_set_u32(&(out)->bits[i], (val), DRF_LO(NV##_TEXSAMP##i##_##FIELD), DRF_HI(NV##_TEXSAMP##i##_##FIELD))

#define TSC_UF(out, NV, i, FIELD, val) \
    tsc_set_ufixed(&(out)->bits[i], (val), DRF_LO(NV##_TEXSAMP##i##_##FIELD), DRF_HI(NV##_TEXSAMP##i##_##FIELD))

#define TSC_SF(out, NV, i, FIELD, val) \
    tsc_set_sfixed(&(out)->bits[i], (val), DRF_LO(NV##_TEXSAMP##i##_##FIELD), DRF_HI(NV##_TEXSAMP##i##_##FIELD))

#define TSC_E(out, NV, i, FIELD, E) \
    TSC_U(out, NV, i, FIELD, NV##_TEXSAMP##i##_##FIELD##_##E)

static uint32_t to_hw_addr_mode(NVMTLAddressMode m)
{
    switch (m) {
    case NVMTL_ADDR_REPEAT:               return NV9097_TEXSAMP0_ADDRESS_U_WRAP;
    case NVMTL_ADDR_MIRROR_REPEAT:        return NV9097_TEXSAMP0_ADDRESS_U_MIRROR;
    case NVMTL_ADDR_MIRROR_CLAMP_TO_EDGE: return NV9097_TEXSAMP0_ADDRESS_U_MIRROR_ONCE_CLAMP_TO_EDGE;
    case NVMTL_ADDR_CLAMP_TO_ZERO:
    case NVMTL_ADDR_CLAMP_TO_BORDER:      return NV9097_TEXSAMP0_ADDRESS_U_BORDER;
    case NVMTL_ADDR_CLAMP_TO_EDGE:
    default:                              return NV9097_TEXSAMP0_ADDRESS_U_CLAMP_TO_EDGE;
    }
}

static uint32_t to_hw_compare_op(NVMTLCompareFunc fn)
{
    switch (fn) {
    case NVMTL_CMP_NEVER:         return NV9097_TEXSAMP0_DEPTH_COMPARE_FUNC_ZC_NEVER;
    case NVMTL_CMP_LESS:          return NV9097_TEXSAMP0_DEPTH_COMPARE_FUNC_ZC_LESS;
    case NVMTL_CMP_EQUAL:         return NV9097_TEXSAMP0_DEPTH_COMPARE_FUNC_ZC_EQUAL;
    case NVMTL_CMP_LESS_EQUAL:    return NV9097_TEXSAMP0_DEPTH_COMPARE_FUNC_ZC_LEQUAL;
    case NVMTL_CMP_GREATER:       return NV9097_TEXSAMP0_DEPTH_COMPARE_FUNC_ZC_GREATER;
    case NVMTL_CMP_NOT_EQUAL:     return NV9097_TEXSAMP0_DEPTH_COMPARE_FUNC_ZC_NOTEQUAL;
    case NVMTL_CMP_GREATER_EQUAL: return NV9097_TEXSAMP0_DEPTH_COMPARE_FUNC_ZC_GEQUAL;
    case NVMTL_CMP_ALWAYS:
    default:                      return NV9097_TEXSAMP0_DEPTH_COMPARE_FUNC_ZC_ALWAYS;
    }
}

static uint32_t to_hw_max_aniso(uint32_t aniso)
{
    if (aniso >= 16u) return NV9097_TEXSAMP0_MAX_ANISOTROPY_ANISO_16_TO_1;
    if (aniso >= 12u) return NV9097_TEXSAMP0_MAX_ANISOTROPY_ANISO_12_TO_1;
    if (aniso >= 8u)  return NV9097_TEXSAMP0_MAX_ANISOTROPY_ANISO_8_TO_1;
    if (aniso >= 4u)  return NV9097_TEXSAMP0_MAX_ANISOTROPY_ANISO_4_TO_1;
    if (aniso >= 2u)  return NV9097_TEXSAMP0_MAX_ANISOTROPY_ANISO_2_TO_1;
    return NV9097_TEXSAMP0_MAX_ANISOTROPY_ANISO_1_TO_1;
}

void nvmtl_sampler_pack_tsc(
    const NVMTLDeviceInfo *dev,
    const NVMTLSamplerDesc *desc,
    NVMTLTscDesc *out)
{
    (void)dev;
    if (!desc || !out) {
        return;
    }
    memset(out, 0, sizeof(*out));

    TSC_U(out, NV9097, 0, ADDRESS_U, to_hw_addr_mode(desc->addr_u));
    TSC_U(out, NV9097, 0, ADDRESS_V, to_hw_addr_mode(desc->addr_v));
    TSC_U(out, NV9097, 0, ADDRESS_P, to_hw_addr_mode(desc->addr_w));

    if (desc->compare_enable) {
        TSC_U(out, NV9097, 0, DEPTH_COMPARE, 1u);
        TSC_U(out, NV9097, 0, DEPTH_COMPARE_FUNC, to_hw_compare_op(desc->compare_func));
    }

    TSC_U(out, NV9097, 0, S_R_G_B_CONVERSION, 1u);
    TSC_E(out, NV9097, 0, FONT_FILTER_WIDTH, SIZE_2);
    TSC_E(out, NV9097, 0, FONT_FILTER_HEIGHT, SIZE_2);

    bool use_aniso = (desc->max_anisotropy > 1u);
    if (use_aniso) {
        TSC_U(out, NV9097, 0, MAX_ANISOTROPY, to_hw_max_aniso(desc->max_anisotropy));
    }

    if (desc->mag_filter == NVMTL_FILTER_LINEAR) {
        TSC_E(out, NV9097, 1, MAG_FILTER, MAG_LINEAR);
    } else {
        TSC_E(out, NV9097, 1, MAG_FILTER, MAG_POINT);
    }

    if (desc->min_filter == NVMTL_FILTER_LINEAR) {
        if (use_aniso) {
            TSC_E(out, NV9097, 1, MIN_FILTER, MIN_ANISO);
        } else {
            TSC_E(out, NV9097, 1, MIN_FILTER, MIN_LINEAR);
        }
    } else {
        TSC_E(out, NV9097, 1, MIN_FILTER, MIN_POINT);
    }

    float min_lod = desc->lod_min_clamp;
    float max_lod = desc->lod_max_clamp;
    switch (desc->mip_filter) {
    case NVMTL_MIP_FILTER_LINEAR:
        TSC_E(out, NV9097, 1, MIP_FILTER, MIP_LINEAR);
        break;
    case NVMTL_MIP_FILTER_NEAREST:
        TSC_E(out, NV9097, 1, MIP_FILTER, MIP_POINT);
        break;
    case NVMTL_MIP_FILTER_NONE:
    default:
        TSC_E(out, NV9097, 1, MIP_FILTER, MIP_NONE);
        min_lod = 0.0f;
        max_lod = 0.0f;
        break;
    }

    TSC_E(out, NVA097, 1, CUBEMAP_INTERFACE_FILTERING, AUTO_SPAN_SEAM);
    TSC_E(out, NVB197, 1, REDUCTION_FILTER, RED_NONE);
    TSC_SF(out, NV9097, 1, MIP_LOD_BIAS, 0.0f);

    if (desc->normalized_coords) {
        TSC_E(out, NVA097, 1, FLOAT_COORD_NORMALIZATION, USE_HEADER_SETTING);
    } else {
        TSC_E(out, NVA097, 1, FLOAT_COORD_NORMALIZATION, FORCE_UNNORMALIZED_COORDS);
    }

    uint32_t trilin_opt = 0u;
    if (desc->max_anisotropy >= 4u && desc->max_anisotropy < 12u) {
        trilin_opt = 6u;
    } else if (desc->max_anisotropy >= 2u && desc->max_anisotropy < 4u) {
        trilin_opt = 4u;
    }
    TSC_U(out, NV9097, 1, TRILIN_OPT, trilin_opt);

    TSC_UF(out, NV9097, 2, MIN_LOD_CLAMP, min_lod);
    TSC_UF(out, NV9097, 2, MAX_LOD_CLAMP, max_lod);

    float border_f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool clamp_zero = (desc->addr_u == NVMTL_ADDR_CLAMP_TO_ZERO ||
                       desc->addr_v == NVMTL_ADDR_CLAMP_TO_ZERO ||
                       desc->addr_w == NVMTL_ADDR_CLAMP_TO_ZERO);
    if (!clamp_zero) {
        if (desc->border_color == NVMTL_BORDER_OPAQUE_BLACK) {
            border_f[3] = 1.0f;
        } else if (desc->border_color == NVMTL_BORDER_OPAQUE_WHITE) {
            border_f[0] = 1.0f;
            border_f[1] = 1.0f;
            border_f[2] = 1.0f;
            border_f[3] = 1.0f;
        }
    }

    uint32_t border_u32[4];
    memcpy(border_u32, border_f, sizeof(border_u32));

    uint8_t srgb_r = util_format_linear_float_to_srgb_8unorm(border_f[0]);
    uint8_t srgb_g = util_format_linear_float_to_srgb_8unorm(border_f[1]);
    uint8_t srgb_b = util_format_linear_float_to_srgb_8unorm(border_f[2]);

    TSC_U(out, NV9097, 2, S_R_G_B_BORDER_COLOR_R, srgb_r);
    TSC_U(out, NV9097, 3, S_R_G_B_BORDER_COLOR_G, srgb_g);
    TSC_U(out, NV9097, 3, S_R_G_B_BORDER_COLOR_B, srgb_b);

    TSC_U(out, NV9097, 4, BORDER_COLOR_R, border_u32[0]);
    TSC_U(out, NV9097, 5, BORDER_COLOR_G, border_u32[1]);
    TSC_U(out, NV9097, 6, BORDER_COLOR_B, border_u32[2]);
    TSC_U(out, NV9097, 7, BORDER_COLOR_A, border_u32[3]);
}
