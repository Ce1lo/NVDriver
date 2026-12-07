//
// nvair_nak_pipeline.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_nir_bridge.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

struct NVAirCompiler {
    struct nv_device_info dev;
    struct nak_compiler *nak;
};

namespace {

struct ResultHolder {
    NVAirShaderResult pub;
    std::vector<uint8_t> code;
    std::string asm_str;
    std::string nir_str;
};

std::mutex g_glsl_types_mutex;
uint32_t g_glsl_types_refs = 0;

void acquire_glsl_types() {
    std::lock_guard<std::mutex> lock(g_glsl_types_mutex);
    if (g_glsl_types_refs == 0) {
        glsl_type_singleton_init_or_ref();
    }
    ++g_glsl_types_refs;
}

void release_glsl_types() {
    std::lock_guard<std::mutex> lock(g_glsl_types_mutex);
    if (g_glsl_types_refs > 0) {
        --g_glsl_types_refs;
        if (g_glsl_types_refs == 0) {
            glsl_type_singleton_decref();
        }
    }
}

bool populate_device_info(uint8_t sm, struct nv_device_info &dev) {
    std::memset(&dev, 0, sizeof(dev));
    dev.sm = sm;
    dev.type = NV_DEVICE_TYPE_DIS;

    switch (sm) {
    case 75: {
        dev.chipset = 0x162;
        dev.max_warps_per_mp = 32;
        dev.max_blocks_per_mp = 16;
        dev.cls_copy = 0xc5b5;
        dev.cls_eng2d = 0x902d;
        dev.cls_eng3d = 0xc597;
        dev.cls_m2mf = 0x9039;
        dev.cls_compute = 0xc5c0;
        dev.sm_smem_sizes_kB[0] = 32;
        dev.sm_smem_sizes_kB[1] = 64;
        dev.sm_smem_size_count = 2;
        dev.max_smem_per_wg_kB = 64;
        return true;
    }
    case 86: {
        static const uint16_t kSmem[6] = {0, 8, 16, 32, 64, 100};
        dev.chipset = 0x172;
        dev.max_warps_per_mp = 48;
        dev.max_blocks_per_mp = 16;
        dev.cls_copy = 0xc7b5;
        dev.cls_eng2d = 0x902d;
        dev.cls_eng3d = 0xc797;
        dev.cls_m2mf = 0x9039;
        dev.cls_compute = 0xc7c0;
        std::memcpy(dev.sm_smem_sizes_kB, kSmem, sizeof(kSmem));
        dev.sm_smem_size_count = 6;
        dev.max_smem_per_wg_kB = 100;
        return true;
    }
    case 89: {
        static const uint16_t kSmem[6] = {0, 8, 16, 32, 64, 100};
        dev.chipset = 0x192;
        dev.max_warps_per_mp = 48;
        dev.max_blocks_per_mp = 24;
        dev.cls_copy = 0xc9b5;
        dev.cls_eng2d = 0x902d;
        dev.cls_eng3d = 0xc997;
        dev.cls_m2mf = 0x9039;
        dev.cls_compute = 0xc9c0;
        std::memcpy(dev.sm_smem_sizes_kB, kSmem, sizeof(kSmem));
        dev.sm_smem_size_count = 6;
        dev.max_smem_per_wg_kB = 100;
        return true;
    }
    case 120: {
        static const uint16_t kSmem[6] = {0, 8, 16, 32, 64, 100};
        dev.chipset = 0x1b2;
        dev.max_warps_per_mp = 48;
        dev.max_blocks_per_mp = 24;
        dev.cls_copy = 0xcab5;
        dev.cls_eng2d = 0x902d;
        dev.cls_eng3d = 0xce97;
        dev.cls_m2mf = 0x9039;
        dev.cls_compute = 0xcec0;
        std::memcpy(dev.sm_smem_sizes_kB, kSmem, sizeof(kSmem));
        dev.sm_smem_size_count = 6;
        dev.max_smem_per_wg_kB = 100;
        return true;
    }
    default:
        return false;
    }
}

ResultHolder *alloc_error_result(NVAirStatus status, uint8_t sm, const std::string &msg) {
    auto *h = new ResultHolder();
    std::memset(&h->pub, 0, sizeof(h->pub));
    h->pub.status = status;
    h->pub.sm = sm;
    h->pub.stage = NVAIR_STAGE_UNKNOWN;
    if (!msg.empty()) {
        std::snprintf(h->pub.error_msg, sizeof(h->pub.error_msg), "%s", msg.c_str());
    }
    return h;
}

void fill_pub_from_cache(ResultHolder *h, const nvair::CacheRecord &rec, const uint8_t key[32]) {
    std::memset(&h->pub, 0, sizeof(h->pub));
    h->pub.status = NVAIR_OK;
    h->pub.sm = rec.sm;
    h->pub.stage = static_cast<NVAirStage>(rec.stage);
    h->pub.num_gprs = rec.num_gprs;
    h->pub.num_control_barriers = rec.num_control_barriers;
    h->pub.max_warps_per_sm = rec.max_warps_per_sm;
    h->pub.num_instrs = rec.num_instrs;
    h->pub.num_static_cycles = rec.num_static_cycles;
    h->pub.slm_size = rec.slm_size;
    h->pub.crs_size = rec.crs_size;
    h->pub.smem_size = rec.smem_size;
    std::memcpy(h->pub.local_size, rec.local_size, sizeof(h->pub.local_size));
    h->pub.writes_depth = rec.writes_depth;
    h->pub.early_fragment_tests = rec.early_fragment_tests;
    h->pub.writes_layer = rec.writes_layer;
    h->pub.writes_point_size = rec.writes_point_size;
    std::memcpy(h->pub.sph, rec.sph, sizeof(h->pub.sph));
    h->pub.reflection = rec.reflection;
    std::memcpy(h->pub.cache_key, key, 32);
    h->pub.cache_hit = true;
    h->code = rec.code;
    h->asm_str = rec.asm_str;
    h->pub.code = h->code.empty() ? nullptr : h->code.data();
    h->pub.code_size = static_cast<uint32_t>(h->code.size());
    h->pub.asm_str = h->asm_str.empty() ? nullptr : h->asm_str.c_str();
}

bool lower_nvair_sysval_intrin(nir_builder *b, nir_intrinsic_instr *intrin, void *) {
    b->cursor = nir_before_instr(&intrin->instr);
    nir_def *val = nullptr;
    auto ldc_root = [&](unsigned comps, unsigned bits, uint32_t off) -> nir_def * {
        _nir_ldc_nv_indices idx = {};
        idx.access = static_cast<gl_access_qualifier>(ACCESS_CAN_REORDER);
        idx.align_mul = 16;
        idx.align_offset = off & 15u;
        return _nir_build_ldc_nv(
            b,
            comps,
            bits,
            nir_imm_int(b, NV_ROOT_CBUF_INDEX),
            nir_imm_int(b, off),
            idx);
    };

    switch (intrin->intrinsic) {
    case nir_intrinsic_load_base_workgroup_id:
    case nir_intrinsic_load_base_global_invocation_id:
        val = nir_imm_zero(b, intrin->def.num_components, intrin->def.bit_size);
        break;
    case nir_intrinsic_load_num_workgroups:
        val = ldc_root(intrin->def.num_components, 32, NV_ROOT_CBUF_GRID_GROUPS_OFFSET);
        break;
    case nir_intrinsic_load_workgroup_size:
        val = ldc_root(intrin->def.num_components, 32, NV_ROOT_CBUF_TG_THREADS_OFFSET);
        break;
    case nir_intrinsic_load_base_vertex:
    case nir_intrinsic_load_first_vertex:
        val = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 0u);
        break;
    case nir_intrinsic_load_base_instance:
        val = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 4u);
        break;
    case nir_intrinsic_load_draw_id:
        val = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 8u);
        break;
    case nir_intrinsic_load_view_index:
        val = ldc_root(1, 32, NV_ROOT_CBUF_BASE_DRAW_OFFSET + 12u);
        break;
    default:
        return false;
    }

    if (val->bit_size != intrin->def.bit_size) {
        val = nir_u2uN(b, val, intrin->def.bit_size);
    }
    nir_def_rewrite_uses(&intrin->def, val);
    nir_instr_remove(&intrin->instr);
    return true;
}

mesa_shader_stage to_mesa_stage(NVAirStage st) {
    switch (st) {
    case NVAIR_STAGE_VERTEX: return MESA_SHADER_VERTEX;
    case NVAIR_STAGE_FRAGMENT: return MESA_SHADER_FRAGMENT;
    case NVAIR_STAGE_COMPUTE: return MESA_SHADER_COMPUTE;
    case NVAIR_STAGE_MESH: return MESA_SHADER_MESH;
    case NVAIR_STAGE_OBJECT: return MESA_SHADER_TASK;
    default: return MESA_SHADER_COMPUTE;
    }
}

NVAirStatus compile_bitcode_impl(
    NVAirCompiler *compiler,
    const uint8_t *bc,
    size_t bc_size,
    const NVAirCompileOptions *opts,
    NVAirShaderResult **out_result) {
    if (!compiler || !bc || bc_size < 4 || !out_result) {
        return NVAIR_ERR_INVALID_ARG;
    }
    *out_result = nullptr;

    uint8_t cache_key[32] = {};
    nvair::compute_compile_cache_key(compiler->dev.sm, bc, bc_size, opts, cache_key);

    const bool want_cache = opts && opts->cache_dir && opts->cache_dir[0] &&
                            !opts->skip_cache && !opts->dump_nir;
    if (want_cache) {
        nvair::CacheRecord rec;
        if (nvair::cache_load_record(opts->cache_dir, cache_key, rec)) {
            auto *h = new ResultHolder();
            fill_pub_from_cache(h, rec, cache_key);
            *out_result = &h->pub;
            return NVAIR_OK;
        }
    }

    nvair::AirModule mod;
    std::string err;
    NVAirStatus st = nvair::parse_llvm_bitcode(bc, bc_size, mod, err);
    if (st != NVAIR_OK) {
        *out_result = &alloc_error_result(st, compiler->dev.sm, err)->pub;
        return st;
    }

    std::vector<nvair::AirEntryPoint> entries;
    st = nvair::decode_air_entry_points(mod, entries, err);
    if (st != NVAIR_OK) {
        *out_result = &alloc_error_result(st, compiler->dev.sm, err)->pub;
        return st;
    }

    const nvair::AirEntryPoint *chosen = &entries[0];
    if (opts && opts->entry_name && opts->entry_name[0]) {
        chosen = nullptr;
        for (const auto &ep : entries) {
            if (ep.name == opts->entry_name) {
                chosen = &ep;
                break;
            }
        }
        if (!chosen) {
            err = std::string("entry point not found: ") + opts->entry_name;
            *out_result = &alloc_error_result(NVAIR_ERR_ENTRY_NOT_FOUND, compiler->dev.sm, err)->pub;
            return NVAIR_ERR_ENTRY_NOT_FOUND;
        }
    }

    nir_shader *nir = nullptr;
    NVAirReflection refl = {};
    st = nvair::translate_air_to_nir(mod, *chosen, compiler->nak, opts, &nir, refl, err);
    if (st != NVAIR_OK || !nir) {
        if (nir) {
            ralloc_free(nir);
        }
        *out_result = &alloc_error_result(
            st != NVAIR_OK ? st : NVAIR_ERR_UNSUPPORTED_IR, compiler->dev.sm, err)->pub;
        return st != NVAIR_OK ? st : NVAIR_ERR_UNSUPPORTED_IR;
    }

    std::string nir_dump;
    if (opts && opts->dump_nir) {
        char *s = nir_shader_as_str(nir, nullptr);
        if (s) {
            nir_dump = s;
            ralloc_free(s);
        }
    }

    nak_preprocess_nir(nir, compiler->nak);

    nir_lower_compute_system_values_options csv_options = {};
    csv_options.has_base_workgroup_id = false;
    csv_options.has_base_global_invocation_id = false;
    csv_options.lower_local_invocation_index = mesa_shader_stage_is_compute(nir->info.stage);
    csv_options.lower_workgroup_id_to_index = mesa_shader_stage_is_mesh(nir->info.stage);
    csv_options.lower_cs_local_id_to_index = mesa_shader_stage_is_mesh(nir->info.stage);
    nir_lower_compute_system_values(nir, &csv_options);

    nir_shader_intrinsics_pass(
        nir,
        lower_nvair_sysval_intrin,
        nir_metadata_control_flow,
        nullptr);

    nak_lower_nir_before_linking(nir, compiler->nak);
    nir->info.io_lowered = true;

    struct nak_fs_key fs_key = {};
    if (opts) {
        fs_key.force_sample_shading = opts->force_sample_shading;
    }
    const bool has_task = opts ? opts->has_object_shader : false;
    const bool dump_asm = opts ? opts->dump_asm : false;

    struct nak_shader_bin *bin = nak_compile_shader(
        nir,
        dump_asm,
        compiler->nak,
        static_cast<nir_variable_mode>(0),
        (nir->info.stage == MESA_SHADER_FRAGMENT) ? &fs_key : nullptr,
        has_task);

    ralloc_free(nir);

    if (!bin) {
        err = "NAK backend failed to compile NIR shader";
        *out_result = &alloc_error_result(NVAIR_ERR_NAK_COMPILE, compiler->dev.sm, err)->pub;
        return NVAIR_ERR_NAK_COMPILE;
    }

    auto *h = new ResultHolder();
    std::memset(&h->pub, 0, sizeof(h->pub));
    h->pub.status = NVAIR_OK;
    h->pub.sm = bin->info.sm;
    h->pub.stage = chosen->stage;
    h->pub.num_gprs = bin->info.num_gprs;
    h->pub.num_control_barriers = bin->info.num_control_barriers;
    h->pub.max_warps_per_sm = bin->info.max_warps_per_sm;
    h->pub.num_instrs = bin->info.num_instrs;
    h->pub.num_static_cycles = bin->info.num_static_cycles;
    h->pub.slm_size = bin->info.slm_size;
    h->pub.crs_size = bin->info.crs_size;

    if (chosen->stage == NVAIR_STAGE_COMPUTE) {
        h->pub.smem_size = bin->info.cs.smem_size;
        h->pub.local_size[0] = bin->info.cs.local_size[0];
        h->pub.local_size[1] = bin->info.cs.local_size[1];
        h->pub.local_size[2] = bin->info.cs.local_size[2];
    } else if (chosen->stage == NVAIR_STAGE_FRAGMENT) {
        h->pub.writes_depth = bin->info.fs.writes_depth;
        h->pub.early_fragment_tests = bin->info.fs.early_fragment_tests;
    } else if (chosen->stage == NVAIR_STAGE_MESH) {
        h->pub.smem_size = bin->info.mesh.smem_size;
        h->pub.local_size[0] = bin->info.mesh.local_size;
        h->pub.local_size[1] = 1;
        h->pub.local_size[2] = 1;
    } else if (chosen->stage == NVAIR_STAGE_OBJECT) {
        h->pub.smem_size = bin->info.task.smem_size;
        h->pub.local_size[0] = bin->info.task.local_size;
        h->pub.local_size[1] = 1;
        h->pub.local_size[2] = 1;
    }

    h->pub.writes_layer = bin->info.vtg.writes_layer;
    h->pub.writes_point_size = bin->info.vtg.writes_point_size;
    std::memcpy(h->pub.sph, bin->info.hdr, sizeof(h->pub.sph));

    if (bin->code && bin->code_size > 0) {
        h->code.resize(bin->code_size);
        std::memcpy(h->code.data(), bin->code, bin->code_size);
    }
    if (bin->asm_str) {
        h->asm_str = bin->asm_str;
    }
    h->nir_str = std::move(nir_dump);

    nak_shader_bin_destroy(bin);

    h->pub.code = h->code.empty() ? nullptr : h->code.data();
    h->pub.code_size = static_cast<uint32_t>(h->code.size());
    h->pub.asm_str = h->asm_str.empty() ? nullptr : h->asm_str.c_str();
    h->pub.nir_str = h->nir_str.empty() ? nullptr : h->nir_str.c_str();
    std::memcpy(h->pub.cache_key, cache_key, 32);
    h->pub.cache_hit = false;
    h->pub.reflection = refl;

    if (opts && opts->cache_dir && opts->cache_dir[0] && !opts->skip_cache) {
        nvair::CacheRecord rec;
        rec.sm = h->pub.sm;
        rec.stage = static_cast<uint8_t>(h->pub.stage);
        rec.num_gprs = h->pub.num_gprs;
        rec.num_control_barriers = h->pub.num_control_barriers;
        rec.max_warps_per_sm = h->pub.max_warps_per_sm;
        rec.num_instrs = h->pub.num_instrs;
        rec.num_static_cycles = h->pub.num_static_cycles;
        rec.slm_size = h->pub.slm_size;
        rec.crs_size = h->pub.crs_size;
        rec.smem_size = h->pub.smem_size;
        std::memcpy(rec.local_size, h->pub.local_size, sizeof(rec.local_size));
        rec.writes_depth = h->pub.writes_depth;
        rec.early_fragment_tests = h->pub.early_fragment_tests;
        rec.writes_layer = h->pub.writes_layer;
        rec.writes_point_size = h->pub.writes_point_size;
        std::memcpy(rec.sph, h->pub.sph, sizeof(rec.sph));
        rec.reflection = h->pub.reflection;
        rec.code = h->code;
        rec.asm_str = h->asm_str;
        nvair::cache_store_record(opts->cache_dir, cache_key, rec);
    }

    *out_result = &h->pub;
    return NVAIR_OK;
}

}

extern "C" {

const struct nak_constant_offset_info nak_const_offsets_base = {
    NV_ROOT_CBUF_INDEX,
    NV_ROOT_CBUF_SAMPLE_LOCS_OFFSET,
    NV_ROOT_CBUF_SAMPLE_MASKS_OFFSET,
    NV_ROOT_CBUF_INDEX,
    NV_ROOT_CBUF_PRINTF_BUF_OFFSET,
};

const struct nak_constant_offset_info nak_const_offsets_turing_graphics = {
    NV_ROOT_CBUF_INDEX,
    NV_ROOT_CBUF_SAMPLE_LOCS_OFFSET,
    NV_ROOT_CBUF_SAMPLE_MASKS_OFFSET,
    NV_ROOT_CBUF_INDEX,
    NV_ROOT_CBUF_PRINTF_BUF_OFFSET,
};

NVAirCompiler *nvair_compiler_create(uint8_t sm) {
    struct nv_device_info dev;
    if (!populate_device_info(sm, dev)) {
        return nullptr;
    }
    acquire_glsl_types();
    struct nak_compiler *nak = nak_compiler_create(&dev);
    if (!nak) {
        release_glsl_types();
        return nullptr;
    }
    auto *c = new NVAirCompiler();
    c->dev = dev;
    c->nak = nak;
    return c;
}

void nvair_compiler_destroy(NVAirCompiler *compiler) {
    if (!compiler) {
        return;
    }
    if (compiler->nak) {
        nak_compiler_destroy(compiler->nak);
    }
    delete compiler;
    release_glsl_types();
}

NVAirStatus nvair_metallib_list(
    const void *data,
    size_t size,
    NVAirMetallibEntry *out_entries,
    uint32_t max_entries,
    uint32_t *out_total_count) {
    if (!data || size == 0 || !out_total_count) {
        return NVAIR_ERR_INVALID_ARG;
    }
    std::vector<nvair::MetallibSlice> slices;
    std::string err;
    const NVAirStatus st = nvair::parse_metallib_container(
        static_cast<const uint8_t *>(data), size, slices, err);
    if (st != NVAIR_OK) {
        *out_total_count = 0;
        return st;
    }
    *out_total_count = static_cast<uint32_t>(slices.size());
    if (out_entries && max_entries > 0) {
        const uint32_t count = (slices.size() < max_entries)
                                   ? static_cast<uint32_t>(slices.size())
                                   : max_entries;
        for (uint32_t i = 0; i < count; ++i) {
            out_entries[i] = slices[i].entry;
        }
    }
    return NVAIR_OK;
}

NVAirStatus nvair_compile_metallib(
    NVAirCompiler *compiler,
    const void *data,
    size_t size,
    const NVAirCompileOptions *options,
    NVAirShaderResult **out_result) {
    if (!compiler || !data || size < 4 || !out_result) {
        return NVAIR_ERR_INVALID_ARG;
    }
    const auto *bytes = static_cast<const uint8_t *>(data);
    if (bytes[0] == 'M' && bytes[1] == 'T' && bytes[2] == 'L' && bytes[3] == 'B') {
        std::vector<nvair::MetallibSlice> slices;
        std::string err;
        const NVAirStatus st = nvair::parse_metallib_container(bytes, size, slices, err);
        if (st != NVAIR_OK) {
            *out_result = &alloc_error_result(st, compiler->dev.sm, err)->pub;
            return st;
        }
        const nvair::MetallibSlice *target = &slices[0];
        if (options && options->entry_name && options->entry_name[0]) {
            target = nullptr;
            for (const auto &s : slices) {
                if (std::strcmp(s.entry.name, options->entry_name) == 0) {
                    target = &s;
                    break;
                }
            }
            if (!target) {
                err = std::string("metallib function not found: ") + options->entry_name;
                *out_result = &alloc_error_result(NVAIR_ERR_ENTRY_NOT_FOUND, compiler->dev.sm, err)->pub;
                return NVAIR_ERR_ENTRY_NOT_FOUND;
            }
        }
        return compile_bitcode_impl(compiler, target->bitcode_ptr, target->bitcode_size, options, out_result);
    }
    return compile_bitcode_impl(compiler, bytes, size, options, out_result);
}

NVAirStatus nvair_compile_bitcode(
    NVAirCompiler *compiler,
    const void *bitcode,
    size_t bitcode_size,
    const NVAirCompileOptions *options,
    NVAirShaderResult **out_result) {
    return compile_bitcode_impl(
        compiler,
        static_cast<const uint8_t *>(bitcode),
        bitcode_size,
        options,
        out_result);
}

void nvair_result_destroy(NVAirShaderResult *result) {
    if (!result) {
        return;
    }
    auto *h = reinterpret_cast<ResultHolder *>(result);
    delete h;
}

uint32_t nvair_qmd_size(const NVAirCompiler *compiler) {
    if (!compiler) {
        return 0;
    }
    return nak_qmd_size_B(&compiler->dev);
}

NVAirStatus nvair_fill_qmd(
    const NVAirCompiler *compiler,
    const NVAirShaderResult *result,
    const NVAirQmdDesc *desc,
    void *qmd_out,
    size_t qmd_size) {
    if (!compiler || !result || !desc || !qmd_out) {
        return NVAIR_ERR_INVALID_ARG;
    }
    if (result->stage != NVAIR_STAGE_COMPUTE) {
        return NVAIR_ERR_INVALID_ARG;
    }
    const uint32_t req = nak_qmd_size_B(&compiler->dev);
    if (qmd_size != req) {
        return NVAIR_ERR_INVALID_ARG;
    }

    struct nak_shader_info info = {};
    info.stage = to_mesa_stage(result->stage);
    info.sm = result->sm;
    info.num_gprs = result->num_gprs;
    info.num_control_barriers = result->num_control_barriers;
    info.max_warps_per_sm = result->max_warps_per_sm;
    info.num_instrs = result->num_instrs;
    info.num_static_cycles = result->num_static_cycles;
    info.slm_size = result->slm_size;
    info.crs_size = result->crs_size;
    info.cs.local_size[0] = result->local_size[0] ? result->local_size[0] : 1;
    info.cs.local_size[1] = result->local_size[1] ? result->local_size[1] : 1;
    info.cs.local_size[2] = result->local_size[2] ? result->local_size[2] : 1;
    info.cs.smem_size = static_cast<uint16_t>(result->smem_size);

    struct nak_qmd_info qi = {};
    qi.addr = desc->program_addr;
    qi.smem_size = desc->smem_size ? desc->smem_size : result->smem_size;
    qi.global_size[0] = desc->grid_size[0] ? desc->grid_size[0] : 1;
    qi.global_size[1] = desc->grid_size[1] ? desc->grid_size[1] : 1;
    qi.global_size[2] = desc->grid_size[2] ? desc->grid_size[2] : 1;
    qi.num_cbufs = desc->num_cbufs > 8 ? 8 : desc->num_cbufs;
    for (uint32_t i = 0; i < qi.num_cbufs; ++i) {
        qi.cbufs[i].index = desc->cbufs[i].index;
        qi.cbufs[i].size = desc->cbufs[i].size;
        qi.cbufs[i].addr = desc->cbufs[i].addr;
    }

    nak_fill_qmd(&compiler->dev, &info, &qi, qmd_out, qmd_size);
    return NVAIR_OK;
}

}
