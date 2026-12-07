//
// air_to_nir.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "air_nir_bridge.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "util/half_float.h"
#include "util/ralloc.h"

namespace nvair {

namespace {

constexpr uint32_t kAddrSpacePrivate = 0;
constexpr uint32_t kAddrSpaceDevice = 1;
constexpr uint32_t kAddrSpaceConstant = 2;
constexpr uint32_t kAddrSpaceThreadgroup = 3;

mesa_shader_stage map_stage(NVAirStage st) {
    switch (st) {
    case NVAIR_STAGE_VERTEX: return MESA_SHADER_VERTEX;
    case NVAIR_STAGE_FRAGMENT: return MESA_SHADER_FRAGMENT;
    case NVAIR_STAGE_COMPUTE: return MESA_SHADER_COMPUTE;
    case NVAIR_STAGE_MESH: return MESA_SHADER_MESH;
    case NVAIR_STAGE_OBJECT: return MESA_SHADER_TASK;
    default: return MESA_SHADER_COMPUTE;
    }
}

unsigned scalar_bit_size(const AirModule &mod, uint32_t ty_id) {
    if (ty_id >= mod.types.size()) {
        return 32;
    }
    const AirType &t = mod.types[ty_id];
    switch (t.kind) {
    case TypeKind::Half:
    case TypeKind::BFloat:
        return 16;
    case TypeKind::Float:
        return 32;
    case TypeKind::Double:
        return 64;
    case TypeKind::Integer:
        if (t.bit_width <= 1) return 1;
        if (t.bit_width <= 8) return 8;
        if (t.bit_width <= 16) return 16;
        if (t.bit_width <= 32) return 32;
        return 64;
    case TypeKind::Pointer:
    case TypeKind::OpaquePointer:
        return (t.addrspace == kAddrSpaceThreadgroup) ? 32 : 64;
    case TypeKind::Vector:
        return scalar_bit_size(mod, t.elem_type);
    default:
        return 32;
    }
}

unsigned value_num_components(const AirModule &mod, uint32_t ty_id) {
    if (ty_id >= mod.types.size()) {
        return 1;
    }
    const AirType &t = mod.types[ty_id];
    if (t.kind == TypeKind::Vector) {
        return static_cast<unsigned>(t.num_elems > 0 && t.num_elems <= 16 ? t.num_elems : 1);
    }
    return 1;
}

bool is_float_type(const AirModule &mod, uint32_t ty_id) {
    if (ty_id >= mod.types.size()) {
        return false;
    }
    const AirType &t = mod.types[ty_id];
    if (t.kind == TypeKind::Vector) {
        return is_float_type(mod, t.elem_type);
    }
    return t.kind == TypeKind::Half || t.kind == TypeKind::Float ||
           t.kind == TypeKind::Double || t.kind == TypeKind::BFloat;
}

bool is_aggregate_type(const AirModule &mod, uint32_t ty_id) {
    if (ty_id >= mod.types.size()) {
        return false;
    }
    const TypeKind k = mod.types[ty_id].kind;
    return k == TypeKind::Struct || k == TypeKind::Array;
}

bool is_handle_pointer_type(const AirModule &mod, uint32_t ty_id) {
    if (ty_id >= mod.types.size()) {
        return false;
    }
    const AirType &t = mod.types[ty_id];
    if (t.kind == TypeKind::Pointer && t.elem_type < mod.types.size()) {
        const std::string &n = mod.types[t.elem_type].name;
        if (n.find("texture") != std::string::npos ||
            n.find("sampler") != std::string::npos) {
            return true;
        }
    }
    return false;
}

const glsl_type *make_glsl_type(unsigned num_comps, unsigned bit_size, bool is_fp) {
    const unsigned n = (num_comps == 0 || num_comps > 4) ? 1 : num_comps;
    glsl_base_type base = GLSL_TYPE_UINT;
    if (is_fp) {
        if (bit_size == 16) base = GLSL_TYPE_FLOAT16;
        else if (bit_size == 64) base = GLSL_TYPE_DOUBLE;
        else base = GLSL_TYPE_FLOAT;
    } else {
        if (bit_size == 1) base = GLSL_TYPE_BOOL;
        else if (bit_size == 8) base = GLSL_TYPE_UINT8;
        else if (bit_size == 16) base = GLSL_TYPE_UINT16;
        else if (bit_size == 64) base = GLSL_TYPE_UINT64;
        else base = GLSL_TYPE_UINT;
    }
    return glsl_vector_type(base, n);
}

const glsl_type *air_type_to_glsl(const AirModule &mod, uint32_t ty_id) {
    return make_glsl_type(
        value_num_components(mod, ty_id),
        scalar_bit_size(mod, ty_id),
        is_float_type(mod, ty_id));
}

// Low-level intrinsic helpers avoiding C99/C++20 designated-initializer macro quirks.
nir_def *emit_ldc(nir_builder *b, unsigned comps, unsigned bit_size,
                  uint32_t cbuf_idx, nir_def *byte_off, uint32_t align) {
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_ldc_nv);
    intrin->num_components = static_cast<uint8_t>(comps);
    intrin->src[0] = nir_src_for_ssa(nir_imm_int(b, static_cast<int>(cbuf_idx)));
    intrin->src[1] = nir_src_for_ssa(byte_off);
    nir_intrinsic_set_align_mul(intrin, align > 0 ? align : 4);
    nir_intrinsic_set_align_offset(intrin, 0);
    nir_def_init(&intrin->instr, &intrin->def, comps, bit_size);
    nir_builder_instr_insert(b, &intrin->instr);
    return &intrin->def;
}

nir_def *emit_load_global(nir_builder *b, unsigned comps, unsigned bit_size,
                          nir_def *addr, uint32_t align, bool is_const) {
    const nir_intrinsic_op op = is_const ? nir_intrinsic_load_global_constant
                                         : nir_intrinsic_load_global;
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, op);
    intrin->num_components = static_cast<uint8_t>(comps);
    intrin->src[0] = nir_src_for_ssa(addr);
    nir_intrinsic_set_align_mul(intrin, align > 0 ? align : (bit_size / 8));
    nir_intrinsic_set_align_offset(intrin, 0);
    nir_def_init(&intrin->instr, &intrin->def, comps, bit_size);
    nir_builder_instr_insert(b, &intrin->instr);
    return &intrin->def;
}

void emit_store_global(nir_builder *b, nir_def *val, nir_def *addr, uint32_t align) {
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_store_global);
    intrin->num_components = val->num_components;
    intrin->src[0] = nir_src_for_ssa(val);
    intrin->src[1] = nir_src_for_ssa(addr);
    nir_intrinsic_set_write_mask(intrin, (1u << val->num_components) - 1u);
    nir_intrinsic_set_align_mul(intrin, align > 0 ? align : (val->bit_size / 8));
    nir_intrinsic_set_align_offset(intrin, 0);
    nir_builder_instr_insert(b, &intrin->instr);
}

nir_def *emit_load_shared(nir_builder *b, unsigned comps, unsigned bit_size,
                          nir_def *offset, uint32_t align) {
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_load_shared);
    intrin->num_components = static_cast<uint8_t>(comps);
    intrin->src[0] = nir_src_for_ssa(offset);
    nir_intrinsic_set_base(intrin, 0);
    nir_intrinsic_set_align_mul(intrin, align > 0 ? align : (bit_size / 8));
    nir_intrinsic_set_align_offset(intrin, 0);
    nir_def_init(&intrin->instr, &intrin->def, comps, bit_size);
    nir_builder_instr_insert(b, &intrin->instr);
    return &intrin->def;
}

void emit_store_shared(nir_builder *b, nir_def *val, nir_def *offset, uint32_t align) {
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_store_shared);
    intrin->num_components = val->num_components;
    intrin->src[0] = nir_src_for_ssa(val);
    intrin->src[1] = nir_src_for_ssa(offset);
    nir_intrinsic_set_base(intrin, 0);
    nir_intrinsic_set_write_mask(intrin, (1u << val->num_components) - 1u);
    nir_intrinsic_set_align_mul(intrin, align > 0 ? align : (val->bit_size / 8));
    nir_intrinsic_set_align_offset(intrin, 0);
    nir_builder_instr_insert(b, &intrin->instr);
}

nir_def *emit_load_scratch(nir_builder *b, unsigned comps, unsigned bit_size,
                           nir_def *offset, uint32_t align) {
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_load_scratch);
    intrin->num_components = static_cast<uint8_t>(comps);
    intrin->src[0] = nir_src_for_ssa(offset);
    nir_intrinsic_set_align_mul(intrin, align > 0 ? align : (bit_size / 8));
    nir_intrinsic_set_align_offset(intrin, 0);
    nir_def_init(&intrin->instr, &intrin->def, comps, bit_size);
    nir_builder_instr_insert(b, &intrin->instr);
    return &intrin->def;
}

void emit_store_scratch(nir_builder *b, nir_def *val, nir_def *offset, uint32_t align) {
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_store_scratch);
    intrin->num_components = val->num_components;
    intrin->src[0] = nir_src_for_ssa(val);
    intrin->src[1] = nir_src_for_ssa(offset);
    nir_intrinsic_set_write_mask(intrin, (1u << val->num_components) - 1u);
    nir_intrinsic_set_align_mul(intrin, align > 0 ? align : (val->bit_size / 8));
    nir_intrinsic_set_align_offset(intrin, 0);
    nir_builder_instr_insert(b, &intrin->instr);
}

nir_def *emit_atomic_op(nir_builder *b, bool is_shared, nir_atomic_op aop,
                        nir_def *addr, nir_def *val) {
    const nir_intrinsic_op op = is_shared ? nir_intrinsic_shared_atomic
                                          : nir_intrinsic_global_atomic;
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, op);
    intrin->src[0] = nir_src_for_ssa(addr);
    intrin->src[1] = nir_src_for_ssa(val);
    nir_intrinsic_set_atomic_op(intrin, aop);
    if (is_shared) {
        nir_intrinsic_set_base(intrin, 0);
    }
    nir_def_init(&intrin->instr, &intrin->def, 1, val->bit_size);
    nir_builder_instr_insert(b, &intrin->instr);
    return &intrin->def;
}

nir_def *emit_atomic_cmpxchg(nir_builder *b, bool is_shared,
                             nir_def *addr, nir_def *cmp, nir_def *newv) {
    const nir_intrinsic_op op = is_shared ? nir_intrinsic_shared_atomic_swap
                                          : nir_intrinsic_global_atomic_swap;
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, op);
    intrin->src[0] = nir_src_for_ssa(addr);
    intrin->src[1] = nir_src_for_ssa(cmp);
    intrin->src[2] = nir_src_for_ssa(newv);
    nir_intrinsic_set_atomic_op(intrin, nir_atomic_op_cmpxchg);
    if (is_shared) {
        nir_intrinsic_set_base(intrin, 0);
    }
    nir_def_init(&intrin->instr, &intrin->def, 1, newv->bit_size);
    nir_builder_instr_insert(b, &intrin->instr);
    return &intrin->def;
}

void emit_barrier(nir_builder *b, mesa_scope exec_scope, mesa_scope mem_scope,
                  nir_variable_mode mem_modes) {
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_barrier);
    nir_intrinsic_set_execution_scope(intrin, exec_scope);
    nir_intrinsic_set_memory_scope(intrin, mem_scope);
    nir_intrinsic_set_memory_semantics(
        intrin, static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL | NIR_MEMORY_MAKE_AVAILABLE | NIR_MEMORY_MAKE_VISIBLE));
    nir_intrinsic_set_memory_modes(intrin, mem_modes);
    nir_builder_instr_insert(b, &intrin->instr);
}

void emit_demote(nir_builder *b) {
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, nir_intrinsic_demote);
    nir_builder_instr_insert(b, &intrin->instr);
}

nir_def *emit_subgroup_scan_reduce(nir_builder *b, nir_intrinsic_op op,
                                   nir_op red_op, nir_def *src) {
    // NAK scan/reduce supports 32/64-bit integer and 16/32-bit float; widen 8/16-bit ints.
    const unsigned orig_bits = src->bit_size;
    const bool is_int_narrow = (orig_bits < 32) &&
                               (red_op == nir_op_iadd || red_op == nir_op_imul ||
                                red_op == nir_op_imin || red_op == nir_op_imax ||
                                red_op == nir_op_umin || red_op == nir_op_umax ||
                                red_op == nir_op_iand || red_op == nir_op_ior ||
                                red_op == nir_op_ixor);
    nir_def *work = src;
    if (is_int_narrow) {
        const bool is_signed = (red_op == nir_op_imin || red_op == nir_op_imax);
        work = is_signed ? nir_i2i32(b, src) : nir_u2u32(b, src);
    }

    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, op);
    intrin->num_components = work->num_components;
    intrin->src[0] = nir_src_for_ssa(work);
    nir_intrinsic_set_reduction_op(intrin, red_op);
    if (op == nir_intrinsic_reduce) {
        nir_intrinsic_set_cluster_size(intrin, 0);
    }
    nir_def_init(&intrin->instr, &intrin->def, work->num_components, work->bit_size);
    nir_builder_instr_insert(b, &intrin->instr);

    nir_def *res = &intrin->def;
    if (is_int_narrow) {
        res = nir_u2uN(b, res, orig_bits);
    }
    return res;
}

nir_def *emit_shuffle(nir_builder *b, nir_intrinsic_op op, nir_def *val, nir_def *idx) {
    const unsigned orig_bits = val->bit_size;
    nir_def *w = (orig_bits < 32) ? nir_u2u32(b, val) : val;
    nir_def *i32 = (idx->bit_size != 32) ? nir_u2u32(b, idx) : idx;
    nir_intrinsic_instr *intrin = nir_intrinsic_instr_create(b->shader, op);
    intrin->num_components = w->num_components;
    intrin->src[0] = nir_src_for_ssa(w);
    intrin->src[1] = nir_src_for_ssa(i32);
    nir_def_init(&intrin->instr, &intrin->def, w->num_components, w->bit_size);
    nir_builder_instr_insert(b, &intrin->instr);
    nir_def *res = &intrin->def;
    if (orig_bits < 32) {
        res = nir_u2uN(b, res, orig_bits);
    }
    return res;
}

nir_def *resize_vec(nir_builder *b, nir_def *v, unsigned target_comps) {
    if (v->num_components == target_comps) {
        return v;
    }
    if (v->num_components > target_comps) {
        return nir_trim_vector(b, v, target_comps);
    }
    return nir_pad_vector_imm_int(b, v, 0, target_comps);
}

nir_def *coerce_bits(nir_builder *b, nir_def *v, unsigned target_bits, bool is_signed) {
    if (v->bit_size == target_bits) {
        return v;
    }
    if (target_bits == 1) {
        return nir_ine_imm(b, v, 0);
    }
    if (v->bit_size == 1) {
        return nir_b2iN(b, v, target_bits);
    }
    return is_signed ? nir_i2iN(b, v, target_bits) : nir_u2uN(b, v, target_bits);
}

nir_def *make_zero_def(nir_builder *b, const AirModule &mod, uint32_t ty_id) {
    const unsigned comps = value_num_components(mod, ty_id);
    const unsigned bits = scalar_bit_size(mod, ty_id);
    nir_const_value cv[16] = {};
    return nir_build_imm(b, comps, bits, cv);
}

struct AggValue {
    std::vector<nir_def *> fields;
};

struct AirToNirConverter {
    const AirModule &mod;
    const AirEntryPoint &ep;
    const AirFunction &fn;
    const NVAirCompileOptions *opts;
    nir_shader *nir;
    nir_builder b;
    NVAirReflection &refl;
    std::string &err;

    bool multi_block = false;
    std::unordered_map<uint32_t, nir_def *> ssa_map;
    std::unordered_map<uint32_t, AggValue> agg_map;
    std::unordered_map<uint32_t, nir_variable *> cross_vars;
    std::unordered_map<uint32_t, std::vector<nir_variable *>> cross_agg_vars;
    std::unordered_map<uint32_t, uint32_t> ptr_addrspace;
    std::unordered_map<uint32_t, uint32_t> handle_tex_slot;
    std::unordered_map<uint32_t, uint32_t> handle_samp_slot;
    std::unordered_map<uint32_t, nir_variable *> local_alloca_vars;
    std::unordered_map<uint32_t, uint32_t> shared_global_offsets;
    std::unordered_map<uint32_t, nir_variable *> out_vars;
    uint32_t scratch_cursor = 0;

    AirToNirConverter(
        const AirModule &m,
        const AirEntryPoint &e,
        const AirFunction &f,
        const NVAirCompileOptions *o,
        nir_shader *s,
        nir_function_impl *impl,
        NVAirReflection &r,
        std::string &er)
        : mod(m), ep(e), fn(f), opts(o), nir(s), b(nir_builder_create(impl)), refl(r), err(er) {
        b.cursor = nir_after_block(nir_start_block(impl));
        multi_block = fn.blocks.size() > 1;
    }

    uint32_t get_ptr_space(uint32_t vid) const {
        auto it = ptr_addrspace.find(vid);
        if (it != ptr_addrspace.end()) {
            return it->second;
        }
        const AirValue *v = get_value(mod, &fn, vid);
        if (!v) {
            return kAddrSpaceDevice;
        }
        if (v->type_id < mod.types.size()) {
            const AirType &t = mod.types[v->type_id];
            if (t.kind == TypeKind::Pointer || t.kind == TypeKind::OpaquePointer) {
                return t.addrspace;
            }
        }
        return v->addrspace;
    }

    nir_def *materialize_const(const AirValue &v) {
        const unsigned comps = value_num_components(mod, v.type_id);
        const unsigned bits = scalar_bit_size(mod, v.type_id);

        if (v.kind == ValueKind::ConstNull || v.kind == ValueKind::ConstUndef) {
            return make_zero_def(&b, mod, v.type_id);
        }
        if (v.kind == ValueKind::ConstInt) {
            return nir_imm_intN_t(&b, static_cast<int64_t>(v.int_val), bits);
        }
        if (v.kind == ValueKind::ConstFloat) {
            nir_const_value cv = {};
            if (bits == 16) {
                cv.u16 = static_cast<uint16_t>(v.float_bits & 0xFFFFu);
            } else if (bits == 32) {
                cv.u32 = static_cast<uint32_t>(v.float_bits & 0xFFFFFFFFu);
            } else {
                cv.u64 = v.float_bits;
            }
            return nir_build_imm(&b, 1, bits, &cv);
        }
        if (v.kind == ValueKind::ConstData) {
            nir_const_value cv[16] = {};
            const unsigned n = std::min<unsigned>(comps, 16u);
            for (unsigned i = 0; i < n; ++i) {
                const uint64_t raw = (i < v.data_elems.size()) ? v.data_elems[i] : 0ULL;
                if (bits == 1) cv[i].b = (raw != 0);
                else if (bits == 8) cv[i].u8 = static_cast<uint8_t>(raw);
                else if (bits == 16) cv[i].u16 = static_cast<uint16_t>(raw);
                else if (bits == 32) cv[i].u32 = static_cast<uint32_t>(raw);
                else cv[i].u64 = raw;
            }
            return nir_build_imm(&b, n, bits, cv);
        }
        if (v.kind == ValueKind::ConstAggregate && !v.elements.empty()) {
            nir_def *ch[16] = {};
            const unsigned n = std::min<unsigned>(static_cast<unsigned>(v.elements.size()), 16u);
            for (unsigned i = 0; i < n; ++i) {
                ch[i] = get_val(v.elements[i]);
            }
            return nir_vec(&b, ch, n);
        }
        if (v.kind == ValueKind::GlobalVar) {
            // Check function constant specialization first.
            auto fcit = mod.func_const_globals.find(
                static_cast<uint32_t>(&v - mod.values.data()));
            if (fcit != mod.func_const_globals.end()) {
                return lookup_function_constant(fcit->second, v.global_elem_type);
            }
            if (v.addrspace == kAddrSpaceThreadgroup) {
                const uint32_t gid = static_cast<uint32_t>(&v - mod.values.data());
                auto sit = shared_global_offsets.find(gid);
                if (sit == shared_global_offsets.end()) {
                    const uint64_t align = std::max<uint64_t>(4, mod.type_align_bytes(v.global_elem_type));
                    const uint64_t sz = std::max<uint64_t>(4, mod.type_size_bytes(v.global_elem_type));
                    const uint32_t off = static_cast<uint32_t>((nir->info.shared_size + align - 1) & ~(align - 1));
                    nir->info.shared_size = off + static_cast<uint32_t>(sz);
                    shared_global_offsets[gid] = off;
                    return nir_imm_int(&b, static_cast<int>(off));
                }
                return nir_imm_int(&b, static_cast<int>(sit->second));
            }
            return nir_imm_int64(&b, 0);
        }
        if (v.kind == ValueKind::ConstExpr) {
            if (v.expr_op == 11 && v.expr_operands.size() >= 3) { // CE_CAST
                nir_def *src = get_val(v.expr_operands[2]);
                return lower_cast(static_cast<CastKind>(v.expr_operands[0]), src, v.type_id);
            }
            if ((v.expr_op == 12 || v.expr_op == 20 || v.expr_op == 26) && v.expr_operands.size() >= 2) {
                // Constant GEP: return base pointer offset.
                const size_t base_idx = (v.expr_op == 12 || v.expr_op == 20) ? 1 : 0;
                if (base_idx < v.expr_operands.size()) {
                    return get_val(v.expr_operands[base_idx]);
                }
            }
        }
        return make_zero_def(&b, mod, v.type_id);
    }

    nir_def *lookup_function_constant(uint32_t fc_index, uint32_t elem_ty) {
        const unsigned comps = value_num_components(mod, elem_ty);
        const unsigned bits = scalar_bit_size(mod, elem_ty);
        nir_const_value cv[16] = {};
        if (opts && opts->function_constants) {
            for (uint32_t i = 0; i < opts->num_function_constants; ++i) {
                if (opts->function_constants[i].index == fc_index) {
                    const uint8_t *p = opts->function_constants[i].data;
                    const uint32_t sz = opts->function_constants[i].byte_size;
                    const unsigned elem_bytes = (bits + 7u) / 8u;
                    for (unsigned c = 0; c < comps && c < 16; ++c) {
                        uint64_t raw = 0;
                        if ((c + 1) * elem_bytes <= sz && elem_bytes <= 8) {
                            std::memcpy(&raw, p + c * elem_bytes, elem_bytes);
                        }
                        if (bits == 1) cv[c].b = (raw != 0);
                        else if (bits == 8) cv[c].u8 = static_cast<uint8_t>(raw);
                        else if (bits == 16) cv[c].u16 = static_cast<uint16_t>(raw);
                        else if (bits == 32) cv[c].u32 = static_cast<uint32_t>(raw);
                        else cv[c].u64 = raw;
                    }
                    break;
                }
            }
        }
        return nir_build_imm(&b, comps, bits, cv);
    }

    nir_def *get_val(uint32_t vid) {
        auto it = ssa_map.find(vid);
        if (it != ssa_map.end() && it->second) {
            return it->second;
        }
        auto vit = cross_vars.find(vid);
        if (vit != cross_vars.end()) {
            return nir_load_var(&b, vit->second);
        }
        const AirValue *v = get_value(mod, &fn, vid);
        if (!v) {
            return nir_imm_int(&b, 0);
        }
        return materialize_const(*v);
    }

    AggValue get_agg_val(uint32_t vid) {
        auto it = agg_map.find(vid);
        if (it != agg_map.end()) {
            return it->second;
        }
        auto vit = cross_agg_vars.find(vid);
        if (vit != cross_agg_vars.end()) {
            AggValue av;
            for (nir_variable *var : vit->second) {
                av.fields.push_back(nir_load_var(&b, var));
            }
            return av;
        }
        const AirValue *v = get_value(mod, &fn, vid);
        AggValue av;
        if (v && v->type_id < mod.types.size()) {
            const AirType &t = mod.types[v->type_id];
            if (t.kind == TypeKind::Struct) {
                for (size_t i = 0; i < t.fields.size(); ++i) {
                    if (v->kind == ValueKind::ConstAggregate && i < v->elements.size()) {
                        av.fields.push_back(get_val(v->elements[i]));
                    } else {
                        av.fields.push_back(make_zero_def(&b, mod, t.fields[i]));
                    }
                }
                return av;
            }
            if (t.kind == TypeKind::Array) {
                const uint64_t n = std::min<uint64_t>(t.num_elems, 64);
                for (uint64_t i = 0; i < n; ++i) {
                    if (v->kind == ValueKind::ConstAggregate && i < v->elements.size()) {
                        av.fields.push_back(get_val(v->elements[static_cast<size_t>(i)]));
                    } else {
                        av.fields.push_back(make_zero_def(&b, mod, t.elem_type));
                    }
                }
                return av;
            }
        }
        av.fields.push_back(get_val(vid));
        return av;
    }

    void bind_val(uint32_t vid, nir_def *def) {
        if (!multi_block) {
            ssa_map[vid] = def;
            return;
        }
        auto vit = cross_vars.find(vid);
        if (vit != cross_vars.end()) {
            nir_store_var(&b, vit->second, def, (1u << def->num_components) - 1u);
        } else {
            ssa_map[vid] = def;
        }
    }

    void bind_agg(uint32_t vid, const AggValue &av) {
        if (!multi_block) {
            agg_map[vid] = av;
            return;
        }
        auto vit = cross_agg_vars.find(vid);
        if (vit != cross_agg_vars.end()) {
            for (size_t i = 0; i < av.fields.size() && i < vit->second.size(); ++i) {
                nir_store_var(&b, vit->second[i], av.fields[i],
                              (1u << av.fields[i]->num_components) - 1u);
            }
        } else {
            agg_map[vid] = av;
        }
    }

    void create_cross_var(uint32_t vid, uint32_t ty_id) {
        if (ty_id >= mod.types.size()) {
            return;
        }
        const AirType &t = mod.types[ty_id];
        if (t.kind == TypeKind::Void) {
            return;
        }
        if (t.kind == TypeKind::Struct) {
            if (cross_agg_vars.count(vid)) {
                return;
            }
            std::vector<nir_variable *> vars;
            for (size_t i = 0; i < t.fields.size(); ++i) {
                nir_variable *v = nir_local_variable_create(
                    b.impl, air_type_to_glsl(mod, t.fields[i]), "agg_tmp");
                nir_def *z = make_zero_def(&b, mod, t.fields[i]);
                nir_store_var(&b, v, z, (1u << z->num_components) - 1u);
                vars.push_back(v);
            }
            cross_agg_vars[vid] = std::move(vars);
            return;
        }
        if (cross_vars.count(vid)) {
            return;
        }
        nir_variable *v = nir_local_variable_create(b.impl, air_type_to_glsl(mod, ty_id), "ssa_tmp");
        nir_def *z = make_zero_def(&b, mod, ty_id);
        nir_store_var(&b, v, z, (1u << z->num_components) - 1u);
        cross_vars[vid] = v;
    }

    void populate_entry_args() {
        refl.stage = ep.stage;
        std::memcpy(refl.air_version, ep.air_version, sizeof(refl.air_version));
        std::memcpy(refl.metal_version, ep.metal_version, sizeof(refl.metal_version));
        std::snprintf(refl.entry_name, sizeof(refl.entry_name), "%s", ep.name.c_str());
        std::memcpy(refl.workgroup_size, ep.workgroup_size, sizeof(refl.workgroup_size));
        refl.has_fixed_workgroup_size = ep.has_fixed_workgroup_size;
        refl.max_vertices = ep.max_vertices;
        refl.max_primitives = ep.max_primitives;

        std::unordered_map<uint32_t, const AirArgDesc *> by_arg;
        for (const auto &ad : ep.args) {
            by_arg[ad.arg_index] = &ad;
        }

        for (uint32_t i = 0; i < fn.arg_vals.size(); ++i) {
            const uint32_t vid = fn.arg_vals[i];
            const AirValue *av = get_value(mod, &fn, vid);
            const uint32_t ty_id = av ? av->type_id : kInvalidId;
            const unsigned comps = value_num_components(mod, ty_id);
            const unsigned bits = scalar_bit_size(mod, ty_id);

            const AirArgDesc *ad = by_arg.count(i) ? by_arg[i] : nullptr;
            ArgSemantic sem = ad ? ad->semantic : ArgSemantic::Unknown;
            uint32_t loc = ad ? ad->location_index : i;

            if (sem == ArgSemantic::Unknown && ty_id < mod.types.size()) {
                const AirType &t = mod.types[ty_id];
                if (t.kind == TypeKind::Pointer || t.kind == TypeKind::OpaquePointer) {
                    if (is_handle_pointer_type(mod, ty_id)) {
                        sem = (t.addrspace == kAddrSpaceConstant) ? ArgSemantic::Sampler
                                                                  : ArgSemantic::Texture;
                    } else if (t.addrspace == kAddrSpaceThreadgroup) {
                        sem = ArgSemantic::Threadgroup;
                    } else {
                        sem = ArgSemantic::Buffer;
                    }
                }
            }

            nir_def *arg_def = nullptr;
            switch (sem) {
            case ArgSemantic::Buffer:
            case ArgSemantic::IndirectBuffer: {
                const uint32_t slot = std::min<uint32_t>(loc, NV_ROOT_CBUF_MAX_BUFFERS - 1);
                const uint32_t off = NV_ROOT_CBUF_BUFFERS_OFFSET + slot * 8u;
                arg_def = emit_ldc(&b, 1, 64, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, static_cast<int>(off)), 8);
                ptr_addrspace[vid] = ad && ad->address_space ? ad->address_space : kAddrSpaceDevice;
                if (refl.num_bindings < NVAIR_MAX_BINDINGS) {
                    NVAirBinding &rb = refl.bindings[refl.num_bindings++];
                    rb.kind = (sem == ArgSemantic::IndirectBuffer)
                                  ? NVAIR_BINDING_INDIRECT_BUFFER
                                  : NVAIR_BINDING_BUFFER;
                    rb.access = ad ? ad->access : NVAIR_ACCESS_READ_WRITE;
                    rb.slot = slot;
                    rb.array_size = ad ? ad->array_size : 1;
                    rb.address_space = ptr_addrspace[vid];
                    rb.elem_size = ad ? ad->elem_size : 0;
                    rb.arg_index = i;
                    if (ad) {
                        std::snprintf(rb.name, sizeof(rb.name), "%s", ad->name.c_str());
                    }
                }
                break;
            }
            case ArgSemantic::Texture: {
                const uint32_t slot = std::min<uint32_t>(loc, NV_ROOT_CBUF_MAX_TEXTURES - 1);
                const uint32_t off = NV_ROOT_CBUF_TEXTURES_OFFSET + slot * 4u;
                arg_def = emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, static_cast<int>(off)), 4);
                handle_tex_slot[vid] = slot;
                if (refl.num_bindings < NVAIR_MAX_BINDINGS) {
                    NVAirBinding &rb = refl.bindings[refl.num_bindings++];
                    rb.kind = NVAIR_BINDING_TEXTURE;
                    rb.access = ad ? ad->access : NVAIR_ACCESS_SAMPLE;
                    rb.slot = slot;
                    rb.array_size = ad ? ad->array_size : 1;
                    rb.address_space = kAddrSpaceDevice;
                    rb.arg_index = i;
                    if (ad) {
                        std::snprintf(rb.name, sizeof(rb.name), "%s", ad->name.c_str());
                    }
                }
                break;
            }
            case ArgSemantic::Sampler: {
                const uint32_t slot = std::min<uint32_t>(loc, NV_ROOT_CBUF_MAX_SAMPLERS - 1);
                const uint32_t off = NV_ROOT_CBUF_SAMPLERS_OFFSET + slot * 4u;
                arg_def = emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, static_cast<int>(off)), 4);
                handle_samp_slot[vid] = slot;
                if (refl.num_bindings < NVAIR_MAX_BINDINGS) {
                    NVAirBinding &rb = refl.bindings[refl.num_bindings++];
                    rb.kind = NVAIR_BINDING_SAMPLER;
                    rb.access = NVAIR_ACCESS_READ;
                    rb.slot = slot;
                    rb.array_size = ad ? ad->array_size : 1;
                    rb.address_space = kAddrSpaceConstant;
                    rb.arg_index = i;
                    if (ad) {
                        std::snprintf(rb.name, sizeof(rb.name), "%s", ad->name.c_str());
                    }
                }
                break;
            }
            case ArgSemantic::Threadgroup: {
                const uint32_t slot = std::min<uint32_t>(loc, NV_ROOT_CBUF_MAX_TG_BUFFERS - 1);
                const uint32_t off = NV_ROOT_CBUF_TG_OFFSETS_OFFSET + slot * 4u;
                arg_def = emit_ldc(&b, 1, 32, NV_ROOT_CBUF_INDEX, nir_imm_int(&b, static_cast<int>(off)), 4);
                ptr_addrspace[vid] = kAddrSpaceThreadgroup;
                if (refl.num_bindings < NVAIR_MAX_BINDINGS) {
                    NVAirBinding &rb = refl.bindings[refl.num_bindings++];
                    rb.kind = NVAIR_BINDING_THREADGROUP;
                    rb.access = NVAIR_ACCESS_READ_WRITE;
                    rb.slot = slot;
                    rb.array_size = 1;
                    rb.address_space = kAddrSpaceThreadgroup;
                    rb.arg_index = i;
                    if (ad) {
                        std::snprintf(rb.name, sizeof(rb.name), "%s", ad->name.c_str());
                    }
                }
                break;
            }
            case ArgSemantic::ThreadPosInGrid:
                arg_def = coerce_bits(&b, resize_vec(&b, nir_load_global_invocation_id(&b, 32), comps), bits, false);
                break;
            case ArgSemantic::ThreadPosInThreadgroup:
                arg_def = coerce_bits(&b, resize_vec(&b, nir_load_local_invocation_id(&b), comps), bits, false);
                break;
            case ArgSemantic::ThreadgroupPosInGrid:
                arg_def = coerce_bits(&b, resize_vec(&b, nir_load_workgroup_id(&b), comps), bits, false);
                break;
            case ArgSemantic::ThreadIndexInThreadgroup:
                arg_def = coerce_bits(&b, nir_load_local_invocation_index(&b), bits, false);
                break;
            case ArgSemantic::ThreadIndexInSimdgroup:
                arg_def = coerce_bits(&b, nir_load_subgroup_invocation(&b), bits, false);
                break;
            case ArgSemantic::SimdgroupIndexInThreadgroup:
                arg_def = coerce_bits(&b, nir_load_subgroup_id(&b), bits, false);
                break;
            case ArgSemantic::ThreadsPerSimdgroup:
                arg_def = nir_imm_intN_t(&b, 32, bits);
                break;
            case ArgSemantic::SimdgroupsPerThreadgroup:
                arg_def = coerce_bits(&b, nir_load_num_subgroups(&b), bits, false);
                break;
            case ArgSemantic::ThreadsPerGrid: {
                nir_def *g = emit_ldc(&b, 3, 32, NV_ROOT_CBUF_INDEX,
                                      nir_imm_int(&b, static_cast<int>(NV_ROOT_CBUF_GRID_THREADS_OFFSET)), 4);
                arg_def = coerce_bits(&b, resize_vec(&b, g, comps), bits, false);
                break;
            }
            case ArgSemantic::ThreadgroupsPerGrid: {
                nir_def *g = emit_ldc(&b, 3, 32, NV_ROOT_CBUF_INDEX,
                                      nir_imm_int(&b, static_cast<int>(NV_ROOT_CBUF_GRID_GROUPS_OFFSET)), 4);
                arg_def = coerce_bits(&b, resize_vec(&b, g, comps), bits, false);
                break;
            }
            case ArgSemantic::ThreadsPerThreadgroup: {
                nir_def *g = emit_ldc(&b, 3, 32, NV_ROOT_CBUF_INDEX,
                                      nir_imm_int(&b, static_cast<int>(NV_ROOT_CBUF_TG_THREADS_OFFSET)), 4);
                arg_def = coerce_bits(&b, resize_vec(&b, g, comps), bits, false);
                break;
            }
            case ArgSemantic::VertexId:
                arg_def = coerce_bits(&b, nir_load_vertex_id(&b), bits, false);
                break;
            case ArgSemantic::InstanceId:
                arg_def = coerce_bits(&b, nir_load_instance_id(&b), bits, false);
                break;
            case ArgSemantic::BaseVertex:
                arg_def = coerce_bits(&b, nir_load_base_vertex(&b), bits, false);
                break;
            case ArgSemantic::BaseInstance:
                arg_def = coerce_bits(&b, nir_load_base_instance(&b), bits, false);
                break;
            case ArgSemantic::FrontFacing:
                arg_def = coerce_bits(&b, nir_load_front_face(&b, 1), bits, false);
                break;
            case ArgSemantic::SampleId:
                arg_def = coerce_bits(&b, nir_load_sample_id(&b), bits, false);
                break;
            case ArgSemantic::SampleMask:
                arg_def = coerce_bits(&b, nir_load_sample_mask_in(&b), bits, false);
                break;
            case ArgSemantic::PrimitiveId:
                arg_def = coerce_bits(&b, nir_load_primitive_id(&b), bits, false);
                break;
            case ArgSemantic::Position: {
                if (ep.stage == NVAIR_STAGE_FRAGMENT) {
                    nir_variable *v = nir_variable_create(
                        nir, nir_var_shader_in, glsl_vec4_type(), "frag_pos");
                    v->data.location = VARYING_SLOT_POS;
                    v->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
                    arg_def = resize_vec(&b, nir_load_var(&b, v), comps);
                } else {
                    arg_def = make_zero_def(&b, mod, ty_id);
                }
                break;
            }
            case ArgSemantic::PointCoord: {
                nir_variable *v = nir_variable_create(
                    nir, nir_var_shader_in, glsl_vec2_type(), "point_coord");
                v->data.location = VARYING_SLOT_PNTC;
                arg_def = resize_vec(&b, nir_load_var(&b, v), comps);
                break;
            }
            case ArgSemantic::Layer: {
                nir_variable *v = nir_variable_create(
                    nir, nir_var_shader_in, glsl_uint_type(), "layer");
                v->data.location = VARYING_SLOT_LAYER;
                v->data.interpolation = INTERP_MODE_FLAT;
                arg_def = coerce_bits(&b, nir_load_var(&b, v), bits, false);
                break;
            }
            case ArgSemantic::ViewportIndex: {
                nir_variable *v = nir_variable_create(
                    nir, nir_var_shader_in, glsl_uint_type(), "viewport");
                v->data.location = VARYING_SLOT_VIEWPORT;
                v->data.interpolation = INTERP_MODE_FLAT;
                arg_def = coerce_bits(&b, nir_load_var(&b, v), bits, false);
                break;
            }
            case ArgSemantic::StageInput: {
                if (ad && ad->unused) {
                    arg_def = make_zero_def(&b, mod, ty_id);
                } else {
                    const uint32_t uloc = ad ? ad->user_loc : 0;
                    const glsl_type *gt = air_type_to_glsl(mod, ty_id);
                    nir_variable *v = nir_variable_create(
                        nir, nir_var_shader_in, gt, ad && !ad->name.empty() ? ad->name.c_str() : "in");
                    if (ep.stage == NVAIR_STAGE_VERTEX) {
                        v->data.location = VERT_ATTRIB_GENERIC0 + uloc;
                    } else {
                        v->data.location = VARYING_SLOT_VAR0 + uloc;
                        if (ad && ad->interp == NVAIR_INTERP_FLAT) {
                            v->data.interpolation = INTERP_MODE_FLAT;
                        } else if (ad && ad->interp == NVAIR_INTERP_NOPERSPECTIVE) {
                            v->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
                        } else if (!is_float_type(mod, ty_id)) {
                            v->data.interpolation = INTERP_MODE_FLAT;
                        } else {
                            v->data.interpolation = INTERP_MODE_SMOOTH;
                        }
                    }
                    arg_def = nir_load_var(&b, v);
                    if (refl.num_stage_ios < NVAIR_MAX_STAGE_IOS) {
                        NVAirStageIO &io = refl.stage_ios[refl.num_stage_ios++];
                        io.semantic_slot = static_cast<uint32_t>(v->data.location);
                        io.user_location = uloc;
                        io.components = comps;
                        io.interp = ad ? ad->interp : NVAIR_INTERP_SMOOTH;
                        io.is_output = false;
                        if (ad) {
                            std::snprintf(io.name, sizeof(io.name), "%s", ad->name.c_str());
                        }
                    }
                }
                break;
            }
            default:
                arg_def = make_zero_def(&b, mod, ty_id);
                break;
            }

            if (multi_block) {
                create_cross_var(vid, ty_id);
                // Keep argument SSA in cross_vars so every block sees it cleanly.
                auto vit = cross_vars.find(vid);
                if (vit != cross_vars.end()) {
                    nir_store_var(&b, vit->second, arg_def, (1u << arg_def->num_components) - 1u);
                }
            }
            ssa_map[vid] = arg_def;
        }
    }

    nir_variable *get_or_create_output_var(uint32_t out_idx, uint32_t val_ty) {
        auto it = out_vars.find(out_idx);
        if (it != out_vars.end()) {
            return it->second;
        }
        const AirOutDesc *od = (out_idx < ep.outputs.size()) ? &ep.outputs[out_idx] : nullptr;
        OutSemantic sem = od ? od->semantic : OutSemantic::Unknown;
        if (sem == OutSemantic::Unknown) {
            if (ep.stage == NVAIR_STAGE_VERTEX) {
                sem = (out_idx == 0) ? OutSemantic::Position : OutSemantic::UserOutput;
            } else if (ep.stage == NVAIR_STAGE_FRAGMENT) {
                sem = OutSemantic::RenderTarget;
            }
        }

        const glsl_type *gt = air_type_to_glsl(mod, val_ty);
        int location = VARYING_SLOT_VAR0;
        const char *name = (od && !od->name.empty()) ? od->name.c_str() : "out";

        switch (sem) {
        case OutSemantic::Position:
            gt = glsl_vec4_type();
            location = VARYING_SLOT_POS;
            name = "pos";
            break;
        case OutSemantic::PointSize:
            gt = glsl_float_type();
            location = VARYING_SLOT_PSIZ;
            name = "psiz";
            break;
        case OutSemantic::Layer:
            gt = glsl_uint_type();
            location = VARYING_SLOT_LAYER;
            name = "layer";
            break;
        case OutSemantic::ViewportIndex:
            gt = glsl_uint_type();
            location = VARYING_SLOT_VIEWPORT;
            name = "viewport";
            break;
        case OutSemantic::RenderTarget:
            location = FRAG_RESULT_DATA0 + static_cast<int>(od ? od->index : out_idx);
            break;
        case OutSemantic::Depth:
            gt = glsl_float_type();
            location = FRAG_RESULT_DEPTH;
            refl.writes_depth = true;
            break;
        case OutSemantic::SampleMask:
            gt = glsl_uint_type();
            location = FRAG_RESULT_SAMPLE_MASK;
            break;
        case OutSemantic::ClipDistance:
            location = VARYING_SLOT_CLIP_DIST0;
            break;
        case OutSemantic::UserOutput:
        default:
            location = VARYING_SLOT_VAR0 + static_cast<int>(od ? od->user_loc : out_idx);
            break;
        }

        nir_variable *v = nir_variable_create(nir, nir_var_shader_out, gt, name);
        v->data.location = location;
        out_vars[out_idx] = v;

        if (refl.num_stage_ios < NVAIR_MAX_STAGE_IOS) {
            NVAirStageIO &io = refl.stage_ios[refl.num_stage_ios++];
            io.semantic_slot = static_cast<uint32_t>(location);
            io.user_location = od ? od->user_loc : out_idx;
            io.components = glsl_get_vector_elements(gt);
            io.interp = NVAIR_INTERP_SMOOTH;
            io.is_output = true;
            std::snprintf(io.name, sizeof(io.name), "%s", name);
        }
        return v;
    }

    void emit_return_outputs(const AirInst &inst) {
        if (inst.operands.empty() || ep.stage == NVAIR_STAGE_COMPUTE ||
            ep.stage == NVAIR_STAGE_OBJECT || ep.stage == NVAIR_STAGE_MESH) {
            return;
        }
        const uint32_t rv = inst.operands[0];
        const AirValue *v = get_value(mod, &fn, rv);
        const uint32_t rty = v ? v->type_id : inst.type_id;
        if (rty < mod.types.size() && mod.types[rty].kind == TypeKind::Struct) {
            const AirType &st = mod.types[rty];
            AggValue av = get_agg_val(rv);
            for (uint32_t fi = 0; fi < st.fields.size() && fi < av.fields.size(); ++fi) {
                nir_variable *ov = get_or_create_output_var(fi, st.fields[fi]);
                nir_def *d = resize_vec(&b, av.fields[fi], glsl_get_vector_elements(ov->type));
                const unsigned dst_bits = glsl_get_bit_size(ov->type);
                if (d->bit_size != dst_bits) {
                    if (glsl_type_is_float(ov->type)) {
                        d = nir_f2fN(&b, d, dst_bits);
                    } else {
                        d = coerce_bits(&b, d, dst_bits, false);
                    }
                }
                nir_store_var(&b, ov, d, (1u << d->num_components) - 1u);
            }
        } else {
            nir_variable *ov = get_or_create_output_var(0, rty);
            nir_def *d = resize_vec(&b, get_val(rv), glsl_get_vector_elements(ov->type));
            const unsigned dst_bits = glsl_get_bit_size(ov->type);
            if (d->bit_size != dst_bits) {
                if (glsl_type_is_float(ov->type)) {
                    d = nir_f2fN(&b, d, dst_bits);
                } else {
                    d = coerce_bits(&b, d, dst_bits, false);
                }
            }
            nir_store_var(&b, ov, d, (1u << d->num_components) - 1u);
        }
    }

    nir_def *lower_binop(BinOpKind op, nir_def *lhs, nir_def *rhs) {
        switch (op) {
        case BinOpKind::Add:  return nir_iadd(&b, lhs, rhs);
        case BinOpKind::Sub:  return nir_isub(&b, lhs, rhs);
        case BinOpKind::Mul:  return nir_imul(&b, lhs, rhs);
        case BinOpKind::UDiv: return nir_udiv(&b, lhs, rhs);
        case BinOpKind::SDiv: return nir_idiv(&b, lhs, rhs);
        case BinOpKind::URem: return nir_umod(&b, lhs, rhs);
        case BinOpKind::SRem: return nir_irem(&b, lhs, rhs);
        case BinOpKind::Shl:  return nir_ishl(&b, lhs, coerce_bits(&b, rhs, 32, false));
        case BinOpKind::LShr: return nir_ushr(&b, lhs, coerce_bits(&b, rhs, 32, false));
        case BinOpKind::AShr: return nir_ishr(&b, lhs, coerce_bits(&b, rhs, 32, false));
        case BinOpKind::And:  return nir_iand(&b, lhs, rhs);
        case BinOpKind::Or:   return nir_ior(&b, lhs, rhs);
        case BinOpKind::Xor:  return nir_ixor(&b, lhs, rhs);
        case BinOpKind::FAdd: return nir_fadd(&b, lhs, rhs);
        case BinOpKind::FSub: return nir_fsub(&b, lhs, rhs);
        case BinOpKind::FMul: return nir_fmul(&b, lhs, rhs);
        case BinOpKind::FDiv: return nir_fdiv(&b, lhs, rhs);
        case BinOpKind::FRem: return nir_frem(&b, lhs, rhs);
        default:              return lhs;
        }
    }

    nir_def *lower_cast(CastKind ck, nir_def *src, uint32_t dst_ty) {
        const unsigned dst_bits = scalar_bit_size(mod, dst_ty);
        const unsigned dst_comps = value_num_components(mod, dst_ty);
        switch (ck) {
        case CastKind::Trunc:
            return coerce_bits(&b, src, dst_bits, false);
        case CastKind::ZExt:
            return coerce_bits(&b, src, dst_bits, false);
        case CastKind::SExt:
            return coerce_bits(&b, src, dst_bits, true);
        case CastKind::FPToUI:
            return nir_f2uN(&b, src, dst_bits);
        case CastKind::FPToSI:
            return nir_f2iN(&b, src, dst_bits);
        case CastKind::UIToFP:
            return nir_u2fN(&b, src, dst_bits);
        case CastKind::SIToFP:
            return nir_i2fN(&b, src, dst_bits);
        case CastKind::FPTrunc:
        case CastKind::FPExt:
            return nir_f2fN(&b, src, dst_bits);
        case CastKind::PtrToInt:
        case CastKind::IntToPtr:
        case CastKind::AddrSpaceCast:
            return coerce_bits(&b, src, dst_bits, false);
        case CastKind::BitCast: {
            if (src->num_components * src->bit_size == dst_comps * dst_bits) {
                return nir_bitcast_vector(&b, src, dst_bits);
            }
            return coerce_bits(&b, src, dst_bits, false);
        }
        default:
            return src;
        }
    }

    nir_def *lower_cmp(uint32_t pred, bool is_fcmp, nir_def *lhs, nir_def *rhs) {
        if (!is_fcmp) {
            switch (pred) {
            case 32: return nir_ieq(&b, lhs, rhs);
            case 33: return nir_ine(&b, lhs, rhs);
            case 34: return nir_ult(&b, rhs, lhs);
            case 35: return nir_uge(&b, lhs, rhs);
            case 36: return nir_ult(&b, lhs, rhs);
            case 37: return nir_uge(&b, rhs, lhs);
            case 38: return nir_ilt(&b, rhs, lhs);
            case 39: return nir_ige(&b, lhs, rhs);
            case 40: return nir_ilt(&b, lhs, rhs);
            case 41: return nir_ige(&b, rhs, lhs);
            default: return nir_ieq(&b, lhs, rhs);
            }
        }
        switch (pred) {
        case 0:  return nir_imm_bool(&b, false);
        case 1:  return nir_feq(&b, lhs, rhs);
        case 2:  return nir_flt(&b, rhs, lhs);
        case 3:  return nir_fge(&b, lhs, rhs);
        case 4:  return nir_flt(&b, lhs, rhs);
        case 5:  return nir_fge(&b, rhs, lhs);
        case 6:  return nir_fneu(&b, lhs, rhs);
        case 7:  return nir_iand(&b, nir_feq(&b, lhs, lhs), nir_feq(&b, rhs, rhs));
        case 8:  return nir_ior(&b, nir_fneu(&b, lhs, lhs), nir_fneu(&b, rhs, rhs));
        case 9:  return nir_fequ(&b, lhs, rhs);
        case 10: return nir_fltu(&b, rhs, lhs);
        case 11: return nir_fgeu(&b, lhs, rhs);
        case 12: return nir_fltu(&b, lhs, rhs);
        case 13: return nir_fgeu(&b, rhs, lhs);
        case 14: return nir_fneu(&b, lhs, rhs);
        case 15: return nir_imm_bool(&b, true);
        default: return nir_feq(&b, lhs, rhs);
        }
    }

    nir_def *lower_gep(const AirInst &inst) {
        const uint32_t base_vid = inst.operands[0];
        const uint32_t aspace = get_ptr_space(base_vid);
        ptr_addrspace[inst.result_val] = aspace;
        const unsigned ptr_bits = (aspace == kAddrSpaceThreadgroup || aspace == kAddrSpacePrivate) ? 32 : 64;

        nir_def *addr = coerce_bits(&b, get_val(base_vid), ptr_bits, false);
        uint32_t cur_ty = inst.explicit_type_id;

        for (size_t i = 1; i < inst.operands.size(); ++i) {
            const uint32_t idx_vid = inst.operands[i];
            if (i == 1) {
                const uint64_t stride = mod.type_size_bytes(cur_ty);
                if (stride > 0) {
                    nir_def *idx = coerce_bits(&b, get_val(idx_vid), ptr_bits, true);
                    nir_def *byte_off = (stride == 1)
                                            ? idx
                                            : nir_imul(&b, idx, nir_imm_intN_t(&b, static_cast<int64_t>(stride), ptr_bits));
                    addr = nir_iadd(&b, addr, byte_off);
                }
            } else if (cur_ty < mod.types.size()) {
                const AirType &t = mod.types[cur_ty];
                if (t.kind == TypeKind::Struct) {
                    const AirValue *iv = get_value(mod, &fn, idx_vid);
                    uint32_t field = 0;
                    if (iv && iv->kind == ValueKind::ConstInt) {
                        field = static_cast<uint32_t>(iv->int_val);
                    }
                    const uint64_t foff = mod.struct_field_offset(cur_ty, field);
                    if (foff > 0) {
                        addr = nir_iadd(&b, addr, nir_imm_intN_t(&b, static_cast<int64_t>(foff), ptr_bits));
                    }
                    cur_ty = (field < t.fields.size()) ? t.fields[field] : kInvalidId;
                } else if (t.kind == TypeKind::Array || t.kind == TypeKind::Vector) {
                    const uint64_t stride = mod.type_size_bytes(t.elem_type);
                    if (stride > 0) {
                        nir_def *idx = coerce_bits(&b, get_val(idx_vid), ptr_bits, true);
                        nir_def *byte_off = (stride == 1)
                                                ? idx
                                                : nir_imul(&b, idx, nir_imm_intN_t(&b, static_cast<int64_t>(stride), ptr_bits));
                        addr = nir_iadd(&b, addr, byte_off);
                    }
                    cur_ty = t.elem_type;
                }
            }
        }
        return addr;
    }

    void lower_texture_call(const AirInst &inst, const std::string &cname) {
        const bool is_sample = cname.find("air.sample_texture_") == 0;
        const bool is_read = cname.find("air.read_texture_") == 0;
        const bool is_write = cname.find("air.write_texture_") == 0;
        const bool is_gather = cname.find("air.gather_texture_") == 0;
        const bool is_get_dim = cname.find("air.get_width") == 0 ||
                                cname.find("air.get_height") == 0 ||
                                cname.find("air.get_depth") == 0 ||
                                cname.find("air.get_array_size") == 0 ||
                                cname.find("air.get_num_mip_levels") == 0 ||
                                cname.find("air.get_num_samples") == 0;

        enum glsl_sampler_dim dim = GLSL_SAMPLER_DIM_2D;
        bool is_array = cname.find("_array") != std::string::npos;
        bool is_ms = cname.find("_ms") != std::string::npos;
        bool is_depth = cname.find("depth_") != std::string::npos;
        if (cname.find("_1d") != std::string::npos) dim = GLSL_SAMPLER_DIM_1D;
        else if (cname.find("_3d") != std::string::npos) dim = GLSL_SAMPLER_DIM_3D;
        else if (cname.find("_cube") != std::string::npos) dim = GLSL_SAMPLER_DIM_CUBE;
        else if (cname.find("_buffer") != std::string::npos) dim = GLSL_SAMPLER_DIM_BUF;
        else if (is_ms) dim = GLSL_SAMPLER_DIM_MS;

        if (is_write && inst.operands.size() >= 4) {
            nir_def *tex_h = coerce_bits(&b, get_val(inst.operands[1]), 32, false);
            nir_def *coord = get_val(inst.operands[2]);
            nir_def *val = get_val(inst.operands[3]);
            if (is_array && inst.operands.size() >= 5) {
                nir_def *slice = get_val(inst.operands[3]);
                val = get_val(inst.operands[4]);
                nir_def *c[4] = {
                    nir_channel(&b, coord, 0),
                    coord->num_components > 1 ? nir_channel(&b, coord, 1) : slice,
                    coord->num_components > 1 ? slice : nir_imm_int(&b, 0),
                    nir_imm_int(&b, 0),
                };
                coord = nir_vec(&b, c, 4);
            } else {
                coord = nir_pad_vector_imm_int(&b, coord, 0, 4);
            }
            nir_def *val4 = resize_vec(&b, val, 4);
            nir_intrinsic_instr *st = nir_intrinsic_instr_create(b.shader, nir_intrinsic_bindless_image_store);
            st->num_components = 4;
            st->src[0] = nir_src_for_ssa(tex_h);
            st->src[1] = nir_src_for_ssa(coord);
            st->src[2] = nir_src_for_ssa(nir_imm_int(&b, 0));
            st->src[3] = nir_src_for_ssa(val4);
            st->src[4] = nir_src_for_ssa(nir_imm_int(&b, 0));
            nir_intrinsic_set_image_dim(st, dim);
            nir_intrinsic_set_image_array(st, is_array);
            nir_intrinsic_set_format(st, PIPE_FORMAT_R32G32B32A32_FLOAT);
            nir_builder_instr_insert(&b, &st->instr);
            return;
        }

        if (is_get_dim && inst.operands.size() >= 2) {
            nir_def *tex_h = coerce_bits(&b, get_val(inst.operands[1]), 32, false);
            const bool is_levels = cname.find("num_mip_levels") != std::string::npos;
            const bool is_samples = cname.find("num_samples") != std::string::npos;
            nir_tex_instr *txq = nir_tex_instr_create(nir, is_levels || is_samples ? 1 : 2);
            txq->op = is_levels ? nir_texop_query_levels
                                : (is_samples ? nir_texop_texture_samples : nir_texop_txs);
            txq->sampler_dim = dim;
            txq->is_array = is_array;
            txq->dest_type = nir_type_uint32;
            txq->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
            if (!is_levels && !is_samples) {
                nir_def *lod = (inst.operands.size() >= 3)
                                   ? coerce_bits(&b, get_val(inst.operands[2]), 32, false)
                                   : nir_imm_int(&b, 0);
                txq->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
            }
            const unsigned out_c = (is_levels || is_samples) ? 1 : 3;
            nir_def_init(&txq->instr, &txq->def, out_c, 32);
            nir_builder_instr_insert(&b, &txq->instr);
            unsigned ch = 0;
            if (cname.find("height") != std::string::npos) ch = 1;
            else if (cname.find("depth") != std::string::npos || cname.find("array_size") != std::string::npos) ch = 2;
            nir_def *res = (out_c == 1) ? &txq->def : nir_channel(&b, &txq->def, ch);
            bind_val(inst.result_val, coerce_bits(&b, res, scalar_bit_size(mod, inst.type_id), false));
            return;
        }

        // Sample / Read / Gather
        uint32_t texel_ty = inst.type_id;
        bool returns_sparse_struct = false;
        if (inst.type_id < mod.types.size() && mod.types[inst.type_id].kind == TypeKind::Struct &&
            !mod.types[inst.type_id].fields.empty()) {
            returns_sparse_struct = true;
            texel_ty = mod.types[inst.type_id].fields[0];
        }
        const unsigned dst_comps = value_num_components(mod, texel_ty);
        const unsigned dst_bits = scalar_bit_size(mod, texel_ty);
        const bool dst_fp = is_float_type(mod, texel_ty);

        nir_def *tex_h = (inst.operands.size() >= 2) ? coerce_bits(&b, get_val(inst.operands[1]), 32, false)
                                                     : nir_imm_int(&b, 0);
        nir_def *samp_h = nullptr;
        nir_def *coord = nullptr;
        nir_def *slice = nullptr;
        nir_def *lod = nullptr;
        nir_def *ms_idx = nullptr;

        if (is_sample || is_gather) {
            if (inst.operands.size() >= 4) {
                samp_h = coerce_bits(&b, get_val(inst.operands[2]), 32, false);
                coord = get_val(inst.operands[3]);
                if (is_array && inst.operands.size() >= 5) {
                    slice = nir_u2f32(&b, coerce_bits(&b, get_val(inst.operands[4]), 32, false));
                }
            }
        } else if (is_read) {
            if (inst.operands.size() >= 3) {
                coord = coerce_bits(&b, get_val(inst.operands[2]), 32, false);
                size_t next_arg = 3;
                if (is_array && next_arg < inst.operands.size()) {
                    slice = coerce_bits(&b, get_val(inst.operands[next_arg++]), 32, false);
                }
                if (is_ms && next_arg < inst.operands.size()) {
                    ms_idx = coerce_bits(&b, get_val(inst.operands[next_arg++]), 32, false);
                } else if (next_arg < inst.operands.size()) {
                    lod = coerce_bits(&b, get_val(inst.operands[next_arg++]), 32, false);
                }
            }
        }

        if (!coord) {
            coord = nir_imm_vec2(&b, 0, 0);
        }
        if (slice) {
            nir_def *ch[4] = {};
            unsigned n = std::min<unsigned>(coord->num_components, 3);
            for (unsigned c = 0; c < n; ++c) {
                ch[c] = nir_channel(&b, coord, c);
            }
            ch[n++] = slice;
            coord = nir_vec(&b, ch, n);
        }

        std::vector<nir_tex_src> srcs;
        srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h));
        if (samp_h) {
            srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h));
        }
        srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_coord, coord));
        if (is_read && is_ms && ms_idx) {
            srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_ms_index, ms_idx));
        } else if (is_read && !is_ms) {
            srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_lod, lod ? lod : nir_imm_int(&b, 0)));
        } else if (is_sample && ep.stage != NVAIR_STAGE_FRAGMENT) {
            srcs.push_back(nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f)));
        }

        nir_tex_instr *tex = nir_tex_instr_create(nir, static_cast<unsigned>(srcs.size()));
        if (is_read) {
            tex->op = is_ms ? nir_texop_txf_ms : nir_texop_txf;
        } else if (is_gather) {
            tex->op = nir_texop_tg4;
        } else if (ep.stage != NVAIR_STAGE_FRAGMENT) {
            tex->op = nir_texop_txl;
        } else {
            tex->op = nir_texop_tex;
        }
        tex->sampler_dim = dim;
        tex->is_array = is_array;
        tex->is_shadow = is_depth && is_sample;
        tex->coord_components = coord->num_components;
        tex->dest_type = dst_fp ? nir_type_float32 : nir_type_uint32;
        for (size_t i = 0; i < srcs.size(); ++i) {
            tex->src[i] = srcs[i];
        }
        const unsigned tex_out_comps = tex->is_shadow ? 1 : 4;
        nir_def_init(&tex->instr, &tex->def, tex_out_comps, 32);
        nir_builder_instr_insert(&b, &tex->instr);

        nir_def *texel = resize_vec(&b, &tex->def, dst_comps);
        if (dst_bits != 32) {
            texel = dst_fp ? nir_f2fN(&b, texel, dst_bits)
                           : coerce_bits(&b, texel, dst_bits, false);
        }
        if (returns_sparse_struct) {
            AggValue av;
            av.fields = {texel, nir_imm_intN_t(&b, 1, 8)};
            bind_agg(inst.result_val, av);
        } else {
            bind_val(inst.result_val, texel);
        }
    }

    void lower_call(const AirInst &inst) {
        if (inst.operands.empty()) {
            return;
        }
        const AirValue *cv = get_value(mod, &fn, inst.operands[0]);
        const std::string cname = cv ? cv->name : "";
        auto arg = [&](size_t idx) -> nir_def * {
            return (1 + idx < inst.operands.size()) ? get_val(inst.operands[1 + idx])
                                                    : nir_imm_int(&b, 0);
        };

        // Texture / sampler intrinsics
        if (cname.find("air.sample_texture_") == 0 ||
            cname.find("air.read_texture_") == 0 ||
            cname.find("air.write_texture_") == 0 ||
            cname.find("air.gather_texture_") == 0 ||
            cname.find("air.get_width") == 0 ||
            cname.find("air.get_height") == 0 ||
            cname.find("air.get_depth") == 0 ||
            cname.find("air.get_array_size") == 0 ||
            cname.find("air.get_num_mip_levels") == 0 ||
            cname.find("air.get_num_samples") == 0) {
            lower_texture_call(inst, cname);
            return;
        }

        // Fragment discard
        if (cname == "air.discard_fragment") {
            refl.uses_discard = true;
            emit_demote(&b);
            return;
        }

        // Barriers
        if (cname.find("air.wg.barrier") == 0 || cname.find("air.threadgroup_barrier") == 0) {
            emit_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP,
                         static_cast<nir_variable_mode>(nir_var_mem_shared | nir_var_mem_global));
            return;
        }
        if (cname.find("air.simdgroup_barrier") == 0) {
            emit_barrier(&b, SCOPE_SUBGROUP, SCOPE_SUBGROUP,
                         static_cast<nir_variable_mode>(nir_var_mem_shared | nir_var_mem_global));
            return;
        }

        // Mesh / Object intrinsics
        if (cname.find("air.set_mesh_properties") == 0 && inst.operands.size() >= 3) {
            nir_intrinsic_instr *m = nir_intrinsic_instr_create(
                nir, nir_intrinsic_set_vertex_and_primitive_count);
            m->src[0] = nir_src_for_ssa(coerce_bits(&b, arg(0), 32, false));
            m->src[1] = nir_src_for_ssa(coerce_bits(&b, arg(1), 32, false));
            nir_builder_instr_insert(&b, &m->instr);
            return;
        }
        if (cname.find("air.set_threadgroups_per_grid") == 0 && inst.operands.size() >= 2) {
            nir_def *g = resize_vec(&b, coerce_bits(&b, arg(0), 32, false), 3);
            nir_intrinsic_instr *lm = nir_intrinsic_instr_create(
                nir, nir_intrinsic_launch_mesh_workgroups);
            lm->src[0] = nir_src_for_ssa(g);
            nir_builder_instr_insert(&b, &lm->instr);
            return;
        }

        // Function constant getter intrinsic
        if (cname.find("air.get_function_constant") == 0 && inst.operands.size() >= 2) {
            const AirValue *iv = get_value(mod, &fn, inst.operands[1]);
            const uint32_t fc_idx = (iv && iv->kind == ValueKind::ConstInt)
                                        ? static_cast<uint32_t>(iv->int_val)
                                        : 0u;
            bind_val(inst.result_val, lookup_function_constant(fc_idx, inst.type_id));
            return;
        }

        // Apple AIR conversions: air.convert.{f,s,u}.<dst>.{f,s,u}.<src>
        if (cname.find("air.convert.") == 0 && inst.operands.size() >= 2) {
            nir_def *src = arg(0);
            const unsigned dst_bits = scalar_bit_size(mod, inst.type_id);
            const bool dst_f = cname.find("air.convert.f.") == 0;
            const bool dst_s = cname.find("air.convert.s.") == 0;
            const bool src_f = cname.find(".f.") != std::string::npos &&
                               cname.rfind(".f.") > 12;
            const bool src_s = cname.find(".s.") != std::string::npos &&
                               cname.rfind(".s.") > 12;
            nir_def *res = nullptr;
            if (dst_f && src_f) {
                res = nir_f2fN(&b, src, dst_bits);
            } else if (dst_f && src_s) {
                res = nir_i2fN(&b, src, dst_bits);
            } else if (dst_f) {
                res = nir_u2fN(&b, src, dst_bits);
            } else if (dst_s && src_f) {
                res = nir_f2iN(&b, src, dst_bits);
            } else if (!dst_s && src_f) {
                res = nir_f2uN(&b, src, dst_bits);
            } else {
                res = coerce_bits(&b, src, dst_bits, src_s);
            }
            if (cname.find(".sat.") != std::string::npos && dst_f) {
                res = nir_fsat(&b, res);
            }
            bind_val(inst.result_val, res);
            return;
        }

        // Simdgroup / Subgroup intrinsics
        if (cname.find("air.simd_") == 0) {
            const bool is_f = is_float_type(mod, inst.type_id);
            const bool is_s = cname.find(".s.") != std::string::npos;
            if (cname.find("air.simd_ballot") == 0) {
                nir_def *cond = coerce_bits(&b, arg(0), 1, false);
                nir_def *ballot32 = nir_ballot(&b, 1, 32, cond);
                bind_val(inst.result_val, coerce_bits(&b, ballot32, scalar_bit_size(mod, inst.type_id), false));
                return;
            }
            if (cname.find("air.simd_all") == 0) {
                bind_val(inst.result_val, coerce_bits(&b, nir_vote_all(&b, 1, coerce_bits(&b, arg(0), 1, false)),
                                                      scalar_bit_size(mod, inst.type_id), false));
                return;
            }
            if (cname.find("air.simd_any") == 0) {
                bind_val(inst.result_val, coerce_bits(&b, nir_vote_any(&b, 1, coerce_bits(&b, arg(0), 1, false)),
                                                      scalar_bit_size(mod, inst.type_id), false));
                return;
            }
            if (cname.find("air.simd_is_first") == 0) {
                bind_val(inst.result_val, coerce_bits(&b, nir_elect(&b, 1),
                                                      scalar_bit_size(mod, inst.type_id), false));
                return;
            }
            if (cname.find("air.simd_shuffle_xor") == 0) {
                bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_shuffle_xor, arg(0), arg(1)));
                return;
            }
            if (cname.find("air.simd_shuffle_up") == 0) {
                bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_shuffle_up, arg(0), arg(1)));
                return;
            }
            if (cname.find("air.simd_shuffle_down") == 0) {
                bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_shuffle_down, arg(0), arg(1)));
                return;
            }
            if (cname.find("air.simd_shuffle") == 0) {
                bind_val(inst.result_val, emit_shuffle(&b, nir_intrinsic_shuffle, arg(0), arg(1)));
                return;
            }
            if (cname.find("air.simd_broadcast_first") == 0) {
                bind_val(inst.result_val, nir_read_first_invocation(&b, arg(0)));
                return;
            }
            if (cname.find("air.simd_broadcast") == 0) {
                bind_val(inst.result_val, nir_read_invocation(&b, arg(0), coerce_bits(&b, arg(1), 32, false)));
                return;
            }
            if (cname.find("air.simd_prefix_exclusive_sum") == 0) {
                bind_val(inst.result_val, emit_subgroup_scan_reduce(
                    &b, nir_intrinsic_exclusive_scan, is_f ? nir_op_fadd : nir_op_iadd, arg(0)));
                return;
            }
            if (cname.find("air.simd_prefix_inclusive_sum") == 0) {
                bind_val(inst.result_val, emit_subgroup_scan_reduce(
                    &b, nir_intrinsic_inclusive_scan, is_f ? nir_op_fadd : nir_op_iadd, arg(0)));
                return;
            }
            if (cname.find("air.simd_prefix_exclusive_product") == 0) {
                bind_val(inst.result_val, emit_subgroup_scan_reduce(
                    &b, nir_intrinsic_exclusive_scan, is_f ? nir_op_fmul : nir_op_imul, arg(0)));
                return;
            }
            if (cname.find("air.simd_prefix_inclusive_product") == 0) {
                bind_val(inst.result_val, emit_subgroup_scan_reduce(
                    &b, nir_intrinsic_inclusive_scan, is_f ? nir_op_fmul : nir_op_imul, arg(0)));
                return;
            }
            if (cname.find("air.simd_sum") == 0) {
                bind_val(inst.result_val, emit_subgroup_scan_reduce(
                    &b, nir_intrinsic_reduce, is_f ? nir_op_fadd : nir_op_iadd, arg(0)));
                return;
            }
            if (cname.find("air.simd_product") == 0) {
                bind_val(inst.result_val, emit_subgroup_scan_reduce(
                    &b, nir_intrinsic_reduce, is_f ? nir_op_fmul : nir_op_imul, arg(0)));
                return;
            }
            if (cname.find("air.simd_min") == 0) {
                const nir_op rop = is_f ? nir_op_fmin : (is_s ? nir_op_imin : nir_op_umin);
                bind_val(inst.result_val, emit_subgroup_scan_reduce(&b, nir_intrinsic_reduce, rop, arg(0)));
                return;
            }
            if (cname.find("air.simd_max") == 0) {
                const nir_op rop = is_f ? nir_op_fmax : (is_s ? nir_op_imax : nir_op_umax);
                bind_val(inst.result_val, emit_subgroup_scan_reduce(&b, nir_intrinsic_reduce, rop, arg(0)));
                return;
            }
            if (cname.find("air.simd_and") == 0) {
                bind_val(inst.result_val, emit_subgroup_scan_reduce(&b, nir_intrinsic_reduce, nir_op_iand, arg(0)));
                return;
            }
            if (cname.find("air.simd_or") == 0) {
                bind_val(inst.result_val, emit_subgroup_scan_reduce(&b, nir_intrinsic_reduce, nir_op_ior, arg(0)));
                return;
            }
            if (cname.find("air.simd_xor") == 0) {
                bind_val(inst.result_val, emit_subgroup_scan_reduce(&b, nir_intrinsic_reduce, nir_op_ixor, arg(0)));
                return;
            }
        }

        // Apple AIR atomic intrinsics: air.atomic.{global,local}.{load,store,xchg,add,sub,min,max,and,or,xor,cmpxchg}
        if (cname.find("air.atomic.") == 0 && inst.operands.size() >= 2) {
            const bool is_shared = cname.find(".local.") != std::string::npos ||
                                   get_ptr_space(inst.operands[1]) == kAddrSpaceThreadgroup;
            nir_def *ptr = coerce_bits(&b, arg(0), is_shared ? 32 : 64, false);
            if (cname.find(".load.") != std::string::npos) {
                const unsigned bits = scalar_bit_size(mod, inst.type_id);
                nir_def *v = is_shared ? emit_load_shared(&b, 1, bits, ptr, bits / 8)
                                       : emit_load_global(&b, 1, bits, ptr, bits / 8, false);
                bind_val(inst.result_val, v);
                return;
            }
            if (cname.find(".store.") != std::string::npos && inst.operands.size() >= 3) {
                nir_def *v = arg(1);
                if (is_shared) emit_store_shared(&b, v, ptr, v->bit_size / 8);
                else emit_store_global(&b, v, ptr, v->bit_size / 8);
                return;
            }
            if (cname.find(".cmpxchg.") != std::string::npos && inst.operands.size() >= 4) {
                nir_def *oldv = emit_atomic_cmpxchg(&b, is_shared, ptr, arg(1), arg(2));
                bind_val(inst.result_val, oldv);
                return;
            }
            nir_atomic_op aop = nir_atomic_op_iadd;
            const bool is_f = is_float_type(mod, inst.type_id);
            const bool is_u = cname.find(".u.") != std::string::npos;
            if (cname.find(".xchg.") != std::string::npos) aop = nir_atomic_op_xchg;
            else if (cname.find(".add.") != std::string::npos) aop = is_f ? nir_atomic_op_fadd : nir_atomic_op_iadd;
            else if (cname.find(".sub.") != std::string::npos) aop = nir_atomic_op_iadd;
            else if (cname.find(".min.") != std::string::npos) aop = is_f ? nir_atomic_op_fmin : (is_u ? nir_atomic_op_umin : nir_atomic_op_imin);
            else if (cname.find(".max.") != std::string::npos) aop = is_f ? nir_atomic_op_fmax : (is_u ? nir_atomic_op_umax : nir_atomic_op_imax);
            else if (cname.find(".and.") != std::string::npos) aop = nir_atomic_op_iand;
            else if (cname.find(".or.") != std::string::npos) aop = nir_atomic_op_ior;
            else if (cname.find(".xor.") != std::string::npos) aop = nir_atomic_op_ixor;
            nir_def *rhs = (cname.find(".sub.") != std::string::npos) ? nir_ineg(&b, arg(1)) : arg(1);
            nir_def *oldv = emit_atomic_op(&b, is_shared, aop, ptr, rhs);
            if (inst.result_val != kInvalidId) {
                bind_val(inst.result_val, oldv);
            }
            return;
        }

        // Derivatives (Fragment)
        if (cname.find("air.dfdx") == 0) {
            bind_val(inst.result_val, nir_ddx(&b, arg(0)));
            return;
        }
        if (cname.find("air.dfdy") == 0) {
            bind_val(inst.result_val, nir_ddy(&b, arg(0)));
            return;
        }
        if (cname.find("air.fwidth") == 0) {
            nir_def *x = arg(0);
            bind_val(inst.result_val, nir_fadd(&b, nir_fabs(&b, nir_ddx(&b, x)), nir_fabs(&b, nir_ddy(&b, x))));
            return;
        }

        // Math & ALU intrinsics (air.fast_*, air.precise_*, air.*, llvm.*)
        std::string m = cname;
        if (m.find("air.fast_") == 0) m = m.substr(9);
        else if (m.find("air.precise_") == 0) m = m.substr(12);
        else if (m.find("air.") == 0) m = m.substr(4);
        else if (m.find("llvm.") == 0) m = m.substr(5);

        nir_def *res = nullptr;
        if (m.find("fmin3.") == 0 || m == "fmin3") {
            res = nir_fmin(&b, nir_fmin(&b, arg(0), arg(1)), arg(2));
        } else if (m.find("fmax3.") == 0 || m == "fmax3") {
            res = nir_fmax(&b, nir_fmax(&b, arg(0), arg(1)), arg(2));
        } else if (m.find("fmedian3.") == 0) {
            nir_def *a = arg(0), *x = arg(1), *c = arg(2);
            res = nir_fmax(&b, nir_fmin(&b, a, x), nir_fmin(&b, nir_fmax(&b, a, x), c));
        } else if (m.find("fmin.") == 0 || m.find("minnum.") == 0) {
            res = nir_fmin(&b, arg(0), arg(1));
        } else if (m.find("fmax.") == 0 || m.find("maxnum.") == 0) {
            res = nir_fmax(&b, arg(0), arg(1));
        } else if (m.find("min.u.") == 0 || m.find("umin.") == 0) {
            res = nir_umin(&b, arg(0), arg(1));
        } else if (m.find("min.s.") == 0 || m.find("smin.") == 0) {
            res = nir_imin(&b, arg(0), arg(1));
        } else if (m.find("max.u.") == 0 || m.find("umax.") == 0) {
            res = nir_umax(&b, arg(0), arg(1));
        } else if (m.find("max.s.") == 0 || m.find("smax.") == 0) {
            res = nir_imax(&b, arg(0), arg(1));
        } else if (m.find("clamp.") == 0 || m.find("fclamp.") == 0) {
            if (is_float_type(mod, inst.type_id)) {
                res = nir_fmin(&b, nir_fmax(&b, arg(0), arg(1)), arg(2));
            } else if (m.find(".s.") != std::string::npos) {
                res = nir_imin(&b, nir_imax(&b, arg(0), arg(1)), arg(2));
            } else {
                res = nir_umin(&b, nir_umax(&b, arg(0), arg(1)), arg(2));
            }
        } else if (m.find("saturate.") == 0) {
            res = nir_fsat(&b, arg(0));
        } else if (m.find("fma.") == 0 || m.find("fmuladd.") == 0 || m.find("mad.") == 0) {
            res = nir_ffma(&b, arg(0), arg(1), arg(2));
        } else if (m.find("fabs.") == 0) {
            res = nir_fabs(&b, arg(0));
        } else if (m.find("abs.") == 0) {
            res = is_float_type(mod, inst.type_id) ? nir_fabs(&b, arg(0)) : nir_iabs(&b, arg(0));
        } else if (m.find("floor.") == 0) {
            res = nir_ffloor(&b, arg(0));
        } else if (m.find("ceil.") == 0) {
            res = nir_fceil(&b, arg(0));
        } else if (m.find("trunc.") == 0) {
            res = nir_ftrunc(&b, arg(0));
        } else if (m.find("rint.") == 0 || m.find("roundeven.") == 0) {
            res = nir_fround_even(&b, arg(0));
        } else if (m.find("round.") == 0) {
            res = nir_fround_even(&b, arg(0));
        } else if (m.find("fract.") == 0) {
            res = nir_ffract(&b, arg(0));
        } else if (m.find("rsqrt.") == 0) {
            res = nir_frsq(&b, arg(0));
        } else if (m.find("sqrt.") == 0) {
            res = nir_fsqrt(&b, arg(0));
        } else if (m.find("sin.") == 0) {
            res = nir_fsin(&b, arg(0));
        } else if (m.find("cos.") == 0) {
            res = nir_fcos(&b, arg(0));
        } else if (m.find("tan.") == 0) {
            nir_def *x = arg(0);
            res = nir_fdiv(&b, nir_fsin(&b, x), nir_fcos(&b, x));
        } else if (m.find("exp2.") == 0) {
            res = nir_fexp2(&b, arg(0));
        } else if (m.find("exp.") == 0) {
            res = nir_fexp2(&b, nir_fmul_imm(&b, arg(0), 1.4426950408889634));
        } else if (m.find("log2.") == 0) {
            res = nir_flog2(&b, arg(0));
        } else if (m.find("log.") == 0) {
            res = nir_fmul_imm(&b, nir_flog2(&b, arg(0)), 0.6931471805599453);
        } else if (m.find("pow.") == 0 || m.find("powr.") == 0) {
            res = nir_fpow(&b, arg(0), arg(1));
        } else if (m.find("sign.") == 0) {
            res = nir_fsign(&b, arg(0));
        } else if (m.find("mix.") == 0) {
            res = nir_flrp(&b, arg(0), arg(1), arg(2));
        } else if (m.find("clz.") == 0 || m.find("ctlz.") == 0) {
            res = nir_clz_u(&b, arg(0));
        } else if (m.find("ctz.") == 0 || m.find("cttz.") == 0) {
            nir_def *x = arg(0);
            nir_def *lsb = nir_find_lsb(&b, x);
            res = nir_bcsel(&b, nir_ieq_imm(&b, x, 0),
                            nir_imm_intN_t(&b, static_cast<int64_t>(x->bit_size), 32), lsb);
            res = coerce_bits(&b, res, scalar_bit_size(mod, inst.type_id), false);
        } else if (m.find("popcount.") == 0 || m.find("ctpop.") == 0) {
            res = coerce_bits(&b, nir_bit_count(&b, arg(0)), scalar_bit_size(mod, inst.type_id), false);
        } else if (m.find("reverse_bits.") == 0 || m.find("bitreverse.") == 0) {
            res = nir_bitfield_reverse(&b, arg(0));
        } else if (m.find("dot.") == 0) {
            res = nir_fdot(&b, arg(0), arg(1));
        } else if (m.find("length.") == 0) {
            nir_def *v = arg(0);
            res = nir_fsqrt(&b, nir_fdot(&b, v, v));
        } else if (m.find("normalize.") == 0) {
            nir_def *v = arg(0);
            res = nir_fmul(&b, v, nir_frsq(&b, nir_fdot(&b, v, v)));
        }

        if (inst.result_val != kInvalidId) {
            if (!res) {
                res = make_zero_def(&b, mod, inst.type_id);
            }
            bind_val(inst.result_val, res);
        }
    }

    void lower_instruction(const AirInst &inst) {
        switch (inst.op) {
        case InstOp::Nop:
        case InstOp::Ret:
        case InstOp::Br:
        case InstOp::Switch:
        case InstOp::Unreachable:
            break;
        case InstOp::Phi:
            // PHI values are pre-populated into cross_vars by predecessor edge copies.
            break;
        case InstOp::BinOp: {
            nir_def *r = lower_binop(
                static_cast<BinOpKind>(inst.subop), get_val(inst.operands[0]), get_val(inst.operands[1]));
            bind_val(inst.result_val, r);
            break;
        }
        case InstOp::UnOp: {
            nir_def *r = nir_fneg(&b, get_val(inst.operands[0]));
            bind_val(inst.result_val, r);
            break;
        }
        case InstOp::Cast: {
            const uint32_t src_vid = inst.operands[0];
            if (static_cast<CastKind>(inst.subop) == CastKind::BitCast) {
                ptr_addrspace[inst.result_val] = get_ptr_space(src_vid);
                auto av = local_alloca_vars.find(src_vid);
                if (av != local_alloca_vars.end()) {
                    local_alloca_vars[inst.result_val] = av->second;
                }
            }
            nir_def *r = lower_cast(static_cast<CastKind>(inst.subop), get_val(src_vid), inst.type_id);
            bind_val(inst.result_val, r);
            break;
        }
        case InstOp::Gep: {
            nir_def *r = lower_gep(inst);
            bind_val(inst.result_val, r);
            break;
        }
        case InstOp::Select: {
            nir_def *cond = coerce_bits(&b, get_val(inst.operands[0]), 1, false);
            nir_def *r = nir_bcsel(&b, cond, get_val(inst.operands[1]), get_val(inst.operands[2]));
            bind_val(inst.result_val, r);
            break;
        }
        case InstOp::ExtractElt: {
            nir_def *vec = get_val(inst.operands[0]);
            const AirValue *iv = get_value(mod, &fn, inst.operands[1]);
            if (iv && (iv->kind == ValueKind::ConstInt || iv->kind == ValueKind::ConstNull)) {
                const unsigned idx = static_cast<unsigned>(iv->kind == ValueKind::ConstInt ? iv->int_val : 0);
                bind_val(inst.result_val, nir_channel(&b, vec, idx < vec->num_components ? idx : 0));
            } else {
                bind_val(inst.result_val, nir_vector_extract(&b, vec, coerce_bits(&b, get_val(inst.operands[1]), 32, false)));
            }
            break;
        }
        case InstOp::InsertElt: {
            nir_def *vec = get_val(inst.operands[0]);
            nir_def *elt = get_val(inst.operands[1]);
            const AirValue *iv = get_value(mod, &fn, inst.operands[2]);
            if (iv && (iv->kind == ValueKind::ConstInt || iv->kind == ValueKind::ConstNull)) {
                const unsigned idx = static_cast<unsigned>(iv->kind == ValueKind::ConstInt ? iv->int_val : 0);
                bind_val(inst.result_val, nir_vector_insert_imm(&b, vec, elt, idx < vec->num_components ? idx : 0));
            } else {
                bind_val(inst.result_val, nir_vector_insert(&b, vec, elt, coerce_bits(&b, get_val(inst.operands[2]), 32, false)));
            }
            break;
        }
        case InstOp::ShuffleVec: {
            nir_def *v1 = get_val(inst.operands[0]);
            nir_def *v2 = get_val(inst.operands[1]);
            const AirValue *mv = get_value(mod, &fn, inst.operands[2]);
            const unsigned n1 = v1->num_components;
            const unsigned out_n = value_num_components(mod, inst.type_id);
            nir_def *ch[16] = {};
            for (unsigned i = 0; i < out_n && i < 16; ++i) {
                uint64_t lane = 0;
                if (mv) {
                    if (mv->kind == ValueKind::ConstData && i < mv->data_elems.size()) {
                        lane = mv->data_elems[i];
                    } else if (mv->kind == ValueKind::ConstAggregate && i < mv->elements.size()) {
                        const AirValue *ev = get_value(mod, &fn, mv->elements[i]);
                        if (ev && ev->kind == ValueKind::ConstInt) {
                            lane = ev->int_val;
                        }
                    }
                }
                if (lane < n1) {
                    ch[i] = nir_channel(&b, v1, static_cast<unsigned>(lane));
                } else if (lane < static_cast<uint64_t>(n1) + v2->num_components) {
                    ch[i] = nir_channel(&b, v2, static_cast<unsigned>(lane - n1));
                } else {
                    ch[i] = nir_channel(&b, v1, 0);
                }
            }
            bind_val(inst.result_val, nir_vec(&b, ch, out_n));
            break;
        }
        case InstOp::Cmp: {
            nir_def *r = lower_cmp(inst.subop, inst.is_fcmp, get_val(inst.operands[0]), get_val(inst.operands[1]));
            bind_val(inst.result_val, r);
            break;
        }
        case InstOp::Alloca: {
            ptr_addrspace[inst.result_val] = kAddrSpacePrivate;
            const uint32_t elem_ty = inst.explicit_type_id;
            uint64_t count = 1;
            if (!inst.operands.empty()) {
                const AirValue *cv = get_value(mod, &fn, inst.operands[0]);
                if (cv && cv->kind == ValueKind::ConstInt && cv->int_val > 0) {
                    count = cv->int_val;
                }
            }
            if (count == 1 && !is_aggregate_type(mod, elem_ty)) {
                nir_variable *lv = nir_local_variable_create(b.impl, air_type_to_glsl(mod, elem_ty), "alloca");
                nir_def *z = make_zero_def(&b, mod, elem_ty);
                nir_store_var(&b, lv, z, (1u << z->num_components) - 1u);
                local_alloca_vars[inst.result_val] = lv;
                bind_val(inst.result_val, nir_imm_int(&b, 0));
            } else {
                const uint64_t align = std::max<uint64_t>(4, mod.type_align_bytes(elem_ty));
                const uint64_t sz = std::max<uint64_t>(4, mod.type_size_bytes(elem_ty) * count);
                const uint32_t off = static_cast<uint32_t>((scratch_cursor + align - 1) & ~(align - 1));
                scratch_cursor = off + static_cast<uint32_t>(sz);
                nir->scratch_size = scratch_cursor;
                bind_val(inst.result_val, nir_imm_int(&b, static_cast<int>(off)));
            }
            break;
        }
        case InstOp::Load: {
            const uint32_t ptr_vid = inst.operands[0];
            // Check function constant global load.
            auto fcit = mod.func_const_globals.find(ptr_vid);
            if (fcit != mod.func_const_globals.end()) {
                bind_val(inst.result_val, lookup_function_constant(fcit->second, inst.type_id));
                break;
            }
            auto av = local_alloca_vars.find(ptr_vid);
            if (av != local_alloca_vars.end()) {
                bind_val(inst.result_val, nir_load_var(&b, av->second));
                break;
            }
            const uint32_t aspace = get_ptr_space(ptr_vid);
            const unsigned comps = value_num_components(mod, inst.type_id);
            const unsigned bits = scalar_bit_size(mod, inst.type_id);
            const uint32_t align = inst.align ? inst.align : std::max<uint32_t>(1, bits / 8);
            nir_def *addr = get_val(ptr_vid);
            nir_def *val = nullptr;
            if (aspace == kAddrSpaceThreadgroup) {
                val = emit_load_shared(&b, comps, bits, coerce_bits(&b, addr, 32, false), align);
            } else if (aspace == kAddrSpacePrivate) {
                val = emit_load_scratch(&b, comps, bits, coerce_bits(&b, addr, 32, false), align);
            } else {
                val = emit_load_global(
                    &b, comps, bits, coerce_bits(&b, addr, 64, false), align,
                    aspace == kAddrSpaceConstant);
            }
            bind_val(inst.result_val, val);
            break;
        }
        case InstOp::Store: {
            const uint32_t ptr_vid = inst.operands[0];
            nir_def *val = get_val(inst.operands[1]);
            auto av = local_alloca_vars.find(ptr_vid);
            if (av != local_alloca_vars.end()) {
                nir_store_var(&b, av->second, val, (1u << val->num_components) - 1u);
                break;
            }
            const uint32_t aspace = get_ptr_space(ptr_vid);
            const uint32_t align = inst.align ? inst.align : std::max<uint32_t>(1, val->bit_size / 8);
            nir_def *addr = get_val(ptr_vid);
            if (aspace == kAddrSpaceThreadgroup) {
                emit_store_shared(&b, val, coerce_bits(&b, addr, 32, false), align);
            } else if (aspace == kAddrSpacePrivate) {
                emit_store_scratch(&b, val, coerce_bits(&b, addr, 32, false), align);
            } else {
                emit_store_global(&b, val, coerce_bits(&b, addr, 64, false), align);
            }
            break;
        }
        case InstOp::ExtractVal: {
            AggValue av = get_agg_val(inst.operands[0]);
            const uint32_t idx = inst.indices.empty() ? 0 : inst.indices[0];
            nir_def *r = (idx < av.fields.size()) ? av.fields[idx] : make_zero_def(&b, mod, inst.type_id);
            bind_val(inst.result_val, r);
            break;
        }
        case InstOp::InsertVal: {
            AggValue av = get_agg_val(inst.operands[0]);
            nir_def *elt = get_val(inst.operands[1]);
            const uint32_t idx = inst.indices.empty() ? 0 : inst.indices[0];
            if (idx >= av.fields.size()) {
                av.fields.resize(idx + 1, elt);
            }
            av.fields[idx] = elt;
            bind_agg(inst.result_val, av);
            break;
        }
        case InstOp::Call:
            lower_call(inst);
            break;
        case InstOp::AtomicRmw: {
            const uint32_t ptr_vid = inst.operands[0];
            const bool is_shared = get_ptr_space(ptr_vid) == kAddrSpaceThreadgroup;
            nir_def *addr = coerce_bits(&b, get_val(ptr_vid), is_shared ? 32 : 64, false);
            nir_def *rhs = get_val(inst.operands[1]);
            nir_atomic_op aop = nir_atomic_op_iadd;
            switch (static_cast<AtomicOpKind>(inst.subop)) {
            case AtomicOpKind::Xchg: aop = nir_atomic_op_xchg; break;
            case AtomicOpKind::Add:  aop = nir_atomic_op_iadd; break;
            case AtomicOpKind::Sub:  aop = nir_atomic_op_iadd; rhs = nir_ineg(&b, rhs); break;
            case AtomicOpKind::And:  aop = nir_atomic_op_iand; break;
            case AtomicOpKind::Or:   aop = nir_atomic_op_ior; break;
            case AtomicOpKind::Xor:  aop = nir_atomic_op_ixor; break;
            case AtomicOpKind::Max:  aop = nir_atomic_op_imax; break;
            case AtomicOpKind::Min:  aop = nir_atomic_op_imin; break;
            case AtomicOpKind::UMax: aop = nir_atomic_op_umax; break;
            case AtomicOpKind::UMin: aop = nir_atomic_op_umin; break;
            case AtomicOpKind::FAdd: aop = nir_atomic_op_fadd; break;
            case AtomicOpKind::FSub: aop = nir_atomic_op_fadd; rhs = nir_fneg(&b, rhs); break;
            case AtomicOpKind::FMax: aop = nir_atomic_op_fmax; break;
            case AtomicOpKind::FMin: aop = nir_atomic_op_fmin; break;
            default: break;
            }
            bind_val(inst.result_val, emit_atomic_op(&b, is_shared, aop, addr, rhs));
            break;
        }
        case InstOp::CmpXchg: {
            const uint32_t ptr_vid = inst.operands[0];
            const bool is_shared = get_ptr_space(ptr_vid) == kAddrSpaceThreadgroup;
            nir_def *addr = coerce_bits(&b, get_val(ptr_vid), is_shared ? 32 : 64, false);
            nir_def *cmp = get_val(inst.operands[1]);
            nir_def *newv = get_val(inst.operands[2]);
            nir_def *oldv = emit_atomic_cmpxchg(&b, is_shared, addr, cmp, newv);
            AggValue av;
            av.fields = {oldv, nir_ieq(&b, oldv, cmp)};
            bind_agg(inst.result_val, av);
            break;
        }
        case InstOp::Fence:
            emit_barrier(&b, SCOPE_NONE, SCOPE_DEVICE,
                         static_cast<nir_variable_mode>(nir_var_mem_shared | nir_var_mem_global));
            break;
        case InstOp::Freeze:
            bind_val(inst.result_val, get_val(inst.operands[0]));
            break;
        }
    }

    // Write incoming PHI values for edge (from_bb -> to_bb).
    void emit_phi_edge_copies(uint32_t from_bb, uint32_t to_bb) {
        if (to_bb >= fn.blocks.size()) {
            return;
        }
        struct PendingCopy {
            uint32_t phi_val;
            nir_def *src_def;
        };
        std::vector<PendingCopy> copies;
        for (uint32_t ii : fn.blocks[to_bb].insts) {
            const AirInst &inst = fn.insts[ii];
            if (inst.op != InstOp::Phi) {
                break;
            }
            for (size_t k = 0; k < inst.phi_bbs.size() && k < inst.operands.size(); ++k) {
                if (inst.phi_bbs[k] == from_bb) {
                    copies.push_back({inst.result_val, get_val(inst.operands[k])});
                    break;
                }
            }
        }
        for (const auto &c : copies) {
            auto vit = cross_vars.find(c.phi_val);
            if (vit != cross_vars.end()) {
                nir_store_var(&b, vit->second, c.src_def, (1u << c.src_def->num_components) - 1u);
            }
        }
    }

    void emit_block_body(uint32_t bi, nir_variable *pc_var, nir_variable *done_var) {
        ssa_map.clear();
        agg_map.clear();
        const AirBasicBlock &bb = fn.blocks[bi];
        for (uint32_t ii : bb.insts) {
            const AirInst &inst = fn.insts[ii];
            if (inst.op == InstOp::Ret) {
                emit_return_outputs(inst);
                if (multi_block) {
                    nir_store_var(&b, done_var, nir_imm_bool(&b, true), 1);
                }
            } else if (inst.op == InstOp::Unreachable) {
                if (multi_block) {
                    nir_store_var(&b, done_var, nir_imm_bool(&b, true), 1);
                }
            } else if (inst.op == InstOp::Br) {
                if (inst.false_bb == kInvalidId) {
                    emit_phi_edge_copies(bi, inst.true_bb);
                    nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(inst.true_bb)), 1);
                } else {
                    nir_def *cond = coerce_bits(&b, get_val(inst.operands[0]), 1, false);
                    nir_push_if(&b, cond);
                    emit_phi_edge_copies(bi, inst.true_bb);
                    nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(inst.true_bb)), 1);
                    nir_push_else(&b, nullptr);
                    emit_phi_edge_copies(bi, inst.false_bb);
                    nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(inst.false_bb)), 1);
                    nir_pop_if(&b, nullptr);
                }
            } else if (inst.op == InstOp::Switch) {
                nir_def *cond = get_val(inst.operands[0]);
                // Default first, then overwrite if a case matches.
                emit_phi_edge_copies(bi, inst.switch_default_bb);
                nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(inst.switch_default_bb)), 1);
                for (size_t ci = 0; ci < inst.switch_vals.size() && ci < inst.switch_bbs.size(); ++ci) {
                    nir_def *eq = nir_ieq_imm(&b, cond, static_cast<int64_t>(inst.switch_vals[ci]));
                    nir_push_if(&b, eq);
                    emit_phi_edge_copies(bi, inst.switch_bbs[ci]);
                    nir_store_var(&b, pc_var, nir_imm_int(&b, static_cast<int>(inst.switch_bbs[ci])), 1);
                    nir_pop_if(&b, nullptr);
                }
            } else {
                lower_instruction(inst);
            }
        }
    }

    void emit_dispatch_tree(nir_def *pc, uint32_t lo, uint32_t hi,
                            nir_variable *pc_var, nir_variable *done_var) {
        if (lo == hi) {
            emit_block_body(lo, pc_var, done_var);
            return;
        }
        const uint32_t mid = lo + (hi - lo) / 2;
        nir_push_if(&b, nir_uge_imm(&b, pc, mid + 1));
        emit_dispatch_tree(pc, mid + 1, hi, pc_var, done_var);
        nir_push_else(&b, nullptr);
        emit_dispatch_tree(pc, lo, mid, pc_var, done_var);
        nir_pop_if(&b, nullptr);
    }

    NVAirStatus run() {
        populate_entry_args();

        if (!multi_block) {
            if (!fn.blocks.empty()) {
                for (uint32_t ii : fn.blocks[0].insts) {
                    const AirInst &inst = fn.insts[ii];
                    if (inst.op == InstOp::Ret) {
                        emit_return_outputs(inst);
                    } else {
                        lower_instruction(inst);
                    }
                }
            }
        } else {
            // Promote all PHI nodes and cross-block SSA values to function_temp vars so
            // nir_lower_vars_to_ssa reconstructs valid pruned NIR SSA across arbitrary CFGs.
            std::unordered_map<uint32_t, uint32_t> def_bb;
            for (uint32_t bi = 0; bi < fn.blocks.size(); ++bi) {
                for (uint32_t ii : fn.blocks[bi].insts) {
                    const AirInst &inst = fn.insts[ii];
                    if (inst.result_val != kInvalidId) {
                        def_bb[inst.result_val] = bi;
                        if (inst.op == InstOp::Phi) {
                            create_cross_var(inst.result_val, inst.type_id);
                        }
                    }
                }
            }
            for (uint32_t bi = 0; bi < fn.blocks.size(); ++bi) {
                for (uint32_t ii : fn.blocks[bi].insts) {
                    const AirInst &inst = fn.insts[ii];
                    for (uint32_t opv : inst.operands) {
                        auto it = def_bb.find(opv);
                        if (it != def_bb.end() && it->second != bi) {
                            const AirValue *v = get_value(mod, &fn, opv);
                            if (v) {
                                create_cross_var(opv, v->type_id);
                            }
                        }
                    }
                }
            }
            // Pre-propagate pointer address spaces so cross-block GEP/Load/Store see them.
            for (const auto &inst : fn.insts) {
                if (inst.op == InstOp::Gep && !inst.operands.empty()) {
                    ptr_addrspace[inst.result_val] = get_ptr_space(inst.operands[0]);
                } else if (inst.op == InstOp::Alloca) {
                    ptr_addrspace[inst.result_val] = kAddrSpacePrivate;
                } else if (inst.op == InstOp::Cast && !inst.operands.empty() &&
                           static_cast<CastKind>(inst.subop) == CastKind::BitCast) {
                    ptr_addrspace[inst.result_val] = get_ptr_space(inst.operands[0]);
                }
            }

            nir_variable *pc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "cfg_pc");
            nir_variable *done_var = nir_local_variable_create(b.impl, glsl_bool_type(), "cfg_done");
            nir_store_var(&b, pc_var, nir_imm_int(&b, 0), 1);
            nir_store_var(&b, done_var, nir_imm_bool(&b, false), 1);

            nir_push_loop(&b);
            nir_def *pc = nir_load_var(&b, pc_var);
            emit_dispatch_tree(pc, 0, static_cast<uint32_t>(fn.blocks.size() - 1), pc_var, done_var);
            nir_push_if(&b, nir_load_var(&b, done_var));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, nullptr);
            nir_pop_loop(&b, nullptr);
        }

        nir_lower_vars_to_ssa(nir);
        nir_opt_copy_prop(nir);
        nir_opt_constant_folding(nir);
        nir_opt_dce(nir);
        nir_opt_dead_cf(nir);
        nir_shader_gather_info(nir, b.impl);
        return NVAIR_OK;
    }
};

}

NVAirStatus translate_air_to_nir(
    const AirModule &mod,
    const AirEntryPoint &ep,
    const struct nak_compiler *nak,
    const NVAirCompileOptions *opts,
    nir_shader **out_nir,
    NVAirReflection &out_reflection,
    std::string &out_err) {
    *out_nir = nullptr;
    std::memset(&out_reflection, 0, sizeof(out_reflection));

    if (ep.func_index >= mod.functions.size()) {
        out_err = "entry function index out of bounds";
        return NVAIR_ERR_ENTRY_NOT_FOUND;
    }
    const AirFunction &fn = mod.functions[ep.func_index];
    if (fn.is_declaration) {
        out_err = "entry function has no definition body";
        return NVAIR_ERR_ENTRY_NOT_FOUND;
    }

    const mesa_shader_stage stage = map_stage(ep.stage);
    nir_shader *nir = nir_shader_create(nullptr, stage, nak_nir_options(nak));
    if (!nir) {
        out_err = "failed to allocate nir_shader";
        return NVAIR_ERR_OUT_OF_MEMORY;
    }

    nir->info.name = ralloc_strdup(nir, ep.name.c_str());
    nir->info.next_stage = MESA_SHADER_NONE;
    nir->info.api_subgroup_size = NAK_SUBGROUP_SIZE;
    nir->info.min_subgroup_size = NAK_SUBGROUP_SIZE;
    nir->info.max_subgroup_size = NAK_SUBGROUP_SIZE;

    if (stage == MESA_SHADER_COMPUTE || stage == MESA_SHADER_MESH || stage == MESA_SHADER_TASK) {
        uint16_t wg[3] = {32, 1, 1};
        if (opts && opts->workgroup_size_override[0] > 0) {
            wg[0] = opts->workgroup_size_override[0];
            wg[1] = opts->workgroup_size_override[1] ? opts->workgroup_size_override[1] : 1;
            wg[2] = opts->workgroup_size_override[2] ? opts->workgroup_size_override[2] : 1;
        } else if (ep.has_fixed_workgroup_size) {
            wg[0] = ep.workgroup_size[0] ? ep.workgroup_size[0] : 1;
            wg[1] = ep.workgroup_size[1] ? ep.workgroup_size[1] : 1;
            wg[2] = ep.workgroup_size[2] ? ep.workgroup_size[2] : 1;
        }
        nir->info.workgroup_size[0] = wg[0];
        nir->info.workgroup_size[1] = wg[1];
        nir->info.workgroup_size[2] = wg[2];
        nir->info.workgroup_size_variable = false;
    }
    if (stage == MESA_SHADER_FRAGMENT) {
        nir->info.fs.early_fragment_tests = ep.early_fragment_tests;
    }
    if (stage == MESA_SHADER_MESH) {
        nir->info.mesh.max_vertices_out = ep.max_vertices ? ep.max_vertices : 64;
        nir->info.mesh.max_primitives_out = ep.max_primitives ? ep.max_primitives : 64;
        nir->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
    }

    nir_function *entry = nir_function_create(nir, ep.name.c_str());
    entry->is_entrypoint = true;
    nir_function_impl *impl = nir_function_impl_create(entry);

    AirToNirConverter conv(mod, ep, fn, opts, nir, impl, out_reflection, out_err);
    const NVAirStatus st = conv.run();
    if (st != NVAIR_OK) {
        ralloc_free(nir);
        return st;
    }

    nir_validate_shader(nir, "after air_to_nir");
    *out_nir = nir;
    return NVAIR_OK;
}

}
