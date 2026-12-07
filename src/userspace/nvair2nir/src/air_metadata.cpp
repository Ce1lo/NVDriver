//
// air_metadata.cpp
// NVAir2Nak
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "nvair_internal.hpp"

#include <cstring>

namespace nvair {

namespace {

const AirMetadata *resolve_md_1based(const AirModule &mod, uint32_t ref) {
    if (ref == 0 || ref > mod.metadata.size()) {
        return nullptr;
    }
    return &mod.metadata[ref - 1];
}

const AirMetadata *resolve_md_0based(const AirModule &mod, uint32_t ref) {
    if (ref >= mod.metadata.size()) {
        return nullptr;
    }
    return &mod.metadata[ref];
}

bool md_as_string(const AirModule &mod, uint32_t ref_1based, std::string &out) {
    const AirMetadata *m = resolve_md_1based(mod, ref_1based);
    if (!m || m->kind != MdKind::String) {
        return false;
    }
    out = m->str;
    return true;
}

bool md_as_u64(const AirModule &mod, uint32_t ref_1based, uint64_t &out) {
    const AirMetadata *m = resolve_md_1based(mod, ref_1based);
    if (!m || m->kind != MdKind::Value) {
        return false;
    }
    const AirValue *v = get_value(mod, nullptr, m->value_id);
    if (!v) {
        return false;
    }
    if (v->kind == ValueKind::ConstInt) {
        out = v->int_val;
        return true;
    }
    if (v->kind == ValueKind::ConstNull) {
        out = 0;
        return true;
    }
    return false;
}

uint32_t md_as_function_idx(const AirModule &mod, uint32_t ref_1based) {
    const AirMetadata *m = resolve_md_1based(mod, ref_1based);
    if (!m || m->kind != MdKind::Value) {
        return kInvalidId;
    }
    const AirValue *v = get_value(mod, nullptr, m->value_id);
    if (!v || v->kind != ValueKind::Function) {
        return kInvalidId;
    }
    return v->func_index;
}

void parse_arg_tuple(const AirModule &mod, const AirMetadata &tup, AirArgDesc &desc) {
    if (tup.operands.empty()) {
        return;
    }
    uint64_t idx = 0;
    size_t i = 0;
    if (md_as_u64(mod, tup.operands[0], idx)) {
        desc.arg_index = static_cast<uint32_t>(idx);
        i = 1;
    }

    while (i < tup.operands.size()) {
        std::string tag;
        if (!md_as_string(mod, tup.operands[i], tag)) {
            ++i;
            continue;
        }
        ++i;

        if (tag == "air.buffer") {
            desc.semantic = ArgSemantic::Buffer;
        } else if (tag == "air.indirect_buffer") {
            desc.semantic = ArgSemantic::IndirectBuffer;
        } else if (tag == "air.texture") {
            desc.semantic = ArgSemantic::Texture;
        } else if (tag == "air.sampler") {
            desc.semantic = ArgSemantic::Sampler;
        } else if (tag == "air.threadgroup") {
            desc.semantic = ArgSemantic::Threadgroup;
        } else if (tag == "air.vertex_input" || tag == "air.fragment_input") {
            desc.semantic = ArgSemantic::StageInput;
            if (i < tup.operands.size()) {
                uint64_t loc = 0;
                std::string aname;
                if (md_as_u64(mod, tup.operands[i], loc)) {
                    desc.user_loc = static_cast<uint32_t>(loc);
                    ++i;
                } else if (md_as_string(mod, tup.operands[i], aname) &&
                           aname.rfind("air.", 0) != 0) {
                    desc.attr_name = aname;
                    ++i;
                }
            }
        } else if (tag == "air.position") {
            desc.semantic = ArgSemantic::Position;
        } else if (tag == "air.vertex_id") {
            desc.semantic = ArgSemantic::VertexId;
        } else if (tag == "air.instance_id") {
            desc.semantic = ArgSemantic::InstanceId;
        } else if (tag == "air.base_vertex") {
            desc.semantic = ArgSemantic::BaseVertex;
        } else if (tag == "air.base_instance") {
            desc.semantic = ArgSemantic::BaseInstance;
        } else if (tag == "air.thread_position_in_grid") {
            desc.semantic = ArgSemantic::ThreadPosInGrid;
        } else if (tag == "air.thread_position_in_threadgroup") {
            desc.semantic = ArgSemantic::ThreadPosInThreadgroup;
        } else if (tag == "air.threadgroup_position_in_grid") {
            desc.semantic = ArgSemantic::ThreadgroupPosInGrid;
        } else if (tag == "air.thread_index_in_threadgroup") {
            desc.semantic = ArgSemantic::ThreadIndexInThreadgroup;
        } else if (tag == "air.thread_index_in_simdgroup") {
            desc.semantic = ArgSemantic::ThreadIndexInSimdgroup;
        } else if (tag == "air.simdgroup_index_in_threadgroup") {
            desc.semantic = ArgSemantic::SimdgroupIndexInThreadgroup;
        } else if (tag == "air.threads_per_grid") {
            desc.semantic = ArgSemantic::ThreadsPerGrid;
        } else if (tag == "air.threadgroups_per_grid") {
            desc.semantic = ArgSemantic::ThreadgroupsPerGrid;
        } else if (tag == "air.threads_per_threadgroup") {
            desc.semantic = ArgSemantic::ThreadsPerThreadgroup;
        } else if (tag == "air.threads_per_simdgroup") {
            desc.semantic = ArgSemantic::ThreadsPerSimdgroup;
        } else if (tag == "air.simdgroups_per_threadgroup") {
            desc.semantic = ArgSemantic::SimdgroupsPerThreadgroup;
        } else if (tag == "air.front_facing") {
            desc.semantic = ArgSemantic::FrontFacing;
        } else if (tag == "air.sample_id") {
            desc.semantic = ArgSemantic::SampleId;
        } else if (tag == "air.sample_mask") {
            desc.semantic = ArgSemantic::SampleMask;
        } else if (tag == "air.primitive_id") {
            desc.semantic = ArgSemantic::PrimitiveId;
        } else if (tag == "air.point_coord") {
            desc.semantic = ArgSemantic::PointCoord;
        } else if (tag == "air.barycentric_coord") {
            desc.semantic = ArgSemantic::BarycentricCoord;
        } else if (tag == "air.render_target_array_index") {
            desc.semantic = ArgSemantic::Layer;
        } else if (tag == "air.viewport_array_index") {
            desc.semantic = ArgSemantic::ViewportIndex;
        } else if (tag == "air.buffer_size") {
            uint64_t sz = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], sz)) {
                desc.buffer_size = static_cast<uint32_t>(sz);
                ++i;
            }
        } else if (tag == "air.location_index") {
            uint64_t loc = 0, arr = 1;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], loc)) {
                desc.location_index = static_cast<uint32_t>(loc);
                ++i;
            }
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], arr)) {
                desc.array_size = static_cast<uint32_t>(arr > 0 ? arr : 1);
                ++i;
            }
        } else if (tag == "air.address_space") {
            uint64_t as = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], as)) {
                desc.address_space = static_cast<uint32_t>(as);
                ++i;
            }
        } else if (tag == "air.read") {
            desc.access = NVAIR_ACCESS_READ;
        } else if (tag == "air.write") {
            desc.access = NVAIR_ACCESS_WRITE;
        } else if (tag == "air.read_write") {
            desc.access = NVAIR_ACCESS_READ_WRITE;
        } else if (tag == "air.sample") {
            desc.access = NVAIR_ACCESS_SAMPLE;
        } else if (tag == "air.flat") {
            desc.interp = NVAIR_INTERP_FLAT;
        } else if (tag == "air.no_perspective") {
            desc.interp = NVAIR_INTERP_NOPERSPECTIVE;
        } else if (tag == "air.perspective") {
            desc.interp = NVAIR_INTERP_SMOOTH;
        } else if (tag == "air.arg_type_size") {
            uint64_t sz = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], sz)) {
                desc.elem_size = static_cast<uint32_t>(sz);
                ++i;
            }
        } else if (tag == "air.arg_type_name") {
            if (i < tup.operands.size()) {
                md_as_string(mod, tup.operands[i], desc.type_name);
                ++i;
            }
        } else if (tag == "air.arg_name") {
            if (i < tup.operands.size()) {
                md_as_string(mod, tup.operands[i], desc.name);
                ++i;
            }
        } else if (tag == "air.arg_unused") {
            desc.unused = true;
        }
    }
}

void parse_output_tuple(const AirModule &mod, const AirMetadata &tup, uint32_t field_idx, AirOutDesc &desc) {
    desc.field_index = field_idx;
    size_t i = 0;
    while (i < tup.operands.size()) {
        std::string tag;
        if (!md_as_string(mod, tup.operands[i], tag)) {
            ++i;
            continue;
        }
        ++i;

        if (tag == "air.position") {
            desc.semantic = OutSemantic::Position;
        } else if (tag == "air.point_size") {
            desc.semantic = OutSemantic::PointSize;
        } else if (tag == "air.render_target") {
            desc.semantic = OutSemantic::RenderTarget;
            uint64_t rt = 0;
            if (i < tup.operands.size() && md_as_u64(mod, tup.operands[i], rt)) {
                desc.index = static_cast<uint32_t>(rt);
                ++i;
            }
        } else if (tag == "air.depth") {
            desc.semantic = OutSemantic::Depth;
        } else if (tag == "air.sample_mask") {
            desc.semantic = OutSemantic::SampleMask;
        } else if (tag == "air.clip_distance") {
            desc.semantic = OutSemantic::ClipDistance;
        } else if (tag == "air.render_target_array_index") {
            desc.semantic = OutSemantic::Layer;
        } else if (tag == "air.viewport_array_index") {
            desc.semantic = OutSemantic::ViewportIndex;
        } else if (tag == "air.vertex_output") {
            desc.semantic = OutSemantic::UserOutput;
            if (i < tup.operands.size()) {
                uint64_t loc = 0;
                std::string aname;
                if (md_as_u64(mod, tup.operands[i], loc)) {
                    desc.user_loc = static_cast<uint32_t>(loc);
                    ++i;
                } else if (md_as_string(mod, tup.operands[i], aname) &&
                           aname.rfind("air.", 0) != 0) {
                    desc.attr_name = aname;
                    ++i;
                }
            }
        } else if (tag == "air.arg_type_name") {
            if (i < tup.operands.size()) {
                md_as_string(mod, tup.operands[i], desc.type_name);
                ++i;
            }
        } else if (tag == "air.arg_name") {
            if (i < tup.operands.size()) {
                md_as_string(mod, tup.operands[i], desc.name);
                ++i;
            }
        }
    }
}

void parse_stage_entries(
    const AirModule &mod,
    const char *md_key,
    NVAirStage stage,
    const uint16_t air_ver[3],
    const uint16_t metal_ver[3],
    std::vector<AirEntryPoint> &out_entries) {
    auto it = mod.named_metadata.find(md_key);
    if (it == mod.named_metadata.end()) {
        return;
    }

    for (uint32_t md_id : it->second) {
        const AirMetadata *entry_md = resolve_md_0based(mod, md_id);
        if (!entry_md || entry_md->kind != MdKind::Tuple || entry_md->operands.empty()) {
            continue;
        }
        const uint32_t fn_idx = md_as_function_idx(mod, entry_md->operands[0]);
        if (fn_idx >= mod.functions.size()) {
            continue;
        }

        AirEntryPoint ep;
        ep.stage = stage;
        ep.func_index = fn_idx;
        ep.name = mod.functions[fn_idx].name;
        std::memcpy(ep.air_version, air_ver, sizeof(ep.air_version));
        std::memcpy(ep.metal_version, metal_ver, sizeof(ep.metal_version));

        // Output descriptors (operand 1)
        if (entry_md->operands.size() > 1) {
            const AirMetadata *out_list = resolve_md_1based(mod, entry_md->operands[1]);
            if (out_list && out_list->kind == MdKind::Tuple) {
                uint32_t user_loc_counter = 0;
                for (uint32_t oi = 0; oi < out_list->operands.size(); ++oi) {
                    const AirMetadata *ot = resolve_md_1based(mod, out_list->operands[oi]);
                    if (!ot || ot->kind != MdKind::Tuple) {
                        continue;
                    }
                    AirOutDesc od;
                    parse_output_tuple(mod, *ot, oi, od);
                    if (od.semantic == OutSemantic::UserOutput && od.user_loc == 0 && !od.attr_name.empty()) {
                        od.user_loc = user_loc_counter++;
                    }
                    ep.outputs.push_back(std::move(od));
                }
            }
        }

        // Input / resource argument descriptors (operand 2)
        if (entry_md->operands.size() > 2) {
            const AirMetadata *in_list = resolve_md_1based(mod, entry_md->operands[2]);
            if (in_list && in_list->kind == MdKind::Tuple) {
                uint32_t frag_in_loc = 0;
                for (uint32_t ai = 0; ai < in_list->operands.size(); ++ai) {
                    const AirMetadata *at = resolve_md_1based(mod, in_list->operands[ai]);
                    if (!at || at->kind != MdKind::Tuple) {
                        continue;
                    }
                    AirArgDesc ad;
                    ad.arg_index = ai;
                    parse_arg_tuple(mod, *at, ad);
                    if (ad.semantic == ArgSemantic::StageInput && ad.user_loc == 0 && !ad.attr_name.empty()) {
                        ad.user_loc = frag_in_loc++;
                    }
                    // Infer address space from argument pointer type if metadata omitted it.
                    const AirFunction &fn = mod.functions[fn_idx];
                    if (ad.address_space == 0 && ad.arg_index < fn.arg_vals.size()) {
                        const AirValue *av = get_value(mod, &fn, fn.arg_vals[ad.arg_index]);
                        if (av) {
                            ad.address_space = av->addrspace;
                        }
                    }
                    ep.args.push_back(std::move(ad));
                }
            }
        }

        // Optional stage attributes (operand 3+: threadgroup size, early_fragment_tests, mesh limits)
        for (size_t k = 3; k < entry_md->operands.size(); ++k) {
            const AirMetadata *extra = resolve_md_1based(mod, entry_md->operands[k]);
            if (!extra || extra->kind != MdKind::Tuple || extra->operands.empty()) {
                continue;
            }
            std::string tag;
            if (!md_as_string(mod, extra->operands[0], tag)) {
                continue;
            }
            if (tag == "air.max_total_threads_per_threadgroup" && extra->operands.size() >= 2) {
                uint64_t n = 0;
                if (md_as_u64(mod, extra->operands[1], n) && n > 0 && n <= 1024) {
                    ep.workgroup_size[0] = static_cast<uint16_t>(n);
                    ep.workgroup_size[1] = 1;
                    ep.workgroup_size[2] = 1;
                    ep.has_fixed_workgroup_size = true;
                }
            } else if ((tag == "air.threads_per_threadgroup" || tag == "reqd_work_group_size") &&
                       extra->operands.size() >= 4) {
                uint64_t x = 1, y = 1, z = 1;
                if (md_as_u64(mod, extra->operands[1], x) &&
                    md_as_u64(mod, extra->operands[2], y) &&
                    md_as_u64(mod, extra->operands[3], z)) {
                    ep.workgroup_size[0] = static_cast<uint16_t>(x > 0 ? x : 1);
                    ep.workgroup_size[1] = static_cast<uint16_t>(y > 0 ? y : 1);
                    ep.workgroup_size[2] = static_cast<uint16_t>(z > 0 ? z : 1);
                    ep.has_fixed_workgroup_size = true;
                }
            } else if (tag == "air.early_fragment_tests") {
                ep.early_fragment_tests = true;
            } else if (tag == "air.max_vertex_count" && extra->operands.size() >= 2) {
                uint64_t v = 0;
                if (md_as_u64(mod, extra->operands[1], v)) {
                    ep.max_vertices = static_cast<uint16_t>(v);
                }
            } else if (tag == "air.max_primitive_count" && extra->operands.size() >= 2) {
                uint64_t p = 0;
                if (md_as_u64(mod, extra->operands[1], p)) {
                    ep.max_primitives = static_cast<uint16_t>(p);
                }
            }
        }

        out_entries.push_back(std::move(ep));
    }
}

}

NVAirStatus decode_air_entry_points(
    const AirModule &mod,
    std::vector<AirEntryPoint> &out_entries,
    std::string &out_err) {
    out_entries.clear();

    uint16_t air_ver[3] = {2, 4, 0};
    uint16_t metal_ver[3] = {2, 4, 0};

    auto vit = mod.named_metadata.find("air.version");
    if (vit != mod.named_metadata.end() && !vit->second.empty()) {
        const AirMetadata *vm = resolve_md_0based(mod, vit->second[0]);
        if (vm && vm->kind == MdKind::Tuple) {
            for (size_t i = 0; i < 3 && i < vm->operands.size(); ++i) {
                uint64_t n = 0;
                if (md_as_u64(mod, vm->operands[i], n)) {
                    air_ver[i] = static_cast<uint16_t>(n);
                }
            }
        }
    }

    auto lit = mod.named_metadata.find("air.language_version");
    if (lit != mod.named_metadata.end() && !lit->second.empty()) {
        const AirMetadata *lm = resolve_md_0based(mod, lit->second[0]);
        if (lm && lm->kind == MdKind::Tuple) {
            size_t base = 0;
            std::string lang;
            if (!lm->operands.empty() && md_as_string(mod, lm->operands[0], lang)) {
                base = 1;
            }
            for (size_t i = 0; i < 3 && (base + i) < lm->operands.size(); ++i) {
                uint64_t n = 0;
                if (md_as_u64(mod, lm->operands[base + i], n)) {
                    metal_ver[i] = static_cast<uint16_t>(n);
                }
            }
        }
    }

    parse_stage_entries(mod, "air.vertex", NVAIR_STAGE_VERTEX, air_ver, metal_ver, out_entries);
    parse_stage_entries(mod, "air.fragment", NVAIR_STAGE_FRAGMENT, air_ver, metal_ver, out_entries);
    parse_stage_entries(mod, "air.kernel", NVAIR_STAGE_COMPUTE, air_ver, metal_ver, out_entries);
    parse_stage_entries(mod, "air.mesh", NVAIR_STAGE_MESH, air_ver, metal_ver, out_entries);
    parse_stage_entries(mod, "air.object", NVAIR_STAGE_OBJECT, air_ver, metal_ver, out_entries);

    // Also decode !air.function_constants if present (stored as { global_ptr, index, ... }).
    auto fcit = mod.named_metadata.find("air.function_constants");
    if (fcit != mod.named_metadata.end()) {
        auto &mut_mod = const_cast<AirModule &>(mod);
        for (uint32_t md_id : fcit->second) {
            const AirMetadata *fcm = resolve_md_0based(mod, md_id);
            if (!fcm || fcm->kind != MdKind::Tuple || fcm->operands.size() < 2) {
                continue;
            }
            const AirMetadata *gv_md = resolve_md_1based(mod, fcm->operands[0]);
            uint64_t fc_index = 0;
            if (gv_md && gv_md->kind == MdKind::Value &&
                md_as_u64(mod, fcm->operands[1], fc_index)) {
                mut_mod.func_const_globals[gv_md->value_id] = static_cast<uint32_t>(fc_index);
            }
        }
    }

    if (out_entries.empty()) {
        // Fallback: expose non-declaration functions if raw LLVM bitcode lacks !air.* metadata.
        for (uint32_t i = 0; i < mod.functions.size(); ++i) {
            if (!mod.functions[i].is_declaration) {
                AirEntryPoint ep;
                ep.stage = NVAIR_STAGE_COMPUTE;
                ep.func_index = i;
                ep.name = mod.functions[i].name;
                std::memcpy(ep.air_version, air_ver, sizeof(ep.air_version));
                std::memcpy(ep.metal_version, metal_ver, sizeof(ep.metal_version));
                out_entries.push_back(std::move(ep));
            }
        }
    }

    if (out_entries.empty()) {
        out_err = "no shader entry points found in AIR bitcode";
        return NVAIR_ERR_ENTRY_NOT_FOUND;
    }
    return NVAIR_OK;
}

}
