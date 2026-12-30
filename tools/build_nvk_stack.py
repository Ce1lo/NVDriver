#!/usr/bin/env python3
"""Build NVK.bundle with the Vulkan ICD and Zink OpenGL bridge."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import plistlib
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from build_mesa_nak import get_common_c_defines, run_checked, write_if_changed

REPO_ROOT = Path(__file__).resolve().parents[1]
NVK_DIR = REPO_ROOT / "src/userspace/nvk"
NVKMD_DARWIN_DIR = NVK_DIR / "nvkmd_darwin"
SHIMS_DIR = NVK_DIR / "nvk_darwin_shims"
NVGEFORCE_INC = REPO_ROOT / "src/kernel-darwin/nvgeforce/include"
# Zink opens this name via @rpath. The ICD is also the bundle executable.
ICD_NAME = "libvulkan.1.dylib"


def generate(jobs, gen: Path, workers: int) -> None:
    # Mesa generators import sibling modules and include other XML files.
    inputs = set()
    directories = set()
    for cmd, outputs, _, _ in jobs:
        for path in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
        for arg in cmd:
            path = Path(arg)
            if not path.is_absolute() or path in outputs:
                continue
            if path.is_dir():
                directories.add(path)
            elif path.is_file():
                inputs.add(path)
                if path.suffix in (".py", ".xml"):
                    directories.add(path.parent)
    for directory in directories:
        for pattern in ("*.py", "*.xml", "*.mako"):
            inputs.update(directory.glob(pattern))
    digest = hashlib.sha256(repr(jobs).encode())
    for path in sorted(inputs):
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    stamp = gen / "codegen.sha256"
    if stamp.exists() and stamp.read_text() == digest.hexdigest() and all(
        path.is_file() and path.stat().st_size for _, outputs, _, _ in jobs for path in outputs
    ):
        return
    stamp.unlink(missing_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(run_checked, cmd, cwd=cwd, capture_stdout_to=stdout) for cmd, _, stdout, cwd in jobs]
        for task in tasks:
            task.result()
    stamp.write_text(digest.hexdigest())


def compile_objects(sources, c_flags, cpp_flags, obj_dir: Path, jobs: int) -> list[Path]:
    obj_dir.mkdir(parents=True, exist_ok=True)

    def compile_one(item):
        src, extra = item
        cpp = src.suffix in (".cpp", ".cc", ".mm")
        flags = (cpp_flags if cpp else c_flags) + extra
        key = hashlib.sha256("\0".join([str(src), *flags]).encode()).hexdigest()[:16]
        obj = obj_dir / f"{src.stem}_{key}.o"
        dep = obj.with_suffix(".d")
        if obj.is_file() and dep.is_file():
            files = shlex.split(dep.read_text().replace("\\\n", " ").split(":", 1)[1])
            stamp = obj.stat().st_mtime_ns
            if files and all(os.path.isfile(path) and os.stat(path).st_mtime_ns <= stamp for path in files):
                return obj
        run_checked(["xcrun", "clang++" if cpp else "clang", *flags, "-MMD", "-MF", str(dep),
                     "-c", str(src), "-o", str(obj)])
        return obj

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(compile_one, sources))


def compile_archive(sources, c_flags, cpp_flags, obj_dir: Path, archive: Path, jobs: int, entrypoints=()) -> None:
    objects = compile_objects(sources, c_flags, cpp_flags, obj_dir, jobs)
    if entrypoints:
        symbols = run_checked(["xcrun", "nm", "-gjU", *map(str, objects)]).stdout
        defined = {line[1:] for line in symbols.splitlines() if line.startswith("_")}
        resolved = [(resolve_macos_weak_entrypoints(src, defined), flags) for src, flags in entrypoints]
        objects.extend(compile_objects(resolved, c_flags, cpp_flags, obj_dir, jobs))

    archive.unlink(missing_ok=True)
    run_checked(["ar", "rcs", str(archive), *map(str, objects)])
    print(f"[nvk] {archive.name} ({len(objects)} objects)", flush=True)


def link(args, output: Path, inputs: list[str]) -> None:
    run_checked(["xcrun", "clang++", "-arch", "x86_64", f"-mmacosx-version-min={args.minos}",
                 "-dynamiclib", *args.lto, "-install_name", f"@loader_path/{output.name}",
                 "-Wl,-rpath,@loader_path", "-Wl,-dead_strip", *inputs, "-o", str(output)])
    if output.name != ICD_NAME:
        run_checked(["codesign", "--force", "--sign", args.sign, "--timestamp=none", str(output)])
    print(f"[nvk] {output.name}", flush=True)


def generate_nvk(py: str, mesa: Path, gen: Path, workers: int) -> None:
    vk_xml = mesa / "src/vulkan/registry/vk.xml"
    vk_util = mesa / "src/vulkan/util"
    vk_rt = mesa / "src/vulkan/runtime"
    spv_dir = mesa / "src/compiler/spirv"
    nvk_dir = mesa / "src/nouveau/vulkan"

    write_if_changed(gen / "git_sha1.h", '#define MESA_GIT_SHA1 " (nvdriver-nvkmd-darwin)"\n')
    driconf_h = gen / "util/driconf_static.h"
    jobs = [
        ([py, str(mesa / "src/util/driconf_static.py"), str(mesa / "src/util/00-mesa-defaults.conf"),
          str(nvk_dir / "00-nvk-defaults.conf"), str(driconf_h)], [driconf_h]),
        (
            [py, str(spv_dir / "vtn_gather_types_c.py"), str(spv_dir / "spirv.core.grammar.json"),
             str(gen / "compiler/spirv/vtn_gather_types.c")],
            [gen / "compiler/spirv/vtn_gather_types.c"],
        ),
        (
            [py, str(spv_dir / "spirv_info_gen.py"), "--json", str(spv_dir / "spirv.core.grammar.json"),
             "--out-h", str(gen / "compiler/spirv/spirv_info.h"),
             "--out-c", str(gen / "compiler/spirv/spirv_info.c")],
            [gen / "compiler/spirv/spirv_info.h", gen / "compiler/spirv/spirv_info.c"],
        ),
        (
            [py, str(spv_dir / "vtn_generator_ids_h.py"), str(spv_dir / "spir-v.xml"),
             str(gen / "compiler/spirv/vtn_generator_ids.h")],
            [gen / "compiler/spirv/vtn_generator_ids.h"],
        ),
        (
            [py, str(vk_util / "vk_dispatch_table_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/util/vk_dispatch_table.c"),
             "--out-h", str(gen / "vulkan/util/vk_dispatch_table.h")],
            [gen / "vulkan/util/vk_dispatch_table.c", gen / "vulkan/util/vk_dispatch_table.h"],
        ),
        (
            [py, str(vk_util / "gen_enum_to_str.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/util/vk_enum_to_str.c"),
             "--out-h", str(gen / "vulkan/util/vk_enum_to_str.h"),
             "--out-d", str(gen / "vulkan/util/vk_enum_defines.h")],
            [gen / "vulkan/util/vk_enum_to_str.c", gen / "vulkan/util/vk_enum_to_str.h",
             gen / "vulkan/util/vk_enum_defines.h"],
        ),
        (
            [py, str(vk_util / "vk_struct_type_cast_gen.py"), "--xml", str(vk_xml),
             "--out", str(gen / "vulkan/util/vk_struct_type_cast.h")],
            [gen / "vulkan/util/vk_struct_type_cast.h"],
        ),
        (
            [py, str(vk_util / "vk_extensions_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/util/vk_extensions.c"),
             "--out-h", str(gen / "vulkan/util/vk_extensions.h")],
            [gen / "vulkan/util/vk_extensions.c", gen / "vulkan/util/vk_extensions.h"],
        ),
        (
            [py, str(vk_util / "vk_entrypoints_gen.py"), "--xml", str(vk_xml), "--proto", "--weak",
             "--out-h", str(gen / "vulkan/runtime/vk_common_entrypoints.h"),
             "--out-c", str(gen / "vulkan/runtime/vk_common_entrypoints.c"),
             "--prefix", "vk_common"],
            [gen / "vulkan/runtime/vk_common_entrypoints.h", gen / "vulkan/runtime/vk_common_entrypoints.c"],
        ),
        (
            [py, str(vk_util / "vk_cmd_queue_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/runtime/vk_cmd_queue.c"),
             "--out-h", str(gen / "vulkan/runtime/vk_cmd_queue.h")],
            [gen / "vulkan/runtime/vk_cmd_queue.c", gen / "vulkan/runtime/vk_cmd_queue.h"],
        ),
        (
            [py, str(vk_util / "vk_entrypoints_gen.py"), "--xml", str(vk_xml), "--proto", "--weak",
             "--out-h", str(gen / "vulkan/runtime/vk_cmd_enqueue_entrypoints.h"),
             "--out-c", str(gen / "vulkan/runtime/vk_cmd_enqueue_entrypoints.c"),
             "--prefix", "vk_cmd_enqueue", "--prefix", "vk_cmd_enqueue_unless_primary"],
            [gen / "vulkan/runtime/vk_cmd_enqueue_entrypoints.h",
             gen / "vulkan/runtime/vk_cmd_enqueue_entrypoints.c"],
        ),
        (
            [py, str(vk_util / "vk_dispatch_trampolines_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/runtime/vk_dispatch_trampolines.c"),
             "--out-h", str(gen / "vulkan/runtime/vk_dispatch_trampolines.h")],
            [gen / "vulkan/runtime/vk_dispatch_trampolines.c",
             gen / "vulkan/runtime/vk_dispatch_trampolines.h"],
        ),
        (
            [py, str(vk_util / "vk_physical_device_features_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/runtime/vk_physical_device_features.c"),
             "--out-h", str(gen / "vulkan/runtime/vk_physical_device_features.h")],
            [gen / "vulkan/runtime/vk_physical_device_features.c",
             gen / "vulkan/runtime/vk_physical_device_features.h"],
        ),
        (
            [py, str(vk_util / "vk_physical_device_properties_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/runtime/vk_physical_device_properties.c"),
             "--out-h", str(gen / "vulkan/runtime/vk_physical_device_properties.h")],
            [gen / "vulkan/runtime/vk_physical_device_properties.c",
             gen / "vulkan/runtime/vk_physical_device_properties.h"],
        ),
        (
            [py, str(vk_util / "vk_physical_device_spirv_caps_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/runtime/vk_physical_device_spirv_caps.c")],
            [gen / "vulkan/runtime/vk_physical_device_spirv_caps.c"],
        ),
        (
            [py, str(vk_util / "vk_synchronization_helpers_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/runtime/vk_synchronization_helpers.c")],
            [gen / "vulkan/runtime/vk_synchronization_helpers.c"],
        ),
        (
            [py, str(vk_rt / "vk_format_info_gen.py"), "--xml", str(vk_xml),
             "--out-c", str(gen / "vulkan/runtime/vk_format_info.c"),
             "--out-h", str(gen / "vulkan/runtime/vk_format_info.h")],
            [gen / "vulkan/runtime/vk_format_info.c", gen / "vulkan/runtime/vk_format_info.h"],
        ),
        (
            [py, str(vk_util / "vk_entrypoints_gen.py"), "--xml", str(vk_xml), "--proto", "--weak",
             "--out-h", str(gen / "nouveau/vulkan/nvk_entrypoints.h"),
             "--out-c", str(gen / "nouveau/vulkan/nvk_entrypoints.c"),
             "--prefix", "nvk"],
            [gen / "nouveau/vulkan/nvk_entrypoints.h", gen / "nouveau/vulkan/nvk_entrypoints.c"],
        ),
        (
            [py, str(nvk_dir / "nvk_drirc_gen.py"),
             "--import-path", str(mesa / "src/util"),
             "--drirc-src", str(gen / "nouveau/vulkan/nvk_drirc.c"),
             "--drirc-hdr", str(gen / "nouveau/vulkan/nvk_drirc.h"),
             "--validate", str(nvk_dir / "00-nvk-defaults.conf")],
            [gen / "nouveau/vulkan/nvk_drirc.c", gen / "nouveau/vulkan/nvk_drirc.h"],
        ),
    ]

    generate([(cmd, outputs, None, None) for cmd, outputs in jobs], gen, workers)


def resolve_macos_weak_entrypoints(entrypoints_c: Path, defined: set[str]) -> Path:
    """Resolve optional weak Vulkan entrypoints against this target's Mach-O symbols."""
    out_c = entrypoints_c.with_suffix(".macos.c")
    pat = re.compile(r"^(\s*\.\w+\s*=\s*)(\w+)(,\s*)$")
    src_lines = entrypoints_c.read_text(encoding="utf-8").splitlines(keepends=True)
    out_lines: list[str] = []
    wired = 0
    nulled = 0
    for line in src_lines:
        m = pat.match(line)
        if m:
            lhs, sym, rhs = m.groups()
            if sym in defined:
                out_lines.append(line)
                wired += 1
            else:
                out_lines.append(f"{lhs}NULL{rhs}")
                nulled += 1
        else:
            out_lines.append(line)
    write_if_changed(out_c, "".join(out_lines))
    print(f"[nvk-darwin] resolved {out_c.name}: {wired} wired, {nulled} optional -> NULL", flush=True)
    return out_c


def mesa_flags(args, includes: list[Path]) -> list[str]:
    defines = get_common_c_defines(is_windows=False, is_macos=True)
    version = (args.mesa / "VERSION").read_text().strip()
    return [
        *args.flags, "-fPIC", "-fno-math-errno", "-fno-trapping-math",
        "-Wno-unused-parameter", "-Wno-sign-compare", "-Wno-missing-field-initializers",
        "-Wno-initializer-overrides", "-Wno-gnu-variable-sized-type-not-at-end", "-Wno-c23-extensions",
        *(flag for flag in defines if not flag.startswith("-DPACKAGE_VERSION=")),
        f'-DPACKAGE_VERSION="{version}"', "-DNO_REGEX=1", "-DUSE_SSE41=1", "-DUSE_GCC_ATOMIC_BUILTINS=1",
        "-DHAVE_ZLIB=1", "-DHAVE_COMPRESSION=1", "-DENABLE_SHADER_CACHE=1", "-DVK_USE_PLATFORM_METAL_EXT=1",
        *(f"-I{path}" for path in includes),
    ]


def build_nvk(args) -> None:
    mesa, nak_dir, dist = args.mesa, args.nak_dir, args.out
    build = args.build_dir / "nvk"
    gen = build / "gen"
    generate_nvk(sys.executable, mesa, gen, args.jobs)
    nak_gen = nak_dir / "gen"
    inc_dirs = [
        NVGEFORCE_INC,
        NVK_DIR,
        SHIMS_DIR,
        gen,
        gen / "util",
        gen / "compiler/spirv",
        gen / "vulkan/util",
        gen / "vulkan/runtime",
        gen / "nouveau/vulkan",
        nak_gen,
        nak_gen / "util",
        nak_gen / "util/format",
        nak_gen / "compiler",
        nak_gen / "compiler/glsl",
        nak_gen / "compiler/nir",
        nak_gen / "nouveau/headers",
        nak_gen / "nouveau/nil",
        nak_gen / "nouveau/compiler",
        mesa / "include",
        mesa / "src",
        mesa / "src/util",
        mesa / "src/compiler",
        mesa / "src/compiler/nir",
        mesa / "src/compiler/spirv",
        mesa / "src/vulkan/util",
        mesa / "src/vulkan/runtime",
        mesa / "src/vulkan/wsi",
        mesa / "src/nouveau/headers",
        mesa / "src/nouveau/headers/nvidia/classes",
        mesa / "src/nouveau/mme",
        mesa / "src/nouveau/nil",
        mesa / "src/nouveau/compiler",
        mesa / "src/nouveau/vulkan",
    ]

    common_flags = mesa_flags(args, inc_dirs) + [
        "-std=gnu11", "-fblocks", "-DVK_USE_PLATFORM_MACOS_MVK", "-DVIDEO_CODEC_H264DEC=0", "-DMESA_VK_LOG=1",
    ]

    # NVK and the Vulkan runtime require vk_image.drm_format_mod.
    vk_drm_flags = ["-DDETECT_OS_BSD=1", "-DHAVE_LIBDRM=1"]

    util_extra_srcs = [
        (mesa / "src/util/xmlconfig.c", []),
        (mesa / "src/util/os_file.c", []),
        (mesa / "src/util/os_file_notify.c", []),
        (mesa / "src/util/u_cpu_detect.c", []),
        (mesa / "src/util/u_idalloc.c", []),
        (mesa / "src/util/compress.c", []),
        (mesa / "src/util/disk_cache.c", []),
        (mesa / "src/util/disk_cache_os.c", []),
        (mesa / "src/util/fossilize_db.c", []),
        (mesa / "src/util/mesa_cache_db.c", []),
        (mesa / "src/util/mesa_cache_db_multipart.c", []),
    ]
    lib_util_extra = build / "libmesa_util_extra.a"
    compile_archive(util_extra_srcs, common_flags, None, build / "obj/util_extra", lib_util_extra, args.jobs)

    spv_files = [
        "gl_spirv.c", "spirv_to_nir.c", "vtn_alu.c", "vtn_amd.c",
        "vtn_cfg.c", "vtn_cmat.c", "vtn_constants.c", "vtn_debug.c",
        "vtn_glsl450.c", "vtn_opencl.c", "vtn_structured_cfg.c",
        "vtn_subgroup.c", "vtn_variables.c",
    ]
    vtn_srcs = [(mesa / "src/compiler/spirv" / f, []) for f in spv_files] + [
        (gen / "compiler/spirv/spirv_info.c", []),
        (gen / "compiler/spirv/vtn_gather_types.c", []),
    ]
    lib_vtn = build / "libvtn.a"
    compile_archive(vtn_srcs, common_flags, None, build / "obj/vtn", lib_vtn, args.jobs)

    mme_files = [
        "mme_fermi.c", "mme_fermi_builder.c", "mme_fermi_sim.c",
        "mme_sim.c", "mme_tu104.c", "mme_tu104_builder.c", "mme_tu104_sim.c",
    ]
    lib_mme = build / "libnouveau_mme.a"
    compile_archive([(mesa / "src/nouveau/mme" / f, []) for f in mme_files], common_flags, None, build / "obj/mme", lib_mme, args.jobs)

    vk_util_srcs = [
        (mesa / "src/vulkan/util/vk_alloc.c", []),
        (mesa / "src/vulkan/util/vk_format.c", []),
        (mesa / "src/vulkan/util/vk_util.c", []),
        (gen / "vulkan/util/vk_dispatch_table.c", []),
        (gen / "vulkan/util/vk_enum_to_str.c", []),
        (gen / "vulkan/util/vk_extensions.c", []),
    ]
    lib_vk_util = build / "libvulkan_util.a"
    compile_archive(vk_util_srcs, common_flags, None, build / "obj/vk_util", lib_vk_util, args.jobs)

    vk_rt_files = [
        "rmv/vk_rmv_common.c", "rmv/vk_rmv_exporter.c",
        "vk_app_workarounds.c", "vk_blend.c", "vk_buffer.c", "vk_buffer_view.c",
        "vk_cmd_copy.c", "vk_cmd_enqueue.c", "vk_command_buffer.c", "vk_command_pool.c",
        "vk_debug_report.c", "vk_debug_utils.c", "vk_deferred_operation.c",
        "vk_descriptor_set_layout.c", "vk_descriptors.c", "vk_descriptor_update_template.c",
        "vk_device.c", "vk_device_generated_commands.c", "vk_device_memory.c",
        "vk_fence.c", "vk_framebuffer.c", "vk_frame_pacer.c", "vk_graphics_state.c",
        "vk_image.c", "vk_log.c", "vk_memory.c", "vk_meta_object_list.c",
        "vk_object.c", "vk_physical_device.c", "vk_pipeline_layout.c", "vk_query_pool.c",
        "vk_queue.c", "vk_render_pass.c", "vk_sampler.c", "vk_semaphore.c",
        "vk_standard_sample_locations.c", "vk_sync.c", "vk_sync_binary.c",
        "vk_sync_dummy.c", "vk_sync_timeline.c", "vk_synchronization.c",
        "vk_video.c", "vk_ycbcr_conversion.c",
        "vk_meta.c", "vk_meta_blit_resolve.c", "vk_meta_clear.c",
        "vk_meta_copy_fill_update.c", "vk_meta_draw_rects.c", "vk_nir.c",
        "vk_nir_convert_ycbcr.c", "vk_nir_lower_descriptor_heaps.c",
        "vk_pipeline.c", "vk_pipeline_cache.c", "vk_shader.c", "vk_shader_module.c",
        "vk_texcompress_etc2.c",
    ]
    vk_rt_srcs = [(mesa / "src/vulkan/runtime" / f, vk_drm_flags) for f in vk_rt_files] + [
        (mesa / "src/vulkan/runtime/vk_instance.c", ["-DVK_LITE_RUNTIME_INSTANCE=0"] + vk_drm_flags),
        (gen / "vulkan/runtime/vk_cmd_queue.c", vk_drm_flags),
        (gen / "vulkan/runtime/vk_dispatch_trampolines.c", vk_drm_flags),
        (gen / "vulkan/runtime/vk_format_info.c", vk_drm_flags),
        (gen / "vulkan/runtime/vk_physical_device_features.c", vk_drm_flags),
        (gen / "vulkan/runtime/vk_physical_device_properties.c", vk_drm_flags),
        (gen / "vulkan/runtime/vk_physical_device_spirv_caps.c", vk_drm_flags),
        (gen / "vulkan/runtime/vk_synchronization_helpers.c", vk_drm_flags),
    ]
    lib_vk_rt = build / "libvulkan_runtime.a"
    compile_archive(
        vk_rt_srcs, common_flags, None, build / "obj/vk_rt", lib_vk_rt, args.jobs,
        entrypoints=[(gen / "vulkan/runtime/vk_common_entrypoints.c", vk_drm_flags),
                     (gen / "vulkan/runtime/vk_cmd_enqueue_entrypoints.c", vk_drm_flags)],
    )

    nvk_core_files = [
        "nvk_acceleration_structure.c",
        "nvk_buffer.c", "nvk_buffer_view.c",
        "nvk_cmd_buffer.c", "nvk_cmd_clear.c", "nvk_cmd_copy.c",
        "nvk_cmd_dispatch.c", "nvk_cmd_draw.c", "nvk_cmd_indirect.c",
        "nvk_cmd_meta.c", "nvk_cmd_pool.c", "nvk_cmd_video.c",
        "nvk_descriptor_set.c", "nvk_descriptor_set_layout.c", "nvk_descriptor_table.c",
        "nvk_device.c", "nvk_device_memory.c",
        "nvk_edb_bview_cache.c", "nvk_event.c", "nvk_format.c",
        "nvk_heap.c", "nvk_host_copy.c", "nvk_image.c", "nvk_image_view.c",
        "nvk_indirect_execution_set.c",
        "nvk_mem_arena.c", "nvk_mem_stream.c", "nvk_mme.c",
        "nvk_nir_lower_descriptors.c", "nvk_nir_lower_mesh_shader.c",
        "nvk_physical_device.c", "nvk_query_pool.c", "nvk_queue.c",
        "nvk_sampler.c", "nvk_shader.c", "nvk_upload_queue.c", "nvk_video_session.c",
        "nvkmd/nvkmd.c",
    ]
    nvk_srcs: list[tuple[Path, list[str]]] = [
        (mesa / "src/nouveau/vulkan" / rel, vk_drm_flags) for rel in nvk_core_files
    ]
    # Only the NVK instance translation unit needs the Darwin platform hooks.
    nvk_srcs.extend([
        (mesa / "src/nouveau/vulkan/nvk_instance.c", vk_drm_flags + [
            "-Dbuild_id_length=nvk_darwin_padded_id_size",
            "-Dvk_instance_init=nvk_darwin_instance_init",
            "-Dvk_enumerate_instance_extension_properties=nvk_darwin_enumerate_extensions",
            "-Dnvk_create_drm_physical_device=nvk_darwin_create_physical_device",
        ]),
        (gen / "nouveau/vulkan/nvk_drirc.c", vk_drm_flags),
        (NVKMD_DARWIN_DIR / "nvkmd_darwin_ioaccel.c", []),
        (NVKMD_DARWIN_DIR / "nvkmd_darwin_pdev.c", vk_drm_flags),
        (NVKMD_DARWIN_DIR / "nvkmd_darwin_dev.c", vk_drm_flags),
        (NVKMD_DARWIN_DIR / "nvkmd_darwin_va.c", vk_drm_flags),
        (NVKMD_DARWIN_DIR / "nvkmd_darwin_mem.c", vk_drm_flags),
        (NVKMD_DARWIN_DIR / "nvkmd_darwin_sync.c", vk_drm_flags),
        (NVKMD_DARWIN_DIR / "nvkmd_darwin_ctx.c", vk_drm_flags),
        (SHIMS_DIR / "nvk_darwin_shims.c", vk_drm_flags),
        (SHIMS_DIR / "nvkcl_nir.c", []),
    ])
    lib_nvk = build / "libnvk.a"
    compile_archive(
        nvk_srcs, common_flags, None, build / "obj/nvk", lib_nvk, args.jobs,
        entrypoints=[(gen / "nouveau/vulkan/nvk_entrypoints.c", vk_drm_flags)],
    )

    (wsi,) = compile_objects(
        [(NVK_DIR / "wsi/nvk_darwin_wsi.mm", ["-Wextra", "-Wall"])], None,
        [*args.objc_flags, *get_common_c_defines(is_windows=False, is_macos=True),
         f"-I{mesa / 'include'}", f"-I{mesa / 'src'}", f"-I{gen / 'vulkan/util'}"],
        build / "obj/wsi", args.jobs,
    )
    link(args, dist / ICD_NAME, [
        str(wsi),
        "-Wl,-exported_symbol,_vk_icdGetInstanceProcAddr",
        "-Wl,-exported_symbol,_vk_icdGetPhysicalDeviceProcAddr",
        "-Wl,-exported_symbol,_vk_icdNegotiateLoaderICDInterfaceVersion",
        "-Wl,-exported_symbol,_vkGetInstanceProcAddr",
        "-Wl,-exported_symbol,_vkGetDeviceProcAddr",
        "-Wl,-exported_symbol,_nvk_wsi_present_zink",
        "-framework", "Cocoa", "-framework", "QuartzCore", "-framework", "IOSurface", "-framework", "Metal",
        "-Wl,-force_load", str(lib_nvk),
        "-Wl,-force_load", str(lib_vk_rt),
        str(lib_vk_util),
        str(lib_mme),
        str(lib_vtn),
        str(nak_dir / "libnak.a"),
        str(nak_dir / "libnak_rs.a"),
        str(nak_dir / "libnil_rs.a"),
        str(nak_dir / "libnir.a"),
        str(nak_dir / "libnvidia_headers.a"),
        str(nak_dir / "libmesa_util.a"),
        str(lib_util_extra),
        "-framework", "IOKit",
        "-framework", "CoreFoundation",
        "-lz",
        "-lm",
        "-lpthread",
    ])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", choices=("Debug", "Release"), default=os.environ.get("CONFIGURATION", "Debug"))
    ap.add_argument("--mesa", type=Path, default=REPO_ROOT / "mesa")
    ap.add_argument("--nak-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--build-dir", type=Path, required=True)
    ap.add_argument("--min-macos", dest="minos", default=os.environ.get("MACOSX_DEPLOYMENT_TARGET", "13.0"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 8)
    args = ap.parse_args()
    args.mesa = args.mesa.resolve()
    args.nak_dir = args.nak_dir.resolve()
    args.build_dir = args.build_dir.resolve()
    args.bundle = args.out_dir.resolve() / "NVK.bundle"
    args.out = args.bundle / "Contents/MacOS"
    args.sign = os.environ.get("SIGNING_IDENTITY") or "-"
    debug = args.config == "Debug"
    args.lto = [] if debug else ["-flto=thin"]
    args.flags = ["-arch", "x86_64", f"-mmacosx-version-min={args.minos}", "-fvisibility=hidden",
                  "-Wno-deprecated-declarations", "-msse4.2", "-mpopcnt", *args.lto,
                  *(["-O0", "-g"] if debug else ["-O3", "-DNDEBUG"])]
    args.objc_flags = [*args.flags, "-std=gnu++17", "-fobjc-arc"]
    if sys.version_info < (3, 10):
        ap.error("Set MESA_PYTHON to Python 3.10 or newer with Mako and PyYAML.")
    args.out.mkdir(parents=True, exist_ok=True)
    build_nvk(args)


if __name__ == "__main__":
    main()
