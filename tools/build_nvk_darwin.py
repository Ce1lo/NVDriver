#!/usr/bin/env python3
"""Zero-source-rewrite macOS builder for Mesa NVK (libvulkan_nouveau.dylib) on nvkmd_darwin.

Compiles unmodified upstream Mesa sources directly against nvkmd_darwin
(IOAccelerator.framework -> NVGeForce -> NVRMOpenKPI -> OGKM/GSP):
  - ZERO modifications to mesa/ or open-gpu-kernel-modules/ submodules
  - ZERO build-time source rewriting of Mesa C/H files
  - ZERO OGKM headers required in userspace
  - Universal macOS 13.0+ (x86_64) targeting Ventura through Tahoe+
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NVK_DIR = REPO_ROOT / "src/userspace/nvk"
NVKMD_DARWIN_DIR = NVK_DIR / "nvkmd_darwin"
SHIMS_DIR = NVK_DIR / "nvk_darwin_shims"
NVGEFORCE_INC = REPO_ROOT / "src/kernel-darwin/nvgeforce/include"


def run_checked(cmd: list[str], cwd: Path | None = None) -> None:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(f"[FAIL] {' '.join(cmd)}\n")
        if res.stdout:
            sys.stderr.write(res.stdout[-4000:])
        if res.stderr:
            sys.stderr.write(res.stderr[-4000:])
        raise subprocess.CalledProcessError(res.returncode, cmd)


def write_if_changed(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = content.encode("utf-8")
    if path.is_file() and path.read_bytes() == data:
        return
    path.write_bytes(data)


def find_mesa_dir(explicit: Path | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("NVDRV_MESA_DIR"):
        candidates.append(Path(os.environ["NVDRV_MESA_DIR"]))
    candidates.extend([
        REPO_ROOT / "mesa",
        Path("/Users/taingo/Projects/NVDriver/mesa"),
    ])
    for c in candidates:
        if (c / "src/nouveau/vulkan/nvk_instance.c").is_file():
            return c.resolve()
    raise FileNotFoundError("Unmodified Mesa checkout not found; pass --mesa or init submodule.")


def find_nak_dir(explicit: Path | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("NVDRV_NAK_DIR"):
        candidates.append(Path(os.environ["NVDRV_NAK_DIR"]))
    candidates.extend([
        REPO_ROOT / "build/mesa-nak",
        REPO_ROOT / "build/Release/NVMesaNAK",
        REPO_ROOT / "build/metal-work/DD/Build/Products/Release/NVMesaNAK",
        Path("/Users/taingo/Projects/NVDriver/build/metal-work/DD/Build/Products/Release/NVMesaNAK"),
    ])
    for c in candidates:
        if (c / "libnak_rs.a").is_file() and (c / "libnir.a").is_file():
            return c.resolve()
    raise FileNotFoundError("NVMesaNAK static libraries not found; run tools/build_mesa_nak.py or pass --nak-dir.")


def run_codegen(py: str, mesa: Path, gen: Path) -> None:
    t0 = time.time()
    vk_xml = mesa / "src/vulkan/registry/vk.xml"
    vk_util = mesa / "src/vulkan/util"
    vk_rt = mesa / "src/vulkan/runtime"
    spv_dir = mesa / "src/compiler/spirv"
    nvk_dir = mesa / "src/nouveau/vulkan"

    for sub in ("compiler/spirv", "vulkan/util", "vulkan/runtime", "nouveau/vulkan", "util"):
        (gen / sub).mkdir(parents=True, exist_ok=True)

    write_if_changed(gen / "git_sha1.h", '#define MESA_GIT_SHA1 " (nvdriver-nvkmd-darwin)"\n')
    driconf_h = gen / "util/driconf_static.h"
    if not driconf_h.is_file() or "struct driconf_device" not in driconf_h.read_text(encoding="utf-8"):
        run_checked([
            py, str(mesa / "src/util/driconf_static.py"),
            str(mesa / "src/util/00-mesa-defaults.conf"),
            str(nvk_dir / "00-nvk-defaults.conf"),
            str(driconf_h),
        ])

    jobs: list[tuple[list[str], list[Path]]] = [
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

    todo = [cmd for cmd, outs in jobs if not all(o.is_file() for o in outs)]
    if todo:
        print(f"[nvk-darwin] running {len(todo)} unmodified Mesa Python codegen jobs...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 8) as ex:
            for fut in [ex.submit(run_checked, cmd) for cmd in todo]:
                fut.result()
        print(f"[nvk-darwin] codegen done in {time.time() - t0:.1f}s", flush=True)
    else:
        print("[nvk-darwin] codegen up to date", flush=True)


def compile_archive(
    name: str,
    sources: list[tuple[Path, list[str]]],
    out_a: Path,
    obj_dir: Path,
    base_flags: list[str],
    jobs: int,
) -> None:
    obj_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    local_hdrs = list(NVKMD_DARWIN_DIR.glob("*.h")) + list(SHIMS_DIR.rglob("*.h")) + list(NVGEFORCE_INC.rglob("*.h"))
    local_hdr_mtime = max((p.stat().st_mtime for p in local_hdrs), default=0.0)

    def compile_one(item: tuple[Path, list[str]]) -> Path:
        src, extra = item
        flags = extra + base_flags
        key = hashlib.sha256((str(src.resolve()) + "\0" + "\0".join(flags)).encode()).hexdigest()[:12]
        obj = obj_dir / f"{src.stem}_{key}.o"
        dep_mtime = src.stat().st_mtime
        if str(src).startswith(str(NVK_DIR)):
            dep_mtime = max(dep_mtime, local_hdr_mtime)
        if obj.is_file() and obj.stat().st_mtime >= dep_mtime:
            return obj
        run_checked(["xcrun", "clang"] + flags + ["-c", str(src), "-o", str(obj)])
        return obj

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        objs = list(ex.map(compile_one, sources))

    if out_a.exists():
        out_a.unlink()
    run_checked(["ar", "rcs", str(out_a)] + [str(o) for o in objs])
    print(f"[nvk-darwin] built {out_a.name} ({len(objs)} objs, {time.time() - t0:.1f}s)", flush=True)


def resolve_macos_weak_entrypoints(entrypoints_c: Path, archive_paths: list[Path], out_c: Path) -> None:
    """Resolve optional weak Vulkan entrypoints strictly against compiled symbols for Mach-O ld64."""
    defined: set[str] = set()
    for a in archive_paths:
        res = subprocess.run(["xcrun", "nm", "-U", str(a)], capture_output=True, text=True, check=True)
        for line in res.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[1] in ("T", "t", "D", "d", "S", "s", "C", "B", "R"):
                sym = parts[2]
            elif len(parts) == 2 and parts[0] in ("T", "t", "D", "d", "S", "s", "C", "B", "R"):
                sym = parts[1]
            else:
                continue
            if sym.startswith("_"):
                sym = sym[1:]
            defined.add(sym)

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


def main() -> int:
    ap = argparse.ArgumentParser(description="Build libvulkan_nouveau.dylib (Mesa NVK on nvkmd_darwin).")
    ap.add_argument("--mesa", type=Path, default=None)
    ap.add_argument("--nak-dir", type=Path, default=None)
    ap.add_argument("--build-dir", type=Path, default=REPO_ROOT / "build/Release/nvk-obj/nvk")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "build/Release/nvk")
    ap.add_argument("--python", type=str, default=os.environ.get("NVDRV_PYTHON", sys.executable))
    ap.add_argument("--minos", type=str, default=os.environ.get("MACOSX_DEPLOYMENT_TARGET", "13.0"))
    ap.add_argument("--sign", type=str, default=os.environ.get("SIGNING_IDENTITY", "-"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--no-lto", action="store_true")
    args = ap.parse_args()
    use_lto = (not args.debug) and (not args.no_lto)

    mesa = find_mesa_dir(args.mesa)
    nak_dir = find_nak_dir(args.nak_dir)
    py = args.python
    build = args.build_dir.resolve()
    gen = build / "gen"
    dist = args.out.resolve()
    dist.mkdir(parents=True, exist_ok=True)

    run_codegen(py, mesa, gen)
    nak_gen = nak_dir / "gen"

    # ZERO Mesa source overlays — purely our Darwin shims + generated headers + unmodified Mesa!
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

    mesa_ver = (mesa / "VERSION").read_text(encoding="utf-8").strip() if (mesa / "VERSION").is_file() else "0.0.0"
    common_flags = [
        "-arch", "x86_64",
        f"-mmacosx-version-min={args.minos}",
        "-std=gnu11",
        "-O3" if not args.debug else "-O1",
        "-g" if args.debug else "-DNDEBUG",
        "-msse4.2",
        "-mpopcnt",
        "-fPIC",
        "-fblocks",
        "-fvisibility=hidden",
        "-fno-math-errno",
        "-fno-trapping-math",
    ] + (["-flto=thin"] if use_lto else []) + [
        "-Wno-unused-parameter",
        "-Wno-sign-compare",
        "-Wno-missing-field-initializers",
        "-Wno-initializer-overrides",
        "-Wno-gnu-variable-sized-type-not-at-end",
        "-Wno-deprecated-declarations",
        "-Wno-c23-extensions",
        "-Wno-return-mismatch",
        f'-DPACKAGE_VERSION="{mesa_ver}"',
        '-DPACKAGE_BUGREPORT=""',
        "-D__STDC_CONSTANT_MACROS",
        "-D__STDC_FORMAT_MACROS",
        "-D__STDC_LIMIT_MACROS",
        "-DXXH_FORCE_ALIGN_CHECK=0",
        "-DXXH_FORCE_MEMORY_ACCESS=2",
        "-DUSE_SSE41=1",
        "-DUSE_GCC_ATOMIC_BUILTINS=1",
        "-DWITH_XMLCONFIG=0",
        "-DNO_REGEX=1",
        "-DHAVE_GFX_COMPUTE=1",
        "-DHAVE_PTHREAD=1",
        "-DHAVE_DLFCN_H=1",
        "-DHAVE_DLADDR=1",
        "-DHAVE_FLOCK=1",
        "-DHAVE_POSIX_MEMALIGN=1",
        "-DHAVE_SYSCONF=1",
        "-DHAVE_SC_PHYS_PAGES=1",
        "-DHAVE_STRTOK_R=1",
        "-DHAVE_STRTOD_L=1",
        "-DHAVE_XLOCALE_H=1",
        "-DHAVE_BSD_QSORT_R=1",
        "-DHAVE_TIMESPEC_GET=1",
        "-DHAVE_MKOSTEMP=1",
        "-DHAVE_DIRENT_D_TYPE=1",
        "-DHAVE_POLL_H=1",
        "-DHAVE_FUNC_ATTRIBUTE_COLD=1",
        "-DHAVE_FUNC_ATTRIBUTE_CONST=1",
        "-DHAVE_FUNC_ATTRIBUTE_FLATTEN=1",
        "-DHAVE_FUNC_ATTRIBUTE_FORMAT=1",
        "-DHAVE_FUNC_ATTRIBUTE_MALLOC=1",
        "-DHAVE_FUNC_ATTRIBUTE_NORETURN=1",
        "-DHAVE_FUNC_ATTRIBUTE_PACKED=1",
        "-DHAVE_FUNC_ATTRIBUTE_PURE=1",
        "-DHAVE_FUNC_ATTRIBUTE_RETURNS_NONNULL=1",
        "-DHAVE_FUNC_ATTRIBUTE_UNUSED=1",
        "-DHAVE_FUNC_ATTRIBUTE_WARN_UNUSED_RESULT=1",
        "-DHAVE_FUNC_ATTRIBUTE_WEAK=1",
        "-DHAVE___BUILTIN_BSWAP32=1",
        "-DHAVE___BUILTIN_BSWAP64=1",
        "-DHAVE___BUILTIN_CLZ=1",
        "-DHAVE___BUILTIN_CLZLL=1",
        "-DHAVE___BUILTIN_EXPECT=1",
        "-DHAVE___BUILTIN_FFS=1",
        "-DHAVE___BUILTIN_FFSLL=1",
        "-DHAVE___BUILTIN_POPCOUNT=1",
        "-DHAVE___BUILTIN_POPCOUNTLL=1",
        "-DHAVE___BUILTIN_UNREACHABLE=1",
        "-DHAVE___BUILTIN_TYPES_COMPATIBLE_P=1",
        "-DHAVE___BUILTIN_ADD_OVERFLOW=1",
        "-DHAVE_UINT128=1",
        "-DHAVE_STRTOF=1",
        "-DHAVE_STRUCT_TIMESPEC=1",
        "-DBLAKE3_NO_SSE2",
        "-DBLAKE3_NO_SSE41",
        "-DBLAKE3_NO_AVX2",
        "-DBLAKE3_NO_AVX512",
        "-DVIDEO_CODEC_H264DEC=0",
        "-DMESA_VK_LOG=1",
        "-DHAVE_ZLIB=1",
        "-DHAVE_COMPRESSION=1",
        "-DENABLE_SHADER_CACHE=1",
    ] + [f"-I{d}" for d in inc_dirs]

    # Enable vk_image.drm_format_mod (DRM_FORMAT_MOD_INVALID) cleanly for Vulkan runtime + NVK only
    vk_drm_flags = ["-DDETECT_OS_BSD=1", "-DHAVE_LIBDRM=1"]

    # 1. libmesa_util_extra.a (compiled WITHOUT DETECT_OS_BSD so Darwin os_misc/u_cpu_detect stay native)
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
    compile_archive("util_extra", util_extra_srcs, lib_util_extra, build / "obj/util_extra", common_flags, args.jobs)

    # 2. libvtn.a (SPIR-V -> NIR)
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
    compile_archive("vtn", vtn_srcs, lib_vtn, build / "obj/vtn", common_flags, args.jobs)

    # 3. libnouveau_mme.a
    mme_files = [
        "mme_fermi.c", "mme_fermi_builder.c", "mme_fermi_sim.c",
        "mme_sim.c", "mme_tu104.c", "mme_tu104_builder.c", "mme_tu104_sim.c",
    ]
    lib_mme = build / "libnouveau_mme.a"
    compile_archive("mme", [(mesa / "src/nouveau/mme" / f, []) for f in mme_files], lib_mme, build / "obj/mme", common_flags, args.jobs)

    # 4. libvulkan_util.a
    vk_util_srcs = [
        (mesa / "src/vulkan/util/vk_alloc.c", []),
        (mesa / "src/vulkan/util/vk_format.c", []),
        (mesa / "src/vulkan/util/vk_util.c", []),
        (gen / "vulkan/util/vk_dispatch_table.c", []),
        (gen / "vulkan/util/vk_enum_to_str.c", []),
        (gen / "vulkan/util/vk_extensions.c", []),
    ]
    lib_vk_util = build / "libvulkan_util.a"
    compile_archive("vk_util", vk_util_srcs, lib_vk_util, build / "obj/vk_util", common_flags, args.jobs)

    # 5. libvulkan_runtime.a (unmodified Mesa vulkan runtime + DETECT_OS_BSD=1 for vk_image.drm_format_mod)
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
    lib_vk_rt_core = build / "libvulkan_runtime_core.a"
    compile_archive("vk_rt_core", vk_rt_srcs, lib_vk_rt_core, build / "obj/vk_rt", common_flags, args.jobs)

    vk_common_ep_resolved = build / "gen/vulkan/runtime/vk_common_entrypoints.macos.c"
    vk_enqueue_ep_resolved = build / "gen/vulkan/runtime/vk_cmd_enqueue_entrypoints.macos.c"
    resolve_macos_weak_entrypoints(gen / "vulkan/runtime/vk_common_entrypoints.c", [lib_vk_rt_core], vk_common_ep_resolved)
    resolve_macos_weak_entrypoints(gen / "vulkan/runtime/vk_cmd_enqueue_entrypoints.c", [lib_vk_rt_core], vk_enqueue_ep_resolved)
    lib_vk_rt = build / "libvulkan_runtime.a"
    compile_archive(
        "vk_rt",
        vk_rt_srcs + [(vk_common_ep_resolved, vk_drm_flags), (vk_enqueue_ep_resolved, vk_drm_flags)],
        lib_vk_rt, build / "obj/vk_rt", common_flags, args.jobs,
    )

    # 6. libnvk.a (100% unmodified Mesa NVK + nvkmd_darwin + Darwin shims)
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
        "nvk_indirect_execution_set.c", "nvk_instance.c",
        "nvk_mem_arena.c", "nvk_mem_stream.c", "nvk_mme.c",
        "nvk_nir_lower_descriptors.c", "nvk_nir_lower_mesh_shader.c",
        "nvk_physical_device.c", "nvk_query_pool.c", "nvk_queue.c",
        "nvk_sampler.c", "nvk_shader.c", "nvk_upload_queue.c", "nvk_video_session.c",
        "nvkmd/nvkmd.c",
    ]
    nvk_srcs: list[tuple[Path, list[str]]] = [
        (mesa / "src/nouveau/vulkan" / rel, vk_drm_flags) for rel in nvk_core_files
    ]
    nvk_srcs.extend([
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
    lib_nvk_core = build / "libnvk_core.a"
    compile_archive("nvk_core", nvk_srcs, lib_nvk_core, build / "obj/nvk", common_flags, args.jobs)

    nvk_ep_resolved = build / "gen/nouveau/vulkan/nvk_entrypoints.macos.c"
    resolve_macos_weak_entrypoints(gen / "nouveau/vulkan/nvk_entrypoints.c", [lib_nvk_core], nvk_ep_resolved)
    lib_nvk = build / "libnvk.a"
    compile_archive("nvk", nvk_srcs + [(nvk_ep_resolved, vk_drm_flags)], lib_nvk, build / "obj/nvk", common_flags, args.jobs)

    # 7. Link libvulkan_nouveau.dylib
    out_dylib = dist / "libvulkan_nouveau.dylib"
    t0 = time.time()
    lto_link_flags: list[str] = []
    if use_lto:
        lto_cache = build / "lto-cache"
        lto_cache.mkdir(parents=True, exist_ok=True)
        lto_link_flags = ["-flto=thin", f"-Wl,-cache_path_lto,{lto_cache}"]

    link_cmd = [
        "xcrun", "clang++",
        "-arch", "x86_64",
        f"-mmacosx-version-min={args.minos}",
        "-dynamiclib",
    ] + lto_link_flags + [
        "-install_name", "@loader_path/libvulkan_nouveau.dylib",
        "-Wl,-dead_strip",
        "-Wl,-exported_symbol,_vk_icdGetInstanceProcAddr",
        "-Wl,-exported_symbol,_vk_icdNegotiateLoaderICDInterfaceVersion",
        "-Wl,-exported_symbol,_nvkmd_darwin_stage_userptr_fd",
        "-Wl,-exported_symbol,_nvkmd_darwin_stage_iosurface_fd",
        "-Wl,-exported_symbol,_nvkmd_darwin_unstage_fd",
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
        "-o", str(out_dylib),
    ]
    print(f"[nvk-darwin] linking {out_dylib}...", flush=True)
    run_checked(link_cmd)

    sign_cmd = ["codesign", "--force", "--sign", args.sign]
    if args.sign == "-":
        sign_cmd.append("--timestamp=none")
    sign_cmd.append(str(out_dylib))
    run_checked(sign_cmd)

    # Emit Vulkan ICD manifest
    icd_json = {
        "file_format_version": "1.0.0",
        "ICD": {
            "library_path": "./libnvk_nvdriver_wsi.dylib",
            "api_version": "1.4.303",
        },
    }
    write_if_changed(dist / "icd.d/nvk_nvdriver_icd.json", json.dumps(icd_json, indent=2) + "\n")

    sz_mb = out_dylib.stat().st_size / (1024 * 1024)
    print(f"[nvk-darwin] SUCCESS: {out_dylib} ({sz_mb:.2f} MiB, linked in {time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
