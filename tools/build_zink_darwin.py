#!/usr/bin/env python3
"""Zero-C/H/Py-source-rewrite macOS builder for Mesa Zink OpenGL 4.6 (libnvk_zink.dylib).

Compiles unmodified upstream Mesa GLSL, glapi, Mesa state tracker, Gallium, and Zink
sources cleanly against NVDriver's nvkmd_darwin Vulkan + zero-copy CAMetalLayer WSI stack:
  - ZERO modifications to mesa/ submodule
  - ZERO rewriting of Mesa C/H/Py driver files (zink_screen.c loads @rpath/libvulkan.1.dylib
    which resolves via @loader_path directly to libnvk_nvdriver_wsi.dylib; nvk_zink_frontend.c
    uses direct offscreen VRAM render targets + zero-CPU-copy Async Copy Engine presentation)
  - Universal macOS 13.0+ (x86_64)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ZINK_FE_SRC = REPO_ROOT / "src/userspace/nvk/zink"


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
        if (c / "src/gallium/drivers/zink/zink_screen.c").is_file():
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
        if (c / "libnir.a").is_file() and (c / "libmesa_util.a").is_file():
            return c.resolve()
    raise FileNotFoundError("NVMesaNAK static libraries not found; pass --nak-dir.")


def find_bison() -> tuple[str, int]:
    """Prefer Bison >= 3.0 (zero grammar compat needed); fall back cleanly to stock /usr/bin/bison 2.3."""
    for cand in (
        os.environ.get("BISON"),
        "/opt/homebrew/opt/bison/bin/bison",
        "/usr/local/opt/bison/bin/bison",
        shutil.which("bison"),
        "/usr/bin/bison",
    ):
        if not cand or not Path(cand).is_file():
            continue
        try:
            out = subprocess.check_output([cand, "--version"], text=True).splitlines()[0]
            m = re.search(r"(\d+)\.(\d+)", out)
            if m:
                major = int(m.group(1))
                if major >= 3:
                    return cand, major
        except Exception:
            pass
    return "/usr/bin/bison", 2


def run_checked(cmd: list[str], cwd: Path | None = None, stdout_to: Path | None = None) -> None:
    if stdout_to is not None:
        stdout_to.parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(cmd, cwd=cwd, capture_output=True)
        if res.returncode != 0:
            sys.stderr.write(f"[FAIL] {' '.join(cmd)}\n")
            sys.stderr.write(res.stderr.decode("utf-8", errors="replace")[-4000:])
            raise subprocess.CalledProcessError(res.returncode, cmd)
        if not stdout_to.is_file() or stdout_to.read_bytes() != res.stdout:
            stdout_to.write_bytes(res.stdout)
    else:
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


def prepare_bison_grammars(mesa: Path, gen: Path, bison_major: int) -> dict[str, Path]:
    grammars = {
        "glcpp-parse.y": mesa / "src/compiler/glsl/glcpp/glcpp-parse.y",
        "glsl_parser.yy": mesa / "src/compiler/glsl/glsl_parser.yy",
        "program_parse.y": mesa / "src/mesa/program/program_parse.y",
    }
    if bison_major >= 3:
        return grammars
    # Stock macOS /usr/bin/bison 2.3 predates %define api.pure / parse.error verbose
    out_dir = gen / "bison23_grammars"
    out_dir.mkdir(parents=True, exist_ok=True)
    compat: dict[str, Path] = {}
    for name, src in grammars.items():
        g = src.read_text(encoding="utf-8")
        g = g.replace("%define api.pure", "%pure-parser")
        g = g.replace("%define parse.error verbose", "%error-verbose")
        dst = out_dir / name
        write_if_changed(dst, g)
        compat[name] = dst
    return compat


def run_codegen(py: str, mesa: Path, gen: Path, bison_bin: str, grammars: dict[str, Path]) -> None:
    vk_xml = mesa / "src/vulkan/registry/vk.xml"
    gl_es_xml = mesa / "src/mesa/glapi/glapi/gen/gl_and_es_API.xml"
    gl_api_xml = mesa / "src/mesa/glapi/glapi/gen/gl_API.xml"
    gl_reg_xml = mesa / "src/mesa/glapi/glapi/registry/gl.xml"
    gl_syms = mesa / "src/glx/libgl-symbols.txt"
    xxd_py = mesa / "src/util/xxd.py"
    glsl_dir = mesa / "src/compiler/glsl"
    glapi_gen = mesa / "src/mesa/glapi/glapi/gen"
    nir_dir = mesa / "src/compiler/nir"
    gallium_aux = mesa / "src/gallium/auxiliary"
    zink_dir = mesa / "src/gallium/drivers/zink"

    write_if_changed(gen / "git_sha1.h", '#define MESA_GIT_SHA1 " (nvdriver-nvkmd-darwin-zink)"\n')

    jobs: list[tuple[list[str], list[Path], Path | None, Path | None]] = [
        ([py, str(glsl_dir / "ir_expression_operation.py"), "enum"],
         [gen / "compiler/ir_expression_operation.h"], gen / "compiler/ir_expression_operation.h", None),
        ([py, str(glsl_dir / "ir_expression_operation.py"), "constant"],
         [gen / "compiler/glsl/ir_expression_operation_constant.h"], gen / "compiler/glsl/ir_expression_operation_constant.h", None),
        ([py, str(glsl_dir / "ir_expression_operation.py"), "strings"],
         [gen / "compiler/glsl/ir_expression_operation_strings.h"], gen / "compiler/glsl/ir_expression_operation_strings.h", None),
        ([py, str(xxd_py), str(glsl_dir / "float64.glsl"), str(gen / "compiler/glsl/float64_glsl.h"), "-n", "float64_source"],
         [gen / "compiler/glsl/float64_glsl.h"], None, None),
        ([py, str(xxd_py), str(glsl_dir / "CrossPlatformSettings_piece_all.glsl"), str(gen / "compiler/glsl/cross_platform_settings_piece_all.h"), "-n", "cross_platform_settings_piece_all_header"],
         [gen / "compiler/glsl/cross_platform_settings_piece_all.h"], None, None),
        ([py, str(xxd_py), str(glsl_dir / "bc1.glsl"), str(gen / "compiler/glsl/bc1_glsl.h"), "-n", "bc1_source"],
         [gen / "compiler/glsl/bc1_glsl.h"], None, None),
        ([py, str(xxd_py), str(glsl_dir / "bc4.glsl"), str(gen / "compiler/glsl/bc4_glsl.h"), "-n", "bc4_source"],
         [gen / "compiler/glsl/bc4_glsl.h"], None, None),
        ([py, str(xxd_py), str(glsl_dir / "etc2_rgba_stitch.glsl"), str(gen / "compiler/glsl/etc2_rgba_stitch_glsl.h"), "-n", "etc2_rgba_stitch_source"],
         [gen / "compiler/glsl/etc2_rgba_stitch_glsl.h"], None, None),
        ([py, str(xxd_py), str(glsl_dir / "astc_decoder.glsl"), str(gen / "compiler/glsl/astc_glsl.h"), "-n", "astc_source"],
         [gen / "compiler/glsl/astc_glsl.h"], None, None),
        ([bison_bin, "-o", str(gen / "compiler/glsl/glcpp/glcpp-parse.c"), "-p", "glcpp_parser_",
          f"--defines={gen / 'compiler/glsl/glcpp/glcpp-parse.h'}", str(grammars["glcpp-parse.y"])],
         [gen / "compiler/glsl/glcpp/glcpp-parse.c", gen / "compiler/glsl/glcpp/glcpp-parse.h"], None, None),
        (["/usr/bin/flex", "-o", str(gen / "compiler/glsl/glcpp/glcpp-lex.c"), str(glsl_dir / "glcpp/glcpp-lex.l")],
         [gen / "compiler/glsl/glcpp/glcpp-lex.c"], None, None),
        ([bison_bin, "-o", str(gen / "compiler/glsl/glsl_parser.cpp"), "-p", "_mesa_glsl_",
          f"--defines={gen / 'compiler/glsl/glsl_parser.h'}", str(grammars["glsl_parser.yy"])],
         [gen / "compiler/glsl/glsl_parser.cpp", gen / "compiler/glsl/glsl_parser.h"], None, None),
        (["/usr/bin/flex", "-o", str(gen / "compiler/glsl/glsl_lexer.cpp"), str(glsl_dir / "glsl_lexer.ll")],
         [gen / "compiler/glsl/glsl_lexer.cpp"], None, None),
        ([bison_bin, "-o", str(gen / "mesa/program/program_parse.tab.c"),
          f"--defines={gen / 'mesa/program/program_parse.tab.h'}", str(grammars["program_parse.y"])],
         [gen / "mesa/program/program_parse.tab.c", gen / "mesa/program/program_parse.tab.h"], None, None),
        (["/usr/bin/flex", "-o", str(gen / "mesa/program/lex.yy.c"), str(mesa / "src/mesa/program/program_lexer.l")],
         [gen / "mesa/program/lex.yy.c"], None, None),
        ([py, str(mesa / "src/mesa/glapi/mapi_abi.py"), "--printer", "shared-glapi", "--gl_symbols", str(gl_syms), str(gl_es_xml)],
         [gen / "mesa/glapi/shared-glapi/shared_glapi_mapi_tmp.h"], gen / "mesa/glapi/shared-glapi/shared_glapi_mapi_tmp.h", None),
        ([py, str(glapi_gen / "gl_enums.py"), "-f", str(gl_reg_xml)], [gen / "mesa/main/enums.c"], gen / "mesa/main/enums.c", None),
        ([py, str(glapi_gen / "api_exec_init.py"), "-f", str(gl_es_xml)], [gen / "mesa/main/api_exec_init.c"], gen / "mesa/main/api_exec_init.c", None),
        ([py, str(glapi_gen / "api_exec_decl_h.py"), "-f", str(gl_es_xml)], [gen / "mesa/main/api_exec_decl.h"], gen / "mesa/main/api_exec_decl.h", None),
        ([py, str(glapi_gen / "api_save_init_h.py"), "-f", str(gl_es_xml)], [gen / "mesa/main/api_save_init.h"], gen / "mesa/main/api_save_init.h", None),
        ([py, str(glapi_gen / "api_save_h.py"), "-f", str(gl_es_xml)], [gen / "mesa/main/api_save.h"], gen / "mesa/main/api_save.h", None),
        ([py, str(glapi_gen / "api_beginend_init_h.py"), "-f", str(gl_es_xml)], [gen / "mesa/main/api_beginend_init.h"], gen / "mesa/main/api_beginend_init.h", None),
        ([py, str(glapi_gen / "api_hw_select_init_h.py"), "-f", str(gl_api_xml)], [gen / "mesa/main/api_hw_select_init.h"], gen / "mesa/main/api_hw_select_init.h", None),
        ([py, str(glapi_gen / "gl_table.py"), "-f", str(gl_es_xml), "-m", "dispatch"], [gen / "mesa/main/dispatch.h"], gen / "mesa/main/dispatch.h", None),
        ([py, str(glapi_gen / "marshal_generated_h.py"), str(gl_es_xml), "8"], [gen / "mesa/main/marshal_generated.h"], gen / "mesa/main/marshal_generated.h", None),
        ([py, str(glapi_gen / "unmarshal_table_c.py"), str(gl_es_xml), "8"], [gen / "mesa/main/unmarshal_table.c"], gen / "mesa/main/unmarshal_table.c", None),
        ([py, str(glapi_gen / "api_trace_c.py"), "-f", str(gl_es_xml)], [gen / "mesa/main/api_trace.c"], gen / "mesa/main/api_trace.c", None),
        ([py, str(mesa / "src/mesa/main/format_fallback.py"), str(mesa / "src/mesa/main/formats.csv"), str(gen / "mesa/main/format_fallback.c")],
         [gen / "mesa/main/format_fallback.c"], None, None),
        ([py, str(mesa / "src/mesa/main/format_info.py"), str(mesa / "src/mesa/main/formats.csv")],
         [gen / "mesa/main/format_info.h"], gen / "mesa/main/format_info.h", None),
        ([py, str(mesa / "src/mesa/main/get_hash_generator.py"), "-f", str(gl_es_xml)],
         [gen / "mesa/main/get_hash.h"], gen / "mesa/main/get_hash.h", None),
        ([py, str(gallium_aux / "draw/draw_nir_lower_opcodes.py"), "-p", str(nir_dir)],
         [gen / "gallium/auxiliary/draw_nir_lower_opcodes.c"], gen / "gallium/auxiliary/draw_nir_lower_opcodes.c", None),
        ([py, str(gallium_aux / "driver_trace/enums2names.py"),
          str(mesa / "src/gallium/include/pipe/p_defines.h"),
          str(mesa / "src/gallium/include/pipe/p_video_enums.h"),
          str(mesa / "src/util/blend.h"),
          "-C", str(gen / "gallium/auxiliary/tr_util.c"),
          "-H", str(gen / "gallium/auxiliary/tr_util.h")],
         [gen / "gallium/auxiliary/tr_util.c", gen / "gallium/auxiliary/tr_util.h"], None, None),
        ([py, str(gallium_aux / "util/u_tracepoints.py"), "-p", str(mesa / "src/util/perf"), "-C", str(gen / "gallium/auxiliary/u_tracepoints.c")],
         [gen / "gallium/auxiliary/u_tracepoints.c"], None, None),
        ([py, str(gallium_aux / "util/u_tracepoints.py"), "-p", str(mesa / "src/util/perf"), "-H", str(gen / "gallium/auxiliary/u_tracepoints.h")],
         [gen / "gallium/auxiliary/u_tracepoints.h"], None, None),
        ([py, str(gallium_aux / "indices/u_indices_gen.py"), str(gen / "gallium/auxiliary/u_indices_gen.c")],
         [gen / "gallium/auxiliary/u_indices_gen.c"], None, None),
        ([py, str(gallium_aux / "indices/u_unfilled_gen.py"), str(gen / "gallium/auxiliary/u_unfilled_gen.c")],
         [gen / "gallium/auxiliary/u_unfilled_gen.c"], None, None),
        # Unmodified Zink generators!
        ([py, str(zink_dir / "zink_device_info.py"),
          str(gen / "gallium/drivers/zink/zink_device_info.h"),
          str(gen / "gallium/drivers/zink/zink_device_info.c"),
          str(vk_xml)],
         [gen / "gallium/drivers/zink/zink_device_info.h", gen / "gallium/drivers/zink/zink_device_info.c"], None, zink_dir),
        ([py, str(zink_dir / "zink_instance.py"),
          str(gen / "gallium/drivers/zink/zink_instance.h"),
          str(gen / "gallium/drivers/zink/zink_instance.c"),
          str(vk_xml)],
         [gen / "gallium/drivers/zink/zink_instance.h", gen / "gallium/drivers/zink/zink_instance.c"], None, zink_dir),
        ([py, str(zink_dir / "nir_to_spirv/zink_nir_algebraic.py"), "-p", str(nir_dir)],
         [gen / "gallium/drivers/zink/zink_nir_algebraic.c"], gen / "gallium/drivers/zink/zink_nir_algebraic.c", None),
    ]
    for idx in range(8):
        out_m = gen / f"mesa/main/marshal_generated{idx}.c"
        jobs.append(([py, str(glapi_gen / "marshal_generated_c.py"), str(gl_es_xml), str(idx), "8", "8"], [out_m], out_m, None))

    pending = []
    for cmd, outs, cap, cwd in jobs:
        for o in outs:
            o.parent.mkdir(parents=True, exist_ok=True)
        if not all(o.is_file() and o.stat().st_size > 0 for o in outs):
            pending.append((cmd, cap, cwd))

    if pending:
        print(f"[zink-darwin] running {len(pending)} codegen tasks...", flush=True)
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 8) as ex:
            for f in [ex.submit(run_checked, cmd, cwd, cap) for cmd, cap, cwd in pending]:
                f.result()
        print(f"[zink-darwin] codegen done in {time.time() - t0:.1f}s", flush=True)
    else:
        print("[zink-darwin] codegen up to date", flush=True)


def parse_meson_files(meson_path: Path, var_name: str, extra_blocks: list[str] | None = None) -> list[str]:
    txt = meson_path.read_text(encoding="utf-8")
    out: list[str] = []
    patterns = [rf"{re.escape(var_name)}\s*=\s*files\((.*?)\)"] + (extra_blocks or [])
    for pat in patterns:
        for m in re.finditer(pat, txt, re.S):
            for s in re.findall(r"'([^']+)'", m.group(1)):
                if s.endswith((".c", ".cpp")) and s not in out:
                    out.append(s)
    return out


def compile_archive(
    sources: list[tuple[Path, list[str]]],
    base_c_flags: list[str],
    base_cpp_flags: list[str],
    obj_dir: Path,
    out_a: Path,
    jobs: int,
    extra_dep_mtime: float = 0.0,
) -> None:
    obj_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def compile_one(item: tuple[Path, list[str]]) -> Path:
        src, extra = item
        is_cpp = src.suffix in (".cpp", ".cc", ".mm")
        compiler = "clang++" if is_cpp else "clang"
        flags = (base_cpp_flags if is_cpp else base_c_flags) + extra
        key = hashlib.sha256((compiler + "\0" + str(src.resolve()) + "\0" + "\0".join(flags)).encode()).hexdigest()[:12]
        obj = obj_dir / f"{src.stem}_{key}.o"
        dep_mt = max(src.stat().st_mtime, extra_dep_mtime)
        if obj.is_file() and obj.stat().st_mtime >= dep_mt:
            return obj
        run_checked(["xcrun", compiler] + flags + ["-c", str(src), "-o", str(obj)])
        return obj

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        objs = list(ex.map(compile_one, sources))

    if out_a.exists():
        out_a.unlink()
    for i in range(0, len(objs), 180):
        run_checked(["ar", "rcs", str(out_a)] + [str(o) for o in objs[i : i + 180]])
    print(f"[zink-darwin] built {out_a.name} ({len(objs)} objs, {time.time() - t0:.1f}s)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build libnvk_zink.dylib (unmodified Mesa Zink OpenGL 4.6).")
    ap.add_argument("--mesa", type=Path, default=None)
    ap.add_argument("--nak-dir", type=Path, default=None)
    ap.add_argument("--nvk-build", type=Path, default=REPO_ROOT / "build/Release/nvk-obj/nvk")
    ap.add_argument("--build-dir", type=Path, default=REPO_ROOT / "build/Release/nvk-obj/zink")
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
    nvk_build = args.nvk_build.resolve()
    if not (nvk_build / "libvulkan_util.a").is_file():
        raise FileNotFoundError(f"Missing {nvk_build / 'libvulkan_util.a'} — run tools/build_nvk_darwin.py first.")

    build = args.build_dir.resolve()
    gen = build / "gen"
    dist = args.out.resolve()
    dist.mkdir(parents=True, exist_ok=True)

    bison_bin, bison_major = find_bison()
    grammars = prepare_bison_grammars(mesa, gen, bison_major)
    run_codegen(args.python, mesa, gen, bison_bin, grammars)

    nak_gen = nak_dir / "gen"
    nvk_gen = nvk_build / "gen"

    inc_dirs = [
        ZINK_FE_SRC,
        gen,
        gen / "compiler",
        gen / "compiler/glsl",
        gen / "compiler/glsl/glcpp",
        gen / "mesa",
        gen / "mesa/main",
        gen / "mesa/program",
        gen / "mesa/glapi/shared-glapi",
        gen / "gallium/auxiliary",
        gen / "gallium/drivers/zink",
        nvk_gen,
        nvk_gen / "util",
        nvk_gen / "compiler/spirv",
        nvk_gen / "vulkan/util",
        nak_gen,
        nak_gen / "util",
        nak_gen / "util/format",
        nak_gen / "compiler",
        nak_gen / "compiler/nir",
        mesa / "include",
        mesa / "src",
        mesa / "src/mesa",
        mesa / "src/mesa/main",
        mesa / "src/mesa/glapi",
        mesa / "src/mesa/program",
        mesa / "src/compiler",
        mesa / "src/compiler/glsl",
        mesa / "src/compiler/glsl/glcpp",
        mesa / "src/compiler/nir",
        mesa / "src/compiler/spirv",
        mesa / "src/gallium/include",
        mesa / "src/gallium/auxiliary",
        mesa / "src/gallium/auxiliary/util",
        mesa / "src/gallium/drivers",
        mesa / "src/gallium/drivers/zink",
        mesa / "src/gallium/winsys",
        mesa / "src/vulkan/util",
    ]

    mesa_ver = (mesa / "VERSION").read_text(encoding="utf-8").strip() if (mesa / "VERSION").is_file() else "0.0.0"
    opt = ["-O0", "-g"] if args.debug else ["-O3"]
    common_defs = [
        "-arch", "x86_64",
        f"-mmacosx-version-min={args.minos}",
        "-fno-math-errno",
        "-fno-trapping-math",
        f'-DPACKAGE_VERSION="{mesa_ver}"',
        '-DPACKAGE_BUGREPORT="https://github.com/lzhoang2801/NVDriver/issues"',
        "-D__STDC_CONSTANT_MACROS",
        "-D__STDC_FORMAT_MACROS",
        "-D__STDC_LIMIT_MACROS",
        "-DXXH_FORCE_ALIGN_CHECK=0",
        "-DXXH_FORCE_MEMORY_ACCESS=2",
        "-DWITH_XMLCONFIG=0",
        "-DNO_REGEX=1",
        "-DNDEBUG",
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
        "-DHAVE_STRUCT_TIMESPEC=1",
        "-DHAVE_MKOSTEMP=1",
        "-DHAVE_DIRENT_D_TYPE=1",
        "-DHAVE_POLL_H=1",
        "-DHAVE_SYS_SYSCTL_H=1",
        "-DHAVE_ZLIB=1",
        "-DHAVE_COMPRESSION=1",
        "-DENABLE_SHADER_CACHE=1",
        "-DUSE_SSE41=1",
        "-DUSE_GCC_ATOMIC_BUILTINS=1",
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
        "-DVK_USE_PLATFORM_METAL_EXT=1",
        "-DVK_NO_PROTOTYPES=1",
        "-DMAPI_MODE_SHARED_GLAPI=1",
        "-DHAVE_OPENGL=1",
        "-DHAVE_OPENGL_ES_1=0",
        "-DHAVE_OPENGL_ES_2=1",
        "-DGALLIUM_ZINK=1",
        "-DHAVE_GALLIUM_ZINK=1",
        "-DDRAW_LLVM_AVAILABLE=0",
        "-DMESA_EXECMEM=1",
        "-DWITH_GFX_COMPUTE=1",
    ]
    common_warns = [
        "-Wno-deprecated-declarations",
        "-Wno-unused-function",
        "-Wno-unused-variable",
        "-Wno-unused-parameter",
        "-Wno-unused-but-set-variable",
        "-Wno-missing-field-initializers",
        "-Wno-initializer-overrides",
        "-Wno-gnu-variable-sized-type-not-at-end",
        "-Wno-c23-extensions",
        "-Wno-sign-compare",
        "-Wno-pointer-arith",
        "-Wno-incompatible-pointer-types",
        "-Wno-int-conversion",
        "-Wno-return-mismatch",
        "-Wno-macro-redefined",
        "-Wno-gnu-alignof-expression",
        "-Wno-c++11-narrowing",
    ]
    inc_flags = [f"-I{d}" for d in inc_dirs]
    lto_flags = ["-flto=thin"] if use_lto else []
    base_c = opt + ["-std=gnu11", "-fPIC", "-fvisibility=hidden", "-msse4.2", "-mpopcnt"] + lto_flags + common_defs + common_warns + inc_flags
    base_cpp = opt + ["-std=gnu++17", "-fPIC", "-fvisibility=hidden", "-fno-exceptions", "-fno-rtti", "-msse4.2", "-mpopcnt"] + lto_flags + common_defs + common_warns + inc_flags

    # 1. libglcpp + libglsl
    compile_archive(
        [(gen / "compiler/glsl/glcpp/glcpp-parse.c", []),
         (gen / "compiler/glsl/glcpp/glcpp-lex.c", []),
         (mesa / "src/compiler/glsl/glcpp/pp.c", [])],
        base_c, base_cpp, build / "obj/glcpp", build / "libglcpp.a", args.jobs,
    )
    glsl_files = parse_meson_files(mesa / "src/compiler/glsl/meson.build", "files_libglsl")
    compile_archive(
        [(mesa / "src/compiler/glsl" / f, []) for f in glsl_files] +
        [(gen / "compiler/glsl/glsl_parser.cpp", []), (gen / "compiler/glsl/glsl_lexer.cpp", [])],
        base_c, base_cpp, build / "obj/glsl", build / "libglsl.a", args.jobs,
    )

    # 2. libglapi
    compile_archive([(mesa / "src/mesa/glapi/shared-glapi/core.c", [])], base_c, base_cpp, build / "obj/glapi", build / "libglapi.a", args.jobs)

    # 3. libmesa
    mesa_files = parse_meson_files(mesa / "src/mesa/meson.build", "files_libmesa")
    compile_archive(
        [(mesa / "src/mesa" / f, []) for f in mesa_files] + [
            (mesa / "src/mesa/main/sse_minmax.c", []),
            (gen / "mesa/program/lex.yy.c", []),
            (gen / "mesa/program/program_parse.tab.c", []),
            (gen / "mesa/main/api_exec_init.c", []),
            (gen / "mesa/main/api_trace.c", []),
            (gen / "mesa/main/enums.c", []),
            (gen / "mesa/main/format_fallback.c", []),
            (gen / "mesa/main/unmarshal_table.c", []),
        ] + [(gen / f"mesa/main/marshal_generated{i}.c", []) for i in range(8)],
        base_c, base_cpp, build / "obj/mesa", build / "libmesa.a", args.jobs,
    )

    # 4. libgallium
    gallium_files = parse_meson_files(
        mesa / "src/gallium/auxiliary/meson.build", "files_libgallium",
        extra_blocks=[r"if with_gfx_compute\s+files_libgallium\s*\+=\s*files\((.*?)\)"],
    )
    compile_archive(
        [(mesa / "src/gallium/auxiliary" / f, []) for f in gallium_files] + [
            (gen / "gallium/auxiliary/draw_nir_lower_opcodes.c", []),
            (gen / "gallium/auxiliary/tr_util.c", []),
            (gen / "gallium/auxiliary/u_tracepoints.c", []),
            (gen / "gallium/auxiliary/u_indices_gen.c", []),
            (gen / "gallium/auxiliary/u_unfilled_gen.c", []),
            (mesa / "src/gallium/auxiliary/vl/vl_stubs.c", []),
            (mesa / "src/gallium/winsys/sw/null/null_sw_winsys.c", []),
            (mesa / "src/util/perf/u_trace.c", []),
        ],
        base_c, base_cpp, build / "obj/gallium", build / "libgallium.a", args.jobs,
    )

    # 5. libzink (100% unmodified upstream Mesa Zink sources!)
    zink_files = parse_meson_files(mesa / "src/gallium/drivers/zink/meson.build", "files_libzink")
    zink_srcs: list[tuple[Path, list[str]]] = [
        (mesa / "src/gallium/drivers/zink" / f, ["-x", "objective-c"] if f.endswith(".c") else [])
        for f in zink_files
    ] + [
        (mesa / "src/gallium/drivers/zink/nir_to_spirv/nir_to_spirv.c", []),
        (mesa / "src/gallium/drivers/zink/nir_to_spirv/spirv_builder.c", []),
        (gen / "gallium/drivers/zink/zink_device_info.c", []),
        (gen / "gallium/drivers/zink/zink_instance.c", []),
        (gen / "gallium/drivers/zink/zink_nir_algebraic.c", []),
        (nvk_gen / "vulkan/util/vk_dispatch_table.c", []),
    ]
    compile_archive(zink_srcs, base_c, base_cpp, build / "obj/zink", build / "libzink.a", args.jobs)

    # 6. Clean macOS frontend (nvk_zink_frontend.c)
    fe_hdr_mt = max((p.stat().st_mtime for p in ZINK_FE_SRC.glob("*.h")), default=0.0)
    compile_archive(
        [(ZINK_FE_SRC / "nvk_zink_frontend.c", ["-x", "objective-c"])],
        base_c, base_cpp, build / "obj/frontend", build / "libnvk_zink_frontend.a", args.jobs, fe_hdr_mt,
    )

    # 7. Link libnvk_zink.dylib (-Wl,-rpath,@loader_path so unmodified zink_screen.c loads @rpath/libvulkan.1.dylib!)
    out_dylib = dist / "libnvk_zink.dylib"
    export_syms = build / "exports.txt"
    write_if_changed(
        export_syms,
        "\n".join([
            "_nvk_zink_screen_acquire",
            "_nvk_zink_screen_release",
            "_nvk_zink_context_create",
            "_nvk_zink_context_destroy",
            "_nvk_zink_context_make_current",
            "_nvk_zink_context_set_layer",
            "_nvk_zink_context_resize",
            "_nvk_zink_context_set_swap_interval",
            "_nvk_zink_context_swap_buffers",
            "_nvk_zink_get_proc_address",
            "_nvk_zink_last_error",
        ]) + "\n",
    )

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
        "-install_name", "@loader_path/libnvk_zink.dylib",
        "-Wl,-rpath,@loader_path",
        "-Wl,-exported_symbols_list," + str(export_syms),
        "-Wl,-dead_strip",
        "-Wl,-force_load," + str(build / "libnvk_zink_frontend.a"),
        str(build / "libzink.a"),
        str(build / "libmesa.a"),
        str(build / "libglapi.a"),
        str(build / "libglsl.a"),
        str(build / "libglcpp.a"),
        str(build / "libgallium.a"),
        str(nvk_build / "libvulkan_util.a"),
        str(nvk_build / "libvtn.a"),
        str(nvk_build / "libmesa_util_extra.a"),
        str(nak_dir / "libnir.a"),
        str(nak_dir / "libmesa_util.a"),
        "-lz",
        "-lm",
        "-lpthread",
        "-framework", "Foundation",
        "-framework", "QuartzCore",
        "-o", str(out_dylib),
    ]
    print(f"[zink-darwin] linking {out_dylib}...", flush=True)
    t0 = time.time()
    run_checked(link_cmd)

    sign_cmd = ["codesign", "-f", "-s", args.sign]
    if args.sign == "-":
        sign_cmd.append("--timestamp=none")
    sign_cmd.append(str(out_dylib))
    run_checked(sign_cmd)

    sz_mb = out_dylib.stat().st_size / (1024 * 1024)
    print(f"[zink-darwin] SUCCESS: {out_dylib} ({sz_mb:.2f} MiB, linked in {time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
