#!/usr/bin/env python3
"""
Generates pure-C, type-safe GLIFunctionDispatch -> Mesa glapi wrapper thunks
directly from the active macOS SDK's <OpenGL/gliDispatch.h> and Mesa's
generated shared_glapi_mapi_tmp.h (case-insensitive exact matching).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path


def parse_mesa_gl_names(mapi_tmp_h: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Extract all gl* entrypoint names from Mesa's shared_glapi_mapi_tmp.h."""
    txt = mapi_tmp_h.read_text(encoding="utf-8")
    # Pool entries look like: "glClearColor\0" or "ClearColor\0" inside public_string_pool
    # Also MAPI_TMP_PUBLIC_STUBS has `"ClearColor\0"` (without "gl" prefix).
    exact_map: dict[str, str] = {}
    compact_map: dict[str, str] = {}

    m = re.search(r"static const char public_string_pool\[\]\s*=\s*(.*?);", txt, re.S)
    if not m:
        raise RuntimeError(f"Could not find public_string_pool in {mapi_tmp_h}")

    for s in re.findall(r'"([^"\\]+)\\0"', m.group(1)):
        full = s if s.startswith("gl") else ("gl" + s)
        bare = full[2:]
        exact_map[bare.lower()] = full
        compact_map[bare.replace("_", "").lower()] = full
    return exact_map, compact_map


MANUAL_ALIASES = {
    "get_integer64v_sync": "glGetInteger64v",
    "get_integer64i_v": "glGetInteger64i_v",
    "get_integeri_v": "glGetIntegeri_v",
    "get_booleani_v": "glGetBooleani_v",
    "get_floati_v": "glGetFloati_v",
    "get_doublei_v": "glGetDoublei_v",
    "flush_render_APPLE": "glFlush",
    "finish_render_APPLE": "glFinish",
    "blend_func_i": "glBlendFunci",
    "blend_func_separate_i": "glBlendFuncSeparatei",
    "blend_equation_i": "glBlendEquationi",
    "blend_equation_separate_i": "glBlendEquationSeparatei",
    "multi_draw_elements_indirect_APPLE": "glMultiDrawElementsIndirect",
    "bind_vertex_array_EXT": "glBindVertexArray",
    "delete_vertex_arrays_EXT": "glDeleteVertexArrays",
    "gen_vertex_arrays_EXT": "glGenVertexArrays",
    "is_vertex_array_EXT": "glIsVertexArray",
    "texture_barrier_NV": "glTextureBarrierNV",
    "clear_depth": "glClearDepth",
    "depth_range": "glDepthRange",
}

VENDOR_SUFFIXES = ("_ARB", "_EXT", "_APPLE", "_NV", "_ATI", "_OES", "_SGI", "_SGIS", "_SGIX", "_IBM", "_SUN", "_MESA", "_KHR")


def resolve_gl_name(field: str, exact_map: dict[str, str], compact_map: dict[str, str]) -> str | None:
    if field in MANUAL_ALIASES:
        cand = MANUAL_ALIASES[field]
        bare = cand[2:]
        if bare.lower() in exact_map:
            return exact_map[bare.lower()]
        if bare.replace("_", "").lower() in compact_map:
            return compact_map[bare.replace("_", "").lower()]

    # 1. Exact lowercase match (preserves underscores like i_v)
    low = field.lower()
    if low in exact_map:
        return exact_map[low]

    # 2. Compact lowercase match (strips all underscores)
    comp = field.replace("_", "").lower()
    if comp in compact_map:
        return compact_map[comp]

    # 3. Strip vendor suffix and retry (e.g., bind_framebuffer_EXT -> glBindFramebuffer)
    for suf in VENDOR_SUFFIXES:
        if field.endswith(suf):
            stem = field[: -len(suf)]
            if stem.lower() in exact_map:
                return exact_map[stem.lower()]
            scomp = stem.replace("_", "").lower()
            if scomp in compact_map:
                return compact_map[scomp]
            # Also try swapping vendor suffix (e.g. _ARB <-> _EXT <-> core)
            for alt in ("arb", "ext", "nv", "ati", "oes"):
                if (scomp + alt) in compact_map:
                    return compact_map[scomp + alt]
    return None


def split_params(param_str: str) -> list[tuple[str, str]]:
    """Parse C parameter list after GLIContext ctx into [(decl, arg_name), ...]."""
    raw = [p.strip() for p in param_str.split(",") if p.strip()]
    if not raw:
        return []
    # Drop first param (GLIContext ctx)
    rest = raw[1:]
    if not rest or (len(rest) == 1 and rest[0] == "void"):
        return []

    out: list[tuple[str, str]] = []
    for idx, p in enumerate(rest):
        # Extract trailing identifier (parameter name) if present
        m = re.match(r"^(.*?)(\b[A-Za-z_][A-Za-z0-9_]*)\s*(\[\s*\])?$", p)
        if m and not re.match(r"^(void|const|struct|GL\w+|int|unsigned|char|float|double|short|long|size_t)$", m.group(2)):
            prefix, name, arr = m.group(1).strip(), m.group(2), m.group(3) or ""
            # Avoid parameter name clashing with C keywords or 'ctx'
            safe_name = f"a{idx}_{name}"
            decl = f"{prefix} {safe_name}{arr}".strip()
            out.append((decl, safe_name))
        else:
            safe_name = f"a{idx}"
            out.append((f"{p} {safe_name}", safe_name))
    return out


def generate(gli_dispatch_h: Path, mapi_tmp_h: Path, out_c: Path) -> None:
    exact_map, compact_map = parse_mesa_gl_names(mapi_tmp_h)
    txt = gli_dispatch_h.read_text(encoding="utf-8")

    # Strip C comments
    txt_nocomment = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    txt_nocomment = re.sub(r"//[^\n]*", "", txt_nocomment)

    m_struct = re.search(r"typedef\s+struct\s+__GLIFunctionDispatchRec\s*\{(.*?)\}\s*GLIFunctionDispatch\s*;", txt_nocomment, re.S)
    if not m_struct:
        raise RuntimeError(f"Could not locate GLIFunctionDispatch in {gli_dispatch_h}")

    body = m_struct.group(1)
    # Match function pointer fields: RET (*name)(ARGS);
    fp_re = re.compile(r"([A-Za-z0-9_\s\*]+?)\(\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*\(([^;]*)\)\s*;")

    fields = []
    for m in fp_re.finditer(body):
        ret = " ".join(m.group(1).split())
        name = m.group(2)
        params_str = " ".join(m.group(3).split())
        fields.append((ret, name, params_str))

    resolved = 0
    unresolved = []

    lines: list[str] = [
        "// Auto-generated by gen_gli_dispatch.py from macOS SDK <OpenGL/gliDispatch.h>.",
        "// Pure-C type-safe thunks dropping leading GLIContext and forwarding to Mesa glapi.",
        "#define GL_SILENCE_DEPRECATION 1",
        "#include <OpenGL/CGLContext.h>",
        "#include <OpenGL/gltypes.h>",
        "#include <OpenGL/glext.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include \"nvk_zink_api.h\"",
        "",
        "extern __thread GLIContext g_nvk_cgl_tls_rend;",
        "extern void nvk_cgl_ensure_current_from_rend(GLIContext rend);",
        "extern void nvk_cgl_swap_from_rend(GLIContext rend);",
        "",
    ]

    pfn_inits: list[str] = []
    disp_assigns: list[str] = []

    for ret, name, params_str in fields:
        if name == "swap_APPLE":
            lines.append("static void thunk_swap_APPLE(GLIContext ctx) { nvk_cgl_swap_from_rend(ctx); }")
            disp_assigns.append("   disp->swap_APPLE = thunk_swap_APPLE;")
            resolved += 1
            continue

        gl_sym = resolve_gl_name(name, exact_map, compact_map)
        params = split_params(params_str)
        c_params_with_ctx = ", ".join(["GLIContext ctx"] + [d for d, _ in params])
        c_params_no_ctx = ", ".join([d for d, _ in params]) if params else "void"
        c_args = ", ".join([a for _, a in params])

        is_void = (ret == "void")
        is_ptr = ret.endswith("*") or ret in ("GLsync", "GLhandleARB")
        zero_ret = "NULL" if is_ptr else "0"

        if gl_sym is not None:
            resolved += 1
            lines.append(f"typedef {ret} (*pfn_t_{name})({c_params_no_ctx});")
            lines.append(f"static pfn_t_{name} g_pfn_{name} = NULL;")
            lines.append(f"static {ret} stub_{name}({c_params_with_ctx}) {{")
            lines.append("   (void)ctx;")
            for _, a in params:
                lines.append(f"   (void){a};")
            if not is_void:
                lines.append(f"   return ({ret}){zero_ret};")
            lines.append("}")
            lines.append(f"static {ret} thunk_{name}({c_params_with_ctx}) {{")
            lines.append("   if (__builtin_expect(ctx != g_nvk_cgl_tls_rend, 0))")
            lines.append("      nvk_cgl_ensure_current_from_rend(ctx);")
            if is_void:
                lines.append(f"   g_pfn_{name}({c_args});")
            else:
                lines.append(f"   return g_pfn_{name}({c_args});")
            lines.append("}")
            pfn_inits.append(f'   g_pfn_{name} = (pfn_t_{name})nvk_zink_get_proc_address("{gl_sym}");')
            disp_assigns.append(f"   disp->{name} = g_pfn_{name} ? thunk_{name} : stub_{name};")
        else:
            unresolved.append(name)
            lines.append(f"static {ret} stub_{name}({c_params_with_ctx}) {{")
            lines.append("   (void)ctx;")
            for _, a in params:
                lines.append(f"   (void){a};")
            if not is_void:
                lines.append(f"   return ({ret}){zero_ret};")
            lines.append("}")
            disp_assigns.append(f"   disp->{name} = stub_{name};")

    lines.append("")
    lines.append("void nvk_cgl_init_gli_procs(void) {")
    lines.append("   static int s_done = 0;")
    lines.append("   if (s_done) return;")
    lines.append("   s_done = 1;")
    lines.extend(pfn_inits)
    lines.append("}")
    lines.append("")
    lines.append("void nvk_cgl_fill_gli_dispatch(GLIFunctionDispatch *disp) {")
    lines.append("   nvk_cgl_init_gli_procs();")
    lines.extend(disp_assigns)
    lines.append("}")
    lines.append("")

    out_c.parent.mkdir(parents=True, exist_ok=True)
    out_c.write_text("\n".join(lines), encoding="utf-8")
    print(f"[cgl-gen] parsed {len(fields)} GLIFunctionDispatch entries: {resolved} wired to Mesa glapi, {len(unresolved)} Apple-legacy stubs", flush=True)


if __name__ == "__main__":
    sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    gli_h = Path(sdk) / "System/Library/Frameworks/OpenGL.framework/Headers/gliDispatch.h"
    mapi_h = Path(sys.argv[1])
    out_c = Path(sys.argv[2])
    generate(gli_h, mapi_h, out_c)
