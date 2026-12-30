#!/usr/bin/env python3
"""Clean reproducible macOS builder for libnvk_cgl.dylib (CGL/NSOpenGL -> Mesa Zink bridge)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_checked(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(f"[FAIL] {' '.join(cmd)}\n{res.stdout}\n{res.stderr}\n")
        raise subprocess.CalledProcessError(res.returncode, cmd)
    if res.stdout.strip():
        print(res.stdout.strip(), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build libnvk_cgl.dylib from source.")
    ap.add_argument("--zink-build", type=Path, default=REPO_ROOT / "build/Release/nvk-obj/zink")
    ap.add_argument("--build-dir", type=Path, default=REPO_ROOT / "build/Release/nvk-obj/cgl")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "build/Release/nvk")
    ap.add_argument("--python", type=str, default=os.environ.get("NVDRV_PYTHON", sys.executable))
    ap.add_argument("--minos", type=str, default=os.environ.get("MACOSX_DEPLOYMENT_TARGET", "13.0"))
    ap.add_argument("--sign", type=str, default=os.environ.get("SIGNING_IDENTITY", "-"))
    ap.add_argument("--no-lto", action="store_true")
    args = ap.parse_args()

    nvk_src = REPO_ROOT / "src/userspace/nvk"
    zink_src = nvk_src / "zink"
    cgl_src = nvk_src / "cgl"

    build = args.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    mapi_h = args.zink_build.resolve() / "gen/mesa/glapi/shared-glapi/shared_glapi_mapi_tmp.h"
    if not mapi_h.is_file():
        raise FileNotFoundError(f"Missing {mapi_h} — run tools/build_zink_darwin.py first.")

    zink_dylib = out_dir / "libnvk_zink.dylib"
    if not zink_dylib.is_file():
        raise FileNotFoundError(f"Missing {zink_dylib} — run tools/build_zink_darwin.py first.")

    thunks_c = build / "gli_dispatch_thunks.c"
    run_checked([args.python, str(cgl_src / "gen_gli_dispatch.py"), str(mapi_h), str(thunks_c)])

    t0 = time.time()
    out_cgl = out_dir / "libnvk_cgl.dylib"
    lto = [] if args.no_lto else ["-flto=thin"]
    lto_link = []
    if not args.no_lto:
        lto_cache = build / "lto-cache"
        lto_cache.mkdir(parents=True, exist_ok=True)
        lto_link = ["-flto=thin", f"-Wl,-cache_path_lto,{lto_cache}"]

    run_checked([
        "xcrun", "clang", "-O3", "-msse4.2", "-mpopcnt", *lto,
        "-arch", "x86_64", f"-mmacosx-version-min={args.minos}",
        "-fPIC", "-fvisibility=hidden", "-Wno-deprecated-declarations",
        f"-I{zink_src}",
        "-c", str(thunks_c), "-o", str(build / "gli_dispatch_thunks.o"),
    ])
    run_checked([
        "xcrun", "clang++", "-std=c++17", "-O3", "-msse4.2", "-mpopcnt", *lto,
        "-fobjc-arc", "-arch", "x86_64", f"-mmacosx-version-min={args.minos}",
        "-fPIC", "-fvisibility=hidden", "-Wno-deprecated-declarations",
        f"-I{zink_src}",
        "-c", str(cgl_src / "nvk_cgl.mm"), "-o", str(build / "nvk_cgl.o"),
    ])
    run_checked([
        "xcrun", "clang++", "-dynamiclib", *lto_link,
        "-arch", "x86_64", f"-mmacosx-version-min={args.minos}",
        "-install_name", "@loader_path/libnvk_cgl.dylib",
        "-Wl,-rpath,@loader_path",
        str(build / "nvk_cgl.o"),
        str(build / "gli_dispatch_thunks.o"),
        str(zink_dylib),
        "-framework", "Cocoa",
        "-framework", "Metal",
        "-framework", "QuartzCore",
        "-framework", "OpenGL",
        "-o", str(out_cgl),
    ])

    sign_cmd = ["codesign", "-f", "-s", args.sign]
    if args.sign == "-":
        sign_cmd.append("--timestamp=none")
    sign_cmd.append(str(out_cgl))
    run_checked(sign_cmd)
    print(f"[cgl-darwin] SUCCESS: {out_cgl} ({out_cgl.stat().st_size / 1024:.1f} KiB, {time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
