#!/bin/bash
# Unified zero-rewrite builder for NVDriver's complete native Vulkan (Mesa NVK on nvkmd_darwin)
# + zero-CPU-copy Metal/IOSurface WSI + OpenGL 4.6 (Mesa Zink + CGL) userspace stack.
#
# Architecture:
#   Vulkan / DXVK / Zink + CGL -> Mesa NVK + Darwin WSI -> nvkmd_darwin
#     -> IOAccelerator.framework -> NVGeForce -> NVRMOpenKPI -> OGKM / GSP
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NVK_SRC="$REPO_ROOT/src/userspace/nvk"
OUT_DIR="$REPO_ROOT/build/Release/nvk"
BUILD_DIR="$REPO_ROOT/build/Release/nvk-obj"
INSTALL_PREFIX="/Library/NVDriver/nvk"
MESA_DIR="${NVDRV_MESA_DIR:-}"
NAK_DIR="${NVDRV_NAK_DIR:-}"
PYTHON_BIN="${NVDRV_PYTHON:-python3}"
JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 8)"
MINOS="${MACOSX_DEPLOYMENT_TARGET:-13.0}"
SIGN_ID="${SIGNING_IDENTITY:--}"
EXTRA_PY_FLAGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) OUT_DIR="$2"; shift 2 ;;
        --build-dir) BUILD_DIR="$2"; shift 2 ;;
        --install-prefix) INSTALL_PREFIX="$2"; shift 2 ;;
        --mesa) MESA_DIR="$2"; shift 2 ;;
        --nak-dir) NAK_DIR="$2"; shift 2 ;;
        --python) PYTHON_BIN="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --no-lto) EXTRA_PY_FLAGS+=(--no-lto); shift ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "$MESA_DIR" ]]; then
    if [[ -f "$REPO_ROOT/mesa/include/vulkan/vulkan.h" ]]; then
        MESA_DIR="$REPO_ROOT/mesa"
    elif [[ -f "/Users/taingo/Projects/NVDriver/mesa/include/vulkan/vulkan.h" ]]; then
        MESA_DIR="/Users/taingo/Projects/NVDriver/mesa"
    else
        echo "Error: Mesa checkout not found; pass --mesa <dir>." >&2
        exit 1
    fi
fi

NAK_ARGS=()
if [[ -n "$NAK_DIR" ]]; then
    NAK_ARGS+=(--nak-dir "$NAK_DIR")
fi

mkdir -p "$OUT_DIR/icd.d" "$OUT_DIR/bin"

echo "=== [1/4] Building libvulkan_nouveau.dylib (Mesa NVK 1.4 on nvkmd_darwin, zero Mesa rewrites) ==="
"$PYTHON_BIN" "$REPO_ROOT/tools/build_nvk_darwin.py" \
    --mesa "$MESA_DIR" ${NAK_ARGS[@]+"${NAK_ARGS[@]}"} \
    --build-dir "$BUILD_DIR/nvk" --out "$OUT_DIR" \
    --python "$PYTHON_BIN" --minos "$MINOS" --sign "$SIGN_ID" --jobs "$JOBS" ${EXTRA_PY_FLAGS[@]+"${EXTRA_PY_FLAGS[@]}"}

echo "=== [2/4] Building libnvk_zink.dylib (Mesa Zink OpenGL 4.6, zero Mesa C/H/Py rewrites) ==="
"$PYTHON_BIN" "$REPO_ROOT/tools/build_zink_darwin.py" \
    --mesa "$MESA_DIR" ${NAK_ARGS[@]+"${NAK_ARGS[@]}"} \
    --nvk-build "$BUILD_DIR/nvk" --build-dir "$BUILD_DIR/zink" --out "$OUT_DIR" \
    --python "$PYTHON_BIN" --minos "$MINOS" --sign "$SIGN_ID" --jobs "$JOBS" ${EXTRA_PY_FLAGS[@]+"${EXTRA_PY_FLAGS[@]}"}

echo "=== [3/4] Building libnvk_cgl.dylib (CGL/NSOpenGL -> Zink bridge) ==="
"$PYTHON_BIN" "$REPO_ROOT/tools/build_cgl_darwin.py" \
    --zink-build "$BUILD_DIR/zink" --build-dir "$BUILD_DIR/cgl" --out "$OUT_DIR" \
    --python "$PYTHON_BIN" --minos "$MINOS" --sign "$SIGN_ID" ${EXTRA_PY_FLAGS[@]+"${EXTRA_PY_FLAGS[@]}"}

echo "=== [4/4] Building libnvk_nvdriver_wsi.dylib, libnvk_zink_interpose.dylib, ICDs & launchers ==="
SDKROOT="$(xcrun --show-sdk-path)"

xcrun clang++ -arch x86_64 -mmacosx-version-min="$MINOS" -isysroot "$SDKROOT" \
    -O3 -msse4.2 -mpopcnt -fno-math-errno -fno-trapping-math \
    -std=gnu++17 -stdlib=libc++ -fobjc-arc -fvisibility=hidden \
    -Wall -Wextra -Wno-unused-function -Wno-deprecated-declarations \
    -I"$MESA_DIR/include" -dynamiclib \
    -install_name "@loader_path/libnvk_nvdriver_wsi.dylib" \
    -Wl,-rpath,@loader_path \
    -framework Cocoa -framework QuartzCore -framework Metal \
    -framework IOSurface -framework IOKit -framework CoreFoundation \
    "$NVK_SRC/libnvk_nvdriver_wsi.mm" \
    -o "$OUT_DIR/libnvk_nvdriver_wsi.dylib"

xcrun clang++ -arch x86_64 -mmacosx-version-min="$MINOS" -isysroot "$SDKROOT" \
    -O3 -msse4.2 -mpopcnt -fno-math-errno -fno-trapping-math \
    -std=gnu++17 -stdlib=libc++ -fobjc-arc \
    -Wall -Wextra -Wno-deprecated-declarations \
    -dynamiclib \
    -install_name "@loader_path/libnvk_zink_interpose.dylib" \
    -Wl,-rpath,@loader_path \
    -framework Cocoa -framework OpenGL \
    "$NVK_SRC/libnvk_zink_interpose.mm" \
    -o "$OUT_DIR/libnvk_zink_interpose.dylib"

# Unmodified Mesa zink_screen.c loads @rpath/libvulkan.1.dylib -> resolves cleanly via @loader_path!
ln -sf libnvk_nvdriver_wsi.dylib "$OUT_DIR/libvulkan.1.dylib"
ln -sf libnvk_nvdriver_wsi.dylib "$OUT_DIR/libnvk_zink_vulkan.dylib"

cp "$NVK_SRC/bin/run-vulkan-nvk" "$NVK_SRC/bin/run-opengl-zink" "$NVK_SRC/bin/run-minecraft-nvk" "$OUT_DIR/bin/"
chmod 755 "$OUT_DIR/bin/run-vulkan-nvk" "$OUT_DIR/bin/run-opengl-zink" "$OUT_DIR/bin/run-minecraft-nvk"

SIGN_ARGS=(--force --sign "$SIGN_ID")
if [[ "$SIGN_ID" == "-" ]]; then
    SIGN_ARGS+=(--timestamp=none)
fi
codesign "${SIGN_ARGS[@]}" "$OUT_DIR/libnvk_nvdriver_wsi.dylib"
codesign "${SIGN_ARGS[@]}" "$OUT_DIR/libnvk_zink_interpose.dylib"

cat > "$OUT_DIR/icd.d/nvk_nvdriver_icd.json" <<EOF
{
  "file_format_version": "1.0.0",
  "ICD": {
    "library_path": "$INSTALL_PREFIX/libnvk_nvdriver_wsi.dylib",
    "api_version": "1.4.303"
  }
}
EOF

echo "=== ALL NVK + WSI + ZINK + CGL ARTIFACTS READY IN $OUT_DIR ==="
ls -lh "$OUT_DIR"/*.dylib "$OUT_DIR/bin" "$OUT_DIR/icd.d"
