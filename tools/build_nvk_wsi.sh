#!/bin/bash
# Build NVDriver's native Vulkan WSI bridge (libnvk_nvdriver_wsi.dylib),
# per-app OpenGL Zink interposer (libnvk_zink_interpose.dylib), and nvk_probe
# cleanly from source using the repo's mesa/include Vulkan headers.
#
# Usage:
#   tools/build_nvk_wsi.sh [--out <dir>] [--install-prefix <dir>] [--runtime-dir <dir>]
#
# Options:
#   --out <dir>            Output staging directory (default: build/nvk)
#   --install-prefix <dir> Final prefix written into ICD JSON files (default: /Library/NVDriver/nvk)
#   --runtime-dir <dir>    Optional directory containing companion Mesa NVK/Zink libraries
#                          (libnvk_renderer.dylib, libvulkan_nouveau.dylib,
#                           libnvk_zink.dylib, libnvk_cgl.dylib) to stage alongside the WSI.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NVK_SRC="$REPO_ROOT/src/userspace/nvk"
OUT_DIR="$REPO_ROOT/build/nvk"
INSTALL_PREFIX="/Library/NVDriver/nvk"
RUNTIME_DIR=""
MINOS="${MACOSX_DEPLOYMENT_TARGET:-13.0}"
SIGN_ID="${SIGNING_IDENTITY:--}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) OUT_DIR="$2"; shift 2 ;;
        --install-prefix) INSTALL_PREFIX="$2"; shift 2 ;;
        --runtime-dir) RUNTIME_DIR="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,15p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

VULKAN_INC="${VULKAN_INCLUDE_DIR:-}"
if [[ -z "$VULKAN_INC" ]]; then
    if [[ -f "$REPO_ROOT/mesa/include/vulkan/vulkan.h" ]]; then
        VULKAN_INC="$REPO_ROOT/mesa/include"
    else
        echo "Error: Vulkan headers not found in $REPO_ROOT/mesa/include (init submodule or set VULKAN_INCLUDE_DIR)." >&2
        exit 1
    fi
fi

SDKROOT="$(xcrun --show-sdk-path)"
mkdir -p "$OUT_DIR/icd.d" "$OUT_DIR/bin"

echo "Building libnvk_nvdriver_wsi.dylib..."
xcrun clang++ -arch x86_64 -mmacosx-version-min="$MINOS" -isysroot "$SDKROOT" \
    -O3 -std=gnu++17 -stdlib=libc++ -fobjc-arc -fvisibility=hidden \
    -Wall -Wextra -Wno-unused-function -Wno-deprecated-declarations \
    -I"$VULKAN_INC" -dynamiclib \
    -install_name "@loader_path/libnvk_nvdriver_wsi.dylib" \
    -Wl,-rpath,@loader_path \
    -framework Cocoa -framework QuartzCore -framework Metal \
    -framework IOSurface -framework IOKit -framework CoreFoundation \
    "$NVK_SRC/libnvk_nvdriver_wsi.mm" \
    -o "$OUT_DIR/libnvk_nvdriver_wsi.dylib"

echo "Building libnvk_zink_interpose.dylib..."
xcrun clang++ -arch x86_64 -mmacosx-version-min="$MINOS" -isysroot "$SDKROOT" \
    -O2 -std=gnu++17 -stdlib=libc++ -fobjc-arc \
    -Wall -Wextra -Wno-deprecated-declarations \
    -dynamiclib \
    -install_name "@loader_path/libnvk_zink_interpose.dylib" \
    -Wl,-rpath,@loader_path \
    -framework Cocoa -framework OpenGL -framework IOSurface \
    -framework IOKit -framework Metal -framework QuartzCore -framework Foundation \
    "$NVK_SRC/libnvk_zink_interpose.mm" \
    -o "$OUT_DIR/libnvk_zink_interpose.dylib"

echo "Building nvk_probe..."
xcrun clang -arch x86_64 -mmacosx-version-min="$MINOS" -isysroot "$SDKROOT" \
    -O2 -Wall -Wextra -Wno-deprecated-declarations \
    -I"$VULKAN_INC" \
    -framework IOKit -framework IOSurface -framework CoreFoundation \
    "$NVK_SRC/nvk_probe.c" \
    -o "$OUT_DIR/bin/nvk_probe"

# Point libnvk_zink_vulkan.dylib -> libnvk_nvdriver_wsi.dylib so Mesa Zink routes through NVDriver WSI
ln -sf libnvk_nvdriver_wsi.dylib "$OUT_DIR/libnvk_zink_vulkan.dylib"

cp "$NVK_SRC/bin/run-vulkan-nvk" "$NVK_SRC/bin/run-opengl-zink" "$NVK_SRC/bin/run-minecraft-nvk" "$OUT_DIR/bin/"
chmod 755 "$OUT_DIR/bin/run-vulkan-nvk" "$OUT_DIR/bin/run-opengl-zink" "$OUT_DIR/bin/run-minecraft-nvk" "$OUT_DIR/bin/nvk_probe"

if [[ -n "$RUNTIME_DIR" ]]; then
    echo "Staging companion Mesa NVK/Zink runtime from $RUNTIME_DIR..."
    for lib in libnvk_renderer.dylib libvulkan_nouveau.dylib libnvk_zink.dylib libnvk_cgl.dylib; do
        if [[ -f "$RUNTIME_DIR/$lib" ]]; then
            cp -p "$RUNTIME_DIR/$lib" "$OUT_DIR/$lib"
            install_name_tool -id "@loader_path/$lib" "$OUT_DIR/$lib" 2>/dev/null || true
            if [[ "$lib" == "libnvk_zink.dylib" || "$lib" == "libnvk_cgl.dylib" ]]; then
                install_name_tool -add_rpath "@loader_path" "$OUT_DIR/$lib" 2>/dev/null || true
            fi
        fi
    done
fi

cat > "$OUT_DIR/icd.d/nvk_nvdriver_icd.json" <<EOF
{
  "file_format_version": "1.0.0",
  "ICD": {
    "library_path": "$INSTALL_PREFIX/libnvk_nvdriver_wsi.dylib",
    "api_version": "1.4.303",
    "is_portability_driver": false
  }
}
EOF

cat > "$OUT_DIR/icd.d/nvk_headless_icd.json" <<EOF
{
  "file_format_version": "1.0.0",
  "ICD": {
    "library_path": "$INSTALL_PREFIX/libvulkan_nouveau.dylib",
    "api_version": "1.4.303",
    "is_portability_driver": false
  }
}
EOF

for bin in "$OUT_DIR"/*.dylib "$OUT_DIR/bin/nvk_probe"; do
    [[ -f "$bin" && ! -L "$bin" ]] || continue
    xattr -cr "$bin" 2>/dev/null || true
    chmod 755 "$bin"
    if [[ "$SIGN_ID" == "-" ]]; then
        codesign -f -s - --timestamp=none "$bin"
    else
        codesign -f -s "$SIGN_ID" "$bin"
    fi
    codesign --verify --strict "$bin"
done

echo "Built NVDriver NVK/Zink WSI artifacts in: $OUT_DIR"
