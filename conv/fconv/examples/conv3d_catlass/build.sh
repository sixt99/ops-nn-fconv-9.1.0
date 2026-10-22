#!/usr/bin/env bash
set -euo pipefail

plugin_source=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$plugin_source/../../../.." && pwd)
conv3d_catlass_root=${1:-${CATLASS_ROOT:-"$repo_root/../catlass"}}
plugin_build="$repo_root/build/conv3d_catlass-current"

if [[ $# -gt 1 || ! -f "$conv3d_catlass_root/include/catlass/conv/kernel/conv3d_bias.hpp" ]]; then
    echo "Usage: bash $0 [conv3d_catlass checkout path]" >&2
    echo "Defaults to CATLASS_ROOT or the sibling catlass checkout." >&2
    exit 1
fi
if [[ -z ${ASCEND_HOME_PATH:-} ]]; then
    echo "Source your CANN set_env.sh before building the plugin." >&2
    exit 1
fi

cmake -S "$plugin_source" -B "$plugin_build" \
    -DCATLASS_ROOT="$conv3d_catlass_root" -DCMAKE_BUILD_TYPE=Release
cmake --build "$plugin_build" --parallel
printf '\nRun this in your shell to enable the plugin:\nexport FCONV_CONV3D_CATLASS_LIBRARY=%q\n' \
    "$plugin_build/libconv3d_catlass.so"
