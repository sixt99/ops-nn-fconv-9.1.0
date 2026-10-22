#!/usr/bin/env bash
set -euo pipefail

plugin_source=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$plugin_source/../../../.." && pwd)
catlass_root=${1:-${CATLASS_ROOT:-"$repo_root/../catlass"}}
plugin_build="$repo_root/build/catlass-current"

if [[ $# -gt 1 || ! -f "$catlass_root/include/catlass/conv/kernel/conv3d_bias.hpp" ]]; then
    echo "Usage: bash $0 [CATLASS checkout path]" >&2
    echo "Defaults to CATLASS_ROOT or the sibling catlass checkout." >&2
    exit 1
fi
if [[ -z ${ASCEND_HOME_PATH:-} ]]; then
    echo "Source your CANN set_env.sh before building the plugin." >&2
    exit 1
fi

cmake -S "$plugin_source" -B "$plugin_build" \
    -DCATLASS_ROOT="$catlass_root" -DCMAKE_BUILD_TYPE=Release
cmake --build "$plugin_build" --parallel
printf '\nRun this in your shell to enable the plugin:\nexport FCONV_CATLASS_LIBRARY=%q\n' \
    "$plugin_build/libfconv_catlass.so"
