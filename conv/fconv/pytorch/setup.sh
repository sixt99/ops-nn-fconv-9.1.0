#!/usr/bin/env bash
# source setup.sh: environment only. bash setup.sh: rebuild and reinstall.
unset LD_PRELOAD
export CANN_ROOT="${CANN_ROOT:-/usr/local/Ascend/cann-9.1.0}"
source "$CANN_ROOT/set_env.sh" || { return 1 2>/dev/null || exit 1; }
export ASCEND_CUSTOM_OPP_PATH="$CANN_ROOT/opp/vendors/custom_nn"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:${LD_LIBRARY_PATH:-}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
[[ "${BASH_SOURCE[0]}" != "$0" ]] && return 0

set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
export FCONV_ENABLE=0

# Build the operator package and wheel from scratch.
cd "$REPO_ROOT"
rm -rf -- "$REPO_ROOT/build" "$REPO_ROOT/build_out" "$SCRIPT_DIR/build" "$SCRIPT_DIR/dist"
bash build.sh --pkg --soc=ascend910b --ops=fconv --vendor_name=custom -j8
cd "$SCRIPT_DIR"
python3 -m pip wheel --no-build-isolation --no-deps --wheel-dir dist .

# Back up the old Fconv vendors outside CANN's active directory.
BACKUP="$CANN_ROOT/disabled-vendors/$(date -u +%Y%m%dT%H%M%S)-$$"
mkdir -p "$BACKUP"
for vendor in custom_nn fconv_nn; do
    if [[ -d "$CANN_ROOT/opp/vendors/$vendor" ]]; then
        mv -- "$CANN_ROOT/opp/vendors/$vendor" "$BACKUP/"
    fi
done
echo "Previous vendors: $BACKUP"

# Install both packages into the active Python/CANN environment.
unset ASCEND_CUSTOM_OPP_PATH
bash "$REPO_ROOT"/build_out/cann-ops-nn-custom_linux-*.run --force
export ASCEND_CUSTOM_OPP_PATH="$CANN_ROOT/opp/vendors/custom_nn"
cd /tmp
python3 -m pip uninstall -y fconv-npu
python3 -m pip install --force-reinstall --no-deps "$SCRIPT_DIR"/dist/fconv_npu-*.whl
