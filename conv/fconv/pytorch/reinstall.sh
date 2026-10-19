#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
source "$SCRIPT_DIR/env.sh"
export FCONV_ENABLE=0

# Build fresh packages.
cd "$REPO_ROOT"
rm -rf -- "$REPO_ROOT/build" "$REPO_ROOT/build_out"
bash build.sh --pkg --soc=ascend910b --ops=fconv --vendor_name=custom -j8
bash "$SCRIPT_DIR/build_wheel.sh"

# Move previous Fconv installations out of CANN's active vendor directory.
BACKUP="$CANN_ROOT/disabled-vendors/$(date -u +%Y%m%dT%H%M%S)-$$"
mkdir -p "$BACKUP"
for vendor in custom_nn fconv_nn; do
    if [[ -d "$CANN_ROOT/opp/vendors/$vendor" ]]; then
        mv -- "$CANN_ROOT/opp/vendors/$vendor" "$BACKUP/"
    fi
done
echo "Previous vendors: $BACKUP"

# Install the operator package and wheel into the active environment.
unset ASCEND_CUSTOM_OPP_PATH
bash "$REPO_ROOT"/build_out/cann-ops-nn-custom_linux-*.run --force
source "$SCRIPT_DIR/env.sh"
export FCONV_ENABLE=0
cd /tmp
python3 -m pip uninstall -y fconv-npu
python3 -m pip install --force-reinstall --no-deps "$SCRIPT_DIR"/dist/fconv_npu-*.whl
