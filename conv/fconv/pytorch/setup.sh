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

# Remove previous Fconv installations and troubleshooting backups.
rm -rf -- "$CANN_ROOT/opp/vendors/custom_nn" "$CANN_ROOT/opp/vendors/fconv_nn" \
    "$CANN_ROOT/disabled-vendors" "$CANN_ROOT"/opp/vendors/config.ini.backup-*
if [[ -f "$CANN_ROOT/opp/vendors/config.ini" ]]; then
    sed -i -E -e 's/^load_priority=fconv_nn,/load_priority=/' \
        -e 's/,fconv_nn(,|$)/\1/g' -e 's/^load_priority=fconv_nn$/load_priority=custom_nn/' \
        "$CANN_ROOT/opp/vendors/config.ini"
fi

# Install both packages into the active Python/CANN environment.
unset ASCEND_CUSTOM_OPP_PATH
bash "$REPO_ROOT"/build_out/cann-ops-nn-custom_linux-*.run --force
export ASCEND_CUSTOM_OPP_PATH="$CANN_ROOT/opp/vendors/custom_nn"
cd /tmp
python3 -m pip uninstall -y fconv-npu
python3 -m pip install --force-reinstall --no-deps "$SCRIPT_DIR"/dist/fconv_npu-*.whl

# Build and run the standalone comparison against the newly installed operator.
cd "$REPO_ROOT"
bash build.sh --run_example fconv eager cust --vendor_name=custom

# Optional comparison plugin: failure must not undo a successful Fconv setup.
if bash "$REPO_ROOT/conv/fconv/examples/conv3d_catlass/build.sh"; then
    echo "conv3d_catlass plugin built successfully."
else
    echo "conv3d_catlass plugin could not be built; Fconv setup completed successfully." >&2
    echo "Check CATLASS_ROOT and the CANN ASC compiler, then rerun conv/fconv/examples/conv3d_catlass/build.sh." >&2
fi
