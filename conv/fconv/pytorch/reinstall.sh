#!/usr/bin/env bash
# Rebuild and replace the dedicated Fconv custom_nn package and Python wheel.
# Run only after stopping inference processes using the previous installation.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
source "$SCRIPT_DIR/env.sh"
export FCONV_ENABLE=0

cd "$REPO_ROOT"
rm -rf -- "$REPO_ROOT/build" "$REPO_ROOT/build_out"
bash build.sh --pkg --soc="${FCONV_SOC:-ascend910b}" --ops=fconv --vendor_name=custom -j"${FCONV_BUILD_JOBS:-8}"
bash "$SCRIPT_DIR/build_wheel.sh"

shopt -s nullglob
packages=("$REPO_ROOT"/build_out/cann-ops-nn-custom_linux-*.run)
wheels=("$SCRIPT_DIR"/dist/fconv_npu-*.whl)
if [[ ${#packages[@]} != 1 || ${#wheels[@]} != 1 ]]; then
    echo "Expected exactly one new operator installer and one wheel; installation unchanged." >&2
    exit 1
fi

# Keep previous vendor packages outside the active OPP tree for rollback.
# custom_nn must be dedicated to Fconv; see README before using on shared OPPs.
python3 - <<'PY'
from datetime import datetime, timezone
from pathlib import Path
import os
import shutil

cann = Path(os.environ['CANN_ROOT'])
vendors = cann / 'opp/vendors'
backup = cann / 'disabled-vendors' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
backup.mkdir(parents=True)
config = vendors / 'config.ini'
if config.exists():
    shutil.copy2(config, backup / 'config.ini')
    lines = []
    for line in config.read_text().splitlines(keepends=True):
        key, sep, value = line.partition('=')
        if sep and key.strip() == 'load_priority':
            entries = [v.strip() for v in value.strip().split(',')]
            entries = [v for v in entries if v and v not in {'custom_nn', 'fconv_nn'}]
            entries.insert(0, 'custom_nn')
            line = key + '=' + ','.join(entries) + ('\n' if line.endswith('\n') else '')
        lines.append(line)
    config.write_text(''.join(lines))
for name in ('custom_nn', 'fconv_nn'):
    old = vendors / name
    if old.exists():
        shutil.move(str(old), str(backup / name))
print(f'Previous installation backup: {backup}')
PY

# The vendor installer interprets an existing custom OPP path as an override.
unset ASCEND_CUSTOM_OPP_PATH
bash "${packages[0]}" --force
source "$SCRIPT_DIR/env.sh"
export FCONV_ENABLE=0

# Outside the source checkout, pip sees the installed distribution rather than
# build-tree egg-info. Reinstall without changing Torch/TorchNPU dependencies.
cd /tmp
python3 -m pip uninstall -y fconv-npu
python3 -m pip install --force-reinstall --no-deps "${wheels[0]}"

python3 - <<'PY'
from importlib.metadata import version
import fconv_npu
import torch
from fconv_npu import fconv3d, get_stats

x = torch.zeros((1, 32, 3, 18, 18), device='npu', dtype=torch.float32)
w = torch.zeros((16, 32, 3, 3, 3), device='npu', dtype=torch.float32)
b = torch.ones(16, device='npu', dtype=torch.float32)
y = fconv3d(x, w, b, strict=True)
torch.testing.assert_close(y.cpu(), torch.ones((1, 16, 1, 16, 16)))
assert get_stats().fconv_calls == 1, get_stats()
print('Installed module:', fconv_npu.__file__)
for package in ('torch', 'torch-npu', 'fconv-npu'):
    print(f'{package}=={version(package)}')
print('Fconv NPU smoke test passed.')
PY

echo "Install complete. In your terminal, source $SCRIPT_DIR/env.sh before inference."
