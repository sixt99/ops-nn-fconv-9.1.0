#!/usr/bin/env bash
# Run all weight-transpose modes with identical, explicitly quoted shapes.
# Usage: bash compare_transpose.sh [fp32|bf16|fp16] [input weight output]
set -uo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
example="${FCONV_EXE:-$repo_root/build/test_aclnn_fconv}"
dtype="${1:-bf16}"
if [[ "$dtype" == --help || "$dtype" == -h ]]; then
    echo "Usage: $0 [fp32|bf16|fp16] [N,C,D,H,W Cout,Cin,Kd,Kh,Kw N,Cout,Dout,Hout,Wout]"
    exit 0
fi
case "$dtype" in fp32|bf16|fp16) ;; *) echo "Invalid dtype: $dtype" >&2; exit 2 ;; esac
if (( $# != 0 && $# != 1 && $# != 4 )); then
    echo "Supply a dtype alone, or a dtype and all three shapes; use --help." >&2
    exit 2
fi
shapeInput="${2:-1,1024,3,34,34}"
shapeWeight="${3:-1024,1024,3,3,3}"
shapeResult="${4:-1,1024,1,32,32}"
if [[ ! -x "$example" ]]; then
    echo "Example not found/executable: $example; rebuild the operator and example first." >&2
    exit 2
fi
export FCONV_BLOCK_DIM="${FCONV_BLOCK_DIM:-20}"
export FCONV_PREPROCESS_REPORT=1
unset FCONV_BENCH_PREPROCESS
for mode in baseline gather gather-table; do
    for bias in --no-bias --bias; do
        echo "----- $dtype / $mode / $bias -----"
        status=0
        FCONV_WEIGHT_TRANSPOSE="$mode" "$example" \
            "$shapeInput" "$shapeWeight" "$shapeResult" "$dtype" "$bias" || status=$?
        # The existing numerical comparison can return 500000 (shell exit 32).
        # Keep collecting speed results; other failures stop this comparison.
        if (( status != 0 && status != 32 )); then
            echo "Execution failed in $mode (exit $status); inspect the error above." >&2
            exit "$status"
        fi
    done
done
