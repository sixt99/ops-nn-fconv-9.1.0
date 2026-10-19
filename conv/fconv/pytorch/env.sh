#!/usr/bin/env bash
# Source this file before building or running Fconv.
unset LD_PRELOAD
export CANN_ROOT="${CANN_ROOT:-/usr/local/Ascend/cann-9.1.0}"
source "$CANN_ROOT/set_env.sh" || return 1
export ASCEND_CUSTOM_OPP_PATH="$CANN_ROOT/opp/vendors/custom_nn"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:${LD_LIBRARY_PATH:-}"
export TASK_QUEUE_ENABLE=2
export FCONV_ENABLE=1
export FCONV_LOG_SHAPES=0
export FCONV_REPORT_AT_EXIT=1
