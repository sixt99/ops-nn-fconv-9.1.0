#!/usr/bin/env bash
# Source this file in each terminal used to build or run Fconv.

export CANN_ROOT="${CANN_ROOT:-/usr/local/Ascend/cann-9.1.0}"
if [[ ! -f "$CANN_ROOT/set_env.sh" ]]; then
    echo "CANN environment missing: $CANN_ROOT/set_env.sh" >&2
    return 1
fi

# A preloaded custom op library also initializes in Python compiler helpers.
# Remove it before starting any Python processes; preserve allocators such as
# jemalloc. LD_PRELOAD accepts both spaces and colons as separators.
_fconv_preload=""
_fconv_existing_preload="${LD_PRELOAD:-}"
IFS=: read -r -a _fconv_entries <<< "${_fconv_existing_preload// /:}"
for _fconv_entry in "${_fconv_entries[@]}"; do
    if [[ -n "$_fconv_entry" && "${_fconv_entry##*/}" != libcust_opapi.so ]]; then
        _fconv_preload="${_fconv_preload:+$_fconv_preload:}$_fconv_entry"
    fi
done
if [[ -n "$_fconv_preload" ]]; then
    export LD_PRELOAD="$_fconv_preload"
else
    unset LD_PRELOAD
fi
unset _fconv_preload _fconv_existing_preload _fconv_entries _fconv_entry

source "$CANN_ROOT/set_env.sh" || return
export ASCEND_CUSTOM_OPP_PATH="$CANN_ROOT/opp/vendors/custom_nn"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TASK_QUEUE_ENABLE=2
export FCONV_ENABLE=1
export FCONV_LOG_SHAPES=0
export FCONV_REPORT_AT_EXIT=1
unset FCONV_DEBUG_BRIDGE
