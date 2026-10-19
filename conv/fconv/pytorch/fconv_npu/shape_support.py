"""Shape eligibility shared by the TorchNPU bridge and standalone sweeps.

No Torch or NPU initialization is needed to use this module.
"""


def shape_unsupported_reason(input_shape, weight_shape):
    if len(input_shape) != 5 or len(weight_shape) != 5:
        return "rank_not_5"
    if input_shape[0] != 1:
        return "batch_not_1"
    if input_shape[1] != weight_shape[1]:
        return "channel_mismatch"
    spatial = tuple(input_shape[index] for index in range(2, 5))
    kernel = tuple(weight_shape[index] for index in range(2, 5))
    output = tuple(spatial[index] - kernel[index] + 1 for index in range(3))
    if any(value <= 0 for value in output):
        return "kernel_larger_than_input"

    if kernel != (1, 1, 1):
        if kernel[2] != 3:
            return "direct_kw_not_3"
        if input_shape[1] % 32:
            return "direct_cin_unaligned"
        if weight_shape[0] % 16:
            return "direct_cout_unaligned"
        if output[2] < 16 or output[2] % 16:
            return "direct_wout_unaligned"
        if spatial[2] > 65535:
            return "direct_win_too_large"
    return None

