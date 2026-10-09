"""Small TorchNPU adapter for the custom aclnnFconv operator."""

from __future__ import annotations

import atexit
import json
import os
import pathlib
import sys
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch_npu  # Register and initialize the TorchNPU backend.
import torch.nn.functional as F
from torch import Tensor, nn


Triple = tuple[int, int, int]
_ACL_FORMAT_ND = 2
_loaded = False
_load_error: BaseException | None = None
_stats_lock = threading.Lock()
_patch_lock = threading.Lock()
_fconv_calls = 0
_fconv_attempts = 0
_dtype_cast_calls = 0
_fallback_reasons: Counter[str] = Counter()
_original_forward: Callable[[nn.Conv3d, Tensor], Tensor] | None = None
_report_registered = False


def _load_extension(required: bool = True) -> bool:
    global _load_error, _loaded
    if _loaded:
        return True
    if _load_error is None:
        package_dir = pathlib.Path(__file__).resolve().parent
        directories = [package_dir]
        directories.extend(
            pathlib.Path(entry).resolve() / "fconv_npu"
            for entry in sys.path
            if entry and pathlib.Path(entry).resolve() / "fconv_npu" != package_dir
        )
        libraries = [
            library for directory in directories for library in directory.glob("_C*.so")
        ]
        try:
            if not libraries:
                raise FileNotFoundError("No fconv_npu/_C*.so found on sys.path")
            torch.ops.load_library(str(libraries[0]))
            _loaded = True
        except BaseException as error:
            _load_error = error
    if _loaded:
        return True
    if required:
        raise RuntimeError(
            "Unable to load fconv_npu. Build/install the wheel in the target "
            "TorchNPU environment and install the Fconv OPP package."
        ) from _load_error
    return False


@dataclass(frozen=True)
class FConvStats:
    fconv_calls: int
    dtype_cast_calls: int
    fallback_calls: int
    fallback_reasons: dict[str, int]


def get_stats() -> FConvStats:
    with _stats_lock:
        reasons = dict(sorted(_fallback_reasons.items()))
        return FConvStats(
            _fconv_calls,
            _dtype_cast_calls,
            sum(reasons.values()),
            reasons,
        )


def reset_stats() -> None:
    global _dtype_cast_calls, _fconv_attempts, _fconv_calls
    with _stats_lock:
        _fconv_calls = 0
        _fconv_attempts = 0
        _dtype_cast_calls = 0
        _fallback_reasons.clear()


def format_stats() -> str:
    stats = get_stats()
    return "fconv_npu stats: " + json.dumps(
        {
            "fconv_calls": stats.fconv_calls,
            "dtype_cast_calls": stats.dtype_cast_calls,
            "fallback_calls": stats.fallback_calls,
            "fallback_reasons": stats.fallback_reasons,
        },
        sort_keys=True,
    )


def _triple(value: int | Sequence[int], name: str) -> Triple:
    result = (value, value, value) if isinstance(value, int) else tuple(map(int, value))
    if len(result) != 3:
        raise ValueError(f"{name} must contain exactly three values")
    return result


def _padding_tuple(padding: int | Sequence[int]) -> tuple[int, ...]:
    depth, height, width = _triple(padding, "padding")
    return (width, width, height, height, depth, depth)


def _npu_format(tensor: Tensor) -> int:
    """Return the tensor's physical ACL storage format."""
    return int(torch_npu.get_npu_format(tensor))


def _as_nd(tensor: Tensor) -> Tensor:
    """Make a logically contiguous tensor with base ND physical storage.

    ``Tensor.contiguous()`` only guarantees PyTorch strides on TorchNPU. A
    model tensor can remain in a private blocked format (for example
    NDC1HWC0/FRACTAL_Z_3D), for which Fconv has no prebuilt binary. Explicitly
    normalizing the physical format prevents aclnn from producing an executor
    with a null ``binInfo``.
    """
    tensor = tensor.contiguous()
    if _npu_format(tensor) != _ACL_FORMAT_ND:
        tensor = torch_npu.npu_format_cast(tensor, _ACL_FORMAT_ND)
    return tensor


def unsupported_reason(
    input: Tensor,
    weight: Tensor,
    *,
    stride: int | Sequence[int] = 1,
    padding: int | Sequence[int] | str = 0,
    dilation: int | Sequence[int] = 1,
    groups: int = 1,
    allow_dtype_cast: bool = False,
) -> str | None:
    if input.device.type != "npu" or weight.device.type != "npu":
        return "not_npu"
    if input.device != weight.device:
        return "device_mismatch"
    if input.dtype != weight.dtype or input.dtype not in {
        torch.float32,
        torch.float16,
        torch.bfloat16,
    }:
        return "dtype_not_supported"
    if input.ndim != 5 or weight.ndim != 5:
        return "rank_not_5"
    if input.shape[0] != 1:
        return "batch_not_1"
    if input.shape[1] != weight.shape[1]:
        return "channel_mismatch"
    if _triple(stride, "stride") != (1, 1, 1):
        return "stride_not_1"
    if _triple(dilation, "dilation") != (1, 1, 1):
        return "dilation_not_1"
    if groups != 1:
        return "groups_not_1"
    if isinstance(padding, str) and padding != "valid":
        return "string_padding_not_valid"

    pad = (0, 0, 0) if isinstance(padding, str) else _triple(padding, "padding")
    if any(value < 0 for value in pad):
        return "negative_padding"
    if pad != (0, 0, 0):
        return "padding_not_zero"
    spatial = tuple(input.shape[index] for index in range(2, 5))
    kernel = tuple(weight.shape[index] for index in range(2, 5))
    output = tuple(spatial[index] - kernel[index] + 1 for index in range(3))
    if any(value <= 0 for value in output):
        return "kernel_larger_than_input"

    if kernel != (1, 1, 1):
        if kernel[2] != 3:
            return "direct_kw_not_3"
        if input.shape[1] % 32:
            return "direct_cin_unaligned"
        if weight.shape[0] % 16:
            return "direct_cout_unaligned"
        if output[2] < 16 or output[2] % 16:
            return "direct_wout_unaligned"
        if spatial[2] > 65535:
            return "direct_win_too_large"
    return None


def fconv3d(
    input: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: int | Sequence[int] = 1,
    padding: int | Sequence[int] | str = 0,
    dilation: int | Sequence[int] = 1,
    groups: int = 1,
    *,
    padding_mode: str = "zeros",
    strict: bool = False,
    allow_dtype_cast: bool = False,
) -> Tensor:
    global _dtype_cast_calls, _fconv_attempts, _fconv_calls
    reason = unsupported_reason(
        input,
        weight,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        allow_dtype_cast=allow_dtype_cast,
    )
    if reason is None and not _load_extension(required=False):
        reason = "extension_unavailable"
    if reason is not None:
        with _stats_lock:
            _fallback_reasons[reason] += 1
        if strict:
            raise RuntimeError(f"Fconv cannot execute this Conv3d: {reason}")
        if padding_mode != "zeros":
            if isinstance(padding, str):
                raise ValueError("non-zero padding modes require numeric padding")
            input = F.pad(input, _padding_tuple(padding), mode=padding_mode)
            padding = 0
        return F.conv3d(input, weight, bias, stride, padding, dilation, groups)

    input_format = _npu_format(input)
    weight_format = _npu_format(weight)
    contiguous_input = _as_nd(input)
    contiguous_weight = _as_nd(weight)
    with _stats_lock:
        _fconv_attempts += 1
        attempt = _fconv_attempts
    if _truthy("FCONV_LOG_SHAPES"):
        output_shape = (
            contiguous_input.shape[0],
            contiguous_weight.shape[0],
            *(
                contiguous_input.shape[index] - contiguous_weight.shape[index] + 1
                for index in range(2, 5)
            ),
        )
        print(
            "fconv_npu dispatch: "
            + json.dumps(
                {
                    "attempt": attempt,
                    "pid": os.getpid(),
                    "input_shape": list(contiguous_input.shape),
                    "weight_shape": list(contiguous_weight.shape),
                    "output_shape": list(output_shape),
                    "input_dtype": str(contiguous_input.dtype),
                    "input_format": input_format,
                    "dispatch_input_format": _npu_format(contiguous_input),
                    "weight_dtype": str(contiguous_weight.dtype),
                    "weight_format": weight_format,
                    "dispatch_weight_format": _npu_format(contiguous_weight),
                    "result_dtype": str(input.dtype),
                    "device": str(contiguous_input.device),
                    "bias": bias is not None,
                },
                sort_keys=True,
            ),
            flush=True,
        )
    result = torch.ops.fconv_npu.fconv(contiguous_input, contiguous_weight)
    if bias is not None:
        # The result is fresh and unaliased. Updating it in place avoids
        # allocating a second full-size activation during VAE decoding.
        result.add_(bias.to(result.dtype).reshape(1, -1, 1, 1, 1))
    with _stats_lock:
        _fconv_calls += 1
    return result


def _truthy(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    return (
        default
        if value is None
        else value.lower() not in {"", "0", "false", "no", "off"}
    )


def enable_conv3d_patch(
    *,
    strict_shapes: bool | None = None,
    allow_dtype_cast: bool | None = None,
    report_at_exit: bool | None = None,
) -> bool:
    global _original_forward, _report_registered
    _load_extension()
    strict = (
        _truthy("FCONV_STRICT_SHAPES") if strict_shapes is None else strict_shapes
    )
    cast = (
        _truthy("FCONV_ALLOW_DTYPE_CAST")
        if allow_dtype_cast is None
        else allow_dtype_cast
    )
    report = (
        _truthy("FCONV_REPORT_AT_EXIT", True)
        if report_at_exit is None
        else report_at_exit
    )
    with _patch_lock:
        if _original_forward is not None:
            return False
        _original_forward = nn.Conv3d.forward

        def forward(module: nn.Conv3d, input: Tensor) -> Tensor:
            return fconv3d(
                input,
                module.weight,
                module.bias,
                module.stride,
                module.padding,
                module.dilation,
                module.groups,
                padding_mode=module.padding_mode,
                strict=strict,
                allow_dtype_cast=cast,
            )

        nn.Conv3d.forward = forward
        if report and not _report_registered:
            atexit.register(_report)
            _report_registered = True
    return True


def disable_conv3d_patch() -> bool:
    global _original_forward
    with _patch_lock:
        if _original_forward is None:
            return False
        nn.Conv3d.forward = _original_forward
        _original_forward = None
    return True


def patch_enabled() -> bool:
    return _original_forward is not None


def _report() -> None:
    stats = get_stats()
    try:
        print(format_stats(), flush=True)
        if stats.fconv_calls == 0:
            print("fconv_npu warning: no Conv3d call used Fconv.", flush=True)
    except (OSError, ValueError):
        # Profilers can close stdout before Python runs atexit callbacks.
        pass


__all__ = [
    "FConvStats",
    "disable_conv3d_patch",
    "enable_conv3d_patch",
    "fconv3d",
    "format_stats",
    "get_stats",
    "patch_enabled",
    "reset_stats",
    "unsupported_reason",
]
