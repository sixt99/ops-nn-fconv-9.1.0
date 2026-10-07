# Fconv TorchNPU integration

This package exposes the installed `aclnnFconv` operator as
`torch.ops.fconv_npu.fconv` and can route `torch.nn.Conv3d.forward` calls to it
during inference.

## Prerequisites

Build the `ops-nn-fconv` package and install it in the target CANN environment
first. The generated `aclnnFconv` host library, kernel and operator metadata must
be visible in that same environment. Build this wheel inside the exact Python,
PyTorch and TorchNPU environment used for inference.

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
cd conv/fconv/pytorch
bash build_wheel.sh
python3 -m pip install --force-reinstall --no-deps dist/fconv_npu-*.whl
python3 -m unittest tests.test_fconv
```

`setup.py` intentionally lists the two adapter sources explicitly. Do not copy
`op_plugin/utils/op_api_common.cpp` into `csrc`; an old untracked copy is not
part of this extension and can be deleted safely before building.

After installation, verify the installed wheel from outside this source tree.
This catches missing runtime link dependencies that can be hidden by build-tree
artifacts:

```bash
cd /tmp
python3 -c "from fconv_npu import enable_conv3d_patch, patch_enabled; enable_conv3d_patch(); assert patch_enabled()"
```

The extension loader searches both the active source checkout and installed
site-packages. This keeps the smoke-test command valid when it is run directly
from `pytorch/`, where the source package otherwise shadows the installed wheel.

## Explicit use

```python
from fconv_npu import fconv3d

output = fconv3d(input, weight, bias, padding=0)
```

## Existing models

Enable the guarded `nn.Conv3d.forward` patch before constructing or running the
model:

```python
from fconv_npu import enable_conv3d_patch

enable_conv3d_patch()
```

Only supported calls dispatch to Fconv. Other calls use native
`torch.nn.functional.conv3d`, with counters available from `get_stats()`.

The current Fconv kernel requires NCDHW float32 tensors, batch size one, stride
and dilation one, groups one, and its current pointwise/direct tiling shape
constraints. Only zero padding dispatches to Fconv; calls with nonzero padding
fall back to the native convolution without changing the input tensor. Bias is
added around the core call. Set `FCONV_STRICT_SHAPES=1` to turn unsupported
calls into errors.

For integration testing with FP16/BF16 inference, set
`FCONV_ALLOW_DTYPE_CAST=1`. Eligible convolutions are cast to FP32 for Fconv and
the result is cast back. The exit report counts these as `dtype_cast_calls`.
This bridge proves end-to-end replacement but should not be used for performance
claims; native FP16/BF16 kernel support is the production solution.

Set `FCONV_LOG_SHAPES=1` to print one JSON record immediately before every
native Fconv dispatch. The record includes a process-local attempt number and
the actual post-cast input, weight and output shapes. Because the record is
emitted before launching the operator, the last record identifies a call that
fails before it can appear as a completed profiler entry.

The C++ extension resolves `aclnnFconv` from the installed custom OPP package
and dispatches it through TorchNPU's current stream and task queue. The adapter
is self-contained: it does not compile or link private op-plugin sources and it
does not access TorchNPU's private `NPUStorageImpl` ABI.

Before building or running, source both CANN and the installed Fconv OPP
environment. In a CANN 8.5.1 versioned installation this normally starts with:

```bash
source /usr/local/Ascend/cann-8.5.1/set_env.sh
```

The Fconv OPP installer must additionally make `libcust_opapi.so` discoverable
through `ASCEND_CUSTOM_OPP_PATH`, the configured vendor list under
`$ASCEND_OPP_PATH/vendors`, or `LD_LIBRARY_PATH`. Missing libraries and symbols
are reported by name when the first Fconv call is made.
