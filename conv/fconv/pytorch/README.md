# Fconv TorchNPU integration

This package exposes the installed `aclnnFconv` operator as
`torch.ops.fconv_npu.fconv` and can route `torch.nn.Conv3d.forward` calls to it
during inference.

## Prerequisites

Build the `ops-nn-fconv` package and install it in the target CANN environment
first. The generated `aclnnFconv` host library, kernel and operator metadata must
be visible in that same environment. Build this wheel inside the exact Python,
PyTorch and TorchNPU environment used for inference.

The bridge is currently targeted at and verified structurally against CANN
9.1.0, PyTorch 2.10.0, TorchNPU 2.10.0.post4, and Ascend 910B. TorchNPU must
ship the C++-extension op-plugin headers, including
`op_plugin/include/npu_cpp_extension.h`.

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
cd conv/fconv/pytorch
bash build_wheel.sh
python3 -m pip install --force-reinstall --no-deps dist/fconv_npu-*.whl
python3 -m unittest tests.test_fconv
```

`setup.py` intentionally lists the two adapter sources explicitly. Do not copy
op-plugin sources into `csrc`. The bridge uses TorchNPU's exported
`EXEC_NPU_CMD_EXT` helper from the installed headers and libraries.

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

The current Fconv kernel supports NCDHW float32, float16, and bfloat16 tensors,
batch size one, stride and dilation one, groups one, and its current
pointwise/direct tiling shape constraints. Only zero padding dispatches to
Fconv; calls with nonzero padding fall back to the native convolution without
changing the input tensor. Optional bias must have shape `[Cout]` and either
float32 or the input dtype. The Python wrapper preserves bias dtype and makes
it contiguous. The direct path initializes GM output with bias in the output
dtype before atomically accumulating convolution partials. Matching bias is
broadcast without conversion; FP32 bias is converted for FP16/BF16 output.
The validated runtime bias descriptor selects the storage type through tiling;
optional-input compiler macros do not select the bias pointer type.
The pointwise path seeds the FP32 L0C accumulator using bias in its storage
dtype. Neither path launches a separate bias Add kernel.

Rebuild and reinstall **both the custom OPP and this wheel** after this change:
the generated ACLNN signature now has an optional bias argument before the
output, and older binaries/wheels are incompatible. Rebuild standalone examples
as well; the no-bias example passes `nullptr`.

Set
`FCONV_STRICT_SHAPES=1` to turn unsupported calls into errors.

Eligible tensors are normalized to the base ACL `ND` physical format before
dispatch. This is required because a tensor can be logically contiguous while
TorchNPU still stores it in a private blocked format used by model inference;
the prebuilt Fconv kernels accept base `ND`/`NCDHW` tensors.

Set `FCONV_LOG_SHAPES=1` to print one JSON record immediately before every
native Fconv dispatch. The record includes a process-local attempt number, the
input, weight and output shapes, and original and dispatch ACL storage formats.
Because the record is emitted before launching the operator, the last record
identifies a call that fails before it can appear as a completed profiler entry.

The C++ extension calls `aclnnFconv` through TorchNPU's
`EXEC_NPU_CMD_EXT` C++-extension helper. TorchNPU handles custom OPP symbol
discovery, tensor-to-ACL conversion, workspace allocation, executor lifetime,
and dispatch on its current stream and task queue. The wheel does not compile
or copy op-plugin implementation sources.

Before building or running, source both CANN and the installed Fconv OPP
environment. In the targeted CANN 9.1.0 installation this normally starts with:

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
```

The Fconv OPP installer must additionally make `libcust_opapi.so` discoverable
through `ASCEND_CUSTOM_OPP_PATH`, the configured vendor list under
`$ASCEND_OPP_PATH/vendors`, or `LD_LIBRARY_PATH`. Missing libraries and symbols
are reported by name when the first Fconv call is made.
