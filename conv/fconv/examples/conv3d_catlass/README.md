# conv3d_catlass comparison

After sourcing your CANN environment, run from the Fconv repository root:

```bash
bash conv/fconv/examples/conv3d_catlass/build.sh
export FCONV_CONV3D_CATLASS_LIBRARY="$PWD/build/conv3d_catlass-current/libconv3d_catlass.so"
```

The build uses `CATLASS_ROOT` or the sibling `../catlass` checkout. To specify
another checkout, pass its path to `build.sh`. Upstream CATLASS headers are not modified.

Build `test_aclnn_fconv` normally, then run:

```bash
./build/test_aclnn_fconv \
  1,32,3,3,18 16,32,3,3,3 1,16,1,1,16 bf16 --conv3d_catlass
```

Supports BF16/FP16 with bias (the default) on Atlas A2/A3. FP32, no-bias,
and unsupported shapes print a skip message; conv3d_ops_nn/Fconv still run.

conv3d_catlass uses fixed internal tiles and distributes work across Cube cores.
Its reported time includes input/weight packing, convolution, and output
unpacking, with two warm-ups before one timed call. Absolute-error mean and population variance are reported
against conv3d_ops_nn, using the same statistics as Fconv and no tolerance threshold.

`bash conv/fconv/pytorch/setup.sh` also attempts this build at the end.
If the plugin cannot be built, it prints a message and leaves Fconv setup successful.
Set `CATLASS_ROOT` first if the checkout is not at `../catlass`.
