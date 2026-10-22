# Standalone Fconv comparison

After installing the operator package, build and run the test:

```bash
cd /workspace/ops-nn-fconv-9.1.0
source conv/fconv/pytorch/setup.sh
bash build.sh --run_example fconv eager cust --vendor_name=custom
```

This creates `build/test_aclnn_fconv` and runs it with the default shapes.
It compares Fconv against conv3d_ops_nn `aclnnConvolution` and reports output error statistics.
To run it again with explicit shapes:

```bash
# Without bias (explicit opt-out)
./build/test_aclnn_fconv 1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128 fp32 --no-bias

# With the same per-channel bias supplied to both implementations
./build/test_aclnn_fconv 1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128 fp32 --bias
```

Use `fp16` or `bf16` instead of `fp32` for those activation/weight/output types.
Bias is enabled by default. Bias is a deterministic vector of shape `[Cout]` in the input dtype by default
(`--bias-dtype=fp32` selects FP32), with channel-dependent
values exactly representable in all three types. Both tests use identical
input, weight, and bias data; bias allocation and copying happen before timing.
The output prints `bias = yes` or `bias = no`. `--help` lists the arguments.

Build the optional conv3d_catlass plugin with `bash conv/fconv/examples/conv3d_catlass/build.sh`
(after sourcing CANN; defaults to a sibling CATLASS checkout). For BF16/FP16 usage, see
[conv3d_catlass plugin build and usage](conv3d_catlass/README.md). Its support files live
together in `examples/conv3d_catlass/`; the Fconv operator does not depend on them.

With no shapes supplied, the input, weight and output shapes above are used. Bias is enabled unless `--no-bias` is supplied. Throughput uses the existing convolution FLOP
formula for both bias settings. Error reporting uses the mean and population
variance of absolute elementwise differences against conv3d_ops_nn, without a
tolerance threshold or verdict. Nonfinite values are counted and make both
statistics infinite. Only execution errors cause a nonzero exit status.

Fconv uses contiguous DMA and row Gather for weight preparation in BF16,
FP16, and FP32. `--preprocess-only=input|weights|both` measures preparation
stages separately. CSV benchmark sweeps are maintained in
`multimodal-profiling`; use its `benchmark/run_fconv_sweep.py` runner.
