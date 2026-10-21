# Standalone Fconv comparison

After installing the operator package, build and run the test:

```bash
cd /workspace/ops-nn-fconv-9.1.0
source conv/fconv/pytorch/setup.sh
bash build.sh --run_example fconv eager cust --vendor_name=custom
```

This creates `build/test_aclnn_fconv` and runs it with the default shapes.
It compares Fconv against native `aclnnConvolution` and checks their outputs.
To run it again with explicit shapes:

```bash
# Without bias (also the default when the flag is omitted)
./build/test_aclnn_fconv 1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128 fp32 --no-bias

# With the same per-channel bias supplied to both implementations
./build/test_aclnn_fconv 1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128 fp32 --bias
```

Use `fp16` or `bf16` instead of `fp32` for those activation/weight/output types.
Bias is a deterministic vector of shape `[Cout]` in the input dtype by default
(`--bias-dtype=fp32` selects FP32), with channel-dependent
values exactly representable in all three types. Both tests use identical
input, weight, and bias data; bias allocation and copying happen before timing.
The output prints `bias = yes` or `bias = no`. `--help` lists the arguments.

With no shapes supplied, the input, weight and output shapes above are used. Existing
invocations remain bias-free. Throughput uses the existing convolution FLOP
formula for both bias settings. A failed or non-finite correctness comparison
returns a nonzero exit status.

Fconv uses contiguous DMA and row Gather for weight preparation in BF16,
FP16, and FP32. `--preprocess-only=input|weights|both` measures preparation
stages separately. See [preprocessing measurements and tile sweeps](../benchmark/PREPROCESSING.md)
for installation requirements and the benchmark runner.
