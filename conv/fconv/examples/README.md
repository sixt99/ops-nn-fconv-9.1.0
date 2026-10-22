# Fconv correctness test

After [installation](../pytorch/README.md), run from the repository root:

```bash
source conv/fconv/pytorch/setup.sh
./build/test_aclnn_fconv 1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128 bf16
```

Compares Fconv against your installed ops-nn `aclnnConvolution`. Reports time,
throughput, and the mean and population variance of absolute errors.
Arguments: input shape, weight shape, output shape, dtype (`bf16`, `fp16`, `fp32`).
Bias defaults to enabled; use `--no-bias` or `--bias-dtype=fp32` as needed.
With no arguments, the test uses this large shape with FP32 inputs and bias enabled.

Full comparisons and sweeps live in
[multimodal-profiling](../../../../multimodal-profiling/README.md#convolution-benchmarks).
