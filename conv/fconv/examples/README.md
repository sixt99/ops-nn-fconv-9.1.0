# Standalone Fconv comparison

Build `test_aclnn_fconv` against the rebuilt operator package, then run it in the
configured CANN environment. It compares Fconv against native `aclnnConvolution`
and checks their outputs.

```bash
# Without bias (also the default when the flag is omitted)
./test_aclnn_fconv 1,32,1,32,12 32,32,1,1,1 1,32,1,32,12 fp32 --no-bias

# With the same per-channel bias supplied to both implementations
./test_aclnn_fconv 1,32,1,32,12 32,32,1,1,1 1,32,1,32,12 fp32 --bias
```

Use `fp16` or `bf16` instead of `fp32` for those activation/weight/output types.
Bias is a deterministic FP32 vector of shape `[Cout]`, with channel-dependent
values exactly representable in all three types. Both tests use identical
input, weight, and bias data; bias allocation and copying happen before timing.
The output prints `bias = yes` or `bias = no`. `--help` lists the arguments.

With no shapes supplied, the original default shapes are used. Existing
invocations remain bias-free. Throughput uses the existing convolution FLOP
formula for both bias settings. A failed or non-finite correctness comparison
returns a nonzero exit status.
