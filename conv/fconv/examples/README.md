# Compare convolutions

After [installation](../pytorch/README.md), run from the repository root:

```bash
source conv/fconv/pytorch/setup.sh
./build/test_aclnn_fconv 1,32,3,3,18 16,32,3,3,3 1,16,1,1,16 bf16
```

Arguments: input shape, weight shape, output shape, dtype (`bf16`, `fp16`, `fp32`).
Bias is enabled by default; use `--no-bias` to disable it or `--bias-dtype=fp32`.
Add `--conv3d_catlass` for the [optional plugin](conv3d_catlass/README.md).

Each backend uses two warm-ups and one timed call. Error statistics against
conv3d_ops_nn report the mean and population variance of absolute errors,
without a tolerance verdict.

To rebuild the executable:

```bash
bash build.sh --run_example fconv eager cust --vendor_name=custom
```
