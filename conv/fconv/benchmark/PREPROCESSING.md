# Fconv preprocessing

Direct convolution prepares inputs and weights on the AIV cores before cube
computation. Weight preparation uses one implementation for BF16, FP16, and
FP32: contiguous DMA into UB followed by a Gather for each filter tap.
There is no runtime algorithm selector.

The weight layout changes from `[Cout * Cin, taps]` to `[taps, Cout * Cin]`.
Each worker constructs one reusable row of byte offsets:
`sizeof(T) * channel * taps`. Each tap adds `sizeof(T) * tap` as its Gather base.
The 16-bit path uses a `half` storage view; FP32 uses `uint32_t`. No floating-point
arithmetic is performed on the payload, preserving all bits.

Input and output queues are double buffered. The first contiguous DMA starts
while the offsets are built. Weight tasks rotate after preceding input tasks.
A worker reclaims input-packing UB before preparing weights, and the final
MTE3-to-scalar wait precedes the cross-core barrier and cube consumption.
Weights are prepared on every call, so updated weights are handled normally.
Pointwise convolution uses its existing Matmul path without these conversions.

## Build on the device machine

Rebuild and reinstall the operator and rebuild the example. The host/kernel
tiling structure changed; binaries built from different versions must not be mixed.

```bash
bash conv/fconv/pytorch/setup.sh
source conv/fconv/pytorch/setup.sh
```

The setup script also runs the default example after building. Its numerical
comparison can return nonzero even after installation and example creation have
succeeded. Check the build/install output. To rebuild the example separately:

```bash
bash build.sh --run_example fconv eager cust --vendor_name=custom
```

Run one shape without and with bias:

```bash
bash conv/fconv/benchmark/run_fconv.sh fp32 \
  1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128
```

The runner quotes shapes explicitly, reports effective tile sizes, continues
after the numerical comparison's exit 32, and stops on other execution errors.

## Measure preparation stages

```bash
python3 conv/fconv/benchmark/benchmark_preprocessing.py \
  --exe build/test_aclnn_fconv --samples 5 --output preprocessing.csv
```

The defaults measure BF16 and FP32 on these shapes:

```text
(1,1024,3,34,34) (1024,1024,3,3,3) -> (1,1024,1,32,32)
(1,1024,3,66,66) (512,1024,3,3,3) -> (1,512,1,64,64)
```

Each sample runs in a fresh process with two warmup launches and one
ACL-event-timed launch. Execution order is shuffled with a fixed seed.
Four stages are available:

- `input`: input packing and the cross-core barrier.
- `weights`: weight preparation and the barrier.
- `both`: both preparation stages and their handoff/barrier.
- `full`: complete convolution, including output initialization and arithmetic.

Preprocessing-only execution does not produce a convolution result. It prints
preprocessing time without throughput or correctness checks. Use the example's
`--preprocess-only=input|weights|both` option for this measurement; leave it unset
for application runs. `FCONV_BENCH_PREPROCESS` is its internal host-tiling control.

A full-convolution numerical-comparison failure (exit 32) is recorded without
stopping the measurement. Other execution errors abort it and preserve logs.
The runner does not change correctness tolerances.

Artifacts:

- `preprocessing.csv`: median/min/max time, speedup relative to automatic tile
  sizes for the same shape/dtype/stage, effective tiles, and logical read+write GB/s.
- `preprocessing.samples.csv`: individual samples, exit status, and mismatches.
- `preprocessing.logs/`: stdout/stderr and command for every sample.

Use a new output filename for each run. Logical GB/s counts useful GM reads and
writes; it excludes padding, UB accesses, and cache effects. Standalone stage
times need not add to combined time because scheduling and cache state differ.
Simulator vector-core duration is not an isolated preparation-stage measurement.

## Tile sizing and sweeps

For a channel tile of `C` and `T` filter taps, UB holds
`4 * C * T * sizeof(element) + 4 * C` bytes. Channel tiles align to 16 elements
and are capped at 4080, within the Gather count wrapper's 8-bit repeat limit
for both storage widths. Each output tap row aligns to 32 bytes, including short
final channel tiles. Output DMA writes only valid elements.

Complete-filter tiles must fit UB, and the tap count must fit the output DMA's
4095-block limit. These checks apply to all supported direct filter shapes,
including the usual 3×3×3 filter.

```bash
python3 conv/fconv/benchmark/benchmark_preprocessing.py \
  --exe build/test_aclnn_fconv --dtypes bf16 \
  --stages input weights both --sweep --samples 5 --output preprocessing-sweep.csv
```

The sweep varies input spatial tiles and weight channel tiles independently.
It keeps the same Gather implementation throughout. Overrides exceeding the
capacity-safe default or violating alignment are ignored; the CSV records the
effective sizes. It does not explore every combination of tile sizes.

```bash
FCONV_PACK_SPATIAL_TILE=512 \
FCONV_TRANSPOSE_CHANNEL_TILE=256 \
./build/test_aclnn_fconv \
  1,1024,3,34,34 1024,1024,3,3,3 1,1024,1,32,32 bf16 --no-bias
```

These tile sizes are examples, not measured recommendations. Input spatial
tiles align to C0 (16 for BF16/FP16, 8 for FP32); weight channel tiles align to 16.
`FCONV_PREPROCESS_REPORT=1` prints the effective sizes. Start a fresh process
when changing tile overrides because operator tilings may be cached.

## Local validation

```bash
python3 conv/fconv/tests/check_weight_gather.py
python3 conv/fconv/tests/check_gather_tiling.py
ASAN_OPTIONS=detect_leaks=0 python3 conv/fconv/tests/check_input_pack.py
ASAN_OPTIONS=detect_leaks=0 python3 conv/fconv/tests/check_example_bias.py
python3 conv/fconv/tests/check_preprocessing_benchmark.py
```

Bounds-checked host models execute the actual Gather helper for 16- and 32-bit
storage. An independent transpose oracle checks bit patterns, channel tails,
worker rotations, single-write coverage, UB usage, and DMA block counts.
Full-size reported tensors and special floating-point encodings are included.
The input packer is also exercised in both storage widths.

This host workspace has no CANN device compiler/runtime. Host checks do not
establish device compilation, asynchronous execution, or device throughput;
those require rebuilding and running on the Ascend machine.
