# BF16 preprocessing experiment

Branch: `perf/bf16-preprocessing`, based on `db4716457`.

The original weight transpose reads each `(Cout, Cin)` pair as a separate
short DMA block, pads its 27 elements to 32, and uses `TransDataTo5HD`.
For BF16 and Cout=Cin=1024, this means 1,048,576 source blocks of 54 bytes.
They are batched DMA blocks, not that many API calls. Halving their length
relative to FP32 does not halve the block count or instruction overhead.

This branch adds two replacements for BF16/FP16/FP32 27-tap filters:

| `FCONV_WEIGHT_TRANSPOSE` | Input DMA | UB operation | Offset storage |
|---|---|---|---|
| `baseline` | One short block per channel pair | Existing padded transpose | None |
| `gather` | One contiguous block per channel tile | Gather each of 27 tap rows | One shared channel-offset row |
| `gather-table` | One contiguous block per channel tile | One Gather call for a full tile | Full reusable transpose-offset table |

`gather` is the experimental branch default for BF16/FP16 27-tap weights.
FP32 retains the original default, but explicit `gather` and `gather-table`
selection now works for FP32 as well. Other filter shapes retain the original
transpose; explicit gather selection on non-27-tap filters is an error. Use
`baseline` to restore the original algorithm and tiling. The reported BF16
1024x1024-channel, output 1x32x32 experiment improved from about 1.015 ms to
0.421 ms; the larger 2048x1024-channel, output 18x40x128 case improved from
41.9232 ms to 40.6843 ms. These are supplied device results, not measurements
made in this host workspace. FP32 gather performance is not yet measured.

Both candidates retain double buffering, rotate weight tasks after input tasks,
preserve the exact output layout, and avoid per-row input padding. Offsets are
created with vector instructions once per active worker. The first input DMA
starts while those offsets are prepared. The gather-table variant uses the
row-gather path for a short final tile. No weights are cached across calls;
updated weights are handled normally. The convolution arithmetic is unchanged.

## Build on the device machine

Rebuild and reinstall the operator **and** rebuild the standalone example.
The shared host/kernel tiling struct changed; an old installed package is not
compatible with the new example's benchmarking controls.

Use your normal Fconv package installation workflow. The repository's complete
rebuild/install workflow is:

```bash
bash conv/fconv/pytorch/setup.sh
source conv/fconv/pytorch/setup.sh
```

The setup script also runs the normal default convolution example after building;
its pre-existing correctness failure may return nonzero even after installation
and creation of `build/test_aclnn_fconv` succeeded. Check the build/install output
and executable before starting the benchmark. To rebuild the example separately:

```bash
bash build.sh --run_example fconv eager cust --vendor_name=custom
```

## First comparison

Run from the repository root on real hardware, using the same idle device and
core configuration for every variant:

```bash
python3 conv/fconv/benchmark/benchmark_preprocessing.py \
  --exe build/test_aclnn_fconv --samples 5 --output preprocessing.csv
```

The two default cases are the exact shapes from the reports:

```text
(1,1024,3,34,34) (1024,1024,3,3,3) -> (1,1024,1,32,32)
(1,1024,3,66,66) (512,1024,3,3,3) -> (1,512,1,64,64)
```

The runner measures BF16 and FP32, comparing all three weight algorithms for
each dtype. Each sample runs the example in a fresh process,
with two warmup launches and one ACL-event-timed launch. Candidate order is
interleaved with a fixed random seed. Four stages are measured:

- `input`: input packing only, followed by the existing cross-core barrier.
- `weights`: weight preparation only, followed by the barrier.
- `both`: both preparation stages and their handoff/barrier.
- `full`: ordinary complete Fconv, including output initialization and arithmetic.

Preprocessing-only modes intentionally do not compute the convolution. They print
**preprocessing time**, never convolution TFLOP/s or a correctness comparison.
Their output tensors are not valid convolution results. These modes are opt-in
through `--preprocess-only=input|weights|both`; do not set the internal
`FCONV_BENCH_PREPROCESS` environment variable for ordinary application runs.

The runner verifies the reported implementation mode so an old package cannot
silently masquerade as a candidate. A normal full-convolution correctness-failure
exit (32) is recorded without stopping the speed experiment. All other execution
errors abort it, preserving logs. The runner never changes correctness tolerances.

Artifacts:

- `preprocessing.csv`: median/min/max time, speedup over the matched original
  baseline, effective tile sizes, and logical read+write GB/s for preparation.
- `preprocessing.samples.csv`: each sample, exit status, and full-run mismatches.
- `preprocessing.logs/`: complete stdout/stderr and command for each sample.

Use a new output filename for every run; previous artifacts are never overwritten.
Logical GB/s counts useful GM reads+writes; it is not measured HBM traffic and
excludes padding, UB accesses, and cache effects. Standalone stage timings are
not guaranteed to add to the combined time because scheduling/cache state differ.
The simulator's total vector-core duration is not an isolated stage measurement.

## Tile sweep

```bash
python3 conv/fconv/benchmark/benchmark_preprocessing.py \
  --exe build/test_aclnn_fconv --dtypes bf16 \
  --stages input weights both --sweep --samples 5 --output preprocessing-sweep.csv
```

The sweep tries smaller input spatial tiles and weight channel tiles. It does not
assume that filling UB maximizes throughput. Requested overrides that exceed the
capacity-safe default or break alignment are ignored; CSVs report **effective**
tiles, so duplicate configurations can be identified. The one-factor sweep does
not explore every combination of input/weight tile sizes.

To test the best combination in the full convolution:

```bash
FCONV_WEIGHT_TRANSPOSE=gather-table \
FCONV_PACK_SPATIAL_TILE=512 \
FCONV_TRANSPOSE_CHANNEL_TILE=256 \
./build/test_aclnn_fconv \
  1,1024,3,34,34 1024,1024,3,3,3 1,1024,1,32,32 bf16 --no-bias
```

These tile values are examples, not a measured recommendation. Input spatial
tiles must align to C0 (16 for BF16, 8 for FP32). Weight channel tiles align to 16.
Do not change the environment within a running application and expect cached
operator tilings to update; start a fresh process.

## Local validation and references

The local checkout has no CANN device compiler/runtime. Host models exercise the
actual helper code with AddressSanitizer/UndefinedBehaviorSanitizer, comparing
both new paths in 16- and 32-bit storage to the original transpose, with tails, worker rotations,
UB bounds, bit patterns, and DMA block counts. They also exercise BF16/FP16 input
packing, including the two reported input-plane sizes. This does not establish
hardware compilation, asynchronous event correctness, or throughput.

```bash
python3 conv/fconv/tests/check_weight_gather.py
ASAN_OPTIONS=detect_leaks=0 python3 conv/fconv/tests/check_weight_transpose.py
ASAN_OPTIONS=detect_leaks=0 python3 conv/fconv/tests/check_input_pack.py
ASAN_OPTIONS=detect_leaks=0 python3 conv/fconv/tests/check_example_bias.py
python3 conv/fconv/tests/check_preprocessing_benchmark.py
```

Sources inspected:

- CATLASS `include/catlass/gemm/kernel/padding_matmul.hpp`: selects contiguous
  loads for suitable aligned shapes, and padded row loads for unaligned widths.
  It does not demonstrate a bulk-Gather speedup for 27-tap filters.
- CATLASS `include/catlass/gemm/tile/atlasa2/copy_gm_to_l1.hpp`: ND-to-NZ
  conversion while loading L1. This is a possible larger redesign, not a direct
  replacement for this operator's tap-major weight workspace.
- Official Ascend C API documentation for `Gather`, `CreateVecIndex`, `Muls`,
  `Adds`, and `DataCopyPad`; their A2/A3 interfaces are used here. Gather treats
  offsets as byte offsets. BF16 payloads use a bit-preserving `half` storage view; FP32 uses `uint32_t`.
- [Official DataCopyPad reference](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/850/API/ascendcopapi/atlasascendc_api_07_0265.html).

If the weight stage improves but the full convolution does not, retain the full
measurement as the deciding result. If input packing dominates instead, use the
input tile sweep before attempting an invasive input-layout redesign.

## Follow-up correctness audit

The second audit checked the A2/A3 implementation of the Gather count wrapper,
not just its mathematical interface. That wrapper uses an 8-bit repeat counter,
with 128 elements per repeat for 16-bit operands and 64 for 32-bit operands.
The production host tiler caps full-table tiles so
`channelTile * 27 <= 255 * (256 / sizeof(T))`; row mode is capped at 4080 channels. Both satisfy the limit. The test model now enforces this limit
and models the full-repeat/tail split. Generic helper cases outside the supported
call limits are excluded rather than silently accepted by an idealized model.

Index checks:

- Row mode uses byte offset `sizeof(T) * (channel * taps + tap)`.
- Table mode stores that same offset at index `tap * channelTile + channel`.
- A partial channel tile takes the row-mode fallback, using a tap-row pitch
  rounded to a 32-byte block (16 BF16/FP16 or 8 FP32 elements). Output DMA writes only the valid channel count.
- All tile buffers and offset rows are 32-byte aligned; UB planning includes
  both double-buffered data queues and the offset table.
- Input queue reuse follows Gather completion through the queue's vector-to-DMA
  dependency. Output queue reuse follows output DMA completion. The final
  MTE3-to-scalar wait precedes the cross-core barrier and cube consumption.

The strengthened host tests passed 33,708 weight-helper cases in 16/32-bit
storage, including all three reported full-sized weight tensors, with bounds/undefined-behavior sanitizers.
Small cases compare against the original transpose; the large cases check every
element against the independent logical transpose. Test data now uses mixed
32-bit hashes plus special BF16 and FP32 encodings rather than a 16-bit linear sequence
that repeated every 65,536 elements. The original 9,000 FP32 weight cases,
271 FP32 input-pack cases, 45 example runs, and six benchmark-runner tests also
passed; the new helper test additionally covers 108 16-bit input-pack cases.

The first audit required no production transpose correction. The subsequent
FP32 extension adds 32-bit storage views, 8-element row alignment, dtype-dependent
repeat limits, and smaller UB-safe tiles. Hardware compilation and asynchronous
execution of the FP32 extension still require the remote run.

## Shell comparison and FP32 flag failure

Earlier commits rejected `FCONV_WEIGHT_TRANSPOSE=gather` and `gather-table` for
FP32 at host tiling. That caused `aclnnFconvGetWorkspaceSize` to fail, independently
of shape. Rebuild/reinstall the operator after pulling the FP32 extension; the
same executable and flags can then exercise all three modes for either dtype.

A shell assignment must not contain spaces around `=`. Lines such as
`shapeInput = ...` execute a command named `shapeInput`; empty shape variables
can then cause the example to run its default shape instead of the intended one.
The repository provides a quoted, explicit comparison:

```bash
bash conv/fconv/benchmark/compare_transpose.sh fp32 \
  1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128
```

This runs baseline, gather, and gather-table, each without/with bias. It reports
effective preprocessing mode/tiles and continues after the existing numerical
comparison failure, but stops on other execution failures. FP32 still defaults
to baseline if `FCONV_WEIGHT_TRANSPOSE` is unset. No dtype silently falls back
when explicitly selecting a supported gather mode.
