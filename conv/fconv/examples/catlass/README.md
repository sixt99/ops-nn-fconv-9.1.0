# Optional CATLASS Conv3D comparison

The integration contains `build.sh`, `CMakeLists.txt`, `catlass_plugin.cpp` (kernel and
scheduler), and `convolution_benchmark.hpp` (host setup, timing, and shared
correctness checks), plus this README. CATLASS headers are used directly,
without generated or patched copies.

`test_aclnn_fconv --catlass` runs Native and Fconv as before, then benchmarks
CATLASS for BF16/FP16. FP32 prints `CATLASS FP32 is not available.` and keeps
the Native/Fconv results. CATLASS is checked independently against the same
Native result as Fconv, using the exact same tolerance and error-statistic code.

Build the optional plugin separately in a CANN environment with the ASC compiler:

From the Fconv repository root, after sourcing your CANN environment:

```bash
bash conv/fconv/examples/catlass/build.sh
export FCONV_CATLASS_LIBRARY="$PWD/build/catlass-current/libfconv_catlass.so"
```

The helper defaults to a sibling `../catlass` checkout. To use another location:

```bash
bash conv/fconv/examples/catlass/build.sh /path/to/catlass
```

You can also set `CATLASS_ROOT`. The helper works from any working directory,
builds into `build/catlass-current`, and prints the export command after success.
It uses the existing CATLASS checkout without downloading or modifying it.

Rebuild `test_aclnn_fconv` using the usual example build. CATLASS is loaded at
runtime only when requested; ordinary runs do not need the plugin. Manual host
link commands should include `-ldl`.

```bash
./build/test_aclnn_fconv \
  1,32,3,3,18 16,32,3,3,3 1,16,1,1,16 bf16 --bias --catlass
./build/test_aclnn_fconv \
  1,32,3,3,18 16,32,3,3,3 1,16,1,1,16 fp16 --bias --catlass
```

The adapter uses the fixed L1/L0 tiles from CATLASS `24_conv_bias` / its shared
library, targeting Atlas A2/A3 (`dav-2201`). Runtime partitioning assigns work to
all available Cube cores when enough logical work exists. It prints available
cores, launched blocks, tasks, and cores assigned tasks; these are scheduler
counts, not a profiler measurement of utilization. The original example's
`ConvCoreShape<2,2,2,2>` created at most 8 tasks for batch 1. The new entry point
is explicitly marked AIC-only. It does not autotune the L1/L0 tiles. CATLASS headers are unchanged. Only convolutions with bias are supported;
`--catlass --no-bias` prints an unsupported message and keeps Native/Fconv results.
Bias uses the same values as Fconv/Native (FP32 for BF16, FP16 for FP16).

CATLASS event time includes device input/weight packing into its blocked layouts,
the convolution kernel, and output unpacking to NCDHW. Packing is repeated on
every invocation, including weights; this measures an uncached invocation.
Allocation, workspace preparation, bias upload, and two warm-up calls are outside
the final measured call, matching the existing benchmark's timing approach.
The last call also reports separate event times for input packing, weight
packing, the kernel, and output unpacking, plus kernel-only TFLOP/s. The main
`CATLASS time` / `CATLASS TFLOP/s` still include all four stages. Output download
and correctness checks are outside the timed region.
The packed output is filled with NaNs before each invocation, outside timing,
so skipped/partial kernel writes cannot pass by reusing warm-up results.

Rebuild both the plugin and the executable for this version. V2 exports are
required; an older plugin is rejected with an explicit rebuild message.

The adapter requires Cin/Cout multiples of 16 and positive dimensions no greater
than 65535. It checks the documented fixed-tile L1 bound. Unsupported cases print
`CATLASS skipped: ...`; CATLASS CSV fields remain blank. A missing library or
CATLASS error prints `CATLASS failed: ...` and returns a nonzero status
(500001, observed as 33 on Unix when Native/Fconv correctness passes). The sweep
preserves Native/Fconv measurements but records the case as failed. No timings
are fabricated. `--catlass` cannot be combined with preprocessing-only mode.

From the profiling repository:

```bash
python3 benchmark/run_fconv_sweep.py results_old/shapes_BF16.csv \
  --fconv-source /workspace/ops-nn-fconv-9.1.0 --catlass
```

The sweep adds `catlass_tflops`, `catlass_time_us`, and `catlass_speedup` only
to BF16/FP16 output files when `--catlass` is enabled. FP32 retains its existing
schema. `speedup` remains Native time / Fconv time; `catlass_speedup` is CATLASS
time / Fconv time (equivalently Fconv throughput / CATLASS throughput). Optional
CATLASS columns also contain correctness status, mismatch count/percentage,
match count, maximum absolute error, and L2 error. Numerical failures preserve
all measured timings but mark the sweep case failed and return nonzero.
