# Optional CATLASS Conv3D comparison

`test_aclnn_fconv --catlass` runs Native and Fconv as before, then benchmarks
CATLASS for BF16/FP16. FP32 prints `CATLASS FP32 is not available.` and keeps
the Native/Fconv results. CATLASS correctness is not checked.

Build the optional plugin separately in a CANN environment with the ASC compiler:

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
cmake -S conv/fconv/benchmark/catlass -B build/catlass \
  -DCATLASS_ROOT=/workspace/catlass -DCMAKE_BUILD_TYPE=Release
cmake --build build/catlass -j
export FCONV_CATLASS_LIBRARY="$PWD/build/catlass/libfconv_catlass.so"
```

Rebuild `test_aclnn_fconv` using the usual example build. CATLASS is loaded at
runtime only when requested; ordinary runs do not need the plugin. Manual host
link commands should include `-ldl`.

```bash
./build/test_aclnn_fconv \
  1,32,3,3,18 16,32,3,3,3 1,16,1,1,16 bf16 --bias --catlass
./build/test_aclnn_fconv \
  1,32,3,3,18 16,32,3,3,3 1,16,1,1,16 fp16 --no-bias --catlass
```

The adapter uses the fixed default tiles from CATLASS `24_conv_bias` / its shared
library, targeting Atlas A2/A3 (`dav-2201`). It does not autotune. The CATLASS
checkout is unchanged: configuration generates two build-local headers to make
bias optional. Without bias, it omits bias loads and uses accumulator
initialization instead of bias initialization. With bias it uses the same values
as Fconv/Native (FP32 bias for BF16, FP16 bias for FP16).

CATLASS event time includes device input/weight packing into its blocked layouts,
the convolution kernel, and output unpacking to NCDHW. Packing is repeated on
every invocation, including weights; this measures an uncached invocation.
Allocation, workspace preparation, bias upload, and two warm-up calls are outside
the final measured call, matching the existing benchmark's timing approach.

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
time / Fconv time (equivalently Fconv throughput / CATLASS throughput).
