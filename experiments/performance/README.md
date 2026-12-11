# OpenBLAS parity work

See [the performance plan](../../performance-plan.md) for findings, priorities,
and release gates. The focused probe is separate from library code. It compares
checked Rust calls against CBLAS and verifies the fixtures with exactly
representable inputs before timing.

## Reproduce on an Apple M4

Start from the repo root with the vendored OpenBLAS submodule built for
`VORTEXM4`. The benchmark also works with an equivalent install if
`OPENBLAS_DYLIB` names its absolute dylib path. Check the reported OpenBLAS
configuration before comparing results. The focused GEMM probe asserts actual
native SME use, so run it on hardware with FP64 SME2 support.

```bash
out="$PWD/target/performance-parity-replay"
mkdir -p "$out/link"
dylib=${OPENBLAS_DYLIB:-"$PWD/vendor/openblas/libopenblas.0.dylib"}
ln -sfn "$dylib" "$out/link/libopenblas.dylib"
export RUSTFLAGS="-L native=$out/link"
export DYLD_LIBRARY_PATH="$out/link"
export CARGO_TARGET_DIR="$out/build"
export CARGO_PROFILE_BENCH_DEBUG=1
export OPENBLAS_NUM_THREADS=1
features=threading,sme2-gemm,sme2-gemv,metal,openblas-bench
cargo bench --locked --no-run --features "$features" --bench parity_probe > "$out/build-probe.log" 2>&1
cargo bench --locked --no-run --features "$features" --bench level2 --bench level3 --bench openblas_level1 --bench metal_gemm --bench threaded_gemm > "$out/build.log" 2>&1
probe=$(sed -n 's|.*Executable benches/parity_probe.rs (\(.*\))|\1|p' "$out/build-probe.log")
"$probe" > "$out/focus-forward.csv"
"$probe" --reverse > "$out/focus-reverse.csv"
```

Each focused sample lasts at least 85 ms, rounded up to a full call or small
batch. There are five samples per backend in each run. Backends alternate order
each round and the second run starts in reverse order. Matrix allocation,
fixture validation and warmup are outside the timed section. Rotating GEMV
buffers reduce reuse of A without explicitly flushing caches. A dot has two
inputs, so a page-strided 4096-element dot references about 8192 distinct
virtual pages, not 4096. Adjacent strides still have similar page footprints,
but spread accesses across different in-page offsets. A stride effect on its
own is not a TLB-miss measurement.

To isolate a case, add one or more `--only` substring filters, such as
`--only dgemv-T-n1024-lda1024-buffers1 --only ,sme2`. For all three stock
suites, launch the executables printed in `build.log` one at a time. Degree of
threading is a limit, not observed worker occupancy. For the large real GEMM
sweep pass `--native-only --large 1 4` and `--native-only --large --reverse 4 1`
to the `threaded_gemm` executable.

For current CPU counter and same-shape Metal measurements, use an Instruments
session that has access to the actual hardware. Run with no other benchmark
processes. The replay trace script writes to the new output directory and
expects that the path used for its dylib's install name is accessible to
Instruments.

```bash
bash experiments/performance/record-m4.sh "$out"
PYTHONDONTWRITEBYTECODE=1 python3 experiments/performance/summarize-m4.py "$out" > "$out/pmu.csv"
python3 experiments/metal/summarize-trace.py gpu "$out/gpu-2048-intervals.xml" --pid "$(cat "$out/gpu-2048-pid.txt")"
```

The script accepts `metal`, `gpu`, `cpu`, or `native` after the output path
to run a subset. Use `gemv-n` to record portable, SME2, and OpenBLAS
non-transposed FP64 GEMV separately. Use a new output path to preserve earlier
traces.

Use separate recording processes for distinct workloads. Inspect the trace
TOC for the actual PMU event order. The existing
[trace summarizer](../metal/summarize-trace.py) groups by process, core type,
and running leaf. Analyze timed-loop stacks, not setup or background threads.
Use counters for attribution and the uninstrumented CSV for latency. The
configuration is Xcode/M4-specific. If an event is unavailable, do not
interpret a missing value as zero. GPU command time and host wait overlap.
The Metal sweep measures synchronous host-resident operations, not
device-resident service throughput.
