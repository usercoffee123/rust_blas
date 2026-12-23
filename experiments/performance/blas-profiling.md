# Cache, TLB, and hotspot profiling on Apple M4

This document records an earlier measurement suite and its original commands.
The [Intel oneMKL workload comparison](blas-comparison.md) is the current benchmark.

The profiling run reuses the benchmark's fixture definitions, seed,
one-worker limit, and four public backend paths. The historical capture
covered 203 Large BLAS fixtures. CPU Counters replays the exact BLAS case
IDs from the chosen baseline in each backend. A separate Metal System
Trace records the FP32 fixtures that used the GPU in that baseline.

The benchmark validates and warms operands before emitting a named
signpost. Each signposted interval covers only repeated public calls
and the fixture's timed reset copy, if present. A short replay runs all
fixtures serially, one backend at a time. This keeps profiler overhead and
hardware counters separate from the original uninstrumented latencies.

## Record and summarize

From the repository root, build the same tuned OpenBLAS dylib described
in [the timing guide](blas-comparison.md). Choose a new output directory
and provide the directory containing the original Small, Medium, and
Large results.

```sh
out="$PWD/target/blas-m4-profile"
baseline="$PWD/target/blas-compare-full.uqtefnZG"
mkdir -p "$out/link"
ln -sfn "${OPENBLAS_DYLIB:-"$PWD/vendor/openblas/libopenblas.0.dylib"}" \
  "$out/link/libopenblas.dylib"
clang -O2 -dynamiclib experiments/performance/blas-profile-markers.c \
  -o "$out/markers.dylib"
RUSTFLAGS="-L native=$out/link" CARGO_PROFILE_BENCH_DEBUG=2 \
  cargo bench --locked --no-run --bench blas_compare \
  --features openblas-bench,sme2-gemv,sme2-gemm,metal --message-format=json \
  > "$out/build.jsonl"
export DYLD_LIBRARY_PATH="$out/link"
python3 experiments/performance/run-blas-profiles.py "$out" \
  --baseline "$baseline/large/comparison.csv" --ms 350
python3 experiments/performance/summarize-blas-profiles.py "$out" \
  --baseline "$baseline"
```

Run this in a local macOS session that can attach Instruments and use the
Metal device. Keep the machine idle and record the backends sequentially.
Use repeated `--capture` flags to restrict either script to selected
backends or to `metal-gpu`. The runner verifies each phase appears in the
replay, and the summarizer verifies its start and end markers. For a
longer diagnostic capture of one case, run the benchmark with one
`--backend`, an appropriately specific `--case`, and a larger
`--profile-ms` under Instruments. Set `BLAS_PROFILE_MARKERS` to the
built dylib and `BLAS_PROFILE_START_DELAY_MS` when attaching after
process launch.

## Interpret the files

- `cpu-counters.csv` uses main-thread running CPU samples from the
  signposted intervals. It includes an all-core row and separate P-core
  or E-core rows where samples exist. It reports sampled cycles,
  instructions, L1 data-cache refills and load misses, L1 data TLB
  misses, L2 data TLB misses, and data page-table walks. Per-call
  estimates normalize the observed counts by the call count and
  sampled interval fraction. Per-thousand-instruction rates describe
  event density. Treat the results as sampled estimates, and compare
  the same core type when residency differs. A row with fewer than
  30 counter samples has its rate fields blank. SME and NEON event
  behavior can differ, so use timing and hotspot evidence alongside
  cache-counter comparisons.
- `hotspots.csv` contains sampled CPU stack frames grouped by backend,
  fixture, main or worker thread, and thread state. A leaf entry measures
  time in that frame. Inclusive entries also count time spent in
  callees and may overlap. Blocked stacks help identify GPU waits, while
  running stacks show CPU staging and compute. The tables keep up to
  12 entries per group.
- `metal-intervals.csv` contains process-scoped GPU intervals matched
  to the Metal workload signposts. It describes GPU scheduling and
  active execution. The cache and TLB counters in this replay come
  from the CPU. GPU-active time and host wall time can overlap.
- A case with an existing numerical failure can still have a diagnostic
  profile. Its phase and counter rows carry `validation=invalid`.
  Use the original timing results for speedup claims and read profile
  estimates to explain them.

Raw `.trace` bundles, XML exports, phase timestamps, and Instruments
logs stay in the output directory. The original latencies and comparison
tables remain in the full timing run.
