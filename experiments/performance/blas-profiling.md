# Cache, TLB, and hotspot profiling on Apple M4

The [Intel oneMKL comparison](blas-comparison.md) measures wall time at CPU
worker caps of 1, 2, 4, and 8. The Instruments replay isolates representative
2000 × 2000 DGEMM and pivoted LU calls for OpenBLAS, Rust without SME, and
Rust with SME at all four caps. The benchmark marks each timed call with an
Instruments signpost. The fixed 100-call Intel example uses one signpost
for its timed batch. Validation, warming, and operand resets run outside
these intervals.

The replay ran on an Apple M4 with 16 KiB pages, 128 KiB P-core and 64 KiB
E-core L1 data caches, and shared L2 caches of 16 MiB on the P cluster and
4 MiB on the E cluster. All captures used the benchmark binary from the
timing sweep and OpenBLAS VORTEXM4 revision
`93a2969ea669278b463ce8c73e501ca804ed9f56` with an eight-worker build.
The requested cap was set for each capture.

## CPU counters at 1, 2, 4, and 8 workers

The 12 CPU captures covered 269 timed calls and yielded 29,856 sampled
counter records. Each backend, fixture, and cap group has 351–5,980
samples. Cache and TLB columns report events per 1,000 retired CPU
instructions. Core percentages report sampled locations. Thread IDs
are distinct over all calls at the requested cap.

### DGEMM

| Backend | Cap | Thread IDs | P-core samples | L1D refills | L1 data TLB misses | L2 data TLB misses | Data walks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenBLAS | 1 | 1 | 100% | 0.000 | 9.696 | 0.086 | 0.086 |
| OpenBLAS | 2 | 1 | 100% | 0.000 | 9.593 | 0.094 | 0.094 |
| OpenBLAS | 4 | 1 | 100% | 0.000 | 9.394 | 0.082 | 0.082 |
| OpenBLAS | 8 | 1 | 100% | 0.000 | 9.609 | 0.079 | 0.080 |
| Rust without SME | 1 | 1 | 100% | 6.057 | 0.643 | 0.004 | 0.004 |
| Rust without SME | 2 | 2 | 100% | 6.044 | 1.086 | 0.004 | 0.004 |
| Rust without SME | 4 | 4 | 97% | 3.131 | 2.101 | 0.009 | 0.009 |
| Rust without SME | 8 | 8 | 52% | 2.782 | 2.935 | 0.014 | 0.014 |
| Rust with SME | 1 | 1 | 95% | 0.000 | 85.039 | 0.291 | 0.291 |
| Rust with SME | 2 | 2 | 64% | 0.001 | 84.144 | 0.643 | 0.644 |
| Rust with SME | 4 | 4 | 55% | 0.001 | 86.066 | 1.127 | 1.129 |
| Rust with SME | 8 | 8 | 54% | 0.001 | 79.958 | 0.937 | 0.940 |

### Pivoted LU

| Backend | Cap | Thread IDs | P-core samples | L1D refills | L1 data TLB misses | L2 data TLB misses | Data walks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenBLAS | 1 | 1 | 100% | 0.991 | 4.187 | 0.038 | 0.039 |
| OpenBLAS | 2 | 1 | 97% | 0.957 | 4.074 | 0.032 | 0.032 |
| OpenBLAS | 4 | 1 | 99% | 0.947 | 4.062 | 0.031 | 0.032 |
| OpenBLAS | 8 | 1 | 100% | 0.949 | 4.117 | 0.023 | 0.023 |
| Rust without SME | 1 | 1 | 100% | 7.683 | 2.319 | 0.008 | 0.008 |
| Rust without SME | 2 | 3 | 100% | 6.425 | 2.442 | 0.014 | 0.014 |
| Rust without SME | 4 | 5 | 96% | 6.867 | 2.525 | 0.016 | 0.016 |
| Rust without SME | 8 | 9 | 65% | 6.563 | 2.290 | 0.021 | 0.022 |
| Rust with SME | 1 | 1 | 100% | 5.204 | 6.070 | 0.020 | 0.020 |
| Rust with SME | 2 | 3 | 81% | 5.538 | 5.561 | 0.052 | 0.052 |
| Rust with SME | 4 | 5 | 85% | 5.617 | 6.775 | 0.118 | 0.120 |
| Rust with SME | 8 | 9 | 82% | 5.355 | 6.204 | 0.081 | 0.083 |

## Hotspots and source paths

- OpenBLAS samples show one running thread for both routines at every
  cap. Its VORTEXM4 level-3 policy bounds the worker count by the number
  of performance clusters, which is one on this M4. Rust's DGEMM
  samples show 1, 2, 4, and 8 distinct IDs at the corresponding caps,
  with efficiency cores accounting for 48% of portable and 46% of SME
  samples at cap 8. Rust LU uses caller-side panel work and worker-side
  updates, so its distinct ID counts include the caller as well as the
  pool threads. [Pinned OpenBLAS thread policy](https://github.com/OpenMathLib/OpenBLAS/blob/93a2969ea669278b463ce8c73e501ca804ed9f56/common_thread.h#L185)
- At cap 8, the Rust SME strided DGEMM leaf accounts for 90.3% of its
  worker samples. The native LU panel accounts for 36.4% of its caller
  samples at cap 8. Instruments resolved leaf frames for 28.8% of that
  capture's worker samples.
- At cap 1, Rust SME DGEMM recorded 97.2% of running samples in
  `blas_sme2_dgemm_strided`. OpenBLAS recorded 88.7% in `s2_k_1_8_0`.
  The OpenBLAS panel model limits depth against a TLB estimate and bounds
  packed GEMM working memory with an 8 MiB cache budget. The Rust strided
  kernel prefetches future right-hand rows and traverses the full-depth
  row stride for this shape. These paths accompany measured L1 data TLB
  rates of 85.039 for Rust SME and 9.696 for OpenBLAS per 1,000 retired
  instructions. [Rust SME kernel](../../backends/sme/gemm_f64.c)
  [Pinned OpenBLAS SME kernel](https://github.com/OpenMathLib/OpenBLAS/blob/93a2969ea669278b463ce8c73e501ca804ed9f56/kernel/arm64/sme2_gemm_impl.h)
  [SME cache blocking research](https://arxiv.org/abs/2512.21473)
- The portable DGEMM leaf `packed_gemm_f64` accounts for 99.7% of
  cap-1 running CPU samples. Its AArch64 path packs and reuses wider
  right-hand panels and can retain the packed left operand. Its L1D
  refill density measures 6.057 per 1,000 instructions at this cap.
  [Rust portable GEMM](../../src/backend/portable/gemm.rs)
- Rust SME pivoted LU records 54.3% of cap-1 running samples in the
  blocked SME GEMM update and 27.2% in the serial factorization panel.
  OpenBLAS spends 54.5% in `s2p_blk_8_1_1` and 21.6% in
  `s2t_blk_8`. Rust packs the pivot panel and combines panel elimination
  with triangular solve and trailing GEMM. OpenBLAS uses SME kernels
  in the trailing update and triangular work.
  [Rust LU panel and update](../../src/lapack/lu.rs)
  [Pinned OpenBLAS LU dispatch](https://github.com/OpenMathLib/OpenBLAS/blob/93a2969ea669278b463ce8c73e501ca804ed9f56/interface/lapack/getrf.c)
- At CPU cap 8, Metal System Trace recorded 56 GPU command buffers for
  56 timed Metal SGEMM calls. Active GPU compute covered 418.541 ms of
  550.310 ms of instrumented call time, or 7.47 ms per call and 76% of
  call time. The host path stages inputs, waits for command completion,
  and copies output from the MPS buffer.
  [Metal GEMM host path](../../backends/metal/gemm.m)

## Record and summarize

Run this on an Apple M4 Mac in a local Xcode session that can attach
Instruments. Use the same LP64 OpenBLAS library as the timing comparison.
A single OpenBLAS build must support the largest requested worker cap.

```sh
openblas=/absolute/path/to/openblas-library-directory
mkdir -p target
build=$(mktemp -d "$PWD/target/blas-profile-build.XXXXXX")
RUSTFLAGS="-L native=$openblas" CARGO_PROFILE_BENCH_DEBUG=1 \
  cargo bench --locked --no-run --bench blas_compare \
  --features openblas-bench,threading,sme2-gemm,metal --message-format=json \
  > "$build/build.jsonl"
benchmark=$(python3 -c 'import json, sys; print(next(
    row["executable"] for row in map(json.loads, sys.stdin)
    if row.get("executable") and row["target"]["name"] == "blas_compare"
))' < "$build/build.jsonl")
caffeinate -i python3 experiments/performance/profile-blas-threads.py \
  "$build/cpu" --benchmark "$benchmark" --openblas-dir "$openblas"
```

The runner captures sequentially and checks that every timed call has a
matching Instruments interval. Repeat `--workers`, `--backend`, or
`--case-id` to select a different set of captures. Keep the host idle while
recording and run throughput comparisons separately. To rebuild CSVs from
existing traces, use `--summarize` with the same worker and backend selection.

To replay Metal SGEMM on the GPU, use Metal System Trace, which records
GPU scheduling and CPU overlap. The default cases for this mode contain
just the 2000 × 2000 SGEMM fixture. [Apple Metal developer workflows](https://developer.apple.com/documentation/xcode/metal-developer-workflows)

```sh
caffeinate -i python3 experiments/performance/profile-blas-threads.py \
  "$build/gpu" --benchmark "$benchmark" --openblas-dir "$openblas" \
  --gpu --workers 8
```

## Interpret the files

- `cpu-counters.csv` reports sampled instructions per active CPU cycle and
  data-cache and TLB events per 1,000 retired CPU instructions. It combines
  caller and worker samples, with separate core-type rows where available.
  Its rates require at least 30 samples carrying the selected counters.
  The calculation trims up to 2 ms from each edge of a call to reduce
  boundary effects at the 1 ms sampling cadence. These rates
  describe event density for sampled processing. SME and NEON execute
  different instruction streams, so read counters alongside sampled stacks
  and the standalone timing comparison. [Apple CPU bottlenecks guide](https://developer.apple.com/documentation/xcode/addressing-cpu-bottlenecks)
- `tids_with_5_running_samples` counts distinct thread IDs with at least
  five running samples over all calls to a fixture. Rust LU can show a
  caller ID in addition to worker IDs from its pool. Sample timestamps can
  cluster within a millisecond, so the count describes distinct observed
  threads and the core share describes sampled locations.
- `cpu-hotspots.csv` ranks running leaf frames for the caller and its
  workers. The percentages are shares within the indicated role.
  [Apple call tree guide](https://developer.apple.com/documentation/xcode/analyzing-cpu-profiles-with-call-tree-views)
- `metal-intervals.csv` groups GPU activity by channel and state, reporting
  the union of each group's observed intervals inside timed calls. CPU PMU
  samples cover CPU events. The GPU timeline measures execution intervals.

Raw Instruments traces, XML exports, and diagnostic timings stay in the
output directory.
