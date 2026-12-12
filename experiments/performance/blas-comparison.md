# Rust BLAS versus OpenBLAS

Run `blas_compare` for four side-by-side measurements from the same
process. Every arm uses a one-worker CPU limit and the same seeded,
row-major operands, coefficients, storage, and output size.

| Arm | Execution path |
| --- | --- |
| `openblas` | The linked OpenBLAS CBLAS library |
| `portable` | The portable Rust APIs, including their CPU SIMD kernels |
| `native` | Rust with the SME workspace for real and complex GEMM and SME2 preference for real GEMV |
| `metal` | The public Metal workspace for FP32 GEMM and the native Rust arm's CPU path for other operations |

The actual route is reported for every timed arm. An SME or Metal
workspace can choose the portable CPU kernel for a particular shape.
The benchmark requires access to an SME-capable device or Metal when the
corresponding arm is selected. On the Apple M4, check that the
OpenBLAS core reported in `run.txt` matches the intended build, such as
`VORTEXM4`.

| Tier | Wall-time target per invocation | Rounds per case | Cases |
| --- | ---: | ---: | ---: |
| `small` | 10 minutes | 5 | 90 |
| `medium` | 30 minutes | 7 | 159 |
| `large` | 60 minutes | 9 | 203 |

Each tier includes the smaller tier's fixtures. Small covers real
AXPY, DOT, and NRM2, real GEMV in both orientations, SYMV and TRSV,
GEMM across FP32, FP64, and both complex precisions, and SYRK, HERK,
and TRSM. GEMM includes squares, examples with each of M, N, and K
short, and the M4 narrow, wide, and both-transposed cases. Medium adds
copy, strided vectors, a GEMV matrix pool, banded GEMV, complex
adjoints, odd and padded matrices, scaled operations, SYMM, TRMM,
and separate reused-B Metal cases. Large adds reverse strides, larger
squares, more rotating matrices, and larger structured cases.

## Run on Apple Silicon

From the repository root, use the vendored OpenBLAS build or an
equivalent tuned 32-bit CBLAS install. Set `OPENBLAS_DYLIB` to select a
different dylib. The vendored build instructions are in the [README](../../README.md#verify-and-benchmark).

```sh
mkdir -p target/blas-compare-link
ln -sfn "${OPENBLAS_DYLIB:-"$PWD/vendor/openblas/libopenblas.0.dylib"}" \
  target/blas-compare-link/libopenblas.dylib
export RUSTFLAGS="-L native=$PWD/target/blas-compare-link"
export DYLD_LIBRARY_PATH="$PWD/target/blas-compare-link"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

cargo bench --locked --bench blas_compare \
  --features openblas-bench,sme2-gemv,sme2-gemm,metal \
  -- --tier small --out target/compare-small
```

Use `--tier medium` or `--tier large` with a new output directory.
Omit `--out` for an automatically named directory under `target`.
On systems without SME or Metal, select `--backend openblas --backend portable`
and use the platform's OpenBLAS linker path. Repeat `--backend` to choose
any combination. A single-backend invocation receives the entire tier's
time budget and still uses OpenBLAS to validate Rust results.

For a short four-arm smoke run, add
`--seconds 20 --rounds 2 --case sgemm-2048x2048x2048 --case dgemv-1024x1024`.
Repeated `--case` filters form a union. Use `--list` to print the selected
case IDs. Repeat a presentation run in fresh processes with distinct
`--seed` values and publish the separate results. Seeds control both
case order and operand generation. Use the same seed when repeating an
exact fixture set in a different process.

## Read the results

- `comparison.csv` gives one row per case with median microseconds and
  actual routing for each of the four arms. Lower latency is better.
- `summary.csv` gives median, minimum, and maximum latency, and the
  median of the within-round OpenBLAS/Rust latency ratios. A ratio
  above 1 favors Rust. The spread describes this run's samples.
  Independent process runs capture additional variation.
- `samples.csv` contains the individual timed rounds and call counts.
  Vector bandwidth uses logical bytes processed, including the reset
  copy on AXPY. Matrix throughput uses nominal arithmetic counts.
- `validation.tsv` records the first numerical mismatch per case and
  arm. An invalid arm has a blank latency in the comparison and gets
  excluded from speedup calculation. The suite continues with valid
  arms and reports the failure count in `run.txt`. Completion and
  numerical validity are separate fields.
- `run.txt` records the revision, toolchain, detected OpenBLAS target,
  requested budget, observed wall time, and completion status.

Timed samples use warmed public calls and wall-clock time. Batches grow
adaptively so the timer is amortized for short calls. The runner shuffles
cases with the run seed and rotates the starting backend within a case.
The budget covers all selected arms, data setup, validation, and output
after compilation. It is approximate because the runner finishes every
selected case and executes at least one call per valid arm per round.
On a very short smoke budget or slow hardware, those calls can exceed the
target.

Cases ending in `-reset` include the same output/RHS copy on each
timed call, including for AXPY and destructive triangular operations.
Scaled matrix cases use `alpha = 0.75` and `beta = -0.25` with the
same initialized output at each sample start. Rotating cases cycle
through a fixed operand pool. Compare them with the corresponding
single-operand case to see the effect of reduced reuse. The label
describes the pool size.

Metal times include staging, submission, completion, and returning
the result to host memory. The initial device probe occurs before the
timed samples. In the `-reuse-b` diagnostic cases, all arms rotate A
and retain B. The Metal arm also records the one-time `prepare_us`
cost separately. For R reuses, add `prepare_us / R` to the displayed
Metal microseconds before comparing with the other arms.

## Profiling

The [Apple M4 profiling guide](blas-profiling.md) replays the same
fixtures in Instruments and matches cache, TLB, CPU hotspot, and Metal
GPU samples to individual cases.

## Methodology references

- Eigen's M4 suite provides a precedent for matched operands, one
  worker, validation before timing, and a square plus rectangular
  workload mix. [Eigen M4 comparison](https://libeigen.gitlab.io/benchmarks/2026-09-apple-m4-blas-lapack-sme/)
- BLIS benchmarks the four standard precisions and structured Level
  3 routines. Netlib includes GEMM shapes with one short dimension.
  [BLIS methodology](https://github.com/flame/blis/blob/master/docs/Performance.md) · [Netlib timing guide](https://netlib.org/lapack/lawn81/node29.html)
- Adaptive batching and independent-process repeats address different
  sources of timing noise. [Google Benchmark timing guide](https://github.com/google/benchmark/blob/main/docs/user_guide.md#timing-and-repetition-control) · [Kalibera and Jones](https://kar.kent.ac.uk/33611/45/p63-kaliber.pdf)
- OpenBLAS documents its runtime thread controls. Apple documents
  command-buffer submission, execution, and completion.
  [OpenBLAS runtime settings](https://www.openmathlib.org/OpenBLAS/docs/runtime_variables/) · [Apple GPU computation guide](https://developer.apple.com/documentation/Metal/performing-calculations-on-a-gpu)
