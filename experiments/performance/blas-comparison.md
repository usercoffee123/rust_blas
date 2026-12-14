# Rust BLAS and LAPACK versus OpenBLAS

The [presentation benchmark design](openblas-benchmark-design.md) gives the
literature-backed workload matrix, timing protocol, and reporting plan.

Run `blas_compare` for four side-by-side measurements from the same
process. The standard run uses one CPU worker per arm and the same
seeded operands, coefficients, storage, and output size.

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

| Tier | BLAS cases | LAPACK cases | Workflow cases | BLAS budget | LAPACK and workflow budget | Total target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `small` | 196 | 61 | 14 | 10 min | 2 min | 12 min |
| `medium` | 392 | 160 | 32 | 30 min | 6 min | 36 min |
| `large` | 479 | 259 | 49 | 60 min | 12 min | 72 min |

Each tier includes the smaller tier's fixtures. The BLAS inventory
includes call-latency anchors, cache and stride sweeps, square and
rectangular GEMM, structured operations, and batches of independent
small products. The LAPACK phase measures factorizations, solve reuse,
complete drivers, and values-only and vector-producing spectral jobs.
The last phase measures solve, regression, PCA, and inference workflows.
The `LAPACK-` and `workflow-` prefixes select the latter two phases.
When both phases are selected, LAPACK receives four-fifths of their
shared budget. Worker scaling is a separate GEMM invocation.

The OpenBLAS LAPACK arm uses LAPACKE from the same shared library as
CBLAS. Rust's portable arm forces portable QR updates. The native arm
enables SME where the public Rust LAPACK routine can use it. The Metal
arm runs that same CPU path for LAPACK. `portable+sme` means at least
one QR update used SME. Other LAPACK cases report `portable`.

## Run on Apple Silicon

From the repository root, use the vendored OpenBLAS build or an
equivalent tuned shared library with the 32-bit CBLAS and LAPACKE ABI.
The LAPACK build requires a Fortran compiler. The example builds the
pinned source in `target`, leaving an existing BLAS-only build available
for historical comparisons. To use another build, point both linker
paths to its shared library directory.

```sh
mkdir -p target/blas-compare-lapack-threaded
git -C vendor/openblas archive HEAD | tar -xf - -C target/blas-compare-lapack-threaded
make -C target/blas-compare-lapack-threaded -j8 TARGET=VORTEXM4 USE_THREAD=1 NUM_THREADS=4
export RUSTFLAGS="-L native=$PWD/target/blas-compare-lapack-threaded"
export DYLD_LIBRARY_PATH="$PWD/target/blas-compare-lapack-threaded"
export OPENBLAS_BUILD_FLAGS="TARGET=VORTEXM4 USE_THREAD=1 NUM_THREADS=4"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

cargo bench --locked --bench blas_compare \
  --features openblas-bench,sme2-gemv,sme2-gemm,metal,threading \
  -- --tier small --out target/compare-small
```

Use `--tier medium` or `--tier large` with a new output directory.
Omit `--out` for an automatically named directory under `target`.
On systems without SME or Metal, select `--backend openblas --backend portable`
and use the platform's OpenBLAS linker path. Repeat `--backend` to choose
any combination. A single-backend invocation receives the entire tier's
time budget and still uses OpenBLAS to validate Rust results. Pass
`--blas-only` for the 10-, 30-, or 60-minute BLAS phase or to use a
BLAS-only OpenBLAS build.

For a short four-arm smoke run, add
`--seconds 20 --rounds 2 --case sgemm-512x512x512 --case LAPACK-dgesv --case workflow-inference-sgemm-1x512x512-reuse1`.
Repeated `--case` filters form a union. Use `--list` to print the selected
case IDs. `--case-id` matches an exact ID and `--case-file` reads exact
IDs from a newline-delimited list such as the emitted `cases.txt`.
`--seconds` overrides the total budget and splits it in proportion to
the selected phases. Repeat presentation cells in fresh processes with
the same fixture `--seed` and different `--order-seed` values.

For an instruction-set control on Apple Silicon, build the pinned OpenBLAS
source for the NEON-only NEOVERSEN1 target in a separate directory. Keep
the tuned VORTEXM4 results as the primary comparison. Set the library path
before running a BLAS-only comparison with one worker and verify that
`run.txt` reports `openblas_core=NEOVERSEN1` and the expected library hash.

```sh
mkdir -p target
neon_dir=$(mktemp -d "$PWD/target/compare-neon.XXXXXX")
git -C vendor/openblas archive HEAD | tar -xf - -C "$neon_dir"
make -C "$neon_dir" -j 4 TARGET=NEOVERSEN1 NO_SME=1 NO_SVE=1 \
  NO_LAPACK=1 NOFORTRAN=1 USE_THREAD=1 NUM_THREADS=4

RUSTFLAGS="-L native=$neon_dir" DYLD_LIBRARY_PATH="$neon_dir" \
  OPENBLAS_BUILD_FLAGS="TARGET=NEOVERSEN1 NO_SME=1 NO_SVE=1 NO_LAPACK=1 NOFORTRAN=1 USE_THREAD=1 NUM_THREADS=4" \
  cargo bench --locked --bench blas_compare \
    --features openblas-bench,sme2-gemv,sme2-gemm,metal,threading \
    -- --tier medium --blas-only --backend openblas --backend portable \
       --out target/compare-neon-medium
```

For a matched CPU scaling sweep, use the thread-enabled build above and
run the following with one, two, and four workers. `--scaling` uses a
common set of large FP32 and FP64 GEMM cases and selects the CPU arms.
The limit is checked against the OpenBLAS runtime. Each backend can use
fewer workers on a shape according to its dispatch policy.

```sh
for workers in 1 2 4; do
  cargo bench --locked --bench blas_compare \
    --features openblas-bench,sme2-gemv,sme2-gemm,metal,threading \
    -- --tier large --scaling --threads "$workers" --seconds 30 \
       --out "target/compare-scaling-$workers"
done
```

## Measure the memory-bandwidth control

Use the official STREAM C source and arrays larger than the shared cache.
The commands below use three 128 MiB arrays and report the standard
Copy, Scale, Add, and Triad results. Keep this control separate from the
BLAS timings. [STREAM reference and run rules](https://www.cs.virginia.edu/stream/ref.html)

```sh
mkdir -p target/openblas-presentation-stream
curl -fsSL https://www.cs.virginia.edu/stream/FTP/Code/stream.c \
  -o target/openblas-presentation-stream/stream.c
shasum -a 256 target/openblas-presentation-stream/stream.c
xcrun clang -O3 -mcpu=apple-m4 -DSTREAM_ARRAY_SIZE=16777216 -DNTIMES=20 \
  target/openblas-presentation-stream/stream.c \
  -o target/openblas-presentation-stream/stream
target/openblas-presentation-stream/stream
```

## Read the results

- `comparison.csv` gives one row per case with median microseconds and
  actual routing for each of the four arms. Lower latency is better.
- `summary.csv` gives median, minimum, and maximum latency, and the
  median of the within-round OpenBLAS/Rust latency ratios. A ratio
  above 1 favors Rust. The spread describes this run's samples.
  Independent process runs capture additional variation.
- `samples.csv` contains each round's timed and wall seconds and call
  count. Vector bandwidth uses logical kernel bytes. Matrix throughput
  uses nominal arithmetic counts. An independent small-matrix batch can
  also report problems per second.
- `validation.tsv` records the first numerical mismatch per case and
  arm. An invalid arm has a blank latency in the comparison and gets
  excluded from speedup calculation. The suite continues with valid
  arms and reports the failure count in `run.txt`. Completion and
  numerical validity are separate fields.
- `run.txt` records the revision, toolchain, detected OpenBLAS target and
  binary hashes, timing scope, worker limit, load and thermal snapshots,
  requested and observed wall times by phase, and completion status.
  `cases.txt` records the fixture IDs in execution order.

Summarize fresh-process repeats or the scaling sweep with the same
analysis command. The output contains per-case paired ratios, run-to-run
spread, CPU scaling, and performance profiles that retain failed cases.
The reporter groups by tier, timing scope, and worker count and checks
the build and seed metadata before combining results.

```sh
python3 experiments/performance/report-blas-comparison.py \
  --out target/compare-scaling-report target/compare-scaling-{1,2,4}
```

Timed samples use warmed public calls and wall-clock time. Batches grow
adaptively so the timer is amortized for short calls. The runner shuffles
cases using the order seed and rotates the starting backend within a case.
The budget covers all selected arms, data setup, validation, and output
after compilation. It is approximate because the runner finishes every
selected case and executes at least one call per valid arm per round.
On a very short smoke budget or slow hardware, those calls can exceed the
target. Sample caps are 5, 7, and 9 rounds across the three tiers and at
most five for workflows. A slow case stops between complete backend
rounds when it reaches its time share. `--rounds` requests an exact count
for each case.

Cases ending in `-reset` restore the same output or RHS before each
call. The default `--timing routine` restores before starting the
timer, using a bounded destination pool for short BLAS calls.
`--timing include-reset` includes those copies. Both modes charge
allocations inside the public routine. Workflow rows always time
end-to-end. The CSVs record the measurement scope and CPU worker limit.
Scaled matrix cases use `alpha = 0.75` and `beta = -0.25` with the
same initialized output at each sample start. Rotating cases cycle
through a fixed operand pool. Compare them with the corresponding
single-operand case to see the effect of reduced reuse. The label
describes the pool size.

LAPACK compares the same mathematical inputs in the layouts each API
uses. Layout conversion and setup of reused LU factors happen before
timing. The Rust or LAPACKE routine's internal workspace allocations are
timed. LAPACKE's input NaN scan is disabled for the seeded finite
fixtures. LAPACK reports latency. Validation checks known solutions,
effective ranks, eigenvalue or singular-value agreement, and residuals
for the symmetric, Hermitian, and thin-SVD vector cases.

Metal times include staging, submission, completion, and returning
the result to host memory. The initial device probe occurs before the
timed samples. In the `-reuse-b` diagnostic cases, all arms rotate A
and retain B. The Metal arm also records the one-time `prepare_us`
cost separately. For R reuses, add `prepare_us / R` to the displayed
Metal microseconds before comparing with the other arms.

## Profiling

The [Apple M4 profiling guide](blas-profiling.md) replays the same
BLAS fixtures in Instruments and matches cache, TLB, CPU hotspot, and
Metal GPU samples to individual cases. `--profile-ms` selects BLAS only.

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
