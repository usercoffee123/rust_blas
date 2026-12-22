# Rust BLAS and LAPACK versus OpenBLAS

The large suite maps performance across 972 cases. Use it to see how results
change with size, precision, storage, and dispatch. Use the separately defined
35-case panel for comparisons you intend to quote. Each process uses matching
seeded inputs and rotates backend order. [Workload design](openblas-benchmark-design.md)

## Run the comparison

From the repository root, point the runner at a tuned 32-bit-integer OpenBLAS
shared library with LAPACKE. For Apple M4 use the VORTEXM4 build shown below.

```sh
python3 experiments/performance/run-blas-comparison.py \
  --openblas-dir target/blas-compare-lapack-threaded \
  --mode all --tier large --out target/openblas-comparison
```

`--mode all` builds with `sme2-gemm,sme2-gemv,metal`, then measures portable
Rust, SME-enabled Rust, and the public Metal policy alongside OpenBLAS.
`--mode portable` builds with only `openblas-bench`, keeping the SME and
Metal crates out of the build. `--mode native` enables SME without Metal,
and `--mode metal` enables Metal without SME. Portable Rust still uses the
SIMD that its Rust kernels support. The application-facing Rust APIs remain
the same when native acceleration is enabled.

The large tier targets about 72 minutes **per process**, or about 9 hours
36 minutes with eight repeats. Add `--plan` to build, freeze, and list the cases without
timing. Reuse its output directory with the same options and `--resume` to
start the plan or continue an interrupted run. Versioned results include the
benchmark and OpenBLAS library hashes. The runner checks that the loaded
OpenBLAS library matches the requested one. CPU headline runs use one worker
per backend. [OpenBLAS runtime controls](https://www.openmathlib.org/OpenBLAS/docs/runtime_variables/)

For a short pilot across all five suites, run one process with selected cases.

```sh
python3 experiments/performance/run-blas-comparison.py \
  --openblas-dir target/blas-compare-lapack-threaded \
  --mode all --tier large --seconds 20 --repeats 1 \
  --case-id L1-sdot-4096-inc1 --case-id L2-dgemv-512x512-n \
  --case-id L3-sgemm-2048x2048x2048-nn --case-id LAPACK-dpotrf-128x128-cond2 \
  --case-id workflow-inference-sgemm-1x512x512-reuse1 \
  --out target/openblas-pilot
```

Use `--validate-only` in place of a timing run to check correctness and
inspect `validation.tsv`. `--suite` accepts `blas1`, `blas2`, `blas3`,
`lapack`, or `workflows` and can be repeated. Use `--timing include-reset`
for a separate run that charges caller resets. Use `--scaling --threads 2`
or `--scaling --threads 4` with `--mode native` for a separate matched GEMM
worker sweep. Collect the one-worker scaling control with `--scaling` as well.

## Confirm the results you intend to publish

Use the [35-case panel](blas-claim-cases.txt) as a fixed set of validation
targets. It covers call overhead, cache-resident and streaming work, complex
BLAS, dense and compact matrix-vector operations, a Metal crossover and reused
weights, paired LAPACK stages, and complete workflows. Fix the case list, build,
fixture seed, and practical margin before opening the timing results. If the
survey suggests another claim, freeze those case IDs and confirm them in fresh
processes with a separate output directory.

```sh
python3 experiments/performance/run-blas-comparison.py \
  --openblas-dir target/blas-compare-lapack-threaded \
  --mode all --tier large \
  --case-file experiments/performance/blas-claim-cases.txt \
  --sample-ms 200 --rounds 5 --repeats 16 \
  --order-start 20261222 --out target/openblas-confirmation
```

Each valid backend gets at least 200 ms of measured work in each of five
rounds per case. The nominal total is 37 minutes of measured work across 16
processes when all four arms validate. Setup, copies excluded from the timing
scope, validation, and overshoot add wall time. A fixed sample duration
follows the precedent of Eigen’s M4 study. The separate processes sample
run-to-run variation. [Eigen M4 methodology](https://libeigen.gitlab.io/benchmarks/2026-09-apple-m4-blas-lapack-sme/) · [Kalibera and Jones](https://kar.kent.ac.uk/33611/45/p63-kaliber.pdf)

For a publication run, keep the host on AC power, record its power mode, close
unrelated work, and collect all compared arms on the same host and software
build. Record the worker limit, any Linux affinity or governor settings, and
whether the host shares resources. On macOS the samples are unpinned, and the
load and thermal snapshots are context rather than evidence of core placement.
Use a predeclared criterion for discarding a process, such as an observed
thermal warning or an unrelated workload active during the run. Keep the
discarded result directories and record the reasons. Apply the same rule
before looking at Rust/OpenBLAS ratios. [Eigen M4 conditions](https://libeigen.gitlab.io/benchmarks/2026-09-apple-m4-blas-lapack-sme/) · [BLIS small-GEMM conditions](https://github.com/flame/blis/blob/master/docs/PerformanceSmall.md)

## Read wins and losses

Start with `report/routine-screen.csv` for exploratory counts by typed routine,
`report/report.md` and `report/routine-summary.csv` for confirmed counts, and
`report/wins-losses.csv` for individual fixtures. Speedup is OpenBLAS
latency divided by Rust latency. `verdict` is a per-case screen. It compares
an exact, at-least-95% interval for the median paired process ratio with the
practical margin, which is 0.95–1.05 by default. Fewer than six paired
processes yield pilot results. Use `familywise_verdict` for claims across a
panel. It requires fixed-duration audited samples and applies Holm correction
across the faster, slower, and within-margin tests for every case and Rust arm
in the report. Invalid and mixed-route comparisons stay visible. An
inconclusive result does not establish equivalence. Set the margin with
`--margin-percent` before running. The statistical interpretation assumes
independent, comparable process runs. [Exact sign inference](https://www.stat.umn.edu/geyer/3011/examp/tests.html) · [Holm correction](https://stat.ethz.ch/R-manual/R-devel/RHOME/library/stats/html/p.adjust.html)

Filter for `metal-gpu` when making a GPU claim and for `sme-cpu` when making
an SME claim. Both policies can fall back to a CPU route. Host-to-host Metal
timings charge staging, submission, GPU completion and copying the result
back. For prepared-B cases, the headline row is steady-state and the one-time
preparation is in `observations.csv`. For R calls, compare total latency as
preparation plus R times steady-state latency, or use the end-to-end inference
workflow. [Metal command completion](https://developer.apple.com/documentation/metal/mtlcommandbuffer/waituntilcompleted)

The large tier covers the following workload set. Case IDs and counts are
recorded in `cases.txt` and `run.txt`.

| Suite | Coverage |
| --- | --- |
| BLAS 1 | All four scalar types for AXPY, copy, swap, scaling, norms, absolute sum, index of max and real-coefficient rotations. Real DOT and complex DOTC/DOTU. Short calls, cache-sized and streaming vectors, and supported nonunit and reversed increments. |
| BLAS 2 | All four types for GEMV and GBMV, including transpose, complex conjugate transpose, padded and signed-stride GEMV, and rectangular bands. Representative symmetric, Hermitian and triangular cases cover dense, packed and band layouts, with lower-triangle and unit-diagonal controls. Rank-one updates cover DGER and ZGERC. |
| BLAS 3 | GEMM and SYRK in all four types, plus representative SYR2K, HERK, HER2K, SYMM, HEMM, TRMM and TRSM. Square and rectangular shapes, transpose, odd dimensions, scaled and accumulating products, batched small matrices, Metal crossover sizes, and matched raw/prepared-B shapes. |
| LAPACK | Factorization, factored solves and one-shot drivers for LU and Cholesky, QR and rank-aware least squares, SVD, eigen and Schur jobs, and banded, tridiagonal and expert solves. Includes complex LU and Cholesky anchors, multiple RHS sizes, pivot and conditioning controls, and eigen/singular values with and without vectors. |
| Workflows | Repeated solves, regression, PCA and inference-shaped GEMM with fixed operation chains and end-to-end latency. |

These are representative sweeps across the supported families. Mixed-precision
dot, rotation generation and modified rotations are available in the separate
`openblas_level1` target. Packed symmetric and Hermitian rank updates and
every precision and option combination for structured BLAS and LAPACK are
outside the paired matrix. The separate `ndarray_workflow -- --compare`
diagnostic checks row- and column-major application layouts. Default LAPACK
routine rows compare the low-level Rust entry points with column-major LAPACKE
and prepare layouts before timing. Some LAPACKE routines take reusable `_work`
buffers, while others allocate inside the API. `-vs-` cases compare alternate
drivers and enter a separate report group. [Netlib BLAS routine reference](https://netlib.org/lapack/lug/node145.html) · [LAPACKE reference](https://www.netlib.org/lapack/lapacke.html)

## Invoke the benchmark directly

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
| `small` | 232 | 65 | 14 | 10 min | 2 min | 12 min |
| `medium` | 484 | 173 | 32 | 30 min | 6 min | 36 min |
| `large` | 647 | 276 | 49 | 60 min | 12 min | 72 min |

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
- `report/sample-evidence.csv` records the shortest timed sample and lowest
  call count for each case, process, and backend. The reporter checks sample
  durations, round pairing, routes, and raw-to-summary consistency before
  producing verdicts.
- `validation.tsv` records the first numerical mismatch per case and
  arm. Norms use an independent scalar FP64 reference on the seeded finite
  inputs, including for OpenBLAS. An invalid arm has a blank latency in the comparison and gets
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
for each case. `--sample-ms` replaces the adaptive wall-time budget with a
minimum measured duration per arm and round. Its reported duration estimate
counts measured work, and wall time includes setup and validation as well.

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

## How this compares with published suites

| Published comparison | Practice adopted here |
| --- | --- |
| Eigen's Apple M4 SME and NEON reports | Match operands, validate before timing, separate instruction-set studies, and show run-to-run variation and shape or cache boundaries. For this suite, every ratio pairs arms on the same host in the same process. Eigen's published M4 ratios include library runs from different sessions and software builds. [SME study](https://libeigen.gitlab.io/benchmarks/2026-09-apple-m4-blas-lapack-sme/) · [NEON study](https://libeigen.gitlab.io/benchmarks/2026-09-apple-m4-blas-lapack-neon/) |
| BLIS large and small matrix reports | Separate precision, shape, and thread count. Include small latency and skinny matrices alongside square throughput, and disclose worker and affinity policies. [Large matrices](https://github.com/flame/blis/blob/master/docs/Performance.md) · [Small matrices](https://github.com/flame/blis/blob/master/docs/PerformanceSmall.md) |
| OpenBLAS's continuous comparison | Keep a fixed inventory and identified versions for repeatable comparisons. Use the short tier or a frozen subset for regression tracking and use the broad suite to map size-dependent behavior. [OpenBLAS continuous suite](https://github.com/OpenMathLib/OpenBLAS/tree/develop/benchmark/pybench) · [Release comparison](https://github.com/OpenMathLib/BLAS-Benchmarks) |
| Netlib LAPACK timing and HPL | Report absolute LAPACK latency for the same mathematical job. SVD and eigensolver work depends on the input and algorithm, so nominal FLOP rates alone are an insufficient comparison. A single-host solve workflow has its own label. [LAPACK timing](https://netlib.org/lapack/lug/node71.html) · [HPL scope](https://netlib.org/benchmark/hpl/) |

For the release report, put absolute latency and speedup by shape beside each
other. Show short BLAS 1/2 calls in nanoseconds and streaming bandwidth against
working-set size. Use GFLOP/s for GEMM alongside latency, and use latency for
LAPACK drivers and application workflows. Include an appendix with the raw
samples, plan, failed cases, CPU/GPU routes, and the OpenBLAS build. Keep a
single arithmetic average across the inventory out of the headline. The
inventory contains intentionally uneven sweeps near dispatch thresholds.
Ratios describe the stated host, binaries, workload, and timing scope.

For tiny calls, public API latency includes the cost of crossing into the
OpenBLAS shared library. Describe those rows as call latency. Use the longer
vectors and larger matrices to compare throughput after that fixed cost is
amortized. [Eigen call-overhead discussion](https://libeigen.gitlab.io/benchmarks/2026-09-apple-m4-blas-lapack-sme/)
