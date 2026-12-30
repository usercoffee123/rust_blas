# BLAS and LAPACK benchmark suite

Start with a validation pass. An OpenBLAS build with the LP64 ABI, CBLAS and
LAPACKE is required to time or validate the main suite. The command reuses a
compatible cached OpenBLAS or builds the pinned submodule. Listing fixtures
only builds the Rust catalog and does not load OpenBLAS.

    ./scripts/benchmark --suite core --suite workflow --tier smoke --catalog
    ./scripts/benchmark --suite core --suite workflow --tier smoke --validate-only
    ./scripts/benchmark --suite core --tier smoke --provider openblas \
      --provider portable --provider blis --provider faer

## Select a workload and implementation

| Suite | Coverage |
| --- | --- |
| core | BLAS Levels 1–3, dense and structured LAPACK, factorizations and solves, QR, least squares, SVD and spectral jobs |
| dispatch | SME and Metal cutoffs, padded and partial tiles, GEMV orientations and rotation pools, prepared FP32 RHS |
| workflow | Repeated and prepared solves, ndarray view and ownership costs, regression, PCA, fixed-operand products and inference-shaped GEMM |
| intel | The existing oneMKL chart fixtures and the worked 100-call accumulating SGEMM example |

Use the smoke tier for selected anchors, standard for the small working
inventory, extended for larger and more varied workloads, and exhaustive for
the entire catalog in the selected suites. Supply an exact case ID, a
substring, or a file of IDs with --case-id, --case, or --case-file. Filters
search the whole selected tier. The Intel catalog has 21 local cases and
67 with --all-sizes. The legacy invocation ./scripts/benchmark --full
continues to run the 21-case comparison and write the earlier formats.

| Provider | Contract |
| --- | --- |
| openblas | CBLAS and LAPACKE with an explicitly identified LP64 shared image. Set --openblas-dir to choose an existing build. |
| portable | Portable Rust, using caller-visible layouts and scratch behavior. |
| native | The Rust workspace detects Apple SME/SME2 or Linux x86-64 AVX-512F and AVX2/FMA. The actual route identifies portable fallbacks. |
| avx2 | Restricts the Linux x86-64 worker to AVX2/FMA, including on machines with AVX-512. |
| cuda | NVIDIA cuBLAS FP32 GEMM and matching inference and weight reuse workflows. The worker probes the first visible device. Actual routes distinguish `cuda` from CPU fallback. |
| metal | Rust FP32 candidate operations with the actual GPU or CPU route recorded. |
| blis | A separate process loads the pinned BLIS CBLAS build with pthreads, or the image supplied through --blis-lib. Real and complex GEMM and selected CBLAS Level 1–3 routines are eligible. |
| faer | Pinned faer in an isolated Rust worker for supported dense products, in-place Intel factorizations, and repeated solves. Nontrivial GEMM beta uses a timed scale followed by accumulation, and has its own route label. |
| mlx | Full-precision FP32 inference workflows on Apple Silicon. Supply a Python environment with MLX and NumPy through --mlx-python. |

On Linux x86-64, compare runtime dispatch with portable Rust and OpenBLAS using

    ./scripts/benchmark --suite core --tier smoke --provider openblas \
      --provider portable --provider avx2 --provider native

The runner builds a separate worker without the x86 feature for portable
measurements. This isolates Level 1 runtime dispatch as well as GEMM and GEMV.
The plan records both worker hashes and the selected CPU policy.

Provider support and memory-budget exclusions are visible in the plan.
Reference-LAPACK stays available through the repository's differential tests.
Small benchmark fixtures also use independent arithmetic or known solutions
where available. Compare providers on the same precision, fixture, timing
protocol, and output contract.

The real-valued `geev`, `ggev`, `gees`, and `gges` cases with `-complex-output`
exercise the Rust API's complex eigenvalues, vectors, and triangular Schur
forms. Their OpenBLAS comparison uses the matching-width complex LAPACKE
routine on a real matrix promoted to complex outside the timer. Keep these
cases distinct from benchmarks of the real LAPACKE routines.

    ./scripts/benchmark --suite workflow --tier smoke --case workflow-solve \
      --provider openblas --provider faer --baseline faer
    ./scripts/benchmark --suite dispatch --tier extended --case sgemm \
      --provider openblas --provider native --provider metal --plan
    ./scripts/benchmark --suite workflow --tier smoke \
      --case-id workflow-inference-sgemm-16x512x512-reuse8 \
      --provider openblas --provider metal --provider mlx --mlx-python .venv/bin/python

For CUDA comparisons the runner loads cuBLAS dynamically and uses the
same host-visible outputs as the CPU providers. The timed calls include
transfers and synchronization. Reuse-only cases record preparation
separately. Check the actual route column for small jobs.

    ./scripts/benchmark --suite core --suite workflow --tier exhaustive \
      --provider openblas --provider portable --provider cuda \
      --case-id L3-sgemm-1024x1024x1024-nn \
      --case-id workflow-inference-sgemm-16x512x512-reuse8

## Freeze and reproduce a comparison

Use --plan to save the catalog, provider support and exclusions, binary and
script hashes, sample settings, and declared timed floor before measurement. The
plan budgets the logical operands, layout copies, reset buffers, validation
outputs, and an allowance for scratch and staging. --max-memory-mib sets the
per-worker preflight cap. Large Intel fixtures remain selectable by ID with
--all-sizes. They may require more than 80 GB of RAM.

    ./scripts/benchmark --suite core --tier standard --case-file selected.txt \
      --provider openblas --provider portable --provider blis --provider faer \
      --threads 1 --sample-ms 100 --rounds 3 --repeats 6 --out target/comparison

Independent blocks rotate the provider order and run small shards of nearby
cases in separate processes. --resume with the original settings and output
directory reuses completed workers after verifying the saved plan and raw
timing evidence. Use the same flag to start measurement from a saved plan.
In addition to --threads N, --thread-sweep writes separate matched plans and
reports at 1, 2, 4, and 8 workers. Broad threaded kernel comparisons use
eligible real GEMM. Intel threaded comparisons also include the LAPACK
workspace path. The worker limit is a cap.

The threaded portable, native and AVX2 workers use OpenBLAS to validate
large products before timing Rust. Those processes default to
`OPENBLAS_THREAD_TIMEOUT=4` so idle OpenBLAS threads release CPU time
promptly on builds that support the setting. The timed OpenBLAS worker
keeps its normal policy. An explicit environment value takes precedence
in every process. In `plan.json`, the field
`providers_provenance.openblas.thread_timeout_by_provider` records each
worker's setting. A null value means the environment variable was unset.

Routine timing prepares fixtures and restores destructive inputs outside
the timer. Small calls share a timer. --timing include-reset charges the
reset in supported broad cases. Workflow timing includes the work described
by the fixture, such as allocation and layout copies. Prepared solve fixtures
record factorization separately. Packed SME and Metal fixtures record their
one-time packing or staging when the selected backend provides it. The Metal and MLX
host-to-host workflows time synchronization and materialized outputs.
Instrument allocation or GPU command activity in a separate profiling run.

## Read the output

The run directory contains plan.json, catalog.tsv, per-process raw rounds and
validation, observations.csv, and report/. Case results show latency, throughput
where defined, separately measured preparation,
same-block speedup, and exact median intervals where enough paired blocks
are available. Route and coverage tables expose CPU fallbacks, unsupported
pairs, and validation failures. Family profiles use matched comparisons.
One block or a short timing floor is a smoke measurement. Freeze a small
claim panel and pick its repetitions using an independent pilot before
publishing comparative results.

The optional Benchmark comparisons GitHub workflow targets runners labeled
blas-benchmark-m4 and blas-benchmark-x86. Those hosts need Rust, Python,
Clang, GNU Fortran, and make, or compatible prebuilt libraries. Enable the
Intel or M4 MLX panel in the workflow inputs. Set the repository variable
BENCHMARK_MLX_PYTHON if MLX uses a separate Python environment on the M4
runner. The regular CI workflow validates small numerical fixtures and
report construction.

## Rank losses against OpenBLAS

Use an OpenBLAS baseline and include the native provider. After each run,
rank the cases by extra time per call and by relative slowdown separately.

    python3 experiments/performance/rank-benchmark-losses.py target/comparison --top 10

The report counts only complete paired comparisons across all blocks. It
lists invalid cases separately and counts native wins both at parity and
above a 1.05× speedup. Keep single-thread and multithread results separate.
