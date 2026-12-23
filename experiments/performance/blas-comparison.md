# Intel oneMKL BLAS and LAPACK workloads

Run the repository's `blas_compare` benchmark to compare OpenBLAS with
portable Rust, SME-enabled Rust, or Rust with Metal on the same inputs.

| Published workload | Matrix orders |
| --- | --- |
| SGEMM and DGEMM, square NN multiplication | 2,000, 4,000, 6,000, 8,000, 10,000, 20,000, 30,000, 40,000, 50,000 |
| DGETRF, DPOTRF, DGEQRF, square factorizations | 2,000 through 30,000 in steps of 2,000, plus 40,000 |
| SGEMM timing example, NN and α = β = 1 | M = N = 2,048, K = 4,096 |

The LAPACK order-16,000 cases use a leading dimension of 16,008. All
other chart cases use the matrix order. The full local sweep includes the
20 square cases through order 8,000 and the rectangular SGEMM. Use
`--all-sizes` for all 67 cases. At order 50,000, the FP64 GEMM inputs
and validation buffers alone can take about 80 GB before workspace.
Use `--case-id` to select individual large cases.

The source charts are Intel's oneMKL 2026.2 results on Xeon, with one
concurrent problem per sub-NUMA cluster. This harness runs one problem at
a time. It supplies seeded inputs for the chart cases, which do not publish
operand values, and uses α = 1 and β = 0 for the chart GEMMs. The rectangular
SGEMM uses the article's logical A and B values, zero initial C, one
warmup call, and 100 timed calls accumulating into C. Intel's downloadable
HPC suite packages LINPACK and HPCG workloads. The cases here come from
Intel's separate routine charts and SGEMM article. [GEMM chart](https://intelcorp.scene7.com/is/image/intelcorp/onemkl-2026-2-sdgemm-gen-over-gen:1920-1080) · [LAPACK chart](https://intelcorp.scene7.com/is/image/intelcorp/onemkl-2026-2-lapack-gen-over-gen:1920-1080) · [SGEMM timing article](https://www.intel.com/content/www/us/en/developer/articles/technical/a-simple-example-to-measure-the-performance-of-an-intel-mkl-function.html)

## Run

Run from the repository root on macOS or Linux with Python 3 and Rust
installed. The default command measures one 2,000-square case for each
of SGEMM, DGEMM, LU, Cholesky, and QR.

```sh
./scripts/benchmark
./scripts/benchmark --full
./scripts/benchmark --case dgemm --mode native
./scripts/benchmark --thread-sweep
```

The terminal table reports median latency in milliseconds, paired speedup
over OpenBLAS, and the actual execution route. A speedup above 1× favors
Rust. Each invocation saves its report and CSV under a new directory in
`target/benchmarks`. Pass `--out PATH` to choose the directory.

Automatic backend selection compares SME and Metal on Apple Silicon
with FP64 SME2, Metal on other Apple Silicon, and portable Rust elsewhere.
Use `--mode native`, `--mode metal`, or `--mode portable` to choose one
Rust backend, or `--mode all` to run all four arms. A full sweep with the
portable arm can take substantially longer than the quick comparison.

The command reuses a compatible OpenBLAS in `target/blas-compare-lapack-threaded`
or builds the pinned submodule under `target/benchmark-openblas` on first use.
The build requires Git, `make`, a C compiler, GNU Fortran (`gfortran`), and
`tar`. Pass `--openblas-dir PATH` or set `OPENBLAS_DIR` to use an existing
LP64 OpenBLAS library with CBLAS and LAPACKE.

Use `--plan` to save the case list and settings without timing, or
`--validate-only` to check the results. Use `--resume --out PATH` with the
original arguments to reuse completed runs. `--suite blas3` and `--suite lapack`
select routine groups. `--case` selects case IDs containing a substring,
`--case-id` matches an exact ID, and `--case-file` reads IDs from a file.
These case filters select from the full local inventory. To list every
published workload, add `--all-sizes --plan`.

To run the benchmark target directly with Cargo, link and load the same
OpenBLAS library.

```sh
lib="$PWD/target/blas-compare-lapack-threaded"
RUSTFLAGS="-L native=$lib" DYLD_LIBRARY_PATH="$lib" \
  cargo bench --locked --features openblas-bench --bench blas_compare -- --all-sizes --list
```

Use `LD_LIBRARY_PATH` on Linux. Select `--scaling --threads N` with
a portable or native mode and a thread-enabled OpenBLAS for the GEMM CPU
worker sweep.

## Thread sweep

`./scripts/benchmark --thread-sweep` runs the selected cases at CPU worker
limits of 1, 2, 4, and 8. On Apple M4 it defaults to OpenBLAS, portable Rust,
SME Rust, and Metal. It uses the same eight-worker-capable OpenBLAS library
at every limit. The existing workload and output options still apply,
including `--full` for the larger local suite and `--repeats N` for fresh
processes at each limit. Run a single setting with `--threaded --threads N`.

The results directory contains `thread-sweep.md` and `thread-sweep.csv`,
with the validated plans and raw timing rounds under `1-threads`,
`2-threads`, `4-threads`, and `8-threads`. The table labels each actual
execution route. CPU worker counts are configured limits. Algorithms may
use fewer workers for individual operations. Rust LAPACK uses the same
reusable workspace at each limit. Metal's CPU fallback uses the matching
CPU cap, and GPU dispatch has its own scheduling.

The [Apple M4 profiling guide](blas-profiling.md) shows how to collect CPU
hotspots, cache and TLB counters, and Metal GPU intervals for the same cases.

## Timing and validation

The default comparison uses one CPU worker per backend. Each result
reports the median per-call latency from three rounds. The driver rotates
the backend order and measures at least 250 ms per chart case and backend
in each round. Increase the sample floor with `--sample-ms`, the round
count with `--rounds`, or the independent process count with `--repeats`.
The SGEMM example always measures exactly 100 calls per round.

Fixture generation, validation, input reset, and conversion between
Rust row-major and OpenBLAS column-major LAPACK layouts are outside
the timer. Rust and OpenBLAS time the same logical operands. GEMM checks
independent FP64 probes and compares all outputs against OpenBLAS.
The LAPACK cases check reconstruction on a seeded vector. Metal runs
eligible FP32 GEMM and includes staging, GPU completion, and result copy.
FP64 GEMM and LAPACK in the Metal configuration use the CPU route. CSV
rows record the actual backend used.

Find per-round evidence in `samples.csv`, median latencies and nominal
GFLOP/s in `summary.csv`, and side-by-side latencies in `comparison.csv`.
The run also records validation failures, the exact case IDs, worker
counts, and benchmark and OpenBLAS binary hashes. Failed validation exits
with a nonzero status. Timing reports retain the failure rows and exclude
their latency and speedup. One process is an exploratory measurement.
For audited claims, use a frozen plan with at least six independent
processes and inspect the paired runs and spread in `report/`.
