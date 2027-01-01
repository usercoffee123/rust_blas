# Timed Rust and OpenBLAS comparisons

Choose one command from the repository root. Times include **both providers
and all listed thread caps combined**. Compilation, OpenBLAS setup and the
initial thread check are separate.

| Command | Approximate time | Caps | Level 1 | Level 2 | Level 3 | LAPACK | Total cases per cap |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `./scripts/benchmark small` | 10 min | 1 | 59 | 72 | 41 | 131 | 303 |
| `./scripts/benchmark medium` | 30 min | 1, 2, 4, 8, 16 | 62 | 76 | 47 | 134 | 319 |
| `./scripts/benchmark large` | 60 min | 1, 2, 4, 8, 16 | 66 | 80 | 51 | 137 | 334 |

Use Python 3, Rust and Cargo. On Linux and macOS the existing benchmark
builder can build the pinned threaded OpenBLAS with Git, Make, tar, a C
compiler and GNU Fortran. To use an installed LP64 OpenBLAS with CBLAS and
LAPACKE, set `BLAS_COMPARE_CBLAS_LIBRARY` to the absolute shared library
path or pass `--openblas-dir` pointing to its library directory. The latter
takes precedence. Medium and large need a build supporting at least 16 threads.

```sh
./scripts/benchmark medium --plan
./scripts/benchmark medium --validate-only
./scripts/benchmark medium --check
./scripts/benchmark medium --out target/my-medium-run
```

- `--plan` builds the Rust catalog and saves the exact case list and budgets.
  No OpenBLAS installation is needed.
- `--validate-only` checks all cases at each cap without timing.
- `--check` exercises both blocks and reporting with one second budgeted
  per process. Large calls and validation can take several minutes. Use this
  for testing the runner only.
- Each invocation creates a fresh directory under `target/` by default.
  Keep the entire directory for reproducibility.

## What is compared

The Rust worker enables `threading`, the benchmark bindings and `ndarray`.
It uses portable Rust kernels. It does not enable optional x86, SME or GPU
backends. For a separate local CPU build, prefix a command with
`RUSTFLAGS="-C target-cpu=native"`. Record compiler flags with published
results. Avoid comparing a local CPU build to a generic build as a threading
speedup.

Every profile covers the catalog's 87 routine families across 272
level/routine/precision combinations. The [selector](cpu-profiles.py)
picks a low-memory case for each combination, preferring matching drivers
and breaking ties by case ID. It adds the [fixed 30 cases](cpu-baseline.txt)
and two strided mixed-precision dot products. Medium adds padded, strided,
transposed and 1024-scale cases. Large adds rotating buffers, streaming
vectors, 2048-scale GEMM and factorizations, and tall QR. The inventory
includes real and complex arithmetic, solves, QR, least squares, SVD,
structured and spectral problems. Shapes are a sample of the catalog.
Real spectral jobs marked `complex-output` use a complex LAPACKE reference
for the matching output contract. See the [suite guide](benchmark-suite.md)
for layout and validation conventions.

## Timing and threading

Each cap uses the same inputs and cases. Two blocks run caps in ascending
then descending order. Each level runs in a fresh process with both
providers. The runner allocates 15%, 20%, 30% and 35% of the total to
Levels 1, 2, 3 and LAPACK respectively. It divides each level budget evenly
across caps and blocks. The worker shares remaining wall time among remaining
cases, including setup and validation. Each case must finish three paired
rounds even if that exceeds the budget. Routine measurements exclude
restoring destructive inputs. The input seed is fixed. Two order seeds
reverse which provider starts each paired round between blocks.

The worker checks the OpenBLAS thread setting and configures Rust's reusable
GEMM workspace. The sweep also sets the same cap on reusable LU, Cholesky
and unpivoted QR factorization workspaces, including at one thread.
These factorization measurements differ from the one-shot Cholesky
benchmark. Panel scratch can be reused after validation. The 1024-square
real GEMMs are large enough for 16 Rust row partitions. **Caps are upper
limits.** Serial routines, including many Level 1 and 2 calls, serve as
controls. Each library chooses how much parallelism to use. The script
does not measure active threads. Avoid competing workloads and single-core
pinning. Check CPU affinity, quotas, SMT and power policy. Linux affinity
and the visible cgroup v2 CPU quota inform a warning when a cap exceeds
available capacity. Oversubscribed results do not demonstrate physical
core scaling.

## Reading a run

- `plan.json` and `cases.csv` identify builds, seeds, cases and schedules.
  The process directories include raw rounds, validation diagnostics,
  dispatch paths, OpenBLAS identity, worker limits and system metadata.
  `result.json` records elapsed time after setup and failures.
- `comparison.csv` reports median per-call times, OpenBLAS time divided
  by Rust time, and each provider's one-worker time divided by its time at
  the selected cap. A ratio above one favors Rust in the first comparison
  and indicates scaling in the second. Take medians over three rounds
  within each block, compute paired ratios, then take the median across
  the two blocks. The minimum and maximum show observed variation.
- `summary.csv` groups by cap and level. The score is the median of
  routine-family medians so heavily sampled operations have one vote.
  `under_10ms` counts cases with any short timed sample at that cap.
  Inspect raw samples and repeat noisy cases before drawing conclusions.
  Two blocks support descriptive comparisons only.
- A numerical failure produces `failures.csv` and exit code 1 after
  reporting. A case missing either provider at the current cap or at one
  worker in either block is excluded. Inspect the corresponding
  `validation.tsv` for the reference and observed values. Some OpenBLAS
  builds fail the double-precision check for `L1-dsdot-32-inc1`. The two
  strided cases still exercise that routine. Setup or evidence errors
  stop the run with exit code 2.
