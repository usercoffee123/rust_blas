# Performance measurements

Use the [benchmark suite](benchmark-suite.md) for BLAS Levels 1–3, LAPACK,
application workflows, and machine-specific dispatch studies across
open-source providers.

The [Intel oneMKL workload guide](blas-comparison.md) documents the
`blas_compare` benchmark, OpenBLAS build, repeatable run plans, and timing
reports for BLAS and LAPACK.

[Historical Apple M4 measurements](../../benchmark-results) and the
[historical benchmark report](../../benchmarks.md) preserve results from
earlier suites. The [interface audit](interface-audit/README.md) preserves
the earlier application-workflow measurements.

## Sustained FP64 Cholesky

Run [benchmark-cholesky](../../scripts/benchmark-cholesky) from the repository
root with an LP64 OpenBLAS library that exports LAPACKE. Set
`BLAS_COMPARE_CBLAS_LIBRARY` to its absolute path. The default measures
512 × 512 lower Cholesky for at least three seconds per provider per round.
Three rounds take at least 18 seconds after compilation. The large case
times one 6144 × 6144 factorization per round and needs several large
buffers of 288 MiB each. It runs only when explicitly selected.

```sh
scripts/benchmark-cholesky
RUSTFLAGS="-C target-cpu=native" scripts/benchmark-cholesky
scripts/benchmark-cholesky --large
RUSTFLAGS="-C target-cpu=native" scripts/benchmark-cholesky --large
```

The script uses one CPU worker per provider and excludes input restoration
from the timed region. It prints median microseconds per call and saves
per-round measurements under `target/`. Supply a fresh output directory as
the first argument after any flag. An optional second argument selects a
prebuilt `blas_suite` executable. Compiler flags apply only when building.

See the [AMD EPYC timings and raw samples](../../benchmark-results/epyc-9554-cholesky/README.md).
