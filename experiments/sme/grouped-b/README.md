# Grouped-B SME prototype

This document records an earlier measurement suite and its original commands.
The [Intel oneMKL workload comparison](../../performance/blas-comparison.md) is the current benchmark.

This directory records the experimental build for large FP32 GEMM. It
packs bounded groups of B's column tiles and reuses each group across A's
row panels without splitting the accumulation depth. It is not compiled
by the normal or SME-enabled library builds.

In a fresh, disposable checkout of commit `25579af`,
apply the patch and run the SME benchmark with an existing LP64 OpenBLAS
dylib. The patch uses zero context and is specific to this baseline.

```sh
git apply --unidiff-zero experiments/sme/grouped-b/prototype.patch
OPENBLAS_LIB=/absolute/path/to/libopenblas.0.dylib bash experiments/sme/run.sh
```

The patched runner measures both the standard and large shape lists. The
grouped path is enabled only at the two large sizes in this sweep. The
[comparison tables](comparison.md) and [CSV](grouped-gemm.csv) include
packing costs and both reused and fresh buffer timings.
