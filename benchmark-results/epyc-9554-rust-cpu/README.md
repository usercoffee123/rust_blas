# Portable Rust CPU kernels on AMD EPYC 9554

The default build reached a median of **55.3% of OpenBLAS throughput** across
[30 fixed cases](../../experiments/performance/cpu-baseline.txt), up from 44.5%.
Compiling the same Rust code for the measurement host reached **91.0%**, up
from 59.8%. Each case has equal weight. Only half the host-targeted cases
reached 90%. The median does not predict the speed of a particular application.

| Rust build | Median before | Median after | Cases at or above 90% after | Cases at or above parity after |
| --- | ---: | ---: | ---: | ---: |
| Standard x86-64 target | 44.5% | 55.3% | 9/30 | 5/30 |
| Compiled for this host | 59.8% | 91.0% | 15/30 | 9/30 |

Neither Rust build enabled the optional x86, SME, threading or GPU backends.
Both used the checked Rust kernels and the existing safe SIMD interface.
The host build used `RUSTFLAGS="-C target-cpu=native"` and can require
instructions unavailable on other machines. OpenBLAS was the comparison
provider in the benchmark executable. The library has no OpenBLAS dependency.

## Selected results

| Operation | Default speedup over previous Rust | Default vs OpenBLAS | Host vs OpenBLAS |
| --- | ---: | ---: | ---: |
| FP32 GEMM, 32³ | 2.20× | 30% | 94% |
| FP32 GEMM, 512³ | 1.98× | 39% | 87% |
| FP64 GEMM, 512³ | 1.96× | 40% | 89% |
| FP64 LU, 512² | 1.57× | 47% | 75% |
| FP64 Cholesky, 512² | 1.36× | 38% | 55% |
| FP64 QR, 1024 × 256 | 1.24× | 38% | 57% |
| FP64 dot, 4099 elements, stride −2 | 1.00× | 37% | 37% |

Two supplementary padded FP64 GEMV cases exercise the new bounded vector
packing path. The default Rust build improved by 5.82× for 257 × 253
with stride 2 and 3.94× for the transposed 1025 × 513 case with stride −2.
These two cases are excluded from the 30-case aggregates.

The next priorities are the remaining default-target GEMM gap and the
factorization costs that remain even with host-specific compilation. The
negative-stride dot experiment did not show a reliable benefit from changing
the traversal while preserving accumulation order. Its implementation is unchanged.

## Measurement protocol

See [all per-case comparisons](comparison.csv) and [raw rounds](samples.csv).
The Linux machine had a shared CPU quota. Each process used logical CPU 98,
one worker, three rounds and a 15 ms minimum timed sample. Three process blocks
used order seeds 8241–8243. Each block ran the original and revised default
builds, then the revised and original host builds. The second block reversed
that order. The suite rotates provider order within a process. All 12 processes
completed with zero numerical validation failures. These are short measurements
on one host. The min and max columns show the observed spread across blocks,
not confidence intervals.

For each build, case and block, take the median nanoseconds per call across
the three rounds for each provider. Divide OpenBLAS time by Rust time within
that process. Compare revisions using original Rust time divided by revised
Rust time within each block. Report the median of each set of three ratios.
The displayed times are independent medians in microseconds. The OpenBLAS
time column comes from the revised worker. Summary percentages use the
unrounded ratios for the 30 fixed cases.

## Reproduction

The initial kernels were from revision `2323eb4`. Both versions included the
same local ndarray vector adapter. The revised workers used the changes in
`src/backend/portable/gemm.rs` and `src/level2.rs`. Rustc was 1.101.0 on Linux
x86-64. The reference was conda-forge LP64 OpenBLAS 0.3.34
(`pthreads_hf13c14d_2`, dynamic dispatch reporting Cooperlake), extracted
separately because the vendor submodule was absent. The library SHA-256 was
`f1424288e9ac125331102c0150b66fbd244560987779552e0e97d5cfd9de572b`.

Run from the repository root with `BLAS_COMPARE_CBLAS_LIBRARY` set to the
absolute path of the LP64 OpenBLAS shared library with LAPACKE. Use an
available CPU and a fresh output directory for each build and seed. Set or
clear `RUSTFLAGS` before invoking Cargo for the corresponding build.

```sh
cat experiments/performance/cpu-baseline.txt > target/epyc-cases.txt
printf '%s\n' L2-dgemv-257x253-n-inc2-pad3-scaled \
  L2-dgemv-1025x513-t-inc-2-pad3-scaled >> target/epyc-cases.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 98 \
  cargo bench --locked --bench blas_suite --features openblas-bench,ndarray -- \
  --tier large --case-file target/epyc-cases.txt --backend openblas \
  --backend portable --rounds 3 --sample-ms 15 --order-seed 8241 \
  --threads 1 --out target/epyc-example
```
