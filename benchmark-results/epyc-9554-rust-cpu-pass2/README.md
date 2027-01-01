# Second CPU tuning pass on AMD EPYC 9554

The largest gain in the 30 fixed cases was the 1024 × 256 QR factorization.
It ran 1.33× faster on the standard target and 1.62× faster on the host
build. All 12 processes completed with zero numerical validation failures.

| Rust build | Median vs OpenBLAS before | Median vs OpenBLAS after | Cases ≥90% after | Cases ≥100% after |
| --- | ---: | ---: | ---: | ---: |
| Standard x86-64 | 55.4% | 60.1% | 9/30 | 3/30 |
| Compiled for this host | 91.2% | 94.8% | 20/30 | 11/30 |

The median of the individual Rust speedups was 1.002× on the standard
build and 1.007× on the host build. Many operations were unchanged.
Ratios against OpenBLAS can also move when the reference time changes.
For example, the Rust host time for transposed 128² FP64 GEMV stayed
nearly constant while its ratio rose from 1.26 to 1.47.

| Operation | Standard speedup | Host speedup | Host vs OpenBLAS |
| --- | ---: | ---: | ---: |
| FP32 GEMM, 512³ | 1.01× | 1.05× | 91% |
| FP64 GEMM, 512³ | 1.01× | 1.03× | 92% |
| FP64 complex GEMM, 128³ | 1.00× | 1.10× | 103% |
| FP64 LU, 128² | 1.15× | 1.20× | 75% |
| FP64 LU, 512² | 1.01× | 0.93× | 66% |
| FP64 Cholesky, 128² | 1.00× | 0.94× | 107% |
| FP64 Cholesky, 512² | 1.04× | 1.07× | 58% |
| FP64 QR, 256² | 1.06× | 1.31× | 89% |
| FP64 QR, 1024 × 256 | 1.33× | 1.62× | 88% |

In the supplementary cases, standard-target complex GEMM at 32³ ran
1.45× faster for FP32 and 1.56× faster for FP64. The main gaps include
negative-stride FP64 dot at 37% on the host and standard-target real GEMM
at about 40% for 512³.

## What changed

- Real GEMM streams eligible contiguous products up to 64 per dimension on
  x86-64. The packed path interleaves pairs of rows and uses fixed-width
  copies for full column tiles.
- Complex GEMM packs smaller products on x86-64. Targets compiled with
  AVX-512F and FMA use four-row tiles. Fused sums can change rounding.
  A magnitude check keeps extreme and nonfinite inputs on the path that
  computes each complex product before adding it to the running sum.
- FP64 LU starts blocked updates at 128 on x86-64. Lower FP64 Cholesky
  starts them at 257. These paths can allocate scratch earlier and retain
  an unblocked fallback. Real lower Cholesky also uses a four-column
  kernel inside smaller diagonal blocks.
- Single-threaded portable x86-64 FP64 QR uses compact reflectors on
  eligible square and tall matrices. Packing the last partial panel
  avoids a switch back to individual row updates.

## How to read the data

[Per-case results](comparison.csv) include medians, speedups and the range
of paired ratios across three blocks. [Raw samples](samples.csv) include
each provider, dispatch route, build, block and round. The 30-case
[fixed set](../../experiments/performance/cpu-baseline.txt) counts each
case equally. Two strided GEMV and four complex GEMM cases are supplementary.

Both builds used the Rust portable backend, one thread and no optional
CPU or GPU backend. The host build used `-C target-cpu=native`, so its
binary may require instructions unavailable on other machines.
The baseline executables were the revised workers from the
[first pass](../epyc-9554-rust-cpu/README.md), remeasured alongside this
working tree based on `2323eb4`. Both versions include local changes.
The compiler, LP64 OpenBLAS library, CPU affinity, block order and timing
method are the same as in that report. Repeat its command with these
additional cases appended to the case file before running the suite.

```sh
printf '%s\n' L3-cgemm-32x32x32-nn L3-zgemm-32x32x32-nn \
  L3-cgemm-512x512x512-nn L3-zgemm-512x512x512-nn >> target/epyc-cases.txt
```

For each case, take median times across three rounds in one process.
Divide OpenBLAS time by Rust time for relative throughput. Divide prior
Rust time by updated Rust time within each block for speedup. Report the
median of three block ratios for each case. The minimum and maximum
describe the observed spread. Short samples on a shared host can be noisy,
particularly for small operations. Repeat on the intended hardware before
choosing a build for deployment.

## Rechecking two apparent regressions

Host-compiled 512² LU and 128² Cholesky were slower in the fixed run.
A [separate follow-up](recheck.csv) timed those two cases with five
rounds of at least 40 ms per sample. Four blocks used seeds 9341–9344
and alternated the order of the original, GEMM-only and final host
builds. All 12 processes passed validation.

| Operation | Original | GEMM changes only | Final | Median paired speedup |
| --- | ---: | ---: | ---: | ---: |
| FP64 LU, 512² | 4181 µs | 4152 µs | 4141 µs | 1.006× |
| FP64 Cholesky, 128² | 35.60 µs | 35.78 µs | 35.40 µs | 1.003× |

The slowdowns did not reproduce consistently. These measurements leave
the original fixed-set results unchanged. Neither case shows a clear
speedup in the follow-up.
