# Portable FP64 Cholesky and transposed products on AMD EPYC 9554

The baseline is [the second pass](../epyc-9554-rust-cpu-pass2/README.md)
at `2368b7c`. Both versions use the portable Rust backend. The revised
code packs full transposed FP64 tiles from row slices on x86-64.
For lower FP64 Cholesky at order 384 and above, the portable x86-64 path
uses 128-column panels. It splits large triangular updates into rectangular
products to reuse packed data. Wider panels can require nearly twice as
much panel scratch for large orders. If panel allocation fails the
unblocked implementation remains available.

## Results

A [longer follow-up](../epyc-9554-cholesky/README.md) measured 512²
Cholesky in isolation. The 15% gain below was specific to this short
suite. With three-second samples the default build gained 3.9% and the
host build lost 4–6% throughput.

All 12 processes passed numerical validation. Each speedup compares
Rust against its paired baseline in this run.

| FP64 operation | Default speedup | Host speedup | Default vs OpenBLAS | Host vs OpenBLAS |
| --- | ---: | ---: | ---: | ---: |
| Cholesky, 128² | 0.98× | 0.97× | 79% | 107% |
| Cholesky, 512² | 1.15× | 1.15× | 43% | 67% |
| Cholesky, 1024² | 1.22× | 1.24× | 42% | 72% |
| Symmetric rank-k update, 512³ | 1.16× | 1.28× | 38% | 61% |
| GEMM, both inputs transposed, 511³ | 1.03× | 1.02× | 43% | 92% |
| GEMM, both inputs transposed, 513³ | 1.02× | 1.02× | 40% | 85% |

The 30 fixed cases had median throughput relative to OpenBLAS of
60.3% before and 61.2% after on the default build, and 92.9% before
and 93.0% after on the host build. Ten default and twenty host cases
reached 90%. The median Rust speedup rounded to 1.00× for both builds.
The gains were concentrated in operations that reuse the transposed
panel. Small slowdowns of about 3% appeared in the unchanged 128²
Cholesky path and in host transposed FP32 GEMV. These short runs do
not establish whether either change is repeatable.

## Reproduction

Use the [original protocol](../epyc-9554-rust-cpu/README.md), replacing
the case file preparation with the following commands.

```sh
cat experiments/performance/cpu-baseline.txt > target/epyc-cases.txt
printf '%s\n' LAPACK-dpotrf-1024x1024-cond2 L3-dgemm-511x511x511-tt \
  L3-dgemm-513x513x513-tt L3-dsyrk-512x512 >> target/epyc-cases.txt
```

[Raw rounds](samples.csv) and [per-case comparisons](comparison.csv)
cover three paired blocks with seeds 8241–8243 on logical CPU 98.
Each process used one worker, three rounds and a minimum 15 ms sample.
The host build used `RUSTFLAGS="-C target-cpu=native"`.
The comparator was LP64 OpenBLAS 0.3.34 with the Cooperlake kernel.
The four additional cases above are excluded from the fixed 30-case
median. For each case, compare median times within a block and report
the median of three ratios. A speedup above one means Rust ran faster
than in the previous pass. Relative throughput is OpenBLAS time divided
by Rust time. These short measurements on one shared machine cannot
establish performance on other CPUs.
