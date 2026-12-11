# Apple M4 FP32 GEMM against OpenBLAS

The baseline was Rust `5ef25bd`. The updated results use the FP32 GEMM
changes in the commit that adds this report. Both builds ran on the same
Apple M4 with a one-worker limit against vendored OpenBLAS `93a2969ea`,
reported as `0.3.34.dev VORTEXM4`.

[Timing results](comparison.csv) compare the public Rust workspace calls
and OpenBLAS CBLAS with the same row-major FP32 operands and
`alpha = 1, beta = 0`. Each reported latency is the median of the forward-
and reverse-order sweep medians. Each sweep used seven timed samples and
the harness checked outputs against OpenBLAS before timing. The
`requested` and `actual` fields distinguish the SME preference from
the backend that ran.

Use [the Metal GEMM harness](../../benches/metal_gemm.rs) with
`--threads 1 --samples 7 --sample-ms 20` and the `portable`, `prefer-sme`,
and `openblas` backends. Run each of `512x512x512:tt`,
`1024x1024x1024`, `2048x2048x2048`, `2048x16x2048`, and
`128x4096x2048` in normal and reverse order. See the
[OpenBLAS setup and profiling commands](../../experiments/performance/README.md).

[CPU counter summaries](pmu.csv) come from separate Instruments captures
of one repeatedly called routine at a time. Instructions and data
page-table walks per call are estimates from the sampled P-core running
time. The `current` recording for wide GEMM used the first grouped-packing
version. The `final` recording used the smaller eight-row packing batch
in the benchmarked commit.

In the final sweep, SME was 13.4% lower latency than OpenBLAS for
`2048×16×2048`. The remaining SME latency gaps were 9.5% for `512³` TT,
12.5% for `1024³`, 10.5% for `2048³`, and 50.1% for
`128×4096×2048`. The release suite passed 116 tests with SME, SME2, Metal,
threading, and Reference-LAPACK enabled.
