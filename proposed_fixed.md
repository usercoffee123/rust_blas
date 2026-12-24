# Proposed BLAS performance fixes

The three parallel reviews point to the same next move: **keep more output in registers and reuse each loaded input across more work.** The new profiles show that the old triangular indexing bottleneck is gone. The remaining gaps are in the update loops, the amount of work each instruction does, and, for native SGEMM, how operands are packed and traversed.

We profiled commit `de877f6` on the Apple M4 with single-threaded OpenBLAS. The team inventoried all **22,150 tracked vendor files** and traced the OpenBLAS, BLIS, and Reference-LAPACK paths relevant to these benchmarks. We did not read unrelated vendored routines line by line.

## What the new profiles showed

| Case | Where time went | What the counters suggest |
|---|---|---|
| **Safe `dtrmm` / `dtrsm`, 256²** | The vectorized peer-update loops accounted for **83 of 89** and **83 of 88** sampled leaf stacks. They load and store the destination for every peer. | Rust retired about **17M instructions per call** versus roughly **0.5M** for OpenBLAS, with about **38k L1 data-cache refills** versus **2.5–2.7k**. TLB walks varied between captures. |
| **Safe `cgemm` / `zgemm`, 256³** | Most samples landed in the **single-output-row multiply loop**, not in packing. | Rust retired about **48M / 97M instructions** versus **0.87M / 2.06M** for OpenBLAS. Rust also had roughly **7–8×** the sampled L1 data-cache refills. |
| **Native FP32 GEMM, 256³** | With one hot B, A packing took **26% of native samples**. Prepacking cut native time from **27.95 to 17.82 µs**, versus **19.49 µs** for OpenBLAS. | The prepacked kernel is already competitive here. One-shot packing is the better target. |
| **Native FP32 GEMM, 1024³, four distinct Bs** | Even with A prepacked, native spent essentially all sampled time in compute and took **1.50 ms**, versus **1.32 ms** for OpenBLAS under tracing. | Native recorded **1.11M L1 data-TLB misses** versus **32.6k**, but **109 page walks** versus **126**. That’s evidence of first-level translation churn, not a page-walk bottleneck. |
| **Native transposed FP64 GEMV** | At 256², SME2 still wins (**0.78 vs 1.86 µs**). At 2048², SME2 and OpenBLAS were effectively tied (**545 vs 547 µs**). | The large case is consistent with a shared memory-throughput limit. The counters don’t prove it. |

These are instrumented timings and sampled counters. The three profiling links below point to local, untracked artifacts. The later full benchmark sweep is archived in [Apple M4 benchmark results](benchmark-results/apple-m4-1f9753b/README.md). The M4 event set exposed L1 data-cache events and L1/L2 **data-TLB** events, but no L2 **data-cache** miss event. Don’t infer bytes moved by comparing SME and ordinary load-event counts directly. [Per-backend profiles](target/bench-results/profiles-de877f6/per-case-profiles.csv) · [Before/after counters](target/bench-results/profiles-de877f6/before-after-pmu.csv) · [Hot instruction addresses](target/bench-results/profiles-de877f6/level3-hot-pcs.csv)

## Ideas to try

### Triangular FP64 — best near-term safe Rust opportunity

1. **Keep 8–16 RHS columns in registers across the peer loop.** Load the destination once, apply the peer updates in the current order, and store once. This directly attacks the hottest instructions without changing the algorithm.
2. **Block `dtrsm` and `dtrmm` around packed FP64 GEMM.** Keep the current code for diagonal blocks and move the bulk of off-diagonal work into matrix multiplication. Sweep block sizes **16, 32, and 64**. Give the internal GEMM update its own dispatch so small block dimensions don’t accidentally send it back to the generic loop.
3. **Fuse the update and diagonal solve.** Once blocking wins, try a BLIS-style leaf that consumes the GEMM update and solves the diagonal tile before writing it out.
4. **Specialize narrow RHS and right-side cases separately.** Keep the small left-side path that already nearly ties OpenBLAS at 32². Right-side operations still use the older indexed loops and need their own measurements.
5. **Prototype native FP64 triangular kernels after there’s a shared native DGEMM update.** Preserve singularity checks before any writes, unit-diagonal no-read behavior, and the unstored half. Don’t substitute reciprocal multiplication for division without testing extreme diagonals. [Rust triangular code](src/level3.rs) · [OpenBLAS blocked TRSM](vendor/openblas/driver/level3/trsm_R.c) · [BLIS fused update and solve](vendor/blis/frame/3/trsm/bli_trsm_ll_ker_var2.c)

### Complex GEMM — improve safe Rust first, use SME2 for M4 parity

6. **Compute two or four output rows per packed B load.** Share the B vectors and give the CPU independent accumulators. Tune `cgemm` and `zgemm` separately, and check for register spills.
7. **Reuse packed B across more than 32 output rows.** Start where K fits in one panel. For larger K, try bounded workspace for a narrow B strip. Keep alpha after the full reduction so depth blocking doesn’t introduce premature overflow.
8. **Split full-width packing from tails.** Benchmark a full-panel deinterleave path and a beta-zero store path separately. They’re useful follow-ups, but the profiles say the multiply loop deserves attention first.
9. **Try BLIS-style `1m` as a portable comparison.** It reuses a real GEMM microkernel through a different packing scheme. Compare throughput, scratch traffic, and accuracy against the dedicated complex kernel.
10. **Build a separate native complex SME2 prototype.** OpenBLAS keeps inputs interleaved, uses real outer products in ZA through the depth loop, then recombines the complex result. That’s a more direct path to M4 parity than squeezing the safe SIMD loop alone. [Rust GEMM code](src/backend/portable/gemm.rs) · [OpenBLAS complex SME2 kernel](vendor/openblas/kernel/arm64/zgemm_kernel_sme2.c) · [BLIS `1m` implementation](vendor/blis/ref_kernels/ind/bli_gemm1m_ref.c)

### FP32 GEMM — distinguish one-shot, hot-B, and rotating-B workloads

11. **Try grouped B packing below the current 1536 cutoff.** Force it at **768 and 1024**, vary panel width and depth, and compare one hot B against four rotating Bs. This is the quickest experiment tied to the 1024³ gap.
12. **Compare 32×32 with 16×64 ZA tiles using prepacked A.** Isolate compute first. Then test two- or four-depth unrolling and multi-vector loads. The wider tile is a hypothesis from the actual OpenBLAS M4 kernel, not a tuning constant to copy blindly.
13. **Pack A inside the streaming region and try packing B on first use.** OpenBLAS uses ZA to transpose A and can populate packed B while computing the first tile. Test these separately before combining them. The rejected packing-only tweaks are a reason to measure the whole call.
14. **Add a direct small/skinny route.** Compare no-pack kernels on `8×128`, `128×8`, and odd tails. OpenBLAS uses a different path for some small shapes, so don’t force the wide kernel onto them.
15. **Benchmark explicit prepared operands in both directions.** Sweep reuse counts **1, 2, 4, 8, 16**. A prepared B API is useful when *the same B* repeats, not in the four-distinct-B workload. Avoid caching by pointer identity.
16. **Give safe FP32 GEMM a packed NN path.** The current safe packed FP32 route is gated to a different transpose combination. Try a row-oriented packed microkernel for the common NN case, with a direct fallback when packing doesn’t pay. [Rust native kernel](backends/sme/kernel.c) · [OpenBLAS M4 GEMM driver and kernel](vendor/openblas/kernel/arm64/sme2_gemm_impl.h)

### Transposed FP64 GEMV — preserve the win, investigate the crossover

17. **Keep safe Rust’s output tile live across more rows.** Try 8- or 16-row updates and compare against the existing four-row stream. Measure both output traffic and the cost of walking more input rows concurrently.
18. **Sweep native output widths and real strides.** Compare **128, 256, and 512 columns**, full groups versus tails, and strides around **1024 and 2048 elements**. A 2048-element FP64 row is exactly one 16 KiB page on this host, making nearby padded strides a useful test.
19. **Measure the large-case throughput floor before rewriting native GEMV.** Compare one hot A with rotating matrices and a same-stride read benchmark. Keep the mid-sized winner unless a new kernel improves that crossover without giving back the existing gain. [Safe SIMD GEMV](src/backend/portable/simd.rs) · [Native SME2 GEMV](backends/sme/gemv.c)

## Recommended starting order

1. Triangular register tile.
2. Two-row complex microkernel.
3. Forced grouped-B packing at 1024³.

Each is small enough to benchmark in isolation and answers a different question. Don’t start with wrapper cleanup, huge pages, or another standalone A-packing rewrite. The profiles don’t point to those as the biggest remaining gaps.
