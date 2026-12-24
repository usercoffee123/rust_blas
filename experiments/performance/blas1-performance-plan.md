# BLAS Level 1 performance on Apple M4

This document records an earlier measurement suite and its original commands.
The [Intel oneMKL workload comparison](blas-comparison.md) is the current benchmark.

Rust was faster on the median case in all three tiers. The largest repeatable gaps were stride-four FP32 COPY and strided IAMAX, where OpenBLAS took roughly half as long. Optimize those paths first, then address complex DOTC and complex vector updates.

## December 14, 2026 baseline

The run selected every Level 1 fixture from each tier using `blas_compare --blas-only --case L1-`. It built Rust from the working tree at `2364bd6` and used vendored OpenBLAS `93a2969ea`, reported as `0.3.34.dev VORTEXM4`. Both libraries used one CPU worker. The fixture seed was `20261212`, and timing excluded destination resets. The portable, native, and Metal configurations all reported the same portable Rust kernel route for Level 1.

| Tier | Fixtures | Elapsed | Rust faster | Within 5% | OpenBLAS faster | Median speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | 78 | 45 s | 56 | 13 | 9 | 1.20× |
| Medium | 172 | 75 s | 107 | 33 | 32 | 1.13× |
| Large | 200 | 105 s | 131 | 36 | 33 | 1.18× |

Speedup is OpenBLAS latency divided by portable Rust latency, paired within each round. The table uses the median round ratio per case and the median across cases for each tier. Ratios from 0.95 to 1.05 count as within 5%. The tiers are cumulative. All 1,800 fixture/backend pairs completed with zero validation failures.

The short budgets covered the complete Level 1 inventory at each tier. The inventory covers AXPY, real DOT and complex DOTC, NRM2, COPY, SCAL, IAMAX, and real-coefficient ROT. The seed generates finite inputs, and the stride fixtures use the same increment for both operands. [Small results](../../target/blas1-m4-2026-12-14.PrxlmF/small/summary.csv) · [Medium results](../../target/blas1-m4-2026-12-14.PrxlmF/medium/summary.csv) · [Large results](../../target/blas1-m4-2026-12-14.PrxlmF/large/summary.csv) · [Large run metadata](../../target/blas1-m4-2026-12-14.PrxlmF/large/run.txt)

The latency ratios below divide the Large median latencies shown in the table.

| Large fixture | OpenBLAS (µs) | Rust (µs) | Rust latency / OpenBLAS |
| --- | ---: | ---: | ---: |
| SCOPY, 4,096 elements, stride 4 | 1.025 | 2.194 | 2.14× |
| IDAMAX, 256 elements, stride 2 | 0.099 | 0.209 | 2.11× |
| ICAMAX, 4,096 elements, stride 4 | 2.000 | 3.859 | 1.93× |
| CAXPY, 256 elements, stride 2 | 0.086 | 0.156 | 1.82× |
| ZAXPY, 4,096 elements, stride −1 | 1.306 | 1.812 | 1.39× |
| ZDOTC, 4,096 elements, contiguous | 1.161 | 1.553 | 1.34× |

Two fresh 20-second processes retested 19 Large fixtures with new case orders and only the OpenBLAS and portable arms. Both passed validation. OpenBLAS stayed 2.12–2.14× ahead on stride-four SCOPY and 1.34–1.59× ahead on contiguous ZDOTC. Strided IAMAX and CAXPY remained slower in Rust. Contiguous IDAMAX and reversed ZAXPY changed winners across the baseline and repeats. The second repeat ended with a one-minute load average of 7.00, up from 3.79 at the start, and several cases had wide timing spreads. Use those runs to confirm the direction of persistent gaps and recheck the cases that changed winners before tuning them. [First repeat](../../target/blas1-m4-2026-12-14.PrxlmF/focus-20261213/summary.csv) · [Second repeat](../../target/blas1-m4-2026-12-14.PrxlmF/focus-20261214/summary.csv)

## Kernel trials

Four agents prepared isolated candidates for COPY and real operations, IAMAX, complex updates, and complex DOT. Builds used one Cargo job and ran separately from measurements. The candidate timings ran one process at a time with one worker per backend. The focused suite covered all 35 fixtures that had fallen below the 5% band and 32 controls.

The combined patch retained matching-stride blocks for COPY, AXPY, SCAL, and complex ROT, SIMD maximum reductions for strides 2 and 4, a stride-two real DOT loop that preserves accumulation order, a short FP64 norm fast path, and interleaved SIMD for contiguous complex AXPY. It reached parity or better on 29 of the 35 historical gaps in the two focused repeats. The focused speedup ratios are paired against OpenBLAS. Large changes in host load affected absolute timings, especially for streaming and short-call controls. [Focused comparison](../../target/blas1-trials.dUA0CT/retained-focus.csv)

| Implementation trial | Result |
| --- | --- |
| COPY and real operations | Stride-four SCOPY fell from 2.22 µs to 0.72 µs in the isolated trial. Stride-two SDOT and DDOT took about 94 ns each, versus 152–155 ns for the baseline Rust build. |
| IAMAX | Fixed-stride SIMD made stride-four ISAMAX 8.5× faster than baseline Rust in the isolated trial. The first complex magnitude implementation regressed contiguous ICAMAX, so the combined patch uses the original loads for contiguous vectors. |
| Complex updates | Stride-two CAXPY fell from 162 ns to 97 ns against the COPY and real candidate. Contiguous ZAXPY at 4,096 elements fell from 1.82 µs to 1.35 µs. |
| Complex DOT | Typed-block unrolling left contiguous ZDOTC near its old latency. A second interleaved implementation was slower on that case. Both trials passed validation and the existing kernel was retained. |

The final 30-, 45-, and 60-second runs covered the same Small, Medium, and Large fixtures as the baseline. All 1,800 fixture/backend pairs passed validation. The 31 Level 1 tests and six Reference BLAS tests also passed on the retained patch. The table uses the original ratio bands. [Per-fixture comparison](../../target/blas1-trials.dUA0CT/full-tier-comparison.csv) · [Test log](../../target/blas1-trials.dUA0CT/reference-tests.log)

| Tier | Rust wins before → after | OpenBLAS wins before → after | Median Rust speedup before → after |
| --- | ---: | ---: | ---: |
| Small | 56 → 58 | 9 → 8 | 1.20× → 1.23× |
| Medium | 107 → 130 | 32 → 5 | 1.13× → 1.26× |
| Large | 131 → 154 | 33 → 6 | 1.18× → 1.32× |

In final Large, stride-four SCOPY was 1.48× faster than OpenBLAS and stride-four FP64 IAMAX was 3.67× faster. Five of the 35 original gaps still fell below 0.95 in that run. They were contiguous ZDOTC, ICAMAX, and IZAMAX, and stride-two CAXPY and CSROT. Contiguous ISAMAX was also below 0.95 in final Large. The OpenBLAS median for that fixture varied from about 173 ns to 371 ns across runs while Rust stayed near 200–214 ns in the lower-load runs. [Final Large results](../../target/blas1-trials.dUA0CT/runs/final-large/summary.csv)

## Original implementation order

1. **Specialize strided COPY and IAMAX.** Extend the checked block traversal already used for matching stride-two COPY to matching strides ±4. Compare that with a loop that dispatches direction once and advances both operands by their strides. Try 4- and 8-element blocks first on SCOPY. For IAMAX, compare multiple independent block maxima with a vector reduction followed by a first-match scan of the winning block. Cover strides 2 and 4 first, then test the successful reduction on contiguous complex FP64. Keep IAMAX indices in logical order, including first ties and the existing NaN behavior. Check COPY tails, untouched gaps, mixed directions, and stride 16. [Strided views](../../src/strided.rs) · [IAMAX kernels](../../src/backend/portable/simd.rs) · [Level 1 tests](../../tests/level1.rs)
2. **Improve complex AXPY, SCAL, and ROT.** Reuse the checked fixed-stride traversal for the stride-two cases that still use generic iterators. For contiguous ZAXPY, inspect the emitted loads and arithmetic, then compare the existing loop with an explicitly unrolled interleaved SIMD loop. The same contiguous kernel serves two reversed unit-stride operands. Benchmark imaginary coefficients as well as the real coefficient used by the current AXPY fixture, and verify the zero-alpha and untouched-gap behavior. [Complex Level 1 kernels](../../src/complex.rs) · [Benchmark coefficients and routing](../../benches/blas_compare/vector_kernels.rs)
3. **Tune contiguous ZDOTC.** Compare the existing deinterleaved loop with interleaved loads or compiler-generated deinterleaving, and test different counts of independent accumulators. Check the emitted instructions and profile instructions per call before choosing a variant. Test DOTU alongside DOTC, including cancellation, self-dot, unaligned starts, and odd tails. Use reversed ZDOTC as a control. It already ran 2.59× faster than OpenBLAS in Large. [Rust reductions](../../src/backend/portable/simd.rs) · [Vendored OpenBLAS Arm kernel](../../vendor/openblas/kernel/arm64/zdot_thunderx2t99.c)
4. **Use large vectors as bandwidth controls.** At 8,388,608 elements, contiguous FP64 COPY, DOT, and AXPY were within 5% of OpenBLAS in the Large baseline. COPY and AXPY varied more in the focused repeats. Compare logical GB/s against a matched single-worker streaming control before tuning them. Preserve the roughly 8× lead on the rotating 16,777,216-element FP64 NRM2 fixture and the existing extreme-value fallbacks. [Memory-bandwidth protocol](blas-comparison.md#measure-the-memory-bandwidth-control) · [Real NRM2 implementation](../../src/real.rs)

## Acceptance criteria

- Use the same OpenBLAS dylib, compiler, fixture seed, and one-worker setting for baseline and candidate. Compare the public Rust paths in at least five fresh processes with different case orders for promoted changes. Profile only the confirmed gaps and inspect instructions, cache refills, and cycles on the same core type. [CPU profiling procedure](blas-profiling.md)
- Bring the targeted COPY and IAMAX fixtures within 5% of OpenBLAS first, then aim for a reproducible win of more than 5%. Require a higher median speedup and more wins in Medium and Large, with no repeatable slowdown above 5% against the current Rust build on controls. Keep sub-32-element calls, negative strides, and streaming cases in the control set.
- Run the Level 1 correctness tests and all three filtered tiers. Add focused cases for mixed increments, unaligned offsets, and the block tails of any new kernel. Verify IAMAX ties and NaNs, complex cancellation, and NRM2 overflow, underflow, and first-nonfinite behavior. Use the standalone comparison when evaluating ASUM, DOTU, SWAP, or modified rotations. [Level 1 correctness tests](../../tests/level1.rs) · [Standalone comparison](../../benches/openblas_level1.rs)

## Reproduce the tiered baseline

From the repository root, use the existing tuned dylib or build it with the [comparison setup](blas-comparison.md#run-on-apple-silicon).

```sh
openblas_dir="$PWD/target/blas-compare-lapack-threaded"
export RUSTFLAGS="-L native=$openblas_dir"
export DYLD_LIBRARY_PATH="$openblas_dir"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
out=$(mktemp -d "$PWD/target/blas1-repeat.XXXXXX")

for spec in small:45 medium:75 large:105; do
  tier=${spec%:*}
  seconds=${spec#*:}
  cargo bench --locked --bench blas_compare \
    --features openblas-bench,sme2-gemv,sme2-gemm,metal,threading \
    -- --tier "$tier" --blas-only --case L1- --seconds "$seconds" \
       --out "$out/$tier" || exit
done
```
