# Non-transposed FP64 SME2 GEMV on M4

The existing opt-in `MatrixRef::mul_vec_into_with_sme` now supports the
row-major non-transposed case. This is a no-pack streaming dot kernel. Each
loaded segment of x serves 16 output rows and the kernel reduces full groups
of eight outputs in vectors. Two-vector ZA groups reduce epilogue cost on
shorter dot products. Small cases below the measured crossover, unsupported
hardware, and logical matrices above 32 MiB still use portable Rust.

## Results

Latencies below are geometric means of the two run medians. `lda` is the
stored row stride in doubles. The dense 1024² result is from the isolated
probe, and the other rows are from the shape sweep.

| Stored shape and layout | Portable | SME2 | OpenBLAS |
| --- | ---: | ---: | ---: |
| 1024², dense, hot | 92.8 µs | 27.45 µs | 27.50 µs |
| 1024², dense, eight rotating matrices | 203.6 µs | 115.6 µs | 116.7 µs |
| 1024², lda=2048 | 104.3 µs | 60.6 µs | 65.2 µs |
| 129×256, lda=263 | 3.03 µs | 1.19 µs | 1.84 µs |
| 1024×128, dense | 11.95 µs | 5.51 µs | 3.53 µs |

The native route is 3.4× faster than portable on the main hot fixture and
approximately tied with OpenBLAS there. It wins in both orders at
`129×256, lda=263` and at the 16 KiB row stride. Short rows still leave room
to improve. In particular, the gain over portable on 1024×128 does not close
the OpenBLAS gap.

The separate 1024² Instruments recordings estimate 1.87M retired
instructions per call for portable Rust, 122k for Rust SME2, and 137k for
OpenBLAS. The native Rust leaf accounts for more than 99% of sampled
performance-core running time in its recording. Both native paths estimate
fewer than one data page walk per call. These sampled counters help explain
the portable-to-native improvement. They do not measure bytes transferred
or establish an additional speedup over OpenBLAS.

Default release tests passed (70), as did the release suite with threading,
Reference-LAPACK, and hardware-required SME2 (102). The native tests cover
both orientations, padded rows with no last-row padding, row and depth
tails, beta-zero overwrite, and fallback behavior.

## Method

Same Apple M4 MacBook Air and single-worker VORTEXM4 OpenBLAS build as the
[baseline audit](../apple-m4-d0645d5/README.md). The Rust controls in these
CSVs use the portable route from the same candidate binary, based on
`320ae13`. The focused probe checks both paths against OpenBLAS on the
first matrix of each fixture using exactly representable inputs. It records
the actual backend and alternates order between samples. Allocation and warmup are outside
timed batches. The isolated 1024² case uses seven samples per backend in
each direction, and the broader sweep uses five. These are warm-call times
with reused buffers, not confidence intervals.

- [Isolated hot case, forward](hot-forward.csv) and [reverse](hot-reverse.csv)
- [Shape and layout sweep, forward](final-forward.csv) and [reverse](final-reverse.csv)
- [CPU counter summary](pmu.csv) from separate Instruments runs

## Reproduce

Build the [parity probe](../../experiments/performance/README.md) from the
repository root. To reproduce the isolated test, run the probe with
`--only dgemv-N-n1024-lda1024-buffers1 --samples 7 --ms 90`, then again with
`--reverse`. For the broader sweep use `--only dgemv --samples 5 --ms 35`.
The profile script's `gemv-n` mode records the same hot fixture separately
for portable Rust, SME2, and OpenBLAS before the counter summarizer reports
P-core events. Never compare instrumented latencies directly with the
untraced CSVs.
