# Level 1 unit-stride follow-up

The optimized revision is `cafe2d5`, compared with baseline `d0645d5`.

This patch keeps the strided API allocation-free. Positive unit-stride
reductions reuse the existing slice kernels. Elementwise operations also reuse
the slice path when both operands are reversed and their physical spans still
pair correctly. Opposite directions and true strides keep their logical
iteration. Length checks still precede mutation, and reversed reductions keep
first-tie and first-nonfinite behavior.

The first dispatch-only build caused LLVM to stop inlining the indexed FP64
slice kernel in the probe. Its out-of-line loop rechecked both slices for each
two-lane load. The final build iterates fixed-size blocks instead, with the
same four accumulators and scalar tail. The new loop does not depend on caller
inlining to avoid those checks.

| FP64 dot, increment +1 | Baseline view | Candidate view | Candidate slice | Candidate OpenBLAS |
| --- | ---: | ---: | ---: | ---: |
| 512 elements | 0.303 µs | 0.0457 µs | 0.0457 µs | 0.0567 µs |
| 4096 elements | 2.60 µs | 0.354 µs | 0.354 µs | 0.610 µs |

Values are the geometric means of the medians from both backend orders. The
Rust view is 6.6–7.4× faster than the baseline view and matches the direct slice.
The baseline slice was 0.0503 and 0.389 µs, respectively. The 4096-element
OpenBLAS control moved between the two processes, so the main comparison is
the Rust view against its own baseline and the same-process slice.

The main sweep showed a 14% slowdown on the 4096-element inc=2047 control.
An isolated retest with 11 samples per backend and order did not reproduce it
(15.77 µs before, 14.99 µs after), and the per-sample ranges overlap broadly.
Treat this page-adjacent case as inconclusive. No other true-stride control
was more than 5% slower in both orders.

Release tests passed with default features (70) and Reference-LAPACK (82),
including doc tests.

## Reproduce

Use the [focused probe](../../../experiments/performance/README.md) with the
library checked out at `cafe2d5` and `d0645d5`. For the baseline, use the probe
built during the [original audit](../README.md), or add the same bench target
and `benches/parity_probe.rs` to a clean baseline checkout without copying
over any library code. Build both with the same compiler, profile, features and
vendored OpenBLAS. Run the probes sequentially, baseline then candidate, then
candidate and baseline again in reverse backend order. Pass
`--only ddot --samples 5 --ms 70` for each run and add `--reverse` to the second
pair.

- [Baseline forward](before-forward.csv) and [baseline reverse](before-reverse.csv)
- [Candidate forward](after-forward.csv) and [candidate reverse](after-reverse.csv)
- Isolated inc=2047 retest with `--only ddot-n4096-inc2047, --samples 11 --ms 100`
  in [baseline forward](page-before-forward.csv),
  [baseline reverse](page-before-reverse.csv),
  [candidate forward](page-after-forward.csv), and
  [candidate reverse](page-after-reverse.csv)

These are hot-buffer calls from a single-worker comparison. They are not
confidence intervals or a claim about other machines or routines.
