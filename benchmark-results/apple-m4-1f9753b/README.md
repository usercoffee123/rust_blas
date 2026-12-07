# Apple M4 benchmark results for 1f9753b

Optimized builds with single-threaded OpenBLAS. The general library dispatch
was used without applying the isolated shape-dispatch experiment. All 74 release
tests passed with Reference-LAPACK and mandatory SME/SME2 coverage enabled.

| Main suite | Safe Rust wins | Within 5% | OpenBLAS wins |
| --- | ---: | ---: | ---: |
| Level 1 | 150 | 138 | 62 |
| Level 2 | 12 | 2 | 22 |
| Level 3 | 2 | 0 | 82 |

Native SME2 won eight of ten transposed FP64 GEMV cases where it ran and
tied the other two. Native SGEMM with prepacked A won nine of fifteen cases
and tied three. The library does not provide native SME Level 1 kernels.
Standalone complex and triangular prototypes are reported separately from
production dispatch.

- [Per-case results](comparison.csv)
- [Win/loss counts and per-size summary](summary.txt)
- [Raw logs, test output, methodology, and summarizer](results.zip)

Ratios in the CSV are OpenBLAS speedups. A value above one means OpenBLAS
was faster than the corresponding Rust backend. Blank cells mean that the
backend was not measured, not supported, or fell back to safe Rust.
