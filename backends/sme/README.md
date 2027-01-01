# Apple Arm SME backend

The root crate's `sme` feature enables this backend. [build.rs](build.rs)
compiles native objects only for `aarch64-apple-darwin`. The two additional
features below each enable `sme`. [The Rust wrappers](src/lib.rs) check
capabilities at runtime, validate views and scratch lengths, and call
Clang entry points that manage streaming mode and the ZA matrix register.
Fixed-width paths also depend on a 512-bit streaming vector length.

## Native source inventory

The target column lists extensions added to Armv8.5-A by the build script.
FP64 means `sme-f64f64`. A translation unit can contain several dispatch
paths. In particular, single-precision complex operations use the FP32
SME2 check and double-precision ones use the FP64 check.

| Source | Root feature | Target | Current native work |
| --- | --- | --- | --- |
| [kernel.c](kernel.c) | `sme` | SME, selected functions target SME2 | Capability and topology queries, FP32 GEMM and SYRK, blocked packing and tile traversal |
| [gemm_f32_narrow.c](gemm_f32_narrow.c) | `sme` | SME2 | SME2 probe, streaming transpose of FP32 depth blocks and narrow GEMM |
| [gemm_f64.c](gemm_f64.c) | `sme2-gemm` | SME2 + FP64 | FP64 probe, strided and blocked GEMM, fringe handling, packed LU updates and strip scheduling |
| [factor_f64.c](factor_f64.c) | `sme2-gemm` | SME2 + FP64 | ZA panel transposes, lower SYRK subtraction, triangular solves and LU strip helpers |
| [gemm_complex.c](gemm_complex.c) | `sme2-gemm` | SME2 + FP64 | Split real and imaginary outer products, triangle selection, rank-k updates and interleaved stores |
| [gemv.c](gemv.c) | `sme2-gemv` | SME2 + FP64 | FP64 probe, matrix-vector accumulation and reduction in both orientations |
| [gemv_f32.c](gemv_f32.c) | `sme2-gemv` | SME2 | FP32 matrix-vector accumulation, grouped dot products and reductions |
| [gemv_dot_panel.h](gemv_dot_panel.h) | `sme2-gemv` | Inherits each GEMV target | Shared inline assembly for strided register-list loads and ZA multiply-adds |

Preserve the OpenBLAS attribution and license notices in `kernel.c` and
`gemv_dot_panel.h` when moving or adapting those routines.

## Next steps toward smaller native kernels

1. Reuse [Rust lower-triangle packing](src/triangular.rs) for the LU strip
   driver in `gemm_f64.c`. Its current helper in `factor_f64.c` packs the
   diagonal and unused lanes too. Verify that only strict-lower coefficients
   affect the unit-diagonal solve, including partial eight-row panels.
2. Move outer block selection and traversal for blocked GEMM and LU updates
   to Rust. Keep grouped loads, ZA transposes and tile arithmetic together
   inside streaming calls. Measure the cost of each extra streaming transition.
3. Consolidate the repeated macOS feature probes behind a single checked
   interface. Keep CPU topology policy separate from the OS queries.

[FP32 packing](src/packing.rs), [LU panel pivoting](src/lu.rs) and
[triangular preparation](src/triangular.rs) forbid unsafe Rust. The
[fixed-size transpose](src/transpose.rs) isolates NEON intrinsics.
Run `cargo test -p blas-rust-sme --all-features` for the Rust layout checks.
Also compare padded, partial and full tiles against portable Rust on supported
Apple hardware before drawing conclusions about native correctness or timing.
