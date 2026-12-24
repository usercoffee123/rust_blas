//! Portable kernels and compile-time CPU tuning.

pub(crate) mod gemm;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) mod gemv;
pub(crate) mod simd;

/// The AArch64 portable kernels use NEON SIMD and tuned panel sizes.
pub(crate) const NEON: bool = cfg!(all(target_arch = "aarch64", target_feature = "neon"));
