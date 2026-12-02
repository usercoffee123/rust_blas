#![forbid(unsafe_code)]

//! Safe BLAS Level-1 operations.
//!
//! The [`s`] and [`d`] modules provide single- and double-precision real
//! operations; [`c`] and [`z`] provide single- and double-precision complex
//! operations. Contiguous real kernels use portable SIMD where available.

mod simd;
mod strided;

pub mod complex;
use std::fmt;

pub use complex::{c, z, Complex32, Complex64};
pub use strided::{StrideError, Strided, StridedMut};

/// Error returned when two vectors have different lengths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LengthMismatch {
    /// Length of the first vector.
    pub x: usize,
    /// Length of the second vector.
    pub y: usize,
}

impl fmt::Display for LengthMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "vector lengths differ: x has length {}, y has length {}",
            self.x, self.y
        )
    }
}

impl std::error::Error for LengthMismatch {}

macro_rules! real_level1 {
    ($module:ident, $ty:ty, $axpy:path, $dot:path, $asum:path, $scal:path) => {
        #[doc = concat!("Real BLAS-1 operations for `", stringify!($ty), "` values.")]
        pub mod $module {
            use super::LengthMismatch;

            #[inline]
            fn check_vector_lengths(x: usize, y: usize) -> Result<(), LengthMismatch> {
                if x == y {
                    Ok(())
                } else {
                    Err(LengthMismatch { x, y })
                }
            }

            #[inline]
            fn check_lengths(x: &[$ty], y: &[$ty]) -> Result<(), LengthMismatch> {
                check_vector_lengths(x.len(), y.len())
            }

            /// Computes `y[i] += alpha * x[i]` for every element.
            #[inline]
            pub fn axpy(alpha: $ty, x: &[$ty], y: &mut [$ty]) -> Result<(), LengthMismatch> {
                check_lengths(x, y)?;
                if alpha == 0.0 {
                    return Ok(());
                }
                $axpy(alpha, x, y);
                Ok(())
            }

            /// Copies all elements from `x` into `y`.
            #[inline]
            pub fn copy(x: &[$ty], y: &mut [$ty]) -> Result<(), LengthMismatch> {
                check_lengths(x, y)?;
                y.copy_from_slice(x);
                Ok(())
            }

            /// Returns the dot product of `x` and `y`.
            #[inline]
            pub fn dot(x: &[$ty], y: &[$ty]) -> Result<$ty, LengthMismatch> {
                check_lengths(x, y)?;
                Ok($dot(x, y))
            }

            /// Returns the sum of the absolute values of `x`.
            #[inline]
            pub fn asum(x: &[$ty]) -> $ty {
                $asum(x)
            }

            /// Returns the index of the first element with maximum absolute value.
            ///
            /// Returns `None` for an empty slice.
            #[inline]
            pub fn iamax(x: &[$ty]) -> Option<usize> {
                let (&first, rest) = x.split_first()?;
                let mut best_index = 0;
                let mut best_value = first.abs();
                for (index, value) in rest.iter().enumerate() {
                    let value = value.abs();
                    if value > best_value {
                        best_index = index + 1;
                        best_value = value;
                    }
                }
                Some(best_index)
            }

            /// Multiplies every element of `x` by `alpha`.
            #[inline]
            pub fn scal(alpha: $ty, x: &mut [$ty]) {
                $scal(alpha, x);
            }

            /// Swaps corresponding elements of `x` and `y`.
            #[inline]
            pub fn swap(x: &mut [$ty], y: &mut [$ty]) -> Result<(), LengthMismatch> {
                if x.len() != y.len() {
                    return Err(LengthMismatch {
                        x: x.len(),
                        y: y.len(),
                    });
                }
                for (xi, yi) in x.iter_mut().zip(y.iter_mut()) {
                    std::mem::swap(xi, yi);
                }
                Ok(())
            }

            /// Returns the Euclidean norm of `x`, using scaled accumulation.
            ///
            /// Scaling avoids intermediate overflow or underflow for finite
            /// inputs whose final norm is representable.
            #[inline]
            pub fn nrm2(x: &[$ty]) -> $ty {
                let mut scale: $ty = 0.0;
                let mut sum_squares: $ty = 1.0;

                for value in x {
                    let value = value.abs();
                    if value.is_nan() || value.is_infinite() {
                        return value;
                    }
                    if value != 0.0 {
                        if scale < value {
                            let ratio = scale / value;
                            sum_squares = 1.0 + sum_squares * ratio * ratio;
                            scale = value;
                        } else {
                            let ratio = value / scale;
                            sum_squares += ratio * ratio;
                        }
                    }
                }

                if scale == 0.0 {
                    0.0
                } else {
                    scale * sum_squares.sqrt()
                }
            }

            /// Adds a positive-stride vector `x` into `y`.
            #[inline]
            pub fn axpy_strided(
                alpha: $ty,
                x: crate::Strided<'_, $ty>,
                mut y: crate::StridedMut<'_, $ty>,
            ) -> Result<(), LengthMismatch> {
                check_vector_lengths(x.len(), y.len())?;
                if alpha == 0.0 {
                    return Ok(());
                }
                for (xi, yi) in x.iter().zip(y.iter_mut()) {
                    *yi += alpha * *xi;
                }
                Ok(())
            }

            /// Copies a positive-stride vector `x` into `y`.
            #[inline]
            pub fn copy_strided(
                x: crate::Strided<'_, $ty>,
                mut y: crate::StridedMut<'_, $ty>,
            ) -> Result<(), LengthMismatch> {
                check_vector_lengths(x.len(), y.len())?;
                for (xi, yi) in x.iter().zip(y.iter_mut()) {
                    *yi = *xi;
                }
                Ok(())
            }

            /// Returns the dot product of two positive-stride vectors.
            #[inline]
            pub fn dot_strided(
                x: crate::Strided<'_, $ty>,
                y: crate::Strided<'_, $ty>,
            ) -> Result<$ty, LengthMismatch> {
                check_vector_lengths(x.len(), y.len())?;
                let mut sum: $ty = 0.0;
                for (xi, yi) in x.iter().zip(y.iter()) {
                    sum += *xi * *yi;
                }
                Ok(sum)
            }

            /// Returns the sum of absolute values in a positive-stride vector.
            #[inline]
            pub fn asum_strided(x: crate::Strided<'_, $ty>) -> $ty {
                x.iter().fold(0.0, |sum, value| sum + value.abs())
            }

            /// Returns the index of the first largest absolute value.
            #[inline]
            pub fn iamax_strided(x: crate::Strided<'_, $ty>) -> Option<usize> {
                let mut iter = x.iter().copied().enumerate();
                let (mut best_index, first) = iter.next()?;
                let mut best_value = first.abs();
                for (index, value) in iter {
                    let value = value.abs();
                    if value > best_value {
                        best_index = index;
                        best_value = value;
                    }
                }
                Some(best_index)
            }

            /// Scales every element in a positive-stride vector.
            #[inline]
            pub fn scal_strided(alpha: $ty, mut x: crate::StridedMut<'_, $ty>) {
                for xi in x.iter_mut() {
                    *xi *= alpha;
                }
            }

            /// Swaps two positive-stride vectors.
            #[inline]
            pub fn swap_strided(
                mut x: crate::StridedMut<'_, $ty>,
                mut y: crate::StridedMut<'_, $ty>,
            ) -> Result<(), LengthMismatch> {
                check_vector_lengths(x.len(), y.len())?;
                for (xi, yi) in x.iter_mut().zip(y.iter_mut()) {
                    std::mem::swap(xi, yi);
                }
                Ok(())
            }

            /// Returns the Euclidean norm of a positive-stride vector.
            #[inline]
            pub fn nrm2_strided(x: crate::Strided<'_, $ty>) -> $ty {
                let mut scale: $ty = 0.0;
                let mut sum_squares: $ty = 1.0;
                for value in x.iter() {
                    let value = value.abs();
                    if value.is_nan() || value.is_infinite() {
                        return value;
                    }
                    if value != 0.0 {
                        if scale < value {
                            let ratio = scale / value;
                            sum_squares = 1.0 + sum_squares * ratio * ratio;
                            scale = value;
                        } else {
                            let ratio = value / scale;
                            sum_squares += ratio * ratio;
                        }
                    }
                }
                if scale == 0.0 {
                    0.0
                } else {
                    scale * sum_squares.sqrt()
                }
            }
        }
    };
}

real_level1!(
    s,
    f32,
    crate::simd::axpy_f32,
    crate::simd::dot_f32,
    crate::simd::asum_f32,
    crate::simd::scal_f32
);
real_level1!(
    d,
    f64,
    crate::simd::axpy_f64,
    crate::simd::dot_f64,
    crate::simd::asum_f64,
    crate::simd::scal_f64
);
