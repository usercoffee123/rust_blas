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
pub use strided::{StrideError, Strided, StridedMut, StridedMutIter};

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

/// Parameters and scalar outputs produced by a real `rotg` operation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RealGivens<T> {
    /// Resulting radius, written to the reference routine's input `a`.
    pub r: T,
    /// Auxiliary `z` value written to the reference routine's input `b`.
    pub z: T,
    /// Cosine.
    pub c: T,
    /// Sine.
    pub s: T,
}

/// Parameters and scalar outputs produced by a complex `rotg` operation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComplexGivens<C, T> {
    /// Resulting complex radius.
    pub r: C,
    /// Real cosine.
    pub c: T,
    /// Complex sine.
    pub s: C,
}

/// Full matrix representation of a modified Givens rotation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModifiedRotation<T> {
    /// Top-left matrix entry.
    pub h11: T,
    /// Top-right matrix entry.
    pub h12: T,
    /// Bottom-left matrix entry.
    pub h21: T,
    /// Bottom-right matrix entry.
    pub h22: T,
}

/// Updated scalars and transform returned by a `rotmg` operation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotmgResult<T> {
    /// Updated first scale.
    pub d1: T,
    /// Updated second scale.
    pub d2: T,
    /// Updated first vector component.
    pub x1: T,
    /// Full equivalent matrix for the modified rotation.
    pub rotation: ModifiedRotation<T>,
}

macro_rules! real_level1 {
    ($module:ident, $ty:ty, $axpy:path, $dot:path, $asum:path, $scal:path, {$($mixed:item)*}) => {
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

            /// Applies a plane rotation: `x'=c*x+s*y`, `y'=c*y-s*x`.
            #[inline]
            pub fn rot(c: $ty, s: $ty, x: &mut [$ty], y: &mut [$ty]) -> Result<(), LengthMismatch> {
                check_vector_lengths(x.len(), y.len())?;
                for (x, y) in x.iter_mut().zip(y.iter_mut()) {
                    let old_x = *x;
                    let old_y = *y;
                    *x = c * old_x + s * old_y;
                    *y = c * old_y - s * old_x;
                }
                Ok(())
            }

            /// Applies a plane rotation to strided vectors.
            #[inline]
            pub fn rot_strided(
                c: $ty,
                s: $ty,
                mut x: crate::StridedMut<'_, $ty>,
                mut y: crate::StridedMut<'_, $ty>,
            ) -> Result<(), LengthMismatch> {
                check_vector_lengths(x.len(), y.len())?;
                for (x, y) in x.iter_mut().zip(y.iter_mut()) {
                    let old_x = *x;
                    let old_y = *y;
                    *x = c * old_x + s * old_y;
                    *y = c * old_y - s * old_x;
                }
                Ok(())
            }

            /// Constructs a numerically scaled Givens rotation.
            #[inline]
            pub fn rotg(a: $ty, b: $ty) -> crate::RealGivens<$ty> {
                if b == 0.0 {
                    return crate::RealGivens {
                        r: a,
                        z: 0.0,
                        c: 1.0,
                        s: 0.0,
                    };
                }
                if a == 0.0 {
                    return crate::RealGivens {
                        r: b,
                        z: 1.0,
                        c: 0.0,
                        s: 1.0,
                    };
                }
                let abs_a = a.abs();
                let abs_b = b.abs();
                let sigma = if abs_a > abs_b { a.signum() } else { b.signum() };
                let r = sigma * a.hypot(b);
                let c = a / r;
                let s = b / r;
                let z = if abs_a > abs_b {
                    s
                } else if c != 0.0 {
                    1.0 / c
                } else {
                    1.0
                };
                crate::RealGivens { r, z, c, s }
            }

            /// Applies a full modified Givens matrix to two vectors.
            #[inline]
            pub fn rotm(
                rotation: crate::ModifiedRotation<$ty>,
                x: &mut [$ty],
                y: &mut [$ty],
            ) -> Result<(), LengthMismatch> {
                check_vector_lengths(x.len(), y.len())?;
                for (x, y) in x.iter_mut().zip(y.iter_mut()) {
                    let old_x = *x;
                    let old_y = *y;
                    *x = rotation.h11 * old_x + rotation.h12 * old_y;
                    *y = rotation.h21 * old_x + rotation.h22 * old_y;
                }
                Ok(())
            }

            /// Applies a full modified Givens matrix to strided vectors.
            #[inline]
            pub fn rotm_strided(
                rotation: crate::ModifiedRotation<$ty>,
                mut x: crate::StridedMut<'_, $ty>,
                mut y: crate::StridedMut<'_, $ty>,
            ) -> Result<(), LengthMismatch> {
                check_vector_lengths(x.len(), y.len())?;
                for (x, y) in x.iter_mut().zip(y.iter_mut()) {
                    let old_x = *x;
                    let old_y = *y;
                    *x = rotation.h11 * old_x + rotation.h12 * old_y;
                    *y = rotation.h21 * old_x + rotation.h22 * old_y;
                }
                Ok(())
            }

            /// Generates a modified Givens rotation and its updated scalars.
            #[inline]
            pub fn rotmg(d1: $ty, d2: $ty, x1: $ty, y1: $ty) -> crate::RotmgResult<$ty> {
                let gamma: $ty = 4096.0;
                let gamma_sq: $ty = 16_777_216.0;
                let reciprocal_gamma_sq: $ty = 1.0 / gamma_sq;
                let mut h11: $ty = 1.0;
                let mut h12: $ty = 0.0;
                let mut h21: $ty = 0.0;
                let mut h22: $ty = 1.0;
                let mut d1 = d1;
                let mut d2 = d2;
                let mut x1 = x1;

                if d1 < 0.0 {
                    return crate::RotmgResult {
                        d1: 0.0,
                        d2: 0.0,
                        x1: 0.0,
                        rotation: crate::ModifiedRotation {
                            h11: 0.0,
                            h12: 0.0,
                            h21: 0.0,
                            h22: 0.0,
                        },
                    };
                }

                let p2 = d2 * y1;
                if p2 == 0.0 {
                    return crate::RotmgResult {
                        d1,
                        d2,
                        x1,
                        rotation: crate::ModifiedRotation {
                            h11,
                            h12,
                            h21,
                            h22,
                        },
                    };
                }
                let p1 = d1 * x1;
                let q2 = p2 * y1;
                let q1 = p1 * x1;

                if q1.abs() > q2.abs() {
                    h21 = -y1 / x1;
                    h12 = p2 / p1;
                    let u = 1.0 - h12 * h21;
                    if u <= 0.0 {
                        return crate::RotmgResult {
                            d1: 0.0,
                            d2: 0.0,
                            x1: 0.0,
                            rotation: crate::ModifiedRotation {
                                h11: 0.0,
                                h12: 0.0,
                                h21: 0.0,
                                h22: 0.0,
                            },
                        };
                    }
                    d1 /= u;
                    d2 /= u;
                    x1 *= u;
                } else if q2 < 0.0 {
                    return crate::RotmgResult {
                        d1: 0.0,
                        d2: 0.0,
                        x1: 0.0,
                        rotation: crate::ModifiedRotation {
                            h11: 0.0,
                            h12: 0.0,
                            h21: 0.0,
                            h22: 0.0,
                        },
                    };
                } else {
                    h11 = p1 / p2;
                    h12 = 1.0;
                    h21 = -1.0;
                    h22 = x1 / y1;
                    let u = 1.0 + h11 * h22;
                    let old_d1 = d1;
                    d1 = d2 / u;
                    d2 = old_d1 / u;
                    x1 = y1 * u;
                }

                while d1 != 0.0 && (d1 <= reciprocal_gamma_sq || d1 >= gamma_sq) {
                    if d1 <= reciprocal_gamma_sq {
                        d1 *= gamma_sq;
                        x1 /= gamma;
                        h11 /= gamma;
                        h12 /= gamma;
                    } else {
                        d1 /= gamma_sq;
                        x1 *= gamma;
                        h11 *= gamma;
                        h12 *= gamma;
                    }
                }
                while d2 != 0.0 && (d2.abs() <= reciprocal_gamma_sq || d2.abs() >= gamma_sq) {
                    if d2.abs() <= reciprocal_gamma_sq {
                        d2 *= gamma_sq;
                        h21 /= gamma;
                        h22 /= gamma;
                    } else {
                        d2 /= gamma_sq;
                        h21 *= gamma;
                        h22 *= gamma;
                    }
                }
                crate::RotmgResult {
                    d1,
                    d2,
                    x1,
                    rotation: crate::ModifiedRotation {
                        h11,
                        h12,
                        h21,
                        h22,
                    },
                }
            }

            $($mixed)*
        }
    };
}

real_level1!(
    s,
    f32,
    crate::simd::axpy_f32,
    crate::simd::dot_f32,
    crate::simd::asum_f32,
    crate::simd::scal_f32,
    {
        /// Computes a single-precision dot product with double-precision accumulation.
        #[inline]
        pub fn sdsdot(alpha: f32, x: &[f32], y: &[f32]) -> Result<f32, LengthMismatch> {
            check_vector_lengths(x.len(), y.len())?;
            let mut sum = f64::from(alpha);
            for (&x, &y) in x.iter().zip(y) {
                sum += f64::from(x) * f64::from(y);
            }
            Ok(sum as f32)
        }

        /// Strided variant of [`sdsdot`].
        #[inline]
        pub fn sdsdot_strided(
            alpha: f32,
            x: crate::Strided<'_, f32>,
            y: crate::Strided<'_, f32>,
        ) -> Result<f32, LengthMismatch> {
            check_vector_lengths(x.len(), y.len())?;
            let mut sum = f64::from(alpha);
            for (&x, &y) in x.iter().zip(y.iter()) {
                sum += f64::from(x) * f64::from(y);
            }
            Ok(sum as f32)
        }
    }
);
real_level1!(
    d,
    f64,
    crate::simd::axpy_f64,
    crate::simd::dot_f64,
    crate::simd::asum_f64,
    crate::simd::scal_f64,
    {
        /// Computes a double-precision dot product from single-precision vectors.
        #[inline]
        pub fn dsdot(x: &[f32], y: &[f32]) -> Result<f64, LengthMismatch> {
            check_vector_lengths(x.len(), y.len())?;
            let mut sum = 0.0;
            for (&x, &y) in x.iter().zip(y) {
                sum += f64::from(x) * f64::from(y);
            }
            Ok(sum)
        }

        /// Strided variant of [`dsdot`].
        #[inline]
        pub fn dsdot_strided(
            x: crate::Strided<'_, f32>,
            y: crate::Strided<'_, f32>,
        ) -> Result<f64, LengthMismatch> {
            check_vector_lengths(x.len(), y.len())?;
            let mut sum = 0.0;
            for (&x, &y) in x.iter().zip(y.iter()) {
                sum += f64::from(x) * f64::from(y);
            }
            Ok(sum)
        }
    }
);
