use std::fmt;

macro_rules! complex_type {
    ($name:ident, $real:ty) => {
        /// A complex scalar with public real and imaginary components.
        #[repr(C)]
        #[derive(Debug, Clone, Copy, Default, PartialEq)]
        pub struct $name {
            /// Real component.
            pub re: $real,
            /// Imaginary component.
            pub im: $real,
        }

        impl $name {
            /// Creates a complex value from its real and imaginary components.
            #[inline]
            pub const fn new(re: $real, im: $real) -> Self {
                Self { re, im }
            }

            /// Returns the complex conjugate.
            #[inline]
            pub const fn conj(self) -> Self {
                Self {
                    re: self.re,
                    im: -self.im,
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{} + {}i", self.re, self.im)
            }
        }
    };
}

complex_type!(Complex32, f32);
complex_type!(Complex64, f64);

macro_rules! complex_level1 {
    ($module:ident, $complex:ident, $real:ty, $real_scal:ident) => {
        #[doc = concat!("Complex BLAS-1 operations for `", stringify!($complex), "` values.")]
        pub mod $module {
            use super::$complex;
            use crate::{LengthMismatch, Strided, StridedMut};

            #[inline]
            fn check_lengths(x: usize, y: usize) -> Result<(), LengthMismatch> {
                if x == y {
                    Ok(())
                } else {
                    Err(LengthMismatch { x, y })
                }
            }

            #[inline]
            fn multiply(x: $complex, y: $complex) -> $complex {
                $complex::new(x.re * y.re - x.im * y.im, x.re * y.im + x.im * y.re)
            }

            #[inline]
            fn conjugate_multiply(x: $complex, y: $complex) -> $complex {
                $complex::new(x.re * y.re + x.im * y.im, x.re * y.im - x.im * y.re)
            }

            #[inline]
            fn nrm2_values(values: impl IntoIterator<Item = $complex>) -> $real {
                let mut scale: $real = 0.0;
                let mut sum_squares: $real = 1.0;
                for value in values {
                    for component in [value.re.abs(), value.im.abs()] {
                        if component.is_nan() || component.is_infinite() {
                            return component;
                        }
                        if component != 0.0 {
                            if scale < component {
                                let ratio = scale / component;
                                sum_squares = 1.0 + sum_squares * ratio * ratio;
                                scale = component;
                            } else {
                                let ratio = component / scale;
                                sum_squares += ratio * ratio;
                            }
                        }
                    }
                }
                if scale == 0.0 {
                    0.0
                } else {
                    scale * sum_squares.sqrt()
                }
            }

            /// Computes `y[i] += alpha * x[i]`.
            #[inline]
            pub fn axpy(
                alpha: $complex,
                x: &[$complex],
                y: &mut [$complex],
            ) -> Result<(), LengthMismatch> {
                check_lengths(x.len(), y.len())?;
                if alpha.re == 0.0 && alpha.im == 0.0 {
                    return Ok(());
                }
                for (x, y) in x.iter().zip(y.iter_mut()) {
                    let product = multiply(alpha, *x);
                    y.re += product.re;
                    y.im += product.im;
                }
                Ok(())
            }

            /// Copies `x` into `y`.
            #[inline]
            pub fn copy(x: &[$complex], y: &mut [$complex]) -> Result<(), LengthMismatch> {
                check_lengths(x.len(), y.len())?;
                y.copy_from_slice(x);
                Ok(())
            }

            /// Returns the unconjugated complex dot product.
            #[inline]
            pub fn dotu(x: &[$complex], y: &[$complex]) -> Result<$complex, LengthMismatch> {
                check_lengths(x.len(), y.len())?;
                let mut sum = $complex::new(0.0, 0.0);
                for (x, y) in x.iter().zip(y) {
                    let product = multiply(*x, *y);
                    sum.re += product.re;
                    sum.im += product.im;
                }
                Ok(sum)
            }

            /// Returns the dot product with `x` conjugated.
            #[inline]
            pub fn dotc(x: &[$complex], y: &[$complex]) -> Result<$complex, LengthMismatch> {
                check_lengths(x.len(), y.len())?;
                let mut sum = $complex::new(0.0, 0.0);
                for (x, y) in x.iter().zip(y) {
                    let product = conjugate_multiply(*x, *y);
                    sum.re += product.re;
                    sum.im += product.im;
                }
                Ok(sum)
            }

            /// Returns the sum of `|re| + |im|` for each element.
            #[inline]
            pub fn asum(x: &[$complex]) -> $real {
                x.iter().map(|value| value.re.abs() + value.im.abs()).sum()
            }

            /// Returns the first index with maximum `|re| + |im|`.
            ///
            /// Returns `None` for an empty slice.
            #[inline]
            pub fn iamax(x: &[$complex]) -> Option<usize> {
                let (first, rest) = x.split_first()?;
                let mut best_index = 0;
                let mut best = first.re.abs() + first.im.abs();
                for (index, value) in rest.iter().enumerate() {
                    let magnitude = value.re.abs() + value.im.abs();
                    if magnitude > best {
                        best = magnitude;
                        best_index = index + 1;
                    }
                }
                Some(best_index)
            }

            /// Multiplies every element of `x` by `alpha`.
            #[inline]
            pub fn scal(alpha: $complex, x: &mut [$complex]) {
                for value in x {
                    *value = multiply(alpha, *value);
                }
            }

            /// Swaps corresponding elements of `x` and `y`.
            #[inline]
            pub fn swap(x: &mut [$complex], y: &mut [$complex]) -> Result<(), LengthMismatch> {
                check_lengths(x.len(), y.len())?;
                for (x, y) in x.iter_mut().zip(y.iter_mut()) {
                    std::mem::swap(x, y);
                }
                Ok(())
            }

            /// Returns the Euclidean norm of `x`.
            #[inline]
            pub fn nrm2(x: &[$complex]) -> $real {
                nrm2_values(x.iter().copied())
            }

            /// Scales complex elements by a real scalar (`csscal` or `zdscal`).
            #[inline]
            pub fn $real_scal(alpha: $real, x: &mut [$complex]) {
                for value in x {
                    value.re *= alpha;
                    value.im *= alpha;
                }
            }

            /// Applies a real-cosine, real-sine rotation to complex vectors.
            #[inline]
            pub fn rot(
                c: $real,
                s: $real,
                x: &mut [$complex],
                y: &mut [$complex],
            ) -> Result<(), LengthMismatch> {
                check_lengths(x.len(), y.len())?;
                for (x, y) in x.iter_mut().zip(y.iter_mut()) {
                    let old_x = *x;
                    let old_y = *y;
                    *x = $complex::new(c * old_x.re + s * old_y.re, c * old_x.im + s * old_y.im);
                    *y = $complex::new(c * old_y.re - s * old_x.re, c * old_y.im - s * old_x.im);
                }
                Ok(())
            }

            /// Constructs the complex Givens rotation used by `crotg`/`zrotg`.
            #[inline]
            pub fn rotg(a: $complex, b: $complex) -> crate::ComplexGivens<$complex, $real> {
                let abs_a = a.re.hypot(a.im);
                let abs_b = b.re.hypot(b.im);
                if abs_b == 0.0 {
                    return crate::ComplexGivens {
                        r: a,
                        c: 1.0,
                        s: $complex::new(0.0, 0.0),
                    };
                }
                if abs_a == 0.0 {
                    return crate::ComplexGivens {
                        r: $complex::new(abs_b, 0.0),
                        c: 0.0,
                        s: $complex::new(b.re / abs_b, -b.im / abs_b),
                    };
                }
                let norm = abs_a.hypot(abs_b);
                let alpha = $complex::new(a.re / abs_a, a.im / abs_a);
                let conjugate_b = $complex::new(b.re, -b.im);
                let s = multiply(alpha, conjugate_b);
                crate::ComplexGivens {
                    r: $complex::new(alpha.re * norm, alpha.im * norm),
                    c: abs_a / norm,
                    s: $complex::new(s.re / norm, s.im / norm),
                }
            }

            /// Computes `y[i] += alpha * x[i]` for positive-stride views.
            #[inline]
            pub fn axpy_strided(
                alpha: $complex,
                x: Strided<'_, $complex>,
                mut y: StridedMut<'_, $complex>,
            ) -> Result<(), LengthMismatch> {
                check_lengths(x.len(), y.len())?;
                if alpha.re == 0.0 && alpha.im == 0.0 {
                    return Ok(());
                }
                for (x, y) in x.iter().zip(y.iter_mut()) {
                    let product = multiply(alpha, *x);
                    y.re += product.re;
                    y.im += product.im;
                }
                Ok(())
            }

            /// Copies positive-stride view `x` into `y`.
            #[inline]
            pub fn copy_strided(
                x: Strided<'_, $complex>,
                mut y: StridedMut<'_, $complex>,
            ) -> Result<(), LengthMismatch> {
                check_lengths(x.len(), y.len())?;
                for (x, y) in x.iter().zip(y.iter_mut()) {
                    *y = *x;
                }
                Ok(())
            }

            /// Returns the unconjugated dot product of positive-stride views.
            #[inline]
            pub fn dotu_strided(
                x: Strided<'_, $complex>,
                y: Strided<'_, $complex>,
            ) -> Result<$complex, LengthMismatch> {
                check_lengths(x.len(), y.len())?;
                let mut sum = $complex::new(0.0, 0.0);
                for (x, y) in x.iter().zip(y.iter()) {
                    let product = multiply(*x, *y);
                    sum.re += product.re;
                    sum.im += product.im;
                }
                Ok(sum)
            }

            /// Returns the conjugated dot product of positive-stride views.
            #[inline]
            pub fn dotc_strided(
                x: Strided<'_, $complex>,
                y: Strided<'_, $complex>,
            ) -> Result<$complex, LengthMismatch> {
                check_lengths(x.len(), y.len())?;
                let mut sum = $complex::new(0.0, 0.0);
                for (x, y) in x.iter().zip(y.iter()) {
                    let product = conjugate_multiply(*x, *y);
                    sum.re += product.re;
                    sum.im += product.im;
                }
                Ok(sum)
            }

            /// Returns the sum of `|re| + |im|` for a positive-stride view.
            #[inline]
            pub fn asum_strided(x: Strided<'_, $complex>) -> $real {
                x.iter().map(|value| value.re.abs() + value.im.abs()).sum()
            }

            /// Returns the first index with maximum `|re| + |im|`.
            #[inline]
            pub fn iamax_strided(x: Strided<'_, $complex>) -> Option<usize> {
                let mut iter = x.iter().enumerate();
                let (mut best_index, first) = iter.next()?;
                let mut best = first.re.abs() + first.im.abs();
                for (index, value) in iter {
                    let magnitude = value.re.abs() + value.im.abs();
                    if magnitude > best {
                        best = magnitude;
                        best_index = index;
                    }
                }
                Some(best_index)
            }

            /// Multiplies each element in a positive-stride view by `alpha`.
            #[inline]
            pub fn scal_strided(alpha: $complex, mut x: StridedMut<'_, $complex>) {
                for value in x.iter_mut() {
                    *value = multiply(alpha, *value);
                }
            }

            /// Swaps two positive-stride views.
            #[inline]
            pub fn swap_strided(
                mut x: StridedMut<'_, $complex>,
                mut y: StridedMut<'_, $complex>,
            ) -> Result<(), LengthMismatch> {
                check_lengths(x.len(), y.len())?;
                for (x, y) in x.iter_mut().zip(y.iter_mut()) {
                    std::mem::swap(x, y);
                }
                Ok(())
            }

            /// Returns the Euclidean norm of a positive-stride view.
            #[inline]
            pub fn nrm2_strided(x: Strided<'_, $complex>) -> $real {
                nrm2_values(x.iter().copied())
            }

            /// Scales a positive-stride view by a real scalar.
            #[inline]
            pub fn scal_real_strided(alpha: $real, mut x: StridedMut<'_, $complex>) {
                for value in x.iter_mut() {
                    value.re *= alpha;
                    value.im *= alpha;
                }
            }

            /// Applies a real-cosine, real-sine rotation to strided complex vectors.
            #[inline]
            pub fn rot_strided(
                c: $real,
                s: $real,
                mut x: StridedMut<'_, $complex>,
                mut y: StridedMut<'_, $complex>,
            ) -> Result<(), LengthMismatch> {
                check_lengths(x.len(), y.len())?;
                for (x, y) in x.iter_mut().zip(y.iter_mut()) {
                    let old_x = *x;
                    let old_y = *y;
                    *x = $complex::new(c * old_x.re + s * old_y.re, c * old_x.im + s * old_y.im);
                    *y = $complex::new(c * old_y.re - s * old_x.re, c * old_y.im - s * old_x.im);
                }
                Ok(())
            }
        }
    };
}

complex_level1!(c, Complex32, f32, csscal);
complex_level1!(z, Complex64, f64, zdscal);
