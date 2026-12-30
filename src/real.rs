#[inline]
fn nrm2_f32<'a>(values: impl IntoIterator<Item = &'a f32>) -> f32 {
    // All finite f32 squares and their sum over an addressable slice
    // fit in f64. Widening also preserves small terms in long reductions.
    let mut sum = 0.;
    for &value in values {
        if !value.is_finite() {
            return value.abs();
        }
        let value = f64::from(value);
        sum += value * value;
    }
    sum.sqrt() as f32
}

// FP64 still needs scaling to protect intermediate squares.
macro_rules! real_norm {
    ($ty:ty, $values:expr) => {{
        let mut scale: $ty = 0.0;
        let mut sum_squares: $ty = 1.0;

        for value in $values {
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
    }};
}

#[inline]
fn nrm2_f64<'a>(values: impl IntoIterator<Item = &'a f64>) -> f64 {
    real_norm!(f64, values)
}

macro_rules! sum_squares {
    ($method:ident, $ty:ty) => {
        #[inline]
        fn $method(values: &[$ty]) -> f64 {
            use wide::f64x2;
            let (blocks, tail) = values.as_chunks::<8>();
            let mut s0 = f64x2::ZERO;
            let mut s1 = f64x2::ZERO;
            let mut s2 = f64x2::ZERO;
            let mut s3 = f64x2::ZERO;
            for &[a, b, c, d, e, f, g, h] in blocks {
                let x0 = f64x2::new([f64::from(a), f64::from(b)]);
                let x1 = f64x2::new([f64::from(c), f64::from(d)]);
                let x2 = f64x2::new([f64::from(e), f64::from(f)]);
                let x3 = f64x2::new([f64::from(g), f64::from(h)]);
                s0 += x0 * x0;
                s1 += x1 * x1;
                s2 += x2 * x2;
                s3 += x3 * x3;
            }
            let [lo, hi] = ((s0 + s1) + (s2 + s3)).to_array();
            tail.iter().fold(lo + hi, |s, &x| {
                let x = f64::from(x);
                s + x * x
            })
        }
    };
}

sum_squares!(sum_squares_f32, f32);
sum_squares!(sum_squares_f64, f64);

#[inline]
fn nrm2_f32_slice(values: &[f32]) -> f32 {
    if values.len() >= 32 {
        let sum = sum_squares_f32(values);
        if sum.is_finite() {
            return sum.sqrt() as f32;
        }
    }
    nrm2_f32(values)
}

#[inline]
fn nrm2_f64_slice(values: &[f64]) -> f64 {
    if values.len() >= 8 {
        let sum = sum_squares_f64(values);
        // Fall back when the unscaled sum overflowed or subnormal squares
        // could contribute more than a rounding unit to the sum.
        if sum.is_finite() && sum >= f64::MIN_POSITIVE * values.len() as f64 {
            return sum.sqrt();
        }
    }
    nrm2_f64(values)
}

macro_rules! real_level1 {
    ($module:ident, $ty:ty, $norm:ident, $norm_slice:ident, $axpy:path, $dot:path, $asum:path, $iamax:ident, $strided_iamax:path, $scal:path, {$($mixed:item)*}) => {
        #[doc = concat!("Real BLAS-1 operations for `", stringify!($ty), "` values.")]
        pub(crate) mod $module {
            use crate::LengthMismatch;
            use crate::{Strided, StridedMut};

            impl crate::Vector for [$ty] {
                type Scalar = $ty;
                type Real = $ty;
                #[inline]
                fn norm(&self) -> $ty {
                    super::$norm_slice(self)
                }
                #[inline]
                fn abs_sum(&self) -> $ty {
                    let x = self;
                    $asum(x)
                }
                #[inline]
                fn max_abs_index(&self) -> Option<usize> {
                    let x = self;
                    crate::simd::$iamax::<1>(x)
                }
                #[inline]
                fn dot(&self, other: &Self) -> Result<$ty, LengthMismatch> {
                    let x = self;
                    let y = other;
                    crate::check_lengths(x.len(), y.len())?;
                    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
                    if let Some(cpu) = crate::backend::x86::vector_cpu(x) {
                        return Ok(<$ty as blas_rust_x86::Real>::dot(cpu, x, y));
                    }
                    Ok($dot(x, y))
                }
            }

            impl crate::Vector for Strided<'_, $ty> {
                type Scalar = $ty;
                type Real = $ty;
                #[inline]
                fn norm(&self) -> $ty {
                    if let Some(x) = self.as_slice() {
                        return crate::Vector::norm(x);
                    }
                    super::$norm(self.iter())
                }
                #[inline]
                fn abs_sum(&self) -> $ty {
                    if let Some(x) = self.as_slice() {
                        return $asum(x);
                    }
                    self.iter().fold(0.0, |sum, value| sum + value.abs())
                }
                #[inline]
                fn max_abs_index(&self) -> Option<usize> {
                    $strided_iamax(self)
                }
                #[inline]
                fn dot(&self, other: &Self) -> Result<$ty, LengthMismatch> {
                    if let (Some(x), Some(y)) = (self.as_slice(), other.as_slice()) {
                        return crate::Vector::dot(x, y);
                    }
                    crate::check_lengths(self.len(), other.len())?;
                    let mut sum: $ty = 0.0;
                    if let ((x, 2), (y, 2)) = (self.storage(), other.storage()) {
                        let end = x.len().min(y.len()) / 8 * 8;
                        let (x, x_tail) = x.split_at(end);
                        let (y, y_tail) = y.split_at(end);
                        for (x, y) in x.as_chunks::<8>().0.iter().zip(y.as_chunks::<8>().0) {
                            sum += x[0] * y[0];
                            sum += x[2] * y[2];
                            sum += x[4] * y[4];
                            sum += x[6] * y[6];
                        }
                        for (x, y) in x_tail.iter().step_by(2).zip(y_tail.iter().step_by(2)) {
                            sum += *x * *y;
                        }
                        return Ok(sum);
                    }
                    for (xi, yi) in self.iter().zip(other.iter()) {
                        sum += *xi * *yi;
                    }
                    Ok(sum)
                }
            }

            impl crate::VectorMut for [$ty] {
                type Scalar = $ty;
                type Source<'a> = [$ty];
                type Other<'a> = [$ty];
                #[inline]
                fn scale(&mut self, alpha: $ty) -> () {
                    let x = self;
                    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
                    if let Some(cpu) = crate::backend::x86::vector_cpu(x) {
                        return <$ty as blas_rust_x86::Real>::update(cpu, alpha, None, x);
                    }
                    $scal(alpha, x);
                }
                #[inline]
                fn add_scaled<'a>(&mut self, alpha: $ty, source: &(impl AsRef<Self::Source<'a>> + ?Sized)) -> Result<(), LengthMismatch> {
                    let x = source.as_ref();
                    let y = self;
                    crate::check_lengths(x.len(), y.len())?;
                    if alpha == 0.0 {
                        return Ok(());
                    }
                    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
                    if let Some(cpu) = crate::backend::x86::vector_cpu(x) {
                        <$ty as blas_rust_x86::Real>::update(cpu, alpha, Some(x), y);
                        return Ok(());
                    }
                    $axpy(alpha, x, y);
                    Ok(())
                }
                #[inline]
                fn swap_with<'a>(&mut self, other: &mut (impl AsMut<Self::Other<'a>> + ?Sized)) -> Result<(), LengthMismatch> {
                    let x = self;
                    let y = other.as_mut();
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
            }

            impl crate::VectorMut for StridedMut<'_, $ty> {
                type Scalar = $ty;
                type Source<'a> = Strided<'a, $ty>;
                type Other<'a> = StridedMut<'a, $ty>;
                #[inline]
                fn scale(&mut self, alpha: $ty) -> () {
                    if let Some(x) = self.unit_stride_data_mut() {
                        return crate::VectorMut::scale(x, alpha);
                    }
                    if self.update_stride_two_or_four(|xi| *xi *= alpha) {
                        return;
                    }
                    for xi in self.iter_mut() {
                        *xi *= alpha;
                    }
                }
                #[inline]
                fn add_scaled<'a>(&mut self, alpha: $ty, source: &(impl AsRef<Self::Source<'a>> + ?Sized)) -> Result<(), LengthMismatch> {
                    let x = source.as_ref();
                    crate::check_lengths(x.len(), self.len())?;
                    if alpha == 0.0 {
                        return Ok(());
                    }
                    if let Some((x, y)) = self.elementwise_slices(x) {
                        return crate::VectorMut::add_scaled(y, alpha, x);
                    }
                    if self.update_pair_stride_two_or_four(x, |xi, yi| *yi += alpha * *xi) {
                        return Ok(());
                    }
                    for (xi, yi) in x.iter().zip(self.iter_mut()) {
                        *yi += alpha * *xi;
                    }
                    Ok(())
                }
                #[inline]
                fn swap_with<'a>(&mut self, other: &mut (impl AsMut<Self::Other<'a>> + ?Sized)) -> Result<(), LengthMismatch> {
                    let y = other.as_mut();
                    crate::check_lengths(self.len(), y.len())?;
                    if let Some((x, y)) = self.elementwise_slices_mut(y) {
                        x.swap_with_slice(y);
                        return Ok(());
                    }
                    for (xi, yi) in self.iter_mut().zip(y.iter_mut()) {
                        std::mem::swap(xi, yi);
                    }
                    Ok(())
                }
            }

            /// Applies a plane rotation: `x'=c*x+s*y`, `y'=c*y-s*x`.
            #[inline]
            pub fn rot(c: $ty, s: $ty, x: &mut [$ty], y: &mut [$ty]) -> Result<(), LengthMismatch> {
                crate::check_lengths(x.len(), y.len())?;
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
                mut x: StridedMut<'_, $ty>,
                mut y: StridedMut<'_, $ty>,
            ) -> Result<(), LengthMismatch> {
                if let Some((x, y)) = x.elementwise_slices_mut(&mut y) {
                    return rot(c, s, x, y);
                }
                crate::check_lengths(x.len(), y.len())?;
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
            pub fn rotg(a: $ty, b: $ty) -> crate::rotation::RealGivens<$ty> {
                if b == 0.0 {
                    return crate::rotation::RealGivens {
                        r: a,
                        z: 0.0,
                        c: 1.0,
                        s: 0.0,
                    };
                }
                if a == 0.0 {
                    return crate::rotation::RealGivens {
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
                crate::rotation::RealGivens { r, z, c, s }
            }

            /// Applies a full modified Givens matrix to two vectors.
            #[inline]
            pub fn rotm(
                rotation: crate::rotation::ModifiedRotation<$ty>,
                x: &mut [$ty],
                y: &mut [$ty],
            ) -> Result<(), LengthMismatch> {
                crate::check_lengths(x.len(), y.len())?;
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
                rotation: crate::rotation::ModifiedRotation<$ty>,
                mut x: StridedMut<'_, $ty>,
                mut y: StridedMut<'_, $ty>,
            ) -> Result<(), LengthMismatch> {
                if let Some((x, y)) = x.elementwise_slices_mut(&mut y) {
                    return rotm(rotation, x, y);
                }
                crate::check_lengths(x.len(), y.len())?;
                for (x, y) in x.iter_mut().zip(y.iter_mut()) {
                    let old_x = *x;
                    let old_y = *y;
                    *x = rotation.h11 * old_x + rotation.h12 * old_y;
                    *y = rotation.h21 * old_x + rotation.h22 * old_y;
                }
                Ok(())
            }

            /// Generates a modified Givens rotation and its updated scalars.
            ///
            /// Non-finite inputs, or an invalid scale before rescaling, return
            /// zero scalars and a zero transform.
            #[inline]
            pub fn rotmg(d1: $ty, d2: $ty, x1: $ty, y1: $ty) -> crate::rotation::RotmgResult<$ty> {
                const ZERO_RESULT: crate::rotation::RotmgResult<$ty> = crate::rotation::RotmgResult {
                    d1: 0.0,
                    d2: 0.0,
                    x1: 0.0,
                    rotation: crate::rotation::ModifiedRotation {
                        h11: 0.0,
                        h12: 0.0,
                        h21: 0.0,
                        h22: 0.0,
                    },
                };

                if d1 < 0.0 || !d1.is_finite() || !d2.is_finite() || !x1.is_finite() || !y1.is_finite() {
                    return ZERO_RESULT;
                }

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

                let p2 = d2 * y1;
                if p2 == 0.0 {
                    return crate::rotation::RotmgResult {
                        d1,
                        d2,
                        x1,
                        rotation: crate::rotation::ModifiedRotation {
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
                        return ZERO_RESULT;
                    }
                    d1 /= u;
                    d2 /= u;
                    x1 *= u;
                } else if q2 < 0.0 {
                    return ZERO_RESULT;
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

                // Rescaling moves a finite, nonnegative d1 and a finite |d2|
                // toward the required range. Invalid scales cannot make progress.
                if d1 < 0.0 || !d1.is_finite() || !d2.is_finite() {
                    return ZERO_RESULT;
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
                crate::rotation::RotmgResult {
                    d1,
                    d2,
                    x1,
                    rotation: crate::rotation::ModifiedRotation {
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
    nrm2_f32,
    nrm2_f32_slice,
    crate::simd::axpy_f32,
    crate::simd::dot_f32,
    crate::simd::asum_f32,
    iamax_f32,
    crate::simd::strided_iamax_f32,
    crate::simd::scal_f32,
    {
        /// Computes a single-precision dot product with double-precision accumulation.
        #[inline]
        pub fn sdsdot(alpha: f32, x: &[f32], y: &[f32]) -> Result<f32, LengthMismatch> {
            crate::check_lengths(x.len(), y.len())?;
            Ok(crate::simd::mixed_dot(f64::from(alpha), x, y) as f32)
        }

        /// Strided variant of [`sdsdot`].
        #[inline]
        pub fn sdsdot_strided(
            alpha: f32,
            x: Strided<'_, f32>,
            y: Strided<'_, f32>,
        ) -> Result<f32, LengthMismatch> {
            if let (Some(x), Some(y)) = (x.as_slice(), y.as_slice()) {
                return sdsdot(alpha, x, y);
            }
            crate::check_lengths(x.len(), y.len())?;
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
    nrm2_f64,
    nrm2_f64_slice,
    crate::simd::axpy_f64,
    crate::simd::dot_f64,
    crate::simd::asum_f64,
    iamax_f64,
    crate::simd::strided_iamax_f64,
    crate::simd::scal_f64,
    {
        /// Computes a double-precision dot product from single-precision vectors.
        #[inline]
        pub fn dsdot(x: &[f32], y: &[f32]) -> Result<f64, LengthMismatch> {
            crate::check_lengths(x.len(), y.len())?;
            Ok(crate::simd::mixed_dot(0.0, x, y))
        }

        /// Strided variant of [`dsdot`].
        #[inline]
        pub fn dsdot_strided(
            x: Strided<'_, f32>,
            y: Strided<'_, f32>,
        ) -> Result<f64, LengthMismatch> {
            if let (Some(x), Some(y)) = (x.as_slice(), y.as_slice()) {
                return dsdot(x, y);
            }
            crate::check_lengths(x.len(), y.len())?;
            let mut sum = 0.0;
            for (&x, &y) in x.iter().zip(y.iter()) {
                sum += f64::from(x) * f64::from(y);
            }
            Ok(sum)
        }
    }
);
