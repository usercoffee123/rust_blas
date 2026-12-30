use std::fmt;

macro_rules! complex_type {
    ($name:ident, $real:ty) => {
        /// A complex scalar with public real and imaginary components.
        #[repr(C)]
        #[cfg_attr(
            all(feature = "x86", target_arch = "x86_64"),
            derive(bytemuck::Pod, bytemuck::Zeroable)
        )]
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
    ($module:ident, $complex:ident, $real:ty, $iamax:ident, $strided_iamax:path, $asum:path, $dot:path, $axpy:path) => {
        #[doc = concat!("Complex BLAS-1 operations for `", stringify!($complex), "` values.")]
        pub(crate) mod $module {
            use super::$complex;
            use crate::{LengthMismatch, Strided, StridedMut};

            #[inline]
            fn dot_slice(x: &[$complex], y: &[$complex], conjugate: bool) -> $complex {
                // In long FP32 reductions, bound the number of additions per
                // lane and combine independent partial sums in double precision.
                if size_of::<$real>() == 4 && x.len() > 4096 {
                    let mut sum = [0f64; 2];
                    for (a, b) in x.chunks(4096).zip(y.chunks(4096)) {
                        let part = dot_block(a, b, conjugate);
                        sum[0] += f64::from(part.re);
                        sum[1] += f64::from(part.im);
                    }
                    return $complex::new(sum[0] as $real, sum[1] as $real);
                }
                dot_block(x, y, conjugate)
            }

            #[inline]
            fn dot_block(x: &[$complex], y: &[$complex], conjugate: bool) -> $complex {
                #[cfg(all(feature = "x86", target_arch = "x86_64"))]
                if let Some(cpu) = crate::backend::x86::vector_cpu(x) {
                    let [re, im] = <$real as blas_rust_x86::Real>::complex_dot(
                        cpu,
                        bytemuck::cast_slice(x),
                        bytemuck::cast_slice(y),
                        conjugate,
                    );
                    // Preserve the per-term fallback on overflow and non-finite inputs.
                    if re.is_finite() && im.is_finite() {
                        return $complex::new(re, im);
                    }
                }
                $dot(x, y, conjugate)
            }

            #[inline]
            fn add_scaled_pair(alpha: $complex, x: &$complex, y: &mut $complex) {
                *y = *y + alpha * *x;
            }

            #[inline]
            fn rotate_pair(c: $real, s: $real, x: &mut $complex, y: &mut $complex) {
                let old_x = *x;
                let old_y = *y;
                *x = $complex::new(c * old_x.re + s * old_y.re, c * old_x.im + s * old_y.im);
                *y = $complex::new(c * old_y.re - s * old_x.re, c * old_y.im - s * old_x.im);
            }

            #[inline]
            fn conjugate_multiply(x: $complex, y: $complex) -> $complex {
                $complex::new(x.re * y.re + x.im * y.im, x.re * y.im - x.im * y.re)
            }

            #[inline]
            fn sum_squares(values: &[$complex]) -> f64 {
                crate::simd::complex_sum_squares(values, |z| [f64::from(z.re), f64::from(z.im)])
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

            impl crate::Vector for [$complex] {
                type Scalar = $complex;
                type Real = $real;
                #[inline]
                fn norm(&self) -> $real {
                    if self.len() >= 4 {
                        let sum = sum_squares(self);
                        // In f64, tiny squares can underflow and large squares
                        // can overflow. The scaled loop also visits NaN and
                        // infinity in input order.
                        if sum.is_finite() && sum >= f64::MIN_POSITIVE * self.len() as f64 {
                            return sum.sqrt() as $real;
                        }
                    }
                    nrm2_values(self.iter().copied())
                }
                #[inline]
                fn abs_sum(&self) -> $real {
                    $asum(self)
                }
                #[inline]
                fn max_abs_index(&self) -> Option<usize> {
                    crate::simd::$iamax::<1>(self)
                }
                #[inline]
                fn dot(&self, other: &Self) -> Result<$complex, LengthMismatch> {
                    crate::check_lengths(self.len(), other.len())?;
                    if self.len() >= 32 && std::ptr::eq(self, other) {
                        let sum = sum_squares(self);
                        // A finite sum in the output precision also bounds
                        // each cross product, so the imaginary terms cancel.
                        if sum <= f64::from(<$real>::MAX) {
                            return Ok($complex::new(sum as $real, 0.0));
                        }
                    }
                    Ok(dot_slice(self, other, true))
                }
            }

            impl crate::ComplexVector for [$complex] {
                type Scalar = $complex;
                #[inline]
                fn dot_unconjugated(&self, other: &Self) -> Result<$complex, LengthMismatch> {
                    crate::check_lengths(self.len(), other.len())?;
                    Ok(dot_slice(self, other, false))
                }
            }

            impl crate::Vector for Strided<'_, $complex> {
                type Scalar = $complex;
                type Real = $real;
                #[inline]
                fn norm(&self) -> $real {
                    if let Some(x) = self.as_slice() {
                        return crate::Vector::norm(x);
                    }
                    if self.len() >= 4 {
                        // Iterate in logical order even for a negative stride.
                        let sum = crate::simd::strided_complex_sum_squares(self.iter(), |z| {
                            [f64::from(z.re), f64::from(z.im)]
                        });
                        if sum.is_finite() && sum >= f64::MIN_POSITIVE * self.len() as f64 {
                            return sum.sqrt() as $real;
                        }
                    }
                    nrm2_values(self.iter().copied())
                }
                #[inline]
                fn abs_sum(&self) -> $real {
                    if let Some(x) = self.as_slice() {
                        return $asum(x);
                    }
                    self.iter()
                        .map(|value| value.re.abs() + value.im.abs())
                        .sum()
                }
                #[inline]
                fn max_abs_index(&self) -> Option<usize> {
                    $strided_iamax(self)
                }
                #[inline]
                fn dot(&self, other: &Self) -> Result<$complex, LengthMismatch> {
                    if let (Some(x), Some(y)) = (self.as_slice(), other.as_slice()) {
                        return crate::Vector::dot(x, y);
                    }
                    crate::check_lengths(self.len(), other.len())?;
                    let mut sum = $complex::new(0.0, 0.0);
                    for (x, y) in self.iter().zip(other.iter()) {
                        sum = sum + conjugate_multiply(*x, *y);
                    }
                    Ok(sum)
                }
            }

            impl crate::ComplexVector for Strided<'_, $complex> {
                type Scalar = $complex;
                #[inline]
                fn dot_unconjugated(&self, other: &Self) -> Result<$complex, LengthMismatch> {
                    if let (Some(x), Some(y)) = (self.as_slice(), other.as_slice()) {
                        return crate::ComplexVector::dot_unconjugated(x, y);
                    }
                    crate::check_lengths(self.len(), other.len())?;
                    let mut sum = $complex::new(0.0, 0.0);
                    for (x, y) in self.iter().zip(other.iter()) {
                        sum = sum + *x * *y;
                    }
                    Ok(sum)
                }
            }

            impl crate::VectorMut for [$complex] {
                type Scalar = $complex;
                type Source<'a> = [$complex];
                type Other<'a> = [$complex];
                #[inline]
                fn scale(&mut self, alpha: $complex) {
                    for value in self {
                        *value = alpha * *value;
                    }
                }
                #[inline]
                fn add_scaled<'a>(
                    &mut self,
                    alpha: $complex,
                    source: &(impl AsRef<Self::Source<'a>> + ?Sized),
                ) -> Result<(), LengthMismatch> {
                    let x = source.as_ref();
                    let y = self;
                    crate::check_lengths(x.len(), y.len())?;
                    if alpha.re == 0.0 && alpha.im == 0.0 {
                        return Ok(());
                    }
                    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
                    if let Some(cpu) = crate::backend::x86::vector_cpu(x) {
                        <$real as blas_rust_x86::Real>::complex_update(
                            cpu,
                            [alpha.re, alpha.im],
                            bytemuck::cast_slice(x),
                            bytemuck::cast_slice_mut(y),
                            false,
                        );
                        return Ok(());
                    }
                    if x.len() >= 64 {
                        $axpy(alpha, x, y);
                    } else {
                        for (x, y) in x.iter().zip(y.iter_mut()) {
                            add_scaled_pair(alpha, x, y);
                        }
                    }
                    Ok(())
                }
                #[inline]
                fn swap_with<'a>(
                    &mut self,
                    other: &mut (impl AsMut<Self::Other<'a>> + ?Sized),
                ) -> Result<(), LengthMismatch> {
                    let x = self;
                    let y = other.as_mut();
                    crate::check_lengths(x.len(), y.len())?;
                    x.swap_with_slice(y);
                    Ok(())
                }
            }

            impl crate::ComplexVectorMut for [$complex] {
                type Real = $real;
                #[inline]
                fn scale_real(&mut self, alpha: $real) {
                    for value in self {
                        value.re *= alpha;
                        value.im *= alpha;
                    }
                }
            }

            impl crate::VectorMut for StridedMut<'_, $complex> {
                type Scalar = $complex;
                type Source<'a> = Strided<'a, $complex>;
                type Other<'a> = StridedMut<'a, $complex>;
                #[inline]
                fn scale(&mut self, alpha: $complex) {
                    if let Some(x) = self.unit_stride_data_mut() {
                        crate::VectorMut::scale(x, alpha);
                        return;
                    }
                    if self.update_stride_two_or_four(|value| *value = alpha * *value) {
                        return;
                    }
                    for value in self.iter_mut() {
                        *value = alpha * *value;
                    }
                }
                #[inline]
                fn add_scaled<'a>(
                    &mut self,
                    alpha: $complex,
                    source: &(impl AsRef<Self::Source<'a>> + ?Sized),
                ) -> Result<(), LengthMismatch> {
                    let x = source.as_ref();
                    if let Some((x, y)) = self.elementwise_slices(x) {
                        return crate::VectorMut::add_scaled(y, alpha, x);
                    }
                    crate::check_lengths(x.len(), self.len())?;
                    if alpha.re == 0.0 && alpha.im == 0.0 {
                        return Ok(());
                    }
                    if self.update_pair_stride_two_or_four(x, |x, y| add_scaled_pair(alpha, x, y)) {
                        return Ok(());
                    }
                    for (x, y) in x.iter().zip(self.iter_mut()) {
                        add_scaled_pair(alpha, x, y);
                    }
                    Ok(())
                }
                #[inline]
                fn swap_with<'a>(
                    &mut self,
                    other: &mut (impl AsMut<Self::Other<'a>> + ?Sized),
                ) -> Result<(), LengthMismatch> {
                    let y = other.as_mut();
                    crate::check_lengths(self.len(), y.len())?;
                    if let Some((x, y)) = self.elementwise_slices_mut(y) {
                        x.swap_with_slice(y);
                        return Ok(());
                    }
                    for (x, y) in self.iter_mut().zip(y.iter_mut()) {
                        std::mem::swap(x, y);
                    }
                    Ok(())
                }
            }

            impl crate::ComplexVectorMut for StridedMut<'_, $complex> {
                type Real = $real;
                #[inline]
                fn scale_real(&mut self, alpha: $real) {
                    if let Some(x) = self.unit_stride_data_mut() {
                        crate::ComplexVectorMut::scale_real(x, alpha);
                        return;
                    }
                    for value in self.iter_mut() {
                        value.re *= alpha;
                        value.im *= alpha;
                    }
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
                crate::check_lengths(x.len(), y.len())?;
                for (x, y) in x.iter_mut().zip(y.iter_mut()) {
                    rotate_pair(c, s, x, y);
                }
                Ok(())
            }

            /// Constructs the complex Givens rotation used by `crotg`/`zrotg`.
            #[inline]
            pub fn rotg(
                a: $complex,
                b: $complex,
            ) -> crate::rotation::ComplexGivens<$complex, $real> {
                let a_sq = a.re * a.re + a.im * a.im;
                let b_sq = b.re * b.re + b.im * b.im;
                let sum_sq = a_sq + b_sq;
                // Use unscaled sums only when both norms have normal
                // squared magnitudes and the combined square is finite.
                // Zero, extreme and non-finite inputs retain hypot semantics.
                if a_sq >= <$real>::MIN_POSITIVE
                    && b_sq >= <$real>::MIN_POSITIVE
                    && sum_sq.is_finite()
                {
                    return finish_givens(a, b, a_sq.sqrt(), sum_sq.sqrt());
                }
                let abs_a = a.re.hypot(a.im);
                let abs_b = b.re.hypot(b.im);
                if abs_b == 0.0 {
                    return crate::rotation::ComplexGivens {
                        r: a,
                        c: 1.0,
                        s: $complex::new(0.0, 0.0),
                    };
                }
                if abs_a == 0.0 {
                    return crate::rotation::ComplexGivens {
                        r: $complex::new(abs_b, 0.0),
                        c: 0.0,
                        s: $complex::new(b.re / abs_b, -b.im / abs_b),
                    };
                }
                finish_givens(a, b, abs_a, abs_a.hypot(abs_b))
            }

            #[inline]
            fn finish_givens(
                a: $complex,
                b: $complex,
                abs_a: $real,
                norm: $real,
            ) -> crate::rotation::ComplexGivens<$complex, $real> {
                let alpha = $complex::new(a.re / abs_a, a.im / abs_a);
                let s = alpha * b.conj();
                crate::rotation::ComplexGivens {
                    r: $complex::new(alpha.re * norm, alpha.im * norm),
                    c: abs_a / norm,
                    s: $complex::new(s.re / norm, s.im / norm),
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
                if let Some((x, y)) = x.elementwise_slices_mut(&mut y) {
                    return rot(c, s, x, y);
                }
                crate::check_lengths(x.len(), y.len())?;
                if x.update_mut_pair_stride_two_or_four(&mut y, |x, y| rotate_pair(c, s, x, y)) {
                    return Ok(());
                }
                for (x, y) in x.iter_mut().zip(y.iter_mut()) {
                    rotate_pair(c, s, x, y);
                }
                Ok(())
            }
        }
    };
}

complex_level1!(
    c,
    Complex32,
    f32,
    complex_iamax_f32,
    crate::simd::strided_complex_iamax_f32,
    crate::simd::complex_asum_f32,
    crate::simd::complex_dot_f32,
    crate::simd::complex_axpy_f32
);
complex_level1!(
    z,
    Complex64,
    f64,
    complex_iamax_f64,
    crate::simd::strided_complex_iamax_f64,
    crate::simd::complex_asum_f64,
    crate::simd::complex_vector_dot_f64,
    crate::simd::complex_axpy_f64
);
