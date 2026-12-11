use crate::{d, s, LengthMismatch, Strided};

/// Read-only vector operations on slices and strided views.
///
/// Floating-point sums may group terms differently depending on the layout.
pub trait Vector {
    /// Type of each vector element.
    type Scalar;
    /// Real type used for norms and absolute sums.
    type Real;

    /// Euclidean length, scaled to avoid intermediate overflow and underflow.
    fn norm(&self) -> Self::Real;

    /// Dot product. For complex vectors, conjugates the first operand.
    fn dot(&self, other: &Self) -> Result<Self::Scalar, LengthMismatch>;

    /// Sum of absolute values. For complex elements, adds `|re| + |im|`.
    fn abs_sum(&self) -> Self::Real;

    /// First logical index of the largest absolute value, or `None` when empty.
    /// For complex elements, compares `|re| + |im|`.
    fn max_abs_index(&self) -> Option<usize>;
}

/// In-place vector operations on slices and mutable strided views.
pub trait VectorMut {
    /// Type of each vector element.
    type Scalar;
    /// Read-only input accepted by `add_scaled`.
    type Source<'a>: ?Sized;
    /// Mutable input accepted by `swap_with`.
    type Other<'a>: ?Sized;

    /// Multiplies every element by `factor`.
    fn scale(&mut self, factor: Self::Scalar);

    /// Computes `self += factor * source` in one pass.
    fn add_scaled<'a>(
        &mut self,
        factor: Self::Scalar,
        source: &(impl AsRef<Self::Source<'a>> + ?Sized),
    ) -> Result<(), LengthMismatch>;

    /// Swaps corresponding elements, checking lengths before mutation.
    fn swap_with<'a>(
        &mut self,
        other: &mut (impl AsMut<Self::Other<'a>> + ?Sized),
    ) -> Result<(), LengthMismatch>;
}

/// Extra operations on complex vectors.
pub trait ComplexVector {
    /// Type of each complex element.
    type Scalar;

    /// Dot product without conjugating either operand.
    fn dot_unconjugated(&self, other: &Self) -> Result<Self::Scalar, LengthMismatch>;
}

/// In-place scaling of complex vectors by a real number.
pub trait ComplexVectorMut {
    /// Type of the real multiplier.
    type Real;

    /// Multiplies both components of each complex element by `factor`.
    fn scale_real(&mut self, factor: Self::Real);
}

/// Higher-precision dot products on `f32` vectors.
pub trait PreciseDot {
    /// Multiplies and sums in double precision, returning an `f64`.
    fn dot_precise(&self, other: &Self) -> Result<f64, LengthMismatch>;

    /// Adds an offset and accumulates in double precision, rounding once to `f32`.
    fn dot_precise_with_offset(&self, other: &Self, offset: f32) -> Result<f32, LengthMismatch>;
}

impl PreciseDot for [f32] {
    #[inline]
    fn dot_precise(&self, other: &Self) -> Result<f64, LengthMismatch> {
        d::dsdot(self, other)
    }
    #[inline]
    fn dot_precise_with_offset(&self, other: &Self, offset: f32) -> Result<f32, LengthMismatch> {
        s::sdsdot(offset, self, other)
    }
}

impl PreciseDot for Strided<'_, f32> {
    #[inline]
    fn dot_precise(&self, other: &Self) -> Result<f64, LengthMismatch> {
        d::dsdot_strided(*self, *other)
    }
    #[inline]
    fn dot_precise_with_offset(&self, other: &Self, offset: f32) -> Result<f32, LengthMismatch> {
        s::sdsdot_strided(offset, *self, *other)
    }
}
