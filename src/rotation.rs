//! Plane rotations and Givens transformations.

use crate::{LengthMismatch, StridedMut};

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

/// A scalar that supports a plane rotation and Givens construction.
pub trait RotationScalar: Sized {
    /// Real coefficient type.
    type Real;
    /// Result of constructing a Givens rotation.
    type Givens;

    #[doc(hidden)]
    fn build_givens(a: Self, b: Self) -> Self::Givens;
    #[doc(hidden)]
    fn rotate_slices(
        c: Self::Real,
        s: Self::Real,
        x: &mut [Self],
        y: &mut [Self],
    ) -> Result<(), LengthMismatch>;
    #[doc(hidden)]
    fn rotate_views(
        c: Self::Real,
        s: Self::Real,
        x: StridedMut<'_, Self>,
        y: StridedMut<'_, Self>,
    ) -> Result<(), LengthMismatch>;
}

/// Computes the Givens parameters for two scalars.
#[inline]
pub fn givens<T: RotationScalar>(a: T, b: T) -> T::Givens {
    T::build_givens(a, b)
}

/// Applies `x' = c*x + s*y` and `y' = c*y - s*x`.
#[inline]
pub fn rotate<T: RotationScalar>(
    c: T::Real,
    s: T::Real,
    x: &mut [T],
    y: &mut [T],
) -> Result<(), LengthMismatch> {
    T::rotate_slices(c, s, x, y)
}

/// Applies a plane rotation to strided vectors.
#[inline]
pub fn rotate_strided<T: RotationScalar>(
    c: T::Real,
    s: T::Real,
    x: StridedMut<'_, T>,
    y: StridedMut<'_, T>,
) -> Result<(), LengthMismatch> {
    T::rotate_views(c, s, x, y)
}

/// A real scalar that supports modified Givens transformations.
pub trait ModifiedRotationScalar: RotationScalar<Real = Self> {
    #[doc(hidden)]
    fn build_modified(d1: Self, d2: Self, x1: Self, y1: Self) -> RotmgResult<Self>;
    #[doc(hidden)]
    fn transform(
        rotation: ModifiedRotation<Self>,
        x: &mut [Self],
        y: &mut [Self],
    ) -> Result<(), LengthMismatch>;
    #[doc(hidden)]
    fn transform_views(
        rotation: ModifiedRotation<Self>,
        x: StridedMut<'_, Self>,
        y: StridedMut<'_, Self>,
    ) -> Result<(), LengthMismatch>;
}

/// Constructs a modified Givens rotation and returns the updated scalars.
///
/// For `f32` and `f64`, non-finite inputs or an invalid scale before
/// rescaling return zero scalars and a zero transform.
#[inline]
pub fn modified_givens<T: ModifiedRotationScalar>(d1: T, d2: T, x1: T, y1: T) -> RotmgResult<T> {
    T::build_modified(d1, d2, x1, y1)
}

impl<T: ModifiedRotationScalar> ModifiedRotation<T> {
    /// Applies the transformation to two vectors.
    #[inline]
    pub fn apply(self, x: &mut [T], y: &mut [T]) -> Result<(), LengthMismatch> {
        T::transform(self, x, y)
    }

    /// Applies the transformation to two strided vectors.
    #[inline]
    pub fn apply_strided(
        self,
        x: StridedMut<'_, T>,
        y: StridedMut<'_, T>,
    ) -> Result<(), LengthMismatch> {
        T::transform_views(self, x, y)
    }
}

macro_rules! rotation {
    ($module:ident, $scalar:ty, $real:ty, $result:ty) => {
        impl RotationScalar for $scalar {
            type Real = $real;
            type Givens = $result;
            #[inline]
            fn build_givens(a: Self, b: Self) -> Self::Givens {
                crate::$module::rotg(a, b)
            }
            #[inline]
            fn rotate_slices(
                c: $real,
                s: $real,
                x: &mut [Self],
                y: &mut [Self],
            ) -> Result<(), LengthMismatch> {
                crate::$module::rot(c, s, x, y)
            }
            #[inline]
            fn rotate_views(
                c: $real,
                s: $real,
                x: StridedMut<'_, Self>,
                y: StridedMut<'_, Self>,
            ) -> Result<(), LengthMismatch> {
                crate::$module::rot_strided(c, s, x, y)
            }
        }
    };
}

macro_rules! modified {
    ($module:ident, $ty:ty) => {
        impl ModifiedRotationScalar for $ty {
            #[inline]
            fn build_modified(d1: Self, d2: Self, x1: Self, y1: Self) -> RotmgResult<Self> {
                crate::$module::rotmg(d1, d2, x1, y1)
            }
            #[inline]
            fn transform(
                rotation: ModifiedRotation<Self>,
                x: &mut [Self],
                y: &mut [Self],
            ) -> Result<(), LengthMismatch> {
                crate::$module::rotm(rotation, x, y)
            }
            #[inline]
            fn transform_views(
                rotation: ModifiedRotation<Self>,
                x: StridedMut<'_, Self>,
                y: StridedMut<'_, Self>,
            ) -> Result<(), LengthMismatch> {
                crate::$module::rotm_strided(rotation, x, y)
            }
        }
    };
}

use crate::{Complex32, Complex64};
rotation!(s, f32, f32, RealGivens<f32>);
rotation!(d, f64, f64, RealGivens<f64>);
rotation!(c, Complex32, f32, ComplexGivens<Complex32, f32>);
rotation!(z, Complex64, f64, ComplexGivens<Complex64, f64>);
modified!(s, f32);
modified!(d, f64);
