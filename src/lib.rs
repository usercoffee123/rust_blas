#![forbid(unsafe_code)]

//! Safe BLAS Level-1 operations.
//!
//! Import the [`prelude`] to call methods like `norm`, `dot`, and `add_scaled`
//! on slices and strided views. Contiguous kernels use portable SIMD where available.
//!
//! ```
//! use blas_rust::prelude::*;
//!
//! let x = [1.0_f64, 2.0, 3.0];
//! let mut y = [4.0, 5.0, 6.0];
//! assert_eq!(x.dot(&y)?, 32.0);
//! y.add_scaled(2.0, &x)?;
//! assert_eq!(y, [6.0, 9.0, 12.0]);
//! # Ok::<(), blas_rust::LengthMismatch>(())
//! ```

mod real;
mod simd;
mod strided;

mod complex;
use std::fmt;

use complex::{c, z};
pub use complex::{Complex32, Complex64};
use real::{d, s};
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

#[inline]
fn check_lengths(x: usize, y: usize) -> Result<(), LengthMismatch> {
    if x == y {
        Ok(())
    } else {
        Err(LengthMismatch { x, y })
    }
}

pub mod rotation;
mod vector;
pub use vector::{ComplexVector, ComplexVectorMut, PreciseDot, Vector, VectorMut};

/// Import the vector methods and types used in typical applications.
pub mod prelude {
    pub use crate::{
        Complex32, Complex64, ComplexVector, ComplexVectorMut, PreciseDot, Strided, StridedMut,
        Vector, VectorMut,
    };
}
