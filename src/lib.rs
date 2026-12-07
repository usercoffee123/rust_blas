#![forbid(unsafe_code)]

//! Safe, pure Rust BLAS vector and matrix operations.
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

//! # Matrix recipes
//!
//! ## Multiply repeatedly, with optional hardware acceleration
//!
//! Use [`MatrixRef::mul_mat_into`] for a one-off portable multiplication.
//! For repeated FP32 calls, a [`GemmWorkspace`] can choose SME if enabled
//! and available. Matrix dimensions always come from the row-major views.
//!
//! ```
//! use blas_rust::{GemmWorkspace, MatrixMut, MatrixRef};
//! let a = MatrixRef::new(&[1.0_f32, 2., 3., 4., 5., 6.], 2, 3)?;
//! let b = MatrixRef::new(&[1.0, 0., 0., 1., 1., 1.], 3, 2)?;
//! let mut c = [0.; 4];
//! let mut workspace = GemmWorkspace::prefer_sme();
//! workspace.multiply_into(a, b, MatrixMut::new(&mut c, 2, 2)?)?;
//! assert_eq!(c, [4., 5., 10., 11.]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Multiply with transpose or scaling
//!
//! The shape supplied to a view is its stored shape, before transpose.
//! Use [`GemmOptions`] for matrix products and [`GemvOptions`] for
//! matrix–vector products.
//!
//! ```
//! use blas_rust::{GemmOptions, MatrixMut, MatrixRef, Transpose};
//! let a = MatrixRef::new(&[1.0_f64, 2., 3., 4., 5., 6.], 2, 3)?;
//! let b = MatrixRef::new(&[1.0, 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1.], 4, 3)?;
//! let mut c = [1.; 8];
//! a.mul_mat_into_with(b, MatrixMut::new(&mut c, 2, 4)?, GemmOptions {
//!     op_b: Transpose::Transpose,
//!     alpha: 2.,
//!     beta: 1.,
//!     ..GemmOptions::default()
//! })?;
//! assert_eq!(c, [3., 5., 7., 13., 9., 11., 13., 31.]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Solve a triangular system in place
//!
//! For A × X = B, pass [`Side::Left`] and supply B as the mutable output.
//! [`Triangle`] describes the stored entries, before any transpose.
//!
//! ```
//! use blas_rust::{level3::trsm, Diagonal, MatrixMut, MatrixRef, Side, Transpose, Triangle};
//! let a = MatrixRef::new(&[2.0_f64, 1., 0., 3.], 2, 2)?;
//! let mut b = [5., 8., 11., 3., 6., 9.];
//! trsm(1., a, Transpose::None, Side::Left, Triangle::Upper,
//!      Diagonal::NonUnit, MatrixMut::new(&mut b, 2, 3)?)?;
//! assert_eq!(b, [2., 3., 4., 1., 2., 3.]);
//! # Ok::<(), blas_rust::MatrixError>(())
//! ```
//!
//! ## Use a strided vector
//!
//! Binary dot operations take the same view type on both sides. Wrap a
//! contiguous operand with a step of one when the other operand is strided.
//!
//! ```
//! use blas_rust::prelude::*;
//! let x = Strided::every(&[1.0_f64, 99., 2., 99., 3.], 2)?;
//! let y = Strided::every(&[4.0_f64, 5., 6.], 1)?;
//! assert_eq!(x.dot(&y)?, 32.);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod gemm;
pub mod level2;
pub mod level3;
pub mod matrix;
mod ops;
mod real;
mod simd;
mod strided;
mod workspace;

mod complex;
use std::fmt;

use complex::{c, z};
pub use complex::{Complex32, Complex64};
pub use matrix::{
    Diagonal, MatrixError, MatrixMut, MatrixRef, MatrixScalar, Side, Transpose, Triangle,
};
#[cfg(feature = "sme2-gemv")]
pub use ops::GemvBackend;
pub use ops::{GemmOptions, GemvOptions, OperationError};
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
pub use workspace::{GemmBackend, GemmWorkspace};

/// Import the vector methods and types used in typical applications.
pub mod prelude {
    pub use crate::{
        Complex32, Complex64, ComplexVector, ComplexVectorMut, Diagonal, GemmOptions,
        GemmWorkspace, GemvOptions, MatrixMut, MatrixRef, PreciseDot, Side, Strided, StridedMut,
        Transpose, Triangle, Vector, VectorMut,
    };
}

/// Explicit opt-in API for the Apple Silicon Arm SME backend.
#[cfg(feature = "sme")]
pub use blas_rust_sme as sme;
