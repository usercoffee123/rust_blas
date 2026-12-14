#![forbid(unsafe_code)]
#![doc = include_str!("../README.md")]

mod gemm;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod gemv;
pub mod lapack;
pub mod level2;
pub mod level3;
pub mod linalg;
pub mod matrix;
#[cfg(feature = "metal")]
mod metal;
#[cfg(feature = "ndarray")]
pub mod ndarray_adapter;
mod ops;
mod real;
mod simd;
mod strided;
mod workspace;

mod complex;
use std::fmt;

use complex::{c, z};
pub use complex::{Complex32, Complex64};
pub use linalg::LinearAlgebraWorkspace;
pub use matrix::{
    Diagonal, MatrixError, MatrixMut, MatrixOutput, MatrixRef, MatrixScalar, Side, Transpose,
    Triangle,
};
#[cfg(feature = "metal")]
pub use metal::{MetalGemmBackend, MetalRhs, MetalWorkspace};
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
    #[cfg(feature = "ndarray")]
    pub use crate::ndarray_adapter::{CopyPolicy, NdarrayWorkspace};
    #[cfg(feature = "metal")]
    pub use crate::MetalWorkspace;
    pub use crate::{
        Complex32, Complex64, ComplexVector, ComplexVectorMut, Diagonal, GemmOptions,
        GemmWorkspace, GemvOptions, LinearAlgebraWorkspace, MatrixMut, MatrixRef, PreciseDot, Side,
        Strided, StridedMut, Transpose, Triangle, Vector, VectorMut,
    };
}

/// Explicit opt-in API for the Apple Silicon Arm SME backend.
#[cfg(feature = "sme")]
pub use blas_rust_sme as sme;
