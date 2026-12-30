#![forbid(unsafe_code)]
//! Safe Rust vector and matrix operations on slices.
//!
//! Matrices use checked row-major views. The element type selects the precision.
//!
//! | Task | Start with |
//! | --- | --- |
//! | Dot product or norm | [`Vector::dot`], [`Vector::norm`] |
//! | Matrix multiplication | [`linalg::matmul`] or [`MatrixRef::mul_mat_into`] |
//! | Solve a square system | [`linalg::solve`] |
//! | Solve repeatedly with the same matrix | [`linalg::lu_factor`] |
//! | Multiply and solve a banded system | [`BandedMatrixRef`], [`linalg::banded_lu_factor`] |
//! | Fit a least-squares solution | [`linalg::least_squares`] |
//! | Compute a thin SVD | [`linalg::svd`] |
//! | Reuse GEMM buffers and select a backend | [`GemmWorkspace`] |
//! | Reuse scratch for dense BLAS and LAPACK | [`LinearAlgebraWorkspace`] |
//! | Work with triangular, symmetric, banded, or packed storage | [`level2`], [`level3`], [`lapack`] |
//!
//! Use [`MatrixRef::new`] for contiguous inputs, [`MatrixRef::with_stride`] for
//! padded rows, and [`MatrixMut`] for explicitly shaped outputs. Use [`Strided`]
//! for vectors with gaps or a negative stride. Enable the `ndarray` feature
//! to use borrowed array views with `NdarrayWorkspace`.
//!
//! # Solve a square system
//!
//! ```
//! use blas_rust::{linalg, MatrixRef};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let a = MatrixRef::new(&[2.0_f64, 1., 1., 3.], 2, 2)?;
//! let b = MatrixRef::new(&[4., 7.], 2, 1)?;
//! let x = linalg::solve(a, b)?;
//! assert_eq!(x.as_slice(), [1., 2.]);
//! # Ok(())
//! # }
//! ```
#![cfg_attr(
    feature = "ndarray",
    doc = "See [`ndarray_adapter::NdarrayWorkspace`] for layout and copying rules."
)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

pub mod backend;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use backend::portable::gemv;
use backend::portable::{gemm, simd};
pub mod lapack;
pub mod level2;
pub mod level3;
pub mod linalg;
pub mod matrix;
#[cfg(feature = "ndarray")]
pub mod ndarray_adapter;
mod ops;
mod real;
mod strided;
mod workspace;

mod complex;
use std::fmt;

#[cfg(any(feature = "cuda", feature = "cuda-rust"))]
pub use backend::cuda::{CudaGemmBackend, CudaRhs, CudaWorkspace};
#[cfg(feature = "metal")]
pub use backend::metal::{MetalGemmBackend, MetalRhs, MetalWorkspace};
use complex::{c, z};
pub use complex::{Complex32, Complex64};
pub use linalg::LinearAlgebraWorkspace;
pub use matrix::{
    BandedMatrixRef, Diagonal, MatrixError, MatrixMut, MatrixOutput, MatrixRef, MatrixScalar, Side,
    Transpose, Triangle,
};
pub use ops::{GemmOptions, GemvBackend, GemvOptions, OperationError};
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
    #[cfg(any(feature = "cuda", feature = "cuda-rust"))]
    pub use crate::CudaWorkspace;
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
