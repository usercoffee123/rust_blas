//! LAPACK factorization and linear solve routines for row-major matrices.
//!
//! Factors are stored in place. Indices, including LU pivots, are zero-based.

mod cholesky;
pub mod complex_qr;
mod general_eigen;
mod lu;
mod qr;
mod qr_views;
mod structured;
mod svd;
mod symmetric_eigen;

#[cfg(feature = "openblas-bench")]
#[doc(hidden)]
pub mod benchmark;

fn default_gemm_workspace() -> crate::GemmWorkspace {
    #[cfg(feature = "openblas-bench")]
    if benchmark::force_portable() {
        return crate::GemmWorkspace::portable();
    }
    crate::GemmWorkspace::new()
}

fn report_gemm_backend(_backend: crate::GemmBackend) {
    #[cfg(feature = "openblas-bench")]
    benchmark::record(_backend);
}

fn report_block_backend(blocks: &BlockGemm<'_>) {
    if blocks.used_sme() {
        report_gemm_backend(crate::GemmBackend::Sme);
    } else if let Some(name) = blocks.custom_backend() {
        report_gemm_backend(crate::GemmBackend::Custom(name));
    }
}

pub use cholesky::{posv, potrf, potrs};
pub(crate) use cholesky::{posv_with_workspace, potrf_with_workspace, potrs_with_workspace};
pub use general_eigen::{
    gees, geev, gges, ggev, GeneralEigen, GeneralEigenScalar, GeneralEigenvectors,
    GeneralizedEigen, GeneralizedSchur, Schur,
};
pub use lu::{gesv, getrf, getrs};
pub(crate) use lu::{gesv_with_workspace, getrf_with_workspace, getrs_with_workspace};
pub(crate) use qr::{
    apply_q_with_workspace, form_q_with_workspace, gels_with_workspace, geqrf_with_workspace,
};
pub use qr::{gels, gelsy, geqp3, geqrf, orgqr, ormqr};
pub use structured::{
    gbsv, gbtrf, gbtrs, gecon, gerfs, gtsv, gttrf, gttrs, hesv, hetrf, hetrs, sysv, sytrf, sytrs,
    ConditionNorm, SymmetricPivot,
};
pub use svd::{gelss, gesvd, SvdScalar};
pub(crate) use svd::{gelss_with_workspace, gesvd_with_workspace, SvdWork};
pub(crate) use symmetric_eigen::heev_with_workspace;
pub use symmetric_eigen::{heev, syev, Eigenvectors, HermitianEigenScalar};

use std::fmt;

use crate::{
    level3::{trsm, BlockGemm},
    Complex32, Complex64, Diagonal, GemmWorkspace, MatrixError, MatrixMut, MatrixRef, MatrixScalar,
    Side, Transpose, Triangle,
};

/// A real or complex scalar supported by LU and Cholesky.
pub trait LapackScalar: MatrixScalar {
    #[doc(hidden)]
    fn pivot_magnitude(self) -> f64;
    #[doc(hidden)]
    fn euclidean_magnitude(self) -> f64;
    #[doc(hidden)]
    fn positive_diagonal(self) -> bool;
    #[doc(hidden)]
    fn root_diagonal(self) -> Self;
    #[cfg(all(feature = "threading", feature = "x86", target_arch = "x86_64"))]
    #[doc(hidden)]
    fn try_lu_panel(
        _gemm: &mut GemmWorkspace,
        _diagonal: MatrixRef<'_, Self>,
        _upper: MatrixMut<'_, Self>,
    ) -> bool {
        false
    }
    #[cfg(all(feature = "threading", feature = "x86", target_arch = "x86_64"))]
    #[doc(hidden)]
    fn try_cholesky_panel(
        _gemm: &mut GemmWorkspace,
        _diagonal: MatrixRef<'_, Self>,
        _below: MatrixMut<'_, Self>,
    ) -> bool {
        false
    }
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    #[doc(hidden)]
    fn try_lu_leaf(
        _panel: &mut [[Self; 32]],
        _pivots: &mut [usize],
    ) -> Option<Result<(), LapackError>> {
        None
    }
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    #[doc(hidden)]
    fn try_lu_solve(_factor: MatrixRef<'_, Self>, _b: &mut MatrixMut<'_, Self>) -> bool {
        false
    }
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    #[doc(hidden)]
    fn try_lower_cholesky_solve(
        _factor: MatrixRef<'_, Self>,
        _b: &mut MatrixMut<'_, Self>,
    ) -> bool {
        false
    }
}

macro_rules! lapack_scalar {
    ($ty:ty, $magnitude:expr, $euclidean:expr $(, $solve:path)?) => {
        impl LapackScalar for $ty {
            $(
                #[cfg(all(feature = "threading", feature = "x86", target_arch = "x86_64"))]
                fn try_lu_panel(
                    gemm: &mut GemmWorkspace,
                    diagonal: MatrixRef<'_, Self>,
                    upper: MatrixMut<'_, Self>,
                ) -> bool {
                    lu::try_parallel_panel(gemm, diagonal, upper)
                }
                #[cfg(all(feature = "threading", feature = "x86", target_arch = "x86_64"))]
                fn try_cholesky_panel(
                    gemm: &mut GemmWorkspace,
                    diagonal: MatrixRef<'_, Self>,
                    below: MatrixMut<'_, Self>,
                ) -> bool {
                    cholesky::try_parallel_panel(gemm, diagonal, below)
                }
                #[cfg(all(feature = "x86", target_arch = "x86_64"))]
                fn try_lu_leaf(panel: &mut [[Self; 32]], pivots: &mut [usize]) -> Option<Result<(), LapackError>> {
                    let cpu = crate::backend::x86::detect()?;
                    let result = blas_rust_x86::lu::factor_leaf(cpu, panel, pivots)?;
                    report_gemm_backend(crate::GemmBackend::Custom(cpu.name()));
                    Some(result.map_err(|index| LapackError::Singular { index }))
                }
                #[cfg(all(feature = "x86", target_arch = "x86_64"))]
                fn try_lu_solve(factor: MatrixRef<'_, Self>, b: &mut MatrixMut<'_, Self>) -> bool {
                    lu::try_solve(factor, b)
                }
                #[cfg(all(feature = "x86", target_arch = "x86_64"))]
                fn try_lower_cholesky_solve(factor: MatrixRef<'_, Self>, b: &mut MatrixMut<'_, Self>) -> bool {
                    $solve(factor, b)
                }
            )?
            #[inline]
            fn pivot_magnitude(self) -> f64 {
                ($magnitude)(self)
            }

            #[inline]
            fn euclidean_magnitude(self) -> f64 {
                ($euclidean)(self)
            }

            #[inline]
            fn positive_diagonal(self) -> bool {
                let value = self.real();
                value.is_finite() && value > 0.
            }

            #[inline]
            fn root_diagonal(self) -> Self {
                Self::from_real(self.real().sqrt())
            }
        }
    };
}

lapack_scalar!(f32, |x: f32| f64::from(x.abs()), |x: f32| f64::from(
    x.abs()
));
lapack_scalar!(
    f64,
    |x: f64| x.abs(),
    |x: f64| x.abs(),
    cholesky::try_lower_solve
);
lapack_scalar!(
    Complex32,
    |x: Complex32| f64::from(x.re.abs()) + f64::from(x.im.abs()),
    |x: Complex32| f64::from(x.re).hypot(f64::from(x.im))
);
lapack_scalar!(
    Complex64,
    |x: Complex64| x.re.abs() + x.im.abs(),
    |x: Complex64| x.re.hypot(x.im)
);

/// A real scalar supported by the LAPACK routines.
pub trait LapackReal: LapackScalar<Real = Self> + PartialOrd + Into<f64> {
    #[doc(hidden)]
    fn abs(self) -> Self;
    #[doc(hidden)]
    fn sqrt(self) -> Self;
    #[doc(hidden)]
    fn is_finite(self) -> bool;
    #[doc(hidden)]
    fn vector_norm(values: &[Self]) -> Self;
    #[doc(hidden)]
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    fn try_update_qr_columns(
        _reflector: &[Self],
        _scaled: &[Self],
        _columns: MatrixMut<'_, Self>,
    ) -> bool {
        false
    }
    #[doc(hidden)]
    fn scale_vector(values: &mut [Self], alpha: Self);
    #[doc(hidden)]
    fn minimum_normal() -> Self;
    #[doc(hidden)]
    fn epsilon() -> Self;
    #[doc(hidden)]
    fn from_f64(value: f64) -> Self;
}

macro_rules! lapack_real {
    ($ty:ty) => {
        impl LapackReal for $ty {
            fn abs(self) -> Self {
                self.abs()
            }
            fn sqrt(self) -> Self {
                self.sqrt()
            }
            fn is_finite(self) -> bool {
                self.is_finite()
            }
            #[cfg(all(feature = "x86", target_arch = "x86_64"))]
            fn try_update_qr_columns(
                reflector: &[Self],
                scaled: &[Self],
                mut columns: MatrixMut<'_, Self>,
            ) -> bool {
                use blas_rust_x86::Real;
                let Some(cpu) = qr::reflector_cpu() else {
                    return false;
                };
                for j in 0..columns.rows() {
                    let target = columns.row_mut(j);
                    let projection = Self::dot(cpu, reflector, target);
                    Self::update(cpu, -projection, Some(scaled), target);
                }
                true
            }
            fn vector_norm(values: &[Self]) -> Self {
                crate::Vector::norm(values)
            }
            fn scale_vector(values: &mut [Self], alpha: Self) {
                crate::VectorMut::scale(values, alpha);
            }
            fn minimum_normal() -> Self {
                Self::MIN_POSITIVE
            }
            fn epsilon() -> Self {
                Self::EPSILON
            }
            fn from_f64(value: f64) -> Self {
                value as Self
            }
        }
    };
}

lapack_real!(f32);
lapack_real!(f64);

pub(crate) fn filled_workspace<T: Copy>(len: usize, value: T) -> Result<Vec<T>, LapackError> {
    let mut values = Vec::new();
    resize_workspace(&mut values, len, value)?;
    Ok(values)
}

pub(crate) fn resize_workspace<T: Copy>(
    values: &mut Vec<T>,
    len: usize,
    value: T,
) -> Result<(), LapackError> {
    values
        .try_reserve_exact(len.saturating_sub(values.len()))
        .map_err(|_| LapackError::WorkspaceAllocation)?;
    values.resize(len, value);
    Ok(())
}

fn gemm_or_default<'a>(
    gemm: Option<&'a mut GemmWorkspace>,
    fallback: &'a mut Option<GemmWorkspace>,
) -> &'a mut GemmWorkspace {
    gemm.unwrap_or_else(|| fallback.get_or_insert_with(default_gemm_workspace))
}

pub(crate) struct QrWork<T> {
    reflector: ReflectorWork<T>,
    tau: Vec<T>,
    transposed: Vec<T>,
    panels: [Vec<T>; 3],
}

impl<T> Default for QrWork<T> {
    fn default() -> Self {
        Self {
            reflector: ReflectorWork {
                vector: Vec::new(),
                work: Vec::new(),
            },
            tau: Vec::new(),
            transposed: Vec::new(),
            panels: Default::default(),
        }
    }
}

struct ReflectorWork<T> {
    vector: Vec<T>,
    work: Vec<T>,
}

impl<T: MatrixScalar> ReflectorWork<T> {
    fn new(length: usize, work: usize) -> Result<Self, LapackError> {
        let mut scratch = Self {
            vector: Vec::new(),
            work: Vec::new(),
        };
        scratch.prepare(length, work)?;
        Ok(scratch)
    }

    fn prepare(&mut self, length: usize, work: usize) -> Result<(), LapackError> {
        resize_workspace(&mut self.vector, length, T::zero())?;
        resize_workspace(&mut self.work, work, T::zero())
    }
}

/// An invalid input or failed factorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LapackError {
    /// The operand shapes are incompatible.
    ShapeMismatch,
    /// A coefficient matrix for a square solve is rectangular.
    NonSquare {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
    },
    /// The right-hand-side matrix has the wrong number of rows.
    RhsRowMismatch {
        /// Rows required by the coefficient matrix.
        expected: usize,
        /// Supplied rows.
        actual: usize,
    },
    /// The pivot buffer does not have the required length.
    PivotLengthMismatch {
        /// Number of pivots required by the matrix shape.
        expected: usize,
        /// Number of pivots supplied.
        actual: usize,
    },
    /// A pivot row is outside the allowable range for its step.
    InvalidPivot {
        /// The zero-based step.
        index: usize,
        /// The supplied row index.
        pivot: usize,
    },
    /// An LU factor has a zero on its upper diagonal.
    Singular {
        /// The zero-based position of the first zero diagonal entry.
        index: usize,
    },
    /// The Cholesky pivot is nonpositive or non-finite.
    NotPositiveDefinite {
        /// The zero-based diagonal position where the factorization failed.
        index: usize,
    },
    /// The least-squares triangular factor has a zero diagonal.
    RankDeficient {
        /// The zero-based diagonal position.
        index: usize,
    },
    /// The requested temporary storage could not be allocated.
    WorkspaceAllocation,
    /// The rank tolerance is outside the finite interval [0, 1].
    InvalidRcond,
    /// An active input element is NaN or infinite.
    NonFiniteInput,
    /// An iterative factorization failed to converge.
    NoConvergence,
    /// A supplied norm is negative or non-finite.
    InvalidNorm,
}

impl fmt::Display for LapackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::RankDeficient { index } => {
                write!(f, "zero least-squares diagonal at index {index}")
            }
            Self::WorkspaceAllocation => f.write_str("unable to allocate LAPACK workspace"),
            Self::NonFiniteInput => f.write_str("matrix contains a non-finite input"),
            Self::NoConvergence => f.write_str("LAPACK iteration did not converge"),
            Self::InvalidNorm => f.write_str("matrix norm must be finite and nonnegative"),
            Self::InvalidRcond => {
                f.write_str("rank tolerance must be finite and between zero and one")
            }
            Self::ShapeMismatch => f.write_str("matrix shapes are incompatible"),
            Self::NonSquare { rows, cols } => write!(f, "A must be square, got {rows} × {cols}"),
            Self::RhsRowMismatch { expected, actual } => {
                write!(f, "B must have {expected} rows to match A, got {actual}")
            }
            Self::PivotLengthMismatch { expected, actual } => {
                write!(f, "expected {expected} pivots, got {actual}")
            }
            Self::InvalidPivot { index, pivot } => {
                write!(f, "invalid pivot row {pivot} at step {index}")
            }
            Self::Singular { index } => write!(f, "zero LU diagonal at index {index}"),
            Self::NotPositiveDefinite { index } => {
                write!(
                    f,
                    "nonpositive or non-finite Cholesky pivot at index {index}"
                )
            }
        }
    }
}

impl std::error::Error for LapackError {}

fn check_pivot_length(expected: usize, actual: usize) -> Result<(), LapackError> {
    if expected != actual {
        return Err(LapackError::PivotLengthMismatch { expected, actual });
    }
    Ok(())
}

fn check_solve_shapes((rows, cols): (usize, usize), rhs_rows: usize) -> Result<(), LapackError> {
    if rows != cols || rows != rhs_rows {
        return Err(LapackError::ShapeMismatch);
    }
    Ok(())
}

fn swap_rows<T>(a: &mut MatrixMut<'_, T>, i: usize, j: usize) {
    if i != j {
        let (low, high) = (i.min(j), i.max(j));
        let (mut before, mut after) = a.split_rows(high);
        before.row_mut(low).swap_with_slice(after.row_mut(0));
    }
}

fn solve_triangle<T: LapackScalar>(
    a: MatrixRef<'_, T>,
    op: Transpose,
    triangle: Triangle,
    diagonal: Diagonal,
    b: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    solve_triangle_with_workspace(a, op, triangle, diagonal, b, None)
}

fn solve_triangle_with_workspace<T: LapackScalar>(
    a: MatrixRef<'_, T>,
    op: Transpose,
    triangle: Triangle,
    diagonal: Diagonal,
    mut b: MatrixMut<'_, T>,
    gemm: Option<&mut GemmWorkspace>,
) -> Result<(), LapackError> {
    let result = if b.cols() == 1 && b.row_stride() == 1 {
        let n = b.rows();
        crate::level2::trsv(triangle, op, diagonal, a, &mut b.backing_slice_mut()[..n])
    } else if let Some(gemm) = gemm {
        gemm.trsm(T::one(), a, op, Side::Left, triangle, diagonal, b)
            .map(|sme| {
                if sme {
                    report_gemm_backend(crate::GemmBackend::Sme);
                }
            })
    } else {
        trsm(T::one(), a, op, Side::Left, triangle, diagonal, b)
    };
    result.map_err(|error| match error {
        MatrixError::Singular { index } => LapackError::Singular { index },
        _ => LapackError::ShapeMismatch,
    })
}
