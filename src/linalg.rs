//! Dense solves, decompositions, and reusable workspaces.
//!
//! Use [`matmul`] for a matrix product that retains its shape. Use [`solve`]
//! for a square system and [`lu_factor`] to solve several
//! systems with the same coefficient matrix. Use [`cholesky_factor`] to reuse
//! the factorization of a positive-definite matrix. Use [`least_squares`] for
//! a rectangular or rank-deficient system and [`svd`] for a thin singular
//! value decomposition. These functions borrow the inputs and return owned
//! results. [`LinearAlgebraWorkspace`] offers the same owned operations,
//! reusable factors and scratch, and caller-supplied buffers for the underlying
//! [`crate::lapack`] routines.

mod banded;
mod cholesky;
mod dense;

pub use banded::{banded_lu_factor, BandedLu};
pub use cholesky::{cholesky_factor, Cholesky};
#[cfg(feature = "ndarray")]
pub(crate) use dense::{check_solve_inputs, check_square, solve_owned};
pub use dense::{least_squares, lu_factor, matmul, solve, svd, LeastSquares, Lu, Matrix, Svd};

use std::any::Any;

use crate::lapack::{
    self, Eigenvectors, HermitianEigenScalar, LapackError, LapackScalar, QrWork, SvdScalar, SvdWork,
};
use crate::{
    Complex32, Complex64, GemmBackend, GemmOptions, GemmWorkspace, MatrixMut, MatrixOutput,
    MatrixRef, MatrixScalar, OperationError, Side, Transpose, Triangle,
};

/// A real or complex scalar supported by workspace-based Householder QR.
pub trait QrScalar: LapackScalar + private::QrScalar + 'static {}

/// Reuses a GEMM backend and scratch between dense linear algebra calls.
///
/// [`Self::new`] selects the preferred enabled CPU backend once.
/// [`Self::portable`] and [`Default`] use portable Rust. The workspace retains
/// GEMM packing buffers, LU/Cholesky panels, Householder work buffers, Jacobi
/// SVD buffers, and Hermitian eigenvector storage. Some routines, including
/// tall SVD's auxiliary factorization, can still allocate temporary storage.
/// Caller-owned factors, pivots, and result buffers remain usable independently
/// of this workspace.
#[derive(Default)]
pub struct LinearAlgebraWorkspace {
    gemm: GemmWorkspace,
    scratch: Scratch,
    eigen_order: Vec<usize>,
}

#[derive(Default)]
struct Scratch {
    f32: ScalarScratch<f32>,
    f64: ScalarScratch<f64>,
    c32: ScalarScratch<Complex32>,
    c64: ScalarScratch<Complex64>,
}

struct ScalarScratch<T> {
    panel: Vec<T>,
    qr: QrWork<T>,
    svd: SvdWork<T>,
    eigenvectors: Vec<T>,
}

impl<T> Default for ScalarScratch<T> {
    fn default() -> Self {
        Self {
            panel: Vec::new(),
            qr: QrWork::default(),
            svd: SvdWork::default(),
            eigenvectors: Vec::new(),
        }
    }
}

impl Scratch {
    fn for_scalar<T: MatrixScalar + 'static>(&mut self) -> &mut ScalarScratch<T> {
        let buffers: [&mut dyn Any; 4] =
            [&mut self.f32, &mut self.f64, &mut self.c32, &mut self.c64];
        buffers
            .into_iter()
            .find_map(|buffer| buffer.downcast_mut())
            .expect("the workspace supports every MatrixScalar")
    }
}

impl LinearAlgebraWorkspace {
    /// Prefers an enabled native CPU backend and falls back to portable Rust.
    pub fn new() -> Self {
        Self::with_gemm_workspace(GemmWorkspace::new())
    }

    /// Uses the supplied GEMM workspace for matrix products and blocked updates.
    pub fn with_gemm_workspace(gemm: GemmWorkspace) -> Self {
        Self {
            gemm,
            ..Self::portable()
        }
    }

    /// Uses portable Rust, even when native features are enabled.
    pub fn portable() -> Self {
        Self::default()
    }

    /// Borrows the underlying GEMM workspace for additional BLAS operations
    /// or thread settings. LAPACK calls share its packing buffers.
    pub fn gemm_workspace(&mut self) -> &mut GemmWorkspace {
        &mut self.gemm
    }

    /// Writes A × B into the output and reports the backend that ran.
    pub fn mul_mat_into<'out, T: MatrixScalar + 'out>(
        &mut self,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        out: impl Into<MatrixOutput<'out, T>>,
    ) -> Result<GemmBackend, OperationError> {
        self.gemm.mul_mat_into(a, b, out)
    }

    /// Multiplies with transpose and scaling options, using the shared backend.
    pub fn mul_mat_into_with<'out, T: MatrixScalar + 'out>(
        &mut self,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        out: impl Into<MatrixOutput<'out, T>>,
        options: GemmOptions<T>,
    ) -> Result<GemmBackend, OperationError> {
        self.gemm.mul_mat_into_with(a, b, out, options)
    }

    /// Factors A in place with partial pivoting. See [`lapack::getrf`].
    pub fn getrf<T: LapackScalar + 'static>(
        &mut self,
        a: MatrixMut<'_, T>,
        pivots: &mut [usize],
    ) -> Result<(), LapackError> {
        let panel = &mut self.scratch.for_scalar::<T>().panel;
        lapack::getrf_with_workspace(a, pivots, panel, Some(&mut self.gemm))
    }

    /// Solves with caller-owned LU factors. See [`lapack::getrs`].
    pub fn getrs<T: LapackScalar>(
        &mut self,
        op: Transpose,
        lu: MatrixRef<'_, T>,
        pivots: &[usize],
        b: MatrixMut<'_, T>,
    ) -> Result<(), LapackError> {
        lapack::getrs_with_workspace(op, lu, pivots, b, Some(&mut self.gemm))
    }

    /// Factors A with partial pivoting and solves A × X = B. See [`lapack::gesv`].
    pub fn gesv<T: LapackScalar + 'static>(
        &mut self,
        a: MatrixMut<'_, T>,
        pivots: &mut [usize],
        b: MatrixMut<'_, T>,
    ) -> Result<(), LapackError> {
        let panel = &mut self.scratch.for_scalar::<T>().panel;
        lapack::gesv_with_workspace(a, pivots, b, panel, Some(&mut self.gemm))
    }

    /// Computes a Cholesky factor in the selected triangle. See [`lapack::potrf`].
    pub fn potrf<T: LapackScalar + 'static>(
        &mut self,
        triangle: Triangle,
        a: MatrixMut<'_, T>,
    ) -> Result<(), LapackError> {
        let panel = &mut self.scratch.for_scalar::<T>().panel;
        lapack::potrf_with_workspace(triangle, a, panel, Some(&mut self.gemm))
    }

    /// Solves with a caller-owned Cholesky factor. See [`lapack::potrs`].
    pub fn potrs<T: LapackScalar>(
        &mut self,
        triangle: Triangle,
        factor: MatrixRef<'_, T>,
        b: MatrixMut<'_, T>,
    ) -> Result<(), LapackError> {
        lapack::potrs_with_workspace(triangle, factor, b, Some(&mut self.gemm))
    }

    /// Computes a Cholesky factor and solves A × X = B. See [`lapack::posv`].
    pub fn posv<T: LapackScalar + 'static>(
        &mut self,
        triangle: Triangle,
        a: MatrixMut<'_, T>,
        b: MatrixMut<'_, T>,
    ) -> Result<(), LapackError> {
        let panel = &mut self.scratch.for_scalar::<T>().panel;
        lapack::posv_with_workspace(triangle, a, b, panel, Some(&mut self.gemm))
    }

    /// Factors A into compact Householder QR, for real or complex inputs.
    /// Supply exactly `min(m, n)` Householder coefficients.
    pub fn geqrf<T: QrScalar>(
        &mut self,
        a: MatrixMut<'_, T>,
        tau: &mut [T],
    ) -> Result<(), LapackError> {
        T::factor_qr(self, a, tau)
    }

    /// Forms the first `A.cols()` Q columns from their stored reflectors.
    pub fn form_q<T: QrScalar>(
        &mut self,
        a: MatrixMut<'_, T>,
        tau: &[T],
    ) -> Result<(), LapackError> {
        T::form_q(self, a, tau)
    }

    /// Applies a caller-owned Q factor from the left or right.
    pub fn apply_q<T: QrScalar>(
        &mut self,
        side: Side,
        op: Transpose,
        factors: MatrixRef<'_, T>,
        tau: &[T],
        c: MatrixMut<'_, T>,
    ) -> Result<(), LapackError> {
        T::apply_q(self, side, op, factors, tau, c)
    }

    /// Solves a full-rank least-squares problem with compact QR or LQ.
    /// B has `max(m, n)` rows. Its leading `op(A).cols()` rows receive the solution.
    pub fn gels<T: QrScalar>(
        &mut self,
        op: Transpose,
        a: MatrixMut<'_, T>,
        b: MatrixMut<'_, T>,
    ) -> Result<(), LapackError> {
        T::least_squares(self, op, a, b)
    }

    /// Computes a singular value decomposition. See [`lapack::gesvd`].
    pub fn gesvd<T: SvdScalar + 'static>(
        &mut self,
        a: MatrixRef<'_, T>,
        singular: &mut [T::Real],
        u: Option<MatrixMut<'_, T>>,
        vh: Option<MatrixMut<'_, T>>,
    ) -> Result<(), LapackError> {
        let scratch = &mut self.scratch.for_scalar::<T>().svd;
        lapack::gesvd_with_workspace(a, singular, u, vh, scratch, Some(&mut self.gemm))
    }

    /// Computes a rank-aware minimum-norm least-squares solution.
    /// See [`lapack::gelss`] for the right-hand side layout and cutoff.
    pub fn gelss<T: SvdScalar + 'static>(
        &mut self,
        a: MatrixRef<'_, T>,
        b: MatrixMut<'_, T>,
        singular: &mut [T::Real],
        rcond: T::Real,
    ) -> Result<usize, LapackError> {
        let scratch = &mut self.scratch.for_scalar::<T>().svd;
        lapack::gelss_with_workspace(a, b, singular, rcond, scratch, Some(&mut self.gemm))
    }

    /// Computes a symmetric or Hermitian eigendecomposition for real or complex inputs.
    /// See [`lapack::heev`].
    pub fn heev<T: HermitianEigenScalar + 'static>(
        &mut self,
        triangle: Triangle,
        job: Eigenvectors,
        a: MatrixMut<'_, T>,
        eigenvalues: &mut [T::Real],
    ) -> Result<(), LapackError> {
        let vectors = &mut self.scratch.for_scalar::<T>().eigenvectors;
        lapack::heev_with_workspace(
            triangle,
            job,
            a,
            eigenvalues,
            vectors,
            &mut self.eigen_order,
        )
    }
}

mod private {
    use super::*;

    pub trait QrScalar: Sized {
        fn factor_qr(
            ws: &mut LinearAlgebraWorkspace,
            a: MatrixMut<'_, Self>,
            tau: &mut [Self],
        ) -> Result<(), LapackError>;

        fn form_q(
            ws: &mut LinearAlgebraWorkspace,
            a: MatrixMut<'_, Self>,
            tau: &[Self],
        ) -> Result<(), LapackError>;

        fn apply_q(
            ws: &mut LinearAlgebraWorkspace,
            side: Side,
            op: Transpose,
            factors: MatrixRef<'_, Self>,
            tau: &[Self],
            c: MatrixMut<'_, Self>,
        ) -> Result<(), LapackError>;

        fn least_squares(
            ws: &mut LinearAlgebraWorkspace,
            op: Transpose,
            a: MatrixMut<'_, Self>,
            b: MatrixMut<'_, Self>,
        ) -> Result<(), LapackError>;
    }

    macro_rules! qr_scalar {
        ($scalar:ty, $($module:ident)::+) => {
            impl super::QrScalar for $scalar {}

            impl QrScalar for $scalar {
                fn factor_qr(
                    ws: &mut LinearAlgebraWorkspace,
                    a: MatrixMut<'_, Self>,
                    tau: &mut [Self],
                ) -> Result<(), LapackError> {
                    let scratch = &mut ws.scratch.for_scalar::<Self>().qr;
                    $($module)::+::geqrf_with_workspace(a, tau, scratch, Some(&mut ws.gemm))
                }

                fn form_q(
                    ws: &mut LinearAlgebraWorkspace,
                    a: MatrixMut<'_, Self>,
                    tau: &[Self],
                ) -> Result<(), LapackError> {
                    let scratch = &mut ws.scratch.for_scalar::<Self>().qr;
                    $($module)::+::form_q_with_workspace(a, tau, scratch)
                }

                fn apply_q(
                    ws: &mut LinearAlgebraWorkspace,
                    side: Side,
                    op: Transpose,
                    factors: MatrixRef<'_, Self>,
                    tau: &[Self],
                    c: MatrixMut<'_, Self>,
                ) -> Result<(), LapackError> {
                    let scratch = &mut ws.scratch.for_scalar::<Self>().qr;
                    $($module)::+::apply_q_with_workspace(side, op, factors, tau, c, scratch)
                }

                fn least_squares(
                    ws: &mut LinearAlgebraWorkspace,
                    op: Transpose,
                    a: MatrixMut<'_, Self>,
                    b: MatrixMut<'_, Self>,
                ) -> Result<(), LapackError> {
                    let scratch = &mut ws.scratch.for_scalar::<Self>().qr;
                    $($module)::+::gels_with_workspace(op, a, b, scratch, Some(&mut ws.gemm))
                }
            }
        };
    }

    qr_scalar!(f32, lapack);
    qr_scalar!(f64, lapack);
    qr_scalar!(Complex32, lapack::complex_qr);
    qr_scalar!(Complex64, lapack::complex_qr);
}
