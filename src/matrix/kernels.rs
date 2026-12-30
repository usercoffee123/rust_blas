//! Scalar-specific dispatch for portable matrix kernels and GEMM workspaces.

#[cfg(feature = "sme2-gemm")]
use crate::ops::RankKOptions;
use crate::{
    backend::{GemmCall, GemvCall, KernelBackend},
    gemm,
    level3::gemm_checked,
    ops::GemmSize,
    simd, Complex32, Complex64, GemmBackend, GemmOptions, GemmWorkspace, MatrixMut, MatrixRef,
    MatrixScalar, OperationError, Side, Transpose, Triangle,
};

pub trait Scalar: Sized + Send + Sync {
    // Keep the old entry point callable through a MatrixScalar bound.
    #[doc(hidden)]
    #[inline]
    fn workspace_gemm(
        workspace: &mut GemmWorkspace,
        a: MatrixRef<'_, Self>,
        b: MatrixRef<'_, Self>,
        out: MatrixMut<'_, Self>,
        options: GemmOptions<Self>,
    ) -> Result<GemmBackend, OperationError>
    where
        Self: MatrixScalar,
    {
        workspace.mul_mat_into_with(a, b, out, options)
    }

    #[doc(hidden)]
    #[inline]
    fn workspace_gemm_checked(
        _workspace: &mut GemmWorkspace,
        size: GemmSize,
        a: MatrixRef<'_, Self>,
        b: MatrixRef<'_, Self>,
        out: MatrixMut<'_, Self>,
        options: GemmOptions<Self>,
    ) -> GemmBackend
    where
        Self: MatrixScalar,
    {
        gemm_checked(size, a, b, out, options);
        GemmBackend::Portable
    }

    fn try_backend_gemm(_backend: &mut dyn KernelBackend, _call: GemmCall<'_, Self>) -> bool {
        false
    }

    fn try_backend_gemv(_backend: &mut dyn KernelBackend, _call: GemvCall<'_, Self>) -> bool {
        false
    }

    fn matrix_dot(x: &[Self], y: &[Self], conjugate: bool) -> Self;
    fn add_scaled_row(alpha: Self, x: &[Self], y: &mut [Self])
    where
        Self: MatrixScalar,
    {
        for (out, &value) in y.iter_mut().zip(x) {
            *out = *out + alpha * value;
        }
    }
    #[cfg(feature = "sme2-gemm")]
    fn workspace_rank_k(
        _workspace: &mut GemmWorkspace,
        _a: MatrixRef<'_, Self>,
        _out: &mut MatrixMut<'_, Self>,
        _options: RankKOptions<Self>,
    ) -> bool {
        false
    }
    #[cfg(feature = "sme2-gemm")]
    fn workspace_triangular_multiply(
        _workspace: &mut GemmWorkspace,
        _a: MatrixRef<'_, Self>,
        _upper: bool,
        _diagonal: crate::Diagonal,
        _b: &mut MatrixMut<'_, Self>,
    ) -> bool {
        false
    }
    #[cfg(feature = "sme2-gemm")]
    fn workspace_narrow_solve(
        _workspace: &mut GemmWorkspace,
        _a: MatrixRef<'_, Self>,
        _diagonal: crate::Diagonal,
        _b: &mut MatrixMut<'_, Self>,
        _upper: bool,
    ) -> bool {
        false
    }
    #[cfg(feature = "sme2-gemm")]
    fn workspace_upper_solve(
        _workspace: &mut GemmWorkspace,
        _a: MatrixRef<'_, Self>,
        _diagonal: crate::Diagonal,
        _b: &mut MatrixMut<'_, Self>,
    ) -> bool {
        false
    }
    #[cfg(feature = "sme2-gemm")]
    fn workspace_lower_solve(
        _workspace: &mut GemmWorkspace,
        _a: MatrixRef<'_, Self>,
        _diagonal: crate::Diagonal,
        _b: &mut MatrixMut<'_, Self>,
        _transposed: bool,
    ) -> bool {
        false
    }
    #[cfg(feature = "sme2-gemm")]
    fn workspace_lu_columns(
        _workspace: &mut GemmWorkspace,
        _a: &mut MatrixMut<'_, Self>,
        _pivots: &mut [usize],
        _panel: &mut [Self],
    ) -> Option<usize> {
        None
    }

    #[cfg(feature = "sme2-gemm")]
    fn workspace_lu_packed(
        _workspace: &mut GemmWorkspace,
        _diagonal: MatrixRef<'_, Self>,
        _left: MatrixRef<'_, Self>,
        _upper: &mut MatrixMut<'_, Self>,
        _trailing: &mut MatrixMut<'_, Self>,
    ) -> bool {
        false
    }
    const TILED_TRIANGULAR_LEFT: bool = false;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(always)]
    fn triangular_madd(lhs: Self, rhs: Self, sum: Self) -> Self
    where
        Self: MatrixScalar,
    {
        sum + lhs * rhs
    }
    fn four_row_dot(_rows: [&[Self]; 4], _x: &[Self]) -> Option<[Self; 4]> {
        None
    }
    fn hermitian_off_diagonal(
        _rows: [&[Self]; 4],
        _weights: [Self; 4],
        _x: &[Self],
        _y: &mut [Self],
    ) -> Option<[Self; 4]> {
        None
    }
    const FUSED_SYMV: bool = false;
    fn symv_off_diagonal(
        _rows: [&[Self]; 4],
        _weights: [Self; 4],
        _x: &[Self],
        _y: &mut [Self],
    ) -> [Self; 4] {
        unreachable!()
    }
    fn gemv_transposed(
        _alpha: Self,
        _a: MatrixRef<'_, Self>,
        _x: &[Self],
        _y: &mut [Self],
    ) -> bool {
        false
    }
    fn packed_gemm(
        _alpha: Self,
        _a: MatrixRef<'_, Self>,
        _ta: Transpose,
        _b: MatrixRef<'_, Self>,
        _tb: Transpose,
        _beta: Self,
        _c: &mut MatrixMut<'_, Self>,
    ) -> bool {
        false
    }
    fn packed_symm(
        _alpha: Self,
        _a: MatrixRef<'_, Self>,
        _b: MatrixRef<'_, Self>,
        _side: Side,
        _triangle: Triangle,
        _beta: Self,
        _c: &mut MatrixMut<'_, Self>,
    ) -> bool {
        false
    }
}

macro_rules! backend_dispatch {
    ($gemm:ident, $gemv:ident) => {
        #[inline]
        fn try_backend_gemm(backend: &mut dyn KernelBackend, call: GemmCall<'_, Self>) -> bool {
            backend.$gemm(call)
        }

        #[inline]
        fn try_backend_gemv(backend: &mut dyn KernelBackend, call: GemvCall<'_, Self>) -> bool {
            backend.$gemv(call)
        }
    };
}

impl Scalar for f32 {
    backend_dispatch!(gemm_f32, gemv_f32);

    fn add_scaled_row(alpha: Self, x: &[Self], y: &mut [Self]) {
        simd::axpy_f32(alpha, x, y);
    }

    #[cfg(feature = "sme2-gemm")]
    fn workspace_rank_k(
        workspace: &mut GemmWorkspace,
        a: MatrixRef<'_, Self>,
        out: &mut MatrixMut<'_, Self>,
        options: RankKOptions<Self>,
    ) -> bool {
        workspace.try_s_rank_k(a, out, options)
    }

    #[cfg(feature = "sme2-gemm")]
    fn workspace_triangular_multiply(
        workspace: &mut GemmWorkspace,
        a: MatrixRef<'_, Self>,
        upper: bool,
        diagonal: crate::Diagonal,
        b: &mut MatrixMut<'_, Self>,
    ) -> bool {
        workspace.try_s_trmm(a, upper, diagonal, b)
    }

    #[inline]
    fn workspace_gemm_checked(
        workspace: &mut GemmWorkspace,
        size: GemmSize,
        a: MatrixRef<'_, Self>,
        b: MatrixRef<'_, Self>,
        out: MatrixMut<'_, Self>,
        options: GemmOptions<Self>,
    ) -> GemmBackend {
        if options == GemmOptions::default() {
            workspace.overwrite_f32_checked(size, a, b, out)
        } else {
            workspace.multiply_f32_checked(size, a, b, out, options)
        }
    }

    const FUSED_SYMV: bool = true;
    #[inline]
    fn symv_off_diagonal(
        rows: [&[Self]; 4],
        weights: [Self; 4],
        x: &[Self],
        y: &mut [Self],
    ) -> [Self; 4] {
        #[cfg(all(feature = "x86", target_arch = "x86_64"))]
        // Short strips do not amortize horizontal reductions and dispatch.
        if size_of_val(x) >= 256 {
            if let Some(cpu) = crate::backend::x86::mirrored_cpu() {
                return <Self as blas_rust_x86::SymmetricRows>::symmetric_rows(
                    cpu, rows, weights, x, y,
                );
            }
        }
        simd::symv_off_diagonal_f32(rows, weights, x, y)
    }
    #[inline]
    fn matrix_dot(x: &[Self], y: &[Self], _conjugate: bool) -> Self {
        simd::dot_f32(x, y)
    }
    #[inline]
    fn four_row_dot(rows: [&[Self]; 4], x: &[Self]) -> Option<[Self; 4]> {
        Some(simd::four_row_dot_f32(rows, x))
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn gemv_transposed(alpha: Self, a: MatrixRef<'_, Self>, x: &[Self], y: &mut [Self]) -> bool {
        // A hot working set benefits from keeping four scaled rows'
        // updates in registers. Preserve the single-row stream for
        // matrices larger than 16 MiB, where it has better locality.
        const MAX_TILED_ELEMENTS: usize = 4 * 1024 * 1024;
        if a.rows() < 4 || a.cols() < 32 || a.rows().saturating_mul(a.cols()) > MAX_TILED_ELEMENTS {
            return false;
        }
        crate::gemv::transposed_f32(alpha, a, x, y);
        true
    }
    fn packed_gemm(
        alpha: Self,
        a: MatrixRef<'_, Self>,
        ta: Transpose,
        b: MatrixRef<'_, Self>,
        tb: Transpose,
        beta: Self,
        c: &mut MatrixMut<'_, Self>,
    ) -> bool {
        gemm::gemm_f32(alpha, a, ta, b, tb, beta, c)
    }
}

impl Scalar for f64 {
    backend_dispatch!(gemm_f64, gemv_f64);

    #[cfg(feature = "sme2-gemm")]
    fn workspace_lu_columns(
        workspace: &mut GemmWorkspace,
        a: &mut MatrixMut<'_, Self>,
        pivots: &mut [usize],
        panel: &mut [Self],
    ) -> Option<usize> {
        workspace.try_factor_lu_columns(a, pivots, panel)
    }

    #[cfg(feature = "sme2-gemm")]
    fn workspace_lu_packed(
        workspace: &mut GemmWorkspace,
        diagonal: MatrixRef<'_, Self>,
        left: MatrixRef<'_, Self>,
        upper: &mut MatrixMut<'_, Self>,
        trailing: &mut MatrixMut<'_, Self>,
    ) -> bool {
        workspace.try_lu_packed(diagonal, left, upper, trailing)
    }

    #[cfg(feature = "sme2-gemm")]
    fn workspace_narrow_solve(
        workspace: &mut GemmWorkspace,
        a: MatrixRef<'_, Self>,
        diagonal: crate::Diagonal,
        b: &mut MatrixMut<'_, Self>,
        upper: bool,
    ) -> bool {
        workspace.try_d_narrow_solve(a, diagonal, b, upper)
    }

    #[cfg(feature = "sme2-gemm")]
    fn workspace_upper_solve(
        workspace: &mut GemmWorkspace,
        a: MatrixRef<'_, Self>,
        diagonal: crate::Diagonal,
        b: &mut MatrixMut<'_, Self>,
    ) -> bool {
        workspace.try_d_upper_solve(a, diagonal, b)
    }

    #[cfg(feature = "sme2-gemm")]
    fn workspace_lower_solve(
        workspace: &mut GemmWorkspace,
        a: MatrixRef<'_, Self>,
        diagonal: crate::Diagonal,
        b: &mut MatrixMut<'_, Self>,
        transposed: bool,
    ) -> bool {
        workspace.try_d_lower_solve(a, diagonal, b, transposed)
    }
    fn add_scaled_row(alpha: Self, x: &[Self], y: &mut [Self]) {
        simd::axpy_f64(alpha, x, y);
    }

    #[cfg(feature = "sme2-gemm")]
    fn workspace_rank_k(
        workspace: &mut GemmWorkspace,
        a: MatrixRef<'_, Self>,
        out: &mut MatrixMut<'_, Self>,
        options: RankKOptions<Self>,
    ) -> bool {
        workspace.try_d_rank_k(a, out, options)
    }

    #[inline]
    fn workspace_gemm_checked(
        workspace: &mut GemmWorkspace,
        size: GemmSize,
        a: MatrixRef<'_, Self>,
        b: MatrixRef<'_, Self>,
        out: MatrixMut<'_, Self>,
        options: GemmOptions<Self>,
    ) -> GemmBackend {
        workspace.multiply_f64_checked(size, a, b, out, options)
    }

    const FUSED_SYMV: bool = true;
    #[inline]
    fn symv_off_diagonal(
        rows: [&[Self]; 4],
        weights: [Self; 4],
        x: &[Self],
        y: &mut [Self],
    ) -> [Self; 4] {
        #[cfg(all(feature = "x86", target_arch = "x86_64"))]
        // Short strips do not amortize horizontal reductions and dispatch.
        if size_of_val(x) >= 256 {
            if let Some(cpu) = crate::backend::x86::mirrored_cpu() {
                return <Self as blas_rust_x86::SymmetricRows>::symmetric_rows(
                    cpu, rows, weights, x, y,
                );
            }
        }
        simd::symv_off_diagonal_f64(rows, weights, x, y)
    }
    const TILED_TRIANGULAR_LEFT: bool = true;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(always)]
    fn triangular_madd(lhs: Self, rhs: Self, sum: Self) -> Self {
        lhs.mul_add(rhs, sum)
    }
    #[inline]
    fn matrix_dot(x: &[Self], y: &[Self], _conjugate: bool) -> Self {
        simd::dot_f64(x, y)
    }
    fn gemv_transposed(alpha: Self, a: MatrixRef<'_, Self>, x: &[Self], y: &mut [Self]) -> bool {
        // The four-way stream helped through the 16 MiB working sets
        // in the M4 sweep. Keep the single-row stream for larger inputs.
        const MAX_TILED_ELEMENTS: usize = 2 * 1024 * 1024;
        if a.rows() < 4 || a.cols() < 32 || a.rows().saturating_mul(a.cols()) > MAX_TILED_ELEMENTS {
            return false;
        }
        let elements = a.rows().saturating_mul(a.cols());
        if a.cols() >= 256 && (128 * 1024..=512 * 1024).contains(&elements) {
            simd::gemv_transposed_f64_wide(alpha, a, x, y);
        } else {
            simd::gemv_transposed_f64(alpha, a, x, y);
        }
        true
    }
    fn packed_gemm(
        alpha: Self,
        a: MatrixRef<'_, Self>,
        ta: Transpose,
        b: MatrixRef<'_, Self>,
        tb: Transpose,
        beta: Self,
        c: &mut MatrixMut<'_, Self>,
    ) -> bool {
        gemm::gemm_f64(alpha, a, ta, b, tb, beta, c)
    }
    fn packed_symm(
        alpha: Self,
        a: MatrixRef<'_, Self>,
        b: MatrixRef<'_, Self>,
        side: Side,
        triangle: Triangle,
        beta: Self,
        c: &mut MatrixMut<'_, Self>,
    ) -> bool {
        gemm::symm_f64(alpha, a, b, side, triangle, beta, c)
    }

    #[inline]
    fn four_row_dot(rows: [&[Self]; 4], x: &[Self]) -> Option<[Self; 4]> {
        Some(simd::four_row_dot_f64(rows, x))
    }
}

impl Scalar for Complex32 {
    backend_dispatch!(gemm_c32, gemv_c32);

    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    fn hermitian_off_diagonal(
        rows: [&[Self]; 4],
        weights: [Self; 4],
        x: &[Self],
        y: &mut [Self],
    ) -> Option<[Self; 4]> {
        crate::backend::x86::hermitian_rows(rows, weights, x, y)
    }

    fn add_scaled_row(alpha: Self, x: &[Self], y: &mut [Self]) {
        simd::complex_axpy_f32(alpha, x, y);
    }

    #[cfg(feature = "sme2-gemm")]
    fn workspace_rank_k(
        workspace: &mut GemmWorkspace,
        a: MatrixRef<'_, Self>,
        out: &mut MatrixMut<'_, Self>,
        options: RankKOptions<Self>,
    ) -> bool {
        workspace.try_c_rank_k(a, out, options)
    }

    #[cfg(feature = "sme2-gemm")]
    fn workspace_gemm_checked(
        workspace: &mut GemmWorkspace,
        size: GemmSize,
        a: MatrixRef<'_, Self>,
        b: MatrixRef<'_, Self>,
        mut out: MatrixMut<'_, Self>,
        options: GemmOptions<Self>,
    ) -> GemmBackend {
        if workspace.try_cgemm(size, a, b, &mut out, options) {
            return GemmBackend::Sme;
        }
        gemm_checked(size, a, b, out, options);
        GemmBackend::Portable
    }

    fn packed_gemm(
        alpha: Self,
        a: MatrixRef<'_, Self>,
        ta: Transpose,
        b: MatrixRef<'_, Self>,
        tb: Transpose,
        beta: Self,
        c: &mut MatrixMut<'_, Self>,
    ) -> bool {
        let k = if ta == Transpose::None {
            a.cols()
        } else {
            a.rows()
        };
        if k <= 256 {
            gemm::gemm_c32::<256>(alpha, a, ta, b, tb, beta, c)
        } else {
            gemm::gemm_c32::<128>(alpha, a, ta, b, tb, beta, c)
        }
    }

    #[inline]
    fn matrix_dot(x: &[Self], y: &[Self], _conjugate: bool) -> Self {
        simd::complex_dot_f32(x, y, _conjugate)
    }
}

impl Scalar for Complex64 {
    backend_dispatch!(gemm_c64, gemv_c64);

    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    fn hermitian_off_diagonal(
        rows: [&[Self]; 4],
        weights: [Self; 4],
        x: &[Self],
        y: &mut [Self],
    ) -> Option<[Self; 4]> {
        crate::backend::x86::hermitian_rows(rows, weights, x, y)
    }

    fn add_scaled_row(alpha: Self, x: &[Self], y: &mut [Self]) {
        simd::complex_axpy_f64(alpha, x, y);
    }

    #[cfg(feature = "sme2-gemm")]
    fn workspace_rank_k(
        workspace: &mut GemmWorkspace,
        a: MatrixRef<'_, Self>,
        out: &mut MatrixMut<'_, Self>,
        options: RankKOptions<Self>,
    ) -> bool {
        workspace.try_z_rank_k(a, out, options)
    }

    #[cfg(feature = "sme2-gemm")]
    fn workspace_gemm_checked(
        workspace: &mut GemmWorkspace,
        size: GemmSize,
        a: MatrixRef<'_, Self>,
        b: MatrixRef<'_, Self>,
        mut out: MatrixMut<'_, Self>,
        options: GemmOptions<Self>,
    ) -> GemmBackend {
        if workspace.try_zgemm(size, a, b, &mut out, options) {
            return GemmBackend::Sme;
        }
        gemm_checked(size, a, b, out, options);
        GemmBackend::Portable
    }

    fn packed_gemm(
        alpha: Self,
        a: MatrixRef<'_, Self>,
        ta: Transpose,
        b: MatrixRef<'_, Self>,
        tb: Transpose,
        beta: Self,
        c: &mut MatrixMut<'_, Self>,
    ) -> bool {
        let k = if ta == Transpose::None {
            a.cols()
        } else {
            a.rows()
        };
        if k <= 256 {
            gemm::gemm_c64::<256>(alpha, a, ta, b, tb, beta, c)
        } else {
            gemm::gemm_c64::<128>(alpha, a, ta, b, tb, beta, c)
        }
    }

    #[inline]
    fn matrix_dot(x: &[Self], y: &[Self], _conjugate: bool) -> Self {
        simd::complex_dot_f64(x, y, _conjugate)
    }
}

pub(crate) const fn use_tiled_triangular_left<T: MatrixScalar>() -> bool {
    T::TILED_TRIANGULAR_LEFT
}

#[inline]
pub(crate) fn matrix_dot<T: MatrixScalar>(x: &[T], y: &[T]) -> T {
    debug_assert_eq!(x.len(), y.len());
    T::matrix_dot(x, y, false)
}

#[inline]
pub(crate) fn matrix_dot_adjoint<T: MatrixScalar>(x: &[T], y: &[T]) -> T {
    debug_assert_eq!(x.len(), y.len());
    T::matrix_dot(x, y, true).conj()
}

#[inline]
pub(crate) fn four_row_dot<T: MatrixScalar>(rows: [&[T]; 4], x: &[T]) -> Option<[T; 4]> {
    T::four_row_dot(rows, x)
}

pub(crate) fn try_gemv_transposed<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    x: &[T],
    y: &mut [T],
) -> bool {
    T::gemv_transposed(alpha, a, x, y)
}

pub(crate) fn try_packed_gemm<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    ta: Transpose,
    b: MatrixRef<'_, T>,
    tb: Transpose,
    beta: T,
    c: &mut MatrixMut<'_, T>,
) -> bool {
    T::packed_gemm(alpha, a, ta, b, tb, beta, c)
}

pub(crate) fn try_packed_symm<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    side: Side,
    triangle: Triangle,
    beta: T,
    c: &mut MatrixMut<'_, T>,
) -> bool {
    T::packed_symm(alpha, a, b, side, triangle, beta, c)
}
