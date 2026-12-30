//! View-based dispatch and reusable scratch for repeated GEMM.
//!
//! Backends own their packing buffers and shape-specific policies. The
//! workspace validates operands, schedules row plans, and owns the fallback.

use crate::{
    backend::{self, KernelBackend},
    level2,
    ops::{check_gemv, prepare_gemm, GemmSize},
    GemmOptions, GemvBackend, GemvOptions, MatrixMut, MatrixOutput, MatrixRef, MatrixScalar,
    OperationError,
};

#[cfg(feature = "sme")]
use crate::backend::sme::SmeGemm;

mod cpu;
#[cfg(any(feature = "threading", feature = "sme2-gemm"))]
mod parallel;

#[cfg(feature = "threading")]
use parallel::ParallelGemm;

/// Kernel used by a successful workspace multiplication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmBackend {
    /// One or more output tiles used the portable Rust kernel.
    Portable,
    /// All output tiles used the opt-in Arm SME backend.
    Sme,
    /// A registered backend completed the operation.
    Custom(&'static str),
}

/// Reuses packing buffers and worker threads across matrix products.
///
/// Use [`Self::new`] to select an eligible native backend, or
/// [`Self::portable`] to disable native acceleration. [`Default`] is also
/// portable and does not probe the CPU.
#[derive(Default)]
pub struct GemmWorkspace {
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    x86: Option<backend::x86::X86>,
    backend: Option<Box<dyn KernelBackend + Send + Sync>>,
    #[cfg(feature = "threading")]
    parallel: Option<ParallelGemm>,
    #[cfg(feature = "sme")]
    sme: Option<SmeGemm>,
}

impl GemmWorkspace {
    /// Overwrites a row-major buffer with A × B and reports the backend.
    /// The same call works for real and complex values. Pass a [`MatrixMut`]
    /// for padded output instead of a slice, array, or `Vec`.
    #[inline]
    pub fn mul_mat_into<'out, T: MatrixScalar + 'out>(
        &mut self,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        out: impl Into<MatrixOutput<'out, T>>,
    ) -> Result<GemmBackend, OperationError> {
        self.mul_mat_into_with(a, b, out, GemmOptions::default())
    }

    /// Multiplies with optional transpose, alpha, and beta. Output dimensions
    /// are inferred from the effective inputs for a dense output buffer.
    /// Native support is available for eligible real and complex products.
    /// Unhandled shapes, coefficients, and layouts use portable Rust.
    #[inline]
    pub fn mul_mat_into_with<'out, T: MatrixScalar + 'out>(
        &mut self,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        out: impl Into<MatrixOutput<'out, T>>,
        options: GemmOptions<T>,
    ) -> Result<GemmBackend, OperationError> {
        let (size, out) = prepare_gemm(a, b, out.into(), &options)?;
        Ok(self.mul_mat_checked(size, a, b, out, options))
    }

    /// Installs a backend ahead of this workspace's existing CPU policy.
    ///
    /// A declined operation uses the existing fallback. The backend is called
    /// on the caller's thread with the full operation. It manages any workers
    /// of its own. Use [Self::mul_mat_into_using] for a borrowed backend
    /// that cannot move between threads.
    pub fn with_backend(mut self, backend: impl KernelBackend + Send + Sync + 'static) -> Self {
        self.backend = Some(Box::new(backend));
        self
    }

    /// Tries a borrowed backend for this matrix product before the usual
    /// workspace dispatch. Backends with thread-affine state can use this
    /// method to reuse a device context across calls.
    pub fn mul_mat_into_using<'out, T: MatrixScalar + 'out>(
        &mut self,
        backend: &mut dyn KernelBackend,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        out: impl Into<MatrixOutput<'out, T>>,
        options: GemmOptions<T>,
    ) -> Result<GemmBackend, OperationError> {
        let (size, mut out) = prepare_gemm(a, b, out.into(), &options)?;
        Ok(
            if backend::try_gemm(backend, size, a, b, &mut out, options) {
                GemmBackend::Custom(backend.name())
            } else {
                self.mul_mat_checked(size, a, b, out, options)
            },
        )
    }

    #[inline]
    pub(crate) fn mul_mat_checked<T: MatrixScalar>(
        &mut self,
        size: GemmSize,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        mut out: MatrixMut<'_, T>,
        options: GemmOptions<T>,
    ) -> GemmBackend {
        if let Some(kernel) = self.backend.as_deref_mut() {
            if backend::try_gemm(kernel, size, a, b, &mut out, options) {
                return GemmBackend::Custom(kernel.name());
            }
        }
        #[cfg(all(feature = "x86", target_arch = "x86_64"))]
        if let Some(kernel) = &mut self.x86 {
            #[cfg(feature = "threading")]
            if let Some(pool) = &mut self.parallel {
                let plan = backend::RowPlan::for_work(
                    size,
                    pool.workers.len(),
                    24,
                    768 * 1024,
                    backend::x86::MR,
                );
                if plan.workers > 1
                    && options.alpha != T::zero()
                    && backend::x86::eligible(size.m, size.n, size.k)
                {
                    return pool.run(a, b, out, options, plan, |ws, a, b, out, options| {
                        ws.mul_mat_checked(size.with_rows(out.rows()), a, b, out, options)
                    });
                }
            }
            if backend::try_gemm(kernel, size, a, b, &mut out, options) {
                return GemmBackend::Custom(kernel.name());
            }
        }
        T::workspace_gemm_checked(self, size, a, b, out, options)
    }

    /// Computes a matrix-vector product using the registered backend if it
    /// supports the request, then tries the built-in CPU kernels.
    pub fn mul_vec_into_with<T: MatrixScalar>(
        &mut self,
        a: MatrixRef<'_, T>,
        x: &[T],
        y: &mut [T],
        options: GemvOptions<T>,
    ) -> Result<GemvBackend, OperationError> {
        let (rows, cols) = a.op_shape(options.op);
        check_gemv(rows, cols, x.len(), y.len())?;
        Ok(self.mul_vec_checked(a, x, y, options))
    }

    /// Tries a borrowed backend for this matrix-vector product before the
    /// usual workspace dispatch.
    pub fn mul_vec_into_using<T: MatrixScalar>(
        &mut self,
        backend: &mut dyn KernelBackend,
        a: MatrixRef<'_, T>,
        x: &[T],
        y: &mut [T],
        options: GemvOptions<T>,
    ) -> Result<GemvBackend, OperationError> {
        let (rows, cols) = a.op_shape(options.op);
        check_gemv(rows, cols, x.len(), y.len())?;
        Ok(if backend::try_gemv(backend, a, x, y, options) {
            GemvBackend::Custom(backend.name())
        } else {
            self.mul_vec_checked(a, x, y, options)
        })
    }

    fn mul_vec_checked<T: MatrixScalar>(
        &mut self,
        a: MatrixRef<'_, T>,
        x: &[T],
        y: &mut [T],
        options: GemvOptions<T>,
    ) -> GemvBackend {
        if let Some(kernel) = self.backend.as_deref_mut() {
            if backend::try_gemv(kernel, a, x, y, options) {
                return GemvBackend::Custom(kernel.name());
            }
        }
        #[cfg(all(feature = "x86", target_arch = "x86_64"))]
        if let Some(kernel) = &mut self.x86 {
            if backend::try_gemv(kernel, a, x, y, options) {
                return GemvBackend::Custom(kernel.name());
            }
        }
        if self.try_builtin_gemv(a, x, y, options) {
            return GemvBackend::Sme2;
        }
        level2::gemv_checked(options.op, options.alpha, a, x, options.beta, y);
        GemvBackend::Portable
    }

    /// Uses the portable Rust implementation on every platform. This is
    /// also the behavior of [`Default`].
    pub fn portable() -> Self {
        Self::default()
    }

    /// FP32 view-only form of [`Self::mul_mat_into`].
    pub fn multiply_into(
        &mut self,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'_, f32>,
        out: MatrixMut<'_, f32>,
    ) -> Result<GemmBackend, OperationError> {
        self.mul_mat_into(a, b, out)
    }

    /// FP64 view-only form of [`Self::mul_mat_into_with`].
    pub fn multiply_f64_into_with(
        &mut self,
        a: MatrixRef<'_, f64>,
        b: MatrixRef<'_, f64>,
        out: MatrixMut<'_, f64>,
        options: GemmOptions<f64>,
    ) -> Result<GemmBackend, OperationError> {
        self.mul_mat_into_with(a, b, out, options)
    }
}
