//! Extension points for synchronous BLAS kernels on host matrix views.
//!
//! A backend owns its packing buffers, device state, and selection policy.
//! The workspace checks shapes before calling it and supplies a CPU fallback
//! for operations it declines. See the repository's backend guide for
//! integration details.

use crate::{
    ops::GemmSize, Complex32, Complex64, GemmOptions, GemvOptions, MatrixMut, MatrixRef,
    MatrixScalar,
};

#[cfg(any(feature = "cuda", feature = "cuda-rust"))]
pub(crate) mod cuda;
#[cfg(feature = "metal")]
pub(crate) mod metal;
pub(crate) mod portable;
#[cfg(feature = "sme")]
pub(crate) mod sme;
#[cfg(all(feature = "x86", target_arch = "x86_64"))]
pub mod x86;

// The backend supplies row alignment and the CPU scheduler owns the workers.
#[cfg(feature = "threading")]
pub(crate) struct RowPlan {
    pub(crate) workers: usize,
    pub(crate) row_multiple: usize,
}

#[cfg(feature = "threading")]
impl RowPlan {
    pub(crate) fn for_work(
        size: GemmSize,
        limit: usize,
        min_rows_per_worker: usize,
        min_work_per_worker: usize,
        row_multiple: usize,
    ) -> Self {
        let work = size.m.saturating_mul(size.n).saturating_mul(size.k);
        let workers = limit
            .min(size.m / min_rows_per_worker)
            .min(work / min_work_per_worker)
            .max(1);
        Self {
            workers,
            row_multiple,
        }
    }

    pub(crate) fn portable(size: GemmSize, limit: usize) -> Self {
        Self::for_work(size, limit, 64, 2 * 1024 * 1024, 1)
    }
}

/// A checked matrix product, `C = alpha * op(A) * op(B) + beta * C`.
pub struct GemmCall<'a, T> {
    pub(crate) size: GemmSize,
    pub(crate) a: MatrixRef<'a, T>,
    pub(crate) b: MatrixRef<'a, T>,
    pub(crate) out: MatrixMut<'a, T>,
    pub(crate) options: GemmOptions<T>,
}

impl<'a, T: Copy> GemmCall<'a, T> {
    /// The effective product dimensions as `(m, n, k)`.
    pub fn dimensions(&self) -> (usize, usize, usize) {
        (self.size.m, self.size.n, self.size.k)
    }

    /// The multipliers and operations to apply to the stored views.
    pub fn options(&self) -> GemmOptions<T> {
        self.options
    }

    /// The stored A and B views and the writable row-major destination.
    pub fn into_views(self) -> (MatrixRef<'a, T>, MatrixRef<'a, T>, MatrixMut<'a, T>) {
        (self.a, self.b, self.out)
    }
}

/// A checked matrix-vector product, `y = alpha * op(A) * x + beta * y`.
pub struct GemvCall<'a, T> {
    pub(crate) a: MatrixRef<'a, T>,
    pub(crate) x: &'a [T],
    pub(crate) y: &'a mut [T],
    pub(crate) options: GemvOptions<T>,
}

impl<'a, T: Copy> GemvCall<'a, T> {
    /// The effective matrix dimensions as `(rows, columns)`.
    pub fn dimensions(&self) -> (usize, usize) {
        (self.y.len(), self.x.len())
    }

    /// The multipliers and operation to apply to the stored view.
    pub fn options(&self) -> GemvOptions<T> {
        self.options
    }

    /// The stored A view, input vector, and writable destination.
    pub fn into_views(self) -> (MatrixRef<'a, T>, &'a [T], &'a mut [T]) {
        (self.a, self.x, self.y)
    }
}

macro_rules! optional_kernel {
    ($method:ident, $call:ident, $scalar:ty, $doc:literal) => {
        #[doc = $doc]
        fn $method(&mut self, _call: $call<'_, $scalar>) -> bool {
            false
        }
    };
}

/// Optional stateful BLAS kernels for a CPU instruction set or a device.
///
/// Implement only the operations and precisions the backend supports. Each
/// call has valid dimensions and may have strided matrix rows. Return
/// `true` after writing the complete logical output on the host. Preserve
/// row padding and treat a zero `beta` as an overwrite. A CPU fallback can
/// run after `false`, so leave the entire destination intact on that path.
///
/// Probe instruction sets or devices before using them. The backend manages
/// its own execution resources, including CPU worker limits and device
/// synchronization. The workspace offers a whole operation to the backend
/// before partitioning any CPU fallback.
pub trait KernelBackend {
    /// Label used in execution reports, for example `"avx2"` or `"cuda"`.
    fn name(&self) -> &'static str;

    optional_kernel!(
        gemm_f32,
        GemmCall,
        f32,
        "Attempts a single-precision matrix product."
    );
    optional_kernel!(
        gemm_f64,
        GemmCall,
        f64,
        "Attempts a double-precision matrix product."
    );
    optional_kernel!(
        gemm_c32,
        GemmCall,
        Complex32,
        "Attempts a complex single-precision matrix product."
    );
    optional_kernel!(
        gemm_c64,
        GemmCall,
        Complex64,
        "Attempts a complex double-precision matrix product."
    );
    optional_kernel!(
        gemv_f32,
        GemvCall,
        f32,
        "Attempts a single-precision matrix-vector product."
    );
    optional_kernel!(
        gemv_f64,
        GemvCall,
        f64,
        "Attempts a double-precision matrix-vector product."
    );
    optional_kernel!(
        gemv_c32,
        GemvCall,
        Complex32,
        "Attempts a complex single-precision matrix-vector product."
    );
    optional_kernel!(
        gemv_c64,
        GemvCall,
        Complex64,
        "Attempts a complex double-precision matrix-vector product."
    );
}

#[inline]
pub(crate) fn try_gemm<T: MatrixScalar>(
    backend: &mut dyn KernelBackend,
    size: GemmSize,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    out: &mut MatrixMut<'_, T>,
    options: GemmOptions<T>,
) -> bool {
    size.m != 0
        && size.n != 0
        && size.k != 0
        && options.alpha != T::zero()
        && T::try_backend_gemm(
            backend,
            GemmCall {
                size,
                a,
                b,
                out: out.reborrow(),
                options,
            },
        )
}

#[inline]
pub(crate) fn try_gemv<T: MatrixScalar>(
    backend: &mut dyn KernelBackend,
    a: MatrixRef<'_, T>,
    x: &[T],
    y: &mut [T],
    options: GemvOptions<T>,
) -> bool {
    !x.is_empty()
        && !y.is_empty()
        && options.alpha != T::zero()
        && T::try_backend_gemv(backend, GemvCall { a, x, y, options })
}
