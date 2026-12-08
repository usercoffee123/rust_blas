//! Explicit, synchronous GPU offload for FP32 GEMM.

use blas_rust_metal::{Gemm, Metal};

use crate::{
    level3::shape, ops::check_gemm, GemmBackend, GemmOptions, GemmWorkspace, MatrixOutput,
    MatrixRef, OperationError, Transpose,
};

/// Backend used by a [`MetalWorkspace`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalGemmBackend {
    /// Apple Metal Performance Shaders completed the multiplication.
    Metal,
    /// The operation ran on the CPU instead.
    Cpu(GemmBackend),
}

/// Opt-in workspace for offloading large FP32 products to Metal on Apple Silicon.
///
/// Calls take ordinary row-major CPU views and return with the result on the
/// CPU. Reuse the workspace to reuse the command queue and staging buffers.
/// Small problems, unavailable devices, and declined Metal jobs use the CPU.
/// Creating one does not change the behavior of other matrix APIs.
pub struct MetalWorkspace {
    gpu: Option<Metal>,
    cpu: GemmWorkspace,
}

impl MetalWorkspace {
    /// Detects Metal once and prepares the normal GEMM workspace for fallback.
    pub fn new() -> Self {
        Self {
            gpu: Metal::detect(),
            cpu: GemmWorkspace::new(),
        }
    }

    /// Whether this workspace could initialize a supported Metal device.
    pub fn is_available(&self) -> bool {
        self.gpu.is_some()
    }

    /// Computes `C = A × B` and reports the backend used.
    pub fn mul_mat_into<'out>(
        &mut self,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'_, f32>,
        out: impl Into<MatrixOutput<'out, f32>>,
    ) -> Result<MetalGemmBackend, OperationError> {
        self.mul_mat_into_with(a, b, out, GemmOptions::default())
    }

    /// Computes `C = alpha × op(A) × op(B) + beta × C`.
    ///
    /// Pass a matrix view when the destination has row padding. Shape errors
    /// leave the output unchanged. GPU and CPU accumulation can round differently.
    pub fn mul_mat_into_with<'out>(
        &mut self,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'_, f32>,
        out: impl Into<MatrixOutput<'out, f32>>,
        options: GemmOptions<f32>,
    ) -> Result<MetalGemmBackend, OperationError> {
        let (m, k) = shape(&a, options.op_a);
        let (bk, n) = shape(&b, options.op_b);
        let mut out = out.into().into_view(m, n)?;
        #[cfg(feature = "sme")]
        let has_sme_alternative = self.cpu.can_use_sme_f32(&a, &b, &out, options);
        #[cfg(not(feature = "sme"))]
        let has_sme_alternative = false;

        if options.alpha != 0.
            && options.alpha.is_finite()
            && options.beta.is_finite()
            && worth_offloading(m, n, k, has_sme_alternative)
        {
            if let Some(gpu) = &mut self.gpu {
                check_gemm((m, k), (bk, n), (out.rows(), out.cols()))?;
                let params = Gemm {
                    m,
                    n,
                    k,
                    lda: a.row_stride(),
                    ldb: b.row_stride(),
                    ldc: out.row_stride(),
                    transpose_a: options.op_a != Transpose::None,
                    transpose_b: options.op_b != Transpose::None,
                    alpha: options.alpha,
                    beta: options.beta,
                };
                if gpu.try_gemm(
                    params,
                    a.backing_slice(),
                    b.backing_slice(),
                    out.backing_slice_mut(),
                ) {
                    return Ok(MetalGemmBackend::Metal);
                }
            }
        }

        self.cpu
            .mul_mat_into_with(a, b, out, options)
            .map(MetalGemmBackend::Cpu)
    }
}

impl Default for MetalWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

fn worth_offloading(m: usize, n: usize, k: usize, has_sme_alternative: bool) -> bool {
    // M4 end-to-end crossover, including staging and the synchronous wait.
    // Keep thin shapes on the CPU even when they have a large work count.
    let (min_dim, min_work) = if has_sme_alternative {
        (1024, 1536 * 1536 * 1536)
    } else {
        (384, 512 * 512 * 512)
    };
    m.min(n).min(k) >= min_dim && m.saturating_mul(n).saturating_mul(k) >= min_work
}

#[cfg(test)]
mod tests {
    use super::worth_offloading;

    #[test]
    fn crossover_accounts_for_cpu_kernel_and_skinny_shapes() {
        assert!(!worth_offloading(1024, 1024, 1024, true));
        assert!(worth_offloading(1536, 1536, 1536, true));
        assert!(worth_offloading(512, 512, 512, false));
        assert!(!worth_offloading(128, 4096, 4096, false));
        assert!(!worth_offloading(512, 4096, 4096, true));
    }
}
