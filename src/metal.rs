//! Explicit, synchronous GPU offload for FP32 GEMM.

use std::sync::OnceLock;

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
    gpu: OnceLock<Option<Metal>>,
    cpu: GemmWorkspace,
}

impl MetalWorkspace {
    /// Prepares the CPU fallback. The Metal device is opened lazily on the
    /// first eligible job or an explicit call to [`Self::is_available`].
    pub fn new() -> Self {
        Self {
            gpu: OnceLock::new(),
            cpu: GemmWorkspace::new(),
        }
    }

    /// Whether this workspace can initialize a supported Metal device.
    /// This probes the device if it has not already been opened or checked.
    pub fn is_available(&self) -> bool {
        self.gpu.get_or_init(Metal::detect).is_some()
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
            check_gemm((m, k), (bk, n), (out.rows(), out.cols()))?;
            self.gpu.get_or_init(Metal::detect);
            if let Some(gpu) = self.gpu.get_mut().and_then(Option::as_mut) {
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
    let min_dim = m.min(n).min(k);
    let work = || m.saturating_mul(n).saturating_mul(k);
    if !has_sme_alternative {
        // A narrow dimension is not a reason to keep a high-work GEMM on
        // portable Rust. Keep very thin or low-work cases on the CPU.
        return min_dim >= 384 || (min_dim >= 32 && work() >= 64 * 1024 * 1024);
    }

    // Wide output can pay off sooner. The same work with M and N swapped
    // is not equivalent because the SME fallback handles tall output better.
    let wide = m >= 256 && n >= 4096 && k >= 1024;
    let large = min_dim >= 1024 && work() >= 1536_usize.pow(3);
    wide || large
}

#[cfg(test)]
mod tests {
    use super::{worth_offloading, MetalGemmBackend, MetalWorkspace};
    use crate::MatrixRef;

    #[test]
    fn cpu_only_jobs_do_not_probe_metal() {
        let mut workspace = MetalWorkspace::new();
        let a = MatrixRef::new(&[2.], 1, 1).unwrap();
        let b = MatrixRef::new(&[3.], 1, 1).unwrap();
        let mut output = [0.];
        assert!(matches!(
            workspace.mul_mat_into(a, b, &mut output).unwrap(),
            MetalGemmBackend::Cpu(_)
        ));
        assert_eq!(output, [6.]);
        assert!(workspace.gpu.get().is_none());
    }

    #[test]
    fn crossover_accounts_for_cpu_kernel_and_skinny_shapes() {
        assert!(!worth_offloading(1408, 1408, 1408, true));
        assert!(worth_offloading(1536, 1536, 1536, true));
        assert!(worth_offloading(384, 384, 384, false));
        assert!(worth_offloading(32, 1024, 2048, false));
        assert!(worth_offloading(64, 2048, 2048, false));
        assert!(!worth_offloading(32, 1023, 2048, false));
        assert!(!worth_offloading(31, 4096, 4096, false));
        assert!(!worth_offloading(64, 2048, 2048, true));
    }

    #[test]
    fn wide_sme_exception_is_directional() {
        assert!(worth_offloading(256, 4096, 1024, true));
        assert!(!worth_offloading(4096, 256, 1024, true));
        assert!(!worth_offloading(192, 4096, 1024, true));
        assert!(!worth_offloading(256, 3072, 1024, true));
        assert!(!worth_offloading(256, 4096, 768, true));
    }
}
