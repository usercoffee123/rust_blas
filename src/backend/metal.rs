//! Explicit, synchronous GPU offload for FP32 GEMM.

use std::sync::OnceLock;

use blas_rust_metal::{Gemm, Metal, PreparedRhs};

use crate::{
    backend::{self, GemmCall, KernelBackend},
    ops::{prepare_gemm, GemmSize},
    GemmBackend, GemmOptions, GemmWorkspace, MatrixOutput, MatrixRef, OperationError, Transpose,
};

/// Backend used by a [`MetalWorkspace`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalGemmBackend {
    /// Apple Metal Performance Shaders completed the multiplication.
    Metal,
    /// The operation ran on the CPU instead.
    Cpu(GemmBackend),
}

/// An immutable right-hand operand for repeated FP32 GEMM calls.
///
/// Created by [`MetalWorkspace::prepare_rhs`]. The host view stays borrowed
/// for CPU fallback. When preparation succeeds, a Metal buffer holds a copy
/// of its elements so subsequent calls do not need to stage B again.
pub struct MetalRhs<'a> {
    host: MatrixRef<'a, f32>,
    device: Option<PreparedRhs>,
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
    /// first eligible job or a call to [`Self::is_available`] or
    /// [`Self::prepare_rhs`] with a nonempty operand.
    pub fn new() -> Self {
        Self::with_cpu_fallback(GemmWorkspace::new())
    }

    /// Creates a workspace with an explicit CPU fallback policy and scratch.
    pub fn with_cpu_fallback(cpu: GemmWorkspace) -> Self {
        Self {
            gpu: OnceLock::new(),
            cpu,
        }
    }

    /// Whether this workspace can initialize a supported Metal device.
    /// This probes the device if it has not already been opened or checked.
    pub fn is_available(&self) -> bool {
        self.gpu().is_some()
    }

    /// Prepares B for repeated products and retains its host view for fallback.
    ///
    /// With Metal available, this initializes the device if needed and makes
    /// a one-time copy into a shared Metal buffer, excluding host row padding.
    /// If the device or allocation is unavailable, the returned operand still
    /// works. The borrow prevents B from changing until the operand is dropped.
    /// Prepare the stored orientation and pass `op_b` at multiplication time.
    pub fn prepare_rhs<'a>(&self, b: MatrixRef<'a, f32>) -> MetalRhs<'a> {
        let device = if b.rows() == 0 || b.cols() == 0 {
            None
        } else {
            self.gpu().and_then(|gpu| {
                gpu.prepare_rhs(b.rows(), b.cols(), b.row_stride(), b.backing_slice())
            })
        };
        MetalRhs { host: b, device }
    }

    /// Prepares B only when the supplied product is eligible for GPU offload
    /// with a prepared operand. The output is used only to validate the layout.
    pub fn prepare_rhs_for<'a, 'out>(
        &self,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'a, f32>,
        out: impl Into<MatrixOutput<'out, f32>>,
        options: GemmOptions<f32>,
    ) -> Result<Option<MetalRhs<'a>>, OperationError> {
        let (size, out) = prepare_gemm(a, b, out.into(), &options)?;
        Ok(self
            .offload_candidate(size, &a, &b, &out, options, true)
            .then(|| self.prepare_rhs(b)))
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
        self.mul_mat(a, b, out.into(), options, None)
    }

    /// Computes `C = A × B` with a reusable right-hand operand.
    pub fn mul_mat_into_prepared_rhs<'out>(
        &mut self,
        a: MatrixRef<'_, f32>,
        b: &MetalRhs<'_>,
        out: impl Into<MatrixOutput<'out, f32>>,
    ) -> Result<MetalGemmBackend, OperationError> {
        self.mul_mat_into_with_prepared_rhs(a, b, out, GemmOptions::default())
    }

    /// Computes `C = alpha × op(A) × op(B) + beta × C` using a prepared B.
    ///
    /// The workspace still selects the CPU for jobs unlikely to benefit from
    /// Metal, and falls back to the host view if a GPU call fails.
    pub fn mul_mat_into_with_prepared_rhs<'out>(
        &mut self,
        a: MatrixRef<'_, f32>,
        b: &MetalRhs<'_>,
        out: impl Into<MatrixOutput<'out, f32>>,
        options: GemmOptions<f32>,
    ) -> Result<MetalGemmBackend, OperationError> {
        self.mul_mat(a, b.host, out.into(), options, b.device.as_ref())
    }

    fn gpu(&self) -> Option<&Metal> {
        self.gpu.get_or_init(Metal::detect).as_ref()
    }

    fn offload_candidate(
        &self,
        GemmSize { m, n, k }: GemmSize,
        a: &MatrixRef<'_, f32>,
        b: &MatrixRef<'_, f32>,
        out: &crate::MatrixMut<'_, f32>,
        options: GemmOptions<f32>,
        prepared: bool,
    ) -> bool {
        #[cfg(feature = "sme")]
        let has_sme_alternative = self.cpu.can_use_sme_f32(a, b, out, options);
        #[cfg(not(feature = "sme"))]
        let has_sme_alternative = {
            let _ = (a, b, out);
            false
        };
        options.alpha != 0.
            && options.alpha.is_finite()
            && options.beta.is_finite()
            && worth_offloading(m, n, k, has_sme_alternative, prepared)
    }

    fn mul_mat(
        &mut self,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'_, f32>,
        out: MatrixOutput<'_, f32>,
        options: GemmOptions<f32>,
        prepared: Option<&PreparedRhs>,
    ) -> Result<MetalGemmBackend, OperationError> {
        let (size, mut out) = prepare_gemm(a, b, out, &options)?;
        if self.offload_candidate(size, &a, &b, &out, options, prepared.is_some()) {
            let mut kernel = MetalKernel {
                device: &mut self.gpu,
                prepared,
            };
            if backend::try_gemm(&mut kernel, size, a, b, &mut out, options) {
                return Ok(MetalGemmBackend::Metal);
            }
        }

        Ok(MetalGemmBackend::Cpu(
            self.cpu.mul_mat_checked(size, a, b, out, options),
        ))
    }
}

struct MetalKernel<'a> {
    device: &'a mut OnceLock<Option<Metal>>,
    prepared: Option<&'a PreparedRhs>,
}

impl KernelBackend for MetalKernel<'_> {
    fn name(&self) -> &'static str {
        "metal"
    }

    fn gemm_f32(&mut self, call: GemmCall<'_, f32>) -> bool {
        self.device.get_or_init(Metal::detect);
        let Some(gpu) = self.device.get_mut().and_then(Option::as_mut) else {
            return false;
        };
        let (m, n, k) = call.dimensions();
        let options = call.options();
        let (a, b, mut out) = call.into_views();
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
        let a = a.backing_slice();
        let c = out.backing_slice_mut();
        match self.prepared {
            Some(rhs) => gpu.try_gemm_prepared(params, a, rhs, c),
            None => gpu.try_gemm(params, a, b.backing_slice(), c),
        }
    }
}

impl Default for MetalWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

fn worth_offloading(
    m: usize,
    n: usize,
    k: usize,
    has_sme_alternative: bool,
    prepared_rhs: bool,
) -> bool {
    // M4 end-to-end crossover, including staging and the synchronous wait.
    let min_mk = m.min(k);
    let min_dim = min_mk.min(n);
    let work = || (m as u64).saturating_mul(n as u64).saturating_mul(k as u64);
    if !has_sme_alternative {
        // On M4, 224³ has little margin over staging and submission, while
        // 256³ and high-work shapes with each dimension >= 16 pay for them.
        return min_dim >= 256 || (min_dim >= 16 && work() >= 32 * 1024 * 1024);
    }

    // Wide output can pay off sooner, particularly with deep K. Near the
    // shallower crossover, odd widths were less consistent against SME.
    let deep_wide_rows = if prepared_rhs { 64 } else { 128 };
    let wide =
        n >= 4096 && ((m >= deep_wide_rows && k >= 2048) || (m >= 256 && k >= 1024 && n % 64 == 0));
    // SME takes a different path for very narrow output. Large A can pay
    // for GPU staging even at low N, but a similarly small M or K does not.
    let tall_thin = n >= 16 && ((n <= 32 && min_mk >= 3072) || (n <= 64 && min_mk >= 4096));
    let large = min_dim >= 1024 && work() >= 1792_u64.pow(3);
    wide || tall_thin || large
}

#[cfg(test)]
mod tests {
    use super::{worth_offloading, MetalGemmBackend, MetalWorkspace};
    use crate::MatrixRef;

    fn check_routes(sme: bool, prepared: bool, cases: &[(usize, usize, usize, bool)]) {
        for &(m, n, k, use_metal) in cases {
            assert_eq!(
                worth_offloading(m, n, k, sme, prepared),
                use_metal,
                "Metal route for {m}x{n}x{k} (SME={sme}, prepared={prepared})"
            );
        }
    }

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
    fn invalid_offload_candidate_does_not_probe_metal() {
        let mut workspace = MetalWorkspace::new();
        let a = vec![1.; 256 * 256];
        let b = vec![2.; 255 * 256];
        let mut out = vec![7.; 256 * 256];
        assert_eq!(
            workspace.mul_mat_into(
                MatrixRef::new(&a, 256, 256).unwrap(),
                MatrixRef::new(&b, 255, 256).unwrap(),
                &mut out,
            ),
            Err(crate::OperationError::InnerDimension {
                a_cols: 256,
                b_rows: 255,
            })
        );
        assert!(workspace.gpu.get().is_none());
        assert!(out.iter().all(|&value| value == 7.));
    }

    #[test]
    fn prepared_operand_uses_host_view_when_metal_is_unavailable() {
        let mut workspace = MetalWorkspace::new();
        assert!(workspace.gpu.set(None).is_ok());
        let a = MatrixRef::new(&[2., 3.], 1, 2).unwrap();
        let b = MatrixRef::with_stride(&[1., 2., -9., 3., 4.], 2, 2, 3).unwrap();
        let rhs = workspace.prepare_rhs(b);
        let mut out = [10., 20.];
        assert!(matches!(
            workspace
                .mul_mat_into_with_prepared_rhs(
                    a,
                    &rhs,
                    &mut out,
                    crate::GemmOptions {
                        op_b: crate::Transpose::Transpose,
                        alpha: 0.5,
                        beta: 0.5,
                        ..Default::default()
                    },
                )
                .unwrap(),
            MetalGemmBackend::Cpu(_)
        ));
        assert_eq!(out, [9., 19.]);

        let bad_a = MatrixRef::new(&[2.], 1, 1).unwrap();
        assert_eq!(
            workspace.mul_mat_into_prepared_rhs(bad_a, &rhs, &mut out),
            Err(crate::OperationError::InnerDimension {
                a_cols: 1,
                b_rows: 2,
            })
        );
        assert_eq!(out, [9., 19.]);
    }

    #[test]
    fn empty_prepared_operand_does_not_probe_metal() {
        let workspace = MetalWorkspace::new();
        let rhs = workspace.prepare_rhs(MatrixRef::new(&[], 0, 4).unwrap());
        assert!(rhs.device.is_none());
        assert!(workspace.gpu.get().is_none());
    }

    #[test]
    fn crossover_accounts_for_cpu_kernel_and_skinny_shapes() {
        check_routes(
            true,
            false,
            &[
                (1408, 1408, 1408, false),
                (1536, 1536, 1536, false),
                (1664, 1664, 1664, false),
                (1792, 1792, 1792, true),
                (64, 2048, 2048, false),
            ],
        );
        check_routes(
            false,
            false,
            &[
                (224, 224, 224, false),
                (256, 256, 256, true),
                (16, 1024, 2048, true),
                (2048, 16, 1024, true),
                (1024, 2048, 16, true),
                (16, 1023, 2048, false),
                (15, 4096, 4096, false),
            ],
        );
    }

    #[test]
    fn wide_sme_exception_is_directional() {
        check_routes(
            true,
            false,
            &[
                (256, 4096, 1024, true),
                (257, 4097, 1025, false),
                (128, 4096, 2048, true),
                (64, 4096, 2048, false),
                (4096, 256, 1024, false),
                (192, 4096, 1024, false),
                (256, 3072, 1024, false),
                (256, 4096, 768, false),
            ],
        );
    }

    #[test]
    fn tall_thin_sme_rule_only_applies_to_narrow_output() {
        check_routes(
            true,
            false,
            &[
                (3072, 32, 3072, true),
                (4096, 64, 4096, true),
                (4096, 96, 4096, false),
                (3072, 64, 3072, false),
                (32, 3072, 3072, false),
                (3072, 3072, 32, false),
            ],
        );
    }

    #[test]
    fn prepared_rhs_brings_deep_wide_jobs_across_the_sme_crossover() {
        check_routes(
            true,
            true,
            &[
                (64, 4096, 2048, true),
                (63, 4096, 2048, false),
                (64, 4096, 1536, false),
                (64, 3072, 2048, false),
            ],
        );
    }
}
