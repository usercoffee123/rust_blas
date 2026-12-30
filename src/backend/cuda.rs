//! Explicit, synchronous GPU offload for FP32 GEMM.

use std::cell::OnceCell;

use blas_rust_cuda::{Cuda, Gemm, PreparedRhs};

use crate::{
    backend::{self, GemmCall, KernelBackend},
    ops::{prepare_gemm, GemmSize},
    GemmBackend, GemmOptions, GemmWorkspace, MatrixOutput, MatrixRef, OperationError, Transpose,
};

/// Backend used by a [`CudaWorkspace`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaGemmBackend {
    /// The workspace's selected CUDA GPU kernel completed the multiplication.
    Cuda,
    /// The operation ran on the CPU instead.
    Cpu(GemmBackend),
}

/// An immutable right-hand operand for repeated FP32 GEMM calls.
///
/// Created by [`CudaWorkspace::prepare_rhs`]. The host view stays borrowed
/// for CPU fallback. When preparation succeeds, a CUDA buffer holds a copy
/// of its elements so subsequent calls do not need to stage B again.
pub struct CudaRhs<'a> {
    host: MatrixRef<'a, f32>,
    device: Option<PreparedRhs>,
}

/// Opt-in workspace for offloading large FP32 products to CUDA on NVIDIA GPUs.
///
/// Calls take ordinary row-major CPU views and return with the result on the
/// CPU. Reuse the workspace to reuse the kernel, stream and staging buffers.
/// Small problems, unavailable devices, and declined CUDA jobs use the CPU.
/// Creating one does not change the behavior of other matrix APIs.
pub struct CudaWorkspace {
    gpu: OnceCell<Option<Cuda>>,
    open: fn() -> Option<Cuda>,
    cpu: GemmWorkspace,
    allow_tf32: bool,
}

impl CudaWorkspace {
    /// Selects cuBLAS when the `cuda` feature is enabled, otherwise the Rust GPU kernel.
    /// Prepares the CPU fallback. The CUDA device is opened lazily on the
    /// first eligible job or a call to [`Self::is_available`] or
    /// [`Self::prepare_rhs`] with a nonempty operand.
    pub fn new() -> Self {
        Self::with_cpu_fallback(GemmWorkspace::new())
    }

    /// Creates a workspace with an explicit CPU fallback policy and scratch.
    pub fn with_cpu_fallback(cpu: GemmWorkspace) -> Self {
        #[cfg(feature = "cuda")]
        let open = Cuda::detect;
        #[cfg(not(feature = "cuda"))]
        let open = Cuda::detect_rust;
        Self::with_engine(cpu, open)
    }

    /// Selects the Rust FP32 GPU kernel, even when cuBLAS is also enabled.
    /// GPU failures use the CPU fallback directly and never switch to cuBLAS.
    #[cfg(feature = "cuda-rust")]
    pub fn rust() -> Self {
        Self::rust_with_cpu_fallback(GemmWorkspace::new())
    }

    /// Selects the Rust GPU kernel with an explicit CPU fallback and scratch.
    #[cfg(feature = "cuda-rust")]
    pub fn rust_with_cpu_fallback(cpu: GemmWorkspace) -> Self {
        Self::with_engine(cpu, Cuda::detect_rust)
    }

    fn with_engine(cpu: GemmWorkspace, open: fn() -> Option<Cuda>) -> Self {
        Self {
            gpu: OnceCell::new(),
            open,
            cpu,
            allow_tf32: false,
        }
    }

    /// Enables or disables fast TF32 input conversion for cuBLAS. The
    /// default uses full FP32. TF32 can change numerical results and only
    /// affects products that actually run on cuBLAS. The Rust kernel always uses FP32.
    pub fn set_allow_tf32(&mut self, allow: bool) {
        self.allow_tf32 = allow;
    }

    /// Whether this workspace can initialize a supported CUDA device.
    /// This probes the device if it has not already been opened or checked.
    pub fn is_available(&self) -> bool {
        self.gpu().is_some_and(Cuda::is_usable)
    }

    /// Prepares B for repeated products and retains its host view for fallback.
    ///
    /// With CUDA available, this initializes the device if needed and makes
    /// a one-time copy into a device buffer, excluding host row padding.
    /// If the device or allocation is unavailable, the returned operand still
    /// works. The borrow prevents B from changing until the operand is dropped.
    /// Prepare the stored orientation and pass `op_b` at multiplication time.
    /// Use the same workspace to reuse this device copy. Other workspaces
    /// use the original host operand on their CPU fallback.
    pub fn prepare_rhs<'a>(&self, b: MatrixRef<'a, f32>) -> CudaRhs<'a> {
        let device = if b.rows() == 0 || b.cols() == 0 {
            None
        } else {
            self.gpu().and_then(|gpu| {
                gpu.prepare_rhs(b.rows(), b.cols(), b.row_stride(), b.backing_slice())
            })
        };
        CudaRhs { host: b, device }
    }

    /// Prepares B only when the supplied product is eligible for GPU offload
    /// with a prepared operand. The output is used only to validate the layout.
    pub fn prepare_rhs_for<'a, 'out>(
        &self,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'a, f32>,
        out: impl Into<MatrixOutput<'out, f32>>,
        options: GemmOptions<f32>,
    ) -> Result<Option<CudaRhs<'a>>, OperationError> {
        let (size, _) = prepare_gemm(a, b, out.into(), &options)?;
        Ok(self
            .offload_candidate(size, options, true)
            .then(|| self.prepare_rhs(b)))
    }

    /// Computes `C = A × B` and reports the backend used.
    pub fn mul_mat_into<'out>(
        &mut self,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'_, f32>,
        out: impl Into<MatrixOutput<'out, f32>>,
    ) -> Result<CudaGemmBackend, OperationError> {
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
    ) -> Result<CudaGemmBackend, OperationError> {
        self.mul_mat(a, b, out.into(), options, None)
    }

    /// Computes `C = A × B` with a reusable right-hand operand.
    pub fn mul_mat_into_prepared_rhs<'out>(
        &mut self,
        a: MatrixRef<'_, f32>,
        b: &CudaRhs<'_>,
        out: impl Into<MatrixOutput<'out, f32>>,
    ) -> Result<CudaGemmBackend, OperationError> {
        self.mul_mat_into_with_prepared_rhs(a, b, out, GemmOptions::default())
    }

    /// Computes `C = alpha × op(A) × op(B) + beta × C` using a prepared B.
    ///
    /// The workspace still selects the CPU for jobs unlikely to benefit from
    /// CUDA, and falls back to the host view if a GPU call fails.
    pub fn mul_mat_into_with_prepared_rhs<'out>(
        &mut self,
        a: MatrixRef<'_, f32>,
        b: &CudaRhs<'_>,
        out: impl Into<MatrixOutput<'out, f32>>,
        options: GemmOptions<f32>,
    ) -> Result<CudaGemmBackend, OperationError> {
        let Some(device) = b.device.as_ref() else {
            return self
                .cpu
                .mul_mat_into_with(a, b.host, out, options)
                .map(CudaGemmBackend::Cpu);
        };
        self.mul_mat(a, b.host, out.into(), options, Some(device))
    }

    fn gpu(&self) -> Option<&Cuda> {
        self.gpu.get_or_init(self.open).as_ref()
    }

    fn kernel<'a>(&'a mut self, prepared: Option<&'a PreparedRhs>) -> Option<CudaKernel<'a>> {
        self.gpu.get_or_init(self.open);
        Some(CudaKernel {
            device: self.gpu.get_mut()?.as_mut()?,
            prepared,
            allow_tf32: self.allow_tf32,
        })
    }

    fn offload_candidate(
        &self,
        GemmSize { m, n, k }: GemmSize,
        options: GemmOptions<f32>,
        prepared: bool,
    ) -> bool {
        if options.alpha == 0.
            || !options.alpha.is_finite()
            || !options.beta.is_finite()
            || m.min(n).min(k) == 0
            || m.max(n).max(k) > i32::MAX as usize
        {
            return false;
        }
        // Avoid cold initialization for small jobs. Once warm, require
        // enough arithmetic to amortize launch and host/device transfers.
        // Prepared B removes k*n input elements even for a single-row A.
        let (m, n, k) = (m as u128, n as u128, k as u128);
        let work = m * n * k;
        let upload_b = if prepared { 0 } else { k * n };
        let output_traffic = m * n * if options.beta == 0. { 1 } else { 2 };
        let transfers = m * k + upload_b + output_traffic;
        let minimum = if prepared || self.gpu.get().is_some() {
            1 << 20
        } else {
            1 << 24
        };
        work >= minimum && work >= 8 * transfers
    }

    fn mul_mat(
        &mut self,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'_, f32>,
        out: MatrixOutput<'_, f32>,
        options: GemmOptions<f32>,
        prepared: Option<&PreparedRhs>,
    ) -> Result<CudaGemmBackend, OperationError> {
        let (size, mut out) = prepare_gemm(a, b, out, &options)?;
        if self.offload_candidate(size, options, prepared.is_some())
            && self.kernel(prepared).is_some_and(|mut kernel| {
                backend::try_gemm(&mut kernel, size, a, b, &mut out, options)
            })
        {
            return Ok(CudaGemmBackend::Cuda);
        }

        Ok(CudaGemmBackend::Cpu(
            self.cpu.mul_mat_checked(size, a, b, out, options),
        ))
    }
}

struct CudaKernel<'a> {
    device: &'a mut Cuda,
    prepared: Option<&'a PreparedRhs>,
    allow_tf32: bool,
}

impl KernelBackend for CudaKernel<'_> {
    fn name(&self) -> &'static str {
        "cuda"
    }

    fn gemm_f32(&mut self, call: GemmCall<'_, f32>) -> bool {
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
            allow_tf32: self.allow_tf32,
        };
        self.device.try_gemm(
            params,
            a.backing_slice(),
            b.backing_slice(),
            out.backing_slice_mut(),
            self.prepared,
        )
    }
}

impl Default for CudaWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_and_transfer_bound_jobs_do_not_probe_cuda() {
        let mut ws = CudaWorkspace::new();
        let data = vec![1.; 128 * 128];
        let a = MatrixRef::new(&data, 128, 128).unwrap();
        let mut c = vec![0.; 128 * 128];
        assert!(matches!(
            ws.mul_mat_into(a, a, &mut c).unwrap(),
            CudaGemmBackend::Cpu(_)
        ));
        assert!(ws.gpu.get().is_none());
        let size = GemmSize {
            m: 1,
            n: 4096,
            k: 1024,
        };
        assert!(!ws.offload_candidate(size, Default::default(), false));
        assert!(ws.offload_candidate(size, Default::default(), true));
        let size = GemmSize {
            m: 1024,
            n: 1024,
            k: 1024,
        };
        assert!(ws.offload_candidate(size, Default::default(), false));
        for alpha in [0., f32::NAN, f32::INFINITY] {
            assert!(!ws.offload_candidate(
                size,
                GemmOptions {
                    alpha,
                    ..Default::default()
                },
                false
            ));
        }
    }

    #[test]
    fn unavailable_device_is_probed_once_and_keeps_cpu_accumulation() {
        let mut ws = CudaWorkspace::with_engine(GemmWorkspace::portable(), || None);
        let n = 256;
        let data = vec![1.; n * n];
        let a = MatrixRef::new(&data, n, n).unwrap();
        let mut c = vec![0.; n * n];
        let cpu = CudaGemmBackend::Cpu(GemmBackend::Portable);
        // A 256³ product reaches the cold initialization threshold.
        assert_eq!(ws.mul_mat_into(a, a, &mut c).unwrap(), cpu);
        assert!(matches!(ws.gpu.get(), Some(None)));
        ws.open = || panic!("retried a failed CUDA probe");
        let options = GemmOptions {
            beta: 2.,
            ..Default::default()
        };
        assert_eq!(ws.mul_mat_into_with(a, a, &mut c, options).unwrap(), cpu);
        assert!(c.iter().all(|&x| x == 3. * n as f32));
    }
}
