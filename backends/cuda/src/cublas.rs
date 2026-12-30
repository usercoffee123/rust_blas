//! cuBLAS handle ownership and row-major SGEMM submission.

use super::DeviceGemm;
use cudarc::{
    cublas::{result, sys},
    driver::{CudaStream, DevicePtr, DevicePtrMut},
};
use std::sync::Arc;

pub(super) struct Handle {
    raw: sys::cublasHandle_t,
    stream: Arc<CudaStream>,
}

impl Drop for Handle {
    fn drop(&mut self) {
        if self.stream.context().bind_to_thread().is_ok() {
            // SAFETY: sole owner of the handle, destroyed before its stream.
            let _ = unsafe { result::destroy_handle(self.raw) };
        }
    }
}

impl Handle {
    pub(super) fn new(stream: Arc<CudaStream>) -> Option<Self> {
        // SAFETY: probe the shared library before using its bindings.
        if !unsafe { sys::is_culib_present() } {
            return None;
        }
        let raw = result::create_handle().ok()?;
        let handle = Self { raw, stream };
        // SAFETY: both objects belong to the current context. Failure drops
        // the partially initialized handle and releases its stream reference.
        unsafe { result::set_stream(raw, handle.stream.cu_stream().cast()).ok()? };
        Some(handle)
    }

    pub(super) fn submit(&self, DeviceGemm { p, a, b, c }: DeviceGemm<'_>) -> Option<()> {
        use sys::{cublasComputeType_t::*, cublasOperation_t::*, cudaDataType::CUDA_R_32F};
        let op = |t| if t { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let compute = if p.allow_tf32 {
            CUBLAS_COMPUTE_32F_FAST_TF32
        } else {
            CUBLAS_COMPUTE_32F_PEDANTIC
        };
        let (x, _x) = a.device_ptr(&self.stream);
        let (y, _y) = b.device_ptr(&self.stream);
        let (z, _z) = c.device_ptr_mut(&self.stream);
        // SAFETY: all dimensions fit i32. The compact buffers hold complete,
        // disjoint matrices on this handle's stream. Host-mode alpha/beta
        // live through submission. cuBLAS sees column-major
        // C^T = op(B)^T op(A)^T, so swap operands and their flags.
        unsafe {
            result::gemm_ex(
                self.raw,
                op(p.transpose_b),
                op(p.transpose_a),
                p.n as i32,
                p.m as i32,
                p.k as i32,
                (&p.alpha as *const f32).cast(),
                y as _,
                CUDA_R_32F,
                p.ldb as i32,
                x as _,
                CUDA_R_32F,
                p.lda as i32,
                (&p.beta as *const f32).cast(),
                z as _,
                CUDA_R_32F,
                p.ldc as i32,
                compute,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
            .ok()
        }
    }
}
