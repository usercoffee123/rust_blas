#![deny(unsafe_op_in_unsafe_fn)]
#![cfg(any(feature = "cublas", feature = "rust-kernel"))]
//! Synchronous FP32 CUDA GEMM. All device and host staging belongs to the
//! workspace, so CUDA never retains a pointer into caller memory.

use cudarc::driver::{self, CudaContext, CudaSlice, CudaStream};
use std::{cell::Cell, sync::Arc};

#[cfg(feature = "cublas")]
mod cublas;
#[cfg(feature = "rust-kernel")]
mod rust_kernel;
mod staging;

use staging::{Buffer, Layout};

/// Logical product dimensions and physical row strides in elements.
#[derive(Clone, Copy, Debug)]
pub struct Gemm {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lda: usize,
    pub ldb: usize,
    pub ldc: usize,
    pub transpose_a: bool,
    pub transpose_b: bool,
    pub alpha: f32,
    pub beta: f32,
    /// Opt in to reduced-precision inputs on supported Tensor Cores.
    pub allow_tf32: bool,
}

/// Immutable compact B. The allocation retains the originating stream.
pub struct PreparedRhs {
    device: CudaSlice<f32>,
    rows: usize,
    cols: usize,
}

// Both engines receive compact, disjoint matrices on their own stream.
// The strides in p refer to device storage, with host padding removed.
struct DeviceGemm<'a> {
    p: Gemm,
    a: &'a CudaSlice<f32>,
    b: &'a CudaSlice<f32>,
    c: &'a mut CudaSlice<f32>,
}

enum Engine {
    #[cfg(feature = "cublas")]
    CuBlas(cublas::Handle),
    #[cfg(feature = "rust-kernel")]
    Rust(rust_kernel::Kernels),
}

/// One stream and its GEMM engine. No CUDA libraries are linked at build time.
pub struct Cuda {
    usable: Cell<bool>,
    engine: Engine,
    stream: Arc<CudaStream>,
    a: Option<Buffer>,
    b: Option<Buffer>,
    c: Option<Buffer>,
}

impl Drop for Cuda {
    fn drop(&mut self) {
        // Drain before dropping the engine and its scratch allocations.
        let _ = self.stream.synchronize();
    }
}

impl Cuda {
    fn stream() -> Option<Arc<CudaStream>> {
        // SAFETY: load the system NVIDIA driver before invoking any bindings.
        if !unsafe { driver::sys::is_culib_present() } {
            return None;
        }
        CudaContext::new(0).ok()?.new_stream().ok()
    }

    fn new(stream: Arc<CudaStream>, engine: Engine) -> Self {
        Self {
            usable: Cell::new(true),
            engine,
            stream,
            a: None,
            b: None,
            c: None,
        }
    }

    /// Probe the first visible NVIDIA device for cuBLAS.
    #[cfg(feature = "cublas")]
    pub fn detect() -> Option<Self> {
        let stream = Self::stream()?;
        let handle = cublas::Handle::new(stream.clone())?;
        Some(Self::new(stream, Engine::CuBlas(handle)))
    }

    /// Load the Rust kernel on the first visible device using only the driver.
    #[cfg(feature = "rust-kernel")]
    pub fn detect_rust() -> Option<Self> {
        let stream = Self::stream()?;
        let kernels = rust_kernel::Kernels::load(&stream)?;
        Some(Self::new(stream, Engine::Rust(kernels)))
    }

    /// A failed stream synchronization retires this workspace. The caller
    /// can create a fresh workspace if the device recovers.
    pub fn is_usable(&self) -> bool {
        self.usable.get()
    }

    // Drain even after a partial submission. Both preparation and GEMM
    // must finish their transfers before the host staging can be reused.
    fn finish(&self, submitted: Option<()>) -> bool {
        if self.stream.synchronize().is_err() {
            self.usable.set(false);
            return false;
        }
        submitted.is_some()
    }

    /// Take an immutable device snapshot of a checked row-major matrix.
    pub fn prepare_rhs(
        &self,
        rows: usize,
        cols: usize,
        stride: usize,
        data: &[f32],
    ) -> Option<PreparedRhs> {
        let layout = Layout::new(rows, cols, stride, data.len())?;
        if !self.is_usable() {
            return None;
        }
        let mut b = Buffer::new(&self.stream, layout)?;
        if !self.finish(b.upload(layout, data)) {
            return None;
        }
        Some(PreparedRhs {
            device: b.device,
            rows,
            cols,
        })
    }

    /// Return false without modifying C if validation or GPU execution fails.
    pub fn try_gemm(
        &mut self,
        p: Gemm,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        prepared: Option<&PreparedRhs>,
    ) -> bool {
        let Some([la, lb, lc]) = p.layouts(a, b, c) else {
            return false;
        };
        if !self.is_usable()
            || prepared.is_some_and(|rhs| {
                (rhs.rows, rhs.cols) != (lb.rows, lb.cols)
                    || !Arc::ptr_eq(rhs.device.stream(), &self.stream)
            })
        {
            return false;
        }

        let submitted = (|| {
            let stream = &self.stream;
            let left = Buffer::reserve(&mut self.a, stream, la)?;
            let out = Buffer::reserve(&mut self.c, stream, lc)?;
            let right = if let Some(rhs) = prepared {
                &rhs.device
            } else {
                let rhs = Buffer::reserve(&mut self.b, stream, lb)?;
                rhs.upload(lb, b)?;
                &rhs.device
            };
            left.upload(la, a)?;
            if p.beta != 0. {
                out.upload(lc, c)?;
            }

            let job = DeviceGemm {
                p: Gemm {
                    lda: la.cols,
                    ldb: lb.cols,
                    ldc: lc.cols,
                    ..p
                },
                a: &left.device,
                b: right,
                c: &mut out.device,
            };
            match &mut self.engine {
                #[cfg(feature = "cublas")]
                Engine::CuBlas(handle) => handle.submit(job)?,
                #[cfg(feature = "rust-kernel")]
                Engine::Rust(kernels) => kernels.submit(job)?,
            }
            out.download(lc)
        })();
        // Keep the original C for a CPU retry with beta != 0 on failure.
        self.finish(submitted)
            && self
                .c
                .as_ref()
                .is_some_and(|out| out.commit(lc, c).is_some())
    }
}
