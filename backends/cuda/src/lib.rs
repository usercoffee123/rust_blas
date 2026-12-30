#![deny(unsafe_op_in_unsafe_fn)]
#![cfg(any(feature = "cublas", feature = "rust-kernel"))]
//! Synchronous FP32 CUDA GEMM. All device and host staging belongs to the
//! workspace, so CUDA never retains a pointer into caller memory.

use cudarc::driver::{self, CudaContext, CudaSlice, CudaStream, PinnedHostSlice};
#[cfg(feature = "cublas")]
use cudarc::{
    cublas::{result, sys},
    driver::{DevicePtr, DevicePtrMut},
};
#[cfg(feature = "rust-kernel")]
use cudarc::{
    driver::{CudaFunction, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::{cell::Cell, sync::Arc};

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

#[derive(Clone, Copy, PartialEq, Eq)]
struct Layout {
    rows: usize,
    cols: usize,
    stride: usize,
}

impl Layout {
    fn new(rows: usize, cols: usize, transposed: bool, stride: usize) -> Self {
        let (rows, cols) = if transposed {
            (cols, rows)
        } else {
            (rows, cols)
        };
        Self { rows, cols, stride }
    }

    fn fits(self, len: usize) -> bool {
        let Self { rows, cols, stride } = self;
        rows > 0
            && cols > 0
            && stride >= cols
            && rows <= i32::MAX as usize
            && cols <= i32::MAX as usize
            && (rows - 1)
                .checked_mul(stride)
                .and_then(|i| i.checked_add(cols))
                .is_some_and(|span| span <= len)
    }

    fn len(self) -> usize {
        self.rows * self.cols
    }
}

// Each buffer grows on demand. Pinned memory is cacheable because C is read
// back on the CPU. Padding is omitted in both staging and device allocations.
struct Buffer {
    host: PinnedHostSlice<f32>,
    device: CudaSlice<f32>,
}

impl Buffer {
    fn new(stream: &Arc<CudaStream>, len: usize) -> Option<Self> {
        // SAFETY: len is bounded by an existing f32 slice. Initialize every
        // host element before constructing a slice. Device reads follow an
        // upload or a complete GEMM overwrite on this same stream.
        unsafe {
            let mut host = stream
                .context()
                .alloc_pinned_with_flags::<f32>(len, 0)
                .ok()?;
            host.as_mut_ptr().ok()?.write_bytes(0, len);
            let device = stream.alloc(len).ok()?;
            Some(Self { host, device })
        }
    }

    fn reserve<'a>(
        slot: &'a mut Option<Self>,
        stream: &Arc<CudaStream>,
        len: usize,
    ) -> Option<&'a mut Self> {
        if slot.as_ref().is_none_or(|buf| buf.device.len() < len) {
            *slot = Some(Self::new(stream, len)?);
        }
        slot.as_mut()
    }

    fn upload(&mut self, layout: Layout, data: &[f32]) -> Option<()> {
        let packed = &mut self.host.as_mut_slice().ok()?[..layout.len()];
        if layout.stride == layout.cols {
            packed.copy_from_slice(&data[..layout.len()]);
        } else {
            for (dst, src) in packed
                .chunks_exact_mut(layout.cols)
                .zip(data.chunks(layout.stride))
            {
                dst.copy_from_slice(&src[..layout.cols]);
            }
        }
        let stream = self.device.stream().clone();
        stream.memcpy_htod(packed, &mut self.device).ok()
    }

    fn commit(&self, layout: Layout, data: &mut [f32]) -> Option<()> {
        let packed = &self.host.as_slice().ok()?[..layout.len()];
        if layout.stride == layout.cols {
            data[..layout.len()].copy_from_slice(packed);
        } else {
            for (dst, src) in data
                .chunks_mut(layout.stride)
                .zip(packed.chunks_exact(layout.cols))
            {
                dst[..layout.cols].copy_from_slice(src);
            }
        }
        Some(())
    }
}

/// Immutable compact B. The allocation retains the originating stream.
pub struct PreparedRhs {
    device: CudaSlice<f32>,
    rows: usize,
    cols: usize,
}

enum Engine {
    #[cfg(feature = "cublas")]
    CuBlas(sys::cublasHandle_t),
    #[cfg(feature = "rust-kernel")]
    Rust {
        normal: CudaFunction,
        transposed: CudaFunction,
        pack_rhs: CudaFunction,
    },
}

/// One stream and its GEMM engine. No CUDA libraries are linked at build time.
pub struct Cuda {
    usable: Cell<bool>,
    engine: Engine,
    stream: Arc<CudaStream>,
    a: Option<Buffer>,
    b: Option<Buffer>,
    c: Option<Buffer>,
    #[cfg(feature = "rust-kernel")]
    packed_rhs: Option<CudaSlice<f32>>,
}

impl Drop for Cuda {
    fn drop(&mut self) {
        if self.stream.context().bind_to_thread().is_ok() {
            let _ = self.stream.synchronize();
            match &self.engine {
                #[cfg(feature = "cublas")]
                Engine::CuBlas(handle) => {
                    // SAFETY: Sole owner of this handle, destroyed before its stream.
                    let _ = unsafe { result::destroy_handle(*handle) };
                }
                #[cfg(feature = "rust-kernel")]
                Engine::Rust { .. } => {} // CudaFunction retains and drops its module.
            }
        }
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
            #[cfg(feature = "rust-kernel")]
            packed_rhs: None,
        }
    }

    /// Probe the first visible NVIDIA device for cuBLAS.
    #[cfg(feature = "cublas")]
    pub fn detect() -> Option<Self> {
        let stream = Self::stream()?;
        // SAFETY: probe the shared library before using its bindings.
        if !unsafe { sys::is_culib_present() } {
            return None;
        }
        let handle = result::create_handle().ok()?;
        let cuda = Self::new(stream, Engine::CuBlas(handle));
        // SAFETY: Both objects belong to the current context and the stream
        // outlives the handle. Failure drops the partially initialized owner.
        unsafe { result::set_stream(handle, cuda.stream.cu_stream().cast()).ok()? };
        Some(cuda)
    }

    /// Load the Rust kernel on the first visible device using only the driver.
    #[cfg(feature = "rust-kernel")]
    pub fn detect_rust() -> Option<Self> {
        let stream = Self::stream()?;
        let ptx = Ptx::from_src(include_str!("../kernels/sgemm.ptx"));
        let module = stream.context().load_module(ptx).ok()?;
        let normal = module.load_function("sgemm").ok()?;
        let transposed = module.load_function("sgemm_transpose_b").ok()?;
        let pack_rhs = module.load_function("pack_rhs").ok()?;
        Some(Self::new(
            stream,
            Engine::Rust {
                normal,
                transposed,
                pack_rhs,
            },
        ))
    }

    /// A failed stream synchronization retires this workspace. The caller
    /// can create a fresh workspace if the device recovers.
    pub fn is_usable(&self) -> bool {
        self.usable.get()
    }

    fn finish(&self) -> bool {
        if self.stream.synchronize().is_err() {
            self.usable.set(false);
            return false;
        }
        true
    }

    /// Take an immutable device snapshot of a checked row-major matrix.
    pub fn prepare_rhs(
        &self,
        rows: usize,
        cols: usize,
        stride: usize,
        data: &[f32],
    ) -> Option<PreparedRhs> {
        let layout = Layout { rows, cols, stride };
        if !self.is_usable() || !layout.fits(data.len()) {
            return None;
        }
        let mut b = Buffer::new(&self.stream, layout.len())?;
        let uploaded = b.upload(layout, data);
        if !self.finish() {
            return None;
        }
        uploaded?;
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
        let la = Layout::new(p.m, p.k, p.transpose_a, p.lda);
        let lb = Layout::new(p.k, p.n, p.transpose_b, p.ldb);
        let lc = Layout::new(p.m, p.n, false, p.ldc);
        if !self.is_usable()
            || !la.fits(a.len())
            || !lb.fits(b.len())
            || !lc.fits(c.len())
            || p.alpha == 0.
            || !p.alpha.is_finite()
            || !p.beta.is_finite()
            || prepared.is_some_and(|rhs| {
                (rhs.rows, rhs.cols) != (lb.rows, lb.cols)
                    || !Arc::ptr_eq(rhs.device.stream(), &self.stream)
            })
        {
            return false;
        }

        let submitted = (|| {
            let stream = &self.stream;
            let left = Buffer::reserve(&mut self.a, stream, la.len())?;
            let out = Buffer::reserve(&mut self.c, stream, lc.len())?;
            let right = if let Some(rhs) = prepared {
                &rhs.device
            } else {
                let rhs = Buffer::reserve(&mut self.b, stream, lb.len())?;
                rhs.upload(lb, b)?;
                &rhs.device
            };
            left.upload(la, a)?;
            if p.beta != 0. {
                out.upload(lc, c)?;
            }

            match &self.engine {
                #[cfg(feature = "cublas")]
                Engine::CuBlas(handle) => {
                    use sys::{
                        cublasComputeType_t::*, cublasOperation_t::*, cudaDataType::CUDA_R_32F,
                    };
                    let op = |t| if t { CUBLAS_OP_T } else { CUBLAS_OP_N };
                    let compute = if p.allow_tf32 {
                        CUBLAS_COMPUTE_32F_FAST_TF32
                    } else {
                        CUBLAS_COMPUTE_32F_PEDANTIC
                    };
                    let (x, _x) = left.device.device_ptr(stream);
                    let (y, _y) = right.device_ptr(stream);
                    let (z, _z) = out.device.device_ptr_mut(stream);
                    // SAFETY: All dimensions fit i32. The compact buffers above hold
                    // complete, disjoint matrices on this handle's stream. Host-mode
                    // alpha/beta live through submission. cuBLAS sees column-major
                    // C^T = op(B)^T op(A)^T, so swap operands and their flags.
                    unsafe {
                        result::gemm_ex(
                            *handle,
                            op(p.transpose_b),
                            op(p.transpose_a),
                            p.n as i32,
                            p.m as i32,
                            p.k as i32,
                            (&p.alpha as *const f32).cast(),
                            y as _,
                            CUDA_R_32F,
                            lb.cols as i32,
                            x as _,
                            CUDA_R_32F,
                            la.cols as i32,
                            (&p.beta as *const f32).cast(),
                            z as _,
                            CUDA_R_32F,
                            p.n as i32,
                            compute,
                            sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                        )
                        .ok()?;
                    }
                    drop((_x, _y, _z));
                }
                #[cfg(feature = "rust-kernel")]
                Engine::Rust {
                    normal,
                    transposed,
                    pack_rhs,
                } => {
                    let (m, n, k) = (p.m as u32, p.n as u32, p.k as u32);
                    // With only B transposed, swapping leaves the inner loop
                    // strided. Amortize one device transpose across many rows.
                    let pack = !p.transpose_a
                        && p.transpose_b
                        && m >= 256
                        && n >= 512
                        && (k >= 1024 || (k >= 512 && k.is_multiple_of(32)))
                        && n.div_ceil(8) <= u32::from(u16::MAX)
                        && m.div_ceil(32) <= u32::from(u16::MAX);
                    let len = lb.len();
                    if pack && self.packed_rhs.as_ref().is_none_or(|buf| buf.len() < len) {
                        // SAFETY: pack_rhs writes the full compact operand before GEMM reads it.
                        // If memory is tight, retain the original one-kernel route.
                        self.packed_rhs = unsafe { stream.alloc(len).ok() };
                    }
                    let mut tb = u32::from(p.transpose_b);
                    let right = if let Some(dst) = self.packed_rhs.as_mut().filter(|_| pack) {
                        let mut args = stream.launch_builder(pack_rhs);
                        args.arg(right).arg(&mut *dst).arg(&k).arg(&n);
                        let config = LaunchConfig {
                            grid_dim: (k.div_ceil(32), n.div_ceil(8), 1),
                            block_dim: (32, 8, 1),
                            shared_mem_bytes: 0,
                        };
                        // SAFETY: both allocations hold n*k floats and the
                        // launch matches the pack_rhs ABI and block layout.
                        unsafe { args.launch(config) }.ok()?;
                        tb = 0;
                        &*dst
                    } else {
                        right
                    };
                    let ta = u32::from(p.transpose_a);
                    // For Bᵀ compute the product in swapped coordinates. Keep the
                    // normal path if swapping would exceed CUDA's grid Y limit.
                    let (function, grid_dim, block_dim) =
                        if tb != 0 && n.div_ceil(32) <= u32::from(u16::MAX) {
                            (transposed, (m.div_ceil(64), n.div_ceil(32), 1), (16, 8, 1))
                        } else {
                            (normal, (n.div_ceil(128), m.div_ceil(32), 1), (32, 4, 1))
                        };
                    let config = LaunchConfig {
                        grid_dim,
                        block_dim,
                        shared_mem_bytes: 0,
                    };
                    let mut launch = stream.launch_builder(function);
                    launch
                        .arg(&left.device)
                        .arg(right)
                        .arg(&mut out.device)
                        .arg(&m)
                        .arg(&n)
                        .arg(&k)
                        .arg(&ta)
                        .arg(&tb)
                        .arg(&p.alpha)
                        .arg(&p.beta);
                    // SAFETY: the ABI and block dimensions match kernels/sgemm.rs.
                    // Checked layouts bound all accesses to the compact allocations.
                    // Input copies, launch and output copy use the same stream.
                    unsafe { launch.launch(config) }.ok()?;
                }
            }
            let dst = &mut out.host.as_mut_slice().ok()?[..lc.len()];
            stream.memcpy_dtoh(&out.device.slice(..lc.len()), dst).ok()
        })();
        // Drain even after a partial submission. Never copy a partial GPU
        // result over the original C needed for a CPU retry with beta != 0.
        self.finish()
            && submitted.is_some()
            && self
                .c
                .as_ref()
                .is_some_and(|out| out.commit(lc, c).is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_spans_allow_no_last_padding_and_reject_overflow() {
        let padded = Layout::new(4, 3, true, 6);
        assert!(padded.fits(16));
        assert!(!padded.fits(15));
        assert!(!Layout::new(2, 2, false, 1).fits(4));
        assert!(!Layout::new(2, 2, false, usize::MAX).fits(4));
        assert!(!Layout::new(0, 1, false, 1).fits(0));
        assert!(!Layout::new(1, i32::MAX as usize + 1, false, usize::MAX).fits(usize::MAX));
    }
}
