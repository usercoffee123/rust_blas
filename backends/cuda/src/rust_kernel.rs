//! Driver-only launch of the embedded Rust PTX kernels.

use super::DeviceGemm;
use cudarc::{
    driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};

pub(super) struct Kernels {
    normal: CudaFunction,
    transposed: CudaFunction,
    pack_rhs: CudaFunction,
    packed_rhs: Option<CudaSlice<f32>>,
}

impl Kernels {
    pub(super) fn load(stream: &CudaStream) -> Option<Self> {
        let ptx = Ptx::from_src(include_str!("../kernels/sgemm.ptx"));
        let module = stream.context().load_module(ptx).ok()?;
        Some(Self {
            normal: module.load_function("sgemm").ok()?,
            transposed: module.load_function("sgemm_transpose_b").ok()?,
            pack_rhs: module.load_function("pack_rhs").ok()?,
            packed_rhs: None,
        })
    }

    pub(super) fn submit(&mut self, DeviceGemm { p, a, b, c }: DeviceGemm<'_>) -> Option<()> {
        let stream = a.stream();
        let (m, n, k) = (p.m as u32, p.n as u32, p.k as u32);
        // With only B transposed, swapping leaves the inner loop strided.
        // Amortize one device transpose across many rows.
        let pack = !p.transpose_a
            && p.transpose_b
            && m >= 256
            && n >= 512
            && (k >= 1024 || (k >= 512 && k.is_multiple_of(32)))
            && n.div_ceil(8) <= u32::from(u16::MAX)
            && m.div_ceil(32) <= u32::from(u16::MAX);
        let len = p.k * p.n;
        if pack && self.packed_rhs.as_ref().is_none_or(|buf| buf.len() < len) {
            // SAFETY: pack_rhs writes the full compact operand before GEMM reads it.
            // If memory is tight, retain the original one-kernel route.
            self.packed_rhs = unsafe { stream.alloc(len).ok() };
        }
        let mut tb = u32::from(p.transpose_b);
        let right = if let Some(dst) = self.packed_rhs.as_mut().filter(|_| pack) {
            let mut args = stream.launch_builder(&self.pack_rhs);
            args.arg(b).arg(&mut *dst).arg(&k).arg(&n);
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
            b
        };
        let ta = u32::from(p.transpose_a);
        // For Bᵀ compute the product in swapped coordinates. Keep the
        // normal path if swapping would exceed CUDA's grid Y limit.
        let (function, grid_dim, block_dim) = if tb != 0 && n.div_ceil(32) <= u32::from(u16::MAX) {
            (
                &self.transposed,
                (m.div_ceil(64), n.div_ceil(32), 1),
                (16, 8, 1),
            )
        } else {
            (
                &self.normal,
                (n.div_ceil(128), m.div_ceil(32), 1),
                (32, 4, 1),
            )
        };
        let config = LaunchConfig {
            grid_dim,
            block_dim,
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(function);
        launch
            .arg(a)
            .arg(right)
            .arg(c)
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
        Some(())
    }
}
