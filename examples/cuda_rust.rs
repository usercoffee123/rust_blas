//! Run with cargo run --release --example cuda_rust --features cuda-rust.
//! Timings include host transfers and synchronization. The prepared case
//! excludes the one-time upload of B. CPU fallback fails this GPU check.
use blas_rust::{CudaGemmBackend, CudaWorkspace, MatrixRef};
use std::time::Instant;

fn main() {
    let mut workspace = CudaWorkspace::rust();
    assert!(workspace.is_available(), "Rust CUDA kernel unavailable");
    for n in [256, 513, 1024] {
        // Small integer inputs make each product and partial sum exact in f32.
        let data = |step: usize| {
            (0..n * n)
                .map(|i| ((i * step + i / n) % 17) as f32 - 8.)
                .collect::<Vec<_>>()
        };
        let left = data(7);
        let right = data(13);
        let a = MatrixRef::new(&left, n, n).unwrap();
        let b = MatrixRef::new(&right, n, n).unwrap();
        let mut out = vec![f32::NAN; n * n];
        for prepared in [false, true] {
            let rhs = prepared.then(|| workspace.prepare_rhs(b));
            let mut timings = Vec::new();
            for run in 0..10 {
                out.fill(f32::NAN);
                let start = Instant::now();
                let route = match &rhs {
                    Some(rhs) => workspace.mul_mat_into_prepared_rhs(a, rhs, &mut out),
                    None => workspace.mul_mat_into(a, b, &mut out),
                }
                .unwrap();
                let elapsed = start.elapsed();
                assert_eq!(route, CudaGemmBackend::Cuda);
                if run > 0 {
                    timings.push(elapsed);
                }
            }
            // Sample corners and tile boundaries outside the timing loop.
            for i in [0, 31, 32, n - 1] {
                for j in [0, 127, 128, n - 1] {
                    let expected: f32 = (0..n).map(|p| left[i * n + p] * right[p * n + j]).sum();
                    assert_eq!(out[i * n + j], expected);
                }
            }
            timings.sort_unstable();
            let us = timings[timings.len() / 2].as_secs_f64() * 1e6;
            println!("Rust CUDA {n}x{n} prepared={prepared} median={us:.1} us");
        }
    }
}
