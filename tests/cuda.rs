#![cfg(any(feature = "cuda", feature = "cuda-rust"))]

use blas_rust::{CudaGemmBackend, CudaWorkspace, GemmOptions, MatrixMut, MatrixRef, Transpose};

fn workspace() -> (CudaWorkspace, CudaGemmBackend) {
    let ws = CudaWorkspace::with_cpu_fallback(blas_rust::GemmWorkspace::portable());
    let route = if ws.is_available() {
        assert_ne!(std::env::var("CUDA_VISIBLE_DEVICES").as_deref(), Ok("-1"));
        CudaGemmBackend::Cuda
    } else {
        assert!(
            std::env::var_os("BLAS_REQUIRE_CUDA").is_none(),
            "CUDA required"
        );
        CudaGemmBackend::Cpu(blas_rust::GemmBackend::Portable)
    };
    (ws, route)
}

#[test]
fn padded_products_all_orientations_reuse_and_resize() {
    let (mut ws, route) = workspace();
    for (m, n, k) in [(129, 133, 131), (257, 137, 159), (128, 128, 128)] {
        for ta in [false, true] {
            for tb in [false, true] {
                let (ar, ac) = if ta { (k, m) } else { (m, k) };
                let (br, bc) = if tb { (n, k) } else { (k, n) };
                let (lda, ldb, ldc) = (ac + 2, bc + 3, n + 5);
                let pattern = |len, step: usize| {
                    (0..len)
                        .map(|i| ((i * step % 17) as f32 - 8.) / 8.)
                        .collect::<Vec<_>>()
                };
                let y = pattern((br - 1) * ldb + bc, 7);
                let b = MatrixRef::with_stride(&y, br, bc, ldb).unwrap();
                let rhs = ws.prepare_rhs(b);
                for i in 0..3 {
                    let x = pattern((ar - 1) * lda + ac, 3 + i);
                    let a = MatrixRef::with_stride(&x, ar, ac, lda).unwrap();
                    let mut out = vec![123.; (m - 1) * ldc + n];
                    for row in out.chunks_mut(ldc) {
                        row[..n].fill(if i == 1 { 3. } else { f32::NAN });
                    }
                    let mut expected = out.clone();
                    let opts = GemmOptions {
                        op_a: if ta {
                            Transpose::Transpose
                        } else {
                            Transpose::None
                        },
                        op_b: if tb {
                            Transpose::ConjugateTranspose
                        } else {
                            Transpose::None
                        },
                        alpha: -0.75,
                        beta: if i == 1 { 0.5 } else { 0. },
                    };
                    a.mul_mat_into_with(
                        b,
                        MatrixMut::with_stride(&mut expected, m, n, ldc).unwrap(),
                        opts,
                    )
                    .unwrap();
                    let c = MatrixMut::with_stride(&mut out, m, n, ldc).unwrap();
                    let actual = if i == 0 {
                        ws.mul_mat_into_with(a, b, c, opts)
                    } else {
                        ws.mul_mat_into_with_prepared_rhs(a, &rhs, c, opts)
                    }
                    .unwrap();
                    assert_eq!(actual, route);
                    assert_eq!(out, expected);
                }
            }
        }
    }
}

#[test]
fn prepared_rhs_is_tied_to_its_workspace_and_host_fallback_preserves_beta() {
    let (mut ws, route) = workspace();
    let n = 128;
    let x = vec![1.; n * n];
    let a = MatrixRef::new(&x, n, n).unwrap();
    let mut c = vec![2.; n * n];
    let rhs = ws
        .prepare_rhs_for(a, a, &mut c, GemmOptions::default())
        .unwrap()
        .unwrap();
    let mut other = CudaWorkspace::new();
    let opts = GemmOptions {
        beta: 3.,
        ..Default::default()
    };
    assert!(matches!(
        other
            .mul_mat_into_with_prepared_rhs(a, &rhs, &mut c, opts)
            .unwrap(),
        CudaGemmBackend::Cpu(_)
    ));
    assert!(c.iter().all(|&v| v == 134.));
    ws.set_allow_tf32(true);
    assert_eq!(
        ws.mul_mat_into_prepared_rhs(a, &rhs, &mut c).unwrap(),
        route
    );
    assert!(c.iter().all(|&v| v == 128.));
}

#[test]
fn small_invalid_and_empty_calls_preserve_cpu_semantics() {
    let mut ws = CudaWorkspace::new();
    let a = MatrixRef::new(&[2.], 1, 1).unwrap();
    let mut c = [7., 9.];
    let bad = MatrixMut::new(&mut c, 1, 2).unwrap();
    assert!(ws.mul_mat_into(a, a, bad).is_err());
    assert_eq!(c, [7., 9.]);
    assert!(ws
        .prepare_rhs_for(a, a, &mut c, GemmOptions::default())
        .unwrap()
        .is_none());
    assert!(matches!(
        ws.mul_mat_into(a, a, &mut c).unwrap(),
        CudaGemmBackend::Cpu(_)
    ));
    assert_eq!(c, [4., 9.]);
    let x = MatrixRef::new(&[], 1, 0).unwrap();
    let y = MatrixRef::new(&[], 0, 1).unwrap();
    assert!(matches!(
        ws.mul_mat_into(x, y, &mut c).unwrap(),
        CudaGemmBackend::Cpu(_)
    ));
    assert_eq!(c, [0., 9.]);
}

#[cfg(feature = "cuda-rust")]
#[test]
fn rust_kernel_checks_partial_tiles_against_f64() {
    // Exercise the explicit Rust selection even when both engines are present.
    let mut ws = CudaWorkspace::rust_with_cpu_fallback(blas_rust::GemmWorkspace::portable());
    let route = if ws.is_available() {
        CudaGemmBackend::Cuda
    } else {
        assert!(
            std::env::var_os("BLAS_REQUIRE_CUDA").is_none(),
            "Rust CUDA kernel required"
        );
        CudaGemmBackend::Cpu(blas_rust::GemmBackend::Portable)
    };
    let (m, n, k) = (133, 257, 65);
    let make = |length, factor| {
        (0..length)
            .map(|i: usize| ((i * factor + i / 13) % 103) as f32 / 51.0 - 1.0)
            .collect::<Vec<_>>()
    };
    let x = make(m * k, 17usize);
    let y = make(k * n, 31usize);
    let a = MatrixRef::new(&x, k, m).unwrap();
    let b = MatrixRef::new(&y, n, k).unwrap();
    let rhs = ws.prepare_rhs(b);
    let mut c = vec![2.5; m * n];
    let opts = GemmOptions {
        op_a: Transpose::Transpose,
        op_b: Transpose::Transpose,
        alpha: 0.75,
        beta: -0.5,
    };
    assert_eq!(
        ws.mul_mat_into_with_prepared_rhs(a, &rhs, &mut c, opts)
            .unwrap(),
        route
    );
    for i in 0..m {
        for j in 0..n {
            let reference = (0..k)
                .map(|p| f64::from(x[p * m + i]) * f64::from(y[j * k + p]))
                .sum::<f64>()
                * 0.75
                - 1.25;
            assert!(
                (f64::from(c[i * n + j]) - reference).abs() <= 1e-5 * (1. + reference.abs()),
                "incorrect output at ({i}, {j})"
            );
        }
    }
}

#[cfg(feature = "cuda-rust")]
#[test]
fn rust_kernel_single_row_transposed_rhs_keeps_two_term_tail() {
    // All but one column in each tile of Cᵀ are inactive. Only the two
    // terms beyond the last four-way unrolled iteration contribute.
    let (n, k) = (4097, 258);
    let mut x = vec![0.; k];
    x[k - 2..].copy_from_slice(&[2., -1.]);
    let mut y = vec![0.; n * k];
    for (j, row) in y.chunks_exact_mut(k).enumerate() {
        row[k - 2] = j as f32;
        row[k - 1] = 3.;
    }
    let mut ws = CudaWorkspace::rust();
    let a = MatrixRef::new(&x, 1, k).unwrap();
    let rhs = ws.prepare_rhs(MatrixRef::new(&y, n, k).unwrap());
    let mut c = vec![f32::NAN; n];
    let opts = GemmOptions {
        op_b: Transpose::Transpose,
        ..Default::default()
    };
    let route = ws
        .mul_mat_into_with_prepared_rhs(a, &rhs, &mut c, opts)
        .unwrap();
    if ws.is_available() || std::env::var_os("BLAS_REQUIRE_CUDA").is_some() {
        assert_eq!(route, CudaGemmBackend::Cuda);
    }
    for (j, value) in c.into_iter().enumerate() {
        assert_eq!(value, 2. * j as f32 - 3.);
    }
}

#[cfg(feature = "cuda-rust")]
#[test]
fn rust_kernel_packs_transposed_rhs_with_partial_output_tiles() {
    let mut ws = CudaWorkspace::rust();
    let (m, n, k) = (257, 515, 512);
    let mut x = vec![0.; m * k];
    for (i, row) in x.chunks_exact_mut(k).enumerate() {
        row[i] = 2.;
        row[k - 1] = -1.;
    }
    let y: Vec<f32> = (0..n * k).map(|p| (p % 103) as f32).collect();
    let a = MatrixRef::new(&x, m, k).unwrap();
    let b = MatrixRef::new(&y, n, k).unwrap();
    let rhs = ws.prepare_rhs(b);
    let opts = GemmOptions {
        op_b: Transpose::Transpose,
        beta: 0.5,
        ..Default::default()
    };
    for prepared in [false, true] {
        let mut c = vec![4.; m * n];
        let route = if prepared {
            ws.mul_mat_into_with_prepared_rhs(a, &rhs, &mut c, opts)
        } else {
            ws.mul_mat_into_with(a, b, &mut c, opts)
        }
        .unwrap();
        if ws.is_available() || std::env::var_os("BLAS_REQUIRE_CUDA").is_some() {
            assert_eq!(route, CudaGemmBackend::Cuda);
        }
        for (i, row) in c.chunks_exact(n).enumerate() {
            for (j, &value) in row.iter().enumerate() {
                assert_eq!(value, 2. * y[j * k + i] - y[j * k + k - 1] + 2.);
            }
        }
    }
}
