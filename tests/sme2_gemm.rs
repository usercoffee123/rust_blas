#![cfg(feature = "sme2-gemm")]

use blas_rust::{
    sme::Sme, GemmBackend, GemmOptions, GemmWorkspace, MatrixMut, MatrixRef, Transpose,
};

#[test]
fn dgemm_uses_native_for_rectangular_fringe_and_preserves_beta_semantics() {
    let native = Sme::detect().is_some_and(|sme| sme.supports_f64_gemm());
    if std::env::var_os("BLAS_REQUIRE_SME2").is_some() {
        assert!(native, "SME2 FP64 ZA required");
    }
    let mut workspace = GemmWorkspace::prefer_sme();
    for (m, n, k) in [(37, 53, 41), (32, 32, 32), (53, 35, 65)] {
        let a: Vec<_> = (0..m * k)
            .map(|i| ((i * 7 % 29) as f64 - 14.) / 29.)
            .collect();
        let b: Vec<_> = (0..k * n)
            .map(|i| ((i * 11 % 37) as f64 - 18.) / 37.)
            .collect();
        let a = MatrixRef::new(&a, m, k).unwrap();
        let b = MatrixRef::new(&b, k, n).unwrap();
        for (alpha, beta) in [(0.73, 0.), (0.73, 1.), (0.73, -0.41), (0., -0.41)] {
            let mut out = vec![if beta == 0. { f64::NAN } else { 0.37 }; m * n];
            let mut expected = out.clone();
            let options = GemmOptions {
                alpha,
                beta,
                ..Default::default()
            };
            a.mul_mat_into_with(b, MatrixMut::new(&mut expected, m, n).unwrap(), options)
                .unwrap();
            let backend = workspace
                .multiply_f64_into_with(a, b, MatrixMut::new(&mut out, m, n).unwrap(), options)
                .unwrap();
            assert_eq!(
                backend,
                if native && alpha != 0. {
                    GemmBackend::Sme
                } else {
                    GemmBackend::Portable
                }
            );
            for (actual, expected) in out.into_iter().zip(expected) {
                assert!((actual - expected).abs() <= 1e-12 * (1. + expected.abs()));
            }
        }
    }
}

#[test]
fn dgemm_transposed_and_padded_fall_back_without_touching_padding() {
    let a = [1.; 32 * 32];
    let b = [0.5; 32 * 32];
    let mut c = [f64::NAN; 32 * 33];
    let mut workspace = GemmWorkspace::prefer_sme();
    for op_a in [Transpose::None, Transpose::Transpose] {
        let backend = workspace
            .multiply_f64_into_with(
                MatrixRef::new(&a, 32, 32).unwrap(),
                MatrixRef::new(&b, 32, 32).unwrap(),
                MatrixMut::with_stride(&mut c, 32, 32, 33).unwrap(),
                GemmOptions {
                    op_a,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(backend, GemmBackend::Portable);
        assert!(c
            .chunks_exact(33)
            .all(|row| row[32].is_nan() && row[..32].iter().all(|&x| x == 16.)));
    }
}
