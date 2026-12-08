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
    let mut workspace = GemmWorkspace::new();
    for (m, n, k) in [(37, 53, 41), (32, 32, 32), (53, 35, 65)] {
        let a: Vec<_> = (0..m * k)
            .map(|i| ((i * 7 % 29) as f64 - 14.) / 29.)
            .collect();
        let b: Vec<_> = (0..k * n)
            .map(|i| ((i * 11 % 37) as f64 - 18.) / 37.)
            .collect();
        let a = MatrixRef::new(&a, m, k).unwrap();
        let b = MatrixRef::new(&b, k, n).unwrap();
        for (alpha, beta) in [(1., 0.), (0.73, 0.), (0.73, 1.), (0.73, -0.41), (0., -0.41)] {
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
                .mul_mat_into_with(a, b, &mut out, options)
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
fn dgemm_reports_portable_when_the_last_row_slab_falls_back() {
    // Two full 384-row slabs and one row below the SME2 minimum.
    let (m, n, k) = (769, 32, 1365);
    let a = vec![1.; m * k];
    let b = vec![2.; k * n];
    let ldc = n + 1;
    let mut c = vec![3.; m * ldc];
    let options = GemmOptions {
        alpha: 1.5,
        beta: -2.,
        ..Default::default()
    };
    let backend = GemmWorkspace::new()
        .mul_mat_into_with(
            MatrixRef::new(&a, m, k).unwrap(),
            MatrixRef::new(&b, k, n).unwrap(),
            MatrixMut::with_stride(&mut c, m, n, ldc).unwrap(),
            options,
        )
        .unwrap();
    assert_eq!(backend, GemmBackend::Portable);
    for row in c.chunks_exact(ldc) {
        assert!(row[..n].iter().all(|&value| value == 4089.));
        assert_eq!(row[n], 3.);
    }
}

#[test]
fn dgemm_all_transposes_and_strides_preserve_padding() {
    let native = Sme::detect().is_some_and(|sme| sme.supports_f64_gemm());
    let mut workspace = GemmWorkspace::prefer_sme();
    for (m, n, k) in [(35, 43, 37), (73, 131, 67)] {
        for op_a in [Transpose::None, Transpose::Transpose] {
            for op_b in [Transpose::None, Transpose::ConjugateTranspose] {
                let (ar, ac) = if op_a == Transpose::None {
                    (m, k)
                } else {
                    (k, m)
                };
                let (br, bc) = if op_b == Transpose::None {
                    (k, n)
                } else {
                    (n, k)
                };
                let (lda, ldb, ldc) = (ac + 5, bc + 3, n + 7);
                let fixture = |r, cols, ld, factor| {
                    let mut storage = vec![f64::NAN; r * ld];
                    for i in 0..r {
                        for j in 0..cols {
                            storage[i * ld + j] = (((i * factor + j * 11) % 59) as f64 - 29.) / 59.;
                        }
                    }
                    storage
                };
                let a = fixture(ar, ac, lda, 7);
                let b = fixture(br, bc, ldb, 13);
                let av = MatrixRef::with_stride(&a, ar, ac, lda).unwrap();
                let bv = MatrixRef::with_stride(&b, br, bc, ldb).unwrap();
                for (alpha, beta) in [(1., 0.), (0.73, 0.), (0.73, -0.41)] {
                    let mut c = fixture(m, n, ldc, 19);
                    if beta == 0. {
                        c.fill(f64::NAN);
                    }
                    let mut expected = c.clone();
                    let options = GemmOptions {
                        op_a,
                        op_b,
                        alpha,
                        beta,
                    };
                    av.mul_mat_into_with(
                        bv,
                        MatrixMut::with_stride(&mut expected, m, n, ldc).unwrap(),
                        options,
                    )
                    .unwrap();
                    let backend = workspace
                        .multiply_f64_into_with(
                            av,
                            bv,
                            MatrixMut::with_stride(&mut c, m, n, ldc).unwrap(),
                            options,
                        )
                        .unwrap();
                    assert_eq!(
                        backend,
                        if native {
                            GemmBackend::Sme
                        } else {
                            GemmBackend::Portable
                        }
                    );
                    for (actual, expected) in c.chunks_exact(ldc).zip(expected.chunks_exact(ldc)) {
                        assert!(actual[n..].iter().all(|x| x.is_nan()));
                        for (x, y) in actual[..n].iter().zip(&expected[..n]) {
                            assert!((x - y).abs() <= 1e-12 * (1. + y.abs()));
                        }
                    }
                }
            }
        }
    }
}
