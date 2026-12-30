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
    let backend = GemmWorkspace::prefer_sme()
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
    for (m, n, k) in [(35, 43, 37), (73, 131, 67), (101, 100, 103), (128, 137, 64)] {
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
                    // Views need not have padding after their last row.
                    let mut storage = vec![f64::NAN; (r - 1) * ld + cols];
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
                for (alpha, beta) in [(1., 0.), (0.73, 0.), (1., 1.), (0.73, -0.41)] {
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
                        .mul_mat_into_with(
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
                    for (actual, expected) in c.chunks(ldc).zip(expected.chunks(ldc)) {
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

#[test]
fn dgemm_scaled_output_above_scratch_cap_keeps_native_tail() {
    if !Sme::detect().is_some_and(|sme| sme.supports_f64_gemm()) {
        return;
    }
    // The output exceeds 4 MiB. A maximal 240-row slab would leave only
    // 17 rows, below the native kernel's minimum. Both slabs must stay native.
    let (m, n, k) = (257, 2049, 32);
    let (lda, ldb, ldc) = (m + 3, k + 5, n + 7);
    let left = |i| (i % 7) as f64 - 3.;
    let right = |j| (j % 5) as f64 - 2.;
    let a: Vec<_> = (0..k * lda)
        .map(|p| if p % lda < m { left(p % lda) } else { f64::NAN })
        .collect();
    let b: Vec<_> = (0..n * ldb)
        .map(|p| {
            if p % ldb < k {
                right(p / ldb)
            } else {
                f64::NAN
            }
        })
        .collect();
    let mut c = vec![f64::NAN; (m - 1) * ldc + n];
    for (i, row) in c.chunks_mut(ldc).enumerate() {
        row[..n].fill(i as f64);
    }
    let options = GemmOptions {
        alpha: 1.25,
        beta: -0.5,
        op_a: Transpose::Transpose,
        op_b: Transpose::Transpose,
    };
    assert_eq!(
        GemmWorkspace::new()
            .mul_mat_into_with(
                MatrixRef::with_stride(&a, k, m, lda).unwrap(),
                MatrixRef::with_stride(&b, n, k, ldb).unwrap(),
                MatrixMut::with_stride(&mut c, m, n, ldc).unwrap(),
                options,
            )
            .unwrap(),
        GemmBackend::Sme
    );
    for (i, row) in c.chunks(ldc).enumerate() {
        for (j, &x) in row[..n].iter().enumerate() {
            assert_eq!(x, 1.25 * k as f64 * left(i) * right(j) - 0.5 * i as f64);
        }
        assert!(row[n..].iter().all(|x| x.is_nan()));
    }
}

#[test]
fn blocked_dgemm_preserves_strided_fringe_across_depth_blocks() {
    if !Sme::detect().is_some_and(|sme| sme.supports_f64_gemm()) {
        return;
    }
    let (m, n, k) = (129, 131, 3073);
    let (lda, ldb, ldc) = (m + 3, k + 5, n + 7);
    let left = |i| (i % 7) as f64 - 3.;
    let right = |j| (j % 5) as f64 - 2.;
    let depth = |p| (p % 13) as f64 - 4.;
    let mut a = vec![f64::NAN; (k - 1) * lda + m];
    let mut b = vec![f64::NAN; (n - 1) * ldb + k];
    for (p, row) in a.chunks_mut(lda).enumerate() {
        for (i, value) in row[..m].iter_mut().enumerate() {
            *value = left(i) * depth(p);
        }
    }
    for (j, row) in b.chunks_mut(ldb).enumerate() {
        row[..k].fill(right(j));
    }
    let mut c = vec![f64::NAN; (m - 1) * ldc + n];
    let options = GemmOptions {
        op_a: Transpose::Transpose,
        op_b: Transpose::Transpose,
        ..Default::default()
    };
    assert_eq!(
        GemmWorkspace::new()
            .mul_mat_into_with(
                MatrixRef::with_stride(&a, k, m, lda).unwrap(),
                MatrixRef::with_stride(&b, n, k, ldb).unwrap(),
                MatrixMut::with_stride(&mut c, m, n, ldc).unwrap(),
                options,
            )
            .unwrap(),
        GemmBackend::Sme
    );
    let depth_sum: f64 = (0..k).map(depth).sum();
    for (i, row) in c.chunks(ldc).enumerate() {
        for (j, &value) in row[..n].iter().enumerate() {
            assert_eq!(value, left(i) * right(j) * depth_sum);
        }
        assert!(row[n..].iter().all(|x| x.is_nan()));
    }
}

#[test]
fn complex_sme2_gemm_handles_partial_tiles_padded_views_and_options() {
    use blas_rust::{Complex32, Complex64};

    let (m, n, k) = (129, 131, 133);
    let stride = n + 4;
    let sme = Sme::detect();
    macro_rules! check_complex {
        ($complex:ident, $available:ident) => {{
            let zero = $complex::new(0., 0.);
            let one = $complex::new(1., 0.);
            let pad = $complex::new(31., -9.);
            let invalid = $complex::new(f32::NAN as _, f32::NAN as _);
            let mut workspace = GemmWorkspace::new();
            for (op_a, op_b, alpha, beta) in [
                (Transpose::None, Transpose::None, one, zero),
                (
                    Transpose::ConjugateTranspose,
                    Transpose::Transpose,
                    one,
                    zero,
                ),
                (
                    Transpose::None,
                    Transpose::ConjugateTranspose,
                    $complex::new(0.5, -0.25),
                    $complex::new(0.25, 0.5),
                ),
            ] {
                let options = GemmOptions {
                    op_a,
                    op_b,
                    alpha,
                    beta,
                };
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
                let (lda, ldb) = (ac + 3, bc + 5);
                let mut a = vec![invalid; ar * lda];
                let mut b = vec![invalid; br * ldb];
                for (i, row) in a.chunks_exact_mut(lda).enumerate() {
                    for (j, v) in row[..ac].iter_mut().enumerate() {
                        *v = $complex::new(((i + j) % 19) as _, ((i + j * 2) % 11) as _);
                    }
                }
                for (i, row) in b.chunks_exact_mut(ldb).enumerate() {
                    for (j, v) in row[..bc].iter_mut().enumerate() {
                        *v = $complex::new(((i + j) % 7) as _, ((i + j * 2) % 13) as _);
                    }
                }
                let a = MatrixRef::with_stride(&a, ar, ac, lda).unwrap();
                let b = MatrixRef::with_stride(&b, br, bc, ldb).unwrap();
                let mut actual = vec![pad; m * stride];
                for row in actual.chunks_exact_mut(stride) {
                    row[..n].fill(if beta == zero {
                        invalid
                    } else {
                        $complex::new(-1., 2.)
                    });
                }
                let mut expected = actual.clone();
                a.mul_mat_into_with(
                    b,
                    MatrixMut::with_stride(&mut expected, m, n, stride).unwrap(),
                    options,
                )
                .unwrap();
                let backend = workspace
                    .mul_mat_into_with(
                        a,
                        b,
                        MatrixMut::with_stride(&mut actual, m, n, stride).unwrap(),
                        options,
                    )
                    .unwrap();
                if sme.as_ref().is_some_and(Sme::$available) {
                    assert_eq!(backend, GemmBackend::Sme);
                }
                assert_eq!(actual, expected);
            }
        }};
    }
    check_complex!(Complex32, supports_cgemm);
    check_complex!(Complex64, supports_f64_gemm);
}

#[test]
fn wide_sgemm_reuses_packed_rhs_with_partial_tiles() {
    let Some(sme) = Sme::detect().filter(Sme::supports_cgemm) else {
        return;
    };
    let (m, n, k) = (257, 4099, 1537);
    let a: Vec<_> = (0..m)
        .flat_map(|i| std::iter::repeat_n((i % 5 + 1) as f32, k))
        .collect();
    let b: Vec<_> = (0..n * k).map(|j| (j % n % 7 + 1) as f32).collect();
    let mut scratch = vec![0.; m * k];
    let len = sme.recommended_b_scratch_len(m, n, k);
    assert_eq!(len, 256 * k);
    let mut rhs = vec![0.; len];
    let mut out = vec![f32::NAN; m * n];
    sme.mul_into_with_b_scratch(m, n, k, &a, &b, &mut out, &mut scratch, &mut rhs)
        .unwrap();
    for (i, row) in out.chunks_exact(n).enumerate() {
        for (j, &value) in row.iter().enumerate() {
            assert_eq!(value, ((i % 5 + 1) * (j % 7 + 1) * k) as f32);
        }
    }
}

#[test]
fn narrow_sgemm_reloads_full_tiles_across_depth_blocks() {
    let Some(sme) = Sme::detect().filter(Sme::supports_cgemm) else {
        return;
    };
    let (m, n, k) = (512, 64, 1088);
    let a: Vec<_> = (0..m)
        .flat_map(|i| (0..k).map(move |p| ((p + i) % 7) as f32 - 3.))
        .collect();
    let b: Vec<_> = (0..k)
        .flat_map(|p| (0..n).map(move |j| ((p + j) % 11) as f32 - 5.))
        .collect();
    let mut scratch = vec![0.; m * k];
    let mut out = vec![f32::NAN; m * n];
    sme.mul_into_with_b_scratch(m, n, k, &a, &b, &mut out, &mut scratch, &mut [])
        .unwrap();

    for (i, row) in out.chunks_exact(n).enumerate() {
        for (j, &value) in row.iter().enumerate() {
            let expected: f32 = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
            assert_eq!(value, expected);
        }
    }
}
