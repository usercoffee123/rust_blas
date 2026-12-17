#![cfg(feature = "sme2-gemv")]

use blas_rust::{sme::Sme, GemvBackend, GemvOptions, MatrixRef, OperationError, Transpose};

#[test]
fn sme2_gemv_matches_reference_with_padded_rows_and_tails() {
    let sme = Sme::detect();
    let (m, n, stride) = (35, 547, 551);
    let mut storage = vec![f64::NAN; (m - 1) * stride + n];
    for i in 0..m {
        for j in 0..n {
            storage[i * stride + j] = ((i * 5 + j * 11) % 19) as f64 - 9.;
        }
    }
    let a = MatrixRef::with_stride(&storage, m, n, stride).unwrap();
    let x: Vec<_> = (0..m).map(|i| (i % 13) as f64 - 6.).collect();
    for op in [Transpose::Transpose, Transpose::ConjugateTranspose] {
        for beta in [0., 1., -0.25] {
            let initial = if beta == 0. { f64::NAN } else { 3. };
            let mut y = vec![initial; n + 2];
            y[0] = 51.;
            y[n + 1] = 57.;
            let options = GemvOptions {
                op,
                alpha: 0.75,
                beta,
            };
            let backend = a
                .mul_vec_into_with_sme(&x, &mut y[1..n + 1], options, sme.as_ref())
                .unwrap();
            if std::env::var_os("BLAS_REQUIRE_SME2").is_some() {
                assert_eq!(backend, GemvBackend::Sme2);
            }
            for j in 0..n {
                let exact: f64 = (0..m).map(|i| a[(i, j)] * x[i]).sum();
                assert_eq!(
                    y[1 + j],
                    0.75 * exact + if beta == 0. { 0. } else { beta * initial }
                );
            }
            assert_eq!((y[0], y[n + 1]), (51., 57.));
        }
    }

    let trans = GemvOptions {
        op: Transpose::Transpose,
        alpha: 0.,
        beta: -0.5,
    };
    let mut output = vec![4.; n];
    assert_eq!(
        a.mul_vec_into_with_sme(&x, &mut output, trans, sme.as_ref())
            .unwrap(),
        GemvBackend::Portable
    );
    assert!(output.iter().all(|&v| v == -2.));
    let mut out = [5.; 4];
    let a = MatrixRef::new(&[1., 0., 0., 1., 1., 1., 2., 3.], 2, 4).unwrap();
    let options = GemvOptions {
        op: Transpose::Transpose,
        ..Default::default()
    };
    assert_eq!(
        a.mul_vec_into_with_sme(&[1.], &mut out, options, sme.as_ref()),
        Err(OperationError::VectorLength {
            operand: "x",
            expected: 2,
            actual: 1
        }),
    );
    assert_eq!(out, [5.; 4]);
    assert_eq!(
        a.mul_vec_into_with_sme(&[1., 2.], &mut out, options, sme.as_ref())
            .unwrap(),
        GemvBackend::Portable,
    );
    assert_eq!(out, [3., 2., 4., 7.]);
}

#[test]
fn sme2_gemv_notrans_handles_row_and_depth_tails() {
    let sme = Sme::detect();
    for (m, n, stride) in [
        (35, 547, 551),
        (17, 513, 515),
        (129, 129, 133),
        (99, 101, 105),
        (64, 128, 129),
    ] {
        let mut storage = vec![f64::NAN; (m - 1) * stride + n];
        for i in 0..m {
            for j in 0..n {
                storage[i * stride + j] = (((i * 7 + j * 11) % 26) as f64 - 13.) / 8.;
            }
        }
        let a = MatrixRef::with_stride(&storage, m, n, stride).unwrap();
        let x: Vec<_> = (0..n).map(|j| ((j % 15) as f64 - 7.) / 4.).collect();
        for (alpha, beta) in [(1., 0.), (-0.75, 1.), (0.5, -0.25)] {
            let initial = if beta == 0. { f64::NAN } else { 3. };
            let mut y = vec![initial; m + 2];
            y[0] = 51.;
            y[m + 1] = 57.;
            let options = GemvOptions {
                op: Transpose::None,
                alpha,
                beta,
            };
            let backend = a
                .mul_vec_into_with_sme(&x, &mut y[1..=m], options, sme.as_ref())
                .unwrap();
            if std::env::var_os("BLAS_REQUIRE_SME2").is_some() {
                assert_eq!(backend, GemvBackend::Sme2, "{m}×{n}");
            }
            for (i, &actual) in y[1..=m].iter().enumerate() {
                let dot: f64 = a.row(i).iter().zip(&x).map(|(&a, &x)| a * x).sum();
                assert_eq!(
                    actual,
                    alpha * dot + if beta == 0. { 0. } else { beta * initial },
                    "{m}×{n}, output {i}",
                );
            }
            assert_eq!((y[0], y[m + 1]), (51., 57.));
        }
    }
}

#[test]
fn sme2_gemv_notrans_fallback_preserves_shortcuts() {
    let sme = Sme::detect();
    let storage = vec![f64::NAN; 128 * 128];
    let a = MatrixRef::new(&storage, 128, 128).unwrap();
    let mut y = [3.; 128];
    let options = GemvOptions {
        alpha: 0.,
        beta: -0.5,
        ..Default::default()
    };
    assert_eq!(
        a.mul_vec_into_with_sme(&[f64::NAN; 128], &mut y, options, sme.as_ref())
            .unwrap(),
        GemvBackend::Portable
    );
    assert_eq!(y, [-1.5; 128]);

    let mut y = [5.; 96];
    assert_eq!(
        MatrixRef::new(&[1.; 96 * 95], 96, 95)
            .unwrap()
            .mul_vec_into_with_sme(&[1.; 95], &mut y, GemvOptions::default(), sme.as_ref())
            .unwrap(),
        GemvBackend::Portable
    );
    assert_eq!(y, [95.; 96]);

    let short = MatrixRef::new(&[1.; 8], 2, 4).unwrap();
    let mut y = [5.; 2];
    assert_eq!(
        short
            .mul_vec_into_with_sme(&[1.; 4], &mut y, GemvOptions::default(), sme.as_ref())
            .unwrap(),
        GemvBackend::Portable
    );
    assert_eq!(y, [4.; 2]);

    let empty = MatrixRef::new(&[], 2, 0).unwrap();
    assert_eq!(
        empty
            .mul_vec_into_with_sme(&[], &mut y, GemvOptions::default(), sme.as_ref())
            .unwrap(),
        GemvBackend::Portable
    );
    assert_eq!(y, [4.; 2]);

    if let Some(sme) = sme {
        let mut y = [7.; 64];
        assert!(sme
            .try_gemv(64, 64, 64, 1., &[1.; 4095], &[1.; 64], 0., &mut y)
            .is_err());
        assert_eq!(y, [7.; 64]);
    }
}

#[test]
fn fp32_sme2_gemv_handles_partial_vectors_and_padded_rows() {
    let sme = Sme::detect();
    for (m, n, stride) in [(97, 101, 105), (67, 269, 273)] {
        let mut storage = vec![f32::NAN; (m - 1) * stride + n];
        for i in 0..m {
            for j in 0..n {
                storage[i * stride + j] = ((i * 5 + j * 11) % 19) as f32 - 9.;
            }
        }
        let a = MatrixRef::with_stride(&storage, m, n, stride).unwrap();
        for (op, input, output) in [(Transpose::None, n, m), (Transpose::Transpose, m, n)] {
            let x: Vec<_> = (0..input).map(|i| (i % 13) as f32 - 6.).collect();
            for beta in [0., -0.25] {
                let initial = if beta == 0. { f32::NAN } else { 3. };
                let mut y = vec![initial; output + 2];
                y[0] = 51.;
                y[output + 1] = 57.;
                let mut expected = vec![initial; output];
                let options = GemvOptions {
                    op,
                    alpha: 0.75,
                    beta,
                };
                a.mul_vec_into_with(&x, &mut expected, options).unwrap();
                let backend = a
                    .mul_vec_into_with_sme_f32(&x, &mut y[1..=output], options, sme.as_ref())
                    .unwrap();
                if std::env::var_os("BLAS_REQUIRE_SME2").is_some() {
                    assert_eq!(backend, GemvBackend::Sme2, "{m}×{n}, {op:?}");
                }
                assert_eq!(y[1..=output], expected, "{m}×{n}, {op:?}, beta = {beta}");
                assert_eq!((y[0], y[output + 1]), (51., 57.));
            }
        }
    }
}

#[test]
fn f64_sme2_gemv_uses_native_for_large_padded_nontransposed_input() {
    let (m, n, stride) = (2049, 2049, 2052);
    let mut storage = vec![f64::NAN; (m - 1) * stride + n];
    for i in 0..m {
        storage[i * stride..i * stride + n].fill((i % 9) as f64 - 4.);
    }
    let a = MatrixRef::with_stride(&storage, m, n, stride).unwrap();
    let x = vec![1.; n];
    let mut y = vec![f64::NAN; m];
    let sme = Sme::detect();
    let backend = a
        .mul_vec_into_with_sme(&x, &mut y, GemvOptions::default(), sme.as_ref())
        .unwrap();
    if std::env::var_os("BLAS_REQUIRE_SME2").is_some() {
        assert_eq!(backend, GemvBackend::Sme2);
    }
    assert!(y
        .iter()
        .enumerate()
        .all(|(i, &yi)| yi == ((i % 9) as f64 - 4.) * n as f64));
}
