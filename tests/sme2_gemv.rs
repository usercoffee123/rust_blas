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
    let mut y = vec![0.; m];
    let input = vec![1.; n];
    assert_eq!(
        a.mul_vec_into_with_sme(&input, &mut y, GemvOptions::default(), sme.as_ref())
            .unwrap(),
        GemvBackend::Portable
    );
    assert!(y
        .iter()
        .enumerate()
        .all(|(i, &v)| v == a.row(i).iter().sum()));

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
