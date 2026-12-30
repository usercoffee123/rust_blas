use blas_rust::{
    lapack::{gels, geqrf, orgqr, ormqr, LapackError},
    MatrixMut, MatrixRef, Side, Transpose,
};

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 3e-11 * (1. + expected.abs()),
        "{actual} != {expected}"
    );
}

fn fixture(i: usize, j: usize) -> f64 {
    let diagonal = if i == j { 4. } else { 0. };
    diagonal + (((i * 19 + j * 13 + i * j * 7) % 43) as f64 - 21.) / 43.
}

#[test]
fn qr_reconstructs_and_forms_orthogonal_q_with_padding() {
    for (m, n) in [(9, 5), (6, 11), (211, 197), (197, 211)] {
        let stride = n + 3;
        let k = m.min(n);
        let mut factors = vec![77.; (m - 1) * stride + n];
        for i in 0..m {
            for j in 0..n {
                factors[i * stride + j] = fixture(i, j);
            }
        }
        let mut tau = vec![0.; k];
        geqrf(
            MatrixMut::with_stride(&mut factors, m, n, stride).unwrap(),
            &mut tau,
        )
        .unwrap();
        let q_stride = m + 2;
        let mut q = vec![88.; m * q_stride];
        for i in 0..m {
            q[i * q_stride..i * q_stride + k].copy_from_slice(&factors[i * stride..i * stride + k]);
        }
        orgqr(
            MatrixMut::with_stride(&mut q, m, m, q_stride).unwrap(),
            &tau,
        )
        .unwrap();
        for i in 0..m {
            for j in 0..n {
                close(
                    (0..k.min(j + 1))
                        .map(|p| q[i * q_stride + p] * factors[p * stride + j])
                        .sum(),
                    fixture(i, j),
                );
            }
            for j in 0..m {
                close(
                    (0..m)
                        .map(|p| q[p * q_stride + i] * q[p * q_stride + j])
                        .sum(),
                    f64::from(i == j),
                );
            }
            assert!(q[i * q_stride + m..(i + 1) * q_stride]
                .iter()
                .all(|&x| x == 88.));
            if i + 1 < m {
                assert!(factors[i * stride + n..(i + 1) * stride]
                    .iter()
                    .all(|&x| x == 77.));
            }
        }
    }
}

#[cfg(feature = "sme2-gemm")]
#[test]
fn qr_reconstructs_a_padded_native_panel_with_an_identity_reflector() {
    check_qr_identity_reflector(geqrf);
}

#[cfg(feature = "threading")]
#[test]
fn threaded_qr_reconstructs_a_padded_panel_with_an_identity_reflector() {
    let mut workspace = blas_rust::LinearAlgebraWorkspace::portable();
    workspace
        .gemm_workspace()
        .set_num_threads(std::num::NonZeroUsize::new(4).unwrap())
        .unwrap();
    check_qr_identity_reflector(|a, tau| workspace.geqrf(a, tau));
}

#[cfg(any(feature = "sme2-gemm", feature = "threading"))]
fn check_qr_identity_reflector(
    mut factorize: impl FnMut(MatrixMut<'_, f64>, &mut [f64]) -> Result<(), LapackError>,
) {
    let (m, n) = (1081, 1043);
    let stride = n + 7;
    let mut factors = vec![77.; m * stride];
    let probe: Vec<_> = (0..n).map(|j| (j % 17) as f64 / 8. - 1.).collect();
    let mut expected = vec![0.; m];
    for (i, row) in factors.chunks_exact_mut(stride).enumerate() {
        row[0] = f64::from(i == 0);
        for (j, entry) in row[1..n].iter_mut().enumerate() {
            *entry = fixture(i, j + 1);
        }
        expected[i] = row.iter().zip(&probe).map(|(&a, &x)| a * x).sum();
    }

    let mut tau = vec![0.; n];
    factorize(
        MatrixMut::with_stride(&mut factors, m, n, stride).unwrap(),
        &mut tau,
    )
    .unwrap();
    assert_eq!(tau[0], 0.);

    let mut projected = vec![0.; m];
    for (i, value) in projected.iter_mut().take(n).enumerate() {
        *value = factors[i * stride + i..i * stride + n]
            .iter()
            .zip(&probe[i..])
            .map(|(&r, &x)| r * x)
            .sum();
    }
    ormqr(
        Side::Left,
        Transpose::None,
        MatrixRef::with_stride(&factors, m, n, stride).unwrap(),
        &tau,
        MatrixMut::new(&mut projected, m, 1).unwrap(),
    )
    .unwrap();
    for (&actual, &reference) in projected.iter().zip(&expected) {
        close(actual, reference);
    }
    assert!(factors
        .chunks_exact(stride)
        .all(|row| row[n..].iter().all(|&x| x == 77.)));
}

#[test]
fn ormqr_applies_q_on_both_sides_and_in_both_orders() {
    let order = 133;
    let k = 129;
    let mut a: Vec<_> = (0..order * k).map(|z| fixture(z / k, z % k)).collect();
    let mut tau = vec![0.; k];
    geqrf(MatrixMut::new(&mut a, order, k).unwrap(), &mut tau).unwrap();
    let mut q = vec![0.; order * order];
    for i in 0..order {
        q[i * order..i * order + k].copy_from_slice(&a[i * k..(i + 1) * k]);
    }
    orgqr(MatrixMut::new(&mut q, order, order).unwrap(), &tau).unwrap();
    let a = MatrixRef::new(&a, order, k).unwrap();
    for (side, m, n) in [
        (Side::Left, order, 67),
        (Side::Left, order, 7),
        (Side::Right, 69, order),
    ] {
        for op in [
            Transpose::None,
            Transpose::Transpose,
            Transpose::ConjugateTranspose,
        ] {
            let stride = n + 1;
            let mut c = vec![90.; m * stride];
            for i in 0..m {
                for j in 0..n {
                    c[i * stride + j] = fixture(i, j);
                }
            }
            ormqr(
                side,
                op,
                a,
                &tau,
                MatrixMut::with_stride(&mut c, m, n, stride).unwrap(),
            )
            .unwrap();
            let read_q = |i, j| {
                if op == Transpose::None {
                    q[i * order + j]
                } else {
                    q[j * order + i]
                }
            };
            for i in 0..m {
                for j in 0..n {
                    let expected = (0..order)
                        .map(|p| match side {
                            Side::Left => read_q(i, p) * fixture(p, j),
                            Side::Right => fixture(i, p) * read_q(p, j),
                        })
                        .sum();
                    close(c[i * stride + j], expected);
                }
                assert_eq!(c[i * stride + n], 90.);
            }
        }
    }
}

#[test]
fn gels_solves_tall_wide_and_transposed_systems() {
    let a = [1., 0., 0., 1., 1., 1.];
    for (m, n, op) in [
        (3, 2, Transpose::None),
        (2, 3, Transpose::Transpose),
        (2, 3, Transpose::None),
        (3, 2, Transpose::ConjugateTranspose),
    ] {
        let mut factors = if m == 3 { a } else { [1., 0., 1., 0., 1., 1.] };
        let tall = (m == 3) == (op == Transpose::None);
        let mut b = if tall {
            // solutions [2,3] and [-1,2], with residuals of norm sqrt(3) and zero
            [3., -1., 99., 4., 2., 99., 4., 1., 99.]
        } else {
            // each solution lies in the span of the two rows of op(A)
            [4., 1., 99., 5., -1., 99., f64::NAN, f64::NAN, 99.]
        };
        gels(
            op,
            MatrixMut::new(&mut factors, m, n).unwrap(),
            MatrixMut::with_stride(&mut b, 3, 2, 3).unwrap(),
        )
        .unwrap();
        if tall {
            for (got, expected) in [
                (b[0], 2.),
                (b[3], 3.),
                (b[1], -1.),
                (b[4], 2.),
                (b[6].abs(), 3_f64.sqrt()),
                (b[7], 0.),
            ] {
                close(got, expected);
            }
        } else {
            for (got, expected) in [
                (b[0], 1.),
                (b[3], 2.),
                (b[6], 3.),
                (b[1], 1.),
                (b[4], -1.),
                (b[7], 0.),
            ] {
                close(got, expected);
            }
        }
        assert_eq!([b[2], b[5], b[8]], [99.; 3]);
    }
}

#[test]
fn qr_checks_shapes_and_gels_preserves_rhs_on_zero_pivot() {
    let mut original = [1., 0., 0., 0., 0., 0.];
    assert!(geqrf(MatrixMut::new(&mut original, 3, 2).unwrap(), &mut [0.]).is_err());
    assert_eq!(original, [1., 0., 0., 0., 0., 0.]);
    let mut b = [2., 3., 4.];
    assert_eq!(
        gels(
            Transpose::None,
            MatrixMut::new(&mut original, 3, 2).unwrap(),
            MatrixMut::new(&mut b, 3, 1).unwrap()
        ),
        Err(LapackError::RankDeficient { index: 1 })
    );
    assert_eq!(b, [2., 3., 4.]);
    let mut q = [99.; 6];
    orgqr(MatrixMut::new(&mut q, 3, 2).unwrap(), &[]).unwrap();
    assert_eq!(q, [1., 0., 0., 1., 0., 0.]);
    gels(
        Transpose::None,
        MatrixMut::new(&mut [], 0, 2).unwrap(),
        MatrixMut::new(&mut b[..2], 2, 1).unwrap(),
    )
    .unwrap();
    assert_eq!(b, [0., 0., 4.]);
}

#[test]
fn householder_and_gels_handle_subnormal_and_large_inputs() {
    for scale in [1e-310_f64, 7e307] {
        let mut a = [scale, scale, 0.];
        let mut tau = [0.];
        geqrf(MatrixMut::new(&mut a, 3, 1).unwrap(), &mut tau).unwrap();
        close(a[0] / scale, -2_f64.sqrt());
        assert!(tau[0].is_finite());
        let mut a = [scale, scale, 0.];
        let mut b = [scale, scale, 0.];
        gels(
            Transpose::None,
            MatrixMut::new(&mut a, 3, 1).unwrap(),
            MatrixMut::new(&mut b, 3, 1).unwrap(),
        )
        .unwrap();
        close(b[0], 1.);
    }
    let mut a = [1e-40_f32, 1e-40];
    let mut b = a;
    gels(
        Transpose::None,
        MatrixMut::new(&mut a, 2, 1).unwrap(),
        MatrixMut::new(&mut b, 2, 1).unwrap(),
    )
    .unwrap();
    assert!((b[0] - 1.).abs() < 2e-6);
}

#[test]
fn least_squares_with_no_rhs_preserves_storage_and_initializes_pivots() {
    use blas_rust::{
        lapack::{complex_qr, gelsy},
        Complex64,
    };

    macro_rules! check_empty_rhs {
        ($gels:path, $gelsy:path, $value:expr) => {{
            let mut factors = [$value; 2];
            let mut rhs = [$value; 1];
            $gels(
                Transpose::None,
                MatrixMut::new(&mut factors, 1, 2).unwrap(),
                MatrixMut::with_stride(&mut rhs, 2, 0, 5).unwrap(),
            )
            .unwrap();

            let mut permutation = [usize::MAX; 2];
            let rank = $gelsy(
                MatrixMut::new(&mut factors, 1, 2).unwrap(),
                MatrixMut::with_stride(&mut rhs, 2, 0, 5).unwrap(),
                &mut permutation,
                0.0,
            )
            .unwrap();
            assert_eq!(rank, 0);
            assert_eq!(permutation, [0, 1]);
            assert_eq!(factors, [$value; 2]);
            assert_eq!(rhs, [$value; 1]);
        }};
    }

    check_empty_rhs!(gels, gelsy, 3.0_f64);
    check_empty_rhs!(
        complex_qr::gels,
        complex_qr::gelsy,
        Complex64::new(3.0, 1.0)
    );
}

#[test]
fn narrow_ormqr_ignores_padding_and_inactive_reflectors() {
    // The strictly lower triangle and the nonzero tau entries define Q.
    // Upper-triangle data and the tails of identity reflectors are unused.
    let (m, depth, lda) = (263, 67, 72);
    let mut factors = vec![f64::NAN; m * lda];
    let mut tau = vec![0.; depth];
    for k in 0..depth {
        if k % 9 == 0 {
            continue;
        }
        let mut norm = 1.;
        for i in k + 1..m {
            let value = fixture(i, k);
            factors[i * lda + k] = value;
            norm += value * value;
        }
        tau[k] = 2. / norm;
    }
    let a = MatrixRef::with_stride(&factors, m, depth, lda).unwrap();
    for n in [1, 3, 8, 16, 31] {
        let stride = n + 3;
        let mut data = vec![91.; m * stride];
        for i in 0..m {
            for j in 0..n {
                data[i * stride + j] = fixture(i, j);
            }
        }
        for op in [Transpose::None, Transpose::Transpose] {
            ormqr(
                Side::Left,
                op,
                a,
                &tau,
                MatrixMut::with_stride(&mut data, m, n, stride).unwrap(),
            )
            .unwrap();
            for row in data.chunks_exact(stride) {
                assert_eq!(&row[n..], &[91.; 3]);
            }
        }
        for i in 0..m {
            for j in 0..n {
                close(data[i * stride + j], fixture(i, j));
            }
        }
    }
}
