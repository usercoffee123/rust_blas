use blas_rust::{
    lapack::{gelss, gesvd, LapackError},
    Complex64, MatrixMut, MatrixRef,
};

fn close(x: Complex64, y: Complex64) {
    assert!((x.re - y.re).hypot(x.im - y.im) < 3e-12, "{x} != {y}");
}

#[test]
fn complex_svd_reconstructs_tall_and_wide_with_full_vectors() {
    for (m, n) in [(7, 4), (4, 7)] {
        let k = m.min(n);
        let a: Vec<_> = (0..m * n)
            .map(|i| Complex64::new((i * 7 % 19) as f64 / 11., (i * 13 % 29) as f64 / 21.))
            .collect();
        let mut u = vec![Complex64::default(); m * m];
        let mut vh = vec![Complex64::default(); n * n];
        let mut s = vec![0.; k];
        gesvd(
            MatrixRef::new(&a, m, n).unwrap(),
            &mut s,
            Some(MatrixMut::new(&mut u, m, m).unwrap()),
            Some(MatrixMut::new(&mut vh, n, n).unwrap()),
        )
        .unwrap();
        assert!(s.windows(2).all(|p| p[0] >= p[1] && p[1] >= 0.));
        for i in 0..m {
            for j in 0..n {
                let reconstructed = (0..k).fold(Complex64::default(), |sum, p| {
                    sum + u[i * m + p] * Complex64::new(s[p], 0.) * vh[p * n + j]
                });
                close(reconstructed, a[i * n + j]);
            }
        }
        for (q, order) in [(&u, m), (&vh, n)] {
            for i in 0..order {
                for j in 0..order {
                    let dot = (0..order).fold(Complex64::default(), |sum, p| {
                        sum + q[p * order + i].conj() * q[p * order + j]
                    });
                    close(dot, Complex64::new(if i == j { 1. } else { 0. }, 0.));
                }
            }
        }
    }
}

#[test]
fn svd_keeps_tiny_values_and_completes_the_null_space() {
    let a = [1.0, 0., 0., 0., 1e-210, 0., 0., 0., 0., 0., 0., 0.];
    let mut s = [0.; 3];
    let mut u = [0.; 16];
    let mut vh = [0.; 9];
    gesvd(
        MatrixRef::new(&a, 4, 3).unwrap(),
        &mut s,
        Some(MatrixMut::new(&mut u, 4, 4).unwrap()),
        Some(MatrixMut::new(&mut vh, 3, 3).unwrap()),
    )
    .unwrap();
    assert_eq!(s, [1., 1e-210, 0.]);
    for i in 0..4 {
        for j in 0..4 {
            let dot: f64 = (0..4).map(|p| u[p * 4 + i] * u[p * 4 + j]).sum();
            assert!((dot - if i == j { 1. } else { 0. }).abs() < 1e-12);
        }
    }
    assert_eq!(
        gesvd(
            MatrixRef::new(&[f32::NAN], 1, 1).unwrap(),
            &mut [0.],
            None,
            None
        ),
        Err(LapackError::NonFiniteInput)
    );
}

#[test]
fn real_values_only_svd_keeps_tiny_independent_and_dependent_directions() {
    let (rows, cols, stride) = (16, 8, 11);
    let mut data = vec![f64::NAN; rows * stride];
    for row in data.chunks_exact_mut(stride) {
        row[..cols].fill(0.);
    }
    for (i, value) in [5., 4., 3., 2., 1., 1e-160].into_iter().enumerate() {
        data[i * stride + i] = value;
    }
    data[6] = 5.;

    let mut values = [0.; 8];
    gesvd(
        MatrixRef::with_stride(&data, rows, cols, stride).unwrap(),
        &mut values,
        None,
        None,
    )
    .unwrap();
    assert!((values[0] - 50_f64.sqrt()).abs() < 1e-13);
    assert_eq!(&values[1..5], &[4., 3., 2., 1.]);
    assert!((values[5] / 1e-160 - 1.).abs() < 1e-13);
    assert_eq!(&values[6..], &[0., 0.]);
}

#[test]
fn gelss_solves_rank_deficient_and_minimum_norm_problems() {
    let a = [1., 0., 2., 0., 1., 0., 1., 1., 2., 2., -1., 4.];
    let mut b = [6., -6., 99., 4., 0., 99., 7., -3., 99., 7., -11., 99.];
    let rank = gelss(
        MatrixRef::new(&a, 4, 3).unwrap(),
        MatrixMut::with_stride(&mut b, 4, 2, 3).unwrap(),
        &mut [0.; 3],
        1e-12,
    )
    .unwrap();
    assert_eq!(rank, 2);
    for (i, expected) in [[1., -1.], [3., 1.], [2., -2.]].into_iter().enumerate() {
        for j in 0..2 {
            let err: f64 = b[i * 3 + j] - expected[j];
            assert!(err.abs() < 1e-12);
        }
        assert_eq!(b[i * 3 + 2], 99.);
    }

    let a = [1.0_f32, 0., 1., 0., 1., 1.];
    let mut b = [4., 5., f32::NAN];
    let rank = gelss(
        MatrixRef::new(&a, 2, 3).unwrap(),
        MatrixMut::new(&mut b, 3, 1).unwrap(),
        &mut [0.; 2],
        -1.,
    )
    .unwrap();
    assert_eq!(rank, 2);
    for (actual, expected) in b.into_iter().zip([1., 2., 3.]) {
        assert!((actual - expected).abs() < 2e-5);
    }
}

#[test]
fn wide_dependent_columns_converge_and_report_minimum_norm() {
    // Exact repeated columns create null-space iterates below the
    // smallest normal value. Both duplicated coordinates must agree.
    let (m, n) = (8, 12);
    let a: Vec<_> = (0..m * n)
        .map(|p| {
            let (i, j) = (p / n, (p % n) % 4);
            let diagonal = if i == j { 5.0_f64 } else { 0. };
            diagonal + (((i * 17 + j * 13 + i * j * 3) % 37) as f64 - 18.) / 31.
        })
        .collect();
    let solution: Vec<_> = (0..n).map(|i| (i % 4) as f64 - 1.5).collect();
    let mut b = vec![f64::NAN; n];
    for i in 0..m {
        b[i] = (0..n).map(|j| a[i * n + j] * solution[j]).sum();
    }
    let mut singular = [0.; 8];
    assert_eq!(
        gelss(
            MatrixRef::new(&a, m, n).unwrap(),
            MatrixMut::new(&mut b, n, 1).unwrap(),
            &mut singular,
            1e-12,
        )
        .unwrap(),
        4
    );
    for (value, wanted) in b.into_iter().zip(solution) {
        assert!((value - wanted).abs() < 1e-12);
    }
}

#[test]
fn independent_subnormal_direction_is_normalized_without_deflating_it() {
    let a = [1., 0., 0., 1e-310_f64, 0., 1e-310];
    let mut s = [0.; 2];
    let mut u = [0.; 6];
    gesvd(
        MatrixRef::new(&a, 3, 2).unwrap(),
        &mut s,
        Some(MatrixMut::new(&mut u, 3, 2).unwrap()),
        None,
    )
    .unwrap();
    let expected = 2_f64.sqrt() * 1e-310;
    assert!(s[1].to_bits().abs_diff(expected.to_bits()) <= 1);
    assert!((u[3].hypot(u[5]) - 1.).abs() < 1e-14);
}

#[test]
fn mixed_extreme_columns_keep_their_independent_directions() {
    let tiny = f64::from_bits(1);
    let values = [f64::MAX, 0., 0., tiny];
    let a = MatrixRef::new(&values, 2, 2).unwrap();
    let mut s = [0.; 2];
    gesvd(a, &mut s, None, None).unwrap();
    assert_eq!(s[1], tiny);
    assert!((s[0] / f64::MAX - 1.).abs() < 2. * f64::EPSILON);

    let mut b = [0., tiny];
    let rank = gelss(a, MatrixMut::new(&mut b, 2, 1).unwrap(), &mut s, 0.).unwrap();
    assert_eq!(rank, 2);
    assert_eq!(b, [0., 1.]);
}

#[test]
fn gelss_can_solve_when_the_reported_singular_value_overflows() {
    let large = f64::MAX * 0.875;
    let values = [large, large];
    let a = MatrixRef::new(&values, 2, 1).unwrap();
    let mut b = values;
    let mut s = [0.];
    let rank = gelss(a, MatrixMut::new(&mut b, 2, 1).unwrap(), &mut s, -1.).unwrap();
    assert_eq!(rank, 1);
    assert!(s[0].is_infinite());
    assert!((b[0] - 1.).abs() < 4. * f64::EPSILON);
}

#[cfg(feature = "reference-lapack")]
#[path = "support/reference_svd.rs"]
mod reference_svd;

#[cfg(feature = "reference-lapack")]
#[test]
fn singular_values_and_minimum_norm_solutions_match_the_reference() {
    use blas_rust::{lapack::LapackReal, Complex32, MatrixScalar};
    use reference_svd::{Buffers, ReferenceSvd, SvdTask};

    fn to_column_major<T: Copy>(a: &[T], m: usize, n: usize) -> Vec<T> {
        (0..m * n).map(|p| a[(p % m) * n + p / m]).collect()
    }

    fn compare<T: ReferenceSvd>(make: fn(f64, f64) -> T) {
        let tolerance: f64 = T::Real::epsilon().into();
        for (m, n) in [(17_usize, 7_usize), (7, 17)] {
            let k = m.min(n);
            let order = m.max(n);
            let nrhs = 3;
            let zero = T::Real::zero();
            let rcond = T::Real::from_f64(100. * tolerance);
            for task in [
                SvdTask::Values,
                SvdTask::Thin,
                SvdTask::LeastSquares { nrhs, rcond },
            ] {
                let solve = matches!(task, SvdTask::LeastSquares { .. });
                let a: Vec<_> = (0..m * n)
                    .map(|p| {
                        let (i, j) = (p / n, if solve { (p % n) % 4 } else { p % n });
                        let re = (((i * 17 + j * 13 + i * j * 3) % 37) as f64 - 18.) / 31.
                            + if i == j { 5. } else { 0. };
                        let im = (((i * 23 + j * 19) % 29) as f64 - 14.) / 47.;
                        make(re, im)
                    })
                    .collect();
                let mut b: Vec<_> = (0..order * nrhs)
                    .map(|i| make((i % 19) as f64 / 19., -(i as f64 % 13.) / 13.))
                    .collect();
                let mut reference_a = to_column_major(&a, m, n);
                let mut reference_b = to_column_major(&b, order, nrhs);
                let mut reference_s = vec![zero; k];
                let mut reference_u = vec![T::zero(); m * k];
                let mut reference_vh = vec![T::zero(); k * n];
                let mut work = vec![T::zero(); 128 * order + 8192];
                let mut rwork = vec![zero; 5 * k];
                let (status, rank) = T::reference_svd(
                    task,
                    m,
                    n,
                    Buffers {
                        a: &mut reference_a,
                        s: &mut reference_s,
                        u: &mut reference_u,
                        vh: &mut reference_vh,
                        b: &mut reference_b,
                        work: &mut work,
                        rwork: &mut rwork,
                    },
                );
                assert_eq!(status, 0);
                let mut s = vec![zero; k];
                let input = MatrixRef::new(&a, m, n).unwrap();
                match task {
                    SvdTask::LeastSquares { .. } => {
                        let observed_rank = gelss(
                            input,
                            MatrixMut::new(&mut b, order, nrhs).unwrap(),
                            &mut s,
                            rcond,
                        )
                        .unwrap();
                        assert_eq!(observed_rank, rank);
                        assert_eq!(rank, 4);
                        for i in 0..n {
                            for j in 0..nrhs {
                                let expected = reference_b[i + j * order];
                                let delta = (b[i * nrhs + j] - expected).euclidean_magnitude();
                                assert!(
                                    delta
                                        < 400. * tolerance * (1. + expected.euclidean_magnitude())
                                );
                            }
                        }
                    }
                    SvdTask::Thin => {
                        let mut u = vec![T::zero(); m * k];
                        let mut vh = vec![T::zero(); k * n];
                        gesvd(
                            input,
                            &mut s,
                            Some(MatrixMut::new(&mut u, m, k).unwrap()),
                            Some(MatrixMut::new(&mut vh, k, n).unwrap()),
                        )
                        .unwrap();
                        for i in 0..m {
                            for j in 0..n {
                                let value = (0..k).fold(T::zero(), |sum, p| {
                                    sum + u[i * k + p].svd_scale(s[p]) * vh[p * n + j]
                                });
                                let expected = a[i * n + j];
                                assert!(
                                    (value - expected).euclidean_magnitude() < 200. * tolerance
                                );
                            }
                        }
                    }
                    SvdTask::Values => gesvd(input, &mut s, None, None).unwrap(),
                }
                for (actual, expected) in s.into_iter().zip(reference_s) {
                    let (actual, expected): (f64, f64) = (actual.into(), expected.into());
                    assert!((actual - expected).abs() < 200. * tolerance * (1. + expected));
                }
            }
        }
    }

    compare(|re, _| re as f32);
    compare(|re, _| re);
    compare(|re, im| Complex32::new(re as f32, im as f32));
    compare(Complex64::new);
}

#[test]
fn tall_real_svd_reconstructs_after_qr_reduction() {
    let (m, n) = (128, 32);
    let a: Vec<f64> = (0..m * n)
        .map(|p| {
            let (i, j) = (p / n, p % n);
            ((i * 37 + j * 17 + i * j * 13) % 97) as f64 / 97. + if i == j { 3. } else { 0. }
        })
        .collect();
    let mut values = vec![0.; n];
    let mut u = vec![0.; m * n];
    let mut vh = vec![0.; n * n];
    gesvd(
        MatrixRef::new(&a, m, n).unwrap(),
        &mut values,
        Some(MatrixMut::new(&mut u, m, n).unwrap()),
        Some(MatrixMut::new(&mut vh, n, n).unwrap()),
    )
    .unwrap();
    assert!(values.windows(2).all(|pair| pair[0] >= pair[1]));
    for i in 0..m {
        for j in 0..n {
            let reconstructed: f64 = (0..n)
                .map(|p| u[i * n + p] * values[p] * vh[p * n + j])
                .sum();
            assert!(
                (reconstructed - a[i * n + j]).abs() < 1e-10,
                "entry ({i}, {j})"
            );
        }
    }
}
