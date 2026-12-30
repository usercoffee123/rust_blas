use blas_rust::{
    lapack::{
        gbsv, gbtrf, gbtrs, gtsv, gttrf, gttrs, hesv, hetrf, hetrs, sysv, sytrf, sytrs,
        LapackError, SymmetricPivot,
    },
    Complex64, MatrixMut, MatrixRef, Transpose, Triangle,
};

fn close(actual: Complex64, expected: Complex64) {
    assert!(
        (actual.re - expected.re).hypot(actual.im - expected.im)
            <= 2e-10 * (1. + expected.re.hypot(expected.im)),
        "{actual:?} != {expected:?}"
    );
}

fn rhs(
    a: &[Complex64],
    n: usize,
    x: &[Complex64],
    columns: usize,
    op: Transpose,
) -> Vec<Complex64> {
    (0..n)
        .flat_map(|i| {
            (0..columns).map(move |j| {
                (0..n).fold(Complex64::default(), |sum, k| {
                    let entry = match op {
                        Transpose::None => a[i * n + k],
                        Transpose::Transpose => a[k * n + i],
                        Transpose::ConjugateTranspose => a[k * n + i].conj(),
                    };
                    sum + entry * x[k * columns + j]
                })
            })
        })
        .collect()
}

fn expected(n: usize, columns: usize) -> Vec<Complex64> {
    (0..n * columns)
        .map(|i| Complex64::new((i % 11) as f64 / 13. - 0.5, (i % 7) as f64 / 9. - 0.3))
        .collect()
}

#[test]
fn tridiagonal_pivots_and_transposed_solves() {
    let n = 5;
    let columns = 2;
    let mut d = [
        Complex64::new(0., 0.),
        Complex64::new(0.1, 0.1),
        Complex64::new(2., 1.),
        Complex64::new(1., -1.),
        Complex64::new(3., 1.),
    ];
    let mut dl = [Complex64::new(2., 1.); 4];
    let mut du = [Complex64::new(1., -0.25); 4];
    let (mut d_driver, mut dl_driver, mut du_driver) = (d, dl, du);
    let mut a = vec![Complex64::default(); n * n];
    for i in 0..n {
        a[i * n + i] = d[i];
        if i + 1 < n {
            a[(i + 1) * n + i] = dl[i];
            a[i * n + i + 1] = du[i];
        }
    }
    let x = expected(n, columns);
    let mut pivots = [0; 5];
    let mut du2 = [Complex64::default(); 3];
    gttrf(&mut dl, &mut d, &mut du, &mut du2, &mut pivots).unwrap();
    assert_eq!(pivots[0], 1);
    assert_eq!(du2[0], Complex64::new(1., -0.25));
    for op in [
        Transpose::None,
        Transpose::Transpose,
        Transpose::ConjugateTranspose,
    ] {
        let original = rhs(&a, n, &x, columns, op);
        let sentinel = Complex64::new(91., -2.);
        let mut b = vec![sentinel; n * (columns + 1)];
        for i in 0..n {
            b[i * (columns + 1)..i * (columns + 1) + columns]
                .copy_from_slice(&original[i * columns..(i + 1) * columns]);
        }
        gttrs(
            op,
            &dl,
            &d,
            &du,
            &du2,
            &pivots,
            MatrixMut::with_stride(&mut b, n, columns, columns + 1).unwrap(),
        )
        .unwrap();
        for i in 0..n {
            for j in 0..columns {
                close(b[i * (columns + 1) + j], x[i * columns + j]);
            }
            assert_eq!(b[i * (columns + 1) + columns], sentinel);
        }
    }
    let mut b = rhs(&a, n, &x, columns, Transpose::None);
    gtsv(
        &mut dl_driver,
        &mut d_driver,
        &mut du_driver,
        MatrixMut::new(&mut b, n, columns).unwrap(),
    )
    .unwrap();
    for (actual, wanted) in b.into_iter().zip(x) {
        close(actual, wanted);
    }
    assert_eq!(&dl_driver[..du2.len()], du2);
}

#[test]
fn banded_fill_and_pivoted_transpose_solve() {
    for (lower, upper) in [(0, 3), (3, 0), (3, 2), (10, 9), (0, 0)] {
        let n = 9;
        let columns = 3;
        let diagonal = lower + upper;
        let width = diagonal + lower + 1;
        let stride = width + 2;
        let pad = Complex64::new(53., 42.);
        let mut a = vec![Complex64::default(); n * n];
        let mut ab = vec![pad; (n - 1) * stride + width];
        for j in 0..n {
            for i in j.saturating_sub(upper)..(j + lower + 1).min(n) {
                let value = if i == j {
                    if lower > 0 && upper > 0 && j == 0 {
                        Complex64::default()
                    } else {
                        Complex64::new(4., 0.2)
                    }
                } else if j == 0 && i == lower.min(n - 1) {
                    Complex64::new(5., -1.)
                } else {
                    Complex64::new((i * 3 + j * 7 + 1) as f64 / 180., (i + j + 1) as f64 / 110.)
                };
                a[i * n + j] = value;
                ab[j * stride + diagonal + i - j] = value;
            }
        }
        let mut ab_driver = ab.clone();
        let x = expected(n, columns);
        let mut pivots = [0; 9];
        gbtrf(
            lower,
            upper,
            MatrixMut::with_stride(&mut ab, n, width, stride).unwrap(),
            &mut pivots,
        )
        .unwrap();
        if lower != 0 && upper != 0 {
            assert_eq!(pivots[0], lower.min(n - 1));
        }
        let factor = MatrixRef::with_stride(&ab, n, width, stride).unwrap();
        for op in [
            Transpose::None,
            Transpose::Transpose,
            Transpose::ConjugateTranspose,
        ] {
            let mut b = rhs(&a, n, &x, columns, op);
            gbtrs(
                op,
                lower,
                upper,
                factor,
                &pivots,
                MatrixMut::new(&mut b, n, columns).unwrap(),
            )
            .unwrap();
            for (actual, &wanted) in b.into_iter().zip(&x) {
                close(actual, wanted);
            }
        }
        for j in 0..n - 1 {
            assert_eq!(&ab[j * stride + width..(j + 1) * stride], &[pad; 2]);
        }
        let mut b = rhs(&a, n, &x, columns, Transpose::None);
        gbsv(
            lower,
            upper,
            MatrixMut::with_stride(&mut ab_driver, n, width, stride).unwrap(),
            &mut pivots,
            MatrixMut::new(&mut b, n, columns).unwrap(),
        )
        .unwrap();
        for (actual, wanted) in b.into_iter().zip(x) {
            close(actual, wanted);
        }
    }
}

#[test]
fn structured_singular_and_invalid_factors_leave_rhs_unchanged() {
    let mut rhs = [7., 9.];
    assert_eq!(
        gtsv(
            &mut [0.],
            &mut [2., 0.],
            &mut [0.],
            MatrixMut::new(&mut rhs, 2, 1).unwrap()
        ),
        Err(LapackError::Singular { index: 1 })
    );
    assert_eq!(
        gttrs(
            Transpose::None,
            &[0.],
            &[1., 2.],
            &[0.],
            &[],
            &[0, 0],
            MatrixMut::new(&mut rhs, 2, 1).unwrap()
        ),
        Err(LapackError::InvalidPivot { index: 1, pivot: 0 })
    );
    assert_eq!(
        gbsv(
            0,
            0,
            MatrixMut::new(&mut [2., 0.], 2, 1).unwrap(),
            &mut [0; 2],
            MatrixMut::new(&mut rhs, 2, 1).unwrap()
        ),
        Err(LapackError::Singular { index: 1 })
    );
    assert_eq!(rhs, [7., 9.]);
    gtsv::<f64>(
        &mut [],
        &mut [],
        &mut [],
        MatrixMut::new(&mut [], 0, 3).unwrap(),
    )
    .unwrap();
}

#[test]
fn indefinite_factors_use_two_by_two_pivots_and_keep_unused_triangle() {
    for columns in [1, 2, 4, 8, 16, 17] {
        check_indefinite_columns(columns);
    }
}

fn check_indefinite_columns(columns: usize) {
    let n = 7;
    for hermitian in [false, true] {
        let mut a = vec![Complex64::default(); n * n];
        for i in 0..n {
            for j in 0..=i {
                let value = if i == j {
                    if j == 0 || j == n - 1 {
                        Complex64::default()
                    } else {
                        Complex64::new(if j % 2 == 0 { 4. } else { -3. }, 0.)
                    }
                } else if i == n - 1 && j == 0 {
                    Complex64::new(5., 1.2)
                } else {
                    Complex64::new((i + j) as f64 / 50., (i * j + 1) as f64 / 48.)
                };
                a[i * n + j] = value;
                a[j * n + i] = if hermitian { value.conj() } else { value };
            }
        }
        let x = expected(n, columns);
        for triangle in [Triangle::Lower, Triangle::Upper] {
            let sentinel = Complex64::new(97., 81.);
            let mut factor = a.clone();
            for i in 0..n {
                for j in 0..n {
                    if (triangle == Triangle::Lower && i < j)
                        || (triangle == Triangle::Upper && i > j)
                    {
                        factor[i * n + j] = sentinel;
                    }
                }
            }
            let mut driver = factor.clone();
            let mut pivots = vec![SymmetricPivot::default(); n];
            let factor_view = MatrixMut::new(&mut factor, n, n).unwrap();
            if hermitian {
                hetrf(triangle, factor_view, &mut pivots)
            } else {
                sytrf(triangle, factor_view, &mut pivots)
            }
            .unwrap();
            let first = if triangle == Triangle::Lower {
                0
            } else {
                n - 1
            };
            assert!(matches!(pivots[first], SymmetricPivot::Pair(_)));
            let mut b_driver = rhs(&a, n, &x, columns, Transpose::None);
            let stride = columns + 3;
            let mut b = vec![sentinel; n * stride];
            for (dst, src) in b
                .chunks_exact_mut(stride)
                .zip(b_driver.chunks_exact(columns))
            {
                dst[..columns].copy_from_slice(src);
            }
            let a_view = MatrixRef::new(&factor, n, n).unwrap();
            let b_view = MatrixMut::with_stride(&mut b, n, columns, stride).unwrap();
            if hermitian {
                hetrs(triangle, a_view, &pivots, b_view)
            } else {
                sytrs(triangle, a_view, &pivots, b_view)
            }
            .unwrap();
            let a_view = MatrixMut::new(&mut driver, n, n).unwrap();
            let b_view = MatrixMut::new(&mut b_driver, n, columns).unwrap();
            if hermitian {
                hesv(triangle, a_view, &mut pivots, b_view)
            } else {
                sysv(triangle, a_view, &mut pivots, b_view)
            }
            .unwrap();
            for (row, want) in b.chunks_exact(stride).zip(x.chunks_exact(columns)) {
                for (&actual, &wanted) in row.iter().zip(want) {
                    close(actual, wanted);
                }
                assert_eq!(&row[columns..], &[sentinel; 3]);
            }
            for (actual, &wanted) in b_driver.into_iter().zip(&x) {
                close(actual, wanted);
            }
            for i in 0..n {
                for j in 0..n {
                    if (triangle == Triangle::Lower && i < j)
                        || (triangle == Triangle::Upper && i > j)
                    {
                        assert_eq!(factor[i * n + j], sentinel);
                    }
                }
            }
        }
    }
}

#[test]
fn estimates_condition_and_refines_complex_solutions() {
    use blas_rust::lapack::{gecon, gerfs, getrf, ConditionNorm};

    let mut diagonal = [1., 0., 0., 0., 2., 0., 0., 0., 4.];
    getrf(MatrixMut::new(&mut diagonal, 3, 3).unwrap(), &mut [0; 3]).unwrap();
    let factors = MatrixRef::new(&diagonal, 3, 3).unwrap();
    for norm in [ConditionNorm::One, ConditionNorm::Infinity] {
        assert_eq!(gecon(norm, factors, 4.), Ok(0.25));
        assert_eq!(gecon(norm, factors, -1.), Err(LapackError::InvalidNorm));
    }
    let bad = MatrixRef::new(&[0.], 1, 1).unwrap();
    assert_eq!(gecon(ConditionNorm::One, bad, 1.), Ok(0.));

    let n = 3;
    let columns = 2;
    let a = [
        Complex64::new(0., 0.),
        Complex64::new(3., 1.),
        Complex64::new(0., -1.),
        Complex64::new(2., 1.),
        Complex64::new(1., 0.),
        Complex64::new(-1., 1.),
        Complex64::new(1., 1.),
        Complex64::new(0., -1.),
        Complex64::new(4., -1.),
    ];
    let mut lu = a;
    let mut pivots = [0; 3];
    getrf(MatrixMut::new(&mut lu, n, n).unwrap(), &mut pivots).unwrap();
    let x = expected(n, columns);
    for op in [
        Transpose::None,
        Transpose::Transpose,
        Transpose::ConjugateTranspose,
    ] {
        let b = rhs(&a, n, &x, columns, op);
        let pad = Complex64::new(90., 1.);
        let mut approximate = [pad; 9];
        for i in 0..n {
            approximate[i * 3..i * 3 + columns].fill(Complex64::default());
        }
        let mut ferr = [-1.; 2];
        let mut berr = [-1.; 2];
        gerfs(
            op,
            MatrixRef::new(&a, n, n).unwrap(),
            MatrixRef::new(&lu, n, n).unwrap(),
            &pivots,
            MatrixRef::new(&b, n, columns).unwrap(),
            MatrixMut::with_stride(&mut approximate, n, columns, 3).unwrap(),
            &mut ferr,
            &mut berr,
        )
        .unwrap();
        for i in 0..n {
            for j in 0..columns {
                close(approximate[i * 3 + j], x[i * columns + j]);
            }
            assert_eq!(approximate[i * 3 + 2], pad);
        }
        assert!(berr.into_iter().all(|value| (0. ..1e-12).contains(&value)));
        assert!(ferr.into_iter().all(|value| (0. ..1e-10).contains(&value)));
    }
}
