use blas_rust::{
    lapack::{gesv, getrf, getrs, posv, potrf, potrs, LapackError},
    Complex32, Complex64, MatrixMut, MatrixRef, Transpose, Triangle,
};

fn close(actual: Complex64, expected: Complex64) {
    assert!(
        (actual.re - expected.re).hypot(actual.im - expected.im)
            <= 2e-11 * (1. + expected.re.hypot(expected.im)),
        "{actual} != {expected}"
    );
}

#[test]
fn complex_lu_pivots_and_solves_all_orientations() {
    let a = [
        Complex64::new(0., 0.),
        Complex64::new(2., -1.),
        Complex64::new(1., 2.),
        Complex64::new(3., 1.),
        Complex64::new(2., 3.),
        Complex64::new(0., 1.),
        Complex64::new(1., -1.),
        Complex64::new(0., -2.),
        Complex64::new(4., -1.),
    ];
    let pad = Complex64::new(92., -8.);
    let mut factors = Vec::new();
    for row in a.chunks_exact(3) {
        factors.extend_from_slice(row);
        factors.push(pad);
    }
    let mut pivots = [0; 3];
    getrf(
        MatrixMut::with_stride(&mut factors, 3, 3, 4).unwrap(),
        &mut pivots,
    )
    .unwrap();
    assert_eq!(pivots[0], 1);
    let lu = MatrixRef::with_stride(&factors, 3, 3, 4).unwrap();
    let solution = [
        Complex64::new(1., -1.),
        Complex64::new(2., 1.),
        Complex64::new(-1., 2.),
        Complex64::new(0., 1.),
        Complex64::new(2., -1.),
        Complex64::new(0., -3.),
    ];
    for op in [
        Transpose::None,
        Transpose::Transpose,
        Transpose::ConjugateTranspose,
    ] {
        let mut b = [pad; 9];
        for i in 0..3 {
            for j in 0..2 {
                b[i * 3 + j] = (0..3).fold(Complex64::default(), |sum, k| {
                    let value = match op {
                        Transpose::None => a[i * 3 + k],
                        Transpose::Transpose => a[k * 3 + i],
                        Transpose::ConjugateTranspose => a[k * 3 + i].conj(),
                    };
                    sum + value * solution[k * 2 + j]
                });
            }
        }
        getrs(
            op,
            lu,
            &pivots,
            MatrixMut::with_stride(&mut b, 3, 2, 3).unwrap(),
        )
        .unwrap();
        for i in 0..3 {
            for j in 0..2 {
                close(b[i * 3 + j], solution[i * 2 + j]);
            }
            assert_eq!(b[i * 3 + 2], pad);
            assert_eq!(factors[i * 4 + 3], pad);
        }
    }
}

#[test]
fn hermitian_cholesky_solves_both_triangles_across_panels() {
    for n in [7, 519] {
        let u: Vec<_> = (0..n)
            .map(|i| Complex64::new((i % 7) as f64 / 30., (i % 11) as f64 / 37.))
            .collect();
        let x: Vec<_> = (0..n)
            .map(|i| Complex64::new((i % 13) as f64 / 5., -((i % 23) as f64) / 13.))
            .collect();
        let projection = u
            .iter()
            .zip(&x)
            .fold(Complex64::default(), |sum, (&ui, &xi)| sum + ui.conj() * xi);
        let b: Vec<_> = (0..n)
            .map(|i| Complex64::new(4., 0.) * x[i] + u[i] * projection)
            .collect();
        for triangle in [Triangle::Lower, Triangle::Upper] {
            let pad = Complex64::new(91., -7.);
            let stride = n + 2;
            let mut a = vec![pad; n * stride];
            for i in 0..n {
                for j in 0..n {
                    let selected = match triangle {
                        Triangle::Lower => i >= j,
                        Triangle::Upper => i <= j,
                    };
                    a[i * stride + j] = if i == j {
                        Complex64::new(4. + (u[i] * u[i].conj()).re, f64::NAN)
                    } else if selected {
                        u[i] * u[j].conj()
                    } else {
                        Complex64::new(f64::NAN, f64::NAN)
                    };
                }
            }
            let mut actual = b.clone();
            if n == 7 {
                potrf(
                    triangle,
                    MatrixMut::with_stride(&mut a, n, n, stride).unwrap(),
                )
                .unwrap();
                potrs(
                    triangle,
                    MatrixRef::with_stride(&a, n, n, stride).unwrap(),
                    MatrixMut::new(&mut actual, n, 1).unwrap(),
                )
                .unwrap();
            } else {
                posv(
                    triangle,
                    MatrixMut::with_stride(&mut a, n, n, stride).unwrap(),
                    MatrixMut::new(&mut actual, n, 1).unwrap(),
                )
                .unwrap();
            }
            for i in 0..n {
                close(actual[i], x[i]);
                assert_eq!(a[i * stride + i].im, 0.);
                for j in 0..n {
                    if (triangle == Triangle::Lower && i < j)
                        || (triangle == Triangle::Upper && i > j)
                    {
                        assert!(a[i * stride + j].re.is_nan() && a[i * stride + j].im.is_nan());
                    }
                }
                assert_eq!(&a[i * stride + n..(i + 1) * stride], &[pad; 2]);
            }
        }
    }
}

#[test]
fn complex_single_precision_drivers_preserve_rhs_on_failure() {
    let one = Complex32::new(1., 1.);
    let zero = Complex32::default();
    let mut b = [one; 2];
    let mut a = [one, zero, zero, zero];
    assert_eq!(
        gesv(
            MatrixMut::new(&mut a, 2, 2).unwrap(),
            &mut [0; 2],
            MatrixMut::new(&mut b, 2, 1).unwrap()
        ),
        Err(LapackError::Singular { index: 1 })
    );
    assert_eq!(b, [one; 2]);

    let mut a = [one, zero, zero, Complex32::new(-1., 4.)];
    assert_eq!(
        posv(
            Triangle::Lower,
            MatrixMut::new(&mut a, 2, 2).unwrap(),
            MatrixMut::new(&mut b, 2, 1).unwrap()
        ),
        Err(LapackError::NotPositiveDefinite { index: 1 })
    );
    assert_eq!(b, [one; 2]);
}
