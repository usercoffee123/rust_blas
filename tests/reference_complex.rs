#![cfg(feature = "reference-lapack")]

use blas_rust::{
    lapack::{gesv, getrf, getrs, posv, potrf, potrs},
    Complex32, Complex64, MatrixMut, MatrixRef, Transpose, Triangle,
};

#[path = "support/reference_lapack.rs"]
mod oracle;
use oracle::ReferenceLapack;

macro_rules! parity {
    ($module:ident, $ty:ty, $tol:expr) => {
        mod $module {
            use super::*;
            type C = $ty;
            type Real = <$ty as blas_rust::MatrixScalar>::Real;

            fn col_major(a: &[C], m: usize, n: usize) -> Vec<C> {
                (0..m * n).map(|p| a[(p % m) * n + p / m]).collect()
            }

            fn close(actual: C, expected: C) {
                assert!(
                    (actual.re - expected.re).hypot(actual.im - expected.im)
                        <= $tol * (1. + expected.re.hypot(expected.im)),
                    "{actual} != {expected}"
                );
            }

            fn rhs(a: &[C], n: usize, nrhs: usize, op: Transpose) -> (Vec<C>, Vec<C>) {
                let x: Vec<_> = (0..n * nrhs)
                    .map(|i| {
                        C::new(
                            (i * 9 % 23) as Real / 19. - 0.5,
                            (i * 7 % 19) as Real / 29. - 0.5,
                        )
                    })
                    .collect();
                let b = (0..n * nrhs)
                    .map(|p| {
                        let (i, j) = (p / nrhs, p % nrhs);
                        (0..n).fold(C::default(), |sum, k| {
                            let value = match op {
                                Transpose::None => a[i * n + k],
                                Transpose::Transpose => a[k * n + i],
                                Transpose::ConjugateTranspose => a[k * n + i].conj(),
                            };
                            sum + value * x[k * nrhs + j]
                        })
                    })
                    .collect();
                (b, x)
            }

            fn compare_solutions(a: &[C], other: &[C], x: &[C], n: usize, nrhs: usize) {
                for i in 0..n {
                    for j in 0..nrhs {
                        close(a[i * nrhs + j], other[j * n + i]);
                        close(a[i * nrhs + j], x[i * nrhs + j]);
                    }
                }
            }

            #[test]
            fn complex_lu_and_drivers_match_reference() {
                let (n, nrhs) = (197, 3);
                let mut a: Vec<C> = (0..n * n)
                    .map(|index| {
                        let (i, j) = (index / n, index % n);
                        C::new(
                            if i == j {
                                4.
                            } else {
                                ((i * 7 + j * 3) % 11) as Real / 2000.
                            },
                            ((i * 5 + j * 13) % 17) as Real / 2000.,
                        )
                    })
                    .collect();
                for j in 0..n {
                    a.swap(j, (n - 1) * n + j);
                }
                let mut factors = a.clone();
                let mut other_factors = col_major(&a, n, n);
                let mut pivots = vec![0; n];
                let mut other_pivots = vec![0; n];
                getrf(MatrixMut::new(&mut factors, n, n).unwrap(), &mut pivots).unwrap();
                assert_eq!(C::getrf(n, n, &mut other_factors, &mut other_pivots), 0);
                assert!(pivots
                    .iter()
                    .zip(&other_pivots)
                    .all(|(&r, &f)| r + 1 == f as usize));
                for (value, other) in col_major(&factors, n, n).into_iter().zip(&other_factors) {
                    close(value, *other);
                }

                for (op, trans) in [
                    (Transpose::None, b'N'),
                    (Transpose::Transpose, b'T'),
                    (Transpose::ConjugateTranspose, b'C'),
                ] {
                    let (mut b, x) = rhs(&a, n, nrhs, op);
                    let mut other_b = col_major(&b, n, nrhs);
                    getrs(
                        op,
                        MatrixRef::new(&factors, n, n).unwrap(),
                        &pivots,
                        MatrixMut::new(&mut b, n, nrhs).unwrap(),
                    )
                    .unwrap();
                    assert_eq!(
                        C::getrs(trans, n, nrhs, &other_factors, &other_pivots, &mut other_b),
                        0
                    );
                    compare_solutions(&b, &other_b, &x, n, nrhs);
                }
                let (mut b, x) = rhs(&a, n, nrhs, Transpose::None);
                let mut other_b = col_major(&b, n, nrhs);
                let mut other_a = col_major(&a, n, n);
                gesv(
                    MatrixMut::new(&mut a, n, n).unwrap(),
                    &mut pivots,
                    MatrixMut::new(&mut b, n, nrhs).unwrap(),
                )
                .unwrap();
                assert_eq!(
                    C::gesv(n, nrhs, &mut other_a, &mut other_pivots, &mut other_b),
                    0
                );
                compare_solutions(&b, &other_b, &x, n, nrhs);
            }

            #[test]
            fn hermitian_factors_and_drivers_match_reference() {
                let (n, nrhs) = (77, 3);
                let u: Vec<_> = (0..n)
                    .map(|i| C::new((i % 7) as Real / 31., (i % 11) as Real / 43.))
                    .collect();
                let a: Vec<_> = (0..n * n)
                    .map(|index| {
                        let (i, j) = (index / n, index % n);
                        C::new(if i == j { 4. } else { 0. }, 0.) + u[i] * u[j].conj()
                    })
                    .collect();
                for (triangle, uplo) in [(Triangle::Upper, b'U'), (Triangle::Lower, b'L')] {
                    let (b, x) = rhs(&a, n, nrhs, Transpose::None);
                    let mut selected = a.clone();
                    for i in 0..n {
                        for j in 0..n {
                            if i == j {
                                selected[i * n + j].im = Real::NAN;
                            } else if (triangle == Triangle::Lower && i < j)
                                || (triangle == Triangle::Upper && i > j)
                            {
                                let nan = Real::NAN;
                                selected[i * n + j] = C::new(nan, nan);
                            }
                        }
                    }
                    let mut factors = selected.clone();
                    let mut other_factors = col_major(&selected, n, n);
                    potrf(triangle, MatrixMut::new(&mut factors, n, n).unwrap()).unwrap();
                    assert_eq!(C::potrf(uplo, n, &mut other_factors), 0);
                    for i in 0..n {
                        for j in 0..n {
                            if (triangle == Triangle::Lower && i >= j)
                                || (triangle == Triangle::Upper && i <= j)
                            {
                                close(factors[i * n + j], other_factors[j * n + i]);
                            }
                        }
                    }
                    let mut rust_b = b.clone();
                    let mut other_b = col_major(&b, n, nrhs);
                    potrs(
                        triangle,
                        MatrixRef::new(&factors, n, n).unwrap(),
                        MatrixMut::new(&mut rust_b, n, nrhs).unwrap(),
                    )
                    .unwrap();
                    assert_eq!(C::potrs(uplo, n, nrhs, &other_factors, &mut other_b), 0);
                    compare_solutions(&rust_b, &other_b, &x, n, nrhs);

                    let mut rust_b = b.clone();
                    let mut other_b = col_major(&b, n, nrhs);
                    let mut other_a = col_major(&selected, n, n);
                    posv(
                        triangle,
                        MatrixMut::new(&mut selected, n, n).unwrap(),
                        MatrixMut::new(&mut rust_b, n, nrhs).unwrap(),
                    )
                    .unwrap();
                    assert_eq!(C::posv(uplo, n, nrhs, &mut other_a, &mut other_b), 0);
                    compare_solutions(&rust_b, &other_b, &x, n, nrhs);
                }
            }
        }
    };
}

parity!(single, Complex32, 3e-5);
parity!(double, Complex64, 2e-12);
