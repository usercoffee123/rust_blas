#![cfg(feature = "reference-lapack")]

use blas_rust::{
    lapack::{gels, geqrf, orgqr, ormqr},
    MatrixMut, MatrixRef, Side, Transpose,
};

#[path = "support/reference_qr.rs"]
mod oracle;
use oracle::{ReferenceQr, Routine};

macro_rules! checks {
    ($module:ident, $scalar:ty, $tol:expr) => {
        mod $module {
            use super::*;
            type T = $scalar;

            fn input(m: usize, n: usize) -> Vec<T> {
                (0..m * n)
                    .map(|p| {
                        let (i, j) = (p / n, p % n);
                        (if i == j { 5. } else { 0. })
                            + (((i * 7 + j * 19 + i * j * 3) % 23) as T - 11.) / 23.
                    })
                    .collect()
            }

            fn reorder(a: &[T], m: usize, n: usize) -> Vec<T> {
                (0..m * n).map(|p| a[(p % m) * n + p / m]).collect()
            }

            fn compare(row: &[T], col: &[T], m: usize, n: usize) {
                for i in 0..m {
                    for j in 0..n {
                        let (x, y) = (row[i * n + j], col[j * m + i]);
                        assert!(
                            (x - y).abs() <= $tol * (1. + y.abs()),
                            "({i},{j}) = {x} vs {y} for {m}×{n}"
                        );
                    }
                }
            }

            #[test]
            fn qr_and_q_formation_match() {
                for (m, n) in [(7, 4), (4, 7), (213, 197), (197, 213)] {
                    let k = m.min(n);
                    let mut a = input(m, n);
                    let mut reference = reorder(&a, m, n);
                    let mut tau = vec![0.; k];
                    let mut ref_tau = tau.clone();
                    let mut work = vec![0.; 128 * n + 8192];
                    geqrf(MatrixMut::new(&mut a, m, n).unwrap(), &mut tau).unwrap();
                    assert_eq!(
                        T::reference_qr(
                            Routine::Factor,
                            m,
                            n,
                            k,
                            &mut reference,
                            &mut ref_tau,
                            &mut [],
                            &mut work
                        ),
                        0
                    );
                    compare(&a, &reference, m, n);
                    let mut q = vec![0.; m * m];
                    for i in 0..m {
                        q[i * m..i * m + k].copy_from_slice(&a[i * n..i * n + k]);
                    }
                    let mut ref_q = vec![0.; m * m];
                    ref_q[..m * k].copy_from_slice(&reference[..m * k]);
                    orgqr(MatrixMut::new(&mut q, m, m).unwrap(), &tau).unwrap();
                    assert_eq!(
                        T::reference_qr(
                            Routine::Form,
                            m,
                            m,
                            k,
                            &mut ref_q,
                            &mut ref_tau,
                            &mut [],
                            &mut work
                        ),
                        0
                    );
                    compare(&q, &ref_q, m, m);

                    for (side, rows, cols) in [(Side::Left, m, 71), (Side::Right, 73, m)] {
                        for transpose in [false, true] {
                            let mut c = input(rows, cols);
                            let mut ref_c = reorder(&c, rows, cols);
                            let op = if transpose {
                                Transpose::Transpose
                            } else {
                                Transpose::None
                            };
                            ormqr(
                                side,
                                op,
                                MatrixRef::new(&a, m, n).unwrap(),
                                &tau,
                                MatrixMut::new(&mut c, rows, cols).unwrap(),
                            )
                            .unwrap();
                            assert_eq!(
                                T::reference_qr(
                                    Routine::Apply {
                                        right: side == Side::Right,
                                        transpose
                                    },
                                    rows,
                                    cols,
                                    k,
                                    &mut reference,
                                    &mut ref_tau,
                                    &mut ref_c,
                                    &mut work
                                ),
                                0
                            );
                            compare(&c, &ref_c, rows, cols);
                        }
                    }
                }
            }

            #[test]
            fn least_squares_matches_all_four_reference_paths() {
                for (m, n) in [(9, 5), (5, 9), (211, 195), (195, 211)] {
                    for transpose in [false, true] {
                        let nrhs = 3;
                        let order = m.max(n);
                        let mut a = input(m, n);
                        let mut reference = reorder(&a, m, n);
                        let mut b = input(order, nrhs);
                        let mut ref_b = reorder(&b, order, nrhs);
                        let mut work = vec![0.; 128 * order];
                        let op = if transpose {
                            Transpose::Transpose
                        } else {
                            Transpose::None
                        };
                        gels(
                            op,
                            MatrixMut::new(&mut a, m, n).unwrap(),
                            MatrixMut::new(&mut b, order, nrhs).unwrap(),
                        )
                        .unwrap();
                        assert_eq!(
                            T::reference_qr(
                                Routine::Solve { transpose },
                                m,
                                n,
                                nrhs,
                                &mut reference,
                                &mut [],
                                &mut ref_b,
                                &mut work
                            ),
                            0
                        );
                        compare(&b, &ref_b, order, nrhs);
                    }
                }
            }
        }
    };
}

checks!(single, f32, 4e-4);
checks!(double, f64, 8e-12);
