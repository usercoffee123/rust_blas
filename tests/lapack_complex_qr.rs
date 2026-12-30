use blas_rust::{
    lapack::{
        complex_qr::{gels, gelsy, geqp3, geqrf, ungqr, unmqr},
        LapackError,
    },
    Complex32, Complex64, MatrixMut, MatrixRef, Side, Transpose,
};

macro_rules! tests {
    ($module:ident, $c:ident, $r:ident, $tol:expr, $rcond:expr) => {
        mod $module {
            use super::*;

            fn close(x: $c, y: $c) {
                let err = (x.re - y.re).hypot(x.im - y.im);
                assert!(
                    err <= $tol * (1. + y.re.hypot(y.im)),
                    "{x:?} != {y:?}, error {err}"
                );
            }

            fn entry(i: usize, j: usize) -> $c {
                $c::new(
                    ((i * 7 + j * 11 + i * j * 3) % 17) as $r / 17. - 0.4
                        + (if i == j { 1. } else { 0. }),
                    ((i * 11 + j * 3 + i * j * 7) % 19) as $r / 23. - 0.6,
                )
            }

            #[test]
            fn factors_reconstruct_and_form_a_unitary_q() {
                let padding = $c::new(17., 42.);
                for (m, n) in [(7, 4), (5, 9), (193, 199)] {
                    let k = m.min(n);
                    let stride = n + 3;
                    for pivoted in [false, true] {
                        let mut a = vec![padding; m * stride];
                        for i in 0..m {
                            for j in 0..n {
                                a[i * stride + j] = entry(i, j);
                            }
                        }
                        let mut p: Vec<_> = (0..n).collect();
                        let mut tau = vec![$c::default(); k];
                        if pivoted {
                            geqp3(
                                MatrixMut::with_stride(&mut a, m, n, stride).unwrap(),
                                &mut tau,
                                &mut p,
                            )
                            .unwrap();
                            let mut sorted = p.clone();
                            sorted.sort_unstable();
                            assert!(sorted.into_iter().eq(0..n));
                        } else {
                            geqrf(
                                MatrixMut::with_stride(&mut a, m, n, stride).unwrap(),
                                &mut tau,
                            )
                            .unwrap();
                        }
                        let mut q = vec![padding; m * (k + 1)];
                        for i in 0..m {
                            q[i * (k + 1)..i * (k + 1) + k]
                                .copy_from_slice(&a[i * stride..i * stride + k]);
                        }
                        ungqr(MatrixMut::with_stride(&mut q, m, k, k + 1).unwrap(), &tau).unwrap();
                        for i in 0..m {
                            for j in 0..n {
                                let sum = (0..k.min(j + 1)).fold($c::default(), |s, l| {
                                    s + q[i * (k + 1) + l] * a[l * stride + j]
                                });
                                close(sum, entry(i, p[j]));
                            }
                            assert!(a[i * stride + n..(i + 1) * stride]
                                .iter()
                                .all(|&x| x == padding));
                            assert_eq!(q[i * (k + 1) + k], padding);
                        }
                        for i in 0..k {
                            assert_eq!(a[i * stride + i].im, 0.);
                            for j in 0..k {
                                let sum = (0..m).fold($c::default(), |s, l| {
                                    s + q[l * (k + 1) + i].conj() * q[l * (k + 1) + j]
                                });
                                close(sum, $c::new(if i == j { 1. } else { 0. }, 0.));
                            }
                        }
                    }
                }
            }

            #[test]
            fn reflector_reconstructs_a_column_at_extreme_scales() {
                let input = [
                    $c::new(0.5, 0.25),
                    $c::new(-0.75, 0.5),
                    $c::new(0.25, -0.125),
                    $c::new(-0.125, 0.375),
                    $c::new(0.125, 0.25),
                ];
                for scale in [$r::MIN_POSITIVE / 8., 1., $r::MAX / 2.] {
                    let mut a = input.map(|z| $c::new(z.re * scale, z.im * scale));
                    let m = a.len();
                    let mut tau = [$c::default(); 1];
                    geqrf(MatrixMut::new(&mut a, m, 1).unwrap(), &mut tau).unwrap();
                    let r = $c::new(a[0].re / scale, a[0].im / scale);
                    ungqr(MatrixMut::new(&mut a, m, 1).unwrap(), &tau).unwrap();
                    for (q, expected) in a.into_iter().zip(input) {
                        close(q * r, expected);
                    }
                }
            }

            #[test]
            fn applies_q_on_both_sides_in_all_orientations() {
                check_orientations(5, 3);
                check_orientations(67, 65);
                check_orientations(67, 1);
                check_orientations(131, 7);
                check_orientations(131, 16);
            }

            fn check_orientations(m: usize, width: usize) {
                let k = if m >= 64 && width < 32 { 17 } else { 3 };
                let mut a: Vec<_> = (0..m * k).map(|i| entry(i / k, i % k)).collect();
                let mut tau = vec![$c::default(); k];
                geqrf(MatrixMut::new(&mut a, m, k).unwrap(), &mut tau).unwrap();
                let factors = MatrixRef::new(&a, m, k).unwrap();
                let mut q = vec![$c::default(); m * m];
                for i in 0..m {
                    q[i * m..i * m + k].copy_from_slice(factors.row(i));
                }
                ungqr(MatrixMut::new(&mut q, m, m).unwrap(), &tau).unwrap();
                let mut identity = vec![$c::default(); m * m];
                for i in 0..m {
                    identity[i * m + i] = $c::new(1., 0.);
                }
                unmqr(
                    Side::Left,
                    Transpose::None,
                    factors,
                    &tau,
                    MatrixMut::new(&mut identity, m, m).unwrap(),
                )
                .unwrap();
                for (&x, &y) in q.iter().zip(&identity) {
                    close(x, y);
                }
                let pad = $c::new(88., 6.);
                for side in [Side::Left, Side::Right] {
                    let (rows, cols) = if side == Side::Left {
                        (m, width)
                    } else {
                        (width, m)
                    };
                    let stride = cols + 1;
                    for op in [
                        Transpose::None,
                        Transpose::Transpose,
                        Transpose::ConjugateTranspose,
                    ] {
                        let mut c = vec![pad; rows * stride];
                        for i in 0..rows {
                            for j in 0..cols {
                                c[i * stride + j] = entry(i, j);
                            }
                        }
                        let q_entry = |i: usize, j: usize| match op {
                            Transpose::None => q[i * m + j],
                            Transpose::Transpose => q[j * m + i],
                            Transpose::ConjugateTranspose => q[j * m + i].conj(),
                        };
                        unmqr(
                            side,
                            op,
                            factors,
                            &tau,
                            MatrixMut::with_stride(&mut c, rows, cols, stride).unwrap(),
                        )
                        .unwrap();
                        for i in 0..rows {
                            for j in 0..cols {
                                let expected = (0..m).fold($c::default(), |s, l| {
                                    s + if side == Side::Left {
                                        q_entry(i, l) * entry(l, j)
                                    } else {
                                        entry(i, l) * q_entry(l, j)
                                    }
                                });
                                close(c[i * stride + j], expected);
                            }
                            assert_eq!(c[i * stride + cols], pad);
                        }
                    }
                }
            }

            #[test]
            fn full_rank_solves_match_constructed_minimum_norm_solutions() {
                let nrhs = 3;
                for (m, n) in [(9, 5), (5, 9), (4, 4)] {
                    let order = m.max(n);
                    for op in [
                        Transpose::None,
                        Transpose::Transpose,
                        Transpose::ConjugateTranspose,
                    ] {
                        let (rows, cols) = if op == Transpose::None {
                            (m, n)
                        } else {
                            (n, m)
                        };
                        let a_value = |i, j| match op {
                            Transpose::None => entry(i, j),
                            Transpose::Transpose => entry(j, i),
                            Transpose::ConjugateTranspose => entry(j, i).conj(),
                        };
                        let expected = |i, j| {
                            if rows >= cols {
                                entry(i, j)
                            } else {
                                (0..rows).fold($c::default(), |s, k| {
                                    s + a_value(k, i).conj() * entry(k, j)
                                })
                            }
                        };
                        let mut a: Vec<_> = (0..m * n).map(|i| entry(i / n, i % n)).collect();
                        let mut b = vec![$c::new($r::NAN, $r::NAN); order * nrhs];
                        for i in 0..rows {
                            for j in 0..nrhs {
                                b[i * nrhs + j] = (0..cols)
                                    .fold($c::default(), |s, l| s + a_value(i, l) * expected(l, j));
                            }
                        }
                        gels(
                            op,
                            MatrixMut::new(&mut a, m, n).unwrap(),
                            MatrixMut::new(&mut b, order, nrhs).unwrap(),
                        )
                        .unwrap();
                        for i in 0..cols {
                            for j in 0..nrhs {
                                close(b[i * nrhs + j], expected(i, j));
                            }
                        }
                        for i in cols..rows {
                            for j in 0..nrhs {
                                close(b[i * nrhs + j], $c::default());
                            }
                        }
                    }
                }
            }

            #[test]
            fn rank_revealing_solve_preserves_minimum_norm_across_shapes() {
                let nrhs = 2;
                for (m, n) in [(7, 4), (4, 7), (4, 4)] {
                    let rank = 2;
                    let order = m.max(n);
                    let a_value = |i, j| {
                        let scale = $c::new(1. + (j / rank) as $r, j as $r / 7. - 0.2);
                        scale * entry(i, j % rank)
                    };
                    let x = |i, j| {
                        (0..m).fold($c::default(), |s, k| s + a_value(k, i).conj() * entry(k, j))
                    };
                    let mut a: Vec<_> = (0..m * n).map(|i| a_value(i / n, i % n)).collect();
                    let mut b = vec![$c::default(); order * nrhs];
                    for i in 0..m {
                        for j in 0..nrhs {
                            b[i * nrhs + j] =
                                (0..n).fold($c::default(), |s, l| s + a_value(i, l) * x(l, j));
                        }
                    }
                    let mut permutation = vec![0; n];
                    let actual_rank = gelsy(
                        MatrixMut::new(&mut a, m, n).unwrap(),
                        MatrixMut::new(&mut b, order, nrhs).unwrap(),
                        &mut permutation,
                        $rcond,
                    )
                    .unwrap();
                    assert_eq!(actual_rank, rank);
                    for i in 0..n {
                        for j in 0..nrhs {
                            close(b[i * nrhs + j], x(i, j));
                        }
                    }
                }
            }
        }
    };
}

tests!(single, Complex32, f32, 3e-4, 1e-5);
tests!(double, Complex64, f64, 3e-11, 1e-11);

#[test]
fn rank_errors_and_invalid_buffers_preserve_rhs() {
    let mut a = [
        Complex64::new(1., 0.),
        Complex64::default(),
        Complex64::default(),
        Complex64::default(),
    ];
    let mut b = [Complex64::new(2., 3.); 2];
    let rhs = b;
    assert_eq!(
        gels(
            Transpose::None,
            MatrixMut::new(&mut a, 2, 2).unwrap(),
            MatrixMut::new(&mut b, 2, 1).unwrap()
        ),
        Err(LapackError::RankDeficient { index: 1 })
    );
    assert_eq!(b, rhs);
    assert_eq!(
        gelsy(
            MatrixMut::new(&mut a, 2, 2).unwrap(),
            MatrixMut::new(&mut b, 2, 1).unwrap(),
            &mut [0, 0],
            f64::NAN
        ),
        Err(LapackError::InvalidRcond)
    );
    assert_eq!(b, rhs);
}

#[cfg(feature = "reference-lapack")]
#[path = "support/reference_complex_qr.rs"]
mod reference;

#[cfg(feature = "reference-lapack")]
mod differential {
    use super::*;
    use reference::{Buffers, Call, ReferenceComplexQr, Routine};

    macro_rules! parity {
        ($module:ident, $c:ident, $r:ident, $tol:expr, $rcond:expr) => {
            mod $module {
                use super::*;

                fn col_major(a: &[$c], rows: usize, cols: usize) -> Vec<$c> {
                    (0..rows * cols)
                        .map(|i| a[i % rows * cols + i / rows])
                        .collect()
                }

                fn compare(a: &[$c], b: &[$c], rows: usize, cols: usize, stride: usize) {
                    for i in 0..rows {
                        for j in 0..cols {
                            let x = a[i * cols + j];
                            let y = b[j * stride + i];
                            assert!(
                                (x.re - y.re).hypot(x.im - y.im) <= $tol * (1. + y.re.hypot(y.im)),
                                "Rust {x:?} != reference {y:?} at ({i},{j})"
                            );
                        }
                    }
                }

                fn fixture(i: usize, j: usize) -> $c {
                    $c::new(
                        (if i == j { 3. } else { 0. })
                            + ((i * 11 + j * 13 + i * j * 5) % 17) as $r / 61.,
                        ((i * 7 + j * 11 + i * j * 3) % 13) as $r / 47. - 0.3,
                    )
                }

                fn buffers(a: Vec<$c>, n: usize, k: usize, b: Vec<$c>) -> Buffers<$c> {
                    Buffers {
                        a,
                        tau: vec![$c::default(); k],
                        b,
                        pivots: vec![0; n],
                        work: vec![$c::default(); 16384],
                        real_work: vec![0.; 2 * n],
                    }
                }

                #[test]
                fn factor_form_and_application_match() {
                    let (m, n) = (17, 11);
                    let a: Vec<_> = (0..m * n)
                        .map(|i| fixture(i / n, i % n) * $c::new((i % n + 1) as $r, 0.))
                        .collect();
                    for pivot in [false, true] {
                        let mut rust = a.clone();
                        let mut tau = vec![$c::default(); n];
                        let mut oracle = buffers(col_major(&a, m, n), n, n, Vec::new());
                        if pivot {
                            let mut pivots = vec![0; n];
                            geqp3(
                                MatrixMut::new(&mut rust, m, n).unwrap(),
                                &mut tau,
                                &mut pivots,
                            )
                            .unwrap();
                            assert_eq!(
                                $c::reference_qr(
                                    Call {
                                        routine: Routine::Pivot,
                                        m,
                                        n,
                                        k: n
                                    },
                                    $rcond,
                                    &mut oracle
                                )
                                .0,
                                0
                            );
                            assert!(pivots
                                .iter()
                                .zip(&oracle.pivots)
                                .all(|(&j, &r)| j + 1 == r as usize));
                        } else {
                            geqrf(MatrixMut::new(&mut rust, m, n).unwrap(), &mut tau).unwrap();
                            assert_eq!(
                                $c::reference_qr(
                                    Call {
                                        routine: Routine::Factor,
                                        m,
                                        n,
                                        k: n
                                    },
                                    $rcond,
                                    &mut oracle
                                )
                                .0,
                                0
                            );
                        }
                        compare(&rust, &oracle.a, m, n, m);
                        let right_hand = |p: usize, q: usize| {
                            (0..p * q)
                                .map(|i| fixture(i / q, i % q))
                                .collect::<Vec<_>>()
                        };
                        for (right, rows, cols) in [(false, m, 3), (true, 3, m)] {
                            for (adjoint, op) in [
                                (false, Transpose::None),
                                (true, Transpose::ConjugateTranspose),
                            ] {
                                let mut x = right_hand(rows, cols);
                                oracle.b = col_major(&x, rows, cols);
                                unmqr(
                                    if right { Side::Right } else { Side::Left },
                                    op,
                                    MatrixRef::new(&rust, m, n).unwrap(),
                                    &tau,
                                    MatrixMut::new(&mut x, rows, cols).unwrap(),
                                )
                                .unwrap();
                                assert_eq!(
                                    $c::reference_qr(
                                        Call {
                                            routine: Routine::Apply { right, adjoint },
                                            m: rows,
                                            n: cols,
                                            k: n
                                        },
                                        $rcond,
                                        &mut oracle
                                    )
                                    .0,
                                    0
                                );
                                compare(&x, &oracle.b, rows, cols, rows);
                            }
                        }
                        ungqr(MatrixMut::new(&mut rust, m, n).unwrap(), &tau).unwrap();
                        assert_eq!(
                            $c::reference_qr(
                                Call {
                                    routine: Routine::Form,
                                    m,
                                    n,
                                    k: n
                                },
                                $rcond,
                                &mut oracle
                            )
                            .0,
                            0
                        );
                        compare(&rust, &oracle.a, m, n, m);
                    }
                }

                #[test]
                fn least_squares_and_rank_match() {
                    let rhs = 3;
                    for (m, n) in [(17, 9), (9, 17)] {
                        let order = m.max(n);
                        for deficient in [false, true] {
                            let rank = if deficient { 4 } else { m.min(n) };
                            let a: Vec<_> = (0..m * n)
                                .map(|i| {
                                    fixture(i / n, (i % n) % rank)
                                        * $c::new(
                                            (1 + (i % n) / rank) as $r,
                                            ((i % n) / rank) as $r / 7.,
                                        )
                                })
                                .collect();
                            for (adjoint, op) in [
                                (false, Transpose::None),
                                (true, Transpose::ConjugateTranspose),
                            ] {
                                if deficient && adjoint {
                                    continue;
                                }
                                let mut rust = a.clone();
                                let mut b: Vec<_> = (0..order * rhs)
                                    .map(|i| fixture(i / rhs, i % rhs))
                                    .collect();
                                let mut oracle = buffers(
                                    col_major(&a, m, n),
                                    n,
                                    m.min(n),
                                    col_major(&b, order, rhs),
                                );
                                if deficient {
                                    let got = gelsy(
                                        MatrixMut::new(&mut rust, m, n).unwrap(),
                                        MatrixMut::new(&mut b, order, rhs).unwrap(),
                                        &mut vec![0; n],
                                        $rcond,
                                    )
                                    .unwrap();
                                    let (info, expected) = $c::reference_qr(
                                        Call {
                                            routine: Routine::Rank,
                                            m,
                                            n,
                                            k: rhs,
                                        },
                                        $rcond,
                                        &mut oracle,
                                    );
                                    assert_eq!((info, got, expected), (0, rank, rank));
                                } else {
                                    gels(
                                        op,
                                        MatrixMut::new(&mut rust, m, n).unwrap(),
                                        MatrixMut::new(&mut b, order, rhs).unwrap(),
                                    )
                                    .unwrap();
                                    assert_eq!(
                                        $c::reference_qr(
                                            Call {
                                                routine: Routine::Solve { adjoint },
                                                m,
                                                n,
                                                k: rhs
                                            },
                                            $rcond,
                                            &mut oracle
                                        )
                                        .0,
                                        0
                                    );
                                }
                                compare(&b, &oracle.b, if adjoint { m } else { n }, rhs, order);
                            }
                        }
                    }
                }
            }
        };
    }

    parity!(single, Complex32, f32, 5e-5, 1e-5);
    parity!(double, Complex64, f64, 4e-12, 1e-11);
}
