#![cfg(feature = "reference-lapack")]

use blas_rust::{
    lapack::{gelsy, geqp3},
    MatrixMut,
};

#[path = "support/reference_rank.rs"]
mod oracle;
use oracle::ReferenceRank;

macro_rules! parity {
    ($module:ident, $ty:ty, $tol:expr, $rcond:expr) => {
        mod $module {
            use super::*;
            type T = $ty;

            fn transpose(a: &[T], m: usize, n: usize) -> Vec<T> {
                (0..m * n).map(|p| a[(p % m) * n + p / m]).collect()
            }

            fn close(x: T, y: T) {
                assert!((x - y).abs() <= $tol * (1. + y.abs()), "{x} != {y}");
            }

            #[test]
            fn column_pivots_and_compact_factors_match() {
                for (m, n) in [(26, 13), (13, 26), (193, 162)] {
                    let k = m.min(n);
                    let mut a: Vec<T> = (0..m * n)
                        .map(|index| {
                            let (i, j) = (index / n, index % n);
                            let scale = n - j;
                            (if i == j % m { 4. * scale as T } else { 0. })
                                + ((7 * i + 13 * j + 5 * i * j) % 23) as T * 0.0005
                        })
                        .collect();
                    let mut reference = transpose(&a, m, n);
                    let mut tau = vec![0.; k];
                    let mut other_tau = tau.clone();
                    let mut pivots = vec![0; n];
                    let mut other_pivots = vec![0; n];
                    let mut work = vec![0.; 256 * n];
                    geqp3(MatrixMut::new(&mut a, m, n).unwrap(), &mut tau, &mut pivots).unwrap();
                    assert_eq!(
                        T::reference_rank(
                            m,
                            n,
                            0,
                            &mut reference,
                            &mut other_pivots,
                            &mut other_tau,
                            &mut [],
                            None,
                            &mut work
                        )
                        .0,
                        0
                    );
                    // Some trailing columns in the wide case are almost tied.
                    // Compare the unambiguous leading pivots, and compare
                    // matched storage where the entire permutation agrees.
                    assert_eq!(pivots[0] + 1, other_pivots[0] as usize);
                    if m >= n {
                        assert!(pivots
                            .iter()
                            .zip(&other_pivots)
                            .all(|(&r, &f)| r + 1 == f as usize));
                        for (x, y) in tau.into_iter().zip(other_tau) {
                            close(x, y);
                        }
                        for (x, y) in transpose(&a, m, n).into_iter().zip(reference) {
                            close(x, y);
                        }
                    }
                }
            }

            #[test]
            fn min_norm_solution_and_rank_match() {
                for (m, n, expected_rank) in [
                    (15, 8, 4),
                    (8, 15, 4),
                    (25, 10, 10),
                    (10, 25, 10),
                    (11, 12, 0),
                ] {
                    let order = m.max(n);
                    let nrhs = 3;
                    let mut a: Vec<T> = (0..m * n)
                        .map(|index| {
                            if expected_rank == 0 {
                                return 0.;
                            }
                            let (i, j) = (index / n, index % n);
                            let basis = j % expected_rank;
                            let scale = (1 + j / expected_rank) as T;
                            scale
                                * ((if i == basis { 4. } else { 0. })
                                    + ((i * 7 + basis * 13 + i * basis * 3) % 23) as T / 23.)
                        })
                        .collect();
                    let mut reference = transpose(&a, m, n);
                    let mut b: Vec<T> =
                        (0..order * nrhs).map(|i| (i * 7 % 23) as T / 23.).collect();
                    let mut reference_b = transpose(&b, order, nrhs);
                    let mut pivots = vec![0; n];
                    let mut other_pivots = vec![0; n];
                    let mut work = vec![0.; 256 * order];
                    let rank = gelsy(
                        MatrixMut::new(&mut a, m, n).unwrap(),
                        MatrixMut::new(&mut b, order, nrhs).unwrap(),
                        &mut pivots,
                        $rcond,
                    )
                    .unwrap();
                    let (info, other_rank) = T::reference_rank(
                        m,
                        n,
                        nrhs,
                        &mut reference,
                        &mut other_pivots,
                        &mut [],
                        &mut reference_b,
                        Some($rcond),
                        &mut work,
                    );
                    assert_eq!((info, rank, other_rank), (0, expected_rank, expected_rank));
                    for i in 0..n {
                        for j in 0..nrhs {
                            close(b[i * nrhs + j], reference_b[j * order + i]);
                        }
                    }
                }
            }
        }
    };
}

parity!(single, f32, 4e-4, 1e-5);
parity!(double, f64, 9e-10, 1e-11);
