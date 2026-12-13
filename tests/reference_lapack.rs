#![cfg(feature = "reference-lapack")]

#[path = "support/reference_lapack.rs"]
mod reference_lapack;

use blas_rust::{lapack, MatrixMut, MatrixRef, Transpose, Triangle};
use reference_lapack::ReferenceLapack;

fn column_major<T: Copy>(row_major: &[T], rows: usize, cols: usize) -> Vec<T> {
    (0..cols)
        .flat_map(|col| (0..rows).map(move |row| row_major[row * cols + col]))
        .collect()
}

macro_rules! parity_tests {
    ($module:ident, $ty:ty, $tol:expr) => {
        mod $module {
            use super::*;

            type Float = $ty;

            fn difference(a: Float, b: Float) {
                let tolerance = $tol * a.abs().max(b.abs()).max(1.);
                assert!((a - b).abs() <= tolerance, "{a} != {b}, tol={tolerance}");
            }

            // A cyclic permutation forces pivoting. The diagonal before the
            // permutation is dominant, so pivot comparisons are unambiguous.
            fn general_matrix(m: usize, n: usize) -> Vec<Float> {
                (0..m)
                    .flat_map(|i| {
                        (0..n).map(move |j| {
                            let row = (i + 1) % m;
                            if row == j {
                                4. + (row % 5) as Float * 0.25
                            } else {
                                (((3 * row + 7 * j) % 11) as Float - 5.) / (4 * n) as Float
                            }
                        })
                    })
                    .collect()
            }

            fn triangular_matrix(n: usize) -> Vec<Float> {
                (0..n)
                    .flat_map(|i| {
                        (0..n).map(move |j| {
                            if i == j {
                                2. + (i % 5) as Float * 0.25
                            } else if i > j {
                                (((i + 7 * j) % 11) as Float - 5.) / (4 * n) as Float
                            } else {
                                0.
                            }
                        })
                    })
                    .collect()
            }

            fn known_solution(n: usize, nrhs: usize) -> Vec<Float> {
                (0..n * nrhs)
                    .map(|i| ((i * 7 % 11) as Float - 5.) * 0.25)
                    .collect()
            }

            fn multiply_rhs(
                a: &[Float],
                x: &[Float],
                n: usize,
                nrhs: usize,
                transposed: bool,
            ) -> Vec<Float> {
                (0..n)
                    .flat_map(|i| {
                        (0..nrhs).map(move |j| {
                            (0..n)
                                .map(|k| {
                                    let index = if transposed { k * n + i } else { i * n + k };
                                    a[index] * x[k * nrhs + j]
                                })
                                .sum()
                        })
                    })
                    .collect()
            }

            fn compare_solution(
                actual: &[Float],
                reference: &[Float],
                expected: &[Float],
                n: usize,
                nrhs: usize,
            ) {
                for i in 0..n {
                    for j in 0..nrhs {
                        difference(actual[i * nrhs + j], expected[i * nrhs + j]);
                        difference(actual[i * nrhs + j], reference[j * n + i]);
                    }
                }
            }

            #[test]
            fn getrf_factors_tall_wide_and_blocked_matrices() {
                for (m, n) in [(9, 5), (5, 9), (73, 69), (69, 73), (221, 193), (193, 221)] {
                    let a = general_matrix(m, n);
                    let mut reference = column_major(&a, m, n);
                    let mut reference_pivots = vec![0; m.min(n)];
                    let mut actual = a;
                    let mut pivots = vec![0; m.min(n)];
                    assert_eq!(Float::getrf(m, n, &mut reference, &mut reference_pivots), 0);
                    lapack::getrf(MatrixMut::new(&mut actual, m, n).unwrap(), &mut pivots).unwrap();
                    for (p, q) in pivots.into_iter().zip(reference_pivots) {
                        assert_eq!(p + 1, q as usize);
                    }
                    for i in 0..m {
                        for j in 0..n {
                            difference(actual[i * n + j], reference[j * m + i]);
                        }
                    }
                }
            }

            #[test]
            fn getrs_and_gesv_solve_multiple_rhs() {
                let (n, nrhs) = (71, 3);
                let a = general_matrix(n, n);
                let x = known_solution(n, nrhs);
                let mut rust_lu = a.clone();
                let mut reference_lu = column_major(&a, n, n);
                let mut rust_pivots = vec![0; n];
                let mut reference_pivots = vec![0; n];
                lapack::getrf(
                    MatrixMut::new(&mut rust_lu, n, n).unwrap(),
                    &mut rust_pivots,
                )
                .unwrap();
                assert_eq!(
                    Float::getrf(n, n, &mut reference_lu, &mut reference_pivots),
                    0
                );
                for (op, reference_op) in [
                    (Transpose::None, b'N'),
                    (Transpose::Transpose, b'T'),
                    (Transpose::ConjugateTranspose, b'C'),
                ] {
                    let mut b = multiply_rhs(&a, &x, n, nrhs, op != Transpose::None);
                    let mut reference_b = column_major(&b, n, nrhs);
                    lapack::getrs(
                        op,
                        MatrixRef::new(&rust_lu, n, n).unwrap(),
                        &rust_pivots,
                        MatrixMut::new(&mut b, n, nrhs).unwrap(),
                    )
                    .unwrap();
                    assert_eq!(
                        Float::getrs(
                            reference_op,
                            n,
                            nrhs,
                            &reference_lu,
                            &reference_pivots,
                            &mut reference_b
                        ),
                        0
                    );
                    compare_solution(&b, &reference_b, &x, n, nrhs);
                }

                let mut b = multiply_rhs(&a, &x, n, nrhs, false);
                let mut reference_b = column_major(&b, n, nrhs);
                let mut reference_a = column_major(&a, n, n);
                let mut rust_a = a;
                lapack::gesv(
                    MatrixMut::new(&mut rust_a, n, n).unwrap(),
                    &mut rust_pivots,
                    MatrixMut::new(&mut b, n, nrhs).unwrap(),
                )
                .unwrap();
                assert_eq!(
                    Float::gesv(
                        n,
                        nrhs,
                        &mut reference_a,
                        &mut reference_pivots,
                        &mut reference_b
                    ),
                    0
                );
                compare_solution(&b, &reference_b, &x, n, nrhs);
            }

            #[test]
            fn potrf_potrs_and_posv_match_for_both_triangles() {
                let (n, nrhs) = (71, 3);
                let l = triangular_matrix(n);
                let a: Vec<Float> = (0..n * n)
                    .map(|index| {
                        let (i, j) = (index / n, index % n);
                        (0..=i.min(j)).map(|k| l[i * n + k] * l[j * n + k]).sum()
                    })
                    .collect();
                let x = known_solution(n, nrhs);
                let b = multiply_rhs(&a, &x, n, nrhs, false);
                for (uplo, ref_uplo) in [(Triangle::Lower, b'L'), (Triangle::Upper, b'U')] {
                    let lower = uplo == Triangle::Lower;
                    let stored = |i, j| if lower { i >= j } else { i <= j };
                    let triangle: Vec<_> = (0..n * n)
                        .map(|index| {
                            if stored(index / n, index % n) {
                                a[index]
                            } else {
                                Float::NAN
                            }
                        })
                        .collect();
                    let mut rust_factor = triangle.clone();
                    let mut reference_factor = column_major(&triangle, n, n);
                    lapack::potrf(uplo, MatrixMut::new(&mut rust_factor, n, n).unwrap()).unwrap();
                    assert_eq!(Float::potrf(ref_uplo, n, &mut reference_factor), 0);
                    for i in 0..n {
                        for j in 0..n {
                            let v = rust_factor[i * n + j];
                            if stored(i, j) {
                                difference(v, reference_factor[j * n + i]);
                                difference(v, if lower { l[i * n + j] } else { l[j * n + i] });
                            } else {
                                assert!(v.is_nan());
                            }
                        }
                    }

                    let mut rust_b = b.clone();
                    let mut ref_b = column_major(&b, n, nrhs);
                    lapack::potrs(
                        uplo,
                        MatrixRef::new(&rust_factor, n, n).unwrap(),
                        MatrixMut::new(&mut rust_b, n, nrhs).unwrap(),
                    )
                    .unwrap();
                    assert_eq!(
                        Float::potrs(ref_uplo, n, nrhs, &reference_factor, &mut ref_b),
                        0
                    );
                    compare_solution(&rust_b, &ref_b, &x, n, nrhs);

                    rust_b.copy_from_slice(&b);
                    ref_b = column_major(&b, n, nrhs);
                    rust_factor = triangle;
                    reference_factor = column_major(&rust_factor, n, n);
                    lapack::posv(
                        uplo,
                        MatrixMut::new(&mut rust_factor, n, n).unwrap(),
                        MatrixMut::new(&mut rust_b, n, nrhs).unwrap(),
                    )
                    .unwrap();
                    assert_eq!(
                        Float::posv(ref_uplo, n, nrhs, &mut reference_factor, &mut ref_b),
                        0
                    );
                    compare_solution(&rust_b, &ref_b, &x, n, nrhs);
                }
            }

            #[test]
            fn failed_drivers_match_reference_info_and_preserve_rhs() {
                let mut a: [Float; 4] = [1., 2., 2., 4.];
                let mut ref_a = a;
                let mut b: [Float; 2] = [1., 3.];
                let mut ref_b = b;
                let info = Float::gesv(2, 1, &mut ref_a, &mut [0; 2], &mut ref_b);
                assert_eq!(info, 2);
                assert_eq!(
                    lapack::gesv(
                        MatrixMut::new(&mut a, 2, 2).unwrap(),
                        &mut [0; 2],
                        MatrixMut::new(&mut b, 2, 1).unwrap(),
                    ),
                    Err(lapack::LapackError::Singular {
                        index: info as usize - 1
                    }),
                );
                assert_eq!(b, [1., 3.]);
                assert_eq!(b, ref_b);

                let mut a: [Float; 4] = [4., 2., 2., 0.];
                let mut ref_a = a;
                let info = Float::posv(b'L', 2, 1, &mut ref_a, &mut ref_b);
                assert_eq!(info, 2);
                assert_eq!(
                    lapack::posv(
                        Triangle::Lower,
                        MatrixMut::new(&mut a, 2, 2).unwrap(),
                        MatrixMut::new(&mut b, 2, 1).unwrap(),
                    ),
                    Err(lapack::LapackError::NotPositiveDefinite {
                        index: info as usize - 1
                    }),
                );
                assert_eq!(b, [1., 3.]);
                assert_eq!(b, ref_b);
            }
        }
    };
}

parity_tests!(single, f32, 2e-5);
parity_tests!(double, f64, 2e-12);
