use blas_rust::lapack::{gesv, getrf, getrs, posv, potrf, potrs, LapackError};
use blas_rust::{MatrixMut, MatrixRef, Transpose, Triangle};

const PAD: f64 = -91.;
const TOL: f64 = 2e-12;

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= TOL * expected.abs().max(1.),
        "expected {expected}, got {actual}"
    );
}

fn assert_padding(data: &[f64], cols: usize, stride: usize) {
    for row in data.chunks_exact(stride) {
        assert!(row[cols..].iter().all(|&value| value == PAD));
    }
}

fn rectangular_lu(rows: usize, cols: usize) {
    let stride = cols + 3;
    let mut original = vec![PAD; rows * stride];
    for i in 0..rows {
        for j in 0..cols {
            let large = if (i + 19) % rows == j { 8. } else { 0. };
            original[i * stride + j] = large + ((7 * i + 5 * j) % 17) as f64 / 100. - 0.08;
        }
    }
    let mut factors = original.clone();
    let depth = rows.min(cols);
    let mut pivots = vec![usize::MAX; depth];
    getrf(
        MatrixMut::with_stride(&mut factors, rows, cols, stride).unwrap(),
        &mut pivots,
    )
    .unwrap();
    assert!(pivots.iter().enumerate().any(|(i, &pivot)| i != pivot));

    // The sequence of row swaps recorded by GETRF gives P*A = L*U.
    for (i, &pivot) in pivots.iter().enumerate() {
        assert!((i..rows).contains(&pivot));
        for j in 0..cols {
            original.swap(i * stride + j, pivot * stride + j);
        }
    }
    for i in 0..rows {
        for j in 0..cols {
            let mut product = 0.;
            for k in 0..depth {
                let lower = match i.cmp(&k) {
                    std::cmp::Ordering::Less => 0.,
                    std::cmp::Ordering::Equal => 1.,
                    std::cmp::Ordering::Greater => factors[i * stride + k],
                };
                if k <= j {
                    product += lower * factors[k * stride + j];
                }
            }
            close(product, original[i * stride + j]);
        }
    }
    assert_padding(&factors, cols, stride);
}

#[test]
fn getrf_reconstructs_padded_rectangular_inputs() {
    rectangular_lu(65, 37);
    rectangular_lu(37, 67);
    rectangular_lu(215, 197);
    rectangular_lu(197, 215);
}

#[test]
fn blocked_lu_continues_after_a_zero_pivot() {
    let n = 197;
    let zero = 70;
    let swap = 130;
    let mut a = vec![0.0_f64; n * n];
    for i in 0..n {
        a[i * n + i] = 2.;
    }
    a[zero * n + zero] = 0.;
    for j in 0..n {
        a.swap(swap * n + j, (n - 1) * n + j);
    }
    let mut b = vec![3.; n];
    let mut pivots = vec![usize::MAX; n];
    assert_eq!(
        gesv(
            MatrixMut::new(&mut a, n, n).unwrap(),
            &mut pivots,
            MatrixMut::new(&mut b, n, 1).unwrap(),
        ),
        Err(LapackError::Singular { index: zero })
    );
    assert_eq!(pivots[zero], zero);
    assert_eq!(pivots[swap], n - 1);
    assert_eq!(a[(n - 1) * n + n - 1], 2.);
    assert!(b.iter().all(|&value| value == 3.));
}

fn lu_example() -> [f64; 9] {
    [0., 2., 1., 1., 1., 0., 4., 1., 3.]
}

fn lu_rhs(transpose: Transpose) -> [f64; 12] {
    let a = lu_example();
    let solution = [[1., 2.], [-3., 4.], [7., -1.]];
    let mut b = [PAD; 12];
    for i in 0..3 {
        for j in 0..2 {
            b[i * 4 + j] = (0..3)
                .map(|k| {
                    let coefficient = match transpose {
                        Transpose::None => a[i * 3 + k],
                        _ => a[k * 3 + i],
                    };
                    coefficient * solution[k][j]
                })
                .sum();
        }
    }
    b
}

fn assert_lu_solution(b: &[f64]) {
    for (i, row) in [[1., 2.], [-3., 4.], [7., -1.]].iter().enumerate() {
        for (j, &expected) in row.iter().enumerate() {
            close(b[i * 4 + j], expected);
        }
    }
    assert_padding(b, 2, 4);
}

#[test]
fn getrs_reuses_factors_for_multiple_rhs_and_transposes() {
    let mut a = lu_example();
    let mut pivots = [usize::MAX; 3];
    getrf(MatrixMut::new(&mut a, 3, 3).unwrap(), &mut pivots).unwrap();
    // The two nonidentity swaps do not commute. Reversing them is
    // necessary for the transposed solve.
    assert_eq!(pivots, [2, 2, 2]);
    let factors = MatrixRef::new(&a, 3, 3).unwrap();

    for transpose in [
        Transpose::None,
        Transpose::Transpose,
        Transpose::ConjugateTranspose,
    ] {
        let mut b = lu_rhs(transpose);
        getrs(
            transpose,
            factors,
            &pivots,
            MatrixMut::with_stride(&mut b, 3, 2, 4).unwrap(),
        )
        .unwrap();
        assert_lu_solution(&b);
    }
}

#[test]
fn gesv_solves_a_pivoted_system_in_place() {
    let mut a = lu_example();
    let mut b = lu_rhs(Transpose::None);
    let mut pivots = [usize::MAX; 3];
    gesv(
        MatrixMut::new(&mut a, 3, 3).unwrap(),
        &mut pivots,
        MatrixMut::with_stride(&mut b, 3, 2, 4).unwrap(),
    )
    .unwrap();
    assert_eq!(pivots, [2, 2, 2]);
    assert_lu_solution(&b);
}

#[test]
fn getrf_reports_the_first_singular_pivot_and_continues() {
    let mut a = [0., 1., 2., 0., 2., 1., 0., 4., 3.];
    let mut pivots = [usize::MAX; 3];
    let result = getrf(MatrixMut::new(&mut a, 3, 3).unwrap(), &mut pivots);
    assert_eq!(result, Err(LapackError::Singular { index: 0 }));
    assert_eq!(pivots, [0, 2, 2]);
    assert_eq!(a[4], 4.);
    close(a[8], -0.5);
}

#[test]
fn gesv_preserves_rhs_when_the_coefficient_matrix_is_singular() {
    let mut a = [1., 2., 2., 4.];
    let mut pivots = [usize::MAX; 2];
    let mut b = [2., 3.];
    assert_eq!(
        gesv(
            MatrixMut::new(&mut a, 2, 2).unwrap(),
            &mut pivots,
            MatrixMut::new(&mut b, 2, 1).unwrap(),
        ),
        Err(LapackError::Singular { index: 1 })
    );
    assert_eq!(b, [2., 3.]);
}

#[test]
fn lu_checks_arguments_before_mutating_the_operands() {
    let mut a = lu_example();
    let mut pivots = [usize::MAX; 2];
    assert_eq!(
        getrf(MatrixMut::new(&mut a, 3, 3).unwrap(), &mut pivots),
        Err(LapackError::PivotLengthMismatch {
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(a, lu_example());
    assert_eq!(pivots, [usize::MAX; 2]);
    let mut pivots = [usize::MAX; 3];
    let mut short_b = [2., 3.];
    assert_eq!(
        gesv(
            MatrixMut::new(&mut a, 3, 3).unwrap(),
            &mut pivots,
            MatrixMut::new(&mut short_b, 2, 1).unwrap(),
        ),
        Err(LapackError::ShapeMismatch)
    );
    assert_eq!(a, lu_example());
    assert_eq!(pivots, [usize::MAX; 3]);
    assert_eq!(short_b, [2., 3.]);

    let factors = [1., 0., 0., 1.];
    let factors = MatrixRef::new(&factors, 2, 2).unwrap();
    let mut b = [2., 3.];
    for (pivots, error) in [
        ([1, 0], LapackError::InvalidPivot { index: 1, pivot: 0 }),
        ([1, 2], LapackError::InvalidPivot { index: 1, pivot: 2 }),
    ] {
        assert_eq!(
            getrs(
                Transpose::None,
                factors,
                &pivots,
                MatrixMut::new(&mut b, 2, 1).unwrap(),
            ),
            Err(error)
        );
        assert_eq!(b, [2., 3.]);
    }
    let singular = MatrixRef::new(&[1., 2., 0., 0.], 2, 2).unwrap();
    assert_eq!(
        getrs(
            Transpose::None,
            singular,
            &[1, 1],
            MatrixMut::new(&mut b, 2, 1).unwrap(),
        ),
        Err(LapackError::Singular { index: 1 })
    );
    assert_eq!(b, [2., 3.]);
}

fn lower_fixture(n: usize) -> Vec<f64> {
    let mut lower = vec![0.; n * n];
    for i in 0..n {
        lower[i * n + i] = 2. + i as f64 / 50.;
        for j in 0..i {
            lower[i * n + j] = ((3 * i + 5 * j) % 17) as f64 / 50. - 0.16;
        }
    }
    lower
}

fn spd_fixture(lower: &[f64], n: usize, stride: usize, triangle: Triangle) -> Vec<f64> {
    let mut a = vec![PAD; n * stride];
    for i in 0..n {
        for j in 0..n {
            let stored = match triangle {
                Triangle::Upper => i <= j,
                Triangle::Lower => j <= i,
            };
            a[i * stride + j] = if stored {
                (0..=i.min(j))
                    .map(|k| lower[i * n + k] * lower[j * n + k])
                    .sum()
            } else {
                f64::NAN
            };
        }
    }
    a
}

#[test]
fn cholesky_factors_and_solves_padded_upper_and_lower_systems() {
    for (rhs_cols, rhs_stride) in [(3, 5), (5, 8), (8, 11)] {
        check_padded_cholesky(rhs_cols, rhs_stride);
    }
}

#[test]
fn single_precision_cholesky_factors_a_padded_partial_panel() {
    let (n, stride) = (255, 260);
    let lower = lower_fixture(n);
    let mut a: Vec<_> = spd_fixture(&lower, n, stride, Triangle::Lower)
        .into_iter()
        .map(|value| value as f32)
        .collect();
    potrf(
        Triangle::Lower,
        MatrixMut::with_stride(&mut a, n, n, stride).unwrap(),
    )
    .unwrap();
    for (i, row) in a.chunks_exact(stride).enumerate() {
        for (j, &value) in row[..=i].iter().enumerate() {
            assert!((f64::from(value) - lower[i * n + j]).abs() < 1e-5);
        }
        assert!(row[i + 1..n].iter().all(|value| value.is_nan()));
        assert!(row[n..].iter().all(|&value| value == PAD as f32));
    }
}

fn check_padded_cholesky(rhs_cols: usize, rhs_stride: usize) {
    let n = 67;
    let stride = n + 3;
    let expected_factor = lower_fixture(n);
    for triangle in [Triangle::Upper, Triangle::Lower] {
        let original = spd_fixture(&expected_factor, n, stride, triangle);
        let mut factors = original.clone();
        potrf(
            triangle,
            MatrixMut::with_stride(&mut factors, n, n, stride).unwrap(),
        )
        .unwrap();
        for i in 0..n {
            for j in 0..n {
                let got = factors[i * stride + j];
                match triangle {
                    Triangle::Upper if i <= j => close(got, expected_factor[j * n + i]),
                    Triangle::Lower if j <= i => close(got, expected_factor[i * n + j]),
                    _ => assert!(got.is_nan(), "unstored entry ({i}, {j}) changed"),
                }
            }
        }
        assert_padding(&factors, n, stride);

        let x: Vec<_> = (0..n * rhs_cols)
            .map(|i| (i % 11) as f64 / 5. - 1.)
            .collect();
        let mut b = vec![PAD; n * rhs_stride];
        for i in 0..n {
            for j in 0..rhs_cols {
                b[i * rhs_stride + j] = (0..n)
                    .map(|k| {
                        let entry = match triangle {
                            Triangle::Upper => original[i.min(k) * stride + i.max(k)],
                            Triangle::Lower => original[i.max(k) * stride + i.min(k)],
                        };
                        entry * x[k * rhs_cols + j]
                    })
                    .sum();
            }
        }
        let mut driver_a = original;
        let mut driver_b = b.clone();
        posv(
            triangle,
            MatrixMut::with_stride(&mut driver_a, n, n, stride).unwrap(),
            MatrixMut::with_stride(&mut driver_b, n, rhs_cols, rhs_stride).unwrap(),
        )
        .unwrap();
        potrs(
            triangle,
            MatrixRef::with_stride(&factors, n, n, stride).unwrap(),
            MatrixMut::with_stride(&mut b, n, rhs_cols, rhs_stride).unwrap(),
        )
        .unwrap();
        for i in 0..n {
            for j in 0..rhs_cols {
                close(b[i * rhs_stride + j], x[i * rhs_cols + j]);
                close(driver_b[i * rhs_stride + j], x[i * rhs_cols + j]);
            }
        }
        assert_padding(&b, rhs_cols, rhs_stride);
        assert_padding(&driver_b, rhs_cols, rhs_stride);
        assert_padding(&driver_a, n, stride);
    }
}

#[test]
fn posv_preserves_rhs_when_a_leading_minor_is_not_positive() {
    for (triangle, original) in [
        (Triangle::Upper, [4., 2., f64::NAN, 1.]),
        (Triangle::Lower, [4., f64::NAN, 2., 1.]),
    ] {
        let mut a = original;
        let mut b = [1., 7.];
        assert_eq!(
            posv(
                triangle,
                MatrixMut::new(&mut a, 2, 2).unwrap(),
                MatrixMut::new(&mut b, 2, 1).unwrap(),
            ),
            Err(LapackError::NotPositiveDefinite { index: 1 })
        );
        assert_eq!(a[0], 2.);
        assert_eq!(b, [1., 7.]);
    }
}

#[test]
fn cholesky_validates_shapes_and_rejects_a_nan_diagonal() {
    let mut a = [4., 2., 3., 1.];
    let mut short = [8.];
    assert_eq!(
        posv(
            Triangle::Lower,
            MatrixMut::new(&mut a, 2, 2).unwrap(),
            MatrixMut::new(&mut short, 1, 1).unwrap(),
        ),
        Err(LapackError::ShapeMismatch)
    );
    assert_eq!(a, [4., 2., 3., 1.]);
    assert_eq!(short, [8.]);
    assert_eq!(
        potrf(Triangle::Upper, MatrixMut::new(&mut a, 2, 1).unwrap(),),
        Err(LapackError::ShapeMismatch)
    );
    assert_eq!(
        potrf(
            Triangle::Lower,
            MatrixMut::new(&mut [f64::NAN], 1, 1).unwrap(),
        ),
        Err(LapackError::NotPositiveDefinite { index: 0 })
    );
    let factor = [2., f64::NAN, 1., 0.];
    let mut b = [8., 9.];
    assert_eq!(
        potrs(
            Triangle::Lower,
            MatrixRef::new(&factor, 2, 2).unwrap(),
            MatrixMut::new(&mut b, 2, 1).unwrap(),
        ),
        Err(LapackError::NotPositiveDefinite { index: 1 })
    );
    assert_eq!(b, [8., 9.]);
}

#[test]
fn lapack_drivers_support_f32_and_empty_rows_or_rhs() {
    let mut lu = [0_f32, 3., 1., 2.];
    let mut rhs = [6_f32, 5.];
    gesv(
        MatrixMut::new(&mut lu, 2, 2).unwrap(),
        &mut [usize::MAX; 2],
        MatrixMut::new(&mut rhs, 2, 1).unwrap(),
    )
    .unwrap();
    assert_eq!(rhs, [1., 2.]);

    let mut spd = [4_f32, f32::NAN, 2., 5.];
    let mut rhs = [8_f32, 12.];
    posv(
        Triangle::Lower,
        MatrixMut::new(&mut spd, 2, 2).unwrap(),
        MatrixMut::new(&mut rhs, 2, 1).unwrap(),
    )
    .unwrap();
    assert_eq!(rhs, [1., 2.]);

    for (rows, cols) in [(0, 0), (0, 9), (9, 0)] {
        getrf(
            MatrixMut::new(&mut [] as &mut [f64], rows, cols).unwrap(),
            &mut [],
        )
        .unwrap();
    }
    gesv(
        MatrixMut::new(&mut [] as &mut [f64], 0, 0).unwrap(),
        &mut [],
        MatrixMut::new(&mut [], 0, 3).unwrap(),
    )
    .unwrap();
    posv(
        Triangle::Upper,
        MatrixMut::new(&mut [] as &mut [f64], 0, 0).unwrap(),
        MatrixMut::new(&mut [], 0, 3).unwrap(),
    )
    .unwrap();

    let mut a = [0_f64, 1., 2., 3.];
    let mut pivots = [usize::MAX; 2];
    gesv(
        MatrixMut::new(&mut a, 2, 2).unwrap(),
        &mut pivots,
        MatrixMut::new(&mut [], 2, 0).unwrap(),
    )
    .unwrap();
    assert_eq!(pivots, [1, 1]);
    assert_eq!(a, [2., 3., 0., 1.]);
    let mut spd = [4_f64];
    posv(
        Triangle::Lower,
        MatrixMut::new(&mut spd, 1, 1).unwrap(),
        MatrixMut::new(&mut [], 1, 0).unwrap(),
    )
    .unwrap();
    assert_eq!(spd, [2.]);

    let singular = MatrixRef::new(&[0_f64], 1, 1).unwrap();
    getrs(
        Transpose::None,
        singular,
        &[usize::MAX],
        MatrixMut::new(&mut [], 1, 0).unwrap(),
    )
    .unwrap();
    potrs(
        Triangle::Lower,
        singular,
        MatrixMut::new(&mut [], 1, 0).unwrap(),
    )
    .unwrap();
}

#[test]
fn solves_one_rhs_in_compact_and_padded_storage() {
    let mut lu = lu_example();
    let mut pivots = [usize::MAX; 3];
    getrf(MatrixMut::new(&mut lu, 3, 3).unwrap(), &mut pivots).unwrap();
    let lu = MatrixRef::new(&lu, 3, 3).unwrap();

    for transpose in [
        Transpose::None,
        Transpose::Transpose,
        Transpose::ConjugateTranspose,
    ] {
        let source = lu_rhs(transpose);
        for stride in [1, 4] {
            let mut rhs = vec![PAD; 3 * stride];
            for (i, row) in rhs.chunks_exact_mut(stride).enumerate() {
                row[0] = source[4 * i];
            }
            getrs(
                transpose,
                lu,
                &pivots,
                MatrixMut::with_stride(&mut rhs, 3, 1, stride).unwrap(),
            )
            .unwrap();
            for (row, expected) in rhs.chunks_exact(stride).zip([1., -3., 7.]) {
                close(row[0], expected);
            }
            assert_padding(&rhs, 1, stride);
        }
    }

    for (triangle, mut spd) in [
        (Triangle::Lower, [4., f64::NAN, 2., 5.]),
        (Triangle::Upper, [4., 2., f64::NAN, 5.]),
    ] {
        potrf(triangle, MatrixMut::new(&mut spd, 2, 2).unwrap()).unwrap();
        let factor = MatrixRef::new(&spd, 2, 2).unwrap();
        for stride in [1, 3] {
            let mut rhs = vec![PAD; 2 * stride];
            rhs[0] = 8.;
            rhs[stride] = 12.;
            potrs(
                triangle,
                factor,
                MatrixMut::with_stride(&mut rhs, 2, 1, stride).unwrap(),
            )
            .unwrap();
            close(rhs[0], 1.);
            close(rhs[stride], 2.);
            assert_padding(&rhs, 1, stride);
        }
    }
}
