use blas_rust::{lapack::LapackError, linalg, Complex64, MatrixMut, MatrixRef};

#[test]
fn solve_copies_logical_rows_and_factors_can_be_reused() {
    let a = MatrixRef::with_stride(&[2.0_f64, 1., 99., 1., 3.], 2, 2, 3).unwrap();
    let mut rhs = [4., 5., 88., 7., 5., 88.];
    let b = MatrixRef::with_stride(&rhs, 2, 2, 3).unwrap();
    let x = linalg::solve(a, b).unwrap();
    assert_eq!(x.shape(), (2, 2));
    assert_eq!(x.as_ref().row(1), [2., 1.]);
    assert_eq!(x.into_vec(), [1., 2., 2., 1.]);
    assert_eq!(rhs, [4., 5., 88., 7., 5., 88.]);

    let factor = linalg::lu_factor(a).unwrap();
    factor
        .solve_in_place(MatrixMut::with_stride(&mut rhs, 2, 2, 3).unwrap())
        .unwrap();
    assert_eq!(rhs, [1., 2., 88., 2., 1., 88.]);
    let b = MatrixRef::new(&[4., 7.], 2, 1).unwrap();
    assert_eq!(factor.solve(b).unwrap().as_slice(), [1., 2.]);
}

#[test]
fn solve_reports_singular_and_incompatible_inputs() {
    let singular = MatrixRef::new(&[0.0_f64], 1, 1).unwrap();
    assert_eq!(
        linalg::lu_factor(singular).unwrap_err(),
        LapackError::Singular { index: 0 }
    );
    let b = MatrixRef::new(&[1., 2.], 2, 1).unwrap();
    assert_eq!(
        linalg::solve(singular, b).unwrap_err(),
        LapackError::ShapeMismatch
    );
    let rectangular = MatrixRef::new(&[1., 2.], 2, 1).unwrap();
    assert_eq!(
        linalg::lu_factor(rectangular).unwrap_err(),
        LapackError::ShapeMismatch
    );
}

#[test]
fn least_squares_handles_wide_rank_deficient_inputs() {
    let a = MatrixRef::new(&[1.0_f64, 0., 1., 0., 0., 0.], 2, 3).unwrap();
    let b = MatrixRef::new(&[4., 7.], 2, 1).unwrap();
    let fit = linalg::least_squares(a, b).unwrap();
    assert_eq!(fit.rank, 1);
    assert_eq!(fit.solution.shape(), (3, 1));
    for (&actual, expected) in fit.solution.as_slice().iter().zip([2., 0., 2.]) {
        assert!((actual - expected).abs() < 1e-12);
    }
}

#[test]
fn thin_complex_svd_reconstructs_the_input() {
    let a_data = [Complex64::new(1., 1.), Complex64::new(0., 1.)];
    let a = MatrixRef::new(&a_data, 1, 2).unwrap();
    let decomposition = linalg::svd(a).unwrap();
    assert_eq!(decomposition.u.shape(), (1, 1));
    assert_eq!(decomposition.vh.shape(), (1, 2));
    let sigma = Complex64::new(decomposition.singular_values[0], 0.);
    let u = decomposition.u.as_slice()[0];
    for (&v, expected) in decomposition.vh.as_slice().iter().zip(a_data) {
        let error = u * sigma * v - expected;
        assert!(error.re.hypot(error.im) < 1e-12);
    }
}

#[test]
fn empty_outputs_keep_their_shape_and_size_overflow_is_reported() {
    let a = MatrixRef::new(&[] as &[f64], 0, 0).unwrap();
    let b = MatrixRef::new(&[], 0, 2).unwrap();
    let solution = linalg::solve(a, b).unwrap();
    assert_eq!(solution.shape(), (0, 2));
    assert!(solution.as_slice().is_empty());

    let wide = MatrixRef::new(&[], 0, 3).unwrap();
    let fit = linalg::least_squares(wide, b).unwrap();
    assert_eq!(fit.solution.shape(), (3, 2));
    assert_eq!(fit.solution.as_slice(), [0.; 6]);
    assert_eq!(fit.rank, 0);
    let decomposition = linalg::svd(wide).unwrap();
    assert_eq!(decomposition.u.shape(), (0, 0));
    assert_eq!(decomposition.vh.shape(), (0, 3));
    assert!(decomposition.singular_values.is_empty());

    let enormous = MatrixRef::new(&[], 0, usize::MAX).unwrap();
    assert_eq!(
        linalg::least_squares(enormous, b).unwrap_err(),
        LapackError::WorkspaceAllocation
    );

    let no_columns = MatrixRef::new(&[], 1, 0).unwrap();
    let invalid_rhs = MatrixRef::new(&[f64::NAN], 1, 1).unwrap();
    assert_eq!(
        linalg::least_squares(no_columns, invalid_rhs).unwrap_err(),
        LapackError::NonFiniteInput
    );
}
