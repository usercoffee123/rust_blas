use blas_rust::{
    lapack::LapackError, linalg, BandedMatrixRef, Complex64, LinearAlgebraWorkspace, MatrixMut,
    MatrixRef, OperationError,
};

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
        LapackError::RhsRowMismatch {
            expected: 1,
            actual: 2
        }
    );
    let rectangular = MatrixRef::new(&[1., 2.], 2, 1).unwrap();
    assert_eq!(
        linalg::lu_factor(rectangular).unwrap_err(),
        LapackError::NonSquare { rows: 2, cols: 1 }
    );
}

#[test]
fn owned_products_feed_a_workspace_solve() {
    let mut a = linalg::Matrix::from_vec(vec![2.0_f64, 1., 1., 3.], 2, 2).unwrap();
    a.as_mut()[(0, 1)] = 0.;
    let x = linalg::Matrix::from_vec(vec![1., 2., 3., 4.], 2, 2).unwrap();
    let b = linalg::matmul(a.as_ref(), x.as_ref()).unwrap();
    assert_eq!(b.shape(), (2, 2));
    let actual = LinearAlgebraWorkspace::portable()
        .solve(a.as_ref(), b.as_ref())
        .unwrap();
    assert_eq!(actual.as_slice(), x.as_slice());
    assert!(linalg::Matrix::from_vec(vec![1.], 2, 2).is_err());
    let short = MatrixRef::new(&[1.], 1, 1).unwrap();
    assert_eq!(
        linalg::matmul(a.as_ref(), short).unwrap_err(),
        OperationError::InnerDimension {
            a_cols: 2,
            b_rows: 1
        }
    );
}

#[test]
fn banded_multiply_and_solve_share_the_same_coefficient_matrix() {
    for (storage, lower, upper) in [
        (&[2.0_f64, 1., 3., 2., 4., 5.][..], 0, 1),
        (&[99., 1., 2., 3., 4., 0., 5., 6., 99.][..], 1, 1),
    ] {
        let rows = MatrixRef::new(storage, 3, lower + upper + 1).unwrap();
        let a = BandedMatrixRef::new(rows, 3, lower, upper).unwrap();
        let lu = linalg::banded_lu_factor(a).unwrap();
        for x in [[1., 1., 1.], [1., -2., 3.]] {
            let mut b = [0.; 3];
            a.mul_vec_into(&x, &mut b).unwrap();
            let solution = lu.solve(MatrixRef::new(&b, 3, 1).unwrap()).unwrap();
            for (&actual, expected) in solution.as_slice().iter().zip(x) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
    }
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
