use blas_rust::{Complex32, Complex64, MatrixError, MatrixMut, MatrixRef, MatrixScalar};

#[test]
fn padded_views_do_not_require_padding_after_the_last_row() {
    let mut data = [1, 2, -1, 3, 4];
    let mut matrix = MatrixMut::with_stride(&mut data, 2, 2, 3).unwrap();
    assert_eq!(
        (matrix.rows(), matrix.cols(), matrix.row_stride()),
        (2, 2, 3)
    );
    assert_eq!(matrix.as_ref().row(1), &[3, 4]);
    matrix[(1, 0)] = 9;
    assert_eq!(data, [1, 2, -1, 9, 4]);
}

#[test]
fn validates_storage_stride_and_overflow_without_accessing_data() {
    let data = [0; 4];
    assert!(matches!(
        MatrixRef::new(&data, 3, 2),
        Err(MatrixError::InvalidLayout)
    ));
    assert!(matches!(
        MatrixRef::with_stride(&data, 2, 2, 1),
        Err(MatrixError::InvalidLayout)
    ));
    assert!(matches!(
        MatrixRef::with_stride(&data, 2, 1, usize::MAX),
        Err(MatrixError::SizeOverflow)
    ));
    let empty = MatrixRef::<i32>::with_stride(&[], 3, 0, usize::MAX).unwrap();
    assert!(empty.row(2).is_empty());
    let mut data = [];
    let mut empty = MatrixMut::<i32>::new(&mut data, 2, 0).unwrap();
    assert!(empty.row_mut(1).is_empty());
    assert!(MatrixRef::<i32>::new(&[], 0, usize::MAX).is_ok());
}

#[test]
fn complex_division_handles_finite_values_near_the_limits() {
    let huge = Complex64::new(f64::MAX, f64::MAX);
    assert_eq!(huge / huge, Complex64::one());
    assert_eq!(
        huge / Complex64::new(1.0, 1.0),
        Complex64::new(f64::MAX, 0.0)
    );
    let tiny = Complex32::new(f32::from_bits(1), f32::from_bits(1));
    assert_eq!(tiny / tiny, Complex32::one());
}
