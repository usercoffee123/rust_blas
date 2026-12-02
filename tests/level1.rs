use blas_rust::{
    c, d, s, z, Complex32, Complex64, LengthMismatch, StrideError, Strided, StridedMut,
};

#[test]
fn double_precision_vector_operations() {
    let x = [1.0, -2.0, 3.0];
    let mut y = [4.0, 5.0, 6.0];

    d::axpy(2.0, &x, &mut y).unwrap();
    assert_eq!(y, [6.0, 1.0, 12.0]);
    assert_eq!(d::dot(&x, &y).unwrap(), 40.0);
    assert_eq!(d::asum(&x), 6.0);
    assert_eq!(d::iamax(&x), Some(2));
    assert_eq!(d::nrm2(&[3.0, 4.0]), 5.0);

    let mut z = [0.0; 3];
    d::copy(&y, &mut z).unwrap();
    d::scal(0.5, &mut z);
    assert_eq!(z, [3.0, 0.5, 6.0]);

    d::swap(&mut y, &mut z).unwrap();
    assert_eq!(y, [3.0, 0.5, 6.0]);
    assert_eq!(z, [6.0, 1.0, 12.0]);
}

#[test]
fn single_precision_operations_and_empty_inputs() {
    assert_eq!(s::dot(&[], &[]).unwrap(), 0.0);
    assert_eq!(s::asum(&[]), 0.0);
    assert_eq!(s::nrm2(&[]), 0.0);
    assert_eq!(s::iamax(&[]), None);

    let mut y = [2.0_f32, 4.0];
    s::axpy(-1.0, &[1.0, 3.0], &mut y).unwrap();
    assert_eq!(y, [1.0, 1.0]);
}

#[test]
fn binary_length_mismatch_is_reported_without_mutation() {
    let mut y = [10.0, 20.0];
    let error = d::axpy(1.0, &[1.0], &mut y).unwrap_err();
    assert_eq!(error, LengthMismatch { x: 1, y: 2 });
    assert_eq!(y, [10.0, 20.0]);
    assert_eq!(d::dot(&[1.0], &[1.0, 2.0]), Err(error));

    let mut x = [1.0, 2.0];
    let mut short_y = [3.0];
    assert!(d::swap(&mut x, &mut short_y).is_err());
    assert_eq!(x, [1.0, 2.0]);
    assert_eq!(short_y, [3.0]);
}

#[test]
fn nrm2_handles_extreme_and_non_finite_values() {
    let large = d::nrm2(&[f64::MAX / 2.0, f64::MAX / 2.0]);
    assert!(large.is_finite());
    assert!((large / (f64::MAX / 2.0) - 2.0_f64.sqrt()).abs() < 1e-15);

    let small = d::nrm2(&[1e-300, 1e-300]);
    assert!((small / 1e-300 - 2.0_f64.sqrt()).abs() < 1e-15);
    assert!(d::nrm2(&[f64::NAN]).is_nan());
    assert_eq!(d::nrm2(&[f64::INFINITY]), f64::INFINITY);
}

#[test]
fn axpy_with_zero_alpha_does_not_read_non_finite_values_into_output() {
    let mut y = [1.0_f64];
    d::axpy(0.0, &[f64::INFINITY], &mut y).unwrap();
    assert_eq!(y, [1.0]);
}

#[test]
fn vector_simd_kernels_handle_vector_lanes_and_tails() {
    let x: Vec<_> = (1..=17).map(|value| value as f32).collect();
    let mut y = vec![2.0_f32; 17];
    s::axpy(2.0, &x, &mut y).unwrap();
    assert_eq!(
        y,
        (1..=17)
            .map(|value| 2.0 + 2.0 * value as f32)
            .collect::<Vec<_>>()
    );
    assert_eq!(s::dot(&x, &x).unwrap(), 1785.0);
    assert_eq!(s::asum(&x), 153.0);
    s::scal(0.5, &mut y);
    assert_eq!(
        y,
        (1..=17).map(|value| 1.0 + value as f32).collect::<Vec<_>>()
    );

    let x: Vec<_> = (1..=17).map(f64::from).collect();
    assert_eq!(d::dot(&x, &x).unwrap(), 1785.0);
    assert_eq!(d::asum(&x), 153.0);
}

#[test]
fn strided_views_validate_bounds_and_operate_on_logical_elements() {
    let x = [1.0, -100.0, 2.0, -100.0, 3.0];
    let x_view = Strided::new(&x, 0, 2, 3).unwrap();
    assert_eq!(d::asum_strided(x_view), 6.0);
    assert_eq!(d::dot_strided(x_view, x_view).unwrap(), 14.0);

    let mut y = [10.0; 6];
    let y_view = StridedMut::new(&mut y, 1, 2, 3).unwrap();
    d::axpy_strided(2.0, x_view, y_view).unwrap();
    assert_eq!(y, [10.0, 12.0, 10.0, 14.0, 10.0, 16.0]);

    assert_eq!(
        Strided::new(&[1.0, 2.0], 0, 0, 1).unwrap_err(),
        StrideError::ZeroStride
    );
    assert!(matches!(
        Strided::new(&[1.0, 2.0], 1, 2, 2),
        Err(StrideError::OutOfBounds { .. })
    ));
    assert_eq!(
        Strided::new(&[1.0, 2.0], 0, isize::MAX, 4).unwrap_err(),
        StrideError::LengthOverflow
    );
}

#[test]
fn complex_level1_dot_products_and_norm() {
    let x = [Complex32::new(1.0, 2.0), Complex32::new(-1.0, 1.0)];
    let y = [Complex32::new(3.0, 1.0), Complex32::new(2.0, -1.0)];

    assert_eq!(c::dotu(&x, &y).unwrap(), Complex32::new(0.0, 10.0));
    assert_eq!(c::dotc(&x, &y).unwrap(), Complex32::new(2.0, -6.0));
    assert_eq!(c::asum(&x), 5.0);
    assert_eq!(c::iamax(&x), Some(0));
    assert!((c::nrm2(&x) - 7.0_f32.sqrt()).abs() < 1e-6);

    let mut out = [Complex32::default(); 2];
    c::copy(&x, &mut out).unwrap();
    c::axpy(Complex32::new(1.0, 0.0), &y, &mut out).unwrap();
    assert_eq!(out, [Complex32::new(4.0, 3.0), Complex32::new(1.0, 0.0)]);
}

#[test]
fn complex_strided_routine_uses_logical_indices() {
    let x = [
        Complex32::new(1.0, 1.0),
        Complex32::new(90.0, 0.0),
        Complex32::new(2.0, -1.0),
    ];
    let x_view = Strided::new(&x, 0, 2, 2).unwrap();
    let mut y = [Complex32::default(); 4];
    let y_view = StridedMut::new(&mut y, 1, 2, 2).unwrap();
    c::axpy_strided(Complex32::new(1.0, 0.0), x_view, y_view).unwrap();
    assert_eq!(
        y,
        [
            Complex32::default(),
            Complex32::new(1.0, 1.0),
            Complex32::default(),
            Complex32::new(2.0, -1.0)
        ]
    );
}

#[test]
fn double_complex_dotc_conjugates_the_first_vector() {
    let x = [Complex64::new(1.0, -2.0)];
    assert_eq!(z::dotc(&x, &x).unwrap(), Complex64::new(5.0, 0.0));
    assert!((z::nrm2(&x) - 5.0_f64.sqrt()).abs() < 1e-15);
}
