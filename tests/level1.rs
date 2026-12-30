use blas_rust::prelude::*;
use blas_rust::{LengthMismatch, StrideError};

#[test]
fn double_precision_vector_operations() {
    let x = [1.0, -2.0, 3.0];
    let mut y = [4.0, 5.0, 6.0];

    y.add_scaled(2.0, &x).unwrap();
    assert_eq!(y, [6.0, 1.0, 12.0]);
    assert_eq!(x.dot(&y).unwrap(), 40.0);
    assert_eq!(x.abs_sum(), 6.0);
    assert_eq!(x.max_abs_index(), Some(2));
    assert_eq!([3.0, 4.0].norm(), 5.0);

    let mut z = [0.0; 3];
    z.copy_from_slice(&y);
    z.scale(0.5);
    assert_eq!(z, [3.0, 0.5, 6.0]);

    y.swap_with(&mut z).unwrap();
    assert_eq!(y, [3.0, 0.5, 6.0]);
    assert_eq!(z, [6.0, 1.0, 12.0]);
}

#[test]
fn single_precision_operations_and_empty_inputs() {
    assert_eq!([0.0_f32; 0].dot(&[]).unwrap(), 0.0);
    assert_eq!([0.0_f32; 0].abs_sum(), 0.0);
    assert_eq!([0.0_f32; 0].norm(), 0.0);
    assert_eq!([0.0_f32; 0].max_abs_index(), None);

    let mut y = [2.0_f32, 4.0];
    y.add_scaled(-1.0, &[1.0, 3.0]).unwrap();
    assert_eq!(y, [1.0, 1.0]);
}

#[test]
fn binary_length_mismatch_is_reported_without_mutation() {
    let mut y = [10.0, 20.0];
    let error = y.add_scaled(1.0, &[1.0]).unwrap_err();
    assert_eq!(error, LengthMismatch { x: 1, y: 2 });
    assert_eq!(y, [10.0, 20.0]);
    assert_eq!([1.0].dot(&[1.0, 2.0]), Err(error));

    let mut x = [1.0, 2.0];
    let mut short_y = [3.0];
    assert!(x.swap_with(&mut short_y).is_err());
    assert_eq!(x, [1.0, 2.0]);
    assert_eq!(short_y, [3.0]);
}

#[test]
fn single_precision_norm_preserves_small_terms_in_long_vectors() {
    let count: u32 = 1 << 18;
    let mut x = vec![1.0_f32 / 8192.; count as usize + 1];
    x[0] = 1.;
    let expected = (1.0_f64 + f64::from(count) / 8192_f64.powi(2)).sqrt() as f32;
    assert_eq!(x.norm(), expected);
}

#[test]
fn nrm2_handles_extreme_and_non_finite_values() {
    let large = [f64::MAX / 2.0, f64::MAX / 2.0].norm();
    assert!(large.is_finite());
    assert!((large / (f64::MAX / 2.0) - 2.0_f64.sqrt()).abs() < 1e-15);

    let small = [1e-300_f64, 1e-300].norm();
    assert!((small / 1e-300 - 2.0_f64.sqrt()).abs() < 1e-15);
    assert!([f64::NAN].norm().is_nan());
    assert_eq!([f64::INFINITY].norm(), f64::INFINITY);
}

#[test]
fn long_norms_preserve_extreme_values_and_exception_order() {
    let mut x = [1e-300_f64; 33];
    assert!((x.norm() / 1e-300 - 33.0_f64.sqrt()).abs() < 2e-15);

    x.fill(0.0);
    x[0] = f64::MAX / 2.0;
    x[32] = f64::MAX / 2.0;
    assert!((x.norm() / (f64::MAX / 2.0) - 2.0_f64.sqrt()).abs() < 2e-15);
    x[0] = f64::INFINITY;
    x[32] = f64::NAN;
    assert_eq!(x.norm(), f64::INFINITY);
    x.swap(0, 32);
    assert!(x.norm().is_nan());

    let mut x = [0.0_f32; 33];
    x[0] = f32::MAX / 2.0;
    x[32] = f32::MAX / 2.0;
    assert!((x.norm() / (f32::MAX / 2.0) - 2.0_f32.sqrt()).abs() <= f32::EPSILON);
    x.fill(0.0);
    x[..4].fill(f32::from_bits(1));
    assert_eq!(x.norm(), f32::from_bits(2));
    x.fill(0.0);
    x[0] = f32::INFINITY;
    x[32] = f32::NAN;
    assert_eq!(x.norm(), f32::INFINITY);
    x.swap(0, 32);
    assert!(x.norm().is_nan());
}

#[test]
fn fixed_stride_copy_preserves_gaps_and_a_short_final_group() {
    for stride in [2, 4, 16] {
        check_fixed_stride_copy(stride);
    }
}

fn check_fixed_stride_copy(stride: usize) {
    for len in [0_usize, 1, 4, 5, 8, 9] {
        let padded_len = stride * len;
        let span_len = padded_len.saturating_sub(stride - 1);
        let mut source = vec![usize::MAX; padded_len];
        for (i, value) in source.iter_mut().step_by(stride).enumerate() {
            *value = i;
        }
        let check = |out: &[usize]| {
            for (i, &value) in out.iter().enumerate() {
                assert_eq!(
                    value,
                    if i % stride == 0 {
                        i / stride
                    } else {
                        usize::MAX
                    }
                );
            }
        };

        let mut padded = vec![usize::MAX; padded_len];
        StridedMut::every(&mut padded, stride)
            .unwrap()
            .copy_from(&Strided::new(&source[..span_len], 0, stride as isize, len).unwrap())
            .unwrap();
        check(&padded);

        let mut cropped = vec![usize::MAX; span_len];
        StridedMut::new(&mut cropped, 0, stride as isize, len)
            .unwrap()
            .copy_from(&Strided::every(&source, stride).unwrap())
            .unwrap();
        check(&cropped);

        let start = span_len.saturating_sub(1);
        cropped.fill(usize::MAX);
        let reverse = -(stride as isize);
        StridedMut::new(&mut cropped, start, reverse, len)
            .unwrap()
            .copy_from(&Strided::new(&padded, start, reverse, len).unwrap())
            .unwrap();
        check(&cropped);
    }
}

#[test]
fn fixed_stride_complex_updates_match_slice_operations() {
    use blas_rust::rotation::{rotate, rotate_strided};

    let values = (0..69)
        .map(|i| Complex32::new(i as f32 - 2.0, i as f32 + 0.5))
        .collect::<Vec<_>>();
    let alpha = Complex32::new(0.75, -0.25);
    let gap = Complex32::new(91.0, -37.0);
    let mut expected_x = values.clone();
    let mut expected_y = values.clone();
    expected_y.add_scaled(alpha, &values).unwrap();
    expected_y.scale(alpha);
    rotate(0.8, 0.6, &mut expected_x, &mut expected_y).unwrap();

    for stride in [2_isize, 4, -2, -4] {
        let step = stride.unsigned_abs();
        let span = (values.len() - 1) * step + 1;
        let start = if stride < 0 { span - 1 } else { 0 };
        let mut x = vec![gap; span];
        for (i, &value) in values.iter().enumerate() {
            x[start.checked_add_signed(i as isize * stride).unwrap()] = value;
        }
        let mut y = x.clone();
        {
            let mut y_view = StridedMut::new(&mut y, start, stride, values.len()).unwrap();
            y_view
                .add_scaled(
                    alpha,
                    &Strided::new(&x, start, stride, values.len()).unwrap(),
                )
                .unwrap();
            y_view.scale(alpha);
        }
        rotate_strided(
            0.8,
            0.6,
            StridedMut::new(&mut x, start, stride, values.len()).unwrap(),
            StridedMut::new(&mut y, start, stride, values.len()).unwrap(),
        )
        .unwrap();

        for (actual, expected) in [(&x, &expected_x), (&y, &expected_y)] {
            let view = Strided::new(actual, start, stride, values.len()).unwrap();
            assert!(view.iter().eq(expected));
            assert!(actual
                .iter()
                .enumerate()
                .all(|(i, value)| i % step == 0 || *value == gap));
        }
    }
}

#[test]
fn complex_axpy_simd_matches_scalar_arithmetic_for_an_imaginary_coefficient() {
    let alpha = Complex64::new(0.75, -0.25);
    let x: [Complex64; 69] =
        std::array::from_fn(|i| Complex64::new(i as f64 - 2.0, i as f64 + 0.5));
    let initial = Complex64::new(0.125, -0.5);
    let mut y = [initial; 69];
    let expected = x.map(|x| {
        Complex64::new(
            initial.re + (alpha.re * x.re - alpha.im * x.im),
            initial.im + (alpha.re * x.im + alpha.im * x.re),
        )
    });
    y.add_scaled(alpha, &x).unwrap();
    assert_eq!(y, expected);
}

#[test]
fn stride_two_dot_retains_order_with_different_backing_padding() {
    let logical = [1.0e20_f64, 1.0, -1.0e20, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut padded = [f64::NAN; 16];
    let mut cropped = [f64::NAN; 15];
    for ((x, y), value) in padded
        .iter_mut()
        .step_by(2)
        .zip(cropped.iter_mut().step_by(2))
        .zip(logical)
    {
        *x = value;
        *y = 1.0;
    }
    assert_eq!(
        Strided::every(&padded, 2)
            .unwrap()
            .dot(&Strided::every(&cropped, 2).unwrap())
            .unwrap(),
        logical.into_iter().sum::<f64>()
    );
}

#[test]
fn reversed_stride_two_axpy_updates_only_selected_elements() {
    let x = [
        1.0_f64,
        f64::NAN,
        2.,
        f64::NAN,
        3.,
        f64::NAN,
        4.,
        f64::NAN,
        5.,
    ];
    let x = Strided::new(&x, 8, -2, 5).unwrap();
    let mut y = [10.0_f64; 10];
    StridedMut::new(&mut y, 8, -2, 5)
        .unwrap()
        .add_scaled(-2., &x)
        .unwrap();
    assert_eq!(y, [8., 10., 6., 10., 4., 10., 2., 10., 0., 10.]);
}

#[test]
fn axpy_with_zero_alpha_does_not_read_non_finite_values_into_output() {
    let mut y = [1.0_f64];
    y.add_scaled(0.0, &[f64::INFINITY]).unwrap();
    assert_eq!(y, [1.0]);
}

#[test]
fn vector_simd_kernels_handle_vector_lanes_and_tails() {
    let x: Vec<_> = (1..=17).map(|value| value as f32).collect();
    let mut y = vec![2.0_f32; 17];
    y.add_scaled(2.0, &x).unwrap();
    assert_eq!(
        y,
        (1..=17)
            .map(|value| 2.0 + 2.0 * value as f32)
            .collect::<Vec<_>>()
    );
    assert_eq!(x.dot(&x).unwrap(), 1785.0);
    assert_eq!(x.abs_sum(), 153.0);
    y.scale(0.5);
    assert_eq!(
        y,
        (1..=17).map(|value| 1.0 + value as f32).collect::<Vec<_>>()
    );

    let x: Vec<_> = (1..=17).map(f64::from).collect();
    assert_eq!(x.dot(&x).unwrap(), 1785.0);
    assert_eq!(x.abs_sum(), 153.0);
}

#[test]
fn strided_views_validate_bounds_and_operate_on_logical_elements() {
    let x = [1.0, -100.0, 2.0, -100.0, 3.0];
    let x_view = Strided::new(&x, 0, 2, 3).unwrap();
    assert_eq!(x_view.abs_sum(), 6.0);
    assert_eq!(x_view.dot(&x_view).unwrap(), 14.0);
    assert_eq!(x_view.dot(&Strided::from_slice(&[4., 5., 6.])), Ok(32.));

    let mut y = [10.0; 6];
    let mut y_view = StridedMut::new(&mut y, 1, 2, 3).unwrap();
    y_view.add_scaled(2.0, &x_view).unwrap();
    assert_eq!(y, [10.0, 12.0, 10.0, 14.0, 10.0, 16.0]);
    let mut dense = [0.; 3];
    StridedMut::from_slice(&mut dense)
        .copy_from(&x_view)
        .unwrap();
    assert_eq!(dense, [1., 2., 3.]);

    let mut trailing_gap = [0; 4];
    let mut every = StridedMut::every(&mut trailing_gap, 2).unwrap();
    assert_eq!(every.iter_mut().len(), 2);
    for value in every.iter_mut() {
        *value = 1;
    }
    assert_eq!(trailing_gap, [1, 0, 1, 0]);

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
fn unit_stride_uses_only_the_requested_span() {
    let x = [f64::INFINITY; 35];
    let mut y = [99.0_f64; 35];
    let src = Strided::new(&x, 1, 1, 33).unwrap();
    let mut dst = StridedMut::new(&mut y, 1, 1, 33).unwrap();
    dst.add_scaled(-0.0, &src).unwrap();
    assert_eq!(y, [99.0; 35]);

    for (src_step, dst_step) in [(1, 1), (-1, -1), (1, -1), (-1, 1)] {
        let x: [f64; 35] = std::array::from_fn(|i| i as f64);
        let start = |step| if step > 0 { 1 } else { 33 };
        let src = Strided::new(&x, start(src_step), src_step, 33).unwrap();
        let mut y = [99.0_f64; 35];
        let mut dst = StridedMut::new(&mut y, start(dst_step), dst_step, 33).unwrap();
        let short = Strided::from_slice(&x[..2]);
        let err = LengthMismatch { x: 2, y: 33 };
        assert_eq!(dst.copy_from(&short), Err(err));
        assert_eq!(dst.add_scaled(0.0, &short), Err(err));
        assert!(dst.as_view().iter().all(|&v| v == 99.0));

        dst.copy_from(&src).unwrap();
        dst.scale(0.5);
        dst.add_scaled(1.5, &src).unwrap();
        assert_eq!(
            dst.as_view().dot(&src),
            Ok(2.0 * x[1..34].dot(&x[1..34]).unwrap())
        );
        for (i, &value) in y.iter().enumerate().skip(1).take(33) {
            let from = if src_step == dst_step { i } else { 34 - i };
            assert_eq!(value, 2.0 * x[from]);
        }
        assert_eq!([y[0], y[34]], [99.0; 2]);
    }
}

#[test]
fn reverse_unit_stride_keeps_logical_reduction_order() {
    let x = [f64::INFINITY, 4.0, f64::NAN];
    let rev = Strided::new(&x, 2, -1, 3).unwrap();
    assert!(rev.norm().is_nan());
    assert_eq!(rev.max_abs_index(), Some(0));
    assert_eq!(Strided::from_slice(&x).norm(), f64::INFINITY);

    let x = [-8.0_f64, 7.0, 8.0, 0.0];
    assert_eq!(Strided::from_slice(&x).max_abs_index(), Some(0));
    assert_eq!(Strided::new(&x, 3, -1, 4).unwrap().max_abs_index(), Some(1));
}

#[test]
fn same_direction_reverse_swap_and_rotations_match_slices() {
    use blas_rust::rotation::{rotate, rotate_strided, ModifiedRotation};

    let (mut x, mut y) = ([1.0_f64, 2.0, 3.0], [-1.0_f64, -2.0, -3.0]);
    let (mut dx, mut dy) = (x, y);
    StridedMut::new(&mut x, 2, -1, 3)
        .unwrap()
        .swap_with(&mut StridedMut::new(&mut y, 2, -1, 3).unwrap())
        .unwrap();
    dx.swap_with(&mut dy).unwrap();
    let m = ModifiedRotation {
        h11: 1.0,
        h12: 2.0,
        h21: -0.5,
        h22: -1.0,
    };
    m.apply_strided(
        StridedMut::new(&mut x, 2, -1, 3).unwrap(),
        StridedMut::new(&mut y, 2, -1, 3).unwrap(),
    )
    .unwrap();
    m.apply(&mut dx, &mut dy).unwrap();
    assert_eq!((x, y), (dx, dy));

    let (mut x, mut y) = (
        [Complex64::new(1.0, -1.0); 3],
        [Complex64::new(2.0, 3.0); 3],
    );
    let (mut dx, mut dy) = (x, y);
    let mut view = StridedMut::new(&mut x, 2, -1, 3).unwrap();
    let src = Strided::new(&y, 2, -1, 3).unwrap();
    let alpha = Complex64::new(0.0, 2.0);
    view.scale(alpha);
    view.scale_real(0.5);
    view.add_scaled(alpha, &src).unwrap();
    dx.scale(alpha);
    dx.scale_real(0.5);
    dx.add_scaled(alpha, &dy).unwrap();
    rotate_strided(
        0.5,
        0.25,
        StridedMut::new(&mut x, 2, -1, 3).unwrap(),
        StridedMut::new(&mut y, 2, -1, 3).unwrap(),
    )
    .unwrap();
    rotate(0.5, 0.25, &mut dx, &mut dy).unwrap();
    assert_eq!((x, y), (dx, dy));
}

#[test]
fn mutable_strided_iter_stops_at_the_view_endpoint() {
    for (start, stride, expected) in [
        (1, 2, [0, 10, 2, 30, 4, 5, 6]),
        (5, -2, [0, 1, 2, 30, 4, 10, 6]),
    ] {
        let mut data = [0, 1, 2, 3, 4, 5, 6];
        let mut view = StridedMut::new(&mut data, start, stride, 2).unwrap();
        let mut iter = view.iter_mut();
        assert_eq!(iter.len(), 2);
        let first = iter.next().unwrap();
        assert_eq!(iter.len(), 1);
        let second = iter.nth(0).unwrap();
        *first = 10;
        *second = 30;
        assert_eq!(iter.len(), 0);
        assert_eq!(iter.next(), None);
        assert_eq!(data, expected);
    }

    let mut data = [1, 2, 3];
    let mut empty = StridedMut::new(&mut data, 3, -1, 0).unwrap();
    assert_eq!(empty.iter_mut().next(), None);
    let mut single = StridedMut::new(&mut data, 1, isize::MIN, 1).unwrap();
    let mut iter = single.iter_mut();
    assert_eq!(iter.len(), 1);
    assert_eq!(iter.next(), Some(&mut 2));
    assert_eq!(iter.next(), None);

    let mut reverse = StridedMut::new(&mut data, 2, -1, 3).unwrap();
    let mut iter = reverse.iter_mut();
    assert_eq!(iter.nth(1), Some(&mut 2));
    assert_eq!(iter.len(), 1);
    assert_eq!(iter.nth(1), None);
    assert_eq!(iter.len(), 0);
}

#[test]
fn strided_views_accept_empty_boundaries_and_reject_negative_overruns() {
    let mut data = [1, 2, 3];
    let end = data.len();
    assert!(Strided::new(&data, end, -1, 0).unwrap().is_empty());
    assert_eq!(
        StridedMut::new(&mut data, end, -1, 0)
            .unwrap()
            .iter_mut()
            .len(),
        0
    );
    assert_eq!(
        Strided::every(&data, 4)
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        [1]
    );
    assert_eq!(
        Strided::new(&data, 1, -2, 2).unwrap_err(),
        StrideError::OutOfBounds {
            data_len: 3,
            start: 1,
            stride: -2,
            len: 2
        }
    );
}

#[test]
fn complex_level1_dot_products_and_norm() {
    let x = [Complex32::new(1.0, 2.0), Complex32::new(-1.0, 1.0)];
    let y = [Complex32::new(3.0, 1.0), Complex32::new(2.0, -1.0)];

    assert_eq!(x.dot_unconjugated(&y).unwrap(), Complex32::new(0.0, 10.0));
    assert_eq!(x.dot(&y).unwrap(), Complex32::new(2.0, -6.0));
    assert_eq!(x.abs_sum(), 5.0);
    assert_eq!(x.max_abs_index(), Some(0));
    assert!((x.norm() - 7.0_f32.sqrt()).abs() < 1e-6);

    let mut out = [Complex32::default(); 2];
    out.copy_from_slice(&x);
    out.add_scaled(Complex32::new(1.0, 0.0), &y).unwrap();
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
    let mut y_view = StridedMut::new(&mut y, 1, 2, 2).unwrap();
    y_view
        .add_scaled(Complex32::new(1.0, 0.0), &x_view)
        .unwrap();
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
    assert_eq!(x.dot(&x).unwrap(), Complex64::new(5.0, 0.0));
    assert!((x.norm() - 5.0_f64.sqrt()).abs() < 1e-15);
}

#[test]
fn vector_iamax_preserves_first_index_and_nan_behavior() {
    fn check_strides<T: Copy>(values: &[T], padding: T, index: usize)
    where
        for<'a> Strided<'a, T>: Vector,
    {
        for step in [2, 4] {
            let mut data = vec![padding; values.len() * step + 1];
            for (slot, &value) in data[1..].iter_mut().step_by(step).zip(values) {
                *slot = value;
            }
            let view = Strided::new(&data, 1, step as isize, values.len()).unwrap();
            assert_eq!(view.max_abs_index(), Some(index));
            let view = Strided::every(&data[1..], step).unwrap();
            assert_eq!(view.max_abs_index(), Some(index));
        }
    }

    let mut x: Vec<f32> = (0..141).map(|i| (i % 17) as f32).collect();
    x[5] = f32::from_bits(0x7f80_0001);
    x[63] = -f32::INFINITY;
    x[64] = f32::INFINITY;
    let check = |x: &[f32], index| {
        let y: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let cx: Vec<_> = x.iter().map(|&v| Complex32::new(0.0, v)).collect();
        let cy: Vec<_> = y.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        assert_eq!(x.max_abs_index(), Some(index));
        assert_eq!(y.max_abs_index(), Some(index));
        assert_eq!(cx.max_abs_index(), Some(index));
        assert_eq!(cy.max_abs_index(), Some(index));
        assert_eq!(Strided::from_slice(x).max_abs_index(), Some(index));
        assert_eq!(Strided::from_slice(&y).max_abs_index(), Some(index));
        assert_eq!(Strided::from_slice(&cx).max_abs_index(), Some(index));
        assert_eq!(Strided::from_slice(&cy).max_abs_index(), Some(index));
        check_strides(x, f32::INFINITY, index);
        check_strides(&y, f64::INFINITY, index);
        check_strides(&cx, Complex32::new(f32::INFINITY, 0.0), index);
        check_strides(&cy, Complex64::new(f64::INFINITY, 0.0), index);
    };
    check(&x, 63);
    check(&x[..128], 63);
    check(&x[64..], 0);
    x[0] = f32::NAN;
    check(&x, 0);
    x[0] = 0.0;
    x[63] = 0.0;
    x[64] = 0.0;
    x[140] = -32.0;
    check(&x, 140);
}

#[test]
fn vector_complex_and_mixed_reductions_cover_blocks_and_tails() {
    for len in 0..70 {
        let x: Vec<f32> = (0..len).map(|i| (i % 13) as f32 - 6.0).collect();
        let y: Vec<f32> = (0..len).map(|i| (i % 11) as f32 - 5.0).collect();
        let cx: Vec<_> = x
            .iter()
            .zip(&y)
            .map(|(&r, &i)| Complex32::new(r, i))
            .collect();
        let cy: Vec<_> = x
            .iter()
            .zip(&y)
            .map(|(&r, &i)| Complex32::new(i, -r))
            .collect();
        let zx: Vec<_> = cx
            .iter()
            .map(|v| Complex64::new(v.re.into(), v.im.into()))
            .collect();
        let zy: Vec<_> = cy
            .iter()
            .map(|v| Complex64::new(v.re.into(), v.im.into()))
            .collect();
        let sum: f32 = cx.iter().map(|v| v.re.abs() + v.im.abs()).sum();
        let cross: f32 = x.iter().zip(&y).map(|(x, y)| x * y).sum();
        let squares: f32 = x.iter().zip(&y).map(|(x, y)| x * x + y * y).sum();
        let diff: f32 = x.iter().zip(&y).map(|(x, y)| y * y - x * x).sum();
        assert_eq!(cx.abs_sum(), sum);
        assert_eq!(zx.abs_sum(), f64::from(sum));
        assert_eq!(
            cx.dot_unconjugated(&cy).unwrap(),
            Complex32::new(2.0 * cross, diff)
        );
        assert_eq!(
            zx.dot_unconjugated(&zy).unwrap(),
            Complex64::new(2.0 * f64::from(cross), diff.into())
        );
        assert_eq!(cx.dot(&cy).unwrap(), Complex32::new(0.0, -squares));
        assert_eq!(
            zx.dot(&zy).unwrap(),
            Complex64::new(0.0, -f64::from(squares))
        );
        assert_eq!(x.dot_precise(&y).unwrap(), f64::from(cross));
        assert_eq!(x.dot_precise_with_offset(&y, 0.25).unwrap(), cross + 0.25);
        let (sx, sy) = (Strided::from_slice(&x), Strided::every(&y, 1).unwrap());
        assert_eq!(sx.dot(&sy), Ok(cross));
        assert_eq!(sx.dot_precise(&sy), Ok(f64::from(cross)));
        assert_eq!(sx.dot_precise_with_offset(&sy, 0.25), Ok(cross + 0.25));
        let (cx_view, cy_view) = (Strided::from_slice(&cx), Strided::from_slice(&cy));
        let (zx_view, zy_view) = (Strided::from_slice(&zx), Strided::from_slice(&zy));
        assert_eq!(cx_view.dot(&cy_view), cx.dot(&cy));
        assert_eq!(zx_view.dot(&zy_view), zx.dot(&zy));
        assert_eq!(cx_view.dot_unconjugated(&cy_view), cx.dot_unconjugated(&cy));
        assert_eq!(zx_view.dot_unconjugated(&zy_view), zx.dot_unconjugated(&zy));
        assert_eq!(cx_view.abs_sum(), sum);
        assert_eq!(zx_view.norm(), zx.norm());
    }
    let x = [f32::MAX; 33];
    let y = [f32::MAX; 33];
    assert!(x.dot_precise(&y).unwrap().is_finite());
}

#[test]
fn vector_reductions_match_high_precision_reference() {
    let mut state = 1_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((state >> 40) as f32 / (1 << 23) as f32) - 1.0
    };
    let x: Vec<_> = (0..10_003)
        .map(|_| Complex32::new(next(), next()))
        .collect();
    let y: Vec<_> = (0..x.len())
        .map(|_| Complex32::new(next(), next()))
        .collect();
    let expected_asum: f64 = x
        .iter()
        .map(|v| f64::from(v.re.abs()) + f64::from(v.im.abs()))
        .sum();
    assert!((f64::from(x.abs_sum()) - expected_asum).abs() < expected_asum * 1e-6);
    for conjugate in [false, true] {
        let (mut r, mut i) = (0.0, 0.0);
        for (x, y) in x.iter().zip(&y) {
            let (xr, xi, yr, yi) = (
                f64::from(x.re),
                f64::from(x.im),
                f64::from(y.re),
                f64::from(y.im),
            );
            let xi = if conjugate { -xi } else { xi };
            r += xr * yr - xi * yi;
            i += xr * yi + xi * yr;
        }
        let actual = if conjugate {
            x.dot(&y)
        } else {
            x.dot_unconjugated(&y)
        }
        .unwrap();
        assert!((f64::from(actual.re) - r).abs() < 3e-4);
        assert!((f64::from(actual.im) - i).abs() < 3e-4);
    }
}

#[test]
fn vector_api_accepts_arrays_slices_and_vecs() {
    let x = [1.0_f64, 2.0, 3.0];
    let mut y = vec![4.0, 5.0, 6.0];

    assert_eq!(x.dot(&y).unwrap(), 32.0);
    y.add_scaled(2.0, &x).unwrap();
    assert_eq!(y, [6.0, 9.0, 12.0]);

    y.as_mut_slice().scale(0.5);
    assert_eq!(y, [3.0, 4.5, 6.0]);
}

#[test]
fn strided_views_can_be_reused_and_accept_shorter_lived_sources() {
    let mut y = [4.0_f32, 0.0, 6.0, 0.0];
    let mut y_view = StridedMut::every(&mut y, 2).unwrap();
    {
        let x = [1.0_f32, 99.0, 3.0, 99.0];
        let x_view = Strided::every(&x, 2).unwrap();
        y_view.add_scaled(2.0, &x_view).unwrap();
        assert_eq!(y_view.as_view().dot(&x_view).unwrap(), 42.0);
    }

    y_view.scale(0.5);
    assert_eq!(y, [3.0, 0.0, 6.0, 0.0]);
    assert!(matches!(
        Strided::every(&y, 0),
        Err(StrideError::ZeroStride)
    ));
    assert_eq!(Strided::every(&y[..0], 2).unwrap().len(), 0);
    assert_eq!(Strided::every(&y[..3], 2).unwrap().len(), 2);
}

#[test]
fn complex_single_dot_cancels_large_products_before_they_overflow_the_sum() {
    let x = [Complex32::new(1.0e19, 1.0e19); 64];
    let y = [Complex32::new(1.0e19, -1.0e19); 64];
    let dot = x.dot(&y).unwrap();
    assert_eq!(dot.re, 0.0);
    assert!(dot.im.is_infinite() && dot.im < 0.0);
}

#[test]
fn complex_single_dot_matches_widened_accumulation_with_tails_and_cancellation() {
    let x: Vec<_> = (0..257)
        .map(|i| Complex32::new((i % 11) as f32 - 5., (i % 13) as f32 / 7.))
        .collect();
    let y: Vec<_> = (0..257)
        .map(|i| Complex32::new((i % 7) as f32 / 3., (i % 5) as f32 - 2.))
        .collect();
    for len in [0, 1, 7, 8, 15, 16, 17, 64, 129, 257] {
        let (x, y) = (&x[..len], &y[..len]);
        for (actual, sign) in [
            (x.dot(y).unwrap(), -1.),
            (x.dot_unconjugated(y).unwrap(), 1.),
        ] {
            let (re, im) = x.iter().zip(y).fold((0., 0.), |(re, im), (x, y)| {
                let (xr, xi) = (f64::from(x.re), sign * f64::from(x.im));
                let (yr, yi) = (f64::from(y.re), f64::from(y.im));
                (re + (xr * yr - xi * yi), im + (xr * yi + xi * yr))
            });
            assert!((f64::from(actual.re) - re).abs() <= 2e-5);
            assert!((f64::from(actual.im) - im).abs() <= 2e-5);
        }
    }

    let mut x = [Complex32::new(1., 1.); 65];
    let y = [Complex32::new(1., 1.); 65];
    x[12].re = f32::INFINITY;
    assert_eq!(
        x.dot(&y).unwrap(),
        Complex32::new(f32::INFINITY, f32::INFINITY)
    );
    assert_eq!(
        x.dot_unconjugated(&y).unwrap(),
        Complex32::new(f32::INFINITY, f32::INFINITY)
    );
    x[12].re = f32::NAN;
    for dot in [x.dot(&y).unwrap(), x.dot_unconjugated(&y).unwrap()] {
        assert!(dot.re.is_nan() && dot.im.is_nan());
    }
}

#[test]
fn complex_double_dot_cancels_large_products_before_they_overflow_the_sum() {
    let x = [Complex64::new(1.0e154, 1.0e154); 65];
    let y = [Complex64::new(1.0e154, -1.0e154); 65];
    let dot = x.dot(&y).unwrap();
    assert_eq!(dot.re, 0.0);
    assert_eq!(dot.im, f64::NEG_INFINITY);
    let dot = x.dot_unconjugated(&y).unwrap();
    assert_eq!(dot.re, f64::INFINITY);
    assert_eq!(dot.im, 0.0);
}

#[test]
fn contiguous_complex_norm_and_self_dot_handle_extreme_components() {
    macro_rules! check {
        ($complex:ident, $real:ty) => {{
            let z = $complex::new;
            let tiny = <$real>::from_bits(1);
            let huge = <$real>::MAX / 8.0;
            assert_eq!([z(tiny, 0.0); 4].norm(), 2.0 * tiny);
            assert_eq!([z(huge, 0.0); 4].norm(), 2.0 * huge);

            let mut x = [z(3.0, 4.0); 41];
            assert_eq!(x.dot(&x).unwrap(), z(41.0 * 25.0, 0.0));

            x[7] = z(0.0, <$real>::INFINITY);
            x[8] = z(<$real>::NAN, 0.0);
            assert_eq!(x.norm(), <$real>::INFINITY);
            x.swap(7, 8);
            assert!(x.norm().is_nan());

            x.fill(z(huge, huge));
            let dot = x.dot(&x).unwrap();
            assert_eq!(dot.re, <$real>::INFINITY);
            assert!(dot.im.is_nan());
        }};
    }
    check!(Complex32, f32);
    check!(Complex64, f64);
}

#[test]
fn real_abs_sum_handles_unaligned_vectors_tails_and_nonfinite_values() {
    for n in [0, 7, 8, 9, 15, 16, 17, 31, 32, 33, 129, 16_387] {
        let mut y: Vec<_> = (0..n + 1).map(|i| (i % 15) as f64 - 7.0).collect();
        let mut x: Vec<_> = y.iter().map(|&v| v as f32).collect();
        let expected = y[1..].iter().map(|v| v.abs()).sum::<f64>();
        assert_eq!(x[1..].abs_sum(), expected as f32);
        assert_eq!(y[1..].abs_sum(), expected);
        if n != 0 {
            x[n] = f32::NEG_INFINITY;
            y[n] = f64::NEG_INFINITY;
            assert_eq!(x[1..].abs_sum(), f32::INFINITY);
            assert_eq!(y[1..].abs_sum(), f64::INFINITY);
            x[n / 2 + 1] = f32::NAN;
            y[n / 2 + 1] = f64::NAN;
            assert!(x[1..].abs_sum().is_nan());
            assert!(y[1..].abs_sum().is_nan());
        }
    }
}

#[test]
fn complex_givens_handles_normal_and_extreme_scales() {
    macro_rules! check {
        ($complex:ident, $real:ty) => {{
            for k in [1.0, <$real>::MIN_POSITIVE, <$real>::MAX / 16.0] {
                let a = blas_rust::$complex::new(3.0 * k, 4.0 * k);
                let b = blas_rust::$complex::new(0.0, 12.0 * k);
                let rotation = blas_rust::rotation::givens(a, b);
                let tolerance = 8.0 * <$real>::EPSILON;
                assert!((rotation.r.re / k - 7.8).abs() <= tolerance * 8.0);
                assert!((rotation.r.im / k - 10.4).abs() <= tolerance * 11.0);
                assert!((rotation.c - 5.0 / 13.0).abs() <= tolerance);
                assert!((rotation.s.re - 9.6 / 13.0).abs() <= tolerance);
                assert!((rotation.s.im + 7.2 / 13.0).abs() <= tolerance);
            }
            let a = blas_rust::$complex::new(-1.0, 2.0);
            let zero = blas_rust::$complex::new(0.0, 0.0);
            let rotation = blas_rust::rotation::givens(a, zero);
            assert_eq!(rotation.r, a);
            assert_eq!(rotation.c, 1.0);
            assert_eq!(rotation.s, zero);
        }};
    }
    check!(Complex32, f32);
    check!(Complex64, f64);
}

#[test]
fn modified_givens_returns_zero_for_nonfinite_inputs() {
    use blas_rust::rotation::{modified_givens, ModifiedRotation, RotmgResult};

    macro_rules! check {
        ($scalar:ty) => {{
            let zero = RotmgResult {
                d1: 0.0,
                d2: 0.0,
                x1: 0.0,
                rotation: ModifiedRotation {
                    h11: 0.0,
                    h12: 0.0,
                    h21: 0.0,
                    h22: 0.0,
                },
            };
            for value in [<$scalar>::NAN, <$scalar>::INFINITY, <$scalar>::NEG_INFINITY] {
                for index in 0..4 {
                    let mut args = [1.0; 4];
                    args[index] = value;
                    let [d1, d2, x1, y1] = args;
                    assert_eq!(modified_givens(d1, d2, x1, y1), zero);
                }
            }
        }};
    }

    check!(f32);
    check!(f64);
}

#[test]
fn long_complex_dots_retain_small_terms_between_large_opposites() {
    let n = 131073;
    let mut x = vec![Complex32::default(); n];
    x[0] = Complex32::new(1e9, -1e9);
    x[n - 1] = -x[0];
    x[65536..98304].fill(Complex32::new(1., -1.));
    let y = vec![Complex32::new(1., 0.); n];
    assert_eq!(
        x.dot_unconjugated(&y).unwrap(),
        Complex32::new(32768., -32768.)
    );
    assert_eq!(x.dot(&y).unwrap(), Complex32::new(32768., 32768.));
}

#[test]
fn strided_complex_norm_skips_padding_and_preserves_logical_order() {
    macro_rules! check {
        ($complex:ident, $real:ty) => {{
            let z = $complex::new;
            let mut x = [z(<$real>::NAN, 0.0); 70];
            for i in 0..17 {
                x[1 + 4 * i] = z(i as $real, -3.0);
            }
            for n in 4..=17 {
                for (start, stride) in [(1, 4), (1 + 4 * (n - 1), -4)] {
                    let view = Strided::new(&x, start, stride, n).unwrap();
                    assert_eq!(view.norm(), view.iter().copied().collect::<Vec<_>>().norm());
                }
            }
            x[1].re = <$real>::INFINITY;
            x[65].im = <$real>::NAN;
            assert_eq!(
                Strided::new(&x, 1, 4, 17).unwrap().norm(),
                <$real>::INFINITY
            );
            assert!(Strided::new(&x, 65, -4, 17).unwrap().norm().is_nan());
            for value in [<$real>::from_bits(1), <$real>::MAX / 8.0] {
                x.fill(z(value, 0.0));
                assert_eq!(Strided::every(&x[..8], 2).unwrap().norm(), 2.0 * value);
            }
        }};
    }
    check!(Complex32, f32);
    check!(Complex64, f64);
}
