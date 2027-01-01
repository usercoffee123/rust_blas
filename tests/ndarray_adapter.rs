#![cfg(feature = "ndarray")]

use blas_rust::{
    lapack::LapackError,
    ndarray_adapter::{CopyPolicy, NdarrayError, NdarrayWorkspace},
    Complex64, GemmOptions, Transpose, Triangle,
};
use ndarray::{arr2, s, Array2, ShapeBuilder};

fn layout<T: Copy>(array: &Array2<T>, column: bool) -> Array2<T> {
    if column {
        Array2::from_shape_fn(array.dim().f(), |ij| array[ij])
    } else {
        array.clone()
    }
}

#[test]
fn owned_lu_factors_each_layout_once_and_reuses_rhs_layout_policy() {
    let a = arr2(&[[0., 2.], [1., 3.]]);
    let column = layout(&a, true);
    let mut padded = Array2::from_elem((2, 4), -1.);
    padded.slice_mut(s![.., ..;2]).assign(&a);
    let mut reject = NdarrayWorkspace::portable();
    let mut allow = NdarrayWorkspace::portable().with_copy_policy(CopyPolicy::Allow);
    let rhs = arr2(&[[4., 8.], [7., 15.]]);
    let expected = arr2(&[[1., 3.], [2., 4.]]);

    for input in [a.view(), column.view(), padded.slice(s![.., ..;2])] {
        let lu = reject.lu_factor(input).unwrap();
        for order in [false, true] {
            let mut b = layout(&rhs, order);
            reject.solve_factored_in_place(&lu, b.view_mut()).unwrap();
            assert_eq!(b, expected);
        }
        let mut b = Array2::from_elem((2, 4), 99.);
        b.slice_mut(s![.., ..;2]).assign(&rhs);
        let original = b.clone();
        assert_eq!(
            reject.solve_factored_in_place(&lu, b.slice_mut(s![.., ..;2])),
            Err(NdarrayError::CopyRequired { operand: "b" })
        );
        assert_eq!(b, original);
        allow
            .solve_factored_in_place(&lu, b.slice_mut(s![.., ..;2]))
            .unwrap();
        assert_eq!(b, arr2(&[[1., 99., 3., 99.], [2., 99., 4., 99.]]));
        assert_eq!(
            reject.solve_factored_in_place(&lu, b.slice_mut(s![..1, ..])),
            Err(NdarrayError::Lapack(LapackError::RhsRowMismatch {
                expected: 2,
                actual: 1
            }))
        );
    }
    assert_eq!(
        reject
            .lu_factor(arr2(&[[1., 2.], [2., 4.]]).view())
            .unwrap_err(),
        NdarrayError::Lapack(LapackError::Singular { index: 1 })
    );
}

#[test]
fn owned_cholesky_accepts_strided_coefficients_and_obeys_rhs_copy_policy() {
    let a = arr2(&[[4., 99., 2., 99.], [f64::NAN, 99., 5., 99.]]);
    let rhs = arr2(&[[8., 10.], [12., 9.]]);
    let mut reject = NdarrayWorkspace::portable();
    let factor = reject
        .cholesky_factor(Triangle::Upper, a.slice(s![.., ..;2]))
        .unwrap();

    let mut b = layout(&rhs, true);
    reject
        .solve_cholesky_in_place(&factor, b.view_mut())
        .unwrap();
    assert_eq!(b, arr2(&[[1., 2.], [2., 1.]]));

    let mut padded = arr2(&[[8., 99., 10., 99.], [12., 99., 9., 99.]]);
    let original = padded.clone();
    assert_eq!(
        reject.solve_cholesky_in_place(&factor, padded.slice_mut(s![.., ..;2])),
        Err(NdarrayError::CopyRequired { operand: "b" })
    );
    assert_eq!(padded, original);
    let mut allow = reject.with_copy_policy(CopyPolicy::Allow);
    allow
        .solve_cholesky_in_place(&factor, padded.slice_mut(s![.., ..;2]))
        .unwrap();
    assert_eq!(padded, arr2(&[[1., 99., 2., 99.], [2., 99., 1., 99.]]));
}

#[test]
fn compact_gemm_needs_no_copy_in_either_order_with_transposes() {
    let mut workspace = NdarrayWorkspace::portable();
    let a = arr2(&[[1., 2., 3.], [4., 5., 6.]]);
    let b = arr2(&[[1., 2.], [3., 4.], [5., 6.]]);
    let expected = arr2(&[[43., 55.], [97., 127.]]);
    for mask in 0..32 {
        let transpose_a = mask & 1 != 0;
        let transpose_b = mask & 2 != 0;
        let a = if transpose_a {
            a.t().to_owned()
        } else {
            a.clone()
        };
        let b = if transpose_b {
            b.t().to_owned()
        } else {
            b.clone()
        };
        let a = layout(&a.as_standard_layout().into_owned(), mask & 4 != 0);
        let b = layout(&b.as_standard_layout().into_owned(), mask & 8 != 0);
        let mut out = layout(&Array2::ones((2, 2)), mask & 16 != 0);
        workspace
            .mul_mat_into_with(
                a.view(),
                b.view(),
                out.view_mut(),
                GemmOptions {
                    alpha: 2.,
                    beta: -1.,
                    op_a: if transpose_a {
                        Transpose::Transpose
                    } else {
                        Transpose::None
                    },
                    op_b: if transpose_b {
                        Transpose::Transpose
                    } else {
                        Transpose::None
                    },
                },
            )
            .unwrap();
        assert_eq!(out, expected, "layout mask {mask}");
    }
}

#[test]
fn complex_gemm_rejects_conjugate_only_storage_or_stages_it_explicitly() {
    let mut workspace = NdarrayWorkspace::portable();
    let a = arr2(&[
        [Complex64::new(1., 2.), Complex64::new(-2., 3.)],
        [Complex64::new(3., -1.), Complex64::new(1., 4.)],
    ]);
    let b: Array2<Complex64> = Array2::from_shape_fn((2, 2), |(i, j)| {
        Complex64::new(if i == j { 1. } else { 0. }, 0.)
    });
    let a = layout(&a, true);
    let sentinel = Complex64::new(42., -1.);
    let mut out = Array2::from_elem((2, 2), sentinel);
    let options = GemmOptions {
        op_a: Transpose::ConjugateTranspose,
        ..Default::default()
    };
    assert_eq!(
        workspace.mul_mat_into_with(a.view(), b.view(), out.view_mut(), options),
        Err(NdarrayError::CopyRequired { operand: "a" }),
    );
    assert!(out.iter().all(|&element| element == sentinel));

    let mut workspace = workspace.with_copy_policy(CopyPolicy::Allow);
    workspace
        .mul_mat_into_with(a.view(), b.view(), out.view_mut(), options)
        .unwrap();
    let expected = a
        .t()
        .mapv(|element| Complex64::new(element.re, -element.im));
    assert_eq!(out, expected);

    // A column-major output changes which input orientations can be borrowed.
    let mut out = layout(&Array2::from_elem((2, 2), sentinel), true);
    NdarrayWorkspace::portable()
        .mul_mat_into_with(a.view(), b.view(), out.view_mut(), options)
        .unwrap();
    assert_eq!(out, expected);
}

#[test]
fn strided_gemm_preserves_padding_and_overwrites_nan_with_zero_beta() {
    let a = arr2(&[[1., 2.], [3., 4.]]);
    let b = arr2(&[[1., 0.], [0., 1.]]);
    let mut out = arr2(&[
        [f64::NAN, 71., f64::NAN, 72.],
        [f64::NAN, 73., f64::NAN, 74.],
    ]);
    let initial = out.clone();
    let mut workspace = NdarrayWorkspace::portable();
    // Reversing a compact array still produces a layout that requires packing.
    assert_eq!(
        workspace.mul_mat_into(
            a.slice(s![..;-1, ..]),
            b.view(),
            out.slice_mut(s![..;-1, ..;2])
        ),
        Err(NdarrayError::CopyRequired { operand: "a" }),
    );
    for (&got, &was) in out.iter().zip(initial.iter()) {
        assert!(got == was || (got.is_nan() && was.is_nan()));
    }
    let mut workspace = workspace.with_copy_policy(CopyPolicy::Allow);
    workspace
        .mul_mat_into(
            a.slice(s![..;-1, ..]),
            b.view(),
            out.slice_mut(s![..;-1, ..;2]),
        )
        .unwrap();
    assert_eq!(out, arr2(&[[1., 71., 2., 72.], [3., 73., 4., 74.]]));
}

#[test]
fn packed_gemm_reads_scaled_output_and_preserves_padding_of_offset_views() {
    let z = Complex64::new;
    let a = arr2(&[[z(1., 2.), z(-1., 1.)], [z(3., -1.), z(2., 0.)]]);
    let b = arr2(&[[z(2., 0.), z(3., 1.)], [z(1., -1.), z(-1., 2.)]]);
    let sentinel = z(41., -6.);
    let mut a_storage = Array2::from_elem((4, 5), sentinel);
    let mut b_storage = Array2::from_elem((4, 6), sentinel);
    a_storage.slice_mut(s![1..3, 1..3]).assign(&a);
    b_storage.slice_mut(s![1..3, 1..5;2]).assign(&b);
    let mut out = Array2::from_elem((4, 5), sentinel);
    let mut expected = out.clone();
    let options = GemmOptions {
        alpha: z(2., -1.),
        beta: z(-1., 1.),
        op_a: Transpose::ConjugateTranspose,
        op_b: Transpose::None,
    };
    let mut workspace = NdarrayWorkspace::portable();
    assert_eq!(
        workspace.mul_mat_into_with(a.view(), b.view(), out.slice_mut(s![1..3, 1..3]), options,),
        Err(NdarrayError::CopyRequired { operand: "out" }),
    );
    assert_eq!(out, expected);

    let mut workspace = workspace.with_copy_policy(CopyPolicy::Allow);
    for _ in 0..2 {
        workspace
            .mul_mat_into_with(
                a_storage.slice(s![1..3, 1..3]),
                b_storage.slice(s![1..3, 1..5;2]),
                out.slice_mut(s![1..3, 1..3]),
                options,
            )
            .unwrap();
        for i in 0..2 {
            for j in 0..2 {
                let dot = a[(0, i)].conj() * b[(0, j)] + a[(1, i)].conj() * b[(1, j)];
                let entry = &mut expected[(1 + i, 1 + j)];
                *entry = options.alpha * dot + options.beta * *entry;
            }
        }
        assert_eq!(out, expected);
    }
}

#[test]
fn packed_lu_can_be_reused_and_rejection_preserves_all_operands() {
    let mut factor = layout(&arr2(&[[2., 1.], [1., 3.]]), true);
    let mut b = arr2(&[[4., 123., 5., 124.], [7., 125., 10., 126.]]);
    let mut pivots = [77; 2];
    let mut workspace = NdarrayWorkspace::portable();
    assert_eq!(
        workspace.gesv(factor.view_mut(), &mut pivots, b.slice_mut(s![.., ..;2])),
        Err(NdarrayError::CopyRequired { operand: "a" }),
    );
    assert_eq!(factor, arr2(&[[2., 1.], [1., 3.]]));
    assert_eq!(pivots, [77; 2]);
    assert_eq!(b, arr2(&[[4., 123., 5., 124.], [7., 125., 10., 126.]]));

    let mut workspace = workspace.with_copy_policy(CopyPolicy::Allow);
    workspace.getrf(factor.view_mut(), &mut pivots).unwrap();
    workspace
        .getrs(
            Transpose::None,
            factor.view(),
            &pivots,
            b.slice_mut(s![.., ..;2]),
        )
        .unwrap();
    assert_eq!(b, arr2(&[[1., 123., 1., 124.], [2., 125., 3., 126.]]));
    let mut other = arr2(&[[3.], [4.]]);
    workspace
        .getrs(Transpose::None, factor.view(), &pivots, other.view_mut())
        .unwrap();
    assert_eq!(other, arr2(&[[1.], [1.]]));
}

#[test]
fn column_major_complex_cholesky_borrows_storage_and_preserves_other_triangle() {
    let sentinel = Complex64::new(23., 34.);
    let mut a = layout(
        &arr2(&[
            [Complex64::new(4., 0.), sentinel],
            [Complex64::new(2., 2.), Complex64::new(6., 0.)],
        ]),
        true,
    );
    let mut workspace = NdarrayWorkspace::portable();
    workspace.potrf(Triangle::Lower, a.view_mut()).unwrap();
    assert_eq!(
        a,
        arr2(&[
            [Complex64::new(2., 0.), sentinel],
            [Complex64::new(1., 1.), Complex64::new(2., 0.)],
        ])
    );
}

#[test]
fn column_major_complex_cholesky_factors_solve_without_packing() {
    let c = Complex64::new;
    let a = arr2(&[[c(4., 0.), c(2., -2.)], [c(2., 2.), c(6., 0.)]]);
    let expected = arr2(&[[c(1., 1.), c(2., 0.)], [c(2., -1.), c(0., 1.)]]);
    let rhs = arr2(&[[c(6., -2.), c(10., 2.)], [c(12., -2.), c(4., 10.)]]);
    let mut work = NdarrayWorkspace::portable();
    for triangle in [Triangle::Lower, Triangle::Upper] {
        let mut factor = layout(&a, true);
        work.potrf(triangle, factor.view_mut()).unwrap();
        for column_major in [false, true] {
            let mut b = layout(&rhs, column_major);
            work.potrs(triangle, factor.view(), b.view_mut()).unwrap();
            for (&actual, &expected) in b.iter().zip(expected.iter()) {
                let error = actual - expected;
                assert!(error.re.hypot(error.im) < 1e-12);
            }
        }
        factor[(0, 0)] = c(0., 0.);
        let mut b = rhs.clone();
        assert_eq!(
            work.potrs(triangle, factor.view(), b.view_mut()),
            Err(NdarrayError::Lapack(
                blas_rust::lapack::LapackError::NotPositiveDefinite { index: 0 }
            ))
        );
        assert_eq!(b, rhs);
    }
}

#[test]
fn array_products_and_owned_solves_can_be_composed() {
    let a = layout(&arr2(&[[2.0_f64, 0.], [1., 3.]]), true);
    let x = arr2(&[[1., 2.], [3., 4.]]);
    let mut work = NdarrayWorkspace::portable();
    let b = work.matmul(a.view(), x.view()).unwrap();
    let x_reversed = work.solve(a.view(), b.slice(s![.., ..;-1])).unwrap();
    assert_eq!(x_reversed, x.slice(s![.., ..;-1]));
    assert_eq!(
        work.solve(a.view(), b.slice(s![..1, ..])),
        Err(NdarrayError::Lapack(
            blas_rust::lapack::LapackError::RhsRowMismatch {
                expected: 2,
                actual: 1,
            }
        ))
    );
}

#[test]
fn qr_and_least_squares_work_on_borrowed_view_outputs() {
    let mut workspace = NdarrayWorkspace::portable().with_copy_policy(CopyPolicy::Allow);
    let matrix = arr2(&[[1., 0.], [0., 1.], [1., 1.]]);
    let mut factors = layout(&matrix, true);
    let mut tau = [0.; 2];
    workspace.geqrf(factors.view_mut(), &mut tau).unwrap();
    let r = arr2(&[[factors[[0, 0]], factors[[0, 1]]], [0., factors[[1, 1]]]]);
    workspace.form_q(factors.view_mut(), &tau).unwrap();
    let mut reconstruction = Array2::zeros((3, 2));
    workspace
        .mul_mat_into(factors.view(), r.view(), reconstruction.view_mut())
        .unwrap();
    for (&got, &expected) in reconstruction.iter().zip(matrix.iter()) {
        let error: f64 = got - expected;
        assert!(error.abs() < 1e-12);
    }

    let mut factors = layout(&matrix, true);
    let mut rhs = arr2(&[[2.], [-1.], [1.]]);
    workspace
        .gels(Transpose::None, factors.view_mut(), rhs.view_mut())
        .unwrap();
    assert!((rhs[[0, 0]] - 2.).abs() < 1e-12);
    assert!((rhs[[1, 0]] + 1.).abs() < 1e-12);
}

#[test]
fn svd_checks_all_copy_policies_before_writing_and_preserves_padding() {
    let matrix = arr2(&[[3., 0.], [0., 2.]]);
    let mut u: Array2<f64> = Array2::from_elem((2, 2), f64::NAN);
    let mut vh = arr2(&[[f64::NAN, 33., f64::NAN], [f64::NAN, 34., f64::NAN]]);
    let mut singular = [123.; 2];
    let mut workspace = NdarrayWorkspace::portable();
    assert_eq!(
        workspace.gesvd(
            matrix.view(),
            &mut singular,
            Some(u.view_mut()),
            Some(vh.slice_mut(s![.., ..;2])),
        ),
        Err(NdarrayError::CopyRequired { operand: "vh" }),
    );
    assert_eq!(singular, [123.; 2]);
    assert!(u.iter().all(|element| element.is_nan()));

    let mut workspace = workspace.with_copy_policy(CopyPolicy::Allow);
    workspace
        .gesvd(
            matrix.view(),
            &mut singular,
            Some(u.view_mut()),
            Some(vh.slice_mut(s![.., ..;2])),
        )
        .unwrap();
    assert_eq!(singular, [3., 2.]);
    assert!(u.iter().all(|element| element.is_finite()));
    assert!(vh
        .slice(s![.., ..;2])
        .iter()
        .all(|element| element.is_finite()));
    assert_eq!(vh.column(1).to_vec(), vec![33., 34.]);
}

#[test]
fn compact_column_major_right_hand_sides_can_reuse_factors_without_packing() {
    let mut workspace = NdarrayWorkspace::portable();
    let mut lu = arr2(&[[2., 1.], [1., 3.]]);
    let mut pivots = [0; 2];
    workspace.getrf(lu.view_mut(), &mut pivots).unwrap();
    let mut b = layout(&arr2(&[[4., 5.], [7., 10.]]), true);
    workspace
        .getrs(Transpose::None, lu.view(), &pivots, b.view_mut())
        .unwrap();
    assert_eq!(b, arr2(&[[1., 1.], [2., 3.]]));

    let mut factor = layout(&arr2(&[[4., 9.], [0., 16.]]), true);
    workspace.potrf(Triangle::Lower, factor.view_mut()).unwrap();
    let mut b = layout(&arr2(&[[8., 12.], [16., 32.]]), true);
    workspace
        .potrs(Triangle::Lower, factor.view(), b.view_mut())
        .unwrap();
    assert_eq!(b, arr2(&[[2., 3.], [1., 2.]]));
    assert_eq!(factor, arr2(&[[2., 9.], [0., 4.]]));
}

#[test]
fn empty_inner_dimension_only_scales_the_output() {
    let a = Array2::<f64>::zeros((2, 0));
    let b = Array2::<f64>::zeros((0, 3));
    let mut output = Array2::from_elem((2, 3).f(), 4.);
    NdarrayWorkspace::portable()
        .mul_mat_into_with(
            a.view(),
            b.view(),
            output.view_mut(),
            GemmOptions {
                beta: 0.5,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(output, Array2::from_elem((2, 3), 2.));
}

#[test]
fn packed_singular_lu_returns_partial_factors_and_preserves_rhs() {
    use blas_rust::lapack::LapackError;

    let a = arr2(&[[1., 2.], [2., 4.]]);
    let mut direct = a.clone();
    let mut packed = layout(&a, true);
    let mut direct_pivots = [usize::MAX; 2];
    let mut packed_pivots = [usize::MAX; 2];
    let mut rhs = layout(&arr2(&[[8., 6.], [7., 9.]]), true);
    let original_rhs = rhs.clone();
    let mut workspace = NdarrayWorkspace::portable().with_copy_policy(CopyPolicy::Allow);
    let err = Err(NdarrayError::Lapack(LapackError::Singular { index: 1 }));
    assert_eq!(workspace.getrf(direct.view_mut(), &mut direct_pivots), err);
    assert_eq!(
        workspace.gesv(packed.view_mut(), &mut packed_pivots, rhs.view_mut()),
        err
    );
    assert_eq!(packed, direct);
    assert_eq!(packed_pivots, direct_pivots);
    assert_eq!(rhs, original_rhs);
}

#[test]
fn vector_solves_preserve_inputs_and_reuse_both_factor_types() {
    use blas_rust::ndarray_adapter::solve_vec;
    use ndarray::array;

    let a = array![[2.0_f64, 1.], [1., 3.]];
    let b = array![7., 99., 4.];
    assert_eq!(
        solve_vec(a.t(), b.slice(s![..;-2])).unwrap(),
        array![1., 2.]
    );
    assert_eq!(b, array![7., 99., 4.]);

    let mut work = NdarrayWorkspace::portable();
    let lu = work.lu_factor(a.view()).unwrap();
    let chol = work.cholesky_factor(Triangle::Lower, a.view()).unwrap();
    let mut rhs = b.clone();
    assert_eq!(
        work.solve_factored_vec_in_place(&lu, rhs.slice_mut(s![..;-2])),
        Err(NdarrayError::CopyRequired { operand: "b" })
    );
    assert_eq!(rhs, b);
    let mut work = work.with_copy_policy(CopyPolicy::Allow);
    work.solve_factored_vec_in_place(&lu, rhs.slice_mut(s![..;-2]))
        .unwrap();
    assert_eq!(rhs, array![2., 99., 1.]);
    rhs.assign(&b);
    work.solve_cholesky_vec_in_place(&chol, rhs.slice_mut(s![..;-2]))
        .unwrap();
    assert!((rhs[0] - 2.).abs() < 1e-12 && (rhs[2] - 1.).abs() < 1e-12);
    assert_eq!(rhs[1], 99.);
    let mut other = array![5., 5.];
    work.solve_factored_vec_in_place(&lu, other.view_mut())
        .unwrap();
    assert_eq!(other, array![2., 1.]);
}

#[test]
fn vector_solves_handle_empty_singular_and_mismatched_inputs() {
    use ndarray::{array, Array1};

    let mut work = NdarrayWorkspace::<f64>::portable();
    let empty = Array1::zeros(0);
    assert_eq!(
        work.solve_vec(Array2::zeros((0, 0)).view(), empty.view())
            .unwrap(),
        empty
    );
    let a = array![[1., 2.], [2., 4.]];
    assert_eq!(
        work.solve_vec(a.view(), array![1., 1.].view()),
        Err(NdarrayError::Lapack(LapackError::Singular { index: 1 }))
    );
    let lu = work.lu_factor(Array2::eye(2).view()).unwrap();
    let mut b = array![7.];
    assert_eq!(
        work.solve_factored_vec_in_place(&lu, b.view_mut()),
        Err(NdarrayError::Lapack(LapackError::RhsRowMismatch {
            expected: 2,
            actual: 1
        }))
    );
    assert_eq!(b, array![7.]);
}
