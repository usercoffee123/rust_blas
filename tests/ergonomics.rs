use blas_rust::{
    Complex32, GemmBackend, GemmOptions, GemmWorkspace, GemvOptions, MatrixError, MatrixMut,
    MatrixRef, OperationError, Transpose,
};

#[test]
fn dense_gemm_infers_output_and_only_changes_its_prefix() {
    let a = MatrixRef::new(&[1.0_f64, 2., 3., 4., 5., 6.], 2, 3).unwrap();
    let b = MatrixRef::new(&[1., 0., 0., 0., 1., 0.], 2, 3).unwrap();
    let mut out = vec![1.; 5];
    let options = GemmOptions {
        op_b: Transpose::Transpose,
        alpha: 2.,
        beta: 1.,
        ..Default::default()
    };

    let mut too_short = [9.; 3];
    assert_eq!(
        a.mul_mat_into_with(b, &mut too_short[..], options),
        Err(OperationError::Matrix(MatrixError::InvalidLayout))
    );
    assert_eq!(too_short, [9.; 3]);
    let mut ws = GemmWorkspace::new();
    ws.mul_mat_into_with(a, b, &mut out, options).unwrap();
    assert_eq!(out, [3., 5., 9., 11., 1.]);

    let a_data = [Complex32::new(1., 2.)];
    let b_data = [Complex32::new(3., -1.)];
    let a = MatrixRef::new(&a_data, 1, 1).unwrap();
    let b = MatrixRef::new(&b_data, 1, 1).unwrap();
    let mut out = [Complex32::new(0., 0.)];
    assert_eq!(ws.mul_mat_into(a, b, &mut out), Ok(GemmBackend::Portable));
    assert_eq!(out, [Complex32::new(5., 5.)]);
}

#[test]
fn named_options_use_effective_shapes_and_preserve_output_on_errors() {
    let a = MatrixRef::new(&[1.0_f64, 2., 3., 4., 5., 6.], 2, 3).unwrap();
    let b = MatrixRef::new(&[1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1.], 4, 3).unwrap();
    let mut c = [1.; 8];
    let opts = GemmOptions {
        op_b: Transpose::Transpose,
        alpha: 2.,
        beta: 1.,
        ..Default::default()
    };
    assert_eq!(
        a.mul_mat_into_with(b, MatrixMut::new(&mut c, 4, 2).unwrap(), opts),
        Err(OperationError::OutputShape {
            expected: (2, 4),
            actual: (4, 2)
        })
    );
    assert_eq!(
        a.mul_mat_into_with(
            b,
            MatrixMut::new(&mut c, 2, 4).unwrap(),
            GemmOptions::default()
        ),
        Err(OperationError::InnerDimension {
            a_cols: 3,
            b_rows: 4
        })
    );
    assert_eq!(c, [1.; 8]);
    a.mul_mat_into_with(b, MatrixMut::new(&mut c, 2, 4).unwrap(), opts)
        .unwrap();
    assert_eq!(c, [3., 5., 7., 13., 9., 11., 13., 31.]);

    let mut y = [1.; 3];
    let opts = GemvOptions {
        op: Transpose::Transpose,
        beta: 1.,
        ..Default::default()
    };
    assert_eq!(
        a.mul_vec_into_with(&[1.], &mut y, opts),
        Err(OperationError::VectorLength {
            operand: "x",
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(y, [1.; 3]);
    a.mul_vec_into_with(&[1., 2.], &mut y, opts).unwrap();
    assert_eq!(y, [10., 13., 16.]);
}

#[test]
fn matrix_methods_and_workspace_agree_on_gemm_output_validation() {
    let a = MatrixRef::new(&[1.0_f32; 6], 2, 3).unwrap();
    let b = MatrixRef::new(&[2.0_f32; 12], 4, 3).unwrap();
    assert_eq!(a.shape(), (2, 3));
    assert_eq!(b.shape(), (4, 3));

    let mut workspace = GemmWorkspace::portable();
    let mut output = [7.; 8];
    let mut too_short = [9.; 1];
    let options = GemmOptions::default();
    let invalid_layout = OperationError::Matrix(MatrixError::InvalidLayout);
    assert_eq!(
        a.mul_mat_into_with(b, &mut too_short, options),
        Err(invalid_layout)
    );
    assert_eq!(
        workspace.mul_mat_into_with(a, b, &mut too_short, options),
        Err(invalid_layout)
    );
    let view = MatrixMut::new(&mut output, 4, 2).unwrap();
    assert_eq!(view.shape(), (4, 2));
    let inner_dimension = OperationError::InnerDimension {
        a_cols: 3,
        b_rows: 4,
    };
    assert_eq!(workspace.mul_mat_into(a, b, view), Err(inner_dimension));

    let options = GemmOptions {
        op_b: Transpose::Transpose,
        ..options
    };
    let view = MatrixMut::new(&mut output, 4, 2).unwrap();
    assert_eq!(
        workspace.mul_mat_into_with(a, b, view, options),
        Err(OperationError::OutputShape {
            expected: (2, 4),
            actual: (4, 2)
        })
    );
    assert_eq!(output, [7.; 8]);
    assert_eq!(too_short, [9.]);
}

#[test]
fn workspace_reports_backend_and_handles_padded_views() {
    let a = MatrixRef::new(&[1.0_f32, 2., 3., 4., 5., 6., 99.], 2, 3).unwrap();
    let b = MatrixRef::new(&[1., 0., 0., 1., 1., 1.], 3, 2).unwrap();
    let mut c = [0., 0., 0., 0., 83.];
    let mut workspace = GemmWorkspace::new();
    let backend = workspace.mul_mat_into(a, b, &mut c).unwrap();
    #[cfg(feature = "sme")]
    let expected = if blas_rust::sme::Sme::detect().is_some() {
        GemmBackend::Sme
    } else {
        GemmBackend::Portable
    };
    #[cfg(not(feature = "sme"))]
    let expected = GemmBackend::Portable;
    assert_eq!(backend, expected);
    assert_eq!(c, [4., 5., 10., 11., 83.]);
    let options = GemmOptions {
        alpha: 2.,
        ..Default::default()
    };
    let mut scaled = [0.; 4];
    assert_eq!(
        workspace.mul_mat_into_with(a, b, &mut scaled, options),
        Ok(GemmBackend::Portable)
    );
    assert_eq!(scaled, [8., 10., 20., 22.]);

    let mut padded = [0., 0., 77., 0., 0., 88.];
    let backend = workspace
        .multiply_into(a, b, MatrixMut::with_stride(&mut padded, 2, 2, 3).unwrap())
        .unwrap();
    assert_eq!(backend, GemmBackend::Portable);
    assert_eq!(padded, [4., 5., 77., 10., 11., 88.]);
    assert_eq!(
        workspace.multiply_into(a, b, MatrixMut::new(&mut c, 1, 4).unwrap()),
        Err(OperationError::OutputShape {
            expected: (2, 2),
            actual: (1, 4)
        })
    );
    assert_eq!(c, [4., 5., 10., 11., 83.]);
    let small_a = MatrixRef::new(&[2., 3.], 1, 2).unwrap();
    let small_b = MatrixRef::new(&[4., 5.], 2, 1).unwrap();
    let mut small_c = [0.];
    assert_eq!(
        workspace
            .multiply_into(
                small_a,
                small_b,
                MatrixMut::new(&mut small_c, 1, 1).unwrap()
            )
            .unwrap(),
        expected
    );
    assert_eq!(small_c, [23.]);
}

#[test]
fn zero_inner_dimension_has_explicit_semantics() {
    let a = MatrixRef::new(&[] as &[f32], 2, 0).unwrap();
    let b = MatrixRef::new(&[], 0, 3).unwrap();
    let mut c = [42.; 6];
    let backend = GemmWorkspace::prefer_sme()
        .multiply_into(a, b, MatrixMut::new(&mut c, 2, 3).unwrap())
        .unwrap();
    assert_eq!(backend, GemmBackend::Portable);
    assert_eq!(c, [0.; 6]);
    let mut y = [42.; 2];
    a.mul_vec_into_with(&[], &mut y, GemvOptions::default())
        .unwrap();
    assert_eq!(y, [42.; 2]);
    a.mul_vec_into(&[], &mut y).unwrap();
    assert_eq!(y, [0.; 2]);
}
