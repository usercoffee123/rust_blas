use blas_rust::{
    lapack::{Eigenvectors, LapackError},
    linalg, Complex64, GemmBackend, LinearAlgebraWorkspace, MatrixError, MatrixMut, MatrixRef,
    OperationError, Side, Transpose, Triangle,
};

#[test]
fn portable_policy_reuses_workspace_across_factorizations_and_solves() {
    fn assert_send<T: Send>() {}
    assert_send::<LinearAlgebraWorkspace>();
    let mut workspace = LinearAlgebraWorkspace::portable();
    let n = 256;
    let matrix: Vec<f64> = (0..n * n)
        .map(|p| {
            let (i, j) = (p / n, p % n);
            (if i == j { 2.0 } else { 0.0 }) + 1.0 / ((i + j + 1) * n) as f64
        })
        .collect();
    let a = MatrixRef::new(&matrix, n, n).unwrap();
    let x: Vec<f64> = (0..n * 2).map(|p| (p % 19) as f64 - 9.0).collect();
    let x_view = MatrixRef::new(&x, n, 2).unwrap();
    let mut rhs = vec![0.0; x.len()];
    let route = workspace.mul_mat_into(a, x_view, &mut rhs).unwrap();
    assert_eq!(route, GemmBackend::Portable);

    let mut factors = matrix.clone();
    let mut pivots = vec![0; n];
    assert_portable(|| {
        workspace
            .getrf(MatrixMut::new(&mut factors, n, n).unwrap(), &mut pivots)
            .unwrap();
    });
    let lu = MatrixRef::new(&factors, n, n).unwrap();
    for _ in 0..2 {
        let mut b = rhs.clone();
        workspace
            .getrs(
                Transpose::None,
                lu,
                &pivots,
                MatrixMut::new(&mut b, n, 2).unwrap(),
            )
            .unwrap();
        close(&b, &x);
    }

    let n = 512;
    let mut spd = vec![0.0; n * n];
    for i in 0..n {
        spd[i * n + i] = 4.0;
    }
    assert_portable(|| {
        workspace
            .potrf(Triangle::Lower, MatrixMut::new(&mut spd, n, n).unwrap())
            .unwrap();
    });
    let mut b = vec![8.0; 2 * n];
    workspace
        .potrs(
            Triangle::Lower,
            MatrixRef::new(&spd, n, n).unwrap(),
            MatrixMut::new(&mut b, n, 2).unwrap(),
        )
        .unwrap();
    close(&b, &vec![2.0; b.len()]);

    let mut a = [3.0_f32, 1.0, 1.0, 2.0];
    let mut b = [5.0_f32, 5.0];
    workspace
        .posv(
            Triangle::Upper,
            MatrixMut::new(&mut a, 2, 2).unwrap(),
            MatrixMut::new(&mut b, 2, 1).unwrap(),
        )
        .unwrap();
    assert!((b[0] - 1.0).abs() < 1e-6 && (b[1] - 2.0).abs() < 1e-6);
}

#[test]
fn workspace_reuses_arrays_for_qr_least_squares_and_spectral_calls() {
    let mut workspace = LinearAlgebraWorkspace::new();
    let mut factor = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let mut tau = [0.0; 2];
    workspace
        .geqrf(MatrixMut::new(&mut factor, 3, 2).unwrap(), &mut tau)
        .unwrap();
    let mut q = factor;
    workspace
        .form_q(MatrixMut::new(&mut q, 3, 2).unwrap(), &tau)
        .unwrap();
    let mut columns = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    workspace
        .apply_q(
            Side::Left,
            Transpose::None,
            MatrixRef::new(&factor, 3, 2).unwrap(),
            &tau,
            MatrixMut::new(&mut columns, 3, 2).unwrap(),
        )
        .unwrap();
    close(&columns, &q);
    let mut b = [1.0, 2.0, 3.0];
    let mut a = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    workspace
        .gels(
            Transpose::None,
            MatrixMut::new(&mut a, 3, 2).unwrap(),
            MatrixMut::new(&mut b, 3, 1).unwrap(),
        )
        .unwrap();
    close(&b[..2], &[1.0, 2.0]);

    let mut singular = [0.0; 2];
    let rank_deficient = [2.0, 0.0, 0.0, 0.0];
    let mut rhs = [4.0, 1.0];
    assert_eq!(
        workspace
            .gelss(
                MatrixRef::new(&rank_deficient, 2, 2).unwrap(),
                MatrixMut::new(&mut rhs, 2, 1).unwrap(),
                &mut singular,
                -1.0,
            )
            .unwrap(),
        1,
    );
    close(&rhs, &[2.0, 0.0]);

    let mut rhs = [4.0, 1.0];
    let zero = [0.0; 4];
    assert_eq!(
        workspace
            .gelss(
                MatrixRef::new(&zero, 2, 2).unwrap(),
                MatrixMut::new(&mut rhs, 2, 1).unwrap(),
                &mut singular,
                -1.0,
            )
            .unwrap(),
        0,
    );
    close(&rhs, &[0.0, 0.0]);
    let a = [0.0, 3.0, 0.0, 2.0, 0.0, 0.0];
    workspace
        .gesvd(MatrixRef::new(&a, 2, 3).unwrap(), &mut singular, None, None)
        .unwrap();
    close(&singular, &[3.0, 2.0]);

    for job in [
        Eigenvectors::Compute,
        Eigenvectors::ValuesOnly,
        Eigenvectors::Compute,
    ] {
        let mut hermitian = [
            Complex64::new(2.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, -1.0),
            Complex64::new(2.0, 0.0),
        ];
        workspace
            .heev(
                Triangle::Lower,
                job,
                MatrixMut::new(&mut hermitian, 2, 2).unwrap(),
                &mut singular,
            )
            .unwrap();
        close(&singular, &[1.0, 3.0]);
    }

    let mut a = [Complex64::new(1.0, 1.0), Complex64::new(0.0, 0.0)];
    let mut b = [Complex64::new(1.0, 1.0), Complex64::new(0.0, 0.0)];
    workspace
        .gels(
            Transpose::None,
            MatrixMut::new(&mut a, 2, 1).unwrap(),
            MatrixMut::new(&mut b, 2, 1).unwrap(),
        )
        .unwrap();
    close(&[b[0].re, b[0].im], &[1.0, 0.0]);
}

#[test]
fn owned_lu_can_be_reused_in_different_workspaces_with_padded_rhs() {
    let a = MatrixRef::with_stride(&[0., 2., 99., 1., 3.], 2, 2, 3).unwrap();
    let lu = LinearAlgebraWorkspace::new().lu_factor(a).unwrap();
    let mut work = LinearAlgebraWorkspace::portable();
    for scale in [1., -2.] {
        let mut rhs = [4. * scale, 8. * scale, 99., 7. * scale, 15. * scale, 98.];
        work.solve_factored_in_place(&lu, MatrixMut::with_stride(&mut rhs, 2, 2, 3).unwrap())
            .unwrap();
        close(&rhs, &[scale, 3. * scale, 99., 2. * scale, 4. * scale, 98.]);
    }

    let z = Complex64::new;
    let a = [z(0., 0.), z(1., -1.), z(1., 1.), z(2., 0.)];
    let a = MatrixRef::new(&a, 2, 2).unwrap();
    let x = [z(-1., 1.), z(2., 1.)];
    let mut rhs = work.matmul(a, MatrixRef::column(&x)).unwrap().into_vec();
    let lu = work.lu_factor(a).unwrap();
    work.solve_factored_in_place(&lu, MatrixMut::column(&mut rhs))
        .unwrap();
    assert_eq!(rhs, x);

    let mut rhs = [z(5., 1.)];
    assert_eq!(
        work.solve_factored_in_place(&lu, MatrixMut::column(&mut rhs)),
        Err(LapackError::RhsRowMismatch {
            expected: 2,
            actual: 1
        }),
    );
    assert_eq!(rhs, [z(5., 1.)]);
    work.solve_factored_in_place(&lu, MatrixMut::new(&mut [], 2, 0).unwrap())
        .unwrap();

    assert_eq!(
        work.lu_factor(MatrixRef::column(&[1., 2.])).unwrap_err(),
        LapackError::NonSquare { rows: 2, cols: 1 }
    );
    assert_eq!(
        work.lu_factor(MatrixRef::new(&[1., 2., 2., 4.], 2, 2).unwrap())
            .unwrap_err(),
        LapackError::Singular { index: 1 }
    );
    let empty = work
        .lu_factor(MatrixRef::<f64>::new(&[], 0, 0).unwrap())
        .unwrap();
    work.solve_factored_in_place(&empty, MatrixMut::column(&mut []))
        .unwrap();
    assert_eq!(MatrixRef::<f64>::column(&[]).shape(), (0, 1));
}

#[test]
fn owned_cholesky_reuses_upper_and_lower_complex_factors() {
    let z = Complex64::new;
    let pad = z(99., 0.);
    let b = [z(10., -6.), z(0., 0.), z(16., 6.), z(12., -4.)];
    let expected = [z(1., -1.), z(-1., 2.), z(2., 1.), z(3., -1.)];
    let mut work = LinearAlgebraWorkspace::portable();
    for triangle in [Triangle::Lower, Triangle::Upper] {
        let mut a = [z(4., 0.), z(2., -2.), pad, z(2., 2.), z(6., 0.)];
        let unused = match triangle {
            Triangle::Lower => 1,
            Triangle::Upper => 3,
        };
        a[unused] = z(f64::NAN, f64::NAN);
        let a = MatrixRef::with_stride(&a, 2, 2, 3).unwrap();
        for factor in [
            linalg::cholesky_factor(triangle, a).unwrap(),
            LinearAlgebraWorkspace::new()
                .cholesky_factor(triangle, a)
                .unwrap(),
        ] {
            let x = factor.solve(MatrixRef::new(&b, 2, 2).unwrap()).unwrap();
            for (&actual, expected) in x.as_slice().iter().zip(expected) {
                close(&[actual.re, actual.im], &[expected.re, expected.im]);
            }
            let mut rhs = [b[0], b[1], pad, b[2], b[3], pad];
            work.solve_cholesky_in_place(
                &factor,
                MatrixMut::with_stride(&mut rhs, 2, 2, 3).unwrap(),
            )
            .unwrap();
            let expected = [expected[0], expected[1], pad, expected[2], expected[3], pad];
            for (actual, expected) in rhs.into_iter().zip(expected) {
                close(&[actual.re, actual.im], &[expected.re, expected.im]);
            }

            let mut short = [b[0]];
            assert_eq!(
                factor.solve_in_place(MatrixMut::column(&mut short)),
                Err(LapackError::RhsRowMismatch {
                    expected: 2,
                    actual: 1
                })
            );
            assert_eq!(short, [b[0]]);
        }
    }

    let indefinite = MatrixRef::new(&[1., 0., 0., -1.], 2, 2).unwrap();
    assert_eq!(
        work.cholesky_factor(Triangle::Upper, indefinite)
            .unwrap_err(),
        LapackError::NotPositiveDefinite { index: 1 }
    );
    assert_eq!(
        linalg::cholesky_factor(Triangle::Lower, MatrixRef::column(&[1., 2.])).unwrap_err(),
        LapackError::NonSquare { rows: 2, cols: 1 }
    );
}

#[test]
fn owned_workspace_operations_match_one_shot_shapes_and_results() {
    let mut work = LinearAlgebraWorkspace::new();
    let a = MatrixRef::new(&[0., 3., 0., 2., 0., 0.], 2, 3).unwrap();
    let b = MatrixRef::column(&[6., 2.]);
    for _ in 0..2 {
        let fit = work.least_squares(a, b).unwrap();
        assert_eq!(fit.rank, 2);
        assert_eq!(fit.solution.shape(), (3, 1));
        close(fit.solution.as_slice(), &[1., 2., 0.]);

        let svd = work.svd(a).unwrap();
        assert_eq!(svd.u.shape(), (2, 2));
        assert_eq!(svd.vh.shape(), (2, 3));
        close(
            &svd.singular_values,
            &linalg::svd(a).unwrap().singular_values,
        );
        let sigma = MatrixRef::new(&[3., 0., 0., 2.], 2, 2).unwrap();
        let us = work.matmul(svd.u.as_ref(), sigma).unwrap();
        close(
            work.matmul(us.as_ref(), svd.vh.as_ref())
                .unwrap()
                .as_slice(),
            &[0., 3., 0., 2., 0., 0.],
        );
    }

    let empty = MatrixRef::<f64>::new(&[], 0, 3).unwrap();
    let fit = work.least_squares(empty, MatrixRef::column(&[])).unwrap();
    assert_eq!(fit.rank, 0);
    assert_eq!(fit.solution.as_slice(), [0.; 3]);
    let svd = work.svd(empty).unwrap();
    assert_eq!(svd.u.shape(), (0, 0));
    assert_eq!(svd.vh.shape(), (0, 3));
    let left = MatrixRef::<f64>::new(&[], 2, 0).unwrap();
    assert_eq!(work.matmul(left, empty).unwrap().as_slice(), [0.; 6]);
    assert_eq!(
        work.matmul(a, b).unwrap_err(),
        OperationError::InnerDimension {
            a_cols: 3,
            b_rows: 2
        }
    );
    let too_many_rows = MatrixRef::<f64>::new(&[], usize::MAX, 0).unwrap();
    assert_eq!(
        work.matmul(too_many_rows, empty).unwrap_err(),
        OperationError::Matrix(MatrixError::SizeOverflow)
    );
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
    }
}

fn assert_portable(run: impl FnOnce()) {
    #[cfg(feature = "openblas-bench")]
    {
        let (_, used_sme) = blas_rust::lapack::benchmark::with_qr_backend(false, run);
        assert!(!used_sme);
    }
    #[cfg(not(feature = "openblas-bench"))]
    run();
}
