use blas_rust::{
    lapack::Eigenvectors, Complex64, GemmBackend, LinearAlgebraWorkspace, MatrixMut, MatrixRef,
    Side, Transpose, Triangle,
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
