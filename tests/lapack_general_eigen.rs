use blas_rust::{
    lapack::{gees, geev, gges, ggev, GeneralEigenvectors, LapackError},
    Complex32, Complex64, MatrixRef,
};

type C = Complex64;
const Z: C = C::new(0., 0.);

fn mag(z: C) -> f64 {
    z.re.hypot(z.im)
}

fn assert_close(a: C, b: C, tol: f64) {
    assert!(
        mag(a - b) <= tol,
        "{a:?} differs from {b:?} by {}",
        mag(a - b)
    );
}

fn square(a: &[C], n: usize) -> MatrixRef<'_, C> {
    MatrixRef::new(a, n, n).unwrap()
}

fn dense(n: usize, seed: usize) -> Vec<C> {
    (0..n * n)
        .map(|i| {
            let row = i / n;
            let col = i % n;
            let x = (seed + 31 * row + 83 * col + 17 * row * col) % 97;
            let y = (seed * 3 + 17 * row + 79 * col + 11 * row * col) % 103;
            C::new(x as f64 / 97. - 0.5, y as f64 / 103. - 0.5)
        })
        .collect()
}

fn check_unitary(q: &[C], n: usize, tol: f64) {
    for j in 0..n {
        for k in 0..n {
            let inner = (0..n).fold(Z, |sum, i| sum + q[i * n + j].conj() * q[i * n + k]);
            assert_close(inner, C::new(if j == k { 1. } else { 0. }, 0.), tol);
        }
    }
}

fn check_schur(a: &[C], q: &[C], t: &[C], z: &[C], n: usize, tol: f64) {
    for i in 0..n {
        for j in 0..n {
            let az = (0..n).fold(Z, |sum, k| sum + a[i * n + k] * z[k * n + j]);
            let qt = (0..n).fold(Z, |sum, k| sum + q[i * n + k] * t[k * n + j]);
            assert_close(az, qt, tol);
            if i > j {
                assert_eq!(t[i * n + j], Z);
            }
        }
    }
}

fn check_eigenvectors(
    a: &[C],
    b: Option<&[C]>,
    vectors: &[C],
    alpha: &[C],
    beta: &[C],
    n: usize,
    left: bool,
    tol: f64,
) {
    for j in 0..n {
        let view = |matrix: &[C], i: usize, k: usize| {
            if left {
                matrix[k * n + i].conj()
            } else {
                matrix[i * n + k]
            }
        };
        let (eigen_a, eigen_b) = if left {
            (alpha[j].conj(), beta[j].conj())
        } else {
            (alpha[j], beta[j])
        };
        let norm = (0..n)
            .map(|i| mag(vectors[i * n + j]).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.).abs() <= tol);
        for i in 0..n {
            let product_a = (0..n).fold(Z, |sum, k| sum + view(a, i, k) * vectors[k * n + j]);
            let product_b = match b {
                Some(b) => (0..n).fold(Z, |sum, k| sum + view(b, i, k) * vectors[k * n + j]),
                None => vectors[i * n + j],
            };
            assert_close(eigen_b * product_a, eigen_a * product_b, tol);
        }
    }
}

#[test]
fn schur_reconstructs_padded_nonsymmetric_complex_matrices() {
    for n in [2, 3, 9, 19, 65, 167] {
        let a = dense(n, n + 2);
        let mut padded = vec![C::new(f64::NAN, f64::NAN); n * (n + 2)];
        for (src, dst) in a.chunks_exact(n).zip(padded.chunks_exact_mut(n + 2)) {
            dst[..n].copy_from_slice(src);
        }
        let result = gees(MatrixRef::with_stride(&padded, n, n, n + 2).unwrap()).unwrap();
        assert_eq!(result.n, n);
        assert_eq!(
            result.values,
            (0..n).map(|i| result.form[i * n + i]).collect::<Vec<_>>()
        );
        check_unitary(&result.vectors, n, 5e-13);
        check_schur(&a, &result.vectors, &result.form, &result.vectors, n, 5e-13);
    }
}

#[test]
fn general_eigenpairs_include_both_sides_and_complex_conjugates() {
    let n = 12;
    let a = dense(n, 41);
    let result = geev(square(&a, n), GeneralEigenvectors::Both).unwrap();
    let beta = vec![C::new(1., 0.); n];
    check_eigenvectors(
        &a,
        None,
        &result.left.unwrap(),
        &result.values,
        &beta,
        n,
        true,
        2e-12,
    );
    check_eigenvectors(
        &a,
        None,
        &result.right.unwrap(),
        &result.values,
        &beta,
        n,
        false,
        2e-12,
    );

    let rotation = [0.0_f32, -2., 2., 0.];
    let result = geev(
        MatrixRef::new(&rotation, 2, 2).unwrap(),
        GeneralEigenvectors::ValuesOnly,
    )
    .unwrap();
    assert!(result.left.is_none() && result.right.is_none());
    let mut values: Vec<f32> = result.values.iter().map(|z: &Complex32| z.im).collect();
    values.sort_by(f32::total_cmp);
    assert_eq!(values, [-2., 2.]);
    assert!(result.values.iter().all(|z| z.re.abs() < 1e-6));
}

#[test]
fn scale_separated_2_by_2_eigenvalues_survive_deflation() {
    let a = [0.0_f64, 1., 1e-250, 0.];
    let result = geev(
        MatrixRef::new(&a, 2, 2).unwrap(),
        GeneralEigenvectors::ValuesOnly,
    )
    .unwrap();
    let mut values = [result.values[0].re, result.values[1].re];
    values.sort_by(f64::total_cmp);
    assert!((values[0] / -1e-125 - 1.).abs() < 1e-12, "{values:?}");
    assert!((values[1] / 1e-125 - 1.).abs() < 1e-12, "{values:?}");
}

#[test]
fn homogeneous_eigenpair_preserves_a_finite_ratio_beyond_f64_range() {
    for (a, b) in [
        ([1e300_f64], [1e-300_f64]),
        ([f64::MAX], [f64::from_bits(1)]),
    ] {
        let result = ggev(
            MatrixRef::new(&a, 1, 1).unwrap(),
            MatrixRef::new(&b, 1, 1).unwrap(),
            GeneralEigenvectors::ValuesOnly,
        )
        .unwrap();
        assert_ne!(result.beta[0], Z);
        let (left, right) = (result.beta[0].re * a[0], result.alpha[0].re * b[0]);
        assert!((left / right - 1.).abs() < 1e-15);
    }
}

#[test]
fn a_singular_b_preserves_a_nearby_finite_eigenvalue() {
    let a = [1.0_f64, 0., 0., 0., 1., 0., 0., 0., 1.];
    let b = [1.0_f64, 0., 0., 0., 1e-20, 0., 0., 0., 0.];
    let a = MatrixRef::new(&a, 3, 3).unwrap();
    let b = MatrixRef::new(&b, 3, 3).unwrap();
    let eigen = ggev(a, b, GeneralEigenvectors::ValuesOnly).unwrap();
    let schur = gges(a, b).unwrap();
    for (alpha, beta) in [(&eigen.alpha, &eigen.beta), (&schur.alpha, &schur.beta)] {
        assert_eq!(beta.iter().filter(|&&den| den == Z).count(), 1);
        assert!(alpha
            .iter()
            .zip(beta)
            .any(|(&num, &den)| den != Z && (mag(num / den) / 1e20 - 1.).abs() < 1e-15));
    }
}

#[test]
fn generalized_schur_and_both_eigenvector_sets_match_a_dense_pencil() {
    let n = 11;
    let a = dense(n, 7);
    let mut b = dense(n, 11);
    for i in 0..n {
        b[i * n + i] = b[i * n + i] + C::new(6., 0.);
    }
    let schur = gges(square(&a, n), square(&b, n)).unwrap();
    check_unitary(&schur.left, n, 2e-12);
    check_unitary(&schur.right, n, 2e-12);
    check_schur(&a, &schur.left, &schur.a, &schur.right, n, 2e-12);
    check_schur(&b, &schur.left, &schur.b, &schur.right, n, 2e-12);

    let eigen = ggev(square(&a, n), square(&b, n), GeneralEigenvectors::Both).unwrap();
    check_eigenvectors(
        &a,
        Some(&b),
        &eigen.left.unwrap(),
        &eigen.alpha,
        &eigen.beta,
        n,
        true,
        2e-12,
    );
    check_eigenvectors(
        &a,
        Some(&b),
        &eigen.right.unwrap(),
        &eigen.alpha,
        &eigen.beta,
        n,
        false,
        2e-12,
    );
}

#[test]
fn regular_pencil_with_both_members_singular_has_zero_and_infinite_eigenvalues() {
    // The pencil is equivalent to diag(-λ, 2) by invertible row
    // and column operations. Neither A nor B is invertible by itself.
    let a = [2.0_f64, 2., 2., 2.];
    let b = [1.0_f64, 0., 0., 0.];
    let (a_view, b_view) = (
        MatrixRef::new(&a, 2, 2).unwrap(),
        MatrixRef::new(&b, 2, 2).unwrap(),
    );
    let result = ggev(a_view, b_view, GeneralEigenvectors::Both).unwrap();
    let ac = a.map(|x| C::new(x, 0.));
    let bc = b.map(|x| C::new(x, 0.));
    let infinities = result.beta.iter().filter(|&&den| den == Z).count();
    assert_eq!(infinities, 1, "{:?}", result.beta);
    assert!(result.alpha.iter().any(|&num| mag(num) < 1e-13));
    check_eigenvectors(
        &ac,
        Some(&bc),
        &result.left.unwrap(),
        &result.alpha,
        &result.beta,
        2,
        true,
        5e-13,
    );
    check_eigenvectors(
        &ac,
        Some(&bc),
        &result.right.unwrap(),
        &result.alpha,
        &result.beta,
        2,
        false,
        5e-13,
    );

    let forms = gges(a_view, b_view).unwrap();
    assert_eq!(forms.beta.iter().filter(|&&den| den == Z).count(), 1);
    check_schur(&ac, &forms.left, &forms.a, &forms.right, 2, 5e-13);
    check_schur(&bc, &forms.left, &forms.b, &forms.right, 2, 5e-13);
}

#[test]
fn empty_and_invalid_inputs_are_checked() {
    let empty = MatrixRef::new(&[] as &[f64], 0, 0).unwrap();
    assert!(gees(empty).unwrap().values.is_empty());
    assert!(ggev(empty, empty, GeneralEigenvectors::Both)
        .unwrap()
        .alpha
        .is_empty());
    assert_eq!(
        gees(MatrixRef::new(&[1.0_f64, 2.], 1, 2).unwrap()).unwrap_err(),
        LapackError::ShapeMismatch
    );
    assert_eq!(
        geev(
            MatrixRef::new(&[f64::NAN], 1, 1).unwrap(),
            GeneralEigenvectors::ValuesOnly
        )
        .unwrap_err(),
        LapackError::NonFiniteInput
    );
    let zero = MatrixRef::new(&[0.0_f64; 4], 2, 2).unwrap();
    assert!(matches!(
        gges(zero, zero),
        Err(LapackError::Singular { .. })
    ));
}
