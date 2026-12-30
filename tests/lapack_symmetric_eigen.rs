use blas_rust::{
    lapack::{heev, syev, Eigenvectors, HermitianEigenScalar, LapackError, LapackReal},
    Complex32, Complex64, MatrixMut, Triangle,
};

fn check_vectors<T: HermitianEigenScalar>(
    original: &[T],
    vectors: &[T],
    values: &[T::Real],
    stride: usize,
    tolerance: f64,
) {
    let n = values.len();
    for (col, &value) in values.iter().enumerate() {
        for i in 0..n {
            let image = (0..n).fold(T::zero(), |sum, k| {
                sum + original[i * n + k] * vectors[k * stride + col]
            });
            let want = T::from_real(value) * vectors[i * stride + col];
            let residual = (image - want).eigen_magnitude();
            assert!(residual < tolerance, "residual ({i}, {col}) = {residual}");
        }
        for j in 0..n {
            let dot = (0..n).fold(T::zero(), |sum, k| {
                sum + vectors[k * stride + col].conj() * vectors[k * stride + j]
            });
            let want = if col == j { T::one() } else { T::zero() };
            let residual = (dot - want).eigen_magnitude();
            assert!(
                residual < tolerance,
                "Gram residual ({col}, {j}) = {residual}"
            );
        }
    }
}

fn symmetric(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            let (i, j) = (i.min(j), i.max(j));
            ((31 * i + 18 * j + 7 * i * j) % 79) as f64 / 79. - 0.5
        })
        .collect()
}

fn hermitian(n: usize) -> Vec<Complex64> {
    let real = symmetric(n);
    (0..n * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            let imag = i.abs_diff(j) as f64 / n as f64;
            let imag = ((i.min(j) + j.max(i) * 17) % 23) as f64 * imag / 23.;
            Complex64::new(real[idx], if i <= j { imag } else { -imag })
        })
        .collect()
}

fn selected<T: HermitianEigenScalar>(
    original: &[T],
    n: usize,
    stride: usize,
    triangle: Triangle,
) -> Vec<T> {
    let mut data = vec![T::from_eigen_parts(17., 0.); n * stride];
    for i in 0..n {
        for j in 0..n {
            let active = match triangle {
                Triangle::Lower => j <= i,
                Triangle::Upper => i <= j,
            };
            data[i * stride + j] = if active {
                if i == j {
                    T::from_eigen_parts(original[i * n + i].real().into(), f64::NAN)
                } else {
                    original[i * n + j]
                }
            } else {
                T::from_eigen_parts(f64::NAN, f64::NAN)
            };
        }
    }
    data
}

#[test]
fn real_tridiagonal_has_the_analytic_spectrum_and_orthogonal_vectors() {
    let n = 31;
    let mut original = vec![0.; n * n];
    for i in 0..n {
        original[i * n + i] = 2.;
        if i + 1 < n {
            original[i * n + i + 1] = -1.;
            original[(i + 1) * n + i] = -1.;
        }
    }
    for triangle in [Triangle::Lower, Triangle::Upper] {
        let mut a = selected(&original, n, n + 3, triangle);
        let mut values = vec![0.; n];
        syev(
            triangle,
            Eigenvectors::Compute,
            MatrixMut::with_stride(&mut a, n, n, n + 3).unwrap(),
            &mut values,
        )
        .unwrap();
        for (i, &value) in values.iter().enumerate() {
            let want = 2. - 2. * (std::f64::consts::PI * (i + 1) as f64 / (n + 1) as f64).cos();
            assert!((value - want).abs() < 4e-13);
            assert_eq!(&a[i * (n + 3) + n..(i + 1) * (n + 3)], &[17.; 3]);
        }
        check_vectors(&original, &a, &values, n + 3, 2e-12);
    }
}

#[test]
fn complex_hermitian_eigenvalues_ignore_the_unstored_triangle_and_imaginary_diagonal() {
    let n = 15;
    let original = hermitian(n);
    let stride = n + 1;
    let mut first = Vec::new();
    for triangle in [Triangle::Lower, Triangle::Upper] {
        let seed = selected(&original, n, stride, triangle);
        let mut a = seed.clone();
        let mut values = vec![0.; n];
        heev(
            triangle,
            Eigenvectors::Compute,
            MatrixMut::with_stride(&mut a, n, n, stride).unwrap(),
            &mut values,
        )
        .unwrap();
        check_vectors(&original, &a, &values, stride, 2e-12);
        assert!(values.windows(2).all(|w| w[0] <= w[1]));
        for i in 0..n {
            assert_eq!(a[i * stride + n], Complex64::new(17., 0.));
        }
        let mut a = seed;
        let mut only = vec![0.; n];
        heev(
            triangle,
            Eigenvectors::ValuesOnly,
            MatrixMut::with_stride(&mut a, n, n, stride).unwrap(),
            &mut only,
        )
        .unwrap();
        assert_eq!(values, only);
        for i in 0..n {
            let unstored = match triangle {
                Triangle::Lower => &a[i * stride + i + 1..i * stride + n],
                Triangle::Upper => &a[i * stride..i * stride + i],
            };
            assert!(unstored.iter().all(|v| v.re.is_nan() && v.im.is_nan()));
            assert_eq!(a[i * stride + n], Complex64::new(17., 0.));
        }
        if first.is_empty() {
            first = values;
        } else {
            for (a, b) in first.iter().zip(values) {
                assert!((a - b).abs() < 2e-13);
            }
        }
    }
}

#[test]
fn f32_and_complex32_dense_eigenpairs_have_small_residuals() {
    let n = 23;
    let original: Vec<_> = symmetric(n).into_iter().map(|x| x as f32).collect();
    let mut a = selected(&original, n, n, Triangle::Upper);
    let mut values = vec![0.; n];
    syev(
        Triangle::Upper,
        Eigenvectors::Compute,
        MatrixMut::new(&mut a, n, n).unwrap(),
        &mut values,
    )
    .unwrap();
    check_vectors(&original, &a, &values, n, 3e-6);

    let original: Vec<_> = hermitian(n)
        .into_iter()
        .map(|x| Complex32::new(x.re as f32, x.im as f32))
        .collect();
    let mut a = selected(&original, n, n, Triangle::Lower);
    heev(
        Triangle::Lower,
        Eigenvectors::Compute,
        MatrixMut::new(&mut a, n, n).unwrap(),
        &mut values,
    )
    .unwrap();
    check_vectors(&original, &a, &values, n, 5e-6);
}

#[test]
fn uniform_extreme_scales_and_widely_separated_diagonal_are_supported() {
    for scale in [1e-310, 7e307] {
        let mut a = [scale, scale * 0.25, f64::NAN, scale];
        let mut values = [0.; 2];
        syev(
            Triangle::Upper,
            Eigenvectors::Compute,
            MatrixMut::new(&mut a, 2, 2).unwrap(),
            &mut values,
        )
        .unwrap();
        for (&got, want) in values.iter().zip([0.75, 1.25]) {
            assert!((got / scale - want).abs() < 1e-12);
        }
    }

    let mut a = [1e300, f64::NAN, 0., 1e-300];
    let mut values = [0.; 2];
    syev(
        Triangle::Lower,
        Eigenvectors::Compute,
        MatrixMut::new(&mut a, 2, 2).unwrap(),
        &mut values,
    )
    .unwrap();
    assert_eq!(values, [1e-300, 1e300]);
    assert_eq!(a, [0., 1., 1., 0.]);
}

#[test]
fn repeated_and_zero_eigenvalues_have_orthonormal_eigenvectors() {
    // A rank-one matrix has a three-dimensional zero eigenspace.
    let original = vec![2.; 16];
    let mut a = selected(&original, 4, 4, Triangle::Upper);
    let mut values = [0.; 4];
    syev(
        Triangle::Upper,
        Eigenvectors::Compute,
        MatrixMut::new(&mut a, 4, 4).unwrap(),
        &mut values,
    )
    .unwrap();
    assert!(values[..3].iter().all(|x| x.abs() < 1e-14));
    assert!((values[3] - 8.).abs() < 1e-14);
    check_vectors(&original, &a, &values, 4, 1e-13);

    let mut zero = [0.; 16];
    syev(
        Triangle::Upper,
        Eigenvectors::Compute,
        MatrixMut::new(&mut zero, 4, 4).unwrap(),
        &mut values,
    )
    .unwrap();
    assert_eq!(values, [0.; 4]);
    check_vectors(&[0.; 16], &zero, &values, 4, 1e-14);
}

#[test]
fn empty_shape_and_nonfinite_input_contracts() {
    syev(
        Triangle::Upper,
        Eigenvectors::Compute,
        MatrixMut::<f64>::new(&mut [], 0, 0).unwrap(),
        &mut [],
    )
    .unwrap();
    let mut a = [2., f64::INFINITY, 3., 4.];
    let mut values = [12.; 2];
    let error = syev(
        Triangle::Upper,
        Eigenvectors::Compute,
        MatrixMut::new(&mut a, 2, 2).unwrap(),
        &mut values,
    );
    assert_eq!(error, Err(LapackError::NonFiniteInput));
    assert_eq!(a, [2., f64::INFINITY, 3., 4.]);
    assert_eq!(values, [12.; 2]);
    assert_eq!(
        syev(
            Triangle::Lower,
            Eigenvectors::ValuesOnly,
            MatrixMut::new(&mut a, 2, 2).unwrap(),
            &mut values[..1],
        ),
        Err(LapackError::ShapeMismatch)
    );
}

#[cfg(feature = "reference-lapack")]
#[path = "support/reference_symmetric_eigen.rs"]
mod reference;

#[cfg(feature = "reference-lapack")]
fn reference_cases<T: HermitianEigenScalar + reference::ReferenceSymmetricEigen>(
    original: &[T],
    n: usize,
    tolerance: f64,
) {
    use blas_rust::MatrixScalar;
    for triangle in [Triangle::Lower, Triangle::Upper] {
        let mut a = selected(original, n, n, triangle);
        let mut packed = Vec::with_capacity(n * n);
        for j in 0..n {
            for i in 0..n {
                packed.push(a[i * n + j]);
            }
        }
        let mut values = vec![T::Real::zero(); n];
        let mut expected = values.clone();
        let mut work = vec![T::zero(); 96 * n.max(1)];
        let mut rwork = vec![T::Real::zero(); 3 * n.max(1)];
        assert_eq!(
            T::reference_eigen(
                triangle,
                Eigenvectors::Compute,
                &mut packed,
                &mut expected,
                &mut work,
                &mut rwork,
            ),
            0
        );
        heev(
            triangle,
            Eigenvectors::Compute,
            MatrixMut::new(&mut a, n, n).unwrap(),
            &mut values,
        )
        .unwrap();
        for (&a, &b) in values.iter().zip(&expected) {
            let (a, b): (f64, f64) = (a.into(), b.into());
            assert!((a - b).abs() < tolerance, "Rust {a}, Reference LAPACK {b}");
        }
    }
}

#[cfg(feature = "reference-lapack")]
#[test]
fn all_four_precisions_match_reference_lapack() {
    let n = 27;
    let real = symmetric(n);
    let complex = hermitian(n);
    let real32: Vec<_> = real.iter().map(|&x| x as f32).collect();
    let complex32: Vec<_> = complex
        .iter()
        .map(|&x| Complex32::new(x.re as f32, x.im as f32))
        .collect();
    reference_cases(&real, n, 3e-12);
    reference_cases(&complex, n, 3e-12);
    reference_cases(&real32, n, 6e-6);
    reference_cases(&complex32, n, 8e-6);
}

#[test]
fn dense_real_eigenpairs_agree_with_values_only_and_preserve_padding() {
    let n = 83;
    let original = symmetric(n);
    let stride = n + 3;
    for triangle in [Triangle::Lower, Triangle::Upper] {
        let mut a = selected(&original, n, stride, triangle);
        let mut scratch = a.clone();
        let mut values = vec![0.; n];
        let mut spectrum = vec![0.; n];
        syev(
            triangle,
            Eigenvectors::Compute,
            MatrixMut::with_stride(&mut a, n, n, stride).unwrap(),
            &mut values,
        )
        .unwrap();
        syev(
            triangle,
            Eigenvectors::ValuesOnly,
            MatrixMut::with_stride(&mut scratch, n, n, stride).unwrap(),
            &mut spectrum,
        )
        .unwrap();
        check_vectors(&original, &a, &values, stride, 3e-12);
        assert_eq!(values, spectrum);
        for row in a.chunks_exact(stride).chain(scratch.chunks_exact(stride)) {
            assert_eq!(&row[n..], &[17.; 3]);
        }
    }
}
