//! Symmetric and Hermitian eigensolver timings in the four BLAS precisions.

use blas_rust::{
    lapack::{heev, Eigenvectors, HermitianEigenScalar, LapackReal},
    Complex32, Complex64, MatrixMut, MatrixScalar, Triangle,
};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

#[cfg(feature = "reference-lapack")]
#[path = "../tests/support/reference_symmetric_eigen.rs"]
mod reference;

#[cfg(feature = "reference-lapack")]
trait BenchScalar: HermitianEigenScalar + reference::ReferenceSymmetricEigen {}
#[cfg(feature = "reference-lapack")]
impl<T: HermitianEigenScalar + reference::ReferenceSymmetricEigen> BenchScalar for T {}
#[cfg(not(feature = "reference-lapack"))]
trait BenchScalar: HermitianEigenScalar {}
#[cfg(not(feature = "reference-lapack"))]
impl<T: HermitianEigenScalar> BenchScalar for T {}

fn fixture<T: HermitianEigenScalar>(n: usize) -> Vec<T> {
    (0..n * n)
        .map(|position| {
            let (i, j) = (position / n, position % n);
            let (r, c) = (i.min(j), i.max(j));
            let re = ((17 * r + 31 * c + 7 * r * c) % 139) as f64 / 139. - 0.5;
            let im = if i == j {
                0.
            } else {
                let sign = if i < j { 1. } else { -1. };
                sign * (((31 * r + 17 * c + 13 * r * c) % 131) as f64 / 131. - 0.5)
            };
            T::from_eigen_parts(re, im)
        })
        .collect()
}

fn measure<T: Copy>(seed: &[T], mut solve: impl FnMut(&mut [T])) -> f64 {
    let mut matrix = seed.to_vec();
    let mut samples = [0.; 5];
    for sample in &mut samples {
        let mut elapsed = Duration::ZERO;
        let mut calls = 0;
        while elapsed < Duration::from_millis(8) {
            matrix.copy_from_slice(seed);
            let start = Instant::now();
            solve(black_box(&mut matrix));
            elapsed += start.elapsed();
            calls += 1;
            black_box(&matrix);
        }
        *sample = elapsed.as_secs_f64() * 1e6 / f64::from(calls);
    }
    samples.sort_by(f64::total_cmp);
    samples[2]
}

fn check_eigenvectors<T: HermitianEigenScalar>(original: &[T], q: &[T], eigenvalues: &[T::Real]) {
    let n = eigenvalues.len();
    let tolerance = 32. * T::Real::epsilon().into() * n as f64;
    // Check sampled columns and rows before timing. Integration tests check all entries.
    for j in (0..n).step_by((n / 6).max(1)) {
        for i in (0..n).step_by((n / 6).max(1)) {
            let image = (0..n).fold(T::zero(), |sum, k| sum + original[i * n + k] * q[k * n + j]);
            let residual = (image - T::from_real(eigenvalues[j]) * q[i * n + j]).eigen_magnitude();
            assert!(residual <= tolerance, "eigenvector residual {residual}");
        }
    }
}

fn run<T: BenchScalar>(routine: &str, precision: &str, sizes: &[usize]) {
    for &n in sizes {
        let seed = fixture::<T>(n);
        for (job, name) in [
            (Eigenvectors::ValuesOnly, "values"),
            (Eigenvectors::Compute, "vectors"),
        ] {
            let mut initial = seed.clone();
            let mut values = vec![T::Real::zero(); n];
            heev(
                Triangle::Upper,
                job,
                MatrixMut::new(&mut initial, n, n).unwrap(),
                &mut values,
            )
            .expect("benchmark matrix must converge");
            assert!(values.windows(2).all(|w| w[0] <= w[1]));
            if job == Eigenvectors::Compute {
                check_eigenvectors(&seed, &initial, &values);
            }

            #[cfg(feature = "reference-lapack")]
            let reference_us = {
                let mut col_major = Vec::with_capacity(seed.len());
                for j in 0..n {
                    col_major.extend((0..n).map(|i| seed[i * n + j]));
                }
                let mut expected = vec![T::Real::zero(); n];
                let mut work = vec![T::zero(); 96 * n];
                let mut rwork = vec![T::Real::zero(); 3 * n];
                let mut reference = col_major.clone();
                assert_eq!(
                    T::reference_eigen(
                        Triangle::Upper,
                        job,
                        &mut reference,
                        &mut expected,
                        &mut work,
                        &mut rwork
                    ),
                    0
                );
                let tolerance = 32. * T::Real::epsilon().into() * n as f64;
                for (&actual, &expected) in values.iter().zip(&expected) {
                    let a: f64 = actual.into();
                    let b: f64 = expected.into();
                    assert!((a - b).abs() <= tolerance, "eigenvalues {a} and {b} differ");
                }
                measure(&col_major, |matrix| {
                    assert_eq!(
                        T::reference_eigen(
                            Triangle::Upper,
                            job,
                            matrix,
                            &mut expected,
                            &mut work,
                            &mut rwork
                        ),
                        0
                    );
                })
            };

            let rust_us = measure(&seed, |matrix| {
                heev(
                    Triangle::Upper,
                    job,
                    MatrixMut::new(matrix, n, n).unwrap(),
                    &mut values,
                )
                .expect("benchmark matrix must converge");
                black_box(&values);
            });
            print!("{routine},{precision},{name},{n},{rust_us:.4}");
            #[cfg(feature = "reference-lapack")]
            print!(",{reference_us:.4},{:.4}", reference_us / rust_us);
            println!();
        }
    }
}

fn main() {
    let mut quick = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--bench" => {}
            "--quick" => quick = true,
            "--help" | "-h" => {
                println!("lapack_symmetric_eigen [--quick]");
                return;
            }
            _ => panic!("unrecognized argument {arg}"),
        }
    }
    let sizes: &[usize] = if quick { &[8, 24] } else { &[32, 64, 128] };
    print!("routine,precision,job,n,rust_us");
    #[cfg(feature = "reference-lapack")]
    print!(",reference_us,reference_over_rust");
    println!();
    run::<f32>("syev", "f32", sizes);
    run::<f64>("syev", "f64", sizes);
    run::<Complex32>("heev", "Complex32", sizes);
    run::<Complex64>("heev", "Complex64", sizes);
}
