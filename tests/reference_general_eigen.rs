#![cfg(feature = "reference-lapack")]

use blas_rust::{
    lapack::{gees, geev, gges, ggev, GeneralEigenvectors},
    Complex64, MatrixRef,
};

#[path = "support/reference_general_eigen.rs"]
mod oracle;

type C = Complex64;
const ZERO: C = C::new(0., 0.);
const ONE: C = C::new(1., 0.);

fn dense(n: usize, seed: usize) -> Vec<C> {
    (0..n * n)
        .map(|p| {
            let (i, j) = (p / n, p % n);
            let re = (47 * i + 21 * j + 3 * i * j + seed) % 101;
            let im = (31 * i + 37 * j + 7 * i * j + 3 * seed) % 97;
            C::new(re as f64 / 101. - 0.5, im as f64 / 97. - 0.5)
        })
        .collect()
}

fn reference(a: &[C], b: Option<&[C]>, n: usize, task: i32) -> (Vec<C>, Vec<C>) {
    let column_major =
        |src: &[C]| -> Vec<C> { (0..n * n).map(|p| src[p % n * n + p / n]).collect() };
    let a = column_major(a);
    let b = b.map(column_major);
    let mut reference = oracle::ReferenceSpectrum::new(n);
    reference.reset(&a, b.as_deref());
    reference.run(task);
    let (alpha, beta) = reference.spectrum();
    (alpha.to_vec(), beta.to_vec())
}

fn magnitude(z: C) -> f64 {
    z.re.hypot(z.im)
}

fn assert_spectrum(alpha: &[C], beta: &[C], expected: &(Vec<C>, Vec<C>)) {
    let (reference_alpha, reference_beta) = expected;
    assert_eq!(alpha.len(), reference_alpha.len());
    assert_eq!(beta.len(), reference_beta.len());
    let mut remaining: Vec<_> = reference_alpha.iter().zip(reference_beta).collect();
    for (&a, &b) in alpha.iter().zip(beta) {
        let (best, error) = remaining
            .iter()
            .enumerate()
            .map(|(index, (&ra, &rb))| {
                let normalizer = (magnitude(a) + magnitude(b)) * (magnitude(ra) + magnitude(rb));
                (index, magnitude(a * rb - ra * b) / normalizer)
            })
            .min_by(|(_, x), (_, y)| x.total_cmp(y))
            .unwrap();
        assert!(error < 1e-10, "could not match ({a:?}, {b:?}): {error}");
        remaining.swap_remove(best);
    }
}

#[test]
fn geev_and_gees_match_the_reference_general_spectrum() {
    let n = 11;
    let a = dense(n, 19);
    let expected_eigen = reference(&a, None, n, 0);
    let expected_schur = reference(&a, None, n, 4);
    let a = MatrixRef::new(&a, n, n).unwrap();
    let eigen = geev(a, GeneralEigenvectors::ValuesOnly).unwrap();
    let schur = gees(a).unwrap();
    assert_spectrum(&eigen.values, &vec![ONE; n], &expected_eigen);
    assert_spectrum(&schur.values, &vec![ONE; n], &expected_schur);
}

#[test]
fn ggev_and_gges_match_reference_with_finite_and_infinite_values() {
    let n = 9;
    let mut a = dense(n, 17);
    let mut b = dense(n, 41);
    for i in 0..n {
        a[i * n + i] = a[i * n + i] + C::new(1. + i as f64 / 4., 0.);
        b[i * n + i] = b[i * n + i] + C::new(2., 0.);
    }
    for singular_b in [false, true] {
        if singular_b {
            b[n * (n - 1)..].fill(ZERO);
        }
        let expected_eigen = reference(&a, Some(&b), n, 1);
        let expected_schur = reference(&a, Some(&b), n, 5);
        let a = MatrixRef::new(&a, n, n).unwrap();
        let b = MatrixRef::new(&b, n, n).unwrap();
        let eigen = ggev(a, b, GeneralEigenvectors::ValuesOnly).unwrap();
        let schur = gges(a, b).unwrap();
        assert_spectrum(&eigen.alpha, &eigen.beta, &expected_eigen);
        assert_spectrum(&schur.alpha, &schur.beta, &expected_schur);
        assert_eq!(
            eigen.beta.iter().filter(|&&b| b == ZERO).count(),
            usize::from(singular_b)
        );
    }
}
