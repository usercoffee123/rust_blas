#![cfg(feature = "reference-lapack")]

use blas_rust::{
    lapack::{
        gbsv, gecon, gerfs, getrf, gtsv, hesv, sysv, ConditionNorm, LapackScalar, SymmetricPivot,
    },
    Complex32, Complex64, MatrixMut, MatrixRef, MatrixScalar, Transpose, Triangle,
};
use std::ffi::c_char;

macro_rules! parity {
    ($module:ident, $ty:ty, $real:ty, $make:expr, $driver:ident, $symbol:ident, $expert:ident, $tol:expr) => {
        mod $module {
            use super::*;
            type T = $ty;

            extern "C" {
                fn $symbol(
                    task: i32,
                    uplo: c_char,
                    n: i32,
                    nrhs: i32,
                    kl: i32,
                    ku: i32,
                    a: *mut T,
                    diag: *mut T,
                    upper: *mut T,
                    b: *mut T,
                    pivots: *mut i32,
                    work: *mut T,
                    lwork: i32,
                ) -> i32;
                fn $expert(
                    task: i32,
                    n: i32,
                    nrhs: i32,
                    a: *mut T,
                    af: *mut T,
                    pivots: *const i32,
                    b: *mut T,
                    x: *mut T,
                    norm: $real,
                    rcond: *mut $real,
                    ferr: *mut $real,
                    berr: *mut $real,
                    work: *mut T,
                    rwork: *mut $real,
                    iwork: *mut i32,
                ) -> i32;
            }

            #[test]
            fn diagonal_condition_and_refinement_match() {
                let (n, nrhs) = (6, 2);
                let mut a = vec![T::zero(); n * n];
                for i in 0..n {
                    a[i * n + i] = make(1. + i as f64, 0.);
                }
                let x: Vec<_> = (0..n * nrhs)
                    .map(|p| make((p + 1) as f64 / 16., (p % 5) as f64 / 8.))
                    .collect();
                let b = solve(&a, n, &x, nrhs);
                let mut lu = a.clone();
                let mut pivots = vec![0; n];
                getrf(MatrixMut::new(&mut lu, n, n).unwrap(), &mut pivots).unwrap();
                let estimate = gecon(
                    ConditionNorm::One,
                    MatrixRef::new(&lu, n, n).unwrap(),
                    n as $real,
                )
                .unwrap();
                let mut approx = vec![T::zero(); n * nrhs];
                let mut ferr = vec![0.; nrhs];
                let mut berr = vec![0.; nrhs];
                gerfs(
                    Transpose::None,
                    MatrixRef::new(&a, n, n).unwrap(),
                    MatrixRef::new(&lu, n, n).unwrap(),
                    &pivots,
                    MatrixRef::new(&b, n, nrhs).unwrap(),
                    MatrixMut::new(&mut approx, n, nrhs).unwrap(),
                    &mut ferr,
                    &mut berr,
                )
                .unwrap();
                let mut a = col(&a, n, n);
                let mut lu = col(&lu, n, n);
                let pivots: Vec<_> = pivots.into_iter().map(|index| index as i32 + 1).collect();
                let mut b = col(&b, n, nrhs);
                let mut other = vec![T::zero(); n * nrhs];
                let mut condition = 0.;
                let mut f = vec![0.; nrhs];
                let mut e = vec![0.; nrhs];
                let mut work = vec![T::zero(); 4 * n];
                let mut rwork = vec![0.; 2 * n];
                let mut iwork = vec![0; n];
                for task in 0..2 {
                    // SAFETY: The matrices are packed column-major, pivots
                    // are one-based, and work arrays cover both expert drivers.
                    let info = unsafe {
                        $expert(
                            task,
                            n as _,
                            nrhs as _,
                            a.as_mut_ptr(),
                            lu.as_mut_ptr(),
                            pivots.as_ptr(),
                            b.as_mut_ptr(),
                            other.as_mut_ptr(),
                            n as $real,
                            &mut condition,
                            f.as_mut_ptr(),
                            e.as_mut_ptr(),
                            work.as_mut_ptr(),
                            rwork.as_mut_ptr(),
                            iwork.as_mut_ptr(),
                        )
                    };
                    assert_eq!(info, 0);
                }
                assert!((estimate - condition).abs() < $tol);
                assert!(berr.iter().all(|&v| v < $tol));
                compare(&approx, &other, &x, n, nrhs);
            }

            fn make(re: f64, im: f64) -> T {
                ($make)(re, im)
            }

            fn solve(a: &[T], n: usize, x: &[T], nrhs: usize) -> Vec<T> {
                (0..n * nrhs)
                    .map(|p| {
                        let (i, j) = (p / nrhs, p % nrhs);
                        (0..n).fold(T::zero(), |sum, k| sum + a[i * n + k] * x[k * nrhs + j])
                    })
                    .collect()
            }

            fn col(a: &[T], rows: usize, cols: usize) -> Vec<T> {
                (0..rows * cols)
                    .map(|i| a[(i % rows) * cols + i / rows])
                    .collect()
            }

            fn compare(rust: &[T], reference: &[T], exact: &[T], n: usize, nrhs: usize) {
                for i in 0..n {
                    for j in 0..nrhs {
                        let x = rust[i * nrhs + j];
                        for expected in [reference[j * n + i], exact[i * nrhs + j]] {
                            assert!(
                                (x - expected).euclidean_magnitude()
                                    <= $tol * (1. + expected.euclidean_magnitude())
                            );
                        }
                    }
                }
            }

            #[test]
            fn banded_and_tridiagonal_match() {
                let (n, nrhs) = (17, 3);
                let x: Vec<_> = (0..n * nrhs)
                    .map(|i| make((i % 7) as f64 / 3., (i % 11) as f64 / 7.))
                    .collect();
                for (kl, ku) in [(1, 1), (2, 3)] {
                    let ld = 2 * kl + ku + 1;
                    let mut packed = vec![T::zero(); n * ld];
                    let mut a = vec![T::zero(); n * n];
                    for j in 0..n {
                        for i in j.saturating_sub(ku)..(j + kl + 1).min(n) {
                            let entry = if i == j {
                                make(if i == 0 { 0.4 } else { 8. }, 0.)
                            } else {
                                make(
                                    1. + ((i * 3 + j) % 3) as f64 / 13.,
                                    (i as f64 - j as f64) / 17.,
                                )
                            };
                            packed[j * ld + kl + ku + i - j] = entry;
                            a[i * n + j] = entry;
                        }
                    }
                    let mut actual = solve(&a, n, &x, nrhs);
                    let mut reference = col(&actual, n, nrhs);
                    let mut info_pivots = vec![0_i32; n];
                    let info = if kl == 1 {
                        let mut dl: Vec<_> = (1..n).map(|i| a[i * n + i - 1]).collect();
                        let mut d: Vec<_> = (0..n).map(|i| a[i * n + i]).collect();
                        let mut du: Vec<_> = (0..n - 1).map(|i| a[i * n + i + 1]).collect();
                        let (mut rdl, mut rd, mut rdu) = (dl.clone(), d.clone(), du.clone());
                        gtsv(
                            &mut dl,
                            &mut d,
                            &mut du,
                            MatrixMut::new(&mut actual, n, nrhs).unwrap(),
                        )
                        .unwrap();
                        // SAFETY: Three diagonals and column-major RHS match the checked sizes.
                        unsafe {
                            $symbol(
                                0,
                                b'L' as _,
                                n as _,
                                nrhs as _,
                                0,
                                0,
                                rdl.as_mut_ptr(),
                                rd.as_mut_ptr(),
                                rdu.as_mut_ptr(),
                                reference.as_mut_ptr(),
                                info_pivots.as_mut_ptr(),
                                [].as_mut_ptr(),
                                0,
                            )
                        }
                    } else {
                        let mut other_packed = packed.clone();
                        gbsv(
                            kl,
                            ku,
                            MatrixMut::new(&mut packed, n, ld).unwrap(),
                            &mut vec![0; n],
                            MatrixMut::new(&mut actual, n, nrhs).unwrap(),
                        )
                        .unwrap();
                        // SAFETY: Expanded AB slots are consecutive per column; the RHS is packed.
                        unsafe {
                            $symbol(
                                1,
                                b'L' as _,
                                n as _,
                                nrhs as _,
                                kl as _,
                                ku as _,
                                other_packed.as_mut_ptr(),
                                [].as_mut_ptr(),
                                [].as_mut_ptr(),
                                reference.as_mut_ptr(),
                                info_pivots.as_mut_ptr(),
                                [].as_mut_ptr(),
                                0,
                            )
                        }
                    };
                    assert_eq!(info, 0);
                    compare(&actual, &reference, &x, n, nrhs);
                }
            }

            #[test]
            fn indefinite_pivoted_solve_matches() {
                let (n, nrhs) = (11, 2);
                let mut a = vec![T::zero(); n * n];
                a[n] = make(2., -1.);
                a[1] = a[n].conj();
                for i in 2..n {
                    a[i * n + i] = make(if i % 2 == 0 { 7. } else { -6. }, 0.);
                    let z = make(i as f64 / 13., i as f64 / 11.);
                    a[i * n + 1] = z;
                    a[n + i] = z.conj();
                }
                let x: Vec<_> = (0..n * nrhs)
                    .map(|i| make((i % 7) as f64 / 3., (i % 11) as f64 / 7.))
                    .collect();
                let b = solve(&a, n, &x, nrhs);
                for (triangle, uplo) in [(Triangle::Lower, b'L'), (Triangle::Upper, b'U')] {
                    let mut factored = a.clone();
                    let mut actual = b.clone();
                    let mut reference = col(&b, n, nrhs);
                    let mut other_a = col(&a, n, n);
                    let mut other_pivots = vec![0_i32; n];
                    let mut work = vec![T::zero(); 128 * n];
                    $driver(
                        triangle,
                        MatrixMut::new(&mut factored, n, n).unwrap(),
                        &mut vec![SymmetricPivot::Single(0); n],
                        MatrixMut::new(&mut actual, n, nrhs).unwrap(),
                    )
                    .unwrap();
                    // SAFETY: Square factors, pivots, workspace, and RHS are
                    // allocated with the dimensions given to the adapter.
                    let info = unsafe {
                        $symbol(
                            2,
                            uplo as _,
                            n as _,
                            nrhs as _,
                            0,
                            0,
                            other_a.as_mut_ptr(),
                            [].as_mut_ptr(),
                            [].as_mut_ptr(),
                            reference.as_mut_ptr(),
                            other_pivots.as_mut_ptr(),
                            work.as_mut_ptr(),
                            work.len() as _,
                        )
                    };
                    assert_eq!(info, 0);
                    compare(&actual, &reference, &x, n, nrhs);
                }
            }
        }
    };
}

parity!(
    ss,
    f32,
    f32,
    |re: f64, _| re as f32,
    sysv,
    rust_ref_sstructured,
    rust_ref_sexpert,
    4e-5
);
parity!(
    dd,
    f64,
    f64,
    |re: f64, _| re,
    sysv,
    rust_ref_dstructured,
    rust_ref_dexpert,
    3e-12
);
parity!(
    cc,
    Complex32,
    f32,
    |re: f64, im: f64| Complex32::new(re as f32, im as f32),
    hesv,
    rust_ref_cstructured,
    rust_ref_cexpert,
    4e-5
);
parity!(
    zz,
    Complex64,
    f64,
    Complex64::new,
    hesv,
    rust_ref_zstructured,
    rust_ref_zexpert,
    3e-12
);
