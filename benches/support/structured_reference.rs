use super::median;
use blas_rust::Complex64;
use std::ffi::c_char;
use std::hint::black_box;

type Driver<T> = unsafe extern "C" fn(
    i32,
    c_char,
    i32,
    i32,
    i32,
    i32,
    *mut T,
    *mut T,
    *mut T,
    *mut T,
    *mut i32,
    *mut T,
    i32,
) -> i32;

macro_rules! driver {
    ($name:ident, $ty:ty) => {
        extern "C" {
            fn $name(
                task: i32,
                uplo: c_char,
                n: i32,
                nrhs: i32,
                kl: i32,
                ku: i32,
                a: *mut $ty,
                diag: *mut $ty,
                upper: *mut $ty,
                b: *mut $ty,
                pivots: *mut i32,
                work: *mut $ty,
                lwork: i32,
            ) -> i32;
        }
    };
}

driver!(rust_ref_dstructured, f64);
driver!(rust_ref_zstructured, Complex64);

extern "C" {
    fn rust_ref_dexpert(
        task: i32,
        n: i32,
        nrhs: i32,
        a: *mut f64,
        af: *mut f64,
        pivots: *const i32,
        b: *mut f64,
        x: *mut f64,
        anorm: f64,
        rcond: *mut f64,
        ferr: *mut f64,
        berr: *mut f64,
        work: *mut f64,
        rwork: *mut f64,
        iwork: *mut i32,
    ) -> i32;
}

fn column_major<T: Copy>(values: &[T], rows: usize, cols: usize) -> Vec<T> {
    (0..rows * cols)
        .map(|p| values[(p % rows) * cols + p / rows])
        .collect()
}

fn solve<T: Copy + Default>(
    driver: Driver<T>,
    task: i32,
    n: usize,
    nrhs: usize,
    bandwidth: (usize, usize),
    diagonals: (&[T], &[T], &[T]),
    b: &[T],
) -> f64 {
    let (a, d, u) = diagonals;
    let seed = (
        a.to_vec(),
        d.to_vec(),
        u.to_vec(),
        column_major(b, n, nrhs),
        vec![0; n],
        vec![T::default(); 64 * n],
    );
    median(&seed, |(a, d, u, b, pivots, work)| {
        let info = unsafe {
            driver(
                task,
                b'L' as c_char,
                n as i32,
                nrhs as i32,
                bandwidth.0 as i32,
                bandwidth.1 as i32,
                a.as_mut_ptr(),
                d.as_mut_ptr(),
                u.as_mut_ptr(),
                b.as_mut_ptr(),
                pivots.as_mut_ptr(),
                work.as_mut_ptr(),
                work.len() as i32,
            )
        };
        assert_eq!(info, 0);
    })
}

pub fn gtsv(n: usize, nrhs: usize, seed: &(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)) -> f64 {
    let (dl, d, du, b) = seed;
    solve(rust_ref_dstructured, 0, n, nrhs, (0, 0), (dl, d, du), b)
}

pub fn gbsv(n: usize, nrhs: usize, bandwidth: (usize, usize), a: &[f64], b: &[f64]) -> f64 {
    solve(
        rust_ref_dstructured,
        1,
        n,
        nrhs,
        bandwidth,
        (a, &[], &[]),
        b,
    )
}

pub fn sysv(n: usize, nrhs: usize, a: &[f64], b: &[f64]) -> f64 {
    let a = column_major(a, n, n);
    solve(rust_ref_dstructured, 2, n, nrhs, (0, 0), (&a, &[], &[]), b)
}

pub fn hesv(n: usize, nrhs: usize, a: &[Complex64], b: &[Complex64]) -> f64 {
    let a = column_major(a, n, n);
    solve(rust_ref_zstructured, 2, n, nrhs, (0, 0), (&a, &[], &[]), b)
}

pub fn expert(
    n: usize,
    nrhs: usize,
    a: &[f64],
    lu: &[f64],
    pivots: &[usize],
    b: &[f64],
    norm: Option<f64>,
) -> f64 {
    let pivots: Vec<_> = pivots.iter().map(|&pivot| (pivot + 1) as i32).collect();
    let seed = (
        column_major(a, n, n),
        column_major(lu, n, n),
        column_major(b, n, nrhs),
        vec![0.; n * nrhs],
        vec![0.; nrhs],
        vec![0.; nrhs],
        vec![0.; 4 * n],
        vec![0; n],
    );
    let task = i32::from(norm.is_none());
    median(&seed, |(a, lu, b, x, ferr, berr, work, iwork)| {
        let mut rcond = 0.;
        let mut unused_rwork = 0.;
        let info = unsafe {
            rust_ref_dexpert(
                task,
                n as i32,
                nrhs as i32,
                a.as_mut_ptr(),
                lu.as_mut_ptr(),
                pivots.as_ptr(),
                b.as_mut_ptr(),
                x.as_mut_ptr(),
                norm.unwrap_or(0.),
                &mut rcond,
                ferr.as_mut_ptr(),
                berr.as_mut_ptr(),
                work.as_mut_ptr(),
                &mut unused_rwork,
                iwork.as_mut_ptr(),
            )
        };
        assert_eq!(info, 0);
        black_box(rcond);
    })
}
