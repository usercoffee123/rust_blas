//! Column-major wrappers for the reference-only Fortran test and bench oracle.

use std::ffi::c_char;

pub trait ReferenceLapack: Sized {
    fn getrf(m: usize, n: usize, a: &mut [Self], pivots: &mut [i32]) -> i32;
    fn getrs(
        transpose: u8,
        n: usize,
        nrhs: usize,
        a: &[Self],
        pivots: &[i32],
        b: &mut [Self],
    ) -> i32;
    fn gesv(n: usize, nrhs: usize, a: &mut [Self], pivots: &mut [i32], b: &mut [Self]) -> i32;
    fn potrf(uplo: u8, n: usize, a: &mut [Self]) -> i32;
    fn potrs(uplo: u8, n: usize, nrhs: usize, a: &[Self], b: &mut [Self]) -> i32;
    fn posv(uplo: u8, n: usize, nrhs: usize, a: &mut [Self], b: &mut [Self]) -> i32;
}

fn matrix_dims(rows: usize, cols: usize, len: usize) -> (i32, i32) {
    assert!(rows.checked_mul(cols).is_some_and(|size| len >= size));
    (i32::try_from(rows).unwrap(), i32::try_from(cols).unwrap())
}

fn check_triangle(uplo: u8) {
    assert!(matches!(uplo, b'L' | b'U'));
}

macro_rules! bind_reference_lapack {
    ($ty:ty, $getrf:ident, $getrs:ident, $gesv:ident, $potrf:ident, $potrs:ident, $posv:ident) => {
        extern "C" {
            fn $getrf(m: i32, n: i32, a: *mut $ty, pivots: *mut i32) -> i32;
            fn $getrs(
                transpose: c_char,
                n: i32,
                nrhs: i32,
                a: *const $ty,
                pivots: *const i32,
                b: *mut $ty,
            ) -> i32;
            fn $gesv(n: i32, nrhs: i32, a: *mut $ty, pivots: *mut i32, b: *mut $ty) -> i32;
            fn $potrf(uplo: c_char, n: i32, a: *mut $ty) -> i32;
            fn $potrs(uplo: c_char, n: i32, nrhs: i32, a: *const $ty, b: *mut $ty) -> i32;
            fn $posv(uplo: c_char, n: i32, nrhs: i32, a: *mut $ty, b: *mut $ty) -> i32;
        }

        impl ReferenceLapack for $ty {
            fn getrf(m: usize, n: usize, a: &mut [Self], pivots: &mut [i32]) -> i32 {
                assert!(pivots.len() >= m.min(n));
                let (m, n) = matrix_dims(m, n, a.len());
                // SAFETY: Checked dimensions match the column-major storage.
                unsafe { $getrf(m, n, a.as_mut_ptr(), pivots.as_mut_ptr()) }
            }

            fn getrs(
                transpose: u8,
                n: usize,
                nrhs: usize,
                a: &[Self],
                pivots: &[i32],
                b: &mut [Self],
            ) -> i32 {
                assert!(matches!(transpose, b'N' | b'T' | b'C'));
                matrix_dims(n, n, a.len());
                let (order, nrhs) = matrix_dims(n, nrhs, b.len());
                // LAPACK uses pivots as unchecked one-based row indices.
                assert!(pivots[..n]
                    .iter()
                    .all(|&pivot| (1..=order).contains(&pivot)));
                // SAFETY: All storage spans, pivot indices and option bytes were checked.
                unsafe {
                    $getrs(
                        transpose as c_char,
                        order,
                        nrhs,
                        a.as_ptr(),
                        pivots.as_ptr(),
                        b.as_mut_ptr(),
                    )
                }
            }

            fn gesv(
                n: usize,
                nrhs: usize,
                a: &mut [Self],
                pivots: &mut [i32],
                b: &mut [Self],
            ) -> i32 {
                assert!(pivots.len() >= n);
                matrix_dims(n, n, a.len());
                let (n, nrhs) = matrix_dims(n, nrhs, b.len());
                // SAFETY: Checked dimensions match the column-major storage.
                unsafe { $gesv(n, nrhs, a.as_mut_ptr(), pivots.as_mut_ptr(), b.as_mut_ptr()) }
            }

            fn potrf(uplo: u8, n: usize, a: &mut [Self]) -> i32 {
                check_triangle(uplo);
                let (n, _) = matrix_dims(n, n, a.len());
                // SAFETY: Checked dimensions and option byte match the column-major storage.
                unsafe { $potrf(uplo as c_char, n, a.as_mut_ptr()) }
            }

            fn potrs(uplo: u8, n: usize, nrhs: usize, a: &[Self], b: &mut [Self]) -> i32 {
                check_triangle(uplo);
                matrix_dims(n, n, a.len());
                let (n, nrhs) = matrix_dims(n, nrhs, b.len());
                // SAFETY: Checked dimensions and option byte match the column-major storage.
                unsafe { $potrs(uplo as c_char, n, nrhs, a.as_ptr(), b.as_mut_ptr()) }
            }

            fn posv(uplo: u8, n: usize, nrhs: usize, a: &mut [Self], b: &mut [Self]) -> i32 {
                check_triangle(uplo);
                matrix_dims(n, n, a.len());
                let (n, nrhs) = matrix_dims(n, nrhs, b.len());
                // SAFETY: Checked dimensions and option byte match the column-major storage.
                unsafe { $posv(uplo as c_char, n, nrhs, a.as_mut_ptr(), b.as_mut_ptr()) }
            }
        }
    };
}

bind_reference_lapack!(
    f32,
    rust_ref_sgetrf,
    rust_ref_sgetrs,
    rust_ref_sgesv,
    rust_ref_spotrf,
    rust_ref_spotrs,
    rust_ref_sposv
);
bind_reference_lapack!(
    f64,
    rust_ref_dgetrf,
    rust_ref_dgetrs,
    rust_ref_dgesv,
    rust_ref_dpotrf,
    rust_ref_dpotrs,
    rust_ref_dposv
);

bind_reference_lapack!(
    blas_rust::Complex32,
    rust_ref_cgetrf,
    rust_ref_cgetrs,
    rust_ref_cgesv,
    rust_ref_cpotrf,
    rust_ref_cpotrs,
    rust_ref_cposv
);

bind_reference_lapack!(
    blas_rust::Complex64,
    rust_ref_zgetrf,
    rust_ref_zgetrs,
    rust_ref_zgesv,
    rust_ref_zpotrf,
    rust_ref_zpotrs,
    rust_ref_zposv
);
