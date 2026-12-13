//! Packed column-major Reference LAPACK adapter used only by tests and benches.

use blas_rust::{lapack::Eigenvectors, Complex32, Complex64, MatrixScalar, Triangle};
use std::ffi::c_char;

pub trait ReferenceSymmetricEigen: MatrixScalar {
    fn reference_eigen(
        triangle: Triangle,
        job: Eigenvectors,
        a: &mut [Self],
        values: &mut [Self::Real],
        work: &mut [Self],
        rwork: &mut [Self::Real],
    ) -> i32;
}

macro_rules! bind {
    ($ty:ty, $real:ty, $symbol:ident $(, $complex:ident)?) => {
        extern "C" {
            fn $symbol(
                job: c_char, uplo: c_char, n: i32, a: *mut $ty, w: *mut $real,
                work: *mut $ty, lwork: i32, $( $complex: *mut $real, )?
            ) -> i32;
        }

        impl ReferenceSymmetricEigen for $ty {
            fn reference_eigen(
                triangle: Triangle,
                job: Eigenvectors,
                a: &mut [Self],
                values: &mut [Self::Real],
                work: &mut [Self],
                _rwork: &mut [Self::Real],
            ) -> i32 {
                let n = values.len();
                assert!(n.checked_mul(n).is_some_and(|len| len <= a.len()));
                assert!(work.len() >= (3 * n).max(1));
                $(let $complex = {
                    assert!(_rwork.len() >= (3 * n).max(1));
                    _rwork.as_mut_ptr()
                };)?
                let job = match job {
                    Eigenvectors::ValuesOnly => b'N',
                    Eigenvectors::Compute => b'V',
                } as c_char;
                let uplo = match triangle {
                    Triangle::Lower => b'L',
                    Triangle::Upper => b'U',
                } as c_char;
                // SAFETY: Packed buffers and workspaces cover the extents
                // passed to the interoperable Fortran adapter.
                unsafe {
                    $symbol(
                        job,
                        uplo,
                        i32::try_from(n).unwrap(),
                        a.as_mut_ptr(),
                        values.as_mut_ptr(),
                        work.as_mut_ptr(),
                        i32::try_from(work.len()).unwrap(),
                        $( $complex, )?
                    )
                }
            }
        }
    };
}

bind!(f32, f32, rust_ref_ssyev);
bind!(f64, f64, rust_ref_dsyev);
bind!(Complex32, f32, rust_ref_cheev, rwork);
bind!(Complex64, f64, rust_ref_zheev, rwork);
