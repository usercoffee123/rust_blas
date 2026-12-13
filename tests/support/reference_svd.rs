//! Checked column-major bindings for the SVD benchmark and reference tests.

use blas_rust::{lapack::SvdScalar, Complex32, Complex64};

#[derive(Clone, Copy)]
pub enum SvdTask<R> {
    Values,
    Thin,
    LeastSquares { nrhs: usize, rcond: R },
}

pub struct Buffers<'a, T: SvdScalar> {
    pub a: &'a mut [T],
    pub s: &'a mut [T::Real],
    pub u: &'a mut [T],
    pub vh: &'a mut [T],
    pub b: &'a mut [T],
    pub work: &'a mut [T],
    pub rwork: &'a mut [T::Real],
}

pub trait ReferenceSvd: SvdScalar {
    fn reference_svd(
        task: SvdTask<Self::Real>,
        m: usize,
        n: usize,
        data: Buffers<'_, Self>,
    ) -> (i32, usize);
}

macro_rules! bind {
    ($ty:ty, $real:ty, $symbol:ident) => {
        extern "C" {
            fn $symbol(
                task: i32,
                m: i32,
                n: i32,
                nrhs: i32,
                a: *mut $ty,
                s: *mut $real,
                u: *mut $ty,
                vh: *mut $ty,
                b: *mut $ty,
                rcond: $real,
                rank: *mut i32,
                work: *mut $ty,
                lwork: i32,
                rwork: *mut $real,
            ) -> i32;
        }
        impl ReferenceSvd for $ty {
            fn reference_svd(
                task: SvdTask<$real>,
                m: usize,
                n: usize,
                data: Buffers<'_, Self>,
            ) -> (i32, usize) {
                let k = m.min(n);
                assert!(m.checked_mul(n).is_some_and(|len| len <= data.a.len()));
                assert!(data.s.len() >= k && !data.work.is_empty());
                assert!(k.checked_mul(5).is_some_and(|len| len <= data.rwork.len()));
                let (job, nrhs, rcond) = match task {
                    SvdTask::Values => (0, 0, 0.),
                    SvdTask::Thin => {
                        assert!(m.checked_mul(k).is_some_and(|len| len <= data.u.len()));
                        assert!(n.checked_mul(k).is_some_and(|len| len <= data.vh.len()));
                        (1, 0, 0.)
                    }
                    SvdTask::LeastSquares { nrhs, rcond } => {
                        assert!(m
                            .max(n)
                            .checked_mul(nrhs)
                            .is_some_and(|len| len <= data.b.len()));
                        (2, nrhs, rcond)
                    }
                };
                let dim = |value| i32::try_from(value).unwrap();
                let mut rank = 0;
                // SAFETY: The mode-specific spans and Fortran leading dimensions
                // have been checked. The shim passes all scalars with a C ABI.
                let info = unsafe {
                    $symbol(
                        job,
                        dim(m),
                        dim(n),
                        dim(nrhs),
                        data.a.as_mut_ptr(),
                        data.s.as_mut_ptr(),
                        data.u.as_mut_ptr(),
                        data.vh.as_mut_ptr(),
                        data.b.as_mut_ptr(),
                        rcond,
                        &mut rank,
                        data.work.as_mut_ptr(),
                        dim(data.work.len()),
                        data.rwork.as_mut_ptr(),
                    )
                };
                (info, rank.try_into().unwrap())
            }
        }
    };
}
bind!(f32, f32, rust_ref_ssvd);
bind!(f64, f64, rust_ref_dsvd);
bind!(Complex32, f32, rust_ref_csvd);
bind!(Complex64, f64, rust_ref_zsvd);
