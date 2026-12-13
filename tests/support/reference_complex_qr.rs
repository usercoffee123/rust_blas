//! Checked column-major test and benchmark wrappers for complex Reference LAPACK.
use blas_rust::{lapack::complex_qr::LapackComplex, Complex32, Complex64};

#[derive(Clone, Copy)]
pub enum Routine {
    Factor,
    Form,
    Apply { right: bool, adjoint: bool },
    Solve { adjoint: bool },
    Pivot,
    Rank,
}

pub struct Call {
    pub routine: Routine,
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

pub struct Buffers<T: LapackComplex> {
    pub a: Vec<T>,
    pub tau: Vec<T>,
    pub b: Vec<T>,
    pub pivots: Vec<i32>,
    pub work: Vec<T>,
    pub real_work: Vec<T::Real>,
}

pub trait ReferenceComplexQr: LapackComplex {
    fn reference_qr(call: Call, rcond: Self::Real, buffers: &mut Buffers<Self>) -> (i32, usize);
}

macro_rules! bind {
    ($ty:ty, $real:ty, $symbol:ident) => {
        extern "C" {
            fn $symbol(
                task: i32,
                side: i8,
                trans: i8,
                m: i32,
                n: i32,
                k: i32,
                a: *mut $ty,
                lda: i32,
                tau: *mut $ty,
                b: *mut $ty,
                ldb: i32,
                jpvt: *mut i32,
                rcond: $real,
                rank: *mut i32,
                work: *mut $ty,
                lwork: i32,
                rwork: *mut $real,
            ) -> i32;
        }

        impl ReferenceComplexQr for $ty {
            fn reference_qr(call: Call, rcond: $real, buffers: &mut Buffers<Self>) -> (i32, usize) {
                let Call { routine, m, n, k } = call;
                let (task, am, an, bm, bn, taus, right, adjoint) = match routine {
                    Routine::Factor => (0, m, n, 0, 0, m.min(n), false, false),
                    Routine::Form => {
                        assert!(k <= n && n <= m);
                        (1, m, n, 0, 0, k, false, false)
                    }
                    Routine::Apply { right, adjoint } => {
                        let order = if right { n } else { m };
                        assert!(k <= order);
                        (2, order, k, m, n, k, right, adjoint)
                    }
                    Routine::Solve { adjoint } => (3, m, n, m.max(n), k, 0, false, adjoint),
                    Routine::Pivot => (4, m, n, 0, 0, m.min(n), false, false),
                    Routine::Rank => (5, m, n, m.max(n), k, 0, false, false),
                };
                let Buffers {
                    a,
                    tau,
                    b,
                    pivots,
                    work,
                    real_work,
                } = buffers;
                assert!(am.checked_mul(an).is_some_and(|s| s <= a.len()));
                assert!(bm.checked_mul(bn).is_some_and(|s| s <= b.len()));
                assert!(tau.len() >= taus);
                assert!(!work.is_empty());
                if matches!(routine, Routine::Rank | Routine::Pivot) {
                    assert!(n.checked_mul(2).is_some_and(|s| s <= real_work.len()));
                    pivots[..n].fill(0);
                }
                let dim = |x| i32::try_from(x).unwrap();
                let mut rank = 0;
                // SAFETY: The checked buffers cover the packed column-major arrays.
                // The Fortran adapter accepts C-compatible scalar and pointer arguments.
                let result = unsafe {
                    $symbol(
                        task,
                        if right { b'R' } else { b'L' } as i8,
                        if adjoint { b'C' } else { b'N' } as i8,
                        dim(m),
                        dim(n),
                        dim(k),
                        a.as_mut_ptr(),
                        dim(am.max(1)),
                        tau.as_mut_ptr(),
                        b.as_mut_ptr(),
                        dim(bm.max(1)),
                        pivots.as_mut_ptr(),
                        rcond,
                        &mut rank,
                        work.as_mut_ptr(),
                        dim(work.len()),
                        real_work.as_mut_ptr(),
                    )
                };
                (result, usize::try_from(rank).unwrap())
            }
        }
    };
}

bind!(Complex32, f32, rust_ref_cqr_full);
bind!(Complex64, f64, rust_ref_zqr_full);
