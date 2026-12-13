//! Packed column-major wrappers around the Reference LAPACK rank routines.

pub trait ReferenceRank: Sized {
    #[allow(clippy::too_many_arguments)]
    fn reference_rank(
        m: usize,
        n: usize,
        nrhs: usize,
        a: &mut [Self],
        pivots: &mut [i32],
        tau: &mut [Self],
        b: &mut [Self],
        rcond: Option<Self>,
        work: &mut [Self],
    ) -> (i32, usize);
}

macro_rules! bind {
    ($ty:ty, $symbol:ident) => {
        extern "C" {
            fn $symbol(
                solve: i32,
                m: i32,
                n: i32,
                nrhs: i32,
                a: *mut $ty,
                pivots: *mut i32,
                tau: *mut $ty,
                b: *mut $ty,
                rcond: $ty,
                rank: *mut i32,
                work: *mut $ty,
                lwork: i32,
            ) -> i32;
        }
        impl ReferenceRank for $ty {
            fn reference_rank(
                m: usize,
                n: usize,
                nrhs: usize,
                a: &mut [Self],
                pivots: &mut [i32],
                tau: &mut [Self],
                b: &mut [Self],
                rcond: Option<Self>,
                work: &mut [Self],
            ) -> (i32, usize) {
                assert!(m.checked_mul(n).is_some_and(|len| len <= a.len()));
                assert!(pivots.len() >= n && !work.is_empty());
                if rcond.is_some() {
                    assert!(m.max(n).checked_mul(nrhs).is_some_and(|len| len <= b.len()));
                } else {
                    assert!(tau.len() >= m.min(n));
                }
                pivots[..n].fill(0);
                let dim = |v| i32::try_from(v).unwrap();
                let mut rank = 0;
                // SAFETY: Checked slices cover the selected packed layouts.
                // The Fortran adapters use interoperable parameter types.
                let status = unsafe {
                    $symbol(
                        rcond.is_some().into(),
                        dim(m),
                        dim(n),
                        dim(nrhs),
                        a.as_mut_ptr(),
                        pivots.as_mut_ptr(),
                        tau.as_mut_ptr(),
                        b.as_mut_ptr(),
                        rcond.unwrap_or(0.),
                        &mut rank,
                        work.as_mut_ptr(),
                        dim(work.len()),
                    )
                };
                (status, usize::try_from(rank).unwrap())
            }
        }
    };
}

bind!(f32, rust_ref_srank);
bind!(f64, rust_ref_drank);
