//! Test and benchmark wrappers for column-major Reference LAPACK.
use std::ffi::c_char;

#[derive(Clone, Copy)]
pub enum Routine {
    Factor,
    Form,
    Apply { right: bool, transpose: bool },
    Solve { transpose: bool },
}

pub trait ReferenceQr: Sized {
    #[allow(clippy::too_many_arguments)]
    fn reference_qr(
        routine: Routine,
        m: usize,
        n: usize,
        k: usize,
        a: &mut [Self],
        tau: &mut [Self],
        b: &mut [Self],
        work: &mut [Self],
    ) -> i32;
}

macro_rules! bind {
    ($ty:ty, $symbol:ident) => {
        extern "C" {
            fn $symbol(
                task: i32,
                side: c_char,
                trans: c_char,
                m: i32,
                n: i32,
                k: i32,
                a: *mut $ty,
                lda: i32,
                tau: *mut $ty,
                b: *mut $ty,
                ldb: i32,
                work: *mut $ty,
                lwork: i32,
            ) -> i32;
        }

        impl ReferenceQr for $ty {
            fn reference_qr(
                routine: Routine,
                m: usize,
                n: usize,
                k: usize,
                a: &mut [Self],
                tau: &mut [Self],
                b: &mut [Self],
                work: &mut [Self],
            ) -> i32 {
                let (task, a_rows, a_cols, b_rows, b_cols, nt, right, transpose) = match routine {
                    Routine::Factor => (0, m, n, 0, 0, m.min(n), false, false),
                    Routine::Form => {
                        assert!(k <= n && n <= m);
                        (1, m, n, 0, 0, k, false, false)
                    }
                    Routine::Apply { right, transpose } => {
                        let order = if right { n } else { m };
                        assert!(k <= order);
                        (2, order, k, m, n, k, right, transpose)
                    }
                    Routine::Solve { transpose } => (3, m, n, m.max(n), k, 0, false, transpose),
                };
                assert!(a_rows.checked_mul(a_cols).is_some_and(|len| len <= a.len()));
                assert!(b_rows.checked_mul(b_cols).is_some_and(|len| len <= b.len()));
                assert!(tau.len() >= nt && !work.is_empty());
                let int = |x| i32::try_from(x).unwrap();
                // SAFETY: Shapes match packed column-major storage and the
                // adapters accept interoperable scalar and pointer arguments.
                unsafe {
                    $symbol(
                        task,
                        if right { b'R' } else { b'L' } as c_char,
                        if transpose { b'T' } else { b'N' } as c_char,
                        int(m),
                        int(n),
                        int(k),
                        a.as_mut_ptr(),
                        int(a_rows.max(1)),
                        tau.as_mut_ptr(),
                        b.as_mut_ptr(),
                        int(b_rows.max(1)),
                        work.as_mut_ptr(),
                        int(work.len()),
                    )
                }
            }
        }
    };
}

bind!(f32, rust_ref_sqr);
bind!(f64, rust_ref_dqr);
