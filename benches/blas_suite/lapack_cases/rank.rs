use super::*;

pub(super) fn run(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    let (m, n, rhs) = (case.m, case.n, case.rhs);
    let (mi, ni, ri, ldb) = (m as i32, n as i32, rhs as i32, m.max(n) as i32);
    macro_rules! rank_solve {
        ($ty:ty, $real:ty, $y:literal, $ss:literal, $gelsy:path, $cutoff:expr, $tol:expr) => {{
            let a = dense::<$ty>(case, data);
            let mut permutation = vec![0; n];
            let mut vendor_permutation = vec![0; n];
            let mut singular = vec![0. as $real; m.min(n)];
            let mut rank = 0;
            let gelsy = lapacke_fn!(
                lib,
                $y,
                i32,
                i32,
                i32,
                i32,
                *mut $ty,
                i32,
                *mut $ty,
                i32,
                *mut i32,
                $real,
                *mut i32
            );
            let gelss = lapacke_fn!(
                lib,
                $ss,
                i32,
                i32,
                i32,
                i32,
                *mut $ty,
                i32,
                *mut $ty,
                i32,
                *mut $real,
                $real,
                *mut i32
            );
            dense_solve(runner, case, data, a, $tol, |mode, a, b| {
                let actual = match (mode, case.routine) {
                    (Backend::OpenBlas, Routine::Gelsy) => {
                        vendor_permutation.fill(0);
                        info(unsafe {
                            gelsy(
                                COL,
                                mi,
                                ni,
                                ri,
                                a.as_mut_ptr(),
                                mi,
                                b.as_mut_ptr(),
                                ldb,
                                vendor_permutation.as_mut_ptr(),
                                $cutoff,
                                &mut rank,
                            )
                        })?;
                        rank as usize
                    }
                    (Backend::OpenBlas, Routine::Gelss) => {
                        info(unsafe {
                            gelss(
                                COL,
                                mi,
                                ni,
                                ri,
                                a.as_mut_ptr(),
                                mi,
                                b.as_mut_ptr(),
                                ldb,
                                singular.as_mut_ptr(),
                                $cutoff,
                                &mut rank,
                            )
                        })?;
                        rank as usize
                    }
                    (_, Routine::Gelsy) => $gelsy(
                        matrix(a, m, n),
                        matrix(b, m.max(n), rhs),
                        &mut permutation,
                        $cutoff,
                    )?,
                    (_, Routine::Gelss) => lapack::gelss(
                        matrix(a, m, n).as_ref(),
                        matrix(b, m.max(n), rhs),
                        &mut singular,
                        $cutoff,
                    )?,
                    _ => unreachable!(),
                };
                check_rank(actual, m.min(n) - 1)
            });
        }};
    }
    match case.precision {
        Precision::S => rank_solve!(
            f32,
            f32,
            c"LAPACKE_sgelsy",
            c"LAPACKE_sgelss",
            lapack::gelsy,
            1e-4,
            1e-4
        ),
        Precision::C => rank_solve!(
            Complex32,
            f32,
            c"LAPACKE_cgelsy",
            c"LAPACKE_cgelss",
            lapack::complex_qr::gelsy,
            1e-4,
            1e-4
        ),
        Precision::Z => rank_solve!(
            Complex64,
            f64,
            c"LAPACKE_zgelsy",
            c"LAPACKE_zgelss",
            lapack::complex_qr::gelsy,
            1e-9,
            1e-8
        ),
        Precision::D => rank_solve!(
            f64,
            f64,
            c"LAPACKE_dgelsy",
            c"LAPACKE_dgelss",
            lapack::gelsy,
            1e-9,
            if case.fixture == Fixture::Cutoff {
                1e-6
            } else {
                1e-8
            }
        ),
    }
}
