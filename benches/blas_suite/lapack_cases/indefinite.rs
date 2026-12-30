use super::*;
use blas_rust::{
    lapack::{LapackReal, LapackScalar, SymmetricPivot},
    MatrixRef,
};

type Factor<T> = unsafe extern "C" fn(i32, c_char, i32, *mut T, i32, *mut i32, *mut T, i32) -> i32;
type Solve<T> =
    unsafe extern "C" fn(i32, c_char, i32, i32, *const T, i32, *const i32, *mut T, i32) -> i32;

struct Factors<T> {
    a: Buffers<T>,
    pivots: Vec<SymmetricPivot>,
    vendor_pivots: Vec<i32>,
}

pub(super) fn matrix_fixture<T: Value>(n: usize, data: &mut Data, hermitian: bool) -> Vec<T> {
    let small = T::from_parts(0.125 / n as f64, 0.);
    let mut a = vec![T::zero(); n * n];
    for i in 2..n {
        a[i * n + i] = T::from_parts(if i % 2 == 0 { 2. } else { -2. }, 0.);
        for j in 0..i {
            let value = data.make::<T>() * small;
            a[i * n + j] = value;
            a[j * n + i] = if hermitian { value.conj() } else { value };
        }
    }
    // A zero diagonal and a dominating off-diagonal force a leading 2×2 pivot.
    let value = T::from_parts(1.75, 0.375);
    a[n] = value;
    a[1] = if hermitian { value.conj() } else { value };
    a
}

fn read_solution<T: Value>(b: &[T], mode: Backend, n: usize, rhs: usize) -> Vec<Complex64> {
    (0..n * rhs)
        .map(|p| {
            let (i, j) = (p / rhs, p % rhs);
            b[if mode == Backend::OpenBlas {
                j * n + i
            } else {
                i * rhs + j
            }]
            .complex()
        })
        .collect()
}

fn run_typed<T: Value + LapackScalar>(
    runner: &mut Runner,
    case: &Case,
    data: &mut Data,
    vendor_factor: Factor<T>,
    vendor_solve: Solve<T>,
) where
    T::Real: LapackReal,
{
    let hermitian = matches!(case.routine, Routine::Hetrf | Routine::Hetrs);
    let (n, rhs) = (case.n, case.rhs.max(3));
    let (ni, ri) = (n as i32, rhs as i32);
    let a = matrix_fixture::<T>(n, data, hermitian);
    let exact: Vec<T> = (0..n * rhs).map(|_| data.make()).collect();
    let rhs_seed: Vec<T> = (0..n * rhs)
        .map(|p| {
            let (i, j) = (p / rhs, p % rhs);
            (0..n).fold(T::zero(), |sum, k| sum + a[i * n + k] * exact[k * rhs + j])
        })
        .collect();
    let expected: Vec<_> = exact.into_iter().map(Value::complex).collect();
    let mut factors = Factors {
        a: Buffers::new(a, n, n),
        pivots: vec![SymmetricPivot::default(); n],
        vendor_pivots: vec![0; n],
    };
    let mut work = queried_workspace(|capacity| {
        // The query addresses one scalar; A and pivots have the required capacities.
        info(unsafe {
            vendor_factor(
                COL,
                LOWER,
                ni,
                factors.a.work.as_mut_ptr(),
                ni,
                factors.vendor_pivots.as_mut_ptr(),
                capacity,
                -1,
            )
        })
    });
    let mut factor = |mode, factors: &mut Factors<T>| {
        let a = &mut factors.a.work;
        if mode == Backend::OpenBlas {
            // All array lengths and leading dimensions match the queried in-place factorization.
            info(unsafe {
                vendor_factor(
                    COL,
                    LOWER,
                    ni,
                    a.as_mut_ptr(),
                    ni,
                    factors.vendor_pivots.as_mut_ptr(),
                    work.as_mut_ptr(),
                    work.len() as i32,
                )
            })
        } else if hermitian {
            Ok(lapack::hetrf(
                Triangle::Lower,
                matrix(a, n, n),
                &mut factors.pivots,
            )?)
        } else {
            Ok(lapack::sytrf(
                Triangle::Lower,
                matrix(a, n, n),
                &mut factors.pivots,
            )?)
        }
    };
    let solve = |mode, factors: &Factors<T>, a: &[T], b: &mut [T]| {
        if mode == Backend::OpenBlas {
            // The immutable factor/pivots belong to this provider. B is a separate column-major n×rhs buffer.
            info(unsafe {
                vendor_solve(
                    COL,
                    LOWER,
                    ni,
                    ri,
                    a.as_ptr(),
                    ni,
                    factors.vendor_pivots.as_ptr(),
                    b.as_mut_ptr(),
                    ni,
                )
            })
        } else {
            let a = MatrixRef::new(a, n, n).unwrap();
            let b = matrix(b, n, rhs);
            if hermitian {
                Ok(lapack::hetrs(Triangle::Lower, a, &factors.pivots, b)?)
            } else {
                Ok(lapack::sytrs(Triangle::Lower, a, &factors.pivots, b)?)
            }
        }
    };
    let rhs_buffers = Buffers::new(rhs_seed, n, rhs);
    let tolerance = 32. * Into::<f64>::into(T::Real::epsilon()) * n as f64;
    if case.rhs == 0 {
        measure(
            runner,
            case,
            factors,
            |mode, factors| factors.a.reset(mode),
            factor,
            |mode, factors| {
                let pair = if mode == Backend::OpenBlas {
                    factors.vendor_pivots[0] < 0
                        && factors.vendor_pivots[0] == factors.vendor_pivots[1]
                } else {
                    matches!(factors.pivots[0], SymmetricPivot::Pair(_))
                        && factors.pivots[0] == factors.pivots[1]
                };
                let mut probe = if mode == Backend::OpenBlas {
                    rhs_buffers.col.clone()
                } else {
                    rhs_buffers.row.clone()
                };
                if !pair || solve(mode, factors, &factors.a.work, &mut probe).is_err() {
                    return vec![Complex64::new(f64::INFINITY, 0.); n * rhs];
                }
                read_solution(&probe, mode, n, rhs)
            },
            Some(&expected),
            Comparison::Ordered,
            tolerance,
        );
        return;
    }
    // Each provider prepares its own factors once for repeated solves.
    factors.a.reset(Backend::OpenBlas);
    factor(Backend::OpenBlas, &mut factors).expect("prepare LAPACKE indefinite factors");
    factors.a.col.copy_from_slice(&factors.a.work);
    factors.a.reset(Backend::Portable);
    factor(Backend::Portable, &mut factors).expect("prepare Rust indefinite factors");
    factors.a.row.copy_from_slice(&factors.a.work);
    measure(
        runner,
        case,
        rhs_buffers,
        |mode, state| state.reset(mode),
        |mode, state| {
            let a = if mode == Backend::OpenBlas {
                &factors.a.col
            } else {
                &factors.a.row
            };
            solve(mode, &factors, a, &mut state.work)
        },
        |mode, state| read_solution(&state.work, mode, n, rhs),
        Some(&expected),
        Comparison::Ordered,
        tolerance,
    );
}

pub(super) fn run(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    macro_rules! typed {
        ($ty:ty, $factor:literal, $solve:literal) => {{
            let factor = lapacke_fn!(
                lib,
                $factor,
                i32,
                c_char,
                i32,
                *mut $ty,
                i32,
                *mut i32,
                *mut $ty,
                i32
            );
            let solve = lapacke_fn!(
                lib,
                $solve,
                i32,
                c_char,
                i32,
                i32,
                *const $ty,
                i32,
                *const i32,
                *mut $ty,
                i32
            );
            run_typed(runner, case, data, factor, solve);
        }};
    }
    let hermitian = matches!(case.routine, Routine::Hetrf | Routine::Hetrs);
    match (case.precision, hermitian) {
        (Precision::S, false) => typed!(f32, c"LAPACKE_ssytrf_work", c"LAPACKE_ssytrs_work"),
        (Precision::D, false) => typed!(f64, c"LAPACKE_dsytrf_work", c"LAPACKE_dsytrs_work"),
        (Precision::C, false) => typed!(Complex32, c"LAPACKE_csytrf_work", c"LAPACKE_csytrs_work"),
        (Precision::Z, false) => typed!(Complex64, c"LAPACKE_zsytrf_work", c"LAPACKE_zsytrs_work"),
        (Precision::C, true) => typed!(Complex32, c"LAPACKE_chetrf_work", c"LAPACKE_chetrs_work"),
        (Precision::Z, true) => typed!(Complex64, c"LAPACKE_zhetrf_work", c"LAPACKE_zhetrs_work"),
        _ => unreachable!(),
    }
}
