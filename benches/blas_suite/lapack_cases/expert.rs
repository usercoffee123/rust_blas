use super::*;
use blas_rust::{
    lapack::{LapackReal, LapackScalar},
    MatrixRef,
};

type Condition<T, R> = unsafe extern "C" fn(i32, c_char, i32, *const T, i32, R, *mut R) -> i32;
type Refine<T, R> = unsafe extern "C" fn(
    i32,
    c_char,
    i32,
    i32,
    *const T,
    i32,
    *const T,
    i32,
    *const i32,
    *const T,
    i32,
    *mut T,
    i32,
    *mut R,
    *mut R,
) -> i32;

enum Vendor<T: MatrixScalar> {
    Condition(Condition<T, T::Real>),
    Refine(Refine<T, T::Real>),
}

fn run_typed<T: Value + LapackScalar>(
    runner: &mut Runner,
    case: &Case,
    data: &mut Data,
    vendor: Vendor<T>,
) where
    T::Real: LapackReal,
{
    let (n, rhs) = (case.n, case.rhs);
    let (ni, ri) = (n as i32, rhs as i32);
    let a: Vec<T> = dense(case, data);
    let a_view = MatrixRef::new(&a, n, n).unwrap();
    let mut lu = a.clone();
    let mut pivots = vec![0; n];
    lapack::getrf(matrix(&mut lu, n, n), &mut pivots).unwrap();
    let lu_view = MatrixRef::new(&lu, n, n).unwrap();
    let vendor_lu = column_major(&lu, n, n);
    let vendor = match vendor {
        Vendor::Refine(refine) => refine,
        Vendor::Condition(estimate_norm) => {
            let norm = T::Real::from_f64(
                (0..n)
                    .map(|j| {
                        (0..n)
                            .map(|i| a[i * n + j].euclidean_magnitude())
                            .sum::<f64>()
                    })
                    .fold(0., f64::max),
            );
            measure(
                runner,
                case,
                T::Real::zero(),
                |_, _| {},
                |mode, estimate| {
                    if mode == Backend::OpenBlas {
                        info(unsafe {
                            estimate_norm(
                                COL,
                                b'1' as c_char,
                                ni,
                                vendor_lu.as_ptr(),
                                ni,
                                norm,
                                estimate,
                            )
                        })
                    } else {
                        *estimate = lapack::gecon(lapack::ConditionNorm::One, lu_view, norm)?;
                        Ok(())
                    }
                },
                |_, &estimate| {
                    // Different norm estimators can return different valid estimates.
                    let estimate: f64 = estimate.into();
                    let log = if estimate > 0. && estimate <= 1. {
                        estimate.ln()
                    } else {
                        f64::NAN
                    };
                    vec![log.complex()]
                },
                None,
                Comparison::Ordered,
                0.3,
            );
            return;
        }
    };
    let vendor_a = column_major(&a, n, n);
    let vendor_pivots: Vec<i32> = pivots.iter().map(|&p| p as i32 + 1).collect();
    let complex = matches!(case.precision, Precision::C | Precision::Z);
    let x: Vec<T> = (0..n * rhs)
        .map(|_| {
            let real = data.next();
            let imag = if complex { data.next() } else { 0. };
            T::from_parts(real, imag)
        })
        .collect();
    let b: Vec<T> = (0..n * rhs)
        .map(|p| {
            let (i, j) = (p / rhs, p % rhs);
            (0..n)
                .map(|k| a[i * n + k] * x[k * rhs + j])
                .fold(T::zero(), |sum, value| sum + value)
        })
        .collect();
    let b_view = MatrixRef::new(&b, n, rhs).unwrap();
    let vendor_b = column_major(&b, n, rhs);
    let initial = x
        .iter()
        .map(|value| {
            let z = value.complex();
            let rounded = |component: f64| (component * 256.).round() / 256.;
            T::from_parts(rounded(z.re), rounded(z.im))
        })
        .collect();
    let expected = x.into_iter().map(Value::complex).collect::<Vec<_>>();
    let state = (
        Buffers::new(initial, n, rhs),
        vec![T::Real::zero(); rhs],
        vec![T::Real::zero(); rhs],
    );
    measure(
        runner,
        case,
        state,
        |mode, (solution, _, _)| solution.reset(mode),
        |mode, (solution, ferr, berr)| {
            let x = &mut solution.work;
            if mode == Backend::OpenBlas {
                info(unsafe {
                    vendor(
                        COL,
                        NORMAL,
                        ni,
                        ri,
                        vendor_a.as_ptr(),
                        ni,
                        vendor_lu.as_ptr(),
                        ni,
                        vendor_pivots.as_ptr(),
                        vendor_b.as_ptr(),
                        ni,
                        x.as_mut_ptr(),
                        ni,
                        ferr.as_mut_ptr(),
                        berr.as_mut_ptr(),
                    )
                })
            } else {
                Ok(lapack::gerfs(
                    Transpose::None,
                    a_view,
                    lu_view,
                    &pivots,
                    b_view,
                    matrix(x, n, rhs),
                    ferr,
                    berr,
                )?)
            }
        },
        |mode, (solution, ferr, berr)| {
            if ferr
                .iter()
                .chain(berr)
                .any(|&bound| !bound.is_finite() || bound < T::Real::zero())
            {
                return vec![Complex64::new(f64::NAN, 0.); n * rhs];
            }
            (0..n * rhs)
                .map(|p| {
                    let index = if mode == Backend::OpenBlas {
                        (p % rhs) * n + p / rhs
                    } else {
                        p
                    };
                    solution.work[index].complex()
                })
                .collect()
        },
        Some(&expected),
        Comparison::Ordered,
        if matches!(case.precision, Precision::S | Precision::C) {
            1e-5
        } else {
            1e-9
        },
    );
}

pub(super) fn run(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    macro_rules! run_vendor {
        ($ty:ty, $real:ty, $gecon:literal, $gerfs:literal) => {{
            let vendor = if matches!(case.routine, Routine::Gecon) {
                Vendor::Condition(lapacke_fn!(
                    lib,
                    $gecon,
                    i32,
                    c_char,
                    i32,
                    *const $ty,
                    i32,
                    $real,
                    *mut $real
                ))
            } else {
                Vendor::Refine(lapacke_fn!(
                    lib,
                    $gerfs,
                    i32,
                    c_char,
                    i32,
                    i32,
                    *const $ty,
                    i32,
                    *const $ty,
                    i32,
                    *const i32,
                    *const $ty,
                    i32,
                    *mut $ty,
                    i32,
                    *mut $real,
                    *mut $real
                ))
            };
            run_typed::<$ty>(runner, case, data, vendor)
        }};
    }
    match case.precision {
        Precision::S => run_vendor!(f32, f32, c"LAPACKE_sgecon", c"LAPACKE_sgerfs"),
        Precision::D => run_vendor!(f64, f64, c"LAPACKE_dgecon", c"LAPACKE_dgerfs"),
        Precision::C => run_vendor!(Complex32, f32, c"LAPACKE_cgecon", c"LAPACKE_cgerfs"),
        Precision::Z => run_vendor!(Complex64, f64, c"LAPACKE_zgecon", c"LAPACKE_zgerfs"),
    }
}
