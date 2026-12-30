use super::*;
use blas_rust::{lapack::LapackScalar, MatrixRef};

type TriFactor<T> = unsafe extern "C" fn(i32, *mut T, *mut T, *mut T, *mut T, *mut i32) -> i32;
type TriSolve<T> = unsafe extern "C" fn(
    i32,
    c_char,
    i32,
    i32,
    *const T,
    *const T,
    *const T,
    *const T,
    *const i32,
    *mut T,
    i32,
) -> i32;
type TriDriver<T> = unsafe extern "C" fn(i32, i32, i32, *mut T, *mut T, *mut T, *mut T, i32) -> i32;

type BandFactor<T> = unsafe extern "C" fn(i32, i32, i32, i32, i32, *mut T, i32, *mut i32) -> i32;
type BandSolve<T> = unsafe extern "C" fn(
    i32,
    c_char,
    i32,
    i32,
    i32,
    i32,
    *const T,
    i32,
    *const i32,
    *mut T,
    i32,
) -> i32;
type BandDriver<T> =
    unsafe extern "C" fn(i32, i32, i32, i32, i32, *mut T, i32, *mut i32, *mut T, i32) -> i32;

#[derive(Clone)]
struct FactoredBand<T> {
    a: Vec<T>,
    upper2: Vec<T>,
    pivots: Vec<usize>,
    vendor_pivots: Vec<i32>,
}

fn compare<T: Value>(
    runner: &mut Runner,
    case: &Case,
    data: &mut Data,
    a: Vec<T>,
    product: impl Fn(usize, &[T]) -> T,
    factor: impl Fn(Backend, &mut FactoredBand<T>) -> Result<(), Failure>,
    solve: impl Fn(Backend, &FactoredBand<T>, &mut [T]) -> Result<(), Failure>,
    driver: impl Fn(Backend, &mut FactoredBand<T>, &mut [T]) -> Result<(), Failure>,
) {
    use Routine::*;
    let n = case.n;
    let rhs = case.rhs.max(1);
    let mut x = vec![Complex64::zero(); n * rhs];
    let mut b = vec![T::zero(); n * rhs];
    let complex = matches!(case.precision, Precision::C | Precision::Z);
    for j in 0..rhs {
        let column: Vec<T> = (0..n)
            .map(|_| {
                let real = data.next();
                let imag = if complex { data.next() } else { 0. };
                T::from_parts(real, imag)
            })
            .collect();
        for i in 0..n {
            x[i * rhs + j] = column[i].complex();
            b[i * rhs + j] = product(i, &column);
        }
    }
    let b = Buffers::new(b, n, rhs);
    let seed = FactoredBand {
        a,
        upper2: vec![T::zero(); n.saturating_sub(2)],
        pivots: vec![0; n],
        vendor_pivots: vec![0; n],
    };
    let mut factors = [seed.clone(), seed.clone()];
    let reused = matches!(case.routine, Gttrs | Gbtrs);
    let factor_only = case.rhs == 0;
    if reused {
        factor(Backend::Portable, &mut factors[0])
            .unwrap_or_else(|error| panic!("{} setup: {error}", case.id));
        factor(Backend::OpenBlas, &mut factors[1])
            .unwrap_or_else(|error| panic!("{} setup: {error}", case.id));
    }
    let index = |mode| usize::from(mode == Backend::OpenBlas);
    measure(
        runner,
        case,
        (factors, b),
        |mode, (factors, b)| {
            if !reused {
                factors[index(mode)].a.copy_from_slice(&seed.a);
            }
            if !factor_only {
                b.reset(mode);
            }
        },
        |mode, (factors, b)| {
            let state = &mut factors[index(mode)];
            if factor_only {
                factor(mode, state)
            } else if reused {
                solve(mode, state, &mut b.work)
            } else {
                driver(mode, state, &mut b.work)
            }
        },
        |mode, (factors, b)| {
            let mut check;
            let values = if factor_only {
                check = if mode == Backend::OpenBlas {
                    b.col.clone()
                } else {
                    b.row.clone()
                };
                if solve(mode, &factors[index(mode)], &mut check).is_err() {
                    check.fill(T::from_parts(f64::NAN, 0.));
                }
                &check
            } else {
                &b.work
            };
            (0..n * rhs)
                .map(|p| {
                    let i = if mode == Backend::OpenBlas {
                        (p % rhs) * n + p / rhs
                    } else {
                        p
                    };
                    values[i].complex()
                })
                .collect()
        },
        Some(&x),
        Comparison::Ordered,
        if matches!(case.precision, Precision::S | Precision::C) {
            1e-5
        } else {
            1e-9
        },
    );
}

fn tri<T: Value + LapackScalar>(
    runner: &mut Runner,
    case: &Case,
    data: &mut Data,
    trf: TriFactor<T>,
    trs: TriSolve<T>,
    sv: TriDriver<T>,
) {
    let n = case.n;
    let rhs = case.rhs.max(1);
    let (ni, ri) = (n as i32, rhs as i32);
    let lower_value = T::from_parts(0.5, 0.125);
    let diagonal = T::from_parts(3., 0.);
    let upper_value = T::from_parts(-0.75, 0.25);
    let mut a = vec![lower_value; 3 * n - 2];
    a[n - 1..2 * n - 1].fill(diagonal);
    a[2 * n - 1..].fill(upper_value);
    let first = T::from_parts(
        if case.fixture == Fixture::Pivot {
            0.25
        } else {
            3.
        },
        0.,
    );
    a[n - 1] = first;
    compare(
        runner,
        case,
        data,
        a,
        |i, x| {
            let d = if i == 0 { first } else { diagonal };
            let mut product = d * x[i];
            if i > 0 {
                product = product + lower_value * x[i - 1];
            }
            if i + 1 < n {
                product = product + upper_value * x[i + 1];
            }
            product
        },
        |mode, state| {
            let (lower, rest) = state.a.split_at_mut(n - 1);
            let (diag, upper) = rest.split_at_mut(n);
            if mode == Backend::OpenBlas {
                info(unsafe {
                    trf(
                        ni,
                        lower.as_mut_ptr(),
                        diag.as_mut_ptr(),
                        upper.as_mut_ptr(),
                        state.upper2.as_mut_ptr(),
                        state.vendor_pivots.as_mut_ptr(),
                    )
                })
            } else {
                Ok(lapack::gttrf(
                    lower,
                    diag,
                    upper,
                    &mut state.upper2,
                    &mut state.pivots,
                )?)
            }
        },
        |mode, state, b| {
            let (lower, rest) = state.a.split_at(n - 1);
            let (diag, upper) = rest.split_at(n);
            if mode == Backend::OpenBlas {
                info(unsafe {
                    trs(
                        COL,
                        NORMAL,
                        ni,
                        ri,
                        lower.as_ptr(),
                        diag.as_ptr(),
                        upper.as_ptr(),
                        state.upper2.as_ptr(),
                        state.vendor_pivots.as_ptr(),
                        b.as_mut_ptr(),
                        ni,
                    )
                })
            } else {
                Ok(lapack::gttrs(
                    Transpose::None,
                    lower,
                    diag,
                    upper,
                    &state.upper2,
                    &state.pivots,
                    matrix(b, n, rhs),
                )?)
            }
        },
        |mode, state, b| {
            let (lower, rest) = state.a.split_at_mut(n - 1);
            let (diag, upper) = rest.split_at_mut(n);
            if mode == Backend::OpenBlas {
                info(unsafe {
                    sv(
                        COL,
                        ni,
                        ri,
                        lower.as_mut_ptr(),
                        diag.as_mut_ptr(),
                        upper.as_mut_ptr(),
                        b.as_mut_ptr(),
                        ni,
                    )
                })
            } else {
                Ok(lapack::gtsv(lower, diag, upper, matrix(b, n, rhs))?)
            }
        },
    );
}

fn band<T: Value + LapackScalar>(
    runner: &mut Runner,
    case: &Case,
    data: &mut Data,
    trf: BandFactor<T>,
    trs: BandSolve<T>,
    sv: BandDriver<T>,
) {
    let n = case.n;
    let rhs = case.rhs.max(1);
    let (kl, ku) = case.bandwidth;
    let width = 2 * kl + ku + 1;
    let (ni, ri, kli, kui, ldi) = (n as i32, rhs as i32, kl as i32, ku as i32, width as i32);
    let mut a = vec![T::zero(); n * width];
    let complex = matches!(case.precision, Precision::C | Precision::Z);
    for j in 0..n {
        for i in j.saturating_sub(ku)..(j + kl + 1).min(n) {
            a[j * width + kl + ku + i - j] = if i == j {
                T::from_parts(3., 0.)
            } else {
                let real = data.next() / 8.;
                let imag = if complex { data.next() / 8. } else { 0. };
                T::from_parts(real, imag)
            };
        }
    }
    if case.fixture == Fixture::Pivot {
        a[kl + ku] = T::from_parts(0.125, 0.);
        a[kl + ku + 1] = T::one();
        a[width + kl + ku - 1] = T::one();
    }
    compare(
        runner,
        case,
        data,
        a.clone(),
        |i, x| {
            (i.saturating_sub(kl)..(i + ku + 1).min(n))
                .map(|j| a[j * width + kl + ku + i - j] * x[j])
                .fold(T::zero(), |sum, value| sum + value)
        },
        |mode, state| {
            if mode == Backend::OpenBlas {
                info(unsafe {
                    trf(
                        COL,
                        ni,
                        ni,
                        kli,
                        kui,
                        state.a.as_mut_ptr(),
                        ldi,
                        state.vendor_pivots.as_mut_ptr(),
                    )
                })
            } else {
                Ok(lapack::gbtrf(
                    kl,
                    ku,
                    matrix(&mut state.a, n, width),
                    &mut state.pivots,
                )?)
            }
        },
        |mode, state, b| {
            if mode == Backend::OpenBlas {
                info(unsafe {
                    trs(
                        COL,
                        NORMAL,
                        ni,
                        kli,
                        kui,
                        ri,
                        state.a.as_ptr(),
                        ldi,
                        state.vendor_pivots.as_ptr(),
                        b.as_mut_ptr(),
                        ni,
                    )
                })
            } else {
                Ok(lapack::gbtrs(
                    Transpose::None,
                    kl,
                    ku,
                    MatrixRef::new(&state.a, n, width).unwrap(),
                    &state.pivots,
                    matrix(b, n, rhs),
                )?)
            }
        },
        |mode, state, b| {
            if mode == Backend::OpenBlas {
                info(unsafe {
                    sv(
                        COL,
                        ni,
                        kli,
                        kui,
                        ri,
                        state.a.as_mut_ptr(),
                        ldi,
                        state.vendor_pivots.as_mut_ptr(),
                        b.as_mut_ptr(),
                        ni,
                    )
                })
            } else {
                Ok(lapack::gbsv(
                    kl,
                    ku,
                    matrix(&mut state.a, n, width),
                    &mut state.pivots,
                    matrix(b, n, rhs),
                )?)
            }
        },
    );
}

pub(super) fn run(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    macro_rules! tri_vendor {
        ($ty:ty, $trf:literal, $trs:literal, $sv:literal) => {
            tri::<$ty>(
                runner,
                case,
                data,
                lapacke_fn!(
                    lib,
                    $trf,
                    i32,
                    *mut $ty,
                    *mut $ty,
                    *mut $ty,
                    *mut $ty,
                    *mut i32
                ),
                lapacke_fn!(
                    lib,
                    $trs,
                    i32,
                    c_char,
                    i32,
                    i32,
                    *const $ty,
                    *const $ty,
                    *const $ty,
                    *const $ty,
                    *const i32,
                    *mut $ty,
                    i32
                ),
                lapacke_fn!(
                    lib,
                    $sv,
                    i32,
                    i32,
                    i32,
                    *mut $ty,
                    *mut $ty,
                    *mut $ty,
                    *mut $ty,
                    i32
                ),
            )
        };
    }
    macro_rules! band_vendor {
        ($ty:ty, $trf:literal, $trs:literal, $sv:literal) => {
            band::<$ty>(
                runner,
                case,
                data,
                lapacke_fn!(lib, $trf, i32, i32, i32, i32, i32, *mut $ty, i32, *mut i32),
                lapacke_fn!(
                    lib,
                    $trs,
                    i32,
                    c_char,
                    i32,
                    i32,
                    i32,
                    i32,
                    *const $ty,
                    i32,
                    *const i32,
                    *mut $ty,
                    i32
                ),
                lapacke_fn!(
                    lib,
                    $sv,
                    i32,
                    i32,
                    i32,
                    i32,
                    i32,
                    *mut $ty,
                    i32,
                    *mut i32,
                    *mut $ty,
                    i32
                ),
            )
        };
    }
    if matches!(
        case.routine,
        Routine::Gtsv | Routine::Gttrf | Routine::Gttrs
    ) {
        match case.precision {
            Precision::S => {
                tri_vendor!(f32, c"LAPACKE_sgttrf", c"LAPACKE_sgttrs", c"LAPACKE_sgtsv")
            }
            Precision::D => {
                tri_vendor!(f64, c"LAPACKE_dgttrf", c"LAPACKE_dgttrs", c"LAPACKE_dgtsv")
            }
            Precision::C => tri_vendor!(
                Complex32,
                c"LAPACKE_cgttrf",
                c"LAPACKE_cgttrs",
                c"LAPACKE_cgtsv"
            ),
            Precision::Z => tri_vendor!(
                Complex64,
                c"LAPACKE_zgttrf",
                c"LAPACKE_zgttrs",
                c"LAPACKE_zgtsv"
            ),
        }
    } else {
        match case.precision {
            Precision::S => {
                band_vendor!(f32, c"LAPACKE_sgbtrf", c"LAPACKE_sgbtrs", c"LAPACKE_sgbsv")
            }
            Precision::D => {
                band_vendor!(f64, c"LAPACKE_dgbtrf", c"LAPACKE_dgbtrs", c"LAPACKE_dgbsv")
            }
            Precision::C => band_vendor!(
                Complex32,
                c"LAPACKE_cgbtrf",
                c"LAPACKE_cgbtrs",
                c"LAPACKE_cgbsv"
            ),
            Precision::Z => band_vendor!(
                Complex64,
                c"LAPACKE_zgbtrf",
                c"LAPACKE_zgbtrs",
                c"LAPACKE_zgbsv"
            ),
        }
    }
}
