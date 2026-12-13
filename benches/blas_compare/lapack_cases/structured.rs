use super::*;
use blas_rust::MatrixRef;

#[derive(Clone)]
struct FactoredBand {
    a: Vec<f64>,
    upper2: Vec<f64>,
    pivots: Vec<usize>,
    vendor_pivots: Vec<i32>,
}

fn compare(
    runner: &mut Runner,
    case: &Case,
    data: &mut Data,
    a: Vec<f64>,
    product: impl Fn(usize, &[f64]) -> f64,
    factor: impl Fn(Backend, &mut FactoredBand) -> Result<(), Failure>,
    solve: impl Fn(Backend, &FactoredBand, &mut [f64]) -> Result<(), Failure>,
    driver: impl Fn(Backend, &mut FactoredBand, &mut [f64]) -> Result<(), Failure>,
) {
    use Routine::*;
    let n = case.n;
    let rhs = case.rhs.max(1);
    let mut x = vec![Complex64::zero(); n * rhs];
    let mut b = vec![0.; n * rhs];
    for j in 0..rhs {
        let column: Vec<_> = (0..n).map(|_| data.next()).collect();
        for i in 0..n {
            x[i * rhs + j] = column[i].complex();
            b[i * rhs + j] = product(i, &column);
        }
    }
    let b = Buffers::new(b, n, rhs);
    let seed = FactoredBand {
        a,
        upper2: vec![0.; n - 2],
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
                    check.fill(f64::NAN);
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
        1e-9,
    );
}

fn tri(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    let n = case.n;
    let rhs = case.rhs.max(1);
    let (ni, ri) = (n as i32, rhs as i32);
    let mut a = vec![0.5; 3 * n - 2];
    a[n - 1..2 * n - 1].fill(3.);
    a[2 * n - 1..].fill(-0.75);
    let first = if case.fixture == Fixture::Pivot {
        0.25
    } else {
        3.
    };
    a[n - 1] = first;
    let trf = lapacke_fn!(
        lib,
        c"LAPACKE_dgttrf",
        i32,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut i32
    );
    let trs = lapacke_fn!(
        lib,
        c"LAPACKE_dgttrs",
        i32,
        c_char,
        i32,
        i32,
        *const f64,
        *const f64,
        *const f64,
        *const f64,
        *const i32,
        *mut f64,
        i32
    );
    let sv = lapacke_fn!(
        lib,
        c"LAPACKE_dgtsv",
        i32,
        i32,
        i32,
        *mut f64,
        *mut f64,
        *mut f64,
        *mut f64,
        i32
    );
    compare(
        runner,
        case,
        data,
        a,
        |i, x| {
            let d = if i == 0 { first } else { 3. };
            d * x[i] + if i > 0 { 0.5 * x[i - 1] } else { 0. }
                - if i + 1 < n { 0.75 * x[i + 1] } else { 0. }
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

fn band(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    let n = case.n;
    let rhs = case.rhs.max(1);
    let (kl, ku) = case.bandwidth;
    let width = 2 * kl + ku + 1;
    let (ni, ri, kli, kui, ldi) = (n as i32, rhs as i32, kl as i32, ku as i32, width as i32);
    let mut a = vec![0.; n * width];
    for j in 0..n {
        for i in j.saturating_sub(ku)..(j + kl + 1).min(n) {
            a[j * width + kl + ku + i - j] = if i == j { 3. } else { data.next() / 8. };
        }
    }
    if case.fixture == Fixture::Pivot {
        a[kl + ku] = 0.125;
        a[kl + ku + 1] = 1.;
        a[width + kl + ku - 1] = 1.;
    }
    let trf = lapacke_fn!(
        lib,
        c"LAPACKE_dgbtrf",
        i32,
        i32,
        i32,
        i32,
        i32,
        *mut f64,
        i32,
        *mut i32
    );
    let trs = lapacke_fn!(
        lib,
        c"LAPACKE_dgbtrs",
        i32,
        c_char,
        i32,
        i32,
        i32,
        i32,
        *const f64,
        i32,
        *const i32,
        *mut f64,
        i32
    );
    let sv = lapacke_fn!(
        lib,
        c"LAPACKE_dgbsv",
        i32,
        i32,
        i32,
        i32,
        i32,
        *mut f64,
        i32,
        *mut i32,
        *mut f64,
        i32
    );
    compare(
        runner,
        case,
        data,
        a.clone(),
        |i, x| {
            (i.saturating_sub(kl)..(i + ku + 1).min(n))
                .map(|j| a[j * width + kl + ku + i - j] * x[j])
                .sum()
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
    if matches!(
        case.routine,
        Routine::Gtsv | Routine::Gttrf | Routine::Gttrs
    ) {
        tri(runner, case, lib, data);
    } else {
        band(runner, case, lib, data);
    }
}
