use super::*;
use blas_rust::{MatrixRef, Side};

fn entry(a: &[f64], layout: Backend, rows: usize, cols: usize, i: usize, j: usize) -> f64 {
    a[if layout == Backend::OpenBlas {
        j * rows + i
    } else {
        i * cols + j
    }]
}

struct Factors {
    a: Buffers<f64>,
    pivots: Vec<usize>,
    vendor_pivots: Vec<i32>,
    tau: Vec<f64>,
}

impl Factors {
    fn new(a: Vec<f64>, m: usize, n: usize) -> Self {
        Self {
            a: Buffers::new(a, m, n),
            pivots: vec![0; m.min(n)],
            vendor_pivots: vec![0; n],
            tau: vec![0.; m.min(n)],
        }
    }

    fn pivot(&self, mode: Backend, i: usize) -> usize {
        if mode == Backend::OpenBlas {
            self.vendor_pivots[i] as usize - 1
        } else {
            self.pivots[i]
        }
    }
}

fn lu_and_cholesky(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    use Routine::*;
    let (n, rhs) = (case.n, case.rhs);
    let (ni, ri) = (n as i32, rhs as i32);
    let cholesky = matches!(case.routine, Potrf | Potrs);
    let vendor_getrf = load!(
        lib,
        c"LAPACKE_dgetrf",
        i32,
        i32,
        i32,
        *mut f64,
        i32,
        *mut i32
    );
    let vendor_potrf = load!(lib, c"LAPACKE_dpotrf", i32, c_char, i32, *mut f64, i32);
    let factor = |mode, state: &mut Factors| -> Result<(), Failure> {
        let a = &mut state.a.work;
        match (mode, cholesky) {
            (Backend::OpenBlas, false) => info(unsafe {
                vendor_getrf(
                    COL,
                    ni,
                    ni,
                    a.as_mut_ptr(),
                    ni,
                    state.vendor_pivots.as_mut_ptr(),
                )
            }),
            (Backend::OpenBlas, true) => {
                info(unsafe { vendor_potrf(COL, LOWER, ni, a.as_mut_ptr(), ni) })
            }
            (_, false) => Ok(lapack::getrf(matrix(a, n, n), &mut state.pivots)?),
            (_, true) => Ok(lapack::potrf(Triangle::Lower, matrix(a, n, n))?),
        }
    };
    let mut state = Factors::new(dense(case, data), n, n);
    if rhs == 0 {
        let probe: Vec<_> = (0..n).map(|_| data.next()).collect();
        let projection: Vec<_> = state
            .a
            .row
            .chunks_exact(n)
            .map(|row| dot(row, &probe))
            .collect();
        measure(
            runner,
            case,
            state,
            |mode, state| state.a.reset(mode),
            factor,
            |mode, state| {
                let a = |i, j| entry(&state.a.work, mode, n, n, i, j);
                let z: Vec<f64> = (0..n)
                    .map(|i| {
                        (i..n)
                            .map(|j| (if cholesky { a(j, i) } else { a(i, j) }) * probe[j])
                            .sum()
                    })
                    .collect();
                let mut expected = projection.clone();
                if !cholesky {
                    for i in 0..n {
                        expected.swap(i, state.pivot(mode, i));
                    }
                }
                let residual = (0..n)
                    .map(|i| {
                        let lower = (0..i).map(|j| a(i, j) * z[j]).sum::<f64>();
                        let diagonal = if cholesky { a(i, i) } else { 1. };
                        (lower + diagonal * z[i] - expected[i]).abs()
                    })
                    .fold(0., f64::max);
                vec![residual.complex()]
            },
            Some(&[Complex64::zero()]),
            Comparison::Ordered,
            1e-8,
        );
        return;
    }

    let x: Vec<f64> = (0..n * rhs).map(|_| data.next()).collect();
    let b = (0..n * rhs)
        .map(|p| {
            let (i, j) = (p / rhs, p % rhs);
            (0..n)
                .map(|k| state.a.row[i * n + k] * x[k * rhs + j])
                .sum()
        })
        .collect();
    state.a.reset(Backend::OpenBlas);
    factor(Backend::OpenBlas, &mut state)
        .unwrap_or_else(|error| panic!("{} setup: {error}", case.id));
    state.a.col.copy_from_slice(&state.a.work);
    state.a.reset(Backend::Portable);
    factor(Backend::Portable, &mut state)
        .unwrap_or_else(|error| panic!("{} setup: {error}", case.id));
    state.a.row.copy_from_slice(&state.a.work);
    let expected: Vec<_> = x.into_iter().map(Value::complex).collect();
    let vendor_getrs = load!(
        lib,
        c"LAPACKE_dgetrs",
        i32,
        c_char,
        i32,
        i32,
        *const f64,
        i32,
        *const i32,
        *mut f64,
        i32
    );
    let vendor_potrs = load!(
        lib,
        c"LAPACKE_dpotrs",
        i32,
        c_char,
        i32,
        i32,
        *const f64,
        i32,
        *mut f64,
        i32
    );
    measure(
        runner,
        case,
        Buffers::new(b, n, rhs),
        |mode, b| b.reset(mode),
        |mode, b| match (mode, cholesky) {
            (Backend::OpenBlas, false) => info(unsafe {
                vendor_getrs(
                    COL,
                    NORMAL,
                    ni,
                    ri,
                    state.a.col.as_ptr(),
                    ni,
                    state.vendor_pivots.as_ptr(),
                    b.work.as_mut_ptr(),
                    ni,
                )
            }),
            (Backend::OpenBlas, true) => info(unsafe {
                vendor_potrs(
                    COL,
                    LOWER,
                    ni,
                    ri,
                    state.a.col.as_ptr(),
                    ni,
                    b.work.as_mut_ptr(),
                    ni,
                )
            }),
            (_, false) => Ok(lapack::getrs(
                Transpose::None,
                MatrixRef::new(&state.a.row, n, n).unwrap(),
                &state.pivots,
                matrix(&mut b.work, n, rhs),
            )?),
            (_, true) => Ok(lapack::potrs(
                Triangle::Lower,
                MatrixRef::new(&state.a.row, n, n).unwrap(),
                matrix(&mut b.work, n, rhs),
            )?),
        },
        |mode, b| {
            (0..n * rhs)
                .map(|p| entry(&b.work, mode, n, rhs, p / rhs, p % rhs).complex())
                .collect()
        },
        Some(&expected),
        Comparison::Ordered,
        1e-8,
    );
}

fn apply_q(m: usize, n: usize, rhs: &mut [f64], a: impl Fn(usize, usize) -> f64, tau: &[f64]) {
    let columns = rhs.len() / m;
    for (j, &t) in tau[..n].iter().enumerate().rev() {
        for k in 0..columns {
            let mut factor = rhs[j * columns + k];
            for i in j + 1..m {
                factor += a(i, j) * rhs[i * columns + k];
            }
            factor *= t;
            rhs[j * columns + k] -= factor;
            for i in j + 1..m {
                rhs[i * columns + k] -= a(i, j) * factor;
            }
        }
    }
}

fn qr(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    let (m, n, rhs) = (case.m, case.n, case.rhs);
    let k = m.min(n);
    let (mi, ni, ki, ri) = (m as i32, n as i32, k as i32, rhs as i32);
    let mut state = Factors::new(dense(case, data), m, n);
    if case.routine == Routine::Ormqr {
        lapack::geqrf(matrix(&mut state.a.work, m, n), &mut state.tau).unwrap();
        let qr = &state.a.work;
        let vendor_qr = column_major(qr, m, n);
        let input: Vec<f64> = (0..m * rhs).map(|_| data.next()).collect();
        let mut expected = input.clone();
        apply_q(m, k, &mut expected, |i, j| qr[i * n + j], &state.tau);
        let expected: Vec<_> = expected.into_iter().map(Value::complex).collect();
        let vendor = load!(
            lib,
            c"LAPACKE_dormqr_work",
            i32,
            c_char,
            c_char,
            i32,
            i32,
            i32,
            *const f64,
            i32,
            *const f64,
            *mut f64,
            i32,
            *mut f64,
            i32
        );
        let mut work = vec![0.; 128 * rhs.max(1)];
        measure(
            runner,
            case,
            Buffers::new(input, m, rhs),
            |mode, input| input.reset(mode),
            |mode, input| {
                if mode == Backend::OpenBlas {
                    info(unsafe {
                        vendor(
                            COL,
                            LOWER,
                            NORMAL,
                            mi,
                            ri,
                            ki,
                            vendor_qr.as_ptr(),
                            mi,
                            state.tau.as_ptr(),
                            input.work.as_mut_ptr(),
                            mi,
                            work.as_mut_ptr(),
                            work.len() as i32,
                        )
                    })
                } else {
                    Ok(lapack::ormqr(
                        Side::Left,
                        Transpose::None,
                        MatrixRef::new(qr, m, n).unwrap(),
                        &state.tau,
                        matrix(&mut input.work, m, rhs),
                    )?)
                }
            },
            |mode, input| {
                (0..m * rhs)
                    .map(|p| entry(&input.work, mode, m, rhs, p / rhs, p % rhs).complex())
                    .collect()
            },
            Some(&expected),
            Comparison::Ordered,
            1e-8,
        );
        return;
    }

    let vendor_geqrf = load!(
        lib,
        c"LAPACKE_dgeqrf_work",
        i32,
        i32,
        i32,
        *mut f64,
        i32,
        *mut f64,
        *mut f64,
        i32
    );
    let vendor_geqp3 = load!(
        lib,
        c"LAPACKE_dgeqp3_work",
        i32,
        i32,
        i32,
        *mut f64,
        i32,
        *mut i32,
        *mut f64,
        *mut f64,
        i32
    );
    let pivot = case.routine == Routine::Geqp3;
    let probe: Vec<f64> = (0..n).map(|_| data.next()).collect();
    let mut work = vec![0.; 129 * n + 1];
    measure(
        runner,
        case,
        state,
        |mode, state| {
            state.a.reset(mode);
            if pivot && mode == Backend::OpenBlas {
                state.vendor_pivots.fill(0);
            }
        },
        |mode, state| match (mode, pivot) {
            (Backend::OpenBlas, false) => info(unsafe {
                vendor_geqrf(
                    COL,
                    mi,
                    ni,
                    state.a.work.as_mut_ptr(),
                    mi,
                    state.tau.as_mut_ptr(),
                    work.as_mut_ptr(),
                    work.len() as i32,
                )
            }),
            (Backend::OpenBlas, true) => info(unsafe {
                vendor_geqp3(
                    COL,
                    mi,
                    ni,
                    state.a.work.as_mut_ptr(),
                    mi,
                    state.vendor_pivots.as_mut_ptr(),
                    state.tau.as_mut_ptr(),
                    work.as_mut_ptr(),
                    work.len() as i32,
                )
            }),
            (_, false) => Ok(lapack::geqrf(
                matrix(&mut state.a.work, m, n),
                &mut state.tau,
            )?),
            (_, true) => {
                state.pivots.resize(n, 0);
                Ok(lapack::geqp3(
                    matrix(&mut state.a.work, m, n),
                    &mut state.tau,
                    &mut state.pivots,
                )?)
            }
        },
        |mode, state| {
            let a = |i, j| entry(&state.a.work, mode, m, n, i, j);
            let mut rx = vec![0.; m];
            for (i, y) in rx.iter_mut().enumerate().take(k) {
                *y = (i..n).map(|j| a(i, j) * probe[j]).sum();
            }
            apply_q(m, k, &mut rx, a, &state.tau);
            let mut x = probe.clone();
            if pivot {
                for (i, &val) in probe.iter().enumerate() {
                    x[state.pivot(mode, i)] = val;
                }
            }
            let residual = rx
                .iter()
                .zip(state.a.row.chunks_exact(n))
                .map(|(&got, row)| (got - dot(row, &x)).abs())
                .fold(0., f64::max);
            vec![residual.complex()]
        },
        Some(&[Complex64::zero()]),
        Comparison::Ordered,
        1e-8,
    );
}

pub(super) fn run(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    if matches!(
        case.routine,
        Routine::Geqrf | Routine::Geqp3 | Routine::Ormqr
    ) {
        qr(runner, case, lib, data);
    } else {
        lu_and_cholesky(runner, case, lib, data);
    }
}
