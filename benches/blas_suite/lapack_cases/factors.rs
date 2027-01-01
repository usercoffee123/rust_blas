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

type Getrf<T> = unsafe extern "C" fn(i32, i32, i32, *mut T, i32, *mut i32) -> i32;
type Getrs<T> =
    unsafe extern "C" fn(i32, c_char, i32, i32, *const T, i32, *const i32, *mut T, i32) -> i32;
type Potrf<T> = unsafe extern "C" fn(i32, c_char, i32, *mut T, i32) -> i32;
type Potrs<T> = unsafe extern "C" fn(i32, c_char, i32, i32, *const T, i32, *mut T, i32) -> i32;

struct DenseProvider<T> {
    getrf: Getrf<T>,
    getrs: Getrs<T>,
    potrf: Potrf<T>,
    potrs: Potrs<T>,
}

struct LuCholesky<T> {
    a: Buffers<T>,
    pivots: Vec<usize>,
    vendor_pivots: Vec<i32>,
}

// Only the matched CPU sweep changes the public one-shot call to a reusable
// workspace. Build and check the pool before validation and timing, including
// the one-worker baseline used for speedup calculations.
pub(super) fn sweep_workspace(runner: &Runner) -> Option<blas_rust::LinearAlgebraWorkspace> {
    #[cfg(feature = "threading")]
    if runner.options.cpu_sweep {
        let mut workspace = if runner.options.backends.contains(&Backend::Native) {
            blas_rust::LinearAlgebraWorkspace::new()
        } else {
            blas_rust::LinearAlgebraWorkspace::portable()
        };
        let gemm = workspace.gemm_workspace();
        gemm.set_num_threads(runner.options.workers)
            .expect("initialize LAPACK workers");
        assert_eq!(gemm.num_threads(), runner.options.workers);
        return Some(workspace);
    }
    let _ = runner;
    None
}

fn lu_and_cholesky_typed<T: Value + lapack::LapackScalar + 'static>(
    runner: &mut Runner,
    case: &Case,
    data: &mut Data,
    vendor: DenseProvider<T>,
    tolerance: f64,
) {
    use Routine::*;
    let (n, rhs) = (case.n, case.rhs);
    let (ni, ri) = (n as i32, rhs as i32);
    let cholesky = matches!(case.routine, Potrf | Potrs);
    let mut workspace = if rhs == 0 {
        sweep_workspace(runner)
    } else {
        None
    };
    let mut factor = |mode, state: &mut LuCholesky<T>| -> Result<(), Failure> {
        let a = &mut state.a.work;
        match (mode, cholesky) {
            (Backend::OpenBlas, false) => info(unsafe {
                (vendor.getrf)(
                    COL,
                    ni,
                    ni,
                    a.as_mut_ptr(),
                    ni,
                    state.vendor_pivots.as_mut_ptr(),
                )
            }),
            (Backend::OpenBlas, true) => {
                info(unsafe { (vendor.potrf)(COL, LOWER, ni, a.as_mut_ptr(), ni) })
            }
            (_, false) => Ok(match &mut workspace {
                Some(ws) => ws.getrf(matrix(a, n, n), &mut state.pivots)?,
                None => lapack::getrf(matrix(a, n, n), &mut state.pivots)?,
            }),
            (_, true) => Ok(match &mut workspace {
                Some(ws) => ws.potrf(Triangle::Lower, matrix(a, n, n))?,
                None => lapack::potrf(Triangle::Lower, matrix(a, n, n))?,
            }),
        }
    };
    let mut a = dense::<T>(case, data);
    if cholesky && case.precision != Precision::D {
        // The Hermitian entries have a positive strictly dominant diagonal.
        for i in 0..n {
            let mut row_sum = 0.;
            for j in 0..n {
                if i != j {
                    let lower = a[i.max(j) * n + i.min(j)];
                    if i < j {
                        a[i * n + j] = lower.conj();
                    }
                    row_sum += magnitude(lower.complex());
                }
            }
            a[i * n + i] = T::from_parts(2. + row_sum, 0.);
        }
    }
    let mut state = LuCholesky {
        a: Buffers::new(a, n, n),
        pivots: vec![0; n],
        vendor_pivots: vec![0; n],
    };
    let mut sample = || {
        if case.precision == Precision::D {
            T::from_parts(data.next(), 0.)
        } else {
            data.make()
        }
    };
    if rhs == 0 {
        let probe: Vec<_> = (0..n).map(|_| sample().complex()).collect();
        let projection: Vec<_> = state
            .a
            .row
            .chunks_exact(n)
            .map(|row| {
                row.iter()
                    .zip(&probe)
                    .fold(Complex64::zero(), |sum, (&a, &x)| sum + a.complex() * x)
            })
            .collect();
        measure(
            runner,
            case,
            state,
            |mode, state| state.a.reset(mode),
            factor,
            |mode, state| {
                let a = |i: usize, j: usize| -> Complex64 {
                    state.a.work[if mode == Backend::OpenBlas {
                        j * n + i
                    } else {
                        i * n + j
                    }]
                    .complex()
                };
                let z: Vec<_> = (0..n)
                    .map(|i| {
                        (i..n).fold(Complex64::zero(), |sum, j| {
                            let upper = if cholesky { a(j, i).conj() } else { a(i, j) };
                            sum + upper * probe[j]
                        })
                    })
                    .collect();
                let mut expected = projection.clone();
                if !cholesky {
                    for i in 0..n {
                        let pivot = if mode == Backend::OpenBlas {
                            (state.vendor_pivots[i] as usize).wrapping_sub(1)
                        } else {
                            state.pivots[i]
                        };
                        if !(i..n).contains(&pivot)
                            || (i == 0 && case.fixture == Fixture::Pivot && pivot != n - 1)
                        {
                            return vec![Complex64::new(f64::NAN, 0.)];
                        }
                        expected.swap(i, pivot);
                    }
                }
                let residual = (0..n)
                    .map(|i| {
                        let lower = (0..i).fold(Complex64::zero(), |sum, j| sum + a(i, j) * z[j]);
                        let diagonal = if cholesky { a(i, i) } else { Complex64::one() };
                        magnitude(lower + diagonal * z[i] - expected[i])
                    })
                    .try_fold(0.0_f64, |largest, error| {
                        error.is_finite().then(|| largest.max(error))
                    })
                    .unwrap_or(f64::NAN);
                vec![residual.complex()]
            },
            Some(&[Complex64::zero()]),
            Comparison::Ordered,
            tolerance,
        );
        return;
    }

    let x: Vec<T> = (0..n * rhs).map(|_| sample()).collect();
    let b = (0..n * rhs)
        .map(|p| {
            let (i, j) = (p / rhs, p % rhs);
            (0..n).fold(T::zero(), |sum, k| {
                sum + state.a.row[i * n + k] * x[k * rhs + j]
            })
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
    measure(
        runner,
        case,
        Buffers::new(b, n, rhs),
        |mode, b| b.reset(mode),
        |mode, b| match (mode, cholesky) {
            (Backend::OpenBlas, false) => info(unsafe {
                (vendor.getrs)(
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
                (vendor.potrs)(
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
                .map(|p| {
                    let (i, j) = (p / rhs, p % rhs);
                    b.work[if mode == Backend::OpenBlas {
                        j * n + i
                    } else {
                        p
                    }]
                    .complex()
                })
                .collect()
        },
        Some(&expected),
        Comparison::Ordered,
        tolerance,
    );
}

fn lu_and_cholesky(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    macro_rules! typed {
        ($ty:ty, $getrf:literal, $getrs:literal, $potrf:literal, $potrs:literal, $tol:expr) => {{
            let vendor = DenseProvider {
                getrf: lapacke_fn!(lib, $getrf, i32, i32, i32, *mut $ty, i32, *mut i32),
                getrs: lapacke_fn!(
                    lib,
                    $getrs,
                    i32,
                    c_char,
                    i32,
                    i32,
                    *const $ty,
                    i32,
                    *const i32,
                    *mut $ty,
                    i32
                ),
                potrf: lapacke_fn!(lib, $potrf, i32, c_char, i32, *mut $ty, i32),
                potrs: lapacke_fn!(
                    lib,
                    $potrs,
                    i32,
                    c_char,
                    i32,
                    i32,
                    *const $ty,
                    i32,
                    *mut $ty,
                    i32
                ),
            };
            lu_and_cholesky_typed(runner, case, data, vendor, $tol);
        }};
    }
    match case.precision {
        Precision::S => typed!(
            f32,
            c"LAPACKE_sgetrf",
            c"LAPACKE_sgetrs",
            c"LAPACKE_spotrf",
            c"LAPACKE_spotrs",
            2e-4
        ),
        Precision::D => lu_and_cholesky_typed(
            runner,
            case,
            data,
            DenseProvider {
                getrf: lib.dgetrf(),
                getrs: lib.dgetrs(),
                potrf: lib.dpotrf(),
                potrs: lib.dpotrs(),
            },
            1e-8,
        ),
        Precision::C => typed!(
            Complex32,
            c"LAPACKE_cgetrf",
            c"LAPACKE_cgetrs",
            c"LAPACKE_cpotrf",
            c"LAPACKE_cpotrs",
            2e-4
        ),
        Precision::Z => typed!(
            Complex64,
            c"LAPACKE_zgetrf",
            c"LAPACKE_zgetrs",
            c"LAPACKE_zpotrf",
            c"LAPACKE_zpotrs",
            1e-8
        ),
    }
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
        let vendor = lapacke_fn!(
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

    let vendor_geqrf = lapacke_fn!(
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
    let vendor_geqp3 = lapacke_fn!(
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
    let mut workspace = if pivot { None } else { sweep_workspace(runner) };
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
            (_, false) => {
                let a = matrix(&mut state.a.work, m, n);
                match &mut workspace {
                    Some(ws) => ws.geqrf(a, &mut state.tau)?,
                    None => lapack::geqrf(a, &mut state.tau)?,
                }
                Ok(())
            }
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
