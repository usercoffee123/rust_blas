use super::*;
use blas_rust::{linalg::QrScalar, LinearAlgebraWorkspace, MatrixRef, Side};

type Factor<T> = unsafe extern "C" fn(i32, i32, i32, *mut T, i32, *mut T, *mut T, i32) -> i32;
type Form<T> = unsafe extern "C" fn(i32, i32, i32, i32, *mut T, i32, *const T, *mut T, i32) -> i32;
type Apply<T> = unsafe extern "C" fn(
    i32,
    c_char,
    c_char,
    i32,
    i32,
    i32,
    *const T,
    i32,
    *const T,
    *mut T,
    i32,
    *mut T,
    i32,
) -> i32;
type RustPivot<T> = fn(MatrixMut<'_, T>, &mut [T], &mut [usize]) -> Result<(), lapack::LapackError>;

enum Pivot<T: MatrixScalar> {
    Real(unsafe extern "C" fn(i32, i32, i32, *mut T, i32, *mut i32, *mut T, *mut T, i32) -> i32),
    Complex(
        unsafe extern "C" fn(
            i32,
            i32,
            i32,
            *mut T,
            i32,
            *mut i32,
            *mut T,
            *mut T,
            i32,
            *mut T::Real,
        ) -> i32,
    ),
}

enum Vendor<T: MatrixScalar> {
    Factor(Factor<T>),
    Pivot(Pivot<T>),
    Form(Form<T>),
    Apply(Apply<T>),
}

struct Qr<T> {
    a: Buffers<T>,
    tau: Vec<T>,
    pivots: Vec<usize>,
    vendor_pivots: Vec<i32>,
}

fn entry<T: Value>(a: &[T], mode: Backend, m: usize, n: usize, i: usize, j: usize) -> Complex64 {
    a[if mode == Backend::OpenBlas {
        j * m + i
    } else {
        i * n + j
    }]
    .complex()
}

// Apply the saved Householder vectors in widened precision to an independent
// probe, without forming Q or relying on an implementation's GEMM routine.
fn apply_probe<T: Value>(
    z: &mut [Complex64],
    tau: &[T],
    a: impl Fn(usize, usize) -> Complex64,
    adjoint: bool,
) {
    let apply_reflector = |z: &mut [Complex64], j: usize, scalar: Complex64| {
        let inner = z
            .iter()
            .enumerate()
            .skip(j + 1)
            .fold(z[j], |sum, (i, &value)| sum + a(i, j).conj() * value)
            * scalar;
        z[j] = z[j] - inner;
        for (i, value) in z.iter_mut().enumerate().skip(j + 1) {
            *value = *value - a(i, j) * inner;
        }
    };
    if adjoint {
        for (j, &t) in tau.iter().enumerate() {
            apply_reflector(z, j, t.complex().conj());
        }
    } else {
        for (j, &t) in tau.iter().enumerate().rev() {
            apply_reflector(z, j, t.complex());
        }
    }
}

fn relative_error(actual: Complex64, expected: Complex64) -> f64 {
    let residual = magnitude(actual - expected) / (1. + magnitude(expected));
    if residual.is_finite() {
        residual
    } else {
        f64::INFINITY
    }
}

fn read_output<T: Value>(a: &Buffers<T>, mode: Backend, m: usize, n: usize) -> Vec<Complex64> {
    (0..m * n)
        .map(|i| entry(&a.work, mode, m, n, i / n, i % n))
        .collect()
}

fn run_factor<T: Value + QrScalar>(
    runner: &mut Runner,
    case: &Case,
    data: &mut Data,
    vendor: Vendor<T>,
    rust_pivot: RustPivot<T>,
    tolerance: f64,
) {
    let (m, n) = (case.m, case.n);
    let depth = m.min(n);
    let (mi, ni) = (m as i32, n as i32);
    let pivoting = matches!(vendor, Vendor::Pivot(_));
    let mut state = Qr {
        a: Buffers::new(dense(case, data), m, n),
        tau: vec![T::zero(); depth],
        pivots: vec![0; n],
        vendor_pivots: vec![0; n],
    };
    let mut rwork = vec![T::Real::zero(); 2 * n];
    let mut vendor_call = |state: &mut Qr<T>, work: *mut T, len: i32| {
        let a = state.a.work.as_mut_ptr();
        let tau = state.tau.as_mut_ptr();
        let pivots = state.vendor_pivots.as_mut_ptr();
        // The LP64 bindings have the queried workspace and the checked typed
        // buffers for these fixed fixture dimensions. Complex GEQP3 also uses RWORK.
        info(unsafe {
            match vendor {
                Vendor::Factor(call) => call(COL, mi, ni, a, mi, tau, work, len),
                Vendor::Pivot(Pivot::Real(call)) => {
                    call(COL, mi, ni, a, mi, pivots, tau, work, len)
                }
                Vendor::Pivot(Pivot::Complex(call)) => call(
                    COL,
                    mi,
                    ni,
                    a,
                    mi,
                    pivots,
                    tau,
                    work,
                    len,
                    rwork.as_mut_ptr(),
                ),
                _ => unreachable!(),
            }
        })
    };
    let mut work = queried_workspace(|capacity| vendor_call(&mut state, capacity, -1));
    let probes: [Vec<_>; 2] =
        std::array::from_fn(|_| (0..n).map(|_| data.make::<Complex64>()).collect());
    let mut sweep = super::factors::sweep_workspace(runner);
    let mut portable = LinearAlgebraWorkspace::portable();
    let mut native = LinearAlgebraWorkspace::new();
    measure(
        runner,
        case,
        state,
        |mode, state| {
            state.a.reset(mode);
            state.vendor_pivots.fill(0);
        },
        |mode, state| {
            if mode == Backend::OpenBlas {
                vendor_call(state, work.as_mut_ptr(), work.len() as i32)
            } else {
                let a = matrix(&mut state.a.work, m, n);
                if pivoting {
                    rust_pivot(a, &mut state.tau, &mut state.pivots)?;
                } else {
                    let workspace = if let Some(ws) = sweep.as_mut() {
                        ws
                    } else if mode == Backend::Portable {
                        &mut portable
                    } else {
                        &mut native
                    };
                    workspace.geqrf(a, &mut state.tau)?;
                }
                Ok(())
            }
        },
        |mode, state| {
            let a = |i, j| entry(&state.a.work, mode, m, n, i, j);
            let mut permutation = (0..n).collect::<Vec<_>>();
            if pivoting {
                for (i, pivot) in permutation.iter_mut().enumerate() {
                    *pivot = if mode == Backend::OpenBlas {
                        usize::try_from(i64::from(state.vendor_pivots[i]) - 1).unwrap_or(n)
                    } else {
                        state.pivots[i]
                    };
                }
                let mut used = vec![false; n];
                if permutation
                    .iter()
                    .any(|&pivot| pivot >= n || std::mem::replace(&mut used[pivot], true))
                {
                    return vec![Complex64::new(f64::INFINITY, 0.); probes.len()];
                }
            }
            probes
                .iter()
                .map(|probe| {
                    let mut rx = vec![Complex64::zero(); m];
                    let mut x = probe.clone();
                    for (j, &value) in probe.iter().enumerate() {
                        x[permutation[j]] = value;
                    }
                    for (i, value) in rx.iter_mut().take(depth).enumerate() {
                        *value = (i..n).fold(Complex64::zero(), |sum, j| sum + a(i, j) * probe[j]);
                    }
                    apply_probe(&mut rx, &state.tau, a, false);
                    let residual = rx
                        .iter()
                        .zip(state.a.row.chunks_exact(n))
                        .map(|(&got, row)| {
                            let expected = row
                                .iter()
                                .zip(&x)
                                .fold(Complex64::zero(), |sum, (&a, &x)| sum + a.complex() * x);
                            relative_error(got, expected)
                        })
                        .fold(0.0_f64, f64::max);
                    Complex64::new(residual, 0.)
                })
                .collect()
        },
        Some(&[Complex64::zero(); 2]),
        Comparison::Ordered,
        tolerance,
    );
}

fn run_q<T: Value + QrScalar>(
    runner: &mut Runner,
    case: &Case,
    data: &mut Data,
    vendor: Vendor<T>,
    tolerance: f64,
) {
    let (m, n, rhs) = (case.m, case.n, case.rhs);
    let (mi, ni, ri) = (m as i32, n as i32, rhs as i32);
    let form = matches!(vendor, Vendor::Form(_));
    let mut factor = dense::<T>(case, data);
    let mut tau = vec![T::zero(); n];
    let mut portable = LinearAlgebraWorkspace::portable();
    portable
        .geqrf(matrix(&mut factor, m, n), &mut tau)
        .expect("prepare QR reflectors");
    let vendor_factor = column_major(&factor, m, n);
    let mut native = LinearAlgebraWorkspace::new();
    let seed: Vec<T> = (0..m * rhs).map(|_| data.make()).collect();
    let cols = if form { n } else { rhs };
    let adjoint = case.op != Transpose::None;
    let mut expected = vec![Complex64::zero(); m * cols];
    let (mut probe, a) = (vec![Complex64::zero(); m], |i, j| {
        entry(&factor, Backend::Portable, m, n, i, j)
    });
    for j in 0..cols {
        for i in 0..m {
            probe[i] = if form {
                Complex64::new(f64::from(i == j), 0.)
            } else {
                seed[i * rhs + j].complex()
            };
        }
        apply_probe(&mut probe, &tau, a, adjoint);
        for (i, &value) in probe.iter().enumerate() {
            expected[i * cols + j] = value;
        }
    }
    let mut state = Buffers::new(if form { factor.clone() } else { seed }, m, cols);
    let trans = match case.op {
        Transpose::None => NORMAL,
        Transpose::Transpose => b'T' as c_char,
        Transpose::ConjugateTranspose => b'C' as c_char,
    };
    let vendor_call = |state: &mut Buffers<T>, work: *mut T, len: i32| {
        // A has m leading rows in either operation. For apply, Q is read from
        // the saved column-major reflectors and C is a distinct m-by-rhs buffer.
        info(unsafe {
            match vendor {
                Vendor::Form(call) => call(
                    COL,
                    mi,
                    ni,
                    ni,
                    state.work.as_mut_ptr(),
                    mi,
                    tau.as_ptr(),
                    work,
                    len,
                ),
                Vendor::Apply(call) => call(
                    COL,
                    LOWER,
                    trans,
                    mi,
                    ri,
                    ni,
                    vendor_factor.as_ptr(),
                    mi,
                    tau.as_ptr(),
                    state.work.as_mut_ptr(),
                    mi,
                    work,
                    len,
                ),
                _ => unreachable!(),
            }
        })
    };
    let mut work = queried_workspace(|capacity| vendor_call(&mut state, capacity, -1));
    measure(
        runner,
        case,
        state,
        |mode, state| state.reset(mode),
        |mode, state| {
            if mode == Backend::OpenBlas {
                vendor_call(state, work.as_mut_ptr(), work.len() as i32)
            } else {
                let workspace = if mode == Backend::Portable {
                    &mut portable
                } else {
                    &mut native
                };
                let out = matrix(&mut state.work, m, cols);
                if form {
                    workspace.form_q(out, &tau)?;
                } else {
                    workspace.apply_q(
                        Side::Left,
                        case.op,
                        MatrixRef::new(&factor, m, n).unwrap(),
                        &tau,
                        out,
                    )?;
                }
                Ok(())
            }
        },
        |mode, state| read_output(state, mode, m, cols),
        Some(&expected),
        Comparison::Ordered,
        tolerance,
    );
}

macro_rules! load {
    ($case:expr, $lib:expr, $ty:ty, $real:ty, $pivot:path, $factor:literal, $pivot_symbol:literal,
     $form:literal, $apply:literal $(, $rwork:ty)?) => {{
        let vendor = match $case.routine {
            Routine::Geqrf => Vendor::Factor(lapacke_fn!($lib, $factor,
                i32, i32, i32, *mut $ty, i32, *mut $ty, *mut $ty, i32)),
            Routine::Geqp3 => Vendor::Pivot($pivot(lapacke_fn!($lib, $pivot_symbol,
                i32, i32, i32, *mut $ty, i32, *mut i32, *mut $ty, *mut $ty, i32 $(, *mut $rwork)?))),
            Routine::Orgqr => Vendor::Form(lapacke_fn!($lib, $form,
                i32, i32, i32, i32, *mut $ty, i32, *const $ty, *mut $ty, i32)),
            Routine::Ormqr => Vendor::Apply(lapacke_fn!($lib, $apply,
                i32, c_char, c_char, i32, i32, i32, *const $ty, i32, *const $ty, *mut $ty, i32, *mut $ty, i32)),
            _ => unreachable!(),
        };
        (vendor, 32. * f64::from(<$real>::EPSILON) * $case.m.max($case.n) as f64)
    }};
}

pub(super) fn run(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    macro_rules! dispatch {
        ($pivot:path, $($args:tt)*) => {{
            let (vendor, tolerance) = load!(case, lib, $($args)*);
            if matches!(case.routine, Routine::Orgqr | Routine::Ormqr) {
                run_q(runner, case, data, vendor, tolerance);
            } else {
                run_factor(runner, case, data, vendor, $pivot, tolerance);
            }
        }};
    }
    match case.precision {
        Precision::S => dispatch!(
            lapack::geqp3,
            f32,
            f32,
            Pivot::Real,
            c"LAPACKE_sgeqrf_work",
            c"LAPACKE_sgeqp3_work",
            c"LAPACKE_sorgqr_work",
            c"LAPACKE_sormqr_work"
        ),
        Precision::D => dispatch!(
            lapack::geqp3,
            f64,
            f64,
            Pivot::Real,
            c"LAPACKE_dgeqrf_work",
            c"LAPACKE_dgeqp3_work",
            c"LAPACKE_dorgqr_work",
            c"LAPACKE_dormqr_work"
        ),
        Precision::C => dispatch!(
            lapack::complex_qr::geqp3,
            Complex32,
            f32,
            Pivot::Complex,
            c"LAPACKE_cgeqrf_work",
            c"LAPACKE_cgeqp3_work",
            c"LAPACKE_cungqr_work",
            c"LAPACKE_cunmqr_work",
            f32
        ),
        Precision::Z => dispatch!(
            lapack::complex_qr::geqp3,
            Complex64,
            f64,
            Pivot::Complex,
            c"LAPACKE_zgeqrf_work",
            c"LAPACKE_zgeqp3_work",
            c"LAPACKE_zungqr_work",
            c"LAPACKE_zunmqr_work",
            f64
        ),
    }
}
