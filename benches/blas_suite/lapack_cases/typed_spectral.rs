use super::*;
use blas_rust::{
    lapack::{HermitianEigenScalar, LapackReal, SvdScalar},
    MatrixRef,
};

struct Spectrum<T: MatrixScalar> {
    a: Buffers<T>,
    values: Vec<T::Real>,
    u: Vec<T>,
    vh: Vec<T>,
}

fn read<T: Value>(
    a: &[T],
    mode: Backend,
    rows: usize,
    cols: usize,
    i: usize,
    j: usize,
) -> Complex64 {
    let index = if mode == Backend::OpenBlas {
        j * rows + i
    } else {
        i * cols + j
    };
    a[index].complex()
}

fn project(rows: usize, a: impl Fn(usize, usize) -> Complex64, x: &[Complex64]) -> Vec<Complex64> {
    (0..rows)
        .map(|i| {
            x.iter()
                .enumerate()
                .fold(Complex64::zero(), |sum, (j, &x)| sum + a(i, j) * x)
        })
        .collect()
}

fn residual(left: &[Complex64], right: &[Complex64]) -> f64 {
    let numerator = left
        .iter()
        .zip(right)
        .fold(0_f64, |norm, (&x, &y)| norm.hypot(magnitude(x - y)));
    let denominator = right
        .iter()
        .fold(0_f64, |norm, &x| norm.hypot(magnitude(x)));
    let ratio = numerator / denominator.max(1.);
    if ratio.is_finite() {
        ratio
    } else {
        f64::INFINITY
    }
}

fn probe(data: &mut Data, len: usize) -> Vec<Complex64> {
    (0..len).map(|_| data.make()).collect()
}

fn phase<T: Value>(data: &mut Data, count: usize) -> Vec<T> {
    (0..count)
        .map(|_| {
            let (sin, cos) = (data.next() * std::f64::consts::PI).sin_cos();
            T::from_parts(cos, sin)
        })
        .collect()
}

fn apply_phase<T: Value>(a: &mut [T], left: &[T], right: &[T]) {
    for (i, row) in a.chunks_exact_mut(right.len()).enumerate() {
        for (value, &r) in row.iter_mut().zip(right) {
            *value = left[i] * *value * r.conj();
        }
    }
}

fn check_vectors<T: Value>(
    state: &Spectrum<T>,
    mode: Backend,
    m: usize,
    n: usize,
    uc: usize,
    vr: usize,
    probes: &[(Vec<Complex64>, Vec<Complex64>, Vec<Complex64>)],
    tolerance: f64,
) -> bool
where
    T::Real: Value,
{
    let k = state.values.len();
    let u = |i, j| read(&state.u, mode, m, uc, i, j);
    let vh = |i, j| read(&state.vh, mode, vr, n, i, j);
    probes.iter().all(|(x, pu, pv)| {
        let input = project(m, |i, j| state.a.row[i * n + j].complex(), x);
        let mut projected = project(k, vh, x);
        for (value, &s) in projected.iter_mut().zip(&state.values) {
            *value = *value * s.complex();
        }
        let reconstructed = project(m, u, &projected);
        let up = project(m, u, pu);
        let vhp = project(n, |i, j| vh(j, i).conj(), pv);
        residual(&reconstructed, &input) <= tolerance
            && residual(&project(uc, |i, j| u(j, i).conj(), &up), pu) <= tolerance
            && residual(&project(vr, vh, &vhp), pv) <= tolerance
    })
}

fn svd_typed<T: Value + SvdScalar>(
    runner: &mut Runner,
    case: &Case,
    data: &mut Data,
    mut vendor: impl FnMut(
        i32,
        i32,
        c_char,
        i32,
        i32,
        &mut Spectrum<T>,
        *mut T,
        i32,
    ) -> Result<(), Failure>,
) where
    T::Real: Value,
{
    let (m, n) = (case.m, case.n);
    let k = m.min(n);
    let (uc, vr) = if case.full { (m, n) } else { (k, k) };
    let mut a = vec![T::zero(); m * n];
    fixtures::diagonal(&mut a, m, n, |i| fixtures::condition_value(i, k, 2.));
    fixtures::Rotations::new(m, data).rows(&mut a, n);
    fixtures::Rotations::new(n, data).columns(&mut a, n);
    if matches!(case.precision, Precision::C | Precision::Z) {
        apply_phase(&mut a, &phase::<T>(data, m), &phase::<T>(data, n));
    }
    let mut state = Spectrum {
        a: Buffers::new(a, m, n),
        values: vec![T::Real::zero(); k],
        u: vec![T::zero(); if case.vectors { m * uc } else { 1 }],
        vh: vec![T::zero(); if case.vectors { vr * n } else { 1 }],
    };
    let job = if case.full {
        b'A' as c_char
    } else if case.vectors {
        b'S' as c_char
    } else {
        NORMAL
    };
    let mut vendor_call = |state: &mut Spectrum<T>, work: *mut T, len| {
        let (ldu, ldvh) = if case.vectors {
            (m as i32, vr as i32)
        } else {
            (1, 1)
        };
        vendor(m as i32, n as i32, job, ldu, ldvh, state, work, len)
    };
    let mut work = queried_workspace(|capacity| vendor_call(&mut state, capacity, -1));
    let expected: Vec<_> = (0..k)
        .map(|i| Complex64::new(fixtures::condition_value(i, k, 2.), 0.))
        .collect();
    let probes: Vec<_> = (0..2)
        .map(|_| (probe(data, n), probe(data, uc), probe(data, vr)))
        .collect();
    let tolerance = 64. * Into::<f64>::into(T::Real::epsilon()) * m.max(n) as f64;
    measure(
        runner,
        case,
        state,
        |mode, state| {
            if mode == Backend::OpenBlas {
                state.a.reset(mode);
            }
        },
        |mode, state| {
            if mode == Backend::OpenBlas {
                vendor_call(state, work.as_mut_ptr(), work.len() as i32)
            } else {
                let a = MatrixRef::new(&state.a.row, m, n).unwrap();
                let u = case.vectors.then(|| matrix(&mut state.u, m, uc));
                let vh = case.vectors.then(|| matrix(&mut state.vh, vr, n));
                Ok(lapack::gesvd(a, &mut state.values, u, vh)?)
            }
        },
        |mode, state| {
            let mut values: Vec<_> = state.values.iter().copied().map(Value::complex).collect();
            if case.vectors && !check_vectors(state, mode, m, n, uc, vr, &probes, tolerance) {
                values.fill(Complex64::new(f64::NAN, 0.));
            }
            values
        },
        Some(&expected),
        Comparison::Ordered,
        tolerance,
    );
}

macro_rules! svd_vendor {
    ($lib:expr, $ty:ty, $symbol:literal) => {{
        let call = lapacke_fn!($lib, $symbol, i32, c_char, c_char, i32, i32, *mut $ty, i32,
            *mut $ty, *mut $ty, i32, *mut $ty, i32, *mut $ty, i32);
        move |m, n, job, ldu, ldvh, state: &mut Spectrum<$ty>, work, len| {
            // The input, declared output shapes and native work array have independent, checked spans.
            info(unsafe {
                call(COL, job, job, m, n, state.a.work.as_mut_ptr(), m, state.values.as_mut_ptr(),
                    state.u.as_mut_ptr(), ldu, state.vh.as_mut_ptr(), ldvh, work, len)
            })
        }
    }};
}

pub(super) fn svd(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    macro_rules! complex {
        ($ty:ty, $real:ident, $symbol:literal) => {{
            let mut rwork = vec![0 as $real; 5 * case.m.min(case.n)];
            // The optional vendor argument shares the real component ABI.
            let call = lapacke_fn!(lib, $symbol, i32, c_char, c_char, i32, i32, *mut $ty, i32,
                *mut $real, *mut $ty, i32, *mut $ty, i32, *mut $ty, i32, *mut $real);
            svd_typed(runner, case, data, move |m, n, job, ldu, ldvh, state: &mut Spectrum<$ty>, work, len| {
                // Complex GESVD needs 5*k real workspace elements in addition to queried complex scratch.
                info(unsafe { call(COL, job, job, m, n, state.a.work.as_mut_ptr(), m, state.values.as_mut_ptr(),
                    state.u.as_mut_ptr(), ldu, state.vh.as_mut_ptr(), ldvh, work, len, rwork.as_mut_ptr()) })
            });
        }};
    }
    match case.precision {
        Precision::S => svd_typed(
            runner,
            case,
            data,
            svd_vendor!(lib, f32, c"LAPACKE_sgesvd_work"),
        ),
        Precision::D => svd_typed(
            runner,
            case,
            data,
            svd_vendor!(lib, f64, c"LAPACKE_dgesvd_work"),
        ),
        Precision::C => complex!(Complex32, f32, c"LAPACKE_cgesvd_work"),
        Precision::Z => complex!(Complex64, f64, c"LAPACKE_zgesvd_work"),
    }
}

fn eigen_typed<T: Value + HermitianEigenScalar>(
    runner: &mut Runner,
    case: &Case,
    data: &mut Data,
    mut vendor: impl FnMut(i32, c_char, &mut Spectrum<T>, *mut T, i32) -> Result<(), Failure>,
) where
    T::Real: Value,
{
    let n = case.n;
    let mut a = vec![T::zero(); n * n];
    fixtures::diagonal(&mut a, n, n, |i| fixtures::clustered_value(i, n));
    let rotations = fixtures::Rotations::new(n, data);
    rotations.rows(&mut a, n);
    rotations.columns(&mut a, n);
    if matches!(case.precision, Precision::C | Precision::Z) {
        let phases = phase::<T>(data, n);
        apply_phase(&mut a, &phases, &phases);
    }
    // Enforce the intended Hermitian matrix after rounding the rotations.
    for i in 0..n {
        a[i * n + i] = T::from_real(a[i * n + i].real());
        for j in 0..i {
            a[j * n + i] = a[i * n + j].conj();
        }
    }
    let mut state = Spectrum {
        a: Buffers::new(a, n, n),
        values: vec![T::Real::zero(); n],
        u: vec![],
        vh: vec![],
    };
    let (job, rust_job) = if case.vectors {
        (b'V' as c_char, lapack::Eigenvectors::Compute)
    } else {
        (NORMAL, lapack::Eigenvectors::ValuesOnly)
    };
    let mut work = queried_workspace(|capacity| vendor(n as i32, job, &mut state, capacity, -1));
    let expected: Vec<_> = (0..n)
        .map(|i| Complex64::new(fixtures::clustered_value(i, n), 0.))
        .collect();
    let probes: [Vec<_>; 2] = std::array::from_fn(|_| probe(data, n));
    let tolerance = 64. * Into::<f64>::into(T::Real::epsilon()) * n as f64;
    measure(
        runner,
        case,
        state,
        |mode, state| state.a.reset(mode),
        |mode, state| {
            if mode == Backend::OpenBlas {
                vendor(n as i32, job, state, work.as_mut_ptr(), work.len() as i32)
            } else {
                Ok(lapack::heev(
                    Triangle::Lower,
                    rust_job,
                    matrix(&mut state.a.work, n, n),
                    &mut state.values,
                )?)
            }
        },
        |mode, state| {
            let mut values: Vec<_> = state.values.iter().copied().map(Value::complex).collect();
            if case.vectors {
                let q = |i, j| read(&state.a.work, mode, n, n, i, j);
                let valid = probes.iter().all(|probe| {
                    let qx = project(n, q, probe);
                    let ax = project(n, |i, j| state.a.row[i * n + j].complex(), &qx);
                    let scaled: Vec<_> = probe.iter().zip(&values).map(|(&x, &s)| x * s).collect();
                    let reference = project(n, q, &scaled);
                    residual(&ax, &reference) <= tolerance
                        && residual(&project(n, |i, j| q(j, i).conj(), &qx), probe) <= tolerance
                });
                if !valid {
                    values.fill(Complex64::new(f64::NAN, 0.));
                }
            }
            values
        },
        Some(&expected),
        Comparison::Ordered,
        tolerance,
    );
}

pub(super) fn eigen(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    match case.precision {
        Precision::S => {
            let vendor = lapacke_fn!(
                lib,
                c"LAPACKE_ssyev_work",
                i32,
                c_char,
                c_char,
                i32,
                *mut f32,
                i32,
                *mut f32,
                *mut f32,
                i32
            );
            eigen_typed(
                runner,
                case,
                data,
                |n, job, state: &mut Spectrum<f32>, work, len| {
                    // A, W and WORK are disjoint and satisfy the LAPACKE workspace contract.
                    info(unsafe {
                        vendor(
                            COL,
                            job,
                            LOWER,
                            n,
                            state.a.work.as_mut_ptr(),
                            n,
                            state.values.as_mut_ptr(),
                            work,
                            len,
                        )
                    })
                },
            );
        }
        Precision::C => {
            let vendor = lapacke_fn!(
                lib,
                c"LAPACKE_cheev_work",
                i32,
                c_char,
                c_char,
                i32,
                *mut Complex32,
                i32,
                *mut f32,
                *mut Complex32,
                i32,
                *mut f32
            );
            let mut rwork = vec![0.; (3 * case.n - 2).max(1)];
            eigen_typed(
                runner,
                case,
                data,
                |n, job, state: &mut Spectrum<Complex32>, work, len| {
                    // A, W and the requested complex and real work buffers are disjoint.
                    info(unsafe {
                        vendor(
                            COL,
                            job,
                            LOWER,
                            n,
                            state.a.work.as_mut_ptr(),
                            n,
                            state.values.as_mut_ptr(),
                            work,
                            len,
                            rwork.as_mut_ptr(),
                        )
                    })
                },
            );
        }
        _ => unreachable!(),
    }
}
