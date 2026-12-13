use super::*;
use blas_rust::MatrixRef;

struct Spectrum<T> {
    a: Buffers<T>,
    values: Vec<f64>,
}

fn hermitian<T: Value>(
    runner: &mut Runner,
    case: &Case,
    data: &mut Data,
    rust: fn(
        Triangle,
        lapack::Eigenvectors,
        MatrixMut<'_, T>,
        &mut [f64],
    ) -> Result<(), lapack::LapackError>,
    mut vendor: impl FnMut(c_char, i32, &mut [T], &mut [f64]) -> Result<(), Failure>,
) {
    let n = case.n;
    let scale = T::from_parts(1. / (n as f64).sqrt(), 0.);
    let mut a = vec![T::zero(); n * n];
    if case.fixture == Fixture::Clustered {
        fixtures::diagonal(&mut a, n, n, |i| fixtures::clustered_value(i, n));
        let rotation = fixtures::Rotations::new(n, data);
        rotation.rows(&mut a, n);
        rotation.columns(&mut a, n);
        if case.routine == Routine::Heev {
            let phases: Vec<_> = (0..n)
                .map(|_| {
                    let (sin, cos) = data.next().sin_cos();
                    T::from_parts(cos, sin)
                })
                .collect();
            for i in 0..n {
                for j in 0..i {
                    let value = phases[i] * a[i * n + j] * phases[j].conj();
                    a[i * n + j] = value;
                    a[j * n + i] = value.conj();
                }
            }
        }
    } else {
        for i in 0..n {
            a[i * n + i] = T::from_parts(data.next(), 0.);
            for j in 0..i {
                let value = data.make::<T>() * scale;
                a[i * n + j] = value;
                a[j * n + i] = value.conj();
            }
        }
    }
    let state = Spectrum {
        a: Buffers::new(a, n, n),
        values: vec![0.; n],
    };
    let job = if case.vectors {
        lapack::Eigenvectors::Compute
    } else {
        lapack::Eigenvectors::ValuesOnly
    };
    let probe: Vec<_> = (0..n).map(|_| data.make::<T>()).collect();
    measure(
        runner,
        case,
        state,
        |mode, state| state.a.reset(mode),
        |mode, state| {
            if mode == Backend::OpenBlas {
                let job = if case.vectors { b'V' as c_char } else { NORMAL };
                vendor(job, n as i32, &mut state.a.work, &mut state.values)
            } else {
                Ok(rust(
                    Triangle::Lower,
                    job,
                    matrix(&mut state.a.work, n, n),
                    &mut state.values,
                )?)
            }
        },
        |mode, state| {
            let q = |i, j| read(&state.a.work, mode, n, n, i, j);
            let mut output: Vec<_> = state.values.iter().copied().map(Value::complex).collect();
            if case.vectors {
                // Probe A Q = Q Λ and QᴴQ = I without comparing arbitrarily chosen eigenvectors.
                let qx = project(n, n, q, &probe);
                let ax: Vec<_> = state
                    .a
                    .row
                    .chunks_exact(n)
                    .map(|row| dot(row, &qx))
                    .collect();
                let scaled: Vec<_> = probe
                    .iter()
                    .zip(&state.values)
                    .map(|(&x, &value)| x * T::from_parts(value, 0.))
                    .collect();
                let qlx = project(n, n, q, &scaled);
                let restored = project(n, n, |i, j| q(j, i).conj(), &qx);
                if relative(&ax, &qlx) > 1e-8 || relative(&restored, &probe) > 1e-8 {
                    output.fill(Complex64::new(f64::NAN, 0.));
                }
            }
            output
        },
        None,
        Comparison::Ordered,
        1e-8,
    );
}

fn read<T: Copy>(a: &[T], mode: Backend, rows: usize, cols: usize, i: usize, j: usize) -> T {
    a[if mode == Backend::OpenBlas {
        j * rows + i
    } else {
        i * cols + j
    }]
}

fn project<T: Value>(rows: usize, cols: usize, a: impl Fn(usize, usize) -> T, x: &[T]) -> Vec<T> {
    (0..rows)
        .map(|i| (0..cols).fold(T::zero(), |sum, j| sum + a(i, j) * x[j]))
        .collect()
}

fn relative<T: Value>(a: &[T], b: &[T]) -> f64 {
    let residual = a
        .iter()
        .zip(b)
        .map(|(&a, &b)| magnitude((a - b).complex()))
        .fold(0., f64::hypot);
    let scale = b
        .iter()
        .map(|&b| magnitude(b.complex()))
        .fold(0., f64::hypot);
    residual / scale.max(1.)
}

struct Svd {
    spectrum: Spectrum<f64>,
    u: Vec<f64>,
    vt: Vec<f64>,
}

fn svd(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    let (m, n) = (case.m, case.n);
    let k = m.min(n);
    let (uc, vr) = if case.full { (m, n) } else { (k, k) };
    let vendor = lapacke_fn!(
        lib,
        c"LAPACKE_dgesvd_work",
        i32,
        c_char,
        c_char,
        i32,
        i32,
        *mut f64,
        i32,
        *mut f64,
        *mut f64,
        i32,
        *mut f64,
        i32,
        *mut f64,
        i32
    );
    let divide = lapacke_fn!(
        lib,
        c"LAPACKE_dgesdd_work",
        i32,
        c_char,
        i32,
        i32,
        *mut f64,
        i32,
        *mut f64,
        *mut f64,
        i32,
        *mut f64,
        i32,
        *mut f64,
        i32,
        *mut i32
    );
    let mut a: Vec<f64> = (0..m * n).map(|_| data.next()).collect();
    if case.fixture == Fixture::Clustered {
        fixtures::diagonal(&mut a, m, n, |i| fixtures::clustered_value(i, k));
        fixtures::Rotations::new(m, data).rows(&mut a, n);
        fixtures::Rotations::new(n, data).columns(&mut a, n);
    }
    let mut state = Svd {
        spectrum: Spectrum {
            a: Buffers::new(a, m, n),
            values: vec![0.; k],
        },
        u: vec![0.; if case.vectors { m * uc } else { 1 }],
        vt: vec![0.; if case.vectors { vr * n } else { 1 }],
    };
    let job = (if case.full {
        b'A'
    } else if case.vectors {
        b'S'
    } else {
        b'N'
    }) as c_char;
    let mut iwork = vec![0; 8 * k];
    let mut vendor_call = |state: &mut Svd, work: &mut [f64], lwork| {
        let Svd { spectrum, u, vt } = state;
        let a = spectrum.a.work.as_mut_ptr();
        let s = spectrum.values.as_mut_ptr();
        let (u, vt, w) = (u.as_mut_ptr(), vt.as_mut_ptr(), work.as_mut_ptr());
        info(unsafe {
            if case.routine == Routine::Gesdd {
                divide(
                    COL,
                    job,
                    m as i32,
                    n as i32,
                    a,
                    m as i32,
                    s,
                    u,
                    m as i32,
                    vt,
                    vr as i32,
                    w,
                    lwork,
                    iwork.as_mut_ptr(),
                )
            } else {
                vendor(
                    COL, job, job, m as i32, n as i32, a, m as i32, s, u, m as i32, vt, vr as i32,
                    w, lwork,
                )
            }
        })
    };
    let mut optimal = [0.];
    vendor_call(&mut state, &mut optimal, -1)
        .unwrap_or_else(|error| panic!("{} workspace: {error}", case.id));
    let mut work = vec![0.; optimal[0] as usize];
    let lwork = work.len() as i32;
    let probe: Vec<f64> = (0..n).map(|_| data.next()).collect();
    let u_probe: Vec<f64> = (0..uc).map(|_| data.next()).collect();
    let v_probe: Vec<f64> = (0..vr).map(|_| data.next()).collect();
    let ax: Vec<_> = state
        .spectrum
        .a
        .row
        .chunks_exact(n)
        .map(|row| dot(row, &probe))
        .collect();
    measure(
        runner,
        case,
        state,
        |mode, state| {
            // Rust borrows A for gesvd, so only the destructive LAPACKE call needs its copy restored.
            if mode == Backend::OpenBlas {
                state.spectrum.a.reset(mode);
            }
        },
        |mode, state| {
            if mode == Backend::OpenBlas {
                vendor_call(state, &mut work, lwork)
            } else {
                Ok(lapack::gesvd(
                    MatrixRef::new(&state.spectrum.a.row, m, n).unwrap(),
                    &mut state.spectrum.values,
                    case.vectors.then(|| matrix(&mut state.u, m, uc)),
                    case.vectors.then(|| matrix(&mut state.vt, vr, n)),
                )?)
            }
        },
        |mode, state| {
            let mut output = state
                .spectrum
                .values
                .iter()
                .copied()
                .map(Value::complex)
                .collect::<Vec<_>>();
            if case.vectors {
                let u = |i, j| read(&state.u, mode, m, uc, i, j);
                let vt = |i, j| read(&state.vt, mode, vr, n, i, j);
                let mut vtx = project(k, n, vt, &probe);
                for (value, s) in vtx.iter_mut().zip(&state.spectrum.values) {
                    *value *= s;
                }
                let usvtx = project(m, k, u, &vtx);
                let ux = project(m, uc, u, &u_probe);
                let vtx = project(n, vr, |i, j| vt(j, i), &v_probe);
                let uhu = project(uc, m, |i, j| u(j, i), &ux);
                let vhv = project(vr, n, vt, &vtx);
                if relative(&usvtx, &ax) > 1e-8
                    || relative(&uhu, &u_probe) > 1e-8
                    || relative(&vhv, &v_probe) > 1e-8
                {
                    output.fill(Complex64::new(f64::NAN, 0.));
                }
            }
            output
        },
        None,
        Comparison::Ordered,
        1e-8,
    );
}

struct General {
    a: Buffers<Complex64>,
    b: Buffers<Complex64>,
    alpha: Vec<Complex64>,
    beta: Vec<Complex64>,
    left: Vec<Complex64>,
    right: Vec<Complex64>,
}

fn general(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    type C = Complex64;
    let n = case.n;
    let pencil = matches!(case.routine, Routine::Ggev | Routine::Gges);
    let schur = matches!(case.routine, Routine::Gees | Routine::Gges);
    let mut entries = || {
        let scale = C::new(1. / (n as f64).sqrt(), 0.);
        (0..n * n)
            .map(|_| data.make::<C>() * scale)
            .collect::<Vec<_>>()
    };
    let mut a = entries();
    let mut b = if pencil {
        entries()
    } else {
        vec![C::zero(); n * n]
    };
    for i in 0..n {
        b[i * n + i] = b[i * n + i] + C::new(2., 0.);
    }
    if case.fixture == Fixture::Infinite {
        for i in 0..n {
            b[(n - 1) * n + i] = C::zero();
            b[i * n + n - 1] = C::zero();
            a[i * n + i] = a[i * n + i] + C::one();
        }
    }
    let vendor_geev = lapacke_fn!(
        lib,
        c"LAPACKE_zgeev",
        i32,
        c_char,
        c_char,
        i32,
        *mut C,
        i32,
        *mut C,
        *mut C,
        i32,
        *mut C,
        i32
    );
    let vendor_ggev = lapacke_fn!(
        lib,
        c"LAPACKE_zggev",
        i32,
        c_char,
        c_char,
        i32,
        *mut C,
        i32,
        *mut C,
        i32,
        *mut C,
        *mut C,
        *mut C,
        i32,
        *mut C,
        i32
    );
    type Select = Option<unsafe extern "C" fn(*const C) -> i32>;
    type SelectPair = Option<unsafe extern "C" fn(*const C, *const C) -> i32>;
    let vendor_gees = lapacke_fn!(
        lib,
        c"LAPACKE_zgees",
        i32,
        c_char,
        c_char,
        Select,
        i32,
        *mut C,
        i32,
        *mut i32,
        *mut C,
        *mut C,
        i32
    );
    let vendor_gges = lapacke_fn!(
        lib,
        c"LAPACKE_zgges",
        i32,
        c_char,
        c_char,
        c_char,
        SelectPair,
        i32,
        *mut C,
        i32,
        *mut C,
        i32,
        *mut i32,
        *mut C,
        *mut C,
        *mut C,
        i32,
        *mut C,
        i32
    );
    let vectors = if case.vectors { n * n } else { 1 };
    let state = General {
        a: Buffers::new(a, n, n),
        b: Buffers::new(b, n, n),
        alpha: vec![C::zero(); n],
        beta: vec![C::one(); n],
        left: vec![C::zero(); vectors],
        right: vec![C::zero(); vectors],
    };
    let probe: Vec<_> = (0..n).map(|_| data.make::<C>()).collect();
    measure(
        runner,
        case,
        state,
        |mode, state| {
            state.a.reset(mode);
            if pencil {
                state.b.reset(mode);
            }
        },
        |mode, state| {
            let rust_job = if case.vectors {
                lapack::GeneralEigenvectors::Right
            } else {
                lapack::GeneralEigenvectors::ValuesOnly
            };
            let left = state.left.as_mut_ptr();
            let right = state.right.as_mut_ptr();
            let ni = n as i32;
            let vector_job = b'V' as c_char;
            let right_job = if case.vectors { vector_job } else { NORMAL };
            let ldvr = if case.vectors { ni } else { 1 };
            let mut sdim = 0;
            use Routine::*;
            match (mode, case.routine) {
                (Backend::OpenBlas, Geev) => info(unsafe {
                    vendor_geev(
                        COL,
                        NORMAL,
                        right_job,
                        ni,
                        state.a.work.as_mut_ptr(),
                        ni,
                        state.alpha.as_mut_ptr(),
                        left,
                        1,
                        right,
                        ldvr,
                    )
                }),
                (Backend::OpenBlas, Ggev) => info(unsafe {
                    vendor_ggev(
                        COL,
                        NORMAL,
                        right_job,
                        ni,
                        state.a.work.as_mut_ptr(),
                        ni,
                        state.b.work.as_mut_ptr(),
                        ni,
                        state.alpha.as_mut_ptr(),
                        state.beta.as_mut_ptr(),
                        left,
                        1,
                        right,
                        ldvr,
                    )
                }),
                (Backend::OpenBlas, Gees) => info(unsafe {
                    vendor_gees(
                        COL,
                        vector_job,
                        NORMAL,
                        None,
                        ni,
                        state.a.work.as_mut_ptr(),
                        ni,
                        &mut sdim,
                        state.alpha.as_mut_ptr(),
                        right,
                        ni,
                    )
                }),
                (Backend::OpenBlas, Gges) => info(unsafe {
                    vendor_gges(
                        COL,
                        vector_job,
                        vector_job,
                        NORMAL,
                        None,
                        ni,
                        state.a.work.as_mut_ptr(),
                        ni,
                        state.b.work.as_mut_ptr(),
                        ni,
                        &mut sdim,
                        state.alpha.as_mut_ptr(),
                        state.beta.as_mut_ptr(),
                        left,
                        ni,
                        right,
                        ni,
                    )
                }),
                (_, Geev) => {
                    let result =
                        lapack::geev(MatrixRef::new(&state.a.work, n, n).unwrap(), rust_job)?;
                    state.alpha = result.values;
                    if let Some(vectors) = result.right {
                        state.right = vectors;
                    }
                    Ok(())
                }
                (_, Ggev) => {
                    let result = lapack::ggev(
                        MatrixRef::new(&state.a.work, n, n).unwrap(),
                        MatrixRef::new(&state.b.work, n, n).unwrap(),
                        rust_job,
                    )?;
                    state.alpha = result.alpha;
                    state.beta = result.beta;
                    if let Some(vectors) = result.right {
                        state.right = vectors;
                    }
                    Ok(())
                }
                (_, Gees) => {
                    let result = lapack::gees(MatrixRef::new(&state.a.work, n, n).unwrap())?;
                    state.alpha = result.values;
                    state.a.work = result.form;
                    state.right = result.vectors;
                    Ok(())
                }
                (_, Gges) => {
                    let result = lapack::gges(
                        MatrixRef::new(&state.a.work, n, n).unwrap(),
                        MatrixRef::new(&state.b.work, n, n).unwrap(),
                    )?;
                    state.alpha = result.alpha;
                    state.beta = result.beta;
                    state.a.work = result.a;
                    state.b.work = result.b;
                    state.left = result.left;
                    state.right = result.right;
                    Ok(())
                }
                _ => unreachable!(),
            }
        },
        |mode, state| {
            let mut result = if pencil {
                state
                    .alpha
                    .iter()
                    .zip(&state.beta)
                    .flat_map(|(&a, &b)| [a, b])
                    .collect::<Vec<_>>()
            } else {
                state.alpha.clone()
            };
            if case.vectors && !general_residual(mode, state, &probe, pencil, schur) {
                result.fill(C::new(f64::NAN, 0.));
            }
            result
        },
        None,
        if pencil {
            Comparison::Projective
        } else {
            Comparison::Unordered
        },
        1e-8,
    );
}

fn general_residual(
    mode: Backend,
    state: &General,
    probe: &[Complex64],
    pencil: bool,
    schur: bool,
) -> bool {
    let n = probe.len();
    let right = |i, j| read(&state.right, mode, n, n, i, j);
    let product = |a: &[Complex64], x: &[Complex64]| {
        a.chunks_exact(n).map(|row| dot(row, x)).collect::<Vec<_>>()
    };
    let check = |a: &[Complex64], schur_factor: &[Complex64]| {
        let z = project(n, n, right, probe);
        let t = project(n, n, |i, j| read(schur_factor, mode, n, n, i, j), probe);
        let q = |i, j| {
            if pencil {
                read(&state.left, mode, n, n, i, j)
            } else {
                right(i, j)
            }
        };
        relative(&product(a, &z), &project(n, n, q, &t)) <= 1e-7
    };
    if schur {
        return check(&state.a.row, &state.a.work)
            && (!pencil || check(&state.b.row, &state.b.work));
    }

    // Probe a few right eigenvectors, including the infinite eigenvalue for a singular B.
    let mut columns = vec![0, n / 2, n - 1];
    if pencil {
        if let Some((i, _)) = state
            .beta
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| magnitude(**a).total_cmp(&magnitude(**b)))
        {
            columns.push(i);
        }
    }
    columns.into_iter().all(|j| {
        let x: Vec<_> = (0..n).map(|i| right(i, j)).collect();
        let ax = product(&state.a.row, &x);
        let bx = if pencil { product(&state.b.row, &x) } else { x };
        let (alpha, beta) = (state.alpha[j], state.beta[j]);
        let residual: f64 = ax
            .iter()
            .zip(&bx)
            .map(|(&a, &b)| magnitude(beta * a - alpha * b))
            .fold(0., f64::hypot);
        let norm = magnitude(alpha).hypot(magnitude(beta));
        residual <= 1e-7 * norm
    })
}

pub(super) fn run(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    match case.routine {
        Routine::Syev | Routine::Syevd => {
            let syev = lapacke_fn!(
                lib,
                c"LAPACKE_dsyev_work",
                i32,
                c_char,
                c_char,
                i32,
                *mut f64,
                i32,
                *mut f64,
                *mut f64,
                i32
            );
            let syevd = lapacke_fn!(
                lib,
                c"LAPACKE_dsyevd_work",
                i32,
                c_char,
                c_char,
                i32,
                *mut f64,
                i32,
                *mut f64,
                *mut f64,
                i32,
                *mut i32,
                i32
            );
            let n = case.n;
            let scale = if case.routine == Routine::Syevd && case.vectors {
                1 + 6 * n + 2 * n * n
            } else {
                35 * n
            };
            let mut work = vec![0.; scale];
            let mut iwork = vec![0; 3 + 5 * n];
            hermitian(runner, case, data, lapack::syev, |job, ni, a, w| {
                info(unsafe {
                    if case.routine == Routine::Syevd {
                        syevd(
                            COL,
                            job,
                            LOWER,
                            ni,
                            a.as_mut_ptr(),
                            ni,
                            w.as_mut_ptr(),
                            work.as_mut_ptr(),
                            scale as i32,
                            iwork.as_mut_ptr(),
                            iwork.len() as i32,
                        )
                    } else {
                        syev(
                            COL,
                            job,
                            LOWER,
                            ni,
                            a.as_mut_ptr(),
                            ni,
                            w.as_mut_ptr(),
                            work.as_mut_ptr(),
                            scale as i32,
                        )
                    }
                })
            });
        }
        Routine::Heev => {
            let vendor = lapacke_fn!(
                lib,
                c"LAPACKE_zheev_work",
                i32,
                c_char,
                c_char,
                i32,
                *mut Complex64,
                i32,
                *mut f64,
                *mut Complex64,
                i32,
                *mut f64
            );
            let mut work = vec![Complex64::zero(); 35 * case.n];
            let mut rwork = vec![0.; 3 * case.n - 2];
            hermitian(runner, case, data, lapack::heev, |job, ni, a, w| {
                info(unsafe {
                    vendor(
                        COL,
                        job,
                        LOWER,
                        ni,
                        a.as_mut_ptr(),
                        ni,
                        w.as_mut_ptr(),
                        work.as_mut_ptr(),
                        work.len() as i32,
                        rwork.as_mut_ptr(),
                    )
                })
            });
        }
        Routine::Gesvd | Routine::Gesdd => svd(runner, case, lib, data),
        Routine::Geev | Routine::Ggev | Routine::Gees | Routine::Gges => {
            general(runner, case, lib, data)
        }
        _ => unreachable!(),
    }
}
