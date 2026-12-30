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

struct General<T, C> {
    rust_a: Vec<T>,
    rust_b: Vec<T>,
    a: Buffers<C>,
    b: Buffers<C>,
    alpha: Vec<C>,
    beta: Vec<C>,
    left: Vec<C>,
    right: Vec<C>,
}

fn general<T, C>(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data)
where
    T: Value + lapack::GeneralEigenScalar<Complex = C>,
    C: Value + lapack::LapackScalar,
{
    let n = case.n;
    let pencil = matches!(case.routine, Routine::Ggev | Routine::Gges);
    let schur = matches!(case.routine, Routine::Gees | Routine::Gges);
    let mut entries = || {
        let scale = T::from_parts(1. / (n as f64).sqrt(), 0.);
        (0..n * n)
            .map(|_| data.make::<T>() * scale)
            .collect::<Vec<_>>()
    };
    let mut a = entries();
    let mut b = if pencil {
        entries()
    } else {
        vec![T::zero(); n * n]
    };
    for i in 0..n {
        b[i * n + i] = b[i * n + i] + T::from_parts(2., 0.);
    }
    if case.fixture == Fixture::Infinite {
        for i in 0..n {
            b[(n - 1) * n + i] = T::zero();
            b[i * n + n - 1] = T::zero();
            a[i * n + i] = a[i * n + i] + T::one();
        }
    }
    let single = matches!(case.precision, Precision::S | Precision::C);
    macro_rules! complex_symbol {
        ($single:literal, $double:literal, $($arg:ty),+ $(,)?) => {{
            if single {
                lapacke_fn!(lib, $single, $($arg),+)
            } else {
                lapacke_fn!(lib, $double, $($arg),+)
            }
        }};
    }
    let vendor_geev = complex_symbol!(
        c"LAPACKE_cgeev",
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
    let vendor_ggev = complex_symbol!(
        c"LAPACKE_cggev",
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
    type Select<T> = Option<unsafe extern "C" fn(*const T) -> i32>;
    type SelectPair<T> = Option<unsafe extern "C" fn(*const T, *const T) -> i32>;
    let vendor_gees = complex_symbol!(
        c"LAPACKE_cgees",
        c"LAPACKE_zgees",
        i32,
        c_char,
        c_char,
        Select<C>,
        i32,
        *mut C,
        i32,
        *mut i32,
        *mut C,
        *mut C,
        i32
    );
    let vendor_gges = complex_symbol!(
        c"LAPACKE_cgges",
        c"LAPACKE_zgges",
        i32,
        c_char,
        c_char,
        c_char,
        SelectPair<C>,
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
    // Real-input Rust APIs produce complex eigenvectors and triangular Schur forms.
    // Convert the vendor operands before timing so its complex jobs return the same forms.
    let as_complex = |entries: &[T]| {
        entries
            .iter()
            .map(|&value| {
                let value = value.complex();
                C::from_parts(value.re, value.im)
            })
            .collect()
    };
    let state = General {
        rust_a: a.clone(),
        rust_b: b.clone(),
        a: Buffers::new(as_complex(&a), n, n),
        b: Buffers::new(as_complex(&b), n, n),
        alpha: vec![C::zero(); n],
        beta: vec![C::one(); n],
        left: vec![C::zero(); vectors],
        right: vec![C::zero(); vectors],
    };
    let probe: Vec<_> = (0..n).map(|_| data.make::<C>().complex()).collect();
    measure(
        runner,
        case,
        state,
        |mode, state| {
            if mode == Backend::OpenBlas {
                state.a.reset(mode);
                if pencil {
                    state.b.reset(mode);
                }
            } else {
                state.rust_a.copy_from_slice(&a);
                if pencil {
                    state.rust_b.copy_from_slice(&b);
                }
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
                        lapack::geev(MatrixRef::new(&state.rust_a, n, n).unwrap(), rust_job)?;
                    state.alpha = result.values;
                    if let Some(vectors) = result.right {
                        state.right = vectors;
                    }
                    Ok(())
                }
                (_, Ggev) => {
                    let result = lapack::ggev(
                        MatrixRef::new(&state.rust_a, n, n).unwrap(),
                        MatrixRef::new(&state.rust_b, n, n).unwrap(),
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
                    let result = lapack::gees(MatrixRef::new(&state.rust_a, n, n).unwrap())?;
                    state.alpha = result.values;
                    state.a.work = result.form;
                    state.right = result.vectors;
                    Ok(())
                }
                (_, Gges) => {
                    let result = lapack::gges(
                        MatrixRef::new(&state.rust_a, n, n).unwrap(),
                        MatrixRef::new(&state.rust_b, n, n).unwrap(),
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
                    .flat_map(|(&a, &b)| [a.complex(), b.complex()])
                    .collect::<Vec<_>>()
            } else {
                state.alpha.iter().map(|&value| value.complex()).collect()
            };
            let tolerance = if single { 1e-4 } else { 1e-7 };
            if case.vectors && !general_residual(mode, state, &probe, pencil, schur, tolerance) {
                result.fill(Complex64::new(f64::NAN, 0.));
            }
            result
        },
        None,
        if pencil {
            Comparison::Projective
        } else {
            Comparison::Unordered
        },
        if single { 1e-4 } else { 1e-8 },
    );
}

fn general_residual<T, C: Value>(
    mode: Backend,
    state: &General<T, C>,
    probe: &[Complex64],
    pencil: bool,
    schur: bool,
    tolerance: f64,
) -> bool {
    let n = probe.len();
    let right = |i, j| read(&state.right, mode, n, n, i, j).complex();
    let product = |a: &[C], x: &[Complex64]| {
        a.chunks_exact(n)
            .map(|row| {
                row.iter()
                    .zip(x)
                    .fold(Complex64::zero(), |sum, (&a, &x)| sum + a.complex() * x)
            })
            .collect::<Vec<_>>()
    };
    let adjoint = |q: &[C], x: &[Complex64]| {
        project(n, n, |i, j| read(q, mode, n, n, j, i).complex().conj(), x)
    };
    let check = |a: &[C], schur_factor: &[C]| {
        let z = project(n, n, right, probe);
        let t = project(
            n,
            n,
            |i, j| read(schur_factor, mode, n, n, i, j).complex(),
            probe,
        );
        let q = if pencil { &state.left } else { &state.right };
        let t_image = project(n, n, |i, j| read(q, mode, n, n, i, j).complex(), &t);
        let q_probe = project(n, n, |i, j| read(q, mode, n, n, i, j).complex(), probe);
        relative(&product(a, &z), &t_image) <= tolerance
            && relative(&adjoint(&state.right, &z), probe) <= tolerance
            && relative(&adjoint(q, &q_probe), probe) <= tolerance
    };
    if schur {
        let triangular = |form: &[C]| {
            (0..n).all(|i| {
                (0..i).all(|j| read(form, mode, n, n, i, j).complex() == Complex64::zero())
            })
        };
        return triangular(&state.a.work)
            && (!pencil || triangular(&state.b.work))
            && check(&state.a.row, &state.a.work)
            && (!pencil || check(&state.b.row, &state.b.work));
    }

    // Probe a few right eigenvectors, including the infinite eigenvalue for a singular B.
    let mut columns = vec![0, n / 2, n - 1];
    if pencil {
        if let Some((i, _)) = state
            .beta
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| magnitude(a.complex()).total_cmp(&magnitude(b.complex())))
        {
            columns.push(i);
        }
    }
    columns.into_iter().all(|j| {
        let x: Vec<_> = (0..n).map(|i| right(i, j)).collect();
        let ax = product(&state.a.row, &x);
        let bx = if pencil {
            product(&state.b.row, &x)
        } else {
            x.clone()
        };
        let (alpha, beta) = (state.alpha[j].complex(), state.beta[j].complex());
        let residual: f64 = ax
            .iter()
            .zip(&bx)
            .map(|(&a, &b)| magnitude(beta * a - alpha * b))
            .fold(0., f64::hypot);
        let norm = magnitude(alpha).hypot(magnitude(beta));
        let vector_norm = x.iter().map(|&value| magnitude(value)).fold(0., f64::hypot);
        vector_norm.is_finite() && vector_norm > 0. && residual <= tolerance * norm * vector_norm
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
        Routine::Geev | Routine::Ggev | Routine::Gees | Routine::Gges => match case.precision {
            Precision::S => general::<f32, Complex32>(runner, case, lib, data),
            Precision::D => general::<f64, Complex64>(runner, case, lib, data),
            Precision::C => general::<Complex32, Complex32>(runner, case, lib, data),
            Precision::Z => general::<Complex64, Complex64>(runner, case, lib, data),
        },
        _ => unreachable!(),
    }
}
