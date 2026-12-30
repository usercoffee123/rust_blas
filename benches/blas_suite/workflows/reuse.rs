use super::{check_info, compare_values, mat, mat_mut, measure_state, Case, Data, Lapacke, Route};
use crate::{ffi, Backend, Runner};
use blas_rust::linalg::{self, BandedLu, Cholesky, Lu};
use blas_rust::{BandedMatrixRef, LinearAlgebraWorkspace, Triangle};
use std::ffi::c_char;
use std::hint::black_box;
use std::time::Instant;

const N: c_char = b'N' as c_char;
const L: c_char = b'L' as c_char;
const BAND_LOWER: usize = 4;
const BAND_UPPER: usize = 6;
pub(super) const BAND_FACTOR_WIDTH: usize = 2 * BAND_LOWER + BAND_UPPER + 1;

#[derive(Clone, Copy)]
pub(super) enum Solve {
    Lu,
    Cholesky,
    Banded,
}

impl Solve {
    pub(super) const ALL: [Self; 3] = [Self::Lu, Self::Cholesky, Self::Banded];

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Lu => "lu",
            Self::Cholesky => "chol",
            Self::Banded => "banded-lu",
        }
    }
}

struct Problem {
    order: usize,
    rhs: usize,
    lower: usize,
    upper: usize,
    a: Vec<f64>,
    right: Vec<f64>,
    answer: Vec<f64>,
}

impl Problem {
    fn new(
        mut data: Data,
        mut answers: Data,
        kind: Solve,
        order: usize,
        rhs: usize,
        reuse: usize,
    ) -> Self {
        let answer: Vec<_> = (0..order * rhs * reuse).map(|_| answers.next()).collect();
        let mut right = vec![0.; answer.len()];
        let lower = BAND_LOWER;
        let upper = BAND_UPPER;
        let a = if matches!(kind, Solve::Banded) {
            let width = lower + upper + 1;
            let mut rows = vec![0.; order * width];
            for (i, row) in rows.chunks_exact_mut(width).enumerate() {
                for j in i.saturating_sub(lower)..(i + upper + 1).min(order) {
                    row[lower + j - i] = if j == i {
                        2.
                    } else {
                        data.next() / width as f64
                    };
                }
            }
            for (x, b) in answer
                .chunks_exact(order * rhs)
                .zip(right.chunks_exact_mut(order * rhs))
            {
                for (i, output) in b.chunks_exact_mut(rhs).enumerate() {
                    for j in i.saturating_sub(lower)..(i + upper + 1).min(order) {
                        let value = rows[i * width + lower + j - i];
                        for (dst, &xj) in output.iter_mut().zip(&x[j * rhs..(j + 1) * rhs]) {
                            *dst += value * xj;
                        }
                    }
                }
            }
            rows
        } else {
            // A diagonal plus a small rank-one term gives a known conditioned
            // dense system and forms B independently in linear time per RHS.
            let scale = (order as f64).sqrt().recip();
            let left: Vec<_> = (0..order).map(|_| data.next() * scale).collect();
            let right_factor = if matches!(kind, Solve::Cholesky) {
                left.clone()
            } else {
                (0..order).map(|_| data.next() * scale).collect()
            };
            let diagonal: Vec<_> = (0..order).map(|_| 2. + data.next().abs()).collect();
            // Permute the rows of the LU case to exercise its pivots.
            let shift = if matches!(kind, Solve::Lu) { 3 } else { 0 };
            let mut a = vec![0.; order * order];
            for (i, row) in a.chunks_exact_mut(order).enumerate() {
                let r = (i + shift) % order;
                for (value, &factor) in row.iter_mut().zip(&right_factor) {
                    *value = left[r] * factor;
                }
                row[r] += diagonal[r];
            }
            let mut projection = vec![0.; rhs];
            for (x, b) in answer
                .chunks_exact(order * rhs)
                .zip(right.chunks_exact_mut(order * rhs))
            {
                projection.fill(0.);
                for (&factor, row) in right_factor.iter().zip(x.chunks_exact(rhs)) {
                    for (dst, &value) in projection.iter_mut().zip(row) {
                        *dst += factor * value;
                    }
                }
                for (i, row) in b.chunks_exact_mut(rhs).enumerate() {
                    let r = (i + shift) % order;
                    for (j, dst) in row.iter_mut().enumerate() {
                        *dst = diagonal[r] * x[r * rhs + j] + left[r] * projection[j];
                    }
                }
            }
            a
        };
        Self {
            order,
            rhs,
            lower,
            upper,
            a,
            right,
            answer,
        }
    }
}

type Getrs =
    unsafe extern "C" fn(i32, c_char, i32, i32, *const f64, i32, *const i32, *mut f64, i32) -> i32;
type Potrs = unsafe extern "C" fn(i32, c_char, i32, i32, *const f64, i32, *mut f64, i32) -> i32;
type Gbtrs = unsafe extern "C" fn(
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
    i32,
) -> i32;

enum Vendor {
    Lu(Vec<f64>, Vec<i32>, Getrs),
    Cholesky(Vec<f64>, Potrs),
    Banded(Vec<f64>, Vec<i32>, Gbtrs),
}

impl Vendor {
    fn prepare(problem: &Problem, kind: Solve, lib: &Lapacke) -> Result<Self, String> {
        let n = problem.order as i32;
        let col = super::COLUMN_MAJOR;
        match kind {
            Solve::Lu => {
                let mut a = super::transpose(&problem.a, problem.order, problem.order);
                let mut pivots = vec![0; problem.order];
                check_info(unsafe {
                    lib.dgetrf()(col, n, n, a.as_mut_ptr(), n, pivots.as_mut_ptr())
                })?;
                Ok(Self::Lu(a, pivots, lib.dgetrs()))
            }
            Solve::Cholesky => {
                let mut a = super::transpose(&problem.a, problem.order, problem.order);
                check_info(unsafe { lib.dpotrf()(col, L, n, a.as_mut_ptr(), n) })?;
                Ok(Self::Cholesky(a, lib.dpotrs()))
            }
            Solve::Banded => {
                let factor = super::lapacke_fn!(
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
                let solve = super::lapacke_fn!(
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
                let (lower, upper) = (problem.lower, problem.upper);
                let width = lower + upper + 1;
                let ld = 2 * lower + upper + 1;
                let mut packed = vec![0.; problem.order * ld];
                let mut pivots = vec![0; problem.order];
                for (i, row) in problem.a.chunks_exact(width).enumerate() {
                    for j in i.saturating_sub(lower)..(i + upper + 1).min(problem.order) {
                        packed[j * ld + lower + upper + i - j] = row[lower + j - i];
                    }
                }
                check_info(unsafe {
                    factor(
                        col,
                        n,
                        n,
                        lower as i32,
                        upper as i32,
                        packed.as_mut_ptr(),
                        ld as i32,
                        pivots.as_mut_ptr(),
                    )
                })?;
                Ok(Self::Banded(packed, pivots, solve))
            }
        }
    }

    fn solve(&self, problem: &Problem, b: &mut [f64]) -> Result<(), String> {
        let (n, nrhs) = (problem.order as i32, problem.rhs as i32);
        let col = super::COLUMN_MAJOR;
        let result = unsafe {
            match self {
                Self::Lu(a, pivots, solve) => solve(
                    col,
                    N,
                    n,
                    nrhs,
                    a.as_ptr(),
                    n,
                    pivots.as_ptr(),
                    b.as_mut_ptr(),
                    n,
                ),
                Self::Cholesky(a, solve) => {
                    solve(col, L, n, nrhs, a.as_ptr(), n, b.as_mut_ptr(), n)
                }
                Self::Banded(a, pivots, solve) => {
                    let (lower, upper) = (problem.lower as i32, problem.upper as i32);
                    solve(
                        col,
                        N,
                        n,
                        lower,
                        upper,
                        nrhs,
                        a.as_ptr(),
                        2 * lower + upper + 1,
                        pivots.as_ptr(),
                        b.as_mut_ptr(),
                        n,
                    )
                }
            }
        };
        check_info(result)
    }
}

enum RustFactor {
    Lu(Lu<f64>),
    Cholesky(Cholesky<f64>),
    Banded(BandedLu<f64>),
}

impl RustFactor {
    fn prepare(
        problem: &Problem,
        kind: Solve,
        workspace: &mut LinearAlgebraWorkspace,
    ) -> Result<Self, String> {
        let n = problem.order;
        match kind {
            Solve::Lu => workspace
                .lu_factor(mat(&problem.a, n, n))
                .map(Self::Lu)
                .map_err(|e| e.to_string()),
            Solve::Cholesky => workspace
                .cholesky_factor(Triangle::Lower, mat(&problem.a, n, n))
                .map(Self::Cholesky)
                .map_err(|e| e.to_string()),
            Solve::Banded => {
                let (lower, upper) = (problem.lower, problem.upper);
                let a =
                    BandedMatrixRef::new(mat(&problem.a, n, lower + upper + 1), n, lower, upper)
                        .map_err(|e| e.to_string())?;
                linalg::banded_lu_factor(a)
                    .map(Self::Banded)
                    .map_err(|e| e.to_string())
            }
        }
    }
}

pub(super) fn prepared_solve(
    runner: &mut Runner,
    case: &Case,
    lib: &Lapacke,
    kind: Solve,
    order: usize,
    rhs: usize,
    reuse: usize,
) {
    let key = format!("workflow-prepared-{}-{order}-rhs{rhs}", kind.name());
    // Changing the reuse count preserves the coefficient matrix and the
    // earlier RHS batches so the cases measure the same workload prefix.
    let data = Data::new(runner.options.seed, &format!("{key}-a"));
    let answers = Data::new(runner.options.seed, &format!("{key}-x"));
    let problem = Problem::new(data, answers, kind, order, rhs, reuse);
    let mut vendor = None;
    let mut portable_factor = None;
    let mut native_factor = None;
    let mut portable = LinearAlgebraWorkspace::portable();
    let mut native = LinearAlgebraWorkspace::new();
    let mut column = vec![0.; order * rhs];
    let mut output = vec![0.; problem.right.len()];
    let plane = order * rhs;
    measure_state(
        runner,
        case,
        0.,
        "",
        &mut output,
        |_| {},
        |_, mode, output| {
            let mut prepare_us = 0.;
            if mode == Backend::OpenBlas {
                if vendor.is_none() {
                    let start = Instant::now();
                    vendor = Some(Vendor::prepare(&problem, kind, lib)?);
                    prepare_us = start.elapsed().as_secs_f64() * 1e6;
                }
                let factor = vendor.as_ref().unwrap();
                for (b, x) in problem
                    .right
                    .chunks_exact(plane)
                    .zip(output.chunks_exact_mut(plane))
                {
                    super::transpose_into(b, order, rhs, &mut column);
                    factor.solve(&problem, &mut column)?;
                    super::transpose_into(&column, rhs, order, x);
                }
                black_box(output);
                return Ok(((), Route::Lapacke, prepare_us));
            }

            let (factor, workspace) = if mode == Backend::Portable {
                (&mut portable_factor, &mut portable)
            } else {
                (&mut native_factor, &mut native)
            };
            if factor.is_none() {
                let start = Instant::now();
                *factor = Some(RustFactor::prepare(&problem, kind, workspace)?);
                prepare_us = start.elapsed().as_secs_f64() * 1e6;
            }
            let factor = factor.as_ref().unwrap();
            output.copy_from_slice(&problem.right);
            let (result, used_sme) =
                blas_rust::lapack::benchmark::with_qr_backend(mode == Backend::Portable, || {
                    for out in output.chunks_exact_mut(plane) {
                        let out = mat_mut(out, order, rhs);
                        match factor {
                            RustFactor::Lu(factor) => {
                                workspace.solve_factored_in_place(factor, out)?
                            }
                            RustFactor::Cholesky(factor) => {
                                workspace.solve_cholesky_in_place(factor, out)?
                            }
                            RustFactor::Banded(factor) => factor.solve_in_place(out)?,
                        }
                    }
                    Ok::<_, blas_rust::lapack::LapackError>(())
                });
            result.map_err(|error| error.to_string())?;
            black_box(output);
            Ok((
                (),
                if used_sme {
                    Route::LapackSme
                } else {
                    Route::Portable
                },
                prepare_us,
            ))
        },
        |output, _| compare_values(output, &problem.answer, 2e-10),
    );
}

#[derive(Clone, Copy)]
pub(super) enum Fixed {
    Left,
    Right,
}

impl Fixed {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Left => "fix-a",
            Self::Right => "fix-b",
        }
    }
}

pub(super) fn fixed_product(
    runner: &mut Runner,
    case: &Case,
    (m, n, k): (usize, usize, usize),
    reuse: usize,
    fixed: Fixed,
    ready: bool,
) {
    let key = format!("workflow-sgemm-{}-{m}x{n}x{k}", fixed.name());
    let mut a_data = Data::new(runner.options.seed, &format!("{key}-a"));
    let mut b_data = Data::new(runner.options.seed, &format!("{key}-b"));
    let scale = (k as f64).sqrt().recip();
    let generate = |data: &mut Data, size| -> Vec<f32> {
        (0..size).map(|_| (data.next() * scale) as f32).collect()
    };
    let activations: Vec<_> = (0..if matches!(fixed, Fixed::Left) {
        1
    } else {
        reuse
    })
        .map(|_| generate(&mut a_data, m * k))
        .collect();
    let weights: Vec<_> = (0..if matches!(fixed, Fixed::Right) {
        1
    } else {
        reuse
    })
        .map(|_| generate(&mut b_data, k * n))
        .collect();
    let operands = |i| {
        let ai = if matches!(fixed, Fixed::Left) { 0 } else { i };
        let bi = if matches!(fixed, Fixed::Right) { 0 } else { i };
        (&activations[ai][..], &weights[bi][..])
    };
    let checks: Vec<_> = (0..reuse)
        .map(|i| {
            let (a, b) = operands(i);
            (0..16)
                .map(|probe| {
                    let r = if probe == 0 {
                        m - 1
                    } else {
                        (probe * 127 + i) % m
                    };
                    let c = if probe == 0 {
                        n - 1
                    } else {
                        (probe * 337 + i * 293) % n
                    };
                    let expected: f64 = (0..k)
                        .map(|p| f64::from(a[r * k + p]) * f64::from(b[p * n + c]))
                        .sum();
                    (r * n + c, expected)
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let mut output = vec![0.; m * n * reuse];
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    let mut x86_rhs = None;
    #[cfg(feature = "sme")]
    let sme = runner
        .options
        .backends
        .contains(&Backend::Native)
        .then(blas_rust::sme::Sme::detect)
        .flatten()
        .filter(|_| matches!(fixed, Fixed::Left));
    #[cfg(feature = "sme")]
    let mut startup_a = sme.as_ref().filter(|_| ready).map(|_| vec![0.; m * k]);
    #[cfg(feature = "sme")]
    let prepared_a = sme
        .as_ref()
        .zip(startup_a.as_deref_mut())
        .map(|(sme, scratch)| {
            let start = Instant::now();
            let packed = sme.pack_a(m, k, &activations[0], scratch).unwrap();
            (packed, start.elapsed().as_secs_f64() * 1e6)
        });
    #[cfg(feature = "sme")]
    let mut a_scratch = sme.as_ref().filter(|_| !ready).map(|_| vec![0.; m * k]);
    #[cfg(feature = "sme")]
    let mut b_scratch = sme
        .as_ref()
        .map(|sme| vec![0.; sme.recommended_b_scratch_len(m, n, k)]);
    #[cfg(any(feature = "metal", feature = "cuda"))]
    let b = mat(&weights[0], k, n);
    #[cfg(any(feature = "metal", feature = "cuda"))]
    let mut prepared_b = None;
    #[cfg(not(any(feature = "sme", any(feature = "metal", feature = "cuda"))))]
    let _ = ready;

    measure_state(
        runner,
        case,
        2. * m as f64 * n as f64 * k as f64 * reuse as f64,
        "GFLOP/s",
        &mut output,
        |output| output.fill(f32::NAN),
        |ctx, mode, output| {
            let prepare_us = 0.;
            #[cfg(feature = "sme")]
            let a = if mode == Backend::Native {
                sme.as_ref()
                    .zip(a_scratch.as_deref_mut())
                    .map(|(sme, scratch)| sme.pack_a(m, k, &activations[0], scratch).unwrap())
            } else {
                None
            };
            #[cfg(feature = "sme")]
            let packed_a = if mode == Backend::Native {
                prepared_a.as_ref().map(|(packed, _)| packed).or(a.as_ref())
            } else {
                None
            };
            #[cfg(feature = "sme")]
            let prepare_us = if mode == Backend::Native {
                prepared_a.as_ref().map_or(0., |(_, elapsed)| *elapsed)
            } else {
                prepare_us
            };
            #[cfg(any(feature = "metal", feature = "cuda"))]
            let fresh_b;
            #[cfg(any(feature = "metal", feature = "cuda"))]
            let mut prepare_us = prepare_us;
            #[cfg(any(feature = "metal", feature = "cuda"))]
            let packed_b = if mode == Backend::Gpu && matches!(fixed, Fixed::Right) {
                if ready {
                    if prepared_b.is_none() {
                        let start = Instant::now();
                        let prepared = ctx
                            .gpu
                            .prepare_rhs_for(
                                mat(&activations[0], m, k),
                                b,
                                &mut output[..m * n],
                                Default::default(),
                            )
                            .map_err(|e| e.to_string())?;
                        if prepared.is_some() {
                            prepare_us = start.elapsed().as_secs_f64() * 1e6;
                        }
                        prepared_b = Some(prepared);
                    }
                    prepared_b.as_ref().and_then(Option::as_ref)
                } else {
                    fresh_b = ctx
                        .gpu
                        .prepare_rhs_for(
                            mat(&activations[0], m, k),
                            b,
                            &mut output[..m * n],
                            Default::default(),
                        )
                        .map_err(|e| e.to_string())?;
                    fresh_b.as_ref()
                }
            } else {
                None
            };

            #[cfg(all(feature = "x86", target_arch = "x86_64"))]
            let prepare_us = if mode == Backend::Native
                && matches!(fixed, Fixed::Right)
                && (!ready || x86_rhs.is_none())
            {
                let start = Instant::now();
                x86_rhs = crate::x86::cpu().and_then(|cpu| {
                    blas_rust::backend::x86::PackedRhs::<f32>::new(
                        cpu,
                        mat(&weights[0], k, n),
                        blas_rust::Transpose::None,
                    )
                });
                if ready {
                    start.elapsed().as_secs_f64() * 1e6
                } else {
                    0.
                }
            } else {
                prepare_us
            };
            let mut observed = None;
            for (i, output) in output.chunks_exact_mut(m * n).enumerate() {
                let (a, b) = operands(i);
                let route = match mode {
                    Backend::OpenBlas => {
                        unsafe {
                            ffi::cblas_sgemm(
                                ffi::ROW_MAJOR,
                                ffi::NO_TRANS,
                                ffi::NO_TRANS,
                                m as i32,
                                n as i32,
                                k as i32,
                                1.,
                                a.as_ptr(),
                                k as i32,
                                b.as_ptr(),
                                n as i32,
                                0.,
                                output.as_mut_ptr(),
                                n as i32,
                            )
                        };
                        Route::OpenBlas
                    }
                    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
                    Backend::Native if x86_rhs.is_some() => Route::cpu(
                        ctx.native
                            .mul_mat_into_using(
                                x86_rhs.as_mut().unwrap(),
                                mat(a, m, k),
                                mat(b, k, n),
                                output,
                                Default::default(),
                            )
                            .map_err(|e| e.to_string())?,
                    ),
                    #[cfg(feature = "sme")]
                    Backend::Native if packed_a.is_some() => {
                        sme.as_ref()
                            .unwrap()
                            .mul_packed_into_with_b_scratch(
                                n,
                                packed_a.unwrap(),
                                b,
                                output,
                                b_scratch.as_deref_mut().unwrap(),
                            )
                            .map_err(|e| e.to_string())?;
                        Route::Sme
                    }
                    #[cfg(any(feature = "metal", feature = "cuda"))]
                    Backend::Gpu => {
                        let a = mat(a, m, k);
                        let used = if let Some(rhs) = packed_b {
                            ctx.gpu.mul_mat_into_prepared_rhs(a, rhs, output)
                        } else {
                            ctx.gpu.mul_mat_into(a, mat(b, k, n), output)
                        }
                        .map_err(|e| e.to_string())?;
                        match used {
                            crate::gpu::Accelerated => Route::Gpu,
                            crate::gpu::Cpu(route) => Route::cpu(route),
                        }
                    }
                    _ => {
                        let cpu = if mode == Backend::Portable {
                            &mut ctx.portable
                        } else {
                            &mut ctx.native
                        };
                        Route::cpu(
                            cpu.mul_mat_into(mat(a, m, k), mat(b, k, n), output)
                                .map_err(|e| e.to_string())?,
                        )
                    }
                };
                observed = Some(match observed {
                    Some(previous) if previous != route => Route::Mixed,
                    _ => route,
                });
            }
            black_box(output);
            Ok((
                (),
                observed.expect("fixed product has a positive reuse count"),
                prepare_us,
            ))
        },
        |output, _| {
            for (i, (output, checks)) in output.chunks_exact(m * n).zip(&checks).enumerate() {
                if output.iter().any(|value| !value.is_finite()) {
                    return Err(format!("product {i} contains a nonfinite value"));
                }
                for &(index, expected) in checks {
                    let actual = f64::from(output[index]);
                    if (actual - expected).abs() > 5e-5 * (1. + expected.abs()) {
                        return Err(format!(
                            "product {i} at {index} is {actual:e}, expected {expected:e}"
                        ));
                    }
                }
            }
            Ok(())
        },
    );
}
