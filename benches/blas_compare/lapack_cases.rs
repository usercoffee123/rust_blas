use super::cases::{Case, Routine};
use super::fixture_data::Data;
use super::lapacke::{Lapacke, COL};
use super::{Backend, Context, Route, Runner};
use blas_rust::{lapack, MatrixMut, Triangle};
use std::ffi::c_char;
use std::hint::black_box;

const LOWER: c_char = b'L' as c_char;

fn fixture(case: &Case, data: &mut Data) -> Vec<f64> {
    let (n, ld) = (case.n, case.leading_dimension);
    let mut a = vec![0.; n * ld];
    if case.routine == Routine::Potrf {
        for i in 0..n {
            a[i * ld + i] = 2_f64.powf(-(i as f64) / (n - 1) as f64);
        }
        // Apply the same orthogonal rotations on both sides to keep condition number 2.
        let mut rotations = Vec::new();
        let mut step = 1;
        while step < n {
            for base in (0..n).step_by(step * 2) {
                for i in base..(base + step).min(n.saturating_sub(step)) {
                    let (sin, cos) = (data.next() + 0.5).sin_cos();
                    rotations.push((i, i + step, cos, sin));
                }
            }
            step *= 2;
        }
        for &(i, j, c, s) in &rotations {
            let (left, right) = a.split_at_mut(j * ld);
            for (x, y) in left[i * ld..i * ld + n].iter_mut().zip(right) {
                (*x, *y) = (c * *x - s * *y, s * *x + c * *y);
            }
        }
        for (i, j, c, s) in rotations {
            for row in a.chunks_exact_mut(ld) {
                (row[i], row[j]) = (c * row[i] - s * row[j], s * row[i] + c * row[j]);
            }
        }
    } else {
        let scale = 1. / (n as f64).sqrt();
        for (i, row) in a.chunks_exact_mut(ld).enumerate() {
            for value in &mut row[..n] {
                *value = data.next() * scale;
                let _ = data.next();
            }
            row[i] += 2.;
        }
        if case.routine == Routine::Getrf {
            let (front, last) = a.split_at_mut((n - 1) * ld);
            front[..n].swap_with_slice(&mut last[..n]);
        }
    }
    a
}

struct Factors {
    work: Vec<f64>,
    pivots: Vec<usize>,
    vendor_pivots: Vec<i32>,
    tau: Vec<f64>,
    qr_work: Vec<f64>,
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn check(
    case: &Case,
    mode: Backend,
    factors: &Factors,
    probe: &[f64],
    projection: &[f64],
) -> Option<String> {
    let n = case.n;
    let ld = case.leading_dimension;
    let entry = |i, j| {
        let index = if mode == Backend::OpenBlas {
            j * ld + i
        } else {
            i * ld + j
        };
        factors.work[index]
    };
    let chol = case.routine == Routine::Potrf;
    let mut actual: Vec<f64> = (0..n)
        .map(|i| {
            (i..n)
                .map(|j| (if chol { entry(j, i) } else { entry(i, j) }) * probe[j])
                .sum()
        })
        .collect();
    let mut expected = projection.to_vec();
    if case.routine == Routine::Geqrf {
        // Q is the product of the stored Householder reflectors.
        for (j, &tau) in factors.tau.iter().enumerate().rev() {
            let mut inner = actual[j];
            for (i, &value) in actual.iter().enumerate().skip(j + 1) {
                inner += entry(i, j) * value;
            }
            inner *= tau;
            actual[j] -= inner;
            for (i, value) in actual.iter_mut().enumerate().skip(j + 1) {
                *value -= entry(i, j) * inner;
            }
        }
    } else {
        if !chol {
            // LAPACKE pivots are one-based, Rust's pivots are zero-based.
            for i in 0..n {
                let pivot = if mode == Backend::OpenBlas {
                    factors.vendor_pivots[i].wrapping_sub(1) as usize
                } else {
                    factors.pivots[i]
                };
                if !(i..n).contains(&pivot) {
                    return Some(format!("{i}\tinvalid pivot {pivot}\t{}..{n}", i));
                }
                expected.swap(i, pivot);
            }
        }
        // Work backwards so the input entries that later rows need stay intact.
        for i in (0..n).rev() {
            let lower = (0..i).map(|j| entry(i, j) * actual[j]).sum::<f64>();
            let diagonal = if chol { entry(i, i) } else { 1. };
            actual[i] = lower + diagonal * actual[i];
        }
    }
    actual
        .iter()
        .zip(&expected)
        .enumerate()
        .find_map(|(index, (&got, &reference))| {
            (!(got - reference).abs().is_finite() || (got - reference).abs() > 1e-8)
                .then(|| format!("{index}\t{got}\t{reference}"))
        })
}

pub(super) fn run(runner: &mut Runner, case: &Case, lib: &Lapacke) {
    let (n, ld) = (case.n, case.leading_dimension);
    let (ni, ldi) = (n as i32, ld as i32);
    let key = match case.routine {
        Routine::Getrf => format!("lu-{n}x{n}-0x0-pivot"),
        Routine::Potrf => format!("chol-{n}x{n}-0x0-cond2"),
        Routine::Geqrf => format!("qr-{n}x{n}-0x0"),
        _ => unreachable!(),
    };
    let mut data = Data::new(runner.options.seed, &key);
    let row = fixture(case, &mut data);
    let column = super::fixture_data::column_major(&row, n, ld);
    let probe: Vec<_> = (0..n).map(|_| data.next()).collect();
    let projection: Vec<_> = row.chunks_exact(ld).map(|r| dot(r, &probe)).collect();
    let mut factors = Factors {
        work: vec![0.; n * ld],
        pivots: vec![0; n],
        vendor_pivots: vec![0; n],
        tau: vec![0.; n],
        qr_work: Vec::new(),
    };

    // Resolve once, before measurement. Query vendor-owned QR workspace capacity.
    let getrf = lib.dgetrf();
    let potrf = lib.dpotrf();
    let geqrf = lib.dgeqrf();
    if case.routine == Routine::Geqrf {
        let mut size = 0.;
        let info = unsafe {
            geqrf(
                COL,
                ni,
                ni,
                factors.work.as_mut_ptr(),
                ldi,
                factors.tau.as_mut_ptr(),
                &mut size,
                -1,
            )
        };
        assert!(
            info == 0 && size.is_finite() && size >= 1. && size <= i32::MAX as f64,
            "invalid LAPACKE_dgeqrf_work workspace query: info={info}, size={size}"
        );
        factors.qr_work.resize(size as usize, 0.);
    }

    let reset = |state: &mut Factors, mode| {
        let input = if mode == Backend::OpenBlas {
            &column
        } else {
            &row
        };
        state.work.copy_from_slice(input);
    };
    // Use the same reusable workspace at every worker limit in a sweep.
    // The ordinary benchmark keeps its standalone LAPACK entry points.
    let threaded = runner.options.threaded;
    let exec = |ctx: &mut Context, mode, state: &mut Factors| {
        if mode == Backend::OpenBlas {
            let info = unsafe {
                match case.routine {
                    Routine::Getrf => getrf(
                        COL,
                        ni,
                        ni,
                        state.work.as_mut_ptr(),
                        ldi,
                        state.vendor_pivots.as_mut_ptr(),
                    ),
                    Routine::Potrf => potrf(COL, LOWER, ni, state.work.as_mut_ptr(), ldi),
                    Routine::Geqrf => geqrf(
                        COL,
                        ni,
                        ni,
                        state.work.as_mut_ptr(),
                        ldi,
                        state.tau.as_mut_ptr(),
                        state.qr_work.as_mut_ptr(),
                        state.qr_work.len() as i32,
                    ),
                    _ => unreachable!(),
                }
            };
            (
                Route::Lapacke,
                (info != 0).then(|| format!("\tLAPACKE info={info}\tsuccess")),
            )
        } else {
            let portable = mode == Backend::Portable;
            let (result, sme) = lapack::benchmark::with_qr_backend(portable, || {
                let a = MatrixMut::with_stride(&mut state.work, n, n, ld).unwrap();
                if threaded {
                    let workspace = if portable {
                        &mut ctx.portable
                    } else {
                        &mut ctx.native
                    };
                    match case.routine {
                        Routine::Getrf => workspace.getrf(a, &mut state.pivots),
                        Routine::Potrf => workspace.potrf(Triangle::Lower, a),
                        Routine::Geqrf => workspace.geqrf(a, &mut state.tau),
                        _ => unreachable!(),
                    }
                } else {
                    match case.routine {
                        Routine::Getrf => lapack::getrf(a, &mut state.pivots),
                        Routine::Potrf => lapack::potrf(Triangle::Lower, a),
                        Routine::Geqrf => lapack::geqrf(a, &mut state.tau),
                        _ => unreachable!(),
                    }
                }
            });
            let route = if sme {
                Route::LapackSme
            } else {
                Route::Portable
            };
            (
                route,
                result.err().map(|error| format!("\t{error}\tsuccess")),
            )
        }
    };
    let valid = runner.validate(case, |ctx, mode| {
        reset(&mut factors, mode);
        let (route, error) = exec(ctx, mode, &mut factors);
        (
            route,
            error.or_else(|| check(case, mode, &factors, &probe, &projection)),
        )
    });
    runner.measure(
        case,
        &valid,
        &mut factors,
        reset,
        |ctx, mode, state| {
            let (route, error) = exec(ctx, mode, black_box(state));
            assert!(
                error.is_none(),
                "{}: {}",
                case.id,
                error.unwrap_or_default()
            );
            route
        },
        |_| None,
    );
}
