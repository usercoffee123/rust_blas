use super::*;
use blas_rust::MatrixRef;

pub(super) fn run(runner: &mut Runner, case: &Case, lib: &Lapacke, data: &mut Data) {
    let (n, rhs) = (case.n, case.rhs);
    let (ni, ri) = (n as i32, rhs as i32);
    let a: Vec<f64> = dense(case, data);
    let a_view = MatrixRef::new(&a, n, n).unwrap();
    let mut lu = a.clone();
    let mut pivots = vec![0; n];
    lapack::getrf(matrix(&mut lu, n, n), &mut pivots).unwrap();
    let lu_view = MatrixRef::new(&lu, n, n).unwrap();
    let vendor_lu = column_major(&lu, n, n);
    if matches!(case.routine, Routine::Gecon) {
        let norm = (0..n)
            .map(|j| (0..n).map(|i| a[i * n + j].abs()).sum::<f64>())
            .fold(0., f64::max);
        let vendor = lapacke_fn!(
            lib,
            c"LAPACKE_dgecon",
            i32,
            c_char,
            i32,
            *const f64,
            i32,
            f64,
            *mut f64
        );
        measure(
            runner,
            case,
            0.,
            |_, _| {},
            |mode, estimate| {
                if mode == Backend::OpenBlas {
                    info(unsafe {
                        vendor(
                            COL,
                            b'1' as c_char,
                            ni,
                            vendor_lu.as_ptr(),
                            ni,
                            norm,
                            estimate,
                        )
                    })
                } else {
                    *estimate = lapack::gecon(lapack::ConditionNorm::One, lu_view, norm)?;
                    Ok(())
                }
            },
            |_, &estimate| {
                // Different norm estimators can return different valid estimates.
                let log = if estimate > 0. && estimate <= 1. {
                    estimate.ln()
                } else {
                    f64::NAN
                };
                vec![log.complex()]
            },
            None,
            Comparison::Ordered,
            0.3,
        );
        return;
    }

    let vendor = lapacke_fn!(
        lib,
        c"LAPACKE_dgerfs",
        i32,
        c_char,
        i32,
        i32,
        *const f64,
        i32,
        *const f64,
        i32,
        *const i32,
        *const f64,
        i32,
        *mut f64,
        i32,
        *mut f64,
        *mut f64
    );
    let vendor_a = column_major(&a, n, n);
    let vendor_pivots: Vec<i32> = pivots.iter().map(|&p| p as i32 + 1).collect();
    let x: Vec<f64> = (0..n * rhs).map(|_| data.next()).collect();
    let b: Vec<f64> = (0..n * rhs)
        .map(|p| {
            let (i, j) = (p / rhs, p % rhs);
            (0..n).map(|k| a[i * n + k] * x[k * rhs + j]).sum()
        })
        .collect();
    let b_view = MatrixRef::new(&b, n, rhs).unwrap();
    let vendor_b = column_major(&b, n, rhs);
    let initial = x
        .iter()
        .map(|value| (value * 256.).round() / 256.)
        .collect();
    let expected = x.into_iter().map(Value::complex).collect::<Vec<_>>();
    let state = (Buffers::new(initial, n, rhs), vec![0.; rhs], vec![0.; rhs]);
    measure(
        runner,
        case,
        state,
        |mode, (solution, _, _)| solution.reset(mode),
        |mode, (solution, ferr, berr)| {
            let x = &mut solution.work;
            if mode == Backend::OpenBlas {
                info(unsafe {
                    vendor(
                        COL,
                        NORMAL,
                        ni,
                        ri,
                        vendor_a.as_ptr(),
                        ni,
                        vendor_lu.as_ptr(),
                        ni,
                        vendor_pivots.as_ptr(),
                        vendor_b.as_ptr(),
                        ni,
                        x.as_mut_ptr(),
                        ni,
                        ferr.as_mut_ptr(),
                        berr.as_mut_ptr(),
                    )
                })
            } else {
                Ok(lapack::gerfs(
                    Transpose::None,
                    a_view,
                    lu_view,
                    &pivots,
                    b_view,
                    matrix(x, n, rhs),
                    ferr,
                    berr,
                )?)
            }
        },
        |mode, (solution, _, _)| {
            (0..n * rhs)
                .map(|p| {
                    let index = if mode == Backend::OpenBlas {
                        (p % rhs) * n + p / rhs
                    } else {
                        p
                    };
                    solution.work[index].complex()
                })
                .collect()
        },
        Some(&expected),
        Comparison::Ordered,
        1e-9,
    );
}
