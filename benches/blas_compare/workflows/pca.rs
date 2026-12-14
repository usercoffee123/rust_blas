use super::*;
use crate::ffi;
use blas_rust::{lapack, Transpose, Triangle};
use std::ffi::c_char;

const COMPONENTS: usize = 8;

struct Fit {
    eigenvalues: Vec<f64>,
    components: Vec<f64>,
}

fn amplitude(index: usize, cols: usize) -> f64 {
    1. - 0.625 * index as f64 / (cols - 1) as f64
}

fn fixture(rows: usize, cols: usize) -> Vec<f64> {
    // Distinct sine modes are orthogonal on this grid. Mix the columns
    // with a normalized Hadamard transform to make a dense covariance
    // matrix with known eigenvalues and principal directions.
    let mut input = vec![0.; rows * cols];
    let normalizer = (cols as f64).sqrt().recip();
    for (i, row) in input.chunks_exact_mut(cols).enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            let angle = std::f64::consts::TAU * (i + 1) as f64 * (j + 1) as f64 / rows as f64;
            *value = amplitude(j, cols) * angle.sin();
        }
        for step in (0..cols.ilog2()).map(|i| 1 << i) {
            for block in row.chunks_exact_mut(step * 2) {
                let (a, b) = block.split_at_mut(step);
                for (a, b) in a.iter_mut().zip(b) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
        }
        for (j, value) in row.iter_mut().enumerate() {
            *value = normalizer * *value + (j % 7) as f64 / 8.;
        }
    }
    input
}

fn center(input: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut means = vec![0.; cols];
    for row in input.chunks_exact(cols) {
        for (mean, x) in means.iter_mut().zip(row) {
            *mean += x;
        }
    }
    for mean in &mut means {
        *mean /= rows as f64;
    }
    let mut centered = input.to_vec();
    for row in centered.chunks_exact_mut(cols) {
        for (value, mean) in row.iter_mut().zip(&means) {
            *value -= mean;
        }
    }
    centered
}

fn verify(result: &Fit, rows: usize, cols: usize) -> Result<(), String> {
    let scale = rows as f64 / (2. * (rows - 1) as f64);
    let expected: Vec<_> = (0..COMPONENTS)
        .map(|i| scale * amplitude(i, cols).powi(2))
        .collect();
    compare_values(&result.eigenvalues, &expected, 2e-9)?;
    let normalizer = (cols as f64).sqrt().recip();
    for (column, component) in result.components.chunks_exact(cols).enumerate() {
        let norm: f64 = component.iter().map(|x| x * x).sum();
        let alignment = normalizer
            * component
                .iter()
                .enumerate()
                .map(|(row, &x)| {
                    if (row & column).count_ones() % 2 == 0 {
                        x
                    } else {
                        -x
                    }
                })
                .sum::<f64>();
        if !norm.is_finite() || (norm - 1.).abs() > 1e-8 || (alignment.abs() - 1.).abs() > 1e-8 {
            return Err(format!(
                "component {column} has squared norm {norm:e} and signed alignment {alignment:e}"
            ));
        }
    }
    Ok(())
}

pub(super) fn run(
    runner: &mut Runner,
    case: &Case,
    lib: &Lapacke,
    rows: usize,
    cols: usize,
    use_svd: bool,
) {
    let input = fixture(rows, cols);
    if use_svd {
        fit_svd(runner, case, lib, &input, rows, cols);
    } else {
        fit_covariance(runner, case, lib, &input, rows, cols);
    }
}

fn fit_covariance(
    runner: &mut Runner,
    case: &Case,
    lib: &Lapacke,
    input: &[f64],
    rows: usize,
    cols: usize,
) {
    let dsyev = lapacke_fn!(
        lib,
        c"LAPACKE_dsyev",
        i32,
        c_char,
        c_char,
        i32,
        *mut f64,
        i32,
        *mut f64
    );
    measure(
        runner,
        case,
        0.,
        "",
        |ctx, mode| {
            let centered = center(input, rows, cols);
            let mut covariance = vec![0.; cols * cols];
            let mut eigenvalues = vec![0.; cols];
            let scale = ((rows - 1) as f64).recip();
            let route = if mode == Backend::OpenBlas {
                let a = transpose(&centered, rows, cols);
                unsafe {
                    ffi::cblas_dsyrk(
                        COLUMN_MAJOR,
                        ffi::LOWER,
                        ffi::TRANS,
                        cols as i32,
                        rows as i32,
                        scale,
                        a.as_ptr(),
                        rows as i32,
                        0.,
                        covariance.as_mut_ptr(),
                        cols as i32,
                    );
                    check_info(dsyev(
                        COLUMN_MAJOR,
                        b'V' as c_char,
                        b'L' as c_char,
                        cols as i32,
                        covariance.as_mut_ptr(),
                        cols as i32,
                        eigenvalues.as_mut_ptr(),
                    ))?;
                }
                Route::Lapacke
            } else {
                let workspace = if mode == Backend::Portable {
                    &mut ctx.portable
                } else {
                    &mut ctx.native
                };
                let sme = workspace
                    .syrk(
                        scale,
                        mat(&centered, rows, cols),
                        Transpose::Transpose,
                        Triangle::Lower,
                        0.,
                        mat_mut(&mut covariance, cols, cols),
                    )
                    .map_err(|e| e.to_string())?;
                lapack::syev(
                    Triangle::Lower,
                    lapack::Eigenvectors::Compute,
                    mat_mut(&mut covariance, cols, cols),
                    &mut eigenvalues,
                )
                .map_err(|e| e.to_string())?;
                if sme {
                    Route::LapackSme
                } else {
                    Route::Portable
                }
            };
            let eigenvalues = eigenvalues.into_iter().rev().take(COMPONENTS).collect();
            let components = (0..COMPONENTS * cols)
                .map(|p| {
                    let column = cols - 1 - p / cols;
                    let row = p % cols;
                    if mode == Backend::OpenBlas {
                        covariance[column * cols + row]
                    } else {
                        covariance[row * cols + column]
                    }
                })
                .collect();
            Ok((
                Fit {
                    eigenvalues,
                    components,
                },
                route,
            ))
        },
        |result| verify(result, rows, cols),
    );
}

fn fit_svd(
    runner: &mut Runner,
    case: &Case,
    lib: &Lapacke,
    input: &[f64],
    rows: usize,
    cols: usize,
) {
    let dgesvd = lapacke_fn!(
        lib,
        c"LAPACKE_dgesvd",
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
        *mut f64
    );
    measure(
        runner,
        case,
        0.,
        "",
        |_, mode| {
            let centered = center(input, rows, cols);
            let mut singular = vec![0.; cols];
            let mut u = vec![0.; rows * cols];
            let mut vt = vec![0.; cols * cols];
            let route = if mode == Backend::OpenBlas {
                let mut a = transpose(&centered, rows, cols);
                let mut superb = vec![0.; cols - 1];
                let job = b'S' as c_char;
                check_info(unsafe {
                    dgesvd(
                        COLUMN_MAJOR,
                        job,
                        job,
                        rows as i32,
                        cols as i32,
                        a.as_mut_ptr(),
                        rows as i32,
                        singular.as_mut_ptr(),
                        u.as_mut_ptr(),
                        rows as i32,
                        vt.as_mut_ptr(),
                        cols as i32,
                        superb.as_mut_ptr(),
                    )
                })?;
                Route::Lapacke
            } else {
                let (result, sme) =
                    lapack::benchmark::with_qr_backend(mode == Backend::Portable, || {
                        lapack::gesvd(
                            mat(&centered, rows, cols),
                            &mut singular,
                            Some(mat_mut(&mut u, rows, cols)),
                            Some(mat_mut(&mut vt, cols, cols)),
                        )
                    });
                result.map_err(|e| e.to_string())?;
                if sme {
                    Route::LapackSme
                } else {
                    Route::Portable
                }
            };
            let eigenvalues = singular
                .into_iter()
                .take(COMPONENTS)
                .map(|s| s * s / (rows - 1) as f64)
                .collect();
            let components = (0..COMPONENTS * cols)
                .map(|p| {
                    if mode == Backend::OpenBlas {
                        vt[(p % cols) * cols + p / cols]
                    } else {
                        vt[p]
                    }
                })
                .collect();
            Ok((
                Fit {
                    eigenvalues,
                    components,
                },
                route,
            ))
        },
        |result| verify(result, rows, cols),
    );
}
