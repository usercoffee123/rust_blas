use super::*;
use crate::ffi;
use blas_rust::{lapack, Transpose, Triangle};
use std::ffi::c_char;

const NO_TRANSPOSE: c_char = b'N' as c_char;
const LOWER: c_char = b'L' as c_char;

fn rhs_from_solution(a: &[f64], x: &[f64], m: usize, n: usize, rhs: usize) -> Vec<f64> {
    let mut b = vec![0.; m * rhs];
    unsafe {
        ffi::cblas_dgemm(
            ffi::ROW_MAJOR,
            ffi::NO_TRANS,
            ffi::NO_TRANS,
            m as i32,
            rhs as i32,
            n as i32,
            1.,
            a.as_ptr(),
            n as i32,
            x.as_ptr(),
            rhs as i32,
            0.,
            b.as_mut_ptr(),
            rhs as i32,
        );
    }
    b
}

pub(super) fn repeated_solve(
    runner: &mut Runner,
    case: &Case,
    lib: &Lapacke,
    mut data: Data,
    order: usize,
    rhs: usize,
    reuse: usize,
    positive_definite: bool,
) {
    let mut a: Vec<_> = (0..order * order)
        .map(|_| data.next() / order as f64)
        .collect();
    if positive_definite {
        for i in 0..order {
            for j in 0..i {
                a[i * order + j] = a[j * order + i];
            }
        }
    }
    for i in 0..order {
        a[i * order + i] = 2. + data.next().abs();
    }
    if !positive_definite {
        // A row permutation preserves conditioning and forces genuine pivoting.
        a.rotate_left(order * 3);
    }
    let expected: Vec<_> = (0..reuse * order * rhs).map(|_| data.next()).collect();
    let right_hand_sides: Vec<_> = expected
        .chunks_exact(order * rhs)
        .flat_map(|x| rhs_from_solution(&a, x, order, order, rhs))
        .collect();
    let n = order as i32;
    let nrhs = rhs as i32;
    if positive_definite {
        let potrf = lib.dpotrf();
        let potrs = lib.dpotrs();
        measure(
            runner,
            case,
            0.,
            "",
            |_, mode| {
                if mode == Backend::OpenBlas {
                    let mut factors = transpose(&a, order, order);
                    check_info(unsafe { potrf(COLUMN_MAJOR, LOWER, n, factors.as_mut_ptr(), n) })?;
                    let result = solve_col_major(&right_hand_sides, order, rhs, |x| {
                        check_info(unsafe {
                            potrs(
                                COLUMN_MAJOR,
                                LOWER,
                                n,
                                nrhs,
                                factors.as_ptr(),
                                n,
                                x.as_mut_ptr(),
                                n,
                            )
                        })
                    })?;
                    Ok((result, Route::Lapacke))
                } else {
                    let mut factors = a.clone();
                    let (result, sme) =
                        lapack::benchmark::with_qr_backend(mode == Backend::Portable, || {
                            lapack::potrf(Triangle::Lower, mat_mut(&mut factors, order, order))
                        });
                    result.map_err(|e| e.to_string())?;
                    let mut result = right_hand_sides.clone();
                    for x in result.chunks_exact_mut(order * rhs) {
                        lapack::potrs(
                            Triangle::Lower,
                            mat(&factors, order, order),
                            mat_mut(x, order, rhs),
                        )
                        .map_err(|e| e.to_string())?;
                    }
                    Ok((
                        result,
                        if sme {
                            Route::LapackSme
                        } else {
                            Route::Portable
                        },
                    ))
                }
            },
            |result| compare_values(result, &expected, 2e-10),
        );
    } else {
        let getrf = lib.dgetrf();
        let getrs = lib.dgetrs();
        measure(
            runner,
            case,
            0.,
            "",
            |_, mode| {
                if mode == Backend::OpenBlas {
                    let mut factors = transpose(&a, order, order);
                    let mut pivots = vec![0; order];
                    check_info(unsafe {
                        getrf(
                            COLUMN_MAJOR,
                            n,
                            n,
                            factors.as_mut_ptr(),
                            n,
                            pivots.as_mut_ptr(),
                        )
                    })?;
                    let result = solve_col_major(&right_hand_sides, order, rhs, |x| {
                        check_info(unsafe {
                            getrs(
                                COLUMN_MAJOR,
                                NO_TRANSPOSE,
                                n,
                                nrhs,
                                factors.as_ptr(),
                                n,
                                pivots.as_ptr(),
                                x.as_mut_ptr(),
                                n,
                            )
                        })
                    })?;
                    Ok((result, Route::Lapacke))
                } else {
                    let mut factors = a.clone();
                    let mut pivots = vec![0; order];
                    let (result, sme) =
                        lapack::benchmark::with_qr_backend(mode == Backend::Portable, || {
                            lapack::getrf(mat_mut(&mut factors, order, order), &mut pivots)
                        });
                    result.map_err(|e| e.to_string())?;
                    let mut result = right_hand_sides.clone();
                    for x in result.chunks_exact_mut(order * rhs) {
                        lapack::getrs(
                            Transpose::None,
                            mat(&factors, order, order),
                            &pivots,
                            mat_mut(x, order, rhs),
                        )
                        .map_err(|e| e.to_string())?;
                    }
                    Ok((
                        result,
                        if sme {
                            Route::LapackSme
                        } else {
                            Route::Portable
                        },
                    ))
                }
            },
            |result| compare_values(result, &expected, 2e-10),
        );
    }
}

fn solve_col_major(
    right_hand_sides: &[f64],
    order: usize,
    rhs: usize,
    mut solve: impl FnMut(&mut [f64]) -> Result<(), String>,
) -> Result<Vec<f64>, String> {
    let group = order * rhs;
    let mut output = vec![0.; right_hand_sides.len()];
    let mut column_major = vec![0.; group];
    for (b, x) in right_hand_sides
        .chunks_exact(group)
        .zip(output.chunks_exact_mut(group))
    {
        transpose_into(b, order, rhs, &mut column_major);
        solve(&mut column_major)?;
        transpose_into(&column_major, rhs, order, x);
    }
    Ok(output)
}

pub(super) fn regression(
    runner: &mut Runner,
    case: &Case,
    lib: &Lapacke,
    mut data: Data,
    m: usize,
    n: usize,
    rhs: usize,
    rank_deficient: bool,
) {
    let mut a = Vec::with_capacity(m * n);
    for _ in 0..m / 2 {
        let mut row: Vec<_> = (0..n).map(|_| data.next()).collect();
        if rank_deficient {
            row[n - 1] = row[0];
        }
        a.extend(&row);
        a.extend(&row);
    }
    let mut expected: Vec<_> = (0..n * rhs).map(|_| data.next()).collect();
    if rank_deficient {
        // The equal coefficients make X orthogonal to the null direction.
        expected.copy_within(..rhs, (n - 1) * rhs);
    }
    let mut b = rhs_from_solution(&a, &expected, m, n, rhs);
    for pair in b.chunks_exact_mut(2 * rhs) {
        for j in 0..rhs {
            // Opposite noise on equal rows yields a nonzero orthogonal residual.
            let noise = 0.03125 * data.next();
            pair[j] += noise;
            pair[rhs + j] -= noise;
        }
    }
    fit(
        runner,
        case,
        lib,
        m,
        n,
        rhs,
        rank_deficient,
        &a,
        &b,
        &expected,
        2e-9,
    );
}

#[derive(Clone, Copy)]
pub(super) enum Anchor {
    Longley,
    Wampler1,
}

pub(super) fn regression_anchor(runner: &mut Runner, case: &Case, lib: &Lapacke, anchor: Anchor) {
    match anchor {
        Anchor::Longley => {
            // NIST StRD Longley: https://www.itl.nist.gov/div898/strd/lls/data/Longley.shtml
            let rows = [
                [60323., 83.0, 234289., 2356., 1590., 107608., 1947.],
                [61122., 88.5, 259426., 2325., 1456., 108632., 1948.],
                [60171., 88.2, 258054., 3682., 1616., 109773., 1949.],
                [61187., 89.5, 284599., 3351., 1650., 110929., 1950.],
                [63221., 96.2, 328975., 2099., 3099., 112075., 1951.],
                [63639., 98.1, 346999., 1932., 3594., 113270., 1952.],
                [64989., 99.0, 365385., 1870., 3547., 115094., 1953.],
                [63761., 100.0, 363112., 3578., 3350., 116219., 1954.],
                [66019., 101.2, 397469., 2904., 3048., 117388., 1955.],
                [67857., 104.6, 419180., 2822., 2857., 118734., 1956.],
                [68169., 108.4, 442769., 2936., 2798., 120445., 1957.],
                [66513., 110.8, 444546., 4681., 2637., 121950., 1958.],
                [68655., 112.6, 482704., 3813., 2552., 123366., 1959.],
                [69564., 114.2, 502601., 3931., 2514., 125368., 1960.],
                [69331., 115.7, 518173., 4806., 2572., 127852., 1961.],
                [70551., 116.9, 554894., 4007., 2827., 130081., 1962.],
            ];
            let a: Vec<_> = rows
                .iter()
                .flat_map(|row| std::iter::once(1.).chain(row[1..].iter().copied()))
                .collect();
            let b: Vec<_> = rows.iter().map(|row| row[0]).collect();
            let expected = [
                -3_482_258.634_595_82,
                15.061_872_271_373_3,
                -0.035_819_179_292_591,
                -2.020_229_803_816_83,
                -1.033_226_867_173_59,
                -0.051_104_105_653_580_7,
                1829.151_464_613_55,
            ];
            fit(runner, case, lib, 16, 7, 1, false, &a, &b, &expected, 5e-8);
        }
        Anchor::Wampler1 => {
            // NIST StRD Wampler1: https://www.itl.nist.gov/div898/strd/lls/data/Wampler1.shtml
            let a: Vec<_> = (0..=20)
                .flat_map(|x| (0..6).map(move |power| f64::from(x).powi(power)))
                .collect();
            let b: Vec<_> = a.chunks_exact(6).map(|row| row.iter().sum()).collect();
            fit(runner, case, lib, 21, 6, 1, false, &a, &b, &[1.; 6], 5e-8);
        }
    }
}

fn fit(
    runner: &mut Runner,
    case: &Case,
    lib: &Lapacke,
    m: usize,
    n: usize,
    rhs: usize,
    rank_deficient: bool,
    a: &[f64],
    b: &[f64],
    expected: &[f64],
    tolerance: f64,
) {
    let gels = lapacke_fn!(
        lib,
        c"LAPACKE_dgels",
        i32,
        c_char,
        i32,
        i32,
        i32,
        *mut f64,
        i32,
        *mut f64,
        i32
    );
    let gelsy = lapacke_fn!(
        lib,
        c"LAPACKE_dgelsy",
        i32,
        i32,
        i32,
        i32,
        *mut f64,
        i32,
        *mut f64,
        i32,
        *mut i32,
        f64,
        *mut i32
    );
    let (mi, ni, ri) = (m as i32, n as i32, rhs as i32);
    let rcond = 1e-10;
    measure(
        runner,
        case,
        0.,
        "",
        |_, mode| {
            if mode == Backend::OpenBlas {
                let mut a = transpose(a, m, n);
                let mut b = transpose(b, m, rhs);
                if rank_deficient {
                    let mut pivots = vec![0; n];
                    let mut rank = 0;
                    check_info(unsafe {
                        gelsy(
                            COLUMN_MAJOR,
                            mi,
                            ni,
                            ri,
                            a.as_mut_ptr(),
                            mi,
                            b.as_mut_ptr(),
                            mi,
                            pivots.as_mut_ptr(),
                            rcond,
                            &mut rank,
                        )
                    })?;
                    check_rank(rank as usize, n - 1)?;
                } else {
                    check_info(unsafe {
                        gels(
                            COLUMN_MAJOR,
                            NO_TRANSPOSE,
                            mi,
                            ni,
                            ri,
                            a.as_mut_ptr(),
                            mi,
                            b.as_mut_ptr(),
                            mi,
                        )
                    })?;
                }
                let result = (0..n * rhs).map(|p| b[(p % rhs) * m + p / rhs]).collect();
                Ok((result, Route::Lapacke))
            } else {
                let mut a = a.to_vec();
                let mut b = b.to_vec();
                let av = mat_mut(&mut a, m, n);
                let bv = mat_mut(&mut b, m, rhs);
                let (result, sme) = lapack::benchmark::with_qr_backend(
                    mode == Backend::Portable,
                    || -> Result<(), String> {
                        if rank_deficient {
                            let mut pivots = vec![0; n];
                            let rank = lapack::gelsy(av, bv, &mut pivots, rcond)
                                .map_err(|e| e.to_string())?;
                            check_rank(rank, n - 1)
                        } else {
                            lapack::gels(Transpose::None, av, bv).map_err(|e| e.to_string())
                        }
                    },
                );
                result?;
                b.truncate(n * rhs);
                Ok((
                    b,
                    if sme {
                        Route::LapackSme
                    } else {
                        Route::Portable
                    },
                ))
            }
        },
        |result| compare_values(result, expected, tolerance),
    );
}

fn check_rank(actual: usize, expected: usize) -> Result<(), String> {
    if actual == expected {
        Ok(())
    } else {
        Err(format!("rank {actual}, expected {expected}"))
    }
}
