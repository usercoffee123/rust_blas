use super::{intel, lapack_fixture, Data, Options};
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::{
    cholesky::llt::factor as llt, householder, lu::partial_pivoting::factor as lu,
    qr::no_pivoting::factor as qr,
};
use faer::{Conj, Mat, MatMut, MatRef, Par};
use intel::Routine::{Geqrf, Getrf, Potrf};
use std::hint::black_box;
use std::io::Write;
use std::time::{Duration, Instant};

pub(super) fn inventory(all_sizes: bool) -> Vec<intel::Case> {
    intel::inventory(all_sizes)
        .into_iter()
        .filter(|case| !case.routine.is_gemm())
        .collect()
}

fn row_major(data: &mut [f64], n: usize, stride: usize) -> MatMut<'_, f64> {
    MatMut::from_column_major_slice_with_stride_mut(data, n, n, stride).transpose_mut()
}

pub(super) fn run(
    case: &intel::Case,
    options: &Options,
    samples: &mut impl Write,
) -> Result<Vec<f64>, String> {
    let n = case.n;
    let stride = case.leading_dimension;
    let mut data = Data::new(options.seed, &lapack_fixture::key(case));
    let input = lapack_fixture::fixture(case, &mut data);
    let mut work = input.clone();
    let is_lu = case.routine == Getrf;
    let is_qr = case.routine == Geqrf;
    let par = if options.workers == 1 {
        Par::Seq
    } else {
        Par::rayon(options.workers)
    };
    let block = if is_qr {
        qr::recommended_block_size::<f64>(n, n)
    } else {
        0
    };
    let mut transform = Mat::<f64>::zeros(block, if is_qr { n } else { 0 });
    let mut permutation = vec![0; if is_lu { n } else { 0 }];
    let mut inverse = permutation.clone();
    let mut scratch = MemBuffer::new(match case.routine {
        Getrf => lu::lu_in_place_scratch::<usize, f64>(n, n, par, Default::default()),
        Potrf => llt::cholesky_in_place_scratch::<f64>(n, par, Default::default()),
        Geqrf => StackReq::any_of(&[
            qr::qr_in_place_scratch::<f64>(n, n, block, par, Default::default()),
            householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(
                n, block, 1,
            ),
        ]),
        _ => unreachable!("only factorizations enter this worker"),
    });
    let factor = |data: &mut [f64],
                  permutation: &mut [usize],
                  inverse: &mut [usize],
                  reflectors: &mut Mat<f64>,
                  scratch: &mut MemBuffer| {
        let view = row_major(data, n, stride);
        let stack = MemStack::new(scratch);
        match case.routine {
            Getrf => {
                black_box(lu::lu_in_place(
                    view,
                    permutation,
                    inverse,
                    par,
                    stack,
                    Default::default(),
                ));
            }
            Potrf => {
                llt::cholesky_in_place(view, Default::default(), par, stack, Default::default())
                    .map_err(|error| error.to_string())?;
            }
            Geqrf => {
                black_box(qr::qr_in_place(
                    view,
                    reflectors.as_mut(),
                    par,
                    stack,
                    Default::default(),
                ));
            }
            _ => unreachable!(),
        }
        Ok::<(), String>(())
    };
    factor(
        &mut work,
        &mut permutation,
        &mut inverse,
        &mut transform,
        &mut scratch,
    )?;
    if is_lu
        && permutation
            .iter()
            .enumerate()
            .any(|(i, &p)| p >= n || inverse[p] != i)
    {
        return Err("invalid LU permutation".into());
    }
    let entry = |i: usize, j: usize| work[i * stride + j];
    for _ in 0..3 {
        let probe: Vec<_> = (0..n).map(|_| data.next()).collect();
        let mut actual = Vec::with_capacity(n);
        for i in 0..n {
            let value = (i..n)
                .map(|j| {
                    let upper = if is_lu || is_qr {
                        entry(i, j)
                    } else {
                        entry(j, i)
                    };
                    upper * probe[j]
                })
                .sum::<f64>();
            actual.push(value);
        }
        if is_qr {
            householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
                MatRef::from_row_major_slice_with_stride(&work, n, n, stride).as_dyn_stride(),
                transform.as_ref().as_dyn_stride(),
                Conj::No,
                MatMut::from_column_major_slice_mut(&mut actual, n, 1).as_dyn_stride_mut(),
                par,
                MemStack::new(&mut scratch),
            );
        } else {
            for i in (0..n).rev() {
                let lower = (0..i).map(|j| entry(i, j) * actual[j]).sum::<f64>();
                let diagonal = if is_lu { 1. } else { entry(i, i) };
                actual[i] = lower + diagonal * actual[i];
            }
        }
        for (i, &got) in actual.iter().enumerate() {
            let original_row = if is_lu { permutation[i] } else { i };
            let row = &input[original_row * stride..][..n];
            let want = row.iter().zip(&probe).map(|(x, y)| x * y).sum::<f64>();
            let bound =
                32. * f64::EPSILON * n as f64 * (1. + row.iter().map(|x| x.abs()).sum::<f64>());
            if !got.is_finite() || (got - want).abs() > bound {
                return Err(format!(
                    "factor reconstruction row {i}: got {got:e}, expected {want:e}"
                ));
            }
        }
    }
    if work
        .chunks_exact(stride)
        .zip(input.chunks_exact(stride))
        .any(|(a, b)| a[n..] != b[n..])
    {
        return Err("factorization modified row padding".into());
    }
    if options.validate_only {
        return Ok(Vec::new());
    }
    let mut times = Vec::new();
    for round in 1..=options.rounds {
        let wall = Instant::now();
        let mut elapsed = Duration::ZERO;
        let mut calls = 0;
        while elapsed < options.sample {
            work.copy_from_slice(&input);
            let start = Instant::now();
            factor(
                black_box(&mut work),
                &mut permutation,
                &mut inverse,
                &mut transform,
                &mut scratch,
            )?;
            elapsed += start.elapsed();
            calls += 1;
        }
        let seconds = elapsed.as_secs_f64();
        let ns = seconds * 1e9 / f64::from(calls);
        let wall = wall.elapsed().as_secs_f64();
        writeln!(
            samples,
            "{},{round},faer,faer,{calls},{seconds},{ns},0,{wall}",
            case.id
        )
        .expect("write raw sample");
        times.push(ns);
    }
    Ok(times)
}
