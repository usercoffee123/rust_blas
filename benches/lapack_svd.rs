//! Small and mid-size real/complex SVD and singular least-squares timings.

use blas_rust::{
    lapack::{gelss, gesvd, LapackReal, SvdScalar},
    Complex32, Complex64, MatrixMut, MatrixRef,
};
use std::{hint::black_box, time::Instant};

#[cfg(feature = "reference-lapack")]
#[path = "../tests/support/reference_svd.rs"]
mod reference;

#[cfg(feature = "reference-lapack")]
trait BenchScalar: SvdScalar + reference::ReferenceSvd {}
#[cfg(feature = "reference-lapack")]
impl<T: SvdScalar + reference::ReferenceSvd> BenchScalar for T {}
#[cfg(not(feature = "reference-lapack"))]
trait BenchScalar: SvdScalar {}
#[cfg(not(feature = "reference-lapack"))]
impl<T: SvdScalar> BenchScalar for T {}

#[derive(Clone, Copy)]
enum Job {
    Values,
    Thin,
    Solve,
}

fn median(mut samples: [f64; 5]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[2]
}

#[cfg(feature = "reference-lapack")]
fn column_major<T: Copy>(a: &[T], rows: usize, cols: usize) -> Vec<T> {
    (0..rows * cols)
        .map(|p| a[(p % rows) * cols + p / rows])
        .collect()
}

fn benchmark<T: BenchScalar>(
    (m, n): (usize, usize),
    job: Job,
    label: &str,
    make: fn(f64, f64) -> T,
) {
    let k = m.min(n);
    let nrhs = if matches!(job, Job::Solve) { 4 } else { 0 };
    let order = m.max(n);
    let expected_rank = k / 2;
    let a: Vec<T> = (0..m * n)
        .map(|p| {
            let (i, j) = (p / n, p % n);
            let j = if nrhs > 0 { j % expected_rank } else { j };
            let re = (((i * 17 + j * 13 + i * j * 3) % 37) as f64 - 18.) / 31.;
            let im = (((i * 23 + j * 19) % 29) as f64 - 14.) / 47.;
            make(re + if i == j { 5. } else { 0. }, im)
        })
        .collect();
    let b_seed: Vec<T> = (0..order * nrhs)
        .map(|i| make((i % 19) as f64 / 19., -(i as f64 % 13.) / 13.))
        .collect();
    let mut u = vec![T::zero(); m * k];
    let mut vh = vec![T::zero(); k * n];
    let mut b = b_seed.clone();
    let mut s = vec![T::Real::from_f64(0.); k];
    let mut rust_times = [0.; 5];
    let epsilon: f64 = T::Real::epsilon().into();
    let rcond = T::Real::from_f64(epsilon * 100.);
    let input = MatrixRef::new(&a, m, n).unwrap();

    #[cfg(feature = "reference-lapack")]
    let inputs = (column_major(&a, m, n), column_major(&b_seed, order, nrhs));
    #[cfg(feature = "reference-lapack")]
    let mut oracle_times = [0.; 5];

    for sample in 0..5 {
        b.copy_from_slice(&b_seed);
        let start = Instant::now();
        match job {
            Job::Values => gesvd(input, &mut s, None, None).unwrap(),
            Job::Thin => gesvd(
                input,
                &mut s,
                Some(MatrixMut::new(&mut u, m, k).unwrap()),
                Some(MatrixMut::new(&mut vh, k, n).unwrap()),
            )
            .unwrap(),
            Job::Solve => {
                let rank = gelss(
                    input,
                    MatrixMut::new(&mut b, order, nrhs).unwrap(),
                    &mut s,
                    rcond,
                )
                .unwrap();
                assert_eq!(rank, expected_rank);
            }
        }
        rust_times[sample] = start.elapsed().as_secs_f64() * 1e6;
        black_box((&s, &u, &vh, &b));
        #[cfg(feature = "reference-lapack")]
        {
            use reference::{Buffers, SvdTask};
            let (mut a, mut b_ref) = inputs.clone();
            let mut s_ref = s.clone();
            let mut u_ref = u.clone();
            let mut vh_ref = vh.clone();
            let mut work = vec![T::zero(); 128 * order + 8192];
            let mut rwork = vec![T::Real::from_f64(0.); 5 * k];
            let task = match job {
                Job::Values => SvdTask::Values,
                Job::Thin => SvdTask::Thin,
                Job::Solve => SvdTask::LeastSquares { nrhs, rcond },
            };
            let data = Buffers {
                a: &mut a,
                s: &mut s_ref,
                u: &mut u_ref,
                vh: &mut vh_ref,
                b: &mut b_ref,
                work: &mut work,
                rwork: &mut rwork,
            };
            let start = Instant::now();
            let (status, rank) = T::reference_svd(task, m, n, data);
            oracle_times[sample] = start.elapsed().as_secs_f64() * 1e6;
            assert_eq!(status, 0);
            if nrhs != 0 {
                assert_eq!(rank, expected_rank);
                for i in 0..n {
                    for j in 0..nrhs {
                        let expected = b_ref[i + j * order];
                        assert!(
                            (b[i * nrhs + j] - expected).euclidean_magnitude()
                                < 1000. * epsilon * (1. + expected.euclidean_magnitude())
                        );
                    }
                }
            }
            for (&got, &expected) in s.iter().zip(&s_ref) {
                let (got, expected): (f64, f64) = (got.into(), expected.into());
                assert!((got - expected).abs() < 1000. * epsilon * (1. + expected));
            }
        }
    }
    let name = match job {
        Job::Values => "gesvd-values",
        Job::Thin => "gesvd-thin",
        Job::Solve => "gelss",
    };
    print!("{name},{label},{m},{n},{nrhs},{:.3}", median(rust_times));
    #[cfg(feature = "reference-lapack")]
    print!(",{:.3}", median(oracle_times));
    println!();
}

fn main() {
    let mut quick = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--bench" => {}
            "--quick" => quick = true,
            _ => panic!("unrecognized argument {arg}"),
        }
    }
    print!("routine,precision,m,n,nrhs,rust_us");
    #[cfg(feature = "reference-lapack")]
    print!(",reference_us");
    println!();
    let shapes: &[_] = if quick {
        &[(12, 8), (8, 12)]
    } else {
        &[(32, 16), (16, 32), (64, 48), (96, 96)]
    };
    for &shape in shapes {
        for job in [Job::Values, Job::Thin, Job::Solve] {
            benchmark(shape, job, "f32", |re, _| re as f32);
            benchmark(shape, job, "f64", |re, _| re);
            benchmark(shape, job, "c32", |re, im| {
                Complex32::new(re as f32, im as f32)
            });
            benchmark(shape, job, "c64", Complex64::new);
        }
    }
}
