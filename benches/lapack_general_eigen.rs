//! End-to-end timings for general and generalized eigenvalue routines.

use blas_rust::{
    lapack::{gees, geev, gges, ggev, GeneralEigenScalar, GeneralEigenvectors},
    Complex32, Complex64, MatrixRef, MatrixScalar,
};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

#[cfg(feature = "reference-lapack")]
#[path = "../tests/support/reference_general_eigen.rs"]
mod reference;

fn timed(run: impl FnOnce()) -> Duration {
    let start = Instant::now();
    run();
    start.elapsed()
}

fn median(mut run: impl FnMut() -> Duration) -> f64 {
    run();
    let mut times = [0.; 5];
    for time in &mut times {
        let mut elapsed = Duration::ZERO;
        let mut calls = 0;
        while elapsed < Duration::from_millis(8) {
            elapsed += run();
            calls += 1;
        }
        *time = elapsed.as_secs_f64() * 1e6 / f64::from(calls);
    }
    times.sort_by(f64::total_cmp);
    times[2]
}

fn native_median(mut run: impl FnMut()) -> f64 {
    median(|| timed(&mut run))
}

fn run<T: GeneralEigenScalar>(n: usize, precision: &str, scalar: impl Fn(f64, f64) -> T) {
    let entries = |seed: usize, diagonal: f64| {
        (0..n * n)
            .map(|p| {
                let (i, j) = (p / n, p % n);
                let x = (13 * i + 17 * j + 7 * i * j + seed) % 53;
                let y = (19 * i + 29 * j + 7 * i * j + 3 * seed) % 41;
                let re = (x as f64 / 53. - 0.5) / (n as f64).sqrt();
                let im = (y as f64 / 41. - 0.5) / (n as f64).sqrt();
                scalar(re + if i == j { diagonal } else { 0. }, im)
            })
            .collect::<Vec<T>>()
    };
    let a = entries(5, 1.5);
    let b = entries(11, 2.5);
    let mut singular_b = b.clone();
    for j in 0..n {
        singular_b[(n - 1) * n + j] = scalar(0., 0.);
        singular_b[j * n + n - 1] = scalar(0., 0.);
    }
    let a = MatrixRef::new(&a, n, n).unwrap();
    let b = MatrixRef::new(&b, n, n).unwrap();
    let singular_b = MatrixRef::new(&singular_b, n, n).unwrap();
    let both = GeneralEigenvectors::Both;
    let values_only = GeneralEigenvectors::ValuesOnly;

    let checked = ggev(a, singular_b, values_only).unwrap();
    assert_eq!(
        checked
            .beta
            .iter()
            .filter(|&&beta| beta == T::Complex::zero())
            .count(),
        1
    );
    let timings = [
        (
            "gees",
            native_median(|| {
                black_box(gees(black_box(a)).unwrap());
            }),
        ),
        (
            "geev_values",
            native_median(|| {
                black_box(geev(black_box(a), values_only).unwrap());
            }),
        ),
        (
            "geev_both",
            native_median(|| {
                black_box(geev(black_box(a), both).unwrap());
            }),
        ),
        (
            "gges",
            native_median(|| {
                black_box(gges(black_box(a), black_box(b)).unwrap());
            }),
        ),
        (
            "ggev_both",
            native_median(|| {
                black_box(ggev(black_box(a), black_box(b), both).unwrap());
            }),
        ),
        (
            "ggev_singular_b",
            native_median(|| {
                black_box(ggev(black_box(a), black_box(singular_b), both).unwrap());
            }),
        ),
    ];
    let references = reference_timings(precision, a, b, singular_b);
    for ((routine, us), reference) in timings.into_iter().zip(references) {
        let reference = reference.map_or_else(String::new, |us| format!("{us:.4}"));
        println!("{routine},{precision},{n},{us:.4},{reference}");
    }
}

#[cfg(feature = "reference-lapack")]
fn reference_timings<T: GeneralEigenScalar>(
    precision: &str,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    singular_b: MatrixRef<'_, T>,
) -> [Option<f64>; 6] {
    if precision != "Complex64" {
        return [None; 6];
    }
    let n = a.rows();
    let column_major = |matrix: MatrixRef<'_, T>| {
        (0..n * n)
            .map(|p| matrix[(p % n, p / n)].to_eigen_work())
            .collect::<Vec<_>>()
    };
    let a = column_major(a);
    let b = column_major(b);
    let singular_b = column_major(singular_b);
    let mut state = reference::ReferenceSpectrum::new(n);
    let mut measure = |task, b| {
        Some(median(|| {
            state.reset(&a, b);
            let time = timed(|| state.run(task));
            black_box(state.spectrum());
            time
        }))
    };
    [
        measure(4, None),
        measure(0, None),
        measure(2, None),
        measure(5, Some(&b)),
        measure(3, Some(&b)),
        measure(3, Some(&singular_b)),
    ]
}

#[cfg(not(feature = "reference-lapack"))]
fn reference_timings<T>(
    _: &str,
    _: MatrixRef<'_, T>,
    _: MatrixRef<'_, T>,
    _: MatrixRef<'_, T>,
) -> [Option<f64>; 6] {
    [None; 6]
}

fn main() {
    let quick = std::env::args().any(|arg| arg == "--quick");
    let orders: &[usize] = if quick { &[8, 24] } else { &[16, 48, 96] };
    println!("routine,precision,order,rust_us,reference_us");
    for &n in orders {
        run(n, "f32", |re, _| re as f32);
        run(n, "f64", |re, _| re);
        run(n, "Complex32", |re, im| {
            Complex32::new(re as f32, im as f32)
        });
        run(n, "Complex64", Complex64::new);
    }
}
