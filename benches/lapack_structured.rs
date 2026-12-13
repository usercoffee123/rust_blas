//! Benchmarks for structured and expert LAPACK solves.

use std::hint::black_box;
use std::time::{Duration, Instant};

use blas_rust::{
    lapack::{
        gbsv, gbtrf, gbtrs, gecon, gerfs, getrf, gtsv, gttrf, gttrs, hesv, hetrf, hetrs, sysv,
        sytrf, sytrs, ConditionNorm, SymmetricPivot,
    },
    Complex64, MatrixMut, MatrixRef, Transpose, Triangle,
};

#[cfg(feature = "reference-lapack")]
#[path = "support/structured_reference.rs"]
mod reference;

macro_rules! reference_time {
    ($call:expr) => {{
        #[cfg(feature = "reference-lapack")]
        {
            Some($call)
        }
        #[cfg(not(feature = "reference-lapack"))]
        {
            None
        }
    }};
}

fn median<T: Clone>(seed: &T, run: impl Fn(&mut T)) -> f64 {
    let mut samples = [0.; 5];
    for sample in &mut samples {
        let mut count = 0.;
        let mut elapsed = Duration::ZERO;
        while elapsed < Duration::from_millis(8) {
            let mut data = seed.clone();
            let start = Instant::now();
            run(black_box(&mut data));
            elapsed += start.elapsed();
            black_box(data);
            count += 1.;
        }
        *sample = elapsed.as_secs_f64() * 1e6 / count;
    }
    samples.sort_by(f64::total_cmp);
    samples[2]
}

fn check(solution: &[f64], expected: &[f64]) {
    for (&actual, &wanted) in solution.iter().zip(expected) {
        assert!((actual - wanted).abs() <= 2e-10 * (1. + wanted.abs()));
    }
}

fn mat_vec(a: &[f64], x: &[f64], n: usize, nrhs: usize) -> Vec<f64> {
    (0..n * nrhs)
        .map(|p| {
            let (i, j) = (p / nrhs, p % nrhs);
            (0..n).map(|k| a[i * n + k] * x[k * nrhs + j]).sum()
        })
        .collect()
}

fn report(
    routine: &str,
    precision: &str,
    n: usize,
    nrhs: usize,
    rust: f64,
    reference: Option<f64>,
) {
    let reference = reference.map_or_else(String::new, |us| format!("{us:.4}"));
    println!("{routine},{precision},{n},{nrhs},{rust:.4},{reference}");
}

fn compare(n: usize, nrhs: usize) {
    let x: Vec<_> = (0..n * nrhs).map(|i| (i % 43) as f64 / 31. - 0.5).collect();

    let mut a = vec![0.; n * n];
    let d = vec![3.; n];
    let dl = vec![0.75; n - 1];
    let du = vec![-1.; n - 1];
    for i in 0..n {
        a[i * n + i] = d[i];
        if i + 1 < n {
            a[(i + 1) * n + i] = dl[i];
            a[i * n + i + 1] = du[i];
        }
    }
    let seed = (dl, d, du, mat_vec(&a, &x, n, nrhs));
    let run = |(dl, d, du, b): &mut (Vec<_>, Vec<_>, Vec<_>, Vec<_>)| {
        gtsv(dl, d, du, MatrixMut::new(b, n, nrhs).unwrap()).unwrap();
    };
    let mut trial = seed.clone();
    run(&mut trial);
    check(&trial.3, &x);
    report(
        "gtsv",
        "f64",
        n,
        nrhs,
        median(&seed, run),
        reference_time!(reference::gtsv(n, nrhs, &seed)),
    );
    let mut factors = (
        seed.0.clone(),
        seed.1.clone(),
        seed.2.clone(),
        vec![0.; n - 2],
        vec![0; n],
    );
    let factor = |(dl, d, du, du2, pivots): &mut (Vec<_>, Vec<_>, Vec<_>, Vec<_>, Vec<_>)| {
        gttrf(dl, d, du, du2, pivots).unwrap();
    };
    if nrhs == 1 {
        report("gttrf", "f64", n, 0, median(&factors, factor), None);
    }
    factor(&mut factors);
    let solve = |b: &mut Vec<f64>| {
        let (dl, d, du, du2, pivots) = &factors;
        gttrs(
            Transpose::None,
            dl,
            d,
            du,
            du2,
            pivots,
            MatrixMut::new(b, n, nrhs).unwrap(),
        )
        .unwrap();
    };
    let mut solution = seed.3.clone();
    solve(&mut solution);
    check(&solution, &x);
    report("gttrs", "f64", n, nrhs, median(&seed.3, solve), None);

    let lower = 5;
    let upper = 3;
    let diagonal = lower + upper;
    let width = diagonal + lower + 1;
    let mut ab = vec![0.; n * width];
    a.fill(0.);
    for j in 0..n {
        for i in j.saturating_sub(upper)..(j + lower + 1).min(n) {
            let value = if i == j {
                4.
            } else {
                (((i * 13 + j * 17) % 31) as f64 - 15.) / 100.
            };
            a[i * n + j] = value;
            ab[j * width + diagonal + i - j] = value;
        }
    }
    let seed = (ab, vec![0; n], mat_vec(&a, &x, n, nrhs));
    let run = |(ab, pivots, b): &mut (Vec<_>, Vec<_>, Vec<_>)| {
        gbsv(
            lower,
            upper,
            MatrixMut::new(ab, n, width).unwrap(),
            pivots,
            MatrixMut::new(b, n, nrhs).unwrap(),
        )
        .unwrap();
    };
    let mut trial = seed.clone();
    run(&mut trial);
    check(&trial.2, &x);
    report(
        "gbsv",
        "f64",
        n,
        nrhs,
        median(&seed, run),
        reference_time!(reference::gbsv(n, nrhs, (lower, upper), &seed.0, &seed.2)),
    );
    if nrhs == 1 {
        let factor = |(ab, pivots): &mut (Vec<_>, Vec<_>)| {
            gbtrf(lower, upper, MatrixMut::new(ab, n, width).unwrap(), pivots).unwrap();
        };
        let unfactored = (seed.0.clone(), seed.1.clone());
        report("gbtrf", "f64", n, 0, median(&unfactored, factor), None);
    }
    let band_factors = MatrixRef::new(&trial.0, n, width).unwrap();
    let solve = |b: &mut Vec<f64>| {
        gbtrs(
            Transpose::None,
            lower,
            upper,
            band_factors,
            &trial.1,
            MatrixMut::new(b, n, nrhs).unwrap(),
        )
        .unwrap();
    };
    report("gbtrs", "f64", n, nrhs, median(&seed.2, solve), None);

    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = if i == j {
                2.
            } else {
                ((i + j) % 23) as f64 / (32. * n as f64)
            };
        }
    }
    let mut lu = a.clone();
    let mut pivots = vec![0; n];
    getrf(MatrixMut::new(&mut lu, n, n).unwrap(), &mut pivots).unwrap();
    let factors = MatrixRef::new(&lu, n, n).unwrap();
    let b = mat_vec(&a, &x, n, nrhs);
    let seed = (vec![0.; n * nrhs], vec![0.; nrhs], vec![0.; nrhs]);
    let run = |(solution, ferr, berr): &mut (Vec<_>, Vec<_>, Vec<_>)| {
        gerfs(
            Transpose::None,
            MatrixRef::new(&a, n, n).unwrap(),
            factors,
            &pivots,
            MatrixRef::new(&b, n, nrhs).unwrap(),
            MatrixMut::new(solution, n, nrhs).unwrap(),
            ferr,
            berr,
        )
        .unwrap();
    };
    let mut trial = seed.clone();
    run(&mut trial);
    check(&trial.0, &x);
    report(
        "gerfs",
        "f64",
        n,
        nrhs,
        median(&seed, run),
        reference_time!(reference::expert(n, nrhs, &a, &lu, &pivots, &b, None)),
    );
    if nrhs == 1 {
        let norm = a
            .chunks_exact(n)
            .map(|row| row.iter().sum::<f64>())
            .fold(0., f64::max);
        let run = |_: &mut ()| {
            let estimate = gecon(ConditionNorm::One, factors, norm).unwrap();
            assert!(estimate > 0. && estimate <= 1.);
        };
        report(
            "gecon",
            "f64",
            n,
            0,
            median(&(), run),
            reference_time!(reference::expert(n, nrhs, &a, &lu, &pivots, &b, Some(norm))),
        );
    }

    for i in 0..n {
        a[i * n + i] = if i % 2 == 0 { -3. } else { 3. };
    }
    a[0] = 0.;
    a[n * n - 1] = 0.;
    a[n - 1] = 4.;
    a[(n - 1) * n] = 4.;
    let seed = (
        a.clone(),
        vec![SymmetricPivot::default(); n],
        mat_vec(&a, &x, n, nrhs),
    );
    let run = |(a, pivots, b): &mut (Vec<_>, Vec<_>, Vec<_>)| {
        sysv(
            Triangle::Lower,
            MatrixMut::new(a, n, n).unwrap(),
            pivots,
            MatrixMut::new(b, n, nrhs).unwrap(),
        )
        .unwrap();
    };
    let mut trial = seed.clone();
    run(&mut trial);
    check(&trial.2, &x);
    report(
        "sysv",
        "f64",
        n,
        nrhs,
        median(&seed, run),
        reference_time!(reference::sysv(n, nrhs, &seed.0, &seed.2)),
    );
    if nrhs == 1 {
        let factor = |(a, pivots): &mut (Vec<_>, Vec<_>)| {
            sytrf(Triangle::Lower, MatrixMut::new(a, n, n).unwrap(), pivots).unwrap();
        };
        let unfactored = (seed.0.clone(), seed.1.clone());
        report("sytrf", "f64", n, 0, median(&unfactored, factor), None);
    }
    let symmetric_factors = MatrixRef::new(&trial.0, n, n).unwrap();
    let solve = |b: &mut Vec<f64>| {
        sytrs(
            Triangle::Lower,
            symmetric_factors,
            &trial.1,
            MatrixMut::new(b, n, nrhs).unwrap(),
        )
        .unwrap();
    };
    report("sytrs", "f64", n, nrhs, median(&seed.2, solve), None);

    let a: Vec<_> = a
        .into_iter()
        .enumerate()
        .map(|(p, re)| {
            let (i, j) = (p / n, p % n);
            let im = if i < j {
                0.1 / n as f64
            } else if i > j {
                -0.1 / n as f64
            } else {
                0.
            };
            Complex64::new(re, im)
        })
        .collect();
    let x: Vec<_> = x
        .into_iter()
        .enumerate()
        .map(|(i, re)| Complex64::new(re, (i % 23) as f64 / 23.))
        .collect();
    let b: Vec<_> = (0..n * nrhs)
        .map(|p| {
            let (i, j) = (p / nrhs, p % nrhs);
            (0..n).fold(Complex64::default(), |sum, k| {
                sum + a[i * n + k] * x[k * nrhs + j]
            })
        })
        .collect();
    let seed = (a, vec![SymmetricPivot::default(); n], b);
    let run = |(a, pivots, b): &mut (Vec<_>, Vec<_>, Vec<_>)| {
        hesv(
            Triangle::Lower,
            MatrixMut::new(a, n, n).unwrap(),
            pivots,
            MatrixMut::new(b, n, nrhs).unwrap(),
        )
        .unwrap();
    };
    let mut trial = seed.clone();
    run(&mut trial);
    for (&actual, wanted) in trial.2.iter().zip(x) {
        assert!((actual.re - wanted.re).hypot(actual.im - wanted.im) <= 2e-10);
    }
    report(
        "hesv",
        "c64",
        n,
        nrhs,
        median(&seed, run),
        reference_time!(reference::hesv(n, nrhs, &seed.0, &seed.2)),
    );
    if nrhs == 1 {
        let factor = |(a, pivots): &mut (Vec<_>, Vec<_>)| {
            hetrf(Triangle::Lower, MatrixMut::new(a, n, n).unwrap(), pivots).unwrap();
        };
        let unfactored = (seed.0.clone(), seed.1.clone());
        report("hetrf", "c64", n, 0, median(&unfactored, factor), None);
    }
    let hermitian_factors = MatrixRef::new(&trial.0, n, n).unwrap();
    let solve = |b: &mut Vec<Complex64>| {
        hetrs(
            Triangle::Lower,
            hermitian_factors,
            &trial.1,
            MatrixMut::new(b, n, nrhs).unwrap(),
        )
        .unwrap();
    };
    report("hetrs", "c64", n, nrhs, median(&seed.2, solve), None);
}

fn main() {
    let mut quick = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--bench" => {}
            "--quick" => quick = true,
            "--help" | "-h" => {
                println!("lapack_structured [--quick]");
                return;
            }
            _ => panic!("unrecognized argument {arg}"),
        }
    }
    let sizes: &[usize] = if quick { &[24] } else { &[32, 128, 512] };
    println!("routine,precision,n,nrhs,rust_us,reference_us");
    for &n in sizes {
        for nrhs in [1, 4] {
            compare(n, nrhs);
        }
    }
}
