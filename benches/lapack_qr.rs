//! Dense real QR and least-squares timings. Reset and layout conversion are
//! outside the timed interval. The reference arm is enabled by reference-lapack.

use blas_rust::{
    lapack::{gels, geqrf, orgqr, ormqr, LapackReal},
    MatrixMut, MatrixRef, Side, Transpose,
};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

#[cfg(feature = "reference-lapack")]
#[path = "../tests/support/reference_qr.rs"]
mod reference;

#[cfg(feature = "reference-lapack")]
trait BenchReal: LapackReal + reference::ReferenceQr + Into<f64> {}
#[cfg(feature = "reference-lapack")]
impl<T: LapackReal + reference::ReferenceQr + Into<f64>> BenchReal for T {}
#[cfg(not(feature = "reference-lapack"))]
trait BenchReal: LapackReal + Into<f64> {}
#[cfg(not(feature = "reference-lapack"))]
impl<T: LapackReal + Into<f64>> BenchReal for T {}

#[derive(Clone, Copy)]
enum Routine {
    Qr,
    Form,
    Apply,
    Solve,
}

#[derive(Clone)]
struct Buffers<T> {
    a: Vec<T>,
    tau: Vec<T>,
    b: Vec<T>,
    #[cfg(feature = "reference-lapack")]
    work: Vec<T>,
}

fn view<T>(data: &mut [T], m: usize, n: usize) -> MatrixMut<'_, T> {
    MatrixMut::new(data, m, n).unwrap()
}

#[cfg(feature = "reference-lapack")]
fn reorder<T: Copy>(a: &[T], m: usize, n: usize) -> Vec<T> {
    (0..m * n).map(|p| a[(p % m) * n + p / m]).collect()
}

fn median<T: Clone>(seed: &Buffers<T>, run: impl Fn(&mut Buffers<T>)) -> f64 {
    let mut buffers = seed.clone();
    let mut samples = [0.; 5];
    let reset = |buffers: &mut Buffers<T>| {
        buffers.a.clone_from_slice(&seed.a);
        buffers.b.clone_from_slice(&seed.b);
        buffers.tau.clone_from_slice(&seed.tau);
    };
    for sample in &mut samples {
        let mut elapsed = Duration::ZERO;
        let mut count = 0;
        while elapsed < Duration::from_millis(8) {
            reset(&mut buffers);
            let start = Instant::now();
            run(black_box(&mut buffers));
            elapsed += start.elapsed();
            black_box(&buffers);
            count += 1;
        }
        *sample = elapsed.as_secs_f64() * 1e6 / f64::from(count);
    }
    samples.sort_by(f64::total_cmp);
    samples[2]
}

fn compare<T: BenchReal>(
    routine: Routine,
    label: &str,
    m: usize,
    n: usize,
    nrhs: usize,
    convert: fn(f64) -> T,
) {
    let k = m.min(n);
    let a = (0..m * n)
        .map(|p| {
            let (i, j) = (p / n, p % n);
            convert(
                (if i == j { 6. } else { 0. })
                    + (((7 * i + 19 * j + 3 * i * j) % 23) as f64 - 11.) / 30.,
            )
        })
        .collect();
    let b_rows = if matches!(routine, Routine::Apply) {
        m
    } else {
        m.max(n)
    };
    let b = (0..b_rows * nrhs)
        .map(|i| convert((i % 31) as f64 / 31.))
        .collect();
    let mut seed = Buffers {
        a,
        tau: vec![T::zero(); k],
        b,
        #[cfg(feature = "reference-lapack")]
        work: vec![T::zero(); 128 * m.max(n).max(nrhs) + 8192],
    };
    if matches!(routine, Routine::Form | Routine::Apply) {
        geqrf(view(&mut seed.a, m, n), &mut seed.tau).unwrap();
    }
    let cols = if matches!(routine, Routine::Form) {
        seed.a = seed
            .a
            .chunks_exact(n)
            .flat_map(|row| row[..k].iter().copied())
            .collect();
        k
    } else {
        n
    };
    let name = match routine {
        Routine::Qr => "geqrf",
        Routine::Form => "orgqr",
        Routine::Apply => "ormqr",
        Routine::Solve => "gels",
    };
    let rust = |buf: &mut Buffers<T>| {
        match routine {
            Routine::Qr => geqrf(view(&mut buf.a, m, n), &mut buf.tau),
            Routine::Form => orgqr(view(&mut buf.a, m, cols), &buf.tau),
            Routine::Apply => ormqr(
                Side::Left,
                Transpose::Transpose,
                MatrixRef::new(&buf.a, m, n).unwrap(),
                &buf.tau,
                view(&mut buf.b, m, nrhs),
            ),
            Routine::Solve => gels(
                Transpose::None,
                view(&mut buf.a, m, n),
                view(&mut buf.b, b_rows, nrhs),
            ),
        }
        .unwrap()
    };
    let mut checked = seed.clone();
    rust(&mut checked);
    let writes_b = matches!(routine, Routine::Apply | Routine::Solve);
    let actual = if writes_b { &checked.b } else { &checked.a };
    assert!(actual.iter().all(|x| x.is_finite()));

    #[cfg(feature = "reference-lapack")]
    let reference_us = {
        use reference::Routine as Ref;
        let mut reference_seed = seed.clone();
        reference_seed.a = reorder(&seed.a, m, cols);
        reference_seed.b = reorder(&seed.b, b_rows, nrhs);
        let oracle = |buf: &mut Buffers<T>| {
            let (task, rows, cols, depth) = match routine {
                Routine::Qr => (Ref::Factor, m, n, k),
                Routine::Form => (Ref::Form, m, cols, k),
                Routine::Apply => (
                    Ref::Apply {
                        right: false,
                        transpose: true,
                    },
                    m,
                    nrhs,
                    k,
                ),
                Routine::Solve => (Ref::Solve { transpose: false }, m, n, nrhs),
            };
            assert_eq!(
                T::reference_qr(
                    task,
                    rows,
                    cols,
                    depth,
                    &mut buf.a,
                    &mut buf.tau,
                    &mut buf.b,
                    &mut buf.work
                ),
                0
            );
        };
        let mut expected = reference_seed.clone();
        oracle(&mut expected);
        let (rows, cols, reference_data) = if writes_b {
            (b_rows, nrhs, &expected.b)
        } else {
            (m, cols, &expected.a)
        };
        for i in 0..rows {
            for j in 0..cols {
                let (x, y): (f64, f64) = (
                    actual[i * cols + j].into(),
                    reference_data[j * rows + i].into(),
                );
                assert!(
                    (x - y).abs() <= 0.002 * (1. + y.abs()),
                    "{name} {label} {m}×{n} at ({i},{j}): {x} vs {y}"
                );
            }
        }
        median(&reference_seed, oracle)
    };

    print!("{name},{label},{m},{n},{nrhs},{:.4}", median(&seed, rust));
    #[cfg(feature = "reference-lapack")]
    print!(",{reference_us:.4}");
    println!();
}

fn main() {
    let mut quick = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--bench" => {}
            "--quick" => quick = true,
            "--help" | "-h" => {
                println!("lapack_qr [--quick]");
                return;
            }
            _ => panic!("unrecognized argument {arg}"),
        }
    }
    let shapes: &[_] = if quick {
        &[(24, 16), (16, 24)]
    } else {
        &[(128, 64), (512, 256), (256, 512), (512, 512)]
    };
    print!("routine,precision,m,n,nrhs,rust_us");
    #[cfg(feature = "reference-lapack")]
    print!(",reference_us");
    println!();
    for &(m, n) in shapes {
        for routine in [Routine::Qr, Routine::Form, Routine::Apply, Routine::Solve] {
            let rhs: &[_] = if matches!(routine, Routine::Apply | Routine::Solve) {
                &[1, 8]
            } else {
                &[0]
            };
            for &nrhs in rhs {
                compare(routine, "f32", m, n, nrhs, |x| x as f32);
                compare(routine, "f64", m, n, nrhs, |x| x);
            }
        }
    }
}
