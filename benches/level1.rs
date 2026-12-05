use blas_rust::prelude::*;
use std::hint::black_box;
use std::time::{Duration, Instant};

#[path = "support/sizes.rs"]
mod sizes;

#[cfg(feature = "openblas-bench")]
#[path = "support/openblas.rs"]
mod openblas;

fn measure(mut operation: impl FnMut(), iterations: usize) -> Duration {
    for _ in 0..3 {
        operation();
    }
    let mut samples = [Duration::ZERO; 3];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..iterations {
            operation();
        }
        *sample = start.elapsed();
    }
    samples.sort_unstable();
    samples[1]
}

fn report(name: &str, duration: Duration, iterations: usize, len: usize, bytes: usize) {
    let seconds = duration.as_secs_f64();
    let ns_per_element = seconds * 1e9 / (iterations * len) as f64;
    let gigabytes_per_second = (iterations * len * bytes) as f64 / seconds / 1e9;
    println!("{name:>12}: {ns_per_element:8.3} ns/element, {gigabytes_per_second:7.2} GB/s");
}

fn scalar_axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    for (x, y) in x.iter().zip(y) {
        *y += alpha * *x;
    }
}

fn main() {
    #[cfg(feature = "openblas-bench")]
    openblas::set_num_threads(1);

    for len in sizes::VECTOR_SIZES {
        let x: Vec<_> = (0..len).map(|i| (i % 31) as f64 / 31.0).collect();
        let mut y = vec![0.5_f64; len];
        let iterations = (8_000_000 / len).clamp(8, 100_000);

        println!("\nsize={len}, iterations={iterations}");
        let elapsed = measure(
            || {
                black_box(y.as_mut_slice())
                    .add_scaled(0.25, black_box(x.as_slice()))
                    .unwrap();
            },
            iterations,
        );
        report("rust axpy", elapsed, iterations, len, 24);

        let elapsed = measure(
            || scalar_axpy(0.25, black_box(x.as_slice()), black_box(y.as_mut_slice())),
            iterations,
        );
        report("scalar axpy", elapsed, iterations, len, 24);

        let elapsed = measure(
            || {
                black_box(
                    black_box(x.as_slice())
                        .dot(black_box(y.as_slice()))
                        .unwrap(),
                );
            },
            iterations,
        );
        report("rust dot", elapsed, iterations, len, 16);

        let elapsed = measure(
            || {
                black_box(black_box(x.as_slice()).abs_sum());
            },
            iterations,
        );
        report("rust asum", elapsed, iterations, len, 8);

        let elapsed = measure(
            || {
                black_box(black_box(x.as_slice()).norm());
            },
            iterations,
        );
        report("rust nrm2", elapsed, iterations, len, 8);

        #[cfg(feature = "openblas-bench")]
        {
            let blas_len = i32::try_from(len).expect("benchmark size fits CBLAS integer");
            let elapsed = measure(|| openblas::axpy(blas_len, 0.25, &x, &mut y), iterations);
            report("OpenBLAS axpy", elapsed, iterations, len, 24);

            let elapsed = measure(
                || {
                    black_box(openblas::dot(blas_len, &x, &y));
                },
                iterations,
            );
            report("OpenBLAS dot", elapsed, iterations, len, 16);

            let elapsed = measure(
                || {
                    black_box(openblas::asum(blas_len, &x));
                },
                iterations,
            );
            report("OpenBLAS asum", elapsed, iterations, len, 8);

            let elapsed = measure(
                || {
                    black_box(openblas::nrm2(blas_len, &x));
                },
                iterations,
            );
            report("OpenBLAS nrm2", elapsed, iterations, len, 8);
        }
    }
}
