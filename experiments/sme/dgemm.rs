use blas_rust::{GemmBackend, GemmOptions, GemmWorkspace, MatrixMut, MatrixRef};
use std::{hint::black_box, time::Instant};

extern "C" {
    fn cblas_dgemm(
        layout: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
}

fn main() {
    let mut ws = GemmWorkspace::prefer_sme();
    let opts = GemmOptions {
        alpha: 0.75,
        ..Default::default()
    };
    println!("M x N x K | Safe Rust | Rust + SME2 | OpenBLAS | median µs, one thread");
    for (m, n, k) in [
        (32, 32, 32),
        (37, 53, 41),
        (64, 64, 64),
        (128, 128, 128),
        (256, 256, 256),
        (512, 512, 512),
        (768, 128, 256),
        (128, 768, 256),
    ] {
        let a: Vec<_> = (0..m * k)
            .map(|i| ((i * 13 % 47) as f64 - 23.) / 47.)
            .collect();
        let b: Vec<_> = (0..k * n)
            .map(|i| ((i * 17 % 53) as f64 - 26.) / 53.)
            .collect();
        let av = MatrixRef::new(&a, m, k).unwrap();
        let bv = MatrixRef::new(&b, k, n).unwrap();
        let mut c = vec![f64::NAN; m * n];
        let mut run = |case, c: &mut [f64]| match case {
            0 => black_box(av)
                .mul_mat_into_with(black_box(bv), MatrixMut::new(c, m, n).unwrap(), opts)
                .unwrap(),
            1 => assert_eq!(
                ws.multiply_f64_into_with(
                    black_box(av),
                    black_box(bv),
                    MatrixMut::new(c, m, n).unwrap(),
                    opts
                )
                .unwrap(),
                GemmBackend::Sme
            ),
            // Views have exact contiguous extents, and C does not alias either input.
            _ => unsafe {
                cblas_dgemm(
                    101,
                    111,
                    111,
                    m as i32,
                    n as i32,
                    k as i32,
                    opts.alpha,
                    a.as_ptr(),
                    k as i32,
                    b.as_ptr(),
                    n as i32,
                    opts.beta,
                    c.as_mut_ptr(),
                    n as i32,
                )
            },
        };
        run(2, &mut c);
        let expected = c.clone();
        for case in [0, 1] {
            c.fill(f64::NAN);
            run(case, &mut c);
            for (x, y) in c.iter().zip(&expected) {
                assert!(
                    (x - y).abs() <= 1e-12 * (1. + y.abs()),
                    "case {case}, {m}x{n}x{k}: {x} != {y}"
                );
            }
        }
        let mut times = [[0.; 7]; 3];
        let reps = (8_000_000 / (m * n * k)).clamp(2, 512);
        for round in 0..7 {
            for offset in 0..3 {
                let case = (round + offset) % 3;
                let start = Instant::now();
                for _ in 0..reps {
                    run(case, black_box(&mut c));
                }
                times[case][round] = start.elapsed().as_secs_f64() * 1e6 / reps as f64;
            }
        }
        for t in &mut times {
            t.sort_by(f64::total_cmp);
        }
        println!(
            "{m}x{n}x{k} | {:.3} | {:.3} | {:.3}",
            times[0][3], times[1][3], times[2][3]
        );
    }
}
