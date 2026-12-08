use blas_rust::{GemmBackend, GemmOptions, GemmWorkspace, MatrixMut, MatrixRef, Transpose};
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
    let general = std::env::args().any(|arg| arg == "--general");
    let overwrite = std::env::args().any(|arg| arg == "--overwrite");
    let accumulate = std::env::args().any(|arg| arg == "--accumulate");
    assert!(!(overwrite && accumulate));
    let (alpha, beta) = if overwrite {
        (1., 0.)
    } else if accumulate {
        (0.75, -0.3)
    } else {
        (0.75, 0.)
    };
    let initial = if beta == 0. { f64::NAN } else { 0.37 };
    println!("alpha={alpha}, beta={beta}");
    println!("M x N x K | Safe Rust | Rust + SME2 | OpenBLAS | median µs, one thread");
    let regular = [
        (32, 32, 32),
        (37, 53, 41),
        (64, 64, 64),
        (128, 128, 128),
        (256, 256, 256),
        (512, 512, 512),
        (768, 128, 256),
        (128, 768, 256),
    ];
    let general_shapes = [
        (35, 43, 37),
        (127, 129, 65),
        (256, 256, 256),
        (512, 512, 512),
        (193, 259, 321),
        (64, 2048, 511),
    ];
    let layouts: &[(bool, bool)] = if general {
        &[(false, false), (false, true), (true, false), (true, true)]
    } else {
        &[(false, false)]
    };
    let shapes: &[(usize, usize, usize)] = if general { &general_shapes } else { &regular };
    for &(m, n, k) in shapes {
        for &(ta, tb) in layouts {
            let t = |yes| {
                if yes {
                    Transpose::Transpose
                } else {
                    Transpose::None
                }
            };
            let opts = GemmOptions {
                alpha,
                beta,
                op_a: t(ta),
                op_b: t(tb),
                ..Default::default()
            };
            let (ar, ac) = if ta { (k, m) } else { (m, k) };
            let (br, bc) = if tb { (n, k) } else { (k, n) };
            let stride = |len, extra| if general { len + extra } else { len };
            let (lda, ldb, ldc) = (stride(ac, 5), stride(bc, 3), stride(n, 7));

            let a: Vec<_> = (0..ar * lda)
                .map(|i| ((i * 13 % 47) as f64 - 23.) / 47.)
                .collect();
            let b: Vec<_> = (0..br * ldb)
                .map(|i| ((i * 17 % 53) as f64 - 26.) / 53.)
                .collect();
            let av = MatrixRef::with_stride(&a, ar, ac, lda).unwrap();
            let bv = MatrixRef::with_stride(&b, br, bc, ldb).unwrap();
            let mut c = vec![initial; m * ldc];
            let mut run = |case, c: &mut [f64]| match case {
                0 => black_box(av)
                    .mul_mat_into_with(
                        black_box(bv),
                        MatrixMut::with_stride(c, m, n, ldc).unwrap(),
                        opts,
                    )
                    .unwrap(),
                1 => assert_eq!(
                    ws.multiply_f64_into_with(
                        black_box(av),
                        black_box(bv),
                        MatrixMut::with_stride(c, m, n, ldc).unwrap(),
                        opts
                    )
                    .unwrap(),
                    GemmBackend::Sme
                ),
                // The views cover the strided operands, and C is disjoint.
                _ => unsafe {
                    cblas_dgemm(
                        101,
                        if ta { 112 } else { 111 },
                        if tb { 112 } else { 111 },
                        m as i32,
                        n as i32,
                        k as i32,
                        opts.alpha,
                        a.as_ptr(),
                        lda as i32,
                        b.as_ptr(),
                        ldb as i32,
                        opts.beta,
                        c.as_mut_ptr(),
                        ldc as i32,
                    )
                },
            };
            run(2, &mut c);
            let expected = c.clone();
            for case in [0, 1] {
                c.fill(initial);
                run(case, &mut c);
                for (i, (x, y)) in c.iter().zip(&expected).enumerate() {
                    if i % ldc >= n {
                        assert!(if beta == 0. {
                            x.is_nan() && y.is_nan()
                        } else {
                            *x == initial && *y == initial
                        });
                        continue;
                    }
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
            let label = if general {
                format!(
                    "{}{} padded",
                    if ta { 'T' } else { 'N' },
                    if tb { 'T' } else { 'N' }
                )
            } else {
                String::new()
            };
            println!(
                "{m}x{n}x{k} {label} | {:.3} | {:.3} | {:.3}",
                times[0][3], times[1][3], times[2][3]
            );
        }
    }
}
