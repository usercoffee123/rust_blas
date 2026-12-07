use blas_rust::{level2::gemv, sme::Sme, GemvBackend, GemvOptions, MatrixRef, Transpose};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

extern "C" {
    fn openblas_set_num_threads(n: i32);
    fn openblas_get_num_threads() -> i32;
    fn cblas_dgemv(
        layout: i32,
        op: i32,
        m: i32,
        n: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        x: *const f64,
        incx: i32,
        beta: f64,
        y: *mut f64,
        incy: i32,
    );
}

fn main() {
    let sme = Sme::detect().expect("SME unavailable");
    assert!(sme.supports_f64_gemv(), "SME2 with FP64 ZA is required");
    // No pointers cross this boundary. Benchmark one OpenBLAS thread.
    unsafe {
        openblas_set_num_threads(1);
        assert_eq!(openblas_get_num_threads(), 1);
    }
    let options = GemvOptions {
        op: Transpose::Transpose,
        alpha: 0.5,
        beta: 0.,
    };
    println!("Transposed FP64 GEMV, single thread, median µs/call, reused buffers");
    println!("Rows x columns | Safe Rust | Opt-in | OpenBLAS | Backend");
    for (m, n) in [
        (16, 16),
        (32, 32),
        (64, 64),
        (128, 128),
        (256, 256),
        (512, 512),
        (256, 1024),
        (1024, 256),
        (1024, 1024),
        (1025, 1027),
        (1536, 1536),
        (2048, 2048),
        (4096, 4096),
    ] {
        let data: Vec<_> = (0..m * n).map(|i| (i % 31) as f64 / 31.).collect();
        let a = MatrixRef::new(&data, m, n).unwrap();
        let x: Vec<_> = (0..m).map(|i| (i % 17) as f64 / 17.).collect();
        let mut y = vec![0.; n];
        let [mi, ni] = [m, n].map(|v| i32::try_from(v).unwrap());
        let run = |case, out: &mut [f64]| match case {
            0 => {
                gemv(
                    options.op,
                    options.alpha,
                    black_box(a),
                    black_box(&x),
                    options.beta,
                    out,
                )
                .unwrap();
                GemvBackend::Portable
            }
            1 => black_box(a)
                .mul_vec_into_with_sme(black_box(&x), out, options, Some(&sme))
                .unwrap(),
            _ => {
                // Fixtures are contiguous and lengths are exactly m*n, m, n.
                unsafe {
                    cblas_dgemv(
                        101,
                        112,
                        mi,
                        ni,
                        options.alpha,
                        black_box(&data).as_ptr(),
                        ni,
                        black_box(&x).as_ptr(),
                        1,
                        options.beta,
                        out.as_mut_ptr(),
                        1,
                    );
                }
                GemvBackend::Portable
            }
        };
        let mut want = vec![0.; n];
        run(0, &mut want);
        let backend = run(1, &mut y);
        assert!(y.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-9));
        run(2, &mut y);
        assert!(y.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-9));
        let mut times = [[0.; 7]; 3];
        for round in 0..7 {
            for shift in 0..3 {
                let case = (round + shift) % 3;
                let t = Instant::now();
                let mut reps = 0;
                loop {
                    black_box(run(case, black_box(&mut y)));
                    reps += 1;
                    if t.elapsed() >= Duration::from_millis(35) {
                        break;
                    }
                }
                times[case][round] = t.elapsed().as_secs_f64() * 1e6 / f64::from(reps);
            }
        }
        let [rust, sme, openblas] = times.map(|mut t| {
            t.sort_by(f64::total_cmp);
            t[3]
        });
        println!("{m}x{n} | {rust:.3} | {sme:.3} | {openblas:.3} | {backend:?}");
    }
}
