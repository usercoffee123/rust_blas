use blas_rust::{
    level3::gemm, sme::Sme, GemmBackend, GemmWorkspace, MatrixMut, MatrixRef, Transpose,
};
use std::{hint::black_box, time::Instant};

extern "C" {
    fn openblas_set_num_threads(n: i32);
    fn openblas_get_num_threads() -> i32;
    fn cblas_sgemm(
        layout: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

#[derive(Clone, Copy)]
struct Problem {
    m: usize,
    n: usize,
    k: usize,
}

impl Problem {
    fn rust(self, a: &[f32], b: &[f32], c: &mut [f32]) {
        let Self { m, n, k } = self;
        gemm(
            1.,
            MatrixRef::new(a, m, k).unwrap(),
            Transpose::None,
            MatrixRef::new(b, k, n).unwrap(),
            Transpose::None,
            0.,
            MatrixMut::new(c, m, n).unwrap(),
        )
        .unwrap();
    }

    fn openblas(self, a: &[f32], b: &[f32], c: &mut [f32]) {
        let Self { m, n, k } = self;
        assert_eq!(Some(a.len()), m.checked_mul(k));
        assert_eq!(Some(b.len()), k.checked_mul(n));
        assert_eq!(Some(c.len()), m.checked_mul(n));
        let [m, n, k] = [m, n, k].map(|x| i32::try_from(x).unwrap());
        // CBLAS row-major/no-transpose with validated contiguous buffers.
        unsafe {
            cblas_sgemm(
                101,
                111,
                111,
                m,
                n,
                k,
                1.,
                a.as_ptr(),
                k.max(1),
                b.as_ptr(),
                n.max(1),
                0.,
                c.as_mut_ptr(),
                n.max(1),
            )
        }
    }
}

fn input(len: usize, seed: u32) -> Vec<f32> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            ((x >> 16) as f32 - 32768.) / 32768.
        })
        .collect()
}

fn check(sme: &Sme, p: Problem) {
    let Problem { m, n, k } = p;
    let a = input(m * k, 5);
    let b = input(k * n, 29);
    let mut output = vec![f32::NAN; m * n + 2];
    output[0] = 123.;
    output[m * n + 1] = 456.;
    let mut packed = vec![0.; m * k];
    sme.mul_into(m, n, k, &a, &b, &mut output[1..m * n + 1], &mut packed)
        .unwrap();
    assert_eq!((output[0], output[m * n + 1]), (123., 456.));
    let c = &output[1..m * n + 1];
    for i in 0..m {
        for j in 0..n {
            let (want, magnitude) = (0..k).fold((0., 0.), |(sum, mag), q| {
                let prod = f64::from(a[i * k + q]) * f64::from(b[q * n + j]);
                (sum + prod, mag + prod.abs())
            });
            let actual = f64::from(c[i * n + j]);
            let tolerance = 1e-7 + f64::from(f32::EPSILON) * k as f64 * magnitude;
            assert!(
                (actual - want).abs() <= tolerance,
                "{m}x{n}x{k} [{i},{j}]: {actual} != {want}"
            );
        }
    }
}

fn view<T>(data: &[T], rows: usize, cols: usize) -> MatrixRef<'_, T> {
    MatrixRef::new(data, rows, cols).unwrap()
}

fn compare_grouped(sme: &Sme) {
    let cases = [
        "original",
        "allocate B",
        "reuse B",
        "OpenBLAS",
        "workspace",
        "256 columns",
        "512 columns",
        "1024 columns",
    ];
    println!("Median ms/call. Output and A scratch are reused. All SME timings include packing.");
    println!("MxNxK default_cols | {}", cases.join(" | "));
    for (m, n, k) in [
        (16, 16, 16),
        (1024, 1024, 1024),
        (2048, 2048, 2048),
        (1984, 2112, 2053),
        (2048, 2051, 2053),
        (4032, 4160, 4097),
        (4096, 4096, 4096),
    ] {
        let p = Problem { m, n, k };
        let a = input(m * k, 5);
        let b = input(k * n, 29);
        let mut c = vec![0.; m * n];
        let mut a_scratch = vec![0.; m * k];
        let len = sme.recommended_b_scratch_len(m, n, k);
        let mut b_scratch = vec![0.; if len == 0 { 0 } else { k * 1024 }];
        let mut workspace = GemmWorkspace::prefer_sme();
        let mut run = |case| {
            let a = black_box(&a);
            let b = black_box(&b);
            if case == 3 {
                p.openblas(a, b, &mut c);
            } else if case == 1 {
                sme.mul_into(m, n, k, a, b, &mut c, &mut a_scratch).unwrap();
            } else if case == 4 {
                let backend = workspace
                    .multiply_into(
                        view(a, m, k),
                        view(b, k, n),
                        MatrixMut::new(&mut c, m, n).unwrap(),
                    )
                    .unwrap();
                assert_eq!(backend, GemmBackend::Sme);
            } else {
                let capacity = match case {
                    0 => 0,
                    2 => len,
                    5..=7 => k * (256 << (case - 5)),
                    _ => unreachable!(),
                };
                sme.mul_into_with_b_scratch(
                    m,
                    n,
                    k,
                    a,
                    b,
                    &mut c,
                    &mut a_scratch,
                    &mut b_scratch[..capacity],
                )
                .unwrap();
            }
            black_box(&c);
        };
        let count = if len == 0 { 5 } else { cases.len() };
        let mut samples = [[0.; 7]; 8];
        for case in 0..count {
            run(case);
        }
        for round in 0..7 {
            for offset in 0..count {
                let case = (offset + round) % count;
                let start = Instant::now();
                let mut reps = 0;
                loop {
                    run(case);
                    reps += 1;
                    if start.elapsed().as_millis() >= 35 {
                        break;
                    }
                }
                samples[case][round] = start.elapsed().as_secs_f64() * 1000. / f64::from(reps);
            }
        }
        // Spot-check the default dispatch at every benchmark shape.
        run(4);
        for i in 0..16 {
            let row = (i * 137 + 11) % m;
            let col = (i * 213 + 17) % n;
            let wanted: f64 = (0..k)
                .map(|q| f64::from(a[row * k + q]) * f64::from(b[q * n + col]))
                .sum();
            assert!((f64::from(c[row * n + col]) - wanted).abs() < 0.001);
        }
        print!("{m}x{n}x{k} {:4}", len / k);
        for times in &mut samples[..count] {
            times.sort_by(f64::total_cmp);
            print!(" | {:.6}", times[3]);
        }
        println!();
    }
}

fn compare_reused_a(sme: &Sme) {
    const PRODUCTS: usize = 4;
    println!("Median µs/product for {PRODUCTS} distinct B matrices and one A");
    println!("n | Repack each call | Pack once per batch | A already packed | OpenBLAS");
    for n in [128, 256, 512, 1024] {
        let p = Problem { m: n, n, k: n };
        let a = input(n * n, 5);
        let inputs: [Vec<f32>; PRODUCTS] =
            std::array::from_fn(|i| input(n * n, 29 + 13 * i as u32));
        let mut c = vec![0.; n * n];
        let mut scratch = vec![0.; n * n];
        let mut prepared_storage = vec![0.; n * n];
        let prepared = sme.pack_a(n, n, &a, &mut prepared_storage).unwrap();

        let mut expected = vec![0.; n * n];
        for b in &inputs {
            p.openblas(&a, b, &mut expected);
            sme.mul_packed_into(n, &prepared, b, &mut c).unwrap();
            assert!(expected
                .iter()
                .zip(&c)
                .all(|(&x, &y)| (x - y).abs() < 0.002));
        }

        let mut batch_scratch = vec![0.; n * n];
        let mut run = |case| {
            let a = black_box(&a);
            let packed_once = if case == 1 {
                Some(sme.pack_a(n, n, a, &mut batch_scratch).unwrap())
            } else {
                None
            };
            for b in &inputs {
                let b = black_box(b);
                match case {
                    0 => sme.mul_into(n, n, n, a, b, &mut c, &mut scratch).unwrap(),
                    1 => sme
                        .mul_packed_into(n, packed_once.as_ref().unwrap(), b, &mut c)
                        .unwrap(),
                    2 => sme.mul_packed_into(n, &prepared, b, &mut c).unwrap(),
                    _ => p.openblas(a, b, &mut c),
                }
                black_box(&c);
            }
        };

        let mut samples = [[0.; 8]; 4];
        for round in 0..8 {
            for offset in 0..4 {
                let case = (round + offset) % 4;
                run(case);
                let start = Instant::now();
                let mut batches = 0;
                loop {
                    run(case);
                    batches += 1;
                    if start.elapsed().as_millis() >= 35 {
                        break;
                    }
                }
                samples[case][round] =
                    start.elapsed().as_secs_f64() * 1e6 / (batches * PRODUCTS) as f64;
            }
        }
        let [repack, batch, prepared, ob] = samples.map(|mut times| {
            times.sort_by(f64::total_cmp);
            (times[3] + times[4]) / 2.
        });
        println!("{n} | {repack:.3} | {batch:.3} | {prepared:.3} | {ob:.3}");
    }
}

fn main() {
    let sme = Sme::detect().expect("SME feature flag unavailable");
    // These calls take no pointers. Configure the reference on this thread
    // before any BLAS call and never change the setting while measuring.
    unsafe {
        openblas_set_num_threads(1);
        assert_eq!(openblas_get_num_threads(), 1);
    }
    let check_shapes = [
        (0, 17, 1),
        (17, 0, 1),
        (17, 19, 0),
        (1, 1, 1),
        (1, 17, 33),
        (8, 128, 64),
        (128, 8, 64),
        (24, 40, 64),
        (40, 24, 64),
        (15, 16, 17),
        (16, 15, 16),
        (17, 19, 23),
        (31, 32, 29),
        (32, 32, 31),
        (32, 33, 32),
        (33, 32, 33),
        (33, 33, 35),
        (64, 64, 63),
        (63, 33, 65),
        (129, 257, 113),
        (65, 97, 129),
        (160, 97, 257),
        (128, 128, 513),
    ];
    for (m, n, k) in check_shapes {
        check(&sme, Problem { m, n, k });
    }
    println!(
        "SME correctness passed ({} shapes, checked against f64 scalar)",
        check_shapes.len()
    );
    if std::env::args().any(|a| a == "--check-only") {
        return;
    }
    if std::env::args().any(|a| a == "--reuse-a") {
        compare_reused_a(&sme);
        return;
    }
    if std::env::args().any(|a| a == "--grouped") {
        compare_grouped(&sme);
        return;
    }
    println!("Median µs/call      Reused buffers, SME repacks A         Fresh buffers per call              Diagnostics");
    println!("MxNxK                  Rust        SME    OpenBLAS         Rust        SME    OpenBLAS      Pack A  Prepacked SME");
    let standard = [
        (4, 4, 4),
        (8, 8, 8),
        (16, 16, 16),
        (8, 128, 64),
        (128, 8, 64),
        (24, 40, 64),
        (40, 24, 64),
        (63, 65, 67),
        (128, 128, 128),
        (256, 256, 256),
        (384, 640, 256),
        (512, 512, 512),
        (1024, 1024, 1024),
    ];
    let large = [(2048, 2048, 2048), (4096, 4096, 4096)];
    let shapes = if std::env::args().any(|a| a == "--large-only") {
        large.as_slice()
    } else {
        standard.as_slice()
    };
    for &(m, n, k) in shapes {
        let p = Problem { m, n, k };
        let a = input(m * k, 5);
        let b = input(k * n, 29);
        let mut c = vec![0.; m * n];
        let mut packed = vec![0.; m * k];
        let mut prepared_storage = vec![0.; m * k];
        let prepared = sme.pack_a(m, k, &a, &mut prepared_storage).unwrap();
        let mut run = |backend| {
            let a = black_box(&a);
            let b = black_box(&b);
            match backend {
                0 => p.rust(a, b, &mut c),
                1 => sme.mul_into(m, n, k, a, b, &mut c, &mut packed).unwrap(),
                2 => p.openblas(a, b, &mut c),
                3 => {
                    black_box(sme.pack_a(m, k, a, &mut packed).unwrap());
                }
                4 => sme.mul_packed_into(n, &prepared, b, &mut c).unwrap(),
                5..=7 => {
                    let mut fresh_c = vec![0.; m * n];
                    match backend {
                        5 => p.rust(a, b, &mut fresh_c),
                        6 => {
                            let mut fresh_scratch = vec![0.; m * k];
                            sme.mul_into(m, n, k, a, b, &mut fresh_c, &mut fresh_scratch)
                                .unwrap();
                            black_box(&fresh_scratch);
                        }
                        _ => p.openblas(a, b, &mut fresh_c),
                    }
                    black_box(&fresh_c);
                }
                _ => unreachable!(),
            }
            black_box(&c);
        };
        const CASES: usize = 8;
        let mut samples = [[0.; 7]; CASES];
        for backend in 0..CASES {
            run(backend);
        }
        for round in 0..7 {
            for offset in 0..CASES {
                let backend = (offset + round) % CASES;
                let start = Instant::now();
                let mut count = 0;
                loop {
                    run(backend);
                    count += 1;
                    if start.elapsed().as_millis() >= 35 {
                        break;
                    }
                }
                samples[backend][round] = start.elapsed().as_secs_f64() * 1e6 / f64::from(count);
            }
        }
        let [rust, sme, ob, pack, kernel, fresh_rust, fresh_sme, fresh_ob] =
            samples.map(|mut times| {
                times.sort_by(f64::total_cmp);
                times[3]
            });
        println!(
            "{m:4}x{n:<4}x{k:<4} {rust:11.2} {sme:10.2} {ob:11.2} {fresh_rust:12.2} {fresh_sme:10.2} {fresh_ob:11.2} {pack:11.2} {kernel:13.2}"
        );
    }
}
