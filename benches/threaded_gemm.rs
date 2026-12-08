#[path = "support/level3_ffi.rs"]
mod ffi;

use blas_rust::{GemmBackend, GemmOptions, GemmWorkspace, MatrixMut, MatrixRef};
use std::{hint::black_box, num::NonZeroUsize, time::Instant};

fn median(mut f: impl FnMut(), iterations: usize) -> f64 {
    for _ in 0..3 {
        f();
    }
    let mut samples = [0.; 5];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..iterations {
            f();
        }
        *sample = start.elapsed().as_secs_f64() / iterations as f64;
    }
    samples.sort_unstable_by(f64::total_cmp);
    samples[2]
}

macro_rules! cases {
    ($test:ident, $ty:ty, $cblas:ident, $method:ident $(, $options:expr)?) => {
        fn $test(m: usize, n: usize, k: usize, threads: NonZeroUsize, native_only: bool) {
            let a: Vec<$ty> = (0..m*k).map(|i| (i % 17) as $ty - 8.).collect();
            let b: Vec<$ty> = (0..k*n).map(|i| (i % 19) as $ty - 9.).collect();
            let mut c = vec![0.; m*n];
            let av = MatrixRef::new(&a, m, k).unwrap();
            let bv = MatrixRef::new(&b, k, n).unwrap();
            let iters = (120_000_000usize / m / n / k).clamp(2, 512);
            let flops = 2. * (m*n*k) as f64;
            let (mi, ni, ki) = (m as i32, n as i32, k as i32);
            let ob = |c: &mut [$ty]| unsafe {
                ffi::$cblas(ffi::ROW_MAJOR, ffi::NO_TRANS, ffi::NO_TRANS, mi, ni, ki,
                    1., black_box(a.as_ptr()), ki, black_box(b.as_ptr()), ni, 0.,
                    black_box(c.as_mut_ptr()), ni)
            };
            let mut expected = c.clone();
            ob(&mut expected);
            for name in ["portable", "prefer-sme", "openblas"] {
                if native_only && name == "portable" { continue; }
                let (secs, actual) = if name == "openblas" {
                    (median(|| ob(&mut c), iters), "openblas")
                } else {
                    let mut ws = match name {
                        "portable" => GemmWorkspace::portable(),
                        _ => GemmWorkspace::prefer_sme(),
                    };
                    ws.set_num_threads(threads).unwrap();
                    let mut run = |c: &mut [$ty]| {
                        ws.$method(black_box(av), black_box(bv),
                            MatrixMut::new(black_box(c),m,n).unwrap() $(, $options)?).unwrap()
                    };
                    let backend = run(&mut c);
                    assert_eq!(c, expected, "{name} {m}x{n}x{k} {threads}");
                    let actual = match backend {
                        GemmBackend::Sme => "sme",
                        GemmBackend::Portable => "portable",
                    };
                    (median(|| { black_box(run(&mut c)); }, iters), actual)
                };
                println!("{},{m},{n},{k},{threads},{name},{actual},{:.3},{:.2}",
                    stringify!($ty), secs*1e6, flops/secs/1e9);
            }
        }
    };
}

cases!(sgemm, f32, cblas_sgemm, multiply_into);
cases!(
    dgemm,
    f64,
    cblas_dgemm,
    multiply_f64_into_with,
    GemmOptions::default()
);

// Isolate the FP64 cache-block size from worker scheduling. Each block is
// executed serially on the caller, using the same single-worker workspace.
fn fp64_block_sweep() {
    println!("m,n,k,block_rows,us,gflops");
    for (m, n, k) in [
        (512, 512, 512),
        (1024, 1024, 1024),
        (1536, 1536, 1536),
        (2048, 2048, 2048),
        (1024, 256, 1024),
        (1024, 1536, 1536),
    ] {
        let a: Vec<_> = (0..m * k).map(|i| (i % 17) as f64 - 8.).collect();
        let b: Vec<_> = (0..k * n).map(|i| (i % 19) as f64 - 9.).collect();
        let mut c = vec![0.; m * n];
        let b = MatrixRef::new(&b, k, n).unwrap();
        let mut ws = GemmWorkspace::prefer_sme();
        let iterations = (120_000_000usize / m / n / k).clamp(2, 512);
        let mut sizes = vec![128, 256, 384, 512, 768, m];
        sizes.sort_unstable();
        sizes.dedup();
        for rows in sizes {
            if rows > m {
                continue;
            }
            let secs = median(
                || {
                    for (a, c) in a.chunks(rows * k).zip(c.chunks_mut(rows * n)) {
                        let rows = a.len() / k;
                        let a = MatrixRef::new(black_box(a), rows, k).unwrap();
                        let c = MatrixMut::new(black_box(c), rows, n).unwrap();
                        assert_eq!(
                            ws.multiply_f64_into_with(a, b, c, GemmOptions::default())
                                .unwrap(),
                            GemmBackend::Sme
                        );
                    }
                },
                iterations,
            );
            println!(
                "{m},{n},{k},{rows},{:.3},{:.2}",
                secs * 1e6,
                2. * (m * n * k) as f64 / secs / 1e9
            );
        }
    }
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--fp64-block-sweep") {
        fp64_block_sweep();
        return;
    }
    let mut native_only = false;
    let counts: Vec<NonZeroUsize> = std::env::args()
        .skip(1)
        .filter_map(|arg| {
            if arg == "--native-only" {
                native_only = true;
                None
            } else {
                Some(arg.parse().expect("positive thread count"))
            }
        })
        .collect();
    let default = [1, 2, 4].map(|n| NonZeroUsize::new(n).unwrap());
    let counts = if counts.is_empty() {
        &default[..]
    } else {
        &counts
    };
    let config = unsafe { std::ffi::CStr::from_ptr(ffi::openblas_get_config()) };
    eprintln!("{}", config.to_string_lossy());
    println!("precision,m,n,k,thread_limit,requested_backend,actual_backend,us,gflops");
    for &threads in counts {
        unsafe { ffi::openblas_set_num_threads(i32::try_from(threads.get()).unwrap()) };
        for (m, n, k) in [
            (32, 32, 32),
            (128, 128, 128),
            (256, 256, 256),
            (512, 512, 512),
            (1024, 1024, 1024),
            (1536, 1536, 1536),
            (256, 1536, 1024),
            (1024, 256, 1024),
        ] {
            sgemm(m, n, k, threads, native_only);
            dgemm(m, n, k, threads, native_only);
        }
        if native_only {
            for (m, n, k) in [(2048, 2048, 2048), (1025, 1009, 997)] {
                sgemm(m, n, k, threads, true);
                dgemm(m, n, k, threads, true);
            }
        }
    }
}
