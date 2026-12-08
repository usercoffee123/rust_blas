#[path = "support/level3_ffi.rs"]
mod ffi;

use blas_rust::{GemmBackend, GemmOptions, GemmWorkspace, MatrixMut, MatrixRef};
use rayon::prelude::*;
use std::{hint::black_box, num::NonZeroUsize, time::Instant};

fn median(mut f: impl FnMut(), iterations: usize) -> f64 {
    let (warmups, count) = if iterations == 1 { (0, 3) } else { (3, 5) };
    for _ in 0..warmups {
        f();
    }
    let mut samples = [0.; 5];
    let samples = &mut samples[..count];
    for sample in samples.iter_mut() {
        let start = Instant::now();
        for _ in 0..iterations {
            f();
        }
        *sample = start.elapsed().as_secs_f64() / iterations as f64;
    }
    samples.sort_unstable_by(f64::total_cmp);
    samples[count / 2]
}

macro_rules! cases {
    ($test:ident, $ty:ty, $cblas:ident) => {
        fn $test(
            m: usize,
            n: usize,
            k: usize,
            threads: NonZeroUsize,
            native_only: bool,
            large: bool,
            reverse: bool,
        ) {
            let a: Vec<$ty> = (0..m * k).map(|i| (i % 17) as $ty - 8.).collect();
            let b: Vec<$ty> = (0..k * n).map(|i| (i % 19) as $ty - 9.).collect();
            let mut c = vec![0.; m * n];
            let av = MatrixRef::new(&a, m, k).unwrap();
            let bv = MatrixRef::new(&b, k, n).unwrap();
            let iters = if large {
                1
            } else {
                (120_000_000usize / m / n / k).clamp(2, 512)
            };
            let flops = 2. * (m * n * k) as f64;
            let (mi, ni, ki) = (m as i32, n as i32, k as i32);
            let ob = |c: &mut [$ty]| unsafe {
                ffi::$cblas(
                    ffi::ROW_MAJOR,
                    ffi::NO_TRANS,
                    ffi::NO_TRANS,
                    mi,
                    ni,
                    ki,
                    1.,
                    black_box(a.as_ptr()),
                    ki,
                    black_box(b.as_ptr()),
                    ni,
                    0.,
                    black_box(c.as_mut_ptr()),
                    ni,
                )
            };
            let mut expected = c.clone();
            ob(&mut expected);
            let mut backends = ["portable", "prefer-sme", "forced-sme", "openblas"];
            if reverse {
                backends.reverse();
            }
            for name in backends {
                if native_only && name == "portable" {
                    continue;
                }
                if name == "forced-sme" && (!large || threads.get() == 1) {
                    continue;
                }
                let (secs, actual) = if name == "openblas" {
                    (median(|| ob(&mut c), iters), "openblas")
                } else if name == "forced-sme" {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads.get())
                        .build()
                        .unwrap();
                    let rows = m.div_ceil(threads.get()).div_ceil(32) * 32;
                    let mut workers: Vec<_> = (0..m.div_ceil(rows))
                        .map(|_| GemmWorkspace::prefer_sme())
                        .collect();
                    let mut run = |c: &mut [$ty]| {
                        pool.install(|| {
                            c.par_chunks_mut(rows * n)
                                .zip(a.par_chunks(rows * k))
                                .zip(workers.par_iter_mut())
                                .for_each(|((c, a), ws)| {
                                    let rows = c.len() / n;
                                    let av = MatrixRef::new(black_box(a), rows, k).unwrap();
                                    let cv = MatrixMut::new(black_box(c), rows, n).unwrap();
                                    let backend = ws.mul_mat_into(av, black_box(bv), cv).unwrap();
                                    assert_eq!(
                                        backend,
                                        GemmBackend::Sme,
                                        "forced SME requires native support"
                                    );
                                });
                        })
                    };
                    run(&mut c);
                    assert_eq!(c, expected, "{name} {m}x{n}x{k} {threads}");
                    (median(|| run(&mut c), iters), "sme")
                } else {
                    let mut ws = match name {
                        "portable" => GemmWorkspace::portable(),
                        _ => GemmWorkspace::new(),
                    };
                    ws.set_num_threads(threads).unwrap();
                    let mut run = |c: &mut [$ty]| {
                        ws.mul_mat_into(black_box(av), black_box(bv), black_box(c))
                            .unwrap()
                    };
                    let backend = run(&mut c);
                    assert_eq!(c, expected, "{name} {m}x{n}x{k} {threads}");
                    let actual = match backend {
                        GemmBackend::Sme => "sme",
                        GemmBackend::Portable => "portable",
                    };
                    (
                        median(
                            || {
                                black_box(run(&mut c));
                            },
                            iters,
                        ),
                        actual,
                    )
                };
                println!(
                    "{},{m},{n},{k},{threads},{name},{actual},{:.3},{:.2}",
                    stringify!($ty),
                    secs * 1e6,
                    flops / secs / 1e9
                );
            }
        }
    };
}

cases!(sgemm, f32, cblas_sgemm);
cases!(dgemm, f64, cblas_dgemm);

// Isolate the FP64 cache-block size from worker scheduling. Each block is
// executed serially on the caller, using the same single-worker workspace.
fn fp64_block_sweep() {
    println!("m,n,k,block_rows,us,gflops");
    for (m, n, k) in [
        (512, 512, 512),
        (1024, 1024, 1024),
        (1536, 1536, 1536),
        (2048, 2048, 2048),
        (3072, 3072, 3072),
        (4096, 4096, 4096),
        (1024, 256, 1024),
        (1024, 1536, 1536),
    ] {
        let a: Vec<_> = (0..m * k).map(|i| (i % 17) as f64 - 8.).collect();
        let b: Vec<_> = (0..k * n).map(|i| (i % 19) as f64 - 9.).collect();
        let mut c = vec![0.; m * n];
        let b = MatrixRef::new(&b, k, n).unwrap();
        let mut ws = GemmWorkspace::prefer_sme();
        let iterations = (120_000_000usize / m / n / k).clamp(2, 512);
        let mut sizes = vec![64, 96, 128, 192, 256, 384, 512, 768, m];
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

#[cfg(feature = "sme")]
fn fp32_group_sweep() {
    let sme = blas_rust::sme::Sme::detect().expect("this sweep requires native SME");
    println!("m,n,k,group_columns,mode,us,gflops");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for (m, n, k) in [
        (3072, 3072, 3072),
        (4096, 4096, 4096),
        (6144, 1024, 4096),
        (1024, 6144, 4096),
    ] {
        let a: Vec<_> = (0..m * k).map(|i| (i % 17) as f32 - 8.).collect();
        let b: Vec<_> = (0..k * n).map(|i| (i % 19) as f32 - 9.).collect();
        let mut c = vec![0.; m * n];
        let mut a_scratch = vec![0.; m * k];
        let mut b_scratch = vec![0.; k * 2048];
        for group in [128, 256, 384, 512, 768, 1024] {
            let secs = median(
                || {
                    sme.mul_into_with_b_scratch(
                        m,
                        n,
                        k,
                        black_box(&a),
                        black_box(&b),
                        black_box(&mut c),
                        &mut a_scratch,
                        &mut b_scratch[..k * group],
                    )
                    .unwrap();
                },
                1,
            );
            println!(
                "{m},{n},{k},{group},serial,{:.3},{:.2}",
                secs * 1e6,
                2. * (m * n * k) as f64 / secs / 1e9
            );
            if group < n {
                let secs = median(
                    || {
                        assert!(sme
                            .try_mul_pipelined(
                                m,
                                n,
                                k,
                                black_box(&a),
                                black_box(&b),
                                black_box(&mut c),
                                &mut a_scratch,
                                &mut b_scratch[..2 * k * group],
                                &pool,
                                false
                            )
                            .unwrap());
                    },
                    1,
                );
                println!(
                    "{m},{n},{k},{group},pipeline,{:.3},{:.2}",
                    secs * 1e6,
                    2. * (m * n * k) as f64 / secs / 1e9
                );
            }
        }
    }
}

fn main() {
    #[cfg(feature = "sme")]
    if std::env::args().nth(1).as_deref() == Some("--fp32-group-sweep") {
        fp32_group_sweep();
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("--fp64-block-sweep") {
        fp64_block_sweep();
        return;
    }
    let (mut native_only, mut large, mut reverse) = (false, false, false);
    let counts: Vec<NonZeroUsize> = std::env::args()
        .skip(1)
        .filter_map(|arg| match arg.as_str() {
            "--native-only" => {
                native_only = true;
                None
            }
            "--large" => {
                large = true;
                None
            }
            "--reverse" => {
                reverse = true;
                None
            }
            _ => Some(arg.parse().expect("positive thread count")),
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
        if large {
            for (m, n, k) in [
                (2048, 2048, 2048),
                (3072, 3072, 3072),
                (4096, 4096, 4096),
                (6144, 1024, 4096),
                (1024, 6144, 4096),
            ] {
                sgemm(m, n, k, threads, native_only, true, reverse);
                dgemm(m, n, k, threads, native_only, true, reverse);
            }
            continue;
        }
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
            sgemm(m, n, k, threads, native_only, false, reverse);
            dgemm(m, n, k, threads, native_only, false, reverse);
        }
        if native_only {
            for (m, n, k) in [(2048, 2048, 2048), (1025, 1009, 997)] {
                sgemm(m, n, k, threads, true, false, reverse);
                dgemm(m, n, k, threads, true, false, reverse);
            }
        }
    }
}
