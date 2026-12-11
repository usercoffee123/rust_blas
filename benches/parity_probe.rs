//! Focused OpenBLAS parity probes. See experiments/performance/README.md.
use blas_rust::prelude::*;
use blas_rust::{sme::Sme, Complex64, GemmBackend, GemvBackend, Strided};
use std::hint::black_box;
use std::time::{Duration, Instant};

#[link(name = "openblas")]
extern "C" {
    fn openblas_set_num_threads(n: i32);
    fn openblas_get_config() -> *const std::ffi::c_char;
    fn cblas_ddot(n: i32, x: *const f64, ix: i32, y: *const f64, iy: i32) -> f64;
    fn cblas_dgemv(
        layout: i32,
        trans: i32,
        m: i32,
        n: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        x: *const f64,
        ix: i32,
        beta: f64,
        y: *mut f64,
        iy: i32,
    );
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
    fn cblas_zgemm(
        layout: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const Complex64,
        a: *const Complex64,
        lda: i32,
        b: *const Complex64,
        ldb: i32,
        beta: *const Complex64,
        c: *mut Complex64,
        ldc: i32,
    );
}

const ROW: i32 = 101;
const NO: i32 = 111;
const TR: i32 = 112;

struct Run {
    filters: Vec<String>,
    reverse: bool,
    samples: usize,
    duration: Duration,
}

impl Run {
    fn includes(&self, name: &str) -> bool {
        self.filters.iter().all(|s| name.contains(s))
    }

    fn selected(&self, case: &str, backends: &[&str]) -> bool {
        backends
            .iter()
            .any(|b| self.includes(&format!("{case},{b}")))
    }

    fn measure(&self, case: &str, backends: &[&str], mut f: impl FnMut(&str, usize)) {
        let mut stats = vec![Vec::new(); backends.len()];
        for sample in 0..self.samples {
            for it in 0..backends.len() {
                let idx = if self.reverse ^ (sample % 2 == 1) {
                    backends.len() - 1 - it
                } else {
                    it
                };
                let backend = backends[idx];
                if !self.includes(&format!("{case},{backend}")) {
                    continue;
                }
                f(backend, 0);
                let start = Instant::now();
                let mut calls = 0;
                let elapsed = loop {
                    f(backend, calls);
                    calls += 1;
                    // Avoid calling Instant on every tiny invocation.
                    if (case.starts_with("ddot") && calls % 16 == 0) || !case.starts_with("ddot") {
                        let elapsed = start.elapsed();
                        if elapsed >= self.duration {
                            break elapsed;
                        }
                    }
                };
                stats[idx].push(elapsed.as_secs_f64() * 1e6 / calls as f64);
            }
        }
        for (backend, samples) in backends.iter().zip(&mut stats) {
            if !samples.is_empty() {
                samples.sort_unstable_by(f64::total_cmp);
                println!(
                    "{case},{backend},{:.4},{:.4},{:.4}",
                    samples[samples.len() / 2],
                    samples[0],
                    samples[samples.len() - 1]
                );
            }
        }
    }
}

fn dyadic(i: usize) -> f64 {
    ((i.wrapping_mul(11) % 19) as f64 - 9.) / 8.
}

fn dot(run: &Run, n: usize, inc: i32) {
    let case = format!("ddot-n{n}-inc{inc}");
    let names: &[_] = if inc == 1 {
        &["slice", "strided", "openblas"]
    } else {
        &["strided", "openblas"]
    };
    if !run.selected(&case, names) {
        return;
    }
    let last = (n - 1) * inc.unsigned_abs() as usize;
    let x = (0..=last).map(dyadic).collect::<Vec<_>>();
    let y = (0..=last).map(|i| dyadic(i + 7)).collect::<Vec<_>>();
    let start = if inc < 0 { last } else { 0 };
    let sx = Strided::new(&x, start, inc as isize, n).unwrap();
    let sy = Strided::new(&y, start, inc as isize, n).unwrap();
    let ob = || unsafe { cblas_ddot(n as i32, x.as_ptr(), inc, y.as_ptr(), inc) };
    assert_eq!(sx.dot(&sy).unwrap(), ob());
    run.measure(&case, names, |backend, _| {
        black_box(match backend {
            "openblas" => ob(),
            "slice" => black_box(x.as_slice())
                .dot(black_box(y.as_slice()))
                .unwrap(),
            _ => black_box(&sx).dot(black_box(&sy)).unwrap(),
        });
    });
}

fn gemv(run: &Run, m: usize, n: usize, lda: usize, buffers: usize, trans: bool) {
    let op = if trans { "T" } else { "N" };
    let case = if m == n {
        format!("dgemv-{op}-n{n}-lda{lda}-buffers{buffers}")
    } else {
        format!("dgemv-{op}-m{m}x{n}-lda{lda}-buffers{buffers}")
    };
    if !run.selected(&case, &["portable", "sme2", "sme2-fallback", "openblas"]) {
        return;
    }
    let a: Vec<Vec<f64>> = (0..buffers)
        .map(|b| (0..(m - 1) * lda + n).map(|i| dyadic(i + b)).collect())
        .collect();
    let (out, inner) = if trans { (n, m) } else { (m, n) };
    let x: Vec<_> = (0..inner).map(dyadic).collect();
    let mut y = vec![0.; out];
    let mut z = y.clone();
    let opts = GemvOptions {
        op: if trans {
            Transpose::Transpose
        } else {
            Transpose::None
        },
        ..Default::default()
    };
    let ob = |a: &[f64], y: &mut [f64]| unsafe {
        cblas_dgemv(
            ROW,
            if trans { TR } else { NO },
            m as i32,
            n as i32,
            1.,
            a.as_ptr(),
            lda as i32,
            x.as_ptr(),
            1,
            0.,
            y.as_mut_ptr(),
            1,
        )
    };
    let view = |a| MatrixRef::with_stride(a, m, n, lda).unwrap();
    ob(&a[0], &mut z);
    view(&a[0]).mul_vec_into_with(&x, &mut y, opts).unwrap();
    assert_eq!(y, z);
    let sme = Sme::detect();
    let actual = view(&a[0])
        .mul_vec_into_with_sme(&x, &mut y, opts, sme.as_ref())
        .unwrap()
        == GemvBackend::Sme2;
    assert_eq!(y, z);
    let native = if actual { "sme2" } else { "sme2-fallback" };
    run.measure(&case, &["portable", native, "openblas"], |backend, i| {
        let a = black_box(a[i % buffers].as_slice());
        match backend {
            "openblas" => ob(a, &mut y),
            "portable" => view(a).mul_vec_into_with(&x, &mut y, opts).unwrap(),
            _ => {
                black_box(
                    view(a)
                        .mul_vec_into_with_sme(&x, &mut y, opts, sme.as_ref())
                        .unwrap(),
                );
            }
        }
        black_box(&y);
    });
}

fn zgemm(run: &Run, n: usize, trans: bool) {
    let case = format!("zgemm-{}-n{n}", if trans { "TT" } else { "NN" });
    let names = ["portable", "openblas"];
    if !run.selected(&case, &names) {
        return;
    }
    let a: Vec<_> = (0..n * n)
        .map(|i| Complex64::new(dyadic(i), dyadic(i + 9)))
        .collect();
    let b: Vec<_> = (0..n * n)
        .map(|i| Complex64::new(dyadic(i + 3), dyadic(i + 6)))
        .collect();
    let zero = Complex64::new(0., 0.);
    let one = Complex64::new(1., 0.);
    let mut c = vec![zero; n * n];
    let mut z = c.clone();
    let av = MatrixRef::new(&a, n, n).unwrap();
    let bv = MatrixRef::new(&b, n, n).unwrap();
    let op = if trans {
        Transpose::Transpose
    } else {
        Transpose::None
    };
    let abi = if trans { TR } else { NO };
    let rust = |c: &mut [Complex64]| {
        av.mul_mat_into_with(
            bv,
            c,
            GemmOptions {
                op_a: op,
                op_b: op,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let ob = |c: &mut [Complex64]| unsafe {
        cblas_zgemm(
            ROW,
            abi,
            abi,
            n as i32,
            n as i32,
            n as i32,
            &one,
            a.as_ptr(),
            n as i32,
            b.as_ptr(),
            n as i32,
            &zero,
            c.as_mut_ptr(),
            n as i32,
        )
    };
    rust(&mut c);
    ob(&mut z);
    assert_eq!(c, z);
    run.measure(&case, &names, |backend, _| {
        if backend == "portable" {
            rust(black_box(&mut c));
        } else {
            ob(black_box(&mut c));
        }
    });
}

fn dgemm(run: &Run, m: usize, n: usize, k: usize, ldb: usize, trans: bool, scaled: bool) {
    let case = format!(
        "dgemm-{}-{m}x{n}x{k}-ldb{ldb}-{}",
        if trans { "TT" } else { "NN" },
        if scaled { "scaled" } else { "overwrite" }
    );
    let names = ["native", "openblas"];
    if !run.selected(&case, &names) {
        return;
    }
    let lda = if trans { m + 5 } else { k };
    let ldc = if trans { n + 7 } else { n };
    let a: Vec<_> = (0..(if trans { k } else { m }) * lda).map(dyadic).collect();
    let b: Vec<_> = (0..(if trans { n } else { k }) * ldb)
        .map(|i| dyadic(i + 3))
        .collect();
    let mut c = vec![0.375; m * ldc];
    let mut z = c.clone();
    let av = if trans {
        MatrixRef::with_stride(&a, k, m, lda)
    } else {
        MatrixRef::new(&a, m, k)
    }
    .unwrap();
    let bv = if trans {
        MatrixRef::with_stride(&b, n, k, ldb)
    } else {
        MatrixRef::with_stride(&b, k, n, ldb)
    }
    .unwrap();
    let op = if trans {
        Transpose::Transpose
    } else {
        Transpose::None
    };
    let abi = if trans { TR } else { NO };
    let (alpha, beta) = if scaled { (0.75, -0.25) } else { (1., 0.) };
    let mut ws = GemmWorkspace::prefer_sme();
    let mut rust = |c: &mut [f64]| {
        let out = MatrixMut::with_stride(c, m, n, ldc).unwrap();
        assert_eq!(
            ws.mul_mat_into_with(
                av,
                bv,
                out,
                GemmOptions {
                    op_a: op,
                    op_b: op,
                    alpha,
                    beta,
                    ..Default::default()
                }
            )
            .unwrap(),
            GemmBackend::Sme
        );
    };
    let ob = |c: &mut [f64]| unsafe {
        cblas_dgemm(
            ROW,
            abi,
            abi,
            m as i32,
            n as i32,
            k as i32,
            alpha,
            a.as_ptr(),
            lda as i32,
            b.as_ptr(),
            ldb as i32,
            beta,
            c.as_mut_ptr(),
            ldc as i32,
        )
    };
    rust(&mut c);
    ob(&mut z);
    assert_eq!(c, z);
    run.measure(&case, &names, |backend, _| {
        if backend == "native" {
            rust(black_box(&mut c));
        } else {
            ob(black_box(&mut z));
        }
    });
}

fn main() {
    let mut filters = Vec::new();
    let mut reverse = false;
    let mut duration = Duration::from_millis(85);
    let mut samples = 5;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--only" => filters.push(args.next().expect("filter substring")),
            "--reverse" => reverse = true,
            "--ms" => duration = Duration::from_millis(args.next().unwrap().parse().unwrap()),
            "--samples" => {
                samples = args.next().unwrap().parse().unwrap();
                assert!(samples > 0);
            }
            "--bench" => {}
            _ => panic!("unknown flag {arg}"),
        }
    }
    let run = Run {
        filters,
        reverse,
        samples,
        duration,
    };
    unsafe {
        openblas_set_num_threads(1);
        eprintln!(
            "{}",
            std::ffi::CStr::from_ptr(openblas_get_config()).to_string_lossy()
        );
    }
    println!("case,backend,median_us,min_us,max_us");
    for n in [512, 4096] {
        for inc in [1, -1, 2, 16, 2047, 2048, 2049] {
            dot(&run, n, inc);
        }
    }
    for (n, lda, buffers) in [
        (1024, 1024, 1),
        (1024, 1024, 8),
        (1024, 2047, 1),
        (1024, 2048, 1),
        (1024, 2049, 1),
        (2048, 2048, 1),
        (2048, 2048, 4),
    ] {
        for trans in [false, true] {
            gemv(&run, n, n, lda, buffers, trans);
        }
    }
    for (m, n, lda) in [
        (32, 32, 32),
        (64, 64, 64),
        (128, 128, 128),
        (256, 256, 256),
        (512, 512, 512),
        (768, 768, 768),
        (1536, 1536, 1536),
        (1025, 1027, 1031),
        (128, 1024, 1024),
        (1024, 128, 128),
        (512, 47, 49),
        (512, 48, 49),
        (512, 49, 49),
        (128, 127, 131),
        (128, 128, 131),
        (128, 129, 131),
        (129, 255, 263),
        (129, 256, 263),
        (129, 257, 263),
    ] {
        gemv(&run, m, n, lda, 1, false);
    }
    for n in [512, 513] {
        for trans in [false, true] {
            zgemm(&run, n, trans);
        }
    }
    for k in [64, 512] {
        for scaled in [false, true] {
            dgemm(&run, 512, 512, k, k + 3, true, scaled);
        }
    }
    for ldb in [1024, 1032] {
        dgemm(&run, 6144, 1024, 4096, ldb, false, false);
    }
}
