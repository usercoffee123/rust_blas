use blas_rust::level2::{gbmv, gemv, ger, hemv, symv, trmv, trsv};
use blas_rust::{Complex64, Diagonal, MatrixMut, MatrixRef, Transpose, Triangle};
use std::hint::black_box;
use std::time::{Duration, Instant};

#[cfg(feature = "openblas-bench")]
#[link(name = "openblas")]
extern "C" {
    fn openblas_set_num_threads(threads: i32);
    fn openblas_get_config() -> *const std::ffi::c_char;
}

#[cfg(any(feature = "openblas-bench", feature = "reference-blas"))]
mod cblas {
    use blas_rust::Complex64;
    use std::ffi::c_int;

    pub const ROW_MAJOR: c_int = 101;
    pub const NO_TRANS: c_int = 111;
    pub const TRANS: c_int = 112;
    pub const UPPER: c_int = 121;
    pub const NON_UNIT: c_int = 131;

    extern "C" {
        pub fn cblas_sgemv(
            layout: c_int,
            trans: c_int,
            m: c_int,
            n: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            x: *const f32,
            incx: c_int,
            beta: f32,
            y: *mut f32,
            incy: c_int,
        );
        pub fn cblas_dgemv(
            layout: c_int,
            trans: c_int,
            m: c_int,
            n: c_int,
            alpha: f64,
            a: *const f64,
            lda: c_int,
            x: *const f64,
            incx: c_int,
            beta: f64,
            y: *mut f64,
            incy: c_int,
        );
        pub fn cblas_dgbmv(
            layout: c_int,
            trans: c_int,
            m: c_int,
            n: c_int,
            kl: c_int,
            ku: c_int,
            alpha: f64,
            a: *const f64,
            lda: c_int,
            x: *const f64,
            incx: c_int,
            beta: f64,
            y: *mut f64,
            incy: c_int,
        );
        pub fn cblas_dsymv(
            layout: c_int,
            uplo: c_int,
            n: c_int,
            alpha: f64,
            a: *const f64,
            lda: c_int,
            x: *const f64,
            incx: c_int,
            beta: f64,
            y: *mut f64,
            incy: c_int,
        );
        pub fn cblas_zhemv(
            layout: c_int,
            uplo: c_int,
            n: c_int,
            alpha: *const Complex64,
            a: *const Complex64,
            lda: c_int,
            x: *const Complex64,
            incx: c_int,
            beta: *const Complex64,
            y: *mut Complex64,
            incy: c_int,
        );
        pub fn cblas_dtrmv(
            layout: c_int,
            uplo: c_int,
            trans: c_int,
            diag: c_int,
            n: c_int,
            a: *const f64,
            lda: c_int,
            x: *mut f64,
            incx: c_int,
        );
        pub fn cblas_dtrsv(
            layout: c_int,
            uplo: c_int,
            trans: c_int,
            diag: c_int,
            n: c_int,
            a: *const f64,
            lda: c_int,
            x: *mut f64,
            incx: c_int,
        );
        pub fn cblas_dger(
            layout: c_int,
            m: c_int,
            n: c_int,
            alpha: f64,
            x: *const f64,
            incx: c_int,
            y: *const f64,
            incy: c_int,
            a: *mut f64,
            lda: c_int,
        );
    }
}

#[cfg(any(feature = "openblas-bench", feature = "reference-blas"))]
use cblas::*;

fn measure(iterations: usize, mut op: impl FnMut()) -> Duration {
    for _ in 0..3 {
        op();
    }
    let mut samples = [Duration::ZERO; 3];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..iterations {
            op();
        }
        *sample = start.elapsed();
    }
    samples.sort_unstable();
    samples[1]
}

fn report(name: &str, iterations: usize, rust: Duration, backend: Option<Duration>) {
    let rust_ns = rust.as_secs_f64() * 1e9 / iterations as f64;
    print!("{name:>7}: Rust {rust_ns:10.1} ns/call");
    if let Some(backend) = backend {
        let blas_ns = backend.as_secs_f64() * 1e9 / iterations as f64;
        print!(" | BLAS {blas_ns:10.1} ns/call | {:.2}x", rust_ns / blas_ns);
    }
    println!();
}

macro_rules! bench {
    ($name:literal, $reps:expr, $rust:expr, $blas:expr) => {{
        let rust = measure($reps, $rust);
        #[cfg(any(feature = "openblas-bench", feature = "reference-blas"))]
        let backend = Some(measure($reps, $blas));
        #[cfg(not(any(feature = "openblas-bench", feature = "reference-blas")))]
        let backend = None;
        report($name, $reps, rust, backend);
    }};
}

fn main() {
    #[cfg(feature = "openblas-bench")]
    unsafe {
        openblas_set_num_threads(1);
        println!(
            "Rust BLAS-2 vs {} (single-threaded; median of 3 samples)",
            std::ffi::CStr::from_ptr(openblas_get_config()).to_string_lossy()
        );
    }
    #[cfg(all(feature = "reference-blas", not(feature = "openblas-bench")))]
    println!("Rust BLAS-2 vs vendored Reference-LAPACK CBLAS (median of 3 samples)");
    #[cfg(not(any(feature = "openblas-bench", feature = "reference-blas")))]
    println!("Rust BLAS-2 (median of 3 samples)");

    for n in [32_usize, 128, 512, 1024] {
        #[cfg(any(feature = "openblas-bench", feature = "reference-blas"))]
        let ni = n as std::ffi::c_int;
        let reps = (8_000_000 / (n * n)).clamp(8, 4096);
        println!("\nsize={n}x{n}, iterations={reps}");

        let values: Vec<f64> = (0..n * n).map(|i| (i % 31) as f64 / 31.0).collect();
        let single: Vec<f32> = values.iter().map(|&v| v as f32).collect();
        let a = MatrixRef::new(&values, n, n).unwrap();
        let a32 = MatrixRef::new(&single, n, n).unwrap();
        let x: Vec<f64> = (0..n).map(|i| (i % 17) as f64 / 17.0).collect();
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let mut y = vec![0.0; n];
        let mut y32 = vec![0.0; n];
        #[cfg(any(feature = "openblas-bench", feature = "reference-blas"))]
        let (mut by, mut by32) = (y.clone(), y32.clone());

        bench!(
            "sgemv",
            reps,
            || gemv(
                Transpose::None,
                0.5,
                black_box(a32),
                black_box(&x32),
                0.0,
                black_box(&mut y32)
            )
            .unwrap(),
            || unsafe {
                cblas_sgemv(
                    ROW_MAJOR,
                    NO_TRANS,
                    ni,
                    ni,
                    0.5,
                    single.as_ptr(),
                    ni,
                    x32.as_ptr(),
                    1,
                    0.0,
                    by32.as_mut_ptr(),
                    1,
                )
            }
        );
        bench!(
            "dgemv",
            reps,
            || gemv(
                Transpose::None,
                0.5,
                black_box(a),
                black_box(&x),
                0.0,
                black_box(&mut y)
            )
            .unwrap(),
            || unsafe {
                cblas_dgemv(
                    ROW_MAJOR,
                    NO_TRANS,
                    ni,
                    ni,
                    0.5,
                    values.as_ptr(),
                    ni,
                    x.as_ptr(),
                    1,
                    0.0,
                    by.as_mut_ptr(),
                    1,
                )
            }
        );

        bench!(
            "dgemv-t",
            reps,
            || gemv(
                Transpose::Transpose,
                0.5,
                black_box(a),
                black_box(&x),
                0.0,
                black_box(&mut y)
            )
            .unwrap(),
            || unsafe {
                cblas_dgemv(
                    ROW_MAJOR,
                    TRANS,
                    ni,
                    ni,
                    0.5,
                    values.as_ptr(),
                    ni,
                    x.as_ptr(),
                    1,
                    0.0,
                    by.as_mut_ptr(),
                    1,
                )
            }
        );

        let (kl, ku) = (3, 5);
        let width = kl + ku + 1;
        let band: Vec<f64> = (0..n * width).map(|i| (i % 19) as f64 / 19.0).collect();
        let ab = MatrixRef::new(&band, n, width).unwrap();
        bench!(
            "dgbmv",
            reps,
            || gbmv(
                Transpose::None,
                0.5,
                black_box(ab),
                n,
                kl,
                ku,
                black_box(&x),
                0.0,
                black_box(&mut y)
            )
            .unwrap(),
            || unsafe {
                cblas_dgbmv(
                    ROW_MAJOR,
                    NO_TRANS,
                    ni,
                    ni,
                    kl as i32,
                    ku as i32,
                    0.5,
                    band.as_ptr(),
                    width as i32,
                    x.as_ptr(),
                    1,
                    0.0,
                    by.as_mut_ptr(),
                    1,
                )
            }
        );
        bench!(
            "dsymv",
            reps,
            || symv(
                Triangle::Upper,
                0.5,
                black_box(a),
                black_box(&x),
                0.0,
                black_box(&mut y)
            )
            .unwrap(),
            || unsafe {
                cblas_dsymv(
                    ROW_MAJOR,
                    UPPER,
                    ni,
                    0.5,
                    values.as_ptr(),
                    ni,
                    x.as_ptr(),
                    1,
                    0.0,
                    by.as_mut_ptr(),
                    1,
                )
            }
        );
        let zv: Vec<_> = values
            .iter()
            .enumerate()
            .map(|(i, &v)| Complex64::new(v, (i % 13) as f64 / 13.0))
            .collect();
        let zx: Vec<_> = x.iter().map(|&v| Complex64::new(v, v * 0.5)).collect();
        let za = MatrixRef::new(&zv, n, n).unwrap();
        let mut zy = vec![Complex64::new(0., 0.); n];
        #[cfg(any(feature = "openblas-bench", feature = "reference-blas"))]
        let mut bzy = zy.clone();
        let (alpha, beta) = (Complex64::new(0.5, 0.25), Complex64::new(0., 0.));
        bench!(
            "zhemv",
            reps,
            || hemv(
                Triangle::Upper,
                alpha,
                black_box(za),
                black_box(&zx),
                beta,
                black_box(&mut zy)
            )
            .unwrap(),
            || unsafe {
                cblas_zhemv(
                    ROW_MAJOR,
                    UPPER,
                    ni,
                    &alpha,
                    zv.as_ptr(),
                    ni,
                    zx.as_ptr(),
                    1,
                    &beta,
                    bzy.as_mut_ptr(),
                    1,
                )
            }
        );

        // Keep repeatedly mutated vectors finite without timing a reset.
        let diag: Vec<f64> = values
            .iter()
            .enumerate()
            .map(|(i, &v)| if i % (n + 1) == 0 { 1.0 } else { v * 1e-8 })
            .collect();
        let at = MatrixRef::new(&diag, n, n).unwrap();
        let mut tx = x.clone();
        #[cfg(any(feature = "openblas-bench", feature = "reference-blas"))]
        let mut btx = tx.clone();
        bench!(
            "dtrmv",
            reps,
            || trmv(
                Triangle::Upper,
                Transpose::None,
                Diagonal::NonUnit,
                black_box(at),
                black_box(&mut tx)
            )
            .unwrap(),
            || unsafe {
                cblas_dtrmv(
                    ROW_MAJOR,
                    UPPER,
                    NO_TRANS,
                    NON_UNIT,
                    ni,
                    diag.as_ptr(),
                    ni,
                    btx.as_mut_ptr(),
                    1,
                )
            }
        );
        bench!(
            "dtrsv",
            reps,
            || trsv(
                Triangle::Upper,
                Transpose::None,
                Diagonal::NonUnit,
                black_box(at),
                black_box(&mut tx)
            )
            .unwrap(),
            || unsafe {
                cblas_dtrsv(
                    ROW_MAJOR,
                    UPPER,
                    NO_TRANS,
                    NON_UNIT,
                    ni,
                    diag.as_ptr(),
                    ni,
                    btx.as_mut_ptr(),
                    1,
                )
            }
        );

        let mut outer = vec![0.0; n * n];
        #[cfg(any(feature = "openblas-bench", feature = "reference-blas"))]
        let mut bouter = outer.clone();
        bench!(
            "dger",
            reps,
            || ger(
                0.001,
                black_box(&x),
                black_box(&x),
                MatrixMut::new(black_box(&mut outer), n, n).unwrap()
            )
            .unwrap(),
            || unsafe {
                cblas_dger(
                    ROW_MAJOR,
                    ni,
                    ni,
                    0.001,
                    x.as_ptr(),
                    1,
                    x.as_ptr(),
                    1,
                    bouter.as_mut_ptr(),
                    ni,
                )
            }
        );
    }
}
