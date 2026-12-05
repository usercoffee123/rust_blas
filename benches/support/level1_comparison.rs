use blas_rust::prelude::*;
use blas_rust::rotation::{self, ModifiedRotation};
use std::ffi::c_void;
#[cfg(feature = "openblas-bench")]
use std::ffi::{c_char, CStr};
use std::hint::black_box;
use std::time::{Duration, Instant};

#[cfg(feature = "openblas-bench")]
const BACKEND_NAME: &str = "OpenBLAS";
#[cfg(not(feature = "openblas-bench"))]
const BACKEND_NAME: &str = "Reference";

#[cfg(feature = "openblas-bench")]
#[link(name = "openblas")]
extern "C" {
    fn openblas_set_num_threads(num_threads: i32);
    fn openblas_get_config() -> *const c_char;
}

extern "C" {
    fn cblas_saxpy(n: i32, alpha: f32, x: *const f32, inc_x: i32, y: *mut f32, inc_y: i32);
    fn cblas_daxpy(n: i32, alpha: f64, x: *const f64, inc_x: i32, y: *mut f64, inc_y: i32);
    fn cblas_scopy(n: i32, x: *const f32, inc_x: i32, y: *mut f32, inc_y: i32);
    fn cblas_dcopy(n: i32, x: *const f64, inc_x: i32, y: *mut f64, inc_y: i32);
    fn cblas_sswap(n: i32, x: *mut f32, inc_x: i32, y: *mut f32, inc_y: i32);
    fn cblas_dswap(n: i32, x: *mut f64, inc_x: i32, y: *mut f64, inc_y: i32);
    fn cblas_sscal(n: i32, alpha: f32, x: *mut f32, inc_x: i32);
    fn cblas_dscal(n: i32, alpha: f64, x: *mut f64, inc_x: i32);
    fn cblas_sdot(n: i32, x: *const f32, inc_x: i32, y: *const f32, inc_y: i32) -> f32;
    fn cblas_ddot(n: i32, x: *const f64, inc_x: i32, y: *const f64, inc_y: i32) -> f64;
    fn cblas_sasum(n: i32, x: *const f32, inc_x: i32) -> f32;
    fn cblas_dasum(n: i32, x: *const f64, inc_x: i32) -> f64;
    fn cblas_snrm2(n: i32, x: *const f32, inc_x: i32) -> f32;
    fn cblas_dnrm2(n: i32, x: *const f64, inc_x: i32) -> f64;
    fn cblas_isamax(n: i32, x: *const f32, inc_x: i32) -> usize;
    fn cblas_idamax(n: i32, x: *const f64, inc_x: i32) -> usize;
    fn cblas_srot(n: i32, x: *mut f32, inc_x: i32, y: *mut f32, inc_y: i32, c: f32, s: f32);
    fn cblas_drot(n: i32, x: *mut f64, inc_x: i32, y: *mut f64, inc_y: i32, c: f64, s: f64);
    fn cblas_srotg(a: *mut f32, b: *mut f32, c: *mut f32, s: *mut f32);
    fn cblas_drotg(a: *mut f64, b: *mut f64, c: *mut f64, s: *mut f64);
    fn cblas_srotm(n: i32, x: *mut f32, inc_x: i32, y: *mut f32, inc_y: i32, p: *const f32);
    fn cblas_drotm(n: i32, x: *mut f64, inc_x: i32, y: *mut f64, inc_y: i32, p: *const f64);
    fn cblas_srotmg(d1: *mut f32, d2: *mut f32, x1: *mut f32, y1: f32, p: *mut f32);
    fn cblas_drotmg(d1: *mut f64, d2: *mut f64, x1: *mut f64, y1: f64, p: *mut f64);
    fn cblas_sdsdot(n: i32, alpha: f32, x: *const f32, ix: i32, y: *const f32, iy: i32) -> f32;
    fn cblas_dsdot(n: i32, x: *const f32, ix: i32, y: *const f32, iy: i32) -> f64;

    fn cblas_caxpy(n: i32, a: *const c_void, x: *const c_void, ix: i32, y: *mut c_void, iy: i32);
    fn cblas_zaxpy(n: i32, a: *const c_void, x: *const c_void, ix: i32, y: *mut c_void, iy: i32);
    fn cblas_ccopy(n: i32, x: *const c_void, ix: i32, y: *mut c_void, iy: i32);
    fn cblas_zcopy(n: i32, x: *const c_void, ix: i32, y: *mut c_void, iy: i32);
    fn cblas_cswap(n: i32, x: *mut c_void, ix: i32, y: *mut c_void, iy: i32);
    fn cblas_zswap(n: i32, x: *mut c_void, ix: i32, y: *mut c_void, iy: i32);
    fn cblas_cscal(n: i32, a: *const c_void, x: *mut c_void, ix: i32);
    fn cblas_zscal(n: i32, a: *const c_void, x: *mut c_void, ix: i32);
    fn cblas_csscal(n: i32, a: f32, x: *mut c_void, ix: i32);
    fn cblas_zdscal(n: i32, a: f64, x: *mut c_void, ix: i32);
    fn cblas_cdotu_sub(
        n: i32,
        x: *const c_void,
        ix: i32,
        y: *const c_void,
        iy: i32,
        r: *mut c_void,
    );
    fn cblas_cdotc_sub(
        n: i32,
        x: *const c_void,
        ix: i32,
        y: *const c_void,
        iy: i32,
        r: *mut c_void,
    );
    fn cblas_zdotu_sub(
        n: i32,
        x: *const c_void,
        ix: i32,
        y: *const c_void,
        iy: i32,
        r: *mut c_void,
    );
    fn cblas_zdotc_sub(
        n: i32,
        x: *const c_void,
        ix: i32,
        y: *const c_void,
        iy: i32,
        r: *mut c_void,
    );
    fn cblas_scasum(n: i32, x: *const c_void, ix: i32) -> f32;
    fn cblas_dzasum(n: i32, x: *const c_void, ix: i32) -> f64;
    fn cblas_scnrm2(n: i32, x: *const c_void, ix: i32) -> f32;
    fn cblas_dznrm2(n: i32, x: *const c_void, ix: i32) -> f64;
    fn cblas_icamax(n: i32, x: *const c_void, ix: i32) -> usize;
    fn cblas_izamax(n: i32, x: *const c_void, ix: i32) -> usize;
    fn cblas_csrot(n: i32, x: *mut c_void, ix: i32, y: *mut c_void, iy: i32, c: f32, s: f32);
    fn cblas_zdrot(n: i32, x: *mut c_void, ix: i32, y: *mut c_void, iy: i32, c: f64, s: f64);
    fn cblas_crotg(a: *mut c_void, b: *mut c_void, c: *mut f32, s: *mut c_void);
    fn cblas_zrotg(a: *mut c_void, b: *mut c_void, c: *mut f64, s: *mut c_void);
}

#[path = "sizes.rs"]
mod sizes;

fn measure<R>(mut operation: impl FnMut() -> R, iterations: usize) -> Duration {
    for _ in 0..3 {
        black_box(operation());
    }
    let mut samples = [Duration::ZERO; 3];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..iterations {
            black_box(operation());
        }
        *sample = start.elapsed();
    }
    samples.sort_unstable();
    samples[1]
}

fn compare<R, S>(
    name: &str,
    len: usize,
    iterations: usize,
    rust: impl FnMut() -> R,
    backend: impl FnMut() -> S,
) {
    let rust_time = measure(rust, iterations);
    let backend_time = measure(backend, iterations);
    let rust_ns = rust_time.as_secs_f64() * 1e9 / (iterations * len) as f64;
    let backend_ns = backend_time.as_secs_f64() * 1e9 / (iterations * len) as f64;
    println!(
        "{name:>18}: Rust {rust_ns:8.3} ns/element | {BACKEND_NAME} {backend_ns:8.3} | {:.2}x",
        rust_time.as_secs_f64() / backend_time.as_secs_f64()
    );
}

macro_rules! real_suite {
    ($tag:literal, $length:ident, $runs:ident, $ty:ty, $axpy:ident, $copy:ident, $swap:ident, $scal:ident,
     $dot:ident, $asum:ident, $nrm2:ident, $iamax:ident, $rot:ident, $rotg:ident, $rotm:ident, $rotmg:ident) => {{
        let x: Vec<$ty> = (0..$length).map(|i| (i % 31) as $ty / 31.0).collect();
        let y: Vec<$ty> = (0..$length)
            .map(|i| 0.25 + (i % 17) as $ty / 17.0)
            .collect();
        let mut rust_out = vec![0.5 as $ty; $length];
        let mut reference_out = rust_out.clone();
        let n = i32::try_from($length).expect("benchmark length fits CBLAS integer");

        compare(
            concat!($tag, " axpy"),
            $length,
            $runs,
            || {
                black_box(rust_out.as_mut_slice())
                    .add_scaled(0.001, black_box(x.as_slice()))
                    .unwrap()
            },
            || unsafe { $axpy(n, 0.001, x.as_ptr(), 1, reference_out.as_mut_ptr(), 1) },
        );
        compare(
            concat!($tag, " copy"),
            $length,
            $runs,
            || black_box(rust_out.as_mut_slice()).copy_from_slice(black_box(x.as_slice())),
            || unsafe { $copy(n, x.as_ptr(), 1, reference_out.as_mut_ptr(), 1) },
        );
        let mut swap_x = x.clone();
        let mut swap_y = y.clone();
        let mut reference_swap_x = x.clone();
        let mut reference_swap_y = y.clone();
        compare(
            concat!($tag, " swap"),
            $length,
            $runs,
            || {
                black_box(swap_x.as_mut_slice())
                    .swap_with(black_box(swap_y.as_mut_slice()))
                    .unwrap()
            },
            || unsafe {
                $swap(
                    n,
                    reference_swap_x.as_mut_ptr(),
                    1,
                    reference_swap_y.as_mut_ptr(),
                    1,
                )
            },
        );
        compare(
            concat!($tag, " scal"),
            $length,
            $runs,
            || black_box(rust_out.as_mut_slice()).scale(0.999 as $ty),
            || unsafe { $scal(n, 0.999, reference_out.as_mut_ptr(), 1) },
        );
        compare(
            concat!($tag, " dot"),
            $length,
            $runs,
            || {
                black_box(
                    black_box(x.as_slice())
                        .dot(black_box(y.as_slice()))
                        .unwrap(),
                )
            },
            || black_box(unsafe { $dot(n, x.as_ptr(), 1, y.as_ptr(), 1) }),
        );
        compare(
            concat!($tag, " asum"),
            $length,
            $runs,
            || black_box(black_box(x.as_slice()).abs_sum()),
            || black_box(unsafe { $asum(n, x.as_ptr(), 1) }),
        );
        compare(
            concat!($tag, " nrm2"),
            $length,
            $runs,
            || black_box(black_box(x.as_slice()).norm()),
            || black_box(unsafe { $nrm2(n, x.as_ptr(), 1) }),
        );
        compare(
            concat!($tag, " iamax"),
            $length,
            $runs,
            || black_box(black_box(x.as_slice()).max_abs_index()),
            || black_box(unsafe { $iamax(n, x.as_ptr(), 1) }),
        );

        let mut rx = x.clone();
        let mut ry = y.clone();
        let mut reference_rx = x.clone();
        let mut reference_ry = y.clone();
        compare(
            concat!($tag, " rot"),
            $length,
            $runs,
            || {
                rotation::rotate(
                    0.8,
                    0.6,
                    black_box(rx.as_mut_slice()),
                    black_box(ry.as_mut_slice()),
                )
                .unwrap()
            },
            || unsafe {
                $rot(
                    n,
                    reference_rx.as_mut_ptr(),
                    1,
                    reference_ry.as_mut_ptr(),
                    1,
                    0.8,
                    0.6,
                )
            },
        );
        compare(
            concat!($tag, " rotg"),
            1,
            $runs.max(100_000),
            || black_box(rotation::givens(3.0 as $ty, 4.0 as $ty)),
            || {
                let (mut a, mut b, mut c, mut sine) =
                    (3.0 as $ty, 4.0 as $ty, 0.0 as $ty, 0.0 as $ty);
                unsafe { $rotg(&mut a, &mut b, &mut c, &mut sine) };
                black_box((a, b, c, sine));
            },
        );

        let transform = ModifiedRotation {
            h11: 1.0 as $ty,
            h12: 0.0,
            h21: 0.0,
            h22: 1.0,
        };
        let params = [0.0 as $ty, 1.0, 0.0, 0.0, 1.0];
        let mut modified_rx = x.clone();
        let mut modified_ry = y.clone();
        let mut reference_modified_rx = x.clone();
        let mut reference_modified_ry = y.clone();
        compare(
            concat!($tag, " rotm"),
            $length,
            $runs,
            || {
                transform
                    .apply(
                        black_box(modified_rx.as_mut_slice()),
                        black_box(modified_ry.as_mut_slice()),
                    )
                    .unwrap()
            },
            || unsafe {
                $rotm(
                    n,
                    reference_modified_rx.as_mut_ptr(),
                    1,
                    reference_modified_ry.as_mut_ptr(),
                    1,
                    params.as_ptr(),
                )
            },
        );
        compare(
            concat!($tag, " rotmg"),
            1,
            $runs.max(100_000),
            || {
                black_box(rotation::modified_givens(
                    2.0 as $ty, 3.0 as $ty, 4.0 as $ty, 5.0 as $ty,
                ))
            },
            || {
                let (mut d1, mut d2, mut x1) = (2.0 as $ty, 3.0 as $ty, 4.0 as $ty);
                let mut p = [0.0 as $ty; 5];
                unsafe { $rotmg(&mut d1, &mut d2, &mut x1, 5.0, p.as_mut_ptr()) };
                black_box((d1, d2, x1, p));
            },
        );
    }};
}

macro_rules! complex_suite {
    ($tag:literal, $length:ident, $runs:ident, $complex:ty, $real:ty, $axpy:ident, $copy:ident, $swap:ident,
     $scal:ident, $real_scal_ref:ident, $dotu:ident, $dotc:ident, $asum:ident, $nrm2:ident,
     $iamax:ident, $rot:ident, $rotg:ident) => {{
        let x: Vec<$complex> = (0..$length)
            .map(|i| <$complex>::new((i % 31) as $real / 31.0, (i % 13) as $real / 13.0))
            .collect();
        let y: Vec<$complex> = (0..$length)
            .map(|i| <$complex>::new(0.25 + (i % 17) as $real / 17.0, (i % 11) as $real / 11.0))
            .collect();
        let mut rust_out = vec![<$complex>::new(0.5, 0.25); $length];
        let mut reference_out = rust_out.clone();
        let n = i32::try_from($length).expect("benchmark length fits CBLAS integer");
        let alpha = <$complex>::new(0.001, -0.0005);
        let scalar = <$complex>::new(0.999, 0.0001);

        compare(
            concat!($tag, " axpy"),
            $length,
            $runs,
            || {
                black_box(rust_out.as_mut_slice())
                    .add_scaled(alpha, black_box(x.as_slice()))
                    .unwrap()
            },
            || unsafe {
                $axpy(
                    n,
                    (&alpha as *const $complex).cast(),
                    x.as_ptr().cast(),
                    1,
                    reference_out.as_mut_ptr().cast(),
                    1,
                )
            },
        );
        compare(
            concat!($tag, " copy"),
            $length,
            $runs,
            || black_box(rust_out.as_mut_slice()).copy_from_slice(black_box(x.as_slice())),
            || unsafe {
                $copy(
                    n,
                    x.as_ptr().cast(),
                    1,
                    reference_out.as_mut_ptr().cast(),
                    1,
                )
            },
        );
        let mut sx = x.clone();
        let mut sy = y.clone();
        let mut ex = x.clone();
        let mut ey = y.clone();
        compare(
            concat!($tag, " swap"),
            $length,
            $runs,
            || {
                black_box(sx.as_mut_slice())
                    .swap_with(black_box(sy.as_mut_slice()))
                    .unwrap()
            },
            || unsafe { $swap(n, ex.as_mut_ptr().cast(), 1, ey.as_mut_ptr().cast(), 1) },
        );
        compare(
            concat!($tag, " scal"),
            $length,
            $runs,
            || black_box(rust_out.as_mut_slice()).scale(scalar),
            || unsafe {
                $scal(
                    n,
                    (&scalar as *const $complex).cast(),
                    reference_out.as_mut_ptr().cast(),
                    1,
                )
            },
        );
        compare(
            concat!($tag, " real-scal"),
            $length,
            $runs,
            || black_box(rust_out.as_mut_slice()).scale_real(0.999),
            || unsafe { $real_scal_ref(n, 0.999, reference_out.as_mut_ptr().cast(), 1) },
        );
        compare(
            concat!($tag, " dotu"),
            $length,
            $runs,
            || {
                black_box(
                    black_box(x.as_slice())
                        .dot_unconjugated(black_box(y.as_slice()))
                        .unwrap(),
                )
            },
            || {
                let mut r = <$complex>::default();
                unsafe {
                    $dotu(
                        n,
                        x.as_ptr().cast(),
                        1,
                        y.as_ptr().cast(),
                        1,
                        (&mut r as *mut $complex).cast(),
                    )
                };
                black_box(r)
            },
        );
        compare(
            concat!($tag, " dotc"),
            $length,
            $runs,
            || {
                black_box(
                    black_box(x.as_slice())
                        .dot(black_box(y.as_slice()))
                        .unwrap(),
                )
            },
            || {
                let mut r = <$complex>::default();
                unsafe {
                    $dotc(
                        n,
                        x.as_ptr().cast(),
                        1,
                        y.as_ptr().cast(),
                        1,
                        (&mut r as *mut $complex).cast(),
                    )
                };
                black_box(r)
            },
        );
        compare(
            concat!($tag, " asum"),
            $length,
            $runs,
            || black_box(black_box(x.as_slice()).abs_sum()),
            || black_box(unsafe { $asum(n, x.as_ptr().cast(), 1) }),
        );
        compare(
            concat!($tag, " nrm2"),
            $length,
            $runs,
            || black_box(black_box(x.as_slice()).norm()),
            || black_box(unsafe { $nrm2(n, x.as_ptr().cast(), 1) }),
        );
        compare(
            concat!($tag, " iamax"),
            $length,
            $runs,
            || black_box(black_box(x.as_slice()).max_abs_index()),
            || black_box(unsafe { $iamax(n, x.as_ptr().cast(), 1) }),
        );
        let mut rx = x.clone();
        let mut ry = y.clone();
        let mut reference_rx = x.clone();
        let mut reference_ry = y.clone();
        compare(
            concat!($tag, " rot"),
            $length,
            $runs,
            || {
                rotation::rotate(
                    0.8,
                    0.6,
                    black_box(rx.as_mut_slice()),
                    black_box(ry.as_mut_slice()),
                )
                .unwrap()
            },
            || unsafe {
                $rot(
                    n,
                    reference_rx.as_mut_ptr().cast(),
                    1,
                    reference_ry.as_mut_ptr().cast(),
                    1,
                    0.8,
                    0.6,
                )
            },
        );
        compare(
            concat!($tag, " rotg"),
            1,
            $runs,
            || {
                black_box(rotation::givens(
                    <$complex>::new(3.0, 4.0),
                    <$complex>::new(-2.0, 1.0),
                ))
            },
            || {
                let (mut a, mut b) = (<$complex>::new(3.0, 4.0), <$complex>::new(-2.0, 1.0));
                let mut c = 0.0 as $real;
                let mut s = <$complex>::default();
                unsafe {
                    $rotg(
                        (&mut a as *mut $complex).cast(),
                        (&mut b as *mut $complex).cast(),
                        &mut c,
                        (&mut s as *mut $complex).cast(),
                    )
                };
                black_box((a, b, c, s));
            },
        );
    }};
}

pub fn run() {
    #[cfg(feature = "openblas-bench")]
    {
        unsafe { openblas_set_num_threads(1) };
        let config = unsafe { CStr::from_ptr(openblas_get_config()) };
        println!(
            "Rust BLAS-1 vs {} (single-threaded; median of 3 samples)",
            config.to_string_lossy()
        );
    }
    #[cfg(not(feature = "openblas-bench"))]
    println!("Rust BLAS-1 vs vendored Reference-LAPACK CBLAS (median of 3 samples)");

    for len in sizes::VECTOR_SIZES {
        let iterations = (8_000_000 / len).clamp(8, 32_000);
        let n = i32::try_from(len).expect("benchmark length fits CBLAS integer");
        let mixed_x: Vec<f32> = (0..len).map(|i| (i % 31) as f32 / 31.0).collect();
        let mixed_y: Vec<f32> = (0..len).map(|i| (i % 17) as f32 / 17.0).collect();
        println!("\nsize={len}, iterations={iterations}");
        real_suite!(
            "s",
            len,
            iterations,
            f32,
            cblas_saxpy,
            cblas_scopy,
            cblas_sswap,
            cblas_sscal,
            cblas_sdot,
            cblas_sasum,
            cblas_snrm2,
            cblas_isamax,
            cblas_srot,
            cblas_srotg,
            cblas_srotm,
            cblas_srotmg
        );
        real_suite!(
            "d",
            len,
            iterations,
            f64,
            cblas_daxpy,
            cblas_dcopy,
            cblas_dswap,
            cblas_dscal,
            cblas_ddot,
            cblas_dasum,
            cblas_dnrm2,
            cblas_idamax,
            cblas_drot,
            cblas_drotg,
            cblas_drotm,
            cblas_drotmg
        );
        compare(
            "sdsdot",
            len,
            iterations,
            || {
                black_box(
                    black_box(mixed_x.as_slice())
                        .dot_precise_with_offset(black_box(mixed_y.as_slice()), 0.25)
                        .unwrap(),
                )
            },
            || {
                black_box(unsafe {
                    cblas_sdsdot(n, 0.25, mixed_x.as_ptr(), 1, mixed_y.as_ptr(), 1)
                })
            },
        );
        compare(
            "dsdot",
            len,
            iterations,
            || {
                black_box(
                    black_box(mixed_x.as_slice())
                        .dot_precise(black_box(mixed_y.as_slice()))
                        .unwrap(),
                )
            },
            || black_box(unsafe { cblas_dsdot(n, mixed_x.as_ptr(), 1, mixed_y.as_ptr(), 1) }),
        );
        complex_suite!(
            "c",
            len,
            iterations,
            Complex32,
            f32,
            cblas_caxpy,
            cblas_ccopy,
            cblas_cswap,
            cblas_cscal,
            cblas_csscal,
            cblas_cdotu_sub,
            cblas_cdotc_sub,
            cblas_scasum,
            cblas_scnrm2,
            cblas_icamax,
            cblas_csrot,
            cblas_crotg
        );
        complex_suite!(
            "z",
            len,
            iterations,
            Complex64,
            f64,
            cblas_zaxpy,
            cblas_zcopy,
            cblas_zswap,
            cblas_zscal,
            cblas_zdscal,
            cblas_zdotu_sub,
            cblas_zdotc_sub,
            cblas_dzasum,
            cblas_dznrm2,
            cblas_izamax,
            cblas_zdrot,
            cblas_zrotg
        );
    }
    #[cfg(feature = "openblas-bench")]
    run_sustained();
}

#[cfg(feature = "openblas-bench")]
fn timed_sample<R>(operation: &mut impl FnMut() -> R, len: usize) -> (f64, u64, Duration) {
    const SAMPLE_TIME: Duration = Duration::from_secs(5);
    let start = Instant::now();
    let mut calls = 0;
    loop {
        black_box(operation());
        calls += 1;
        let elapsed = start.elapsed();
        if elapsed >= SAMPLE_TIME {
            return (
                elapsed.as_secs_f64() * 1e9 / (calls as f64 * len as f64),
                calls,
                elapsed,
            );
        }
    }
}

#[cfg(feature = "openblas-bench")]
fn sustained_case<R, S>(
    name: &str,
    len: usize,
    mut rust: impl FnMut() -> R,
    mut openblas: impl FnMut() -> S,
) {
    println!("\nSustained {name}, size={len}, target=30 s combined");
    for _ in 0..3 {
        black_box(rust());
        black_box(openblas());
    }
    let mut rust_rates = [0.0; 3];
    let mut openblas_rates = [0.0; 3];
    for i in 0..3 {
        let ((r, rc, rt), (o, oc, ot)) = if i % 2 == 0 {
            let rust_result = timed_sample(&mut rust, len);
            (rust_result, timed_sample(&mut openblas, len))
        } else {
            let openblas_result = timed_sample(&mut openblas, len);
            (timed_sample(&mut rust, len), openblas_result)
        };
        rust_rates[i] = r;
        openblas_rates[i] = o;
        println!(
            "  sample {}: Rust {r:.3} ns/element ({rc} calls, {rt:.3?}) | OpenBLAS {o:.3} ({oc} calls, {ot:.3?})",
            i + 1,
        );
    }
    rust_rates.sort_by(f64::total_cmp);
    openblas_rates.sort_by(f64::total_cmp);
    let (r, o) = (rust_rates[1], openblas_rates[1]);
    println!(
        "  median: Rust {r:.3} ns/element | OpenBLAS {o:.3} | {:.2}x",
        r / o
    );
}

#[cfg(feature = "openblas-bench")]
fn run_sustained() {
    let len = *sizes::VECTOR_SIZES.last().unwrap();
    let n = i32::try_from(len).expect("benchmark length fits CBLAS integer");
    let x: Vec<f32> = (0..len).map(|i| (i % 31) as f32 / 31.0).collect();
    sustained_case(
        "s iamax",
        len,
        || black_box(x.as_slice()).max_abs_index(),
        || unsafe { cblas_isamax(n, x.as_ptr(), 1) },
    );
    sustained_case(
        "s nrm2",
        len,
        || black_box(x.as_slice()).norm(),
        || unsafe { cblas_snrm2(n, x.as_ptr(), 1) },
    );
}
