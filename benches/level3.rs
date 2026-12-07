use blas_rust::level3::{gemm, hemm, her2k, herk, symm, syr2k, syrk, trmm, trsm};
use blas_rust::{Complex32, Complex64, Diagonal, MatrixMut, MatrixRef, Side, Transpose, Triangle};
use std::hint::black_box;
use std::time::{Duration, Instant};

#[cfg(any(feature = "openblas-bench", feature = "reference-blas"))]
#[path = "support/level3_ffi.rs"]
mod ffi;

const N: Transpose = Transpose::None;
const T: Transpose = Transpose::Transpose;
const UPPER: Triangle = Triangle::Upper;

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

fn rate(time: Duration, iterations: usize, flops: f64) -> f64 {
    (iterations as f64 * flops) / time.as_secs_f64() / 1.0e9
}

macro_rules! compare {
    ($label:expr, $flops:expr, $iter:expr, $rust:expr, $backend:expr) => {{
        let rust_time = measure($rust, $iter);
        print!(
            "{:>12}: Rust {:7.2} GFLOP/s",
            $label,
            rate(rust_time, $iter, $flops)
        );
        #[cfg(any(feature = "openblas-bench", feature = "reference-blas"))]
        {
            let c_time = measure($backend, $iter);
            print!(
                " | CBLAS {:7.2} GFLOP/s | Rust / CBLAS time {:6.2}x",
                rate(c_time, $iter, $flops),
                rust_time.as_secs_f64() / c_time.as_secs_f64()
            );
        }
        println!();
    }};
}

fn view<T>(a: &[T], rows: usize, cols: usize) -> MatrixRef<'_, T> {
    MatrixRef::new(a, rows, cols).unwrap()
}

fn out<T>(c: &mut [T], rows: usize, cols: usize) -> MatrixMut<'_, T> {
    MatrixMut::new(black_box(c), rows, cols).unwrap()
}

macro_rules! product {
    ($label:literal, $routine:ident, $ty:ty, $dims:expr, $iterations:expr,
     $ops:expr, $one:expr, $zero:expr, $sample:expr, $param:expr) => {{
        let (m, k, n) = $dims;
        let make = $sample;
        let a: Vec<$ty> = (0..m * k).map(make).collect();
        let b: Vec<$ty> = (0..k * n).map(|i| make(i + 7)).collect();
        let mut c = vec![$zero; m * n];
        #[cfg(any(feature = "openblas-bench", feature = "reference-blas"))]
        let mut ref_c = c.clone();
        for (suffix, op_a, op_b) in [("NN", N, N), ("NT", N, T), ("TN", T, N), ("TT", T, T)] {
            let (lhs, _ta, _lda) = if op_a == N {
                (view(&a, m, k), 111, k)
            } else {
                (view(&a, k, m), 112, m)
            };
            let (rhs, _tb, _ldb) = if op_b == N {
                (view(&b, k, n), 111, n)
            } else {
                (view(&b, n, k), 112, k)
            };
            let name = format!("{} {suffix}", $label);
            compare!(
                name,
                $ops * m as f64 * k as f64 * n as f64,
                $iterations,
                || {
                    gemm(
                        $one,
                        black_box(lhs),
                        op_a,
                        black_box(rhs),
                        op_b,
                        $zero,
                        out(&mut c, m, n),
                    )
                    .unwrap();
                    black_box(&c);
                },
                || {
                    let param = $param;
                    unsafe {
                        ffi::$routine(
                            ffi::ROW_MAJOR,
                            _ta,
                            _tb,
                            m as i32,
                            n as i32,
                            k as i32,
                            param(&$one),
                            a.as_ptr(),
                            _lda as i32,
                            b.as_ptr(),
                            _ldb as i32,
                            param(&$zero),
                            ref_c.as_mut_ptr(),
                            n as i32,
                        );
                    }
                    black_box(&ref_c);
                }
            );
        }
    }};
}

fn general(m: usize, k: usize, n: usize, iterations: usize) {
    let dims = (m, k, n);
    product!(
        "sgemm",
        cblas_sgemm,
        f32,
        dims,
        iterations,
        2.0,
        1.0_f32,
        0.0_f32,
        |i: usize| (i % 17) as f32 * 0.05 - 0.4,
        |x: &f32| *x
    );
    product!(
        "dgemm",
        cblas_dgemm,
        f64,
        dims,
        iterations,
        2.0,
        1.0_f64,
        0.0_f64,
        |i: usize| (i % 17) as f64 * 0.05 - 0.4,
        |x: &f64| *x
    );
    product!(
        "cgemm",
        cblas_cgemm,
        Complex32,
        dims,
        iterations,
        8.0,
        Complex32::new(1.0, 0.0),
        Complex32::new(0.0, 0.0),
        |i: usize| Complex32::new((i % 17) as f32 * 0.05 - 0.4, (i % 11) as f32 * 0.05 - 0.3),
        |x: &Complex32| x as *const Complex32
    );
    product!(
        "zgemm",
        cblas_zgemm,
        Complex64,
        dims,
        iterations,
        8.0,
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
        |i: usize| Complex64::new((i % 17) as f64 * 0.05 - 0.4, (i % 11) as f64 * 0.05 - 0.3),
        |x: &Complex64| x as *const Complex64
    );
}

fn structured(n: usize, iterations: usize) {
    let size = n * n;
    let a: Vec<_> = (0..size).map(|i| (i % 17) as f64 * 0.05 - 0.4).collect();
    let b: Vec<_> = (0..size).map(|i| (i % 13) as f64 * 0.05 - 0.3).collect();
    let az: Vec<_> = a
        .iter()
        .zip(&b)
        .map(|(&r, &i)| Complex64::new(r, i))
        .collect();
    let bz: Vec<_> = b
        .iter()
        .zip(&a)
        .map(|(&r, &i)| Complex64::new(r, i))
        .collect();
    let mut triangular = a.clone();
    for i in 0..n {
        triangular[i * n + i] = 1.5;
        // Keep the triangular problem well conditioned as its dimension grows.
        for j in i + 1..n {
            triangular[i * n + j] /= n as f64;
        }
    }
    let mut c = vec![0.0; size];
    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    let mut cz = vec![zero; size];
    #[cfg(any(feature = "openblas-bench", feature = "reference-blas"))]
    let (mut ref_c, mut ref_cz, ld) = (c.clone(), cz.clone(), n as i32);

    let cubic = (n as f64).powi(3);
    let rank = (n * (n + 1) * n) as f64;
    compare!(
        "dsymm",
        2.0 * cubic,
        iterations,
        || {
            symm(
                1.0,
                view(&a, n, n),
                view(&b, n, n),
                Side::Left,
                UPPER,
                0.0,
                out(&mut c, n, n),
            )
            .unwrap();
            black_box(&c);
        },
        || unsafe {
            ffi::cblas_dsymm(
                ffi::ROW_MAJOR,
                ffi::LEFT,
                ffi::UPPER,
                ld,
                ld,
                1.0,
                a.as_ptr(),
                ld,
                b.as_ptr(),
                ld,
                0.0,
                ref_c.as_mut_ptr(),
                ld,
            )
        }
    );
    compare!(
        "zhemm",
        8.0 * cubic,
        iterations,
        || {
            hemm(
                one,
                view(&az, n, n),
                view(&bz, n, n),
                Side::Left,
                UPPER,
                zero,
                out(&mut cz, n, n),
            )
            .unwrap();
            black_box(&cz);
        },
        || unsafe {
            ffi::cblas_zhemm(
                ffi::ROW_MAJOR,
                ffi::LEFT,
                ffi::UPPER,
                ld,
                ld,
                &one,
                az.as_ptr(),
                ld,
                bz.as_ptr(),
                ld,
                &zero,
                ref_cz.as_mut_ptr(),
                ld,
            )
        }
    );
    compare!(
        "dsyrk",
        rank,
        iterations,
        || {
            syrk(1.0, view(&a, n, n), N, UPPER, 0.0, out(&mut c, n, n)).unwrap();
            black_box(&c);
        },
        || unsafe {
            ffi::cblas_dsyrk(
                ffi::ROW_MAJOR,
                ffi::UPPER,
                ffi::NO_TRANS,
                ld,
                ld,
                1.0,
                a.as_ptr(),
                ld,
                0.0,
                ref_c.as_mut_ptr(),
                ld,
            )
        }
    );
    compare!(
        "dsyr2k",
        2.0 * rank,
        iterations,
        || {
            syr2k(
                1.0,
                view(&a, n, n),
                view(&b, n, n),
                N,
                UPPER,
                0.0,
                out(&mut c, n, n),
            )
            .unwrap();
            black_box(&c);
        },
        || unsafe {
            ffi::cblas_dsyr2k(
                ffi::ROW_MAJOR,
                ffi::UPPER,
                ffi::NO_TRANS,
                ld,
                ld,
                1.0,
                a.as_ptr(),
                ld,
                b.as_ptr(),
                ld,
                0.0,
                ref_c.as_mut_ptr(),
                ld,
            )
        }
    );
    compare!(
        "zherk",
        4.0 * rank,
        iterations,
        || {
            herk(1.0, view(&az, n, n), N, UPPER, 0.0, out(&mut cz, n, n)).unwrap();
            black_box(&cz);
        },
        || unsafe {
            ffi::cblas_zherk(
                ffi::ROW_MAJOR,
                ffi::UPPER,
                ffi::NO_TRANS,
                ld,
                ld,
                1.0,
                az.as_ptr(),
                ld,
                0.0,
                ref_cz.as_mut_ptr(),
                ld,
            )
        }
    );
    compare!(
        "zher2k",
        8.0 * rank,
        iterations,
        || {
            her2k(
                one,
                view(&az, n, n),
                view(&bz, n, n),
                N,
                UPPER,
                0.0,
                out(&mut cz, n, n),
            )
            .unwrap();
            black_box(&cz);
        },
        || unsafe {
            ffi::cblas_zher2k(
                ffi::ROW_MAJOR,
                ffi::UPPER,
                ffi::NO_TRANS,
                ld,
                ld,
                &one,
                az.as_ptr(),
                ld,
                bz.as_ptr(),
                ld,
                0.0,
                ref_cz.as_mut_ptr(),
                ld,
            )
        }
    );
    macro_rules! tri_case {
        ($name:literal, $rust:ident, $cblas:ident, $side:ident, $ffi_side:ident) => {
            compare!(
                $name,
                cubic,
                iterations,
                || {
                    // Both backends reset the in-place operand before each call.
                    c.copy_from_slice(&b);
                    $rust(
                        1.0,
                        view(&triangular, n, n),
                        N,
                        Side::$side,
                        UPPER,
                        Diagonal::NonUnit,
                        out(&mut c, n, n),
                    )
                    .unwrap();
                    black_box(&c);
                },
                || {
                    ref_c.copy_from_slice(&b);
                    unsafe {
                        ffi::$cblas(
                            ffi::ROW_MAJOR,
                            ffi::$ffi_side,
                            ffi::UPPER,
                            ffi::NO_TRANS,
                            ffi::NON_UNIT,
                            ld,
                            ld,
                            1.0,
                            triangular.as_ptr(),
                            ld,
                            ref_c.as_mut_ptr(),
                            ld,
                        )
                    };
                    black_box(&ref_c);
                }
            );
        };
    }
    tri_case!("dtrmm", trmm, cblas_dtrmm, Left, LEFT);
    tri_case!("dtrmm right", trmm, cblas_dtrmm, Right, RIGHT);
    tri_case!("dtrsm", trsm, cblas_dtrsm, Left, LEFT);
    tri_case!("dtrsm right", trsm, cblas_dtrsm, Right, RIGHT);
}

fn main() {
    #[cfg(feature = "openblas-bench")]
    unsafe {
        ffi::openblas_set_num_threads(1);
        let config = std::ffi::CStr::from_ptr(ffi::openblas_get_config());
        println!("OpenBLAS: {} (single-threaded)", config.to_string_lossy());
    }
    #[cfg(all(feature = "reference-blas", not(feature = "openblas-bench")))]
    println!("CBLAS baseline: vendored Reference-LAPACK");
    println!("Level 3 medians of three samples. Triangular timings include RHS reset.");
    for (m, k, n) in [
        (32, 32, 32),
        (127, 65, 129),
        (256, 256, 256),
        (512, 512, 512),
    ] {
        let iterations = (8_000_000 / (m * k * n)).clamp(3, 128);
        println!("\nm={m}, k={k}, n={n}, iterations={iterations}");
        general(m, k, n, iterations);
        if m == n && n == k && n <= 256 {
            structured(n, iterations);
        }
    }
}
