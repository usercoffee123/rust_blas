//! Benchmarks for portable real LU and Cholesky. Input generation and resets
//! happen outside the timed batches. The optional reference arm uses packed
//! column-major inputs, including any conversion outside the measured interval.

use blas_rust::{lapack, Complex32, Complex64, MatrixMut, MatrixRef, Transpose, Triangle};
use std::hint::black_box;
use std::mem::size_of;
use std::time::{Duration, Instant};

#[cfg(feature = "reference-lapack")]
#[path = "../tests/support/reference_lapack.rs"]
mod reference_lapack;

#[derive(Clone, Copy)]
enum Routine {
    Getrf,
    Getrs,
    Gesv,
    Potrf,
    Potrs,
    Posv,
}

impl Routine {
    const ALL: [Self; 6] = [
        Self::Getrf,
        Self::Getrs,
        Self::Gesv,
        Self::Potrf,
        Self::Potrs,
        Self::Posv,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Getrf => "getrf",
            Self::Getrs => "getrs",
            Self::Gesv => "gesv",
            Self::Potrf => "potrf",
            Self::Potrs => "potrs",
            Self::Posv => "posv",
        }
    }

    fn is_lu(self) -> bool {
        matches!(self, Self::Getrf | Self::Getrs | Self::Gesv)
    }

    fn is_factorization(self) -> bool {
        matches!(self, Self::Getrf | Self::Potrf)
    }

    fn is_factored_solve(self) -> bool {
        matches!(self, Self::Getrs | Self::Potrs)
    }

    fn factorization(self) -> Self {
        if self.is_lu() {
            Self::Getrf
        } else {
            Self::Potrf
        }
    }

    fn factored_solve(self) -> Self {
        if self.is_lu() {
            Self::Getrs
        } else {
            Self::Potrs
        }
    }
}

#[derive(Clone)]
struct Inputs<T> {
    n: usize,
    nrhs: usize,
    triangle: Triangle,
    a: Vec<T>,
    b: Vec<T>,
    pivots: Vec<usize>,
    #[cfg(feature = "reference-lapack")]
    reference_pivots: Vec<i32>,
}

trait BenchScalar: Copy {
    const LABEL: &'static str;
    const TOLERANCE: f64;

    fn from_parts(re: f64, im: f64) -> Self;
    fn parts(x: Self) -> (f64, f64);
    fn rust(routine: Routine, input: &mut Inputs<Self>);
    #[cfg(feature = "reference-lapack")]
    fn reference(routine: Routine, input: &mut Inputs<Self>);
}

macro_rules! bench_scalar {
    ($scalar:ident, $tolerance:expr, $from:expr, $parts:expr) => {
        impl BenchScalar for $scalar {
            const LABEL: &'static str = stringify!($scalar);
            const TOLERANCE: f64 = $tolerance;

            fn from_parts(re: f64, im: f64) -> Self {
                ($from)(re, im)
            }

            fn parts(x: Self) -> (f64, f64) {
                ($parts)(x)
            }

            fn rust(routine: Routine, input: &mut Inputs<Self>) {
                let Inputs {
                    n,
                    nrhs,
                    triangle,
                    a,
                    b,
                    pivots,
                    ..
                } = input;
                let (n, nrhs) = (*n, *nrhs);
                match routine {
                    Routine::Getrf => lapack::getrf(matrix_mut(a, n, n), pivots),
                    Routine::Getrs => lapack::getrs(
                        Transpose::None,
                        matrix_ref(a, n, n),
                        pivots,
                        matrix_mut(b, n, nrhs),
                    ),
                    Routine::Gesv => {
                        lapack::gesv(matrix_mut(a, n, n), pivots, matrix_mut(b, n, nrhs))
                    }
                    Routine::Potrf => lapack::potrf(*triangle, matrix_mut(a, n, n)),
                    Routine::Potrs => {
                        lapack::potrs(*triangle, matrix_ref(a, n, n), matrix_mut(b, n, nrhs))
                    }
                    Routine::Posv => {
                        lapack::posv(*triangle, matrix_mut(a, n, n), matrix_mut(b, n, nrhs))
                    }
                }
                .unwrap();
            }

            #[cfg(feature = "reference-lapack")]
            fn reference(routine: Routine, input: &mut Inputs<Self>) {
                use reference_lapack::ReferenceLapack as Reference;
                let Inputs {
                    n,
                    nrhs,
                    triangle,
                    a,
                    b,
                    reference_pivots,
                    ..
                } = input;
                let (n, nrhs) = (*n, *nrhs);
                let uplo = if *triangle == Triangle::Upper {
                    b'U'
                } else {
                    b'L'
                };
                let info = match routine {
                    Routine::Getrf => Self::getrf(n, n, a, reference_pivots),
                    Routine::Getrs => Self::getrs(b'N', n, nrhs, a, reference_pivots, b),
                    Routine::Gesv => Self::gesv(n, nrhs, a, reference_pivots, b),
                    Routine::Potrf => Self::potrf(uplo, n, a),
                    Routine::Potrs => Self::potrs(uplo, n, nrhs, a, b),
                    Routine::Posv => Self::posv(uplo, n, nrhs, a, b),
                };
                assert_eq!(info, 0, "Reference LAPACK {}", routine.label());
            }
        }
    };
}

bench_scalar!(f32, 3e-5, |re, _| re as f32, |x| (f64::from(x), 0.));
bench_scalar!(f64, 2e-12, |re, _| re, |x| (x, 0.));
bench_scalar!(
    Complex32,
    3e-5,
    |re, im| Complex32::new(re as f32, im as f32),
    |x: Complex32| (f64::from(x.re), f64::from(x.im))
);
bench_scalar!(Complex64, 2e-12, Complex64::new, |x: Complex64| (
    x.re, x.im
));

fn matrix_ref<T>(data: &[T], rows: usize, cols: usize) -> MatrixRef<'_, T> {
    MatrixRef::new(data, rows, cols).unwrap()
}

fn matrix_mut<T>(data: &mut [T], rows: usize, cols: usize) -> MatrixMut<'_, T> {
    MatrixMut::new(data, rows, cols).unwrap()
}

fn input<T: BenchScalar>(
    routine: Routine,
    n: usize,
    nrhs: usize,
    triangle: Triangle,
) -> (Inputs<T>, Vec<T>) {
    let mut a = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            let (re, im) = if i == j {
                (4., 0.)
            } else {
                // Strict diagonal dominance makes the Hermitian case positive definite.
                let (r, c) = if routine.is_lu() {
                    (i, j)
                } else {
                    (i.min(j), i.max(j))
                };
                let sign = if !routine.is_lu() && i > j { -1. } else { 1. };
                let pattern = (r * 101 + c * 53 + (r * c) % 997) % 41;
                let imag_pattern = (r * 17 + c * 13) % 31;
                (
                    (pattern as f64 - 20.) / (80. * n as f64),
                    sign * (imag_pattern as f64 - 15.) / (80. * n as f64),
                )
            };
            a.push(T::from_parts(re, im));
        }
    }
    if routine.is_lu() {
        // A stable nonsymmetric case that still exercises pivoting.
        for j in 0..n {
            a.swap(j, (n - 1) * n + j);
        }
    }

    let expected: Vec<_> = (0..n * nrhs)
        .map(|i| {
            T::from_parts(
                ((i * 13 % 41) as f64 - 20.) / 19.,
                ((i * 17 % 31) as f64 - 15.) / 19.,
            )
        })
        .collect();
    let mut b = vec![T::from_parts(0., 0.); n * nrhs];
    for (row, values) in a.chunks_exact(n).enumerate() {
        for col in 0..nrhs {
            let (re, im) = values
                .iter()
                .enumerate()
                .fold((0., 0.), |(sr, si), (p, &aip)| {
                    let (ar, ai) = T::parts(aip);
                    let (xr, xi) = T::parts(expected[p * nrhs + col]);
                    (sr + ar * xr - ai * xi, si + ar * xi + ai * xr)
                });
            b[row * nrhs + col] = T::from_parts(re, im);
        }
    }
    (
        Inputs {
            n,
            nrhs,
            triangle,
            a,
            b,
            pivots: vec![0; n],
            #[cfg(feature = "reference-lapack")]
            reference_pivots: vec![0; n],
        },
        expected,
    )
}

#[cfg(feature = "reference-lapack")]
fn reorder<T: Copy>(input: &[T], rows: usize, cols: usize) -> Vec<T> {
    let mut output = Vec::with_capacity(input.len());
    for j in 0..cols {
        for i in 0..rows {
            output.push(input[i * cols + j]);
        }
    }
    output
}

fn prepare_and_check<T: BenchScalar>(
    mut input: Inputs<T>,
    routine: Routine,
    expected: &[T],
    run: fn(Routine, &mut Inputs<T>),
    column_major: bool,
) -> Inputs<T> {
    if routine.is_factored_solve() {
        run(routine.factorization(), &mut input);
    }
    let mut check = input.clone();
    run(routine, &mut check);
    if routine.is_factorization() {
        run(routine.factored_solve(), &mut check);
    }
    for (i, &value) in expected.iter().enumerate() {
        let index = if column_major {
            i % input.nrhs * input.n + i / input.nrhs
        } else {
            i
        };
        let (got_re, got_im) = T::parts(check.b[index]);
        let (want_re, want_im) = T::parts(value);
        assert!(
            (got_re - want_re).hypot(got_im - want_im)
                <= T::TOLERANCE * (1. + want_re.hypot(want_im)),
            "{} {} n={} nrhs={} index={i}: ({got_re}, {got_im}) vs ({want_re}, {want_im})",
            T::LABEL,
            routine.label(),
            input.n,
            input.nrhs,
        );
    }
    input
}

fn measure<T: BenchScalar>(
    input: &Inputs<T>,
    routine: Routine,
    run: fn(Routine, &mut Inputs<T>),
) -> f64 {
    const WORKING_SET: usize = 8 * 1024 * 1024;
    const TARGET: Duration = Duration::from_millis(8);
    let bytes = (input.a.len() + input.b.len()) * size_of::<T>();
    let copies = (WORKING_SET / bytes).clamp(1, 256);
    let mut buffers = vec![input.clone(); copies];
    let mut elapsed = Duration::ZERO;
    let mut calls = 0;
    while elapsed < TARGET {
        for buffer in &mut buffers {
            if !routine.is_factored_solve() {
                buffer.a.copy_from_slice(&input.a);
            }
            if !routine.is_factorization() {
                buffer.b.copy_from_slice(&input.b);
            }
        }
        let start = Instant::now();
        for buffer in &mut buffers {
            run(routine, black_box(buffer));
        }
        elapsed += start.elapsed();
        black_box(&buffers);
        calls += copies;
    }
    elapsed.as_secs_f64() * 1e6 / calls as f64
}

fn median(mut values: [f64; 5]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[2]
}

fn compare<T: BenchScalar>(routine: Routine, n: usize, nrhs: usize, triangle: Triangle) {
    let (original, expected) = input::<T>(routine, n, nrhs, triangle);
    #[cfg(feature = "reference-lapack")]
    let reference = {
        let mut column_major = original.clone();
        column_major.a = reorder(&original.a, n, n);
        column_major.b = reorder(&original.b, n, nrhs);
        prepare_and_check(column_major, routine, &expected, T::reference, true)
    };
    let rust = prepare_and_check(original, routine, &expected, T::rust, false);

    let mut rust_times = [0.; 5];
    #[cfg(feature = "reference-lapack")]
    let mut reference_times = [0.; 5];
    for (sample, rust_time) in rust_times.iter_mut().enumerate() {
        #[cfg(feature = "reference-lapack")]
        if sample % 2 != 0 {
            reference_times[sample] = measure(&reference, routine, T::reference);
        }
        *rust_time = measure(&rust, routine, T::rust);
        #[cfg(feature = "reference-lapack")]
        if sample % 2 == 0 {
            reference_times[sample] = measure(&reference, routine, T::reference);
        }
        let _ = sample;
    }

    let rust_us = median(rust_times);
    let rhs = if routine.is_factorization() { 0 } else { nrhs };
    print!("{},{},{n},{rhs},{rust_us:.4}", routine.label(), T::LABEL);
    #[cfg(feature = "reference-lapack")]
    {
        let reference_us = median(reference_times);
        print!(",{reference_us:.4},{:.4}", reference_us / rust_us);
    }
    let triangle = if routine.is_lu() {
        ""
    } else if triangle == Triangle::Upper {
        "upper"
    } else {
        "lower"
    };
    println!(",{triangle}");
}

fn run<T: BenchScalar>(sizes: &[usize], rhs_counts: &[usize], triangle: Triangle) {
    for &n in sizes {
        for routine in Routine::ALL {
            if routine.is_factorization() {
                compare::<T>(routine, n, 1, triangle);
            } else {
                for &nrhs in rhs_counts {
                    compare::<T>(routine, n, nrhs, triangle);
                }
            }
        }
    }
}

fn main() {
    let mut sizes: &[usize] = &[32, 128, 512];
    let mut rhs_counts: &[usize] = &[1, 8];
    let mut triangle = Triangle::Lower;
    let mut complex = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--bench" => {}
            "--quick" => {
                sizes = &[32];
                rhs_counts = &[2];
            }
            "--large" => {
                sizes = &[32, 128, 512, 1024];
                rhs_counts = &[1, 8];
            }
            "--upper" => triangle = Triangle::Upper,
            "--complex" => complex = true,
            "--help" | "-h" => {
                println!("lapack [--quick | --large] [--upper] [--complex]");
                return;
            }
            _ => panic!("unrecognized argument {arg}"),
        }
    }
    print!("routine,precision,n,nrhs,rust_us");
    #[cfg(feature = "reference-lapack")]
    print!(",reference_us,reference_over_rust");
    println!(",triangle");
    if complex {
        run::<Complex32>(sizes, rhs_counts, triangle);
        run::<Complex64>(sizes, rhs_counts, triangle);
    } else {
        run::<f32>(sizes, rhs_counts, triangle);
        run::<f64>(sizes, rhs_counts, triangle);
    }
}
