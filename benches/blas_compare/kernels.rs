use super::cases::{Case, Routine};
use super::fixture_data::Data;
use super::{ffi, Backend, Context, Route, Runner, INTEL_TIMED_CALLS, INTEL_WARMUP_CALLS};
use blas_rust::{GemmOptions, MatrixMut, MatrixRef, MatrixScalar, Transpose};
use std::fmt::Debug;
use std::hint::black_box;

struct Product<'a, T> {
    a: MatrixRef<'a, T>,
    b: MatrixRef<'a, T>,
    a_values: &'a [T],
    b_values: &'a [T],
    case: &'a Case,
    options: GemmOptions<T>,
}

trait Real: MatrixScalar + Copy + Debug + Into<f64> {
    fn from_f64(value: f64) -> Self;
    fn close(got: f64, expected: f64) -> bool;
    fn openblas(product: &Product<'_, Self>, output: &mut [Self]);
    fn gpu(product: &Product<'_, Self>, ctx: &mut Context, output: MatrixMut<'_, Self>) -> Route;
}

macro_rules! cblas_gemm {
    ($name:ident) => {
        fn openblas(product: &Product<'_, Self>, output: &mut [Self]) {
            let (m, n, k) = (
                product.case.m as i32,
                product.case.n as i32,
                product.case.k as i32,
            );
            unsafe {
                ffi::$name(
                    ffi::ROW_MAJOR,
                    ffi::NO_TRANS,
                    ffi::NO_TRANS,
                    m,
                    n,
                    k,
                    product.options.alpha,
                    product.a_values.as_ptr(),
                    k,
                    product.b_values.as_ptr(),
                    n,
                    product.options.beta,
                    output.as_mut_ptr(),
                    n,
                );
            }
        }
    };
}

impl Real for f32 {
    fn from_f64(value: f64) -> Self {
        value as Self
    }

    fn close(got: f64, expected: f64) -> bool {
        got.is_finite()
            && expected.is_finite()
            && (got - expected).abs() <= 5e-4 * (1. + expected.abs())
    }

    cblas_gemm!(cblas_sgemm);

    fn gpu(product: &Product<'_, Self>, ctx: &mut Context, output: MatrixMut<'_, Self>) -> Route {
        #[cfg(any(feature = "metal", feature = "cuda"))]
        {
            match ctx
                .gpu
                .mul_mat_into_with(product.a, product.b, output, product.options)
                .unwrap()
            {
                crate::gpu::Accelerated => Route::Gpu,
                crate::gpu::Cpu(cpu) => Route::cpu(cpu),
            }
        }
        #[cfg(not(any(feature = "metal", feature = "cuda")))]
        {
            let _ = (product, ctx, output);
            unreachable!("GPU was not compiled in")
        }
    }
}

impl Real for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }

    fn close(got: f64, expected: f64) -> bool {
        got.is_finite()
            && expected.is_finite()
            && (got - expected).abs() <= 1e-10 * (1. + expected.abs())
    }

    cblas_gemm!(cblas_dgemm);

    fn gpu(product: &Product<'_, Self>, ctx: &mut Context, output: MatrixMut<'_, Self>) -> Route {
        Route::cpu(
            ctx.native
                .mul_mat_into_with(product.a, product.b, output, product.options)
                .unwrap(),
        )
    }
}

impl<T: Real> Product<'_, T> {
    fn call(&self, ctx: &mut Context, mode: Backend, output: &mut [T]) -> Route {
        if mode == Backend::OpenBlas {
            T::openblas(self, output);
            return Route::OpenBlas;
        }
        let output = MatrixMut::new(output, self.case.m, self.case.n).unwrap();
        if mode == Backend::Gpu {
            return T::gpu(self, ctx, output);
        }
        let workspace = if mode == Backend::Portable {
            &mut ctx.portable
        } else {
            &mut ctx.native
        };
        Route::cpu(
            workspace
                .mul_mat_into_with(self.a, self.b, output, self.options)
                .unwrap(),
        )
    }

    fn probes(&self) -> Vec<(usize, f64)> {
        let mut expected = Vec::new();
        for i in (0..5).map(|i| i * (self.case.m - 1) / 4) {
            for j in (0..5).map(|j| j * (self.case.n - 1) / 4) {
                let total = self
                    .a
                    .row(i)
                    .iter()
                    .enumerate()
                    .map(|(k, &x)| x.into() * self.b.row(k)[j].into())
                    .sum::<f64>();
                expected.push((i * self.case.n + j, total));
            }
        }
        expected
    }
}

fn gemm<T: Real>(runner: &mut Runner, case: &Case) {
    let mut data = Data::new(runner.options.seed, &case.id);
    // Keep the prior chart-case values so old and new measurements are paired.
    let mut samples = |len| {
        (0..len)
            .map(|_| {
                let value = data.next();
                let _ = data.next();
                T::from_f64(value)
            })
            .collect::<Vec<_>>()
    };
    let (a, b) = if case.intel_example {
        // The article stores A[i + j*m] = i + j*m + 1 and B[i + j*k] = -i - j*k - 1.
        // Lay out those same logical matrices for our row-major APIs.
        let a = (0..case.m * case.k)
            .map(|p| T::from_f64((p / case.k + p % case.k * case.m + 1) as f64))
            .collect();
        let b = (0..case.k * case.n)
            .map(|p| T::from_f64(-((p / case.n + p % case.n * case.k + 1) as f64)))
            .collect();
        (a, b)
    } else {
        (samples(case.m * case.k), samples(case.k * case.n))
    };
    let product = Product {
        a: MatrixRef::new(&a, case.m, case.k).unwrap(),
        b: MatrixRef::new(&b, case.k, case.n).unwrap(),
        a_values: &a,
        b_values: &b,
        case,
        options: GemmOptions {
            op_a: Transpose::None,
            op_b: Transpose::None,
            alpha: T::one(),
            beta: if case.intel_example {
                T::one()
            } else {
                T::zero()
            },
        },
    };

    let probes = product.probes();
    let mismatch = |out: &[T], repetitions: usize| {
        probes.iter().find_map(|&(i, single)| {
            let (got, expected) = (out[i].into(), single * repetitions as f64);
            (!T::close(got, expected)).then(|| format!("{i}\t{got}\t{expected}"))
        })
    };
    let mut reference = vec![T::zero(); case.m * case.n];
    product.call(&mut runner.ctx, Backend::OpenBlas, &mut reference);
    let baseline_error = mismatch(&reference, 1);
    let mut output = vec![T::zero(); reference.len()];
    let reset_output = |output: &mut Vec<T>, _| {
        if case.intel_example {
            output.fill(T::zero());
        }
    };
    let valid = runner.validate(case, |ctx, mode| {
        if mode == Backend::OpenBlas {
            return (Route::OpenBlas, baseline_error.clone());
        }
        reset_output(&mut output, mode);
        let route = product.call(ctx, mode, &mut output);
        let error = mismatch(&output, 1)
            .or_else(|| baseline_error.clone())
            .or_else(|| {
                output
                    .iter()
                    .zip(&reference)
                    .enumerate()
                    .find_map(|(i, (&got, &expected))| {
                        (!T::close(got.into(), expected.into()))
                            .then(|| format!("{i}\t{got:?}\t{expected:?}"))
                    })
            });
        (route, error)
    });
    drop(reference);
    runner.measure(
        case,
        &valid,
        &mut output,
        reset_output,
        |ctx, mode, output| product.call(ctx, mode, black_box(output)),
        |output| {
            if case.intel_example {
                mismatch(output, INTEL_WARMUP_CALLS + INTEL_TIMED_CALLS)
            } else {
                None
            }
        },
    );
}

pub(super) fn run(runner: &mut Runner, case: &Case) {
    match case.routine {
        Routine::Sgemm => gemm::<f32>(runner, case),
        Routine::Dgemm => gemm::<f64>(runner, case),
        _ => unreachable!(),
    }
}
