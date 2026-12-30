use super::cases::{Case, Op, Precision};
use super::fixture_data::Data;
#[cfg(any(feature = "metal", feature = "cuda"))]
use super::GpuRhs;
use super::{ffi, Backend, Context, Route, Runner};
use blas_rust::GemvBackend;
use blas_rust::{
    level2, Complex32, Complex64, Diagonal, GemmOptions, GemvOptions, MatrixMut, MatrixRef,
    MatrixScalar, Side, Strided, StridedMut, Transpose, Triangle,
};
use std::fmt::Debug;
use std::hint::black_box;
use std::time::Instant;

use ffi::{LEFT, NON_UNIT, NO_TRANS, ROW_MAJOR as ROW, UPPER};
use Transpose::{ConjugateTranspose as H, None as N, Transpose as T};

#[path = "compact_kernels.rs"]
mod compact_kernels;
#[path = "extra_vector_kernels.rs"]
mod extra_vector_kernels;
#[path = "rank_update_kernels.rs"]
mod rank_update_kernels;
#[path = "structured_kernels.rs"]
mod structured_kernels;
#[path = "triangular_kernels.rs"]
mod triangular_kernels;
#[path = "vector_kernels.rs"]
mod vector_kernels;

cblas_symbols! {
    pub fn openblas_get_corename() -> *const std::ffi::c_char;
    pub fn openblas_get_num_threads() -> i32;

    fn cblas_sgemv(
        layout: i32,
        op: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        x: *const f32,
        ix: i32,
        beta: f32,
        y: *mut f32,
        iy: i32,
    );
    fn cblas_dgemv(
        layout: i32,
        op: i32,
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
    fn cblas_cgemv(
        layout: i32,
        op: i32,
        m: i32,
        n: i32,
        alpha: *const Complex32,
        a: *const Complex32,
        lda: i32,
        x: *const Complex32,
        ix: i32,
        beta: *const Complex32,
        y: *mut Complex32,
        iy: i32,
    );
    fn cblas_zgemv(
        layout: i32,
        op: i32,
        m: i32,
        n: i32,
        alpha: *const Complex64,
        a: *const Complex64,
        lda: i32,
        x: *const Complex64,
        ix: i32,
        beta: *const Complex64,
        y: *mut Complex64,
        iy: i32,
    );
    fn cblas_dsymv(
        layout: i32,
        uplo: i32,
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
    fn cblas_dtrsv(
        layout: i32,
        uplo: i32,
        op: i32,
        diag: i32,
        n: i32,
        a: *const f64,
        lda: i32,
        x: *mut f64,
        ix: i32,
    );
    fn cblas_dtrmv(
        layout: i32,
        uplo: i32,
        op: i32,
        diag: i32,
        n: i32,
        a: *const f64,
        lda: i32,
        x: *mut f64,
        ix: i32,
    );
    fn cblas_dtbsv(
        layout: i32,
        uplo: i32,
        op: i32,
        diag: i32,
        n: i32,
        bandwidth: i32,
        a: *const f64,
        lda: i32,
        x: *mut f64,
        ix: i32,
    );
    fn cblas_dger(
        layout: i32,
        m: i32,
        n: i32,
        alpha: f64,
        x: *const f64,
        ix: i32,
        y: *const f64,
        iy: i32,
        a: *mut f64,
        lda: i32,
    );
    fn cblas_zgerc(
        layout: i32,
        m: i32,
        n: i32,
        alpha: *const Complex64,
        x: *const Complex64,
        ix: i32,
        y: *const Complex64,
        iy: i32,
        a: *mut Complex64,
        lda: i32,
    );
    fn cblas_zhemv(
        layout: i32,
        uplo: i32,
        n: i32,
        alpha: *const Complex64,
        a: *const Complex64,
        lda: i32,
        x: *const Complex64,
        ix: i32,
        beta: *const Complex64,
        y: *mut Complex64,
        iy: i32,
    );
}

macro_rules! declare_gbmv {
    ($function:ident, $scalar:ty, $coefficient:ty) => {
        cblas_symbols! {
            fn $function(
                layout: i32,
                trans: i32,
                m: i32,
                n: i32,
                kl: i32,
                ku: i32,
                alpha: $coefficient,
                a: *const $scalar,
                lda: i32,
                x: *const $scalar,
                ix: i32,
                beta: $coefficient,
                y: *mut $scalar,
                iy: i32,
            );
        }
    };
}

declare_gbmv!(cblas_sgbmv, f32, f32);
declare_gbmv!(cblas_dgbmv, f64, f64);
declare_gbmv!(cblas_cgbmv, Complex32, *const Complex32);
declare_gbmv!(cblas_zgbmv, Complex64, *const Complex64);

macro_rules! declare_syrk {
    ($function:ident, $scalar:ty, $coefficient:ty) => {
        cblas_symbols! {
            fn $function(
                layout: i32,
                uplo: i32,
                trans: i32,
                n: i32,
                k: i32,
                alpha: $coefficient,
                a: *const $scalar,
                lda: i32,
                beta: $coefficient,
                c: *mut $scalar,
                ldc: i32,
            );
        }
    };
}

declare_syrk!(cblas_ssyrk, f32, f32);
declare_syrk!(cblas_csyrk, Complex32, *const Complex32);
declare_syrk!(cblas_zsyrk, Complex64, *const Complex64);

fn trans(op: Transpose) -> i32 {
    match op {
        N => NO_TRANS,
        T => ffi::TRANS,
        H => ffi::CONJ_TRANS,
    }
}
fn shape(rows: usize, cols: usize, op: Transpose) -> (usize, usize) {
    if op == N {
        (rows, cols)
    } else {
        (cols, rows)
    }
}

impl Data {
    fn vec<T: Value>(&mut self, len: usize) -> Vec<T> {
        (0..len)
            .map(|_| T::make(self.next(), self.next()))
            .collect()
    }
    fn matrix<T: Value>(&mut self, rows: usize, cols: usize, pad: usize) -> Vec<T> {
        let mut data = self.vec::<T>(rows * (cols + pad));
        for row in data.chunks_exact_mut(cols + pad) {
            row[cols..].fill(T::make(-33., 15.));
        }
        data
    }
}

trait Value: MatrixScalar + Copy + Debug {
    type Prepared<'a>;
    fn make(re: f64, im: f64) -> Self;
    fn wide(self) -> Complex64;
    fn close(got: Self, expected: Self) -> bool;
    fn open_gemm(call: &Product<'_, Self>, out: &mut [Self]);
    fn open_gemv(case: &Case, options: GemvOptions<Self>, a: &[Self], x: &[Self], y: &mut [Self]);
    fn open_gbmv(case: &Case, a: &[Self], x: &[Self], y: &mut [Self]);
    fn open_syrk(case: &Case, a: &[Self], c: &mut [Self]);

    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    fn pack_x86<'a>(
        _: MatrixRef<'a, Self>,
        _: Transpose,
    ) -> Option<Box<dyn blas_rust::backend::KernelBackend + 'a>> {
        None
    }
    fn prepare<'a>(ctx: &Context, b: MatrixRef<'a, Self>) -> Self::Prepared<'a>;
    fn gpu(
        call: &Product<'_, Self>,
        ctx: &mut Context,
        out: &mut [Self],
        prepared: Option<&Self::Prepared<'_>>,
    ) -> Route;
}

struct Product<'a, T> {
    a: &'a [T],
    b: &'a [T],
    av: MatrixRef<'a, T>,
    bv: MatrixRef<'a, T>,
    case: &'a Case,
    options: GemmOptions<T>,
}
impl<T: Value> Product<'_, T> {
    fn output<'o>(&self, c: &'o mut [T]) -> MatrixMut<'o, T> {
        MatrixMut::with_stride(c, self.case.m, self.case.n, self.case.n + self.case.pad).unwrap()
    }
    fn cpu(&self, ctx: &mut Context, backend: Backend, c: &mut [T]) -> Route {
        let out = self.output(c);
        let workspace = if backend == Backend::Portable {
            &mut ctx.portable
        } else {
            &mut ctx.native
        };
        Route::cpu(
            workspace
                .mul_mat_into_with(self.av, self.bv, out, self.options)
                .unwrap(),
        )
    }
}

// Each precision uses the corresponding CBLAS ABI. Complex scalar
// coefficients are passed by address, and Complex32/64 have C layout.
macro_rules! open_kernels {
    ($gemm:path, $gemv:path, $gbmv:path, $syrk:path, $arg:expr) => {
        fn open_gemm(call: &Product<'_, Self>, c: &mut [Self]) {
            let Product {
                a,
                b,
                av,
                bv,
                case,
                options,
            } = call;
            unsafe {
                $gemm(
                    ROW,
                    trans(case.ta),
                    trans(case.tb),
                    case.m as i32,
                    case.n as i32,
                    case.k as i32,
                    $arg(&options.alpha),
                    a.as_ptr(),
                    av.row_stride() as i32,
                    b.as_ptr(),
                    bv.row_stride() as i32,
                    $arg(&options.beta),
                    c.as_mut_ptr(),
                    (case.n + case.pad) as i32,
                );
            }
        }
        fn open_gemv(
            case: &Case,
            options: GemvOptions<Self>,
            a: &[Self],
            x: &[Self],
            y: &mut [Self],
        ) {
            unsafe {
                $gemv(
                    ROW,
                    trans(case.ta),
                    case.m as i32,
                    case.n as i32,
                    $arg(&options.alpha),
                    a.as_ptr(),
                    (case.n + case.pad) as i32,
                    x.as_ptr(),
                    case.inc as i32,
                    $arg(&options.beta),
                    y.as_mut_ptr(),
                    case.inc as i32,
                );
            }
        }
        fn open_gbmv(case: &Case, a: &[Self], x: &[Self], y: &mut [Self]) {
            let alpha = Self::one();
            let beta = Self::zero();
            unsafe {
                $gbmv(
                    ROW,
                    trans(case.ta),
                    case.m as i32,
                    case.n as i32,
                    case.k as i32,
                    case.k as i32,
                    $arg(&alpha),
                    a.as_ptr(),
                    (2 * case.k + 1 + case.pad) as i32,
                    x.as_ptr(),
                    1,
                    $arg(&beta),
                    y.as_mut_ptr(),
                    1,
                );
            }
        }
        fn open_syrk(case: &Case, a: &[Self], c: &mut [Self]) {
            let alpha = Self::one();
            let beta = Self::zero();
            unsafe {
                $syrk(
                    ROW,
                    UPPER,
                    NO_TRANS,
                    case.m as i32,
                    case.k as i32,
                    $arg(&alpha),
                    a.as_ptr(),
                    (case.k + case.pad) as i32,
                    $arg(&beta),
                    c.as_mut_ptr(),
                    (case.m + case.pad) as i32,
                );
            }
        }
    };
}
macro_rules! cpu_gpu {
    () => {
        type Prepared<'a> = ();
        fn prepare(_: &Context, _: MatrixRef<'_, Self>) {}
        fn gpu(
            call: &Product<'_, Self>,
            ctx: &mut Context,
            out: &mut [Self],
            _: Option<&Self::Prepared<'_>>,
        ) -> Route {
            call.cpu(ctx, Backend::Native, out)
        }
    };
}
impl Value for f32 {
    #[cfg(not(any(feature = "metal", feature = "cuda")))]
    cpu_gpu!();
    #[cfg(any(feature = "metal", feature = "cuda"))]
    type Prepared<'a> = GpuRhs<'a>;
    fn make(re: f64, _: f64) -> Self {
        re as Self
    }
    fn wide(self) -> Complex64 {
        Complex64::new(f64::from(self), 0.)
    }
    fn close(got: Self, expected: Self) -> bool {
        got == expected || (got - expected).abs() <= 0.0005 * (1. + expected.abs())
    }
    open_kernels!(
        ffi::cblas_sgemm,
        cblas_sgemv,
        cblas_sgbmv,
        cblas_ssyrk,
        |x: &f32| *x
    );
    #[cfg(any(feature = "metal", feature = "cuda"))]
    fn prepare<'a>(ctx: &Context, b: MatrixRef<'a, Self>) -> Self::Prepared<'a> {
        ctx.gpu.prepare_rhs(b)
    }
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    fn pack_x86<'a>(
        b: MatrixRef<'a, Self>,
        op: Transpose,
    ) -> Option<Box<dyn blas_rust::backend::KernelBackend + 'a>> {
        Some(Box::new(blas_rust::backend::x86::PackedRhs::<f32>::new(
            crate::x86::cpu()?,
            b,
            op,
        )?))
    }

    #[cfg(any(feature = "metal", feature = "cuda"))]
    fn gpu(
        call: &Product<'_, Self>,
        ctx: &mut Context,
        c: &mut [Self],
        prepared: Option<&Self::Prepared<'_>>,
    ) -> Route {
        let out = call.output(c);
        let route = if let Some(b) = prepared {
            ctx.gpu
                .mul_mat_into_with_prepared_rhs(call.av, b, out, call.options)
        } else {
            ctx.gpu
                .mul_mat_into_with(call.av, call.bv, out, call.options)
        }
        .unwrap();
        match route {
            crate::gpu::Accelerated => Route::Gpu,
            crate::gpu::Cpu(cpu) => Route::cpu(cpu),
        }
    }
}
impl Value for f64 {
    fn make(re: f64, _: f64) -> Self {
        re
    }
    fn wide(self) -> Complex64 {
        Complex64::new(self, 0.)
    }
    fn close(got: Self, expected: Self) -> bool {
        got == expected || (got - expected).abs() <= 1e-10 * (1. + expected.abs())
    }
    open_kernels!(
        ffi::cblas_dgemm,
        cblas_dgemv,
        cblas_dgbmv,
        ffi::cblas_dsyrk,
        |x: &f64| *x
    );
    cpu_gpu!();
}
macro_rules! complex {
    ($ty:ty,$p:ty,$gemm:path,$gemv:path,$gbmv:path,$syrk:path) => {
        impl Value for $ty {
            fn make(re: f64, im: f64) -> Self {
                Self::new(re as $p, im as $p)
            }
            fn wide(self) -> Complex64 {
                Complex64::new(f64::from(self.re), f64::from(self.im))
            }
            fn close(got: Self, expected: Self) -> bool {
                <$p as Value>::close(got.re, expected.re)
                    && <$p as Value>::close(got.im, expected.im)
            }
            open_kernels!($gemm, $gemv, $gbmv, $syrk, |x: &$ty| std::ptr::from_ref(x));
            cpu_gpu!();
        }
    };
}
complex!(
    Complex32,
    f32,
    ffi::cblas_cgemm,
    cblas_cgemv,
    cblas_cgbmv,
    cblas_csyrk
);
complex!(
    Complex64,
    f64,
    ffi::cblas_zgemm,
    cblas_zgemv,
    cblas_zgbmv,
    cblas_zsyrk
);

fn wide_entry<V: Value>(a: MatrixRef<'_, V>, op: Transpose, i: usize, j: usize) -> Complex64 {
    match op {
        N => a[(i, j)].wide(),
        T => a[(j, i)].wide(),
        H => a[(j, i)].wide().conj(),
    }
}

fn reference_product<V: Value>(
    case: &Case,
    a: MatrixRef<'_, V>,
    b: MatrixRef<'_, V>,
    c: &mut [V],
    options: GemmOptions<V>,
) {
    let stride = case.n + case.pad;
    for i in 0..case.m {
        for j in 0..case.n {
            let sum = (0..case.k).fold(Complex64::zero(), |sum, p| {
                sum + wide_entry(a, options.op_a, i, p) * wide_entry(b, options.op_b, p, j)
            });
            let index = i * stride + j;
            let mut value = options.alpha.wide() * sum;
            if options.beta != V::zero() {
                value = value + options.beta.wide() * c[index].wide();
            }
            c[index] = V::make(value.re, value.im);
        }
    }
}

fn gemm<V: Value>(runner: &mut Runner, case: &Case, data: &mut Data) {
    if case.batch > 0 {
        return gemm_batch::<V>(runner, case, data);
    }
    let (ar, ac) = shape(case.m, case.k, case.ta);
    let (br, bc) = shape(case.k, case.n, case.tb);
    let a: Vec<_> = (0..case.blocks)
        .map(|_| data.matrix::<V>(ar, ac, case.pad))
        .collect();
    let b = data.matrix::<V>(br, bc, case.pad);
    let out = data.matrix::<V>(case.m, case.n, case.pad);
    let views: Vec<_> = a
        .iter()
        .map(|values| MatrixRef::with_stride(values, ar, ac, ac + case.pad).unwrap())
        .collect();
    let bv = MatrixRef::with_stride(&b, br, bc, bc + case.pad).unwrap();
    let start = Instant::now();
    let prepared = (case.prepared && runner.options.backends.contains(&Backend::Gpu))
        .then(|| V::prepare(&runner.ctx, bv));
    let setup = prepared
        .as_ref()
        .map_or(0., |_| start.elapsed().as_secs_f64() * 1e6);
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    let mut packed = if case.prepared && runner.options.backends.contains(&Backend::Native) {
        V::pack_x86(bv, case.tb)
    } else {
        None
    };
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    let setup = if packed.is_some() {
        start.elapsed().as_secs_f64() * 1e6
    } else {
        setup
    };
    let (alpha, beta) = if case.accumulate {
        (V::one(), V::one())
    } else if case.scaled {
        (V::make(0.75, 0.), V::make(-0.25, 0.))
    } else {
        (V::make(1., 0.), V::make(0., 0.))
    };
    let options = GemmOptions {
        op_a: case.ta,
        op_b: case.tb,
        alpha,
        beta,
    };
    let reference = (case
        .m
        .saturating_mul(case.n)
        .saturating_mul(case.k)
        .saturating_mul(case.blocks)
        <= 1 << 20)
        .then(|| {
            let mut reference = out.repeat(case.blocks);
            for (&a, c) in views.iter().zip(reference.chunks_exact_mut(out.len())) {
                reference_product(case, a, bv, c, options);
            }
            reference
        });
    runner.compare_with_reference(
        case,
        &out,
        case.accumulate || case.scaled,
        case.blocks,
        setup,
        V::close,
        reference.as_deref(),
        |ctx, mode, out, i| {
            let call = Product {
                a: black_box(&a[i]),
                b: black_box(&b),
                av: black_box(views[i]),
                bv: black_box(bv),
                case,
                options,
            };
            match mode {
                Backend::OpenBlas => {
                    V::open_gemm(&call, out);
                    Route::OpenBlas
                }
                #[cfg(all(feature = "x86", target_arch = "x86_64"))]
                Backend::Native if packed.is_some() => Route::cpu(
                    ctx.native
                        .mul_mat_into_using(
                            packed.as_deref_mut().unwrap(),
                            call.av,
                            call.bv,
                            call.output(out),
                            options,
                        )
                        .unwrap(),
                ),
                Backend::Gpu => V::gpu(&call, ctx, out, prepared.as_ref()),
                _ => call.cpu(ctx, mode, out),
            }
        },
    );
}

fn gemm_batch<V: Value>(runner: &mut Runner, case: &Case, data: &mut Data) {
    let (m, n, k) = (case.m, case.n, case.k);
    let a = data.vec::<V>(case.batch * m * k);
    let b = data.vec::<V>(case.batch * k * n);
    let seed = vec![V::zero(); case.batch * m * n];
    let products: Vec<_> = a
        .chunks_exact(m * k)
        .zip(b.chunks_exact(k * n))
        .map(|(a, b)| Product {
            a,
            b,
            av: MatrixRef::new(a, m, k).unwrap(),
            bv: MatrixRef::new(b, k, n).unwrap(),
            case,
            options: GemmOptions::default(),
        })
        .collect();
    let reference = (case
        .batch
        .saturating_mul(m)
        .saturating_mul(n)
        .saturating_mul(k)
        <= 1 << 20)
        .then(|| {
            let mut reference = seed.clone();
            for (product, c) in products.iter().zip(reference.chunks_exact_mut(m * n)) {
                reference_product(case, product.av, product.bv, c, product.options);
            }
            reference
        });
    runner.compare_with_reference(
        case,
        &seed,
        false,
        1,
        0.,
        V::close,
        reference.as_deref(),
        |ctx, mode, out, _| {
            // Each independent problem has the same shape and dispatch choice.
            let mut route = Route::Portable;
            for (product, c) in products.iter().zip(out.chunks_exact_mut(m * n)) {
                route = match mode {
                    Backend::OpenBlas => {
                        V::open_gemm(product, c);
                        Route::OpenBlas
                    }
                    Backend::Gpu => V::gpu(product, ctx, c, None),
                    _ => product.cpu(ctx, mode, c),
                };
            }
            route
        },
    );
}

fn gemv<V: Value>(runner: &mut Runner, case: &Case, data: &mut Data) {
    let a: Vec<_> = (0..case.blocks)
        .map(|_| data.matrix::<V>(case.m, case.n, case.pad))
        .collect();
    let views: Vec<_> = a
        .iter()
        .map(|values| MatrixRef::with_stride(values, case.m, case.n, case.n + case.pad).unwrap())
        .collect();
    let (y_len, x_len) = shape(case.m, case.n, case.ta);
    let last = |len: usize| (len - 1) * case.inc.unsigned_abs();
    let begin = |len| if case.inc < 0 { last(len) } else { 0 };
    let x = data.vec::<V>(last(x_len) + 1);
    let y = data.vec::<V>(last(y_len) + 1);
    let (alpha, beta) = if case.scaled {
        (V::make(0.75, 0.), V::make(-0.25, 0.))
    } else {
        (V::make(1., 0.), V::make(0., 0.))
    };
    let options = GemvOptions {
        op: case.ta,
        alpha,
        beta,
    };
    let reference =
        (case.m.saturating_mul(case.n).saturating_mul(case.blocks) <= 1 << 20).then(|| {
            let x = Strided::new(&x, begin(x_len), case.inc, x_len).unwrap();
            let mut reference = y.repeat(case.blocks);
            for (&a, out) in views.iter().zip(reference.chunks_exact_mut(y.len())) {
                let mut out = StridedMut::new(out, begin(y_len), case.inc, y_len).unwrap();
                for (i, value) in out.iter_mut().enumerate() {
                    let sum = x
                        .iter()
                        .enumerate()
                        .fold(Complex64::zero(), |sum, (j, &x)| {
                            sum + wide_entry(a, options.op, i, j) * x.wide()
                        });
                    let mut result = alpha.wide() * sum;
                    if beta != V::zero() {
                        result = result + beta.wide() * value.wide();
                    }
                    *value = V::make(result.re, result.im);
                }
            }
            reference
        });
    runner.compare_with_reference(
        case,
        &y,
        case.scaled,
        case.blocks,
        0.,
        V::close,
        reference.as_deref(),
        |ctx, mode, out, i| {
            if mode == Backend::OpenBlas {
                V::open_gemv(case, options, black_box(&a[i]), black_box(&x), out);
                Route::OpenBlas
            } else if case.inc == 1 {
                let ws = if mode == Backend::Portable {
                    &mut ctx.portable
                } else {
                    &mut ctx.native
                };
                match ws
                    .mul_vec_into_with(black_box(views[i]), black_box(&x), out, options)
                    .unwrap()
                {
                    GemvBackend::Sme2 => Route::Sme,
                    GemvBackend::Custom("avx512" | "avx2") => Route::X86,
                    _ => Route::Portable,
                }
            } else {
                let x = Strided::new(&x, begin(x_len), case.inc, x_len).unwrap();
                let y = StridedMut::new(out, begin(y_len), case.inc, y_len).unwrap();
                if level2::gemv_strided_dispatch(
                    options.op,
                    options.alpha,
                    views[i],
                    x,
                    options.beta,
                    y,
                )
                .unwrap()
                {
                    Route::X86
                } else {
                    Route::Portable
                }
            }
        },
    );
}

fn gbmv<V: Value>(runner: &mut Runner, case: &Case, data: &mut Data) {
    let (m, n, k) = (case.m, case.n, case.k);
    let width = 2 * k + 1;
    let a = data.matrix::<V>(m, width, case.pad);
    let av = MatrixRef::with_stride(&a, m, width, width + case.pad).unwrap();
    let (y_len, x_len) = shape(m, n, case.ta);
    let x = data.vec::<V>(x_len);
    let y = data.vec::<V>(y_len);
    runner.compare(case, &y, false, 1, 0., V::close, |_, mode, out, _| {
        if mode == Backend::OpenBlas {
            V::open_gbmv(case, &a, &x, out);
            Route::OpenBlas
        } else {
            level2::gbmv(case.ta, V::one(), av, n, k, k, &x, V::zero(), out).unwrap();
            Route::Portable
        }
    });
}

fn block_workspace(ctx: &mut Context, mode: Backend) -> &mut blas_rust::GemmWorkspace {
    if mode == Backend::Portable {
        &mut ctx.portable
    } else {
        &mut ctx.native
    }
}

fn mirror_route(mode: Backend, call: impl FnOnce() -> Result<(), blas_rust::MatrixError>) -> Route {
    let (result, native) =
        blas_rust::lapack::benchmark::with_cpu_backend(mode == Backend::Portable, call);
    result.unwrap();
    if native {
        Route::X86
    } else {
        Route::Portable
    }
}

fn block_route(sme: bool) -> Route {
    if sme {
        Route::LapackSme
    } else {
        Route::Portable
    }
}

fn syrk<V: Value>(runner: &mut Runner, case: &Case, data: &mut Data) {
    let (n, k, pad) = (case.m, case.k, case.pad);
    let a = data.matrix::<V>(n, k, pad);
    let av = MatrixRef::with_stride(&a, n, k, k + pad).unwrap();
    let c = data.matrix::<V>(n, n, pad);
    runner.compare(case, &c, false, 1, 0., V::close, |ctx, mode, out, _| {
        if mode == Backend::OpenBlas {
            V::open_syrk(case, &a, out);
            Route::OpenBlas
        } else {
            let cv = MatrixMut::with_stride(out, n, n, n + pad).unwrap();
            block_route(
                block_workspace(ctx, mode)
                    .syrk(V::one(), av, N, Triangle::Upper, V::zero(), cv)
                    .unwrap(),
            )
        }
    });
}

fn structured(runner: &mut Runner, case: &Case, data: &mut Data) {
    let Case {
        m, n, k, pad, op, ..
    } = *case;
    let a_cols = match op {
        Op::Tbsv => k + 1,
        Op::Syr2k => k,
        _ => m,
    };
    let mut a = data.matrix::<f64>(m, a_cols, pad);
    if op == Op::Tbsv {
        for row in a.chunks_exact_mut(a_cols + pad) {
            row[0] = 1.5;
            for value in &mut row[1..a_cols] {
                *value *= 0.5 / a_cols as f64;
            }
        }
    } else if matches!(op, Op::Trmv | Op::Trsv | Op::Trmm | Op::Trsm) {
        for (i, row) in a.chunks_exact_mut(a_cols + pad).enumerate() {
            for v in &mut row[i + 1..m] {
                *v *= 0.5 / m as f64;
            }
            row[i] = 1.5;
        }
    }
    let av = MatrixRef::with_stride(&a, m, a_cols, a_cols + pad).unwrap();
    let matrix_output = case.level() == 3 || op == Op::Ger;
    let out_cols = if op == Op::Syr2k { m } else { n };
    let out = if matrix_output {
        data.matrix::<f64>(m, out_cols, pad)
    } else {
        data.vec::<f64>(m)
    };
    let x = data.vec::<f64>(m);
    let y = (op == Op::Ger).then(|| data.vec::<f64>(n));
    let b_cols = if op == Op::Syr2k { k } else { n };
    let b = matches!(op, Op::Symm | Op::Syr2k).then(|| data.matrix::<f64>(m, b_cols, pad));
    let bv = b
        .as_ref()
        .map(|b| MatrixRef::with_stride(b, m, b_cols, b_cols + pad).unwrap());
    let (m, n, k, lda, ldb, ldc) = (
        m as i32,
        n as i32,
        k as i32,
        (a_cols + pad) as i32,
        (b_cols + pad) as i32,
        (out_cols + pad) as i32,
    );
    let reset = matches!(
        op,
        Op::Ger | Op::Trmv | Op::Trsv | Op::Tbsv | Op::Trmm | Op::Trsm
    );
    runner.compare(case, &out, reset, 1, 0., f64::close, |ctx, mode, out, _| {
        if mode == Backend::OpenBlas {
            unsafe {
                match op {
                    Op::Symv => cblas_dsymv(
                        ROW,
                        if case.triangle == Triangle::Upper {
                            UPPER
                        } else {
                            ffi::LOWER
                        },
                        m,
                        1.,
                        a.as_ptr(),
                        lda,
                        x.as_ptr(),
                        1,
                        0.,
                        out.as_mut_ptr(),
                        1,
                    ),
                    Op::Trsv => cblas_dtrsv(
                        ROW,
                        UPPER,
                        trans(case.ta),
                        NON_UNIT,
                        m,
                        a.as_ptr(),
                        lda,
                        out.as_mut_ptr(),
                        1,
                    ),
                    Op::Trmv => cblas_dtrmv(
                        ROW,
                        UPPER,
                        trans(case.ta),
                        NON_UNIT,
                        m,
                        a.as_ptr(),
                        lda,
                        out.as_mut_ptr(),
                        1,
                    ),
                    Op::Tbsv => cblas_dtbsv(
                        ROW,
                        UPPER,
                        trans(case.ta),
                        NON_UNIT,
                        m,
                        k,
                        a.as_ptr(),
                        lda,
                        out.as_mut_ptr(),
                        1,
                    ),
                    Op::Ger => cblas_dger(
                        ROW,
                        m,
                        n,
                        1.,
                        x.as_ptr(),
                        1,
                        y.as_ref().unwrap().as_ptr(),
                        1,
                        out.as_mut_ptr(),
                        ldc,
                    ),
                    Op::Syr2k => ffi::cblas_dsyr2k(
                        ROW,
                        UPPER,
                        NO_TRANS,
                        m,
                        k,
                        1.,
                        a.as_ptr(),
                        lda,
                        b.as_ref().unwrap().as_ptr(),
                        ldb,
                        0.,
                        out.as_mut_ptr(),
                        ldc,
                    ),
                    Op::Symm => ffi::cblas_dsymm(
                        ROW,
                        LEFT,
                        UPPER,
                        m,
                        n,
                        1.,
                        a.as_ptr(),
                        lda,
                        b.as_ref().unwrap().as_ptr(),
                        ldb,
                        0.,
                        out.as_mut_ptr(),
                        ldc,
                    ),
                    Op::Trmm => ffi::cblas_dtrmm(
                        ROW,
                        LEFT,
                        UPPER,
                        NO_TRANS,
                        NON_UNIT,
                        m,
                        n,
                        1.,
                        a.as_ptr(),
                        lda,
                        out.as_mut_ptr(),
                        ldc,
                    ),
                    Op::Trsm => ffi::cblas_dtrsm(
                        ROW,
                        LEFT,
                        UPPER,
                        NO_TRANS,
                        NON_UNIT,
                        m,
                        n,
                        1.,
                        a.as_ptr(),
                        lda,
                        out.as_mut_ptr(),
                        ldc,
                    ),
                    _ => unreachable!(),
                }
            }
            Route::OpenBlas
        } else {
            let tri = Triangle::Upper;
            let diag = Diagonal::NonUnit;
            let output =
                |out| MatrixMut::with_stride(out, m as usize, out_cols, ldc as usize).unwrap();
            match op {
                Op::Symv => {
                    return mirror_route(mode, || level2::symv(case.triangle, 1., av, &x, 0., out))
                }
                Op::Trsv => level2::trsv(tri, case.ta, diag, av, out),
                Op::Trmv => level2::trmv(tri, case.ta, diag, av, out),
                Op::Tbsv => level2::tbsv(tri, case.ta, diag, av, k as usize, out),
                Op::Ger => level2::ger(1., &x, y.as_ref().unwrap(), output(out)),
                Op::Syr2k => {
                    return block_route(
                        block_workspace(ctx, mode)
                            .syr2k(1., av, bv.unwrap(), N, tri, 0., output(out))
                            .unwrap(),
                    )
                }
                Op::Symm => {
                    return block_route(
                        block_workspace(ctx, mode)
                            .symm(1., av, bv.unwrap(), Side::Left, tri, 0., output(out))
                            .unwrap(),
                    )
                }
                Op::Trmm => {
                    return block_route(
                        block_workspace(ctx, mode)
                            .trmm(1., av, N, Side::Left, tri, diag, output(out))
                            .unwrap(),
                    )
                }
                Op::Trsm => {
                    return block_route(
                        block_workspace(ctx, mode)
                            .trsm(1., av, N, Side::Left, tri, diag, output(out))
                            .unwrap(),
                    )
                }
                _ => unreachable!(),
            }
            .unwrap();
            Route::Portable
        }
    });
}

fn structured_complex(runner: &mut Runner, case: &Case, data: &mut Data) {
    use Op::{Gerc, Hemm, Hemv, Her2k, Herk};
    type C = Complex64;
    let (m, n, k) = (case.m, case.n, case.k);
    let a_cols = if matches!(case.op, Herk | Her2k) {
        k
    } else {
        m
    };
    let a = data.matrix::<C>(m, a_cols, 0);
    let av = MatrixRef::new(&a, m, a_cols).unwrap();
    let c_cols = if matches!(case.op, Hemm | Gerc) { n } else { m };
    let seed = if case.op == Hemv {
        data.vec::<C>(m)
    } else {
        data.matrix::<C>(m, c_cols, 0)
    };
    let (x, y) = if matches!(case.op, Hemv | Gerc) {
        (data.vec::<C>(m), data.vec::<C>(n))
    } else {
        (vec![], vec![])
    };
    let b_cols = if case.op == Her2k { k } else { n };
    let b = matches!(case.op, Hemm | Her2k).then(|| data.matrix::<C>(m, b_cols, 0));
    let bv = b.as_ref().map(|b| MatrixRef::new(b, m, b_cols).unwrap());
    let (mi, ni, ki, lda, ldb, ldc) = (
        m as i32,
        n as i32,
        k as i32,
        a_cols as i32,
        b_cols as i32,
        c_cols as i32,
    );
    let one = C::one();
    let alpha = C::new(0.75, 0.125);
    let zero = C::zero();
    runner.compare(
        case,
        &seed,
        case.op == Gerc,
        1,
        0.,
        C::close,
        |ctx, mode, out, _| {
            if mode == Backend::OpenBlas {
                unsafe {
                    match case.op {
                        Hemv => cblas_zhemv(
                            ROW,
                            UPPER,
                            mi,
                            &one,
                            a.as_ptr(),
                            lda,
                            x.as_ptr(),
                            1,
                            &zero,
                            out.as_mut_ptr(),
                            1,
                        ),
                        Gerc => cblas_zgerc(
                            ROW,
                            mi,
                            ni,
                            &alpha,
                            x.as_ptr(),
                            1,
                            y.as_ptr(),
                            1,
                            out.as_mut_ptr(),
                            ldc,
                        ),
                        Hemm => ffi::cblas_zhemm(
                            ROW,
                            LEFT,
                            UPPER,
                            mi,
                            ni,
                            &one,
                            a.as_ptr(),
                            lda,
                            b.as_ref().unwrap().as_ptr(),
                            ldb,
                            &zero,
                            out.as_mut_ptr(),
                            ldc,
                        ),
                        Herk => ffi::cblas_zherk(
                            ROW,
                            UPPER,
                            NO_TRANS,
                            mi,
                            ki,
                            1.,
                            a.as_ptr(),
                            lda,
                            0.,
                            out.as_mut_ptr(),
                            ldc,
                        ),
                        Her2k => ffi::cblas_zher2k(
                            ROW,
                            UPPER,
                            NO_TRANS,
                            mi,
                            ki,
                            &alpha,
                            a.as_ptr(),
                            lda,
                            b.as_ref().unwrap().as_ptr(),
                            ldb,
                            0.,
                            out.as_mut_ptr(),
                            ldc,
                        ),
                        _ => unreachable!(),
                    }
                }
                Route::OpenBlas
            } else {
                let tri = Triangle::Upper;
                let output = |out| MatrixMut::new(out, m, c_cols).unwrap();
                match case.op {
                    Hemv => {
                        return mirror_route(mode, || level2::hemv(tri, one, av, &x, zero, out))
                    }
                    Gerc => level2::gerc(alpha, &x, &y, output(out)),
                    Hemm => {
                        return block_route(
                            block_workspace(ctx, mode)
                                .hemm(one, av, bv.unwrap(), Side::Left, tri, zero, output(out))
                                .unwrap(),
                        )
                    }
                    Herk => {
                        return block_route(
                            block_workspace(ctx, mode)
                                .herk(1., av, N, tri, 0., output(out))
                                .unwrap(),
                        )
                    }
                    Her2k => {
                        return block_route(
                            block_workspace(ctx, mode)
                                .her2k(alpha, av, bv.unwrap(), N, tri, 0., output(out))
                                .unwrap(),
                        )
                    }
                    _ => unreachable!(),
                }
                .unwrap();
                Route::Portable
            }
        },
    );
}

pub fn run(runner: &mut Runner, case: &Case) {
    // Derive each fixture seed from the case ID so filters and tiers
    // keep identical inputs. Use a fixed hash instead of RandomState.
    let mut data = Data::new(runner.options.seed, case.id());
    match (case.op, case.precision) {
        (Op::Syr | Op::Syr2 | Op::Spr | Op::Spr2 | Op::Her | Op::Her2 | Op::Hpr | Op::Hpr2, _) => {
            rank_update_kernels::run(runner, case, &mut data)
        }
        (
            Op::DotPrecise
            | Op::DotPreciseWithOffset
            | Op::ScalReal
            | Op::Rotg
            | Op::Rotm
            | Op::Rotmg,
            _,
        ) => extra_vector_kernels::run(runner, case, &mut data),
        (Op::Gemm, Precision::S) => gemm::<f32>(runner, case, &mut data),
        (Op::Gemm, Precision::D) => gemm::<f64>(runner, case, &mut data),
        (Op::Gemm, Precision::C) => gemm::<Complex32>(runner, case, &mut data),
        (Op::Gemm, Precision::Z) => gemm::<Complex64>(runner, case, &mut data),
        (Op::Gemv, Precision::S) => gemv::<f32>(runner, case, &mut data),
        (Op::Gemv, Precision::D) => gemv::<f64>(runner, case, &mut data),
        (Op::Gemv, Precision::C) => gemv::<Complex32>(runner, case, &mut data),
        (Op::Gemv, Precision::Z) => gemv::<Complex64>(runner, case, &mut data),
        (Op::Gbmv, Precision::S) => gbmv::<f32>(runner, case, &mut data),
        (Op::Gbmv, Precision::D) => gbmv::<f64>(runner, case, &mut data),
        (Op::Gbmv, Precision::C) => gbmv::<Complex32>(runner, case, &mut data),
        (Op::Gbmv, Precision::Z) => gbmv::<Complex64>(runner, case, &mut data),
        (Op::Syrk, Precision::S) => syrk::<f32>(runner, case, &mut data),
        (Op::Syrk, Precision::D) => syrk::<f64>(runner, case, &mut data),
        (Op::Syrk, Precision::C) => syrk::<Complex32>(runner, case, &mut data),
        (Op::Syrk, Precision::Z) => syrk::<Complex64>(runner, case, &mut data),
        (Op::Sbmv | Op::Spmv, Precision::S) => {
            compact_kernels::symmetric_f32(runner, case, &mut data)
        }
        (Op::Sbmv | Op::Spmv, Precision::D) => compact_kernels::symmetric(runner, case, &mut data),
        (Op::Hbmv | Op::Hpmv, Precision::C) => {
            compact_kernels::hermitian_f32(runner, case, &mut data)
        }
        (Op::Hbmv | Op::Hpmv, Precision::Z) => compact_kernels::hermitian(runner, case, &mut data),
        (Op::Ger | Op::Symv | Op::Symm | Op::Syr2k, Precision::S) => {
            structured_kernels::single(runner, case, &mut data)
        }
        (
            Op::Ger | Op::Gerc | Op::Hemv | Op::Symm | Op::Hemm | Op::Syr2k | Op::Herk | Op::Her2k,
            Precision::C,
        ) => structured_kernels::complex_single(runner, case, &mut data),
        (Op::Ger | Op::Symm | Op::Syr2k, Precision::Z) => {
            structured_kernels::complex_double(runner, case, &mut data)
        }
        (
            Op::Trmv | Op::Trsv | Op::Tbmv | Op::Tbsv | Op::Tpmv | Op::Tpsv | Op::Trmm | Op::Trsm,
            Precision::S,
        ) => triangular_kernels::single(runner, case, &mut data),
        (
            Op::Trmv | Op::Trsv | Op::Tbmv | Op::Tbsv | Op::Tpmv | Op::Tpsv | Op::Trmm | Op::Trsm,
            Precision::C,
        ) => triangular_kernels::complex_single(runner, case, &mut data),
        (
            Op::Trmv | Op::Trsv | Op::Tbmv | Op::Tbsv | Op::Tpmv | Op::Tpsv | Op::Trmm | Op::Trsm,
            Precision::Z,
        ) => triangular_kernels::complex_double(runner, case, &mut data),
        (Op::Tbmv | Op::Tpmv | Op::Tpsv, Precision::D) => {
            compact_kernels::triangular(runner, case, &mut data)
        }
        (Op::Tbsv, Precision::D) if case.triangle == Triangle::Lower => {
            compact_kernels::triangular(runner, case, &mut data)
        }
        (_, Precision::Z) if case.level() > 1 => structured_complex(runner, case, &mut data),
        (_, _) if case.level() == 1 => vector_kernels::run(runner, case, &mut data),
        (_, Precision::D) => structured(runner, case, &mut data),
        _ => unreachable!(),
    }
}
