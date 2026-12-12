use super::cases::{Case, Op, Precision};
use super::{ffi, Backend, Context, Route, Runner};
use blas_rust::{
    level2, level3, Complex32, Complex64, Diagonal, GemmOptions, GemvBackend, GemvOptions,
    MatrixMut, MatrixRef, MatrixScalar, MetalGemmBackend, MetalRhs, MetalWorkspace, Side, Strided,
    StridedMut, Transpose, Triangle, Vector, VectorMut,
};
use std::fmt::Debug;
use std::hint::black_box;
use std::time::Instant;

use ffi::{LEFT, NON_UNIT, NO_TRANS, ROW_MAJOR as ROW, UPPER};
use Transpose::{ConjugateTranspose as H, None as N, Transpose as T};

#[link(name = "openblas")]
extern "C" {
    pub fn openblas_get_corename() -> *const std::ffi::c_char;
    pub fn openblas_get_num_threads() -> i32;

    fn cblas_saxpy(n: i32, alpha: f32, x: *const f32, ix: i32, y: *mut f32, iy: i32);
    fn cblas_daxpy(n: i32, alpha: f64, x: *const f64, ix: i32, y: *mut f64, iy: i32);
    fn cblas_sdot(n: i32, x: *const f32, ix: i32, y: *const f32, iy: i32) -> f32;
    fn cblas_ddot(n: i32, x: *const f64, ix: i32, y: *const f64, iy: i32) -> f64;
    fn cblas_snrm2(n: i32, x: *const f32, ix: i32) -> f32;
    fn cblas_dnrm2(n: i32, x: *const f64, ix: i32) -> f64;
    fn cblas_scopy(n: i32, x: *const f32, ix: i32, y: *mut f32, iy: i32);
    fn cblas_dcopy(n: i32, x: *const f64, ix: i32, y: *mut f64, iy: i32);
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
    fn cblas_dgbmv(
        layout: i32,
        op: i32,
        m: i32,
        n: i32,
        kl: i32,
        ku: i32,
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
}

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

struct Data(u64);
impl Data {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((self.0 >> 48) as i32 - 32768) as f64) / 32768.
    }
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
    fn close(got: Self, expected: Self) -> bool;
    fn open_gemm(call: &Product<'_, Self>, out: &mut [Self]);
    fn open_gemv(case: &Case, options: GemvOptions<Self>, a: &[Self], x: &[Self], y: &mut [Self]);

    fn cpu_gemv(
        ctx: &Context,
        backend: Backend,
        a: MatrixRef<'_, Self>,
        x: &[Self],
        y: &mut [Self],
        options: GemvOptions<Self>,
    ) -> Route {
        let _ = (ctx, backend);
        a.mul_vec_into_with(x, y, options).unwrap();
        Route::Portable
    }
    fn prepare<'a>(ctx: &MetalWorkspace, b: MatrixRef<'a, Self>) -> Self::Prepared<'a>;
    fn metal(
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
    ($gemm:path, $gemv:path, $arg:expr) => {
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
                    1,
                    $arg(&options.beta),
                    y.as_mut_ptr(),
                    1,
                );
            }
        }
    };
}
macro_rules! cpu_metal {
    () => {
        type Prepared<'a> = ();
        fn prepare(_: &MetalWorkspace, _: MatrixRef<'_, Self>) {}
        fn metal(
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
    type Prepared<'a> = MetalRhs<'a>;
    fn make(re: f64, _: f64) -> Self {
        re as Self
    }
    fn close(got: Self, expected: Self) -> bool {
        got == expected || (got - expected).abs() <= 0.0005 * (1. + expected.abs())
    }
    open_kernels!(ffi::cblas_sgemm, cblas_sgemv, |x: &f32| *x);
    fn prepare<'a>(ctx: &MetalWorkspace, b: MatrixRef<'a, Self>) -> Self::Prepared<'a> {
        ctx.prepare_rhs(b)
    }
    fn cpu_gemv(
        ctx: &Context,
        backend: Backend,
        a: MatrixRef<'_, Self>,
        x: &[Self],
        y: &mut [Self],
        options: GemvOptions<Self>,
    ) -> Route {
        if backend == Backend::Portable {
            a.mul_vec_into_with(x, y, options).unwrap();
            Route::Portable
        } else {
            match a
                .mul_vec_into_with_sme_f32(x, y, options, ctx.sme.as_ref())
                .unwrap()
            {
                GemvBackend::Sme2 => Route::Sme,
                GemvBackend::Portable => Route::Portable,
            }
        }
    }
    fn metal(
        call: &Product<'_, Self>,
        ctx: &mut Context,
        c: &mut [Self],
        prepared: Option<&Self::Prepared<'_>>,
    ) -> Route {
        let out = call.output(c);
        let route = if let Some(b) = prepared {
            ctx.metal
                .mul_mat_into_with_prepared_rhs(call.av, b, out, call.options)
        } else {
            ctx.metal
                .mul_mat_into_with(call.av, call.bv, out, call.options)
        }
        .unwrap();
        match route {
            MetalGemmBackend::Metal => Route::Gpu,
            MetalGemmBackend::Cpu(cpu) => Route::cpu(cpu),
        }
    }
}
impl Value for f64 {
    fn make(re: f64, _: f64) -> Self {
        re
    }
    fn close(got: Self, expected: Self) -> bool {
        got == expected || (got - expected).abs() <= 1e-10 * (1. + expected.abs())
    }
    open_kernels!(ffi::cblas_dgemm, cblas_dgemv, |x: &f64| *x);
    cpu_metal!();
    fn cpu_gemv(
        ctx: &Context,
        backend: Backend,
        a: MatrixRef<'_, Self>,
        x: &[Self],
        y: &mut [Self],
        options: GemvOptions<Self>,
    ) -> Route {
        if backend == Backend::Portable {
            a.mul_vec_into_with(x, y, options).unwrap();
            Route::Portable
        } else {
            match a
                .mul_vec_into_with_sme(x, y, options, ctx.sme.as_ref())
                .unwrap()
            {
                GemvBackend::Sme2 => Route::Sme,
                _ => Route::Portable,
            }
        }
    }
}
macro_rules! complex {
    ($ty:ty,$p:ty,$gemm:path,$gemv:path) => {
        impl Value for $ty {
            fn make(re: f64, im: f64) -> Self {
                Self::new(re as $p, im as $p)
            }
            fn close(got: Self, expected: Self) -> bool {
                <$p as Value>::close(got.re, expected.re)
                    && <$p as Value>::close(got.im, expected.im)
            }
            open_kernels!($gemm, $gemv, |x: &$ty| std::ptr::from_ref(x));
            cpu_metal!();
        }
    };
}
complex!(Complex32, f32, ffi::cblas_cgemm, cblas_cgemv);
complex!(Complex64, f64, ffi::cblas_zgemm, cblas_zgemv);

fn gemm<V: Value>(runner: &mut Runner, case: &Case, data: &mut Data) {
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
    let prepared = (case.prepared && runner.options.backends.contains(&Backend::Metal))
        .then(|| V::prepare(&runner.ctx.metal, bv));
    let setup = prepared
        .as_ref()
        .map_or(0., |_| start.elapsed().as_secs_f64() * 1e6);
    let (alpha, beta) = if case.scaled {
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
    runner.compare(
        case,
        &out,
        false,
        case.blocks,
        setup,
        V::close,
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
                Backend::Metal => V::metal(&call, ctx, out, prepared.as_ref()),
                _ => call.cpu(ctx, mode, out),
            }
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
    let x = data.vec::<V>(x_len);
    let y = data.vec::<V>(y_len);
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
    runner.compare(
        case,
        &y,
        false,
        case.blocks,
        0.,
        V::close,
        |ctx, mode, out, i| {
            if mode == Backend::OpenBlas {
                V::open_gemv(case, options, black_box(&a[i]), black_box(&x), out);
                Route::OpenBlas
            } else {
                V::cpu_gemv(ctx, mode, black_box(views[i]), black_box(&x), out, options)
            }
        },
    );
}

macro_rules! vectors {
    ($name:ident,$ty:ty,$axpy:path,$dot:path,$norm:path,$copy:path) => {
        fn $name(runner: &mut Runner, case: &Case, data: &mut Data) {
            let len = case.m;
            let inc = case.inc;
            let last = (len - 1) * inc.unsigned_abs();
            let start = if inc < 0 { last } else { 0 };
            let x = data.vec::<$ty>(last + 1);
            let y = data.vec::<$ty>(last + 1);
            let xs = Strided::new(&x, start, inc, len).unwrap();
            let ys = Strided::new(&y, start, inc, len).unwrap();
            let (n, step) = (len as i32, inc as i32);
            let is_scalar = matches!(case.op, Op::Dot | Op::Norm);
            let seed = if is_scalar { &y[..1] } else { &y };
            runner.compare(
                case,
                seed,
                case.op == Op::Axpy,
                1,
                0.,
                <$ty>::close,
                |_, mode, out, _| {
                    if mode == Backend::OpenBlas {
                        unsafe {
                            match case.op {
                                Op::Axpy => $axpy(n, 0.5, x.as_ptr(), step, out.as_mut_ptr(), step),
                                Op::Copy => $copy(n, x.as_ptr(), step, out.as_mut_ptr(), step),
                                Op::Dot => out[0] = $dot(n, x.as_ptr(), step, y.as_ptr(), step),
                                Op::Norm => out[0] = $norm(n, x.as_ptr(), step),
                                _ => unreachable!(),
                            }
                        }
                        Route::OpenBlas
                    } else {
                        match (case.op, inc) {
                            (Op::Axpy, 1) => out.add_scaled(0.5, black_box(&x)).unwrap(),
                            (Op::Copy, 1) => out.copy_from_slice(black_box(&x)),
                            (Op::Dot, 1) => {
                                out[0] = black_box(x.as_slice())
                                    .dot(black_box(y.as_slice()))
                                    .unwrap()
                            }
                            (Op::Norm, 1) => out[0] = black_box(x.as_slice()).norm(),
                            (Op::Axpy, _) => StridedMut::new(out, start, inc, len)
                                .unwrap()
                                .add_scaled(0.5, &xs)
                                .unwrap(),
                            (Op::Copy, _) => StridedMut::new(out, start, inc, len)
                                .unwrap()
                                .copy_from(&xs)
                                .unwrap(),
                            (Op::Dot, _) => out[0] = black_box(&xs).dot(black_box(&ys)).unwrap(),
                            (Op::Norm, _) => out[0] = black_box(&xs).norm(),
                            _ => unreachable!(),
                        }
                        Route::Portable
                    }
                },
            );
        }
    };
}
vectors!(
    vectors_f32,
    f32,
    cblas_saxpy,
    cblas_sdot,
    cblas_snrm2,
    cblas_scopy
);
vectors!(
    vectors_f64,
    f64,
    cblas_daxpy,
    cblas_ddot,
    cblas_dnrm2,
    cblas_dcopy
);

fn structured(runner: &mut Runner, case: &Case, data: &mut Data) {
    let Case {
        m, n, k, pad, op, ..
    } = *case;
    let a_cols = match op {
        Op::Gbmv => 2 * k + 1,
        Op::Syrk => k,
        _ => m,
    };
    let mut a = data.matrix::<f64>(m, a_cols, pad);
    if matches!(op, Op::Trsv | Op::Trmm | Op::Trsm) {
        for (i, row) in a.chunks_exact_mut(a_cols + pad).enumerate() {
            for v in &mut row[i + 1..m] {
                *v *= 0.5 / m as f64;
            }
            row[i] = 1.5;
        }
    }
    let av = MatrixRef::with_stride(&a, m, a_cols, a_cols + pad).unwrap();
    let matrix_output = case.level() == 3;
    let out_cols = if op == Op::Syrk { m } else { n };
    let out = if matrix_output {
        data.matrix::<f64>(m, out_cols, pad)
    } else {
        data.vec::<f64>(m)
    };
    let x = data.vec::<f64>(m);
    let b = data.matrix::<f64>(m, n, pad);
    let bv = MatrixRef::with_stride(&b, m, n, n + pad).unwrap();
    let (m, n, k, lda, ldb, ldc) = (
        m as i32,
        n as i32,
        k as i32,
        (a_cols + pad) as i32,
        (n + pad) as i32,
        (out_cols + pad) as i32,
    );
    let reset = matches!(op, Op::Trsv | Op::Trmm | Op::Trsm);
    runner.compare(case, &out, reset, 1, 0., f64::close, |_, mode, out, _| {
        if mode == Backend::OpenBlas {
            unsafe {
                match op {
                    Op::Symv => cblas_dsymv(
                        ROW,
                        UPPER,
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
                    Op::Gbmv => cblas_dgbmv(
                        ROW,
                        NO_TRANS,
                        m,
                        n,
                        k,
                        k,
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
                        NO_TRANS,
                        NON_UNIT,
                        m,
                        a.as_ptr(),
                        lda,
                        out.as_mut_ptr(),
                        1,
                    ),
                    Op::Syrk => ffi::cblas_dsyrk(
                        ROW,
                        UPPER,
                        NO_TRANS,
                        m,
                        k,
                        1.,
                        a.as_ptr(),
                        lda,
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
                        b.as_ptr(),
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
                Op::Symv => level2::symv(tri, 1., av, &x, 0., out),
                Op::Gbmv => {
                    level2::gbmv(N, 1., av, n as usize, k as usize, k as usize, &x, 0., out)
                }
                Op::Trsv => level2::trsv(tri, N, diag, av, out),
                Op::Syrk => level3::syrk(1., av, N, tri, 0., output(out)),
                Op::Symm => level3::symm(1., av, bv, Side::Left, tri, 0., output(out)),
                Op::Trmm => level3::trmm(1., av, N, Side::Left, tri, diag, output(out)),
                Op::Trsm => level3::trsm(1., av, N, Side::Left, tri, diag, output(out)),
                _ => unreachable!(),
            }
            .unwrap();
            Route::Portable
        }
    });
}

fn herk(runner: &mut Runner, case: &Case, data: &mut Data) {
    let (m, k) = (case.m, case.k);
    let a = data.matrix::<Complex64>(m, k, 0);
    let av = MatrixRef::new(&a, m, k).unwrap();
    let y = data.matrix::<Complex64>(m, m, 0);
    runner.compare(
        case,
        &y,
        false,
        1,
        0.,
        Complex64::close,
        |_, mode, out, _| {
            if mode == Backend::OpenBlas {
                unsafe {
                    ffi::cblas_zherk(
                        ROW,
                        UPPER,
                        NO_TRANS,
                        m as i32,
                        k as i32,
                        1.,
                        a.as_ptr(),
                        k as i32,
                        0.,
                        out.as_mut_ptr(),
                        m as i32,
                    );
                }
                Route::OpenBlas
            } else {
                level3::herk(
                    1.,
                    av,
                    N,
                    Triangle::Upper,
                    0.,
                    MatrixMut::new(out, m, m).unwrap(),
                )
                .unwrap();
                Route::Portable
            }
        },
    );
}

pub fn run(runner: &mut Runner, case: &Case) {
    // Derive each fixture seed from the case ID so filters and tiers
    // keep identical inputs. Use a fixed hash instead of RandomState.
    let seed = case.id().bytes().fold(runner.options.seed, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(1099511628211)
    });
    let mut data = Data(seed);
    match (case.op, case.precision) {
        (Op::Gemm, Precision::S) => gemm::<f32>(runner, case, &mut data),
        (Op::Gemm, Precision::D) => gemm::<f64>(runner, case, &mut data),
        (Op::Gemm, Precision::C) => gemm::<Complex32>(runner, case, &mut data),
        (Op::Gemm, Precision::Z) => gemm::<Complex64>(runner, case, &mut data),
        (Op::Gemv, Precision::S) => gemv::<f32>(runner, case, &mut data),
        (Op::Gemv, Precision::D) => gemv::<f64>(runner, case, &mut data),
        (Op::Gemv, Precision::C) => gemv::<Complex32>(runner, case, &mut data),
        (Op::Gemv, Precision::Z) => gemv::<Complex64>(runner, case, &mut data),
        (Op::Herk, Precision::Z) => herk(runner, case, &mut data),
        (_, Precision::S) => vectors_f32(runner, case, &mut data),
        (_, Precision::D) if case.level() == 1 => vectors_f64(runner, case, &mut data),
        (_, Precision::D) => structured(runner, case, &mut data),
        _ => unreachable!(),
    }
}
