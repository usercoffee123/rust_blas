use super::{
    block_route, block_workspace, ffi, level2, Backend, Case, Complex32, Complex64, Data,
    MatrixMut, MatrixRef, Op, Route, Runner, Side, Triangle, Value, LEFT, N, NO_TRANS, ROW,
};

struct Fixture<'a, V> {
    case: &'a Case,
    a: Vec<V>,
    b: Vec<V>,
    x: Vec<V>,
    y: Vec<V>,
    seed: Vec<V>,
    a_cols: usize,
    b_cols: usize,
    c_cols: usize,
    alpha: V,
}

impl<'a, V: Value> Fixture<'a, V> {
    fn new(case: &'a Case, data: &mut Data) -> Self {
        use Op::*;
        let Case {
            op, m, n, k, pad, ..
        } = *case;
        let a_cols = if matches!(op, Syr2k | Herk | Her2k) {
            k
        } else {
            m
        };
        let a = if matches!(op, Ger | Gerc) {
            Vec::new()
        } else {
            data.matrix::<V>(m, a_cols, pad)
        };
        let b_cols = if matches!(op, Syr2k | Her2k) { k } else { n };
        let b = if matches!(op, Symm | Hemm | Syr2k | Her2k) {
            data.matrix::<V>(m, b_cols, pad)
        } else {
            Vec::new()
        };
        let c_cols = if matches!(op, Syr2k | Herk | Her2k) {
            m
        } else {
            n
        };
        let seed = if matches!(op, Symv | Hemv) {
            data.vec::<V>(m)
        } else {
            data.matrix::<V>(m, c_cols, pad)
        };
        let x = if matches!(op, Symv | Hemv | Ger | Gerc) {
            data.vec::<V>(m)
        } else {
            Vec::new()
        };
        let y = if matches!(op, Ger | Gerc) {
            data.vec::<V>(n)
        } else {
            Vec::new()
        };
        let alpha = if matches!(op, Ger | Gerc | Her2k) {
            V::make(0.75, 0.125)
        } else {
            V::one()
        };
        Self {
            case,
            a,
            b,
            x,
            y,
            seed,
            a_cols,
            b_cols,
            c_cols,
            alpha,
        }
    }

    fn reference(&self) -> Vec<V> {
        use Op::*;
        let Case {
            m,
            k,
            op,
            pad,
            triangle,
            ..
        } = *self.case;
        let a = |i: usize, j: usize| self.a[i * (self.a_cols + pad) + j].wide();
        let b = |i: usize, j: usize| self.b[i * (self.b_cols + pad) + j].wide();
        let upper = triangle == Triangle::Upper;
        let in_triangle = |i, j| if upper { i <= j } else { i >= j };
        let hermitian = matches!(op, Hemv | Hemm | Herk | Her2k);
        let mirrored = |i, j| {
            if hermitian && i == j {
                Complex64::new(a(i, j).re, 0.)
            } else if in_triangle(i, j) {
                a(i, j)
            } else if hermitian {
                a(j, i).conj()
            } else {
                a(j, i)
            }
        };
        let zero = Complex64::new(0., 0.);
        let alpha = self.alpha.wide();
        let mut out = self.seed.clone();
        if matches!(op, Symv | Hemv) {
            for (i, value) in out.iter_mut().enumerate() {
                let dot = (0..m).fold(zero, |sum, p| sum + mirrored(i, p) * self.x[p].wide());
                let result = alpha * dot;
                *value = V::make(result.re, result.im);
            }
            return out;
        }
        let rank = matches!(op, Syr2k | Herk | Her2k);
        for (i, row) in out.chunks_exact_mut(self.c_cols + pad).enumerate() {
            for (j, value) in row[..self.c_cols].iter_mut().enumerate() {
                if rank && !in_triangle(i, j) {
                    continue;
                }
                let result = match op {
                    Ger => value.wide() + alpha * self.x[i].wide() * self.y[j].wide(),
                    Gerc => value.wide() + alpha * self.x[i].wide() * self.y[j].wide().conj(),
                    Symm | Hemm => {
                        alpha * (0..m).fold(zero, |sum, p| sum + mirrored(i, p) * b(p, j))
                    }
                    Syr2k => {
                        alpha
                            * (0..k)
                                .fold(zero, |sum, p| sum + a(i, p) * b(j, p) + b(i, p) * a(j, p))
                    }
                    Herk => (0..k).fold(zero, |sum, p| sum + a(i, p) * a(j, p).conj()),
                    Her2k => (0..k).fold(zero, |sum, p| {
                        sum + alpha * a(i, p) * b(j, p).conj()
                            + alpha.conj() * b(i, p) * a(j, p).conj()
                    }),
                    _ => unreachable!(),
                };
                *value = V::make(
                    result.re,
                    if rank && hermitian && i == j {
                        0.
                    } else {
                        result.im
                    },
                );
            }
        }
        out
    }
}

fn run<V: Value>(
    runner: &mut Runner,
    case: &Case,
    data: &mut Data,
    vendor: impl Fn(&Fixture<'_, V>, &mut [V]),
) {
    use Op::*;
    let fixture = Fixture::new(case, data);
    let expected = fixture.reference();
    let (m, pad, triangle) = (case.m, case.pad, case.triangle);
    let a = || MatrixRef::with_stride(&fixture.a, m, fixture.a_cols, fixture.a_cols + pad).unwrap();
    let b = || MatrixRef::with_stride(&fixture.b, m, fixture.b_cols, fixture.b_cols + pad).unwrap();
    let alpha = fixture.alpha;
    let zero = V::zero();
    runner.compare_with_reference(
        case,
        &fixture.seed,
        matches!(case.op, Ger | Gerc),
        1,
        0.,
        V::close,
        Some(&expected),
        |ctx, mode, out, _| {
            if mode == Backend::OpenBlas {
                vendor(&fixture, out);
                return Route::OpenBlas;
            }
            let c =
                |out| MatrixMut::with_stride(out, m, fixture.c_cols, fixture.c_cols + pad).unwrap();
            let workspace = block_workspace(ctx, mode);
            match case.op {
                Ger => level2::ger(alpha, &fixture.x, &fixture.y, c(out)),
                Gerc => level2::gerc(alpha, &fixture.x, &fixture.y, c(out)),
                Symv => {
                    return super::mirror_route(mode, || {
                        level2::symv(triangle, alpha, a(), &fixture.x, zero, out)
                    })
                }
                Hemv => {
                    return super::mirror_route(mode, || {
                        level2::hemv(triangle, alpha, a(), &fixture.x, zero, out)
                    })
                }
                Symm => {
                    return block_route(
                        workspace
                            .symm(alpha, a(), b(), Side::Left, triangle, zero, c(out))
                            .unwrap(),
                    )
                }
                Hemm => {
                    return block_route(
                        workspace
                            .hemm(alpha, a(), b(), Side::Left, triangle, zero, c(out))
                            .unwrap(),
                    )
                }
                Syr2k => {
                    return block_route(
                        workspace
                            .syr2k(alpha, a(), b(), N, triangle, zero, c(out))
                            .unwrap(),
                    )
                }
                Herk => {
                    return block_route(
                        workspace
                            .herk(alpha.real(), a(), N, triangle, zero.real(), c(out))
                            .unwrap(),
                    )
                }
                Her2k => {
                    return block_route(
                        workspace
                            .her2k(alpha, a(), b(), N, triangle, zero.real(), c(out))
                            .unwrap(),
                    )
                }
                _ => unreachable!(),
            }
            .unwrap();
            Route::Portable
        },
    );
}

macro_rules! implementation {
    ($name:ident, $scalar:ty, $real:ty, $arg:ty, $coefficient:expr, $ger:ident, $symm:ident, $syr2k:ident
      $(; gerc $gerc:ident)? $(; mv $mv_op:ident $mv:ident)? $(; hermitian $hemm:ident $herk:ident $her2k:ident)?) => {
        cblas_symbols! {
            fn $ger(layout: i32, m: i32, n: i32, alpha: $arg, x: *const $scalar, incx: i32, y: *const $scalar, incy: i32, a: *mut $scalar, lda: i32);
            fn $symm(layout: i32, side: i32, uplo: i32, m: i32, n: i32, alpha: $arg, a: *const $scalar, lda: i32, b: *const $scalar, ldb: i32, beta: $arg, c: *mut $scalar, ldc: i32);
            fn $syr2k(layout: i32, uplo: i32, op: i32, n: i32, k: i32, alpha: $arg, a: *const $scalar, lda: i32, b: *const $scalar, ldb: i32, beta: $arg, c: *mut $scalar, ldc: i32);
            $(fn $gerc(layout: i32, m: i32, n: i32, alpha: $arg, x: *const $scalar, incx: i32, y: *const $scalar, incy: i32, a: *mut $scalar, lda: i32);)?
            $(fn $mv(layout: i32, uplo: i32, n: i32, alpha: $arg, a: *const $scalar, lda: i32, x: *const $scalar, incx: i32, beta: $arg, y: *mut $scalar, incy: i32);)?
            $(
                fn $hemm(layout: i32, side: i32, uplo: i32, m: i32, n: i32, alpha: $arg, a: *const $scalar, lda: i32, b: *const $scalar, ldb: i32, beta: $arg, c: *mut $scalar, ldc: i32);
                fn $herk(layout: i32, uplo: i32, op: i32, n: i32, k: i32, alpha: $real, a: *const $scalar, lda: i32, beta: $real, c: *mut $scalar, ldc: i32);
                fn $her2k(layout: i32, uplo: i32, op: i32, n: i32, k: i32, alpha: $arg, a: *const $scalar, lda: i32, b: *const $scalar, ldb: i32, beta: $real, c: *mut $scalar, ldc: i32);
            )?
        }

        pub(super) fn $name(runner: &mut Runner, case: &Case, data: &mut Data) {
            run::<$scalar>(runner, case, data, |fixture, out| {
                let Case { op, m, n, k, pad, triangle, .. } = *fixture.case;
                let uplo = if triangle == Triangle::Upper { ffi::UPPER } else { ffi::LOWER };
                let (m, n, k) = (m as i32, n as i32, k as i32);
                let (lda, ldb, ldc) = ((fixture.a_cols + pad) as i32, (fixture.b_cols + pad) as i32, (fixture.c_cols + pad) as i32);
                let a = fixture.a.as_ptr();
                let b = fixture.b.as_ptr();
                let x = fixture.x.as_ptr();
                let y = fixture.y.as_ptr();
                let c = out.as_mut_ptr();
                let zero = <$scalar>::make(0., 0.);
                let alpha = $coefficient(&fixture.alpha);
                let beta = $coefficient(&zero);
                // Only the allocations for this operation are passed to the matching CBLAS signature.
                unsafe {
                    match op {
                        Op::Ger => $ger(ROW, m, n, alpha, x, 1, y, 1, c, ldc),
                        Op::Symm => $symm(ROW, LEFT, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc),
                        Op::Syr2k => $syr2k(ROW, uplo, NO_TRANS, m, k, alpha, a, lda, b, ldb, beta, c, ldc),
                        $(Op::Gerc => $gerc(ROW, m, n, alpha, x, 1, y, 1, c, ldc),)?
                        $(Op::$mv_op => $mv(ROW, uplo, m, alpha, a, lda, x, 1, beta, c, 1),)?
                        $(
                            Op::Hemm => $hemm(ROW, LEFT, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc),
                            Op::Herk => $herk(ROW, uplo, NO_TRANS, m, k, 1., a, lda, 0., c, ldc),
                            Op::Her2k => $her2k(ROW, uplo, NO_TRANS, m, k, alpha, a, lda, b, ldb, 0., c, ldc),
                        )?
                        _ => unreachable!(),
                    }
                }
            });
        }
    };
}

implementation!(single, f32, f32, f32, |value: &f32| *value, cblas_sger, cblas_ssymm, cblas_ssyr2k; mv Symv cblas_ssymv);
implementation!(complex_single, Complex32, f32, *const Complex32, |value: &Complex32| std::ptr::from_ref(value),
    cblas_cgeru, cblas_csymm, cblas_csyr2k; gerc cblas_cgerc; mv Hemv cblas_chemv;
    hermitian cblas_chemm cblas_cherk cblas_cher2k);
implementation!(
    complex_double,
    Complex64,
    f64,
    *const Complex64,
    |value: &Complex64| std::ptr::from_ref(value),
    cblas_zgeru,
    cblas_zsymm,
    cblas_zsyr2k
);
