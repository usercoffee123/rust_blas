use super::{
    block_route, block_workspace, ffi, level2, trans, Backend, Case, Complex32, Complex64, Data,
    Diagonal, MatrixMut, MatrixRef, Op, Route, Runner, Side, Triangle, Value, H, N, ROW,
};

#[derive(Clone, Copy)]
enum Storage {
    Dense { stride: usize },
    Banded { bandwidth: usize },
    Packed,
}

fn reference<V: Value>(case: &Case, storage: Storage, a: &[V], seed: &[V]) -> Vec<V> {
    let rows = case.m;
    let matrix = case.level() == 3;
    let cols = if matrix { case.n } else { 1 };
    let stride = cols + if matrix { case.pad } else { 0 };
    let upper = case.triangle == Triangle::Upper;
    let op_upper = upper == (case.ta == N);
    let entry = |i: usize, j: usize| {
        let (r, c) = if case.ta == N { (i, j) } else { (j, i) };
        if (upper && r > c) || (!upper && r < c) {
            return Complex64::new(0., 0.);
        }
        if r == c && case.diagonal == Diagonal::Unit {
            return Complex64::new(1., 0.);
        }
        let index = match storage {
            Storage::Dense { stride } => r * stride + c,
            Storage::Banded { bandwidth } => {
                let gap = r.abs_diff(c);
                if gap > bandwidth {
                    return Complex64::new(0., 0.);
                }
                r * (bandwidth + 1) + if upper { gap } else { bandwidth - gap }
            }
            Storage::Packed if upper => r * rows - r * r.saturating_sub(1) / 2 + c - r,
            Storage::Packed => r * (r + 1) / 2 + c,
        };
        let value = a[index].wide();
        if case.ta == H {
            value.conj()
        } else {
            value
        }
    };
    let mut out: Vec<_> = seed.iter().map(|x| x.wide()).collect();
    let solve = matches!(case.op, Op::Trsv | Op::Tbsv | Op::Tpsv | Op::Trsm);
    for row in 0..rows {
        let i = if solve && op_upper {
            rows - 1 - row
        } else {
            row
        };
        let off = if op_upper { i + 1..rows } else { 0..i };
        for j in 0..cols {
            let index = i * stride + j;
            out[index] = if solve {
                let sum = off.clone().fold(seed[index].wide(), |sum, p| {
                    sum - entry(i, p) * out[p * stride + j]
                });
                sum / entry(i, i)
            } else {
                off.clone()
                    .fold(entry(i, i) * seed[index].wide(), |sum, p| {
                        sum + entry(i, p) * seed[p * stride + j].wide()
                    })
            };
        }
    }
    out.into_iter().map(|x| V::make(x.re, x.im)).collect()
}

fn run<V: Value>(
    runner: &mut Runner,
    case: &Case,
    data: &mut Data,
    vendor: impl Fn(&Case, &[V], &mut [V]),
) {
    let (rows, k) = (case.m, case.k);
    let upper = case.triangle == Triangle::Upper;
    let matrix = case.level() == 3;
    let storage = match case.op {
        Op::Tbmv | Op::Tbsv => Storage::Banded { bandwidth: k },
        Op::Tpmv | Op::Tpsv => Storage::Packed,
        _ => Storage::Dense {
            stride: rows + case.pad,
        },
    };
    let mut a = Vec::new();
    let scale = 0.5 / rows as f64;
    for row in 0..rows {
        let (width, diagonal) = match storage {
            Storage::Dense { stride } => (stride, row),
            Storage::Banded { bandwidth } => (bandwidth + 1, if upper { 0 } else { bandwidth }),
            Storage::Packed if upper => (rows - row, 0),
            Storage::Packed => (row + 1, row),
        };
        for column in 0..width {
            let stored = match storage {
                Storage::Dense { .. } => {
                    column < rows && ((column >= row) == upper || column == row)
                }
                Storage::Banded { .. } if upper => row + column < rows,
                Storage::Banded { bandwidth } => row + column >= bandwidth,
                Storage::Packed => true,
            };
            a.push(if column == diagonal {
                V::make(1.5, 0.125)
            } else if stored {
                V::make(scale * data.next(), scale * data.next())
            } else {
                V::make(-33., 15.)
            });
        }
    }
    let seed = if matrix {
        data.matrix::<V>(rows, case.n, case.pad)
    } else {
        data.vec::<V>(rows)
    };
    let expected = reference(case, storage, &a, &seed);
    let dense = || MatrixRef::with_stride(&a, rows, rows, rows + case.pad).unwrap();
    let band = || MatrixRef::new(&a, rows, k + 1).unwrap();
    runner.compare_with_reference(
        case,
        &seed,
        true,
        1,
        0.,
        V::close,
        Some(&expected),
        |ctx, mode, output, _| {
            if mode == Backend::OpenBlas {
                vendor(case, &a, output);
                return Route::OpenBlas;
            }
            let (triangle, op, diagonal) = (case.triangle, case.ta, case.diagonal);
            let output_matrix =
                |output| MatrixMut::with_stride(output, rows, case.n, case.n + case.pad).unwrap();
            match case.op {
                Op::Trmv => level2::trmv(triangle, op, diagonal, dense(), output),
                Op::Trsv => level2::trsv(triangle, op, diagonal, dense(), output),
                Op::Tbmv => level2::tbmv(triangle, op, diagonal, band(), k, output),
                Op::Tbsv => level2::tbsv(triangle, op, diagonal, band(), k, output),
                Op::Tpmv => level2::tpmv(triangle, op, diagonal, &a, rows, output),
                Op::Tpsv => level2::tpsv(triangle, op, diagonal, &a, rows, output),
                Op::Trmm | Op::Trsm => {
                    let workspace = block_workspace(ctx, mode);
                    let out = output_matrix(output);
                    let accelerated = if case.op == Op::Trmm {
                        workspace.trmm(V::one(), dense(), op, Side::Left, triangle, diagonal, out)
                    } else {
                        workspace.trsm(V::one(), dense(), op, Side::Left, triangle, diagonal, out)
                    };
                    return block_route(accelerated.unwrap());
                }
                _ => unreachable!(),
            }
            .unwrap();
            Route::Portable
        },
    );
}

macro_rules! implementation {
    ($name:ident, $scalar:ty, $arg:ty, $coefficient:expr,
     $trmv:ident, $trsv:ident, $tbmv:ident, $tbsv:ident,
     $tpmv:ident, $tpsv:ident, $trmm:ident, $trsm:ident) => {
        cblas_symbols! {
            fn $trmv(layout: i32, uplo: i32, trans: i32, diag: i32, n: i32, a: *const $scalar, lda: i32, x: *mut $scalar, incx: i32);
            fn $trsv(layout: i32, uplo: i32, trans: i32, diag: i32, n: i32, a: *const $scalar, lda: i32, x: *mut $scalar, incx: i32);
            fn $tbmv(layout: i32, uplo: i32, trans: i32, diag: i32, n: i32, k: i32, a: *const $scalar, lda: i32, x: *mut $scalar, incx: i32);
            fn $tbsv(layout: i32, uplo: i32, trans: i32, diag: i32, n: i32, k: i32, a: *const $scalar, lda: i32, x: *mut $scalar, incx: i32);
            fn $tpmv(layout: i32, uplo: i32, trans: i32, diag: i32, n: i32, a: *const $scalar, x: *mut $scalar, incx: i32);
            fn $tpsv(layout: i32, uplo: i32, trans: i32, diag: i32, n: i32, a: *const $scalar, x: *mut $scalar, incx: i32);
            fn $trmm(layout: i32, side: i32, uplo: i32, trans: i32, diag: i32, m: i32, n: i32, alpha: $arg, a: *const $scalar, lda: i32, b: *mut $scalar, ldb: i32);
            fn $trsm(layout: i32, side: i32, uplo: i32, trans: i32, diag: i32, m: i32, n: i32, alpha: $arg, a: *const $scalar, lda: i32, b: *mut $scalar, ldb: i32);
        }

        pub(super) fn $name(runner: &mut Runner, case: &Case, data: &mut Data) {
            run::<$scalar>(runner, case, data, |case, a, b| {
                let uplo = if case.triangle == Triangle::Upper { ffi::UPPER } else { ffi::LOWER };
                let diag = if case.diagonal == Diagonal::Unit { ffi::UNIT } else { ffi::NON_UNIT };
                let op = trans(case.ta);
                let (m, n, k, pad) = (case.m as i32, case.n as i32, case.k as i32, case.pad as i32);
                let one = <$scalar>::make(1., 0.);
                let a = a.as_ptr();
                let b = b.as_mut_ptr();
                // The fixture covers the selected row-major storage and every live output element.
                unsafe {
                    match case.op {
                        Op::Trmv => $trmv(ROW, uplo, op, diag, m, a, m + pad, b, 1),
                        Op::Trsv => $trsv(ROW, uplo, op, diag, m, a, m + pad, b, 1),
                        Op::Tbmv => $tbmv(ROW, uplo, op, diag, m, k, a, k + 1, b, 1),
                        Op::Tbsv => $tbsv(ROW, uplo, op, diag, m, k, a, k + 1, b, 1),
                        Op::Tpmv => $tpmv(ROW, uplo, op, diag, m, a, b, 1),
                        Op::Tpsv => $tpsv(ROW, uplo, op, diag, m, a, b, 1),
                        Op::Trmm => $trmm(ROW, ffi::LEFT, uplo, op, diag, m, n, $coefficient(&one), a, m + pad, b, n + pad),
                        Op::Trsm => $trsm(ROW, ffi::LEFT, uplo, op, diag, m, n, $coefficient(&one), a, m + pad, b, n + pad),
                        _ => unreachable!(),
                    }
                }
            });
        }
    };
}

implementation!(
    single,
    f32,
    f32,
    |value: &f32| *value,
    cblas_strmv,
    cblas_strsv,
    cblas_stbmv,
    cblas_stbsv,
    cblas_stpmv,
    cblas_stpsv,
    cblas_strmm,
    cblas_strsm
);
implementation!(
    complex_single,
    Complex32,
    *const Complex32,
    |value: &Complex32| std::ptr::from_ref(value),
    cblas_ctrmv,
    cblas_ctrsv,
    cblas_ctbmv,
    cblas_ctbsv,
    cblas_ctpmv,
    cblas_ctpsv,
    cblas_ctrmm,
    cblas_ctrsm
);
implementation!(
    complex_double,
    Complex64,
    *const Complex64,
    |value: &Complex64| std::ptr::from_ref(value),
    cblas_ztrmv,
    cblas_ztrsv,
    cblas_ztbmv,
    cblas_ztbsv,
    cblas_ztpmv,
    cblas_ztpsv,
    cblas_ztrmm,
    cblas_ztrsm
);
