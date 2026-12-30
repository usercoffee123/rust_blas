use super::{ffi, level2, Backend, Case, Data, Op, Precision, Route, Runner, Value, ROW};
use blas_rust::{Complex32, Complex64, MatrixMut, Triangle};

macro_rules! rank_updates {
    ($name:ident, $scalar:ty, $one:ty, $two:ty, $coefficient:expr,
     $dense1:ident, $dense2:ident, $packed1:ident, $packed2:ident,
     $v_dense1:ident, $v_dense2:ident, $v_packed1:ident, $v_packed2:ident,
     $op_dense1:ident, $op_dense2:ident, $op_packed1:ident, $op_packed2:ident) => {
        cblas_symbols! {
            fn $v_dense1(layout: i32, uplo: i32, n: i32, alpha: $one, x: *const $scalar,
                         incx: i32, a: *mut $scalar, lda: i32);
            fn $v_dense2(layout: i32, uplo: i32, n: i32, alpha: $two, x: *const $scalar,
                         incx: i32, y: *const $scalar, incy: i32, a: *mut $scalar, lda: i32);
            fn $v_packed1(layout: i32, uplo: i32, n: i32, alpha: $one, x: *const $scalar,
                          incx: i32, a: *mut $scalar);
            fn $v_packed2(layout: i32, uplo: i32, n: i32, alpha: $two, x: *const $scalar,
                          incx: i32, y: *const $scalar, incy: i32, a: *mut $scalar);
        }

        fn $name(runner: &mut Runner, case: &Case, data: &mut Data) {
            let n = case.m;
            let ld = n + case.pad;
            let packed = matches!(case.op, Op::$op_packed1 | Op::$op_packed2);
            let seed = if packed {
                data.vec::<$scalar>(n * (n + 1) / 2)
            } else {
                data.matrix::<$scalar>(n, n, case.pad)
            };
            let (x, y) = (data.vec::<$scalar>(n), data.vec::<$scalar>(n));
            let triangle = case.triangle;
            let uplo = if triangle == Triangle::Upper {
                ffi::UPPER
            } else {
                ffi::LOWER
            };
            let alpha1: $one = 0.75;
            let alpha2 = <$scalar>::make(0.75, -0.125);

            let hermitian = matches!(case.op, Op::Her | Op::Her2 | Op::Hpr | Op::Hpr2);
            let rank_two = matches!(case.op, Op::$op_dense2 | Op::$op_packed2);
            let conjugate = |x: Complex64| if hermitian { x.conj() } else { x };
            let alpha = if rank_two {
                alpha2.wide()
            } else {
                Complex64::new(f64::from(alpha1), 0.)
            };
            let mut reference = seed.clone();
            let mut packed_index = 0;
            for i in 0..n {
                let columns = if triangle == Triangle::Upper {
                    i..n
                } else {
                    0..i + 1
                };
                for j in columns {
                    let index = if packed { packed_index } else { i * ld + j };
                    let xi = x[i].wide();
                    let update = if rank_two {
                        alpha * xi * conjugate(y[j].wide())
                            + conjugate(alpha) * y[i].wide() * conjugate(x[j].wide())
                    } else {
                        alpha * xi * conjugate(x[j].wide())
                    };
                    let value = reference[index].wide() + update;
                    reference[index] =
                        <$scalar>::make(value.re, if hermitian && i == j { 0. } else { value.im });
                    packed_index += 1;
                }
            }
            // The scalar reference also preserves the unselected triangle and padding.
            runner.compare_with_reference(
                case,
                &seed,
                true,
                1,
                0.,
                <$scalar>::close,
                Some(&reference),
                |_, mode, out, _| {
                    if mode == Backend::OpenBlas {
                        // Buffers cover the typed row-major spans and both unit-stride inputs.
                        unsafe {
                            match case.op {
                                Op::$op_dense1 => $v_dense1(
                                    ROW,
                                    uplo,
                                    n as i32,
                                    alpha1,
                                    x.as_ptr(),
                                    1,
                                    out.as_mut_ptr(),
                                    ld as i32,
                                ),
                                Op::$op_dense2 => $v_dense2(
                                    ROW,
                                    uplo,
                                    n as i32,
                                    $coefficient(&alpha2),
                                    x.as_ptr(),
                                    1,
                                    y.as_ptr(),
                                    1,
                                    out.as_mut_ptr(),
                                    ld as i32,
                                ),
                                Op::$op_packed1 => $v_packed1(
                                    ROW,
                                    uplo,
                                    n as i32,
                                    alpha1,
                                    x.as_ptr(),
                                    1,
                                    out.as_mut_ptr(),
                                ),
                                Op::$op_packed2 => $v_packed2(
                                    ROW,
                                    uplo,
                                    n as i32,
                                    $coefficient(&alpha2),
                                    x.as_ptr(),
                                    1,
                                    y.as_ptr(),
                                    1,
                                    out.as_mut_ptr(),
                                ),
                                _ => unreachable!(),
                            }
                        }
                        Route::OpenBlas
                    } else {
                        match case.op {
                            Op::$op_dense1 => level2::$dense1(
                                triangle,
                                alpha1,
                                &x,
                                MatrixMut::with_stride(out, n, n, ld).unwrap(),
                            ),
                            Op::$op_dense2 => level2::$dense2(
                                triangle,
                                alpha2,
                                &x,
                                &y,
                                MatrixMut::with_stride(out, n, n, ld).unwrap(),
                            ),
                            Op::$op_packed1 => level2::$packed1(triangle, alpha1, &x, out, n),
                            Op::$op_packed2 => level2::$packed2(triangle, alpha2, &x, &y, out, n),
                            _ => unreachable!(),
                        }
                        .unwrap();
                        Route::Portable
                    }
                },
            );
        }
    };
}

rank_updates!(
    single,
    f32,
    f32,
    f32,
    |x: &f32| *x,
    syr,
    syr2,
    spr,
    spr2,
    cblas_ssyr,
    cblas_ssyr2,
    cblas_sspr,
    cblas_sspr2,
    Syr,
    Syr2,
    Spr,
    Spr2
);
rank_updates!(
    double,
    f64,
    f64,
    f64,
    |x: &f64| *x,
    syr,
    syr2,
    spr,
    spr2,
    cblas_dsyr,
    cblas_dsyr2,
    cblas_dspr,
    cblas_dspr2,
    Syr,
    Syr2,
    Spr,
    Spr2
);
rank_updates!(
    complex_single,
    Complex32,
    f32,
    *const Complex32,
    |x: &Complex32| std::ptr::from_ref(x),
    her,
    her2,
    hpr,
    hpr2,
    cblas_cher,
    cblas_cher2,
    cblas_chpr,
    cblas_chpr2,
    Her,
    Her2,
    Hpr,
    Hpr2
);
rank_updates!(
    complex_double,
    Complex64,
    f64,
    *const Complex64,
    |x: &Complex64| std::ptr::from_ref(x),
    her,
    her2,
    hpr,
    hpr2,
    cblas_zher,
    cblas_zher2,
    cblas_zhpr,
    cblas_zhpr2,
    Her,
    Her2,
    Hpr,
    Hpr2
);

pub(super) fn run(runner: &mut Runner, case: &Case, data: &mut Data) {
    match case.precision {
        Precision::S => single(runner, case, data),
        Precision::D => double(runner, case, data),
        Precision::C => complex_single(runner, case, data),
        Precision::Z => complex_double(runner, case, data),
    }
}
