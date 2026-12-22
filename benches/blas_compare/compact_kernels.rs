use super::{
    ffi, level2, trans, Backend, Case, Complex64, Data, Diagonal, MatrixRef, Op, Route, Runner,
    Triangle, Value, ROW,
};

macro_rules! mirrored {
    ($name:ident, $scalar:ty, $arg:ty, $coefficient:expr, $packed:ident, $band:ident,
     $packed_vendor:ident, $band_vendor:ident, $is_band:pat) => {
        extern "C" {
            fn $packed_vendor(
                layout: i32,
                uplo: i32,
                n: i32,
                alpha: $arg,
                a: *const $scalar,
                x: *const $scalar,
                incx: i32,
                beta: $arg,
                y: *mut $scalar,
                incy: i32,
            );
            fn $band_vendor(
                layout: i32,
                uplo: i32,
                n: i32,
                k: i32,
                alpha: $arg,
                a: *const $scalar,
                lda: i32,
                x: *const $scalar,
                incx: i32,
                beta: $arg,
                y: *mut $scalar,
                incy: i32,
            );
        }

        pub(super) fn $name(runner: &mut Runner, case: &Case, data: &mut Data) {
            let (n, k) = (case.m, case.k);
            let width = k + 1;
            let is_band = matches!(case.op, $is_band);
            let size = if is_band { n * width } else { n * (n + 1) / 2 };
            let a = data.vec::<$scalar>(size);
            let band = is_band.then(|| MatrixRef::new(&a, n, width).unwrap());
            let x = data.vec::<$scalar>(n);
            let seed = data.vec::<$scalar>(n);
            let triangle = case.triangle;
            let uplo = if triangle == Triangle::Upper {
                ffi::UPPER
            } else {
                ffi::LOWER
            };
            let alpha = <$scalar>::make(0.75, 0.25);
            let beta = <$scalar>::make(0., 0.);
            runner.compare(
                case,
                &seed,
                false,
                1,
                0.,
                <$scalar>::close,
                |_, mode, out, _| {
                    if mode == Backend::OpenBlas {
                        // The buffers exactly cover the row-major packed or band storage and n vector entries.
                        unsafe {
                            if is_band {
                                $band_vendor(
                                    ROW,
                                    uplo,
                                    n as i32,
                                    k as i32,
                                    $coefficient(&alpha),
                                    a.as_ptr(),
                                    width as i32,
                                    x.as_ptr(),
                                    1,
                                    $coefficient(&beta),
                                    out.as_mut_ptr(),
                                    1,
                                );
                            } else {
                                $packed_vendor(
                                    ROW,
                                    uplo,
                                    n as i32,
                                    $coefficient(&alpha),
                                    a.as_ptr(),
                                    x.as_ptr(),
                                    1,
                                    $coefficient(&beta),
                                    out.as_mut_ptr(),
                                    1,
                                );
                            }
                        }
                        Route::OpenBlas
                    } else {
                        if let Some(a) = band {
                            level2::$band(triangle, alpha, a, k, &x, beta, out).unwrap();
                        } else {
                            level2::$packed(triangle, alpha, &a, n, &x, beta, out).unwrap();
                        }
                        Route::Portable
                    }
                },
            );
        }
    };
}

mirrored!(
    symmetric,
    f64,
    f64,
    |x: &f64| *x,
    spmv,
    sbmv,
    cblas_dspmv,
    cblas_dsbmv,
    Op::Sbmv
);
mirrored!(
    hermitian,
    Complex64,
    *const Complex64,
    |x: &Complex64| std::ptr::from_ref(x),
    hpmv,
    hbmv,
    cblas_zhpmv,
    cblas_zhbmv,
    Op::Hbmv
);

extern "C" {
    fn cblas_dtbmv(
        layout: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        n: i32,
        k: i32,
        a: *const f64,
        lda: i32,
        x: *mut f64,
        incx: i32,
    );
    fn cblas_dtpmv(
        layout: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        n: i32,
        a: *const f64,
        x: *mut f64,
        incx: i32,
    );
    fn cblas_dtpsv(
        layout: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        n: i32,
        a: *const f64,
        x: *mut f64,
        incx: i32,
    );
}

pub(super) fn triangular(runner: &mut Runner, case: &Case, data: &mut Data) {
    let (n, k) = (case.m, case.k);
    let (triangle, diagonal) = (case.triangle, case.diagonal);
    let upper = triangle == Triangle::Upper;
    let uplo = if upper { ffi::UPPER } else { ffi::LOWER };
    let diag = if diagonal == Diagonal::Unit {
        ffi::UNIT
    } else {
        ffi::NON_UNIT
    };
    let is_band = matches!(case.op, Op::Tbmv | Op::Tbsv);
    let width = k + 1;
    let mut a = Vec::with_capacity(if is_band { n * width } else { n * (n + 1) / 2 });
    for i in 0..n {
        let entries = if is_band {
            width
        } else if upper {
            n - i
        } else {
            i + 1
        };
        let diag_index = if upper { 0 } else { entries - 1 };
        a.extend((0..entries).map(|j| {
            if j == diag_index {
                1.5
            } else {
                data.next() * 0.5 / n as f64
            }
        }));
    }
    let band = is_band.then(|| MatrixRef::new(&a, n, width).unwrap());
    let seed = data.vec::<f64>(n);
    runner.compare(case, &seed, true, 1, 0., f64::close, |_, mode, out, _| {
        if mode == Backend::OpenBlas {
            // Each case has complete storage for its CBLAS format and out has n elements.
            unsafe {
                let op = trans(case.ta);
                match case.op {
                    Op::Tbmv => cblas_dtbmv(
                        ROW,
                        uplo,
                        op,
                        diag,
                        n as i32,
                        k as i32,
                        a.as_ptr(),
                        width as i32,
                        out.as_mut_ptr(),
                        1,
                    ),
                    Op::Tbsv => super::cblas_dtbsv(
                        ROW,
                        uplo,
                        op,
                        diag,
                        n as i32,
                        k as i32,
                        a.as_ptr(),
                        width as i32,
                        out.as_mut_ptr(),
                        1,
                    ),
                    Op::Tpmv => cblas_dtpmv(
                        ROW,
                        uplo,
                        op,
                        diag,
                        n as i32,
                        a.as_ptr(),
                        out.as_mut_ptr(),
                        1,
                    ),
                    Op::Tpsv => cblas_dtpsv(
                        ROW,
                        uplo,
                        op,
                        diag,
                        n as i32,
                        a.as_ptr(),
                        out.as_mut_ptr(),
                        1,
                    ),
                    _ => unreachable!(),
                }
            }
            Route::OpenBlas
        } else {
            match case.op {
                Op::Tbmv => level2::tbmv(triangle, case.ta, diagonal, band.unwrap(), k, out),
                Op::Tbsv => level2::tbsv(triangle, case.ta, diagonal, band.unwrap(), k, out),
                Op::Tpmv => level2::tpmv(triangle, case.ta, diagonal, &a, n, out),
                Op::Tpsv => level2::tpsv(triangle, case.ta, diagonal, &a, n, out),
                _ => unreachable!(),
            }
            .unwrap();
            Route::Portable
        }
    });
}
