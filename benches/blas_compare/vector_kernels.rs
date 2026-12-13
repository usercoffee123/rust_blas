use super::{Backend, Case, Data, Op, Precision, Route, Runner, Value};
use blas_rust::{rotation, Complex32, Complex64, Strided, StridedMut, Vector, VectorMut};
use std::hint::black_box;

macro_rules! real_vendor {
    ($ty:ty, $axpy:ident, $dot:ident, $norm:ident, $copy:ident, $scal:ident, $iamax:ident, $rot:ident) => {
        extern "C" {
            fn $axpy(n: i32, alpha: $ty, x: *const $ty, ix: i32, y: *mut $ty, iy: i32);
            fn $dot(n: i32, x: *const $ty, ix: i32, y: *const $ty, iy: i32) -> $ty;
            fn $norm(n: i32, x: *const $ty, ix: i32) -> $ty;
            fn $copy(n: i32, x: *const $ty, ix: i32, y: *mut $ty, iy: i32);
            fn $scal(n: i32, alpha: $ty, x: *mut $ty, ix: i32);
            fn $iamax(n: i32, x: *const $ty, ix: i32) -> usize;
            fn $rot(n: i32, x: *mut $ty, ix: i32, y: *mut $ty, iy: i32, c: $ty, s: $ty);
        }
    };
}

macro_rules! complex_vendor {
    ($ty:ty, $real:ty, $axpy:ident, $dot:ident, $norm:ident, $copy:ident, $scal:ident, $iamax:ident, $rot:ident) => {
        extern "C" {
            fn $axpy(n: i32, alpha: *const $ty, x: *const $ty, ix: i32, y: *mut $ty, iy: i32);
            fn $dot(n: i32, x: *const $ty, ix: i32, y: *const $ty, iy: i32, result: *mut $ty);
            fn $norm(n: i32, x: *const $ty, ix: i32) -> $real;
            fn $copy(n: i32, x: *const $ty, ix: i32, y: *mut $ty, iy: i32);
            fn $scal(n: i32, alpha: *const $ty, x: *mut $ty, ix: i32);
            fn $iamax(n: i32, x: *const $ty, ix: i32) -> usize;
            fn $rot(n: i32, x: *mut $ty, ix: i32, y: *mut $ty, iy: i32, c: $real, s: $real);
        }
    };
}

real_vendor!(
    f32,
    cblas_saxpy,
    cblas_sdot,
    cblas_snrm2,
    cblas_scopy,
    cblas_sscal,
    cblas_isamax,
    cblas_srot
);
real_vendor!(
    f64,
    cblas_daxpy,
    cblas_ddot,
    cblas_dnrm2,
    cblas_dcopy,
    cblas_dscal,
    cblas_idamax,
    cblas_drot
);
complex_vendor!(
    Complex32,
    f32,
    cblas_caxpy,
    cblas_cdotc_sub,
    cblas_scnrm2,
    cblas_ccopy,
    cblas_cscal,
    cblas_icamax,
    cblas_csrot
);
complex_vendor!(
    Complex64,
    f64,
    cblas_zaxpy,
    cblas_zdotc_sub,
    cblas_dznrm2,
    cblas_zcopy,
    cblas_zscal,
    cblas_izamax,
    cblas_zdrot
);

macro_rules! coefficient {
    (real, $value:ident) => {
        $value
    };
    (complex, $value:ident) => {
        &$value
    };
}

macro_rules! vendor_dot {
    (real, $func:ident, $out:ident, $($arg:expr),+) => { $out[0] = $func($($arg),+) };
    (complex, $func:ident, $out:ident, $($arg:expr),+) => { $func($($arg),+, $out.as_mut_ptr()) };
}

macro_rules! vectors {
    ($name:ident, $ty:ty, $kind:ident, $axpy:ident, $dot:ident, $norm:ident, $copy:ident, $scal:ident, $iamax:ident, $rot:ident) => {
        fn $name(runner: &mut Runner, case: &Case, data: &mut Data) {
            use Op::*;

            let len = case.m;
            let inc = case.inc;
            let last = (len - 1) * inc.unsigned_abs();
            let span = last + 1;
            let start = if inc < 0 { last } else { 0 };
            let x: Vec<_> = (0..case.blocks).map(|_| data.vec::<$ty>(span)).collect();
            let views: Vec<_> = x
                .iter()
                .map(|row| Strided::new(row, start, inc, len).unwrap())
                .collect();
            let y = data.vec::<$ty>(if matches!(case.op, Dot | Axpy | Copy | Scal | Rot) {
                span
            } else {
                1
            });
            let pair = if case.op == Rot {
                [x[0].as_slice(), y.as_slice()].concat()
            } else {
                Vec::new()
            };
            let ys = (case.op == Dot).then(|| Strided::new(&y, start, inc, len).unwrap());
            let seed = match case.op {
                Rot => &pair,
                Dot => &y[..1],
                _ => &y,
            };
            let (n, step) = (len as i32, inc as i32);
            let alpha = <$ty>::make(0.5, 0.);
            let scale = <$ty>::make(0.75, 0.125);
            let reset = matches!(case.op, Axpy | Scal | Rot);

            runner.compare(
                case,
                seed,
                reset,
                case.blocks,
                0.,
                |got, expected| {
                    if case.op == Iamax {
                        got == expected
                    } else {
                        <$ty>::close(got, expected)
                    }
                },
                |_, mode, out, variant| {
                    let x = black_box(x[variant].as_slice());
                    let xs = &views[variant];
                    if mode == Backend::OpenBlas {
                        // CBLAS receives the base pointer, including for negative increments.
                        unsafe {
                            match case.op {
                                Axpy => $axpy(
                                    n,
                                    coefficient!($kind, alpha),
                                    x.as_ptr(),
                                    step,
                                    out.as_mut_ptr(),
                                    step,
                                ),
                                Copy => $copy(n, x.as_ptr(), step, out.as_mut_ptr(), step),
                                Dot => vendor_dot!(
                                    $kind,
                                    $dot,
                                    out,
                                    n,
                                    x.as_ptr(),
                                    step,
                                    y.as_ptr(),
                                    step
                                ),
                                Norm => {
                                    out[0] = <$ty>::make(f64::from($norm(n, x.as_ptr(), step)), 0.)
                                }
                                Scal => {
                                    $scal(n, coefficient!($kind, scale), out.as_mut_ptr(), step)
                                }
                                Iamax => {
                                    out[0] = <$ty>::make($iamax(n, x.as_ptr(), step) as f64, 0.)
                                }
                                Rot => {
                                    let (left, right) = out.split_at_mut(span);
                                    $rot(
                                        n,
                                        left.as_mut_ptr(),
                                        step,
                                        right.as_mut_ptr(),
                                        step,
                                        0.8,
                                        0.6,
                                    );
                                }
                                _ => unreachable!(),
                            }
                        }
                        Route::OpenBlas
                    } else {
                        match (case.op, inc) {
                            (Axpy, 1) => out.add_scaled(alpha, x).unwrap(),
                            (Copy, 1) => out.copy_from_slice(x),
                            (Dot, 1) => out[0] = x.dot(black_box(y.as_slice())).unwrap(),
                            (Norm, 1) => out[0] = <$ty>::make(f64::from(x.norm()), 0.),
                            (Scal, 1) => out.scale(scale),
                            (Iamax, 1) => {
                                out[0] = <$ty>::make(x.max_abs_index().unwrap() as f64, 0.)
                            }
                            (Rot, 1) => {
                                let (left, right) = out.split_at_mut(span);
                                rotation::rotate(0.8, 0.6, left, right).unwrap();
                            }
                            (Axpy, _) => StridedMut::new(out, start, inc, len)
                                .unwrap()
                                .add_scaled(alpha, xs)
                                .unwrap(),
                            (Copy, _) => StridedMut::new(out, start, inc, len)
                                .unwrap()
                                .copy_from(xs)
                                .unwrap(),
                            (Dot, _) => {
                                out[0] = black_box(xs).dot(black_box(ys.as_ref().unwrap())).unwrap()
                            }
                            (Norm, _) => out[0] = <$ty>::make(f64::from(black_box(xs).norm()), 0.),
                            (Scal, _) => {
                                StridedMut::new(out, start, inc, len).unwrap().scale(scale)
                            }
                            (Iamax, _) => {
                                out[0] = <$ty>::make(xs.max_abs_index().unwrap() as f64, 0.)
                            }
                            (Rot, _) => {
                                let (left, right) = out.split_at_mut(span);
                                rotation::rotate_strided(
                                    0.8,
                                    0.6,
                                    StridedMut::new(left, start, inc, len).unwrap(),
                                    StridedMut::new(right, start, inc, len).unwrap(),
                                )
                                .unwrap();
                            }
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
    single,
    f32,
    real,
    cblas_saxpy,
    cblas_sdot,
    cblas_snrm2,
    cblas_scopy,
    cblas_sscal,
    cblas_isamax,
    cblas_srot
);
vectors!(
    double,
    f64,
    real,
    cblas_daxpy,
    cblas_ddot,
    cblas_dnrm2,
    cblas_dcopy,
    cblas_dscal,
    cblas_idamax,
    cblas_drot
);
vectors!(
    complex_single,
    Complex32,
    complex,
    cblas_caxpy,
    cblas_cdotc_sub,
    cblas_scnrm2,
    cblas_ccopy,
    cblas_cscal,
    cblas_icamax,
    cblas_csrot
);
vectors!(
    complex_double,
    Complex64,
    complex,
    cblas_zaxpy,
    cblas_zdotc_sub,
    cblas_dznrm2,
    cblas_zcopy,
    cblas_zscal,
    cblas_izamax,
    cblas_zdrot
);

pub(super) fn run(runner: &mut Runner, case: &Case, data: &mut Data) {
    match case.precision {
        Precision::S => single(runner, case, data),
        Precision::D => double(runner, case, data),
        Precision::C => complex_single(runner, case, data),
        Precision::Z => complex_double(runner, case, data),
    }
}
