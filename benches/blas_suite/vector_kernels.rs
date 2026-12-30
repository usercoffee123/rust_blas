use super::{Backend, Case, Data, Op, Precision, Route, Runner, Value};
use blas_rust::{
    rotation, Complex32, Complex64, ComplexVector, Strided, StridedMut, Vector, VectorMut,
};
use std::hint::black_box;

macro_rules! real_vendor {
    ($ty:ty, $axpy:ident, $dot:ident, $norm:ident, $copy:ident, $scal:ident, $iamax:ident, $rot:ident, $asum:ident, $swap:ident) => {
        cblas_symbols! {
            fn $axpy(n: i32, alpha: $ty, x: *const $ty, ix: i32, y: *mut $ty, iy: i32);
            fn $dot(n: i32, x: *const $ty, ix: i32, y: *const $ty, iy: i32) -> $ty;
            fn $norm(n: i32, x: *const $ty, ix: i32) -> $ty;
            fn $copy(n: i32, x: *const $ty, ix: i32, y: *mut $ty, iy: i32);
            fn $scal(n: i32, alpha: $ty, x: *mut $ty, ix: i32);
            fn $iamax(n: i32, x: *const $ty, ix: i32) -> usize;
            fn $rot(n: i32, x: *mut $ty, ix: i32, y: *mut $ty, iy: i32, c: $ty, s: $ty);
            fn $asum(n: i32, x: *const $ty, ix: i32) -> $ty;
            fn $swap(n: i32, x: *mut $ty, ix: i32, y: *mut $ty, iy: i32);
        }
    };
}

macro_rules! complex_vendor {
    ($ty:ty, $real:ty, $axpy:ident, $dot:ident, $norm:ident, $copy:ident, $scal:ident, $iamax:ident, $rot:ident, $asum:ident, $swap:ident, $dotu:ident) => {
        cblas_symbols! {
            fn $axpy(n: i32, alpha: *const $ty, x: *const $ty, ix: i32, y: *mut $ty, iy: i32);
            fn $dot(n: i32, x: *const $ty, ix: i32, y: *const $ty, iy: i32, result: *mut $ty);
            fn $norm(n: i32, x: *const $ty, ix: i32) -> $real;
            fn $copy(n: i32, x: *const $ty, ix: i32, y: *mut $ty, iy: i32);
            fn $scal(n: i32, alpha: *const $ty, x: *mut $ty, ix: i32);
            fn $iamax(n: i32, x: *const $ty, ix: i32) -> usize;
            fn $rot(n: i32, x: *mut $ty, ix: i32, y: *mut $ty, iy: i32, c: $real, s: $real);
            fn $asum(n: i32, x: *const $ty, ix: i32) -> $real;
            fn $swap(n: i32, x: *mut $ty, ix: i32, y: *mut $ty, iy: i32);
            fn $dotu(n: i32, x: *const $ty, ix: i32, y: *const $ty, iy: i32, result: *mut $ty);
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
    cblas_srot,
    cblas_sasum,
    cblas_sswap
);
real_vendor!(
    f64,
    cblas_daxpy,
    cblas_ddot,
    cblas_dnrm2,
    cblas_dcopy,
    cblas_dscal,
    cblas_idamax,
    cblas_drot,
    cblas_dasum,
    cblas_dswap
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
    cblas_csrot,
    cblas_scasum,
    cblas_cswap,
    cblas_cdotu_sub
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
    cblas_zdrot,
    cblas_dzasum,
    cblas_zswap,
    cblas_zdotu_sub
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

macro_rules! vendor_dotu {
    (real, $func:ident, $out:ident, $($arg:expr),+) => { unreachable!("DOTU uses complex vectors") };
    (complex, $func:ident, $out:ident, $($arg:expr),+) => {
        vendor_dot!(complex, $func, $out, $($arg),+)
    };
}

macro_rules! rust_dotu {
    (real, $out:ident, $x:expr, $y:expr) => {
        unreachable!("DOTU uses complex vectors")
    };
    (complex, $out:ident, $x:expr, $y:expr) => {
        $out[0] = ($x).dot_unconjugated($y).unwrap()
    };
}

macro_rules! squared_magnitude {
    (real, $x:ident) => {
        f64::from(*$x).powi(2)
    };
    (complex, $x:ident) => {
        f64::from($x.re).powi(2) + f64::from($x.im).powi(2)
    };
}

macro_rules! vectors {
    ($name:ident, $ty:ty, $kind:ident, $axpy:ident, $dot:ident, $norm:ident, $copy:ident, $scal:ident, $iamax:ident, $rot:ident, $asum:ident, $swap:ident, $dotu:ident) => {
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
            let y = data.vec::<$ty>(
                if matches!(case.op, Dot | Dotu | Axpy | Copy | Scal | Rot | Swap) {
                    span
                } else {
                    1
                },
            );
            let pair = if matches!(case.op, Rot | Swap) {
                [x[0].as_slice(), y.as_slice()].concat()
            } else {
                Vec::new()
            };
            let ys =
                matches!(case.op, Dot | Dotu).then(|| Strided::new(&y, start, inc, len).unwrap());
            let seed = match case.op {
                Rot | Swap => &pair,
                Dot | Dotu => &y[..1],
                _ => &y,
            };
            let (n, step) = (len as i32, inc as i32);
            let alpha = <$ty>::make(0.5, 0.);
            let scale = <$ty>::make(0.75, 0.125);
            #[cfg(all(feature = "x86", target_arch = "x86_64"))]
            let vectorized = inc == 1
                && (matches!(case.op, Dot | Dotu | Axpy)
                    || case.op == Scal && matches!(case.precision, Precision::S | Precision::D))
                && crate::x86::cpu().is_some_and(|cpu| len * size_of::<$ty>() >= cpu.bytes());
            let reset = matches!(case.op, Axpy | Scal | Rot | Swap);
            // Use a widened scalar reference for these finite, bounded inputs.
            // A faulty norm in either implementation must not disqualify the other.
            let norm_reference: Option<Vec<$ty>> = (case.op == Norm).then(|| {
                views
                    .iter()
                    .map(|view| {
                        let sum: f64 = view.iter().map(|x| squared_magnitude!($kind, x)).sum();
                        <$ty>::make(sum.sqrt(), 0.)
                    })
                    .collect()
            });

            runner.compare_with_reference(
                case,
                seed,
                reset,
                case.blocks,
                0.,
                |got, expected| {
                    if matches!(case.op, Iamax | Copy | Swap) {
                        got == expected
                    } else {
                        <$ty>::close(got, expected)
                    }
                },
                norm_reference.as_deref(),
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
                                Dotu => vendor_dotu!(
                                    $kind,
                                    $dotu,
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
                                Asum => {
                                    out[0] = <$ty>::make(f64::from($asum(n, x.as_ptr(), step)), 0.)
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
                                Swap => {
                                    let (left, right) = out.split_at_mut(span);
                                    $swap(n, left.as_mut_ptr(), step, right.as_mut_ptr(), step);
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
                            (Dotu, 1) => {
                                rust_dotu!($kind, out, x, black_box(y.as_slice()));
                            }
                            (Norm, 1) => out[0] = <$ty>::make(f64::from(x.norm()), 0.),
                            (Asum, 1) => out[0] = <$ty>::make(f64::from(x.abs_sum()), 0.),
                            (Scal, 1) => out.scale(scale),
                            (Iamax, 1) => {
                                out[0] = <$ty>::make(x.max_abs_index().unwrap() as f64, 0.)
                            }
                            (Rot, 1) => {
                                let (left, right) = out.split_at_mut(span);
                                rotation::rotate(0.8, 0.6, left, right).unwrap();
                            }
                            (Swap, 1) => {
                                let (left, right) = out.split_at_mut(span);
                                left.swap_with(right).unwrap();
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
                            (Dotu, _) => {
                                rust_dotu!(
                                    $kind,
                                    out,
                                    black_box(xs),
                                    black_box(ys.as_ref().unwrap())
                                );
                            }
                            (Norm, _) => out[0] = <$ty>::make(f64::from(black_box(xs).norm()), 0.),
                            (Asum, _) => {
                                out[0] = <$ty>::make(f64::from(black_box(xs).abs_sum()), 0.)
                            }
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
                            (Swap, _) => {
                                let (left, right) = out.split_at_mut(span);
                                let mut left = StridedMut::new(left, start, inc, len).unwrap();
                                let mut right = StridedMut::new(right, start, inc, len).unwrap();
                                left.swap_with(&mut right).unwrap();
                            }
                            _ => unreachable!(),
                        }
                        #[cfg(all(feature = "x86", target_arch = "x86_64"))]
                        if vectorized {
                            return Route::X86;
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
    cblas_srot,
    cblas_sasum,
    cblas_sswap,
    absent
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
    cblas_drot,
    cblas_dasum,
    cblas_dswap,
    absent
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
    cblas_csrot,
    cblas_scasum,
    cblas_cswap,
    cblas_cdotu_sub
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
    cblas_zdrot,
    cblas_dzasum,
    cblas_zswap,
    cblas_zdotu_sub
);

pub(super) fn run(runner: &mut Runner, case: &Case, data: &mut Data) {
    match case.precision {
        Precision::S => single(runner, case, data),
        Precision::D => double(runner, case, data),
        Precision::C => complex_single(runner, case, data),
        Precision::Z => complex_double(runner, case, data),
    }
}
