use super::{Backend, Case, Data, Op, Precision, Route, Runner, Value};
use blas_rust::{
    rotation, Complex32, Complex64, ComplexVectorMut, PreciseDot, Strided, StridedMut,
};
use std::hint::black_box;

cblas_symbols! {
    fn cblas_dsdot(n: i32, x: *const f32, ix: i32, y: *const f32, iy: i32) -> f64;
    fn cblas_sdsdot(n: i32, offset: f32, x: *const f32, ix: i32, y: *const f32, iy: i32) -> f32;
    fn cblas_csscal(n: i32, alpha: f32, x: *mut Complex32, inc: i32);
    fn cblas_zdscal(n: i32, alpha: f64, x: *mut Complex64, inc: i32);
    fn cblas_srotg(a: *mut f32, b: *mut f32, c: *mut f32, s: *mut f32);
    fn cblas_drotg(a: *mut f64, b: *mut f64, c: *mut f64, s: *mut f64);
    fn cblas_crotg(a: *mut Complex32, b: *mut Complex32, c: *mut f32, s: *mut Complex32);
    fn cblas_zrotg(a: *mut Complex64, b: *mut Complex64, c: *mut f64, s: *mut Complex64);
    fn cblas_srotm(n: i32, x: *mut f32, ix: i32, y: *mut f32, iy: i32, p: *const f32);
    fn cblas_drotm(n: i32, x: *mut f64, ix: i32, y: *mut f64, iy: i32, p: *const f64);
    fn cblas_srotmg(d1: *mut f32, d2: *mut f32, x1: *mut f32, y1: f32, p: *mut f32);
    fn cblas_drotmg(d1: *mut f64, d2: *mut f64, x1: *mut f64, y1: f64, p: *mut f64);
}

fn span(case: &Case) -> (usize, usize) {
    let last = (case.m - 1) * case.inc.unsigned_abs();
    (if case.inc < 0 { last } else { 0 }, last + 1)
}

fn precise_dot(runner: &mut Runner, case: &Case, data: &mut Data) {
    let (start, span) = span(case);
    let (n, inc) = (case.m as i32, case.inc as i32);
    let (x, y) = (data.vec::<f32>(span), data.vec::<f32>(span));
    let xv = Strided::new(&x, start, case.inc, case.m).unwrap();
    let yv = Strided::new(&y, start, case.inc, case.m).unwrap();
    let offset = 0.75;
    let rounded = case.op == Op::DotPreciseWithOffset;
    let sum: f64 = xv
        .iter()
        .zip(yv.iter())
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    let reference = if rounded {
        f64::from((sum + f64::from(offset)) as f32)
    } else {
        sum
    };
    runner.compare_with_reference(
        case,
        &[0_f64],
        false,
        1,
        0.,
        |got, expected| {
            if rounded {
                f32::close(got as f32, expected as f32)
            } else {
                f64::close(got, expected)
            }
        },
        Some(&[reference]),
        |_, mode, out, _| {
            out[0] = if mode == Backend::OpenBlas {
                // The validated spans cover all logical indices. CBLAS takes the
                // base pointer when an increment is negative.
                unsafe {
                    if rounded {
                        f64::from(cblas_sdsdot(n, offset, x.as_ptr(), inc, y.as_ptr(), inc))
                    } else {
                        cblas_dsdot(n, x.as_ptr(), inc, y.as_ptr(), inc)
                    }
                }
            } else if case.inc == 1 {
                if rounded {
                    f64::from(x.as_slice().dot_precise_with_offset(&y, offset).unwrap())
                } else {
                    x.as_slice().dot_precise(&y).unwrap()
                }
            } else if rounded {
                f64::from(xv.dot_precise_with_offset(&yv, offset).unwrap())
            } else {
                xv.dot_precise(&yv).unwrap()
            };
            route(mode)
        },
    );
}

fn route(mode: Backend) -> Route {
    if mode == Backend::OpenBlas {
        Route::OpenBlas
    } else {
        Route::Portable
    }
}

macro_rules! real_cases {
    ($name:ident, $ty:ty, $rotg:ident, $rotm:ident, $rotmg:ident) => {
        fn $name(runner: &mut Runner, case: &Case, data: &mut Data) {
            match case.op {
                Op::Rotg => {
                    let a: $ty = 0.75;
                    let b: $ty = -0.5;
                    runner.compare(
                        case,
                        &[0.; 4],
                        false,
                        1,
                        0.,
                        <$ty>::close,
                        |_, mode, out, _| {
                            let (mut a, mut b) = (black_box(a), black_box(b));
                            if mode == Backend::OpenBlas {
                                let (mut c, mut s) = (0., 0.);
                                // Local scalar outputs are initialized and disjoint.
                                unsafe { $rotg(&mut a, &mut b, &mut c, &mut s) };
                                out.copy_from_slice(&[a, b, c, s]);
                            } else {
                                let result = rotation::givens(a, b);
                                out.copy_from_slice(&[result.r, result.z, result.c, result.s]);
                            }
                            route(mode)
                        },
                    );
                }
                Op::Rotmg => {
                    let seed: [$ty; 7] = [0.; 7];
                    runner.compare(
                        case,
                        &seed,
                        false,
                        1,
                        0.,
                        <$ty>::close,
                        |_, mode, out, _| {
                            let (mut d1, mut d2, mut x1, y1) = black_box((2., 0.75, 1.25, -0.5));
                            let h = if mode == Backend::OpenBlas {
                                let mut p = [0.; 5];
                                // Netlib's packed flag omits coefficients fixed by the flag.
                                unsafe { $rotmg(&mut d1, &mut d2, &mut x1, y1, p.as_mut_ptr()) };
                                match p[0] {
                                    -2. => [1., 0., 0., 1.],
                                    -1. => [p[1], p[3], p[2], p[4]],
                                    0. => [1., p[3], p[2], 1.],
                                    1. => [p[1], 1., -1., p[4]],
                                    flag => panic!("invalid ROTMG flag {flag}"),
                                }
                            } else {
                                let result = rotation::modified_givens(d1, d2, x1, y1);
                                (d1, d2, x1) = (result.d1, result.d2, result.x1);
                                let r = result.rotation;
                                [r.h11, r.h12, r.h21, r.h22]
                            };
                            out[..3].copy_from_slice(&[d1, d2, x1]);
                            out[3..].copy_from_slice(&h);
                            route(mode)
                        },
                    );
                }
                Op::Rotm => {
                    let (start, span) = span(case);
                    let (n, inc) = (case.m as i32, case.inc as i32);
                    let seed = data.vec::<$ty>(2 * span);
                    let rotation = rotation::ModifiedRotation {
                        h11: 0.75,
                        h12: -0.25,
                        h21: 0.5,
                        h22: 1.125,
                    };
                    let parameters = [-1., rotation.h11, rotation.h21, rotation.h12, rotation.h22];
                    runner.compare(case, &seed, true, 1, 0., <$ty>::close, |_, mode, out, _| {
                        let (x, y) = out.split_at_mut(span);
                        if mode == Backend::OpenBlas {
                            // The two strided spans are disjoint and the parameter array has five entries.
                            unsafe {
                                $rotm(
                                    n,
                                    x.as_mut_ptr(),
                                    inc,
                                    y.as_mut_ptr(),
                                    inc,
                                    parameters.as_ptr(),
                                )
                            };
                        } else if case.inc == 1 {
                            rotation.apply(x, y).unwrap();
                        } else {
                            rotation
                                .apply_strided(
                                    StridedMut::new(x, start, case.inc, case.m).unwrap(),
                                    StridedMut::new(y, start, case.inc, case.m).unwrap(),
                                )
                                .unwrap();
                        }
                        route(mode)
                    });
                }
                _ => unreachable!(),
            }
        }
    };
}

macro_rules! complex_cases {
    ($name:ident, $ty:ty, $rotg:ident, $scal:ident) => {
        fn $name(runner: &mut Runner, case: &Case, data: &mut Data) {
            match case.op {
                Op::Rotg => {
                    let a = <$ty>::new(0.75, 0.25);
                    let b = <$ty>::new(-0.5, 0.125);
                    let seed = [<$ty>::new(0., 0.); 3];
                    // Independent ROTG reference. Some CBLAS builds overwrite
                    // only one component of the returned complex radius.
                    let norm = (0.75_f64.powi(2) + 0.25_f64.powi(2)).sqrt();
                    let total = norm.hypot(0.5_f64.hypot(0.125));
                    let expected = [
                        <$ty>::make(0.75 * total / norm, 0.25 * total / norm),
                        <$ty>::make(norm / total, 0.),
                        <$ty>::make(-0.34375 / (norm * total), -0.21875 / (norm * total)),
                    ];
                    runner.compare_with_reference(
                        case,
                        &seed,
                        false,
                        1,
                        0.,
                        <$ty>::close,
                        Some(&expected),
                        |_, mode, out, _| {
                            let (mut a, mut b) = (black_box(a), black_box(b));
                            if mode == Backend::OpenBlas {
                                let (mut c, mut s) = (0., <$ty>::new(0., 0.));
                                // Separate real and complex scalar outputs match CBLAS ROTG.
                                unsafe { $rotg(&mut a, &mut b, &mut c, &mut s) };
                                out.copy_from_slice(&[a, <$ty>::new(c, 0.), s]);
                            } else {
                                let result = rotation::givens(a, b);
                                out.copy_from_slice(&[
                                    result.r,
                                    <$ty>::new(result.c, 0.),
                                    result.s,
                                ]);
                            }
                            route(mode)
                        },
                    );
                }
                Op::ScalReal => {
                    let (start, span) = span(case);
                    let seed = data.vec::<$ty>(span);
                    let alpha = 0.75;
                    runner.compare(case, &seed, true, 1, 0., <$ty>::close, |_, mode, out, _| {
                        if mode == Backend::OpenBlas {
                            // The validated span covers the positive increment and every active element.
                            unsafe {
                                $scal(case.m as i32, alpha, out.as_mut_ptr(), case.inc as i32)
                            };
                        } else if case.inc == 1 {
                            out.scale_real(alpha);
                        } else {
                            StridedMut::new(out, start, case.inc, case.m)
                                .unwrap()
                                .scale_real(alpha);
                        }
                        route(mode)
                    });
                }
                _ => unreachable!(),
            }
        }
    };
}

real_cases!(single, f32, cblas_srotg, cblas_srotm, cblas_srotmg);
real_cases!(double, f64, cblas_drotg, cblas_drotm, cblas_drotmg);
complex_cases!(complex_single, Complex32, cblas_crotg, cblas_csscal);
complex_cases!(complex_double, Complex64, cblas_zrotg, cblas_zdscal);

pub(super) fn run(runner: &mut Runner, case: &Case, data: &mut Data) {
    if matches!(case.op, Op::DotPrecise | Op::DotPreciseWithOffset) {
        precise_dot(runner, case, data);
        return;
    }
    match case.precision {
        Precision::S => single(runner, case, data),
        Precision::D => double(runner, case, data),
        Precision::C => complex_single(runner, case, data),
        Precision::Z => complex_double(runner, case, data),
    }
}
