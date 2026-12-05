#![cfg(feature = "reference-blas")]

use blas_rust::prelude::*;
use blas_rust::rotation::{self, ModifiedRotation};
use std::ffi::c_void;

extern "C" {
    fn cblas_saxpy(n: i32, alpha: f32, x: *const f32, inc_x: i32, y: *mut f32, inc_y: i32);
    fn cblas_daxpy(n: i32, alpha: f64, x: *const f64, inc_x: i32, y: *mut f64, inc_y: i32);
    fn cblas_scopy(n: i32, x: *const f32, inc_x: i32, y: *mut f32, inc_y: i32);
    fn cblas_dcopy(n: i32, x: *const f64, inc_x: i32, y: *mut f64, inc_y: i32);
    fn cblas_sswap(n: i32, x: *mut f32, inc_x: i32, y: *mut f32, inc_y: i32);
    fn cblas_dswap(n: i32, x: *mut f64, inc_x: i32, y: *mut f64, inc_y: i32);
    fn cblas_sscal(n: i32, alpha: f32, x: *mut f32, inc_x: i32);
    fn cblas_dscal(n: i32, alpha: f64, x: *mut f64, inc_x: i32);
    fn cblas_sdot(n: i32, x: *const f32, inc_x: i32, y: *const f32, inc_y: i32) -> f32;
    fn cblas_ddot(n: i32, x: *const f64, inc_x: i32, y: *const f64, inc_y: i32) -> f64;
    fn cblas_sasum(n: i32, x: *const f32, inc_x: i32) -> f32;
    fn cblas_dasum(n: i32, x: *const f64, inc_x: i32) -> f64;
    fn cblas_snrm2(n: i32, x: *const f32, inc_x: i32) -> f32;
    fn cblas_dnrm2(n: i32, x: *const f64, inc_x: i32) -> f64;
    fn cblas_isamax(n: i32, x: *const f32, inc_x: i32) -> usize;
    fn cblas_idamax(n: i32, x: *const f64, inc_x: i32) -> usize;

    fn cblas_srot(n: i32, x: *mut f32, inc_x: i32, y: *mut f32, inc_y: i32, c: f32, s: f32);
    fn cblas_drot(n: i32, x: *mut f64, inc_x: i32, y: *mut f64, inc_y: i32, c: f64, s: f64);
    fn cblas_srotg(a: *mut f32, b: *mut f32, c: *mut f32, s: *mut f32);
    fn cblas_drotg(a: *mut f64, b: *mut f64, c: *mut f64, s: *mut f64);
    fn cblas_srotm(n: i32, x: *mut f32, inc_x: i32, y: *mut f32, inc_y: i32, params: *const f32);
    fn cblas_drotm(n: i32, x: *mut f64, inc_x: i32, y: *mut f64, inc_y: i32, params: *const f64);
    fn cblas_srotmg(d1: *mut f32, d2: *mut f32, x1: *mut f32, y1: f32, params: *mut f32);
    fn cblas_drotmg(d1: *mut f64, d2: *mut f64, x1: *mut f64, y1: f64, params: *mut f64);
    fn cblas_sdsdot(
        n: i32,
        alpha: f32,
        x: *const f32,
        inc_x: i32,
        y: *const f32,
        inc_y: i32,
    ) -> f32;
    fn cblas_dsdot(n: i32, x: *const f32, inc_x: i32, y: *const f32, inc_y: i32) -> f64;

    fn cblas_caxpy(
        n: i32,
        alpha: *const c_void,
        x: *const c_void,
        inc_x: i32,
        y: *mut c_void,
        inc_y: i32,
    );
    fn cblas_zaxpy(
        n: i32,
        alpha: *const c_void,
        x: *const c_void,
        inc_x: i32,
        y: *mut c_void,
        inc_y: i32,
    );
    fn cblas_ccopy(n: i32, x: *const c_void, inc_x: i32, y: *mut c_void, inc_y: i32);
    fn cblas_zcopy(n: i32, x: *const c_void, inc_x: i32, y: *mut c_void, inc_y: i32);
    fn cblas_cswap(n: i32, x: *mut c_void, inc_x: i32, y: *mut c_void, inc_y: i32);
    fn cblas_zswap(n: i32, x: *mut c_void, inc_x: i32, y: *mut c_void, inc_y: i32);
    fn cblas_cscal(n: i32, alpha: *const c_void, x: *mut c_void, inc_x: i32);
    fn cblas_zscal(n: i32, alpha: *const c_void, x: *mut c_void, inc_x: i32);
    fn cblas_csscal(n: i32, alpha: f32, x: *mut c_void, inc_x: i32);
    fn cblas_zdscal(n: i32, alpha: f64, x: *mut c_void, inc_x: i32);
    fn cblas_cdotu_sub(
        n: i32,
        x: *const c_void,
        inc_x: i32,
        y: *const c_void,
        inc_y: i32,
        result: *mut c_void,
    );
    fn cblas_cdotc_sub(
        n: i32,
        x: *const c_void,
        inc_x: i32,
        y: *const c_void,
        inc_y: i32,
        result: *mut c_void,
    );
    fn cblas_zdotu_sub(
        n: i32,
        x: *const c_void,
        inc_x: i32,
        y: *const c_void,
        inc_y: i32,
        result: *mut c_void,
    );
    fn cblas_zdotc_sub(
        n: i32,
        x: *const c_void,
        inc_x: i32,
        y: *const c_void,
        inc_y: i32,
        result: *mut c_void,
    );
    fn cblas_scasum(n: i32, x: *const c_void, inc_x: i32) -> f32;
    fn cblas_dzasum(n: i32, x: *const c_void, inc_x: i32) -> f64;
    fn cblas_scnrm2(n: i32, x: *const c_void, inc_x: i32) -> f32;
    fn cblas_dznrm2(n: i32, x: *const c_void, inc_x: i32) -> f64;
    fn cblas_icamax(n: i32, x: *const c_void, inc_x: i32) -> usize;
    fn cblas_izamax(n: i32, x: *const c_void, inc_x: i32) -> usize;
    fn cblas_csrot(n: i32, x: *mut c_void, inc_x: i32, y: *mut c_void, inc_y: i32, c: f32, s: f32);
    fn cblas_zdrot(n: i32, x: *mut c_void, inc_x: i32, y: *mut c_void, inc_y: i32, c: f64, s: f64);
    fn cblas_crotg(a: *mut c_void, b: *mut c_void, c: *mut f32, s: *mut c_void);
    fn cblas_zrotg(a: *mut c_void, b: *mut c_void, c: *mut f64, s: *mut c_void);
}

fn close_f32(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() <= 2e-5 * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

fn close_f64(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-13 * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

fn close_c32(actual: Complex32, expected: Complex32) {
    close_f32(actual.re, expected.re);
    close_f32(actual.im, expected.im);
}

fn close_c64(actual: Complex64, expected: Complex64) {
    close_f64(actual.re, expected.re);
    close_f64(actual.im, expected.im);
}

fn expand_rotm_f32(p: &[f32; 5]) -> ModifiedRotation<f32> {
    match p[0] {
        -2.0 => ModifiedRotation {
            h11: 1.0,
            h12: 0.0,
            h21: 0.0,
            h22: 1.0,
        },
        -1.0 => ModifiedRotation {
            h11: p[1],
            h12: p[3],
            h21: p[2],
            h22: p[4],
        },
        0.0 => ModifiedRotation {
            h11: 1.0,
            h12: p[3],
            h21: p[2],
            h22: 1.0,
        },
        1.0 => ModifiedRotation {
            h11: p[1],
            h12: 1.0,
            h21: -1.0,
            h22: p[4],
        },
        flag => panic!("unexpected reference ROTMG flag {flag}"),
    }
}

fn expand_rotm_f64(p: &[f64; 5]) -> ModifiedRotation<f64> {
    match p[0] {
        -2.0 => ModifiedRotation {
            h11: 1.0,
            h12: 0.0,
            h21: 0.0,
            h22: 1.0,
        },
        -1.0 => ModifiedRotation {
            h11: p[1],
            h12: p[3],
            h21: p[2],
            h22: p[4],
        },
        0.0 => ModifiedRotation {
            h11: 1.0,
            h12: p[3],
            h21: p[2],
            h22: 1.0,
        },
        1.0 => ModifiedRotation {
            h11: p[1],
            h12: 1.0,
            h21: -1.0,
            h22: p[4],
        },
        flag => panic!("unexpected reference ROTMG flag {flag}"),
    }
}

fn check_s_rotmg(d1: f32, d2: f32, x1: f32, y1: f32) {
    let (mut reference_d1, mut reference_d2, mut reference_x1) = (d1, d2, x1);
    let mut params = [0.0; 5];
    unsafe {
        cblas_srotmg(
            &mut reference_d1,
            &mut reference_d2,
            &mut reference_x1,
            y1,
            params.as_mut_ptr(),
        )
    };
    let actual = rotation::modified_givens(d1 as f32, d2, x1, y1);
    close_f32(actual.d1, reference_d1);
    close_f32(actual.d2, reference_d2);
    close_f32(actual.x1, reference_x1);
    let expected = expand_rotm_f32(&params);
    close_f32(actual.rotation.h11, expected.h11);
    close_f32(actual.rotation.h12, expected.h12);
    close_f32(actual.rotation.h21, expected.h21);
    close_f32(actual.rotation.h22, expected.h22);
}

fn check_d_rotmg(d1: f64, d2: f64, x1: f64, y1: f64) {
    let (mut reference_d1, mut reference_d2, mut reference_x1) = (d1, d2, x1);
    let mut params = [0.0; 5];
    unsafe {
        cblas_drotmg(
            &mut reference_d1,
            &mut reference_d2,
            &mut reference_x1,
            y1,
            params.as_mut_ptr(),
        )
    };
    let actual = rotation::modified_givens(d1 as f64, d2, x1, y1);
    close_f64(actual.d1, reference_d1);
    close_f64(actual.d2, reference_d2);
    close_f64(actual.x1, reference_x1);
    let expected = expand_rotm_f64(&params);
    close_f64(actual.rotation.h11, expected.h11);
    close_f64(actual.rotation.h12, expected.h12);
    close_f64(actual.rotation.h21, expected.h21);
    close_f64(actual.rotation.h22, expected.h22);
}

#[test]
fn all_single_real_level1_routines_match_reference() {
    let x = [1.0_f32, -2.0, 3.5, 0.25];
    let y = [4.0_f32, -1.0, 2.0, 5.0];
    let n = x.len() as i32;

    assert_eq!(x.dot(&y).unwrap(), unsafe {
        cblas_sdot(n, x.as_ptr(), 1, y.as_ptr(), 1)
    });
    close_f32(x.abs_sum(), unsafe { cblas_sasum(n, x.as_ptr(), 1) });
    close_f32(x.norm(), unsafe { cblas_snrm2(n, x.as_ptr(), 1) });
    assert_eq!(
        x.max_abs_index(),
        Some(unsafe { cblas_isamax(n, x.as_ptr(), 1) })
    );

    let mut actual = y;
    let mut expected = y;
    actual.add_scaled(0.5, &x).unwrap();
    unsafe { cblas_saxpy(n, 0.5, x.as_ptr(), 1, expected.as_mut_ptr(), 1) };
    for (a, e) in actual.iter().zip(expected) {
        close_f32(*a, e);
    }

    actual = [0.0; 4];
    unsafe { cblas_scopy(n, x.as_ptr(), 1, actual.as_mut_ptr(), 1) };
    expected.copy_from_slice(&x);
    assert_eq!(expected, x);
    assert_eq!(actual, expected);

    actual = x;
    unsafe { cblas_sscal(n, -2.0, actual.as_mut_ptr(), 1) };
    let mut scaled = x;
    scaled.scale(-2.0);
    assert_eq!(actual, scaled);

    let mut swap_actual = x;
    let mut swap_expected = y;
    let mut reference_swap_x = x;
    let mut reference_swap_y = y;
    unsafe {
        cblas_sswap(
            n,
            reference_swap_x.as_mut_ptr(),
            1,
            reference_swap_y.as_mut_ptr(),
            1,
        )
    };
    swap_actual.swap_with(&mut swap_expected).unwrap();
    assert_eq!(swap_actual, reference_swap_x);
    assert_eq!(swap_expected, reference_swap_y);

    let mut rx = x;
    let mut ry = y;
    let mut ex = x;
    let mut ey = y;
    rotation::rotate(0.8, 0.6, &mut rx, &mut ry).unwrap();
    unsafe { cblas_srot(n, ex.as_mut_ptr(), 1, ey.as_mut_ptr(), 1, 0.8, 0.6) };
    for (a, e) in rx.iter().zip(ex) {
        close_f32(*a, e);
    }
    for (a, e) in ry.iter().zip(ey) {
        close_f32(*a, e);
    }

    let (mut a, mut b, mut c, mut sine) = (3.0_f32, -4.0_f32, 0.0, 0.0);
    unsafe { cblas_srotg(&mut a, &mut b, &mut c, &mut sine) };
    let result = rotation::givens(3.0 as f32, -4.0);
    close_f32(result.r, a);
    close_f32(result.z, b);
    close_f32(result.c, c);
    close_f32(result.s, sine);

    let rotation = ModifiedRotation {
        h11: 1.5,
        h12: -0.25,
        h21: 0.75,
        h22: 2.0,
    };
    let params = [-1.0, rotation.h11, rotation.h21, rotation.h12, rotation.h22];
    let (mut rx, mut ry, mut ex, mut ey) = (x, y, x, y);
    rotation.apply(&mut rx, &mut ry).unwrap();
    unsafe { cblas_srotm(n, ex.as_mut_ptr(), 1, ey.as_mut_ptr(), 1, params.as_ptr()) };
    for (a, e) in rx.iter().zip(ex) {
        close_f32(*a, e);
    }
    for (a, e) in ry.iter().zip(ey) {
        close_f32(*a, e);
    }

    let (rd1, rd2, rx1) = (2.0_f32, 3.0_f32, 4.0_f32);
    let mut reference_d1 = rd1;
    let mut reference_d2 = rd2;
    let mut reference_x1 = rx1;
    let y1 = 5.0_f32;
    let mut p = [0.0; 5];
    unsafe {
        cblas_srotmg(
            &mut reference_d1,
            &mut reference_d2,
            &mut reference_x1,
            y1,
            p.as_mut_ptr(),
        )
    };
    let generated = rotation::modified_givens(rd1 as f32, rd2, rx1, y1);
    close_f32(generated.d1, reference_d1);
    close_f32(generated.d2, reference_d2);
    close_f32(generated.x1, reference_x1);
    let expanded = expand_rotm_f32(&p);
    close_f32(generated.rotation.h11, expanded.h11);
    close_f32(generated.rotation.h12, expanded.h12);
    close_f32(generated.rotation.h21, expanded.h21);
    close_f32(generated.rotation.h22, expanded.h22);

    close_f32(x.dot_precise_with_offset(&y, 0.25).unwrap(), unsafe {
        cblas_sdsdot(n, 0.25, x.as_ptr(), 1, y.as_ptr(), 1)
    });
}

#[test]
fn rotation_generators_cover_zero_sign_and_rescaling_paths() {
    for (a, b) in [(0.0_f32, 0.0), (0.0, -3.0), (-3.0, 0.0), (-3.0, 4.0)] {
        let (mut reference_a, mut reference_b, mut c, mut sine) = (a, b, 0.0, 0.0);
        unsafe { cblas_srotg(&mut reference_a, &mut reference_b, &mut c, &mut sine) };
        let actual = rotation::givens(a as f32, b);
        close_f32(actual.r, reference_a);
        close_f32(actual.z, reference_b);
        close_f32(actual.c, c);
        close_f32(actual.s, sine);
    }

    for (a, b) in [(0.0_f64, 0.0), (0.0, -3.0), (-3.0, 0.0), (-3.0, 4.0)] {
        let (mut reference_a, mut reference_b, mut c, mut sine) = (a, b, 0.0, 0.0);
        unsafe { cblas_drotg(&mut reference_a, &mut reference_b, &mut c, &mut sine) };
        let actual = rotation::givens(a as f64, b);
        close_f64(actual.r, reference_a);
        close_f64(actual.z, reference_b);
        close_f64(actual.c, c);
        close_f64(actual.s, sine);
    }

    for (a, b) in [
        (Complex32::default(), Complex32::default()),
        (Complex32::default(), Complex32::new(-3.0, 4.0)),
        (Complex32::new(-3.0, 4.0), Complex32::default()),
    ] {
        let (mut reference_a, mut reference_b) = (a, b);
        let mut c = 0.0;
        let mut sine = Complex32::default();
        unsafe {
            cblas_crotg(
                (&mut reference_a as *mut Complex32).cast(),
                (&mut reference_b as *mut Complex32).cast(),
                &mut c,
                (&mut sine as *mut Complex32).cast(),
            )
        };
        let actual = rotation::givens(a, b);
        close_c32(actual.r, reference_a);
        close_f32(actual.c, c);
        close_c32(actual.s, sine);
    }

    for (a, b) in [
        (Complex64::default(), Complex64::default()),
        (Complex64::default(), Complex64::new(-3.0, 4.0)),
        (Complex64::new(-3.0, 4.0), Complex64::default()),
    ] {
        let (mut reference_a, mut reference_b) = (a, b);
        let mut c = 0.0;
        let mut sine = Complex64::default();
        unsafe {
            cblas_zrotg(
                (&mut reference_a as *mut Complex64).cast(),
                (&mut reference_b as *mut Complex64).cast(),
                &mut c,
                (&mut sine as *mut Complex64).cast(),
            )
        };
        let actual = rotation::givens(a, b);
        close_c64(actual.r, reference_a);
        close_f64(actual.c, c);
        close_c64(actual.s, sine);
    }

    for (d1, d2, x1, y1) in [
        (-1.0_f64, 3.0, 4.0, 5.0),
        (2.0, 3.0, 4.0, 0.0),
        (3.0, 1.0, 4.0, 1.0),
        (2.0, 3.0, 4.0, 5.0),
        (1e-10, 1.0, 4.0, 1.0),
        (1e10, 1.0, 4.0, 1.0),
    ] {
        check_s_rotmg(d1 as f32, d2 as f32, x1 as f32, y1 as f32);
        check_d_rotmg(d1, d2, x1, y1);
    }
}

#[test]
fn all_double_real_level1_routines_match_reference() {
    let x = [1.0_f64, -2.0, 3.5, 0.25];
    let y = [4.0_f64, -1.0, 2.0, 5.0];
    let n = x.len() as i32;

    close_f64(x.dot(&y).unwrap(), unsafe {
        cblas_ddot(n, x.as_ptr(), 1, y.as_ptr(), 1)
    });
    close_f64(x.abs_sum(), unsafe { cblas_dasum(n, x.as_ptr(), 1) });
    close_f64(x.norm(), unsafe { cblas_dnrm2(n, x.as_ptr(), 1) });
    assert_eq!(
        x.max_abs_index(),
        Some(unsafe { cblas_idamax(n, x.as_ptr(), 1) })
    );

    let mut actual = y;
    let mut expected = y;
    actual.add_scaled(0.5, &x).unwrap();
    unsafe { cblas_daxpy(n, 0.5, x.as_ptr(), 1, expected.as_mut_ptr(), 1) };
    for (a, e) in actual.iter().zip(expected) {
        close_f64(*a, e);
    }

    let mut copied = [0.0; 4];
    unsafe { cblas_dcopy(n, x.as_ptr(), 1, copied.as_mut_ptr(), 1) };
    let mut rust_copy = [0.0; 4];
    rust_copy.copy_from_slice(&x);
    assert_eq!(copied, rust_copy);

    let mut scaled = x;
    let mut reference_scaled = x;
    scaled.scale(-2.0);
    unsafe { cblas_dscal(n, -2.0, reference_scaled.as_mut_ptr(), 1) };
    assert_eq!(scaled, reference_scaled);

    let mut sx = x;
    let mut sy = y;
    let mut ex = x;
    let mut ey = y;
    sx.swap_with(&mut sy).unwrap();
    unsafe { cblas_dswap(n, ex.as_mut_ptr(), 1, ey.as_mut_ptr(), 1) };
    assert_eq!(sx, ex);
    assert_eq!(sy, ey);

    let mut rx = x;
    let mut ry = y;
    let mut ex = x;
    let mut ey = y;
    rotation::rotate(0.8, 0.6, &mut rx, &mut ry).unwrap();
    unsafe { cblas_drot(n, ex.as_mut_ptr(), 1, ey.as_mut_ptr(), 1, 0.8, 0.6) };
    for (a, e) in rx.iter().zip(ex) {
        close_f64(*a, e);
    }
    for (a, e) in ry.iter().zip(ey) {
        close_f64(*a, e);
    }

    let (mut a, mut b, mut c, mut sine) = (3.0_f64, -4.0_f64, 0.0, 0.0);
    unsafe { cblas_drotg(&mut a, &mut b, &mut c, &mut sine) };
    let result = rotation::givens(3.0 as f64, -4.0);
    close_f64(result.r, a);
    close_f64(result.z, b);
    close_f64(result.c, c);
    close_f64(result.s, sine);

    let rotation = ModifiedRotation {
        h11: 1.5,
        h12: -0.25,
        h21: 0.75,
        h22: 2.0,
    };
    let params = [-1.0, rotation.h11, rotation.h21, rotation.h12, rotation.h22];
    let (mut rx, mut ry, mut ex, mut ey) = (x, y, x, y);
    rotation.apply(&mut rx, &mut ry).unwrap();
    unsafe { cblas_drotm(n, ex.as_mut_ptr(), 1, ey.as_mut_ptr(), 1, params.as_ptr()) };
    for (a, e) in rx.iter().zip(ex) {
        close_f64(*a, e);
    }
    for (a, e) in ry.iter().zip(ey) {
        close_f64(*a, e);
    }

    let (mut reference_d1, mut reference_d2, mut reference_x1) = (2.0, 3.0, 4.0);
    let mut p = [0.0; 5];
    unsafe {
        cblas_drotmg(
            &mut reference_d1,
            &mut reference_d2,
            &mut reference_x1,
            5.0,
            p.as_mut_ptr(),
        )
    };
    let generated = rotation::modified_givens(2.0 as f64, 3.0, 4.0, 5.0);
    close_f64(generated.d1, reference_d1);
    close_f64(generated.d2, reference_d2);
    close_f64(generated.x1, reference_x1);
    let expanded = expand_rotm_f64(&p);
    close_f64(generated.rotation.h11, expanded.h11);
    close_f64(generated.rotation.h12, expanded.h12);
    close_f64(generated.rotation.h21, expanded.h21);
    close_f64(generated.rotation.h22, expanded.h22);

    let xf = [1.0_f32, -2.0, 3.5, 0.25];
    let yf = [4.0_f32, -1.0, 2.0, 5.0];
    close_f64(xf.dot_precise(&yf).unwrap(), unsafe {
        cblas_dsdot(n, xf.as_ptr(), 1, yf.as_ptr(), 1)
    });
}

#[test]
fn negative_strides_follow_reference_blas_logical_order() {
    let x = [1.0_f64, -20.0, 2.0, -20.0, 3.0];
    let mut actual = [4.0_f64, -30.0, 5.0, -30.0, 6.0];
    let mut expected = actual;
    let xv = Strided::new(&x, 4, -2, 3).unwrap();
    let mut yv = StridedMut::new(&mut actual, 4, -2, 3).unwrap();
    yv.add_scaled(0.5, &xv).unwrap();
    unsafe { cblas_daxpy(3, 0.5, x.as_ptr(), -2, expected.as_mut_ptr(), -2) };
    for (a, e) in actual.iter().zip(expected) {
        close_f64(*a, e);
    }
    assert_eq!(
        xv.dot(&Strided::new(&expected, 4, -2, 3).unwrap()).unwrap(),
        unsafe { cblas_ddot(3, x.as_ptr(), -2, expected.as_ptr(), -2) }
    );
}

#[test]
fn all_complex_single_level1_routines_match_reference() {
    let x = [Complex32::new(1.0, 2.0), Complex32::new(-1.0, 1.0)];
    let y = [Complex32::new(3.0, 1.0), Complex32::new(2.0, -1.0)];
    let n = x.len() as i32;
    let (mut dotu, mut dotc) = (Complex32::default(), Complex32::default());
    unsafe {
        cblas_cdotu_sub(
            n,
            x.as_ptr().cast(),
            1,
            y.as_ptr().cast(),
            1,
            (&mut dotu as *mut Complex32).cast(),
        );
        cblas_cdotc_sub(
            n,
            x.as_ptr().cast(),
            1,
            y.as_ptr().cast(),
            1,
            (&mut dotc as *mut Complex32).cast(),
        );
    }
    close_c32(x.dot_unconjugated(&y).unwrap(), dotu);
    close_c32(x.dot(&y).unwrap(), dotc);
    close_f32(x.abs_sum(), unsafe {
        cblas_scasum(n, x.as_ptr().cast(), 1)
    });
    close_f32(x.norm(), unsafe { cblas_scnrm2(n, x.as_ptr().cast(), 1) });
    assert_eq!(
        x.max_abs_index(),
        Some(unsafe { cblas_icamax(n, x.as_ptr().cast(), 1) })
    );

    let mut axpy = y;
    let mut reference_axpy = y;
    let alpha = Complex32::new(0.5, -0.25);
    unsafe {
        cblas_caxpy(
            n,
            (&alpha as *const Complex32).cast(),
            x.as_ptr().cast(),
            1,
            reference_axpy.as_mut_ptr().cast(),
            1,
        )
    };
    axpy.add_scaled(alpha, &x).unwrap();
    for (a, e) in axpy.iter().zip(reference_axpy) {
        close_c32(*a, e);
    }

    let mut copied = [Complex32::default(); 2];
    unsafe {
        cblas_ccopy(n, x.as_ptr().cast(), 1, copied.as_mut_ptr().cast(), 1);
    }
    let mut rust_copy = [Complex32::default(); 2];
    rust_copy.copy_from_slice(&x);
    assert_eq!(copied, rust_copy);

    let mut scaled = x;
    let mut reference_scaled = x;
    let scale = Complex32::new(0.5, 0.25);
    unsafe {
        cblas_cscal(
            n,
            (&scale as *const Complex32).cast(),
            reference_scaled.as_mut_ptr().cast(),
            1,
        )
    };
    scaled.scale(scale);
    for (a, e) in scaled.iter().zip(reference_scaled) {
        close_c32(*a, e);
    }

    let mut real_scaled = x;
    let mut reference_real_scaled = x;
    unsafe { cblas_csscal(n, 2.0, reference_real_scaled.as_mut_ptr().cast(), 1) };
    real_scaled.scale_real(2.0);
    assert_eq!(real_scaled, reference_real_scaled);

    let mut sx = x;
    let mut sy = y;
    let mut ex = x;
    let mut ey = y;
    sx.swap_with(&mut sy).unwrap();
    unsafe { cblas_cswap(n, ex.as_mut_ptr().cast(), 1, ey.as_mut_ptr().cast(), 1) };
    assert_eq!(sx, ex);
    assert_eq!(sy, ey);

    let mut rx = x;
    let mut ry = y;
    let mut ex = x;
    let mut ey = y;
    rotation::rotate(0.8, 0.6, &mut rx, &mut ry).unwrap();
    unsafe {
        cblas_csrot(
            n,
            ex.as_mut_ptr().cast(),
            1,
            ey.as_mut_ptr().cast(),
            1,
            0.8,
            0.6,
        )
    };
    for (a, e) in rx.iter().zip(ex) {
        close_c32(*a, e);
    }
    for (a, e) in ry.iter().zip(ey) {
        close_c32(*a, e);
    }

    let a = Complex32::new(3.0, 4.0);
    let b = Complex32::new(-2.0, 1.0);
    let mut expected_r = a;
    let mut expected_b = b;
    let mut expected_c = 0.0;
    let mut expected_s = Complex32::default();
    unsafe {
        cblas_crotg(
            (&mut expected_r as *mut Complex32).cast(),
            (&mut expected_b as *mut Complex32).cast(),
            &mut expected_c,
            (&mut expected_s as *mut Complex32).cast(),
        )
    };
    let actual = rotation::givens(a, b);
    close_c32(actual.r, expected_r);
    close_f32(actual.c, expected_c);
    close_c32(actual.s, expected_s);
}

#[test]
fn all_complex_double_level1_routines_match_reference() {
    let x = [Complex64::new(1.0, 2.0), Complex64::new(-1.0, 1.0)];
    let y = [Complex64::new(3.0, 1.0), Complex64::new(2.0, -1.0)];
    let n = x.len() as i32;
    let (mut dotu, mut dotc) = (Complex64::default(), Complex64::default());
    unsafe {
        cblas_zdotu_sub(
            n,
            x.as_ptr().cast(),
            1,
            y.as_ptr().cast(),
            1,
            (&mut dotu as *mut Complex64).cast(),
        );
        cblas_zdotc_sub(
            n,
            x.as_ptr().cast(),
            1,
            y.as_ptr().cast(),
            1,
            (&mut dotc as *mut Complex64).cast(),
        );
    }
    close_c64(x.dot_unconjugated(&y).unwrap(), dotu);
    close_c64(x.dot(&y).unwrap(), dotc);
    close_f64(x.abs_sum(), unsafe {
        cblas_dzasum(n, x.as_ptr().cast(), 1)
    });
    close_f64(x.norm(), unsafe { cblas_dznrm2(n, x.as_ptr().cast(), 1) });
    assert_eq!(
        x.max_abs_index(),
        Some(unsafe { cblas_izamax(n, x.as_ptr().cast(), 1) })
    );

    let mut axpy = y;
    let mut reference_axpy = y;
    let alpha = Complex64::new(0.5, -0.25);
    unsafe {
        cblas_zaxpy(
            n,
            (&alpha as *const Complex64).cast(),
            x.as_ptr().cast(),
            1,
            reference_axpy.as_mut_ptr().cast(),
            1,
        )
    };
    axpy.add_scaled(alpha, &x).unwrap();
    for (a, e) in axpy.iter().zip(reference_axpy) {
        close_c64(*a, e);
    }

    let mut copied = [Complex64::default(); 2];
    unsafe {
        cblas_zcopy(n, x.as_ptr().cast(), 1, copied.as_mut_ptr().cast(), 1);
    }
    let mut rust_copy = [Complex64::default(); 2];
    rust_copy.copy_from_slice(&x);
    assert_eq!(copied, rust_copy);

    let mut scaled = x;
    let mut reference_scaled = x;
    let scale = Complex64::new(0.5, 0.25);
    unsafe {
        cblas_zscal(
            n,
            (&scale as *const Complex64).cast(),
            reference_scaled.as_mut_ptr().cast(),
            1,
        )
    };
    scaled.scale(scale);
    for (a, e) in scaled.iter().zip(reference_scaled) {
        close_c64(*a, e);
    }

    let mut real_scaled = x;
    let mut reference_real_scaled = x;
    unsafe { cblas_zdscal(n, 2.0, reference_real_scaled.as_mut_ptr().cast(), 1) };
    real_scaled.scale_real(2.0);
    assert_eq!(real_scaled, reference_real_scaled);

    let mut sx = x;
    let mut sy = y;
    let mut ex = x;
    let mut ey = y;
    sx.swap_with(&mut sy).unwrap();
    unsafe { cblas_zswap(n, ex.as_mut_ptr().cast(), 1, ey.as_mut_ptr().cast(), 1) };
    assert_eq!(sx, ex);
    assert_eq!(sy, ey);

    let mut rx = x;
    let mut ry = y;
    let mut ex = x;
    let mut ey = y;
    rotation::rotate(0.8, 0.6, &mut rx, &mut ry).unwrap();
    unsafe {
        cblas_zdrot(
            n,
            ex.as_mut_ptr().cast(),
            1,
            ey.as_mut_ptr().cast(),
            1,
            0.8,
            0.6,
        )
    };
    for (a, e) in rx.iter().zip(ex) {
        close_c64(*a, e);
    }
    for (a, e) in ry.iter().zip(ey) {
        close_c64(*a, e);
    }

    let a = Complex64::new(3.0, 4.0);
    let b = Complex64::new(-2.0, 1.0);
    let mut expected_r = a;
    let mut expected_b = b;
    let mut expected_c = 0.0;
    let mut expected_s = Complex64::default();
    unsafe {
        cblas_zrotg(
            (&mut expected_r as *mut Complex64).cast(),
            (&mut expected_b as *mut Complex64).cast(),
            &mut expected_c,
            (&mut expected_s as *mut Complex64).cast(),
        )
    };
    let actual = rotation::givens(a, b);
    close_c64(actual.r, expected_r);
    close_f64(actual.c, expected_c);
    close_c64(actual.s, expected_s);
}
