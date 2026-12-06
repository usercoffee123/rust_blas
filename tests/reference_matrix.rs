#![cfg(feature = "reference-blas")]

use blas_rust::{
    level2, level3, Complex64, Diagonal, MatrixMut, MatrixRef, Side, Transpose, Triangle,
};
use std::ffi::c_void;

const ROW_MAJOR: i32 = 101;
const OPS: [(Transpose, i32); 3] = [
    (Transpose::None, 111),
    (Transpose::Transpose, 112),
    (Transpose::ConjugateTranspose, 113),
];

extern "C" {
    fn cblas_dgemv(
        layout: i32,
        trans: i32,
        m: i32,
        n: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        x: *const f64,
        incx: i32,
        beta: f64,
        y: *mut f64,
        incy: i32,
    );
    fn cblas_dgemm(
        layout: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
    fn cblas_zgemv(
        layout: i32,
        trans: i32,
        m: i32,
        n: i32,
        alpha: *const c_void,
        a: *const c_void,
        lda: i32,
        x: *const c_void,
        incx: i32,
        beta: *const c_void,
        y: *mut c_void,
        incy: i32,
    );
    fn cblas_zgemm(
        layout: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const c_void,
        a: *const c_void,
        lda: i32,
        b: *const c_void,
        ldb: i32,
        beta: *const c_void,
        c: *mut c_void,
        ldc: i32,
    );
    fn cblas_dtrmv(
        layout: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        n: i32,
        a: *const f64,
        lda: i32,
        x: *mut f64,
        incx: i32,
    );
    fn cblas_dtrsv(
        layout: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        n: i32,
        a: *const f64,
        lda: i32,
        x: *mut f64,
        incx: i32,
    );
    fn cblas_dtrmm(
        layout: i32,
        side: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        m: i32,
        n: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *mut f64,
        ldb: i32,
    );
    fn cblas_dtrsm(
        layout: i32,
        side: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        m: i32,
        n: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *mut f64,
        ldb: i32,
    );
}

fn real(len: usize, offset: usize) -> Vec<f64> {
    (0..len)
        .map(|i| ((i * 7 + offset) % 19) as f64 / 7.0 - 1.0)
        .collect()
}
fn complex(len: usize, offset: usize) -> Vec<Complex64> {
    real(len, offset)
        .into_iter()
        .zip(real(len, offset + 5))
        .map(|(r, i)| Complex64::new(r, i))
        .collect()
}
fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() < 1e-11 * (1.0 + a.abs().max(b.abs())),
        "{a} != {b}"
    );
}
fn close_real(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).for_each(|(&a, &b)| close(a, b));
}
fn close_complex(a: &[Complex64], b: &[Complex64]) {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).for_each(|(a, b)| {
        close(a.re, b.re);
        close(a.im, b.im);
    });
}

#[test]
fn padded_gemv_matches_cblas_for_real_and_complex_transposes() {
    let (m, n, ld) = (3, 5, 7);
    let a = real(m * ld, 1);
    let za = complex(m * ld, 1);
    let alpha = Complex64::new(0.75, -0.25);
    let beta = Complex64::new(-0.3, 0.2);
    for (op, code) in OPS {
        let (nx, ny) = if op == Transpose::None {
            (n, m)
        } else {
            (m, n)
        };
        let x = real(nx, 3);
        let mut rust = real(ny, 4);
        let mut reference = rust.clone();
        level2::gemv(
            op,
            alpha.re,
            MatrixRef::with_stride(&a, m, n, ld).unwrap(),
            &x,
            beta.re,
            &mut rust,
        )
        .unwrap();
        unsafe {
            cblas_dgemv(
                ROW_MAJOR,
                code,
                m as i32,
                n as i32,
                alpha.re,
                a.as_ptr(),
                ld as i32,
                x.as_ptr(),
                1,
                beta.re,
                reference.as_mut_ptr(),
                1,
            );
        }
        close_real(&rust, &reference);

        let zx = complex(nx, 3);
        let mut rust = complex(ny, 4);
        let mut reference = rust.clone();
        level2::gemv(
            op,
            alpha,
            MatrixRef::with_stride(&za, m, n, ld).unwrap(),
            &zx,
            beta,
            &mut rust,
        )
        .unwrap();
        unsafe {
            cblas_zgemv(
                ROW_MAJOR,
                code,
                m as i32,
                n as i32,
                (&alpha as *const Complex64).cast(),
                za.as_ptr().cast(),
                ld as i32,
                zx.as_ptr().cast(),
                1,
                (&beta as *const Complex64).cast(),
                reference.as_mut_ptr().cast(),
                1,
            );
        }
        close_complex(&rust, &reference);
    }
}

#[test]
fn padded_gemm_matches_cblas_for_every_pair_of_transposes() {
    let (m, n, k, ldc) = (3, 5, 4, 8);
    let alpha = Complex64::new(0.75, -0.25);
    let beta = Complex64::new(-0.3, 0.2);
    for (op_a, ta) in OPS {
        let (ar, ac) = if op_a == Transpose::None {
            (m, k)
        } else {
            (k, m)
        };
        let lda = ac + 2;
        for (op_b, tb) in OPS {
            let (br, bc) = if op_b == Transpose::None {
                (k, n)
            } else {
                (n, k)
            };
            let ldb = bc + 3;
            let a = real(ar * lda, 1);
            let b = real(br * ldb, 2);
            let mut rust = real(m * ldc, 3);
            let mut reference = rust.clone();
            level3::gemm(
                alpha.re,
                MatrixRef::with_stride(&a, ar, ac, lda).unwrap(),
                op_a,
                MatrixRef::with_stride(&b, br, bc, ldb).unwrap(),
                op_b,
                beta.re,
                MatrixMut::with_stride(&mut rust, m, n, ldc).unwrap(),
            )
            .unwrap();
            unsafe {
                cblas_dgemm(
                    ROW_MAJOR,
                    ta,
                    tb,
                    m as i32,
                    n as i32,
                    k as i32,
                    alpha.re,
                    a.as_ptr(),
                    lda as i32,
                    b.as_ptr(),
                    ldb as i32,
                    beta.re,
                    reference.as_mut_ptr(),
                    ldc as i32,
                );
            }
            close_real(&rust, &reference);

            let a = complex(ar * lda, 1);
            let b = complex(br * ldb, 2);
            let mut rust = complex(m * ldc, 3);
            let mut reference = rust.clone();
            level3::gemm(
                alpha,
                MatrixRef::with_stride(&a, ar, ac, lda).unwrap(),
                op_a,
                MatrixRef::with_stride(&b, br, bc, ldb).unwrap(),
                op_b,
                beta,
                MatrixMut::with_stride(&mut rust, m, n, ldc).unwrap(),
            )
            .unwrap();
            unsafe {
                cblas_zgemm(
                    ROW_MAJOR,
                    ta,
                    tb,
                    m as i32,
                    n as i32,
                    k as i32,
                    (&alpha as *const Complex64).cast(),
                    a.as_ptr().cast(),
                    lda as i32,
                    b.as_ptr().cast(),
                    ldb as i32,
                    (&beta as *const Complex64).cast(),
                    reference.as_mut_ptr().cast(),
                    ldc as i32,
                );
            }
            close_complex(&rust, &reference);
        }
    }
}

#[test]
fn triangular_products_and_solves_match_cblas() {
    let uplo = [(Triangle::Upper, 121), (Triangle::Lower, 122)];
    let diags = [(Diagonal::NonUnit, 131), (Diagonal::Unit, 132)];
    let sides = [(Side::Left, 141), (Side::Right, 142)];
    let (m, n, ldb) = (3, 5, 7);
    for (op, trans) in OPS {
        for (tri, u) in uplo {
            for (diag, d) in diags {
                for (side, s) in sides {
                    let an = if side == Side::Left { m } else { n };
                    let lda = an + 2;
                    let mut a = real(an * lda, 2);
                    for i in 0..an {
                        a[i * lda + i] = 3.0 + i as f64;
                    }
                    let view = MatrixRef::with_stride(&a, an, an, lda).unwrap();

                    let mut rust = real(an, 6);
                    let mut reference = rust.clone();
                    level2::trmv(tri, op, diag, view, &mut rust).unwrap();
                    unsafe {
                        cblas_dtrmv(
                            ROW_MAJOR,
                            u,
                            trans,
                            d,
                            an as i32,
                            a.as_ptr(),
                            lda as i32,
                            reference.as_mut_ptr(),
                            1,
                        );
                    }
                    close_real(&rust, &reference);
                    level2::trsv(tri, op, diag, view, &mut rust).unwrap();
                    unsafe {
                        cblas_dtrsv(
                            ROW_MAJOR,
                            u,
                            trans,
                            d,
                            an as i32,
                            a.as_ptr(),
                            lda as i32,
                            reference.as_mut_ptr(),
                            1,
                        );
                    }
                    close_real(&rust, &reference);

                    let mut rust = real(m * ldb, 5);
                    let mut reference = rust.clone();
                    level3::trmm(
                        0.75,
                        view,
                        op,
                        side,
                        tri,
                        diag,
                        MatrixMut::with_stride(&mut rust, m, n, ldb).unwrap(),
                    )
                    .unwrap();
                    unsafe {
                        cblas_dtrmm(
                            ROW_MAJOR,
                            s,
                            u,
                            trans,
                            d,
                            m as i32,
                            n as i32,
                            0.75,
                            a.as_ptr(),
                            lda as i32,
                            reference.as_mut_ptr(),
                            ldb as i32,
                        );
                    }
                    close_real(&rust, &reference);
                    level3::trsm(
                        -0.25,
                        view,
                        op,
                        side,
                        tri,
                        diag,
                        MatrixMut::with_stride(&mut rust, m, n, ldb).unwrap(),
                    )
                    .unwrap();
                    unsafe {
                        cblas_dtrsm(
                            ROW_MAJOR,
                            s,
                            u,
                            trans,
                            d,
                            m as i32,
                            n as i32,
                            -0.25,
                            a.as_ptr(),
                            lda as i32,
                            reference.as_mut_ptr(),
                            ldb as i32,
                        );
                    }
                    close_real(&rust, &reference);
                }
            }
        }
    }
}

#[test]
fn strided_gemv_matches_cblas_for_negative_increments() {
    use blas_rust::{Strided, StridedMut};
    let a = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    for (op, code) in OPS {
        let (nx, ny) = if op == Transpose::None {
            (3, 2)
        } else {
            (2, 3)
        };
        let x = [1.0, 90.0, -2.0, 90.0, 3.0];
        let mut rust = [4.0, 90.0, 5.0, 90.0, 6.0];
        let mut reference = rust;
        level2::gemv_strided(
            op,
            0.75,
            MatrixRef::new(&a, 2, 3).unwrap(),
            Strided::new(&x, 2 * (nx - 1), -2, nx).unwrap(),
            -0.25,
            StridedMut::new(&mut rust, 2 * (ny - 1), -2, ny).unwrap(),
        )
        .unwrap();
        unsafe {
            cblas_dgemv(
                ROW_MAJOR,
                code,
                2,
                3,
                0.75,
                a.as_ptr(),
                3,
                x.as_ptr(),
                -2,
                -0.25,
                reference.as_mut_ptr(),
                -2,
            );
        }
        close_real(&rust, &reference);
    }
}
