use blas_rust::level2::*;
use blas_rust::{Complex64, Diagonal, MatrixError, MatrixMut, MatrixRef, Transpose, Triangle};

const N: Transpose = Transpose::None;
const T: Transpose = Transpose::Transpose;
const H: Transpose = Transpose::ConjugateTranspose;
const U: Triangle = Triangle::Upper;
const L: Triangle = Triangle::Lower;
const D: Diagonal = Diagonal::NonUnit;

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn close(xs: &[f64], ys: &[f64]) {
    assert_eq!(xs.len(), ys.len());
    for (x, y) in xs.iter().zip(ys) {
        assert!(
            (x - y).abs() <= 1e-13 * (1.0 + x.abs().max(y.abs())),
            "{x} != {y}"
        );
    }
}

#[test]
fn rectangular_gemv_supports_transpose_scale_and_padded_rows() {
    let a = MatrixRef::with_stride(&[1.0_f64, 2.0, 3.0, f64::NAN, 4.0, 5.0, 6.0], 2, 3, 4).unwrap();
    assert_eq!(a.mul_vec(&[1.0, -1.0, 2.0]).unwrap(), [5.0, 11.0]);
    let mut y = [f64::NAN; 2];
    a.mul_vec_into(&[1.0, -1.0, 2.0], &mut y).unwrap();
    assert_eq!(y, [5.0, 11.0]);
    let mut y = [2.0, 4.0, 6.0];
    gemv(T, 2.0, a, &[3.0, -2.0], 0.5, &mut y).unwrap();
    assert_eq!(y, [-9.0, -6.0, -3.0]);
    assert!(matches!(
        gemv(N, 1.0, a, &[0.0], 0.0, &mut y),
        Err(MatrixError::LengthMismatch)
    ));
    assert_eq!(y, [-9.0, -6.0, -3.0]);
}

#[test]
fn gemv_complex_conjugates_only_for_adjoint() {
    let data = [c(1., 2.), c(3., -1.)];
    let a = MatrixRef::new(&data, 1, 2).unwrap();
    let mut y = [c(f64::NAN, f64::NAN); 2];
    gemv(H, c(1., 0.), a, &[c(2., 1.)], c(0., 0.), &mut y).unwrap();
    assert_eq!(y, [c(4., -3.), c(5., 5.)]);
    gemv(T, c(1., 0.), a, &[c(2., 1.)], c(0., 0.), &mut y).unwrap();
    assert_eq!(y, [c(0., 5.), c(7., 1.)]);
}

#[test]
fn transposed_complex_gemv_handles_partial_tiles_and_padded_rows() {
    let (m, n, stride) = (9, 35, 39);
    let nan = c(f64::NAN, f64::NAN);
    let mut storage = vec![nan; m * stride];
    for (i, row) in storage.chunks_exact_mut(stride).enumerate() {
        for (j, value) in row[..n].iter_mut().enumerate() {
            *value = c(i as f64 / 8., (j % 13) as f64 / 16.);
        }
    }
    let a = MatrixRef::with_stride(&storage, m, n, stride).unwrap();
    let x: Vec<_> = (0..m).map(|i| c(i as f64 / 4., -0.25)).collect();
    let alpha = c(0.75, -0.25);
    for trans in [T, H] {
        let mut expected = vec![c(0., 0.); n];
        for (i, &xi) in x.iter().enumerate() {
            for (out, &value) in expected.iter_mut().zip(a.row(i)) {
                let value = if trans == H { value.conj() } else { value };
                *out = *out + value * (alpha * xi);
            }
        }
        let mut actual = vec![nan; n];
        gemv(trans, alpha, a, &x, c(0., 0.), &mut actual).unwrap();
        assert_eq!(actual, expected);
    }
}

#[test]
fn zero_coefficients_skip_unneeded_values() {
    let a = MatrixRef::new(&[f64::NAN], 1, 1).unwrap();
    let mut y = [f64::NAN];
    gemv(N, 0.0, a, &[f64::NAN], 0.0, &mut y).unwrap();
    assert_eq!(y, [0.0]);
    let a = MatrixRef::new(&[] as &[f64], 1, 0).unwrap();
    y[0] = 4.0;
    gemv(N, 3.0, a, &[], 2.0, &mut y).unwrap();
    assert_eq!(y, [4.0]); // BLAS quick return.
    a.mul_vec_into(&[], &mut y).unwrap();
    assert_eq!(y, [0.0]); // Plain matrix-vector product.
}

#[test]
fn gbmv_matches_dense_in_both_orientations() {
    let q = f64::NAN;
    let band = [q, 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.];
    let a = [1., 2., 3., 0., 0., 4., 5., 6., 7., 0., 0., 8., 9., 10., 11.];
    let band = MatrixRef::new(&band, 3, 4).unwrap();
    let full = MatrixRef::new(&a, 3, 5).unwrap();
    for trans in [N, T] {
        let x = [1., -2., 4., 3., -1.];
        let mut actual = [2.; 5];
        let mut expected = actual;
        let (x, size) = if trans == N {
            (&x[..], 3)
        } else {
            (&x[..3], 5)
        };
        gbmv(trans, 0.5, band, 5, 1, 2, x, 0.25, &mut actual[..size]).unwrap();
        gemv(trans, 0.5, full, x, 0.25, &mut expected[..size]).unwrap();
        close(&actual, &expected);
    }
}

#[test]
fn gbmv_respects_padding_and_handles_rows_outside_the_band() {
    let q = f64::NAN;
    let stored = [q, 2., 3., q, 4., 5., q, q, 6., q, q, q, q, q, q, q, q, q, q];
    let band = MatrixRef::with_stride(&stored, 5, 3, 4).unwrap();

    let mut direct = [2.; 5];
    gbmv(N, 2., band, 2, 1, 1, &[3., -2.], -0.5, &mut direct).unwrap();
    assert_eq!(direct, [-1., 3., -25., -1., -1.]);

    let mut transpose = [4.; 2];
    gbmv(
        T,
        2.,
        band,
        2,
        1,
        1,
        &[3., -2., 1., q, q],
        -0.5,
        &mut transpose,
    )
    .unwrap();
    assert_eq!(transpose, [-6., 8.]);
}

#[test]
fn tridiagonal_gbmv_respects_the_end_rows_and_padding() {
    let q = f64::NAN;
    let stored = [q, 2., 3., q, 4., 5., 6., q, 7., 8., 9., q, 10., 11., q, q];
    let band = MatrixRef::with_stride(&stored, 4, 3, 4).unwrap();
    let dense = [
        2., 3., 0., 0., 4., 5., 6., 0., 0., 7., 8., 9., 0., 0., 10., 11.,
    ];
    let dense = MatrixRef::new(&dense, 4, 4).unwrap();
    let x = [1., -2., 3., 4.];
    let mut actual = [2.; 4];
    let mut expected = actual;
    gbmv(N, 0.5, band, 4, 1, 1, &x, -0.25, &mut actual).unwrap();
    gemv(N, 0.5, dense, &x, -0.25, &mut expected).unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn symmetric_and_hermitian_formats_match_expected_products() {
    let nan = f64::NAN;
    let x = [1.0, -2.0, 3.0];
    let upper = [2., 1., 0., nan, 3., 4., nan, nan, 5.];
    let lower = [2., nan, nan, 1., 3., nan, 0., 4., 5.];
    let expected = [0., 7., 7.];
    for (triangle, dense, band, packed) in [
        (
            U,
            upper,
            [2., 1., 3., 4., 5., nan],
            [2., 1., 0., 3., 4., 5.],
        ),
        (
            L,
            lower,
            [nan, 2., 1., 3., 4., 5.],
            [2., 1., 3., 0., 4., 5.],
        ),
    ] {
        let mut y = [nan; 3];
        symv(
            triangle,
            1.0,
            MatrixRef::new(&dense, 3, 3).unwrap(),
            &x,
            0.0,
            &mut y,
        )
        .unwrap();
        assert_eq!(y, expected);
        sbmv(
            triangle,
            1.0,
            MatrixRef::new(&band, 3, 2).unwrap(),
            1,
            &x,
            0.0,
            &mut y,
        )
        .unwrap();
        assert_eq!(y, expected);
        spmv(triangle, 1.0, &packed, 3, &x, 0.0, &mut y).unwrap();
        assert_eq!(y, expected);
    }
    let dense = [c(2., nan), c(3., 2.), c(nan, nan), c(4., nan)];
    let packed = [dense[0], dense[1], dense[3]];
    let band = [dense[0], dense[1], dense[3], dense[2]];
    let x = [c(1., 0.), c(0., 1.)];
    let expected = [c(0., 3.), c(3., 2.)];
    let mut y = [c(nan, nan); 2];
    hemv(
        U,
        c(1., 0.),
        MatrixRef::new(&dense, 2, 2).unwrap(),
        &x,
        c(0., 0.),
        &mut y,
    )
    .unwrap();
    assert_eq!(y, expected);
    hbmv(
        U,
        c(1., 0.),
        MatrixRef::new(&band, 2, 2).unwrap(),
        1,
        &x,
        c(0., 0.),
        &mut y,
    )
    .unwrap();
    assert_eq!(y, expected);
    hpmv(U, c(1., 0.), &packed, 2, &x, c(0., 0.), &mut y).unwrap();
    assert_eq!(y, expected);
}

#[test]
fn triangular_formats_multiply_and_solve_in_place() {
    let nan = f64::NAN;
    for (triangle, dense, band, packed) in [
        (
            U,
            [2., 3., 0., nan, 4., 1., nan, nan, 5.],
            [2., 3., 4., 1., 5., nan],
            [2., 3., 0., 4., 1., 5.],
        ),
        (
            L,
            [2., nan, nan, 3., 4., nan, 0., 1., 5.],
            [nan, 2., 3., 4., 1., 5.],
            [2., 3., 4., 0., 1., 5.],
        ),
    ] {
        for trans in [N, T, H] {
            let full = MatrixRef::new(&dense, 3, 3).unwrap();
            let bands = MatrixRef::new(&band, 3, 2).unwrap();
            let original = [1., -2., 3.];
            let mut u = original;
            let mut v = original;
            let mut w = original;
            trmv(triangle, trans, D, full, &mut u).unwrap();
            tbmv(triangle, trans, D, bands, 1, &mut v).unwrap();
            tpmv(triangle, trans, D, &packed, 3, &mut w).unwrap();
            if (triangle == U) == (trans == N) {
                assert_eq!(u, [-4., -5., 15.]);
            } else {
                assert_eq!(u, [2., -5., 13.]);
            }
            assert_eq!(u, v);
            assert_eq!(u, w);
            trsv(triangle, trans, D, full, &mut u).unwrap();
            tbsv(triangle, trans, D, bands, 1, &mut v).unwrap();
            tpsv(triangle, trans, D, &packed, 3, &mut w).unwrap();
            assert_eq!(u, original);
            assert_eq!(v, original);
            assert_eq!(w, original);
        }
    }

    let data = [c(nan, nan), c(2., 3.), c(nan, nan), c(nan, nan)];
    let a = MatrixRef::new(&data, 2, 2).unwrap();
    let mut x = [c(1., 0.), c(3., 0.)];
    trmv(U, H, Diagonal::Unit, a, &mut x).unwrap();
    assert_eq!(x, [c(1., 0.), c(5., -3.)]);
    trsv(U, H, Diagonal::Unit, a, &mut x).unwrap();
    assert_eq!(x, [c(1., 0.), c(3., 0.)]);
}

#[test]
fn transposed_dense_triangular_tiles_match_packed_storage() {
    let (n, stride) = (67, 70);
    let original: Vec<_> = (0..n).map(|i| c((i % 11) as f64 - 5., 0.5)).collect();
    for triangle in [U, L] {
        for diag in [D, Diagonal::Unit] {
            let nan = c(f64::NAN, f64::NAN);
            let mut dense = vec![nan; n * stride];
            let mut packed = Vec::new();
            for (i, row) in dense.chunks_exact_mut(stride).enumerate() {
                let columns = if triangle == U { i..n } else { 0..i + 1 };
                for j in columns {
                    let value = if i == j {
                        if diag == D {
                            c(2., -0.5)
                        } else {
                            nan
                        }
                    } else {
                        c(((i + j) % 5) as f64 / 512., -1. / 256.)
                    };
                    row[j] = value;
                    packed.push(value);
                }
            }
            let a = MatrixRef::with_stride(&dense, n, n, stride).unwrap();
            for trans in [T, H] {
                let mut actual = original.clone();
                let mut expected = original.clone();
                trmv(triangle, trans, diag, a, &mut actual).unwrap();
                tpmv(triangle, trans, diag, &packed, n, &mut expected).unwrap();
                for (u, v) in actual.iter().zip(&expected) {
                    close(&[u.re, u.im], &[v.re, v.im]);
                }
                trsv(triangle, trans, diag, a, &mut actual).unwrap();
                tpsv(triangle, trans, diag, &packed, n, &mut expected).unwrap();
                for result in [&actual, &expected] {
                    for (u, v) in result.iter().zip(&original) {
                        close(&[u.re, u.im], &[v.re, v.im]);
                    }
                }
            }
        }
    }
}

#[test]
fn blocked_dense_triangular_solve_handles_partial_blocks_and_padding() {
    let (n, stride) = (523, 527);
    let original: Vec<_> = (0..n).map(|i| (i % 11) as f64 - 5.).collect();
    let mut storage = vec![f64::NAN; (n - 1) * stride + n];
    for triangle in [U, L] {
        for diag in [D, Diagonal::Unit] {
            storage.fill(f64::NAN);
            for i in 0..n {
                let columns = if triangle == U { i..n } else { 0..i + 1 };
                for j in columns {
                    storage[i * stride + j] = if i == j {
                        if diag == D {
                            2.
                        } else {
                            f64::NAN
                        }
                    } else {
                        ((i + j) % 7) as f64 / 8192. - 3. / 8192.
                    };
                }
            }
            let a = MatrixRef::with_stride(&storage, n, n, stride).unwrap();
            let mut actual = original.clone();
            trmv(triangle, N, diag, a, &mut actual).unwrap();
            trsv(triangle, N, diag, a, &mut actual).unwrap();
            close(&actual, &original);
        }
    }
}

#[test]
fn rank_updates_change_only_selected_outputs() {
    let x = [2., -1.];
    let y = [1., 3., -2.];
    let mut a = [1., 1., 1., 91., 1., 1., 1.];
    ger(
        0.5,
        &x,
        &y,
        MatrixMut::with_stride(&mut a, 2, 3, 4).unwrap(),
    )
    .unwrap();
    assert_eq!(a, [2., 4., -1., 91., 0.5, -0.5, 2.]);

    let mut a = [c(0., 0.)];
    let x = [c(1., 2.)];
    let y = [c(3., 4.)];
    geru(c(1., 0.), &x, &y, MatrixMut::new(&mut a, 1, 1).unwrap()).unwrap();
    assert_eq!(a, [c(-5., 10.)]);
    gerc(c(1., 0.), &x, &y, MatrixMut::new(&mut a, 1, 1).unwrap()).unwrap();
    assert_eq!(a, [c(6., 12.)]);

    let (x, y) = ([1.0, 2.0], [3.0, 4.0]);
    let mut a = [1., 2., 99., 3.];
    let mut p = [1., 2., 3.];
    syr(U, 2.0, &x, MatrixMut::new(&mut a, 2, 2).unwrap()).unwrap();
    spr(U, 2.0, &x, &mut p, 2).unwrap();
    assert_eq!(a, [3., 6., 99., 11.]);
    assert_eq!(p, [3., 6., 11.]);
    syr2(U, 0.5, &x, &y, MatrixMut::new(&mut a, 2, 2).unwrap()).unwrap();
    spr2(U, 0.5, &x, &y, &mut p, 2).unwrap();
    assert_eq!(a, [6., 11., 99., 19.]);
    assert_eq!(p, [6., 11., 19.]);

    let (x, y) = ([c(1., 1.), c(2., -1.)], [c(0., 1.), c(-1., 2.)]);
    let mut a = [c(1., 99.), c(99., 99.), c(0., 0.), c(2., f64::NAN)];
    let mut p = [a[0], a[2], a[3]];
    her(L, 2.0, &x, MatrixMut::new(&mut a, 2, 2).unwrap()).unwrap();
    hpr(L, 2.0, &x, &mut p, 2).unwrap();
    assert_eq!(a, [c(5., 0.), c(99., 99.), c(2., -6.), c(12., 0.)]);
    assert_eq!(p, [a[0], a[2], a[3]]);
    her2(L, c(1., 2.), &x, &y, MatrixMut::new(&mut a, 2, 2).unwrap()).unwrap();
    hpr2(L, c(1., 2.), &x, &y, &mut p, 2).unwrap();
    assert_eq!(a, [c(11., 0.), c(99., 99.), c(12., -9.), c(16., 0.)]);
    assert_eq!(p, [a[0], a[2], a[3]]);
}

#[test]
fn bad_storage_and_singular_solves_do_not_write() {
    let mut x = [3., 4.];
    let a = MatrixRef::new(&[1., 1., 0., 0.], 2, 2).unwrap();
    assert!(matches!(
        trsv(U, N, D, a, &mut x),
        Err(MatrixError::Singular { index: 1 })
    ));
    assert!(matches!(
        tpsv(U, N, D, &[1., 1.], 2, &mut x),
        Err(MatrixError::InvalidLayout)
    ));
    assert!(matches!(
        tpsv(U, N, D, &[], usize::MAX, &mut x),
        Err(MatrixError::SizeOverflow)
    ));
    assert_eq!(x, [3., 4.]);
}

#[test]
fn strided_gemv_respects_reverse_orders_and_gaps() {
    use blas_rust::{Strided, StridedMut};
    let a = MatrixRef::new(&[1., 2., 3., 4., 5., 6.], 2, 3).unwrap();
    let x = [2., 99., -1., 99., 1.];
    let mut y = [f64::NAN, 99., f64::NAN];
    gemv_strided(
        N,
        1.,
        a,
        Strided::new(&x, 4, -2, 3).unwrap(),
        0.,
        StridedMut::new(&mut y, 2, -2, 2).unwrap(),
    )
    .unwrap();
    assert_eq!(y, [11., 99., 5.]);
    let mut z = [1., 99., 2., 99., 3.];
    gemv_strided(
        T,
        0.5,
        a,
        Strided::new(&y, 2, -2, 2).unwrap(),
        1.,
        StridedMut::new(&mut z, 0, 2, 3).unwrap(),
    )
    .unwrap();
    assert_eq!(z, [25.5, 99., 34.5, 99., 43.5]);
}

#[test]
fn allocating_matvec_reports_capacity_overflow() {
    let a = MatrixRef::<f64>::new(&[], usize::MAX, 0).unwrap();
    assert!(matches!(a.mul_vec(&[]), Err(MatrixError::SizeOverflow)));
}

#[cfg(feature = "reference-blas")]
#[test]
fn compact_row_major_layouts_match_reference_cblas() {
    use std::ffi::c_int;

    const ROW_MAJOR: c_int = 101;
    const NO_TRANS: c_int = 111;
    const TRANS: c_int = 112;
    const UPPER: c_int = 121;
    const LOWER: c_int = 122;

    extern "C" {
        fn cblas_dgbmv(
            layout: c_int,
            trans: c_int,
            m: c_int,
            n: c_int,
            kl: c_int,
            ku: c_int,
            alpha: f64,
            a: *const f64,
            lda: c_int,
            x: *const f64,
            inc_x: c_int,
            beta: f64,
            y: *mut f64,
            inc_y: c_int,
        );
        fn cblas_dspmv(
            layout: c_int,
            triangle: c_int,
            n: c_int,
            alpha: f64,
            a: *const f64,
            x: *const f64,
            inc_x: c_int,
            beta: f64,
            y: *mut f64,
            inc_y: c_int,
        );
        fn cblas_zhpmv(
            layout: c_int,
            triangle: c_int,
            n: c_int,
            alpha: *const Complex64,
            a: *const Complex64,
            x: *const Complex64,
            inc_x: c_int,
            beta: *const Complex64,
            y: *mut Complex64,
            inc_y: c_int,
        );
    }

    let storage = [0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.];
    let a = MatrixRef::new(&storage, 3, 4).unwrap();
    for (trans, mode) in [(N, NO_TRANS), (T, TRANS)] {
        let x = [1., -2., 4., 3., -1.];
        let (x, n) = if trans == N {
            (&x[..], 3)
        } else {
            (&x[..3], 5)
        };
        let mut y1 = [1.; 5];
        let mut y2 = y1;
        gbmv(trans, 0.75, a, 5, 1, 2, x, -0.25, &mut y1[..n]).unwrap();
        // All arrays meet the documented CBLAS row-major dimensions above.
        unsafe {
            cblas_dgbmv(
                ROW_MAJOR,
                mode,
                3,
                5,
                1,
                2,
                0.75,
                storage.as_ptr(),
                4,
                x.as_ptr(),
                1,
                -0.25,
                y2.as_mut_ptr(),
                1,
            );
        }
        close(&y1, &y2);
    }

    for (triangle, mode, a) in [
        (U, UPPER, [2., 1., 0., 3., 4., 5.]),
        (L, LOWER, [2., 1., 3., 0., 4., 5.]),
    ] {
        let x = [1., -2., 4.];
        let mut y1 = [1.; 3];
        let mut y2 = y1;
        spmv(triangle, 0.75, &a, 3, &x, -0.25, &mut y1).unwrap();
        // Six packed entries represent a 3x3 triangular half.
        unsafe {
            cblas_dspmv(
                ROW_MAJOR,
                mode,
                3,
                0.75,
                a.as_ptr(),
                x.as_ptr(),
                1,
                -0.25,
                y2.as_mut_ptr(),
                1,
            );
        }
        close(&y1, &y2);
    }

    for (triangle, mode, a) in [
        (U, UPPER, [c(2., 99.), c(1., 2.), c(3., 99.)]),
        (L, LOWER, [c(2., 99.), c(1., -2.), c(3., 99.)]),
    ] {
        let x = [c(1., 1.), c(3., 2.)];
        let mut y1 = [c(1., -1.); 2];
        let mut y2 = y1;
        let (alpha, beta) = (c(0.75, -0.25), c(-0.25, 0.5));
        hpmv(triangle, alpha, &a, 2, &x, beta, &mut y1).unwrap();
        // Three packed entries represent a 2x2 triangular half.
        unsafe {
            cblas_zhpmv(
                ROW_MAJOR,
                mode,
                2,
                &alpha,
                a.as_ptr(),
                x.as_ptr(),
                1,
                &beta,
                y2.as_mut_ptr(),
                1,
            );
        }
        for (a, b) in y1.iter().zip(y2) {
            close(&[a.re, a.im], &[b.re, b.im]);
        }
    }
}

#[test]
fn dense_gemv_handles_batched_rows_and_vector_tails() {
    let (rows, cols, stride) = (9, 259, 262);
    let data: Vec<f64> = (0..rows * stride).map(|i| (i % 13) as f64 - 6.0).collect();
    let x: Vec<f64> = (0..cols).map(|i| (i % 7) as f64 - 3.0).collect();
    let a = MatrixRef::with_stride(&data, rows, cols, stride).unwrap();
    let mut y = [3.0; 9];
    gemv(N, 2.0, a, &x, -0.5, &mut y).unwrap();
    for (i, got) in y.into_iter().enumerate() {
        let dot: f64 = a.row(i).iter().zip(&x).map(|(a, x)| a * x).sum();
        assert_eq!(got, 2.0 * dot - 1.5);
    }
}

#[test]
fn transposed_f64_tiles_match_row_order_with_padded_rows_and_tails() {
    for (m, n, stride) in [(11, 67, 72), (517, 259, 264)] {
        check_transposed_f64_tiles(m, n, stride);
    }
}

fn check_transposed_f64_tiles(m: usize, n: usize, stride: usize) {
    let mut storage = vec![f64::NAN; m * stride];
    for i in 0..m {
        for j in 0..n {
            storage[i * stride + j] = ((i * 11 + j * 7) % 19) as f64 / 17. - 0.5;
        }
    }
    let a = MatrixRef::with_stride(&storage, m, n, stride).unwrap();
    let x: Vec<_> = (0..m).map(|i| i as f64 / 19. - 0.3).collect();
    for op in [Transpose::Transpose, Transpose::ConjugateTranspose] {
        for beta in [0., -0.3, 1.] {
            let initial = if beta == 0. { f64::NAN } else { 0.37 };
            let mut y = vec![initial; n];
            let mut expected = vec![if beta == 0. { 0. } else { beta * initial }; n];
            let alpha = 0.83;
            for (i, &xi) in x.iter().enumerate() {
                let ax = alpha * xi;
                for (yi, &aij) in expected.iter_mut().zip(a.row(i)) {
                    *yi += aij * ax;
                }
            }
            gemv(op, alpha, a, &x, beta, &mut y).unwrap();
            assert_eq!(y, expected);
        }
    }
}

#[test]
fn dense_f32_gemv_handles_padded_rows_and_tails() {
    let (m, n, stride) = (9, 259, 262);
    let mut data = vec![f32::NAN; m * stride];
    for i in 0..m {
        for j in 0..n {
            data[i * stride + j] = ((13 * i + 7 * j) % 31) as f32 - 15.;
        }
    }
    let a = MatrixRef::with_stride(&data, m, n, stride).unwrap();
    let x: Vec<_> = (0..n).map(|i| (i % 7) as f32 - 3.).collect();
    let mut y = [3.; 9];
    gemv(N, 2., a, &x, -0.5, &mut y).unwrap();
    for (i, got) in y.into_iter().enumerate() {
        let dot: f32 = a.row(i).iter().zip(&x).map(|(a, x)| a * x).sum();
        assert_eq!(got, 2. * dot - 1.5);
    }
}

#[test]
fn transposed_f32_tiles_handle_padded_rows_and_both_tails() {
    let (m, n, stride) = (9, 67, 72);
    let mut data = vec![f32::NAN; m * stride];
    for i in 0..m {
        for j in 0..n {
            data[i * stride + j] = ((i * 7 + j * 11) % 19) as f32 / 16. - 0.5;
        }
    }
    let a = MatrixRef::with_stride(&data, m, n, stride).unwrap();
    let x: Vec<_> = (0..m).map(|i| (i as f32 - 4.) / 8.).collect();
    for op in [T, H] {
        for (beta, initial) in [(0., f32::NAN), (-0.5, 4.)] {
            let mut y = vec![initial; n];
            gemv(op, 0.75, a, &x, beta, &mut y).unwrap();
            for (j, got) in y.into_iter().enumerate() {
                let mut expected = if beta == 0. { 0. } else { beta * initial };
                for (i, &xi) in x.iter().enumerate() {
                    expected += 0.75 * xi * data[i * stride + j];
                }
                assert_eq!(got, expected, "column {j}");
            }
        }
    }
}

#[test]
fn symmetric_tiles_and_tails_match_for_dense_and_packed_storage() {
    for n in [16, 17, 23, 32, 35] {
        let stride = n + 3;
        let x: Vec<_> = (0..n).map(|i| (i % 7) as f64 - 3.).collect();
        let val = |i: usize, j: usize| ((i.min(j) * 3 + i.max(j) * 5) % 13) as f64 - 6.;
        for triangle in [U, L] {
            let mut data = vec![f64::NAN; n * stride];
            let mut packed = Vec::with_capacity(n * (n + 1) / 2);
            for i in 0..n {
                for j in 0..n {
                    if (triangle == U && j >= i) || (triangle == L && j <= i) {
                        let entry = val(i, j);
                        data[i * stride + j] = entry;
                        packed.push(entry);
                    }
                }
            }
            let data32: Vec<_> = data.iter().map(|&v| v as f32).collect();
            let packed32: Vec<_> = packed.iter().map(|&v| v as f32).collect();
            let x32: Vec<_> = x.iter().map(|&v| v as f32).collect();
            for (beta, initial) in [(0., f64::NAN), (-0.5, 4.)] {
                let mut y = vec![initial; n];
                let mut y32 = vec![initial as f32; n];
                let mut py = y.clone();
                let mut py32 = y32.clone();
                let a = MatrixRef::with_stride(&data, n, n, stride).unwrap();
                let a32 = MatrixRef::with_stride(&data32, n, n, stride).unwrap();
                symv(triangle, 0.5, a, &x, beta, &mut y).unwrap();
                symv(triangle, 0.5, a32, &x32, beta as f32, &mut y32).unwrap();
                spmv(triangle, 0.5, &packed, n, &x, beta, &mut py).unwrap();
                spmv(triangle, 0.5, &packed32, n, &x32, beta as f32, &mut py32).unwrap();
                assert_eq!(py, y);
                assert_eq!(py32, y32);
                for i in 0..n {
                    let scaled = if beta == 0. { 0. } else { beta * initial };
                    let expected = scaled
                        + 0.5
                            * x.iter()
                                .enumerate()
                                .map(|(j, x)| val(i, j) * x)
                                .sum::<f64>();
                    assert_eq!(y[i], expected);
                    assert_eq!(f64::from(y32[i]), expected);
                }
            }
        }
    }
}

#[test]
fn strided_gemv_padded_reverse_input_and_output_with_scaling() {
    use blas_rust::{Strided, StridedMut};
    let (m, n) = (37, 65);
    let data: Vec<_> = (0..m * (n + 3))
        .map(|i| c((i % 7) as f64, (i % 5) as f64))
        .collect();
    let a = MatrixRef::with_stride(&data, m, n, n + 3).unwrap();
    for op in [N, T, H] {
        let (rows, cols) = if op == N { (m, n) } else { (n, m) };
        let x: Vec<_> = (0..cols).map(|i| c((i % 3) as f64, -1.)).collect();
        let packed: Vec<_> = x.iter().rev().flat_map(|&v| [v, c(99., 99.)]).collect();
        for beta in [c(0., 0.), c(0.5, -1.)] {
            let initial = if beta == c(0., 0.) {
                c(f64::NAN, f64::NAN)
            } else {
                c(1., 2.)
            };
            let mut expected = vec![initial; rows];
            let mut y = [initial, c(17., 19.)].repeat(rows);
            gemv(op, c(2., 1.), a, &x, beta, &mut expected).unwrap();
            gemv_strided(
                op,
                c(2., 1.),
                a,
                Strided::new(&packed, 2 * cols - 2, -2, cols).unwrap(),
                beta,
                StridedMut::new(&mut y, 2 * rows - 2, -2, rows).unwrap(),
            )
            .unwrap();
            for (pair, v) in y.chunks_exact(2).rev().zip(expected) {
                assert_eq!(pair, [v, c(17., 19.)]);
            }
        }
    }
}

#[test]
fn rank_updates_stream_only_the_stored_triangle() {
    let n = 67;
    let stride = n + 5;
    let spare = c(-8., 99.);
    let x: Vec<_> = (0..n).map(|i| c((i % 7) as f64, -2.)).collect();
    let y: Vec<_> = (0..n).map(|i| c(-3., (i % 5) as f64)).collect();
    let alpha = c(2., -1.);
    for triangle in [U, L] {
        let len = n * (n + 1) / 2;
        for rank_two in [false, true] {
            let mut dense = vec![spare; n * stride];
            let mut packed = vec![spare; len + 3];
            let view = MatrixMut::with_stride(&mut dense, n, n, stride).unwrap();
            if rank_two {
                her2(triangle, alpha, &x, &y, view).unwrap();
                hpr2(triangle, alpha, &x, &y, &mut packed, n).unwrap();
            } else {
                her(triangle, 2., &x, view).unwrap();
                hpr(triangle, 2., &x, &mut packed, n).unwrap();
            }
            let mut offset = 0;
            for i in 0..n {
                for j in 0..stride {
                    let actual = dense[i * stride + j];
                    if j >= n || (if triangle == U { j < i } else { j > i }) {
                        assert_eq!(actual, spare);
                        continue;
                    }
                    let mut expected = spare
                        + if rank_two {
                            alpha * x[i] * y[j].conj() + alpha.conj() * y[i] * x[j].conj()
                        } else {
                            c(2., 0.) * x[i] * x[j].conj()
                        };
                    if i == j {
                        expected.im = 0.;
                    }
                    assert_eq!(actual, expected);
                    assert_eq!(packed[offset], expected);
                    offset += 1;
                }
            }
            assert_eq!(offset, len);
            assert_eq!(packed[len..], [spare; 3]);
        }
    }
}

#[test]
fn hermitian_products_ignore_padding_and_the_imaginary_diagonal() {
    let poison = c(f64::NAN, f64::NAN);
    let alpha = c(0.75, -0.5);
    let beta = c(-0.25, 0.125);
    for n in [1_usize, 7, 63, 64, 65, 67, 129] {
        let x: Vec<_> = (0..n)
            .map(|i| c((i % 5) as f64, (i % 7) as f64 - 2.))
            .collect();
        let entry = |i: usize, j: usize| {
            let (lo, hi) = (i.min(j), i.max(j));
            let re = ((lo + 3 * hi) % 17) as f64 / 8. - 1.;
            let im = ((lo + 5 * hi) % 13) as f64 / 16.;
            c(
                re,
                if i == j {
                    0.
                } else if i < j {
                    im
                } else {
                    -im
                },
            )
        };
        let check = |y: &[Complex64], k: usize| {
            for i in 0..n {
                let mut sum = c(0., 0.);
                for (j, &xj) in x.iter().enumerate() {
                    if i.abs_diff(j) <= k {
                        sum = sum + entry(i, j) * xj;
                    }
                }
                let want = alpha * sum + beta * x[i];
                let error = y[i] - want;
                assert!(error.re.hypot(error.im) < 1e-11, "n={n} i={i} k={k}");
            }
        };
        for tri in [U, L] {
            let stride = n + 3;
            let mut dense = vec![poison; n * stride];
            let mut packed = Vec::new();
            for i in 0..n {
                for j in 0..n {
                    if (tri == U && i <= j) || (tri == L && i >= j) {
                        let mut v = entry(i, j);
                        if i == j {
                            v.im = f64::NAN;
                        }
                        packed.push(v);
                        dense[i * stride + j] = v;
                    }
                }
            }
            let mut y = x.clone();
            hemv(
                tri,
                alpha,
                MatrixRef::with_stride(&dense, n, n, stride).unwrap(),
                &x,
                beta,
                &mut y,
            )
            .unwrap();
            check(&y, n);
            y.copy_from_slice(&x);
            hpmv(tri, alpha, &packed, n, &x, beta, &mut y).unwrap();
            check(&y, n);
            for k in [0, 1, 8, n + 1] {
                let mut band = vec![poison; n * (k + 3)];
                for i in 0..n {
                    for j in 0..n {
                        if i.abs_diff(j) <= k && ((tri == U && i <= j) || (tri == L && i >= j)) {
                            let idx = if tri == U { j - i } else { k + j - i };
                            band[i * (k + 3) + idx] = dense[i * stride + j];
                        }
                    }
                }
                y.copy_from_slice(&x);
                hbmv(
                    tri,
                    alpha,
                    MatrixRef::with_stride(&band, n, k + 1, k + 3).unwrap(),
                    k,
                    &x,
                    beta,
                    &mut y,
                )
                .unwrap();
                check(&y, k);
            }
        }
    }
}
