use blas_rust::level3::{gemm, hemm, her2k, herk, symm, syr2k, syrk, trmm, trsm};
use blas_rust::{
    Complex32, Complex64, Diagonal, MatrixError, MatrixMut, MatrixRef, Side, Transpose, Triangle,
};

const N: Transpose = Transpose::None;
const T: Transpose = Transpose::Transpose;
const H: Transpose = Transpose::ConjugateTranspose;

fn matrix<T>(data: &[T], r: usize, c: usize) -> MatrixRef<'_, T> {
    MatrixRef::new(data, r, c).unwrap()
}

fn output<T>(data: &mut [T], r: usize, c: usize) -> MatrixMut<'_, T> {
    MatrixMut::new(data, r, c).unwrap()
}

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (&a, &b) in a.iter().zip(b) {
        assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "{a} != {b}");
    }
}

#[test]
fn rectangular_products_accept_strides_and_transposed_inputs() {
    let a = [1.0_f64, 2.0, 3.0, 99.0, 4.0, 5.0, 6.0, 99.0];
    let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let a = MatrixRef::with_stride(&a, 2, 3, 4).unwrap();
    assert_eq!(
        a.mul_mat(matrix(&b, 3, 2)).unwrap(),
        [58.0, 64.0, 139.0, 154.0]
    );

    let mut padded = [1.0, 2.0, 99.0, 3.0, 4.0, 99.0];
    gemm(
        2.0,
        a,
        N,
        matrix(&[7.0, 9.0, 11.0, 8.0, 10.0, 12.0], 2, 3),
        T,
        -1.0,
        MatrixMut::with_stride(&mut padded, 2, 2, 3).unwrap(),
    )
    .unwrap();
    assert_eq!(padded, [115.0, 126.0, 99.0, 275.0, 304.0, 99.0]);
}

#[test]
fn gemm_tiles_with_tails_match_a_direct_product() {
    let (m, k, n) = (11, 5, 67);
    let a: Vec<_> = (0..m * k).map(|i| (i % 17) as f64 / 11.0 - 0.5).collect();
    let b: Vec<_> = (0..k * n).map(|i| (i % 13) as f64 / 19.0 - 0.5).collect();
    let got = matrix(&a, m, k).mul_mat(matrix(&b, k, n)).unwrap();
    let mut want = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            want[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
        }
    }
    close(&got, &want);
}

#[test]
fn small_f32_gemm_streams_compact_rhs_into_padded_rows() {
    let a = MatrixRef::with_stride(&[1_f32, 2., 3., 99., 4., 5., 6.], 2, 3, 4).unwrap();
    let b = std::array::from_fn::<_, 96, _>(|i| i as f32 - 40.);
    let b = matrix(&b, 3, 32);
    let mut c = [f32::NAN; 66];
    c[32..34].fill(123.);
    for (alpha, beta) in [(1., 0.), (0.5, -2.)] {
        gemm(
            alpha,
            a,
            N,
            b,
            N,
            beta,
            MatrixMut::with_stride(&mut c, 2, 32, 34).unwrap(),
        )
        .unwrap();
        for i in 0..2 {
            for j in 0..32 {
                let dot: f32 = (0..3).map(|p| a[(i, p)] * b[(p, j)]).sum();
                assert_eq!(c[i * 34 + j], (alpha + beta) * dot);
            }
        }
        assert_eq!(&c[32..34], &[123.; 2]);
    }
}

#[test]
fn small_f64_gemm_preserves_padding_and_overwrites_nan_output() {
    for (m, n, k) in [(12, 24, 17), (13, 23, 17), (48, 64, 61), (65, 65, 65)] {
        let lda = k + 3;
        let ldc = n + 2;
        let a: Vec<_> = (0..m * lda).map(|i| (i % 11) as f64 - 5.0).collect();
        let b: Vec<_> = (0..k * n).map(|i| (i % 7) as f64 - 3.0).collect();
        let a = MatrixRef::with_stride(&a, m, k, lda).unwrap();
        let b = matrix(&b, k, n);

        for (alpha, beta, initial) in [
            (1.0, 0.0, f64::NAN),
            (1.25, 0.0, f64::NAN),
            (1.25, -0.5, 3.0),
        ] {
            let mut c = vec![123.0; m * ldc];
            for row in c.chunks_exact_mut(ldc) {
                row[..n].fill(initial);
            }
            gemm(
                alpha,
                a,
                N,
                b,
                N,
                beta,
                MatrixMut::with_stride(&mut c, m, n, ldc).unwrap(),
            )
            .unwrap();

            for (i, row) in c.chunks_exact(ldc).enumerate() {
                for (j, &actual) in row[..n].iter().enumerate() {
                    let dot: f64 = (0..k).map(|p| a[(i, p)] * b[(p, j)]).sum();
                    let expected = alpha * dot + if beta == 0.0 { 0.0 } else { beta * initial };
                    assert_eq!(actual, expected);
                }
                assert_eq!(&row[n..], &[123.0; 2]);
            }
        }
    }
}

#[test]
fn gemm_handles_complex_adjoint_and_single_precision() {
    let a = [Complex32::new(1.0, 2.0), Complex32::new(3.0, -1.0)];
    let b = [Complex32::new(2.0, 1.0), Complex32::new(-1.0, 2.0)];
    let mut c = [Complex32::new(f32::NAN, f32::NAN)];
    gemm(
        Complex32::new(1.0, 0.0),
        matrix(&a, 2, 1),
        H,
        matrix(&b, 2, 1),
        N,
        Complex32::new(0.0, 0.0),
        output(&mut c, 1, 1),
    )
    .unwrap();
    assert_eq!(c, [Complex32::new(-1.0, 2.0)]);
    assert_eq!(
        matrix(&[2.0_f32, 4.0], 1, 2)
            .mul_mat(matrix(&[3.0, 5.0], 2, 1))
            .unwrap(),
        [26.0]
    );
}

#[test]
fn shape_failures_do_not_mutate_and_zero_scales_skip_inputs() {
    let mut c = [6.0_f64; 4];
    let err = gemm(
        0.0,
        matrix(&[1.0; 4], 2, 2),
        N,
        matrix(&[1.0], 1, 1),
        N,
        0.0,
        output(&mut c, 2, 2),
    );
    assert_eq!(err, Err(MatrixError::ShapeMismatch));
    assert_eq!(c, [6.0; 4]);

    gemm(
        0.0,
        matrix(&[f64::NAN; 4], 2, 2),
        N,
        matrix(&[f64::NAN; 4], 2, 2),
        N,
        0.5,
        output(&mut c, 2, 2),
    )
    .unwrap();
    assert_eq!(c, [3.0; 4]);

    gemm(
        f64::NAN,
        matrix(&[], 2, 0),
        N,
        matrix(&[], 0, 2),
        N,
        0.0,
        output(&mut c, 2, 2),
    )
    .unwrap();
    assert_eq!(c, [0.0; 4]);
}

#[test]
fn symmetric_and_hermitian_products_read_only_stored_triangles() {
    let a = [2.0_f64, 3.0, f64::NAN, 4.0];
    let b = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut c = [f64::NAN; 6];
    symm(
        1.0,
        matrix(&a, 2, 2),
        matrix(&b, 3, 2),
        Side::Right,
        Triangle::Upper,
        0.0,
        output(&mut c, 3, 2),
    )
    .unwrap();
    assert_eq!(c, [8.0, 11.0, 18.0, 25.0, 28.0, 39.0]);

    let z = Complex64::new;
    let a = [
        z(2.0, f64::NAN),
        z(f64::NAN, 0.0),
        z(1.0, 2.0),
        z(3.0, f64::NAN),
    ];
    let b = [z(1.0, 0.0), z(2.0, 0.0)];
    let mut c = [z(f64::NAN, f64::NAN); 2];
    hemm(
        z(1.0, 0.0),
        matrix(&a, 2, 2),
        matrix(&b, 2, 1),
        Side::Left,
        Triangle::Lower,
        z(0.0, 0.0),
        output(&mut c, 2, 1),
    )
    .unwrap();
    assert_eq!(c, [z(4.0, -4.0), z(7.0, 2.0)]);
}

#[test]
fn materialized_hemm_handles_padded_triangles_and_both_sides() {
    let z = Complex64::new;
    let poison = z(f64::NAN, f64::NAN);
    let value = |i: usize, j: usize| {
        z(
            ((i.min(j) + i.max(j) * 7) % 11) as f64 - 5.0,
            if i < j {
                2.0
            } else if i > j {
                -2.0
            } else {
                0.0
            },
        )
    };
    for dim in [32, 65] {
        let lda = dim + 3;
        for triangle in [Triangle::Upper, Triangle::Lower] {
            let mut stored = vec![poison; dim * lda];
            for i in 0..dim {
                for j in 0..dim {
                    if i == j {
                        stored[i * lda + j] = z(value(i, j).re, f64::NAN);
                    } else if (i < j) == (triangle == Triangle::Upper) {
                        stored[i * lda + j] = value(i, j);
                    }
                }
            }
            for side in [Side::Left, Side::Right] {
                let (m, n) = if side == Side::Left {
                    (dim, 67)
                } else {
                    (67, dim)
                };
                let ldb = n + 2;
                let mut b = vec![poison; m * ldb];
                for i in 0..m {
                    for j in 0..n {
                        b[i * ldb + j] = z(((i + j * 3) % 7) as f64, 1.0);
                    }
                }
                let ldc = n + 1;
                let mut got = vec![poison; m * ldc];
                let alpha = z(0.5, -1.0);
                hemm(
                    alpha,
                    MatrixRef::with_stride(&stored, dim, dim, lda).unwrap(),
                    MatrixRef::with_stride(&b, m, n, ldb).unwrap(),
                    side,
                    triangle,
                    z(0.0, 0.0),
                    MatrixMut::with_stride(&mut got, m, n, ldc).unwrap(),
                )
                .unwrap();
                for i in 0..m {
                    for j in 0..n {
                        let mut sum = z(0.0, 0.0);
                        for p in 0..dim {
                            sum = sum
                                + if side == Side::Left {
                                    value(i, p) * b[p * ldb + j]
                                } else {
                                    b[i * ldb + p] * value(p, j)
                                };
                        }
                        assert_eq!(got[i * ldc + j], alpha * sum);
                    }
                    assert!(got[i * ldc + n].re.is_nan());
                }
            }
        }
    }
}

#[test]
fn rank_updates_preserve_unselected_triangle_and_zero_the_hermitian_diagonal_imaginary_part() {
    let a = [1.0_f64, 2.0, 3.0, 4.0];
    let b = [2.0_f64, 0.0, 1.0, -1.0];
    let mut c = [9.0_f64; 4];
    syrk(
        1.0,
        matrix(&a, 2, 2),
        N,
        Triangle::Upper,
        0.0,
        output(&mut c, 2, 2),
    )
    .unwrap();
    assert_eq!(c, [5.0, 11.0, 9.0, 25.0]);
    syr2k(
        1.0,
        matrix(&a, 2, 2),
        matrix(&b, 2, 2),
        T,
        Triangle::Lower,
        0.0,
        output(&mut c, 2, 2),
    )
    .unwrap();
    assert_eq!(c, [10.0, 11.0, 5.0, -8.0]);

    let z = Complex64::new;
    let a = [z(1.0, 2.0), z(3.0, -1.0)];
    let b = [z(2.0, 1.0), z(-1.0, 0.0)];
    let mut c = [z(1.0, f64::NAN), z(0.0, 0.0), z(7.0, 8.0), z(2.0, f64::NAN)];
    herk(
        2.0,
        matrix(&a, 2, 1),
        N,
        Triangle::Upper,
        3.0,
        output(&mut c, 2, 2),
    )
    .unwrap();
    assert_eq!(c, [z(13.0, 0.0), z(2.0, 14.0), z(7.0, 8.0), z(26.0, 0.0)]);
    her2k(
        z(1.0, 1.0),
        matrix(&a, 2, 1),
        matrix(&b, 2, 1),
        N,
        Triangle::Upper,
        0.0,
        output(&mut c, 2, 2),
    )
    .unwrap();
    assert_eq!(c, [z(2.0, 0.0), z(11.0, -3.0), z(7.0, 8.0), z(-8.0, 0.0)]);
}

#[test]
fn triangular_products_and_solves_handle_both_sides_and_transpose() {
    let a = [2.0_f64, 3.0, f64::NAN, 4.0];
    let initial = [1.0, 2.0, 3.0, 4.0];
    for (side, op, want) in [
        (Side::Left, N, [11.0, 16.0, 12.0, 16.0]),
        (Side::Left, T, [2.0, 4.0, 15.0, 22.0]),
        (Side::Right, N, [2.0, 11.0, 6.0, 25.0]),
        (Side::Right, T, [8.0, 8.0, 18.0, 16.0]),
    ] {
        let mut b = initial;
        trmm(
            1.0,
            matrix(&a, 2, 2),
            op,
            side,
            Triangle::Upper,
            Diagonal::NonUnit,
            output(&mut b, 2, 2),
        )
        .unwrap();
        close(&b, &want);
        trsm(
            1.0,
            matrix(&a, 2, 2),
            op,
            side,
            Triangle::Upper,
            Diagonal::NonUnit,
            output(&mut b, 2, 2),
        )
        .unwrap();
        close(&b, &initial);
    }
}

#[test]
fn triangular_unit_diagonal_is_ignored_and_singular_solve_is_atomic() {
    let a = [f64::NAN, f64::NAN, 3.0, f64::NAN];
    let mut b = [2.0, 5.0];
    trmm(
        2.0,
        matrix(&a, 2, 2),
        N,
        Side::Left,
        Triangle::Lower,
        Diagonal::Unit,
        output(&mut b, 2, 1),
    )
    .unwrap();
    assert_eq!(b, [4.0, 22.0]);
    trsm(
        0.5,
        matrix(&a, 2, 2),
        N,
        Side::Left,
        Triangle::Lower,
        Diagonal::Unit,
        output(&mut b, 2, 1),
    )
    .unwrap();
    assert_eq!(b, [2.0, 5.0]);

    let a = [1.0, 0.0, 3.0, 0.0];
    let err = trsm(
        1.0,
        matrix(&a, 2, 2),
        N,
        Side::Left,
        Triangle::Lower,
        Diagonal::NonUnit,
        output(&mut b, 2, 1),
    );
    assert_eq!(err, Err(MatrixError::Singular { index: 1 }));
    assert_eq!(b, [2.0, 5.0]);
    trsm(
        0.0,
        matrix(&a, 2, 2),
        N,
        Side::Left,
        Triangle::Lower,
        Diagonal::NonUnit,
        output(&mut b, 2, 1),
    )
    .unwrap();
    assert_eq!(b, [0.0, 0.0]);
}

#[test]
fn no_op_rank_update_and_empty_output_do_not_touch_data() {
    let z = Complex64::new;
    let mut c = [z(-0.0, 9.0)];
    herk(
        0.0,
        matrix(&[z(f64::NAN, f64::NAN)], 1, 1),
        N,
        Triangle::Upper,
        1.0,
        output(&mut c, 1, 1),
    )
    .unwrap();
    assert_eq!(c[0].re.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(c[0].im, 9.0);
    symm(
        0.0,
        matrix(&[], 0, 0),
        matrix(&[], usize::MAX, 0),
        Side::Right,
        Triangle::Upper,
        0.0,
        output(&mut [], usize::MAX, 0),
    )
    .unwrap();
}

#[cfg(feature = "reference-blas")]
#[path = "support/level3_ffi.rs"]
mod cblas;

#[cfg(feature = "reference-blas")]
#[test]
fn structured_products_and_rank_updates_match_reference_cblas() {
    use cblas::*;
    let a = [1.0, -2.0, 3.0, 1.5, 2.0, 4.0];
    let b = [0.5, 4.0, 1.0, -0.5, 1.0, 2.0];
    let (alpha, beta) = (1.5, -0.5);

    let mut rust = [0.5; 6];
    let mut reference = rust;
    symm(
        alpha,
        matrix(&a[..4], 2, 2),
        matrix(&b, 2, 3),
        Side::Left,
        Triangle::Lower,
        beta,
        output(&mut rust, 2, 3),
    )
    .unwrap();
    unsafe {
        cblas_dsymm(
            ROW_MAJOR,
            LEFT,
            LOWER,
            2,
            3,
            alpha,
            a.as_ptr(),
            2,
            b.as_ptr(),
            3,
            beta,
            reference.as_mut_ptr(),
            3,
        );
    }
    close(&rust, &reference);

    let mut rust = [0.5; 4];
    let mut reference = rust;
    syrk(
        alpha,
        matrix(&a, 3, 2),
        T,
        Triangle::Upper,
        beta,
        output(&mut rust, 2, 2),
    )
    .unwrap();
    unsafe {
        cblas_dsyrk(
            ROW_MAJOR,
            UPPER,
            TRANS,
            2,
            3,
            alpha,
            a.as_ptr(),
            2,
            beta,
            reference.as_mut_ptr(),
            2,
        );
    }
    close(&rust, &reference);

    syr2k(
        alpha,
        matrix(&a, 2, 3),
        matrix(&b, 2, 3),
        N,
        Triangle::Lower,
        beta,
        output(&mut rust, 2, 2),
    )
    .unwrap();
    unsafe {
        cblas_dsyr2k(
            ROW_MAJOR,
            LOWER,
            NO_TRANS,
            2,
            3,
            alpha,
            a.as_ptr(),
            3,
            b.as_ptr(),
            3,
            beta,
            reference.as_mut_ptr(),
            2,
        );
    }
    close(&rust, &reference);

    let za: Vec<_> = a
        .iter()
        .zip(&b)
        .map(|(&x, &y)| Complex64::new(x, y))
        .collect();
    let zb: Vec<_> = b
        .iter()
        .zip(&a)
        .map(|(&x, &y)| Complex64::new(x, y))
        .collect();
    let az = Complex64::new(alpha, 0.8);
    let bz = Complex64::new(beta, -0.4);

    let close_complex = |l: &[Complex64], r: &[Complex64]| {
        for (a, b) in l.iter().zip(r) {
            close(&[a.re, a.im], &[b.re, b.im]);
        }
    };

    let mut rust = [Complex64::new(0.5, -0.5); 6];
    let mut reference = rust;
    hemm(
        az,
        matrix(&za[..4], 2, 2),
        matrix(&zb, 3, 2),
        Side::Right,
        Triangle::Upper,
        bz,
        output(&mut rust, 3, 2),
    )
    .unwrap();
    unsafe {
        cblas_zhemm(
            ROW_MAJOR,
            RIGHT,
            UPPER,
            3,
            2,
            &az,
            za.as_ptr(),
            2,
            zb.as_ptr(),
            2,
            &bz,
            reference.as_mut_ptr(),
            2,
        );
    }
    close_complex(&rust, &reference);

    let mut rust = [Complex64::new(0.5, -0.5); 4];
    let mut reference = rust;
    herk(
        alpha,
        matrix(&za, 3, 2),
        H,
        Triangle::Upper,
        beta,
        output(&mut rust, 2, 2),
    )
    .unwrap();
    unsafe {
        cblas_zherk(
            ROW_MAJOR,
            UPPER,
            CONJ_TRANS,
            2,
            3,
            alpha,
            za.as_ptr(),
            2,
            beta,
            reference.as_mut_ptr(),
            2,
        );
    }
    close_complex(&rust, &reference);

    her2k(
        az,
        matrix(&za, 3, 2),
        matrix(&zb, 3, 2),
        H,
        Triangle::Lower,
        beta,
        output(&mut rust, 2, 2),
    )
    .unwrap();
    unsafe {
        cblas_zher2k(
            ROW_MAJOR,
            LOWER,
            CONJ_TRANS,
            2,
            3,
            &az,
            za.as_ptr(),
            2,
            zb.as_ptr(),
            2,
            beta,
            reference.as_mut_ptr(),
            2,
        );
    }
    close_complex(&rust, &reference);
}

#[test]
fn gemm_conjugated_rhs_packing_handles_row_and_inner_tails() {
    // Both dimensions exceed a scratch tile and have a nonzero remainder.
    let (m, k, n) = (17, 131, 3);
    let make = |i| Complex64::new((i % 7) as f64 - 3.0, (i % 13) as f64 - 6.0);
    let a = (0..m * k).map(make).collect::<Vec<_>>();
    let b = (0..n * k).map(|i| make(i + 3)).collect::<Vec<_>>();
    let z = Complex64::new;
    let mut c = vec![z(f64::NAN, f64::NAN); m * n];
    gemm(
        z(1.0, 0.0),
        matrix(&a, m, k),
        N,
        matrix(&b, n, k),
        H,
        z(0.0, 0.0),
        output(&mut c, m, n),
    )
    .unwrap();
    for i in 0..m {
        for j in 0..n {
            let mut r = 0.0;
            let mut im = 0.0;
            for p in 0..k {
                let x = a[i * k + p];
                let y = b[j * k + p];
                r += x.re * y.re + x.im * y.im;
                im += x.im * y.re - x.re * y.im;
            }
            assert_eq!(c[i * n + j], z(r, im));
        }
    }
}

#[test]
fn both_transposed_gemm_handles_rectangular_tiles_and_conjugation() {
    let (m, n, k) = (67, 11, 13);
    let a: Vec<_> = (0..k * m)
        .map(|i| Complex64::new((i % 7) as f64 - 3.0, (i % 5) as f64))
        .collect();
    let b: Vec<_> = (0..n * k)
        .map(|i| Complex64::new((i % 9) as f64, (i % 11) as f64 - 5.0))
        .collect();
    let pad = Complex64::new(7.0, -2.0);
    for ta in [T, H] {
        for tb in [T, H] {
            let mut c = vec![pad; m * (n + 1)];
            gemm(
                Complex64::new(2.0, -1.0),
                matrix(&a, k, m),
                ta,
                matrix(&b, n, k),
                tb,
                Complex64::new(-1.0, 0.0),
                MatrixMut::with_stride(&mut c, m, n, n + 1).unwrap(),
            )
            .unwrap();
            for i in 0..m {
                for j in 0..n {
                    let sum = (0..k).fold(Complex64::new(0.0, 0.0), |sum, p| {
                        let av = a[p * m + i];
                        let bv = b[j * k + p];
                        sum + (if ta == H { av.conj() } else { av })
                            * (if tb == H { bv.conj() } else { bv })
                    });
                    assert_eq!(c[i * (n + 1) + j], Complex64::new(2.0, -1.0) * sum - pad);
                }
                assert_eq!(c[i * (n + 1) + n], pad);
            }
        }
    }
}

#[test]
fn packed_real_gemm_handles_panels_tails_and_padded_storage() {
    macro_rules! check {
        ($ty:ty, $m:literal, $n:literal, $k:literal) => {{
            let (m, n, k, ldc) = ($m, $n, $k, $n + 3);
            for (ta, tb) in [(N, N), (N, T), (T, N), (T, T), (H, H)] {
                let (ar, ac) = if ta == N { (m, k) } else { (k, m) };
                let (br, bc) = if tb == N { (k, n) } else { (n, k) };
                let (lda, ldb) = (ac + 2, bc + 1);
                let a: Vec<$ty> = (0..ar * lda).map(|i| (i % 11) as $ty - 5.0).collect();
                let b: Vec<$ty> = (0..br * ldb).map(|i| (i % 13) as $ty - 6.0).collect();
                let a = MatrixRef::with_stride(&a, ar, ac, lda).unwrap();
                let b = MatrixRef::with_stride(&b, br, bc, ldb).unwrap();
                for beta in [0.0, -0.5] {
                    let initial = if beta == 0.0 { <$ty>::NAN } else { 3.0 };
                    let mut c = vec![123.0; m * ldc];
                    for row in c.chunks_exact_mut(ldc) {
                        row[..n].fill(initial);
                    }
                    gemm(
                        1.25,
                        a,
                        ta,
                        b,
                        tb,
                        beta,
                        MatrixMut::with_stride(&mut c, m, n, ldc).unwrap(),
                    )
                    .unwrap();
                    for i in 0..m {
                        for j in 0..n {
                            let sum = (0..k).fold(0.0, |sum, p| {
                                let x = if ta == N { a[(i, p)] } else { a[(p, i)] };
                                let y = if tb == N { b[(p, j)] } else { b[(j, p)] };
                                sum + x * y
                            });
                            let expected =
                                1.25 * sum + if beta == 0.0 { 0.0 } else { beta * initial };
                            assert_eq!(c[i * ldc + j], expected);
                        }
                        assert_eq!(&c[i * ldc + n..(i + 1) * ldc], &[123.0; 3]);
                    }
                }
            }
        }};
    }
    check!(f32, 131, 133, 261);
    check!(f32, 131, 17, 261);
    check!(f64, 67, 69, 1031);
}

#[test]
fn wide_portable_gemm_handles_depth_and_output_tails() {
    let (m, n, k) = (515, 519, 523);
    let (lda, ldb, ldc) = (m + 2, n + 1, n + 3);
    let left_row = |i: usize| (i % 7) as f64 - 3.0;
    let right_col = |j: usize| (j % 11) as f64 - 5.0;
    let left_depth = |p: usize| (p % 5) as f64 - 2.0;
    let right_depth = |p: usize| (p % 3) as f64 - 1.0;
    let mut a = vec![f64::NAN; k * lda];
    let mut b = vec![f64::NAN; k * ldb];
    for p in 0..k {
        for i in 0..m {
            a[p * lda + i] = left_row(i) * left_depth(p);
        }
        for j in 0..n {
            b[p * ldb + j] = right_depth(p) * right_col(j);
        }
    }
    let initial = 4.0;
    let mut c = vec![initial; m * ldc];
    gemm(
        1.25,
        MatrixRef::with_stride(&a, k, m, lda).unwrap(),
        T,
        MatrixRef::with_stride(&b, k, n, ldb).unwrap(),
        N,
        -0.5,
        MatrixMut::with_stride(&mut c, m, n, ldc).unwrap(),
    )
    .unwrap();
    let inner: f64 = (0..k).map(|p| left_depth(p) * right_depth(p)).sum();
    for (i, row) in c.chunks_exact(ldc).enumerate() {
        for (j, &result) in row[..n].iter().enumerate() {
            assert_eq!(result, 1.25 * left_row(i) * inner * right_col(j) - 2.0);
        }
        assert_eq!(row[n..], [initial; 3]);
    }
}

#[test]
fn contiguous_rank_updates_use_the_correct_conjugation_and_triangle() {
    let (n, k) = (5, 19);
    let a: Vec<_> = (0..n * k)
        .map(|i| Complex64::new((i % 7) as f64 - 3.0, (i % 5) as f64 - 2.0))
        .collect();
    let b: Vec<_> = (0..n * k)
        .map(|i| Complex64::new((i % 11) as f64 - 5.0, (i % 13) as f64 - 6.0))
        .collect();
    let (a, b) = (matrix(&a, n, k), matrix(&b, n, k));
    let alpha = Complex64::new(2.0, -1.0);
    let sentinel = Complex64::new(18.0, 2.0);
    let mut c = vec![sentinel; n * n];
    her2k(alpha, a, b, N, Triangle::Lower, 0.5, output(&mut c, n, n)).unwrap();
    for i in 0..n {
        for j in 0..n {
            let expected = if i < j {
                sentinel
            } else {
                let sum = (0..k).fold(Complex64::new(0.0, 0.0), |sum, p| {
                    sum + alpha * a[(i, p)] * b[(j, p)].conj()
                        + alpha.conj() * b[(i, p)] * a[(j, p)].conj()
                });
                sum + Complex64::new(9.0, if i == j { 0.0 } else { 1.0 })
            };
            assert_eq!(c[i * n + j], expected);
        }
    }
}

#[test]
fn packed_symm_uses_only_stored_triangle_with_padded_and_partial_panels() {
    let (m, n) = (67, 261);
    let (ldb, ldc) = (n + 1, n + 3);
    let mut b = vec![f64::NAN; m * ldb];
    for i in 0..m {
        for j in 0..n {
            b[i * ldb + j] = ((i * 5 + j * 3) % 11) as f64 - 5.;
        }
    }
    let b = MatrixRef::with_stride(&b, m, n, ldb).unwrap();
    let symmetric = |i: usize, j: usize| ((i.min(j) * 7 + i.max(j) * 11) % 13) as f64 - 6.;
    for side in [Side::Left, Side::Right] {
        let dim = if side == Side::Left { m } else { n };
        let lda = dim + 2;
        for triangle in [Triangle::Upper, Triangle::Lower] {
            let mut a = vec![f64::NAN; dim * lda];
            for i in 0..dim {
                for j in 0..dim {
                    if (triangle == Triangle::Upper && i <= j)
                        || (triangle == Triangle::Lower && i >= j)
                    {
                        a[i * lda + j] = symmetric(i, j);
                    }
                }
            }
            let a = MatrixRef::with_stride(&a, dim, dim, lda).unwrap();
            for beta in [0., -0.5] {
                let initial = if beta == 0. { f64::NAN } else { 3. };
                let mut c = vec![123.; m * ldc];
                for row in c.chunks_exact_mut(ldc) {
                    row[..n].fill(initial);
                }
                symm(
                    1.25,
                    a,
                    b,
                    side,
                    triangle,
                    beta,
                    MatrixMut::with_stride(&mut c, m, n, ldc).unwrap(),
                )
                .unwrap();
                for i in 0..m {
                    for j in 0..n {
                        let sum: f64 = (0..dim)
                            .map(|p| {
                                if side == Side::Left {
                                    symmetric(i, p) * b[(p, j)]
                                } else {
                                    b[(i, p)] * symmetric(p, j)
                                }
                            })
                            .sum();
                        assert_eq!(
                            c[i * ldc + j],
                            1.25 * sum + if beta == 0. { 0. } else { beta * initial }
                        );
                    }
                    assert_eq!(&c[i * ldc + n..(i + 1) * ldc], &[123.; 3]);
                }
            }
        }
    }
}

#[test]
fn packed_complex_nn_handles_padded_rows_and_all_panel_tails() {
    macro_rules! check {
        ($complex:ident, $real:ty, $tol:expr, $shape:expr) => {{
            let (m, k, n) = $shape;
            let (lda, ldb, ldc) = (k + 2, n + 3, n + 4);
            let pad = $complex::new(123.0, -456.0);
            let mut a = vec![pad; m * lda];
            let mut b = vec![pad; k * ldb];
            for i in 0..m {
                for p in 0..k {
                    a[i * lda + p] = $complex::new(
                        ((3 * i + p) % 17) as $real / 17.0 - 0.5,
                        ((i + 2 * p) % 11) as $real / 11.0 - 0.4,
                    );
                }
            }
            for p in 0..k {
                for j in 0..n {
                    b[p * ldb + j] = $complex::new(
                        ((p + 2 * j) % 19) as $real / 19.0 - 0.5,
                        ((3 * p + j) % 13) as $real / 13.0 - 0.4,
                    );
                }
            }
            let a = MatrixRef::with_stride(&a, m, k, lda).unwrap();
            let b = MatrixRef::with_stride(&b, k, n, ldb).unwrap();
            let alpha = $complex::new(-0.75, 0.25);
            for beta in [$complex::new(0.0, 0.0), $complex::new(0.5, -0.25)] {
                let zero = $complex::new(0.0, 0.0);
                let previous = if beta == zero {
                    $complex::new(<$real>::NAN, <$real>::NAN)
                } else {
                    $complex::new(0.25, -0.5)
                };
                let mut c = vec![pad; m * ldc];
                for row in c.chunks_exact_mut(ldc) {
                    row[..n].fill(previous);
                }
                gemm(
                    alpha,
                    a,
                    N,
                    b,
                    N,
                    beta,
                    MatrixMut::with_stride(&mut c, m, n, ldc).unwrap(),
                )
                .unwrap();
                for (i, row) in c.chunks_exact(ldc).enumerate() {
                    for (j, &got) in row[..n].iter().enumerate() {
                        let mut product = zero;
                        for p in 0..k {
                            product = product + a[(i, p)] * b[(p, j)];
                        }
                        let mut want = alpha * product;
                        if beta != zero {
                            want = want + beta * previous;
                        }
                        assert!((got.re - want.re).abs() < $tol, "real ({i}, {j})");
                        assert!((got.im - want.im).abs() < $tol, "imag ({i}, {j})");
                    }
                    assert_eq!(&row[n..], &[pad; 4]);
                }
            }
        }};
    }
    for shape in [(32, 32, 32), (33, 65, 35), (67, 131, 37), (67, 259, 37)] {
        check!(Complex32, f32, 1e-5, shape);
        check!(Complex64, f64, 1e-12, shape);
    }
}

#[test]
fn complex_gemm_cancels_extreme_terms_before_accumulation() {
    let n = 32;
    let zero = Complex64::new(0., 0.);
    let one = Complex64::new(1., 0.);
    let mut a = vec![zero; n * n];
    let mut b = a.clone();
    let mut c = a.clone();
    // Adding the first real term of the second product directly to
    // the running sum would overflow before the second term cancels it.
    a[0] = Complex64::new(f64::MAX * 0.875, 0.);
    a[1] = Complex64::new(f64::MAX * 0.25, f64::MAX * 0.25);
    b[0] = one;
    b[n] = Complex64::new(1., 1.);
    gemm(
        one,
        matrix(&a, n, n),
        N,
        matrix(&b, n, n),
        N,
        zero,
        output(&mut c, n, n),
    )
    .unwrap();
    assert_eq!(c[0], Complex64::new(a[0].re, f64::MAX * 0.5));
    assert!(c[1..].iter().all(|&z| z == zero));
}

#[test]
fn packed_complex_transpose_and_adjoint_handle_padded_rectangles() {
    check_complex_transpose_and_adjoint_padded(65, 67, 69);
    check_complex_transpose_and_adjoint_padded(65, 259, 69);
    check_complex_transpose_and_adjoint_padded(33, 35, 37);
}

fn check_complex_transpose_and_adjoint_padded(m: usize, k: usize, n: usize) {
    let z = Complex64::new;
    let poison = z(f64::NAN, f64::NAN);
    let a_value = |i, p| z(((i + 7 * p) % 11) as f64 - 5.0, ((i + p) % 3) as f64);
    let b_value = |p, j| z(((p + 3 * j) % 17) as f64 - 8.0, ((p + j) % 5) as f64);
    let mut a_storage = vec![poison; k * (m + 2)];
    let mut b_storage = vec![poison; n * (k + 3)];
    for p in 0..k {
        for i in 0..m {
            a_storage[p * (m + 2) + i] = a_value(i, p);
        }
        for j in 0..n {
            b_storage[j * (k + 3) + p] = b_value(p, j);
        }
    }
    let a = MatrixRef::with_stride(&a_storage, k, m, m + 2).unwrap();
    let b = MatrixRef::with_stride(&b_storage, n, k, k + 3).unwrap();
    let alpha = z(0.5, -1.0);
    let beta = z(0.25, 0.5);
    let previous = z(1.0, 2.0);
    let mut output_data = vec![previous; m * (n + 1)];
    gemm(
        alpha,
        a,
        Transpose::ConjugateTranspose,
        b,
        Transpose::Transpose,
        beta,
        MatrixMut::with_stride(&mut output_data, m, n, n + 1).unwrap(),
    )
    .unwrap();
    for (i, row) in output_data.chunks_exact(n + 1).enumerate() {
        for (j, &got) in row[..n].iter().enumerate() {
            let want = (0..k).fold(z(0.0, 0.0), |sum, p| {
                let left = a_value(i, p);
                sum + z(left.re, -left.im) * b_value(p, j)
            });
            assert_eq!(got, alpha * want + beta * previous);
        }
        assert_eq!(row[n], previous);
    }
}

#[test]
fn left_triangular_adjoint_preserves_rhs_padding_and_ignores_unit_diagonal() {
    let z = Complex64::new;
    let nan = z(f64::NAN, f64::NAN);
    let marker = z(789.0, -123.0);
    let a = [nan, z(2.0, 3.0), marker, nan, nan, marker];
    let a = MatrixRef::with_stride(&a, 2, 2, 3).unwrap();
    let initial = [
        z(1.0, 2.0),
        z(-1.0, 1.0),
        marker,
        z(3.0, -1.0),
        z(2.0, 1.0),
        marker,
    ];
    let mut rhs = initial;
    trmm(
        z(1.0, 0.0),
        a,
        H,
        Side::Left,
        Triangle::Upper,
        Diagonal::Unit,
        MatrixMut::with_stride(&mut rhs, 2, 2, 3).unwrap(),
    )
    .unwrap();
    assert_eq!(
        rhs,
        [
            initial[0],
            initial[1],
            marker,
            z(11.0, 0.0),
            z(3.0, 6.0),
            marker
        ]
    );
    trsm(
        z(1.0, 0.0),
        a,
        H,
        Side::Left,
        Triangle::Upper,
        Diagonal::Unit,
        MatrixMut::with_stride(&mut rhs, 2, 2, 3).unwrap(),
    )
    .unwrap();
    assert_eq!(rhs, initial);
}

#[test]
fn left_f64_triangular_tiles_preserve_rhs_padding_and_peer_order() {
    for (rows, cols, row_padding) in [
        (7, 35, 3),
        (131, 73, 3),
        (129, 8, 0),
        (129, 8, 3),
        (137, 16, 0),
        (137, 16, 3),
    ] {
        check_left_f64_triangular_tiles(rows, cols, cols + row_padding);
    }
}

#[test]
fn left_complex_trmm_handles_padded_rows_and_partial_tiles() {
    let z = Complex64::new;
    let (rows, cols) = (65, 67);
    let (a_stride, b_stride) = (rows + 3, cols + 3);
    let nan = z(f64::NAN, f64::NAN);
    let marker = z(13., -17.);
    let alpha = z(0.5, -0.25);
    let mut original = vec![marker; rows * b_stride];
    for (i, row) in original.chunks_exact_mut(b_stride).enumerate() {
        for (j, value) in row[..cols].iter_mut().enumerate() {
            *value = z((i % 7) as f64 / 4., (j % 5) as f64 / 8.);
        }
    }
    for triangle in [Triangle::Upper, Triangle::Lower] {
        for diagonal in [Diagonal::Unit, Diagonal::NonUnit] {
            let mut a = vec![nan; rows * a_stride];
            let peers = |i| {
                if triangle == Triangle::Upper {
                    i + 1..rows
                } else {
                    0..i
                }
            };
            for (i, row) in a.chunks_exact_mut(a_stride).enumerate() {
                if diagonal == Diagonal::NonUnit {
                    row[i] = z(1.5, 0.25);
                }
                for p in peers(i) {
                    row[p] = z((p % 5) as f64 / 64., (i % 3) as f64 / 32.);
                }
            }
            let a = MatrixRef::with_stride(&a, rows, rows, a_stride).unwrap();
            let mut expected = original.clone();
            for (i, row) in expected.chunks_exact_mut(b_stride).enumerate() {
                let diag = if diagonal == Diagonal::Unit {
                    z(1., 0.)
                } else {
                    a[(i, i)]
                };
                for (j, value) in row[..cols].iter_mut().enumerate() {
                    let sum = peers(i).fold(diag * original[i * b_stride + j], |sum, p| {
                        sum + a[(i, p)] * original[p * b_stride + j]
                    });
                    *value = alpha * sum;
                }
            }
            for mut workspace in [
                blas_rust::GemmWorkspace::portable(),
                blas_rust::GemmWorkspace::new(),
            ] {
                let mut b = original.clone();
                workspace
                    .trmm(
                        alpha,
                        a,
                        N,
                        Side::Left,
                        triangle,
                        diagonal,
                        MatrixMut::with_stride(&mut b, rows, cols, b_stride).unwrap(),
                    )
                    .unwrap();
                assert_eq!(b, expected);
            }
        }
    }
}

#[test]
fn single_precision_trmm_preserves_padding_and_ignores_structural_zeros() {
    let (rows, cols, stride) = (65, 67, 70);
    let mut a = vec![f32::NAN; rows * rows];
    for (i, row) in a.chunks_exact_mut(rows).enumerate() {
        row[i + 1..].fill(0.125);
    }
    let a = matrix(&a, rows, rows);
    let mut original = vec![-23.; rows * stride];
    for (i, row) in original.chunks_exact_mut(stride).enumerate() {
        for (j, value) in row[..cols].iter_mut().enumerate() {
            *value = ((i + j) % 13) as f32 / 16.;
        }
    }
    for first in [0.5, f32::INFINITY] {
        original[0] = first;
        let mut expected = original.clone();
        let mut actual = original.clone();
        trmm(
            1.,
            a,
            N,
            Side::Left,
            Triangle::Upper,
            Diagonal::Unit,
            MatrixMut::with_stride(&mut expected, rows, cols, stride).unwrap(),
        )
        .unwrap();
        let accelerated = blas_rust::GemmWorkspace::new()
            .trmm(
                1.,
                a,
                N,
                Side::Left,
                Triangle::Upper,
                Diagonal::Unit,
                MatrixMut::with_stride(&mut actual, rows, cols, stride).unwrap(),
            )
            .unwrap();
        #[cfg(feature = "sme2-gemm")]
        let expected_acceleration = first.is_finite()
            && blas_rust::sme::Sme::detect().is_some_and(|sme| sme.supports_f32_packed_rhs());
        #[cfg(not(feature = "sme2-gemm"))]
        let expected_acceleration = false;
        assert_eq!(accelerated, expected_acceleration);
        assert_eq!(actual, expected);
    }
}

fn check_left_f64_triangular_tiles(rows: usize, cols: usize, stride: usize) {
    let pad = 123.0;
    for triangle in [Triangle::Upper, Triangle::Lower] {
        for diagonal in [Diagonal::Unit, Diagonal::NonUnit] {
            let mut a = vec![f64::NAN; rows * rows];
            for i in 0..rows {
                for j in 0..rows {
                    if i == j && diagonal == Diagonal::NonUnit {
                        a[i * rows + j] = 2.0;
                    } else if (i < j && triangle == Triangle::Upper)
                        || (i > j && triangle == Triangle::Lower)
                    {
                        a[i * rows + j] = ((i + j + 1) % 7) as f64 / 512.0;
                    }
                }
            }
            let mut original = vec![pad; rows * stride];
            for i in 0..rows {
                for j in 0..cols {
                    original[i * stride + j] = ((i * cols + j) % 37) as f64 / 8.0;
                }
            }
            let view = matrix(&a, rows, rows);
            let mut got = original.clone();
            trmm(
                0.5,
                view,
                Transpose::None,
                Side::Left,
                triangle,
                diagonal,
                MatrixMut::with_stride(&mut got, rows, cols, stride).unwrap(),
            )
            .unwrap();
            let mut expected = original.clone();
            for i in 0..rows {
                let factor = if diagonal == Diagonal::Unit { 1.0 } else { 2.0 };
                let peers = if triangle == Triangle::Upper {
                    i + 1..rows
                } else {
                    0..i
                };
                for j in 0..cols {
                    let mut v = factor * original[i * stride + j];
                    for p in peers.clone() {
                        v += a[i * rows + p] * original[p * stride + j];
                    }
                    expected[i * stride + j] = 0.5 * v;
                }
            }
            assert_eq!(got, expected);
            trsm(
                2.0,
                view,
                Transpose::None,
                Side::Left,
                triangle,
                diagonal,
                MatrixMut::with_stride(&mut got, rows, cols, stride).unwrap(),
            )
            .unwrap();
            assert_eq!(got, original);
        }
    }
}

#[test]
fn workspace_triangular_solve_handles_odd_order_and_padding() {
    for (rhs, stride, alpha, op) in [
        (32, 35, 2., N),
        (9, 14, 1., N),
        (16, 16, 1., N),
        (16, 19, 1., N),
        (16, 16, 2., N),
        (16, 19, 1., T),
        (73, 76, 1., N),
        (73, 76, 1., T),
        (73, 76, 2., N),
    ] {
        check_workspace_triangular_solve(rhs, stride, alpha, op);
    }
}

fn check_workspace_triangular_solve(rhs: usize, stride: usize, alpha: f64, op: Transpose) {
    let n = 197;
    for triangle in [Triangle::Upper, Triangle::Lower] {
        for diagonal in [Diagonal::Unit, Diagonal::NonUnit] {
            let mut a = vec![f64::NAN; (n - 1) * (n + 3) + n];
            for i in 0..n {
                let row = &mut a[i * (n + 3)..][..n];
                if diagonal == Diagonal::NonUnit {
                    row[i] = if i % 3 == 0 { -2. } else { 2. };
                }
                let range = if triangle == Triangle::Upper {
                    i + 1..n
                } else {
                    0..i
                };
                for j in range {
                    row[j] = ((i + j + 1) % 7) as f64 / 1024.;
                }
            }
            let view = MatrixRef::with_stride(&a, n, n, n + 3).unwrap();
            let mut expected = vec![123.; (n - 1) * stride + rhs];
            for (i, row) in expected.chunks_mut(stride).enumerate() {
                for (j, entry) in row[..rhs].iter_mut().enumerate() {
                    *entry = ((i * rhs + j) % 37) as f64 / 8.;
                }
            }
            let mut output = expected.clone();
            trmm(
                1. / alpha,
                view,
                op,
                Side::Left,
                triangle,
                diagonal,
                MatrixMut::with_stride(&mut output, n, rhs, stride).unwrap(),
            )
            .unwrap();
            let accelerated = blas_rust::GemmWorkspace::new()
                .trsm(
                    alpha,
                    view,
                    op,
                    Side::Left,
                    triangle,
                    diagonal,
                    MatrixMut::with_stride(&mut output, n, rhs, stride).unwrap(),
                )
                .unwrap();
            if (9..=16).contains(&rhs) {
                #[cfg(feature = "sme2-gemm")]
                let expected_acceleration = op == N
                    && alpha == 1.
                    && blas_rust::sme::Sme::detect().is_some_and(|sme| sme.supports_f64_gemm());
                #[cfg(not(feature = "sme2-gemm"))]
                let expected_acceleration = false;
                assert_eq!(accelerated, expected_acceleration);
            }
            for (actual, expected) in output.iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
    }
}

#[cfg(feature = "sme2-gemm")]
#[test]
fn narrow_sme_triangular_solve_falls_back_for_extreme_diagonal() {
    let (n, rhs) = (129, 16);
    for diagonal in [f64::MIN_POSITIVE / 2., f64::MAX] {
        let mut a = vec![0.; n * n];
        for i in 0..n {
            a[i * n + i] = if i == 0 { diagonal } else { 1. };
        }
        let mut b = vec![3.; n * rhs];
        b[..rhs].fill(diagonal);
        let used_sme = blas_rust::GemmWorkspace::new()
            .trsm(
                1.,
                matrix(&a, n, n),
                N,
                Side::Left,
                Triangle::Lower,
                Diagonal::NonUnit,
                output(&mut b, n, rhs),
            )
            .unwrap();
        assert!(!used_sme);
        assert_eq!(b[..rhs], [1.; 16]);
        assert!(b[rhs..].iter().all(|&v| v == 3.));
    }
}

#[test]
fn right_f64_triangular_rhs_transpose_handles_partial_panel() {
    let (rows, n, stride) = (35, 33, 36);
    for triangle in [Triangle::Upper, Triangle::Lower] {
        let mut a = vec![f64::NAN; n * n];
        for p in 0..n {
            for j in 0..n {
                if (p < j && triangle == Triangle::Upper) || (p > j && triangle == Triangle::Lower)
                {
                    a[p * n + j] = ((p + j + 1) % 5) as f64 / 128.;
                }
            }
        }
        let a = matrix(&a, n, n);
        let mut original = vec![93.; rows * stride];
        for (i, row) in original.chunks_exact_mut(stride).enumerate() {
            for (j, v) in row[..n].iter_mut().enumerate() {
                *v = ((i + j) % 17) as f64 / 16.;
            }
        }
        let mut b = original.clone();
        trmm(
            0.5,
            a,
            N,
            Side::Right,
            triangle,
            Diagonal::Unit,
            MatrixMut::with_stride(&mut b, rows, n, stride).unwrap(),
        )
        .unwrap();
        for i in 0..rows {
            for j in 0..n {
                let input = &original[i * stride..][..n];
                let peers = if triangle == Triangle::Upper {
                    0..j
                } else {
                    j + 1..n
                };
                let want = peers.fold(input[j], |acc, p| acc + input[p] * a[(p, j)]);
                assert_eq!(b[i * stride + j], want * 0.5);
            }
            assert_eq!(&b[i * stride + n..(i + 1) * stride], &[93.; 3]);
        }
        trsm(
            2.0,
            a,
            N,
            Side::Right,
            triangle,
            Diagonal::Unit,
            MatrixMut::with_stride(&mut b, rows, n, stride).unwrap(),
        )
        .unwrap();
        assert_eq!(b, original);
    }
}

#[test]
fn packed_herk_preserves_the_other_triangle_and_padded_partial_tiles() {
    let (n, k) = (131, 67);
    let stride = n + 3;
    let a: Vec<_> = (0..n * k)
        .map(|i| Complex64::new((i % 7) as f64 - 3., (i % 5) as f64 - 2.))
        .collect();
    let a = matrix(&a, n, k);
    let seed = Complex64::new(12., 14.);
    for triangle in [Triangle::Lower, Triangle::Upper] {
        let mut c = vec![seed; n * stride];
        herk(
            0.5,
            a,
            N,
            triangle,
            -0.25,
            MatrixMut::with_stride(&mut c, n, n, stride).unwrap(),
        )
        .unwrap();
        for (i, row) in c.chunks_exact(stride).enumerate() {
            for (j, &actual) in row[..n].iter().enumerate() {
                let expected = if (triangle == Triangle::Lower && j <= i)
                    || (triangle == Triangle::Upper && i <= j)
                {
                    let sum = (0..k).fold(Complex64::new(0., 0.), |sum, p| {
                        sum + a[(i, p)] * a[(j, p)].conj()
                    });
                    let init = if i == j {
                        Complex64::new(seed.re, 0.)
                    } else {
                        seed
                    };
                    sum * Complex64::new(0.5, 0.) - init * Complex64::new(0.25, 0.)
                } else {
                    seed
                };
                assert_eq!(actual, expected);
            }
            assert_eq!(row[n..], [seed; 3]);
        }
    }
}

#[test]
fn workspace_syrk_preserves_the_other_triangle_and_padding() {
    use blas_rust::GemmWorkspace;
    let (n, k, stride) = (259, 129, 262);
    let a = vec![2.0_f64; n * k];
    let a = MatrixRef::new(&a, n, k).unwrap();
    let mut workspace = GemmWorkspace::new();
    for triangle in [Triangle::Upper, Triangle::Lower] {
        let mut c = vec![f64::NAN; n * stride];
        workspace
            .syrk(
                0.5,
                a,
                Transpose::None,
                triangle,
                0.,
                MatrixMut::with_stride(&mut c, n, n, stride).unwrap(),
            )
            .unwrap();
        for (i, row) in c.chunks_exact(stride).enumerate() {
            for (j, &value) in row.iter().enumerate() {
                if j < n
                    && if triangle == Triangle::Upper {
                        i <= j
                    } else {
                        i >= j
                    }
                {
                    assert_eq!(value, 2. * k as f64);
                } else {
                    assert!(value.is_nan());
                }
            }
        }
    }
}

#[test]
fn portable_syrk_splits_odd_lower_triangle_and_applies_beta_once() {
    let (n, k, stride) = (259, 128, 262);
    let mut a = vec![f64::NAN; n * (k + 1)];
    for (i, row) in a.chunks_exact_mut(k + 1).enumerate() {
        row[..k].fill(i as f64 + 1.);
    }
    let mut c = vec![7.; n * stride];
    blas_rust::GemmWorkspace::portable()
        .syrk(
            -0.5,
            MatrixRef::with_stride(&a, n, k, k + 1).unwrap(),
            N,
            Triangle::Lower,
            2.,
            MatrixMut::with_stride(&mut c, n, n, stride).unwrap(),
        )
        .unwrap();
    for (i, row) in c.chunks_exact(stride).enumerate() {
        for (j, &value) in row[..=i].iter().enumerate() {
            assert_eq!(value, 14. - 0.5 * (k * (i + 1) * (j + 1)) as f64);
        }
        assert!(row[i + 1..].iter().all(|&value| value == 7.));
    }
}

#[test]
fn narrow_transposed_syrk_preserves_padding_and_applies_beta() {
    let (n, k, lda, ldc) = (32, 81, 35, 37);
    let mut input = vec![f64::NAN; k * lda];
    for (p, row) in input.chunks_exact_mut(lda).enumerate() {
        for (i, value) in row[..n].iter_mut().enumerate() {
            *value = ((3 * p + 5 * i) % 11) as f64 - 5.;
        }
    }
    let a = MatrixRef::with_stride(&input, k, n, lda).unwrap();
    let mut workspace = blas_rust::GemmWorkspace::new();
    for triangle in [Triangle::Upper, Triangle::Lower] {
        let mut output = vec![17.; n * ldc];
        workspace
            .syrk(
                0.5,
                a,
                T,
                triangle,
                -0.25,
                MatrixMut::with_stride(&mut output, n, n, ldc).unwrap(),
            )
            .unwrap();
        for (i, row) in output.chunks_exact(ldc).enumerate() {
            for (j, &actual) in row.iter().enumerate() {
                let selected = j < n
                    && match triangle {
                        Triangle::Upper => i <= j,
                        Triangle::Lower => j <= i,
                    };
                let expected = if selected {
                    let product: f64 = (0..k).map(|p| a[(p, i)] * a[(p, j)]).sum();
                    0.5 * product - 0.25 * 17.
                } else {
                    17.
                };
                assert_eq!(actual, expected, "{triangle:?} ({i}, {j})");
            }
        }
    }
}

#[test]
fn workspace_single_precision_syrk_handles_partial_tiles() {
    let (n, k, ldc) = (99, 53, 103);
    let a: Vec<_> = (0..k * n).map(|i| (i % 13) as f32 - 6.).collect();
    let a = matrix(&a, k, n);
    let mut workspace = blas_rust::GemmWorkspace::new();
    for triangle in [Triangle::Upper, Triangle::Lower] {
        let mut output = vec![f32::NAN; n * ldc];
        let used = workspace
            .syrk(
                0.25,
                a,
                T,
                triangle,
                0.,
                MatrixMut::with_stride(&mut output, n, n, ldc).unwrap(),
            )
            .unwrap();
        #[cfg(feature = "sme2-gemm")]
        assert_eq!(
            used,
            blas_rust::sme::Sme::detect().is_some_and(|sme| sme.supports_cgemm())
        );
        #[cfg(not(feature = "sme2-gemm"))]
        assert!(!used);
        for (i, row) in output.chunks_exact(ldc).enumerate() {
            for (j, &actual) in row.iter().enumerate() {
                let selected = j < n
                    && match triangle {
                        Triangle::Upper => i <= j,
                        Triangle::Lower => j <= i,
                    };
                if selected {
                    let expected: f32 = (0..k).map(|p| a[(p, i)] * a[(p, j)]).sum();
                    assert_eq!(actual, 0.25 * expected);
                } else {
                    assert!(actual.is_nan());
                }
            }
        }
    }
}

#[test]
fn workspace_rank_2k_combines_conjugate_products_and_preserves_padding() {
    let (n, k, ldc) = (65, 67, 68);
    let inputs = |f, g| {
        (0..k * n)
            .map(|i| Complex64::new((i % f) as f64 - 3., (i % g) as f64 - 2.))
            .collect::<Vec<_>>()
    };
    let (a, b) = (inputs(7, 5), inputs(11, 3));
    let (a, b) = (matrix(&a, k, n), matrix(&b, k, n));
    let alpha = Complex64::new(0.5, -0.75);
    let seed = Complex64::new(12., 14.);
    let mut workspace = blas_rust::GemmWorkspace::new();
    for triangle in [Triangle::Lower, Triangle::Upper] {
        let mut output = vec![seed; n * ldc];
        workspace
            .her2k(
                alpha,
                a,
                b,
                H,
                triangle,
                0.25,
                MatrixMut::with_stride(&mut output, n, n, ldc).unwrap(),
            )
            .unwrap();
        for (i, row) in output.chunks_exact(ldc).enumerate() {
            for (j, &actual) in row.iter().enumerate() {
                let selected = j < n
                    && match triangle {
                        Triangle::Upper => i <= j,
                        Triangle::Lower => j <= i,
                    };
                let expected = if selected {
                    let zero = Complex64::new(0., 0.);
                    let ab = (0..k).fold(zero, |sum, p| sum + a[(p, i)].conj() * b[(p, j)]);
                    let ba = (0..k).fold(zero, |sum, p| sum + b[(p, i)].conj() * a[(p, j)]);
                    let value = alpha * ab + alpha.conj() * ba;
                    Complex64::new(value.re + 3., if i == j { 0. } else { value.im + 3.5 })
                } else {
                    seed
                };
                assert_eq!(actual, expected, "{triangle:?} ({i}, {j})");
            }
        }
    }
}

#[test]
fn workspace_complex_rank_k_handles_padded_operands_and_triangle_tails() {
    use blas_rust::GemmWorkspace;

    let (n, k) = (75, 67);
    let mut workspace = GemmWorkspace::new();
    let seed = Complex64::new(12., 14.);
    let stride = n + 3;
    for op in [N, T, H] {
        let (rows, cols) = if op == N { (n, k) } else { (k, n) };
        let input_stride = cols + 2;
        let mut input = vec![Complex64::new(f64::NAN, f64::NAN); rows * input_stride];
        for (i, row) in input.chunks_exact_mut(input_stride).enumerate() {
            for (j, value) in row[..cols].iter_mut().enumerate() {
                *value =
                    Complex64::new(((i + 3 * j) % 7) as f64 - 3., ((2 * i + j) % 5) as f64 - 2.);
            }
        }
        let a = MatrixRef::with_stride(&input, rows, cols, input_stride).unwrap();
        let read = |i, p| match op {
            N => a[(i, p)],
            T => a[(p, i)],
            H => a[(p, i)].conj(),
        };
        for triangle in [Triangle::Upper, Triangle::Lower] {
            for hermitian in [false, true] {
                let alpha = if hermitian {
                    Complex64::new(0.5, 0.)
                } else {
                    Complex64::new(0.5, -0.25)
                };
                let beta = if hermitian {
                    Complex64::new(-0.25, 0.)
                } else {
                    Complex64::new(-0.25, 0.125)
                };
                let mut c = vec![seed; n * stride];
                let out = MatrixMut::with_stride(&mut c, n, n, stride).unwrap();
                let used_sme = if hermitian {
                    workspace.herk(alpha.re, a, op, triangle, beta.re, out)
                } else {
                    workspace.syrk(alpha, a, op, triangle, beta, out)
                }
                .unwrap();
                #[cfg(feature = "sme2-gemm")]
                assert_eq!(
                    used_sme,
                    blas_rust::sme::Sme::detect().is_some_and(|sme| sme.supports_f64_gemm())
                );
                #[cfg(not(feature = "sme2-gemm"))]
                assert!(!used_sme);
                for (i, row) in c.chunks_exact(stride).enumerate() {
                    for (j, &actual) in row[..n].iter().enumerate() {
                        let selected = match triangle {
                            Triangle::Upper => i <= j,
                            Triangle::Lower => i >= j,
                        };
                        let expected = if selected {
                            let sum = (0..k).fold(Complex64::new(0., 0.), |sum, p| {
                                let right = read(j, p);
                                sum + read(i, p) * if hermitian { right.conj() } else { right }
                            });
                            let result = alpha * sum + beta * seed;
                            if hermitian && i == j {
                                Complex64::new(result.re, 0.)
                            } else {
                                result
                            }
                        } else {
                            seed
                        };
                        assert_eq!(actual, expected, "{op:?} {triangle:?} ({i}, {j})");
                    }
                    assert_eq!(row[n..], [seed; 3]);
                }
            }
        }
    }
}

#[test]
fn workspace_complex_rank_k_uses_portable_cancellation_for_extreme_values() {
    use blas_rust::GemmWorkspace;

    let n = 64;
    let zero = Complex64::new(0., 0.);
    let seed = Complex64::new(f64::NAN, f64::NAN);
    let value = (f64::MAX / 16.).sqrt();
    let mut a = vec![zero; n * n];
    a[0] = Complex64::new(value, value);
    a[1] = Complex64::new(value, -value);
    let mut c = vec![seed; n * n];
    let used_sme = GemmWorkspace::new()
        .syrk(
            Complex64::new(1., 0.),
            matrix(&a, n, n),
            N,
            Triangle::Upper,
            zero,
            output(&mut c, n, n),
        )
        .unwrap();
    assert!(!used_sme);
    for (i, row) in c.chunks_exact(n).enumerate() {
        assert!(row[..i]
            .iter()
            .all(|value| value.re.is_nan() && value.im.is_nan()));
        assert!(row[i..].iter().all(|value| *value == zero));
    }
}

#[cfg(feature = "sme2-gemm")]
#[test]
fn unscaled_f64_strided_prefetch_preserves_depth_and_output_tails() {
    use blas_rust::{sme::Sme, GemmBackend, GemmWorkspace};

    if !Sme::detect().is_some_and(|sme| sme.supports_f64_gemm()) {
        return;
    }
    let (m, n, ldb, ldc) = (49, 131, 1027, 137);
    let mut native = GemmWorkspace::new();
    let mut portable = GemmWorkspace::portable();
    for k in 1024..1028 {
        let lda = k + 3;
        let mut a = vec![f64::NAN; (m - 1) * lda + k];
        let mut b = vec![f64::NAN; (k - 1) * ldb + n];
        for (i, row) in a.chunks_mut(lda).enumerate() {
            for (p, item) in row[..k].iter_mut().enumerate() {
                *item = ((i + p) % 13) as f64 - 6.;
            }
        }
        for (p, row) in b.chunks_mut(ldb).enumerate() {
            for (j, item) in row[..n].iter_mut().enumerate() {
                *item = ((p + 3 * j) % 11) as f64 - 5.;
            }
        }
        let a = MatrixRef::with_stride(&a, m, k, lda).unwrap();
        let b = MatrixRef::with_stride(&b, k, n, ldb).unwrap();
        let mut got = vec![89.; (m - 1) * ldc + n];
        for row in got.chunks_mut(ldc) {
            row[..n].fill(f64::NAN);
        }
        let mut expected = got.clone();
        assert_eq!(
            native
                .mul_mat_into(a, b, MatrixMut::with_stride(&mut got, m, n, ldc).unwrap())
                .unwrap(),
            GemmBackend::Sme
        );
        portable
            .mul_mat_into(
                a,
                b,
                MatrixMut::with_stride(&mut expected, m, n, ldc).unwrap(),
            )
            .unwrap();
        assert_eq!(got, expected);
    }
}
