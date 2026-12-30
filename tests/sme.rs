#![cfg(feature = "sme")]

use blas_rust::sme::{ShapeMismatch, Sme};
use blas_rust::{GemmBackend, GemmOptions, GemmWorkspace, MatrixMut, MatrixRef, Transpose};

#[test]
fn transposed_f32_overwrite_preserves_padded_output() {
    if Sme::detect().is_none() {
        return;
    }
    let (m, n, k) = (129, 143, 135);
    let a: Vec<_> = (0..k * m).map(|i| (i % 11) as f32 - 5.).collect();
    let b: Vec<_> = (0..n * k).map(|i| (i % 7) as f32 - 3.).collect();
    let a = MatrixRef::new(&a, k, m).unwrap();
    let b = MatrixRef::new(&b, n, k).unwrap();
    let options = GemmOptions {
        op_a: Transpose::Transpose,
        op_b: Transpose::ConjugateTranspose,
        ..Default::default()
    };
    let stride = n + 3;
    let seed = vec![21.; m * stride];
    let mut expected = seed.clone();
    let expected_out = MatrixMut::with_stride(&mut expected, m, n, stride).unwrap();
    GemmWorkspace::portable()
        .mul_mat_into_with(a, b, expected_out, options)
        .unwrap();

    let mut native = GemmWorkspace::new();
    for mut result in [seed.clone(), seed] {
        let out = MatrixMut::with_stride(&mut result, m, n, stride).unwrap();
        assert_eq!(
            native.mul_mat_into_with(a, b, out, options).unwrap(),
            GemmBackend::Sme
        );
        assert_eq!(result, expected);
    }
}

#[test]
fn deep_sgemm_uses_sme_for_scaled_output() {
    if Sme::detect().is_none() {
        return;
    }
    let (m, n, k) = (1537, 128, 3072);
    let a = vec![1.0_f32; m * k];
    let b = vec![2.; k * n];
    let mut c = vec![3.; m * n];
    let options = GemmOptions {
        alpha: 0.5,
        beta: 2.,
        ..Default::default()
    };
    assert_eq!(
        GemmWorkspace::new()
            .mul_mat_into_with(
                MatrixRef::new(&a, m, k).unwrap(),
                MatrixRef::new(&b, k, n).unwrap(),
                MatrixMut::new(&mut c, m, n).unwrap(),
                options,
            )
            .unwrap(),
        GemmBackend::Sme
    );
    assert!(c.iter().all(|&x| x == k as f32 + 6.));
}

#[test]
fn blocked_sgemm_overwrites_and_accumulates_partial_tiles() {
    let Some(sme) = Sme::detect().filter(Sme::supports_f32_packed_rhs) else {
        return;
    };
    let mut gemm = GemmWorkspace::new();
    for (m, n, k) in [
        (1552, 2064, 1553),
        (1552, 3088, 2053),
        (1568, 3104, 2081),
        (1584, 3120, 2135),
    ] {
        assert!(sme.blocked_f32_scratch_lengths(m, n, k).is_some());
        let left = |i: usize, p: usize| (i % 13 + p % 7) as f32;
        let right = |p: usize, j: usize| (p % 5) as f32 - (j % 3) as f32;
        let a: Vec<_> = (0..m * k).map(|i| left(i / k, i % k)).collect();
        let b: Vec<_> = (0..k * n).map(|i| right(i / n, i % n)).collect();
        let expected: [[f32; 3]; 13] = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..k).map(|p| left(i, p) * right(p, j)).sum())
        });
        let mut c = vec![f32::NAN; m * n];
        for multiplier in [1., 2.] {
            assert_eq!(
                gemm.mul_mat_into_with(
                    MatrixRef::new(&a, m, k).unwrap(),
                    MatrixRef::new(&b, k, n).unwrap(),
                    MatrixMut::new(&mut c, m, n).unwrap(),
                    GemmOptions {
                        beta: multiplier - 1.,
                        ..Default::default()
                    },
                )
                .unwrap(),
                GemmBackend::Sme
            );
            for (i, row) in c.chunks_exact(n).enumerate() {
                for (j, &entry) in row.iter().enumerate() {
                    assert_eq!(entry, multiplier * expected[i % 13][j % 3]);
                }
            }
        }
    }
}

#[test]
fn checked_sme_multiply() {
    let Some(sme) = Sme::detect() else {
        assert!(
            !cfg!(all(target_arch = "aarch64", target_os = "macos"))
                || std::env::var_os("BLAS_REQUIRE_SME").is_none(),
            "SME support was required but is unavailable"
        );
        return;
    };
    let a = [1., 2., 3., 4., 5., 6.];
    let b = [7., 8., 9., 10., 11., 12.];
    let mut c = [f32::NAN; 4];
    let mut scratch = [0.; 6];
    sme.mul_into(2, 2, 3, &a, &b, &mut c, &mut scratch).unwrap();
    assert_eq!(c, [58., 64., 139., 154.]);

    assert_eq!(
        sme.mul_into(2, 2, 3, &a, &b, &mut c, &mut []),
        Err(ShapeMismatch)
    );
    assert_eq!(
        sme.mul_into(usize::MAX, 2, 3, &a, &b, &mut c, &mut scratch),
        Err(ShapeMismatch)
    );
    assert_eq!(c, [58., 64., 139., 154.]);

    assert!(matches!(sme.pack_a(2, 3, &a, &mut []), Err(ShapeMismatch)));
    let packed = sme.pack_a(2, 3, &a, &mut scratch).unwrap();
    sme.mul_packed_into(2, &packed, &b, &mut c).unwrap();
    assert_eq!(c, [58., 64., 139., 154.]);
    assert_eq!(
        sme.mul_packed_into(2, &packed, &b[..5], &mut c),
        Err(ShapeMismatch)
    );
    assert_eq!(c, [58., 64., 139., 154.]);
    let mut d = [f32::NAN; 2];
    sme.mul_packed_into(1, &packed, &[1., 0., 1.], &mut d)
        .unwrap();
    assert_eq!(d, [4., 10.]);

    sme.mul_into(2, 2, 0, &[], &[], &mut c, &mut []).unwrap();
    assert_eq!(c, [0.; 4]);
}

#[test]
fn sme_panel_and_rectangular_edges() {
    let Some(sme) = Sme::detect() else {
        return;
    };
    for (m, n, k) in [
        (4, 4, 4),
        (8, 8, 8),
        (8, 65, 11),
        (65, 8, 11),
        (33, 65, 35),
        (63, 65, 67),
        (64, 64, 65),
        (64, 65, 65),
        (65, 64, 65),
        (100, 113, 95),
    ] {
        let a: Vec<_> = (0..m * k).map(|i| (i % 11) as f32 - 5.).collect();
        let b: Vec<_> = (0..k * n).map(|i| (i % 7) as f32 - 3.).collect();
        let mut scratch = vec![f32::NAN; m * k];
        let mut output = vec![f32::NAN; m * n + 2];
        output[0] = 101.;
        output[m * n + 1] = 202.;
        sme.mul_into(m, n, k, &a, &b, &mut output[1..m * n + 1], &mut scratch)
            .unwrap();
        for i in 0..m {
            for j in 0..n {
                let expected: f32 = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
                assert_eq!(output[1 + i * n + j], expected, "{m}x{n}x{k} at [{i},{j}]");
            }
        }
        assert_eq!((output[0], output[m * n + 1]), (101., 202.));
    }
}

#[test]
fn grouped_sme_matches_original_with_reused_scratch() {
    let Some(sme) = Sme::detect() else {
        return;
    };
    let (m, n, k) = (1537, 1569, 1537);
    let len = sme.recommended_b_scratch_len(m, n, k);
    if len == 0 {
        return;
    }
    assert!(len <= 8 * 1024 * 1024 / size_of::<f32>());
    assert_eq!(sme.recommended_b_scratch_len(32, n, k), 0);
    assert_eq!(sme.recommended_b_scratch_len(m, n, usize::MAX), 0);
    let a: Vec<_> = (0..m * k).map(|i| (i % 11) as f32 - 5.).collect();
    let b: Vec<_> = (0..k * n).map(|i| (i % 7) as f32 - 3.).collect();
    let mut a_scratch = vec![0.; m * k];
    let packed = sme.pack_a(m, k, &a, &mut a_scratch).unwrap();
    let mut original = vec![f32::NAN; m * n];
    sme.mul_packed_into_with_b_scratch(n, &packed, &b, &mut original, &mut [])
        .unwrap();
    let mut output = vec![f32::NAN; m * n + 2];
    output[0] = 123.;
    output[m * n + 1] = 456.;
    let mut b_scratch = vec![f32::NAN; len + 2];
    b_scratch[0] = 789.;
    b_scratch[len + 1] = 987.;
    for capacity in [k * 63, len] {
        sme.mul_packed_into_with_b_scratch(
            n,
            &packed,
            &b,
            &mut output[1..m * n + 1],
            &mut b_scratch[1..capacity + 1],
        )
        .unwrap();
        assert!(output[1..m * n + 1]
            .iter()
            .zip(&original)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!((output[0], output[m * n + 1]), (123., 456.));
        assert_eq!((b_scratch[0], b_scratch[len + 1]), (789., 987.));
    }
    sme.mul_packed_into(n, &packed, &b, &mut output[1..m * n + 1])
        .unwrap();
    assert_eq!(output[1..m * n + 1], original);
    use blas_rust::{GemmBackend, GemmWorkspace, MatrixMut, MatrixRef};
    let mut workspace = GemmWorkspace::new();
    for _ in 0..2 {
        let backend = workspace
            .mul_mat_into(
                MatrixRef::new(&a, m, k).unwrap(),
                MatrixRef::new(&b, k, n).unwrap(),
                MatrixMut::new(&mut output[1..m * n + 1], m, n).unwrap(),
            )
            .unwrap();
        assert_eq!(backend, GemmBackend::Sme);
        assert_eq!(output[1..m * n + 1], original);
    }
}

#[test]
fn narrow_sme_gemm_preserves_depth_order_and_output_bounds() {
    let Some(sme) = Sme::detect() else {
        return;
    };
    for (m, n, k) in [(512, 7, 1088), (576, 16, 256)] {
        let a: Vec<_> = (0..m * k).map(|i| ((i % 13) as f32 - 6.) / 17.).collect();
        let b: Vec<_> = (0..k * n).map(|i| ((i % 11) as f32 - 5.) / 19.).collect();
        let mut output = vec![f32::NAN; m * n + 2];
        output[0] = 123.;
        output[m * n + 1] = 456.;
        let mut a_scratch = vec![0.; m * k];
        sme.mul_into(m, n, k, &a, &b, &mut output[1..m * n + 1], &mut a_scratch)
            .unwrap();
        for (row, actual) in output[1..m * n + 1].chunks_exact(n).enumerate() {
            for (col, &actual) in actual.iter().enumerate() {
                let expected =
                    (0..k).fold(0., |sum, p| a[row * k + p].mul_add(b[p * n + col], sum));
                assert_eq!(actual, expected, "{m}x{n}x{k} at [{row},{col}]");
            }
        }
        assert_eq!((output[0], output[m * n + 1]), (123., 456.));
    }
}

#[test]
fn f32_workspace_handles_mixed_transposes_and_scaled_padded_output() {
    use blas_rust::{GemmBackend, GemmOptions, GemmWorkspace, MatrixMut, MatrixRef, Transpose};
    if Sme::detect().is_none() {
        return;
    }
    let (m, n, k) = (129, 131, 133);
    let mut workspace = GemmWorkspace::new();
    for (op_a, op_b) in [
        (Transpose::Transpose, Transpose::None),
        (Transpose::None, Transpose::Transpose),
    ] {
        let (ar, ac) = if op_a == Transpose::None {
            (m, k)
        } else {
            (k, m)
        };
        let (br, bc) = if op_b == Transpose::None {
            (k, n)
        } else {
            (n, k)
        };
        let (lda, ldb, ldc) = (ac + 1, bc + 3, n + 2);
        let mut a = vec![f32::NAN; (ar - 1) * lda + ac];
        let mut b = vec![f32::NAN; (br - 1) * ldb + bc];
        for i in 0..ar {
            a[i * lda..i * lda + ac].fill(2.);
        }
        for i in 0..br {
            b[i * ldb..i * ldb + bc].fill(3.);
        }
        let a = MatrixRef::with_stride(&a, ar, ac, lda).unwrap();
        let b = MatrixRef::with_stride(&b, br, bc, ldb).unwrap();
        for beta in [0., -0.5] {
            let mut c = vec![f32::NAN; m * ldc];
            if beta != 0. {
                for row in c.chunks_exact_mut(ldc) {
                    row[..n].fill(4.);
                }
            }
            let out = MatrixMut::with_stride(&mut c, m, n, ldc).unwrap();
            let route = workspace
                .mul_mat_into_with(
                    a,
                    b,
                    out,
                    GemmOptions {
                        alpha: 0.25,
                        beta,
                        op_a,
                        op_b,
                    },
                )
                .unwrap();
            assert_eq!(route, GemmBackend::Sme);
            let expected = 1.5 * k as f32 + 4. * beta;
            for row in c.chunks_exact(ldc) {
                assert!(row[..n].iter().all(|&value| value == expected));
                assert!(row[n..].iter().all(|value| value.is_nan()));
            }
        }
    }
}
