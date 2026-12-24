#![cfg(feature = "threading")]

use blas_rust::{GemmBackend, GemmOptions, GemmWorkspace, MatrixMut, MatrixRef, Transpose};
use std::num::NonZeroUsize;

#[test]
fn f32_parallel_workspace_reuses_pool_and_accepts_uneven_rows() {
    let (m, n, k) = (273, 192, 192);
    let a: Vec<_> = (0..m * k).map(|i| (i % 13) as f32 - 6.).collect();
    let b: Vec<_> = (0..k * n).map(|i| (i % 11) as f32 - 5.).collect();
    let a = MatrixRef::new(&a, m, k).unwrap();
    let b = MatrixRef::new(&b, k, n).unwrap();
    let mut expected = vec![0.; m * n];
    let mut actual = expected.clone();
    a.mul_mat_into(b, MatrixMut::new(&mut expected, m, n).unwrap())
        .unwrap();
    for mut ws in [GemmWorkspace::portable(), GemmWorkspace::new()] {
        for threads in [2, 4, 4, 1] {
            ws.set_num_threads(NonZeroUsize::new(threads).unwrap())
                .unwrap();
            assert_eq!(ws.num_threads().get(), threads);
            actual.fill(f32::NAN);
            ws.mul_mat_into(a, b, MatrixMut::new(&mut actual, m, n).unwrap())
                .unwrap();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn f32_parallel_applies_beta_once_to_padded_output() {
    let (m, n, k) = (259, 137, 251);
    let (lda, ldb, ldc) = (m + 1, n + 2, n + 3);
    let a: Vec<_> = (0..(k - 1) * lda + m)
        .map(|i| (i % 11) as f32 - 5.)
        .collect();
    let b: Vec<_> = (0..(k - 1) * ldb + n)
        .map(|i| (i % 13) as f32 - 6.)
        .collect();
    let a = MatrixRef::with_stride(&a, k, m, lda).unwrap();
    let b = MatrixRef::with_stride(&b, k, n, ldb).unwrap();
    let options = GemmOptions {
        alpha: 1.5,
        beta: -0.5,
        op_a: Transpose::Transpose,
        op_b: Transpose::None,
    };
    let mut expected = vec![3.; (m - 1) * ldc + n];
    let mut actual = expected.clone();
    let mut workspace = GemmWorkspace::portable();
    workspace
        .set_num_threads(NonZeroUsize::new(4).unwrap())
        .unwrap();
    // Accumulate twice into identical initial values, including row padding.
    for _ in 0..2 {
        a.mul_mat_into_with(
            b,
            MatrixMut::with_stride(&mut expected, m, n, ldc).unwrap(),
            options,
        )
        .unwrap();
        assert_eq!(
            workspace
                .mul_mat_into_with(
                    a,
                    b,
                    MatrixMut::with_stride(&mut actual, m, n, ldc).unwrap(),
                    options,
                )
                .unwrap(),
            GemmBackend::Portable
        );
    }
    assert_eq!(actual, expected);
    assert!(actual
        .chunks(ldc)
        .all(|row| row[n..].iter().all(|&x| x == 3.)));
}

#[test]
fn f64_parallel_handles_transposed_padded_views_and_beta() {
    let (m, n, k) = (259, 137, 251);
    let (lda, ldb, ldc) = (m + 1, k + 2, n + 3);
    // No padding after the last row. The worker split must not assume it exists.
    let a: Vec<_> = (0..(k - 1) * lda + m)
        .map(|i| (i % 11) as f64 - 5.)
        .collect();
    let b: Vec<_> = (0..(n - 1) * ldb + k)
        .map(|i| (i % 13) as f64 - 6.)
        .collect();
    let a = MatrixRef::with_stride(&a, k, m, lda).unwrap();
    let b = MatrixRef::with_stride(&b, n, k, ldb).unwrap();
    let op = GemmOptions {
        alpha: 1.5,
        beta: -0.5,
        op_a: Transpose::Transpose,
        op_b: Transpose::Transpose,
    };
    let mut expected = vec![3.; (m - 1) * ldc + n];
    let mut actual = expected.clone();
    a.mul_mat_into_with(
        b,
        MatrixMut::with_stride(&mut expected, m, n, ldc).unwrap(),
        op,
    )
    .unwrap();
    for mut ws in [GemmWorkspace::portable(), GemmWorkspace::new()] {
        ws.set_num_threads(NonZeroUsize::new(4).unwrap()).unwrap();
        actual.fill(3.);
        let backend = ws
            .mul_mat_into_with(
                a,
                b,
                MatrixMut::with_stride(&mut actual, m, n, ldc).unwrap(),
                op,
            )
            .unwrap();
        assert_eq!(actual, expected, "{backend:?}");
        let wrong = MatrixMut::with_stride(&mut actual, m - 1, n, ldc).unwrap();
        assert!(ws.mul_mat_into_with(a, b, wrong, op).is_err());
        assert_eq!(actual, expected);
    }
}

#[test]
fn thread_limit_keeps_tiny_and_empty_products_valid() {
    let mut ws = GemmWorkspace::portable();
    ws.set_num_threads(NonZeroUsize::new(4).unwrap()).unwrap();
    let a = MatrixRef::new(&[], 0, 5).unwrap();
    let b = MatrixRef::new(&[1.0_f32; 10], 5, 2).unwrap();
    let c = MatrixMut::new(&mut [], 0, 2).unwrap();
    assert_eq!(ws.mul_mat_into(a, b, c).unwrap(), GemmBackend::Portable);
}

#[cfg(feature = "sme2-gemm")]
#[test]
fn fp64_native_row_blocks_keep_scaling_and_transpose() {
    if !blas_rust::sme::Sme::detect().is_some_and(|sme| sme.supports_f64_gemm()) {
        return;
    }
    let (m, n, k) = (1057, 97, 1025);
    let (lda, ldb, ldc) = (m + 1, k + 2, n + 3);
    let a: Vec<_> = (0..k * lda).map(|i| (i % 7) as f64 - 3.).collect();
    let b: Vec<_> = (0..n * ldb).map(|i| (i % 11) as f64 - 5.).collect();
    let a = MatrixRef::with_stride(&a, k, m, lda).unwrap();
    let b = MatrixRef::with_stride(&b, n, k, ldb).unwrap();
    let options = GemmOptions {
        alpha: 1.5,
        beta: -0.5,
        op_a: Transpose::Transpose,
        op_b: Transpose::Transpose,
    };
    let mut expected = vec![3.; (m - 1) * ldc + n];
    let mut actual = expected.clone();
    a.mul_mat_into_with(
        b,
        MatrixMut::with_stride(&mut expected, m, n, ldc).unwrap(),
        options,
    )
    .unwrap();
    let mut ws = GemmWorkspace::new();
    assert_eq!(
        ws.mul_mat_into_with(
            a,
            b,
            MatrixMut::with_stride(&mut actual, m, n, ldc).unwrap(),
            options
        )
        .unwrap(),
        GemmBackend::Sme
    );
    assert_eq!(actual, expected);
}

#[cfg(feature = "sme2-gemm")]
#[test]
fn fp64_native_packs_wide_rhs_with_partial_output_tile() {
    use blas_rust::sme::Sme;

    if !Sme::detect().is_some_and(|sme| sme.supports_f64_gemm()) {
        return;
    }
    let (m, n, ldc) = (67, 73, 80);
    let options = GemmOptions {
        alpha: 1.5,
        beta: -0.5,
        ..GemmOptions::default()
    };
    let mut ws = GemmWorkspace::new();
    for (k, ldb) in [(1025, 2048), (2049, 1024)] {
        assert_eq!(
            Sme::recommended_f64_b_scratch_len(n, k, ldb, false),
            Some(k * 32)
        );
        let a: Vec<_> = (0..m * k).map(|i| (i % 7) as f64 - 3.).collect();
        let mut b = vec![f64::NAN; (k - 1) * ldb + n];
        for (p, row) in b.chunks_mut(ldb).enumerate() {
            for (j, value) in row[..n].iter_mut().enumerate() {
                *value = ((p + 3 * j) % 11) as f64 - 5.;
            }
        }
        let a = MatrixRef::new(&a, m, k).unwrap();
        let b = MatrixRef::with_stride(&b, k, n, ldb).unwrap();
        let mut expected = vec![3.; (m - 1) * ldc + n];
        let mut actual = expected.clone();
        a.mul_mat_into_with(
            b,
            MatrixMut::with_stride(&mut expected, m, n, ldc).unwrap(),
            options,
        )
        .unwrap();
        assert_eq!(
            ws.mul_mat_into_with(
                a,
                b,
                MatrixMut::with_stride(&mut actual, m, n, ldc).unwrap(),
                options
            )
            .unwrap(),
            GemmBackend::Sme
        );
        assert_eq!(actual, expected);
    }
}

#[cfg(feature = "sme")]
#[test]
fn pipelined_fp32_handles_partial_row_column_and_depth_tiles() {
    let Some(sme) = blas_rust::sme::Sme::detect() else {
        return;
    };
    let (m, n, k) = (257, 1025, 3073);
    if sme.recommended_b_scratch_len(m, n, k) == 0 {
        return;
    }
    let a: Vec<_> = (0..m * k).map(|i| (i % 7) as f32 - 3.).collect();
    let b: Vec<_> = (0..k * n).map(|i| (i % 11) as f32 - 5.).collect();
    let mut packed_a = vec![0.; m * k];
    let mut packed_b = vec![0.; 2 * k * 96];
    let mut expected = vec![f32::NAN; m * n];
    let mut actual = expected.clone();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    sme.mul_into_with_b_scratch(m, n, k, &a, &b, &mut expected, &mut packed_a, &mut packed_b)
        .unwrap();
    assert!(sme
        .try_mul_pipelined(
            m,
            n,
            k,
            &a,
            &b,
            &mut actual,
            &mut packed_a,
            &mut packed_b,
            &pool,
            true
        )
        .unwrap());
    assert_eq!(actual, expected);
}
