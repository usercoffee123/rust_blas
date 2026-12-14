#![cfg(feature = "metal")]

use blas_rust::{
    GemmOptions, MatrixMut, MatrixRef, MetalGemmBackend, MetalWorkspace, OperationError, Transpose,
};

fn test_workspace() -> Option<MetalWorkspace> {
    let workspace = MetalWorkspace::new();
    if workspace.is_available() {
        return Some(workspace);
    }
    assert!(
        std::env::var_os("BLAS_REQUIRE_METAL").is_none(),
        "Metal device required"
    );
    None
}

#[test]
fn small_jobs_use_the_cpu_and_validate_before_writing() {
    let mut workspace = MetalWorkspace::new();
    let a = MatrixRef::new(&[1.0_f32, 2., 3., 4.], 2, 2).unwrap();
    let b = MatrixRef::new(&[2., 0., 0., 3.], 2, 2).unwrap();
    let mut c = [f32::NAN; 4];
    let backend = workspace.mul_mat_into(a, b, &mut c).unwrap();
    assert!(matches!(backend, MetalGemmBackend::Cpu(_)));
    assert_eq!(c, [2., 6., 6., 12.]);

    let output = MatrixMut::new(&mut c, 1, 4).unwrap();
    let err = workspace.mul_mat_into(a, b, output).unwrap_err();
    assert_eq!(
        err,
        OperationError::OutputShape {
            expected: (2, 2),
            actual: (1, 4),
        }
    );
    assert_eq!(c, [2., 6., 6., 12.]);

    let zero_k_a = MatrixRef::new(&[], 2, 0).unwrap();
    let zero_k_b = MatrixRef::new(&[], 0, 2).unwrap();
    assert!(matches!(
        workspace.mul_mat_into(zero_k_a, zero_k_b, &mut c).unwrap(),
        MetalGemmBackend::Cpu(_)
    ));
    assert_eq!(c, [0.; 4]);
}

#[test]
fn high_work_thin_gemm_uses_metal_when_sme_cannot() {
    let Some(mut workspace) = test_workspace() else {
        return;
    };

    // The shape is right at the portable-work cutoff. Output padding
    // prevents the contiguous SME fallback, even on an SME-capable host.
    let (m, n, k) = (16, 1024, 2048);
    let a = vec![1.; m * k];
    let b = vec![1.; k * n];
    let stride = n + 1;
    let mut c = vec![f32::NAN; m * stride];
    let backend = workspace
        .mul_mat_into(
            MatrixRef::new(&a, m, k).unwrap(),
            MatrixRef::new(&b, k, n).unwrap(),
            MatrixMut::with_stride(&mut c, m, n, stride).unwrap(),
        )
        .unwrap();
    assert_eq!(backend, MetalGemmBackend::Metal);
    for row in c.chunks_exact(stride) {
        assert!(row[..n].iter().all(|&value| value == k as f32));
        assert!(row[n].is_nan());
    }
}

#[test]
fn prepared_deep_wide_gemm_keeps_b_and_reads_each_new_a() {
    let Some(mut workspace) = test_workspace() else {
        return;
    };

    let (m, n, k) = (64, 4096, 2048);
    let b = vec![0.5_f32; k * n];
    let rhs = workspace.prepare_rhs(MatrixRef::new(&b, k, n).unwrap());
    let mut a = vec![1.; m * k];
    let mut out = vec![f32::NAN; m * n];
    for value in [1., 2.] {
        a.fill(value);
        let backend = workspace
            .mul_mat_into_prepared_rhs(MatrixRef::new(&a, m, k).unwrap(), &rhs, &mut out)
            .unwrap();
        assert_eq!(backend, MetalGemmBackend::Metal);
        assert!(out.iter().all(|&entry| entry == value * 0.5 * k as f32));
    }
}

#[test]
fn gpu_respects_transpose_alpha_beta_and_padded_rows() {
    if test_workspace().is_none() {
        return;
    }
    let mut workspace = MetalWorkspace::with_cpu_fallback(blas_rust::GemmWorkspace::portable());

    // Use a portable fallback to exercise GPU accumulation and layout handling.
    let (m, n, k) = (256, 263, 261);
    let (lda, ldb, ldc) = (m + 3, k + 5, n + 7);
    let mut a = vec![f32::NAN; k * lda];
    let mut b = vec![f32::NAN; n * ldb];
    for (p, row) in a.chunks_exact_mut(lda).enumerate() {
        for (i, x) in row[..m].iter_mut().enumerate() {
            *x = (i % 3 + 1) as f32 * if p % 2 == 0 { 1. } else { -1. };
        }
    }
    for (j, row) in b.chunks_exact_mut(ldb).enumerate() {
        for (p, x) in row[..k].iter_mut().enumerate() {
            *x = (j % 5 + 1) as f32 * if p % 2 == 0 { 1. } else { -1. };
        }
    }
    let a = MatrixRef::with_stride(&a, k, m, lda).unwrap();
    let b = MatrixRef::with_stride(&b, n, k, ldb).unwrap();

    let mut out = vec![f32::NAN; m * ldc];
    let options = GemmOptions {
        op_a: Transpose::Transpose,
        op_b: Transpose::Transpose,
        alpha: 0.5,
        beta: 0.,
    };
    let bad = MatrixMut::with_stride(&mut out, m - 1, n, ldc).unwrap();
    assert_eq!(
        workspace.mul_mat_into_with(a, b, bad, options),
        Err(OperationError::OutputShape {
            expected: (m, n),
            actual: (m - 1, n),
        })
    );
    assert!(out.iter().all(|v| v.is_nan()));

    let prepared = workspace.prepare_rhs(b);
    for (beta, reuse_b) in [(-0.25, false), (0., false), (-0.25, true), (0., true)] {
        for row in out.chunks_exact_mut(ldc) {
            row[..n].fill(if beta == 0. { f32::NAN } else { 3. });
        }
        let output = MatrixMut::with_stride(&mut out, m, n, ldc).unwrap();
        let options = GemmOptions { beta, ..options };
        let backend = if reuse_b {
            workspace.mul_mat_into_with_prepared_rhs(a, &prepared, output, options)
        } else {
            workspace.mul_mat_into_with(a, b, output, options)
        }
        .unwrap();
        assert_eq!(backend, MetalGemmBackend::Metal);
        for (i, row) in out.chunks_exact(ldc).enumerate() {
            for (j, &v) in row[..n].iter().enumerate() {
                let expected = 0.5 * (k * (i % 3 + 1) * (j % 5 + 1)) as f32 + beta * 3.;
                assert!((v - expected).abs() < 1e-3, "({i},{j}) {v} != {expected}");
            }
            assert!(row[n..].iter().all(|value| value.is_nan()));
        }
    }

    let backend = workspace
        .mul_mat_into_with(
            a,
            b,
            MatrixMut::with_stride(&mut out, m, n, ldc).unwrap(),
            GemmOptions {
                alpha: 0.,
                ..options
            },
        )
        .unwrap();
    assert!(matches!(backend, MetalGemmBackend::Cpu(_)));
    for row in out.chunks_exact(ldc) {
        assert!(row[..n].iter().all(|&value| value == 0.));
        assert!(row[n..].iter().all(|value| value.is_nan()));
    }
}

#[cfg(feature = "sme")]
#[test]
fn transposed_medium_overwrite_uses_sme_with_metal_available() {
    use blas_rust::{sme::Sme, GemmBackend};

    let Some(mut workspace) = test_workspace() else {
        return;
    };
    if Sme::detect().is_none() {
        return;
    }
    let size = 512;
    let a = vec![1.0_f32; size * size];
    let a = MatrixRef::new(&a, size, size).unwrap();
    let mut output = vec![f32::NAN; size * size];
    let backend = workspace
        .mul_mat_into_with(
            a,
            a,
            &mut output,
            GemmOptions {
                op_a: Transpose::Transpose,
                op_b: Transpose::Transpose,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(backend, MetalGemmBackend::Cpu(GemmBackend::Sme));
    assert!(output.iter().all(|&value| value == size as f32));
}
