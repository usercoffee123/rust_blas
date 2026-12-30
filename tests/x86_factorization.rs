#![cfg(all(feature = "x86", target_arch = "x86_64", feature = "threading"))]

use blas_rust::{LinearAlgebraWorkspace, MatrixMut, MatrixRef, Transpose, Triangle};
use std::num::NonZeroUsize;

#[test]
fn lower_factor_updates_disjoint_bands_and_preserves_padding() {
    check_lower_factor(1031, 5);
}

#[test]
fn lower_factor_handles_minimum_parallel_band_width_with_a_tail() {
    // The first 64-column panel leaves 769 rows, just over the parallel
    // cutoff and exactly 96 rows per worker after integer division.
    check_lower_factor(833, 8);
}

fn check_lower_factor(n: usize, workers: usize) {
    // I + v vᵀ is dense with a known Cholesky factor. Odd dimensions force
    // partial panels, and each row ends in sentinel values.
    let stride = n + 5;
    let mut a = vec![f64::NAN; (n - 1) * stride + n];
    let v = |i: usize| ((i % 23) as f64 - 11.) / 128.;
    let mut prefix = vec![1.; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + v(i) * v(i);
        for j in 0..=i {
            a[i * stride + j] = f64::from(i == j) + v(i) * v(j);
        }
    }
    let mut workspace = LinearAlgebraWorkspace::new();
    workspace
        .gemm_workspace()
        .set_num_threads(NonZeroUsize::new(workers).unwrap())
        .unwrap();
    workspace
        .potrf(
            Triangle::Lower,
            MatrixMut::with_stride(&mut a, n, n, stride).unwrap(),
        )
        .unwrap();
    for (i, row) in a.chunks(stride).enumerate() {
        for j in 0..i {
            let expected = v(i) * v(j) / (prefix[j] * prefix[j + 1]).sqrt();
            assert!((row[j] - expected).abs() < 1e-12);
        }
        assert!((row[i] - (prefix[i + 1] / prefix[i]).sqrt()).abs() < 1e-12);
        assert!(row[i + 1..].iter().all(|x| x.is_nan()));
    }
}

#[test]
fn pivoted_lu_handles_swaps_across_the_last_leaf_of_each_panel() {
    let n = 1031;
    let stride = n + 5;
    let mut a = vec![f64::NAN; (n - 1) * stride + n];
    let mut b = vec![0.; n];
    let x = |j: usize| (j % 11) as f64 - 5.;
    for i in 0..n {
        for j in 0..n {
            let value = f64::from(j == n - 1 - i) + ((7 * i + 11 * j) % 13) as f64 / 16384.;
            a[i * stride + j] = value;
            b[i] += value * x(j);
        }
    }
    let mut pivots = vec![0; n];
    let mut workspace = LinearAlgebraWorkspace::new();
    workspace
        .gemm_workspace()
        .set_num_threads(NonZeroUsize::new(3).unwrap())
        .unwrap();
    workspace
        .getrf(
            MatrixMut::with_stride(&mut a, n, n, stride).unwrap(),
            &mut pivots,
        )
        .unwrap();
    workspace
        .getrs(
            Transpose::None,
            MatrixRef::with_stride(&a, n, n, stride).unwrap(),
            &pivots,
            MatrixMut::new(&mut b, n, 1).unwrap(),
        )
        .unwrap();
    for (i, &v) in b.iter().enumerate() {
        assert!((v - x(i)).abs() < 1e-11);
    }
    assert!(a
        .chunks(stride)
        .all(|row| row[n..].iter().all(|v| v.is_nan())));
}
