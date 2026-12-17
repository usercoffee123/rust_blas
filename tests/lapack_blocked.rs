use blas_rust::{
    lapack::{posv, potrf, LapackError},
    MatrixMut, Triangle,
};

#[test]
fn cholesky_reconstructs_padded_matrices_across_block_boundaries() {
    let n = 517;
    let stride = n + 2;
    let sentinel = -19.;
    let factor = |i: usize, j: usize| {
        if i == j {
            2.
        } else if i - j <= 5 {
            (((i + 7 * j) % 17) as f64 - 8.) / 500.
        } else {
            0.
        }
    };
    for triangle in [Triangle::Lower, Triangle::Upper] {
        let selected = |i, j| match triangle {
            Triangle::Lower => i >= j,
            Triangle::Upper => i <= j,
        };
        let mut a = vec![sentinel; (n - 1) * stride + n];
        for i in 0..n {
            for j in 0..n {
                if selected(i, j) {
                    a[i * stride + j] = (i.max(j).saturating_sub(5)..=i.min(j))
                        .map(|k| factor(i, k) * factor(j, k))
                        .sum();
                } else {
                    a[i * stride + j] = f64::NAN;
                }
            }
        }
        potrf(
            triangle,
            MatrixMut::with_stride(&mut a, n, n, stride).unwrap(),
        )
        .unwrap();
        for (i, row) in a.chunks(stride).enumerate() {
            for (j, &value) in row[..n].iter().enumerate() {
                if selected(i, j) {
                    assert!((value - factor(i.max(j), i.min(j))).abs() < 1e-12);
                } else {
                    assert!(value.is_nan());
                }
            }
            assert!(row[n..].iter().all(|&entry| entry == sentinel));
        }
    }
}

#[test]
fn cholesky_reports_global_failure_index_and_preserves_rhs() {
    for (n, failure) in [(19, 5), (517, 130)] {
        for triangle in [Triangle::Lower, Triangle::Upper] {
            let mut a = vec![0.; n * n];
            for i in 0..n {
                a[i * n + i] = if i == failure { -1. } else { 4. };
            }
            let mut b = vec![3.; n * 2];
            let error = posv(
                triangle,
                MatrixMut::new(&mut a, n, n).unwrap(),
                MatrixMut::new(&mut b, n, 2).unwrap(),
            )
            .unwrap_err();
            assert_eq!(error, LapackError::NotPositiveDefinite { index: failure });
            for i in 0..failure {
                assert_eq!(a[i * n + i], 2.);
            }
            assert!(b.iter().all(|&entry| entry == 3.));
        }
    }
}
