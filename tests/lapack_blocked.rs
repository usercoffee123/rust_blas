use blas_rust::{
    lapack::{getrf, getrs, posv, potrf, LapackError},
    MatrixMut, MatrixRef, Transpose, Triangle,
};

#[test]
fn cholesky_reconstructs_padded_matrices_across_block_boundaries() {
    for n in [129, 193, 256, 257, 517, 1027] {
        check_cholesky_reconstruction(n, potrf);
    }
}

#[cfg(feature = "threading")]
#[test]
fn threaded_cholesky_preserves_the_unused_triangle_and_padding() {
    let mut workspace = blas_rust::LinearAlgebraWorkspace::portable();
    workspace
        .gemm_workspace()
        .set_num_threads(std::num::NonZeroUsize::new(4).unwrap())
        .unwrap();
    check_cholesky_reconstruction(1027, |triangle, a| workspace.potrf(triangle, a));
}

fn check_cholesky_reconstruction(
    n: usize,
    mut factorize: impl FnMut(Triangle, MatrixMut<'_, f64>) -> Result<(), LapackError>,
) {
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
        factorize(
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
    for (n, failure) in [(19, 5), (193, 130), (517, 130), (1031, 519), (3073, 513)] {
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

#[test]
fn packed_lu_panel_handles_odd_order_padding_and_pivots() {
    for n in [1000, 1024, 1025, 1537] {
        for padding in [0, 7] {
            let stride = n + padding;
            let mut data = vec![123.; n * stride];
            let solution: Vec<_> = (0..n).map(|i| (i % 7) as f64 - 3.).collect();
            let mut rhs = vec![0.; n];
            for (i, row) in data.chunks_exact_mut(stride).enumerate() {
                row[..n].fill(0.);
                let j = n - i - 1;
                row[j] = 4.;
                row[(j + 1) % n] = 0.125;
                rhs[i] = 4. * solution[j] + 0.125 * solution[(j + 1) % n];
            }
            let mut pivots = vec![0; n];
            getrf(
                MatrixMut::with_stride(&mut data, n, n, stride).unwrap(),
                &mut pivots,
            )
            .unwrap();
            assert_eq!(pivots[0], n - 1);
            getrs(
                Transpose::None,
                MatrixRef::with_stride(&data, n, n, stride).unwrap(),
                &pivots,
                MatrixMut::new(&mut rhs, n, 1).unwrap(),
            )
            .unwrap();
            assert!(rhs.iter().zip(solution).all(|(a, b)| (a - b).abs() < 1e-12));
            assert!(data
                .chunks_exact(stride)
                .all(|row| row[n..].iter().all(|&value| value == 123.)));
        }
    }
}

#[cfg(all(feature = "sme2-gemm", feature = "threading"))]
#[test]
fn threaded_lu_solves_padded_dense_matrix_with_partial_tiles() {
    let (n, stride) = (1025, 1032);
    let solution: Vec<_> = (0..n).map(|j| (j % 7) as f64 - 3.).collect();
    let mut data = vec![123.; n * stride];
    let mut rhs = vec![0.; n];
    for (i, row) in data.chunks_exact_mut(stride).enumerate() {
        let pivot = n - 1 - i;
        for (j, (entry, &x)) in row[..n].iter_mut().zip(&solution).enumerate() {
            *entry = ((i * 11 + j * 17 + i * j) % 31) as f64 / (64 * n) as f64;
            if j == pivot {
                *entry += 4.;
            }
            rhs[i] += *entry * x;
        }
    }
    let mut lu = blas_rust::LinearAlgebraWorkspace::new();
    lu.gemm_workspace()
        .set_num_threads(std::num::NonZeroUsize::new(4).unwrap())
        .unwrap();
    let mut pivots = vec![0; n];
    lu.getrf(
        MatrixMut::with_stride(&mut data, n, n, stride).unwrap(),
        &mut pivots,
    )
    .unwrap();
    assert_eq!(pivots[0], n - 1);
    lu.getrs(
        Transpose::None,
        MatrixRef::with_stride(&data, n, n, stride).unwrap(),
        &pivots,
        MatrixMut::new(&mut rhs, n, 1).unwrap(),
    )
    .unwrap();
    assert!(rhs
        .iter()
        .zip(solution)
        .all(|(x, expected)| (x - expected).abs() < 1e-11));
    assert!(data.chunks_exact(stride).all(|row| row[n..] == [123.; 7]));
}

#[test]
fn packed_lu_panel_divides_by_subnormal_pivots_and_reports_later_singularity() {
    let (n, stride) = (1027, 1034);
    let mut data = vec![123.; n * stride];
    for (i, row) in data.chunks_exact_mut(stride).enumerate() {
        row[..n].fill(0.);
        row[i] = 1.;
    }
    let tiny = f64::from_bits(1);
    data[17 * stride + 17] = 2. * tiny;
    data[17 * stride + 18] = 0.75;
    data[18 * stride + 17] = tiny;
    data[18 * stride + 18] = 1.375;
    data[519 * stride + 519] = 0.;
    let mut pivots = vec![usize::MAX; n];
    let result = getrf(
        MatrixMut::with_stride(&mut data, n, n, stride).unwrap(),
        &mut pivots,
    );
    assert_eq!(result, Err(LapackError::Singular { index: 519 }));
    assert_eq!(data[18 * stride + 17], 0.5);
    assert_eq!(data[18 * stride + 18], 1.);
    assert!(pivots.into_iter().eq(0..n));
    assert!(data
        .chunks_exact(stride)
        .all(|row| row[n..].iter().all(|&value| value == 123.)));
}

#[cfg(feature = "sme2-gemm")]
#[test]
fn wide_lu_reconstructs_padded_rectangles_across_panel_pivots() {
    let mut workspace = blas_rust::LinearAlgebraWorkspace::new();
    #[cfg(feature = "threading")]
    workspace
        .gemm_workspace()
        .set_num_threads(std::num::NonZeroUsize::new(2).unwrap())
        .unwrap();

    for (rows, cols) in [(1091, 1025), (1035, 1101)] {
        let stride = cols + 7;
        let depth = rows.min(cols);
        let sentinel = 123.;
        let mut data = vec![sentinel; (rows - 1) * stride + cols];
        for (i, row) in data.chunks_mut(stride).enumerate() {
            let diagonal = (i + 311) % rows;
            for (j, entry) in row[..cols].iter_mut().enumerate() {
                *entry = ((i * 17 + j * 29 + i * j) % 53) as f64 / (128 * cols) as f64;
                if j == diagonal {
                    *entry += 2.;
                }
            }
        }
        let probe: Vec<_> = (0..cols).map(|j| (j % 23) as f64 / 11. - 1.).collect();
        let mut expected: Vec<f64> = data
            .chunks(stride)
            .map(|row| row[..cols].iter().zip(&probe).map(|(a, x)| a * x).sum())
            .collect();
        let mut pivots = vec![0; depth];
        workspace
            .getrf(
                MatrixMut::with_stride(&mut data, rows, cols, stride).unwrap(),
                &mut pivots,
            )
            .unwrap();
        for (i, &pivot) in pivots.iter().enumerate() {
            expected.swap(i, pivot);
        }
        assert!(pivots.iter().enumerate().filter(|&(i, p)| i != *p).count() > 256);

        let upper: Vec<f64> = data
            .chunks(stride)
            .take(depth)
            .enumerate()
            .map(|(i, row)| {
                row[i..cols]
                    .iter()
                    .zip(&probe[i..])
                    .map(|(u, x)| u * x)
                    .sum()
            })
            .collect();
        for (i, row) in data.chunks(stride).enumerate() {
            let actual = row[..i.min(depth)]
                .iter()
                .zip(&upper)
                .map(|(l, u)| l * u)
                .sum::<f64>()
                + upper.get(i).copied().unwrap_or_default();
            assert!((actual - expected[i]).abs() < 2e-11);
            assert!(row[cols..].iter().all(|&value| value == sentinel));
        }
    }
}

#[cfg(all(feature = "sme2-gemm", feature = "threading"))]
#[test]
fn native_lu_reports_first_singular_pivot_in_a_prepared_panel() {
    let (n, stride) = (1089, 1098);
    let failure = 420;
    let sentinel = 123.;
    let mut data = vec![sentinel; n * stride];
    for (i, row) in data.chunks_exact_mut(stride).enumerate() {
        row[..n].fill(0.);
        if i != failure && i != 777 {
            row[i] = 2.;
        }
    }
    let mut workspace = blas_rust::LinearAlgebraWorkspace::new();
    workspace
        .gemm_workspace()
        .set_num_threads(std::num::NonZeroUsize::new(2).unwrap())
        .unwrap();
    let mut pivots = vec![usize::MAX; n];
    assert_eq!(
        workspace.getrf(
            MatrixMut::with_stride(&mut data, n, n, stride).unwrap(),
            &mut pivots,
        ),
        Err(LapackError::Singular { index: failure }),
    );
    assert!(pivots.into_iter().eq(0..n));
    assert!(data
        .chunks_exact(stride)
        .all(|row| row[n..].iter().all(|&value| value == sentinel)));
}
