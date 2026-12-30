use blas_rust::{
    lapack::{gelsy, geqp3, orgqr, LapackError},
    MatrixMut,
};

fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 2e-10 * (1. + y.abs()), "{x} != {y}");
}

#[test]
fn pivoted_qr_reconstructs_permuted_tall_and_wide_inputs() {
    for (m, n) in [(73, 19), (7, 29), (137, 19)] {
        let stride = n + 2;
        let depth = m.min(n);
        let mut a = vec![99.; m * stride];
        let input = |i: usize, j: usize| {
            (1. + j as f64)
                * ((((i * 19 + j * 13 + i * j * 7) % 43) as f64 - 21.) / 43.
                    + if i == j { 3. } else { 0. })
        };
        for i in 0..m {
            for j in 0..n {
                a[i * stride + j] = input(i, j);
            }
        }
        let mut tau = vec![0.; depth];
        let mut permutation = vec![usize::MAX; n];
        geqp3(
            MatrixMut::with_stride(&mut a, m, n, stride).unwrap(),
            &mut tau,
            &mut permutation,
        )
        .unwrap();
        assert_ne!(permutation[0], 0);
        let mut sorted = permutation.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n).collect::<Vec<_>>());
        for j in 1..depth {
            assert!(a[j * stride + j].abs() <= a[(j - 1) * stride + j - 1].abs() * (1. + 1e-12));
        }
        let mut q: Vec<_> = a
            .chunks_exact(stride)
            .flat_map(|row| row[..depth].iter().copied())
            .collect();
        orgqr(MatrixMut::new(&mut q, m, depth).unwrap(), &tau).unwrap();
        for i in 0..m {
            for j in 0..n {
                close(
                    (0..depth.min(j + 1))
                        .map(|p| q[i * depth + p] * a[p * stride + j])
                        .sum(),
                    input(i, permutation[j]),
                );
            }
            assert_eq!(&a[i * stride + n..(i + 1) * stride], &[99.; 2]);
        }
    }
}

#[test]
fn rank_deficient_fit_preserves_padding_and_returns_minimum_norm() {
    let mut a = [1., 0., 2., 0., 1., 0., 1., 1., 2., 2., -1., 4.];
    // Each RHS is A*x plus a residual orthogonal to A. Each known x
    // is orthogonal to the null space spanned by (-2, 0, 1).
    let mut b = [6., -6., 99., 4., 0., 99., 7., -3., 99., 7., -11., 99.];
    let rank = gelsy(
        MatrixMut::new(&mut a, 4, 3).unwrap(),
        MatrixMut::with_stride(&mut b, 4, 2, 3).unwrap(),
        &mut [0; 3],
        1e-12,
    )
    .unwrap();
    assert_eq!(rank, 2);
    for (i, expected) in [[1., -1.], [3., 1.], [2., -2.]].into_iter().enumerate() {
        close(b[3 * i], expected[0]);
        close(b[3 * i + 1], expected[1]);
    }
    assert!(b.iter().skip(2).step_by(3).all(|&x| x == 99.));
}

#[test]
fn wide_fit_ignores_trailing_rhs_input_and_detects_rank_zero() {
    let mut a = [1., 0., 1., 0., 1., 1.];
    let mut b = [4., 5., f64::NAN];
    assert_eq!(
        gelsy(
            MatrixMut::new(&mut a, 2, 3).unwrap(),
            MatrixMut::new(&mut b, 3, 1).unwrap(),
            &mut [0; 3],
            1e-12
        )
        .unwrap(),
        2
    );
    for (value, wanted) in b.into_iter().zip([1., 2., 3.]) {
        close(value, wanted);
    }
    let mut b = [2.0_f32; 3];
    let mut a = [0.0_f32; 6];
    assert_eq!(
        gelsy(
            MatrixMut::new(&mut a, 2, 3).unwrap(),
            MatrixMut::new(&mut b, 3, 1).unwrap(),
            &mut [0; 3],
            1e-5
        )
        .unwrap(),
        0
    );
    assert_eq!(b, [0.; 3]);
}

#[test]
fn rcond_changes_effective_rank_and_invalid_inputs_do_not_write() {
    // The smaller diagonal is about 1e-6, but the reciprocal condition
    // number of the leading 2-by-2 block is about half that.
    for (rcond, rank) in [(1e-3, 1), (7e-7, 1), (1e-9, 2)] {
        let mut a = [1., 1., 0., 1e-6, 0., 0.];
        let mut b = [2., 1e-6, 0.];
        assert_eq!(
            gelsy(
                MatrixMut::new(&mut a, 3, 2).unwrap(),
                MatrixMut::new(&mut b, 3, 1).unwrap(),
                &mut [0; 2],
                rcond
            )
            .unwrap(),
            rank
        );
        close(b[0], 1.);
        close(b[1], 1.);
    }
    let mut a = [2.];
    let mut b = [3.];
    assert_eq!(
        gelsy(
            MatrixMut::new(&mut a, 1, 1).unwrap(),
            MatrixMut::new(&mut b, 1, 1).unwrap(),
            &mut [0; 1],
            f64::NAN
        ),
        Err(LapackError::InvalidRcond)
    );
    assert_eq!((a, b), ([2.], [3.]));
    assert!(geqp3(MatrixMut::new(&mut a, 1, 1).unwrap(), &mut [0.], &mut []).is_err());
    assert_eq!(a, [2.]);
}

#[test]
fn rank_revealing_fit_scales_extreme_inputs() {
    for scale in [1e-310, 7e307] {
        let mut a = [scale, scale, 0.0_f64, 0.];
        let mut b = [scale, 0.];
        let rank = gelsy(
            MatrixMut::new(&mut a, 2, 2).unwrap(),
            MatrixMut::new(&mut b, 2, 1).unwrap(),
            &mut [0; 2],
            1e-12,
        )
        .unwrap();
        assert_eq!(rank, 1);
        close(b[0], 0.5);
        close(b[1], 0.5);
    }
}
