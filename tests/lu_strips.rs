#![cfg(all(feature = "sme2-gemm", target_os = "macos", target_arch = "aarch64"))]

use blas_rust::{lapack::LapackError, LinearAlgebraWorkspace, MatrixMut};

#[test]
fn native_lu_updates_oversize_padded_upper_panels() {
    if !blas_rust_sme::Sme::detect().is_some_and(|sme| sme.supports_f64_gemm()) {
        return;
    }
    let padding = 123.;
    let mut lu = LinearAlgebraWorkspace::new();
    // The first 512-row upper panel exceeds 16 MiB of packed RHS.
    // Both rectangular shapes end in a short strip.
    for (rows, cols, singular) in [
        (1537, 512 + 4096 + 53, Some(768)),
        (4613, 512 + 4096 + 1, None),
    ] {
        let depth = rows.min(cols);
        let stride = cols + 7;
        let mut pivots = vec![0; depth];
        let mut data = vec![padding; (rows - 1) * stride + cols];
        let lower = |i: usize, k: usize| {
            if i == k {
                1.
            } else if i - k <= 3 && Some(k) != singular {
                (((i + k) % 5) as f64 - 2.) / 64.
            } else {
                0.
            }
        };
        let upper = |k: usize, j: usize| {
            if k >= depth || j < k || Some(j) == singular {
                0.
            } else if k == j {
                4.
            } else {
                (((11 * k + 23 * j) % 31) as f64 - 15.) / 512.
            }
        };
        for (reversed, row) in data.chunks_mut(stride).enumerate() {
            let i = rows - 1 - reversed;
            for (j, entry) in row[..cols].iter_mut().enumerate() {
                *entry = (i.saturating_sub(3)..=i)
                    .map(|k| lower(i, k) * upper(k, j))
                    .sum();
            }
        }
        let result = lu.getrf(
            MatrixMut::with_stride(&mut data, rows, cols, stride).unwrap(),
            &mut pivots,
        );
        assert_eq!(
            result,
            singular.map_or(Ok(()), |index| Err(LapackError::Singular { index }))
        );
        assert_eq!(pivots[0], rows - 1);
        let mut row_order: Vec<_> = (0..rows).rev().collect();
        for (i, &pivot) in pivots.iter().enumerate() {
            row_order.swap(i, pivot);
        }
        assert!(row_order[..depth].iter().copied().eq(0..depth));
        for (i, row) in data.chunks(stride).enumerate() {
            for (j, &value) in row[..cols].iter().enumerate() {
                let expected = if j < i {
                    lower(row_order[i], j)
                } else {
                    upper(i, j)
                };
                assert!((value - expected).abs() < 1e-12, "factor at ({i}, {j})");
            }
            assert!(row[cols..].iter().all(|&entry| entry == padding));
        }
    }
}

#[test]
fn native_lu_strip_scratch_rejection_preserves_outputs() {
    let Some(sme) = blas_rust_sme::Sme::detect().filter(|sme| sme.supports_f64_gemm()) else {
        return;
    };
    let (m, n, k) = (65, 49, 32);
    let a = vec![0.; k * k];
    let l = vec![1.; m * k];
    let mut u = vec![2.; k * n];
    let mut c = vec![3.; m * n];
    let mut diagonal = vec![0.; k * k];
    let mut left = vec![0.; blas_rust_sme::Sme::packed_lu_left_len(m, k).unwrap()];
    let mut right = vec![0.; blas_rust_sme::Sme::packed_lu_rhs_len(n, k).unwrap() - 1];
    assert!(sme
        .try_lu_update_strips(
            m,
            n,
            k,
            &a,
            k,
            &l,
            k,
            &mut u,
            n,
            &mut c,
            n,
            &mut diagonal,
            &mut left,
            &mut right,
            1024,
        )
        .is_err());
    assert!(u.iter().all(|&entry| entry == 2.));
    assert!(c.iter().all(|&entry| entry == 3.));
}
