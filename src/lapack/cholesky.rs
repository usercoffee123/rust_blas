//! Blocked Cholesky factorization.

use std::mem::size_of;

use crate::{
    level3::{rank_update, trsm, BlockGemm},
    matrix::matrix_dot_adjoint,
    Diagonal, GemmWorkspace, MatrixMut, MatrixRef, Side, Transpose, Triangle,
};

use super::{
    check_positive_pivot, gemm_or_default, potrf_unblocked, report_block_backend, resize_workspace,
    LapackError, LapackScalar,
};

const BLOCK: usize = 64;
const SMALL_REAL_LIMIT: usize = 128;

pub(super) fn try_potrf<T: LapackScalar>(
    triangle: Triangle,
    a: &mut MatrixMut<'_, T>,
    panel: &mut Vec<T>,
    gemm: Option<&mut GemmWorkspace>,
) -> Option<Result<(), LapackError>> {
    let n = a.rows();
    if triangle == Triangle::Lower
        && (16..=SMALL_REAL_LIMIT).contains(&n)
        && size_of::<T>() == size_of::<T::Real>()
    {
        return Some(factor_lower_real(a));
    }
    // Smaller FP32 matrices benefit from the unblocked kernel's locality.
    let crossover = if size_of::<T>() == 4 { 1024 } else { 512 };
    if n < crossover {
        return None;
    }
    // Store the off-diagonal factor in row-dot order for either triangle.
    // This also keeps its storage disjoint from the trailing output view.
    let len = (n - BLOCK).checked_mul(BLOCK)?;
    resize_workspace(panel, len, T::zero()).ok()?;

    let mut fallback = None;
    let mut blocks = BlockGemm::new(Some(gemm_or_default(gemm, &mut fallback)));
    let result = factor(triangle, a, panel, &mut blocks);
    report_block_backend(&blocks);
    Some(result)
}

// Factor four columns at a time, then apply them together to contiguous
// prefixes of the remaining rows. The packed panel stores each column
// contiguously so that the trailing update can use vector loads.
fn factor_lower_real<T: LapackScalar>(a: &mut MatrixMut<'_, T>) -> Result<(), LapackError> {
    const PANEL: usize = 4;
    let n = a.rows();
    let mut packed = [[T::zero(); SMALL_REAL_LIMIT]; PANEL];
    for first in (0..n).step_by(PANEL) {
        let end = (first + PANEL).min(n);
        let mut diagonal_panel = [[T::zero(); PANEL]; PANEL];
        let mut reciprocals = [T::zero(); PANEL];
        for k in first..end {
            let local = k - first;
            let row = a.row_mut(k);
            for j in 0..local {
                let mut entry = row[first + j];
                for (&coefficient, &value) in diagonal_panel[j].iter().zip(&row[first..first + j]) {
                    entry = entry - coefficient * value;
                }
                row[first + j] = entry * reciprocals[j];
            }
            let mut diagonal = row[k];
            for &entry in &row[first..k] {
                diagonal = diagonal - entry * entry;
            }
            check_positive_pivot(k, diagonal)?;
            let root = diagonal.root_diagonal();
            row[k] = root;
            diagonal_panel[local][..local].copy_from_slice(&row[first..k]);
            reciprocals[local] = T::one() / root;
        }
        if end == n {
            break;
        }

        // Solve each row against the factored diagonal panel in registers.
        let [_, [l10, ..], [l20, l21, ..], [l30, l31, l32, _]] = diagonal_panel;
        let [inv0, inv1, inv2, inv3] = reciprocals;
        let [p0, p1, p2, p3] = &mut packed;
        for i in end..n {
            let row = a.row_mut(i)[first..]
                .first_chunk_mut::<PANEL>()
                .expect("a full diagonal panel precedes the trailing rows");
            let [v0, v1, v2, v3] = *row;
            let v0 = v0 * inv0;
            let v1 = (v1 - l10 * v0) * inv1;
            let v2 = ((v2 - l20 * v0) - l21 * v1) * inv2;
            let v3 = (((v3 - l30 * v0) - l31 * v1) - l32 * v2) * inv3;
            *row = [v0, v1, v2, v3];
            [p0[i], p1[i], p2[i], p3[i]] = *row;
        }

        let [p0, p1, p2, p3] = &packed;
        for i in end..n {
            let (w0, w1, w2, w3) = (p0[i], p1[i], p2[i], p3[i]);
            let cols = end..=i;
            let row = &mut a.row_mut(i)[cols.clone()];
            for ((((entry, &x0), &x1), &x2), &x3) in row
                .iter_mut()
                .zip(&p0[cols.clone()])
                .zip(&p1[cols.clone()])
                .zip(&p2[cols.clone()])
                .zip(&p3[cols])
            {
                *entry = *entry - ((w0 * x0 + w1 * x1) + (w2 * x2 + w3 * x3));
            }
        }
    }
    Ok(())
}

fn factor<T: LapackScalar>(
    triangle: Triangle,
    a: &mut MatrixMut<'_, T>,
    panel: &mut [T],
    blocks: &mut BlockGemm<'_>,
) -> Result<(), LapackError> {
    let (n, stride) = (a.rows(), a.row_stride());
    let mut rhs = Vec::new();
    let batched = size_of::<T>() == size_of::<f64>()
        && size_of::<T>() == size_of::<T::Real>()
        && resize_workspace(&mut rhs, panel.len(), T::zero()).is_ok();
    for first in (0..n).step_by(BLOCK) {
        let end = (first + BLOCK).min(n);
        let width = end - first;
        let diagonal = MatrixMut::with_stride(
            &mut a.backing_slice_mut()[first * stride + first..],
            width,
            width,
            stride,
        )
        .expect("diagonal block is in bounds");
        potrf_unblocked(triangle, diagonal).map_err(|error| match error {
            LapackError::NotPositiveDefinite { index } => LapackError::NotPositiveDefinite {
                index: first + index,
            },
            other => other,
        })?;
        if end == n {
            break;
        }

        let trailing = n - end;
        let panel = &mut panel[..trailing * width];
        if batched && trailing >= 64 {
            let mut rhs = MatrixMut::new(&mut rhs[..trailing * width], width, trailing)
                .expect("factor RHS fits scratch");
            for p in 0..width {
                let row = rhs.row_mut(p);
                match triangle {
                    Triangle::Lower => {
                        for (i, entry) in row.iter_mut().enumerate() {
                            *entry = a[(end + i, first + p)];
                        }
                    }
                    Triangle::Upper => row.copy_from_slice(&a.row(first + p)[end..]),
                }
            }
            trsm(
                T::one(),
                a.as_ref().submatrix(first..end, first..end),
                if triangle == Triangle::Lower {
                    Transpose::None
                } else {
                    Transpose::Transpose
                },
                Side::Left,
                triangle,
                Diagonal::NonUnit,
                rhs.reborrow(),
            )
            .expect("the factored diagonal panel is nonsingular");
            for (i, row) in panel.chunks_exact_mut(width).enumerate() {
                for (p, entry) in row.iter_mut().enumerate() {
                    *entry = rhs[(p, i)];
                }
                if triangle == Triangle::Lower {
                    a.row_mut(end + i)[first..end].copy_from_slice(row);
                }
            }
            if triangle == Triangle::Upper {
                for p in 0..width {
                    a.row_mut(first + p)[end..].copy_from_slice(rhs.row(p));
                }
            }
        } else {
            match triangle {
                Triangle::Lower => {
                    for (i, row) in panel.chunks_exact_mut(width).enumerate() {
                        row.copy_from_slice(&a.row(end + i)[first..end]);
                        for j in 0..width {
                            let diag = &a.row(first + j)[first..end];
                            row[j] = (row[j] - matrix_dot_adjoint(&row[..j], &diag[..j])) / diag[j];
                        }
                        a.row_mut(end + i)[first..end].copy_from_slice(row);
                    }
                }
                Triangle::Upper => {
                    let mut transposed = [[T::zero(); BLOCK]; BLOCK];
                    for j in 0..width {
                        for (k, row) in transposed[j..width].iter_mut().enumerate() {
                            row[j] = a[(first + j, first + j + k)].conj();
                        }
                    }
                    for (i, row) in panel.chunks_exact_mut(width).enumerate() {
                        for j in 0..width {
                            let diag = &transposed[j];
                            row[j] = (a[(first + j, end + i)].conj()
                                - matrix_dot_adjoint(&row[..j], &diag[..j]))
                                / diag[j];
                            a[(first + j, end + i)] = row[j].conj();
                        }
                    }
                }
            }
        }

        let panel = MatrixRef::new(panel, trailing, width).expect("factor panel fits scratch");
        let output = MatrixMut::with_stride(
            &mut a.backing_slice_mut()[end * stride + end..],
            trailing,
            trailing,
            stride,
        )
        .expect("trailing matrix is in bounds");
        rank_update(
            -T::one(),
            panel,
            None,
            Transpose::None,
            triangle,
            T::one(),
            output,
            true,
            blocks,
        )
        .expect("factor panel and trailing matrix have matching row counts");
    }
    Ok(())
}
