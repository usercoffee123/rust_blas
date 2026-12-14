//! Blocked Cholesky factorization for large matrices.

use std::mem::size_of;

use crate::{
    level3::{rank_update, BlockGemm},
    matrix::matrix_dot_adjoint,
    GemmWorkspace, MatrixMut, MatrixRef, Transpose, Triangle,
};

use super::{
    gemm_or_default, potrf_unblocked, report_block_backend, resize_workspace, LapackError,
    LapackScalar,
};

const BLOCK: usize = 64;

pub(super) fn try_potrf<T: LapackScalar>(
    triangle: Triangle,
    a: &mut MatrixMut<'_, T>,
    panel: &mut Vec<T>,
    gemm: Option<&mut GemmWorkspace>,
) -> Option<Result<(), LapackError>> {
    let n = a.rows();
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

fn factor<T: LapackScalar>(
    triangle: Triangle,
    a: &mut MatrixMut<'_, T>,
    panel: &mut [T],
    blocks: &mut BlockGemm<'_>,
) -> Result<(), LapackError> {
    let (n, stride) = (a.rows(), a.row_stride());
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
