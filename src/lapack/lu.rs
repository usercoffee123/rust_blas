//! Dense LU factorization with partial pivoting and solves from its factors.

use std::ops::Range;

use crate::{
    level3::BlockGemm, Diagonal, GemmWorkspace, MatrixMut, MatrixRef, Transpose, Triangle,
};

use super::{
    check_pivot_length, check_solve_shapes, gemm_or_default, report_block_backend,
    resize_workspace, solve_triangle_with_workspace, swap_rows, LapackError, LapackScalar,
};

const BLOCK: usize = 64;
const PORTABLE_SERIAL_BLOCK: usize = 128;
const NATIVE_INNER_BLOCK: usize = 32;
const NATIVE_OUTER_BLOCK: usize = 256;
const LARGE_NATIVE_OUTER_BLOCK: usize = 384;
const LARGE_SERIAL_NATIVE_OUTER_BLOCK: usize = 512;

/// Factors a general `m × n` matrix in place using partial row pivoting.
///
/// The strict lower part stores the multipliers of unit-diagonal L. The
/// upper part stores U. Apply the `min(m, n)` row swaps in order to the
/// original matrix to obtain L × U. The first zero pivot is reported after
/// completing the factorization. Invalid pivot storage leaves A unchanged.
pub fn getrf<T: LapackScalar>(
    a: MatrixMut<'_, T>,
    pivots: &mut [usize],
) -> Result<(), LapackError> {
    getrf_with_workspace(a, pivots, &mut Vec::new(), None)
}

pub(crate) fn getrf_with_workspace<T: LapackScalar>(
    mut a: MatrixMut<'_, T>,
    pivots: &mut [usize],
    panel: &mut Vec<T>,
    gemm: Option<&mut GemmWorkspace>,
) -> Result<(), LapackError> {
    check_pivot_length(a.rows().min(a.cols()), pivots.len())?;
    let depth = pivots.len();
    if depth < 3 * BLOCK {
        let cols = a.cols();
        return factor_lu_panel(&mut a, pivots, 0, cols);
    }
    let mut fallback = None;
    let gemm = gemm_or_default(gemm, &mut fallback);
    let native = depth >= 8 * BLOCK && T::TILED_TRIANGULAR_LEFT && gemm.has_f64_sme();
    #[cfg(feature = "threading")]
    let serial = gemm.num_threads().get() == 1;
    #[cfg(not(feature = "threading"))]
    let serial = true;
    // Deeper updates reduce traffic through a large trailing matrix. Keep
    // the inner pivot panels narrow so their searches and updates stay local.
    let outer_block = if serial && depth >= 3 * LARGE_SERIAL_NATIVE_OUTER_BLOCK {
        LARGE_SERIAL_NATIVE_OUTER_BLOCK
    } else if depth >= 8 * LARGE_NATIVE_OUTER_BLOCK {
        LARGE_NATIVE_OUTER_BLOCK
    } else {
        NATIVE_OUTER_BLOCK
    };
    let mut inner = Vec::new();
    let use_wide_panel = native
        && depth >= 4 * NATIVE_OUTER_BLOCK
        && a.rows()
            .checked_mul(NATIVE_INNER_BLOCK)
            .is_some_and(|count| resize_workspace(&mut inner, count, T::zero()).is_ok());
    // Wider portable panels amortize the serial GEMM updates. Worker pools
    // benefit from keeping the pivot panel short and parallelizing more work.
    let mut block = if native {
        NATIVE_INNER_BLOCK
    } else if serial
        && cfg!(all(target_arch = "aarch64", target_feature = "neon"))
        && T::TILED_TRIANGULAR_LEFT
        && depth >= 16 * BLOCK
    {
        PORTABLE_SERIAL_BLOCK
    } else {
        BLOCK
    };
    if use_wide_panel {
        if a.rows().checked_mul(outer_block).is_some_and(|count| {
            panel.len() >= count || resize_workspace(panel, count, T::zero()).is_ok()
        }) {
            block = outer_block;
        } else {
            inner.clear();
        }
    }
    let count = a.rows().checked_mul(block).unwrap_or(0);
    if count == 0 || (panel.len() < count && resize_workspace(panel, count, T::zero()).is_err()) {
        let cols = a.cols();
        return factor_lu_panel(&mut a, pivots, 0, cols);
    }
    #[cfg(all(feature = "sme2-gemm", feature = "threading"))]
    if !inner.is_empty() && gemm.num_threads().get() == 2 {
        if let Some(result) = T::try_lu_lookahead(&mut a, pivots, panel, &mut inner, block, gemm) {
            return result;
        }
    }
    let mut blocks = BlockGemm::new(Some(gemm));
    let result = factor_lu_blocks(&mut a, pivots, panel, &mut inner, block, &mut blocks);
    report_block_backend(&blocks);
    result
}

#[cfg(all(feature = "sme2-gemm", feature = "threading"))]
pub(super) fn factor_lu_lookahead(
    a: &mut MatrixMut<'_, f64>,
    pivots: &mut [usize],
    scratch: &mut Vec<f64>,
    inner: &mut [f64],
    block: usize,
    gemm: &mut GemmWorkspace,
) -> Option<Result<(), LapackError>> {
    const MAX_EXTRA_ELEMENTS: usize = 16 * 1024 * 1024 / size_of::<f64>();
    let (rows, cols) = a.shape();
    let depth = pivots.len();
    let panel_len = rows.checked_mul(block)?;
    let next_len = (rows - block).checked_mul(block)?;
    if next_len > MAX_EXTRA_ELEMENTS {
        return None;
    }
    let (pool, trailing_worker, panel_worker) = gemm.lu_lookahead_workers()?;
    let scratch_len = panel_len.checked_add(next_len)?;
    if scratch.len() < scratch_len {
        resize_workspace(scratch, scratch_len, 0.).ok()?;
    }
    let (mut panel, mut next) = scratch[..scratch_len].split_at_mut(panel_len);
    let mut trailing_blocks = BlockGemm::new(Some(trailing_worker));
    let mut panel_blocks = BlockGemm::new(Some(panel_worker));
    let mut prepared = None;
    let mut first_zero = None;

    for start in (0..depth).step_by(block) {
        let end = (start + block).min(depth);
        let width = end - start;
        let (done, pending) = pivots.split_at_mut(end);
        let swaps = &mut done[start..];
        let result = if let Some(result) = prepared.take() {
            // Publish the factored panel and apply its pivots after the
            // previous trailing update has finished using the original rows.
            std::mem::swap(&mut panel, &mut next);
            for (row, packed) in panel[..(rows - start) * width]
                .chunks_exact(width)
                .enumerate()
            {
                a.row_mut(start + row)[start..end].copy_from_slice(packed);
            }
            replay_panel_pivots(a, swaps, start, end);
            offset_lu_error(result, start)
        } else {
            factor_in_place_lu_panel(a, swaps, panel, inner, start, end, &mut trailing_blocks)
        };
        if let Err(error) = result {
            first_zero.get_or_insert(error);
        }

        if end == depth {
            update_lu_trailing(a, panel, start, end, end..cols, &mut trailing_blocks);
            break;
        }

        let next_end = (end + block).min(depth);
        let next_width = next_end - end;
        let next_panel = &mut next[..(rows - end) * next_width];
        update_lu_trailing(a, panel, start, end, end..next_end, &mut trailing_blocks);
        for (row, packed) in next_panel.chunks_exact_mut(next_width).enumerate() {
            packed.copy_from_slice(&a.row(end + row)[end..next_end]);
        }
        let mut view = MatrixMut::new(next_panel, rows - end, next_width).expect("next LU panel");
        let mut result = Ok(());
        pool.in_place_scope(|scope| {
            scope.spawn(|_| {
                result = factor_lu_blocks(
                    &mut view,
                    &mut pending[..next_width],
                    inner,
                    &mut [],
                    NATIVE_INNER_BLOCK,
                    &mut panel_blocks,
                );
            });
            update_lu_trailing(a, panel, start, end, next_end..cols, &mut trailing_blocks);
        });
        prepared = Some(result);
    }

    report_block_backend(&trailing_blocks);
    report_block_backend(&panel_blocks);
    Some(first_zero.map_or(Ok(()), Err))
}

fn factor_lu_blocks<T: LapackScalar>(
    a: &mut MatrixMut<'_, T>,
    pivots: &mut [usize],
    panel: &mut [T],
    inner: &mut [T],
    block: usize,
    blocks: &mut BlockGemm<'_>,
) -> Result<(), LapackError> {
    let depth = pivots.len();
    let mut first_zero = None;
    for (group, swaps) in pivots.chunks_mut(block).enumerate() {
        let start = group * block;
        let end = start + swaps.len();
        let result = if end == depth && inner.is_empty() {
            let cols = a.cols();
            factor_lu_panel(a, swaps, start, cols)
        } else {
            let result = if inner.is_empty() {
                factor_packed_lu_panel(a, swaps, panel, start, end, blocks)
            } else {
                factor_in_place_lu_panel(a, swaps, panel, inner, start, end, blocks)
            };
            let cols = a.cols();
            update_lu_trailing(a, panel, start, end, end..cols, blocks);
            result
        };
        if let Err(error) = result {
            first_zero.get_or_insert(error);
        }
    }
    first_zero.map_or(Ok(()), Err)
}

// Pivot searches scan one column repeatedly. A compact panel keeps successive
// candidates close together even when the full matrix has a large row stride.
fn factor_packed_lu_panel<T: LapackScalar>(
    a: &mut MatrixMut<'_, T>,
    pivots: &mut [usize],
    panel: &mut [T],
    start: usize,
    end: usize,
    blocks: &mut BlockGemm<'_>,
) -> Result<(), LapackError> {
    let width = end - start;
    let rows = a.rows() - start;
    let panel = &mut panel[..rows * width];
    #[cfg(not(feature = "sme2-gemm"))]
    let _ = blocks;
    #[cfg(feature = "sme2-gemm")]
    if width == NATIVE_INNER_BLOCK && rows >= 128 {
        let stride = a.row_stride();
        let mut view = MatrixMut::with_stride(
            &mut a.backing_slice_mut()[start * stride + start..],
            rows,
            width,
            stride,
        )
        .expect("LU leaf within its matrix");
        if let Some(singular) = blocks.try_lu_columns(&mut view, pivots, panel) {
            replay_panel_pivots(a, pivots, start, end);
            return if singular < width {
                Err(LapackError::Singular {
                    index: start + singular,
                })
            } else {
                Ok(())
            };
        }
    }
    for (row, packed) in panel.chunks_exact_mut(width).enumerate() {
        packed.copy_from_slice(&a.row(start + row)[start..end]);
    }
    let mut view = MatrixMut::new(panel, rows, width).expect("packed LU panel");
    let result = factor_lu_panel(&mut view, pivots, 0, width);
    for (offset, pivot) in pivots.iter_mut().enumerate() {
        *pivot += start;
        swap_rows(a, start + offset, *pivot);
    }
    for (row, packed) in panel.chunks_exact(width).enumerate() {
        a.row_mut(start + row)[start..end].copy_from_slice(packed);
    }
    offset_lu_error(result, start)
}

// The narrow leaves still use compact scratch. Factor the enclosing panel
// in its original storage, then pack it once for the outer GEMM.
fn factor_in_place_lu_panel<T: LapackScalar>(
    a: &mut MatrixMut<'_, T>,
    pivots: &mut [usize],
    panel: &mut [T],
    inner: &mut [T],
    start: usize,
    end: usize,
    blocks: &mut BlockGemm<'_>,
) -> Result<(), LapackError> {
    let width = end - start;
    let rows = a.rows() - start;
    let stride = a.row_stride();
    let mut view = MatrixMut::with_stride(
        &mut a.backing_slice_mut()[start * stride + start..],
        rows,
        width,
        stride,
    )
    .expect("LU panel within the matrix");
    let result = factor_lu_blocks(
        &mut view,
        pivots,
        inner,
        &mut [],
        NATIVE_INNER_BLOCK,
        blocks,
    );

    // Recursion already applied the pivots inside this panel. Replay
    // them in order on the factor columns to its left and the trailing
    // columns to its right before computing the outer update.
    replay_panel_pivots(a, pivots, start, end);
    for (row, packed) in panel[..rows * width].chunks_exact_mut(width).enumerate() {
        packed.copy_from_slice(&a.row(start + row)[start..end]);
    }
    offset_lu_error(result, start)
}

fn replay_panel_pivots<T: LapackScalar>(
    a: &mut MatrixMut<'_, T>,
    pivots: &mut [usize],
    start: usize,
    end: usize,
) {
    for (offset, pivot) in pivots.iter_mut().enumerate() {
        let row = start + offset;
        *pivot += start;
        if row != *pivot {
            let (mut above, mut below) = a.split_rows(*pivot);
            let upper = above.row_mut(row);
            let lower = below.row_mut(0);
            upper[..start].swap_with_slice(&mut lower[..start]);
            upper[end..].swap_with_slice(&mut lower[end..]);
        }
    }
}

fn offset_lu_error(result: Result<(), LapackError>, start: usize) -> Result<(), LapackError> {
    result.map_err(|error| match error {
        LapackError::Singular { index } => LapackError::Singular {
            index: start + index,
        },
        other => other,
    })
}

fn factor_lu_panel<T: LapackScalar>(
    a: &mut MatrixMut<'_, T>,
    pivots: &mut [usize],
    start: usize,
    update_end: usize,
) -> Result<(), LapackError> {
    let mut first_zero = None;
    let rows = a.rows();
    for (offset, pivot) in pivots.iter_mut().enumerate() {
        let k = start + offset;
        let mut row = k;
        let mut largest = a[(k, k)].pivot_magnitude();
        for candidate in k + 1..rows {
            let value = a[(candidate, k)].pivot_magnitude();
            if value > largest {
                row = candidate;
                largest = value;
            }
        }
        *pivot = row;
        swap_rows(a, k, row);

        let diagonal = a[(k, k)];
        if diagonal == T::zero() {
            first_zero.get_or_insert(k);
            continue;
        }
        // The pivot row is read-only during elimination. Split once so the
        // entire lower panel can stream through the same pivot-row slice.
        let next = k + 1;
        let (head, mut tail) = a.split_rows(next);
        let upper = &head.row(k)[next..update_end];
        let stride = tail.row_stride();
        for row in tail
            .backing_slice_mut()
            .chunks_mut(stride)
            .take(rows - next)
        {
            // Divide directly so subnormal pivots do not require a reciprocal.
            let multiplier = row[k] / diagonal;
            row[k] = multiplier;
            let trailing = &mut row[next..update_end];
            if cfg!(all(target_arch = "aarch64", target_feature = "neon"))
                && T::TILED_TRIANGULAR_LEFT
            {
                T::add_scaled_row(-multiplier, upper, trailing);
            } else {
                for (entry, &u) in trailing.iter_mut().zip(upper) {
                    *entry = *entry - multiplier * u;
                }
            }
        }
    }
    match first_zero {
        Some(index) => Err(LapackError::Singular { index }),
        None => Ok(()),
    }
}

fn update_lu_trailing<T: LapackScalar>(
    a: &mut MatrixMut<'_, T>,
    panel: &mut [T],
    start: usize,
    end: usize,
    columns: Range<usize>,
    blocks: &mut BlockGemm<'_>,
) {
    let width = end - start;
    let rows = a.rows();
    let stride = a.row_stride();
    let trailing_cols = columns.len();
    if trailing_cols == 0 {
        return;
    }
    let panel = &mut panel[..(rows - start) * width];
    let (diagonal, left) = panel.split_at(width * width);
    let diagonal = MatrixRef::new(diagonal, width, width).expect("square LU diagonal");
    let left = MatrixRef::new(left, rows - end, width).expect("packed LU panel");
    let (mut before, mut after) = a.split_rows(end);
    let mut upper = MatrixMut::with_stride(
        &mut before.backing_slice_mut()[start * stride + columns.start..],
        width,
        trailing_cols,
        stride,
    )
    .expect("LU upper panel within the matrix");
    if rows == end {
        blocks
            .solve_lower(diagonal, Diagonal::Unit, upper)
            .expect("LU solves a unit-triangular system of matching shape");
        return;
    }
    #[allow(unused_mut)]
    let mut trailing = MatrixMut::with_stride(
        &mut after.backing_slice_mut()[columns.start..],
        rows - end,
        trailing_cols,
        stride,
    )
    .expect("LU trailing block within the matrix");
    #[cfg(feature = "sme2-gemm")]
    if blocks.try_lu_packed(diagonal, left, &mut upper, &mut trailing) {
        return;
    }
    blocks
        .solve_lower(diagonal, Diagonal::Unit, upper.reborrow())
        .expect("LU solves a unit-triangular system of matching shape");
    blocks.multiply(
        -T::one(),
        left,
        upper.as_ref(),
        Transpose::None,
        T::one(),
        trailing,
    );
}

/// Solves `op(A) × X = B` using LU factors and pivots from [`getrf`].
///
/// B is overwritten with X. For real scalars, conjugate transpose is the
/// same as transpose. Invalid inputs leave B unchanged.
pub fn getrs<T: LapackScalar>(
    op: Transpose,
    lu: MatrixRef<'_, T>,
    pivots: &[usize],
    b: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    getrs_with_workspace(op, lu, pivots, b, None)
}

pub(crate) fn getrs_with_workspace<T: LapackScalar>(
    op: Transpose,
    lu: MatrixRef<'_, T>,
    pivots: &[usize],
    mut b: MatrixMut<'_, T>,
    mut gemm: Option<&mut GemmWorkspace>,
) -> Result<(), LapackError> {
    check_solve_shapes(lu.shape(), b.rows())?;
    let n = lu.rows();
    check_pivot_length(n, pivots.len())?;
    if n == 0 || b.cols() == 0 {
        return Ok(());
    }
    for (index, &pivot) in pivots.iter().enumerate() {
        if !(index..n).contains(&pivot) {
            return Err(LapackError::InvalidPivot { index, pivot });
        }
    }
    for index in 0..n {
        if lu[(index, index)] == T::zero() {
            return Err(LapackError::Singular { index });
        }
    }
    if op == Transpose::None {
        for (index, &pivot) in pivots.iter().enumerate() {
            swap_rows(&mut b, index, pivot);
        }
        solve_triangle_with_workspace(
            lu,
            op,
            Triangle::Lower,
            Diagonal::Unit,
            b.reborrow(),
            gemm.as_deref_mut(),
        )?;
        solve_triangle_with_workspace(lu, op, Triangle::Upper, Diagonal::NonUnit, b, gemm)?;
    } else {
        solve_triangle_with_workspace(
            lu,
            op,
            Triangle::Upper,
            Diagonal::NonUnit,
            b.reborrow(),
            gemm.as_deref_mut(),
        )?;
        solve_triangle_with_workspace(lu, op, Triangle::Lower, Diagonal::Unit, b.reborrow(), gemm)?;
        for (index, &pivot) in pivots.iter().enumerate().rev() {
            swap_rows(&mut b, index, pivot);
        }
    }
    Ok(())
}

/// Factors a square A with [`getrf`] and solves `A × X = B`.
///
/// A and the pivot buffer retain the factorization. B is overwritten with X
/// only if factorization succeeds.
pub fn gesv<T: LapackScalar>(
    a: MatrixMut<'_, T>,
    pivots: &mut [usize],
    b: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    gesv_with_workspace(a, pivots, b, &mut Vec::new(), None)
}

pub(crate) fn gesv_with_workspace<T: LapackScalar>(
    mut a: MatrixMut<'_, T>,
    pivots: &mut [usize],
    b: MatrixMut<'_, T>,
    panel: &mut Vec<T>,
    mut gemm: Option<&mut GemmWorkspace>,
) -> Result<(), LapackError> {
    check_solve_shapes(a.shape(), b.rows())?;
    getrf_with_workspace(a.reborrow(), pivots, panel, gemm.as_deref_mut())?;
    getrs_with_workspace(Transpose::None, a.as_ref(), pivots, b, gemm)
}
