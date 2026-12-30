//! Dense LU factorization with partial pivoting and solves from its factors.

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
    let native = depth >= 8 * BLOCK && T::TILED_TRIANGULAR_LEFT && gemm.prefers_wide_f64_panels();
    #[cfg(feature = "threading")]
    let serial = gemm.num_threads().get() == 1;
    #[cfg(not(feature = "threading"))]
    let serial = true;
    // Deeper updates reduce traffic through a large trailing matrix. Keep
    // the inner pivot panels narrow so their searches and updates stay local.
    let outer_block = if !serial && gemm.uses_x86() {
        NATIVE_OUTER_BLOCK / 2
    } else if serial && depth >= 3 * LARGE_SERIAL_NATIVE_OUTER_BLOCK {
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
        && crate::backend::portable::NEON
        && T::TILED_TRIANGULAR_LEFT
        && depth >= 16 * BLOCK
    {
        PORTABLE_SERIAL_BLOCK
    } else {
        BLOCK
    };
    if use_wide_panel {
        if a.rows()
            .checked_mul(outer_block)
            .is_some_and(|count| resize_workspace(panel, count, T::zero()).is_ok())
        {
            block = outer_block;
        } else {
            inner.clear();
        }
    }
    let count = a.rows().checked_mul(block).unwrap_or(0);
    if count == 0 || resize_workspace(panel, count, T::zero()).is_err() {
        let cols = a.cols();
        return factor_lu_panel(&mut a, pivots, 0, cols);
    }
    let mut blocks = BlockGemm::new(Some(gemm));
    let result = factor_lu_blocks(&mut a, pivots, panel, &mut inner, block, &mut blocks);
    report_block_backend(&blocks);
    result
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
        // The last leaf of a tall panel can still span thousands of
        // padded rows. Pack it like its preceding siblings to avoid a
        // stride-sized jump for every candidate in every pivot search.
        let pack_last = cfg!(all(feature = "x86", target_arch = "x86_64"))
            && block == NATIVE_INNER_BLOCK
            && end == a.cols()
            && a.rows() - start >= 4 * NATIVE_INNER_BLOCK;
        let result = if end == depth && inner.is_empty() && !pack_last {
            let cols = a.cols();
            factor_lu_panel(a, swaps, start, cols)
        } else {
            let result = if inner.is_empty() {
                factor_packed_lu_panel(a, swaps, panel, start, end, blocks)
            } else {
                factor_in_place_lu_panel(a, swaps, panel, inner, start, end, blocks)
            };
            update_lu_trailing(a, panel, start, end, blocks);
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
    // Keep the NEON row update on Apple Silicon.
    let result = if width == NATIVE_INNER_BLOCK
        && T::TILED_TRIANGULAR_LEFT
        && !crate::backend::portable::NEON
    {
        let leaf = panel.as_chunks_mut::<NATIVE_INNER_BLOCK>().0;
        #[cfg(all(feature = "x86", target_arch = "x86_64"))]
        let native = if blocks.x86() && rows >= 128 {
            T::try_lu_leaf(leaf, pivots)
        } else {
            None
        };
        #[cfg(not(all(feature = "x86", target_arch = "x86_64")))]
        let native = None;
        native.unwrap_or_else(|| factor_lu_leaf(leaf, pivots))
    } else {
        let mut view = MatrixMut::new(panel, rows, width).expect("packed LU panel");
        factor_lu_panel(&mut view, pivots, 0, width)
    };
    // The packed columns already contain the swaps and overwrite this
    // part of the matrix below. Only replay on the remaining columns.
    replay_panel_pivots(a, pivots, start, end);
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

// A 32-column leaf is tall enough to exceed L1. Choose the next pivot
// while its freshly updated column is still in cache, retaining the first
// maximum even when several rows tie.
fn factor_lu_leaf<T: LapackScalar>(
    panel: &mut [[T; NATIVE_INNER_BLOCK]],
    pivots: &mut [usize],
) -> Result<(), LapackError> {
    let mut first_zero = None;
    let mut selected = None;
    for (k, pivot) in pivots.iter_mut().enumerate() {
        let row = selected.take().unwrap_or_else(|| {
            let mut largest = panel[k][k].pivot_magnitude();
            let mut best = k;
            for (i, row) in panel.iter().enumerate().skip(k + 1) {
                let value = row[k].pivot_magnitude();
                if value > largest {
                    largest = value;
                    best = i;
                }
            }
            best
        });
        *pivot = row;
        panel.swap(k, row);
        let (head, tail) = panel.split_at_mut(k + 1);
        let upper = &head[k];
        let diagonal = upper[k];
        if diagonal == T::zero() {
            first_zero.get_or_insert(k);
            continue;
        }
        let next = k + 1;
        if next == NATIVE_INNER_BLOCK {
            for row in tail {
                row[k] = row[k] / diagonal;
            }
            break;
        }
        let mut best = next;
        let mut largest = 0.;
        for (i, row) in tail.iter_mut().enumerate() {
            let multiplier = row[k] / diagonal;
            row[k] = multiplier;
            for j in next..NATIVE_INNER_BLOCK {
                row[j] = row[j] - multiplier * upper[j];
            }
            let value = row[next].pivot_magnitude();
            if i == 0 || value > largest {
                largest = value;
                best = next + i;
            }
        }
        selected = Some(best);
    }
    first_zero.map_or(Ok(()), |index| Err(LapackError::Singular { index }))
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
            if crate::backend::portable::NEON && T::TILED_TRIANGULAR_LEFT {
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
    blocks: &mut BlockGemm<'_>,
) {
    let width = end - start;
    let (rows, cols) = a.shape();
    let stride = a.row_stride();
    let trailing_cols = cols - end;
    if trailing_cols == 0 {
        return;
    }
    let panel = &mut panel[..(rows - start) * width];
    let (diagonal, left) = panel.split_at(width * width);
    let diagonal = MatrixRef::new(diagonal, width, width).expect("square LU diagonal");
    let left = MatrixRef::new(left, rows - end, width).expect("packed LU panel");
    let (mut before, mut after) = a.split_rows(end);
    let mut upper = MatrixMut::with_stride(
        &mut before.backing_slice_mut()[start * stride + end..],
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
        &mut after.backing_slice_mut()[end..],
        rows - end,
        trailing_cols,
        stride,
    )
    .expect("LU trailing block within the matrix");
    #[cfg(feature = "sme2-gemm")]
    if blocks.try_lu_packed(diagonal, left, &mut upper, &mut trailing) {
        return;
    }
    #[cfg(all(feature = "threading", feature = "x86", target_arch = "x86_64"))]
    let solved = width >= 64
        && blocks
            .row_workspace()
            .is_some_and(|gemm| T::try_lu_panel(gemm, diagonal, upper.reborrow()));
    #[cfg(not(all(feature = "threading", feature = "x86", target_arch = "x86_64")))]
    let solved = false;
    if !solved {
        blocks
            .solve_lower(diagonal, Diagonal::Unit, upper.reborrow())
            .expect("LU solves a unit-triangular system of matching shape");
    }
    blocks.multiply(
        -T::one(),
        left,
        upper.as_ref(),
        Transpose::None,
        T::one(),
        trailing,
    );
}

// Pack columns of the upper panel into independent strips. Each worker
// solves complete groups of 32 columns and writes only its own scratch.
#[cfg(all(feature = "threading", feature = "x86", target_arch = "x86_64"))]
pub(super) fn try_parallel_panel(
    gemm: &mut GemmWorkspace,
    diagonal: MatrixRef<'_, f64>,
    mut upper: MatrixMut<'_, f64>,
) -> bool {
    let workers = gemm.num_threads().get();
    let (n, cols) = upper.shape();
    if !gemm.uses_x86()
        || !gemm.supports_row_jobs()
        || n == 0
        || cols / workers < 64
        || diagonal.shape() != (n, n)
    {
        return false;
    }
    let Some(cpu) = crate::backend::x86::detect().filter(|cpu| cpu.bytes() == 64) else {
        return false;
    };
    let groups = cols.div_ceil(32);
    let Some(length) = groups.checked_mul(n).and_then(|len| len.checked_mul(32)) else {
        return false;
    };
    let mut scratch = Vec::new();
    if resize_workspace(&mut scratch, length, 0.).is_err() {
        return false;
    }
    let mut data = MatrixMut::new(&mut scratch, groups, 32 * n).expect("one row per packed strip");
    let mut jobs = Vec::with_capacity(workers);
    for i in 0..workers {
        let count = groups / workers + usize::from(i < groups % workers);
        let (job, rest) = data.into_split_rows(count);
        jobs.push(job);
        data = rest;
    }
    let input = upper.as_ref();
    gemm.run_row_jobs(jobs, |i, _, mut job| {
        let start = (groups / workers) * i + i.min(groups % workers);
        for j in 0..job.rows() {
            let first = 32 * (start + j);
            let count = 32.min(cols - first);
            let strip = job.row_mut(j).as_chunks_mut::<32>().0;
            for (p, row) in strip.iter_mut().enumerate() {
                row[..count].copy_from_slice(&input.row(p)[first..first + count]);
            }
            blas_rust_x86::solve::unit_lower_panel(
                cpu,
                diagonal.backing_slice(),
                diagonal.row_stride(),
                strip,
            );
        }
    });
    for (j, strip) in scratch.chunks_exact(32 * n).enumerate() {
        let first = 32 * j;
        let count = 32.min(cols - first);
        for (i, row) in strip.chunks_exact(32).enumerate() {
            upper.row_mut(i)[first..first + count].copy_from_slice(&row[..count]);
        }
    }
    super::report_gemm_backend(crate::GemmBackend::Custom(cpu.name()));
    true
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
    gemm: Option<&mut GemmWorkspace>,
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
    // Reuse a single backend across both triangular solves. Narrow solves
    // are cheaper in the direct kernel than packing both sets of panels.
    let mut fallback = None;
    let mut gemm =
        if cfg!(all(feature = "x86", target_arch = "x86_64")) && n >= 256 && b.cols() >= 32 {
            Some(gemm_or_default(gemm, &mut fallback))
        } else {
            gemm
        };
    if op == Transpose::None {
        for (index, &pivot) in pivots.iter().enumerate() {
            swap_rows(&mut b, index, pivot);
        }
        #[cfg(all(feature = "x86", target_arch = "x86_64"))]
        if n >= 128
            && matches!(b.cols(), 1 | 8 | 16 | 32)
            && gemm.as_deref().is_none_or(GemmWorkspace::uses_x86)
            && T::try_lu_solve(lu, &mut b)
        {
            return Ok(());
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

#[cfg(all(feature = "x86", target_arch = "x86_64"))]
pub(super) fn try_solve(lu: MatrixRef<'_, f64>, b: &mut MatrixMut<'_, f64>) -> bool {
    #[cfg(feature = "openblas-bench")]
    if super::benchmark::force_portable() {
        return false;
    }
    let Some(cpu) = crate::backend::x86::detect() else {
        return false;
    };
    let cols = b.cols();
    let Some(data) = b.contiguous_data_mut() else {
        return false;
    };
    match cols {
        1 => solve_vector(cpu, lu, data),
        8 => blas_rust_x86::solve::lu_panel(
            cpu,
            lu.backing_slice(),
            lu.row_stride(),
            data.as_chunks_mut::<8>().0,
        ),
        16 => blas_rust_x86::solve::lu_panel(
            cpu,
            lu.backing_slice(),
            lu.row_stride(),
            data.as_chunks_mut::<16>().0,
        ),
        32 => blas_rust_x86::solve::lu_panel(
            cpu,
            lu.backing_slice(),
            lu.row_stride(),
            data.as_chunks_mut::<32>().0,
        ),
        _ => return false,
    }
    super::report_gemm_backend(crate::GemmBackend::Custom(cpu.name()));
    true
}

#[cfg(all(feature = "x86", target_arch = "x86_64"))]
fn solve_vector(cpu: blas_rust_x86::Cpu, lu: MatrixRef<'_, f64>, x: &mut [f64]) {
    use blas_rust_x86::Real;
    const TILE: usize = 16;
    let n = x.len();
    // Update a whole tile from the solved rows using the native GEMV kernel.
    // Only the dependencies inside the diagonal tile are serial.
    for upper in [false, true] {
        for offset in (0..n).step_by(TILE) {
            let count = TILE.min(n - offset);
            let start = if upper { n - offset - count } else { offset };
            let end = start + count;
            let (pending, known, first) = if upper {
                let (pending, known) = x.split_at_mut(end);
                (&mut pending[start..], known, end)
            } else {
                let (known, pending) = x.split_at_mut(start);
                (&mut pending[..count], known, 0)
            };
            let stride = lu.row_stride();
            f64::gemv(
                cpu,
                &lu.backing_slice()[start * stride + first..],
                stride,
                known,
                pending,
                [-1., 1.],
                false,
            );
            for k in 0..count {
                let i = if upper { count - 1 - k } else { k };
                let row = &lu.row(start + i)[start..end];
                let range = if upper { i + 1..count } else { 0..i };
                let mut value = pending[i];
                for j in range {
                    value -= row[j] * pending[j];
                }
                pending[i] = if upper { value / row[i] } else { value };
            }
        }
    }
}

#[test]
fn fused_leaf_preserves_ties_and_resumes_pivot_search_after_a_zero() {
    const N: usize = NATIVE_INNER_BLOCK;
    let mut panel = [[0.0_f64; N]; N + 3];
    for (i, row) in panel.iter_mut().take(N).enumerate() {
        row[i] = 1.0;
    }
    panel[1][1] = 0.0;
    panel[2][2] = 0.0;
    panel[N][1] = -2.0;
    panel[N + 1][1] = 2.0;
    panel[N + 2][3] = 3.0;
    let mut reference = panel;
    let mut expected = [0; N];
    let mut pivots = [0; N];
    let mut view = MatrixMut::new(reference.as_flattened_mut(), N + 3, N).unwrap();
    let result = factor_lu_panel(&mut view, &mut expected, 0, N);
    assert_eq!(result, Err(LapackError::Singular { index: 2 }));
    assert_eq!(factor_lu_leaf(&mut panel, &mut pivots), result);
    assert_eq!(pivots[1], N);
    assert_eq!(pivots[3], N + 2);
    assert_eq!(pivots, expected);
    assert_eq!(panel, reference);
}

#[cfg(all(test, feature = "x86", target_arch = "x86_64"))]
#[test]
fn vector_leaf_matches_scalar_pivots_and_factor_bits() {
    use blas_rust_x86::{lu::factor_leaf, Cpu};
    let Some(cpu) = Cpu::avx512() else { return };
    let compare = |mut panel: Vec<[f64; 32]>| {
        let mut reference = panel.clone();
        let mut pivots = [0; 32];
        let mut expected = [0; 32];
        let result = factor_lu_leaf(&mut reference, &mut expected);
        let got = factor_leaf(cpu, &mut panel, &mut pivots).unwrap();
        assert_eq!(got.map_err(|index| LapackError::Singular { index }), result);
        assert_eq!(pivots, expected);
        for (&a, &b) in panel.as_flattened().iter().zip(reference.as_flattened()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    };
    let mut seed = 17u64;
    for n in 128..136 {
        let panel = (0..n)
            .map(|_| {
                std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    seed as i64 as f64 / (1u64 << 63) as f64
                })
            })
            .collect();
        compare(panel);
    }
    let mut panel = vec![[0.; 32]; 128];
    for (j, row) in panel.iter_mut().take(32).enumerate() {
        row[j] = 1.;
    }
    // A cross-lane tie, a zero pivot and a subnormal pivot.
    panel[39][0] = -3.;
    panel[40][0] = 3.;
    panel[1][1] = 0.;
    panel[2][2] = f64::from_bits(3);
    panel[113][2] = f64::from_bits(2);
    compare(panel);
}
