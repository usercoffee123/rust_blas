//! Cholesky factorization and solves for positive-definite matrices.

use std::mem::size_of;

use crate::{
    level3::{rank_update, trsm, BlockGemm},
    matrix::matrix_dot_adjoint,
    Diagonal, GemmWorkspace, MatrixMut, MatrixRef, Side, Transpose, Triangle,
};

use super::{
    check_solve_shapes, gemm_or_default, report_block_backend, resize_workspace,
    solve_triangle_with_workspace, LapackError, LapackScalar,
};

const BLOCK: usize = 64;
const MEDIUM_BLOCK: usize = 128;
const WIDE_BLOCK: usize = 256;
const RECURSIVE_OUTER_BLOCK: usize = 384;

/// Computes an in-place Cholesky factorization of a symmetric or Hermitian
/// positive-definite matrix.
///
/// Only the selected triangle is accessed. It is overwritten with L
/// for `A = L × Lᴴ` or U for `A = Uᴴ × U`. Only the real part of each
/// input diagonal entry is read. On failure the leading part may already
/// contain factors.
pub fn potrf<T: LapackScalar>(triangle: Triangle, a: MatrixMut<'_, T>) -> Result<(), LapackError> {
    potrf_with_workspace(triangle, a, &mut Vec::new(), None)
}

pub(crate) fn potrf_with_workspace<T: LapackScalar>(
    triangle: Triangle,
    mut a: MatrixMut<'_, T>,
    panel: &mut Vec<T>,
    gemm: Option<&mut GemmWorkspace>,
) -> Result<(), LapackError> {
    check_solve_shapes(a.shape(), a.rows())?;
    if let Some(result) = try_potrf(triangle, &mut a, panel, gemm) {
        return result;
    }
    potrf_unblocked(triangle, a)
}

fn potrf_unblocked<T: LapackScalar>(
    triangle: Triangle,
    mut a: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    match triangle {
        Triangle::Lower => {
            for i in 0..a.rows() {
                for j in 0..i {
                    let (row, previous) = a.row_update(i, j);
                    row[j] = (row[j] - matrix_dot_adjoint(&row[..j], &previous[..j])) / previous[j];
                }
                let row = a.row_mut(i);
                row[i] = T::from_real((row[i] - matrix_dot_adjoint(&row[..i], &row[..i])).real());
                check_positive_pivot(i, row[i])?;
                row[i] = row[i].root_diagonal();
            }
        }
        Triangle::Upper => {
            for k in 0..a.rows() {
                let diagonal = a[(k, k)];
                check_positive_pivot(k, diagonal)?;
                let root = diagonal.root_diagonal();
                let row = a.row_mut(k);
                row[k] = root;
                for entry in &mut row[k + 1..] {
                    *entry = *entry / root;
                }
                for i in k + 1..a.rows() {
                    let (row, upper) = a.row_update(i, k);
                    let scalar = upper[i].conj();
                    for (entry, &u) in row[i..].iter_mut().zip(&upper[i..]) {
                        *entry = *entry - scalar * u;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Solves `A × X = B` using the selected triangle of a Cholesky factor
/// from [`potrf`]. B is overwritten with X.
pub fn potrs<T: LapackScalar>(
    triangle: Triangle,
    factor: MatrixRef<'_, T>,
    b: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    potrs_with_workspace(triangle, factor, b, None)
}

pub(crate) fn potrs_with_workspace<T: LapackScalar>(
    triangle: Triangle,
    factor: MatrixRef<'_, T>,
    mut b: MatrixMut<'_, T>,
    mut gemm: Option<&mut GemmWorkspace>,
) -> Result<(), LapackError> {
    check_solve_shapes(factor.shape(), b.rows())?;
    if b.rows() == 0 || b.cols() == 0 {
        return Ok(());
    }
    for index in 0..factor.rows() {
        check_positive_pivot(index, factor[(index, index)])?;
    }
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    if triangle == Triangle::Lower
        && matches!(b.cols(), 8 | 16 | 32 | 64 | 128)
        && b.rows() >= 32
        && gemm.as_deref().is_none_or(GemmWorkspace::uses_x86)
        && T::try_lower_cholesky_solve(factor, &mut b)
    {
        return Ok(());
    }
    let (first, second) = match triangle {
        Triangle::Lower => (Transpose::None, Transpose::ConjugateTranspose),
        Triangle::Upper => (Transpose::ConjugateTranspose, Transpose::None),
    };
    solve_triangle_with_workspace(
        factor,
        first,
        triangle,
        Diagonal::NonUnit,
        b.reborrow(),
        gemm.as_deref_mut(),
    )?;
    solve_triangle_with_workspace(factor, second, triangle, Diagonal::NonUnit, b, gemm)
}

#[cfg(all(feature = "x86", target_arch = "x86_64"))]
pub(super) fn try_lower_solve(factor: MatrixRef<'_, f64>, b: &mut MatrixMut<'_, f64>) -> bool {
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
    let l = factor.backing_slice();
    let stride = factor.row_stride();
    use blas_rust_x86::solve::lower_cholesky;
    match cols {
        8 => lower_cholesky(cpu, l, stride, data.as_chunks_mut::<8>().0),
        16 => lower_cholesky(cpu, l, stride, data.as_chunks_mut::<16>().0),
        32 => lower_cholesky(cpu, l, stride, data.as_chunks_mut::<32>().0),
        64 => lower_cholesky(cpu, l, stride, data.as_chunks_mut::<64>().0),
        128 => lower_cholesky(cpu, l, stride, data.as_chunks_mut::<128>().0),
        _ => return false,
    }
    super::report_gemm_backend(crate::GemmBackend::Custom(cpu.name()));
    true
}

/// Factors the selected triangle of A with [`potrf`] and solves
/// `A × X = B`. B is overwritten with X only if factorization succeeds.
pub fn posv<T: LapackScalar>(
    triangle: Triangle,
    a: MatrixMut<'_, T>,
    b: MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    posv_with_workspace(triangle, a, b, &mut Vec::new(), None)
}

pub(crate) fn posv_with_workspace<T: LapackScalar>(
    triangle: Triangle,
    mut a: MatrixMut<'_, T>,
    b: MatrixMut<'_, T>,
    panel: &mut Vec<T>,
    mut gemm: Option<&mut GemmWorkspace>,
) -> Result<(), LapackError> {
    check_solve_shapes(a.shape(), b.rows())?;
    potrf_with_workspace(triangle, a.reborrow(), panel, gemm.as_deref_mut())?;
    potrs_with_workspace(triangle, a.as_ref(), b, gemm)
}

fn check_positive_pivot<T: LapackScalar>(index: usize, pivot: T) -> Result<(), LapackError> {
    if !pivot.positive_diagonal() {
        return Err(LapackError::NotPositiveDefinite { index });
    }
    Ok(())
}

fn try_potrf<T: LapackScalar>(
    triangle: Triangle,
    a: &mut MatrixMut<'_, T>,
    panel: &mut Vec<T>,
    gemm: Option<&mut GemmWorkspace>,
) -> Option<Result<(), LapackError>> {
    let n = a.rows();
    if triangle == Triangle::Lower && size_of::<T>() == size_of::<T::Real>() && n >= 16 {
        if n <= 128 {
            return Some(factor_lower_real::<T, 128>(a));
        }
        if n <= 256 {
            return Some(factor_lower_real::<T, 256>(a));
        }
    }
    // Smaller FP32 matrices benefit from the unblocked kernel's locality.
    let crossover = if size_of::<T>() == 4 { 1024 } else { 512 };
    if n < crossover {
        return None;
    }
    let mut fallback = None;
    let gemm = gemm_or_default(gemm, &mut fallback);
    let split_panel_solve = gemm.prefers_wide_f64_panels() && triangle == Triangle::Lower;
    // A wider panel reduces repeated sweeps of the trailing matrix.
    let wide_portable = crate::backend::portable::NEON && triangle == Triangle::Lower;
    let mut block = if n >= 4 * WIDE_BLOCK
        && T::TILED_TRIANGULAR_LEFT
        && (split_panel_solve || wide_portable)
    {
        if split_panel_solve && n > 8 * WIDE_BLOCK {
            WIDE_BLOCK
        } else {
            MEDIUM_BLOCK
        }
    } else {
        BLOCK
    };
    #[cfg(feature = "threading")]
    if gemm.uses_x86() && gemm.num_threads().get() > 1 {
        // Leave more of the trailing matrix for parallel rank updates.
        block = block.min(MEDIUM_BLOCK);
    }
    let mut diagonal_work = Vec::new();
    if block == WIDE_BLOCK
        && n >= 8 * RECURSIVE_OUTER_BLOCK
        && resize_workspace(
            &mut diagonal_work,
            (RECURSIVE_OUTER_BLOCK - MEDIUM_BLOCK) * MEDIUM_BLOCK,
            T::zero(),
        )
        .is_ok()
    {
        block = RECURSIVE_OUTER_BLOCK;
    }
    // Store the off-diagonal factor in row order for the trailing update.
    let len = (n - block).checked_mul(block)?;
    resize_workspace(panel, len, T::zero()).ok()?;
    Some(factor(
        triangle,
        a,
        panel,
        gemm,
        block,
        split_panel_solve,
        &mut diagonal_work,
    ))
}

// Factor four columns at a time, then apply them together to contiguous
// prefixes of the remaining rows. The packed panel stores each column
// contiguously so that the trailing update can use vector loads.
fn factor_lower_real<T: LapackScalar, const CAPACITY: usize>(
    a: &mut MatrixMut<'_, T>,
) -> Result<(), LapackError> {
    const PANEL: usize = 4;
    let n = a.rows();
    let mut packed = [[T::zero(); CAPACITY]; PANEL];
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
    gemm: &mut GemmWorkspace,
    block: usize,
    split_panel_solve: bool,
    diagonal_work: &mut [T],
) -> Result<(), LapackError> {
    let (n, stride) = (a.rows(), a.row_stride());
    let mut rhs = Vec::new();
    let batched = size_of::<T>() == size_of::<f64>() && size_of::<T>() == size_of::<T::Real>();
    for first in (0..n).step_by(block) {
        let end = (first + block).min(n);
        let width = end - first;
        let mut diagonal = MatrixMut::with_stride(
            &mut a.backing_slice_mut()[first * stride + first..],
            width,
            width,
            stride,
        )
        .expect("diagonal block is in bounds");
        let factored = if width > WIDE_BLOCK {
            // Keep the diagonal work cache-local while the outer update
            // sweeps the much larger trailing triangle less often.
            factor(
                triangle,
                &mut diagonal,
                diagonal_work,
                gemm,
                MEDIUM_BLOCK,
                split_panel_solve,
                &mut [],
            )
        } else if block > BLOCK {
            factor_lower_real::<T, WIDE_BLOCK>(&mut diagonal)
        } else {
            potrf_unblocked(triangle, diagonal)
        };
        factored.map_err(|error| match error {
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
        let solved = if block > BLOCK {
            let (before, mut after) = a.split_rows(end);
            let diagonal = before.as_ref().submatrix(first..end, first..end);
            let mut below = MatrixMut::with_stride(
                &mut after.backing_slice_mut()[first..],
                trailing,
                width,
                stride,
            )
            .expect("factor panel fits matrix");
            #[cfg(all(feature = "threading", feature = "x86", target_arch = "x86_64"))]
            let parallel = T::try_cholesky_panel(gemm, diagonal, below.reborrow());
            #[cfg(not(all(feature = "threading", feature = "x86", target_arch = "x86_64")))]
            let parallel = false;
            let mut solver = BlockGemm::new(Some(gemm));
            let done =
                parallel || solver.try_solve_lower(diagonal, Diagonal::NonUnit, &mut below, true);
            report_block_backend(&solver);
            done
        } else {
            false
        };
        let mut blocks = BlockGemm::new(Some(gemm));
        if solved {
            for (i, row) in panel.chunks_exact_mut(width).enumerate() {
                row.copy_from_slice(&a.row(end + i)[first..end]);
            }
        } else if batched
            && trailing >= 64
            && resize_workspace(&mut rhs, trailing * width, T::zero()).is_ok()
        {
            let mut rhs =
                MatrixMut::new(&mut rhs, width, trailing).expect("factor RHS fits scratch");
            match triangle {
                Triangle::Lower => {
                    transpose_panel(a.as_ref().submatrix(end..n, first..end), &mut rhs);
                }
                Triangle::Upper => {
                    for p in 0..width {
                        rhs.row_mut(p).copy_from_slice(&a.row(first + p)[end..]);
                    }
                }
            }
            let factor = a.as_ref().submatrix(first..end, first..end);
            if width > BLOCK {
                blocks
                    .solve_lower(factor, Diagonal::NonUnit, rhs.reborrow())
                    .expect("the factored diagonal panel is nonsingular");
            } else if split_panel_solve && trailing >= 128 {
                solve_lower_panel_blocked(factor, rhs.reborrow(), &mut blocks);
            } else {
                solve_real_panel(factor, rhs.reborrow(), triangle);
            }
            let mut packed = MatrixMut::new(panel, trailing, width).expect("factor panel shape");
            transpose_panel(rhs.as_ref(), &mut packed);
            if triangle == Triangle::Lower {
                for (i, row) in panel.chunks_exact(width).enumerate() {
                    a.row_mut(end + i)[first..end].copy_from_slice(row);
                }
            } else {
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
        report_block_backend(&blocks);
        #[cfg(feature = "threading")]
        if triangle == Triangle::Lower
            && batched
            && trailing >= 768
            && gemm.uses_x86()
            && gemm.supports_row_jobs()
            && trailing / gemm.num_threads().get() >= 96
        {
            parallel_lower_update(gemm, panel, output);
            continue;
        }
        let mut blocks = BlockGemm::new(Some(gemm));
        rank_update(
            -T::one(),
            panel,
            None,
            Transpose::None,
            triangle,
            T::one(),
            output,
            true,
            &mut blocks,
        )
        .expect("factor panel and trailing matrix have matching row counts");
        report_block_backend(&blocks);
    }
    Ok(())
}

// A lower panel consists of independent row solves. Transpose 32 rows at
// a time into private scratch so each worker can use the forward half of
// the vectorized Cholesky solve without a second, matrix-sized transpose.
#[cfg(all(feature = "threading", feature = "x86", target_arch = "x86_64"))]
pub(super) fn try_parallel_panel(
    gemm: &mut GemmWorkspace,
    diagonal: MatrixRef<'_, f64>,
    mut below: MatrixMut<'_, f64>,
) -> bool {
    let workers = gemm.num_threads().get();
    if !gemm.uses_x86()
        || !gemm.supports_row_jobs()
        || diagonal.rows() > MEDIUM_BLOCK
        || below.rows() / workers < 64
        || diagonal.shape() != (below.cols(), below.cols())
    {
        return false;
    }
    let Some(cpu) = crate::backend::x86::detect().filter(|cpu| cpu.bytes() == 64) else {
        return false;
    };
    let groups = below.rows().div_ceil(32);
    let mut jobs = Vec::with_capacity(workers);
    for i in 0..workers {
        let n = (32 * (groups / workers + usize::from(i < groups % workers))).min(below.rows());
        let (job, rest) = below.into_split_rows(n);
        jobs.push(job);
        below = rest;
    }
    gemm.run_row_jobs(jobs, |_, _, mut job| {
        let mut scratch = [[0.; 32]; MEDIUM_BLOCK];
        let packed = &mut scratch[..diagonal.rows()];
        while job.rows() != 0 {
            let count = job.rows().min(32);
            let (mut band, rest) = job.into_split_rows(count);
            for i in 0..count {
                for (column, &entry) in packed.iter_mut().zip(band.row(i)) {
                    column[i] = entry;
                }
            }
            blas_rust_x86::solve::lower_panel(
                cpu,
                diagonal.backing_slice(),
                diagonal.row_stride(),
                packed,
            );
            for i in 0..count {
                for (entry, column) in band.row_mut(i).iter_mut().zip(packed.iter()) {
                    *entry = column[i];
                }
            }
            job = rest;
        }
    });
    super::report_gemm_backend(crate::GemmBackend::Custom(cpu.name()));
    true
}

// Give each worker a contiguous band of the lower triangle. The cumulative
// work up to row r grows as r², so square-root boundaries leave comparable
// work per worker. One pool launch covers both the rectangular and diagonal
// updates, including the small tiles that cannot fill the pool individually.
#[cfg(feature = "threading")]
fn parallel_lower_update<T: LapackScalar>(
    gemm: &mut GemmWorkspace,
    panel: MatrixRef<'_, T>,
    mut output: MatrixMut<'_, T>,
) {
    let (n, k) = panel.shape();
    let workers = gemm.num_threads().get();
    let boundary = |i: usize| {
        if i == workers {
            n
        } else {
            (n as f64 * (i as f64 / workers as f64).sqrt()) as usize
        }
    };
    let mut jobs = Vec::with_capacity(workers);
    for i in 0..workers {
        let (band, rest) = output.into_split_rows(boundary(i + 1) - boundary(i));
        jobs.push(band);
        output = rest;
    }
    #[cfg(feature = "openblas-bench")]
    let backend = std::sync::OnceLock::new();
    gemm.run_row_jobs(jobs, |i, worker, mut band| {
        let start = boundary(i);
        let width = band.rows();
        let stride = band.row_stride();
        let rows = panel.submatrix(start..start + width, 0..k);
        let mut blocks = BlockGemm::new(Some(worker));
        if start != 0 {
            let rectangle = MatrixMut::with_stride(band.backing_slice_mut(), width, start, stride)
                .expect("columns before the diagonal");
            blocks.multiply(
                -T::one(),
                rows,
                panel.submatrix(0..start, 0..k),
                Transpose::Transpose,
                T::one(),
                rectangle,
            );
        }
        let diagonal =
            MatrixMut::with_stride(&mut band.backing_slice_mut()[start..], width, width, stride)
                .expect("square diagonal within the band");
        rank_update(
            -T::one(),
            rows,
            None,
            Transpose::None,
            Triangle::Lower,
            T::one(),
            diagonal,
            true,
            &mut blocks,
        )
        .expect("rank update within the band");
        #[cfg(feature = "openblas-bench")]
        if let Some(name) = blocks.custom_backend() {
            let _ = backend.set(name);
        }
    });
    #[cfg(feature = "openblas-bench")]
    if let Some(name) = backend.into_inner() {
        super::report_gemm_backend(crate::GemmBackend::Custom(name));
    }
}

// Read each cache line in a padded panel before advancing across its rows.
// An entire column at a time can walk thousands of widely spaced lines.
fn transpose_panel<T: Copy>(source: MatrixRef<'_, T>, output: &mut MatrixMut<'_, T>) {
    const TILE: usize = 32;
    let (rows, cols) = source.shape();
    let stride = source.row_stride();
    let data = source.backing_slice();
    for first in (0..rows).step_by(TILE) {
        let end = (first + TILE).min(rows);
        for start in (0..cols).step_by(TILE) {
            for col in start..(start + TILE).min(cols) {
                let input = &data[first * stride + col..(end - 1) * stride + col + 1];
                for (out, &value) in output.row_mut(col)[first..end]
                    .iter_mut()
                    .zip(input.iter().step_by(stride))
                {
                    *out = value;
                }
            }
        }
    }
}

// Use a GEMM update between two 32-column solves when the RHS is wide
// enough to amortize the native kernel's packing and output costs.
fn solve_lower_panel_blocked<T: LapackScalar>(
    factor: MatrixRef<'_, T>,
    mut rhs: MatrixMut<'_, T>,
    blocks: &mut BlockGemm<'_>,
) {
    let half = BLOCK / 2;
    let nrhs = rhs.cols();
    let (first, second) = rhs.backing_slice_mut().split_at_mut(half * nrhs);
    let mut first = MatrixMut::new(first, half, nrhs).expect("first half of the panel");
    let mut second = MatrixMut::new(second, half, nrhs).expect("second half of the panel");
    solve_real_panel(
        factor.submatrix(0..half, 0..half),
        first.reborrow(),
        Triangle::Lower,
    );
    blocks.multiply(
        -T::one(),
        factor.submatrix(half..BLOCK, 0..half),
        first.as_ref(),
        Transpose::None,
        T::one(),
        second.reborrow(),
    );
    solve_real_panel(
        factor.submatrix(half..BLOCK, half..BLOCK),
        second,
        Triangle::Lower,
    );
}

fn solve_real_panel<T: LapackScalar>(
    factor: MatrixRef<'_, T>,
    rhs: MatrixMut<'_, T>,
    triangle: Triangle,
) {
    trsm(
        T::one(),
        factor,
        if triangle == Triangle::Lower {
            Transpose::None
        } else {
            Transpose::Transpose
        },
        Side::Left,
        triangle,
        Diagonal::NonUnit,
        rhs,
    )
    .expect("the factored diagonal panel is nonsingular");
}
