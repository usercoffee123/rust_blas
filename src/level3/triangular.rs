//! Triangular matrix products and solves.

use super::{read, scale, BlockGemm};
use crate::{
    Diagonal, GemmWorkspace, MatrixError, MatrixMut, MatrixRef, MatrixScalar, Side, Transpose,
    Triangle,
};

#[inline]
fn logical_triangle(triangle: Triangle, op: Transpose) -> Triangle {
    match (triangle, op) {
        (triangle, Transpose::None) => triangle,
        (Triangle::Upper, _) => Triangle::Lower,
        (Triangle::Lower, _) => Triangle::Upper,
    }
}

#[inline]
fn square_size<T>(
    a: &MatrixRef<'_, T>,
    b: &MatrixMut<'_, T>,
    side: Side,
) -> Result<usize, MatrixError> {
    let dim = match side {
        Side::Left => b.rows(),
        Side::Right => b.cols(),
    };
    if (dim, dim) != (a.rows(), a.cols()) {
        return Err(MatrixError::ShapeMismatch);
    }
    Ok(dim)
}

#[inline]
fn reverse_if(i: usize, n: usize, reverse: bool) -> usize {
    if reverse {
        n - i - 1
    } else {
        i
    }
}

#[inline]
fn op_diagonal<T: MatrixScalar>(
    a: &MatrixRef<'_, T>,
    op: Transpose,
    diagonal: Diagonal,
    i: usize,
) -> T {
    match diagonal {
        Diagonal::Unit => T::one(),
        Diagonal::NonUnit => read(a, op, i, i),
    }
}

// Stream each source row once per destination row. Keep the original
// dependency and arithmetic order within each element.
fn triangular_left<T: MatrixScalar, const SOLVE: bool>(
    alpha: T,
    a: &MatrixRef<'_, T>,
    op: Transpose,
    upper: bool,
    diagonal: Diagonal,
    b: &mut MatrixMut<'_, T>,
) {
    if crate::matrix::use_tiled_triangular_left::<T>() && a.rows() >= 2 {
        if op == Transpose::None {
            triangular_left_tiled::<T, SOLVE, false>(alpha, a, upper, diagonal, b);
            return;
        }
        if SOLVE && b.cols() >= 4 {
            triangular_left_tiled::<T, SOLVE, true>(alpha, a, upper, diagonal, b);
            return;
        }
    }
    if !SOLVE && op == Transpose::None {
        multiply_triangular_rows(alpha, a, upper, diagonal, b);
        return;
    }
    let dim = a.rows();
    let unit = diagonal == Diagonal::Unit;
    for index in 0..dim {
        let i = reverse_if(index, dim, if SOLVE { upper } else { !upper });
        let diag = op_diagonal(a, op, diagonal, i);
        let factor = if SOLVE { alpha } else { diag };
        for dst in b.row_mut(i) {
            *dst = factor * *dst;
        }

        let peers = if upper { i + 1..dim } else { 0..i };
        let stored_row = a.row(i);
        for p in peers {
            let coefficient = match op {
                Transpose::None => stored_row[p],
                Transpose::Transpose => a.row(p)[i],
                Transpose::ConjugateTranspose => a.row(p)[i].conj(),
            };
            let (dst, src) = b.row_update(i, p);
            for (dst, &src) in dst.iter_mut().zip(src) {
                let value = coefficient * src;
                *dst = if SOLVE { *dst - value } else { *dst + value };
            }
        }
        if SOLVE {
            if !unit {
                for dst in b.row_mut(i) {
                    *dst = *dst / diag;
                }
            }
        } else {
            for dst in b.row_mut(i) {
                *dst = alpha * *dst;
            }
        }
    }
}

fn multiply_triangular_rows<T: MatrixScalar>(
    alpha: T,
    a: &MatrixRef<'_, T>,
    upper: bool,
    diagonal: Diagonal,
    b: &mut MatrixMut<'_, T>,
) {
    for index in 0..a.rows() {
        // Peers on the other side of the destination must still hold the input.
        let row = reverse_if(index, a.rows(), !upper);
        let coefficients = a.row(row);
        let diag = if diagonal == Diagonal::Unit {
            T::one()
        } else {
            coefficients[row]
        };
        let (dst, peers) = b.row_with_peers(row, !upper);
        for value in dst.iter_mut() {
            *value = diag * *value;
        }
        let weights = if upper {
            &coefficients[row + 1..]
        } else {
            &coefficients[..row]
        };
        for (peer, &weight) in weights.iter().enumerate() {
            T::add_scaled_row(weight, peers.row(peer), dst);
        }
        for value in dst {
            *value = alpha * *value;
        }
    }
}

fn triangular_left_tiled<T: MatrixScalar, const SOLVE: bool, const TRANSPOSED: bool>(
    alpha: T,
    a: &MatrixRef<'_, T>,
    upper: bool,
    diagonal: Diagonal,
    b: &mut MatrixMut<'_, T>,
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if SOLVE && !TRANSPOSED && b.cols() == 16 && a.rows() >= 64 {
        if let Some(data) = b.contiguous_data_mut() {
            let (rows, _) = data.as_chunks_mut::<16>();
            solve_left_four_rows(alpha, a, upper, diagonal, rows);
            return;
        }
    }
    match b.cols() {
        1..=3 => triangular_left_registers::<T, SOLVE, TRANSPOSED, 2>(alpha, a, upper, diagonal, b),
        4..=7 => triangular_left_registers::<T, SOLVE, TRANSPOSED, 4>(alpha, a, upper, diagonal, b),
        8..=15 => {
            triangular_left_registers::<T, SOLVE, TRANSPOSED, 8>(alpha, a, upper, diagonal, b)
        }
        _ => triangular_left_registers::<T, SOLVE, TRANSPOSED, 16>(alpha, a, upper, diagonal, b),
    }
}

fn triangular_left_registers<
    T: MatrixScalar,
    const SOLVE: bool,
    const TRANSPOSED: bool,
    const TILE: usize,
>(
    alpha: T,
    a: &MatrixRef<'_, T>,
    upper: bool,
    diagonal: Diagonal,
    b: &mut MatrixMut<'_, T>,
) {
    for index in 0..a.rows() {
        let i = reverse_if(index, a.rows(), if SOLVE { upper } else { !upper });
        let stored = a.row(i);
        let unit = diagonal == Diagonal::Unit;
        let diag = if unit { T::one() } else { stored[i] };
        let factor = if SOLVE { alpha } else { diag };
        let peers = if upper { i + 1..a.rows() } else { 0..i };
        // The register path is enabled only for real FP64. For a
        // transposed solve, borrow coefficients down the stored column.
        let (coefficients, stride) = if TRANSPOSED && !peers.is_empty() {
            let stride = a.row_stride();
            let start = peers.start * stride + i;
            let end = (peers.end - 1) * stride + i + 1;
            (&a.backing_slice()[start..end], stride)
        } else {
            (&stored[peers], 1)
        };
        let (dst, peer_rows) = b.row_with_peers(i, !upper);
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if SOLVE && !TRANSPOSED && (TILE == 8 || TILE == 16) && dst.len() == TILE {
            if let Some(data) = peer_rows.contiguous_data() {
                let (rows, _) = data.as_chunks::<TILE>();
                let (dst, _) = dst.as_chunks_mut::<TILE>();
                let values = dst[0].map(|value| alpha * value);
                // Wider rows use fewer independent accumulators to fit the
                // same number of NEON registers.
                let values = if TILE == 8 {
                    subtract_triangular_rows::<T, TILE, 4>(values, coefficients, rows)
                } else {
                    subtract_triangular_rows::<T, TILE, 2>(values, coefficients, rows)
                };
                dst[0] = if unit {
                    values
                } else {
                    values.map(|value| value / diag)
                };
                continue;
            }
        }
        let mut tiles = dst.chunks_exact_mut(TILE);
        for (tile, dst) in tiles.by_ref().enumerate() {
            let col = tile * TILE;
            let mut v: [T; TILE] = std::array::from_fn(|lane| factor * dst[lane]);
            for (p, &coefficient) in coefficients.iter().step_by(stride).enumerate() {
                let src = &peer_rows.row(p)[col..col + TILE];
                for (v, &src) in v.iter_mut().zip(src) {
                    let value = coefficient * src;
                    *v = if SOLVE { *v - value } else { *v + value };
                }
            }
            for (dst, v) in dst.iter_mut().zip(v) {
                *dst = if SOLVE {
                    if unit {
                        v
                    } else {
                        v / diag
                    }
                } else {
                    alpha * v
                };
            }
        }
        let tail_start = dst.len() / TILE * TILE;
        for (j, dst) in dst[tail_start..].iter_mut().enumerate() {
            let mut v = factor * *dst;
            for (p, &coefficient) in coefficients.iter().step_by(stride).enumerate() {
                let value = coefficient * peer_rows.row(p)[tail_start + j];
                v = if SOLVE { v - value } else { v + value };
            }
            *dst = if SOLVE {
                if unit {
                    v
                } else {
                    v / diag
                }
            } else {
                alpha * v
            };
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn subtract_triangular_rows<T: MatrixScalar, const WIDTH: usize, const GROUP: usize>(
    mut values: [T; WIDTH],
    coefficients: &[T],
    rows: &[[T; WIDTH]],
) -> [T; WIDTH] {
    let (weights, tail) = coefficients.as_chunks::<GROUP>();
    let (groups, remaining) = rows.as_chunks::<GROUP>();
    let mut sums = [[T::zero(); WIDTH]; GROUP];
    for (coefficients, rows) in weights.iter().zip(groups) {
        for ((sum, &coefficient), row) in sums.iter_mut().zip(coefficients).zip(rows) {
            for (value, &rhs) in sum.iter_mut().zip(row) {
                *value = T::triangular_madd(coefficient, rhs, *value);
            }
        }
    }
    for (lane, value) in values.iter_mut().enumerate() {
        let leading = sums[0][lane] + sums[1][lane];
        let sum = if GROUP == 4 {
            leading + (sums[2][lane] + sums[3][lane])
        } else {
            leading
        };
        *value = *value - sum;
    }
    for (&coefficient, row) in tail.iter().zip(remaining) {
        for (value, &rhs) in values.iter_mut().zip(row) {
            *value = *value - coefficient * rhs;
        }
    }
    values
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn solve_left_four_rows<T: MatrixScalar>(
    alpha: T,
    a: &MatrixRef<'_, T>,
    upper: bool,
    diagonal: Diagonal,
    b: &mut [[T; 16]],
) {
    const ROWS: usize = 4;
    for completed in (0..b.len()).step_by(ROWS) {
        let count = ROWS.min(b.len() - completed);
        let first = if upper {
            b.len() - completed - count
        } else {
            completed
        };
        let end = first + count;
        let (preceding, dst) = b.split_at_mut(first);
        let (dst, following) = dst.split_at_mut(count);
        let (solved, peer) = if upper {
            (following, end)
        } else {
            (preceding, 0)
        };
        let panel = std::array::from_fn(|r| {
            if r < count {
                a.row(first + r)
            } else {
                a.row(first)
            }
        });
        subtract_solved_panel::<T, 0>(alpha, &panel, solved, peer, dst);
        subtract_solved_panel::<T, 8>(alpha, &panel, solved, peer, dst);
        for k in 0..count {
            let r = reverse_if(k, count, upper);
            let col = first + r;
            if diagonal == Diagonal::NonUnit {
                dst[r] = dst[r].map(|value| value / panel[r][col]);
            }
            let x = dst[r];
            let updates = if upper { 0..r } else { r + 1..count };
            for q in updates {
                for (value, rhs) in dst[q].iter_mut().zip(x) {
                    *value = *value - panel[q][col] * rhs;
                }
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn subtract_solved_panel<T: MatrixScalar, const START: usize>(
    alpha: T,
    panel: &[&[T]; 4],
    solved: &[[T; 16]],
    first: usize,
    dst: &mut [[T; 16]],
) {
    let [w0, w1, w2, w3] = panel.map(|row| &row[first..first + solved.len()]);
    let mut sums = [[T::zero(); 8]; 4];
    let [s0, s1, s2, s3] = &mut sums;
    for ((((row, &a0), &a1), &a2), &a3) in solved.iter().zip(w0).zip(w1).zip(w2).zip(w3) {
        for lane in 0..8 {
            let x = row[START + lane];
            s0[lane] = T::triangular_madd(a0, x, s0[lane]);
            s1[lane] = T::triangular_madd(a1, x, s1[lane]);
            s2[lane] = T::triangular_madd(a2, x, s2[lane]);
            s3[lane] = T::triangular_madd(a3, x, s3[lane]);
        }
    }
    for (row, sum) in dst.iter_mut().zip(sums) {
        for (entry, update) in row[START..START + 8].iter_mut().zip(sum) {
            *entry = alpha * *entry - update;
        }
    }
}

// Keep diagonal blocks triangular and use GEMM for the rectangular updates.
#[inline(never)]
fn triangular_left_blocked<T: MatrixScalar, const SOLVE: bool, const BLOCK: usize>(
    alpha: T,
    a: &MatrixRef<'_, T>,
    upper: bool,
    diagonal: Diagonal,
    b: &mut MatrixMut<'_, T>,
    blocks: &mut BlockGemm<'_>,
) {
    let dim = a.rows();
    let forward = if SOLVE { !upper } else { upper };
    if SOLVE && alpha != T::one() {
        scale(b, alpha);
    }
    for index in 0..dim.div_ceil(BLOCK) {
        let first = reverse_if(index, dim.div_ceil(BLOCK), !forward) * BLOCK;
        let end = (first + BLOCK).min(dim);
        let diag = a.submatrix(first..end, first..end);
        let (mut before, mut tail) = b.split_rows(first);
        let (mut block, mut after) = tail.split_rows(end - first);
        if crate::matrix::use_tiled_triangular_left::<T>() {
            triangular_left_tiled::<T, SOLVE, false>(T::one(), &diag, upper, diagonal, &mut block);
        } else {
            debug_assert!(!SOLVE);
            multiply_triangular_rows(T::one(), &diag, upper, diagonal, &mut block);
        }
        let (peers, range) = if forward {
            (&mut after, end..dim)
        } else {
            (&mut before, 0..first)
        };
        if range.is_empty() {
            continue;
        }
        if SOLVE {
            let coefficients = a.submatrix(range, first..end);
            let (_, update) = peers.split_rows(0);
            blocks.multiply(
                -T::one(),
                coefficients,
                block.as_ref(),
                Transpose::None,
                T::one(),
                update,
            );
        } else {
            let coefficients = a.submatrix(first..end, range);
            blocks.multiply(
                T::one(),
                coefficients,
                peers.as_ref(),
                Transpose::None,
                T::one(),
                block,
            );
        }
    }
    if !SOLVE && alpha != T::one() {
        scale(b, alpha);
    }
}

fn triangular_right_via_transpose<T: MatrixScalar, const SOLVE: bool>(
    alpha: T,
    a: &MatrixRef<'_, T>,
    upper: bool,
    diagonal: Diagonal,
    b: &mut MatrixMut<'_, T>,
) {
    const WIDTH: usize = 16;
    let dim = a.rows();
    // Transpose the stored coefficient triangle once, so every RHS tile
    // can use the contiguous-row left kernel. This path is bounded to
    // dim <= 256 by its callers. Keep the gather fallback on allocation
    // failure and never read a unit diagonal or the unstored triangle.
    let mut coefficients = Vec::new();
    let (left_a, left_op) = if coefficients.try_reserve_exact(dim * dim).is_ok() {
        coefficients.resize(dim * dim, T::zero());
        let unit = diagonal == Diagonal::Unit;
        for i in 0..dim {
            let stored = a.row(i);
            let cols = if upper {
                i + usize::from(unit)..dim
            } else {
                0..i + usize::from(!unit)
            };
            for j in cols {
                coefficients[j * dim + i] = stored[j];
            }
        }
        (
            MatrixRef::new(&coefficients, dim, dim).expect("transposed triangle shape"),
            Transpose::None,
        )
    } else {
        (*a, Transpose::Transpose)
    };
    let mut data = [T::zero(); 256 * WIDTH];
    for first in (0..b.rows()).step_by(WIDTH) {
        let width = (b.rows() - first).min(WIDTH);
        let mut bt = MatrixMut::new(&mut data[..dim * width], dim, width).unwrap();
        for c in 0..dim {
            for (r, dst) in bt.row_mut(c).iter_mut().enumerate() {
                *dst = b.row(first + r)[c];
            }
        }
        triangular_left::<T, SOLVE>(alpha, &left_a, left_op, !upper, diagonal, &mut bt);
        for c in 0..dim {
            for (r, &src) in bt.row(c).iter().enumerate() {
                b.row_mut(first + r)[c] = src;
            }
        }
    }
}

/// Multiplies a general matrix by a triangular matrix in place.
///
/// Computes `B = alpha * op(A) * B` for the left side or
/// `B = alpha * B * op(A)` for the right side. Unstored entries are
/// ignored, as is the diagonal when specified as unit.
pub fn trmm<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    op: Transpose,
    side: Side,
    triangle: Triangle,
    diagonal: Diagonal,
    b: MatrixMut<'_, T>,
) -> Result<(), MatrixError> {
    triangular::<T, false>(
        alpha,
        a,
        op,
        side,
        triangle,
        diagonal,
        b,
        &mut BlockGemm::new(None),
    )
}

/// Solves `op(A) * X = alpha * B` (left side) or
/// `X * op(A) = alpha * B` (right side), overwriting `B` with `X`.
///
/// A zero non-unit diagonal is rejected before writing any elements. If
/// `alpha` is zero, the output is set to zero without reading `A` or `B`.
pub fn trsm<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    op: Transpose,
    side: Side,
    triangle: Triangle,
    diagonal: Diagonal,
    b: MatrixMut<'_, T>,
) -> Result<(), MatrixError> {
    triangular::<T, true>(
        alpha,
        a,
        op,
        side,
        triangle,
        diagonal,
        b,
        &mut BlockGemm::new(None),
    )
}

fn triangular<T: MatrixScalar, const SOLVE: bool>(
    alpha: T,
    a: MatrixRef<'_, T>,
    op: Transpose,
    side: Side,
    triangle: Triangle,
    diagonal: Diagonal,
    mut b: MatrixMut<'_, T>,
    blocks: &mut BlockGemm<'_>,
) -> Result<(), MatrixError> {
    let dim = square_size(&a, &b, side)?;
    if b.rows() == 0 || b.cols() == 0 {
        return Ok(());
    }
    if alpha == T::zero() {
        scale(&mut b, T::zero());
        return Ok(());
    }
    let unit = matches!(diagonal, Diagonal::Unit);
    if SOLVE && !unit {
        for i in 0..dim {
            if op_diagonal(&a, op, diagonal, i) == T::zero() {
                return Err(MatrixError::Singular { index: i });
            }
        }
    }
    let upper = logical_triangle(triangle, op) == Triangle::Upper;
    let tiled = crate::matrix::use_tiled_triangular_left::<T>() && op == Transpose::None;
    #[cfg(feature = "sme2-gemm")]
    if !SOLVE
        && side == Side::Left
        && op == Transpose::None
        && alpha == T::one()
        && blocks.workspace.as_deref_mut().is_some_and(|workspace| {
            T::workspace_triangular_multiply(workspace, a, upper, diagonal, &mut b)
        })
    {
        blocks.used_sme = true;
        return Ok(());
    }
    #[cfg(feature = "sme2-gemm")]
    if SOLVE
        && tiled
        && side == Side::Left
        && alpha == T::one()
        && dim >= 128
        && (9..=16).contains(&b.cols())
        && blocks.workspace.as_deref_mut().is_some_and(|workspace| {
            T::workspace_narrow_solve(workspace, a, diagonal, &mut b, upper)
        })
    {
        blocks.used_sme = true;
        return Ok(());
    }
    #[cfg(feature = "sme2-gemm")]
    if SOLVE
        && tiled
        && side == Side::Left
        && upper
        && alpha == T::one()
        && b.cols() >= 64
        && blocks
            .workspace
            .as_deref_mut()
            .is_some_and(|workspace| T::workspace_upper_solve(workspace, a, diagonal, &mut b))
    {
        blocks.used_sme = true;
        return Ok(());
    }
    let block_cols = if blocks
        .workspace
        .as_deref()
        .is_some_and(GemmWorkspace::prefers_wide_f64_panels)
    {
        32
    } else {
        64
    };
    match side {
        Side::Left if tiled && dim >= 128 && b.cols() >= block_cols => {
            triangular_left_blocked::<T, SOLVE, 64>(alpha, &a, upper, diagonal, &mut b, blocks);
        }
        #[cfg(feature = "sme2-gemm")]
        Side::Left
            if !SOLVE
                && op == Transpose::None
                && std::mem::size_of::<T>() != std::mem::size_of::<T::Real>()
                && dim >= 64
                && b.cols() >= 32
                && blocks.native() =>
        {
            triangular_left_blocked::<T, false, 32>(alpha, &a, upper, diagonal, &mut b, blocks);
        }
        Side::Left => triangular_left::<T, SOLVE>(alpha, &a, op, upper, diagonal, &mut b),
        Side::Right if tiled && (32..=256).contains(&dim) && b.rows() >= 16 => {
            triangular_right_via_transpose::<T, SOLVE>(alpha, &a, upper, diagonal, &mut b);
        }
        Side::Right => {
            for index in 0..dim {
                // Multiply reads original peers. Solve reads already solved peers.
                let j = reverse_if(index, dim, upper != SOLVE);
                let peers = if upper { 0..j } else { j + 1..dim };
                let diag = op_diagonal(&a, op, diagonal, j);
                for i in 0..b.rows() {
                    let rhs = b[(i, j)];
                    let mut v = if SOLVE { alpha * rhs } else { rhs * diag };
                    for p in peers.clone() {
                        let peer = b[(i, p)] * read(&a, op, p, j);
                        v = if SOLVE { v - peer } else { v + peer };
                    }
                    b[(i, j)] = if !SOLVE {
                        alpha * v
                    } else if unit {
                        v
                    } else {
                        v / diag
                    };
                }
            }
        }
    }
    Ok(())
}

impl GemmWorkspace {
    /// Multiplies by a triangular matrix using this workspace for rectangular updates.
    /// Returns true if an accelerated update ran.
    pub fn trmm<T: MatrixScalar>(
        &mut self,
        alpha: T,
        a: MatrixRef<'_, T>,
        op: Transpose,
        side: Side,
        triangle: Triangle,
        diagonal: Diagonal,
        b: MatrixMut<'_, T>,
    ) -> Result<bool, MatrixError> {
        let mut blocks = BlockGemm::new(Some(self));
        triangular::<T, false>(alpha, a, op, side, triangle, diagonal, b, &mut blocks)?;
        Ok(blocks.used_acceleration())
    }

    /// Solves a triangular system with the workspace's selected backend.
    /// Returns true if the backend accelerated the solve or its rectangular updates.
    pub fn trsm<T: MatrixScalar>(
        &mut self,
        alpha: T,
        a: MatrixRef<'_, T>,
        op: Transpose,
        side: Side,
        triangle: Triangle,
        diagonal: Diagonal,
        b: MatrixMut<'_, T>,
    ) -> Result<bool, MatrixError> {
        let mut blocks = BlockGemm::new(Some(self));
        triangular::<T, true>(alpha, a, op, side, triangle, diagonal, b, &mut blocks)?;
        Ok(blocks.used_acceleration())
    }
}

impl BlockGemm<'_> {
    pub(crate) fn solve_lower<T: MatrixScalar>(
        &mut self,
        a: MatrixRef<'_, T>,
        diagonal: Diagonal,
        mut b: MatrixMut<'_, T>,
    ) -> Result<(), MatrixError> {
        if self.try_solve_lower(a, diagonal, &mut b, false) {
            return Ok(());
        }
        triangular::<T, true>(
            T::one(),
            a,
            Transpose::None,
            Side::Left,
            Triangle::Lower,
            diagonal,
            b,
            self,
        )
    }
}
