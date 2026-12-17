//! In-place triangular matrix-vector products and solves.

use super::{add_four_rows, gemv_checked, op, transposed, upper, Result, Stored};
use crate::{Diagonal, MatrixError, MatrixRef, MatrixScalar, Transpose, Triangle};

fn triangular_rows<'a, T: MatrixScalar + 'a>(
    triangle: Triangle,
    trans: Transpose,
    unit: bool,
    stored_row: impl Fn(usize) -> (&'a [T], usize, usize),
    x: &mut [T],
    solve: bool,
) {
    let n = x.len();
    let flipped = transposed(trans);
    let forward = upper(triangle) ^ flipped ^ solve;
    for index in 0..n {
        let i = if forward { index } else { n - 1 - index };
        let (row, start, diagonal) = stored_row(i);
        let (coefficients, range) = if upper(triangle) {
            (&row[diagonal + 1..], i + 1..start + row.len())
        } else {
            (&row[..diagonal], start..i)
        };
        if flipped {
            // A transposed matrix row contributes to the matching output column range.
            // The loop direction ensures multiplication uses the original xi, while
            // a solve uses xi after contributions from already solved entries.
            let xi = x[i];
            let mut update = xi;
            if solve {
                if !unit {
                    update = update / op(row[diagonal], trans);
                }
                x[i] = update;
                update = -update;
            } else if !unit {
                x[i] = op(row[diagonal], trans) * xi;
            }
            for (xj, &aij) in x[range].iter_mut().zip(coefficients) {
                *xj = *xj + op(aij, trans) * update;
            }
        } else {
            let sum = crate::matrix::matrix_dot(coefficients, &x[range]);
            x[i] = if solve {
                let residual = x[i] - sum;
                if unit {
                    residual
                } else {
                    residual / row[diagonal]
                }
            } else {
                let diag = if unit { x[i] } else { row[diagonal] * x[i] };
                diag + sum
            };
        }
    }
}

fn triangular_transposed_dense<T: MatrixScalar>(
    triangle: Triangle,
    trans: Transpose,
    unit: bool,
    a: MatrixRef<'_, T>,
    x: &mut [T],
    solve: bool,
) {
    let n = x.len();
    let upper = upper(triangle);
    let forward = upper == solve;
    let row_index = |index| if forward { index } else { n - 1 - index };
    for offset in (0..n).step_by(4) {
        let count = (n - offset).min(4);
        let start = if forward { offset } else { n - offset - count };
        let end = start + count;
        let shared = if upper { end..n } else { 0..start };
        let mut weights = [T::zero(); 4];
        // Finish the dependencies inside the tile before streaming the
        // shared rectangle. Its outputs are outside the active tile.
        for (local, weight) in weights[..count].iter_mut().enumerate() {
            let i = row_index(offset + local);
            let row = a.row(i);
            let xi = x[i];
            *weight = if solve {
                let value = if unit { xi } else { xi / op(row[i], trans) };
                x[i] = value;
                -value
            } else {
                if !unit {
                    x[i] = op(row[i], trans) * xi;
                }
                xi
            };
            let local_columns = if upper { i + 1..end } else { start..i };
            for (out, &value) in x[local_columns.clone()].iter_mut().zip(&row[local_columns]) {
                *out = *out + op(value, trans) * *weight;
            }
        }
        if count == 4 {
            let rows = std::array::from_fn(|r| &a.row(row_index(offset + r))[shared.clone()]);
            add_four_rows(trans, rows, weights, &mut x[shared]);
        } else {
            for (local, weight) in weights[..count].iter().copied().enumerate() {
                let row = &a.row(row_index(offset + local))[shared.clone()];
                for (out, &value) in x[shared.clone()].iter_mut().zip(row) {
                    *out = *out + op(value, trans) * weight;
                }
            }
        }
    }
}

fn triangular_solve_blocked<T: MatrixScalar>(
    triangle: Triangle,
    unit: bool,
    a: MatrixRef<'_, T>,
    x: &mut [T],
) {
    const BLOCK: usize = 32;
    let n = x.len();
    let is_upper = upper(triangle);
    for offset in (0..n).step_by(BLOCK) {
        let width = (n - offset).min(BLOCK);
        let start = if is_upper { n - offset - width } else { offset };
        let end = start + width;
        // Apply the already solved part as a rectangular matrix-vector
        // update. The remaining dependencies are within this diagonal block.
        if offset != 0 {
            let columns = if is_upper { end..n } else { 0..start };
            let (pending, known) = if is_upper {
                let (pending, known) = x.split_at_mut(end);
                (&mut pending[start..], known)
            } else {
                let (known, pending) = x.split_at_mut(start);
                (&mut pending[..width], known)
            };
            gemv_checked(
                Transpose::None,
                -T::one(),
                a.submatrix(start..end, columns),
                known,
                T::one(),
                pending,
            );
        }
        triangular_rows(
            triangle,
            Transpose::None,
            unit,
            |i| (&a.row(start + i)[start..end], 0, i),
            &mut x[start..end],
            true,
        );
    }
}

fn triangular<T: MatrixScalar>(
    triangle: Triangle,
    trans: Transpose,
    diag: Diagonal,
    a: Stored<'_, T>,
    x: &mut [T],
    solve: bool,
) -> Result<()> {
    let n = a.n();
    if x.len() != n {
        return Err(MatrixError::LengthMismatch);
    }
    let unit = matches!(diag, Diagonal::Unit);
    if solve && !unit {
        for i in 0..n {
            if a.at(i, i, triangle) == T::zero() {
                return Err(MatrixError::Singular { index: i });
            }
        }
    }
    match a {
        Stored::Dense(data) => {
            if transposed(trans) && n >= 64 {
                triangular_transposed_dense(triangle, trans, unit, data, x, solve);
            } else if solve && T::TILED_TRIANGULAR_LEFT && n >= 512 {
                triangular_solve_blocked(triangle, unit, data, x);
            } else {
                triangular_rows(triangle, trans, unit, |i| (data.row(i), 0, i), x, solve);
            }
            return Ok(());
        }
        Stored::Banded { data, bandwidth } => {
            triangular_rows(
                triangle,
                trans,
                unit,
                |i| {
                    let row = data.row(i);
                    if upper(triangle) {
                        (&row[..(n - i).min(bandwidth + 1)], i, 0)
                    } else {
                        let count = i.min(bandwidth);
                        (&row[bandwidth - count..=bandwidth], i - count, count)
                    }
                },
                x,
                solve,
            );
            return Ok(());
        }
        Stored::Packed { .. } => {}
    }
    let flipped = transposed(trans);
    let op_upper = upper(triangle) ^ flipped;
    let forward = op_upper ^ solve;
    let k = a.bandwidth();
    for index in 0..n {
        let i = if forward { index } else { n - 1 - index };
        let mut result = x[i];
        let bounds = if op_upper {
            i + 1..i.saturating_add(k).saturating_add(1).min(n)
        } else {
            i.saturating_sub(k)..i
        };
        if !solve && !unit {
            result = op(a.at(i, i, triangle), trans) * result;
        }
        for j in bounds {
            let entry = if flipped {
                a.at(j, i, triangle)
            } else {
                a.at(i, j, triangle)
            };
            let term = op(entry, trans) * x[j];
            result = if solve { result - term } else { result + term };
        }
        if solve && !unit {
            result = result / op(a.at(i, i, triangle), trans);
        }
        x[i] = result;
    }
    Ok(())
}

macro_rules! triangles {
    ($dense:ident, $band:ident, $packed:ident, $solve:literal, $operation:literal) => {
        #[doc = concat!($operation, " using a dense triangular matrix.")]
        ///
        /// The output overwrites `x`. A unit diagonal is not read from storage.
        /// Solves reject an exactly zero non-unit diagonal before writing.
        pub fn $dense<T: MatrixScalar>(
            triangle: Triangle,
            trans: Transpose,
            diag: Diagonal,
            a: MatrixRef<'_, T>,
            x: &mut [T],
        ) -> Result<()> {
            triangular(triangle, trans, diag, Stored::dense(a)?, x, $solve)
        }

        #[doc = concat!($operation, " using a banded triangular matrix.")]
        ///
        /// Each row has at least `bandwidth + 1` columns. The diagonal is at
        /// column 0 for upper storage and at column `bandwidth` for lower storage.
        pub fn $band<T: MatrixScalar>(
            triangle: Triangle,
            trans: Transpose,
            diag: Diagonal,
            a: MatrixRef<'_, T>,
            bandwidth: usize,
            x: &mut [T],
        ) -> Result<()> {
            triangular(
                triangle,
                trans,
                diag,
                Stored::banded(a, bandwidth)?,
                x,
                $solve,
            )
        }

        #[doc = concat!($operation, " using a packed triangular matrix.")]
        ///
        /// Store the selected triangle in row order, including the diagonal.
        pub fn $packed<T: MatrixScalar>(
            triangle: Triangle,
            trans: Transpose,
            diag: Diagonal,
            packed: &[T],
            n: usize,
            x: &mut [T],
        ) -> Result<()> {
            triangular(triangle, trans, diag, Stored::packed(packed, n)?, x, $solve)
        }
    };
}

triangles!(trmv, tbmv, tpmv, false, "Multiplies a vector in place");
triangles!(trsv, tbsv, tpsv, true, "Solves a system in place");
