//! Bunch–Kaufman symmetric and Hermitian indefinite factorizations.

use super::{subtract_row, swap_rows};
use crate::{
    lapack::{check_pivot_length, resize_workspace, LapackError, LapackReal, LapackScalar},
    MatrixMut, MatrixRef, Triangle,
};

/// A zero-based pivot recorded by a symmetric or Hermitian indefinite factor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SymmetricPivot {
    /// A 1-by-1 block. Swap the block's row with the indicated row.
    Single(usize),
    /// A 2-by-2 block, recorded identically in both positions of the block.
    /// Swap the second row in factorization order with the indicated row.
    Pair(usize),
}

impl Default for SymmetricPivot {
    fn default() -> Self {
        Self::Single(0)
    }
}

/// Computes a Bunch–Kaufman factorization of a symmetric indefinite matrix.
///
/// A must be square. The selected triangle holds D's 1-by-1 and 2-by-2
/// blocks and triangular multipliers on return. Pivots record row and
/// column permutations in factorization order, which runs from the top
/// for lower storage and from the bottom for upper storage. The other
/// triangle and matrix padding stay untouched.
pub fn sytrf<T: LapackScalar>(
    triangle: Triangle,
    a: MatrixMut<'_, T>,
    pivots: &mut [SymmetricPivot],
) -> Result<(), LapackError>
where
    T::Real: LapackReal,
{
    factor(triangle, a, pivots, false)
}

/// Computes a Bunch–Kaufman factorization of a Hermitian indefinite matrix.
///
/// Storage and pivots follow [`sytrf`]. Only the real part of the input
/// diagonal is used. The selected triangle encodes the factors of A
/// with an adjoint triangular factor.
pub fn hetrf<T: LapackScalar>(
    triangle: Triangle,
    a: MatrixMut<'_, T>,
    pivots: &mut [SymmetricPivot],
) -> Result<(), LapackError>
where
    T::Real: LapackReal,
{
    factor(triangle, a, pivots, true)
}

/// Solves a symmetric system from [`sytrf`] factors.
pub fn sytrs<T: LapackScalar>(
    triangle: Triangle,
    factors: MatrixRef<'_, T>,
    pivots: &[SymmetricPivot],
    b: MatrixMut<'_, T>,
) -> Result<(), LapackError>
where
    T::Real: LapackReal,
{
    solve(triangle, factors, pivots, b, false)
}

/// Solves a Hermitian system from [`hetrf`] factors.
pub fn hetrs<T: LapackScalar>(
    triangle: Triangle,
    factors: MatrixRef<'_, T>,
    pivots: &[SymmetricPivot],
    b: MatrixMut<'_, T>,
) -> Result<(), LapackError>
where
    T::Real: LapackReal,
{
    solve(triangle, factors, pivots, b, true)
}

/// Factors and solves a symmetric indefinite system in place.
///
/// B is unchanged if factorization fails. A and the pivot buffer hold
/// the factors for repeated solves with [`sytrs`].
pub fn sysv<T: LapackScalar>(
    triangle: Triangle,
    mut a: MatrixMut<'_, T>,
    pivots: &mut [SymmetricPivot],
    b: MatrixMut<'_, T>,
) -> Result<(), LapackError>
where
    T::Real: LapackReal,
{
    if a.rows() != b.rows() {
        return Err(LapackError::ShapeMismatch);
    }
    sytrf(triangle, a.reborrow(), pivots)?;
    sytrs(triangle, a.as_ref(), pivots, b)
}

/// Factors and solves a Hermitian indefinite system in place.
///
/// B is unchanged if factorization fails. A and the pivot buffer hold
/// the factors for repeated solves with [`hetrs`].
pub fn hesv<T: LapackScalar>(
    triangle: Triangle,
    mut a: MatrixMut<'_, T>,
    pivots: &mut [SymmetricPivot],
    b: MatrixMut<'_, T>,
) -> Result<(), LapackError>
where
    T::Real: LapackReal,
{
    if a.rows() != b.rows() {
        return Err(LapackError::ShapeMismatch);
    }
    hetrf(triangle, a.reborrow(), pivots)?;
    hetrs(triangle, a.as_ref(), pivots, b)
}

#[derive(Clone, Copy)]
struct Order {
    n: usize,
    triangle: Triangle,
    adjoint: bool,
}

impl Order {
    #[inline]
    fn index(self, i: usize) -> usize {
        match self.triangle {
            Triangle::Upper => self.n - 1 - i,
            Triangle::Lower => i,
        }
    }

    #[inline]
    fn conj<T: LapackScalar>(self, value: T) -> T {
        if self.adjoint {
            value.conj()
        } else {
            value
        }
    }

    /// Logical lower-triangle coordinates, even with upper storage.
    #[inline]
    fn stored<T: LapackScalar>(self, a: MatrixRef<'_, T>, i: usize, j: usize) -> T {
        debug_assert!(i >= j);
        a[(self.index(i), self.index(j))]
    }

    #[inline]
    fn get<T: LapackScalar>(self, a: MatrixRef<'_, T>, i: usize, j: usize) -> T {
        if i >= j {
            self.stored(a, i, j)
        } else {
            self.conj(self.stored(a, j, i))
        }
    }

    #[inline]
    fn set<T: LapackScalar>(self, a: &mut MatrixMut<'_, T>, i: usize, j: usize, value: T) {
        if i >= j {
            a[(self.index(i), self.index(j))] = if i == j && self.adjoint {
                T::from_real(value.real())
            } else {
                value
            };
        } else {
            a[(self.index(j), self.index(i))] = self.conj(value);
        }
    }

    fn swap<T: LapackScalar>(self, a: &mut MatrixMut<'_, T>, first: usize, i: usize, j: usize) {
        if i == j {
            return;
        }
        for k in first..self.n {
            if k != i && k != j {
                let x = self.get(a.as_ref(), i, k);
                let y = self.get(a.as_ref(), j, k);
                self.set(a, i, k, y);
                self.set(a, j, k, x);
            }
        }
        let x = self.stored(a.as_ref(), i, i);
        let y = self.stored(a.as_ref(), j, j);
        let crossing = self.get(a.as_ref(), j, i);
        self.set(a, i, i, y);
        self.set(a, j, j, x);
        self.set(a, i, j, crossing);
    }
}

fn choose_pivot<T: LapackScalar>(order: Order, a: MatrixRef<'_, T>, k: usize) -> (usize, usize) {
    const ALPHA: f64 = 0.640_388_203_202_207_6; // (1 + sqrt(17)) / 8.
    let diagonal = order.stored(a, k, k).pivot_magnitude();
    let mut row = k;
    let mut column_max = 0.;
    for i in k + 1..order.n {
        let magnitude = order.stored(a, i, k).pivot_magnitude();
        if magnitude > column_max {
            column_max = magnitude;
            row = i;
        }
    }
    if row == k || diagonal >= ALPHA * column_max {
        return (1, k);
    }
    let row_max = (k..order.n)
        .filter(|&j| j != row)
        .map(|j| order.get(a, row, j).pivot_magnitude())
        .fold(0., f64::max);
    if diagonal >= ALPHA * column_max * (column_max / row_max) {
        (1, k)
    } else if order.stored(a, row, row).pivot_magnitude() >= ALPHA * row_max {
        (1, row)
    } else {
        (2, row)
    }
}

// Scale the 2-by-2 block before taking its determinant. The off-diagonal
// entries are stored separately so the same solve can be used on rows
// during factorization and on columns during substitution.
#[derive(Clone, Copy)]
struct Pair<T> {
    a: T,
    b: T,
    c: T,
    d: T,
    scale: T,
    determinant: T,
}

impl<T: LapackScalar> Pair<T>
where
    T::Real: LapackReal,
{
    fn from_factor(order: Order, a: MatrixRef<'_, T>, k: usize) -> Option<Self> {
        let a11 = order.stored(a, k, k);
        let a21 = order.stored(a, k + 1, k);
        let a22 = order.stored(a, k + 1, k + 1);
        let magnitude = a11
            .pivot_magnitude()
            .max(a21.pivot_magnitude())
            .max(a22.pivot_magnitude())
            .min(f64::MAX);
        if magnitude == 0. {
            return None;
        }
        let mut scale = T::Real::from_f64(magnitude);
        if !scale.is_finite() {
            scale = T::Real::from_f64(magnitude * 0.5);
        }
        let scale = T::from_real(scale);
        let (a, b, c, d) = (
            a11 / scale,
            order.conj(a21) / scale,
            a21 / scale,
            a22 / scale,
        );
        let mut determinant = a * d - b * c;
        if order.adjoint {
            determinant = T::from_real(determinant.real());
        }
        if determinant == T::zero() {
            None
        } else {
            Some(Self {
                a,
                b,
                c,
                d,
                scale,
                determinant,
            })
        }
    }

    #[inline]
    fn row(self, x: T, y: T) -> (T, T) {
        let (x, y) = (x / self.scale, y / self.scale);
        (
            (x * self.d - y * self.c) / self.determinant,
            (y * self.a - x * self.b) / self.determinant,
        )
    }

    #[inline]
    fn column(self, x: T, y: T) -> (T, T) {
        let (x, y) = (x / self.scale, y / self.scale);
        (
            (x * self.d - y * self.b) / self.determinant,
            (y * self.a - x * self.c) / self.determinant,
        )
    }
}

fn factor<T: LapackScalar>(
    triangle: Triangle,
    mut a: MatrixMut<'_, T>,
    pivots: &mut [SymmetricPivot],
    adjoint: bool,
) -> Result<(), LapackError>
where
    T::Real: LapackReal,
{
    let (n, cols) = a.shape();
    if cols != n {
        return Err(LapackError::ShapeMismatch);
    }
    check_pivot_length(n, pivots.len())?;
    // Copy pivot columns once so every trailing row update reads contiguous
    // slices. Keep the two columns separate for 2-by-2 pivots.
    let mut x = Vec::new();
    let mut y = Vec::new();
    resize_workspace(&mut x, n, T::zero())?;
    resize_workspace(&mut y, n, T::zero())?;
    let order = Order {
        n,
        triangle,
        adjoint,
    };
    if adjoint {
        for i in 0..n {
            a[(i, i)] = T::from_real(a[(i, i)].real());
        }
    }
    let mut first_zero = None;
    let mut k = 0;
    while k < n {
        let (width, pivot) = choose_pivot(order, a.as_ref(), k);
        order.swap(&mut a, k, k + width - 1, pivot);
        let output_pivot = order.index(pivot);
        if width == 1 {
            pivots[order.index(k)] = SymmetricPivot::Single(output_pivot);
            let diagonal = order.stored(a.as_ref(), k, k);
            if diagonal == T::zero() {
                first_zero.get_or_insert(order.index(k));
            } else {
                update_single(order, &mut a, k, diagonal, &mut x);
            }
        } else {
            pivots[order.index(k)] = SymmetricPivot::Pair(output_pivot);
            pivots[order.index(k + 1)] = SymmetricPivot::Pair(output_pivot);
            if let Some(pair) = Pair::from_factor(order, a.as_ref(), k) {
                update_pair(order, &mut a, k, pair, &mut x, &mut y);
            } else {
                first_zero.get_or_insert(order.index(k));
            }
        }
        k += width;
    }
    match first_zero {
        Some(index) => Err(LapackError::Singular { index }),
        None => Ok(()),
    }
}

impl Order {
    fn trailing_row(self, first: usize, i: usize) -> std::ops::Range<usize> {
        match self.triangle {
            Triangle::Lower => first..i + 1,
            Triangle::Upper => self.index(i)..self.n - first,
        }
    }

    fn copy_column<T: LapackScalar>(
        self,
        a: MatrixRef<'_, T>,
        k: usize,
        first: usize,
        out: &mut [T],
    ) {
        for j in first..self.n {
            out[self.index(j)] = self.conj(self.stored(a, j, k));
        }
    }

    fn real_diagonal<T: LapackScalar>(self, row: &mut [T], i: usize) {
        if self.adjoint {
            row[i] = T::from_real(row[i].real());
        }
    }
}

fn update_single<T: LapackScalar>(
    order: Order,
    a: &mut MatrixMut<'_, T>,
    k: usize,
    diagonal: T,
    x: &mut [T],
) {
    order.copy_column(a.as_ref(), k, k + 1, x);
    for i in k + 1..order.n {
        let factor = order.stored(a.as_ref(), i, k) / diagonal;
        let range = order.trailing_row(k + 1, i);
        let row = a.row_mut(order.index(i));
        for (entry, &value) in row[range.clone()].iter_mut().zip(&x[range]) {
            *entry = *entry - factor * value;
        }
        order.real_diagonal(row, order.index(i));
        row[order.index(k)] = factor;
    }
}

fn update_pair<T: LapackScalar>(
    order: Order,
    a: &mut MatrixMut<'_, T>,
    k: usize,
    pair: Pair<T>,
    x: &mut [T],
    y: &mut [T],
) where
    T::Real: LapackReal,
{
    order.copy_column(a.as_ref(), k, k + 2, x);
    order.copy_column(a.as_ref(), k + 1, k + 2, y);
    for i in k + 2..order.n {
        let (left, right) = pair.row(
            order.stored(a.as_ref(), i, k),
            order.stored(a.as_ref(), i, k + 1),
        );
        let range = order.trailing_row(k + 2, i);
        let row = a.row_mut(order.index(i));
        for ((entry, &u), &v) in row[range.clone()]
            .iter_mut()
            .zip(&x[range.clone()])
            .zip(&y[range])
        {
            *entry = *entry - left * u - right * v;
        }
        order.real_diagonal(row, order.index(i));
        row[order.index(k)] = left;
        row[order.index(k + 1)] = right;
    }
}

fn pivot_at(
    order: Order,
    pivots: &[SymmetricPivot],
    k: usize,
) -> Result<(usize, usize), LapackError> {
    let index = order.index(k);
    let (width, pivot) = match pivots[index] {
        SymmetricPivot::Single(pivot) => (1, pivot),
        SymmetricPivot::Pair(pivot) => {
            if k + 1 == order.n || pivots[order.index(k + 1)] != SymmetricPivot::Pair(pivot) {
                return Err(LapackError::InvalidPivot { index, pivot });
            }
            (2, pivot)
        }
    };
    if pivot >= order.n || order.index(pivot) < k + width - 1 {
        return Err(LapackError::InvalidPivot { index, pivot });
    }
    Ok((width, pivot))
}

// Keep each pivot row local across the sweep. Fixed widths let the
// compiler vectorize across right-hand sides without changing the order
// of the updates to any entry. Upper storage reverses the row walk.
fn update_rows<T: LapackScalar, const BACKWARD: bool>(
    order: Order,
    a: MatrixRef<'_, T>,
    b: &mut MatrixMut<'_, T>,
    start: usize,
    end: usize,
) {
    fn fixed<T: LapackScalar, const N: usize, const BACKWARD: bool>(
        order: Order,
        a: MatrixRef<'_, T>,
        b: &mut MatrixMut<'_, T>,
        start: usize,
        end: usize,
    ) {
        for i in start..end {
            let pivot = order.index(i);
            let mut row: [T; N] = b.row(pivot).try_into().unwrap();
            for j in end..order.n {
                let other = order.index(j);
                let scale = a[(other, pivot)];
                if BACKWARD {
                    let scale = order.conj(scale);
                    let src: &[T; N] = b.row(other).try_into().unwrap();
                    for c in 0..N {
                        row[c] = row[c] - scale * src[c];
                    }
                } else {
                    let dst: &mut [T; N] = b.row_mut(other).try_into().unwrap();
                    for c in 0..N {
                        dst[c] = dst[c] - scale * row[c];
                    }
                }
            }
            if BACKWARD {
                b.row_mut(pivot).copy_from_slice(&row);
            }
        }
    }

    match b.cols() {
        1 => fixed::<T, 1, BACKWARD>(order, a, b, start, end),
        4 => fixed::<T, 4, BACKWARD>(order, a, b, start, end),
        8 => fixed::<T, 8, BACKWARD>(order, a, b, start, end),
        16 => fixed::<T, 16, BACKWARD>(order, a, b, start, end),
        _ => {
            for i in start..end {
                for j in end..order.n {
                    let (p, q) = (order.index(i), order.index(j));
                    let scale = a[(q, p)];
                    if BACKWARD {
                        subtract_row(b, p, q, order.conj(scale));
                    } else {
                        subtract_row(b, q, p, scale);
                    }
                }
            }
        }
    }
}

fn solve<T: LapackScalar>(
    triangle: Triangle,
    a: MatrixRef<'_, T>,
    pivots: &[SymmetricPivot],
    mut b: MatrixMut<'_, T>,
    adjoint: bool,
) -> Result<(), LapackError>
where
    T::Real: LapackReal,
{
    let (n, cols) = a.shape();
    if cols != n || b.rows() != n {
        return Err(LapackError::ShapeMismatch);
    }
    check_pivot_length(n, pivots.len())?;
    if b.cols() == 0 {
        return Ok(());
    }
    let order = Order {
        n,
        triangle,
        adjoint,
    };

    // Reject malformed or singular factors before overwriting B.
    let mut k = 0;
    while k < n {
        let (width, _) = pivot_at(order, pivots, k)?;
        let singular = if width == 1 {
            order.stored(a, k, k) == T::zero()
        } else {
            Pair::from_factor(order, a, k).is_none()
        };
        if singular {
            return Err(LapackError::Singular {
                index: order.index(k),
            });
        }
        k += width;
    }

    let mut k = 0;
    while k < n {
        let (width, pivot) = pivot_at(order, pivots, k)?;
        swap_rows(&mut b, order.index(k + width - 1), pivot);
        update_rows::<T, false>(order, a, &mut b, k, k + width);
        if width == 1 {
            let diagonal = order.stored(a, k, k);
            for value in b.row_mut(order.index(k)) {
                *value = *value / diagonal;
            }
        } else {
            let pair = Pair::from_factor(order, a, k).expect("validated 2-by-2 block");
            let (left, right) = (order.index(k), order.index(k + 1));
            for j in 0..b.cols() {
                let (x, y) = pair.column(b[(left, j)], b[(right, j)]);
                b[(left, j)] = x;
                b[(right, j)] = y;
            }
        }
        k += width;
    }

    let mut end = n;
    while end > 0 {
        let width = match pivots[order.index(end - 1)] {
            SymmetricPivot::Single(_) => 1,
            SymmetricPivot::Pair(_) => 2,
        };
        let k = end - width;
        let (_, pivot) = pivot_at(order, pivots, k)?;
        update_rows::<T, true>(order, a, &mut b, k, end);
        swap_rows(&mut b, order.index(end - 1), pivot);
        end = k;
    }
    Ok(())
}
