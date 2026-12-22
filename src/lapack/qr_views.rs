//! Shared matrix, permutation, and reflector operations for QR.

use super::{LapackError, ReflectorWork};
use crate::{MatrixMut, MatrixRef, MatrixScalar, Side};

pub(super) fn subview<'a, T>(
    a: &'a mut MatrixMut<'_, T>,
    row: usize,
    col: usize,
    rows: usize,
    cols: usize,
) -> MatrixMut<'a, T> {
    let stride = a.row_stride();
    let offset = if rows == 0 || cols == 0 {
        0
    } else {
        row * stride + col
    };
    MatrixMut::with_stride(&mut a.backing_slice_mut()[offset..], rows, cols, stride)
        .expect("subview within its source matrix")
}

pub(super) fn fill_zero<T: MatrixScalar>(mut a: MatrixMut<'_, T>) {
    if a.cols() == 0 {
        return;
    }
    for i in 0..a.rows() {
        a.row_mut(i).fill(T::zero());
    }
}

pub(super) fn identity_permutation(p: &mut [usize]) {
    for (i, entry) in p.iter_mut().enumerate() {
        *entry = i;
    }
}

pub(super) fn read_reflector<T: MatrixScalar>(a: MatrixRef<'_, T>, k: usize, v: &mut [T]) {
    v[0] = T::one();
    for (i, value) in v.iter_mut().enumerate().skip(1) {
        *value = a[(k + i, k)];
    }
}

pub(super) fn form_q<T: MatrixScalar>(
    mut a: MatrixMut<'_, T>,
    tau: &[T],
    scratch: &mut ReflectorWork<T>,
    apply_reflector: impl Fn(Side, &[T], T, MatrixMut<'_, T>, &mut [T]),
    scale_vector: impl Fn(&mut [T], T),
) -> Result<(), LapackError> {
    let (m, n) = a.shape();
    if tau.len() > n || n > m {
        return Err(LapackError::ShapeMismatch);
    }
    if n == 0 {
        return Ok(());
    }
    scratch.prepare(m, n)?;
    let ReflectorWork { vector, work } = scratch;
    for j in tau.len()..n {
        identity_column(&mut a, j);
    }
    for (k, &t) in tau.iter().enumerate().rev() {
        if t == T::zero() {
            identity_column(&mut a, k);
            continue;
        }
        let v = &mut vector[..m - k];
        read_reflector(a.as_ref(), k, v);
        apply_reflector(
            Side::Left,
            v,
            t,
            subview(&mut a, k, k + 1, m - k, n - k - 1),
            work,
        );
        scale_vector(&mut v[1..], -t);
        for (i, &entry) in v.iter().enumerate().skip(1) {
            a[(k + i, k)] = entry;
        }
        a[(k, k)] = T::one() - t;
        for i in 0..k {
            a[(i, k)] = T::zero();
        }
    }
    Ok(())
}

fn identity_column<T: MatrixScalar>(a: &mut MatrixMut<'_, T>, col: usize) {
    for i in 0..a.rows() {
        a[(i, col)] = if i == col { T::one() } else { T::zero() };
    }
}
