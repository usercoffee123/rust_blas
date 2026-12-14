//! Matrix and permutation helpers shared by the QR routines.

use crate::{MatrixMut, MatrixRef, MatrixScalar};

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
