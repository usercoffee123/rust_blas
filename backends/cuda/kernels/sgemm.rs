#![no_std]
#![feature(abi_ptx, stdarch_nvptx, core_intrinsics)]
#![allow(internal_features)]
#![deny(unsafe_op_in_unsafe_fn)]
//! Device code. Regenerate sgemm.ptx with build-ptx.sh after edits.

use core::arch::nvptx::*;

/// Compute a compact row-major FP32 product using 4 × 4 register tiles.
/// Adjacent threads handle adjacent columns so each warp reads a contiguous
/// span of B for the common non-transposed case.
///
/// # Safety
/// Launch one grid covering the output, with 32 × 8 threads per block.
/// A, B and C are disjoint device buffers of at least m*k, k*n and m*n
/// floats respectively. Transposed inputs are stored in the reverse shape.
/// C need only be initialized if beta is nonzero.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn sgemm(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    transpose_a: u32,
    transpose_b: u32,
    alpha: f32,
    beta: f32,
) {
    let (m, n, k) = (m as usize, n as usize, k as usize);
    // SAFETY: this entry point runs only in an NVPTX kernel launch.
    let r = unsafe { _block_idx_y() as usize * 32 + _thread_idx_y() as usize };
    let col = unsafe { _block_idx_x() as usize * 128 + _thread_idx_x() as usize };
    if r >= m || col >= n {
        return;
    }
    let (ar, ap) = if transpose_a == 0 { (k, 1) } else { (1, m) };
    let (bp, bc) = if transpose_b == 0 { (n, 1) } else { (1, k) };
    // Invalid lanes in the last tile reuse the first valid input. Their
    // results are discarded, keeping boundary branches out of the hot loop.
    let rows = core::array::from_fn::<_, 4, _>(|i| (r + 8 * i).min(m - 1) * ar);
    let cols = core::array::from_fn::<_, 4, _>(|j| (col + 32 * j).min(n - 1) * bc);
    let mut tile = [[0f32; 4]; 4];
    for p in 0..k {
        // SAFETY: rows and columns are clamped to valid logical coordinates.
        let right = cols.map(|offset| unsafe { *b.add(p * bp + offset) });
        for i in 0..4 {
            // SAFETY: the two strides select A[row,p] or A[p,row].
            let left = unsafe { *a.add(rows[i] + p * ap) };
            for j in 0..4 {
                tile[i][j] = core::intrinsics::fma(left, right[j], tile[i][j]);
            }
        }
    }
    for i in 0..4 {
        let row = r + 8 * i;
        if row >= m {
            break;
        }
        for j in 0..4 {
            let column = col + 32 * j;
            if column >= n {
                break;
            }
            // SAFETY: the bounds above give this thread exclusive ownership
            // of the output element. beta == 0 never reads uninitialized C.
            unsafe {
                let dst = c.add(row * n + column);
                let product = alpha * tile[i][j];
                *dst = if beta == 0. {
                    product
                } else {
                    product + beta * *dst
                };
            }
        }
    }
}
