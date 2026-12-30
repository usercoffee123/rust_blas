#![no_std]
#![feature(abi_ptx, stdarch_nvptx, core_intrinsics)]
#![allow(internal_features)]
#![deny(unsafe_op_in_unsafe_fn)]
//! Device code. Regenerate sgemm.ptx with build-ptx.sh after edits.

use core::arch::nvptx::*;

/// Compute a compact row-major FP32 product using 8 × 4 register tiles.
/// Adjacent threads handle adjacent columns so each warp reads a contiguous
/// span of B for the common non-transposed case.
///
/// # Safety
/// Launch one grid covering the output, with 32 × 4 threads per block.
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
    // SAFETY: this entry point supplies the matching launch geometry.
    unsafe { product::<8, 2, false>(a, b, c, m, n, k, transpose_a, transpose_b, alpha, beta) }
}

/// Compute C via Cᵀ = op(B)ᵀ op(A)ᵀ. With transposed B, each thread now
/// reads contiguous elements of B along K, reusing them across four rows.
///
/// # Safety
/// Same buffers as `sgemm`, with 16 × 8 threads per block over Cᵀ.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn sgemm_transpose_b(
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
    // SAFETY: the swapped operands and strides describe the same buffers.
    unsafe {
        product::<4, 4, true>(
            b,
            a,
            c,
            n,
            m,
            k,
            1 - transpose_b,
            1 - transpose_a,
            alpha,
            beta,
        )
    }
}

#[inline(always)]
unsafe fn product<const ROWS: usize, const UNROLL: usize, const SWAP: bool>(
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
    let (tx, ty) = if SWAP { (16, 8) } else { (32, 4) };
    let (m, n, k) = (m as usize, n as usize, k as usize);
    // SAFETY: this entry point runs only in an NVPTX kernel launch.
    let r = unsafe { _block_idx_y() as usize * 32 + _thread_idx_y() as usize };
    let col = unsafe { _block_idx_x() as usize * (4 * tx) + _thread_idx_x() as usize };
    if r >= m || col >= n {
        return;
    }
    let (ar, ap) = if transpose_a == 0 { (k, 1) } else { (1, m) };
    let (bp, bc) = if transpose_b == 0 { (n, 1) } else { (1, k) };
    // Invalid lanes in the last tile reuse the last valid input. Their
    // results are discarded, keeping boundary branches out of the hot loop.
    let rows = core::array::from_fn::<_, ROWS, _>(|i| (r + ty * i).min(m - 1) * ar);
    let cols = core::array::from_fn::<_, 4, _>(|j| (col + tx * j).min(n - 1) * bc);
    let mut tile = [[0f32; 4]; ROWS];
    let mut accumulate = |p: usize| {
        // SAFETY: rows and columns are clamped to valid logical coordinates.
        let right = cols.map(|offset| unsafe { *b.add(p * bp + offset) });
        for i in 0..ROWS {
            // SAFETY: the two strides select A[row,p] or A[p,row].
            let left = unsafe { *a.add(rows[i] + p * ap) };
            for j in 0..4 {
                tile[i][j] = core::intrinsics::fma(left, right[j], tile[i][j]);
            }
        }
    };
    let mut start = 0;
    while start + UNROLL <= k {
        for lane in 0..UNROLL {
            accumulate(start + lane);
        }
        start += UNROLL;
    }
    for p in start..k {
        accumulate(p);
    }
    for i in 0..ROWS {
        let row = r + ty * i;
        if row >= m {
            break;
        }
        for j in 0..4 {
            let column = col + tx * j;
            if column >= n {
                break;
            }
            // SAFETY: the bounds above give this thread exclusive ownership
            // of the output element. beta == 0 never reads uninitialized C.
            unsafe {
                let dst = c.add(if SWAP {
                    column * m + row
                } else {
                    row * n + column
                });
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

/// Pack a transposed right operand for contiguous reads in the GEMM loop.
///
/// # Safety
/// Launch 32 × 8 threads per block over (k, n). Source and destination
/// are disjoint device arrays with at least n*k elements each.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn pack_rhs(src: *const f32, dst: *mut f32, k: u32, n: u32) {
    // SAFETY: this entry point runs only in an NVPTX kernel launch.
    let p = unsafe { _block_idx_x() as usize * 32 + _thread_idx_x() as usize };
    let j = unsafe { _block_idx_y() as usize * 8 + _thread_idx_y() as usize };
    let (k, n) = (k as usize, n as usize);
    if p < k && j < n {
        // SAFETY: each thread writes a unique in-bounds (p, j) element.
        unsafe { *dst.add(p * n + j) = *src.add(j * k + p) };
    }
}
