//! FP32 panels shared by the streaming kernels. Packing runs outside streaming
//! mode, so it only needs ordinary Rust slice operations.
#![forbid(unsafe_code)]

use super::TILE;

/// Pack op(A) in depth-major panels. GEMM uses a short final panel, while
/// SYRK supplies room for a complete zero-padded final panel.
pub(super) fn left(m: usize, k: usize, lda: usize, a: &[f32], transpose: bool, out: &mut [f32]) {
    if m == 0 || k == 0 {
        return;
    }
    for i in (0..m).step_by(TILE) {
        let rows = TILE.min(m - i);
        let panel = &mut out[i * k..];
        if transpose {
            for (dst, src) in panel[..rows * k].chunks_exact_mut(rows).zip(a.chunks(lda)) {
                dst.copy_from_slice(&src[i..i + rows]);
            }
        } else if rows == TILE {
            full_panel(&a[i * lda..], lda, &mut panel[..TILE * k]);
        } else {
            // Derive the pitch from the remaining scratch, including any
            // SYRK padding. The public entry points check the exact length.
            let pitch = panel.len() / k;
            for (p, dst) in panel.chunks_exact_mut(pitch).enumerate() {
                for (value, row) in dst[..rows].iter_mut().zip(a[i * lda..].chunks(lda)) {
                    *value = row[p];
                }
                dst[rows..].fill(0.);
            }
        }
    }
}

/// Transpose 4 x 4 blocks so contiguous loads and stores can vectorize.
fn full_panel(a: &[f32], lda: usize, panel: &mut [f32]) {
    let (columns, _) = panel.as_chunks_mut::<TILE>();
    let (blocks, tail) = columns.as_chunks_mut::<4>();
    // A slab occupies 8 KiB. Bound the destination working set while
    // traversing four input rows contiguously, with one span check per row.
    for (slab, blocks) in blocks.chunks_mut(16).enumerate() {
        let start = 64 * slab;
        for r in (0..TILE).step_by(4) {
            let row = |i: usize| {
                let p = i * lda + start;
                a[p..p + blocks.len() * 4].as_chunks::<4>().0
            };
            let [w, x, y, z] = [row(r), row(r + 1), row(r + 2), row(r + 3)];
            for (p, block) in blocks.iter_mut().enumerate() {
                let values = super::transpose::transpose([w[p], x[p], y[p], z[p]]);
                for j in 0..4 {
                    block[j][r..r + 4].copy_from_slice(&values[j]);
                }
            }
        }
    }
    for (q, column) in tail.iter_mut().enumerate() {
        let p = blocks.len() * 4 + q;
        for (value, row) in column.iter_mut().zip(a.chunks(lda)) {
            *value = row[p];
        }
    }
}

/// Copy adjacent 32-column panels in depth slabs to reuse source pages.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
pub(super) fn right(n: usize, k: usize, b: &[f32], start: usize, out: &mut [f32], slab: usize) {
    for p in (0..k).step_by(slab) {
        let end = (p + slab).min(k);
        let rows = &b[p * n..end * n];
        for (j, panel) in out.chunks_exact_mut(TILE * k).enumerate() {
            let col = start + j * TILE;
            for (dst, src) in panel[p * TILE..end * TILE]
                .chunks_exact_mut(TILE)
                .zip(rows.chunks_exact(n))
            {
                dst.copy_from_slice(&src[col..col + TILE]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn left_panels_match_depth_major_layout_with_and_without_padding() {
        for m in [0_usize, 1, 3, 31, 32, 33, 64, 71] {
            for k in [0_usize, 1, 3, 4, 5, 33, 64, 69, 131] {
                for transpose in [false, true] {
                    let (rows, cols) = if transpose { (k, m) } else { (m, k) };
                    for ld in [cols, cols + 3] {
                        let span = rows.saturating_sub(1) * ld + cols;
                        let a: Vec<_> = (0..span).map(|p| p as f32 + 1.).collect();
                        for height in [m, m.next_multiple_of(TILE)] {
                            if transpose && height != m {
                                continue;
                            }
                            let mut packed = vec![f32::NAN; height * k];
                            left(m, k, ld, &a, transpose, &mut packed);
                            let mut expected = Vec::new();
                            for i in (0..height).step_by(TILE) {
                                for p in 0..k {
                                    for r in i..height.min(i + TILE) {
                                        expected.push(if r >= m {
                                            0.
                                        } else if transpose {
                                            a[p * ld + r]
                                        } else {
                                            a[r * ld + p]
                                        });
                                    }
                                }
                            }
                            assert_eq!(packed, expected);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn right_panels_match_packed_transpose_at_group_offsets() {
        let n = 4 * TILE + 7;
        for k in [1, 8, 9, 31, 32, 35, 101] {
            let b: Vec<_> = (0..n * k).map(|p| p as f32).collect();
            for slab in [8, 32] {
                for start in [0, TILE, 2 * TILE] {
                    let mut packed = vec![f32::NAN; 2 * TILE * k];
                    right(n, k, &b, start, &mut packed, slab);
                    let mut expected = vec![0.; packed.len()];
                    left(2 * TILE, k, n, &b[start..], true, &mut expected);
                    assert_eq!(packed, expected);
                }
            }
        }
    }
}
