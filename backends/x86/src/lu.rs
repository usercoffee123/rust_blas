//! Partial pivoting on a packed FP64 panel.

use crate::Cpu;
use std::arch::x86_64::*;

/// Factor a 32-column panel, returning the first singular pivot if present.
/// Unsupported CPUs leave the panel and pivot storage untouched.
pub fn factor_leaf(
    cpu: Cpu,
    rows: &mut [[f64; 32]],
    pivots: &mut [usize],
) -> Option<Result<(), usize>> {
    if !cpu.wide || rows.len() < 32 || pivots.len() != 32 {
        return None;
    }
    // SAFETY: the CPU token confirms AVX-512 support.
    Some(unsafe { factor(rows, pivots) })
}

#[target_feature(enable = "avx512f")]
unsafe fn factor(rows: &mut [[f64; 32]], pivots: &mut [usize]) -> Result<(), usize> {
    // Keep the diagonal and any partial tile row-major. Each remaining
    // group of eight rows is transposed in place for vector row updates.
    let top = 32 + rows.len() % 8;
    let (head, tail) = rows.split_at_mut(top);
    let tiles = tail
        .as_flattened_mut()
        .as_chunks_mut::<8>()
        .0
        .as_chunks_mut::<32>()
        .0;
    for tile in &mut *tiles {
        let copy = *tile;
        let input = copy.as_flattened().as_chunks::<32>().0;
        for (j, col) in tile.iter_mut().enumerate() {
            *col = std::array::from_fn(|i| input[i][j]);
        }
    }

    let mut first = None;
    for (k, pivot) in pivots.iter_mut().enumerate() {
        let mut best = k;
        let mut largest = head[k][k].abs();
        for (i, row) in head.iter().enumerate().skip(k + 1) {
            if row[k].abs() > largest {
                largest = row[k].abs();
                best = i;
            }
        }
        // Keep the first maximum in each lane. Resolve ties between lanes
        // by original row number, including ties with a row in the head.
        let mut max = _mm512_setzero_pd();
        let mut loc = _mm512_setzero_si512();
        for (i, tile) in tiles.iter().enumerate() {
            // SAFETY: each transposed column contains eight values.
            let value = _mm512_abs_pd(unsafe { _mm512_loadu_pd(tile[k].as_ptr()) });
            let gt = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(value, max);
            loc = _mm512_mask_set1_epi64(loc, gt, i as i64);
            max = _mm512_mask_mov_pd(max, gt, value);
        }
        // SAFETY: each register holds eight 64-bit lanes.
        let values: [f64; 8] = unsafe { std::mem::transmute(max) };
        let ids: [u64; 8] = unsafe { std::mem::transmute(loc) };
        for lane in 0..8 {
            let idx = top + ids[lane] as usize * 8 + lane;
            if values[lane] > largest || (values[lane] == largest && idx < best) {
                best = idx;
                largest = values[lane];
            }
        }
        *pivot = best;
        if best < top {
            head.swap(k, best);
        } else {
            let i = best - top;
            for (col, dst) in tiles[i / 8].iter_mut().zip(&mut head[k]) {
                std::mem::swap(&mut col[i % 8], dst);
            }
        }

        let upper = head[k];
        let diagonal = upper[k];
        if diagonal == 0. {
            first.get_or_insert(k);
            continue;
        }
        for row in &mut head[k + 1..] {
            row[k] /= diagonal;
            for j in k + 1..32 {
                row[j] -= row[k] * upper[j];
            }
        }
        // Direct division handles subnormal pivots. Separate multiply
        // and subtract preserve the scalar leaf's rounding and pivots.
        let denom = _mm512_set1_pd(diagonal);
        for tile in &mut *tiles {
            // SAFETY: every column is an array of eight contiguous f64s.
            unsafe {
                let mul = _mm512_div_pd(_mm512_loadu_pd(tile[k].as_ptr()), denom);
                _mm512_storeu_pd(tile[k].as_mut_ptr(), mul);
                for j in k + 1..32 {
                    let old = _mm512_loadu_pd(tile[j].as_ptr());
                    let upd = _mm512_mul_pd(mul, _mm512_set1_pd(upper[j]));
                    _mm512_storeu_pd(tile[j].as_mut_ptr(), _mm512_sub_pd(old, upd));
                }
            }
        }
    }
    for tile in tiles {
        let copy = *tile;
        let output = tile.as_flattened_mut().as_chunks_mut::<32>().0;
        for (i, row) in output.iter_mut().enumerate() {
            *row = std::array::from_fn(|j| copy[j][i]);
        }
    }
    first.map_or(Ok(()), Err)
}
