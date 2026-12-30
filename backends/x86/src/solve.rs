//! Narrow Cholesky and LU solves with row-major right-hand sides.

use super::Cpu;
use std::arch::x86_64::*;

/// Solve L Lᵀ X = B for power-of-two widths from 8 through 128. The caller checks pivots.
/// The factor has `b.len()` rows and columns, with `stride` elements per row.
/// Padding and the upper triangle are ignored.
pub fn lower_cholesky<const N: usize>(cpu: Cpu, l: &[f64], stride: usize, b: &mut [[f64; N]]) {
    assert!(matches!(N, 8 | 16 | 32 | 64 | 128));
    let n = b.len();
    if n == 0 {
        return;
    }
    assert!(stride >= n && l.len() >= n && (n - 1) <= (l.len() - n) / stride);
    // SAFETY: the CPU token guarantees the selected instruction set.
    unsafe {
        if cpu.wide {
            match N {
                32 | 64 | 128 => wide::<N, 4, true, false>(l, stride, b),
                16 => wide::<N, 2, true, false>(l, stride, b),
                _ => wide::<N, 1, true, false>(l, stride, b),
            }
        } else {
            narrow::<N, 2, true, false>(l, stride, b);
        }
    }
}

/// Solve L X = B for one packed group of 32 right-hand sides.
/// The caller has already checked the diagonal during factorization.
pub fn lower_panel(cpu: Cpu, l: &[f64], stride: usize, b: &mut [[f64; 32]]) {
    let n = b.len();
    if n == 0 {
        return;
    }
    assert!(stride >= n && l.len() >= n && (n - 1) <= (l.len() - n) / stride);
    // SAFETY: the CPU token guarantees the selected instruction set.
    unsafe {
        if cpu.wide {
            wide::<32, 4, false, false>(l, stride, b);
        } else {
            narrow::<32, 2, false, false>(l, stride, b);
        }
    }
}

/// Solve L X = B for a packed unit-diagonal LU panel. Only the strict
/// lower part of L is read, as its diagonal and upper part hold U.
pub fn unit_lower_panel(cpu: Cpu, l: &[f64], stride: usize, b: &mut [[f64; 32]]) {
    let n = b.len();
    if n == 0 {
        return;
    }
    assert!(stride >= n && l.len() >= n && (n - 1) <= (l.len() - n) / stride);
    // SAFETY: the CPU token guarantees the selected instruction set.
    unsafe {
        if cpu.wide {
            wide::<32, 4, false, true>(l, stride, b);
        } else {
            narrow::<32, 2, false, true>(l, stride, b);
        }
    }
}

/// Solve L U X = B after pivoting, with 8, 16 or 32 right-hand sides.
/// Both triangles share the LU storage. The caller checks the U diagonal.
pub fn lu_panel<const N: usize>(cpu: Cpu, lu: &[f64], stride: usize, b: &mut [[f64; N]]) {
    assert!(matches!(N, 8 | 16 | 32));
    let n = b.len();
    if n == 0 {
        return;
    }
    assert!(stride >= n && lu.len() >= n && (n - 1) <= (lu.len() - n) / stride);
    // SAFETY: Cpu guarantees the selected feature set. Each vector
    // group divides N and the extent check covers both triangles.
    unsafe {
        if cpu.wide {
            match N {
                8 => {
                    wide::<N, 1, false, true>(lu, stride, b);
                    upper_wide::<N, 1>(lu, stride, b);
                }
                16 => {
                    wide::<N, 2, false, true>(lu, stride, b);
                    upper_wide::<N, 2>(lu, stride, b);
                }
                _ => {
                    wide::<N, 4, false, true>(lu, stride, b);
                    upper_wide::<N, 4>(lu, stride, b);
                }
            }
        } else {
            narrow::<N, 2, false, true>(lu, stride, b);
            upper_narrow::<N, 2>(lu, stride, b);
        }
    }
}

// Partial panels repeat the final valid row. Only the first count lanes
// of the panel are solved, so unused destinations carry zero on the reverse pass.
#[inline]
fn panel(l: &[f64], stride: usize, start: usize, count: usize) -> [&[f64]; 4] {
    std::array::from_fn(|r| {
        let i = start + r.min(count - 1);
        &l[i * stride..i * stride + i + 1]
    })
}

macro_rules! solve {
    ($name:ident, $upper:ident, $feature:literal, $lanes:literal, $load:ident, $store:ident,
     $splat:ident, $submul:ident, $div:ident) => {
        #[target_feature(enable = $feature)]
        unsafe fn $name<const N: usize, const V: usize, const BACKWARD: bool, const UNIT: bool>(
            l: &[f64],
            stride: usize,
            b: &mut [[f64; N]],
        ) {
            // Reuse each solved row for four destinations. On the backward
            // pass scatter updates into the preceding rows so both passes
            // stream the stored lower triangle without a transpose or packing.
            debug_assert_eq!(N % (V * $lanes), 0);
            let n = b.len();
            for offset in (0..N).step_by(V * $lanes) {
                for start in (0..n).step_by(4) {
                    let count = (n - start).min(4);
                    let (solved, pending) = b.split_at_mut(start);
                    let mut sums = [[$splat(0.); V]; 4];
                    let rows = panel(l, stride, start, count);
                    // SAFETY: offset ranges over whole vectors in N-element rows.
                    unsafe {
                        for i in 0..count {
                            for v in 0..V {
                                sums[i][v] = $load(pending[i][offset + v * $lanes..].as_ptr());
                            }
                        }
                        let prefix = rows.map(|row| &row[..start]);
                        for (j, row) in solved.iter().enumerate() {
                            let x = std::array::from_fn::<_, V, _>(|v| {
                                $load(row[offset + v * $lanes..].as_ptr())
                            });
                            for i in 0..4 {
                                let weight = $splat(prefix[i][j]);
                                for v in 0..V {
                                    sums[i][v] = $submul(weight, x[v], sums[i][v]);
                                }
                            }
                        }
                        for i in 0..count {
                            for v in 0..V {
                                let mut value = sums[i][v];
                                for j in 0..i {
                                    value = $submul($splat(rows[i][start + j]), sums[j][v], value);
                                }
                                sums[i][v] = if UNIT {
                                    value
                                } else {
                                    $div(value, $splat(rows[i][start + i]))
                                };
                                $store(pending[i][offset + v * $lanes..].as_mut_ptr(), sums[i][v]);
                            }
                        }
                    }
                }
                if !BACKWARD {
                    continue;
                }
                for start in (0..n).step_by(4).rev() {
                    let count = (n - start).min(4);
                    let (pending, current) = b.split_at_mut(start);
                    let mut sums = [[$splat(0.); V]; 4];
                    let rows = panel(l, stride, start, count);
                    // SAFETY: offset ranges over whole vectors in N-element rows.
                    unsafe {
                        for i in (0..count).rev() {
                            for v in 0..V {
                                let mut value = $load(current[i][offset + v * $lanes..].as_ptr());
                                for j in (i + 1..count).rev() {
                                    value = $submul($splat(rows[j][start + i]), sums[j][v], value);
                                }
                                sums[i][v] = if UNIT {
                                    value
                                } else {
                                    $div(value, $splat(rows[i][start + i]))
                                };
                                $store(current[i][offset + v * $lanes..].as_mut_ptr(), sums[i][v]);
                            }
                        }
                        let prefix = rows.map(|row| &row[..start]);
                        for (j, row) in pending.iter_mut().enumerate() {
                            for v in 0..V {
                                let mut value = $load(row[offset + v * $lanes..].as_ptr());
                                for i in (0..4).rev() {
                                    value = $submul($splat(prefix[i][j]), sums[i][v], value);
                                }
                                $store(row[offset + v * $lanes..].as_mut_ptr(), value);
                            }
                        }
                    }
                }
            }
        }

        #[target_feature(enable = $feature)]
        unsafe fn $upper<const N: usize, const V: usize>(
            lu: &[f64],
            stride: usize,
            b: &mut [[f64; N]],
        ) {
            debug_assert_eq!(N % (V * $lanes), 0);
            let n = b.len();
            for offset in (0..N).step_by(V * $lanes) {
                for start in (0..n).step_by(4).rev() {
                    let count = (n - start).min(4);
                    let (pending, solved) = b[start..].split_at_mut(count);
                    let rows: [_; 4] = std::array::from_fn(|r| {
                        let base = (start + r.min(count - 1)) * stride;
                        &lu[base + start..base + n]
                    });
                    let mut sums = [[$splat(0.); V]; 4];
                    // SAFETY: V * lanes divides N and each load/store accesses
                    // one whole vector within the current right-hand-side row.
                    unsafe {
                        for i in 0..count {
                            for v in 0..V {
                                sums[i][v] = $load(pending[i][offset + v * $lanes..].as_ptr());
                            }
                        }
                        let suffix = rows.map(|row| &row[count..]);
                        for (j, row) in solved.iter().enumerate() {
                            let x = std::array::from_fn::<_, V, _>(|v| {
                                $load(row[offset + v * $lanes..].as_ptr())
                            });
                            for i in 0..4 {
                                let weight = $splat(suffix[i][j]);
                                for v in 0..V {
                                    sums[i][v] = $submul(weight, x[v], sums[i][v]);
                                }
                            }
                        }
                        for i in (0..count).rev() {
                            for v in 0..V {
                                let mut value = sums[i][v];
                                for j in i + 1..count {
                                    value = $submul($splat(rows[i][j]), sums[j][v], value);
                                }
                                sums[i][v] = $div(value, $splat(rows[i][i]));
                                $store(pending[i][offset + v * $lanes..].as_mut_ptr(), sums[i][v]);
                            }
                        }
                    }
                }
            }
        }
    };
}

solve!(
    wide,
    upper_wide,
    "avx512f",
    8,
    _mm512_loadu_pd,
    _mm512_storeu_pd,
    _mm512_set1_pd,
    _mm512_fnmadd_pd,
    _mm512_div_pd
);
solve!(
    narrow,
    upper_narrow,
    "avx2,fma",
    4,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_set1_pd,
    _mm256_fnmadd_pd,
    _mm256_div_pd
);
