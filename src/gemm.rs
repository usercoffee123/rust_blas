//! Packed SIMD microkernels for real GEMM.

use crate::{MatrixMut, MatrixRef, Side, Transpose, Triangle};
use wide::{f32x4, f64x2};

// The logical row is partly contiguous in storage and partly reflected.
// Split at the diagonal so the microkernel never checks the triangle.
#[inline]
fn pack_symmetric_row<T: Copy>(
    a: MatrixRef<'_, T>,
    row: usize,
    col: usize,
    triangle: Triangle,
    out: &mut [T],
) {
    let copy_reflected = |first, target: &mut [T]| {
        for (j, dst) in target.iter_mut().enumerate() {
            *dst = a[(first + j, row)];
        }
    };
    match triangle {
        Triangle::Upper => {
            let split = row.saturating_sub(col).min(out.len());
            let (reflected, stored) = out.split_at_mut(split);
            copy_reflected(col, reflected);
            stored.copy_from_slice(&a.row(row)[col + split..col + split + stored.len()]);
        }
        Triangle::Lower => {
            let split = (row + 1).saturating_sub(col).min(out.len());
            let (stored, reflected) = out.split_at_mut(split);
            stored.copy_from_slice(&a.row(row)[col..col + split]);
            copy_reflected(col + split, reflected);
        }
    }
}

macro_rules! packed_gemm {
    ($gemm:ident, $packed:ident, $kernel:ident, $scalar:ty, $vec:ty, $lanes:literal, $only_nt:literal) => {
        // Each of the four output rows has two independent SIMD accumulators.
        #[inline(always)]
        fn $kernel(a: &[[$scalar; 4]], b: &[[$vec; 2]], acc: &mut [[$vec; 2]; 4]) {
            let [mut r0, mut r1, mut r2, mut r3] = *acc;
            for (&[a0, a1, a2, a3], &[b0, b1]) in a.iter().zip(b) {
                let (a0, a1, a2, a3) = (
                    <$vec>::splat(a0),
                    <$vec>::splat(a1),
                    <$vec>::splat(a2),
                    <$vec>::splat(a3),
                );
                r0 = [a0.mul_add(b0, r0[0]), a0.mul_add(b1, r0[1])];
                r1 = [a1.mul_add(b0, r1[0]), a1.mul_add(b1, r1[1])];
                r2 = [a2.mul_add(b0, r2[0]), a2.mul_add(b1, r2[1])];
                r3 = [a3.mul_add(b0, r3[0]), a3.mul_add(b1, r3[1])];
            }
            *acc = [r0, r1, r2, r3];
        }

        pub(crate) fn $gemm(
            alpha: $scalar,
            a: MatrixRef<'_, $scalar>,
            ta: Transpose,
            b: MatrixRef<'_, $scalar>,
            tb: Transpose,
            beta: $scalar,
            c: &mut MatrixMut<'_, $scalar>,
        ) -> bool {
            $packed::<false, false>(alpha, a, ta, b, tb, beta, c, Triangle::Upper)
        }

        #[allow(clippy::too_many_arguments)]
        fn $packed<const MIRROR_A: bool, const MIRROR_B: bool>(
            alpha: $scalar,
            a: MatrixRef<'_, $scalar>,
            ta: Transpose,
            b: MatrixRef<'_, $scalar>,
            tb: Transpose,
            beta: $scalar,
            c: &mut MatrixMut<'_, $scalar>,
            triangle: Triangle,
        ) -> bool {
            const MR: usize = 4;
            const NR: usize = 2 * $lanes;
            const M_TILES: usize = 8;
            const N_TILES: usize = 64 / NR;
            const KC: usize = 256;
            let (m, n) = (c.rows(), c.cols());
            let (ta, tb) = (ta != Transpose::None, tb != Transpose::None);
            let k = if ta { a.rows() } else { a.cols() };
            // Packing costs are not amortized for tiny or skinny products.
            if m < 64 || n < 64 || k < 64 || ($only_nt && (ta || !tb)) {
                return false;
            }

            let mut packed_a = [[[0.0; MR]; KC]; M_TILES];
            let mut packed_b = [[[<$vec>::ZERO; 2]; KC]; N_TILES];
            for j in (0..n).step_by(NR * N_TILES) {
                let cols = (n - j).min(NR * N_TILES);
                for i in (0..m).step_by(MR * M_TILES) {
                    let rows = (m - i).min(MR * M_TILES);
                    // Keep the full inner sum until the epilogue. Multiplying
                    // each panel by alpha separately can overflow spuriously.
                    let mut tile = [[[[<$vec>::ZERO; 2]; MR]; N_TILES]; M_TILES];
                    let pa = &mut packed_a[..rows.div_ceil(MR)];
                    let pb = &mut packed_b[..cols.div_ceil(NR)];
                    for p in (0..k).step_by(KC) {
                        let depth = (k - p).min(KC);
                        for (u, panel) in pa.iter_mut().enumerate() {
                            let row = i + u * MR;
                            let active = (m - row).min(MR);
                            for (q, values) in panel[..depth].iter_mut().enumerate() {
                                *values = [0.0; MR];
                                if MIRROR_A {
                                    // A column equals its logical row for a real symmetric matrix.
                                    pack_symmetric_row(
                                        a,
                                        p + q,
                                        row,
                                        triangle,
                                        &mut values[..active],
                                    );
                                } else if ta {
                                    values[..active]
                                        .copy_from_slice(&a.row(p + q)[row..row + active]);
                                } else {
                                    for (r, v) in values[..active].iter_mut().enumerate() {
                                        *v = a.row(row + r)[p + q];
                                    }
                                }
                            }
                        }
                        // A single depth panel still holds the packed RHS
                        // from the first output-row block. With multiple
                        // panels, this bounded buffer is overwritten.
                        if k > KC || i == 0 {
                            for (v, panel) in pb.iter_mut().enumerate() {
                                let col = j + v * NR;
                                let active = (n - col).min(NR);
                                for (q, values) in panel[..depth].iter_mut().enumerate() {
                                    let mut lanes = [0.0; NR];
                                    if MIRROR_B {
                                        pack_symmetric_row(
                                            b,
                                            p + q,
                                            col,
                                            triangle,
                                            &mut lanes[..active],
                                        );
                                    } else if tb {
                                        for (s, lane) in lanes[..active].iter_mut().enumerate() {
                                            *lane = b.row(col + s)[p + q];
                                        }
                                    } else {
                                        lanes[..active]
                                            .copy_from_slice(&b.row(p + q)[col..col + active]);
                                    }
                                    *values = [
                                        <$vec>::new(
                                            lanes[..$lanes].try_into().expect("fixed lanes"),
                                        ),
                                        <$vec>::new(
                                            lanes[$lanes..].try_into().expect("fixed lanes"),
                                        ),
                                    ];
                                }
                            }
                        }
                        for (a, acc_row) in pa.iter().zip(&mut tile) {
                            for (b, acc) in pb.iter().zip(acc_row) {
                                $kernel(&a[..depth], &b[..depth], acc);
                            }
                        }
                    }
                    for (u, group) in tile[..pa.len()].iter().enumerate() {
                        for (v, acc) in group[..pb.len()].iter().enumerate() {
                            let col = j + v * NR;
                            let active_cols = (n - col).min(NR);
                            for (r, &[lo, hi]) in acc[..(m - i - u * MR).min(MR)].iter().enumerate()
                            {
                                let out = &mut c.row_mut(i + u * MR + r)[col..col + active_cols];
                                for (dst, sum) in out
                                    .iter_mut()
                                    .zip(lo.to_array().into_iter().chain(hi.to_array()))
                                {
                                    *dst = if beta == 0.0 {
                                        alpha * sum
                                    } else {
                                        alpha * sum + beta * *dst
                                    };
                                }
                            }
                        }
                    }
                }
            }
            true
        }
    };
}

// On the measured ARM64 host the unpacked f32 paths already stream well
// except when only B is transposed.
packed_gemm!(gemm_f32, packed_f32, kernel_f32, f32, f32x4, 4, true);
packed_gemm!(gemm_f64, packed_f64, kernel_f64, f64, f64x2, 2, false);

pub(crate) fn symm_f64(
    alpha: f64,
    a: MatrixRef<'_, f64>,
    b: MatrixRef<'_, f64>,
    side: Side,
    triangle: Triangle,
    beta: f64,
    c: &mut MatrixMut<'_, f64>,
) -> bool {
    let n = Transpose::None;
    match side {
        Side::Left => packed_f64::<true, false>(alpha, a, n, b, n, beta, c, triangle),
        Side::Right => packed_f64::<false, true>(alpha, b, n, a, n, beta, c, triangle),
    }
}
