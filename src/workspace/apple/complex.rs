//! Reusable component packing for the checked complex SME2 kernels.

use super::{grow, AppleGemm};
use crate::{Complex32, Complex64, GemmOptions, MatrixMut, MatrixRef, Transpose};

macro_rules! complex_product {
    ($method:ident, $type:ty, $real:ty, $scratch:ident, $available:ident, $kernel:ident, $rows:literal, $cols:literal) => {
        pub(in crate::workspace) fn $method(
            &mut self,
            a: MatrixRef<'_, $type>,
            b: MatrixRef<'_, $type>,
            out: &mut MatrixMut<'_, $type>,
            options: GemmOptions<$type>,
        ) -> bool {
            let GemmOptions {
                alpha,
                beta,
                op_a,
                op_b,
            } = options;
            let (m, n, k) = (out.rows(), out.cols(), a.op_shape(op_a).1);
            let zero = <$type>::new(0., 0.);
            let narrow_panel = m >= 64 && n >= 32 && k >= 512;
            if !self.sme.$available()
                || (m.min(n).min(k) < 128 && !narrow_panel)
                || alpha == zero
                || !alpha.re.is_finite()
                || !alpha.im.is_finite()
                || !beta.re.is_finite()
                || !beta.im.is_finite()
            {
                return false;
            }
            let scratch = &mut self.$scratch;
            let (Some(alen), Some(blen), Some(clen)) = (
                m.checked_mul(k).and_then(|n| n.checked_mul(2)),
                k.checked_mul(n).and_then(|n| n.checked_mul(2)),
                m.checked_mul(n).and_then(|n| n.checked_mul(2)),
            ) else {
                return false;
            };
            let Some(len) = alen.checked_add(blen).and_then(|n| n.checked_add(clen)) else {
                return false;
            };
            if !grow(scratch, len) {
                return false;
            }
            let (a_components, rest) = scratch[..len].split_at_mut(alen);
            let (ar, ai) = a_components.split_at_mut(alen / 2);
            let (interleaved_b, interleaved_c) = rest.split_at_mut(blen);
            let mut max_a: $real = 0.;
            let mut max_b: $real = 0.;
            const TILE: usize = 32;
            const ROWS: usize = $rows;
            const COLS: usize = $cols;
            let mut pack_a = |index, z: $type| {
                if !z.re.is_finite() || !z.im.is_finite() {
                    return false;
                }
                max_a = max_a.max(z.re.abs()).max(z.im.abs());
                ar[index] = z.re;
                ai[index] = if op_a == Transpose::ConjugateTranspose {
                    -z.im
                } else {
                    z.im
                };
                true
            };
            for row in (0..m).step_by(ROWS) {
                let rows = (m - row).min(ROWS);
                let offset = row * k;
                if op_a == Transpose::None {
                    for depth in (0..k).step_by(TILE) {
                        let end = (depth + TILE).min(k);
                        for i in 0..rows {
                            for (q, &z) in a.row(row + i)[depth..end].iter().enumerate() {
                                if !pack_a(offset + (depth + q) * rows + i, z) {
                                    return false;
                                }
                            }
                        }
                    }
                } else {
                    for p in 0..k {
                        for (i, &z) in a.row(p)[row..row + rows].iter().enumerate() {
                            if !pack_a(offset + p * rows + i, z) {
                                return false;
                            }
                        }
                    }
                }
            }
            let mut pack_b = |index: usize, z: $type| {
                if !z.re.is_finite() || !z.im.is_finite() {
                    return false;
                }
                max_b = max_b.max(z.re.abs()).max(z.im.abs());
                interleaved_b[index] = z.re;
                interleaved_b[index + 1] = if op_b == Transpose::ConjugateTranspose {
                    -z.im
                } else {
                    z.im
                };
                true
            };
            for col in (0..n).step_by(COLS) {
                let cols = (n - col).min(COLS);
                let offset = 2 * col * k;
                if op_b == Transpose::None {
                    for p in 0..k {
                        for (j, &z) in b.row(p)[col..col + cols].iter().enumerate() {
                            if !pack_b(offset + 2 * (p * cols + j), z) {
                                return false;
                            }
                        }
                    }
                } else {
                    for depth in (0..k).step_by(TILE) {
                        let end = (depth + TILE).min(k);
                        for j in 0..cols {
                            for (q, &z) in b.row(col + j)[depth..end].iter().enumerate() {
                                if !pack_b(offset + 2 * ((depth + q) * cols + j), z) {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }
            // Bound each separately accumulated component, allowing for the
            // final sum/difference and rounding. Extreme or non-finite inputs
            // retain the portable path's per-product cancellation behavior.
            if max_a > <$real>::MAX / (8. * k as $real) / max_b {
                return false;
            }
            if !self
                .sme
                .$kernel(m, n, k, ar, ai, interleaved_b, interleaved_c)
                .unwrap_or(false)
            {
                return false;
            }
            let overwrite = beta == zero;
            let unscaled = alpha == <$type>::new(1., 0.);
            for (i, row) in interleaved_c.chunks_exact(2 * n).enumerate() {
                let row = out.row_mut(i).iter_mut().zip(row.chunks_exact(2));
                if overwrite && unscaled {
                    for (dst, z) in row {
                        *dst = <$type>::new(z[0], z[1]);
                    }
                } else if overwrite {
                    for (dst, z) in row {
                        *dst = alpha * <$type>::new(z[0], z[1]);
                    }
                } else {
                    for (dst, z) in row {
                        *dst = alpha * <$type>::new(z[0], z[1]) + beta * *dst;
                    }
                }
            }
            true
        }
    };
}

impl AppleGemm {
    complex_product!(
        try_cgemm,
        Complex32,
        f32,
        c32,
        supports_cgemm,
        try_cgemm_split,
        16,
        16
    );
    complex_product!(
        try_zgemm,
        Complex64,
        f64,
        c64,
        supports_f64_gemm,
        try_zgemm_wide_split,
        16,
        8
    );
}
