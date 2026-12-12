//! Reusable component packing for the checked complex SME2 kernels.

use super::{grow, AppleGemm};
use crate::{Complex32, Complex64, MatrixMut, MatrixRef};

macro_rules! complex_product {
    ($method:ident, $type:ty, $real:ty, $scratch:ident, $available:ident, $kernel:ident, $lanes:literal) => {
        pub(in crate::workspace) fn $method(
            &mut self,
            a: MatrixRef<'_, $type>,
            b: MatrixRef<'_, $type>,
            out: &mut MatrixMut<'_, $type>,
        ) -> bool {
            let (m, n, k) = (a.rows(), b.cols(), a.cols());
            if !self.sme.$available() || m.min(n).min(k) < 128 {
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
            const LANES: usize = $lanes;
            for row in (0..m).step_by(LANES) {
                let rows = (m - row).min(LANES);
                for depth in (0..k).step_by(TILE) {
                    for i in row..row + rows {
                        for (p, z) in a
                            .row(i)
                            .iter()
                            .enumerate()
                            .take((depth + TILE).min(k))
                            .skip(depth)
                        {
                            if !z.re.is_finite() || !z.im.is_finite() {
                                return false;
                            }
                            max_a = max_a.max(z.re.abs()).max(z.im.abs());
                            let index = row * k + p * rows + i - row;
                            ar[index] = z.re;
                            ai[index] = z.im;
                        }
                    }
                }
            }
            for col in (0..n).step_by(LANES) {
                let cols = (n - col).min(LANES);
                for p in 0..k {
                    let start = 2 * (col * k + p * cols);
                    let dest = &mut interleaved_b[start..start + 2 * cols];
                    for (dst, z) in dest.chunks_exact_mut(2).zip(&b.row(p)[col..col + cols]) {
                        if !z.re.is_finite() || !z.im.is_finite() {
                            return false;
                        }
                        max_b = max_b.max(z.re.abs()).max(z.im.abs());
                        dst.copy_from_slice(&[z.re, z.im]);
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
            for (i, row) in interleaved_c.chunks_exact(2 * n).enumerate() {
                for (dst, z) in out.row_mut(i).iter_mut().zip(row.chunks_exact(2)) {
                    *dst = <$type>::new(z[0], z[1]);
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
        16
    );
    complex_product!(
        try_zgemm,
        Complex64,
        f64,
        c64,
        supports_f64_gemm,
        try_zgemm_split,
        8
    );
}
