//! Reusable component packing for the checked complex SME2 kernels.

use super::{grow, AppleGemm};
use crate::level3::{combine_rank, triangle_columns};
use crate::ops::RankKOptions;
use crate::{Complex32, Complex64, GemmOptions, MatrixMut, MatrixRef, Transpose};

// Pack depth-major panels for the SME kernels.
#[inline(always)]
fn pack_left<T: Copy>(
    a: MatrixRef<'_, T>,
    op: Transpose,
    panel_rows: usize,
    mut pack: impl FnMut(usize, T),
) {
    let (m, k) = a.op_shape(op);
    const TILE: usize = 32;
    for row in (0..m).step_by(panel_rows) {
        let rows = (m - row).min(panel_rows);
        let offset = row * k;
        if op == Transpose::None {
            for depth in (0..k).step_by(TILE) {
                let end = (depth + TILE).min(k);
                for i in 0..rows {
                    for (q, &z) in a.row(row + i)[depth..end].iter().enumerate() {
                        pack(offset + (depth + q) * rows + i, z);
                    }
                }
            }
        } else {
            for p in 0..k {
                for (i, &z) in a.row(p)[row..row + rows].iter().enumerate() {
                    pack(offset + p * rows + i, z);
                }
            }
        }
    }
}

macro_rules! complex_product {
    ($method:ident, $rank:ident, $type:ty, $real:ty, $scratch:ident, $available:ident, $kernel:ident, $rank_kernel:ident, $rows:literal, $cols:literal) => {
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
                || (m.min(n).min(k) < 32 && !narrow_panel)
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
            pack_left(a, op_a, $rows, |index, z| {
                ar[index] = z.re;
                ai[index] = if op_a == Transpose::ConjugateTranspose {
                    -z.im
                } else {
                    z.im
                };
            });
            const TILE: usize = 32;
            const COLS: usize = $cols;
            if op_b == Transpose::None {
                for col in (0..n).step_by(COLS) {
                    let cols = (n - col).min(COLS);
                    let offset = 2 * col * k;
                    let (panel, _) =
                        interleaved_b[offset..offset + 2 * k * cols].as_chunks_mut::<2>();
                    for (p, dst) in panel.chunks_exact_mut(cols).enumerate() {
                        let source = &b.row(p)[col..col + cols];
                        for (pair, z) in dst.iter_mut().zip(source) {
                            *pair = [z.re, z.im];
                        }
                    }
                }
            } else {
                let conj = op_b == Transpose::ConjugateTranspose;
                for col in (0..n).step_by(COLS) {
                    let cols = (n - col).min(COLS);
                    let offset = 2 * col * k;
                    for depth in (0..k).step_by(TILE) {
                        let end = (depth + TILE).min(k);
                        for j in 0..cols {
                            for (q, &z) in b.row(col + j)[depth..end].iter().enumerate() {
                                let index = offset + 2 * ((depth + q) * cols + j);
                                interleaved_b[index] = z.re;
                                interleaved_b[index + 1] = if conj { -z.im } else { z.im };
                            }
                        }
                    }
                }
            }
            // Scan the packed panels with a vectorizable fixed bound. Outliers
            // use a second pass to retain support for asymmetric input scales.
            let limit = <$real>::MAX / (8. * k as $real);
            let bound = limit.sqrt();
            let bounded = |good, v: &$real| good & (v.abs() <= bound);
            if !ar.iter().chain(ai.iter()).fold(true, bounded)
                || !interleaved_b.iter().fold(true, bounded)
            {
                let magnitude = |max: $real, v: &$real| {
                    if v.is_finite() {
                        Some(max.max(v.abs()))
                    } else {
                        None
                    }
                };
                let Some(max_a) = ar.iter().chain(ai.iter()).try_fold(0., magnitude) else {
                    return false;
                };
                let Some(max_b) = interleaved_b.iter().try_fold(0., magnitude) else {
                    return false;
                };
                if max_a > limit / max_b {
                    return false;
                }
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

        pub(in crate::workspace) fn $rank(
            &mut self,
            a: MatrixRef<'_, $type>,
            out: &mut MatrixMut<'_, $type>,
            options: RankKOptions<$type>,
        ) -> bool {
            let RankKOptions {
                alpha,
                beta,
                op,
                triangle,
                hermitian,
            } = options;
            let (n, k) = a.op_shape(op);
            if n.min(k) < 64
                || !self.sme.$available()
                || alpha == <$type>::new(0., 0.)
                || !alpha.re.is_finite()
                || !alpha.im.is_finite()
                || !beta.re.is_finite()
                || !beta.im.is_finite()
            {
                return false;
            }
            let (Some(a_len), Some(c_len)) = (
                n.checked_mul(k),
                n.checked_mul(n).and_then(|len| len.checked_mul(2)),
            ) else {
                return false;
            };
            let Some(len) = a_len.checked_mul(2).and_then(|len| len.checked_add(c_len)) else {
                return false;
            };
            const MAX_BYTES: usize = 64 * 1024 * 1024;
            let scratch = &mut self.$scratch;
            if len > MAX_BYTES / size_of::<$real>() || !grow(scratch, len) {
                return false;
            }
            let (packed, product) = scratch[..len].split_at_mut(2 * a_len);
            let (ar, ai) = packed.split_at_mut(a_len);
            let conj = op == Transpose::ConjugateTranspose;
            pack_left(a, op, $rows, |index, z| {
                ar[index] = z.re;
                ai[index] = if conj { -z.im } else { z.im };
            });
            // A supplies both operands. Bound every component so the
            // independent sums and their final combination stay finite.
            let bound = (<$real>::MAX / (16. * k as $real)).sqrt();
            let bounded = |within, x: &$real| within & (x.abs() <= bound);
            if !ar.iter().chain(ai.iter()).fold(true, bounded) {
                return false;
            }
            if !self
                .sme
                .$rank_kernel(
                    n,
                    k,
                    ar,
                    ai,
                    product,
                    triangle == crate::Triangle::Upper,
                    hermitian,
                )
                .unwrap_or(false)
            {
                return false;
            }
            for (i, row) in product.chunks_exact(2 * n).enumerate() {
                let out = out.row_mut(i);
                for j in triangle_columns(triangle, i, n) {
                    let value = alpha * <$type>::new(row[2 * j], row[2 * j + 1]);
                    combine_rank(value, &mut out[j], beta, hermitian && i == j);
                }
            }
            true
        }
    };
}

impl AppleGemm {
    complex_product!(
        try_cgemm,
        try_c_rank_k,
        Complex32,
        f32,
        c32,
        supports_cgemm,
        try_cgemm_split,
        try_c_rank_k_split,
        16,
        16
    );
    // Depth panels reduce the packed working set when both output dimensions
    // are large. Keep scaled and transposed products on the single-pass path.
    pub(in crate::workspace) fn try_zgemm(
        &mut self,
        a: MatrixRef<'_, Complex64>,
        b: MatrixRef<'_, Complex64>,
        out: &mut MatrixMut<'_, Complex64>,
        options: GemmOptions<Complex64>,
    ) -> bool {
        let (m, n) = out.shape();
        let k = a.cols();
        if m.min(n).min(k) >= 768 && options == GemmOptions::default() {
            const DEPTH: usize = 512;
            let mut start = 0;
            while start < k {
                let end = if k - start < DEPTH + 32 {
                    k
                } else {
                    start + DEPTH
                };
                let panel_options = GemmOptions {
                    beta: Complex64::new(f64::from(start != 0), 0.),
                    ..options
                };
                if !self.try_zgemm_panel(
                    a.submatrix(0..m, start..end),
                    b.submatrix(start..end, 0..n),
                    out,
                    panel_options,
                ) {
                    break;
                }
                start = end;
            }
            if start == k {
                return true;
            }
        }
        self.try_zgemm_panel(a, b, out, options)
    }

    complex_product!(
        try_zgemm_panel,
        try_z_rank_k,
        Complex64,
        f64,
        c64,
        supports_f64_gemm,
        try_zgemm_wide_split,
        try_z_rank_k_split,
        16,
        8
    );
}
