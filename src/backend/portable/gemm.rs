//! Packed SIMD microkernels for real and complex GEMM.

use crate::{MatrixMut, MatrixRef, Side, Transpose, Triangle};
// Use wider safe SIMD only when the compilation target guarantees AVX.
// The default binary still runs on baseline x86-64 without runtime probing.
#[cfg(not(target_feature = "avx"))]
use wide::{f32x4 as FloatVec, f64x2 as DoubleVec};
#[cfg(target_feature = "avx")]
use wide::{f32x8 as FloatVec, f64x4 as DoubleVec};

const FLOAT_LANES: usize = size_of::<FloatVec>() / size_of::<f32>();
const DOUBLE_LANES: usize = size_of::<DoubleVec>() / size_of::<f64>();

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
    ($gemm:ident, $direct:ident, $store:ident, $packed:ident, $kernel:ident, $madd:ident, $scalar:ty, $vec:ty, $lanes:ident, $transposed_a_min:literal) => {
        #[inline(always)]
        fn $madd(a: $scalar, b: $vec, sum: $vec) -> $vec {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            {
                // AArch64 supports fused arithmetic, but wide 0.7 lowers
                // its mul_add to separate operations there. Fixed lanes let
                // LLVM combine the scalar fused operations into one FMLA.
                let b = b.to_array();
                let sum = sum.to_array();
                <$vec>::new(std::array::from_fn(|lane| a.mul_add(b[lane], sum[lane])))
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            {
                <$vec>::splat(a).mul_add(b, sum)
            }
        }

        // Reuse each set of four RHS vectors across the whole register tile.
        #[inline(always)]
        fn $kernel<const MR: usize>(
            a: &[[$scalar; MR]],
            b: &[[$vec; 4]],
            acc: &mut [[$vec; 4]; MR],
        ) {
            let mut sums = *acc;
            for (values, &[b0, b1, b2, b3]) in a.iter().zip(b) {
                for (&a, [c0, c1, c2, c3]) in values.iter().zip(&mut sums) {
                    *c0 = $madd(a, b0, *c0);
                    *c1 = $madd(a, b1, *c1);
                    *c2 = $madd(a, b2, *c2);
                    *c3 = $madd(a, b3, *c3);
                }
            }
            *acc = sums;
        }

        #[inline(always)]
        fn $store(out: &mut [$scalar], sums: &[$vec; 4], alpha: $scalar, beta: $scalar) {
            let (out, _) = out.as_chunks_mut::<$lanes>();
            if alpha == 1.0 && beta == 0.0 {
                for (dst, &sum) in out.iter_mut().zip(sums) {
                    *dst = sum.to_array();
                }
            } else {
                let alpha = <$vec>::splat(alpha);
                let scale = <$vec>::splat(beta);
                for (dst, &sum) in out.iter_mut().zip(sums) {
                    let product = alpha * sum;
                    *dst = if beta == 0.0 {
                        product.to_array()
                    } else {
                        (product + scale * <$vec>::new(*dst)).to_array()
                    };
                }
            }
        }

        fn $direct(
            alpha: $scalar,
            a: MatrixRef<'_, $scalar>,
            b: MatrixRef<'_, $scalar>,
            beta: $scalar,
            c: &mut MatrixMut<'_, $scalar>,
        ) -> bool {
            const MR: usize = if cfg!(target_arch = "x86_64") { 2 } else { 4 };
            const NR: usize = 4 * $lanes;
            let (m, n) = c.shape();
            let k = a.cols();
            // Keep the streamed RHS within 32 KiB even for f64 on x86-64.
            const EXTENT: usize = if cfg!(target_arch = "x86_64") { 64 } else { 32 };
            if !(MR..=EXTENT).contains(&m)
                || !(NR..=EXTENT).contains(&n)
                || k > EXTENT
                || m % MR != 0
                || n % NR != 0
            {
                return false;
            }
            let Some(b) = b.contiguous_data() else {
                return false;
            };
            // Stream B straight from its rows. Keeping a complete tile in registers
            // avoids both operand packing and writes to product scratch.
            for i in (0..m).step_by(MR) {
                let a: [&[$scalar]; MR] = std::array::from_fn(|r| a.row(i + r));
                for j in (0..n).step_by(NR) {
                    let mut tile = [[<$vec>::ZERO; 4]; MR];
                    for (p, row) in b.chunks_exact(n).enumerate() {
                        let (lanes, _) = row[j..j + NR].as_chunks::<$lanes>();
                        let rhs = [
                            <$vec>::new(lanes[0]),
                            <$vec>::new(lanes[1]),
                            <$vec>::new(lanes[2]),
                            <$vec>::new(lanes[3]),
                        ];
                        for (lhs, sums) in a.iter().zip(&mut tile) {
                            let x = lhs[p];
                            for (sum, y) in sums.iter_mut().zip(rhs) {
                                *sum = $madd(x, y, *sum);
                            }
                        }
                    }
                    for (r, sums) in tile.iter().enumerate() {
                        $store(&mut c.row_mut(i + r)[j..j + NR], sums, alpha, beta);
                    }
                }
            }
            true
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
            let use_direct = cfg!(target_arch = "x86_64")
                || (size_of::<$scalar>() == 8
                    && cfg!(all(target_arch = "aarch64", target_feature = "neon")));
            if use_direct
                && ta == Transpose::None
                && tb == Transpose::None
                && $direct(alpha, a, b, beta, c)
            {
                return true;
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            if c.rows().min(c.cols()).min(a.op_shape(ta).1) >= 512
                && $packed::<false, false, { 256 / (4 * $lanes) }>(
                    alpha,
                    a,
                    ta,
                    b,
                    tb,
                    beta,
                    c,
                    Triangle::Upper,
                )
            {
                return true;
            }
            $packed::<false, false, { 64 / (4 * $lanes) }>(
                alpha,
                a,
                ta,
                b,
                tb,
                beta,
                c,
                Triangle::Upper,
            )
        }

        #[allow(clippy::too_many_arguments)]
        // Keep the large packing frame out of the direct path.
        #[inline(never)]
        fn $packed<const MIRROR_A: bool, const MIRROR_B: bool, const N_TILES: usize>(
            alpha: $scalar,
            a: MatrixRef<'_, $scalar>,
            ta: Transpose,
            b: MatrixRef<'_, $scalar>,
            tb: Transpose,
            beta: $scalar,
            c: &mut MatrixMut<'_, $scalar>,
            triangle: Triangle,
        ) -> bool {
            // A two-row tile leaves room in x86-64's 16 baseline SIMD
            // registers for eight accumulators, four RHS vectors and temporaries.
            const MR: usize = if cfg!(all(target_arch = "aarch64", target_feature = "neon")) {
                6
            } else if cfg!(target_arch = "x86_64") {
                2
            } else {
                4
            };
            const NR: usize = 4 * $lanes;
            const M_TILES: usize = 32_usize.div_ceil(MR);
            const STACK_TILES: usize = 64 / NR;
            const KC: usize = 256;
            let (m, n) = (c.rows(), c.cols());
            let (ta, tb) = (ta != Transpose::None, tb != Transpose::None);
            let k = if ta { a.rows() } else { a.cols() };
            // A narrow FP32 output can still fill a microtile when tall A
            // and deep K amortize packing the shared RHS panel.
            let packing_min = if ta && !cfg!(all(target_arch = "aarch64", target_feature = "neon"))
            {
                $transposed_a_min
            } else {
                64
            };
            let narrow_f32 = size_of::<$scalar>() == 4
                && !MIRROR_A
                && !MIRROR_B
                && !ta
                && !tb
                && n >= NR
                && m.min(k) >= 128;
            if m.min(n).min(k) < packing_min && !narrow_f32 {
                return false;
            }

            let mut stack_b = [[[<$vec>::ZERO; 4]; KC]; STACK_TILES];
            let mut heap_b = Vec::new();
            let wide_strip = N_TILES > STACK_TILES;
            if wide_strip {
                if heap_b.try_reserve_exact(N_TILES).is_err() {
                    return false;
                }
                heap_b.resize(N_TILES, [[<$vec>::ZERO; 4]; KC]);
            }

            let pack_a = |row: usize, p: usize, panel: &mut [[$scalar; MR]]| {
                let active = (m - row).min(MR);
                if active != MR {
                    panel.fill([0.0; MR]);
                }
                // Interleave both rows in one pass so LLVM can vectorize the pack.
                if MR == 2 && active == 2 && !MIRROR_A && !ta {
                    let end = p + panel.len();
                    for ((pair, &first), &second) in panel
                        .iter_mut()
                        .zip(&a.row(row)[p..end])
                        .zip(&a.row(row + 1)[p..end])
                    {
                        pair[0] = first;
                        pair[1] = second;
                    }
                    return;
                }
                if MIRROR_A {
                    for (q, values) in panel.iter_mut().enumerate() {
                        pack_symmetric_row(a, p + q, row, triangle, &mut values[..active]);
                    }
                } else if ta {
                    for (q, values) in panel.iter_mut().enumerate() {
                        values[..active].copy_from_slice(&a.row(p + q)[row..row + active]);
                    }
                } else {
                    let depth = panel.len();
                    for r in 0..active {
                        for (values, &value) in panel.iter_mut().zip(&a.row(row + r)[p..p + depth])
                        {
                            values[r] = value;
                        }
                    }
                }
            };
            let mut cached_a = Vec::new();
            let a_elements = m.div_ceil(MR).saturating_mul(k);
            // Reusing the full left operand avoids visiting its source rows
            // again for every strip, even when it exceeds the shared L2.
            let left_cache_bytes = if wide_strip { 32 } else { 8 } * 1024 * 1024;
            if n >= 128
                && m >= 64
                && a_elements <= left_cache_bytes / size_of::<[$scalar; MR]>()
                && cached_a.try_reserve_exact(a_elements).is_ok()
            {
                cached_a.resize(a_elements, [0.0; MR]);
                for (u, panel) in cached_a.chunks_exact_mut(k).enumerate() {
                    pack_a(u * MR, 0, panel);
                }
            }
            let mut packed_a = [[[0.0; MR]; KC]; M_TILES];
            // Cache the RHS strip when it will serve multiple row blocks.
            // The wide path is bounded at 8 MiB of RHS scratch in FP64.
            let mut cached_b = Vec::new();
            let mut cached_wide_b = Vec::new();
            if k > KC && k <= 16 * KC && m >= 2 * MR * M_TILES {
                let planes = k.div_ceil(KC);
                if wide_strip {
                    let tiles = planes * N_TILES;
                    if cached_wide_b.try_reserve_exact(tiles).is_ok() {
                        cached_wide_b.resize(tiles, [[<$vec>::ZERO; 4]; KC]);
                    }
                } else if cached_b.try_reserve_exact(planes).is_ok() {
                    cached_b.resize(planes, stack_b);
                }
            }
            for j in (0..n).step_by(NR * N_TILES) {
                let cols = (n - j).min(NR * N_TILES);
                for i in (0..m).step_by(MR * M_TILES) {
                    let rows = (m - i).min(MR * M_TILES);
                    // Keep the full inner sum until the epilogue. Multiplying
                    // each panel by alpha separately can overflow spuriously.
                    let mut tile = [[[[<$vec>::ZERO; 4]; MR]; N_TILES]; M_TILES];
                    let pa = &mut packed_a[..rows.div_ceil(MR)];
                    for p in (0..k).step_by(KC) {
                        let depth = (k - p).min(KC);
                        let (reuse, panel) = if wide_strip {
                            if cached_wide_b.is_empty() {
                                (false, heap_b.as_mut_slice())
                            } else {
                                let first = p / KC * N_TILES;
                                (true, &mut cached_wide_b[first..first + N_TILES])
                            }
                        } else if cached_b.is_empty() {
                            (false, &mut stack_b[..])
                        } else {
                            (true, &mut cached_b[p / KC][..])
                        };
                        let pb = &mut panel[..cols.div_ceil(NR)];
                        if cached_a.is_empty() {
                            for (u, panel) in pa.iter_mut().enumerate() {
                                pack_a(i + u * MR, p, &mut panel[..depth]);
                            }
                        }
                        // A single panel or the cache survives across row
                        // blocks. Uncached depth panels share one buffer.
                        if (k > KC && !reuse) || i == 0 {
                            for (v, panel) in pb.iter_mut().enumerate() {
                                let col = j + v * NR;
                                let active = (n - col).min(NR);
                                // Check each row slice once per full transposed panel.
                                // Partial tiles still need the zero padding below.
                                if cfg!(target_arch = "x86_64")
                                    && size_of::<$scalar>() == 8
                                    && !MIRROR_B
                                    && tb
                                    && active == NR
                                {
                                    let rows: [&[$scalar]; NR] =
                                        std::array::from_fn(|s| &b.row(col + s)[p..p + depth]);
                                    for (q, values) in panel[..depth].iter_mut().enumerate() {
                                        *values = std::array::from_fn(|v| {
                                            <$vec>::new(std::array::from_fn(|lane| {
                                                rows[v * $lanes + lane][q]
                                            }))
                                        });
                                    }
                                    continue;
                                }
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
                                    } else if active == NR {
                                        // Fixed-size copies lower to vector loads for full tiles.
                                        lanes.copy_from_slice(&b.row(p + q)[col..col + NR]);
                                    } else {
                                        lanes[..active]
                                            .copy_from_slice(&b.row(p + q)[col..col + active]);
                                    }
                                    *values = std::array::from_fn(|v| {
                                        <$vec>::new(
                                            lanes[v * $lanes..(v + 1) * $lanes]
                                                .try_into()
                                                .expect("fixed lanes"),
                                        )
                                    });
                                }
                            }
                        }
                        let a_panel = |u: usize| {
                            if cached_a.is_empty() {
                                &pa[u][..depth]
                            } else {
                                let offset = (i / MR + u) * k + p;
                                &cached_a[offset..offset + depth]
                            }
                        };
                        if wide_strip || cfg!(target_arch = "x86_64") {
                            // Consume each RHS tile across a row block while
                            // its working set is still in the private cache.
                            for (v, b) in pb.iter().enumerate() {
                                for (u, acc_row) in tile[..pa.len()].iter_mut().enumerate() {
                                    $kernel(a_panel(u), &b[..depth], &mut acc_row[v]);
                                }
                            }
                        } else {
                            for (u, acc_row) in tile[..pa.len()].iter_mut().enumerate() {
                                for (b, acc) in pb.iter().zip(acc_row) {
                                    $kernel(a_panel(u), &b[..depth], acc);
                                }
                            }
                        }
                    }
                    for (u, group) in tile[..pa.len()].iter().enumerate() {
                        for (v, acc) in group[..cols.div_ceil(NR)].iter().enumerate() {
                            let col = j + v * NR;
                            let active_cols = (n - col).min(NR);
                            for (r, vectors) in acc[..(m - i - u * MR).min(MR)].iter().enumerate() {
                                let out = &mut c.row_mut(i + u * MR + r)[col..col + active_cols];
                                if active_cols == NR {
                                    $store(out, vectors, alpha, beta);
                                    continue;
                                }
                                for (dst, sum) in out
                                    .iter_mut()
                                    .zip(vectors.iter().flat_map(|v| v.to_array()))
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

// Keep the larger FP32 transpose cutoff for targets without the AArch64
// fused microkernel, where lower setup cost can offset slower compute.
packed_gemm!(
    gemm_f32,
    direct_f32,
    store_f32,
    packed_f32,
    kernel_f32,
    madd_f32,
    f32,
    FloatVec,
    FLOAT_LANES,
    128
);
packed_gemm!(
    gemm_f64,
    direct_f64,
    store_f64,
    packed_f64,
    kernel_f64,
    madd_f64,
    f64,
    DoubleVec,
    DOUBLE_LANES,
    64
);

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
    const TILES: usize = 64 / (4 * DOUBLE_LANES);
    match side {
        Side::Left => packed_f64::<true, false, TILES>(alpha, a, n, b, n, beta, c, triangle),
        Side::Right => packed_f64::<false, true, TILES>(alpha, b, n, a, n, beta, c, triangle),
    }
}

// Complex GEMM. Pack a short RHS panel into separate
// real and imaginary vectors, then reuse it across a tile of output rows.
macro_rules! packed_complex_gemm {
    ($name:ident, $kernel:ident, $madd:ident, $complex:ident, $real:ty, $vec:ident, $lanes:ident) => {
        #[inline(always)]
        fn $kernel<const MR: usize, const FUSE_SUM: bool>(
            a: &[[crate::$complex; MR]],
            b: &[[$vec; 4]],
            sums: &mut [[$vec; 4]; MR],
        ) {
            let mut tile = *sums;
            for (left, &[br0, bi0, br1, bi1]) in a.iter().zip(b) {
                for (&left, [re0, im0, re1, im1]) in left.iter().zip(&mut tile) {
                    let ar = $vec::splat(left.re);
                    if FUSE_SUM {
                        *re0 = $madd(-left.im, bi0, $madd(left.re, br0, *re0));
                        *im0 = $madd(left.im, br0, $madd(left.re, bi0, *im0));
                        *re1 = $madd(-left.im, bi1, $madd(left.re, br1, *re1));
                        *im1 = $madd(left.im, br1, $madd(left.re, bi1, *im1));
                    } else if cfg!(all(target_arch = "aarch64", target_feature = "neon")) {
                        // Fuse within each product so its two terms can cancel
                        // before they reach the running sum.
                        *re0 += $madd(-left.im, bi0, ar * br0);
                        *im0 += $madd(left.im, br0, ar * bi0);
                        *re1 += $madd(-left.im, bi1, ar * br1);
                        *im1 += $madd(left.im, br1, ar * bi1);
                    } else {
                        let ai = $vec::splat(left.im);
                        *re0 += ar * br0 - ai * bi0;
                        *im0 += ar * bi0 + ai * br0;
                        *re1 += ar * br1 - ai * bi1;
                        *im1 += ar * bi1 + ai * br1;
                    }
                }
            }
            *sums = tile;
        }

        pub(crate) fn $name<const KC: usize>(
            alpha: crate::$complex,
            a: MatrixRef<'_, crate::$complex>,
            ta: Transpose,
            b: MatrixRef<'_, crate::$complex>,
            tb: Transpose,
            beta: crate::$complex,
            c: &mut MatrixMut<'_, crate::$complex>,
        ) -> bool {
            use crate::$complex;
            // As for real GEMM, each output row requires four vector accumulators.
            // AVX-512 provides enough registers for four rows of accumulators.
            const WIDE_X86: bool = cfg!(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "fma"
            ));
            const MR: usize = if cfg!(target_arch = "x86_64") && !WIDE_X86 {
                2
            } else {
                4
            };
            const ROW_TILES: usize = 32 / MR;
            const NR: usize = 2 * $lanes;
            let (m, n) = c.shape();
            let k = a.op_shape(ta).1;
            let neon = cfg!(all(target_arch = "aarch64", target_feature = "neon"));
            let min_rows = if neon {
                16
            } else if cfg!(target_arch = "x86_64") {
                32
            } else {
                64
            };
            let min_cols = if neon { 16 } else { 32 };
            if m < min_rows || k < min_cols || n < min_cols {
                return false;
            }
            // The NEON kernel can cover the cost of packing smaller products.
            // Other targets need more work to amortize a transformed operand.
            if !neon && (ta != Transpose::None || tb != Transpose::None) && (k < 64 || n < 64) {
                return false;
            }
            let zero = $complex::new(0.0, 0.0);
            // A finite component bound leaves room to accumulate both
            // terms directly. Allow cancellation within each product for
            // extreme or non-finite operands.
            let bound = (<$real>::MAX / (8. * k as $real)).sqrt();
            let within_bound = |view: MatrixRef<'_, $complex>| {
                (0..view.rows()).all(|r| {
                    view.row(r).iter().fold(true, |within, z| {
                        within & (z.re.abs() <= bound) & (z.im.abs() <= bound)
                    })
                })
            };
            let min_fused_depth = if size_of::<$real>() == 4 { 64 } else { 32 };
            let fuse_sum =
                (neon || WIDE_X86) && k >= min_fused_depth && within_bound(a) && within_bound(b);
            let pack_left = |r: usize, p: usize, panel: &mut [[$complex; MR]]| {
                let rows = (m - r).min(MR);
                if ta == Transpose::None {
                    let depth = panel.len();
                    for i in 0..rows {
                        for (values, &value) in panel.iter_mut().zip(&a.row(r + i)[p..p + depth]) {
                            values[i] = value;
                        }
                    }
                } else {
                    // A stored row already corresponds to one depth in the panel.
                    for (q, values) in panel.iter_mut().enumerate() {
                        let input = &a.row(p + q)[r..r + rows];
                        if ta == Transpose::ConjugateTranspose {
                            for (dst, &value) in values.iter_mut().zip(input) {
                                *dst = value.conj();
                            }
                        } else {
                            values[..rows].copy_from_slice(input);
                        }
                    }
                }
            };
            let mut left = Vec::new();
            let left_elements = m.div_ceil(MR).saturating_mul(k);
            // Pack a transformed A straight into the cache, using the
            // memory budget previously needed for its transpose.
            let left_cache_bytes = if ta == Transpose::None { 16 } else { 32 } * 1024 * 1024;
            if left_elements <= left_cache_bytes / size_of::<[$complex; MR]>()
                && left.try_reserve_exact(left_elements).is_ok()
            {
                left.resize(left_elements, [zero; MR]);
                for (r, panel) in left.chunks_exact_mut(k).enumerate() {
                    pack_left(r * MR, 0, panel);
                }
            }
            let mut packed = [[$vec::ZERO; 4]; KC];
            let mut cached = Vec::new();
            if k > KC && m >= 2 * MR * ROW_TILES && k <= 16 * KC {
                let panels = k.div_ceil(KC);
                if cached.try_reserve_exact(panels).is_ok() {
                    cached.resize(panels, packed);
                }
            }
            for j in (0..n).step_by(NR) {
                let cols = (n - j).min(NR);
                for i in (0..m).step_by(MR * ROW_TILES) {
                    let rows = (m - i).min(MR * ROW_TILES);
                    let mut tile = [[[$vec::ZERO; 4]; MR]; ROW_TILES];
                    let tile = &mut tile[..rows.div_ceil(MR)];
                    for p in (0..k).step_by(KC) {
                        let depth = (k - p).min(KC);
                        let reuse = !cached.is_empty();
                        let panel = if reuse {
                            &mut cached[p / KC]
                        } else {
                            &mut packed
                        };
                        let panel = &mut panel[..depth];
                        // With one depth panel the packed RHS still
                        // belongs to the current column tile on later row tiles.
                        if (k > KC && !reuse) || i == 0 {
                            for (q, out) in panel.iter_mut().enumerate() {
                                if tb == Transpose::None && cols == NR {
                                    let input = &b.row(p + q)[j..j + NR];
                                    *out = [
                                        $vec::from(std::array::from_fn(|x| input[x].re)),
                                        $vec::from(std::array::from_fn(|x| input[x].im)),
                                        $vec::from(std::array::from_fn(|x| input[x + $lanes].re)),
                                        $vec::from(std::array::from_fn(|x| input[x + $lanes].im)),
                                    ];
                                    continue;
                                }
                                let mut re = [0.0; NR];
                                let mut im = [0.0; NR];
                                if tb == Transpose::None {
                                    for ((r, i), value) in
                                        re.iter_mut().zip(&mut im).zip(&b.row(p + q)[j..j + cols])
                                    {
                                        *r = value.re;
                                        *i = value.im;
                                    }
                                } else {
                                    // Transpose B while packing so a separate copy of
                                    // the full operand is unnecessary.
                                    for s in 0..cols {
                                        let value = b.row(j + s)[p + q];
                                        re[s] = value.re;
                                        im[s] = if tb == Transpose::ConjugateTranspose {
                                            -value.im
                                        } else {
                                            value.im
                                        };
                                    }
                                }
                                *out = [
                                    $vec::from(std::array::from_fn(|x| re[x])),
                                    $vec::from(std::array::from_fn(|x| im[x])),
                                    $vec::from(std::array::from_fn(|x| re[x + $lanes])),
                                    $vec::from(std::array::from_fn(|x| im[x + $lanes])),
                                ];
                            }
                        }
                        for (r, acc) in tile.iter_mut().enumerate() {
                            let row = i + r * MR;
                            let scratch;
                            let lhs = if left.is_empty() {
                                let mut data = [[zero; MR]; KC];
                                pack_left(row, p, &mut data[..depth]);
                                scratch = data;
                                &scratch[..depth]
                            } else {
                                let offset = row / MR * k + p;
                                &left[offset..offset + depth]
                            };
                            if fuse_sum {
                                $kernel::<MR, true>(lhs, panel, acc);
                            } else {
                                $kernel::<MR, false>(lhs, panel, acc);
                            }
                        }
                    }
                    for (r, &[re0, im0, re1, im1]) in tile.iter().flatten().take(rows).enumerate() {
                        let re = [re0.to_array(), re1.to_array()];
                        let im = [im0.to_array(), im1.to_array()];
                        let product = |s: usize| {
                            alpha
                                * $complex::new(
                                    re[s / $lanes][s % $lanes],
                                    im[s / $lanes][s % $lanes],
                                )
                        };
                        let row = &mut c.row_mut(i + r)[j..j + cols];
                        if beta == zero {
                            for (s, dest) in row.iter_mut().enumerate() {
                                *dest = product(s);
                            }
                        } else {
                            for (s, dest) in row.iter_mut().enumerate() {
                                *dest = product(s) + beta * *dest;
                            }
                        }
                    }
                }
            }
            true
        }
    };
}

packed_complex_gemm!(
    gemm_c32,
    kernel_c32,
    madd_f32,
    Complex32,
    f32,
    FloatVec,
    FLOAT_LANES
);
packed_complex_gemm!(
    gemm_c64,
    kernel_c64,
    madd_f64,
    Complex64,
    f64,
    DoubleVec,
    DOUBLE_LANES
);
