//! Runtime-checked x86-64 SIMD kernels. No global target flags required.
#![cfg(target_arch = "x86_64")]
#![deny(unsafe_op_in_unsafe_fn)]

pub mod complex_rows;
pub mod eigen;
pub mod lu;
#[cfg(all(feature = "threading", target_os = "linux"))]
pub mod numa;
pub mod solve;

/// Number of independent output rows per register tile.
pub const MR: usize = 6;

/// A capability token. Only detection can construct one.
#[derive(Clone, Copy, Debug)]
pub struct Cpu {
    wide: bool,
}

impl Cpu {
    pub fn detect() -> Option<Self> {
        Self::avx512().or_else(Self::avx2)
    }

    pub fn avx2() -> Option<Self> {
        (is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
            .then_some(Self { wide: false })
    }

    pub fn avx512() -> Option<Self> {
        is_x86_feature_detected!("avx512f").then_some(Self { wide: true })
    }

    pub fn name(self) -> &'static str {
        if self.wide {
            "avx512"
        } else {
            "avx2"
        }
    }

    pub fn bytes(self) -> usize {
        if self.wide {
            64
        } else {
            32
        }
    }
}

// Reduce balanced halves in registers. AVX-512 provides a dedicated
// reduction intrinsic. AVX2 uses a scalar expression for the same tree.
macro_rules! reduce_dot {
    ($value:expr, $store:ident, $w:literal, $reduce:ident) => {
        $reduce($value)
    };
    ($value:expr, $store:ident, $w:literal) => {{
        let mut lanes = [0.; $w];
        // SAFETY: lanes holds exactly one vector.
        unsafe {
            $store(lanes.as_mut_ptr(), $value);
        }
        let mut half = $w / 2;
        while half != 0 {
            for l in 0..half {
                lanes[l] += lanes[l + half];
            }
            half /= 2;
        }
        lanes[0]
    }};
}

// All loads and stores except masked tails operate on complete fixed-size
// chunks. Unaligned instructions accept any alignment of the source slice.
macro_rules! kernels {
    ($module:ident, $feature:literal, $t:ty, $w:literal, $load:ident, $store:ident,
     $splat:ident, $mul:ident, $fma:ident, $add:ident, $swap:ident, $perm:literal $(, $maskload:ident, $maskstore:ident, $reduce:ident)?) => {
        mod $module {
            use super::MR;
            use std::arch::x86_64::*;

            // A small contiguous product fits in cache without panel packing.
            // Reuse each RHS load across a group of rows.
            #[target_feature(enable = $feature)]
            unsafe fn dense<const ROWS: usize, const VECS: usize>(
                a: &[$t],
                b: &[$t],
                c: &mut [$t],
                n: usize,
                k: usize,
            ) {
                for (left, out) in a.chunks_exact(ROWS * k).zip(c.chunks_exact_mut(ROWS * n)) {
                    for j in (0..n).step_by(VECS * $w) {
                        let mut sums = [[$splat(0.); VECS]; ROWS];
                        for p in 0..k {
                            let mut right = [$splat(0.); VECS];
                            for (v, value) in right.iter_mut().enumerate() {
                                // SAFETY: n is a multiple of the tile width and B
                                // has k rows, each with n contiguous elements.
                                *value = unsafe { $load(b.as_ptr().add(p * n + j + v * $w)) };
                            }
                            for (i, row) in sums.iter_mut().enumerate() {
                                // SAFETY: each left block contains ROWS complete rows.
                                let weight = $splat(unsafe { *left.get_unchecked(i * k + p) });
                                for (sum, rhs) in row.iter_mut().zip(right) {
                                    *sum = $fma(weight, rhs, *sum);
                                }
                            }
                        }
                        for (i, row) in sums.iter().enumerate() {
                            for (v, &sum) in row.iter().enumerate() {
                                // SAFETY: the last vector ends at or before n.
                                unsafe {
                                    $store(out.as_mut_ptr().add(i * n + j + v * $w), sum);
                                }
                            }
                        }
                    }
                }
            }

            #[target_feature(enable = $feature)]
            pub(super) unsafe fn small(
                [m, n, k]: [usize; 3],
                a: &[$t],
                b: &[$t],
                c: &mut [$t],
            ) -> bool {
                // SAFETY: the wrapper checked all slice lengths. These branches
                // require complete row groups and complete vector tiles.
                if n % (2 * $w) == 0 && m % 4 == 0 {
                    unsafe {
                        dense::<4, 2>(a, b, c, n, k);
                    }
                } else if n == $w && m % 8 == 0 {
                    unsafe {
                        dense::<8, 1>(a, b, c, n, k);
                    }
                } else {
                    return false;
                }
                true
            }

            #[target_feature(enable = $feature)]
            pub(super) unsafe fn tile(a: &[[$t; MR]], b: &[$t], out: &mut [[$t; 32]; MR]) {
                let mut sums = [[$splat(0.); 2]; MR];
                for (a, b) in a.iter().zip(b.as_chunks::<{ 2 * $w }>().0) {
                    // SAFETY: b contains two complete vectors.
                    let (lo, hi) = unsafe { ($load(b.as_ptr()), $load(b[$w..].as_ptr())) };
                    for (row, &v) in sums.iter_mut().zip(a) {
                        let lhs = $splat(v);
                        row[0] = $fma(lhs, lo, row[0]);
                        row[1] = $fma(lhs, hi, row[1]);
                    }
                }
                for (dst, [lo, hi]) in out.iter_mut().zip(sums) {
                    // SAFETY: two vectors fit in each 32-element row.
                    unsafe {
                        $store(dst.as_mut_ptr(), lo);
                        $store(dst[$w..].as_mut_ptr(), hi);
                    }
                }
            }

            #[target_feature(enable = $feature)]
            pub(super) unsafe fn half_tile(a: &[[$t; MR]], b: &[$t], out: &mut [[$t; 32]; MR]) {
                let mut sums = [$splat(0.); MR];
                for (a, b) in a.iter().zip(b.as_chunks::<{ 2 * $w }>().0) {
                    // SAFETY: the first vector of each full packed row is present.
                    let lo = unsafe { $load(b.as_ptr()) };
                    for (sum, &v) in sums.iter_mut().zip(a) {
                        *sum = $fma($splat(v), lo, *sum);
                    }
                }
                for (dst, lo) in out.iter_mut().zip(sums) {
                    // SAFETY: a vector fits in each 32-element row.
                    unsafe { $store(dst.as_mut_ptr(), lo); }
                }
            }

            // A strip outside a symmetric diagonal tile contributes
            // to four row sums and to the mirrored output at the same time.
            #[target_feature(enable = $feature)]
            pub(super) unsafe fn symmetric_rows(
                rows: [&[$t]; 4], weights: [$t; 4], x: &[$t], y: &mut [$t],
            ) -> [$t; 4] {
                let mut sums = [$splat(0.); 4];
                let scales = weights.map(|w| $splat(w));
                let mut j = 0;
                // SAFETY: the dispatcher checked all six slices have equal
                // length. Full vectors fit, and prefix and tail masks cover only
                // active lanes of the same slices.
                unsafe {
                    $(
                        // With a whole-vector row stride, one masked prefix
                        // aligns all four matrix streams. Leave short strips
                        // and irregularly spaced packed rows alone.
                        if x.len() >= 16 * $w
                            && (rows[0].as_ptr().addr() ^ rows[1].as_ptr().addr()) % 64 == 0
                        {
                            let prefix = rows[0].as_ptr().align_offset(64);
                            if prefix != 0 && prefix < $w {
                                let mask = ((1u32 << prefix) - 1) as _;
                                let input = $maskload(mask, x.as_ptr());
                                let mut out = $maskload(mask, y.as_ptr());
                                for i in 0..4 {
                                    let a = $maskload(mask, rows[i].as_ptr());
                                    sums[i] = $fma(a, input, sums[i]);
                                    out = $fma(a, scales[i], out);
                                }
                                $maskstore(y.as_mut_ptr(), mask, out);
                                j = prefix;
                            }
                        }
                    )?
                    while j + $w <= x.len() {
                        let input = $load(x.as_ptr().add(j));
                        let mut out = $load(y.as_ptr().add(j));
                        for i in 0..4 {
                            let a = $load(rows[i].as_ptr().add(j));
                            sums[i] = $fma(a, input, sums[i]);
                            out = $fma(a, scales[i], out);
                        }
                        $store(y.as_mut_ptr().add(j), out);
                        j += $w;
                    }
                    $(
                        if j < x.len() {
                            let mask = ((1u32 << (x.len() - j)) - 1) as _;
                            let input = $maskload(mask, x.as_ptr().add(j));
                            let mut out = $maskload(mask, y.as_ptr().add(j));
                            for i in 0..4 {
                                let a = $maskload(mask, rows[i].as_ptr().add(j));
                                sums[i] = $fma(a, input, sums[i]);
                                out = $fma(a, scales[i], out);
                            }
                            $maskstore(y.as_mut_ptr().add(j), mask, out);
                            j = x.len();
                        }
                    )?
                }
                let mut result = sums.map(|v| reduce_dot!(v, $store, $w $(, $reduce)?));
                for k in j..x.len() {
                    for i in 0..4 {
                        result[i] += rows[i][k] * x[k];
                        y[k] += rows[i][k] * weights[i];
                    }
                }
                result
            }

            // Keep the input vector hot across four rows. Two independent
            // accumulators per row hide FMA latency without spilling on AVX2.
            #[target_feature(enable = $feature)]
            unsafe fn row_dots<const R: usize>(
                a: &[$t], stride: usize, x: &[$t], y: &mut [$t], alpha: $t, beta: $t,
            ) {
                let mut sums = [[$splat(0.); 2]; R];
                let mut j = 0;
                // SAFETY: gemv checks the last row extent. Both loads stay
                // within the logical columns, even for an unpadded final row.
                unsafe {
                    while j + 2 * $w <= x.len() {
                        let lo = $load(x.as_ptr().add(j));
                        let hi = $load(x.as_ptr().add(j + $w));
                        for (i, pair) in sums.iter_mut().enumerate() {
                            let row = a.as_ptr().add(i * stride + j);
                            pair[0] = $fma($load(row), lo, pair[0]);
                            pair[1] = $fma($load(row.add($w)), hi, pair[1]);
                        }
                        j += 2 * $w;
                    }
                    if j + $w <= x.len() {
                        let input = $load(x.as_ptr().add(j));
                        for (i, pair) in sums.iter_mut().enumerate() {
                            pair[0] = $fma($load(a.as_ptr().add(i * stride + j)), input, pair[0]);
                        }
                        j += $w;
                    }
                    $(
                        if j < x.len() {
                            let mask = ((1u32 << (x.len() - j)) - 1) as _;
                            let input = $maskload(mask, x.as_ptr().add(j));
                            for (i, pair) in sums.iter_mut().enumerate() {
                                let row = $maskload(mask, a.as_ptr().add(i * stride + j));
                                pair[1] = $fma(row, input, pair[1]);
                            }
                        }
                        j = x.len();
                    )?
                }
                for (i, ([lo, hi], dst)) in sums.into_iter().zip(y).enumerate() {
                    let mut sum = reduce_dot!($add(lo, hi), $store, $w $(, $reduce)?);
                    for k in j..x.len() {
                        sum = a[i * stride + k].mul_add(x[k], sum);
                    }
                    let value = alpha * sum;
                    *dst = if beta == 0. { value } else { value + beta * *dst };
                }
            }

            #[target_feature(enable = $feature)]
            pub(super) unsafe fn gemv(
                a: &[$t], stride: usize, x: &[$t], y: &mut [$t],
                alpha: $t, beta: $t, transpose: bool,
            ) {
                if !transpose {
                    // On EPYC, stream long FP64 rows in address order for
                    // L3-sized matrices. Keep four memory streams in flight
                    // for larger matrices and reuse x across smaller rows.
                    const MIB: usize = 1024 * 1024;
                    if $w == 8 && size_of::<$t>() == 8
                        && size_of_val(x) >= 4096
                        && (4 * MIB..=16 * MIB).contains(&size_of_val(x).saturating_mul(y.len()))
                    {
                        for (i, dst) in y.iter_mut().enumerate() {
                            // SAFETY: the wrapper checked all rows and features.
                            let row = &a[i * stride..i * stride + x.len()];
                            unsafe { row_dots::<1>(row, stride, x, std::slice::from_mut(dst), alpha, beta) };
                        }
                        return;
                    }
                    let (blocks, tail) = y.as_chunks_mut::<4>();
                    for (i, block) in blocks.iter_mut().enumerate() {
                        // SAFETY: the wrapper checked all rows and features.
                        unsafe { row_dots::<4>(&a[4 * i * stride..], stride, x, block, alpha, beta) };
                    }
                    for (i, dst) in tail.iter_mut().enumerate() {
                        // SAFETY: the remaining rows are also complete.
                        let row = &a[(4 * blocks.len() + i) * stride..];
                        unsafe {
                            row_dots::<1>(row, stride, x, std::slice::from_mut(dst), alpha, beta)
                        };
                    }
                    return;
                }
                if beta == 0. {
                    y.fill(0.);
                } else if beta != 1. {
                    // SAFETY: scaling only reads and writes y.
                    unsafe { update(beta, None, y); }
                }
                let (groups, rest) = x.as_chunks::<4>();
                for (i, group) in groups.iter().enumerate() {
                    let weights = group.map(|v| alpha * v);
                    let factors = weights.map(|w| $splat(w));
                    let row = &a[4 * i * stride..];
                    let (blocks, tail) = y.as_chunks_mut::<$w>();
                    for (j, block) in blocks.iter_mut().enumerate() {
                        // SAFETY: the four rows contain at least y.len() columns.
                        unsafe {
                            let mut value = $load(block.as_ptr());
                            for (r, factor) in factors.iter().enumerate() {
                                let src = row.as_ptr().add(r * stride + j * $w);
                                value = $fma($load(src), *factor, value);
                            }
                            $store(block.as_mut_ptr(), value);
                        }
                    }
                    let end = blocks.len() * $w;
                    $(
                        if !tail.is_empty() {
                            let mask = ((1u32 << tail.len()) - 1) as _;
                            // SAFETY: the mask restricts all accesses to tail.len() lanes.
                            unsafe {
                                let mut value = $maskload(mask, tail.as_ptr());
                                for (r, factor) in factors.iter().enumerate() {
                                    let src = row.as_ptr().add(r * stride + end);
                                    value = $fma($maskload(mask, src), *factor, value);
                                }
                                $maskstore(tail.as_mut_ptr(), mask, value);
                            }
                            continue;
                        }
                    )?
                    for (j, dst) in tail.iter_mut().enumerate() {
                        for (r, weight) in weights.iter().enumerate() {
                            *dst = row[r * stride + end + j].mul_add(*weight, *dst);
                        }
                    }
                }
                for (i, &v) in (4 * groups.len()..).zip(rest) {
                    let start = i * stride;
                    // SAFETY: each row contains exactly y.len() logical columns.
                    unsafe { update(alpha * v, Some(&a[start..start + y.len()]), y); }
                }
            }

            #[target_feature(enable = $feature)]
            pub(super) unsafe fn dot(x: &[$t], y: &[$t]) -> $t {
                let mut sums = [$splat(0.); 4];
                let (xs, xt) = x.as_chunks::<{ 4 * $w }>();
                let (ys, yt) = y.as_chunks::<{ 4 * $w }>();
                for (x, y) in xs.iter().zip(ys) {
                    for (i, s) in sums.iter_mut().enumerate() {
                        // SAFETY: each block holds four vectors.
                        unsafe {
                            *s = $fma(
                                $load(x[i * $w..].as_ptr()),
                                $load(y[i * $w..].as_ptr()),
                                *s,
                            );
                        }
                    }
                }
                let mut acc = $add($add(sums[0], sums[1]), $add(sums[2], sums[3]));
                let (xs, xt) = xt.as_chunks::<$w>();
                let (ys, yt) = yt.as_chunks::<$w>();
                for (x, y) in xs.iter().zip(ys) {
                    // SAFETY: both chunks have exactly one vector.
                    unsafe {
                        acc = $fma($load(x.as_ptr()), $load(y.as_ptr()), acc);
                    }
                }
                let mut lanes = [0.; $w];
                // SAFETY: lanes is one complete vector.
                unsafe {
                    $store(lanes.as_mut_ptr(), acc);
                }
                xt.iter()
                    .zip(yt)
                    .fold(lanes.iter().sum(), |s, (&x, &y)| x.mul_add(y, s))
            }

            // Keep straight and crossed products independent until the final
            // reduction. Each group consumes the row and input vector once.
            #[target_feature(enable = $feature)]
            pub(super) unsafe fn complex_dot(x: &[$t], y: &[$t], conj: bool) -> [$t; 2] {
                let mut real = [$splat(0.); 4];
                let mut imag = [$splat(0.); 4];
                let (xs, xt) = x.as_chunks::<{ 4 * $w }>();
                let (ys, yt) = y.as_chunks::<{ 4 * $w }>();
                for (x, y) in xs.iter().zip(ys) {
                    for i in 0..4 {
                        // SAFETY: every block has four complete vectors.
                        let (a, b) = unsafe {
                            (
                                $load(x[i * $w..].as_ptr()),
                                $load(y[i * $w..].as_ptr()),
                            )
                        };
                        real[i] = $fma(a, b, real[i]);
                        imag[i] = $fma(a, $swap::<$perm>(b), imag[i]);
                    }
                }
                let mut r = $add($add(real[0], real[1]), $add(real[2], real[3]));
                let mut i = $add($add(imag[0], imag[1]), $add(imag[2], imag[3]));
                let (xs, xt) = xt.as_chunks::<$w>();
                let (ys, yt) = yt.as_chunks::<$w>();
                for (x, y) in xs.iter().zip(ys) {
                    // SAFETY: these are complete vectors.
                    let (a, b) = unsafe { ($load(x.as_ptr()), $load(y.as_ptr())) };
                    r = $fma(a, b, r);
                    i = $fma(a, $swap::<$perm>(b), i);
                }
                let (mut rs, mut is) = ([0.; $w], [0.; $w]);
                // SAFETY: each array holds one complete vector.
                unsafe {
                    $store(rs.as_mut_ptr(), r);
                    $store(is.as_mut_ptr(), i);
                }
                let sign = if conj { -1. } else { 1. };
                let (mut re, mut im) = (0., 0.);
                for (&[rr, ii], &[ri, ir]) in rs.as_chunks::<2>().0.iter().zip(is.as_chunks::<2>().0) {
                    re += rr - sign * ii;
                    im += ri + sign * ir;
                }
                for (&[a, b], &[c, d]) in xt.as_chunks::<2>().0.iter().zip(yt.as_chunks::<2>().0) {
                    re += a * c - sign * b * d;
                    im += a * d + sign * b * c;
                }
                [re, im]
            }

            // Interleaved complex update. The two coefficient vectors apply the
            // real and cross terms without shuffling the matrix into scratch.
            #[target_feature(enable = $feature)]
            pub(super) unsafe fn complex_update(
                [re, im]: [$t; 2],
                x: &[$t],
                y: &mut [$t],
                conj: bool,
            ) {
                let sign = if conj { -1. } else { 1. };
                let real: [$t; $w] = std::array::from_fn(|i| if i % 2 == 0 { re } else { sign * re });
                let cross: [$t; $w] =
                    std::array::from_fn(|i| if i % 2 == 0 { -sign * im } else { im });
                let (xs, xt) = x.as_chunks::<$w>();
                let (ys, yt) = y.as_chunks_mut::<$w>();
                // SAFETY: the coefficient arrays and each input and output chunk
                // contain exactly one vector. Adjacent lanes form complex pairs.
                unsafe {
                    let vr = $load(real.as_ptr());
                    let vi = $load(cross.as_ptr());
                    for (src, dst) in xs.iter().zip(ys) {
                        let a = $load(src.as_ptr());
                        let acc = $fma(vr, a, $load(dst.as_ptr()));
                        $store(dst.as_mut_ptr(), $fma(vi, $swap::<$perm>(a), acc));
                    }
                }
                for (&[r, i], dst) in xt.as_chunks::<2>().0.iter().zip(yt.as_chunks_mut::<2>().0) {
                    dst[0] += re * r - im * (sign * i);
                    dst[1] += im * r + re * (sign * i);
                }
            }

            // None scales y in place. Some(x) computes y += alpha*x.
            #[target_feature(enable = $feature)]
            pub(super) unsafe fn update(alpha: $t, x: Option<&[$t]>, y: &mut [$t]) {
                let scale = $splat(alpha);
                let (blocks, tail) = y.as_chunks_mut::<$w>();
                let end = blocks.len() * $w;
                for (i, dst) in blocks.iter_mut().enumerate() {
                    // SAFETY: the public wrapper checks equal lengths and
                    // each iteration covers one complete vector of both slices.
                    unsafe {
                        let old = $load(dst.as_ptr());
                        let value = match x {
                            Some(x) => $fma(scale, $load(x[i * $w..].as_ptr()), old),
                            None => $mul(scale, old),
                        };
                        $store(dst.as_mut_ptr(), value);
                    }
                }
                $(
                    if !tail.is_empty() {
                        let mask = ((1u32 << tail.len()) - 1) as _;
                        // SAFETY: exactly the low tail.len() lanes are active.
                        unsafe {
                            let old = $maskload(mask, tail.as_ptr());
                            let value = match x {
                                Some(x) => $fma(scale, $maskload(mask, x[end..].as_ptr()), old),
                                None => $mul(scale, old),
                            };
                            $maskstore(tail.as_mut_ptr(), mask, value);
                        }
                        return;
                    }
                )?
                for (i, dst) in tail.iter_mut().enumerate() {
                    *dst = match x {
                        Some(x) => alpha.mul_add(x[end + i], *dst),
                        None => alpha * *dst,
                    };
                }
            }
        }
    };
}

kernels!(
    s256,
    "avx2,fma",
    f32,
    8,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_set1_ps,
    _mm256_mul_ps,
    _mm256_fmadd_ps,
    _mm256_add_ps,
    _mm256_permute_ps,
    177
);
kernels!(
    d256,
    "avx2,fma",
    f64,
    4,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_set1_pd,
    _mm256_mul_pd,
    _mm256_fmadd_pd,
    _mm256_add_pd,
    _mm256_permute_pd,
    5
);
kernels!(
    s512,
    "avx512f",
    f32,
    16,
    _mm512_loadu_ps,
    _mm512_storeu_ps,
    _mm512_set1_ps,
    _mm512_mul_ps,
    _mm512_fmadd_ps,
    _mm512_add_ps,
    _mm512_permute_ps,
    177,
    _mm512_maskz_loadu_ps,
    _mm512_mask_storeu_ps,
    _mm512_reduce_add_ps
);
kernels!(
    d512,
    "avx512f",
    f64,
    8,
    _mm512_loadu_pd,
    _mm512_storeu_pd,
    _mm512_set1_pd,
    _mm512_mul_pd,
    _mm512_fmadd_pd,
    _mm512_add_pd,
    _mm512_permute_pd,
    85,
    _mm512_maskz_loadu_pd,
    _mm512_mask_storeu_pd,
    _mm512_reduce_add_pd
);

pub trait Real: Copy {
    fn gemv(
        cpu: Cpu,
        a: &[Self],
        stride: usize,
        x: &[Self],
        y: &mut [Self],
        scales: [Self; 2],
        transpose: bool,
    );
    fn small(cpu: Cpu, shape: [usize; 3], a: &[Self], b: &[Self], c: &mut [Self]) -> bool;
    fn tile(cpu: Cpu, a: &[[Self; MR]], b: &[Self], out: &mut [[Self; 32]; MR]);
    /// Compute the first vector of a tile. The RHS retains its full packed stride.
    fn half_tile(cpu: Cpu, a: &[[Self; MR]], b: &[Self], out: &mut [[Self; 32]; MR]) {
        Self::tile(cpu, a, b, out);
    }
    fn dot(cpu: Cpu, x: &[Self], y: &[Self]) -> Self;
    fn update(cpu: Cpu, alpha: Self, x: Option<&[Self]>, y: &mut [Self]);
    fn complex_dot(cpu: Cpu, x: &[Self], y: &[Self], conj: bool) -> [Self; 2];
    fn complex_update(cpu: Cpu, alpha: [Self; 2], x: &[Self], y: &mut [Self], conj: bool);
}

/// Fused updates for rectangular strips of real symmetric matrices.
pub trait SymmetricRows: Real {
    /// Return the four row dots and add the weighted rows to the output.
    /// Each row and both vectors must have equal lengths.
    fn symmetric_rows(
        cpu: Cpu,
        rows: [&[Self]; 4],
        weights: [Self; 4],
        x: &[Self],
        y: &mut [Self],
    ) -> [Self; 4];
}

macro_rules! dispatch {
    ($t:ty, $small:ident, $large:ident) => {
        impl SymmetricRows for $t {
            fn symmetric_rows(
                cpu: Cpu,
                rows: [&[Self]; 4],
                weights: [Self; 4],
                x: &[Self],
                y: &mut [Self],
            ) -> [Self; 4] {
                assert_eq!(x.len(), y.len());
                assert!(rows.iter().all(|row| row.len() == x.len()));
                // SAFETY: Cpu guarantees the target features. The slice
                // lengths above bound every vector load and store.
                unsafe {
                    if cpu.wide {
                        $large::symmetric_rows(rows, weights, x, y)
                    } else {
                        $small::symmetric_rows(rows, weights, x, y)
                    }
                }
            }
        }

        impl Real for $t {
            fn gemv(
                cpu: Cpu,
                a: &[Self],
                stride: usize,
                x: &[Self],
                y: &mut [Self],
                [alpha, beta]: [Self; 2],
                transpose: bool,
            ) {
                let (m, n) = if transpose {
                    (x.len(), y.len())
                } else {
                    (y.len(), x.len())
                };
                if m == 0 || n == 0 {
                    return;
                }
                assert!(stride >= n && a.len() >= n && m - 1 <= (a.len() - n) / stride);
                // SAFETY: Cpu guarantees target features. The overflow-free
                // check above proves the last row ends inside the input.
                unsafe {
                    if cpu.wide {
                        $large::gemv(a, stride, x, y, alpha, beta, transpose)
                    } else {
                        $small::gemv(a, stride, x, y, alpha, beta, transpose)
                    }
                }
            }

            fn small(cpu: Cpu, shape: [usize; 3], a: &[Self], b: &[Self], c: &mut [Self]) -> bool {
                let [m, n, k] = shape;
                if !(1..=128).contains(&m)
                    || !(1..=128).contains(&n)
                    || !(1..=128).contains(&k)
                    || a.len() != m * k
                    || b.len() != k * n
                    || c.len() != m * n
                {
                    return false;
                }
                // SAFETY: Cpu guarantees target features and the bounded dimensions
                // above guarantee exact lengths and overflow-free index arithmetic.
                unsafe {
                    if cpu.wide {
                        $large::small(shape, a, b, c)
                    } else {
                        $small::small(shape, a, b, c)
                    }
                }
            }
            fn tile(cpu: Cpu, a: &[[Self; MR]], b: &[Self], out: &mut [[Self; 32]; MR]) {
                assert_eq!(b.len(), a.len() * (2 * cpu.bytes() / size_of::<Self>()));
                // SAFETY: Cpu guarantees the selected target features.
                unsafe {
                    if cpu.wide {
                        $large::tile(a, b, out)
                    } else {
                        $small::tile(a, b, out)
                    }
                }
            }
            fn half_tile(cpu: Cpu, a: &[[Self; MR]], b: &[Self], out: &mut [[Self; 32]; MR]) {
                assert_eq!(b.len(), a.len() * (2 * cpu.bytes() / size_of::<Self>()));
                // SAFETY: Cpu guarantees the selected target features.
                unsafe {
                    if cpu.wide {
                        $large::half_tile(a, b, out)
                    } else {
                        $small::half_tile(a, b, out)
                    }
                }
            }
            fn dot(cpu: Cpu, x: &[Self], y: &[Self]) -> Self {
                assert_eq!(x.len(), y.len());
                // SAFETY: Cpu guarantees the selected target features.
                unsafe {
                    if cpu.wide {
                        $large::dot(x, y)
                    } else {
                        $small::dot(x, y)
                    }
                }
            }
            fn complex_dot(cpu: Cpu, x: &[Self], y: &[Self], conj: bool) -> [Self; 2] {
                assert_eq!(x.len(), y.len());
                assert_eq!(x.len() % 2, 0);
                // SAFETY: Cpu guarantees the selected target features.
                unsafe {
                    if cpu.wide {
                        $large::complex_dot(x, y, conj)
                    } else {
                        $small::complex_dot(x, y, conj)
                    }
                }
            }
            fn complex_update(cpu: Cpu, alpha: [Self; 2], x: &[Self], y: &mut [Self], conj: bool) {
                assert_eq!(x.len(), y.len());
                assert_eq!(x.len() % 2, 0);
                // SAFETY: Cpu guarantees the selected target features.
                unsafe {
                    if cpu.wide {
                        $large::complex_update(alpha, x, y, conj)
                    } else {
                        $small::complex_update(alpha, x, y, conj)
                    }
                }
            }
            fn update(cpu: Cpu, alpha: Self, x: Option<&[Self]>, y: &mut [Self]) {
                if let Some(x) = x {
                    assert_eq!(x.len(), y.len());
                }
                // SAFETY: features and lengths have been checked.
                unsafe {
                    if cpu.wide {
                        $large::update(alpha, x, y)
                    } else {
                        $small::update(alpha, x, y)
                    }
                }
            }
        }
    };
}
dispatch!(f32, s256, s512);
dispatch!(f64, d256, d512);
