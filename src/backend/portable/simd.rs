use crate::{Complex32, Complex64, MatrixRef};
use wide::{f32x4, f64x2};

#[inline]
fn load_f32(x: &[f32]) -> f32x4 {
    f32x4::new([x[0], x[1], x[2], x[3]])
}

#[inline]
fn store_f32(value: f32x4, out: &mut [f32]) {
    let lanes = value.to_array();
    out[..4].copy_from_slice(&lanes);
}

#[inline]
fn load_f64(x: &[f64]) -> f64x2 {
    f64x2::new([x[0], x[1]])
}

#[inline]
fn store_f64(value: f64x2, out: &mut [f64]) {
    let lanes = value.to_array();
    out[..2].copy_from_slice(&lanes);
}

#[inline]
pub(crate) fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    let x_chunks = x.chunks_exact(16);
    let x_tail = x_chunks.remainder();
    let mut y_chunks = y.chunks_exact_mut(16);
    let alpha_value = alpha;
    let alpha = f32x4::splat(alpha);
    for (x, y) in x_chunks.zip(y_chunks.by_ref()) {
        let x0 = load_f32(&x[0..4]);
        let x1 = load_f32(&x[4..8]);
        let x2 = load_f32(&x[8..12]);
        let x3 = load_f32(&x[12..16]);
        let y0 = load_f32(&y[0..4]);
        let y1 = load_f32(&y[4..8]);
        let y2 = load_f32(&y[8..12]);
        let y3 = load_f32(&y[12..16]);
        store_f32(y0 + alpha * x0, &mut y[0..4]);
        store_f32(y1 + alpha * x1, &mut y[4..8]);
        store_f32(y2 + alpha * x2, &mut y[8..12]);
        store_f32(y3 + alpha * x3, &mut y[12..16]);
    }
    let (x_blocks, x_tail) = x_tail.as_chunks::<4>();
    let (y_blocks, y_tail) = y_chunks.into_remainder().as_chunks_mut::<4>();
    for (x, y) in x_blocks.iter().zip(y_blocks) {
        store_f32(load_f32(y) + alpha * load_f32(x), y);
    }
    for (xi, yi) in x_tail.iter().zip(y_tail) {
        *yi += alpha_value * *xi;
    }
}

#[inline]
pub(crate) fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64]) {
    let x_chunks = x.chunks_exact(8);
    let x_tail = x_chunks.remainder();
    let mut y_chunks = y.chunks_exact_mut(8);
    let alpha_value = alpha;
    let alpha = f64x2::splat(alpha);
    for (x, y) in x_chunks.zip(y_chunks.by_ref()) {
        let x0 = load_f64(&x[0..2]);
        let x1 = load_f64(&x[2..4]);
        let x2 = load_f64(&x[4..6]);
        let x3 = load_f64(&x[6..8]);
        let y0 = load_f64(&y[0..2]);
        let y1 = load_f64(&y[2..4]);
        let y2 = load_f64(&y[4..6]);
        let y3 = load_f64(&y[6..8]);
        store_f64(y0 + alpha * x0, &mut y[0..2]);
        store_f64(y1 + alpha * x1, &mut y[2..4]);
        store_f64(y2 + alpha * x2, &mut y[4..6]);
        store_f64(y3 + alpha * x3, &mut y[6..8]);
    }
    for (xi, yi) in x_tail.iter().zip(y_chunks.into_remainder()) {
        *yi += alpha_value * *xi;
    }
}

macro_rules! complex_axpy {
    ($name:ident, $scalar:ty, $vector:ident, $width:literal) => {
        #[inline]
        pub(crate) fn $name(alpha: $scalar, x: &[$scalar], y: &mut [$scalar]) {
            let (x_blocks, x_tail) = x.as_chunks::<8>();
            let (y_blocks, y_tail) = y.as_chunks_mut::<8>();
            let real = $vector::splat(alpha.re);
            // The adjacent lane supplies the cross term. Real lanes subtract
            // it and imaginary lanes add it.
            let cross = $vector::new(std::array::from_fn(|lane| {
                if lane % 2 == 0 {
                    -alpha.im
                } else {
                    alpha.im
                }
            }));
            for (x, y) in x_blocks.iter().zip(y_blocks) {
                let (xs, _) = x.as_chunks::<$width>();
                let (ys, _) = y.as_chunks_mut::<$width>();
                for (x, y) in xs.iter().zip(ys) {
                    let pack = |values: &[$scalar; $width]| {
                        std::array::from_fn(|lane| {
                            let value = values[lane / 2];
                            if lane % 2 == 0 {
                                value.re
                            } else {
                                value.im
                            }
                        })
                    };
                    let source = pack(x);
                    let swapped = std::array::from_fn(|lane| source[lane ^ 1]);
                    let product = real * $vector::new(source) + cross * $vector::new(swapped);
                    let result = ($vector::new(pack(y)) + product).to_array();
                    for (output, pair) in y.iter_mut().zip(result.as_chunks::<2>().0) {
                        *output = <$scalar>::new(pair[0], pair[1]);
                    }
                }
            }
            for (x, y) in x_tail.iter().zip(y_tail) {
                y.re += alpha.re * x.re - alpha.im * x.im;
                y.im += alpha.re * x.im + alpha.im * x.re;
            }
        }
    };
}

complex_axpy!(complex_axpy_f32, Complex32, f32x4, 2);
complex_axpy!(complex_axpy_f64, Complex64, f64x2, 1);

// Transposed, row-major GEMV is a series of scaled row updates. Keep
// each output tile in registers for four updates before writing it back.
pub(crate) fn gemv_transposed_f64(alpha: f64, a: MatrixRef<'_, f64>, x: &[f64], y: &mut [f64]) {
    let mut weights = x.chunks_exact(4);
    for (group, w) in weights.by_ref().enumerate() {
        let row = group * 4;
        let [r0, r1, r2, r3] = [a.row(row), a.row(row + 1), a.row(row + 2), a.row(row + 3)];
        let [w0, w1, w2, w3] = [alpha * w[0], alpha * w[1], alpha * w[2], alpha * w[3]];
        let [v0, v1, v2, v3] = [w0, w1, w2, w3].map(f64x2::splat);
        let mut tiles = y.chunks_exact_mut(8);
        for ((((out, r0), r1), r2), r3) in tiles
            .by_ref()
            .zip(r0.chunks_exact(8))
            .zip(r1.chunks_exact(8))
            .zip(r2.chunks_exact(8))
            .zip(r3.chunks_exact(8))
        {
            for j in [0, 2, 4, 6] {
                let mut acc = load_f64(&out[j..]);
                acc += load_f64(&r0[j..]) * v0;
                acc += load_f64(&r1[j..]) * v1;
                acc += load_f64(&r2[j..]) * v2;
                acc += load_f64(&r3[j..]) * v3;
                store_f64(acc, &mut out[j..]);
            }
        }
        let tail = tiles.into_remainder();
        let first = a.cols() - tail.len();
        for (j, out) in (first..).zip(tail) {
            *out += r0[j] * w0;
            *out += r1[j] * w1;
            *out += r2[j] * w2;
            *out += r3[j] * w3;
        }
    }
    let remainder = weights.remainder();
    let first = x.len() - remainder.len();
    for (i, &xi) in (first..).zip(remainder) {
        let ax = alpha * xi;
        for (yi, &aij) in y.iter_mut().zip(a.row(i)) {
            *yi += aij * ax;
        }
    }
}

// Transposed, row-major GEMV is a series of scaled row updates. Keep
// each output tile in registers for 8 updates before writing it back.
pub(crate) fn gemv_transposed_f64_wide(
    alpha: f64,
    a: MatrixRef<'_, f64>,
    x: &[f64],
    y: &mut [f64],
) {
    let mut weights = x.chunks_exact(8);
    for (group, w) in weights.by_ref().enumerate() {
        let row = group * 8;
        let [r0, r1, r2, r3, r4, r5, r6, r7] = [
            a.row(row + 0),
            a.row(row + 1),
            a.row(row + 2),
            a.row(row + 3),
            a.row(row + 4),
            a.row(row + 5),
            a.row(row + 6),
            a.row(row + 7),
        ];
        let [w0, w1, w2, w3, w4, w5, w6, w7] = [
            alpha * w[0],
            alpha * w[1],
            alpha * w[2],
            alpha * w[3],
            alpha * w[4],
            alpha * w[5],
            alpha * w[6],
            alpha * w[7],
        ];
        let [v0, v1, v2, v3, v4, v5, v6, v7] = [w0, w1, w2, w3, w4, w5, w6, w7].map(f64x2::splat);
        let mut tiles = y.chunks_exact_mut(8);
        for ((((((((out, r0), r1), r2), r3), r4), r5), r6), r7) in tiles
            .by_ref()
            .zip(r0.chunks_exact(8))
            .zip(r1.chunks_exact(8))
            .zip(r2.chunks_exact(8))
            .zip(r3.chunks_exact(8))
            .zip(r4.chunks_exact(8))
            .zip(r5.chunks_exact(8))
            .zip(r6.chunks_exact(8))
            .zip(r7.chunks_exact(8))
        {
            for j in [0, 2, 4, 6] {
                let mut acc = load_f64(&out[j..]);
                acc += load_f64(&r0[j..]) * v0;
                acc += load_f64(&r1[j..]) * v1;
                acc += load_f64(&r2[j..]) * v2;
                acc += load_f64(&r3[j..]) * v3;
                acc += load_f64(&r4[j..]) * v4;
                acc += load_f64(&r5[j..]) * v5;
                acc += load_f64(&r6[j..]) * v6;
                acc += load_f64(&r7[j..]) * v7;
                store_f64(acc, &mut out[j..]);
            }
        }
        let tail = tiles.into_remainder();
        let first = a.cols() - tail.len();
        for (j, out) in (first..).zip(tail) {
            *out += r0[j] * w0;
            *out += r1[j] * w1;
            *out += r2[j] * w2;
            *out += r3[j] * w3;
            *out += r4[j] * w4;
            *out += r5[j] * w5;
            *out += r6[j] * w6;
            *out += r7[j] * w7;
        }
    }
    let remainder = weights.remainder();
    let first = x.len() - remainder.len();
    for (i, &xi) in (first..).zip(remainder) {
        let ax = alpha * xi;
        for (yi, &aij) in y.iter_mut().zip(a.row(i)) {
            *yi += aij * ax;
        }
    }
}

#[inline]
pub(crate) fn scal_f32(alpha: f32, x: &mut [f32]) {
    let mut chunks = x.chunks_exact_mut(16);
    let alpha_value = alpha;
    let alpha = f32x4::splat(alpha);
    for chunk in chunks.by_ref() {
        for offset in [0, 4, 8, 12] {
            let xv = load_f32(&chunk[offset..offset + 4]);
            store_f32(alpha * xv, &mut chunk[offset..offset + 4]);
        }
    }
    for xi in chunks.into_remainder() {
        *xi *= alpha_value;
    }
}

#[inline]
pub(crate) fn scal_f64(alpha: f64, x: &mut [f64]) {
    let mut chunks = x.chunks_exact_mut(8);
    let alpha_value = alpha;
    let alpha = f64x2::splat(alpha);
    for chunk in chunks.by_ref() {
        for offset in [0, 2, 4, 6] {
            let xv = load_f64(&chunk[offset..offset + 2]);
            store_f64(alpha * xv, &mut chunk[offset..offset + 2]);
        }
    }
    for xi in chunks.into_remainder() {
        *xi *= alpha_value;
    }
}

#[inline]
pub(crate) fn dot_f32(x: &[f32], y: &[f32]) -> f32 {
    let (x_blocks, x_tail) = x.as_chunks::<16>();
    let (y_blocks, y_tail) = y.as_chunks::<16>();
    let mut sum0 = f32x4::splat(0.0);
    let mut sum1 = f32x4::splat(0.0);
    let mut sum2 = f32x4::splat(0.0);
    let mut sum3 = f32x4::splat(0.0);
    for (x, y) in x_blocks.iter().zip(y_blocks) {
        sum0 += load_f32(&x[..4]) * load_f32(&y[..4]);
        sum1 += load_f32(&x[4..8]) * load_f32(&y[4..8]);
        sum2 += load_f32(&x[8..12]) * load_f32(&y[8..12]);
        sum3 += load_f32(&x[12..]) * load_f32(&y[12..]);
    }
    let lanes = (sum0 + sum1 + sum2 + sum3).to_array();
    let mut result = ((lanes[0] + lanes[1]) + lanes[2]) + lanes[3];
    for (xi, yi) in x_tail.iter().zip(y_tail) {
        result += *xi * *yi;
    }
    result
}

#[inline]
pub(crate) fn dot_f64(x: &[f64], y: &[f64]) -> f64 {
    let (x_blocks, x_tail) = x.as_chunks::<8>();
    let (y_blocks, y_tail) = y.as_chunks::<8>();
    let mut sum0 = f64x2::splat(0.0);
    let mut sum1 = f64x2::splat(0.0);
    let mut sum2 = f64x2::splat(0.0);
    let mut sum3 = f64x2::splat(0.0);
    for (x, y) in x_blocks.iter().zip(y_blocks) {
        sum0 += load_f64(&x[..2]) * load_f64(&y[..2]);
        sum1 += load_f64(&x[2..4]) * load_f64(&y[2..4]);
        sum2 += load_f64(&x[4..6]) * load_f64(&y[4..6]);
        sum3 += load_f64(&x[6..]) * load_f64(&y[6..]);
    }
    let lanes = (sum0 + sum1 + sum2 + sum3).to_array();
    let mut result = lanes[0] + lanes[1];
    for (xi, yi) in x_tail.iter().zip(y_tail) {
        result += *xi * *yi;
    }
    result
}

macro_rules! real_asum {
    ($name:ident, $real:ty, $vec:ident, $width:literal, $load:ident) => {
        #[inline]
        pub(crate) fn $name(x: &[$real]) -> $real {
            // For short FP32 inputs the extra accumulators and horizontal
            // reduction cost more than the wider loop saves.
            if $width == 4 && x.len() <= 32 {
                let chunks = x.chunks_exact(4 * $width);
                let tail = chunks.remainder();
                let mut sums = [$vec::ZERO; 4];
                for chunk in chunks {
                    for (sum, values) in sums.iter_mut().zip(chunk.chunks_exact($width)) {
                        *sum += $load(values).abs();
                    }
                }
                let mut result = (sums[0] + sums[1] + sums[2] + sums[3]).reduce_add();
                for value in tail {
                    result += value.abs();
                }
                return result;
            }
            let chunks = x.chunks_exact(8 * $width);
            let mut tail = chunks.remainder();
            // Eight independent additions hide reduction latency on
            // cache-resident vectors. Keep the final reduction balanced.
            let mut sums = [$vec::ZERO; 8];
            for chunk in chunks {
                for (sum, values) in sums.iter_mut().zip(chunk.chunks_exact($width)) {
                    *sum += $load(values).abs();
                }
            }
            if tail.len() >= 4 * $width {
                let (group, remaining) = tail.split_at(4 * $width);
                for (sum, values) in sums.iter_mut().zip(group.chunks_exact($width)) {
                    *sum += $load(values).abs();
                }
                tail = remaining;
            }
            let lo = (sums[0] + sums[1]) + (sums[2] + sums[3]);
            let hi = (sums[4] + sums[5]) + (sums[6] + sums[7]);
            let mut result = (lo + hi).reduce_add();
            for value in tail {
                result += value.abs();
            }
            result
        }
    };
}
real_asum!(asum_f32, f32, f32x4, 4, load_f32);
real_asum!(asum_f64, f64, f64x2, 2, load_f64);

// NEON fast_max propagates NaNs, so we can detect them after the tree and
// rescan only the affected block. Other backends may drop NaNs arbitrarily,
// so clear unordered lanes up front on those targets.
#[inline]
fn max_numbers_f32(v: f32x4) -> f32x4 {
    if cfg!(all(target_arch = "aarch64", target_feature = "neon")) {
        v
    } else {
        v.is_nan().blend(f32x4::ZERO, v)
    }
}

#[inline]
fn max_numbers_f64(v: f64x2) -> f64x2 {
    if cfg!(all(target_arch = "aarch64", target_feature = "neon")) {
        v
    } else {
        v.is_nan().blend(f64x2::ZERO, v)
    }
}

macro_rules! iamax_blocks {
    ($name:ident, $strided:ident, $elem:ty, $real:ty, $width:literal, $load:ident, $clean:ident, $magnitude:expr) => {
        #[inline]
        pub(crate) fn $name<const STEP: usize>(x: &[$elem]) -> Option<usize> {
            let magnitude = $magnitude;
            let mut best = magnitude(x.first()?);
            if best.is_nan() {
                return Some(0);
            }
            const LANES: usize = $width;
            let group = LANES * STEP * 8;
            let span = if STEP == 1 { 2 * group } else { group };
            let block_len = span / STEP;
            let chunks = x.chunks_exact(span);
            let mut tail = chunks.remainder();
            let mut tail_start = (x.len() - tail.len()) / STEP;
            let mut winner = None;
            let mut consider = |start, chunk: &[$elem]| {
                let reduce = |x: &[$elem]| {
                    let a = $clean($load::<STEP>(x));
                    let b = $clean($load::<STEP>(&x[LANES * STEP..]));
                    let c = $clean($load::<STEP>(&x[2 * LANES * STEP..]));
                    let d = $clean($load::<STEP>(&x[3 * LANES * STEP..]));
                    let e = $clean($load::<STEP>(&x[4 * LANES * STEP..]));
                    let f = $clean($load::<STEP>(&x[5 * LANES * STEP..]));
                    let g = $clean($load::<STEP>(&x[6 * LANES * STEP..]));
                    let h = $clean($load::<STEP>(&x[7 * LANES * STEP..]));
                    a.fast_max(b)
                        .fast_max(c.fast_max(d))
                        .fast_max(e.fast_max(f).fast_max(g.fast_max(h)))
                };
                let first = reduce(chunk);
                let lanes = if STEP == 1 {
                    first.fast_max(reduce(&chunk[group..]))
                } else {
                    first
                };
                // Magnitudes are nonnegative, so the largest bit pattern
                // identifies the maximum and detects NaNs in one reduction.
                let bits = lanes.to_array().map(<$real>::to_bits);
                let bits = bits.into_iter().max().unwrap();
                let top = if bits > <$real>::INFINITY.to_bits() {
                    chunk
                        .iter()
                        .step_by(STEP)
                        .map(magnitude)
                        .fold(0.0 as $real, <$real>::max)
                } else {
                    <$real>::from_bits(bits)
                };
                if top > best {
                    best = top;
                    winner = Some(start);
                }
            };
            for (block, chunk) in chunks.enumerate() {
                consider(block * block_len, chunk);
            }
            // The last selected element may sit at the end of the slice,
            // with no space left for the padding of its final lane.
            if STEP > 1 && tail.len().div_ceil(STEP) == block_len {
                consider(tail_start, tail);
                tail_start += block_len;
                tail = &[];
            }
            for (i, v) in tail.iter().step_by(STEP).enumerate() {
                let value = magnitude(v);
                if value > best {
                    best = value;
                    winner = Some(tail_start + i);
                }
            }
            match winner {
                Some(start) if STEP == 1 && start < tail_start => x[start..start + block_len]
                    .iter()
                    .position(|v| magnitude(v) == best)
                    .map(|i| start + i),
                Some(start) if start < tail_start => x[start * STEP..]
                    .iter()
                    .step_by(STEP)
                    .take(block_len)
                    .position(|v| magnitude(v) == best)
                    .map(|i| start + i),
                Some(index) => Some(index),
                None => Some(0),
            }
        }

        #[inline]
        pub(crate) fn $strided(x: &crate::Strided<'_, $elem>) -> Option<usize> {
            let (data, step) = x.storage();
            match step {
                1 => $name::<1>(data),
                2 => $name::<2>(data),
                4 => $name::<4>(data),
                _ => {
                    let magnitude = $magnitude;
                    let mut iter = x.iter().enumerate();
                    let (mut best_index, first) = iter.next()?;
                    let mut best = magnitude(first);
                    for (index, value) in iter {
                        let value = magnitude(value);
                        if value > best {
                            best = value;
                            best_index = index;
                        }
                    }
                    Some(best_index)
                }
            }
        }
    };
}

#[inline]
fn abs_f32<const STEP: usize>(x: &[f32]) -> f32x4 {
    f32x4::new([x[0], x[STEP], x[2 * STEP], x[3 * STEP]]).abs()
}
#[inline]
fn abs_f64<const STEP: usize>(x: &[f64]) -> f64x2 {
    f64x2::new([x[0], x[STEP]]).abs()
}

#[inline]
fn components_f32(x: &[Complex32]) -> (f32x4, f32x4) {
    (
        f32x4::new([x[0].re, x[1].re, x[2].re, x[3].re]),
        f32x4::new([x[0].im, x[1].im, x[2].im, x[3].im]),
    )
}
#[inline]
fn components_f64(x: &[Complex64]) -> (f64x2, f64x2) {
    (
        f64x2::new([x[0].re, x[1].re]),
        f64x2::new([x[0].im, x[1].im]),
    )
}
#[inline]
fn complex_abs_f32<const STEP: usize>(x: &[Complex32]) -> f32x4 {
    if STEP == 1 {
        return f32x4::new([
            x[0].re.abs() + x[0].im.abs(),
            x[1].re.abs() + x[1].im.abs(),
            x[2].re.abs() + x[2].im.abs(),
            x[3].re.abs() + x[3].im.abs(),
        ]);
    }
    let x = [x[0], x[STEP], x[2 * STEP], x[3 * STEP]];
    let re = f32x4::new(x.map(|v| v.re));
    let im = f32x4::new(x.map(|v| v.im));
    re.abs() + im.abs()
}

#[inline]
fn complex_abs_f64<const STEP: usize>(x: &[Complex64]) -> f64x2 {
    if STEP == 1 {
        return f64x2::new([x[0].re.abs() + x[0].im.abs(), x[1].re.abs() + x[1].im.abs()]);
    }
    let re = f64x2::new([x[0].re, x[STEP].re]);
    let im = f64x2::new([x[0].im, x[STEP].im]);
    re.abs() + im.abs()
}

iamax_blocks!(
    iamax_f32,
    strided_iamax_f32,
    f32,
    f32,
    4,
    abs_f32,
    max_numbers_f32,
    |v: &f32| v.abs()
);
iamax_blocks!(
    iamax_f64,
    strided_iamax_f64,
    f64,
    f64,
    2,
    abs_f64,
    max_numbers_f64,
    |v: &f64| v.abs()
);
iamax_blocks!(
    complex_iamax_f32,
    strided_complex_iamax_f32,
    Complex32,
    f32,
    4,
    complex_abs_f32,
    max_numbers_f32,
    |v: &Complex32| v.re.abs() + v.im.abs()
);
iamax_blocks!(
    complex_iamax_f64,
    strided_complex_iamax_f64,
    Complex64,
    f64,
    2,
    complex_abs_f64,
    max_numbers_f64,
    |v: &Complex64| v.re.abs() + v.im.abs()
);

#[inline]
fn interleaved_f32(x: &[Complex32]) -> f32x4 {
    f32x4::new([x[0].re, x[0].im, x[1].re, x[1].im])
}

#[inline]
fn interleaved_f64(x: &[Complex64]) -> f64x2 {
    f64x2::new([x[0].re, x[0].im])
}

#[inline]
pub(crate) fn complex_sum_squares<T>(x: &[T], pair: impl Fn(&T) -> [f64; 2]) -> f64 {
    let (blocks, tail) = x.as_chunks::<4>();
    let sum = complex_square_blocks(blocks.iter().map(|block| block.each_ref().map(&pair)));
    tail.iter().fold(sum, |sum, value| {
        let [re, im] = pair(value);
        sum + (re * re + im * im)
    })
}

#[inline]
pub(crate) fn strided_complex_sum_squares<T>(
    mut values: impl ExactSizeIterator<Item = T>,
    pair: impl Fn(T) -> [f64; 2],
) -> f64 {
    let blocks =
        (0..values.len() / 4).map(|_| std::array::from_fn(|_| pair(values.next().unwrap())));
    let sum = complex_square_blocks(blocks);
    values.fold(sum, |sum, value| {
        let [re, im] = pair(value);
        sum + (re * re + im * im)
    })
}

#[inline]
fn complex_square_blocks(blocks: impl Iterator<Item = [[f64; 2]; 4]>) -> f64 {
    let mut sums = [f64x2::ZERO; 4];
    for block in blocks {
        for (sum, value) in sums.iter_mut().zip(block) {
            let z = f64x2::new(value);
            *sum += z * z;
        }
    }
    let [a, b, c, d] = sums;
    ((a + b) + (c + d)).reduce_add()
}

macro_rules! complex_reductions {
    ($asum:ident, $dot:ident, $complex:ty, $real:ty, $vec:ident, $width:literal, $accumulators:literal, $load:ident, $interleaved:ident, $pairs:literal) => {
        #[inline]
        pub(crate) fn $asum(x: &[$complex]) -> $real {
            let mut sums = [$vec::ZERO; 8];
            let chunks = x.chunks_exact($pairs * 8);
            let tail = chunks.remainder();
            for block in chunks {
                for (sum, values) in sums.iter_mut().zip(block.chunks_exact($pairs)) {
                    *sum += $interleaved(values).abs();
                }
            }
            let lo = (sums[0] + sums[1]) + (sums[2] + sums[3]);
            let hi = (sums[4] + sums[5]) + (sums[6] + sums[7]);
            let mut sum = (lo + hi).reduce_add();
            for v in tail {
                sum += v.re.abs() + v.im.abs();
            }
            sum
        }

        #[inline]
        pub(crate) fn $dot(x: &[$complex], y: &[$complex], conjugate: bool) -> $complex {
            let mut real = [$vec::ZERO; $accumulators];
            let mut imag = [$vec::ZERO; $accumulators];
            const BLOCK: usize = $width * $accumulators;
            let end = x.len() / BLOCK * BLOCK;
            for (xb, yb) in x.chunks_exact(BLOCK).zip(y.chunks_exact(BLOCK)) {
                for (j, (x, y)) in xb
                    .chunks_exact($width)
                    .zip(yb.chunks_exact($width))
                    .enumerate()
                {
                    let (xr, xi) = $load(x);
                    let (yr, yi) = $load(y);
                    if conjugate {
                        real[j] += xr * yr + xi * yi;
                        imag[j] += xr * yi - xi * yr;
                    } else {
                        real[j] += xr * yr - xi * yi;
                        imag[j] += xr * yi + xi * yr;
                    }
                }
            }
            let mut rvec = real[0];
            let mut ivec = imag[0];
            for (&rv, &iv) in real[1..].iter().zip(&imag[1..]) {
                rvec = rvec + rv;
                ivec = ivec + iv;
            }
            let mut r = rvec.reduce_add();
            let mut i = ivec.reduce_add();
            for (x, y) in x[end..].iter().zip(&y[end..]) {
                if conjugate {
                    r += x.re * y.re + x.im * y.im;
                    i += x.re * y.im - x.im * y.re;
                } else {
                    r += x.re * y.re - x.im * y.im;
                    i += x.re * y.im + x.im * y.re;
                }
            }
            <$complex>::new(r, i)
        }
    };
}
complex_reductions!(
    complex_asum_f32,
    complex_dot_f32_deinterleaved,
    Complex32,
    f32,
    f32x4,
    4,
    4,
    components_f32,
    interleaved_f32,
    2
);
complex_reductions!(
    complex_asum_f64,
    complex_dot_f64,
    Complex64,
    f64,
    f64x2,
    2,
    4,
    components_f64,
    interleaved_f64,
    1
);

#[inline]
pub(crate) fn complex_vector_dot_f64(
    x: &[Complex64],
    y: &[Complex64],
    conjugate: bool,
) -> Complex64 {
    if x.len() < 64 {
        complex_dot_f64(x, y, conjugate)
    } else {
        complex_dot_f64_interleaved(x, y, conjugate)
    }
}

#[inline(never)]
fn complex_dot_f64_interleaved(x: &[Complex64], y: &[Complex64], conjugate: bool) -> Complex64 {
    let mut straight = [f64x2::ZERO; 8];
    let mut crossed = [f64x2::ZERO; 8];
    let (x_blocks, x_tail) = x.as_chunks::<8>();
    let (y_blocks, y_tail) = y.as_chunks::<8>();
    for (x, y) in x_blocks.iter().zip(y_blocks) {
        for j in 0..8 {
            let a = f64x2::new([x[j].re, x[j].im]);
            straight[j] += a * f64x2::new([y[j].re, y[j].im]);
            crossed[j] += a * f64x2::new([y[j].im, y[j].re]);
        }
    }
    let sum = |v: [f64x2; 8]| {
        let [a, b, c, d, e, f, g, h] = v;
        (((a + b) + (c + d)) + ((e + f) + (g + h))).to_array()
    };
    let [sr, si] = sum(straight);
    let [cr, ci] = sum(crossed);
    let (mut r, mut i) = if conjugate {
        (sr + si, cr - ci)
    } else {
        (sr - si, cr + ci)
    };
    // With opposite large terms, combine products per complex value before
    // accumulation to avoid premature overflow or cancellation.
    if !r.is_finite()
        || !i.is_finite()
        || r.abs() < 0.0001 * sr.abs().max(si.abs())
        || i.abs() < 0.0001 * cr.abs().max(ci.abs())
    {
        return complex_dot_f64(x, y, conjugate);
    }
    for (x, y) in x_tail.iter().zip(y_tail) {
        if conjugate {
            r += x.re * y.re + x.im * y.im;
            i += x.re * y.im - x.im * y.re;
        } else {
            r += x.re * y.re - x.im * y.im;
            i += x.re * y.im + x.im * y.re;
        }
    }
    Complex64::new(r, i)
}

#[inline]
pub(crate) fn mixed_dot(initial: f64, x: &[f32], y: &[f32]) -> f64 {
    let mut sums = [f64x2::ZERO; 4];
    let end = x.len() / 8 * 8;
    for (xb, yb) in x.chunks_exact(8).zip(y.chunks_exact(8)) {
        for (sum, (x, y)) in sums
            .iter_mut()
            .zip(xb.chunks_exact(2).zip(yb.chunks_exact(2)))
        {
            *sum += f64x2::new([f64::from(x[0]), f64::from(x[1])])
                * f64x2::new([f64::from(y[0]), f64::from(y[1])]);
        }
    }
    let mut sum = initial + ((sums[0] + sums[1]) + (sums[2] + sums[3])).reduce_add();
    for (&x, &y) in x[end..].iter().zip(&y[end..]) {
        sum += f64::from(x) * f64::from(y);
    }
    sum
}

// Each x vector is shared across four rows. Zip prechecked row chunks
// so the optimized loop need not revalidate a matrix index for each load.
macro_rules! four_row_dot {
    ($name:ident, $t:ty, $v:ident, $lanes:literal, $width:literal) => {
        #[inline]
        pub(crate) fn $name(rows: [&[$t]; 4], x: &[$t]) -> [$t; 4] {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            if x.len() >= 64 {
                // Explicit fused operations let LLVM vectorize the independent lanes.
                // Four accumulators per row keep the fused pipes occupied while
                // four rows share each loaded group of x coefficients.
                const TILE: usize = 2 * $width;
                let [a, b, c, d] = rows;
                let mut sums = [[0.0 as $t; TILE]; 4];
                for ((((x, a), b), c), d) in x
                    .as_chunks::<TILE>()
                    .0
                    .iter()
                    .zip(a.as_chunks::<TILE>().0)
                    .zip(b.as_chunks::<TILE>().0)
                    .zip(c.as_chunks::<TILE>().0)
                    .zip(d.as_chunks::<TILE>().0)
                {
                    for lane in 0..TILE {
                        sums[0][lane] = a[lane].mul_add(x[lane], sums[0][lane]);
                        sums[1][lane] = b[lane].mul_add(x[lane], sums[1][lane]);
                        sums[2][lane] = c[lane].mul_add(x[lane], sums[2][lane]);
                        sums[3][lane] = d[lane].mul_add(x[lane], sums[3][lane]);
                    }
                }
                let end = x.len() / TILE * TILE;
                return std::array::from_fn(|r| {
                    let [a, b, c, d] = sums[r].as_chunks::<$lanes>().0 else {
                        unreachable!()
                    };
                    let sum = ($v::new(*a) + $v::new(*b)) + ($v::new(*c) + $v::new(*d));
                    rows[r][end..]
                        .iter()
                        .zip(&x[end..])
                        .fold(sum.reduce_add(), |sum, (&a, &b)| sum + a * b)
                });
            }
            let mut lo = [$v::ZERO; 4];
            let mut hi = [$v::ZERO; 4];
            let [a, b, c, d] = rows;
            let parts = |chunk: &[$t; $width]| {
                let (lo, hi) = chunk.split_at($lanes);
                (
                    $v::new(lo.try_into().unwrap()),
                    $v::new(hi.try_into().unwrap()),
                )
            };
            for ((((x, a), b), c), d) in x
                .as_chunks::<$width>()
                .0
                .iter()
                .zip(a.as_chunks::<$width>().0)
                .zip(b.as_chunks::<$width>().0)
                .zip(c.as_chunks::<$width>().0)
                .zip(d.as_chunks::<$width>().0)
            {
                let (xl, xh) = parts(x);
                for (r, row) in [a, b, c, d].into_iter().enumerate() {
                    let (rl, rh) = parts(row);
                    lo[r] += rl * xl;
                    hi[r] += rh * xh;
                }
            }
            let end = x.len() / $width * $width;
            std::array::from_fn(|r| {
                rows[r][end..]
                    .iter()
                    .zip(&x[end..])
                    .fold((lo[r] + hi[r]).reduce_add(), |sum, (&a, &b)| sum + a * b)
            })
        }
    };
}
four_row_dot!(four_row_dot_f32, f32, f32x4, 4, 8);
four_row_dot!(four_row_dot_f64, f64, f64x2, 2, 4);

// Fused dot and output updates across an off-diagonal SYMV tile.
macro_rules! symv_off_diagonal {
    ($name:ident, $t:ty, $v:ident, $lanes:literal) => {
        #[inline]
        pub(crate) fn $name(rows: [&[$t]; 4], weights: [$t; 4], x: &[$t], y: &mut [$t]) -> [$t; 4] {
            let [r0, r1, r2, r3] = rows;
            let mut sum = [$v::ZERO; 4];
            let w = weights.map($v::splat);
            let mut tiles = y.as_chunks_mut::<$lanes>().0.iter_mut();
            for (((((out, x), a), b), c), d) in tiles
                .by_ref()
                .zip(x.as_chunks::<$lanes>().0)
                .zip(r0.as_chunks::<$lanes>().0)
                .zip(r1.as_chunks::<$lanes>().0)
                .zip(r2.as_chunks::<$lanes>().0)
                .zip(r3.as_chunks::<$lanes>().0)
            {
                let x = $v::new(*x);
                let mut acc = $v::new(*out);
                for (r, row) in [a, b, c, d].into_iter().enumerate() {
                    let a = $v::new(*row);
                    sum[r] += a * x;
                    acc += w[r] * a;
                }
                *out = acc.to_array();
            }
            let mut sum = sum.map($v::reduce_add);
            let end = x.len() / $lanes * $lanes;
            for (j, out) in (end..).zip(&mut y[end..]) {
                for r in 0..4 {
                    let a = rows[r][j];
                    sum[r] += a * x[j];
                    *out += weights[r] * a;
                }
            }
            sum
        }
    };
}
symv_off_diagonal!(symv_off_diagonal_f32, f32, f32x4, 4);
symv_off_diagonal!(symv_off_diagonal_f64, f64, f64x2, 2);

#[inline]
pub(crate) fn complex_dot_f32(x: &[Complex32], y: &[Complex32], conjugate: bool) -> Complex32 {
    let mut straight = [f32x4::ZERO; 4];
    let mut crossed = [f32x4::ZERO; 4];
    let end = x.len() / 8 * 8;
    for (a, b) in x[..end].chunks_exact(8).zip(y[..end].chunks_exact(8)) {
        for j in 0..4 {
            let (x0, x1) = (a[2 * j], a[2 * j + 1]);
            let (y0, y1) = (b[2 * j], b[2 * j + 1]);
            let xl = f32x4::new([x0.re, x0.im, x1.re, x1.im]);
            straight[j] += xl * f32x4::new([y0.re, y0.im, y1.re, y1.im]);
            crossed[j] += xl * f32x4::new([y0.im, y0.re, y1.im, y1.re]);
        }
    }
    let s = ((straight[0] + straight[1]) + (straight[2] + straight[3])).to_array();
    let c = ((crossed[0] + crossed[1]) + (crossed[2] + crossed[3])).to_array();
    let (mut r, mut i) = if conjugate {
        ((s[0] + s[1]) + (s[2] + s[3]), (c[0] - c[1]) + (c[2] - c[3]))
    } else {
        ((s[0] - s[1]) + (s[2] - s[3]), (c[0] + c[1]) + (c[2] + c[3]))
    };
    // Separate component streams can lose a small residual to cancellation
    // or overflow before opposite terms meet. Keep the per-term kernel for
    // these cases instead of returning the poorly conditioned SIMD sum.
    let max_abs = |lanes: [f32; 4]| lanes.into_iter().map(f32::abs).fold(0.0, f32::max);
    if !r.is_finite()
        || !i.is_finite()
        || r.abs() < 0.0001 * max_abs(s)
        || i.abs() < 0.0001 * max_abs(c)
    {
        return complex_dot_f32_deinterleaved(x, y, conjugate);
    }
    for (x, y) in x[end..].iter().zip(&y[end..]) {
        if conjugate {
            r += x.re * y.re + x.im * y.im;
            i += x.re * y.im - x.im * y.re;
        } else {
            r += x.re * y.re - x.im * y.im;
            i += x.re * y.im + x.im * y.re;
        }
    }
    Complex32::new(r, i)
}
