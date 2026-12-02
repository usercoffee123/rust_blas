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
    let vector_len = x.len() / 16 * 16;
    let alpha_value = alpha;
    let alpha = f32x4::splat(alpha);
    for i in (0..vector_len).step_by(16) {
        let x0 = load_f32(&x[i..i + 4]);
        let x1 = load_f32(&x[i + 4..i + 8]);
        let x2 = load_f32(&x[i + 8..i + 12]);
        let x3 = load_f32(&x[i + 12..i + 16]);
        let y0 = load_f32(&y[i..i + 4]);
        let y1 = load_f32(&y[i + 4..i + 8]);
        let y2 = load_f32(&y[i + 8..i + 12]);
        let y3 = load_f32(&y[i + 12..i + 16]);
        store_f32(y0 + alpha * x0, &mut y[i..i + 4]);
        store_f32(y1 + alpha * x1, &mut y[i + 4..i + 8]);
        store_f32(y2 + alpha * x2, &mut y[i + 8..i + 12]);
        store_f32(y3 + alpha * x3, &mut y[i + 12..i + 16]);
    }
    for (xi, yi) in x[vector_len..].iter().zip(&mut y[vector_len..]) {
        *yi += alpha_value * *xi;
    }
}

#[inline]
pub(crate) fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64]) {
    let vector_len = x.len() / 8 * 8;
    let alpha_value = alpha;
    let alpha = f64x2::splat(alpha);
    for i in (0..vector_len).step_by(8) {
        let x0 = load_f64(&x[i..i + 2]);
        let x1 = load_f64(&x[i + 2..i + 4]);
        let x2 = load_f64(&x[i + 4..i + 6]);
        let x3 = load_f64(&x[i + 6..i + 8]);
        let y0 = load_f64(&y[i..i + 2]);
        let y1 = load_f64(&y[i + 2..i + 4]);
        let y2 = load_f64(&y[i + 4..i + 6]);
        let y3 = load_f64(&y[i + 6..i + 8]);
        store_f64(y0 + alpha * x0, &mut y[i..i + 2]);
        store_f64(y1 + alpha * x1, &mut y[i + 2..i + 4]);
        store_f64(y2 + alpha * x2, &mut y[i + 4..i + 6]);
        store_f64(y3 + alpha * x3, &mut y[i + 6..i + 8]);
    }
    for (xi, yi) in x[vector_len..].iter().zip(&mut y[vector_len..]) {
        *yi += alpha_value * *xi;
    }
}

#[inline]
pub(crate) fn scal_f32(alpha: f32, x: &mut [f32]) {
    let vector_len = x.len() / 16 * 16;
    let alpha_value = alpha;
    let alpha = f32x4::splat(alpha);
    for i in (0..vector_len).step_by(16) {
        for offset in [0, 4, 8, 12] {
            let xv = load_f32(&x[i + offset..i + offset + 4]);
            store_f32(alpha * xv, &mut x[i + offset..i + offset + 4]);
        }
    }
    for xi in &mut x[vector_len..] {
        *xi *= alpha_value;
    }
}

#[inline]
pub(crate) fn scal_f64(alpha: f64, x: &mut [f64]) {
    let vector_len = x.len() / 8 * 8;
    let alpha_value = alpha;
    let alpha = f64x2::splat(alpha);
    for i in (0..vector_len).step_by(8) {
        for offset in [0, 2, 4, 6] {
            let xv = load_f64(&x[i + offset..i + offset + 2]);
            store_f64(alpha * xv, &mut x[i + offset..i + offset + 2]);
        }
    }
    for xi in &mut x[vector_len..] {
        *xi *= alpha_value;
    }
}

#[inline]
pub(crate) fn dot_f32(x: &[f32], y: &[f32]) -> f32 {
    let vector_len = x.len() / 16 * 16;
    let mut sum0 = f32x4::splat(0.0);
    let mut sum1 = f32x4::splat(0.0);
    let mut sum2 = f32x4::splat(0.0);
    let mut sum3 = f32x4::splat(0.0);
    for i in (0..vector_len).step_by(16) {
        sum0 += load_f32(&x[i..i + 4]) * load_f32(&y[i..i + 4]);
        sum1 += load_f32(&x[i + 4..i + 8]) * load_f32(&y[i + 4..i + 8]);
        sum2 += load_f32(&x[i + 8..i + 12]) * load_f32(&y[i + 8..i + 12]);
        sum3 += load_f32(&x[i + 12..i + 16]) * load_f32(&y[i + 12..i + 16]);
    }
    let lanes = (sum0 + sum1 + sum2 + sum3).to_array();
    let mut result = ((lanes[0] + lanes[1]) + lanes[2]) + lanes[3];
    for (xi, yi) in x[vector_len..].iter().zip(&y[vector_len..]) {
        result += *xi * *yi;
    }
    result
}

#[inline]
pub(crate) fn dot_f64(x: &[f64], y: &[f64]) -> f64 {
    let vector_len = x.len() / 8 * 8;
    let mut sum0 = f64x2::splat(0.0);
    let mut sum1 = f64x2::splat(0.0);
    let mut sum2 = f64x2::splat(0.0);
    let mut sum3 = f64x2::splat(0.0);
    for i in (0..vector_len).step_by(8) {
        sum0 += load_f64(&x[i..i + 2]) * load_f64(&y[i..i + 2]);
        sum1 += load_f64(&x[i + 2..i + 4]) * load_f64(&y[i + 2..i + 4]);
        sum2 += load_f64(&x[i + 4..i + 6]) * load_f64(&y[i + 4..i + 6]);
        sum3 += load_f64(&x[i + 6..i + 8]) * load_f64(&y[i + 6..i + 8]);
    }
    let lanes = (sum0 + sum1 + sum2 + sum3).to_array();
    let mut result = lanes[0] + lanes[1];
    for (xi, yi) in x[vector_len..].iter().zip(&y[vector_len..]) {
        result += *xi * *yi;
    }
    result
}

#[inline]
pub(crate) fn asum_f32(x: &[f32]) -> f32 {
    let vector_len = x.len() / 16 * 16;
    let mut sum0 = f32x4::splat(0.0);
    let mut sum1 = f32x4::splat(0.0);
    let mut sum2 = f32x4::splat(0.0);
    let mut sum3 = f32x4::splat(0.0);
    for i in (0..vector_len).step_by(16) {
        sum0 += load_f32(&x[i..i + 4]).abs();
        sum1 += load_f32(&x[i + 4..i + 8]).abs();
        sum2 += load_f32(&x[i + 8..i + 12]).abs();
        sum3 += load_f32(&x[i + 12..i + 16]).abs();
    }
    let lanes = (sum0 + sum1 + sum2 + sum3).to_array();
    let mut result = ((lanes[0] + lanes[1]) + lanes[2]) + lanes[3];
    for value in &x[vector_len..] {
        result += value.abs();
    }
    result
}

#[inline]
pub(crate) fn asum_f64(x: &[f64]) -> f64 {
    let vector_len = x.len() / 8 * 8;
    let mut sum0 = f64x2::splat(0.0);
    let mut sum1 = f64x2::splat(0.0);
    let mut sum2 = f64x2::splat(0.0);
    let mut sum3 = f64x2::splat(0.0);
    for i in (0..vector_len).step_by(8) {
        sum0 += load_f64(&x[i..i + 2]).abs();
        sum1 += load_f64(&x[i + 2..i + 4]).abs();
        sum2 += load_f64(&x[i + 4..i + 6]).abs();
        sum3 += load_f64(&x[i + 6..i + 8]).abs();
    }
    let lanes = (sum0 + sum1 + sum2 + sum3).to_array();
    let mut result = lanes[0] + lanes[1];
    for value in &x[vector_len..] {
        result += value.abs();
    }
    result
}
