//! Contiguous complex plane rotations used by the Schur iteration.

use super::Cpu;
use std::arch::x86_64::*;

/// Apply (x, y) ← (c x − conj(s) y, c y + s x) to interleaved complex rows.
pub fn rotate(cpu: Cpu, c: f64, s: [f64; 2], x: &mut [f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len());
    assert_eq!(x.len() % 2, 0);
    // SAFETY: the detection token guarantees the selected target features.
    unsafe {
        if cpu.wide {
            wide(c, s, x, y);
        } else {
            narrow(c, s, x, y);
        }
    }
}

macro_rules! kernel {
    ($name:ident, $feature:literal, $lanes:literal, $load:ident, $store:ident,
     $splat:ident, $permute:ident, $mask:literal, $mul:ident, $add:ident, $sub:ident) => {
        #[target_feature(enable = $feature)]
        unsafe fn $name(c: f64, [re, im]: [f64; 2], x: &mut [f64], y: &mut [f64]) {
            let cosine = $splat(c);
            let sine = $splat(re);
            let signs: [f64; $lanes] = std::array::from_fn(|i| if i % 2 == 0 { -im } else { im });
            // SAFETY: signs holds one complete vector.
            let cross = unsafe { $load(signs.as_ptr()) };
            let (xb, xt) = x.as_chunks_mut::<$lanes>();
            let (yb, yt) = y.as_chunks_mut::<$lanes>();
            for (a, b) in xb.iter_mut().zip(yb) {
                // SAFETY: the two disjoint chunks each hold one full vector.
                // Match the portable rotation's evaluation order without FMA.
                unsafe {
                    let u = $load(a.as_ptr());
                    let v = $load(b.as_ptr());
                    let sy = $sub($mul(sine, v), $mul(cross, $permute::<$mask>(v)));
                    let sx = $add($mul(sine, u), $mul(cross, $permute::<$mask>(u)));
                    $store(a.as_mut_ptr(), $sub($mul(cosine, u), sy));
                    $store(b.as_mut_ptr(), $add($mul(cosine, v), sx));
                }
            }
            for (a, b) in xt
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(yt.as_chunks_mut::<2>().0)
            {
                let ([xr, xi], [yr, yi]) = (*a, *b);
                *a = [c * xr - (re * yr + im * yi), c * xi - (re * yi - im * yr)];
                *b = [c * yr + (re * xr - im * xi), c * yi + (re * xi + im * xr)];
            }
        }
    };
}

kernel!(
    wide,
    "avx512f",
    8,
    _mm512_loadu_pd,
    _mm512_storeu_pd,
    _mm512_set1_pd,
    _mm512_permute_pd,
    85,
    _mm512_mul_pd,
    _mm512_add_pd,
    _mm512_sub_pd
);
kernel!(
    narrow,
    "avx2",
    4,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_set1_pd,
    _mm256_permute_pd,
    5,
    _mm256_mul_pd,
    _mm256_add_pd,
    _mm256_sub_pd
);
