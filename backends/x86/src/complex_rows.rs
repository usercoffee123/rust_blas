//! Four-row kernels for interleaved complex matrix-vector products.

use super::Cpu;
use std::arch::x86_64::*;

pub trait ComplexRows: Copy {
    /// Compute four unconjugated dot products sharing a contiguous input.
    fn dot_rows(cpu: Cpu, rows: [&[Self]; 4], input: &[Self]) -> [[Self; 2]; 4];

    /// Accumulate the weighted sum of four rows, optionally conjugating the matrix.
    fn add_rows(
        cpu: Cpu,
        rows: [&[Self]; 4],
        weights: [[Self; 2]; 4],
        dst: &mut [Self],
        conjugate: bool,
    );
}

macro_rules! kernel {
    ($name:ident, $feature:literal, $t:ty, $width:literal, $load:ident, $store:ident,
     $fma:ident, $swap:ident, $perm:literal) => {
        #[target_feature(enable = $feature)]
        unsafe fn $name(rows: [&[$t]; 4], weights: [[$t; 2]; 4], dst: &mut [$t], conjugate: bool) {
            let sign = if conjugate { -1. } else { 1. };
            let factors = weights.map(|[re, im]| {
                let real: [$t; $width] =
                    std::array::from_fn(|i| if i % 2 == 0 { re } else { sign * re });
                let cross: [$t; $width] =
                    std::array::from_fn(|i| if i % 2 == 0 { -sign * im } else { im });
                // SAFETY: both arrays contain one complete vector.
                unsafe { ($load(real.as_ptr()), $load(cross.as_ptr())) }
            });
            let (blocks, tail) = dst.as_chunks_mut::<$width>();
            for (j, out) in blocks.iter_mut().enumerate() {
                // SAFETY: add_rows checked each row covers all of dst. The
                // loop only visits complete vectors and needs no alignment.
                unsafe {
                    let mut direct = $load(out.as_ptr());
                    // Finish each row's complex product before adding the next.
                    // Independent real and crossed sums can overflow separately
                    // even when corresponding terms cancel exactly.
                    for (row, (real, imag)) in rows.iter().zip(factors) {
                        let a = $load(row.as_ptr().add(j * $width));
                        direct = $fma(real, a, direct);
                        direct = $fma(imag, $swap::<$perm>(a), direct);
                    }
                    $store(out.as_mut_ptr(), direct);
                }
            }
            for (j, [re, im]) in tail.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let i = blocks.len() * $width + 2 * j;
                for (row, [wr, wi]) in rows.iter().zip(weights) {
                    let (r, s) = (row[i], sign * row[i + 1]);
                    *re += wr * r - wi * s;
                    *im += wi * r + wr * s;
                }
            }
        }
    };
}

kernel!(
    s256,
    "avx2,fma",
    f32,
    8,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_fmadd_ps,
    _mm256_permute_ps,
    177
);
kernel!(
    s512,
    "avx512f",
    f32,
    16,
    _mm512_loadu_ps,
    _mm512_storeu_ps,
    _mm512_fmadd_ps,
    _mm512_permute_ps,
    177
);
kernel!(
    d256,
    "avx2,fma",
    f64,
    4,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_fmadd_pd,
    _mm256_permute_pd,
    5
);
kernel!(
    d512,
    "avx512f",
    f64,
    8,
    _mm512_loadu_pd,
    _mm512_storeu_pd,
    _mm512_fmadd_pd,
    _mm512_permute_pd,
    85
);

// Keep straight and crossed products separate until reduction, like
// complex_dot. One shuffle of the input supplies all four crossed products.
macro_rules! dot_kernel {
    ($name:ident, $t:ty, $width:literal, $load:ident, $masked:ident, $store:ident,
     $splat:ident, $fma:ident, $swap:ident, $perm:literal, $blend:ident, $odd:literal,
     $addsub:ident) => {
        #[target_feature(enable = "avx512f")]
        unsafe fn $name(rows: [&[$t]; 4], input: &[$t]) -> [[$t; 2]; 4] {
            let mut sums = [[$splat(0.); 2]; 4];
            let (blocks, tail) = input.as_chunks::<$width>();
            for (j, x) in blocks.iter().enumerate() {
                // SAFETY: all four rows match input and x is a complete vector.
                unsafe {
                    let direct = $load(x.as_ptr());
                    let cross = $swap::<$perm>(direct);
                    for (row, [d, c]) in rows.iter().zip(&mut sums) {
                        let a = $load(row.as_ptr().add(j * $width));
                        *d = $fma(a, direct, *d);
                        *c = $fma(a, cross, *c);
                    }
                }
            }
            if !tail.is_empty() {
                let mask = ((1u32 << tail.len()) - 1) as _;
                // SAFETY: masked loads cover exactly the remaining pairs.
                unsafe {
                    let direct = $masked(mask, tail.as_ptr());
                    let cross = $swap::<$perm>(direct);
                    for (row, [d, c]) in rows.iter().zip(&mut sums) {
                        let a = $masked(mask, row.as_ptr().add(blocks.len() * $width));
                        *d = $fma(a, direct, *d);
                        *c = $fma(a, cross, *c);
                    }
                }
            }
            let mut result = [[0.; 2]; 4];
            for ([d, c], dst) in sums.into_iter().zip(&mut result) {
                // [ar*xr, ai*xr] +/- [ai*xi, ar*xi] gives [real, imaginary].
                let real = $blend($odd, d, c);
                let imag = $swap::<$perm>($blend($odd, c, d));
                let pairs = $addsub(real, $splat(1.), imag);
                let mut lanes = [0.; $width];
                // SAFETY: lanes has room for a full vector.
                unsafe { $store(lanes.as_mut_ptr(), pairs) };
                let mut half = $width / 2;
                while half >= 2 {
                    for i in 0..half {
                        lanes[i] += lanes[i + half];
                    }
                    half /= 2;
                }
                *dst = [lanes[0], lanes[1]];
            }
            result
        }
    };
}

dot_kernel!(
    dot_s512,
    f32,
    16,
    _mm512_loadu_ps,
    _mm512_maskz_loadu_ps,
    _mm512_storeu_ps,
    _mm512_set1_ps,
    _mm512_fmadd_ps,
    _mm512_permute_ps,
    177,
    _mm512_mask_blend_ps,
    0xaaaa,
    _mm512_fmaddsub_ps
);
dot_kernel!(
    dot_d512,
    f64,
    8,
    _mm512_loadu_pd,
    _mm512_maskz_loadu_pd,
    _mm512_storeu_pd,
    _mm512_set1_pd,
    _mm512_fmadd_pd,
    _mm512_permute_pd,
    85,
    _mm512_mask_blend_pd,
    0xaa,
    _mm512_fmaddsub_pd
);

macro_rules! dispatch {
    ($t:ty, $small:ident, $large:ident, $dot:ident) => {
        impl ComplexRows for $t {
            fn dot_rows(cpu: Cpu, rows: [&[Self]; 4], input: &[Self]) -> [[Self; 2]; 4] {
                assert!(input.len().is_multiple_of(2));
                assert!(rows.iter().all(|row| row.len() == input.len()));
                if cpu.wide {
                    // SAFETY: Cpu guarantees AVX-512F and lengths were checked above.
                    unsafe { $dot(rows, input) }
                } else {
                    rows.map(|row| <Self as super::Real>::complex_dot(cpu, row, input, false))
                }
            }

            fn add_rows(
                cpu: Cpu,
                rows: [&[Self]; 4],
                weights: [[Self; 2]; 4],
                dst: &mut [Self],
                conjugate: bool,
            ) {
                assert!(dst.len().is_multiple_of(2));
                assert!(rows.iter().all(|row| row.len() == dst.len()));
                // SAFETY: Cpu guarantees the selected target features.
                // Each input and the output hold the same number of pairs.
                unsafe {
                    if cpu.wide {
                        $large(rows, weights, dst, conjugate);
                    } else {
                        $small(rows, weights, dst, conjugate);
                    }
                }
            }
        }
    };
}

dispatch!(f32, s256, s512, dot_s512);
dispatch!(f64, d256, d512, dot_d512);
