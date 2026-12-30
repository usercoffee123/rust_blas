//! Four interleaved complex matrix rows applied to one contiguous output.

use super::Cpu;
use std::arch::x86_64::*;

pub trait ComplexRows: Copy {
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

macro_rules! dispatch {
    ($t:ty, $small:ident, $large:ident) => {
        impl ComplexRows for $t {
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

dispatch!(f32, s256, s512);
dispatch!(f64, d256, d512);
