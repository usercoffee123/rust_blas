//! Transpose one 4×4 block. Keep NEON confined to fixed-size values, with
//! indexing, strides and panel traversal handled by the safe packing module.

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(super) fn transpose(rows: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    use std::arch::aarch64::*;

    let mut cols = [[0.; 4]; 4];
    // SAFETY: NEON is enabled for this target. Each unaligned load/store
    // touches exactly one complete four-element array. The arrays are
    // disjoint and every output lane is written.
    unsafe {
        let a = vld1q_f32(rows[0].as_ptr());
        let b = vld1q_f32(rows[1].as_ptr());
        let c = vld1q_f32(rows[2].as_ptr());
        let d = vld1q_f32(rows[3].as_ptr());
        let ab0 = vreinterpretq_f64_f32(vtrn1q_f32(a, b));
        let ab1 = vreinterpretq_f64_f32(vtrn2q_f32(a, b));
        let cd0 = vreinterpretq_f64_f32(vtrn1q_f32(c, d));
        let cd1 = vreinterpretq_f64_f32(vtrn2q_f32(c, d));
        vst1q_f32(
            cols[0].as_mut_ptr(),
            vreinterpretq_f32_f64(vzip1q_f64(ab0, cd0)),
        );
        vst1q_f32(
            cols[1].as_mut_ptr(),
            vreinterpretq_f32_f64(vzip1q_f64(ab1, cd1)),
        );
        vst1q_f32(
            cols[2].as_mut_ptr(),
            vreinterpretq_f32_f64(vzip2q_f64(ab0, cd0)),
        );
        vst1q_f32(
            cols[3].as_mut_ptr(),
            vreinterpretq_f32_f64(vzip2q_f64(ab1, cd1)),
        );
    }
    cols
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline(always)]
pub(super) fn transpose(rows: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    std::array::from_fn(|j| std::array::from_fn(|i| rows[i][j]))
}

#[test]
fn transpose_preserves_all_bits() {
    let a: [[f32; 4]; 4] = std::array::from_fn(|i| {
        std::array::from_fn(|j| f32::from_bits(0x7fc00000 + (4 * i + j) as u32))
    });
    let b = transpose(a);
    for (i, row) in a.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            assert_eq!(b[j][i].to_bits(), value.to_bits());
        }
    }
}
