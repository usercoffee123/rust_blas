//! Register-blocked transpose GEMV for AArch64.

use crate::MatrixRef;

pub(crate) fn transposed_f32(alpha: f32, a: MatrixRef<'_, f32>, x: &[f32], y: &mut [f32]) {
    for (group, &[x0, x1, x2, x3]) in x.as_chunks::<4>().0.iter().enumerate() {
        let row = group * 4;
        let [r0, r1, r2, r3] = std::array::from_fn(|i| a.row(row + i));
        let [w0, w1, w2, w3] = [x0, x1, x2, x3].map(|w| alpha * w);
        let (out, tail) = y.as_chunks_mut::<16>();
        let end = 16 * out.len();
        for ((((out, r0), r1), r2), r3) in out
            .iter_mut()
            .zip(r0.as_chunks::<16>().0)
            .zip(r1.as_chunks::<16>().0)
            .zip(r2.as_chunks::<16>().0)
            .zip(r3.as_chunks::<16>().0)
        {
            for j in 0..16 {
                // LLVM can vectorize these explicit fused operations
                // across independent output lanes.
                let d0 = r0[j].mul_add(w0, out[j]);
                let d1 = r1[j].mul_add(w1, d0);
                let d2 = r2[j].mul_add(w2, d1);
                out[j] = r3[j].mul_add(w3, d2);
            }
        }
        for (j, out) in (end..).zip(tail) {
            let d0 = r0[j].mul_add(w0, *out);
            let d1 = r1[j].mul_add(w1, d0);
            let d2 = r2[j].mul_add(w2, d1);
            *out = r3[j].mul_add(w3, d2);
        }
    }
    let first = x.len() / 4 * 4;
    for (i, &xi) in x[first..].iter().enumerate() {
        let w = alpha * xi;
        for (out, &value) in y.iter_mut().zip(a.row(first + i)) {
            *out = value.mul_add(w, *out);
        }
    }
}
