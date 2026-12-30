//! Checked host matrix layouts and reusable pinned/device staging pairs.

use super::Gemm;
use cudarc::driver::{CudaSlice, CudaStream, PinnedHostSlice};
use std::sync::Arc;

#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub(super) rows: usize,
    pub(super) cols: usize,
    stride: usize,
}

impl Layout {
    pub(super) fn new(rows: usize, cols: usize, stride: usize, len: usize) -> Option<Self> {
        if rows == 0 || cols == 0 || stride < cols || rows.max(cols) > i32::MAX as usize {
            return None;
        }
        // The last physical row need not include trailing padding. A valid
        // span also bounds rows * cols, since the stride covers every column.
        let span = (rows - 1).checked_mul(stride)?.checked_add(cols)?;
        (span <= len).then_some(Self { rows, cols, stride })
    }

    fn len(self) -> usize {
        self.rows * self.cols
    }

    // One side is compact, the other uses the original host stride.
    fn copy_rows(self, src: &[f32], src_stride: usize, dst: &mut [f32], dst_stride: usize) {
        if self.stride == self.cols {
            dst[..self.len()].copy_from_slice(&src[..self.len()]);
            return;
        }
        for (src, dst) in src
            .chunks(src_stride)
            .zip(dst.chunks_mut(dst_stride))
            .take(self.rows)
        {
            dst[..self.cols].copy_from_slice(&src[..self.cols]);
        }
    }
}

impl Gemm {
    pub(super) fn layouts(self, a: &[f32], b: &[f32], c: &[f32]) -> Option<[Layout; 3]> {
        if self.alpha == 0. || !self.alpha.is_finite() || !self.beta.is_finite() {
            return None;
        }
        let operand = |r, c, transposed, stride, len| {
            let (rows, cols) = if transposed { (c, r) } else { (r, c) };
            Layout::new(rows, cols, stride, len)
        };
        Some([
            operand(self.m, self.k, self.transpose_a, self.lda, a.len())?,
            operand(self.k, self.n, self.transpose_b, self.ldb, b.len())?,
            Layout::new(self.m, self.n, self.ldc, c.len())?,
        ])
    }
}

// Each buffer grows on demand. Pinned memory is cacheable because C is read
// back on the CPU. Padding is omitted in both staging and device allocations.
pub(super) struct Buffer {
    host: PinnedHostSlice<f32>,
    pub(super) device: CudaSlice<f32>,
}

impl Buffer {
    pub(super) fn new(stream: &Arc<CudaStream>, layout: Layout) -> Option<Self> {
        let len = layout.len();
        // SAFETY: len is bounded by an existing f32 slice. Initialize every
        // host element before constructing a slice. Device reads follow an
        // upload or a complete GEMM overwrite on this same stream.
        unsafe {
            let mut host = stream
                .context()
                .alloc_pinned_with_flags::<f32>(len, 0)
                .ok()?;
            host.as_mut_ptr().ok()?.write_bytes(0, len);
            let device = stream.alloc(len).ok()?;
            Some(Self { host, device })
        }
    }

    pub(super) fn reserve<'a>(
        slot: &'a mut Option<Self>,
        stream: &Arc<CudaStream>,
        layout: Layout,
    ) -> Option<&'a mut Self> {
        if slot
            .as_ref()
            .is_none_or(|buf| buf.device.len() < layout.len())
        {
            *slot = Some(Self::new(stream, layout)?);
        }
        slot.as_mut()
    }

    pub(super) fn upload(&mut self, layout: Layout, data: &[f32]) -> Option<()> {
        let packed = &mut self.host.as_mut_slice().ok()?[..layout.len()];
        layout.copy_rows(data, layout.stride, packed, layout.cols);
        let stream = self.device.stream().clone();
        stream.memcpy_htod(packed, &mut self.device).ok()
    }

    pub(super) fn download(&mut self, layout: Layout) -> Option<()> {
        let dst = &mut self.host.as_mut_slice().ok()?[..layout.len()];
        self.device
            .stream()
            .memcpy_dtoh(&self.device.slice(..layout.len()), dst)
            .ok()
    }

    // Called only after the stream has completed the entire download.
    pub(super) fn commit(&self, layout: Layout, data: &mut [f32]) -> Option<()> {
        let packed = self.host.as_slice().ok()?;
        layout.copy_rows(packed, layout.cols, data, layout.stride);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_spans_allow_no_last_padding_and_reject_overflow() {
        assert!(Layout::new(3, 4, 6, 16).is_some());
        assert!(Layout::new(3, 4, 6, 15).is_none());
        assert!(Layout::new(2, 2, 1, 4).is_none());
        assert!(Layout::new(2, 2, usize::MAX, 4).is_none());
        assert!(Layout::new(0, 1, 1, 0).is_none());
        assert!(Layout::new(1, i32::MAX as usize + 1, usize::MAX, usize::MAX).is_none());
    }

    #[test]
    fn transposed_inputs_use_stored_shapes_and_independent_strides() {
        let p = Gemm {
            m: 2,
            n: 3,
            k: 4,
            lda: 3,
            ldb: 6,
            ldc: 5,
            transpose_a: true,
            transpose_b: true,
            alpha: 1.,
            beta: 0.,
            allow_tf32: false,
        };
        let (a, b, c) = ([0.; 11], [0.; 16], [0.; 8]);
        let layouts = p.layouts(&a, &b, &c).unwrap();
        assert_eq!(layouts.map(|l| (l.rows, l.cols)), [(4, 2), (3, 4), (2, 3)]);
        assert!(p.layouts(&a[..10], &b, &c).is_none());
        assert!(p.layouts(&a, &b[..15], &c).is_none());
        assert!(p.layouts(&a, &b, &c[..7]).is_none());
    }

    #[test]
    fn compact_and_padded_copies_preserve_unused_storage() {
        for stride in [2, 4] {
            let layout = Layout::new(2, 2, stride, stride + 2).unwrap();
            let mut original = [9.; 12];
            original[..2].copy_from_slice(&[1., 2.]);
            original[stride..stride + 2].copy_from_slice(&[3., 4.]);
            let mut packed = [0.; 8];
            layout.copy_rows(&original, stride, &mut packed, 2);
            assert_eq!(packed, [1., 2., 3., 4., 0., 0., 0., 0.]);
            let mut output = [9.; 12];
            layout.copy_rows(&packed, 2, &mut output, stride);
            assert_eq!(output, original);
        }
    }
}
