//! Apple SME dispatch policy and per-worker packing buffers.

#[cfg(feature = "threading")]
use super::RowPlan;
use super::{GemmSize, MatrixMut, MatrixRef};
use crate::sme::Sme;
#[cfg(feature = "sme2-gemm")]
use crate::{GemmOptions, Transpose};

pub(super) struct AppleGemm {
    sme: Sme,
    a_f32: Vec<f32>,
    b_f32: Vec<f32>,
    #[cfg(feature = "sme2-gemm")]
    a_f64: Vec<f64>,
    #[cfg(feature = "sme2-gemm")]
    b_f64: Vec<f64>,
}

impl AppleGemm {
    pub(super) fn detect() -> Option<Self> {
        Sme::detect().map(Self::with_handle)
    }

    fn with_handle(sme: Sme) -> Self {
        Self {
            sme,
            a_f32: Vec::new(),
            b_f32: Vec::new(),
            #[cfg(feature = "sme2-gemm")]
            a_f64: Vec::new(),
            #[cfg(feature = "sme2-gemm")]
            b_f64: Vec::new(),
        }
    }

    #[cfg(feature = "threading")]
    pub(super) fn worker(&self) -> Self {
        // Reuse the detected capabilities, never the parent worker's buffers.
        Self::with_handle(self.sme.clone())
    }

    #[cfg(feature = "threading")]
    pub(super) fn plan_f32(
        &self,
        size: GemmSize,
        a: &MatrixRef<'_, f32>,
        b: &MatrixRef<'_, f32>,
        out: &MatrixMut<'_, f32>,
        limit: usize,
    ) -> Option<RowPlan> {
        Self::supports_f32_layout(a, b, out).then(|| f32_workers(size, limit))
    }

    #[cfg(any(feature = "threading", feature = "metal"))]
    #[inline]
    pub(super) fn supports_f32_layout(
        a: &MatrixRef<'_, f32>,
        b: &MatrixRef<'_, f32>,
        out: &MatrixMut<'_, f32>,
    ) -> bool {
        a.row_stride() == a.cols() && b.row_stride() == b.cols() && out.row_stride() == out.cols()
    }

    /// Returns false without writing output when the SME kernel cannot run.
    #[inline]
    pub(super) fn try_f32(
        &mut self,
        size: GemmSize,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'_, f32>,
        out: &mut MatrixMut<'_, f32>,
        #[cfg(feature = "threading")] pool: Option<&rayon::ThreadPool>,
    ) -> bool {
        let GemmSize { m, n, k } = size;
        if min_dim(size) == 0 {
            return false;
        }
        let (Some(a), Some(b), Some(c)) = (
            a.contiguous_data(),
            b.contiguous_data(),
            out.contiguous_data_mut(),
        ) else {
            return false;
        };
        let b_len = self.sme.recommended_b_scratch_len(m, n, k);
        #[cfg(feature = "threading")]
        if let Some(pool) = pool {
            if (min_dim(size) >= 3072 || wide_f32_pipeline(size))
                && grow(&mut self.a_f32, a.len())
                && grow(&mut self.b_f32, b_len * 2)
                && self
                    .sme
                    .try_mul_pipelined(
                        m,
                        n,
                        k,
                        a,
                        b,
                        c,
                        &mut self.a_f32[..a.len()],
                        &mut self.b_f32[..b_len * 2],
                        pool,
                        m >= 4096 && n >= 3072 && k >= 3072,
                    )
                    .unwrap_or(false)
            {
                return true;
            }
        }

        grow(&mut self.a_f32, a.len())
            && grow(&mut self.b_f32, b_len)
            && self
                .sme
                .mul_into_with_b_scratch(
                    m,
                    n,
                    k,
                    a,
                    b,
                    c,
                    &mut self.a_f32[..a.len()],
                    &mut self.b_f32[..b_len],
                )
                .is_ok()
    }

    #[cfg(feature = "sme2-gemm")]
    fn supports_f64(&self, size: GemmSize) -> bool {
        self.sme.supports_f64_gemm() && min_dim(size) >= 32
    }

    #[cfg(all(feature = "sme2-gemm", feature = "threading"))]
    pub(super) fn plan_f64(&self, size: GemmSize, limit: usize) -> Option<RowPlan> {
        self.supports_f64(size).then(|| sme_workers(size, limit))
    }

    #[cfg(feature = "sme2-gemm")]
    pub(super) fn f64_slab_rows(&self, size: GemmSize, alpha: f64) -> Option<usize> {
        // Keep packed A within a few MiB rather than scanning the whole
        // operand for every output column tile.
        (alpha != 0.
            && size.m > 512
            && size.m.saturating_mul(size.k) >= 1024 * 1024
            && self.supports_f64(size))
        .then_some(384)
    }

    /// Returns false without writing output when the SME2 kernel cannot run.
    #[cfg(feature = "sme2-gemm")]
    #[inline]
    pub(super) fn try_f64(
        &mut self,
        size: GemmSize,
        a: MatrixRef<'_, f64>,
        b: MatrixRef<'_, f64>,
        out: &mut MatrixMut<'_, f64>,
        options: GemmOptions<f64>,
    ) -> bool {
        if options.alpha == 0. || !self.supports_f64(size) {
            return false;
        }
        let GemmSize { m, n, k } = size;
        let ta = options.op_a != Transpose::None;
        let tb = options.op_b != Transpose::None;
        let (Some(alen), Some(blen)) = (
            m.checked_mul(k),
            Sme::recommended_f64_b_scratch_len(n, k, b.row_stride(), tb),
        ) else {
            return false;
        };
        let ldc = out.row_stride();
        grow(&mut self.a_f64, alen)
            && grow(&mut self.b_f64, blen)
            && self
                .sme
                .try_dgemm_strided(
                    m,
                    n,
                    k,
                    options.alpha,
                    a.backing_slice(),
                    b.backing_slice(),
                    options.beta,
                    out.backing_slice_mut(),
                    &mut self.a_f64[..alen],
                    &mut self.b_f64[..blen],
                    a.row_stride(),
                    b.row_stride(),
                    ldc,
                    ta,
                    tb,
                )
                .unwrap_or(false)
    }
}

fn min_dim(size: GemmSize) -> usize {
    size.m.min(size.n).min(size.k)
}

#[cfg(feature = "threading")]
fn wide_f32_pipeline(GemmSize { m, n, k }: GemmSize) -> bool {
    m >= 512 && m < n && n >= 3072 && k >= 3072
}

#[cfg(feature = "threading")]
fn f32_workers(size: GemmSize, limit: usize) -> RowPlan {
    let GemmSize { m, n, k } = size;
    // Large FP32 jobs benefit more from grouped packing than separate row jobs.
    let limit = if min_dim(size) >= 2048 || wide_f32_pipeline(size) {
        1
    } else if m >= 4096 && (1024..2048).contains(&n) && k >= 3072 {
        limit.min(2)
    } else {
        limit
    };
    sme_workers(size, limit)
}

#[cfg(feature = "threading")]
fn sme_workers(size: GemmSize, limit: usize) -> RowPlan {
    // Large row jobs compete for the same SME engine and duplicate packing.
    let limit = if min_dim(size) >= 2048 {
        limit.min(2)
    } else {
        limit
    };
    RowPlan::for_work(size, limit, 64, 64 * 1024 * 1024, 32)
}

fn grow<T: Default + Copy>(buffer: &mut Vec<T>, len: usize) -> bool {
    if buffer.len() < len {
        if buffer.try_reserve_exact(len - buffer.len()).is_err() {
            return false;
        }
        buffer.resize(len, T::default());
    }
    true
}

#[cfg(all(test, feature = "threading"))]
mod tests {
    use super::{f32_workers, sme_workers, GemmSize};

    #[test]
    fn f32_worker_plans_keep_grouped_shapes_together() {
        for (m, n, k, workers) in [
            (256, 256, 256, 1),
            (1024, 1024, 1024, 4),
            (4096, 4096, 4096, 1),
            (1024, 6144, 4096, 1),
            (6144, 1024, 4096, 2),
        ] {
            let plan = f32_workers(GemmSize { m, n, k }, 4);
            assert_eq!((plan.workers, plan.row_multiple), (workers, 32));
        }
    }

    #[test]
    fn sme_worker_plans_cap_large_jobs_at_two() {
        for (dim, limit, workers) in [(256, 4, 1), (1024, 4, 4), (2048, 4, 2), (2048, 1, 1)] {
            let size = GemmSize {
                m: dim,
                n: dim,
                k: dim,
            };
            let plan = sme_workers(size, limit);
            assert_eq!((plan.workers, plan.row_multiple), (workers, 32));
        }
    }
}
