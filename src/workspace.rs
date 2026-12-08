//! View-based dispatch and reusable scratch for repeated GEMM.
//!
//! Backends own their packing buffers and shape-specific policies. The
//! workspace validates operands, schedules row plans, and owns the fallback.

use crate::{
    ops::check_gemm, GemmOptions, MatrixMut, MatrixOutput, MatrixRef, MatrixScalar, OperationError,
};

#[cfg(feature = "sme")]
mod apple;

/// Kernel used by a successful workspace multiplication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmBackend {
    /// One or more output tiles used the portable Rust kernel.
    Portable,
    /// All output tiles used the opt-in Arm SME backend.
    Sme,
}

/// Reusable workspace for matrix multiplication with reusable scratch.
///
/// Create one with [`Self::new`] and reuse it with [`Self::mul_mat_into`].
/// Use [`Self::portable`] to disable native acceleration explicitly.
#[derive(Default)]
pub struct GemmWorkspace {
    #[cfg(feature = "threading")]
    parallel: Option<ParallelGemm>,
    #[cfg(feature = "sme")]
    apple: Option<apple::AppleGemm>,
}

#[derive(Clone, Copy)]
struct GemmSize {
    m: usize,
    n: usize,
    k: usize,
}

#[cfg(feature = "threading")]
struct RowPlan {
    workers: usize,
    row_multiple: usize,
}

#[cfg(feature = "threading")]
impl RowPlan {
    fn for_work(
        size: GemmSize,
        limit: usize,
        min_rows_per_worker: usize,
        min_work_per_worker: usize,
        row_multiple: usize,
    ) -> Self {
        let work = size.m.saturating_mul(size.n).saturating_mul(size.k);
        let workers = limit
            .min(size.m / min_rows_per_worker)
            .min(work / min_work_per_worker)
            .max(1);
        Self {
            workers,
            row_multiple,
        }
    }

    fn portable(size: GemmSize, limit: usize) -> Self {
        Self::for_work(size, limit, 64, 2 * 1024 * 1024, 1)
    }
}

#[cfg(feature = "threading")]
struct ParallelGemm {
    pool: rayon::ThreadPool,
    workers: Vec<GemmWorkspace>,
}

#[cfg(feature = "threading")]
impl ParallelGemm {
    fn run<T: Copy + Send + Sync>(
        &mut self,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        out: MatrixMut<'_, T>,
        options: GemmOptions<T>,
        plan: RowPlan,
        kernel: impl Fn(
                &mut GemmWorkspace,
                MatrixRef<'_, T>,
                MatrixRef<'_, T>,
                MatrixMut<'_, T>,
                GemmOptions<T>,
            ) -> Result<GemmBackend, OperationError>
            + Sync,
    ) -> Result<GemmBackend, OperationError> {
        use rayon::prelude::*;
        let RowPlan {
            workers,
            row_multiple,
        } = plan;
        let rows = out.rows();
        let blocks = rows.div_ceil(row_multiple);
        let mut output = out;
        let mut jobs = Vec::with_capacity(workers);
        let mut first = 0;
        for i in 0..workers {
            // Only the last shard can end inside the backend's row tile.
            let end = ((i + 1) * (blocks / workers) + (i + 1).min(blocks % workers))
                .saturating_mul(row_multiple)
                .min(rows);
            let count = end - first;
            let (tile, rest) = output.into_split_rows(count);
            output = rest;
            jobs.push((operand_rows(a, options.op_a, first..end), tile));
            first += count;
        }
        // Scratch belongs to each job, not to a global lock or shared buffer.
        let backend = self.pool.install(|| {
            jobs.into_par_iter()
                .zip(self.workers[..workers].par_iter_mut())
                .map(|((ar, tile), work)| kernel(work, ar, b, tile, options).map(Some))
                .try_reduce(|| None, |a, b| Ok(merge_reports(a, b)))
        })?;
        Ok(backend.unwrap_or(GemmBackend::Portable))
    }
}

#[cfg(any(feature = "threading", feature = "sme2-gemm"))]
fn merge_reports(a: Option<GemmBackend>, b: Option<GemmBackend>) -> Option<GemmBackend> {
    match (a, b) {
        (None, report) | (report, None) => report,
        (Some(a), Some(b)) if a == b => Some(a),
        _ => Some(GemmBackend::Portable),
    }
}

#[cfg(any(feature = "threading", feature = "sme2-gemm"))]
#[inline]
fn operand_rows<T>(
    a: MatrixRef<'_, T>,
    op: crate::Transpose,
    rows: std::ops::Range<usize>,
) -> MatrixRef<'_, T> {
    if op == crate::Transpose::None {
        a.submatrix(rows, 0..a.cols())
    } else {
        a.submatrix(0..a.rows(), rows)
    }
}

impl GemmWorkspace {
    /// Prefers an enabled native backend for eligible products.
    /// Falls back to portable Rust when native support is unavailable.
    #[inline]
    pub fn new() -> Self {
        Self::prefer_sme()
    }

    /// Overwrites a row-major buffer with A × B and reports the backend.
    /// The same call works for real and complex values. Pass a [`MatrixMut`]
    /// for padded output instead of a slice, array, or `Vec`.
    #[inline]
    pub fn mul_mat_into<'out, T: MatrixScalar + 'out>(
        &mut self,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        out: impl Into<MatrixOutput<'out, T>>,
    ) -> Result<GemmBackend, OperationError> {
        self.mul_mat_into_with(a, b, out, GemmOptions::default())
    }

    /// Multiplies with optional transpose, alpha, and beta. Output dimensions
    /// are inferred from the effective inputs for a dense output buffer.
    /// Native support is available for eligible FP32 overwrite products and
    /// FP64 products. Other cases use portable Rust.
    #[inline]
    pub fn mul_mat_into_with<'out, T: MatrixScalar + 'out>(
        &mut self,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        out: impl Into<MatrixOutput<'out, T>>,
        options: GemmOptions<T>,
    ) -> Result<GemmBackend, OperationError> {
        use crate::level3::shape;
        let out = out
            .into()
            .into_view(shape(&a, options.op_a).0, shape(&b, options.op_b).1)?;
        T::workspace_gemm(self, a, b, out, options)
    }

    /// Uses the portable Rust implementation on every platform.
    pub fn portable() -> Self {
        Self::default()
    }

    /// Uses SME when built with that feature and the current CPU supports it.
    /// Unsupported features, CPUs and matrix layouts use portable Rust.
    pub fn prefer_sme() -> Self {
        #[cfg(feature = "sme")]
        {
            Self {
                apple: apple::AppleGemm::detect(),
                ..Self::default()
            }
        }
        #[cfg(not(feature = "sme"))]
        Self::portable()
    }

    #[cfg(all(feature = "metal", feature = "sme"))]
    pub(crate) fn can_use_sme_f32(
        &self,
        a: &MatrixRef<'_, f32>,
        b: &MatrixRef<'_, f32>,
        out: &MatrixMut<'_, f32>,
        options: GemmOptions<f32>,
    ) -> bool {
        self.apple.is_some()
            && options == GemmOptions::default()
            && apple::AppleGemm::supports_f32_layout(a, b, out)
    }

    /// Sets the maximum number of GEMM workers in this workspace.
    ///
    /// One thread disables parallel dispatch. Larger settings create a reusable
    /// pool. Small products still run serially. Each worker owns its scratch.
    #[cfg(feature = "threading")]
    pub fn set_num_threads(
        &mut self,
        threads: std::num::NonZeroUsize,
    ) -> Result<(), rayon::ThreadPoolBuildError> {
        let threads = threads.get();
        if threads == self.num_threads().get() {
            return Ok(());
        }
        if threads == 1 {
            self.parallel = None;
            return Ok(());
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        let workers = (0..threads)
            .map(|_| Self {
                #[cfg(feature = "sme")]
                apple: self.apple.as_ref().map(apple::AppleGemm::worker),
                ..Self::default()
            })
            .collect();
        self.parallel = Some(ParallelGemm { pool, workers });
        Ok(())
    }

    /// Returns the configured GEMM worker limit.
    #[cfg(feature = "threading")]
    pub fn num_threads(&self) -> std::num::NonZeroUsize {
        std::num::NonZeroUsize::new(self.parallel.as_ref().map_or(1, |p| p.workers.len()))
            .expect("a workspace has at least one worker")
    }

    /// Overwrites C with A × B and reports which backend was selected.
    ///
    /// SME needs contiguous views. The workspace grows its scratch buffers
    /// on demand and reuses them for subsequent calls. If allocation fails,
    /// or an operand is padded, it uses portable Rust. Shape errors leave C
    /// unchanged. [`Self::mul_mat_into`] also accepts dense buffers and other types.
    pub fn multiply_into(
        &mut self,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'_, f32>,
        out: MatrixMut<'_, f32>,
    ) -> Result<GemmBackend, OperationError> {
        let size = GemmSize {
            m: a.rows(),
            n: b.cols(),
            k: a.cols(),
        };
        check_gemm(
            (size.m, size.k),
            (b.rows(), size.n),
            (out.rows(), out.cols()),
        )?;
        #[cfg(feature = "threading")]
        if let Some(pool) = &mut self.parallel {
            let limit = pool.workers.len();
            #[cfg(feature = "sme")]
            let plan = self
                .apple
                .as_ref()
                .and_then(|apple| apple.plan_f32(size, &a, &b, &out, limit))
                .unwrap_or_else(|| RowPlan::portable(size, limit));
            #[cfg(not(feature = "sme"))]
            let plan = RowPlan::portable(size, limit);
            if plan.workers > 1 {
                return pool.run(
                    a,
                    b,
                    out,
                    GemmOptions::default(),
                    plan,
                    |ws, a, b, out, _| ws.multiply_into(a, b, out),
                );
            }
        }
        #[cfg(feature = "sme")]
        let out = {
            let mut out = out;
            if let Some(apple) = &mut self.apple {
                if apple.try_f32(
                    size,
                    a,
                    b,
                    &mut out,
                    #[cfg(feature = "threading")]
                    self.parallel.as_ref().map(|p| &p.pool),
                ) {
                    return Ok(GemmBackend::Sme);
                }
            }
            out
        };
        a.mul_mat_into(b, out)?;
        Ok(GemmBackend::Portable)
    }
    /// Computes FP64 GEMM with reusable scratch and reports the backend.
    ///
    /// Native SME2 supports strided views and transpose options. Small
    /// shapes and unsupported CPUs use portable Rust. For new code, use
    /// [`Self::mul_mat_into_with`] for the same operation on any scalar type.
    pub fn multiply_f64_into_with(
        &mut self,
        a: MatrixRef<'_, f64>,
        b: MatrixRef<'_, f64>,
        out: MatrixMut<'_, f64>,
        options: crate::GemmOptions<f64>,
    ) -> Result<GemmBackend, OperationError> {
        use crate::level3::shape;
        let (m, k) = shape(&a, options.op_a);
        let (bk, n) = shape(&b, options.op_b);
        let size = GemmSize { m, n, k };
        check_gemm((size.m, size.k), (bk, size.n), (out.rows(), out.cols()))?;
        #[cfg(feature = "threading")]
        if let Some(pool) = &mut self.parallel {
            let limit = pool.workers.len();
            #[cfg(feature = "sme2-gemm")]
            let plan = self
                .apple
                .as_ref()
                .and_then(|apple| apple.plan_f64(size, limit))
                .unwrap_or_else(|| RowPlan::portable(size, limit));
            #[cfg(not(feature = "sme2-gemm"))]
            let plan = RowPlan::portable(size, limit);
            if plan.workers > 1 && options.alpha != 0. {
                return pool.run(a, b, out, options, plan, |ws, a, b, out, options| {
                    ws.multiply_f64_into_with(a, b, out, options)
                });
            }
        }
        #[cfg(feature = "sme2-gemm")]
        if let Some(slab_rows) = self
            .apple
            .as_ref()
            .and_then(|apple| apple.f64_slab_rows(size, options.alpha))
        {
            let mut out = out;
            let mut backend = None;
            for start in (0..m).step_by(slab_rows) {
                let rows = (m - start).min(slab_rows);
                let (tile, rest) = out.into_split_rows(rows);
                out = rest;
                let ar = operand_rows(a, options.op_a, start..start + rows);
                let used = self.multiply_f64_into_with(ar, b, tile, options)?;
                backend = merge_reports(backend, Some(used));
            }
            return Ok(backend.unwrap_or(GemmBackend::Portable));
        }
        #[cfg(feature = "sme2-gemm")]
        let out = {
            let mut out = out;
            if self
                .apple
                .as_mut()
                .is_some_and(|apple| apple.try_f64(size, a, b, &mut out, options))
            {
                return Ok(GemmBackend::Sme);
            }
            out
        };
        a.mul_mat_into_with(b, out, options)?;
        Ok(GemmBackend::Portable)
    }
}

#[cfg(all(test, feature = "threading"))]
mod tests {
    use super::{merge_reports, GemmBackend, GemmSize, RowPlan};

    #[test]
    fn portable_worker_limits_respect_size_and_configured_limit() {
        for (dim, limit, expected) in [(128, 4, 1), (2048, 4, 4), (2048, 1, 1)] {
            let size = GemmSize {
                m: dim,
                n: dim,
                k: dim,
            };
            let plan = RowPlan::portable(size, limit);
            assert_eq!((plan.workers, plan.row_multiple), (expected, 1));
        }
    }

    #[test]
    fn backend_report_preserves_a_uniform_choice_and_accounts_for_fallback() {
        let sme = Some(GemmBackend::Sme);
        let portable = Some(GemmBackend::Portable);
        assert_eq!(merge_reports(None, sme), sme);
        assert_eq!(merge_reports(sme, sme), sme);
        assert_eq!(merge_reports(sme, portable), portable);
        assert_eq!(merge_reports(portable, sme), portable);
    }
}
