//! View-based dispatch and reusable scratch for repeated GEMM.
//!
//! Backends own their packing buffers and shape-specific policies. The
//! workspace validates operands, schedules row plans, and owns the fallback.

use crate::{
    level3::gemm_checked,
    ops::{prepare_gemm, GemmSize},
    GemmOptions, MatrixMut, MatrixOutput, MatrixRef, MatrixScalar, OperationError,
};

#[cfg(feature = "sme")]
mod apple;

#[cfg(feature = "sme2-gemm")]
macro_rules! complex_workspace {
    ($method:ident, $rank:ident, $scalar:ty) => {
        pub(crate) fn $method(
            &mut self,
            a: MatrixRef<'_, $scalar>,
            b: MatrixRef<'_, $scalar>,
            out: &mut MatrixMut<'_, $scalar>,
            options: GemmOptions<$scalar>,
        ) -> bool {
            self.apple
                .as_mut()
                .is_some_and(|apple| apple.$method(a, b, out, options))
        }

        pub(crate) fn $rank(
            &mut self,
            a: MatrixRef<'_, $scalar>,
            out: &mut MatrixMut<'_, $scalar>,
            options: crate::ops::RankKOptions<$scalar>,
        ) -> bool {
            self.apple
                .as_mut()
                .is_some_and(|apple| apple.$rank(a, out, options))
        }
    };
}

/// Kernel used by a successful workspace multiplication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmBackend {
    /// One or more output tiles used the portable Rust kernel.
    Portable,
    /// All output tiles used the opt-in Arm SME backend.
    Sme,
}

/// Reuses packing buffers and worker threads across matrix products.
///
/// Use [`Self::new`] to select an eligible native backend, or
/// [`Self::portable`] to disable native acceleration. [`Default`] is also
/// portable and does not probe the CPU.
#[derive(Default)]
pub struct GemmWorkspace {
    #[cfg(feature = "threading")]
    parallel: Option<ParallelGemm>,
    #[cfg(feature = "sme")]
    apple: Option<apple::AppleGemm>,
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
            ) -> GemmBackend
            + Sync,
    ) -> GemmBackend {
        use rayon::prelude::*;
        let RowPlan {
            workers,
            row_multiple,
        } = plan;
        let blocks = out.rows().div_ceil(row_multiple);
        let (blocks_per_job, extra) = (blocks / workers, blocks % workers);
        let mut output = out;
        let mut jobs = Vec::with_capacity(workers);
        let mut first = 0;
        for i in 0..workers {
            // Only the last shard can end inside the backend's row tile.
            let count = (blocks_per_job + usize::from(i < extra))
                .saturating_mul(row_multiple)
                .min(output.rows());
            let end = first + count;
            let (tile, rest) = output.into_split_rows(count);
            output = rest;
            jobs.push((operand_rows(a, options.op_a, first..end), tile));
            first = end;
        }
        // Scratch belongs to each job, not to a global lock or shared buffer.
        let backend = self.pool.install(|| {
            jobs.into_par_iter()
                .zip(self.workers[..workers].par_iter_mut())
                .map(|((ar, tile), work)| Some(kernel(work, ar, b, tile, options)))
                .reduce(|| None, merge_reports)
        });
        backend.unwrap_or(GemmBackend::Portable)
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
    pub(crate) fn has_f64_sme(&self) -> bool {
        #[cfg(feature = "sme2-gemm")]
        return self
            .apple
            .as_ref()
            .is_some_and(apple::AppleGemm::has_f64_sme);
        #[cfg(not(feature = "sme2-gemm"))]
        false
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_s_rank_k(
        &mut self,
        a: MatrixRef<'_, f32>,
        out: &mut MatrixMut<'_, f32>,
        options: crate::ops::RankKOptions<f32>,
    ) -> bool {
        self.apple
            .as_mut()
            .is_some_and(|apple| apple.try_s_rank_k(a, out, options))
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_d_lower_solve(
        &mut self,
        a: MatrixRef<'_, f64>,
        diagonal: crate::Diagonal,
        b: &mut MatrixMut<'_, f64>,
        transposed: bool,
    ) -> bool {
        self.apple
            .as_mut()
            .is_some_and(|apple| apple.try_lower_solve(a, diagonal, b, transposed))
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_factor_lu_columns(
        &mut self,
        a: &mut MatrixMut<'_, f64>,
        pivots: &mut [usize],
        panel: &mut [f64],
    ) -> Option<usize> {
        self.apple.as_mut()?.try_factor_lu_columns(a, pivots, panel)
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_lu_packed(
        &mut self,
        diagonal: MatrixRef<'_, f64>,
        left: MatrixRef<'_, f64>,
        upper: &mut MatrixMut<'_, f64>,
        trailing: &mut MatrixMut<'_, f64>,
    ) -> bool {
        let Some(apple) = self.apple.as_mut() else {
            return false;
        };
        let (m, n) = trailing.shape();
        let k = left.cols();
        if !apple.has_f64_sme() || m < 64 || n < 128 || !(32..=512).contains(&k) {
            return false;
        }
        let size = GemmSize { m, n, k };
        // A configured pool uses packed U for updates that split across workers.
        #[cfg(feature = "threading")]
        let parallel_plan = if let Some(pool) = self.parallel.as_mut() {
            let Some(plan) = apple
                .plan_f64(size, pool.workers.len())
                .filter(|plan| plan.workers > 1)
            else {
                return false;
            };
            Some((pool, plan))
        } else {
            None
        };
        let Some(packed_rhs) = apple.solve_lu_upper_packed(diagonal, upper) else {
            return false;
        };
        #[cfg(not(feature = "threading"))]
        let _ = packed_rhs;

        let options = GemmOptions {
            alpha: -1.,
            beta: 1.,
            ..Default::default()
        };
        #[cfg(feature = "threading")]
        if let Some((pool, plan)) = parallel_plan {
            pool.run(
                left,
                upper.as_ref(),
                trailing.reborrow(),
                options,
                plan,
                |worker, a, b, mut out, opts| {
                    if worker.apple.as_mut().is_some_and(|apple| {
                        apple.try_lu_subtract_packed(a, b, &mut out, Some(packed_rhs))
                    }) {
                        GemmBackend::Sme
                    } else {
                        worker.multiply_f64_checked(size.with_rows(out.rows()), a, b, out, opts)
                    }
                },
            );
            return true;
        }

        // The solve already wrote U, so an unavailable packed update only
        // needs to fall back to the product.
        if !apple.try_lu_subtract_packed(left, upper.as_ref(), trailing, None) {
            self.multiply_f64_checked(size, left, upper.as_ref(), trailing.reborrow(), options);
        }
        true
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_d_rank_k(
        &mut self,
        a: MatrixRef<'_, f64>,
        out: &mut MatrixMut<'_, f64>,
        options: crate::ops::RankKOptions<f64>,
    ) -> bool {
        self.apple
            .as_mut()
            .is_some_and(|apple| apple.try_d_rank_k(a, out, options))
    }

    #[cfg(feature = "sme2-gemm")]
    complex_workspace!(try_cgemm, try_c_rank_k, crate::Complex32);
    #[cfg(feature = "sme2-gemm")]
    complex_workspace!(try_zgemm, try_z_rank_k, crate::Complex64);

    /// Prefers an enabled native backend for eligible products.
    /// Falls back to portable Rust when native support is unavailable.
    #[inline]
    pub fn new() -> Self {
        #[cfg(feature = "sme")]
        {
            Self {
                apple: apple::AppleGemm::detect(),
                ..Self::portable()
            }
        }
        #[cfg(not(feature = "sme"))]
        Self::portable()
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
    /// Native support is available for eligible real and complex products.
    /// Unhandled shapes, coefficients, and layouts use portable Rust.
    #[inline]
    pub fn mul_mat_into_with<'out, T: MatrixScalar + 'out>(
        &mut self,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        out: impl Into<MatrixOutput<'out, T>>,
        options: GemmOptions<T>,
    ) -> Result<GemmBackend, OperationError> {
        let (size, out) = prepare_gemm(a, b, out.into(), &options)?;
        Ok(self.mul_mat_checked(size, a, b, out, options))
    }

    #[inline]
    pub(crate) fn mul_mat_checked<T: MatrixScalar>(
        &mut self,
        size: GemmSize,
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        out: MatrixMut<'_, T>,
        options: GemmOptions<T>,
    ) -> GemmBackend {
        T::workspace_gemm_checked(self, size, a, b, out, options)
    }

    /// Uses the portable Rust implementation on every platform. This is
    /// also the behavior of [`Default`].
    pub fn portable() -> Self {
        Self::default()
    }

    /// Equivalent to [`Self::new`], with an explicit preference for SME.
    pub fn prefer_sme() -> Self {
        Self::new()
    }

    pub(crate) fn has_sme(&self) -> bool {
        #[cfg(feature = "sme")]
        {
            self.apple.is_some()
        }
        #[cfg(not(feature = "sme"))]
        {
            false
        }
    }

    #[cfg(all(feature = "metal", feature = "sme"))]
    pub(crate) fn can_use_sme_f32(
        &self,
        a: &MatrixRef<'_, f32>,
        b: &MatrixRef<'_, f32>,
        out: &MatrixMut<'_, f32>,
        options: GemmOptions<f32>,
    ) -> bool {
        if self.apple.is_none() {
            return false;
        }
        let (size, _) = GemmSize::from_inputs(*a, *b, options.op_a, options.op_b);
        (options == GemmOptions::default() && apple::AppleGemm::supports_f32_layout(a, b, out))
            || (options.alpha == 1.
                && options.beta == 0.
                && options.op_a != crate::Transpose::None
                && options.op_b != crate::Transpose::None
                && apple::AppleGemm::supports_f32_transposed(size, a, b))
            || apple::AppleGemm::supports_f32_staging(size, options)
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

    #[cfg(all(feature = "sme2-gemm", feature = "threading"))]
    pub(crate) fn lu_lookahead_workers(
        &mut self,
    ) -> Option<(&rayon::ThreadPool, &mut Self, &mut Self)> {
        let parallel = self.parallel.as_mut()?;
        let [trailing, panel] = parallel.workers.as_mut_slice() else {
            return None;
        };
        Some((&parallel.pool, trailing, panel))
    }

    /// FP32 view-only form of [`Self::mul_mat_into`].
    pub fn multiply_into(
        &mut self,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'_, f32>,
        out: MatrixMut<'_, f32>,
    ) -> Result<GemmBackend, OperationError> {
        self.mul_mat_into(a, b, out)
    }

    /// FP64 view-only form of [`Self::mul_mat_into_with`].
    pub fn multiply_f64_into_with(
        &mut self,
        a: MatrixRef<'_, f64>,
        b: MatrixRef<'_, f64>,
        out: MatrixMut<'_, f64>,
        options: GemmOptions<f64>,
    ) -> Result<GemmBackend, OperationError> {
        self.mul_mat_into_with(a, b, out, options)
    }

    pub(crate) fn overwrite_f32_checked(
        &mut self,
        size: GemmSize,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'_, f32>,
        out: MatrixMut<'_, f32>,
    ) -> GemmBackend {
        let options = GemmOptions::default();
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
                return pool.run(a, b, out, options, plan, |ws, a, b, out, _| {
                    ws.overwrite_f32_checked(size.with_rows(out.rows()), a, b, out)
                });
            }
        }
        #[cfg(feature = "sme")]
        let out = {
            let mut out = out;
            if let Some(apple) = &mut self.apple {
                #[cfg(feature = "sme2-gemv")]
                if apple.try_f32_row_product(size, a, b, &mut out, options) {
                    return GemmBackend::Sme;
                }
                if apple.try_f32(
                    size,
                    a,
                    b,
                    &mut out,
                    #[cfg(feature = "threading")]
                    self.parallel.as_ref().map(|p| &p.pool),
                ) || apple.try_f32_staged(size, a, b, &mut out, options)
                {
                    return GemmBackend::Sme;
                }
            }
            out
        };
        gemm_checked(size, a, b, out, options);
        GemmBackend::Portable
    }

    #[cfg(feature = "sme")]
    pub(crate) fn multiply_f32_checked(
        &mut self,
        size: GemmSize,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'_, f32>,
        mut out: MatrixMut<'_, f32>,
        options: GemmOptions<f32>,
    ) -> GemmBackend {
        if self.apple.as_mut().is_some_and(|apple| {
            #[cfg(feature = "sme2-gemv")]
            if apple.try_f32_row_product(size, a, b, &mut out, options) {
                return true;
            }
            (options.alpha == 1.
                && options.beta == 0.
                && options.op_a != crate::Transpose::None
                && options.op_b != crate::Transpose::None
                && apple.try_f32_transposed(size, a, b, &mut out))
                || apple.try_f32_staged(size, a, b, &mut out, options)
        }) {
            return GemmBackend::Sme;
        }
        gemm_checked(size, a, b, out, options);
        GemmBackend::Portable
    }

    pub(crate) fn multiply_f64_checked(
        &mut self,
        size: GemmSize,
        a: MatrixRef<'_, f64>,
        b: MatrixRef<'_, f64>,
        out: MatrixMut<'_, f64>,
        options: GemmOptions<f64>,
    ) -> GemmBackend {
        #[cfg(feature = "threading")]
        if let Some(pool) = &mut self.parallel {
            let limit = pool.workers.len();
            #[cfg(feature = "sme2-gemm")]
            let plan = self
                .apple
                .as_ref()
                .and_then(|apple| apple.plan_f64_multiply(size, limit, options))
                .unwrap_or_else(|| RowPlan::portable(size, limit));
            #[cfg(not(feature = "sme2-gemm"))]
            let plan = RowPlan::portable(size, limit);
            if plan.workers > 1 && options.alpha != 0. {
                return pool.run(a, b, out, options, plan, |ws, a, b, out, options| {
                    ws.multiply_f64_checked(size.with_rows(out.rows()), a, b, out, options)
                });
            }
        }
        #[cfg(feature = "sme2-gemm")]
        if let Some((slab_rows, balance_tail)) = self
            .apple
            .as_ref()
            .and_then(|apple| apple.f64_slab_rows(size, options))
        {
            let m = size.m;
            let mut out = out;
            let mut backend = None;
            let mut start = 0;
            while start < m {
                let remaining = m - start;
                let rows = if balance_tail && remaining > slab_rows && remaining - slab_rows < 32 {
                    remaining / 32 * 16
                } else {
                    remaining.min(slab_rows)
                };
                let (tile, rest) = out.into_split_rows(rows);
                out = rest;
                let ar = operand_rows(a, options.op_a, start..start + rows);
                let used = self.multiply_f64_checked(size.with_rows(rows), ar, b, tile, options);
                backend = merge_reports(backend, Some(used));
                start += rows;
            }
            return backend.unwrap_or(GemmBackend::Portable);
        }
        #[cfg(feature = "sme2-gemm")]
        let out = {
            let mut out = out;
            if self
                .apple
                .as_mut()
                .is_some_and(|apple| apple.try_f64(size, a, b, &mut out, options))
            {
                return GemmBackend::Sme;
            }
            out
        };
        gemm_checked(size, a, b, out, options);
        GemmBackend::Portable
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
