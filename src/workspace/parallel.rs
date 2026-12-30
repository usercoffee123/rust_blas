//! CPU row partitioning and independent worker scratch.

#[cfg(all(feature = "threading", feature = "sme"))]
use crate::backend::sme::SmeGemm;
#[cfg(feature = "threading")]
use crate::{backend::RowPlan, GemmOptions, GemmWorkspace, MatrixMut};
use crate::{GemmBackend, MatrixRef};

#[cfg(feature = "threading")]
pub(crate) struct ParallelGemm {
    pub(super) pool: rayon::ThreadPool,
    pub(super) workers: Vec<GemmWorkspace>,
}

#[cfg(feature = "threading")]
impl ParallelGemm {
    pub(super) fn run<T: Copy + Send + Sync>(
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
pub(super) fn merge_reports(a: Option<GemmBackend>, b: Option<GemmBackend>) -> Option<GemmBackend> {
    match (a, b) {
        (None, report) | (report, None) => report,
        (Some(a), Some(b)) if a == b => Some(a),
        _ => Some(GemmBackend::Portable),
    }
}

#[cfg(any(feature = "threading", feature = "sme2-gemm"))]
#[inline]
pub(super) fn operand_rows<T>(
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

#[cfg(feature = "threading")]
impl GemmWorkspace {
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
        let builder = rayon::ThreadPoolBuilder::new().num_threads(threads);
        #[cfg(all(feature = "x86", target_arch = "x86_64", target_os = "linux"))]
        let builder = if let Some(nodes) = self
            .x86
            .as_ref()
            .and_then(|_| blas_rust_x86::numa::Nodes::detect())
        {
            builder.start_handler(move |i| nodes.place_worker(i))
        } else {
            builder
        };
        let pool = builder.build()?;
        let workers = (0..threads)
            .map(|_| Self {
                #[cfg(feature = "sme")]
                sme: self.sme.as_ref().map(SmeGemm::worker),
                #[cfg(all(feature = "x86", target_arch = "x86_64"))]
                x86: self.x86.as_ref().map(crate::backend::x86::X86::worker),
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
}

#[cfg(all(test, feature = "threading"))]
mod tests {
    use super::{merge_reports, GemmBackend, RowPlan};
    use crate::ops::GemmSize;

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
