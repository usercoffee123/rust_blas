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
        let job_count = if self.workers[0].uses_x86() && out.cols() >= 512 {
            // The x86 kernel scans a packed depth panel for every strip of B.
            // Leave room for B and C in a 1 MiB L2. Use complete waves of
            // jobs to keep the last wave balanced, and cap repeated B packing.
            let depth = a.op_shape(options.op_a).1.clamp(1, 256);
            let rows_per_panel = (768 * 1024 / size_of::<T>().max(1) / depth).max(96);
            let waves = out.rows().div_ceil(workers).div_ceil(rows_per_panel);
            workers
                .saturating_mul(waves.min(4))
                .min(blocks)
                .max(workers)
        } else {
            workers
        };
        let (blocks_per_job, extra) = (blocks / job_count, blocks % job_count);
        let mut output = out;
        let mut jobs = Vec::with_capacity(job_count);
        let mut first = 0;
        for i in 0..job_count {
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
        // Scratch stays private to each worker. For large panels the queue
        // lock only protects taking the next disjoint output view.
        if job_count > workers {
            let queue = std::sync::Mutex::new(jobs.into_iter());
            return self.pool.install(|| {
                self.workers[..workers]
                    .par_iter_mut()
                    .map(|work| {
                        let mut report = None;
                        loop {
                            let next = queue.lock().unwrap().next();
                            let Some((ar, tile)) = next else { break };
                            let backend = kernel(work, ar, b, tile, options);
                            report = merge_reports(report, Some(backend));
                        }
                        report
                    })
                    .reduce(|| None, merge_reports)
                    .unwrap_or(GemmBackend::Portable)
            });
        }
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
    pub(crate) fn supports_row_jobs(&self) -> bool {
        self.backend.is_none() && self.num_threads().get() > 1
    }

    /// Run one disjoint output region per worker, with serial child
    /// workspaces so that their GEMM calls cannot spawn nested pools.
    pub(crate) fn run_row_jobs<T: Send>(
        &mut self,
        jobs: Vec<MatrixMut<'_, T>>,
        kernel: impl Fn(usize, &mut GemmWorkspace, MatrixMut<'_, T>) + Sync,
    ) {
        use rayon::prelude::*;
        assert!(self.supports_row_jobs());
        let parallel = self.parallel.as_mut().unwrap();
        assert_eq!(jobs.len(), parallel.workers.len());
        parallel.pool.install(|| {
            jobs.into_par_iter()
                .zip(parallel.workers.par_iter_mut())
                .enumerate()
                .for_each(|(i, (tile, work))| kernel(i, work, tile));
        });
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

    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    #[test]
    fn multiple_waves_cover_transposed_input_and_padded_output_once() {
        use crate::{GemmOptions, GemmWorkspace, MatrixMut, MatrixRef, Transpose};
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut ws = GemmWorkspace::new();
        if !ws.uses_x86() {
            return;
        }
        ws.set_num_threads(2_usize.try_into().unwrap()).unwrap();
        let (m, n, k) = (779, 513, 256);
        let a: Vec<_> = (0..k * m).map(|i| (i % m) as f64).collect();
        let b = vec![0.; k * n];
        let mut c = vec![0.; m * (n + 1) - 1];
        let calls = AtomicUsize::new(0);
        ws.parallel.as_mut().unwrap().run(
            MatrixRef::new(&a, k, m).unwrap(),
            MatrixRef::new(&b, k, n).unwrap(),
            MatrixMut::with_stride(&mut c, m, n, n + 1).unwrap(),
            GemmOptions {
                op_a: Transpose::Transpose,
                ..Default::default()
            },
            RowPlan {
                workers: 2,
                row_multiple: crate::backend::x86::MR,
            },
            |child, rows, _, mut out, _| {
                assert_eq!(child.num_threads().get(), 1);
                assert_eq!(rows.cols(), out.rows());
                calls.fetch_add(1, Ordering::Relaxed);
                for (i, &v) in rows.row(0).iter().enumerate() {
                    out[(i, 0)] += v + 1.;
                }
                GemmBackend::Portable
            },
        );
        assert_eq!(calls.load(Ordering::Relaxed), 4);
        for (i, row) in c.chunks(n + 1).enumerate() {
            assert_eq!(row[0], (i + 1) as f64);
            assert!(row[1..].iter().all(|&x| x == 0.));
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
