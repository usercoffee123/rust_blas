//! View-based dispatch and reusable scratch for repeated GEMM.

use crate::{
    ops::check_gemm, GemmOptions, MatrixMut, MatrixOutput, MatrixRef, MatrixScalar, OperationError,
};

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
    sme: Option<crate::sme::Sme>,
    #[cfg(feature = "sme")]
    a_scratch: Vec<f32>,
    #[cfg(feature = "sme")]
    b_scratch: Vec<f32>,
    #[cfg(feature = "sme2-gemm")]
    a_f64_scratch: Vec<f64>,
    #[cfg(feature = "sme2-gemm")]
    b_f64_scratch: Vec<f64>,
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
        options: crate::GemmOptions<T>,
        workers: usize,
        native: bool,
        kernel: impl Fn(
                &mut GemmWorkspace,
                MatrixRef<'_, T>,
                MatrixRef<'_, T>,
                MatrixMut<'_, T>,
                crate::GemmOptions<T>,
            ) -> Result<GemmBackend, OperationError>
            + Sync,
    ) -> Result<GemmBackend, OperationError> {
        use rayon::prelude::*;
        let rows = out.rows();
        let mut output = out;
        let mut jobs = Vec::with_capacity(workers);
        let mut first = 0;
        for i in 0..workers {
            // Only the last native shard needs an unaligned row tail.
            let align = if native { 32 } else { 1 };
            let blocks = rows.div_ceil(align);
            let end = ((i + 1) * (blocks / workers) + (i + 1).min(blocks % workers))
                .saturating_mul(align)
                .min(rows);
            let count = end - first;
            let (tile, rest) = output.into_split_rows(count);
            output = rest;
            jobs.push((operand_rows(a, options.op_a, first..end), tile));
            first += count;
        }
        // Scratch belongs to each job, not to a global lock or shared buffer.
        let all_sme = self.pool.install(|| {
            jobs.into_par_iter()
                .zip(self.workers[..workers].par_iter_mut())
                .map(|((ar, tile), work)| {
                    kernel(work, ar, b, tile, options).map(|backend| backend == GemmBackend::Sme)
                })
                .try_reduce(|| true, |a, b| Ok(a && b))
        })?;
        Ok(if all_sme {
            GemmBackend::Sme
        } else {
            GemmBackend::Portable
        })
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

#[cfg(feature = "threading")]
fn wide_f32_pipeline(m: usize, n: usize, k: usize) -> bool {
    m >= 512 && m < n && n >= 3072 && k >= 3072
}

#[cfg(feature = "threading")]
fn active_workers(m: usize, n: usize, k: usize, limit: usize, native: bool) -> usize {
    // Avoid dispatch and repeated RHS packing on short or low-work products.
    let work = m.saturating_mul(n).saturating_mul(k);
    // Native SME finishes the same shard much faster than the portable
    // kernel and its workers may share the hardware matrix engine.
    let work_per_worker = if native { 64 } else { 2 } * 1024 * 1024;
    // Very large native shards compete for one SME engine and duplicate
    // more panel traffic. Two workers were more stable than four on M4.
    let limit = if native && m.min(n).min(k) >= 2048 {
        limit.min(2)
    } else {
        limit
    };
    limit.min(m / 64).min(work / work_per_worker).max(1)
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
                sme: crate::sme::Sme::detect(),
                ..Self::default()
            }
        }
        #[cfg(not(feature = "sme"))]
        Self::portable()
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
                sme: self.sme.clone(),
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
        check_gemm(
            (a.rows(), a.cols()),
            (b.rows(), b.cols()),
            (out.rows(), out.cols()),
        )?;
        #[cfg(feature = "threading")]
        if let Some(pool) = &mut self.parallel {
            #[cfg(feature = "sme")]
            let native = self.sme.is_some()
                && a.row_stride() == a.cols()
                && b.row_stride() == b.cols()
                && out.row_stride() == out.cols();
            #[cfg(not(feature = "sme"))]
            let native = false;
            // For large FP32 matrices, the full-width grouped kernel
            // outperformed dividing work among multiple pool workers.
            let (m, n, k) = (a.rows(), b.cols(), a.cols());
            let limit = if native && (m.min(n).min(k) >= 2048 || wide_f32_pipeline(m, n, k)) {
                1
            } else if native && m >= 4096 && n >= 1024 && n < 2048 && k >= 3072 {
                pool.workers.len().min(2)
            } else {
                pool.workers.len()
            };
            let workers = active_workers(m, n, k, limit, native);
            if workers > 1 {
                return pool.run(
                    a,
                    b,
                    out,
                    crate::GemmOptions::default(),
                    workers,
                    native,
                    |ws, a, b, out, _| ws.multiply_into(a, b, out),
                );
            }
        }
        #[cfg(feature = "sme")]
        let out = {
            let mut out = out;
            let (m, n, k) = (a.rows(), b.cols(), a.cols());
            if m != 0 && n != 0 && k != 0 {
                if let (Some(sme), Some(a_data), Some(b_data), Some(c_data)) = (
                    &self.sme,
                    a.contiguous_data(),
                    b.contiguous_data(),
                    out.contiguous_data_mut(),
                ) {
                    let b_len = sme.recommended_b_scratch_len(m, n, k);
                    #[cfg(feature = "threading")]
                    if let Some(pool) = &self.parallel {
                        if (m.min(n).min(k) >= 3072 || wide_f32_pipeline(m, n, k))
                            && grow(&mut self.a_scratch, a_data.len())
                            && grow(&mut self.b_scratch, b_len * 2)
                            && sme
                                .try_mul_pipelined(
                                    m,
                                    n,
                                    k,
                                    a_data,
                                    b_data,
                                    c_data,
                                    &mut self.a_scratch[..a_data.len()],
                                    &mut self.b_scratch[..b_len * 2],
                                    &pool.pool,
                                    m >= 4096 && n >= 3072 && k >= 3072,
                                )
                                .unwrap_or(false)
                        {
                            return Ok(GemmBackend::Sme);
                        }
                    }
                    if grow(&mut self.a_scratch, a_data.len())
                        && grow(&mut self.b_scratch, b_len)
                        && sme
                            .mul_into_with_b_scratch(
                                m,
                                n,
                                k,
                                a_data,
                                b_data,
                                c_data,
                                &mut self.a_scratch[..a_data.len()],
                                &mut self.b_scratch[..b_len],
                            )
                            .is_ok()
                    {
                        return Ok(GemmBackend::Sme);
                    }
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
        check_gemm((m, k), (bk, n), (out.rows(), out.cols()))?;
        #[cfg(feature = "threading")]
        if let Some(pool) = &mut self.parallel {
            #[cfg(feature = "sme2-gemm")]
            let native = self
                .sme
                .as_ref()
                .is_some_and(crate::sme::Sme::supports_f64_gemm)
                && m.min(n).min(k) >= 32;
            #[cfg(not(feature = "sme2-gemm"))]
            let native = false;
            let workers = active_workers(m, n, k, pool.workers.len(), native);
            if workers > 1 && options.alpha != 0. {
                return pool.run(
                    a,
                    b,
                    out,
                    options,
                    workers,
                    native,
                    |ws, a, b, out, options| ws.multiply_f64_into_with(a, b, out, options),
                );
            }
        }
        #[cfg(feature = "sme2-gemm")]
        if options.alpha != 0.
            && m > 512
            && m.min(n).min(k) >= 32
            && m.saturating_mul(k) >= 1024 * 1024
            && self
                .sme
                .as_ref()
                .is_some_and(crate::sme::Sme::supports_f64_gemm)
        {
            // Keep each packed A slab within a few MiB instead of repeatedly
            // scanning the entire packed operand for each output column tile.
            let mut out = out;
            let mut all_sme = true;
            for start in (0..m).step_by(384) {
                let rows = (m - start).min(384);
                let (tile, rest) = out.into_split_rows(rows);
                out = rest;
                let ar = operand_rows(a, options.op_a, start..start + rows);
                all_sme &= self.multiply_f64_into_with(ar, b, tile, options)? == GemmBackend::Sme;
            }
            return Ok(if all_sme {
                GemmBackend::Sme
            } else {
                GemmBackend::Portable
            });
        }
        #[cfg(feature = "sme2-gemm")]
        let out = {
            use crate::Transpose;
            let mut out = out;
            if options.alpha != 0. && m.min(n).min(k) >= 32 {
                let ta = options.op_a != Transpose::None;
                let tb = options.op_b != Transpose::None;
                if let (Some(sme), Some(alen), Some(blen)) = (
                    self.sme.as_ref().filter(|sme| sme.supports_f64_gemm()),
                    m.checked_mul(k),
                    crate::sme::Sme::recommended_f64_b_scratch_len(n, k, b.row_stride(), tb),
                ) {
                    if grow(&mut self.a_f64_scratch, alen) && grow(&mut self.b_f64_scratch, blen) {
                        let ldc = out.row_stride();
                        if sme
                            .try_dgemm_strided(
                                m,
                                n,
                                k,
                                options.alpha,
                                a.backing_slice(),
                                b.backing_slice(),
                                options.beta,
                                out.backing_slice_mut(),
                                &mut self.a_f64_scratch[..alen],
                                &mut self.b_f64_scratch[..blen],
                                a.row_stride(),
                                b.row_stride(),
                                ldc,
                                ta,
                                tb,
                            )
                            .unwrap_or(false)
                        {
                            return Ok(GemmBackend::Sme);
                        }
                    }
                }
            }
            out
        };
        a.mul_mat_into_with(b, out, options)?;
        Ok(GemmBackend::Portable)
    }
}

#[cfg(feature = "sme")]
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
    use super::active_workers;

    #[test]
    fn worker_limits_respect_size_and_native_contention() {
        assert_eq!(active_workers(128, 128, 128, 4, false), 1);
        assert_eq!(active_workers(256, 256, 256, 4, true), 1);
        assert_eq!(active_workers(1024, 1024, 1024, 4, true), 4);
        assert_eq!(active_workers(2048, 2048, 2048, 4, false), 4);
        assert_eq!(active_workers(2048, 2048, 2048, 4, true), 2);
        assert_eq!(active_workers(2048, 2048, 2048, 1, true), 1);
    }
}
