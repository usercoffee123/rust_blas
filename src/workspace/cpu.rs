//! Built-in CPU dispatch and acceleration hooks for blocked operations.

#[cfg(feature = "sme2-gemm")]
use super::parallel::{merge_reports, operand_rows};
use super::GemmWorkspace;
#[cfg(feature = "threading")]
use crate::backend::RowPlan;
#[cfg(feature = "sme")]
use crate::backend::{sme::SmeGemm, GemmCall, KernelBackend};
use crate::{
    level3::gemm_checked, ops::GemmSize, GemmBackend, GemmOptions, GemvOptions, MatrixMut,
    MatrixRef, MatrixScalar,
};

#[cfg(feature = "sme2-gemm")]
macro_rules! complex_workspace {
    ($method:ident, $kernel:ident, $rank:ident, $scalar:ty) => {
        pub(crate) fn $method(
            &mut self,
            size: GemmSize,
            a: MatrixRef<'_, $scalar>,
            b: MatrixRef<'_, $scalar>,
            out: &mut MatrixMut<'_, $scalar>,
            options: GemmOptions<$scalar>,
        ) -> bool {
            self.sme.as_mut().is_some_and(|sme| {
                sme.$kernel(GemmCall {
                    size,
                    a,
                    b,
                    out: out.reborrow(),
                    options,
                })
            })
        }

        pub(crate) fn $rank(
            &mut self,
            a: MatrixRef<'_, $scalar>,
            out: &mut MatrixMut<'_, $scalar>,
            options: crate::ops::RankKOptions<$scalar>,
        ) -> bool {
            self.sme
                .as_mut()
                .is_some_and(|sme| sme.$rank(a, out, options))
        }
    };
}

impl GemmWorkspace {
    pub(super) fn try_builtin_gemv<T: MatrixScalar>(
        &mut self,
        a: MatrixRef<'_, T>,
        x: &[T],
        y: &mut [T],
        options: GemvOptions<T>,
    ) -> bool {
        #[cfg(feature = "sme2-gemv")]
        return self
            .sme
            .as_mut()
            .is_some_and(|sme| crate::backend::try_gemv(sme, a, x, y, options));
        #[cfg(not(feature = "sme2-gemv"))]
        {
            let _ = (a, x, y, options);
            false
        }
    }

    pub(crate) fn uses_x86(&self) -> bool {
        #[cfg(all(feature = "x86", target_arch = "x86_64"))]
        return self.x86.is_some();
        #[cfg(not(all(feature = "x86", target_arch = "x86_64")))]
        false
    }

    pub(crate) fn prefers_wide_f64_panels(&self) -> bool {
        #[cfg(feature = "sme2-gemm")]
        if self.sme.as_ref().is_some_and(SmeGemm::has_f64_sme) {
            return true;
        }
        self.uses_x86()
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_s_rank_k(
        &mut self,
        a: MatrixRef<'_, f32>,
        out: &mut MatrixMut<'_, f32>,
        options: crate::ops::RankKOptions<f32>,
    ) -> bool {
        self.sme
            .as_mut()
            .is_some_and(|sme| sme.try_s_rank_k(a, out, options))
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_s_trmm(
        &mut self,
        a: MatrixRef<'_, f32>,
        upper: bool,
        diagonal: crate::Diagonal,
        b: &mut MatrixMut<'_, f32>,
    ) -> bool {
        self.backend.is_none()
            && self
                .sme
                .as_mut()
                .is_some_and(|sme| sme.try_s_trmm(a, upper, diagonal, b))
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_d_narrow_solve(
        &mut self,
        a: MatrixRef<'_, f64>,
        diagonal: crate::Diagonal,
        b: &mut MatrixMut<'_, f64>,
        upper: bool,
    ) -> bool {
        self.sme
            .as_mut()
            .is_some_and(|sme| sme.try_narrow_solve(a, diagonal, b, upper))
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_d_upper_solve(
        &mut self,
        a: MatrixRef<'_, f64>,
        diagonal: crate::Diagonal,
        b: &mut MatrixMut<'_, f64>,
    ) -> bool {
        // Registered backends still own the rectangular update dispatch.
        self.backend.is_none()
            && self
                .sme
                .as_mut()
                .is_some_and(|sme| sme.try_upper_solve(a, diagonal, b))
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_d_lower_solve(
        &mut self,
        a: MatrixRef<'_, f64>,
        diagonal: crate::Diagonal,
        b: &mut MatrixMut<'_, f64>,
        transposed: bool,
    ) -> bool {
        self.sme
            .as_mut()
            .is_some_and(|sme| sme.try_lower_solve(a, diagonal, b, transposed))
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_factor_lu_columns(
        &mut self,
        a: &mut MatrixMut<'_, f64>,
        pivots: &mut [usize],
        panel: &mut [f64],
    ) -> Option<usize> {
        self.sme.as_mut()?.try_factor_lu_columns(a, pivots, panel)
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_lu_packed(
        &mut self,
        diagonal: MatrixRef<'_, f64>,
        left: MatrixRef<'_, f64>,
        upper: &mut MatrixMut<'_, f64>,
        trailing: &mut MatrixMut<'_, f64>,
    ) -> bool {
        let Some(sme) = self.sme.as_mut() else {
            return false;
        };
        let (m, n) = trailing.shape();
        let k = left.cols();
        if !sme.has_f64_sme() || m < 64 || n < 128 || !(32..=512).contains(&k) {
            return false;
        }
        #[cfg(feature = "threading")]
        let serial = self.parallel.is_none();
        #[cfg(not(feature = "threading"))]
        let serial = true;
        if serial && self.backend.is_none() && !SmeGemm::lu_upper_fits(n, k) {
            return sme.try_lu_update_strips(diagonal, left, upper, trailing);
        }
        let size = GemmSize { m, n, k };
        // A configured pool uses packed U for updates that split across workers.
        #[cfg(feature = "threading")]
        let parallel_plan = if let Some(pool) = self.parallel.as_mut() {
            let Some(plan) = sme
                .plan_f64(size, pool.workers.len())
                .filter(|plan| plan.workers > 1)
            else {
                return false;
            };
            Some((pool, plan))
        } else {
            None
        };
        let Some(packed_rhs) = sme.solve_lu_upper_packed(diagonal, upper) else {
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
                    if worker.sme.as_mut().is_some_and(|sme| {
                        sme.try_lu_subtract_packed(a, b, &mut out, Some(packed_rhs))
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
        if !sme.try_lu_subtract_packed(left, upper.as_ref(), trailing, None) {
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
        self.sme
            .as_mut()
            .is_some_and(|sme| sme.try_d_rank_k(a, out, options))
    }

    #[cfg(feature = "sme2-gemm")]
    complex_workspace!(try_cgemm, gemm_c32, try_c_rank_k, crate::Complex32);
    #[cfg(feature = "sme2-gemm")]
    complex_workspace!(try_zgemm, gemm_c64, try_z_rank_k, crate::Complex64);

    /// Prefers an enabled native backend for eligible products.
    /// Falls back to portable Rust when native support is unavailable.
    #[inline]
    pub fn new() -> Self {
        Self {
            #[cfg(all(feature = "x86", target_arch = "x86_64"))]
            x86: crate::backend::x86::detect().map(crate::backend::x86::X86::new),
            ..Self::prefer_sme()
        }
    }

    /// Uses SME when available, with portable CPU fallback.
    pub fn prefer_sme() -> Self {
        Self {
            #[cfg(feature = "sme")]
            sme: SmeGemm::detect(),
            ..Self::portable()
        }
    }

    pub(crate) fn prefers_packed_level3(&self) -> bool {
        #[cfg(feature = "sme")]
        if self.sme.is_some() {
            return true;
        }
        self.uses_x86()
    }

    #[cfg(all(feature = "metal", feature = "sme"))]
    pub(crate) fn can_use_sme_f32(
        &self,
        a: &MatrixRef<'_, f32>,
        b: &MatrixRef<'_, f32>,
        out: &MatrixMut<'_, f32>,
        options: GemmOptions<f32>,
    ) -> bool {
        if self.sme.is_none() {
            return false;
        }
        let (size, _) = GemmSize::from_inputs(*a, *b, options.op_a, options.op_b);
        (options == GemmOptions::default() && SmeGemm::supports_f32_layout(a, b, out))
            || (options.alpha == 1.
                && options.beta == 0.
                && options.op_a != crate::Transpose::None
                && options.op_b != crate::Transpose::None
                && SmeGemm::supports_f32_transposed(size, a, b))
            || SmeGemm::supports_f32_staging(size, options)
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
                .sme
                .as_ref()
                .and_then(|sme| sme.plan_f32(size, &a, &b, &out, limit))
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
            if self.sme.as_mut().is_some_and(|sme| {
                sme.run_f32(
                    GemmCall {
                        size,
                        a,
                        b,
                        out: out.reborrow(),
                        options,
                    },
                    #[cfg(feature = "threading")]
                    self.parallel.as_ref().map(|p| &p.pool),
                )
            }) {
                return GemmBackend::Sme;
            }
            out
        };
        gemm_checked(size, a, b, out, options);
        GemmBackend::Portable
    }

    pub(crate) fn multiply_f32_checked(
        &mut self,
        size: GemmSize,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'_, f32>,
        out: MatrixMut<'_, f32>,
        options: GemmOptions<f32>,
    ) -> GemmBackend {
        #[cfg(feature = "sme")]
        let out = {
            let mut out = out;
            if self.sme.as_mut().is_some_and(|sme| {
                sme.gemm_f32(GemmCall {
                    size,
                    a,
                    b,
                    out: out.reborrow(),
                    options,
                })
            }) {
                return GemmBackend::Sme;
            }
            out
        };
        #[cfg(feature = "threading")]
        if let Some(pool) = &mut self.parallel {
            let plan = RowPlan::portable(size, pool.workers.len());
            if plan.workers > 1 && options.alpha != 0. {
                // The native backend already had the whole product. These
                // jobs only apply the portable kernel to disjoint outputs.
                return pool.run(a, b, out, options, plan, |_, a, b, out, options| {
                    gemm_checked(size.with_rows(out.rows()), a, b, out, options);
                    GemmBackend::Portable
                });
            }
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
                .sme
                .as_ref()
                .and_then(|sme| sme.plan_f64_multiply(size, limit, options))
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
            .sme
            .as_ref()
            .and_then(|sme| sme.f64_slab_rows(size, options))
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
            if self.sme.as_mut().is_some_and(|sme| {
                sme.gemm_f64(GemmCall {
                    size,
                    a,
                    b,
                    out: out.reborrow(),
                    options,
                })
            }) {
                return GemmBackend::Sme;
            }
            out
        };
        gemm_checked(size, a, b, out, options);
        GemmBackend::Portable
    }
}
