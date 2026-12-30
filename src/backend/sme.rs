//! Apple SME dispatch policy and per-worker packing buffers.

#[cfg(feature = "sme2-gemm")]
mod complex;
#[cfg(feature = "sme2-gemv")]
mod gemv;

#[cfg(feature = "threading")]
use crate::backend::RowPlan;
use crate::backend::{GemmCall, KernelBackend};
use crate::sme::Sme;
use crate::{ops::GemmSize, MatrixMut, MatrixRef};
use crate::{GemmOptions, Transpose};

#[cfg(feature = "sme2-gemm")]
const MAX_F64_PRODUCT_ELEMENTS: usize = 4 * 1024 * 1024 / size_of::<f64>();

pub(crate) struct SmeGemm {
    sme: Sme,
    a_f32: Vec<f32>,
    b_f32: Vec<f32>,
    input_a_f32: Vec<f32>,
    input_b_f32: Vec<f32>,
    product_f32: Vec<f32>,
    #[cfg(feature = "sme2-gemm")]
    a_f64: Vec<f64>,
    #[cfg(feature = "sme2-gemm")]
    b_f64: Vec<f64>,
    #[cfg(feature = "sme2-gemm")]
    product_f64: Vec<f64>,
    #[cfg(feature = "sme2-gemm")]
    c32: Vec<f32>,
    #[cfg(feature = "sme2-gemm")]
    c64: Vec<f64>,
}

impl SmeGemm {
    pub(crate) fn detect() -> Option<Self> {
        Sme::detect().map(Self::with_handle)
    }

    fn with_handle(sme: Sme) -> Self {
        Self {
            sme,
            a_f32: Vec::new(),
            b_f32: Vec::new(),
            input_a_f32: Vec::new(),
            input_b_f32: Vec::new(),
            product_f32: Vec::new(),
            #[cfg(feature = "sme2-gemm")]
            a_f64: Vec::new(),
            #[cfg(feature = "sme2-gemm")]
            b_f64: Vec::new(),
            #[cfg(feature = "sme2-gemm")]
            product_f64: Vec::new(),
            #[cfg(feature = "sme2-gemm")]
            c32: Vec::new(),
            #[cfg(feature = "sme2-gemm")]
            c64: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn run_f32(
        &mut self,
        call: GemmCall<'_, f32>,
        #[cfg(feature = "threading")] pool: Option<&rayon::ThreadPool>,
    ) -> bool {
        let GemmCall {
            size,
            a,
            b,
            mut out,
            options,
        } = call;
        #[cfg(feature = "sme2-gemv")]
        if self.try_f32_row_product(size, a, b, &mut out, options) {
            return true;
        }
        if options == GemmOptions::default() {
            if self.try_f32(
                size,
                a,
                b,
                &mut out,
                #[cfg(feature = "threading")]
                pool,
            ) {
                return true;
            }
        } else if options.alpha == 1.
            && options.beta == 0.
            && options.op_a != Transpose::None
            && options.op_b != Transpose::None
            && self.try_f32_transposed(size, a, b, &mut out)
        {
            return true;
        }
        self.try_f32_staged(size, a, b, &mut out, options)
    }

    #[cfg(feature = "threading")]
    pub(crate) fn worker(&self) -> Self {
        // Reuse the detected capabilities, never the parent worker's buffers.
        Self::with_handle(self.sme.clone())
    }

    #[cfg(feature = "threading")]
    pub(crate) fn plan_f32(
        &self,
        size: GemmSize,
        a: &MatrixRef<'_, f32>,
        b: &MatrixRef<'_, f32>,
        out: &MatrixMut<'_, f32>,
        limit: usize,
    ) -> Option<RowPlan> {
        Self::supports_f32_layout(a, b, out).then(|| {
            // A blocked job can fill one SME engine. Splitting among workers
            // that fit on the same performance cluster duplicates RHS packing.
            let limit = if size.m.max(size.n) <= 3072
                && self
                    .sme
                    .blocked_f32_scratch_lengths(size.m, size.n, size.k)
                    .is_some()
                && (2..=self.sme.single_performance_cluster_cores()).contains(&limit)
            {
                1
            } else {
                limit
            };
            f32_workers(size, limit)
        })
    }

    #[cfg(any(feature = "threading", feature = "metal"))]
    #[inline]
    pub(crate) fn supports_f32_layout(
        a: &MatrixRef<'_, f32>,
        b: &MatrixRef<'_, f32>,
        out: &MatrixMut<'_, f32>,
    ) -> bool {
        a.row_stride() == a.cols() && b.row_stride() == b.cols() && out.row_stride() == out.cols()
    }

    pub(crate) fn supports_f32_transposed(
        size: GemmSize,
        a: &MatrixRef<'_, f32>,
        b: &MatrixRef<'_, f32>,
    ) -> bool {
        min_dim(size) >= 128 && a.row_stride() == a.cols() && b.row_stride() == b.cols()
    }

    #[cfg(feature = "sme2-gemv")]
    pub(crate) fn try_f32_row_product(
        &self,
        size: GemmSize,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'_, f32>,
        out: &mut MatrixMut<'_, f32>,
        options: GemmOptions<f32>,
    ) -> bool {
        if size.m != 1 || size.k == 0 || size.n == 0 || options.alpha == 0. {
            return false;
        }
        let x = if options.op_a == Transpose::None {
            a.row(0)
        } else if let Some(x) = a.contiguous_data() {
            x
        } else {
            return false;
        };
        self.sme
            .try_gemv_f32(
                b.rows(),
                b.cols(),
                b.row_stride(),
                options.alpha,
                b.backing_slice(),
                x,
                options.beta,
                out.row_mut(0),
                options.op_b == Transpose::None,
            )
            .unwrap_or(false)
    }

    /// Returns false without writing output when the SME kernel cannot run.
    #[inline]
    pub(crate) fn try_f32(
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

        if self.try_f32_blocked(size, a, b, c, false) {
            return true;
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

    fn try_f32_blocked(
        &mut self,
        size: GemmSize,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        accumulate: bool,
    ) -> bool {
        let GemmSize { m, n, k } = size;
        let Some((left, right)) = self.sme.blocked_f32_scratch_lengths(m, n, k) else {
            return false;
        };
        grow(&mut self.a_f32, left)
            && grow(&mut self.b_f32, right)
            && self
                .sme
                .try_sgemm_blocked(
                    m,
                    n,
                    k,
                    a,
                    b,
                    out,
                    &mut self.a_f32[..left],
                    &mut self.b_f32[..right],
                    accumulate,
                )
                .unwrap_or(false)
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_s_trmm(
        &mut self,
        a: MatrixRef<'_, f32>,
        upper: bool,
        diagonal: crate::Diagonal,
        b: &mut MatrixMut<'_, f32>,
    ) -> bool {
        let (m, n) = b.shape();
        if !(64..=128).contains(&m)
            || !(32..=128).contains(&n)
            || !self.sme.supports_f32_packed_rhs()
        {
            return false;
        }
        // The dense kernel includes products with the structural zeros. Use
        // bounded finite inputs so those entries cannot contaminate a sum.
        let bound = (f32::MAX / (2. * m as f32)).sqrt();
        let bounded = |row: &[f32]| row.iter().fold(true, |ok, &x| ok & (x.abs() <= bound));
        if !grow(&mut self.input_a_f32, m * m) {
            return false;
        }
        let unit = usize::from(diagonal == crate::Diagonal::Unit);
        let left = &mut self.input_a_f32[..m * m];
        for (i, row) in left.chunks_exact_mut(m).enumerate() {
            let active = if upper { i + unit..m } else { 0..i + 1 - unit };
            let source = &a.row(i)[active.clone()];
            if !bounded(source) || !bounded(b.row(i)) {
                return false;
            }
            row.fill(0.);
            row[active].copy_from_slice(source);
            if unit != 0 {
                row[i] = 1.;
            }
        }
        let Some(right) = stage_f32(b.as_ref(), Transpose::None, &mut self.input_b_f32) else {
            return false;
        };
        let rhs_len = self.sme.recommended_b_scratch_len(m, n, m);
        if !grow(&mut self.a_f32, m * m)
            || !grow(&mut self.b_f32, rhs_len)
            || !grow(&mut self.product_f32, m * n)
        {
            return false;
        }
        let product = &mut self.product_f32[..m * n];
        if self
            .sme
            .mul_into_with_b_scratch(
                m,
                n,
                m,
                left,
                right,
                product,
                &mut self.a_f32[..m * m],
                &mut self.b_f32[..rhs_len],
            )
            .is_err()
        {
            return false;
        }
        for (i, row) in product.chunks_exact(n).enumerate() {
            b.row_mut(i).copy_from_slice(row);
        }
        true
    }

    pub(crate) fn try_f32_transposed(
        &mut self,
        size: GemmSize,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'_, f32>,
        out: &mut MatrixMut<'_, f32>,
    ) -> bool {
        // Compute (A^T B^T)^T = BA. Vertical stores from ZA transpose the
        // product into its final layout without an intermediate output buffer.
        if !Self::supports_f32_transposed(size, &a, &b) {
            return false;
        }
        let (Some(a), Some(b)) = (a.contiguous_data(), b.contiguous_data()) else {
            return false;
        };
        let GemmSize { m, n, k } = size;
        let ldc = out.row_stride();
        grow(&mut self.a_f32, b.len())
            && self
                .sme
                .mul_into_transposed_output(
                    n,
                    m,
                    k,
                    b,
                    a,
                    out.backing_slice_mut(),
                    ldc,
                    &mut self.a_f32[..b.len()],
                )
                .is_ok()
    }

    pub(crate) fn supports_f32_staging(size: GemmSize, options: GemmOptions<f32>) -> bool {
        // The packed operands may be deeper than the output. Bound output
        // scratch independently so a deep product can still use SME.
        const MAX_INPUT_ELEMENTS: usize = 8 * 1024 * 1024;
        const MAX_PRODUCT_ELEMENTS: usize = 4 * 1024 * 1024;
        let GemmSize { m, n, k } = size;
        (min_dim(size) >= 128
            || (m.min(n) >= 128 && k == 64 && options.alpha == -1. && options.beta == 1.))
            && m.saturating_mul(k).max(n.saturating_mul(k)) <= MAX_INPUT_ELEMENTS
            && m.saturating_mul(n) <= MAX_PRODUCT_ELEMENTS
            && options.alpha != 0.
            && options.alpha.is_finite()
            && options.beta.is_finite()
    }

    pub(crate) fn try_f32_staged(
        &mut self,
        size: GemmSize,
        a: MatrixRef<'_, f32>,
        b: MatrixRef<'_, f32>,
        out: &mut MatrixMut<'_, f32>,
        options: GemmOptions<f32>,
    ) -> bool {
        if options.op_a == Transpose::None
            && options.op_b == Transpose::None
            && options.alpha == 1.
            && options.beta == 1.
            && a.contiguous_data()
                .zip(b.contiguous_data())
                .zip(out.contiguous_data_mut())
                .is_some_and(|((a, b), c)| self.try_f32_blocked(size, a, b, c, true))
        {
            return true;
        }
        if !Self::supports_f32_staging(size, options) {
            return false;
        }
        let GemmSize { m, n, k } = size;
        let pack_rhs = options.op_b != Transpose::None
            && n > 256
            && m % 32 == 0
            && n % 32 == 0
            && m.min(k) >= 256
            && self.sme.supports_f32_packed_rhs();
        let b_len = if pack_rhs {
            n * k
        } else {
            self.sme.recommended_b_scratch_len(m, n, k)
        };
        if !grow(&mut self.a_f32, m * k) || !grow(&mut self.b_f32, b_len) {
            return false;
        }
        let staged_rhs = if pack_rhs {
            None
        } else {
            let Some(b) = stage_f32(b, options.op_b, &mut self.input_b_f32) else {
                return false;
            };
            Some(b)
        };
        let mut multiply = |c| {
            // Keep the compact and narrow kernels available for small outputs.
            if n <= 256 {
                let Some(a) = stage_f32(a, options.op_a, &mut self.input_a_f32) else {
                    return false;
                };
                return self
                    .sme
                    .mul_into_with_b_scratch(
                        m,
                        n,
                        k,
                        a,
                        staged_rhs.expect("narrow RHS is staged"),
                        c,
                        &mut self.a_f32[..m * k],
                        &mut self.b_f32[..b_len],
                    )
                    .is_ok();
            }
            let Ok(packed) = self.sme.pack_a_strided(
                m,
                k,
                a.row_stride(),
                a.backing_slice(),
                options.op_a != Transpose::None,
                &mut self.a_f32[..m * k],
            ) else {
                return false;
            };
            if let Some(rhs) = staged_rhs {
                self.sme
                    .mul_packed_into_with_b_scratch(n, &packed, rhs, c, &mut self.b_f32[..b_len])
                    .is_ok()
            } else {
                self.sme
                    .pack_a_strided(
                        n,
                        k,
                        b.row_stride(),
                        b.backing_slice(),
                        false,
                        &mut self.b_f32[..b_len],
                    )
                    .is_ok_and(|rhs| self.sme.try_mul_f32_packed_rhs(&packed, &rhs, c))
            }
        };
        if options.alpha == 1. && options.beta == 0. {
            if let Some(c) = out.contiguous_data_mut() {
                return multiply(c);
            }
        }
        if !grow(&mut self.product_f32, m * n) || !multiply(&mut self.product_f32[..m * n]) {
            return false;
        }
        for (i, products) in self.product_f32[..m * n].chunks_exact(n).enumerate() {
            let row = out.row_mut(i);
            if options.beta == 0. {
                for (out, &product) in row.iter_mut().zip(products) {
                    *out = options.alpha * product;
                }
            } else {
                for (out, &product) in row.iter_mut().zip(products) {
                    *out = options.alpha * product + options.beta * *out;
                }
            }
        }
        true
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_s_rank_k(
        &mut self,
        a: MatrixRef<'_, f32>,
        out: &mut MatrixMut<'_, f32>,
        options: crate::ops::RankKOptions<f32>,
    ) -> bool {
        let (n, k) = a.op_shape(options.op);
        if n < 64
            || k < 48
            || options.alpha == 0.
            || !options.alpha.is_finite()
            || !options.beta.is_finite()
            || !self.sme.supports_cgemm()
        {
            return false;
        }
        let Some(padded) = n.checked_next_multiple_of(32) else {
            return false;
        };
        const MAX_ELEMENTS: usize = 4 * 1024 * 1024;
        let (Some(packed_len), Some(product_len)) = (
            padded.checked_mul(k).filter(|&len| len <= MAX_ELEMENTS),
            padded
                .checked_mul(padded)
                .filter(|&len| len <= MAX_ELEMENTS),
        ) else {
            return false;
        };
        let Some(a) = stage_f32(a, options.op, &mut self.input_a_f32) else {
            return false;
        };
        let bound = (f32::MAX / (2. * k as f32)).sqrt();
        if !a.iter().fold(true, |within, x| within & (x.abs() <= bound))
            || !grow(&mut self.a_f32, packed_len)
            || !grow(&mut self.product_f32, product_len)
        {
            return false;
        }
        let product = &mut self.product_f32[..product_len];
        if !self
            .sme
            .try_ssyrk(
                n,
                k,
                a,
                &mut self.a_f32[..packed_len],
                product,
                options.triangle == crate::Triangle::Upper,
            )
            .unwrap_or(false)
        {
            return false;
        }
        copy_rank_triangle(out, product, padded, options);
        true
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_narrow_solve(
        &mut self,
        a: MatrixRef<'_, f64>,
        diagonal: crate::Diagonal,
        b: &mut MatrixMut<'_, f64>,
        upper: bool,
    ) -> bool {
        let (m, n) = b.shape();
        let Some(left) = m.checked_mul(8) else {
            return false;
        };
        if !self.has_f64_sme() || !grow(&mut self.a_f64, left) {
            return false;
        }
        let ldb = b.row_stride();
        self.sme
            .try_dtrsm_narrow(
                m,
                n,
                a.backing_slice(),
                a.row_stride(),
                b.backing_slice_mut(),
                ldb,
                &mut self.a_f64[..left],
                diagonal == crate::Diagonal::Unit,
                upper,
            )
            .unwrap_or(false)
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_upper_solve(
        &mut self,
        a: MatrixRef<'_, f64>,
        diagonal: crate::Diagonal,
        b: &mut MatrixMut<'_, f64>,
    ) -> bool {
        let (m, n) = b.shape();
        let Some((left, right)) = self.sme.upper_trsm_scratch_lengths(m, n) else {
            return false;
        };
        let ldb = b.row_stride();
        a.shape() == (m, m)
            && grow(&mut self.a_f64, left)
            && grow(&mut self.b_f64, right)
            && self
                .sme
                .try_dtrsm_upper(
                    m,
                    n,
                    a.backing_slice(),
                    a.row_stride(),
                    b.backing_slice_mut(),
                    ldb,
                    &mut self.a_f64[..left],
                    &mut self.b_f64[..right],
                    diagonal == crate::Diagonal::Unit,
                )
                .unwrap_or(false)
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_lower_solve(
        &mut self,
        a: MatrixRef<'_, f64>,
        diagonal: crate::Diagonal,
        b: &mut MatrixMut<'_, f64>,
        transposed: bool,
    ) -> bool {
        let m = a.rows();
        let (rows, n) = if transposed {
            (b.cols(), b.rows())
        } else {
            b.shape()
        };
        if !(32..=512).contains(&m) || a.cols() != m || rows != m || n < 128 || !self.has_f64_sme()
        {
            return false;
        }
        let left = m.div_ceil(8) * 8 * m;
        let right = m * 64;
        let ldb = b.row_stride();
        grow(&mut self.a_f64, left)
            && grow(&mut self.b_f64, right)
            && self
                .sme
                .try_dtrsm_lower(
                    m,
                    n,
                    a.backing_slice(),
                    a.row_stride(),
                    b.backing_slice_mut(),
                    ldb,
                    &mut self.a_f64[..left],
                    &mut self.b_f64[..right],
                    diagonal == crate::Diagonal::Unit,
                    transposed,
                )
                .unwrap_or(false)
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_factor_lu_columns(
        &mut self,
        a: &mut MatrixMut<'_, f64>,
        pivots: &mut [usize],
        panel: &mut [f64],
    ) -> Option<usize> {
        let (rows, cols) = a.shape();
        let len = rows.checked_mul(cols)?;
        if !self.has_f64_sme() || !grow(&mut self.b_f64, len) {
            return None;
        }
        let stride = a.row_stride();
        self.sme.factor_lu_columns(
            rows,
            cols,
            a.backing_slice_mut(),
            stride,
            &mut self.b_f64,
            panel,
            pivots,
        )
    }

    #[cfg(feature = "sme2-gemm")]
    fn bounded_lu_rhs_len(cols: usize, depth: usize) -> Option<usize> {
        const MAX_PACKED_ELEMENTS: usize = 16 * 1024 * 1024 / size_of::<f64>();
        Sme::packed_lu_rhs_len(cols, depth).filter(|&len| len <= MAX_PACKED_ELEMENTS)
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn lu_upper_fits(cols: usize, depth: usize) -> bool {
        Self::bounded_lu_rhs_len(cols, depth).is_some()
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_lu_update_strips(
        &mut self,
        diagonal: MatrixRef<'_, f64>,
        left: MatrixRef<'_, f64>,
        upper: &mut MatrixMut<'_, f64>,
        trailing: &mut MatrixMut<'_, f64>,
    ) -> bool {
        const STRIP_COLS: usize = 2048;
        let (m, n) = trailing.shape();
        let k = left.cols();
        let diagonal_len = k.div_ceil(8) * 8 * k;
        let Some(left_len) = Sme::packed_lu_left_len(m, k) else {
            return false;
        };
        let Some(right_len) = Self::bounded_lu_rhs_len(n.min(STRIP_COLS), k) else {
            return false;
        };
        let ldu = upper.row_stride();
        let ldc = trailing.row_stride();
        grow(&mut self.product_f64, diagonal_len)
            && grow(&mut self.a_f64, left_len)
            && grow(&mut self.b_f64, right_len)
            && self
                .sme
                .try_lu_update_strips(
                    m,
                    n,
                    k,
                    diagonal.backing_slice(),
                    diagonal.row_stride(),
                    left.backing_slice(),
                    left.row_stride(),
                    upper.backing_slice_mut(),
                    ldu,
                    trailing.backing_slice_mut(),
                    ldc,
                    &mut self.product_f64[..diagonal_len],
                    &mut self.a_f64[..left_len],
                    &mut self.b_f64[..right_len],
                    STRIP_COLS,
                )
                .unwrap_or(false)
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn solve_lu_upper_packed(
        &mut self,
        diagonal: MatrixRef<'_, f64>,
        upper: &mut MatrixMut<'_, f64>,
    ) -> Option<&[f64]> {
        let (k, n) = upper.shape();
        let rhs_len = Self::bounded_lu_rhs_len(n, k)?;
        let diagonal_len = k.div_ceil(8) * 8 * k;
        let ldu = upper.row_stride();
        if !grow(&mut self.a_f64, diagonal_len)
            || !grow(&mut self.b_f64, rhs_len)
            || !self
                .sme
                .try_lu_solve_packed(
                    k,
                    n,
                    diagonal.backing_slice(),
                    diagonal.row_stride(),
                    upper.backing_slice_mut(),
                    ldu,
                    &mut self.a_f64[..diagonal_len],
                    &mut self.b_f64[..rhs_len],
                )
                .unwrap_or(false)
        {
            return None;
        }
        Some(&self.b_f64[..rhs_len])
    }

    // With no shared panel, consume the strips retained by the preceding
    // solve on this workspace.
    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_lu_subtract_packed(
        &mut self,
        left: MatrixRef<'_, f64>,
        upper: MatrixRef<'_, f64>,
        out: &mut MatrixMut<'_, f64>,
        packed_rhs: Option<&[f64]>,
    ) -> bool {
        let (m, n) = out.shape();
        let k = left.cols();
        let Some(left_len) = Sme::packed_lu_left_len(m, k) else {
            return false;
        };
        let ldc = out.row_stride();
        grow(&mut self.a_f64, left_len)
            && self
                .sme
                .try_lu_subtract_packed(
                    m,
                    n,
                    k,
                    left.backing_slice(),
                    left.row_stride(),
                    upper.backing_slice(),
                    upper.row_stride(),
                    out.backing_slice_mut(),
                    ldc,
                    &mut self.a_f64[..left_len],
                    packed_rhs.unwrap_or(&self.b_f64),
                )
                .unwrap_or(false)
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn try_d_rank_k(
        &mut self,
        a: MatrixRef<'_, f64>,
        out: &mut MatrixMut<'_, f64>,
        options: crate::ops::RankKOptions<f64>,
    ) -> bool {
        let (n, k) = a.op_shape(options.op);
        let size = GemmSize { m: n, n, k };
        let packed_update = n >= 128
            && (64..=512).contains(&k)
            && options.op == Transpose::None
            && options.triangle == crate::Triangle::Lower
            && options.alpha == -1.
            && options.beta == 1.;
        if (!packed_update && n >= 128)
            || k > 1024
            || !self.supports_f64(size)
            || options.alpha == 0.
            || !options.alpha.is_finite()
            || !options.beta.is_finite()
        {
            return false;
        }
        let bound = (f64::MAX / (2. * k as f64)).sqrt();
        if (0..a.rows()).any(|i| {
            !a.row(i)
                .iter()
                .fold(true, |within, x| within & (x.abs() <= bound))
        }) {
            return false;
        }
        if packed_update {
            let Some(left) = n
                .div_ceil(8)
                .checked_mul(8)
                .and_then(|rows| rows.checked_mul(k))
            else {
                return false;
            };
            if !grow(&mut self.a_f64, left) {
                return false;
            }
            let one_panel = 64 * k;
            // Many row tiles reuse a slab, with at most 2 MiB of RHS scratch.
            let slab = if n >= 2048 { 512 * k } else { one_panel };
            let right = if grow(&mut self.b_f64, slab) {
                slab
            } else if slab > one_panel && grow(&mut self.b_f64, one_panel) {
                one_panel
            } else {
                return false;
            };
            let ldc = out.row_stride();
            return self
                .sme
                .try_dsyrk_lower_subtract(
                    n,
                    k,
                    a.backing_slice(),
                    a.row_stride(),
                    out.backing_slice_mut(),
                    ldc,
                    &mut self.a_f64[..left],
                    &mut self.b_f64[..right],
                )
                .unwrap_or(false);
        }
        if !grow(&mut self.product_f64, n * n) {
            return false;
        }
        let (op_a, op_b) = if options.op == Transpose::None {
            (Transpose::None, Transpose::Transpose)
        } else {
            (Transpose::Transpose, Transpose::None)
        };
        // An unscaled overwrite does not use the GEMM epilogue scratch.
        let mut product = std::mem::take(&mut self.product_f64);
        let mut temporary =
            MatrixMut::new(&mut product[..n * n], n, n).expect("rank product shape");
        let used = self.try_f64(
            size,
            a,
            a,
            &mut temporary,
            GemmOptions {
                op_a,
                op_b,
                ..GemmOptions::default()
            },
        );
        if used {
            copy_rank_triangle(out, &product[..n * n], n, options);
        }
        self.product_f64 = product;
        used
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn has_f64_sme(&self) -> bool {
        self.sme.supports_f64_gemm()
    }

    #[cfg(feature = "sme2-gemm")]
    fn supports_f64(&self, size: GemmSize) -> bool {
        self.has_f64_sme() && min_dim(size) >= 32
    }

    #[cfg(feature = "sme2-gemm")]
    fn use_blocked_f64(size: GemmSize, options: GemmOptions<f64>) -> bool {
        let GemmSize { m, n, k } = size;
        (m.min(n) >= 128 && k >= 3072 && options.alpha == 1. && options.beta == 0.)
            || (m >= 64
                && n >= 128
                && (32..=512).contains(&k)
                && (options.alpha == 1. || options.alpha == -1.)
                && options.beta == 1.)
    }

    #[cfg(all(feature = "sme2-gemm", feature = "threading"))]
    pub(crate) fn plan_f64(&self, size: GemmSize, limit: usize) -> Option<RowPlan> {
        self.supports_f64(size).then(|| sme_workers(size, limit))
    }

    #[cfg(all(feature = "sme2-gemm", feature = "threading"))]
    pub(crate) fn plan_f64_multiply(
        &self,
        size: GemmSize,
        limit: usize,
        options: GemmOptions<f64>,
    ) -> Option<RowPlan> {
        // Workers that share a performance-cluster SME unit duplicate
        // packing and compete for the same engine. Keep two row jobs for
        // large unscaled writes when the cap fits within that cluster.
        let limit = if min_dim(size) >= 1024
            && options.alpha == 1.
            && options.beta == 0.
            && options.op_a == Transpose::None
            && options.op_b == Transpose::None
            && (3..=self.sme.single_performance_cluster_cores()).contains(&limit)
        {
            2
        } else {
            limit
        };
        self.plan_f64(size, limit)
    }

    #[cfg(feature = "sme2-gemm")]
    pub(crate) fn f64_slab_rows(
        &self,
        size: GemmSize,
        options: GemmOptions<f64>,
    ) -> Option<(usize, bool)> {
        if options.alpha == 0. || !self.supports_f64(size) || Self::use_blocked_f64(size, options) {
            return None;
        }
        // Keep packed A within a few MiB rather than scanning the whole
        // operand for every output column tile.
        let rows = if size.m > 512 && size.m.saturating_mul(size.k) >= 1024 * 1024 {
            384
        } else {
            size.m
        };
        if options.beta != 0. {
            let limit = MAX_F64_PRODUCT_ELEMENTS / size.n;
            if rows > limit && limit >= 64 {
                // Give the driver two native-sized tiles to share a short
                // tail, rather than sending those last rows to portable GEMM.
                return Some((limit / 16 * 16, true));
            }
        }
        (rows < size.m).then_some((rows, false))
    }

    /// Returns false without writing output when the SME2 kernel cannot run.
    #[cfg(feature = "sme2-gemm")]
    #[inline]
    pub(crate) fn try_f64(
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
        if Self::use_blocked_f64(size, options) {
            let Some((alen, blen)) = Sme::blocked_f64_scratch_lengths(m, n, k, tb) else {
                return false;
            };
            if !grow(&mut self.a_f64, alen) || !grow(&mut self.b_f64, blen) {
                return false;
            }
            let ldc = out.row_stride();
            return self
                .sme
                .try_dgemm_blocked(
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
                .unwrap_or(false);
        }
        let (Some(alen), Some(blen)) = (
            m.checked_mul(k),
            Sme::recommended_f64_b_scratch_len(n, k, b.row_stride(), tb),
        ) else {
            return false;
        };
        if !grow(&mut self.a_f64, alen) || !grow(&mut self.b_f64, blen) {
            return false;
        }
        let sme = &self.sme;
        let a_scratch = &mut self.a_f64[..alen];
        let b_scratch = &mut self.b_f64[..blen];
        let mut run = |alpha, beta, c: &mut [f64], ldc| {
            sme.try_dgemm_strided(
                m,
                n,
                k,
                alpha,
                a.backing_slice(),
                b.backing_slice(),
                beta,
                c,
                a_scratch,
                b_scratch,
                a.row_stride(),
                b.row_stride(),
                ldc,
                ta,
                tb,
            )
            .unwrap_or(false)
        };
        let GemmOptions { alpha, beta, .. } = options;
        let ldc = out.row_stride();
        if beta == 0. {
            if alpha != 1. && m.saturating_mul(n) < 64 * 64 {
                return run(alpha, beta, out.backing_slice_mut(), ldc);
            }
            if !run(1., 0., out.backing_slice_mut(), ldc) {
                return false;
            }
            if alpha != 1. {
                for i in 0..m {
                    for x in out.row_mut(i) {
                        *x *= alpha;
                    }
                }
            }
            return true;
        }

        // Store the complete inner product directly from ZA, then scale and
        // add C outside streaming mode. Retain the in-kernel path for large
        // outputs or if the reusable temporary cannot be allocated.
        if let Some(len) = m
            .checked_mul(n)
            .filter(|&len| len <= MAX_F64_PRODUCT_ELEMENTS)
        {
            if grow(&mut self.product_f64, len) {
                let product = &mut self.product_f64[..len];
                if !run(1., 0., product, n) {
                    return false;
                }
                for (i, row) in product.chunks_exact(n).enumerate() {
                    for (c, &x) in out.row_mut(i).iter_mut().zip(row) {
                        *c = alpha * x + beta * *c;
                    }
                }
                return true;
            }
        }
        run(alpha, beta, out.backing_slice_mut(), ldc)
    }
}

impl KernelBackend for SmeGemm {
    fn name(&self) -> &'static str {
        "sme"
    }

    fn gemm_f32(&mut self, call: GemmCall<'_, f32>) -> bool {
        self.run_f32(
            call,
            #[cfg(feature = "threading")]
            None,
        )
    }

    #[cfg(feature = "sme2-gemm")]
    fn gemm_f64(&mut self, mut call: GemmCall<'_, f64>) -> bool {
        self.try_f64(call.size, call.a, call.b, &mut call.out, call.options)
    }

    #[cfg(feature = "sme2-gemm")]
    fn gemm_c32(&mut self, mut call: GemmCall<'_, crate::Complex32>) -> bool {
        self.try_cgemm(call.a, call.b, &mut call.out, call.options)
    }

    #[cfg(feature = "sme2-gemm")]
    fn gemm_c64(&mut self, mut call: GemmCall<'_, crate::Complex64>) -> bool {
        self.try_zgemm(call.a, call.b, &mut call.out, call.options)
    }

    #[cfg(feature = "sme2-gemv")]
    fn gemv_f32(&mut self, call: crate::backend::GemvCall<'_, f32>) -> bool {
        gemv::try_f32(&self.sme, call).unwrap_or(false)
    }

    #[cfg(feature = "sme2-gemv")]
    fn gemv_f64(&mut self, call: crate::backend::GemvCall<'_, f64>) -> bool {
        gemv::try_f64(&self.sme, call).unwrap_or(false)
    }
}

#[cfg(feature = "sme2-gemm")]
fn copy_rank_triangle<T: crate::MatrixScalar>(
    out: &mut MatrixMut<'_, T>,
    product: &[T],
    stride: usize,
    options: crate::ops::RankKOptions<T>,
) {
    let n = out.rows();
    for (i, source) in product.chunks_exact(stride).take(n).enumerate() {
        let range = crate::level3::triangle_columns(options.triangle, i, n);
        let source = &source[range.clone()];
        let target = &mut out.row_mut(i)[range];
        if options.beta == T::zero() {
            for (dst, &value) in target.iter_mut().zip(source) {
                *dst = options.alpha * value;
            }
        } else {
            for (dst, &value) in target.iter_mut().zip(source) {
                *dst = options.alpha * value + options.beta * *dst;
            }
        }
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

fn stage_f32<'a>(
    matrix: MatrixRef<'a, f32>,
    op: Transpose,
    buffer: &'a mut Vec<f32>,
) -> Option<&'a [f32]> {
    let (m, n) = matrix.shape();
    if op == Transpose::None {
        if let Some(data) = matrix.contiguous_data() {
            return Some(data);
        }
        if !grow(buffer, m * n) {
            return None;
        }
        for (i, row) in buffer[..m * n].chunks_exact_mut(n).enumerate() {
            row.copy_from_slice(matrix.row(i));
        }
    } else {
        if !grow(buffer, m * n) {
            return None;
        }
        const TILE: usize = 32;
        for first_col in (0..n).step_by(TILE) {
            let cols = (n - first_col).min(TILE);
            for first_row in (0..m).step_by(TILE) {
                let rows = (m - first_row).min(TILE);
                for i in first_row..first_row + rows {
                    let source = &matrix.row(i)[first_col..first_col + cols];
                    for (j, &value) in source.iter().enumerate() {
                        buffer[(first_col + j) * m + i] = value;
                    }
                }
            }
        }
    }
    Some(&buffer[..m * n])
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
