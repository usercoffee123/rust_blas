#![deny(unsafe_op_in_unsafe_fn)]
//! Opt-in, checked access to Arm SME matrix kernels.

#[cfg(feature = "sme2-gemm")]
mod lu;
mod packing;
mod transpose;
#[cfg(all(
    feature = "sme2-gemm",
    any(test, all(target_os = "macos", target_arch = "aarch64"))
))]
mod triangular;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
extern "C" {
    fn sme_f32_available() -> std::ffi::c_int;
    #[cfg(feature = "threading")]
    fn sme_single_performance_cluster_cores() -> std::ffi::c_int;
    fn sme_grouped_available() -> std::ffi::c_int;
    fn blas_rust_sme2_f32_available() -> std::ffi::c_int;
    fn blas_rust_sme2_sgemm_blocked(
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        a_scratch: *mut f32,
        b_scratch: *mut f32,
        accumulate: std::ffi::c_int,
        row_block: usize,
        col_block: usize,
        depth_block: usize,
    ) -> std::ffi::c_int;
    fn blas_rust_sme_narrow_f32(
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        packed: *mut f32,
    );
    fn blas_rust_sme_compact_f32(
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        scratch: *mut f32,
    ) -> std::ffi::c_int;
    fn blas_rust_sme2_sgemm_full_tiles(
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        start: usize,
        end: usize,
        packed_b: std::ffi::c_int,
    );
    fn blas_rust_sme2_sgemm_online_tiles(
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        panel: *mut f32,
        start: usize,
        end: usize,
    );
    fn sme_sgemm_run_group(
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        start: usize,
        end: usize,
    );
    fn sme_sgemm_transposed_output(
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
    );
    fn sme_sgemm(
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        edges_only: std::ffi::c_int,
    );
}

#[cfg(all(feature = "sme2-gemv", target_os = "macos", target_arch = "aarch64"))]
extern "C" {
    fn blas_sme2_f64_gemv_available() -> std::ffi::c_int;
    fn blas_rust_sme2_gemv_f32(
        m: usize,
        n: usize,
        stride: usize,
        alpha: f32,
        a: *const f32,
        x: *const f32,
        beta: f32,
        y: *mut f32,
        transpose: std::ffi::c_int,
    ) -> std::ffi::c_int;
    fn blas_sme2_f64_gemv(
        m: usize,
        n: usize,
        stride: usize,
        alpha: f64,
        a: *const f64,
        x: *const f64,
        beta: f64,
        y: *mut f64,
    ) -> std::ffi::c_int;
    fn blas_sme2_f64_gemv_notrans(
        m: usize,
        n: usize,
        stride: usize,
        alpha: f64,
        a: *const f64,
        x: *const f64,
        beta: f64,
        y: *mut f64,
    ) -> std::ffi::c_int;
}

#[cfg(all(feature = "sme2-gemm", target_os = "macos", target_arch = "aarch64"))]
extern "C" {
    fn blas_sme2_dgemm_available() -> std::ffi::c_int;
    fn blas_sme2_dtrsm_narrow(
        m: usize,
        n: usize,
        a: *const f64,
        lda: usize,
        b: *mut f64,
        ldb: usize,
        left: *mut f64,
        unit: std::ffi::c_int,
        upper: std::ffi::c_int,
    ) -> std::ffi::c_int;
    fn blas_sme2_dtrsm_lower(
        m: usize,
        n: usize,
        inverse: *const f64,
        b: *mut f64,
        ldb: usize,
        left: *const f64,
        right: *mut f64,
        transposed: std::ffi::c_int,
        retain_right: std::ffi::c_int,
    ) -> std::ffi::c_int;
    fn blas_sme2_dtrsm_upper(
        m: usize,
        n: usize,
        a: *const f64,
        lda: usize,
        b: *mut f64,
        ldb: usize,
        left: *mut f64,
        right: *mut f64,
        inverse: *const f64,
    ) -> std::ffi::c_int;
    fn blas_sme2_lu_subtract_packed(
        m: usize,
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
        apack: *mut f64,
        packed_rhs: *const f64,
        row_block: usize,
        col_block: usize,
    ) -> std::ffi::c_int;
    fn blas_sme2_lu_update_strips(
        m: usize,
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        l: *const f64,
        ldl: usize,
        u: *mut f64,
        ldu: usize,
        c: *mut f64,
        ldc: usize,
        diagonal: *mut f64,
        left: *mut f64,
        right: *mut f64,
        row_block: usize,
        strip_cols: usize,
    ) -> std::ffi::c_int;
    fn blas_sme2_dsyrk_lower_subtract(
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        c: *mut f64,
        ldc: usize,
        left: *mut f64,
        right: *mut f64,
        right_columns: usize,
    ) -> std::ffi::c_int;
    fn blas_rust_sme2_ssyrk_tiles(
        padded: usize,
        k: usize,
        packed: *const f32,
        product: *mut f32,
        upper: std::ffi::c_int,
    );
    fn blas_rust_cgemm_split(
        m: usize,
        n: usize,
        k: usize,
        ar: *const f32,
        ai: *const f32,
        b: *const f32,
        c: *mut f32,
    ) -> std::ffi::c_int;
    fn blas_rust_c_rank_k_split(
        n: usize,
        k: usize,
        ar: *const f32,
        ai: *const f32,
        c: *mut f32,
        upper: bool,
        adjoint: bool,
    ) -> std::ffi::c_int;
    fn blas_rust_zgemm_split(
        m: usize,
        n: usize,
        k: usize,
        ar: *const f64,
        ai: *const f64,
        b: *const f64,
        c: *mut f64,
    ) -> std::ffi::c_int;
    fn blas_rust_zgemm_wide_split(
        m: usize,
        n: usize,
        k: usize,
        ar: *const f64,
        ai: *const f64,
        b: *const f64,
        c: *mut f64,
    ) -> std::ffi::c_int;
    fn blas_rust_z_rank_k_split(
        n: usize,
        k: usize,
        ar: *const f64,
        ai: *const f64,
        c: *mut f64,
        upper: bool,
        adjoint: bool,
    ) -> std::ffi::c_int;
    fn blas_rust_sme_dgemm_small(
        m: usize,
        n: usize,
        k: usize,
        a: *const f64,
        b: *const f64,
        c: *mut f64,
        scratch: *mut f64,
        lda: usize,
        ldb: usize,
        ldc: usize,
    ) -> std::ffi::c_int;
    fn blas_sme2_dgemm_strided(
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        a: *const f64,
        b: *const f64,
        beta: f64,
        c: *mut f64,
        scratch: *mut f64,
        b_scratch: *mut f64,
        lda: usize,
        ldb: usize,
        ldc: usize,
        ta: std::ffi::c_int,
        tb: std::ffi::c_int,
        pack_b: std::ffi::c_int,
    ) -> std::ffi::c_int;
    fn blas_sme2_dgemm_blocked(
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        a: *const f64,
        b: *const f64,
        beta: f64,
        c: *mut f64,
        a_scratch: *mut f64,
        b_scratch: *mut f64,
        lda: usize,
        ldb: usize,
        ldc: usize,
        ta: std::ffi::c_int,
        tb: std::ffi::c_int,
        row_block: usize,
        col_block: usize,
        depth_block: usize,
    ) -> std::ffi::c_int;
}

/// An operand or scratch buffer does not match the requested dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapeMismatch;

impl std::fmt::Display for ShapeMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SME buffer lengths do not match dimensions")
    }
}
impl std::error::Error for ShapeMismatch {}

const TILE: usize = 32;
const GROUP_MIN: usize = 1536;
const DEFAULT_B_SCRATCH: usize = 2 * 1024 * 1024; // floats (8 MiB)
const MAX_GROUP_COLUMNS: usize = 1024;
fn blocked_f32_config(k: usize) -> (usize, usize, usize) {
    if k <= 2048 {
        // Complete each output tile in one depth pass. Narrower columns keep
        // the full-depth packed RHS within the cluster's shared L2 cache.
        (F32_BLOCK_ROWS, 768, 2048)
    } else {
        let blocks = k.div_ceil(1536);
        let depth = k.div_ceil(blocks).div_ceil(16) * 16;
        (256, 768, depth)
    }
}

const F32_BLOCK_ROWS: usize = 128;

#[cfg(feature = "sme2-gemm")]
const F64_BLOCK_ROWS: usize = 384;
#[cfg(feature = "sme2-gemm")]
const F64_BLOCK_COLS: usize = 1024;
#[cfg(feature = "sme2-gemm")]
const F64_BLOCK_DEPTH: usize = 1024;

#[cfg(feature = "sme2-gemm")]
fn matrix_fits(rows: usize, cols: usize, stride: usize, len: usize) -> bool {
    rows == 0
        || cols == 0
        || (stride >= cols
            && (rows - 1)
                .checked_mul(stride)
                .and_then(|i| i.checked_add(cols))
                .is_some_and(|end| end <= len))
}

/// A handle to the optional Arm SME backend.
#[derive(Clone)]
pub struct Sme {
    grouped: bool,
    f32_sme2: bool,
    #[cfg(feature = "sme2-gemm")]
    dgemm: bool,
    #[cfg(feature = "sme2-gemv")]
    gemv_f64: bool,
}

#[cfg(feature = "sme2-gemm")]
macro_rules! split_complex_gemm {
    ($name:ident, $real:ty, $native:ident, $supported:ident) => {
        /// Multiplies packed split-complex A panels by packed interleaved B panels.
        /// Operands must be finite and bounded to avoid intermediate overflow.
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            &self,
            m: usize,
            n: usize,
            k: usize,
            ar: &[$real],
            ai: &[$real],
            b: &[$real],
            c: &mut [$real],
        ) -> Result<bool, ShapeMismatch> {
            if m.checked_mul(k) != Some(ar.len())
                || ar.len() != ai.len()
                || n.checked_mul(k).and_then(|size| size.checked_mul(2)) != Some(b.len())
                || m.checked_mul(n).and_then(|size| size.checked_mul(2)) != Some(c.len())
            {
                return Err(ShapeMismatch);
            }
            if !self.$supported || m.min(n).min(k) == 0 {
                return Ok(false);
            }
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            {
                // SAFETY: All operand lengths and the required OS feature
                // have been checked. The mutable destination is disjoint.
                Ok(unsafe {
                    $native(
                        m,
                        n,
                        k,
                        ar.as_ptr(),
                        ai.as_ptr(),
                        b.as_ptr(),
                        c.as_mut_ptr(),
                    )
                } != 0)
            }
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            Ok(false)
        }
    };
}

#[cfg(feature = "sme2-gemm")]
macro_rules! split_complex_rank_k {
    ($name:ident, $real:ty, $native:ident, $supported:ident) => {
        /// Forms the selected triangle of a packed complex symmetric or
        /// Hermitian rank-k product. The packed components must be finite
        /// and bounded to avoid intermediate overflow.
        #[doc(hidden)]
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            &self,
            n: usize,
            k: usize,
            ar: &[$real],
            ai: &[$real],
            c: &mut [$real],
            _upper: bool,
            _adjoint: bool,
        ) -> Result<bool, ShapeMismatch> {
            if n.checked_mul(k) != Some(ar.len())
                || ar.len() != ai.len()
                || n.checked_mul(n).and_then(|size| size.checked_mul(2)) != Some(c.len())
            {
                return Err(ShapeMismatch);
            }
            if !self.$supported || n == 0 || k == 0 {
                return Ok(false);
            }
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            {
                // SAFETY: The packed operand and destination lengths and
                // the required CPU feature have been checked.
                Ok(unsafe {
                    $native(
                        n,
                        k,
                        ar.as_ptr(),
                        ai.as_ptr(),
                        c.as_mut_ptr(),
                        _upper,
                        _adjoint,
                    )
                } != 0)
            }
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            Ok(false)
        }
    };
}

impl Sme {
    #[cfg(feature = "sme2-gemm")]
    split_complex_gemm!(try_cgemm_split, f32, blas_rust_cgemm_split, f32_sme2);
    #[cfg(feature = "sme2-gemm")]
    split_complex_gemm!(try_zgemm_split, f64, blas_rust_zgemm_split, dgemm);
    #[cfg(feature = "sme2-gemm")]
    split_complex_gemm!(try_zgemm_wide_split, f64, blas_rust_zgemm_wide_split, dgemm);
    #[cfg(feature = "sme2-gemm")]
    split_complex_rank_k!(try_c_rank_k_split, f32, blas_rust_c_rank_k_split, f32_sme2);
    #[cfg(feature = "sme2-gemm")]
    split_complex_rank_k!(try_z_rank_k_split, f64, blas_rust_z_rank_k_split, dgemm);

    #[cfg(feature = "sme2-gemm")]
    pub fn supports_cgemm(&self) -> bool {
        self.f32_sme2
    }

    /// Computes triangular tiles of a symmetric product into padded scratch.
    #[doc(hidden)]
    #[cfg(feature = "sme2-gemm")]
    pub fn try_ssyrk(
        &self,
        n: usize,
        k: usize,
        a: &[f32],
        packed: &mut [f32],
        product: &mut [f32],
        _upper: bool,
    ) -> Result<bool, ShapeMismatch> {
        let padded = n.checked_next_multiple_of(TILE).ok_or(ShapeMismatch)?;
        if n.checked_mul(k) != Some(a.len())
            || padded.checked_mul(k) != Some(packed.len())
            || padded.checked_mul(padded) != Some(product.len())
        {
            return Err(ShapeMismatch);
        }
        if !self.f32_sme2 || n == 0 || k == 0 {
            return Ok(false);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // SAFETY: Detection established SME support. Recheck this thread's width.
            if unsafe { sme_grouped_available() } == 0 {
                return Ok(false);
            }
            packing::left(n, k, k, a, false, packed);
            // SAFETY: The exact lengths cover all full tiles, including the
            // zero-padded tail. The output cannot alias the packed operand.
            unsafe {
                blas_rust_sme2_ssyrk_tiles(
                    padded,
                    k,
                    packed.as_ptr(),
                    product.as_mut_ptr(),
                    _upper.into(),
                )
            }
            Ok(true)
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        Ok(false)
    }

    /// Returns a handle only if macOS reports SME support on this process's CPU.
    /// Always returns `None` on other targets.
    pub fn detect() -> Option<Self> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // SAFETY: This scalar function only queries an OS feature flag.
            if unsafe { sme_f32_available() } != 0 {
                // SAFETY: RD-SVL is available after the OS SME check.
                let grouped = unsafe { sme_grouped_available() } != 0;
                // SAFETY: This function only queries OS feature flags.
                #[cfg(feature = "sme2-gemv")]
                let gemv_f64 = unsafe { blas_sme2_f64_gemv_available() } != 0;
                return Some(Self {
                    grouped,
                    // SAFETY: The function only queries the OS feature flag.
                    f32_sme2: grouped && unsafe { blas_rust_sme2_f32_available() } != 0,
                    // SAFETY: This function only queries OS feature flags.
                    #[cfg(feature = "sme2-gemm")]
                    dgemm: unsafe { blas_sme2_dgemm_available() } != 0,
                    #[cfg(feature = "sme2-gemv")]
                    gemv_f64,
                });
            }
        }
        None
    }

    /// Whether macOS reports the SME2 and FP64 ZA instructions for GEMV.
    #[cfg(feature = "sme2-gemv")]
    pub fn supports_f64_gemv(&self) -> bool {
        self.gemv_f64
    }

    /// Uses the FP32 SME2 GEMV kernel when the layout and dimensions qualify.
    #[cfg(feature = "sme2-gemv")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemv_f32(
        &self,
        m: usize,
        n: usize,
        stride: usize,
        alpha: f32,
        a: &[f32],
        x: &[f32],
        beta: f32,
        y: &mut [f32],
        transpose: bool,
    ) -> Result<bool, ShapeMismatch> {
        let (out, inner) = if transpose { (n, m) } else { (m, n) };
        let fits = m == 0
            || n == 0
            || (stride >= n
                && (m - 1)
                    .checked_mul(stride)
                    .and_then(|offset| offset.checked_add(n))
                    .is_some_and(|len| len <= a.len()));
        if !fits || x.len() != inner || y.len() != out {
            return Err(ShapeMismatch);
        }
        if !self.f32_sme2 || m.min(n) < 64 || (!transpose && n < 96) || alpha == 0. {
            return Ok(false);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // SAFETY: The OS reported SME2 and the checked lengths cover the
            // inputs and disjoint output, including padded and partial rows.
            Ok(unsafe {
                blas_rust_sme2_gemv_f32(
                    m,
                    n,
                    stride,
                    alpha,
                    a.as_ptr(),
                    x.as_ptr(),
                    beta,
                    y.as_mut_ptr(),
                    transpose.into(),
                )
            } != 0)
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = beta;
            Ok(false)
        }
    }

    /// Tries y = alpha × A × x + beta × y for a row-major f64 matrix.
    ///
    /// Returns false without writing if the shape or hardware does not use
    /// the accelerated kernel. Stride is measured in elements and the last
    /// row need not have trailing padding. Fusing accumulation can round
    /// differently from the portable kernel.
    #[cfg(feature = "sme2-gemv")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemv(
        &self,
        m: usize,
        n: usize,
        stride: usize,
        alpha: f64,
        a: &[f64],
        x: &[f64],
        beta: f64,
        y: &mut [f64],
    ) -> Result<bool, ShapeMismatch> {
        self.try_gemv_impl(m, n, stride, alpha, a, x, beta, y, false)
    }

    /// Transposed counterpart of [`Self::try_gemv`] for y = alpha × Aᵀ × x + beta × y.
    #[cfg(feature = "sme2-gemv")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemv_transposed(
        &self,
        m: usize,
        n: usize,
        stride: usize,
        alpha: f64,
        a: &[f64],
        x: &[f64],
        beta: f64,
        y: &mut [f64],
    ) -> Result<bool, ShapeMismatch> {
        self.try_gemv_impl(m, n, stride, alpha, a, x, beta, y, true)
    }

    #[cfg(feature = "sme2-gemv")]
    #[allow(clippy::too_many_arguments)]
    fn try_gemv_impl(
        &self,
        m: usize,
        n: usize,
        stride: usize,
        alpha: f64,
        a: &[f64],
        x: &[f64],
        beta: f64,
        y: &mut [f64],
        transposed: bool,
    ) -> Result<bool, ShapeMismatch> {
        let (out, inner) = if transposed { (n, m) } else { (m, n) };
        if x.len() != inner || y.len() != out {
            return Err(ShapeMismatch);
        }
        if m == 0 || n == 0 {
            return Ok(false);
        }
        let required = (m - 1)
            .checked_mul(stride)
            .and_then(|offset| offset.checked_add(n));
        if stride < n || required.is_none_or(|len| len > a.len()) {
            return Err(ShapeMismatch);
        }
        // The native dot kernel needs enough work to amortize the
        // streaming-mode switch and horizontal reductions. The transpose
        // kernel scans each column panel separately, so keep its smaller
        // working-set cutoff.
        let (min_elements, max_elements) = if transposed {
            (4096, 4 * 1024 * 1024)
        } else {
            (8192, 16 * 1024 * 1024)
        };
        let elements = m.saturating_mul(n);
        if !self.gemv_f64
            || alpha == 0.
            || out < 16
            || (!transposed && inner < 96)
            || !(min_elements..=max_elements).contains(&elements)
        {
            return Ok(false);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let kernel = if transposed {
                blas_sme2_f64_gemv
            } else {
                blas_sme2_f64_gemv_notrans
            };
            // SAFETY: The OS reported SME2 and FP64 ZA support. The checked
            // lengths cover all rows, x, and y. Borrows keep y disjoint.
            // The native kernel checks its streaming width before accessing y.
            Ok(unsafe {
                kernel(
                    m,
                    n,
                    stride,
                    alpha,
                    a.as_ptr(),
                    x.as_ptr(),
                    beta,
                    y.as_mut_ptr(),
                )
            } != 0)
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = beta;
            Ok(false)
        }
    }

    /// Whether the optional FP64 ZA GEMM path is available.
    #[cfg(feature = "sme2-gemm")]
    pub fn supports_f64_gemm(&self) -> bool {
        self.dgemm
    }

    /// Tries a contiguous row-major FP64 GEMM. Returns false without changing
    /// C if the kernel cannot run. Scratch must be exactly m*k elements.
    #[cfg(feature = "sme2-gemm")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_dgemm(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        a: &[f64],
        b: &[f64],
        beta: f64,
        c: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<bool, ShapeMismatch> {
        self.try_dgemm_strided(
            m,
            n,
            k,
            alpha,
            a,
            b,
            beta,
            c,
            scratch,
            &mut [],
            k,
            n,
            n,
            false,
            false,
        )
    }

    /// Factors a narrow FP64 pivot panel. The returned index equals its width
    /// if every pivot is nonzero.
    #[cfg(feature = "sme2-gemm")]
    #[allow(clippy::too_many_arguments)]
    pub fn factor_lu_columns(
        &self,
        rows: usize,
        cols: usize,
        a: &mut [f64],
        stride: usize,
        columns: &mut [f64],
        panel: &mut [f64],
        pivots: &mut [usize],
    ) -> Option<usize> {
        let len = rows.checked_mul(cols)?;
        if !self.dgemm
            || cols != lu::WIDTH
            || rows < cols
            || pivots.len() != cols
            || !matrix_fits(rows, cols, stride, a.len())
            || columns.len() < len
            || panel.len() < len
        {
            return None;
        }
        Some(lu::factor(
            rows,
            a,
            stride,
            &mut columns[..len],
            &mut panel[..len],
            pivots,
        ))
    }

    /// Solves a triangular system with 9 to 16 right-hand sides in place.
    #[cfg(feature = "sme2-gemm")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_dtrsm_narrow(
        &self,
        m: usize,
        n: usize,
        a: &[f64],
        lda: usize,
        b: &mut [f64],
        ldb: usize,
        left: &mut [f64],
        unit: bool,
        upper: bool,
    ) -> Result<bool, ShapeMismatch> {
        if m == 0 || !(9..=16).contains(&n) || !self.dgemm {
            return Ok(false);
        }
        if !matrix_fits(m, m, lda, a.len())
            || !matrix_fits(m, n, ldb, b.len())
            || m.checked_mul(8).is_none_or(|len| len > left.len())
        {
            return Err(ShapeMismatch);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            if !unit && !triangular::narrow_supported(m, a, lda) {
                return Ok(false);
            }
            // SAFETY: Both matrix views fit their backing slices, including live
            // elements of partial tiles, and scratch is disjoint from both views.
            Ok(unsafe {
                blas_sme2_dtrsm_narrow(
                    m,
                    n,
                    a.as_ptr(),
                    lda,
                    b.as_mut_ptr(),
                    ldb,
                    left.as_mut_ptr(),
                    unit.into(),
                    upper.into(),
                )
            } != 0)
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = (unit, upper);
            Ok(false)
        }
    }

    /// Solves a lower triangular FP64 system in place.
    #[cfg(feature = "sme2-gemm")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_dtrsm_lower(
        &self,
        m: usize,
        n: usize,
        a: &[f64],
        lda: usize,
        b: &mut [f64],
        ldb: usize,
        left: &mut [f64],
        right: &mut [f64],
        unit: bool,
        transposed: bool,
    ) -> Result<bool, ShapeMismatch> {
        self.dtrsm_lower(m, n, a, lda, b, ldb, left, right, unit, transposed, false)
    }

    /// Returns the FP64 scratch lengths for a direct upper triangular solve.
    #[cfg(feature = "sme2-gemm")]
    pub fn upper_trsm_scratch_lengths(&self, m: usize, n: usize) -> Option<(usize, usize)> {
        if !(128..=1536).contains(&m) || n < 64 || !self.dgemm {
            return None;
        }
        let padded = m.div_ceil(8) * 8;
        Some((padded * (padded + 8) / 2, m * 64))
    }

    /// Solves an upper triangular FP64 system in place.
    #[cfg(feature = "sme2-gemm")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_dtrsm_upper(
        &self,
        m: usize,
        n: usize,
        a: &[f64],
        lda: usize,
        b: &mut [f64],
        ldb: usize,
        left: &mut [f64],
        right: &mut [f64],
        unit: bool,
    ) -> Result<bool, ShapeMismatch> {
        let Some((left_len, right_len)) = self.upper_trsm_scratch_lengths(m, n) else {
            return Ok(false);
        };
        if !matrix_fits(m, m, lda, a.len())
            || !matrix_fits(m, n, ldb, b.len())
            || left.len() < left_len
            || right.len() < right_len
        {
            return Err(ShapeMismatch);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let mut inverse = [0.; 1536];
            if !triangular::inverse_diagonal(a, lda, unit, true, &mut inverse[..m]) {
                return Ok(false);
            }
            triangular::pack_upper_diagonal(m, a, lda, left);
            // SAFETY: The checked lengths cover the strided views and packed
            // panels. All writable slices are disjoint.
            Ok(unsafe {
                blas_sme2_dtrsm_upper(
                    m,
                    n,
                    a.as_ptr(),
                    lda,
                    b.as_mut_ptr(),
                    ldb,
                    left.as_mut_ptr(),
                    right.as_mut_ptr(),
                    inverse.as_ptr(),
                )
            } != 0)
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = unit;
            Ok(false)
        }
    }

    /// Length in FP64 elements of the solved upper panel's packed strips.
    #[cfg(feature = "sme2-gemm")]
    pub fn packed_lu_rhs_len(cols: usize, depth: usize) -> Option<usize> {
        cols.div_ceil(64).checked_mul(64)?.checked_mul(depth)
    }

    /// Solves a unit-lower system in place and keeps the solved RHS packed.
    #[cfg(feature = "sme2-gemm")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_lu_solve_packed(
        &self,
        k: usize,
        n: usize,
        a: &[f64],
        lda: usize,
        b: &mut [f64],
        ldb: usize,
        left: &mut [f64],
        right: &mut [f64],
    ) -> Result<bool, ShapeMismatch> {
        self.dtrsm_lower(k, n, a, lda, b, ldb, left, right, true, false, true)
    }

    #[cfg(feature = "sme2-gemm")]
    #[allow(clippy::too_many_arguments)]
    fn dtrsm_lower(
        &self,
        m: usize,
        n: usize,
        a: &[f64],
        lda: usize,
        b: &mut [f64],
        ldb: usize,
        left: &mut [f64],
        right: &mut [f64],
        unit: bool,
        transposed: bool,
        retain_right: bool,
    ) -> Result<bool, ShapeMismatch> {
        if m == 0 || n == 0 || m > 512 || !self.dgemm {
            return Ok(false);
        }
        let rhs_len = if retain_right {
            Self::packed_lu_rhs_len(n, m).ok_or(ShapeMismatch)?
        } else {
            m * 64
        };
        let (rows, cols) = if transposed { (n, m) } else { (m, n) };
        if !matrix_fits(m, m, lda, a.len())
            || !matrix_fits(rows, cols, ldb, b.len())
            || m.div_ceil(8) * 8 * m > left.len()
            || rhs_len > right.len()
        {
            return Err(ShapeMismatch);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let mut inverse = [0.; 512];
            if !triangular::inverse_diagonal(a, lda, unit, false, &mut inverse[..m]) {
                return Ok(false);
            }
            triangular::pack_lower(m, a, lda, left);
            // SAFETY: The checked lengths cover every packed and strided access.
            // Output and scratch are disjoint and the OS enabled FP64 ZA.
            Ok(unsafe {
                blas_sme2_dtrsm_lower(
                    m,
                    n,
                    inverse.as_ptr(),
                    b.as_mut_ptr(),
                    ldb,
                    left.as_ptr(),
                    right.as_mut_ptr(),
                    transposed.into(),
                    retain_right.into(),
                )
            } != 0)
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = unit;
            Ok(false)
        }
    }

    /// Scratch length in FP64 elements for the left operand of a packed LU update.
    #[cfg(feature = "sme2-gemm")]
    pub fn packed_lu_left_len(rows: usize, depth: usize) -> Option<usize> {
        rows.min(F64_BLOCK_ROWS).checked_mul(depth)
    }

    /// Completes an LU unit-lower solve and its update in bounded column strips.
    #[cfg(feature = "sme2-gemm")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_lu_update_strips(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f64],
        lda: usize,
        l: &[f64],
        ldl: usize,
        u: &mut [f64],
        ldu: usize,
        c: &mut [f64],
        ldc: usize,
        diagonal: &mut [f64],
        left: &mut [f64],
        right: &mut [f64],
        strip_cols: usize,
    ) -> Result<bool, ShapeMismatch> {
        if m < 64 || n == 0 || !(32..=512).contains(&k) || !self.dgemm {
            return Ok(false);
        }
        if strip_cols == 0
            || strip_cols % 64 != 0
            || !matrix_fits(k, k, lda, a.len())
            || !matrix_fits(m, k, ldl, l.len())
            || !matrix_fits(k, n, ldu, u.len())
            || !matrix_fits(m, n, ldc, c.len())
            || diagonal.len() < k.div_ceil(8) * 8 * k
            || left.len() < Self::packed_lu_left_len(m, k).ok_or(ShapeMismatch)?
            || right.len() < Self::packed_lu_rhs_len(n.min(strip_cols), k).ok_or(ShapeMismatch)?
        {
            return Err(ShapeMismatch);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        // SAFETY: All strided operands and bounded packing buffers have been
        // checked. Mutable views and scratch are disjoint.
        return Ok(unsafe {
            blas_sme2_lu_update_strips(
                m,
                n,
                k,
                a.as_ptr(),
                lda,
                l.as_ptr(),
                ldl,
                u.as_mut_ptr(),
                ldu,
                c.as_mut_ptr(),
                ldc,
                diagonal.as_mut_ptr(),
                left.as_mut_ptr(),
                right.as_mut_ptr(),
                F64_BLOCK_ROWS,
                strip_cols,
            ) != 0
        });
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        Ok(false)
    }

    /// Subtracts a product using the packed RHS from the LU triangular solve.
    /// The solved strided RHS supplies the remainder tiles.
    #[cfg(feature = "sme2-gemm")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_lu_subtract_packed(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f64],
        lda: usize,
        b: &[f64],
        ldb: usize,
        c: &mut [f64],
        ldc: usize,
        scratch: &mut [f64],
        packed: &[f64],
    ) -> Result<bool, ShapeMismatch> {
        if m == 0 || n == 0 || k == 0 || k > 512 || !self.dgemm {
            return Ok(false);
        }
        if !matrix_fits(m, k, lda, a.len())
            || !matrix_fits(k, n, ldb, b.len())
            || !matrix_fits(m, n, ldc, c.len())
            || scratch.len() < Self::packed_lu_left_len(m, k).ok_or(ShapeMismatch)?
            || packed.len() < Self::packed_lu_rhs_len(n, k).ok_or(ShapeMismatch)?
        {
            return Err(ShapeMismatch);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        // SAFETY: The validated views cover the packed strips and strided remainder
        // tiles, and the mutable output and packing scratch are disjoint.
        return Ok(unsafe {
            blas_sme2_lu_subtract_packed(
                m,
                n,
                k,
                a.as_ptr(),
                lda,
                b.as_ptr(),
                ldb,
                c.as_mut_ptr(),
                ldc,
                scratch.as_mut_ptr(),
                packed.as_ptr(),
                F64_BLOCK_ROWS,
                F64_BLOCK_COLS,
            ) != 0
        });
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        Ok(false)
    }

    /// Subtracts `A A^T` from the stored lower triangle of `C`.
    /// `right` must hold at least `64 * k` elements. Up to eight such panels
    /// can be used to reuse packed input rows and output pages.
    #[cfg(feature = "sme2-gemm")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_dsyrk_lower_subtract(
        &self,
        n: usize,
        k: usize,
        a: &[f64],
        lda: usize,
        c: &mut [f64],
        ldc: usize,
        left: &mut [f64],
        right: &mut [f64],
    ) -> Result<bool, ShapeMismatch> {
        if n == 0 || k == 0 || !self.dgemm {
            return Ok(false);
        }
        if !matrix_fits(n, k, lda, a.len())
            || !matrix_fits(n, n, ldc, c.len())
            || !n
                .div_ceil(8)
                .checked_mul(8)
                .and_then(|rows| rows.checked_mul(k))
                .is_some_and(|len| len <= left.len())
            || !k.checked_mul(64).is_some_and(|len| len <= right.len())
        {
            return Err(ShapeMismatch);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        // SAFETY: The checked spans and complete right panels cover all accesses.
        // Writable storage is exclusively borrowed and the OS enabled FP64 ZA.
        return Ok(unsafe {
            let right_columns = (right.len() / k / 64).min(8) * 64;
            blas_sme2_dsyrk_lower_subtract(
                n,
                k,
                a.as_ptr(),
                lda,
                c.as_mut_ptr(),
                ldc,
                left.as_mut_ptr(),
                right.as_mut_ptr(),
                right_columns,
            )
        } != 0);
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        Ok(false)
    }

    /// Recommended FP64 RHS panel storage, in elements.
    #[cfg(feature = "sme2-gemm")]
    pub fn recommended_f64_b_scratch_len(
        n: usize,
        k: usize,
        ldb: usize,
        transpose_b: bool,
    ) -> Option<usize> {
        if transpose_b || Self::pack_wide_f64_rhs(n, k, ldb) {
            k.checked_mul(n.min(32))
        } else {
            Some(0)
        }
    }

    #[cfg(feature = "sme2-gemm")]
    fn pack_wide_f64_rhs(n: usize, k: usize, ldb: usize) -> bool {
        // Large, regularly spaced RHS rows can alias cache sets as the
        // kernel walks a narrow column panel. An 8 KiB stride also needs
        // packing once the depth makes that walk span many pages.
        let wide_stride = ldb >= 2048 && ldb % 1024 == 0;
        let deep_8k_stride = ldb == 1024 && k >= 2048;
        n >= 32 && k >= 1024 && (wide_stride || deep_8k_stride)
    }

    /// Scratch for the blocked FP64 GEMM, including room to handle partial
    /// row and column tiles. The lengths are measured in FP64 elements.
    #[cfg(feature = "sme2-gemm")]
    pub fn blocked_f64_scratch_lengths(
        m: usize,
        n: usize,
        k: usize,
        transpose_b: bool,
    ) -> Option<(usize, usize)> {
        let depth = k.min(F64_BLOCK_DEPTH);
        let mut left = m.min(F64_BLOCK_ROWS) * depth;
        let mut right = n.min(F64_BLOCK_COLS) * depth;
        if m % 16 != 0 || n % 32 != 0 {
            left = left.max(k.checked_mul(m.min(16))?);
            if transpose_b {
                right = right.max(k.checked_mul(n.min(32))?);
            }
        }
        Some((left, right))
    }

    /// Tries the blocked FP64 GEMM on checked row-major views. The supported
    /// options overwrite C with AB or accumulate ±AB into C.
    #[cfg(feature = "sme2-gemm")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_dgemm_blocked(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        a: &[f64],
        b: &[f64],
        beta: f64,
        c: &mut [f64],
        a_scratch: &mut [f64],
        b_scratch: &mut [f64],
        lda: usize,
        ldb: usize,
        ldc: usize,
        ta: bool,
        tb: bool,
    ) -> Result<bool, ShapeMismatch> {
        let (ar, ac) = if ta { (k, m) } else { (m, k) };
        let (br, bc) = if tb { (n, k) } else { (k, n) };
        let (alen, blen) = Self::blocked_f64_scratch_lengths(m, n, k, tb).ok_or(ShapeMismatch)?;
        if !matrix_fits(ar, ac, lda, a.len())
            || !matrix_fits(br, bc, ldb, b.len())
            || !matrix_fits(m, n, ldc, c.len())
            || a_scratch.len() < alen
            || b_scratch.len() < blen
        {
            return Err(ShapeMismatch);
        }
        let supported_options =
            (alpha == 1. && beta == 0.) || ((alpha == 1. || alpha == -1.) && beta == 1.);
        if !self.dgemm || m.min(n).min(k) < 32 || !supported_options {
            return Ok(false);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        // SAFETY: Span and scratch checks cover every packed block and the
        // fringe. Tile-aligned blocks match the native layout and the OS
        // confirmed FP64 ZA support. Writable buffers are exclusive.
        return Ok(unsafe {
            blas_sme2_dgemm_blocked(
                m,
                n,
                k,
                alpha,
                a.as_ptr(),
                b.as_ptr(),
                beta,
                c.as_mut_ptr(),
                a_scratch.as_mut_ptr(),
                b_scratch.as_mut_ptr(),
                lda,
                ldb,
                ldc,
                ta.into(),
                tb.into(),
                F64_BLOCK_ROWS,
                F64_BLOCK_COLS,
                F64_BLOCK_DEPTH,
            ) != 0
        });
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        Ok(false)
    }

    /// Tries FP64 GEMM on checked row-major storage with optional transposition.
    /// Transposed B requires a reusable K-by-min(N, 32) panel. Supplying
    /// that much scratch also enables packing wide-stride untransposed B.
    #[cfg(feature = "sme2-gemm")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_dgemm_strided(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        a: &[f64],
        b: &[f64],
        beta: f64,
        c: &mut [f64],
        scratch: &mut [f64],
        b_scratch: &mut [f64],
        lda: usize,
        ldb: usize,
        ldc: usize,
        ta: bool,
        tb: bool,
    ) -> Result<bool, ShapeMismatch> {
        let (ar, ac) = if ta { (k, m) } else { (m, k) };
        let (br, bc) = if tb { (n, k) } else { (k, n) };
        if !matrix_fits(ar, ac, lda, a.len())
            || !matrix_fits(br, bc, ldb, b.len())
            || !matrix_fits(m, n, ldc, c.len())
            || m.checked_mul(k) != Some(scratch.len())
            || (tb
                && !k
                    .checked_mul(n.min(32))
                    .is_some_and(|v| v <= b_scratch.len()))
        {
            return Err(ShapeMismatch);
        }
        if !self.dgemm || alpha == 0. || m.min(n).min(k) < 32 {
            return Ok(false);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if (64..=160).contains(&m)
            && (64..=160).contains(&n)
            && (64..=160).contains(&k)
            && !ta
            && !tb
            && alpha == 1.
            && beta == 0.
            && (m % 16 != 0 || n % 32 != 0 || k % 8 != 0)
        {
            // SAFETY: Checked operand spans cover all live rows. The
            // exclusive scratch contains m*k elements for the eight-row
            // panel, and detection established SME2 and FP64 ZA support.
            return Ok(unsafe {
                blas_rust_sme_dgemm_small(
                    m,
                    n,
                    k,
                    a.as_ptr(),
                    b.as_ptr(),
                    c.as_mut_ptr(),
                    scratch.as_mut_ptr(),
                    lda,
                    ldb,
                    ldc,
                )
            } != 0);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        // SAFETY: Checked lengths cover all accesses. C and scratch
        // are exclusively borrowed, and the OS confirmed FP64 ZA.
        return Ok(unsafe {
            blas_sme2_dgemm_strided(
                m,
                n,
                k,
                alpha,
                a.as_ptr(),
                b.as_ptr(),
                beta,
                c.as_mut_ptr(),
                scratch.as_mut_ptr(),
                b_scratch.as_mut_ptr(),
                lda,
                ldb,
                ldc,
                ta.into(),
                tb.into(),
                (!tb && Self::pack_wide_f64_rhs(n, k, ldb)
                    && k.checked_mul(32).is_some_and(|len| len <= b_scratch.len()))
                .into(),
            )
        } != 0);
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = beta;
            Ok(false)
        }
    }

    /// Recommended number of f32 elements for reusable B scratch.
    ///
    /// Returns zero for shapes that use the original kernel. The default
    /// scratch requirement is capped at 8 MiB.
    pub fn recommended_b_scratch_len(&self, m: usize, n: usize, k: usize) -> usize {
        let target = if k >= 3072 { 512 } else { 1024 };
        self.group_columns(m, n, k, DEFAULT_B_SCRATCH).min(target) * k
    }

    /// Number of cores on a single performance cluster alongside efficiency
    /// cores. Returns zero when the host topology cannot be confirmed.
    #[cfg(feature = "threading")]
    pub fn single_performance_cluster_cores(&self) -> usize {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            // SAFETY: The native probe only queries the current host topology.
            *CORES.get_or_init(|| unsafe { sme_single_performance_cluster_cores() as usize })
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        0
    }

    /// Whether fixed-width packed FP32 GEMM can run.
    pub fn supports_f32_packed_rhs(&self) -> bool {
        self.f32_sme2
    }

    /// Scratch lengths for cache-blocked SME2 FP32 GEMM on contiguous matrices.
    pub fn blocked_f32_scratch_lengths(
        &self,
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<(usize, usize)> {
        if !self.f32_sme2 || m < 1536 || n < 1536 || m % 16 != 0 || n % 16 != 0 || k < 1536 {
            return None;
        }
        let (rows, cols, depth) = blocked_f32_config(k);
        let cols = n.min(cols).div_ceil(64) * 64;
        let depth = k.min(depth);
        Some((rows * depth, cols * depth))
    }

    /// Overwrites C with AB or adds AB in place. Returns false if the blocked
    /// SME2 kernel is unavailable for these dimensions.
    #[allow(clippy::too_many_arguments)]
    pub fn try_sgemm_blocked(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        a_scratch: &mut [f32],
        b_scratch: &mut [f32],
        accumulate: bool,
    ) -> Result<bool, ShapeMismatch> {
        let Some((alen, blen)) = self.blocked_f32_scratch_lengths(m, n, k) else {
            return Ok(false);
        };
        check_output(m, n, k, b.len(), c.len())?;
        if m.checked_mul(k) != Some(a.len()) || a_scratch.len() < alen || b_scratch.len() < blen {
            return Err(ShapeMismatch);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        // SAFETY: The checked sizes cover the contiguous operands and all
        // packed panels, including padding in the final column tile.
        return Ok(unsafe {
            let (rows, cols, depth) = blocked_f32_config(k);
            blas_rust_sme2_sgemm_blocked(
                m,
                n,
                k,
                a.as_ptr(),
                b.as_ptr(),
                c.as_mut_ptr(),
                a_scratch.as_mut_ptr(),
                b_scratch.as_mut_ptr(),
                accumulate.into(),
                rows,
                cols,
                depth,
            ) != 0
        });
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = accumulate;
            Ok(false)
        }
    }

    /// Overwrites a dense FP32 product from packed A and packed Bᵀ.
    pub fn try_mul_f32_packed_rhs(
        &self,
        a: &PackedA<'_>,
        b_transposed: &PackedA<'_>,
        c: &mut [f32],
    ) -> bool {
        let (m, k) = (a.m, a.k);
        let n = b_transposed.m;
        if !self.f32_sme2
            || m == 0
            || n == 0
            || k == 0
            || m % TILE != 0
            || n % TILE != 0
            || b_transposed.k != k
            || m.checked_mul(n) != Some(c.len())
        {
            return false;
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // SAFETY: Detection established SME support. Recheck this thread's width.
            if unsafe { sme_grouped_available() } == 0 {
                return false;
            }
            for start in (0..n).step_by(256) {
                let end = n.min(start + 256);
                // SAFETY: All dimensions and groups contain complete tiles.
                // B starts at the group's panel. The checked output is disjoint.
                unsafe {
                    blas_rust_sme2_sgemm_full_tiles(
                        m,
                        n,
                        k,
                        a.data.as_ptr(),
                        b_transposed.data[start * k..].as_ptr(),
                        c.as_mut_ptr(),
                        start,
                        end,
                        1,
                    );
                }
            }
            true
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        false
    }

    fn use_sme2_groups(&self, m: usize, n: usize, k: usize) -> bool {
        let wide = (128..=1024).contains(&m) && n >= 4096 && k >= 1536 && (m < 256 || k < 3072);
        let short = (64..=256).contains(&m) && n >= 1024 && k >= 1024;
        self.f32_sme2 && (wide || short)
    }

    fn group_columns(&self, m: usize, n: usize, k: usize, scratch_len: usize) -> usize {
        if !self.grouped {
            return 0;
        }
        let large_rectangular = m >= 256 && n >= 1024 && k >= 3072;
        let use_sme2 = self.use_sme2_groups(m, n, k);
        if m.min(n).min(k) < GROUP_MIN && !large_rectangular && !use_sme2 {
            return 0;
        }
        // The packed A and B working set stays within a few MiB even when
        // the row-major RHS spans many more pages.
        let max_columns = if use_sme2 { 256 } else { MAX_GROUP_COLUMNS };
        (scratch_len / k).min(n).min(max_columns) / TILE * TILE
    }

    /// Overwrites row-major C (m × n) with A (m × k) times B (k × n).
    ///
    /// A, B and C must have exactly their logical lengths and scratch must
    /// have exactly m × k elements. Reuse scratch between calls to avoid
    /// allocating A scratch. Large products may allocate temporary
    /// B scratch. Use mul_into_with_b_scratch to reuse it.
    /// This kernel does not support strides, transposition or
    /// scaling. Floating-point results can differ from the portable kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn mul_into(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), ShapeMismatch> {
        self.mul_into_impl(m, n, k, a, b, c, scratch, None)
    }

    /// Computes the same product as mul_into without allocating.
    ///
    /// Pass the recommended number of B scratch elements to use the default
    /// group width. Other lengths select the largest fitting group up to
    /// 1024 columns. Empty or undersized scratch uses the original kernel.
    /// Scratch contents are overwritten and can be reused between calls.
    #[allow(clippy::too_many_arguments)]
    pub fn mul_into_with_b_scratch(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        a_scratch: &mut [f32],
        b_scratch: &mut [f32],
    ) -> Result<(), ShapeMismatch> {
        self.mul_into_impl(m, n, k, a, b, c, a_scratch, Some(b_scratch))
    }

    #[allow(clippy::too_many_arguments)]
    fn mul_into_impl(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        scratch: &mut [f32],
        b_scratch: Option<&mut [f32]>,
    ) -> Result<(), ShapeMismatch> {
        if m.checked_mul(k) != Some(a.len()) || scratch.len() != a.len() {
            return Err(ShapeMismatch);
        }
        check_output(m, n, k, b.len(), c.len())?;
        if m == 0 || n == 0 {
            return Ok(());
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.f32_sme2 && m % 64 == 0 && k % 64 == 0 && {
            let full_tiles = (32..=128).contains(&n) && n % 32 == 0;
            (m >= 512 && k >= 256 && (n <= 16 || full_tiles))
                || ((64..=256).contains(&m) && (64..=256).contains(&k) && full_tiles)
        } {
            // SAFETY: The checked sizes exactly cover the disjoint operands.
            // Detection established SME2 and 16 lanes, and the narrow kernel
            // takes complete 64-row and 64-depth groups. The checked m*k
            // scratch is at least 64*min(k, 1024) floats.
            unsafe {
                blas_rust_sme_narrow_f32(
                    m,
                    n,
                    k,
                    a.as_ptr(),
                    b.as_ptr(),
                    c.as_mut_ptr(),
                    scratch.as_mut_ptr(),
                );
            }
            return Ok(());
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.f32_sme2
            && (64..=256).contains(&m)
            && (64..=256).contains(&n)
            && (64..=256).contains(&k)
        {
            // SAFETY: The exact checked sizes cover each disjoint operand.
            // Detection established SME2, and the kernel rechecks the
            // streaming vector length before it writes to either buffer.
            if unsafe {
                blas_rust_sme_compact_f32(
                    m,
                    n,
                    k,
                    a.as_ptr(),
                    b.as_ptr(),
                    c.as_mut_ptr(),
                    scratch.as_mut_ptr(),
                )
            } != 0
            {
                return Ok(());
            }
        }
        let packed = self.pack_a_checked(m, k, a, scratch);
        self.mul_packed_checked(n, &packed, b, c, b_scratch);
        Ok(())
    }

    /// Computes A times B and writes its transpose to C with row stride ldc.
    #[allow(clippy::too_many_arguments)]
    pub fn mul_into_transposed_output(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        ldc: usize,
        scratch: &mut [f32],
    ) -> Result<(), ShapeMismatch> {
        if m.checked_mul(k) != Some(a.len())
            || k.checked_mul(n) != Some(b.len())
            || scratch.len() != a.len()
        {
            return Err(ShapeMismatch);
        }
        if m == 0 || n == 0 {
            return Ok(());
        }
        let span = (n - 1).checked_mul(ldc).and_then(|i| i.checked_add(m));
        if ldc < m || span.is_none_or(|len| len > c.len()) {
            return Err(ShapeMismatch);
        }
        let packed = self.pack_a_checked(m, k, a, scratch);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        // SAFETY: Input lengths, scratch length, and output stride and span
        // were checked above. The handle guarantees runtime SME support.
        unsafe {
            sme_sgemm_transposed_output(
                m,
                n,
                k,
                packed.data.as_ptr(),
                b.as_ptr(),
                c.as_mut_ptr(),
                ldc,
            );
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let _ = packed;
        Ok(())
    }

    /// Runs grouped FP32 GEMM with shared packed RHS panels. Pool workers
    /// can pack the next group while SME computes. B scratch must fit two
    /// equal, tile-aligned groups.
    /// Returns false without touching C when pipelining is unavailable.
    #[cfg(feature = "threading")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_mul_pipelined(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        a_scratch: &mut [f32],
        b_scratch: &mut [f32],
        pool: &rayon::ThreadPool,
        split_compute: bool,
    ) -> Result<bool, ShapeMismatch> {
        if m.checked_mul(k) != Some(a.len()) || a_scratch.len() != a.len() {
            return Err(ShapeMismatch);
        }
        check_output(m, n, k, b.len(), c.len())?;
        let width = self.group_columns(m, n, k, b_scratch.len() / 2);
        let full_m = m / TILE * TILE;
        let full_n = n / TILE * TILE;
        if width == 0 || width >= full_n || full_m == 0 {
            return Ok(false);
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use rayon::prelude::*;
            // The compute calls below stay on this thread.
            if unsafe { sme_grouped_available() } == 0 {
                return Ok(false);
            }
            let packed = self.pack_a_checked(m, k, a, a_scratch);
            let (mut current_buf, rest) = b_scratch.split_at_mut(width * k);
            let mut next = &mut rest[..width * k];
            let compute = if split_compute && full_m >= 64 && pool.current_num_threads() >= 2 {
                2
            } else {
                1
            };
            let concurrent_pack = pool.current_num_threads() > compute;
            let helpers = pool.current_num_threads().saturating_sub(compute).max(1);
            let pack = |scratch: &mut [f32], start: usize, count: usize| {
                let panels = (count / TILE).div_ceil(helpers);
                scratch[..count * k]
                    .par_chunks_mut(panels * TILE * k)
                    .enumerate()
                    .for_each(|(group, packed)| {
                        packing::right(n, k, b, start + group * panels * TILE, packed, 32);
                    });
            };
            pool.install(|| pack(current_buf, 0, width));
            for start in (0..full_n).step_by(width) {
                let end = start + width.min(full_n - start);
                let can_run = std::sync::atomic::AtomicBool::new(true);
                let current = &*current_buf;
                let rows = if compute == 2 {
                    full_m / (2 * TILE) * TILE
                } else {
                    full_m
                };
                let (c_top, c_bottom) = c.split_at_mut(rows * n);
                let run = |rows: usize, a: &[f32], c: &mut [f32]| {
                    // SAFETY: SME support was detected. Check this thread's
                    // streaming width before using the fixed-width kernel.
                    if unsafe { sme_grouped_available() } == 0 {
                        can_run.store(false, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    // SAFETY: Both the row partition and RHS panel are
                    // tile-aligned and backed by checked, disjoint slices.
                    unsafe {
                        sme_sgemm_run_group(
                            rows,
                            n,
                            k,
                            a.as_ptr(),
                            current.as_ptr(),
                            c.as_mut_ptr(),
                            start,
                            end,
                        )
                    };
                };
                pool.in_place_scope(|scope| {
                    if concurrent_pack && end < full_n {
                        let next = &mut *next;
                        scope.spawn(move |_| pack(next, end, width.min(full_n - end)));
                    }
                    if compute == 2 {
                        let run = &run;
                        let a = &packed.data[rows * k..];
                        scope.spawn(move |_| run(full_m - rows, a, c_bottom));
                    }
                    run(rows, packed.data, c_top);
                });
                if !can_run.into_inner() {
                    // A native group may already have stored output. Since
                    // this is overwrite GEMM, recompute it all serially.
                    self.mul_packed_checked(n, &packed, b, c, Some(b_scratch));
                    return Ok(true);
                }
                if !concurrent_pack && end < full_n {
                    pool.install(|| pack(next, end, width.min(full_n - end)));
                }
                std::mem::swap(&mut current_buf, &mut next);
            }
            if full_m != m || full_n != n {
                // SAFETY: Packed A covers all rows, B and C have checked
                // dimensions, and the edge path only writes the tails.
                unsafe { sme_sgemm(m, n, k, packed.data.as_ptr(), b.as_ptr(), c.as_mut_ptr(), 1) };
            }
            Ok(true)
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = (pool, c, split_compute);
            Ok(false)
        }
    }

    /// Packs a row-major m × k left operand into caller-provided storage.
    /// Reuse the returned operand when multiplying by different right operands.
    pub fn pack_a<'a>(
        &self,
        m: usize,
        k: usize,
        a: &[f32],
        scratch: &'a mut [f32],
    ) -> Result<PackedA<'a>, ShapeMismatch> {
        if m.checked_mul(k) != Some(a.len()) || scratch.len() != a.len() {
            return Err(ShapeMismatch);
        }
        Ok(self.pack_a_checked(m, k, a, scratch))
    }

    /// Packs op(A) directly from padded or transposed row-major storage.
    pub fn pack_a_strided<'a>(
        &self,
        m: usize,
        k: usize,
        lda: usize,
        a: &[f32],
        transpose: bool,
        scratch: &'a mut [f32],
    ) -> Result<PackedA<'a>, ShapeMismatch> {
        let (rows, cols) = if transpose { (k, m) } else { (m, k) };
        if m.checked_mul(k) != Some(scratch.len()) {
            return Err(ShapeMismatch);
        }
        if m != 0 && k != 0 {
            if lda < cols
                || (rows - 1)
                    .checked_mul(lda)
                    .and_then(|start| start.checked_add(cols))
                    .is_none_or(|end| end > a.len())
            {
                return Err(ShapeMismatch);
            }
            packing::left(m, k, lda, a, transpose, scratch);
        }
        Ok(PackedA {
            m,
            k,
            data: scratch,
        })
    }

    fn pack_a_checked<'a>(
        &self,
        m: usize,
        k: usize,
        a: &[f32],
        scratch: &'a mut [f32],
    ) -> PackedA<'a> {
        packing::left(m, k, k, a, false, scratch);
        PackedA {
            m,
            k,
            data: scratch,
        }
    }

    /// Multiplies a previously packed left operand by a row-major k × n B.
    /// Overwrites row-major m × n C without repacking A.
    pub fn mul_packed_into(
        &self,
        n: usize,
        packed: &PackedA<'_>,
        b: &[f32],
        c: &mut [f32],
    ) -> Result<(), ShapeMismatch> {
        self.mul_packed_impl(n, packed, b, c, None)
    }

    /// Multiplies with prepacked A and caller-owned B scratch, without allocating.
    pub fn mul_packed_into_with_b_scratch(
        &self,
        n: usize,
        packed: &PackedA<'_>,
        b: &[f32],
        c: &mut [f32],
        b_scratch: &mut [f32],
    ) -> Result<(), ShapeMismatch> {
        self.mul_packed_impl(n, packed, b, c, Some(b_scratch))
    }

    fn mul_packed_impl(
        &self,
        n: usize,
        packed: &PackedA<'_>,
        b: &[f32],
        c: &mut [f32],
        b_scratch: Option<&mut [f32]>,
    ) -> Result<(), ShapeMismatch> {
        check_output(packed.m, n, packed.k, b.len(), c.len())?;
        self.mul_packed_checked(n, packed, b, c, b_scratch);
        Ok(())
    }

    fn mul_packed_checked(
        &self,
        n: usize,
        packed: &PackedA<'_>,
        b: &[f32],
        c: &mut [f32],
        b_scratch: Option<&mut [f32]>,
    ) {
        let PackedA { m, k, data } = *packed;
        if m == 0 || n == 0 {
            return;
        }
        if k == 0 {
            c.fill(0.);
            return;
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let mut owned = Vec::new();
            let scratch = match b_scratch {
                Some(scratch) => scratch,
                None => {
                    let len = self.recommended_b_scratch_len(m, n, k);
                    if owned.try_reserve_exact(len).is_ok() {
                        owned.resize(len, 0.);
                    }
                    &mut owned
                }
            };
            let columns = self.group_columns(m, n, k, scratch.len());
            // SAFETY: Detection established SME support. Fixed tiles also
            // require 16 streaming lanes on the current thread.
            if columns != 0 && unsafe { sme_grouped_available() } != 0 {
                let rows = m / TILE * TILE;
                let cols = n / TILE * TILE;
                let sme2 = self.use_sme2_groups(m, n, k);
                for start in (0..cols).step_by(columns) {
                    let end = cols.min(start + columns);
                    let panel = &mut scratch[..(end - start) * k];
                    // Reuse the first tile's RHS loads for the remaining rows.
                    if sme2 && rows >= 96 {
                        // SAFETY: Full tiles have checked dense spans. Scratch
                        // covers the online kernel's k by TILE temporary.
                        unsafe {
                            blas_rust_sme2_sgemm_online_tiles(
                                rows,
                                n,
                                k,
                                data.as_ptr(),
                                b.as_ptr(),
                                c.as_mut_ptr(),
                                panel.as_mut_ptr(),
                                start,
                                end,
                            )
                        }
                    } else {
                        packing::right(n, k, b, start, panel, if sme2 { 8 } else { 32 });
                        // SAFETY: The checked disjoint buffers cover complete
                        // tiles and the packed panel starts at this group.
                        unsafe {
                            if sme2 {
                                blas_rust_sme2_sgemm_full_tiles(
                                    rows,
                                    n,
                                    k,
                                    data.as_ptr(),
                                    panel.as_ptr(),
                                    c.as_mut_ptr(),
                                    start,
                                    end,
                                    1,
                                )
                            } else {
                                sme_sgemm_run_group(
                                    rows,
                                    n,
                                    k,
                                    data.as_ptr(),
                                    panel.as_ptr(),
                                    c.as_mut_ptr(),
                                    start,
                                    end,
                                )
                            }
                        }
                    }
                }
                if rows != m || cols != n {
                    // SAFETY: The checked buffers cover the masked tail tiles.
                    unsafe { sme_sgemm(m, n, k, data.as_ptr(), b.as_ptr(), c.as_mut_ptr(), 1) }
                }
                return;
            }
            // SAFETY: The OS reported SME. PackedA guarantees its checked
            // dimensions and layout. The remaining lengths and Rust borrows
            // establish live input buffers and a disjoint, writable output.
            unsafe { sme_sgemm(m, n, k, data.as_ptr(), b.as_ptr(), c.as_mut_ptr(), 0) }
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = (data, b, b_scratch);
            unreachable!("Sme::detect cannot construct a handle on this target")
        }
    }
}

fn check_output(m: usize, n: usize, k: usize, b: usize, c: usize) -> Result<(), ShapeMismatch> {
    if k.checked_mul(n) == Some(b) && m.checked_mul(n) == Some(c) {
        Ok(())
    } else {
        Err(ShapeMismatch)
    }
}

/// An SME left operand packed into caller-provided scratch storage.
pub struct PackedA<'a> {
    m: usize,
    k: usize,
    data: &'a [f32],
}

#[cfg(all(test, feature = "sme2-gemm"))]
mod tests {
    use super::Sme;

    #[test]
    fn dsyrk_grouped_panels_preserve_the_upper_triangle_and_padding() {
        let Some(sme) = Sme::detect() else { return };
        if !sme.grouped || !sme.supports_f64_gemm() {
            return;
        }

        let (n, k) = (541_usize, 75_usize);
        let (lda, ldc) = (k + 5, n + 3);
        let row_weight = |i: usize| (i % 13) as f64 - 6.;
        let depth_weight = |p: usize| (p % 7) as f64 - 3.;
        let depth_norm: f64 = (0..k).map(|p| depth_weight(p).powi(2)).sum();
        let mut a = vec![f64::NAN; (n - 1) * lda + k];
        for (i, row) in a.chunks_mut(lda).enumerate() {
            for (p, value) in row[..k].iter_mut().enumerate() {
                *value = row_weight(i) * depth_weight(p);
            }
        }

        let sentinel = 3.25;
        let mut c = vec![sentinel; (n - 1) * ldc + n];
        let mut left = vec![0.; n.next_multiple_of(8) * k];
        let mut right = vec![0.; 512 * k];
        assert!(sme
            .try_dsyrk_lower_subtract(
                n,
                k,
                &a,
                lda,
                &mut c,
                ldc,
                &mut left,
                &mut right[..64 * k - 1]
            )
            .is_err());
        assert!(c.iter().all(|&value| value == sentinel));
        for width in [64, 512] {
            c.fill(sentinel);
            assert!(sme
                .try_dsyrk_lower_subtract(
                    n,
                    k,
                    &a,
                    lda,
                    &mut c,
                    ldc,
                    &mut left,
                    &mut right[..width * k]
                )
                .unwrap());
            for (i, row) in c.chunks(ldc).enumerate() {
                for (j, &value) in row[..=i].iter().enumerate() {
                    assert_eq!(value, sentinel - row_weight(i) * row_weight(j) * depth_norm);
                }
                assert!(row[i + 1..].iter().all(|&value| value == sentinel));
            }
        }
    }
}
