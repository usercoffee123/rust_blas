#![deny(unsafe_op_in_unsafe_fn)]

//! Synchronous, checked FP32 matrix multiplication on Apple Silicon Metal.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod ffi {
    use std::ffi::{c_int, c_void};

    extern "C" {
        pub(super) fn blas_rust_metal_create() -> *mut c_void;
        pub(super) fn blas_rust_metal_destroy(context: *mut c_void);
        pub(super) fn blas_rust_metal_prepare_rhs(
            context: *mut c_void,
            rows: usize,
            cols: usize,
            stride: usize,
            b: *const f32,
        ) -> *mut c_void;
        pub(super) fn blas_rust_metal_destroy_rhs(prepared: *mut c_void);
        pub(super) fn blas_rust_metal_gemm(
            context: *mut c_void,
            m: usize,
            n: usize,
            k: usize,
            lda: usize,
            ldb: usize,
            ldc: usize,
            transpose_a: c_int,
            transpose_b: c_int,
            alpha: f32,
            beta: f32,
            a: *const f32,
            b: *const f32,
            c: *mut f32,
        ) -> c_int;
        pub(super) fn blas_rust_metal_gemm_prepared(
            context: *mut c_void,
            m: usize,
            n: usize,
            k: usize,
            lda: usize,
            ldc: usize,
            transpose_a: c_int,
            transpose_b: c_int,
            alpha: f32,
            beta: f32,
            a: *const f32,
            prepared: *mut c_void,
            c: *mut f32,
        ) -> c_int;
    }
}

fn matrix_fits(rows: usize, cols: usize, stride: usize, len: usize) -> bool {
    rows != 0
        && cols != 0
        && stride >= cols
        && (rows - 1)
            .checked_mul(stride)
            .and_then(|i| i.checked_add(cols))
            .is_some_and(|end| end <= len)
}

/// FP32 GEMM parameters for row-major storage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gemm {
    /// Output rows.
    pub m: usize,
    /// Output columns.
    pub n: usize,
    /// Inner dimension.
    pub k: usize,
    /// Physical row stride of A, in elements.
    pub lda: usize,
    /// Physical row stride of B, in elements.
    pub ldb: usize,
    /// Physical row stride of C, in elements.
    pub ldc: usize,
    /// Apply a transpose to A.
    pub transpose_a: bool,
    /// Apply a transpose to B.
    pub transpose_b: bool,
    /// Multiplier of the matrix product.
    pub alpha: f32,
    /// Multiplier of the original output.
    pub beta: f32,
}

impl Gemm {
    fn fits(self, a_len: usize, b_len: usize, c_len: usize) -> bool {
        let (rows, cols) = self.rhs_shape();
        self.fits_a_c(a_len, c_len) && matrix_fits(rows, cols, self.ldb, b_len)
    }

    fn rhs_shape(self) -> (usize, usize) {
        if self.transpose_b {
            (self.n, self.k)
        } else {
            (self.k, self.n)
        }
    }

    fn fits_a_c(self, a_len: usize, c_len: usize) -> bool {
        let Self { m, n, k, .. } = self;
        if m == 0
            || n == 0
            || k == 0
            || self.alpha == 0.0
            || !self.alpha.is_finite()
            || !self.beta.is_finite()
        {
            return false;
        }
        let (ar, ac) = if self.transpose_a { (k, m) } else { (m, k) };
        matrix_fits(ar, ac, self.lda, a_len) && matrix_fits(m, n, self.ldc, c_len)
    }
}

/// An owned FP32 RHS snapshot in a shared buffer on the preparing Metal device.
///
/// The original CPU slice may be changed or dropped. Prepared products skip
/// staging B, but still stage A and return the completed output on the CPU.
pub struct PreparedRhs {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    matrix: std::ptr::NonNull<std::ffi::c_void>,
    shape: (usize, usize),
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    _uninhabited: std::convert::Infallible,
}

/// An exclusive Metal queue and reusable FP32 GEMM staging storage.
pub struct Metal {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    context: std::ptr::NonNull<std::ffi::c_void>,
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    uninhabited: std::convert::Infallible,
}

impl Metal {
    /// Opens the default Metal device if it supports MPS on Apple Silicon.
    /// Returns `None` on other platforms or when the device is unavailable.
    pub fn detect() -> Option<Self> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // SAFETY: No arguments. A non-null result transfers one owned native context.
            let context = std::ptr::NonNull::new(unsafe { ffi::blas_rust_metal_create() })?;
            Some(Self { context })
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        None
    }

    /// Copies a nonempty row-major RHS into an immutable Metal buffer.
    /// Returns `None` for an invalid layout or if Metal cannot create the buffer.
    pub fn prepare_rhs(
        &self,
        rows: usize,
        cols: usize,
        stride: usize,
        b: &[f32],
    ) -> Option<PreparedRhs> {
        if !matrix_fits(rows, cols, stride, b.len()) {
            return None;
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // SAFETY: The context remains live, and the validated CPU view is
            // copied into a new, independently owned allocation before return.
            let matrix = std::ptr::NonNull::new(unsafe {
                ffi::blas_rust_metal_prepare_rhs(
                    self.context.as_ptr(),
                    rows,
                    cols,
                    stride,
                    b.as_ptr(),
                )
            })?;
            Some(PreparedRhs {
                matrix,
                shape: (rows, cols),
            })
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        match self.uninhabited {}
    }

    /// Attempts `C = alpha × op(A) × op(B) + beta × C` and waits for completion.
    ///
    /// Returns false without modifying C for invalid layouts, zero dimensions,
    /// zero alpha, non-finite scales, or a native failure. A zero beta does not
    /// read C. Padding and extra elements are left untouched.
    pub fn try_gemm(&mut self, params: Gemm, a: &[f32], b: &[f32], c: &mut [f32]) -> bool {
        if !params.fits(a.len(), b.len(), c.len()) {
            return false;
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // SAFETY: The context is owned and exclusively borrowed. Checked row
            // spans cover every pointer access. Native code copies into its own
            // buffers and finishes synchronously without retaining any slice pointer.
            unsafe {
                ffi::blas_rust_metal_gemm(
                    self.context.as_ptr(),
                    params.m,
                    params.n,
                    params.k,
                    params.lda,
                    params.ldb,
                    params.ldc,
                    params.transpose_a.into(),
                    params.transpose_b.into(),
                    params.alpha,
                    params.beta,
                    a.as_ptr(),
                    b.as_ptr(),
                    c.as_mut_ptr(),
                ) != 0
            }
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        match self.uninhabited {}
    }

    /// Attempts synchronous GEMM with a reusable RHS on this Metal device.
    ///
    /// `params.ldb` is ignored because the snapshot owns its stride. The other
    /// parameters and failure/overwrite semantics match [`Self::try_gemm`].
    pub fn try_gemm_prepared(
        &mut self,
        params: Gemm,
        a: &[f32],
        b: &PreparedRhs,
        c: &mut [f32],
    ) -> bool {
        if params.rhs_shape() != b.shape || !params.fits_a_c(a.len(), c.len()) {
            return false;
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // SAFETY: The context is exclusive, the snapshot remains live and
            // immutable, and the validated host slices are not retained.
            unsafe {
                ffi::blas_rust_metal_gemm_prepared(
                    self.context.as_ptr(),
                    params.m,
                    params.n,
                    params.k,
                    params.lda,
                    params.ldc,
                    params.transpose_a.into(),
                    params.transpose_b.into(),
                    params.alpha,
                    params.beta,
                    a.as_ptr(),
                    b.matrix.as_ptr(),
                    c.as_mut_ptr(),
                ) != 0
            }
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        match self.uninhabited {}
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl Drop for PreparedRhs {
    fn drop(&mut self) {
        // SAFETY: The snapshot owns one retained native matrix reference.
        unsafe { ffi::blas_rust_metal_destroy_rhs(self.matrix.as_ptr()) }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl Drop for Metal {
    fn drop(&mut self) {
        // SAFETY: This releases the one owned native reference from create.
        unsafe { ffi::blas_rust_metal_destroy(self.context.as_ptr()) }
    }
}

#[cfg(test)]
mod tests {
    use super::{Gemm, Metal};

    const GEMM: Gemm = Gemm {
        m: 3,
        n: 5,
        k: 7,
        lda: 9,
        ldb: 8,
        ldc: 6,
        transpose_a: false,
        transpose_b: false,
        alpha: 1.0,
        beta: 0.0,
    };

    #[test]
    fn bounds_use_stored_shapes_and_allow_no_trailing_padding() {
        assert!(GEMM.fits(25, 53, 17));
        assert!(!GEMM.fits(24, 53, 17));
        assert!(!GEMM.fits(25, 52, 17));
        assert!(!GEMM.fits(25, 53, 16));
        assert!(Gemm {
            transpose_a: true,
            transpose_b: true,
            ..GEMM
        }
        .fits(57, 39, 17));
        assert!(!Gemm { ldb: 4, ..GEMM }.fits(25, 53, 17));
        assert!(!Gemm {
            lda: usize::MAX,
            ..GEMM
        }
        .fits(25, 53, 17));
        assert!(!Gemm { k: 0, ..GEMM }.fits(25, 53, 17));
        assert!(!Gemm { alpha: 0.0, ..GEMM }.fits(25, 53, 17));
        assert!(!Gemm {
            beta: f32::NAN,
            ..GEMM
        }
        .fits(25, 53, 17));
    }

    #[test]
    fn metal_matches_gemm_with_padded_transposed_inputs_and_reused_output() {
        let metal = Metal::detect();
        if std::env::var_os("BLAS_REQUIRE_METAL").is_some() {
            assert!(metal.is_some(), "an MPS-capable Metal device is required");
        }
        let Some(mut metal) = metal else { return };

        let a: Vec<_> = (0..57).map(|i| (i % 13) as f32 - 6.0).collect();
        let b: Vec<_> = (0..53).map(|i| (i % 11) as f32 - 5.0).collect();
        let mut c = [f32::NAN; 17];
        assert!(!metal.try_gemm(GEMM, &a[..24], &b, &mut c));
        assert!(c.iter().all(|v| v.is_nan()));
        for transpose_a in [false, true] {
            for transpose_b in [false, true] {
                for beta in [0.0, -0.5, 0.0] {
                    let params = Gemm {
                        transpose_a,
                        transpose_b,
                        alpha: 0.5,
                        beta,
                        ..GEMM
                    };
                    let old = if beta == 0.0 { f32::NAN } else { 2.0 };
                    c.fill(old);
                    assert!(metal.try_gemm(params, &a, &b, &mut c));
                    for i in 0..params.m {
                        for j in 0..params.n {
                            let sum: f32 = (0..params.k)
                                .map(|k| {
                                    let x = a[if transpose_a {
                                        k * params.lda + i
                                    } else {
                                        i * params.lda + k
                                    }];
                                    let y = b[if transpose_b {
                                        j * params.ldb + k
                                    } else {
                                        k * params.ldb + j
                                    }];
                                    x * y
                                })
                                .sum();
                            let expected = 0.5 * sum + if beta == 0.0 { 0.0 } else { beta * old };
                            assert_eq!(c[i * params.ldc + j], expected);
                        }
                    }
                    for &pad in &[c[5], c[11]] {
                        assert!(pad == old || (pad.is_nan() && old.is_nan()));
                    }
                }
            }
        }
    }

    #[test]
    fn prepared_rhs_is_an_owned_snapshot_and_does_not_reuse_mutable_staging() {
        let metal = Metal::detect();
        if std::env::var_os("BLAS_REQUIRE_METAL").is_some() {
            assert!(metal.is_some(), "an MPS-capable Metal device is required");
        }
        let Some(mut metal) = metal else { return };

        let params = Gemm {
            transpose_a: true,
            transpose_b: true,
            alpha: 0.5,
            ..GEMM
        };
        let mut a: Vec<_> = (0..57).map(|i| (i % 13) as f32 - 6.0).collect();
        let original_b: Vec<_> = (0..39).map(|i| (i % 11) as f32 - 5.0).collect();
        let mut host_b = original_b.clone();
        assert!(metal.prepare_rhs(0, 7, 8, &host_b).is_none());
        assert!(metal.prepare_rhs(5, 7, 6, &host_b).is_none());
        assert!(metal.prepare_rhs(5, 7, 8, &host_b[..38]).is_none());
        let snapshot = metal.prepare_rhs(5, 7, 8, &host_b).unwrap();

        // A raw product from subsequently changed B must neither read nor
        // overwrite the snapshot. The right stride is not needed for it.
        host_b.fill(0.0);
        let mut c = [f32::NAN; 17];
        assert!(metal.try_gemm(params, &a, &host_b, &mut c));
        assert_eq!(c[0], 0.0);
        drop(host_b);

        // Seed this context's recycled output with NaNs before beta=0.
        c.fill(f32::NAN);
        assert!(metal.try_gemm_prepared(
            Gemm {
                beta: 1.0,
                ..params
            },
            &a,
            &snapshot,
            &mut c
        ));
        assert!(c.iter().all(|value| value.is_nan()));

        a[0] += 5.0;
        let prepared_params = Gemm { ldb: 0, ..params };
        for beta in [0.0, -0.5] {
            let old = if beta == 0.0 { f32::NAN } else { 2.0 };
            c.fill(old);
            let options = Gemm {
                beta,
                ..prepared_params
            };
            assert!(metal.try_gemm_prepared(options, &a, &snapshot, &mut c));
            for i in 0..params.m {
                for j in 0..params.n {
                    let dot: f32 = (0..params.k)
                        .map(|p| a[p * params.lda + i] * original_b[j * params.ldb + p])
                        .sum();
                    assert_eq!(c[i * params.ldc + j], 0.5 * dot + beta * 2.0);
                }
            }
            for pad in [c[5], c[11]] {
                assert!(pad == old || (pad.is_nan() && old.is_nan()));
            }
        }

        let before = c;
        assert!(!metal.try_gemm_prepared(
            Gemm {
                n: 4,
                ..prepared_params
            },
            &a,
            &snapshot,
            &mut c,
        ));
        assert!(!metal.try_gemm_prepared(prepared_params, &a[..56], &snapshot, &mut c));
        assert_eq!(c, before);

        // The snapshot also works after destroying the workspace that made it.
        drop(metal);
        let mut peer = Metal::detect().unwrap();
        let mut fresh = [2.0; 17];
        assert!(peer.try_gemm_prepared(
            Gemm {
                beta: -0.5,
                ..prepared_params
            },
            &a,
            &snapshot,
            &mut fresh,
        ));
        assert_eq!(fresh, before);
    }
}
