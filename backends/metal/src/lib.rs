#![deny(unsafe_op_in_unsafe_fn)]

//! Synchronous, checked FP32 matrix multiplication on Apple Silicon Metal.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod ffi {
    use std::ffi::{c_int, c_void};

    extern "C" {
        pub(super) fn blas_rust_metal_create() -> *mut c_void;
        pub(super) fn blas_rust_metal_destroy(context: *mut c_void);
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
    }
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
        fn fits(rows: usize, cols: usize, stride: usize, len: usize) -> bool {
            stride >= cols
                && (rows - 1)
                    .checked_mul(stride)
                    .and_then(|i| i.checked_add(cols))
                    .is_some_and(|end| end <= len)
        }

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
        let (br, bc) = if self.transpose_b { (n, k) } else { (k, n) };
        fits(ar, ac, self.lda, a_len)
            && fits(br, bc, self.ldb, b_len)
            && fits(m, n, self.ldc, c_len)
    }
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
}
