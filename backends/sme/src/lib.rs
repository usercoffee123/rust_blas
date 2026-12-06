#![deny(unsafe_op_in_unsafe_fn)]
//! Opt-in, checked access to the Arm SME FP32 GEMM kernel.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
extern "C" {
    fn sme_f32_available() -> std::ffi::c_int;
    fn sme_sgemm(m: usize, n: usize, k: usize, a: *const f32, b: *const f32, c: *mut f32);
}

/// An operand or scratch buffer does not match the requested dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapeMismatch;

impl std::fmt::Display for ShapeMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SME GEMM buffer lengths do not match dimensions")
    }
}
impl std::error::Error for ShapeMismatch {}

/// A handle to the optional Arm SME backend.
pub struct Sme {
    _private: (),
}

impl Sme {
    /// Returns a handle only if macOS reports SME support on this process's CPU.
    /// Always returns `None` on other targets.
    pub fn detect() -> Option<Self> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // SAFETY: This scalar function only queries an OS feature flag.
            if unsafe { sme_f32_available() } != 0 {
                return Some(Self { _private: () });
            }
        }
        None
    }

    /// Overwrites row-major C (m × n) with A (m × k) times B (k × n).
    ///
    /// A, B and C must have exactly their logical lengths and scratch must
    /// have exactly m × k elements. Reuse scratch between calls to avoid
    /// allocation. This kernel does not support strides, transposition or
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
        if m.checked_mul(k) != Some(a.len())
            || scratch.len() != a.len()
            || k.checked_mul(n) != Some(b.len())
            || m.checked_mul(n) != Some(c.len())
        {
            return Err(ShapeMismatch);
        }
        if m == 0 || n == 0 {
            return Ok(());
        }
        if k == 0 {
            c.fill(0.);
            return Ok(());
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            for i in (0..m).step_by(32) {
                for p in (0..k).step_by(32) {
                    for r in i..(i + 32).min(m) {
                        for q in p..(p + 32).min(k) {
                            scratch[q * m + r] = a[r * k + q];
                        }
                    }
                }
            }
            // SAFETY: This handle was created only after the OS reported SME.
            // Checked lengths cover each row-major operand and the packed A.
            // Rust's borrows keep the buffers live and the output disjoint.
            unsafe { sme_sgemm(m, n, k, scratch.as_ptr(), b.as_ptr(), c.as_mut_ptr()) }
            Ok(())
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        unreachable!("Sme::detect cannot construct a handle on this target")
    }
}
