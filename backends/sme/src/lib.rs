#![deny(unsafe_op_in_unsafe_fn)]
//! Opt-in, checked access to the Arm SME FP32 GEMM kernel.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
extern "C" {
    fn blas_rust_sme_pack_a(m: usize, k: usize, a: *const f32, packed: *mut f32);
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
        let packed = self.pack_a(m, k, a, scratch)?;
        self.mul_packed_into(n, &packed, b, c)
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
        if m != 0 && k != 0 {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            // SAFETY: The checked product is the exact length of both slices.
            // The immutable input and writable output are disjoint by borrowing.
            unsafe {
                blas_rust_sme_pack_a(m, k, a.as_ptr(), scratch.as_mut_ptr())
            }
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            unreachable!("Sme::detect cannot construct a handle on this target");
        }
        Ok(PackedA {
            m,
            k,
            data: scratch,
        })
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
        let PackedA { m, k, data } = *packed;
        if k.checked_mul(n) != Some(b.len()) || m.checked_mul(n) != Some(c.len()) {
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
            // SAFETY: The OS reported SME. PackedA guarantees its checked
            // dimensions and layout. The remaining lengths and Rust borrows
            // establish live input buffers and a disjoint, writable output.
            unsafe { sme_sgemm(m, n, k, data.as_ptr(), b.as_ptr(), c.as_mut_ptr()) }
            Ok(())
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = data;
            unreachable!("Sme::detect cannot construct a handle on this target")
        }
    }
}

/// An SME left operand packed into caller-provided scratch storage.
pub struct PackedA<'a> {
    m: usize,
    k: usize,
    data: &'a [f32],
}
