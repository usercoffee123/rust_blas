#![deny(unsafe_op_in_unsafe_fn)]
//! Opt-in, checked access to the Arm SME FP32 GEMM kernel.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
extern "C" {
    fn blas_rust_sme_pack_a(m: usize, k: usize, a: *const f32, packed: *mut f32);
    fn sme_f32_available() -> std::ffi::c_int;
    fn sme_grouped_available() -> std::ffi::c_int;
    fn sme_sgemm_grouped(
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        scratch: *mut f32,
        columns: usize,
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

/// An operand or scratch buffer does not match the requested dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapeMismatch;

impl std::fmt::Display for ShapeMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SME GEMM buffer lengths do not match dimensions")
    }
}
impl std::error::Error for ShapeMismatch {}

const TILE: usize = 32;
const GROUP_MIN: usize = 1536;
const DEFAULT_B_SCRATCH: usize = 2 * 1024 * 1024; // floats (8 MiB)
const MAX_GROUP_COLUMNS: usize = 1024;

/// A handle to the optional Arm SME backend.
pub struct Sme {
    grouped: bool,
}

impl Sme {
    /// Returns a handle only if macOS reports SME support on this process's CPU.
    /// Always returns `None` on other targets.
    pub fn detect() -> Option<Self> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // SAFETY: This scalar function only queries an OS feature flag.
            if unsafe { sme_f32_available() } != 0 {
                // SAFETY: RD-SVL is available after the OS SME check.
                let grouped = unsafe { sme_grouped_available() } != 0;
                return Some(Self { grouped });
            }
        }
        None
    }

    /// Recommended number of f32 elements for reusable B scratch.
    ///
    /// Returns zero for shapes that use the original kernel. The default
    /// scratch requirement is capped at 8 MiB.
    pub fn recommended_b_scratch_len(&self, m: usize, n: usize, k: usize) -> usize {
        let target = if k >= 3072 { 512 } else { 1024 };
        self.group_columns(m, n, k, DEFAULT_B_SCRATCH).min(target) * k
    }

    fn group_columns(&self, m: usize, n: usize, k: usize, scratch_len: usize) -> usize {
        if !self.grouped || m.min(n).min(k) < GROUP_MIN {
            return 0;
        }
        (scratch_len / k).min(n).min(MAX_GROUP_COLUMNS) / TILE * TILE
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
        let packed = self.pack_a_checked(m, k, a, scratch);
        self.mul_packed_checked(n, &packed, b, c, b_scratch);
        Ok(())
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

    fn pack_a_checked<'a>(
        &self,
        m: usize,
        k: usize,
        a: &[f32],
        scratch: &'a mut [f32],
    ) -> PackedA<'a> {
        if m != 0 && k != 0 {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            // SAFETY: The checked product is the exact length of both slices.
            // The immutable input and writable output are disjoint by borrowing.
            unsafe {
                blas_rust_sme_pack_a(m, k, a.as_ptr(), scratch.as_mut_ptr())
            }
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            {
                let _ = a;
                unreachable!("Sme::detect cannot construct a handle on this target");
            }
        }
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
            if columns != 0 {
                // SAFETY: Checked sizes cover each matrix. Group columns
                // are tile-aligned, with columns*k <= scratch.len(). The
                // checked layout of packed A and exclusive borrows keep all
                // writes in disjoint buffers. C rechecks the streaming width.
                unsafe {
                    sme_sgemm_grouped(
                        m,
                        n,
                        k,
                        data.as_ptr(),
                        b.as_ptr(),
                        c.as_mut_ptr(),
                        scratch.as_mut_ptr(),
                        columns,
                    )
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
