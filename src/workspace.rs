//! View-based dispatch and reusable scratch for repeated GEMM.

use crate::{ops::check_gemm, MatrixMut, MatrixRef, OperationError};

/// Kernel used by a successful workspace multiplication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmBackend {
    /// The portable Rust kernel.
    Portable,
    /// The opt-in Arm SME backend.
    Sme,
}

/// Reusable workspace for matrix multiplication with reusable scratch.
///
/// Shapes come from checked views. The default selects the portable
/// implementation. Use [`Self::prefer_sme`] to request hardware acceleration.
#[derive(Default)]
pub struct GemmWorkspace {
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

impl GemmWorkspace {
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

    /// Overwrites C with A × B and reports which backend was selected.
    ///
    /// SME needs contiguous views. The workspace grows its scratch buffers
    /// on demand and reuses them for subsequent calls. If allocation fails,
    /// or an operand is padded, it uses portable Rust. Shape errors leave C
    /// unchanged.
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
    /// shapes and unsupported CPUs use portable Rust.
    #[cfg(feature = "sme2-gemm")]
    pub fn multiply_f64_into_with(
        &mut self,
        a: MatrixRef<'_, f64>,
        b: MatrixRef<'_, f64>,
        mut out: MatrixMut<'_, f64>,
        options: crate::GemmOptions<f64>,
    ) -> Result<GemmBackend, OperationError> {
        use crate::{level3::shape, Transpose};
        let (m, k) = shape(&a, options.op_a);
        let (bk, n) = shape(&b, options.op_b);
        check_gemm((m, k), (bk, n), (out.rows(), out.cols()))?;
        if options.alpha != 0. && m.min(n).min(k) >= 32 {
            let ta = options.op_a != Transpose::None;
            let tb = options.op_b != Transpose::None;
            if let (Some(sme), Some(alen), Some(blen)) = (
                self.sme.as_ref().filter(|sme| sme.supports_f64_gemm()),
                m.checked_mul(k),
                k.checked_mul(if tb { n.min(32) } else { 0 }),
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
