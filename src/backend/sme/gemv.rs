//! Checked SME GEMV and the explicit handle-based compatibility methods.

use crate::{
    backend::GemvCall, level2, ops::check_gemv, sme::Sme, GemvBackend, GemvOptions, MatrixError,
    MatrixRef, OperationError, Transpose,
};

pub(super) fn try_f32(sme: &Sme, call: GemvCall<'_, f32>) -> Result<bool, OperationError> {
    let GemvCall { a, x, y, options } = call;
    sme.try_gemv_f32(
        a.rows(),
        a.cols(),
        a.row_stride(),
        options.alpha,
        a.backing_slice(),
        x,
        options.beta,
        y,
        options.op != Transpose::None,
    )
    .map_err(|_| MatrixError::InvalidLayout.into())
}

pub(super) fn try_f64(sme: &Sme, call: GemvCall<'_, f64>) -> Result<bool, OperationError> {
    let GemvCall { a, x, y, options } = call;
    let kernel = match options.op {
        Transpose::None => Sme::try_gemv,
        _ => Sme::try_gemv_transposed,
    };
    kernel(
        sme,
        a.rows(),
        a.cols(),
        a.row_stride(),
        options.alpha,
        a.backing_slice(),
        x,
        options.beta,
        y,
    )
    .map_err(|_| MatrixError::InvalidLayout.into())
}

macro_rules! explicit_gemv {
    ($method:ident, $scalar:ty, $kernel:ident, $doc:literal) => {
        impl MatrixRef<'_, $scalar> {
            #[doc = $doc]
            ///
            /// Pass the result of a single detection across repeated calls.
            /// The portable kernel handles missing handles and declined jobs.
            pub fn $method(
                self,
                x: &[$scalar],
                y: &mut [$scalar],
                options: GemvOptions<$scalar>,
                sme: Option<&Sme>,
            ) -> Result<GemvBackend, OperationError> {
                let (rows, cols) = self.op_shape(options.op);
                check_gemv(rows, cols, x.len(), y.len())?;
                if let Some(sme) = sme {
                    if $kernel(
                        sme,
                        GemvCall {
                            a: self,
                            x,
                            y,
                            options,
                        },
                    )? {
                        return Ok(GemvBackend::Sme2);
                    }
                }
                level2::gemv_checked(options.op, options.alpha, self, x, options.beta, y);
                Ok(GemvBackend::Portable)
            }
        }
    };
}

explicit_gemv!(
    mul_vec_into_with_sme_f32,
    f32,
    try_f32,
    "Computes FP32 GEMV with an explicit preference for SME2."
);
explicit_gemv!(
    mul_vec_into_with_sme,
    f64,
    try_f64,
    "Computes FP64 GEMV with an explicit preference for SME2."
);
