//! Named options and shape diagnostics for the matrix convenience methods.

#[cfg(feature = "sme2-gemm")]
use crate::Triangle;
use crate::{
    level2, level3, MatrixError, MatrixMut, MatrixOutput, MatrixRef, MatrixScalar, Transpose,
};
use std::fmt;

#[cfg(feature = "sme2-gemm")]
pub struct RankKOptions<T> {
    pub(crate) alpha: T,
    pub(crate) beta: T,
    pub(crate) op: Transpose,
    pub(crate) triangle: Triangle,
    pub(crate) hermitian: bool,
}

/// Why a checked matrix operation could not run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperationError {
    /// Columns of the effective A do not match the rows of the effective B.
    InnerDimension {
        /// Columns of A after applying its transpose option.
        a_cols: usize,
        /// Rows of B after applying its transpose option.
        b_rows: usize,
    },
    /// The output view has the wrong (rows, columns).
    OutputShape {
        /// Required shape.
        expected: (usize, usize),
        /// Supplied shape.
        actual: (usize, usize),
    },
    /// A vector operand has the wrong length.
    VectorLength {
        /// Operand name, either x or y.
        operand: &'static str,
        /// Required element count.
        expected: usize,
        /// Supplied element count.
        actual: usize,
    },
    /// Another error from the underlying matrix operation.
    Matrix(MatrixError),
}

impl fmt::Display for OperationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InnerDimension { a_cols, b_rows } => {
                write!(
                    f,
                    "A has {a_cols} effective columns but B has {b_rows} effective rows"
                )
            }
            Self::OutputShape { expected, actual } => write!(
                f,
                "C has shape {} × {} but expected {} × {}",
                actual.0, actual.1, expected.0, expected.1
            ),
            Self::VectorLength {
                operand,
                expected,
                actual,
            } => {
                write!(f, "{operand} has length {actual} but expected {expected}")
            }
            Self::Matrix(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for OperationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Matrix(error) => Some(error),
            _ => None,
        }
    }
}

impl From<MatrixError> for OperationError {
    fn from(error: MatrixError) -> Self {
        Self::Matrix(error)
    }
}

/// Options for [`MatrixRef::mul_mat_into_with`]. The default overwrites C
/// with A × B.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemmOptions<T> {
    /// Product multiplier.
    pub alpha: T,
    /// Existing output multiplier. Zero does not read C.
    pub beta: T,
    /// How to read A.
    pub op_a: Transpose,
    /// How to read B.
    pub op_b: Transpose,
}

impl<T: MatrixScalar> Default for GemmOptions<T> {
    fn default() -> Self {
        Self {
            alpha: T::one(),
            beta: T::zero(),
            op_a: Transpose::None,
            op_b: Transpose::None,
        }
    }
}

/// Options for [`MatrixRef::mul_vec_into_with`]. The default overwrites y
/// with A × x for nonempty A.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemvOptions<T> {
    /// Product multiplier.
    pub alpha: T,
    /// Existing output multiplier. Zero does not read y.
    pub beta: T,
    /// How to read A.
    pub op: Transpose,
}

impl<T: MatrixScalar> Default for GemvOptions<T> {
    fn default() -> Self {
        Self {
            alpha: T::one(),
            beta: T::zero(),
            op: Transpose::None,
        }
    }
}

#[derive(Clone, Copy)]
pub struct GemmSize {
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
}

impl GemmSize {
    #[inline]
    pub(crate) fn from_inputs<T>(
        a: MatrixRef<'_, T>,
        b: MatrixRef<'_, T>,
        op_a: Transpose,
        op_b: Transpose,
    ) -> (Self, usize) {
        Self::from_shapes(a.op_shape(op_a), b.op_shape(op_b))
    }

    #[inline]
    pub(crate) fn from_shapes(
        (m, k): (usize, usize),
        (b_rows, n): (usize, usize),
    ) -> (Self, usize) {
        (Self { m, n, k }, b_rows)
    }

    #[inline]
    pub(crate) fn check_inner(self, b_rows: usize) -> Result<(), OperationError> {
        if self.k != b_rows {
            return Err(OperationError::InnerDimension {
                a_cols: self.k,
                b_rows,
            });
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn check_output(
        self,
        b_rows: usize,
        actual: (usize, usize),
    ) -> Result<(), OperationError> {
        self.check_inner(b_rows)?;
        let expected = (self.m, self.n);
        if expected != actual {
            return Err(OperationError::OutputShape { expected, actual });
        }
        Ok(())
    }

    #[cfg(any(feature = "threading", feature = "sme2-gemm"))]
    pub(crate) fn with_rows(self, m: usize) -> Self {
        Self { m, ..self }
    }
}

/// Resolves inferred output storage and validates its shape before dispatch.
#[inline]
pub(crate) fn prepare_gemm<'out, T>(
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    out: MatrixOutput<'out, T>,
    options: &GemmOptions<T>,
) -> Result<(GemmSize, MatrixMut<'out, T>), OperationError> {
    let (size, b_rows) = GemmSize::from_inputs(a, b, options.op_a, options.op_b);
    let out = out.into_view(size.m, size.n)?;
    size.check_output(b_rows, out.shape())?;
    Ok((size, out))
}

fn check_gemv(rows: usize, cols: usize, x: usize, y: usize) -> Result<(), OperationError> {
    for (operand, expected, actual) in [("x", cols, x), ("y", rows, y)] {
        if expected != actual {
            return Err(OperationError::VectorLength {
                operand,
                expected,
                actual,
            });
        }
    }
    Ok(())
}

impl<T: MatrixScalar> MatrixRef<'_, T> {
    /// Computes C = alpha × op(A) × op(B) + beta × C using named options.
    ///
    /// The shape of a dense output buffer is inferred after transposing
    /// the inputs. Shape errors are reported before C is written.
    #[inline]
    pub fn mul_mat_into_with<'out>(
        self,
        rhs: MatrixRef<'_, T>,
        out: impl Into<MatrixOutput<'out, T>>,
        options: GemmOptions<T>,
    ) -> Result<(), OperationError>
    where
        T: 'out,
    {
        let (size, out) = prepare_gemm(self, rhs, out.into(), &options)?;
        level3::gemm_checked(size, self, rhs, out, options);
        Ok(())
    }

    /// Computes y = alpha × op(A) × x + beta × y using named options.
    ///
    /// Like [`level2::gemv`], an A with either dimension zero leaves y
    /// unchanged. Use [`Self::mul_vec_into`] for an unscaled product that
    /// writes zeros when the inner dimension is empty.
    pub fn mul_vec_into_with(
        self,
        x: &[T],
        y: &mut [T],
        options: GemvOptions<T>,
    ) -> Result<(), OperationError> {
        let (rows, cols) = self.op_shape(options.op);
        check_gemv(rows, cols, x.len(), y.len())?;
        level2::gemv_checked(options.op, options.alpha, self, x, options.beta, y);
        Ok(())
    }
}

/// Backend used by an opt-in GEMV call.
#[cfg(feature = "sme2-gemv")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemvBackend {
    /// The portable Rust implementation.
    Portable,
    /// The native SME2 FP64 kernel.
    Sme2,
}

#[cfg(feature = "sme2-gemv")]
impl MatrixRef<'_, f64> {
    /// Computes FP64 GEMV with an explicit preference for SME2.
    /// A missing or unsupported SME handle uses portable Rust.
    ///
    /// Pass the result of a single SME detection across repeated calls.
    /// Shapes outside the native kernels' tuned ranges use portable Rust.
    pub fn mul_vec_into_with_sme(
        self,
        x: &[f64],
        y: &mut [f64],
        options: GemvOptions<f64>,
        sme: Option<&crate::sme::Sme>,
    ) -> Result<GemvBackend, OperationError> {
        let (rows, cols) = self.op_shape(options.op);
        check_gemv(rows, cols, x.len(), y.len())?;
        if let Some(sme) = sme {
            let kernel = match options.op {
                Transpose::None => crate::sme::Sme::try_gemv,
                _ => crate::sme::Sme::try_gemv_transposed,
            };
            let ran = kernel(
                sme,
                self.rows(),
                self.cols(),
                self.row_stride(),
                options.alpha,
                self.backing_slice(),
                x,
                options.beta,
                y,
            )
            .map_err(|_| MatrixError::InvalidLayout)?;
            if ran {
                return Ok(GemvBackend::Sme2);
            }
        }
        level2::gemv_checked(options.op, options.alpha, self, x, options.beta, y);
        Ok(GemvBackend::Portable)
    }
}

#[cfg(feature = "sme2-gemv")]
impl MatrixRef<'_, f32> {
    /// Computes FP32 GEMV using SME2 when the supplied handle and shape qualify.
    pub fn mul_vec_into_with_sme_f32(
        self,
        x: &[f32],
        y: &mut [f32],
        options: GemvOptions<f32>,
        sme: Option<&crate::sme::Sme>,
    ) -> Result<GemvBackend, OperationError> {
        let (rows, cols) = self.op_shape(options.op);
        check_gemv(rows, cols, x.len(), y.len())?;
        if let Some(sme) = sme {
            if sme
                .try_gemv_f32(
                    self.rows(),
                    self.cols(),
                    self.row_stride(),
                    options.alpha,
                    self.backing_slice(),
                    x,
                    options.beta,
                    y,
                    options.op != Transpose::None,
                )
                .map_err(|_| MatrixError::InvalidLayout)?
            {
                return Ok(GemvBackend::Sme2);
            }
        }
        level2::gemv_checked(options.op, options.alpha, self, x, options.beta, y);
        Ok(GemvBackend::Portable)
    }
}
