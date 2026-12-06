//! Named options and shape diagnostics for the matrix convenience methods.

use crate::{level2, level3, MatrixError, MatrixMut, MatrixRef, MatrixScalar, Transpose};
use std::fmt;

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

pub(crate) fn check_gemm(
    a: (usize, usize),
    b: (usize, usize),
    actual: (usize, usize),
) -> Result<(), OperationError> {
    if a.1 != b.0 {
        return Err(OperationError::InnerDimension {
            a_cols: a.1,
            b_rows: b.0,
        });
    }
    let expected = (a.0, b.1);
    if expected != actual {
        return Err(OperationError::OutputShape { expected, actual });
    }
    Ok(())
}

impl<T: MatrixScalar> MatrixRef<'_, T> {
    /// Computes C = alpha × op(A) × op(B) + beta × C using named options.
    ///
    /// Shape errors are reported before C is written.
    pub fn mul_mat_into_with(
        self,
        rhs: MatrixRef<'_, T>,
        out: MatrixMut<'_, T>,
        options: GemmOptions<T>,
    ) -> Result<(), OperationError> {
        check_gemm(
            level3::shape(&self, options.op_a),
            level3::shape(&rhs, options.op_b),
            (out.rows(), out.cols()),
        )?;
        level3::gemm(
            options.alpha,
            self,
            options.op_a,
            rhs,
            options.op_b,
            options.beta,
            out,
        )?;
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
        let (rows, cols) = level3::shape(&self, options.op);
        for (operand, expected, actual) in [("x", cols, x.len()), ("y", rows, y.len())] {
            if expected != actual {
                return Err(OperationError::VectorLength {
                    operand,
                    expected,
                    actual,
                });
            }
        }
        level2::gemv(options.op, options.alpha, self, x, options.beta, y)?;
        Ok(())
    }
}
