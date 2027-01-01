//! Checked BLAS and LAPACK on borrowed `ndarray` views.
//!
//! Use [`solve_vec`] for a single vector, or [`NdarrayWorkspace::lu_factor`]
//! and [`NdarrayWorkspace::solve_factored_vec_in_place`] to reuse a factor.
//!
//! GEMM can borrow compact row-major and column-major matrices directly,
//! including transposed views. Most factorizations borrow compact row-major
//! storage directly. Use [`CopyPolicy::Allow`] for operations that need to
//! pack an operand, such as LU on column-major storage or a view that skips
//! elements. The adapter writes back only elements belonging to the supplied
//! views. Reuse the workspace to reuse its packing buffers.

use std::fmt;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1, ArrayViewMut2, Axis};

use crate::{
    lapack::{Eigenvectors, LapackError, LapackScalar, SvdScalar},
    linalg::{check_solve_inputs, check_square, solve_owned, Cholesky, Lu, Matrix, QrScalar},
    ops::GemmSize,
    GemmBackend, GemmOptions, LinearAlgebraWorkspace, MatrixError, MatrixMut, MatrixRef,
    MatrixScalar, OperationError, Side, Transpose, Triangle,
};

/// Whether an operation may pack a matrix view into workspace storage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CopyPolicy {
    /// Reject views that would require packing for this operation.
    #[default]
    Reject,
    /// Pack views as needed and copy back the logical elements of mutable views.
    Allow,
}

/// Errors from adapting array views or executing their underlying operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NdarrayError {
    /// The operand would need packing under the current copy policy.
    CopyRequired {
        /// Name of the operand that would need packing.
        operand: &'static str,
    },
    /// Temporary storage for a packed operand could not be allocated.
    Allocation {
        /// Name of the operand that would need packing.
        operand: &'static str,
    },
    /// The BLAS operation failed.
    Blas(OperationError),
    /// The LAPACK operation failed.
    Lapack(LapackError),
}

impl fmt::Display for NdarrayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CopyRequired { operand } => {
                write!(f, "{operand} requires packing for this operation (use CopyPolicy::Allow or a compatible layout)")
            }
            Self::Allocation { operand } => {
                write!(f, "cannot allocate packing storage for {operand}")
            }
            Self::Blas(err) => err.fmt(f),
            Self::Lapack(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for NdarrayError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Blas(err) => Some(err),
            Self::Lapack(err) => Some(err),
            _ => None,
        }
    }
}

impl From<OperationError> for NdarrayError {
    fn from(error: OperationError) -> Self {
        Self::Blas(error)
    }
}

impl From<MatrixError> for NdarrayError {
    fn from(error: MatrixError) -> Self {
        Self::Blas(error.into())
    }
}

impl From<LapackError> for NdarrayError {
    fn from(error: LapackError) -> Self {
        Self::Lapack(error)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Order {
    Row,
    Column,
}

impl Order {
    fn compact((rows, cols): (usize, usize), strides: &[isize]) -> Option<Self> {
        if rows == 0
            || cols == 0
            || (cols <= 1 || strides[1] == 1)
                && (rows <= 1 || usize::try_from(strides[0]) == Ok(cols))
        {
            Some(Self::Row)
        } else if (rows <= 1 || strides[0] == 1)
            && (cols <= 1 || usize::try_from(strides[1]) == Ok(rows))
        {
            Some(Self::Column)
        } else {
            None
        }
    }

    fn stored_shape(self, (rows, cols): (usize, usize)) -> (usize, usize) {
        match self {
            Self::Row => (rows, cols),
            Self::Column => (cols, rows),
        }
    }
}

fn packing_buffer<'a, T: MatrixScalar>(
    scratch: &'a mut Vec<T>,
    (rows, cols): (usize, usize),
    policy: CopyPolicy,
    operand: &'static str,
) -> Result<&'a mut [T], NdarrayError> {
    if policy == CopyPolicy::Reject {
        return Err(NdarrayError::CopyRequired { operand });
    }
    let len = rows.checked_mul(cols).ok_or(MatrixError::SizeOverflow)?;
    scratch
        .try_reserve_exact(len.saturating_sub(scratch.len()))
        .map_err(|_| NdarrayError::Allocation { operand })?;
    scratch.resize(len, T::zero());
    Ok(scratch)
}

fn copy_array<T: MatrixScalar>(
    view: ArrayView2<'_, T>,
    operand: &'static str,
) -> Result<Matrix<T>, NdarrayError> {
    let mut data = Vec::new();
    data.try_reserve_exact(view.len())
        .map_err(|_| NdarrayError::Allocation { operand })?;
    data.extend(view.iter().copied());
    let (rows, cols) = view.dim();
    Ok(Matrix::from_vec(data, rows, cols)?)
}

fn into_array<T>(matrix: Matrix<T>) -> Result<Array2<T>, NdarrayError> {
    let shape = matrix.shape();
    Array2::from_shape_vec(shape, matrix.into_vec()).map_err(|_| MatrixError::SizeOverflow.into())
}

fn row_input<'a, T: MatrixScalar>(
    input: ArrayView2<'a, T>,
    scratch: &'a mut Vec<T>,
    policy: CopyPolicy,
    operand: &'static str,
) -> Result<MatrixRef<'a, T>, NdarrayError> {
    let (rows, cols) = input.dim();
    if rows == 0 || cols == 0 {
        return Ok(MatrixRef::new(&[], rows, cols)?);
    }
    if input.is_standard_layout() {
        let values = input
            .to_slice_memory_order()
            .ok_or(MatrixError::InvalidLayout)?;
        return Ok(MatrixRef::new(values, rows, cols)?);
    }
    let values = packing_buffer(scratch, (rows, cols), policy, operand)?;
    ArrayViewMut2::from_shape(input.dim(), &mut *values)
        .expect("packing buffer has the view's shape")
        .assign(&input);
    Ok(MatrixRef::new(values, rows, cols)?)
}

enum Output<'a, T> {
    Borrowed(MatrixMut<'a, T>),
    Packed {
        view: ArrayViewMut2<'a, T>,
        data: &'a mut [T],
    },
}

enum OutputAccess {
    ReadWrite,
    WriteOnly,
}

impl<'a, T: MatrixScalar> Output<'a, T> {
    fn new(
        view: ArrayViewMut2<'a, T>,
        order: Option<Order>,
        scratch: &'a mut Vec<T>,
        policy: CopyPolicy,
        operand: &'static str,
        access: OutputAccess,
    ) -> Result<Self, NdarrayError> {
        let shape = view.dim();
        if shape.0 == 0 || shape.1 == 0 {
            return Ok(Self::Borrowed(MatrixMut::new(&mut [], shape.0, shape.1)?));
        }
        if let Some(order) = order {
            let (rows, cols) = order.stored_shape(shape);
            let values = view
                .into_slice_memory_order()
                .ok_or(MatrixError::InvalidLayout)?;
            return Ok(Self::Borrowed(MatrixMut::new(values, rows, cols)?));
        }
        let data = packing_buffer(scratch, shape, policy, operand)?;
        if matches!(access, OutputAccess::ReadWrite) {
            ArrayViewMut2::from_shape(shape, &mut *data)
                .expect("packing buffer has the view's shape")
                .assign(&view);
        }
        Ok(Self::Packed { view, data })
    }

    fn row(
        view: ArrayViewMut2<'a, T>,
        scratch: &'a mut Vec<T>,
        policy: CopyPolicy,
        operand: &'static str,
    ) -> Result<Self, NdarrayError> {
        Self::row_with_access(view, scratch, policy, operand, OutputAccess::ReadWrite)
    }

    fn row_with_access(
        view: ArrayViewMut2<'a, T>,
        scratch: &'a mut Vec<T>,
        policy: CopyPolicy,
        operand: &'static str,
        access: OutputAccess,
    ) -> Result<Self, NdarrayError> {
        let order = Order::compact(view.dim(), view.strides()).filter(|order| *order == Order::Row);
        Self::new(view, order, scratch, policy, operand, access)
    }

    fn matrix(&mut self) -> MatrixMut<'_, T> {
        match self {
            Self::Borrowed(view) => view.reborrow(),
            Self::Packed { view, data } => {
                let (rows, cols) = view.dim();
                MatrixMut::new(data, rows, cols).expect("packing buffer has the view's shape")
            }
        }
    }

    fn copy_back(self) {
        if let Self::Packed { mut view, data } = self {
            let packed = ArrayView2::from_shape(view.dim(), &*data)
                .expect("packing buffer has the view's shape");
            view.assign(&packed);
        }
    }

    /// Applies an in-place operation and writes back partial results on error.
    fn update<R>(
        mut self,
        run: impl FnOnce(MatrixMut<'_, T>) -> Result<R, LapackError>,
    ) -> Result<R, NdarrayError> {
        let result = run(self.matrix());
        self.copy_back();
        Ok(result?)
    }
}

fn flip_triangle(triangle: Triangle) -> Triangle {
    match triangle {
        Triangle::Upper => Triangle::Lower,
        Triangle::Lower => Triangle::Upper,
    }
}

fn real_scalar<T: MatrixScalar>() -> bool {
    // The supported complex types store two real components.
    std::mem::size_of::<T>() == std::mem::size_of::<T::Real>()
}

fn conjugate<T: MatrixScalar>(matrix: &mut MatrixMut<'_, T>) {
    for index in 0..matrix.rows() {
        for value in matrix.row_mut(index) {
            *value = value.conj();
        }
    }
}

fn solve_rhs<T: MatrixScalar>(
    b: ArrayViewMut2<'_, T>,
    scratch: &mut Vec<T>,
    policy: CopyPolicy,
    mut solve: impl FnMut(MatrixMut<'_, T>) -> Result<(), LapackError>,
) -> Result<(), NdarrayError> {
    let shape = b.dim();
    if policy == CopyPolicy::Reject && Order::compact(shape, b.strides()) == Some(Order::Column) {
        // Each column is a separate contiguous right-hand side. When packing
        // is allowed, keep the right-hand sides together for a blocked solve.
        let data = b
            .into_slice_memory_order()
            .ok_or(MatrixError::InvalidLayout)?;
        for column in data.chunks_exact_mut(shape.0) {
            solve(MatrixMut::column(column))?;
        }
    } else {
        Output::row(b, scratch, policy, "b")?.update(solve)?;
    }
    Ok(())
}

fn gemm_input<'a, T: MatrixScalar>(
    view: ArrayView2<'a, T>,
    op: Transpose,
    output_order: Order,
    scratch: &'a mut Vec<T>,
    policy: CopyPolicy,
    operand: &'static str,
) -> Result<(MatrixRef<'a, T>, Transpose), NdarrayError> {
    let shape = view.dim();
    let conjugate = op == Transpose::ConjugateTranspose && !real_scalar::<T>();
    let transpose_view = (op != Transpose::None) ^ (output_order == Order::Column);
    if view.is_empty() {
        let (rows, cols) = effective_shape(shape, transpose_view);
        return Ok((MatrixRef::new(&[], rows, cols)?, Transpose::None));
    }
    if let Some(order) = Order::compact(shape, view.strides()) {
        let transpose_storage = transpose_view ^ (order == Order::Column);
        let operation = match (transpose_storage, conjugate) {
            (false, false) => Some(Transpose::None),
            (true, false) => Some(Transpose::Transpose),
            (true, true) => Some(Transpose::ConjugateTranspose),
            (false, true) => None,
        };
        if let Some(operation) = operation {
            let (rows, cols) = order.stored_shape(shape);
            let values = view
                .to_slice_memory_order()
                .ok_or(MatrixError::InvalidLayout)?;
            return Ok((MatrixRef::new(values, rows, cols)?, operation));
        }
    }

    let (rows, cols) = effective_shape(shape, transpose_view);
    let packed = packing_buffer(scratch, (rows, cols), policy, operand)?;
    let view = if transpose_view {
        view.reversed_axes()
    } else {
        view
    };
    let mut target = ArrayViewMut2::from_shape((rows, cols), &mut *packed)
        .expect("packing buffer has the view's shape");
    if conjugate {
        target.zip_mut_with(&view, |dest, &source| *dest = source.conj());
    } else {
        target.assign(&view);
    }
    Ok((MatrixRef::new(packed, rows, cols)?, Transpose::None))
}

fn effective_shape((rows, cols): (usize, usize), transpose: bool) -> (usize, usize) {
    if transpose {
        (cols, rows)
    } else {
        (rows, cols)
    }
}

/// Reusable Rust BLAS and LAPACK workspace for matrices borrowed from `ndarray`.
///
/// One workspace serves one scalar type. It owns the ordinary Rust linear
/// algebra workspace and reusable packing buffers.
pub struct NdarrayWorkspace<T> {
    inner: LinearAlgebraWorkspace,
    policy: CopyPolicy,
    scratch: [Vec<T>; 3],
}

impl<T: MatrixScalar + 'static> Default for NdarrayWorkspace<T> {
    fn default() -> Self {
        Self::portable()
    }
}

impl<T: MatrixScalar + 'static> NdarrayWorkspace<T> {
    /// Builds a workspace that prefers available acceleration and rejects copies.
    pub fn new() -> Self {
        Self::with_workspace(LinearAlgebraWorkspace::new(), CopyPolicy::Reject)
    }

    /// Builds a portable workspace that rejects copies.
    pub fn portable() -> Self {
        Self::with_workspace(LinearAlgebraWorkspace::portable(), CopyPolicy::Reject)
    }

    /// Adapts an existing workspace and selects the copy policy for its array calls.
    pub fn with_workspace(inner: LinearAlgebraWorkspace, policy: CopyPolicy) -> Self {
        Self {
            inner,
            policy,
            scratch: std::array::from_fn(|_| Vec::new()),
        }
    }

    /// Sets the packing policy while preserving the allocated workspace.
    pub fn with_copy_policy(mut self, policy: CopyPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Borrows the core workspace for configuration or low-level Rust calls.
    pub fn workspace_mut(&mut self) -> &mut LinearAlgebraWorkspace {
        &mut self.inner
    }

    /// Computes the matrix product into a new row-major array.
    pub fn matmul(
        &mut self,
        a: ArrayView2<'_, T>,
        b: ArrayView2<'_, T>,
    ) -> Result<Array2<T>, NdarrayError> {
        let (size, b_rows) = GemmSize::from_shapes(a.dim(), b.dim());
        size.check_inner(b_rows)?;
        let storage = Matrix::zeros(size.m, size.n)
            .map_err(|_| NdarrayError::Allocation { operand: "out" })?;
        let mut out = into_array(storage)?;
        self.mul_mat_into(a, b, out.view_mut())?;
        Ok(out)
    }

    /// Computes the matrix product into the supplied output view.
    pub fn mul_mat_into(
        &mut self,
        a: ArrayView2<'_, T>,
        b: ArrayView2<'_, T>,
        out: ArrayViewMut2<'_, T>,
    ) -> Result<GemmBackend, NdarrayError> {
        self.mul_mat_into_with(a, b, out, GemmOptions::default())
    }

    /// Computes `out = alpha × op(a) × op(b) + beta × out`.
    ///
    /// Compact column-major outputs use the transposed product with the
    /// operand order reversed. A complex operand that would need a
    /// conjugate without a transpose requires packing.
    pub fn mul_mat_into_with(
        &mut self,
        a: ArrayView2<'_, T>,
        b: ArrayView2<'_, T>,
        out: ArrayViewMut2<'_, T>,
        mut options: GemmOptions<T>,
    ) -> Result<GemmBackend, NdarrayError> {
        let (size, b_rows) = GemmSize::from_shapes(
            effective_shape(a.dim(), options.op_a != Transpose::None),
            effective_shape(b.dim(), options.op_b != Transpose::None),
        );
        size.check_output(b_rows, out.dim())?;

        let order = Order::compact(out.dim(), out.strides());
        let output_order = order.unwrap_or(Order::Row);
        let [a_scratch, b_scratch, out_scratch] = &mut self.scratch;
        let (mut a, op_a) = gemm_input(a, options.op_a, output_order, a_scratch, self.policy, "a")?;
        let (mut b, op_b) = gemm_input(b, options.op_b, output_order, b_scratch, self.policy, "b")?;
        let access = if options.beta == T::zero() {
            OutputAccess::WriteOnly
        } else {
            OutputAccess::ReadWrite
        };
        let mut out = Output::new(out, order, out_scratch, self.policy, "out", access)?;
        options.op_a = op_a;
        options.op_b = op_b;
        if output_order == Order::Column {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut options.op_a, &mut options.op_b);
        }
        let result = self.inner.mul_mat_into_with(a, b, out.matrix(), options)?;
        out.copy_back();
        Ok(result)
    }
}

/// Solves a square system for one vector using a portable LU workspace.
///
/// Accepts any input layout and returns a new vector. Both inputs are preserved.
/// Returns a LAPACK error for incompatible shapes or a singular matrix.
/// For repeated calls, reuse an [`NdarrayWorkspace`] and its owned factors.
pub fn solve_vec<T: LapackScalar + 'static>(
    a: ArrayView2<'_, T>,
    b: ArrayView1<'_, T>,
) -> Result<Array1<T>, NdarrayError> {
    NdarrayWorkspace::portable().solve_vec(a, b)
}

impl<T: LapackScalar + 'static> NdarrayWorkspace<T> {
    /// Solves a square system with one right-hand side and returns a new vector.
    /// Like [`Self::solve`], this copies both logical inputs regardless of layout.
    pub fn solve_vec(
        &mut self,
        a: ArrayView2<'_, T>,
        b: ArrayView1<'_, T>,
    ) -> Result<Array1<T>, NdarrayError> {
        self.solve(a, b.insert_axis(Axis(1)))
            .map(|solution| solution.remove_axis(Axis(1)))
    }

    /// Solves a square system and returns the solution as a new row-major array.
    ///
    /// A and B are copied once into the factor and solution buffers. Any array
    /// layout is accepted for these owned copies regardless of [`CopyPolicy`].
    pub fn solve(
        &mut self,
        a: ArrayView2<'_, T>,
        b: ArrayView2<'_, T>,
    ) -> Result<Array2<T>, NdarrayError> {
        check_solve_inputs(a.dim(), b.nrows())?;
        let a = copy_array(a, "a")?;
        let b = copy_array(b, "b")?;
        into_array(solve_owned(a, b, |a, pivots, b| {
            self.inner.gesv(a, pivots, b)
        })?)
    }

    /// Copies the logical elements of a square array into an owned LU factorization.
    /// Any input layout is accepted for this copy, regardless of [`CopyPolicy`].
    pub fn lu_factor(&mut self, a: ArrayView2<'_, T>) -> Result<Lu<T>, NdarrayError> {
        check_square(a.dim())?;
        Ok(self.inner.lu_factor_owned(copy_array(a, "a")?)?)
    }

    /// Overwrites a vector with the solution using existing LU factors.
    /// Contiguous vectors are borrowed directly. Strided vectors that need
    /// packing require [`CopyPolicy::Allow`]. See [`Self::solve_factored_in_place`]
    /// for multiple right-hand sides.
    pub fn solve_factored_vec_in_place(
        &mut self,
        lu: &Lu<T>,
        b: ArrayViewMut1<'_, T>,
    ) -> Result<(), NdarrayError> {
        self.solve_factored_in_place(lu, b.insert_axis(Axis(1)))
    }

    /// Overwrites the supplied right-hand sides using an owned LU factorization.
    /// The factors can be reused by either the array or core workspace.
    /// Right-hand sides follow the same layout and packing rules as [`Self::getrs`].
    pub fn solve_factored_in_place(
        &mut self,
        lu: &Lu<T>,
        b: ArrayViewMut2<'_, T>,
    ) -> Result<(), NdarrayError> {
        solve_rhs(b, &mut self.scratch[1], self.policy, |rhs| {
            self.inner.solve_factored_in_place(lu, rhs)
        })
    }

    /// Copies the logical elements into an owned Cholesky factorization.
    /// Any input layout is accepted for this copy, regardless of [`CopyPolicy`].
    pub fn cholesky_factor(
        &mut self,
        triangle: Triangle,
        a: ArrayView2<'_, T>,
    ) -> Result<Cholesky<T>, NdarrayError> {
        check_square(a.dim())?;
        Ok(self
            .inner
            .cholesky_factor_owned(triangle, copy_array(a, "a")?)?)
    }

    /// Overwrites a vector with the solution using existing Cholesky factors.
    /// Contiguous vectors are borrowed directly. Strided vectors that need
    /// packing require [`CopyPolicy::Allow`]. See [`Self::solve_cholesky_in_place`]
    /// for multiple right-hand sides.
    pub fn solve_cholesky_vec_in_place(
        &mut self,
        factor: &Cholesky<T>,
        b: ArrayViewMut1<'_, T>,
    ) -> Result<(), NdarrayError> {
        self.solve_cholesky_in_place(factor, b.insert_axis(Axis(1)))
    }

    /// Overwrites the supplied right-hand sides using an owned Cholesky factorization.
    /// Right-hand sides follow the same layout and packing rules as [`Self::potrs`].
    pub fn solve_cholesky_in_place(
        &mut self,
        factor: &Cholesky<T>,
        b: ArrayViewMut2<'_, T>,
    ) -> Result<(), NdarrayError> {
        solve_rhs(b, &mut self.scratch[1], self.policy, |rhs| {
            self.inner.solve_cholesky_in_place(factor, rhs)
        })
    }

    /// Factors a matrix in place with partial row pivoting.
    pub fn getrf(
        &mut self,
        a: ArrayViewMut2<'_, T>,
        pivots: &mut [usize],
    ) -> Result<(), NdarrayError> {
        Output::row(a, &mut self.scratch[0], self.policy, "a")?
            .update(|a| self.inner.getrf(a, pivots))
    }

    /// Solves with previously computed LU factors, leaving the factors unchanged.
    /// Under Reject, a compact column-major right-hand side is solved column
    /// by column. Allow may pack the right-hand sides for a blocked solve.
    pub fn getrs(
        &mut self,
        op: Transpose,
        lu: ArrayView2<'_, T>,
        pivots: &[usize],
        b: ArrayViewMut2<'_, T>,
    ) -> Result<(), NdarrayError> {
        let [factors, rhs, _] = &mut self.scratch;
        let lu = row_input(lu, factors, self.policy, "lu")?;
        solve_rhs(b, rhs, self.policy, |column| {
            self.inner.getrs(op, lu, pivots, column)
        })
    }

    /// Factors a square matrix and solves in place for one or more right-hand sides.
    pub fn gesv(
        &mut self,
        a: ArrayViewMut2<'_, T>,
        pivots: &mut [usize],
        b: ArrayViewMut2<'_, T>,
    ) -> Result<(), NdarrayError> {
        let [factors, rhs, _] = &mut self.scratch;
        let mut a = Output::row(a, factors, self.policy, "a")?;
        let mut b = Output::row(b, rhs, self.policy, "b")?;
        let result = self.inner.gesv(a.matrix(), pivots, b.matrix());
        a.copy_back();
        b.copy_back();
        Ok(result?)
    }

    /// Computes an in-place Cholesky factorization of the selected triangle.
    ///
    /// Compact column-major storage can be borrowed by factoring the
    /// opposite triangle of its transposed row-major representation.
    pub fn potrf(
        &mut self,
        mut triangle: Triangle,
        a: ArrayViewMut2<'_, T>,
    ) -> Result<(), NdarrayError> {
        let order = Order::compact(a.dim(), a.strides());
        if order == Some(Order::Column) {
            triangle = flip_triangle(triangle);
        }
        Output::new(
            a,
            order,
            &mut self.scratch[0],
            self.policy,
            "a",
            OutputAccess::ReadWrite,
        )?
        .update(|a| self.inner.potrf(triangle, a))
    }

    /// Solves with previously computed Cholesky factors.
    ///
    /// Under Reject, a compact column-major right-hand side is solved column
    /// by column. Allow may pack the right-hand sides for a blocked solve.
    /// Compact column-major factors can also be borrowed directly. For complex
    /// factors, the right-hand sides are conjugated around the solve.
    pub fn potrs(
        &mut self,
        triangle: Triangle,
        factor: ArrayView2<'_, T>,
        b: ArrayViewMut2<'_, T>,
    ) -> Result<(), NdarrayError> {
        let [factors, rhs, _] = &mut self.scratch;
        let shape = factor.dim();
        let column_major = Order::compact(shape, factor.strides()) == Some(Order::Column);
        let (factor, triangle) = if column_major {
            let values = factor
                .to_slice_memory_order()
                .ok_or(MatrixError::InvalidLayout)?;
            (
                MatrixRef::new(values, shape.1, shape.0)?,
                flip_triangle(triangle),
            )
        } else {
            (row_input(factor, factors, self.policy, "factor")?, triangle)
        };
        let conjugate_rhs = column_major && !real_scalar::<T>();
        solve_rhs(b, rhs, self.policy, |mut b| {
            if !conjugate_rhs {
                return self.inner.potrs(triangle, factor, b);
            }
            // A transposed Hermitian system is the conjugate of the original.
            conjugate(&mut b);
            let result = self.inner.potrs(triangle, factor, b.reborrow());
            conjugate(&mut b);
            result
        })
    }

    /// Factors and solves a positive-definite system.
    pub fn posv(
        &mut self,
        triangle: Triangle,
        a: ArrayViewMut2<'_, T>,
        b: ArrayViewMut2<'_, T>,
    ) -> Result<(), NdarrayError> {
        let [factors, rhs, _] = &mut self.scratch;
        let mut a = Output::row(a, factors, self.policy, "a")?;
        let mut b = Output::row(b, rhs, self.policy, "b")?;
        let result = self.inner.posv(triangle, a.matrix(), b.matrix());
        a.copy_back();
        b.copy_back();
        Ok(result?)
    }
}

impl<T: QrScalar> NdarrayWorkspace<T> {
    /// Computes a compact QR factorization with Householder coefficients in `tau`.
    pub fn geqrf(&mut self, a: ArrayViewMut2<'_, T>, tau: &mut [T]) -> Result<(), NdarrayError> {
        Output::row(a, &mut self.scratch[0], self.policy, "a")?.update(|a| self.inner.geqrf(a, tau))
    }

    /// Forms columns of Q from the reflectors and the supplied coefficients.
    pub fn form_q(&mut self, a: ArrayViewMut2<'_, T>, tau: &[T]) -> Result<(), NdarrayError> {
        Output::row(a, &mut self.scratch[0], self.policy, "a")?
            .update(|a| self.inner.form_q(a, tau))
    }

    /// Applies Q or its transpose or adjoint to a matrix.
    pub fn apply_q(
        &mut self,
        side: Side,
        op: Transpose,
        factors: ArrayView2<'_, T>,
        tau: &[T],
        c: ArrayViewMut2<'_, T>,
    ) -> Result<(), NdarrayError> {
        let [packed, output, _] = &mut self.scratch;
        let factors = row_input(factors, packed, self.policy, "factors")?;
        Output::row(c, output, self.policy, "c")?
            .update(|c| self.inner.apply_q(side, op, factors, tau, c))
    }

    /// Solves a full-rank least-squares or minimum-norm system.
    pub fn gels(
        &mut self,
        op: Transpose,
        a: ArrayViewMut2<'_, T>,
        b: ArrayViewMut2<'_, T>,
    ) -> Result<(), NdarrayError> {
        let [factors, rhs, _] = &mut self.scratch;
        let mut a = Output::row(a, factors, self.policy, "a")?;
        let mut b = Output::row(b, rhs, self.policy, "b")?;
        let result = self.inner.gels(op, a.matrix(), b.matrix());
        a.copy_back();
        b.copy_back();
        Ok(result?)
    }
}

impl<T: SvdScalar + 'static> NdarrayWorkspace<T> {
    /// Computes singular values and optional thin or full singular vectors.
    ///
    /// Vector buffers requiring packing are copied back only after a
    /// successful decomposition.
    pub fn gesvd(
        &mut self,
        a: ArrayView2<'_, T>,
        singular: &mut [T::Real],
        u: Option<ArrayViewMut2<'_, T>>,
        vh: Option<ArrayViewMut2<'_, T>>,
    ) -> Result<(), NdarrayError> {
        let [input, left, right] = &mut self.scratch;
        let a = row_input(a, input, self.policy, "a")?;
        let mut u = u
            .map(|view| {
                Output::row_with_access(view, left, self.policy, "u", OutputAccess::WriteOnly)
            })
            .transpose()?;
        let mut vh = vh
            .map(|view| {
                Output::row_with_access(view, right, self.policy, "vh", OutputAccess::WriteOnly)
            })
            .transpose()?;
        self.inner.gesvd(
            a,
            singular,
            u.as_mut().map(Output::matrix),
            vh.as_mut().map(Output::matrix),
        )?;
        if let Some(u) = u {
            u.copy_back();
        }
        if let Some(vh) = vh {
            vh.copy_back();
        }
        Ok(())
    }

    /// Finds an SVD-based minimum-norm least-squares solution and returns its rank.
    pub fn gelss(
        &mut self,
        a: ArrayView2<'_, T>,
        b: ArrayViewMut2<'_, T>,
        singular: &mut [T::Real],
        rcond: T::Real,
    ) -> Result<usize, NdarrayError> {
        let [input, rhs, _] = &mut self.scratch;
        let a = row_input(a, input, self.policy, "a")?;
        Output::row(b, rhs, self.policy, "b")?.update(|b| self.inner.gelss(a, b, singular, rcond))
    }
}

impl<T: crate::lapack::HermitianEigenScalar + 'static> NdarrayWorkspace<T> {
    /// Computes the eigenvalues and optional eigenvectors of a Hermitian matrix.
    pub fn heev(
        &mut self,
        triangle: Triangle,
        job: Eigenvectors,
        a: ArrayViewMut2<'_, T>,
        eigenvalues: &mut [T::Real],
    ) -> Result<(), NdarrayError> {
        Output::row(a, &mut self.scratch[0], self.policy, "a")?
            .update(|a| self.inner.heev(triangle, job, a, eigenvalues))
    }
}
