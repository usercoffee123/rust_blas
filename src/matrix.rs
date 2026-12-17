//! Checked row-major matrix views and shared matrix-operation options.

use crate::{Complex32, Complex64};
use std::{
    fmt,
    ops::{Add, Div, Index, IndexMut, Mul, Neg, Sub},
};

/// Why a matrix view or operation could not be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixError {
    /// The operand dimensions are incompatible.
    ShapeMismatch,
    /// A vector or packed storage has the wrong length.
    LengthMismatch,
    /// The required matrix storage length cannot be represented.
    SizeOverflow,
    /// A row stride or backing slice cannot describe the given matrix.
    InvalidLayout,
    /// The triangular matrix has a zero on its non-unit diagonal.
    Singular {
        /// The zero-based diagonal position.
        index: usize,
    },
}

impl fmt::Display for MatrixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch => f.write_str("matrix shapes are incompatible"),
            Self::LengthMismatch => {
                f.write_str("vector or packed storage has an incompatible length")
            }
            Self::SizeOverflow => f.write_str("matrix storage length overflows usize"),
            Self::InvalidLayout => {
                f.write_str("matrix dimensions and row stride do not fit the backing slice")
            }
            Self::Singular { index } => {
                write!(f, "triangular matrix has a zero diagonal at index {index}")
            }
        }
    }
}

impl std::error::Error for MatrixError {}

/// How to read a matrix operand.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Transpose {
    /// Read the original matrix.
    #[default]
    None,
    /// Swap rows and columns.
    Transpose,
    /// Swap rows and columns and conjugate each element.
    ConjugateTranspose,
}

/// Which triangle contains the stored values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Triangle {
    /// Stored values lie on and above the diagonal.
    Upper,
    /// Stored values lie on and below the diagonal.
    Lower,
}

/// Whether triangular operations read the diagonal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Diagonal {
    /// Treat the diagonal as all ones without reading it.
    Unit,
    /// Read the stored diagonal.
    NonUnit,
}

/// Where a structured matrix enters a matrix-matrix operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// The structured matrix is on the left.
    Left,
    /// The structured matrix is on the right.
    Right,
}

#[derive(Debug, Clone, Copy)]
struct Layout {
    rows: usize,
    cols: usize,
    stride: usize,
}

impl Layout {
    fn new(len: usize, rows: usize, cols: usize, stride: usize) -> Result<Self, MatrixError> {
        if cols != 0 && rows != 0 {
            if stride < cols {
                return Err(MatrixError::InvalidLayout);
            }
            let required = (rows - 1)
                .checked_mul(stride)
                .and_then(|last| last.checked_add(cols))
                .ok_or(MatrixError::SizeOverflow)?;
            if required > len {
                return Err(MatrixError::InvalidLayout);
            }
        }
        Ok(Self { rows, cols, stride })
    }

    #[inline]
    fn row(self, index: usize) -> std::ops::Range<usize> {
        assert!(index < self.rows, "matrix row index out of bounds");
        // A zero-width matrix does not address backing storage, even with padding.
        let start = if self.cols == 0 {
            0
        } else {
            index * self.stride
        };
        start..start + self.cols
    }
}

/// A borrowed row-major matrix. Rows may have padding.
#[derive(Debug)]
pub struct MatrixRef<'a, T> {
    data: &'a [T],
    layout: Layout,
}

impl<T> Copy for MatrixRef<'_, T> {}
impl<T> Clone for MatrixRef<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

/// A mutably borrowed row-major matrix. Matrix operations do not modify row padding.
#[derive(Debug)]
pub struct MatrixMut<'a, T> {
    data: &'a mut [T],
    layout: Layout,
}

/// Output accepted by the matrix multiplication convenience methods.
/// Pass a mutable slice, array, or `Vec` for contiguous output with an
/// inferred shape, or [`MatrixMut`] for explicitly shaped or padded output.
pub enum MatrixOutput<'a, T> {
    /// Contiguous row-major data. Extra elements are left untouched.
    Dense(&'a mut [T]),
    /// An explicitly shaped output view.
    View(MatrixMut<'a, T>),
}

impl<'a, T> MatrixOutput<'a, T> {
    #[inline]
    pub(crate) fn into_view(
        self,
        rows: usize,
        cols: usize,
    ) -> Result<MatrixMut<'a, T>, MatrixError> {
        match self {
            Self::Dense(data) => MatrixMut::new(data, rows, cols),
            Self::View(view) => Ok(view),
        }
    }
}

impl<'a, T> From<MatrixMut<'a, T>> for MatrixOutput<'a, T> {
    #[inline]
    fn from(view: MatrixMut<'a, T>) -> Self {
        Self::View(view)
    }
}

impl<'a, T> From<&'a mut [T]> for MatrixOutput<'a, T> {
    #[inline]
    fn from(data: &'a mut [T]) -> Self {
        Self::Dense(data)
    }
}

impl<'a, T, const N: usize> From<&'a mut [T; N]> for MatrixOutput<'a, T> {
    #[inline]
    fn from(data: &'a mut [T; N]) -> Self {
        Self::Dense(data)
    }
}

impl<'a, T> From<&'a mut Vec<T>> for MatrixOutput<'a, T> {
    #[inline]
    fn from(data: &'a mut Vec<T>) -> Self {
        Self::Dense(data)
    }
}

macro_rules! view {
    ($view:ident, $slice:ty) => {
        impl<'a, T> $view<'a, T> {
            /// Views the first `rows * cols` elements as contiguous row-major storage.
            pub fn new(data: $slice, rows: usize, cols: usize) -> Result<Self, MatrixError> {
                Self::with_stride(data, rows, cols, cols)
            }

            /// Views a row-major matrix with the given distance, in elements, between row starts.
            /// The last row does not need trailing padding.
            pub fn with_stride(
                data: $slice,
                rows: usize,
                cols: usize,
                row_stride: usize,
            ) -> Result<Self, MatrixError> {
                let layout = Layout::new(data.len(), rows, cols, row_stride)?;
                Ok(Self { data, layout })
            }

            /// Number of rows.
            #[inline]
            pub fn rows(&self) -> usize {
                self.layout.rows
            }

            /// Number of columns.
            #[inline]
            pub fn cols(&self) -> usize {
                self.layout.cols
            }

            /// Stored dimensions as `(rows, columns)`, without padding.
            #[inline]
            pub fn shape(&self) -> (usize, usize) {
                (self.rows(), self.cols())
            }

            /// Distance in elements between the starts of successive rows.
            #[inline]
            pub fn row_stride(&self) -> usize {
                self.layout.stride
            }

            /// Returns a logical row without padding. Panics if `index` is out of bounds.
            #[inline]
            pub fn row(&self, index: usize) -> &[T] {
                &self.data[self.layout.row(index)]
            }
        }

        impl<T> Index<(usize, usize)> for $view<'_, T> {
            type Output = T;
            #[inline]
            fn index(&self, (row, col): (usize, usize)) -> &T {
                &self.row(row)[col]
            }
        }
    };
}

view!(MatrixRef, &'a [T]);
view!(MatrixMut, &'a mut [T]);

impl<'a, T> MatrixRef<'a, T> {
    #[inline]
    pub(crate) fn op_shape(&self, op: Transpose) -> (usize, usize) {
        match op {
            Transpose::None => self.shape(),
            Transpose::Transpose | Transpose::ConjugateTranspose => (self.cols(), self.rows()),
        }
    }

    pub(crate) fn submatrix(
        &self,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
    ) -> Self {
        assert!(rows.end <= self.rows() && cols.end <= self.cols());
        let stride = self.row_stride();
        let data = if rows.is_empty() || cols.is_empty() {
            &[]
        } else {
            let first = self.layout.row(rows.start).start + cols.start;
            let last = self.layout.row(rows.end - 1).start + cols.end;
            &self.data[first..last]
        };
        Self {
            data,
            layout: Layout {
                rows: rows.len(),
                cols: cols.len(),
                stride,
            },
        }
    }
}

impl<'a, T> MatrixRef<'a, T> {
    pub(crate) fn backing_slice(&self) -> &'a [T] {
        self.data
    }

    pub(crate) fn contiguous_data(&self) -> Option<&'a [T]> {
        if self.layout.stride == self.layout.cols {
            self.data.get(..self.rows().checked_mul(self.cols())?)
        } else {
            None
        }
    }
}

impl<T> MatrixMut<'_, T> {
    /// Borrows the matrix for read-only use.
    #[inline]
    pub fn as_ref(&self) -> MatrixRef<'_, T> {
        MatrixRef {
            data: self.data,
            layout: self.layout,
        }
    }

    pub(crate) fn contiguous_data_mut(&mut self) -> Option<&mut [T]> {
        if self.layout.stride == self.layout.cols {
            let len = self.rows().checked_mul(self.cols())?;
            self.data.get_mut(..len)
        } else {
            None
        }
    }

    pub(crate) fn backing_slice_mut(&mut self) -> &mut [T] {
        self.data
    }

    pub(crate) fn reborrow(&mut self) -> MatrixMut<'_, T> {
        MatrixMut {
            data: self.data,
            layout: self.layout,
        }
    }

    pub(crate) fn split_rows(&mut self, row: usize) -> (MatrixMut<'_, T>, MatrixMut<'_, T>) {
        self.reborrow().into_split_rows(row)
    }
}

impl<'a, T> MatrixMut<'a, T> {
    pub(crate) fn into_split_rows(self, row: usize) -> (Self, Self) {
        let layout = self.layout;
        assert!(row <= layout.rows);
        let offset = if row == layout.rows {
            self.data.len()
        } else {
            layout.row(row).start
        };
        let (first, second) = self.data.split_at_mut(offset);
        (
            MatrixMut {
                data: first,
                layout: Layout {
                    rows: row,
                    ..layout
                },
            },
            MatrixMut {
                data: second,
                layout: Layout {
                    rows: layout.rows - row,
                    ..layout
                },
            },
        )
    }

    // Borrows the destination and all its peers on one side of the row.
    #[inline]
    pub(crate) fn row_with_peers(
        &mut self,
        row: usize,
        above: bool,
    ) -> (&mut [T], MatrixRef<'_, T>) {
        let layout = self.layout;
        let range = layout.row(row);
        if above {
            let (peers, dst) = self.data.split_at_mut(range.start);
            (
                &mut dst[..layout.cols],
                MatrixRef {
                    data: peers,
                    layout: Layout {
                        rows: row,
                        ..layout
                    },
                },
            )
        } else {
            let count = layout.rows - row - 1;
            let (dst, tail) = self.data.split_at_mut(range.end);
            let peers = if count == 0 {
                &[]
            } else {
                &tail[layout.stride - layout.cols..]
            };
            (
                &mut dst[range],
                MatrixRef {
                    data: peers,
                    layout: Layout {
                        rows: count,
                        ..layout
                    },
                },
            )
        }
    }

    /// Borrows a destination row and a distinct source row without including padding.
    #[inline]
    pub(crate) fn row_update(&mut self, dst: usize, src: usize) -> (&mut [T], &[T]) {
        debug_assert_ne!(dst, src);
        let (dst_range, src_range) = (self.layout.row(dst), self.layout.row(src));
        if dst < src {
            let (left, right) = self.data.split_at_mut(src_range.start);
            (&mut left[dst_range], &right[..self.layout.cols])
        } else {
            let (left, right) = self.data.split_at_mut(dst_range.start);
            (&mut right[..self.layout.cols], &left[src_range])
        }
    }

    /// Returns a mutable logical row without padding. Panics if `index` is out of bounds.
    #[inline]
    pub fn row_mut(&mut self, index: usize) -> &mut [T] {
        &mut self.data[self.layout.row(index)]
    }
}

impl<T> IndexMut<(usize, usize)> for MatrixMut<'_, T> {
    #[inline]
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut T {
        &mut self.row_mut(row)[col]
    }
}

mod private {
    #[cfg(feature = "sme2-gemm")]
    use crate::ops::RankKOptions;
    use crate::{
        gemm, level3::gemm_checked, ops::GemmSize, simd, Complex32, Complex64, GemmBackend,
        GemmOptions, GemmWorkspace, MatrixMut, MatrixRef, MatrixScalar, OperationError, Side,
        Transpose, Triangle,
    };

    pub trait Scalar: Sized {
        // Keep the old entry point callable through a MatrixScalar bound.
        #[doc(hidden)]
        #[inline]
        fn workspace_gemm(
            workspace: &mut GemmWorkspace,
            a: MatrixRef<'_, Self>,
            b: MatrixRef<'_, Self>,
            out: MatrixMut<'_, Self>,
            options: GemmOptions<Self>,
        ) -> Result<GemmBackend, OperationError>
        where
            Self: MatrixScalar,
        {
            workspace.mul_mat_into_with(a, b, out, options)
        }

        #[doc(hidden)]
        #[inline]
        fn workspace_gemm_checked(
            _workspace: &mut GemmWorkspace,
            size: GemmSize,
            a: MatrixRef<'_, Self>,
            b: MatrixRef<'_, Self>,
            out: MatrixMut<'_, Self>,
            options: GemmOptions<Self>,
        ) -> GemmBackend
        where
            Self: MatrixScalar,
        {
            gemm_checked(size, a, b, out, options);
            GemmBackend::Portable
        }

        fn matrix_dot(x: &[Self], y: &[Self], conjugate: bool) -> Self;
        fn add_scaled_row(alpha: Self, x: &[Self], y: &mut [Self])
        where
            Self: MatrixScalar,
        {
            for (out, &value) in y.iter_mut().zip(x) {
                *out = *out + alpha * value;
            }
        }
        #[cfg(feature = "sme2-gemm")]
        fn workspace_rank_k(
            _workspace: &mut GemmWorkspace,
            _a: MatrixRef<'_, Self>,
            _out: &mut MatrixMut<'_, Self>,
            _options: RankKOptions<Self>,
        ) -> bool {
            false
        }
        const TILED_TRIANGULAR_LEFT: bool = false;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        #[inline(always)]
        fn triangular_madd(lhs: Self, rhs: Self, sum: Self) -> Self
        where
            Self: MatrixScalar,
        {
            sum + lhs * rhs
        }
        fn four_row_dot(_rows: [&[Self]; 4], _x: &[Self]) -> Option<[Self; 4]> {
            None
        }
        const FUSED_SYMV: bool = false;
        fn symv_off_diagonal(
            _rows: [&[Self]; 4],
            _weights: [Self; 4],
            _x: &[Self],
            _y: &mut [Self],
        ) -> [Self; 4] {
            unreachable!()
        }
        fn gemv_transposed(
            _alpha: Self,
            _a: MatrixRef<'_, Self>,
            _x: &[Self],
            _y: &mut [Self],
        ) -> bool {
            false
        }
        fn packed_gemm(
            _alpha: Self,
            _a: MatrixRef<'_, Self>,
            _ta: Transpose,
            _b: MatrixRef<'_, Self>,
            _tb: Transpose,
            _beta: Self,
            _c: &mut MatrixMut<'_, Self>,
        ) -> bool {
            false
        }
        fn packed_symm(
            _alpha: Self,
            _a: MatrixRef<'_, Self>,
            _b: MatrixRef<'_, Self>,
            _side: Side,
            _triangle: Triangle,
            _beta: Self,
            _c: &mut MatrixMut<'_, Self>,
        ) -> bool {
            false
        }
    }

    impl Scalar for f32 {
        fn add_scaled_row(alpha: Self, x: &[Self], y: &mut [Self]) {
            simd::axpy_f32(alpha, x, y);
        }

        #[cfg(feature = "sme2-gemm")]
        fn workspace_rank_k(
            workspace: &mut GemmWorkspace,
            a: MatrixRef<'_, Self>,
            out: &mut MatrixMut<'_, Self>,
            options: RankKOptions<Self>,
        ) -> bool {
            workspace.try_s_rank_k(a, out, options)
        }

        #[inline]
        fn workspace_gemm_checked(
            workspace: &mut GemmWorkspace,
            size: GemmSize,
            a: MatrixRef<'_, Self>,
            b: MatrixRef<'_, Self>,
            out: MatrixMut<'_, Self>,
            options: GemmOptions<Self>,
        ) -> GemmBackend {
            if options == GemmOptions::default() {
                workspace.overwrite_f32_checked(size, a, b, out)
            } else {
                #[cfg(feature = "sme")]
                return workspace.multiply_f32_checked(size, a, b, out, options);
                #[cfg(not(feature = "sme"))]
                {
                    gemm_checked(size, a, b, out, options);
                    GemmBackend::Portable
                }
            }
        }

        const FUSED_SYMV: bool = true;
        #[inline]
        fn symv_off_diagonal(
            rows: [&[Self]; 4],
            weights: [Self; 4],
            x: &[Self],
            y: &mut [Self],
        ) -> [Self; 4] {
            simd::symv_off_diagonal_f32(rows, weights, x, y)
        }
        #[inline]
        fn matrix_dot(x: &[Self], y: &[Self], _conjugate: bool) -> Self {
            simd::dot_f32(x, y)
        }
        #[inline]
        fn four_row_dot(rows: [&[Self]; 4], x: &[Self]) -> Option<[Self; 4]> {
            Some(simd::four_row_dot_f32(rows, x))
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        fn gemv_transposed(
            alpha: Self,
            a: MatrixRef<'_, Self>,
            x: &[Self],
            y: &mut [Self],
        ) -> bool {
            // A hot working set benefits from keeping four scaled rows'
            // updates in registers. Preserve the single-row stream for
            // matrices larger than 16 MiB, where it has better locality.
            const MAX_TILED_ELEMENTS: usize = 4 * 1024 * 1024;
            if a.rows() < 4
                || a.cols() < 32
                || a.rows().saturating_mul(a.cols()) > MAX_TILED_ELEMENTS
            {
                return false;
            }
            crate::gemv::transposed_f32(alpha, a, x, y);
            true
        }
        fn packed_gemm(
            alpha: Self,
            a: MatrixRef<'_, Self>,
            ta: Transpose,
            b: MatrixRef<'_, Self>,
            tb: Transpose,
            beta: Self,
            c: &mut MatrixMut<'_, Self>,
        ) -> bool {
            gemm::gemm_f32(alpha, a, ta, b, tb, beta, c)
        }
    }

    impl Scalar for f64 {
        fn add_scaled_row(alpha: Self, x: &[Self], y: &mut [Self]) {
            simd::axpy_f64(alpha, x, y);
        }

        #[cfg(feature = "sme2-gemm")]
        fn workspace_rank_k(
            workspace: &mut GemmWorkspace,
            a: MatrixRef<'_, Self>,
            out: &mut MatrixMut<'_, Self>,
            options: RankKOptions<Self>,
        ) -> bool {
            workspace.try_d_rank_k(a, out, options)
        }

        #[inline]
        fn workspace_gemm_checked(
            workspace: &mut GemmWorkspace,
            size: GemmSize,
            a: MatrixRef<'_, Self>,
            b: MatrixRef<'_, Self>,
            out: MatrixMut<'_, Self>,
            options: GemmOptions<Self>,
        ) -> GemmBackend {
            workspace.multiply_f64_checked(size, a, b, out, options)
        }

        const FUSED_SYMV: bool = true;
        #[inline]
        fn symv_off_diagonal(
            rows: [&[Self]; 4],
            weights: [Self; 4],
            x: &[Self],
            y: &mut [Self],
        ) -> [Self; 4] {
            simd::symv_off_diagonal_f64(rows, weights, x, y)
        }
        const TILED_TRIANGULAR_LEFT: bool = true;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        #[inline(always)]
        fn triangular_madd(lhs: Self, rhs: Self, sum: Self) -> Self {
            lhs.mul_add(rhs, sum)
        }
        #[inline]
        fn matrix_dot(x: &[Self], y: &[Self], _conjugate: bool) -> Self {
            simd::dot_f64(x, y)
        }
        fn gemv_transposed(
            alpha: Self,
            a: MatrixRef<'_, Self>,
            x: &[Self],
            y: &mut [Self],
        ) -> bool {
            // The four-way stream helped through the 16 MiB working sets
            // in the M4 sweep. Keep the single-row stream for larger inputs.
            const MAX_TILED_ELEMENTS: usize = 2 * 1024 * 1024;
            if a.rows() < 4
                || a.cols() < 32
                || a.rows().saturating_mul(a.cols()) > MAX_TILED_ELEMENTS
            {
                return false;
            }
            let elements = a.rows().saturating_mul(a.cols());
            if a.cols() >= 256 && (128 * 1024..=512 * 1024).contains(&elements) {
                simd::gemv_transposed_f64_wide(alpha, a, x, y);
            } else {
                simd::gemv_transposed_f64(alpha, a, x, y);
            }
            true
        }
        fn packed_gemm(
            alpha: Self,
            a: MatrixRef<'_, Self>,
            ta: Transpose,
            b: MatrixRef<'_, Self>,
            tb: Transpose,
            beta: Self,
            c: &mut MatrixMut<'_, Self>,
        ) -> bool {
            gemm::gemm_f64(alpha, a, ta, b, tb, beta, c)
        }
        fn packed_symm(
            alpha: Self,
            a: MatrixRef<'_, Self>,
            b: MatrixRef<'_, Self>,
            side: Side,
            triangle: Triangle,
            beta: Self,
            c: &mut MatrixMut<'_, Self>,
        ) -> bool {
            gemm::symm_f64(alpha, a, b, side, triangle, beta, c)
        }

        #[inline]
        fn four_row_dot(rows: [&[Self]; 4], x: &[Self]) -> Option<[Self; 4]> {
            Some(simd::four_row_dot_f64(rows, x))
        }
    }

    impl Scalar for Complex32 {
        fn add_scaled_row(alpha: Self, x: &[Self], y: &mut [Self]) {
            simd::complex_axpy_f32(alpha, x, y);
        }

        #[cfg(feature = "sme2-gemm")]
        fn workspace_rank_k(
            workspace: &mut GemmWorkspace,
            a: MatrixRef<'_, Self>,
            out: &mut MatrixMut<'_, Self>,
            options: RankKOptions<Self>,
        ) -> bool {
            workspace.try_c_rank_k(a, out, options)
        }

        #[cfg(feature = "sme2-gemm")]
        fn workspace_gemm_checked(
            workspace: &mut GemmWorkspace,
            size: GemmSize,
            a: MatrixRef<'_, Self>,
            b: MatrixRef<'_, Self>,
            mut out: MatrixMut<'_, Self>,
            options: GemmOptions<Self>,
        ) -> GemmBackend {
            if workspace.try_cgemm(a, b, &mut out, options) {
                return GemmBackend::Sme;
            }
            gemm_checked(size, a, b, out, options);
            GemmBackend::Portable
        }

        fn packed_gemm(
            alpha: Self,
            a: MatrixRef<'_, Self>,
            ta: Transpose,
            b: MatrixRef<'_, Self>,
            tb: Transpose,
            beta: Self,
            c: &mut MatrixMut<'_, Self>,
        ) -> bool {
            let k = if ta == Transpose::None {
                a.cols()
            } else {
                a.rows()
            };
            if k <= 256 {
                gemm::gemm_c32::<256>(alpha, a, ta, b, tb, beta, c)
            } else {
                gemm::gemm_c32::<128>(alpha, a, ta, b, tb, beta, c)
            }
        }

        #[inline]
        fn matrix_dot(x: &[Self], y: &[Self], _conjugate: bool) -> Self {
            simd::complex_dot_f32(x, y, _conjugate)
        }
    }

    impl Scalar for Complex64 {
        fn add_scaled_row(alpha: Self, x: &[Self], y: &mut [Self]) {
            simd::complex_axpy_f64(alpha, x, y);
        }

        #[cfg(feature = "sme2-gemm")]
        fn workspace_rank_k(
            workspace: &mut GemmWorkspace,
            a: MatrixRef<'_, Self>,
            out: &mut MatrixMut<'_, Self>,
            options: RankKOptions<Self>,
        ) -> bool {
            workspace.try_z_rank_k(a, out, options)
        }

        #[cfg(feature = "sme2-gemm")]
        fn workspace_gemm_checked(
            workspace: &mut GemmWorkspace,
            size: GemmSize,
            a: MatrixRef<'_, Self>,
            b: MatrixRef<'_, Self>,
            mut out: MatrixMut<'_, Self>,
            options: GemmOptions<Self>,
        ) -> GemmBackend {
            if workspace.try_zgemm(a, b, &mut out, options) {
                return GemmBackend::Sme;
            }
            gemm_checked(size, a, b, out, options);
            GemmBackend::Portable
        }

        fn packed_gemm(
            alpha: Self,
            a: MatrixRef<'_, Self>,
            ta: Transpose,
            b: MatrixRef<'_, Self>,
            tb: Transpose,
            beta: Self,
            c: &mut MatrixMut<'_, Self>,
        ) -> bool {
            let k = if ta == Transpose::None {
                a.cols()
            } else {
                a.rows()
            };
            if k <= 256 {
                gemm::gemm_c64::<256>(alpha, a, ta, b, tb, beta, c)
            } else {
                gemm::gemm_c64::<128>(alpha, a, ta, b, tb, beta, c)
            }
        }

        #[inline]
        fn matrix_dot(x: &[Self], y: &[Self], _conjugate: bool) -> Self {
            simd::complex_dot_f64(x, y, _conjugate)
        }
    }
}

pub(crate) const fn use_tiled_triangular_left<T: MatrixScalar>() -> bool {
    T::TILED_TRIANGULAR_LEFT
}

#[inline]
pub(crate) fn matrix_dot<T: MatrixScalar>(x: &[T], y: &[T]) -> T {
    debug_assert_eq!(x.len(), y.len());
    T::matrix_dot(x, y, false)
}

#[inline]
pub(crate) fn matrix_dot_adjoint<T: MatrixScalar>(x: &[T], y: &[T]) -> T {
    debug_assert_eq!(x.len(), y.len());
    T::matrix_dot(x, y, true).conj()
}

#[inline]
pub(crate) fn four_row_dot<T: MatrixScalar>(rows: [&[T]; 4], x: &[T]) -> Option<[T; 4]> {
    T::four_row_dot(rows, x)
}

pub(crate) fn try_gemv_transposed<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    x: &[T],
    y: &mut [T],
) -> bool {
    T::gemv_transposed(alpha, a, x, y)
}

pub(crate) fn try_packed_gemm<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    ta: Transpose,
    b: MatrixRef<'_, T>,
    tb: Transpose,
    beta: T,
    c: &mut MatrixMut<'_, T>,
) -> bool {
    T::packed_gemm(alpha, a, ta, b, tb, beta, c)
}

pub(crate) fn try_packed_symm<T: MatrixScalar>(
    alpha: T,
    a: MatrixRef<'_, T>,
    b: MatrixRef<'_, T>,
    side: Side,
    triangle: Triangle,
    beta: T,
    c: &mut MatrixMut<'_, T>,
) -> bool {
    T::packed_symm(alpha, a, b, side, triangle, beta, c)
}

/// Scalar types supported by matrix operations.
/// Implemented for `f32`, `f64`, [`Complex32`] and [`Complex64`].
pub trait MatrixScalar:
    private::Scalar
    + Copy
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Real component type.
    type Real: MatrixScalar<Real = Self::Real>;

    /// Additive identity.
    fn zero() -> Self;
    /// Multiplicative identity.
    fn one() -> Self;
    /// Complex conjugate (identity for real values).
    fn conj(self) -> Self;
    /// Real component.
    fn real(self) -> Self::Real;
    /// Forms a scalar with a zero imaginary component.
    fn from_real(value: Self::Real) -> Self;
}

macro_rules! real_scalar {
    ($ty:ty) => {
        impl MatrixScalar for $ty {
            type Real = Self;
            #[inline]
            fn zero() -> Self {
                0.0
            }
            #[inline]
            fn one() -> Self {
                1.0
            }
            #[inline]
            fn conj(self) -> Self {
                self
            }
            #[inline]
            fn real(self) -> Self {
                self
            }
            #[inline]
            fn from_real(value: Self) -> Self {
                value
            }
        }
    };
}
real_scalar!(f32);
real_scalar!(f64);

macro_rules! complex_scalar {
    ($ty:ident, $real:ty) => {
        impl MatrixScalar for $ty {
            type Real = $real;
            #[inline]
            fn zero() -> Self {
                Self::new(0.0, 0.0)
            }
            #[inline]
            fn one() -> Self {
                Self::new(1.0, 0.0)
            }
            #[inline]
            fn conj(self) -> Self {
                $ty::conj(self)
            }
            #[inline]
            fn real(self) -> $real {
                self.re
            }
            #[inline]
            fn from_real(value: $real) -> Self {
                Self::new(value, 0.0)
            }
        }

        impl Add for $ty {
            type Output = Self;
            #[inline]
            fn add(self, rhs: Self) -> Self {
                Self::new(self.re + rhs.re, self.im + rhs.im)
            }
        }
        impl Sub for $ty {
            type Output = Self;
            #[inline]
            fn sub(self, rhs: Self) -> Self {
                Self::new(self.re - rhs.re, self.im - rhs.im)
            }
        }
        impl Mul for $ty {
            type Output = Self;
            #[inline]
            fn mul(self, rhs: Self) -> Self {
                Self::new(
                    self.re * rhs.re - self.im * rhs.im,
                    self.re * rhs.im + self.im * rhs.re,
                )
            }
        }
        impl Neg for $ty {
            type Output = Self;
            #[inline]
            fn neg(self) -> Self {
                Self::new(-self.re, -self.im)
            }
        }
        impl Div for $ty {
            type Output = Self;
            #[inline]
            fn div(self, rhs: Self) -> Self {
                // Normalize before squaring. Scale the numerator early when
                // that is safe, so tiny components are not rounded away.
                let scale = rhs.re.abs().max(rhs.im.abs());
                let c = rhs.re / scale;
                let d = rhs.im / scale;
                let denom = c * c + d * d;
                let (c, d) = (c / denom, d / denom);
                if scale >= 1.0 || self.re.abs().max(self.im.abs()) <= <$real>::MAX * scale / 4.0 {
                    let a = self.re / scale;
                    let b = self.im / scale;
                    Self::new(a * c + b * d, b * c - a * d)
                } else {
                    Self::new(
                        (self.re * c + self.im * d) / scale,
                        (self.im * c - self.re * d) / scale,
                    )
                }
            }
        }
    };
}
complex_scalar!(Complex32, f32);
complex_scalar!(Complex64, f64);
