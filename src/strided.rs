use std::fmt;

/// Error constructing a strided vector view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrideError {
    /// Strides must be greater than zero.
    ZeroStride,
    /// The last addressed element cannot be represented as a `usize`.
    LengthOverflow,
    /// The view would address an element outside its backing slice.
    OutOfBounds {
        /// Length of the backing slice.
        data_len: usize,
        /// Index of the first element in the view.
        start: usize,
        /// Distance in elements between consecutive view elements.
        stride: usize,
        /// Number of elements in the view.
        len: usize,
    },
}

impl fmt::Display for StrideError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroStride => write!(f, "stride must be greater than zero"),
            Self::LengthOverflow => write!(f, "strided vector index overflow"),
            Self::OutOfBounds {
                data_len,
                start,
                stride,
                len,
            } => write!(
                f,
                "strided view (start={start}, stride={stride}, len={len}) exceeds slice length {data_len}"
            ),
        }
    }
}

impl std::error::Error for StrideError {}

fn validate(data_len: usize, start: usize, stride: usize, len: usize) -> Result<(), StrideError> {
    if stride == 0 {
        return Err(StrideError::ZeroStride);
    }
    let last = if len == 0 {
        start
    } else {
        (len - 1)
            .checked_mul(stride)
            .and_then(|offset| start.checked_add(offset))
            .ok_or(StrideError::LengthOverflow)?
    };
    if start > data_len || (len > 0 && last >= data_len) {
        return Err(StrideError::OutOfBounds {
            data_len,
            start,
            stride,
            len,
        });
    }
    Ok(())
}

/// An immutable view over a positive-stride vector in a slice.
#[derive(Debug, Clone, Copy)]
pub struct Strided<'a, T> {
    data: &'a [T],
    start: usize,
    stride: usize,
    len: usize,
}

impl<'a, T> Strided<'a, T> {
    /// Creates a view starting at `start`, containing `len` elements spaced
    /// `stride` elements apart.
    pub fn new(
        data: &'a [T],
        start: usize,
        stride: usize,
        len: usize,
    ) -> Result<Self, StrideError> {
        validate(data.len(), start, stride, len)?;
        Ok(Self {
            data,
            start,
            stride,
            len,
        })
    }

    /// Number of elements in the view.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the view contains no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Iterates over the elements in logical vector order.
    #[inline]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &T> + '_ {
        self.data[self.start..]
            .iter()
            .step_by(self.stride)
            .take(self.len)
    }
}

/// A mutable view over a positive-stride vector in a slice.
#[derive(Debug)]
pub struct StridedMut<'a, T> {
    data: &'a mut [T],
    start: usize,
    stride: usize,
    len: usize,
}

impl<'a, T> StridedMut<'a, T> {
    /// Creates a view starting at `start`, containing `len` elements spaced
    /// `stride` elements apart.
    pub fn new(
        data: &'a mut [T],
        start: usize,
        stride: usize,
        len: usize,
    ) -> Result<Self, StrideError> {
        validate(data.len(), start, stride, len)?;
        Ok(Self {
            data,
            start,
            stride,
            len,
        })
    }

    /// Number of elements in the view.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the view contains no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Iterates mutably over the elements in logical vector order.
    #[inline]
    pub fn iter_mut(&mut self) -> impl ExactSizeIterator<Item = &mut T> + '_ {
        self.data[self.start..]
            .iter_mut()
            .step_by(self.stride)
            .take(self.len)
    }
}
