use std::{fmt, slice};

/// Error constructing a strided vector view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrideError {
    /// Strides must be nonzero.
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
        stride: isize,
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

fn validate(data_len: usize, start: usize, stride: isize, len: usize) -> Result<(), StrideError> {
    if stride == 0 {
        return Err(StrideError::ZeroStride);
    }
    if len == 0 {
        if start > data_len {
            return Err(StrideError::OutOfBounds {
                data_len,
                start,
                stride,
                len,
            });
        }
        return Ok(());
    }

    let offset = (len - 1)
        .checked_mul(stride.unsigned_abs())
        .ok_or(StrideError::LengthOverflow)?;
    let last = if stride > 0 {
        start
            .checked_add(offset)
            .ok_or(StrideError::LengthOverflow)?
    } else {
        start.checked_sub(offset).ok_or(StrideError::OutOfBounds {
            data_len,
            start,
            stride,
            len,
        })?
    };
    if start >= data_len || last >= data_len {
        return Err(StrideError::OutOfBounds {
            data_len,
            start,
            stride,
            len,
        });
    }
    Ok(())
}

/// An immutable view over a nonzero-stride vector in a slice.
#[derive(Debug, Clone, Copy)]
pub struct Strided<'a, T> {
    data: &'a [T],
    start: usize,
    stride: isize,
    len: usize,
}

impl<'a, T> Strided<'a, T> {
    /// Creates a view starting at `start`, containing `len` elements spaced
    /// `stride` elements apart. Negative strides walk toward lower indices.
    pub fn new(
        data: &'a [T],
        start: usize,
        stride: isize,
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
        let data = self.data;
        let start = self.start;
        let stride = self.stride;
        (0..self.len).map(move |i| {
            let index = if stride > 0 {
                start + i * stride as usize
            } else {
                start - i * stride.unsigned_abs()
            };
            &data[index]
        })
    }
}

/// A mutable view over a nonzero-stride vector in a slice.
#[derive(Debug)]
pub struct StridedMut<'a, T> {
    data: &'a mut [T],
    start: usize,
    stride: isize,
    len: usize,
}

impl<'a, T> StridedMut<'a, T> {
    /// Creates a view starting at `start`, containing `len` elements spaced
    /// `stride` elements apart. Negative strides walk toward lower indices.
    pub fn new(
        data: &'a mut [T],
        start: usize,
        stride: isize,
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
    pub fn iter_mut(&mut self) -> StridedMutIter<'_, T> {
        let len = self.len;
        if len == 0 {
            return StridedMutIter {
                inner: StridedMutIterInner::Forward(
                    self.data[self.start..].iter_mut().step_by(1).take(0),
                ),
            };
        }
        if self.stride > 0 {
            StridedMutIter {
                inner: StridedMutIterInner::Forward(
                    self.data[self.start..]
                        .iter_mut()
                        .step_by(self.stride as usize)
                        .take(len),
                ),
            }
        } else {
            let stride = self.stride.unsigned_abs();
            let first = if len == 0 {
                self.start
            } else {
                self.start - (len - 1) * stride
            };
            StridedMutIter {
                inner: StridedMutIterInner::Backward(
                    self.data[first..=self.start]
                        .iter_mut()
                        .rev()
                        .step_by(stride)
                        .take(len),
                ),
            }
        }
    }
}

type ForwardIter<'a, T> = std::iter::Take<std::iter::StepBy<slice::IterMut<'a, T>>>;
type BackwardIter<'a, T> =
    std::iter::Take<std::iter::StepBy<std::iter::Rev<slice::IterMut<'a, T>>>>;

enum StridedMutIterInner<'a, T> {
    Forward(ForwardIter<'a, T>),
    Backward(BackwardIter<'a, T>),
}

/// Mutable iterator returned by [`StridedMut::iter_mut`].
pub struct StridedMutIter<'a, T> {
    inner: StridedMutIterInner<'a, T>,
}

impl<'a, T> Iterator for StridedMutIter<'a, T> {
    type Item = &'a mut T;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.inner {
            StridedMutIterInner::Forward(iter) => iter.next(),
            StridedMutIterInner::Backward(iter) => iter.next(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.len();
        (len, Some(len))
    }
}

impl<T> ExactSizeIterator for StridedMutIter<'_, T> {
    fn len(&self) -> usize {
        match &self.inner {
            StridedMutIterInner::Forward(iter) => iter.len(),
            StridedMutIterInner::Backward(iter) => iter.len(),
        }
    }
}
