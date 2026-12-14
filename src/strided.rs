use std::{fmt, ops::Range, slice};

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
            Self::ZeroStride => write!(f, "stride must be nonzero"),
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

fn span(
    data_len: usize,
    start: usize,
    stride: isize,
    len: usize,
) -> Result<Range<usize>, StrideError> {
    if stride == 0 {
        return Err(StrideError::ZeroStride);
    }
    let out_of_bounds = StrideError::OutOfBounds {
        data_len,
        start,
        stride,
        len,
    };
    if len == 0 {
        return (start <= data_len)
            .then_some(start..start)
            .ok_or(out_of_bounds);
    }

    let offset = (len - 1)
        .checked_mul(stride.unsigned_abs())
        .ok_or(StrideError::LengthOverflow)?;
    let last = if stride > 0 {
        start
            .checked_add(offset)
            .ok_or(StrideError::LengthOverflow)?
    } else {
        start.checked_sub(offset).ok_or(out_of_bounds)?
    };
    if start >= data_len || last >= data_len {
        return Err(out_of_bounds);
    }
    Ok(start.min(last)..start.max(last) + 1)
}

fn step_value(step: usize) -> Result<isize, StrideError> {
    if step == 0 {
        return Err(StrideError::ZeroStride);
    }
    isize::try_from(step).map_err(|_| StrideError::LengthOverflow)
}

/// An immutable view over a nonzero-stride vector in a slice.
#[derive(Debug, Clone, Copy)]
pub struct Strided<'a, T> {
    data: &'a [T],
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
        let span = span(data.len(), start, stride, len)?;
        Ok(Self {
            data: &data[span],
            stride,
            len,
        })
    }

    /// Views a contiguous slice, for example as the other operand of a
    /// dot product with a strided vector.
    #[inline]
    pub fn from_slice(data: &'a [T]) -> Self {
        Self {
            data,
            stride: 1,
            len: data.len(),
        }
    }

    /// Selects the first element and every `step`th element after it.
    pub fn every(data: &'a [T], step: usize) -> Result<Self, StrideError> {
        let stride = step_value(step)?;
        Ok(Self {
            data,
            stride,
            len: data.len().div_ceil(step),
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

    /// Borrows the backing span only when it is in logical vector order.
    #[inline]
    pub(crate) fn as_slice(&self) -> Option<&'a [T]> {
        (self.stride == 1).then_some(self.data)
    }

    /// Returns the backing span and its signed increment.
    #[inline]
    pub(crate) fn storage(&self) -> (&'a [T], isize) {
        (self.data, self.stride)
    }

    /// Iterates over the elements in logical vector order.
    #[inline]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &T> + '_ {
        let data = self.data;
        let stride = self.stride;
        (0..self.len).map(move |i| {
            let index = if stride > 0 {
                i * stride as usize
            } else {
                data.len() - 1 - i * stride.unsigned_abs()
            };
            &data[index]
        })
    }
}

/// A mutable view over a nonzero-stride vector in a slice.
#[derive(Debug)]
pub struct StridedMut<'a, T> {
    data: &'a mut [T],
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
        let span = span(data.len(), start, stride, len)?;
        Ok(Self {
            data: &mut data[span],
            stride,
            len,
        })
    }

    /// Views a contiguous slice as a mutable vector.
    #[inline]
    pub fn from_slice(data: &'a mut [T]) -> Self {
        let len = data.len();
        Self {
            data,
            stride: 1,
            len,
        }
    }

    /// Selects the first element and every `step`th element after it.
    pub fn every(data: &'a mut [T], step: usize) -> Result<Self, StrideError> {
        let stride = step_value(step)?;
        let len = data.len().div_ceil(step);
        Ok(Self { data, stride, len })
    }

    /// Borrows this view for read-only operations.
    #[inline]
    pub fn as_view(&self) -> Strided<'_, T> {
        Strided {
            data: self.data,
            stride: self.stride,
            len: self.len,
        }
    }

    /// Borrows the physical span for order-independent elementwise kernels.
    #[inline]
    pub(crate) fn unit_stride_data_mut(&mut self) -> Option<&mut [T]> {
        if matches!(self.stride, -1 | 1) {
            Some(self.data)
        } else {
            None
        }
    }

    /// Returns physical spans for elementwise updates. With two reversed
    /// views, traversing both spans forwards preserves the logical pairing.
    #[inline]
    pub(crate) fn elementwise_slices<'b>(
        &mut self,
        source: &Strided<'b, T>,
    ) -> Option<(&'b [T], &mut [T])> {
        if self.stride != source.stride {
            return None;
        }
        Some((source.data, self.unit_stride_data_mut()?))
    }

    /// Like `elementwise_slices`, for operations that update both vectors.
    #[inline]
    pub(crate) fn elementwise_slices_mut<'b>(
        &mut self,
        other: &'b mut StridedMut<'_, T>,
    ) -> Option<(&mut [T], &'b mut [T])> {
        if self.stride != other.stride {
            return None;
        }
        Some((self.unit_stride_data_mut()?, other.data))
    }

    /// Updates two vectors with matching directions and increments.
    /// The caller has already checked that the lengths match.
    #[inline]
    pub(crate) fn update_mut_pair_stride_two_or_four(
        &mut self,
        other: &mut StridedMut<'_, T>,
        update: impl FnMut(&mut T, &mut T),
    ) -> bool {
        if self.stride != other.stride {
            return false;
        }
        match self.stride.unsigned_abs() {
            2 => self.update_strided_mut_pair::<2, 8>(other, update),
            4 => self.update_strided_mut_pair::<4, 16>(other, update),
            _ => return false,
        }
        true
    }

    #[inline]
    fn update_strided_mut_pair<const STEP: usize, const BLOCK: usize>(
        &mut self,
        other: &mut StridedMut<'_, T>,
        mut update: impl FnMut(&mut T, &mut T),
    ) {
        // A view can end at its last selected element, without padding.
        let end = self.len.saturating_sub(1) / 4 * BLOCK;
        let (left, left_tail) = self.data.split_at_mut(end);
        let (right, right_tail) = other.data.split_at_mut(end);
        for (left, right) in left
            .as_chunks_mut::<BLOCK>()
            .0
            .iter_mut()
            .zip(right.as_chunks_mut::<BLOCK>().0)
        {
            update(&mut left[0], &mut right[0]);
            update(&mut left[STEP], &mut right[STEP]);
            update(&mut left[2 * STEP], &mut right[2 * STEP]);
            update(&mut left[3 * STEP], &mut right[3 * STEP]);
        }
        for (left, right) in left_tail
            .iter_mut()
            .step_by(STEP)
            .zip(right_tail.iter_mut().step_by(STEP))
        {
            update(left, right);
        }
    }

    #[inline]
    pub(crate) fn update_stride_two_or_four(&mut self, update: impl FnMut(&mut T)) -> bool {
        match self.stride.unsigned_abs() {
            2 => self.update_strided_chunks::<2, 8>(update),
            4 => self.update_strided_chunks::<4, 16>(update),
            _ => return false,
        }
        true
    }

    #[inline]
    fn update_strided_chunks<const STRIDE: usize, const CHUNK: usize>(
        &mut self,
        mut update: impl FnMut(&mut T),
    ) {
        // Physical order is equivalent for independent unary updates, even
        // for a reversed view. The last group may omit trailing padding.
        let end = self.len.saturating_sub(1) / 4 * CHUNK;
        let (blocks, tail) = self.data.split_at_mut(end);
        for block in blocks.as_chunks_mut::<CHUNK>().0 {
            update(&mut block[0]);
            update(&mut block[STRIDE]);
            update(&mut block[2 * STRIDE]);
            update(&mut block[3 * STRIDE]);
        }
        for item in tail.iter_mut().step_by(STRIDE) {
            update(item);
        }
    }

    /// Applies an elementwise update to matching stride-two or stride-four views.
    /// The caller has already checked that the lengths match.
    #[inline]
    pub(crate) fn update_pair_stride_two_or_four(
        &mut self,
        source: &Strided<'_, T>,
        update: impl FnMut(&T, &mut T),
    ) -> bool {
        if self.stride != source.stride {
            return false;
        }
        match self.stride.unsigned_abs() {
            2 => self.update_binary_chunks::<2, 8>(source, update),
            4 => self.update_binary_chunks::<4, 16>(source, update),
            _ => return false,
        }
        true
    }

    #[inline]
    fn update_binary_chunks<const STRIDE: usize, const CHUNK: usize>(
        &mut self,
        source: &Strided<'_, T>,
        mut update: impl FnMut(&T, &mut T),
    ) {
        // Two reversed views can be traversed in physical order because
        // reversal preserves the pairing between their elements.
        // Leave the final lane group for the tail. Either view may
        // end immediately at its last selected element.
        let end = self.len.saturating_sub(1) / 4 * CHUNK;
        let (src_blocks, src_tail) = source.data.split_at(end);
        let (dst_blocks, dst_tail) = self.data.split_at_mut(end);
        for (src, dst) in src_blocks
            .as_chunks::<CHUNK>()
            .0
            .iter()
            .zip(dst_blocks.as_chunks_mut::<CHUNK>().0)
        {
            update(&src[0], &mut dst[0]);
            update(&src[STRIDE], &mut dst[STRIDE]);
            update(&src[2 * STRIDE], &mut dst[2 * STRIDE]);
            update(&src[3 * STRIDE], &mut dst[3 * STRIDE]);
        }
        for (src, dst) in src_tail
            .iter()
            .step_by(STRIDE)
            .zip(dst_tail.iter_mut().step_by(STRIDE))
        {
            update(src, dst);
        }
    }

    /// Copies elements in logical order after checking lengths.
    #[inline]
    pub fn copy_from(&mut self, source: &Strided<'_, T>) -> Result<(), crate::LengthMismatch>
    where
        T: Copy,
    {
        crate::check_lengths(source.len(), self.len())?;
        if let Some((src, dst)) = self.elementwise_slices(source) {
            dst.copy_from_slice(src);
            return Ok(());
        }
        if self.update_pair_stride_two_or_four(source, |src, dst| *dst = *src) {
            return Ok(());
        }
        if self.stride == source.stride && self.stride.unsigned_abs() == 16 {
            self.update_binary_chunks::<16, 64>(source, |src, dst| *dst = *src);
            return Ok(());
        }
        for (src, dst) in source.iter().zip(self.iter_mut()) {
            *dst = *src;
        }
        Ok(())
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
        let stride = self.stride.unsigned_abs();
        let iter = self.data.iter_mut();
        let inner = if self.stride > 0 {
            StridedMutIterInner::Forward(iter.step_by(stride))
        } else {
            StridedMutIterInner::Backward(iter.rev().step_by(stride))
        };
        StridedMutIter { inner }
    }
}

type ForwardIter<'a, T> = std::iter::StepBy<slice::IterMut<'a, T>>;
type BackwardIter<'a, T> = std::iter::StepBy<std::iter::Rev<slice::IterMut<'a, T>>>;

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

    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        match &mut self.inner {
            StridedMutIterInner::Forward(iter) => iter.nth(n),
            StridedMutIterInner::Backward(iter) => iter.nth(n),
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

impl<T> AsRef<Self> for Strided<'_, T> {
    #[inline]
    fn as_ref(&self) -> &Self {
        self
    }
}

impl<T> AsMut<Self> for StridedMut<'_, T> {
    #[inline]
    fn as_mut(&mut self) -> &mut Self {
        self
    }
}
