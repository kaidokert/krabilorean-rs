//! Indices proven below an array length.

/// Index into a `[T; N]`, bounded below `N` (`N >= 1`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct IndexBelow<const N: usize>(usize);

impl<const N: usize> IndexBelow<N> {
    /// First slot (`0`).
    pub(crate) const ZERO: Self = Self::clamped(0);

    /// Clamps `index` into `0..N` (identity when `index < N`).
    #[inline(always)]
    pub(crate) const fn clamped(index: usize) -> Self {
        Self(Self::in_range(index))
    }

    #[inline(always)]
    const fn in_range(index: usize) -> usize {
        const { assert!(N > 0, "an indexed array needs at least one slot") };
        let last = N - 1;
        if index < last { index } else { last }
    }

    /// Unclamped index for test assertions.
    #[cfg(test)]
    pub(crate) const fn raw(index: usize) -> Self {
        Self(index)
    }

    /// Zero-based index below `N`.
    #[inline(always)]
    pub(crate) const fn get(self) -> usize {
        Self::in_range(self.0)
    }

    /// Next index, wrapping from `N - 1` to `0`.
    #[inline(always)]
    pub(crate) const fn wrapping_next(self) -> Self {
        let next = self.get() + 1;
        if next >= N { Self(0) } else { Self(next) }
    }

    /// `offset` slots after this index, wrapping modulo `N` (`offset < N`).
    #[inline(always)]
    pub(crate) const fn wrapping_add(self, offset: usize) -> Self {
        let index = self.get();
        let until_wrap = N - index;
        Self::clamped(if offset < until_wrap {
            index + offset
        } else {
            offset - until_wrap
        })
    }

    /// Borrows the indexed slot from `slots`.
    #[inline(always)]
    pub(crate) const fn slot<T>(self, slots: &[T; N]) -> &T {
        &slots[Self::in_range(self.0)]
    }

    /// Mutably borrows the indexed slot from `slots`.
    #[inline(always)]
    pub(crate) const fn slot_mut<T>(self, slots: &mut [T; N]) -> &mut T {
        &mut slots[Self::in_range(self.0)]
    }
}
