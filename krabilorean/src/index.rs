//! Indices proven below an array length.

/// Index into a `[T; N]`, clamped below `N` (`N >= 1`) so callers can index without a bounds check.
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

    /// An unclamped index, so that an oracle comparison catches an out-of-range result.
    #[cfg(test)]
    pub(crate) const fn raw(index: usize) -> Self {
        Self(index)
    }

    /// Zero-based index, below `N`.
    #[inline(always)]
    pub(crate) const fn get(self) -> usize {
        // Clamped on read as well, so that code doing its own arithmetic on the index sees the bound.
        Self::in_range(self.0)
    }

    /// The next index, wrapping from `N - 1` to `0`.
    #[inline(always)]
    pub(crate) const fn wrapping_next(self) -> Self {
        let next = self.get() + 1;
        if next >= N { Self(0) } else { Self(next) }
    }

    /// `offset` slots after this index, wrapping at `N` (caller: `offset < N`).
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

    /// The index's slot in `slots`.
    #[inline(always)]
    pub(crate) const fn slot<T>(self, slots: &[T; N]) -> &T {
        // Clamped again here so that the bound holds even where `clamped` was not inlined.
        &slots[Self::in_range(self.0)]
    }

    /// The index's slot in `slots`, mutably.
    #[inline(always)]
    pub(crate) const fn slot_mut<T>(self, slots: &mut [T; N]) -> &mut T {
        &mut slots[Self::in_range(self.0)]
    }
}
