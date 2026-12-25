//! Indices proven below an array length.

/// Index into a `[T; N]`, clamped below `N` (`N >= 1`) so callers can index without a bounds check.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct IndexBelow<const N: usize>(usize);

impl<const N: usize> IndexBelow<N> {
    /// First slot (`0`).
    // Not `clamped`, which rejects `N == 0` at compile time, so generic code can name the first slot
    // of a dimension it validates separately. Every method still const-asserts `N > 0`.
    pub(crate) const ZERO: Self = Self(0);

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

    /// The entry `offset` slots after this index in `slots`, wrapping once at `N`, or `None` if that
    /// is still past the end.
    // Checked single-wrap read that avoids clamping and indexing in sample-view loops.
    #[inline(always)]
    pub(crate) const fn read_after<T: Copy>(self, offset: usize, slots: &[T; N]) -> Option<T> {
        let index = self.get();
        let until_wrap = N - index;
        let physical = if offset >= until_wrap {
            offset - until_wrap
        } else {
            index + offset
        };
        match slots.split_at_checked(physical) {
            Some((_, [value, ..])) => Some(*value),
            _ => None,
        }
    }

    /// `distance` slots before this index, wrapping at `N` (caller: `distance <= N`).
    #[inline(always)]
    pub(crate) const fn wrapping_sub(self, distance: usize) -> Self {
        let index = self.get();
        Self::clamped(if distance <= index {
            index - distance
        } else {
            N - (distance - index)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_and_distances_wrap_like_modular_arithmetic() {
        let slots = [0_usize, 1, 2, 3, 4];
        for index in 0..5 {
            let at = IndexBelow::<5>::clamped(index);
            for step in 0..=5 {
                let after = (index + step) % 5;
                assert_eq!(at.read_after(step, &slots), Some(after));
                assert_eq!(*at.wrapping_sub(step).slot(&slots), (index + 5 - step) % 5);
                if step < 5 {
                    assert_eq!(*at.wrapping_add(step).slot(&slots), after);
                }
            }
            assert_eq!(at.read_after(10, &slots), None);
        }
    }
}
