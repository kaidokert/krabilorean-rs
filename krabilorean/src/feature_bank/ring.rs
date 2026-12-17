//! Write position and fill level of one feature-bank channel ring.

use crate::index::IndexBelow;

/// Write position and fill level of a `[T; CAPACITY]` ring (`retained <= CAPACITY`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct RingCursor<const CAPACITY: usize> {
    retained: usize,
    next_write: IndexBelow<CAPACITY>,
}

impl<const CAPACITY: usize> RingCursor<CAPACITY> {
    /// Cursor of a ring that holds nothing.
    pub(super) const EMPTY: Self = Self {
        retained: 0,
        next_write: IndexBelow::ZERO,
    };

    /// Entries held, at most `CAPACITY`.
    #[inline(always)]
    pub(super) const fn retained(self) -> usize {
        self.retained
    }

    /// Next slot to be written.
    #[inline(always)]
    pub(super) const fn next_write(self) -> IndexBelow<CAPACITY> {
        self.next_write
    }

    /// Accounts for one entry written at [`next_write`](Self::next_write).
    #[inline(always)]
    pub(super) const fn advance(&mut self) {
        if self.retained < CAPACITY {
            self.retained += 1;
        }
        self.next_write = self.next_write.wrapping_next();
    }

    /// Slot written `age` entries ago (`1` is the newest), or `None` if `age == 0` or fewer entries
    /// are held.
    #[inline(always)]
    pub(super) const fn written_ago(self, age: usize) -> Option<IndexBelow<CAPACITY>> {
        if age > 0 && age <= self.retained {
            Some(self.next_write.wrapping_sub(age))
        } else {
            None
        }
    }

    /// Oldest slot and length of the newest `configured` entries, or of all when fewer are held.
    #[inline(always)]
    pub(super) const fn suffix(self, configured: usize) -> (IndexBelow<CAPACITY>, usize) {
        let len = if self.retained < configured {
            self.retained
        } else {
            configured
        };
        (self.next_write.wrapping_sub(len), len)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::vec::Vec;

    use super::*;

    fn check_against_queue<const CAPACITY: usize>() {
        let mut cursor = RingCursor::<CAPACITY>::EMPTY;
        let mut slots = [0_usize; CAPACITY];
        let mut queue = VecDeque::new();
        for value in 1..=3 * CAPACITY + 1 {
            *cursor.next_write().slot_mut(&mut slots) = value;
            cursor.advance();
            queue.push_back(value);
            if queue.len() > CAPACITY {
                queue.pop_front();
            }
            assert_eq!(cursor.retained(), queue.len());
            assert_eq!(cursor.written_ago(0), None);
            for age in 1..=CAPACITY + 1 {
                let expected = queue.len().checked_sub(age).map(|index| queue[index]);
                let actual = cursor.written_ago(age).map(|index| *index.slot(&slots));
                assert_eq!(actual, expected);
            }
            for configured in 1..=CAPACITY + 1 {
                let (start, len) = cursor.suffix(configured);
                let actual: Vec<_> = (0..len)
                    .map(|offset| *start.wrapping_add(offset).slot(&slots))
                    .collect();
                let skipped = queue.len().saturating_sub(configured);
                let expected: Vec<_> = queue.iter().skip(skipped).copied().collect();
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn cursor_matches_a_queue_at_every_fill_level_and_wrap() {
        assert_eq!(RingCursor::<4>::EMPTY.written_ago(0), None);
        assert_eq!(RingCursor::<4>::EMPTY.written_ago(1), None);
        assert_eq!(RingCursor::<4>::EMPTY.suffix(4).1, 0);
        check_against_queue::<1>();
        check_against_queue::<2>();
        check_against_queue::<3>();
        check_against_queue::<8>();
    }
}
