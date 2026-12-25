//! Stable, storage-independent indexed sample views.

use core::marker::PhantomData;

use crate::Error;
use crate::rolling::MAX_PROVEN_ROLLING_SAMPLES;

c0nst::c0nst! {
    /// Stable indexed view of `S` samples: [`Self::len`] and in-range [`Self::sample`] values must
    /// stay constant, and `index < self.len()` must return `Some` (or [`Error::ViewContractViolation`]).
    pub c0nst trait SampleView<S> {
        /// Number of samples visible through the view.
        fn len(&self) -> usize;

        /// Loads one sample, or `None` when the index is outside the view.
        fn sample(&self, index: usize) -> Option<S>;

        /// Returns whether the view contains no samples.
        fn is_empty(&self) -> bool {
            self.len() == 0
        }
    }

    c0nst impl<S: Copy> SampleView<S> for [S] {
        fn len(&self) -> usize {
            <[S]>::len(self)
        }

        fn sample(&self, index: usize) -> Option<S> {
            if index < <[S]>::len(self) {
                Some(self[index])
            } else {
                None
            }
        }
    }

    c0nst impl<S: Copy, const N: usize> SampleView<S> for [S; N] {
        fn len(&self) -> usize {
            N
        }

        fn sample(&self, index: usize) -> Option<S> {
            if index < N {
                Some(self[index])
            } else {
                None
            }
        }
    }
}

#[inline(always)]
const fn split_clamped<T>(slice: &[T], mid: usize) -> (&[T], &[T]) {
    match slice.split_at_checked(mid) {
        Some(parts) => parts,
        None => (slice, &[]),
    }
}

/// Chronological run of `S` samples held as up to two ring slices plus an optional trailing sample.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SampleRun<'a, S> {
    first: &'a [S],
    second: &'a [S],
    last: Option<S>,
}

impl<'a, S: Copy> SampleRun<'a, S> {
    /// Builds a run from a caller-proven ring subrange: `start + len <= CAPACITY`,
    /// `oldest < CAPACITY`, and `len < CAPACITY` when `last` is present.
    ///
    /// With `CAPACITY` bounded at compile time, these keep every run within
    /// [`MAX_PROVEN_ROLLING_SAMPLES`] samples, which the rolling arithmetic relies on instead of
    /// checking the length.
    pub(crate) const fn from_proven_ring<const CAPACITY: usize>(
        storage: &'a [S; CAPACITY],
        oldest: usize,
        start: usize,
        len: usize,
        last: Option<S>,
    ) -> Self {
        const {
            assert!(
                CAPACITY > 0 && CAPACITY <= MAX_PROVEN_ROLLING_SAMPLES,
                "sample runs need 1 <= CAPACITY <= MAX_PROVEN_ROLLING_SAMPLES"
            )
        };
        let until_wrap = CAPACITY - oldest;
        let physical = if start < until_wrap {
            oldest + start
        } else {
            start - until_wrap
        };
        let (head, tail) = split_clamped(storage, physical);
        let (first, _) = split_clamped(tail, len);
        let (second, _) = split_clamped(head, len - first.len());
        Self {
            first,
            second,
            last,
        }
    }

    /// Run over one contiguous slice, of any length so tests can reach the distributions' own
    /// counter-width checks.
    #[cfg(test)]
    pub(crate) const fn from_slice(samples: &'a [S]) -> Self {
        Self {
            first: samples,
            second: &[],
            last: None,
        }
    }

    /// Number of samples in the run.
    pub(crate) const fn len(&self) -> usize {
        self.first.len() + self.second.len() + self.last.is_some() as usize
    }

    /// Cursor starting at the oldest sample.
    pub(crate) const fn cursor(&self) -> RunCursor<'a, S> {
        RunCursor {
            first: self.first,
            second: self.second,
            last: self.last,
        }
    }
}

/// Front-to-back reader of a [`SampleRun`].
pub(crate) struct RunCursor<'a, S> {
    first: &'a [S],
    second: &'a [S],
    last: Option<S>,
}

impl<S: Copy> RunCursor<'_, S> {
    /// Next sample, or `None` once exhausted.
    #[inline(always)]
    pub(crate) const fn next(&mut self) -> Option<S> {
        if let [sample, rest @ ..] = self.first {
            self.first = rest;
            return Some(*sample);
        }
        if let [sample, rest @ ..] = self.second {
            self.second = rest;
            return Some(*sample);
        }
        self.last.take()
    }

    /// Skips `count` samples; skipping past the end leaves the cursor exhausted.
    pub(crate) const fn skip(&mut self, count: usize) {
        let mut remaining = count;
        if let Some((_, rest)) = self.first.split_at_checked(remaining) {
            self.first = rest;
            return;
        }
        remaining -= self.first.len();
        self.first = &[];
        if let Some((_, rest)) = self.second.split_at_checked(remaining) {
            self.second = rest;
            return;
        }
        self.second = &[];
        self.last = None;
    }
}

/// A validated subrange of another stable view of `S` samples.
#[derive(Debug)]
pub struct SubView<'a, V: SampleView<S> + ?Sized, S> {
    source: &'a V,
    start: usize,
    len: usize,
    sample: PhantomData<fn() -> S>,
}

impl<V: SampleView<S> + ?Sized, S> Clone for SubView<'_, V, S> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<V: SampleView<S> + ?Sized, S> Copy for SubView<'_, V, S> {}

c0nst::c0nst! {
    impl<'a, V: SampleView<S> + ?Sized, S> SubView<'a, V, S> {
        /// Creates a subview after validating the requested range.
        pub c0nst fn new(source: &'a V, start: usize, len: usize) -> Result<Self, Error>
        where
            V: [c0nst] SampleView<S>,
        {
            let Some(end) = start.checked_add(len) else {
                return Err(Error::InvalidConfiguration);
            };
            if end > source.len() {
                return Err(Error::InvalidConfiguration);
            }
            Ok(Self {
                source,
                start,
                len,
                sample: PhantomData,
            })
        }
    }

    c0nst impl<V: [c0nst] SampleView<S> + ?Sized, S> SampleView<S> for SubView<'_, V, S> {
        fn len(&self) -> usize {
            self.len
        }

        fn sample(&self, index: usize) -> Option<S> {
            if index >= self.len {
                return None;
            }
            match self.start.checked_add(index) {
                Some(source_index) => self.source.sample(source_index),
                None => None,
            }
        }
    }
}

/// A view backed by a caller-provided loading function.
#[derive(Clone, Copy)]
pub struct FunctionView<F> {
    len: usize,
    load: F,
}

impl<F> FunctionView<F> {
    /// Creates a function-backed view with a declared length.
    pub const fn new(len: usize, load: F) -> Self {
        Self { len, load }
    }
}

impl<F, S> SampleView<S> for FunctionView<F>
where
    F: Fn(usize) -> Option<S>,
{
    fn len(&self) -> usize {
        self.len
    }

    fn sample(&self, index: usize) -> Option<S> {
        if index >= self.len {
            None
        } else {
            (self.load)(index)
        }
    }
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use super::{FunctionView, SampleRun, SampleView, SubView};
    use crate::Error;

    #[test]
    fn views_work_across_sample_words() {
        let samples = [i32::MIN, -1, 0, 1, i32::MAX];
        assert!(!SampleView::is_empty(&samples));
        let slice: &[i32] = &samples;
        assert_eq!((slice.sample(0), slice.sample(5)), (Some(i32::MIN), None));
        assert!(SampleView::is_empty(&[0_u8; 0][..]));

        let sub = SubView::new(&samples, 1, 3).expect("in range");
        assert!(!std::format!("{sub:?}").is_empty());
        #[allow(clippy::clone_on_copy)]
        let copied = sub.clone();
        assert_eq!(SampleView::len(&copied), 3);
        assert_eq!(
            (copied.sample(0), copied.sample(2), copied.sample(3)),
            (Some(-1), Some(1), None)
        );

        let function = FunctionView::new(2, |index: usize| u32::try_from(index).ok());
        assert_eq!(SampleView::len(&function), 2);
        assert_eq!(
            (function.sample(0), function.sample(1), function.sample(2)),
            (Some(0_u32), Some(1_u32), None)
        );
    }

    fn collect<S: Copy>(run: SampleRun<'_, S>) -> std::vec::Vec<S> {
        let mut cursor = run.cursor();
        let mut out = std::vec::Vec::new();
        while let Some(sample) = cursor.next() {
            out.push(sample);
        }
        out
    }

    #[test]
    fn ring_runs_match_logical_order_at_every_offset_and_length() {
        let storage = [0_u8, 1, 2, 3, 4];
        for oldest in 0..5 {
            for start in 0..=5 {
                for len in 0..=(5 - start) {
                    for last in [None, Some(9_u8)] {
                        if last.is_some() && len == 5 {
                            continue;
                        }
                        let run = SampleRun::from_proven_ring(&storage, oldest, start, len, last);
                        let mut expected: std::vec::Vec<u8> = (0..len)
                            .map(|i| storage[(oldest + start + i) % 5])
                            .collect();
                        expected.extend(last);
                        assert_eq!(run.len(), expected.len());
                        assert_eq!(collect(run), expected, "{oldest} {start} {len} {last:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn skipping_a_run_crosses_slices_and_can_exhaust_it() {
        let storage = [0_u8, 1, 2, 3, 4];
        let run = SampleRun::from_proven_ring(&storage, 3, 0, 4, Some(9));
        assert_eq!(collect(run), [3, 4, 0, 1, 9]);
        for skip in 0..=7 {
            let mut cursor = run.cursor();
            cursor.skip(skip);
            let mut rest = std::vec::Vec::new();
            while let Some(sample) = cursor.next() {
                rest.push(sample);
            }
            let expected: &[u8] = [3_u8, 4, 0, 1, 9].get(skip..).unwrap_or(&[]);
            assert_eq!(rest, expected, "skip {skip}");
        }
        assert_eq!(collect(SampleRun::from_slice(&[7_i16, 8])), [7, 8]);
        assert!(!std::format!("{run:?}").is_empty());
    }

    #[test]
    fn subview_rejects_out_of_bounds_and_never_reads_outside_declared_range() {
        let values = [10_i16, 20, 30, 40, 50];
        assert_eq!(
            SubView::new(&values, 3, 3).unwrap_err(),
            Error::InvalidConfiguration
        );
        assert_eq!(
            SubView::new(&values, usize::MAX, 1).unwrap_err(),
            Error::InvalidConfiguration
        );

        let seen_mask = Cell::new(0_u32);
        let source = FunctionView::new(values.len(), |index| {
            seen_mask.set(seen_mask.get() | (1_u32 << index));
            values.get(index).copied()
        });
        let sub = SubView::new(&source, 1, 3).expect("valid subrange");
        assert_eq!(sub.sample(0), Some(20));
        assert_eq!(sub.sample(1), Some(30));
        assert_eq!(sub.sample(2), Some(40));
        assert_eq!(sub.sample(3), None);
        assert_eq!(source.sample(values.len()), None);
        assert_eq!(seen_mask.get(), 0b01110);
    }
}
