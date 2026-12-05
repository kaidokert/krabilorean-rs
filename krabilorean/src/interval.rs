//! Bounded history of caller-defined online-summary intervals.
//!
//! The caller owns clocks and scheduling and calls [`IntervalHistory::rotate`] at each boundary.
//! Completed intervals live in a fixed-capacity oldest-replacing ring; any recent suffix of that
//! ring can be merged into an owned profile under its selected slot contracts.

use crate::Error;
use crate::online::{EmptyOnlineProfile, MergeableOnline};
use crate::policy::{Checked, CounterWord};

/// Returns whether an interval-history capacity can retain at least one completed interval and hold
/// `INTERVALS + 1` total merge steps without `usize` overflow.
pub const fn interval_capacity_is_valid<const INTERVALS: usize>() -> bool {
    INTERVALS > 0 && INTERVALS < usize::MAX
}

/// Current sample and interval counts of an [`IntervalHistory`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntervalStatus<C> {
    /// Samples accumulated since the most recent rotation or reset.
    pub active_samples: C,
    /// Completed intervals currently retained (`0..=interval_capacity`).
    pub completed_intervals: usize,
    /// Compile-time completed-interval capacity.
    pub interval_capacity: usize,
}

/// Outcome of one accepted non-empty [`IntervalHistory::rotate`] call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Rotation<C: CounterWord> {
    /// Samples in the interval that became complete.
    pub samples: C::NonZero,
    /// `true` when the rotation overwrote the oldest retained interval.
    pub replaced_oldest: bool,
}

const _: () = assert!(
    core::mem::size_of::<Option<Rotation<u8>>>() == core::mem::size_of::<Rotation<u8>>()
        && core::mem::size_of::<Option<Rotation<u16>>>() == core::mem::size_of::<Rotation<u16>>()
        && core::mem::size_of::<Option<Rotation<u32>>>() == core::mem::size_of::<Rotation<u32>>()
        && core::mem::size_of::<Option<Rotation<u64>>>() == core::mem::size_of::<Rotation<u64>>()
);

/// Static storage and worst-case merge-step bounds for a concrete [`IntervalHistory`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntervalRequirements {
    /// Maximum retained completed intervals.
    pub retained_intervals: usize,
    /// Bytes in one selected online profile `P`.
    pub profile_bytes: usize,
    /// Bytes in the complete `IntervalHistory` value.
    pub history_bytes: usize,
    /// Bytes in one borrowed [`IntervalSnapshot`].
    pub snapshot_bytes: usize,
    /// Maximum profile merges performed by [`IntervalHistory::merged_recent`].
    pub maximum_completed_merges: usize,
    /// Maximum profile merges performed by [`IntervalHistory::merged_recent_with_active`].
    pub maximum_merges_with_active: usize,
}

/// Fixed-capacity ring of bounded [`MergeableOnline`] interval summaries.
///
/// Storage holds one active profile plus `INTERVALS` completed profiles. [`Self::rotate`] copies
/// and resets one statically sized profile in `O(profile_size)` work independent of sample count.
/// [`Self::merged_recent`] and [`Self::merged_recent_with_active`] perform at most `INTERVALS` or
/// `INTERVALS + 1` profile merges in chronological order; exact slots reproduce single-pass stream
/// concatenation across interval boundaries, while approximate slots such as
/// [`HeavyHitters`](crate::online::HeavyHitters) preserve their documented error bounds.
///
/// `C` counts samples accepted into the active interval: an [`Self::update`] that overflows `C`
/// returns [`Error::Overflow`] without mutating the active profile. `C` is independent of the
/// counter words chosen inside `P`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntervalHistory<P, const INTERVALS: usize, C> {
    active: P,
    completed: [P; INTERVALS],
    oldest: usize,
    completed_len: usize,
    active_samples: C,
}

/// Borrowed view of an [`IntervalHistory`]'s active and completed profiles.
#[derive(Clone, Copy, Debug)]
pub struct IntervalSnapshot<'a, P, const INTERVALS: usize, C> {
    history: &'a IntervalHistory<P, INTERVALS, C>,
}

const fn ring_index<const CAPACITY: usize>(base: usize, offset: usize) -> usize {
    let until_wrap = CAPACITY.saturating_sub(base);
    if offset >= until_wrap {
        offset - until_wrap
    } else {
        base + offset
    }
}

impl<'a, P: MergeableOnline, const INTERVALS: usize, C: CounterWord>
    IntervalSnapshot<'a, P, INTERVALS, C>
{
    /// Returns current counts and capacity.
    pub const fn status(&self) -> IntervalStatus<C> {
        self.history.status()
    }

    /// Borrows the active partial-interval profile.
    pub const fn active(&self) -> &'a P {
        self.history.active()
    }

    /// Borrows a retained completed profile by age (`0` is most recent).
    pub const fn completed_newest(&self, age: usize) -> Option<&'a P> {
        self.history.completed_newest(age)
    }
}

impl<P: MergeableOnline, const INTERVALS: usize, C: CounterWord> IntervalHistory<P, INTERVALS, C> {
    /// Creates an empty history in `const` evaluation from a builder-proven empty profile template.
    ///
    /// Callable in `const` on stable Rust because [`EmptyOnlineProfile`] holds a freshly built
    /// profile without calling [`MergeableOnline::reset`].
    pub const fn from_empty(template: EmptyOnlineProfile<P>) -> Result<Self, Error> {
        if !interval_capacity_is_valid::<INTERVALS>() {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self::assemble_empty(template.into_profile()))
    }

    const fn assemble_empty(profile: P) -> Self {
        Self {
            active: profile,
            completed: [profile; INTERVALS],
            oldest: 0,
            completed_len: 0,
            active_samples: C::ZERO,
        }
    }

    /// Returns static storage sizes and worst-case merge counts.
    pub const fn requirements(&self) -> IntervalRequirements {
        IntervalRequirements {
            retained_intervals: INTERVALS,
            profile_bytes: core::mem::size_of::<P>(),
            history_bytes: core::mem::size_of::<Self>(),
            snapshot_bytes: core::mem::size_of::<IntervalSnapshot<'_, P, INTERVALS, C>>(),
            maximum_completed_merges: INTERVALS,
            maximum_merges_with_active: INTERVALS + 1,
        }
    }

    /// Returns current counts and capacity.
    pub const fn status(&self) -> IntervalStatus<C> {
        IntervalStatus {
            active_samples: self.active_samples,
            completed_intervals: self.completed_len,
            interval_capacity: INTERVALS,
        }
    }

    /// Borrows active and completed profiles.
    pub const fn snapshot(&self) -> IntervalSnapshot<'_, P, INTERVALS, C> {
        IntervalSnapshot { history: self }
    }

    /// Borrows the active partial-interval profile.
    pub const fn active(&self) -> &P {
        &self.active
    }

    /// Borrows a retained completed profile by age (`0` is most recent).
    pub const fn completed_newest(&self, age: usize) -> Option<&P> {
        if age >= self.completed_len {
            return None;
        }
        let oldest_offset = self.completed_len - 1 - age;
        match self
            .completed
            .split_at_checked(ring_index::<INTERVALS>(self.oldest, oldest_offset))
        {
            Some((_, [profile, ..])) => Some(profile),
            _ => None,
        }
    }
}

c0nst::c0nst! {
    impl<P: MergeableOnline, const INTERVALS: usize, C: CounterWord> IntervalHistory<P, INTERVALS, C> {
        /// Creates an empty history from a configured profile template.
        ///
        /// Accumulated samples on `profile` are cleared via [`MergeableOnline::reset`] while
        /// preserving runtime configuration such as histogram bounds and thresholds.
        pub c0nst fn new(mut profile: P) -> Result<Self, Error>
        where
            P: [c0nst] MergeableOnline,
        {
            if !interval_capacity_is_valid::<INTERVALS>() {
                return Err(Error::InvalidConfiguration);
            }
            profile.reset();
            Ok(Self::assemble_empty(profile))
        }

        /// Accepts one sample into the active interval transactionally.
        #[allow(clippy::question_mark)]
        pub c0nst fn update(&mut self, sample: P::Sample) -> Result<(), Error>
        where
            P: [c0nst] MergeableOnline,
            C: [c0nst] CounterWord,
        {
            let samples = match C::add::<Checked>(self.active_samples, C::ONE) {
                Ok(samples) => samples.value,
                Err(error) => return Err(error),
            };
            if let Err(error) = self.active.update(sample) {
                return Err(error);
            }
            self.active_samples = samples;
            Ok(())
        }

        /// Completes the non-empty active interval at a caller-chosen boundary.
        ///
        /// Returns [`Error::EmptyInput`] without mutating state when `active_samples` is zero. Once
        /// `INTERVALS` completed intervals are retained, each rotation overwrites the oldest one.
        pub c0nst fn rotate(&mut self) -> Result<Rotation<C>, Error>
        where
            P: [c0nst] MergeableOnline,
            C: [c0nst] CounterWord,
        {
            let Some(samples) = self.active_samples.into_nonzero() else {
                return Err(Error::EmptyInput);
            };
            let replacing = self.completed_len == INTERVALS;
            let (target, next_oldest) = if replacing {
                (self.oldest, ring_index::<INTERVALS>(self.oldest, 1))
            } else {
                (
                    ring_index::<INTERVALS>(self.oldest, self.completed_len),
                    self.oldest,
                )
            };
            if let Some((_, [slot, ..])) = self.completed.split_at_mut_checked(target) {
                *slot = self.active;
            }
            self.active.reset();
            self.active_samples = C::ZERO;
            self.oldest = next_oldest;
            if !replacing {
                self.completed_len += 1;
            }
            Ok(Rotation {
                samples,
                replaced_oldest: replacing,
            })
        }

        /// Merges the `intervals` most recent completed intervals in chronological order.
        #[allow(clippy::question_mark)]
        pub c0nst fn merged_recent(&self, intervals: usize) -> Result<P, Error>
        where
            P: [c0nst] MergeableOnline,
        {
            if intervals == 0 {
                return Err(Error::InvalidConfiguration);
            }
            if intervals > self.completed_len {
                return Err(Error::CapacityExceeded);
            }
            let mut merged = self.active;
            merged.reset();
            let mut age = intervals;
            while age > 0 {
                age -= 1;
                if let Some(interval) = self.completed_newest(age) {
                    if let Err(error) = merged.merge(interval) {
                        return Err(error);
                    }
                }
            }
            Ok(merged)
        }

        /// Merges the `intervals` most recent completed intervals followed by the active interval.
        ///
        /// `intervals` may be zero when the active interval is non-empty; returns
        /// [`Error::EmptyInput`] when both `intervals == 0` and `active_samples == 0`.
        #[allow(clippy::question_mark)]
        pub c0nst fn merged_recent_with_active(&self, intervals: usize) -> Result<P, Error>
        where
            P: [c0nst] MergeableOnline,
            C: [c0nst] CounterWord,
        {
            if intervals > self.completed_len {
                return Err(Error::CapacityExceeded);
            }
            let active_non_empty = self.active_samples.into_nonzero().is_some();
            if intervals == 0 && !active_non_empty {
                return Err(Error::EmptyInput);
            }
            let mut merged = self.active;
            merged.reset();
            let mut age = intervals;
            while age > 0 {
                age -= 1;
                if let Some(interval) = self.completed_newest(age) {
                    if let Err(error) = merged.merge(interval) {
                        return Err(error);
                    }
                }
            }
            if active_non_empty {
                if let Err(error) = merged.merge(&self.active) {
                    return Err(error);
                }
            }
            Ok(merged)
        }

        /// Clears the active interval and all retained intervals while preserving configuration.
        pub c0nst fn reset(&mut self)
        where
            P: [c0nst] MergeableOnline,
        {
            self.active.reset();
            let mut rest: &mut [P] = &mut self.completed;
            while let [profile, tail @ ..] = rest {
                profile.reset();
                rest = tail;
            }
            self.oldest = 0;
            self.completed_len = 0;
            self.active_samples = C::ZERO;
        }

        /// Clears only the active partial interval and returns its discarded sample count.
        pub c0nst fn reset_active(&mut self) -> C
        where
            P: [c0nst] MergeableOnline,
        {
            let discarded = self.active_samples;
            self.active.reset();
            self.active_samples = C::ZERO;
            discarded
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::{IntervalHistory, interval_capacity_is_valid};
    use crate::histogram::HistogramBounds;
    use crate::online::{EmptyOnlineProfile, OnlineBuilder};
    use crate::policy::{Checked, CounterWord};
    use crate::profiles::{
        CoreMergeProfile, FullMergeProfile, FullMergeProfileConfig, core_merge_empty,
        core_merge_profile,
    };
    use crate::{Error, Quality};

    const BINS: usize = 5;
    const LOWER: i16 = -10;
    const UPPER: i16 = 10;
    const THRESHOLD: i16 = 3;

    type Profile = FullMergeProfile<BINS, Checked, i16>;

    #[derive(Debug, Eq, PartialEq)]
    struct Oracle {
        samples: u32,
        minimum: Option<i16>,
        maximum: Option<i16>,
        sum: i64,
        sum_of_squares: u64,
        difference_sum: u64,
        first: Option<i16>,
        last: Option<i16>,
        counts: [u32; BINS],
        below: u32,
        above: u32,
        crossings: u32,
        rising: u32,
        falling: u32,
        first_high: Option<bool>,
        last_high: Option<bool>,
        prefix_run: u32,
        current_run: u32,
        longest_run: u32,
    }

    fn full_profile() -> Profile {
        let bounds = HistogramBounds::new(LOWER, UPPER).expect("valid bounds");
        FullMergeProfileConfig::new(bounds, THRESHOLD)
            .build::<BINS, Checked>()
            .expect("valid profile")
    }

    fn oracle(samples: &[i16]) -> Oracle {
        let mut result = Oracle {
            samples: samples.len() as u32,
            minimum: None,
            maximum: None,
            sum: 0,
            sum_of_squares: 0,
            difference_sum: 0,
            first: samples.first().copied(),
            last: samples.last().copied(),
            counts: [0; BINS],
            below: 0,
            above: 0,
            crossings: 0,
            rising: 0,
            falling: 0,
            first_high: samples.first().map(|&s| s >= THRESHOLD),
            last_high: samples.last().map(|&s| s >= THRESHOLD),
            prefix_run: 0,
            current_run: 0,
            longest_run: 0,
        };
        let mut previous = None;
        let mut prefix_open = true;
        for &sample in samples {
            result.minimum = Some(result.minimum.map_or(sample, |v| v.min(sample)));
            result.maximum = Some(result.maximum.map_or(sample, |v| v.max(sample)));
            let widened = i64::from(sample);
            result.sum += widened;
            result.sum_of_squares += (widened * widened) as u64;
            if sample < LOWER {
                result.below += 1;
            } else if sample > UPPER {
                result.above += 1;
            } else {
                let offset = widened - i64::from(LOWER);
                let width = i64::from(UPPER) - i64::from(LOWER) + 1;
                result.counts[(offset * BINS as i64 / width) as usize] += 1;
            }
            let high = sample >= THRESHOLD;
            if let Some(prev) = previous {
                result.difference_sum +=
                    (i32::from(sample) - i32::from(prev)).unsigned_abs() as u64;
                if (prev >= THRESHOLD) != high {
                    result.crossings += 1;
                    if high {
                        result.rising += 1;
                    } else {
                        result.falling += 1;
                    }
                }
            }
            if sample > THRESHOLD {
                result.current_run += 1;
                if prefix_open {
                    result.prefix_run += 1;
                }
                result.longest_run = result.longest_run.max(result.current_run);
            } else {
                prefix_open = false;
                result.current_run = 0;
            }
            previous = Some(sample);
        }
        result
    }

    fn assert_profile(actual: &Profile, samples: &[i16]) {
        let expected = oracle(samples);
        let snap = actual.snapshot();
        assert_eq!(
            snap.extrema
                .map(|v| (v.samples, v.minimum, v.maximum, v.quality)),
            expected.minimum.map(|min| (
                expected.samples,
                min,
                expected.maximum.expect("max"),
                Quality::Complete
            ))
        );
        assert_eq!(
            snap.moments
                .map(|v| (v.samples.get(), v.sum, v.sum_of_squares)),
            expected
                .minimum
                .map(|_| (expected.samples, expected.sum, expected.sum_of_squares))
        );
        assert_eq!(
            snap.difference.map(|v| (
                v.samples,
                v.differences,
                v.absolute_sum,
                v.first_sample,
                v.last_sample
            )),
            expected.minimum.map(|_| (
                expected.samples,
                expected.samples - 1,
                expected.difference_sum,
                expected.first.expect("first"),
                expected.last.expect("last")
            ))
        );
        assert_eq!(snap.histogram.samples, expected.samples);
        assert_eq!(snap.histogram.counts, &expected.counts);
        assert_eq!(
            (snap.histogram.below, snap.histogram.above),
            (expected.below, expected.above)
        );
        assert_eq!(
            snap.crossings.map(|v| (
                v.samples,
                v.crossings,
                v.rising,
                v.falling,
                v.first_high,
                v.current_high
            )),
            expected.minimum.map(|_| (
                expected.samples,
                expected.crossings,
                expected.rising,
                expected.falling,
                expected.first_high.expect("first"),
                expected.last_high.expect("last")
            ))
        );
        assert_eq!(
            snap.runs
                .map(|v| (v.samples, v.prefix_run, v.current_run, v.longest_run)),
            expected.minimum.map(|_| (
                expected.samples,
                expected.prefix_run,
                expected.current_run,
                expected.longest_run
            ))
        );
    }

    #[test]
    fn capacity_bounds_and_const_template_construction_hold() {
        assert!(!interval_capacity_is_valid::<0>());
        assert!(!interval_capacity_is_valid::<{ usize::MAX }>());
        assert!(interval_capacity_is_valid::<1>());

        const TEMPLATE: EmptyOnlineProfile<CoreMergeProfile<Checked, i16>> = core_merge_empty();
        const HISTORY: Result<IntervalHistory<CoreMergeProfile<Checked, i16>, 4, u32>, Error> =
            IntervalHistory::from_empty(TEMPLATE);
        const ZERO_CAP: Result<IntervalHistory<CoreMergeProfile<Checked, i16>, 0, u32>, Error> =
            IntervalHistory::from_empty(TEMPLATE);
        assert_eq!(ZERO_CAP, Err(Error::InvalidConfiguration));
        assert_eq!(
            IntervalHistory::<_, 0, u32>::from_empty(core_merge_empty::<Checked, i16>()),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            IntervalHistory::<_, 4, u32>::from_empty(core_merge_empty::<Checked, i16>()),
            HISTORY
        );
        assert_eq!(
            IntervalHistory::<Profile, 0, u32>::new(full_profile()),
            Err(Error::InvalidConfiguration)
        );

        let mut dirty: CoreMergeProfile<Checked, i16> = core_merge_profile();
        dirty.update(42).expect("ok");
        let from_dirty = IntervalHistory::<_, 4, u32>::new(dirty).expect("clears state");
        assert_eq!(HISTORY.expect("valid"), from_dirty);

        let req = from_dirty.requirements();
        assert_eq!(req.retained_intervals, 4);
        assert_eq!(
            req.profile_bytes,
            core::mem::size_of::<CoreMergeProfile<Checked, i16>>()
        );
        assert_eq!(req.history_bytes, core::mem::size_of_val(&from_dirty));
        assert_eq!(
            req.snapshot_bytes,
            core::mem::size_of_val(&from_dirty.snapshot())
        );
        assert_eq!(
            (req.maximum_completed_merges, req.maximum_merges_with_active),
            (4, 5)
        );
    }

    #[test]
    fn rotation_ring_replacement_queries_and_resets_match_deque_oracle() {
        let mut single = IntervalHistory::<Profile, 1, u32>::new(full_profile()).expect("valid");
        single.update(4).expect("ok");
        assert_eq!(single.rotate().expect("rot1").samples.get(), 1);
        single.update(5).expect("ok");
        let replaced = single.rotate().expect("rot2");
        assert!(replaced.replaced_oldest);
        assert_eq!(replaced.samples.get(), 1);

        let mut history = IntervalHistory::<Profile, 4, u32>::new(full_profile()).expect("valid");
        assert_eq!(history.rotate(), Err(Error::EmptyInput));
        assert_eq!(history.merged_recent(0), Err(Error::InvalidConfiguration));
        assert_eq!(history.merged_recent(1), Err(Error::CapacityExceeded));
        assert_eq!(history.merged_recent_with_active(0), Err(Error::EmptyInput));
        assert_eq!(
            history.merged_recent_with_active(1),
            Err(Error::CapacityExceeded)
        );

        let mut completed: VecDeque<std::vec::Vec<i16>> = VecDeque::new();
        let mut active = std::vec::Vec::new();
        for step in 0..80_i32 {
            let sample = (((step * 37 + 11) % 29) - 14) as i16;
            history.update(sample).expect("headroom");
            active.push(sample);
            assert_profile(history.active(), &active);

            if step == 0 {
                assert_profile(
                    &history.merged_recent_with_active(0).expect("active only"),
                    &active,
                );
            }

            if step % 5 == 0 || step % 7 == 3 {
                let expected_samples = active.len() as u32;
                let replacing = completed.len() == 4;
                let rotation = history.rotate().expect("non-empty");
                assert_eq!(rotation.samples.get(), expected_samples);
                assert_eq!(rotation.replaced_oldest, replacing);
                if replacing {
                    completed.pop_front();
                }
                completed.push_back(core::mem::take(&mut active));

                for horizon in 1..=completed.len() {
                    let expected: std::vec::Vec<i16> = completed
                        .iter()
                        .skip(completed.len() - horizon)
                        .flatten()
                        .copied()
                        .collect();
                    assert_profile(
                        &history.merged_recent(horizon).expect("retained"),
                        &expected,
                    );
                }
            }

            let retained: std::vec::Vec<i16> = completed.iter().flatten().copied().collect();
            let expected_with_active = [retained.as_slice(), active.as_slice()].concat();
            if !expected_with_active.is_empty() {
                assert_profile(
                    &history
                        .merged_recent_with_active(completed.len())
                        .expect("non-empty"),
                    &expected_with_active,
                );
            }
        }

        let snap = history.snapshot();
        assert_eq!(snap.status(), history.status());
        assert_eq!(snap.active(), history.active());
        assert!(snap.completed_newest(0).is_some());
        assert!(snap.completed_newest(4).is_none());

        history.update(9).expect("ok");
        history.update(10).expect("ok");
        let before_completed = history.merged_recent(4).expect("4 retained");
        assert_eq!(history.reset_active(), active.len() as u32 + 2);
        assert_eq!(history.status().active_samples, 0);
        assert_eq!(
            history.merged_recent(4).expect("preserved"),
            before_completed
        );

        history.reset();
        assert_eq!(history.status().active_samples, 0);
        assert_eq!(history.status().completed_intervals, 0);
        history.update(THRESHOLD).expect("config retained");
        assert_eq!(
            history
                .active()
                .snapshot()
                .crossings
                .expect("defined")
                .threshold,
            THRESHOLD
        );
    }

    fn checked_overflows_are_transactional<C: CounterWord>() {
        // Active sample counter `C` can overflow independently of `P`'s slot counters.
        let profile = OnlineBuilder::<i16>::new()
            .extrema::<Checked, u32>()
            .build();
        let mut narrow_active = IntervalHistory::<_, 2, u8>::new(profile).expect("valid");
        for _ in 0..u8::MAX {
            narrow_active.update(1).expect("fits u8");
        }
        let before = narrow_active;
        assert_eq!(narrow_active.update(1), Err(Error::Overflow));
        assert_eq!(narrow_active, before);

        let narrow_slot = OnlineBuilder::<i16>::new().extrema::<Checked, u8>().build();
        let mut history = IntervalHistory::<_, 2, C>::new(narrow_slot).expect("valid");
        for _ in 0..200 {
            history.update(3).expect("fits u8");
        }
        if C::MAX.to_u64() > u8::MAX as u64 {
            for _ in 200..u8::MAX {
                history.update(3).expect("fits u8");
            }
            let snapshot_before = history;
            assert_eq!(history.update(3), Err(Error::Overflow));
            assert_eq!(history, snapshot_before);
        }
        history.rotate().expect("first interval");
        for _ in 0..100 {
            history.update(4).expect("second interval");
        }
        assert_eq!(history.merged_recent_with_active(1), Err(Error::Overflow));
        history.rotate().expect("second interval");
        assert_eq!(history.merged_recent(2), Err(Error::Overflow));
        assert_eq!(history.merged_recent_with_active(2), Err(Error::Overflow));

        let malformed = IntervalHistory::<_, 0, C> {
            active: narrow_slot,
            completed: [],
            oldest: 0,
            completed_len: 1,
            active_samples: C::ZERO,
        };
        assert!(malformed.completed_newest(0).is_none());
    }

    #[test]
    fn checked_overflows_hold_at_every_counter_word() {
        checked_overflows_are_transactional::<u8>();
        checked_overflows_are_transactional::<u16>();
        checked_overflows_are_transactional::<u32>();
        checked_overflows_are_transactional::<u64>();
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_interval_history_evaluates_in_const() {
        const SUMMARY: (u32, i64, u32) = {
            let mut history = match IntervalHistory::<CoreMergeProfile<Checked, i16>, 3, u32>::new(
                core_merge_profile(),
            ) {
                Ok(h) => h,
                Err(_) => panic!("valid"),
            };
            assert!(history.update(-4).is_ok());
            assert!(history.update(10).is_ok());
            let rot = match history.rotate() {
                Ok(r) => r.samples.get(),
                Err(_) => 0,
            };
            assert!(history.update(6).is_ok());
            let merged = match history.merged_recent_with_active(1) {
                Ok(m) => m,
                Err(_) => panic!("mergeable"),
            };
            let sum = match merged.snapshot().moments {
                Some(m) => m.sum,
                None => 0,
            };
            let discarded = history.reset_active();
            history.reset();
            assert!(history.status().completed_intervals == 0);
            (rot, sum, discarded)
        };
        assert_eq!(SUMMARY, (2, 12, 1));
    }
}
