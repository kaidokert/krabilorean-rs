//! Bounded recent-horizon ordinal first-difference balances.

use core::marker::PhantomData;
use core::num::NonZeroU32;

use super::Slot;
use crate::arithmetic::SignedRatio;
use crate::policy::{CounterWord, OverflowPolicy};
use crate::sample::SampleValue;
use crate::{Error, Quality};

/// Exact ordinal first-difference balance over one recent suffix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OrdinalHorizonSnapshot {
    /// Retained samples in this suffix.
    pub samples: usize,
    /// Adjacent sample pairs (`samples.saturating_sub(1)`).
    pub comparisons: u32,
    /// Strictly rising adjacent pairs.
    pub rising: u32,
    /// Strictly falling adjacent pairs.
    pub falling: u32,
    /// Equal adjacent pairs.
    pub ties: u32,
    /// Exact `(rising - falling) / comparisons`, or `None` with fewer than two samples.
    pub balance: Option<SignedRatio>,
}

/// Short- and long-horizon ordinal drift over recent stream suffixes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OrdinalDriftSnapshot<C> {
    /// Total accepted samples across the stream.
    pub samples_seen: C,
    /// Exact most-recent `SHORT`-sample ordinal balance.
    pub short: OrdinalHorizonSnapshot,
    /// Exact most-recent `LONG`-sample ordinal balance.
    pub long: OrdinalHorizonSnapshot,
    /// Marks `samples_seen` saturation (`short` and `long` remain exact).
    pub quality: Quality,
}

/// Recent-window ordinal drift with `O(1)` updates and `O(LONG)` snapshots; not mergeable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OrdinalDrift<const SHORT: usize, const LONG: usize, O, C, S> {
    ring: [S; LONG],
    retained: usize,
    next_write: usize,
    samples_seen: C,
    quality: Quality,
    policy: PhantomData<fn() -> O>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct OrdinalDriftDelta<C, S> {
    write_index: usize,
    sample: S,
    retained: usize,
    next_write: usize,
    samples_seen: C,
    quality: Quality,
}

const fn subslice<T>(slice: &[T], start: usize, end: usize) -> &[T] {
    let Some((prefix, _)) = slice.split_at_checked(end) else {
        return &[];
    };
    let Some((_, window)) = prefix.split_at_checked(start) else {
        return &[];
    };
    window
}

const fn write_slot<T: Copy>(slice: &mut [T], index: usize, value: T) {
    if let Some((_, [slot, ..])) = slice.split_at_mut_checked(index) {
        *slot = value;
    }
}

impl<const SHORT: usize, const LONG: usize, O, C: CounterWord, S: SampleValue>
    OrdinalDrift<SHORT, LONG, O, C, S>
{
    /// Creates an empty tracker (`2 <= SHORT <= LONG`; `LONG - 1 <= u32::MAX` checked at compile time).
    pub const fn new() -> Result<Self, Error> {
        const {
            assert!(
                (LONG as u64).saturating_sub(1) <= u32::MAX as u64,
                "LONG - 1 exceeds u32 comparison counters"
            );
        }
        if SHORT < 2 || SHORT > LONG {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            ring: [S::ZERO; LONG],
            retained: 0,
            next_write: 0,
            samples_seen: C::ZERO,
            quality: Quality::Complete,
            policy: PhantomData,
        })
    }

    /// Resets retained samples, `samples_seen`, and `quality`.
    pub const fn reset(&mut self) {
        self.ring = [S::ZERO; LONG];
        self.retained = 0;
        self.next_write = 0;
        self.samples_seen = C::ZERO;
        self.quality = Quality::Complete;
    }
}

c0nst::c0nst! {
    impl<const SHORT: usize, const LONG: usize, O, C: CounterWord, S: SampleValue>
        OrdinalDrift<SHORT, LONG, O, C, S>
    {
        c0nst fn horizon(&self, requested: usize) -> OrdinalHorizonSnapshot
        where
            S: [c0nst] SampleValue,
        {
            let samples = if requested < self.retained {
                requested
            } else {
                self.retained
            };
            let empty_slice: &[S] = &[];
            let (older, newer) = if samples <= self.next_write {
                (subslice(&self.ring, self.next_write - samples, self.next_write), empty_slice)
            } else {
                let wrap = samples - self.next_write;
                (
                    subslice(&self.ring, LONG.saturating_sub(wrap), LONG),
                    subslice(&self.ring, 0, self.next_write),
                )
            };
            let mut rising = 0_u32;
            let mut falling = 0_u32;
            let mut ties = 0_u32;
            let mut previous: Option<S> = None;
            let runs = [older, newer];
            let mut run_index = 0_usize;
            while run_index < 2 {
                let mut rest = runs[run_index];
                while let [current, tail @ ..] = rest {
                    if let Some(left) = previous {
                        if current.above(left) {
                            rising += 1;
                        } else if left.above(*current) {
                            falling += 1;
                        } else {
                            ties += 1;
                        }
                    }
                    previous = Some(*current);
                    rest = tail;
                }
                run_index += 1;
            }
            let comparisons = rising + falling + ties;
            let balance = match NonZeroU32::new(comparisons) {
                Some(denominator) => Some(SignedRatio {
                    numerator: rising as i64 - falling as i64,
                    denominator,
                }),
                None => None,
            };
            OrdinalHorizonSnapshot {
                samples,
                comparisons,
                rising,
                falling,
                ties,
                balance,
            }
        }
    }

    impl<const SHORT: usize, const LONG: usize, O: OverflowPolicy, C: CounterWord, S: SampleValue>
        OrdinalDrift<SHORT, LONG, O, C, S>
    {
        /// Accepts one sample transactionally in constant work.
        #[allow(clippy::question_mark)]
        pub c0nst fn update(&mut self, sample: S) -> Result<(), Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] SampleValue,
        {
            let delta = match self.prepare_word(sample) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            self.commit_word(delta);
            Ok(())
        }

        /// Returns exact short- and long-suffix ordinal balances.
        pub c0nst fn snapshot(&self) -> OrdinalDriftSnapshot<C>
        where
            S: [c0nst] SampleValue,
        {
            OrdinalDriftSnapshot {
                samples_seen: self.samples_seen,
                short: self.horizon(SHORT),
                long: self.horizon(LONG),
                quality: self.quality,
            }
        }

        #[allow(clippy::question_mark)]
        c0nst fn prepare_word(&self, sample: S) -> Result<OrdinalDriftDelta<C, S>, Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
        {
            if SHORT < 2 || SHORT > LONG || self.next_write >= LONG {
                return Err(Error::InvalidConfiguration);
            }
            let samples_seen = match C::add::<O>(self.samples_seen, C::ONE) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let retained = if self.retained < LONG {
                self.retained + 1
            } else {
                LONG
            };
            let next_write = if self.next_write + 1 == LONG {
                0
            } else {
                self.next_write + 1
            };
            Ok(OrdinalDriftDelta {
                write_index: self.next_write,
                sample,
                retained,
                next_write,
                samples_seen: samples_seen.value,
                quality: self
                    .quality
                    .combine(Quality::from_flags(false, samples_seen.saturated)),
            })
        }

        const fn commit_word(&mut self, delta: OrdinalDriftDelta<C, S>) {
            write_slot(&mut self.ring, delta.write_index, delta.sample);
            self.retained = delta.retained;
            self.next_write = delta.next_write;
            self.samples_seen = delta.samples_seen;
            self.quality = delta.quality;
        }
    }

    c0nst impl<
        const SHORT: usize,
        const LONG: usize,
        O: [c0nst] OverflowPolicy,
        C: [c0nst] CounterWord,
        S: [c0nst] SampleValue,
    > Slot<S> for OrdinalDrift<SHORT, LONG, O, C, S>
    {
        type Delta = OrdinalDriftDelta<C, S>;
        type Snapshot<'a>
            = OrdinalDriftSnapshot<C>
        where
            Self: 'a;

        fn prepare(&self, sample: S) -> Result<Self::Delta, Error> {
            self.prepare_word(sample)
        }

        fn commit(&mut self, delta: Self::Delta) {
            self.commit_word(delta);
        }

        fn snapshot(&self) -> Self::Snapshot<'_> {
            OrdinalDrift::snapshot(self)
        }

        fn reset(&mut self) {
            OrdinalDrift::reset(self);
        }
    }
}

#[cfg(test)]
mod tests {
    use core::mem::size_of;
    use std::collections::VecDeque;

    use const_fixed::FixedI16;
    use const_fixed::types::extra::U8;

    use super::{OrdinalDrift, OrdinalDriftSnapshot, Slot, subslice, write_slot};
    use crate::float::Finite;
    use crate::policy::{Checked, CounterWord, OverflowPolicy, Saturating};
    use crate::{Error, Quality};

    fn ordinal_counts(values: &[i16]) -> (u32, u32, u32) {
        let mut rising = 0_u32;
        let mut falling = 0_u32;
        let mut ties = 0_u32;
        for pair in values.windows(2) {
            if pair[1] > pair[0] {
                rising += 1;
            } else if pair[1] < pair[0] {
                falling += 1;
            } else {
                ties += 1;
            }
        }
        (rising, falling, ties)
    }

    #[test]
    fn recent_windows_match_deque_oracle_across_wraps() {
        let mut drift = OrdinalDrift::<4, 7, Checked, u32, i16>::new().expect("valid horizons");
        assert_eq!(drift.snapshot().short.balance, None);
        drift.update(3).expect("singleton");
        assert_eq!(drift.snapshot().short.balance, None);
        drift.reset();
        assert_eq!(drift.snapshot().samples_seen, 0);

        let mut deque = VecDeque::new();
        for sample in [3_i16, 3, 5, 1, 2, 9, 8, 8, -4, 11, 10, 12, 12, -10, -10, 0] {
            drift.update(sample).expect("ordinal update");
            if deque.len() == 7 {
                deque.pop_front();
            }
            deque.push_back(sample);
            let snapshot = drift.snapshot();
            let retained = deque.make_contiguous();
            let short_slice = &retained[retained.len().saturating_sub(4)..];
            let (sr, sf, st) = ordinal_counts(short_slice);
            let (lr, lf, lt) = ordinal_counts(retained);
            assert_eq!(
                (
                    snapshot.short.rising,
                    snapshot.short.falling,
                    snapshot.short.ties
                ),
                (sr, sf, st)
            );
            assert_eq!(
                (
                    snapshot.long.rising,
                    snapshot.long.falling,
                    snapshot.long.ties
                ),
                (lr, lf, lt)
            );
            assert_eq!(
                snapshot.short.comparisons,
                short_slice.len().saturating_sub(1) as u32
            );
            assert_eq!(
                snapshot.long.comparisons,
                retained.len().saturating_sub(1) as u32
            );
        }
    }

    #[test]
    fn order_preserving_streams_match_across_integer_fixed_and_float_words() {
        let ints = [-10_i16, 0, 0, 25, -3, 100, 100, 50];
        let mut int_drift = OrdinalDrift::<3, 6, Checked, u32, i16>::new().expect("int");
        let mut fixed_drift =
            OrdinalDrift::<3, 6, Checked, u32, FixedI16<U8>>::new().expect("fixed");
        let mut float_drift =
            OrdinalDrift::<3, 6, Checked, u32, Finite<f32>>::new().expect("float");
        for &x in &ints {
            int_drift.update(x).expect("int");
            fixed_drift.update(FixedI16::from_bits(x)).expect("fixed");
            float_drift
                .update(Finite::new(f32::from(x) * 0.125).expect("finite"))
                .expect("float");
        }
        assert_eq!(int_drift.snapshot(), fixed_drift.snapshot());
        assert_eq!(int_drift.snapshot(), float_drift.snapshot());
    }

    #[test]
    fn counter_overflow_is_transactional_and_saturation_preserves_balances() {
        fn signal(step: usize) -> i16 {
            [3, 1, 4, 1, 5, 9, 2, 6][step % 8]
        }
        let mut checked = OrdinalDrift::<3, 8, Checked, u8, i16>::new().expect("drift");
        for step in 0..255 {
            checked.update(signal(step)).expect("below max");
        }
        let before = checked;
        assert_eq!(checked.update(7), Err(Error::Overflow));
        assert_eq!(checked, before);

        fn drive<O: OverflowPolicy, C: CounterWord>() -> OrdinalDriftSnapshot<C> {
            let mut drift = OrdinalDrift::<3, 8, O, C, i16>::new().expect("drift");
            for step in 0..300 {
                drift.update(signal(step)).expect("update");
            }
            drift.snapshot()
        }
        let narrow = drive::<Saturating, u8>();
        let wide = drive::<Checked, u64>();
        assert_eq!(narrow.samples_seen, u8::MAX);
        assert_eq!(narrow.quality, Quality::Saturated);
        assert_eq!(wide.samples_seen, 300);
        assert_eq!(wide.quality, Quality::Complete);
        assert_eq!((narrow.short, narrow.long), (wide.short, wide.long));

        let mut past_u32 = OrdinalDrift::<2, 4, Checked, u64, i16>::new().expect("drift");
        past_u32.samples_seen = u64::from(u32::MAX);
        past_u32.update(1).expect("u64 increments past u32::MAX");
        assert_eq!(past_u32.snapshot().samples_seen, u64::from(u32::MAX) + 1);

        let bytes = [
            size_of::<OrdinalDrift<4, 16, Checked, u8, i16>>(),
            size_of::<OrdinalDrift<4, 16, Checked, u16, i16>>(),
            size_of::<OrdinalDrift<4, 16, Checked, u32, i16>>(),
            size_of::<OrdinalDrift<4, 16, Checked, u64, i16>>(),
        ];
        assert!(bytes[0] <= bytes[1] && bytes[1] <= bytes[2] && bytes[2] < bytes[3]);
    }

    #[test]
    fn configuration_slot_and_defensive_helpers_handle_boundaries() {
        assert_eq!(
            OrdinalDrift::<0, 4, Checked, u32, i16>::new(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            OrdinalDrift::<1, 4, Checked, u32, i16>::new(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            OrdinalDrift::<5, 4, Checked, u32, i16>::new(),
            Err(Error::InvalidConfiguration)
        );

        let mut slot = OrdinalDrift::<2, 3, Checked, u32, i16>::new().expect("valid");
        let d1 = Slot::prepare(&slot, 4).expect("prepare");
        Slot::commit(&mut slot, d1);
        let d2 = Slot::prepare(&slot, 7).expect("prepare");
        Slot::commit(&mut slot, d2);
        assert_eq!(Slot::snapshot(&slot).short.rising, 1);
        Slot::reset(&mut slot);
        assert_eq!(Slot::snapshot(&slot).samples_seen, 0);

        let mut corrupted = slot;
        corrupted.next_write = 3;
        assert_eq!(
            Slot::prepare(&corrupted, 1),
            Err(Error::InvalidConfiguration)
        );

        assert_eq!(subslice(&[1_i32, 2, 3], 2, 1), &[] as &[i32]);
        assert_eq!(subslice(&[1_i32, 2, 3], 0, 5), &[] as &[i32]);
        let mut buf = [1, 2];
        write_slot(&mut buf, 5, 9);
        assert_eq!(buf, [1, 2]);
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_ordinal_drift_evaluates_at_compile_time() {
        const SNAP: OrdinalDriftSnapshot<u16> = {
            let mut drift = match OrdinalDrift::<2, 4, Checked, u16, i16>::new() {
                Ok(drift) => drift,
                Err(_) => panic!("valid"),
            };
            assert!(drift.update(1).is_ok());
            assert!(drift.update(5).is_ok());
            assert!(drift.update(2).is_ok());
            assert!(drift.update(2).is_ok());
            assert!(drift.update(8).is_ok());
            drift.snapshot()
        };
        assert_eq!(SNAP.samples_seen, 5);
        assert_eq!(
            (SNAP.short.rising, SNAP.short.falling, SNAP.short.ties),
            (1, 0, 0)
        );
        assert_eq!(
            (SNAP.long.rising, SNAP.long.falling, SNAP.long.ties),
            (1, 1, 1)
        );
    }
}
