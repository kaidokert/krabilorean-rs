//! Type-selected exact distributions evaluated over rolling horizons.

use core::marker::PhantomData;

use crate::histogram::{
    HistogramBounds, HistogramClass, HistogramMode, LinearBounds, PrecomputedBounds,
    admit_linear_bounds, bins_are_valid,
};
use crate::online::categorical::{KeySlot, locate_slot, shift_insert};
use crate::online::{
    ExactCategoricalSnapshot, HistogramSnapshot, PowerOfTwoHistogramSnapshot,
    power_of_two_buckets_are_valid,
};
use crate::policy::CounterWord;
use crate::sample::{HistogramWord, SampleValue};
use crate::view::SampleRun;
use crate::{Error, Quality};

/// Type-selected rolling distribution identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RollingDistributionKind {
    /// No distribution state or evaluation work.
    Disabled,
    /// Fixed inclusive equal-width linear bins.
    Linear,
    /// Complete-domain logarithmic buckets over the word's power-of-two partition.
    PowerOfTwo,
    /// Exact sorted categorical counts with reject-new full behavior.
    ExactCategorical,
}

/// Returns whether a rolling engine of `capacity` samples fits counts in a `counter_bits`-wide
/// counter (`0` means no counter).
pub const fn rolling_counter_holds(counter_bits: u32, capacity: usize) -> bool {
    counter_bits == 0 || counter_bits >= 64 || (capacity as u64) < (1_u64 << counter_bits)
}

c0nst::c0nst! {
    /// Sealed type-selected rolling distribution policy over `S` samples.
    pub c0nst trait Distribution<S>: [c0nst] crate::sealed::RollingDistribution<S> {
        /// Borrowed distribution snapshot returned inside [`HorizonResult`](super::HorizonResult).
        type Snapshot<'a>
        where
            Self: 'a;

        #[doc(hidden)]
        #[allow(private_interfaces)]
        fn snapshot<'a>(
            &self,
            state: &'a Self::State,
            internal: crate::sealed::Internal,
        ) -> Self::Snapshot<'a>;
    }
}

/// Disabled rolling distribution with zero-sized state and output.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NoDistribution;

c0nst::c0nst! {
    c0nst impl<S> crate::sealed::RollingDistribution<S> for NoDistribution {
        const COUNTER_BITS: u32 = 0;
        const KIND: RollingDistributionKind = RollingDistributionKind::Disabled;
        const HAS_DISTRIBUTION: bool = false;
        const BUCKET_SLOTS: usize = 0;
        type State = ();
        const EMPTY_STATE: Self::State = ();

        fn evaluate(
            &self,
            _samples: &SampleRun<'_, S>,
            _state: &mut Self::State,
            _: crate::sealed::Internal,
        ) -> Result<(), Error> {
            Ok(())
        }
    }

    c0nst impl<S> Distribution<S> for NoDistribution {
        type Snapshot<'a> = ();

        #[allow(private_interfaces)]
        fn snapshot<'a>(
            &self,
            _state: &'a Self::State,
            _: crate::sealed::Internal,
        ) -> Self::Snapshot<'a> {
        }
    }
}

/// Exact fixed-range linear distribution policy for rolling horizons over `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingLinearHistogram<const BINS: usize, C, S, B = HistogramBounds<S>> {
    bounds: B,
    counter: PhantomData<fn() -> (C, S)>,
}

impl<const BINS: usize, C: CounterWord, S: HistogramWord, B: LinearBounds<S>>
    RollingLinearHistogram<BINS, C, S, B>
{
    /// Creates a linear distribution policy; fails to compile if `B` is mismatched with `BINS`,
    /// or returns [`Error::InvalidConfiguration`] when `BINS` is invalid.
    pub const fn new(bounds: B) -> Result<Self, Error> {
        admit_linear_bounds::<BINS, S, B>();
        if !bins_are_valid::<BINS>() {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            bounds,
            counter: PhantomData,
        })
    }
}

impl<const BINS: usize, C, S: HistogramWord> RollingLinearHistogram<BINS, C, S> {
    /// Returns the inclusive histogram bounds.
    pub const fn bounds(&self) -> HistogramBounds<S> {
        self.bounds
    }
}

impl<const BINS: usize, C, S: HistogramWord>
    RollingLinearHistogram<BINS, C, S, PrecomputedBounds<BINS, S>>
{
    /// Returns the inclusive histogram bounds.
    pub const fn bounds(&self) -> HistogramBounds<S> {
        self.bounds.bounds()
    }
}

c0nst::c0nst! {
    impl<const BINS: usize, C, S: HistogramWord, B: LinearBounds<S> + crate::sealed::ConstBounds>
        RollingLinearHistogram<BINS, C, S, B>
    {
        /// Returns the inclusive histogram bounds encoded in `B`.
        pub c0nst fn bounds(&self) -> HistogramBounds<S>
        where
            S: [c0nst] HistogramWord,
            B: [c0nst] LinearBounds<S>,
        {
            self.bounds.bounds()
        }
    }
}

mod state {
    use crate::histogram::HistogramMode;
    use crate::policy::CounterWord;

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct RollingLinearState<const BINS: usize, C: CounterWord> {
        pub(super) counts: [C; BINS],
        pub(super) below: C,
        pub(super) above: C,
        pub(super) samples: C,
        pub(super) mode: Option<HistogramMode<C>>,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct RollingPowerOfTwoState<const N: usize, C> {
        pub(super) counts: [C; N],
        pub(super) samples: C,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct RollingCategoricalState<const CATEGORIES: usize, C, S> {
        pub(super) keys: [S; CATEGORIES],
        pub(super) counts: [C; CATEGORIES],
        pub(super) occupied: usize,
        pub(super) samples: C,
    }
}

use state::{RollingCategoricalState, RollingLinearState, RollingPowerOfTwoState};

c0nst::c0nst! {
    c0nst impl<
        const BINS: usize,
        C: [c0nst] CounterWord,
        S: [c0nst] HistogramWord,
        B: [c0nst] LinearBounds<S>,
    > crate::sealed::RollingDistribution<S> for RollingLinearHistogram<BINS, C, S, B>
    {
        const COUNTER_BITS: u32 = C::BITS;
        const KIND: RollingDistributionKind = RollingDistributionKind::Linear;
        const HAS_DISTRIBUTION: bool = true;
        const BUCKET_SLOTS: usize = BINS + 2;
        type State = RollingLinearState<BINS, C>;
        const EMPTY_STATE: Self::State = RollingLinearState {
            counts: [C::ZERO; BINS],
            below: C::ZERO,
            above: C::ZERO,
            samples: C::ZERO,
            mode: None,
        };

        fn linear_bounds(&self) -> Option<HistogramBounds<S>> {
            Some(self.bounds.bounds())
        }

        fn evaluate(
            &self,
            samples: &SampleRun<'_, S>,
            state: &mut Self::State,
            _: crate::sealed::Internal,
        ) -> Result<(), Error> {
            let len = samples.len();
            let total = match C::from_u64(len as u64) {
                Some(total) => total,
                None => return Err(Error::CapacityExceeded),
            };
            let mut prospective = Self::EMPTY_STATE;
            prospective.samples = total;
            // `len <= C::MAX`, so every bucket count stays within `C` and `saturating_add` is exact.
            let mut cursor = samples.cursor();
            while let Some(sample) = cursor.next() {
                match crate::sealed::LinearBounds::classify::<BINS>(&self.bounds, sample) {
                    HistogramClass::Below => {
                        prospective.below = prospective.below.saturating_add(C::ONE);
                    }
                    HistogramClass::Above => {
                        prospective.above = prospective.above.saturating_add(C::ONE);
                    }
                    HistogramClass::Bin(bin) => {
                        let slot = bin.slot_mut(&mut prospective.counts);
                        let next = slot.saturating_add(C::ONE);
                        *slot = next;
                        let bin_u32 = bin.get() as u32;
                        let replaces = match prospective.mode {
                            None => true,
                            Some(best) => {
                                let best_count = C::nonzero_get(best.count).to_u64();
                                let next_count = next.to_u64();
                                next_count > best_count
                                    || (next_count == best_count && bin_u32 < best.bin)
                            }
                        };
                        if replaces {
                            if let Some(count) = next.into_nonzero() {
                                prospective.mode = Some(HistogramMode {
                                    bin: bin_u32,
                                    count,
                                });
                            }
                        }
                    }
                }
            }
            *state = prospective;
            Ok(())
        }
    }

    c0nst impl<
        const BINS: usize,
        C: [c0nst] CounterWord,
        S: [c0nst] HistogramWord,
        B: [c0nst] LinearBounds<S>,
    > Distribution<S> for RollingLinearHistogram<BINS, C, S, B>
    {
        type Snapshot<'a>
            = HistogramSnapshot<'a, BINS, C, S>
        where
            Self: 'a;

        #[allow(private_interfaces)]
        fn snapshot<'a>(
            &self,
            state: &'a Self::State,
            _: crate::sealed::Internal,
        ) -> Self::Snapshot<'a> {
            HistogramSnapshot {
                bounds: LinearBounds::bounds(&self.bounds),
                counts: &state.counts,
                below: state.below,
                above: state.above,
                samples: state.samples,
                mode: state.mode,
                quality: Quality::Complete,
            }
        }
    }
}

/// Complete-domain `N`-bucket base-2 logarithmic distribution policy for rolling horizons over `S`
/// samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingPowerOfTwoHistogram<const N: usize, C, S> {
    word: PhantomData<fn() -> (C, S)>,
}

impl<const N: usize, C: CounterWord, S: HistogramWord> Default
    for RollingPowerOfTwoHistogram<N, C, S>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize, C: CounterWord, S: HistogramWord> RollingPowerOfTwoHistogram<N, C, S> {
    /// Creates a power-of-two distribution policy (`1 <= N <= S::POWER_OF_TWO_CELLS`, checked at compile time).
    pub const fn new() -> Self {
        const {
            assert!(
                power_of_two_buckets_are_valid::<N, S>(),
                "RollingPowerOfTwoHistogram needs 1 <= N <= S::POWER_OF_TWO_CELLS"
            )
        };
        Self { word: PhantomData }
    }
}

c0nst::c0nst! {
    c0nst impl<const N: usize, C: [c0nst] CounterWord, S: [c0nst] HistogramWord>
        crate::sealed::RollingDistribution<S> for RollingPowerOfTwoHistogram<N, C, S>
    {
        const COUNTER_BITS: u32 = C::BITS;
        const KIND: RollingDistributionKind = RollingDistributionKind::PowerOfTwo;
        const HAS_DISTRIBUTION: bool = true;
        const BUCKET_SLOTS: usize = N;
        type State = RollingPowerOfTwoState<N, C>;
        const EMPTY_STATE: Self::State = RollingPowerOfTwoState {
            counts: [C::ZERO; N],
            samples: C::ZERO,
        };

        fn evaluate(
            &self,
            samples: &SampleRun<'_, S>,
            state: &mut Self::State,
            _: crate::sealed::Internal,
        ) -> Result<(), Error> {
            let len = samples.len();
            let total = match C::from_u64(len as u64) {
                Some(total) => total,
                None => return Err(Error::CapacityExceeded),
            };
            let mut prospective = Self::EMPTY_STATE;
            prospective.samples = total;
            let mut cursor = samples.cursor();
            while let Some(sample) = cursor.next() {
                // `new()` enforces `1 <= N <= S::POWER_OF_TWO_CELLS`, so `bucket < N`.
                let bucket = (sample.power_of_two_cell() * N) / S::POWER_OF_TWO_CELLS;
                if let Some((_, [slot, ..])) = prospective.counts.split_at_mut_checked(bucket) {
                    *slot = slot.saturating_add(C::ONE);
                }
            }
            *state = prospective;
            Ok(())
        }
    }

    c0nst impl<const N: usize, C: [c0nst] CounterWord, S: [c0nst] HistogramWord> Distribution<S>
        for RollingPowerOfTwoHistogram<N, C, S>
    {
        type Snapshot<'a>
            = PowerOfTwoHistogramSnapshot<'a, N, C, S>
        where
            Self: 'a;

        #[allow(private_interfaces)]
        fn snapshot<'a>(
            &self,
            state: &'a Self::State,
            _: crate::sealed::Internal,
        ) -> Self::Snapshot<'a> {
            PowerOfTwoHistogramSnapshot::from_parts(&state.counts, state.samples, Quality::Complete)
        }
    }
}

/// Exact sorted reject-new categorical distribution policy for rolling horizons over `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingExactCategorical<const CATEGORIES: usize, C, S> {
    word: PhantomData<fn() -> (C, S)>,
}

impl<const CATEGORIES: usize, C: CounterWord, S: SampleValue> Default
    for RollingExactCategorical<CATEGORIES, C, S>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const CATEGORIES: usize, C: CounterWord, S: SampleValue>
    RollingExactCategorical<CATEGORIES, C, S>
{
    /// Creates a categorical distribution policy (`CATEGORIES >= 1`, checked at compile time).
    pub const fn new() -> Self {
        const {
            assert!(
                CATEGORIES > 0,
                "RollingExactCategorical needs CATEGORIES >= 1"
            )
        };
        Self { word: PhantomData }
    }
}

c0nst::c0nst! {
    c0nst impl<const CATEGORIES: usize, C: [c0nst] CounterWord, S: [c0nst] SampleValue>
        crate::sealed::RollingDistribution<S> for RollingExactCategorical<CATEGORIES, C, S>
    {
        const COUNTER_BITS: u32 = C::BITS;
        const KIND: RollingDistributionKind = RollingDistributionKind::ExactCategorical;
        const HAS_DISTRIBUTION: bool = true;
        const BUCKET_SLOTS: usize = CATEGORIES;
        type State = RollingCategoricalState<CATEGORIES, C, S>;
        const EMPTY_STATE: Self::State = RollingCategoricalState {
            keys: [S::ZERO; CATEGORIES],
            counts: [C::ZERO; CATEGORIES],
            occupied: 0,
            samples: C::ZERO,
        };

        fn evaluate(
            &self,
            samples: &SampleRun<'_, S>,
            state: &mut Self::State,
            _: crate::sealed::Internal,
        ) -> Result<(), Error> {
            let len = samples.len();
            let total = match C::from_u64(len as u64) {
                Some(total) => total,
                None => return Err(Error::CapacityExceeded),
            };
            let mut prospective = Self::EMPTY_STATE;
            prospective.samples = total;
            let mut cursor = samples.cursor();
            while let Some(sample) = cursor.next() {
                // `prospective.occupied <= CATEGORIES`, so both active prefixes always split.
                let mut slot = KeySlot::Insert {
                    index: prospective.occupied,
                };
                if let (Some((active_keys, _)), Some((active_counts, _))) = (
                    prospective.keys.split_at_checked(prospective.occupied),
                    prospective.counts.split_at_checked(prospective.occupied),
                ) {
                    slot = locate_slot(active_keys, active_counts, sample);
                }
                match slot {
                    KeySlot::Existing { index, count } => {
                        if let Some((_, [entry, ..])) =
                            prospective.counts.split_at_mut_checked(index)
                        {
                            *entry = count.saturating_add(C::ONE);
                        }
                    }
                    KeySlot::Insert { index } => {
                        if prospective.occupied == CATEGORIES {
                            return Err(Error::CapacityExceeded);
                        }
                        let new_occupied = prospective.occupied + 1;
                        if let Some((active_keys, _)) =
                            prospective.keys.split_at_mut_checked(new_occupied)
                        {
                            if let Some((_, tail)) = active_keys.split_at_mut_checked(index) {
                                shift_insert(tail, sample);
                            }
                        }
                        if let Some((active_counts, _)) =
                            prospective.counts.split_at_mut_checked(new_occupied)
                        {
                            if let Some((_, tail)) = active_counts.split_at_mut_checked(index) {
                                shift_insert(tail, C::ONE);
                            }
                        }
                        prospective.occupied = new_occupied;
                    }
                }
            }
            *state = prospective;
            Ok(())
        }
    }

    c0nst impl<const CATEGORIES: usize, C: [c0nst] CounterWord, S: [c0nst] SampleValue>
        Distribution<S> for RollingExactCategorical<CATEGORIES, C, S>
    {
        type Snapshot<'a>
            = ExactCategoricalSnapshot<'a, C, S>
        where
            Self: 'a;

        #[allow(private_interfaces)]
        fn snapshot<'a>(
            &self,
            state: &'a Self::State,
            _: crate::sealed::Internal,
        ) -> Self::Snapshot<'a> {
            ExactCategoricalSnapshot::from_parts(
                &state.keys,
                &state.counts,
                state.occupied,
                state.samples,
                Quality::Complete,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use const_fixed::FixedI16;
    use const_fixed::types::extra::U8;

    use super::{
        Distribution, NoDistribution, RollingDistributionKind, RollingExactCategorical,
        RollingLinearHistogram, RollingPowerOfTwoHistogram, rolling_counter_holds,
    };
    use crate::distribution::{BucketView, CountBounds, ExactDistributionQueries, Quantile};
    use crate::histogram::const_bounds_tests::samples;
    use crate::histogram::{
        ConstBounds, ConstFixedBounds, HistogramBounds, LinearBounds, PrecomputedBounds,
    };
    use crate::online::PowerOfTwoHistogram;
    use crate::policy::Checked;
    use crate::sample::HistogramWord;
    use crate::sealed::{Internal, RollingDistribution};
    use crate::view::SampleRun;
    use crate::{Error, Quality};

    fn runtime<S: HistogramWord>(lower: S, upper: S) -> HistogramBounds<S> {
        HistogramBounds::new(lower, upper).expect("ordered")
    }

    fn check_linear_bounds<const BINS: usize, S: HistogramWord, B: LinearBounds<S>>(
        runtime_bounds: HistogramBounds<S>,
        bounds: B,
    ) {
        let reference = RollingLinearHistogram::<BINS, u8, S>::new(runtime_bounds).expect("valid");
        let policy = RollingLinearHistogram::<BINS, u8, S, B>::new(bounds).expect("valid");
        let mut expected = RollingLinearHistogram::<BINS, u8, S>::EMPTY_STATE;
        let mut actual = RollingLinearHistogram::<BINS, u8, S, B>::EMPTY_STATE;
        let all = samples::<BINS, S>(runtime_bounds);
        for horizon in all.chunks(200) {
            assert_eq!(
                policy.evaluate(
                    &SampleRun::from_slice(horizon),
                    &mut actual,
                    Internal::new()
                ),
                reference.evaluate(
                    &SampleRun::from_slice(horizon),
                    &mut expected,
                    Internal::new()
                )
            );
            assert_eq!(actual, expected);
            let snap = policy.snapshot(&actual, Internal::new());
            assert_eq!(snap, reference.snapshot(&expected, Internal::new()));
            assert_eq!(snap.bucket_slots(), BINS + 2);
            assert_eq!(snap.samples(), horizon.len() as u8);
            assert_eq!(snap.quality(), Quality::Complete);
            assert_eq!(snap.bin_bounds(BINS), None);
            let expected_mode = snap
                .counts
                .iter()
                .enumerate()
                .filter(|&(_, &c)| c > 0)
                .fold(
                    None,
                    |best: Option<(usize, u8)>, (bin, &count)| match best {
                        Some((_, best_count)) if best_count >= count => best,
                        _ => Some((bin, count)),
                    },
                );
            assert_eq!(
                snap.mode.map(|m| (m.bin as usize, m.count.get())),
                expected_mode
            );
            assert!(snap.occupancy().is_ok());
            assert!(snap.mode().is_ok());
            let mut sum = 0_u16;
            for i in 0..snap.bucket_slots() {
                if let Some(bucket) = snap.bucket(i) {
                    sum += u16::from(bucket.count);
                }
            }
            assert_eq!(sum, horizon.len() as u16);
        }
        let long = all.get(..300).expect("enough samples");
        let before = actual;
        assert_eq!(
            policy.evaluate(&SampleRun::from_slice(long), &mut actual, Internal::new()),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(actual, before);
    }

    #[test]
    fn every_bounds_type_matches_runtime_bounds_and_exposes_accessors() {
        let supply = runtime::<i16>(0, 15_999);
        let pre_supply = PrecomputedBounds::<32, i16>::new(supply).expect("valid");
        check_linear_bounds::<32, i16, _>(supply, pre_supply);
        check_linear_bounds::<32, i16, _>(supply, ConstBounds::<0, 15_999>);

        let power = runtime::<i16>(-256, 255);
        check_linear_bounds::<32, i16, _>(power, PrecomputedBounds::<32, i16>::new(power).unwrap());
        check_linear_bounds::<32, i16, _>(power, ConstBounds::<-256, 255>);

        let narrow = runtime::<i32>(-1_000_000, 1_000_000);
        check_linear_bounds::<8, i32, _>(narrow, PrecomputedBounds::<8, i32>::new(narrow).unwrap());
        check_linear_bounds::<8, i32, _>(narrow, ConstBounds::<-1_000_000, 1_000_000>);

        let full = runtime(i32::MIN, i32::MAX);
        check_linear_bounds::<32, i32, _>(full, PrecomputedBounds::<32, i32>::new(full).unwrap());
        check_linear_bounds::<32, i32, _>(
            full,
            ConstBounds::<{ i32::MIN as i64 }, { i32::MAX as i64 }>,
        );

        let amps = runtime(
            FixedI16::<U8>::from_bits(-4096),
            FixedI16::<U8>::from_bits(4095),
        );
        check_linear_bounds::<8, FixedI16<U8>, _>(
            amps,
            PrecomputedBounds::<8, FixedI16<U8>>::new(amps).unwrap(),
        );
        check_linear_bounds::<8, FixedI16<U8>, _>(
            amps,
            ConstFixedBounds::<FixedI16<U8>, -4096, 4095>::NEW,
        );

        let rt = RollingLinearHistogram::<32, u8, i16>::new(supply).unwrap();
        let pre = RollingLinearHistogram::<32, u8, i16, _>::new(pre_supply).unwrap();
        let cst = RollingLinearHistogram::<32, u8, i16, _>::new(ConstBounds::<0, 15_999>).unwrap();
        assert_eq!(rt.bounds(), supply);
        assert_eq!(pre.bounds(), supply);
        assert_eq!(cst.bounds(), supply);
        assert!(
            rt.snapshot(
                &RollingLinearHistogram::<32, u8, i16>::EMPTY_STATE,
                Internal::new()
            )
            .bin_bounds(0)
            .is_some()
        );
    }

    #[test]
    fn power_of_two_and_categorical_match_independent_oracles_and_exact_queries() {
        let horizon = [i16::MIN, -100, -1, 0, 1, 7, 100, i16::MAX, 0, -1];
        let mut sorted = horizon;
        sorted.sort_unstable();
        let median = Quantile::new(1, 2).unwrap();
        let expected_rank = (horizon.len() - 1) / 2;
        let expected_median = sorted[expected_rank];
        let expected_le_zero = horizon.iter().filter(|&&x| x <= 0).count() as u8;
        let expected_ge_zero = horizon.iter().filter(|&&x| x >= 0).count() as u8;

        // Power-of-two: N = 1 and N = S::POWER_OF_TWO_CELLS match online::PowerOfTwoHistogram.
        let p1 = RollingPowerOfTwoHistogram::<1, u8, i16>::new();
        assert_eq!(p1, RollingPowerOfTwoHistogram::default());
        let mut s1 = RollingPowerOfTwoHistogram::<1, u8, i16>::EMPTY_STATE;
        p1.evaluate(
            &SampleRun::from_slice(&horizon[..]),
            &mut s1,
            Internal::new(),
        )
        .unwrap();
        let mut o1 = PowerOfTwoHistogram::<1, Checked, u8, i16>::new();
        for &x in &horizon {
            o1.update(x).unwrap();
        }
        assert_eq!(p1.snapshot(&s1, Internal::new()), o1.snapshot());

        let p32 = RollingPowerOfTwoHistogram::<32, u8, i16>::new();
        let mut s32 = RollingPowerOfTwoHistogram::<32, u8, i16>::EMPTY_STATE;
        p32.evaluate(
            &SampleRun::from_slice(&horizon[..]),
            &mut s32,
            Internal::new(),
        )
        .unwrap();
        let mut o32 = PowerOfTwoHistogram::<32, Checked, u8, i16>::new();
        for &x in &horizon {
            o32.update(x).unwrap();
        }
        let psnap = p32.snapshot(&s32, Internal::new());
        assert_eq!(psnap, o32.snapshot());
        assert_eq!(psnap.occupancy().unwrap().slots, 32);
        assert_eq!(psnap.mode().unwrap().unwrap().count.get(), 2);
        let pq = psnap.quantile_bounds(median).unwrap().unwrap();
        assert_eq!(pq.rank, expected_rank as u8);
        assert_eq!((pq.values.lower(), pq.values.upper()), (0, 0));
        assert!(pq.values.lower() <= expected_median && expected_median <= pq.values.upper());
        let ptail = psnap.tail_bounds(0).unwrap();
        assert_eq!(
            ptail.at_or_below,
            CountBounds {
                minimum: expected_le_zero,
                maximum: expected_le_zero,
            }
        );
        assert_eq!(
            ptail.at_or_above,
            CountBounds {
                minimum: expected_ge_zero,
                maximum: expected_ge_zero,
            }
        );

        // Categorical: matches BTreeMap oracle and supports CATEGORIES = 1 + ExactDistributionQueries.
        let cat = RollingExactCategorical::<8, u8, i16>::new();
        assert_eq!(cat, RollingExactCategorical::default());
        let mut cstate = RollingExactCategorical::<8, u8, i16>::EMPTY_STATE;
        cat.evaluate(
            &SampleRun::from_slice(&horizon[..]),
            &mut cstate,
            Internal::new(),
        )
        .unwrap();
        let mut map = BTreeMap::<i16, u8>::new();
        for &x in &horizon {
            *map.entry(x).or_insert(0) += 1;
        }
        let csnap = cat.snapshot(&cstate, Internal::new());
        assert_eq!(csnap.occupancy().occupied, map.len());
        assert_eq!(csnap.occupancy().slots, 8);
        assert_eq!(csnap.samples(), horizon.len() as u8);
        assert_eq!(csnap.quality(), Quality::Complete);
        for (idx, (&value, &count)) in map.iter().enumerate() {
            let entry = csnap.category(idx).unwrap();
            assert_eq!((entry.value, entry.count.get()), (value, count));
        }
        assert_eq!(csnap.category(map.len()), None);
        let cq = csnap.quantile_bounds(median).unwrap().unwrap();
        assert_eq!(cq.rank, expected_rank as u8);
        assert_eq!(
            (cq.values.lower(), cq.values.upper()),
            (expected_median, expected_median)
        );
        let ctail = csnap.tail_bounds(0).unwrap();
        assert_eq!(
            ctail.at_or_below,
            CountBounds {
                minimum: expected_le_zero,
                maximum: expected_le_zero,
            }
        );
        assert_eq!(
            ctail.at_or_above,
            CountBounds {
                minimum: expected_ge_zero,
                maximum: expected_ge_zero,
            }
        );
        assert_eq!(csnap.mode().unwrap().unwrap().count.get(), 2);

        // CATEGORIES = 1 accepts repeated identical keys and rejects a second distinct key.
        let cat1 = RollingExactCategorical::<1, u8, i16>::new();
        let mut c1 = RollingExactCategorical::<1, u8, i16>::EMPTY_STATE;
        cat1.evaluate(
            &SampleRun::from_slice(&[42_i16, 42, 42][..]),
            &mut c1,
            Internal::new(),
        )
        .unwrap();
        assert_eq!(
            cat1.snapshot(&c1, Internal::new())
                .category(0)
                .unwrap()
                .count
                .get(),
            3
        );
        let before = c1;
        assert_eq!(
            cat1.evaluate(
                &SampleRun::from_slice(&[42_i16, 43][..]),
                &mut c1,
                Internal::new()
            ),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(c1, before);

        // Linear snapshot ExactDistributionQueries (exact quantile bounds + tail bounds) and cached mode tie-breaking.
        let lin = RollingLinearHistogram::<4, u8, i16>::new(runtime(-10, 10)).unwrap();
        let mut lstate = RollingLinearHistogram::<4, u8, i16>::EMPTY_STATE;
        lin.evaluate(
            &SampleRun::from_slice(&horizon[..]),
            &mut lstate,
            Internal::new(),
        )
        .unwrap();
        let lsnap = lin.snapshot(&lstate, Internal::new());
        let lq = lsnap.quantile_bounds(median).unwrap().unwrap();
        assert_eq!(lq.rank, expected_rank as u8);
        assert_eq!((lq.values.lower(), lq.values.upper()), (-4, 0));
        assert!(lq.values.lower() <= expected_median && expected_median <= lq.values.upper());
        let ltail = lsnap.tail_bounds(0).unwrap();
        assert_eq!(
            ltail.at_or_below,
            CountBounds {
                minimum: expected_le_zero,
                maximum: expected_le_zero,
            }
        );
        // Bin 1 (`-4..=0`, count 4) straddles 0 while bin 2 (1), bin 3 (1), and above (2) are > 0.
        assert_eq!(
            ltail.at_or_above,
            CountBounds {
                minimum: 4,
                maximum: 8,
            }
        );
        assert!(ltail.at_or_above.minimum <= expected_ge_zero);
        assert!(expected_ge_zero <= ltail.at_or_above.maximum);

        // Cached linear mode: tie favors lowest bin index; higher count overtakes; out-of-range-only yields None.
        // Bins for `-10..=10` (4 bins): bin 0 (-10..=-5), bin 1 (-4..=0), bin 2 (1..=5), bin 3 (6..=10).
        lin.evaluate(
            &SampleRun::from_slice(&[2_i16, 2, -1, -1, 8, 8][..]),
            &mut lstate,
            Internal::new(),
        )
        .unwrap();
        let tied = lin.snapshot(&lstate, Internal::new()).mode.unwrap();
        assert_eq!((tied.bin, tied.count.get()), (1, 2));
        lin.evaluate(
            &SampleRun::from_slice(&[2_i16, 2, -1, -1, 8, 8, 8][..]),
            &mut lstate,
            Internal::new(),
        )
        .unwrap();
        let winner = lin.snapshot(&lstate, Internal::new()).mode.unwrap();
        assert_eq!((winner.bin, winner.count.get()), (3, 3));
        lin.evaluate(
            &SampleRun::from_slice(&[-50_i16, 50][..]),
            &mut lstate,
            Internal::new(),
        )
        .unwrap();
        assert_eq!(lin.snapshot(&lstate, Internal::new()).mode, None);
    }

    #[test]
    fn validators_and_counter_bounds_are_explicit() {
        assert!(rolling_counter_holds(0, 256));
        assert!(rolling_counter_holds(8, 255));
        assert!(!rolling_counter_holds(8, 256));
        assert!(rolling_counter_holds(16, 256));
        assert!(rolling_counter_holds(64, usize::MAX));

        assert_eq!(
            RollingLinearHistogram::<0, u32, i16>::new(runtime(-1, 1)),
            Err(Error::InvalidConfiguration)
        );
        assert!(!super::power_of_two_buckets_are_valid::<0, i16>());
        assert!(!super::power_of_two_buckets_are_valid::<33, i16>());

        let pow = RollingPowerOfTwoHistogram::<8, u8, i16>::new();
        let mut pow_state = RollingPowerOfTwoHistogram::<8, u8, i16>::EMPTY_STATE;
        assert_eq!(
            pow.evaluate(
                &SampleRun::from_slice(&[0_i16; 256][..]),
                &mut pow_state,
                Internal::new()
            ),
            Err(Error::CapacityExceeded)
        );

        let cat = RollingExactCategorical::<3, u8, i16>::new();
        let mut cat_state = RollingExactCategorical::<3, u8, i16>::EMPTY_STATE;
        assert_eq!(
            cat.evaluate(
                &SampleRun::from_slice(&[0_i16; 256][..]),
                &mut cat_state,
                Internal::new()
            ),
            Err(Error::CapacityExceeded)
        );

        // Partial categorical table covers occupied, empty-in-capacity, and out-of-capacity slots.
        cat.evaluate(
            &SampleRun::from_slice(&[5_i16, -2, 5][..]),
            &mut cat_state,
            Internal::new(),
        )
        .unwrap();
        let snap = cat.snapshot(&cat_state, Internal::new());
        assert_eq!(snap.occupancy().slots, 3);
        assert_eq!(snap.bucket_slots(), 2);
        assert_eq!(snap.samples(), 3);
        assert_eq!(snap.quality(), Quality::Complete);
        assert_eq!(snap.category(0).unwrap().value, -2);
        assert_eq!(snap.category(0).unwrap().count.get(), 1);
        assert_eq!(snap.category(1).unwrap().value, 5);
        assert_eq!(snap.category(1).unwrap().count.get(), 2);
        assert_eq!(snap.category(2), None);
        assert_eq!(snap.category(3), None);
        assert_eq!(snap.bucket(0).unwrap().count, 1);
        assert_eq!(snap.bucket(1).unwrap().count, 2);
        assert_eq!(snap.bucket(2), None);

        // Capacity overflow leaves prior state untouched.
        let before = cat_state;
        assert_eq!(
            cat.evaluate(
                &SampleRun::from_slice(&[1_i16, 2, 3, 4][..]),
                &mut cat_state,
                Internal::new()
            ),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(cat_state, before);

        assert_eq!(
            <NoDistribution as RollingDistribution<i16>>::KIND,
            RollingDistributionKind::Disabled
        );
        let mut none_state = ();
        NoDistribution
            .evaluate(
                &SampleRun::<i16>::from_slice(&[]),
                &mut none_state,
                Internal::new(),
            )
            .unwrap();
        <NoDistribution as Distribution<i16>>::snapshot(
            &NoDistribution,
            &none_state,
            Internal::new(),
        );
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn rolling_distributions_evaluate_in_const() {
        const SUMMARY: (u8, u8, u8) = {
            let bounds = match HistogramBounds::from_i16(-10, 10) {
                Ok(b) => b,
                Err(_) => panic!("valid"),
            };
            let lin = match RollingLinearHistogram::<4, u8, i16>::new(bounds) {
                Ok(h) => h,
                Err(_) => panic!("valid"),
            };
            let mut lin_state = RollingLinearHistogram::<4, u8, i16>::EMPTY_STATE;
            assert!(
                lin.evaluate(
                    &SampleRun::from_slice(&[-20_i16, 0, 20]),
                    &mut lin_state,
                    Internal::new()
                )
                .is_ok()
            );

            let pow = RollingPowerOfTwoHistogram::<8, u8, i16>::new();
            let mut pow_state = RollingPowerOfTwoHistogram::<8, u8, i16>::EMPTY_STATE;
            assert!(
                pow.evaluate(
                    &SampleRun::from_slice(&[-20_i16, 0, 20]),
                    &mut pow_state,
                    Internal::new()
                )
                .is_ok()
            );

            let cat = RollingExactCategorical::<4, u8, i16>::new();
            let mut cat_state = RollingExactCategorical::<4, u8, i16>::EMPTY_STATE;
            assert!(
                cat.evaluate(
                    &SampleRun::from_slice(&[5_i16, -2, 5]),
                    &mut cat_state,
                    Internal::new()
                )
                .is_ok()
            );

            (
                lin.snapshot(&lin_state, Internal::new()).samples,
                pow.snapshot(&pow_state, Internal::new()).samples,
                cat.snapshot(&cat_state, Internal::new()).samples,
            )
        };
        assert_eq!(SUMMARY, (3, 3, 3));
    }
}
