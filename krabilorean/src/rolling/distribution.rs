//! Type-selected exact distributions evaluated over rolling horizons.

use core::marker::PhantomData;

use crate::histogram::{
    HistogramBounds, HistogramClass, LinearBounds, PrecomputedBounds, admit_linear_bounds,
    bins_are_valid, lowest_mode,
};
use crate::online::categorical::{KeySlot, locate_slot, shift_insert};
use crate::online::{
    ExactCategoricalSnapshot, HistogramSnapshot, PowerOfTwoHistogramSnapshot,
    power_of_two_buckets_are_valid,
};
use crate::policy::CounterWord;
use crate::sample::{HistogramWord, SampleValue};
use crate::view::SampleView;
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
    pub c0nst trait Distribution<S>: [c0nst] crate::sealed::RollingDistribution + Copy {
        /// Borrowed distribution snapshot returned inside [`HorizonResult`](super::HorizonResult).
        type Snapshot<'a>
        where
            Self: 'a;

        #[doc(hidden)]
        const COUNTER_BITS: u32;
        #[doc(hidden)]
        const KIND: RollingDistributionKind;
        #[doc(hidden)]
        const HAS_DISTRIBUTION: bool;
        #[doc(hidden)]
        const BUCKET_SLOTS: usize;
        #[doc(hidden)]
        type State: Copy + Eq + core::fmt::Debug;
        #[doc(hidden)]
        const EMPTY_STATE: Self::State;

        #[doc(hidden)]
        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            state: &mut Self::State,
        ) -> Result<(), Error>;

        #[doc(hidden)]
        fn snapshot<'a>(&self, state: &'a Self::State) -> Self::Snapshot<'a>;
    }
}

/// Disabled rolling distribution with zero-sized state and output.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NoDistribution;

c0nst::c0nst! {
    c0nst impl crate::sealed::RollingDistribution for NoDistribution {}

    c0nst impl<S> Distribution<S> for NoDistribution {
        type Snapshot<'a> = ();

        const COUNTER_BITS: u32 = 0;
        const KIND: RollingDistributionKind = RollingDistributionKind::Disabled;
        const HAS_DISTRIBUTION: bool = false;
        const BUCKET_SLOTS: usize = 0;
        type State = ();
        const EMPTY_STATE: Self::State = ();

        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            _samples: &V,
            _state: &mut Self::State,
        ) -> Result<(), Error> {
            Ok(())
        }

        fn snapshot<'a>(&self, _state: &'a Self::State) -> Self::Snapshot<'a> {}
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

/// Owned exact linear counts for one rolling horizon.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingLinearState<const BINS: usize, C> {
    counts: [C; BINS],
    below: C,
    above: C,
    samples: C,
}

c0nst::c0nst! {
    c0nst impl<const BINS: usize, C, S, B> crate::sealed::RollingDistribution
        for RollingLinearHistogram<BINS, C, S, B>
    {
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
        };

        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            state: &mut Self::State,
        ) -> Result<(), Error> {
            let len = samples.len();
            let total = match C::from_u64(len as u64) {
                Some(total) => total,
                None => return Err(Error::CapacityExceeded),
            };
            let mut prospective = Self::EMPTY_STATE;
            prospective.samples = total;
            // `len <= C::MAX`, so every bucket count stays within `C` and `saturating_add` is exact.
            let mut index = 0_usize;
            while index < len {
                let Some(sample) = samples.sample(index) else {
                    return Err(Error::ViewContractViolation);
                };
                match crate::sealed::LinearBounds::classify::<BINS>(&self.bounds, sample) {
                    HistogramClass::Below => {
                        prospective.below = prospective.below.saturating_add(C::ONE);
                    }
                    HistogramClass::Above => {
                        prospective.above = prospective.above.saturating_add(C::ONE);
                    }
                    HistogramClass::Bin(bin) => {
                        if let Some((_, [slot, ..])) = prospective.counts.split_at_mut_checked(bin)
                        {
                            *slot = slot.saturating_add(C::ONE);
                        }
                    }
                }
                index += 1;
            }
            *state = prospective;
            Ok(())
        }

        fn snapshot<'a>(&self, state: &'a Self::State) -> Self::Snapshot<'a> {
            HistogramSnapshot {
                bounds: LinearBounds::bounds(&self.bounds),
                counts: &state.counts,
                below: state.below,
                above: state.above,
                samples: state.samples,
                mode: lowest_mode(&state.counts),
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

impl<const N: usize, C: CounterWord, S: HistogramWord> RollingPowerOfTwoHistogram<N, C, S> {
    /// Creates a power-of-two distribution policy, or returns [`Error::InvalidConfiguration`] when
    /// `N == 0` or `N > S::POWER_OF_TWO_CELLS`.
    pub const fn new() -> Result<Self, Error> {
        if !power_of_two_buckets_are_valid::<N, S>() {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self { word: PhantomData })
    }
}

/// Owned exact power-of-two counts for one rolling horizon.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingPowerOfTwoState<const N: usize, C> {
    counts: [C; N],
    samples: C,
}

c0nst::c0nst! {
    c0nst impl<const N: usize, C, S> crate::sealed::RollingDistribution
        for RollingPowerOfTwoHistogram<N, C, S>
    {
    }

    c0nst impl<const N: usize, C: [c0nst] CounterWord, S: [c0nst] HistogramWord> Distribution<S>
        for RollingPowerOfTwoHistogram<N, C, S>
    {
        type Snapshot<'a>
            = PowerOfTwoHistogramSnapshot<'a, N, C, S>
        where
            Self: 'a;

        const COUNTER_BITS: u32 = C::BITS;
        const KIND: RollingDistributionKind = RollingDistributionKind::PowerOfTwo;
        const HAS_DISTRIBUTION: bool = true;
        const BUCKET_SLOTS: usize = N;
        type State = RollingPowerOfTwoState<N, C>;
        const EMPTY_STATE: Self::State = RollingPowerOfTwoState {
            counts: [C::ZERO; N],
            samples: C::ZERO,
        };

        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            state: &mut Self::State,
        ) -> Result<(), Error> {
            let len = samples.len();
            let total = match C::from_u64(len as u64) {
                Some(total) => total,
                None => return Err(Error::CapacityExceeded),
            };
            let mut prospective = Self::EMPTY_STATE;
            prospective.samples = total;
            let mut index = 0_usize;
            while index < len {
                let Some(sample) = samples.sample(index) else {
                    return Err(Error::ViewContractViolation);
                };
                // `new()` enforces `1 <= N <= S::POWER_OF_TWO_CELLS`, so `bucket < N`.
                let bucket = (sample.power_of_two_cell() * N) / S::POWER_OF_TWO_CELLS;
                if let Some((_, [slot, ..])) = prospective.counts.split_at_mut_checked(bucket) {
                    *slot = slot.saturating_add(C::ONE);
                }
                index += 1;
            }
            *state = prospective;
            Ok(())
        }

        fn snapshot<'a>(&self, state: &'a Self::State) -> Self::Snapshot<'a> {
            PowerOfTwoHistogramSnapshot::from_parts(&state.counts, state.samples, Quality::Complete)
        }
    }
}

/// Exact sorted reject-new categorical distribution policy for rolling horizons over `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingExactCategorical<const CATEGORIES: usize, C, S> {
    word: PhantomData<fn() -> (C, S)>,
}

impl<const CATEGORIES: usize, C: CounterWord, S: SampleValue>
    RollingExactCategorical<CATEGORIES, C, S>
{
    /// Creates a categorical distribution policy, or returns [`Error::InvalidConfiguration`] when
    /// `CATEGORIES == 0`.
    pub const fn new() -> Result<Self, Error> {
        if CATEGORIES == 0 {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self { word: PhantomData })
    }
}

/// Owned exact categorical counts for one rolling horizon.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingCategoricalState<const CATEGORIES: usize, C, S> {
    keys: [S; CATEGORIES],
    counts: [C; CATEGORIES],
    occupied: usize,
    samples: C,
}

c0nst::c0nst! {
    c0nst impl<const CATEGORIES: usize, C, S> crate::sealed::RollingDistribution
        for RollingExactCategorical<CATEGORIES, C, S>
    {
    }

    c0nst impl<const CATEGORIES: usize, C: [c0nst] CounterWord, S: [c0nst] SampleValue>
        Distribution<S> for RollingExactCategorical<CATEGORIES, C, S>
    {
        type Snapshot<'a>
            = ExactCategoricalSnapshot<'a, C, S>
        where
            Self: 'a;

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

        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            state: &mut Self::State,
        ) -> Result<(), Error> {
            let len = samples.len();
            let total = match C::from_u64(len as u64) {
                Some(total) => total,
                None => return Err(Error::CapacityExceeded),
            };
            let mut prospective = Self::EMPTY_STATE;
            prospective.samples = total;
            let mut sample_index = 0_usize;
            while sample_index < len {
                let Some(sample) = samples.sample(sample_index) else {
                    return Err(Error::ViewContractViolation);
                };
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
                sample_index += 1;
            }
            *state = prospective;
            Ok(())
        }

        fn snapshot<'a>(&self, state: &'a Self::State) -> Self::Snapshot<'a> {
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
    use crate::distribution::{BucketView, ExactDistributionQueries, Quantile};
    use crate::histogram::const_bounds_tests::samples;
    use crate::histogram::{
        ConstBounds, ConstFixedBounds, HistogramBounds, LinearBounds, PrecomputedBounds,
    };
    use crate::online::PowerOfTwoHistogram;
    use crate::policy::Checked;
    use crate::sample::HistogramWord;
    use crate::view::SampleView;
    use crate::{Error, Quality};

    struct BrokenView(usize);

    impl SampleView<i16> for BrokenView {
        fn len(&self) -> usize {
            self.0
        }

        fn sample(&self, _index: usize) -> Option<i16> {
            None
        }
    }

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
                policy.evaluate(horizon, &mut actual),
                reference.evaluate(horizon, &mut expected)
            );
            assert_eq!(actual, expected);
            let snap = policy.snapshot(&actual);
            assert_eq!(snap, reference.snapshot(&expected));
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
            policy.evaluate(long, &mut actual),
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
            rt.snapshot(&RollingLinearHistogram::<32, u8, i16>::EMPTY_STATE)
                .bin_bounds(0)
                .is_some()
        );
    }

    #[test]
    fn power_of_two_and_categorical_match_independent_oracles_and_exact_queries() {
        let horizon = [i16::MIN, -100, -1, 0, 1, 7, 100, i16::MAX, 0, -1];
        let median = Quantile::new(1, 2).unwrap();

        // Power-of-two: N = 1 and N = S::POWER_OF_TWO_CELLS match online::PowerOfTwoHistogram.
        let p1 = RollingPowerOfTwoHistogram::<1, u8, i16>::new().unwrap();
        let mut s1 = RollingPowerOfTwoHistogram::<1, u8, i16>::EMPTY_STATE;
        p1.evaluate(&horizon[..], &mut s1).unwrap();
        let mut o1 = PowerOfTwoHistogram::<1, Checked, u8, i16>::new().unwrap();
        for &x in &horizon {
            o1.update(x).unwrap();
        }
        assert_eq!(p1.snapshot(&s1), o1.snapshot());

        let p32 = RollingPowerOfTwoHistogram::<32, u8, i16>::new().unwrap();
        let mut s32 = RollingPowerOfTwoHistogram::<32, u8, i16>::EMPTY_STATE;
        p32.evaluate(&horizon[..], &mut s32).unwrap();
        let mut o32 = PowerOfTwoHistogram::<32, Checked, u8, i16>::new().unwrap();
        for &x in &horizon {
            o32.update(x).unwrap();
        }
        let psnap = p32.snapshot(&s32);
        assert_eq!(psnap, o32.snapshot());
        assert_eq!(psnap.occupancy().unwrap().slots, 32);
        assert!(psnap.mode().unwrap().is_some());
        assert!(psnap.quantile_bounds(median).unwrap().is_some());
        assert_eq!(psnap.tail_bounds(0).unwrap().at_or_below.minimum, 6);

        // Categorical: matches BTreeMap oracle and supports CATEGORIES = 1 + ExactDistributionQueries.
        let cat = RollingExactCategorical::<8, u8, i16>::new().unwrap();
        let mut cstate = RollingExactCategorical::<8, u8, i16>::EMPTY_STATE;
        cat.evaluate(&horizon[..], &mut cstate).unwrap();
        let mut map = BTreeMap::<i16, u8>::new();
        for &x in &horizon {
            *map.entry(x).or_insert(0) += 1;
        }
        let csnap = cat.snapshot(&cstate);
        assert_eq!(csnap.occupancy().occupied, map.len());
        assert_eq!(csnap.occupancy().slots, 8);
        assert_eq!(csnap.samples(), horizon.len() as u8);
        assert_eq!(csnap.quality(), Quality::Complete);
        for (idx, (&value, &count)) in map.iter().enumerate() {
            let entry = csnap.category(idx).unwrap();
            assert_eq!((entry.value, entry.count.get()), (value, count));
        }
        assert_eq!(csnap.category(map.len()), None);
        assert_eq!(
            csnap
                .quantile_bounds(median)
                .unwrap()
                .unwrap()
                .values
                .lower(),
            0
        );
        assert_eq!(csnap.tail_bounds(0).unwrap().at_or_below.minimum, 6);
        assert_eq!(csnap.mode().unwrap().unwrap().count.get(), 2);

        // CATEGORIES = 1 accepts repeated identical keys and rejects a second distinct key.
        let cat1 = RollingExactCategorical::<1, u8, i16>::new().unwrap();
        let mut c1 = RollingExactCategorical::<1, u8, i16>::EMPTY_STATE;
        cat1.evaluate(&[42_i16, 42, 42][..], &mut c1).unwrap();
        assert_eq!(cat1.snapshot(&c1).category(0).unwrap().count.get(), 3);
        let before = c1;
        assert_eq!(
            cat1.evaluate(&[42_i16, 43][..], &mut c1),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(c1, before);

        // Linear snapshot ExactDistributionQueries (quantile + tail).
        let lin = RollingLinearHistogram::<4, u8, i16>::new(runtime(-10, 10)).unwrap();
        let mut lstate = RollingLinearHistogram::<4, u8, i16>::EMPTY_STATE;
        lin.evaluate(&horizon[..], &mut lstate).unwrap();
        let lsnap = lin.snapshot(&lstate);
        assert!(lsnap.quantile_bounds(median).unwrap().is_some());
        assert!(lsnap.tail_bounds(0).unwrap().at_or_above.maximum >= 5);
    }

    #[test]
    fn validators_counter_bounds_and_broken_views_are_explicit() {
        assert!(rolling_counter_holds(0, 256));
        assert!(rolling_counter_holds(8, 255));
        assert!(!rolling_counter_holds(8, 256));
        assert!(rolling_counter_holds(16, 256));
        assert!(rolling_counter_holds(64, usize::MAX));

        assert_eq!(
            RollingLinearHistogram::<0, u32, i16>::new(runtime(-1, 1)),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            RollingPowerOfTwoHistogram::<0, u32, i16>::new(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            RollingPowerOfTwoHistogram::<33, u32, i16>::new(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            RollingExactCategorical::<0, u32, i16>::new(),
            Err(Error::InvalidConfiguration)
        );

        let broken = BrokenView(2);
        let lin = RollingLinearHistogram::<4, u8, i16>::new(runtime(-10, 10)).unwrap();
        let mut lin_state = RollingLinearHistogram::<4, u8, i16>::EMPTY_STATE;
        assert_eq!(
            lin.evaluate(&broken, &mut lin_state),
            Err(Error::ViewContractViolation)
        );

        let pow = RollingPowerOfTwoHistogram::<8, u8, i16>::new().unwrap();
        let mut pow_state = RollingPowerOfTwoHistogram::<8, u8, i16>::EMPTY_STATE;
        assert_eq!(
            pow.evaluate(&broken, &mut pow_state),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(
            pow.evaluate(&[0_i16; 256][..], &mut pow_state),
            Err(Error::CapacityExceeded)
        );

        let cat = RollingExactCategorical::<3, u8, i16>::new().unwrap();
        let mut cat_state = RollingExactCategorical::<3, u8, i16>::EMPTY_STATE;
        assert_eq!(
            cat.evaluate(&broken, &mut cat_state),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(
            cat.evaluate(&[0_i16; 256][..], &mut cat_state),
            Err(Error::CapacityExceeded)
        );

        // Partial categorical table covers occupied, empty-in-capacity, and out-of-capacity slots.
        cat.evaluate(&[5_i16, -2, 5][..], &mut cat_state).unwrap();
        let snap = cat.snapshot(&cat_state);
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
            cat.evaluate(&[1_i16, 2, 3, 4][..], &mut cat_state),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(cat_state, before);

        assert_eq!(
            <NoDistribution as Distribution<i16>>::KIND,
            RollingDistributionKind::Disabled
        );
        let mut none_state = ();
        NoDistribution.evaluate(&broken, &mut none_state).unwrap();
        <NoDistribution as Distribution<i16>>::snapshot(&NoDistribution, &none_state);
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
            assert!(lin.evaluate(&[-20_i16, 0, 20], &mut lin_state).is_ok());

            let pow = match RollingPowerOfTwoHistogram::<8, u8, i16>::new() {
                Ok(h) => h,
                Err(_) => panic!("valid"),
            };
            let mut pow_state = RollingPowerOfTwoHistogram::<8, u8, i16>::EMPTY_STATE;
            assert!(pow.evaluate(&[-20_i16, 0, 20], &mut pow_state).is_ok());

            let cat = match RollingExactCategorical::<4, u8, i16>::new() {
                Ok(h) => h,
                Err(_) => panic!("valid"),
            };
            let mut cat_state = RollingExactCategorical::<4, u8, i16>::EMPTY_STATE;
            assert!(cat.evaluate(&[5_i16, -2, 5], &mut cat_state).is_ok());

            (
                lin.snapshot(&lin_state).samples,
                pow.snapshot(&pow_state).samples,
                cat.snapshot(&cat_state).samples,
            )
        };
        assert_eq!(SUMMARY, (3, 3, 3));
    }
}
