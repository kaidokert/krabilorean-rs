//! Exact bounded categorical frequency table in strictly increasing key order.

use core::marker::PhantomData;

use super::{MergeSlot, Slot};
use crate::distribution::{
    Bucket, BucketView, DistributionRequirements, ExactBucketView, Occupancy, ValueBounds,
};
use crate::metadata::{
    CategoricalDescriptor, Complexity, ComposedId, Descriptor, FieldShape, FieldUnit,
    FullTableBehavior, History, KRABILOREAN_DISTRIBUTION_V1, Representation, word_id,
};
use crate::policy::{CounterWord, OverflowPolicy, SaturationFlag};
use crate::sample::SampleValue;
use crate::{Error, Quality};

word_id!(
    ExactCategoricalId<S: SampleValue, C: CounterWord>,
    "org.krabilorean/online/exact-categorical",
    ["sorted-reject-new-", S::NAME, "-", C::NAME],
    "v1"
);

/// Descriptor of exact sparse categorical counts of `S` counted in `C` with reject-new behavior.
pub const fn exact_categorical_descriptor<S: SampleValue, C: CounterWord>() -> Descriptor {
    Descriptor {
        id: ComposedId::<ExactCategoricalId<S, C>>::ID,
        history: History::Cumulative,
        representation: Representation::Count,
        minimum_samples: 0,
        complexity: Complexity::LinearInCapacity,
        provenance: KRABILOREAN_DISTRIBUTION_V1,
        unit: FieldUnit::Count,
        shape: &FieldShape::Series { axis: "category" },
    }
}

/// One occupied categorical entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Category<C: CounterWord, S> {
    /// Category key.
    pub value: S,
    /// Accepted sample count for `value`.
    pub count: C::NonZero,
}

const _: () = assert!(
    core::mem::size_of::<Option<Category<u8, i16>>>() == core::mem::size_of::<Category<u8, i16>>()
        && core::mem::size_of::<Option<Category<u16, i16>>>()
            == core::mem::size_of::<Category<u16, i16>>()
        && core::mem::size_of::<Option<Category<u32, i16>>>()
            == core::mem::size_of::<Category<u32, i16>>()
        && core::mem::size_of::<Option<Category<u64, i16>>>()
            == core::mem::size_of::<Category<u64, i16>>()
);

/// Borrowed [`ExactCategoricalTable`] state in strictly increasing key order (`0..occupied`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExactCategoricalSnapshot<'a, C, S> {
    keys: &'a [S],
    counts: &'a [C],
    /// Number of active categories.
    pub occupied: usize,
    /// Total accepted samples.
    pub samples: C,
    /// Arithmetic quality.
    pub quality: Quality,
}

impl<'a, C, S> ExactCategoricalSnapshot<'a, C, S> {
    pub(crate) const fn from_parts(
        keys: &'a [S],
        counts: &'a [C],
        occupied: usize,
        samples: C,
        quality: Quality,
    ) -> Self {
        Self {
            keys,
            counts,
            occupied,
            samples,
            quality,
        }
    }

    /// Returns occupied entries versus table capacity.
    pub const fn occupancy(&self) -> Occupancy {
        Occupancy {
            occupied: self.occupied,
            slots: self.keys.len(),
        }
    }
}

c0nst::c0nst! {
    impl<C: CounterWord, S: SampleValue> ExactCategoricalSnapshot<'_, C, S> {
        /// Returns an occupied category by increasing-key index.
        pub c0nst fn category(&self, index: usize) -> Option<Category<C, S>>
        where
            C: [c0nst] CounterWord,
        {
            if index >= self.occupied {
                return None;
            }
            let Some((_, [value, ..])) = self.keys.split_at_checked(index) else {
                return None;
            };
            let Some((_, [raw_count, ..])) = self.counts.split_at_checked(index) else {
                return None;
            };
            match raw_count.into_nonzero() {
                Some(count) => Some(Category {
                    value: *value,
                    count,
                }),
                None => None,
            }
        }
    }

    c0nst impl<C: [c0nst] CounterWord, S: [c0nst] SampleValue> BucketView<C, S>
        for ExactCategoricalSnapshot<'_, C, S>
    {
        fn bucket_slots(&self) -> usize {
            self.occupied
        }

        fn bucket(&self, index: usize) -> Option<Bucket<C, S>> {
            match self.category(index) {
                Some(category) => Some(Bucket {
                    values: ValueBounds::point(category.value),
                    count: C::nonzero_get(category.count),
                }),
                None => None,
            }
        }

        fn samples(&self) -> C {
            self.samples
        }

        fn quality(&self) -> Quality {
            self.quality
        }
    }

    c0nst impl<C: [c0nst] CounterWord, S: [c0nst] SampleValue> crate::sealed::ExactBucketView
        for ExactCategoricalSnapshot<'_, C, S>
    {
    }

    c0nst impl<C: [c0nst] CounterWord, S: [c0nst] SampleValue> ExactBucketView<C, S>
        for ExactCategoricalSnapshot<'_, C, S>
    {
    }
}

/// Exact bounded categorical frequency table in strictly increasing key order; rejects new keys
/// with [`Error::CapacityExceeded`] when full while continuing to count existing keys.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExactCategoricalTable<const CAPACITY: usize, O: OverflowPolicy, C, S> {
    keys: [S; CAPACITY],
    counts: [C; CAPACITY],
    occupied: usize,
    samples: C,
    saturation: O::Saturation,
    policy: PhantomData<fn() -> O>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CategoricalMutation<C, S> {
    Increment { index: usize, count: C },
    Insert { index: usize, key: S },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ExactCategoricalDelta<C, S, F> {
    mutation: CategoricalMutation<C, S>,
    samples: C,
    saturation: F,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ExactCategoricalMergeDelta<const CAPACITY: usize, C, S, F> {
    keys: [S; CAPACITY],
    counts: [C; CAPACITY],
    occupied: usize,
    samples: C,
    saturation: F,
}

impl<const CAPACITY: usize, O: OverflowPolicy, C: CounterWord, S: SampleValue> Default
    for ExactCategoricalTable<CAPACITY, O, C, S>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAPACITY: usize, O: OverflowPolicy, C: CounterWord, S: SampleValue>
    ExactCategoricalTable<CAPACITY, O, C, S>
{
    /// Creates an empty table (`CAPACITY >= 1`, checked at compile time).
    pub const fn new() -> Self {
        const { assert!(CAPACITY > 0, "ExactCategoricalTable needs CAPACITY >= 1") };
        Self {
            keys: [S::ZERO; CAPACITY],
            counts: [C::ZERO; CAPACITY],
            occupied: 0,
            samples: C::ZERO,
            saturation: <O::Saturation as SaturationFlag>::CLEAR,
            policy: PhantomData,
        }
    }

    /// Returns the static semantics and compile-time capacity.
    pub const fn descriptor(&self) -> CategoricalDescriptor {
        CategoricalDescriptor {
            profile: const { exact_categorical_descriptor::<S, C>() },
            capacity: CAPACITY,
            full_table: FullTableBehavior::RejectNew,
        }
    }

    /// Returns concrete storage and bounded work classifications.
    pub const fn requirements(&self) -> DistributionRequirements {
        DistributionRequirements {
            bucket_slots: CAPACITY,
            state_bytes: core::mem::size_of::<Self>(),
            snapshot_bytes: core::mem::size_of::<ExactCategoricalSnapshot<'_, C, S>>(),
            update: Complexity::LinearInCapacity,
            merge: Complexity::LinearInCapacity,
            query: Complexity::LinearInCapacity,
            exact: !O::SATURATING,
        }
    }

    /// Clears all categories and counts.
    pub const fn reset(&mut self) {
        crate::fill_slice(&mut self.keys, S::ZERO);
        crate::fill_slice(&mut self.counts, C::ZERO);
        self.occupied = 0;
        self.samples = C::ZERO;
        self.saturation = <O::Saturation as SaturationFlag>::CLEAR;
    }
}

#[derive(Clone, Copy)]
pub(crate) enum KeySlot<C> {
    Existing { index: usize, count: C },
    Insert { index: usize },
}

/// Inserts `incoming` at the front of `slice`, shifting existing elements one slot right and
/// dropping the final slot.
pub(crate) const fn shift_insert<T: Copy>(slice: &mut [T], mut incoming: T) {
    let mut rest = slice;
    while let [head, tail @ ..] = rest {
        core::mem::swap(head, &mut incoming);
        rest = tail;
    }
}

c0nst::c0nst! {
    /// Lower-bound slot in sorted `(keys, counts)` for `sample`.
    pub(crate) c0nst fn locate_slot<C: Copy, S: [c0nst] SampleValue>(
        keys: &[S],
        counts: &[C],
        sample: S,
    ) -> KeySlot<C> {
        let mut index = 0_usize;
        let mut key_rest = keys;
        let mut count_rest = counts;
        while let ([key, k_tail @ ..], [count, c_tail @ ..]) = (key_rest, count_rest) {
            if key.at_or_above(sample) {
                return if key.above(sample) {
                    KeySlot::Insert { index }
                } else {
                    KeySlot::Existing {
                        index,
                        count: *count,
                    }
                };
            }
            index += 1;
            key_rest = k_tail;
            count_rest = c_tail;
        }
        KeySlot::Insert { index }
    }

    impl<const CAPACITY: usize, O: OverflowPolicy, C: CounterWord, S: SampleValue>
        ExactCategoricalTable<CAPACITY, O, C, S>
    {
        /// Borrows the current categories and counts.
        pub c0nst fn snapshot(&self) -> ExactCategoricalSnapshot<'_, C, S>
        where
            O: [c0nst] OverflowPolicy,
        {
            ExactCategoricalSnapshot {
                keys: &self.keys,
                counts: &self.counts,
                occupied: self.occupied,
                samples: self.samples,
                quality: Quality::from_flags(false, self.saturation.get()),
            }
        }

        /// Accepts one sample or rejects a new key transactionally when full.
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

        /// Merges `newer` into `self` or rejects an oversized union transactionally.
        #[allow(clippy::question_mark)]
        pub c0nst fn merge(&mut self, newer: &Self) -> Result<(), Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] SampleValue,
        {
            let delta = match self.prepare_merge_word(newer) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            self.commit_merge_word(delta);
            Ok(())
        }

        #[allow(clippy::question_mark)]
        pub(crate) c0nst fn prepare_word(
            &self,
            sample: S,
        ) -> Result<ExactCategoricalDelta<C, S, O::Saturation>, Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] SampleValue,
        {
            let (Some((active_keys, _)), Some((active_counts, _))) = (
                self.keys.split_at_checked(self.occupied),
                self.counts.split_at_checked(self.occupied),
            ) else {
                return Err(Error::InvalidConfiguration);
            };
            let slot = locate_slot(active_keys, active_counts, sample);
            if matches!(slot, KeySlot::Insert { .. }) && self.occupied == CAPACITY {
                return Err(Error::CapacityExceeded);
            }
            let samples = match C::add::<O>(self.samples, C::ONE) {
                Ok(samples) => samples,
                Err(error) => return Err(error),
            };
            let (mutation, count_saturated) = match slot {
                KeySlot::Existing { index, count: current } => {
                    let count = match C::add::<O>(current, C::ONE) {
                        Ok(count) => count,
                        Err(error) => return Err(error),
                    };
                    (
                        CategoricalMutation::Increment {
                            index,
                            count: count.value,
                        },
                        count.saturated,
                    )
                }
                KeySlot::Insert { index } => (
                    CategoricalMutation::Insert {
                        index,
                        key: sample,
                    },
                    false,
                ),
            };
            Ok(ExactCategoricalDelta {
                mutation,
                samples: samples.value,
                saturation: <O::Saturation as crate::sealed::SaturationFlag>::new(
                    self.saturation.get() || samples.saturated || count_saturated,
                ),
            })
        }

        pub(crate) const fn commit_word(
            &mut self,
            delta: ExactCategoricalDelta<C, S, O::Saturation>,
        ) {
            match delta.mutation {
                CategoricalMutation::Increment { index, count } => {
                    if let Some((_, [slot, ..])) = self.counts.split_at_mut_checked(index) {
                        *slot = count;
                    }
                }
                CategoricalMutation::Insert { index, key } => {
                    let new_occupied = self.occupied + 1;
                    if let Some((active_keys, _)) = self.keys.split_at_mut_checked(new_occupied) {
                        if let Some((_, tail)) = active_keys.split_at_mut_checked(index) {
                            shift_insert(tail, key);
                        }
                    }
                    if let Some((active_counts, _)) = self.counts.split_at_mut_checked(new_occupied)
                    {
                        if let Some((_, tail)) = active_counts.split_at_mut_checked(index) {
                            shift_insert(tail, C::ONE);
                        }
                    }
                    self.occupied = new_occupied;
                }
            }
            self.samples = delta.samples;
            self.saturation = delta.saturation;
        }

        #[allow(clippy::question_mark)]
        pub(crate) c0nst fn prepare_merge_word(
            &self,
            newer: &Self,
        ) -> Result<ExactCategoricalMergeDelta<CAPACITY, C, S, O::Saturation>, Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] SampleValue,
        {
            let (Some((left_keys_all, _)), Some((left_counts_all, _))) = (
                self.keys.split_at_checked(self.occupied),
                self.counts.split_at_checked(self.occupied),
            ) else {
                return Err(Error::InvalidConfiguration);
            };
            let (Some((right_keys_all, _)), Some((right_counts_all, _))) = (
                newer.keys.split_at_checked(newer.occupied),
                newer.counts.split_at_checked(newer.occupied),
            ) else {
                return Err(Error::InvalidConfiguration);
            };
            let samples = match C::add::<O>(self.samples, newer.samples) {
                Ok(samples) => samples,
                Err(error) => return Err(error),
            };
            let mut keys = [S::ZERO; CAPACITY];
            let mut counts = [C::ZERO; CAPACITY];
            let mut left_keys = left_keys_all;
            let mut left_counts = left_counts_all;
            let mut right_keys = right_keys_all;
            let mut right_counts = right_counts_all;
            let mut occupied = 0_usize;
            let mut saturated =
                self.saturation.get() || newer.saturation.get() || samples.saturated;

            loop {
                let (key, count) = match (
                    (left_keys, left_counts),
                    (right_keys, right_counts),
                ) {
                    (([lk, lk_tail @ ..], [lc, lc_tail @ ..]), ([rk, rk_tail @ ..], [rc, rc_tail @ ..])) => {
                        if rk.above(*lk) {
                            left_keys = lk_tail;
                            left_counts = lc_tail;
                            (*lk, *lc)
                        } else if lk.above(*rk) {
                            right_keys = rk_tail;
                            right_counts = rc_tail;
                            (*rk, *rc)
                        } else {
                            let merged = match C::add::<O>(*lc, *rc) {
                                Ok(merged) => merged,
                                Err(error) => return Err(error),
                            };
                            saturated = saturated || merged.saturated;
                            left_keys = lk_tail;
                            left_counts = lc_tail;
                            right_keys = rk_tail;
                            right_counts = rc_tail;
                            (*lk, merged.value)
                        }
                    }
                    (([lk, lk_tail @ ..], [lc, lc_tail @ ..]), _) => {
                        left_keys = lk_tail;
                        left_counts = lc_tail;
                        (*lk, *lc)
                    }
                    (_, ([rk, rk_tail @ ..], [rc, rc_tail @ ..])) => {
                        right_keys = rk_tail;
                        right_counts = rc_tail;
                        (*rk, *rc)
                    }
                    _ => break,
                };
                let (Some((_, [key_slot, ..])), Some((_, [count_slot, ..]))) = (
                    keys.split_at_mut_checked(occupied),
                    counts.split_at_mut_checked(occupied),
                ) else {
                    return Err(Error::CapacityExceeded);
                };
                *key_slot = key;
                *count_slot = count;
                occupied += 1;
            }

            Ok(ExactCategoricalMergeDelta {
                keys,
                counts,
                occupied,
                samples: samples.value,
                saturation: <O::Saturation as crate::sealed::SaturationFlag>::new(saturated),
            })
        }

        pub(crate) const fn commit_merge_word(
            &mut self,
            delta: ExactCategoricalMergeDelta<CAPACITY, C, S, O::Saturation>,
        ) {
            self.keys = delta.keys;
            self.counts = delta.counts;
            self.occupied = delta.occupied;
            self.samples = delta.samples;
            self.saturation = delta.saturation;
        }
    }

    c0nst impl<
        const CAPACITY: usize,
        O: [c0nst] OverflowPolicy,
        C: [c0nst] CounterWord,
        S: [c0nst] SampleValue,
    > Slot<S> for ExactCategoricalTable<CAPACITY, O, C, S>
    {
        type Delta = ExactCategoricalDelta<C, S, O::Saturation>;
        type Snapshot<'a>
            = ExactCategoricalSnapshot<'a, C, S>
        where
            Self: 'a;

        fn prepare(&self, sample: S) -> Result<Self::Delta, Error> {
            self.prepare_word(sample)
        }

        fn commit(&mut self, delta: Self::Delta) {
            self.commit_word(delta);
        }

        fn snapshot(&self) -> Self::Snapshot<'_> {
            ExactCategoricalTable::snapshot(self)
        }

        fn reset(&mut self) {
            ExactCategoricalTable::reset(self);
        }
    }

    c0nst impl<
        const CAPACITY: usize,
        O: [c0nst] OverflowPolicy,
        C: [c0nst] CounterWord,
        S: [c0nst] SampleValue,
    > MergeSlot<S> for ExactCategoricalTable<CAPACITY, O, C, S>
    {
        type MergeDelta = ExactCategoricalMergeDelta<CAPACITY, C, S, O::Saturation>;

        fn prepare_merge(&self, newer: &Self) -> Result<Self::MergeDelta, Error> {
            self.prepare_merge_word(newer)
        }

        fn commit_merge(&mut self, delta: Self::MergeDelta) {
            self.commit_merge_word(delta);
        }
    }
}

#[cfg(test)]
mod tests {
    use core::marker::PhantomData;
    use std::collections::BTreeMap;

    use const_fixed::FixedI16;
    use const_fixed::types::extra::U8;

    use super::{ExactCategoricalSnapshot, ExactCategoricalTable};
    use crate::distribution::{BucketView, ExactDistributionQueries, Quantile};
    use crate::float::Finite;
    use crate::policy::{Checked, CounterWord, Saturating, Unsaturated};
    use crate::{Error, Quality};

    fn model_counts<S: Ord + Copy>(values: &[S]) -> BTreeMap<S, u32> {
        let mut model = BTreeMap::new();
        for &value in values {
            *model.entry(value).or_insert(0) += 1;
        }
        model
    }

    #[test]
    fn matches_btree_model_and_rejects_new_key_transactionally() {
        let samples = [3_i16, -1, 3, 7, -1, 3, 5, 7];
        let model = model_counts(&samples);
        let mut table = ExactCategoricalTable::<4, Checked, u32, i16>::new();
        assert_eq!(table, ExactCategoricalTable::default());
        for sample in samples {
            table.update(sample).expect("four distinct keys fit");
        }
        let snapshot = table.snapshot();
        assert_eq!(snapshot.samples, samples.len() as u32);
        assert_eq!(snapshot.occupied, model.len());
        assert_eq!(snapshot.occupancy().occupied, model.len());
        assert_eq!(snapshot.occupancy().slots, 4);
        assert_eq!(snapshot.bucket_slots(), model.len());
        assert_eq!(snapshot.quality(), Quality::Complete);
        assert_eq!(BucketView::samples(&snapshot), samples.len() as u32);
        assert_eq!(snapshot.category(model.len()), None);
        assert_eq!(snapshot.bucket(model.len()), None);

        for (index, (value, count)) in model.iter().enumerate() {
            let category = snapshot.category(index).expect("canonical category");
            assert_eq!((category.value, category.count.get()), (*value, *count));
            let bucket = snapshot.bucket(index).expect("bucket");
            assert_eq!(bucket.values.lower(), *value);
            assert_eq!(bucket.values.upper(), *value);
            assert_eq!(bucket.count, *count);
        }

        let median = snapshot
            .quantile_bounds(Quantile::new(1, 2).expect("valid"))
            .expect("valid view")
            .expect("non-empty");
        let mut ordered = samples;
        ordered.sort_unstable();
        assert_eq!(median.values.lower(), ordered[median.rank as usize]);
        assert_eq!(median.values.lower(), median.values.upper());
        assert_eq!(
            snapshot.mode().expect("valid").map(|m| m.values.lower()),
            Some(3)
        );
        let tails = snapshot.tail_bounds(3).expect("valid");
        assert_eq!(
            (tails.at_or_below.minimum, tails.at_or_below.maximum),
            (5, 5)
        );

        let before = table;
        assert_eq!(table.update(9), Err(Error::CapacityExceeded));
        assert_eq!(table, before);
        table.update(3).expect("existing key accepted while full");
    }

    #[test]
    fn supports_fixed_point_and_finite_float_keys() {
        let mut fixed = ExactCategoricalTable::<3, Checked, u16, FixedI16<U8>>::new();
        for raw in [256_i16, -128, 256] {
            fixed.update(FixedI16::from_bits(raw)).expect("fits");
        }
        assert_eq!(fixed.snapshot().occupied, 2);

        let mut floats = ExactCategoricalTable::<2, Checked, u16, Finite<f32>>::new();
        floats
            .update(Finite::from_f32(-0.0).expect("finite"))
            .expect("fits");
        floats
            .update(Finite::from_f32(0.0).expect("finite"))
            .expect("canonicalized zero merges");
        assert_eq!(floats.snapshot().occupied, 1);
        assert_eq!(floats.snapshot().category(0).expect("zero").count.get(), 2);
    }

    #[test]
    fn adversarial_partitions_merge_to_canonical_model() {
        let samples = [8_i16, -3, 8, 2, 1, -3, 9, 2, 8, 9, -7, 1];
        let model = model_counts(&samples);
        for split_a in 0..=samples.len() {
            for split_b in split_a..=samples.len() {
                let mut merged = ExactCategoricalTable::<8, Checked, u32, i16>::new();
                for part in [
                    &samples[..split_a],
                    &samples[split_a..split_b],
                    &samples[split_b..],
                ] {
                    let mut shard = ExactCategoricalTable::<8, Checked, u32, i16>::new();
                    for &sample in part {
                        shard.update(sample).expect("fits");
                    }
                    merged.merge(&shard).expect("union fits");
                }
                let snapshot = merged.snapshot();
                assert_eq!(snapshot.samples, samples.len() as u32);
                for (index, (value, count)) in model.iter().enumerate() {
                    let category = snapshot.category(index).expect("all model keys");
                    assert_eq!((category.value, category.count.get()), (*value, *count));
                }
            }
        }

        let mut left = ExactCategoricalTable::<2, Checked, u32, i16>::new();
        let mut right = ExactCategoricalTable::<2, Checked, u32, i16>::new();
        left.update(1).expect("fits");
        left.update(2).expect("fits");
        right.update(3).expect("fits");
        let before = left;
        assert_eq!(left.merge(&right), Err(Error::CapacityExceeded));
        assert_eq!(left, before);
    }

    fn checked_failures_are_transactional<C: CounterWord>() {
        let mut full_samples = ExactCategoricalTable::<2, Checked, C, i16> {
            keys: [7, 0],
            counts: [C::ONE, C::ZERO],
            occupied: 1,
            samples: C::MAX,
            saturation: Unsaturated,
            policy: PhantomData,
        };
        let before = full_samples;
        assert_eq!(full_samples.update(7), Err(Error::Overflow));
        assert_eq!(full_samples, before);

        // Unreachable through `update` alone because `samples >= count`; exercises the per-key add.
        let mut max_key = ExactCategoricalTable::<2, Checked, C, i16> {
            keys: [7, 0],
            counts: [C::MAX, C::ZERO],
            occupied: 1,
            samples: C::ZERO,
            saturation: Unsaturated,
            policy: PhantomData,
        };
        let before_key = max_key;
        assert_eq!(max_key.update(7), Err(Error::Overflow));
        assert_eq!(max_key, before_key);

        let mut left = ExactCategoricalTable::<2, Checked, C, i16> {
            keys: [7, 0],
            counts: [C::MAX, C::ZERO],
            occupied: 1,
            samples: C::ONE,
            saturation: Unsaturated,
            policy: PhantomData,
        };
        let mut right = ExactCategoricalTable::<2, Checked, C, i16>::new();
        right.update(7).expect("fits");
        let before_merge = left;
        assert_eq!(left.merge(&right), Err(Error::Overflow));
        assert_eq!(left, before_merge);

        let mut max_samples = ExactCategoricalTable::<2, Checked, C, i16> {
            keys: [1, 0],
            counts: [C::ONE, C::ZERO],
            occupied: 1,
            samples: C::MAX,
            saturation: Unsaturated,
            policy: PhantomData,
        };
        let before_samples_merge = max_samples;
        assert_eq!(max_samples.merge(&right), Err(Error::Overflow));
        assert_eq!(max_samples, before_samples_merge);

        let mut invalid = ExactCategoricalTable::<1, Checked, C, i16> {
            keys: [0],
            counts: [C::ZERO],
            occupied: 2,
            samples: C::ZERO,
            saturation: Unsaturated,
            policy: PhantomData,
        };
        assert_eq!(invalid.update(1), Err(Error::InvalidConfiguration));
        let mut valid = ExactCategoricalTable::<1, Checked, C, i16>::new();
        assert_eq!(invalid.merge(&valid), Err(Error::InvalidConfiguration));
        assert_eq!(valid.merge(&invalid), Err(Error::InvalidConfiguration));
    }

    #[test]
    fn checked_failures_are_transactional_at_every_counter_word() {
        checked_failures_are_transactional::<u8>();
        checked_failures_are_transactional::<u16>();
        checked_failures_are_transactional::<u32>();
        checked_failures_are_transactional::<u64>();
    }

    fn saturation_and_snapshot_edges_hold<C: CounterWord>() {
        let mut table = ExactCategoricalTable::<1, Saturating, C, i16> {
            keys: [7],
            counts: [C::MAX],
            occupied: 1,
            samples: C::MAX,
            saturation: false,
            policy: PhantomData,
        };
        table.update(7).expect("saturating policy accepts");
        assert_eq!(table.snapshot().quality, Quality::Saturated);
        let mut other = ExactCategoricalTable::<1, Saturating, C, i16>::new();
        other.update(7).expect("fits");
        table.merge(&other).expect("saturating merge accepts");
        assert_eq!(table.snapshot().quality, Quality::Saturated);
        table.reset();
        assert_eq!(table, ExactCategoricalTable::new());

        let mismatched = ExactCategoricalSnapshot::<C, i16> {
            keys: &[1, 2],
            counts: &[C::ONE],
            occupied: 2,
            samples: C::ONE,
            quality: Quality::Complete,
        };
        assert_eq!(mismatched.category(1), None);
        let zero_slot = ExactCategoricalSnapshot::<C, i16> {
            keys: &[1],
            counts: &[C::ZERO],
            occupied: 1,
            samples: C::ZERO,
            quality: Quality::Complete,
        };
        assert_eq!(zero_slot.category(0), None);
        let short_keys = ExactCategoricalSnapshot::<C, i16> {
            keys: &[],
            counts: &[C::ONE],
            occupied: 1,
            samples: C::ONE,
            quality: Quality::Complete,
        };
        assert_eq!(short_keys.category(0), None);
    }

    #[test]
    fn saturation_and_snapshot_edges_hold_at_every_counter_word() {
        saturation_and_snapshot_edges_hold::<u8>();
        saturation_and_snapshot_edges_hold::<u16>();
        saturation_and_snapshot_edges_hold::<u32>();
        saturation_and_snapshot_edges_hold::<u64>();
        assert!(
            core::mem::size_of::<ExactCategoricalTable<3, Checked, u8, i32>>()
                < core::mem::size_of::<ExactCategoricalTable<3, Saturating, u8, i32>>()
        );
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_categorical_table_evaluates_in_const() {
        const RESULT: (usize, u32) = {
            let mut left = ExactCategoricalTable::<4, Checked, u32, i16>::new();
            let mut right = left;
            assert!(left.update(5).is_ok());
            assert!(left.update(-2).is_ok());
            assert!(right.update(5).is_ok());
            assert!(left.merge(&right).is_ok());
            let snap = left.snapshot();
            let second = match snap.category(1) {
                Some(cat) => cat.count.get(),
                None => 0,
            };
            (snap.occupied, second)
        };
        assert_eq!(RESULT, (2, 2));
    }
}
