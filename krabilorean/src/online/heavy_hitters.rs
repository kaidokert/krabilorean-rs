//! Bounded heavy-hitter frequency summary with explicit additive error bounds.

use core::marker::PhantomData;

use super::categorical::{KeySlot, locate_slot, shift_insert};
use super::{MergeSlot, Slot};
use crate::distribution::{
    Bucket, BucketView, CountBounds, DistributionRequirements, Occupancy, Quantile, QuantileBounds,
    TailBounds, ValueBounds,
};
use crate::metadata::{
    CategoricalDescriptor, Complexity, ComposedId, Descriptor, FieldShape, FieldUnit,
    FullTableBehavior, History, KRABILOREAN_DISTRIBUTION_V1, Representation, word_id,
};
use crate::policy::{CounterWord, OverflowPolicy};
use crate::sample::SampleValue;
use crate::{Error, Quality};

word_id!(
    HeavyHittersId<S: SampleValue, C: CounterWord>,
    "org.krabilorean/online/heavy-hitters",
    ["misra-gries-", S::NAME, "-", C::NAME],
    "v1"
);

/// Descriptor of bounded heavy-hitter candidates of `S` samples and their error bounds.
pub const fn heavy_hitters_descriptor<S: SampleValue, C: CounterWord>() -> Descriptor {
    Descriptor {
        id: ComposedId::<HeavyHittersId<S, C>>::ID,
        history: History::Cumulative,
        representation: Representation::Count,
        minimum_samples: 0,
        complexity: Complexity::CapacitySquared,
        provenance: KRABILOREAN_DISTRIBUTION_V1,
        unit: FieldUnit::Count,
        shape: &FieldShape::Series { axis: "category" },
    }
}

/// One retained heavy-hitter candidate and its conservative frequency bounds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeavyHitterCandidate<C, S> {
    /// Candidate key.
    pub value: S,
    /// Inclusive lower and upper bounds on `value`'s true accepted count.
    pub count: CountBounds<C>,
}

/// Most frequent retained candidate and whether it is guaranteed to be the true mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeavyHitterMode<C, S> {
    /// Candidate with the largest retained lower count (lowest key wins ties).
    pub candidate: HeavyHitterCandidate<C, S>,
    /// `true` when no retained or evicted key can beat `candidate` (with lowest-key tie-breaking).
    pub guaranteed: bool,
}

/// Borrowed [`HeavyHitters`] state in strictly increasing key order ([`BucketView`] exposes
/// retained lower bounds only, so [`ExactBucketView`](crate::distribution::ExactBucketView) is not implemented).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeavyHittersSnapshot<'a, C, S> {
    keys: &'a [S],
    counts: &'a [C],
    /// Number of retained candidates.
    pub occupied: usize,
    /// Total accepted samples.
    pub samples: C,
    /// Maximum additive count lost by any key to full-table counter reductions.
    pub maximum_error: C,
    /// Arithmetic and information-loss quality.
    pub quality: Quality,
}

impl<C, S> HeavyHittersSnapshot<'_, C, S> {
    /// Returns retained candidates versus table capacity.
    pub const fn occupancy(&self) -> Occupancy {
        Occupancy {
            occupied: self.occupied,
            slots: self.keys.len(),
        }
    }
}

c0nst::c0nst! {
    #[inline(always)]
    c0nst fn counter_min<C: [c0nst] CounterWord>(left: C, right: C) -> C {
        if left.checked_sub(right).is_none() {
            left
        } else {
            right
        }
    }

    #[inline(always)]
    c0nst fn counter_gt<C: [c0nst] CounterWord>(left: C, right: C) -> bool {
        right.checked_sub(left).is_none()
    }

    #[inline(always)]
    c0nst fn counter_ge<C: [c0nst] CounterWord>(left: C, right: C) -> bool {
        left.checked_sub(right).is_some()
    }

    impl<C: CounterWord, S: SampleValue> HeavyHittersSnapshot<'_, C, S> {
        c0nst fn candidate_unchecked(&self, index: usize) -> Option<HeavyHitterCandidate<C, S>>
        where
            C: [c0nst] CounterWord,
        {
            if index >= self.occupied {
                return None;
            }
            let Some((_, [value, ..])) = self.keys.split_at_checked(index) else {
                return None;
            };
            let Some((_, [lower, ..])) = self.counts.split_at_checked(index) else {
                return None;
            };
            let upper = counter_min(lower.saturating_add(self.maximum_error), self.samples);
            Some(HeavyHitterCandidate {
                value: *value,
                count: CountBounds {
                    minimum: *lower,
                    maximum: upper,
                },
            })
        }

        /// Retained candidate at `index` in increasing key order, or [`Error::Overflow`] when saturated.
        pub c0nst fn candidate(
            &self,
            index: usize,
        ) -> Result<Option<HeavyHitterCandidate<C, S>>, Error>
        where
            C: [c0nst] CounterWord,
        {
            if self.quality.is_saturated() {
                return Err(Error::Overflow);
            }
            Ok(self.candidate_unchecked(index))
        }

        /// Conservative frequency bounds for `value` (retained or evicted), or [`Error::Overflow`] when saturated.
        pub c0nst fn estimate(&self, value: S) -> Result<CountBounds<C>, Error>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] SampleValue,
        {
            if self.quality.is_saturated() {
                return Err(Error::Overflow);
            }
            #[allow(clippy::collapsible_if)]
            if let (Some((keys, _)), Some((counts, _))) = (
                self.keys.split_at_checked(self.occupied),
                self.counts.split_at_checked(self.occupied),
            ) {
                if let KeySlot::Existing { count: lower, .. } = locate_slot(keys, counts, value) {
                    return Ok(CountBounds {
                        minimum: lower,
                        maximum: counter_min(
                            lower.saturating_add(self.maximum_error),
                            self.samples,
                        ),
                    });
                }
            }
            Ok(CountBounds {
                minimum: C::ZERO,
                maximum: counter_min(self.maximum_error, self.samples),
            })
        }

        /// Most frequent retained candidate and whether it is guaranteed to be the true mode, or [`Error::Overflow`] when saturated.
        pub c0nst fn mode(&self) -> Result<Option<HeavyHitterMode<C, S>>, Error>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] SampleValue,
        {
            if self.quality.is_saturated() {
                return Err(Error::Overflow);
            }
            let mut best: Option<HeavyHitterCandidate<C, S>> = None;
            let mut best_index = 0_usize;
            let mut index = 0_usize;
            while index < self.occupied {
                let Some(candidate) = self.candidate_unchecked(index) else {
                    return Err(Error::ViewContractViolation);
                };
                let replace = match best {
                    Some(current) => counter_gt(candidate.count.minimum, current.count.minimum),
                    None => candidate.count.minimum.into_nonzero().is_some(),
                };
                if replace {
                    best = Some(candidate);
                    best_index = index;
                }
                index += 1;
            }
            let Some(candidate) = best else {
                return Ok(None);
            };
            // An evicted key has true count at most `maximum_error`, so strict inequality rules
            // out every evicted key regardless of tie-breaking order.
            let mut guaranteed = counter_gt(candidate.count.minimum, self.maximum_error);
            let mut check = 0_usize;
            while check < self.occupied {
                if check != best_index {
                    if let Some(other) = self.candidate_unchecked(check) {
                        let dominates = if candidate.value.above(other.value) {
                            counter_gt(candidate.count.minimum, other.count.maximum)
                        } else {
                            counter_ge(candidate.count.minimum, other.count.maximum)
                        };
                        guaranteed = guaranteed && dominates;
                    }
                }
                check += 1;
            }
            Ok(Some(HeavyHitterMode {
                candidate,
                guaranteed,
            }))
        }

        /// Exact quantile bounds while `maximum_error == 0`, `S::MIN..=S::MAX` once `maximum_error > 0`,
        /// or [`Error::Overflow`] when saturated.
        pub c0nst fn quantile_bounds(
            &self,
            quantile: Quantile,
        ) -> Result<Option<QuantileBounds<C, S>>, Error>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] SampleValue,
        {
            if self.quality.is_saturated() {
                return Err(Error::Overflow);
            }
            let Some(samples) = self.samples.into_nonzero() else {
                return Ok(None);
            };
            let rank = C::rank(quantile, samples);
            if self.maximum_error.into_nonzero().is_some() {
                return Ok(Some(QuantileBounds {
                    rank,
                    values: ValueBounds::from_ordered(S::MIN, S::MAX),
                }));
            }
            let (Some((keys, _)), Some((counts, _))) = (
                self.keys.split_at_checked(self.occupied),
                self.counts.split_at_checked(self.occupied),
            ) else {
                return Err(Error::ViewContractViolation);
            };
            let mut cumulative = C::ZERO;
            let mut result = None;
            let mut key_rest = keys;
            let mut count_rest = counts;
            while let ([key, key_tail @ ..], [count, count_tail @ ..]) = (key_rest, count_rest) {
                let Some(next) = cumulative.checked_add(*count) else {
                    return Err(Error::ViewContractViolation);
                };
                cumulative = next;
                if result.is_none() && counter_gt(cumulative, rank) {
                    result = Some(QuantileBounds {
                        rank,
                        values: ValueBounds::point(*key),
                    });
                }
                key_rest = key_tail;
                count_rest = count_tail;
            }
            if counter_gt(cumulative, self.samples) || counter_gt(self.samples, cumulative) {
                return Err(Error::ViewContractViolation);
            }
            Ok(result)
        }

        /// Conservative tail bounds adding unretained mass `samples - retained` to each upper bound,
        /// or [`Error::Overflow`] when saturated.
        pub c0nst fn tail_bounds(&self, threshold: S) -> Result<TailBounds<C>, Error>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] SampleValue,
        {
            if self.quality.is_saturated() {
                return Err(Error::Overflow);
            }
            let (Some((keys, _)), Some((counts, _))) = (
                self.keys.split_at_checked(self.occupied),
                self.counts.split_at_checked(self.occupied),
            ) else {
                return Err(Error::ViewContractViolation);
            };
            let mut retained = C::ZERO;
            let mut below = C::ZERO;
            let mut above = C::ZERO;
            let mut key_rest = keys;
            let mut count_rest = counts;
            while let ([key, key_tail @ ..], [count, count_tail @ ..]) = (key_rest, count_rest) {
                let Some(next_retained) = retained.checked_add(*count) else {
                    return Err(Error::ViewContractViolation);
                };
                retained = next_retained;
                if threshold.at_or_above(*key) {
                    below = below.saturating_add(*count);
                }
                if key.at_or_above(threshold) {
                    above = above.saturating_add(*count);
                }
                key_rest = key_tail;
                count_rest = count_tail;
            }
            let Some(unknown) = self.samples.checked_sub(retained) else {
                return Err(Error::ViewContractViolation);
            };
            // `below <= retained` and `above <= retained`, so adding `unknown = samples - retained`
            // is at most `samples <= C::MAX` and cannot saturate.
            Ok(TailBounds {
                at_or_below: CountBounds {
                    minimum: below,
                    maximum: below.saturating_add(unknown),
                },
                at_or_above: CountBounds {
                    minimum: above,
                    maximum: above.saturating_add(unknown),
                },
            })
        }
    }

    c0nst impl<C: [c0nst] CounterWord, S: [c0nst] SampleValue> BucketView<C, S>
        for HeavyHittersSnapshot<'_, C, S>
    {
        fn bucket_slots(&self) -> usize {
            self.occupied
        }

        fn bucket(&self, index: usize) -> Option<Bucket<C, S>> {
            if index >= self.occupied {
                return None;
            }
            let Some((_, [value, ..])) = self.keys.split_at_checked(index) else {
                return None;
            };
            let Some((_, [count, ..])) = self.counts.split_at_checked(index) else {
                return None;
            };
            Some(Bucket {
                values: ValueBounds::point(*value),
                count: *count,
            })
        }

        fn samples(&self) -> C {
            self.samples
        }

        fn quality(&self) -> Quality {
            self.quality
        }
    }
}

/// Bounded heavy-hitter summary in strictly increasing key order; full-table reductions increment
/// `maximum_error` (`lower <= f <= min(lower + maximum_error, samples)` while unsaturated).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeavyHitters<const CAPACITY: usize, O, C, S> {
    keys: [S; CAPACITY],
    counts: [C; CAPACITY],
    occupied: usize,
    samples: C,
    maximum_error: C,
    quality: Quality,
    policy: PhantomData<fn() -> O>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HeavyHittersMutation<C, S> {
    Increment { index: usize, count: C },
    Insert { index: usize, key: S },
    Reduce { maximum_error: C },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct HeavyHittersDelta<C, S> {
    mutation: HeavyHittersMutation<C, S>,
    samples: C,
    quality: Quality,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct HeavyHittersMergeDelta<const CAPACITY: usize, C, S> {
    keys: [S; CAPACITY],
    counts: [C; CAPACITY],
    occupied: usize,
    samples: C,
    maximum_error: C,
    quality: Quality,
}

impl<const CAPACITY: usize, O, C: CounterWord, S: SampleValue> Default
    for HeavyHitters<CAPACITY, O, C, S>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAPACITY: usize, O, C: CounterWord, S: SampleValue> HeavyHitters<CAPACITY, O, C, S> {
    /// Creates an empty bounded candidate table (`CAPACITY >= 1`, checked at compile time).
    pub const fn new() -> Self {
        const { assert!(CAPACITY >= 1, "HeavyHitters needs CAPACITY >= 1") };
        Self {
            keys: [S::ZERO; CAPACITY],
            counts: [C::ZERO; CAPACITY],
            occupied: 0,
            samples: C::ZERO,
            maximum_error: C::ZERO,
            quality: Quality::Complete,
            policy: PhantomData,
        }
    }

    /// Returns the static semantics, capacity, and reduce-on-full behavior.
    pub const fn descriptor(&self) -> CategoricalDescriptor {
        CategoricalDescriptor {
            profile: const { heavy_hitters_descriptor::<S, C>() },
            capacity: CAPACITY,
            full_table: FullTableBehavior::ReduceCounters,
        }
    }

    /// Returns concrete storage and bounded work classifications.
    pub const fn requirements(&self) -> DistributionRequirements {
        DistributionRequirements {
            bucket_slots: CAPACITY,
            state_bytes: core::mem::size_of::<Self>(),
            snapshot_bytes: core::mem::size_of::<HeavyHittersSnapshot<'_, C, S>>(),
            update: Complexity::LinearInCapacity,
            merge: Complexity::CapacitySquared,
            query: Complexity::LinearInCapacity,
            exact: false,
        }
    }

    /// Clears all candidates, counts, and accumulated error.
    pub const fn reset(&mut self) {
        crate::fill_slice(&mut self.keys, S::ZERO);
        crate::fill_slice(&mut self.counts, C::ZERO);
        self.occupied = 0;
        self.samples = C::ZERO;
        self.maximum_error = C::ZERO;
        self.quality = Quality::Complete;
    }

    /// Borrows the retained candidates and error bound.
    pub const fn snapshot(&self) -> HeavyHittersSnapshot<'_, C, S> {
        HeavyHittersSnapshot {
            keys: &self.keys,
            counts: &self.counts,
            occupied: self.occupied,
            samples: self.samples,
            maximum_error: self.maximum_error,
            quality: self.quality,
        }
    }
}

c0nst::c0nst! {
    /// Subtracts `reduction` from the first `occupied` entries, compacts surviving entries
    /// in place (`write <= read`), and zero-fills vacated slots.
    c0nst fn reduce_and_compact<const CAPACITY: usize, C: [c0nst] CounterWord, S: [c0nst] SampleValue>(
        keys: &mut [S; CAPACITY],
        counts: &mut [C; CAPACITY],
        occupied: usize,
        reduction: C,
    ) -> usize {
        let mut write = 0_usize;
        if let (Some((kept_keys, _)), Some((kept_counts, _))) = (
            keys.split_at_mut_checked(occupied),
            counts.split_at_mut_checked(occupied),
        ) {
            let mut read = 0_usize;
            while let (Some((_, [key, ..])), Some((_, [count, ..]))) = (
                kept_keys.split_at_checked(read),
                kept_counts.split_at_checked(read),
            ) {
                let (key, count) = (*key, *count);
                if let Some(remaining) = count.checked_sub(reduction) {
                    if remaining.into_nonzero().is_some() {
                        if let (Some((_, [k_slot, ..])), Some((_, [c_slot, ..]))) = (
                            kept_keys.split_at_mut_checked(write),
                            kept_counts.split_at_mut_checked(write),
                        ) {
                            *k_slot = key;
                            *c_slot = remaining;
                            write += 1;
                        }
                    }
                }
                read += 1;
            }
            if let (Some((_, vacated_keys)), Some((_, vacated_counts))) = (
                kept_keys.split_at_mut_checked(write),
                kept_counts.split_at_mut_checked(write),
            ) {
                crate::fill_slice(vacated_keys, S::ZERO);
                crate::fill_slice(vacated_counts, C::ZERO);
            }
        }
        write
    }

    impl<const CAPACITY: usize, O: OverflowPolicy, C: CounterWord, S: SampleValue>
        HeavyHitters<CAPACITY, O, C, S>
    {
        /// Accepts one sample transactionally in `O(CAPACITY)` worst-case work.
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

        /// Merges weighted candidate summaries and error bounds transactionally.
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
        ) -> Result<HeavyHittersDelta<C, S>, Error>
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
            let samples = match C::add::<O>(self.samples, C::ONE) {
                Ok(samples) => samples,
                Err(error) => return Err(error),
            };
            let mut saturated = self.quality.is_saturated() || samples.saturated;
            let mut approximate = self.maximum_error.into_nonzero().is_some();

            let mutation = match locate_slot(active_keys, active_counts, sample) {
                KeySlot::Existing {
                    index,
                    count: current,
                } => {
                    let count = match C::add::<O>(current, C::ONE) {
                        Ok(count) => count,
                        Err(error) => return Err(error),
                    };
                    saturated = saturated || count.saturated;
                    HeavyHittersMutation::Increment {
                        index,
                        count: count.value,
                    }
                }
                KeySlot::Insert { index } if self.occupied < CAPACITY => {
                    HeavyHittersMutation::Insert {
                        index,
                        key: sample,
                    }
                }
                KeySlot::Insert { .. } => {
                    let error = match C::add::<O>(self.maximum_error, C::ONE) {
                        Ok(error) => error,
                        Err(error) => return Err(error),
                    };
                    saturated = saturated || error.saturated;
                    approximate = true;
                    HeavyHittersMutation::Reduce {
                        maximum_error: error.value,
                    }
                }
            };

            Ok(HeavyHittersDelta {
                mutation,
                samples: samples.value,
                quality: Quality::from_flags(approximate, saturated),
            })
        }

        pub(crate) c0nst fn commit_word(&mut self, delta: HeavyHittersDelta<C, S>)
        where
            C: [c0nst] CounterWord,
            S: [c0nst] SampleValue,
        {
            match delta.mutation {
                HeavyHittersMutation::Increment { index, count } => {
                    if let Some((_, [slot, ..])) = self.counts.split_at_mut_checked(index) {
                        *slot = count;
                    }
                }
                HeavyHittersMutation::Insert { index, key } => {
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
                HeavyHittersMutation::Reduce { maximum_error } => {
                    self.occupied = reduce_and_compact(
                        &mut self.keys,
                        &mut self.counts,
                        self.occupied,
                        C::ONE,
                    );
                    self.maximum_error = maximum_error;
                }
            }
            self.samples = delta.samples;
            self.quality = delta.quality;
        }

        #[allow(clippy::question_mark)]
        pub(crate) c0nst fn prepare_merge_word(
            &self,
            newer: &Self,
        ) -> Result<HeavyHittersMergeDelta<CAPACITY, C, S>, Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] SampleValue,
        {
            let (Some((newer_keys_all, _)), Some((newer_counts_all, _))) = (
                newer.keys.split_at_checked(newer.occupied),
                newer.counts.split_at_checked(newer.occupied),
            ) else {
                return Err(Error::InvalidConfiguration);
            };
            let samples = match C::add::<O>(self.samples, newer.samples) {
                Ok(samples) => samples,
                Err(error) => return Err(error),
            };
            let error = match C::add::<O>(self.maximum_error, newer.maximum_error) {
                Ok(error) => error,
                Err(error) => return Err(error),
            };
            let mut keys = self.keys;
            let mut counts = self.counts;
            let mut occupied = self.occupied;
            let mut maximum_error = error.value;
            let mut saturated = self.quality.is_saturated()
                || newer.quality.is_saturated()
                || samples.saturated
                || error.saturated;

            let mut right_keys = newer_keys_all;
            let mut right_counts = newer_counts_all;
            while let ([key, rk_tail @ ..], [raw_weight, rc_tail @ ..]) = (right_keys, right_counts)
            {
                let mut weight = *raw_weight;
                while weight.into_nonzero().is_some() {
                    let (Some((active_keys, _)), Some((active_counts, _))) = (
                        keys.split_at_checked(occupied),
                        counts.split_at_checked(occupied),
                    ) else {
                        return Err(Error::InvalidConfiguration);
                    };
                    match locate_slot(active_keys, active_counts, *key) {
                        KeySlot::Existing {
                            index,
                            count: current,
                        } => {
                            let updated = match C::add::<O>(current, weight) {
                                Ok(updated) => updated,
                                Err(error) => return Err(error),
                            };
                            if let Some((_, [slot, ..])) = counts.split_at_mut_checked(index) {
                                *slot = updated.value;
                            }
                            saturated = saturated || updated.saturated;
                            weight = C::ZERO;
                        }
                        KeySlot::Insert { index } if occupied < CAPACITY => {
                            let new_occupied = occupied + 1;
                            if let Some((active_keys, _)) = keys.split_at_mut_checked(new_occupied)
                            {
                                if let Some((_, tail)) = active_keys.split_at_mut_checked(index) {
                                    shift_insert(tail, *key);
                                }
                            }
                            if let Some((active_counts, _)) =
                                counts.split_at_mut_checked(new_occupied)
                            {
                                if let Some((_, tail)) = active_counts.split_at_mut_checked(index) {
                                    shift_insert(tail, weight);
                                }
                            }
                            occupied = new_occupied;
                            weight = C::ZERO;
                        }
                        KeySlot::Insert { .. } => {
                            let mut minimum = weight;
                            let mut scan = active_counts;
                            while let [c, tail @ ..] = scan {
                                minimum = counter_min(minimum, *c);
                                scan = tail;
                            }
                            if minimum.into_nonzero().is_none() {
                                return Err(Error::InvalidConfiguration);
                            }
                            occupied = reduce_and_compact(&mut keys, &mut counts, occupied, minimum);
                            let err = match C::add::<O>(maximum_error, minimum) {
                                Ok(err) => err,
                                Err(error) => return Err(error),
                            };
                            maximum_error = err.value;
                            saturated = saturated || err.saturated;
                            if let Some(remaining) = weight.checked_sub(minimum) {
                                weight = remaining;
                            }
                        }
                    }
                }
                right_keys = rk_tail;
                right_counts = rc_tail;
            }

            Ok(HeavyHittersMergeDelta {
                keys,
                counts,
                occupied,
                samples: samples.value,
                maximum_error,
                quality: Quality::from_flags(
                    maximum_error.into_nonzero().is_some(),
                    saturated,
                ),
            })
        }

        pub(crate) const fn commit_merge_word(
            &mut self,
            delta: HeavyHittersMergeDelta<CAPACITY, C, S>,
        ) {
            self.keys = delta.keys;
            self.counts = delta.counts;
            self.occupied = delta.occupied;
            self.samples = delta.samples;
            self.maximum_error = delta.maximum_error;
            self.quality = delta.quality;
        }
    }

    c0nst impl<
        const CAPACITY: usize,
        O: [c0nst] OverflowPolicy,
        C: [c0nst] CounterWord,
        S: [c0nst] SampleValue,
    > Slot<S> for HeavyHitters<CAPACITY, O, C, S>
    {
        type Delta = HeavyHittersDelta<C, S>;
        type Snapshot<'a>
            = HeavyHittersSnapshot<'a, C, S>
        where
            Self: 'a;

        fn prepare(&self, sample: S) -> Result<Self::Delta, Error> {
            self.prepare_word(sample)
        }

        fn commit(&mut self, delta: Self::Delta) {
            self.commit_word(delta);
        }

        fn snapshot(&self) -> Self::Snapshot<'_> {
            HeavyHitters::snapshot(self)
        }

        fn reset(&mut self) {
            HeavyHitters::reset(self);
        }
    }

    c0nst impl<
        const CAPACITY: usize,
        O: [c0nst] OverflowPolicy,
        C: [c0nst] CounterWord,
        S: [c0nst] SampleValue,
    > MergeSlot<S> for HeavyHitters<CAPACITY, O, C, S>
    {
        type MergeDelta = HeavyHittersMergeDelta<CAPACITY, C, S>;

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

    use super::{HeavyHitters, HeavyHittersSnapshot};
    use crate::distribution::{BucketView, Quantile};
    use crate::float::Finite;
    use crate::policy::{Checked, CounterWord, Saturating};
    use crate::{Error, Quality};

    fn model_counts<S: Ord + Copy>(values: &[S]) -> BTreeMap<S, u32> {
        let mut model = BTreeMap::new();
        for &value in values {
            *model.entry(value).or_insert(0) += 1;
        }
        model
    }

    fn assert_heavy_bounds(
        snapshot: HeavyHittersSnapshot<'_, u32, i16>,
        model: &BTreeMap<i16, u32>,
    ) {
        for (&value, &truth) in model {
            let estimate = snapshot.estimate(value).expect("unsaturated");
            assert!(estimate.minimum <= truth, "lower bound for {value}");
            assert!(truth <= estimate.maximum, "upper bound for {value}");
        }
        for absent in [i16::MIN, -29_999, 29_999, i16::MAX] {
            let estimate = snapshot.estimate(absent).expect("unsaturated");
            assert_eq!(estimate.minimum, 0);
            assert!(estimate.maximum <= snapshot.maximum_error);
        }
    }

    #[test]
    fn empty_queries_behave_cleanly() {
        let empty = HeavyHitters::<2, Checked, u32, i16>::new();
        assert_eq!(empty, HeavyHitters::default());
        let snap = empty.snapshot();
        assert_eq!(snap.occupancy().occupied, 0);
        assert_eq!(snap.occupancy().slots, 2);
        assert_eq!(snap.bucket_slots(), 0);
        assert_eq!(snap.bucket(0), None);
        assert_eq!(BucketView::samples(&snap), 0);
        assert_eq!(snap.quality(), Quality::Complete);
        assert_eq!(snap.candidate(0), Ok(None));
        assert_eq!(snap.mode(), Ok(None));
        assert_eq!(
            snap.quantile_bounds(Quantile::new(1, 2).expect("valid")),
            Ok(None)
        );
    }

    #[test]
    fn exact_before_eviction_and_conservative_after_updates_and_merges() {
        let mut exact = HeavyHitters::<3, Checked, u32, i16>::new();
        for sample in [5_i16, -2, 5, 9] {
            exact.update(sample).expect("three keys fit");
        }
        let exact_snap = exact.snapshot();
        assert_eq!(exact_snap.maximum_error, 0);
        assert_eq!(exact_snap.quality, Quality::Complete);
        let median = exact_snap
            .quantile_bounds(Quantile::new(1, 2).expect("valid"))
            .expect("valid")
            .expect("non-empty");
        assert_eq!((median.values.lower(), median.values.upper()), (5, 5));
        assert_eq!(exact_snap.bucket(0).expect("slot 0").count, 1);
        assert_eq!(
            exact_snap
                .candidate(1)
                .expect("ok")
                .expect("slot 1")
                .count
                .minimum,
            2
        );

        let samples = [
            7_i16, 1, 7, 2, 7, 3, 7, 4, 7, 5, 7, 2, 7, -1, 7, -2, 7, 6, 7, 8, 7, 9, 7, 10, 7, 7,
        ];
        let model = model_counts(&samples);
        let mut direct = HeavyHitters::<3, Checked, u32, i16>::new();
        for sample in samples {
            direct.update(sample).expect("bounded update");
            assert_heavy_bounds(
                direct.snapshot(),
                &model_counts(&samples[..direct.snapshot().samples as usize]),
            );
        }
        let direct_snapshot = direct.snapshot();
        assert!(direct_snapshot.maximum_error > 0);
        assert_eq!(direct_snapshot.quality, Quality::Approximate);
        assert_heavy_bounds(direct_snapshot, &model);
        let degraded_q = direct_snapshot
            .quantile_bounds(Quantile::new(1, 2).expect("valid"))
            .expect("valid")
            .expect("non-empty");
        assert_eq!(
            (degraded_q.values.lower(), degraded_q.values.upper()),
            (i16::MIN, i16::MAX)
        );

        for split_a in 0..=samples.len() {
            for split_b in split_a..=samples.len() {
                let mut merged = HeavyHitters::<3, Checked, u32, i16>::new();
                for part in [
                    &samples[..split_a],
                    &samples[split_a..split_b],
                    &samples[split_b..],
                ] {
                    let mut shard = HeavyHitters::<3, Checked, u32, i16>::new();
                    for &sample in part {
                        shard.update(sample).expect("bounded update");
                    }
                    merged.merge(&shard).expect("bounded merge");
                }
                let snapshot = merged.snapshot();
                assert_eq!(snapshot.samples, samples.len() as u32);
                assert_heavy_bounds(snapshot, &model);
                for threshold in [-2_i16, 2, 7, 10] {
                    let tails = snapshot.tail_bounds(threshold).expect("consistent");
                    let below = samples.iter().filter(|&&v| v <= threshold).count() as u32;
                    let above = samples.iter().filter(|&&v| v >= threshold).count() as u32;
                    assert!(
                        tails.at_or_below.minimum <= below && below <= tails.at_or_below.maximum
                    );
                    assert!(
                        tails.at_or_above.minimum <= above && above <= tails.at_or_above.maximum
                    );
                }
                if let Some(mode) = snapshot.mode().expect("unsaturated")
                    && mode.guaranteed
                {
                    let expected = model
                        .iter()
                        .max_by(|(lk, lc), (rk, rc)| lc.cmp(rc).then_with(|| rk.cmp(lk)))
                        .map(|(&v, _)| v);
                    assert_eq!(Some(mode.candidate.value), expected);
                }
            }
        }
    }

    #[test]
    fn mode_distinguishes_guaranteed_winner_from_ambiguous_tie_and_supports_floats() {
        let mut proven = HeavyHitters::<2, Checked, u32, i16>::new();
        for sample in [7_i16, 7, 7, 1, 2] {
            proven.update(sample).expect("bounded");
        }
        let mode = proven.snapshot().mode().expect("ok").expect("candidate");
        assert_eq!(mode.candidate.value, 7);
        assert!(mode.guaranteed);
        assert_eq!(
            (mode.candidate.count.minimum, mode.candidate.count.maximum),
            (2, 3)
        );

        let mut ambiguous = HeavyHitters::<2, Checked, u32, i16>::new();
        for sample in [1_i16, 1, 5, 5, 9, 5, 1] {
            ambiguous.update(sample).expect("bounded");
        }
        let amb_mode = ambiguous.snapshot().mode().expect("ok").expect("candidate");
        assert!(!amb_mode.guaranteed);

        // Lower-key rival `1` stays retained; `9` needs `minimum > other.maximum` to be guaranteed
        // because lowest key wins ties.
        let mut higher_key_leads = HeavyHitters::<2, Checked, u32, i16>::new();
        for sample in [1_i16, 1, 9, 9, 9, 9, 2] {
            higher_key_leads.update(sample).expect("bounded");
        }
        let hk_mode = higher_key_leads
            .snapshot()
            .mode()
            .expect("ok")
            .expect("candidate");
        assert_eq!(hk_mode.candidate.value, 9);
        assert!(hk_mode.guaranteed);

        let mut higher_key_tied = HeavyHitters::<2, Checked, u32, i16>::new();
        for sample in [1_i16, 1, 9, 9, 9, 2] {
            higher_key_tied.update(sample).expect("bounded");
        }
        let tied_mode = higher_key_tied
            .snapshot()
            .mode()
            .expect("ok")
            .expect("candidate");
        assert_eq!(tied_mode.candidate.value, 9);
        assert!(!tied_mode.guaranteed);

        let mut floats = HeavyHitters::<1, Checked, u16, Finite<f32>>::new();
        floats
            .update(Finite::from_f32(-0.0).expect("finite"))
            .expect("ok");
        floats
            .update(Finite::from_f32(0.0).expect("finite"))
            .expect("ok");
        assert_eq!(
            floats
                .snapshot()
                .estimate(Finite::from_f32(0.0).expect("finite"))
                .expect("ok")
                .minimum,
            2
        );
    }

    fn checked_failures_and_saturation_refusal_hold<C: CounterWord>() {
        let mut full_samples = HeavyHitters::<1, Checked, C, i16> {
            keys: [7],
            counts: [C::ONE],
            occupied: 1,
            samples: C::MAX,
            maximum_error: C::ZERO,
            quality: Quality::Complete,
            policy: PhantomData,
        };
        let before = full_samples;
        assert_eq!(full_samples.update(7), Err(Error::Overflow));
        assert_eq!(full_samples, before);

        let mut max_candidate = HeavyHitters::<1, Checked, C, i16> {
            keys: [7],
            counts: [C::MAX],
            occupied: 1,
            samples: C::ZERO,
            maximum_error: C::ZERO,
            quality: Quality::Complete,
            policy: PhantomData,
        };
        assert_eq!(max_candidate.update(7), Err(Error::Overflow));

        let mut max_err = HeavyHitters::<1, Checked, C, i16> {
            keys: [7],
            counts: [C::ONE],
            occupied: 1,
            samples: C::ZERO,
            maximum_error: C::MAX,
            quality: Quality::Approximate,
            policy: PhantomData,
        };
        assert_eq!(max_err.update(8), Err(Error::Overflow));

        let mut one = HeavyHitters::<1, Checked, C, i16>::new();
        one.update(7).expect("ok");
        let rhs_err = max_err;
        assert_eq!(full_samples.merge(&one), Err(Error::Overflow));
        assert_eq!(max_err.merge(&rhs_err), Err(Error::Overflow));
        assert_eq!(max_candidate.merge(&one), Err(Error::Overflow));

        let mut other_key = HeavyHitters::<1, Checked, C, i16>::new();
        other_key.update(8).expect("ok");
        let mut near_max_err = HeavyHitters::<1, Checked, C, i16> {
            keys: [7],
            counts: [C::ONE],
            occupied: 1,
            samples: C::ONE,
            maximum_error: C::MAX,
            quality: Quality::Approximate,
            policy: PhantomData,
        };
        assert_eq!(near_max_err.merge(&other_key), Err(Error::Overflow));

        let mut bad_occ = HeavyHitters::<1, Checked, C, i16> {
            keys: [7],
            counts: [C::ONE],
            occupied: 2,
            samples: C::ONE,
            maximum_error: C::ZERO,
            quality: Quality::Complete,
            policy: PhantomData,
        };
        assert_eq!(bad_occ.update(1), Err(Error::InvalidConfiguration));
        assert_eq!(bad_occ.merge(&one), Err(Error::InvalidConfiguration));
        assert_eq!(one.merge(&bad_occ), Err(Error::InvalidConfiguration));
        let mut zero_count = HeavyHitters::<1, Checked, C, i16> {
            keys: [7],
            counts: [C::ZERO],
            occupied: 1,
            samples: C::ONE,
            maximum_error: C::ZERO,
            quality: Quality::Complete,
            policy: PhantomData,
        };
        assert_eq!(
            zero_count.merge(&other_key),
            Err(Error::InvalidConfiguration)
        );

        let mut sat = HeavyHitters::<1, Saturating, C, i16> {
            keys: [7],
            counts: [C::MAX],
            occupied: 1,
            samples: C::MAX,
            maximum_error: C::ZERO,
            quality: Quality::Complete,
            policy: PhantomData,
        };
        sat.update(7).expect("saturates");
        let snap = sat.snapshot();
        assert_eq!(snap.quality, Quality::Saturated);
        assert_eq!(snap.candidate(0), Err(Error::Overflow));
        assert_eq!(snap.estimate(7), Err(Error::Overflow));
        assert_eq!(snap.mode(), Err(Error::Overflow));
        assert_eq!(
            snap.quantile_bounds(Quantile::new(1, 2).expect("valid")),
            Err(Error::Overflow)
        );
        assert_eq!(snap.tail_bounds(7), Err(Error::Overflow));
        assert_eq!(snap.bucket(0).expect("raw bucket").count, C::MAX);

        let mut sat_other = HeavyHitters::<1, Saturating, C, i16>::new();
        sat_other.update(8).expect("ok");
        sat.merge(&sat_other).expect("saturates and reduces");
        assert_eq!(sat.snapshot().quality, Quality::ApproximateSaturated);
        sat.reset();
        assert_eq!(sat, HeavyHitters::new());

        let short = HeavyHittersSnapshot::<C, i16> {
            keys: &[1],
            counts: &[],
            occupied: 1,
            samples: C::ONE,
            maximum_error: C::ZERO,
            quality: Quality::Complete,
        };
        assert_eq!(short.candidate(0), Ok(None));
        assert_eq!(short.bucket(0), None);
        assert_eq!(short.mode(), Err(Error::ViewContractViolation));
        assert_eq!(
            short.quantile_bounds(Quantile::new(1, 2).expect("valid")),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(short.tail_bounds(1), Err(Error::ViewContractViolation));

        let short_keys = HeavyHittersSnapshot::<C, i16> {
            keys: &[],
            counts: &[C::ONE],
            occupied: 1,
            samples: C::ONE,
            maximum_error: C::ZERO,
            quality: Quality::Complete,
        };
        assert_eq!(short_keys.candidate(0), Ok(None));
        assert_eq!(short_keys.bucket(0), None);

        let unreconciled = HeavyHittersSnapshot::<C, i16> {
            keys: &[1],
            counts: &[C::MAX],
            occupied: 1,
            samples: C::ONE,
            maximum_error: C::ZERO,
            quality: Quality::Complete,
        };
        assert_eq!(
            unreconciled.quantile_bounds(Quantile::new(0, 1).expect("valid")),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(
            unreconciled.tail_bounds(1),
            Err(Error::ViewContractViolation)
        );

        let overflowing_counts = HeavyHittersSnapshot::<C, i16> {
            keys: &[1, 2],
            counts: &[C::MAX, C::ONE],
            occupied: 2,
            samples: C::ONE,
            maximum_error: C::ZERO,
            quality: Quality::Complete,
        };
        assert_eq!(
            overflowing_counts.quantile_bounds(Quantile::new(0, 1).expect("valid")),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(
            overflowing_counts.tail_bounds(1),
            Err(Error::ViewContractViolation)
        );
    }

    #[test]
    fn checked_failures_and_saturation_refusal_hold_at_every_counter_word() {
        checked_failures_and_saturation_refusal_hold::<u8>();
        checked_failures_and_saturation_refusal_hold::<u16>();
        checked_failures_and_saturation_refusal_hold::<u32>();
        checked_failures_and_saturation_refusal_hold::<u64>();
    }

    fn merging_into_a_saturated_full_table_matches_update<C: CounterWord>() {
        let mut full = HeavyHitters::<1, Saturating, C, i16>::new();
        for _ in 0..C::MAX.to_u64() {
            full.update(1).expect("below the counter maximum");
        }
        let mut newer = HeavyHitters::<1, Saturating, C, i16>::new();
        newer.update(1).expect("empty");
        full.merge(&newer).expect("saturating policy accepts");
        assert_eq!(full.counts, [C::MAX]);
        assert_eq!(full.snapshot().quality, Quality::Saturated);

        let mut updated = full;
        updated.update(2).expect("saturating policy accepts");
        let mut newer = HeavyHitters::<1, Saturating, C, i16>::new();
        newer.update(2).expect("empty");
        full.merge(&newer).expect("a C::MAX candidate is valid");
        assert_eq!(full, updated);
        assert_eq!(full.counts, [C::MAX.checked_sub(C::ONE).expect("non-zero")]);
        assert_eq!(full.maximum_error, C::ONE);
    }

    #[test]
    fn merging_into_a_saturated_full_table_matches_update_at_u8_and_u16() {
        merging_into_a_saturated_full_table_matches_update::<u8>();
        merging_into_a_saturated_full_table_matches_update::<u16>();
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_heavy_hitters_evaluates_in_const() {
        const SUMMARY: (u32, u32) = {
            let mut left = HeavyHitters::<2, Checked, u32, i16>::new();
            let mut right = left;
            assert!(left.update(7).is_ok());
            assert!(left.update(7).is_ok());
            assert!(left.update(1).is_ok());
            assert!(right.update(2).is_ok());
            assert!(left.merge(&right).is_ok());
            let snap = left.snapshot();
            match snap.estimate(7) {
                Ok(bounds) => (bounds.minimum, bounds.maximum),
                Err(_) => (0, 0),
            }
        };
        assert_eq!(SUMMARY, (1, 2));
    }
}
