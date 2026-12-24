//! Bounded closest-pair Q16 centroid histogram.

use core::marker::PhantomData;

use const_num_traits::Positive;

use super::categorical::shift_insert;
use super::{MergeSlot, Slot};
use crate::arithmetic::divide_nearest_i128;
use crate::distribution::{DistributionRequirements, Occupancy, Quantile};
use crate::metadata::{
    Complexity, ComposedId, Descriptor, FieldShape, FieldUnit, History, KRABILOREAN_ADAPTIVE_V1,
    Representation, word_id,
};
use crate::policy::{CounterWord, OverflowPolicy};
use crate::sample::SampleWord;
use crate::{Error, Quality};

word_id!(
    CentroidsId<S: SampleWord, C: CounterWord>,
    "org.krabilorean/online/adaptive-centroids",
    ["closest-pair-", S::NAME, "-", C::NAME, "-q16"],
    "v1"
);

/// Semantic descriptor of [`CentroidHistogram`] (`16 + S::FRACTIONAL_BITS` fractional bits in sample units).
pub const fn adaptive_centroids_descriptor<S: SampleWord, C: CounterWord>() -> Descriptor {
    Descriptor {
        id: ComposedId::<CentroidsId<S, C>>::ID,
        history: History::Cumulative,
        representation: Representation::SignedQ {
            fractional_bits: 16,
        }
        .scaled(<S as SampleWord>::FRACTIONAL_BITS),
        minimum_samples: 1,
        complexity: Complexity::CapacitySquared,
        provenance: KRABILOREAN_ADAPTIVE_V1,
        unit: FieldUnit::Sample,
        shape: &FieldShape::Series { axis: "centroid" },
    }
}

/// One occupied adaptive centroid.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Centroid<C: CounterWord> {
    /// Center in signed Q16 raw sample units (`+ S::FRACTIONAL_BITS` in sample units).
    pub center_q16: i64,
    /// Accepted sample count merged into this center.
    pub count: C::NonZero,
}

const _: () = assert!(
    core::mem::size_of::<Option<Centroid<u8>>>() == core::mem::size_of::<Centroid<u8>>()
        && core::mem::size_of::<Option<Centroid<u16>>>() == core::mem::size_of::<Centroid<u16>>()
        && core::mem::size_of::<Option<Centroid<u32>>>() == core::mem::size_of::<Centroid<u32>>()
        && core::mem::size_of::<Option<Centroid<u64>>>() == core::mem::size_of::<Centroid<u64>>()
);

/// Borrowed [`CentroidHistogram`] state in strictly increasing center order (`0..occupied`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CentroidHistogramSnapshot<'a, C, S> {
    centers_q16: &'a [i64],
    counts: &'a [C],
    /// Number of populated centroids.
    pub occupied: usize,
    /// Total accepted samples.
    pub samples: C,
    /// Exact observed minimum, independent of centroid compression or count saturation.
    pub minimum: Option<S>,
    /// Exact observed maximum, independent of centroid compression or count saturation.
    pub maximum: Option<S>,
    /// Compression and saturation quality.
    pub quality: Quality,
}

impl<C, S> CentroidHistogramSnapshot<'_, C, S> {
    /// Returns occupied centroids versus table capacity.
    pub const fn occupancy(&self) -> Occupancy {
        Occupancy {
            occupied: self.occupied,
            slots: self.centers_q16.len(),
        }
    }
}

c0nst::c0nst! {
    impl<C: CounterWord, S> CentroidHistogramSnapshot<'_, C, S> {
        c0nst fn centroid_unchecked(&self, index: usize) -> Option<Centroid<C>>
        where
            C: [c0nst] CounterWord,
        {
            if index >= self.occupied {
                return None;
            }
            let Some((_, [center_q16, ..])) = self.centers_q16.split_at_checked(index) else {
                return None;
            };
            let Some((_, [raw_count, ..])) = self.counts.split_at_checked(index) else {
                return None;
            };
            match raw_count.into_nonzero() {
                Some(count) => Some(Centroid {
                    center_q16: *center_q16,
                    count,
                }),
                None => None,
            }
        }

        /// Occupied centroid at `index` in increasing center order, or [`Error::Overflow`] when saturated.
        pub c0nst fn centroid(&self, index: usize) -> Result<Option<Centroid<C>>, Error>
        where
            C: [c0nst] CounterWord,
        {
            if self.quality.is_saturated() {
                return Err(Error::Overflow);
            }
            Ok(self.centroid_unchecked(index))
        }

        /// Lowest-center modal centroid, or [`Error::Overflow`] when saturated.
        pub c0nst fn mode(&self) -> Result<Option<Centroid<C>>, Error>
        where
            C: [c0nst] CounterWord,
        {
            if self.quality.is_saturated() {
                return Err(Error::Overflow);
            }
            let mut best: Option<Centroid<C>> = None;
            let mut index = 0_usize;
            while index < self.occupied {
                let Some(current) = self.centroid_unchecked(index) else {
                    return Err(Error::ViewContractViolation);
                };
                let replace = match best {
                    Some(existing) => {
                        let cur_n = C::nonzero_get(current.count).to_u64();
                        let best_n = C::nonzero_get(existing.count).to_u64();
                        cur_n > best_n || (cur_n == best_n && current.center_q16 < existing.center_q16)
                    }
                    None => true,
                };
                if replace {
                    best = Some(current);
                }
                index += 1;
            }
            Ok(best)
        }

        /// Centroid covering zero-based [`Quantile::rank`] (`floor(q * (samples - 1))`), or
        /// [`Error::Overflow`] when saturated.
        pub c0nst fn quantile(&self, quantile: Quantile) -> Result<Option<Centroid<C>>, Error>
        where
            C: [c0nst] CounterWord,
        {
            if self.quality.is_saturated() {
                return Err(Error::Overflow);
            }
            let Some(samples) = self.samples.into_nonzero() else {
                return Ok(None);
            };
            let rank = C::rank(quantile, samples).to_u64();
            let mut cumulative = C::ZERO;
            let mut result = None;
            let mut index = 0_usize;
            while index < self.occupied {
                let Some(current) = self.centroid_unchecked(index) else {
                    return Err(Error::ViewContractViolation);
                };
                let Some(next) = cumulative.checked_add(C::nonzero_get(current.count)) else {
                    return Err(Error::ViewContractViolation);
                };
                cumulative = next;
                if result.is_none() && cumulative.to_u64() > rank {
                    result = Some(current);
                }
                index += 1;
            }
            if cumulative.to_u64() != self.samples.to_u64() {
                return Err(Error::ViewContractViolation);
            }
            Ok(result)
        }
    }
}

/// Bounded closest-pair Q16 centroid histogram with exact extrema (`O(CAPACITY)` update, `O(CAPACITY^2)` merge).
///
/// ```
/// use krabilorean::online::CentroidHistogram;
/// use krabilorean::policy::Checked;
///
/// let mut h = CentroidHistogram::<3, Checked, u32, i16>::new();
/// for sample in [0_i16, 2, 10, 1] {
///     h.update(sample)?;
/// }
/// let snap = h.snapshot();
/// assert_eq!((snap.minimum, snap.maximum), (Some(0), Some(10)));
/// assert_eq!(snap.mode()?.map(|m| (m.center_q16, m.count.get())), Some((1 << 16, 3)));
/// # Ok::<(), krabilorean::Error>(())
/// ```
#[derive(Debug, Eq, PartialEq)]
pub struct CentroidHistogram<const CAPACITY: usize, O, C, S> {
    centers_q16: [i64; CAPACITY],
    counts: [C; CAPACITY],
    occupied: usize,
    samples: C,
    // Both extrema exist exactly when a sample has been accepted, so they share one `Option`.
    // Compression is recorded only as the approximate flag of `quality`.
    extrema: Option<(S, S)>,
    quality: Quality,
    policy: PhantomData<fn() -> O>,
}

impl<const CAPACITY: usize, O, C: Copy, S: Copy> Copy for CentroidHistogram<CAPACITY, O, C, S> {}

impl<const CAPACITY: usize, O, C: Clone, S: Clone> Clone for CentroidHistogram<CAPACITY, O, C, S> {
    fn clone(&self) -> Self {
        Self {
            centers_q16: self.centers_q16,
            counts: self.counts.clone(),
            occupied: self.occupied,
            samples: self.samples.clone(),
            extrema: self.extrema.clone(),
            quality: self.quality,
            policy: PhantomData,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CentroidHistogramDelta<const CAPACITY: usize, C, S> {
    centers_q16: [i64; CAPACITY],
    counts: [C; CAPACITY],
    occupied: usize,
    samples: C,
    extrema: Option<(S, S)>,
    quality: Quality,
}

const fn shift_left_fill<T: Copy>(mut slice: &mut [T], mut incoming: T) {
    while let [init @ .., last] = slice {
        core::mem::swap(last, &mut incoming);
        slice = init;
    }
}

impl<const CAPACITY: usize, O, C: CounterWord, S: SampleWord> Default
    for CentroidHistogram<CAPACITY, O, C, S>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAPACITY: usize, O, C: CounterWord, S: SampleWord> CentroidHistogram<CAPACITY, O, C, S> {
    /// Creates an empty estimator (`CAPACITY >= 3`, checked at compile time).
    pub const fn new() -> Self {
        const { assert!(CAPACITY >= 3, "CentroidHistogram needs CAPACITY >= 3") };
        Self {
            centers_q16: [0; CAPACITY],
            counts: [C::ZERO; CAPACITY],
            occupied: 0,
            samples: C::ZERO,
            extrema: None,
            quality: Quality::Complete,
            policy: PhantomData,
        }
    }

    /// Returns the static semantic descriptor.
    pub const fn descriptor(&self) -> Descriptor {
        const { adaptive_centroids_descriptor::<S, C>() }
    }

    /// Returns concrete storage sizes and work classifications.
    pub const fn requirements(&self) -> DistributionRequirements {
        DistributionRequirements {
            bucket_slots: CAPACITY,
            state_bytes: core::mem::size_of::<Self>(),
            snapshot_bytes: core::mem::size_of::<CentroidHistogramSnapshot<'_, C, S>>(),
            update: Complexity::LinearInCapacity,
            merge: Complexity::CapacitySquared,
            query: Complexity::LinearInCapacity,
            exact: false,
        }
    }

    /// Resets all centroids, counts, extrema, and `quality`.
    pub const fn reset(&mut self) {
        self.centers_q16 = [0; CAPACITY];
        self.counts = [C::ZERO; CAPACITY];
        self.occupied = 0;
        self.samples = C::ZERO;
        self.extrema = None;
        self.quality = Quality::Complete;
    }

    /// Borrows the current centroids, counts, and exact extrema.
    pub const fn snapshot(&self) -> CentroidHistogramSnapshot<'_, C, S> {
        CentroidHistogramSnapshot {
            centers_q16: &self.centers_q16,
            counts: &self.counts,
            occupied: self.occupied,
            samples: self.samples,
            minimum: match self.extrema {
                Some((minimum, _)) => Some(minimum),
                None => None,
            },
            maximum: match self.extrema {
                Some((_, maximum)) => Some(maximum),
                None => None,
            },
            quality: self.quality,
        }
    }
}

impl<const CAPACITY: usize, O, C: Copy, S: Copy> CentroidHistogram<CAPACITY, O, C, S> {
    const fn as_delta(&self) -> CentroidHistogramDelta<CAPACITY, C, S> {
        CentroidHistogramDelta {
            centers_q16: self.centers_q16,
            counts: self.counts,
            occupied: self.occupied,
            samples: self.samples,
            extrema: self.extrema,
            quality: self.quality,
        }
    }

    const fn commit_delta(&mut self, delta: CentroidHistogramDelta<CAPACITY, C, S>) {
        self.centers_q16 = delta.centers_q16;
        self.counts = delta.counts;
        self.occupied = delta.occupied;
        self.samples = delta.samples;
        self.extrema = delta.extrema;
        self.quality = delta.quality;
    }
}

c0nst::c0nst! {
    impl<const CAPACITY: usize, O: OverflowPolicy, C: CounterWord, S: SampleWord>
        CentroidHistogram<CAPACITY, O, C, S>
    {
        /// Inserts `sample` transactionally; when full, merges the closest adjacent pair (lowest
        /// on ties) into a count-weighted Q16 mean rounded nearest, ties away from zero.
        #[allow(clippy::question_mark)]
        pub c0nst fn update(&mut self, sample: S) -> Result<(), Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] SampleWord,
        {
            let delta = match self.prepare_word(sample) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            self.commit_delta(delta);
            Ok(())
        }

        /// Replays `newer`'s weighted centroids and exact extrema transactionally.
        #[allow(clippy::question_mark)]
        pub c0nst fn merge(&mut self, newer: &Self) -> Result<(), Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] SampleWord,
        {
            let delta = match self.prepare_merge_word(newer) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            self.commit_delta(delta);
            Ok(())
        }

        #[allow(clippy::question_mark)]
        c0nst fn add_weighted(&mut self, center_q16: i64, count: C) -> Result<bool, Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
        {
            if count.into_nonzero().is_none() {
                return Ok(false);
            }
            let (Some((active_centers, _)), Some((active_counts, _))) = (
                self.centers_q16.split_at_checked(self.occupied),
                self.counts.split_at_mut_checked(self.occupied),
            ) else {
                return Err(Error::InvalidConfiguration);
            };
            let samples = match C::add::<O>(self.samples, count) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let mut c_rest = active_centers;
            let mut n_rest = active_counts;
            while let ([existing, c_tail @ ..], [slot_count, n_tail @ ..]) = (c_rest, n_rest) {
                if *existing == center_q16 {
                    let combined = match C::add::<O>(*slot_count, count) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    *slot_count = combined.value;
                    self.samples = samples.value;
                    return Ok(samples.saturated || combined.saturated);
                }
                c_rest = c_tail;
                n_rest = n_tail;
            }
            let mut saturated = samples.saturated;
            if self.occupied == CAPACITY {
                let merge_saturated = match self.compress_closest() {
                    Ok(flag) => flag,
                    Err(error) => return Err(error),
                };
                saturated |= merge_saturated;
                self.quality = Quality::from_flags(true, self.quality.is_saturated());
            }
            let mut insertion = 0_usize;
            if let (Some((active_centers, _)), Some((active_counts, _))) = (
                self.centers_q16.split_at_checked(self.occupied),
                self.counts.split_at_mut_checked(self.occupied),
            ) {
                let mut c_rest = active_centers;
                let mut n_rest = active_counts;
                while let ([existing, c_tail @ ..], [slot_count, n_tail @ ..]) = (c_rest, n_rest) {
                    if *existing >= center_q16 {
                        if *existing == center_q16 {
                            let combined = match C::add::<O>(*slot_count, count) {
                                Ok(value) => value,
                                Err(error) => return Err(error),
                            };
                            *slot_count = combined.value;
                            self.samples = samples.value;
                            return Ok(saturated || combined.saturated);
                        }
                        break;
                    }
                    insertion += 1;
                    c_rest = c_tail;
                    n_rest = n_tail;
                }
            }
            let new_occupied = self.occupied + 1;
            if let Some((centers_head, _)) = self.centers_q16.split_at_mut_checked(new_occupied) {
                if let Some((_, tail)) = centers_head.split_at_mut_checked(insertion) {
                    shift_insert(tail, center_q16);
                }
            }
            if let Some((counts_head, _)) = self.counts.split_at_mut_checked(new_occupied) {
                if let Some((_, tail)) = counts_head.split_at_mut_checked(insertion) {
                    shift_insert(tail, count);
                }
            }
            self.occupied = new_occupied;
            self.samples = samples.value;
            Ok(saturated)
        }

        #[allow(clippy::question_mark)]
        c0nst fn compress_closest(&mut self) -> Result<bool, Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
        {
            if self.occupied < 2 {
                return Err(Error::InvalidConfiguration);
            }
            let (Some((centers, _)), Some((counts, _))) = (
                self.centers_q16.split_at_mut_checked(self.occupied),
                self.counts.split_at_mut_checked(self.occupied),
            ) else {
                return Err(Error::InvalidConfiguration);
            };
            let mut selected = 0_usize;
            let mut smallest = i128::MAX;
            let mut index = 0_usize;
            let mut rest = &*centers;
            while let [left, right, ..] = rest {
                let distance = (*right as i128) - (*left as i128);
                if distance < smallest {
                    smallest = distance;
                    selected = index;
                }
                index += 1;
                let [_, tail @ ..] = rest else { break };
                rest = tail;
            }
            let mut left_center = 0_i64;
            let mut right_center = 0_i64;
            if let Some((_, [lc, rc, ..])) = centers.split_at_checked(selected) {
                left_center = *lc;
                right_center = *rc;
            }
            let mut left_count = C::ZERO;
            let mut right_count = C::ZERO;
            if let Some((_, [ln, rn, ..])) = counts.split_at_checked(selected) {
                left_count = *ln;
                right_count = *rn;
            }
            let combined = match C::add::<O>(left_count, right_count) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let left_w = left_count.to_u64() as i128;
            let right_w = right_count.to_u64() as i128;
            // Divide by `left_w + right_w`, not `combined.value`, so count saturation keeps the
            // merged center in `left_center..=right_center` (`< 2^48` each, `|weighted| < 2^113`).
            let Some(weight) = Positive::<i128>::new(left_w + right_w) else {
                return Err(Error::InvalidConfiguration);
            };
            let weighted = (left_center as i128) * left_w + (right_center as i128) * right_w;
            let merged_center = divide_nearest_i128(weighted, weight) as i64;
            if let Some((_, [center_slot, center_tail @ ..])) = centers.split_at_mut_checked(selected)
            {
                *center_slot = merged_center;
                shift_left_fill(center_tail, 0);
            }
            if let Some((_, [count_slot, count_tail @ ..])) = counts.split_at_mut_checked(selected) {
                *count_slot = combined.value;
                shift_left_fill(count_tail, C::ZERO);
            }
            self.occupied -= 1;
            Ok(combined.saturated)
        }

        #[allow(clippy::question_mark)]
        c0nst fn prepare_word(
            &self,
            sample: S,
        ) -> Result<CentroidHistogramDelta<CAPACITY, C, S>, Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] SampleWord,
        {
            let mut next = *self;
            // `|sample.to_i64()| <= 2^32 - 1`, so `<< 16` stays below `2^48` in `i64`.
            let saturated = match next.add_weighted(sample.to_i64() << 16, C::ONE) {
                Ok(flag) => flag,
                Err(error) => return Err(error),
            };
            next.extrema = Some(match next.extrema {
                Some((minimum, maximum)) => (
                    if sample.at_or_above(minimum) {
                        minimum
                    } else {
                        sample
                    },
                    if maximum.at_or_above(sample) {
                        maximum
                    } else {
                        sample
                    },
                ),
                None => (sample, sample),
            });
            next.quality = Quality::from_flags(
                next.quality.is_approximate(),
                self.quality.is_saturated() || saturated,
            );
            Ok(next.as_delta())
        }

        #[allow(clippy::question_mark)]
        c0nst fn prepare_merge_word(
            &self,
            newer: &Self,
        ) -> Result<CentroidHistogramDelta<CAPACITY, C, S>, Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] SampleWord,
        {
            let (Some((newer_centers, _)), Some((newer_counts, _))) = (
                newer.centers_q16.split_at_checked(newer.occupied),
                newer.counts.split_at_checked(newer.occupied),
            ) else {
                return Err(Error::InvalidConfiguration);
            };
            let mut next = *self;
            next.quality = Quality::from_flags(
                self.quality.is_approximate() || newer.quality.is_approximate(),
                self.quality.is_saturated(),
            );
            let mut saturated = self.quality.is_saturated() || newer.quality.is_saturated();
            let mut c_rest = newer_centers;
            let mut n_rest = newer_counts;
            while let ([center_q16, c_tail @ ..], [count, n_tail @ ..]) = (c_rest, n_rest) {
                let step_saturated = match next.add_weighted(*center_q16, *count) {
                    Ok(flag) => flag,
                    Err(error) => return Err(error),
                };
                saturated |= step_saturated;
                c_rest = c_tail;
                n_rest = n_tail;
            }
            next.extrema = match (self.extrema, newer.extrema) {
                (Some((left_min, left_max)), Some((right_min, right_max))) => Some((
                    if right_min.at_or_above(left_min) {
                        left_min
                    } else {
                        right_min
                    },
                    if left_max.at_or_above(right_max) {
                        left_max
                    } else {
                        right_max
                    },
                )),
                (Some(left), None) => Some(left),
                (None, right) => right,
            };
            next.quality = Quality::from_flags(next.quality.is_approximate(), saturated);
            Ok(next.as_delta())
        }
    }

    c0nst impl<
        const CAPACITY: usize,
        O: [c0nst] OverflowPolicy,
        C: [c0nst] CounterWord,
        S: [c0nst] SampleWord,
    > Slot<S> for CentroidHistogram<CAPACITY, O, C, S>
    {
        type Delta = CentroidHistogramDelta<CAPACITY, C, S>;
        type Snapshot<'a>
            = CentroidHistogramSnapshot<'a, C, S>
        where
            Self: 'a;

        fn prepare(&self, sample: S) -> Result<Self::Delta, Error> {
            self.prepare_word(sample)
        }

        fn commit(&mut self, delta: Self::Delta) {
            self.commit_delta(delta);
        }

        fn snapshot(&self) -> Self::Snapshot<'_> {
            CentroidHistogram::snapshot(self)
        }

        fn reset(&mut self) {
            CentroidHistogram::reset(self);
        }
    }

    c0nst impl<
        const CAPACITY: usize,
        O: [c0nst] OverflowPolicy,
        C: [c0nst] CounterWord,
        S: [c0nst] SampleWord,
    > MergeSlot<S> for CentroidHistogram<CAPACITY, O, C, S>
    {
        type MergeDelta = CentroidHistogramDelta<CAPACITY, C, S>;

        fn prepare_merge(&self, newer: &Self) -> Result<Self::MergeDelta, Error> {
            self.prepare_merge_word(newer)
        }

        fn commit_merge(&mut self, delta: Self::MergeDelta) {
            self.commit_delta(delta);
        }
    }
}

#[cfg(test)]
mod tests {
    use core::mem::size_of;
    use core::num::NonZeroU32;

    use const_fixed::types::extra::{U8, U16, U24};
    use const_fixed::{FixedI16, FixedI32, FixedU32};

    use super::{Centroid, CentroidHistogram, CentroidHistogramSnapshot, MergeSlot, Slot};
    use crate::distribution::Quantile;
    use crate::policy::{Checked, Saturating};
    use crate::sample::SampleWord;
    use crate::{Error, Quality};

    fn value<S: SampleWord>(raw: i128) -> S {
        S::try_from_i64(i64::try_from(raw).expect("i64")).expect("in word")
    }

    fn raw<S: SampleWord>(sample: S) -> i128 {
        i128::from(sample.to_i64())
    }

    fn stream(lo: i128, hi: i128, length: usize, seed: u64) -> Vec<i128> {
        let mut state = seed;
        let span = (hi - lo) as u128 + 1;
        (0..length)
            .map(|index| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                match index % 11 {
                    0 => lo,
                    1 => hi,
                    2..=4 => lo + ((u128::from(state >> 11) % span) as i128) / 64,
                    _ => lo + (u128::from(state >> 11) % span) as i128,
                }
            })
            .collect()
    }

    #[derive(Clone)]
    struct CentroidModel {
        capacity: usize,
        centers: Vec<(i128, u32)>,
        minimum: Option<i128>,
        maximum: Option<i128>,
        compressed: bool,
    }

    fn divide_nearest_away(numerator: i128, denominator: i128) -> i128 {
        let quotient = numerator / denominator;
        let remainder = numerator % denominator;
        if remainder == 0 || remainder.abs() * 2 < denominator {
            quotient
        } else if numerator >= 0 {
            quotient + 1
        } else {
            quotient - 1
        }
    }

    impl CentroidModel {
        fn new(capacity: usize) -> Self {
            Self {
                capacity,
                centers: Vec::new(),
                minimum: None,
                maximum: None,
                compressed: false,
            }
        }

        fn add(&mut self, center: i128, count: u32) {
            if let Some(existing) = self.centers.iter_mut().find(|(c, _)| *c == center) {
                existing.1 += count;
                return;
            }
            if self.centers.len() == self.capacity {
                let index = (0..self.centers.len() - 1)
                    .min_by_key(|&i| (self.centers[i + 1].0 - self.centers[i].0, i))
                    .expect("at least two");
                let (a, b) = (self.centers[index], self.centers[index + 1]);
                let total = a.1 + b.1;
                let weighted = a.0 * i128::from(a.1) + b.0 * i128::from(b.1);
                self.centers[index] = (divide_nearest_away(weighted, i128::from(total)), total);
                self.centers.remove(index + 1);
                self.compressed = true;
                if let Some(existing) = self.centers.iter_mut().find(|(c, _)| *c == center) {
                    existing.1 += count;
                    return;
                }
            }
            let at = self
                .centers
                .iter()
                .position(|(c, _)| *c >= center)
                .unwrap_or(self.centers.len());
            self.centers.insert(at, (center, count));
        }

        fn update(&mut self, x: i128) {
            self.add(x << 16, 1);
            self.minimum = Some(self.minimum.map_or(x, |m| m.min(x)));
            self.maximum = Some(self.maximum.map_or(x, |m| m.max(x)));
        }

        fn merge(&mut self, newer: &Self) {
            for &(center, count) in &newer.centers {
                self.add(center, count);
            }
            self.compressed |= newer.compressed;
            for x in [newer.minimum, newer.maximum].into_iter().flatten() {
                self.minimum = Some(self.minimum.map_or(x, |m| m.min(x)));
                self.maximum = Some(self.maximum.map_or(x, |m| m.max(x)));
            }
        }
    }

    fn assert_centroids<const N: usize, S: SampleWord>(
        histogram: &CentroidHistogram<N, Checked, u32, S>,
        model: &CentroidModel,
    ) {
        let snapshot = histogram.snapshot();
        assert_eq!(snapshot.occupancy().occupied, model.centers.len());
        assert_eq!(snapshot.occupancy().slots, N);
        let found: Vec<(i128, u32)> = (0..snapshot.occupied)
            .map(|i| {
                let c = snapshot
                    .centroid(i)
                    .expect("unsaturated")
                    .expect("occupied");
                (i128::from(c.center_q16), c.count.get())
            })
            .collect();
        assert_eq!(found, model.centers);
        assert!(found.windows(2).all(|w| w[0].0 < w[1].0));
        assert_eq!(snapshot.centroid(snapshot.occupied), Ok(None));
        assert_eq!(snapshot.minimum.map(raw), model.minimum);
        assert_eq!(snapshot.maximum.map(raw), model.maximum);
        let expected = if model.compressed {
            Quality::Approximate
        } else {
            Quality::Complete
        };
        assert_eq!(snapshot.quality, expected);
        assert_eq!(
            snapshot.samples,
            model.centers.iter().map(|(_, n)| n).sum::<u32>()
        );
    }

    fn centroids_every_case<S: SampleWord>() {
        let (lo, hi) = (raw(S::MIN), raw(S::MAX));
        for seed in [5, 23, 99] {
            let samples = stream(lo, hi, 300, seed);
            let mut histogram = CentroidHistogram::<6, Checked, u32, S>::new();
            let mut model = CentroidModel::new(6);
            for &x in &samples {
                histogram.update(value(x)).expect("update");
                model.update(x);
                assert_centroids(&histogram, &model);
            }
            assert!(model.compressed);

            let (first, second) = samples.split_at(samples.len() / 3);
            let mut left = CentroidHistogram::<6, Checked, u32, S>::new();
            let mut right = CentroidHistogram::<6, Checked, u32, S>::new();
            let (mut left_model, mut right_model) = (CentroidModel::new(6), CentroidModel::new(6));
            for &x in first {
                left.update(value(x)).expect("update");
                left_model.update(x);
            }
            for &x in second {
                right.update(value(x)).expect("update");
                right_model.update(x);
            }
            left.merge(&right).expect("merge");
            left_model.merge(&right_model);
            assert_centroids(&left, &left_model);
        }

        let mut exact = CentroidHistogram::<4, Checked, u32, S>::new();
        let mut model = CentroidModel::new(4);
        for x in [hi, lo, hi, lo, hi] {
            exact.update(value(x)).expect("update");
            model.update(x);
        }
        assert_centroids(&exact, &model);
        assert_eq!(exact.snapshot().quality, Quality::Complete);
        let mode = exact
            .snapshot()
            .mode()
            .expect("unsaturated")
            .expect("non-empty");
        assert_eq!(
            (i128::from(mode.center_q16), mode.count.get()),
            (hi << 16, 3)
        );
    }

    #[test]
    fn integer_and_fixed_point_words_match_model_and_raw_bit_identity() {
        centroids_every_case::<i8>();
        centroids_every_case::<i16>();
        centroids_every_case::<i32>();
        centroids_every_case::<u8>();
        centroids_every_case::<u16>();
        centroids_every_case::<u32>();
        centroids_every_case::<FixedI16<U8>>();
        centroids_every_case::<FixedI32<U16>>();
        centroids_every_case::<FixedU32<U24>>();

        let samples = stream(i128::from(i32::MIN), i128::from(i32::MAX), 120, 7);
        let mut integer = CentroidHistogram::<5, Checked, u32, i32>::new();
        let mut fixed = CentroidHistogram::<5, Checked, u32, FixedI32<U16>>::new();
        for &x in &samples {
            let bits = i32::try_from(x).expect("i32");
            integer.update(bits).expect("int");
            fixed.update(FixedI32::from_bits(bits)).expect("fixed");
        }
        for idx in 0..integer.snapshot().occupied {
            assert_eq!(
                integer.snapshot().centroid(idx),
                fixed.snapshot().centroid(idx)
            );
        }
    }

    #[test]
    fn mode_quantile_overflow_and_saturation_refuse_corrupted_counts() {
        let mut empty = CentroidHistogram::<3, Checked, u32, i16>::new();
        assert_eq!(empty, CentroidHistogram::default());
        assert_eq!(empty.snapshot().mode(), Ok(None));
        let median = Quantile::new(1, 2).expect("median");
        assert_eq!(empty.snapshot().quantile(median), Ok(None));

        for sample in [30_i16, 10, 20, 20, 10] {
            empty.update(sample).expect("update");
        }
        let snap = empty.snapshot();
        assert_eq!(
            snap.mode(),
            Ok(Some(Centroid {
                center_q16: 10 << 16,
                count: NonZeroU32::new(2).unwrap(),
            }))
        );
        assert_eq!(
            snap.quantile(Quantile::new(0, 1).unwrap())
                .unwrap()
                .map(|c| c.center_q16),
            Some(10 << 16)
        );
        assert_eq!(
            snap.quantile(median).unwrap().map(|c| c.center_q16),
            Some(20 << 16)
        );
        assert_eq!(
            snap.quantile(Quantile::new(1, 1).unwrap())
                .unwrap()
                .map(|c| c.center_q16),
            Some(30 << 16)
        );

        let mut checked = CentroidHistogram::<3, Checked, u32, i16>::new();
        checked.centers_q16[0] = 0;
        checked.counts[0] = u32::MAX;
        checked.occupied = 1;
        checked.samples = u32::MAX;
        checked.extrema = Some((0, 0));
        let before = checked;
        assert_eq!(checked.update(0), Err(Error::Overflow));
        assert_eq!(checked, before);

        let mut other = CentroidHistogram::<3, Checked, u32, i16>::new();
        other.update(1).expect("one");
        assert_eq!(checked.merge(&other), Err(Error::Overflow));
        assert_eq!(checked, before);

        // Checked duplicate overflow and checked compress overflow when `samples` had headroom.
        let mut dup_overflow = CentroidHistogram::<3, Checked, u8, i16>::new();
        dup_overflow.centers_q16[0] = 0;
        dup_overflow.counts[0] = u8::MAX;
        dup_overflow.occupied = 1;
        dup_overflow.samples = 10;
        let before_dup = dup_overflow;
        assert_eq!(dup_overflow.update(0), Err(Error::Overflow));
        assert_eq!(dup_overflow, before_dup);

        let mut comp_overflow = CentroidHistogram::<3, Checked, u8, i16>::new();
        comp_overflow.centers_q16 = [0, 1 << 16, 10 << 16];
        comp_overflow.counts = [200, 100, 1];
        comp_overflow.occupied = 3;
        comp_overflow.samples = 10;
        let before_comp = comp_overflow;
        assert_eq!(comp_overflow.update(20), Err(Error::Overflow));
        assert_eq!(comp_overflow, before_comp);

        // Closest pair `(0, 2)` compresses to midpoint `1`, colliding with incoming `1` so it coalesces in place.
        let mut coalesced = CentroidHistogram::<3, Checked, u32, i16>::new();
        for sample in [0_i16, 2, 10, 10, 10] {
            coalesced.update(sample).expect("seed");
        }
        let mut via_merge = coalesced;
        coalesced.update(1).expect("coalesce after compress");
        let mut rhs = CentroidHistogram::<3, Checked, u32, i16>::new();
        rhs.update(1).expect("rhs");
        via_merge.merge(&rhs).expect("coalesce in merge");
        assert_eq!(coalesced, via_merge);
        let coal_snap = coalesced.snapshot();
        assert_eq!(coal_snap.occupied, 2);
        assert_eq!(
            (
                coal_snap.centroid(0).unwrap(),
                coal_snap.centroid(1).unwrap()
            ),
            (
                Some(Centroid {
                    center_q16: 1 << 16,
                    count: NonZeroU32::new(3).unwrap(),
                }),
                Some(Centroid {
                    center_q16: 10 << 16,
                    count: NonZeroU32::new(3).unwrap(),
                }),
            )
        );
        assert_eq!(
            coal_snap.mode(),
            Ok(Some(Centroid {
                center_q16: 1 << 16,
                count: NonZeroU32::new(3).unwrap(),
            }))
        );
        let mut coal_model = CentroidModel::new(3);
        for s in [0, 2, 10, 10, 10, 1] {
            coal_model.update(s);
        }
        assert_centroids(&coalesced, &coal_model);

        let mut coal_overflow = CentroidHistogram::<3, Checked, u8, i16>::new();
        coal_overflow.centers_q16 = [0, 2 << 16, 10 << 16];
        coal_overflow.counts = [127, 127, 1];
        coal_overflow.occupied = 3;
        coal_overflow.samples = 10;
        let mut two_ones = CentroidHistogram::<3, Checked, u8, i16>::new();
        two_ones.update(1).expect("first");
        two_ones.update(1).expect("second");
        let before_coal = coal_overflow;
        assert_eq!(coal_overflow.merge(&two_ones), Err(Error::Overflow));
        assert_eq!(coal_overflow, before_coal);

        let mut saturating = CentroidHistogram::<3, Saturating, u8, i16>::new();
        for (sample, repeats) in [(100_i16, 150), (101, 150), (110, 1), (200, 1)] {
            for _ in 0..repeats {
                saturating.update(sample).expect("saturating update");
            }
        }
        let sat_snap = saturating.snapshot();
        assert_eq!(sat_snap.quality, Quality::ApproximateSaturated);
        assert_eq!((sat_snap.minimum, sat_snap.maximum), (Some(100), Some(200)));
        assert_eq!(saturating.centers_q16[0], (100 << 16) + (1 << 15));
        assert!(
            saturating.centers_q16[..sat_snap.occupied]
                .windows(2)
                .all(|pair| pair[0] <= pair[1])
        );
        assert_eq!(sat_snap.centroid(0), Err(Error::Overflow));
        assert_eq!(sat_snap.mode(), Err(Error::Overflow));
        assert_eq!(sat_snap.quantile(median), Err(Error::Overflow));
    }

    #[test]
    fn layout_slot_merge_empty_and_defensive_invariants() {
        assert!(
            size_of::<CentroidHistogram<16, Checked, u8, i16>>()
                < size_of::<CentroidHistogram<16, Checked, u16, i16>>()
                && size_of::<CentroidHistogram<16, Checked, u16, i16>>()
                    < size_of::<CentroidHistogram<16, Checked, u32, i16>>()
                && size_of::<CentroidHistogram<16, Checked, u32, i16>>()
                    < size_of::<CentroidHistogram<16, Checked, u64, i16>>()
        );

        let mut empty = CentroidHistogram::<3, Checked, u32, i16>::new();
        let mut left = empty;
        let d = Slot::prepare(&left, 5).expect("prepare");
        Slot::commit(&mut left, d);
        let md = MergeSlot::prepare_merge(&left, &empty).expect("merge empty newer");
        MergeSlot::commit_merge(&mut left, md);
        assert_eq!(Slot::snapshot(&left).minimum, Some(5));

        let mut from_empty = empty;
        from_empty.merge(&left).expect("merge into empty");
        assert_eq!(from_empty, left);
        Slot::reset(&mut from_empty);
        assert_eq!(from_empty, empty);

        assert_eq!(left.add_weighted(0, 0), Ok(false));

        let mut bad = empty;
        bad.occupied = 4;
        assert_eq!(bad.update(1), Err(Error::InvalidConfiguration));
        assert_eq!(empty.merge(&bad), Err(Error::InvalidConfiguration));

        let mut one_only = empty;
        one_only.occupied = 1;
        assert_eq!(
            one_only.compress_closest(),
            Err(Error::InvalidConfiguration)
        );
        one_only.occupied = 4;
        assert_eq!(
            one_only.compress_closest(),
            Err(Error::InvalidConfiguration)
        );

        let mut zero_weights = empty;
        zero_weights.occupied = 2;
        assert_eq!(
            zero_weights.compress_closest(),
            Err(Error::InvalidConfiguration)
        );

        // Corrupt snapshot guards in `centroid_unchecked`, `mode`, and `quantile`.
        let short_centers = CentroidHistogramSnapshot::<u32, i16> {
            centers_q16: &[10],
            counts: &[1, 1],
            occupied: 2,
            samples: 2,
            minimum: Some(0),
            maximum: Some(0),
            quality: Quality::Complete,
        };
        assert_eq!(short_centers.centroid(1), Ok(None));
        assert_eq!(short_centers.mode(), Err(Error::ViewContractViolation));
        assert_eq!(
            short_centers.quantile(Quantile::new(1, 2).unwrap()),
            Err(Error::ViewContractViolation)
        );

        let short_counts = CentroidHistogramSnapshot::<u32, i16> {
            centers_q16: &[10, 20],
            counts: &[1],
            occupied: 2,
            samples: 2,
            minimum: Some(0),
            maximum: Some(0),
            quality: Quality::Complete,
        };
        assert_eq!(short_counts.centroid(1), Ok(None));

        let zero_count = CentroidHistogramSnapshot::<u32, i16> {
            centers_q16: &[10],
            counts: &[0],
            occupied: 1,
            samples: 1,
            minimum: Some(0),
            maximum: Some(0),
            quality: Quality::Complete,
        };
        assert_eq!(zero_count.centroid(0), Ok(None));

        let overflow_sum = CentroidHistogramSnapshot::<u8, i16> {
            centers_q16: &[10, 20],
            counts: &[200, 100],
            occupied: 2,
            samples: 250,
            minimum: Some(0),
            maximum: Some(0),
            quality: Quality::Complete,
        };
        assert_eq!(
            overflow_sum.quantile(Quantile::new(1, 2).unwrap()),
            Err(Error::ViewContractViolation)
        );

        let mismatch_sum = CentroidHistogramSnapshot::<u32, i16> {
            centers_q16: &[10],
            counts: &[2],
            occupied: 1,
            samples: 3,
            minimum: Some(0),
            maximum: Some(0),
            quality: Quality::Complete,
        };
        assert_eq!(
            mismatch_sum.quantile(Quantile::new(1, 2).unwrap()),
            Err(Error::ViewContractViolation)
        );

        struct NonCopyPolicy;
        #[derive(Clone)]
        struct CloneOnly;
        fn assert_copy_clone<T: Copy + Clone>() {}
        fn assert_clone<T: Clone>() {}
        assert_copy_clone::<CentroidHistogram<4, NonCopyPolicy, u32, i16>>();
        assert_clone::<CentroidHistogram<4, NonCopyPolicy, CloneOnly, CloneOnly>>();
        let mut hist = CentroidHistogram::<3, Checked, u32, i16>::new();
        for sample in [-5_i16, 4, 12, 20] {
            hist.update(sample).unwrap();
        }
        assert_eq!(Clone::clone(&hist), hist);
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_centroid_histogram_evaluates_at_compile_time() {
        const MODE: Centroid<u16> = {
            let mut h = CentroidHistogram::<3, Checked, u16, i16>::new();
            assert!(h.update(-20).is_ok());
            assert!(h.update(-10).is_ok());
            assert!(h.update(20).is_ok());
            assert!(h.update(20).is_ok());
            assert!(h.update(21).is_ok());
            let mut newer = CentroidHistogram::<3, Checked, u16, i16>::new();
            assert!(newer.update(20).is_ok());
            assert!(h.merge(&newer).is_ok());
            let snap = h.snapshot();
            let q = match Quantile::new(1, 2) {
                Ok(q) => q,
                Err(_) => panic!("valid"),
            };
            assert!(snap.quantile(q).is_ok());
            match snap.mode() {
                Ok(Some(mode)) => mode,
                _ => panic!("mode"),
            }
        };
        assert_eq!(MODE.count.get(), 3);
    }
}
