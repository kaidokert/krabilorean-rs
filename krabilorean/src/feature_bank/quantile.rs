//! Division-free complete-domain rank sketches with exact bucket counts.

use core::marker::PhantomData;
use core::mem::size_of;

use crate::distribution::{
    Bucket, BucketView, ExactBucketView, ExactDistributionQueries, Quantile, QuantileBounds,
    ValueBounds,
};
use crate::metadata::Complexity;
use crate::personality::PersonalityWord;
use crate::policy::CounterWord;
use crate::sealed::Internal;
use crate::{Error, Quality};

#[inline(always)]
const fn opt_overflow<T: Copy>(value: Option<T>) -> Result<T, Error> {
    match value {
        Some(value) => Ok(value),
        None => Err(Error::Overflow),
    }
}

c0nst::c0nst! {
    /// Rank-sketch selection for a feature bank: [`NoQuantiles`] or [`Quantiles`].
    pub c0nst trait BankQuantiles: [c0nst] crate::sealed::BankQuantiles + Copy {
        /// Buckets per sketch, zero for [`NoQuantiles`].
        const BUCKETS: usize;
        /// Stored state of one history, zero-sized for [`NoQuantiles`].
        #[doc(hidden)]
        type Sketch<C: CounterWord, S: PersonalityWord>: Copy;

        #[doc(hidden)]
        #[allow(private_interfaces)]
        fn empty<C: [c0nst] CounterWord, S: [c0nst] PersonalityWord>(
            internal: Internal,
        ) -> Self::Sketch<C, S>;

        #[doc(hidden)]
        #[allow(private_interfaces)]
        fn update<C: [c0nst] CounterWord, S: [c0nst] PersonalityWord>(
            sketch: &mut Self::Sketch<C, S>,
            sample: S,
            internal: Internal,
        ) -> Result<(), Error>;

        #[doc(hidden)]
        #[allow(private_interfaces)]
        fn remove<C: [c0nst] CounterWord, S: [c0nst] PersonalityWord>(
            sketch: &mut Self::Sketch<C, S>,
            sample: S,
            internal: Internal,
        ) -> Result<(), Error>;
    }
}

/// Disabled rank-sketch selection with zero state.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NoQuantiles;

/// Enabled `BUCKETS`-bucket [`QuantileSketch`] selection (`BUCKETS` a power of two in `1..=2^S::BITS`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Quantiles<const BUCKETS: usize>;

c0nst::c0nst! {
    c0nst impl crate::sealed::BankQuantiles for NoQuantiles {}

    c0nst impl BankQuantiles for NoQuantiles {
        const BUCKETS: usize = 0;
        type Sketch<C: CounterWord, S: PersonalityWord> = ();

        #[inline(always)]
        fn empty<C: [c0nst] CounterWord, S: [c0nst] PersonalityWord>(_: Internal) {}

        #[inline(always)]
        fn update<C: [c0nst] CounterWord, S: [c0nst] PersonalityWord>(
            _: &mut (),
            _: S,
            _: Internal,
        ) -> Result<(), Error> {
            Ok(())
        }

        #[inline(always)]
        fn remove<C: [c0nst] CounterWord, S: [c0nst] PersonalityWord>(
            _: &mut (),
            _: S,
            _: Internal,
        ) -> Result<(), Error> {
            Ok(())
        }
    }

    c0nst impl<const BUCKETS: usize> crate::sealed::BankQuantiles for Quantiles<BUCKETS> {}

    c0nst impl<const BUCKETS: usize> BankQuantiles for Quantiles<BUCKETS> {
        const BUCKETS: usize = BUCKETS;
        type Sketch<C: CounterWord, S: PersonalityWord> = QuantileSketch<BUCKETS, C, S>;

        #[inline(always)]
        fn empty<C: [c0nst] CounterWord, S: [c0nst] PersonalityWord>(
            _: Internal,
        ) -> QuantileSketch<BUCKETS, C, S> {
            const {
                assert!(
                    BUCKETS >= 1,
                    "Quantiles needs BUCKETS >= 1; use NoQuantiles"
                )
            };
            QuantileSketch::new()
        }

        #[inline(always)]
        fn update<C: [c0nst] CounterWord, S: [c0nst] PersonalityWord>(
            sketch: &mut QuantileSketch<BUCKETS, C, S>,
            sample: S,
            _: Internal,
        ) -> Result<(), Error> {
            sketch.update(sample)
        }

        #[inline(always)]
        fn remove<C: [c0nst] CounterWord, S: [c0nst] PersonalityWord>(
            sketch: &mut QuantileSketch<BUCKETS, C, S>,
            sample: S,
            _: Internal,
        ) -> Result<(), Error> {
            sketch.remove(sample)
        }
    }
}

/// Rank-containing bucket plus its approximate midpoint estimate in sample word `S`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QuantileEstimate<C, S: PersonalityWord> {
    /// Zero-based nearest-rank position.
    pub rank: C,
    /// Exact inclusive bounds containing the requested rank.
    pub values: ValueBounds<S>,
    /// Midpoint of `values`, truncated toward zero.
    pub midpoint: S,
    /// Maximum absolute distance from `midpoint` to either bound.
    pub maximum_midpoint_error: S::Distance,
    /// Approximation annotation for the midpoint.
    pub quality: Quality,
}

const _: () = {
    assert!(
        size_of::<Option<QuantileEstimate<u32, i16>>>() == size_of::<QuantileEstimate<u32, i16>>()
    );
    assert!(
        size_of::<Result<Option<QuantileEstimate<u32, i16>>, Error>>()
            == size_of::<QuantileEstimate<u32, i16>>()
    );
};

/// Static dimensions and bounded work for a rank sketch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QuantileSketchRequirements {
    /// Equal-width bucket count.
    pub buckets: usize,
    /// Counter word name (`"u8"`, `"u16"`, `"u32"`, or `"u64"`).
    pub counter: &'static str,
    /// Exact values represented by every bucket (`2^S::BITS / BUCKETS`, or `0` when disabled).
    pub bucket_width: u64,
    /// Bytes retained by the sketch.
    pub state_bytes: usize,
    /// Classification, add, and removal work.
    pub update: Complexity,
    /// Merge and rank-query work.
    pub merge_and_query: Complexity,
}

/// Equal-width rank sketch over `S` (`BUCKETS` zero or a power of two in `1..=2^S::BITS`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QuantileSketch<const BUCKETS: usize, C, S> {
    counts: [C; BUCKETS],
    samples: C,
    word: PhantomData<fn() -> S>,
}

impl<const BUCKETS: usize, C: CounterWord, S: PersonalityWord> Default
    for QuantileSketch<BUCKETS, C, S>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const BUCKETS: usize, C: CounterWord, S: PersonalityWord> QuantileSketch<BUCKETS, C, S> {
    /// Creates an empty validated sketch.
    pub const fn new() -> Self {
        const {
            assert!(
                BUCKETS == 0 || buckets_are_valid::<BUCKETS, S>(),
                "BUCKETS must be 0 or a power of two no larger than 2^S::BITS"
            )
        };
        Self {
            counts: [C::ZERO; BUCKETS],
            samples: C::ZERO,
            word: PhantomData,
        }
    }

    /// Returns the equal integer width of every bucket (`2^S::BITS / BUCKETS`, or `0` when disabled).
    pub const fn bucket_width(&self) -> u64 {
        if BUCKETS == 0 {
            0
        } else {
            (1_u64 << S::BITS) / BUCKETS as u64
        }
    }

    /// Clears all counts.
    pub const fn reset(&mut self) {
        self.counts = [C::ZERO; BUCKETS];
        self.samples = C::ZERO;
    }

    /// Borrows exact ordered buckets.
    pub const fn snapshot(&self) -> QuantileSketchSnapshot<'_, BUCKETS, C, S> {
        QuantileSketchSnapshot {
            counts: &self.counts,
            samples: self.samples,
            word: PhantomData,
        }
    }

    /// Returns static storage and bounded-work dimensions.
    pub const fn requirements(&self) -> QuantileSketchRequirements {
        QuantileSketchRequirements {
            buckets: BUCKETS,
            counter: C::NAME,
            bucket_width: self.bucket_width(),
            state_bytes: size_of::<Self>(),
            update: Complexity::Constant,
            merge_and_query: Complexity::LinearInCapacity,
        }
    }
}

c0nst::c0nst! {
    impl<const BUCKETS: usize, C: CounterWord, S: PersonalityWord> QuantileSketch<BUCKETS, C, S> {
        /// Adds one sample transactionally.
        pub c0nst fn update(&mut self, sample: S) -> Result<(), Error>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] PersonalityWord,
        {
            if BUCKETS == 0 {
                return Ok(());
            }
            let index = valid_bucket_index::<BUCKETS, S>(sample);
            let samples = const_try!(opt_overflow(self.samples.checked_add(C::ONE)));
            // `BUCKETS` is a nonzero power of two and `index < BUCKETS`, so masking is a no-op
            // that lets the compiler elide the bounds check even while `BUCKETS == 0` is valid.
            let count = &mut self.counts[index & BUCKETS.wrapping_sub(1)];
            *count = const_try!(opt_overflow(count.checked_add(C::ONE)));
            self.samples = samples;
            Ok(())
        }

        /// Removes one sample transactionally.
        pub c0nst fn remove(&mut self, sample: S) -> Result<(), Error>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] PersonalityWord,
        {
            if BUCKETS == 0 {
                return Ok(());
            }
            let index = valid_bucket_index::<BUCKETS, S>(sample);
            let Some(samples) = self.samples.checked_sub(C::ONE) else {
                return Err(Error::ViewContractViolation);
            };
            let count = &mut self.counts[index & BUCKETS.wrapping_sub(1)];
            let Some(next) = count.checked_sub(C::ONE) else {
                return Err(Error::ViewContractViolation);
            };
            *count = next;
            self.samples = samples;
            Ok(())
        }

        /// Applies optional eviction followed by insertion as one transaction.
        pub c0nst fn evict_and_update(
            &mut self,
            outgoing: Option<S>,
            incoming: S,
        ) -> Result<(), Error>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] PersonalityWord,
        {
            let Some(outgoing) = outgoing else {
                return self.update(incoming);
            };
            if BUCKETS == 0 {
                return Ok(());
            }
            if self.samples.to_u64() == 0 {
                return Err(Error::ViewContractViolation);
            }
            let mask = BUCKETS.wrapping_sub(1);
            let out_index = valid_bucket_index::<BUCKETS, S>(outgoing) & mask;
            let in_index = valid_bucket_index::<BUCKETS, S>(incoming) & mask;
            let Some(decremented) = self.counts[out_index].checked_sub(C::ONE) else {
                return Err(Error::ViewContractViolation);
            };
            if out_index != in_index {
                let incremented =
                    const_try!(opt_overflow(self.counts[in_index].checked_add(C::ONE)));
                self.counts[out_index] = decremented;
                self.counts[in_index] = incremented;
            }
            Ok(())
        }

        /// Concatenates exact counts from a newer sketch transactionally.
        pub c0nst fn merge(&mut self, newer: &Self) -> Result<(), Error>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] PersonalityWord,
        {
            if BUCKETS == 0 {
                return Ok(());
            }
            let mut prospective = *self;
            let samples = const_try!(opt_overflow(prospective.samples.checked_add(newer.samples)));
            let mut index = 0_usize;
            while index < BUCKETS {
                prospective.counts[index] = const_try!(opt_overflow(
                    prospective.counts[index].checked_add(newer.counts[index]),
                ));
                index += 1;
            }
            prospective.samples = samples;
            *self = prospective;
            Ok(())
        }
    }
}

/// Borrowed complete-domain rank sketch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QuantileSketchSnapshot<'a, const BUCKETS: usize, C, S> {
    counts: &'a [C; BUCKETS],
    samples: C,
    word: PhantomData<fn() -> S>,
}

c0nst::c0nst! {
    impl<const BUCKETS: usize, C: CounterWord, S: PersonalityWord>
        QuantileSketchSnapshot<'_, BUCKETS, C, S>
    {
        /// Returns exact rank containment plus the approximate bucket midpoint.
        pub c0nst fn estimate(
            &self,
            quantile: Quantile,
        ) -> Result<Option<QuantileEstimate<C, S>>, Error>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] PersonalityWord,
        {
            let Some(QuantileBounds { rank, values }) = const_try!(self.quantile_bounds(quantile))
            else {
                return Ok(None);
            };
            // `i64::midpoint` lies inside `values`, so it fits `S::RAW_MIN..=S::RAW_MAX`.
            let midpoint = <S as crate::sealed::SampleWord>::from_raw_i64(
                values.lower().to_i64().midpoint(values.upper().to_i64()),
                Internal::new(),
            );
            let lo_err = midpoint.distance(values.lower());
            let hi_err = values.upper().distance(midpoint);
            let maximum_midpoint_error = if S::distance_to_u32(hi_err) > S::distance_to_u32(lo_err)
            {
                hi_err
            } else {
                lo_err
            };
            Ok(Some(QuantileEstimate {
                rank,
                values,
                midpoint,
                maximum_midpoint_error,
                quality: Quality::Approximate,
            }))
        }
    }

    c0nst impl<const BUCKETS: usize, C: CounterWord, S: [c0nst] PersonalityWord> BucketView<C, S>
        for QuantileSketchSnapshot<'_, BUCKETS, C, S>
    {
        fn bucket_slots(&self) -> usize {
            BUCKETS
        }

        fn bucket(&self, index: usize) -> Option<Bucket<C, S>> {
            if index >= BUCKETS {
                return None;
            }
            Some(Bucket {
                values: valid_bucket_bounds::<BUCKETS, S>(index),
                count: self.counts[index],
            })
        }

        fn samples(&self) -> C {
            if BUCKETS == 0 { C::ZERO } else { self.samples }
        }

        fn quality(&self) -> Quality {
            Quality::Complete
        }
    }

    c0nst impl<const BUCKETS: usize, C: CounterWord, S: PersonalityWord>
        crate::sealed::ExactBucketView for QuantileSketchSnapshot<'_, BUCKETS, C, S>
    {
    }

    c0nst impl<const BUCKETS: usize, C: CounterWord, S: [c0nst] PersonalityWord>
        ExactBucketView<C, S> for QuantileSketchSnapshot<'_, BUCKETS, C, S>
    {
    }
}

/// Returns whether `BUCKETS` is a power of two in `1..=2^S::BITS`.
pub const fn buckets_are_valid<const BUCKETS: usize, S: PersonalityWord>() -> bool {
    BUCKETS > 0 && BUCKETS as u64 <= 1_u64 << S::BITS && BUCKETS.is_power_of_two()
}

c0nst::c0nst! {
    /// Returns the bucket containing one sample.
    pub c0nst fn bucket_index<const BUCKETS: usize, S: [c0nst] PersonalityWord>(
        sample: S,
    ) -> Result<usize, Error> {
        if !buckets_are_valid::<BUCKETS, S>() {
            return Err(Error::InvalidConfiguration);
        }
        Ok(valid_bucket_index::<BUCKETS, S>(sample))
    }

    c0nst fn valid_bucket_index<const BUCKETS: usize, S: [c0nst] PersonalityWord>(
        sample: S,
    ) -> usize {
        let biased = S::distance_to_u32(sample.distance(S::MIN));
        // `BUCKETS <= 2^S::BITS`, so the shift is in `0..=S::BITS`; `unbounded_shr(32)` maps
        // every 32-bit sample into bucket `0` for `BUCKETS == 1`.
        let shift = S::BITS - BUCKETS.trailing_zeros();
        biased.unbounded_shr(shift) as usize
    }

    /// Returns exact inclusive value bounds for one rank-sketch bucket.
    pub c0nst fn bucket_bounds<const BUCKETS: usize, S: [c0nst] PersonalityWord>(
        index: usize,
    ) -> Option<ValueBounds<S>> {
        if !buckets_are_valid::<BUCKETS, S>() || index >= BUCKETS {
            return None;
        }
        Some(valid_bucket_bounds::<BUCKETS, S>(index))
    }

    c0nst fn valid_bucket_bounds<const BUCKETS: usize, S: [c0nst] PersonalityWord>(
        index: usize,
    ) -> ValueBounds<S> {
        // `BUCKETS` divides `2^S::BITS <= 2^32`, so `lower_biased <= upper_biased < 2^S::BITS`.
        let width = (1_u64 << S::BITS) / BUCKETS as u64;
        let lower_biased = (index as u64) * width;
        let upper_biased = lower_biased + (width - 1);
        let min = S::MIN.to_i64();
        let token = Internal::new();
        let lower =
            <S as crate::sealed::SampleWord>::from_raw_i64(min + lower_biased as i64, token);
        let upper =
            <S as crate::sealed::SampleWord>::from_raw_i64(min + upper_biased as i64, token);
        ValueBounds::from_ordered(lower, upper)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantile_sketch_tracks_exact_ranks_evictions_merges_and_all_six_words() {
        fn check_word<S: PersonalityWord>() {
            assert_eq!(
                bucket_index::<0, S>(S::ZERO),
                Err(Error::InvalidConfiguration)
            );
            assert_eq!(
                bucket_index::<3, S>(S::ZERO),
                Err(Error::InvalidConfiguration)
            );
            assert_eq!(bucket_bounds::<0, S>(0), None);
            assert_eq!(bucket_bounds::<4, S>(4), None);

            // Single-bucket sketch exercises the `shift == S::BITS` (`unbounded_shr(32)` for 32-bit).
            assert_eq!(bucket_index::<1, S>(S::MIN), Ok(0));
            assert_eq!(bucket_index::<1, S>(S::MAX), Ok(0));
            let single = bucket_bounds::<1, S>(0).unwrap();
            assert_eq!((single.lower(), single.upper()), (S::MIN, S::MAX));

            let mut sketch = QuantileSketch::<4, u8, S>::default();
            assert_eq!(sketch.bucket_width(), (1_u64 << S::BITS) / 4);
            let req = sketch.requirements();
            assert_eq!(req.buckets, 4);
            assert_eq!(req.counter, "u8");
            assert_eq!(req.bucket_width, sketch.bucket_width());
            assert_eq!(req.state_bytes, size_of_val(&sketch));
            assert_eq!(req.update, Complexity::Constant);
            assert_eq!(req.merge_and_query, Complexity::LinearInCapacity);

            assert_eq!(
                sketch.snapshot().estimate(Quantile::new(1, 2).unwrap()),
                Ok(None)
            );
            assert_eq!(sketch.snapshot().quality(), Quality::Complete);
            assert_eq!(sketch.snapshot().bucket(4), None);

            sketch.update(S::MIN).unwrap();
            sketch.update(S::MAX).unwrap();
            sketch.evict_and_update(Some(S::MIN), S::ZERO).unwrap();
            let med = sketch
                .snapshot()
                .estimate(Quantile::new(1, 2).unwrap())
                .unwrap()
                .unwrap();
            assert_eq!(med.quality, Quality::Approximate);
            assert!(med.values.lower() <= med.midpoint && med.midpoint <= med.values.upper());

            let mut other = QuantileSketch::<4, u8, S>::new();
            other.update(S::MIN).unwrap();
            sketch.merge(&other).unwrap();
            assert_eq!(sketch.snapshot().samples(), 3);

            // Single-value buckets (width 1) have equal lo/hi error (`0`).
            if S::BITS == 8 {
                let mut exact = QuantileSketch::<256, u8, S>::new();
                exact.update(S::ZERO).unwrap();
                let est = exact
                    .snapshot()
                    .estimate(Quantile::new(1, 2).unwrap())
                    .unwrap()
                    .unwrap();
                assert_eq!(est.midpoint, S::ZERO);
                assert_eq!(S::distance_to_u32(est.maximum_midpoint_error), 0);
            }

            sketch.reset();
            assert_eq!(sketch.snapshot().samples(), 0);
        }

        check_word::<i8>();
        check_word::<i16>();
        check_word::<i32>();
        check_word::<u8>();
        check_word::<u16>();
        check_word::<u32>();

        // Disabled `BUCKETS == 0` sketch and `BankQuantiles` trait impls.
        let mut disabled = QuantileSketch::<0, u8, i16>::new();
        assert_eq!(disabled.bucket_width(), 0);
        disabled.update(5).unwrap();
        disabled.remove(5).unwrap();
        disabled.evict_and_update(Some(5), 7).unwrap();
        disabled
            .merge(&QuantileSketch::<0, u8, i16>::new())
            .unwrap();
        assert_eq!(disabled.snapshot().samples(), 0);
        assert_eq!(disabled.snapshot().bucket_slots(), 0);
        assert_eq!(disabled.snapshot().bucket(0), None);

        // `BUCKETS > 2^S::BITS` is rejected by free-standing helpers.
        assert_eq!(bucket_index::<512, i8>(0), Err(Error::InvalidConfiguration));
        assert_eq!(bucket_bounds::<512, i8>(0), None);

        // Exact midpoint truncation-toward-zero and maximum midpoint error across signed,
        // zero-straddling, unsigned, and 32-bit buckets.
        let median = Quantile::new(1, 2).unwrap();
        let mut neg = QuantileSketch::<4, u8, i8>::new();
        neg.update(i8::MIN).unwrap();
        let neg_est = neg.snapshot().estimate(median).unwrap().unwrap();
        assert_eq!(
            (neg_est.values.lower(), neg_est.values.upper()),
            (-128_i8, -65)
        );
        assert_eq!(neg_est.midpoint, -96);
        assert_eq!(neg_est.maximum_midpoint_error, 32);

        let mut straddle = QuantileSketch::<1, u8, i8>::new();
        straddle.update(0).unwrap();
        let straddle_est = straddle.snapshot().estimate(median).unwrap().unwrap();
        assert_eq!(straddle_est.midpoint, 0);
        assert_eq!(straddle_est.maximum_midpoint_error, 128);

        let mut u8_single = QuantileSketch::<1, u8, u8>::new();
        u8_single.update(0).unwrap();
        let u8_est = u8_single.snapshot().estimate(median).unwrap().unwrap();
        assert_eq!(u8_est.midpoint, 127);
        assert_eq!(u8_est.maximum_midpoint_error, 128);

        let mut i32_single = QuantileSketch::<1, u8, i32>::new();
        i32_single.update(0).unwrap();
        let i32_est = i32_single.snapshot().estimate(median).unwrap().unwrap();
        assert_eq!(i32_est.midpoint, 0);
        assert_eq!(i32_est.maximum_midpoint_error, 1_u32 << 31);

        let mut u32_single = QuantileSketch::<1, u8, u32>::new();
        u32_single.update(0).unwrap();
        let u32_est = u32_single.snapshot().estimate(median).unwrap().unwrap();
        assert_eq!(u32_est.midpoint, i32::MAX as u32);
        assert_eq!(u32_est.maximum_midpoint_error, 1_u32 << 31);

        // Wider counter widths (`u16`, `u64`) on stable.
        let mut s16 = QuantileSketch::<4, u16, i16>::new();
        s16.update(-10).unwrap();
        assert_eq!(s16.requirements().counter, "u16");
        assert_eq!(s16.snapshot().samples(), 1);
        let mut s64 = QuantileSketch::<4, u64, i16>::new();
        s64.update(10).unwrap();
        assert_eq!(s64.requirements().counter, "u64");
        assert_eq!(s64.snapshot().samples(), 1);

        let token = Internal::new();
        NoQuantiles::empty::<u8, i16>(token);
        NoQuantiles::update::<u8, i16>(&mut (), 1, token).unwrap();
        NoQuantiles::remove::<u8, i16>(&mut (), 1, token).unwrap();
        let mut q = Quantiles::<4>::empty::<u8, i16>(token);
        Quantiles::<4>::update::<u8, i16>(&mut q, 1, token).unwrap();
        assert_eq!(q.snapshot().samples(), 1);
        Quantiles::<4>::remove::<u8, i16>(&mut q, 1, token).unwrap();
        assert_eq!(q.snapshot().samples(), 0);

        // Overflow, underflow, and in-place `evict_and_update` at full capacity are transactional.
        let mut s = QuantileSketch::<4, u8, i16>::new();
        assert_eq!(s.remove(0), Err(Error::ViewContractViolation));
        assert_eq!(
            s.evict_and_update(Some(0), 1),
            Err(Error::ViewContractViolation)
        );
        s.update(i16::MIN).unwrap();
        let before = s;
        assert_eq!(s.remove(i16::MAX), Err(Error::ViewContractViolation));
        assert_eq!(
            s.evict_and_update(Some(i16::MAX), 0),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(s, before);

        for _ in 0..254 {
            s.update(i16::MIN).unwrap();
        }
        let full = s;
        assert_eq!(s.update(i16::MIN), Err(Error::Overflow));
        assert_eq!(s.evict_and_update(None, i16::MIN), Err(Error::Overflow));
        assert_eq!(s.merge(&before), Err(Error::Overflow));
        assert_eq!(s, full);

        // Evicting at `C::MAX` succeeds in-place for both same-bucket and cross-bucket moves.
        s.evict_and_update(Some(i16::MIN), i16::MIN).unwrap();
        assert_eq!(s, full);
        s.evict_and_update(Some(i16::MIN), i16::MAX).unwrap();
        assert_eq!(s.snapshot().samples(), u8::MAX);
        assert_eq!(s.snapshot().bucket(0).unwrap().count, 254);
        assert_eq!(s.snapshot().bucket(3).unwrap().count, 1);
        assert_eq!(opt_overflow::<u8>(None), Err(Error::Overflow));

        // Exact rank containment over rolling eviction against a sorted deque oracle.
        let mut rolling = QuantileSketch::<64, u32, i16>::new();
        let mut deque = std::collections::VecDeque::new();
        for step in 0_i32..300 {
            let incoming = (((step * 12_347 + 997) & 0xffff) - 32_768) as i16;
            let outgoing = if deque.len() == 37 {
                deque.pop_front()
            } else {
                None
            };
            rolling.evict_and_update(outgoing, incoming).unwrap();
            deque.push_back(incoming);
            let mut sorted: std::vec::Vec<_> = deque.iter().copied().collect();
            sorted.sort_unstable();
            let est = rolling
                .snapshot()
                .estimate(Quantile::new(1, 2).unwrap())
                .unwrap()
                .unwrap();
            let expected_rank = (deque.len() as u32 - 1) / 2;
            assert_eq!(est.rank, expected_rank);
            let exact = sorted[expected_rank as usize];
            assert!(est.values.lower() <= exact && exact <= est.values.upper());
            assert!(
                (i32::from(exact) - i32::from(est.midpoint)).unsigned_abs()
                    <= u32::from(est.maximum_midpoint_error)
            );
        }
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_quantile_sketch_evaluates_at_compile_time() {
        const EST: Option<QuantileEstimate<u16, i16>> = {
            let mut sketch = QuantileSketch::<16, u16, i16>::new();
            if sketch.update(-10_000).is_err()
                || sketch.update(0).is_err()
                || sketch.update(10_000).is_err()
            {
                panic!();
            }
            let q = match Quantile::new(1, 2) {
                Ok(q) => q,
                Err(_) => panic!(),
            };
            match sketch.snapshot().estimate(q) {
                Ok(e) => e,
                Err(_) => panic!(),
            }
        };
        assert_eq!(EST.unwrap().rank, 1);
    }
}
