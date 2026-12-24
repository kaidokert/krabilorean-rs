//! Online linear histogram with explicit epoch-boundary bound retuning.

use core::marker::PhantomData;

use super::histogram::HistogramCounter;
use super::{MergeSlot, Slot};
use crate::distribution::{Bucket, BucketView, ExactBucketView};
use crate::histogram::{
    HistogramBounds, HistogramClass, HistogramMode, LinearBounds, PrecomputedBounds,
    admit_linear_bounds, bins_are_valid, linear_bin_bounds, linear_bucket, lowest_mode,
};
use crate::metadata::{
    Complexity, ComposedId, Descriptor, FieldShape, FieldUnit, History, KRABILOREAN_ADAPTIVE_V1,
    Representation, RetunableHistogramDescriptor, RetunePolicyDescriptor, word_id,
};
use crate::policy::{CounterWord, OverflowPolicy};
use crate::sample::HistogramWord;
use crate::{Error, Quality};

word_id!(
    RetunableHistogramId<S: HistogramWord, C: CounterWord>,
    "org.krabilorean/online/retunable-linear-histogram",
    ["epoch-", S::NAME, "-", C::NAME],
    "v1"
);

/// Descriptor of a retunable linear histogram of `S` samples counted in `C`.
pub const fn retunable_histogram_descriptor<S: HistogramWord, C: CounterWord>() -> Descriptor {
    Descriptor {
        id: ComposedId::<RetunableHistogramId<S, C>>::ID,
        history: History::ConfigurationEpoch,
        representation: Representation::Count,
        minimum_samples: 0,
        complexity: Complexity::LinearInCapacity,
        provenance: KRABILOREAN_ADAPTIVE_V1,
        unit: FieldUnit::Count,
        shape: &FieldShape::Series {
            axis: "linear-bin-with-tails",
        },
    }
}

c0nst::c0nst! {
    /// Sealed policy selecting the next epoch's inclusive bounds from the current and observed ranges.
    pub c0nst trait RetunePolicy:
        [c0nst] crate::sealed::RetunePolicy + Copy + Eq + core::fmt::Debug + 'static
    {
        /// Whether the policy's const parameters are valid; [`RetunableHistogram::new`] fails to compile on `false`.
        const VALID: bool;

        /// Static identity and parameters of this retuning policy.
        const DESCRIPTOR: RetunePolicyDescriptor;
    }

    /// Expands bounds to the union of the current and observed ranges, never shrinking.
    #[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
    pub struct ExpandOnly;

    c0nst impl crate::sealed::RetunePolicy for ExpandOnly {
        fn next_bounds<S: [c0nst] HistogramWord>(
            current: HistogramBounds<S>,
            observed: HistogramBounds<S>,
            _: crate::sealed::Internal,
        ) -> HistogramBounds<S> {
            let lower = if current.lower().above(observed.lower()) {
                observed.lower()
            } else {
                current.lower()
            };
            let upper = if observed.upper().above(current.upper()) {
                observed.upper()
            } else {
                current.upper()
            };
            HistogramBounds::from_ordered(lower, upper)
        }
    }

    c0nst impl RetunePolicy for ExpandOnly {
        const VALID: bool = true;
        const DESCRIPTOR: RetunePolicyDescriptor = RetunePolicyDescriptor::ExpandOnly;
    }

    /// Re-centers each epoch around the observed range widened by `ceil(span * PERCENT / 100)` raw steps per side, clamped to `S`.
    #[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
    pub struct Margin<const PERCENT: u16>;

    c0nst impl<const PERCENT: u16> crate::sealed::RetunePolicy for Margin<PERCENT> {
        fn next_bounds<S: [c0nst] HistogramWord>(
            _current: HistogramBounds<S>,
            observed: HistogramBounds<S>,
            internal: crate::sealed::Internal,
        ) -> HistogramBounds<S> {
            margin_bounds::<PERCENT, S>(observed, internal)
        }
    }

    c0nst impl<const PERCENT: u16> RetunePolicy for Margin<PERCENT> {
        const VALID: bool = true;
        const DESCRIPTOR: RetunePolicyDescriptor =
            RetunePolicyDescriptor::Margin { percent: PERCENT };
    }

    /// Re-centers with [`Margin<MARGIN_PERCENT>`](Margin) when observations exit `[lower + inset, upper - inset]` (`inset = (upper - lower) * TRIGGER_PERCENT / 100`, `TRIGGER_PERCENT <= 49`).
    #[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
    pub struct HysteresisMargin<const TRIGGER_PERCENT: u16, const MARGIN_PERCENT: u16>;

    c0nst impl<const T: u16, const M: u16> crate::sealed::RetunePolicy for HysteresisMargin<T, M> {
        fn next_bounds<S: [c0nst] HistogramWord>(
            current: HistogramBounds<S>,
            observed: HistogramBounds<S>,
            internal: crate::sealed::Internal,
        ) -> HistogramBounds<S> {
            let lower = current.lower().to_i64();
            let upper = current.upper().to_i64();
            // `0 <= upper - lower < 2^32` and `T <= 49` (`VALID`), so `inset <= (upper - lower) / 2`.
            let inset = (upper - lower) * (T as i64) / 100;
            if observed.lower().to_i64() < lower + inset
                || observed.upper().to_i64() > upper - inset
            {
                margin_bounds::<M, S>(observed, internal)
            } else {
                current
            }
        }
    }

    c0nst impl<const T: u16, const M: u16> RetunePolicy for HysteresisMargin<T, M> {
        const VALID: bool = T <= 49;
        const DESCRIPTOR: RetunePolicyDescriptor = RetunePolicyDescriptor::HysteresisMargin {
            trigger_percent: T,
            margin_percent: M,
        };
    }

    c0nst fn margin_bounds<const PERCENT: u16, S: [c0nst] HistogramWord>(
        observed: HistogramBounds<S>,
        internal: crate::sealed::Internal,
    ) -> HistogramBounds<S> {
        let minimum = observed.lower().to_i64();
        let maximum = observed.upper().to_i64();
        // `1 <= span <= 2^32` and `PERCENT < 2^16`, so `span * PERCENT + 99 < 2^48` and `margin < 2^42` fit `i64`.
        let span = maximum - minimum + 1;
        let margin = (span * (PERCENT as i64) + 99) / 100;
        let raw_min = <S as crate::sealed::SampleWord>::RAW_MIN;
        let raw_max = <S as crate::sealed::SampleWord>::RAW_MAX;
        let lower = if minimum - margin < raw_min {
            raw_min
        } else {
            minimum - margin
        };
        let upper = if maximum + margin > raw_max {
            raw_max
        } else {
            maximum + margin
        };
        HistogramBounds::from_ordered(
            <S as crate::sealed::SampleWord>::from_raw_i64(lower, internal),
            <S as crate::sealed::SampleWord>::from_raw_i64(upper, internal),
        )
    }

    /// Sealed [`LinearBounds`] representation that can be rebuilt at epoch boundaries.
    pub c0nst trait RetunableBounds<S: [c0nst] HistogramWord>:
        [c0nst] LinearBounds<S> + [c0nst] crate::sealed::RetunableBounds
    {
        /// Builds the bounds representation for the next epoch, or returns [`Error::InvalidConfiguration`] when rejected.
        fn retuned(bounds: HistogramBounds<S>) -> Result<Self, Error>;
    }

    c0nst impl<S: [c0nst] HistogramWord> crate::sealed::RetunableBounds for HistogramBounds<S> {}

    c0nst impl<S: [c0nst] HistogramWord> RetunableBounds<S> for HistogramBounds<S> {
        #[inline(always)]
        fn retuned(bounds: HistogramBounds<S>) -> Result<Self, Error> {
            Ok(bounds)
        }
    }

    c0nst impl<const B: usize, S: [c0nst] HistogramWord> crate::sealed::RetunableBounds
        for PrecomputedBounds<B, S>
    {
    }

    c0nst impl<const B: usize, S: [c0nst] HistogramWord> RetunableBounds<S>
        for PrecomputedBounds<B, S>
    {
        #[inline(always)]
        fn retuned(bounds: HistogramBounds<S>) -> Result<Self, Error> {
            Self::new(bounds)
        }
    }
}

/// Borrowed counts from the active [`RetunableHistogram`] epoch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RetunableHistogramSnapshot<'a, const BINS: usize, C: CounterWord, S> {
    /// Monotonic epoch number (incremented by every [`RetunableHistogram::complete_epoch`]).
    pub epoch: u32,
    /// Inclusive bounds used by every count in this snapshot.
    pub bounds: HistogramBounds<S>,
    /// Per-bin counts.
    pub counts: &'a [C; BINS],
    /// Below-range observations.
    pub below: C,
    /// Above-range observations.
    pub above: C,
    /// Total observations in this epoch.
    pub samples: C,
    /// Exact observed sample range in this epoch, or `None` when empty.
    pub observed: Option<HistogramBounds<S>>,
    /// Lowest-index mode among non-empty in-range bins.
    pub mode: Option<HistogramMode<C>>,
    /// Counter quality.
    pub quality: Quality,
}

/// Owned counts and observed range returned when a non-empty [`RetunableHistogram`] epoch completes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CompletedHistogramEpoch<const BINS: usize, C: CounterWord, S> {
    /// Completed epoch number.
    pub epoch: u32,
    /// Bounds that interpret `counts`.
    pub bounds: HistogramBounds<S>,
    /// Per-bin counts.
    pub counts: [C; BINS],
    /// Below-range observations.
    pub below: C,
    /// Above-range observations.
    pub above: C,
    /// Total accepted observations in the completed epoch.
    pub samples: C::NonZero,
    /// Exact observed sample range in the completed epoch.
    pub observed: HistogramBounds<S>,
    /// Counter quality.
    pub quality: Quality,
}

/// Result of completing and retuning a [`RetunableHistogram`] epoch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RetuneOutcome<const BINS: usize, C: CounterWord, S> {
    /// Completed epoch counts under the prior bounds.
    pub completed: CompletedHistogramEpoch<BINS, C, S>,
    /// Bounds selected for the new empty epoch.
    pub next_bounds: HistogramBounds<S>,
    /// New epoch number.
    pub next_epoch: u32,
    /// Whether bounds changed from the completed epoch.
    pub bounds_changed: bool,
}

c0nst::c0nst! {
    impl<const BINS: usize, C: CounterWord, S: HistogramWord>
        RetunableHistogramSnapshot<'_, BINS, C, S>
    {
        /// Inclusive sample bounds of in-range bin `bin`, or `None` if out of range or empty of representable values.
        pub c0nst fn bin_bounds(&self, bin: usize) -> Option<HistogramBounds<S>>
        where
            S: [c0nst] HistogramWord,
        {
            linear_bin_bounds::<S>(self.bounds, BINS, bin)
        }
    }

    c0nst impl<const BINS: usize, C: [c0nst] CounterWord, S: [c0nst] HistogramWord>
        BucketView<C, S> for RetunableHistogramSnapshot<'_, BINS, C, S>
    {
        fn bucket_slots(&self) -> usize {
            BINS + 2
        }

        fn bucket(&self, index: usize) -> Option<Bucket<C, S>> {
            linear_bucket::<C, S>(self.bounds, self.counts, self.below, self.above, index)
        }

        fn samples(&self) -> C {
            self.samples
        }

        fn quality(&self) -> Quality {
            self.quality
        }
    }

    c0nst impl<const BINS: usize, C: [c0nst] CounterWord, S: [c0nst] HistogramWord>
        crate::sealed::ExactBucketView for RetunableHistogramSnapshot<'_, BINS, C, S>
    {
    }

    c0nst impl<const BINS: usize, C: [c0nst] CounterWord, S: [c0nst] HistogramWord>
        ExactBucketView<C, S> for RetunableHistogramSnapshot<'_, BINS, C, S>
    {
    }

    impl<const BINS: usize, C: CounterWord, S: HistogramWord>
        CompletedHistogramEpoch<BINS, C, S>
    {
        /// Inclusive sample bounds of in-range bin `bin`, or `None` if out of range or empty of representable values.
        pub c0nst fn bin_bounds(&self, bin: usize) -> Option<HistogramBounds<S>>
        where
            S: [c0nst] HistogramWord,
        {
            linear_bin_bounds::<S>(self.bounds, BINS, bin)
        }

        /// Lowest-index mode among non-empty in-range bins.
        pub c0nst fn mode(&self) -> Option<HistogramMode<C>>
        where
            C: [c0nst] CounterWord,
        {
            lowest_mode(&self.counts)
        }
    }

    c0nst impl<const BINS: usize, C: [c0nst] CounterWord, S: [c0nst] HistogramWord>
        BucketView<C, S> for CompletedHistogramEpoch<BINS, C, S>
    {
        fn bucket_slots(&self) -> usize {
            BINS + 2
        }

        fn bucket(&self, index: usize) -> Option<Bucket<C, S>> {
            linear_bucket::<C, S>(self.bounds, &self.counts, self.below, self.above, index)
        }

        fn samples(&self) -> C {
            C::nonzero_get(self.samples)
        }

        fn quality(&self) -> Quality {
            self.quality
        }
    }

    c0nst impl<const BINS: usize, C: [c0nst] CounterWord, S: [c0nst] HistogramWord>
        crate::sealed::ExactBucketView for CompletedHistogramEpoch<BINS, C, S>
    {
    }

    c0nst impl<const BINS: usize, C: [c0nst] CounterWord, S: [c0nst] HistogramWord>
        ExactBucketView<C, S> for CompletedHistogramEpoch<BINS, C, S>
    {
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ObservedEpoch<C: CounterWord, S> {
    samples: C::NonZero,
    bounds: HistogramBounds<S>,
}

const _: () = assert!(
    core::mem::size_of::<Option<ObservedEpoch<u8, i16>>>()
        == core::mem::size_of::<ObservedEpoch<u8, i16>>()
        && core::mem::size_of::<Option<ObservedEpoch<u16, i16>>>()
            == core::mem::size_of::<ObservedEpoch<u16, i16>>()
        && core::mem::size_of::<Option<ObservedEpoch<u32, i16>>>()
            == core::mem::size_of::<ObservedEpoch<u32, i16>>()
        && core::mem::size_of::<Option<ObservedEpoch<u64, i16>>>()
            == core::mem::size_of::<ObservedEpoch<u64, i16>>()
        && core::mem::size_of::<Option<CompletedHistogramEpoch<4, u32, i16>>>()
            == core::mem::size_of::<CompletedHistogramEpoch<4, u32, i16>>()
        && core::mem::size_of::<Option<RetuneOutcome<4, u32, i16>>>()
            == core::mem::size_of::<RetuneOutcome<4, u32, i16>>()
        && core::mem::size_of::<Result<RetuneOutcome<4, u32, i16>, Error>>()
            == core::mem::size_of::<RetuneOutcome<4, u32, i16>>()
);

/// Linear histogram with explicit epoch-boundary bound retuning.
///
/// ```
/// use krabilorean::histogram::HistogramBounds;
/// use krabilorean::online::{ExpandOnly, RetunableHistogram};
/// use krabilorean::policy::Checked;
///
/// let initial = HistogramBounds::new(-10_i16, 10)?;
/// let mut hist = RetunableHistogram::<4, Checked, ExpandOnly, u32, i16>::new(initial);
/// for sample in [-20_i16, -5, 0, 5] {
///     hist.update(sample)?;
/// }
/// let outcome = hist.complete_epoch()?;
/// assert_eq!(outcome.completed.below, 1);
/// assert_eq!(outcome.next_epoch, 1);
/// assert_eq!(outcome.next_bounds, HistogramBounds::new(-20_i16, 10)?);
/// assert_eq!(hist.snapshot().samples, 0);
/// # Ok::<(), krabilorean::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RetunableHistogram<const BINS: usize, O, P, C: CounterWord, S, B = HistogramBounds<S>> {
    bounds: B,
    epoch: u32,
    counts: [C; BINS],
    below: C,
    above: C,
    active: Option<ObservedEpoch<C, S>>,
    quality: Quality,
    policy: PhantomData<fn() -> (O, P)>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct RetunableHistogramDelta<const BINS: usize, C: CounterWord, S> {
    counter: HistogramCounter<BINS, C>,
    active: ObservedEpoch<C, S>,
    quality: Quality,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct RetunableHistogramMergeDelta<const BINS: usize, C: CounterWord, S> {
    counts: [C; BINS],
    below: C,
    above: C,
    active: Option<ObservedEpoch<C, S>>,
    quality: Quality,
}

impl<const BINS: usize, O, P: RetunePolicy, C: CounterWord, S: HistogramWord, B: RetunableBounds<S>>
    RetunableHistogram<BINS, O, P, C, S, B>
{
    /// Creates an empty epoch-0 histogram over `bounds`; fails to compile unless
    /// [`bins_are_valid`] and `P::VALID` hold and `B` matches `BINS`.
    pub const fn new(bounds: B) -> Self {
        admit_linear_bounds::<BINS, S, B>();
        const {
            assert!(
                bins_are_valid::<BINS>() && P::VALID,
                "RetunableHistogram needs a valid BINS and retune policy"
            );
        }
        Self {
            bounds,
            epoch: 0,
            counts: [C::ZERO; BINS],
            below: C::ZERO,
            above: C::ZERO,
            active: None,
            quality: Quality::Complete,
            policy: PhantomData,
        }
    }

    /// Returns the current epoch number.
    pub const fn epoch(&self) -> u32 {
        self.epoch
    }

    /// Clears counts and observed extrema without changing bounds or epoch.
    pub const fn reset(&mut self) {
        self.clear_counts();
    }

    const fn clear_counts(&mut self) {
        self.counts = [C::ZERO; BINS];
        self.below = C::ZERO;
        self.above = C::ZERO;
        self.active = None;
        self.quality = Quality::Complete;
    }
}

impl<const BINS: usize, O, P, C: CounterWord, S: HistogramWord>
    RetunableHistogram<BINS, O, P, C, S>
{
    /// Returns the current inclusive bounds.
    pub const fn bounds(&self) -> HistogramBounds<S> {
        self.bounds
    }

    /// Returns the active epoch bounds, bin count, epoch number, and retuning policy descriptor.
    pub const fn descriptor(&self) -> RetunableHistogramDescriptor<S>
    where
        P: RetunePolicy,
    {
        retunable_descriptor::<BINS, P, C, S>(self.bounds, self.epoch)
    }
}

impl<const BINS: usize, O, P, C: CounterWord, S: HistogramWord>
    RetunableHistogram<BINS, O, P, C, S, PrecomputedBounds<BINS, S>>
{
    /// Returns the current inclusive bounds.
    pub const fn bounds(&self) -> HistogramBounds<S> {
        self.bounds.bounds()
    }

    /// Returns the active epoch bounds, bin count, epoch number, and retuning policy descriptor.
    pub const fn descriptor(&self) -> RetunableHistogramDescriptor<S>
    where
        P: RetunePolicy,
    {
        retunable_descriptor::<BINS, P, C, S>(self.bounds.bounds(), self.epoch)
    }
}

const fn retunable_descriptor<
    const BINS: usize,
    P: RetunePolicy,
    C: CounterWord,
    S: HistogramWord,
>(
    bounds: HistogramBounds<S>,
    epoch: u32,
) -> RetunableHistogramDescriptor<S> {
    RetunableHistogramDescriptor {
        profile: const { retunable_histogram_descriptor::<S, C>() },
        lower: bounds.lower(),
        upper: bounds.upper(),
        bins: BINS,
        epoch,
        retune_policy: P::DESCRIPTOR,
    }
}

c0nst::c0nst! {
    impl<
        const BINS: usize,
        O,
        P: RetunePolicy,
        C: CounterWord,
        S: HistogramWord,
        B: RetunableBounds<S>,
    > RetunableHistogram<BINS, O, P, C, S, B>
    {
        /// Borrows the active epoch's counts and copies scalar counters.
        pub c0nst fn snapshot(&self) -> RetunableHistogramSnapshot<'_, BINS, C, S>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] HistogramWord,
            B: [c0nst] RetunableBounds<S>,
        {
            let (samples, observed) = match self.active {
                Some(active) => (C::nonzero_get(active.samples), Some(active.bounds)),
                None => (C::ZERO, None),
            };
            RetunableHistogramSnapshot {
                epoch: self.epoch,
                bounds: LinearBounds::bounds(&self.bounds),
                counts: &self.counts,
                below: self.below,
                above: self.above,
                samples,
                observed,
                mode: lowest_mode(&self.counts),
                quality: self.quality,
            }
        }

        /// Completes a non-empty epoch, selects next bounds, and resets to an empty next epoch transactionally.
        ///
        /// Fails unchanged on an empty epoch ([`Error::EmptyInput`]), epoch `u32::MAX` ([`Error::Overflow`]), or when `B` rejects the next bounds ([`Error::InvalidConfiguration`]).
        #[allow(clippy::question_mark)]
        pub c0nst fn complete_epoch(&mut self) -> Result<RetuneOutcome<BINS, C, S>, Error>
        where
            P: [c0nst] RetunePolicy,
            S: [c0nst] HistogramWord,
            B: [c0nst] RetunableBounds<S>,
        {
            let Some(active) = self.active else {
                return Err(Error::EmptyInput);
            };
            let Some(next_epoch) = self.epoch.checked_add(1) else {
                return Err(Error::Overflow);
            };
            let current = LinearBounds::bounds(&self.bounds);
            let next_bounds = <P as crate::sealed::RetunePolicy>::next_bounds(
                current,
                active.bounds,
                crate::sealed::Internal::new(),
            );
            let next = match B::retuned(next_bounds) {
                Ok(next) => next,
                Err(error) => return Err(error),
            };
            let outcome = RetuneOutcome {
                completed: CompletedHistogramEpoch {
                    epoch: self.epoch,
                    bounds: current,
                    counts: self.counts,
                    below: self.below,
                    above: self.above,
                    samples: active.samples,
                    observed: active.bounds,
                    quality: self.quality,
                },
                next_bounds,
                next_epoch,
                bounds_changed: !next_bounds.eq_bounds(current),
            };
            self.bounds = next;
            self.epoch = next_epoch;
            self.clear_counts();
            Ok(outcome)
        }
    }

    impl<
        const BINS: usize,
        O: OverflowPolicy,
        P: RetunePolicy,
        C: CounterWord,
        S: HistogramWord,
        B: RetunableBounds<S>,
    > RetunableHistogram<BINS, O, P, C, S, B>
    {
        /// Accepts one sample transactionally in constant time.
        #[allow(clippy::question_mark)]
        pub c0nst fn update(&mut self, sample: S) -> Result<(), Error>
        where
            O: [c0nst] OverflowPolicy,
            P: [c0nst] RetunePolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] HistogramWord,
            B: [c0nst] RetunableBounds<S>,
        {
            let delta = match self.prepare_slot(sample) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            self.commit_slot(delta);
            Ok(())
        }

        /// Appends a newer histogram with identical bounds and epoch in `O(BINS)` work.
        #[allow(clippy::question_mark)]
        pub c0nst fn merge(&mut self, newer: &Self) -> Result<(), Error>
        where
            O: [c0nst] OverflowPolicy,
            P: [c0nst] RetunePolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] HistogramWord,
            B: [c0nst] RetunableBounds<S>,
        {
            let delta = match self.prepare_merge_slot(newer) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            self.commit_merge_slot(delta);
            Ok(())
        }

        #[allow(clippy::question_mark)]
        c0nst fn prepare_slot(
            &self,
            sample: S,
        ) -> Result<RetunableHistogramDelta<BINS, C, S>, Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] HistogramWord,
            B: [c0nst] RetunableBounds<S>,
        {
            let (active, samples_saturated) = match self.active {
                None => (
                    ObservedEpoch {
                        samples: <C as crate::sealed::CounterWord>::ONE_TO_FIVE[0],
                        bounds: HistogramBounds::from_ordered(sample, sample),
                    },
                    false,
                ),
                Some(active) => {
                    let next = match C::add::<O>(C::nonzero_get(active.samples), C::ONE) {
                        Ok(next) => next,
                        Err(error) => return Err(error),
                    };
                    let lower = if active.bounds.lower().above(sample) {
                        sample
                    } else {
                        active.bounds.lower()
                    };
                    let upper = if sample.above(active.bounds.upper()) {
                        sample
                    } else {
                        active.bounds.upper()
                    };
                    (
                        ObservedEpoch {
                            samples: <C as crate::sealed::CounterWord>::saturating_add_nonzero(
                                active.samples,
                                C::ONE,
                            ),
                            bounds: HistogramBounds::from_ordered(lower, upper),
                        },
                        next.saturated,
                    )
                }
            };
            // Every bucket counter is `<= samples`, so `saturating_add` is exact under `Checked`
            // and saturates only when `samples` also saturates under `Saturating`.
            let counter =
                match crate::sealed::LinearBounds::classify::<BINS>(&self.bounds, sample) {
                    HistogramClass::Below => {
                        HistogramCounter::Below(self.below.saturating_add(C::ONE))
                    }
                    HistogramClass::Above => {
                        HistogramCounter::Above(self.above.saturating_add(C::ONE))
                    }
                    HistogramClass::Bin(index) => HistogramCounter::Bin {
                        index,
                        value: index.slot(&self.counts).saturating_add(C::ONE),
                    },
                };
            Ok(RetunableHistogramDelta {
                counter,
                active,
                quality: Quality::from_flags(
                    false,
                    self.quality.is_saturated() || samples_saturated,
                ),
            })
        }

        // Out of line to keep composite `AdaptiveProcessor::update` stack frames small.
        #[inline(never)]
        const fn commit_slot(&mut self, delta: RetunableHistogramDelta<BINS, C, S>) {
            match delta.counter {
                HistogramCounter::Below(value) => self.below = value,
                HistogramCounter::Above(value) => self.above = value,
                HistogramCounter::Bin { index, value } => {
                    *index.slot_mut(&mut self.counts) = value;
                }
            }
            self.active = Some(delta.active);
            self.quality = delta.quality;
        }

        #[allow(clippy::question_mark)]
        c0nst fn prepare_merge_slot(
            &self,
            newer: &Self,
        ) -> Result<RetunableHistogramMergeDelta<BINS, C, S>, Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] HistogramWord,
            B: [c0nst] RetunableBounds<S>,
        {
            if !crate::sealed::LinearBounds::matches(&self.bounds, &newer.bounds)
                || self.epoch != newer.epoch
            {
                return Err(Error::InvalidConfiguration);
            }
            let (active, samples_saturated) = match (self.active, newer.active) {
                (None, None) => (None, false),
                (Some(left), None) => (Some(left), false),
                (None, Some(right)) => (Some(right), false),
                (Some(left), Some(right)) => {
                    let right_samples = C::nonzero_get(right.samples);
                    let next = match C::add::<O>(C::nonzero_get(left.samples), right_samples) {
                        Ok(next) => next,
                        Err(error) => return Err(error),
                    };
                    let lower = if left.bounds.lower().above(right.bounds.lower()) {
                        right.bounds.lower()
                    } else {
                        left.bounds.lower()
                    };
                    let upper = if right.bounds.upper().above(left.bounds.upper()) {
                        right.bounds.upper()
                    } else {
                        left.bounds.upper()
                    };
                    (
                        Some(ObservedEpoch {
                            samples: <C as crate::sealed::CounterWord>::saturating_add_nonzero(
                                left.samples,
                                right_samples,
                            ),
                            bounds: HistogramBounds::from_ordered(lower, upper),
                        }),
                        next.saturated,
                    )
                }
            };
            // Every bucket counter is `<= samples`, so `saturating_add` is exact under `Checked`
            // and cannot saturate without `samples` also saturating under `Saturating`.
            let below = self.below.saturating_add(newer.below);
            let above = self.above.saturating_add(newer.above);
            let mut counts = [C::ZERO; BINS];
            let mut index = 0_usize;
            while index < BINS {
                counts[index] = self.counts[index].saturating_add(newer.counts[index]);
                index += 1;
            }
            let saturated =
                self.quality.is_saturated() || newer.quality.is_saturated() || samples_saturated;
            Ok(RetunableHistogramMergeDelta {
                counts,
                below,
                above,
                active,
                quality: Quality::from_flags(false, saturated),
            })
        }

        const fn commit_merge_slot(&mut self, delta: RetunableHistogramMergeDelta<BINS, C, S>) {
            self.counts = delta.counts;
            self.below = delta.below;
            self.above = delta.above;
            self.active = delta.active;
            self.quality = delta.quality;
        }
    }

    c0nst impl<
        const BINS: usize,
        O: [c0nst] OverflowPolicy,
        P: [c0nst] RetunePolicy,
        C: [c0nst] CounterWord,
        S: [c0nst] HistogramWord,
        B: [c0nst] RetunableBounds<S>,
    > Slot<S> for RetunableHistogram<BINS, O, P, C, S, B>
    {
        type Delta = RetunableHistogramDelta<BINS, C, S>;
        type Snapshot<'a>
            = RetunableHistogramSnapshot<'a, BINS, C, S>
        where
            Self: 'a;

        fn prepare(&self, sample: S) -> Result<Self::Delta, Error> {
            self.prepare_slot(sample)
        }

        fn commit(&mut self, delta: Self::Delta) {
            self.commit_slot(delta);
        }

        fn snapshot(&self) -> Self::Snapshot<'_> {
            RetunableHistogram::snapshot(self)
        }

        fn reset(&mut self) {
            RetunableHistogram::reset(self);
        }
    }

    c0nst impl<
        const BINS: usize,
        O: [c0nst] OverflowPolicy,
        P: [c0nst] RetunePolicy,
        C: [c0nst] CounterWord,
        S: [c0nst] HistogramWord,
        B: [c0nst] RetunableBounds<S>,
    > MergeSlot<S> for RetunableHistogram<BINS, O, P, C, S, B>
    {
        type MergeDelta = RetunableHistogramMergeDelta<BINS, C, S>;

        fn prepare_merge(&self, newer: &Self) -> Result<Self::MergeDelta, Error> {
            self.prepare_merge_slot(newer)
        }

        fn commit_merge(&mut self, delta: Self::MergeDelta) {
            self.commit_merge_slot(delta);
        }
    }
}

#[cfg(test)]
mod tests {
    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};

    use super::{ExpandOnly, HysteresisMargin, Margin, RetunableHistogram, RetunePolicy};
    use crate::distribution::ExactBucketView;
    use crate::histogram::{HistogramBounds, PrecomputedBounds};
    use crate::policy::{Checked, CounterWord, OverflowPolicy, Saturating};
    use crate::sample::HistogramWord;
    use crate::sealed::Internal;
    use crate::{Error, Quality};

    fn margin_model(lo: i128, hi: i128, percent: u16, min: i128, max: i128) -> (i128, i128) {
        let margin = ((hi - lo + 1) * i128::from(percent) + 99) / 100;
        ((lo - margin).max(min), (hi + margin).min(max))
    }

    fn next_raw<P: RetunePolicy, S: HistogramWord>(
        current: (S, S),
        observed: (S, S),
    ) -> (i128, i128) {
        let bounds = <P as crate::sealed::RetunePolicy>::next_bounds(
            HistogramBounds::new(current.0, current.1).expect("ordered"),
            HistogramBounds::new(observed.0, observed.1).expect("ordered"),
            Internal::new(),
        );
        (
            i128::from(bounds.lower().to_i64()),
            i128::from(bounds.upper().to_i64()),
        )
    }

    #[derive(Clone, Copy)]
    enum PolicyModel {
        Expand,
        Margin(u16),
        Hysteresis(u16, u16),
    }

    impl PolicyModel {
        fn next(
            self,
            current: (i128, i128),
            observed: (i128, i128),
            word_range: (i128, i128),
        ) -> (i128, i128) {
            match self {
                Self::Expand => (current.0.min(observed.0), current.1.max(observed.1)),
                Self::Margin(pct) => {
                    margin_model(observed.0, observed.1, pct, word_range.0, word_range.1)
                }
                Self::Hysteresis(trigger, margin) => {
                    let inset = (current.1 - current.0) * i128::from(trigger) / 100;
                    if observed.0 < current.0 + inset || observed.1 > current.1 - inset {
                        margin_model(observed.0, observed.1, margin, word_range.0, word_range.1)
                    } else {
                        current
                    }
                }
            }
        }
    }

    fn oracle_epoch<const BINS: usize>(
        bounds: (i128, i128),
        samples: &[i128],
    ) -> ([u32; BINS], u32, u32, i128, i128) {
        let mut counts = [0_u32; BINS];
        let mut below = 0_u32;
        let mut above = 0_u32;
        let mut obs_min = i128::MAX;
        let mut obs_max = i128::MIN;
        let span = bounds.1 - bounds.0 + 1;
        for &x in samples {
            obs_min = obs_min.min(x);
            obs_max = obs_max.max(x);
            if x < bounds.0 {
                below += 1;
            } else if x > bounds.1 {
                above += 1;
            } else {
                let bin = ((x - bounds.0) * BINS as i128 / span) as usize;
                counts[bin] += 1;
            }
        }
        (counts, below, above, obs_min, obs_max)
    }

    fn check_bucket_view<V: ExactBucketView<u32, S>, S: HistogramWord>(
        view: &V,
        expected_slots: usize,
        expected_samples: u32,
        expected_quality: Quality,
    ) {
        assert_eq!(view.bucket_slots(), expected_slots);
        assert_eq!(view.samples(), expected_samples);
        assert_eq!(view.quality(), expected_quality);
        assert_eq!(view.bucket(expected_slots), None);
        let mut sum = 0_u32;
        for idx in 0..expected_slots {
            if let Some(bucket) = view.bucket(idx) {
                sum += bucket.count;
            }
        }
        assert_eq!(sum, expected_samples);
    }

    fn check_word_policy<S: HistogramWord, P: RetunePolicy>(policy: PolicyModel) {
        const BINS: usize = 4;
        let word_range = (i128::from(S::MIN.to_i64()), i128::from(S::MAX.to_i64()));
        let span = word_range.1 - word_range.0;
        let q1 = word_range.0 + span / 4;
        let mid = word_range.0 + span / 2;
        let q3 = word_range.1 - span / 4;
        let initial = (q1, q3);
        let initial_bounds = HistogramBounds::new(
            S::try_from_i64(initial.0 as i64).expect("lo"),
            S::try_from_i64(initial.1 as i64).expect("hi"),
        )
        .expect("ordered");
        let mut hist = RetunableHistogram::<BINS, Checked, P, u32, S>::new(initial_bounds);
        assert_eq!(hist.epoch(), 0);
        assert_eq!(hist.bounds(), initial_bounds);
        assert_eq!(hist.snapshot().observed, None);
        assert_eq!(hist.snapshot().samples, 0);
        assert_eq!(hist.snapshot().mode, None);
        assert_eq!(hist.complete_epoch(), Err(Error::EmptyInput));

        let epochs: [[i128; 5]; 3] = [
            [mid, mid, q1 + (q3 - q1) / 3, mid, q3 - (q3 - q1) / 3],
            [word_range.0, q1, mid, q3, word_range.1],
            [word_range.1, word_range.0, mid, q1, q3],
        ];
        let mut cur = initial;
        for (epoch_idx, raw_samples) in epochs.iter().enumerate() {
            for &x in raw_samples {
                let s = S::try_from_i64(x as i64).expect("in word");
                hist.update(s).expect("update");
            }
            let (exp_counts, exp_below, exp_above, exp_min, exp_max) =
                oracle_epoch::<BINS>(cur, raw_samples);
            let snap = hist.snapshot();
            assert_eq!(snap.epoch, epoch_idx as u32);
            assert_eq!(*snap.counts, exp_counts);
            assert_eq!(
                (snap.below, snap.above, snap.samples),
                (exp_below, exp_above, 5)
            );
            let obs = snap.observed.expect("non-empty");
            assert_eq!(
                (
                    i128::from(obs.lower().to_i64()),
                    i128::from(obs.upper().to_i64())
                ),
                (exp_min, exp_max)
            );
            assert!(snap.bin_bounds(0).is_some());
            assert_eq!(snap.bin_bounds(BINS), None);
            check_bucket_view(&snap, BINS + 2, 5, Quality::Complete);

            // Partition-merge equivalence within the same epoch.
            for split in 0..=raw_samples.len() {
                let mut left = RetunableHistogram::<BINS, Checked, P, u32, S>::new(hist.bounds());
                left.epoch = hist.epoch();
                let mut right = left;
                for &x in &raw_samples[..split] {
                    left.update(S::try_from_i64(x as i64).unwrap()).unwrap();
                }
                for &x in &raw_samples[split..] {
                    right.update(S::try_from_i64(x as i64).unwrap()).unwrap();
                }
                left.merge(&right).unwrap();
                assert_eq!(left, hist);
            }

            let exp_mode = exp_counts
                .iter()
                .enumerate()
                .filter(|&(_, &c)| c > 0)
                .fold(None, |best: Option<(usize, u32)>, (i, &c)| match best {
                    Some((_, bc)) if bc >= c => best,
                    _ => Some((i, c)),
                })
                .map(|(i, c)| crate::histogram::HistogramMode {
                    bin: i as u32,
                    count: core::num::NonZeroU32::new(c).expect("nonzero"),
                });
            assert_eq!(snap.mode, exp_mode);
            let exp_bin0 = snap.bin_bounds(0);
            let outcome = hist.complete_epoch().expect("non-empty epoch");
            let next_exp = policy.next(cur, (exp_min, exp_max), word_range);
            assert_eq!(outcome.completed.epoch, epoch_idx as u32);
            assert_eq!(outcome.completed.counts, exp_counts);
            assert_eq!(outcome.completed.below, exp_below);
            assert_eq!(outcome.completed.above, exp_above);
            assert_eq!(outcome.completed.samples.get(), 5);
            assert_eq!(outcome.completed.observed, obs);
            assert_eq!(outcome.completed.quality, Quality::Complete);
            assert_eq!(outcome.completed.mode(), exp_mode);
            assert_eq!(outcome.completed.bin_bounds(0), exp_bin0);
            assert_eq!(outcome.completed.bin_bounds(BINS), None);
            check_bucket_view(&outcome.completed, BINS + 2, 5, Quality::Complete);
            assert_eq!(
                (
                    i128::from(outcome.next_bounds.lower().to_i64()),
                    i128::from(outcome.next_bounds.upper().to_i64()),
                ),
                next_exp
            );
            assert_eq!(outcome.next_epoch, epoch_idx as u32 + 1);
            assert_eq!(outcome.bounds_changed, next_exp != cur);
            assert_eq!(hist.bounds(), outcome.next_bounds);
            assert_eq!(hist.epoch(), outcome.next_epoch);
            let after_epoch = hist.snapshot();
            assert_eq!(*after_epoch.counts, [0; BINS]);
            assert_eq!(
                (after_epoch.below, after_epoch.above, after_epoch.samples),
                (0, 0, 0)
            );
            assert_eq!(after_epoch.observed, None);
            assert_eq!(after_epoch.mode, None);
            assert_eq!(after_epoch.quality, Quality::Complete);
            cur = next_exp;
        }

        // Reset preserves epoch and bounds while clearing counts.
        let s = S::try_from_i64(mid as i64).unwrap();
        hist.update(s).unwrap();
        let epoch_before = hist.epoch();
        let bounds_before = hist.bounds();
        hist.reset();
        assert_eq!(hist.epoch(), epoch_before);
        assert_eq!(hist.bounds(), bounds_before);
        let after_reset = hist.snapshot();
        assert_eq!(*after_reset.counts, [0; BINS]);
        assert_eq!(
            (after_reset.below, after_reset.above, after_reset.samples),
            (0, 0, 0)
        );
        assert_eq!(after_reset.observed, None);
        assert_eq!(after_reset.mode, None);
        assert_eq!(after_reset.quality, Quality::Complete);
    }

    fn random_stream(lo: i128, hi: i128, length: usize, seed: u64) -> Vec<i128> {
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

    /// Feeds `samples` as four equal epochs and checks each epoch's bins and next bounds against
    /// the models; returns the bounds of every epoch.
    fn random_epochs<S: HistogramWord, P: RetunePolicy>(
        policy: PolicyModel,
        initial: (i128, i128),
        samples: &[i128],
    ) -> Vec<(i128, i128)> {
        const BINS: usize = 4;
        let word_range = (i128::from(S::MIN.to_i64()), i128::from(S::MAX.to_i64()));
        let bounds = HistogramBounds::new(
            S::try_from_i64(initial.0 as i64).expect("lo"),
            S::try_from_i64(initial.1 as i64).expect("hi"),
        )
        .expect("ordered");
        let mut hist = RetunableHistogram::<BINS, Checked, P, u32, S>::new(bounds);
        let mut current = initial;
        let mut history = vec![initial];
        for (epoch, chunk) in samples.chunks(samples.len() / 4).enumerate() {
            for &x in chunk {
                hist.update(S::try_from_i64(x as i64).expect("in word"))
                    .expect("update");
            }
            let (counts, below, above, minimum, maximum) = oracle_epoch::<BINS>(current, chunk);
            let snap = hist.snapshot();
            assert_eq!(snap.epoch, epoch as u32);
            assert_eq!(
                (*snap.counts, snap.below, snap.above),
                (counts, below, above)
            );
            let outcome = hist.complete_epoch().expect("non-empty epoch");
            let observed = outcome.completed.observed;
            assert_eq!(
                (
                    i128::from(observed.lower().to_i64()),
                    i128::from(observed.upper().to_i64())
                ),
                (minimum, maximum)
            );
            let next = policy.next(current, (minimum, maximum), word_range);
            assert_eq!(
                (
                    i128::from(outcome.next_bounds.lower().to_i64()),
                    i128::from(outcome.next_bounds.upper().to_i64())
                ),
                next,
                "epoch {epoch}"
            );
            assert_eq!(outcome.bounds_changed, next != current);
            current = next;
            history.push(next);
        }
        history
    }

    fn random_epochs_at_word<S: HistogramWord>() {
        let (lo, hi) = (i128::from(S::MIN.to_i64()), i128::from(S::MAX.to_i64()));
        let quarter = (hi - lo) / 4;
        let initial = (lo + quarter, hi - quarter);
        for seed in [3, 17] {
            // The whole word, so margins reach its limits.
            let wide = random_stream(lo, hi, 400, seed);
            random_epochs::<S, ExpandOnly>(PolicyModel::Expand, initial, &wide);
            random_epochs::<S, Margin<25>>(PolicyModel::Margin(25), initial, &wide);
            random_epochs::<S, Margin<100>>(PolicyModel::Margin(100), initial, &wide);
            random_epochs::<S, HysteresisMargin<10, 20>>(
                PolicyModel::Hysteresis(10, 20),
                initial,
                &wide,
            );
            // A band inside the hysteresis inset, so hysteresis keeps its bounds.
            let narrow = random_stream(initial.0 + quarter / 2, initial.1 - quarter / 2, 400, seed);
            let kept = random_epochs::<S, HysteresisMargin<10, 20>>(
                PolicyModel::Hysteresis(10, 20),
                initial,
                &narrow,
            );
            assert!(kept.windows(2).any(|pair| pair[0] == pair[1]), "{kept:?}");
            random_epochs::<S, Margin<5>>(PolicyModel::Margin(5), initial, &narrow);
        }
    }

    #[test]
    fn random_epochs_match_the_models_at_every_word() {
        random_epochs_at_word::<i8>();
        random_epochs_at_word::<i16>();
        random_epochs_at_word::<i32>();
        random_epochs_at_word::<u8>();
        random_epochs_at_word::<u16>();
        random_epochs_at_word::<u32>();
        random_epochs_at_word::<FixedI8<U4>>();
        random_epochs_at_word::<FixedI16<U8>>();
        random_epochs_at_word::<FixedI32<U16>>();
        random_epochs_at_word::<FixedU8<U4>>();
        random_epochs_at_word::<FixedU16<U8>>();
        random_epochs_at_word::<FixedU32<U16>>();
    }

    fn check_all_policies_at_word<S: HistogramWord>() {
        check_word_policy::<S, ExpandOnly>(PolicyModel::Expand);
        check_word_policy::<S, Margin<0>>(PolicyModel::Margin(0));
        check_word_policy::<S, Margin<25>>(PolicyModel::Margin(25));
        check_word_policy::<S, Margin<100>>(PolicyModel::Margin(100));
        check_word_policy::<S, HysteresisMargin<10, 20>>(PolicyModel::Hysteresis(10, 20));
    }

    #[test]
    fn retunable_matches_i128_oracle_across_every_word_and_policy() {
        check_all_policies_at_word::<i8>();
        check_all_policies_at_word::<i16>();
        check_all_policies_at_word::<i32>();
        check_all_policies_at_word::<u8>();
        check_all_policies_at_word::<u16>();
        check_all_policies_at_word::<u32>();
        check_all_policies_at_word::<FixedI8<U4>>();
        check_all_policies_at_word::<FixedI16<U8>>();
        check_all_policies_at_word::<FixedI32<U16>>();
        check_all_policies_at_word::<FixedU8<U4>>();
        check_all_policies_at_word::<FixedU16<U8>>();
        check_all_policies_at_word::<FixedU32<U16>>();
    }

    #[test]
    fn margins_and_hysteresis_hold_at_full_32_bit_spans_and_extreme_percentages() {
        let (i_min, i_max) = (i128::from(i32::MIN), i128::from(i32::MAX));
        let u_max = i128::from(u32::MAX);
        for (lo, hi) in [
            (i32::MIN, i32::MAX),
            (i32::MIN, i32::MIN),
            (i32::MAX, i32::MAX),
            (-1, 0),
        ] {
            let (l, h) = (i128::from(lo), i128::from(hi));
            assert_eq!(
                next_raw::<Margin<{ u16::MAX }>, i32>((lo, hi), (lo, hi)),
                margin_model(l, h, u16::MAX, i_min, i_max)
            );
            assert_eq!(
                next_raw::<Margin<0>, i32>((0, 0), (lo, hi)),
                margin_model(l, h, 0, i_min, i_max)
            );
        }
        for (lo, hi) in [(0, u32::MAX), (0, 0), (u32::MAX, u32::MAX)] {
            let (l, h) = (i128::from(lo), i128::from(hi));
            assert_eq!(
                next_raw::<Margin<{ u16::MAX }>, u32>((lo, hi), (lo, hi)),
                margin_model(l, h, u16::MAX, 0, u_max)
            );
            assert_eq!(
                next_raw::<Margin<0>, u32>((0, 0), (lo, hi)),
                margin_model(l, h, 0, 0, u_max)
            );
        }

        // Trigger boundary off-by-one check where keeping and retuning produce distinct bounds.
        type Tight = HysteresisMargin<49, 0>;
        assert_eq!(next_raw::<Tight, i32>((0, 100), (49, 51)), (0, 100));
        assert_eq!(next_raw::<Tight, i32>((0, 100), (48, 51)), (48, 51));
        assert_eq!(next_raw::<Tight, i32>((0, 100), (49, 52)), (49, 52));

        type Wide = HysteresisMargin<49, { u16::MAX }>;
        let inset_i = (i_max - i_min) * 49 / 100;
        let (band_lo, band_hi) = (i_min + inset_i, i_max - inset_i);
        let to_i32 = |v: i128| i32::try_from(v).expect("in range");
        assert_eq!(
            next_raw::<Wide, i32>((i32::MIN, i32::MAX), (to_i32(band_lo), to_i32(band_hi))),
            (i_min, i_max)
        );
        for observed in [(band_lo - 1, band_hi), (band_lo, band_hi + 1)] {
            assert_eq!(
                next_raw::<Wide, i32>(
                    (i32::MIN, i32::MAX),
                    (to_i32(observed.0), to_i32(observed.1)),
                ),
                margin_model(observed.0, observed.1, u16::MAX, i_min, i_max)
            );
        }

        let inset_u = u_max * 49 / 100;
        let to_u32 = |v: i128| u32::try_from(v).expect("in range");
        assert_eq!(
            next_raw::<Wide, u32>((0, u32::MAX), (to_u32(inset_u), to_u32(u_max - inset_u))),
            (0, u_max)
        );
        assert_eq!(
            next_raw::<Wide, u32>(
                (0, u32::MAX),
                (to_u32(inset_u - 1), to_u32(u_max - inset_u)),
            ),
            margin_model(inset_u - 1, u_max - inset_u, u16::MAX, 0, u_max)
        );
        assert_eq!(
            next_raw::<Wide, u32>((u32::MAX, u32::MAX), (u32::MAX, u32::MAX)),
            (u_max, u_max)
        );
        assert_eq!(
            next_raw::<ExpandOnly, u32>((u32::MAX, u32::MAX), (0, 0)),
            (0, u_max)
        );
    }

    #[test]
    fn configuration_validation_and_epoch_overflow_preserve_state() {
        let bounds = HistogramBounds::new(-2_i16, 2).expect("valid bounds");
        assert!(!crate::histogram::bins_are_valid::<0>());
        const { assert!(!<HysteresisMargin<50, 20> as RetunePolicy>::VALID) };

        let mut histogram = RetunableHistogram::<3, Checked, ExpandOnly, u32, i16>::new(bounds);
        for sample in [-3_i16, 0, 3] {
            histogram.update(sample).expect("update");
        }
        assert_eq!(
            (
                histogram.snapshot().below,
                histogram.snapshot().above,
                *histogram.snapshot().counts
            ),
            (1, 1, [0, 1, 0])
        );
        histogram.reset();
        let after_reset = histogram.snapshot();
        assert_eq!(*after_reset.counts, [0, 0, 0]);
        assert_eq!(
            (after_reset.below, after_reset.above, after_reset.samples),
            (0, 0, 0)
        );
        assert_eq!(
            (after_reset.observed, after_reset.mode, after_reset.quality),
            (None, None, Quality::Complete)
        );

        histogram.epoch = u32::MAX;
        histogram.update(1).expect("update");
        let before = histogram;
        assert_eq!(histogram.complete_epoch(), Err(Error::Overflow));
        assert_eq!(histogram, before);
    }

    #[test]
    fn checked_and_saturating_counters_and_u64_merges_behave_explicitly() {
        let bounds = HistogramBounds::new(-2_i16, 2).expect("valid bounds");
        let mut checked = RetunableHistogram::<3, Checked, ExpandOnly, u8, i16>::new(bounds);
        for _ in 0..255 {
            checked.update(0).expect("fits u8");
        }
        let before = checked;
        assert_eq!(checked.update(-1), Err(Error::Overflow));
        assert_eq!(checked, before);
        assert_eq!(checked.snapshot().quality, Quality::Complete);

        // Checked merge overflow leaves state untouched.
        let mut older = RetunableHistogram::<3, Checked, ExpandOnly, u8, i16>::new(bounds);
        let mut newer = older;
        for _ in 0..200 {
            older.update(3).expect("above");
            newer.update(-3).expect("below");
        }
        let before_merge = older;
        assert_eq!(older.merge(&newer), Err(Error::Overflow));
        assert_eq!(older, before_merge);

        // Empty-empty, bounds mismatch, and epoch mismatch merges.
        let mut empty_a = RetunableHistogram::<3, Checked, ExpandOnly, u8, i16>::new(bounds);
        let empty_b = empty_a;
        empty_a.merge(&empty_b).expect("empty+empty");
        assert_eq!(empty_a.snapshot().samples, 0);

        let other_bounds = HistogramBounds::new(-3_i16, 3).expect("valid");
        let other = RetunableHistogram::<3, Checked, ExpandOnly, u8, i16>::new(other_bounds);
        assert_eq!(empty_a.merge(&other), Err(Error::InvalidConfiguration));

        // Saturating u8 update + merge + epoch completion resets saturation.
        let mut sat = RetunableHistogram::<3, Saturating, ExpandOnly, u8, i16>::new(bounds);
        for _ in 0..256 {
            sat.update(-3).expect("saturates");
        }
        let snap = sat.snapshot();
        assert_eq!((snap.samples, snap.below), (255, 255));
        assert!(snap.quality.is_saturated());

        let mut sat_a = RetunableHistogram::<3, Saturating, ExpandOnly, u8, i16>::new(bounds);
        let mut sat_b = sat_a;
        for _ in 0..200 {
            sat_a.update(3).unwrap();
            sat_b.update(-3).unwrap();
        }
        sat_a.merge(&sat_b).unwrap();
        assert_eq!(sat_a.snapshot().samples, 255);
        assert!(sat_a.snapshot().quality.is_saturated());

        // Individual bucket counter saturates during merge (`200 + 200 -> 255`).
        let mut sat_bin_a = RetunableHistogram::<3, Saturating, ExpandOnly, u8, i16>::new(bounds);
        let mut sat_bin_b = sat_bin_a;
        for _ in 0..200 {
            sat_bin_a.update(0).unwrap();
            sat_bin_b.update(0).unwrap();
        }
        sat_bin_a.merge(&sat_bin_b).unwrap();
        assert_eq!(sat_bin_a.snapshot().samples, 255);
        assert_eq!(sat_bin_a.snapshot().counts[1], 255);
        assert!(sat_bin_a.snapshot().quality.is_saturated());

        // Pre-saturated quality propagates through empty merges in both directions.
        let mut empty_sat = RetunableHistogram::<3, Saturating, ExpandOnly, u8, i16>::new(bounds);
        let mut sat_copy = sat;
        sat_copy.merge(&empty_sat).unwrap();
        assert!(sat_copy.snapshot().quality.is_saturated());
        empty_sat.merge(&sat).unwrap();
        assert!(empty_sat.snapshot().quality.is_saturated());
        assert_eq!(empty_sat, sat);

        let outcome = sat.complete_epoch().expect("non-empty");
        assert!(outcome.completed.quality.is_saturated());
        assert_eq!(outcome.completed.below, 255);
        assert_eq!(sat.snapshot().quality, Quality::Complete);

        // u64 counter past u32::MAX (update and merge).
        let mut wide = RetunableHistogram::<3, Checked, ExpandOnly, u64, i16>::new(bounds);
        wide.update(2).unwrap();
        wide.active = Some(super::ObservedEpoch {
            samples: core::num::NonZeroU64::new(u64::from(u32::MAX)).unwrap(),
            bounds: HistogramBounds::new(2, 2).unwrap(),
        });
        wide.counts[2] = u64::from(u32::MAX);
        wide.update(2).unwrap();
        assert_eq!(wide.snapshot().samples, u64::from(u32::MAX) + 1);
        assert_eq!(wide.snapshot().counts[2], u64::from(u32::MAX) + 1);

        let mut wide_rhs = RetunableHistogram::<3, Checked, ExpandOnly, u64, i16>::new(bounds);
        wide_rhs.update(-2).unwrap();
        wide.merge(&wide_rhs).unwrap();
        let wide_snap = wide.snapshot();
        assert_eq!(wide_snap.samples, u64::from(u32::MAX) + 2);
        assert_eq!(*wide_snap.counts, [1, 0, u64::from(u32::MAX) + 1]);
        assert_eq!((wide_snap.below, wide_snap.above), (0, 0));
        assert_eq!(
            wide_snap.observed,
            Some(HistogramBounds::new(-2, 2).unwrap())
        );
    }

    #[test]
    fn retuning_across_narrow_division_limit_keeps_every_bin_exact() {
        const BINS: usize = 32;
        let narrow = crate::histogram::narrow_bin_last(BINS as u64) as u32;
        let wide = narrow + 1_000;
        let samples = [
            0,
            1,
            (narrow / 2) as i32,
            narrow as i32 - 1,
            narrow as i32,
            (narrow + 1) as i32,
            wide as i32 - 1,
            wide as i32,
        ];
        let bounds = HistogramBounds::new(0, narrow as i32).expect("valid bounds");
        let mut histogram = RetunableHistogram::<BINS, Checked, ExpandOnly, u32, i32>::new(bounds);
        for last in [narrow, wide] {
            assert_eq!(histogram.bounds().upper(), last as i32);
            for sample in samples {
                histogram.update(sample).expect("fits u32");
            }
            let raw: [i128; 8] = samples.map(i128::from);
            let (exp_counts, _, exp_above, _, _) =
                oracle_epoch::<BINS>((0, i128::from(last)), &raw);
            assert_eq!(*histogram.snapshot().counts, exp_counts);
            let outcome = histogram.complete_epoch().expect("non-empty");
            assert_eq!(outcome.completed.above, exp_above);
        }
    }

    const PRECOMP_BINS: usize = 8;
    type RuntimeH<O, P, C, S> = RetunableHistogram<PRECOMP_BINS, O, P, C, S>;
    type PrecompH<O, P, C, S> =
        RetunableHistogram<PRECOMP_BINS, O, P, C, S, PrecomputedBounds<PRECOMP_BINS, S>>;
    type PairH<O, P, C, S> = (RuntimeH<O, P, C, S>, PrecompH<O, P, C, S>);

    fn pair<O: OverflowPolicy, P: RetunePolicy, C: CounterWord, S: HistogramWord>(
        bounds: HistogramBounds<S>,
    ) -> PairH<O, P, C, S> {
        let precomputed = PrecomputedBounds::new(bounds).expect("span > BINS");
        (
            RetunableHistogram::new(bounds),
            RetunableHistogram::new(precomputed),
        )
    }

    fn drive_pair<O, P, C, S>(bounds: HistogramBounds<S>, epochs: &[&[S]]) -> bool
    where
        O: OverflowPolicy + PartialEq + core::fmt::Debug,
        P: RetunePolicy + PartialEq + core::fmt::Debug,
        C: CounterWord,
        S: HistogramWord,
    {
        let (mut runtime, mut precomputed) = pair::<O, P, C, S>(bounds);
        for samples in epochs {
            for &sample in *samples {
                let before = precomputed;
                let (left, right) = (runtime.update(sample), precomputed.update(sample));
                assert_eq!(left, right);
                if right.is_err() {
                    assert_eq!(precomputed, before);
                }
                assert_eq!(runtime.snapshot(), precomputed.snapshot());
                assert_eq!(runtime.bounds(), precomputed.bounds());
                assert_eq!(runtime.epoch(), precomputed.epoch());
            }
            let before = precomputed;
            let (left, right) = (runtime.complete_epoch(), precomputed.complete_epoch());
            match (left, right) {
                (Ok(left), Ok(right)) => assert_eq!(left, right),
                (Ok(left), Err(Error::InvalidConfiguration)) => {
                    let span =
                        left.next_bounds.upper().to_i64() - left.next_bounds.lower().to_i64();
                    assert!(span < PRECOMP_BINS as i64);
                    assert_eq!(precomputed, before);
                    return true;
                }
                (left, right) => assert_eq!(left, right),
            }
            assert_eq!(runtime.snapshot(), precomputed.snapshot());
        }
        false
    }

    #[test]
    fn precomputed_bounds_match_runtime_bounds_through_retunes_merges_and_refusals() {
        let epochs_i16: [&[i16]; 6] = [
            &[0, 10, 99, -5, 50, 100, 101, 49],
            &[-200, 300, 0, 0, 0, 7],
            &[1_000, 1_001, 1_002],
            &[i16::MIN, i16::MAX, 0],
            &[3, 4],
            &[3, 3, 4, 5],
        ];
        let epochs_i32: [&[i32]; 6] = [
            &[0, 10, 999_999, -5, 1_000_000, 1_000_001, -1_000_001],
            &[-2_000_000, 3_000_000, 0, 7],
            &[i32::MIN, i32::MAX, 0],
            &[70_000, 70_001, 70_002, 70_003],
            &[5, 6],
            &[5, 5],
        ];
        let b16 = HistogramBounds::new(0_i16, 99).unwrap();
        let b32 = HistogramBounds::new(-1_000_000_i32, 1_000_000).unwrap();

        let mut refused = 0_usize;
        refused += usize::from(drive_pair::<Checked, ExpandOnly, u32, i16>(
            b16,
            &epochs_i16,
        ));
        refused += usize::from(drive_pair::<Checked, Margin<0>, u32, i16>(b16, &epochs_i16));
        refused += usize::from(drive_pair::<Checked, Margin<25>, u32, i16>(
            b16,
            &epochs_i16,
        ));
        refused += usize::from(drive_pair::<Checked, HysteresisMargin<10, 20>, u32, i16>(
            b16,
            &epochs_i16,
        ));
        refused += usize::from(drive_pair::<Saturating, ExpandOnly, u32, i32>(
            b32,
            &epochs_i32,
        ));
        refused += usize::from(drive_pair::<Saturating, Margin<0>, u32, i32>(
            b32,
            &epochs_i32,
        ));
        refused += usize::from(drive_pair::<Saturating, Margin<25>, u32, i32>(
            b32,
            &epochs_i32,
        ));
        refused += usize::from(
            drive_pair::<Saturating, HysteresisMargin<10, 20>, u32, i32>(b32, &epochs_i32),
        );
        assert!(refused >= 2);

        // Checked and saturating u8 counters match (including empty-epoch refusal parity).
        let many = [5_i16; 300];
        let u8_epochs: [&[i16]; 4] = [&[], &many, &[-1; 300], &[0, 50, 99]];
        assert!(!drive_pair::<Checked, ExpandOnly, u8, i16>(b16, &u8_epochs));
        assert!(!drive_pair::<Saturating, ExpandOnly, u8, i16>(
            b16, &u8_epochs
        ));

        // Merge parity, overflow rejection, and epoch mismatch rejection.
        let bounds = HistogramBounds::new(-100_i16, 100).unwrap();
        let (mut older, mut older_p) = pair::<Checked, ExpandOnly, u8, i16>(bounds);
        let (mut newer, mut newer_p) = (older, older_p);
        for sample in [-100, 0, 100, 101, -101, 33] {
            older.update(sample).unwrap();
            older_p.update(sample).unwrap();
            newer.update(sample / 2).unwrap();
            newer_p.update(sample / 2).unwrap();
        }
        assert_eq!(older.merge(&newer), older_p.merge(&newer_p));
        assert_eq!(older.snapshot(), older_p.snapshot());
        for _ in 0..250 {
            let _ = newer.update(0);
            let _ = newer_p.update(0);
        }
        let before = older_p;
        assert_eq!(older.merge(&newer), older_p.merge(&newer_p));
        assert_eq!(older_p, before);

        let _ = newer_p.complete_epoch();
        assert_eq!(older_p.merge(&newer_p), Err(Error::InvalidConfiguration));

        // Exact boundary: 8 values over 8 bins refused, 9 values over 8 bins accepted.
        let (mut runtime, mut precomputed) = pair::<Checked, Margin<0>, u32, i16>(b16);
        for sample in 10..=17 {
            runtime.update(sample).unwrap();
            precomputed.update(sample).unwrap();
        }
        let before = precomputed;
        assert_eq!(
            precomputed.complete_epoch(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(precomputed, before);
        assert_eq!(
            runtime.complete_epoch().unwrap().next_bounds,
            HistogramBounds::new(10, 17).unwrap()
        );

        let (_, mut precomputed) = pair::<Checked, Margin<0>, u32, i16>(b16);
        for sample in 10..=18 {
            precomputed.update(sample).unwrap();
        }
        let outcome = precomputed.complete_epoch().unwrap();
        assert_eq!(precomputed.bounds(), outcome.next_bounds);
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn retunable_histogram_evaluates_in_const() {
        const OUTCOME: (u32, u32, u32, i16, i16) = {
            let initial = match HistogramBounds::from_i16(0, 99) {
                Ok(b) => b,
                Err(_) => panic!("valid"),
            };
            let pre = match PrecomputedBounds::<4, i16>::from_i16(initial) {
                Ok(b) => b,
                Err(_) => panic!("valid"),
            };
            let mut left = RetunableHistogram::<4, Checked, ExpandOnly, u32, i16, _>::new(pre);
            let mut right = left;
            if left.update(-10).is_err() || right.update(120).is_err() {
                panic!("update");
            }
            if left.merge(&right).is_err() {
                panic!("merge");
            }
            let outcome = match left.complete_epoch() {
                Ok(o) => o,
                Err(_) => panic!("complete"),
            };
            (
                outcome.completed.samples.get(),
                outcome.completed.below,
                outcome.completed.above,
                outcome.next_bounds.lower(),
                outcome.next_bounds.upper(),
            )
        };
        assert_eq!(OUTCOME, (2, 1, 1, -10, 120));
    }
}
