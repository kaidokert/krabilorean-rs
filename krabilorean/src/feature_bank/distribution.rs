//! Transactional increment, eviction, and merge policies for feature-bank distributions.

use core::marker::PhantomData;
use core::mem::size_of;

use crate::distribution::{Bucket, BucketView, ExactBucketView, ValueBounds};
use crate::histogram::{
    HistogramBounds, HistogramClass, LinearBounds, PrecomputedBounds, bins_are_valid, linear_bucket,
};
use crate::index::IndexBelow;
use crate::metadata::Complexity;
use crate::online::categorical::shift_insert;
use crate::online::power_of_two_buckets_are_valid;
use crate::personality::PersonalityWord;
use crate::policy::{Checked, CounterWord};
use crate::sample::{HistogramWord, SampleValue};
use crate::sealed::Internal;
use crate::{Error, Quality};

macro_rules! opt_try {
    ($value:expr) => {
        match $value {
            Some(value) => value,
            None => return None,
        }
    };
}

#[inline(always)]
const fn opt_overflow<T: Copy>(value: Option<T>) -> Result<T, Error> {
    match value {
        Some(value) => Ok(value),
        None => Err(Error::Overflow),
    }
}

/// Type identity of a feature-bank distribution policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DistributionKind {
    /// No classification or distribution state.
    Disabled,
    /// Exact inclusive fixed-range linear bins with below/above buckets.
    Linear,
    /// Exact complete-domain logarithmic buckets at type-selected resolution.
    PowerOfTwo,
    /// Exact occupied power-of-two-width bins over the complete domain.
    Sparse,
}

const _: () = assert!(size_of::<Option<DistributionKind>>() == size_of::<DistributionKind>());

c0nst::c0nst! {
    /// Sealed distribution operations used by [`IncrementalDistribution`] and feature banks over `S`.
    pub c0nst trait Distribution<S>: [c0nst] crate::sealed::BankDistribution + Copy + Eq {
        /// Reusable classification retained beside each raw ring sample.
        #[doc(hidden)]
        type Class: Copy + Eq;
        /// Owned bounded distribution state for one history.
        #[doc(hidden)]
        type State: Copy + Eq;
        /// Counter word of the counts.
        type Counter: CounterWord;
        /// Borrowed ordered bucket view of one state.
        type Snapshot<'a>: BucketView<Self::Counter, S>
        where
            Self: 'a;

        #[doc(hidden)]
        const KIND: DistributionKind;
        #[doc(hidden)]
        const COUNTER: Option<&'static str>;
        #[doc(hidden)]
        const BUCKET_SLOTS: usize;
        #[doc(hidden)]
        const CLASSIFICATION_COMPLEXITY: Complexity;
        #[doc(hidden)]
        const MUTATION_COMPLEXITY: Complexity;
        #[doc(hidden)]
        const MERGE_COMPLEXITY: Complexity;

        #[doc(hidden)]
        #[allow(private_interfaces)]
        fn empty_state(&self, internal: Internal) -> Self::State;
        #[doc(hidden)]
        #[allow(private_interfaces)]
        fn same_policy(&self, other: &Self, internal: Internal) -> bool;
        #[doc(hidden)]
        #[allow(private_interfaces)]
        fn classify(&self, sample: S, internal: Internal) -> Result<Self::Class, Error>;
        #[doc(hidden)]
        #[allow(private_interfaces)]
        fn add(
            &self,
            state: &mut Self::State,
            class: Self::Class,
            internal: Internal,
        ) -> Result<(), Error>;
        #[doc(hidden)]
        #[allow(private_interfaces)]
        fn remove(
            &self,
            state: &mut Self::State,
            class: Self::Class,
            internal: Internal,
        ) -> Result<(), Error>;
        #[doc(hidden)]
        #[allow(private_interfaces)]
        fn merge(
            &self,
            state: &mut Self::State,
            newer: &Self::State,
            internal: Internal,
        ) -> Result<(), Error>;
        #[doc(hidden)]
        #[allow(private_interfaces)]
        fn snapshot<'a>(&self, state: &'a Self::State, internal: Internal) -> Self::Snapshot<'a>;
    }
}

/// Concrete layout and work contract for an incremental distribution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IncrementalRequirements {
    /// Selected policy identity.
    pub kind: DistributionKind,
    /// Counter word name, or `None` when the policy keeps no counts.
    pub counter: Option<&'static str>,
    /// Maximum exposed bucket slots.
    pub bucket_slots: usize,
    /// Bytes in the configured policy value.
    pub policy_bytes: usize,
    /// Bytes in the owned state.
    pub state_bytes: usize,
    /// Bytes in the complete wrapper.
    pub distribution_bytes: usize,
    /// Bytes in one retained classification.
    pub classification_bytes: usize,
    /// Worst-case work to classify one sample.
    pub classification: Complexity,
    /// Worst-case work to add or remove one classification.
    pub mutation: Complexity,
    /// Worst-case merge work.
    pub merge: Complexity,
}

/// Standalone transactional state for one selected incremental distribution of `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IncrementalDistribution<D: Distribution<S>, S> {
    policy: D,
    state: D::State,
    word: PhantomData<fn() -> S>,
}

impl<D: Distribution<S>, S> IncrementalDistribution<D, S> {
    /// Returns the immutable policy configuration.
    pub const fn policy(&self) -> &D {
        &self.policy
    }

    /// Returns concrete storage and bounded-work requirements.
    pub const fn requirements(&self) -> IncrementalRequirements {
        IncrementalRequirements {
            kind: D::KIND,
            counter: D::COUNTER,
            bucket_slots: D::BUCKET_SLOTS,
            policy_bytes: size_of::<D>(),
            state_bytes: size_of::<D::State>(),
            distribution_bytes: size_of::<Self>(),
            classification_bytes: size_of::<D::Class>(),
            classification: D::CLASSIFICATION_COMPLEXITY,
            mutation: D::MUTATION_COMPLEXITY,
            merge: D::MERGE_COMPLEXITY,
        }
    }
}

c0nst::c0nst! {
    impl<D: Distribution<S>, S> IncrementalDistribution<D, S> {
        /// Creates an empty distribution from one validated policy.
        pub c0nst fn new(policy: D) -> Self
        where
            D: [c0nst] Distribution<S>,
        {
            Self {
                state: policy.empty_state(Internal::new()),
                policy,
                word: PhantomData,
            }
        }

        /// Classifies and adds one sample transactionally.
        pub c0nst fn update(&mut self, sample: S) -> Result<(), Error>
        where
            D: [c0nst] Distribution<S>,
            S: Copy,
        {
            let token = Internal::new();
            let class = const_try!(self.policy.classify(sample, token));
            self.policy.add(&mut self.state, class, token)
        }

        /// Evicts an optional outgoing sample before adding `incoming` as one transaction.
        pub c0nst fn evict_and_update(
            &mut self,
            outgoing: Option<S>,
            incoming: S,
        ) -> Result<(), Error>
        where
            D: [c0nst] Distribution<S>,
            S: Copy,
        {
            let Some(outgoing) = outgoing else {
                return self.update(incoming);
            };
            let token = Internal::new();
            let outgoing = const_try!(self.policy.classify(outgoing, token));
            let incoming = const_try!(self.policy.classify(incoming, token));
            let mut state = self.state;
            const_try!(self.policy.remove(&mut state, outgoing, token));
            const_try!(self.policy.add(&mut state, incoming, token));
            self.state = state;
            Ok(())
        }

        /// Appends exact counts from a compatible newer distribution transactionally.
        pub c0nst fn merge(&mut self, newer: &Self) -> Result<(), Error>
        where
            D: [c0nst] Distribution<S>,
        {
            let token = Internal::new();
            if !self.policy.same_policy(&newer.policy, token) {
                return Err(Error::InvalidConfiguration);
            }
            self.policy.merge(&mut self.state, &newer.state, token)
        }

        /// Returns the distribution to configured empty state.
        pub c0nst fn reset(&mut self)
        where
            D: [c0nst] Distribution<S>,
        {
            self.state = self.policy.empty_state(Internal::new());
        }

        /// Borrows ordered buckets from the current state.
        pub c0nst fn snapshot(&self) -> D::Snapshot<'_>
        where
            D: [c0nst] Distribution<S>,
        {
            self.policy.snapshot(&self.state, Internal::new())
        }
    }
}

/// Disabled distribution policy with zero-sized classification and state; `C` is the bank counter word.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NoDistribution<C>(PhantomData<fn() -> C>);

impl<C> NoDistribution<C> {
    /// Creates the disabled distribution policy.
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Empty bucket view returned by [`NoDistribution`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NoDistributionSnapshot<C, S>(PhantomData<fn() -> (C, S)>);

const _: () = assert!(size_of::<NoDistributionSnapshot<u32, i16>>() == 0);

c0nst::c0nst! {
    c0nst impl<C> crate::sealed::BankDistribution for NoDistribution<C> {}

    c0nst impl<C: CounterWord, S: SampleValue> BucketView<C, S> for NoDistributionSnapshot<C, S> {
        fn bucket_slots(&self) -> usize {
            0
        }

        fn bucket(&self, _index: usize) -> Option<Bucket<C, S>> {
            None
        }

        fn samples(&self) -> C {
            C::ZERO
        }

        fn quality(&self) -> Quality {
            Quality::Complete
        }
    }

    c0nst impl<C, S> crate::sealed::ExactBucketView for NoDistributionSnapshot<C, S> {}
    c0nst impl<C: CounterWord, S: SampleValue> ExactBucketView<C, S>
        for NoDistributionSnapshot<C, S>
    {
    }

    c0nst impl<C: CounterWord, S: SampleValue> Distribution<S> for NoDistribution<C> {
        type Class = ();
        type State = ();
        type Counter = C;
        type Snapshot<'a>
            = NoDistributionSnapshot<C, S>
        where
            Self: 'a;

        const KIND: DistributionKind = DistributionKind::Disabled;
        const COUNTER: Option<&'static str> = None;
        const BUCKET_SLOTS: usize = 0;
        const CLASSIFICATION_COMPLEXITY: Complexity = Complexity::Constant;
        const MUTATION_COMPLEXITY: Complexity = Complexity::Constant;
        const MERGE_COMPLEXITY: Complexity = Complexity::Constant;

        fn empty_state(&self, _: Internal) -> Self::State {}

        fn same_policy(&self, _other: &Self, _: Internal) -> bool {
            true
        }

        fn classify(&self, _sample: S, _: Internal) -> Result<Self::Class, Error> {
            Ok(())
        }

        fn add(&self, _state: &mut Self::State, _class: Self::Class, _: Internal) -> Result<(), Error> {
            Ok(())
        }

        fn remove(
            &self,
            _state: &mut Self::State,
            _class: Self::Class,
            _: Internal,
        ) -> Result<(), Error> {
            Ok(())
        }

        fn merge(
            &self,
            _state: &mut Self::State,
            _newer: &Self::State,
            _: Internal,
        ) -> Result<(), Error> {
            Ok(())
        }

        fn snapshot<'a>(&self, _state: &'a Self::State, _: Internal) -> Self::Snapshot<'a> {
            NoDistributionSnapshot(PhantomData)
        }
    }
}

// Packed into one `u32` (two top sentinels for below/above) to keep per-ring-slot storage <= 4 bytes.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearClass(u32);

impl LinearClass {
    const BELOW: u32 = u32::MAX;
    const ABOVE: u32 = u32::MAX - 1;
}

const _: () = assert!(size_of::<LinearClass>() <= 4);

/// Exact eviction-capable inclusive fixed-range linear histogram policy over `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearHistogram<const BINS: usize, C, S, B = HistogramBounds<S>> {
    bounds: B,
    counter: PhantomData<fn() -> (C, S)>,
}

impl<const BINS: usize, C: CounterWord, S: HistogramWord, B: LinearBounds<S>>
    LinearHistogram<BINS, C, S, B>
{
    /// Creates a policy with `1 <= BINS <= min(u32::MAX - 1, usize::MAX - 2)` and inclusive bounds.
    pub const fn new(bounds: B) -> Result<Self, Error> {
        crate::histogram::admit_linear_bounds::<BINS, S, B>();
        if !bins_are_valid::<BINS>() || BINS as u64 > LinearClass::ABOVE as u64 {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            bounds,
            counter: PhantomData,
        })
    }
}

impl<const BINS: usize, C: CounterWord, S: HistogramWord> LinearHistogram<BINS, C, S> {
    /// Returns configured inclusive bounds.
    pub const fn bounds(&self) -> HistogramBounds<S> {
        self.bounds
    }
}

impl<const BINS: usize, C: CounterWord, S: HistogramWord>
    LinearHistogram<BINS, C, S, PrecomputedBounds<BINS, S>>
{
    /// Returns configured inclusive bounds.
    pub const fn bounds(&self) -> HistogramBounds<S> {
        self.bounds.bounds()
    }
}

c0nst::c0nst! {
    impl<
        const BINS: usize,
        C: CounterWord,
        S: HistogramWord,
        B: LinearBounds<S> + crate::sealed::ConstBounds,
    > LinearHistogram<BINS, C, S, B>
    {
        /// Returns the inclusive bounds carried by the type.
        pub c0nst fn bounds(&self) -> HistogramBounds<S>
        where
            S: [c0nst] HistogramWord,
            B: [c0nst] LinearBounds<S>,
        {
            self.bounds.bounds()
        }
    }
}

/// Owned counts for one incremental linear histogram history.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearState<const BINS: usize, C> {
    counts: [C; BINS],
    below: C,
    above: C,
    samples: C,
}

/// Borrowed exact linear histogram state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearSnapshot<'a, C, S> {
    /// Configured inclusive bounds.
    pub bounds: HistogramBounds<S>,
    /// Exact in-range bin counts.
    pub counts: &'a [C],
    /// Exact below-range count.
    pub below: C,
    /// Exact above-range count.
    pub above: C,
    /// Exact represented sample count.
    pub samples: C,
}

c0nst::c0nst! {
    c0nst impl<const BINS: usize, C: CounterWord, S: HistogramWord, B: LinearBounds<S>>
        crate::sealed::BankDistribution for LinearHistogram<BINS, C, S, B>
    {
    }

    c0nst impl<C: CounterWord, S: [c0nst] HistogramWord> BucketView<C, S>
        for LinearSnapshot<'_, C, S>
    {
        fn bucket_slots(&self) -> usize {
            self.counts.len().saturating_add(2)
        }

        fn bucket(&self, index: usize) -> Option<Bucket<C, S>> {
            linear_bucket(self.bounds, self.counts, self.below, self.above, index)
        }

        fn samples(&self) -> C {
            self.samples
        }

        fn quality(&self) -> Quality {
            Quality::Complete
        }
    }

    c0nst impl<C: CounterWord, S: HistogramWord> crate::sealed::ExactBucketView
        for LinearSnapshot<'_, C, S>
    {
    }

    c0nst impl<C: CounterWord, S: [c0nst] HistogramWord> ExactBucketView<C, S>
        for LinearSnapshot<'_, C, S>
    {
    }

    c0nst impl<
        const BINS: usize,
        C: [c0nst] CounterWord,
        S: [c0nst] HistogramWord,
        B: [c0nst] LinearBounds<S>,
    > Distribution<S> for LinearHistogram<BINS, C, S, B>
    {
        type Class = LinearClass;
        type State = LinearState<BINS, C>;
        type Counter = C;
        type Snapshot<'a>
            = LinearSnapshot<'a, C, S>
        where
            Self: 'a;

        const KIND: DistributionKind = DistributionKind::Linear;
        const COUNTER: Option<&'static str> = Some(C::NAME);
        const BUCKET_SLOTS: usize = BINS.saturating_add(2);
        const CLASSIFICATION_COMPLEXITY: Complexity = Complexity::Constant;
        const MUTATION_COMPLEXITY: Complexity = Complexity::Constant;
        const MERGE_COMPLEXITY: Complexity = Complexity::LinearInCapacity;

        fn empty_state(&self, _: Internal) -> Self::State {
            LinearState {
                counts: [C::ZERO; BINS],
                below: C::ZERO,
                above: C::ZERO,
                samples: C::ZERO,
            }
        }

        fn same_policy(&self, other: &Self, _: Internal) -> bool {
            crate::sealed::LinearBounds::matches(&self.bounds, &other.bounds)
        }

        fn classify(&self, sample: S, _: Internal) -> Result<Self::Class, Error> {
            match crate::sealed::LinearBounds::classify::<BINS>(&self.bounds, sample) {
                HistogramClass::Below => Ok(LinearClass(LinearClass::BELOW)),
                // `index < BINS <= LinearClass::ABOVE`, checked by `new`.
                HistogramClass::Bin(index) => Ok(LinearClass(index.get() as u32)),
                HistogramClass::Above => Ok(LinearClass(LinearClass::ABOVE)),
            }
        }

        fn add(
            &self,
            state: &mut Self::State,
            class: Self::Class,
            _: Internal,
        ) -> Result<(), Error> {
            let samples = const_try!(opt_overflow(state.samples.checked_add(C::ONE)));
            match class.0 {
                LinearClass::BELOW => {
                    state.below = const_try!(opt_overflow(state.below.checked_add(C::ONE)));
                }
                LinearClass::ABOVE => {
                    state.above = const_try!(opt_overflow(state.above.checked_add(C::ONE)));
                }
                // Only `classify` builds a `LinearClass`, so any other value is below `BINS`.
                index => {
                    let count =
                        IndexBelow::<BINS>::clamped(index as usize).slot_mut(&mut state.counts);
                    *count = const_try!(opt_overflow(count.checked_add(C::ONE)));
                }
            }
            state.samples = samples;
            Ok(())
        }

        fn remove(
            &self,
            state: &mut Self::State,
            class: Self::Class,
            _: Internal,
        ) -> Result<(), Error> {
            let Some(samples) = state.samples.checked_sub(C::ONE) else {
                return Err(Error::ViewContractViolation);
            };
            let count = match class.0 {
                LinearClass::BELOW => &mut state.below,
                LinearClass::ABOVE => &mut state.above,
                index => IndexBelow::<BINS>::clamped(index as usize).slot_mut(&mut state.counts),
            };
            let Some(next) = count.checked_sub(C::ONE) else {
                return Err(Error::ViewContractViolation);
            };
            *count = next;
            state.samples = samples;
            Ok(())
        }

        fn merge(
            &self,
            state: &mut Self::State,
            newer: &Self::State,
            _: Internal,
        ) -> Result<(), Error> {
            let mut prospective = *state;
            prospective.samples =
                const_try!(opt_overflow(prospective.samples.checked_add(newer.samples)));
            prospective.below =
                const_try!(opt_overflow(prospective.below.checked_add(newer.below)));
            prospective.above =
                const_try!(opt_overflow(prospective.above.checked_add(newer.above)));
            let mut index = 0_usize;
            while index < BINS {
                prospective.counts[index] = const_try!(opt_overflow(
                    prospective.counts[index].checked_add(newer.counts[index]),
                ));
                index += 1;
            }
            *state = prospective;
            Ok(())
        }

        fn snapshot<'a>(&self, state: &'a Self::State, _: Internal) -> Self::Snapshot<'a> {
            LinearSnapshot {
                bounds: LinearBounds::bounds(&self.bounds),
                counts: &state.counts,
                below: state.below,
                above: state.above,
                samples: state.samples,
            }
        }
    }
}

/// Exact eviction-capable complete-domain `N`-bucket logarithmic histogram policy over `S`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PowerOfTwoHistogram<const N: usize, C, S> {
    counter: PhantomData<fn() -> (C, S)>,
}

impl<const N: usize, C: CounterWord, S: HistogramWord> Default for PowerOfTwoHistogram<N, C, S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize, C: CounterWord, S: HistogramWord> PowerOfTwoHistogram<N, C, S> {
    /// Creates a policy after checking `1 <= N <= S::POWER_OF_TWO_CELLS`.
    pub const fn new() -> Self {
        const {
            assert!(
                power_of_two_buckets_are_valid::<N, S>(),
                "N must be between 1 and S::POWER_OF_TWO_CELLS"
            )
        };
        Self {
            counter: PhantomData,
        }
    }
}

/// Owned counts for one power-of-two histogram history.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PowerOfTwoState<const N: usize, C> {
    counts: [C; N],
    samples: C,
}

/// Borrowed exact power-of-two histogram state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PowerOfTwoSnapshot<'a, const N: usize, C, S> {
    /// Exact bucket counts in value order.
    pub counts: &'a [C; N],
    /// Exact represented sample count.
    pub samples: C,
    word: PhantomData<fn() -> S>,
}

// Every word has at most 64 canonical cells, so a bucket index fits the `u8` class.
const _: () = assert!(<i32 as HistogramWord>::POWER_OF_TWO_CELLS <= u8::MAX as usize + 1);

c0nst::c0nst! {
    c0nst impl<const N: usize, C: CounterWord, S: HistogramWord> crate::sealed::BankDistribution
        for PowerOfTwoHistogram<N, C, S>
    {
    }

    c0nst impl<const N: usize, C: CounterWord, S: [c0nst] HistogramWord> BucketView<C, S>
        for PowerOfTwoSnapshot<'_, N, C, S>
    {
        fn bucket_slots(&self) -> usize {
            N
        }

        fn bucket(&self, index: usize) -> Option<Bucket<C, S>> {
            if index >= N {
                return None;
            }
            let bounds = opt_try!(
                crate::online::PowerOfTwoHistogram::<N, Checked, C, S>::bucket_bounds(index)
            );
            Some(Bucket {
                values: ValueBounds::from_histogram_bounds(bounds),
                count: self.counts[index],
            })
        }

        fn samples(&self) -> C {
            self.samples
        }

        fn quality(&self) -> Quality {
            Quality::Complete
        }
    }

    c0nst impl<const N: usize, C: CounterWord, S: HistogramWord> crate::sealed::ExactBucketView
        for PowerOfTwoSnapshot<'_, N, C, S>
    {
    }

    c0nst impl<const N: usize, C: CounterWord, S: [c0nst] HistogramWord> ExactBucketView<C, S>
        for PowerOfTwoSnapshot<'_, N, C, S>
    {
    }

    c0nst impl<const N: usize, C: [c0nst] CounterWord, S: [c0nst] HistogramWord> Distribution<S>
        for PowerOfTwoHistogram<N, C, S>
    {
        type Class = u8;
        type State = PowerOfTwoState<N, C>;
        type Counter = C;
        type Snapshot<'a>
            = PowerOfTwoSnapshot<'a, N, C, S>
        where
            Self: 'a;

        const KIND: DistributionKind = DistributionKind::PowerOfTwo;
        const COUNTER: Option<&'static str> = Some(C::NAME);
        const BUCKET_SLOTS: usize = N;
        const CLASSIFICATION_COMPLEXITY: Complexity = Complexity::Constant;
        const MUTATION_COMPLEXITY: Complexity = Complexity::Constant;
        const MERGE_COMPLEXITY: Complexity = Complexity::LinearInCapacity;

        fn empty_state(&self, _: Internal) -> Self::State {
            PowerOfTwoState {
                counts: [C::ZERO; N],
                samples: C::ZERO,
            }
        }

        fn same_policy(&self, _other: &Self, _: Internal) -> bool {
            true
        }

        fn classify(&self, sample: S, _: Internal) -> Result<Self::Class, Error> {
            // Validated `N <= POWER_OF_TWO_CELLS <= 64 <= u8::MAX`, so the bucket index fits `u8`.
            Ok(crate::online::PowerOfTwoHistogram::<N, Checked, C, S>::bucket_index(sample) as u8)
        }

        fn add(
            &self,
            state: &mut Self::State,
            class: Self::Class,
            _: Internal,
        ) -> Result<(), Error> {
            let samples = const_try!(opt_overflow(state.samples.checked_add(C::ONE)));
            let count = IndexBelow::<N>::clamped(class as usize).slot_mut(&mut state.counts);
            *count = const_try!(opt_overflow(count.checked_add(C::ONE)));
            state.samples = samples;
            Ok(())
        }

        fn remove(
            &self,
            state: &mut Self::State,
            class: Self::Class,
            _: Internal,
        ) -> Result<(), Error> {
            let Some(samples) = state.samples.checked_sub(C::ONE) else {
                return Err(Error::ViewContractViolation);
            };
            let count = IndexBelow::<N>::clamped(class as usize).slot_mut(&mut state.counts);
            let Some(next) = count.checked_sub(C::ONE) else {
                return Err(Error::ViewContractViolation);
            };
            *count = next;
            state.samples = samples;
            Ok(())
        }

        fn merge(
            &self,
            state: &mut Self::State,
            newer: &Self::State,
            _: Internal,
        ) -> Result<(), Error> {
            let mut prospective = *state;
            prospective.samples =
                const_try!(opt_overflow(prospective.samples.checked_add(newer.samples)));
            let mut index = 0_usize;
            while index < N {
                prospective.counts[index] = const_try!(opt_overflow(
                    prospective.counts[index].checked_add(newer.counts[index]),
                ));
                index += 1;
            }
            *state = prospective;
            Ok(())
        }

        fn snapshot<'a>(&self, state: &'a Self::State, _: Internal) -> Self::Snapshot<'a> {
            PowerOfTwoSnapshot {
                counts: &state.counts,
                samples: state.samples,
                word: PhantomData,
            }
        }
    }
}

/// Exact sparse bins over the complete domain of `S`, each `2^SHIFT` sample values wide.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SparseHistogram<const SLOTS: usize, const SHIFT: u32, C, S> {
    counter: PhantomData<fn() -> (C, S)>,
}

impl<const SLOTS: usize, const SHIFT: u32, C: CounterWord, S: PersonalityWord> Default
    for SparseHistogram<SLOTS, SHIFT, C, S>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const SLOTS: usize, const SHIFT: u32, C: CounterWord, S: PersonalityWord>
    SparseHistogram<SLOTS, SHIFT, C, S>
{
    /// Creates a nonzero-capacity sparse policy with `SHIFT < S::BITS`.
    pub const fn new() -> Self {
        const {
            assert!(
                SLOTS > 0 && SHIFT < S::BITS,
                "SparseHistogram needs SLOTS >= 1 and SHIFT < S::BITS"
            )
        };
        Self {
            counter: PhantomData,
        }
    }

    /// Returns the exact integer width of every sparse bin (`2^SHIFT`).
    pub const fn bin_width(&self) -> u32 {
        1_u32 << SHIFT
    }
}

/// Owned sorted sparse-bin state with keys `K`.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SparseState<const SLOTS: usize, C, K> {
    keys: [K; SLOTS],
    counts: [C; SLOTS],
    occupied: usize,
    samples: C,
}

/// One occupied exact sparse bin of `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SparseBin<C: CounterWord, S: PersonalityWord> {
    /// Stable bin index `(x - S::MIN) >> SHIFT`.
    pub key: S::Distance,
    /// Exact represented sample-value bounds.
    pub values: ValueBounds<S>,
    /// Exact nonzero count in this bin.
    pub count: C::NonZero,
}

const _: () = assert!(
    size_of::<Option<SparseBin<u8, i16>>>() == size_of::<SparseBin<u8, i16>>()
        && size_of::<Option<SparseBin<u16, i16>>>() == size_of::<SparseBin<u16, i16>>()
        && size_of::<Option<SparseBin<u32, i16>>>() == size_of::<SparseBin<u32, i16>>()
        && size_of::<Option<SparseBin<u64, i16>>>() == size_of::<SparseBin<u64, i16>>()
);

/// Borrowed sorted exact sparse histogram.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SparseSnapshot<'a, const SHIFT: u32, C, S: PersonalityWord> {
    keys: &'a [S::Distance],
    counts: &'a [C],
    /// Number of occupied sorted bins.
    pub occupied: usize,
    /// Exact represented sample count.
    pub samples: C,
}

impl<const SHIFT: u32, C: CounterWord, S: PersonalityWord> SparseSnapshot<'_, SHIFT, C, S> {
    /// Returns the slot capacity.
    pub const fn capacity(&self) -> usize {
        self.keys.len()
    }
}

c0nst::c0nst! {
    impl<const SHIFT: u32, C: CounterWord, S: PersonalityWord> SparseSnapshot<'_, SHIFT, C, S> {
        /// Returns one occupied bin by increasing key.
        pub c0nst fn bin(&self, index: usize) -> Option<SparseBin<C, S>>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] PersonalityWord,
        {
            if index >= self.occupied {
                return None;
            }
            let key = opt_try!(slice_at(self.keys, index));
            let count = opt_try!(opt_try!(slice_at(self.counts, index)).into_nonzero());
            Some(SparseBin {
                key,
                values: opt_try!(sparse_bucket_bounds::<SHIFT, S>(key)),
                count,
            })
        }
    }

    c0nst impl<const SHIFT: u32, C: [c0nst] CounterWord, S: [c0nst] PersonalityWord> BucketView<C, S>
        for SparseSnapshot<'_, SHIFT, C, S>
    {
        fn bucket_slots(&self) -> usize {
            self.occupied
        }

        fn bucket(&self, index: usize) -> Option<Bucket<C, S>> {
            let bin = opt_try!(self.bin(index));
            Some(Bucket {
                values: bin.values,
                count: C::nonzero_get(bin.count),
            })
        }

        fn samples(&self) -> C {
            self.samples
        }

        fn quality(&self) -> Quality {
            Quality::Complete
        }
    }

    c0nst impl<const SHIFT: u32, C: [c0nst] CounterWord, S: [c0nst] PersonalityWord>
        crate::sealed::ExactBucketView for SparseSnapshot<'_, SHIFT, C, S>
    {
    }

    c0nst impl<const SHIFT: u32, C: [c0nst] CounterWord, S: [c0nst] PersonalityWord>
        ExactBucketView<C, S> for SparseSnapshot<'_, SHIFT, C, S>
    {
    }

    c0nst impl<const SLOTS: usize, const SHIFT: u32, C: CounterWord, S: PersonalityWord>
        crate::sealed::BankDistribution for SparseHistogram<SLOTS, SHIFT, C, S>
    {
    }

    c0nst impl<
        const SLOTS: usize,
        const SHIFT: u32,
        C: [c0nst] CounterWord,
        S: [c0nst] PersonalityWord,
    > Distribution<S> for SparseHistogram<SLOTS, SHIFT, C, S>
    {
        type Class = S::Distance;
        type State = SparseState<SLOTS, C, S::Distance>;
        type Counter = C;
        type Snapshot<'a>
            = SparseSnapshot<'a, SHIFT, C, S>
        where
            Self: 'a;

        const KIND: DistributionKind = DistributionKind::Sparse;
        const COUNTER: Option<&'static str> = Some(C::NAME);
        const BUCKET_SLOTS: usize = SLOTS;
        const CLASSIFICATION_COMPLEXITY: Complexity = Complexity::Constant;
        const MUTATION_COMPLEXITY: Complexity = Complexity::LinearInCapacity;
        const MERGE_COMPLEXITY: Complexity = Complexity::CapacitySquared;

        fn empty_state(&self, _: Internal) -> Self::State {
            SparseState {
                keys: [zero_key::<S>(); SLOTS],
                counts: [C::ZERO; SLOTS],
                occupied: 0,
                samples: C::ZERO,
            }
        }

        fn same_policy(&self, _other: &Self, _: Internal) -> bool {
            true
        }

        fn classify(&self, sample: S, _: Internal) -> Result<Self::Class, Error> {
            // `MIN` is a multiple of `2^SHIFT` (`SHIFT < S::BITS`), so `(x - MIN) >> SHIFT` equals
            // the distance between the two arithmetic-shifted words, both in `S::RAW_MIN..=S::RAW_MAX`.
            let token = Internal::new();
            let floor =
                <S as crate::sealed::SampleWord>::from_raw_i64(sample.to_i64() >> SHIFT, token);
            let origin =
                <S as crate::sealed::SampleWord>::from_raw_i64(S::MIN.to_i64() >> SHIFT, token);
            Ok(floor.distance(origin))
        }

        fn add(
            &self,
            state: &mut Self::State,
            class: Self::Class,
            _: Internal,
        ) -> Result<(), Error> {
            sparse_add_count::<SLOTS, C, S>(state, class, C::ONE)
        }

        fn remove(
            &self,
            state: &mut Self::State,
            class: Self::Class,
            _: Internal,
        ) -> Result<(), Error> {
            let (active_keys, active_counts) =
                const_try!(active_sparse(&state.keys, &state.counts, state.occupied));
            let SparseSlot::Existing { index, count } =
                sparse_locate::<C, S>(active_keys, active_counts, class)
            else {
                return Err(Error::ViewContractViolation);
            };
            let Some(samples) = state.samples.checked_sub(C::ONE) else {
                return Err(Error::ViewContractViolation);
            };
            let Some(next) = count.checked_sub(C::ONE) else {
                return Err(Error::ViewContractViolation);
            };
            if next.to_u64() == 0 {
                sparse_remove_at(
                    &mut state.keys,
                    &mut state.counts,
                    state.occupied,
                    index,
                    zero_key::<S>(),
                    C::ZERO,
                );
                state.occupied -= 1;
            } else if let Some((_, [cell, ..])) = state.counts.split_at_mut_checked(index) {
                *cell = next;
            }
            state.samples = samples;
            Ok(())
        }

        fn merge(
            &self,
            state: &mut Self::State,
            newer: &Self::State,
            _: Internal,
        ) -> Result<(), Error> {
            let (mut key_rest, mut count_rest) =
                const_try!(active_sparse(&newer.keys, &newer.counts, newer.occupied));
            let mut prospective = *state;
            while let ([key, k_tail @ ..], [count, c_tail @ ..]) = (key_rest, count_rest) {
                const_try!(sparse_add_count::<SLOTS, C, S>(
                    &mut prospective,
                    *key,
                    *count,
                ));
                key_rest = k_tail;
                count_rest = c_tail;
            }
            *state = prospective;
            Ok(())
        }

        fn snapshot<'a>(&self, state: &'a Self::State, _: Internal) -> Self::Snapshot<'a> {
            SparseSnapshot {
                keys: &state.keys,
                counts: &state.counts,
                occupied: state.occupied,
                samples: state.samples,
            }
        }
    }

    /// Returns exact sparse-bin value bounds for one key, or `None` past the word's last bin.
    pub c0nst fn sparse_bucket_bounds<const SHIFT: u32, S: [c0nst] PersonalityWord>(
        key: S::Distance,
    ) -> Option<ValueBounds<S>> {
        if SHIFT >= S::BITS {
            return None;
        }
        let width = 1_u64 << SHIFT;
        let values = 1_u64 << S::BITS;
        let lower_biased = (S::distance_to_u32(key) as u64) * width;
        if lower_biased >= values {
            return None;
        }
        // `width` divides `values = 2^S::BITS`, so `lower_biased <= upper_biased < values`.
        let upper_biased = lower_biased + (width - 1);
        let min = S::MIN.to_i64();
        let token = Internal::new();
        let lower =
            <S as crate::sealed::SampleWord>::from_raw_i64(min + lower_biased as i64, token);
        let upper =
            <S as crate::sealed::SampleWord>::from_raw_i64(min + upper_biased as i64, token);
        Some(ValueBounds::from_ordered(lower, upper))
    }

    c0nst fn zero_key<S: [c0nst] PersonalityWord>() -> S::Distance {
        S::ZERO.distance(S::ZERO)
    }

    c0nst fn sparse_locate<C: Copy, S: [c0nst] PersonalityWord>(
        keys: &[S::Distance],
        counts: &[C],
        key: S::Distance,
    ) -> SparseSlot<C> {
        let target = S::distance_to_u32(key);
        let mut index = 0_usize;
        let mut key_rest = keys;
        let mut count_rest = counts;
        while let ([current, k_tail @ ..], [count, c_tail @ ..]) = (key_rest, count_rest) {
            let value = S::distance_to_u32(*current);
            if value >= target {
                return if value > target {
                    SparseSlot::Insert { index }
                } else {
                    SparseSlot::Existing {
                        index,
                        count: *count,
                    }
                };
            }
            index += 1;
            key_rest = k_tail;
            count_rest = c_tail;
        }
        SparseSlot::Insert { index }
    }

    c0nst fn sparse_add_count<
        const SLOTS: usize,
        C: [c0nst] CounterWord,
        S: [c0nst] PersonalityWord,
    >(
        state: &mut SparseState<SLOTS, C, S::Distance>,
        key: S::Distance,
        count: C,
    ) -> Result<(), Error> {
        let (active_keys, active_counts) =
            const_try!(active_sparse(&state.keys, &state.counts, state.occupied));
        match sparse_locate::<C, S>(active_keys, active_counts, key) {
            SparseSlot::Existing {
                index,
                count: current,
            } => {
                let next_count = const_try!(opt_overflow(current.checked_add(count)));
                let next_samples = const_try!(opt_overflow(state.samples.checked_add(count)));
                if let Some((_, [cell, ..])) = state.counts.split_at_mut_checked(index) {
                    *cell = next_count;
                }
                state.samples = next_samples;
            }
            SparseSlot::Insert { index } => {
                if state.occupied == SLOTS {
                    return Err(Error::CapacityExceeded);
                }
                let next_samples = const_try!(opt_overflow(state.samples.checked_add(count)));
                let new_occupied = state.occupied + 1;
                sparse_insert_at(
                    &mut state.keys,
                    &mut state.counts,
                    new_occupied,
                    index,
                    key,
                    count,
                );
                state.occupied = new_occupied;
                state.samples = next_samples;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum SparseSlot<C> {
    Existing { index: usize, count: C },
    Insert { index: usize },
}

const fn slice_at<T: Copy>(slice: &[T], index: usize) -> Option<T> {
    match slice.split_at_checked(index) {
        Some((_, [value, ..])) => Some(*value),
        _ => None,
    }
}

const fn active_sparse<'a, C, K>(
    keys: &'a [K],
    counts: &'a [C],
    occupied: usize,
) -> Result<(&'a [K], &'a [C]), Error> {
    match (
        keys.split_at_checked(occupied),
        counts.split_at_checked(occupied),
    ) {
        (Some((active_keys, _)), Some((active_counts, _))) => Ok((active_keys, active_counts)),
        _ => Err(Error::ViewContractViolation),
    }
}

#[inline(always)]
const fn sparse_insert_at<C: Copy, K: Copy>(
    keys: &mut [K],
    counts: &mut [C],
    new_occupied: usize,
    index: usize,
    key: K,
    count: C,
) {
    if let (Some((active_keys, _)), Some((active_counts, _))) = (
        keys.split_at_mut_checked(new_occupied),
        counts.split_at_mut_checked(new_occupied),
    ) && let (Some((_, key_tail)), Some((_, count_tail))) = (
        active_keys.split_at_mut_checked(index),
        active_counts.split_at_mut_checked(index),
    ) {
        shift_insert(key_tail, key);
        shift_insert(count_tail, count);
    }
}

#[inline(always)]
const fn sparse_remove_at<C: Copy, K: Copy>(
    keys: &mut [K],
    counts: &mut [C],
    occupied: usize,
    index: usize,
    zero_key: K,
    zero_count: C,
) {
    if let (Some((active_keys, _)), Some((active_counts, _))) = (
        keys.split_at_mut_checked(occupied),
        counts.split_at_mut_checked(occupied),
    ) && let (Some((_, key_tail)), Some((_, count_tail))) = (
        active_keys.split_at_mut_checked(index),
        active_counts.split_at_mut_checked(index),
    ) {
        shift_remove(key_tail, zero_key);
        shift_remove(count_tail, zero_count);
    }
}

// Removes the first element, shifts the tail left by one, and clears the vacated final slot.
#[inline(always)]
const fn shift_remove<T: Copy>(mut slice: &mut [T], fill: T) {
    while let [first, rest @ ..] = slice {
        match rest {
            [next, ..] => *first = *next,
            [] => *first = fill,
        }
        slice = rest;
    }
}

#[cfg(test)]
mod tests {
    use const_fixed::FixedI16;
    use const_fixed::types::extra::U8;

    use super::*;
    use crate::histogram::const_bounds_tests::samples;
    use crate::histogram::{ConstBounds, ConstFixedBounds, HistogramBounds, PrecomputedBounds};
    use crate::sample::HistogramWord;

    #[test]
    fn no_distribution_and_linear_classes_enforce_bounds_and_transactionality() {
        let token = Internal::new();
        let mut none =
            IncrementalDistribution::<NoDistribution<u16>, i16>::new(NoDistribution::new());
        assert_eq!(none.policy(), &NoDistribution::<u16>::new());
        let req = none.requirements();
        assert_eq!(req.kind, DistributionKind::Disabled);
        assert_eq!(req.counter, None);
        assert_eq!(req.bucket_slots, 0);
        assert_eq!(req.state_bytes, 0);
        assert_eq!(req.classification_bytes, 0);
        assert_eq!(req.classification, Complexity::Constant);
        assert_eq!(req.mutation, Complexity::Constant);
        assert_eq!(req.merge, Complexity::Constant);
        none.update(7).unwrap();
        none.evict_and_update(Some(7), 9).unwrap();
        let other_none = IncrementalDistribution::new(NoDistribution::<u16>::new());
        none.merge(&other_none).unwrap();
        let snap = none.snapshot();
        assert_eq!(snap.bucket_slots(), 0);
        assert_eq!(snap.bucket(0), None);
        assert_eq!(snap.samples(), 0);
        assert_eq!(snap.quality(), Quality::Complete);
        none.reset();

        assert_eq!(size_of::<LinearClass>(), 4);
        let bounds = HistogramBounds::new(-8_i16, 7).unwrap();
        assert_eq!(
            LinearHistogram::<0, u32, i16>::new(bounds),
            Err(Error::InvalidConfiguration)
        );
        const MAX_BINS: usize = if usize::MAX - 2 < u32::MAX as usize - 1 {
            usize::MAX - 2
        } else {
            u32::MAX as usize - 1
        };
        assert!(LinearHistogram::<MAX_BINS, u32, i16>::new(bounds).is_ok());
        assert_eq!(
            LinearHistogram::<{ MAX_BINS + 1 }, u32, i16>::new(bounds),
            Err(Error::InvalidConfiguration)
        );

        let policy = LinearHistogram::<4, u8, i16>::new(bounds).unwrap();
        assert_eq!(policy.bounds(), bounds);
        let mut dist = IncrementalDistribution::new(policy);
        let lreq = dist.requirements();
        assert_eq!(lreq.kind, DistributionKind::Linear);
        assert_eq!(lreq.counter, Some("u8"));
        assert_eq!(lreq.bucket_slots, 6);
        assert_eq!(lreq.merge, Complexity::LinearInCapacity);

        for sample in [-9_i16, -8, -1, 0, 7, 8, 8] {
            dist.update(sample).unwrap();
        }
        let lsnap = dist.snapshot();
        assert_eq!(lsnap.counts, &[1, 1, 1, 1]);
        assert_eq!((lsnap.below, lsnap.above, lsnap.samples), (1, 2, 7));
        assert_eq!(lsnap.bucket_slots(), 6);
        assert_eq!(lsnap.bucket(0).unwrap().count, 1);
        assert_eq!(lsnap.quality(), Quality::Complete);

        dist.evict_and_update(Some(8), -9).unwrap();
        assert_eq!((dist.snapshot().below, dist.snapshot().above), (2, 1));
        assert_eq!(dist.evict_and_update(None, 0), Ok(()));
        assert_eq!(dist.snapshot().samples, 8);
        assert_eq!(dist.snapshot().counts, &[1, 1, 2, 1]);

        // Mismatched bounds refuse merge transactionally.
        let other = IncrementalDistribution::new(
            LinearHistogram::<4, u8, i16>::new(HistogramBounds::new(0_i16, 15).unwrap()).unwrap(),
        );
        let before = dist;
        assert_eq!(dist.merge(&other), Err(Error::InvalidConfiguration));
        assert_eq!(dist, before);

        // Underflow on empty / absent bucket is transactional.
        let mut empty_lin = IncrementalDistribution::new(policy);
        assert_eq!(
            empty_lin.evict_and_update(Some(-9), 0),
            Err(Error::ViewContractViolation)
        );
        empty_lin.update(0).unwrap();
        let snap_lin = empty_lin;
        assert_eq!(
            empty_lin.evict_and_update(Some(-9), 0),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(empty_lin, snap_lin);

        // Counter overflow on below/above/bin leaves state untouched; eviction at `C::MAX` succeeds.
        let mut cap = IncrementalDistribution::new(policy);
        for _ in 0..255 {
            cap.update(-9).unwrap();
        }
        let full_cap = cap;
        assert_eq!(cap.update(-9), Err(Error::Overflow));
        assert_eq!(cap.update(9), Err(Error::Overflow));
        assert_eq!(cap, full_cap);
        cap.evict_and_update(Some(-9), 9).unwrap();
        assert_eq!(
            (
                cap.snapshot().below,
                cap.snapshot().above,
                cap.snapshot().samples
            ),
            (254, 1, 255)
        );

        // Wider counter widths (`u16`, `u32`, `u64`) on stable.
        let mut lin16 =
            IncrementalDistribution::new(LinearHistogram::<4, u16, i16>::new(bounds).unwrap());
        lin16.update(0).unwrap();
        assert_eq!(lin16.requirements().counter, Some("u16"));
        let mut lin32 =
            IncrementalDistribution::new(LinearHistogram::<4, u32, i16>::new(bounds).unwrap());
        lin32.update(0).unwrap();
        assert_eq!(lin32.requirements().counter, Some("u32"));
        let mut lin64 =
            IncrementalDistribution::new(LinearHistogram::<4, u64, i16>::new(bounds).unwrap());
        lin64.update(0).unwrap();
        assert_eq!(lin64.requirements().counter, Some("u64"));

        // Direct trait checks for `add` overflow when `below`/`above`/`bin` saturate.
        let mut state = policy.empty_state(token);
        state.below = u8::MAX;
        assert_eq!(
            policy.add(&mut state, LinearClass(LinearClass::BELOW), token),
            Err(Error::Overflow)
        );
        state.above = u8::MAX;
        assert_eq!(
            policy.add(&mut state, LinearClass(LinearClass::ABOVE), token),
            Err(Error::Overflow)
        );
        cap.reset();
        assert_eq!(cap.snapshot().samples(), 0);
    }

    #[test]
    fn power_of_two_and_sparse_distributions_track_eviction_merges_and_all_words() {
        // PowerOfTwoHistogram across `update`, `evict_and_update`, `merge`, `reset`, and errors.
        let pot_policy = PowerOfTwoHistogram::<16, u8, i16>::default();
        let mut pot = IncrementalDistribution::new(pot_policy);
        let preq = pot.requirements();
        assert_eq!(preq.kind, DistributionKind::PowerOfTwo);
        assert_eq!(preq.counter, Some("u8"));
        assert_eq!(preq.bucket_slots, 16);
        assert_eq!(preq.merge, Complexity::LinearInCapacity);

        assert_eq!(
            pot.evict_and_update(Some(0), 1),
            Err(Error::ViewContractViolation)
        );
        for sample in [i16::MIN, -100, -1, 0, 1, 100, i16::MAX] {
            pot.update(sample).unwrap();
        }
        assert_eq!(pot.snapshot().bucket_slots(), 16);
        assert_eq!(pot.snapshot().samples(), 7);
        assert_eq!(pot.snapshot().quality(), Quality::Complete);
        assert!(pot.snapshot().bucket(0).is_some());
        assert_eq!(pot.snapshot().bucket(16), None);

        let before_bad_evict = pot;
        let missing_sample = 5_000_i16;
        assert_eq!(
            pot.evict_and_update(Some(missing_sample), 0),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(pot, before_bad_evict);
        pot.evict_and_update(Some(i16::MIN), i16::MAX).unwrap();

        let mut pot2 = IncrementalDistribution::new(pot_policy);
        pot2.update(0).unwrap();
        pot.merge(&pot2).unwrap();
        assert_eq!(pot.snapshot().samples(), 8);

        for _ in 0..247 {
            pot.update(0).unwrap();
        }
        let full_pot = pot;
        assert_eq!(pot.update(0), Err(Error::Overflow));
        assert_eq!(pot.merge(&pot2), Err(Error::Overflow));
        assert_eq!(pot, full_pot);
        pot.evict_and_update(Some(0), i16::MIN).unwrap();
        assert_eq!(pot.snapshot().samples(), u8::MAX);
        pot.reset();
        assert_eq!(pot.snapshot().samples(), 0);

        // PowerOfTwoHistogram parity against `online::PowerOfTwoHistogram` across integer and
        // fixed-point words, including `N = 1` and full `N = 64` resolution on `i32`.
        fn check_pot_parity<const N: usize, C: CounterWord, S: HistogramWord>(inputs: &[S]) {
            let mut inc = IncrementalDistribution::new(PowerOfTwoHistogram::<N, C, S>::new());
            let mut online = crate::online::PowerOfTwoHistogram::<N, Checked, C, S>::new();
            for &sample in inputs {
                inc.update(sample).unwrap();
                online.update(sample).unwrap();
            }
            let inc_snap = inc.snapshot();
            let online_snap = online.snapshot();
            assert_eq!(inc_snap.bucket_slots(), online_snap.bucket_slots());
            assert_eq!(inc_snap.samples(), online_snap.samples());
            for i in 0..N {
                assert_eq!(inc_snap.bucket(i), online_snap.bucket(i));
            }
        }
        check_pot_parity::<1, u16, i8>(&[i8::MIN, -1, 0, 1, i8::MAX]);
        check_pot_parity::<16, u16, i8>(&[i8::MIN, -64, -1, 0, 1, 64, i8::MAX]);
        check_pot_parity::<8, u16, u8>(&[0, 1, 2, 15, 128, u8::MAX]);
        check_pot_parity::<16, u32, u16>(&[0, 1, 100, 10_000, u16::MAX]);
        check_pot_parity::<64, u64, i32>(&[i32::MIN, -1_000_000, -1, 0, 1, 1_000_000, i32::MAX]);
        check_pot_parity::<32, u32, u32>(&[0, 1, 1_000, 1_000_000, u32::MAX]);
        check_pot_parity::<16, u16, FixedI16<U8>>(&[
            FixedI16::<U8>::from_bits(i16::MIN),
            FixedI16::<U8>::from_bits(-256),
            FixedI16::<U8>::from_bits(0),
            FixedI16::<U8>::from_bits(256),
            FixedI16::<U8>::from_bits(i16::MAX),
        ]);

        // SparseHistogram across all 6 `PersonalityWord` types.
        fn check_sparse<S: PersonalityWord>() {
            let policy = SparseHistogram::<3, 2, u8, S>::default();
            assert_eq!(policy.bin_width(), 4);
            let mut sp = IncrementalDistribution::new(policy);
            let sreq = sp.requirements();
            assert_eq!(sreq.kind, DistributionKind::Sparse);
            assert_eq!(sreq.counter, Some("u8"));
            assert_eq!(sreq.bucket_slots, 3);
            assert_eq!(sreq.mutation, Complexity::LinearInCapacity);
            assert_eq!(sreq.merge, Complexity::CapacitySquared);

            let mid = S::try_from_i64(S::MIN.to_i64() + 16).unwrap();
            let fourth = S::try_from_i64(S::MIN.to_i64() + 32).unwrap();

            // Insert out of order to exercise right-shift insertion, then fill all 3 slots.
            sp.update(S::MAX).unwrap();
            sp.update(S::MIN).unwrap();
            sp.update(mid).unwrap();
            sp.update(S::MAX).unwrap();
            let snap = sp.snapshot();
            assert_eq!(snap.capacity(), 3);
            assert_eq!(snap.bucket_slots(), 3);
            assert_eq!(snap.samples(), 4);
            assert_eq!(snap.quality(), Quality::Complete);
            assert_eq!(snap.bin(3), None);
            assert_eq!(snap.bucket(3), None);
            let b0 = snap.bin(0).unwrap();
            assert_eq!(S::distance_to_u32(b0.key), 0);
            assert_eq!(b0.values.lower(), S::MIN);
            assert_eq!(b0.count.get(), 1);
            let b2 = snap.bin(2).unwrap();
            assert_eq!(b2.values.upper(), S::MAX);
            assert_eq!(b2.count.get(), 2);
            assert_eq!(snap.bucket(2).unwrap().count, 2);

            let full_sp = sp;
            assert_eq!(sp.update(fourth), Err(Error::CapacityExceeded));
            assert_eq!(sp, full_sp);

            // Evicting 1 from a count-2 bin keeps the slot occupied, so adding a new key fails
            // `CapacityExceeded` and rolls back the prior removal completely.
            assert_eq!(
                sp.evict_and_update(Some(S::MAX), fourth),
                Err(Error::CapacityExceeded)
            );
            assert_eq!(sp, full_sp);

            // Eviction runs first, freeing a count-1 slot for `fourth` in a full table.
            sp.evict_and_update(Some(S::MIN), fourth).unwrap();
            assert_eq!(sp.snapshot().occupied, 3);
            assert_eq!(sp.snapshot().samples(), 4);

            // Removing one from a count-2 bin keeps the slot; removing from a missing bin fails.
            sp.evict_and_update(Some(S::MAX), S::MAX).unwrap();
            let before_missing = sp;
            assert_eq!(
                sp.evict_and_update(Some(S::MIN), S::MAX),
                Err(Error::ViewContractViolation)
            );
            assert_eq!(sp, before_missing);

            // Merging sums matching keys, inserts new keys, and rolls back on mid-merge errors.
            let mut sp2 = IncrementalDistribution::new(policy);
            sp2.update(S::MAX).unwrap();
            sp.merge(&sp2).unwrap();
            assert_eq!(sp.snapshot().samples(), 5);

            // Mid-merge `CapacityExceeded` after an earlier matching key was summed rolls back:
            // `mid` precedes `fifth`, so `mid` increments first before `fifth` overflows `SLOTS`.
            let fifth = S::try_from_i64(S::MIN.to_i64() + 64).unwrap();
            let mut sp_cap = IncrementalDistribution::new(policy);
            sp_cap.update(mid).unwrap();
            sp_cap.update(fifth).unwrap();
            let before_cap_merge = sp;
            assert_eq!(sp.merge(&sp_cap), Err(Error::CapacityExceeded));
            assert_eq!(sp, before_cap_merge);

            // Merging a disjoint new key into a non-full table inserts it in sorted order.
            let mut dst = IncrementalDistribution::new(policy);
            dst.update(mid).unwrap();
            let mut src = IncrementalDistribution::new(policy);
            src.update(S::MIN).unwrap();
            src.update(S::MAX).unwrap();
            dst.merge(&src).unwrap();
            assert_eq!(dst.snapshot().occupied, 3);
            assert_eq!(dst.snapshot().samples(), 3);
            assert_eq!(dst.snapshot().bin(0).unwrap().values.lower(), S::MIN);
            assert_eq!(dst.snapshot().bin(2).unwrap().values.upper(), S::MAX);

            // Out-of-range key and invalid shift return `None`.
            assert_eq!(sparse_bucket_bounds::<32, S>(zero_key::<S>()), None);
            if S::BITS < 32 {
                let bad_key = S::MAX.distance(S::MIN);
                assert_eq!(sparse_bucket_bounds::<2, S>(bad_key), None);
            }
            sp.reset();
            assert_eq!(sp.snapshot().samples(), 0);
        }

        check_sparse::<i8>();
        check_sparse::<i16>();
        check_sparse::<i32>();
        check_sparse::<u8>();
        check_sparse::<u16>();
        check_sparse::<u32>();

        // Extreme `SHIFT = S::BITS - 1` (two half-domain bins) and `SHIFT = 0` (single-value bins).
        let mut s8_half = IncrementalDistribution::new(SparseHistogram::<2, 7, u16, i8>::new());
        s8_half.update(i8::MIN).unwrap();
        s8_half.update(-1).unwrap();
        s8_half.update(0).unwrap();
        s8_half.update(i8::MAX).unwrap();
        assert_eq!(s8_half.snapshot().occupied, 2);
        assert_eq!(
            (
                s8_half.snapshot().bin(0).unwrap().values.lower(),
                s8_half.snapshot().bin(0).unwrap().values.upper(),
            ),
            (i8::MIN, -1)
        );
        assert_eq!(
            (
                s8_half.snapshot().bin(1).unwrap().values.lower(),
                s8_half.snapshot().bin(1).unwrap().values.upper(),
            ),
            (0, i8::MAX)
        );

        let mut s32_half = IncrementalDistribution::new(SparseHistogram::<2, 31, u64, u32>::new());
        s32_half.update(0).unwrap();
        s32_half.update(u32::MAX).unwrap();
        assert_eq!(s32_half.snapshot().occupied, 2);
        assert_eq!(
            s32_half.snapshot().bin(0).unwrap().values.upper(),
            i32::MAX as u32
        );
        assert_eq!(
            s32_half.snapshot().bin(1).unwrap().values.lower(),
            (i32::MAX as u32) + 1
        );

        let mut s32_unit = IncrementalDistribution::new(SparseHistogram::<2, 0, u32, i32>::new());
        s32_unit.update(i32::MIN).unwrap();
        s32_unit.update(i32::MAX).unwrap();
        assert_eq!(
            (
                s32_unit.snapshot().bin(0).unwrap().values.lower(),
                s32_unit.snapshot().bin(0).unwrap().values.upper(),
            ),
            (i32::MIN, i32::MIN)
        );
        assert_eq!(
            (
                s32_unit.snapshot().bin(1).unwrap().values.lower(),
                s32_unit.snapshot().bin(1).unwrap().values.upper(),
            ),
            (i32::MAX, i32::MAX)
        );

        // Full-`u8::MAX` eviction and mid-merge `Overflow` rollback on `SparseHistogram`.
        let mut full_sp_u8 = IncrementalDistribution::new(SparseHistogram::<2, 0, u8, i16>::new());
        for _ in 0..255 {
            full_sp_u8.update(0).unwrap();
        }
        full_sp_u8.evict_and_update(Some(0), 0).unwrap();
        assert_eq!(full_sp_u8.snapshot().samples(), 255);
        full_sp_u8.evict_and_update(Some(0), 1).unwrap();
        assert_eq!(full_sp_u8.snapshot().samples(), 255);
        assert_eq!(full_sp_u8.snapshot().occupied, 2);

        let mut half_a = IncrementalDistribution::new(SparseHistogram::<2, 0, u8, i16>::new());
        let mut half_b = IncrementalDistribution::new(SparseHistogram::<2, 0, u8, i16>::new());
        half_a.update(0).unwrap();
        for _ in 0..200 {
            half_a.update(1).unwrap();
        }
        half_b.update(0).unwrap();
        for _ in 0..60 {
            half_b.update(1).unwrap();
        }
        let before_ovf_merge = half_a;
        assert_eq!(half_a.merge(&half_b), Err(Error::Overflow));
        assert_eq!(half_a, before_ovf_merge);

        // Sparse count/samples overflow and defensive corrupt-state checks.
        let token = Internal::new();
        let sp_pol = SparseHistogram::<2, 0, u8, i16>::new();
        let mut st = sp_pol.empty_state(token);
        let k0 = sp_pol.classify(0, token).unwrap();
        let k1 = sp_pol.classify(1, token).unwrap();
        for _ in 0..255 {
            sp_pol.add(&mut st, k0, token).unwrap();
        }
        assert_eq!(sp_pol.add(&mut st, k0, token), Err(Error::Overflow));
        assert_eq!(sp_pol.add(&mut st, k1, token), Err(Error::Overflow));
        st.samples = 0;
        assert_eq!(
            sp_pol.remove(&mut st, k0, token),
            Err(Error::ViewContractViolation)
        );
        st.samples = 1;
        st.counts[0] = 0;
        assert_eq!(
            sp_pol.remove(&mut st, k0, token),
            Err(Error::ViewContractViolation)
        );
        // Zero-count entry and out-of-bounds `occupied` return `None` / `ViewContractViolation`.
        assert_eq!(sp_pol.snapshot(&st, token).bin(0), None);
        st.occupied = 5;
        assert_eq!(
            sp_pol.add(&mut st, k0, token),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(sp_pol.snapshot(&st, token).bin(3), None);
    }

    fn check_bounds_parity<const BINS: usize, S: HistogramWord, B: LinearBounds<S>>(
        runtime: HistogramBounds<S>,
        bounds: B,
    ) {
        let token = Internal::new();
        let reference = LinearHistogram::<BINS, u8, S>::new(runtime).expect("valid");
        let policy = LinearHistogram::<BINS, u8, S, B>::new(bounds).expect("valid");
        let mut expected = reference.empty_state(token);
        let mut actual = policy.empty_state(token);
        let mut refused = 0;
        for sample in samples::<BINS, S>(runtime) {
            let class = policy.classify(sample, token).expect("classified");
            assert_eq!(
                class,
                reference.classify(sample, token).expect("classified")
            );
            let outcome = policy.add(&mut actual, class, token);
            assert_eq!(outcome, reference.add(&mut expected, class, token));
            if outcome == Err(Error::Overflow) {
                refused += 1;
                let removed = policy.remove(&mut actual, class, token);
                assert_eq!(removed, reference.remove(&mut expected, class, token));
            }
            assert_eq!(actual, expected);
        }
        assert!(refused > 0, "a u8 counter fills");
        assert_eq!(
            policy.snapshot(&actual, token),
            reference.snapshot(&expected, token)
        );
        let mut merged = policy.empty_state(token);
        let mut merged_reference = reference.empty_state(token);
        let half = |state: &LinearState<BINS, u8>| {
            let mut state = *state;
            state.counts.iter_mut().for_each(|count| *count /= 2);
            state.below /= 2;
            state.above /= 2;
            state.samples = state
                .counts
                .iter()
                .fold(state.below.wrapping_add(state.above), |total, count| {
                    total.wrapping_add(*count)
                });
            state
        };
        let newer = half(&actual);
        assert_eq!(
            policy.merge(&mut merged, &newer, token),
            reference.merge(&mut merged_reference, &newer, token)
        );
        assert_eq!(merged, merged_reference);
        assert_eq!(
            policy.merge(&mut merged, &actual, token),
            reference.merge(&mut merged_reference, &actual, token)
        );
        assert_eq!(merged, merged_reference);
    }

    #[test]
    fn every_bounds_type_gives_the_runtime_bounds_classes_counts_and_accessors() {
        let supply = HistogramBounds::new(0_i16, 15_999).unwrap();
        let pre = PrecomputedBounds::<32, i16>::new(supply).unwrap();
        check_bounds_parity::<32, i16, _>(supply, pre);
        check_bounds_parity::<32, i16, _>(supply, ConstBounds::<0, 15_999>);

        let power = HistogramBounds::new(-256_i16, 255).unwrap();
        check_bounds_parity::<32, i16, _>(power, PrecomputedBounds::<32, i16>::new(power).unwrap());
        check_bounds_parity::<32, i16, _>(power, ConstBounds::<-256, 255>);

        let full = HistogramBounds::new(i32::MIN, i32::MAX).unwrap();
        check_bounds_parity::<32, i32, _>(full, PrecomputedBounds::<32, i32>::new(full).unwrap());
        check_bounds_parity::<32, i32, _>(
            full,
            ConstBounds::<{ i32::MIN as i64 }, { i32::MAX as i64 }>,
        );

        let amps = HistogramBounds::new(
            FixedI16::<U8>::from_bits(-4096),
            FixedI16::<U8>::from_bits(4095),
        )
        .unwrap();
        check_bounds_parity::<8, FixedI16<U8>, _>(
            amps,
            PrecomputedBounds::<8, FixedI16<U8>>::new(amps).unwrap(),
        );
        check_bounds_parity::<8, FixedI16<U8>, _>(
            amps,
            ConstFixedBounds::<FixedI16<U8>, -4096, 4095>::NEW,
        );

        let pre_hist = LinearHistogram::<32, u8, i16, _>::new(pre).unwrap();
        let const_hist = LinearHistogram::<32, u8, i16, _>::new(ConstBounds::<0, 15_999>).unwrap();
        assert_eq!(pre_hist.bounds(), supply);
        assert_eq!(const_hist.bounds(), supply);
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_incremental_distributions_evaluate_at_compile_time() {
        const SUMMARY: (u16, u16, u16) = {
            let bounds = match HistogramBounds::from_i16(-10, 9) {
                Ok(b) => b,
                Err(_) => panic!(),
            };
            let lin_pol = match LinearHistogram::<4, u16, i16>::new(bounds) {
                Ok(p) => p,
                Err(_) => panic!(),
            };
            let mut lin = IncrementalDistribution::new(lin_pol);
            if lin.update(-20).is_err() || lin.update(0).is_err() || lin.update(20).is_err() {
                panic!();
            }

            let mut pot = IncrementalDistribution::new(PowerOfTwoHistogram::<16, u16, i16>::new());
            if pot.update(-10).is_err() || pot.update(10).is_err() {
                panic!();
            }

            let mut sp = IncrementalDistribution::new(SparseHistogram::<4, 2, u16, i16>::new());
            if sp.update(100).is_err() || sp.update(-100).is_err() {
                panic!();
            }

            (
                lin.snapshot().samples(),
                pot.snapshot().samples(),
                sp.snapshot().samples(),
            )
        };
        assert_eq!(SUMMARY, (3, 2, 2));
    }
}
