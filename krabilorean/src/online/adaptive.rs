//! Composed eight-slot online processor with independent per-slot history contracts.

use core::marker::PhantomData;

use super::{
    CentroidHistogram, Disabled, EwVariance, ExactCategoricalTable, HeavyHitters, HigherMoments,
    LagCorrelations, LinearHistogram, MergeSlot, OrdinalDrift, P2Quantile, PowerOfTwoHistogram,
    RetunableBounds, RetunableHistogram, RetuneOutcome, RetunePolicy, Slot, TransientIndicator,
};
use crate::Error;
use crate::policy::CounterWord;
use crate::sample::HistogramWord;

macro_rules! slot_role {
    ($slot:ident, $active:ident) => {
        trait $slot<S> {}
        trait $active<S>: $slot<S> {}
        impl<S> $slot<S> for Disabled {}
    };
}

macro_rules! impl_active_slot {
    ($slot:ident, $active:ident, [$($generics:tt)*] $ty:ty) => {
        impl<$($generics)*> $slot<S> for $ty {}
        impl<$($generics)*> $active<S> for $ty {}
    };
}

slot_role!(VarianceSlot, ActiveVarianceSlot);
slot_role!(HigherMomentsSlot, ActiveHigherMomentsSlot);
slot_role!(LagSlot, ActiveLagSlot);
slot_role!(OrdinalDriftSlot, ActiveOrdinalDriftSlot);
slot_role!(TransientSlot, ActiveTransientSlot);
slot_role!(HistogramSlot, ActiveHistogramSlot);
slot_role!(QuantileSlot, ActiveQuantileSlot);
slot_role!(CentroidSlot, ActiveCentroidSlot);

impl_active_slot!(
    VarianceSlot,
    ActiveVarianceSlot,
    [const A: u32, const F: u32, R, O, C, S] EwVariance<A, F, R, O, C, S>
);
impl_active_slot!(
    HigherMomentsSlot,
    ActiveHigherMomentsSlot,
    [O, C: crate::policy::CounterWord, S: super::HigherMomentWord] HigherMoments<O, C, S>
);
impl_active_slot!(
    LagSlot,
    ActiveLagSlot,
    [const LAGS: usize, O, C, S: crate::sample::SignedWord] LagCorrelations<LAGS, O, C, S>
);
impl_active_slot!(
    OrdinalDriftSlot,
    ActiveOrdinalDriftSlot,
    [const SHORT: usize, const LONG: usize, O, C, S] OrdinalDrift<SHORT, LONG, O, C, S>
);
impl_active_slot!(
    TransientSlot,
    ActiveTransientSlot,
    [const A: u32, const F: u32, T, R, O, C, S] TransientIndicator<A, F, T, R, O, C, S>
);
impl_active_slot!(
    HistogramSlot,
    ActiveHistogramSlot,
    [const BINS: usize, O, C, S, B] LinearHistogram<BINS, O, C, S, B>
);
impl_active_slot!(
    HistogramSlot,
    ActiveHistogramSlot,
    [const BINS: usize, O, P, C: crate::policy::CounterWord, S, B]
        RetunableHistogram<BINS, O, P, C, S, B>
);
impl_active_slot!(
    HistogramSlot,
    ActiveHistogramSlot,
    [const N: usize, O, C, S] PowerOfTwoHistogram<N, O, C, S>
);
impl_active_slot!(
    HistogramSlot,
    ActiveHistogramSlot,
    [const CAPACITY: usize, O: crate::policy::OverflowPolicy, C, S] ExactCategoricalTable<CAPACITY, O, C, S>
);
impl_active_slot!(
    HistogramSlot,
    ActiveHistogramSlot,
    [const CAPACITY: usize, O, C, S] HeavyHitters<CAPACITY, O, C, S>
);
impl_active_slot!(
    QuantileSlot,
    ActiveQuantileSlot,
    [C: crate::policy::CounterWord, S] P2Quantile<C, S>
);
impl_active_slot!(
    CentroidSlot,
    ActiveCentroidSlot,
    [const CAPACITY: usize, O, C: crate::policy::CounterWord, S] CentroidHistogram<CAPACITY, O, C, S>
);

c0nst::c0nst! {
    /// Sealed trait for configured [`AdaptiveProcessor`] instances.
    pub c0nst trait AdaptiveOnline: [c0nst] crate::sealed::AdaptiveOnline + Copy {
        /// Sample word accepted by the processor.
        type Sample: Copy;
        /// Per-slot snapshot borrowed or copied from `self`.
        type Snapshot<'a>
        where
            Self: 'a;

        /// Updates every selected slot transactionally, leaving all slots unchanged on error.
        fn update(&mut self, sample: Self::Sample) -> Result<(), Error>;
        /// Borrows or copies each selected slot's result.
        fn snapshot(&self) -> Self::Snapshot<'_>;
        /// Resets every selected slot to its configured empty state.
        fn reset(&mut self);
    }
}

/// Type-state builder for [`AdaptiveProcessor`] over sample word `S` (unselected slots remain [`Disabled`]).
///
/// ```
/// use krabilorean::arithmetic::NearestTiesAway;
/// use krabilorean::distribution::Quantile;
/// use krabilorean::online::{AdaptiveBuilder, EwVariance, LagCorrelations, P2Quantile};
/// use krabilorean::policy::Checked;
///
/// let mut processor = AdaptiveBuilder::<i32>::new()
///     .variance(EwVariance::<3, 16, NearestTiesAway, Checked, u32, _>::new())
///     .lag_correlations(LagCorrelations::<2, Checked, u32, _>::new())
///     .quantile(P2Quantile::<u32, _>::new(Quantile::new(1, 2)?)?)
///     .build();
/// for sample in [-100_000_i32, 40_000, 70_000, -20_000, 15_000] {
///     processor.update(sample)?;
/// }
/// assert_eq!(processor.snapshot().quantile.expect("non-empty").estimate_q16, 15_000 << 16);
/// # Ok::<(), krabilorean::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdaptiveBuilder<
    S,
    V = Disabled,
    K = Disabled,
    L = Disabled,
    D = Disabled,
    T = Disabled,
    H = Disabled,
    Q = Disabled,
    C = Disabled,
> {
    variance: V,
    higher_moments: K,
    lag_correlations: L,
    ordinal_drift: D,
    transient: T,
    histogram: H,
    quantile: Q,
    centroids: C,
    word: PhantomData<fn() -> S>,
}

impl<S: Copy> AdaptiveBuilder<S> {
    /// Creates a builder for sample word `S` with all slots [`Disabled`].
    pub const fn new() -> Self {
        Self {
            variance: Disabled,
            higher_moments: Disabled,
            lag_correlations: Disabled,
            ordinal_drift: Disabled,
            transient: Disabled,
            histogram: Disabled,
            quantile: Disabled,
            centroids: Disabled,
            word: PhantomData,
        }
    }
}

impl<S: Copy> Default for AdaptiveBuilder<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Copy, K: Copy, L: Copy, D: Copy, T: Copy, H: Copy, Q: Copy, C: Copy>
    AdaptiveBuilder<S, Disabled, K, L, D, T, H, Q, C>
{
    /// Selects the [`EwVariance`] slot.
    #[allow(clippy::type_complexity, private_bounds)]
    pub const fn variance<V: ActiveVarianceSlot<S> + Slot<S> + Copy>(
        self,
        variance: V,
    ) -> AdaptiveBuilder<S, V, K, L, D, T, H, Q, C> {
        AdaptiveBuilder {
            variance,
            higher_moments: self.higher_moments,
            lag_correlations: self.lag_correlations,
            ordinal_drift: self.ordinal_drift,
            transient: self.transient,
            histogram: self.histogram,
            quantile: self.quantile,
            centroids: self.centroids,
            word: PhantomData,
        }
    }
}

impl<S: Copy, V: Copy, L: Copy, D: Copy, T: Copy, H: Copy, Q: Copy, C: Copy>
    AdaptiveBuilder<S, V, Disabled, L, D, T, H, Q, C>
{
    /// Selects the [`HigherMoments`] slot.
    #[allow(clippy::type_complexity, private_bounds)]
    pub const fn higher_moments<K: ActiveHigherMomentsSlot<S> + Slot<S> + Copy>(
        self,
        higher_moments: K,
    ) -> AdaptiveBuilder<S, V, K, L, D, T, H, Q, C> {
        AdaptiveBuilder {
            variance: self.variance,
            higher_moments,
            lag_correlations: self.lag_correlations,
            ordinal_drift: self.ordinal_drift,
            transient: self.transient,
            histogram: self.histogram,
            quantile: self.quantile,
            centroids: self.centroids,
            word: PhantomData,
        }
    }
}

impl<S: Copy, V: Copy, K: Copy, D: Copy, T: Copy, H: Copy, Q: Copy, C: Copy>
    AdaptiveBuilder<S, V, K, Disabled, D, T, H, Q, C>
{
    /// Selects the [`LagCorrelations`] slot.
    #[allow(clippy::type_complexity, private_bounds)]
    pub const fn lag_correlations<L: ActiveLagSlot<S> + Slot<S> + Copy>(
        self,
        lag_correlations: L,
    ) -> AdaptiveBuilder<S, V, K, L, D, T, H, Q, C> {
        AdaptiveBuilder {
            variance: self.variance,
            higher_moments: self.higher_moments,
            lag_correlations,
            ordinal_drift: self.ordinal_drift,
            transient: self.transient,
            histogram: self.histogram,
            quantile: self.quantile,
            centroids: self.centroids,
            word: PhantomData,
        }
    }
}

impl<S: Copy, V: Copy, K: Copy, L: Copy, T: Copy, H: Copy, Q: Copy, C: Copy>
    AdaptiveBuilder<S, V, K, L, Disabled, T, H, Q, C>
{
    /// Selects the [`OrdinalDrift`] slot.
    #[allow(clippy::type_complexity, private_bounds)]
    pub const fn ordinal_drift<D: ActiveOrdinalDriftSlot<S> + Slot<S> + Copy>(
        self,
        ordinal_drift: D,
    ) -> AdaptiveBuilder<S, V, K, L, D, T, H, Q, C> {
        AdaptiveBuilder {
            variance: self.variance,
            higher_moments: self.higher_moments,
            lag_correlations: self.lag_correlations,
            ordinal_drift,
            transient: self.transient,
            histogram: self.histogram,
            quantile: self.quantile,
            centroids: self.centroids,
            word: PhantomData,
        }
    }
}

impl<S: Copy, V: Copy, K: Copy, L: Copy, D: Copy, H: Copy, Q: Copy, C: Copy>
    AdaptiveBuilder<S, V, K, L, D, Disabled, H, Q, C>
{
    /// Selects the [`TransientIndicator`] slot.
    #[allow(clippy::type_complexity, private_bounds)]
    pub const fn transient<T: ActiveTransientSlot<S> + Slot<S> + Copy>(
        self,
        transient: T,
    ) -> AdaptiveBuilder<S, V, K, L, D, T, H, Q, C> {
        AdaptiveBuilder {
            variance: self.variance,
            higher_moments: self.higher_moments,
            lag_correlations: self.lag_correlations,
            ordinal_drift: self.ordinal_drift,
            transient,
            histogram: self.histogram,
            quantile: self.quantile,
            centroids: self.centroids,
            word: PhantomData,
        }
    }
}

impl<S: Copy, V: Copy, K: Copy, L: Copy, D: Copy, T: Copy, Q: Copy, C: Copy>
    AdaptiveBuilder<S, V, K, L, D, T, Disabled, Q, C>
{
    /// Selects the histogram or distribution slot ([`RetunableHistogram`], [`LinearHistogram`], [`PowerOfTwoHistogram`], [`ExactCategoricalTable`], or [`HeavyHitters`]).
    #[allow(clippy::type_complexity, private_bounds)]
    pub const fn histogram<H: ActiveHistogramSlot<S> + Slot<S> + Copy>(
        self,
        histogram: H,
    ) -> AdaptiveBuilder<S, V, K, L, D, T, H, Q, C> {
        AdaptiveBuilder {
            variance: self.variance,
            higher_moments: self.higher_moments,
            lag_correlations: self.lag_correlations,
            ordinal_drift: self.ordinal_drift,
            transient: self.transient,
            histogram,
            quantile: self.quantile,
            centroids: self.centroids,
            word: PhantomData,
        }
    }
}

impl<S: Copy, V: Copy, K: Copy, L: Copy, D: Copy, T: Copy, H: Copy, C: Copy>
    AdaptiveBuilder<S, V, K, L, D, T, H, Disabled, C>
{
    /// Selects the [`P2Quantile`] slot.
    #[allow(clippy::type_complexity, private_bounds)]
    pub const fn quantile<Q: ActiveQuantileSlot<S> + Slot<S> + Copy>(
        self,
        quantile: Q,
    ) -> AdaptiveBuilder<S, V, K, L, D, T, H, Q, C> {
        AdaptiveBuilder {
            variance: self.variance,
            higher_moments: self.higher_moments,
            lag_correlations: self.lag_correlations,
            ordinal_drift: self.ordinal_drift,
            transient: self.transient,
            histogram: self.histogram,
            quantile,
            centroids: self.centroids,
            word: PhantomData,
        }
    }
}

impl<S: Copy, V: Copy, K: Copy, L: Copy, D: Copy, T: Copy, H: Copy, Q: Copy>
    AdaptiveBuilder<S, V, K, L, D, T, H, Q, Disabled>
{
    /// Selects the [`CentroidHistogram`] slot.
    #[allow(clippy::type_complexity, private_bounds)]
    pub const fn centroids<C: ActiveCentroidSlot<S> + Slot<S> + Copy>(
        self,
        centroids: C,
    ) -> AdaptiveBuilder<S, V, K, L, D, T, H, Q, C> {
        AdaptiveBuilder {
            variance: self.variance,
            higher_moments: self.higher_moments,
            lag_correlations: self.lag_correlations,
            ordinal_drift: self.ordinal_drift,
            transient: self.transient,
            histogram: self.histogram,
            quantile: self.quantile,
            centroids,
            word: PhantomData,
        }
    }
}

impl<S, V, K, L, D, T, H, Q, C> AdaptiveBuilder<S, V, K, L, D, T, H, Q, C> {
    /// Finishes the type-selected [`AdaptiveProcessor`].
    #[allow(private_bounds)]
    pub const fn build(self) -> AdaptiveProcessor<S, V, K, L, D, T, H, Q, C>
    where
        S: Copy,
        V: VarianceSlot<S> + Slot<S> + Copy,
        K: HigherMomentsSlot<S> + Slot<S> + Copy,
        L: LagSlot<S> + Slot<S> + Copy,
        D: OrdinalDriftSlot<S> + Slot<S> + Copy,
        T: TransientSlot<S> + Slot<S> + Copy,
        H: HistogramSlot<S> + Slot<S> + Copy,
        Q: QuantileSlot<S> + Slot<S> + Copy,
        C: CentroidSlot<S> + Slot<S> + Copy,
    {
        AdaptiveProcessor::new(
            self.variance,
            self.higher_moments,
            self.lag_correlations,
            self.ordinal_drift,
            self.transient,
            self.histogram,
            self.quantile,
            self.centroids,
        )
    }
}

/// Eight independently typed online slots over sample word `S` with independent history contracts, updated transactionally.
///
/// ```
/// use krabilorean::arithmetic::NearestTiesAway;
/// use krabilorean::distribution::Quantile;
/// use krabilorean::online::{AdaptiveBuilder, EwVariance, LagCorrelations, P2Quantile};
/// use krabilorean::policy::Checked;
///
/// let mut processor = AdaptiveBuilder::<i32>::new()
///     .variance(EwVariance::<3, 16, NearestTiesAway, Checked, u32, _>::new())
///     .lag_correlations(LagCorrelations::<2, Checked, u32, _>::new())
///     .quantile(P2Quantile::<u32, _>::new(Quantile::new(1, 2)?)?)
///     .build();
/// for sample in [-100_000_i32, 40_000, 70_000, -20_000, 15_000] {
///     processor.update(sample)?;
/// }
/// let snapshot = processor.snapshot();
/// assert_eq!(snapshot.variance.expect("non-empty").samples.get(), 5);
/// assert_eq!(snapshot.quantile.expect("non-empty").estimate_q16, 15_000 << 16);
/// # Ok::<(), krabilorean::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdaptiveProcessor<
    S,
    V = Disabled,
    K = Disabled,
    L = Disabled,
    D = Disabled,
    T = Disabled,
    H = Disabled,
    Q = Disabled,
    C = Disabled,
> {
    variance: V,
    higher_moments: K,
    lag_correlations: L,
    ordinal_drift: D,
    transient: T,
    histogram: H,
    quantile: Q,
    centroids: C,
    word: PhantomData<fn() -> S>,
}

impl<S, V, K, L, D, T, H, Q, C> AdaptiveProcessor<S, V, K, L, D, T, H, Q, C> {
    /// Assembles a processor over sample word `S` from configured slots (or [`Disabled`]).
    #[allow(clippy::too_many_arguments, private_bounds)]
    pub const fn new(
        variance: V,
        higher_moments: K,
        lag_correlations: L,
        ordinal_drift: D,
        transient: T,
        histogram: H,
        quantile: Q,
        centroids: C,
    ) -> Self
    where
        S: Copy,
        V: VarianceSlot<S> + Slot<S>,
        K: HigherMomentsSlot<S> + Slot<S>,
        L: LagSlot<S> + Slot<S>,
        D: OrdinalDriftSlot<S> + Slot<S>,
        T: TransientSlot<S> + Slot<S>,
        H: HistogramSlot<S> + Slot<S>,
        Q: QuantileSlot<S> + Slot<S>,
        C: CentroidSlot<S> + Slot<S>,
    {
        Self {
            variance,
            higher_moments,
            lag_correlations,
            ordinal_drift,
            transient,
            histogram,
            quantile,
            centroids,
            word: PhantomData,
        }
    }

    /// Borrows the transient detector slot.
    pub const fn transient(&self) -> &T {
        &self.transient
    }

    /// Borrows the histogram or distribution slot.
    pub const fn histogram(&self) -> &H {
        &self.histogram
    }
}

c0nst::c0nst! {
    impl<
        S: HistogramWord,
        V,
        K,
        L,
        D,
        T,
        const BINS: usize,
        O,
        P: RetunePolicy,
        Count: CounterWord,
        B: RetunableBounds<S>,
        Q,
        C,
    > AdaptiveProcessor<S, V, K, L, D, T, RetunableHistogram<BINS, O, P, Count, S, B>, Q, C>
    {
        /// Completes and retunes the [`RetunableHistogram`] slot via [`RetunableHistogram::complete_epoch`] without affecting other slots.
        pub c0nst fn complete_histogram_epoch(
            &mut self,
        ) -> Result<RetuneOutcome<BINS, Count, S>, Error>
        where
            P: [c0nst] RetunePolicy,
            S: [c0nst] HistogramWord,
            B: [c0nst] RetunableBounds<S>,
        {
            self.histogram.complete_epoch()
        }
    }
}

c0nst::c0nst! {
    #[allow(private_bounds)]
    impl<
        S: Copy,
        V: Slot<S>,
        K: Slot<S>,
        L: Slot<S>,
        D: Slot<S>,
        T: Slot<S>,
        H: Slot<S>,
        Q: Slot<S>,
        C: Slot<S>,
    > AdaptiveProcessor<S, V, K, L, D, T, H, Q, C>
    {
        /// Updates every selected slot transactionally, leaving all slots unchanged on error.
        #[allow(clippy::question_mark, private_bounds)]
        pub c0nst fn update(&mut self, sample: S) -> Result<(), Error>
        where
            V: [c0nst] Slot<S>,
            K: [c0nst] Slot<S>,
            L: [c0nst] Slot<S>,
            D: [c0nst] Slot<S>,
            T: [c0nst] Slot<S>,
            H: [c0nst] Slot<S>,
            Q: [c0nst] Slot<S>,
            C: [c0nst] Slot<S>,
        {
            let variance = match self.variance.prepare(sample) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            let higher_moments = match self.higher_moments.prepare(sample) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            let lag_correlations = match self.lag_correlations.prepare(sample) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            let ordinal_drift = match self.ordinal_drift.prepare(sample) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            let transient = match self.transient.prepare(sample) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            let histogram = match self.histogram.prepare(sample) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            let quantile = match self.quantile.prepare(sample) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            let centroids = match self.centroids.prepare(sample) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            self.variance.commit(variance);
            self.higher_moments.commit(higher_moments);
            self.lag_correlations.commit(lag_correlations);
            self.ordinal_drift.commit(ordinal_drift);
            self.transient.commit(transient);
            self.histogram.commit(histogram);
            self.quantile.commit(quantile);
            self.centroids.commit(centroids);
            Ok(())
        }

        /// Borrows or copies each selected slot's result under that slot's own history contract.
        // Out of line so a caller with a large frame does not stack this snapshot's locals on top of it.
        #[inline(never)]
        #[allow(private_bounds)]
        pub c0nst fn snapshot(&self) -> AdaptiveSnapshot<'_, S, V, K, L, D, T, H, Q, C>
        where
            V: [c0nst] Slot<S>,
            K: [c0nst] Slot<S>,
            L: [c0nst] Slot<S>,
            D: [c0nst] Slot<S>,
            T: [c0nst] Slot<S>,
            H: [c0nst] Slot<S>,
            Q: [c0nst] Slot<S>,
            C: [c0nst] Slot<S>,
        {
            AdaptiveSnapshot {
                variance: self.variance.snapshot(),
                higher_moments: self.higher_moments.snapshot(),
                lag_correlations: self.lag_correlations.snapshot(),
                ordinal_drift: self.ordinal_drift.snapshot(),
                transient: self.transient.snapshot(),
                histogram: self.histogram.snapshot(),
                quantile: self.quantile.snapshot(),
                centroids: self.centroids.snapshot(),
            }
        }

        /// Resets every selected slot to its configured empty state.
        #[allow(private_bounds)]
        pub c0nst fn reset(&mut self)
        where
            V: [c0nst] Slot<S>,
            K: [c0nst] Slot<S>,
            L: [c0nst] Slot<S>,
            D: [c0nst] Slot<S>,
            T: [c0nst] Slot<S>,
            H: [c0nst] Slot<S>,
            Q: [c0nst] Slot<S>,
            C: [c0nst] Slot<S>,
        {
            self.variance.reset();
            self.higher_moments.reset();
            self.lag_correlations.reset();
            self.ordinal_drift.reset();
            self.transient.reset();
            self.histogram.reset();
            self.quantile.reset();
            self.centroids.reset();
        }
    }

    #[allow(private_bounds)]
    impl<
        S: Copy,
        V: MergeSlot<S>,
        K: MergeSlot<S>,
        L: MergeSlot<S>,
        D: MergeSlot<S>,
        T: MergeSlot<S>,
        H: MergeSlot<S>,
        Q: MergeSlot<S>,
        C: MergeSlot<S>,
    > AdaptiveProcessor<S, V, K, L, D, T, H, Q, C>
    {
        /// Appends `newer` after `self` transactionally across all slots (available only when every selected slot is mergeable).
        #[allow(clippy::question_mark, private_bounds)]
        pub c0nst fn merge(&mut self, newer: &Self) -> Result<(), Error>
        where
            V: [c0nst] MergeSlot<S>,
            K: [c0nst] MergeSlot<S>,
            L: [c0nst] MergeSlot<S>,
            D: [c0nst] MergeSlot<S>,
            T: [c0nst] MergeSlot<S>,
            H: [c0nst] MergeSlot<S>,
            Q: [c0nst] MergeSlot<S>,
            C: [c0nst] MergeSlot<S>,
        {
            let variance = match self.variance.prepare_merge(&newer.variance) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            let higher_moments = match self.higher_moments.prepare_merge(&newer.higher_moments) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            let lag_correlations =
                match self.lag_correlations.prepare_merge(&newer.lag_correlations) {
                    Ok(delta) => delta,
                    Err(error) => return Err(error),
                };
            let ordinal_drift = match self.ordinal_drift.prepare_merge(&newer.ordinal_drift) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            let transient = match self.transient.prepare_merge(&newer.transient) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            let histogram = match self.histogram.prepare_merge(&newer.histogram) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            let quantile = match self.quantile.prepare_merge(&newer.quantile) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            let centroids = match self.centroids.prepare_merge(&newer.centroids) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            self.variance.commit_merge(variance);
            self.higher_moments.commit_merge(higher_moments);
            self.lag_correlations.commit_merge(lag_correlations);
            self.ordinal_drift.commit_merge(ordinal_drift);
            self.transient.commit_merge(transient);
            self.histogram.commit_merge(histogram);
            self.quantile.commit_merge(quantile);
            self.centroids.commit_merge(centroids);
            Ok(())
        }
    }

    c0nst impl<
        S: Copy,
        V: [c0nst] Slot<S> + Copy,
        K: [c0nst] Slot<S> + Copy,
        L: [c0nst] Slot<S> + Copy,
        D: [c0nst] Slot<S> + Copy,
        T: [c0nst] Slot<S> + Copy,
        H: [c0nst] Slot<S> + Copy,
        Q: [c0nst] Slot<S> + Copy,
        C: [c0nst] Slot<S> + Copy,
    > crate::sealed::AdaptiveOnline for AdaptiveProcessor<S, V, K, L, D, T, H, Q, C>
    {
    }

    #[allow(private_bounds)]
    c0nst impl<
        S: Copy,
        V: [c0nst] Slot<S> + Copy,
        K: [c0nst] Slot<S> + Copy,
        L: [c0nst] Slot<S> + Copy,
        D: [c0nst] Slot<S> + Copy,
        T: [c0nst] Slot<S> + Copy,
        H: [c0nst] Slot<S> + Copy,
        Q: [c0nst] Slot<S> + Copy,
        C: [c0nst] Slot<S> + Copy,
    > AdaptiveOnline for AdaptiveProcessor<S, V, K, L, D, T, H, Q, C>
    {
        type Sample = S;
        type Snapshot<'a>
            = AdaptiveSnapshot<'a, S, V, K, L, D, T, H, Q, C>
        where
            Self: 'a;

        fn update(&mut self, sample: S) -> Result<(), Error> {
            AdaptiveProcessor::update(self, sample)
        }

        fn snapshot(&self) -> Self::Snapshot<'_> {
            AdaptiveProcessor::snapshot(self)
        }

        fn reset(&mut self) {
            AdaptiveProcessor::reset(self);
        }
    }

    c0nst impl<
        S: Copy,
        V: [c0nst] MergeSlot<S> + Copy,
        K: [c0nst] MergeSlot<S> + Copy,
        L: [c0nst] MergeSlot<S> + Copy,
        D: [c0nst] MergeSlot<S> + Copy,
        T: [c0nst] MergeSlot<S> + Copy,
        H: [c0nst] MergeSlot<S> + Copy,
        Q: [c0nst] MergeSlot<S> + Copy,
        C: [c0nst] MergeSlot<S> + Copy,
    > crate::sealed::MergeableOnline for AdaptiveProcessor<S, V, K, L, D, T, H, Q, C>
    {
    }

    #[allow(private_bounds)]
    c0nst impl<
        S: Copy,
        V: [c0nst] MergeSlot<S> + Copy,
        K: [c0nst] MergeSlot<S> + Copy,
        L: [c0nst] MergeSlot<S> + Copy,
        D: [c0nst] MergeSlot<S> + Copy,
        T: [c0nst] MergeSlot<S> + Copy,
        H: [c0nst] MergeSlot<S> + Copy,
        Q: [c0nst] MergeSlot<S> + Copy,
        C: [c0nst] MergeSlot<S> + Copy,
    > super::MergeableOnline for AdaptiveProcessor<S, V, K, L, D, T, H, Q, C>
    {
        type Sample = S;

        fn update(&mut self, sample: S) -> Result<(), Error> {
            AdaptiveProcessor::update(self, sample)
        }

        fn reset(&mut self) {
            AdaptiveProcessor::reset(self);
        }

        fn merge(&mut self, newer: &Self) -> Result<(), Error> {
            AdaptiveProcessor::merge(self, newer)
        }
    }
}

/// Output of [`AdaptiveProcessor`] over sample word `S` (`()` for [`Disabled`] slots).
#[allow(private_bounds, private_interfaces)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdaptiveSnapshot<
    'a,
    S,
    V: Slot<S> + 'a = Disabled,
    K: Slot<S> + 'a = Disabled,
    L: Slot<S> + 'a = Disabled,
    D: Slot<S> + 'a = Disabled,
    T: Slot<S> + 'a = Disabled,
    H: Slot<S> + 'a = Disabled,
    Q: Slot<S> + 'a = Disabled,
    C: Slot<S> + 'a = Disabled,
> {
    /// [`EwVariance`] output.
    pub variance: V::Snapshot<'a>,
    /// [`HigherMoments`] output.
    pub higher_moments: K::Snapshot<'a>,
    /// [`LagCorrelations`] output.
    pub lag_correlations: L::Snapshot<'a>,
    /// [`OrdinalDrift`] output.
    pub ordinal_drift: D::Snapshot<'a>,
    /// [`TransientIndicator`] output.
    pub transient: T::Snapshot<'a>,
    /// Histogram or distribution slot output ([`RetunableHistogram`], [`LinearHistogram`], [`PowerOfTwoHistogram`], [`ExactCategoricalTable`], or [`HeavyHitters`]).
    pub histogram: H::Snapshot<'a>,
    /// [`P2Quantile`] output.
    pub quantile: Q::Snapshot<'a>,
    /// [`CentroidHistogram`] output.
    pub centroids: C::Snapshot<'a>,
}

#[cfg(test)]
mod tests {
    use core::mem::size_of;

    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};

    use super::{
        ActiveCentroidSlot, ActiveHigherMomentsSlot, ActiveHistogramSlot, ActiveLagSlot,
        ActiveOrdinalDriftSlot, ActiveQuantileSlot, ActiveTransientSlot, ActiveVarianceSlot,
        AdaptiveBuilder, AdaptiveOnline, AdaptiveProcessor, CentroidSlot, HigherMomentsSlot,
        HistogramSlot, LagSlot, MergeSlot, OrdinalDriftSlot, QuantileSlot, Slot, TransientSlot,
        VarianceSlot,
    };
    use crate::Error;
    use crate::arithmetic::NearestTiesAway;
    use crate::distribution::Quantile;
    use crate::histogram::HistogramBounds;
    use crate::online::{
        CentroidHistogram, Disabled, EwVariance, ExactCategoricalTable, ExpandOnly, HeavyHitters,
        HigherMomentWord, HigherMoments, LagCorrelations, LinearHistogram,
        MAX_PROVEN_HIGHER_MOMENT_SAMPLES, MergeableOnline, OrdinalDrift, P2Quantile, P2Word,
        PowerOfTwoHistogram, RetunableHistogram, TransientConfig, TransientIndicator,
    };
    use crate::policy::{Checked, Saturating};
    use crate::sample::{HistogramWord, SignedWord};

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct Budgeted {
        accepted: u8,
        limit: u8,
    }

    impl Budgeted {
        const fn ok() -> Self {
            Self {
                accepted: 0,
                limit: u8::MAX,
            }
        }

        const fn fail_after_one() -> Self {
            Self {
                accepted: 0,
                limit: 1,
            }
        }
    }

    impl_active_slot!(VarianceSlot, ActiveVarianceSlot, [S] Budgeted);
    impl_active_slot!(HigherMomentsSlot, ActiveHigherMomentsSlot, [S] Budgeted);
    impl_active_slot!(LagSlot, ActiveLagSlot, [S] Budgeted);
    impl_active_slot!(OrdinalDriftSlot, ActiveOrdinalDriftSlot, [S] Budgeted);
    impl_active_slot!(TransientSlot, ActiveTransientSlot, [S] Budgeted);
    impl_active_slot!(HistogramSlot, ActiveHistogramSlot, [S] Budgeted);
    impl_active_slot!(QuantileSlot, ActiveQuantileSlot, [S] Budgeted);
    impl_active_slot!(CentroidSlot, ActiveCentroidSlot, [S] Budgeted);

    c0nst::c0nst! {
        c0nst impl<S: Copy> Slot<S> for Budgeted {
            type Delta = u8;
            type Snapshot<'a> = u8;

            fn prepare(&self, _sample: S) -> Result<Self::Delta, Error> {
                if self.accepted >= self.limit {
                    Err(Error::Overflow)
                } else {
                    Ok(self.accepted + 1)
                }
            }

            fn commit(&mut self, delta: Self::Delta) {
                self.accepted = delta;
            }

            fn snapshot(&self) -> Self::Snapshot<'_> {
                self.accepted
            }

            fn reset(&mut self) {
                self.accepted = 0;
            }
        }

        c0nst impl<S: Copy> MergeSlot<S> for Budgeted {
            type MergeDelta = u8;

            fn prepare_merge(&self, newer: &Self) -> Result<Self::MergeDelta, Error> {
                let sum = self.accepted.saturating_add(newer.accepted);
                if sum > self.limit {
                    Err(Error::Overflow)
                } else {
                    Ok(sum)
                }
            }

            fn commit_merge(&mut self, delta: Self::MergeDelta) {
                self.accepted = delta;
            }
        }
    }

    #[test]
    fn disabled_slots_compile_to_zero_bytes() {
        assert_eq!(size_of::<AdaptiveProcessor<i16>>(), 0);
        assert_eq!(
            AdaptiveBuilder::<i16>::default().build(),
            AdaptiveBuilder::<i16>::new().build()
        );

        type VarianceOnly =
            AdaptiveProcessor<i32, EwVariance<3, 16, NearestTiesAway, Checked, u32, i32>>;
        assert_eq!(
            size_of::<VarianceOnly>(),
            size_of::<EwVariance<3, 16, NearestTiesAway, Checked, u32, i32>>()
        );

        type QuantileOnly = AdaptiveProcessor<
            i32,
            Disabled,
            Disabled,
            Disabled,
            Disabled,
            Disabled,
            Disabled,
            P2Quantile<u32, i32>,
        >;
        assert_eq!(size_of::<QuantileOnly>(), size_of::<P2Quantile<u32, i32>>());
    }

    #[test]
    fn every_slot_position_fails_transactionally_on_update_and_merge() {
        macro_rules! check_slot {
            ($v:expr, $k:expr, $l:expr, $d:expr, $t:expr, $h:expr, $q:expr, $c:expr) => {{
                let mut left = AdaptiveProcessor::<i32, _, _, _, _, _, _, _, _>::new(
                    $v, $k, $l, $d, $t, $h, $q, $c,
                );
                left.update(10).expect("first sample within limit");
                let before = left;
                assert_eq!(left.update(20), Err(Error::Overflow));
                assert_eq!(left, before);

                let right = left;
                assert_eq!(left.merge(&right), Err(Error::Overflow));
                assert_eq!(left, before);
                assert_eq!(left.snapshot(), before.snapshot());
            }};
        }

        let ok = Budgeted::ok();
        let fail = Budgeted::fail_after_one();
        check_slot!(fail, ok, ok, ok, ok, ok, ok, ok);
        check_slot!(ok, fail, ok, ok, ok, ok, ok, ok);
        check_slot!(ok, ok, fail, ok, ok, ok, ok, ok);
        check_slot!(ok, ok, ok, fail, ok, ok, ok, ok);
        check_slot!(ok, ok, ok, ok, fail, ok, ok, ok);
        check_slot!(ok, ok, ok, ok, ok, fail, ok, ok);
        check_slot!(ok, ok, ok, ok, ok, ok, fail, ok);
        check_slot!(ok, ok, ok, ok, ok, ok, ok, fail);
    }

    fn check_signed_all_eight_slots<S: SignedWord + HigherMomentWord + HistogramWord + P2Word>() {
        let (min, max) = (S::MIN.to_i64(), S::MAX.to_i64());
        let quarter = (max - min) / 4;
        let bounds = HistogramBounds::new(
            S::try_from_i64(min + quarter).expect("in word"),
            S::try_from_i64(max - quarter).expect("in word"),
        )
        .expect("ordered");
        let quantile = Quantile::new(1, 2).expect("valid");
        let transient_cfg = TransientConfig::new(3, 512).expect("valid");

        let mut variance = EwVariance::<3, 16, NearestTiesAway, Checked, u32, S>::new();
        let mut higher = HigherMoments::<Checked, u32, S>::new();
        let mut lags = LagCorrelations::<2, Checked, u32, S>::new();
        let mut drift = OrdinalDrift::<3, 6, Checked, u32, S>::new();
        let mut transient =
            TransientIndicator::<3, 16, _, NearestTiesAway, Checked, u32, S>::new(transient_cfg)
                .unwrap();
        let mut histogram = LinearHistogram::<4, Checked, u32, S>::new(bounds).unwrap();
        let mut p2 = P2Quantile::<u32, S>::new(quantile).unwrap();
        let mut centroids = CentroidHistogram::<5, Checked, u32, S>::new();

        let mut composed = AdaptiveBuilder::<S>::new()
            .centroids(centroids)
            .quantile(p2)
            .histogram(histogram)
            .transient(transient)
            .ordinal_drift(drift)
            .lag_correlations(lags)
            .higher_moments(higher)
            .variance(variance)
            .build();
        assert_eq!(
            composed,
            AdaptiveProcessor::new(
                variance, higher, lags, drift, transient, histogram, p2, centroids,
            )
        );
        assert_eq!(composed.transient().config(), transient_cfg);

        for step in 0..24_i64 {
            let raw = min + ((max - min) * ((step * 7) % 23)) / 22;
            let sample = S::try_from_i64(raw).expect("in word");
            <AdaptiveProcessor<S, _, _, _, _, _, _, _, _> as AdaptiveOnline>::update(
                &mut composed,
                sample,
            )
            .unwrap();
            variance.update(sample).unwrap();
            higher.update(sample).unwrap();
            lags.update(sample).unwrap();
            drift.update(sample).unwrap();
            transient.update(sample).unwrap();
            histogram.update(sample).unwrap();
            p2.update(sample).unwrap();
            centroids.update(sample).unwrap();

            let snap = <AdaptiveProcessor<S, _, _, _, _, _, _, _, _> as AdaptiveOnline>::snapshot(
                &composed,
            );
            assert_eq!(snap.variance, variance.snapshot());
            assert_eq!(snap.higher_moments, higher.snapshot());
            assert_eq!(snap.lag_correlations, lags.snapshot());
            assert_eq!(snap.ordinal_drift, drift.snapshot());
            assert_eq!(snap.transient, transient.snapshot());
            assert_eq!(snap.histogram, histogram.snapshot());
            assert_eq!(snap.quantile, p2.snapshot());
            assert_eq!(snap.centroids, centroids.snapshot());
        }

        <AdaptiveProcessor<S, _, _, _, _, _, _, _, _> as AdaptiveOnline>::reset(&mut composed);
        assert_eq!(composed.snapshot().variance, None);
        assert_eq!(composed.snapshot().higher_moments, None);
        assert_eq!(composed.snapshot().transient, None);
        assert_eq!(composed.snapshot().quantile, None);
        assert_eq!(composed.snapshot().histogram.counts, &[0, 0, 0, 0]);
    }

    fn check_unsigned_slots<S: HigherMomentWord + HistogramWord + P2Word>() {
        let (min, max) = (S::MIN.to_i64(), S::MAX.to_i64());
        let quarter = (max - min) / 4;
        let bounds = HistogramBounds::new(
            S::try_from_i64(min + quarter).expect("in word"),
            S::try_from_i64(max - quarter).expect("in word"),
        )
        .expect("ordered");
        let quantile = Quantile::new(3, 4).expect("valid");
        let transient_cfg = TransientConfig::new(2, 512).expect("valid");

        let mut composed = AdaptiveProcessor::new(
            EwVariance::<2, 8, NearestTiesAway, Checked, u32, S>::new(),
            HigherMoments::<Checked, u32, S>::new(),
            Disabled,
            OrdinalDrift::<2, 5, Checked, u32, S>::new(),
            TransientIndicator::<2, 8, _, NearestTiesAway, Checked, u32, S>::new(transient_cfg)
                .unwrap(),
            LinearHistogram::<4, Checked, u32, S>::new(bounds).unwrap(),
            P2Quantile::<u32, S>::new(quantile).unwrap(),
            CentroidHistogram::<4, Checked, u32, S>::new(),
        );
        for step in 0..16_i64 {
            let raw = min + ((max - min) * ((step * 5) % 15)) / 14;
            composed
                .update(S::try_from_i64(raw).expect("in word"))
                .unwrap();
        }
        let snap = composed.snapshot();
        assert_eq!(snap.higher_moments.expect("non-empty").samples.get(), 16);
        assert_eq!(snap.quantile.expect("non-empty").samples.get(), 16);
    }

    #[test]
    fn signed_unsigned_and_fixed_point_words_compose_cleanly() {
        check_signed_all_eight_slots::<i8>();
        check_signed_all_eight_slots::<i16>();
        check_signed_all_eight_slots::<i32>();
        check_signed_all_eight_slots::<FixedI8<U4>>();
        check_signed_all_eight_slots::<FixedI16<U8>>();
        check_signed_all_eight_slots::<FixedI32<U16>>();

        check_unsigned_slots::<u8>();
        check_unsigned_slots::<u16>();
        check_unsigned_slots::<u32>();
        check_unsigned_slots::<FixedU8<U4>>();
        check_unsigned_slots::<FixedU16<U8>>();
        check_unsigned_slots::<FixedU32<U16>>();
    }

    #[test]
    fn distribution_histogram_slots_and_saturating_counters_work() {
        let mut p2_hist = AdaptiveProcessor::new(
            EwVariance::<2, 8, NearestTiesAway, Saturating, u8, i16>::new(),
            Disabled,
            Disabled,
            OrdinalDrift::<2, 4, Saturating, u8, i16>::new(),
            Disabled,
            PowerOfTwoHistogram::<4, Saturating, u8, i16>::new(),
            Disabled,
            Disabled,
        );
        for step in 0..300_i16 {
            p2_hist.update(step - 150).unwrap();
        }
        let snap = p2_hist.snapshot();
        assert!(snap.variance.unwrap().quality.is_saturated());
        assert!(snap.ordinal_drift.quality.is_saturated());
        assert!(snap.histogram.quality.is_saturated());

        let mut cat = AdaptiveProcessor::new(
            Disabled,
            Disabled,
            Disabled,
            Disabled,
            Disabled,
            ExactCategoricalTable::<4, Checked, u32, i16>::new(),
            Disabled,
            Disabled,
        );
        cat.update(7).unwrap();
        assert_eq!(cat.snapshot().histogram.occupied, 1);

        let mut hh = AdaptiveProcessor::new(
            Disabled,
            Disabled,
            Disabled,
            Disabled,
            Disabled,
            HeavyHitters::<4, Checked, u32, i16>::new(),
            Disabled,
            Disabled,
        );
        hh.update(7).unwrap();
        assert_eq!(hh.snapshot().histogram.occupied, 1);
    }

    #[test]
    fn mergeable_processor_splits_and_preserves_state_on_capacity_overflow() {
        let bounds = HistogramBounds::<i16>::new(-50, 50).unwrap();
        let empty = AdaptiveProcessor::new(
            Disabled,
            HigherMoments::<Checked, u32, i16>::new(),
            LagCorrelations::<2, Checked, u32, i16>::new(),
            Disabled,
            Disabled,
            LinearHistogram::<4, Checked, u32, i16>::new(bounds).unwrap(),
            Disabled,
            Disabled,
        );
        let stream = [-60_i16, -20, -5, 0, 12, 35, 70, -10, 4];
        let mut sequential = empty;
        for &sample in &stream {
            <AdaptiveProcessor<i16, _, _, _, _, _, _, _, _> as MergeableOnline>::update(
                &mut sequential,
                sample,
            )
            .unwrap();
        }
        for split in 0..=stream.len() {
            let mut left = empty;
            let mut right = empty;
            for &sample in &stream[..split] {
                left.update(sample).unwrap();
            }
            for &sample in &stream[split..] {
                right.update(sample).unwrap();
            }
            <AdaptiveProcessor<i16, _, _, _, _, _, _, _, _> as MergeableOnline>::merge(
                &mut left, &right,
            )
            .unwrap();
            assert_eq!(left, sequential);
        }

        let mut reset_target = sequential;
        <AdaptiveProcessor<i16, _, _, _, _, _, _, _, _> as MergeableOnline>::reset(
            &mut reset_target,
        );
        assert_eq!(reset_target, empty);

        let mut full = empty;
        for idx in 0..MAX_PROVEN_HIGHER_MOMENT_SAMPLES {
            full.update(if idx % 2 == 0 { -7 } else { 11 }).unwrap();
        }
        let before = full;
        assert_eq!(full.update(3), Err(Error::CapacityExceeded));
        assert_eq!(full, before);
    }

    #[test]
    fn retunable_histogram_composes_in_adaptive_processor_and_rejects_epoch_mismatch_merge() {
        let bounds = HistogramBounds::<i16>::new(-20, 20).unwrap();
        let empty = AdaptiveBuilder::<i16>::new()
            .higher_moments(HigherMoments::<Checked, u32, _>::new())
            .histogram(RetunableHistogram::<4, Checked, ExpandOnly, u32, _>::new(bounds).unwrap())
            .build();
        let mut left = empty;
        let mut right = empty;
        for sample in [-30_i16, -5, 10] {
            left.update(sample).unwrap();
        }
        for sample in [0_i16, 15, 40] {
            right.update(sample).unwrap();
        }
        let mut sequential = empty;
        for sample in [-30_i16, -5, 10, 0, 15, 40] {
            sequential.update(sample).unwrap();
        }
        assert_eq!(left.histogram().epoch(), 0);
        left.merge(&right).unwrap();
        assert_eq!(left, sequential);
        assert_eq!(left.snapshot().histogram.samples, 6);

        let outcome = right.complete_histogram_epoch().unwrap();
        assert_eq!(outcome.next_epoch, 1);
        assert_eq!(right.histogram().epoch(), 1);
        let before = left;
        assert_eq!(left.merge(&right), Err(Error::InvalidConfiguration));
        assert_eq!(left, before);
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_adaptive_processor_evaluates_at_compile_time() {
        const COUNT: (u32, u32) = {
            let bounds = match HistogramBounds::<i16>::new(-50, 50) {
                Ok(b) => b,
                Err(_) => panic!("valid"),
            };
            let lags = LagCorrelations::<2, Checked, u32, i16>::new();
            let hist = match RetunableHistogram::<4, Checked, ExpandOnly, u32, i16>::new(bounds) {
                Ok(h) => h,
                Err(_) => panic!("valid"),
            };
            let empty = AdaptiveBuilder::<i16>::new()
                .higher_moments(HigherMoments::<Checked, u32, _>::new())
                .lag_correlations(lags)
                .histogram(hist)
                .build();
            let mut left = empty;
            let mut right = empty;
            assert!(
                <AdaptiveProcessor<i16, _, _, _, _, _, _, _, _> as AdaptiveOnline>::update(
                    &mut left, -10,
                )
                .is_ok()
            );
            assert!(left.update(20).is_ok());
            assert!(
                <AdaptiveProcessor<i16, _, _, _, _, _, _, _, _> as MergeableOnline>::update(
                    &mut right, 30,
                )
                .is_ok()
            );
            assert!(
                <AdaptiveProcessor<i16, _, _, _, _, _, _, _, _> as MergeableOnline>::merge(
                    &mut left, &right,
                )
                .is_ok()
            );
            let snap =
                <AdaptiveProcessor<i16, _, _, _, _, _, _, _, _> as AdaptiveOnline>::snapshot(&left);
            let count = match snap.higher_moments {
                Some(hm) => hm.samples.get(),
                None => panic!("non-empty"),
            };
            let epoch = match left.complete_histogram_epoch() {
                Ok(o) => o.next_epoch,
                Err(_) => panic!("retune"),
            };
            assert!(left.histogram().epoch() == epoch);
            <AdaptiveProcessor<i16, _, _, _, _, _, _, _, _> as AdaptiveOnline>::reset(&mut left);
            <AdaptiveProcessor<i16, _, _, _, _, _, _, _, _> as MergeableOnline>::reset(&mut right);
            (count, epoch)
        };
        assert_eq!(COUNT, (3, 1));
    }
}
