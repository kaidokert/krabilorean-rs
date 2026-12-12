//! Preset [`OnlineProcessor`] and [`AdaptiveProcessor`] type aliases and `const` constructors.

use crate::Error;
use crate::arithmetic::NearestTiesAway;
use crate::distribution::Quantile;
use crate::histogram::HistogramBounds;
use crate::metadata::{
    ADAPTIVE_LAG_CORRELATION, AdaptiveProfileDescriptor, Descriptor, adaptive_ordinal_drift,
};
use crate::online::{
    AdaptiveBuilder, AdaptiveProcessor, AdaptiveSnapshot, CentroidHistogram, Disabled,
    EmptyOnlineProfile, EwVariance, ExactCategoricalTable, Extrema, HeavyHitters, HigherMomentWord,
    HigherMoments, LagCorrelations, LinearHistogram, MAX_PROVEN_HIGHER_MOMENT_SAMPLES,
    OnlineBuilder, OnlineProcessor, OnlineSnapshot, OrdinalDrift, P2Quantile, P2Word,
    PowerOfTwoHistogram, RetunableHistogram, RetunePolicy, RunningMoments, SuccessiveDifference,
    ThresholdCrossings, ThresholdRuns, TransientConfig, TransientIndicator, TransientRulePolicy,
    adaptive_centroids_descriptor, ew_variance_descriptor, higher_moments_descriptor,
    p2_quantile_descriptor, retunable_histogram_descriptor, transient_descriptor,
};
use crate::policy::{Checked, OverflowPolicy};
use crate::sample::{HistogramWord, MomentWord, SignedWord};

/// Adaptive characterization profile for control-loop and sensor monitoring combining EW,
/// cumulative, recent-window, and epoch estimators.
pub type ServoAdaptiveProfile<
    const ALPHA_SHIFT: u32,
    const SHORT: usize,
    const LONG: usize,
    const LAGS: usize,
    const BINS: usize,
    const CENTROIDS: usize,
    T,
    O,
    P,
    S,
> = AdaptiveProcessor<
    S,
    EwVariance<ALPHA_SHIFT, 16, NearestTiesAway, O, u32, S>,
    HigherMoments<O, u32, S>,
    LagCorrelations<LAGS, O, u32, S>,
    OrdinalDrift<SHORT, LONG, O, u32, S>,
    TransientIndicator<ALPHA_SHIFT, 16, T, NearestTiesAway, O, u32, S>,
    RetunableHistogram<BINS, O, P, u32, S>,
    P2Quantile<u32, S>,
    CentroidHistogram<CENTROIDS, O, u32, S>,
>;

/// Builds a [`ServoAdaptiveProfile`] over the signed sample word `S` (rejects `transient.minimum_samples() >` [`MAX_PROVEN_HIGHER_MOMENT_SAMPLES`]).
pub const fn servo_adaptive_profile<
    const ALPHA_SHIFT: u32,
    const SHORT: usize,
    const LONG: usize,
    const LAGS: usize,
    const BINS: usize,
    const CENTROIDS: usize,
    T: TransientRulePolicy,
    O: OverflowPolicy,
    P: RetunePolicy,
    S: SignedWord + HigherMomentWord + HistogramWord + P2Word,
>(
    histogram_bounds: HistogramBounds<S>,
    quantile: Quantile,
    transient: TransientConfig<T>,
) -> Result<ServoAdaptiveProfile<ALPHA_SHIFT, SHORT, LONG, LAGS, BINS, CENTROIDS, T, O, P, S>, Error>
{
    if transient.minimum_samples().get() > MAX_PROVEN_HIGHER_MOMENT_SAMPLES {
        return Err(Error::InvalidConfiguration);
    }
    Ok(AdaptiveProcessor::new(
        EwVariance::new(),
        HigherMoments::new(),
        LagCorrelations::new(),
        OrdinalDrift::new(),
        crate::const_try!(TransientIndicator::new(transient)),
        crate::const_try!(RetunableHistogram::new(histogram_bounds)),
        crate::const_try!(P2Quantile::new(quantile)),
        CentroidHistogram::new(),
    ))
}

/// Returns the servo adaptive profile descriptor over `S` without runtime transient settings.
pub const fn servo_adaptive_descriptor<
    const ALPHA_SHIFT: u32,
    const SHORT: usize,
    const LONG: usize,
    const LAGS: usize,
    const BINS: usize,
    const CENTROIDS: usize,
    P: RetunePolicy,
    S: SignedWord + HigherMomentWord + HistogramWord + P2Word,
>(
    histogram_bounds: HistogramBounds<S>,
    quantile: Quantile,
) -> Result<AdaptiveProfileDescriptor<S>, Error> {
    if !crate::planning::adaptive_dimensions_are_valid::<
        ALPHA_SHIFT,
        SHORT,
        LONG,
        LAGS,
        BINS,
        CENTROIDS,
        P,
    >() || quantile.numerator() == 0
        || quantile.numerator() >= quantile.denominator().get()
    {
        return Err(Error::InvalidConfiguration);
    }
    let (variance, ordinal, transient, higher, lags, histogram, quantile_field, centroids) = const {
        (
            ew_variance_descriptor::<S, u32>(ALPHA_SHIFT),
            adaptive_ordinal_drift::<u32>(LONG),
            transient_descriptor::<S, u32>(ALPHA_SHIFT),
            higher_moments_descriptor::<S, u32>(),
            ADAPTIVE_LAG_CORRELATION,
            retunable_histogram_descriptor::<S, u32>(),
            p2_quantile_descriptor::<S, u32>(),
            adaptive_centroids_descriptor::<S, u32>(),
        )
    };
    let fields: [Descriptor; 8] = [
        variance,
        higher,
        lags,
        ordinal,
        transient,
        histogram,
        quantile_field,
        centroids,
    ];
    Ok(AdaptiveProfileDescriptor {
        transient: None,
        fields,
        alpha_shift: ALPHA_SHIFT,
        short_ordinal_samples: SHORT,
        long_ordinal_samples: LONG,
        correlation_lags: LAGS,
        histogram_bins: BINS,
        histogram_lower: histogram_bounds.lower(),
        histogram_upper: histogram_bounds.upper(),
        retune_policy: P::DESCRIPTOR,
        centroid_capacity: CENTROIDS,
        quantile_numerator: quantile.numerator(),
        quantile_denominator: quantile.denominator(),
    })
}

/// Returns the servo adaptive profile descriptor over `S` with runtime transient settings (rejects `config.minimum_samples() >` [`MAX_PROVEN_HIGHER_MOMENT_SAMPLES`]).
pub const fn servo_adaptive_descriptor_with_transient<
    const ALPHA_SHIFT: u32,
    const SHORT: usize,
    const LONG: usize,
    const LAGS: usize,
    const BINS: usize,
    const CENTROIDS: usize,
    T: TransientRulePolicy,
    O: OverflowPolicy,
    P: RetunePolicy,
    S: SignedWord + HigherMomentWord + HistogramWord + P2Word,
>(
    histogram_bounds: HistogramBounds<S>,
    quantile: Quantile,
    config: TransientConfig<T>,
) -> Result<AdaptiveProfileDescriptor<S>, Error> {
    if config.minimum_samples().get() > MAX_PROVEN_HIGHER_MOMENT_SAMPLES {
        return Err(Error::InvalidConfiguration);
    }
    let mut descriptor = crate::const_try!(servo_adaptive_descriptor::<
        ALPHA_SHIFT,
        SHORT,
        LONG,
        LAGS,
        BINS,
        CENTROIDS,
        P,
        S,
    >(histogram_bounds, quantile));
    let transient = crate::const_try!(TransientIndicator::<
        ALPHA_SHIFT,
        16,
        T,
        NearestTiesAway,
        O,
        u32,
        S,
    >::new(config))
    .descriptor();
    descriptor.fields[4] = transient.profile;
    descriptor.transient = Some(transient);
    Ok(descriptor)
}

/// Mergeable interval shape profile: higher moments, lag correlations, and adaptive centroids.
pub type ServoIntervalShapeProfile<const LAGS: usize, const CENTROIDS: usize, O, S> =
    AdaptiveProcessor<
        S,
        Disabled,
        HigherMoments<O, u32, S>,
        LagCorrelations<LAGS, O, u32, S>,
        Disabled,
        Disabled,
        Disabled,
        Disabled,
        CentroidHistogram<CENTROIDS, O, u32, S>,
    >;

/// Builds an empty [`ServoIntervalShapeProfile`] over the signed sample word `S`.
pub const fn servo_interval_shape_profile<
    const LAGS: usize,
    const CENTROIDS: usize,
    O: OverflowPolicy,
    S: SignedWord + HigherMomentWord,
>() -> ServoIntervalShapeProfile<LAGS, CENTROIDS, O, S> {
    AdaptiveProcessor::new(
        Disabled,
        HigherMoments::new(),
        LagCorrelations::new(),
        Disabled,
        Disabled,
        Disabled,
        Disabled,
        CentroidHistogram::new(),
    )
}

/// Exact mergeable extrema, raw moments, and successive-difference profile (`u32` counters).
pub type CoreMergeProfile<O, S> = OnlineProcessor<
    S,
    Extrema<O, u32, S>,
    Disabled,
    RunningMoments<O, u32, S>,
    SuccessiveDifference<O, u32, S>,
    Disabled,
    Disabled,
    Disabled,
>;

/// Snapshot of [`CoreMergeProfile`].
pub type CoreMergeSnapshot<'a, O, S> = OnlineSnapshot<
    'a,
    S,
    Extrema<O, u32, S>,
    Disabled,
    RunningMoments<O, u32, S>,
    SuccessiveDifference<O, u32, S>,
    Disabled,
    Disabled,
    Disabled,
>;

/// Builds an empty [`CoreMergeProfile`] template for [`IntervalHistory::from_empty`](crate::interval::IntervalHistory::from_empty).
pub const fn core_merge_empty<O: OverflowPolicy, S: MomentWord>()
-> EmptyOnlineProfile<CoreMergeProfile<O, S>> {
    OnlineBuilder::<S>::new()
        .extrema::<O, u32>()
        .moments::<O, u32>()
        .successive_difference::<O, u32>()
        .build_empty()
}

/// Builds an empty [`CoreMergeProfile`].
pub const fn core_merge_profile<O: OverflowPolicy, S: MomentWord>() -> CoreMergeProfile<O, S> {
    core_merge_empty::<O, S>().into_profile()
}

/// [`CoreMergeProfile`] slots plus [`PowerOfTwoHistogram`] (`1 <= N <= S::POWER_OF_TWO_CELLS`).
pub type PowerOfTwoDistributionProfile<const N: usize, O, S> = OnlineProcessor<
    S,
    Extrema<O, u32, S>,
    Disabled,
    RunningMoments<O, u32, S>,
    SuccessiveDifference<O, u32, S>,
    PowerOfTwoHistogram<N, O, u32, S>,
    Disabled,
    Disabled,
>;

/// Snapshot of [`PowerOfTwoDistributionProfile`].
pub type PowerOfTwoDistributionSnapshot<'a, const N: usize, O, S> = OnlineSnapshot<
    'a,
    S,
    Extrema<O, u32, S>,
    Disabled,
    RunningMoments<O, u32, S>,
    SuccessiveDifference<O, u32, S>,
    PowerOfTwoHistogram<N, O, u32, S>,
    Disabled,
    Disabled,
>;

/// Builds an empty [`PowerOfTwoDistributionProfile`] template for [`IntervalHistory::from_empty`](crate::interval::IntervalHistory::from_empty).
pub const fn power_of_two_distribution_empty<
    const N: usize,
    O: OverflowPolicy,
    S: MomentWord + HistogramWord,
>() -> EmptyOnlineProfile<PowerOfTwoDistributionProfile<N, O, S>> {
    OnlineBuilder::<S>::new()
        .extrema::<O, u32>()
        .moments::<O, u32>()
        .successive_difference::<O, u32>()
        .power_of_two_histogram::<N, O, u32>()
        .build_empty()
}

/// Builds an empty [`PowerOfTwoDistributionProfile`].
pub const fn power_of_two_distribution_profile<
    const N: usize,
    O: OverflowPolicy,
    S: MomentWord + HistogramWord,
>() -> PowerOfTwoDistributionProfile<N, O, S> {
    power_of_two_distribution_empty::<N, O, S>().into_profile()
}

/// [`CoreMergeProfile`] slots plus [`ExactCategoricalTable`].
pub type ExactCategoricalProfile<const CAPACITY: usize, O, S> = OnlineProcessor<
    S,
    Extrema<O, u32, S>,
    Disabled,
    RunningMoments<O, u32, S>,
    SuccessiveDifference<O, u32, S>,
    ExactCategoricalTable<CAPACITY, O, u32, S>,
    Disabled,
    Disabled,
>;

/// Snapshot of [`ExactCategoricalProfile`].
pub type ExactCategoricalProfileSnapshot<'a, const CAPACITY: usize, O, S> = OnlineSnapshot<
    'a,
    S,
    Extrema<O, u32, S>,
    Disabled,
    RunningMoments<O, u32, S>,
    SuccessiveDifference<O, u32, S>,
    ExactCategoricalTable<CAPACITY, O, u32, S>,
    Disabled,
    Disabled,
>;

/// Builds an empty [`ExactCategoricalProfile`] template for [`IntervalHistory::from_empty`](crate::interval::IntervalHistory::from_empty).
pub const fn exact_categorical_empty<const CAPACITY: usize, O: OverflowPolicy, S: MomentWord>()
-> EmptyOnlineProfile<ExactCategoricalProfile<CAPACITY, O, S>> {
    OnlineBuilder::<S>::new()
        .extrema::<O, u32>()
        .moments::<O, u32>()
        .successive_difference::<O, u32>()
        .exact_categorical::<CAPACITY, O, u32>()
        .build_empty()
}

/// Builds an empty [`ExactCategoricalProfile`].
pub const fn exact_categorical_profile<const CAPACITY: usize, O: OverflowPolicy, S: MomentWord>()
-> ExactCategoricalProfile<CAPACITY, O, S> {
    exact_categorical_empty::<CAPACITY, O, S>().into_profile()
}

/// [`CoreMergeProfile`] slots plus [`HeavyHitters`].
pub type HeavyHittersProfile<const CAPACITY: usize, O, S> = OnlineProcessor<
    S,
    Extrema<O, u32, S>,
    Disabled,
    RunningMoments<O, u32, S>,
    SuccessiveDifference<O, u32, S>,
    HeavyHitters<CAPACITY, O, u32, S>,
    Disabled,
    Disabled,
>;

/// Snapshot of [`HeavyHittersProfile`].
pub type HeavyHittersProfileSnapshot<'a, const CAPACITY: usize, O, S> = OnlineSnapshot<
    'a,
    S,
    Extrema<O, u32, S>,
    Disabled,
    RunningMoments<O, u32, S>,
    SuccessiveDifference<O, u32, S>,
    HeavyHitters<CAPACITY, O, u32, S>,
    Disabled,
    Disabled,
>;

/// Builds an empty [`HeavyHittersProfile`] template for [`IntervalHistory::from_empty`](crate::interval::IntervalHistory::from_empty).
pub const fn heavy_hitters_empty<const CAPACITY: usize, O: OverflowPolicy, S: MomentWord>()
-> EmptyOnlineProfile<HeavyHittersProfile<CAPACITY, O, S>> {
    OnlineBuilder::<S>::new()
        .extrema::<O, u32>()
        .moments::<O, u32>()
        .successive_difference::<O, u32>()
        .heavy_hitters::<CAPACITY, O, u32>()
        .build_empty()
}

/// Builds an empty [`HeavyHittersProfile`].
pub const fn heavy_hitters_profile<const CAPACITY: usize, O: OverflowPolicy, S: MomentWord>()
-> HeavyHittersProfile<CAPACITY, O, S> {
    heavy_hitters_empty::<CAPACITY, O, S>().into_profile()
}

/// [`CoreMergeProfile`] slots plus mergeable threshold crossings and strict-high runs.
pub type ActivityMergeProfile<O, S> = OnlineProcessor<
    S,
    Extrema<O, u32, S>,
    Disabled,
    RunningMoments<O, u32, S>,
    SuccessiveDifference<O, u32, S>,
    Disabled,
    ThresholdCrossings<O, u32, S>,
    ThresholdRuns<O, u32, S>,
>;

/// Snapshot of [`ActivityMergeProfile`].
pub type ActivityMergeSnapshot<'a, O, S> = OnlineSnapshot<
    'a,
    S,
    Extrema<O, u32, S>,
    Disabled,
    RunningMoments<O, u32, S>,
    SuccessiveDifference<O, u32, S>,
    Disabled,
    ThresholdCrossings<O, u32, S>,
    ThresholdRuns<O, u32, S>,
>;

/// Builds an empty [`ActivityMergeProfile`] template for [`IntervalHistory::from_empty`](crate::interval::IntervalHistory::from_empty).
pub const fn activity_merge_empty<O: OverflowPolicy, S: MomentWord>(
    threshold: S,
) -> EmptyOnlineProfile<ActivityMergeProfile<O, S>> {
    OnlineBuilder::<S>::new()
        .extrema::<O, u32>()
        .moments::<O, u32>()
        .successive_difference::<O, u32>()
        .threshold_crossings::<O, u32>(threshold)
        .threshold_runs::<O, u32>(threshold)
        .build_empty()
}

/// Builds an empty [`ActivityMergeProfile`] with a threshold shared by crossings and runs.
pub const fn activity_merge_profile<O: OverflowPolicy, S: MomentWord>(
    threshold: S,
) -> ActivityMergeProfile<O, S> {
    activity_merge_empty::<O, S>(threshold).into_profile()
}

/// [`ActivityMergeProfile`] slots plus [`LinearHistogram`].
pub type FullMergeProfile<const BINS: usize, O, S> = OnlineProcessor<
    S,
    Extrema<O, u32, S>,
    Disabled,
    RunningMoments<O, u32, S>,
    SuccessiveDifference<O, u32, S>,
    LinearHistogram<BINS, O, u32, S>,
    ThresholdCrossings<O, u32, S>,
    ThresholdRuns<O, u32, S>,
>;

/// Snapshot of [`FullMergeProfile`].
pub type FullMergeSnapshot<'a, const BINS: usize, O, S> = OnlineSnapshot<
    'a,
    S,
    Extrema<O, u32, S>,
    Disabled,
    RunningMoments<O, u32, S>,
    SuccessiveDifference<O, u32, S>,
    LinearHistogram<BINS, O, u32, S>,
    ThresholdCrossings<O, u32, S>,
    ThresholdRuns<O, u32, S>,
>;

/// Parameters for [`FullMergeProfile`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FullMergeProfileConfig<S> {
    histogram_bounds: HistogramBounds<S>,
    threshold: S,
}

impl<S: Copy> FullMergeProfileConfig<S> {
    /// Combines inclusive histogram bounds with the threshold shared by crossings and runs.
    pub const fn new(histogram_bounds: HistogramBounds<S>, threshold: S) -> Self {
        Self {
            histogram_bounds,
            threshold,
        }
    }

    /// Returns the inclusive linear-histogram bounds.
    pub const fn histogram_bounds(self) -> HistogramBounds<S> {
        self.histogram_bounds
    }

    /// Returns the threshold shared by crossing and run summaries.
    pub const fn threshold(self) -> S {
        self.threshold
    }
}

impl<S: MomentWord + HistogramWord> FullMergeProfileConfig<S> {
    /// Builds an empty [`FullMergeProfile`] template for [`IntervalHistory::from_empty`](crate::interval::IntervalHistory::from_empty).
    pub const fn build_empty<const BINS: usize, O: OverflowPolicy>(
        self,
    ) -> Result<EmptyOnlineProfile<FullMergeProfile<BINS, O, S>>, Error> {
        match OnlineBuilder::<S>::new()
            .extrema::<O, u32>()
            .moments::<O, u32>()
            .successive_difference::<O, u32>()
            .linear_histogram::<BINS, O, u32>(self.histogram_bounds)
        {
            Ok(builder) => Ok(builder
                .threshold_crossings::<O, u32>(self.threshold)
                .threshold_runs::<O, u32>(self.threshold)
                .build_empty()),
            Err(error) => Err(error),
        }
    }

    /// Builds an empty [`FullMergeProfile`].
    pub const fn build<const BINS: usize, O: OverflowPolicy>(
        self,
    ) -> Result<FullMergeProfile<BINS, O, S>, Error> {
        match self.build_empty::<BINS, O>() {
            Ok(template) => Ok(template.into_profile()),
            Err(error) => Err(error),
        }
    }
}

/// Mergeable [`HigherMoments`], [`LagCorrelations`], and [`CentroidHistogram`] profile (`LAGS >= 1`, `CENTROIDS >= 3`, `u32` counters, `<=` [`MAX_PROVEN_HIGHER_MOMENT_SAMPLES`] samples).
pub type IntervalShapeProfile<const LAGS: usize, const CENTROIDS: usize, S> = AdaptiveProcessor<
    S,
    Disabled,
    HigherMoments<Checked, u32, S>,
    LagCorrelations<LAGS, Checked, u32, S>,
    Disabled,
    Disabled,
    Disabled,
    Disabled,
    CentroidHistogram<CENTROIDS, Checked, u32, S>,
>;

/// Snapshot of [`IntervalShapeProfile`].
pub type IntervalShapeSnapshot<'a, const LAGS: usize, const CENTROIDS: usize, S> = AdaptiveSnapshot<
    'a,
    S,
    Disabled,
    HigherMoments<Checked, u32, S>,
    LagCorrelations<LAGS, Checked, u32, S>,
    Disabled,
    Disabled,
    Disabled,
    Disabled,
    CentroidHistogram<CENTROIDS, Checked, u32, S>,
>;

/// Builds an empty [`IntervalShapeProfile`] template for [`IntervalHistory::from_empty`](crate::interval::IntervalHistory::from_empty).
pub const fn interval_shape_empty<
    const LAGS: usize,
    const CENTROIDS: usize,
    S: SignedWord + HigherMomentWord,
>() -> EmptyOnlineProfile<IntervalShapeProfile<LAGS, CENTROIDS, S>> {
    EmptyOnlineProfile::new(
        AdaptiveBuilder::<S>::new()
            .higher_moments(HigherMoments::new())
            .lag_correlations(LagCorrelations::new())
            .centroids(CentroidHistogram::new())
            .build(),
    )
}

/// Builds an empty [`IntervalShapeProfile`].
pub const fn interval_shape_profile<
    const LAGS: usize,
    const CENTROIDS: usize,
    S: SignedWord + HigherMomentWord,
>() -> IntervalShapeProfile<LAGS, CENTROIDS, S> {
    interval_shape_empty::<LAGS, CENTROIDS, S>().into_profile()
}

/// Eight-slot [`AdaptiveProcessor`] preset over signed word `S` (`u32` counters, [`Checked`], `<=` [`MAX_PROVEN_HIGHER_MOMENT_SAMPLES`] samples).
pub type AdaptiveProfile<
    const ALPHA_SHIFT: u32,
    const LAGS: usize,
    const SHORT: usize,
    const LONG: usize,
    const BINS: usize,
    const CENTROIDS: usize,
    T,
    P,
    S,
> = AdaptiveProcessor<
    S,
    EwVariance<ALPHA_SHIFT, 16, NearestTiesAway, Checked, u32, S>,
    HigherMoments<Checked, u32, S>,
    LagCorrelations<LAGS, Checked, u32, S>,
    OrdinalDrift<SHORT, LONG, Checked, u32, S>,
    TransientIndicator<ALPHA_SHIFT, 16, T, NearestTiesAway, Checked, u32, S>,
    RetunableHistogram<BINS, Checked, P, u32, S>,
    P2Quantile<u32, S>,
    CentroidHistogram<CENTROIDS, Checked, u32, S>,
>;

/// Snapshot of [`AdaptiveProfile`].
pub type AdaptiveProfileSnapshot<
    'a,
    const ALPHA_SHIFT: u32,
    const LAGS: usize,
    const SHORT: usize,
    const LONG: usize,
    const BINS: usize,
    const CENTROIDS: usize,
    T,
    P,
    S,
> = AdaptiveSnapshot<
    'a,
    S,
    EwVariance<ALPHA_SHIFT, 16, NearestTiesAway, Checked, u32, S>,
    HigherMoments<Checked, u32, S>,
    LagCorrelations<LAGS, Checked, u32, S>,
    OrdinalDrift<SHORT, LONG, Checked, u32, S>,
    TransientIndicator<ALPHA_SHIFT, 16, T, NearestTiesAway, Checked, u32, S>,
    RetunableHistogram<BINS, Checked, P, u32, S>,
    P2Quantile<u32, S>,
    CentroidHistogram<CENTROIDS, Checked, u32, S>,
>;

/// Builds an empty eight-slot [`AdaptiveProfile`] over signed word `S` (rejects `transient.minimum_samples() >` [`MAX_PROVEN_HIGHER_MOMENT_SAMPLES`]).
#[allow(clippy::type_complexity)]
pub const fn adaptive_profile<
    const ALPHA_SHIFT: u32,
    const LAGS: usize,
    const SHORT: usize,
    const LONG: usize,
    const BINS: usize,
    const CENTROIDS: usize,
    T: TransientRulePolicy,
    P: RetunePolicy,
    S: SignedWord + HigherMomentWord + HistogramWord + P2Word,
>(
    histogram_bounds: HistogramBounds<S>,
    quantile: Quantile,
    transient: TransientConfig<T>,
) -> Result<AdaptiveProfile<ALPHA_SHIFT, LAGS, SHORT, LONG, BINS, CENTROIDS, T, P, S>, Error> {
    if transient.minimum_samples().get() > MAX_PROVEN_HIGHER_MOMENT_SAMPLES {
        return Err(Error::InvalidConfiguration);
    }
    Ok(AdaptiveBuilder::<S>::new()
        .variance(EwVariance::new())
        .higher_moments(HigherMoments::new())
        .lag_correlations(LagCorrelations::new())
        .ordinal_drift(OrdinalDrift::new())
        .transient(crate::const_try!(TransientIndicator::new(transient)))
        .histogram(crate::const_try!(RetunableHistogram::new(histogram_bounds)))
        .quantile(crate::const_try!(P2Quantile::new(quantile)))
        .centroids(CentroidHistogram::new())
        .build())
}

#[cfg(test)]
mod tests {
    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};

    use super::{
        ActivityMergeProfile, ActivityMergeSnapshot, AdaptiveProfile, AdaptiveProfileSnapshot,
        CoreMergeProfile, CoreMergeSnapshot, ExactCategoricalProfile,
        ExactCategoricalProfileSnapshot, FullMergeProfile, FullMergeProfileConfig,
        FullMergeSnapshot, HeavyHittersProfile, HeavyHittersProfileSnapshot, IntervalShapeProfile,
        IntervalShapeSnapshot, PowerOfTwoDistributionProfile, PowerOfTwoDistributionSnapshot,
        activity_merge_empty, activity_merge_profile, adaptive_profile, core_merge_profile,
        exact_categorical_empty, exact_categorical_profile, heavy_hitters_empty,
        heavy_hitters_profile, interval_shape_empty, interval_shape_profile,
        power_of_two_distribution_empty, power_of_two_distribution_profile,
    };
    use crate::Error;
    use crate::arithmetic::NearestTiesAway;
    use crate::distribution::Quantile;
    use crate::histogram::HistogramBounds;
    use crate::interval::IntervalHistory;
    use crate::online::{
        AdaptiveBuilder, AdaptiveProcessor, CentroidHistogram, Directional, Disabled, Either,
        EwVariance, ExpandOnly, HigherMomentWord, HigherMoments, HysteresisMargin, LagCorrelations,
        MAX_PROVEN_HIGHER_MOMENT_SAMPLES, OnlineBuilder, OrdinalDrift, P2Quantile, P2Word,
        PositiveDeviation, RetunableHistogram, TransientConfig, TransientIndicator,
    };
    use crate::policy::Checked;
    use crate::sample::{HistogramWord, MomentWord, SignedWord};

    fn check_presets_at_word<S: MomentWord + HistogramWord>() {
        let (min, max) = (S::MIN.to_i64(), S::MAX.to_i64());
        let span = max - min;
        let mid = min + span / 2;
        let quarter = span / 4;
        let threshold = S::try_from_i64(mid).expect("mid in range");
        let bounds = HistogramBounds::new(
            S::try_from_i64(min + quarter).expect("lo"),
            S::try_from_i64(max - quarter).expect("hi"),
        )
        .expect("valid bounds");

        let stream: [S; 9] = [
            S::MIN,
            S::try_from_i64(min + quarter).expect("in range"),
            threshold,
            S::try_from_i64(max - quarter).expect("in range"),
            S::MAX,
            threshold,
            S::MIN,
            S::MAX,
            threshold,
        ];

        let mut core: CoreMergeProfile<Checked, S> = core_merge_profile();
        let mut core_manual = OnlineBuilder::<S>::new()
            .extrema::<Checked, u32>()
            .moments::<Checked, u32>()
            .successive_difference::<Checked, u32>()
            .build();
        for &s in &stream {
            assert_eq!(core.update(s), core_manual.update(s));
        }
        let core_snap: CoreMergeSnapshot<'_, Checked, S> = core.snapshot();
        assert_eq!(core_snap, core_manual.snapshot());

        let mut act: ActivityMergeProfile<Checked, S> = activity_merge_profile(threshold);
        let mut act_manual = OnlineBuilder::<S>::new()
            .extrema::<Checked, u32>()
            .moments::<Checked, u32>()
            .successive_difference::<Checked, u32>()
            .threshold_crossings::<Checked, u32>(threshold)
            .threshold_runs::<Checked, u32>(threshold)
            .build();
        let mut act_left = activity_merge_empty::<Checked, S>(threshold).into_profile();
        let mut act_right = act_left;
        for &s in &stream {
            assert_eq!(act.update(s), act_manual.update(s));
        }
        for &s in &stream[..4] {
            act_left.update(s).expect("left");
        }
        for &s in &stream[4..] {
            act_right.update(s).expect("right");
        }
        act_left.merge(&act_right).expect("merge");
        assert_eq!(act_left, act);
        let act_snap: ActivityMergeSnapshot<'_, Checked, S> = act.snapshot();
        assert_eq!(act_snap, act_manual.snapshot());

        let cfg = FullMergeProfileConfig::new(bounds, threshold);
        assert_eq!(
            (cfg.histogram_bounds(), cfg.threshold()),
            (bounds, threshold)
        );
        let mut full: FullMergeProfile<4, Checked, S> = cfg.build().expect("valid");
        let mut full_manual = OnlineBuilder::<S>::new()
            .extrema::<Checked, u32>()
            .moments::<Checked, u32>()
            .successive_difference::<Checked, u32>()
            .linear_histogram::<4, Checked, u32>(bounds)
            .expect("valid")
            .threshold_crossings::<Checked, u32>(threshold)
            .threshold_runs::<Checked, u32>(threshold)
            .build();
        let mut full_left = cfg
            .build_empty::<4, Checked>()
            .expect("valid")
            .into_profile();
        let mut full_right = full_left;
        for &s in &stream {
            assert_eq!(full.update(s), full_manual.update(s));
        }
        for &s in &stream[..5] {
            full_left.update(s).expect("left");
        }
        for &s in &stream[5..] {
            full_right.update(s).expect("right");
        }
        full_left.merge(&full_right).expect("merge");
        assert_eq!(full_left, full);
        let full_snap: FullMergeSnapshot<'_, 4, Checked, S> = full.snapshot();
        assert_eq!(full_snap, full_manual.snapshot());

        let mut pow: PowerOfTwoDistributionProfile<4, Checked, S> =
            power_of_two_distribution_profile();
        let mut pow_manual = OnlineBuilder::<S>::new()
            .extrema::<Checked, u32>()
            .moments::<Checked, u32>()
            .successive_difference::<Checked, u32>()
            .power_of_two_histogram::<4, Checked, u32>()
            .build();
        for &s in &stream {
            assert_eq!(pow.update(s), pow_manual.update(s));
        }
        let pow_snap: PowerOfTwoDistributionSnapshot<'_, 4, Checked, S> = pow.snapshot();
        assert_eq!(pow_snap, pow_manual.snapshot());

        let mut cat: ExactCategoricalProfile<8, Checked, S> = exact_categorical_profile();
        let mut cat_manual = OnlineBuilder::<S>::new()
            .extrema::<Checked, u32>()
            .moments::<Checked, u32>()
            .successive_difference::<Checked, u32>()
            .exact_categorical::<8, Checked, u32>()
            .build();
        for &s in &stream {
            assert_eq!(cat.update(s), cat_manual.update(s));
        }
        let cat_snap: ExactCategoricalProfileSnapshot<'_, 8, Checked, S> = cat.snapshot();
        assert_eq!(cat_snap, cat_manual.snapshot());

        let mut hh: HeavyHittersProfile<3, Checked, S> = heavy_hitters_profile();
        let mut hh_manual = OnlineBuilder::<S>::new()
            .extrema::<Checked, u32>()
            .moments::<Checked, u32>()
            .successive_difference::<Checked, u32>()
            .heavy_hitters::<3, Checked, u32>()
            .build();
        for &s in &stream {
            assert_eq!(hh.update(s), hh_manual.update(s));
        }
        let hh_snap: HeavyHittersProfileSnapshot<'_, 3, Checked, S> = hh.snapshot();
        assert_eq!(hh_snap, hh_manual.snapshot());
    }

    #[test]
    fn all_mergeable_presets_match_builder_at_every_supported_word() {
        check_presets_at_word::<i8>();
        check_presets_at_word::<i16>();
        check_presets_at_word::<i32>();
        check_presets_at_word::<u8>();
        check_presets_at_word::<u16>();
        check_presets_at_word::<u32>();
        check_presets_at_word::<FixedI8<U4>>();
        check_presets_at_word::<FixedI16<U8>>();
        check_presets_at_word::<FixedI32<U16>>();
        check_presets_at_word::<FixedU8<U4>>();
        check_presets_at_word::<FixedU16<U8>>();
        check_presets_at_word::<FixedU32<U16>>();
    }

    #[test]
    fn invalid_capacities_and_const_interval_templates_work() {
        const BOUNDS: HistogramBounds<i16> = match HistogramBounds::from_i16(-10, 10) {
            Ok(b) => b,
            Err(_) => panic!("valid"),
        };
        const CFG: FullMergeProfileConfig<i16> = FullMergeProfileConfig::new(BOUNDS, 0);
        const BAD_FULL: Result<FullMergeProfile<0, Checked, i16>, Error> = CFG.build();

        assert_eq!(BAD_FULL, Err(Error::InvalidConfiguration));
        assert_eq!(CFG.build::<0, Checked>(), Err(Error::InvalidConfiguration));

        const FULL_HIST: Result<IntervalHistory<FullMergeProfile<4, Checked, i16>, 2, u32>, Error> =
            match CFG.build_empty() {
                Ok(t) => Ok(IntervalHistory::from_empty(t)),
                Err(e) => Err(e),
            };
        const POW_HIST: IntervalHistory<PowerOfTwoDistributionProfile<8, Checked, i16>, 2, u32> =
            IntervalHistory::from_empty(power_of_two_distribution_empty());
        const CAT_HIST: IntervalHistory<ExactCategoricalProfile<8, Checked, i16>, 2, u32> =
            IntervalHistory::from_empty(exact_categorical_empty());
        const HH_HIST: IntervalHistory<HeavyHittersProfile<4, Checked, i16>, 2, u32> =
            IntervalHistory::from_empty(heavy_hitters_empty());
        const SHAPE_HIST: IntervalHistory<IntervalShapeProfile<3, 5, i16>, 2, u32> =
            IntervalHistory::from_empty(interval_shape_empty());

        assert!(FULL_HIST.is_ok());
        assert_eq!(POW_HIST.status().completed_intervals, 0);
        assert_eq!(CAT_HIST.status().completed_intervals, 0);
        assert_eq!(HH_HIST.status().completed_intervals, 0);
        assert_eq!(SHAPE_HIST.status().completed_intervals, 0);
    }

    fn check_interval_shape_at_word<S: SignedWord + HigherMomentWord>() {
        let (min, max) = (S::MIN.to_i64(), S::MAX.to_i64());
        let quarter = (max - min) / 4;
        let mid = min + (max - min) / 2;
        let stream: [S; 7] = [
            S::MIN,
            S::try_from_i64(min + quarter).expect("in word"),
            S::try_from_i64(mid).expect("in word"),
            S::try_from_i64(max - quarter).expect("in word"),
            S::MAX,
            S::try_from_i64(mid).expect("in word"),
            S::MIN,
        ];

        let mut preset: IntervalShapeProfile<3, 5, S> = interval_shape_profile();
        let mut manual = AdaptiveProcessor::new(
            Disabled,
            HigherMoments::<Checked, u32, S>::new(),
            LagCorrelations::<3, Checked, u32, S>::new(),
            Disabled,
            Disabled,
            Disabled,
            Disabled,
            CentroidHistogram::<5, Checked, u32, S>::new(),
        );
        for &sample in &stream {
            preset.update(sample).unwrap();
            manual.update(sample).unwrap();
            let snap: IntervalShapeSnapshot<'_, 3, 5, S> = preset.snapshot();
            assert_eq!(snap, manual.snapshot());
        }

        for split in 0..=stream.len() {
            let mut left_p: IntervalShapeProfile<3, 5, S> = interval_shape_profile();
            let mut right_p: IntervalShapeProfile<3, 5, S> = interval_shape_profile();
            let mut left_m = AdaptiveProcessor::new(
                Disabled,
                HigherMoments::<Checked, u32, S>::new(),
                LagCorrelations::<3, Checked, u32, S>::new(),
                Disabled,
                Disabled,
                Disabled,
                Disabled,
                CentroidHistogram::<5, Checked, u32, S>::new(),
            );
            let mut right_m = left_m;
            for &s in &stream[..split] {
                left_p.update(s).unwrap();
                left_m.update(s).unwrap();
            }
            for &s in &stream[split..] {
                right_p.update(s).unwrap();
                right_m.update(s).unwrap();
            }
            left_p.merge(&right_p).unwrap();
            left_m.merge(&right_m).unwrap();
            assert_eq!(left_p, left_m);
        }

        let mut history = IntervalHistory::<IntervalShapeProfile<3, 5, S>, 2, u32>::from_empty(
            interval_shape_empty(),
        );
        for &s in &stream[..4] {
            history.update(s).unwrap();
        }
        history.rotate().unwrap();
        for &s in &stream[4..] {
            history.update(s).unwrap();
        }
        let merged = history.merged_recent_with_active(1).unwrap();
        assert_eq!(
            merged.snapshot().higher_moments.unwrap().samples.get(),
            stream.len() as u32
        );
    }

    #[test]
    fn interval_shape_preset_matches_manual_assembly_and_rejects_overflow_transactionally() {
        check_interval_shape_at_word::<i8>();
        check_interval_shape_at_word::<i16>();
        check_interval_shape_at_word::<i32>();
        check_interval_shape_at_word::<FixedI8<U4>>();
        check_interval_shape_at_word::<FixedI16<U8>>();
        check_interval_shape_at_word::<FixedI32<U16>>();

        let mut full: IntervalShapeProfile<2, 4, i16> = interval_shape_profile();
        for idx in 0..MAX_PROVEN_HIGHER_MOMENT_SAMPLES {
            full.update(if idx % 2 == 0 { i16::MIN } else { i16::MAX })
                .unwrap();
        }
        let before_full = full;
        assert_eq!(full.update(0), Err(Error::CapacityExceeded));
        assert_eq!(full, before_full);

        let mut one: IntervalShapeProfile<2, 4, i16> = interval_shape_profile();
        one.update(1).unwrap();
        let before_one = one;
        assert_eq!(one.merge(&full), Err(Error::CapacityExceeded));
        assert_eq!(one, before_one);
    }

    fn check_adaptive_profile_at_word<S: SignedWord + HigherMomentWord + HistogramWord + P2Word>() {
        let (min, max) = (S::MIN.to_i64(), S::MAX.to_i64());
        let quarter = (max - min) / 4;
        let mid = min + (max - min) / 2;
        let bounds = HistogramBounds::new(
            S::try_from_i64(min + quarter).expect("lo"),
            S::try_from_i64(max - quarter).expect("hi"),
        )
        .expect("bounds");
        let quantile = Quantile::new(1, 2).expect("median");
        let transient = TransientConfig::new(2, 512).expect("transient");
        let stream: [S; 7] = [
            S::MIN,
            S::try_from_i64(min + quarter).expect("in word"),
            S::try_from_i64(mid).expect("in word"),
            S::try_from_i64(max - quarter).expect("in word"),
            S::MAX,
            S::try_from_i64(mid).expect("in word"),
            S::MIN,
        ];

        let mut preset: AdaptiveProfile<2, 2, 2, 4, 4, 4, PositiveDeviation, ExpandOnly, S> =
            adaptive_profile(bounds, quantile, transient).expect("valid");
        let mut manual = AdaptiveBuilder::<S>::new()
            .variance(EwVariance::<2, 16, NearestTiesAway, Checked, u32, S>::new())
            .higher_moments(HigherMoments::<Checked, u32, S>::new())
            .lag_correlations(LagCorrelations::<2, Checked, u32, S>::new())
            .ordinal_drift(OrdinalDrift::<2, 4, Checked, u32, S>::new())
            .transient(
                TransientIndicator::<2, 16, _, NearestTiesAway, Checked, u32, S>::new(transient)
                    .unwrap(),
            )
            .histogram(RetunableHistogram::<4, Checked, ExpandOnly, u32, S>::new(bounds).unwrap())
            .quantile(P2Quantile::<u32, S>::new(quantile).unwrap())
            .centroids(CentroidHistogram::<4, Checked, u32, S>::new())
            .build();

        for &sample in &stream {
            preset.update(sample).unwrap();
            manual.update(sample).unwrap();
            let snap: AdaptiveProfileSnapshot<
                '_,
                2,
                2,
                2,
                4,
                4,
                4,
                PositiveDeviation,
                ExpandOnly,
                S,
            > = preset.snapshot();
            assert_eq!(snap, manual.snapshot());
        }

        let outcome = preset.complete_histogram_epoch().unwrap();
        assert_eq!(outcome.next_epoch, 1);
        assert_eq!(preset.histogram().epoch(), 1);
        assert_eq!(preset.transient().config(), transient);
        assert_eq!(
            preset.snapshot().higher_moments.unwrap().samples.get(),
            stream.len() as u32
        );
        assert_eq!(preset.snapshot().histogram.samples, 0);
        preset.reset();
        assert_eq!(preset.snapshot().higher_moments, None);
        assert_eq!(preset.histogram().epoch(), 1);
    }

    #[test]
    fn adaptive_profile_covers_every_signed_word_error_path_and_capacity_rollback() {
        check_adaptive_profile_at_word::<i8>();
        check_adaptive_profile_at_word::<i16>();
        check_adaptive_profile_at_word::<i32>();
        check_adaptive_profile_at_word::<FixedI8<U4>>();
        check_adaptive_profile_at_word::<FixedI16<U8>>();
        check_adaptive_profile_at_word::<FixedI32<U16>>();

        const BOUNDS: HistogramBounds<i16> = match HistogramBounds::from_i16(-50, 50) {
            Ok(b) => b,
            Err(_) => panic!("valid"),
        };
        const QUANTILE: Quantile = match Quantile::new(1, 2) {
            Ok(q) => q,
            Err(_) => panic!("valid"),
        };
        const TRANSIENT: TransientConfig<PositiveDeviation> = match TransientConfig::new(2, 512) {
            Ok(t) => t,
            Err(_) => panic!("valid"),
        };
        const CONST_PROFILE: Result<
            AdaptiveProfile<2, 2, 2, 4, 4, 4, PositiveDeviation, ExpandOnly, i16>,
            Error,
        > = adaptive_profile(BOUNDS, QUANTILE, TRANSIENT);
        assert!(CONST_PROFILE.is_ok());

        // Every runtime slot validation error propagates.
        let max_warmup = TransientConfig::new(MAX_PROVEN_HIGHER_MOMENT_SAMPLES, 512).unwrap();
        assert!(
            adaptive_profile::<2, 2, 2, 4, 4, 4, _, ExpandOnly, i16>(BOUNDS, QUANTILE, max_warmup)
                .is_ok()
        );
        let over_warmup = TransientConfig::new(MAX_PROVEN_HIGHER_MOMENT_SAMPLES + 1, 512).unwrap();
        assert_eq!(
            adaptive_profile::<2, 2, 2, 4, 4, 4, _, ExpandOnly, i16>(BOUNDS, QUANTILE, over_warmup),
            Err(Error::InvalidConfiguration)
        );
        let bad_transient =
            TransientConfig::<Directional<Either>>::directional(2, 512, 300).unwrap();
        let bounds_i8 = HistogramBounds::new(-10_i8, 10).unwrap();
        assert_eq!(
            adaptive_profile::<2, 2, 2, 4, 4, 4, _, ExpandOnly, i8>(
                bounds_i8,
                QUANTILE,
                bad_transient,
            ),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            adaptive_profile::<2, 2, 2, 4, 0, 4, _, ExpandOnly, i16>(BOUNDS, QUANTILE, TRANSIENT),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            adaptive_profile::<2, 2, 2, 4, 4, 4, _, HysteresisMargin<50, 10>, i16>(
                BOUNDS, QUANTILE, TRANSIENT,
            ),
            Err(Error::InvalidConfiguration)
        );
        let edge_quantile = Quantile::new(0, 1).unwrap();
        assert_eq!(
            adaptive_profile::<2, 2, 2, 4, 4, 4, _, ExpandOnly, i16>(
                BOUNDS,
                edge_quantile,
                TRANSIENT,
            ),
            Err(Error::InvalidConfiguration)
        );

        // Transactional rollback across all 8 slots at HigherMoments capacity limit.
        let mut full: AdaptiveProfile<1, 1, 2, 2, 1, 3, PositiveDeviation, ExpandOnly, i16> =
            adaptive_profile(
                HistogramBounds::new(i16::MIN, i16::MAX).unwrap(),
                QUANTILE,
                TRANSIENT,
            )
            .unwrap();
        for idx in 0..MAX_PROVEN_HIGHER_MOMENT_SAMPLES {
            full.update(if idx % 2 == 0 { -7 } else { 11 }).unwrap();
        }
        let before = full;
        assert_eq!(full.update(3), Err(Error::CapacityExceeded));
        assert_eq!(full, before);
    }

    #[test]
    fn servo_adaptive_and_interval_shape_presets_and_descriptors_work() {
        use super::{
            servo_adaptive_descriptor, servo_adaptive_descriptor_with_transient,
            servo_adaptive_profile, servo_interval_shape_profile,
        };
        use crate::online::Directional;

        let bounds = HistogramBounds::new(-20_i16, 20).unwrap();
        let quantile = Quantile::new(1, 2).unwrap();
        let transient = TransientConfig::<PositiveDeviation>::new(3, 512).unwrap();

        let mut profile = servo_adaptive_profile::<
            2,
            2,
            4,
            2,
            4,
            4,
            PositiveDeviation,
            Checked,
            ExpandOnly,
            i16,
        >(bounds, quantile, transient)
        .unwrap();
        for sample in [-6_i16, -2, 3, 7, 11] {
            profile.update(sample).unwrap();
        }
        assert!(profile.snapshot().higher_moments.is_some());

        let boundary_transient =
            TransientConfig::<PositiveDeviation>::new(MAX_PROVEN_HIGHER_MOMENT_SAMPLES, 512)
                .unwrap();
        assert!(
            servo_adaptive_profile::<2, 2, 4, 2, 4, 4, _, Checked, ExpandOnly, i16>(
                bounds,
                quantile,
                boundary_transient,
            )
            .is_ok()
        );
        let unreachable_transient =
            TransientConfig::<PositiveDeviation>::new(MAX_PROVEN_HIGHER_MOMENT_SAMPLES + 1, 512)
                .unwrap();
        assert_eq!(
            servo_adaptive_profile::<2, 2, 4, 2, 4, 4, _, Checked, ExpandOnly, i16>(
                bounds,
                quantile,
                unreachable_transient,
            ),
            Err(Error::InvalidConfiguration)
        );
        let bad_transient =
            TransientConfig::<Directional<Either>>::directional(2, 512, 300).unwrap();
        let bounds_i8 = HistogramBounds::new(-10_i8, 10).unwrap();
        assert_eq!(
            servo_adaptive_profile::<2, 2, 4, 2, 4, 4, _, Checked, ExpandOnly, i8>(
                bounds_i8,
                quantile,
                bad_transient,
            ),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            servo_adaptive_profile::<2, 2, 4, 2, 0, 4, PositiveDeviation, Checked, ExpandOnly, i16>(
                bounds, quantile, transient
            ),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            servo_adaptive_profile::<2, 2, 4, 2, 4, 4, PositiveDeviation, Checked, ExpandOnly, i16>(
                bounds,
                Quantile::new(0, 1).unwrap(),
                transient
            ),
            Err(Error::InvalidConfiguration)
        );

        let desc = servo_adaptive_descriptor::<2, 2, 4, 2, 4, 4, ExpandOnly, i16>(bounds, quantile)
            .unwrap();
        assert!(desc.transient.is_none());
        assert_eq!(desc.alpha_shift, 2);
        assert_eq!(desc.histogram_lower, -20);
        assert_eq!(desc.histogram_upper, 20);
        assert_eq!(
            desc.retune_policy,
            crate::metadata::RetunePolicyDescriptor::ExpandOnly
        );
        assert_eq!(desc.quantile_numerator, 1);
        assert_eq!(desc.quantile_denominator.get(), 2);
        assert_eq!(
            servo_adaptive_descriptor::<2, 0, 4, 2, 4, 4, ExpandOnly, i16>(bounds, quantile),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            servo_adaptive_descriptor::<2, 2, 4, 2, 4, 4, HysteresisMargin<50, 10>, i16>(
                bounds, quantile
            ),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            servo_adaptive_descriptor::<2, 2, 4, 2, 4, 4, ExpandOnly, i16>(
                bounds,
                Quantile::new(0, 1).unwrap()
            ),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            servo_adaptive_descriptor::<2, 2, 4, 2, 4, 4, ExpandOnly, i16>(
                bounds,
                Quantile::new(1, 1).unwrap()
            ),
            Err(Error::InvalidConfiguration)
        );

        let dir_cfg = TransientConfig::<Directional<Either>>::directional(4, 512, 3).unwrap();
        let with_tr = servo_adaptive_descriptor_with_transient::<
            2,
            2,
            4,
            2,
            4,
            4,
            _,
            Checked,
            HysteresisMargin<10, 20>,
            i16,
        >(bounds, quantile, dir_cfg)
        .unwrap();
        assert_eq!(
            with_tr.retune_policy,
            crate::metadata::RetunePolicyDescriptor::HysteresisMargin {
                trigger_percent: 10,
                margin_percent: 20,
            }
        );
        assert_eq!(
            with_tr.transient.unwrap().profile.id,
            "org.krabilorean/online/ew-residual-surprise/directional-i16-u32-q/v1"
        );
        assert_eq!(with_tr.fields[4], with_tr.transient.unwrap().profile);
        assert!(
            servo_adaptive_descriptor_with_transient::<2, 2, 4, 2, 4, 4, _, Checked, ExpandOnly, i16>(
                bounds,
                quantile,
                boundary_transient,
            )
            .is_ok()
        );
        assert_eq!(
            servo_adaptive_descriptor_with_transient::<2, 2, 4, 2, 4, 4, _, Checked, ExpandOnly, i16>(
                bounds,
                quantile,
                unreachable_transient
            ),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            servo_adaptive_descriptor_with_transient::<2, 0, 4, 2, 4, 4, _, Checked, ExpandOnly, i16>(
                bounds, quantile, dir_cfg
            ),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            servo_adaptive_descriptor_with_transient::<2, 2, 4, 2, 4, 4, _, Checked, ExpandOnly, i8>(
                bounds_i8,
                quantile,
                bad_transient,
            ),
            Err(Error::InvalidConfiguration)
        );

        let mut a = servo_interval_shape_profile::<2, 4, Checked, i16>();
        let mut b = servo_interval_shape_profile::<2, 4, Checked, i16>();
        for sample in [-4_i16, 1, 5] {
            a.update(sample).unwrap();
        }
        for sample in [2_i16, -3, 6] {
            b.update(sample).unwrap();
        }
        a.merge(&b).unwrap();
        assert_eq!(a.snapshot().higher_moments.unwrap().samples.get(), 6);
    }
}
