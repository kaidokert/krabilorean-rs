//! Builds and updates every word-generic family at every sample word it supports, so a family
//! that loses a word fails to compile.
//!
//! The later modules cover builders, arithmetic personalities, windowed families, feature banks
//! with their caches, and fixed-point conversions, each checked against a closed form.

use const_fixed::types::extra::{U4, U8, U12, U15, U16, U24};
use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};
use krabilorean::arithmetic::NearestTiesAway;
#[cfg(feature = "capture")]
use krabilorean::capture::{CaptureTrigger, CaptureTriggerConfig};
use krabilorean::distribution::Quantile;
use krabilorean::distribution::{BucketView, ExactDistributionQueries};
use krabilorean::float::Finite;
use krabilorean::histogram::HistogramBounds;
use krabilorean::online::{
    AdaptiveProcessor, Directional, Disabled, Either, TransientConfig, TransientIndicator,
};
use krabilorean::online::{
    CentroidHistogram, EwMean, EwVariance, ExactCategoricalTable, ExpandOnly, Extrema,
    HeavyHitters, HigherMomentWord, HigherMoments, LagCorrelations, LinearHistogram, Maximum,
    Minimum, OrdinalDrift, P2Quantile, P2Word, PowerOfTwoHistogram, RetunableHistogram,
    RunningMoments, SuccessiveDifference, ThresholdCrossings, ThresholdRuns,
};
use krabilorean::policy::Checked;
use krabilorean::profiles::{
    ActivityMergeProfile, CoreMergeProfile, ExactCategoricalProfile, FullMergeProfile,
    HeavyHittersProfile, IntervalShapeProfile, PowerOfTwoDistributionProfile, ServoAdaptiveProfile,
    ServoIntervalShapeProfile,
};
use krabilorean::profiles::{
    FullMergeProfileConfig, activity_merge_profile, core_merge_profile, exact_categorical_profile,
    heavy_hitters_profile, interval_shape_empty, interval_shape_profile,
    power_of_two_distribution_profile, servo_adaptive_profile, servo_interval_shape_profile,
};
use krabilorean::rolling::{
    DeferredRolling, DeferredWorkspace, EagerRolling, categorical_rolling_profile,
    linear_rolling_profile, power_of_two_rolling_profile, scalar_rolling_profile,
};
use krabilorean::sample::{
    HistogramWord, MomentWord, SampleValue, SampleWord, SignedWord, WindowWord,
};
use krabilorean::windowed::shape::{ShapeBuilder, ShapeWord};
use krabilorean::windowed::{BasicProfile, CompactProfile, CompactWorkspace, Workspace};

fn word<S: SampleWord>(raw: i64) -> S {
    S::try_from_i64(raw).expect("raw value in every word")
}

/// The families every sample word supports.
fn every_word<
    S: SampleWord + HistogramWord + MomentWord + WindowWord + ShapeWord + P2Word + HigherMomentWord,
>() {
    let samples = [word::<S>(1), word::<S>(5), word::<S>(3), word::<S>(9)];
    let mut minimum = Minimum::<Checked, u32, S>::new();
    let mut maximum = Maximum::<Checked, u32, S>::new();
    let mut extrema = Extrema::<Checked, u32, S>::new();
    let mut ew_mean = EwMean::<2, 4, NearestTiesAway, Checked, u32, S>::new();
    let mut ew_variance = EwVariance::<2, 4, NearestTiesAway, Checked, u32, S>::new();
    let mut crossings = ThresholdCrossings::<Checked, u32, S>::new(word(4));
    let mut runs = ThresholdRuns::<Checked, u32, S>::new(word(4));
    let mut successive = SuccessiveDifference::<Checked, u32, S>::new();
    let mut moments = RunningMoments::<Checked, u32, S>::new();
    let bounds = HistogramBounds::<S>::new(word(0), word(15)).expect("bounds");
    let mut linear = LinearHistogram::<4, Checked, u32, S>::new(bounds);
    let mut power = PowerOfTwoHistogram::<4, Checked, u32, S>::new();
    let mut retunable = RetunableHistogram::<4, Checked, ExpandOnly, u32, S>::new(bounds);
    let mut centroids = CentroidHistogram::<3, Checked, u32, S>::new();
    let either = TransientConfig::<Directional<Either>>::directional(2, 256, 0).expect("valid");
    let mut transient =
        TransientIndicator::<2, 4, _, NearestTiesAway, Checked, u32, S>::new(either)
            .expect("valid");
    let mut adaptive = AdaptiveProcessor::<S, _, _, _, _, _, _, _, _>::new(
        Disabled,
        Disabled,
        Disabled,
        Disabled,
        TransientIndicator::<2, 4, _, NearestTiesAway, Checked, u32, S>::new(either)
            .expect("valid"),
        Disabled,
        Disabled,
        Disabled,
    );
    let mut higher = HigherMoments::<Checked, u32, S>::new();
    let mut higher_tail = HigherMoments::<Checked, u32, S>::new();
    let mut adaptive_higher = AdaptiveProcessor::<S, _, _, _, _, _, _, _, _>::new(
        Disabled,
        HigherMoments::<Checked, u32, S>::new(),
        Disabled,
        Disabled,
        Disabled,
        Disabled,
        Disabled,
        Disabled,
    );
    #[cfg(feature = "capture")]
    let mut trigger = CaptureTrigger::<2, 2, 4, _, NearestTiesAway, Checked, u32, S>::new(
        CaptureTriggerConfig::new(u128::MAX, u32::MAX, either),
    )
    .expect("valid");
    for sample in samples {
        transient.update(sample).expect("transient");
        adaptive.update(sample).expect("adaptive transient slot");
        higher.update(sample).expect("higher moments");
        adaptive_higher
            .update(sample)
            .expect("adaptive higher-moments slot");
        #[cfg(feature = "capture")]
        trigger.update(sample).expect("trigger");
        minimum.update(sample).expect("minimum");
        maximum.update(sample).expect("maximum");
        extrema.update(sample).expect("extrema");
        ew_mean.update(sample).expect("ew mean");
        ew_variance.update(sample).expect("ew variance");
        crossings.update(sample).expect("crossings");
        runs.update(sample).expect("runs");
        successive.update(sample).expect("successive");
        moments.update(sample).expect("moments");
        linear.update(sample).expect("linear");
        power.update(sample).expect("power of two");
        retunable.update(sample).expect("retunable");
        centroids.update(sample).expect("centroids");
    }
    assert_eq!(
        retunable
            .complete_epoch()
            .expect("non-empty")
            .completed
            .samples
            .get(),
        4
    );
    assert_eq!(centroids.snapshot().samples, 4);
    // 1, 5, 3, 9: after the seed, the residuals are all departures from a zero deviation.
    let transient_snap = transient.snapshot().expect("samples");
    assert_eq!(transient_snap.samples.get(), 4);
    assert!(transient_snap.active);
    assert_eq!(adaptive.snapshot().transient, Some(transient_snap));
    // 1, 5, 3, 9: the sums are those of the raw values at every word, and the coefficients exist.
    let shape = higher.snapshot().expect("non-empty");
    assert_eq!((shape.samples.get(), shape.sum), (4, 18));
    assert_eq!(
        Into::<krabilorean::arithmetic::I256>::into(shape.sum_of_cubes),
        krabilorean::arithmetic::I256::from_i128(882)
    );
    assert!(shape.skewness_q16.is_some() && shape.excess_kurtosis_q16.is_some());
    assert_eq!(adaptive_higher.snapshot().higher_moments, Some(shape));
    // The same four in two halves, merged, are the same summary.
    let mut higher_head = HigherMoments::<Checked, u32, S>::new();
    for (index, sample) in samples.into_iter().enumerate() {
        if index < 2 {
            higher_head.update(sample).expect("head");
        } else {
            higher_tail.update(sample).expect("tail");
        }
    }
    higher_head.merge(&higher_tail).expect("merge");
    assert_eq!(higher_head, higher);
    #[cfg(feature = "capture")]
    {
        let decision = trigger.snapshot().latest.expect("decided");
        assert!(decision.reasons.transient);
        assert_eq!(trigger.snapshot().samples, 4);
    }
    assert_eq!(extrema.snapshot().expect("samples").maximum, word(9));
    assert_eq!(moments.snapshot().expect("samples").samples.get(), 4);
    let mut median = P2Quantile::<u32, S>::new(Quantile::new(1, 2).expect("valid")).expect("valid");
    for sample in samples {
        median.update(sample).expect("p2");
    }
    // Samples 1, 5, 3, 9: rank floor(3 / 2) = 1 of the sorted four is 3.
    assert_eq!(median.snapshot().expect("samples").estimate_q16, 3 << 16);
    assert_eq!(linear.snapshot().counts.iter().sum::<u32>(), 4);

    let basic = BasicProfile::<4, 4, 2, u8, S>::new(bounds);
    let mut workspace = Workspace::<4, 4, 2, u8, S>::new();
    let window = basic.evaluate(&samples, &mut workspace).expect("window");
    assert_eq!(window.summary.maximum, word(9));
    let compact = CompactProfile::<4, 1, u8, S>::new([1]).expect("valid");
    let mut workspace = CompactWorkspace::<4, 1, S>::new();
    let window = compact.evaluate(&samples, &mut workspace).expect("window");
    assert_eq!(window.summary.sum.into(), 18_i128);
    let shape = ShapeBuilder::<4, S>::new()
        .run_lengths()
        .difference_threshold(3)
        .expect("valid")
        .time_reversal_asymmetry()
        .data_range_modes()
        .build();
    let window = shape.evaluate(&samples[..]).expect("window");
    // Differences 4, -2 and 6: two exceed 3.
    assert_eq!(window.difference_threshold.exceeding, 2);
    assert_eq!(window.data_range_modes.five.upper, word(9));
    every_value(samples, word(4));
    presets(samples, bounds);
    rolling(samples, bounds);
}

/// Rolling windows: both engines with every distribution, and the bucket queries on their
/// snapshots, in the word's own units.
fn rolling<S: WindowWord>(samples: [S; 4], bounds: HistogramBounds<S>) {
    let scalar = scalar_rolling_profile(word::<S>(4), [0, 1]).expect("valid");
    let linear = linear_rolling_profile::<4, 2, u32, S>(word(4), bounds, [0, 1]).expect("valid");
    let power = power_of_two_rolling_profile::<4, 2, u32, S>(word(4), [0, 1]).expect("valid");
    let categorical = categorical_rolling_profile::<4, 2, u32, S>(word(4), [0, 1]).expect("valid");
    let mut ring = [S::ZERO; 4];
    let mut deferred =
        DeferredRolling::<_, _, _, _, Checked, u64, _>::new(&mut ring, [2, 4], scalar)
            .expect("valid");
    let mut workspace = DeferredWorkspace::new(&scalar);
    let mut linear_ring = [S::ZERO; 4];
    let mut eager_linear =
        EagerRolling::<_, _, _, _, Checked, u64, _>::new(&mut linear_ring, [2, 4], linear)
            .expect("valid");
    let mut power_ring = [S::ZERO; 4];
    let mut eager_power =
        EagerRolling::<_, _, _, _, Checked, u64, _>::new(&mut power_ring, [4], power)
            .expect("valid");
    let mut categorical_ring = [S::ZERO; 4];
    let mut eager_categorical =
        EagerRolling::<_, _, _, _, Checked, u64, _>::new(&mut categorical_ring, [4], categorical)
            .expect("valid");
    for sample in samples {
        deferred.update(sample).expect("deferred");
        eager_linear.update(sample).expect("eager linear");
        eager_power.update(sample).expect("eager power of two");
        eager_categorical.update(sample).expect("eager categorical");
    }
    let result = deferred.evaluate(1, &mut workspace).expect("evaluates");
    let scalars = result.scalars.expect("non-empty");
    // 1, 5, 3, 9: the sum is that of the raw values at every word.
    assert_eq!(scalars.sum.into(), 18_i128);
    assert_eq!(scalars.crossings.crossings, 3);
    let snapshot = eager_linear.snapshot();
    let linear = snapshot.horizon(1).expect("cached").distribution;
    assert_eq!(linear.counts.iter().sum::<u32>(), 4);
    // 9 falls in the bin [8, 11], so a threshold at the bin edge guarantees it.
    assert_eq!(
        linear
            .tail_bounds(word(8))
            .expect("bounds")
            .at_or_above
            .minimum,
        1
    );
    let snapshot = eager_power.snapshot();
    let power = snapshot.horizon(0).expect("cached").distribution;
    assert_eq!(power.occupancy().expect("valid").slots, 4);
    assert_eq!(power.samples(), 4);
    let snapshot = eager_categorical.snapshot();
    let categorical = snapshot.horizon(0).expect("cached").distribution;
    assert_eq!(categorical.occupied, 4);
    assert_eq!(
        categorical.bucket(3).expect("occupied").values.lower(),
        word(9)
    );
}

/// The online preset profiles: every integer and fixed-point word builds, updates, snapshots and
/// merges each one.
fn presets<S: MomentWord + HistogramWord>(samples: [S; 4], bounds: HistogramBounds<S>) {
    let threshold = word::<S>(4);
    let mut core: CoreMergeProfile<Checked, S> = core_merge_profile();
    let mut activity: ActivityMergeProfile<Checked, S> = activity_merge_profile(threshold);
    let mut full: FullMergeProfile<4, Checked, S> =
        FullMergeProfileConfig::new(bounds, threshold).build();
    let mut power: PowerOfTwoDistributionProfile<4, Checked, S> =
        power_of_two_distribution_profile();
    let mut categorical: ExactCategoricalProfile<4, Checked, S> = exact_categorical_profile();
    let mut heavy: HeavyHittersProfile<2, Checked, S> = heavy_hitters_profile();
    let (mut core_tail, mut full_tail) = (core, full);
    for (index, sample) in samples.into_iter().enumerate() {
        core.update(sample).expect("core");
        activity.update(sample).expect("activity");
        full.update(sample).expect("full");
        power.update(sample).expect("power of two");
        categorical.update(sample).expect("categorical");
        heavy.update(sample).expect("heavy hitters");
        if index >= 2 {
            core_tail.update(sample).expect("core tail");
            full_tail.update(sample).expect("full tail");
        }
    }
    assert_eq!(core.snapshot().moments.expect("samples").samples.get(), 4);
    assert_eq!(activity.snapshot().crossings.expect("samples").rising, 2);
    assert_eq!(full.snapshot().histogram.counts.iter().sum::<u32>(), 4);
    assert_eq!(power.snapshot().histogram.counts.iter().sum::<u32>(), 4);
    assert_eq!(categorical.snapshot().histogram.occupied, 4);
    assert_eq!(heavy.snapshot().histogram.samples, 4);
    // The first two samples merged with the last two are the whole.
    let (mut core_head, mut full_head) = (
        core_merge_profile::<Checked, S>(),
        FullMergeProfileConfig::new(bounds, threshold).build::<4, Checked>(),
    );
    for sample in &samples[..2] {
        core_head.update(*sample).expect("core head");
        full_head.update(*sample).expect("full head");
    }
    core_head.merge(&core_tail).expect("core merge");
    full_head.merge(&full_tail).expect("full merge");
    assert_eq!(core_head, core);
    assert_eq!(full_head, full);
}

/// The families only signed words support.
fn signed_only<S: SignedWord + HigherMomentWord + HistogramWord + P2Word>() {
    let mut lags = LagCorrelations::<2, Checked, u32, S>::new();
    for raw in [1, -5, 3, 9] {
        lags.update(word::<S>(raw)).expect("lags");
    }
    assert_eq!(lags.snapshot()[0].pairs, 3);
    // The servo presets need lag correlations, so they compose at the signed words.
    let samples = [1, -5, 3, 9].map(word::<S>);
    let bounds = HistogramBounds::<S>::new(word(-8), word(8)).expect("bounds");
    let transient = TransientConfig::<Directional<Either>>::directional(2, 256, 0).expect("valid");
    let mut servo: ServoAdaptiveProfile<
        2,
        2,
        4,
        2,
        4,
        3,
        Directional<Either>,
        Checked,
        ExpandOnly,
        S,
    > = servo_adaptive_profile(bounds, Quantile::new(1, 2).expect("valid"), transient)
        .expect("valid");
    let mut shape: ServoIntervalShapeProfile<2, 3, Checked, S> = servo_interval_shape_profile();
    let mut interval_shape: IntervalShapeProfile<2, 3, S> = interval_shape_profile();
    assert_eq!(
        interval_shape_empty::<2, 3, S>().into_profile(),
        interval_shape
    );
    let mut shape_tail = shape;
    for (index, sample) in samples.into_iter().enumerate() {
        servo.update(sample).expect("servo");
        shape.update(sample).expect("shape");
        interval_shape.update(sample).expect("interval shape");
        if index >= 2 {
            shape_tail.update(sample).expect("shape tail");
        }
    }
    assert_eq!(interval_shape, shape);
    let snapshot = servo.snapshot();
    assert_eq!(snapshot.higher_moments.expect("non-empty").samples.get(), 4);
    assert_eq!(snapshot.lag_correlations[0].pairs, 3);
    let mut shape_head: ServoIntervalShapeProfile<2, 3, Checked, S> =
        servo_interval_shape_profile();
    for sample in &samples[..2] {
        shape_head.update(*sample).expect("shape head");
    }
    shape_head.merge(&shape_tail).expect("shape merge");
    assert_eq!(
        shape_head.snapshot().higher_moments,
        shape.snapshot().higher_moments
    );
}

#[test]
fn integer_words() {
    every_word::<i8>();
    every_word::<i16>();
    every_word::<i32>();
    every_word::<u8>();
    every_word::<u16>();
    every_word::<u32>();
    signed_only::<i8>();
    signed_only::<i16>();
    signed_only::<i32>();
}

#[test]
fn fixed_point_words() {
    every_word::<FixedI8<U4>>();
    every_word::<FixedI16<U8>>();
    every_word::<FixedI16<U15>>();
    every_word::<FixedI32<U16>>();
    every_word::<FixedI32<U24>>();
    every_word::<FixedU8<U4>>();
    every_word::<FixedU16<U12>>();
    every_word::<FixedU32<U24>>();
    signed_only::<FixedI8<U4>>();
    signed_only::<FixedI16<U8>>();
    signed_only::<FixedI32<U16>>();
}

/// The families every `SampleValue` supports: they only compare. Every word runs them too.
fn every_value<S: SampleValue>(samples: [S; 4], threshold: S) {
    let mut minimum = Minimum::<Checked, u32, S>::new();
    let mut maximum = Maximum::<Checked, u32, S>::new();
    let mut extrema = Extrema::<Checked, u32, S>::new();
    let mut crossings = ThresholdCrossings::<Checked, u32, S>::new(threshold);
    let mut runs = ThresholdRuns::<Checked, u32, S>::new(threshold);
    let mut categorical = ExactCategoricalTable::<4, Checked, u32, S>::new();
    let mut heavy = HeavyHitters::<2, Checked, u32, S>::new();
    let mut ordinal = OrdinalDrift::<2, 4, Checked, u32, S>::new();
    for sample in samples {
        minimum.update(sample).expect("minimum");
        maximum.update(sample).expect("maximum");
        extrema.update(sample).expect("extrema");
        crossings.update(sample).expect("crossings");
        runs.update(sample).expect("runs");
        categorical.update(sample).expect("categorical");
        heavy.update(sample).expect("heavy hitters");
        ordinal.update(sample).expect("ordinal drift");
    }
    assert_eq!(crossings.snapshot().expect("samples").rising, 2);
    assert_eq!(categorical.snapshot().occupied, 4);
    assert_eq!(heavy.snapshot().samples, 4);
    assert_eq!(ordinal.snapshot().long.rising, 2);
}

#[test]
fn finite_floats() {
    let f32s = [1.0_f32, 5.0, 3.0, 9.0].map(|x| Finite::new(x).expect("finite"));
    every_value(f32s, Finite::new(4.0_f32).expect("finite"));
    let f64s = [1.0_f64, 5.0, 3.0, 9.0].map(|x| Finite::new(x).expect("finite"));
    every_value(f64s, Finite::new(4.0_f64).expect("finite"));
}

/// The composed online processors, built through their type-state builders at every sample word,
/// report exactly what each selected family reports on its own.
mod builders {
    use super::word;

    use krabilorean::arithmetic::NearestTiesAway;
    use krabilorean::distribution::Quantile;
    use krabilorean::feature_bank::adaptive::AdaptiveFeatureBank;
    use krabilorean::float::Finite;
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::online::{
        AdaptiveBuilder, AdaptiveProcessor, CentroidHistogram, Directional, Either, EwMean,
        EwVariance, ExpandOnly, Extrema, HigherMomentWord, HigherMoments, LagCorrelations,
        LinearHistogram, OnlineBuilder, OrdinalDrift, P2Quantile, P2Word, RetunableHistogram,
        RunningMoments, SuccessiveDifference, ThresholdCrossings, ThresholdRuns, TransientConfig,
        TransientIndicator,
    };
    use krabilorean::online::{ExactCategoricalTable, HeavyHitters};
    use krabilorean::policy::Checked;
    use krabilorean::sample::{HistogramWord, MomentWord, SampleValue, SignedWord};

    const RAW: [i64; 6] = [1, 5, 3, 9, 4, 2];

    fn online<S: MomentWord + HistogramWord>() {
        let samples = RAW.map(word::<S>);
        let threshold = word::<S>(4);
        let bounds = HistogramBounds::<S>::new(word(0), word(15)).expect("bounds");
        let mut processor = OnlineBuilder::<S>::new()
            .extrema::<Checked, u32>()
            .ew_mean::<2, Checked, u32>()
            .moments::<Checked, u32>()
            .successive_difference::<Checked, u32>()
            .linear_histogram::<4, Checked, u32>(bounds)
            .threshold_crossings::<Checked, u32>(threshold)
            .threshold_runs::<Checked, u32>(threshold)
            .build();
        let mut variance_processor = OnlineBuilder::<S>::new()
            .ew_variance::<2, Checked, u32>()
            .build();
        let mut extrema = Extrema::<Checked, u32, S>::new();
        let mut ew_mean = EwMean::<2, 16, NearestTiesAway, Checked, u32, S>::new();
        let mut ew_variance = EwVariance::<2, 16, NearestTiesAway, Checked, u32, S>::new();
        let mut moments = RunningMoments::<Checked, u32, S>::new();
        let mut successive = SuccessiveDifference::<Checked, u32, S>::new();
        let mut linear = LinearHistogram::<4, Checked, u32, S>::new(bounds);
        let mut crossings = ThresholdCrossings::<Checked, u32, S>::new(threshold);
        let mut runs = ThresholdRuns::<Checked, u32, S>::new(threshold);
        for sample in samples {
            processor.update(sample).expect("processor");
            variance_processor
                .update(sample)
                .expect("variance processor");
            extrema.update(sample).expect("extrema");
            ew_mean.update(sample).expect("ew mean");
            ew_variance.update(sample).expect("ew variance");
            moments.update(sample).expect("moments");
            successive.update(sample).expect("successive");
            linear.update(sample).expect("linear");
            crossings.update(sample).expect("crossings");
            runs.update(sample).expect("runs");
        }
        let snapshot = processor.snapshot();
        assert_eq!(snapshot.extrema, extrema.snapshot());
        assert_eq!(snapshot.ew_mean, ew_mean.snapshot());
        assert_eq!(snapshot.moments, moments.snapshot());
        assert_eq!(snapshot.difference, successive.snapshot());
        assert_eq!(snapshot.histogram, linear.snapshot());
        assert_eq!(snapshot.crossings, crossings.snapshot());
        assert_eq!(snapshot.runs, runs.snapshot());
        assert_eq!(
            variance_processor.snapshot().ew_mean,
            ew_variance.snapshot()
        );
        // 1, 5, 3, 9, 4, 2: the closed-form extrema and sum.
        let extrema = snapshot.extrema.expect("samples");
        assert_eq!((extrema.minimum, extrema.maximum), (word(1), word(9)));
        assert_eq!(snapshot.moments.expect("samples").samples.get(), 6);
    }

    /// The slots every sample word supports, through the builder and through the constructor.
    fn adaptive<S: HistogramWord + HigherMomentWord + P2Word>() {
        let samples = RAW.map(word::<S>);
        let bounds = HistogramBounds::<S>::new(word(0), word(15)).expect("bounds");
        let either = TransientConfig::<Directional<Either>>::directional(2, 256, 0).expect("valid");
        let median = Quantile::new(1, 2).expect("median");
        let variance = EwVariance::<2, 16, NearestTiesAway, Checked, u32, S>::new();
        let higher = HigherMoments::<Checked, u32, S>::new();
        let ordinal = OrdinalDrift::<2, 4, Checked, u32, S>::new();
        let transient =
            TransientIndicator::<2, 16, _, NearestTiesAway, Checked, u32, S>::new(either)
                .expect("valid");
        let histogram = RetunableHistogram::<4, Checked, ExpandOnly, u32, S>::new(bounds);
        let quantile = P2Quantile::<u32, S>::new(median).expect("valid");
        let centroids = CentroidHistogram::<3, Checked, u32, S>::new();
        let mut built = AdaptiveBuilder::<S>::new()
            .variance(variance)
            .higher_moments(higher)
            .ordinal_drift(ordinal)
            .transient(transient)
            .histogram(histogram)
            .quantile(quantile)
            .centroids(centroids)
            .build();
        let mut assembled = AdaptiveProcessor::<S, _, _, _, _, _, _, _, _>::new(
            variance,
            higher,
            krabilorean::online::Disabled,
            ordinal,
            transient,
            histogram,
            quantile,
            centroids,
        );
        let (mut variance, mut quantile, mut higher) = (variance, quantile, higher);
        for sample in samples {
            built.update(sample).expect("builder");
            assembled.update(sample).expect("constructor");
            variance.update(sample).expect("variance");
            quantile.update(sample).expect("quantile");
            higher.update(sample).expect("higher moments");
        }
        assert_eq!(built, assembled);
        let snapshot = built.snapshot();
        assert_eq!(snapshot.variance, variance.snapshot());
        assert_eq!(snapshot.quantile, quantile.snapshot());
        assert_eq!(snapshot.higher_moments, higher.snapshot());
        assert_eq!(snapshot.higher_moments.expect("samples").sum, 24);
    }

    /// Lag correlations need a signed word; the builder places them in their own slot.
    fn adaptive_lags<S: SignedWord + HigherMomentWord>() {
        let mut built = AdaptiveBuilder::<S>::new()
            .lag_correlations(LagCorrelations::<2, Checked, u32, S>::new())
            .build();
        let mut lags = LagCorrelations::<2, Checked, u32, S>::new();
        for sample in RAW.map(word::<S>) {
            built.update(sample).expect("builder");
            lags.update(sample).expect("lags");
        }
        assert_eq!(built.snapshot().lag_correlations, lags.snapshot());
        // Six samples give five lag-one pairs and four lag-two pairs.
        assert_eq!((lags.snapshot()[0].pairs, lags.snapshot()[1].pairs), (5, 4));
    }

    macro_rules! every_word {
        ($($word:ty),*) => {$(
            online::<$word>();
            adaptive::<$word>();
        )*};
    }

    /// The comparison-only slots, which also take the `Finite` floats, through both builders and
    /// an `AdaptiveFeatureBank`.
    fn comparison_slots<S: SampleValue>(samples: [S; 6], threshold: S) {
        let mut categorical_processor = OnlineBuilder::<S>::new()
            .extrema::<Checked, u32>()
            .exact_categorical::<8, Checked, u32>()
            .threshold_crossings::<Checked, u32>(threshold)
            .threshold_runs::<Checked, u32>(threshold)
            .build();
        let mut heavy_processor = OnlineBuilder::<S>::new()
            .heavy_hitters::<2, Checked, u32>()
            .build();
        let ordinal = OrdinalDrift::<2, 4, Checked, u32, S>::new();
        let profile = AdaptiveBuilder::<S>::new().ordinal_drift(ordinal).build();
        let mut adaptive = profile;
        let mut bank = AdaptiveFeatureBank::<_, 1, S>::new([profile], [3]);
        let mut extrema = Extrema::<Checked, u32, S>::new();
        let mut categorical = ExactCategoricalTable::<8, Checked, u32, S>::new();
        let mut heavy = HeavyHitters::<2, Checked, u32, S>::new();
        let mut crossings = ThresholdCrossings::<Checked, u32, S>::new(threshold);
        let mut runs = ThresholdRuns::<Checked, u32, S>::new(threshold);
        let mut drift = ordinal;
        for sample in samples {
            categorical_processor.update(sample).expect("processor");
            heavy_processor.update(sample).expect("heavy processor");
            adaptive.update(sample).expect("adaptive");
            bank.update(0, sample).expect("bank");
            extrema.update(sample).expect("extrema");
            categorical.update(sample).expect("categorical");
            heavy.update(sample).expect("heavy hitters");
            crossings.update(sample).expect("crossings");
            runs.update(sample).expect("runs");
            drift.update(sample).expect("ordinal drift");
        }
        let snapshot = categorical_processor.snapshot();
        assert_eq!(snapshot.extrema, extrema.snapshot());
        assert_eq!(snapshot.histogram, categorical.snapshot());
        assert_eq!(snapshot.crossings, crossings.snapshot());
        assert_eq!(snapshot.runs, runs.snapshot());
        assert_eq!(heavy_processor.snapshot().histogram, heavy.snapshot());
        assert_eq!(adaptive.snapshot().ordinal_drift, drift.snapshot());
        let frame = bank.frame(0).expect("channel");
        assert_eq!(frame.channel_id, 3);
        assert_eq!(frame.features.ordinal_drift, drift.snapshot());
        // 1, 5, 3, 9, 4, 2 against 4: six distinct values, two upward crossings.
        assert_eq!(categorical.snapshot().occupied, 6);
        assert_eq!(crossings.snapshot().expect("samples").rising, 2);
    }

    #[test]
    fn comparison_slots_at_the_finite_floats() {
        let f32s = RAW.map(|raw| Finite::new(raw as f32).expect("finite"));
        comparison_slots(f32s, Finite::new(4.0_f32).expect("finite"));
        let f64s = RAW.map(|raw| Finite::new(raw as f64).expect("finite"));
        comparison_slots(f64s, Finite::new(4.0_f64).expect("finite"));
        comparison_slots(RAW.map(word::<i16>), word::<i16>(4));
    }

    #[test]
    fn online_and_adaptive_builders_at_every_word() {
        use const_fixed::types::extra::{U4, U8, U12, U15, U16, U24};
        use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};
        every_word!(
            i8,
            i16,
            i32,
            u8,
            u16,
            u32,
            FixedI8<U4>,
            FixedI16<U8>,
            FixedI16<U15>,
            FixedI32<U16>,
            FixedI32<U24>,
            FixedU8<U4>,
            FixedU16<U12>,
            FixedU32<U24>
        );
        adaptive_lags::<i8>();
        adaptive_lags::<i16>();
        adaptive_lags::<i32>();
        adaptive_lags::<FixedI8<U4>>();
        adaptive_lags::<FixedI16<U8>>();
        adaptive_lags::<FixedI32<U16>>();
    }
}

/// The arithmetic personalities at every integer word they admit, against the closed-form centered
/// energy of one window.
mod personalities {
    use super::word;

    use krabilorean::personality::{
        BlockScaled32, BoundedExact64, DoubleWord32, LimbExact32, NearestTiesAway, PersonalityWord,
        WideExact,
    };

    fn at_word<S: PersonalityWord>() {
        let samples = [1, 5, 3, 9].map(word::<S>);
        // N = 4 and sum = 18, so the centered values 4x - 18 are -14, 2, -6 and 18, whose squares
        // sum to 560; the population variance is 560 / 4^3.
        let bounded = BoundedExact64::<4>::variance(&samples[..], 9).expect("in the envelope");
        assert_eq!(bounded.centered_energy, 560);
        assert_eq!(
            (
                bounded.population_variance.numerator,
                bounded.population_variance.denominator.get()
            ),
            (560, 64)
        );
        let limb = LimbExact32::variance(&samples[..], 9).expect("in the envelope");
        assert_eq!(limb.centered_energy, DoubleWord32 { low: 560, high: 0 });
        assert_eq!(limb.population_variance_denominator.get(), 64);
        // Nine fits sixteen significand bits, so the block scale is one and the energy exact.
        let block =
            BlockScaled32::<16, NearestTiesAway>::variance(&samples[..], 9).expect("in budget");
        assert_eq!(
            (
                block.centered_energy.significand,
                block.centered_energy.binary_exponent
            ),
            (560, 0)
        );
        let limb_artifact = LimbExact32::centered_artifact(&samples[..], 9).expect("artifact");
        assert_eq!(
            (limb_artifact.sum(), limb_artifact.energy()),
            (18, limb.centered_energy)
        );
        let bounded_artifact =
            BoundedExact64::<4>::centered_artifact(&samples[..], 9).expect("artifact");
        assert_eq!(
            (bounded_artifact.sum(), bounded_artifact.energy()),
            (18, 560)
        );
    }

    #[test]
    fn every_personality_at_every_integer_word() {
        at_word::<i8>();
        at_word::<i16>();
        at_word::<i32>();
        at_word::<u8>();
        at_word::<u16>();
        at_word::<u32>();
        assert!(WideExact::descriptor().exact);
        assert!(LimbExact32::descriptor().exact);
        assert!(BoundedExact64::<4>::descriptor().exact);
        assert!(!BlockScaled32::<16, NearestTiesAway>::descriptor().exact);
        assert_eq!(LimbExact32::descriptor().widest_primitive_bits, 32);
    }
}

/// The windowed dynamics, fractal, diagnostic and spectral profiles at every word each admits.
mod windowed_families {
    use super::word;

    use core::num::NonZeroU8;

    use krabilorean::personality::PersonalityWord;
    use krabilorean::sample::{SampleWord, WindowWord};
    use krabilorean::windowed::diagnostic::{
        DiagnosticConfig, DiagnosticProfile, DiagnosticWord, DiagnosticWorkspace,
    };
    use krabilorean::windowed::dynamics::{
        DelayEmbeddingProfile, DelayEmbeddingWorkspace, GaussianMiProfile, GaussianMiWorkspace,
    };
    use krabilorean::windowed::fractal::{FractalBuilder, FractalWorkspace};
    use krabilorean::windowed::spectral::{
        DirectDft, DirectDftWorkspace, Radix2Fft, Radix2FftWorkspace, Rectangular, RemoveMean,
        SpectralConfig, SpectralProfile, SpectralWord,
    };

    const RAW: [i64; 8] = [1, 5, 3, 9, 2, 8, 4, 6];

    fn shifted<S: SampleWord>(samples: [S; 8]) -> [S; 8] {
        samples.map(|sample| word(sample.to_i64() + 1))
    }

    fn gaussian_mi_bits<S: PersonalityWord + WindowWord>(samples: &[S]) -> Vec<Option<u32>> {
        let profile = GaussianMiProfile::<16, 2, S>::new();
        let mut workspace = GaussianMiWorkspace::new();
        let snapshot = profile.evaluate(samples, &mut workspace).expect("window");
        snapshot
            .points
            .iter()
            .map(|point| point.value.ok().map(|value| value.to_bits()))
            .collect()
    }

    /// Exact-centered dynamics are translation invariant, so a window and the same window plus one
    /// give the same bits.
    fn dynamics<S: PersonalityWord + WindowWord>() {
        let samples = RAW.map(word::<S>);
        let moved = shifted(samples);
        let base_mi = gaussian_mi_bits(&samples);
        assert!(base_mi.iter().any(Option::is_some));
        assert_eq!(base_mi, gaussian_mi_bits(&moved));
        let embedding = DelayEmbeddingProfile::<16, S>::new(1).expect("delay");
        let mut workspace = DelayEmbeddingWorkspace::new();
        let mut moved_workspace = DelayEmbeddingWorkspace::new();
        assert_eq!(
            embedding.evaluate(&samples[..], &mut workspace),
            embedding.evaluate(&moved[..], &mut moved_workspace)
        );
    }

    /// Katz and Petrosian read only successive differences: 1, 5, 3, 9, 2, 8, 4, 6 has the
    /// differences 4, -2, 6, -7, 6, -4, 2, so a path of 31, a largest displacement of 8 from the
    /// first sample, and six sign changes.
    fn fractal<S: PersonalityWord>() {
        let profile = FractalBuilder::<16, 0, S>::new([])
            .expect("schedule")
            .katz()
            .petrosian()
            .build()
            .expect("profile");
        let mut workspace = FractalWorkspace::new();
        let result = profile
            .evaluate(&RAW.map(word::<S>)[..], &mut workspace)
            .expect("window");
        assert_eq!(result.katz.path_length, 31);
        assert_eq!(result.katz.maximum_displacement, 8);
        assert_eq!(result.petrosian.difference_sign_changes, 6);
    }

    /// Differences 4, -2, 6, -7, 6, -4, 2: five exceed 3. Samples above 6 sit at indices 3 and 5.
    fn diagnostic<S: DiagnosticWord>() {
        let config = DiagnosticConfig::new(3, 1, word::<S>(1), word::<S>(6)).expect("config");
        let profile = DiagnosticProfile::<16, 4, u8, S>::new(config).expect("profile");
        let mut workspace = DiagnosticWorkspace::new();
        let values = profile
            .evaluate(&RAW.map(word::<S>)[..], &mut workspace)
            .expect("window")
            .values();
        assert_eq!(values.samples.get(), 8);
        assert_eq!(
            (
                values.pnn_change_rate.differences,
                values.pnn_change_rate.exceeding
            ),
            (7, 5)
        );
        assert_eq!(
            (
                values.outlier_timings.positive.events,
                values.outlier_timings.positive.index_sum
            ),
            (2, 8)
        );
    }

    /// A window alternating between two values puts all of its non-DC power at Nyquist.
    fn spectral<S: SpectralWord>() {
        let config = SpectralConfig::new(8_000, 4, 95, 100).expect("config");
        let samples: [S; 16] =
            core::array::from_fn(|index| word(if index % 2 == 0 { 1 } else { 9 }));
        let nyquist = NonZeroU8::new(8);
        let fft = SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, 16, S>::new(config)
            .expect("profile");
        let mut fft_workspace = Radix2FftWorkspace::new();
        let result = fft
            .evaluate(&samples[..], &mut fft_workspace)
            .expect("window");
        assert_eq!(result.values.distribution.map(|d| d.dominant_bin), nyquist);
        let direct = SpectralProfile::<DirectDft, Rectangular, RemoveMean, 16, S>::new(config)
            .expect("profile");
        let mut direct_workspace = DirectDftWorkspace::new();
        let result = direct
            .evaluate(&samples[..], &mut direct_workspace)
            .expect("window");
        assert_eq!(result.values.distribution.map(|d| d.dominant_bin), nyquist);
    }

    #[test]
    fn windowed_profiles_at_every_admitted_word() {
        macro_rules! integer_words {
            ($($word:ty),*) => {$(
                dynamics::<$word>();
                fractal::<$word>();
            )*};
        }
        integer_words!(i8, i16, i32, u8, u16, u32);
        macro_rules! narrow_words {
            ($($word:ty),*) => {$(
                diagnostic::<$word>();
                spectral::<$word>();
            )*};
        }
        narrow_words!(i8, i16, u8, u16);
    }
}

/// Feature banks, the adaptive bank and the three caller-workspace caches at every word each
/// admits, over one window alternating between 1 and 9.
mod banks {
    use super::word;

    use core::num::NonZeroU32;

    use krabilorean::feature_bank::adaptive::AdaptiveFeatureBank;
    use krabilorean::feature_bank::derived::TailOutlierThresholds;
    use krabilorean::feature_bank::diagnostic::DiagnosticCache;
    use krabilorean::feature_bank::distribution::LinearHistogram;
    use krabilorean::feature_bank::fractal::FractalCache;
    use krabilorean::feature_bank::periodicity::NoPeriodicity;
    use krabilorean::feature_bank::quantile::NoQuantiles;
    use krabilorean::feature_bank::runtime::{ChannelConfig, FeatureBank};
    use krabilorean::feature_bank::spectral::SpectralCache;
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::online::{AdaptiveBuilder, HigherMoments};
    use krabilorean::policy::Checked;
    use krabilorean::profiles::core_merge_profile;
    use krabilorean::sample::SampleWord;
    use krabilorean::view::SampleView;
    use krabilorean::windowed::diagnostic::{
        DiagnosticConfig, DiagnosticProfile, DiagnosticWorkspace,
    };
    use krabilorean::windowed::fractal::{Disabled, FractalBuilder, FractalWorkspace, Katz};
    use krabilorean::windowed::spectral::{
        Radix2Fft, Radix2FftWorkspace, Rectangular, RemoveMean, SpectralConfig, SpectralProfile,
    };

    const CAPACITY: usize = 16;

    const EVERY: NonZeroU32 = NonZeroU32::new(16).unwrap();

    fn config<S: SampleWord>() -> ChannelConfig<1, 0, S> {
        ChannelConfig {
            channel_id: 7,
            horizons: [CAPACITY],
            frame_every: NonZeroU32::MIN,
            interval_every: EVERY,
            rolling_every: NonZeroU32::MIN,
            periodicity_every: NonZeroU32::MIN,
            rolling_threshold: word(4),
            selected_lags: [],
            tail_outliers: TailOutlierThresholds::new(word(0), word(1), word(8), word(9))
                .expect("ordered"),
        }
    }

    fn stream<S: SampleWord>() -> [S; CAPACITY] {
        core::array::from_fn(|index| word(if index % 2 == 0 { 1 } else { 9 }))
    }

    /// The bank, its adaptive counterpart and a fractal cache, which every bank word admits.
    macro_rules! bank {
        ($word:ty) => {{
            type S = $word;
            let samples = stream::<S>();
            let bounds = HistogramBounds::<S>::new(word(0), word(15)).expect("bounds");
            let mut storage = [[word::<S>(0); CAPACITY]; 1];
            let mut bank =
                FeatureBank::<_, _, 1, CAPACITY, 1, 1, 0, NoQuantiles, NoPeriodicity, S>::new(
                    &mut storage,
                    [core_merge_profile::<Checked, S>()],
                    LinearHistogram::<4, u32, S>::new(bounds),
                    [config::<S>()],
                )
                .expect("bank");
            let katz = FractalBuilder::<CAPACITY, 0, S>::new([])
                .expect("schedule")
                .katz()
                .build()
                .expect("profile");
            let mut fractal = FractalCache::<
                CAPACITY,
                0,
                1,
                Disabled,
                Disabled,
                Disabled,
                Katz,
                Disabled,
                Disabled,
                S,
            >::new(katz, 0, EVERY)
            .expect("cache");
            let mut fractal_workspace = FractalWorkspace::new();
            let profile = AdaptiveBuilder::<S>::new()
                .higher_moments(HigherMoments::<Checked, u32, S>::new())
                .build();
            let mut adaptive = AdaptiveFeatureBank::<_, 1, S>::new([profile], [7]);
            for (index, sample) in samples.into_iter().enumerate() {
                adaptive.update(0, sample).expect("adaptive bank");
                let frame = bank.update(0, sample).expect("bank").expect("every sample");
                fractal
                    .refresh_from_frame(&frame, &mut fractal_workspace)
                    .expect("refresh");
                if index + 1 == CAPACITY {
                    // 1 falls in the bin [0, 3] and 9 in [8, 11].
                    assert_eq!(frame.cumulative_distribution().counts, &[8, 0, 8, 0]);
                    let horizon = frame.raw_horizon(0).expect("horizon");
                    let retained: Vec<S> = (0..horizon.len())
                        .map(|at| horizon.sample(at).expect("retained"))
                        .collect();
                    assert_eq!(retained, samples);
                }
            }
            let status = bank.channel_status(0).expect("channel");
            let katz = fractal.value(status).expect("refreshed").value.katz;
            // Fifteen steps of 8, never farther than 8 from the first sample.
            assert_eq!((katz.path_length, katz.maximum_displacement), (120, 8));
            let frame = adaptive.frame(0).expect("channel");
            assert_eq!(frame.channel_id, 7);
            let moments = frame.features.higher_moments.expect("samples");
            assert_eq!((moments.samples.get(), moments.sum), (16, 80));
        }};
    }

    /// The diagnostic and spectral caches, which only the 8- and 16-bit words admit.
    macro_rules! narrow_caches {
        ($word:ty) => {{
            type S = $word;
            let mut storage = [[word::<S>(0); CAPACITY]; 1];
            let mut bank =
                FeatureBank::<_, _, 1, CAPACITY, 1, 1, 0, NoQuantiles, NoPeriodicity, S>::new(
                    &mut storage,
                    [core_merge_profile::<Checked, S>()],
                    krabilorean::feature_bank::distribution::NoDistribution::<u32>::new(),
                    [config::<S>()],
                )
                .expect("bank");
            let diagnostic_config =
                DiagnosticConfig::new(3, 1, word::<S>(0), word::<S>(8)).expect("config");
            let mut diagnostic = DiagnosticCache::<CAPACITY, 4, 1, u8, S>::new(
                DiagnosticProfile::new(diagnostic_config).expect("profile"),
                EVERY,
            );
            let mut diagnostic_workspace = DiagnosticWorkspace::new();
            let spectral_profile =
                SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, CAPACITY, S>::new(
                    SpectralConfig::new(8_000, 4, 95, 100).expect("config"),
                )
                .expect("profile");
            let mut spectral =
                SpectralCache::<_, _, _, CAPACITY, 1, S>::new(spectral_profile, 0, EVERY)
                    .expect("cache");
            let mut spectral_workspace = Radix2FftWorkspace::new();
            for sample in stream::<S>() {
                let frame = bank.update(0, sample).expect("bank").expect("every sample");
                diagnostic
                    .refresh_from_frame(&frame, &mut diagnostic_workspace)
                    .expect("refresh");
                spectral
                    .refresh_from_frame(&frame, &mut spectral_workspace)
                    .expect("refresh");
            }
            let status = bank.channel_status(0).expect("channel");
            let values = diagnostic.horizon(0, status).expect("refreshed").value;
            // Fifteen differences of magnitude 8 all exceed 3; the eight 9s lie above 8.
            assert_eq!(
                (
                    values.pnn_change_rate.differences,
                    values.pnn_change_rate.exceeding
                ),
                (15, 15)
            );
            assert_eq!(values.outlier_timings.positive.events, 8);
            let spectrum = spectral.value(status).expect("refreshed").value;
            assert_eq!(spectrum.distribution.map(|d| d.dominant_bin.get()), Some(8));
        }};
    }

    /// `AdaptiveFeatureBank` composes at every word its profile does, including fixed point.
    fn adaptive_bank<S: SampleWord + krabilorean::online::HigherMomentWord>() {
        let profile = AdaptiveBuilder::<S>::new()
            .higher_moments(HigherMoments::<Checked, u32, S>::new())
            .build();
        let mut bank = AdaptiveFeatureBank::<_, 2, S>::new([profile; 2], [5, 6]);
        let mut moments = HigherMoments::<Checked, u32, S>::new();
        for raw in [1, 5, 3, 9, 4, 2] {
            bank.update(1, word::<S>(raw)).expect("bank");
            moments.update(word::<S>(raw)).expect("moments");
        }
        let frame = bank.frame(1).expect("channel");
        assert_eq!(frame.channel_id, 6);
        assert_eq!(frame.features.higher_moments, moments.snapshot());
        assert_eq!(
            frame
                .features
                .higher_moments
                .expect("samples")
                .samples
                .get(),
            6
        );
        assert!(
            bank.frame(0)
                .expect("channel")
                .features
                .higher_moments
                .is_none()
        );
    }

    #[test]
    fn adaptive_banks_at_fixed_point_words() {
        use const_fixed::types::extra::{U4, U8, U12, U16, U24};
        use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};
        adaptive_bank::<FixedI8<U4>>();
        adaptive_bank::<FixedI16<U8>>();
        adaptive_bank::<FixedI32<U16>>();
        adaptive_bank::<FixedU8<U4>>();
        adaptive_bank::<FixedU16<U12>>();
        adaptive_bank::<FixedU32<U24>>();
    }

    #[test]
    fn banks_and_caches_at_every_admitted_word() {
        bank!(i8);
        bank!(i16);
        bank!(i32);
        bank!(u8);
        bank!(u16);
        bank!(u32);
        narrow_caches!(i8);
        narrow_caches!(i16);
        narrow_caches!(u8);
        narrow_caches!(u16);
    }
}

/// The raw-unit result conversions at every fixed-point word, against values rounded by hand.
mod fixed_point_conversions {
    use super::word;

    use krabilorean::arithmetic::NearestTiesAway;
    use krabilorean::distribution::Quantile;
    use krabilorean::fixed_point::{
        FixedPointWord, ew_mean_nearest, ew_standard_deviation_floor, magnitude_nearest,
        mean_nearest, p2_quantile_nearest, standard_deviation_floor,
    };
    use krabilorean::online::{
        EwMean, EwVariance, P2Quantile, P2Word, RunningMoments, SuccessiveDifference,
    };
    use krabilorean::policy::Checked;

    fn at_word<S: FixedPointWord + P2Word>() {
        let mut moments = RunningMoments::<Checked, u32, S>::new();
        let mut successive = SuccessiveDifference::<Checked, u32, S>::new();
        for sample in [1, 5, 3, 9].map(word::<S>) {
            moments.update(sample).expect("moments");
            successive.update(sample).expect("successive");
        }
        let snapshot = moments.snapshot().expect("samples");
        // Raw mean 18 / 4 = 4.5 rounds away from zero to 5.
        assert_eq!(
            mean_nearest::<S>(snapshot.mean().expect("complete")),
            Ok(word(5))
        );
        // Raw variance 560 / 64 = 8.75 has the floored root 2.
        assert_eq!(
            standard_deviation_floor::<S, _>(snapshot.population_variance().expect("complete")),
            Ok(S::magnitude_from_bits(2).expect("fits"))
        );
        // The mean absolute difference (4 + 2 + 6) / 3 is exactly 4.
        let mean_absolute = successive
            .snapshot()
            .expect("samples")
            .mean_absolute()
            .expect("differences");
        assert_eq!(
            magnitude_nearest::<S>(mean_absolute),
            Ok(S::magnitude_from_bits(4).expect("fits"))
        );

        // A constant stream seeds the exponentially weighted state at its value and never moves it.
        let mut ew_mean = EwMean::<2, 16, NearestTiesAway, Checked, u32, S>::new();
        let mut ew_variance = EwVariance::<2, 16, NearestTiesAway, Checked, u32, S>::new();
        let mut median =
            P2Quantile::<u32, S>::new(Quantile::new(1, 2).expect("median")).expect("valid");
        for _ in 0..6 {
            ew_mean.update(word(3)).expect("ew mean");
            ew_variance.update(word(3)).expect("ew variance");
            median.update(word(3)).expect("median");
        }
        assert_eq!(
            ew_mean_nearest::<u32, S>(&ew_mean.snapshot().expect("samples")),
            Ok(word(3))
        );
        assert_eq!(
            ew_standard_deviation_floor::<u32, S>(&ew_variance.snapshot().expect("samples")),
            Ok(S::magnitude_from_bits(0).expect("fits"))
        );
        assert_eq!(
            p2_quantile_nearest::<u32, S>(&median.snapshot().expect("samples")),
            Ok(word(3))
        );
    }

    #[test]
    fn conversions_at_every_fixed_point_word() {
        use const_fixed::types::extra::{U4, U8, U12, U15, U16, U24};
        use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};
        at_word::<FixedI8<U4>>();
        at_word::<FixedI16<U8>>();
        at_word::<FixedI16<U15>>();
        at_word::<FixedI32<U16>>();
        at_word::<FixedI32<U24>>();
        at_word::<FixedU8<U4>>();
        at_word::<FixedU16<U12>>();
        at_word::<FixedU32<U24>>();
    }
}
