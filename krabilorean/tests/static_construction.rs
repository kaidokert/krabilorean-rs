use krabilorean::{
    Error,
    arithmetic::NearestTiesAway,
    distribution::Quantile,
    histogram::HistogramBounds,
    interval::IntervalHistory,
    online::*,
    policy::{Checked, Saturating},
    profiles::*,
    sample::HistogramWord,
};

const BOUNDS: HistogramBounds<i16> = match HistogramBounds::from_i16(-100, 100) {
    Ok(b) => b,
    Err(_) => panic!("bounds"),
};
const TRANSIENT: TransientConfig<Directional<Falling>> =
    match TransientConfig::<Directional<Falling>>::directional(32, 1536, 3) {
        Ok(c) => c,
        Err(_) => panic!("transient"),
    };
const MEDIAN: Quantile = match Quantile::new(1, 2) {
    Ok(q) => q,
    Err(_) => panic!("median"),
};
const CORE: CoreMergeProfile<Checked, i16> = core_merge_profile();
const FULL: FullMergeProfile<16, Checked, i16> = FullMergeProfileConfig::new(BOUNDS, 0).build();
const POWER: PowerOfTwoDistributionProfile<16, Checked, i16> = power_of_two_distribution_profile();
const FULL_POWER: PowerOfTwoDistributionProfile<
    { <i16 as HistogramWord>::POWER_OF_TWO_CELLS },
    Checked,
    i16,
> = power_of_two_distribution_profile();
const CATEGORICAL: ExactCategoricalProfile<64, Checked, i16> = exact_categorical_profile();
const HEAVY: HeavyHittersProfile<8, Checked, i16> = heavy_hitters_profile();
const ACTIVITY: ActivityMergeProfile<Checked, i16> = activity_merge_profile(0);
const SERVO: Result<
    ServoAdaptiveProfile<4, 4, 16, 2, 16, 8, Directional<Falling>, Checked, ExpandOnly, i16>,
    Error,
> = servo_adaptive_profile(BOUNDS, MEDIAN, TRANSIENT);
const INTERVAL_SHAPE: ServoIntervalShapeProfile<2, 8, Checked, i16> =
    servo_interval_shape_profile();
const SERVO_DESCRIPTOR: Result<krabilorean::metadata::AdaptiveProfileDescriptor<i16>, Error> =
    servo_adaptive_descriptor_with_transient::<4, 4, 16, 2, 16, 8, _, Checked, ExpandOnly, i16>(
        BOUNDS, MEDIAN, TRANSIENT,
    );

#[test]
fn named_profiles_const_and_runtime_construction_are_identical() {
    assert_eq!(CORE, core_merge_profile());
    assert_eq!(
        FULL,
        FullMergeProfileConfig::new(core::hint::black_box(BOUNDS), 0).build()
    );
    assert_eq!(POWER, power_of_two_distribution_profile());
    assert_eq!(FULL_POWER, power_of_two_distribution_profile());
    assert_eq!(CATEGORICAL, exact_categorical_profile());
    assert_eq!(HEAVY, heavy_hitters_profile());
    assert_eq!(ACTIVITY, activity_merge_profile(0));
    assert_eq!(SERVO, servo_adaptive_profile(BOUNDS, MEDIAN, TRANSIENT));
    assert_eq!(INTERVAL_SHAPE, servo_interval_shape_profile());
    assert_eq!(
        SERVO_DESCRIPTOR,
        servo_adaptive_descriptor_with_transient::<4, 4, 16, 2, 16, 8, _, Checked, ExpandOnly, i16>(
            BOUNDS, MEDIAN, TRANSIENT
        )
    );
}

#[test]
#[allow(
    clippy::type_complexity,
    reason = "Explicit builder result types pin MSRV const evaluation"
)]
fn every_builder_selector_is_available_to_const_evaluation() {
    const MIN: OnlineProcessor<
        i16,
        Minimum<Checked, u32, i16>,
        Disabled,
        Disabled,
        Disabled,
        Disabled,
        Disabled,
        Disabled,
    > = OnlineBuilder::<i16>::new().minimum().build();
    const MAX: OnlineProcessor<
        i16,
        Maximum<Saturating, u32, i16>,
        Disabled,
        Disabled,
        Disabled,
        Disabled,
        Disabled,
        Disabled,
    > = OnlineBuilder::<i16>::new().maximum().build();
    const EW: WithQ16EwMean<
        4,
        i16,
        Disabled,
        Disabled,
        Disabled,
        Disabled,
        Disabled,
        Disabled,
        Checked,
        u32,
    > = OnlineBuilder::<i16>::new().ew_mean();
    const EXPLICIT: WithEwMean<
        4,
        8,
        i16,
        Disabled,
        Disabled,
        Disabled,
        Disabled,
        Disabled,
        Disabled,
        NearestTiesAway,
        Checked,
        u32,
    > = OnlineBuilder::<i16>::new().ew_mean_with();
    assert!(MIN.snapshot().extrema.is_none());
    assert!(MAX.snapshot().extrema.is_none());
    assert!(EW.build().snapshot().ew_mean.is_none());
    assert!(EXPLICIT.build().snapshot().ew_mean.is_none());
    let mut full = FULL;
    for sample in [-2, 4, 7, 1, 0, 8] {
        full.update(sample).unwrap();
    }
    assert_eq!(full.snapshot().moments.unwrap().sum, 18);
    assert_eq!(full.snapshot().histogram.counts.iter().sum::<u32>(), 6);
}

#[test]
fn empty_template_enables_const_history_without_weakening_runtime_reset() {
    const TEMPLATE: EmptyOnlineProfile<CoreMergeProfile<Checked, i16>> =
        OnlineBuilder::<i16>::new()
            .extrema()
            .moments()
            .successive_difference()
            .build_empty();
    const HISTORY: IntervalHistory<CoreMergeProfile<Checked, i16>, 10, u32> =
        IntervalHistory::from_empty(TEMPLATE);
    let mut updated = TEMPLATE.into_profile();
    updated.update(99).unwrap();
    assert_eq!(HISTORY, IntervalHistory::new(updated));
    let mut history = HISTORY;
    history.update(-2).unwrap();
    history.update(4).unwrap();
    history.rotate().unwrap();
    assert_eq!(history.status().completed_intervals, 1);
    assert_eq!(
        history
            .snapshot()
            .completed_newest(0)
            .unwrap()
            .snapshot()
            .moments
            .unwrap()
            .sum,
        2
    );
}
