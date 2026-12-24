//! The counter word `C` of every non-capture family, exercised through the public API at `u8`,
//! `u16`, `u32` and `u64`: descriptor ids carry it, a full word overflows transactionally or
//! saturates visibly, results below the narrowest maximum agree at every width, and a narrower
//! word never takes more state.

use core::mem::size_of;

/// Counting families: histograms, threshold summaries, categorical tables and heavy hitters.
mod counting {
    use super::size_of;
    use krabilorean::distribution::{BucketView, ExactDistributionQueries, Quantile};
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::online::{
        ExactCategoricalTable, HeavyHitters, LinearHistogram, PowerOfTwoHistogram,
        ThresholdCrossings, ThresholdRuns, exact_categorical_descriptor, heavy_hitters_descriptor,
        linear_histogram_profile, power_of_two_histogram_profile, threshold_crossings_descriptor,
        threshold_runs_descriptor,
    };
    use krabilorean::policy::{Checked, CounterWord, Saturating};
    use krabilorean::{Error, Quality};

    #[test]
    fn the_counter_word_names_the_id_suffix() {
        macro_rules! ids {
            ($counter:ty, $suffix:literal) => {
                assert_eq!(
                    threshold_crossings_descriptor::<i16, $counter>().id,
                    concat!(
                        "org.krabilorean/online/threshold-crossings/inclusive-high-i16-",
                        $suffix,
                        "/v2"
                    )
                );
                assert_eq!(
                    threshold_runs_descriptor::<i16, $counter>().id,
                    concat!(
                        "org.krabilorean/online/threshold-runs/strict-high-i16-",
                        $suffix,
                        "/v2"
                    )
                );
                assert_eq!(
                    linear_histogram_profile::<i16, $counter>().id,
                    concat!(
                        "org.krabilorean/online/linear-histogram/inclusive-i16-",
                        $suffix,
                        "/v1"
                    )
                );
                assert_eq!(
                    power_of_two_histogram_profile::<i16, $counter>().id,
                    concat!(
                        "org.krabilorean/online/power-of-two-histogram/signed-i16-",
                        $suffix,
                        "/v2"
                    )
                );
                assert_eq!(
                    power_of_two_histogram_profile::<u8, $counter>().id,
                    concat!(
                        "org.krabilorean/online/unsigned-power-of-two-histogram/u8-",
                        $suffix,
                        "/v1"
                    )
                );
                assert_eq!(
                    exact_categorical_descriptor::<i16, $counter>().id,
                    concat!(
                        "org.krabilorean/online/exact-categorical/sorted-reject-new-i16-",
                        $suffix,
                        "/v1"
                    )
                );
                assert_eq!(
                    heavy_hitters_descriptor::<i16, $counter>().id,
                    concat!(
                        "org.krabilorean/online/heavy-hitters/misra-gries-i16-",
                        $suffix,
                        "/v1"
                    )
                );
                assert_eq!(
                    ThresholdCrossings::<Checked, $counter, i16>::new(0).descriptor(),
                    threshold_crossings_descriptor::<i16, $counter>()
                );
            };
        }
        ids!(u8, "u8");
        ids!(u16, "u16");
        ids!(u32, "u32");
        ids!(u64, "u64");
    }

    fn bounds() -> HistogramBounds<i16> {
        HistogramBounds::<i16>::new(0, 15).expect("valid bounds")
    }

    /// Feeds `sample` until the counter word is full, then checks that one more sample is rejected
    /// without a state change under `Checked` and accepted with saturated quality under
    /// `Saturating`. `$checked` and `$saturating` build empty instances.
    macro_rules! fills_at_the_word_maximum {
        ($counter:ty, $checked:expr, $saturating:expr, $sample:expr, $count:expr) => {{
            let maximum = <$counter as CounterWord>::MAX;
            let mut checked = $checked;
            let mut saturating = $saturating;
            for _ in 0..maximum.to_u64() {
                checked.update($sample).expect("below the counter maximum");
                saturating
                    .update($sample)
                    .expect("below the counter maximum");
            }
            let full = checked;
            assert_eq!(checked.update($sample), Err(Error::Overflow));
            assert_eq!(checked, full);
            assert_eq!($count(&checked), maximum);

            saturating.update($sample).expect("saturating accepts");
            assert_eq!($count(&saturating), maximum);
            saturating
        }};
    }

    fn counters_fill_at_the_word_maximum<C: CounterWord>() {
        let histogram = fills_at_the_word_maximum!(
            C,
            LinearHistogram::<4, Checked, C, i16>::new(bounds()),
            LinearHistogram::<4, Saturating, C, i16>::new(bounds()),
            3,
            |h: &LinearHistogram<4, _, C, i16>| h.snapshot().samples
        );
        let snapshot = histogram.snapshot();
        assert_eq!(snapshot.quality, Quality::Saturated);
        assert_eq!(snapshot.counts[0], C::MAX);
        assert_eq!(
            snapshot.mode.map(|mode| C::nonzero_get(mode.count)),
            Some(C::MAX)
        );

        let power = fills_at_the_word_maximum!(
            C,
            PowerOfTwoHistogram::<8, Checked, C, i16>::new(),
            PowerOfTwoHistogram::<8, Saturating, C, i16>::new(),
            -3,
            |h: &PowerOfTwoHistogram<8, _, C, i16>| h.snapshot().samples
        );
        assert_eq!(power.snapshot().quality, Quality::Saturated);

        let crossings = fills_at_the_word_maximum!(
            C,
            ThresholdCrossings::<Checked, C, i16>::new(0),
            ThresholdCrossings::<Saturating, C, i16>::new(0),
            1,
            |c: &ThresholdCrossings<_, C, i16>| c.snapshot().expect("defined").samples
        );
        assert_eq!(
            crossings.snapshot().expect("defined").quality,
            Quality::Saturated
        );

        let runs = fills_at_the_word_maximum!(
            C,
            ThresholdRuns::<Checked, C, i16>::new(0),
            ThresholdRuns::<Saturating, C, i16>::new(0),
            1,
            |r: &ThresholdRuns<_, C, i16>| r.snapshot().expect("defined").longest_run
        );
        assert_eq!(
            runs.snapshot().expect("defined").quality,
            Quality::Saturated
        );

        let categorical = fills_at_the_word_maximum!(
            C,
            ExactCategoricalTable::<2, Checked, C, i16>::new(),
            ExactCategoricalTable::<2, Saturating, C, i16>::new(),
            7,
            |t: &ExactCategoricalTable<2, _, C, i16>| t.snapshot().samples
        );
        assert_eq!(categorical.snapshot().quality, Quality::Saturated);

        let heavy = fills_at_the_word_maximum!(
            C,
            HeavyHitters::<2, Checked, C, i16>::new(),
            HeavyHitters::<2, Saturating, C, i16>::new(),
            7,
            |s: &HeavyHitters<2, _, C, i16>| s.snapshot().samples
        );
        assert!(heavy.snapshot().quality.is_saturated());
    }

    #[test]
    fn counters_fill_at_the_u8_maximum() {
        counters_fill_at_the_word_maximum::<u8>();
    }

    #[test]
    fn counters_fill_at_the_u16_maximum() {
        counters_fill_at_the_word_maximum::<u16>();
    }

    #[test]
    fn a_full_counter_rejects_a_merge_transactionally() {
        let mut full = LinearHistogram::<4, Checked, u8, i16>::new(bounds());
        for _ in 0..200 {
            full.update(3).expect("below the maximum");
        }
        let mut newer = LinearHistogram::<4, Checked, u8, i16>::new(bounds());
        for _ in 0..56 {
            newer.update(3).expect("below the maximum");
        }
        let before = full;
        assert_eq!(full.merge(&newer), Err(Error::Overflow));
        assert_eq!(full, before);

        newer.reset();
        for _ in 0..55 {
            newer.update(3).expect("below the maximum");
        }
        full.merge(&newer).expect("255 samples fit u8");
        assert_eq!(full.snapshot().samples, u8::MAX);
    }

    /// The same samples answer every query identically at every counter word.
    #[test]
    fn queries_agree_across_counter_words() {
        // Starts above the threshold, crosses it both ways and has more distinct values than the
        // heavy-hitter sketch has slots.
        let samples = [7_i16, 12, 3, -9, 0, 15, 2, 3, 40, -1, 0, 3, 15, 3, 7, 0];
        macro_rules! answers {
            ($counter:ty) => {{
                let mut histogram = LinearHistogram::<4, Checked, $counter, i16>::new(bounds());
                let mut power = PowerOfTwoHistogram::<8, Checked, $counter, i16>::new();
                let mut categorical = ExactCategoricalTable::<16, Checked, $counter, i16>::new();
                let mut heavy = HeavyHitters::<4, Checked, $counter, i16>::new();
                let mut crossings = ThresholdCrossings::<Checked, $counter, i16>::new(3);
                let mut runs = ThresholdRuns::<Checked, $counter, i16>::new(3);
                for sample in samples {
                    histogram.update(sample).expect("fits");
                    power.update(sample).expect("fits");
                    categorical.update(sample).expect("fits");
                    heavy.update(sample).expect("fits");
                    crossings.update(sample).expect("fits");
                    runs.update(sample).expect("fits");
                }
                let histogram = histogram.snapshot();
                let power = power.snapshot();
                let categorical = categorical.snapshot();
                let heavy = heavy.snapshot();
                let crossings = crossings.snapshot().expect("defined");
                let runs = runs.snapshot().expect("defined");
                let widen = |value: $counter| u64::from(value);
                let mut counts = Vec::new();
                for (numerator, denominator) in [(0, 1), (1, 4), (1, 2), (3, 4), (1, 1)] {
                    let quantile = Quantile::new(numerator, denominator).expect("valid");
                    for (family, view) in [
                        ("linear", histogram.quantile_bounds(quantile)),
                        ("power", power.quantile_bounds(quantile)),
                        ("categorical", categorical.quantile_bounds(quantile)),
                        ("heavy", heavy.quantile_bounds(quantile)),
                    ] {
                        let view = view.expect("reconciles").expect("non-empty");
                        counts.push((
                            family,
                            widen(view.rank),
                            view.values.lower(),
                            view.values.upper(),
                        ));
                    }
                }
                for threshold in [-1, 3, 16] {
                    for (family, tails) in [
                        ("linear", histogram.tail_bounds(threshold)),
                        ("power", power.tail_bounds(threshold)),
                        ("heavy", heavy.tail_bounds(threshold)),
                    ] {
                        let tails = tails.expect("reconciles");
                        counts.push((family, widen(tails.at_or_below.minimum), threshold, 0));
                        counts.push((family, widen(tails.at_or_above.maximum), threshold, 1));
                    }
                }
                for (family, mode) in [("linear", histogram.mode()), ("power", power.mode())] {
                    let mode = mode.expect("reconciles").expect("non-empty");
                    counts.push((
                        family,
                        widen(mode.count.get()),
                        mode.values.lower(),
                        mode.values.upper(),
                    ));
                }
                let heavy_mode = heavy.mode().expect("reconciles").expect("non-empty");
                let candidate = heavy_mode.candidate;
                counts.push((
                    "heavy mode",
                    widen(candidate.count.minimum),
                    candidate.value,
                    candidate.value,
                ));
                counts.push(("heavy mode", widen(candidate.count.maximum), 0, 0));
                counts.push((
                    "heavy",
                    widen(heavy.samples),
                    0,
                    i16::try_from(heavy.occupied).expect("fits"),
                ));
                counts.push(("heavy error", widen(heavy.maximum_error), 0, 0));
                counts.push((
                    "categorical",
                    widen(BucketView::samples(&categorical)),
                    0,
                    0,
                ));
                for (field, count) in [
                    ("crossings samples", crossings.samples),
                    ("crossings", crossings.crossings),
                    ("rising", crossings.rising),
                    ("falling", crossings.falling),
                    ("runs samples", runs.samples),
                    ("prefix run", runs.prefix_run),
                    ("current run", runs.current_run),
                    ("longest run", runs.longest_run),
                ] {
                    counts.push((field, widen(count), 0, 0));
                }
                let flags = (
                    heavy_mode.guaranteed,
                    crossings.first_high,
                    crossings.current_high,
                    crossings.threshold,
                    runs.threshold,
                    [
                        histogram.quality,
                        power.quality,
                        categorical.quality,
                        heavy.quality,
                        crossings.quality,
                        runs.quality,
                    ],
                );
                (counts, flags)
            }};
        }
        let reference = answers!(u32);
        let count = |name: &str| {
            reference
                .0
                .iter()
                .find(|&&(family, ..)| family == name)
                .expect("recorded")
                .1
        };
        for name in [
            "rising",
            "falling",
            "prefix run",
            "longest run",
            "heavy error",
        ] {
            assert!(count(name) > 0, "{name}");
        }
        assert_eq!(answers!(u8), reference);
        assert_eq!(answers!(u16), reference);
        assert_eq!(answers!(u64), reference);
    }

    #[test]
    fn narrower_counters_take_less_state() {
        macro_rules! state {
            ($counter:ty) => {
                LinearHistogram::<64, Checked, $counter, i16>::new(bounds())
                    .requirements()
                    .state_bytes
            };
        }
        let (u8_bytes, u16_bytes, u32_bytes, u64_bytes) =
            (state!(u8), state!(u16), state!(u32), state!(u64));
        assert!(u8_bytes < u16_bytes && u16_bytes < u32_bytes && u32_bytes < u64_bytes);
        // 64 bins plus below, above and samples: the counts dominate the state.
        assert!(u32_bytes - u8_bytes >= 3 * 67);
        assert_eq!(u8_bytes, size_of::<LinearHistogram<64, Checked, u8, i16>>());

        macro_rules! sizes {
            ($family:ident) => {
                [
                    size_of::<$family<u8>>(),
                    size_of::<$family<u16>>(),
                    size_of::<$family<u32>>(),
                    size_of::<$family<u64>>(),
                ]
            };
        }
        type PowerAt<C> = PowerOfTwoHistogram<8, Checked, C, i16>;
        type CrossingsAt<C> = ThresholdCrossings<Checked, C, i16>;
        type RunsAt<C> = ThresholdRuns<Checked, C, i16>;
        type CategoricalAt<C> = ExactCategoricalTable<8, Checked, C, i16>;
        type HeavyAt<C> = HeavyHitters<8, Checked, C, i16>;
        for bytes in [
            sizes!(PowerAt),
            sizes!(CrossingsAt),
            sizes!(RunsAt),
            sizes!(CategoricalAt),
            sizes!(HeavyAt),
        ] {
            assert!(
                bytes[0] < bytes[1] && bytes[1] < bytes[2] && bytes[2] < bytes[3],
                "{bytes:?}"
            );
        }
    }
}

/// The extrema family, the interval history, the feature-bank distributions and the rank sketch.
mod extrema_intervals_and_bank_distributions {
    use super::size_of;
    use krabilorean::distribution::{BucketView, Quantile};
    use krabilorean::feature_bank::derived::{
        TailOutlierThresholds, entropy_q16, tail_outlier_counts,
    };
    use krabilorean::feature_bank::distribution::{
        Distribution, IncrementalDistribution, LinearHistogram, NoDistribution,
        PowerOfTwoHistogram, SparseHistogram,
    };
    use krabilorean::feature_bank::quantile::QuantileSketch;
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::interval::{IntervalHistory, interval_history_descriptor};
    use krabilorean::online::{
        Disabled, Extrema, Maximum, Minimum, OnlineBuilder, OnlineProcessor, extrema_descriptor,
        maximum_descriptor, minimum_descriptor,
    };
    use krabilorean::policy::{Checked, CounterWord, Saturating};
    use krabilorean::{Error, Quality};

    #[test]
    fn the_counter_word_names_the_id_suffix() {
        macro_rules! ids {
            ($counter:ty, $suffix:literal) => {
                assert_eq!(
                    minimum_descriptor::<i16, $counter>().id,
                    concat!("org.krabilorean/online/minimum/i16-", $suffix, "/v1")
                );
                assert_eq!(
                    maximum_descriptor::<u8, $counter>().id,
                    concat!("org.krabilorean/online/maximum/u8-", $suffix, "/v1")
                );
                assert_eq!(
                    extrema_descriptor::<i32, $counter>().id,
                    concat!("org.krabilorean/online/extrema/i32-", $suffix, "/v1")
                );
                assert_eq!(
                    Extrema::<Checked, $counter, i16>::new().descriptor(),
                    extrema_descriptor::<i16, $counter>()
                );
                assert_eq!(
                    interval_history_descriptor::<$counter>().id,
                    concat!(
                        "org.krabilorean/online/interval-history/manual-oldest-replacement-",
                        $suffix,
                        "/v1"
                    )
                );
            };
        }
        ids!(u8, "u8");
        ids!(u16, "u16");
        ids!(u32, "u32");
        ids!(u64, "u64");
    }

    /// Fills the extrema family to `C::MAX` by iteration: `Checked` rejects the next sample without
    /// a state change, `Saturating` holds the count and reports saturated quality.
    fn extrema_fill_at_the_word_maximum<C: CounterWord>() {
        let mut checked = Extrema::<Checked, C, i16>::new();
        let mut saturating = Extrema::<Saturating, C, i16>::new();
        let mut minimum = Minimum::<Checked, C, i16>::new();
        let mut maximum = Maximum::<Checked, C, i16>::new();
        for step in 0..C::MAX.to_u64() {
            let sample = i16::try_from(step % 100).expect("fits") - 50;
            checked.update(sample).expect("below the counter maximum");
            saturating
                .update(sample)
                .expect("below the counter maximum");
            minimum.update(sample).expect("below the counter maximum");
            maximum.update(sample).expect("below the counter maximum");
        }
        let full = (checked, minimum, maximum);
        assert_eq!(checked.update(-90), Err(Error::Overflow));
        assert_eq!(minimum.update(-90), Err(Error::Overflow));
        assert_eq!(maximum.update(90), Err(Error::Overflow));
        assert_eq!((checked, minimum, maximum), full);
        let snapshot = checked.snapshot().expect("defined");
        assert_eq!(snapshot.samples, C::MAX);
        assert_eq!(snapshot.quality, Quality::Complete);

        let mut one = Extrema::<Checked, C, i16>::new();
        one.update(0).expect("empty");
        assert_eq!(checked.merge(&one), Err(Error::Overflow));
        assert_eq!(checked, full.0);

        saturating.update(-90).expect("saturating accepts");
        let snapshot = saturating.snapshot().expect("defined");
        assert_eq!(snapshot.samples, C::MAX);
        assert_eq!(snapshot.minimum, -90);
        assert_eq!(snapshot.quality, Quality::Saturated);
    }

    #[test]
    fn extrema_fill_at_the_u8_and_u16_maximum() {
        extrema_fill_at_the_word_maximum::<u8>();
        extrema_fill_at_the_word_maximum::<u16>();
    }

    /// The active interval counts its samples in `C`, independently of the profile's own counters.
    fn interval_history_fills_at_the_word_maximum<C: CounterWord>() {
        let profile = OnlineBuilder::<i16>::new()
            .extrema::<Checked, u32>()
            .build();
        let mut history = IntervalHistory::<_, 2, C>::new(profile);
        for _ in 0..C::MAX.to_u64() {
            history.update(3).expect("below the counter maximum");
        }
        let full = history;
        assert_eq!(history.update(3), Err(Error::Overflow));
        assert_eq!(history, full);
        assert_eq!(history.status().active_samples, C::MAX);

        let rotation = history.rotate().expect("non-empty");
        assert_eq!(C::nonzero_get(rotation.samples), C::MAX);
        history.update(4).expect("the new interval is empty");
        assert_eq!(history.reset_active(), C::ONE);
    }

    #[test]
    fn interval_history_fills_at_the_u8_and_u16_maximum() {
        interval_history_fills_at_the_word_maximum::<u8>();
        interval_history_fills_at_the_word_maximum::<u16>();
    }

    /// Fills a bank distribution to `C::MAX`. The next update and a merge are rejected without a
    /// state change, and eviction still makes room.
    fn distribution_fills_at_the_word_maximum<D>(policy: D, sample: i16)
    where
        D: Distribution<i16> + core::fmt::Debug,
        D::State: core::fmt::Debug,
    {
        let mut distribution = IncrementalDistribution::new(policy);
        for _ in 0..<D::Counter as CounterWord>::MAX.to_u64() {
            distribution
                .update(sample)
                .expect("below the counter maximum");
        }
        let full = distribution;
        assert_eq!(distribution.update(sample), Err(Error::Overflow));
        assert_eq!(distribution, full);
        let mut one = IncrementalDistribution::new(policy);
        one.update(sample).expect("empty");
        assert_eq!(distribution.merge(&one), Err(Error::Overflow));
        assert_eq!(distribution, full);
        assert_eq!(
            distribution.snapshot().samples(),
            <D::Counter as CounterWord>::MAX
        );
        distribution
            .evict_and_update(Some(sample), sample)
            .expect("eviction makes room");
        assert_eq!(distribution, full);
        assert_eq!(
            distribution.requirements().counter,
            Some(<D::Counter as CounterWord>::NAME)
        );
    }

    fn bank_distributions_fill_at_the_word_maximum<C: CounterWord>() {
        let bounds = HistogramBounds::new(-8, 7).expect("valid");
        distribution_fills_at_the_word_maximum(LinearHistogram::<4, C, i16>::new(bounds), 2);
        distribution_fills_at_the_word_maximum(PowerOfTwoHistogram::<8, C, i16>::new(), -3);
        distribution_fills_at_the_word_maximum(SparseHistogram::<4, 3, C, i16>::new(), 100);

        let mut sketch = QuantileSketch::<16, C, i16>::new();
        for _ in 0..C::MAX.to_u64() {
            sketch.update(-200).expect("below the counter maximum");
        }
        let full = sketch;
        assert_eq!(sketch.update(-200), Err(Error::Overflow));
        assert_eq!(sketch, full);
        assert_eq!(sketch.merge(&full), Err(Error::Overflow));
        assert_eq!(sketch, full);
        sketch
            .evict_and_update(Some(-200), 300)
            .expect("eviction makes room");
        assert_eq!(sketch.snapshot().samples(), C::MAX);
        assert_eq!(sketch.requirements().counter, C::NAME);
    }

    #[test]
    fn bank_distributions_fill_at_the_u8_and_u16_maximum() {
        bank_distributions_fill_at_the_word_maximum::<u8>();
        bank_distributions_fill_at_the_word_maximum::<u16>();
    }

    #[test]
    fn a_disabled_distribution_reports_no_counter() {
        assert_eq!(
            IncrementalDistribution::<_, i16>::new(NoDistribution::<u32>::new())
                .requirements()
                .counter,
            None
        );
    }

    /// Entropy, tail counts and rank estimates of the same samples agree at every counter word.
    #[test]
    fn derived_features_agree_across_counter_words() {
        let samples = [-9_i16, -1, 0, 0, 2, 3, 3, 3, 7, 12, 15, 15, 40, -300, 900];
        let thresholds = TailOutlierThresholds::new(-10, -1, 7, 20).expect("ordered");
        macro_rules! answers {
            ($counter:ty) => {{
                let bounds = HistogramBounds::new(-16, 15).expect("valid");
                let mut linear =
                    IncrementalDistribution::new(LinearHistogram::<8, $counter, i16>::new(bounds));
                let mut sparse =
                    IncrementalDistribution::new(SparseHistogram::<16, 2, $counter, i16>::new());
                let mut sketch = QuantileSketch::<64, $counter, i16>::new();
                for sample in samples {
                    linear.update(sample).expect("fits");
                    sparse.update(sample).expect("fits");
                    sketch.update(sample).expect("fits");
                }
                let widen = |value: $counter| u64::from(value);
                let tails =
                    tail_outlier_counts(&linear.snapshot(), thresholds).expect("reconciles");
                let median = Quantile::new(1, 2).expect("valid");
                let estimate = sketch
                    .snapshot()
                    .estimate(median)
                    .expect("reconciles")
                    .expect("non-empty");
                (
                    entropy_q16(&linear.snapshot()).expect("reconciles"),
                    entropy_q16(&sparse.snapshot()).expect("reconciles"),
                    [
                        tails.lower_tail,
                        tails.upper_tail,
                        tails.lower_outliers,
                        tails.upper_outliers,
                    ]
                    .map(|bounds| (widen(bounds.minimum), widen(bounds.maximum))),
                    (widen(estimate.rank), estimate.values, estimate.midpoint),
                )
            }};
        }
        let reference = answers!(u32);
        assert!(reference.0.is_some());
        assert_eq!(answers!(u8), reference);
        assert_eq!(answers!(u16), reference);
        assert_eq!(answers!(u64), reference);
    }

    #[test]
    fn narrower_counters_take_less_state() {
        let bounds = HistogramBounds::new(-512, 511).expect("valid");
        macro_rules! linear {
            ($counter:ty) => {
                IncrementalDistribution::new(LinearHistogram::<64, $counter, i16>::new(bounds))
                    .requirements()
                    .state_bytes
            };
        }
        assert!(
            linear!(u8) < linear!(u16)
                && linear!(u16) < linear!(u32)
                && linear!(u32) < linear!(u64)
        );
        assert!(linear!(u32) - linear!(u8) >= 3 * 67);

        macro_rules! sketch {
            ($counter:ty) => {
                QuantileSketch::<64, $counter, i16>::new()
                    .requirements()
                    .state_bytes
            };
        }
        assert!(
            sketch!(u8) < sketch!(u16)
                && sketch!(u16) < sketch!(u32)
                && sketch!(u32) < sketch!(u64)
        );

        macro_rules! history {
            ($counter:ty) => {
                size_of::<
                    IntervalHistory<
                        OnlineProcessor<
                            i16,
                            Extrema<Checked, $counter, i16>,
                            Disabled,
                            Disabled,
                            Disabled,
                            Disabled,
                            Disabled,
                            Disabled,
                        >,
                        4,
                        $counter,
                    >,
                >()
            };
        }
        assert!(
            history!(u8) < history!(u16)
                && history!(u16) < history!(u32)
                && history!(u32) < history!(u64)
        );
    }
}

/// Exponentially weighted families, the P² quantile, centroids, the retunable histogram and the
/// exact accumulators.
mod weighted_and_accumulating {
    use super::size_of;
    use krabilorean::Error;
    use krabilorean::arithmetic::NearestTiesAway;
    use krabilorean::distribution::Quantile;
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::online::{
        CentroidHistogram, Directional, Either, EwMean, EwVariance, ExpandOnly, HigherMoments,
        LagCorrelations, MAX_PROVEN_HIGHER_MOMENT_SAMPLES, P2Quantile, RetunableHistogram,
        RunningMoments, SuccessiveDifference, TransientConfig, TransientIndicator,
        adaptive_centroids_descriptor, ew_variance_descriptor, higher_moments_descriptor,
        lag_correlations_descriptor, lag_correlations_hold, p2_quantile_descriptor,
        population_variance_descriptor, raw_moments_descriptor, raw_moments_hold,
        retunable_histogram_descriptor, successive_difference_descriptor,
        successive_difference_holds, transient_descriptor,
    };
    use krabilorean::policy::{Checked, CounterWord, OverflowPolicy, Saturating};

    type Mean<O, C> = EwMean<4, 8, NearestTiesAway, O, C, i16>;
    type Variance<O, C> = EwVariance<4, 8, NearestTiesAway, O, C, i16>;
    type Transient<T, O, C> = TransientIndicator<4, 8, T, NearestTiesAway, O, C, i16>;
    type Retunable<O, C> = RetunableHistogram<4, O, ExpandOnly, C, i16>;

    fn retunable<O: OverflowPolicy, C: CounterWord>() -> Retunable<O, C> {
        Retunable::new(HistogramBounds::new(-100, 100).expect("valid"))
    }

    fn transient_config() -> TransientConfig<Directional<Either>> {
        TransientConfig::<Directional<Either>>::directional(2, 256, 0).expect("valid")
    }

    fn median() -> Quantile {
        Quantile::new(1, 2).expect("valid")
    }

    /// A deterministic signal with a ramp, an alternation and impulses, all within `i16`.
    fn signal(step: u64) -> i16 {
        let base = i16::try_from(step % 101).expect("fits") - 50;
        match step % 17 {
            0 => base.saturating_mul(300),
            5 => -base,
            _ => base,
        }
    }

    #[test]
    fn the_counter_word_follows_the_sample_word_in_every_id() {
        macro_rules! ids {
            ($counter:ty, $suffix:literal) => {
                assert_eq!(
                    Mean::<Checked, $counter>::new().descriptor().id,
                    concat!("org.krabilorean/online/ew-mean/i16-", $suffix, "-q/v1")
                );
                assert_eq!(
                    ew_variance_descriptor::<i32, $counter>(4).id,
                    concat!(
                        "org.krabilorean/online/ew-variance/west-i32-",
                        $suffix,
                        "-q/v1"
                    )
                );
                assert_eq!(
                    Variance::<Checked, $counter>::new().descriptor().id,
                    concat!(
                        "org.krabilorean/online/ew-variance/west-i16-",
                        $suffix,
                        "-q/v1"
                    )
                );
                assert_eq!(
                    transient_descriptor::<i16, $counter>(4).id,
                    concat!(
                        "org.krabilorean/online/ew-residual-surprise/strict-i16-",
                        $suffix,
                        "-q/v1"
                    )
                );
                assert_eq!(
                    Transient::<_, Checked, $counter>::new(transient_config())
                        .expect("valid")
                        .descriptor()
                        .profile
                        .id,
                    concat!(
                        "org.krabilorean/online/ew-residual-surprise/directional-i16-",
                        $suffix,
                        "-q/v1"
                    )
                );
                assert_eq!(
                    p2_quantile_descriptor::<u16, $counter>().id,
                    concat!(
                        "org.krabilorean/online/p2-quantile/u16-",
                        $suffix,
                        "-q16/v2"
                    )
                );
                assert_eq!(
                    P2Quantile::<$counter, i16>::new(median())
                        .expect("valid")
                        .descriptor()
                        .profile
                        .id,
                    concat!(
                        "org.krabilorean/online/p2-quantile/i16-",
                        $suffix,
                        "-q16/v2"
                    )
                );
                assert_eq!(
                    higher_moments_descriptor::<i8, $counter>().id,
                    concat!(
                        "org.krabilorean/online/population-skewness-excess-kurtosis/i8-",
                        $suffix,
                        "-q16/v1"
                    )
                );
                assert_eq!(
                    HigherMoments::<Checked, $counter, i16>::new().descriptor(),
                    higher_moments_descriptor::<i16, $counter>()
                );
                assert_eq!(
                    adaptive_centroids_descriptor::<i16, $counter>().id,
                    concat!(
                        "org.krabilorean/online/adaptive-centroids/closest-pair-i16-",
                        $suffix,
                        "-q16/v1"
                    )
                );
                assert_eq!(
                    CentroidHistogram::<4, Checked, $counter, i16>::new().descriptor(),
                    adaptive_centroids_descriptor::<i16, $counter>()
                );
                assert_eq!(
                    retunable::<Checked, $counter>().descriptor().profile,
                    retunable_histogram_descriptor::<i16, $counter>()
                );
                assert_eq!(
                    retunable_histogram_descriptor::<i32, $counter>().id,
                    concat!(
                        "org.krabilorean/online/retunable-linear-histogram/epoch-i32-",
                        $suffix,
                        "/v1"
                    )
                );
            };
        }
        ids!(u8, "u8");
        ids!(u16, "u16");
        ids!(u32, "u32");
        ids!(u64, "u64");

        // The accumulator families hold every count but `u64`.
        macro_rules! accumulator_ids {
            ($counter:ty, $suffix:literal) => {
                assert_eq!(
                    raw_moments_descriptor::<i16, $counter>().id,
                    concat!(
                        "org.krabilorean/online/raw-moments/i16-",
                        $suffix,
                        "-i64-u64/v1"
                    )
                );
                assert_eq!(
                    RunningMoments::<Checked, $counter, i16>::new().descriptor(),
                    raw_moments_descriptor::<i16, $counter>()
                );
                assert_eq!(
                    population_variance_descriptor::<i32, $counter>().id,
                    concat!(
                        "org.krabilorean/online/population-variance/i32-",
                        $suffix,
                        "-u128-u64/v1"
                    )
                );
                assert_eq!(
                    successive_difference_descriptor::<u8, $counter>().id,
                    concat!(
                        "org.krabilorean/online/mean-absolute-successive-difference/u8-",
                        $suffix,
                        "-u64/v2"
                    )
                );
                assert_eq!(
                    SuccessiveDifference::<Checked, $counter, i16>::new().descriptor(),
                    successive_difference_descriptor::<i16, $counter>()
                );
                assert_eq!(
                    lag_correlations_descriptor::<i16, $counter>().id,
                    concat!(
                        "org.krabilorean/online/positive-lag-pearson/i16-",
                        $suffix,
                        "-q30/v1"
                    )
                );
                assert_eq!(
                    LagCorrelations::<2, Checked, $counter, i16>::new().descriptor(),
                    lag_correlations_descriptor::<i16, $counter>()
                );
            };
        }
        accumulator_ids!(u8, "u8");
        accumulator_ids!(u16, "u16");
        accumulator_ids!(u32, "u32");
    }

    /// Runs `C::MAX` samples through a family by iteration. A checked family then rejects the next
    /// sample with `Overflow` and keeps its state bit-identical; a saturating one accepts it, holds
    /// the count and reports saturated quality.
    macro_rules! fill {
        ($checked:expr, $saturating:expr, |$state:ident| $count:expr, |$quality_state:ident| $quality:expr) => {{
            let mut checked = $checked;
            let mut saturating = $saturating;
            for step in 0..C::MAX.to_u64() {
                checked
                    .update(signal(step))
                    .expect("below the counter maximum");
                saturating
                    .update(signal(step))
                    .expect("below the counter maximum");
            }
            let full = checked;
            assert_eq!(checked.update(7), Err(Error::Overflow));
            assert_eq!(checked, full);
            {
                let $state = &checked;
                assert_eq!($count, C::MAX);
            }
            {
                let $quality_state = &checked;
                assert!(!$quality.is_saturated());
            }
            saturating.update(7).expect("saturates");
            {
                let $state = &saturating;
                assert_eq!($count, C::MAX);
            }
            {
                let $quality_state = &saturating;
                assert!($quality.is_saturated());
            }
        }};
    }

    fn every_family_fills_at_the_counter_maximum<C: CounterWord>() {
        fill!(
            Mean::<Checked, C>::new(),
            Mean::<Saturating, C>::new(),
            |state| C::nonzero_get(state.snapshot().expect("defined").samples),
            |state| state.snapshot().expect("defined").quality
        );
        fill!(
            Variance::<Checked, C>::new(),
            Variance::<Saturating, C>::new(),
            |state| C::nonzero_get(state.snapshot().expect("defined").samples),
            |state| state.snapshot().expect("defined").quality
        );
        fill!(
            Transient::<_, Checked, C>::new(transient_config()).expect("valid"),
            Transient::<_, Saturating, C>::new(transient_config()).expect("valid"),
            |state| C::nonzero_get(state.snapshot().expect("defined").samples),
            |state| state.snapshot().expect("defined").quality
        );
        fill!(
            SuccessiveDifference::<Checked, C, i16>::new(),
            SuccessiveDifference::<Saturating, C, i16>::new(),
            |state| state.snapshot().expect("defined").samples,
            |state| state.snapshot().expect("defined").quality
        );
        fill!(
            RunningMoments::<Checked, C, i16>::new(),
            RunningMoments::<Saturating, C, i16>::new(),
            |state| C::nonzero_get(state.snapshot().expect("defined").samples),
            |state| state.snapshot().expect("defined").quality
        );
        fill!(
            LagCorrelations::<2, Checked, C, i16>::new(),
            LagCorrelations::<2, Saturating, C, i16>::new(),
            // Lag one pairs every sample but the first.
            |state| state.snapshot()[0]
                .pairs
                .checked_add(C::ONE)
                .unwrap_or(C::MAX),
            |state| state.snapshot()[0].quality
        );
        fill!(
            retunable::<Checked, C>(),
            retunable::<Saturating, C>(),
            |state| state.snapshot().samples,
            |state| state.snapshot().quality
        );
        fill!(
            CentroidHistogram::<4, Checked, C, i16>::new(),
            CentroidHistogram::<4, Saturating, C, i16>::new(),
            |state| state.snapshot().samples,
            |state| state.snapshot().quality
        );

        // P² has no overflow policy: it always rejects the sample it cannot count.
        let mut estimator = P2Quantile::<C, i16>::new(median()).expect("valid");
        for step in 0..C::MAX.to_u64() {
            estimator
                .update(signal(step))
                .expect("below the counter maximum");
        }
        let full = estimator;
        assert_eq!(estimator.update(7), Err(Error::Overflow));
        assert_eq!(estimator, full);
        let snapshot = estimator.snapshot().expect("defined");
        assert_eq!(C::nonzero_get(snapshot.samples), C::MAX);
        assert_eq!(
            C::nonzero_get(snapshot.markers.expect("warmed up").positions[4]),
            C::MAX
        );
    }

    #[test]
    fn every_family_fills_at_the_u8_and_u16_maximum() {
        every_family_fills_at_the_counter_maximum::<u8>();
        every_family_fills_at_the_counter_maximum::<u16>();
    }

    /// `u8` overflows or saturates `samples` at 255 first; every counter word stops at `2^14`
    /// accepted samples under both policies.
    #[test]
    fn higher_moments_fill_at_the_u8_maximum_and_cap_wider_counts() {
        fn filled<C: CounterWord>() {
            fill!(
                HigherMoments::<Checked, C, i16>::new(),
                HigherMoments::<Saturating, C, i16>::new(),
                |state| C::nonzero_get(state.snapshot().expect("defined").samples),
                |state| state.snapshot().expect("defined").quality
            );
        }
        filled::<u8>();
        fn capped<C: CounterWord>() {
            let mut checked = HigherMoments::<Checked, C, i16>::new();
            let mut saturating = HigherMoments::<Saturating, C, i16>::new();
            for step in 0..u64::from(MAX_PROVEN_HIGHER_MOMENT_SAMPLES) {
                checked.update(signal(step)).expect("within the cap");
                saturating.update(signal(step)).expect("within the cap");
            }
            let full = (checked, saturating);
            assert_eq!(checked.update(7), Err(Error::CapacityExceeded));
            assert_eq!(saturating.update(7), Err(Error::CapacityExceeded));
            assert_eq!((checked, saturating), full);
            let snap = checked.snapshot().expect("defined");
            assert_eq!(
                C::nonzero_get(snap.samples).to_u64(),
                u64::from(MAX_PROVEN_HIGHER_MOMENT_SAMPLES)
            );
            assert!(!snap.quality.is_saturated());
        }
        // `u8` saturates `samples` at 255 yet still enforces `MAX_PROVEN_HIGHER_MOMENT_SAMPLES`.
        const { assert!(MAX_PROVEN_HIGHER_MOMENT_SAMPLES as u64 > u8::MAX as u64) };
        let mut sat_u8 = HigherMoments::<Saturating, u8, i16>::new();
        for step in 0..u64::from(MAX_PROVEN_HIGHER_MOMENT_SAMPLES) {
            sat_u8.update(signal(step)).expect("within the cap");
        }
        let full_u8 = sat_u8;
        assert_eq!(sat_u8.update(7), Err(Error::CapacityExceeded));
        assert_eq!(sat_u8, full_u8);
        assert_eq!(sat_u8.snapshot().expect("defined").samples.get(), u8::MAX);
        capped::<u16>();
        capped::<u32>();
        capped::<u64>();
    }

    /// Below the narrowest maximum every counter word gives the same result: the counts agree as
    /// numbers and every other field is equal.
    #[test]
    fn results_agree_across_counter_words() {
        const SAMPLES: u64 = 250;

        macro_rules! run {
            ($counter:ty) => {{
                type C = $counter;
                let mut mean = Mean::<Checked, C>::new();
                let mut variance = Variance::<Checked, C>::new();
                let mut transient =
                    Transient::<_, Checked, C>::new(transient_config()).expect("valid");
                let mut quantile = P2Quantile::<C, i16>::new(median()).expect("valid");
                let mut higher = HigherMoments::<Checked, C, i16>::new();
                let mut centroids = CentroidHistogram::<6, Checked, C, i16>::new();
                let mut histogram = retunable::<Checked, C>();
                let mut retuned = None;
                for step in 0..SAMPLES {
                    if step == SAMPLES / 2 {
                        retuned = Some(histogram.complete_epoch().expect("a non-empty epoch"));
                    }
                    let sample = signal(step);
                    mean.update(sample).expect("valid");
                    variance.update(sample).expect("valid");
                    transient.update(sample).expect("valid");
                    quantile.update(sample).expect("valid");
                    higher.update(sample).expect("valid");
                    centroids.update(sample).expect("valid");
                    histogram.update(sample).expect("valid");
                }
                let mean = mean.snapshot().expect("defined");
                let variance = variance.snapshot().expect("defined");
                let transient = transient.snapshot().expect("defined");
                let quantile = quantile.snapshot().expect("defined");
                let higher = higher.snapshot().expect("defined");
                let centroids = centroids.snapshot();
                let histogram = histogram.snapshot();
                let retuned = retuned.expect("completed halfway");
                assert!(retuned.bounds_changed);
                let completed = retuned.completed;
                let mut counts = vec![
                    mean.samples.get().to_u64(),
                    variance.samples.get().to_u64(),
                    transient.samples.get().to_u64(),
                    transient.transient_events.to_u64(),
                    transient.current_run.to_u64(),
                    transient.longest_run.to_u64(),
                    quantile.samples.get().to_u64(),
                    higher.samples.get().to_u64(),
                    centroids.samples.to_u64(),
                    histogram.samples.to_u64(),
                    histogram.below.to_u64(),
                    histogram.above.to_u64(),
                ];
                let quantile_markers = quantile.markers.expect("warmed up");
                counts.extend(quantile_markers.positions.map(|pos| pos.get().to_u64()));
                let occupied = (0..centroids.occupied).map(|index| {
                    centroids
                        .centroid(index)
                        .expect("unsaturated")
                        .expect("occupied")
                });
                counts.extend(
                    occupied
                        .clone()
                        .map(|centroid| centroid.count.get().to_u64()),
                );
                counts.extend(histogram.counts.map(|count| count.to_u64()));
                counts.extend([
                    completed.samples.get().to_u64(),
                    completed.below.to_u64(),
                    completed.above.to_u64(),
                ]);
                counts.extend(completed.counts.map(|count| count.to_u64()));
                let mode = histogram.mode.expect("non-empty");
                counts.push(mode.count.get().to_u64());
                let fields = (
                    (mean.mean_q, mean.quality),
                    (variance.mean_q, variance.variance_q, variance.quality),
                    (
                        transient.mean_q,
                        transient.deviation_q,
                        transient.residual_q,
                        transient.threshold_q,
                        transient.active,
                        transient.quality,
                    ),
                    (
                        quantile.estimate_q16,
                        quantile_markers.heights_q16,
                        quantile.fractional_bits,
                        quantile.quality,
                    ),
                    (
                        higher.sum,
                        higher.sum_of_squares,
                        higher.sum_of_cubes,
                        higher.sum_of_fourth_powers,
                        higher.skewness_q16,
                        higher.excess_kurtosis_q16,
                        higher.quality,
                    ),
                    (
                        centroids.occupied,
                        occupied
                            .map(|centroid| centroid.center_q16)
                            .collect::<Vec<_>>(),
                        centroids.minimum,
                        centroids.maximum,
                        centroids.quality,
                    ),
                    (
                        histogram.epoch,
                        histogram.bounds,
                        histogram.observed,
                        mode.bin,
                        histogram.quality,
                    ),
                    (
                        completed.epoch,
                        completed.bounds,
                        completed.observed,
                        completed.quality,
                        retuned.next_bounds,
                        retuned.next_epoch,
                    ),
                );
                (counts, fields)
            }};
        }

        macro_rules! run_accumulators {
            ($counter:ty) => {{
                type C = $counter;
                let mut difference = SuccessiveDifference::<Checked, C, i16>::new();
                let mut moments = RunningMoments::<Checked, C, i16>::new();
                let mut lags = LagCorrelations::<3, Checked, C, i16>::new();
                for step in 0..SAMPLES {
                    let sample = signal(step);
                    difference.update(sample).expect("valid");
                    moments.update(sample).expect("valid");
                    lags.update(sample).expect("valid");
                }
                let difference = difference.snapshot().expect("defined");
                let moments = moments.snapshot().expect("defined");
                let lags = lags.snapshot();
                let mut counts = vec![
                    difference.samples.to_u64(),
                    difference.differences.to_u64(),
                    moments.samples.get().to_u64(),
                ];
                counts.extend(lags.iter().map(|lag| lag.pairs.to_u64()));
                let fields = (
                    (
                        difference.absolute_sum,
                        difference.first_sample,
                        difference.last_sample,
                        difference.mean_absolute(),
                        difference.quality,
                    ),
                    (
                        moments.sum,
                        moments.sum_of_squares,
                        moments.mean(),
                        moments.population_variance(),
                        moments.quality,
                    ),
                    lags.map(|lag| {
                        (
                            lag.older_sum,
                            lag.newer_sum,
                            lag.older_sum_of_squares,
                            lag.newer_sum_of_squares,
                            lag.product_sum,
                            lag.correlation_q30,
                            lag.quality,
                        )
                    }),
                );
                (counts, fields)
            }};
        }

        let narrow = run!(u8);
        assert_eq!(narrow.0[0], SAMPLES);
        assert_eq!(run!(u16), narrow);
        assert_eq!(run!(u32), narrow);
        assert_eq!(run!(u64), narrow);
        let narrow = run_accumulators!(u8);
        assert_eq!(narrow.0[0], SAMPLES);
        assert_eq!(run_accumulators!(u16), narrow);
        assert_eq!(run_accumulators!(u32), narrow);
    }

    /// A narrower counter never takes more state. Whether it takes less depends on the target's
    /// alignment: a family whose counts fit in the padding after its 8-byte sums keeps its size
    /// where `i64` is 8-byte aligned, as on this host and on Cortex-M, and shrinks where it is
    /// byte-aligned, as on AVR. The families with several counts shrink here too.
    #[test]
    fn narrower_counters_never_take_more_state() {
        macro_rules! sizes {
            ($family:ident) => {
                [
                    size_of::<$family<u8>>(),
                    size_of::<$family<u16>>(),
                    size_of::<$family<u32>>(),
                    size_of::<$family<u64>>(),
                ]
            };
        }
        type MeanAt<C> = Mean<Checked, C>;
        type VarianceAt<C> = Variance<Checked, C>;
        type TransientAt<C> = Transient<Directional<Either>, Checked, C>;
        type DifferenceAt<C> = SuccessiveDifference<Checked, C, i16>;
        type MomentsAt<C> = RunningMoments<Checked, C, i16>;
        type HigherAt<C> = HigherMoments<Checked, C, i16>;
        type LagsAt<C> = LagCorrelations<2, Checked, C, i16>;
        type QuantileAt<C> = P2Quantile<C, i16>;
        type CentroidsAt<C> = CentroidHistogram<8, Checked, C, i16>;
        type RetunableAt<C> = Retunable<Checked, C>;
        for bytes in [
            sizes!(MeanAt),
            sizes!(VarianceAt),
            sizes!(TransientAt),
            sizes!(HigherAt),
            sizes!(QuantileAt),
            sizes!(CentroidsAt),
            sizes!(RetunableAt),
        ] {
            assert!(
                bytes[0] <= bytes[1] && bytes[1] <= bytes[2] && bytes[2] <= bytes[3],
                "{bytes:?}"
            );
        }
        // The accumulator families hold every count but `u64`.
        for [narrow, middle, wide] in [
            [
                size_of::<DifferenceAt<u8>>(),
                size_of::<DifferenceAt<u16>>(),
                size_of::<DifferenceAt<u32>>(),
            ],
            [
                size_of::<MomentsAt<u8>>(),
                size_of::<MomentsAt<u16>>(),
                size_of::<MomentsAt<u32>>(),
            ],
            [
                size_of::<LagsAt<u8>>(),
                size_of::<LagsAt<u16>>(),
                size_of::<LagsAt<u32>>(),
            ],
        ] {
            assert!(narrow <= middle && middle <= wide);
        }
        // Four counts in the transient detector and six in P². The difference's one count fits in
        // the padding of its `u64` sum.
        assert!(size_of::<TransientAt<u8>>() < size_of::<TransientAt<u32>>());
        assert!(size_of::<TransientAt<u32>>() < size_of::<TransientAt<u64>>());
        assert!(size_of::<QuantileAt<u8>>() < size_of::<QuantileAt<u16>>());
        assert!(size_of::<QuantileAt<u16>>() < size_of::<QuantileAt<u32>>());
        assert!(size_of::<QuantileAt<u32>>() < size_of::<QuantileAt<u64>>());
        // The retunable and centroid histograms hold a count per slot plus sample/overflow
        // counters.
        assert!(size_of::<RetunableAt<u8>>() < size_of::<RetunableAt<u16>>());
        assert!(size_of::<RetunableAt<u16>>() < size_of::<RetunableAt<u32>>());
        assert!(size_of::<RetunableAt<u32>>() < size_of::<RetunableAt<u64>>());
        assert!(size_of::<CentroidsAt<u8>>() < size_of::<CentroidsAt<u16>>());
        assert!(size_of::<CentroidsAt<u16>>() < size_of::<CentroidsAt<u32>>());
        assert!(size_of::<CentroidsAt<u32>>() < size_of::<CentroidsAt<u64>>());
        // The single count of the mean and the raw moments sits in alignment padding here.
        if core::mem::align_of::<i64>() == 8 {
            assert_eq!(size_of::<MeanAt<u8>>(), size_of::<MeanAt<u32>>());
            assert_eq!(size_of::<MomentsAt<u8>>(), size_of::<MomentsAt<u32>>());
        }
    }

    /// The warm-up must be reachable: a counter that saturated below `minimum_samples` would hold
    /// the detector in warm-up forever, so a warm-up above `C::MAX` is a configuration error.
    #[test]
    fn the_transient_warm_up_fits_the_counter() {
        let warm_up = |samples| TransientConfig::new(samples, 256).expect("valid");
        assert!(Transient::<_, Saturating, u8>::new(warm_up(255)).is_ok());
        assert_eq!(
            Transient::<_, Saturating, u8>::new(warm_up(256)),
            Err(Error::InvalidConfiguration)
        );
        assert!(Transient::<_, Checked, u16>::new(warm_up(65_535)).is_ok());
        assert_eq!(
            Transient::<_, Checked, u16>::new(warm_up(65_536)),
            Err(Error::InvalidConfiguration)
        );
        assert!(Transient::<_, Checked, u32>::new(warm_up(u32::MAX)).is_ok());
    }

    /// A zero-bit word or counter is rejected rather than treated as a full-width one.
    #[test]
    fn the_validators_reject_zero_bits() {
        assert!(!successive_difference_holds(0, 8));
        assert!(!successive_difference_holds(16, 0));
        assert!(successive_difference_holds(16, 32));
        assert!(successive_difference_holds(1, 1));
        assert!(!raw_moments_hold::<i16>(0));
        assert!(raw_moments_hold::<i16>(1));
        assert!(!lag_correlations_hold::<i16>(0));
        assert!(lag_correlations_hold::<i16>(1));
    }
}

/// The feature bank keeps its interval and quantile counts in its distribution's counter word.
mod feature_bank {
    use super::size_of;
    use core::num::NonZeroU32;
    use krabilorean::Error;
    use krabilorean::distribution::{BucketView, ValueBounds};
    use krabilorean::feature_bank::derived::TailOutlierThresholds;
    use krabilorean::feature_bank::distribution::{NoDistribution, PowerOfTwoHistogram};
    use krabilorean::feature_bank::periodicity::{NoPeriodicity, Periodicity};
    use krabilorean::feature_bank::quantile::{NoQuantiles, Quantiles};
    use krabilorean::feature_bank::runtime::{
        ActiveIntervalPolicy, ChannelConfig, FeatureBank, FeatureFrameHeader,
    };
    use krabilorean::policy::{Checked, CounterWord};
    use krabilorean::profiles::{CoreMergeProfile, core_merge_profile};

    type Profile = CoreMergeProfile<Checked, i16>;
    type Bank<'a, C> = FeatureBank<
        'a,
        Profile,
        PowerOfTwoHistogram<8, C, i16>,
        1,
        16,
        2,
        2,
        1,
        Quantiles<16>,
        Periodicity<2, 7>,
        i16,
    >;

    fn config(interval_every: u32) -> ChannelConfig<2, 1, i16> {
        ChannelConfig {
            channel_id: 1,
            horizons: [8, 16],
            frame_every: const { NonZeroU32::new(1).unwrap() },
            interval_every: NonZeroU32::new(interval_every).unwrap(),
            rolling_every: const { NonZeroU32::new(1).unwrap() },
            periodicity_every: const { NonZeroU32::new(1).unwrap() },
            rolling_threshold: 0,
            selected_lags: [1],
            tail_outliers: TailOutlierThresholds::new(-2000, -500, 500, 2000).unwrap(),
        }
    }

    fn bank<C: CounterWord + 'static>(
        storage: &mut [[i16; 16]; 1],
        interval_every: u32,
    ) -> Result<Bank<'_, C>, Error> {
        Bank::<C>::new(
            storage,
            [core_merge_profile()],
            PowerOfTwoHistogram::<8, C, i16>::new(),
            [config(interval_every)],
        )
    }

    fn signal(step: u32) -> i16 {
        ((step.wrapping_mul(7919) & 0x0fff) as i16) - 2048
    }

    /// One frame's header with its counter-word fields widened to `u64`: the cumulative quantile
    /// sample count and buckets, then the active interval's samples and the completed intervals.
    type Frame = (
        FeatureFrameHeader,
        u64,
        Vec<(ValueBounds<i16>, u64)>,
        u64,
        usize,
    );

    fn drive<C: CounterWord + 'static>(bank: &mut Bank<'_, C>, steps: u32) -> Vec<Frame> {
        (0..steps)
            .map(|step| {
                let frame = bank.update(0, signal(step)).unwrap().unwrap();
                let quantile = frame.cumulative_quantile();
                let buckets = (0..quantile.bucket_slots())
                    .map(|index| {
                        let bucket = quantile.bucket(index).unwrap();
                        (bucket.values, bucket.count.to_u64())
                    })
                    .collect();
                let intervals = frame.intervals().status();
                (
                    frame.header(),
                    quantile.samples().to_u64(),
                    buckets,
                    intervals.active_samples.to_u64(),
                    intervals.completed_intervals,
                )
            })
            .collect()
    }

    #[test]
    fn a_u8_bank_rejects_an_interval_it_cannot_count() {
        let mut storage = [[0_i16; 16]; 1];
        assert!(matches!(
            bank::<u8>(&mut storage, 256),
            Err(Error::InvalidConfiguration)
        ));
        let mut bank = bank::<u8>(&mut storage, 255).unwrap();
        for step in 0..3 {
            bank.update(0, signal(step)).unwrap();
        }
        let revision = bank.revision();
        assert_eq!(
            bank.reconfigure(0, config(256), ActiveIntervalPolicy::Reset),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(bank.revision(), revision);
        let changed = bank
            .reconfigure(0, config(200), ActiveIntervalPolicy::Reset)
            .unwrap();
        assert_eq!(changed.discarded_active_samples, 3_u8);
    }

    #[test]
    fn a_u8_bank_needs_a_capacity_it_can_count() {
        type Wide<'a> = FeatureBank<
            'a,
            Profile,
            NoDistribution<u8>,
            1,
            256,
            1,
            1,
            0,
            NoQuantiles,
            NoPeriodicity,
            i16,
        >;
        let mut storage = [[0_i16; 256]; 1];
        let config = ChannelConfig {
            channel_id: 1,
            horizons: [256],
            frame_every: const { NonZeroU32::new(1).unwrap() },
            interval_every: const { NonZeroU32::new(4).unwrap() },
            rolling_every: const { NonZeroU32::new(1).unwrap() },
            periodicity_every: const { NonZeroU32::new(1).unwrap() },
            rolling_threshold: 0,
            selected_lags: [],
            tail_outliers: TailOutlierThresholds::new(-2, -1, 1, 2).unwrap(),
        };
        assert!(matches!(
            Wide::new(
                &mut storage,
                [core_merge_profile()],
                NoDistribution::new(),
                [config]
            ),
            Err(Error::InvalidConfiguration)
        ));
    }

    /// Up to the `u8` maximum every counter word gives the same frames; the `u8` bank then
    /// rejects the next sample with its state unchanged while wider banks go on.
    #[test]
    fn a_u8_bank_overflows_with_its_state_unchanged_and_agrees_with_wider_words_before() {
        let mut storages = [[[0_i16; 16]; 1]; 4];
        let [s8, s16, s32, s64] = &mut storages;
        let mut narrow = bank::<u8>(s8, 10).unwrap();
        let mut b16 = bank::<u16>(s16, 10).unwrap();
        let mut b32 = bank::<u32>(s32, 10).unwrap();
        let mut b64 = bank::<u64>(s64, 10).unwrap();
        let reference = drive(&mut b32, 255);
        assert_eq!(drive(&mut narrow, 255), reference);
        assert_eq!(drive(&mut b16, 255), reference);
        assert_eq!(drive(&mut b64, 255), reference);

        let status = narrow.channel_status(0).unwrap();
        let revision = narrow.revision();
        assert_eq!(narrow.update(0, 7).map(|_| ()), Err(Error::Overflow));
        assert_eq!(narrow.channel_status(0).unwrap(), status);
        assert_eq!(narrow.revision(), revision);
        assert!(b16.update(0, 7).is_ok());
        assert!(b32.update(0, 7).is_ok());
        assert!(b64.update(0, 7).is_ok());
    }

    #[test]
    fn narrower_counters_take_less_state() {
        let bytes = [
            size_of::<Bank<'static, u8>>(),
            size_of::<Bank<'static, u16>>(),
            size_of::<Bank<'static, u32>>(),
            size_of::<Bank<'static, u64>>(),
        ];
        assert!(
            bytes[0] < bytes[1] && bytes[1] < bytes[2] && bytes[2] < bytes[3],
            "{bytes:?}"
        );
    }
}

/// The rolling distributions and the rolling engines' accepted-sample count.
mod rolling {
    use super::size_of;
    use krabilorean::distribution::BucketView;
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::policy::{Checked, CounterWord, Saturating};
    use krabilorean::rolling::distribution::{
        RollingExactCategorical, RollingLinearHistogram, RollingPowerOfTwoHistogram,
        rolling_counter_holds,
    };
    use krabilorean::rolling::{
        DeferredRolling, DeferredWorkspace, EagerRolling, categorical_rolling_profile,
        linear_rolling_profile, power_of_two_rolling_profile, scalar_rolling_profile,
    };
    use krabilorean::{Error, Quality};

    /// A four-step cycle over three distinct levels, raised by one every ninth step. The
    /// categorical check subtracts that bump, leaving three keys, which fit the four-slot table.
    fn signal(step: usize) -> i16 {
        [-300, 7, 7, 1200][step % 4] + i16::from(step.is_multiple_of(9))
    }

    #[test]
    fn the_capacity_must_fit_the_counter() {
        assert!(rolling_counter_holds(8, 255));
        assert!(!rolling_counter_holds(8, 256));
        assert!(rolling_counter_holds(16, 65_535));
        assert!(!rolling_counter_holds(16, 65_536));
        assert!(rolling_counter_holds(32, 1 << 20));
        assert!(rolling_counter_holds(64, usize::MAX));
        // Without a distribution there is nothing to count.
        assert!(rolling_counter_holds(0, usize::MAX));
    }

    /// A full 255-sample `u8` window counts exactly, and every bucket equals the wider engines'.
    #[test]
    fn a_full_u8_window_counts_exactly() {
        fn linear<C: CounterWord>() -> (Vec<u64>, u64) {
            let bounds = HistogramBounds::new(-100, 100).expect("bounds");
            let profile = linear_rolling_profile::<4, 1, C, i16>(0, bounds, [1]).expect("valid");
            let mut ring = [0_i16; 255];
            let mut engine =
                EagerRolling::<_, _, _, _, Checked, u64, _>::new(&mut ring, [16, 255], profile)
                    .expect("valid");
            for step in 0..300 {
                engine.update(signal(step)).expect("update");
            }
            let snapshot = engine.snapshot();
            let full = snapshot.horizon(1).expect("cached").distribution;
            let buckets = (0..full.bucket_slots())
                .map(|index| full.bucket(index).expect("bucket").count.to_u64())
                .collect();
            (buckets, full.samples().to_u64())
        }
        let narrow = linear::<u8>();
        assert_eq!(narrow.1, 255);
        assert_eq!(narrow, linear::<u16>());
        assert_eq!(narrow, linear::<u32>());
        assert_eq!(narrow, linear::<u64>());

        fn power<C: CounterWord>() -> Vec<u64> {
            let profile = power_of_two_rolling_profile::<8, 1, C, i16>(0, [1]).expect("valid");
            let mut ring = [0_i16; 255];
            let mut engine =
                DeferredRolling::<_, _, _, _, Checked, u64, _>::new(&mut ring, [255], profile)
                    .expect("valid");
            for step in 0..255 {
                engine.update(signal(step)).expect("update");
            }
            let mut workspace = DeferredWorkspace::new(&profile);
            let result = engine.evaluate(0, &mut workspace).expect("evaluate");
            let distribution = result.distribution;
            (0..distribution.bucket_slots())
                .map(|index| distribution.bucket(index).expect("bucket").count.to_u64())
                .collect()
        }
        let narrow = power::<u8>();
        assert_eq!(narrow.iter().sum::<u64>(), 255);
        assert_eq!(narrow, power::<u16>());
        assert_eq!(narrow, power::<u32>());
        assert_eq!(narrow, power::<u64>());

        fn categories<C: CounterWord>() -> Vec<(i16, u64)> {
            let profile = categorical_rolling_profile::<4, 1, C, i16>(0, [1]).expect("valid");
            let mut ring = [0_i16; 255];
            let mut engine =
                EagerRolling::<_, _, _, _, Checked, u64, _>::new(&mut ring, [255], profile)
                    .expect("valid");
            for step in 0..255 {
                engine
                    .update(signal(step) - i16::from(step.is_multiple_of(9)))
                    .expect("update");
            }
            let snapshot = engine.snapshot();
            let distribution = snapshot.horizon(0).expect("cached").distribution;
            (0..distribution.occupied)
                .map(|index| {
                    let category = distribution.category(index).expect("occupied");
                    (category.value, C::nonzero_get(category.count).to_u64())
                })
                .collect()
        }
        let narrow = categories::<u8>();
        assert_eq!(narrow.iter().map(|(_, count)| count).sum::<u64>(), 255);
        assert_eq!(narrow, categories::<u16>());
        assert_eq!(narrow, categories::<u32>());
        assert_eq!(narrow, categories::<u64>());
    }

    #[test]
    fn the_descriptor_names_the_counter() {
        fn bits<C: CounterWord>() -> u32 {
            let bounds = HistogramBounds::new(-100, 100).expect("bounds");
            let profile = linear_rolling_profile::<4, 1, C, i16>(0, bounds, [1]).expect("valid");
            let mut ring = [0_i16; 32];
            EagerRolling::<_, _, _, _, Checked, u64, _>::new(&mut ring, [32], profile)
                .expect("valid")
                .descriptor()
                .distribution_counter_bits
        }
        assert_eq!(
            [bits::<u8>(), bits::<u16>(), bits::<u32>(), bits::<u64>()],
            [8, 16, 32, 64]
        );

        let profile = scalar_rolling_profile(0, [1]).expect("valid");
        let mut ring = [0_i16; 32];
        let engine = DeferredRolling::<_, _, _, _, Checked, u64, _>::new(&mut ring, [32], profile)
            .expect("valid");
        assert_eq!(engine.descriptor().distribution_counter_bits, 0);
    }

    #[test]
    fn narrower_counters_take_less_state() {
        macro_rules! sizes {
            ($dist:ident < $($argument:tt),* >) => {
                [
                    size_of::<DeferredWorkspace<$dist<$($argument,)* u8, i16>, 0, i16>>(),
                    size_of::<DeferredWorkspace<$dist<$($argument,)* u16, i16>, 0, i16>>(),
                    size_of::<DeferredWorkspace<$dist<$($argument,)* u32, i16>, 0, i16>>(),
                    size_of::<DeferredWorkspace<$dist<$($argument,)* u64, i16>, 0, i16>>(),
                ]
            };
        }
        for [u8_bytes, u16_bytes, u32_bytes, u64_bytes] in [
            sizes!(RollingLinearHistogram<8>),
            sizes!(RollingPowerOfTwoHistogram<8>),
            sizes!(RollingExactCategorical<4>),
        ] {
            assert!(u8_bytes <= u16_bytes && u16_bytes <= u32_bytes && u32_bytes <= u64_bytes);
            assert!(u8_bytes < u64_bytes);
        }
    }

    /// The engine's accepted-sample count is its own counter word: under `Checked` a `u8` engine
    /// rejects the 256th sample with its state unchanged.
    #[test]
    fn a_u8_samples_seen_overflows_with_the_engine_unchanged() {
        let profile = power_of_two_rolling_profile::<8, 1, u32, i16>(0, [1]).expect("valid");
        let mut ring = [0_i16; 16];
        let mut engine =
            EagerRolling::<_, _, _, _, Checked, u8, _>::new(&mut ring, [4, 16], profile)
                .expect("valid");
        for step in 0..255 {
            engine.update(signal(step)).expect("update");
        }
        let status = engine.status();
        assert_eq!(status.samples_seen, u8::MAX);
        let cached = engine.snapshot().horizon(1).expect("cached").scalars;
        assert_eq!(engine.update(7), Err(Error::Overflow));
        assert_eq!(engine.status(), status);
        assert_eq!(
            engine.snapshot().horizon(1).expect("cached").scalars,
            cached
        );
        engine.reset().expect("reset");
        assert_eq!(engine.status().samples_seen, 0);
        engine.update(7).expect("a reset engine counts again");
    }

    /// Under `Saturating` a `u8` engine keeps running past 255 samples: the count stops, the status
    /// says so, and every horizon result equals the `u64` engine's.
    #[test]
    fn a_saturated_u8_samples_seen_keeps_exact_results() {
        let profile = power_of_two_rolling_profile::<8, 1, u32, i16>(0, [1]).expect("valid");
        let mut narrow_ring = [0_i16; 16];
        let mut wide_ring = [0_i16; 16];
        let mut narrow = DeferredRolling::<_, _, _, _, Saturating, u8, _>::new(
            &mut narrow_ring,
            [4, 16],
            profile,
        )
        .expect("valid");
        let mut wide =
            DeferredRolling::<_, _, _, _, Checked, u64, _>::new(&mut wide_ring, [4, 16], profile)
                .expect("valid");
        let mut narrow_work = DeferredWorkspace::new(&profile);
        let mut wide_work = DeferredWorkspace::new(&profile);
        for step in 0..300 {
            narrow.update(signal(step)).expect("update");
            wide.update(signal(step)).expect("update");
            for horizon in 0..2 {
                let a = narrow
                    .evaluate(horizon, &mut narrow_work)
                    .expect("evaluate");
                let (a_scalars, a_samples) = (a.scalars, a.distribution.samples());
                let b = wide.evaluate(horizon, &mut wide_work).expect("evaluate");
                assert_eq!(
                    (a_scalars, a_samples),
                    (b.scalars, b.distribution.samples())
                );
            }
        }
        let (narrow, wide) = (narrow.status(), wide.status());
        assert_eq!(narrow.samples_seen, u8::MAX);
        assert_eq!(narrow.quality, Quality::Saturated);
        assert_eq!(wide.samples_seen, 300);
        assert_eq!(wide.quality, Quality::Complete);
        assert_eq!(narrow.retained_samples, wide.retained_samples);
    }

    #[test]
    fn the_descriptor_names_both_counters() {
        let profile = power_of_two_rolling_profile::<8, 1, u16, i16>(0, [1]).expect("valid");
        let mut ring = [0_i16; 16];
        let engine = DeferredRolling::<_, _, _, _, Checked, u8, _>::new(&mut ring, [16], profile)
            .expect("valid");
        let descriptor = engine.descriptor();
        assert_eq!(
            (
                descriptor.distribution_counter_bits,
                descriptor.samples_seen_counter_bits
            ),
            (16, 8)
        );
    }

    #[test]
    fn a_narrower_samples_seen_takes_less_state() {
        type Engine<'a, C> =
            EagerRolling<'a, 16, 2, RollingPowerOfTwoHistogram<8, u32, i16>, 1, Checked, C, i16>;
        let bytes = [
            size_of::<Engine<'static, u8>>(),
            size_of::<Engine<'static, u16>>(),
            size_of::<Engine<'static, u32>>(),
            size_of::<Engine<'static, u64>>(),
        ];
        assert!(
            bytes[0] <= bytes[1] && bytes[1] <= bytes[2] && bytes[2] <= bytes[3],
            "{bytes:?}"
        );
        assert!(bytes[0] < bytes[3], "{bytes:?}");
    }
}

/// Ordinal drift's descriptor id. Its overflow, saturation and state size are tested inside
/// `online::ordinal_drift`.
mod ordinal_drift {
    use krabilorean::metadata::adaptive_ordinal_drift;
    use krabilorean::online::OrdinalDrift;
    use krabilorean::policy::Checked;

    #[test]
    fn the_descriptor_names_the_counter() {
        macro_rules! ids {
            ($counter:ty, $suffix:literal) => {
                assert_eq!(
                    adaptive_ordinal_drift::<$counter>(16).id,
                    concat!(
                        "org.krabilorean/online/recent-ordinal-drift/signed-ratio-",
                        $suffix,
                        "/v1"
                    )
                );
                assert_eq!(
                    OrdinalDrift::<4, 16, Checked, $counter, i16>::new().descriptor(),
                    adaptive_ordinal_drift::<$counter>(16)
                );
            };
        }
        ids!(u8, "u8");
        ids!(u16, "u16");
        ids!(u32, "u32");
        ids!(u64, "u64");
    }
}
