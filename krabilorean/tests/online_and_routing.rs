//! Online statistics, routing containers (`Banded`, `Stratified`), `IntervalHistory`, presets,
//! const sources, saturation, and adaptive planning checked against independent `i128` and map
//! models.

mod common;

mod activity {
    use krabilorean::Quality;
    use krabilorean::metadata::{
        ONLINE_POPULATION_VARIANCE, ONLINE_THRESHOLD_CROSSINGS, ONLINE_THRESHOLD_RUNS,
    };
    use krabilorean::online::OnlineBuilder;
    use krabilorean::policy::Checked;

    const CORPUS: &[&[i16]] = &[
        &[0],
        &[0, 0, 0, 0],
        &[-3, -2, -1, 0, 1, 2, 3],
        &[3, 2, 1, 0, -1, -2, -3],
        &[-10, 10, -10, 10, -10],
        &[i16::MIN, i16::MAX, i16::MIN, i16::MAX],
        &[-1, 0, 1, 0, -1, 1, 2, 0],
    ];

    #[test]
    fn cumulative_activity_matches_independent_batch_oracles_after_every_sample() {
        for samples in CORPUS {
            let mut online = OnlineBuilder::<i16>::new()
                .moments::<Checked, u32>()
                .threshold_crossings::<Checked, u32>(0)
                .threshold_runs::<Checked, u32>(0)
                .build();
            for end in 1..=samples.len() {
                online
                    .update(samples[end - 1])
                    .expect("complete i16 cumulative state is representable");
                let snapshot = online.snapshot();
                let moments = snapshot.moments.expect("defined");
                let crossings = snapshot.crossings.expect("defined");
                let runs = snapshot.runs.expect("defined");
                let prefix = &samples[..end];

                let count = prefix.len() as u128;
                let sum: i128 = prefix.iter().map(|value| i128::from(*value)).sum();
                let sum_squares: u128 = prefix
                    .iter()
                    .map(|value| {
                        let widened = i128::from(*value);
                        u128::try_from(widened * widened).expect("nonnegative")
                    })
                    .sum();
                let variance = moments.population_variance().expect("complete moments");
                assert_eq!(
                    variance.numerator,
                    count * sum_squares - sum.unsigned_abs() * sum.unsigned_abs(),
                    "prefix={prefix:?}"
                );
                assert_eq!(
                    variance.denominator.get(),
                    (prefix.len() * prefix.len()) as u64
                );

                let mut expected_crossings = 0_u32;
                for pair in prefix.windows(2) {
                    if (pair[0] >= 0) != (pair[1] >= 0) {
                        expected_crossings += 1;
                    }
                }
                assert_eq!(crossings.crossings, expected_crossings, "prefix={prefix:?}");
                assert_eq!(crossings.rising + crossings.falling, expected_crossings);

                let mut current = 0_u32;
                let mut longest = 0_u32;
                for sample in prefix {
                    if *sample > 0 {
                        current += 1;
                        longest = longest.max(current);
                    } else {
                        current = 0;
                    }
                }
                assert_eq!(runs.current_run, current, "prefix={prefix:?}");
                assert_eq!(runs.longest_run, longest, "prefix={prefix:?}");
                assert_eq!(runs.quality, Quality::Complete);
            }
        }
    }

    #[test]
    fn threshold_ties_and_reset_semantics_are_explicit() {
        let mut online = OnlineBuilder::<i16>::new()
            .moments::<Checked, u32>()
            .threshold_crossings::<Checked, u32>(5)
            .threshold_runs::<Checked, u32>(5)
            .build();
        for sample in [4, 5, 6, 5, 4] {
            online.update(sample).expect("representable");
        }
        let snapshot = online.snapshot();
        let crossings = snapshot.crossings.expect("defined");
        let runs = snapshot.runs.expect("defined");
        assert_eq!(crossings.crossings, 2);
        assert_eq!(crossings.rising, 1);
        assert_eq!(crossings.falling, 1);
        assert_eq!(runs.longest_run, 1);
        assert_eq!(runs.current_run, 0);

        online.reset();
        let reset = online.snapshot();
        assert_eq!(reset.moments, None);
        assert_eq!(reset.crossings, None);
        assert_eq!(reset.runs, None);
    }

    #[test]
    fn selections_change_layout_and_metadata_contracts_are_present() {
        let empty = OnlineBuilder::<i16>::new().build();
        let crossings = OnlineBuilder::<i16>::new()
            .threshold_crossings::<Checked, u32>(0)
            .build();
        let runs = OnlineBuilder::<i16>::new()
            .threshold_runs::<Checked, u32>(0)
            .build();
        assert_eq!(core::mem::size_of_val(&empty), 0);
        assert!(core::mem::size_of_val(&crossings) > 0);
        assert!(core::mem::size_of_val(&runs) > 0);
        assert_eq!(ONLINE_POPULATION_VARIANCE.minimum_samples, 1);
        assert_eq!(ONLINE_THRESHOLD_CROSSINGS.minimum_samples, 2);
        assert_eq!(ONLINE_THRESHOLD_RUNS.minimum_samples, 1);
    }
}

mod adaptive_estimators {

    use krabilorean::Error;
    use krabilorean::arithmetic::NearestTiesAway;
    use krabilorean::online::{
        EwVariance, HigherMoments, LagCorrelations, OrdinalDrift, TransientConfig,
        TransientIndicator,
    };
    use krabilorean::policy::Checked;

    #[test]
    fn bounded_lag_sufficient_state_matches_raw_pairs_and_every_partition() {
        let values = [7, -2, 7, 11, -9, 0, 4, 4, -20];
        let mut whole = LagCorrelations::<4, Checked, u32, i16>::new();
        for value in values {
            whole.update(value).expect("lag update");
        }
        let expected = whole.snapshot();
        for lag in 1..=4 {
            let pairs = &expected[lag - 1];
            assert_eq!(pairs.pairs as usize, values.len() - lag);
            assert_eq!(
                pairs.product_sum,
                values[..values.len() - lag]
                    .iter()
                    .zip(&values[lag..])
                    .map(|(&a, &b)| i64::from(a) * i64::from(b))
                    .sum::<i64>()
            );
            let older = &values[..values.len() - lag];
            let newer = &values[lag..];
            let older_mean =
                older.iter().map(|&value| f64::from(value)).sum::<f64>() / older.len() as f64;
            let newer_mean =
                newer.iter().map(|&value| f64::from(value)).sum::<f64>() / newer.len() as f64;
            let covariance = older
                .iter()
                .zip(newer)
                .map(|(&a, &b)| (f64::from(a) - older_mean) * (f64::from(b) - newer_mean))
                .sum::<f64>();
            let older_energy = older
                .iter()
                .map(|&value| (f64::from(value) - older_mean).powi(2))
                .sum::<f64>();
            let newer_energy = newer
                .iter()
                .map(|&value| (f64::from(value) - newer_mean).powi(2))
                .sum::<f64>();
            let oracle = covariance / (older_energy * newer_energy).sqrt();
            let actual =
                f64::from(pairs.correlation_q30.expect("varied pairs")) / f64::from(1_u32 << 30);
            assert!(
                (actual - oracle).abs() < 0.000_001,
                "lag {lag}: {actual} vs {oracle}"
            );
        }
        for split in 0..=values.len() {
            let mut left = LagCorrelations::<4, Checked, u32, i16>::new();
            let mut right = LagCorrelations::<4, Checked, u32, i16>::new();
            for &value in &values[..split] {
                left.update(value).expect("left");
            }
            for &value in &values[split..] {
                right.update(value).expect("right");
            }
            left.merge(&right).expect("merge");
            assert_eq!(left.snapshot(), expected, "split {split}");
        }
    }

    #[test]
    fn weighted_recent_and_transient_histories_remain_distinct() {
        let mut variance = EwVariance::<2, 16, NearestTiesAway, Checked, u32, i16>::new();
        let mut ordinal = OrdinalDrift::<3, 5, Checked, u32, i16>::new();
        let config = TransientConfig::new(3, 512).expect("two-times surprise");
        let mut transient =
            TransientIndicator::<2, 16, _, NearestTiesAway, Checked, u32, i16>::new(config)
                .expect("valid");
        for value in [0, 0, 0, 0, 16, 16, 16] {
            variance.update(value).expect("variance");
            ordinal.update(value).expect("ordinal");
            transient.update(value).expect("transient");
        }
        let variance = variance.snapshot().expect("initialized");
        assert_eq!(variance.alpha_shift, 2);
        assert!(variance.variance_q > 0);
        let ordinal = ordinal.snapshot();
        assert_eq!(ordinal.short.samples, 3);
        assert_eq!(ordinal.long.samples, 5);
        assert_eq!(ordinal.samples_seen, 7);
        assert!(transient.snapshot().expect("initialized").transient_events >= 1);
    }

    #[test]
    fn ew_variance_matches_a_separate_wide_integer_recurrence_at_every_prefix() {
        let values = [i16::MIN, i16::MAX, -1, 0, 1, 1200, -2300, 77, 77, -900];
        let mut production = EwVariance::<3, 16, NearestTiesAway, Checked, u32, i16>::new();
        let mut mean = 0_i64;
        let mut variance = 0_i128;
        for (index, sample) in values.into_iter().enumerate() {
            production.update(sample).expect("representable");
            let sample_q = i64::from(sample) << 16;
            if index == 0 {
                mean = sample_q;
                variance = 0;
            } else {
                let delta = sample_q - mean;
                mean += round_shift_i128(i128::from(delta), 3) as i64;
                let innovation = i128::from(delta) * i128::from(sample_q - mean);
                variance += round_shift_i128(innovation - variance, 3);
            }
            let snapshot = production.snapshot().expect("initialized");
            assert_eq!(snapshot.mean_q, mean, "prefix {index}");
            assert!(variance >= 0, "prefix {index}");
            assert_eq!(snapshot.variance_q, variance as u128, "prefix {index}");
        }
    }

    #[test]
    fn transient_indicator_matches_a_separate_prefix_recurrence() {
        let config = TransientConfig::new(3, 512).expect("two-times threshold");
        let mut production =
            TransientIndicator::<2, 16, _, NearestTiesAway, Checked, u32, i16>::new(config)
                .expect("valid");
        let mut mean = 0_i64;
        let mut deviation = 0_i64;
        let mut prior_active = false;
        let mut events = 0_u32;
        let mut current_run = 0_u32;
        let mut longest_run = 0_u32;
        for (index, sample) in [0, 0, 1, 0, 2, 30, 3, 2, -40, -3, -2]
            .into_iter()
            .enumerate()
        {
            let samples = index as u32 + 1;
            let sample_q = i64::from(sample) << 16;
            let (residual, threshold, active) = if index == 0 {
                mean = sample_q;
                (0, 0, false)
            } else {
                let signed_residual = sample_q - mean;
                let residual = signed_residual.unsigned_abs() as i64;
                let threshold = ((i128::from(deviation) * 512 + 128) >> 8) as i64;
                let active = samples >= 3 && deviation > 0 && residual > threshold;
                mean += round_shift_i128(i128::from(signed_residual), 2) as i64;
                deviation += round_shift_i128(i128::from(residual - deviation), 2) as i64;
                if active && !prior_active {
                    events += 1;
                }
                current_run = if active { current_run + 1 } else { 0 };
                longest_run = longest_run.max(current_run);
                prior_active = active;
                (residual, threshold, active)
            };
            production.update(sample).expect("transient update");
            let snapshot = production.snapshot().expect("initialized");
            assert_eq!(snapshot.mean_q, mean);
            assert_eq!(snapshot.deviation_q, deviation);
            assert_eq!(snapshot.residual_q, residual);
            assert_eq!(snapshot.threshold_q, threshold);
            assert_eq!(snapshot.active, active);
            assert_eq!(snapshot.transient_events, events);
            assert_eq!(snapshot.current_run, current_run);
            assert_eq!(snapshot.longest_run, longest_run);
        }
    }

    #[test]
    fn checked_higher_moment_capacity_failure_preserves_complete_state() {
        let mut moments = HigherMoments::<Checked, u32, i16>::new();
        for index in 0..krabilorean::online::MAX_PROVEN_HIGHER_MOMENT_SAMPLES {
            let sample = if index % 2 == 0 { i16::MIN } else { i16::MAX };
            moments.update(sample).expect("inside proven population");
        }
        let before = moments;
        assert_eq!(moments.update(0), Err(Error::CapacityExceeded));
        assert_eq!(moments, before);
    }

    fn round_shift_i128(value: i128, shift: u32) -> i128 {
        let divisor = 1_i128 << shift;
        let quotient = value / divisor;
        let remainder = value % divisor;
        if remainder == 0 || remainder.unsigned_abs() * 2 < divisor as u128 {
            quotient
        } else if remainder > 0 {
            quotient + 1
        } else {
            quotient - 1
        }
    }
}

mod directional_transient {
    use krabilorean::Error;
    use krabilorean::arithmetic::NearestTiesAway;
    use krabilorean::online::{
        Directional, Either, Falling, Rising, TransientConfig, TransientDirection,
        TransientDirectionPolicy, TransientIndicator, transient_max_fractional_bits,
    };
    use krabilorean::policy::Checked;
    use krabilorean::sample::SampleWord;

    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};

    type Detector<T> = TransientIndicator<4, 8, T, NearestTiesAway, Checked, u32, i16>;

    fn config<D: TransientDirectionPolicy>(floor: u32) -> TransientConfig<Directional<D>> {
        TransientConfig::directional(4, 1536, floor).unwrap()
    }

    // Independent wider-integer model: division/remainder rounding, no production arithmetic
    // helpers.
    fn rounded(n: i128, divisor: i128) -> i128 {
        let q = n / divisor;
        let r = n % divisor;
        q + if 2 * r.abs() >= divisor {
            n.signum()
        } else {
            0
        }
    }

    /// The oracle's stream for word `S`, in raw units: the original `i16` patterns shifted to the
    /// middle of the word's range, ramps at both ends, alternating extremes, and half-span jumps.
    fn stream<S: SampleWord>() -> Vec<S> {
        let (min, max) = (S::MIN.to_i64(), S::MAX.to_i64());
        let middle = min + (max - min) / 2;
        let half = (max - min) / 2;
        let around =
            |offsets: Vec<i64>| -> Vec<i64> { offsets.into_iter().map(|o| middle + o).collect() };
        let raw: Vec<i64> = [
            around(vec![-80; 35]),
            around([-80, -79, -80, -81].repeat(12)),
            around(vec![-60; 10]),
            around(vec![-100; 15]),
            around((-100..100).collect()),
            [min, max].repeat(10),
            around(vec![0; 37]),
            (min..min + 40).collect(),
            (max - 40..=max).rev().collect(),
            vec![middle, middle + half, middle, middle - half, middle],
            vec![max, max, min, min, max],
        ]
        .concat();
        raw.into_iter()
            .map(|value| S::try_from_i64(value.clamp(min, max)).expect("in range"))
            .collect()
    }

    fn oracle_sweep<S: SampleWord, const A: u32, const F: u32>() {
        oracle_sweep_direction::<S, A, F, Rising>();
        oracle_sweep_direction::<S, A, F, Falling>();
        oracle_sweep_direction::<S, A, F, Either>();
    }

    fn oracle_sweep_direction<
        S: SampleWord,
        const A: u32,
        const F: u32,
        D: TransientDirectionPolicy,
    >() {
        let samples = stream::<S>();
        let span = u32::try_from((1u64 << S::BITS) - 1).expect("span fits u32");
        {
            for floor in [0, 1, 3, span / 2, span] {
                for multiplier in [1, 128, 256, 1536, u16::MAX] {
                    let config =
                        TransientConfig::<Directional<D>>::directional(4, multiplier, floor)
                            .unwrap();
                    let mut detector =
                        TransientIndicator::<A, F, _, NearestTiesAway, Checked, u32, S>::new(
                            config,
                        )
                        .unwrap();
                    let (mut mean, mut deviation) = (0_i128, 0_i128);
                    let (mut events, mut run, mut longest) = (0, 0, 0);
                    let mut previous = false;
                    for (index, &sample) in samples.iter().enumerate() {
                        let value = i128::from(sample.to_i64()) * 2_i128.pow(F);
                        let (residual, threshold, active) = if index == 0 {
                            mean = value;
                            (0, 0, false)
                        } else {
                            let signed = value - mean;
                            let threshold = rounded(deviation * i128::from(multiplier), 256)
                                .max(i128::from(floor) * 2_i128.pow(F));
                            let eligible = match D::DIRECTION {
                                TransientDirection::Rising => signed > 0,
                                TransientDirection::Falling => signed < 0,
                                TransientDirection::Either => signed != 0,
                            };
                            let active = index + 1 >= 4 && eligible && signed.abs() > threshold;
                            mean += rounded(signed, 2_i128.pow(A));
                            deviation += rounded(signed.abs() - deviation, 2_i128.pow(A));
                            (signed.abs(), threshold, active)
                        };
                        events += u32::from(active && !previous);
                        run = if active { run + 1 } else { 0 };
                        longest = longest.max(run);
                        previous = active;
                        detector.update(sample).unwrap();
                        let s = detector.snapshot().unwrap();
                        assert_eq!(
                            (i128::from(s.mean_q), i128::from(s.deviation_q)),
                            (mean, deviation)
                        );
                        assert_eq!(
                            (i128::from(s.residual_q), i128::from(s.threshold_q)),
                            (residual, threshold)
                        );
                        assert_eq!(
                            (s.active, s.transient_events, s.current_run, s.longest_run),
                            (active, events, run, longest)
                        );
                        assert_eq!(s.fractional_bits, F + S::FRACTIONAL_BITS);
                    }
                }
            }
        }
    }

    /// Every format the sweep runs at one word, its largest accepted `F` among them.
    fn sweep_word<S: SampleWord, const MAX_F: u32>() {
        assert_eq!(transient_max_fractional_bits(S::BITS), MAX_F);
        oracle_sweep::<S, 0, 0>();
        oracle_sweep::<S, 1, 8>();
        oracle_sweep::<S, 4, MAX_F>();
        oracle_sweep::<S, 62, 0>();
        oracle_sweep::<S, 62, MAX_F>();
    }

    #[test]
    fn adversarial_streams_match_wider_integer_oracle() {
        sweep_word::<i16, 31>();
    }

    #[test]
    fn every_word_matches_the_wider_integer_oracle() {
        sweep_word::<i8, 31>();
        sweep_word::<i32, 23>();
        sweep_word::<u8, 31>();
        sweep_word::<u16, 31>();
        sweep_word::<u32, 23>();
        sweep_word::<FixedI8<U4>, 31>();
        sweep_word::<FixedI16<U8>, 31>();
        sweep_word::<FixedI32<U16>, 23>();
        sweep_word::<FixedU8<U4>, 31>();
        sweep_word::<FixedU16<U8>, 31>();
        sweep_word::<FixedU32<U16>, 23>();
    }

    /// `F` one past each word's bound, and a floor one past its span, are rejected where the
    /// detector is built.
    fn rejects_past_the_bound<S: SampleWord, const MAX_F: u32, const PAST_F: u32>() {
        assert_eq!(PAST_F, MAX_F + 1);
        let either = config::<Either>(0);
        assert!(
            TransientIndicator::<4, MAX_F, _, NearestTiesAway, Checked, u32, S>::new(either)
                .is_ok()
        );
        assert_eq!(
            TransientIndicator::<4, PAST_F, _, NearestTiesAway, Checked, u32, S>::new(either),
            Err(Error::InvalidConfiguration)
        );
        let span = (1u64 << S::BITS) - 1;
        if let Ok(span) = u32::try_from(span) {
            let at = config::<Rising>(span);
            assert!(
                TransientIndicator::<4, 8, _, NearestTiesAway, Checked, u32, S>::new(at).is_ok()
            );
            if let Some(past) = span.checked_add(1) {
                assert_eq!(
                    TransientIndicator::<4, 8, _, NearestTiesAway, Checked, u32, S>::new(config::<
                        Rising,
                    >(
                        past
                    )),
                    Err(Error::InvalidConfiguration)
                );
            }
        }
    }

    #[test]
    fn formats_and_floors_past_each_word_bound_are_rejected() {
        rejects_past_the_bound::<i8, 31, 32>();
        rejects_past_the_bound::<i16, 31, 32>();
        rejects_past_the_bound::<i32, 23, 24>();
        rejects_past_the_bound::<u8, 31, 32>();
        rejects_past_the_bound::<u16, 31, 32>();
        rejects_past_the_bound::<u32, 23, 24>();
        rejects_past_the_bound::<FixedI8<U4>, 31, 32>();
        rejects_past_the_bound::<FixedI16<U8>, 31, 32>();
        rejects_past_the_bound::<FixedI32<U16>, 23, 24>();
        rejects_past_the_bound::<FixedU8<U4>, 31, 32>();
        rejects_past_the_bound::<FixedU16<U8>, 31, 32>();
        rejects_past_the_bound::<FixedU32<U16>, 23, 24>();
    }

    #[test]
    fn positive_deviation_guard_and_warmup_remain_explicit() {
        let mut pos = Detector::new(TransientConfig::new(4, 1536).unwrap()).unwrap();
        let mut directional = Detector::new(config::<Either>(0)).unwrap();
        for sample in [0, 0, 0, 10] {
            pos.update(sample).unwrap();
            directional.update(sample).unwrap();
        }
        assert!(!pos.snapshot().unwrap().active);
        assert!(directional.snapshot().unwrap().active);
        assert_ne!(
            pos.descriptor().profile.id,
            directional.descriptor().profile.id
        );
        let mut d =
            Detector::new(TransientConfig::<Directional<Either>>::directional(4, 1, 0).unwrap())
                .unwrap();
        for sample in [0, 10, -10] {
            d.update(sample).unwrap();
            assert!(!d.snapshot().unwrap().active);
        }
        d.update(20).unwrap();
        assert!(d.snapshot().unwrap().active);
    }

    #[test]
    fn invalid_configs_and_formats_are_rejected() {
        for (n, multiplier) in [(0, 1), (1, 1), (2, 0)] {
            assert_eq!(
                TransientConfig::<Directional<Either>>::directional(n, multiplier, 0),
                Err(Error::InvalidConfiguration)
            );
        }
        assert!(
            TransientIndicator::<63, 8, _, NearestTiesAway, Checked, u32, i16>::new(
                config::<Either>(0)
            )
            .is_err()
        );
        assert!(
            TransientIndicator::<4, 32, _, NearestTiesAway, Checked, u32, i16>::new(
                config::<Either>(0)
            )
            .is_err()
        );
    }

    #[test]
    fn relative_ties_rounding_and_episode_boundaries_have_closed_form_answers() {
        type Instant<T> = TransientIndicator<0, 0, T, NearestTiesAway, Checked, u32, i16>;
        let mut tie =
            Instant::new(TransientConfig::<Directional<Either>>::directional(2, 384, 0).unwrap())
                .unwrap();
        for sample in [0, 2, 5] {
            tie.update(sample).unwrap();
        }
        // Prior mean=2, deviation=2, so residual=3 equals threshold=1.5*2.
        let tie_snap = tie.snapshot().unwrap();
        assert_eq!(
            (tie_snap.residual_q, tie_snap.threshold_q, tie_snap.active),
            (3, 3, false)
        );
        let mut half =
            Instant::new(TransientConfig::<Directional<Either>>::directional(2, 128, 0).unwrap())
                .unwrap();
        for sample in [0, 1, 2] {
            half.update(sample).unwrap();
        }
        // 0.5*prior deviation rounds up to one Q0 unit; equality still does not trigger.
        let half_snap = half.snapshot().unwrap();
        assert_eq!((half_snap.threshold_q, half_snap.active), (1, false));
        let mut episodes =
            Instant::new(TransientConfig::<Directional<Rising>>::directional(2, 1, 0).unwrap())
                .unwrap();
        for sample in [0, 10, 20, 20, 30] {
            episodes.update(sample).unwrap();
        }
        let s = episodes.snapshot().unwrap();
        assert_eq!(
            (s.transient_events, s.current_run, s.longest_run),
            (2, 1, 2)
        );
    }
}

mod distributions {
    use super::common::oracle::power_bucket;
    use krabilorean::online::CentroidHistogram;
    use krabilorean::policy::Saturating;

    use std::collections::BTreeMap;

    use krabilorean::distribution::{BucketView, ExactDistributionQueries, Quantile};
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::interval::IntervalHistory;
    use krabilorean::metadata::{Complexity, FullTableBehavior};
    use krabilorean::online::{
        ExactCategoricalTable, HeavyHitters, LinearHistogram, PowerOfTwoHistogram,
    };
    use krabilorean::policy::Checked;
    use krabilorean::profiles::{
        exact_categorical_profile, heavy_hitters_profile, power_of_two_distribution_profile,
    };
    use krabilorean::sample::HistogramWord;
    use krabilorean::{Error, Quality};

    fn model_counts(values: &[i16]) -> BTreeMap<i16, u32> {
        let mut model = BTreeMap::new();
        for value in values {
            let count = model.entry(*value).or_insert(0u32);
            *count = count.checked_add(1).expect("small test corpus");
        }
        model
    }

    fn assert_heavy_bounds(
        snapshot: krabilorean::online::HeavyHittersSnapshot<'_, u32, i16>,
        model: &BTreeMap<i16, u32>,
    ) {
        for (value, truth) in model {
            let estimate = snapshot.estimate(*value).expect("unsaturated");
            assert!(estimate.minimum <= *truth, "lower bound for {value}");
            assert!(*truth <= estimate.maximum, "upper bound for {value}");
        }
        for absent in [i16::MIN, -29_999, 29_999, i16::MAX] {
            if !model.contains_key(&absent) {
                let estimate = snapshot.estimate(absent).expect("unsaturated");
                assert_eq!(estimate.minimum, 0);
                assert!(estimate.maximum <= snapshot.maximum_error);
            }
        }
    }

    #[test]
    fn signed_power_classifier_matches_independent_exhaustive_oracle() {
        let mut previous_upper = None;
        for index in 0..<i16 as HistogramWord>::POWER_OF_TWO_CELLS {
            let bounds = PowerOfTwoHistogram::<32, Checked, u32, i16>::bucket_bounds(index)
                .expect("all 32 buckets exist");
            if let Some(upper) = previous_upper {
                assert_eq!(i32::from(bounds.lower()), i32::from(upper) + 1);
            }
            previous_upper = Some(bounds.upper());
        }
        assert_eq!(
            PowerOfTwoHistogram::<32, Checked, u32, i16>::bucket_bounds(0)
                .map(|value| value.lower()),
            Some(i16::MIN)
        );
        assert_eq!(previous_upper, Some(i16::MAX));

        for value in i16::MIN..=i16::MAX {
            assert_eq!(
                PowerOfTwoHistogram::<32, Checked, u32, i16>::bucket_index(value),
                power_bucket(value)
            );
        }
    }

    fn qualify_power_of_two_merge<const N: usize>() {
        let samples = [
            i16::MIN,
            -16_384,
            -3,
            -2,
            -1,
            0,
            1,
            2,
            3,
            16_384,
            i16::MAX,
            -3,
            3,
        ];
        let mut direct = PowerOfTwoHistogram::<N, Checked, u32, i16>::new();
        for sample in samples {
            direct.update(sample).expect("representable");
        }
        for split_a in 0..=samples.len() {
            for split_b in split_a..=samples.len() {
                let mut merged = PowerOfTwoHistogram::<N, Checked, u32, i16>::new();
                for part in [
                    &samples[..split_a],
                    &samples[split_a..split_b],
                    &samples[split_b..],
                ] {
                    let mut shard = PowerOfTwoHistogram::<N, Checked, u32, i16>::new();
                    for sample in part {
                        shard.update(*sample).expect("representable");
                    }
                    merged.merge(&shard).expect("representable");
                }
                assert_eq!(merged, direct);
            }
        }
    }

    #[test]
    fn every_power_of_two_capacity_merges_like_single_pass_replay() {
        macro_rules! qualify {
        ($($n:literal),+ $(,)?) => { $(qualify_power_of_two_merge::<$n>();)+ };
    }
        qualify!(
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
            25, 26, 27, 28, 29, 30, 31, 32,
        );
    }

    #[test]
    fn power_of_two_capacity_changes_only_counter_layout() {
        assert_eq!(
            core::mem::size_of::<PowerOfTwoHistogram<32, Checked, u32, i16>>()
                - core::mem::size_of::<PowerOfTwoHistogram<8, Checked, u32, i16>>(),
            24 * core::mem::size_of::<u32>()
        );
        assert!(
            core::mem::size_of::<PowerOfTwoHistogram<1, Checked, u32, i16>>()
                < core::mem::size_of::<PowerOfTwoHistogram<8, Checked, u32, i16>>()
        );
    }

    #[test]
    fn distribution_metadata_exposes_layout_work_and_full_behavior() {
        let bounds = HistogramBounds::new(-8, 7).expect("valid");
        let linear = LinearHistogram::<4, Checked, u32, i16>::new(bounds);
        let power = PowerOfTwoHistogram::<8, Checked, u32, i16>::new();
        let exact = ExactCategoricalTable::<4, Checked, u32, i16>::new();
        let heavy = HeavyHitters::<3, Checked, u32, i16>::new();

        assert!(linear.requirements().exact);
        assert_eq!(linear.requirements().bucket_slots, 6);
        assert_eq!(power.requirements().update, Complexity::Constant);
        assert_eq!(power.requirements().bucket_slots, 8);
        assert_eq!(power.descriptor().buckets, 8);
        assert_eq!(power.descriptor().full_resolution_buckets, 32);
        assert_eq!(exact.descriptor().full_table, FullTableBehavior::RejectNew);
        assert_eq!(exact.requirements().merge, Complexity::LinearInCapacity);
        assert_eq!(
            heavy.descriptor().full_table,
            FullTableBehavior::ReduceCounters
        );
        assert_eq!(heavy.requirements().merge, Complexity::CapacitySquared);
        assert!(!heavy.requirements().exact);
    }

    #[test]
    fn exact_histogram_queries_bound_raw_order_statistics_and_tails() {
        let samples = [-20, -8, -7, -1, 0, 1, 6, 7, 8, 20, 20];
        let bounds = HistogramBounds::new(-8, 7).expect("valid");
        let mut linear = LinearHistogram::<4, Checked, u32, i16>::new(bounds);
        let mut power = PowerOfTwoHistogram::<8, Checked, u32, i16>::new();
        for sample in samples {
            linear.update(sample).expect("representable");
            power.update(sample).expect("representable");
        }
        let mut ordered = samples;
        ordered.sort_unstable();
        for snapshot in [&linear.snapshot() as &dyn TestExactView, &power.snapshot()] {
            assert_eq!(
                snapshot.occupancy().expect("valid view").slots,
                snapshot.bucket_slots()
            );
            for (numerator, denominator) in [(0, 1), (1, 4), (1, 2), (3, 4), (1, 1)] {
                let quantile = Quantile::new(numerator, denominator).expect("unit quantile");
                let result = snapshot
                    .quantile_bounds(quantile)
                    .expect("valid view")
                    .expect("non-empty");
                let raw = ordered[result.rank as usize];
                assert!(raw >= result.values.lower() && raw <= result.values.upper());
            }
            for threshold in [-20, -8, 0, 7, 20] {
                let result = snapshot.tail_bounds(threshold).expect("valid view");
                let below = samples.iter().filter(|value| **value <= threshold).count() as u32;
                let above = samples.iter().filter(|value| **value >= threshold).count() as u32;
                assert!(result.at_or_below.minimum <= below);
                assert!(below <= result.at_or_below.maximum);
                assert!(result.at_or_above.minimum <= above);
                assert!(above <= result.at_or_above.maximum);
            }
        }
    }

    #[test]
    fn linear_borrowed_view_handles_empty_bins_and_domain_edges() {
        let bounds = HistogramBounds::new(0, 1).expect("valid");
        let mut histogram = LinearHistogram::<8, Checked, u32, i16>::new(bounds);
        for sample in [i16::MIN, 0, 1, i16::MAX] {
            histogram.update(sample).expect("representable");
        }
        let snapshot = histogram.snapshot();
        assert_eq!(snapshot.occupancy().expect("reconciled").occupied, 4);
        assert_eq!(snapshot.occupancy().expect("reconciled").slots, 10);
        assert_eq!(
            snapshot.mode().expect("reconciled").map(|mode| mode.index),
            Some(0)
        );
        let minimum = snapshot
            .quantile_bounds(Quantile::new(0, 1).expect("valid"))
            .expect("reconciled")
            .expect("non-empty");
        let maximum = snapshot
            .quantile_bounds(Quantile::new(1, 1).expect("valid"))
            .expect("reconciled")
            .expect("non-empty");
        assert_eq!(minimum.values.lower(), i16::MIN);
        assert_eq!(maximum.values.upper(), i16::MAX);
    }

    trait TestExactView:
        BucketView<u32, i16>
        + krabilorean::distribution::ExactBucketView<u32, i16>
        + ExactDistributionQueries<u32, i16>
    {
    }

    impl<T> TestExactView for T where
        T: BucketView<u32, i16>
            + krabilorean::distribution::ExactBucketView<u32, i16>
            + ExactDistributionQueries<u32, i16>
    {
    }

    #[test]
    fn exact_categorical_matches_btree_model_and_rejects_new_key_transactionally() {
        let samples = [3, -1, 3, 7, -1, 3, 5, 7];
        let model = model_counts(&samples);
        let mut table = ExactCategoricalTable::<4, Checked, u32, i16>::new();
        for sample in samples {
            table.update(sample).expect("four distinct keys fit");
        }
        let snapshot = table.snapshot();
        assert_eq!(snapshot.samples, samples.len() as u32);
        assert_eq!(snapshot.occupied, model.len());
        assert_eq!(snapshot.occupancy().occupied, model.len());
        assert_eq!(snapshot.occupancy().slots, 4);
        for (index, (value, count)) in model.iter().enumerate() {
            let category = snapshot.category(index).expect("canonical category");
            assert_eq!((category.value, category.count.get()), (*value, *count));
        }
        let median = snapshot
            .quantile_bounds(Quantile::new(1, 2).expect("valid"))
            .expect("valid view")
            .expect("non-empty");
        let mut ordered = samples;
        ordered.sort_unstable();
        assert_eq!(median.values.lower(), ordered[median.rank as usize]);
        assert_eq!(median.values.lower(), median.values.upper());

        let before = table;
        assert_eq!(table.update(9), Err(Error::CapacityExceeded));
        assert_eq!(table, before);
        table
            .update(3)
            .expect("existing key remains admissible while full");
    }

    #[test]
    fn exact_categorical_adversarial_partitions_merge_to_one_canonical_model() {
        let samples = [8, -3, 8, 2, 1, -3, 9, 2, 8, 9, -7, 1];
        let model = model_counts(&samples);
        for split_a in 0..=samples.len() {
            for split_b in split_a..=samples.len() {
                let mut merged = ExactCategoricalTable::<8, Checked, u32, i16>::new();
                for part in [
                    &samples[..split_a],
                    &samples[split_a..split_b],
                    &samples[split_b..],
                ] {
                    let mut shard = ExactCategoricalTable::<8, Checked, u32, i16>::new();
                    for sample in part {
                        shard.update(*sample).expect("fits");
                    }
                    merged.merge(&shard).expect("union fits");
                }
                let snapshot = merged.snapshot();
                assert_eq!(snapshot.samples, samples.len() as u32);
                for (index, (value, count)) in model.iter().enumerate() {
                    let category = snapshot.category(index).expect("all model keys");
                    assert_eq!((category.value, category.count.get()), (*value, *count));
                }
            }
        }

        let mut left = ExactCategoricalTable::<2, Checked, u32, i16>::new();
        let mut right = ExactCategoricalTable::<2, Checked, u32, i16>::new();
        left.update(1).expect("fits");
        left.update(2).expect("fits");
        right.update(3).expect("fits");
        let before = left;
        assert_eq!(left.merge(&right), Err(Error::CapacityExceeded));
        assert_eq!(left, before);
    }

    #[test]
    fn heavy_hitter_bounds_hold_for_raw_updates_and_adversarial_merges() {
        let samples = [
            7, 1, 7, 2, 7, 3, 7, 4, 7, 5, 2, 2, -1, -2, 7, 6, 2, 8, 7, 9, 2, 10, 7,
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
        let quantile = direct_snapshot
            .quantile_bounds(Quantile::new(1, 2).expect("valid"))
            .expect("valid")
            .expect("non-empty");
        assert_eq!(
            (quantile.values.lower(), quantile.values.upper()),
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
                    for sample in part {
                        shard.update(*sample).expect("bounded update");
                    }
                    merged.merge(&shard).expect("bounded merge");
                }
                let snapshot = merged.snapshot();
                assert_eq!(snapshot.samples, samples.len() as u32);
                assert_heavy_bounds(snapshot, &model);
                for threshold in [-2, 2, 7, 10] {
                    let tails = snapshot.tail_bounds(threshold).expect("consistent state");
                    let below = samples.iter().filter(|value| **value <= threshold).count() as u32;
                    let above = samples.iter().filter(|value| **value >= threshold).count() as u32;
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
                        .max_by(|(left_key, left_count), (right_key, right_count)| {
                            left_count
                                .cmp(right_count)
                                .then_with(|| right_key.cmp(left_key))
                        })
                        .map(|(value, _)| *value);
                    assert_eq!(Some(mode.candidate.value), expected);
                }
            }
        }
    }

    #[test]
    fn heavy_hitter_mode_distinguishes_candidate_from_proof() {
        let mut summary = HeavyHitters::<2, Checked, u32, i16>::new();
        for sample in [7, 7, 7, 1, 2] {
            summary.update(sample).expect("bounded");
        }
        let mode = summary
            .snapshot()
            .mode()
            .expect("unsaturated")
            .expect("retained candidate");
        assert_eq!(summary.snapshot().occupancy().slots, 2);
        assert_eq!(mode.candidate.value, 7);
        assert!(mode.guaranteed);
        assert_eq!(mode.candidate.count.minimum, 2);
        assert_eq!(mode.candidate.count.maximum, 3);
    }

    #[test]
    fn every_distribution_policy_operates_through_interval_history() {
        let intervals = [[-8, -1, 0, 7], [1, 2, 2, 3], [7, 7, 8, 9]];

        let mut power_history = IntervalHistory::<_, 3, u32>::new(
            power_of_two_distribution_profile::<8, Checked, i16>(),
        );
        for interval in intervals {
            for sample in interval {
                power_history.update(sample).expect("representable");
            }
            power_history.rotate().expect("non-empty");
        }
        let merged = power_history.merged_recent(3).expect("retained");
        assert_eq!(merged.snapshot().histogram.samples, 12);

        let mut exact_history =
            IntervalHistory::<_, 3, u32>::new(exact_categorical_profile::<16, Checked, i16>());
        for interval in intervals {
            for sample in interval {
                exact_history.update(sample).expect("capacity fits");
            }
            exact_history.rotate().expect("non-empty");
        }
        let merged = exact_history.merged_recent(3).expect("union fits");
        assert_eq!(merged.snapshot().histogram.samples, 12);

        let mut heavy_history =
            IntervalHistory::<_, 3, u32>::new(heavy_hitters_profile::<3, Checked, i16>());
        let mut all = Vec::new();
        for interval in intervals {
            for sample in interval {
                all.push(sample);
                heavy_history.update(sample).expect("bounded");
            }
            heavy_history.rotate().expect("non-empty");
        }
        let merged = heavy_history.merged_recent(3).expect("mergeable");
        assert_heavy_bounds(merged.snapshot().histogram, &model_counts(&all));
    }

    #[test]
    fn sketch_distribution_requirements_are_never_exact() {
        // Counter reduction and centroid merging lose sample identity under either policy.
        assert!(
            !HeavyHitters::<4, Checked, u32, i16>::new()
                .requirements()
                .exact
        );
        assert!(
            !HeavyHitters::<4, Saturating, u32, i16>::new()
                .requirements()
                .exact
        );
        assert!(
            !CentroidHistogram::<4, Checked, u32, i16>::new()
                .requirements()
                .exact
        );
        assert!(
            !CentroidHistogram::<4, Saturating, u32, i16>::new()
                .requirements()
                .exact
        );
    }
}

mod heavy_hitters {
    use super::common::lcg::lcg64;

    use std::collections::BTreeMap;

    use krabilorean::online::HeavyHitters;
    use krabilorean::policy::Checked;

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = lcg64(self.0);
            self.0 >> 33
        }
    }

    /// Keys skewed toward a few heavy values, with enough distinct light keys to force repeated
    /// reductions that drop entries from the middle of the table.
    fn skewed_key(rng: &mut Lcg) -> i16 {
        let draw = rng.next() % 16;
        let key = if draw < 6 {
            (draw % 3) as i16
        } else {
            (rng.next() % 12) as i16 - 6
        };
        key * 1_000
    }

    /// The model: retained counts by key, plus the accumulated error bound and sample count.
    #[derive(Default)]
    struct Model {
        counts: BTreeMap<i16, u32>,
        maximum_error: u32,
        samples: u32,
    }

    impl Model {
        /// Adds `weight` for `key` the way the table does: increment a retained key, fill a free
        /// slot, or reduce every count by the smallest of `weight` and the retained counts.
        fn add<const CAPACITY: usize>(&mut self, key: i16, mut weight: u32) {
            while weight > 0 {
                if let Some(count) = self.counts.get_mut(&key) {
                    *count += weight;
                    weight = 0;
                } else if self.counts.len() < CAPACITY {
                    self.counts.insert(key, weight);
                    weight = 0;
                } else {
                    let reduction = self.counts.values().copied().fold(weight, u32::min);
                    self.counts.retain(|_, count| {
                        *count -= reduction;
                        *count > 0
                    });
                    self.maximum_error += reduction;
                    weight -= reduction;
                }
            }
        }

        fn check<const CAPACITY: usize>(&self, table: &HeavyHitters<CAPACITY, Checked, u32, i16>) {
            let snapshot = table.snapshot();
            let retained: Vec<(i16, u32)> = (0..CAPACITY)
                .map_while(|index| snapshot.candidate(index).expect("unsaturated"))
                .map(|candidate| (candidate.value, candidate.count.minimum))
                .collect();
            let expected: Vec<(i16, u32)> = self.counts.iter().map(|(k, c)| (*k, *c)).collect();
            assert_eq!(retained, expected, "capacity {CAPACITY}");
            assert_eq!(snapshot.occupied, self.counts.len());
            assert_eq!(snapshot.maximum_error, self.maximum_error);
            assert_eq!(snapshot.samples, self.samples);
        }
    }

    fn fed<const CAPACITY: usize>(
        rng: &mut Lcg,
        steps: usize,
        keys: &impl Fn(&mut Lcg) -> i16,
    ) -> (HeavyHitters<CAPACITY, Checked, u32, i16>, Model) {
        let mut table = HeavyHitters::<CAPACITY, Checked, u32, i16>::new();
        let mut model = Model::default();
        for _ in 0..steps {
            let key = keys(rng);
            table.update(key).expect("unsaturated");
            model.add::<CAPACITY>(key, 1);
            model.samples += 1;
            model.check(&table);
        }
        (table, model)
    }

    fn check_against_model<const CAPACITY: usize>(seed: u64, keys: impl Fn(&mut Lcg) -> i16) {
        let mut rng = Lcg(seed);
        let (mut table, mut model) = fed::<CAPACITY>(&mut rng, 600, &keys);

        // Merging another table's retained weights reduces by counts larger than one.
        let (newer, newer_model) = fed::<CAPACITY>(&mut rng, 300, &keys);
        table.merge(&newer).expect("unsaturated");
        model.samples += newer_model.samples;
        model.maximum_error += newer_model.maximum_error;
        for (key, weight) in &newer_model.counts {
            model.add::<CAPACITY>(*key, *weight);
        }
        model.check(&table);

        table.reset();
        assert_eq!(table, HeavyHitters::new());
    }

    #[test]
    fn reductions_match_the_map_model_at_every_small_capacity() {
        for seed in 1..=8 {
            check_against_model::<1>(seed, skewed_key);
            check_against_model::<2>(seed, skewed_key);
            check_against_model::<3>(seed, skewed_key);
            check_against_model::<4>(seed, skewed_key);
            check_against_model::<5>(seed, skewed_key);
            check_against_model::<6>(seed, skewed_key);
        }
    }

    #[test]
    fn reductions_match_the_map_model_on_uniform_keys() {
        let uniform = |rng: &mut Lcg| (rng.next() % 9) as i16 - 4;
        for seed in 1..=8 {
            check_against_model::<3>(seed, uniform);
            check_against_model::<8>(seed, uniform);
        }
    }

    /// Tables that keep the same survivors after evicting different keys compare equal, which holds
    /// only if the slots a reduction vacates are cleared.
    #[test]
    fn reductions_clear_the_slots_they_vacate() {
        let mut first = HeavyHitters::<3, Checked, u32, i16>::new();
        let mut second = HeavyHitters::<3, Checked, u32, i16>::new();
        for key in [1, 1, 2, 3, 4] {
            first.update(key).expect("unsaturated");
        }
        for key in [1, 1, 5, 6, 7] {
            second.update(key).expect("unsaturated");
        }
        assert_eq!(first.snapshot().occupied, 1);
        assert_eq!(first, second);
        assert_eq!(first.snapshot(), second.snapshot());

        // A merge that reduces every count by two leaves the same survivor in both tables.
        let mut merged_first = HeavyHitters::<3, Checked, u32, i16>::new();
        let mut merged_second = HeavyHitters::<3, Checked, u32, i16>::new();
        for key in [1, 1, 1, 1, 1, 2, 2, 3, 3] {
            merged_first.update(key).expect("unsaturated");
        }
        for key in [1, 1, 1, 1, 1, 6, 6, 7, 7] {
            merged_second.update(key).expect("unsaturated");
        }
        let mut heavy_four = HeavyHitters::<3, Checked, u32, i16>::new();
        let mut heavy_eight = HeavyHitters::<3, Checked, u32, i16>::new();
        for _ in 0..2 {
            heavy_four.update(4).expect("unsaturated");
            heavy_eight.update(8).expect("unsaturated");
        }
        merged_first.merge(&heavy_four).expect("unsaturated");
        merged_second.merge(&heavy_eight).expect("unsaturated");
        assert_eq!(merged_first.snapshot().occupied, 1);
        assert_eq!(merged_first.snapshot().maximum_error, 2);
        assert_eq!(merged_first, merged_second);
    }
}

mod banded {
    use super::common::oracle::linear_bin;
    use krabilorean::Error;
    use krabilorean::histogram::{ConstBounds, HistogramBounds, LinearBounds, PrecomputedBounds};
    use krabilorean::interval::IntervalHistory;
    use krabilorean::metadata::{Complexity, History};
    use krabilorean::online::MergeableOnline;
    use krabilorean::policy::Checked;
    use krabilorean::profiles::{CoreMergeProfile, core_merge_profile};
    use krabilorean::stratified::{Band, Banded, GroupId, banded_descriptor};

    const BANDS: usize = 4;

    const LOWER: i16 = -100;

    const UPPER: i16 = 106;

    type Profile = CoreMergeProfile<Checked, i16>;

    type Runtime = Banded<Profile, BANDS, u32, i16>;

    fn runtime_bounds() -> HistogramBounds<i16> {
        HistogramBounds::new(LOWER, UPPER).expect("ordered test bounds")
    }

    fn runtime() -> Runtime {
        Runtime::new(runtime_bounds(), core_merge_profile())
    }

    /// Independent oracle for the band of `key`, in `i64`.
    fn oracle_band(key: i16) -> Band<BANDS> {
        let (key, lower, upper) = (i64::from(key), i64::from(LOWER), i64::from(UPPER));
        if key < lower {
            Band::Below
        } else if key > upper {
            Band::Above
        } else {
            let index = linear_bin(key.into(), lower.into(), upper.into(), BANDS);
            Band::Group(GroupId::new(index).expect("oracle band is in range"))
        }
    }

    fn id(index: usize) -> GroupId<BANDS> {
        GroupId::new(index).expect("test band is in range")
    }

    /// Keys at both bounds, one past each, every band edge, the word extremes, and a ramp; samples
    /// include a constant run, an alternating stretch and an impulse.
    fn stream() -> Vec<(i16, i16)> {
        let mut stream = vec![
            (LOWER, 1),
            (UPPER, 2),
            (LOWER - 1, 3),
            (UPPER + 1, 4),
            (i16::MIN, 5),
            (i16::MAX, 6),
            (-49, 7),
            (-48, 8),
            (3, 9),
            (4, 10),
            (55, 11),
            (56, 12),
            (0, 0),
            (0, 0),
            (0, 0),
            (90, i16::MAX),
            (90, i16::MIN),
            (90, 0),
        ];
        for step in 0..12_i16 {
            stream.push((LOWER + step * 19, if step % 2 == 0 { 7 } else { -7 }));
        }
        stream
    }

    struct Expected {
        groups: [(Profile, u32); BANDS],
        below: u32,
        above: u32,
    }

    fn expected(samples: &[(i16, i16)]) -> Expected {
        let mut expected = Expected {
            groups: [(core_merge_profile(), 0); BANDS],
            below: 0,
            above: 0,
        };
        for &(key, sample) in samples {
            match oracle_band(key) {
                Band::Below => expected.below += 1,
                Band::Above => expected.above += 1,
                Band::Group(group) => {
                    let (profile, count) = &mut expected.groups[group.get()];
                    profile.update(sample).expect("test corpus has headroom");
                    *count += 1;
                }
            }
        }
        expected
    }

    fn banded<B: LinearBounds<i16>>(
        bounds: B,
        samples: &[(i16, i16)],
    ) -> Banded<Profile, BANDS, u32, i16, B> {
        let mut banded = Banded::<Profile, BANDS, u32, i16, B>::new(bounds, core_merge_profile());
        for &(key, sample) in samples {
            banded
                .update(key, sample)
                .expect("test corpus has headroom");
        }
        banded
    }

    fn assert_matches_oracle<B: LinearBounds<i16>>(
        banded: &Banded<Profile, BANDS, u32, i16, B>,
        samples: &[(i16, i16)],
    ) {
        let expected = expected(samples);
        let mut total = banded.below() + banded.above();
        for (index, (profile, count)) in expected.groups.iter().enumerate() {
            assert_eq!(banded.group(id(index)), profile, "band {index}");
            assert_eq!(banded.group_samples(id(index)), *count, "band {index}");
            total += banded.group_samples(id(index));
        }
        assert_eq!(banded.below(), expected.below);
        assert_eq!(banded.above(), expected.above);
        assert_eq!(total as usize, samples.len());
    }

    #[test]
    fn every_prefix_reconciles_and_matches_one_profile_per_band() {
        let samples = stream();
        let mut banded = runtime();
        for (accepted, &(key, sample)) in samples.iter().enumerate() {
            assert_eq!(banded.update(key, sample), Ok(oracle_band(key)));
            assert_matches_oracle(&banded, &samples[..=accepted]);
            let occupied = (0..BANDS)
                .filter(|&band| banded.group_samples(id(band)) > 0)
                .count();
            assert_eq!(banded.occupancy().occupied, occupied);
            assert_eq!(banded.occupancy().slots, BANDS);
        }
        let (below, above) = (banded.below(), banded.above());
        assert!(below >= 2 && above >= 2, "the stream reaches both edges");
    }

    #[test]
    fn each_bounds_representation_gives_the_same_bands() {
        let samples = stream();
        let precomputed =
            PrecomputedBounds::<BANDS, i16>::new(runtime_bounds()).expect("precomputable");
        assert_matches_oracle(&banded(precomputed, &samples), &samples);
        assert_matches_oracle(&banded(ConstBounds::<-100, 106>, &samples), &samples);
    }

    #[test]
    fn a_full_edge_count_rejects_the_key_and_changes_nothing() {
        let mut banded =
            Banded::<Profile, BANDS, u8, i16>::new(runtime_bounds(), core_merge_profile());
        for _ in 0..255 {
            banded.update(LOWER - 1, 0).expect("below the u8 limit");
            banded.update(UPPER + 1, 0).expect("below the u8 limit");
        }
        let before = banded;
        assert_eq!(banded.update(i16::MIN, 0), Err(Error::Overflow));
        assert_eq!(banded, before);
        assert_eq!(banded.update(i16::MAX, 0), Err(Error::Overflow));
        assert_eq!(
            MergeableOnline::update(&mut banded, (i16::MIN, 0)),
            Err(Error::Overflow)
        );
        assert_eq!(banded, before);
        assert_eq!(banded.update(0, 0), Ok(oracle_band(0)));
    }

    #[test]
    fn reset_and_the_mergeable_online_impl_match_the_inherent_methods() {
        let samples = stream();
        let mut via_trait = runtime();
        for &sample in &samples {
            MergeableOnline::update(&mut via_trait, sample).expect("headroom");
        }
        assert_eq!(via_trait, banded(runtime_bounds(), &samples));
        let mut doubled = via_trait;
        MergeableOnline::merge(&mut doubled, &via_trait).expect("equal bounds");
        let twice: Vec<_> = samples.iter().chain(&samples).copied().collect();
        assert_eq!(doubled, banded(runtime_bounds(), &twice));
        MergeableOnline::reset(&mut doubled);
        assert_eq!(doubled, runtime());
    }

    #[test]
    fn interval_history_of_bands_matches_one_pass_over_the_retained_intervals() {
        let samples = stream();
        let mut history = IntervalHistory::<Runtime, 2, u32>::new(runtime());
        for chunk in samples.chunks(10) {
            for &sample in chunk {
                history.update(sample).expect("headroom");
            }
            history.rotate().expect("non-empty interval");
        }
        assert_eq!(
            history.merged_recent(2).expect("two retained intervals"),
            banded(runtime_bounds(), &samples[10..])
        );
    }

    #[test]
    fn descriptor_states_the_bands_and_bounds() {
        let descriptor = runtime().descriptor();
        assert_eq!(descriptor.groups, BANDS);
        assert_eq!((descriptor.lower, descriptor.upper), (LOWER, UPPER));
        assert_eq!(descriptor.samples, banded_descriptor::<i16, u32>());
        assert_eq!(
            descriptor.samples.id.to_string(),
            "org.krabilorean/online/stratified/linear-band-i16-u32/v1"
        );
        assert_eq!(descriptor.samples.history, History::Cumulative);
        assert_eq!(descriptor.samples.complexity, Complexity::Constant);
        let constant = banded(ConstBounds::<-100, 106>, &[]);
        assert_eq!(constant.descriptor(), descriptor);
        assert_eq!(constant.bounds(), runtime_bounds());
        assert_eq!(constant.requirements().merges, 2 * BANDS - 1);
        assert_eq!(
            constant.requirements().container_bytes,
            size_of::<Banded<Profile, BANDS, u32, i16, ConstBounds<-100, 106>>>()
        );
        let mut dirty = core_merge_profile::<Checked, i16>();
        dirty.update(19).expect("headroom");
        assert_eq!(Runtime::new(runtime_bounds(), dirty), runtime());
    }

    #[test]
    fn a_fixed_point_key_bands_like_the_oracle_on_its_bits_with_const_fixed_bounds() {
        use const_fixed::FixedI16;
        use const_fixed::types::extra::U8;
        use krabilorean::histogram::ConstFixedBounds;

        type Amps = FixedI16<U8>;
        type Fixed<B> = Banded<Profile, BANDS, u32, Amps, B>;
        let constant = Fixed::<ConstFixedBounds<Amps, -100, 106>>::new(
            ConstFixedBounds::<Amps, -100, 106>::NEW,
            core_merge_profile(),
        );
        let bounds = HistogramBounds::new(Amps::from_bits(LOWER), Amps::from_bits(UPPER))
            .expect("ordered test bounds");
        let mut runtime = Fixed::<HistogramBounds<Amps>>::new(bounds, core_merge_profile());
        let mut stratified = constant;
        for bits in i16::MIN..=i16::MAX {
            let key = Amps::from_bits(bits);
            assert_eq!(constant.classify(key), oracle_band(bits), "bits {bits}");
            assert_eq!(runtime.classify(key), oracle_band(bits), "bits {bits}");
        }
        for &(bits, sample) in &stream() {
            let key = Amps::from_bits(bits);
            assert_eq!(stratified.update(key, sample), Ok(oracle_band(bits)));
            runtime.update(key, sample).expect("headroom");
        }
        let expected = expected(&stream());
        assert_eq!(
            (stratified.below(), stratified.above()),
            (expected.below, expected.above)
        );
        for (index, (profile, count)) in expected.groups.iter().enumerate() {
            assert_eq!(stratified.group(id(index)), profile, "band {index}");
            assert_eq!(stratified.group_samples(id(index)), *count, "band {index}");
            assert_eq!(runtime.group(id(index)), profile, "band {index}");
        }
        assert_eq!(constant.bounds(), bounds);
    }
}

mod stratified {

    use krabilorean::histogram::HistogramBounds;
    use krabilorean::interval::IntervalHistory;
    use krabilorean::metadata::{Complexity, History};
    use krabilorean::policy::Checked;
    use krabilorean::profiles::{
        CoreMergeProfile, FullMergeProfile, FullMergeProfileConfig, core_merge_profile,
    };
    use krabilorean::stratified::{GroupId, Stratified, stratified_descriptor};

    const GROUPS: usize = 3;

    type Profile = FullMergeProfile<5, Checked, i16>;

    type Groups = Stratified<Profile, GROUPS, u32>;

    fn profile_with(lower: i16, upper: i16) -> Profile {
        let bounds = HistogramBounds::new(lower, upper).expect("valid test bounds");
        FullMergeProfileConfig::new(bounds, 3).build::<5, Checked>()
    }

    fn profile() -> Profile {
        profile_with(-10, 10)
    }

    fn id(index: usize) -> GroupId<GROUPS> {
        GroupId::new(index).expect("test group is in range")
    }

    /// Ramps, ties at the histogram edges, out-of-range samples, a constant run, an alternating
    /// stretch, an impulse, and a group (index 2) that stays empty in the first half.
    fn stream() -> Vec<(GroupId<GROUPS>, i16)> {
        let raw: [(usize, i16); 24] = [
            (0, -10),
            (1, 10),
            (0, -11),
            (1, 11),
            (0, 0),
            (0, 0),
            (0, 0),
            (1, 3),
            (1, -3),
            (1, 3),
            (1, -3),
            (0, 7),
            (2, i16::MIN),
            (2, i16::MAX),
            (0, 4),
            (1, 4),
            (2, 4),
            (0, -4),
            (2, 0),
            (1, 9),
            (0, 2),
            (2, 2),
            (2, 3),
            (2, 3),
        ];
        raw.iter()
            .map(|&(group, sample)| (id(group), sample))
            .collect()
    }

    fn stratified(samples: &[(GroupId<GROUPS>, i16)]) -> Groups {
        let mut groups = Groups::new(profile());
        for &(group, sample) in samples {
            groups
                .update(group, sample)
                .expect("test corpus has headroom");
        }
        groups
    }

    #[test]
    fn interval_history_of_groups_matches_one_pass_over_the_retained_intervals() {
        let samples = stream();
        let template = Groups::new(profile());
        let mut history = IntervalHistory::<Groups, 2, u32>::new(template);
        // Three intervals of eight; the first is replaced when the third completes.
        for chunk in samples.chunks(8) {
            for &sample in chunk {
                history.update(sample).expect("headroom");
            }
            history.rotate().expect("non-empty interval");
        }
        assert_eq!(
            history.merged_recent(2).expect("two retained intervals"),
            stratified(&samples[8..])
        );
        assert_eq!(
            history.merged_recent(1).expect("one retained interval"),
            stratified(&samples[16..])
        );
        history.update((id(2), 5)).expect("headroom");
        let mut with_active: Vec<_> = samples[16..].to_vec();
        with_active.push((id(2), 5));
        assert_eq!(
            history
                .merged_recent_with_active(1)
                .expect("one retained interval"),
            stratified(&with_active)
        );
    }

    #[test]
    fn descriptor_and_requirements_state_the_group_layout() {
        let groups = Groups::new(profile());
        let descriptor = groups.descriptor();
        assert_eq!(descriptor.groups, GROUPS);
        assert_eq!(descriptor.samples, stratified_descriptor::<u32>());
        assert_eq!(
            descriptor.samples.id.to_string(),
            "org.krabilorean/online/stratified/direct-index-u32/v1"
        );
        assert_eq!(
            stratified_descriptor::<u8>().id.to_string(),
            "org.krabilorean/online/stratified/direct-index-u8/v1"
        );
        assert_eq!(descriptor.samples.history, History::Cumulative);
        assert_eq!(descriptor.samples.complexity, Complexity::Constant);

        let requirements = groups.requirements();
        assert_eq!(requirements.groups, GROUPS);
        assert_eq!(requirements.merges, 2 * GROUPS - 1);
        assert_eq!(requirements.profile_bytes, size_of::<Profile>());
        assert_eq!(requirements.container_bytes, size_of::<Groups>());
        assert!(requirements.container_bytes >= GROUPS * (size_of::<Profile>() + size_of::<u32>()));

        let mut single =
            Stratified::<CoreMergeProfile<Checked, i16>, 1, u32>::new(core_merge_profile());
        assert_eq!(single.requirements().merges, 1);
        let g0 = GroupId::<1>::new(0).expect("in range");
        single.update(g0, 4).expect("headroom");
        let other_single = single;
        single.merge(&other_single).expect("compatible");
        assert_eq!(single.group_samples(g0), 2);
    }
}

mod intervals {
    use super::common::oracle::linear_bin;

    use std::collections::VecDeque;

    use krabilorean::histogram::HistogramBounds;
    use krabilorean::interval::IntervalHistory;
    use krabilorean::metadata::{Complexity, History};
    use krabilorean::policy::Checked;
    use krabilorean::profiles::{
        ActivityMergeProfile, CoreMergeProfile, FullMergeProfile, FullMergeProfileConfig,
        activity_merge_profile, core_merge_profile,
    };
    use krabilorean::{Error, Quality};

    const BINS: usize = 5;

    const LOWER: i16 = -10;

    const UPPER: i16 = 10;

    const THRESHOLD: i16 = 3;

    type Profile = FullMergeProfile<BINS, Checked, i16>;

    #[derive(Debug, Eq, PartialEq)]
    struct Oracle {
        samples: u32,
        minimum: Option<i16>,
        maximum: Option<i16>,
        sum: i64,
        sum_of_squares: u64,
        difference_sum: u64,
        first: Option<i16>,
        last: Option<i16>,
        counts: [u32; BINS],
        below: u32,
        above: u32,
        crossings: u32,
        rising: u32,
        falling: u32,
        first_high: Option<bool>,
        last_high: Option<bool>,
        prefix_run: u32,
        current_run: u32,
        longest_run: u32,
    }

    fn profile() -> Profile {
        let bounds = HistogramBounds::new(LOWER, UPPER).expect("valid test bounds");
        FullMergeProfileConfig::new(bounds, THRESHOLD).build::<BINS, Checked>()
    }

    fn summarized(samples: &[i16]) -> Profile {
        let mut result = profile();
        for &sample in samples {
            result.update(sample).expect("test corpus has headroom");
        }
        result
    }

    fn oracle(samples: &[i16]) -> Oracle {
        let mut result = Oracle {
            samples: samples.len() as u32,
            minimum: None,
            maximum: None,
            sum: 0,
            sum_of_squares: 0,
            difference_sum: 0,
            first: samples.first().copied(),
            last: samples.last().copied(),
            counts: [0; BINS],
            below: 0,
            above: 0,
            crossings: 0,
            rising: 0,
            falling: 0,
            first_high: samples.first().map(|sample| *sample >= THRESHOLD),
            last_high: samples.last().map(|sample| *sample >= THRESHOLD),
            prefix_run: 0,
            current_run: 0,
            longest_run: 0,
        };

        let mut previous = None;
        let mut prefix_open = true;
        for &sample in samples {
            result.minimum = Some(result.minimum.map_or(sample, |value| value.min(sample)));
            result.maximum = Some(result.maximum.map_or(sample, |value| value.max(sample)));
            result.sum += i64::from(sample);
            let widened = i64::from(sample);
            result.sum_of_squares += (widened * widened) as u64;

            if sample < LOWER {
                result.below += 1;
            } else if sample > UPPER {
                result.above += 1;
            } else {
                let index = linear_bin(sample.into(), LOWER.into(), UPPER.into(), BINS);
                result.counts[index] += 1;
            }

            let high = sample >= THRESHOLD;
            if let Some(previous_sample) = previous {
                result.difference_sum +=
                    (i32::from(sample) - i32::from(previous_sample)).unsigned_abs() as u64;
                let previous_high = previous_sample >= THRESHOLD;
                if previous_high != high {
                    result.crossings += 1;
                    if high {
                        result.rising += 1;
                    } else {
                        result.falling += 1;
                    }
                }
            }

            if sample > THRESHOLD {
                result.current_run += 1;
                if prefix_open {
                    result.prefix_run += 1;
                }
                result.longest_run = result.longest_run.max(result.current_run);
            } else {
                prefix_open = false;
                result.current_run = 0;
            }
            previous = Some(sample);
        }
        result
    }

    fn assert_profile(actual: &Profile, samples: &[i16]) {
        let expected = oracle(samples);
        let snapshot = actual.snapshot();
        assert_eq!(
            snapshot.extrema.map(|value| value.samples),
            expected.minimum.map(|_| expected.samples)
        );
        assert_eq!(
            snapshot.extrema.map(|value| value.minimum),
            expected.minimum
        );
        assert_eq!(
            snapshot.extrema.map(|value| value.maximum),
            expected.maximum
        );
        assert_eq!(
            snapshot.extrema.map(|value| value.quality),
            expected.minimum.map(|_| Quality::Complete)
        );

        assert_eq!(
            snapshot.moments.map(|value| value.samples.get()),
            expected.minimum.map(|_| expected.samples)
        );
        assert_eq!(
            snapshot.moments.map(|value| value.sum),
            expected.minimum.map(|_| expected.sum)
        );
        assert_eq!(
            snapshot.moments.map(|value| value.sum_of_squares),
            expected.minimum.map(|_| expected.sum_of_squares)
        );

        assert_eq!(
            snapshot.difference.map(|value| value.samples),
            expected.minimum.map(|_| expected.samples)
        );
        assert_eq!(
            snapshot.difference.map(|value| value.differences),
            expected.minimum.map(|_| expected.samples - 1)
        );
        assert_eq!(
            snapshot.difference.map(|value| value.absolute_sum),
            expected.minimum.map(|_| expected.difference_sum)
        );
        assert_eq!(
            snapshot.difference.map(|value| value.first_sample),
            expected.first
        );
        assert_eq!(
            snapshot.difference.map(|value| value.last_sample),
            expected.last
        );

        assert_eq!(snapshot.histogram.samples, expected.samples);
        assert_eq!(snapshot.histogram.counts, &expected.counts);
        assert_eq!(snapshot.histogram.below, expected.below);
        assert_eq!(snapshot.histogram.above, expected.above);
        assert_eq!(snapshot.histogram.quality, Quality::Complete);

        assert_eq!(
            snapshot.crossings.map(|value| value.samples),
            expected.minimum.map(|_| expected.samples)
        );
        assert_eq!(
            snapshot.crossings.map(|value| value.crossings),
            expected.minimum.map(|_| expected.crossings)
        );
        assert_eq!(
            snapshot.crossings.map(|value| value.rising),
            expected.minimum.map(|_| expected.rising)
        );
        assert_eq!(
            snapshot.crossings.map(|value| value.falling),
            expected.minimum.map(|_| expected.falling)
        );
        assert_eq!(
            snapshot.crossings.map(|value| value.first_high),
            expected.first_high
        );
        assert_eq!(
            snapshot.crossings.map(|value| value.current_high),
            expected.last_high
        );

        assert_eq!(
            snapshot.runs.map(|value| value.samples),
            expected.minimum.map(|_| expected.samples)
        );
        assert_eq!(
            snapshot.runs.map(|value| value.prefix_run),
            expected.minimum.map(|_| expected.prefix_run)
        );
        assert_eq!(
            snapshot.runs.map(|value| value.current_run),
            expected.minimum.map(|_| expected.current_run)
        );
        assert_eq!(
            snapshot.runs.map(|value| value.longest_run),
            expected.minimum.map(|_| expected.longest_run)
        );
    }

    #[test]
    fn every_exact_slot_matches_single_pass_across_adversarial_partitions() {
        let samples = [
            i16::MIN,
            4,
            3,
            8,
            9,
            -11,
            -10,
            10,
            11,
            5,
            6,
            2,
            7,
            i16::MAX,
            -3,
            -3,
            12,
        ];
        let expected = summarized(&samples);

        for first in 0..=samples.len() {
            for second in first..=samples.len() {
                let mut merged = summarized(&samples[..first]);
                merged
                    .merge(&summarized(&samples[first..second]))
                    .expect("compatible profiles");
                merged
                    .merge(&summarized(&samples[second..]))
                    .expect("compatible profiles");
                assert_eq!(merged, expected, "partition {first}, {second}");
                assert_profile(&merged, &samples);
            }
        }
    }

    #[test]
    fn merge_is_ordered_associative_and_identity_preserving() {
        let a = summarized(&[8, 9, 10]);
        let b = summarized(&[2, 3, 4]);
        let c = summarized(&[7, 6, 5]);

        let mut left = a;
        left.merge(&b).expect("compatible");
        left.merge(&c).expect("compatible");

        let mut right_tail = b;
        right_tail.merge(&c).expect("compatible");
        let mut right = a;
        right.merge(&right_tail).expect("compatible");
        assert_eq!(left, right);
        assert_profile(&left, &[8, 9, 10, 2, 3, 4, 7, 6, 5]);

        let empty = profile();
        let before = left;
        left.merge(&empty).expect("empty identity");
        assert_eq!(left, before);
        let mut empty_then = empty;
        empty_then.merge(&before).expect("empty identity");
        assert_eq!(empty_then, before);
    }

    #[test]
    fn incompatible_runtime_configuration_is_transactional() {
        let mut left = summarized(&[1, 2, 3]);
        let before = left;
        let different_bounds =
            FullMergeProfileConfig::new(HistogramBounds::new(-9, UPPER).expect("valid"), THRESHOLD)
                .build::<BINS, Checked>();
        assert_eq!(
            left.merge(&different_bounds),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(left, before);

        let different_threshold = FullMergeProfileConfig::new(
            HistogramBounds::new(LOWER, UPPER).expect("valid"),
            THRESHOLD + 1,
        )
        .build::<BINS, Checked>();
        assert_eq!(
            left.merge(&different_threshold),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(left, before);
    }

    #[test]
    fn named_profiles_are_usable_as_struct_field_types() {
        struct ApplicationState {
            core: CoreMergeProfile<Checked, i16>,
            activity: ActivityMergeProfile<Checked, i16>,
        }

        let mut state = ApplicationState {
            core: core_merge_profile(),
            activity: activity_merge_profile(THRESHOLD),
        };
        state.core.update(7).expect("headroom");
        state.activity.update(7).expect("headroom");
        assert_eq!(state.core.snapshot().moments.expect("defined").sum, 7);
        assert_eq!(
            state.activity.snapshot().runs.expect("defined").longest_run,
            1
        );
    }

    #[test]
    fn interval_rotation_replacement_queries_and_resets_are_exact() {
        let mut history = IntervalHistory::<Profile, 3, u32>::new(profile());
        assert_eq!(history.rotate(), Err(Error::EmptyInput));

        let intervals: [&[i16]; 5] = [&[1, 2], &[8], &[-3, 5, 9], &[4, 4], &[10, -10]];
        for (index, interval) in intervals.iter().enumerate() {
            for &sample in *interval {
                history.update(sample).expect("headroom");
            }
            let rotation = history.rotate().expect("non-empty");
            assert_eq!(rotation.samples.get(), interval.len() as u32);
            assert_eq!(rotation.replaced_oldest, index >= 3);
        }

        assert_eq!(history.status().completed_intervals, 3);
        let stable = history.snapshot();
        assert_eq!(stable.status(), history.status());
        assert_profile(stable.completed_newest(0).expect("newest"), intervals[4]);
        assert_profile(stable.completed_newest(1).expect("middle"), intervals[3]);
        assert_profile(stable.completed_newest(2).expect("oldest"), intervals[2]);
        assert!(stable.completed_newest(3).is_none());
        assert_profile(stable.active(), &[]);

        let recent_two = [intervals[3], intervals[4]].concat();
        assert_profile(&history.merged_recent(2).expect("retained"), &recent_two);
        assert_eq!(history.merged_recent(0), Err(Error::InvalidConfiguration));
        assert_eq!(history.merged_recent(4), Err(Error::CapacityExceeded));

        for sample in [12, 13] {
            history.update(sample).expect("headroom");
        }
        let with_active = [recent_two.as_slice(), &[12, 13]].concat();
        assert_profile(
            &history
                .merged_recent_with_active(2)
                .expect("active plus retained"),
            &with_active,
        );

        // `reset_active` discards only the partial interval: the completed ones stay retained.
        assert_eq!(history.reset_active(), 2);
        assert_eq!(history.status().active_samples, 0);
        assert_eq!(history.status().completed_intervals, 3);
        assert_profile(history.active(), &[]);
        assert_profile(history.completed_newest(0).expect("newest"), intervals[4]);
        assert_profile(history.completed_newest(2).expect("oldest"), intervals[2]);
        assert_profile(
            &history
                .merged_recent_with_active(2)
                .expect("retained, empty active"),
            &recent_two,
        );
        assert_eq!(history.reset_active(), 0);
        history.update(7).expect("headroom");
        assert_profile(history.active(), &[7]);

        history.reset();
        assert_eq!(history.status().active_samples, 0);
        assert_eq!(history.status().completed_intervals, 0);
        assert_eq!(history.merged_recent_with_active(0), Err(Error::EmptyInput));
        history.update(THRESHOLD).expect("configuration retained");
        assert_eq!(
            history
                .active()
                .snapshot()
                .crossings
                .expect("defined")
                .threshold,
            THRESHOLD
        );
    }

    #[test]
    fn interval_history_matches_an_independent_deque_model_after_every_boundary() {
        let mut history = IntervalHistory::<Profile, 4, u32>::new(profile());
        let mut completed: VecDeque<Vec<i16>> = VecDeque::new();
        let mut active = Vec::new();

        for step in 0..80_i32 {
            let sample = (((step * 37 + 11) % 29) - 14) as i16;
            history.update(sample).expect("headroom");
            active.push(sample);
            assert_profile(history.active(), &active);

            if step % 5 == 0 || step % 7 == 3 {
                let expected_samples = active.len() as u32;
                let replacing = completed.len() == 4;
                let rotation = history.rotate().expect("model interval is non-empty");
                assert_eq!(rotation.samples.get(), expected_samples);
                assert_eq!(rotation.replaced_oldest, replacing);
                if replacing {
                    completed.pop_front();
                }
                completed.push_back(core::mem::take(&mut active));

                for horizon in 1..=completed.len() {
                    let expected: Vec<i16> = completed
                        .iter()
                        .skip(completed.len() - horizon)
                        .flatten()
                        .copied()
                        .collect();
                    assert_profile(
                        &history
                            .merged_recent(horizon)
                            .expect("model horizon retained"),
                        &expected,
                    );
                }
            }

            let retained: Vec<i16> = completed.iter().flatten().copied().collect();
            let expected_with_active = [retained.as_slice(), active.as_slice()].concat();
            if !expected_with_active.is_empty() {
                assert_profile(
                    &history
                        .merged_recent_with_active(completed.len())
                        .expect("model history non-empty"),
                    &expected_with_active,
                );
            }
        }
    }

    #[test]
    fn interval_metadata_and_resource_bounds_are_machine_readable() {
        let history = IntervalHistory::<Profile, 4, u32>::new(profile());
        let descriptor = history.descriptor();
        assert_eq!(descriptor.profile.history, History::CallerDefinedIntervals);
        assert_eq!(descriptor.profile.complexity, Complexity::LinearInCapacity);
        assert_eq!(descriptor.retained_intervals, 4);
        assert!(descriptor.manual_rotation);
        assert!(descriptor.replace_oldest);

        let requirements = history.requirements();
        assert_eq!(requirements.retained_intervals, 4);
        assert_eq!(requirements.profile_bytes, core::mem::size_of::<Profile>());
        assert_eq!(requirements.history_bytes, core::mem::size_of_val(&history));
        assert_eq!(
            requirements.snapshot_bytes,
            core::mem::size_of_val(&history.snapshot())
        );
        assert_eq!(requirements.maximum_completed_merges, 4);
        assert_eq!(requirements.maximum_merges_with_active, 5);
    }

    #[test]
    fn single_interval_capacity_replaces_itself_repeatedly() {
        let mut history =
            IntervalHistory::<CoreMergeProfile<Checked, i16>, 1, u32>::new(core_merge_profile());
        for sample in 0_i16..6 {
            history.update(sample).unwrap();
            history.rotate().unwrap();
            assert_eq!(history.status().completed_intervals, 1);
            assert_eq!(
                history
                    .completed_newest(0)
                    .unwrap()
                    .snapshot()
                    .extrema
                    .unwrap()
                    .minimum,
                sample
            );
        }
    }

    #[test]
    fn interval_shape_profile_merges_the_recent_and_active_intervals() {
        type Shape = krabilorean::profiles::ServoIntervalShapeProfile<3, 5, Checked, i16>;
        let profile: Shape = krabilorean::profiles::servo_interval_shape_profile();
        let mut intervals = IntervalHistory::<Shape, 3, u32>::new(profile);
        for value in [1, 2, 5, 4] {
            intervals.update(value).expect("interval update");
        }
        intervals.rotate().expect("rotation");
        for value in [-4, 0, 7] {
            intervals.update(value).expect("interval update");
        }
        let merged = intervals
            .merged_recent_with_active(1)
            .expect("merge histories");
        assert_eq!(
            merged
                .snapshot()
                .higher_moments
                .expect("non-empty")
                .samples
                .get(),
            7
        );
    }
}

mod adaptive_planning {

    use krabilorean::Error;
    use krabilorean::distribution::Quantile;
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::online::{
        EW_VARIANCE_MAX_ALPHA_SHIFT, ExpandOnly, HysteresisMargin,
        MAX_PROVEN_HIGHER_MOMENT_SAMPLES, RetunePolicy, TRANSIENT_MAX_ALPHA_SHIFT,
    };
    use krabilorean::planning::servo_adaptive_plan;
    use krabilorean::policy::Checked;
    use krabilorean::profiles::servo_adaptive_descriptor;

    fn histogram_bounds() -> HistogramBounds<i16> {
        HistogramBounds::new(-20, 20).expect("valid bounds")
    }

    fn median() -> Quantile {
        Quantile::new(1, 2).expect("valid quantile")
    }

    /// Returns whether the plan accepts the dimensions, asserting the descriptor gives the same
    /// verdict because both public entry points must share one validator.
    fn adaptive_dimensions_accepted<
        const ALPHA_SHIFT: u32,
        const SHORT: usize,
        const LONG: usize,
        const LAGS: usize,
        const BINS: usize,
        const CENTROIDS: usize,
        P: RetunePolicy,
    >() -> bool {
        let plan = servo_adaptive_plan::<
            ALPHA_SHIFT,
            SHORT,
            LONG,
            LAGS,
            BINS,
            CENTROIDS,
            Checked,
            P,
            i16,
        >();
        let descriptor =
            servo_adaptive_descriptor::<ALPHA_SHIFT, SHORT, LONG, LAGS, BINS, CENTROIDS, P, i16>(
                histogram_bounds(),
                median(),
            );
        assert_eq!(
            plan.is_ok(),
            descriptor.is_ok(),
            "plan and descriptor disagree"
        );
        if let Err(error) = plan {
            assert_eq!(error, Error::InvalidConfiguration);
        }
        if let Err(error) = descriptor {
            assert_eq!(error, Error::InvalidConfiguration);
        }
        plan.is_ok()
    }

    #[test]
    fn adaptive_alpha_shift_is_limited_by_the_smaller_estimator_maximum() {
        // Both the EW variance and the transient indicator share `ALPHA_SHIFT`, so the plan admits
        // only shifts both estimators accept.
        const MAX: u32 = if EW_VARIANCE_MAX_ALPHA_SHIFT < TRANSIENT_MAX_ALPHA_SHIFT {
            EW_VARIANCE_MAX_ALPHA_SHIFT
        } else {
            TRANSIENT_MAX_ALPHA_SHIFT
        };
        const { assert!(MAX == 62) };
        assert!(adaptive_dimensions_accepted::<0, 2, 4, 1, 1, 3, ExpandOnly>());
        assert!(adaptive_dimensions_accepted::<62, 2, 4, 1, 1, 3, ExpandOnly>());
        assert!(!adaptive_dimensions_accepted::<63, 2, 4, 1, 1, 3, ExpandOnly>());
    }

    #[test]
    fn adaptive_ordinal_windows_need_two_short_samples_within_the_long_window() {
        assert!(!adaptive_dimensions_accepted::<2, 1, 4, 1, 1, 3, ExpandOnly>());
        assert!(adaptive_dimensions_accepted::<2, 2, 2, 1, 1, 3, ExpandOnly>());
        assert!(adaptive_dimensions_accepted::<2, 4, 4, 1, 1, 3, ExpandOnly>());
        assert!(!adaptive_dimensions_accepted::<2, 5, 4, 1, 1, 3, ExpandOnly>());
    }

    #[test]
    fn adaptive_dimensions_need_a_lag_a_bin_and_three_centroids() {
        assert!(!adaptive_dimensions_accepted::<2, 2, 4, 0, 1, 3, ExpandOnly>());
        assert!(!adaptive_dimensions_accepted::<2, 2, 4, 1, 0, 3, ExpandOnly>());
        assert!(!adaptive_dimensions_accepted::<2, 2, 4, 1, 1, 2, ExpandOnly>());
        assert!(adaptive_dimensions_accepted::<2, 2, 4, 1, 1, 3, ExpandOnly>());
    }

    #[test]
    fn adaptive_dimensions_reject_an_invalid_retune_policy() {
        // `HysteresisMargin` needs a trigger inset below half the span.
        assert!(adaptive_dimensions_accepted::<
            2,
            2,
            4,
            1,
            1,
            3,
            HysteresisMargin<49, 10>,
        >());
        assert!(!adaptive_dimensions_accepted::<
            2,
            2,
            4,
            1,
            1,
            3,
            HysteresisMargin<50, 10>,
        >());
    }

    #[test]
    fn adaptive_plan_reports_the_accepted_minimum_dimensions() {
        let plan = servo_adaptive_plan::<62, 2, 2, 1, 1, 3, Checked, ExpandOnly, i16>()
            .expect("minimum dimensions");
        assert_eq!(plan.lags.get(), 1);
        assert_eq!(plan.ordinal_samples.get(), 2);
        assert_eq!(plan.histogram_bins.get(), 1);
        assert_eq!(plan.centroids.get(), 3);
        assert_eq!(
            plan.maximum_updates_before_reset.get(),
            MAX_PROVEN_HIGHER_MOMENT_SAMPLES
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn adaptive_long_window_must_index_with_u32() {
        // Ordinal drift counts each sample's comparisons against the other `LONG - 1` in `u32`; the
        // plan must refuse the dimensions `OrdinalDrift::new` would fail to build.
        const LARGEST: usize = u32::MAX as usize + 1;
        assert!(adaptive_dimensions_accepted::<
            2,
            2,
            LARGEST,
            1,
            1,
            3,
            ExpandOnly,
        >());
        assert!(!adaptive_dimensions_accepted::<
            2,
            2,
            { LARGEST + 1 },
            1,
            1,
            3,
            ExpandOnly,
        >());
    }

    #[test]
    fn adaptive_descriptor_records_each_estimator_history() {
        let descriptor = servo_adaptive_descriptor::<2, 4, 16, 4, 8, 7, ExpandOnly, i16>(
            HistogramBounds::new(i16::MIN, i16::MAX).expect("domain"),
            Quantile::new(3, 4).expect("quantile"),
        )
        .expect("descriptor");
        assert_eq!(
            descriptor.fields[0].history,
            krabilorean::metadata::History::ExponentiallyWeighted { alpha_shift: 2 }
        );
        assert_eq!(
            descriptor.fields[3].history,
            krabilorean::metadata::History::RecentWindow {
                maximum_samples: 16
            }
        );
    }
}

mod presets_and_builders {
    use krabilorean::Error;
    use krabilorean::arithmetic::NearestTiesAway;
    use krabilorean::distribution::Quantile;
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::interval::IntervalHistory;
    use krabilorean::online::{
        AdaptiveBuilder, AdaptiveProcessor, CentroidHistogram, Disabled, EwVariance, ExpandOnly,
        HigherMoments, LagCorrelations, LinearHistogram, MAX_PROVEN_HIGHER_MOMENT_SAMPLES,
        OrdinalDrift, P2Quantile, PositiveDeviation, RetunableHistogram, TransientConfig,
        TransientIndicator,
    };
    use krabilorean::policy::Checked;
    use krabilorean::profiles::{
        AdaptiveProfile, IntervalShapeProfile, adaptive_profile, interval_shape_empty,
        interval_shape_profile,
    };

    use super::common::lcg::lcg32;

    /// A pseudo-random walk with a level shift halfway, so every slot sees a regime change.
    fn stream(len: usize) -> Vec<i16> {
        let mut state = 0x2545_f491_u32;
        (0..len)
            .map(|index| {
                state = lcg32(state);
                let noise = i16::try_from((state >> 22) % 201).expect("fits") - 100;
                if index < len / 2 { noise } else { noise + 400 }
            })
            .collect()
    }

    fn bounds() -> HistogramBounds<i16> {
        HistogramBounds::new(-128, 511).expect("ordered")
    }

    fn median() -> Quantile {
        Quantile::new(1, 2).expect("median")
    }

    fn transient() -> TransientConfig<PositiveDeviation> {
        TransientConfig::new(3, 512).expect("transient")
    }

    #[test]
    fn adaptive_builder_slots_report_what_each_family_reports_alone() {
        let variance = EwVariance::<3, 16, NearestTiesAway, Checked, u32, i16>::new();
        let higher = HigherMoments::<Checked, u32, i16>::new();
        let lags = LagCorrelations::<3, Checked, u32, i16>::new();
        let ordinal = OrdinalDrift::<4, 16, Checked, u32, i16>::new();
        let indicator =
            TransientIndicator::<3, 16, _, NearestTiesAway, Checked, u32, i16>::new(transient())
                .expect("indicator");
        let histogram = LinearHistogram::<8, Checked, u32, i16>::new(bounds());
        let quantile = P2Quantile::<u32, i16>::new(median()).expect("quantile");
        let centroids = CentroidHistogram::<5, Checked, u32, i16>::new();
        let mut processor = AdaptiveBuilder::<i16>::new()
            .variance(variance)
            .higher_moments(higher)
            .lag_correlations(lags)
            .ordinal_drift(ordinal)
            .transient(indicator)
            .histogram(histogram)
            .quantile(quantile)
            .centroids(centroids)
            .build();
        let (mut variance, mut higher, mut lags, mut ordinal) = (variance, higher, lags, ordinal);
        let (mut indicator, mut histogram, mut quantile, mut centroids) =
            (indicator, histogram, quantile, centroids);
        for (step, sample) in stream(400).into_iter().enumerate() {
            processor.update(sample).expect("headroom");
            variance.update(sample).expect("headroom");
            higher.update(sample).expect("headroom");
            lags.update(sample).expect("headroom");
            ordinal.update(sample).expect("headroom");
            indicator.update(sample).expect("headroom");
            histogram.update(sample).expect("headroom");
            quantile.update(sample).expect("headroom");
            centroids.update(sample).expect("headroom");
            let snapshot = processor.snapshot();
            assert_eq!(snapshot.variance, variance.snapshot(), "step {step}");
            assert_eq!(snapshot.higher_moments, higher.snapshot(), "step {step}");
            assert_eq!(snapshot.lag_correlations, lags.snapshot(), "step {step}");
            assert_eq!(snapshot.ordinal_drift, ordinal.snapshot(), "step {step}");
            assert_eq!(snapshot.transient, indicator.snapshot(), "step {step}");
            assert_eq!(snapshot.histogram, histogram.snapshot(), "step {step}");
            assert_eq!(snapshot.quantile, quantile.snapshot(), "step {step}");
            assert_eq!(snapshot.centroids, centroids.snapshot(), "step {step}");
        }
        processor.reset();
        assert_eq!(
            processor,
            AdaptiveProcessor::new(
                EwVariance::new(),
                HigherMoments::new(),
                LagCorrelations::new(),
                OrdinalDrift::new(),
                TransientIndicator::new(transient()).expect("indicator"),
                LinearHistogram::new(bounds()),
                P2Quantile::new(median()).expect("quantile"),
                CentroidHistogram::new(),
            )
        );
    }

    /// A slot that cannot accept a sample fails the whole update, and no other slot advances.
    #[test]
    fn a_full_builder_slot_rejects_the_sample_for_every_slot() {
        let mut processor = AdaptiveBuilder::<i16>::new()
            .higher_moments(HigherMoments::<Checked, u32, i16>::new())
            .lag_correlations(LagCorrelations::<2, Checked, u32, i16>::new())
            .histogram(LinearHistogram::<8, Checked, u8, i16>::new(bounds()))
            .build();
        for sample in [0_i16; 255] {
            processor.update(sample).expect("below the u8 maximum");
        }
        let full = processor;
        assert_eq!(processor.update(1), Err(Error::Overflow));
        assert_eq!(processor, full);
        let snapshot = processor.snapshot();
        assert_eq!(snapshot.higher_moments.expect("samples").samples.get(), 255);
        assert_eq!(snapshot.lag_correlations[0].pairs, 254);
    }

    /// Halves merged in order through the builder's processor equal one pass over the whole stream
    /// for the slots whose merge is exact.
    #[test]
    fn builder_processor_halves_merge_into_one_pass() {
        let build = || {
            AdaptiveBuilder::<i16>::new()
                .higher_moments(HigherMoments::<Checked, u32, i16>::new())
                .lag_correlations(LagCorrelations::<3, Checked, u32, i16>::new())
                .histogram(LinearHistogram::<8, Checked, u32, i16>::new(bounds()))
                .build()
        };
        let samples = stream(300);
        let (mut whole, mut older, mut newer) = (build(), build(), build());
        for (index, &sample) in samples.iter().enumerate() {
            whole.update(sample).expect("headroom");
            if index < 137 {
                older.update(sample).expect("headroom");
            } else {
                newer.update(sample).expect("headroom");
            }
        }
        older.merge(&newer).expect("compatible");
        assert_eq!(older, whole);
    }

    type Profile = AdaptiveProfile<3, 3, 4, 16, 8, 5, PositiveDeviation, ExpandOnly, i16>;

    #[test]
    fn adaptive_profile_slots_match_their_standalone_families() {
        let mut profile: Profile =
            adaptive_profile(bounds(), median(), transient()).expect("profile");
        let mut variance = EwVariance::<3, 16, NearestTiesAway, Checked, u32, i16>::new();
        let mut higher = HigherMoments::<Checked, u32, i16>::new();
        let mut lags = LagCorrelations::<3, Checked, u32, i16>::new();
        let mut ordinal = OrdinalDrift::<4, 16, Checked, u32, i16>::new();
        let mut indicator =
            TransientIndicator::<3, 16, _, NearestTiesAway, Checked, u32, i16>::new(transient())
                .expect("indicator");
        let mut histogram = RetunableHistogram::<8, Checked, ExpandOnly, u32, i16>::new(bounds());
        let mut quantile = P2Quantile::<u32, i16>::new(median()).expect("quantile");
        let mut centroids = CentroidHistogram::<5, Checked, u32, i16>::new();
        for (index, sample) in stream(500).into_iter().enumerate() {
            profile.update(sample).expect("headroom");
            variance.update(sample).expect("headroom");
            higher.update(sample).expect("headroom");
            lags.update(sample).expect("headroom");
            ordinal.update(sample).expect("headroom");
            indicator.update(sample).expect("headroom");
            histogram.update(sample).expect("headroom");
            quantile.update(sample).expect("headroom");
            centroids.update(sample).expect("headroom");
            if index % 125 == 124 {
                assert_eq!(
                    profile.complete_histogram_epoch(),
                    histogram.complete_epoch()
                );
            }
        }
        let snapshot = profile.snapshot();
        assert_eq!(snapshot.variance, variance.snapshot());
        assert_eq!(snapshot.higher_moments, higher.snapshot());
        assert_eq!(snapshot.lag_correlations, lags.snapshot());
        assert_eq!(snapshot.ordinal_drift, ordinal.snapshot());
        assert_eq!(snapshot.transient, indicator.snapshot());
        assert_eq!(snapshot.histogram, histogram.snapshot());
        assert_eq!(snapshot.quantile, quantile.snapshot());
        assert_eq!(snapshot.centroids, centroids.snapshot());
        assert_eq!(snapshot.higher_moments.expect("samples").samples.get(), 500);
    }

    /// Higher-moment sums are proven only up to a bounded sample count, so a transient warm-up
    /// longer than that is refused.
    #[test]
    fn adaptive_profile_refuses_a_warm_up_beyond_the_higher_moment_proof() {
        let at_limit = TransientConfig::new(MAX_PROVEN_HIGHER_MOMENT_SAMPLES, 512).expect("config");
        assert!(
            adaptive_profile::<3, 3, 4, 16, 8, 5, _, ExpandOnly, i16>(bounds(), median(), at_limit)
                .is_ok()
        );
        let beyond =
            TransientConfig::new(MAX_PROVEN_HIGHER_MOMENT_SAMPLES + 1, 512).expect("config");
        assert_eq!(
            adaptive_profile::<3, 3, 4, 16, 8, 5, _, ExpandOnly, i16>(bounds(), median(), beyond),
            Err(Error::InvalidConfiguration)
        );
    }

    /// Retained intervals of the shape profile merge into exactly what one pass over their samples
    /// gives for the moment and lag sums; the centroid summary keeps the exact sample count and
    /// extrema.
    #[test]
    fn interval_shape_history_matches_one_pass_over_the_retained_intervals() {
        let samples = stream(120);
        let mut history = IntervalHistory::<IntervalShapeProfile<3, 5, i16>, 3, u32>::from_empty(
            interval_shape_empty(),
        );
        for chunk in samples.chunks(20) {
            for &sample in chunk {
                history.update(sample).expect("headroom");
            }
            history.rotate().expect("non-empty interval");
        }
        let merged = history.merged_recent(3).expect("three retained intervals");
        let mut one_pass: IntervalShapeProfile<3, 5, i16> = interval_shape_profile();
        for &sample in &samples[60..] {
            one_pass.update(sample).expect("headroom");
        }
        let (merged, one_pass) = (merged.snapshot(), one_pass.snapshot());
        assert_eq!(merged.higher_moments, one_pass.higher_moments);
        assert_eq!(merged.lag_correlations, one_pass.lag_correlations);
        let (merged, one_pass) = (merged.centroids, one_pass.centroids);
        assert_eq!(
            (merged.samples, merged.minimum, merged.maximum),
            (60, one_pass.minimum, one_pass.maximum)
        );
        assert_eq!(
            interval_shape_empty::<3, 5, i16>().into_profile(),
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
        );
    }
}

/// Type-encoded and precomputed bounds and thresholds against runtime ones on the online path.
mod const_sources {
    use const_fixed::FixedI16;
    use const_fixed::types::extra::U8;
    use krabilorean::histogram::{ConstBounds, HistogramBounds, PrecomputedBounds};
    use krabilorean::online::{
        ConstFixedThreshold, ConstThreshold, LinearHistogram, OnlineBuilder, ThresholdCrossings,
        ThresholdRuns,
    };
    use krabilorean::policy::Checked;

    const BINS: usize = 32;

    const LOWER: i16 = -256;

    const UPPER: i16 = 255;

    const RUNTIME: HistogramBounds<i16> = match HistogramBounds::from_i16(LOWER, UPPER) {
        Ok(bounds) => bounds,
        Err(_) => panic!("ordered bounds"),
    };

    const PRECOMPUTED: PrecomputedBounds<BINS, i16> = match PrecomputedBounds::from_i16(RUNTIME) {
        Ok(bounds) => bounds,
        Err(_) => panic!("more values than bins"),
    };

    /// Every `i16` value interleaved with the threshold and its neighbours, so each value is a
    /// fresh crossing and run boundary.
    fn sweep(threshold: i16) -> impl Iterator<Item = i16> {
        (i16::MIN..=i16::MAX).flat_map(move |value| [value, threshold, threshold.wrapping_sub(1)])
    }

    #[test]
    fn const_and_runtime_construction_give_the_same_precomputed_bounds() {
        let runtime = PrecomputedBounds::<BINS, i16>::new(
            HistogramBounds::new(LOWER, UPPER).expect("ordered"),
        )
        .expect("more values than bins");
        assert_eq!(PRECOMPUTED, runtime);
        assert_eq!(runtime.bounds(), RUNTIME);
    }

    #[test]
    fn every_bounds_representation_bins_every_i16_value_alike() {
        let mut runtime = LinearHistogram::<BINS, Checked, u32, i16>::new(RUNTIME);
        let mut precomputed = LinearHistogram::<BINS, Checked, u32, i16, _>::new(PRECOMPUTED);
        let mut constant =
            LinearHistogram::<BINS, Checked, u32, i16, ConstBounds<-256, 255>>::new(ConstBounds);
        for value in i16::MIN..=i16::MAX {
            runtime.update(value).expect("headroom");
            precomputed.update(value).expect("headroom");
            constant.update(value).expect("headroom");
            assert_eq!(precomputed.snapshot(), runtime.snapshot(), "{value}");
            assert_eq!(constant.snapshot(), runtime.snapshot(), "{value}");
        }
        // 512 in-range values over 32 bins put 16 in each; the rest fall outside.
        let snapshot = runtime.snapshot();
        assert!(snapshot.counts.iter().all(|&count| count == 16));
        assert_eq!(
            (snapshot.below, snapshot.above),
            (32_768 - 256, 32_768 - 256)
        );
        assert_eq!(constant.descriptor(), runtime.descriptor());
    }

    #[test]
    fn const_threshold_matches_a_runtime_threshold_on_every_i16_value() {
        let mut runtime = OnlineBuilder::<i16>::new()
            .threshold_crossings::<Checked, u32>(-300)
            .threshold_runs::<Checked, u32>(-300)
            .linear_histogram::<BINS, Checked, u32>(RUNTIME)
            .build();
        let mut constant = OnlineBuilder::<i16>::new()
            .threshold_crossings_with::<Checked, u32, _>(ConstThreshold::<-300>)
            .threshold_runs_with::<Checked, u32, _>(ConstThreshold::<-300>)
            .linear_histogram_with::<BINS, Checked, u32, _>(ConstBounds::<-256, 255>)
            .build();
        let mut standalone =
            ThresholdCrossings::<Checked, u32, i16, ConstThreshold<-300>>::new(ConstThreshold);
        for sample in sweep(-300) {
            runtime.update(sample).expect("headroom");
            constant.update(sample).expect("headroom");
            standalone.update(sample).expect("headroom");
        }
        let (constant, runtime) = (constant.snapshot(), runtime.snapshot());
        assert_eq!(constant.crossings, runtime.crossings);
        assert_eq!(constant.runs, runtime.runs);
        assert_eq!(constant.histogram, runtime.histogram);
        assert_eq!(runtime.crossings, standalone.snapshot());
        let crossings = standalone.snapshot().expect("samples");
        assert_eq!(crossings.threshold, -300);
        assert_eq!(crossings.rising, crossings.falling);
    }

    #[test]
    fn const_fixed_threshold_matches_a_runtime_threshold_on_every_raw_value() {
        type Amps = FixedI16<U8>;
        type Limit = krabilorean::const_fixed_threshold!(Amps, "-1.5");
        let threshold = Amps::from_bits(-384);
        let mut runtime_crossings = ThresholdCrossings::<Checked, u32, Amps>::new(threshold);
        let mut runtime_runs = ThresholdRuns::<Checked, u32, Amps>::new(threshold);
        let mut crossings = ThresholdCrossings::<Checked, u32, Amps, Limit>::new(Limit::NEW);
        let mut runs = ThresholdRuns::<Checked, u32, Amps, Limit>::new(Limit::NEW);
        assert_eq!(Limit::NEW, ConstFixedThreshold::<Amps, -384>::new());
        for raw in sweep(-384) {
            let sample = Amps::from_bits(raw);
            runtime_crossings.update(sample).expect("headroom");
            runtime_runs.update(sample).expect("headroom");
            crossings.update(sample).expect("headroom");
            runs.update(sample).expect("headroom");
            assert_eq!(crossings.snapshot(), runtime_crossings.snapshot(), "{raw}");
            assert_eq!(runs.snapshot(), runtime_runs.snapshot(), "{raw}");
        }
        assert_eq!(crossings.descriptor(), runtime_crossings.descriptor());
    }
}

/// `Saturating` narrow counters inside composed processors and interval histories: once a counter
/// passes its maximum, the slot's snapshot reports `Saturated`, and every field that counter does
/// not feed equals a `Checked` `u32` reference over the same samples.
mod saturation {
    use krabilorean::Quality;
    use krabilorean::arithmetic::NearestTiesAway;
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::interval::IntervalHistory;
    use krabilorean::online::{
        AdaptiveBuilder, EwVariance, HigherMoments, LagCorrelations, LinearHistogram, OnlineBuilder,
    };
    use krabilorean::policy::{Checked, Saturating};

    /// Period three: one high sample, then two low ones.
    fn stream(len: usize) -> impl Iterator<Item = i16> {
        (0..len).map(|index| if index % 3 == 0 { 10 } else { -10 })
    }

    fn bounds() -> HistogramBounds<i16> {
        HistogramBounds::new(-16, 15).expect("ordered")
    }

    #[test]
    fn a_saturated_online_processor_keeps_every_unsaturated_field_exact() {
        let mut saturating = OnlineBuilder::<i16>::new()
            .extrema::<Saturating, u8>()
            .moments::<Saturating, u8>()
            .successive_difference::<Saturating, u8>()
            .linear_histogram::<4, Saturating, u8>(bounds())
            .threshold_crossings::<Saturating, u8>(0)
            .threshold_runs::<Saturating, u8>(0)
            .build();
        let mut reference = OnlineBuilder::<i16>::new()
            .extrema::<Checked, u32>()
            .moments::<Checked, u32>()
            .successive_difference::<Checked, u32>()
            .linear_histogram::<4, Checked, u32>(bounds())
            .threshold_crossings::<Checked, u32>(0)
            .threshold_runs::<Checked, u32>(0)
            .build();
        for sample in stream(300) {
            saturating.update(sample).expect("saturating accepts");
            reference.update(sample).expect("headroom");
        }
        let (snapshot, exact) = (saturating.snapshot(), reference.snapshot());

        let (extrema, exact_extrema) = (snapshot.extrema.unwrap(), exact.extrema.unwrap());
        assert_eq!(extrema.quality, Quality::Saturated);
        assert_eq!(extrema.samples, u8::MAX);
        assert_eq!(
            (extrema.minimum, extrema.maximum),
            (exact_extrema.minimum, exact_extrema.maximum)
        );

        let (moments, exact_moments) = (snapshot.moments.unwrap(), exact.moments.unwrap());
        assert_eq!(moments.quality, Quality::Saturated);
        assert_eq!(moments.samples.get(), u8::MAX);
        assert_eq!(moments.sum, exact_moments.sum);
        assert_eq!(moments.sum_of_squares, exact_moments.sum_of_squares);
        assert_eq!(moments.mean(), None);

        let (difference, exact_difference) =
            (snapshot.difference.unwrap(), exact.difference.unwrap());
        assert_eq!(difference.quality, Quality::Saturated);
        assert_eq!(difference.absolute_sum, exact_difference.absolute_sum);
        assert_eq!(
            (difference.first_sample, difference.last_sample),
            (exact_difference.first_sample, exact_difference.last_sample)
        );

        // 100 samples of 10 and 200 of -10: neither bin passes 255, but the total does.
        let (histogram, exact_histogram) = (snapshot.histogram, exact.histogram);
        assert_eq!(histogram.quality, Quality::Saturated);
        assert_eq!(histogram.samples, u8::MAX);
        let widened: Vec<u32> = histogram.counts.iter().map(|&c| u32::from(c)).collect();
        assert_eq!(widened, exact_histogram.counts);
        assert_eq!(widened, [200, 0, 0, 100]);

        // 100 falls and 99 rises: 199 crossings stay below 255.
        let (crossings, exact_crossings) = (snapshot.crossings.unwrap(), exact.crossings.unwrap());
        assert_eq!(crossings.quality, Quality::Saturated);
        assert_eq!(
            (
                u32::from(crossings.crossings),
                u32::from(crossings.rising),
                u32::from(crossings.falling)
            ),
            (
                exact_crossings.crossings,
                exact_crossings.rising,
                exact_crossings.falling
            )
        );
        assert_eq!(exact_crossings.crossings, 199);

        let (runs, exact_runs) = (snapshot.runs.unwrap(), exact.runs.unwrap());
        assert_eq!(runs.quality, Quality::Saturated);
        assert_eq!(
            (
                u32::from(runs.prefix_run),
                u32::from(runs.current_run),
                u32::from(runs.longest_run)
            ),
            (
                exact_runs.prefix_run,
                exact_runs.current_run,
                exact_runs.longest_run
            )
        );
    }

    #[test]
    fn a_saturated_adaptive_processor_keeps_every_unsaturated_field_exact() {
        let mut saturating = AdaptiveBuilder::<i16>::new()
            .variance(EwVariance::<3, 16, NearestTiesAway, Saturating, u8, i16>::new())
            .higher_moments(HigherMoments::<Saturating, u8, i16>::new())
            .lag_correlations(LagCorrelations::<2, Saturating, u8, i16>::new())
            .histogram(LinearHistogram::<4, Saturating, u8, i16>::new(bounds()))
            .build();
        let mut reference = AdaptiveBuilder::<i16>::new()
            .variance(EwVariance::<3, 16, NearestTiesAway, Checked, u32, i16>::new())
            .higher_moments(HigherMoments::<Checked, u32, i16>::new())
            .lag_correlations(LagCorrelations::<2, Checked, u32, i16>::new())
            .histogram(LinearHistogram::<4, Checked, u32, i16>::new(bounds()))
            .build();
        for sample in stream(300) {
            saturating.update(sample).expect("saturating accepts");
            reference.update(sample).expect("headroom");
        }
        let (snapshot, exact) = (saturating.snapshot(), reference.snapshot());

        let (variance, exact_variance) = (snapshot.variance.unwrap(), exact.variance.unwrap());
        // The exponentially weighted estimate is approximate whatever its counter does.
        assert_eq!(variance.quality, Quality::ApproximateSaturated);
        assert_eq!(exact_variance.quality, Quality::Approximate);
        assert_eq!(variance.samples.get(), u8::MAX);
        assert_eq!(
            (variance.mean_q, variance.variance_q),
            (exact_variance.mean_q, exact_variance.variance_q)
        );

        let (higher, exact_higher) = (
            snapshot.higher_moments.unwrap(),
            exact.higher_moments.unwrap(),
        );
        assert!(higher.quality.is_saturated());
        assert_eq!(
            (higher.sum, higher.sum_of_squares),
            (exact_higher.sum, exact_higher.sum_of_squares)
        );

        for (lag, exact_lag) in snapshot
            .lag_correlations
            .iter()
            .zip(&exact.lag_correlations)
        {
            assert!(lag.quality.is_saturated());
            assert_eq!(
                (lag.older_sum, lag.newer_sum, lag.product_sum),
                (
                    exact_lag.older_sum,
                    exact_lag.newer_sum,
                    exact_lag.product_sum
                )
            );
        }

        assert_eq!(snapshot.histogram.quality, Quality::Saturated);
        let widened: Vec<u32> = snapshot
            .histogram
            .counts
            .iter()
            .map(|&count| u32::from(count))
            .collect();
        assert_eq!(widened, exact.histogram.counts);
    }

    /// Two unsaturated intervals of 200 samples merge past the `u8` maximum: the merged profile
    /// reports `Saturated`, keeps the exact extrema and sums, and a single interval stays complete.
    #[test]
    fn merging_unsaturated_intervals_past_the_counter_maximum_saturates_the_result() {
        let saturating = OnlineBuilder::<i16>::new()
            .extrema::<Saturating, u8>()
            .moments::<Saturating, u8>()
            .threshold_crossings::<Saturating, u8>(0)
            .build();
        let reference = OnlineBuilder::<i16>::new()
            .extrema::<Checked, u32>()
            .moments::<Checked, u32>()
            .threshold_crossings::<Checked, u32>(0)
            .build();
        let mut history = IntervalHistory::<_, 2, u32>::new(saturating);
        let mut exact = IntervalHistory::<_, 2, u32>::new(reference);
        let samples: Vec<i16> = stream(400).map(|x| x + 1).collect();
        for chunk in samples.chunks(200) {
            for &sample in chunk {
                history.update(sample).expect("headroom");
                exact.update(sample).expect("headroom");
            }
            history.rotate().expect("non-empty");
            exact.rotate().expect("non-empty");
        }
        let newest = history.completed_newest(0).expect("retained").snapshot();
        assert_eq!(newest.extrema.unwrap().quality, Quality::Complete);
        assert_eq!(newest.moments.unwrap().quality, Quality::Complete);

        let merged = history.merged_recent(2).expect("two intervals");
        let exact_merged = exact.merged_recent(2).expect("two intervals");
        let (snapshot, exact_snapshot) = (merged.snapshot(), exact_merged.snapshot());
        let (extrema, exact_extrema) = (snapshot.extrema.unwrap(), exact_snapshot.extrema.unwrap());
        assert_eq!(extrema.quality, Quality::Saturated);
        assert_eq!(
            (extrema.minimum, extrema.maximum),
            (exact_extrema.minimum, exact_extrema.maximum)
        );
        let (moments, exact_moments) = (snapshot.moments.unwrap(), exact_snapshot.moments.unwrap());
        assert_eq!(moments.quality, Quality::Saturated);
        assert_eq!(moments.sum, exact_moments.sum);
        let (crossings, exact_crossings) = (
            snapshot.crossings.unwrap(),
            exact_snapshot.crossings.unwrap(),
        );
        assert_eq!(crossings.quality, Quality::Saturated);
        assert_eq!(
            (u32::from(crossings.rising), u32::from(crossings.falling)),
            (exact_crossings.rising, exact_crossings.falling)
        );
        // The merged crossing count passes 255 too, and holds there.
        assert!(exact_crossings.crossings > 255);
        assert_eq!(crossings.crossings, u8::MAX);
    }
}
