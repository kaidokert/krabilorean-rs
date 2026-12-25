//! Rolling engines and feature-bank components against independent deque, map, and batch models.

mod common;

mod rolling {
    use super::common::oracle::{power_bucket, q30};
    use krabilorean::histogram::{ConstBounds, PrecomputedBounds};
    use krabilorean::rolling::distribution::RollingDistributionKind;
    use krabilorean::rolling::linear_rolling_profile_with;

    use std::collections::VecDeque;

    use krabilorean::distribution::ExactDistributionQueries;
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::online::{ExactCategoricalSnapshot, HistogramSnapshot};
    use krabilorean::policy::Checked;
    use krabilorean::rolling::distribution::RollingPowerOfTwoHistogram;
    use krabilorean::rolling::{
        DeferredRolling, DeferredWorkspace, EagerRolling, HorizonResult, LagAutocorrelation,
        RollingProfile, RollingScalars, categorical_rolling_profile, linear_rolling_profile,
        power_of_two_rolling_profile, scalar_rolling_profile,
    };
    use krabilorean::sample::HistogramWord;
    use krabilorean::view::SampleView;
    use krabilorean::{Error, Quality};

    fn retained_suffix(model: &VecDeque<i16>, horizon: usize) -> Vec<i16> {
        let skip = model.len().saturating_sub(horizon);
        model.iter().skip(skip).copied().collect()
    }

    fn collect_view<V: SampleView<i16> + ?Sized>(view: &V) -> Vec<i16> {
        (0..view.len())
            .map(|index| view.sample(index).expect("valid production view"))
            .collect()
    }

    fn assert_scalars(actual: Option<RollingScalars<i16>>, samples: &[i16], threshold: i16) {
        if samples.is_empty() {
            assert_eq!(actual, None);
            return;
        }
        let actual = actual.expect("non-empty");
        assert_eq!(actual.samples.get(), samples.len() as u32);
        assert_eq!(actual.quality, Quality::Complete);

        let minimum = *samples.iter().min().expect("non-empty");
        let maximum = *samples.iter().max().expect("non-empty");
        let sum: i128 = samples.iter().map(|value| i128::from(*value)).sum();
        let sum_of_squares: u128 = samples
            .iter()
            .map(|value| {
                let wide = i128::from(*value);
                u128::try_from(wide * wide).expect("square nonnegative")
            })
            .sum();
        assert_eq!(actual.extrema.minimum, minimum);
        assert_eq!(actual.extrema.maximum, maximum);
        assert_eq!(i128::from(actual.sum), sum);
        assert_eq!(u128::from(actual.sum_of_squares), sum_of_squares);
        let n = samples.len() as u128;
        let variance = actual.population_variance;
        assert_eq!(
            u128::from(variance.numerator),
            n * sum_of_squares - sum.unsigned_abs().pow(2)
        );
        assert_eq!(u128::from(variance.denominator.get()), n * n);

        let differences: Vec<u64> = samples
            .windows(2)
            .map(|pair| u64::from((i32::from(pair[1]) - i32::from(pair[0])).unsigned_abs()))
            .collect();
        assert_eq!(actual.differences.differences, differences.len() as u32);
        assert_eq!(
            actual.differences.absolute_sum,
            differences.iter().sum::<u64>()
        );

        let mut crossings = 0u32;
        let mut rising = 0u32;
        let mut falling = 0u32;
        for pair in samples.windows(2) {
            let left = pair[0] >= threshold;
            let right = pair[1] >= threshold;
            if left != right {
                crossings += 1;
                if right {
                    rising += 1;
                } else {
                    falling += 1;
                }
            }
        }
        assert_eq!(actual.crossings.crossings, crossings);
        assert_eq!(actual.crossings.rising, rising);
        assert_eq!(actual.crossings.falling, falling);

        let prefix = samples
            .iter()
            .take_while(|value| **value > threshold)
            .count() as u32;
        let suffix = samples
            .iter()
            .rev()
            .take_while(|value| **value > threshold)
            .count() as u32;
        let mut longest = 0u32;
        let mut current = 0u32;
        for sample in samples {
            if *sample > threshold {
                current += 1;
                longest = longest.max(current);
            } else {
                current = 0;
            }
        }
        assert_eq!(actual.runs.prefix, prefix);
        assert_eq!(actual.runs.suffix, suffix);
        assert_eq!(actual.runs.longest, longest);

        if samples.len() < 2 {
            assert_eq!(actual.trend, None);
        } else {
            let n = samples.len() as i128;
            let sum_i: i128 = (0..samples.len()).map(|index| index as i128).sum();
            let sum_i2: i128 = (0..samples.len())
                .map(|index| (index as i128) * (index as i128))
                .sum();
            let sum_ix: i128 = samples
                .iter()
                .enumerate()
                .map(|(index, value)| (index as i128) * i128::from(*value))
                .sum();
            let denominator = n * sum_i2 - sum_i * sum_i;
            let trend = actual.trend.expect("at least two samples");
            assert_eq!(i128::from(trend.slope.numerator), n * sum_ix - sum_i * sum);
            assert_eq!(i128::from(trend.slope.denominator.get()), denominator);
            assert_eq!(
                i128::from(trend.intercept.numerator),
                sum * sum_i2 - sum_i * sum_ix
            );
            assert_eq!(i128::from(trend.intercept.denominator.get()), denominator);
        }
    }

    fn assert_lags<const LAGS: usize>(
        actual: &[krabilorean::rolling::SelectedLag<i16>; LAGS],
        samples: &[i16],
        selected: &[u8; LAGS],
    ) {
        let n = samples.len();
        let sum: i128 = samples.iter().map(|value| i128::from(*value)).sum();
        let centered: Vec<i128> = samples
            .iter()
            .map(|value| (n as i128) * i128::from(*value) - sum)
            .collect();
        let energy: i128 = centered.iter().map(|value| value * value).sum();
        for (index, lag) in selected.iter().copied().enumerate() {
            let result = actual.get(index).expect("configured lag");
            assert_eq!(result.lag, lag);
            let lag = usize::from(lag);
            if lag >= n {
                assert_eq!(result.pairs, 0);
                assert_eq!(result.covariance, None);
                assert_eq!(
                    result.autocorrelation,
                    LagAutocorrelation::InsufficientPairs
                );
                continue;
            }
            let pairs = n - lag;
            let cross: i128 = (0..pairs)
                .map(|position| centered[position] * centered[position + lag])
                .sum();
            assert_eq!(result.pairs, pairs as u32);
            assert_eq!(i128::from(result.centered_product_sum), cross);
            let covariance = result.covariance.expect("pair exists");
            assert_eq!(i128::from(covariance.numerator), cross);
            assert_eq!(
                i128::from(covariance.denominator.get()),
                (n as i128) * (n as i128) * (pairs as i128)
            );
            if energy == 0 {
                assert_eq!(result.autocorrelation, LagAutocorrelation::ZeroVariance);
            } else {
                let expected = q30(cross, energy);
                assert_eq!(
                    result.autocorrelation,
                    LagAutocorrelation::Defined {
                        value_q30: expected,
                        quality: Quality::Approximate,
                    }
                );
            }
        }
    }

    fn assert_power_result<const LAGS: usize>(
        result: HorizonResult<'_, RollingPowerOfTwoHistogram<32, u32, i16>, LAGS, i16>,
        samples: &[i16],
        threshold: i16,
        lags: &[u8; LAGS],
    ) {
        assert_scalars(result.scalars, samples, threshold);
        assert_lags(result.lags, samples, lags);
        let mut counts = [0u32; <i16 as HistogramWord>::POWER_OF_TWO_CELLS];
        for sample in samples {
            counts[power_bucket(*sample)] += 1;
        }
        assert_eq!(*result.distribution.counts, counts);
        assert_eq!(result.distribution.samples, samples.len() as u32);
    }

    #[test]
    fn eager_and_deferred_match_independent_oracles_through_wraps_and_regimes() {
        const CAPACITY: usize = 16;
        const HORIZONS: usize = 3;
        const LAGS: usize = 4;
        const HORIZON_LENGTHS: [usize; HORIZONS] = [3, 7, 16];
        const SELECTED_LAGS: [u8; LAGS] = [0, 1, 3, 7];
        const THRESHOLD: i16 = 2;

        let eager_profile =
            power_of_two_rolling_profile::<32, LAGS, u32, i16>(THRESHOLD, SELECTED_LAGS)
                .expect("valid");
        let deferred_profile = eager_profile;
        let workspace_profile = eager_profile;
        let mut eager_storage = [0i16; CAPACITY];
        let mut deferred_storage = [0i16; CAPACITY];
        let mut eager = EagerRolling::<_, _, _, _, Checked, u64, _>::new(
            &mut eager_storage,
            HORIZON_LENGTHS,
            eager_profile,
        )
        .expect("valid eager engine");
        let mut deferred = DeferredRolling::<_, _, _, _, Checked, u64, _>::new(
            &mut deferred_storage,
            HORIZON_LENGTHS,
            deferred_profile,
        )
        .expect("valid deferred engine");
        let mut workspace = DeferredWorkspace::new(&workspace_profile);
        let signal = [
            0,
            2,
            3,
            4,
            -1,
            2,
            i16::MAX,
            i16::MIN,
            7,
            7,
            7,
            -8,
            -4,
            0,
            4,
            8,
            12,
            -12,
            1,
            2,
            3,
            4,
            -20,
            -20,
            30,
            30,
            30,
            -30,
            0,
            0,
            0,
            9,
            -9,
            5,
            5,
            5,
            5,
            -2,
            -3,
            14,
        ];
        let mut model = VecDeque::new();

        for sample in signal {
            eager.update(sample).expect("headroom proven");
            deferred.update(sample).expect("headroom proven");
            if model.len() == CAPACITY {
                model.pop_front();
            }
            model.push_back(sample);

            assert_eq!(eager.status(), deferred.status());
            for (horizon, configured) in HORIZON_LENGTHS.iter().copied().enumerate() {
                let expected = retained_suffix(&model, configured);
                {
                    let snapshot = eager.snapshot();
                    let view = snapshot.horizon_view(horizon).expect("valid horizon");
                    assert_eq!(collect_view(&view), expected);
                    let result = snapshot.horizon(horizon).expect("cached horizon");
                    assert_power_result(result, &expected, THRESHOLD, &SELECTED_LAGS);
                }
                {
                    let snapshot = deferred.snapshot();
                    let view = snapshot.horizon_view(horizon).expect("valid horizon");
                    assert_eq!(collect_view(&view), expected);
                }
                let result = deferred
                    .evaluate(horizon, &mut workspace)
                    .expect("exact deferred evaluation");
                assert_power_result(result, &expected, THRESHOLD, &SELECTED_LAGS);
            }
        }
    }

    #[test]
    fn categorical_failures_and_reconfiguration_are_transactional() {
        const CAPACITY: usize = 4;
        const LAGS: usize = 1;
        let profile = categorical_rolling_profile::<2, LAGS, u32, i16>(0, [0]).expect("valid");
        let mut eager_storage = [0i16; CAPACITY];
        let mut eager =
            EagerRolling::<_, _, _, _, Checked, u64, _>::new(&mut eager_storage, [2, 3], profile)
                .expect("valid");
        eager.update(1).expect("fits");
        eager.update(2).expect("fits");
        let status_before = eager.status();
        let raw_before = {
            let snapshot = eager.snapshot();
            collect_view(&snapshot.horizon_view(1).expect("valid"))
        };
        let cached_before = eager.snapshot().horizon(1).expect("valid").scalars;
        assert_eq!(eager.update(3), Err(Error::CapacityExceeded));
        assert_eq!(eager.status(), status_before);
        assert_eq!(
            collect_view(&eager.snapshot().horizon_view(1).expect("valid")),
            raw_before
        );
        assert_eq!(
            eager.snapshot().horizon(1).expect("valid").scalars,
            cached_before
        );

        let changed = eager.reconfigure([1, 2]).expect("valid retained suffixes");
        assert!(changed.changed);
        assert_eq!(changed.configuration_epoch, 1);
        eager.update(3).expect("two-key horizons fit");
        let status_before = eager.status();
        let cached_before = eager.snapshot().horizon(1).expect("valid").scalars;
        assert_eq!(eager.reconfigure([2, 3]), Err(Error::CapacityExceeded));
        assert_eq!(eager.status(), status_before);
        assert_eq!(
            eager.snapshot().horizon(1).expect("valid").scalars,
            cached_before
        );
        assert_eq!(eager.reconfigure([2, 2]), Err(Error::InvalidConfiguration));
        assert_eq!(eager.status(), status_before);

        let reset = eager.reset().expect("representable revision");
        assert!(reset.changed);
        assert_eq!(reset.cleared_samples, 3);
        assert_eq!(eager.status().retained_samples, 0);
        assert_eq!(eager.status().configuration_epoch, 1);
        assert_eq!(eager.snapshot().horizon(0).expect("valid").scalars, None);

        let deferred_profile = profile;
        let workspace_profile = profile;
        let mut deferred_storage = [0i16; CAPACITY];
        let mut deferred = DeferredRolling::<_, _, _, _, Checked, u64, _>::new(
            &mut deferred_storage,
            [2, 3],
            deferred_profile,
        )
        .expect("valid");
        let mut workspace = DeferredWorkspace::new(&workspace_profile);
        deferred.update(1).expect("constant ingestion");
        deferred.update(2).expect("constant ingestion");
        let committed = deferred.evaluate(1, &mut workspace).expect("two keys fit");
        assert_eq!(committed.scalars.expect("non-empty").samples.get(), 2);
        deferred
            .update(3)
            .expect("deferred ingestion does not classify");
        let before_workspace = workspace.snapshot().scalars;
        assert_eq!(
            deferred.evaluate(1, &mut workspace),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(workspace.snapshot().scalars, before_workspace);
        assert_eq!(deferred.status().retained_samples, 3);
    }

    fn assert_linear_counts(snapshot: HistogramSnapshot<'_, 4, u32, i16>, samples: &[i16]) {
        let mut expected = [0u32; 4];
        let mut below = 0u32;
        let mut above = 0u32;
        for sample in samples {
            if *sample < -4 {
                below += 1;
            } else if *sample > 3 {
                above += 1;
            } else {
                expected[((i32::from(*sample) + 4) / 2) as usize] += 1;
            }
        }
        assert_eq!(snapshot.counts, &expected);
        assert_eq!(snapshot.below, below);
        assert_eq!(snapshot.above, above);
        let all_buckets = [
            below,
            expected[0],
            expected[1],
            expected[2],
            expected[3],
            above,
        ];
        let mut expected_mode: Option<(usize, u32)> = None;
        for (index, &count) in all_buckets.iter().enumerate() {
            if count > 0 && expected_mode.is_none_or(|(_, best)| count > best) {
                expected_mode = Some((index, count));
            }
        }
        let actual_mode = snapshot
            .mode()
            .expect("reconciled")
            .map(|mode| (mode.index, mode.count.get()));
        assert_eq!(actual_mode, expected_mode);
    }

    #[test]
    fn linear_distribution_and_requirements_cover_both_personalities() {
        let bounds = HistogramBounds::new(-4, 3).expect("valid");
        let profile = linear_rolling_profile::<4, 2, u32, i16>(0, bounds, [0, 2]).expect("valid");
        let mut storage = [0i16; 8];
        let mut eager =
            EagerRolling::<_, _, _, _, Checked, u64, _>::new(&mut storage, [3, 8], profile)
                .expect("valid");
        for sample in [-8, -4, -3, 0, 3, 4, 7, -1, 2, 2] {
            eager.update(sample).expect("exact");
        }
        let expected = [-3, 0, 3, 4, 7, -1, 2, 2];
        let snapshot = eager.snapshot();
        assert_linear_counts(snapshot.horizon(1).expect("valid").distribution, &expected);
        let requirements = eager.requirements();
        assert_eq!(requirements.ring_bytes, 16);
        assert_eq!(requirements.workspace_bytes, 0);
        assert!(requirements.cache_bytes > 0);
        assert_eq!(requirements.distribution_slots, 6);
        assert!(requirements.maximum_eager_update_reads > 0);
        let horizon = eager.horizon_requirements(1).expect("valid");
        assert_eq!(horizon.configured_samples, 8);
        assert_eq!(horizon.current_samples, 8);
        assert_eq!(horizon.evaluation.distribution_reads, 8);
        assert!(horizon.state_bytes > horizon.result_bytes);
        let descriptor = eager.descriptor();
        assert_eq!(descriptor.profile, krabilorean::metadata::ROLLING_WINDOW);
        assert_eq!(descriptor.capacity, 8);
        assert_eq!(descriptor.horizons, [3, 8]);
        assert_eq!(descriptor.threshold, 0);
        assert_eq!(descriptor.selected_lags, [0, 2]);
        assert_eq!(descriptor.distribution, requirements.distribution);
        assert_eq!(descriptor.distribution_slots, 6);

        let scalar = scalar_rolling_profile(0, [0u8, 2]).expect("valid");
        let mut deferred_storage = [0i16; 8];
        let deferred = DeferredRolling::<_, _, _, _, Checked, u64, _>::new(
            &mut deferred_storage,
            [3, 8],
            scalar,
        )
        .expect("valid");
        let requirements = deferred.requirements();
        assert!(requirements.workspace_bytes > 0);
        assert_eq!(requirements.cache_bytes, 0);
        assert_eq!(requirements.maximum_eager_update_reads, 0);
    }

    #[test]
    fn deferred_workspace_snapshots_the_profile_that_produced_its_state() {
        let initial_bounds = HistogramBounds::new(-10, 10).expect("valid");
        let producer_bounds = HistogramBounds::new(0, 7).expect("valid");
        let initial_profile =
            linear_rolling_profile::<4, 1, u32, i16>(-9, initial_bounds, [1]).expect("valid");
        let producer_profile =
            linear_rolling_profile::<4, 1, u32, i16>(3, producer_bounds, [0]).expect("valid");
        let mut workspace = DeferredWorkspace::new(&initial_profile);
        assert_eq!(workspace.snapshot().scalars, None);
        assert_eq!(workspace.snapshot().lags[0].lag, 1);
        assert_eq!(workspace.snapshot().distribution.bounds, initial_bounds);

        let mut storage = [0_i16; 4];
        let mut engine = DeferredRolling::<_, _, _, _, Checked, u64, _>::new(
            &mut storage,
            [4],
            producer_profile,
        )
        .expect("valid");
        engine.update(2).expect("headroom");
        engine.update(5).expect("headroom");
        {
            let result = engine
                .evaluate(0, &mut workspace)
                .expect("exact evaluation");
            assert_eq!(result.scalars.expect("non-empty").crossings.threshold, 3);
            assert_eq!(result.lags[0].lag, 0);
            assert_eq!(result.distribution.bounds, producer_bounds);
        }
        let committed = workspace.snapshot();
        assert_eq!(committed.scalars.expect("non-empty").crossings.threshold, 3);
        assert_eq!(committed.lags[0].lag, 0);
        assert_eq!(committed.distribution.bounds, producer_bounds);
    }

    #[test]
    fn invalid_runtime_configuration_is_rejected() {
        let duplicate_lags =
            RollingProfile::new(0, RollingPowerOfTwoHistogram::<32, u32, i16>::new(), [1, 1]);
        assert_eq!(duplicate_lags, Err(Error::InvalidConfiguration));
        let lag_too_large = power_of_two_rolling_profile::<32, 1, u32, i16>(0, [4])
            .expect("profile is capacity-neutral");
        let mut storage = [0i16; 4];
        assert!(matches!(
            EagerRolling::<_, _, _, _, Checked, u64, _>::new(&mut storage, [4], lag_too_large),
            Err(Error::InvalidConfiguration)
        ));
        let mut storage = [0i16; 4];
        let profile = scalar_rolling_profile::<0, i16>(0, []).expect("valid");
        assert!(matches!(
            DeferredRolling::<_, _, _, _, Checked, u64, _>::new(&mut storage, [3, 2], profile),
            Err(Error::InvalidConfiguration)
        ));
    }

    #[test]
    fn constant_windows_publish_explicit_zero_variance_lags() {
        let profile = power_of_two_rolling_profile::<32, 3, u32, i16>(4, [0, 1, 3]).expect("valid");
        let mut storage = [0i16; 4];
        let mut eager =
            EagerRolling::<_, _, _, _, Checked, u64, _>::new(&mut storage, [4], profile)
                .expect("valid");
        for _ in 0..4 {
            eager.update(5).expect("exact");
        }
        let snapshot = eager.snapshot();
        let result = snapshot.horizon(0).expect("valid");
        assert_eq!(
            result
                .scalars
                .expect("non-empty")
                .population_variance
                .numerator,
            0
        );
        for lag in result.lags {
            assert_eq!(lag.autocorrelation, LagAutocorrelation::ZeroVariance);
            assert_eq!(lag.centered_product_sum, 0);
        }
    }

    #[test]
    fn categorical_snapshot_is_sorted_and_exact_after_eviction() {
        let profile = categorical_rolling_profile::<3, 0, u32, i16>(0, []).expect("valid");
        let mut storage = [0i16; 4];
        let mut eager =
            EagerRolling::<_, _, _, _, Checked, u64, _>::new(&mut storage, [4], profile)
                .expect("valid");
        for sample in [3, 1, 3, 2, 2] {
            eager.update(sample).expect("at most three keys");
        }
        let result = eager.snapshot().horizon(0).expect("valid");
        let snapshot: ExactCategoricalSnapshot<'_, u32, i16> = result.distribution;
        assert_eq!(snapshot.samples, 4);
        assert_eq!(snapshot.occupied, 3);
        assert_eq!(
            snapshot
                .category(0)
                .map(|value| (value.value, value.count.get())),
            Some((1, 1))
        );
        assert_eq!(
            snapshot
                .category(1)
                .map(|value| (value.value, value.count.get())),
            Some((2, 2))
        );
        assert_eq!(
            snapshot
                .category(2)
                .map(|value| (value.value, value.count.get())),
            Some((3, 1))
        );
    }

    #[test]
    fn wrapped_reconfiguration_rebuilds_all_horizons_and_reset_reuses_the_ring() {
        const CAPACITY: usize = 8;
        const LAGS: usize = 3;
        const SELECTED_LAGS: [u8; LAGS] = [0, 1, 5];
        let eager_profile =
            power_of_two_rolling_profile::<32, LAGS, u32, i16>(1, SELECTED_LAGS).expect("valid");
        let deferred_profile = eager_profile;
        let workspace_profile = eager_profile;
        let mut eager_storage = [0_i16; CAPACITY];
        let mut deferred_storage = [0_i16; CAPACITY];
        let mut eager = EagerRolling::<_, _, _, _, Checked, u64, _>::new(
            &mut eager_storage,
            [2, 5, 8],
            eager_profile,
        )
        .expect("valid");
        let mut deferred = DeferredRolling::<_, _, _, _, Checked, u64, _>::new(
            &mut deferred_storage,
            [2, 5, 8],
            deferred_profile,
        )
        .expect("valid");
        let mut workspace = DeferredWorkspace::new(&workspace_profile);
        let mut model = VecDeque::new();
        for sample in [-8, 4, 4, 0, 12, -3, 7, 1, 2, 30, -20] {
            eager.update(sample).expect("headroom");
            deferred.update(sample).expect("headroom");
            if model.len() == CAPACITY {
                model.pop_front();
            }
            model.push_back(sample);
        }

        assert!(eager.reconfigure([1, 4, 7]).expect("valid").changed);
        assert!(deferred.reconfigure([1, 4, 7]).expect("valid").changed);
        for (index, configured) in [1, 4, 7].iter().copied().enumerate() {
            let expected = retained_suffix(&model, configured);
            let eager_result = eager.snapshot().horizon(index).expect("valid cache");
            assert_power_result(eager_result, &expected, 1, &SELECTED_LAGS);
            let deferred_result = deferred
                .evaluate(index, &mut workspace)
                .expect("valid query");
            assert_power_result(deferred_result, &expected, 1, &SELECTED_LAGS);
        }

        assert!(eager.reset().expect("representable").changed);
        assert!(deferred.reset().expect("representable").changed);
        assert_eq!(eager.status(), deferred.status());
        assert_eq!(eager.status().retained_samples, 0);
        assert_eq!(eager.status().configuration_epoch, 1);
        eager.update(9).expect("ring reusable");
        deferred.update(9).expect("ring reusable");
        let expected = [9];
        assert_power_result(
            eager.snapshot().horizon(2).expect("valid cache"),
            &expected,
            1,
            &SELECTED_LAGS,
        );
        assert_power_result(
            deferred.evaluate(2, &mut workspace).expect("valid query"),
            &expected,
            1,
            &SELECTED_LAGS,
        );
    }

    #[test]
    fn complete_i16_domain_headroom_holds_at_maximum_rolling_capacity() {
        const CAPACITY: usize = 256;
        const LAGS: usize = 3;
        const SELECTED_LAGS: [u8; LAGS] = [0, 1, 255];
        let profile =
            power_of_two_rolling_profile::<32, LAGS, u32, i16>(0, SELECTED_LAGS).expect("valid");
        let workspace_profile = profile;
        let mut storage = [0_i16; CAPACITY];
        let mut engine =
            DeferredRolling::<_, _, _, _, Checked, u64, _>::new(&mut storage, [CAPACITY], profile)
                .expect("valid");
        let mut samples = Vec::with_capacity(CAPACITY);
        for index in 0..CAPACITY {
            let sample = if index % 2 == 0 { i16::MIN } else { i16::MAX };
            engine.update(sample).expect("analytic headroom");
            samples.push(sample);
        }
        let mut workspace = DeferredWorkspace::new(&workspace_profile);
        let result = engine
            .evaluate(0, &mut workspace)
            .expect("analytic headroom");
        assert_power_result(result, &samples, 0, &SELECTED_LAGS);
        let requirements = engine.horizon_requirements(0).expect("bounded");
        assert_eq!(requirements.current_samples, CAPACITY);
        assert_eq!(requirements.evaluation.lag_pair_products, 512);
        assert_eq!(requirements.evaluation.total_sample_reads, 1_536);
    }

    #[test]
    fn rolling_descriptor_reports_linear_bounds_for_every_bounds_representation() {
        let bounds = HistogramBounds::new(-10_i16, 10).expect("valid bounds");
        let wide = HistogramBounds::new(0_i16, 100).expect("valid bounds");

        let runtime = linear_rolling_profile::<4, 1, u16, i16>(0, bounds, [1]).expect("valid");
        let mut storage = [0_i16; 8];
        let rolling =
            DeferredRolling::<8, 1, _, 1, Checked, u32, i16>::new(&mut storage, [4], runtime)
                .expect("valid");
        let descriptor = rolling.descriptor();
        assert_eq!(descriptor.distribution, RollingDistributionKind::Linear);
        assert_eq!(descriptor.distribution_bounds, Some(bounds));

        let precomputed = linear_rolling_profile_with::<4, 1, u16, i16, PrecomputedBounds<4, i16>>(
            0,
            PrecomputedBounds::new(bounds).expect("valid"),
            [1],
        )
        .expect("valid");
        let mut storage = [0_i16; 8];
        let rolling =
            EagerRolling::<8, 1, _, 1, Checked, u32, i16>::new(&mut storage, [4], precomputed)
                .expect("valid");
        assert_eq!(rolling.descriptor().distribution_bounds, Some(bounds));

        let constant = linear_rolling_profile_with::<4, 1, u16, i16, ConstBounds<-10, 10>>(
            0,
            ConstBounds,
            [1],
        )
        .expect("valid");
        let mut storage = [0_i16; 8];
        let rolling =
            DeferredRolling::<8, 1, _, 1, Checked, u32, i16>::new(&mut storage, [4], constant)
                .expect("valid");
        assert_eq!(rolling.descriptor().distribution_bounds, Some(bounds));

        let wide_profile = linear_rolling_profile::<4, 1, u16, i16>(0, wide, [1]).expect("valid");
        let mut storage = [0_i16; 8];
        let wide_rolling =
            DeferredRolling::<8, 1, _, 1, Checked, u32, i16>::new(&mut storage, [4], wide_profile)
                .expect("valid");
        assert_eq!(wide_rolling.descriptor().distribution_bounds, Some(wide));
    }

    #[test]
    fn rolling_descriptor_reports_no_bounds_for_non_linear_distributions() {
        let scalar = scalar_rolling_profile::<1, i16>(0, [1]).expect("valid");
        let mut storage = [0_i16; 8];
        let rolling =
            DeferredRolling::<8, 1, _, 1, Checked, u32, i16>::new(&mut storage, [4], scalar)
                .expect("valid");
        assert_eq!(rolling.descriptor().distribution_bounds, None);

        let mut storage = [0_i16; 8];
        let rolling = EagerRolling::<8, 1, _, 1, Checked, u32, i16>::new(&mut storage, [4], scalar)
            .expect("valid");
        assert_eq!(rolling.descriptor().distribution_bounds, None);

        let power = power_of_two_rolling_profile::<8, 1, u16, i16>(0, [1]).expect("valid");
        let mut storage = [0_i16; 8];
        let rolling =
            DeferredRolling::<8, 1, _, 1, Checked, u32, i16>::new(&mut storage, [4], power)
                .expect("valid");
        assert_eq!(
            rolling.descriptor().distribution,
            RollingDistributionKind::PowerOfTwo
        );
        assert_eq!(rolling.descriptor().distribution_bounds, None);

        let categorical = categorical_rolling_profile::<4, 1, u16, i16>(0, [1]).expect("valid");
        let mut storage = [0_i16; 8];
        let rolling =
            DeferredRolling::<8, 1, _, 1, Checked, u32, i16>::new(&mut storage, [4], categorical)
                .expect("valid");
        assert_eq!(
            rolling.descriptor().distribution,
            RollingDistributionKind::ExactCategorical
        );
        assert_eq!(rolling.descriptor().distribution_bounds, None);
    }
}

mod bank_distributions {
    use std::collections::{BTreeMap, VecDeque};

    use krabilorean::Error;
    use krabilorean::distribution::{BucketView, ExactDistributionQueries, Quantile};
    use krabilorean::feature_bank::distribution::{
        IncrementalDistribution, LinearHistogram, PowerOfTwoHistogram, SparseHistogram,
    };
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::metadata::Complexity;

    fn assert_view_matches_samples(view: &impl BucketView<u32, i16>, samples: &VecDeque<i16>) {
        assert_eq!(view.samples(), samples.len() as u32);
        let mut represented = 0_u32;
        for index in 0..view.bucket_slots() {
            if let Some(bucket) = view.bucket(index) {
                let expected = samples
                    .iter()
                    .filter(|sample| {
                        bucket.values.lower() <= **sample && **sample <= bucket.values.upper()
                    })
                    .count() as u32;
                assert_eq!(bucket.count, expected, "bucket {index}: {bucket:?}");
                represented += bucket.count;
            }
        }
        assert_eq!(represented, samples.len() as u32);
    }

    #[test]
    fn linear_eviction_tracks_an_independent_deque_oracle() {
        let policy = LinearHistogram::<7, u32, i16>::new(HistogramBounds::new(-31, 47).unwrap());
        let mut distribution = IncrementalDistribution::new(policy);
        let mut oracle = VecDeque::new();

        for step in 0_i32..2_000 {
            let sample = (((step * 811 + 19) % 257) - 128) as i16;
            let outgoing = if oracle.len() == 37 {
                oracle.pop_front()
            } else {
                None
            };
            distribution.evict_and_update(outgoing, sample).unwrap();
            oracle.push_back(sample);

            let snapshot = distribution.snapshot();
            assert_view_matches_samples(&snapshot, &oracle);
            assert!(snapshot.occupancy().unwrap().occupied > 0);
            let median = snapshot
                .quantile_bounds(Quantile::new(1, 2).unwrap())
                .unwrap()
                .unwrap();
            let mut sorted: Vec<_> = oracle.iter().copied().collect();
            sorted.sort_unstable();
            let expected_rank = (sorted.len() - 1) / 2;
            assert_eq!(median.rank as usize, expected_rank);
            let exact = sorted[expected_rank];
            assert!(median.values.lower() <= exact && exact <= median.values.upper());
        }
    }

    fn qualify_power_of_two_eviction<const N: usize>() {
        let mut distribution =
            IncrementalDistribution::new(PowerOfTwoHistogram::<N, u32, i16>::new());
        let mut oracle = VecDeque::new();
        let boundaries = [
            i16::MIN,
            -16_384,
            -257,
            -256,
            -3,
            -2,
            -1,
            0,
            1,
            2,
            3,
            255,
            256,
            16_383,
            i16::MAX,
        ];

        for sample in boundaries.into_iter().cycle().take(1_000) {
            let outgoing = if oracle.len() == 19 {
                oracle.pop_front()
            } else {
                None
            };
            distribution.evict_and_update(outgoing, sample).unwrap();
            oracle.push_back(sample);
            assert_view_matches_samples(&distribution.snapshot(), &oracle);
        }
    }

    #[test]
    fn every_power_of_two_capacity_supports_exact_eviction() {
        macro_rules! qualify {
        ($($n:literal),+ $(,)?) => { $(qualify_power_of_two_eviction::<$n>();)+ };
    }
        qualify!(
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
            25, 26, 27, 28, 29, 30, 31, 32,
        );
    }

    fn sparse_key<const SHIFT: u32>(sample: i16) -> u16 {
        ((i32::from(sample) - i32::from(i16::MIN)) as u16) >> SHIFT
    }

    #[test]
    fn sparse_eviction_is_sorted_exact_and_can_reuse_a_freed_slot() {
        let policy = SparseHistogram::<3, 2, u32, i16>::new();
        let mut distribution = IncrementalDistribution::new(policy);
        let mut oracle = VecDeque::new();

        for sample in [0, 4, 8] {
            distribution.update(sample).unwrap();
            oracle.push_back(sample);
        }
        let before = distribution;
        assert_eq!(distribution.update(12), Err(Error::CapacityExceeded));
        assert_eq!(distribution, before);

        let outgoing = oracle.pop_front().unwrap();
        distribution.evict_and_update(Some(outgoing), 12).unwrap();
        oracle.push_back(12);
        assert_view_matches_samples(&distribution.snapshot(), &oracle);

        let snapshot = distribution.snapshot();
        let mut previous = None;
        for index in 0..snapshot.occupied {
            let bin = snapshot.bin(index).unwrap();
            if let Some(previous) = previous {
                assert!(previous < bin.key);
            }
            previous = Some(bin.key);
            assert_eq!(bin.key, sparse_key::<2>(bin.values.lower()));
        }
    }

    #[test]
    fn sparse_merge_matches_btree_oracle_and_failure_is_transactional() {
        let policy = SparseHistogram::<8, 3, u32, i16>::new();
        let mut older = IncrementalDistribution::new(policy);
        let mut newer = IncrementalDistribution::new(policy);
        let mut oracle = BTreeMap::<u16, u32>::new();

        for sample in [-100, -100, -96, 7, 8, 15] {
            older.update(sample).unwrap();
            *oracle.entry(sparse_key::<3>(sample)).or_default() += 1;
        }
        for sample in [-96, 7, 16, 16, 23] {
            newer.update(sample).unwrap();
            *oracle.entry(sparse_key::<3>(sample)).or_default() += 1;
        }
        older.merge(&newer).unwrap();
        let snapshot = older.snapshot();
        assert_eq!(snapshot.occupied, oracle.len());
        for (index, (key, count)) in oracle.iter().enumerate() {
            let bin = snapshot.bin(index).unwrap();
            assert_eq!((bin.key, bin.count.get()), (*key, *count));
        }

        let small_policy = SparseHistogram::<2, 0, u32, i16>::new();
        let mut small = IncrementalDistribution::new(small_policy);
        let mut disjoint = IncrementalDistribution::new(small_policy);
        small.update(0).unwrap();
        small.update(1).unwrap();
        disjoint.update(2).unwrap();
        let before = small;
        assert_eq!(small.merge(&disjoint), Err(Error::CapacityExceeded));
        assert_eq!(small, before);
    }

    #[test]
    fn configurations_and_work_contracts_are_explicit() {
        let linear = IncrementalDistribution::new(LinearHistogram::<8, u32, i16>::new(
            HistogramBounds::new(-10, 10).unwrap(),
        ));
        assert_eq!(linear.requirements().classification, Complexity::Constant);
        assert_eq!(linear.requirements().mutation, Complexity::Constant);
        assert_eq!(linear.requirements().merge, Complexity::LinearInCapacity);

        let sparse = IncrementalDistribution::new(SparseHistogram::<8, 4, u32, i16>::new());
        assert_eq!(sparse.requirements().mutation, Complexity::LinearInCapacity);
        assert_eq!(sparse.requirements().merge, Complexity::CapacitySquared);
    }
}

mod periodicity {
    use krabilorean::Error;
    use krabilorean::feature_bank::periodicity::{
        PeriodicityResult, centered_artifact, centered_window, evaluate, evaluate_block_scaled,
        work,
    };
    use krabilorean::personality::NearestTiesAway;

    #[test]
    fn unshifted_block_scaled_periodicity_matches_exact_path() {
        let waveform = [0_i16, 7, 10, 7, 0, -7, -10, -7];
        let samples: Vec<_> = waveform.into_iter().cycle().take(32).collect();
        let exact = evaluate::<2, 12, i16>(&samples[..]).unwrap();
        let scaled =
            evaluate_block_scaled::<2, 12, 16, NearestTiesAway, i16>(&samples[..], 10).unwrap();
        assert_eq!(scaled.artifact.plan().binary_shift().get(), 0);
        assert_eq!(scaled.artifact.energy().absolute_error.numerator, 0);
        assert_eq!(scaled.maximum_lag_product_error.numerator, 0);
        assert_eq!(scaled.result, exact);
    }

    #[test]
    fn undefined_states_and_invalid_configuration_are_explicit() {
        assert_eq!(
            evaluate::<2, 8, i16>(&[7_i16][..]),
            Ok(PeriodicityResult::InsufficientSamples)
        );
        assert_eq!(
            evaluate::<1, 8, i16>(&[7_i16; 16][..]),
            Ok(PeriodicityResult::ZeroVariance)
        );
        assert_eq!(
            evaluate::<0, 8, i16>(&[1_i16, 2][..]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            evaluate::<9, 8, i16>(&[1_i16, 2][..]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            evaluate::<1, 8, i16>(&[0_i16; 257][..]),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(work::<1, 8>(257), Err(Error::CapacityExceeded));
        assert_eq!(
            centered_artifact(&[0_i16; 257][..]),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(
            centered_window(&[0_i16; 257][..]),
            Err(Error::CapacityExceeded)
        );

        let oversized =
            krabilorean::personality::BlockScaled32::<16, NearestTiesAway>::centered_window(
                &[0_i16; 257][..],
                0,
            )
            .unwrap();
        assert_eq!(
            krabilorean::feature_bank::periodicity::evaluate_block_scaled_with_artifact::<
                1,
                1,
                16,
                NearestTiesAway,
                i16,
                _,
            >(oversized),
            Err(Error::CapacityExceeded)
        );
    }
}

mod rank_features {
    use std::collections::VecDeque;

    use krabilorean::Quality;
    use krabilorean::distribution::{BucketView, CountBounds, Quantile};
    use krabilorean::feature_bank::derived::{
        TailOutlierThresholds, entropy_q16, tail_outlier_counts,
    };
    use krabilorean::feature_bank::quantile::QuantileSketch;

    #[test]
    fn rank_containment_tracks_sorted_deque_across_repeated_eviction() {
        let mut sketch = QuantileSketch::<64, u32, i16>::new();
        let mut oracle = VecDeque::new();
        for step in 0_i32..3_000 {
            let incoming = (((step * 12_347 + 997) & 0xffff) - 32_768) as i16;
            let outgoing = if oracle.len() == 53 {
                oracle.pop_front()
            } else {
                None
            };
            sketch.evict_and_update(outgoing, incoming).unwrap();
            oracle.push_back(incoming);

            let mut sorted: Vec<_> = oracle.iter().copied().collect();
            sorted.sort_unstable();
            for (numerator, denominator) in [(0, 1), (1, 4), (1, 2), (9, 10), (1, 1)] {
                let quantile = Quantile::new(numerator, denominator).unwrap();
                let estimate = sketch.snapshot().estimate(quantile).unwrap().unwrap();
                let expected_rank =
                    ((sorted.len() - 1) * (numerator as usize)) / (denominator as usize);
                assert_eq!(estimate.rank as usize, expected_rank);
                let exact = sorted[expected_rank];
                assert!(estimate.values.lower() <= exact && exact <= estimate.values.upper());
                assert_eq!(estimate.quality, Quality::Approximate);
                assert!(
                    (i32::from(exact) - i32::from(estimate.midpoint)).unsigned_abs()
                        <= u32::from(estimate.maximum_midpoint_error)
                );
            }
        }
    }

    #[test]
    fn entropy_matches_float_oracle_to_fixed_point_precision() {
        let mut sketch = QuantileSketch::<16, u32, i16>::new();
        for sample in [
            i16::MIN,
            i16::MIN,
            -20_000,
            -1,
            0,
            1,
            10_000,
            10_000,
            10_000,
            i16::MAX,
        ] {
            sketch.update(sample).unwrap();
        }
        let snapshot = sketch.snapshot();
        let actual = entropy_q16(&snapshot).unwrap().unwrap();
        let total = f64::from(snapshot.samples());
        let mut expected = 0.0_f64;
        for index in 0..snapshot.bucket_slots() {
            let count = snapshot.bucket(index).unwrap().count;
            if count > 0 {
                let probability = f64::from(count) / total;
                expected -= probability * probability.log2();
            }
        }
        let actual_bits = f64::from(actual.bits_q16) / 65_536.0;
        assert!((actual_bits - expected).abs() < 0.0001);
        assert_eq!(actual.quality, Quality::Approximate);
    }

    #[test]
    fn conservative_tail_bounds_contain_exact_batch_counts() {
        let mut sketch = QuantileSketch::<32, u32, i16>::new();
        let samples = [
            -3000, -2000, -1001, -1000, -999, 0, 999, 1000, 1001, 2000, 3000,
        ];
        for sample in samples {
            sketch.update(sample).unwrap();
        }
        let thresholds = TailOutlierThresholds::new(-2000, -1000, 1000, 2000).unwrap();
        let result = tail_outlier_counts(&sketch.snapshot(), thresholds).unwrap();
        assert_contains(
            result.lower_tail,
            samples.iter().filter(|v| **v <= -1000).count(),
        );
        assert_contains(
            result.upper_tail,
            samples.iter().filter(|v| **v >= 1000).count(),
        );
        assert_contains(
            result.lower_outliers,
            samples.iter().filter(|v| **v < -2000).count(),
        );
        assert_contains(
            result.upper_outliers,
            samples.iter().filter(|v| **v > 2000).count(),
        );
    }

    fn assert_contains(bounds: CountBounds<u32>, exact: usize) {
        let exact = exact as u32;
        assert!(bounds.minimum <= exact && exact <= bounds.maximum);
    }
}

mod runtime {
    use krabilorean::distribution::Quantile;
    use krabilorean::feature_bank::adaptive::AdaptiveFeatureBank;
    use krabilorean::feature_bank::derived::TailOutlierThresholds;
    use krabilorean::feature_bank::distribution::PowerOfTwoHistogram;
    use krabilorean::feature_bank::periodicity::Periodicity;
    use krabilorean::feature_bank::quantile::Quantiles;
    use krabilorean::feature_bank::runtime::{ChannelConfig, FeatureBank};
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::online::{ExpandOnly, PositiveDeviation, TransientConfig};
    use krabilorean::policy::Checked;
    use krabilorean::profiles::servo_adaptive_profile;
    use krabilorean::profiles::{CoreMergeProfile, core_merge_profile};

    type Profile = CoreMergeProfile<Checked, i16>;

    type Bank<'a> = FeatureBank<
        'a,
        Profile,
        PowerOfTwoHistogram<8, u32, i16>,
        2,
        16,
        3,
        3,
        2,
        Quantiles<16>,
        Periodicity<2, 7>,
        i16,
    >;

    fn config(channel_id: u32, frame_every: u32, interval_every: u32) -> ChannelConfig<3, 2, i16> {
        ChannelConfig {
            channel_id,
            horizons: [4, 8, 16],
            frame_every: core::num::NonZeroU32::new(frame_every).unwrap(),
            interval_every: core::num::NonZeroU32::new(interval_every).unwrap(),
            rolling_every: const { core::num::NonZeroU32::new(2).unwrap() },
            periodicity_every: const { core::num::NonZeroU32::new(4).unwrap() },
            rolling_threshold: 0,
            selected_lags: [1, 3],
            tail_outliers: TailOutlierThresholds::new(-2000, -500, 500, 2000).unwrap(),
        }
    }

    #[test]
    fn reset_is_logical_and_idempotent() {
        let mut storage = [[0_i16; 16]; 2];
        let mut bank = Bank::new(
            &mut storage,
            [core_merge_profile(), core_merge_profile()],
            PowerOfTwoHistogram::<8, u32, i16>::new(),
            [config(1, 1, 5), config(2, 1, 5)],
        )
        .unwrap();
        for sample in 0_i16..20 {
            let _ = bank.update(0, sample).unwrap();
        }
        let epoch = bank.configuration_epoch();
        let reset = bank.reset_channel(0).unwrap();
        assert!(reset.changed);
        assert_eq!(reset.cleared_rolling_samples, 16);
        assert_eq!(bank.configuration_epoch(), epoch);
        assert_eq!(bank.channel_status(0).unwrap().samples_seen, 0);
        let revision = bank.revision();
        assert!(!bank.reset_channel(0).unwrap().changed);
        assert_eq!(bank.revision(), revision);
    }

    /// A reset channel behaves exactly as a fresh one: the same stream gives the same frames.
    #[test]
    fn reset_channel_matches_a_fresh_channel() {
        let new_bank = |storage| {
            Bank::new(
                storage,
                [core_merge_profile(), core_merge_profile()],
                PowerOfTwoHistogram::<8, u32, i16>::new(),
                [config(1, 1, 5), config(2, 1, 5)],
            )
            .unwrap()
        };
        let mut reset_storage = [[0_i16; 16]; 2];
        let mut fresh_storage = [[0_i16; 16]; 2];
        let mut reset = new_bank(&mut reset_storage);
        let mut fresh = new_bank(&mut fresh_storage);
        for sample in [
            -300_i16, 7, 7, 1_000, -2, 40, 9, -9, 300, 5, 5, 5, -60, 1, 2, 3, 4, 5, 6, 7,
        ] {
            let _ = reset.update(0, sample).unwrap();
        }
        assert!(reset.reset_channel(0).unwrap().changed);
        for (step, sample) in (0_i16..25).map(|i| (i, (i * 37) % 23 - 11)) {
            let a = reset.update(0, sample).unwrap();
            let b = fresh.update(0, sample).unwrap();
            let (Some(a), Some(b)) = (a, b) else {
                panic!("both channels emit a frame each sample, step {step}");
            };
            let (ha, hb) = (a.header(), b.header());
            assert_eq!(
                (ha.samples_seen, ha.frame_every),
                (hb.samples_seen, hb.frame_every)
            );
            assert_eq!(
                a.cumulative_profile(),
                b.cumulative_profile(),
                "step {step}"
            );
            assert_eq!(
                a.cumulative_distribution(),
                b.cumulative_distribution(),
                "step {step}"
            );
            assert_eq!(
                a.active_interval_distribution(),
                b.active_interval_distribution()
            );
            assert_eq!(a.cumulative_quantile(), b.cumulative_quantile());
            assert_eq!(a.active_interval_quantile(), b.active_interval_quantile());
            for horizon in 0..3 {
                assert_eq!(
                    a.rolling_distribution(horizon),
                    b.rolling_distribution(horizon),
                    "horizon {horizon}, step {step}"
                );
                // Revisions keep counting across a reset, so compare everything but the revision.
                let [left, right] =
                    [a.rolling_scalars(horizon), b.rolling_scalars(horizon)].map(|scalars| {
                        scalars.map(|fresh| {
                            (fresh.value, fresh.evaluated_at_samples, fresh.age_samples)
                        })
                    });
                assert_eq!(left, right, "horizon {horizon}, step {step}");
            }
        }
    }

    #[test]
    fn adaptive_bank_frames_carry_a_full_adaptive_profile() {
        type Adaptive = krabilorean::profiles::ServoAdaptiveProfile<
            2,
            3,
            8,
            3,
            8,
            5,
            PositiveDeviation,
            Checked,
            ExpandOnly,
            i16,
        >;
        let bounds = HistogramBounds::new(-100, 100).expect("bounds");
        let transient = TransientConfig::new(3, 512).expect("transient config");
        let profile: Adaptive =
            servo_adaptive_profile(bounds, Quantile::new(1, 2).expect("median"), transient)
                .expect("profile");
        let mut bank = AdaptiveFeatureBank::<Adaptive, 2, i16>::new([profile; 2], [10, 20]);
        bank.update(1, 9).expect("bank update");
        let frame = bank.frame(1).expect("frame");
        assert_eq!(frame.channel_id, 20);
        assert_eq!(
            frame
                .features
                .higher_moments
                .expect("non-empty")
                .samples
                .get(),
            1
        );
    }
}

/// A feature bank whose distribution is a linear histogram, with its bounds given at runtime,
/// precomputed, or carried by the type, against counts over an independent deque of the stream.
mod bank_linear_histogram {
    use super::common::lcg::lcg32;

    use std::collections::VecDeque;

    use core::num::NonZeroU32;

    use krabilorean::feature_bank::derived::TailOutlierThresholds;
    use krabilorean::feature_bank::distribution::{LinearHistogram, LinearSnapshot};
    use krabilorean::feature_bank::periodicity::NoPeriodicity;
    use krabilorean::feature_bank::quantile::NoQuantiles;
    use krabilorean::feature_bank::runtime::{ChannelConfig, FeatureBank};
    use krabilorean::histogram::{ConstBounds, HistogramBounds, LinearBounds, PrecomputedBounds};
    use krabilorean::policy::Checked;
    use krabilorean::profiles::core_merge_profile;

    const CAPACITY: usize = 16;

    const INTERVAL: usize = 10;

    const BOUNDS: HistogramBounds<i16> = match HistogramBounds::from_i16(-25, 24) {
        Ok(bounds) => bounds,
        Err(_) => panic!("ordered bounds"),
    };

    fn config() -> ChannelConfig<2, 0, i16> {
        ChannelConfig {
            channel_id: 3,
            horizons: [8, CAPACITY],
            frame_every: NonZeroU32::MIN,
            interval_every: NonZeroU32::new(INTERVAL as u32).expect("non-zero"),
            rolling_every: NonZeroU32::MIN,
            periodicity_every: NonZeroU32::MIN,
            rolling_threshold: 0,
            selected_lags: [],
            tail_outliers: TailOutlierThresholds::new(-30, -20, 20, 30).expect("ordered"),
        }
    }

    /// Values on both sides of the bounds, on every bin edge, and between.
    fn stream() -> Vec<i16> {
        let mut state = 0xdead_beef_u32;
        let mut samples: Vec<i16> = [-26, -25, -16, -15, -6, -5, 4, 5, 14, 15, 24, 25].to_vec();
        samples.extend((0..60).map(|_| {
            state = lcg32(state);
            i16::try_from((state >> 24) % 80).expect("fits") - 40
        }));
        samples
    }

    /// Five bins of ten values over `[-25, 24]`, plus the below and above counts.
    fn counts<'a>(samples: impl IntoIterator<Item = &'a i16>) -> (Vec<u32>, u32, u32) {
        let mut bins = vec![0_u32; 5];
        let (mut below, mut above) = (0, 0);
        for &sample in samples {
            match sample {
                ..=-26 => below += 1,
                25.. => above += 1,
                _ => bins[usize::try_from((sample + 25) / 10).expect("in range")] += 1,
            }
        }
        (bins, below, above)
    }

    fn assert_counts<'a>(
        snapshot: LinearSnapshot<'_, u32, i16>,
        samples: impl IntoIterator<Item = &'a i16> + Clone,
        context: &str,
    ) {
        let (bins, below, above) = counts(samples.clone());
        assert_eq!(snapshot.bounds, BOUNDS, "{context}");
        assert_eq!(snapshot.counts, bins, "{context}");
        assert_eq!(
            (snapshot.below, snapshot.above),
            (below, above),
            "{context}"
        );
        assert_eq!(
            snapshot.samples as usize,
            samples.into_iter().count(),
            "{context}"
        );
    }

    /// Runs the bank over the stream and checks every frame against the deque model; returns the
    /// cumulative snapshot counts after every frame.
    fn run<B: LinearBounds<i16>>(bounds: B) -> Vec<(Vec<u32>, u32, u32)> {
        let mut storage = [[0_i16; CAPACITY]; 1];
        let mut bank =
            FeatureBank::<_, _, 1, CAPACITY, 2, 2, 0, NoQuantiles, NoPeriodicity, i16>::new(
                &mut storage,
                [core_merge_profile::<Checked, i16>()],
                LinearHistogram::<5, u32, i16, B>::new(bounds),
                [config()],
            )
            .expect("bank");
        let samples = stream();
        let mut ring = VecDeque::new();
        let mut cumulative = Vec::new();
        for (index, &sample) in samples.iter().enumerate() {
            ring.push_back(sample);
            if ring.len() > CAPACITY {
                ring.pop_front();
            }
            let accepted = index + 1;
            let frame = bank.update(0, sample).expect("bank").expect("every sample");
            let context = format!("sample {accepted}");
            assert_counts(
                frame.cumulative_distribution(),
                &samples[..accepted],
                &context,
            );
            for (horizon, length) in [8, CAPACITY].into_iter().enumerate() {
                let retained = ring.iter().skip(ring.len().saturating_sub(length));
                assert_counts(
                    frame.rolling_distribution(horizon).expect("horizon"),
                    retained,
                    &context,
                );
            }
            let active_start = accepted - accepted % INTERVAL;
            assert_counts(
                frame.active_interval_distribution(),
                &samples[active_start..accepted],
                &context,
            );
            for age in 0..2 {
                let end = active_start.checked_sub(age * INTERVAL);
                match (frame.completed_interval_distribution(age), end) {
                    (Some(snapshot), Some(end)) if end >= INTERVAL => {
                        assert_counts(snapshot, &samples[end - INTERVAL..end], &context);
                    }
                    (None, _) => assert!(end.is_none_or(|end| end < INTERVAL), "{context}"),
                    (Some(_), _) => panic!("an interval that was never completed, {context}"),
                }
            }
            let snapshot = frame.cumulative_distribution();
            cumulative.push((snapshot.counts.to_vec(), snapshot.below, snapshot.above));
        }
        cumulative
    }

    #[test]
    fn every_bounds_representation_matches_the_deque_model_in_every_history() {
        let runtime = run(BOUNDS);
        let precomputed = run(PrecomputedBounds::<5, i16>::new(BOUNDS).expect("precomputable"));
        let constant = run(ConstBounds::<-25, 24>);
        assert_eq!(precomputed, runtime);
        assert_eq!(constant, runtime);
    }
}

/// The caller-workspace caches bind to one channel stream; `reset` drops the binding and the cached
/// values but keeps profile, cadence and epoch, after which a refresh from another channel gives
/// what the window profile computes on that channel's raw horizon.
mod cache_resets {
    use core::num::NonZeroU32;

    use krabilorean::Error;
    use krabilorean::feature_bank::derived::TailOutlierThresholds;
    use krabilorean::feature_bank::diagnostic::{DiagnosticCache, DiagnosticRefresh};
    use krabilorean::feature_bank::distribution::NoDistribution;
    use krabilorean::feature_bank::fractal::{FractalCache, FractalRefresh};
    use krabilorean::feature_bank::periodicity::NoPeriodicity;
    use krabilorean::feature_bank::quantile::NoQuantiles;
    use krabilorean::feature_bank::runtime::{ChannelConfig, FeatureBank};
    use krabilorean::feature_bank::spectral::{SpectralCache, SpectralRefresh};
    use krabilorean::policy::Checked;
    use krabilorean::profiles::{CoreMergeProfile, core_merge_profile};
    use krabilorean::view::SampleView;
    use krabilorean::windowed::diagnostic::{
        DiagnosticConfig, DiagnosticProfile, DiagnosticWorkspace,
    };
    use krabilorean::windowed::fractal::{
        Disabled, FractalBuilder, FractalProfile, FractalWorkspace, Katz, Petrosian,
    };
    use krabilorean::windowed::spectral::{
        PeriodicHann, Radix2Fft, Radix2FftWorkspace, RemoveMean, SpectralConfig, SpectralProfile,
    };

    const CAPACITY: usize = 16;

    const EVERY: NonZeroU32 = NonZeroU32::new(4).unwrap();

    type Bank<'a> = FeatureBank<
        'a,
        CoreMergeProfile<Checked, i16>,
        NoDistribution<u32>,
        2,
        CAPACITY,
        1,
        1,
        0,
        NoQuantiles,
        NoPeriodicity,
        i16,
    >;

    fn config(channel_id: u32) -> ChannelConfig<1, 0, i16> {
        ChannelConfig {
            channel_id,
            horizons: [CAPACITY],
            frame_every: NonZeroU32::MIN,
            interval_every: NonZeroU32::new(8).expect("non-zero"),
            rolling_every: NonZeroU32::MIN,
            periodicity_every: NonZeroU32::MIN,
            rolling_threshold: 0,
            selected_lags: [],
            tail_outliers: TailOutlierThresholds::new(-900, -300, 300, 900).expect("ordered"),
        }
    }

    fn bank(storage: &mut [[i16; CAPACITY]; 2]) -> Bank<'_> {
        Bank::new(
            storage,
            [core_merge_profile(), core_merge_profile()],
            NoDistribution::new(),
            [config(10), config(20)],
        )
        .expect("bank")
    }

    /// Channel `channel` of the stream: two different 16-sample patterns.
    fn sample(channel: usize, step: usize) -> i16 {
        let step = i16::try_from(step).expect("fits");
        if channel == 0 {
            (step * 37) % 23 * 40 - 400
        } else {
            (step % 4) * 250 - 375 + step
        }
    }

    fn window(channel: usize) -> Vec<i16> {
        (0..CAPACITY).map(|step| sample(channel, step)).collect()
    }

    fn diagnostic_profile() -> DiagnosticProfile<CAPACITY, 4, u8, i16> {
        DiagnosticProfile::new(DiagnosticConfig::new(100, 2, -300, 300).expect("config"))
            .expect("profile")
    }

    #[test]
    fn diagnostic_cache_reset_rebinds_to_another_channel() {
        let profile = diagnostic_profile();
        let mut cache = DiagnosticCache::<CAPACITY, 4, 1, u8, i16>::new(profile, EVERY);
        let mut workspace = DiagnosticWorkspace::new();
        let mut storage = [[0_i16; CAPACITY]; 2];
        let mut bank = bank(&mut storage);
        for step in 0..CAPACITY {
            let frame = bank
                .update(0, sample(0, step))
                .expect("bank")
                .expect("frame");
            cache
                .refresh_from_frame(&frame, &mut workspace)
                .expect("refresh");
            let _ = bank.update(1, sample(1, step)).expect("bank");
        }
        assert!(
            cache
                .horizon(0, bank.channel_status(0).expect("channel"))
                .is_some()
        );
        // Still bound to channel 0, so a channel-1 frame is refused and changes nothing.
        let before = cache;
        let mut other_workspace = DiagnosticWorkspace::new();
        {
            let frame = bank
                .update(1, sample(1, CAPACITY))
                .expect("bank")
                .expect("frame");
            assert_eq!(
                cache.refresh_from_frame(&frame, &mut other_workspace),
                Err(Error::ViewContractViolation)
            );
        }
        assert_eq!(cache, before);

        assert_eq!(
            cache.reconfigure(profile, NonZeroU32::new(8).expect("non-zero")),
            Ok(true)
        );
        cache.reset();
        assert_eq!(cache.configuration_epoch(), 1);
        assert_eq!(cache.every().get(), 8);
        let mut fresh = DiagnosticCache::<CAPACITY, 4, 1, u8, i16>::new(profile, EVERY);
        fresh
            .reconfigure(profile, NonZeroU32::new(8).expect("non-zero"))
            .expect("epoch");
        assert_eq!(cache, fresh);
        assert!(
            cache
                .horizon(0, bank.channel_status(0).expect("channel"))
                .is_none()
        );

        // Channel 1 holds seventeen samples; the cadence of 8 is next met at the twenty-fourth.
        for step in CAPACITY + 1..23 {
            let frame = bank
                .update(1, sample(1, step))
                .expect("bank")
                .expect("frame");
            assert_eq!(
                cache.refresh_from_frame(&frame, &mut other_workspace),
                Ok(DiagnosticRefresh::NotDue)
            );
        }
        let frame = bank.update(1, sample(1, 23)).expect("bank").expect("frame");
        let refresh = cache
            .refresh_from_frame(&frame, &mut other_workspace)
            .expect("refresh");
        assert!(matches!(refresh, DiagnosticRefresh::Refreshed(_)));
        let horizon = frame.raw_horizon(0).expect("horizon");
        let retained: Vec<i16> = (0..horizon.len())
            .map(|index| horizon.sample(index).expect("retained"))
            .collect();
        let status = frame.channel_status();
        let expected = profile
            .evaluate(&retained[..], &mut DiagnosticWorkspace::new())
            .expect("window")
            .values();
        assert_eq!(cache.horizon(0, status).expect("bound").value, expected);
        let model: Vec<i16> = (8..24).map(|step| sample(1, step)).collect();
        assert_eq!(retained, model);
    }

    type Fractal =
        FractalProfile<CAPACITY, 0, Disabled, Disabled, Disabled, Katz, Petrosian, Disabled, i16>;

    fn fractal_profile() -> Fractal {
        FractalBuilder::<CAPACITY, 0, i16>::new([])
            .expect("schedule")
            .katz()
            .petrosian()
            .build()
            .expect("profile")
    }

    #[test]
    fn fractal_cache_reset_rebinds_to_another_channel() {
        let profile = fractal_profile();
        let mut cache =
            FractalCache::<CAPACITY, 0, 1, _, _, _, _, _, _, i16>::new(profile, 0, EVERY)
                .expect("cache");
        let pristine = cache;
        let mut workspace = FractalWorkspace::new();
        let mut storage = [[0_i16; CAPACITY]; 2];
        let mut bank = bank(&mut storage);
        for step in 0..CAPACITY {
            let frame = bank
                .update(0, sample(0, step))
                .expect("bank")
                .expect("frame");
            cache
                .refresh_from_frame(&frame, &mut workspace)
                .expect("refresh");
            let _ = bank.update(1, sample(1, step)).expect("bank");
        }
        let status = bank.channel_status(0).expect("channel");
        let expected = profile
            .evaluate(&window(0)[..], &mut FractalWorkspace::new())
            .expect("window");
        assert_eq!(cache.value(status).expect("bound").value, expected);
        {
            let frame = bank
                .update(1, sample(1, CAPACITY))
                .expect("bank")
                .expect("frame");
            assert_eq!(
                cache.refresh_from_frame(&frame, &mut workspace),
                Err(Error::ViewContractViolation)
            );
        }
        cache.reset();
        assert_eq!(cache, pristine);
        assert!(
            cache
                .value(bank.channel_status(0).expect("channel"))
                .is_none()
        );
        for step in CAPACITY + 1..CAPACITY + 4 {
            let frame = bank
                .update(1, sample(1, step))
                .expect("bank")
                .expect("frame");
            let refresh = cache
                .refresh_from_frame(&frame, &mut workspace)
                .expect("refresh");
            // Channel 1 has accepted `step + 1` samples; the cadence is every fourth.
            assert_eq!(
                matches!(refresh, FractalRefresh::Refreshed(_)),
                (step + 1) % 4 == 0
            );
        }
        let status = bank.channel_status(1).expect("channel");
        let retained: Vec<i16> = (4..CAPACITY + 4).map(|step| sample(1, step)).collect();
        let expected = profile
            .evaluate(&retained[..], &mut FractalWorkspace::new())
            .expect("window");
        assert_eq!(cache.value(status).expect("bound").value, expected);
    }

    #[test]
    fn spectral_cache_reset_rebinds_to_another_channel() {
        let profile = SpectralProfile::<Radix2Fft, PeriodicHann, RemoveMean, CAPACITY, i16>::new(
            SpectralConfig::new(1_000, 3, 9, 10).expect("config"),
        )
        .expect("profile");
        let mut cache =
            SpectralCache::<_, _, _, CAPACITY, 1, i16>::new(profile, 0, EVERY).expect("cache");
        let pristine = cache;
        let mut workspace = Radix2FftWorkspace::new();
        let mut storage = [[0_i16; CAPACITY]; 2];
        let mut bank = bank(&mut storage);
        for step in 0..CAPACITY {
            let frame = bank
                .update(0, sample(0, step))
                .expect("bank")
                .expect("frame");
            let refresh = cache
                .refresh_from_frame(&frame, &mut workspace)
                .expect("refresh");
            // Nothing is evaluated until the horizon holds all sixteen samples.
            assert_eq!(
                matches!(refresh, SpectralRefresh::Refreshed(_)),
                step + 1 == CAPACITY
            );
            let _ = bank.update(1, sample(1, step)).expect("bank");
        }
        let expected = profile
            .evaluate(&window(0)[..], &mut Radix2FftWorkspace::new())
            .expect("window")
            .values;
        let status = bank.channel_status(0).expect("channel");
        assert_eq!(cache.value(status).expect("bound").value, expected);
        {
            let frame = bank
                .update(1, sample(1, CAPACITY))
                .expect("bank")
                .expect("frame");
            assert_eq!(
                cache.refresh_from_frame(&frame, &mut workspace),
                Err(Error::ViewContractViolation)
            );
        }
        cache.reset();
        assert_eq!(cache, pristine);
        assert!(cache.value(status).is_none());
        for step in CAPACITY + 1..CAPACITY + 4 {
            let frame = bank
                .update(1, sample(1, step))
                .expect("bank")
                .expect("frame");
            cache
                .refresh_from_frame(&frame, &mut workspace)
                .expect("refresh");
        }
        let retained: Vec<i16> = (4..CAPACITY + 4).map(|step| sample(1, step)).collect();
        let expected = profile
            .evaluate(&retained[..], &mut Radix2FftWorkspace::new())
            .expect("window")
            .values;
        let status = bank.channel_status(1).expect("channel");
        assert_eq!(cache.value(status).expect("bound").value, expected);
    }
}

/// The personality-specific periodicity entry points against the exact path and the exact centered
/// artifact over the same window.
mod periodicity_personalities {
    use super::common::view::BrokenView;

    use krabilorean::Error;
    use krabilorean::feature_bank::periodicity::{
        PeriodicityResult, block_scaled_artifact, block_scaled_window, centered_artifact, evaluate,
        evaluate_block_scaled_with_artifact, evaluate_bounded_with_artifact,
        evaluate_limb_with_artifact,
    };
    use krabilorean::personality::{BoundedExact64, LimbExact32, NearestTiesAway, TowardZero};

    /// A period-eight waveform with a slow ramp, so the strongest lag is defined and not trivial.
    fn window(amplitude: i16) -> Vec<i16> {
        let shape = [0_i16, 7, 10, 7, 0, -7, -10, -7];
        (0..48)
            .map(|index| shape[index % 8] * amplitude / 10 + i16::try_from(index).expect("fits"))
            .collect()
    }

    fn magnitude(samples: &[i16]) -> u32 {
        samples
            .iter()
            .map(|&x| u32::from(x.unsigned_abs()))
            .max()
            .unwrap_or(0)
    }

    #[test]
    fn limb_and_bounded_paths_equal_the_exact_path() {
        for amplitude in [10_i16, 300, 600] {
            let samples = window(amplitude);
            let envelope = magnitude(&samples);
            let exact = evaluate::<2, 20, i16>(&samples[..]).expect("exact");
            assert!(matches!(exact, PeriodicityResult::Defined(_)));
            let artifact = centered_artifact(&samples[..]).expect("artifact");

            let limb = evaluate_limb_with_artifact::<2, 20, i16, _>(
                LimbExact32::centered_window(&samples[..], envelope).expect("limb window"),
            )
            .expect("limb");
            assert_eq!(limb.result, exact, "amplitude {amplitude}");
            assert_eq!(
                limb.artifact.sum(),
                i32::try_from(artifact.sum()).expect("fits")
            );
            let energy = limb.artifact.energy();
            assert_eq!(
                (u64::from(energy.high) << 32) | u64::from(energy.low),
                artifact.energy()
            );

            let bounded = evaluate_bounded_with_artifact::<2, 20, i16, _>(
                BoundedExact64::<48>::centered_window(&samples[..], envelope)
                    .expect("bounded window"),
            )
            .expect("bounded");
            assert_eq!(bounded.result, exact, "amplitude {amplitude}");
            assert_eq!(
                (bounded.artifact.sum(), bounded.artifact.energy()),
                (artifact.sum(), artifact.energy())
            );
        }
    }

    #[test]
    fn block_scaled_window_and_artifact_agree_and_bound_the_exact_energy() {
        for amplitude in [10_i16, 300, 600] {
            let samples = window(amplitude);
            let envelope = magnitude(&samples);
            let exact = centered_artifact(&samples[..]).expect("artifact");
            let standalone = block_scaled_artifact::<8, TowardZero, i16>(&samples[..], envelope)
                .expect("artifact");
            let bound = block_scaled_window::<8, TowardZero, i16, _>(&samples[..], envelope)
                .expect("window");
            assert_eq!(bound.artifact(), standalone);
            // Eight significand bits cannot hold even the smallest window's energy exactly, so
            // every amplitude exercises the lossy bound below.
            assert!(
                standalone.plan().binary_shift().get() > 0,
                "amplitude {amplitude}"
            );
            let energy = standalone.energy();
            let represented = i128::from(energy.significand) << energy.binary_exponent;
            let error = energy.absolute_error;
            let allowed = if error.binary_exponent >= 0 {
                i128::from(error.numerator) << error.binary_exponent
            } else {
                i128::from(error.numerator) >> -error.binary_exponent
            };
            assert!(
                (i128::from(exact.energy()) - represented).abs() <= allowed,
                "amplitude {amplitude}: exact {}, represented {represented}, bound {allowed}",
                exact.energy()
            );

            // With sixteen significand bits only the smallest window needs no shift, and then the
            // block-scaled evaluation is exact.
            let wide = block_scaled_window::<16, NearestTiesAway, i16, _>(&samples[..], envelope)
                .expect("window");
            let wide_shift = wide.artifact().plan().binary_shift().get();
            if amplitude == 10 {
                assert_eq!(wide_shift, 0);
                let result =
                    evaluate_block_scaled_with_artifact::<2, 20, 16, NearestTiesAway, i16, _>(wide)
                        .expect("evaluation");
                assert_eq!(
                    result.result,
                    evaluate::<2, 20, i16>(&samples[..]).expect("exact")
                );
            } else {
                assert!(wide_shift > 0, "amplitude {amplitude}");
            }
        }
    }

    #[test]
    fn view_failures_and_capacity_are_explicit() {
        let samples = window(300);
        let envelope = magnitude(&samples);
        for broken in [0, 1, samples.len() / 2, samples.len() - 1] {
            let view = BrokenView::at(&samples, broken);
            assert_eq!(
                block_scaled_artifact::<12, NearestTiesAway, i16>(&view, envelope),
                Err(Error::ViewContractViolation)
            );
            assert_eq!(
                block_scaled_window::<12, NearestTiesAway, i16, _>(&view, envelope).err(),
                Some(Error::ViewContractViolation)
            );
            assert_eq!(
                LimbExact32::centered_window::<i16, _>(&view, envelope).err(),
                Some(Error::ViewContractViolation)
            );
        }
        let long = [1_i16; 257];
        assert_eq!(
            block_scaled_artifact::<12, NearestTiesAway, i16>(&long[..], 1),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(
            block_scaled_window::<12, NearestTiesAway, i16, _>(&long[..], 1).err(),
            Some(Error::CapacityExceeded)
        );
    }
}

/// `Saturating` narrow counters inside rolling engines and feature banks: past the counter's
/// maximum the composed status or frame reports `Saturated`, and every field that counter does not
/// feed equals a `Checked` `u32` reference over the same samples.
mod saturation {
    use core::num::NonZeroU32;

    use krabilorean::Quality;
    use krabilorean::feature_bank::adaptive::AdaptiveFeatureBank;
    use krabilorean::feature_bank::derived::TailOutlierThresholds;
    use krabilorean::feature_bank::distribution::LinearHistogram as BankLinearHistogram;
    use krabilorean::feature_bank::periodicity::NoPeriodicity;
    use krabilorean::feature_bank::quantile::NoQuantiles;
    use krabilorean::feature_bank::runtime::{ChannelConfig, FeatureBank};
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::online::{AdaptiveBuilder, HigherMoments, LagCorrelations, OnlineBuilder};
    use krabilorean::policy::{Checked, Saturating};
    use krabilorean::rolling::{
        DeferredRolling, DeferredWorkspace, EagerRolling, linear_rolling_profile,
    };

    fn stream(len: usize) -> impl Iterator<Item = i16> {
        (0..len).map(|index| {
            let index = i16::try_from(index).expect("fits");
            (index * 29) % 41 - 20
        })
    }

    fn bounds() -> HistogramBounds<i16> {
        HistogramBounds::new(-16, 15).expect("ordered")
    }

    #[test]
    fn saturated_rolling_engines_keep_their_horizons_exact() {
        let profile = linear_rolling_profile::<4, 1, u16, i16>(0, bounds(), [2]).expect("profile");
        let (mut ring, mut reference_ring) = ([0_i16; 16], [0_i16; 16]);
        let mut deferred =
            DeferredRolling::<16, 2, _, 1, Saturating, u8, i16>::new(&mut ring, [5, 16], profile)
                .expect("engine");
        let mut reference = DeferredRolling::<16, 2, _, 1, Checked, u32, i16>::new(
            &mut reference_ring,
            [5, 16],
            profile,
        )
        .expect("engine");
        let (mut eager_ring, mut eager_reference_ring) = ([0_i16; 16], [0_i16; 16]);
        let mut eager = EagerRolling::<16, 2, _, 1, Saturating, u8, i16>::new(
            &mut eager_ring,
            [5, 16],
            profile,
        )
        .expect("engine");
        let mut eager_reference = EagerRolling::<16, 2, _, 1, Checked, u32, i16>::new(
            &mut eager_reference_ring,
            [5, 16],
            profile,
        )
        .expect("engine");
        for sample in stream(300) {
            deferred.update(sample).expect("saturating accepts");
            reference.update(sample).expect("headroom");
            eager.update(sample).expect("saturating accepts");
            eager_reference.update(sample).expect("headroom");
        }
        for (status, exact) in [
            (deferred.status(), reference.status()),
            (eager.status(), eager_reference.status()),
        ] {
            assert_eq!(status.quality, Quality::Saturated);
            assert_eq!(exact.quality, Quality::Complete);
            assert_eq!((status.samples_seen, exact.samples_seen), (u8::MAX, 300));
            assert_eq!(
                (
                    status.retained_samples,
                    status.revision,
                    status.next_write_index
                ),
                (
                    exact.retained_samples,
                    exact.revision,
                    exact.next_write_index
                )
            );
        }
        for horizon in 0..2 {
            let (mut workspace, mut reference_workspace) = (
                DeferredWorkspace::new(&profile),
                DeferredWorkspace::new(&profile),
            );
            assert_eq!(
                deferred.evaluate(horizon, &mut workspace).expect("horizon"),
                reference
                    .evaluate(horizon, &mut reference_workspace)
                    .expect("horizon")
            );
            let (snapshot, exact) = (eager.snapshot(), eager_reference.snapshot());
            let (cached, exact) = (
                snapshot.horizon(horizon).expect("cached"),
                exact.horizon(horizon).expect("cached"),
            );
            assert_eq!(cached.scalars, exact.scalars);
            assert_eq!(cached.distribution, exact.distribution);
            assert_eq!(cached.lags, exact.lags);
        }
    }

    fn config() -> ChannelConfig<2, 1, i16> {
        ChannelConfig {
            channel_id: 5,
            horizons: [8, 16],
            frame_every: NonZeroU32::MIN,
            interval_every: NonZeroU32::new(100).expect("non-zero"),
            rolling_every: NonZeroU32::MIN,
            periodicity_every: NonZeroU32::MIN,
            rolling_threshold: 0,
            selected_lags: [1],
            tail_outliers: TailOutlierThresholds::new(-18, -10, 10, 18).expect("ordered"),
        }
    }

    #[test]
    fn a_saturated_bank_profile_reaches_the_frame_and_nothing_else_changes() {
        let saturating = OnlineBuilder::<i16>::new()
            .extrema::<Saturating, u8>()
            .moments::<Saturating, u8>()
            .threshold_crossings::<Saturating, u8>(0)
            .build();
        let checked = OnlineBuilder::<i16>::new()
            .extrema::<Checked, u32>()
            .moments::<Checked, u32>()
            .threshold_crossings::<Checked, u32>(0)
            .build();
        let mut storage = [[0_i16; 16]; 1];
        let mut reference_storage = [[0_i16; 16]; 1];
        let mut bank = FeatureBank::<_, _, 1, 16, 2, 2, 1, NoQuantiles, NoPeriodicity, i16>::new(
            &mut storage,
            [saturating],
            BankLinearHistogram::<4, u32, i16>::new(bounds()),
            [config()],
        )
        .expect("bank");
        let mut reference =
            FeatureBank::<_, _, 1, 16, 2, 2, 1, NoQuantiles, NoPeriodicity, i16>::new(
                &mut reference_storage,
                [checked],
                BankLinearHistogram::<4, u32, i16>::new(bounds()),
                [config()],
            )
            .expect("bank");
        for (index, sample) in stream(300).enumerate() {
            let frame = bank
                .update(0, sample)
                .expect("saturating accepts")
                .expect("frame");
            let exact = reference
                .update(0, sample)
                .expect("headroom")
                .expect("frame");
            assert_eq!(frame.header(), exact.header());
            assert_eq!(
                frame.cumulative_distribution(),
                exact.cumulative_distribution()
            );
            assert_eq!(
                frame.active_interval_distribution(),
                exact.active_interval_distribution()
            );
            for horizon in 0..2 {
                assert_eq!(
                    frame.rolling_scalars(horizon),
                    exact.rolling_scalars(horizon),
                    "sample {index}"
                );
            }
            let (snapshot, exact_snapshot) = (
                frame.cumulative_profile().snapshot(),
                exact.cumulative_profile().snapshot(),
            );
            let (extrema, exact_extrema) =
                (snapshot.extrema.unwrap(), exact_snapshot.extrema.unwrap());
            assert_eq!(
                (extrema.minimum, extrema.maximum),
                (exact_extrema.minimum, exact_extrema.maximum)
            );
            assert_eq!(
                snapshot.moments.unwrap().sum,
                exact_snapshot.moments.unwrap().sum
            );
            let expected = if index < 255 {
                Quality::Complete
            } else {
                Quality::Saturated
            };
            assert_eq!(extrema.quality, expected, "sample {index}");
            assert_eq!(
                snapshot.moments.unwrap().quality,
                expected,
                "sample {index}"
            );
            // Intervals of 100 samples never fill a u8 counter.
            let active = frame.intervals().active().snapshot();
            let exact_active = exact.intervals().active().snapshot();
            assert_eq!(
                active.extrema.is_some(),
                (index + 1) % 100 != 0,
                "sample {index}"
            );
            assert_eq!(
                active.extrema.map(|e| e.quality),
                exact_active.extrema.map(|_| Quality::Complete)
            );
        }
    }

    #[test]
    fn a_saturated_adaptive_bank_profile_reaches_the_frame() {
        let saturating = AdaptiveBuilder::<i16>::new()
            .higher_moments(HigherMoments::<Saturating, u8, i16>::new())
            .lag_correlations(LagCorrelations::<2, Saturating, u8, i16>::new())
            .build();
        let checked = AdaptiveBuilder::<i16>::new()
            .higher_moments(HigherMoments::<Checked, u32, i16>::new())
            .lag_correlations(LagCorrelations::<2, Checked, u32, i16>::new())
            .build();
        let mut bank = AdaptiveFeatureBank::<_, 2, i16>::new([saturating; 2], [1, 2]);
        let mut reference = AdaptiveFeatureBank::<_, 2, i16>::new([checked; 2], [1, 2]);
        for sample in stream(300) {
            bank.update(1, sample).expect("saturating accepts");
            reference.update(1, sample).expect("headroom");
        }
        bank.update(0, 4).expect("other channel");
        reference.update(0, 4).expect("other channel");
        let (frame, exact) = (
            bank.frame(1).expect("channel"),
            reference.frame(1).expect("channel"),
        );
        assert_eq!(bank.status(1), reference.status(1));
        let (higher, exact_higher) = (
            frame.features.higher_moments.expect("samples"),
            exact.features.higher_moments.expect("samples"),
        );
        assert!(higher.quality.is_saturated());
        assert!(!exact_higher.quality.is_saturated());
        assert_eq!(
            (higher.sum, higher.sum_of_squares),
            (exact_higher.sum, exact_higher.sum_of_squares)
        );
        assert_eq!(
            frame.features.lag_correlations.len(),
            exact.features.lag_correlations.len()
        );
        assert_eq!(frame.features.lag_correlations.len(), 2);
        for (lag, exact_lag) in frame
            .features
            .lag_correlations
            .iter()
            .zip(&exact.features.lag_correlations)
        {
            assert!(lag.quality.is_saturated());
            assert_eq!(lag.product_sum, exact_lag.product_sum);
        }
        // The other channel holds one sample and stays unsaturated.
        let other = bank
            .frame(0)
            .expect("channel")
            .features
            .higher_moments
            .expect("sample");
        assert!(!other.quality.is_saturated());
        assert_eq!(other.sum, 4);
    }
}
