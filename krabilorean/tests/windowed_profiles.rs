//! Windowed profiles over a complete sample view, checked against independent wider-arithmetic
//! and floating-point oracles.

mod common;

mod compact {
    use super::common::oracle::q30;
    use core::cell::Cell;

    use krabilorean::arithmetic::{SignedRatio, UnsignedRatio};
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::view::{FunctionView, SubView};
    use krabilorean::windowed::{
        Autocorrelation, AutocorrelationUndefined, BasicProfile, CompactProfile, CompactWorkspace,
        Workspace,
    };
    use krabilorean::{Error, Quality};

    fn check(samples: &[i16]) {
        let profile = CompactProfile::<256, 5, u16, i16>::new([0, 1, 3, 31, 255]).unwrap();
        let mut workspace = CompactWorkspace::new();
        let reads = Cell::new(0);
        let view = FunctionView::new(samples.len(), |i| {
            reads.set(reads.get() + 1);
            samples.get(i).copied()
        });
        let requirements = profile.requirements(samples.len()).unwrap();
        let result = profile.evaluate(&view, &mut workspace).unwrap();
        assert_eq!(reads.get(), requirements.sample_reads);
        let n = samples.len() as i128;
        let sum: i128 = samples.iter().map(|&x| i128::from(x)).sum();
        let squares: i128 = samples.iter().map(|&x| i128::from(x).pow(2)).sum();
        // Pairwise distances give an independent variance formula, avoiding raw-moment
        // cancellation.
        let variance: i128 = samples
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                samples
                    .iter()
                    .skip(i + 1)
                    .map(|&y| (i128::from(x) - i128::from(y)).pow(2))
                    .sum::<i128>()
            })
            .sum();
        let differences: i128 = samples
            .windows(2)
            .map(|p| (i128::from(p[1]) - i128::from(p[0])).abs())
            .sum();
        let s = result.summary;
        assert_eq!(s.samples as usize, samples.len());
        assert_eq!(s.minimum, *samples.iter().min().unwrap());
        assert_eq!(s.maximum, *samples.iter().max().unwrap());
        assert_eq!(i128::from(s.sum), sum);
        assert_eq!(i128::from(s.sum_of_squares), squares);
        assert_eq!(
            s.mean,
            SignedRatio {
                numerator: sum as i64,
                denominator: core::num::NonZeroU32::new(n as u32).unwrap()
            }
        );
        assert_eq!(
            s.population_variance,
            UnsignedRatio {
                numerator: variance as u64,
                denominator: core::num::NonZeroU64::new((n * n) as u64).unwrap()
            }
        );
        assert_eq!(s.differences as usize, samples.len() - 1);
        assert_eq!(i128::from(s.absolute_difference_sum), differences);
        assert_eq!(
            s.mean_absolute_difference,
            if n == 1 {
                None
            } else {
                Some(UnsignedRatio {
                    numerator: differences as u64,
                    denominator: core::num::NonZeroU64::new((n - 1) as u64).unwrap(),
                })
            }
        );
        assert_eq!(s.quality, Quality::Complete);
        let lags: Vec<u8> = [0, 1, 3, 31, 255]
            .into_iter()
            .filter(|&lag| usize::from(lag) < samples.len())
            .collect();
        assert_eq!(result.autocorrelation.lags, lags);
        assert_eq!(requirements.evaluated_lags, lags.len());
        assert_eq!(
            requirements.autocorrelation_products,
            lags.iter()
                .map(|&lag| samples.len() - usize::from(lag))
                .sum::<usize>()
        );
        if variance == 0 {
            assert_eq!(
                result.autocorrelation.values_q30,
                Err(AutocorrelationUndefined::ZeroVariance)
            );
        } else {
            let values = result.autocorrelation.values_q30.unwrap();
            assert_eq!(values.len(), lags.len());
            // Center using exact rational arithmetic independently in i128; Q30 truncates to zero.
            let centered: Vec<_> = samples.iter().map(|&x| i128::from(x) * n - sum).collect();
            let energy: i128 = centered.iter().map(|x| x * x).sum();
            for (&lag, &actual) in lags.iter().zip(values) {
                let numerator: i128 = centered
                    .iter()
                    .zip(centered.iter().skip(usize::from(lag)))
                    .map(|(a, b)| a * b)
                    .sum();
                assert_eq!(actual, q30(numerator, energy));
            }
        }
        // The compact window and `BasicProfile` must agree on the same samples.
        let basic =
            BasicProfile::<256, 8, 256, u16, i16>::new(HistogramBounds::new(-100, 100).unwrap());
        let mut basic_workspace = Workspace::new();
        let basic = basic.evaluate(samples, &mut basic_workspace).unwrap();
        assert_eq!(basic.summary, s);
        match (basic.autocorrelation, result.autocorrelation.values_q30) {
            (Autocorrelation::Defined(basic), Ok(values)) => {
                assert_eq!(values.len(), lags.len());
                for (&lag, &value) in lags.iter().zip(values) {
                    assert_eq!(value, basic.values_q30[usize::from(lag)]);
                }
            }
            (Autocorrelation::Undefined(basic_reason), Err(compact_reason)) => {
                assert_eq!(basic_reason, compact_reason);
            }
            (basic_ac, compact_ac) => {
                panic!("autocorrelation mismatch: basic={basic_ac:?}, compact={compact_ac:?}");
            }
        }
    }

    #[test]
    fn independent_oracles_and_basic_compatibility_cover_adversarial_windows() {
        for n in [1, 2, 3, 7, 16, 31, 32, 33, 127, 255, 256] {
            check(&vec![i16::MIN; n]);
            check(
                &(0..n)
                    .map(|i| if i == n / 2 { 101 } else { 100 })
                    .collect::<Vec<_>>(),
            );
            check(
                &(0..n)
                    .map(|i| if i % 2 == 0 { i16::MIN } else { i16::MAX })
                    .collect::<Vec<_>>(),
            );
            check(&(0..n).map(|i| i as i16 - 100).collect::<Vec<_>>());
            check(
                &(0..n)
                    .map(|i| if i == n / 2 { i16::MAX } else { 0 })
                    .collect::<Vec<_>>(),
            );
            check(
                &(0..n)
                    .map(|i| if i < n / 2 { -500 } else { 1000 })
                    .collect::<Vec<_>>(),
            );
            check(
                &(0..n)
                    .map(|i| ((i as u32 * 7919 + 12345) & 0xffff) as i16)
                    .collect::<Vec<_>>(),
            );
        }
    }

    #[test]
    fn failures_preserve_the_complete_workspace_even_during_second_pass() {
        let profile = CompactProfile::<8, 2, u8, i16>::new([1, 7]).unwrap();
        let mut workspace = CompactWorkspace::new();
        profile.evaluate(&[1, 2, 5], &mut workspace).unwrap();
        let before = workspace.clone();
        assert_eq!(
            profile.evaluate(&[] as &[i16], &mut workspace),
            Err(Error::EmptyInput)
        );
        assert_eq!(workspace, before);
        assert_eq!(
            profile.evaluate(&[0; 9], &mut workspace),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(workspace, before);
        for fail_at in 0..16 {
            let reads = Cell::new(0);
            let broken = FunctionView::new(8, |_| {
                let read = reads.get();
                reads.set(read + 1);
                if read == fail_at { None } else { Some(42) }
            });
            assert_eq!(
                profile.evaluate(&broken, &mut workspace),
                Err(Error::ViewContractViolation)
            );
            assert_eq!(workspace, before);
        }
    }

    #[test]
    fn short_support_reuse_const_construction_and_selected_ranges() {
        const PROFILE: CompactProfile<32, 2, u8, i16> = match CompactProfile::new([1, 31]) {
            Ok(p) => p,
            Err(_) => panic!("invalid test profile"),
        };
        let mut workspace = CompactWorkspace::new();
        let source = [i16::MIN, 1, 2, 3, i16::MAX];
        let view = SubView::new(&source, 1, 3).unwrap();
        let r = PROFILE.evaluate(&view, &mut workspace).unwrap();
        assert_eq!((r.summary.minimum, r.summary.maximum), (1, 3));
        assert_eq!(r.autocorrelation.lags, [1]);
        assert_eq!(r.autocorrelation.values_q30.unwrap(), [0]);
        let no_supported_lags = PROFILE.evaluate(&[7], &mut workspace).unwrap();
        assert!(no_supported_lags.autocorrelation.lags.is_empty());
        assert_eq!(
            no_supported_lags.autocorrelation.values_q30,
            Err(AutocorrelationUndefined::ZeroVariance)
        );
        let late_only = CompactProfile::<32, 1, u8, i16>::new([31]).unwrap();
        let mut late_workspace = CompactWorkspace::new();
        assert_eq!(
            late_only
                .evaluate(&[1, 2], &mut late_workspace)
                .unwrap()
                .autocorrelation
                .values_q30
                .unwrap(),
            [] as [i32; 0]
        );
    }

    #[test]
    fn invalid_capacities_and_lags_are_rejected() {
        assert!(CompactProfile::<0, 1, u8, i16>::new([0]).is_err());
        assert!(CompactProfile::<257, 1, u16, i16>::new([0]).is_err());
        assert!(CompactProfile::<8, 0, u8, i16>::new([]).is_err());
        assert!(CompactProfile::<8, 2, u8, i16>::new([1, 1]).is_err());
        assert!(CompactProfile::<8, 2, u8, i16>::new([3, 1]).is_err());
        assert!(CompactProfile::<8, 1, u8, i16>::new([8]).is_err());
        let p = CompactProfile::<32, 1, u8, i16>::new([1]).unwrap();
        assert_eq!(p.requirements(32).unwrap().workspace_bytes, 132);
        assert_eq!(p.requirements(32).unwrap().autocorrelation_products, 31);
    }

    #[test]
    fn translation_and_sign_reversal_preserve_variance_and_correlation() {
        let p = CompactProfile::<8, 3, u8, i16>::new([0, 1, 3]).unwrap();
        let mut a = CompactWorkspace::new();
        let mut b = CompactWorkspace::new();
        let x = [-8, 2, 9, -3, 4, 1, -6];
        let y = x.map(|v| 100 - v);
        let a = p.evaluate(&x, &mut a).unwrap();
        let b = p.evaluate(&y, &mut b).unwrap();
        assert_eq!(a.summary.population_variance, b.summary.population_variance);
        assert_eq!(
            a.summary.mean_absolute_difference,
            b.summary.mean_absolute_difference
        );
        assert_eq!(a.autocorrelation, b.autocorrelation);
    }
}

mod shape {
    use super::common::oracle::linear_bin;

    use krabilorean::Quality;
    use krabilorean::arithmetic::{SignedRatio, UnsignedRatio};
    use krabilorean::metadata::{
        WINDOW_DATA_RANGE_MODES, WINDOW_DIFFERENCE_THRESHOLD, WINDOW_RUN_LENGTHS, WINDOW_SHAPE,
        WINDOW_TIME_REVERSAL_ASYMMETRY,
    };
    use krabilorean::view::{FunctionView, SubView};
    use krabilorean::windowed::shape::{
        DataRangeModes, DataRangeModesSnapshot, DifferenceThreshold, DifferenceThresholdSnapshot,
        ModeBinSnapshot, RunLengths, RunLengthsSnapshot, ShapeBuilder, ShapeProfile,
        TimeReversalAsymmetry, TimeReversalSnapshot,
    };

    const MAX_LEN: usize = 256;

    const ONE: &[i16] = &[7];

    const CONSTANT: &[i16] = &[4, 4, 4, 4, 4, 4];

    const RAMP_UP: &[i16] = &[-8, -5, -2, 1, 4, 7, 10];

    const RAMP_DOWN: &[i16] = &[10, 7, 4, 1, -2, -5, -8];

    const ALTERNATING: &[i16] = &[-10, 10, -10, 10, -10, 10, -10];

    const EXTREMA: &[i16] = &[i16::MIN, i16::MAX, i16::MIN, i16::MAX];

    const PLATEAUS: &[i16] = &[1, 1, 0, -1, -1, 3, 2, 1, 0, 0];

    const THRESHOLD_TIES: &[i16] = &[0, 40, 81, 41, 0, -41, -1];

    type FullProfile = ShapeProfile<
        MAX_LEN,
        RunLengths,
        DifferenceThreshold,
        TimeReversalAsymmetry,
        DataRangeModes,
        i16,
    >;

    fn full_profile() -> FullProfile {
        ShapeBuilder::<MAX_LEN, i16>::new()
            .run_lengths()
            .difference_threshold(40)
            .expect("valid full-domain threshold")
            .time_reversal_asymmetry()
            .data_range_modes()
            .build()
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct Oracle {
        runs: RunLengthsSnapshot,
        threshold: DifferenceThresholdSnapshot,
        time_reversal: TimeReversalSnapshot<i64>,
        modes: DataRangeModesSnapshot<i16>,
    }

    fn oracle(samples: &[i16], threshold: u32) -> Oracle {
        let count = samples.len() as i128;
        let sum: i128 = samples.iter().map(|value| i128::from(*value)).sum();

        let mut current_above = 0_u32;
        let mut longest_above = 0_u32;
        for sample in samples {
            if i128::from(*sample) * count > sum {
                current_above += 1;
                longest_above = longest_above.max(current_above);
            } else {
                current_above = 0;
            }
        }

        let mut current_decreasing = 0_u32;
        let mut longest_decreasing = 0_u32;
        let mut exceeding = 0_u32;
        let mut sum_cubes = 0_i128;
        for pair in samples.windows(2) {
            let difference = i128::from(pair[1]) - i128::from(pair[0]);
            if difference < 0 {
                current_decreasing += 1;
                longest_decreasing = longest_decreasing.max(current_decreasing);
            } else {
                current_decreasing = 0;
            }
            if difference.unsigned_abs() > u128::from(threshold) {
                exceeding += 1;
            }
            sum_cubes += difference * difference * difference;
        }
        let differences = u32::try_from(samples.len().saturating_sub(1)).expect("test capacity");
        let threshold_rate =
            core::num::NonZeroU64::new(u64::from(differences)).map(|denominator| UnsignedRatio {
                numerator: u64::from(exceeding),
                denominator,
            });
        let mean_cubed_difference =
            core::num::NonZeroU32::new(differences).map(|denominator| SignedRatio {
                numerator: i64::try_from(sum_cubes).expect("proved i16 headroom"),
                denominator,
            });

        let lower = *samples.iter().min().expect("non-empty oracle input");
        let upper = *samples.iter().max().expect("non-empty oracle input");
        Oracle {
            runs: RunLengthsSnapshot {
                longest_above_mean: longest_above,
                longest_decreasing_transitions: longest_decreasing,
                quality: Quality::Complete,
            },
            threshold: DifferenceThresholdSnapshot {
                threshold,
                differences,
                exceeding,
                rate: threshold_rate,
                quality: Quality::Complete,
            },
            time_reversal: TimeReversalSnapshot {
                differences,
                sum_cubed_differences: i64::try_from(sum_cubes).expect("proved i16 headroom"),
                mean_cubed_difference,
                quality: Quality::Complete,
            },
            modes: DataRangeModesSnapshot {
                five: oracle_mode::<5>(samples, lower, upper),
                ten: oracle_mode::<10>(samples, lower, upper),
                quality: Quality::Complete,
            },
        }
    }

    fn oracle_mode<const BINS: usize>(
        samples: &[i16],
        lower: i16,
        upper: i16,
    ) -> ModeBinSnapshot<i16> {
        let mut counts = [0_u32; BINS];
        for sample in samples {
            let bin = linear_bin((*sample).into(), lower.into(), upper.into(), BINS);
            *counts.get_mut(bin).expect("oracle bin within range") += 1;
        }
        let (mode_index, mode_count) = counts
            .iter()
            .copied()
            .enumerate()
            .max_by(|left, right| left.1.cmp(&right.1).then_with(|| right.0.cmp(&left.0)))
            .expect("positive bin count");
        ModeBinSnapshot {
            lower,
            upper,
            bins: u8::try_from(BINS).expect("small test histogram"),
            mode: krabilorean::histogram::HistogramMode {
                bin: u8::try_from(mode_index).expect("small test histogram"),
                count: core::num::NonZeroU16::new(u16::try_from(mode_count).expect("at most 256"))
                    .expect("non-empty window"),
            },
        }
    }

    #[test]
    fn native_shape_profile_matches_independent_i128_oracle() {
        let profile = full_profile();
        for samples in [
            ONE,
            CONSTANT,
            RAMP_UP,
            RAMP_DOWN,
            ALTERNATING,
            EXTREMA,
            PLATEAUS,
            THRESHOLD_TIES,
        ] {
            let expected = oracle(samples, 40);
            let actual = profile.evaluate(samples).expect("supported input");
            assert_eq!(actual.run_lengths, expected.runs, "samples={samples:?}");
            assert_eq!(
                actual.difference_threshold, expected.threshold,
                "samples={samples:?}"
            );
            assert_eq!(
                actual.time_reversal_asymmetry, expected.time_reversal,
                "samples={samples:?}"
            );
            assert_eq!(
                actual.data_range_modes, expected.modes,
                "samples={samples:?}"
            );
        }
    }

    #[test]
    fn checked_in_scalar_vector_exercises_every_family() {
        let profile = ShapeBuilder::<16, i16>::new()
            .run_lengths()
            .difference_threshold(2)
            .expect("valid threshold")
            .time_reversal_asymmetry()
            .data_range_modes()
            .build();
        let result = profile.evaluate(RAMP_UP).expect("supported vector");
        assert_eq!(result.run_lengths.longest_above_mean, 3);
        assert_eq!(result.run_lengths.longest_decreasing_transitions, 0);
        assert_eq!(result.difference_threshold.differences, 6);
        assert_eq!(result.difference_threshold.exceeding, 6);
        assert_eq!(
            result.difference_threshold.rate,
            Some(UnsignedRatio {
                numerator: 6,
                denominator: core::num::NonZeroU64::new(6).unwrap()
            })
        );
        assert_eq!(result.time_reversal_asymmetry.sum_cubed_differences, 162);
        assert_eq!(
            result.time_reversal_asymmetry.mean_cubed_difference,
            Some(SignedRatio {
                numerator: 162,
                denominator: core::num::NonZeroU32::new(6).unwrap()
            })
        );
        assert_eq!(result.data_range_modes.five.mode.bin, 0);
        assert_eq!(result.data_range_modes.five.mode.count.get(), 2);
        assert_eq!(result.data_range_modes.ten.mode.bin, 0);
        assert_eq!(result.data_range_modes.ten.mode.count.get(), 1);
    }

    #[test]
    fn exact_threshold_ties_do_not_count() {
        let profile = ShapeBuilder::<16, i16>::new()
            .difference_threshold(40)
            .expect("valid threshold")
            .build();
        let output = profile
            .evaluate(THRESHOLD_TIES)
            .expect("supported vector")
            .difference_threshold;
        assert_eq!(output.differences, 6);
        assert_eq!(output.exceeding, 3);
        assert_eq!(
            output.rate,
            Some(UnsignedRatio {
                numerator: 3,
                denominator: core::num::NonZeroU64::new(6).unwrap()
            })
        );
    }

    #[test]
    fn threshold_domain_edges_and_reversal_laws_hold() {
        let maximum = ShapeBuilder::<16, i16>::new()
            .difference_threshold(65_535)
            .expect("maximum difference is a valid threshold")
            .time_reversal_asymmetry()
            .build();
        let forward = maximum.evaluate(EXTREMA).expect("supported vector");
        assert_eq!(forward.difference_threshold.exceeding, 0);

        let reversed = [i16::MAX, i16::MIN, i16::MAX, i16::MIN];
        let backward = maximum.evaluate(&reversed).expect("supported vector");
        assert_eq!(
            backward.time_reversal_asymmetry.sum_cubed_differences,
            -forward.time_reversal_asymmetry.sum_cubed_differences
        );
        assert_eq!(
            backward.time_reversal_asymmetry.differences,
            forward.time_reversal_asymmetry.differences
        );

        let zero = ShapeBuilder::<16, i16>::new()
            .difference_threshold(0)
            .expect("zero threshold is valid")
            .build()
            .evaluate(CONSTANT)
            .expect("supported vector");
        assert_eq!(zero.difference_threshold.exceeding, 0);
    }

    #[test]
    fn constant_and_singleton_semantics_are_explicit() {
        let profile = full_profile();
        let singleton = profile.evaluate(ONE).expect("singleton is supported");
        assert_eq!(singleton.run_lengths.longest_above_mean, 0);
        assert_eq!(singleton.run_lengths.longest_decreasing_transitions, 0);
        assert_eq!(singleton.difference_threshold.rate, None);
        assert_eq!(
            singleton.time_reversal_asymmetry.mean_cubed_difference,
            None
        );
        assert_eq!(singleton.data_range_modes.five.mode.bin, 0);
        assert_eq!(singleton.data_range_modes.ten.mode.bin, 0);

        let constant = profile.evaluate(CONSTANT).expect("constant is supported");
        assert_eq!(constant.run_lengths.longest_above_mean, 0);
        assert_eq!(constant.difference_threshold.exceeding, 0);
        assert_eq!(constant.time_reversal_asymmetry.sum_cubed_differences, 0);
        assert_eq!(constant.data_range_modes.five.mode.count.get(), 6);
        assert_eq!(constant.data_range_modes.ten.mode.count.get(), 6);
    }

    #[test]
    fn selected_types_change_configuration_output_and_metadata() {
        let empty = ShapeBuilder::<16, i16>::new().build();
        let runs = ShapeBuilder::<16, i16>::new().run_lengths().build();
        let threshold = ShapeBuilder::<16, i16>::new()
            .difference_threshold(9)
            .expect("valid threshold")
            .build();

        assert_eq!(core::mem::size_of_val(&empty), 0);
        assert_eq!(core::mem::size_of_val(&runs), 0);
        assert_eq!(core::mem::size_of_val(&threshold), 4);
        assert_eq!(empty.requirements(4).expect("valid").sample_reads, 0);
        assert_eq!(runs.requirements(4).expect("valid").sample_reads, 8);
        assert_eq!(threshold.requirements(4).expect("valid").sample_reads, 4);
        assert_eq!(empty.descriptor().difference_threshold, None);
        assert_eq!(threshold.descriptor().difference_threshold, Some(9));
        assert!(!empty.descriptor().run_lengths);
        assert!(runs.descriptor().run_lengths);
        let full_descriptor = full_profile().descriptor();
        assert_eq!(full_descriptor.maximum_samples, MAX_LEN);
        assert!(full_descriptor.run_lengths);
        assert_eq!(full_descriptor.difference_threshold, Some(40));
        assert!(full_descriptor.time_reversal_asymmetry);
        assert!(full_descriptor.data_range_modes);
        assert_eq!(WINDOW_SHAPE.minimum_samples, 1);
        assert_eq!(WINDOW_RUN_LENGTHS.minimum_samples, 1);
        assert_eq!(WINDOW_DIFFERENCE_THRESHOLD.minimum_samples, 2);
        assert_eq!(WINDOW_TIME_REVERSAL_ASYMMETRY.minimum_samples, 2);
        assert_eq!(WINDOW_DATA_RANGE_MODES.minimum_samples, 1);

        let empty_output = empty.evaluate(&[1, 2, 3, 4]).expect("valid");
        assert_eq!(core::mem::size_of_val(&empty_output), 0);
        let runs_output = runs.evaluate(&[1, 2, 3, 4]).expect("valid");
        assert!(core::mem::size_of_val(&runs_output) > 0);
    }

    #[test]
    fn selected_subview_reads_exactly_its_declared_range() {
        let values = [99_i16, -8, -5, -2, 1, 4, 7, 10, -99];
        let reads = core::cell::Cell::new(0_usize);
        let outside = core::cell::Cell::new(false);
        let source = FunctionView::new(values.len(), |index| {
            reads.set(reads.get() + 1);
            if index == 0 || index == values.len() - 1 {
                outside.set(true);
            }
            values.get(index).copied()
        });
        let selected = SubView::new(&source, 1, 7).expect("valid subrange");
        let profile = full_profile();
        let requirements = profile.requirements(7).expect("valid window");
        let result = profile.evaluate(&selected).expect("valid view contract");
        assert_eq!(reads.get(), requirements.sample_reads);
        assert!(!outside.get());
        assert_eq!(result.run_lengths.longest_above_mean, 3);
    }

    #[test]
    fn maximum_window_and_i16_extrema_have_proven_headroom() {
        let mut samples = [0_i16; MAX_LEN];
        for (index, sample) in samples.iter_mut().enumerate() {
            *sample = if index % 2 == 0 { i16::MIN } else { i16::MAX };
        }
        let actual = full_profile()
            .evaluate(&samples)
            .expect("declared domain is representable");
        let expected = oracle(&samples, 40);
        assert_eq!(actual.run_lengths, expected.runs);
        assert_eq!(actual.difference_threshold, expected.threshold);
        assert_eq!(actual.time_reversal_asymmetry, expected.time_reversal);
        assert_eq!(actual.data_range_modes, expected.modes);
    }
}

mod dynamics {
    use super::common::lcg::lcg32;

    use core::cell::Cell;

    use krabilorean::BitIndex;
    use krabilorean::Error;
    use krabilorean::feature_bank::periodicity::{
        PeriodicityResult, evaluate as evaluate_periodicity,
    };
    use krabilorean::personality::{BlockPrecisionPolicy, NearestTiesAway, TowardZero};
    use krabilorean::view::FunctionView;
    use krabilorean::windowed::dynamics::{
        BlockGaussianMiProfile, BlockGaussianMiWorkspace, BlockRetainedCaptureProfile,
        BoundedRetainedCaptureProfile, DelayEmbeddingEvaluation, DelayEmbeddingProfile,
        DelayEmbeddingSnapshot, DelayEmbeddingWorkspace, FluctuationCrossoverProfile,
        GaussianMiProfile, GaussianMiWorkspace, ObservedBlockRetainedCaptureProfile,
    };

    fn gaussian_oracle(samples: &[i16], lags: usize) -> Vec<Option<f64>> {
        let count = samples.len() as f64;
        let mean = samples.iter().map(|sample| f64::from(*sample)).sum::<f64>() / count;
        let centered: Vec<_> = samples
            .iter()
            .map(|sample| f64::from(*sample) - mean)
            .collect();
        let energy = centered.iter().map(|value| value * value).sum::<f64>();
        (1..=lags.min(samples.len().saturating_sub(1)))
            .map(|lag| {
                if energy == 0.0 {
                    return None;
                }
                let product = centered[..centered.len() - lag]
                    .iter()
                    .zip(&centered[lag..])
                    .map(|(left, right)| left * right)
                    .sum::<f64>();
                let correlation = product / energy;
                if correlation.abs() >= 1.0 {
                    None
                } else {
                    Some(-0.5 * (1.0 - correlation * correlation).log2())
                }
            })
            .collect()
    }

    fn deterministic_signal(len: usize) -> Vec<i16> {
        let mut state = 0x6a09_e667_u32;
        (0..len)
            .map(|index| {
                state = lcg32(state);
                ((state >> 19) as i16)
                    .wrapping_sub(3_000)
                    .wrapping_add((index as i16 % 9) * 37)
            })
            .collect()
    }

    #[test]
    fn exact_gaussian_mi_matches_independent_floating_equation() {
        let corpora = [
            deterministic_signal(64),
            (0..64).map(|index| index as i16 - 31).collect(),
            (0..64)
                .map(|index| if index % 7 < 3 { 900 } else { -400 })
                .collect(),
            (0..64)
                .map(|index| ((index * 11 + index * index * 3) % 97) as i16 - 48)
                .collect(),
        ];
        let profile = GaussianMiProfile::<128, 24, i16>::new();
        for samples in &corpora {
            let mut workspace = GaussianMiWorkspace::new();
            let actual = profile
                .evaluate(samples.as_slice(), &mut workspace)
                .unwrap();
            let oracle = gaussian_oracle(samples, 24);
            assert_eq!(actual.points.len(), oracle.len());
            for (point, expected) in actual.points.iter().zip(oracle) {
                match (point.value.ok(), expected) {
                    (Some(value), Some(expected)) => {
                        let expected_bits = (expected * 65_536.0).round() as i64;
                        assert!(
                            (i64::from(value.to_bits()) - expected_bits).abs() <= 4,
                            "lag={}, actual={}, expected={expected_bits}",
                            point.lag,
                            value.to_bits()
                        );
                    }
                    (None, None) => {}
                    pair => panic!("defined-state mismatch at lag {}: {pair:?}", point.lag),
                }
            }
        }
    }

    #[test]
    fn lossless_block_gaussian_matches_exact_and_lossy_profiles_remain_explicit() {
        let samples: Vec<i16> = (0..24)
            .map(|index| ((index * 17 + index * index) % 31) as i16 - 15)
            .collect();
        let exact_profile = GaussianMiProfile::<32, 12, i16>::new();
        let mut exact_workspace = GaussianMiWorkspace::new();
        let exact = exact_profile
            .evaluate(samples.as_slice(), &mut exact_workspace)
            .unwrap();

        let block_profile =
            BlockGaussianMiProfile::<32, 12, 16, NearestTiesAway, i16>::new(16).unwrap();
        let mut block_workspace = BlockGaussianMiWorkspace::new();
        let block = block_profile
            .evaluate(samples.as_slice(), &mut block_workspace)
            .unwrap();
        assert_eq!(block.centered.plan().binary_shift().get(), 0);
        assert_eq!(block.curve.points, exact.points);
        assert_eq!(block.maximum_product_error.numerator, 0);

        let lossy = BlockGaussianMiProfile::<32, 12, 7, TowardZero, i16>::new(16).unwrap();
        let mut lossy_workspace = BlockGaussianMiWorkspace::new();
        let lossy_result = lossy
            .evaluate(samples.as_slice(), &mut lossy_workspace)
            .unwrap();
        assert!(lossy_result.centered.plan().binary_shift().get() > 0);
        assert!(lossy_result.maximum_product_error.numerator > 0);
    }

    #[test]
    fn shared_block_capture_profile_fixes_precision_and_reuses_one_artifact() {
        type Profile = BlockRetainedCaptureProfile<64, 12, 2, 12, 10, NearestTiesAway, i16>;
        let profile = Profile::new(
            6_000,
            BlockPrecisionPolicy::at_most_shift(BitIndex::<i32>::new(12).unwrap()),
        )
        .unwrap();
        let declared_plan = profile.scale_plan();
        assert!(declared_plan.binary_shift().get() <= 12);

        let samples = deterministic_signal(64);
        let reads = Cell::new(0_usize);
        let view = FunctionView::new(samples.len(), |index| {
            reads.set(reads.get() + 1);
            samples.get(index).copied()
        });
        let mut workspace = BlockGaussianMiWorkspace::new();
        let result = profile.evaluate(&view, &mut workspace).unwrap();
        assert_eq!(result.gaussian_mi.centered.plan(), declared_plan);
        assert_eq!(result.periodicity.artifact.plan(), declared_plan);
        assert_eq!(
            result.variance.centered_energy,
            result.gaussian_mi.centered.energy()
        );
        assert!(matches!(
            result.periodicity.result,
            PeriodicityResult::Defined(_)
        ));
        assert!(
            reads.get()
                <= profile
                    .requirements(samples.len())
                    .unwrap()
                    .maximum_sample_reads
        );

        let small = [1_i16, -1, 2, -2, 3, -3, 4, -4];
        let mut small_workspace = BlockGaussianMiWorkspace::new();
        assert_eq!(
            profile.evaluate(&small[..], &mut small_workspace),
            Err(Error::PrecisionBudgetExceeded)
        );
        let medium = [100_i16, -100, 200, -200, 300, -300, 400, -400];
        let medium_result = profile.evaluate(&medium[..], &mut small_workspace).unwrap();
        assert_eq!(medium_result.gaussian_mi.centered.plan(), declared_plan);
        assert_eq!(
            Profile::new(6_000, BlockPrecisionPolicy::lossless()),
            Err(Error::PrecisionBudgetExceeded)
        );
    }

    #[test]
    fn observed_window_block_profile_recovers_precision_hidden_by_static_envelope() {
        type Fixed = BlockRetainedCaptureProfile<128, 12, 2, 12, 8, NearestTiesAway, i16>;
        type Observed =
            ObservedBlockRetainedCaptureProfile<128, 12, 2, 12, 8, NearestTiesAway, i16>;
        let fixed = Fixed::new(32_768, BlockPrecisionPolicy::unrestricted()).unwrap();
        let observed = Observed::new(
            32_768,
            BlockPrecisionPolicy::at_most_shift(BitIndex::<i32>::new(8).unwrap()),
        )
        .unwrap();
        let samples: Vec<i16> = (0..128)
            .map(|index| 30_000 + ((index * 17 + index * index) % 13) as i16 - 6)
            .collect();
        let mut fixed_workspace = BlockGaussianMiWorkspace::new();
        assert_eq!(
            fixed.evaluate(samples.as_slice(), &mut fixed_workspace),
            Err(Error::PrecisionBudgetExceeded)
        );
        let mut observed_workspace = BlockGaussianMiWorkspace::new();
        let observed_result = observed
            .evaluate(samples.as_slice(), &mut observed_workspace)
            .unwrap();

        assert!(
            observed_result
                .gaussian_mi
                .centered
                .plan()
                .binary_shift()
                .get()
                < fixed.scale_plan().binary_shift().get()
        );
        assert!(
            observed_result
                .gaussian_mi
                .centered
                .plan()
                .binary_shift()
                .get()
                <= 8
        );
        assert_eq!(observed.gaussian_descriptor().block_scale, None);
    }

    #[test]
    fn bounded_retained_profile_is_shared_exact_and_matches_the_wide_oracle() {
        type Bounded = BoundedRetainedCaptureProfile<128, 12, 2, 12, i16>;
        let profile = Bounded::new(32_768).unwrap();
        assert!(profile.gaussian_descriptor().arithmetic.exact);
        assert_eq!(
            profile.requirements(128).unwrap().result_bytes,
            core::mem::size_of::<
                krabilorean::windowed::dynamics::BoundedRetainedCaptureEvaluation<'static>,
            >()
        );
        let samples: Vec<i16> = (0..128)
            .map(|index| ((index * 9_973 + index * index * 17) % 65_536 - 32_768) as i16)
            .collect();
        let exact_profile = GaussianMiProfile::<128, 12, i16>::new();
        let mut exact_workspace = GaussianMiWorkspace::new();
        let exact_gaussian = exact_profile
            .evaluate(samples.as_slice(), &mut exact_workspace)
            .unwrap();
        let exact_periodicity = evaluate_periodicity::<2, 12, i16>(samples.as_slice()).unwrap();

        let mut workspace = BlockGaussianMiWorkspace::new();
        let result = profile
            .evaluate(samples.as_slice(), &mut workspace)
            .unwrap();
        assert_eq!(result.gaussian_mi.curve.points, exact_gaussian.points);
        assert_eq!(result.periodicity.result, exact_periodicity);
        assert_eq!(
            result.variance.centered_energy,
            result.gaussian_mi.centered.energy()
        );
        assert_eq!(result.periodicity.artifact, result.gaussian_mi.centered);
    }

    #[test]
    fn gaussian_requirements_match_observed_view_reads() {
        let samples = deterministic_signal(37);
        let reads = Cell::new(0_usize);
        let view = FunctionView::new(samples.len(), |index| {
            reads.set(reads.get() + 1);
            samples.get(index).copied()
        });
        let profile = GaussianMiProfile::<64, 11, i16>::new();
        let requirements = profile.requirements(samples.len()).unwrap();
        let mut workspace = GaussianMiWorkspace::new();
        profile.evaluate(&view, &mut workspace).unwrap();
        assert_eq!(reads.get(), requirements.sample_reads);
    }

    fn embedding_oracle(samples: &[i16], delay: usize) -> (Vec<u64>, u32) {
        let distances: Vec<_> = (0..samples.len() - delay - 1)
            .map(|index| {
                let dx = f64::from(samples[index + 1]) - f64::from(samples[index]);
                let dy = f64::from(samples[index + delay + 1]) - f64::from(samples[index + delay]);
                ((dx.hypot(dy) * 65_536.0).floor()) as u64
            })
            .collect();
        let count = distances.len() as f64;
        let mean = distances.iter().map(|value| *value as f64).sum::<f64>() / count;
        let variance = distances
            .iter()
            .map(|value| {
                let difference = *value as f64 - mean;
                difference * difference
            })
            .sum::<f64>()
            / count;
        let discrepancy = ((variance / (mean * mean) - 1.0).abs() * 65_536.0).round() as u32;
        (distances, discrepancy)
    }

    fn defined_embedding(evaluation: DelayEmbeddingEvaluation<'_>) -> DelayEmbeddingSnapshot<'_> {
        match evaluation {
            DelayEmbeddingEvaluation::Defined(snapshot) => snapshot,
            DelayEmbeddingEvaluation::Undefined(reason) => {
                panic!("expected defined embedding, got {reason:?}")
            }
        }
    }

    #[test]
    fn delay_embedding_matches_independent_distance_and_moment_equations() {
        let samples = deterministic_signal(63);
        let profile = DelayEmbeddingProfile::<128, i16>::new(7).unwrap();
        let mut workspace = DelayEmbeddingWorkspace::new();
        let result = defined_embedding(
            profile
                .evaluate(samples.as_slice(), &mut workspace)
                .unwrap(),
        );
        let (distances, discrepancy) = embedding_oracle(&samples, 7);
        assert_eq!(result.distances_q16, distances);
        assert_eq!(
            result.exponential_shape_discrepancy.unwrap().to_bits(),
            discrepancy
        );
        assert_eq!(
            result.zero_distances as usize,
            distances.iter().filter(|distance| **distance == 0).count()
        );
    }

    #[test]
    fn dynamics_descriptors_and_requirements_expose_normative_choices() {
        let gaussian = GaussianMiProfile::<64, 12, i16>::new();
        let block = BlockGaussianMiProfile::<64, 12, 9, NearestTiesAway, i16>::new(2_000).unwrap();
        let embedding = DelayEmbeddingProfile::<64, i16>::new(7).unwrap();
        let crossover = FluctuationCrossoverProfile::<6>::new();
        assert!(gaussian.descriptor().arithmetic.exact);
        assert!(!block.descriptor().arithmetic.exact);
        assert_eq!(block.descriptor().arithmetic.significand_bits, Some(9));
        assert_eq!(embedding.descriptor().delay.get(), 7);
        assert_ne!(
            crossover.dfa_descriptor().source,
            crossover.rescaled_range_descriptor().source
        );
        assert_eq!(gaussian.requirements(32).unwrap().sample_reads, 64);
        assert_eq!(embedding.requirements(32).unwrap().sample_reads, 96);
        assert_eq!(crossover.requirements().unwrap().candidate_splits, 3);
    }
}

mod diagnostic {

    use krabilorean::Error;
    use krabilorean::policy::CounterWord;
    use krabilorean::windowed::diagnostic::{
        DiagnosticConfig, DiagnosticProfile, DiagnosticValues, DiagnosticWorkspace, OutlierTiming,
    };

    fn classify<const SYMBOLS: usize>(sample: i16) -> usize {
        let biased = u32::from((sample as u16) ^ 0x8000);
        ((biased * SYMBOLS as u32) >> 16) as usize
    }

    fn entropy(counts: impl Iterator<Item = u32>, total: usize) -> f64 {
        if total == 0 {
            return 0.0;
        }
        counts
            .filter(|count| *count != 0)
            .map(|count| {
                let probability = f64::from(count) / total as f64;
                -probability * probability.log2()
            })
            .sum()
    }

    fn mutual_information<const SYMBOLS: usize>(samples: &[i16], lag: usize) -> f64 {
        let pairs = samples.len().saturating_sub(lag);
        if pairs == 0 {
            return 0.0;
        }
        let mut joint = [[0_u32; SYMBOLS]; SYMBOLS];
        let mut left = [0_u32; SYMBOLS];
        let mut right = [0_u32; SYMBOLS];
        for index in 0..pairs {
            let from = classify::<SYMBOLS>(samples[index]);
            let to = classify::<SYMBOLS>(samples[index + lag]);
            joint[from][to] += 1;
            left[from] += 1;
            right[to] += 1;
        }
        let pairs = pairs as f64;
        let mut result = 0.0;
        for from in 0..SYMBOLS {
            for (to, count) in joint[from].iter().copied().enumerate() {
                if count != 0 {
                    let joint_probability = f64::from(count) / pairs;
                    let independent =
                        f64::from(left[from]) * f64::from(right[to]) / (pairs * pairs);
                    result += joint_probability * (joint_probability / independent).log2();
                }
            }
        }
        result
    }

    fn assert_timing(actual: OutlierTiming, expected: &[u32]) {
        assert_eq!(usize::from(actual.events), expected.len());
        let index_sum = expected.iter().map(|index| u64::from(*index)).sum::<u64>();
        assert_eq!(actual.index_sum, index_sum);
        if expected.is_empty() {
            assert_eq!(actual.span, None);
        } else {
            let span = actual.span.unwrap();
            assert_eq!(u32::from(span.first_index), expected[0]);
            assert_eq!(u32::from(span.last_index), *expected.last().unwrap());
            assert_eq!(span.mean_index.numerator, index_sum);
            assert_eq!(span.mean_index.denominator.get(), expected.len() as u64);
        }
        if expected.len() < 2 {
            assert_eq!(actual.intervals, None);
        } else {
            let distances: Vec<_> = expected.windows(2).map(|pair| pair[1] - pair[0]).collect();
            let intervals = actual.intervals.unwrap();
            assert_eq!(
                intervals.mean.numerator,
                u64::from(expected.last().unwrap() - expected[0])
            );
            assert_eq!(
                intervals.mean.denominator.get(),
                (expected.len() - 1) as u64
            );
            assert_eq!(
                Some(u32::from(intervals.longest.get())),
                distances.into_iter().max()
            );
        }
    }

    /// Checks every counter word against the oracles, and that each word gives the same values.
    ///
    /// Values are compared through their `Debug` text, which prints a count the same way at every
    /// word, so every field of the narrow and wide results must agree.
    fn assert_against_batch<const MAX_LEN: usize, const SYMBOLS: usize>(samples: &[i16]) {
        let narrow = format!(
            "{:?}",
            assert_against_batch_in::<MAX_LEN, SYMBOLS, u8>(samples)
        );
        assert_eq!(
            format!(
                "{:?}",
                assert_against_batch_in::<MAX_LEN, SYMBOLS, u16>(samples)
            ),
            narrow
        );
        assert_eq!(
            format!(
                "{:?}",
                assert_against_batch_in::<MAX_LEN, SYMBOLS, u32>(samples)
            ),
            narrow
        );
    }

    fn wide<C: CounterWord>(count: C) -> u64 {
        count.to_u64()
    }

    fn widened<const SYMBOLS: usize, C: CounterWord>(
        matrix: &[[C; SYMBOLS]; SYMBOLS],
    ) -> [[u32; SYMBOLS]; SYMBOLS] {
        matrix.map(|row| row.map(|count| u32::try_from(count.to_u64()).unwrap()))
    }

    fn assert_against_batch_in<const MAX_LEN: usize, const SYMBOLS: usize, C: CounterWord>(
        samples: &[i16],
    ) -> DiagnosticValues<C, i16> {
        let config = DiagnosticConfig::new(1_000, 3, -20_000, 20_000).unwrap();
        let profile = DiagnosticProfile::<MAX_LEN, SYMBOLS, C, i16>::new(config).unwrap();
        let mut workspace = DiagnosticWorkspace::new();
        let actual = profile.evaluate(samples, &mut workspace).unwrap();

        let differences: Vec<i32> = samples
            .windows(2)
            .map(|pair| i32::from(pair[1]) - i32::from(pair[0]))
            .collect();
        assert_eq!(actual.artifacts.differences, differences);
        let expected_symbols: Vec<u8> = samples
            .iter()
            .map(|sample| classify::<SYMBOLS>(*sample) as u8)
            .collect();
        assert_eq!(actual.artifacts.symbols, expected_symbols);
        let mut expected_transitions = [[0_u32; SYMBOLS]; SYMBOLS];
        for pair in expected_symbols.windows(2) {
            expected_transitions[usize::from(pair[0])][usize::from(pair[1])] += 1;
        }
        assert_eq!(widened(actual.artifacts.transitions), expected_transitions);
        let mut expected_delayed = [[0_u32; SYMBOLS]; SYMBOLS];
        for index in 0..expected_symbols.len().saturating_sub(3) {
            expected_delayed[usize::from(expected_symbols[index])]
                [usize::from(expected_symbols[index + 3])] += 1;
        }
        assert_eq!(widened(actual.artifacts.delayed_pairs), expected_delayed);

        let exceeding = differences
            .iter()
            .filter(|difference| difference.unsigned_abs() > 1_000)
            .count();
        assert_eq!(wide(actual.pnn_change_rate.exceeding), exceeding as u64);
        assert_eq!(
            wide(actual.pnn_change_rate.differences),
            differences.len() as u64
        );
        assert_eq!(
            wide(actual.time_reversal_asymmetry.differences),
            differences.len() as u64
        );
        assert_eq!(usize::from(actual.samples.get()), samples.len());
        if !differences.is_empty() {
            let expected = exceeding as f64 / differences.len() as f64;
            assert!(
                (actual.pnn_change_rate.rate.unwrap().fixed.to_num::<f64>() - expected).abs()
                    < 1.0 / 65_536.0
            );
        }

        let residuals: Vec<i64> = samples
            .windows(3)
            .map(|values| i64::from(values[2]) - (2 * i64::from(values[1]) - i64::from(values[0])))
            .collect();
        assert_eq!(
            actual.local_forecast_error.absolute_error_sum,
            residuals
                .iter()
                .map(|value| value.unsigned_abs())
                .sum::<u64>()
        );
        assert_eq!(
            actual.local_forecast_error.squared_error_sum,
            residuals
                .iter()
                .map(|value| value.unsigned_abs().pow(2))
                .sum::<u64>()
        );
        // The forecast count and exact means, from the residuals directly.
        assert_eq!(
            wide(actual.local_forecast_error.forecasts),
            residuals.len() as u64
        );
        match actual.local_forecast_error.means {
            None => assert!(residuals.is_empty()),
            Some(means) => {
                let n = residuals.len() as u64;
                let absolute: u64 = residuals.iter().map(|value| value.unsigned_abs()).sum();
                let squared: u64 = residuals
                    .iter()
                    .map(|value| value.unsigned_abs().pow(2))
                    .sum();
                assert_eq!(
                    (means.absolute.numerator, means.absolute.denominator.get()),
                    (absolute, n)
                );
                assert_eq!(
                    (means.squared.numerator, means.squared.denominator.get()),
                    (squared, n)
                );
                // Q32.32 truncated toward zero.
                let expected_bits = (u128::from(absolute) << 32) / u128::from(n);
                assert_eq!(u128::from(means.absolute_fixed.to_bits()), expected_bits);
            }
        }
        // The strongest edge: largest count, lowest row-major cell on ties.
        let mut strongest: Option<(u8, u8, u32)> = None;
        for (from, row) in expected_transitions.iter().enumerate() {
            for (to, &count) in row.iter().enumerate() {
                if count > strongest.map_or(0, |edge| edge.2) {
                    strongest = Some((from as u8, to as u8, count));
                }
            }
        }
        assert_eq!(
            actual.transition_structure.strongest_edge.map(|edge| (
                edge.from,
                edge.to,
                wide(C::nonzero_get(edge.count))
            )),
            strongest.map(|(from, to, count)| (from, to, u64::from(count)))
        );
        let cubes = differences
            .iter()
            .map(|difference| i64::from(*difference).pow(3))
            .sum::<i64>();
        assert_eq!(actual.time_reversal_asymmetry.sum_cubed_differences, cubes);

        let sum = samples.iter().map(|sample| i64::from(*sample)).sum::<i64>();
        let count = samples.len() as i64;
        let mut above = 0_u32;
        let mut longest_above = 0_u32;
        for sample in samples {
            if i64::from(*sample) * count > sum {
                above += 1;
                longest_above = longest_above.max(above);
            } else {
                above = 0;
            }
        }
        let mut decreasing = 0_u32;
        let mut longest_decreasing = 0_u32;
        for difference in &differences {
            if *difference < 0 {
                decreasing += 1;
                longest_decreasing = longest_decreasing.max(decreasing);
            } else {
                decreasing = 0;
            }
        }
        assert_eq!(
            wide(actual.long_stretches.above_mean_samples),
            u64::from(longest_above)
        );
        assert_eq!(
            wide(actual.long_stretches.decreasing_transitions),
            u64::from(longest_decreasing)
        );

        let transition_total = samples.len().saturating_sub(1);
        let expected_entropy = entropy(
            expected_transitions
                .iter()
                .flat_map(|row| row.iter().copied()),
            transition_total,
        );
        if transition_total != 0 {
            let fixed_entropy = actual
                .motif_entropy
                .distribution
                .unwrap()
                .entropy_bits
                .to_num::<f64>();
            assert!((fixed_entropy - expected_entropy).abs() < 4.0 / 65_536.0);
        }
        if samples.len() > 3 {
            let expected_mi = mutual_information::<SYMBOLS>(samples, 3);
            let fixed_mi = actual
                .lagged_mutual_information
                .estimate
                .unwrap()
                .bits
                .to_num::<f64>();
            assert!((fixed_mi - expected_mi).abs() < 6.0 / 65_536.0);
        }

        let negative: Vec<u32> = samples
            .iter()
            .enumerate()
            .filter(|(_, sample)| **sample < -20_000)
            .map(|(index, _)| index as u32)
            .collect();
        let positive: Vec<u32> = samples
            .iter()
            .enumerate()
            .filter(|(_, sample)| **sample > 20_000)
            .map(|(index, _)| index as u32)
            .collect();
        assert_timing(actual.outlier_timings.negative, &negative);
        assert_timing(actual.outlier_timings.positive, &positive);

        let transitions = &actual.transition_structure;
        assert_eq!(
            wide(transitions.self_transitions)
                + wide(transitions.upward_transitions)
                + wide(transitions.downward_transitions),
            wide(transitions.transitions)
        );
        assert_eq!(wide(transitions.transitions), transition_total as u64);
        assert_eq!(wide(actual.motif_entropy.motifs), transition_total as u64);
        let occupied = expected_transitions
            .iter()
            .flatten()
            .filter(|&&count| count != 0)
            .count() as u64;
        assert_eq!(wide(transitions.occupied_edges), occupied);
        assert_eq!(
            actual
                .motif_entropy
                .distribution
                .map_or(0, |distribution| wide(C::nonzero_get(
                    distribution.occupied_motifs
                ))),
            occupied
        );
        assert_eq!(
            actual
                .lagged_mutual_information
                .estimate
                .map_or(0, |estimate| wide(C::nonzero_get(estimate.pairs))),
            samples.len().saturating_sub(3) as u64
        );
        actual.values()
    }

    #[test]
    fn u8_pair_counts_hold_a_full_256_sample_window() {
        let profile =
            DiagnosticProfile::<256, 8, u8, i16>::new(DiagnosticConfig::new(0, 1, -1, 1).unwrap())
                .unwrap();
        let mut workspace = DiagnosticWorkspace::new();
        // A constant window puts all 255 adjacent pairs in one cell, the most `u8` holds.
        let result = profile.evaluate(&[0_i16; 256], &mut workspace).unwrap();
        let symbol = usize::from(result.artifacts.symbols[0]);
        assert_eq!(result.artifacts.transitions[symbol][symbol], u8::MAX);
        assert_eq!(result.artifacts.delayed_pairs[symbol][symbol], u8::MAX);
        // The sample count reaches `N`, past `u8`, so it is a `u16`.
        assert_eq!(result.samples.get(), 256);
        let structure = result.transition_structure;
        assert_eq!(
            (
                structure.transitions,
                structure.self_transitions,
                structure.occupied_edges
            ),
            (u8::MAX, u8::MAX, 1)
        );
        assert_eq!(structure.strongest_edge.unwrap().count.get(), u8::MAX);
        assert_eq!(result.motif_entropy.motifs, u8::MAX);
        assert_eq!(
            result
                .motif_entropy
                .distribution
                .unwrap()
                .occupied_motifs
                .get(),
            1
        );
        assert_eq!(
            result
                .lagged_mutual_information
                .estimate
                .unwrap()
                .pairs
                .get(),
            u8::MAX
        );
        assert_eq!(result.pnn_change_rate.differences, u8::MAX);
        assert_eq!(result.time_reversal_asymmetry.differences, u8::MAX);
        assert_eq!(result.local_forecast_error.forecasts, 254);
        // The outlier thresholds are -1 and 1, so a zero window has none.
        assert_eq!(result.outlier_timings.positive.events, 0);
        let wide = DiagnosticProfile::<256, 8, u32, i16>::new(profile.config()).unwrap();
        let mut wide_workspace = DiagnosticWorkspace::new();
        assert_eq!(
            format!(
                "{:?}",
                wide.evaluate(&[0_i16; 256], &mut wide_workspace)
                    .unwrap()
                    .values()
            ),
            format!("{:?}", result.values())
        );
    }

    /// Each count bounded by `N - 1` reaches 255 in a `u8` at `MAX_LEN = 256`, and the outlier
    /// events, bounded by `N`, reach 256 in their `u16`.
    #[test]
    fn u8_counts_reach_their_bounds_in_a_256_sample_window() {
        let profile =
            DiagnosticProfile::<256, 8, u8, i16>::new(DiagnosticConfig::new(0, 1, -1, 1).unwrap())
                .unwrap();
        let mut workspace = DiagnosticWorkspace::new();

        // Every step changes by more than the pNN threshold of 0.
        let alternating: [i16; 256] =
            core::array::from_fn(|index| if index % 2 == 0 { -5 } else { 5 });
        let result = profile.evaluate(&alternating, &mut workspace).unwrap();
        assert_eq!(result.pnn_change_rate.exceeding, u8::MAX);

        // A strictly decreasing ramp: every difference is negative.
        let ramp: [i16; 256] = core::array::from_fn(|index| 127 - index as i16);
        let result = profile.evaluate(&ramp, &mut workspace).unwrap();
        assert_eq!(result.long_stretches.decreasing_transitions, u8::MAX);

        // One low sample, then 255 samples strictly above the mean. They are also all above the
        // positive threshold.
        let step: [i16; 256] = core::array::from_fn(|index| if index == 0 { -100 } else { 100 });
        let result = profile.evaluate(&step, &mut workspace).unwrap();
        assert_eq!(result.long_stretches.above_mean_samples, u8::MAX);
        assert_eq!(result.outlier_timings.positive.events, 255);
        assert_eq!(result.outlier_timings.negative.events, 1);

        // Every sample is an outlier: 256 events.
        let result = profile.evaluate(&[100_i16; 256], &mut workspace).unwrap();
        assert_eq!(result.outlier_timings.positive.events, 256);
        let result = profile.evaluate(&[-100_i16; 256], &mut workspace).unwrap();
        assert_eq!(result.outlier_timings.negative.events, 256);
    }

    #[test]
    fn pair_count_word_must_hold_max_len_minus_one() {
        let config = DiagnosticConfig::new(0, 1, -1, 1).unwrap();
        assert!(DiagnosticProfile::<256, 8, u8, i16>::new(config).is_ok());
        assert_eq!(
            DiagnosticProfile::<257, 8, u16, i16>::new(config),
            Err(Error::InvalidConfiguration)
        );
    }

    #[test]
    fn diagnostics_match_wider_batch_oracles_across_adversarial_windows() {
        assert_against_batch::<64, 8>(&[7]);
        assert_against_batch::<64, 8>(&[7; 31]);
        assert_against_batch::<64, 8>(&[-32_768, 32_767, -32_768, 32_767]);
        assert_against_batch::<64, 8>(&[-30_000, -21_000, -5, 0, 5, 21_000, 30_000]);
        assert_against_batch::<64, 8>(&[9, 8, 7, 6, 5, 9, 10, 11, 3, -8, -20]);
        let pseudo_random: Vec<i16> = (0_i32..64)
            .map(|index| (((index * 7_919 + 104_729) & 0xffff) - 32_768) as i16)
            .collect();
        for len in 1..=pseudo_random.len() {
            assert_against_batch::<64, 8>(&pseudo_random[..len]);
        }
        assert_against_batch::<64, 2>(&pseudo_random);
        assert_against_batch::<64, 4>(&pseudo_random);
        assert_against_batch::<64, 16>(&pseudo_random);
    }

    #[test]
    fn short_windows_and_configuration_failures_are_explicit() {
        assert_eq!(
            DiagnosticConfig::new(0, 0, -1_i16, 1),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            DiagnosticConfig::new(0, 1, 2_i16, 1),
            Err(Error::InvalidConfiguration)
        );
        let profile =
            DiagnosticProfile::<4, 4, u8, i16>::new(DiagnosticConfig::new(0, 1, -1, 1).unwrap())
                .unwrap();
        let descriptor = profile.descriptor();
        assert_eq!(descriptor.maximum_samples, 4);
        assert_eq!(descriptor.symbols, 4);
        assert_eq!(descriptor.fields.len(), 8);
        assert_eq!(
            descriptor.fields[0].id,
            "org.krabilorean/window/diagnostic/local-linear-forecast-error/i16/v1"
        );
        let mut workspace = DiagnosticWorkspace::new();
        assert!(matches!(
            profile.evaluate(&[][..], &mut workspace),
            Err(Error::EmptyInput)
        ));
        assert!(matches!(
            profile.evaluate(&[0; 5], &mut workspace),
            Err(Error::CapacityExceeded)
        ));
        let single = profile.evaluate(&[0], &mut workspace).unwrap();
        assert_eq!(single.local_forecast_error.means, None);
        assert_eq!(single.local_forecast_error.forecasts, 0);
        assert_eq!(single.transition_structure.strongest_edge, None);
        assert_eq!(single.pnn_change_rate.rate, None);
        assert_eq!(single.motif_entropy.distribution, None);
        assert_eq!(single.lagged_mutual_information.estimate, None);
    }
}

mod online_window_agreement {
    use super::common::oracle::q30;
    use core::cell::Cell;

    use krabilorean::arithmetic::{NearestTiesAway, RoundingPolicy};
    use krabilorean::distribution::{BucketView, ExactDistributionQueries, Quantile};
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::metadata::{History, ONLINE_EXTREMA, ONLINE_SUCCESSIVE_DIFFERENCE};
    use krabilorean::online::{EwMean, LinearHistogram, OnlineBuilder};
    use krabilorean::policy::Checked;
    use krabilorean::view::{FunctionView, SubView};
    use krabilorean::windowed::{
        Autocorrelation, AutocorrelationUndefined, BasicProfile, Workspace,
        basic_capacities_are_valid,
    };
    use krabilorean::{BitIndex, Error, Quality};

    const MAX_LEN: usize = 256;

    const BINS: usize = 16;

    const LAGS: usize = 32;

    const CONSTANT: &[i16] = &[3, 3, 3, 3, 3];

    const RAMP: &[i16] = &[-8, -5, -2, 1, 4, 7, 10];

    const FALLING: &[i16] = &[12, 8, 5, 1, -4, -10];

    const ALTERNATING: &[i16] = &[-12, 12, -12, 12, -12, 12, -12, 12];

    const IMPULSE: &[i16] = &[0, 0, 0, 15, 0, 0, 0, 0, 0];

    const QUANTIZED: &[i16] = &[-16, -16, -12, -12, -12, -1, -1, 0, 0, 15, 15, 15];

    const OUT_OF_RANGE: &[i16] = &[i16::MIN, -17, -16, 15, 16, i16::MAX];

    const AWKWARD: &[i16] = &[7, -3, 7, 2, -11, 6, 6, -4, 9, 1, -7];

    const CORPUS: &[(&str, &[i16])] = &[
        ("one", &[7]),
        ("constant", CONSTANT),
        ("ramp", RAMP),
        ("falling", FALLING),
        ("alternating", ALTERNATING),
        ("impulse", IMPULSE),
        ("quantized", QUANTIZED),
        ("out-of-range", OUT_OF_RANGE),
        ("awkward", AWKWARD),
    ];

    /// A positive autocorrelation lag as the window result reports it.
    fn positive_u8(lag: usize) -> core::num::NonZeroU8 {
        core::num::NonZeroU8::new(u8::try_from(lag).unwrap()).unwrap()
    }

    fn bounds() -> HistogramBounds<i16> {
        HistogramBounds::new(-16, 15).expect("fixed test bounds are valid")
    }

    fn window_profile() -> BasicProfile<MAX_LEN, BINS, LAGS, u16, i16> {
        BasicProfile::new(bounds())
    }

    /// The window's `u16` bin counts widened to the online histogram's `u32` counter.
    fn widened(counts: &[u16]) -> Vec<u32> {
        counts.iter().copied().map(u32::from).collect()
    }

    /// The window histogram is the same bucket view as the online histogram of the same samples:
    /// every bucket, the sample total and quality, and every shared exact-distribution query, with
    /// counts compared after widening the window's `u16`.
    fn assert_same_bucket_view(
        online: &(impl ExactDistributionQueries<u32, i16> + ?Sized),
        window: &(impl ExactDistributionQueries<u16, i16> + ?Sized),
        name: &str,
    ) {
        assert_eq!(online.bucket_slots(), window.bucket_slots(), "{name}");
        for index in 0..online.bucket_slots() {
            assert_eq!(
                online
                    .bucket(index)
                    .map(|bucket| (bucket.values, bucket.count)),
                window
                    .bucket(index)
                    .map(|bucket| (bucket.values, u32::from(bucket.count))),
                "{name} bucket {index}"
            );
        }
        assert_eq!(
            BucketView::samples(online),
            u32::from(BucketView::samples(window)),
            "{name}"
        );
        assert_eq!(online.quality(), window.quality(), "{name}");
        assert_eq!(online.occupancy(), window.occupancy(), "{name}");
        assert_eq!(
            online
                .mode()
                .unwrap()
                .map(|mode| (mode.index, mode.values, mode.count.get())),
            window.mode().unwrap().map(|mode| (
                mode.index,
                mode.values,
                u32::from(mode.count.get())
            )),
            "{name}"
        );
        for (numerator, denominator) in [(0, 1), (1, 4), (1, 2), (3, 4), (1, 1)] {
            let quantile = Quantile::new(numerator, denominator).unwrap();
            assert_eq!(
                online
                    .quantile_bounds(quantile)
                    .unwrap()
                    .map(|bounds| (bounds.rank, bounds.values)),
                window
                    .quantile_bounds(quantile)
                    .unwrap()
                    .map(|bounds| (u32::from(bounds.rank), bounds.values)),
                "{name} quantile {numerator}/{denominator}"
            );
        }
        for threshold in [i16::MIN, -17, -16, -1, 0, 7, 15, 16, i16::MAX] {
            let left = online.tail_bounds(threshold).unwrap();
            let right = window.tail_bounds(threshold).unwrap();
            assert_eq!(
                [
                    left.at_or_below.minimum,
                    left.at_or_below.maximum,
                    left.at_or_above.minimum,
                    left.at_or_above.maximum,
                ],
                [
                    right.at_or_below.minimum,
                    right.at_or_below.maximum,
                    right.at_or_above.minimum,
                    right.at_or_above.maximum,
                ]
                .map(u32::from),
                "{name} tail {threshold}"
            );
        }
    }

    fn independent_batch(values: &[i16]) -> (i128, i128, i128) {
        let sum = values.iter().map(|value| i128::from(*value)).sum();
        let squares = values
            .iter()
            .map(|value| {
                let widened = i128::from(*value);
                widened * widened
            })
            .sum();
        let differences = values
            .windows(2)
            .map(|pair| (i128::from(pair[1]) - i128::from(pair[0])).abs())
            .sum();
        (sum, squares, differences)
    }

    fn independent_autocorrelation_q30(values: &[i16], lags: usize) -> Option<Vec<i32>> {
        let count = i128::try_from(values.len()).expect("test lengths fit i128");
        let sum: i128 = values.iter().map(|value| i128::from(*value)).sum();
        let centered: Vec<i128> = values
            .iter()
            .map(|value| count * i128::from(*value) - sum)
            .collect();
        let energy: i128 = centered.iter().map(|value| value * value).sum();
        if energy == 0 {
            return None;
        }

        let evaluated = lags.min(values.len());
        Some(
            (0..evaluated)
                .map(|lag| {
                    let numerator: i128 = centered
                        .iter()
                        .zip(centered.iter().skip(lag))
                        .map(|(left, right)| left * right)
                        .sum();
                    q30(numerator, energy)
                })
                .collect(),
        )
    }

    fn first_non_positive(values: &[i32]) -> Option<usize> {
        values
            .iter()
            .copied()
            .enumerate()
            .skip(1)
            .find_map(|(lag, value)| (value <= 0).then_some(lag))
    }

    fn first_local_minimum(values: &[i32]) -> Option<usize> {
        values
            .windows(3)
            .position(|window| window[1] < window[0] && window[1] < window[2])
            .map(|index| index + 1)
    }

    #[test]
    fn corpus_matches_independent_oracles_and_cross_model_invariants() {
        for (name, values) in CORPUS {
            let mut online = OnlineBuilder::<i16>::new()
                .extrema::<Checked, u32>()
                .ew_mean::<2, Checked, u32>()
                .moments::<Checked, u32>()
                .successive_difference::<Checked, u32>()
                .linear_histogram::<BINS, Checked, u32>(bounds())
                .build();
            for sample in *values {
                online.update(*sample).expect("corpus is representable");
            }

            let mut workspace = Workspace::<MAX_LEN, BINS, LAGS, u16, i16>::new();
            let window = window_profile()
                .evaluate(*values, &mut workspace)
                .expect("non-empty corpus window is valid");
            let snapshot = online.snapshot();
            let extrema = snapshot.extrema.expect("non-empty extrema");
            let moments = snapshot.moments.expect("non-empty moments");
            let difference = snapshot.difference.expect("non-empty difference state");
            let (oracle_sum, oracle_squares, oracle_differences) = independent_batch(values);

            assert_eq!(extrema.minimum, window.summary.minimum, "{name}");
            assert_eq!(extrema.maximum, window.summary.maximum, "{name}");
            assert_eq!(
                moments.samples.get(),
                u32::from(window.summary.samples),
                "{name}"
            );
            assert_eq!(i128::from(moments.sum), oracle_sum, "{name}");
            assert_eq!(i128::from(moments.sum_of_squares), oracle_squares, "{name}");
            assert_eq!(moments.sum, window.summary.sum, "{name}");
            assert_eq!(
                moments.sum_of_squares, window.summary.sum_of_squares,
                "{name}"
            );
            assert_eq!(
                i128::from(difference.absolute_sum),
                oracle_differences,
                "{name}"
            );
            assert_eq!(
                difference.absolute_sum, window.summary.absolute_difference_sum,
                "{name}"
            );

            let count = i128::try_from(values.len()).expect("test length fits");
            let variance_numerator = count * oracle_squares - oracle_sum * oracle_sum;
            assert_eq!(
                i128::from(window.summary.population_variance.numerator),
                variance_numerator,
                "{name}"
            );
            assert_eq!(
                i128::from(window.summary.population_variance.denominator.get()),
                count * count,
                "{name}"
            );

            assert_eq!(
                snapshot.histogram.counts[..],
                widened(window.histogram.counts)[..],
                "{name}"
            );
            assert_eq!(
                snapshot.histogram.below,
                u32::from(window.histogram.below),
                "{name}"
            );
            assert_eq!(
                snapshot.histogram.above,
                u32::from(window.histogram.above),
                "{name}"
            );
            assert_eq!(
                snapshot
                    .histogram
                    .mode
                    .map(|mode| (mode.bin, mode.count.get())),
                window
                    .histogram
                    .mode
                    .map(|mode| (mode.bin, u32::from(mode.count.get()))),
                "{name}"
            );
            let accounted = widened(window.histogram.counts).iter().sum::<u32>()
                + u32::from(window.histogram.below)
                + u32::from(window.histogram.above);
            assert_eq!(accounted, u32::from(window.summary.samples), "{name}");
            assert_eq!(window.histogram.samples, window.summary.samples, "{name}");
            assert_same_bucket_view(&snapshot.histogram, &window.histogram, name);

            match (
                independent_autocorrelation_q30(values, LAGS),
                window.autocorrelation,
            ) {
                (None, Autocorrelation::Undefined(AutocorrelationUndefined::ZeroVariance)) => {}
                (Some(expected), Autocorrelation::Defined(observed)) => {
                    assert_eq!(observed.values_q30, expected, "{name}");
                    assert_eq!(
                        observed.first_non_positive,
                        first_non_positive(&expected).map(positive_u8),
                        "{name}"
                    );
                    assert_eq!(
                        observed.first_local_minimum,
                        first_local_minimum(&expected).map(positive_u8),
                        "{name}"
                    );
                    assert_eq!(observed.quality, Quality::Approximate, "{name}");
                }
                mismatch => panic!("autocorrelation mismatch for {name}: {mismatch:?}"),
            }

            let ewma = snapshot.ew_mean.expect("non-empty EWMA");
            assert_eq!(ewma.quality, Quality::Approximate, "{name}");
            assert_eq!(ewma.alpha_shift, 2, "{name}");
            assert_eq!(ewma.fractional_bits, 16, "{name}");
        }
    }

    #[test]
    fn ewma_matches_independent_i128_recurrence() {
        let values = [0_i16, 7, 7, -3, 12, -12, 1];
        let mut observed = EwMean::<3, 16, NearestTiesAway, Checked, u32, i16>::new();
        let mut oracle = 0_i128;

        for (index, sample) in values.iter().copied().enumerate() {
            observed.update(sample).expect("representable sample");
            let sample_q = i128::from(sample) << 16;
            if index == 0 {
                oracle = sample_q;
            } else {
                let delta = sample_q - oracle;
                let divisor = 1_i128 << 3;
                let quotient = delta / divisor;
                let remainder = delta % divisor;
                let rounded = if remainder.abs() * 2 >= divisor {
                    quotient + remainder.signum()
                } else {
                    quotient
                };
                oracle += rounded;
            }
            assert_eq!(
                i128::from(observed.snapshot().expect("defined").mean_q),
                oracle
            );
        }
    }

    #[test]
    fn empty_capacity_and_constant_semantics_are_explicit() {
        let mut workspace = Workspace::<MAX_LEN, BINS, LAGS, u16, i16>::new();
        assert_eq!(
            window_profile().evaluate(&[] as &[i16], &mut workspace),
            Err(Error::EmptyInput)
        );
        assert!(!basic_capacities_are_valid::<0, BINS, LAGS, u8>());
        assert!(!basic_capacities_are_valid::<8, BINS, 9, u8>());

        let constant = [5_i16; 4];
        let result = window_profile()
            .evaluate(&constant, &mut workspace)
            .expect("constant scalar summary is valid");
        assert_eq!(result.summary.population_variance.numerator, 0);
        assert_eq!(
            result.autocorrelation,
            Autocorrelation::Undefined(AutocorrelationUndefined::ZeroVariance)
        );
    }

    #[test]
    fn sample_read_requirements_and_subranges_are_executable() {
        let values = [-9_i16, -6, -3, 0, 3, 6, 9];
        let reads = Cell::new(0_usize);
        let touched = Cell::new(0_u16);
        let source = FunctionView::new(values.len(), |index| {
            reads.set(reads.get() + 1);
            if index < 16 {
                touched.set(touched.get() | (1_u16 << index));
            }
            values.get(index).copied()
        });
        let selected = SubView::new(&source, 2, 3).expect("valid subrange");
        let profile = window_profile();
        let requirements = profile.requirements(3).expect("valid length");
        let mut workspace = Workspace::<MAX_LEN, BINS, LAGS, u16, i16>::new();
        let result = profile
            .evaluate(&selected, &mut workspace)
            .expect("valid subrange evaluation");

        assert_eq!(reads.get(), requirements.sample_reads);
        assert_eq!(touched.get(), (1_u16 << 2) | (1_u16 << 3) | (1_u16 << 4));
        assert_eq!(result.summary.minimum, -3);
        assert_eq!(result.summary.maximum, 3);
    }

    #[test]
    fn a_broken_view_is_reported_without_panicking() {
        let broken = FunctionView::new(4, |_index| None);
        let mut workspace = Workspace::<MAX_LEN, BINS, LAGS, u16, i16>::new();
        assert_eq!(
            window_profile().evaluate(&broken, &mut workspace),
            Err(Error::ViewContractViolation)
        );
    }

    #[test]
    fn rounding_policy_takes_every_shift_of_its_width() {
        let widest = BitIndex::<i64>::new(63).expect("below the width");
        assert_eq!(NearestTiesAway::divide_power_of_two(1, widest), 0);
        assert_eq!(NearestTiesAway::divide_power_of_two(i64::MIN, widest), -1);
        assert!(BitIndex::<i64>::new(64).is_none());
    }

    #[test]
    fn type_selection_has_zero_disabled_state_and_distinct_layouts() {
        let disabled = OnlineBuilder::<i16>::new().build();
        assert_eq!(core::mem::size_of_val(&disabled), 0);
        assert_eq!(core::mem::size_of_val(&disabled.snapshot()), 0);

        let extrema = OnlineBuilder::<i16>::new()
            .extrema::<Checked, u32>()
            .build();
        let histogram = OnlineBuilder::<i16>::new()
            .linear_histogram::<BINS, Checked, u32>(bounds())
            .build();
        assert!(core::mem::size_of_val(&extrema) > 0);
        assert!(core::mem::size_of_val(&histogram) > core::mem::size_of_val(&extrema));
    }

    #[test]
    fn normative_parameters_are_present_in_descriptors() {
        let histogram = LinearHistogram::<BINS, Checked, u32, i16>::new(bounds());
        let histogram_descriptor = histogram.descriptor();
        assert_eq!(histogram_descriptor.lower, -16);
        assert_eq!(histogram_descriptor.upper, 15);
        assert_eq!(histogram_descriptor.bins, BINS);

        let profile = window_profile();
        let descriptor = profile.descriptor();
        assert_eq!(descriptor.maximum_samples, MAX_LEN);
        assert_eq!(descriptor.bins, BINS);
        assert_eq!(descriptor.lags, LAGS);
        assert_eq!(descriptor.histogram_lower, -16);
        assert_eq!(descriptor.histogram_upper, 15);
        assert_eq!(ONLINE_EXTREMA.minimum_samples, 1);
        assert_eq!(ONLINE_SUCCESSIVE_DIFFERENCE.minimum_samples, 2);

        let ewma = EwMean::<3, 16, NearestTiesAway, Checked, u32, i16>::new();
        assert_eq!(
            ewma.descriptor().history,
            History::ExponentiallyWeighted { alpha_shift: 3 }
        );
    }

    #[test]
    fn maximum_initial_window_has_proven_headroom() {
        let mut values = [0_i16; MAX_LEN];
        for (index, value) in values.iter_mut().enumerate() {
            *value = if index % 2 == 0 { i16::MIN } else { i16::MAX };
        }

        let mut online = OnlineBuilder::<i16>::new()
            .extrema::<Checked, u32>()
            .moments::<Checked, u32>()
            .successive_difference::<Checked, u32>()
            .linear_histogram::<BINS, Checked, u32>(bounds())
            .build();
        for sample in values {
            online.update(sample).expect("declared headroom is valid");
        }

        let mut workspace = Workspace::<MAX_LEN, BINS, LAGS, u16, i16>::new();
        let window = window_profile()
            .evaluate(&values, &mut workspace)
            .expect("maximum window is representable");
        let snapshot = online.snapshot();
        assert_eq!(snapshot.moments.expect("defined").sum, window.summary.sum);
        assert_eq!(
            snapshot.difference.expect("defined").absolute_sum,
            window.summary.absolute_difference_sum
        );
        assert_eq!(
            snapshot.histogram.counts[..],
            widened(window.histogram.counts)[..]
        );

        let oversized = [0_i16; MAX_LEN + 1];
        assert_eq!(
            window_profile().evaluate(&oversized, &mut workspace),
            Err(Error::CapacityExceeded)
        );
    }

    #[test]
    fn reset_returns_every_selected_online_feature_to_initial_state() {
        let mut online = OnlineBuilder::<i16>::new()
            .extrema::<Checked, u32>()
            .ew_mean::<2, Checked, u32>()
            .moments::<Checked, u32>()
            .successive_difference::<Checked, u32>()
            .linear_histogram::<BINS, Checked, u32>(bounds())
            .build();
        for sample in RAMP {
            online.update(*sample).expect("representable");
        }
        online.reset();
        let snapshot = online.snapshot();
        assert_eq!(snapshot.extrema, None);
        assert_eq!(snapshot.ew_mean, None);
        assert_eq!(snapshot.moments, None);
        assert_eq!(snapshot.difference, None);
        assert_eq!(snapshot.histogram.samples, 0);
        assert_eq!(snapshot.histogram.counts, &[0; BINS]);
        assert_eq!(snapshot.histogram.below, 0);
        assert_eq!(snapshot.histogram.above, 0);
    }
}

mod personalities {
    use super::common::lcg::lcg32;
    use super::common::oracle::q30;

    use core::cell::Cell;

    use krabilorean::BitIndex;
    use krabilorean::Error;
    use krabilorean::personality::{
        ArithmeticPersonality, BlockPrecisionPolicy, BlockScalePlan, BlockScaled32, BoundedExact64,
        LimbExact32, SignedDoubleWord32, WideExact,
    };
    use krabilorean::view::FunctionView;

    /// A positive test lag as the personality API takes it.
    fn positive_lag(lag: usize) -> core::num::NonZeroU32 {
        core::num::NonZeroU32::new(u32::try_from(lag).unwrap()).unwrap()
    }

    fn exact_centered(samples: &[i16]) -> (i128, Vec<i128>) {
        let count = samples.len() as i128;
        let sum: i128 = samples.iter().map(|sample| i128::from(*sample)).sum();
        let centered = samples
            .iter()
            .map(|sample| count * i128::from(*sample) - sum)
            .collect();
        (sum, centered)
    }

    fn limbs_u64(low: u32, high: u32) -> u64 {
        u64::from(low) | (u64::from(high) << 32)
    }

    fn signed_limbs_i64(value: SignedDoubleWord32) -> i64 {
        ((i64::from(value.high)) << 32) | i64::from(value.low)
    }

    #[test]
    fn personality_metadata_and_exact_substrates_are_distinct() {
        let wide = core::hint::black_box(WideExact::descriptor());
        let scaled = core::hint::black_box(BlockScaled32::<11>::descriptor());
        assert!(wide.exact);
        assert_eq!(wide.widest_primitive_bits, 128);
        assert_eq!(BoundedExact64::<256>::MAXIMUM_SAMPLES, Some(256));
        assert_eq!(LimbExact32::WIDEST_PRIMITIVE_BITS, 32);
        assert!(!scaled.exact);
        assert_eq!(scaled.significand_bits, Some(11));
        assert_eq!(
            WideExact::multiply_u32(u32::MAX, u32::MAX),
            u64::from(u32::MAX) * u64::from(u32::MAX)
        );
        let limbs = LimbExact32::multiply_u32(u32::MAX, u32::MAX);
        assert_eq!(
            u64::from(limbs.low) | (u64::from(limbs.high) << 32),
            u64::from(u32::MAX) * u64::from(u32::MAX)
        );

        let mut accumulator = LimbExact32::product_accumulator(3_u32);
        accumulator.try_add_product(u32::MAX, 1).unwrap();
        accumulator.try_add_product(65_535, 65_535).unwrap();
        let sum = accumulator.sum();
        assert_eq!(
            u64::from(sum.low) | (u64::from(sum.high) << 32),
            u64::from(u32::MAX) + 65_535_u64 * 65_535
        );
        accumulator.try_add_product(1, 1).unwrap();
        let before = accumulator;
        assert_eq!(
            accumulator.try_add_product(1, 1),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(accumulator, before);
    }

    #[test]
    fn bounded_exact_variance_matches_the_wide_equation() {
        let samples = [i16::MIN, -20_000, -1, 0, 7, 9_999, i16::MAX];
        let result = BoundedExact64::<256>::variance(&samples, 32_768).unwrap();
        let count = samples.len() as i128;
        let sum: i128 = samples.iter().map(|sample| i128::from(*sample)).sum();
        let energy: i128 = samples
            .iter()
            .map(|sample| count * i128::from(*sample) - sum)
            .map(|centered| centered * centered)
            .sum();
        assert_eq!(i128::from(result.centered_energy), energy);
        assert_eq!(result.population_variance.denominator.get(), 7_u64.pow(3));
    }

    #[test]
    fn callers_can_plan_lossless_bounded_and_exact_strategies_before_evaluation() {
        let lossless =
            BlockScalePlan::<16>::new_with_precision(1_000, 64, BlockPrecisionPolicy::lossless())
                .unwrap();
        assert!(lossless.is_lossless());

        assert_eq!(
            BlockScalePlan::<8>::new_with_precision(
                32_768,
                64,
                BlockPrecisionPolicy::at_most_shift(BitIndex::<i32>::new(4).unwrap()),
            ),
            Err(Error::PrecisionBudgetExceeded)
        );
        let bounded = BlockScalePlan::<8>::new_with_precision(
            32_768,
            64,
            BlockPrecisionPolicy::at_most_shift(BitIndex::<i32>::new(10).unwrap()),
        )
        .unwrap();
        assert!(bounded.binary_shift().get() <= 10);

        let exact = BoundedExact64::<64>::variance_plan::<i16>(2_000).unwrap();
        assert_eq!(exact.maximum_samples(), 64);
        assert_eq!(exact.maximum_sample_magnitude(), 2_000);
        let samples = [-2_000, -17, 0, 41, 2_000];
        assert_eq!(
            BoundedExact64::<64>::variance_with_plan(&samples, exact).unwrap(),
            BoundedExact64::<64>::variance(&samples, 2_000).unwrap()
        );
        assert_eq!(
            BoundedExact64::<2_048>::variance_plan::<i16>(32_768),
            Err(Error::PrecisionBudgetExceeded)
        );
    }

    #[test]
    fn invalid_or_false_proofs_are_typed_errors() {
        assert_eq!(
            BlockScaled32::<1>::moments::<u32, i16>(100, 10),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BlockScaled32::<17>::moments::<u32, i16>(100, 10),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BoundedExact64::<0>::validate_sum_envelope::<i16>(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BoundedExact64::<256>::variance(&[0_i16; 0][..], 32_768),
            Err(Error::EmptyInput)
        );
        assert_eq!(
            BlockScaled32::<12>::variance(&[101_i16][..], 100),
            Err(Error::CapacityExceeded)
        );
    }

    #[test]
    fn native_centered_limb_path_matches_wide_energy_and_every_lag() {
        let samples: Vec<i16> = (0..128)
            .map(|index| 30_000 + ((index * 17 + index * index) % 13) as i16 - 6)
            .collect();
        let window = LimbExact32::centered_window(samples.as_slice(), 32_768).unwrap();
        let artifact = window.artifact();
        let (_, centered) = exact_centered(&samples);
        let exact_energy: i128 = centered.iter().map(|value| value * value).sum();
        assert_eq!(
            u128::from(limbs_u64(artifact.energy().low, artifact.energy().high)),
            exact_energy as u128
        );
        assert!(artifact.maximum_centered_magnitude() <= i16::MAX as u32);

        let variance = LimbExact32::variance(samples.as_slice(), 32_768).unwrap();
        assert_eq!(variance.centered_energy, artifact.energy());
        assert_eq!(
            variance.population_variance_denominator.get(),
            128_u32.pow(3)
        );

        for lag in 1..samples.len() {
            let result = window.correlation(positive_lag(lag)).unwrap();
            let exact: i128 = centered[..centered.len() - lag]
                .iter()
                .zip(&centered[lag..])
                .map(|(left, right)| left * right)
                .sum();
            assert_eq!(i128::from(signed_limbs_i64(result.centered_product)), exact);
            let expected_q30 = q30(exact, exact_energy);
            assert_eq!(result.correlation_q30, Some(expected_q30));
        }
    }

    #[test]
    fn native_centered_limb_path_is_exact_across_generated_offsets_and_signs() {
        let mut state = 0x8d31_6af5_u32;
        for len in 2..=64 {
            let base: Vec<i16> = (0..len)
                .map(|_| {
                    state = lcg32(state);
                    ((state >> 24) as i16) - 128
                })
                .collect();
            let offset: Vec<i16> = base.iter().map(|value| value + 20_000).collect();
            let negated: Vec<i16> = base.iter().map(|value| -value).collect();

            let base_window = LimbExact32::centered_window(base.as_slice(), 32_768).unwrap();
            let offset_window = LimbExact32::centered_window(offset.as_slice(), 32_768).unwrap();
            let negated_window = LimbExact32::centered_window(negated.as_slice(), 32_768).unwrap();
            let base_artifact = base_window.artifact();
            let offset_artifact = offset_window.artifact();
            let negated_artifact = negated_window.artifact();
            assert_eq!(base_artifact.energy(), offset_artifact.energy());
            assert_eq!(base_artifact.energy(), negated_artifact.energy());

            let (_, centered) = exact_centered(&base);
            let exact_energy: i128 = centered.iter().map(|value| value * value).sum();
            assert_eq!(
                u128::from(limbs_u64(
                    base_artifact.energy().low,
                    base_artifact.energy().high,
                )),
                exact_energy as u128
            );

            for lag in 1..len {
                let base_result = base_window.correlation(positive_lag(lag)).unwrap();
                let offset_result = offset_window.correlation(positive_lag(lag)).unwrap();
                let negated_result = negated_window.correlation(positive_lag(lag)).unwrap();
                assert_eq!(base_result, offset_result);
                assert_eq!(base_result, negated_result);

                let exact_product: i128 = centered[..len - lag]
                    .iter()
                    .zip(&centered[lag..])
                    .map(|(left, right)| left * right)
                    .sum();
                assert_eq!(
                    i128::from(signed_limbs_i64(base_result.centered_product)),
                    exact_product
                );
            }
        }
    }

    #[test]
    fn native_centered_limb_rejection_is_typed_and_does_not_claim_general_admission() {
        let wide = [i16::MIN, i16::MAX, i16::MIN, i16::MAX];
        assert_eq!(
            LimbExact32::centered_artifact(&wide, 32_768),
            Err(Error::PrecisionBudgetExceeded)
        );
    }

    #[test]
    fn caller_span_proof_predicts_limb_admission_without_a_runtime_attempt() {
        let plan = LimbExact32::centered_range_plan::<i16>(128, 258).unwrap();
        assert_eq!(plan.maximum_samples(), 128);
        assert_eq!(plan.maximum_sample_span(), 258);
        assert_eq!(plan.maximum_centered_magnitude(), 32_766);
        assert_eq!(
            LimbExact32::centered_range_plan::<i16>(128, 259),
            Err(Error::PrecisionBudgetExceeded)
        );
        assert!(LimbExact32::centered_range_plan::<i16>(1, u16::MAX as u32).is_ok());
    }

    #[test]
    fn constant_limb_artifact_finishes_after_the_admission_pass() {
        let reads = Cell::new(0_usize);
        let view = FunctionView::new(128, |_index| {
            reads.set(reads.get() + 1);
            Some(12_345)
        });
        let window = LimbExact32::centered_window(&view, 32_768).unwrap();
        let artifact = window.artifact();
        assert_eq!(reads.get(), 128);
        assert_eq!(artifact.maximum_centered_magnitude(), 0);
        assert!(artifact.energy().is_zero());

        reads.set(0);
        let correlation = window.correlation(positive_lag(1)).unwrap();
        assert_eq!(reads.get(), 0);
        assert_eq!(correlation.centered_product, SignedDoubleWord32::ZERO);
        assert_eq!(correlation.correlation_q30, None);
    }
}

/// `BasicProfile` histogram bounds given at runtime, precomputed, or carried by the type.
mod bounds_representations {
    use super::common::lcg::lcg32;

    use krabilorean::histogram::{ConstBounds, HistogramBounds, PrecomputedBounds};
    use krabilorean::windowed::{BasicProfile, Workspace};

    const LEN: usize = 64;

    const BINS: usize = 16;

    const RUNTIME: HistogramBounds<i16> = match HistogramBounds::from_i16(-500, 499) {
        Ok(bounds) => bounds,
        Err(_) => panic!("ordered bounds"),
    };

    const PRECOMPUTED: BasicProfile<LEN, BINS, 4, u8, i16, PrecomputedBounds<BINS, i16>> =
        match PrecomputedBounds::from_i16(RUNTIME) {
            Ok(bounds) => BasicProfile::new(bounds),
            Err(_) => panic!("more values than bins"),
        };

    const CONSTANT: BasicProfile<LEN, BINS, 4, u8, i16, ConstBounds<-500, 499>> =
        BasicProfile::new(ConstBounds);

    /// Windows spanning both edges of the bounds, the exact bin edges and out-of-range values.
    fn windows() -> Vec<Vec<i16>> {
        let mut state = 0x1357_9bdf_u32;
        let random = (0..LEN)
            .map(|_| {
                state = lcg32(state);
                i16::try_from((state >> 20) % 1_400).expect("fits") - 700
            })
            .collect();
        let edges = (0..LEN)
            .map(|index| [-501, -500, -438, -437, 499, 500, 0, -1][index % 8])
            .collect();
        vec![
            random,
            edges,
            vec![i16::MIN, i16::MAX],
            vec![-500; LEN],
            (0..LEN as i16).map(|index| index * 16 - 512).collect(),
        ]
    }

    #[test]
    fn const_precomputed_and_runtime_bounds_give_identical_windows() {
        let runtime = BasicProfile::<LEN, BINS, 4, u8, i16>::new(RUNTIME);
        let precomputed = BasicProfile::<LEN, BINS, 4, u8, i16, _>::new(
            PrecomputedBounds::<BINS, i16>::new(RUNTIME).expect("more values than bins"),
        );
        let constant = BasicProfile::<LEN, BINS, 4, u8, i16, _>::new(ConstBounds::<-500, 499>);
        assert_eq!(PRECOMPUTED.descriptor(), runtime.descriptor());
        assert_eq!(CONSTANT.descriptor(), runtime.descriptor());
        assert_eq!(precomputed.histogram_bounds(), RUNTIME);
        assert_eq!(constant.histogram_bounds(), RUNTIME);
        for window in windows() {
            let mut expected_workspace = Workspace::new();
            let expected = runtime
                .evaluate(&window[..], &mut expected_workspace)
                .expect("window");
            // Every in-range sample must land in one of the 16 bins.
            let in_range = window
                .iter()
                .filter(|&&x| (-500..=499).contains(&x))
                .count();
            let counted: usize = expected
                .histogram
                .counts
                .iter()
                .map(|&c| usize::from(c))
                .sum();
            assert_eq!(counted, in_range);
            for profile_result in [
                PRECOMPUTED.evaluate(&window[..], &mut Workspace::new()),
                CONSTANT.evaluate(&window[..], &mut Workspace::new()),
                precomputed.evaluate(&window[..], &mut Workspace::new()),
                constant.evaluate(&window[..], &mut Workspace::new()),
            ] {
                assert_eq!(profile_result.expect("window"), expected);
            }
        }
    }
}

/// The fluctuation crossover fitted to the scale points a fractal evaluation leaves in its
/// workspace, against a floating-point two-segment least-squares fit of the same points.
mod fluctuation_crossover {
    use super::common::lcg::lcg32;

    use krabilorean::windowed::dynamics::{
        FluctuationCrossoverEvaluation, FluctuationCrossoverProfile,
    };
    use krabilorean::windowed::fractal::{FractalBuilder, FractalWorkspace};

    const SCALES: [usize; 6] = [4, 6, 8, 12, 16, 32];

    /// Least-squares slope and squared residual of `points`.
    fn fit(points: &[(f64, f64)]) -> (f64, f64) {
        let n = points.len() as f64;
        let (sx, sy) = points
            .iter()
            .fold((0.0, 0.0), |(sx, sy), (x, y)| (sx + x, sy + y));
        let (mx, my) = (sx / n, sy / n);
        let sxy: f64 = points.iter().map(|(x, y)| (x - mx) * (y - my)).sum();
        let sxx: f64 = points.iter().map(|(x, _)| (x - mx) * (x - mx)).sum();
        let slope = sxy / sxx;
        let residual = points
            .iter()
            .map(|(x, y)| (y - my - slope * (x - mx)).powi(2))
            .sum();
        (slope, residual)
    }

    /// The best split index with both slopes and the fractional residual reduction, plus the
    /// second-best residual so the caller can see the choice is not a near tie.
    fn oracle(points: &[(f64, f64)]) -> (usize, f64, f64, f64, f64) {
        let (_, global) = fit(points);
        let mut splits: Vec<(usize, f64, f64, f64)> = (2..=points.len() - 2)
            .map(|split| {
                let (low, low_residual) = fit(&points[..split]);
                let (high, high_residual) = fit(&points[split..]);
                (split, low, high, low_residual + high_residual)
            })
            .collect();
        splits.sort_by(|a, b| a.3.total_cmp(&b.3));
        let (split, low, high, residual) = splits[0];
        (
            split,
            low,
            high,
            1.0 - residual / global,
            splits[1].3 - residual,
        )
    }

    fn signal(seed: u32) -> Vec<i16> {
        // A short-memory walk: increments of an AR(1) process with a slow drift on top.
        let mut state = seed;
        let mut level = 0_i32;
        let mut previous = 0_i32;
        (0..128)
            .map(|index| {
                state = lcg32(state);
                let noise = i32::try_from(state >> 24).expect("fits") - 128;
                previous = (previous * 3) / 4 + noise;
                level += previous / 8;
                i16::try_from(level + index * 3).expect("fits")
            })
            .collect()
    }

    #[test]
    fn crossover_of_fractal_scale_points_matches_a_float_two_segment_fit() {
        let profile = FractalBuilder::<128, 6, i16>::new(SCALES)
            .expect("schedule")
            .detrended_fluctuation()
            .rescaled_range()
            .build()
            .expect("profile");
        let crossover = FluctuationCrossoverProfile::<6>::new();
        let mut checked = 0;
        for seed in [1_u32, 7, 42, 1_234, 99_991] {
            let samples = signal(seed);
            let mut workspace = FractalWorkspace::new();
            profile
                .evaluate(&samples[..], &mut workspace)
                .expect("window");
            let dfa = workspace.dfa.points();
            let rescaled = workspace.rescaled_range.points();
            let dfa_points: Vec<(f64, f64)> = dfa
                .iter()
                .filter(|point| point.usable)
                .map(|point| {
                    let ratio = point.squared_fluctuation_numerator as f64
                        / point.squared_fluctuation_denominator as f64;
                    ((point.scale as f64).log2(), 0.5 * ratio.log2())
                })
                .collect();
            let rescaled_points: Vec<(f64, f64)> = rescaled
                .iter()
                .filter(|point| point.usable)
                .map(|point| {
                    let ratio = point.mean_rescaled_range_q16 as f64 / 65_536.0;
                    ((point.scale as f64).log2(), ratio.log2())
                })
                .collect();
            for (evaluation, points) in [
                (crossover.evaluate_dfa(dfa), dfa_points),
                (crossover.evaluate_rescaled_range(rescaled), rescaled_points),
            ] {
                let evaluation = evaluation.expect("well-formed points");
                assert_eq!(points.len(), 6, "every scale is usable, seed {seed}");
                let (split, low, high, reduction, margin) = oracle(&points);
                let FluctuationCrossoverEvaluation::Defined(fitted) = evaluation else {
                    panic!("a two-segment fit improves on one line, seed {seed}: {evaluation:?}");
                };
                // A near tie between splits is decided by Q16 rounding, not by the definition.
                if margin < 1e-3 {
                    continue;
                }
                assert_eq!(fitted.low_scale_end, SCALES[split - 1], "seed {seed}");
                assert_eq!(fitted.high_scale_start, SCALES[split], "seed {seed}");
                assert_eq!(fitted.usable_points, 6);
                assert!(
                    (fitted.low_slope.to_num::<f64>() - low).abs() < 1e-3,
                    "seed {seed}"
                );
                assert!(
                    (fitted.high_slope.to_num::<f64>() - high).abs() < 1e-3,
                    "seed {seed}"
                );
                assert!(
                    (fitted.residual_reduction.to_num::<f64>() - reduction).abs() < 1e-2,
                    "seed {seed}"
                );
                checked += 1;
            }
        }
        assert!(
            checked >= 6,
            "too many near ties to be informative: {checked}"
        );
    }
}

/// A `BrokenView` that fails at any index is refused with `ViewContractViolation`. `evaluate`
/// leaves the workspace unspecified after that error, so the test checks that it stays usable.
mod diagnostic_broken_view {
    use super::common::view::BrokenView;

    use krabilorean::Error;
    use krabilorean::windowed::diagnostic::{
        DiagnosticConfig, DiagnosticProfile, DiagnosticWorkspace,
    };

    type Profile = DiagnosticProfile<32, 8, u8, i16>;

    fn profile() -> Profile {
        Profile::new(DiagnosticConfig::new(40, 2, -300, 300).expect("config")).expect("profile")
    }

    fn good() -> Vec<i16> {
        (0..32).map(|i| ((i * 97) % 61 - 30) * 13).collect()
    }

    fn other() -> Vec<i16> {
        (0..24).map(|i| (i % 5) * 150 - 310).collect()
    }

    /// After every refused view the workspace still evaluates the good window exactly as a fresh
    /// workspace does.
    #[test]
    fn a_broken_view_is_refused_and_the_workspace_stays_usable() {
        let profile = profile();
        let mut reference = DiagnosticWorkspace::new();
        let expected = profile
            .evaluate(&good()[..], &mut reference)
            .expect("window")
            .values();
        let other = other();
        let mut used = DiagnosticWorkspace::new();
        for broken in 0..other.len() {
            assert_eq!(
                profile
                    .evaluate(&BrokenView::at(&other, broken), &mut used)
                    .map(|result| result.values()),
                Err(Error::ViewContractViolation),
                "index {broken}"
            );
            assert_eq!(
                profile
                    .evaluate(&good()[..], &mut used)
                    .expect("window")
                    .values(),
                expected,
                "index {broken}"
            );
        }
        assert_eq!(used, reference);
    }
}
