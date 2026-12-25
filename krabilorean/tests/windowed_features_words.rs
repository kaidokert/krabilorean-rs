//! Windowed feature profiles across sample words: diagnostic, dynamics, fractal, and spectral.

mod common;

mod diagnostic {
    use super::common::lcg::lcg32;

    use krabilorean::Error;
    use krabilorean::metadata::{DIAGNOSTIC_FIELDS, Descriptor};
    use krabilorean::policy::CounterWord;
    use krabilorean::sample::SampleWord;
    use krabilorean::windowed::diagnostic::{
        DiagnosticConfig, DiagnosticProfile, DiagnosticWord, DiagnosticWorkspace, OutlierTiming,
        diagnostic_cube_sum_bits, diagnostic_fields, diagnostic_residual_square_sum_bits,
        diagnostic_word_admits,
    };

    const MAX_LEN: usize = 256;
    const LAG: usize = 3;

    /// The complete-domain symbol of `x`: `floor((x - MIN) * SYMBOLS / 2^BITS)`.
    fn symbol<const SYMBOLS: usize, S: SampleWord>(x: S) -> usize {
        let offset = i128::from(x.to_i64()) - i128::from(S::MIN.to_i64());
        usize::try_from((offset * SYMBOLS as i128) >> S::BITS).unwrap()
    }

    fn entropy(counts: impl Iterator<Item = u64>, total: usize) -> f64 {
        counts
            .filter(|&count| count != 0)
            .map(|count| {
                let probability = count as f64 / total as f64;
                -probability * probability.log2()
            })
            .sum()
    }

    fn mutual_information(joint: &[Vec<u64>], pairs: usize) -> f64 {
        let rows: Vec<u64> = joint.iter().map(|row| row.iter().sum()).collect();
        let columns: Vec<u64> = (0..joint.len())
            .map(|to| joint.iter().map(|row| row[to]).sum())
            .collect();
        let pairs = pairs as f64;
        let mut result = 0.0;
        for (from, row) in joint.iter().enumerate() {
            for (to, &count) in row.iter().enumerate() {
                if count != 0 {
                    let probability = count as f64 / pairs;
                    let independent = rows[from] as f64 * columns[to] as f64 / (pairs * pairs);
                    result += probability * (probability / independent).log2();
                }
            }
        }
        result
    }

    fn bits(value: u128) -> u32 {
        u128::BITS - value.leading_zeros()
    }

    fn assert_timing(actual: OutlierTiming, expected: &[usize]) {
        assert_eq!(usize::from(actual.events), expected.len());
        let index_sum: u64 = expected.iter().map(|&index| index as u64).sum();
        assert_eq!(actual.index_sum, index_sum);
        match expected {
            [] => assert_eq!(actual.span, None),
            [first, .., last] | [first @ last] => {
                let span = actual.span.unwrap();
                assert_eq!(
                    (usize::from(span.first_index), usize::from(span.last_index)),
                    (*first, *last)
                );
                assert_eq!(
                    (span.mean_index.numerator, span.mean_index.denominator.get()),
                    (index_sum, expected.len() as u64)
                );
            }
        }
        if expected.len() < 2 {
            assert_eq!(actual.intervals, None);
        } else {
            let intervals = actual.intervals.unwrap();
            let longest = expected
                .windows(2)
                .map(|pair| pair[1] - pair[0])
                .max()
                .unwrap();
            assert_eq!(usize::from(intervals.longest.get()), longest);
            assert_eq!(
                (intervals.mean.numerator, intervals.mean.denominator.get()),
                (
                    (expected[expected.len() - 1] - expected[0]) as u64,
                    expected.len() as u64 - 1
                )
            );
        }
    }

    /// Checks one evaluation against the oracle. Returns whether the window defined the rate, the
    /// forecast means and the mutual information, so the callers can show the checks aren't vacuous.
    fn check_window<const SYMBOLS: usize, C: CounterWord, S: DiagnosticWord>(
        profile: &DiagnosticProfile<MAX_LEN, SYMBOLS, C, S>,
        samples: &[S],
    ) -> bool {
        let config = profile.config();
        let mut workspace = DiagnosticWorkspace::new();
        let actual = profile.evaluate(samples, &mut workspace).unwrap();
        let x: Vec<i128> = samples.iter().map(|v| i128::from(v.to_i64())).collect();
        let n = x.len();
        let count = |c: C| c.to_u64();

        let differences: Vec<i128> = x.windows(2).map(|pair| pair[1] - pair[0]).collect();
        let artifact: Vec<i128> = actual
            .artifacts
            .differences
            .iter()
            .map(|&d| i128::from(d.into()))
            .collect();
        assert_eq!(artifact, differences);
        let symbols: Vec<u8> = samples
            .iter()
            .map(|&v| u8::try_from(symbol::<SYMBOLS, S>(v)).unwrap())
            .collect();
        assert_eq!(actual.artifacts.symbols, symbols);
        let mut transitions = vec![vec![0_u64; SYMBOLS]; SYMBOLS];
        for pair in symbols.windows(2) {
            transitions[usize::from(pair[0])][usize::from(pair[1])] += 1;
        }
        let mut delayed = vec![vec![0_u64; SYMBOLS]; SYMBOLS];
        for index in 0..n.saturating_sub(LAG) {
            delayed[usize::from(symbols[index])][usize::from(symbols[index + LAG])] += 1;
        }
        let widen = |matrix: &[[C; SYMBOLS]; SYMBOLS]| -> Vec<Vec<u64>> {
            matrix
                .iter()
                .map(|row| row.iter().map(|c| c.to_u64()).collect())
                .collect()
        };
        assert_eq!(widen(actual.artifacts.transitions), transitions);
        assert_eq!(widen(actual.artifacts.delayed_pairs), delayed);
        assert_eq!(usize::from(actual.samples.get()), n);

        // pNN.
        let threshold = u128::from(config.pnn_threshold());
        let exceeding = differences
            .iter()
            .filter(|d| d.unsigned_abs() > threshold)
            .count() as u64;
        let rate = actual.pnn_change_rate;
        assert_eq!(rate.threshold, config.pnn_threshold());
        assert_eq!(
            (count(rate.exceeding), count(rate.differences)),
            (exceeding, differences.len() as u64)
        );
        match rate.rate {
            None => assert!(differences.is_empty()),
            Some(rate) => {
                assert_eq!(
                    (rate.exact.numerator, rate.exact.denominator.get()),
                    (exceeding, differences.len() as u64)
                );
                let fixed = (u128::from(exceeding) << 16) / differences.len() as u128;
                assert_eq!(u128::from(rate.fixed.to_bits()), fixed);
            }
        }

        // Forecast error: `x[i] - (2 * x[i - 1] - x[i - 2])`.
        let residuals: Vec<u128> = x
            .windows(3)
            .map(|w| (w[2] - 2 * w[1] + w[0]).unsigned_abs())
            .collect();
        let absolute: u128 = residuals.iter().sum();
        let squared: u128 = residuals.iter().map(|r| r * r).sum();
        assert!(bits(squared) <= diagnostic_residual_square_sum_bits(S::BITS));
        let forecast = actual.local_forecast_error;
        assert_eq!(count(forecast.forecasts), residuals.len() as u64);
        assert_eq!(u128::from(forecast.absolute_error_sum), absolute);
        assert_eq!(u128::from(forecast.squared_error_sum), squared);
        match forecast.means {
            None => assert!(residuals.is_empty()),
            Some(means) => {
                let forecasts = residuals.len() as u64;
                assert_eq!(means.absolute.denominator.get(), forecasts);
                assert_eq!(means.squared.denominator.get(), forecasts);
                assert_eq!(
                    u128::from(means.absolute_fixed.to_bits()),
                    (absolute << 32) / u128::from(forecasts)
                );
            }
        }

        // Stretches and time reversal.
        let total: i128 = x.iter().sum();
        let longest = |flags: &mut dyn Iterator<Item = bool>| {
            let (mut run, mut best) = (0_u64, 0_u64);
            for flag in flags {
                run = if flag { run + 1 } else { 0 };
                best = best.max(run);
            }
            best
        };
        let stretches = actual.long_stretches;
        assert_eq!(
            count(stretches.above_mean_samples),
            longest(&mut x.iter().map(|v| v * n as i128 > total))
        );
        assert_eq!(
            count(stretches.decreasing_transitions),
            longest(&mut differences.iter().map(|d| *d < 0))
        );
        let cubes: i128 = differences.iter().map(|d| d * d * d).sum();
        assert!(bits(cubes.unsigned_abs()) < diagnostic_cube_sum_bits(S::BITS));
        let reversal = actual.time_reversal_asymmetry;
        assert_eq!(i128::from(reversal.sum_cubed_differences), cubes);
        assert_eq!(count(reversal.differences), differences.len() as u64);
        assert_eq!(
            reversal
                .mean_cubed_difference
                .map(|mean| (i128::from(mean.numerator), mean.denominator.get())),
            (!differences.is_empty()).then_some((cubes, differences.len() as u32))
        );

        // Symbol-table features, which take no word.
        let structure = actual.transition_structure;
        let mut by_direction = [0_u64; 3];
        for (from, row) in transitions.iter().enumerate() {
            for (to, &cell) in row.iter().enumerate() {
                by_direction[usize::from(to > from) + 2 * usize::from(to < from)] += cell;
            }
        }
        assert_eq!(
            [
                count(structure.self_transitions),
                count(structure.upward_transitions),
                count(structure.downward_transitions)
            ],
            by_direction
        );
        let occupied = transitions.iter().flatten().filter(|&&c| c != 0).count() as u64;
        assert_eq!(count(structure.occupied_edges), occupied);
        if n >= 2 {
            let expected = entropy(transitions.iter().flatten().copied(), n - 1);
            let fixed = actual
                .motif_entropy
                .distribution
                .unwrap()
                .entropy_bits
                .to_num::<f64>();
            assert!(
                (fixed - expected).abs() < 4.0 / 65_536.0,
                "{fixed} {expected}"
            );
        } else {
            assert_eq!(actual.motif_entropy.distribution, None);
        }
        let mutual = actual.lagged_mutual_information.estimate;
        if n > LAG {
            let expected = mutual_information(&delayed, n - LAG);
            let fixed = mutual.unwrap().bits.to_num::<f64>();
            assert!(
                (fixed - expected).abs() < 6.0 / 65_536.0,
                "{fixed} {expected}"
            );
        } else {
            assert_eq!(mutual, None);
        }

        // Outliers, against the configured word thresholds.
        let low = i128::from(config.negative_outlier_threshold().to_i64());
        let high = i128::from(config.positive_outlier_threshold().to_i64());
        let negative: Vec<usize> = (0..n).filter(|&i| x[i] < low).collect();
        let positive: Vec<usize> = (0..n).filter(|&i| x[i] > high).collect();
        let timings = actual.outlier_timings;
        assert_eq!(
            (timings.negative_threshold, timings.positive_threshold),
            (
                config.negative_outlier_threshold(),
                config.positive_outlier_threshold()
            )
        );
        assert_timing(timings.negative, &negative);
        assert_timing(timings.positive, &positive);
        rate.rate.is_some() && forecast.means.is_some() && mutual.is_some()
    }

    /// How a generated window varies, so a test can select one without relying on corpus order.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum Pattern {
        Minimum,
        Maximum,
        Middle,
        Alternating,
        NearConstant,
        Impulse,
        RampUp,
        RampDown,
        RegimeChange,
        Random,
        RandomWalk,
    }

    struct Window<S> {
        pattern: Pattern,
        samples: Vec<S>,
    }

    /// The adversarial windows of one word, up to 256 samples.
    fn windows<S: SampleWord>() -> Vec<Window<S>> {
        let min = S::MIN.to_i64();
        let max = S::MAX.to_i64();
        let word = |value: i64| S::try_from_i64(value.clamp(min, max)).unwrap();
        let mid = min / 2 + max / 2;
        let span = max - min;
        let mut out: Vec<Window<S>> = Vec::new();
        let mut push = |pattern, samples| out.push(Window { pattern, samples });
        for len in [1_usize, 2, 3, 4, 5, 17, 64, 127, 255, 256] {
            push(Pattern::Minimum, vec![S::MIN; len]);
            push(Pattern::Maximum, vec![S::MAX; len]);
            push(Pattern::Middle, vec![word(mid); len]);
            push(
                Pattern::Alternating,
                (0..len)
                    .map(|i| if i % 2 == 0 { S::MIN } else { S::MAX })
                    .collect(),
            );
            push(
                Pattern::NearConstant,
                (0..len)
                    .map(|i| word(if i == len / 2 { mid + 1 } else { mid }))
                    .collect(),
            );
            push(
                Pattern::Impulse,
                (0..len)
                    .map(|i| if i == len / 3 { S::MAX } else { S::MIN })
                    .collect(),
            );
            let step = (span / len as i64).max(1);
            push(
                Pattern::RampUp,
                (0..len).map(|i| word(min + step * i as i64)).collect(),
            );
            push(
                Pattern::RampDown,
                (0..len).map(|i| word(max - step * i as i64)).collect(),
            );
            push(
                Pattern::RegimeChange,
                (0..len)
                    .map(|i| {
                        if i < len / 2 {
                            word(min + (i as i64 % 3))
                        } else {
                            word(max - (i as i64 % 5))
                        }
                    })
                    .collect(),
            );
            let mut state = 0x2545_f491_u32 ^ len as u32;
            let mut next = move || {
                state = lcg32(state);
                state
            };
            push(
                Pattern::Random,
                (0..len)
                    .map(|_| word(min + (i64::from(next()) % (span + 1))))
                    .collect(),
            );
            let mut walk = mid;
            let stride = (span / 16).max(2);
            push(
                Pattern::RandomWalk,
                (0..len)
                    .map(|_| {
                        walk = (walk + i64::from(next()) % stride - stride / 2).clamp(min, max);
                        word(walk)
                    })
                    .collect(),
            );
        }
        out
    }

    /// The generated window of `pattern` and `len` samples.
    fn window<S: SampleWord>(pattern: Pattern, len: usize) -> Vec<S> {
        windows::<S>()
            .into_iter()
            .find(|window| window.pattern == pattern && window.samples.len() == len)
            .unwrap_or_else(|| panic!("no {pattern:?} window of {len} samples"))
            .samples
    }

    /// Thresholds for one word: the extremes, ties with the middle, and a sixteenth of the span.
    fn configs<S: DiagnosticWord>() -> Vec<DiagnosticConfig<S>> {
        let min = S::MIN.to_i64();
        let max = S::MAX.to_i64();
        let word = |value: i64| S::try_from_i64(value).unwrap();
        let span = u32::try_from(max - min).unwrap();
        let mid = min / 2 + max / 2;
        vec![
            DiagnosticConfig::new(0, LAG as u8, S::MIN, S::MAX).unwrap(),
            DiagnosticConfig::new(span, LAG as u8, S::MAX, S::MAX).unwrap(),
            DiagnosticConfig::new(span / 16, LAG as u8, word(mid), word(mid)).unwrap(),
            DiagnosticConfig::new(span / 2, LAG as u8, word(min + 1), word(max - 1)).unwrap(),
        ]
    }

    fn check_word<S: DiagnosticWord>() {
        let mut defined = 0;
        for config in configs::<S>() {
            let narrow = DiagnosticProfile::<MAX_LEN, 8, u8, S>::new(config).unwrap();
            let wide = DiagnosticProfile::<MAX_LEN, 256, u16, S>::new(config).unwrap();
            let pairs = DiagnosticProfile::<MAX_LEN, 2, u32, S>::new(config).unwrap();
            for Window { samples, .. } in windows::<S>() {
                defined += usize::from(check_window(&narrow, &samples));
                check_window(&wide, &samples);
                check_window(&pairs, &samples);
            }
        }
        assert!(defined > 0);
    }

    macro_rules! word_tests {
        ($($name:ident: $word:ty),*) => {$(
            #[test]
            fn $name() {
                check_word::<$word>();
            }
        )*};
    }

    word_tests!(word_i8: i8, word_i16: i16, word_u8: u8, word_u16: u16);

    /// An unsigned window offset from a signed one has the same symbols, differences and
    /// symbol-table features; outliers move with the thresholds.
    #[test]
    fn offset_windows_keep_their_meaning() {
        let signed: Vec<i8> = window(Pattern::RampUp, 256);
        let unsigned: Vec<u8> = signed.iter().map(|&v| (i16::from(v) + 128) as u8).collect();
        let signed_profile = DiagnosticProfile::<MAX_LEN, 16, u8, i8>::new(
            DiagnosticConfig::new(9, 2, -60, 60).unwrap(),
        )
        .unwrap();
        let unsigned_profile = DiagnosticProfile::<MAX_LEN, 16, u8, u8>::new(
            DiagnosticConfig::new(9, 2, 68, 188).unwrap(),
        )
        .unwrap();
        let mut first = DiagnosticWorkspace::new();
        let mut second = DiagnosticWorkspace::new();
        let a = signed_profile.evaluate(&signed[..], &mut first).unwrap();
        let b = unsigned_profile
            .evaluate(&unsigned[..], &mut second)
            .unwrap();
        assert_eq!(a.artifacts.differences, b.artifacts.differences);
        assert_eq!(a.artifacts.symbols, b.artifacts.symbols);
        assert_eq!(a.artifacts.transitions, b.artifacts.transitions);
        assert_eq!(a.artifacts.delayed_pairs, b.artifacts.delayed_pairs);
        let (a, b) = (a.values(), b.values());
        assert_eq!(a.local_forecast_error, b.local_forecast_error);
        assert_eq!(a.pnn_change_rate, b.pnn_change_rate);
        assert_eq!(a.long_stretches, b.long_stretches);
        assert_eq!(a.time_reversal_asymmetry, b.time_reversal_asymmetry);
        assert_eq!(a.motif_entropy, b.motif_entropy);
        assert_eq!(a.lagged_mutual_information, b.lagged_mutual_information);
        assert_eq!(a.transition_structure, b.transition_structure);
        assert_eq!(a.outlier_timings.negative, b.outlier_timings.negative);
        assert_eq!(a.outlier_timings.positive, b.outlier_timings.positive);
        assert!(a.outlier_timings.negative.events > 0);
    }

    #[test]
    fn the_width_formulas_admit_words_up_to_18_bits() {
        assert_eq!(diagnostic_cube_sum_bits(18), 63);
        assert_eq!(diagnostic_cube_sum_bits(32), 105);
        assert_eq!(diagnostic_residual_square_sum_bits(32), 74);
        // The largest admitted width: 255 cubes of `2^18 - 1` reach `2^62` in magnitude.
        assert!(diagnostic_word_admits(18) && !diagnostic_word_admits(19));
    }

    /// A configuration outside the word fails with its typed error.
    fn check_config_rejections<S: DiagnosticWord>() {
        let span = u32::try_from(S::MAX.to_i64() - S::MIN.to_i64()).unwrap();
        assert!(DiagnosticConfig::new(span, 1, S::MIN, S::MAX).is_ok());
        assert_eq!(
            DiagnosticConfig::new(span + 1, 1, S::MIN, S::MAX).err(),
            Some(Error::InvalidConfiguration)
        );
        assert_eq!(
            DiagnosticConfig::new(0, 1, S::MAX, S::MIN).err(),
            Some(Error::InvalidConfiguration)
        );
        assert_eq!(
            DiagnosticConfig::new(0, 0, S::MIN, S::MAX).err(),
            Some(Error::InvalidConfiguration)
        );
        let config = DiagnosticConfig::new(0, 8, S::MIN, S::MAX).unwrap();
        assert_eq!(
            DiagnosticProfile::<8, 4, u8, S>::new(config).err(),
            Some(Error::InvalidConfiguration)
        );
        assert_eq!(
            DiagnosticProfile::<257, 4, u16, S>::new(config).err(),
            Some(Error::InvalidConfiguration)
        );
        assert_eq!(
            DiagnosticProfile::<16, 3, u8, S>::new(config).err(),
            Some(Error::InvalidConfiguration)
        );
    }

    #[test]
    fn every_word_refuses_configurations_outside_it() {
        check_config_rejections::<i8>();
        check_config_rejections::<i16>();
        check_config_rejections::<u8>();
        check_config_rejections::<u16>();
    }

    fn check_transactional<S: DiagnosticWord>() {
        let profile = DiagnosticProfile::<MAX_LEN, 8, u8, S>::new(
            DiagnosticConfig::new(1, 2, S::MIN, S::MAX).unwrap(),
        )
        .unwrap();
        let window = window::<S>(Pattern::Alternating, 255);
        let mut reference = DiagnosticWorkspace::new();
        let expected = profile.evaluate(&window[..], &mut reference).unwrap();
        let mut workspace = DiagnosticWorkspace::new();
        profile.evaluate(&window[..], &mut workspace).unwrap();
        let before = workspace.clone();
        assert_eq!(
            profile.evaluate(&[] as &[S], &mut workspace).err(),
            Some(Error::EmptyInput)
        );
        assert_eq!(
            profile
                .evaluate(&vec![S::MAX; MAX_LEN + 1][..], &mut workspace)
                .err(),
            Some(Error::CapacityExceeded)
        );
        assert_eq!(workspace, before);
        let after = profile.evaluate(&window[..], &mut workspace).unwrap();
        assert_eq!(after, expected);
    }

    #[test]
    fn rejected_lengths_leave_the_workspace_untouched_at_every_word() {
        check_transactional::<i8>();
        check_transactional::<i16>();
        check_transactional::<u8>();
        check_transactional::<u16>();
    }

    /// The `i16` ids are the published constants, the symbol-table ids are the same at every word,
    /// and the other ids carry the word.
    #[test]
    fn the_ids_carry_the_word_where_the_units_follow_it() {
        let ids = |fields: [Descriptor; 8]| fields.map(|field| field.id);
        assert_eq!(ids(diagnostic_fields::<i16>()), ids(DIAGNOSTIC_FIELDS));
        for (word, fields) in [
            ("i8", diagnostic_fields::<i8>()),
            ("u8", diagnostic_fields::<u8>()),
            ("u16", diagnostic_fields::<u16>()),
        ] {
            for (index, (field, reference)) in fields.iter().zip(DIAGNOSTIC_FIELDS).enumerate() {
                if matches!(index, 4..=6) {
                    assert_eq!(field.id, reference.id);
                } else {
                    assert_eq!(field.id, reference.id.replace("i16", word));
                    assert_ne!(field.id, reference.id);
                }
                assert_eq!(
                    (field.unit, field.representation, field.minimum_samples),
                    (
                        reference.unit,
                        reference.representation,
                        reference.minimum_samples
                    )
                );
            }
        }
        let profile =
            DiagnosticProfile::<8, 4, u8, u8>::new(DiagnosticConfig::new(0, 1, 0, 255).unwrap())
                .unwrap();
        assert_eq!(profile.descriptor().fields, diagnostic_fields::<u8>());
    }
}

mod dynamics {
    use super::common::view::BrokenView;

    use krabilorean::BitIndex;
    use krabilorean::Error;
    use krabilorean::personality::{BlockPrecisionPolicy, NearestTiesAway, PersonalityWord};
    use krabilorean::sample::{SampleWord, WindowWord};
    use krabilorean::windowed::dynamics::{
        BlockGaussianMiProfile, BlockGaussianMiWorkspace, BoundedRetainedCaptureProfile,
        DelayEmbeddingEvaluation, DelayEmbeddingProfile, DelayEmbeddingWorkspace,
        DynamicsUndefined, GaussianMiPoint, GaussianMiProfile, GaussianMiWorkspace,
        LimbRetainedCaptureProfile, ObservedBlockRetainedCaptureProfile, embedding_distance_bits,
    };

    /// The largest sample magnitude of a window.
    fn magnitude<S: SampleWord>(samples: &[S]) -> u32 {
        samples
            .iter()
            .map(|x| u32::try_from(x.to_i64().unsigned_abs()).unwrap())
            .max()
            .unwrap_or(0)
    }

    fn mi_bits(points: &[GaussianMiPoint]) -> Vec<Result<u32, DynamicsUndefined>> {
        points
            .iter()
            .map(|point| point.value.map(|value| value.to_bits()))
            .collect()
    }

    /// An `i8` window scaled to the wider words by a power of two has the same correlations, so
    /// every exact profile returns the same Gaussian-MI curve bit for bit.
    #[test]
    fn gaussian_mi_is_the_same_at_every_word_for_a_scaled_window() {
        fn exact_curve<S: PersonalityWord + WindowWord>(
            samples: &[S],
        ) -> Vec<Result<u32, DynamicsUndefined>> {
            let profile = GaussianMiProfile::<64, 16, S>::new();
            mi_bits(
                profile
                    .evaluate(samples, &mut GaussianMiWorkspace::new())
                    .unwrap()
                    .points,
            )
        }
        let base: Vec<i8> = (0..64_i32)
            .map(|i| i8::try_from((i * i * 5 + i * 13) % 101 - 50).unwrap())
            .collect();
        let wide16: Vec<i16> = base.iter().map(|&x| i16::from(x) << 8).collect();
        let wide32: Vec<i32> = base.iter().map(|&x| i32::from(x) << 24).collect();
        let at_i8 = exact_curve(&base);
        assert!(at_i8.iter().all(Result::is_ok));
        assert_eq!(exact_curve(&wide16), at_i8);
        assert_eq!(exact_curve(&wide32), at_i8);
        let mut workspace = BlockGaussianMiWorkspace::<16>::new();
        let bounded = BoundedRetainedCaptureProfile::<64, 16, 2, 12, i16>::new(50 << 8).unwrap();
        let result = bounded.evaluate(wide16.as_slice(), &mut workspace).unwrap();
        assert_eq!(mi_bits(result.gaussian_mi.curve.points), at_i8);
        // 64 samples of `50 * 2^24` don't sum in `i32`, and their centered energy leaves the
        // primitive-64 proof, so both 32-bit-word envelopes are refused at construction.
        assert_eq!(
            LimbRetainedCaptureProfile::<64, 16, 2, 12, i32>::new(50 << 24),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BoundedRetainedCaptureProfile::<64, 16, 2, 12, i32>::new(50 << 24),
            Err(Error::PrecisionBudgetExceeded)
        );
    }

    #[test]
    fn each_profile_rejects_the_envelopes_its_proof_excludes() {
        type Block<S> = BlockGaussianMiProfile<32, 8, 12, NearestTiesAway, S>;
        type Limb<S> = LimbRetainedCaptureProfile<32, 8, 2, 12, S>;
        type Bounded<S> = BoundedRetainedCaptureProfile<32, 8, 2, 12, S>;
        type Observed<S> =
            ObservedBlockRetainedCaptureProfile<32, 8, 2, 12, 12, NearestTiesAway, S>;
        let any = BlockPrecisionPolicy::unrestricted();

        // The 32-bit profiles admit the word's magnitude up to `i32::MAX`, and `MAX_LEN` of them
        // must sum in `i32`: `i32::MAX / 32` at a 32-bit word.
        let widest = i32::MAX as u32 / 32;
        assert_eq!(
            Block::<u32>::new(u32::MAX),
            Err(Error::InvalidConfiguration)
        );
        assert!(Limb::<i32>::new(widest).is_ok());
        assert_eq!(
            Limb::<i32>::new(widest + 1),
            Err(Error::InvalidConfiguration)
        );
        assert!(Observed::<u32>::new(widest, any).is_ok());
        assert_eq!(
            Observed::<u32>::new(widest + 1, any),
            Err(Error::InvalidConfiguration)
        );
        // The narrow words are capped by their own magnitude.
        assert!(Block::<i8>::new(128).is_ok());
        assert_eq!(Block::<i8>::new(129), Err(Error::InvalidConfiguration));
        assert!(Limb::<u8>::new(255).is_ok());
        assert_eq!(Limb::<u8>::new(256), Err(Error::InvalidConfiguration));
        assert!(Limb::<u16>::new(65_535).is_ok());
        assert_eq!(Limb::<i16>::new(32_769), Err(Error::InvalidConfiguration));

        assert!(Bounded::<u16>::new(65_535).is_ok());
        // Every 8- and 16-bit word is admitted over its full range at the validated capacity.
        assert!(BoundedRetainedCaptureProfile::<128, 8, 2, 12, u16>::new(65_535).is_ok());
        assert!(BoundedRetainedCaptureProfile::<128, 8, 2, 12, i16>::new(32_768).is_ok());
    }

    #[test]
    fn the_16_bit_distance_width_is_33_bits() {
        assert_eq!(embedding_distance_bits(16), 33);
    }

    fn check_transactional<S: PersonalityWord + WindowWord>(first: &[S], second: &[S]) {
        let broken = BrokenView::last(second);
        let second_magnitude = magnitude(second);
        let magnitude = magnitude(first).max(second_magnitude);

        let exact = GaussianMiProfile::<64, 8, S>::new();
        let mut workspace = GaussianMiWorkspace::<64, 8, S>::new();
        exact.evaluate(first, &mut workspace).unwrap();
        let before = workspace.clone();
        assert_eq!(
            exact.evaluate(&broken, &mut workspace).err(),
            Some(Error::ViewContractViolation)
        );
        assert_eq!(workspace, before);
        assert_ne!(workspace, GaussianMiWorkspace::new());

        let block =
            BlockGaussianMiProfile::<64, 8, 12, NearestTiesAway, S>::new(magnitude).unwrap();
        let mut workspace = BlockGaussianMiWorkspace::<8>::new();
        block.evaluate(first, &mut workspace).unwrap();
        let before = workspace.clone();
        assert_eq!(
            block.evaluate(&broken, &mut workspace).err(),
            Some(Error::ViewContractViolation)
        );
        assert_eq!(workspace, before);
        // A sample above the declared magnitude is refused before the workspace is written.
        let narrow =
            BlockGaussianMiProfile::<64, 8, 12, NearestTiesAway, S>::new(second_magnitude - 1)
                .unwrap();
        assert_eq!(
            narrow.evaluate(second, &mut workspace).err(),
            Some(Error::CapacityExceeded)
        );
        assert_eq!(workspace, before);

        let limb = LimbRetainedCaptureProfile::<64, 8, 2, 12, S>::new(magnitude).unwrap();
        assert_eq!(
            limb.evaluate(&broken, &mut workspace).err(),
            Some(Error::ViewContractViolation)
        );
        assert_eq!(workspace, before);

        let embedding = DelayEmbeddingProfile::<64, S>::new(2).unwrap();
        let mut workspace = DelayEmbeddingWorkspace::<64>::new();
        embedding.evaluate(first, &mut workspace).unwrap();
        let before = workspace.clone();
        assert_eq!(
            embedding.evaluate(&broken, &mut workspace).err(),
            Some(Error::ViewContractViolation)
        );
        assert_eq!(workspace, before);
        // A window too short to embed is undefined and leaves the workspace unchanged.
        assert_eq!(
            embedding.evaluate(&first[..3], &mut workspace),
            Ok(DelayEmbeddingEvaluation::Undefined(
                DynamicsUndefined::InsufficientSamples
            ))
        );
        assert_eq!(workspace, before);
    }

    #[test]
    fn checked_failures_leave_every_workspace_untouched() {
        let ramp = |offset: i32| (0..32).map(move |i| (i * 3 + offset) % 17 - 8);
        let narrow = |offset| {
            ramp(offset)
                .map(|x| i8::try_from(x).unwrap())
                .collect::<Vec<_>>()
        };
        check_transactional::<i8>(&narrow(0), &narrow(5));
        let wide = |offset| ramp(offset).map(|x| x << 20).collect::<Vec<i32>>();
        check_transactional::<i32>(&wide(0), &wide(5));
        let unsigned = |offset| {
            ramp(offset)
                .map(|x| u16::try_from(x * 64 + 40_000).unwrap())
                .collect::<Vec<_>>()
        };
        check_transactional::<u16>(&unsigned(0), &unsigned(5));
    }

    #[test]
    fn the_32_bit_profiles_refuse_samples_outside_i32() {
        // A `u32` above `i32::MAX` is outside every declarable envelope of the 32-bit profiles.
        let samples = [1_u32, 3_000_000_000, 2];
        let profile =
            BlockGaussianMiProfile::<4, 2, 12, NearestTiesAway, u32>::new(i32::MAX as u32 / 4)
                .unwrap();
        let mut workspace = BlockGaussianMiWorkspace::<2>::new();
        assert_eq!(
            profile.evaluate(&samples[..], &mut workspace).err(),
            Some(Error::CapacityExceeded)
        );
        assert_eq!(workspace, BlockGaussianMiWorkspace::new());
        // The exact profile and the embedding read through `i64` and take the whole `u32` range.
        let exact = GaussianMiProfile::<4, 2, u32>::new();
        let mut exact_workspace = GaussianMiWorkspace::new();
        let curve = exact.evaluate(&samples[..], &mut exact_workspace).unwrap();
        assert_eq!(curve.points.len(), 2);
        let embedding = DelayEmbeddingProfile::<4, u32>::new(1).unwrap();
        let mut workspace = DelayEmbeddingWorkspace::<4>::new();
        let DelayEmbeddingEvaluation::Defined(snapshot) =
            embedding.evaluate(&samples[..], &mut workspace).unwrap()
        else {
            panic!("three samples embed at delay one");
        };
        let (dx, dy) = (2_999_999_999_u128, 2_999_999_998_u128);
        assert_eq!(
            u128::from(snapshot.distances_q16[0]),
            ((dx * dx + dy * dy) << 32).isqrt()
        );
    }

    #[test]
    fn a_bounded_shift_policy_limits_the_block_profiles_at_every_word() {
        // A shift budget of zero admits only envelopes the significand holds exactly.
        let lossless = BlockPrecisionPolicy::at_most_shift(BitIndex::<i32>::new(0).unwrap());
        assert!(
            BlockGaussianMiProfile::<4, 2, 16, NearestTiesAway, i8>::new_with_precision(
                16, lossless
            )
            .is_ok()
        );
        assert_eq!(
            BlockGaussianMiProfile::<4, 2, 16, NearestTiesAway, i32>::new_with_precision(
                1 << 20,
                lossless
            ),
            Err(Error::PrecisionBudgetExceeded)
        );
    }
}

mod fractal {
    use super::common::big::Big;
    use super::common::lcg::lcg32;

    use std::cmp::Ordering;

    use krabilorean::Error;
    use krabilorean::personality::PersonalityWord;
    use krabilorean::sample::SampleWord;
    use krabilorean::windowed::fractal::{
        DetrendedFluctuation, DfaScalePoint, FractalBuilder, FractalEstimate, FractalProfile,
        FractalUndefined, FractalWorkspace, Higuchi, HiguchiScalePoint, HurstScalePoint, Katz,
        MAX_VALIDATED_FRACTAL_SAMPLES, Petrosian, RescaledRange, SampleEntropy, dfa_fit_bits,
        dfa_integrated_bits, fractal_word_admits, higuchi_length_bits, katz_path_bits,
        rescaled_range_variance_bits,
    };

    const MAX_LEN: usize = MAX_VALIDATED_FRACTAL_SAMPLES;
    const SCALES: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];
    const SCALE_COUNT: usize = SCALES.len();

    /// Corpus-scoped threshold of `fractal_and_spectral_profiles.rs`, in Q16 units.
    const ESTIMATE_TOLERANCE_Q16: f64 = 16.0;

    type Profile<const EMBEDDING: usize, S> = FractalProfile<
        MAX_LEN,
        SCALE_COUNT,
        DetrendedFluctuation,
        RescaledRange,
        Higuchi,
        Katz,
        Petrosian,
        SampleEntropy<EMBEDDING, S>,
        S,
    >;

    fn profile<const EMBEDDING: usize, S: PersonalityWord>(
        tolerance: S::Distance,
    ) -> Profile<EMBEDDING, S> {
        FractalBuilder::<MAX_LEN, SCALE_COUNT, S>::new(SCALES)
            .unwrap()
            .detrended_fluctuation()
            .rescaled_range()
            .higuchi()
            .katz()
            .petrosian()
            .sample_entropy::<EMBEDDING>(tolerance)
            .build()
            .unwrap()
    }

    fn bits(value: u128) -> u32 {
        u128::BITS - value.leading_zeros()
    }

    /// Bound on how far below the real `log2` a Q16 logarithm lies, with margin.
    const LOG_ERROR: f64 = 2.0 / 65_536.0;

    /// The ordinary least-squares slope of `points`, or `None` for fewer than two.
    fn slope(points: &[(f64, f64)]) -> Option<f64> {
        if points.len() < 2 {
            return None;
        }
        let n = points.len() as f64;
        let mean_x = points.iter().map(|p| p.0).sum::<f64>() / n;
        let mean_y = points.iter().map(|p| p.1).sum::<f64>() / n;
        let sxy: f64 = points.iter().map(|p| (p.0 - mean_x) * (p.1 - mean_y)).sum();
        let sxx: f64 = points.iter().map(|p| (p.0 - mean_x) * (p.0 - mean_x)).sum();
        Some(sxy / sxx)
    }

    /// `estimate` is defined and within the corpus threshold of `expected`.
    fn assert_close(estimate: FractalEstimate, expected: f64, context: &str) {
        let bits = estimate
            .value()
            .unwrap_or_else(|reason| {
                panic!("{context}: undefined ({reason:?}), expected {expected}")
            })
            .to_bits();
        let error = (f64::from(bits) - expected * 65_536.0).abs();
        assert!(
            error <= ESTIMATE_TOLERANCE_Q16,
            "{context}: {bits} is {error} Q16 units from {expected}"
        );
    }

    /// The undefined reason of a log-log family with `candidates` eligible and `usable` usable scales.
    fn regression_reason(candidates: usize, usable: usize) -> Option<FractalUndefined> {
        match (candidates < 2, usable < 2) {
            (true, _) => Some(FractalUndefined::InsufficientScales),
            (false, true) => Some(FractalUndefined::ZeroVariation),
            _ => None,
        }
    }

    fn dfa_eligible(len: usize, scale: usize) -> bool {
        scale >= 4 && scale <= len / 2
    }

    /// DFA points restated with centered block sums: `s * SSE * D = Syy * D - Sty^2` per block, with
    /// the closed-form determinant `D = s^2 (s^2 - 1) / 12`.
    fn check_dfa<S: SampleWord>(x: &[i128], points: &[DfaScalePoint], exponent: FractalEstimate) {
        let n = x.len();
        let empty = DfaScalePoint {
            scale: 0,
            squared_fluctuation_numerator: 0,
            squared_fluctuation_denominator: 0,
            usable: false,
        };
        if n < 8 {
            assert!(points.iter().all(|point| *point == empty));
            assert_eq!(exponent.value(), Err(FractalUndefined::InsufficientSamples));
            return;
        }
        let total: i128 = x.iter().sum();
        let mut integrated = Vec::with_capacity(n);
        let mut running = 0_i128;
        for value in x {
            running += n as i128 * value - total;
            integrated.push(running);
        }
        let largest = integrated.iter().map(|y| y.unsigned_abs()).max().unwrap();
        assert!(bits(largest) < dfa_integrated_bits(S::BITS, MAX_LEN));

        let (mut candidates, mut real) = (0, Vec::new());
        for (point, &scale) in points.iter().zip(&SCALES) {
            let mut expected = DfaScalePoint { scale, ..empty };
            if dfa_eligible(n, scale) {
                candidates += 1;
                let s = scale as i128;
                let blocks = n / scale;
                let determinant = s * s * (s * s - 1) / 12;
                let mut sum = Big::from_i128(0);
                for block in integrated.chunks_exact(scale).take(blocks) {
                    let sy: i128 = block.iter().sum();
                    let sty: i128 = block.iter().enumerate().map(|(t, y)| t as i128 * y).sum();
                    let syy = block
                        .iter()
                        .fold(Big::from_i128(0), |acc, &y| {
                            acc.add(&Big::from_i128(y).mul(&Big::from_i128(y)))
                        })
                        .mul(&Big::from_i128(s))
                        .sub(&Big::from_i128(sy).mul(&Big::from_i128(sy)));
                    let centered_ty = s * sty - (s * (s - 1) / 2) * sy;
                    let numerator = syy
                        .mul(&Big::from_i128(determinant))
                        .sub(&Big::from_i128(centered_ty).mul(&Big::from_i128(centered_ty)))
                        .exact_div(scale as u32);
                    assert!(!numerator.negative);
                    assert!(numerator.bits() < dfa_fit_bits(S::BITS, MAX_LEN));
                    sum = sum.add(&numerator);
                }
                expected.squared_fluctuation_numerator =
                    sum.to_u128().expect("non-negative and fits u128");
                expected.squared_fluctuation_denominator =
                    determinant as u128 * blocks as u128 * scale as u128 * n as u128 * n as u128;
                expected.usable = expected.squared_fluctuation_numerator != 0;
                if expected.usable {
                    let ratio = expected.squared_fluctuation_numerator as f64
                        / expected.squared_fluctuation_denominator as f64;
                    real.push(((scale as f64).log2(), 0.5 * ratio.log2()));
                }
            }
            assert_eq!(*point, expected);
        }
        assert_eq!(exponent.support as usize, real.len());
        match regression_reason(candidates, real.len()) {
            Some(reason) => assert_eq!(exponent.value(), Err(reason)),
            None => assert_close(exponent, slope(&real).unwrap(), "DFA"),
        }
    }

    /// `floor(sqrt(value))`, from a float estimate corrected exactly.
    fn isqrt(value: u128) -> u128 {
        let mut root = (value as f64).sqrt() as u128;
        while root * root > value {
            root -= 1;
        }
        while (root + 1) * (root + 1) <= value {
            root += 1;
        }
        root
    }

    /// R/S points: each block's range of `C_j = sum(s * x - sum(block))` over the Q16 root of
    /// `V = s * sum(x^2) - sum(x)^2`, rounded to nearest, and the rounded mean of the block ratios.
    fn check_rescaled_range<S: SampleWord>(
        x: &[i128],
        points: &[HurstScalePoint],
        exponent: FractalEstimate,
    ) {
        let n = x.len();
        let empty = HurstScalePoint {
            scale: 0,
            mean_rescaled_range_q16: 0,
            valid_blocks: 0,
            usable: false,
        };
        if n < 8 {
            assert!(points.iter().all(|point| *point == empty));
            assert_eq!(exponent.value(), Err(FractalUndefined::InsufficientSamples));
            return;
        }
        let (mut candidates, mut real) = (0, Vec::new());
        for (point, &scale) in points.iter().zip(&SCALES) {
            let mut expected = HurstScalePoint { scale, ..empty };
            if dfa_eligible(n, scale) {
                candidates += 1;
                let s = scale as i128;
                let mut ratios = Vec::new();
                for block in x.chunks_exact(scale).take(n / scale) {
                    let sum: i128 = block.iter().sum();
                    let variance = s * block.iter().map(|v| v * v).sum::<i128>() - sum * sum;
                    assert!(
                        bits(variance.unsigned_abs())
                            <= rescaled_range_variance_bits(S::BITS, MAX_LEN)
                    );
                    let mut cumulative = 0_i128;
                    let (mut low, mut high) = (0_i128, 0_i128);
                    for value in block {
                        cumulative += s * value - sum;
                        low = low.min(cumulative);
                        high = high.max(cumulative);
                    }
                    let range = (high - low) as u128;
                    if variance <= 0 || range == 0 {
                        continue;
                    }
                    let root = isqrt((variance as u128) << 32);
                    ratios.push(((range << 32) + root / 2) / root);
                }
                if !ratios.is_empty() {
                    let count = ratios.len() as u128;
                    expected.mean_rescaled_range_q16 =
                        u64::try_from((ratios.iter().sum::<u128>() + count / 2) / count).unwrap();
                    expected.valid_blocks = ratios.len() as u32;
                    expected.usable = expected.mean_rescaled_range_q16 != 0;
                    if expected.usable {
                        real.push((
                            (scale as f64).log2(),
                            (expected.mean_rescaled_range_q16 as f64 / 65_536.0).log2(),
                        ));
                    }
                }
            }
            assert_eq!(*point, expected);
        }
        assert_eq!(exponent.support as usize, real.len());
        match regression_reason(candidates, real.len()) {
            Some(reason) => assert_eq!(exponent.value(), Err(reason)),
            None => assert_close(exponent, slope(&real).unwrap(), "R/S"),
        }
    }

    /// Higuchi points: `L_m(k) = sum(|dx|) * (N - 1) / (q * k * k)` in Q16 rounded to nearest, and their
    /// rounded mean.
    fn check_higuchi<S: SampleWord>(
        x: &[i128],
        points: &[HiguchiScalePoint],
        dimension: FractalEstimate,
    ) {
        let n = x.len();
        let empty = HiguchiScalePoint {
            scale: 0,
            mean_length_q16: 0,
            valid_offsets: 0,
            usable: false,
        };
        if n < 3 {
            assert!(points.iter().all(|point| *point == empty));
            assert_eq!(
                dimension.value(),
                Err(FractalUndefined::InsufficientSamples)
            );
            return;
        }
        let (mut candidates, mut real) = (0, Vec::new());
        for (point, &k) in points.iter().zip(&SCALES) {
            let mut expected = HiguchiScalePoint { scale: k, ..empty };
            if k < n {
                candidates += 1;
                let mut lengths = Vec::new();
                for m in 0..k {
                    let q = (n - 1 - m) / k;
                    if q == 0 {
                        continue;
                    }
                    let sum: u128 = (1..=q)
                        .map(|i| (x[m + i * k] - x[m + (i - 1) * k]).unsigned_abs())
                        .sum();
                    let denominator = (q * k * k) as u128;
                    let length = (((sum * (n as u128 - 1)) << 16) + denominator / 2) / denominator;
                    assert!(bits(length) <= higuchi_length_bits(S::BITS, MAX_LEN));
                    lengths.push(length);
                }
                if !lengths.is_empty() {
                    let count = lengths.len() as u128;
                    expected.mean_length_q16 =
                        u64::try_from((lengths.iter().sum::<u128>() + count / 2) / count).unwrap();
                    expected.valid_offsets = lengths.len() as u32;
                    expected.usable = expected.mean_length_q16 != 0;
                    if expected.usable {
                        real.push((
                            -(k as f64).log2(),
                            (expected.mean_length_q16 as f64 / 65_536.0).log2(),
                        ));
                    }
                }
            }
            assert_eq!(*point, expected);
        }
        assert_eq!(dimension.support as usize, real.len());
        match regression_reason(candidates, real.len()) {
            Some(reason) => assert_eq!(dimension.value(), Err(reason)),
            None => assert_close(dimension, slope(&real).unwrap(), "Higuchi"),
        }
    }

    /// Unordered template pairs matching on `embedding` components, and those also matching on the
    /// next one, by direct indexing.
    fn template_counts(x: &[i128], embedding: usize, tolerance: u128) -> (u64, u64) {
        let within = |a: usize, b: usize| (x[a] - x[b]).unsigned_abs() <= tolerance;
        let templates = x.len().saturating_sub(embedding);
        let (mut matches, mut extended) = (0, 0);
        for i in 0..templates {
            for j in i + 1..templates {
                if (0..embedding).all(|c| within(i + c, j + c)) {
                    matches += 1;
                    extended += u64::from(within(i + embedding, j + embedding));
                }
            }
        }
        (matches, extended)
    }

    /// Checks one profile's evaluation of `samples` against every oracle. Returns which of the
    /// six estimates are defined, so the callers can show the comparisons aren't vacuous.
    fn check_window<const EMBEDDING: usize, S: PersonalityWord>(
        profile: &Profile<EMBEDDING, S>,
        tolerance: S::Distance,
        samples: &[S],
    ) -> [bool; 6] {
        let x: Vec<i128> = samples.iter().map(|v| i128::from(v.to_i64())).collect();
        let n = x.len();
        let mut workspace = FractalWorkspace::new();
        let result = profile.evaluate(samples, &mut workspace).unwrap();

        check_dfa::<S>(&x, workspace.dfa.points(), result.dfa.exponent);
        check_rescaled_range::<S>(
            &x,
            workspace.rescaled_range.points(),
            result.rescaled_range.exponent,
        );
        check_higuchi::<S>(&x, workspace.higuchi.points(), result.higuchi.dimension);

        // Katz: the exact path and displacement, and the dimension within what its three Q16
        // logarithms' truncation can move it, since its denominator can be near zero.
        let katz = result.katz;
        if n < 3 {
            assert_eq!(
                katz.dimension.value(),
                Err(FractalUndefined::InsufficientSamples)
            );
            assert_eq!((katz.path_length, katz.maximum_displacement), (0, 0));
        } else {
            let path: u128 = x.windows(2).map(|p| (p[1] - p[0]).unsigned_abs()).sum();
            let displacement = x.iter().map(|v| (v - x[0]).unsigned_abs()).max().unwrap();
            assert!(bits(path) <= katz_path_bits(S::BITS, MAX_LEN));
            assert_eq!(u128::from(katz.path_length), path);
            assert_eq!(u128::from(katz.maximum_displacement), displacement);
            assert_eq!(katz.dimension.support as usize, n - 1);
            if path == 0 || displacement == 0 {
                assert_eq!(
                    katz.dimension.value(),
                    Err(FractalUndefined::ZeroPathLength)
                );
            } else {
                let steps = ((n - 1) as f64).log2();
                let denominator = steps + (displacement as f64).log2() - (path as f64).log2();
                // Each Q16 logarithm is below the real one by less than `LOG_ERROR`.
                let low = (steps - LOG_ERROR) / (denominator + 2.0 * LOG_ERROR);
                let high = (steps + LOG_ERROR) / (denominator - 2.0 * LOG_ERROR);
                match katz.dimension.value() {
                    Ok(value) => {
                        let value = f64::from(value.to_bits()) / 65_536.0;
                        let slack = ESTIMATE_TOLERANCE_Q16 / 65_536.0;
                        assert!(value >= low - slack, "Katz {value} below {low}");
                        if denominator > 2.0 * LOG_ERROR {
                            assert!(value <= high + slack, "Katz {value} above {high}");
                        }
                    }
                    Err(FractalUndefined::DimensionOutOfRange) => {
                        assert!(denominator >= 0.0 && steps > 32_767.0 * denominator);
                    }
                    Err(reason) => {
                        assert_eq!(reason, FractalUndefined::DegenerateRegression);
                        assert!(denominator < 2.0 * LOG_ERROR, "Katz {denominator}");
                    }
                }
            }
        }

        // Petrosian: the exact three-state sign changes and the dimension.
        let petrosian = result.petrosian;
        if n < 2 {
            assert_eq!(
                petrosian.dimension.value(),
                Err(FractalUndefined::InsufficientSamples)
            );
        } else {
            let signs: Vec<Ordering> = x.windows(2).map(|p| p[1].cmp(&p[0])).collect();
            let changes = signs.windows(2).filter(|p| p[0] != p[1]).count();
            assert_eq!(petrosian.difference_sign_changes as usize, changes);
            let nf = n as f64;
            let expected = nf.log2()
                / (nf.log2() + (5.0 * nf).log2() - (5.0 * nf + 2.0 * changes as f64).log2());
            assert_close(petrosian.dimension, expected, "Petrosian");
        }

        // Sample entropy: the exact match counts and `ln(B / A)`.
        let entropy = result.sample_entropy;
        assert_eq!(
            (entropy.embedding, entropy.tolerance),
            (EMBEDDING, tolerance)
        );
        let (matches, extended) = template_counts(&x, EMBEDDING, u128::from(tolerance.into()));
        if n.saturating_sub(EMBEDDING) < 2 {
            assert_eq!((entropy.template_matches, entropy.extended_matches), (0, 0));
            assert_eq!(
                entropy.entropy_nats.value(),
                Err(FractalUndefined::InsufficientSamples)
            );
        } else {
            assert_eq!(
                (entropy.template_matches, entropy.extended_matches),
                (matches, extended)
            );
            match (matches, extended) {
                (0, _) => assert_eq!(
                    entropy.entropy_nats.value(),
                    Err(FractalUndefined::NoTemplateMatches)
                ),
                (_, 0) => assert_eq!(
                    entropy.entropy_nats.value(),
                    Err(FractalUndefined::NoExtendedTemplateMatches)
                ),
                _ => assert_close(
                    entropy.entropy_nats,
                    (matches as f64 / extended as f64).ln(),
                    "sample entropy",
                ),
            }
        }
        [
            result.dfa.exponent.value().is_ok(),
            result.rescaled_range.exponent.value().is_ok(),
            result.higuchi.dimension.value().is_ok(),
            result.katz.dimension.value().is_ok(),
            result.petrosian.dimension.value().is_ok(),
            result.sample_entropy.entropy_nats.value().is_ok(),
        ]
    }

    /// How a generated window varies, so a test can select one without relying on corpus order.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum Pattern {
        Minimum,
        Maximum,
        Middle,
        Alternating,
        NearConstant,
        Impulse,
        RampUp,
        RampDown,
        RegimeChange,
        Random,
        RandomWalk,
        Wiggle,
    }

    struct Window<S> {
        pattern: Pattern,
        samples: Vec<S>,
    }

    /// The adversarial windows of one word: constants at the extremes and the middle,
    /// near-constants, alternating extremes, impulses, ramps across the range, regime changes, a
    /// random walk, generated windows and a small periodic wiggle around the middle, at awkward
    /// lengths up to the validated capacity.
    fn windows<S: SampleWord>() -> Vec<Window<S>> {
        let min = S::MIN.to_i64();
        let max = S::MAX.to_i64();
        let word = |value: i64| S::try_from_i64(value.clamp(min, max)).unwrap();
        let mid = min / 2 + max / 2;
        let span = max - min;
        let mut out: Vec<Window<S>> = Vec::new();
        let mut push = |pattern, samples| out.push(Window { pattern, samples });
        for len in [1_usize, 2, 3, 4, 7, 8, 9, 17, 31, 64, 100, 127, 128] {
            push(Pattern::Minimum, vec![S::MIN; len]);
            push(Pattern::Maximum, vec![S::MAX; len]);
            push(Pattern::Middle, vec![word(mid); len]);
            push(
                Pattern::Alternating,
                (0..len)
                    .map(|i| if i % 2 == 0 { S::MIN } else { S::MAX })
                    .collect(),
            );
            push(
                Pattern::NearConstant,
                (0..len)
                    .map(|i| word(if i == len / 2 { mid + 1 } else { mid }))
                    .collect(),
            );
            push(
                Pattern::Impulse,
                (0..len)
                    .map(|i| if i == len / 3 { S::MAX } else { S::MIN })
                    .collect(),
            );
            let step = (span / len as i64).max(1);
            push(
                Pattern::RampUp,
                (0..len).map(|i| word(min + step * i as i64)).collect(),
            );
            push(
                Pattern::RampDown,
                (0..len).map(|i| word(max - step * i as i64)).collect(),
            );
            push(
                Pattern::RegimeChange,
                (0..len)
                    .map(|i| {
                        if i < len / 2 {
                            word(min + (i as i64 % 3))
                        } else {
                            word(max - (i as i64 % 5))
                        }
                    })
                    .collect(),
            );
            let mut state = 0x9e37_79b9_u32 ^ len as u32;
            let mut next = move || {
                state = lcg32(state);
                state
            };
            push(
                Pattern::Random,
                (0..len)
                    .map(|_| word(min + (i64::from(next()) % (span + 1).min(i64::from(u32::MAX)))))
                    .collect(),
            );
            let mut walk = mid;
            let stride = (span / 16).max(2);
            push(
                Pattern::RandomWalk,
                (0..len)
                    .map(|_| {
                        walk = (walk + i64::from(next()) % stride - stride / 2).clamp(min, max);
                        word(walk)
                    })
                    .collect(),
            );
            push(
                Pattern::Wiggle,
                (0..len)
                    .map(|i| word(mid + [0, 2, 3, 1, -2, -3, -1][i % 7]))
                    .collect(),
            );
        }
        out
    }

    /// The generated window of `pattern` and `len` samples.
    fn window<S: SampleWord>(pattern: Pattern, len: usize) -> Vec<S> {
        windows::<S>()
            .into_iter()
            .find(|window| window.pattern == pattern && window.samples.len() == len)
            .unwrap_or_else(|| panic!("no {pattern:?} window of {len} samples"))
            .samples
    }

    /// The tolerances one word's profiles are built with: zero, one, a sixteenth of the span, the
    /// word's largest distance, and one less.
    fn tolerances<S: PersonalityWord>() -> Vec<S::Distance> {
        let min = S::MIN.to_i64();
        let word = |value: i64| S::try_from_i64(value).unwrap();
        let span = S::MAX.to_i64() - min;
        vec![
            S::ZERO.distance(S::ZERO),
            word(min).distance(word(min + 1)),
            word(min).distance(word(min + span / 16)),
            S::MIN.distance(S::MAX),
            word(min).distance(word(min + span - 1)),
        ]
    }

    fn check_word<S: PersonalityWord>() {
        let windows: Vec<Vec<S>> = windows::<S>()
            .into_iter()
            .map(|window| window.samples)
            .collect();
        // How many windows defined each estimate, so the comparisons can't pass vacuously.
        let mut defined = [0_usize; 6];
        for tolerance in tolerances::<S>() {
            let full = profile::<2, S>(tolerance);
            for samples in &windows {
                let flags = check_window(&full, tolerance, samples);
                for (count, flag) in defined.iter_mut().zip(flags) {
                    *count += usize::from(flag);
                }
            }
        }
        // Every supported embedding's boundaries, at the largest and smallest tolerances.
        for tolerance in [S::ZERO.distance(S::ZERO), S::MIN.distance(S::MAX)] {
            let first = profile::<1, S>(tolerance);
            let last = profile::<8, S>(tolerance);
            for samples in &windows {
                check_window(&first, tolerance, samples);
                check_window(&last, tolerance, samples);
            }
        }
        assert!(defined.iter().all(|&count| count > 0), "{defined:?}");
    }

    macro_rules! word_tests {
        ($($name:ident: $word:ty),*) => {$(
            #[test]
            fn $name() {
                check_word::<$word>();
            }
        )*};
    }

    word_tests!(
        word_i8: i8,
        word_i16: i16,
        word_i32: i32,
        word_u8: u8,
        word_u16: u16,
        word_u32: u32
    );

    /// A Katz dimension above the Q16.16 range is undefined on its own: the other estimates are those
    /// of the same window evaluated without Katz.
    #[test]
    fn katz_out_of_range_leaves_the_other_estimates_defined() {
        let window = [0_u32, u32::MAX, 1];
        let alone = FractalBuilder::<MAX_LEN, 0, u32>::new([])
            .unwrap()
            .katz()
            .build()
            .unwrap()
            .evaluate(window.as_slice(), &mut FractalWorkspace::new())
            .unwrap();
        assert_eq!(
            alone.katz.dimension.value(),
            Err(FractalUndefined::DimensionOutOfRange)
        );

        let full = profile::<1, u32>(u32::MAX);
        let defined = check_window(&full, u32::MAX, &window);
        assert_eq!(defined, [false, false, true, false, true, true]);
        let combined = full
            .evaluate(window.as_slice(), &mut FractalWorkspace::new())
            .unwrap();
        let rest = FractalBuilder::<MAX_LEN, SCALE_COUNT, u32>::new(SCALES)
            .unwrap()
            .detrended_fluctuation()
            .rescaled_range()
            .higuchi()
            .petrosian()
            .sample_entropy::<1>(u32::MAX)
            .build()
            .unwrap()
            .evaluate(window.as_slice(), &mut FractalWorkspace::new())
            .unwrap();
        assert_eq!(combined.katz, alone.katz);
        assert_eq!(combined.dfa, rest.dfa);
        assert_eq!(combined.rescaled_range, rest.rescaled_range);
        assert_eq!(combined.higuchi, rest.higuchi);
        assert_eq!(combined.petrosian, rest.petrosian);
        assert_eq!(combined.sample_entropy, rest.sample_entropy);
    }

    /// A window offset into an unsigned word, or scaled by a power of two, keeps every artifact's
    /// meaning: the same match counts, the same Petrosian changes, and DFA points scaled by the
    /// square of the factor.
    #[test]
    fn offset_and_scaled_windows_keep_their_artifacts() {
        let narrow: Vec<i8> = window(Pattern::Wiggle, 128);
        let offset: Vec<u8> = narrow.iter().map(|&v| (i16::from(v) + 128) as u8).collect();
        let scaled: Vec<i32> = narrow.iter().map(|&v| i32::from(v) << 24).collect();
        let signed = profile::<2, i8>(3);
        let unsigned = profile::<2, u8>(3);
        let wide = profile::<2, i32>(3 << 24);
        let mut signed_workspace = FractalWorkspace::new();
        let mut unsigned_workspace = FractalWorkspace::new();
        let mut wide_workspace = FractalWorkspace::new();
        let a = signed
            .evaluate(narrow.as_slice(), &mut signed_workspace)
            .unwrap();
        let b = unsigned
            .evaluate(offset.as_slice(), &mut unsigned_workspace)
            .unwrap();
        let c = wide
            .evaluate(scaled.as_slice(), &mut wide_workspace)
            .unwrap();
        assert_eq!(a.dfa, b.dfa);
        assert_eq!(a.rescaled_range, b.rescaled_range);
        assert_eq!(a.higuchi, b.higuchi);
        assert_eq!(a.katz, b.katz);
        assert_eq!(a.petrosian, b.petrosian);
        assert_eq!(
            (
                a.sample_entropy.template_matches,
                a.sample_entropy.extended_matches
            ),
            (
                b.sample_entropy.template_matches,
                b.sample_entropy.extended_matches
            )
        );
        assert_eq!(
            (
                a.sample_entropy.template_matches,
                a.sample_entropy.extended_matches
            ),
            (
                c.sample_entropy.template_matches,
                c.sample_entropy.extended_matches
            )
        );
        assert_eq!(a.petrosian, c.petrosian);
        assert_eq!(c.katz.path_length, a.katz.path_length << 24);
        for (narrow, wide) in signed_workspace
            .dfa
            .points()
            .iter()
            .zip(wide_workspace.dfa.points())
        {
            assert_eq!(
                wide.squared_fluctuation_numerator,
                narrow.squared_fluctuation_numerator << 48
            );
            assert_eq!(
                wide.squared_fluctuation_denominator,
                narrow.squared_fluctuation_denominator
            );
        }
        assert!(a.dfa.exponent.value().is_ok());
    }

    #[test]
    fn the_width_formulas_admit_16_bit_words_beyond_the_validated_length() {
        assert_eq!(dfa_fit_bits(16, 128), 92);
        // A 32-bit word's DFA fit would leave `i128` at 256 samples; a 16-bit word's would not.
        assert!(!fractal_word_admits(32, 256));
        assert!(fractal_word_admits(16, 256));
    }

    /// Profiles at a word refuse the same configurations, with the same typed errors.
    fn check_rejections<S: PersonalityWord>() {
        assert_eq!(
            FractalBuilder::<{ MAX_LEN + 1 }, 0, S>::new([]).err(),
            Some(Error::InvalidConfiguration)
        );
        assert_eq!(
            FractalBuilder::<0, 0, S>::new([]).err(),
            Some(Error::InvalidConfiguration)
        );
        assert_eq!(
            FractalBuilder::<16, 2, S>::new([4, 4]).err(),
            Some(Error::InvalidConfiguration)
        );
        let builder = FractalBuilder::<15, 2, S>::new([4, 8]).unwrap();
        // Only one scale of [4, 8] fits two blocks in 15 samples.
        assert_eq!(
            builder.detrended_fluctuation().build().err(),
            Some(Error::InvalidConfiguration)
        );
        assert_eq!(builder.build().err(), Some(Error::InvalidConfiguration));
    }

    #[test]
    fn every_word_refuses_the_same_configurations() {
        check_rejections::<i8>();
        check_rejections::<i16>();
        check_rejections::<i32>();
        check_rejections::<u8>();
        check_rejections::<u16>();
        check_rejections::<u32>();
    }

    /// A rejected length fails with its typed error before any workspace is written.
    fn check_transactional<S: PersonalityWord>() {
        let full = profile::<2, S>(S::MIN.distance(S::MAX));
        let mut workspace = FractalWorkspace::new();
        let first = window::<S>(Pattern::RegimeChange, 127);
        full.evaluate(first.as_slice(), &mut workspace).unwrap();
        let before = (
            workspace.dfa.clone(),
            workspace.rescaled_range.clone(),
            workspace.higuchi.clone(),
            workspace.sample_entropy.clone(),
        );
        assert!(before.0.points().iter().any(|point| point.usable));
        assert_eq!(
            full.evaluate(&[] as &[S], &mut workspace).err(),
            Some(Error::EmptyInput)
        );
        assert_eq!(
            full.evaluate(vec![S::MAX; MAX_LEN + 1].as_slice(), &mut workspace)
                .err(),
            Some(Error::CapacityExceeded)
        );
        assert_eq!(
            full.requirements(MAX_LEN + 1).err(),
            Some(Error::CapacityExceeded)
        );
        let after = (
            workspace.dfa.clone(),
            workspace.rescaled_range.clone(),
            workspace.higuchi.clone(),
            workspace.sample_entropy.clone(),
        );
        assert_eq!(after, before);
    }

    #[test]
    fn rejected_lengths_leave_the_workspace_untouched_at_every_word() {
        check_transactional::<i8>();
        check_transactional::<i16>();
        check_transactional::<i32>();
        check_transactional::<u8>();
        check_transactional::<u16>();
        check_transactional::<u32>();
    }

    /// The work counts depend on the length and schedule only, and the semantic ids carry no word.
    #[test]
    fn work_and_ids_are_the_same_at_every_word() {
        let reference = profile::<2, i16>(250);
        let wide = profile::<2, u32>(250);
        let narrow = profile::<2, i8>(250);
        for len in [1, 8, 64, 128] {
            let mut expected = reference.requirements(len).unwrap();
            let mut actual = wide.requirements(len).unwrap();
            let mut small = narrow.requirements(len).unwrap();
            // The entropy workspace stores the word, and the snapshot its tolerance.
            assert_eq!(
                actual.workspace_bytes - expected.workspace_bytes,
                2 * MAX_LEN
            );
            assert_eq!(expected.workspace_bytes - small.workspace_bytes, MAX_LEN);
            for requirements in [&mut expected, &mut actual, &mut small] {
                requirements.workspace_bytes = 0;
                requirements.result_bytes = 0;
            }
            assert_eq!(actual, expected);
            assert_eq!(small, expected);
        }
        let (reference, wide) = (reference.descriptor(), wide.descriptor());
        assert_eq!(wide, reference);
        assert_eq!(wide.sample_entropy_tolerance, Some(250));
    }
}

mod spectral {
    use super::common::view::BrokenView;

    use krabilorean::Error;
    use krabilorean::windowed::spectral::{
        DirectDft, DirectDftWorkspace, KeepDc, PeriodicHann, Radix2Fft, Radix2FftWorkspace,
        Rectangular, RemoveMean, SpectralConfig, SpectralProfile, SpectralWord, SpectrumBackend,
    };

    fn check_transactional<B, S>(first: &[S], second: &[S])
    where
        B: SpectrumBackend<32>,
        B::Workspace: Default + Clone + PartialEq + core::fmt::Debug,
        S: SpectralWord,
    {
        let config = SpectralConfig::new(1_000, 4, 9, 10).unwrap();
        let profile = SpectralProfile::<B, PeriodicHann, RemoveMean, 32, S>::new(config).unwrap();
        let mut workspace = B::Workspace::default();
        profile.evaluate(first, &mut workspace).unwrap();
        let before = workspace.clone();
        assert_ne!(before, B::Workspace::default());
        assert_eq!(
            profile
                .evaluate(&BrokenView::last(second), &mut workspace)
                .err(),
            Some(Error::ViewContractViolation)
        );
        assert_eq!(workspace, before);
        // A view of another length is refused before any read.
        assert_eq!(
            profile.evaluate(&second[..31], &mut workspace).err(),
            Some(Error::InvalidConfiguration)
        );
        assert_eq!(workspace, before);
    }

    #[test]
    fn checked_failures_leave_the_workspace_untouched() {
        let ramp = |offset: i32| (0..32).map(move |i| (i * 3 + offset) % 17 - 8);
        let narrow = |offset| {
            ramp(offset)
                .map(|x| i8::try_from(x * 15).unwrap())
                .collect::<Vec<_>>()
        };
        check_transactional::<DirectDft, i8>(&narrow(0), &narrow(5));
        check_transactional::<Radix2Fft, i8>(&narrow(0), &narrow(5));
        let unsigned = |offset| {
            ramp(offset)
                .map(|x| u16::try_from(x * 4_000 + 32_768).unwrap())
                .collect::<Vec<_>>()
        };
        check_transactional::<DirectDft, u16>(&unsigned(0), &unsigned(5));
        check_transactional::<Radix2Fft, u16>(&unsigned(0), &unsigned(5));
    }

    /// The configuration errors are the same at every word: an unsupported length and a low band
    /// above Nyquist return `InvalidConfiguration`.
    #[test]
    fn rejected_configurations_return_typed_errors_at_every_word() {
        fn check<S: SpectralWord>() {
            let config = SpectralConfig::new(1_000, 4, 9, 10).unwrap();
            assert_eq!(
                SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, 256, S>::new(config),
                Err(Error::InvalidConfiguration)
            );
            assert_eq!(
                SpectralProfile::<DirectDft, Rectangular, RemoveMean, 12, S>::new(config),
                Err(Error::InvalidConfiguration)
            );
            let wide_band = SpectralConfig::new(1_000, 5, 9, 10).unwrap();
            assert_eq!(
                SpectralProfile::<DirectDft, PeriodicHann, KeepDc, 8, S>::new(wide_band),
                Err(Error::InvalidConfiguration)
            );
            assert!(SpectralProfile::<DirectDft, PeriodicHann, KeepDc, 8, S>::new(config).is_ok());
            let _ = DirectDftWorkspace::<8>::new();
            let _ = Radix2FftWorkspace::<8>::new();
        }
        check::<i8>();
        check::<i16>();
        check::<u8>();
        check::<u16>();
    }
}
