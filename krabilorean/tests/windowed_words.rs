//! Retained-window profiles across sample words: the basic and compact window profiles, the shape
//! profile and the centered-window arithmetic personalities.
//!
//! - `window`: `BasicProfile` and `CompactProfile` with `u16` counters return the same window
//!   statistics as with `u32` counters at every integer and fixed-point word, on streams that reach
//!   each word's `MIN` and `MAX`; the in-crate tests check the `u32`-counter results against an
//!   exact `i128` model. The descriptors carry each word.
//! - `shape`: at every integer and fixed-point word, `ShapeProfile` failures are typed and leave
//!   the profile unchanged, and the descriptors carry the word and its cube units; a fixed-point
//!   word gives the integer word's result for the same raw bits. The in-crate tests check every
//!   slot at every word against an `i128` oracle.
//! - `personality`: the 16-bit block-scaled personality's lag products lie within their published
//!   error bounds of an exact `i128` oracle at every integer word, and a span proof predicts the
//!   limb personality's admission at the extreme words.

#![cfg_attr(feature = "nightly", feature(const_trait_impl))]

mod common;

mod window {
    use super::common::lcg::lcg64;

    use const_fixed::types::extra::{U8, U16, U24};
    use const_fixed::{FixedI16, FixedI32, FixedU32};
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::metadata::{Representation, WINDOW_BASIC, WINDOW_COMPACT};
    use krabilorean::policy::CounterWord;
    use krabilorean::sample::{SampleWord, WindowWord};
    use krabilorean::windowed::{
        BasicProfile, CompactProfile, CompactWorkspace, MAX_PROVEN_BASIC_SAMPLES, WindowResult,
        WindowSummary, Workspace, window_basic_descriptor, window_compact_descriptor,
    };

    const MAX: usize = MAX_PROVEN_BASIC_SAMPLES;
    const BINS: usize = 7;
    const LAGS: usize = 9;

    fn value<S: SampleWord>(raw: i128) -> S {
        S::try_from_i64(i64::try_from(raw).expect("i64")).expect("in the word")
    }

    fn raw<S: SampleWord>(sample: S) -> i128 {
        i128::from(sample.to_i64())
    }

    /// The summary with its counts widened to `u32`.
    fn widened<S: WindowWord>(summary: WindowSummary<u16, S>) -> WindowSummary<u32, S> {
        WindowSummary {
            samples: u32::from(summary.samples),
            minimum: summary.minimum,
            maximum: summary.maximum,
            sum: summary.sum,
            sum_of_squares: summary.sum_of_squares,
            mean: summary.mean,
            population_variance: summary.population_variance,
            differences: u32::from(summary.differences),
            absolute_difference_sum: summary.absolute_difference_sum,
            mean_absolute_difference: summary.mean_absolute_difference,
            quality: summary.quality,
        }
    }

    /// Every histogram count widened to `u64`: the bins, `[below, above, samples]` and the mode.
    #[allow(clippy::type_complexity)]
    fn histogram_counts<C: CounterWord, S: WindowWord>(
        result: &WindowResult<'_, C, S>,
    ) -> (Vec<u64>, [u64; 3], Option<(u32, u64)>) {
        let histogram = result.histogram;
        (
            histogram
                .counts
                .iter()
                .map(|count| count.to_u64())
                .collect(),
            [
                histogram.below.to_u64(),
                histogram.above.to_u64(),
                histogram.samples.to_u64(),
            ],
            histogram
                .mode
                .map(|mode| (mode.bin, C::nonzero_get(mode.count).to_u64())),
        )
    }

    fn basic_counters_agree<S: WindowWord>(samples: &[i128], lower: i128, upper: i128) {
        let bounds = HistogramBounds::new(value::<S>(lower), value::<S>(upper)).expect("bounds");
        let words: Vec<S> = samples.iter().map(|&x| value(x)).collect();
        let narrow = BasicProfile::<MAX, BINS, LAGS, u16, S>::new(bounds);
        let wide = BasicProfile::<MAX, BINS, LAGS, u32, S>::new(bounds);
        let mut narrow_workspace = Workspace::<MAX, BINS, LAGS, u16, S>::new();
        let mut wide_workspace = Workspace::<MAX, BINS, LAGS, u32, S>::new();
        let left = narrow
            .evaluate(&words[..], &mut narrow_workspace)
            .expect("evaluates");
        let right = wide
            .evaluate(&words[..], &mut wide_workspace)
            .expect("evaluates");
        assert_eq!(widened(left.summary), right.summary);
        assert_eq!(left.histogram.bounds, right.histogram.bounds);
        assert_eq!(histogram_counts(&left), histogram_counts(&right));
        assert_eq!(left.autocorrelation, right.autocorrelation);
    }

    fn compact_counters_agree<S: WindowWord>(samples: &[i128]) {
        const SELECTED: [u8; 4] = [0, 1, 5, 200];
        let words: Vec<S> = samples.iter().map(|&x| value(x)).collect();
        let narrow = CompactProfile::<MAX, 4, u16, S>::new(SELECTED).expect("valid");
        let wide = CompactProfile::<MAX, 4, u32, S>::new(SELECTED).expect("valid");
        let mut narrow_workspace = CompactWorkspace::<MAX, 4, S>::new();
        let mut wide_workspace = CompactWorkspace::<MAX, 4, S>::new();
        let left = narrow
            .evaluate(&words[..], &mut narrow_workspace)
            .expect("evaluates");
        let right = wide
            .evaluate(&words[..], &mut wide_workspace)
            .expect("evaluates");
        assert_eq!(widened(left.summary), right.summary);
        assert_eq!(left.autocorrelation, right.autocorrelation);
    }

    /// A deterministic stream over `[lo, hi]` with both ends, repeats and plateaus.
    fn stream(lo: i128, hi: i128, length: usize, seed: u64) -> Vec<i128> {
        let mut state = seed;
        let span = (hi - lo) as u128 + 1;
        (0..length)
            .map(|index| {
                state = lcg64(state);
                match index % 13 {
                    0 => lo,
                    1 => hi,
                    2..=4 => lo + ((u128::from(state >> 11) % span) as i128) / 64,
                    _ => lo + (u128::from(state >> 11) % span) as i128,
                }
            })
            .collect()
    }

    fn every_case<S: WindowWord>() {
        let (lo, hi) = (raw(S::MIN), raw(S::MAX));
        let quarter = (hi - lo) / 4;
        let (lower, upper) = (lo + quarter, hi - quarter);
        let mut cases: Vec<Vec<i128>> = vec![
            vec![lo],
            vec![hi],
            vec![lo, hi],
            vec![hi; MAX],
            vec![lo; MAX],
            // The most extreme window: full-length full-swing alternation, at every proven width's
            // limit (largest centered samples, energy, lag numerators and variance numerator).
            (0..MAX).map(|i| if i % 2 == 0 { lo } else { hi }).collect(),
            (0..MAX).map(|i| if i == 0 { lo } else { hi }).collect(),
            (0..MAX)
                .map(|i| if i < MAX / 2 { lo } else { hi })
                .collect(),
            // A ramp across the whole range, and an impulse.
            (0..MAX as i128)
                .map(|i| lo + (hi - lo) * i / (MAX as i128 - 1))
                .collect(),
            (0..37).map(|i| if i == 18 { hi } else { lower }).collect(),
        ];
        for (seed, length) in [(3, MAX), (5, 1), (7, 2), (11, 3), (13, 100), (17, 255)] {
            cases.push(stream(lo, hi, length, seed));
        }
        for samples in &cases {
            basic_counters_agree::<S>(samples, lower, upper);
            basic_counters_agree::<S>(samples, lo, hi);
            compact_counters_agree::<S>(samples);
        }
    }

    /// A `u16` counter holds a full window, so it reports the `u32`-counter window exactly.
    #[test]
    fn u16_counters_give_the_u32_window_at_every_word() {
        every_case::<i32>();
        every_case::<u32>();
        every_case::<i16>();
        every_case::<u16>();
        every_case::<i8>();
        every_case::<u8>();
        every_case::<FixedI32<U16>>();
        every_case::<FixedU32<U24>>();
        every_case::<FixedI16<U8>>();
    }

    #[test]
    fn descriptors_carry_the_word() {
        assert_eq!(window_basic_descriptor::<i16>(), WINDOW_BASIC);
        assert_eq!(window_compact_descriptor::<i16>(), WINDOW_COMPACT);
        assert_eq!(WINDOW_BASIC.id, "org.krabilorean/window/basic/i16-exact/v1");
        assert_eq!(
            WINDOW_COMPACT.id,
            "org.krabilorean/window/compact-scalars/i16-exact/v1"
        );
        assert_eq!(
            window_basic_descriptor::<i32>().id,
            "org.krabilorean/window/basic/i32-exact/v1"
        );
        assert_eq!(
            window_compact_descriptor::<u32>().id,
            "org.krabilorean/window/compact-scalars/u32-exact/v1"
        );
        let fixed = window_basic_descriptor::<FixedI32<U16>>();
        assert!(fixed.id.contains("i32q16-exact"), "{}", fixed.id);
        assert_eq!(
            fixed.representation,
            Representation::SignedRatioQ {
                fractional_bits: 16
            }
        );
        let profile = BasicProfile::<8, 2, 2, u8, u16>::new(
            HistogramBounds::new(3_u16, 60_000).expect("bounds"),
        );
        let descriptor = profile.descriptor();
        assert_eq!(descriptor.profile, window_basic_descriptor::<u16>());
        assert_eq!(
            (descriptor.histogram_lower, descriptor.histogram_upper),
            (3, 60_000)
        );
        let compact = CompactProfile::<8, 1, u8, i32>::new([2]).expect("valid");
        assert_eq!(
            compact.descriptor().profile,
            window_compact_descriptor::<i32>()
        );
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_sample_view_and_subview_are_const_evaluable_on_nightly() {
        use krabilorean::view::{SampleView, SubView};

        const SUB_SAMPLE: Option<i16> = {
            let samples = [10_i16, 20, 30, 40, 50];
            let sub = match SubView::new(&samples, 1, 3) {
                Ok(sub) => sub,
                Err(_) => panic!("valid subview"),
            };
            if sub.is_empty() || sub.len() != 3 {
                None
            } else {
                sub.sample(2)
            }
        };
        assert_eq!(SUB_SAMPLE, Some(40));
    }
}

mod shape {
    use super::common::lcg::lcg64;

    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};
    use krabilorean::Error;
    use krabilorean::metadata::Representation;
    use krabilorean::view::FunctionView;
    use krabilorean::windowed::shape::{
        DataRangeModes, DifferenceThreshold, MAX_PROVEN_SHAPE_SAMPLES, RunLengths, ShapeBuilder,
        ShapeProfile, TimeReversalAsymmetry, window_data_range_modes_descriptor,
        window_difference_threshold_descriptor, window_run_lengths_descriptor,
        window_shape_descriptor, window_time_reversal_descriptor,
    };

    const N: usize = MAX_PROVEN_SHAPE_SAMPLES;

    macro_rules! word_suite {
        ($name:ident, $word:ty, $raw:ty, $frac:expr, $cube:ty, $name_part:literal) => {
            mod $name {
                use super::*;

                type Word = $word;
                type Full = ShapeProfile<
                    N,
                    RunLengths,
                    DifferenceThreshold,
                    TimeReversalAsymmetry,
                    DataRangeModes,
                    Word,
                >;

                fn word(raw: i128) -> Word {
                    Word::from_bits(<$raw>::try_from(raw).unwrap())
                }

                fn full(threshold: u32) -> Full {
                    ShapeBuilder::<N, Word>::new()
                        .run_lengths()
                        .difference_threshold(threshold)
                        .unwrap()
                        .time_reversal_asymmetry()
                        .data_range_modes()
                        .build()
                }

                /// Failures are explicit errors, and the profile is the same value afterwards.
                #[test]
                fn errors_are_explicit_and_leave_the_profile_unchanged() {
                    let profile = ShapeBuilder::<8, Word>::new()
                        .run_lengths()
                        .difference_threshold(1)
                        .unwrap()
                        .time_reversal_asymmetry()
                        .data_range_modes()
                        .build();
                    let before = profile;
                    let empty: [Word; 0] = [];
                    assert_eq!(profile.evaluate(&empty[..]), Err(Error::EmptyInput));
                    let long = [word(0); 9];
                    assert_eq!(profile.evaluate(&long[..]), Err(Error::CapacityExceeded));
                    let broken = FunctionView::new(4, |index| (index != 2).then_some(word(0)));
                    assert_eq!(profile.evaluate(&broken), Err(Error::ViewContractViolation));
                    assert_eq!(profile, before);
                }

                /// The descriptors carry the word and the cube-sum type, and scale the cubes by
                /// the word's fractional bits.
                #[test]
                fn descriptors_carry_the_word_and_its_units() {
                    let profile = full(1);
                    assert_eq!(
                        profile.descriptor().profile.id,
                        concat!("org.krabilorean/window/shape/", $name_part, "-exact/v1")
                    );
                    assert_eq!(
                        profile.descriptor().profile,
                        window_shape_descriptor::<Word>()
                    );
                    assert_eq!(profile.descriptor().difference_threshold, Some(1));
                    assert_eq!(
                        window_run_lengths_descriptor::<Word>().id,
                        concat!(
                            "org.krabilorean/window/run-lengths/strict-",
                            $name_part,
                            "/v1"
                        )
                    );
                    assert_eq!(
                        window_difference_threshold_descriptor::<Word>().id,
                        concat!(
                            "org.krabilorean/window/difference-threshold/strict-",
                            $name_part,
                            "/v1"
                        )
                    );
                    let cubes = window_time_reversal_descriptor::<Word>();
                    assert_eq!(
                        cubes.id,
                        concat!(
                            "org.krabilorean/window/time-reversal/mean-cubed-lag1-",
                            $name_part,
                            "-",
                            stringify!($cube),
                            "/v1"
                        )
                    );
                    let frac: u32 = $frac;
                    let expected = if frac == 0 {
                        Representation::SignedRatio
                    } else {
                        Representation::SignedRatioQ {
                            fractional_bits: 3 * frac,
                        }
                    };
                    assert_eq!(cubes.representation, expected);
                    assert_eq!(
                        window_data_range_modes_descriptor::<Word>().id,
                        concat!(
                            "org.krabilorean/window/data-range-mode/inclusive-",
                            $name_part,
                            "/v1"
                        )
                    );
                }
            }
        };
    }

    /// An integer word is its own raw bits.
    trait Bits: Sized {
        type Raw;
        fn from_bits(raw: Self::Raw) -> Self;
    }

    macro_rules! integer_bits {
        ($($word:ty),*) => {$(
            impl Bits for $word {
                type Raw = $word;
                fn from_bits(raw: $word) -> Self {
                    raw
                }
            }
        )*};
    }

    integer_bits!(i8, i16, i32, u8, u16, u32);

    word_suite!(word_i8, i8, i8, 0, i64, "i8");
    word_suite!(word_i16, i16, i16, 0, i64, "i16");
    word_suite!(word_i32, i32, i32, 0, i128, "i32");
    word_suite!(word_u8, u8, u8, 0, i64, "u8");
    word_suite!(word_u16, u16, u16, 0, i64, "u16");
    word_suite!(word_u32, u32, u32, 0, i128, "u32");
    word_suite!(fixed_i8, FixedI8<U4>, i8, 4, i64, "i8q4");
    word_suite!(fixed_i16, FixedI16<U8>, i16, 8, i64, "i16q8");
    word_suite!(fixed_i32, FixedI32<U16>, i32, 16, i128, "i32q16");
    word_suite!(fixed_u8, FixedU8<U4>, u8, 4, i64, "u8q4");
    word_suite!(fixed_u16, FixedU16<U8>, u16, 8, i64, "u16q8");
    word_suite!(fixed_u32, FixedU32<U16>, u32, 16, i128, "u32q16");

    /// A fixed-point profile reports exactly the integer profile's values for the same raw bits.
    #[test]
    fn fixed_point_words_are_raw_bit_identical() {
        let mut state = 0x2545_f491_u64;
        let xs: Vec<i32> = [i32::MIN, i32::MAX, i32::MIN]
            .into_iter()
            .chain((3..N).map(|_| {
                state = lcg64(state);
                (state >> 32) as u32 as i32
            }))
            .collect();
        let fixed: Vec<FixedI32<U16>> = xs.iter().map(|&x| FixedI32::from_bits(x)).collect();
        let integer = ShapeBuilder::<N, i32>::new()
            .run_lengths()
            .difference_threshold(1 << 20)
            .unwrap()
            .time_reversal_asymmetry()
            .data_range_modes()
            .build()
            .evaluate(&xs[..])
            .unwrap();
        let raw = ShapeBuilder::<N, FixedI32<U16>>::new()
            .run_lengths()
            .difference_threshold(1 << 20)
            .unwrap()
            .time_reversal_asymmetry()
            .data_range_modes()
            .build()
            .evaluate(&fixed[..])
            .unwrap();
        assert_eq!(integer.run_lengths, raw.run_lengths);
        assert_eq!(integer.difference_threshold, raw.difference_threshold);
        assert_eq!(integer.time_reversal_asymmetry, raw.time_reversal_asymmetry);
        assert_eq!(
            integer.data_range_modes.five.lower,
            raw.data_range_modes.five.lower.to_bits()
        );
        assert_eq!(
            integer.data_range_modes.ten.mode,
            raw.data_range_modes.ten.mode
        );
    }
}

mod personality {
    use super::common::lcg::lcg32;

    use krabilorean::Error;
    use krabilorean::personality::{
        BinaryErrorBound32, BlockScaled32, LimbExact32, NearestTiesAway, PersonalityWord,
        personality_magnitude_32,
    };
    use krabilorean::sample::SampleWord;

    fn positive_lag(lag: usize) -> core::num::NonZeroU32 {
        core::num::NonZeroU32::new(u32::try_from(lag).unwrap()).unwrap()
    }

    fn assert_bound_contains(error: u128, bound: BinaryErrorBound32) {
        if bound.binary_exponent >= 0 {
            assert!(error <= u128::from(bound.numerator) << bound.binary_exponent as u32);
        } else {
            assert!(
                error << bound.binary_exponent.unsigned_abs() <= u128::from(bound.numerator),
                "error={error}, bound={bound:?}"
            );
        }
    }

    /// Exact sum, centered values `N * x - sum`, energy and largest magnitude of a window.
    struct Oracle {
        sum: i128,
        centered: Vec<i128>,
        energy: i128,
        magnitude: u64,
    }

    fn oracle<S: SampleWord>(samples: &[S]) -> Oracle {
        let count = samples.len() as i128;
        let values: Vec<i128> = samples.iter().map(|x| i128::from(x.to_i64())).collect();
        let sum: i128 = values.iter().sum();
        let centered: Vec<i128> = values.iter().map(|x| count * x - sum).collect();
        let energy = centered.iter().map(|c| c * c).sum();
        let magnitude = values
            .iter()
            .map(|x| x.unsigned_abs() as u64)
            .max()
            .unwrap_or(0);
        Oracle {
            sum,
            centered,
            energy,
            magnitude,
        }
    }

    fn lag_product(centered: &[i128], lag: usize) -> i128 {
        centered[..centered.len() - lag]
            .iter()
            .zip(&centered[lag..])
            .map(|(left, right)| left * right)
            .sum()
    }

    /// The adversarial windows of one word: extremes, constants, near-constants, alternating
    /// extremes, impulses, ramps across the range and generated windows, at awkward lengths.
    fn windows<S: SampleWord>() -> Vec<Vec<S>> {
        let min = S::MIN.to_i64();
        let max = S::MAX.to_i64();
        let word = |value: i64| S::try_from_i64(value.clamp(min, max)).unwrap();
        let mid = min / 2 + max / 2;
        let mut out: Vec<Vec<S>> = Vec::new();
        for len in [1_usize, 2, 3, 7, 31, 64] {
            out.push(vec![S::MIN; len]);
            out.push(vec![S::MAX; len]);
            out.push(vec![word(mid); len]);
            out.push(
                (0..len)
                    .map(|i| if i % 2 == 0 { S::MIN } else { S::MAX })
                    .collect(),
            );
            out.push(
                (0..len)
                    .map(|i| word(if i == len / 2 { mid + 1 } else { mid }))
                    .collect(),
            );
            out.push(
                (0..len)
                    .map(|i| if i == len / 3 { S::MAX } else { word(0) })
                    .collect(),
            );
            let step = (max / 64).max(1);
            out.push((0..len).map(|i| word(min + step * i as i64)).collect());
            let mut state = 0x9e37_79b9_u32 ^ len as u32;
            out.push(
                (0..len)
                    .map(|_| {
                        state = lcg32(state);
                        word(min + (i64::from(state) % (max - min + 1).min(i64::from(u32::MAX))))
                    })
                    .collect(),
            );
            // Small deviations around the middle: the centered values stay within a few units
            // whatever the magnitude of the samples.
            out.push(
                (0..len)
                    .map(|i| word(mid + (i as i64 * 5) % 7 - 3))
                    .collect(),
            );
        }
        out
    }

    /// Envelope of the 32-bit personalities: the declared magnitude is the observed one, so a
    /// window is admitted when that magnitude is within the cap and `N * magnitude` fits `i32`.
    fn admitted_32<S: PersonalityWord>(exact: &Oracle, count: usize) -> bool {
        exact.magnitude <= u64::from(personality_magnitude_32::<S>())
            && (exact.magnitude == 0 || count as u64 <= i32::MAX as u64 / exact.magnitude)
    }

    /// The 16-bit block-scaled window: exact sum, and energy and every lag product within their
    /// published error bounds. Returns the checked lag count when admitted.
    fn check_block_16<S: PersonalityWord>(samples: &[S]) -> Option<usize> {
        let exact = oracle(samples);
        let magnitude = u32::try_from(exact.magnitude).unwrap();
        let window = BlockScaled32::<16, NearestTiesAway>::centered_window(samples, magnitude);
        if !admitted_32::<S>(&exact, samples.len()) {
            assert_eq!(window.err(), Some(Error::InvalidConfiguration));
            return None;
        }
        // The scale plan may still refuse an envelope whose products leave no headroom;
        // compare only admitted artifacts.
        let Ok(window) = window else {
            return None;
        };
        let artifact = window.artifact();
        assert_eq!(i128::from(artifact.sum()), exact.sum);
        let energy = artifact.energy();
        let represented = i128::from(energy.significand) << energy.binary_exponent;
        assert_bound_contains(
            (exact.energy - represented).unsigned_abs(),
            energy.absolute_error,
        );
        let mut checked_lags = 0_usize;
        for lag in 1..samples.len() {
            let Ok(result) = window.correlation(positive_lag(lag)) else {
                continue;
            };
            let represented = i128::from(result.centered_product.significand)
                << result.centered_product.binary_exponent;
            assert_bound_contains(
                (lag_product(&exact.centered, lag) - represented).unsigned_abs(),
                result.centered_product.absolute_error,
            );
            checked_lags += 1;
        }
        Some(checked_lags)
    }

    fn check_word<S: PersonalityWord>() {
        let mut admitted = 0_usize;
        let mut checked_lags = 0_usize;
        for samples in windows::<S>() {
            if let Some(lags) = check_block_16(&samples) {
                admitted += 1;
                checked_lags += lags;
            }
        }
        assert!(admitted > 0);
        assert!(checked_lags > 0);
    }

    #[test]
    fn block_16_lag_products_stay_within_their_bounds_at_every_word() {
        check_word::<i8>();
        check_word::<i16>();
        check_word::<i32>();
        check_word::<u8>();
        check_word::<u16>();
        check_word::<u32>();
    }

    #[test]
    fn a_span_proof_predicts_limb_admission_at_each_word() {
        // `(N - 1) * span` must fit the operand: 127 for `i8`, `i32::MAX` for `i32`.
        let plan = LimbExact32::centered_range_plan::<i8>(2, 127).unwrap();
        assert_eq!(plan.maximum_centered_magnitude(), 127);
        assert_eq!(
            LimbExact32::centered_range_plan::<i8>(2, 128),
            Err(Error::PrecisionBudgetExceeded)
        );
        assert_eq!(
            LimbExact32::centered_range_plan::<u8>(1, 256),
            Err(Error::InvalidConfiguration)
        );
        assert!(LimbExact32::centered_range_plan::<i32>(2, 1 << 30).is_ok());
        let samples = [-64_i8, 63];
        assert!(LimbExact32::centered_artifact(&samples[..], 64).is_ok());
    }
}
