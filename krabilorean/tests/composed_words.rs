//! Composed engines (`FeatureBank`, `AdaptiveFeatureBank`, and rolling engines) checked against
//! independent `i128` models across integer and fixed-point sample words, including wraparound,
//! extrema, transactional failure rollback, and descriptor parity.

mod common;

mod feature_bank {

    use super::common::lcg::lcg64;
    use super::common::oracle::q30;

    use std::collections::VecDeque;

    use krabilorean::Error;
    use krabilorean::distribution::{BucketView, Quantile};
    use krabilorean::feature_bank::adaptive::AdaptiveFeatureBank;
    use krabilorean::feature_bank::derived::{TailOutlierThresholds, tail_outlier_counts};
    use krabilorean::feature_bank::distribution::SparseHistogram;
    use krabilorean::feature_bank::periodicity::{
        NoPeriodicity, Periodicity as Periodic, PeriodicityResult, periodicity_word_admits,
    };
    use krabilorean::feature_bank::quantile::{NoQuantiles, Quantiles};
    use krabilorean::feature_bank::runtime::{BankWord, ChannelConfig, FeatureBank};
    use krabilorean::online::{AdaptiveProcessor, Disabled, HigherMoments};
    use krabilorean::policy::Checked;
    use krabilorean::profiles::core_merge_profile;
    use krabilorean::sample::{SampleValue, SampleWord};
    use krabilorean::view::SampleView;

    const CAPACITY: usize = 16;
    const HORIZONS: [usize; 2] = [5, CAPACITY];
    const QUANTILE_BUCKETS: usize = 16;
    const LAG: u8 = 2;
    const MIN_PERIOD: usize = 1;
    const MAX_PERIOD: usize = 7;

    fn word<S: SampleWord>(value: i128) -> S {
        S::try_from_i64(i64::try_from(value).expect("i64")).expect("in the word")
    }

    fn wide<S: SampleWord>(sample: S) -> i128 {
        i128::from(sample.to_i64())
    }

    fn bounds_of<S: SampleWord>() -> (i128, i128) {
        (wide(S::MIN), wide(S::MAX))
    }

    /// Adversarial streams over `[lo, hi]`: constants at both extremes and the middle, alternating
    /// extremes, a ramp, impulses on a flat middle, the `MIN`/`MAX` boundary pairs, and a
    /// pseudo-random walk over the whole range.
    fn streams(lo: i128, hi: i128) -> Vec<(&'static str, Vec<i128>)> {
        let mid = lo + (hi - lo) / 2;
        let span = (hi - lo) as u128 + 1;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let random = (0..90)
            .map(|_| {
                state = lcg64(state);
                lo + (u128::from(state >> 11) % span) as i128
            })
            .collect();
        vec![
            ("constant-min", vec![lo; 40]),
            ("constant-max", vec![hi; 40]),
            ("constant-mid", vec![mid; 40]),
            (
                "alternating-extremes",
                (0..60).map(|i| if i % 2 == 0 { lo } else { hi }).collect(),
            ),
            ("ramp", (0..70).map(|i| lo + (hi - lo) * i / 69).collect()),
            (
                "impulses",
                (0..70)
                    .map(|i| match i % 9 {
                        4 => hi,
                        8 => lo,
                        _ => mid,
                    })
                    .collect(),
            ),
            (
                "boundary",
                (0..64)
                    .map(|i| [lo, lo + 1, hi - 1, hi, lo, hi, lo + 1, hi - 1][i % 8])
                    .collect(),
            ),
            ("random", random),
        ]
    }

    fn suffix(ring: &VecDeque<i128>, horizon: usize) -> Vec<i128> {
        let skip = ring.len().saturating_sub(horizon);
        ring.iter().skip(skip).copied().collect()
    }

    /// Checks each bucket's bounds against `expected_bounds` of its first sample and its count.
    fn check_buckets<S: SampleWord>(
        view: &impl BucketView<u32, S>,
        samples: &[i128],
        key: impl Fn(i128) -> i128,
        expected_bounds: impl Fn(i128) -> (i128, i128),
        context: &str,
    ) {
        assert_eq!(view.samples(), samples.len() as u32, "{context}");
        let mut total = 0;
        for index in 0..view.bucket_slots() {
            let bucket = view.bucket(index).expect("bucket");
            let (lower, upper) = (wide(bucket.values.lower()), wide(bucket.values.upper()));
            let count = samples
                .iter()
                .filter(|&&x| lower <= x && x <= upper)
                .count() as u32;
            assert_eq!(bucket.count, count, "{context} bucket {index}");
            if count > 0 {
                let member = *samples
                    .iter()
                    .find(|&&x| lower <= x && x <= upper)
                    .expect("member");
                assert_eq!(expected_bounds(key(member)), (lower, upper), "{context}");
            }
            total += bucket.count;
        }
        assert_eq!(total, samples.len() as u32, "{context}");
    }

    #[derive(Debug, Eq, PartialEq)]
    enum Periodicity {
        Insufficient,
        ZeroVariance,
        Defined {
            strongest: Option<(u8, i32)>,
            first_local: Option<(u8, i32)>,
            evaluated_lags: u32,
        },
    }

    fn periodicity_model(xs: &[i128]) -> Periodicity {
        let n = xs.len();
        let last = MAX_PERIOD.min(n.saturating_sub(1));
        if MIN_PERIOD > last {
            return Periodicity::Insufficient;
        }
        let sum: i128 = xs.iter().sum();
        let centered: Vec<i128> = xs.iter().map(|x| n as i128 * x - sum).collect();
        let energy: i128 = centered.iter().map(|c| c * c).sum();
        if energy == 0 {
            return Periodicity::ZeroVariance;
        }
        let mut strongest: Option<(u8, i32)> = None;
        let mut first_local = None;
        let mut history: Vec<(u8, i32)> = Vec::new();
        for lag in MIN_PERIOD..=last {
            let product: i128 = (0..n - lag).map(|i| centered[i] * centered[i + lag]).sum();
            let strength = q30(product, energy);
            let lag = lag as u8;
            if strength > 0 && strongest.is_none_or(|(_, best)| strength > best) {
                strongest = Some((lag, strength));
            }
            if first_local.is_none()
                && let [.., (_, left), (middle_lag, middle)] = history[..]
                && middle > left
                && middle > strength
            {
                first_local = Some((middle_lag, middle));
            }
            history.push((lag, strength));
        }
        Periodicity::Defined {
            strongest,
            first_local,
            evaluated_lags: (last + 1 - MIN_PERIOD) as u32,
        }
    }

    fn observed_periodicity(result: PeriodicityResult) -> Periodicity {
        match result {
            PeriodicityResult::InsufficientSamples => Periodicity::Insufficient,
            PeriodicityResult::ZeroVariance => Periodicity::ZeroVariance,
            PeriodicityResult::Defined(features) => Periodicity::Defined {
                strongest: features
                    .strongest_positive
                    .map(|peak| (peak.lag.get(), peak.strength_q30)),
                first_local: features
                    .first_local_maximum
                    .map(|peak| (peak.lag.get(), peak.strength_q30)),
                evaluated_lags: u32::from(features.evaluated_lags.get()),
            },
        }
    }

    /// The bank's periodicity policy for `periodic` or `aperiodic`.
    macro_rules! periodicity_policy {
        (periodic) => {
            Periodic<MIN_PERIOD, MAX_PERIOD>
        };
        (aperiodic) => {
            NoPeriodicity
        };
    }

    /// Checks a periodic frame's cached periodicity against the model. An aperiodic bank's frame has
    /// no periodicity accessor.
    macro_rules! check_periodicity {
        (periodic, $frame:expr, $index:expr, $expected:expr, $context:expr) => {
            let periodicity = $frame.periodicity($index).expect("periodicity");
            assert_eq!(periodicity.age_samples, 0, "{}", $context);
            assert_eq!(
                observed_periodicity(periodicity.value),
                periodicity_model($expected),
                "{}",
                $context
            );
        };
        (aperiodic, $frame:expr, $index:expr, $expected:expr, $context:expr) => {};
    }

    /// Runs every stream through a one-channel bank of the word and checks each frame against the
    /// model. `$shift` makes eight sparse bins over the word; `$periodic` is `periodic` when the word
    /// admits exact periodicity and `aperiodic` otherwise.
    macro_rules! fixed_bank_case {
        ($test:ident, $word:ty, $shift:expr, $periodic:ident) => {
            #[test]
            fn $test() {
                type S = $word;
                const SHIFT: u32 = $shift;
                type Bank<'a> = FeatureBank<
                    'a,
                    krabilorean::profiles::CoreMergeProfile<Checked, S>,
                    SparseHistogram<16, SHIFT, u32, S>,
                    1,
                    CAPACITY,
                    2,
                    2,
                    1,
                    Quantiles<QUANTILE_BUCKETS>,
                    periodicity_policy!($periodic),
                    S,
                >;
                assert_eq!(SHIFT, S::BITS - 3);
                assert_eq!(
                    stringify!($periodic) == "periodic",
                    periodicity_word_admits(S::BITS)
                );
                let (lo, hi) = bounds_of::<S>();
                let mid = lo + (hi - lo) / 2;
                let quarter = (hi - lo) / 4;
                let thresholds = [
                    (lo, lo, hi, hi),
                    (lo + quarter, mid - 1, mid + 1, hi - quarter),
                ];
                for (name, stream) in streams(lo, hi) {
                    for (lower_outlier, lower_tail, upper_tail, upper_outlier) in thresholds {
                        let config = ChannelConfig {
                            channel_id: 7,
                            horizons: HORIZONS,
                            frame_every: core::num::NonZeroU32::MIN,
                            interval_every: const { core::num::NonZeroU32::new(6).unwrap() },
                            rolling_every: core::num::NonZeroU32::MIN,
                            periodicity_every: core::num::NonZeroU32::MIN,
                            rolling_threshold: word::<S>(mid),
                            selected_lags: [LAG],
                            tail_outliers: TailOutlierThresholds::new(
                                word::<S>(lower_outlier),
                                word::<S>(lower_tail),
                                word::<S>(upper_tail),
                                word::<S>(upper_outlier),
                            )
                            .expect("ordered"),
                        };
                        let mut storage = [[S::ZERO; CAPACITY]; 1];
                        let mut bank = Bank::new(
                            &mut storage,
                            [core_merge_profile::<Checked, S>()],
                            SparseHistogram::new(),
                            [config],
                        )
                        .expect("bank");
                        let mut cumulative = Vec::new();
                        let mut ring = VecDeque::new();
                        for &value in &stream {
                            cumulative.push(value);
                            if ring.len() == CAPACITY {
                                ring.pop_front();
                            }
                            ring.push_back(value);
                            let frame = bank
                                .update(0, word::<S>(value))
                                .expect("update")
                                .expect("a frame every sample");
                            let context = format!("{name} after {}", cumulative.len());
                            let sparse_key = |x: i128| (x - lo) >> SHIFT;
                            let sparse_bounds = |key: i128| {
                                let lower = lo + (key << SHIFT);
                                (lower, (lower + (1 << SHIFT) - 1).min(hi))
                            };
                            let rank_key =
                                |x: i128| ((x - lo) * QUANTILE_BUCKETS as i128) >> S::BITS;
                            let rank_bounds = |key: i128| {
                                let width = (1_i128 << S::BITS) / QUANTILE_BUCKETS as i128;
                                (lo + key * width, lo + (key + 1) * width - 1)
                            };
                            check_buckets(
                                &frame.cumulative_distribution(),
                                &cumulative,
                                sparse_key,
                                sparse_bounds,
                                &context,
                            );
                            check_buckets(
                                &frame.cumulative_quantile(),
                                &cumulative,
                                rank_key,
                                rank_bounds,
                                &context,
                            );
                            for (index, horizon) in HORIZONS.into_iter().enumerate() {
                                let expected = suffix(&ring, horizon);
                                let context = format!("{context} horizon {horizon}");
                                let raw = frame.raw_horizon(index).expect("horizon");
                                let actual: Vec<i128> = (0..raw.len())
                                    .map(|i| wide(raw.sample(i).expect("sample")))
                                    .collect();
                                assert_eq!(actual, expected, "{context}");

                                let rolling = frame.rolling_scalars(index).expect("rolling");
                                assert_eq!(rolling.age_samples, 0, "{context}");
                                let scalars = rolling.value.scalars.expect("non-empty");
                                assert_eq!(
                                    scalars.samples.get(),
                                    expected.len() as u32,
                                    "{context}"
                                );
                                let sum: i128 = scalars.sum.into();
                                let squares: u128 = scalars.sum_of_squares.into();
                                assert_eq!(sum, expected.iter().sum::<i128>(), "{context}");
                                assert_eq!(
                                    squares,
                                    expected.iter().map(|x| (x * x) as u128).sum::<u128>(),
                                    "{context}"
                                );
                                let extrema = scalars.extrema;
                                assert_eq!(
                                    (wide(extrema.minimum), wide(extrema.maximum)),
                                    (
                                        *expected.iter().min().expect("min"),
                                        *expected.iter().max().expect("max")
                                    ),
                                    "{context}"
                                );
                                let pairs = expected.len().saturating_sub(usize::from(LAG));
                                assert_eq!(rolling.value.lags[0].pairs, pairs as u32, "{context}");

                                let distribution =
                                    frame.rolling_distribution(index).expect("distribution");
                                check_buckets(
                                    &distribution,
                                    &expected,
                                    sparse_key,
                                    sparse_bounds,
                                    &context,
                                );
                                let mut keys: Vec<i128> =
                                    expected.iter().map(|&x| sparse_key(x)).collect();
                                keys.sort_unstable();
                                keys.dedup();
                                assert_eq!(distribution.bucket_slots(), keys.len(), "{context}");

                                let counts = tail_outlier_counts(
                                    &distribution,
                                    frame.tail_outlier_thresholds(),
                                )
                                .expect("reconciles");
                                let exact = |predicate: &dyn Fn(i128) -> bool| {
                                    expected.iter().filter(|&&x| predicate(x)).count() as u32
                                };
                                for (bounds, count) in [
                                    (counts.lower_tail, exact(&|x| x <= lower_tail)),
                                    (counts.upper_tail, exact(&|x| x >= upper_tail)),
                                    (counts.lower_outliers, exact(&|x| x < lower_outlier)),
                                    (counts.upper_outliers, exact(&|x| x > upper_outlier)),
                                ] {
                                    assert!(
                                        bounds.minimum <= count && count <= bounds.maximum,
                                        "{context}: {count} outside {bounds:?}"
                                    );
                                }

                                let quantile = frame.rolling_quantile(index).expect("quantile");
                                check_buckets(
                                    &quantile,
                                    &expected,
                                    rank_key,
                                    rank_bounds,
                                    &context,
                                );
                                let estimate = quantile
                                    .estimate(Quantile::new(1, 2).expect("median"))
                                    .expect("reconciles")
                                    .expect("non-empty");
                                let mut sorted = expected.clone();
                                sorted.sort_unstable();
                                let expected_rank = (expected.len() - 1) / 2;
                                assert_eq!(estimate.rank as usize, expected_rank, "{context}");
                                let at_rank = sorted[expected_rank];
                                assert_eq!(
                                    (wide(estimate.values.lower()), wide(estimate.values.upper())),
                                    rank_bounds(rank_key(at_rank)),
                                    "{context}"
                                );

                                check_periodicity!($periodic, frame, index, &expected, context);
                            }
                        }
                    }
                }
            }
        };
    }

    fixed_bank_case!(fixed_bank_i8_matches_the_model, i8, 5, periodic);
    fixed_bank_case!(fixed_bank_u8_matches_the_model, u8, 5, periodic);
    fixed_bank_case!(fixed_bank_u16_matches_the_model, u16, 13, periodic);
    fixed_bank_case!(fixed_bank_i32_matches_the_model, i32, 29, aperiodic);
    fixed_bank_case!(fixed_bank_i16_matches_the_model, i16, 13, periodic);
    fixed_bank_case!(fixed_bank_u32_matches_the_model, u32, 29, aperiodic);

    fn view_samples<S: SampleWord>(view: &impl SampleView<S>) -> Vec<Option<S>> {
        (0..view.len()).map(|i| view.sample(i)).collect()
    }

    /// Every accessor of two frames agrees.
    macro_rules! assert_same_frame {
        ($frame:expr, $control:expr) => {{
            let (frame, control) = (&$frame, &$control);
            assert_eq!(frame.header(), control.header());
            assert_eq!(frame.intervals().status(), control.intervals().status());
            assert_eq!(
                frame.cumulative_distribution(),
                control.cumulative_distribution()
            );
            assert_eq!(
                frame.active_interval_distribution(),
                control.active_interval_distribution()
            );
            assert_eq!(frame.cumulative_quantile(), control.cumulative_quantile());
            assert_eq!(
                frame.tail_outlier_thresholds(),
                control.tail_outlier_thresholds()
            );
            for index in 0..HORIZONS.len() {
                assert_eq!(
                    view_samples(&frame.raw_horizon(index).expect("horizon")),
                    view_samples(&control.raw_horizon(index).expect("horizon")),
                    "horizon {index}"
                );
                assert_eq!(
                    frame.rolling_scalars(index),
                    control.rolling_scalars(index),
                    "horizon {index}"
                );
                assert_eq!(
                    frame.rolling_distribution(index),
                    control.rolling_distribution(index),
                    "horizon {index}"
                );
                assert_eq!(
                    frame.rolling_quantile(index),
                    control.rolling_quantile(index),
                    "horizon {index}"
                );
            }
        }};
    }

    /// A full sparse distribution and an unknown channel reject the update and leave the bank equal
    /// to a control bank that never saw the rejected sample.
    macro_rules! fixed_bank_failure_case {
        ($test:ident, $word:ty, $shift:expr) => {
            #[test]
            fn $test() {
                type S = $word;
                type Bank<'a> = FeatureBank<
                    'a,
                    krabilorean::profiles::CoreMergeProfile<Checked, S>,
                    SparseHistogram<2, { $shift }, u32, S>,
                    2,
                    CAPACITY,
                    2,
                    2,
                    1,
                    Quantiles<QUANTILE_BUCKETS>,
                    NoPeriodicity,
                    S,
                >;
                let (lo, hi) = bounds_of::<S>();
                let config = |channel_id| ChannelConfig {
                    channel_id,
                    horizons: HORIZONS,
                    frame_every: core::num::NonZeroU32::MIN,
                    interval_every: const { core::num::NonZeroU32::new(4).unwrap() },
                    rolling_every: core::num::NonZeroU32::MIN,
                    periodicity_every: core::num::NonZeroU32::MIN,
                    rolling_threshold: S::ZERO,
                    selected_lags: [LAG],
                    tail_outliers: TailOutlierThresholds::new(S::MIN, S::MIN, S::MAX, S::MAX)
                        .expect("ordered"),
                };
                let mut storage = [[S::ZERO; CAPACITY]; 2];
                let mut control_storage = [[S::ZERO; CAPACITY]; 2];
                {
                    let mut bank = Bank::new(
                        &mut storage,
                        [core_merge_profile::<Checked, S>(); 2],
                        SparseHistogram::new(),
                        [config(1), config(2)],
                    )
                    .expect("bank");
                    let mut control = Bank::new(
                        &mut control_storage,
                        [core_merge_profile::<Checked, S>(); 2],
                        SparseHistogram::new(),
                        [config(1), config(2)],
                    )
                    .expect("bank");
                    // Two occupied bins at the extremes fill both slots.
                    for value in [lo, hi, lo, hi, hi] {
                        let _ = bank.update(0, word::<S>(value)).expect("update");
                        let _ = control.update(0, word::<S>(value)).expect("update");
                    }
                    let middle = word::<S>(lo + (hi - lo) / 2);
                    assert_eq!(bank.update(0, middle).err(), Some(Error::CapacityExceeded));
                    assert_eq!(
                        bank.update(2, S::MAX).err(),
                        Some(Error::InvalidConfiguration)
                    );
                    assert_eq!(bank.revision(), control.revision());
                    assert_eq!(bank.channel_status(0), control.channel_status(0));
                    let frame = bank.update(0, S::MAX).expect("update").expect("frame");
                    let control_frame = control.update(0, S::MAX).expect("update").expect("frame");
                    assert_same_frame!(frame, control_frame);
                }
                assert_eq!(storage, control_storage);
            }
        };
    }

    fixed_bank_failure_case!(fixed_bank_i8_failure_preserves_state, i8, 6);
    fixed_bank_failure_case!(fixed_bank_i32_failure_preserves_state, i32, 30);
    fixed_bank_failure_case!(fixed_bank_u16_failure_preserves_state, u16, 14);
    fixed_bank_failure_case!(fixed_bank_u8_failure_preserves_state, u8, 6);
    fixed_bank_failure_case!(fixed_bank_i16_failure_preserves_state, i16, 14);
    fixed_bank_failure_case!(fixed_bank_u32_failure_preserves_state, u32, 30);

    #[test]
    fn sparse_and_rank_policies_build_at_their_widest_admitted_parameters() {
        let _ = SparseHistogram::<4, 7, u32, i8>::new();
        let _ = krabilorean::feature_bank::quantile::QuantileSketch::<256, u32, u8>::new();
    }

    /// The bank configurations the `compile_fail` doctests refuse at `i32`, at the words they admit.
    #[test]
    fn refused_configurations_compile_at_admitted_words() {
        fn bank_word<S: BankWord>() {}
        bank_word::<i8>();
        bank_word::<u32>();
        let _ = core::mem::size_of::<
            krabilorean::feature_bank::diagnostic::DiagnosticCache<16, 8, 1, u8, u16>,
        >();
        let one = core::num::NonZeroU32::MIN;
        let config = ChannelConfig {
            channel_id: 1,
            horizons: [8],
            frame_every: one,
            interval_every: one,
            rolling_every: one,
            periodicity_every: one,
            rolling_threshold: 0_u16,
            selected_lags: [],
            tail_outliers: TailOutlierThresholds::new(0, 1, 2, 3).expect("ordered"),
        };
        let mut storage = [[0_u16; 8]; 1];
        assert!(
            FeatureBank::<_, _, 1, 8, 1, 1, 0, NoQuantiles, Periodic<1, 4>, u16>::new(
                &mut storage,
                [core_merge_profile::<Checked, u16>()],
                krabilorean::feature_bank::distribution::NoDistribution::<u32>::new(),
                [config],
            )
            .is_ok()
        );
    }

    /// An adaptive bank of higher moments with a `u8` counter: every frame matches the exact sums, the
    /// 256th sample overflows the counter, and that failure and an unknown channel leave the bank
    /// unchanged.
    macro_rules! adaptive_bank_case {
        ($test:ident, $word:ty) => {
            #[test]
            fn $test() {
                type S = $word;
                type Profile = AdaptiveProcessor<
                    S,
                    Disabled,
                    HigherMoments<Checked, u8, S>,
                    Disabled,
                    Disabled,
                    Disabled,
                    Disabled,
                    Disabled,
                    Disabled,
                >;
                let profile = Profile::new(
                    Disabled,
                    HigherMoments::new(),
                    Disabled,
                    Disabled,
                    Disabled,
                    Disabled,
                    Disabled,
                    Disabled,
                );
                let (lo, hi) = bounds_of::<S>();
                for (name, stream) in streams(lo, hi) {
                    let mut bank = AdaptiveFeatureBank::<Profile, 2, S>::new([profile; 2], [3, 4]);
                    let mut seen: Vec<i128> = Vec::new();
                    for &value in stream.iter().cycle().take(255) {
                        bank.update(1, word::<S>(value)).expect("update");
                        seen.push(value);
                        let frame = bank.frame(1).expect("frame");
                        let moments = frame.features.higher_moments.expect("non-empty");
                        assert_eq!(frame.channel_id, 4);
                        assert_eq!(frame.samples_seen, seen.len() as u64);
                        assert_eq!(
                            u64::from(moments.samples.get()),
                            seen.len() as u64,
                            "{name}"
                        );
                        assert_eq!(i128::from(moments.sum), seen.iter().sum::<i128>(), "{name}");
                        let squares: u128 = moments.sum_of_squares.into();
                        assert_eq!(
                            squares,
                            seen.iter().map(|x| (x * x) as u128).sum::<u128>(),
                            "{name}"
                        );
                    }
                    let full = bank;
                    assert_eq!(bank.update(1, S::MAX), Err(Error::Overflow), "{name}");
                    assert_eq!(bank, full, "{name}");
                    assert_eq!(
                        bank.update(2, S::MIN),
                        Err(Error::InvalidConfiguration),
                        "{name}"
                    );
                    assert_eq!(bank, full, "{name}");
                    assert_eq!(bank.frame(0).expect("frame").samples_seen, 0);
                }
            }
        };
    }

    adaptive_bank_case!(adaptive_bank_i8_matches_the_model, i8);
    adaptive_bank_case!(adaptive_bank_i32_matches_the_model, i32);
    adaptive_bank_case!(adaptive_bank_u16_matches_the_model, u16);
    adaptive_bank_case!(adaptive_bank_u8_matches_the_model, u8);
    adaptive_bank_case!(adaptive_bank_i16_matches_the_model, i16);
    adaptive_bank_case!(adaptive_bank_u32_matches_the_model, u32);
}

mod rolling {

    use super::common::lcg::lcg64;
    use super::common::oracle::{linear_bin, q30};

    use std::collections::VecDeque;

    use const_fixed::types::extra::{U8, U16, U24};
    use const_fixed::{FixedI16, FixedI32, FixedU32};
    use krabilorean::distribution::{BucketView, ExactDistributionQueries};
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::metadata::{ROLLING_WINDOW, Representation};
    use krabilorean::online::{ExactCategoricalSnapshot, RunningMoments};
    use krabilorean::policy::Checked;
    use krabilorean::rolling::distribution::Distribution;
    use krabilorean::rolling::{
        DeferredRolling, DeferredWorkspace, EagerRolling, HorizonResult, LagAutocorrelation,
        MAX_PROVEN_ROLLING_SAMPLES, RollingProductSum, RollingProfile, RollingScalars,
        categorical_rolling_profile, linear_rolling_profile, power_of_two_rolling_profile,
        rolling_window_descriptor, scalar_rolling_profile,
    };
    use krabilorean::sample::{SampleWord, WindowWord};
    use krabilorean::view::SampleView;
    use krabilorean::{Error, Quality};

    const CAPACITY: usize = MAX_PROVEN_ROLLING_SAMPLES;
    const HORIZONS: [usize; 4] = [1, 2, 37, CAPACITY];
    const LAGS: [u8; 4] = [0, 1, 5, 200];
    const BINS: usize = 5;
    const POWER_BUCKETS: usize = 8;
    const CATEGORIES: usize = 4;

    fn value<S: SampleWord>(raw: i128) -> S {
        S::try_from_i64(i64::try_from(raw).expect("i64")).expect("in the word")
    }
    fn raw<S: SampleWord>(sample: S) -> i128 {
        i128::from(sample.to_i64())
    }

    // ---------------------------------------------------------------- the model

    fn check_scalars<S: WindowWord>(
        actual: Option<&RollingScalars<S>>,
        suffix: &[i128],
        threshold: i128,
    ) where
        S::Sum: Into<i128>,
        S::SquareSum: Into<u128>,
    {
        if suffix.is_empty() {
            assert_eq!(actual, None);
            return;
        }
        let actual = actual.expect("non-empty");
        let n = suffix.len() as i128;
        assert_eq!(i128::from(actual.samples.get()), n);
        assert_eq!(actual.quality, Quality::Complete);
        assert_eq!(raw(actual.crossings.threshold), threshold);
        assert_eq!(raw(actual.runs.threshold), threshold);
        let extrema = actual.extrema;
        assert_eq!(
            (raw(extrema.minimum), raw(extrema.maximum)),
            (
                *suffix.iter().min().expect("non-empty"),
                *suffix.iter().max().expect("non-empty")
            )
        );
        let sum: i128 = suffix.iter().sum();
        let squares: i128 = suffix.iter().map(|x| x * x).sum();
        assert_eq!(actual.sum.into(), sum);
        assert_eq!(
            i128::try_from(actual.sum_of_squares.into()).expect("i128"),
            squares
        );
        let mut moments = RunningMoments::<Checked, u32, S>::new();
        for &x in suffix {
            moments.update(value::<S>(x)).expect("update");
        }
        assert_eq!(
            Some(actual.mean),
            moments.snapshot().expect("samples").mean()
        );
        let variance = actual.population_variance;
        assert_eq!(
            i128::try_from(variance.numerator.into()).expect("i128"),
            n * squares - sum * sum
        );
        assert_eq!(i128::from(variance.denominator.get()), n * n);

        let absolute: i128 = suffix.windows(2).map(|w| (w[1] - w[0]).abs()).sum();
        assert_eq!(i128::from(actual.differences.differences), n - 1);
        assert_eq!(i128::from(actual.differences.absolute_sum), absolute);
        match actual.differences.mean_absolute {
            None => assert_eq!(n, 1),
            Some(ratio) => assert_eq!(
                (
                    i128::from(ratio.numerator),
                    i128::from(ratio.denominator.get())
                ),
                (absolute, n - 1)
            ),
        }

        let (mut rising, mut falling) = (0, 0);
        for pair in suffix.windows(2) {
            match (pair[0] >= threshold, pair[1] >= threshold) {
                (false, true) => rising += 1,
                (true, false) => falling += 1,
                _ => {}
            }
        }
        assert_eq!(
            (
                actual.crossings.crossings,
                actual.crossings.rising,
                actual.crossings.falling
            ),
            (rising + falling, rising, falling)
        );
        let prefix = suffix.iter().take_while(|&&x| x > threshold).count() as u32;
        let trailing = suffix.iter().rev().take_while(|&&x| x > threshold).count() as u32;
        let mut longest = 0;
        let mut run = 0;
        for &x in suffix {
            run = if x > threshold { run + 1 } else { 0 };
            longest = longest.max(run);
        }
        assert_eq!(
            (actual.runs.prefix, actual.runs.suffix, actual.runs.longest),
            (prefix, trailing, longest)
        );

        match actual.trend {
            None => assert_eq!(n, 1),
            Some(trend) => {
                let indices: i128 = (0..n).sum();
                let index_squares: i128 = (0..n).map(|i| i * i).sum();
                let weighted: i128 = suffix.iter().zip(0..).map(|(x, i)| i * x).sum();
                let denominator = n * index_squares - indices * indices;
                assert_eq!(i128::from(trend.slope.denominator.get()), denominator);
                assert_eq!(i128::from(trend.intercept.denominator.get()), denominator);
                assert_eq!(
                    i128::from(trend.slope.numerator),
                    n * weighted - indices * sum
                );
                assert_eq!(
                    i128::from(trend.intercept.numerator),
                    sum * index_squares - indices * weighted
                );
            }
        }
    }

    fn check_lags<S: WindowWord>(actual: &[krabilorean::rolling::SelectedLag<S>], suffix: &[i128])
    where
        RollingProductSum<S>: Into<i128>,
    {
        let n = suffix.len() as i128;
        let sum: i128 = suffix.iter().sum();
        let centered: Vec<i128> = suffix.iter().map(|x| n * x - sum).collect();
        let energy: i128 = centered.iter().map(|c| c * c).sum();
        assert_eq!(actual.len(), LAGS.len());
        for (lag, selected) in LAGS.iter().copied().zip(actual) {
            assert_eq!(selected.lag, lag);
            let lag = usize::from(lag);
            if lag >= suffix.len() {
                assert_eq!(selected.pairs, 0);
                assert_eq!(selected.covariance, None);
                assert_eq!(
                    selected.autocorrelation,
                    LagAutocorrelation::InsufficientPairs
                );
                assert_eq!(selected.centered_product_sum.into(), 0);
                continue;
            }
            let pairs = suffix.len() - lag;
            let numerator: i128 = (0..pairs).map(|i| centered[i] * centered[i + lag]).sum();
            assert_eq!(selected.pairs as usize, pairs);
            assert_eq!(selected.centered_product_sum.into(), numerator);
            let covariance = selected.covariance.expect("a pair exists");
            assert_eq!(covariance.numerator.into(), numerator);
            assert_eq!(
                i128::from(covariance.denominator.get()),
                n * n * pairs as i128
            );
            if energy == 0 {
                assert_eq!(selected.autocorrelation, LagAutocorrelation::ZeroVariance);
            } else {
                assert_eq!(
                    selected.autocorrelation,
                    LagAutocorrelation::Defined {
                        value_q30: q30(numerator, energy),
                        quality: Quality::Approximate,
                    }
                );
            }
        }
    }

    /// Every bucket counts exactly the samples inside its bounds; the buckets are ordered, disjoint
    /// and cover every sample.
    fn check_buckets<S: SampleWord, B: BucketView<u32, S> + ?Sized>(view: &B, suffix: &[i128]) {
        assert_eq!(view.samples() as usize, suffix.len());
        let mut covered = 0;
        let mut previous_upper: Option<i128> = None;
        for index in 0..view.bucket_slots() {
            let Some(bucket) = view.bucket(index) else {
                continue;
            };
            let (lower, upper) = (raw(bucket.values.lower()), raw(bucket.values.upper()));
            assert!(lower <= upper);
            if let Some(previous) = previous_upper {
                assert!(previous < lower, "buckets overlap or are out of order");
            }
            previous_upper = Some(upper);
            let inside = suffix.iter().filter(|&&x| lower <= x && x <= upper).count();
            assert_eq!(
                bucket.count as usize, inside,
                "bucket {index} [{lower}, {upper}]"
            );
            covered += inside;
        }
        assert_eq!(covered, suffix.len());
    }

    // ---------------------------------------------------------------- the engines

    fn suffix_of(model: &VecDeque<i128>, horizon: usize) -> Vec<i128> {
        model
            .iter()
            .skip(model.len().saturating_sub(horizon))
            .copied()
            .collect()
    }

    fn collect<S: SampleWord, V: SampleView<S> + ?Sized>(view: &V) -> Vec<i128> {
        (0..view.len())
            .map(|index| raw(view.sample(index).expect("production view")))
            .collect()
    }

    /// Drives a deferred and an eager engine with the same profile and checks every horizon of both
    /// after every update. `distribution` checks the selected distribution's snapshot.
    fn drive<S: WindowWord, D: Distribution<S>>(
        profile: RollingProfile<D, 4, S>,
        stream: &[i128],
        threshold: i128,
        distribution: impl Fn(&HorizonResult<'_, D, 4, S>, &[i128]),
    ) where
        S::Sum: Into<i128>,
        S::SquareSum: Into<u128>,
        RollingProductSum<S>: Into<i128>,
    {
        let mut deferred_ring = [S::ZERO; CAPACITY];
        let mut eager_ring = [S::ZERO; CAPACITY];
        let mut deferred = DeferredRolling::<_, _, _, _, Checked, u64, _>::new(
            &mut deferred_ring,
            HORIZONS,
            profile,
        )
        .expect("deferred");
        let mut eager =
            EagerRolling::<_, _, _, _, Checked, u64, _>::new(&mut eager_ring, HORIZONS, profile)
                .expect("eager");
        let mut workspace = DeferredWorkspace::new(&profile);
        let mut model = VecDeque::new();
        for &x in stream {
            deferred.update(value(x)).expect("deferred update");
            eager.update(value(x)).expect("eager update");
            model.push_back(x);
            if model.len() > CAPACITY {
                model.pop_front();
            }
            let snapshot = eager.snapshot();
            let raw_views = deferred.snapshot();
            for (horizon, length) in HORIZONS.into_iter().enumerate() {
                let suffix = suffix_of(&model, length);
                assert_eq!(
                    collect(&snapshot.horizon_view(horizon).expect("eager view")),
                    suffix
                );
                assert_eq!(
                    collect(&raw_views.horizon_view(horizon).expect("deferred view")),
                    suffix
                );
                let cached = snapshot.horizon(horizon).expect("cached");
                let evaluated = deferred
                    .evaluate(horizon, &mut workspace)
                    .expect("deferred evaluation");
                assert_eq!(cached.scalars, evaluated.scalars, "the engines agree");
                assert_eq!(cached.lags, evaluated.lags, "the engines agree");
                check_scalars(cached.scalars.as_ref(), &suffix, threshold);
                check_lags(cached.lags, &suffix);
                distribution(&cached, &suffix);
                distribution(&evaluated, &suffix);
            }
        }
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

    /// Adversarial streams: extremes, full-capacity full-swing alternation, a ramp, an impulse,
    /// threshold ties, a regime change and random streams, each running past the ring capacity.
    fn cases(lo: i128, hi: i128, threshold: i128) -> Vec<Vec<i128>> {
        let over = CAPACITY + 40;
        vec![
            vec![hi; over],
            vec![lo; over],
            (0..over)
                .map(|i| if i % 2 == 0 { lo } else { hi })
                .collect(),
            (0..over as i128)
                .map(|i| lo + (hi - lo) * (i % CAPACITY as i128) / (CAPACITY as i128 - 1))
                .collect(),
            (0..61)
                .map(|i| if i == 30 { hi } else { threshold })
                .collect(),
            (0..80)
                .map(|i| match i % 4 {
                    0 => threshold,
                    1 => (threshold + 1).min(hi),
                    2 => threshold,
                    _ => (threshold - 1).max(lo),
                })
                .collect(),
            (0..over)
                .map(|i| {
                    if i < over / 2 {
                        lo + (i as i128 % 3)
                    } else {
                        hi - (i as i128 % 3)
                    }
                })
                .collect(),
            stream(lo, hi, over + 23, 7),
            stream(lo, hi, 90, 19),
        ]
    }

    fn scalar_and_linear<S: WindowWord>()
    where
        S::Sum: Into<i128>,
        S::SquareSum: Into<u128>,
        RollingProductSum<S>: Into<i128>,
    {
        let (lo, hi) = (raw(S::MIN), raw(S::MAX));
        let quarter = (hi - lo) / 4;
        let (lower, upper) = (lo + quarter, hi - quarter);
        for threshold in [lo + (hi - lo) / 2, lo, hi] {
            for samples in cases(lo, hi, threshold) {
                let scalar = scalar_rolling_profile(value::<S>(threshold), LAGS).expect("scalar");
                drive(scalar, &samples, threshold, |_, _| {});

                let bounds =
                    HistogramBounds::new(value::<S>(lower), value::<S>(upper)).expect("bounds");
                let linear =
                    linear_rolling_profile::<BINS, 4, u32, S>(value(threshold), bounds, LAGS)
                        .expect("linear");
                drive(linear, &samples, threshold, |result, suffix| {
                    let histogram = &result.distribution;
                    let mut counts = [0_u32; BINS];
                    let (mut below, mut above) = (0, 0);
                    for &x in suffix {
                        if x < lower {
                            below += 1;
                        } else if x > upper {
                            above += 1;
                        } else {
                            counts[linear_bin(x, lower, upper, BINS)] += 1;
                        }
                    }
                    assert_eq!(histogram.counts, &counts[..]);
                    assert_eq!((histogram.below, histogram.above), (below, above));
                    check_buckets(histogram, suffix);
                });
            }
        }
    }

    fn power_of_two<S: WindowWord>()
    where
        S::Sum: Into<i128>,
        S::SquareSum: Into<u128>,
        RollingProductSum<S>: Into<i128>,
    {
        let (lo, hi) = (raw(S::MIN), raw(S::MAX));
        let threshold = lo + (hi - lo) / 2;
        for samples in cases(lo, hi, threshold) {
            let profile =
                power_of_two_rolling_profile::<POWER_BUCKETS, 4, u32, S>(value(threshold), LAGS)
                    .expect("power of two");
            drive(profile, &samples, threshold, |result, suffix| {
                check_buckets(&result.distribution, suffix);
            });
        }
    }

    fn categorical<S: WindowWord>()
    where
        S::Sum: Into<i128>,
        S::SquareSum: Into<u128>,
        RollingProductSum<S>: Into<i128>,
    {
        let (lo, hi) = (raw(S::MIN), raw(S::MAX));
        let middle = lo + (hi - lo) / 2;
        let keys = [lo, middle, middle + 1, hi];
        for seed in [3, 11] {
            let samples: Vec<i128> = stream(0, 3, CAPACITY + 31, seed)
                .into_iter()
                .map(|index| keys[index as usize])
                .collect();
            let profile = categorical_rolling_profile::<CATEGORIES, 4, u32, S>(value(middle), LAGS)
                .expect("categorical");
            drive(profile, &samples, middle, |result, suffix| {
                let snapshot: &ExactCategoricalSnapshot<'_, u32, S> = &result.distribution;
                let mut expected: Vec<(i128, u32)> = Vec::new();
                for &key in &keys {
                    let count = suffix.iter().filter(|&&x| x == key).count() as u32;
                    if count > 0 {
                        expected.push((key, count));
                    }
                }
                let actual: Vec<(i128, u32)> = (0..snapshot.occupied)
                    .map(|index| {
                        let category = snapshot.category(index).expect("occupied");
                        (raw(category.value), category.count.get())
                    })
                    .collect();
                assert_eq!(actual, expected);
                check_buckets(snapshot, suffix);
            });
        }
    }

    fn every_case<S: WindowWord>()
    where
        S::Sum: Into<i128>,
        S::SquareSum: Into<u128>,
        RollingProductSum<S>: Into<i128>,
    {
        scalar_and_linear::<S>();
        power_of_two::<S>();
        categorical::<S>();
    }

    #[test]
    fn i8_against_the_model() {
        every_case::<i8>();
    }

    #[test]
    fn i16_against_the_model() {
        every_case::<i16>();
    }

    #[test]
    fn i32_against_the_model() {
        every_case::<i32>();
    }

    #[test]
    fn u32_against_the_model() {
        every_case::<u32>();
    }

    #[test]
    fn narrow_unsigned_against_the_model() {
        every_case::<u8>();
        every_case::<u16>();
    }

    #[test]
    fn fixed_point_against_the_model() {
        every_case::<FixedI32<U16>>();
        every_case::<FixedU32<U24>>();
        every_case::<FixedI16<U8>>();
    }

    /// A fixed-point word gives exactly the integer word's result for the same raw bits.
    #[test]
    fn fixed_point_is_raw_bit_identical() {
        let bits: Vec<i32> = stream(i128::from(i32::MIN), i128::from(i32::MAX), 300, 23)
            .into_iter()
            .map(|x| i32::try_from(x).expect("i32"))
            .collect();
        let integer = scalar_rolling_profile(-5_i32, LAGS).expect("valid");
        let fixed = scalar_rolling_profile(FixedI32::<U16>::from_bits(-5), LAGS).expect("valid");
        let mut left_ring = [0_i32; CAPACITY];
        let mut right_ring = [FixedI32::<U16>::from_bits(0); CAPACITY];
        let mut left =
            EagerRolling::<_, _, _, _, Checked, u64, _>::new(&mut left_ring, HORIZONS, integer)
                .expect("valid");
        let mut right =
            EagerRolling::<_, _, _, _, Checked, u64, _>::new(&mut right_ring, HORIZONS, fixed)
                .expect("valid");
        for &b in &bits {
            left.update(b).expect("update");
            right.update(FixedI32::from_bits(b)).expect("update");
        }
        for horizon in 0..HORIZONS.len() {
            let a = left.snapshot().horizon(horizon).expect("cached");
            let b = right.snapshot().horizon(horizon).expect("cached");
            let a_sc = a.scalars.expect("non-empty");
            let b_sc = b.scalars.expect("non-empty");
            assert_eq!(a_sc.sum, b_sc.sum);
            assert_eq!(a_sc.sum_of_squares, b_sc.sum_of_squares);
            assert_eq!(a_sc.population_variance, b_sc.population_variance);
            assert_eq!(a_sc.trend, b_sc.trend);
            assert_eq!(a_sc.crossings.crossings, b_sc.crossings.crossings);
            for (x, y) in a.lags.iter().zip(b.lags) {
                assert_eq!(x.centered_product_sum, y.centered_product_sum);
                assert_eq!(x.autocorrelation, y.autocorrelation);
            }
        }
    }

    // ---------------------------------------------------------------- transactions

    type TwoCategoryEager<'a, S> = EagerRolling<
        'a,
        8,
        2,
        krabilorean::rolling::distribution::RollingExactCategorical<2, u32, S>,
        2,
        Checked,
        u64,
        S,
    >;

    /// Everything observable about two eager engines' committed state agrees.
    fn assert_same_eager<S: WindowWord>(
        engine: &TwoCategoryEager<'_, S>,
        control: &TwoCategoryEager<'_, S>,
        context: &str,
    ) {
        assert_eq!(engine.status(), control.status(), "{context}");
        assert_eq!(engine.horizons(), control.horizons(), "{context}");
        let (snapshot, expected) = (engine.snapshot(), control.snapshot());
        for horizon in 0..2 {
            assert_eq!(
                collect(&snapshot.horizon_view(horizon).expect("view")),
                collect(&expected.horizon_view(horizon).expect("view")),
                "{context}: horizon {horizon}"
            );
            assert_eq!(
                snapshot.horizon(horizon),
                expected.horizon(horizon),
                "{context}: horizon {horizon}"
            );
        }
    }

    fn transactions<S: WindowWord>(a: S, b: S, c: S) {
        // Two categories: a third distinct value in a horizon is rejected at every word.
        let profile = categorical_rolling_profile::<2, 2, u32, S>(b, [0, 1]).expect("valid");
        let mut ring = [S::ZERO; 8];
        let mut control_ring = [S::ZERO; 8];
        let mut eager: TwoCategoryEager<'_, S> =
            EagerRolling::new(&mut ring, [2, 8], profile).expect("valid");
        let mut control: TwoCategoryEager<'_, S> =
            EagerRolling::new(&mut control_ring, [2, 8], profile).expect("valid");
        for sample in [a, b, a] {
            eager.update(sample).expect("two categories");
            control.update(sample).expect("two categories");
        }
        assert_eq!(eager.update(c), Err(Error::CapacityExceeded));
        assert_same_eager(&eager, &control, "a rejected update changes nothing");
        // Widening the short horizon to cover the older values is accepted; the eager engine
        // re-evaluates and commits atomically.
        assert_eq!(eager.reconfigure([3, 8]).map(|r| r.changed), Ok(true));
        assert_eq!(control.reconfigure([3, 8]).map(|r| r.changed), Ok(true));
        assert_eq!(eager.reconfigure([0, 8]), Err(Error::InvalidConfiguration));
        assert_eq!(eager.reconfigure([8, 3]), Err(Error::InvalidConfiguration));
        assert_same_eager(
            &eager,
            &control,
            "a rejected reconfiguration changes nothing",
        );
        assert_eq!(
            ring, control_ring,
            "the rejected calls leave the ring as it was"
        );

        // A deferred engine accepts the sample; evaluating an over-full horizon fails and leaves the
        // caller workspace as it was.
        let mut deferred_ring = [S::ZERO; 8];
        let mut deferred = DeferredRolling::<_, _, _, _, Checked, u64, _>::new(
            &mut deferred_ring,
            [2, 8],
            profile,
        )
        .expect("valid");
        let mut workspace = DeferredWorkspace::new(&profile);
        for sample in [a, b, a] {
            deferred.update(sample).expect("constant work");
        }
        deferred
            .evaluate(1, &mut workspace)
            .expect("two categories");
        let before = workspace.clone();
        deferred
            .update(c)
            .expect("deferred ingestion does not evaluate");
        assert_eq!(
            deferred.evaluate(1, &mut workspace).map(|_| ()),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(workspace, before);
        let status = deferred.status();
        assert_eq!(
            deferred.reconfigure([3, 2]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(deferred.status(), status);
    }

    #[test]
    fn checked_failures_are_transactional_at_every_word() {
        transactions::<i8>(i8::MIN, 0, i8::MAX);
        transactions::<i16>(i16::MIN, 0, i16::MAX);
        transactions::<i32>(i32::MIN, 0, i32::MAX);
        transactions::<u8>(0, 1, u8::MAX);
        transactions::<u16>(0, 1, u16::MAX);
        transactions::<u32>(0, 1, u32::MAX);
        transactions::<FixedI32<U16>>(
            FixedI32::from_bits(i32::MIN),
            FixedI32::from_bits(0),
            FixedI32::from_bits(i32::MAX),
        );
    }

    #[test]
    fn configuration_errors_at_every_width() {
        assert_eq!(
            scalar_rolling_profile(0_u32, [2, 1]).map(|_| ()),
            Err(Error::InvalidConfiguration)
        );
        let profile = scalar_rolling_profile(0_i32, [8]).expect("valid");
        let mut ring = [0_i32; 8];
        // A lag must be shorter than the ring.
        assert_eq!(
            DeferredRolling::<_, _, _, _, Checked, u64, _>::new(&mut ring, [8], profile)
                .map(|_| ()),
            Err(Error::InvalidConfiguration)
        );
    }

    // ---------------------------------------------------------------- metadata and resources

    #[test]
    fn descriptors_carry_the_word() {
        assert_eq!(rolling_window_descriptor::<i16>(), ROLLING_WINDOW);
        assert_eq!(
            ROLLING_WINDOW.id,
            "org.krabilorean/rolling/shared-ring-i16-exact/v1"
        );
        assert_eq!(
            rolling_window_descriptor::<i32>().id,
            "org.krabilorean/rolling/shared-ring-i32-exact/v1"
        );
        assert_eq!(
            rolling_window_descriptor::<u8>().id,
            "org.krabilorean/rolling/shared-ring-u8-exact/v1"
        );
        let fixed = rolling_window_descriptor::<FixedI32<U16>>();
        assert!(
            fixed.id.contains("shared-ring-i32q16-exact"),
            "{}",
            fixed.id
        );
        assert_eq!(
            fixed.representation,
            Representation::SignedRatioQ {
                fractional_bits: 16
            }
        );

        let profile = scalar_rolling_profile(-7_i32, [0, 3]).expect("valid");
        let mut ring = [0_i32; 16];
        let engine =
            DeferredRolling::<_, _, _, _, Checked, u64, _>::new(&mut ring, [4, 16], profile)
                .expect("valid");
        let descriptor = engine.descriptor();
        assert_eq!(descriptor.profile, rolling_window_descriptor::<i32>());
        assert_eq!(descriptor.threshold, -7_i32);
        assert_eq!(descriptor.horizons, &[4, 16]);
    }

    #[test]
    fn resources_follow_the_word() {
        fn ring_bytes<S: WindowWord>() -> usize {
            let profile = scalar_rolling_profile(S::ZERO, [1]).expect("valid");
            let mut ring = [S::ZERO; 64];
            let engine =
                DeferredRolling::<_, _, _, _, Checked, u64, _>::new(&mut ring, [64], profile)
                    .expect("valid");
            engine.requirements().ring_bytes
        }
        assert_eq!(ring_bytes::<i8>(), 64);
        assert_eq!(ring_bytes::<i16>(), 128);
        assert_eq!(ring_bytes::<u32>(), 256);
        assert_eq!(ring_bytes::<FixedI32<U16>>(), 256);
        // The product-sum type follows the lane: `i64` up to 16 bits, `i128` at 32 bits.
        assert_eq!(size_of::<RollingProductSum<i16>>(), 8);
        assert_eq!(size_of::<RollingProductSum<u8>>(), 8);
        assert_eq!(size_of::<RollingProductSum<i32>>(), 16);
        assert_eq!(size_of::<RollingProductSum<FixedU32<U24>>>(), 16);
    }

    /// The distribution queries read a rolling snapshot in the word's own units.
    #[test]
    fn distribution_queries_take_the_word() {
        let bounds = HistogramBounds::new(0_u32, 999).expect("bounds");
        let profile = linear_rolling_profile::<10, 1, u32, u32>(500, bounds, [0]).expect("valid");
        let mut ring = [0_u32; 16];
        let mut engine = EagerRolling::<_, _, _, _, Checked, u64, _>::new(&mut ring, [16], profile)
            .expect("valid");
        for sample in [5_u32, 150, 150, 990, u32::MAX] {
            engine.update(sample).expect("update");
        }
        let snapshot = engine.snapshot();
        let result = snapshot.horizon(0).expect("cached");
        let tails = result.distribution.tail_bounds(150).expect("bounds");
        assert_eq!(tails.at_or_below.minimum, 1);
        assert_eq!(tails.at_or_above.minimum, 2);
        let mode = result.distribution.mode().expect("valid").expect("samples");
        assert_eq!(
            (mode.values.lower(), mode.values.upper(), mode.count.get()),
            (100, 199, 2)
        );
        let above = result.distribution.bucket(11).expect("above bucket");
        assert_eq!(
            (above.values.lower(), above.values.upper()),
            (1000, u32::MAX)
        );
    }
}
