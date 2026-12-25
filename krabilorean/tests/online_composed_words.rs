//! Composed online profiles (`OnlineProcessor`, `AdaptiveProcessor`, and presets) verified across
//! admitted words for oracle agreement, split-stream merges, and transactional failure rollback.

mod common;

/// `OnlineProcessor` and `OnlineBuilder` across integer and `Finite<f32>` words.
mod online_processor {
    use super::common::lcg::lcg64;
    use super::common::oracle::linear_bin;

    use krabilorean::Error;
    use krabilorean::arithmetic::NearestTiesAway;
    use krabilorean::float::Finite;
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::interval::IntervalHistory;
    use krabilorean::online::{EwMean, OnlineBuilder};
    use krabilorean::policy::Checked;

    const BINS: usize = 8;
    const ALPHA_SHIFT: u32 = 3;

    /// The oracle's view of a stream, from the definitions.
    #[derive(Debug, PartialEq)]
    struct Expected {
        samples: u32,
        minimum: i128,
        maximum: i128,
        sum: i128,
        sum_of_squares: i128,
        differences: u32,
        absolute_sum: i128,
        counts: Vec<u32>,
        below: u32,
        above: u32,
        crossings: u32,
        rising: u32,
        falling: u32,
        first_high: bool,
        current_high: bool,
        prefix_run: u32,
        current_run: u32,
        longest_run: u32,
    }

    /// Exact statistics of `xs`: inclusive histogram `lower..=upper` in `BINS` equal bins by
    /// `floor((x - lower) * BINS / (upper - lower + 1))`, crossings of `x >= threshold` and strict
    /// runs of `x > threshold`.
    fn oracle(xs: &[i128], lower: i128, upper: i128, threshold: i128) -> Expected {
        let mut counts = vec![0u32; BINS];
        let (mut below, mut above) = (0, 0);
        for &x in xs {
            if x < lower {
                below += 1;
            } else if x > upper {
                above += 1;
            } else {
                counts[linear_bin(x, lower, upper, BINS)] += 1;
            }
        }
        let highs: Vec<bool> = xs.iter().map(|&x| x >= threshold).collect();
        let rising = highs.windows(2).filter(|w| !w[0] && w[1]).count() as u32;
        let falling = highs.windows(2).filter(|w| w[0] && !w[1]).count() as u32;
        let strict: Vec<bool> = xs.iter().map(|&x| x > threshold).collect();
        let prefix_run = strict.iter().take_while(|&&h| h).count() as u32;
        let current_run = strict.iter().rev().take_while(|&&h| h).count() as u32;
        let longest_run = strict
            .split(|&h| !h)
            .map(|run| run.len() as u32)
            .max()
            .unwrap_or(0);
        Expected {
            samples: xs.len() as u32,
            minimum: *xs.iter().min().unwrap(),
            maximum: *xs.iter().max().unwrap(),
            sum: xs.iter().sum(),
            sum_of_squares: xs.iter().map(|x| x * x).sum(),
            differences: xs.len().saturating_sub(1) as u32,
            absolute_sum: xs.windows(2).map(|w| (w[1] - w[0]).abs()).sum(),
            counts,
            below,
            above,
            crossings: rising + falling,
            rising,
            falling,
            first_high: highs[0],
            current_high: *highs.last().unwrap(),
            prefix_run,
            current_run,
            longest_run,
        }
    }

    /// Adversarial streams over `[min, max]` with histogram bounds `lower..=upper` and `threshold`.
    fn streams(min: i128, max: i128, lower: i128, upper: i128, threshold: i128) -> Vec<Vec<i128>> {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let width = (max - min + 1) as u128;
        let mut random = |count: usize| -> Vec<i128> {
            (0..count)
                .map(|_| {
                    state = lcg64(state);
                    min + ((state >> 11) as u128 % width) as i128
                })
                .collect()
        };
        let span = upper - lower + 1;
        let edges: Vec<i128> = (0..=BINS as i128)
            .flat_map(|k| {
                // The first sample of each bin and the one before it.
                let start = lower + (k * span + BINS as i128 - 1) / BINS as i128;
                [start - 1, start]
            })
            .filter(|x| (min..=max).contains(x))
            .collect();
        vec![
            vec![min],
            vec![max],
            vec![threshold, threshold, threshold],
            vec![min, max, min, max, min, max],
            vec![max, max, max, min, max, max],
            vec![
                threshold - 1,
                threshold,
                threshold + 1,
                threshold,
                threshold - 1,
            ]
            .into_iter()
            .filter(|x| (min..=max).contains(x))
            .collect(),
            edges,
            (0..64).map(|i| min + (max - min) * i / 63).collect(),
            random(257),
        ]
    }

    macro_rules! word_suite {
        ($name:ident, $word:ty, $bounds:expr, $threshold:expr) => {
            mod $name {
                use super::*;

                type Word = $word;

                fn bounds() -> HistogramBounds<Word> {
                    let (lower, upper) = $bounds;
                    HistogramBounds::new(lower, upper).unwrap()
                }

                fn builder() -> impl Fn() -> Full {
                    || {
                        OnlineBuilder::<Word>::new()
                            .extrema::<Checked, u32>()
                            .ew_mean::<ALPHA_SHIFT, Checked, u32>()
                            .moments::<Checked, u32>()
                            .successive_difference::<Checked, u32>()
                            .linear_histogram::<BINS, Checked, u32>(bounds())
                            .threshold_crossings::<Checked, u32>($threshold)
                            .threshold_runs::<Checked, u32>($threshold)
                            .build()
                    }
                }

                type Full = krabilorean::online::OnlineProcessor<
                    Word,
                    krabilorean::online::Extrema<Checked, u32, Word>,
                    EwMean<ALPHA_SHIFT, 16, NearestTiesAway, Checked, u32, Word>,
                    krabilorean::online::RunningMoments<Checked, u32, Word>,
                    krabilorean::online::SuccessiveDifference<Checked, u32, Word>,
                    krabilorean::online::LinearHistogram<BINS, Checked, u32, Word>,
                    krabilorean::online::ThresholdCrossings<Checked, u32, Word>,
                    krabilorean::online::ThresholdRuns<Checked, u32, Word>,
                >;

                fn mergeable() -> impl Fn() -> Mergeable {
                    || {
                        OnlineBuilder::<Word>::new()
                            .extrema::<Checked, u32>()
                            .moments::<Checked, u32>()
                            .successive_difference::<Checked, u32>()
                            .linear_histogram::<BINS, Checked, u32>(bounds())
                            .threshold_crossings::<Checked, u32>($threshold)
                            .threshold_runs::<Checked, u32>($threshold)
                            .build()
                    }
                }

                type Mergeable = krabilorean::online::OnlineProcessor<
                    Word,
                    krabilorean::online::Extrema<Checked, u32, Word>,
                    krabilorean::online::Disabled,
                    krabilorean::online::RunningMoments<Checked, u32, Word>,
                    krabilorean::online::SuccessiveDifference<Checked, u32, Word>,
                    krabilorean::online::LinearHistogram<BINS, Checked, u32, Word>,
                    krabilorean::online::ThresholdCrossings<Checked, u32, Word>,
                    krabilorean::online::ThresholdRuns<Checked, u32, Word>,
                >;

                fn cases() -> Vec<Vec<Word>> {
                    let (lower, upper) = $bounds;
                    streams(
                        i128::from(Word::MIN),
                        i128::from(Word::MAX),
                        i128::from(lower),
                        i128::from(upper),
                        i128::from($threshold),
                    )
                    .into_iter()
                    .map(|xs| xs.into_iter().map(|x| Word::try_from(x).unwrap()).collect())
                    .collect()
                }

                #[test]
                fn every_slot_matches_the_oracle() {
                    let (lower, upper) = $bounds;
                    for xs in cases() {
                        let mut processor = builder()();
                        let mut ew_mean =
                            EwMean::<ALPHA_SHIFT, 16, NearestTiesAway, Checked, u32, Word>::new();
                        for &x in &xs {
                            processor.update(x).unwrap();
                            ew_mean.update(x).unwrap();
                        }
                        let wide: Vec<i128> = xs.iter().map(|&x| i128::from(x)).collect();
                        let expected = oracle(
                            &wide,
                            i128::from(lower),
                            i128::from(upper),
                            i128::from($threshold),
                        );
                        let s = processor.snapshot();
                        let extrema = s.extrema.unwrap();
                        let moments = s.moments.unwrap();
                        let difference = s.difference.unwrap();
                        let crossings = s.crossings.unwrap();
                        let runs = s.runs.unwrap();
                        let actual = Expected {
                            samples: extrema.samples,
                            minimum: i128::from(extrema.minimum),
                            maximum: i128::from(extrema.maximum),
                            sum: i128::from(moments.sum),
                            sum_of_squares: i128::try_from(moments.sum_of_squares).unwrap(),
                            differences: difference.differences,
                            absolute_sum: i128::from(difference.absolute_sum),
                            counts: s.histogram.counts.to_vec(),
                            below: s.histogram.below,
                            above: s.histogram.above,
                            crossings: crossings.crossings,
                            rising: crossings.rising,
                            falling: crossings.falling,
                            first_high: crossings.first_high,
                            current_high: crossings.current_high,
                            prefix_run: runs.prefix_run,
                            current_run: runs.current_run,
                            longest_run: runs.longest_run,
                        };
                        assert_eq!(actual, expected, "stream {xs:?}");
                        for samples in [
                            moments.samples.get(),
                            difference.samples,
                            s.histogram.samples,
                            crossings.samples,
                            runs.samples,
                        ] {
                            assert_eq!(samples, expected.samples);
                        }
                        // Composition only: the family's values are checked in `online_words.rs`.
                        assert_eq!(s.ew_mean, ew_mean.snapshot());
                    }
                }

                #[test]
                fn merging_split_streams_reproduces_the_concatenation() {
                    for xs in cases() {
                        let mut whole = mergeable()();
                        for &x in &xs {
                            whole.update(x).unwrap();
                        }
                        for split in 1..xs.len() {
                            let (older, newer) = xs.split_at(split);
                            let mut left = mergeable()();
                            let mut right = mergeable()();
                            older.iter().for_each(|&x| left.update(x).unwrap());
                            newer.iter().for_each(|&x| right.update(x).unwrap());
                            left.merge(&right).unwrap();
                            assert_eq!(left, whole, "split {split} of {xs:?}");
                        }
                    }
                }

                /// The last slot's `u8` sample counter overflows after every earlier slot has
                /// accepted the sample, and the whole processor stays as it was.
                #[test]
                fn a_failing_slot_leaves_the_processor_bit_identical() {
                    let mut processor = OnlineBuilder::<Word>::new()
                        .extrema::<Checked, u32>()
                        .moments::<Checked, u32>()
                        .successive_difference::<Checked, u32>()
                        .linear_histogram::<BINS, Checked, u32>(bounds())
                        .threshold_crossings::<Checked, u32>($threshold)
                        .threshold_runs::<Checked, u8>($threshold)
                        .build();
                    for x in cases().pop().unwrap().into_iter().cycle().take(255) {
                        processor.update(x).unwrap();
                    }
                    let before = processor;
                    assert_eq!(processor.update(Word::MAX), Err(Error::Overflow));
                    assert_eq!(processor, before);
                }

                #[test]
                fn interval_history_takes_the_profile_word() {
                    let xs = cases().pop().unwrap();
                    let mut history = IntervalHistory::<Mergeable, 4, u32>::new(mergeable()());
                    let mut cumulative = mergeable()();
                    for (i, &x) in xs.iter().enumerate() {
                        history.update(x).unwrap();
                        cumulative.update(x).unwrap();
                        if i % 50 == 49 {
                            history.rotate().unwrap();
                        }
                    }
                    // 257 samples in five completed intervals of 50 and an active one of 7: the four
                    // retained intervals plus the active one hold the last 207.
                    let mut recent = mergeable()();
                    xs[50..].iter().for_each(|&x| recent.update(x).unwrap());
                    assert_eq!(history.merged_recent_with_active(4).unwrap(), recent);
                    assert_ne!(recent, cumulative);
                }
            }
        };
    }

    word_suite!(word_i8, i8, (-100_i8, 99_i8), 0_i8);
    word_suite!(word_i16, i16, (-20_000_i16, 19_999_i16), -1_i16);
    word_suite!(word_i32, i32, (-1_000_000_i32, 999_999_i32), 70_000_i32);
    word_suite!(word_u8, u8, (16_u8, 239_u8), 128_u8);
    word_suite!(word_u16, u16, (1_000_u16, 64_999_u16), 40_000_u16);
    word_suite!(
        word_u32,
        u32,
        (1_000_000_u32, 4_000_000_000_u32),
        3_000_000_000_u32
    );

    /// Families bounded only on comparison compose over float words too.
    #[test]
    fn comparison_families_compose_over_finite_floats() {
        let f = |x: f32| Finite::new(x).unwrap();
        let mut processor = OnlineBuilder::<Finite<f32>>::new()
            .extrema::<Checked, u32>()
            .exact_categorical::<4, Checked, u32>()
            .threshold_crossings::<Checked, u32>(f(0.5))
            .threshold_runs::<Checked, u32>(f(0.5))
            .build();
        for x in [0.25, 0.75, 0.75, -1.5, 0.5, 0.75] {
            processor.update(f(x)).unwrap();
        }
        let s = processor.snapshot();
        let extrema = s.extrema.unwrap();
        assert_eq!((extrema.minimum, extrema.maximum), (f(-1.5), f(0.75)));
        // Four distinct keys: -1.5, 0.25, 0.5 and 0.75.
        assert_eq!(s.histogram.occupied, 4);
        let crossings = s.crossings.unwrap();
        // High is `x >= 0.5`: low, high, high, low, high, high.
        assert_eq!((crossings.rising, crossings.falling), (2, 1));
        let runs = s.runs.unwrap();
        // Strictly above 0.5: only the 0.75 samples, in runs of 2 and then 1.
        assert_eq!(
            (runs.prefix_run, runs.current_run, runs.longest_run),
            (0, 1, 2)
        );
        // The four keys fill the table, so a fifth is rejected and nothing changes.
        let before = processor;
        assert_eq!(processor.update(f(9.0)), Err(Error::CapacityExceeded));
        assert_eq!(processor, before);
    }

    /// An `i32` processor selecting extrema and threshold runs.
    type ConstProfile = krabilorean::online::OnlineProcessor<
        i32,
        krabilorean::online::Extrema<Checked, u32, i32>,
        krabilorean::online::Disabled,
        krabilorean::online::Disabled,
        krabilorean::online::Disabled,
        krabilorean::online::Disabled,
        krabilorean::online::Disabled,
        krabilorean::online::ThresholdRuns<Checked, u32, i32>,
    >;

    /// The word-generic builder is const, as the `i16` one is.
    #[test]
    fn builder_is_const_at_every_word() {
        const PROFILE: ConstProfile = OnlineBuilder::<i32>::new()
            .extrema::<Checked, u32>()
            .threshold_runs::<Checked, u32>(70_000)
            .build();
        let mut profile = PROFILE;
        profile.update(100_000).unwrap();
        assert_eq!(profile.snapshot().runs.unwrap().longest_run, 1);
    }
}

/// `AdaptiveProcessor` with all eight slots across integer and fixed-point words.
mod adaptive_processor {
    use super::common::lcg::lcg64;
    use super::common::oracle::linear_bin;

    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};
    use krabilorean::Error;
    use krabilorean::arithmetic::NearestTiesAway;
    use krabilorean::distribution::Quantile;
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::online::{
        AdaptiveProcessor, CentroidHistogram, Disabled, EwVariance, ExpandOnly, HigherMoments,
        LagCorrelationSnapshot, LagCorrelations, OrdinalDrift, OrdinalDriftSnapshot, P2Quantile,
        PositiveDeviation, RetunableHistogram, RetunableHistogramSnapshot, TransientConfig,
        TransientIndicator, TransientSnapshot,
    };
    use krabilorean::policy::Checked;
    use krabilorean::sample::{HistogramWord, SignedWord};

    const BINS: usize = 8;
    const LAGS: usize = 2;
    const SHORT: usize = 3;
    const LONG: usize = 8;
    const CENTROIDS: usize = 6;

    fn transient_config() -> TransientConfig<PositiveDeviation> {
        TransientConfig::new(2, 512).expect("valid")
    }

    fn median() -> Quantile {
        Quantile::new(1, 2).expect("valid")
    }

    /// Adversarial streams over `[min, max]` with histogram bounds `lower..=upper`.
    fn streams(min: i128, max: i128, lower: i128, upper: i128) -> Vec<Vec<i128>> {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let width = (max - min + 1) as u128;
        let mut random = |count: usize| -> Vec<i128> {
            (0..count)
                .map(|_| {
                    state = lcg64(state);
                    min + ((state >> 11) as u128 % width) as i128
                })
                .collect()
        };
        let span = upper - lower + 1;
        let edges: Vec<i128> = (0..=BINS as i128)
            .flat_map(|k| {
                // The first sample of each bin and the one before it.
                let start = lower + (k * span + BINS as i128 - 1) / BINS as i128;
                [start - 1, start]
            })
            .filter(|x| (min..=max).contains(x))
            .collect();
        let mid = min + (max - min) / 2;
        vec![
            vec![min],
            vec![max],
            vec![mid, mid, mid, mid],
            vec![min, max, min, max, min, max, min, max, min],
            vec![max, max, max, min, max, max],
            (0..9).map(|i| if i == 4 { max } else { mid }).collect(),
            edges,
            (0..64).map(|i| min + (max - min) * i / 63).collect(),
            (0..64).map(|i| max - (max - min) * i / 63).collect(),
            random(257),
        ]
    }

    /// Oracle for the ordinal counts of the last `horizon` samples.
    fn ordinal(xs: &[i128], horizon: usize) -> (usize, u32, u32, u32, u32) {
        let suffix = &xs[xs.len().saturating_sub(horizon)..];
        let pairs = suffix.windows(2);
        let rising = pairs.clone().filter(|w| w[1] > w[0]).count() as u32;
        let falling = pairs.clone().filter(|w| w[1] < w[0]).count() as u32;
        let ties = pairs.filter(|w| w[1] == w[0]).count() as u32;
        let comparisons = suffix.len().saturating_sub(1) as u32;
        (suffix.len(), comparisons, rising, falling, ties)
    }

    fn check_ordinal(snapshot: &OrdinalDriftSnapshot<u32>, xs: &[i128]) {
        assert_eq!(u64::from(snapshot.samples_seen), xs.len() as u64);
        for (horizon, actual) in [(SHORT, snapshot.short), (LONG, snapshot.long)] {
            let (samples, comparisons, rising, falling, ties) = ordinal(xs, horizon);
            assert_eq!(
                (
                    actual.samples,
                    actual.comparisons,
                    actual.rising,
                    actual.falling,
                    actual.ties
                ),
                (samples, comparisons, rising, falling, ties),
                "horizon {horizon} of {xs:?}"
            );
            assert_eq!(actual.balance.is_none(), comparisons == 0);
        }
    }

    fn check_histogram<S: HistogramWord>(
        snapshot: &RetunableHistogramSnapshot<'_, BINS, u32, S>,
        xs: &[i128],
        lower: i128,
        upper: i128,
        raw: impl Fn(S) -> i128,
    ) {
        let mut counts = [0u32; BINS];
        let (mut below, mut above) = (0, 0);
        for &x in xs {
            if x < lower {
                below += 1;
            } else if x > upper {
                above += 1;
            } else {
                counts[linear_bin(x, lower, upper, BINS)] += 1;
            }
        }
        assert_eq!(snapshot.epoch, 0);
        assert_eq!(snapshot.counts, &counts, "{xs:?}");
        assert_eq!((snapshot.below, snapshot.above), (below, above));
        assert_eq!(snapshot.samples, xs.len() as u32);
        assert_eq!(
            snapshot.observed.map(|b| raw(b.lower())),
            xs.iter().min().copied()
        );
        assert_eq!(
            snapshot.observed.map(|b| raw(b.upper())),
            xs.iter().max().copied()
        );
        // The most populated bin, the lowest index on ties; none when every count is zero.
        let most = counts.iter().copied().max().unwrap_or(0);
        let mode = (most > 0).then(|| (counts.iter().position(|&c| c == most).unwrap(), most));
        assert_eq!(
            snapshot
                .mode
                .map(|mode| (usize::try_from(mode.bin).unwrap(), mode.count.get())),
            mode
        );
    }

    /// Closed-form check of a lag slot's snapshot; `()` is the disabled slot of an unsigned word.
    trait LagOracle {
        fn check(&self, xs: &[i128]);
    }

    impl LagOracle for () {
        fn check(&self, _xs: &[i128]) {}
    }

    impl<S: SignedWord> LagOracle for [LagCorrelationSnapshot<u32, S>; LAGS] {
        fn check(&self, xs: &[i128]) {
            for (index, actual) in self.iter().enumerate() {
                let lag = index + 1;
                let pairs: Vec<(i128, i128)> = xs
                    .iter()
                    .zip(xs.iter().skip(lag))
                    .map(|(&older, &newer)| (older, newer))
                    .collect();
                let older_sum: i128 = pairs.iter().map(|p| p.0).sum();
                let newer_sum: i128 = pairs.iter().map(|p| p.1).sum();
                let older_squares: i128 = pairs.iter().map(|p| p.0 * p.0).sum();
                let newer_squares: i128 = pairs.iter().map(|p| p.1 * p.1).sum();
                let products: i128 = pairs.iter().map(|p| p.0 * p.1).sum();
                let older_squares_actual: u128 = actual.older_sum_of_squares.into();
                let newer_squares_actual: u128 = actual.newer_sum_of_squares.into();
                assert_eq!(
                    (
                        actual.lag.get(),
                        actual.pairs,
                        actual.older_sum.into(),
                        actual.newer_sum.into(),
                        older_squares_actual as i128,
                        newer_squares_actual as i128,
                        actual.product_sum.into(),
                    ),
                    (
                        lag,
                        pairs.len() as u32,
                        older_sum,
                        newer_sum,
                        older_squares,
                        newer_squares,
                        products,
                    ),
                    "lag {lag} of {xs:?}"
                );
            }
        }
    }

    macro_rules! lag_slot {
    (signed, $word:ty) => {
        LagCorrelations<LAGS, Checked, u32, $word>
    };
    (unsigned, $word:ty) => {
        Disabled
    };
}

    macro_rules! new_lag_slot {
        (signed, $word:ty) => {
            LagCorrelations::<LAGS, Checked, u32, $word>::new()
        };
        (unsigned, $word:ty) => {
            Disabled
        };
    }

    macro_rules! word_suite {
        ($name:ident, $word:ty, $sign:ident, $bounds:expr) => {
            mod $name {
                use super::*;

                type Word = $word;
                type Variance = EwVariance<3, 16, NearestTiesAway, Checked, u32, Word>;
                type Moments = HigherMoments<Checked, u32, Word>;
                type Lags = lag_slot!($sign, Word);
                type Drift = OrdinalDrift<SHORT, LONG, Checked, u32, Word>;
                type Transient = TransientIndicator<
                    3,
                    16,
                    PositiveDeviation,
                    NearestTiesAway,
                    Checked,
                    u32,
                    Word,
                >;
                type Histogram = RetunableHistogram<BINS, Checked, ExpandOnly, u32, Word>;
                type Median = P2Quantile<u32, Word>;
                type Centroids = CentroidHistogram<CENTROIDS, Checked, u32, Word>;

                type Full = AdaptiveProcessor<
                    Word,
                    Variance,
                    Moments,
                    Lags,
                    Drift,
                    Transient,
                    Histogram,
                    Median,
                    Centroids,
                >;

                type Mergeable = AdaptiveProcessor<
                    Word,
                    Disabled,
                    Moments,
                    Lags,
                    Disabled,
                    Disabled,
                    Histogram,
                    Disabled,
                    Disabled,
                >;

                fn bounds() -> HistogramBounds<Word> {
                    let (lower, upper) = $bounds;
                    HistogramBounds::new(lower, upper).unwrap()
                }

                fn full() -> Full {
                    AdaptiveProcessor::<Word, _, _, _, _, _, _, _, _>::new(
                        Variance::new(),
                        Moments::new(),
                        new_lag_slot!($sign, Word),
                        Drift::new(),
                        Transient::new(transient_config()).unwrap(),
                        Histogram::new(bounds()),
                        Median::new(median()).unwrap(),
                        Centroids::new(),
                    )
                }

                fn mergeable() -> Mergeable {
                    AdaptiveProcessor::<Word, _, _, _, _, _, _, _, _>::new(
                        Disabled,
                        Moments::new(),
                        new_lag_slot!($sign, Word),
                        Disabled,
                        Disabled,
                        Histogram::new(bounds()),
                        Disabled,
                        Disabled,
                    )
                }

                fn cases() -> Vec<Vec<Word>> {
                    let (lower, upper) = $bounds;
                    streams(
                        i128::from(Word::MIN),
                        i128::from(Word::MAX),
                        i128::from(lower),
                        i128::from(upper),
                    )
                    .into_iter()
                    .map(|xs| xs.into_iter().map(|x| Word::try_from(x).unwrap()).collect())
                    .collect()
                }

                #[test]
                fn every_slot_matches_its_oracle() {
                    let (lower, upper) = $bounds;
                    for xs in cases() {
                        let mut processor = full();
                        let mut variance = Variance::new();
                        let mut moments = Moments::new();
                        let mut transient = Transient::new(transient_config()).unwrap();
                        let mut quantile = Median::new(median()).unwrap();
                        let mut centroids = Centroids::new();
                        for &x in &xs {
                            processor.update(x).unwrap();
                            variance.update(x).unwrap();
                            moments.update(x).unwrap();
                            transient.update(x).unwrap();
                            quantile.update(x).unwrap();
                            centroids.update(x).unwrap();
                        }
                        let wide: Vec<i128> = xs.iter().map(|&x| i128::from(x)).collect();
                        let s = processor.snapshot();
                        s.lag_correlations.check(&wide);
                        check_ordinal(&s.ordinal_drift, &wide);
                        check_histogram(
                            &s.histogram,
                            &wide,
                            i128::from(lower),
                            i128::from(upper),
                            i128::from,
                        );
                        // Composition only: the families' values are checked in `online_words.rs`
                        // and `online_adaptive_words.rs`.
                        assert_eq!(s.variance, variance.snapshot());
                        assert_eq!(s.higher_moments, moments.snapshot());
                        assert_eq!(s.transient, transient.snapshot());
                        assert_eq!(s.quantile, quantile.snapshot());
                        assert_eq!(s.centroids, centroids.snapshot());
                    }
                }

                #[test]
                fn merging_split_streams_reproduces_the_concatenation() {
                    for xs in cases() {
                        let mut whole = mergeable();
                        xs.iter().for_each(|&x| whole.update(x).unwrap());
                        for split in 1..xs.len() {
                            let (older, newer) = xs.split_at(split);
                            let mut left = mergeable();
                            let mut right = mergeable();
                            older.iter().for_each(|&x| left.update(x).unwrap());
                            newer.iter().for_each(|&x| right.update(x).unwrap());
                            left.merge(&right).unwrap();
                            assert_eq!(left, whole, "split {split} of {xs:?}");
                        }
                    }
                }

                #[test]
                fn a_failing_slot_leaves_the_processor_bit_identical() {
                    let xs = cases().pop().unwrap();
                    let (older, newer) = xs.split_at(100);
                    let mut left = mergeable();
                    let mut right = mergeable();
                    older.iter().for_each(|&x| left.update(x).unwrap());
                    newer.iter().for_each(|&x| right.update(x).unwrap());
                    // A completed epoch can't be appended to the open one. The higher-moment and
                    // lag slots ahead of the histogram prepare their merges successfully; nothing
                    // may be committed.
                    right.complete_histogram_epoch().unwrap();
                    let before = left;
                    assert_eq!(left.merge(&right), Err(Error::InvalidConfiguration));
                    assert_eq!(left, before);
                    // The processor still accepts samples afterwards, from the same state.
                    let mut replay = mergeable();
                    older.iter().for_each(|&x| replay.update(x).unwrap());
                    left.update(xs[0]).unwrap();
                    replay.update(xs[0]).unwrap();
                    assert_eq!(left, replay);
                }
            }
        };
    }

    word_suite!(word_i8, i8, signed, (-100_i8, 99_i8));
    word_suite!(word_i16, i16, signed, (-20_000_i16, 19_999_i16));
    word_suite!(word_i32, i32, signed, (-1_000_000_i32, 999_999_i32));
    word_suite!(word_u8, u8, unsigned, (16_u8, 239_u8));
    word_suite!(word_u16, u16, unsigned, (1_000_u16, 64_999_u16));
    word_suite!(word_u32, u32, unsigned, (1_000_000_u32, 4_000_000_000_u32));

    /// Fixed-point words compose too. A fixed-point word computes on its raw bits, so each processor
    /// is fed raw-bit streams and checked against the same closed-form oracles on those bits. Its
    /// slots without a closed form here are compared with the integer-word processor fed the same raw
    /// bits. That comparison is composition evidence; the families' own tests check raw-bit identity.
    macro_rules! fixed_suite {
        ($name:ident, $fixed:ty, $frac:expr, $raw:ty, $sign:ident, $bounds:expr) => {
            mod $name {
                use super::*;

                type Word = $fixed;
                type Raw = $raw;

                type Full<W> = AdaptiveProcessor<
                    W,
                    EwVariance<3, 16, NearestTiesAway, Checked, u32, W>,
                    HigherMoments<Checked, u32, W>,
                    lag_slot!($sign, W),
                    OrdinalDrift<SHORT, LONG, Checked, u32, W>,
                    TransientIndicator<3, 16, PositiveDeviation, NearestTiesAway, Checked, u32, W>,
                    RetunableHistogram<BINS, Checked, ExpandOnly, u32, W>,
                    P2Quantile<u32, W>,
                    CentroidHistogram<CENTROIDS, Checked, u32, W>,
                >;

                type Mergeable = AdaptiveProcessor<
                    Word,
                    Disabled,
                    HigherMoments<Checked, u32, Word>,
                    lag_slot!($sign, Word),
                    Disabled,
                    Disabled,
                    RetunableHistogram<BINS, Checked, ExpandOnly, u32, Word>,
                    Disabled,
                    Disabled,
                >;

                fn word(bits: Raw) -> Word {
                    Word::from_bits(bits)
                }

                fn bounds() -> HistogramBounds<Word> {
                    let (lower, upper): (Raw, Raw) = $bounds;
                    HistogramBounds::new(word(lower), word(upper)).unwrap()
                }

                fn full() -> Full<Word> {
                    AdaptiveProcessor::<Word, _, _, _, _, _, _, _, _>::new(
                        EwVariance::new(),
                        HigherMoments::new(),
                        new_lag_slot!($sign, Word),
                        OrdinalDrift::new(),
                        TransientIndicator::new(transient_config()).unwrap(),
                        RetunableHistogram::new(bounds()),
                        P2Quantile::new(median()).unwrap(),
                        CentroidHistogram::new(),
                    )
                }

                fn integer() -> Full<Raw> {
                    let (lower, upper): (Raw, Raw) = $bounds;
                    AdaptiveProcessor::<Raw, _, _, _, _, _, _, _, _>::new(
                        EwVariance::new(),
                        HigherMoments::new(),
                        new_lag_slot!($sign, Raw),
                        OrdinalDrift::new(),
                        TransientIndicator::new(transient_config()).unwrap(),
                        RetunableHistogram::new(HistogramBounds::new(lower, upper).unwrap()),
                        P2Quantile::new(median()).unwrap(),
                        CentroidHistogram::new(),
                    )
                }

                fn mergeable() -> Mergeable {
                    AdaptiveProcessor::<Word, _, _, _, _, _, _, _, _>::new(
                        Disabled,
                        HigherMoments::new(),
                        new_lag_slot!($sign, Word),
                        Disabled,
                        Disabled,
                        RetunableHistogram::new(bounds()),
                        Disabled,
                        Disabled,
                    )
                }

                fn cases() -> Vec<Vec<Raw>> {
                    let (lower, upper): (Raw, Raw) = $bounds;
                    streams(
                        i128::from(Raw::MIN),
                        i128::from(Raw::MAX),
                        i128::from(lower),
                        i128::from(upper),
                    )
                    .into_iter()
                    .map(|xs| xs.into_iter().map(|x| Raw::try_from(x).unwrap()).collect())
                    .collect()
                }

                #[test]
                fn every_slot_matches_its_oracle_on_raw_bits() {
                    let (lower, upper): (Raw, Raw) = $bounds;
                    for xs in cases() {
                        let mut processor = full();
                        let mut twin = integer();
                        for &x in &xs {
                            processor.update(word(x)).unwrap();
                            twin.update(x).unwrap();
                        }
                        let wide: Vec<i128> = xs.iter().map(|&x| i128::from(x)).collect();
                        let s = processor.snapshot();
                        s.lag_correlations.check(&wide);
                        check_ordinal(&s.ordinal_drift, &wide);
                        check_histogram(
                            &s.histogram,
                            &wide,
                            i128::from(lower),
                            i128::from(upper),
                            |w: Word| i128::from(w.to_bits()),
                        );
                        // Composition only: the families' own tests check raw-bit identity.
                        let t = twin.snapshot();
                        // The fixed-point snapshot is labelled in the word's units: the same raw
                        // values, with the word's fractional bits added to the label.
                        let (fixed, raw) = (s.variance.unwrap(), t.variance.unwrap());
                        assert_eq!(fixed.fractional_bits, raw.fractional_bits + $frac);
                        assert_eq!(
                            (
                                fixed.samples,
                                fixed.mean_q,
                                fixed.variance_q,
                                fixed.alpha_shift
                            ),
                            (raw.samples, raw.mean_q, raw.variance_q, raw.alpha_shift)
                        );
                        assert_eq!(fixed.quality, raw.quality);
                        let (fixed, raw) = (s.higher_moments.unwrap(), t.higher_moments.unwrap());
                        assert_eq!(
                            (
                                fixed.samples,
                                fixed.sum,
                                fixed.sum_of_squares,
                                fixed.sum_of_cubes,
                                fixed.sum_of_fourth_powers,
                            ),
                            (
                                raw.samples,
                                raw.sum,
                                raw.sum_of_squares,
                                raw.sum_of_cubes,
                                raw.sum_of_fourth_powers,
                            )
                        );
                        // Skewness and kurtosis are scale-free, so they carry no fractional bits.
                        assert_eq!(
                            (fixed.skewness_q16, fixed.excess_kurtosis_q16, fixed.quality),
                            (raw.skewness_q16, raw.excess_kurtosis_q16, raw.quality)
                        );
                        let (fixed, raw) = (s.transient.unwrap(), t.transient.unwrap());
                        assert_eq!(
                            fixed,
                            TransientSnapshot {
                                fractional_bits: raw.fractional_bits + $frac,
                                ..raw
                            }
                        );
                        let (fixed, raw) = (s.quantile.unwrap(), t.quantile.unwrap());
                        assert_eq!(fixed.fractional_bits, raw.fractional_bits + $frac);
                        assert_eq!(
                            (
                                fixed.samples,
                                fixed.estimate_q16,
                                fixed.markers,
                                fixed.quality
                            ),
                            (raw.samples, raw.estimate_q16, raw.markers, raw.quality)
                        );
                        assert_eq!(s.centroids.occupied, t.centroids.occupied);
                        for index in 0..s.centroids.occupied {
                            assert_eq!(s.centroids.centroid(index), t.centroids.centroid(index));
                        }
                    }
                }

                #[test]
                fn merging_split_streams_reproduces_the_concatenation() {
                    for xs in cases() {
                        let mut whole = mergeable();
                        xs.iter().for_each(|&x| whole.update(word(x)).unwrap());
                        for split in 1..xs.len() {
                            let (older, newer) = xs.split_at(split);
                            let mut left = mergeable();
                            let mut right = mergeable();
                            older.iter().for_each(|&x| left.update(word(x)).unwrap());
                            newer.iter().for_each(|&x| right.update(word(x)).unwrap());
                            left.merge(&right).unwrap();
                            assert_eq!(left, whole, "split {split} of {xs:?}");
                        }
                    }
                }

                #[test]
                fn a_failing_slot_leaves_the_processor_bit_identical() {
                    let xs = cases().pop().unwrap();
                    let (older, newer) = xs.split_at(100);
                    let mut left = mergeable();
                    let mut right = mergeable();
                    older.iter().for_each(|&x| left.update(word(x)).unwrap());
                    newer.iter().for_each(|&x| right.update(word(x)).unwrap());
                    right.complete_histogram_epoch().unwrap();
                    let before = left;
                    assert_eq!(left.merge(&right), Err(Error::InvalidConfiguration));
                    assert_eq!(left, before);
                }
            }
        };
    }

    fixed_suite!(fixed_i8, FixedI8<U4>, 4, i8, signed, (-100_i8, 99_i8));
    fixed_suite!(
        fixed_i16,
        FixedI16<U8>,
        8,
        i16,
        signed,
        (-20_000_i16, 19_999_i16)
    );
    fixed_suite!(
        fixed_i32,
        FixedI32<U16>,
        16,
        i32,
        signed,
        (-1_000_000_i32, 999_999_i32)
    );
    fixed_suite!(fixed_u8, FixedU8<U4>, 4, u8, unsigned, (16_u8, 239_u8));
    fixed_suite!(
        fixed_u16,
        FixedU16<U8>,
        8,
        u16,
        unsigned,
        (1_000_u16, 64_999_u16)
    );
    fixed_suite!(
        fixed_u32,
        FixedU32<U16>,
        16,
        u32,
        unsigned,
        (1_000_000_u32, 4_000_000_000_u32)
    );
}

/// The preset profiles at every word they support: each preset agrees, update by update and
/// merge by merge, with the same slots hand-assembled through `OnlineBuilder::<S>::new` and
/// `AdaptiveProcessor::new`; checked failures leave the whole profile unchanged; and the
/// servo descriptors report each slot's own descriptor at the word.
mod presets {
    use super::common::lcg::lcg64;

    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};
    use krabilorean::Error;
    use krabilorean::arithmetic::NearestTiesAway;
    use krabilorean::distribution::Quantile;
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::interval::IntervalHistory;
    use krabilorean::metadata::{
        ADAPTIVE_CENTROIDS, ADAPTIVE_HIGHER_MOMENTS, ADAPTIVE_LAG_CORRELATION,
        ADAPTIVE_P2_QUANTILE, ADAPTIVE_RETUNABLE_HISTOGRAM, adaptive_ew_variance,
        adaptive_ordinal_drift, adaptive_transient,
    };
    use krabilorean::online::{
        AdaptiveProcessor, CentroidHistogram, Directional, Disabled, Either, EwVariance,
        ExpandOnly, HigherMomentWord, HigherMoments, LagCorrelations,
        MAX_PROVEN_HIGHER_MOMENT_SAMPLES, OnlineBuilder, OrdinalDrift, P2Quantile, P2Word,
        RetunableHistogram, TransientConfig, TransientIndicator, ew_variance_descriptor,
    };
    use krabilorean::policy::Checked;
    use krabilorean::profiles::{
        ActivityMergeProfile, CoreMergeProfile, ExactCategoricalProfile, FullMergeProfile,
        FullMergeProfileConfig, HeavyHittersProfile, PowerOfTwoDistributionProfile,
        ServoAdaptiveProfile, ServoIntervalShapeProfile, activity_merge_profile,
        core_merge_profile, exact_categorical_profile, heavy_hitters_profile,
        power_of_two_distribution_profile, servo_adaptive_descriptor,
        servo_adaptive_descriptor_with_transient, servo_adaptive_profile,
        servo_interval_shape_profile,
    };
    use krabilorean::sample::{HistogramWord, MomentWord, SampleWord, SignedWord};

    type Q16 = FixedI32<U16>;

    /// Adversarial streams within the word: alternating extremes, impulses, constant and
    /// near-constant runs, a ramp over the span, a regime change and a pseudo-random walk.
    fn streams<S: SampleWord>() -> Vec<(&'static str, Vec<S>)> {
        let (min, max) = (S::MIN.to_i64(), S::MAX.to_i64());
        let span = max - min;
        let mid = min + span / 2;
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let random = (0..40)
            .map(|_| {
                state = lcg64(state);
                min + ((state >> 11) % (span as u64 + 1)) as i64
            })
            .collect();
        let raw: Vec<(&'static str, Vec<i64>)> = vec![
            (
                "alternating extremes",
                (0..20)
                    .map(|i| if i % 2 == 0 { min } else { max })
                    .collect(),
            ),
            ("impulse at the maximum", {
                let mut v = vec![min; 15];
                v.push(max);
                v.extend([min; 4]);
                v
            }),
            ("impulse at the minimum", {
                let mut v = vec![max; 15];
                v.push(min);
                v.extend([max; 4]);
                v
            }),
            ("constant maximum", vec![max; 9]),
            (
                "near-constant at mid-range",
                (0..17).map(|i| mid + i64::from(i % 5 == 0)).collect(),
            ),
            (
                "ramp over the span",
                (0..33).map(|i| min + span / 32 * i).collect(),
            ),
            (
                "regime change",
                (0..30)
                    .map(|i| {
                        if i < 18 {
                            mid
                        } else {
                            max - i64::from(i % 2 == 1)
                        }
                    })
                    .collect(),
            ),
            ("pseudo-random", random),
        ];
        raw.into_iter()
            .map(|(label, values)| {
                let words = values
                    .into_iter()
                    .map(|value| S::try_from_i64(value).expect("within the word"))
                    .collect();
                (label, words)
            })
            .collect()
    }

    /// Merges a newer profile into an older one.
    type Merge<P> = dyn Fn(&mut P, &P) -> Result<(), Error>;

    /// Whether every slot's merge reproduces the sequential state.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Exactness {
        Exact,
        Approximate,
    }

    /// Feeds `stream` to both profiles, requiring the same result and the same state after every
    /// sample. When `merge` is given, splits the stream at every point and requires both profiles'
    /// merges of the two halves to agree too: equal results and states, and an unchanged state on a
    /// failed merge. Approximate slots (heavy hitters, centroids) need not merge to the sequential
    /// state, so agreement is between the preset and the assembled profile.
    fn agree<P: Copy + PartialEq + core::fmt::Debug, S: Copy>(
        label: &str,
        stream: &[S],
        mut preset: P,
        mut assembled: P,
        update: impl Fn(&mut P, S) -> Result<(), Error>,
        merge: Option<(&Merge<P>, Exactness)>,
    ) {
        let (empty_preset, empty_assembled) = (preset, assembled);
        assert_eq!(preset, assembled, "{label}: empty");
        for (index, &sample) in stream.iter().enumerate() {
            let before = preset;
            let from_preset = update(&mut preset, sample);
            let from_assembled = update(&mut assembled, sample);
            assert_eq!(from_preset, from_assembled, "{label}: result at {index}");
            assert_eq!(preset, assembled, "{label}: state at {index}");
            if from_preset.is_err() {
                assert_eq!(
                    preset, before,
                    "{label}: failed update at {index} changed state"
                );
            }
        }
        let Some((merge, exactness)) = merge else {
            return;
        };
        let halves = |empty: P, split: usize| {
            let (mut head, mut tail) = (empty, empty);
            let head_ok = stream[..split]
                .iter()
                .try_for_each(|&sample| update(&mut head, sample));
            let tail_ok = stream[split..]
                .iter()
                .try_for_each(|&sample| update(&mut tail, sample));
            (head, tail, head_ok.is_ok() && tail_ok.is_ok())
        };
        for split in 0..=stream.len() {
            let (mut head, tail, ok) = halves(empty_preset, split);
            let (mut other_head, other_tail, other_ok) = halves(empty_assembled, split);
            assert_eq!(ok, other_ok, "{label}: halves at split {split}");
            if !ok {
                continue;
            }
            let before = head;
            let merged = merge(&mut head, &tail);
            let other_merged = merge(&mut other_head, &other_tail);
            assert_eq!(
                merged, other_merged,
                "{label}: merge result at split {split}"
            );
            assert_eq!(head, other_head, "{label}: merge at split {split}");
            match merged {
                Err(_) => assert_eq!(head, before, "{label}: failed merge changed state"),
                // An exact merge contract: the merged halves are the sequential state.
                Ok(()) if exactness == Exactness::Exact => {
                    assert_eq!(head, preset, "{label}: exact merge at split {split}")
                }
                Ok(()) => {}
            }
        }
    }

    fn bounds<S: HistogramWord>() -> HistogramBounds<S> {
        let (min, max) = (S::MIN.to_i64(), S::MAX.to_i64());
        let quarter = (max - min) / 4;
        HistogramBounds::new(
            S::try_from_i64(min + quarter).expect("in range"),
            S::try_from_i64(max - quarter).expect("in range"),
        )
        .expect("valid bounds")
    }

    fn transient() -> TransientConfig<Directional<Either>> {
        TransientConfig::<Directional<Either>>::directional(2, 768, 0).expect("valid")
    }

    /// The online presets: every word with raw moments and histograms.
    fn online_presets<S: MomentWord + HistogramWord>() {
        let threshold = S::try_from_i64((S::MIN.to_i64() + S::MAX.to_i64()) / 2).expect("mid");
        for (label, stream) in streams::<S>() {
            let core: CoreMergeProfile<Checked, S> = core_merge_profile();
            let assembled = OnlineBuilder::<S>::new()
                .extrema::<Checked, u32>()
                .moments::<Checked, u32>()
                .successive_difference::<Checked, u32>()
                .build();
            agree(
                label,
                &stream,
                core,
                assembled,
                |p, x| p.update(x),
                Some((&|p, q| p.merge(q), Exactness::Exact)),
            );

            let activity: ActivityMergeProfile<Checked, S> = activity_merge_profile(threshold);
            let assembled = OnlineBuilder::<S>::new()
                .extrema::<Checked, u32>()
                .moments::<Checked, u32>()
                .successive_difference::<Checked, u32>()
                .threshold_crossings::<Checked, u32>(threshold)
                .threshold_runs::<Checked, u32>(threshold)
                .build();
            agree(
                label,
                &stream,
                activity,
                assembled,
                |p, x| p.update(x),
                Some((&|p, q| p.merge(q), Exactness::Exact)),
            );

            let config = FullMergeProfileConfig::new(bounds::<S>(), threshold);
            assert_eq!(
                (config.histogram_bounds(), config.threshold()),
                (bounds::<S>(), threshold)
            );
            let full: FullMergeProfile<6, Checked, S> = config.build();
            let assembled = OnlineBuilder::<S>::new()
                .extrema::<Checked, u32>()
                .moments::<Checked, u32>()
                .successive_difference::<Checked, u32>()
                .linear_histogram::<6, Checked, u32>(bounds::<S>())
                .threshold_crossings::<Checked, u32>(threshold)
                .threshold_runs::<Checked, u32>(threshold)
                .build();
            agree(
                label,
                &stream,
                full,
                assembled,
                |p, x| p.update(x),
                Some((&|p, q| p.merge(q), Exactness::Exact)),
            );

            let power: PowerOfTwoDistributionProfile<4, Checked, S> =
                power_of_two_distribution_profile();
            let assembled = OnlineBuilder::<S>::new()
                .extrema::<Checked, u32>()
                .moments::<Checked, u32>()
                .successive_difference::<Checked, u32>()
                .power_of_two_histogram::<4, Checked, u32>()
                .build();
            agree(
                label,
                &stream,
                power,
                assembled,
                |p, x| p.update(x),
                Some((&|p, q| p.merge(q), Exactness::Exact)),
            );

            let categorical: ExactCategoricalProfile<8, Checked, S> = exact_categorical_profile();
            let assembled = OnlineBuilder::<S>::new()
                .extrema::<Checked, u32>()
                .moments::<Checked, u32>()
                .successive_difference::<Checked, u32>()
                .exact_categorical::<8, Checked, u32>()
                .build();
            agree(
                label,
                &stream,
                categorical,
                assembled,
                |p, x| p.update(x),
                Some((&|p, q| p.merge(q), Exactness::Exact)),
            );

            let heavy: HeavyHittersProfile<3, Checked, S> = heavy_hitters_profile();
            let assembled = OnlineBuilder::<S>::new()
                .extrema::<Checked, u32>()
                .moments::<Checked, u32>()
                .successive_difference::<Checked, u32>()
                .heavy_hitters::<3, Checked, u32>()
                .build();
            agree(
                label,
                &stream,
                heavy,
                assembled,
                |p, x| p.update(x),
                Some((&|p, q| p.merge(q), Exactness::Approximate)),
            );
        }
    }

    /// The servo presets: the signed words.
    fn servo_presets<S: SignedWord + HigherMomentWord + HistogramWord + P2Word>() {
        let quantile = Quantile::new(1, 2).expect("valid");
        for (label, stream) in streams::<S>() {
            let servo: ServoAdaptiveProfile<
                3,
                4,
                16,
                4,
                8,
                7,
                Directional<Either>,
                Checked,
                ExpandOnly,
                S,
            > = servo_adaptive_profile(bounds::<S>(), quantile, transient()).expect("valid");
            let assembled = AdaptiveProcessor::<S, _, _, _, _, _, _, _, _>::new(
                EwVariance::<3, 16, NearestTiesAway, Checked, u32, S>::new(),
                HigherMoments::<Checked, u32, S>::new(),
                LagCorrelations::<4, Checked, u32, S>::new(),
                OrdinalDrift::<4, 16, Checked, u32, S>::new(),
                TransientIndicator::<3, 16, _, NearestTiesAway, Checked, u32, S>::new(transient())
                    .expect("valid"),
                RetunableHistogram::<8, Checked, ExpandOnly, u32, S>::new(bounds::<S>()),
                P2Quantile::<u32, S>::new(quantile).expect("valid"),
                CentroidHistogram::<7, Checked, u32, S>::new(),
            );
            agree(label, &stream, servo, assembled, |p, x| p.update(x), None);

            let shape: ServoIntervalShapeProfile<4, 7, Checked, S> = servo_interval_shape_profile();
            let assembled = AdaptiveProcessor::<S, _, _, _, _, _, _, _, _>::new(
                Disabled,
                HigherMoments::<Checked, u32, S>::new(),
                LagCorrelations::<4, Checked, u32, S>::new(),
                Disabled,
                Disabled,
                Disabled,
                Disabled,
                CentroidHistogram::<7, Checked, u32, S>::new(),
            );
            agree(
                label,
                &stream,
                shape,
                assembled,
                |p, x| p.update(x),
                Some((&|p, q| p.merge(q), Exactness::Approximate)),
            );
        }
        servo_descriptors::<S>();
        servo_failures_are_transactional::<S>();
    }

    /// Every servo descriptor field is the slot's own descriptor at the word.
    fn servo_descriptors<S: SignedWord + HigherMomentWord + HistogramWord + P2Word>() {
        let quantile = Quantile::new(1, 2).expect("valid");
        let _: ServoAdaptiveProfile<
            3,
            4,
            16,
            4,
            8,
            7,
            Directional<Either>,
            Checked,
            ExpandOnly,
            S,
        > = servo_adaptive_profile(bounds::<S>(), quantile, transient()).expect("valid");
        let descriptor =
            servo_adaptive_descriptor::<3, 4, 16, 4, 8, 7, ExpandOnly, S>(bounds::<S>(), quantile)
                .expect("valid");
        let ew = EwVariance::<3, 16, NearestTiesAway, Checked, u32, S>::new().descriptor();
        assert_eq!(ew_variance_descriptor::<S, u32>(3), ew);
        let transient_slot =
            TransientIndicator::<3, 16, _, NearestTiesAway, Checked, u32, S>::new(transient())
                .expect("valid");
        let expected = [
            ew,
            HigherMoments::<Checked, u32, S>::new().descriptor(),
            krabilorean::online::lag_correlations_descriptor::<S, u32>(),
            adaptive_ordinal_drift::<u32>(16),
            krabilorean::online::transient_descriptor::<S, u32>(3),
            RetunableHistogram::<8, Checked, ExpandOnly, u32, S>::new(bounds::<S>())
                .descriptor()
                .profile,
            P2Quantile::<u32, S>::new(quantile)
                .expect("valid")
                .descriptor()
                .profile,
            CentroidHistogram::<7, Checked, u32, S>::new().descriptor(),
        ];
        assert_eq!(descriptor.fields, expected);
        assert_eq!(descriptor.transient, None);
        assert_eq!(
            (
                descriptor.alpha_shift,
                descriptor.short_ordinal_samples,
                descriptor.long_ordinal_samples,
                descriptor.correlation_lags,
                descriptor.histogram_bins,
                descriptor.centroid_capacity,
                descriptor.quantile_numerator,
                descriptor.quantile_denominator.get(),
            ),
            (3, 4, 16, 4, 8, 7, 1, 2)
        );
        let configured = servo_adaptive_descriptor_with_transient::<
            3,
            4,
            16,
            4,
            8,
            7,
            _,
            Checked,
            ExpandOnly,
            S,
        >(bounds::<S>(), quantile, transient())
        .expect("valid");
        assert_eq!(configured.transient, Some(transient_slot.descriptor()));
        assert_eq!(configured.fields[4], transient_slot.descriptor().profile);
        let mut others = configured.fields;
        others[4] = expected[4];
        assert_eq!(others, expected);
    }

    /// A checked failure leaves the whole preset unchanged: one sample past the higher-moments
    /// population bound, and a merge past it.
    fn servo_failures_are_transactional<S: SignedWord + HigherMomentWord>() {
        let mut shape: ServoIntervalShapeProfile<4, 7, Checked, S> = servo_interval_shape_profile();
        for index in 0..MAX_PROVEN_HIGHER_MOMENT_SAMPLES {
            let sample = if index % 2 == 0 { S::MAX } else { S::MIN };
            shape.update(sample).expect("within the bound");
        }
        let full = shape;
        assert_eq!(shape.update(S::MAX), Err(Error::CapacityExceeded));
        assert_eq!(shape, full);
        let mut one: ServoIntervalShapeProfile<4, 7, Checked, S> = servo_interval_shape_profile();
        one.update(S::MIN).expect("one sample");
        let before = one;
        assert_eq!(one.merge(&full), Err(Error::CapacityExceeded));
        assert_eq!(one, before);
        // The interval history takes the shape preset at the word.
        let mut history =
            IntervalHistory::<ServoIntervalShapeProfile<4, 7, Checked, S>, 2, u32>::new(
                servo_interval_shape_profile(),
            );
        for sample in [S::MIN, S::MAX, S::MIN] {
            history.update(sample).expect("headroom");
        }
        history.rotate().expect("rotates");
        history.update(S::MAX).expect("headroom");
        let merged = history.merged_recent_with_active(1).expect("retained");
        let mut direct: ServoIntervalShapeProfile<4, 7, Checked, S> =
            servo_interval_shape_profile();
        for sample in [S::MIN, S::MAX, S::MIN, S::MAX] {
            direct.update(sample).expect("headroom");
        }
        assert_eq!(merged, direct);
    }

    /// A checked failure leaves an online preset unchanged: a full categorical table rejects a new
    /// value, and a merge that would overflow it.
    fn online_failures_are_transactional<S: MomentWord>() {
        let mut categorical: ExactCategoricalProfile<2, Checked, S> = exact_categorical_profile();
        categorical.update(S::MIN).expect("first value");
        categorical.update(S::MAX).expect("second value");
        let full = categorical;
        let third = S::try_from_i64(S::MIN.to_i64() + 1).expect("in range");
        assert!(categorical.update(third).is_err());
        assert_eq!(categorical, full);
        let mut other: ExactCategoricalProfile<2, Checked, S> = exact_categorical_profile();
        other.update(third).expect("one value");
        let before = other;
        assert!(other.merge(&full).is_err());
        assert_eq!(other, before);
    }

    #[test]
    fn the_online_presets_match_the_assembled_profiles() {
        fn at<S: MomentWord + HistogramWord>() {
            online_presets::<S>();
            online_failures_are_transactional::<S>();
        }
        at::<i8>();
        at::<i16>();
        at::<i32>();
        at::<u8>();
        at::<u16>();
        at::<u32>();
        at::<FixedI8<U4>>();
        at::<FixedI16<U8>>();
        at::<Q16>();
        at::<FixedU8<U4>>();
        at::<FixedU16<U8>>();
        at::<FixedU32<U16>>();
    }

    #[test]
    fn the_servo_presets_match_the_assembled_profiles() {
        servo_presets::<i8>();
        servo_presets::<i16>();
        servo_presets::<i32>();
        servo_presets::<FixedI8<U4>>();
        servo_presets::<FixedI16<U8>>();
        servo_presets::<Q16>();
    }

    #[test]
    fn the_full_resolution_power_of_two_preset_covers_every_word() {
        fn full<S: MomentWord + HistogramWord, const N: usize>() {
            assert_eq!(N, S::POWER_OF_TWO_CELLS);
            let mut profile: PowerOfTwoDistributionProfile<N, Checked, S> =
                power_of_two_distribution_profile();
            for sample in [S::MIN, S::MAX] {
                profile.update(sample).expect("update");
            }
            let snapshot = profile.snapshot();
            assert_eq!(snapshot.histogram.counts.len(), N);
            assert_eq!(snapshot.histogram.counts.iter().sum::<u32>(), 2);
        }
        full::<i8, { <i8 as HistogramWord>::POWER_OF_TWO_CELLS }>();
        full::<u8, { <u8 as HistogramWord>::POWER_OF_TWO_CELLS }>();
        full::<i16, { <i16 as HistogramWord>::POWER_OF_TWO_CELLS }>();
        full::<u16, { <u16 as HistogramWord>::POWER_OF_TWO_CELLS }>();
        full::<i32, { <i32 as HistogramWord>::POWER_OF_TWO_CELLS }>();
        full::<u32, { <u32 as HistogramWord>::POWER_OF_TWO_CELLS }>();
        full::<FixedI8<U4>, { <FixedI8<U4> as HistogramWord>::POWER_OF_TWO_CELLS }>();
        full::<FixedI16<U8>, { <FixedI16<U8> as HistogramWord>::POWER_OF_TWO_CELLS }>();
        full::<Q16, { <Q16 as HistogramWord>::POWER_OF_TWO_CELLS }>();
        full::<FixedU8<U4>, { <FixedU8<U4> as HistogramWord>::POWER_OF_TWO_CELLS }>();
        full::<FixedU16<U8>, { <FixedU16<U8> as HistogramWord>::POWER_OF_TWO_CELLS }>();
        full::<FixedU32<U16>, { <FixedU32<U16> as HistogramWord>::POWER_OF_TWO_CELLS }>();
    }

    /// The `i16` descriptors equal the fixed `i16` constants the presets are built from.
    #[test]
    fn the_i16_servo_descriptors_equal_the_constants() {
        let quantile = Quantile::new(1, 4).expect("valid");
        let constants = [
            adaptive_ew_variance(3),
            ADAPTIVE_HIGHER_MOMENTS,
            ADAPTIVE_LAG_CORRELATION,
            adaptive_ordinal_drift::<u32>(16),
            adaptive_transient(3),
            ADAPTIVE_RETUNABLE_HISTOGRAM,
            ADAPTIVE_P2_QUANTILE,
            ADAPTIVE_CENTROIDS,
        ];
        let descriptor = servo_adaptive_descriptor::<3, 4, 16, 4, 8, 7, ExpandOnly, i16>(
            bounds::<i16>(),
            quantile,
        )
        .expect("valid");
        assert_eq!(descriptor.fields, constants);
        let configured = servo_adaptive_descriptor_with_transient::<
            3,
            4,
            16,
            4,
            8,
            7,
            _,
            Checked,
            ExpandOnly,
            i16,
        >(bounds::<i16>(), quantile, transient())
        .expect("valid");
        let expected =
            TransientIndicator::<3, 16, _, NearestTiesAway, Checked, u32, i16>::new(transient())
                .expect("valid");
        assert_eq!(configured.transient, Some(expected.descriptor()));
        let mut others = configured.fields;
        others[4] = constants[4];
        assert_eq!(others, constants);
        assert_eq!(
            ew_variance_descriptor::<i16, u32>(3),
            adaptive_ew_variance(3)
        );
    }
}
