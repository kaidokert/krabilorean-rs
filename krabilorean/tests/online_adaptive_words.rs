//! Adaptive online families (`HigherMoments`, P² quantile, lag correlations, retunable and
//! centroid histograms) tested across admitted words at capacity bounds and over long streams.

mod common;

/// `HigherMoments` at the capacity bound of every word, the wide sums of the 32-bit words and the
/// descriptor ids. The in-crate tests check every word against a big-integer oracle on adversarial
/// streams; here the sums at the bound are checked against their closed form.
mod higher_moments {
    use super::common::big::Big;

    use krabilorean::Error;
    use krabilorean::arithmetic::{I256, U256};
    use krabilorean::online::{
        HigherMomentWord, HigherMoments, MAX_PROVEN_HIGHER_MOMENT_SAMPLES,
        higher_moments_descriptor,
    };
    use krabilorean::policy::{Checked, Saturating};

    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};

    /// A snapshot sum as a [`Big`].
    trait ToBig {
        fn to_big(self) -> Big;
    }

    impl ToBig for u64 {
        fn to_big(self) -> Big {
            Big::from_u128(self.into())
        }
    }

    impl ToBig for u128 {
        fn to_big(self) -> Big {
            Big::from_u128(self)
        }
    }

    impl ToBig for U256 {
        fn to_big(self) -> Big {
            Big::from_u128(self.high)
                .mul_power_of_two(128)
                .add(&Big::from_u128(self.low))
        }
    }

    /// An `I256` as a `Big`, through its magnitude.
    fn signed_to_big(value: I256) -> Big {
        let magnitude = value.unsigned_abs().to_big();
        if value.is_negative() {
            magnitude.negated()
        } else {
            magnitude
        }
    }

    /// `count_a * a^power + count_b * b^power`.
    fn power_sum(a: i64, count_a: u128, b: i64, count_b: u128, power: u32) -> Big {
        let term = |x: i64, count: u128| {
            Big::from_i128(x.into())
                .pow(power)
                .mul(&Big::from_u128(count))
        };
        term(a, count_a).add(&term(b, count_b))
    }

    /// `2^14` samples at the word's extremes keep exact power sums, and one more sample, a merge
    /// past the bound or a merge of halves that together pass it is reported as `CapacityExceeded`
    /// with the state left as it was, under either policy.
    fn at_the_bound<
        S: HigherMomentWord,
        O: krabilorean::policy::OverflowPolicy + PartialEq + core::fmt::Debug,
    >()
    where
        S::SquareSum: ToBig,
        S::FourthPowerSum: ToBig,
    {
        let (min, max) = (S::MIN, S::MAX);
        let cap = MAX_PROVEN_HIGHER_MOMENT_SAMPLES as usize;
        // Mostly the larger magnitude, so the power sums approach their bounds; a few of the other
        // extreme keep the variance and the third central term large.
        let larger = if S::MIN.to_i64().unsigned_abs() > S::MAX.to_i64().unsigned_abs() {
            min
        } else {
            max
        };
        let other = if larger == min { max } else { min };
        let values: Vec<S> = (0..cap)
            .map(|i| if i % 64 == 0 { other } else { larger })
            .collect();
        let others = cap.div_ceil(64) as u128;
        let sums = |power| {
            power_sum(
                larger.to_i64(),
                cap as u128 - others,
                other.to_i64(),
                others,
                power,
            )
        };

        let mut full = HigherMoments::<O, u32, S>::new();
        let mut half = HigherMoments::<O, u32, S>::new();
        let mut rest = HigherMoments::<O, u32, S>::new();
        for (index, &value) in values.iter().enumerate() {
            full.update(value).unwrap();
            if index < cap / 2 {
                half.update(value).unwrap();
            } else {
                rest.update(value).unwrap();
            }
        }
        let snapshot = full.snapshot().expect("non-empty");
        assert!(!snapshot.quality.is_saturated(), "{}", S::NAME);
        assert_eq!(snapshot.samples.get() as usize, cap, "{}", S::NAME);
        assert_eq!(
            Big::from_i128(snapshot.sum.into()),
            sums(1),
            "{}: sum",
            S::NAME
        );
        assert_eq!(
            snapshot.sum_of_squares.to_big(),
            sums(2),
            "{}: squares",
            S::NAME
        );
        assert_eq!(
            signed_to_big(snapshot.sum_of_cubes.into()),
            sums(3),
            "{}: cubes",
            S::NAME
        );
        assert_eq!(
            snapshot.sum_of_fourth_powers.to_big(),
            sums(4),
            "{}: fourth",
            S::NAME
        );
        let mut merged = half;
        merged.merge(&rest).unwrap();
        assert_eq!(merged, full, "{}: halves merged at the bound", S::NAME);

        let before = full;
        assert_eq!(
            full.update(larger),
            Err(Error::CapacityExceeded),
            "{}",
            S::NAME
        );
        assert_eq!(
            full,
            before,
            "{}: a refused sample changes nothing",
            S::NAME
        );
        let mut one = HigherMoments::<O, u32, S>::new();
        one.update(other).unwrap();
        assert_eq!(
            full.merge(&one),
            Err(Error::CapacityExceeded),
            "{}",
            S::NAME
        );
        assert_eq!(full, before, "{}: a refused merge changes nothing", S::NAME);
        let mut short = half;
        let short_before = short;
        let mut over = rest;
        over.update(larger).unwrap();
        assert_eq!(
            short.merge(&over),
            Err(Error::CapacityExceeded),
            "{}",
            S::NAME
        );
        assert_eq!(
            short,
            short_before,
            "{}: a refused merge changes nothing",
            S::NAME
        );
    }

    fn at_the_bound_under_both_policies<S: HigherMomentWord>()
    where
        S::SquareSum: ToBig,
        S::FourthPowerSum: ToBig,
    {
        at_the_bound::<S, Checked>();
        at_the_bound::<S, Saturating>();
    }

    #[test]
    fn every_word_is_exact_up_to_the_bound_and_refuses_past_it() {
        at_the_bound_under_both_policies::<i8>();
        at_the_bound_under_both_policies::<i16>();
        at_the_bound_under_both_policies::<i32>();
        at_the_bound_under_both_policies::<u8>();
        at_the_bound_under_both_policies::<u16>();
        at_the_bound_under_both_policies::<u32>();
        at_the_bound_under_both_policies::<FixedI8<U4>>();
        at_the_bound_under_both_policies::<FixedI16<U8>>();
        at_the_bound_under_both_policies::<FixedI32<U16>>();
        at_the_bound_under_both_policies::<FixedU8<U4>>();
        at_the_bound_under_both_policies::<FixedU16<U8>>();
        at_the_bound_under_both_policies::<FixedU32<U16>>();
    }

    #[test]
    fn the_32_bit_words_keep_the_wide_sums_and_the_others_keep_their_layout() {
        use core::mem::size_of;
        // The 8- and 16-bit words keep the `i16` layout.
        let narrow = size_of::<HigherMoments<Checked, u32, i16>>();
        assert_eq!(size_of::<HigherMoments<Checked, u32, i8>>(), narrow);
        assert_eq!(size_of::<HigherMoments<Checked, u32, u16>>(), narrow);
        assert_eq!(
            size_of::<HigherMoments<Checked, u32, FixedI16<U8>>>(),
            narrow
        );
        // A 32-bit word's fourth-power sum passes `u128` at the bound.
        let mut moments = HigherMoments::<Checked, u32, u32>::new();
        for _ in 0..2 {
            moments.update(u32::MAX).unwrap();
        }
        let fourth = moments.snapshot().expect("non-empty").sum_of_fourth_powers;
        assert_eq!(fourth.to_u128(), None);
        assert_eq!(
            fourth.to_big(),
            Big::from_u128(u32::MAX.into())
                .pow(4)
                .mul(&Big::from_u128(2))
        );
        // The 32-bit words keep the cube sum in two signed limbs, exact on both sides of zero.
        let cubes: I256 = moments.snapshot().expect("non-empty").sum_of_cubes;
        assert_eq!(
            signed_to_big(cubes),
            Big::from_u128(u32::MAX.into())
                .pow(3)
                .mul(&Big::from_u128(2))
        );
        let mut negative = HigherMoments::<Checked, u32, i32>::new();
        for _ in 0..3 {
            negative.update(i32::MIN).unwrap();
        }
        let cubes: I256 = negative.snapshot().expect("non-empty").sum_of_cubes;
        assert!(cubes.is_negative());
        assert_eq!(
            signed_to_big(cubes),
            Big::from_u128(1 << 31)
                .pow(3)
                .mul(&Big::from_u128(3))
                .negated()
        );
    }

    #[test]
    fn ids_carry_the_word_and_the_counter() {
        assert_eq!(
            higher_moments_descriptor::<i16, u32>().id,
            "org.krabilorean/online/population-skewness-excess-kurtosis/i16-u32-q16/v1"
        );
        assert_eq!(
            higher_moments_descriptor::<i32, u32>().id,
            "org.krabilorean/online/population-skewness-excess-kurtosis/i32-u32-q16/v1"
        );
        assert_eq!(
            higher_moments_descriptor::<FixedU32<U16>, u32>().id,
            "org.krabilorean/online/population-skewness-excess-kurtosis/u32q16-u32-q16/v1"
        );
        assert_eq!(
            HigherMoments::<Checked, u32, u8>::new().descriptor(),
            higher_moments_descriptor::<u8, u32>()
        );
    }
}

/// `P2Quantile` descriptors at every integer and fixed-point word, and cross-word identity: the
/// same values give the same snapshot up to `fractional_bits` at every word that holds them. The
/// in-crate tests check every word against an exact rational oracle.
mod p2_quantile {
    use super::common::lcg::lcg64;

    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};
    use krabilorean::distribution::Quantile;
    use krabilorean::metadata::{ADAPTIVE_P2_QUANTILE, Representation};
    use krabilorean::online::{P2Quantile, P2QuantileSnapshot, P2Word, p2_quantile_descriptor};

    const QUANTILES: [(u32, u32); 5] = [(1, 2), (1, 10), (9, 10), (1, 100), (999, 1000)];

    /// Streams over `[min, max]`: warm-up with ties, alternating extremes, a ramp and a
    /// pseudo-random run.
    fn streams(min: i128, max: i128) -> Vec<Vec<i128>> {
        let span = max - min;
        let mid = min + span / 2;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let random = (0..600)
            .map(|_| {
                state = lcg64(state);
                min + i128::from(state >> 11) % (span + 1)
            })
            .collect();
        vec![
            vec![min, min, max, max, mid],
            (0..300)
                .map(|i| if i % 2 == 0 { min } else { max })
                .collect(),
            (0..200).map(|i| min + span * i / 199).collect(),
            random,
        ]
    }

    /// The snapshot after every sample of `values` at word `S`.
    fn run<S: P2Word>(
        values: &[i128],
        (numerator, denominator): (u32, u32),
        word: impl Fn(i128) -> S,
    ) -> Vec<P2QuantileSnapshot<u32>> {
        let quantile = Quantile::new(numerator, denominator).unwrap();
        let mut estimator = P2Quantile::<u32, S>::new(quantile).unwrap();
        values
            .iter()
            .map(|&value| {
                estimator.update(word(value)).unwrap();
                estimator.snapshot().unwrap()
            })
            .collect()
    }

    /// Relabels snapshots of a fixed-point word in the integer word's Q16 units.
    fn as_q16(
        snapshots: Vec<P2QuantileSnapshot<u32>>,
        expected_bits: u32,
    ) -> Vec<P2QuantileSnapshot<u32>> {
        snapshots
            .into_iter()
            .map(|s| {
                assert_eq!(s.fractional_bits, expected_bits);
                P2QuantileSnapshot {
                    fractional_bits: 16,
                    ..s
                }
            })
            .collect()
    }

    /// Signed words and the fixed-point `i8` word on values in `i8`, unsigned words and the
    /// fixed-point `u32` word on values in `u8`, all against the `i16` estimator.
    #[test]
    fn every_word_agrees_on_shared_values() {
        for quantile in QUANTILES {
            for values in streams(-128, 127) {
                let i16_run = run::<i16>(&values, quantile, |x| x as i16);
                assert_eq!(run::<i8>(&values, quantile, |x| x as i8), i16_run);
                assert_eq!(run::<i32>(&values, quantile, |x| x as i32), i16_run);
                assert_eq!(
                    as_q16(
                        run::<FixedI8<U4>>(&values, quantile, |x| FixedI8::from_bits(x as i8)),
                        20,
                    ),
                    i16_run
                );
            }
            for values in streams(0, 255) {
                let i16_run = run::<i16>(&values, quantile, |x| x as i16);
                assert_eq!(run::<u8>(&values, quantile, |x| x as u8), i16_run);
                assert_eq!(run::<u16>(&values, quantile, |x| x as u16), i16_run);
                assert_eq!(run::<u32>(&values, quantile, |x| x as u32), i16_run);
                assert_eq!(
                    as_q16(
                        run::<FixedU32<U16>>(&values, quantile, |x| FixedU32::from_bits(x as u32)),
                        32,
                    ),
                    i16_run
                );
            }
        }
    }

    macro_rules! descriptor_case {
        ($name:ident, $word:ty, $frac:expr, $id:literal) => {
            #[test]
            fn $name() {
                let quantile = Quantile::new(1, 2).unwrap();
                let estimator = P2Quantile::<u32, $word>::new(quantile).unwrap();
                let descriptor = estimator.descriptor();
                assert_eq!(descriptor.profile, p2_quantile_descriptor::<$word, u32>());
                assert_eq!(descriptor.quantile, quantile);
                assert_eq!(descriptor.profile.id, $id);
                let frac: u32 = $frac;
                assert_eq!(
                    descriptor.profile.representation,
                    Representation::SignedQ {
                        fractional_bits: 16 + frac
                    }
                );
            }
        };
    }

    descriptor_case!(
        i8_descriptor,
        i8,
        0,
        "org.krabilorean/online/p2-quantile/i8-u32-q16/v2"
    );
    descriptor_case!(
        i16_descriptor,
        i16,
        0,
        "org.krabilorean/online/p2-quantile/i16-u32-q16/v2"
    );
    descriptor_case!(
        i32_descriptor,
        i32,
        0,
        "org.krabilorean/online/p2-quantile/i32-u32-q16/v2"
    );
    descriptor_case!(
        u8_descriptor,
        u8,
        0,
        "org.krabilorean/online/p2-quantile/u8-u32-q16/v2"
    );
    descriptor_case!(
        u16_descriptor,
        u16,
        0,
        "org.krabilorean/online/p2-quantile/u16-u32-q16/v2"
    );
    descriptor_case!(
        u32_descriptor,
        u32,
        0,
        "org.krabilorean/online/p2-quantile/u32-u32-q16/v2"
    );
    descriptor_case!(
        fixed_i8_descriptor,
        FixedI8<U4>,
        4,
        "org.krabilorean/online/p2-quantile/i8q4-u32-q16/v2"
    );
    descriptor_case!(
        fixed_i16_descriptor,
        FixedI16<U8>,
        8,
        "org.krabilorean/online/p2-quantile/i16q8-u32-q16/v2"
    );
    descriptor_case!(
        fixed_i32_descriptor,
        FixedI32<U16>,
        16,
        "org.krabilorean/online/p2-quantile/i32q16-u32-q16/v2"
    );
    descriptor_case!(
        fixed_u8_descriptor,
        FixedU8<U4>,
        4,
        "org.krabilorean/online/p2-quantile/u8q4-u32-q16/v2"
    );
    descriptor_case!(
        fixed_u16_descriptor,
        FixedU16<U8>,
        8,
        "org.krabilorean/online/p2-quantile/u16q8-u32-q16/v2"
    );
    descriptor_case!(
        fixed_u32_descriptor,
        FixedU32<U16>,
        16,
        "org.krabilorean/online/p2-quantile/u32q16-u32-q16/v2"
    );

    /// The `i16` estimator counted in `u32` reports the adaptive profile's P² descriptor.
    #[test]
    fn the_i16_estimator_has_the_adaptive_descriptor() {
        let quantile = Quantile::new(1, 2).unwrap();
        let estimator = P2Quantile::<u32, i16>::new(quantile).unwrap();
        assert_eq!(estimator.descriptor().profile, ADAPTIVE_P2_QUANTILE);
        assert_eq!(estimator.descriptor().quantile, quantile);
    }
}

/// `LagCorrelations` at `i16` and `i32`: the windowed autocorrelation on the same data, identity of
/// the two words on full-range `i16` signals, and a wide floating-point oracle at `i32`.
mod lag_correlations {
    use super::common::lcg::lcg64;

    use krabilorean::online::{LagCorrelationSnapshot, LagCorrelations};
    use krabilorean::policy::Checked;
    use krabilorean::sample::SignedWord;
    use krabilorean::view::FunctionView;
    use krabilorean::windowed::{AutocorrelationUndefined, CompactProfile, CompactWorkspace};

    const Q30: f64 = (1_u64 << 30) as f64;

    /// Deterministic full-range pseudo-random words (64-bit LCG, high bits).
    fn lcg(seed: u64) -> impl Iterator<Item = u64> {
        let mut state = seed;
        core::iter::from_fn(move || {
            state = lcg64(state);
            Some(state >> 16)
        })
    }

    /// Adversarial `i16` signals of `len` samples.
    fn signals(len: usize) -> Vec<(&'static str, Vec<i16>)> {
        let noise: Vec<i16> = lcg(7).take(len).map(|v| v as i16).collect();
        vec![
            ("noise", noise.clone()),
            (
                "smoothed noise",
                noise
                    .windows(4)
                    .map(|w| (w.iter().map(|&v| i32::from(v)).sum::<i32>() / 4) as i16)
                    .chain(core::iter::repeat_n(0, 3))
                    .collect(),
            ),
            (
                "triangle",
                (0..len)
                    .map(|i| ((i % 64) as i16 - 32).abs() * 1000 - 16_000)
                    .collect(),
            ),
            (
                "alternating extremes",
                (0..len)
                    .map(|i| if i % 2 == 0 { i16::MIN } else { i16::MAX })
                    .collect(),
            ),
            (
                "ramp",
                (0..len).map(|i| (i as i16) * 100 - 12_800).collect(),
            ),
            (
                "impulse train",
                (0..len)
                    .map(|i| if i % 16 == 5 { i16::MAX } else { 0 })
                    .collect(),
            ),
            (
                "regime change",
                (0..len)
                    .map(|i| {
                        if i < len / 2 {
                            -3 + (i % 3) as i16
                        } else {
                            20_000 + (i % 5) as i16
                        }
                    })
                    .collect(),
            ),
            (
                "near-constant",
                (0..len).map(|i| 1_234 + i16::from(i % 7 == 0)).collect(),
            ),
        ]
    }

    fn online_lag_one<S: SignedWord>(samples: &[S]) -> LagCorrelationSnapshot<u32, S> {
        let mut lags = LagCorrelations::<1, Checked, u32, S>::new();
        for &sample in samples {
            lags.update(sample).expect("checked update");
        }
        lags.snapshot()[0]
    }

    fn windowed_lag_one(samples: &[i16]) -> Result<i32, AutocorrelationUndefined> {
        let profile = CompactProfile::<256, 1, u16, i16>::new([1]).expect("valid lag");
        let mut workspace = CompactWorkspace::new();
        let result = profile
            .evaluate(
                &FunctionView::new(samples.len(), |i| samples.get(i).copied()),
                &mut workspace,
            )
            .expect("evaluable window");
        result.autocorrelation.values_q30.map(|values| values[0])
    }

    /// The two estimators differ by construction. The windowed value centres both factors on the
    /// whole-window mean and divides by the lag-0 energy. The online value is the Pearson correlation
    /// of the `(x[t-1], x[t])` pairs, each side with its own mean and energy. They converge as the
    /// window grows. On these 256-sample signals they differ by at most `3 / n`. A ramp reaches it
    /// exactly, in closed form: its online value is 1 and its windowed value `1 - 3 / n`. The
    /// envelope is checked on these signals only; it is not a bound proven for every input.
    #[test]
    fn online_lag_one_tracks_the_windowed_autocorrelation() {
        const LEN: usize = 256;
        let envelope = 3.0 / LEN as f64 + 2.0 / Q30;
        for (name, samples) in signals(LEN) {
            let online = online_lag_one(&samples);
            let windowed = windowed_lag_one(&samples).expect("varied window");
            let online = f64::from(online.correlation_q30.expect("varied pairs")) / Q30;
            let windowed = f64::from(windowed) / Q30;
            assert!(
                (online - windowed).abs() <= envelope,
                "{name}: online {online} windowed {windowed}"
            );
        }
    }

    #[test]
    fn constant_signals_are_undefined_on_both_paths() {
        for value in [i16::MIN, -1, 0, 1, i16::MAX] {
            let samples = [value; 64];
            assert_eq!(online_lag_one(&samples).correlation_q30, None);
            assert_eq!(
                windowed_lag_one(&samples),
                Err(AutocorrelationUndefined::ZeroVariance)
            );
        }
    }

    /// The snapshot widened to `i128`/`u128`, so snapshots of different words compare directly.
    fn widened<S: SignedWord>(
        snapshot: &LagCorrelationSnapshot<u32, S>,
    ) -> (usize, u32, i128, i128, u128, u128, i128, Option<i32>) {
        (
            snapshot.lag.get(),
            snapshot.pairs,
            snapshot.older_sum.into(),
            snapshot.newer_sum.into(),
            snapshot.older_sum_of_squares.into(),
            snapshot.newer_sum_of_squares.into(),
            snapshot.product_sum.into(),
            snapshot.correlation_q30,
        )
    }

    fn snapshots<S: SignedWord, const LAGS: usize>(
        samples: &[S],
    ) -> [LagCorrelationSnapshot<u32, S>; LAGS] {
        let mut lags = LagCorrelations::<LAGS, Checked, u32, S>::new();
        for &sample in samples {
            lags.update(sample).expect("checked update");
        }
        lags.snapshot()
    }

    /// Full-range `i16` signals give the same sums and the same correlation at `i32`. The in-crate
    /// tests pin `i8`, `i32` and the fixed-point words to `i16` only on values that fit `i8`.
    #[test]
    fn i32_matches_i16_on_full_range_i16_signals() {
        for (name, samples) in signals(256) {
            let wide: Vec<i32> = samples.iter().map(|&v| i32::from(v)).collect();
            let at_i16 = snapshots::<i16, 3>(&samples);
            let at_i32 = snapshots::<i32, 3>(&wide);
            for lag in 0..3 {
                assert_eq!(
                    widened(&at_i32[lag]),
                    widened(&at_i16[lag]),
                    "{name} lag {}",
                    lag + 1
                );
            }
        }
    }

    /// Mean-centred Pearson correlation of the lag-`lag` pairs, in two passes over `f64`.
    fn pearson_oracle(samples: &[i32], lag: usize) -> f64 {
        let older = &samples[..samples.len() - lag];
        let newer = &samples[lag..];
        let n = older.len() as f64;
        let older_mean = older.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let newer_mean = newer.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let (mut covariance, mut older_energy, mut newer_energy) = (0.0, 0.0, 0.0);
        for (&a, &b) in older.iter().zip(newer) {
            let (a, b) = (f64::from(a) - older_mean, f64::from(b) - newer_mean);
            covariance += a * b;
            older_energy += a * a;
            newer_energy += b * b;
        }
        covariance / (older_energy * newer_energy).sqrt()
    }

    /// Full-scale `i32` streams: the sums are exact against `i128`, and the correlation matches the
    /// oracle. With 2^18 full-scale samples each variation passes `2^96`, so the pre-shift that only
    /// `i32` reaches is exercised.
    #[test]
    fn full_scale_i32_matches_exact_sums_and_the_oracle() {
        const LEN: usize = 1 << 18;
        let noise: Vec<i32> = lcg(23).take(LEN).map(|v| v as i32).collect();
        let saw: Vec<i32> = (0..LEN)
            .map(|i| ((i % 1000) as i64 * (i64::from(u32::MAX) / 999) + i64::from(i32::MIN)) as i32)
            .collect();
        let alternating: Vec<i32> = (0..LEN)
            .map(|i| if i % 2 == 0 { i32::MIN } else { i32::MAX })
            .collect();
        for (name, samples) in [("noise", noise), ("saw", saw), ("alternating", alternating)] {
            let snapshot = snapshots::<i32, 2>(&samples);
            for lag in 1..=2 {
                let got = &snapshot[lag - 1];
                let older = &samples[..LEN - lag];
                let newer = &samples[lag..];
                let sum = |v: &[i32]| v.iter().map(|&x| i128::from(x)).sum::<i128>();
                let squares = |v: &[i32]| {
                    v.iter()
                        .map(|&x| i128::from(x).pow(2) as u128)
                        .sum::<u128>()
                };
                let products: i128 = older
                    .iter()
                    .zip(newer)
                    .map(|(&a, &b)| i128::from(a) * i128::from(b))
                    .sum();
                assert_eq!(got.pairs as usize, LEN - lag, "{name}");
                assert_eq!(i128::from(got.older_sum), sum(older), "{name}");
                assert_eq!(i128::from(got.newer_sum), sum(newer), "{name}");
                assert_eq!(got.older_sum_of_squares, squares(older), "{name}");
                assert_eq!(got.newer_sum_of_squares, squares(newer), "{name}");
                assert_eq!(got.product_sum, products, "{name}");
                let variation =
                    (LEN - lag) as u128 * squares(older) - sum(older).unsigned_abs().pow(2);
                assert!(
                    variation >= 1 << 96,
                    "{name}: the pre-shift path is not exercised"
                );
                let actual = f64::from(got.correlation_q30.expect("varied pairs")) / Q30;
                let oracle = pearson_oracle(&samples, lag);
                assert!(
                    (actual - oracle).abs() < 4.0 / Q30,
                    "{name} lag {lag}: {actual} vs {oracle}"
                );
            }
        }
    }
}

/// Raw-value conversions and the stream shared by the retunable and centroid histograms.
mod raw_values {
    use super::common::lcg::lcg64;
    use krabilorean::sample::SampleWord;

    pub fn value<S: SampleWord>(raw: i128) -> S {
        S::try_from_i64(i64::try_from(raw).expect("i64")).expect("in the word")
    }
    pub fn raw<S: SampleWord>(sample: S) -> i128 {
        i128::from(sample.to_i64())
    }

    /// A deterministic stream spread over `[lo, hi]`, with both ends, repeats and plateaus.
    pub fn stream(lo: i128, hi: i128, length: usize, seed: u64) -> Vec<i128> {
        let mut state = seed;
        let span = (hi - lo) as u128 + 1;
        (0..length)
            .map(|index| {
                state = lcg64(state);
                match index % 11 {
                    0 => lo,
                    1 => hi,
                    2..=4 => lo + ((u128::from(state >> 11) % span) as i128) / 64,
                    _ => lo + (u128::from(state >> 11) % span) as i128,
                }
            })
            .collect()
    }
}

/// `RetunableHistogram` at every integer word and three fixed-point words over long streams.
///
/// Each epoch's counts, tails and bin bounds match the word-generic `LinearHistogram` with the same
/// bounds, the completed epoch reports them with the observed extrema, and the next bounds cover
/// the observations under every policy, and `HysteresisMargin` keeps its bounds while a narrow
/// stream stays inside the band. The in-crate tests check every policy's next bounds at
/// every word against an `i128` model.
mod retunable_histogram {
    use super::raw_values::{raw, stream, value};

    use const_fixed::types::extra::{U8, U16, U24};
    use const_fixed::{FixedI16, FixedI32, FixedU32};
    use krabilorean::Error;
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::metadata::ADAPTIVE_RETUNABLE_HISTOGRAM;
    use krabilorean::online::{
        AdaptiveProcessor, Disabled, ExpandOnly, HysteresisMargin, LinearHistogram, Margin,
        RetunableHistogram, RetunePolicy, retunable_histogram_descriptor,
    };
    use krabilorean::policy::Checked;
    use krabilorean::sample::HistogramWord;

    /// Runs four epochs of `samples` chunks through one policy and returns the bounds of each
    /// epoch, the initial ones first.
    fn epochs<S: HistogramWord, P: RetunePolicy>(
        initial: (i128, i128),
        samples: &[i128],
    ) -> Vec<(i128, i128)> {
        const BINS: usize = 7;
        let bounds =
            HistogramBounds::new(value::<S>(initial.0), value::<S>(initial.1)).expect("bounds");
        let mut histogram = RetunableHistogram::<BINS, Checked, P, u32, S>::new(bounds);
        let mut history = vec![initial];
        for (epoch, chunk) in samples.chunks(samples.len() / 4).enumerate() {
            let current = histogram.bounds();
            let mut linear = LinearHistogram::<BINS, Checked, u32, S>::new(current);
            for &x in chunk {
                histogram.update(value(x)).expect("update");
                linear.update(value(x)).expect("update");
            }
            let observed = (
                *chunk.iter().min().expect("non-empty"),
                *chunk.iter().max().expect("non-empty"),
            );
            let snapshot = histogram.snapshot();
            let reference = linear.snapshot();
            assert_eq!(snapshot.epoch, epoch as u32);
            assert_eq!(
                (snapshot.counts, snapshot.below, snapshot.above),
                (reference.counts, reference.below, reference.above)
            );
            for bin in 0..BINS {
                assert_eq!(snapshot.bin_bounds(bin), reference.bin_bounds(bin));
            }
            assert_eq!(snapshot.samples as usize, chunk.len());
            assert_eq!(
                snapshot.observed.map(|b| (raw(b.lower()), raw(b.upper()))),
                Some(observed)
            );
            let counts = *reference.counts;

            let outcome = histogram.complete_epoch().expect("non-empty epoch");
            assert_eq!(outcome.completed.counts, counts);
            assert_eq!(
                (
                    raw(outcome.completed.observed.lower()),
                    raw(outcome.completed.observed.upper())
                ),
                observed
            );
            let next = (
                raw(outcome.next_bounds.lower()),
                raw(outcome.next_bounds.upper()),
            );
            assert!(
                next.0 <= observed.0 && observed.1 <= next.1,
                "epoch {epoch}"
            );
            assert_eq!(histogram.bounds(), outcome.next_bounds);
            assert_eq!(
                outcome.bounds_changed,
                next != (raw(current.lower()), raw(current.upper()))
            );
            assert_eq!(outcome.next_epoch, epoch as u32 + 1);
            assert_eq!(
                histogram.snapshot().samples,
                0,
                "the new epoch starts empty"
            );
            history.push(next);
        }
        history
    }

    fn retunable_every_policy<S: HistogramWord>() {
        let (lo, hi) = (raw(S::MIN), raw(S::MAX));
        let quarter = (hi - lo) / 4;
        let initial = (lo + quarter, hi - quarter);
        for seed in [3, 17] {
            // The whole range, so margins reach the word's limits.
            let wide = stream(lo, hi, 400, seed);
            let expanded = epochs::<S, ExpandOnly>(initial, &wide);
            assert_eq!(
                expanded.last(),
                Some(&(lo.min(initial.0), hi.max(initial.1)))
            );
            epochs::<S, Margin<25>>(initial, &wide);
            epochs::<S, Margin<100>>(initial, &wide);
            epochs::<S, HysteresisMargin<10, 20>>(initial, &wide);
            // A narrow middle band, so hysteresis keeps its bounds and margins stay inside the word.
            let narrow = stream(
                lo + quarter + quarter / 2,
                hi - quarter - quarter / 2,
                400,
                seed,
            );
            let kept = epochs::<S, HysteresisMargin<10, 20>>(initial, &narrow);
            assert!(kept.windows(2).any(|pair| pair[0] == pair[1]), "{kept:?}");
            epochs::<S, Margin<5>>(initial, &narrow);
        }

        // Merge needs equal bounds and epoch, and rejects otherwise without changing state.
        let wrap = |h| {
            AdaptiveProcessor::<S, _, _, _, _, _, _, _, _>::new(
                Disabled, Disabled, Disabled, Disabled, Disabled, h, Disabled, Disabled,
            )
        };
        let bounds = HistogramBounds::new(value::<S>(lo), value::<S>(hi)).expect("bounds");
        let narrower = HistogramBounds::new(value::<S>(lo), value::<S>(hi - 1)).expect("bounds");
        let mut left = RetunableHistogram::<4, Checked, ExpandOnly, u32, S>::new(bounds);
        let right = RetunableHistogram::<4, Checked, ExpandOnly, u32, S>::new(narrower);
        left.update(S::MAX).expect("update");
        let mut left_proc = wrap(left);
        let before = left_proc;
        assert_eq!(
            left_proc.merge(&wrap(right)),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(left_proc, before);
        let mut same = RetunableHistogram::<4, Checked, ExpandOnly, u32, S>::new(bounds);
        same.update(S::MIN).expect("update");
        left_proc.merge(&wrap(same)).expect("same bounds and epoch");
        let snapshot = left_proc.snapshot().histogram;
        assert_eq!(
            (
                snapshot.samples,
                snapshot.observed.map(|b| b.lower()),
                snapshot.observed.map(|b| b.upper())
            ),
            (2, Some(S::MIN), Some(S::MAX))
        );
        assert_eq!(snapshot.counts, &[1, 0, 0, 1]);

        // Completing an empty epoch is an error and changes nothing.
        let mut empty = RetunableHistogram::<4, Checked, ExpandOnly, u32, S>::new(bounds);
        let before = empty;
        assert_eq!(empty.complete_epoch(), Err(Error::EmptyInput));
        assert_eq!(empty, before);
    }

    #[test]
    fn integer_words() {
        retunable_every_policy::<i32>();
        retunable_every_policy::<u32>();
        retunable_every_policy::<i16>();
        retunable_every_policy::<i8>();
        retunable_every_policy::<u8>();
        retunable_every_policy::<u16>();
    }

    #[test]
    fn fixed_point_words() {
        retunable_every_policy::<FixedI32<U16>>();
        retunable_every_policy::<FixedU32<U24>>();
        retunable_every_policy::<FixedI16<U8>>();
    }

    /// A fixed-point word gives exactly the integer word's counts and next bounds for the same raw
    /// bits.
    #[test]
    fn fixed_point_is_raw_bit_identical() {
        let samples = stream(i128::from(i32::MIN), i128::from(i32::MAX), 200, 7);
        let bounds = HistogramBounds::new(-1_000_000_i32, 1_000_000).expect("bounds");
        let fixed_bounds = HistogramBounds::new(
            FixedI32::<U16>::from_bits(-1_000_000),
            FixedI32::<U16>::from_bits(1_000_000),
        )
        .expect("bounds");
        let mut integer = RetunableHistogram::<5, Checked, Margin<10>, u32, i32>::new(bounds);
        let mut fixed =
            RetunableHistogram::<5, Checked, Margin<10>, u32, FixedI32<U16>>::new(fixed_bounds);
        for &x in &samples {
            let bits = i32::try_from(x).expect("i32");
            integer.update(bits).expect("update");
            fixed.update(FixedI32::from_bits(bits)).expect("update");
        }
        assert_eq!(integer.snapshot().counts, fixed.snapshot().counts);
        let a = integer.complete_epoch().expect("non-empty");
        let b = fixed.complete_epoch().expect("non-empty");
        assert_eq!(a.next_bounds.lower(), b.next_bounds.lower().to_bits());
        assert_eq!(a.next_bounds.upper(), b.next_bounds.upper().to_bits());
    }

    #[test]
    fn descriptors_carry_the_word() {
        assert_eq!(
            retunable_histogram_descriptor::<i16, u32>(),
            ADAPTIVE_RETUNABLE_HISTOGRAM,
            "the i16 constant is the generic form"
        );
        assert_eq!(
            ADAPTIVE_RETUNABLE_HISTOGRAM.id,
            "org.krabilorean/online/retunable-linear-histogram/epoch-i16-u32/v1"
        );
        assert_eq!(
            retunable_histogram_descriptor::<i32, u32>().id,
            "org.krabilorean/online/retunable-linear-histogram/epoch-i32-u32/v1"
        );
        assert_eq!(
            retunable_histogram_descriptor::<u32, u32>().id,
            "org.krabilorean/online/retunable-linear-histogram/epoch-u32-u32/v1"
        );
        let histogram = RetunableHistogram::<4, Checked, ExpandOnly, u32, i32>::new(
            HistogramBounds::new(0, 9).expect("bounds"),
        );
        assert_eq!(
            histogram.descriptor().profile,
            retunable_histogram_descriptor::<i32, u32>()
        );
    }
}

/// `CentroidHistogram` at every integer word and three fixed-point words: a closest-pair midpoint
/// that collides with the incoming sample, and the extreme centers. The expected centroids are
/// worked out by hand from the closest-pair-merge contract: sorted Q16 centers of the word's raw
/// values, the closest adjacent pair (lowest on ties) merging into the count-weighted mean rounded
/// to nearest with ties away from zero. The in-crate tests check random streams against an `i128`
/// model, merges and raw-bit identity.
mod centroid_histogram {
    use super::raw_values::{raw, value};

    use const_fixed::types::extra::{U8, U16, U24};
    use const_fixed::{FixedI16, FixedI32, FixedU32};
    use krabilorean::Quality;
    use krabilorean::metadata::{ADAPTIVE_CENTROIDS, Representation};
    use krabilorean::online::{CentroidHistogram, adaptive_centroids_descriptor};
    use krabilorean::policy::Checked;
    use krabilorean::sample::SampleWord;

    /// Feeds `samples` to a three-centroid histogram and checks the `(center_q16, count)` pairs, the
    /// raw extrema and an `Approximate` quality, since every case compresses.
    fn assert_centroids<S: SampleWord>(samples: &[i128], expected: &[(i128, u32)]) {
        let mut histogram = CentroidHistogram::<3, Checked, u32, S>::new();
        for &x in samples {
            histogram
                .update(value::<S>(x))
                .expect("exact at every word");
        }
        let snapshot = histogram.snapshot();
        let found: Vec<(i128, u32)> = (0..snapshot.occupied)
            .map(|index| {
                let centroid = snapshot
                    .centroid(index)
                    .expect("unsaturated")
                    .expect("occupied");
                (i128::from(centroid.center_q16), centroid.count.get())
            })
            .collect();
        assert_eq!(found, expected, "{}", S::NAME);
        assert_eq!(snapshot.minimum.map(raw), samples.iter().min().copied());
        assert_eq!(snapshot.maximum.map(raw), samples.iter().max().copied());
        assert_eq!(snapshot.quality, Quality::Approximate);
        assert_eq!(snapshot.samples as usize, samples.len());
    }

    fn centroids_every_case<S: SampleWord>() {
        // 0, 2 and 10 fill the table and 10 twice more adds to its center. The sample 1 merges the
        // closest pair, 0 and 2, into center 1 with count 2, and then adds to it.
        assert_centroids::<S>(&[0, 2, 10, 10, 10, 1], &[(1 << 16, 3), (10 << 16, 3)]);

        // The extreme centers fit: |MIN| << 16 is at most 2^47, MAX << 16 below 2^48. The sample
        // hi - 1 merges the closest pair, lo and lo + 1, into their exact midpoint.
        let (lo, hi) = (raw(S::MIN), raw(S::MAX));
        assert_centroids::<S>(
            &[lo, hi, lo + 1, hi - 1],
            &[((2 * lo + 1) << 15, 2), ((hi - 1) << 16, 1), (hi << 16, 1)],
        );
    }

    #[test]
    fn integer_words() {
        centroids_every_case::<i32>();
        centroids_every_case::<u32>();
        centroids_every_case::<i16>();
        centroids_every_case::<i8>();
        centroids_every_case::<u8>();
        centroids_every_case::<u16>();
    }

    #[test]
    fn fixed_point_words() {
        centroids_every_case::<FixedI32<U16>>();
        centroids_every_case::<FixedU32<U24>>();
        centroids_every_case::<FixedI16<U8>>();
    }

    #[test]
    fn descriptors_carry_the_word() {
        assert_eq!(
            adaptive_centroids_descriptor::<i16, u32>(),
            ADAPTIVE_CENTROIDS
        );
        assert_eq!(
            ADAPTIVE_CENTROIDS.id,
            "org.krabilorean/online/adaptive-centroids/closest-pair-i16-u32-q16/v1"
        );
        assert_eq!(
            adaptive_centroids_descriptor::<i32, u32>().id,
            "org.krabilorean/online/adaptive-centroids/closest-pair-i32-u32-q16/v1"
        );
        // A fixed-point word's id carries its fractional bits, and so do its centers.
        let fixed = adaptive_centroids_descriptor::<FixedI32<U16>, u32>();
        assert!(fixed.id.contains("i32q16"), "{}", fixed.id);
        assert_eq!(
            fixed.representation,
            Representation::SignedQ {
                fractional_bits: 32
            }
        );
        assert_eq!(
            adaptive_centroids_descriptor::<u32, u32>().representation,
            ADAPTIVE_CENTROIDS.representation
        );
        let centroids = CentroidHistogram::<3, Checked, u32, u32>::new();
        assert_eq!(
            centroids.descriptor(),
            adaptive_centroids_descriptor::<u32, u32>()
        );
    }
}
