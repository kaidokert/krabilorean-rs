//! Sample representations other than the plain integer words: fixed-point words and finite floats.
//!
//! - `fixed_point`: lag correlations reach the same state at a signed `FixedI8/16/32<Frac>` word as
//!   at the integer word with the same raw bits, on adversarial raw sequences that reach each
//!   word's extremes; the in-crate tests make the same comparison for the other online families at
//!   every fixed-point word. Descriptor ids carry the word and its fractional bits, representations
//!   carry the scale, and the integer words' descriptors and representations are unscaled.
//! - `float`: the descriptors of the comparison-only families carry the float type of a
//!   `Finite<f32>` or `Finite<f64>` sample. The order, construction and family results of `Finite`
//!   are checked against IEEE comparisons of the raw floats in `krabilorean::float`.

mod common;

mod fixed_point {
    use super::common::lcg::lcg64;

    use const_fixed::types::extra::{U0, U4, U7, U8, U12, U15, U16, U24, U32};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU16, FixedU32};
    use krabilorean::arithmetic::NearestTiesAway;
    use krabilorean::metadata::Representation;
    use krabilorean::online::{
        EwMean, EwVariance, LagCorrelations, extrema_descriptor, minimum_descriptor,
        population_variance_descriptor, raw_moments_descriptor, successive_difference_descriptor,
        threshold_crossings_descriptor,
    };
    use krabilorean::policy::Checked;
    use krabilorean::sample::{SampleWord, SignedWord};

    type Amps = FixedI32<U16>;
    type Q15 = FixedI16<U15>;

    /// Deterministic pseudo-random raw values over a word's full range (a 64-bit LCG).
    fn lcg(seed: u64, count: usize, bits: u32) -> Vec<i64> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = lcg64(state);
                (state >> (64 - bits)) as i64 - (1_i64 << (bits - 1))
            })
            .collect()
    }

    /// Adversarial raw sequences for a signed word of `bits` bits.
    fn raw_sets(bits: u32) -> Vec<(&'static str, Vec<i64>)> {
        let min = -(1_i64 << (bits - 1));
        let max = (1_i64 << (bits - 1)) - 1;
        vec![
            ("constant zero", vec![0; 9]),
            ("constant max", vec![max; 7]),
            (
                "extremes alternating",
                (0..12)
                    .map(|i| if i % 2 == 0 { min } else { max })
                    .collect(),
            ),
            ("near constant", vec![5, 5, 6, 5, 5, 4, 5, 5]),
            (
                "ramp",
                (0..33).map(|i| min + i * ((max - min) / 32)).collect(),
            ),
            (
                "impulse",
                (0..16).map(|i| if i == 7 { max } else { -1 }).collect(),
            ),
            (
                "regime change",
                (0..20).map(|i| if i < 10 { -3 } else { max / 3 }).collect(),
            ),
            ("tiny alternating", (0..15).map(|i| i % 2).collect()),
            ("min then max", vec![min, max]),
            ("pseudo-random", lcg(bits as u64, 64, bits)),
        ]
    }

    /// One lag's pairs, sums, sums of squares, product sum and correlation, as raw integers.
    type RawLag = (u32, i128, i128, u128, u128, i128, Option<i32>);

    /// The lag correlations, which only signed words support, as raw integers.
    fn raw_lags<S: SignedWord>(samples: &[S]) -> Vec<RawLag> {
        let mut lags = LagCorrelations::<2, Checked, u32, S>::new();
        for &sample in samples {
            lags.update(sample).expect("lags");
        }
        lags.snapshot()
            .iter()
            .map(|lag| {
                (
                    lag.pairs,
                    lag.older_sum.into(),
                    lag.newer_sum.into(),
                    lag.older_sum_of_squares.into(),
                    lag.newer_sum_of_squares.into(),
                    lag.product_sum.into(),
                    lag.correlation_q30,
                )
            })
            .collect()
    }

    fn words<S: SampleWord>(raw: &[i64]) -> Vec<S> {
        raw.iter()
            .map(|&r| S::try_from_i64(r).expect("raw"))
            .collect()
    }

    /// A signed fixed-point word `F` and its integer word `I` give the same lag correlations on
    /// every set.
    fn lag_identity<F: SignedWord, I: SignedWord>(bits: u32) {
        for (name, raw) in raw_sets(bits) {
            assert_eq!(
                raw_lags(&words::<F>(&raw)),
                raw_lags(&words::<I>(&raw)),
                "{name}: {} differs from {}",
                core::any::type_name::<F>(),
                core::any::type_name::<I>()
            );
        }
    }

    #[test]
    fn signed_fixed_point_lag_correlations_match_their_integer_words() {
        lag_identity::<FixedI32<U16>, i32>(32);
        lag_identity::<FixedI32<U0>, i32>(32);
        lag_identity::<FixedI32<U32>, i32>(32);
        lag_identity::<FixedI16<U15>, i16>(16);
        lag_identity::<FixedI16<U8>, i16>(16);
        lag_identity::<FixedI16<U0>, i16>(16);
        lag_identity::<FixedI8<U4>, i8>(8);
        lag_identity::<FixedI8<U7>, i8>(8);
        lag_identity::<FixedI8<U8>, i8>(8);
    }

    #[test]
    fn ids_carry_the_word_and_representations_carry_its_scale() {
        assert_eq!(
            minimum_descriptor::<Amps, u32>().id,
            "org.krabilorean/online/minimum/i32q16-u32/v1"
        );
        assert_eq!(
            minimum_descriptor::<Amps, u32>().representation,
            Representation::SignedQ {
                fractional_bits: 16
            }
        );
        assert_eq!(
            extrema_descriptor::<Q15, u32>().id,
            "org.krabilorean/online/extrema/i16q15-u32/v1"
        );
        assert_eq!(
            extrema_descriptor::<FixedI32<U0>, u32>().id,
            "org.krabilorean/online/extrema/i32q0-u32/v1"
        );
        assert_eq!(
            raw_moments_descriptor::<Amps, u32>().id,
            "org.krabilorean/online/raw-moments/i32q16-u32-i64-u128/v1"
        );
        assert_eq!(
            raw_moments_descriptor::<Amps, u32>().representation,
            Representation::SignedRatioQ {
                fractional_bits: 16
            }
        );
        assert_eq!(
            population_variance_descriptor::<Amps, u32>().representation,
            Representation::UnsignedWideRatioQ {
                fractional_bits: 32
            }
        );
        assert_eq!(
            successive_difference_descriptor::<Q15, u32>().representation,
            Representation::UnsignedRatioQ {
                fractional_bits: 15
            }
        );
        assert_eq!(
            EwMean::<3, 8, NearestTiesAway, Checked, u32, Amps>::new()
                .descriptor()
                .representation,
            Representation::SignedQ {
                fractional_bits: 24
            }
        );
        assert_eq!(
            EwVariance::<3, 8, NearestTiesAway, Checked, u32, Amps>::new()
                .descriptor()
                .representation,
            Representation::UnsignedQ {
                fractional_bits: 48
            }
        );
        assert_eq!(
            minimum_descriptor::<FixedI8<U7>, u32>().id,
            "org.krabilorean/online/minimum/i8q7-u32/v1"
        );
        assert_eq!(
            minimum_descriptor::<FixedU16<U12>, u32>().id,
            "org.krabilorean/online/minimum/u16q12-u32/v1"
        );
        assert_eq!(
            minimum_descriptor::<FixedU16<U12>, u32>().representation,
            Representation::UnsignedQ {
                fractional_bits: 12
            }
        );
        assert_eq!(
            raw_moments_descriptor::<FixedU16<U12>, u32>().representation,
            Representation::UnsignedRatioQ {
                fractional_bits: 12
            }
        );
        assert_eq!(
            raw_moments_descriptor::<FixedU16<U12>, u32>().id,
            raw_moments_descriptor::<u16, u32>()
                .id
                .replace("/u16-", "/u16q12-")
        );
        assert_eq!(
            population_variance_descriptor::<FixedU32<U24>, u32>().representation,
            Representation::UnsignedWideRatioQ {
                fractional_bits: 48
            }
        );
        // Counts carry no sample-unit value, so they are not scaled.
        assert_eq!(
            threshold_crossings_descriptor::<Amps, u32>().representation,
            Representation::Count
        );
    }

    #[test]
    fn integer_word_descriptors_are_unscaled() {
        assert_eq!(
            minimum_descriptor::<i32, u32>().id,
            "org.krabilorean/online/minimum/i32-u32/v1"
        );
        assert_eq!(
            minimum_descriptor::<i32, u32>().representation,
            Representation::I32
        );
        assert_eq!(
            raw_moments_descriptor::<i16, u32>().representation,
            Representation::SignedRatio
        );
        assert_eq!(
            population_variance_descriptor::<i32, u32>().representation,
            Representation::UnsignedWideRatio
        );
        assert_eq!(
            successive_difference_descriptor::<i16, u32>().representation,
            Representation::UnsignedRatio
        );
        assert_eq!(
            EwMean::<3, 8, NearestTiesAway, Checked, u32, i32>::new()
                .descriptor()
                .representation,
            Representation::SignedQ { fractional_bits: 8 }
        );
        for representation in [
            Representation::I8,
            Representation::I16,
            Representation::I32,
            Representation::U8,
            Representation::U16,
            Representation::U32,
            Representation::SignedRatio,
            Representation::UnsignedRatio,
            Representation::UnsignedWideRatio,
            Representation::SignedQ { fractional_bits: 7 },
            Representation::UnsignedQ { fractional_bits: 7 },
            Representation::Count,
            Representation::UnsignedInteger,
            Representation::SignedRatioQ { fractional_bits: 7 },
        ] {
            assert_eq!(representation.scaled(0), representation);
        }
    }
}

mod float {
    use krabilorean::float::Finite;
    use krabilorean::metadata::Representation;
    use krabilorean::online::{
        extrema_descriptor, minimum_descriptor, threshold_crossings_descriptor,
        threshold_runs_descriptor,
    };

    #[test]
    fn descriptors_carry_the_float_type() {
        assert_eq!(
            minimum_descriptor::<Finite<f32>, u32>().id,
            "org.krabilorean/online/minimum/f32-u32/v1"
        );
        assert_eq!(
            extrema_descriptor::<Finite<f64>, u32>().id,
            "org.krabilorean/online/extrema/f64-u32/v1"
        );
        assert_eq!(
            extrema_descriptor::<Finite<f32>, u32>().representation,
            Representation::F32
        );
        assert_eq!(
            threshold_crossings_descriptor::<Finite<f32>, u32>().id,
            threshold_crossings_descriptor::<i16, u32>()
                .id
                .replace("-i16-", "-f32-")
        );
        assert_eq!(
            threshold_runs_descriptor::<Finite<f64>, u32>().id,
            threshold_runs_descriptor::<i16, u32>()
                .id
                .replace("-i16-", "-f64-")
        );
    }
}
