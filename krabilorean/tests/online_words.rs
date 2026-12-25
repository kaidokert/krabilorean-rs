//! Word-generic online families across signed (`i8`, `i16`, `i32`), unsigned (`u8`, `u16`, `u32`),
//! fixed-point, and finite-float words, each verified against an independent `i128` or map oracle.

mod common;

use krabilorean::Error;
use krabilorean::Quality;
use krabilorean::arithmetic::NearestTiesAway;
use krabilorean::histogram::HistogramBounds;
use krabilorean::metadata::Representation;
use krabilorean::online::{
    EwMean, EwVariance, Extrema, LinearHistogram, Maximum, Minimum, PowerOfTwoHistogram,
    RawMomentsSnapshot, RunningMoments, SuccessiveDifference, ThresholdCrossings, ThresholdRuns,
};
use krabilorean::policy::{Checked, Saturating};
use krabilorean::sample::{HistogramWord, MomentWord, SampleWord};

use words::*;

/// Word conversions, the adversarial inputs and threshold sets shared by the integer families.
mod words {
    use super::common::lcg::lcg64;
    use super::common::oracle::linear_bin;
    use super::*;

    /// Test-only conversion between a word and `i128`.
    pub trait Word: HistogramWord + MomentWord + TryFrom<i128> + Into<i128> {
        fn wide(self) -> i128 {
            self.into()
        }

        fn word(value: i128) -> Self {
            match Self::try_from(value) {
                Ok(word) => word,
                Err(_) => panic!("test value {value} is outside the word"),
            }
        }
    }

    impl Word for i8 {}
    impl Word for i16 {}
    impl Word for i32 {}
    impl Word for u8 {}
    impl Word for u16 {}
    impl Word for u32 {}

    pub fn is_signed<S: Word>() -> bool {
        min_wide::<S>() < 0
    }

    pub fn min_wide<S: Word>() -> i128 {
        S::MIN.wide()
    }

    pub fn max_wide<S: Word>() -> i128 {
        S::MAX.wide()
    }

    /// Named adversarial sequences in the word's own domain.
    pub fn adversarial<S: Word>() -> Vec<(&'static str, Vec<S>)> {
        let lo = min_wide::<S>();
        let hi = max_wide::<S>();
        // Values outside the word, such as -1 for an unsigned word, are dropped; every signed set is
        // already in range.
        let w = |values: Vec<i128>| {
            values
                .into_iter()
                .filter(|value| (lo..=hi).contains(value))
                .map(S::word)
                .collect::<Vec<S>>()
        };
        let mut sets = Vec::new();
        sets.push(("single-zero", w(vec![0])));
        sets.push(("constant-min", w(vec![lo; 9])));
        sets.push(("constant-max", w(vec![hi; 9])));
        sets.push(("near-constant", w(vec![5, 5, 6, 5, 5, 4, 5, 5])));
        sets.push(("extremes", w(vec![lo, lo + 1, -1, 0, 1, hi - 1, hi])));
        sets.push((
            "alternating-extremes",
            w((0..17).map(|i| if i % 2 == 0 { lo } else { hi }).collect()),
        ));
        let mut powers = Vec::new();
        let mut magnitude = 1i128;
        while magnitude <= hi {
            for candidate in [
                magnitude - 1,
                magnitude,
                magnitude + 1,
                -magnitude - 1,
                -magnitude,
                -magnitude + 1,
            ] {
                if (lo..=hi).contains(&candidate) {
                    powers.push(candidate);
                }
            }
            magnitude *= 2;
        }
        sets.push(("power-of-two-edges", w(powers)));
        let step = (hi - lo) / 37;
        sets.push(("ramp-up", w((0..38).map(|i| lo + i * step).collect())));
        sets.push(("ramp-down", w((0..38).map(|i| hi - i * step).collect())));
        // The stepped ramps stop short of the far end; this one runs MIN to MAX and back exactly.
        sets.push((
            "full-swing-ramp",
            w((0..38)
                .map(|i| lo + i * step)
                .chain([hi])
                .chain((0..38).map(|i| hi - i * step))
                .chain([lo])
                .collect()),
        ));
        sets.push((
            "impulse",
            w((0..25).map(|i| if i == 12 { hi } else { 0 }).collect()),
        ));
        sets.push((
            "regime-change",
            w((0..40)
                .map(|i| if i < 20 { lo / 2 } else { hi / 2 })
                .collect()),
        ));
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let span = (hi - lo + 1) as u128;
        let lcg: Vec<i128> = (0..257)
            .map(|_| {
                state = lcg64(state);
                lo + ((u128::from(state >> 11) % span) as i128)
            })
            .collect();
        sets.push(("pseudo-random", w(lcg)));
        sets
    }

    /// The adversarial set plus sequences that sit exactly on a threshold: samples in
    /// `t - 1 ..= t + 1` (clipped to the word), with repeated ties, both approaches and awkward
    /// lengths.
    pub fn threshold_sets<S: Word>(t: i128) -> Vec<(&'static str, Vec<S>)> {
        let (lo, hi) = (min_wide::<S>(), max_wide::<S>());
        let clip = |x: i128| x.clamp(lo, hi);
        let mut sets = adversarial::<S>();
        let ties = [
            t,
            t,
            clip(t - 1),
            t,
            clip(t + 1),
            t,
            t,
            clip(t - 1),
            clip(t - 1),
            t,
        ];
        sets.push(("ties", ties.into_iter().map(S::word).collect()));
        let around = [clip(t + 1), t, clip(t - 1), t, clip(t + 1), clip(t + 1), t];
        sets.push(("around", around.into_iter().map(S::word).collect()));
        for length in [1usize, 2, 3, 31, 32, 33] {
            sets.push((
                "awkward-length",
                (0..length)
                    .map(|i| match i % 3 {
                        0 => S::word(t),
                        1 => S::word(clip(t + 1)),
                        _ => S::word(clip(t - 1)),
                    })
                    .collect(),
            ));
        }
        sets
    }

    /// Thresholds at and next to each extreme, around zero and the middle of the word, and inside the
    /// near-constant set, kept to the word's domain.
    pub fn thresholds<S: Word>() -> Vec<i128> {
        let (lo, hi) = (min_wide::<S>(), max_wide::<S>());
        [lo, lo + 1, -1, 0, 1, 5, hi / 2, hi / 2 + 1, hi - 1, hi]
            .into_iter()
            .filter(|t| (lo..=hi).contains(t))
            .collect()
    }

    #[derive(Debug, Eq, PartialEq)]
    pub enum OracleClass {
        Below,
        Bin(usize),
        Above,
    }

    pub fn oracle_class(lower: i128, upper: i128, bins: usize, x: i128) -> OracleClass {
        if x < lower {
            OracleClass::Below
        } else if x > upper {
            OracleClass::Above
        } else {
            OracleClass::Bin(linear_bin(x, lower, upper, bins))
        }
    }

    /// Canonical cell of `x` by a doubling search, in increasing-value order. An unsigned word has
    /// `BITS` cells, `[0, 1]` then `[2^k, 2^(k + 1) - 1]`; a signed word has `2 * BITS`.
    pub fn oracle_cell<S: Word>(x: i128) -> usize {
        let bits = S::BITS as usize;
        if !is_signed::<S>() {
            let mut exponent = 0usize;
            while (1i128 << (exponent + 1)) <= x {
                exponent += 1;
            }
            return exponent;
        }
        if x == 0 {
            return bits;
        }
        let magnitude = x.abs();
        let mut exponent = 0usize;
        while (1i128 << (exponent + 1)) <= magnitude {
            exponent += 1;
        }
        if x < 0 {
            bits - 1 - exponent
        } else {
            bits + 1 + exponent
        }
    }
}

/// `Extrema`, `Minimum` and `Maximum` against a wide fold.
mod extrema {
    use super::*;

    fn extrema_against_oracle<S: Word>() {
        for (name, values) in adversarial::<S>() {
            let mut extrema = Extrema::<Checked, u32, S>::new();
            let mut minimum = Minimum::<Checked, u32, S>::new();
            let mut maximum = Maximum::<Checked, u32, S>::new();
            assert_eq!(extrema.snapshot(), None);
            let mut oracle: Option<(i128, i128)> = None;
            for &value in &values {
                extrema.update(value).expect("representable count");
                minimum.update(value).expect("representable count");
                maximum.update(value).expect("representable count");
                let x = value.wide();
                oracle = Some(match oracle {
                    None => (x, x),
                    Some((low, high)) => (
                        if x < low { x } else { low },
                        if x > high { x } else { high },
                    ),
                });
                let (low, high) = oracle.expect("set above");
                let snapshot = extrema.snapshot().expect("defined after a sample");
                assert_eq!(snapshot.minimum.wide(), low, "{name}");
                assert_eq!(snapshot.maximum.wide(), high, "{name}");
                assert_eq!(snapshot.quality, Quality::Complete);
                assert_eq!(
                    minimum.snapshot().expect("defined").value.wide(),
                    low,
                    "{name}"
                );
                assert_eq!(
                    maximum.snapshot().expect("defined").value.wide(),
                    high,
                    "{name}"
                );
            }
            assert_eq!(
                extrema.snapshot().expect("defined").samples as usize,
                values.len()
            );

            // Splitting the sequence anywhere and merging reproduces the whole.
            for split in 0..=values.len() {
                let mut left = Extrema::<Checked, u32, S>::new();
                let mut right = Extrema::<Checked, u32, S>::new();
                for &value in &values[..split] {
                    left.update(value).expect("representable");
                }
                for &value in &values[split..] {
                    right.update(value).expect("representable");
                }
                left.merge(&right).expect("representable");
                assert_eq!(left, extrema, "{name} split {split}");
            }
        }
    }

    #[test]
    fn extrema_match_a_wide_fold_at_every_width() {
        extrema_against_oracle::<i8>();
        extrema_against_oracle::<i16>();
        extrema_against_oracle::<i32>();
        extrema_against_oracle::<u8>();
        extrema_against_oracle::<u16>();
        extrema_against_oracle::<u32>();
    }
}

/// The power-of-two EWMA against its exact `i128` recurrence.
mod ew_mean {
    use super::*;

    /// `round(numerator / 2^shift)` with ties away from zero, exactly in `i128`.
    fn round_ties_away(numerator: i128, shift: u32) -> i128 {
        let divisor = 1i128 << shift;
        let magnitude = numerator.abs();
        let rounded = (2 * magnitude + divisor) / (2 * divisor);
        if numerator < 0 { -rounded } else { rounded }
    }

    fn ewma_against_oracle<S: Word, const A: u32, const F: u32>() {
        for (name, values) in adversarial::<S>() {
            let mut mean = EwMean::<A, F, NearestTiesAway, Checked, u32, S>::new();
            let mut oracle: Option<i128> = None;
            for &value in &values {
                mean.update(value).expect("in-range EWMA never overflows");
                let target = value.wide() << F;
                oracle = Some(match oracle {
                    None => target,
                    Some(previous) => previous + round_ties_away(target - previous, A),
                });
                let snapshot = mean.snapshot().expect("defined after a sample");
                assert_eq!(
                    i128::from(snapshot.mean_q),
                    oracle.expect("set above"),
                    "{name} A={A} F={F}"
                );
                assert_eq!(snapshot.fractional_bits, F);
                assert_eq!(snapshot.alpha_shift, A);
                assert_eq!(snapshot.quality, Quality::Approximate);
                // The weighted mean of in-range samples stays in range.
                let lower = min_wide::<S>() << F;
                let upper = max_wide::<S>() << F;
                assert!(
                    (lower..=upper).contains(&i128::from(snapshot.mean_q)),
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn ewma_matches_its_exact_recurrence_at_every_width() {
        ewma_against_oracle::<i8, 0, 0>();
        ewma_against_oracle::<i8, 3, 4>();
        ewma_against_oracle::<i8, 8, 31>();
        ewma_against_oracle::<i16, 0, 0>();
        ewma_against_oracle::<i16, 4, 8>();
        ewma_against_oracle::<i16, 12, 31>();
        ewma_against_oracle::<i32, 0, 0>();
        ewma_against_oracle::<i32, 5, 16>();
        ewma_against_oracle::<i32, 20, 31>();
        ewma_against_oracle::<u8, 0, 0>();
        ewma_against_oracle::<u8, 3, 4>();
        ewma_against_oracle::<u8, 8, 31>();
        ewma_against_oracle::<u16, 0, 0>();
        ewma_against_oracle::<u16, 4, 8>();
        ewma_against_oracle::<u16, 12, 31>();
        ewma_against_oracle::<u32, 0, 0>();
        ewma_against_oracle::<u32, 5, 16>();
        ewma_against_oracle::<u32, 20, 31>();
    }

    #[test]
    fn ewma_fractional_cap_is_31_at_every_width() {
        // The cap is min(31, 63 - BITS). At i32 both are 31, so the width term is tight but not yet
        // binding for any supported word; 31 itself is accepted at every width, including the
        // tight i32 case, and the i32 oracle above runs at F = 31 over alternating extremes.
        let _ = EwMean::<4, 31, NearestTiesAway, Checked, u32, i16>::new();
        let _ = EwMean::<4, 31, NearestTiesAway, Checked, u32, i8>::new();
        let _ = EwMean::<4, 31, NearestTiesAway, Checked, u32, i32>::new();
        assert_eq!(<i32 as SampleWord>::I64_Q_HEADROOM_BITS, 31);
    }

    #[test]
    fn unsigned_ew_fractional_caps_match_the_signed_widths() {
        // The headroom rule is `63 - BITS` for unsigned words too; F = 31 is the tight case at `u32`.
        assert_eq!(<u32 as SampleWord>::I64_Q_HEADROOM_BITS, 31);
        let _ = EwMean::<4, 31, NearestTiesAway, Checked, u32, u32>::new();
        let _ = EwMean::<4, 31, NearestTiesAway, Checked, u32, u8>::new();
        let _ = EwVariance::<62, 31, NearestTiesAway, Checked, u32, u32>::new();
    }
}

/// `LinearHistogram` against exact bin arithmetic and `PowerOfTwoHistogram` against a doubling search.
mod histograms {
    use super::*;

    fn histogram_against_oracle<S: Word, const BINS: usize>(lower: i128, upper: i128) {
        let bounds =
            HistogramBounds::<S>::new(S::word(lower), S::word(upper)).expect("non-empty range");
        for (name, values) in adversarial::<S>() {
            let mut histogram = LinearHistogram::<BINS, Checked, u32, S>::new(bounds);
            let mut counts = [0u32; BINS];
            let (mut below, mut above) = (0u32, 0u32);
            for &value in &values {
                histogram.update(value).expect("representable");
                match oracle_class(lower, upper, BINS, value.wide()) {
                    OracleClass::Below => below += 1,
                    OracleClass::Above => above += 1,
                    OracleClass::Bin(index) => counts[index] += 1,
                }
            }
            let snapshot = histogram.snapshot();
            assert_eq!(
                snapshot.counts, &counts,
                "{name} [{lower}, {upper}] x{BINS}"
            );
            assert_eq!(snapshot.below, below, "{name}");
            assert_eq!(snapshot.above, above, "{name}");
            assert_eq!(snapshot.samples as usize, values.len());
            // Counts reconcile.
            let total: u64 = counts.iter().map(|&c| u64::from(c)).sum::<u64>()
                + u64::from(below)
                + u64::from(above);
            assert_eq!(total, values.len() as u64);
        }

        // Each reported bin range is exactly the set of values the oracle maps there, checked at
        // the range ends and both sides of every boundary.
        let histogram = LinearHistogram::<BINS, Checked, u32, S>::new(bounds);
        let snapshot = histogram.snapshot();
        let mut next_lower = lower;
        for bin in 0..BINS {
            match snapshot.bin_bounds(bin) {
                Some(bin_bounds) => {
                    let (first, last) = (bin_bounds.lower().wide(), bin_bounds.upper().wide());
                    assert_eq!(first, next_lower, "bins tile the range");
                    assert!(first <= last);
                    assert_eq!(
                        oracle_class(lower, upper, BINS, first),
                        OracleClass::Bin(bin)
                    );
                    assert_eq!(
                        oracle_class(lower, upper, BINS, last),
                        OracleClass::Bin(bin)
                    );
                    if first > lower {
                        assert_ne!(
                            oracle_class(lower, upper, BINS, first - 1),
                            OracleClass::Bin(bin)
                        );
                    }
                    if last < upper {
                        assert_ne!(
                            oracle_class(lower, upper, BINS, last + 1),
                            OracleClass::Bin(bin)
                        );
                    }
                    next_lower = last + 1;
                }
                None => {
                    // Only possible when there are more bins than values.
                    assert!(BINS as i128 > upper - lower + 1);
                }
            }
        }
        assert_eq!(next_lower, upper + 1, "bins cover the range");
        assert_eq!(snapshot.bin_bounds(BINS), None);
    }

    fn histograms_at_width<S: Word>() {
        let lo = min_wide::<S>();
        let hi = max_wide::<S>();
        histogram_against_oracle::<S, 1>(lo, hi);
        histogram_against_oracle::<S, 7>(lo, hi);
        histogram_against_oracle::<S, 16>(lo, hi);
        // Small ranges around zero for a signed word, and around 10 for an unsigned one.
        let z = if is_signed::<S>() { 0 } else { 10 };
        histogram_against_oracle::<S, 5>(z - 10, z + 10);
        histogram_against_oracle::<S, 3>(z, z);
        histogram_against_oracle::<S, 9>(z - 3, z + 3);
        histogram_against_oracle::<S, 3>(0, 0);
        histogram_against_oracle::<S, 4>(lo, lo + 2);
        histogram_against_oracle::<S, 4>(hi - 7, hi);
    }

    #[test]
    fn linear_histograms_match_exact_bin_arithmetic_at_every_width() {
        histograms_at_width::<i8>();
        histograms_at_width::<i16>();
        histograms_at_width::<i32>();
        histograms_at_width::<u8>();
        histograms_at_width::<u16>();
        histograms_at_width::<u32>();
    }

    #[test]
    fn every_i8_value_lands_in_its_oracle_bin() {
        let bounds = HistogramBounds::<i8>::new(-100, 99).expect("valid");
        let mut histogram = LinearHistogram::<13, Checked, u32, i8>::new(bounds);
        let mut counts = [0u32; 13];
        let (mut below, mut above) = (0, 0);
        for value in i8::MIN..=i8::MAX {
            histogram.update(value).expect("representable");
            match oracle_class(-100, 99, 13, i128::from(value)) {
                OracleClass::Below => below += 1,
                OracleClass::Above => above += 1,
                OracleClass::Bin(index) => counts[index] += 1,
            }
        }
        let snapshot = histogram.snapshot();
        assert_eq!(snapshot.counts, &counts);
        assert_eq!((snapshot.below, snapshot.above), (below, above));
    }

    #[test]
    fn i8_narrow_bin_arithmetic_matches_the_oracle_at_large_bin_counts() {
        // i8 bins are computed in u32; check bin counts beyond the value count and the full range.
        fn every_value<const BINS: usize>(lower: i8, upper: i8) {
            let bounds = HistogramBounds::<i8>::new(lower, upper).expect("valid");
            for value in i8::MIN..=i8::MAX {
                let mut histogram = LinearHistogram::<BINS, Checked, u32, i8>::new(bounds);
                histogram.update(value).expect("representable");
                let snapshot = histogram.snapshot();
                let expected =
                    oracle_class(i128::from(lower), i128::from(upper), BINS, value.into());
                let actual = if snapshot.below == 1 {
                    OracleClass::Below
                } else if snapshot.above == 1 {
                    OracleClass::Above
                } else {
                    let index = snapshot
                        .counts
                        .iter()
                        .position(|&c| c == 1)
                        .expect("one bin");
                    OracleClass::Bin(index)
                };
                assert_eq!(actual, expected, "{value} in [{lower}, {upper}] x{BINS}");
            }
        }
        every_value::<1>(i8::MIN, i8::MAX);
        every_value::<200>(-3, 3);
        every_value::<255>(i8::MIN, i8::MAX);
        every_value::<256>(i8::MIN, i8::MAX);
        every_value::<1000>(i8::MIN, i8::MAX);
        every_value::<1000>(-3, 3);
        every_value::<4096>(-100, 27);
    }

    #[test]
    fn histogram_bounds_constructors_share_the_rule() {
        assert_eq!(
            HistogramBounds::<i8>::new(3, 2),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            HistogramBounds::<i32>::new(3, 2),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            HistogramBounds::<u8>::new(3, 2),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            HistogramBounds::<i8>::new(2, 2),
            HistogramBounds::from_i8(2, 2)
        );
        assert_eq!(
            HistogramBounds::<i32>::new(i32::MIN, i32::MAX)
                .expect("valid")
                .span()
                .get(),
            1 << 32
        );
    }

    #[test]
    fn a_full_range_i32_histogram_splits_exactly_at_zero() {
        // The full i32 span is 2^32, the widest any word produces; with BINS capped at u32::MAX the
        // u64 product cannot overflow, so the overflow branch is unreachable and not tested here.
        let bounds = HistogramBounds::<i32>::new(i32::MIN, i32::MAX).expect("valid");
        let mut histogram = LinearHistogram::<2, Checked, u32, i32>::new(bounds);
        histogram.update(-1).expect("representable");
        histogram.update(0).expect("representable");
        assert_eq!(histogram.snapshot().counts, &[1, 1]);
    }

    fn power_of_two_against_oracle<S: Word, const N: usize>() {
        let cells = if is_signed::<S>() {
            2 * S::BITS as usize
        } else {
            S::BITS as usize
        };
        assert_eq!(S::POWER_OF_TWO_CELLS, cells);
        for (name, values) in adversarial::<S>() {
            let mut histogram = PowerOfTwoHistogram::<N, Checked, u32, S>::new();
            let mut counts = [0u32; N];
            for &value in &values {
                histogram.update(value).expect("representable");
                counts[oracle_cell::<S>(value.wide()) * N / cells] += 1;
            }
            assert_eq!(histogram.snapshot().counts, &counts, "{name} N={N}");
            assert_eq!(histogram.snapshot().samples as usize, values.len());
        }
        // Bucket bounds tile the whole word in order, and each edge maps to its bucket.
        let mut next_lower = min_wide::<S>();
        for index in 0..N {
            let bucket_bounds =
                PowerOfTwoHistogram::<N, Checked, u32, S>::bucket_bounds(index).expect("bucket");
            let (first, last) = (bucket_bounds.lower().wide(), bucket_bounds.upper().wide());
            assert_eq!(first, next_lower, "N={N} bucket {index}");
            assert!(first <= last);
            for edge in [first, last] {
                assert_eq!(oracle_cell::<S>(edge) * N / cells, index);
                assert_eq!(
                    PowerOfTwoHistogram::<N, Checked, u32, S>::bucket_index(S::word(edge)),
                    index
                );
            }
            next_lower = last + 1;
        }
        assert_eq!(next_lower, max_wide::<S>() + 1);
        assert_eq!(
            PowerOfTwoHistogram::<N, Checked, u32, S>::bucket_bounds(N),
            None
        );
        // The snapshot reports bounds in the word's own partition.
        let histogram = PowerOfTwoHistogram::<N, Checked, u32, S>::new();
        for index in 0..=N {
            assert_eq!(
                histogram.snapshot().bucket_bounds(index),
                PowerOfTwoHistogram::<N, Checked, u32, S>::bucket_bounds(index)
            );
        }
    }

    #[test]
    fn power_of_two_histograms_match_a_doubling_search_at_every_width() {
        power_of_two_against_oracle::<i8, 1>();
        power_of_two_against_oracle::<i8, 5>();
        power_of_two_against_oracle::<i8, 16>();
        power_of_two_against_oracle::<i16, 1>();
        power_of_two_against_oracle::<i16, 11>();
        power_of_two_against_oracle::<i16, 32>();
        power_of_two_against_oracle::<i32, 1>();
        power_of_two_against_oracle::<i32, 23>();
        power_of_two_against_oracle::<i32, 64>();
        // Awkward coarsenings, where buckets hold unequal runs of cells.
        power_of_two_against_oracle::<i8, 3>();
        power_of_two_against_oracle::<i8, 7>();
        power_of_two_against_oracle::<i8, 15>();
        power_of_two_against_oracle::<i16, 31>();
        power_of_two_against_oracle::<i32, 7>();
        power_of_two_against_oracle::<i32, 33>();
        power_of_two_against_oracle::<i32, 63>();
        // The unsigned words have `BITS` cells, so at most `BITS` buckets.
        power_of_two_against_oracle::<u8, 1>();
        power_of_two_against_oracle::<u8, 3>();
        power_of_two_against_oracle::<u8, 5>();
        power_of_two_against_oracle::<u8, 8>();
        power_of_two_against_oracle::<u16, 1>();
        power_of_two_against_oracle::<u16, 7>();
        power_of_two_against_oracle::<u16, 11>();
        power_of_two_against_oracle::<u16, 16>();
        power_of_two_against_oracle::<u32, 1>();
        power_of_two_against_oracle::<u32, 7>();
        power_of_two_against_oracle::<u32, 23>();
        power_of_two_against_oracle::<u32, 32>();
    }

    #[test]
    fn every_i8_value_lands_in_its_power_of_two_cell() {
        let mut histogram = PowerOfTwoHistogram::<16, Checked, u32, i8>::new();
        let mut counts = [0u32; 16];
        for value in i8::MIN..=i8::MAX {
            histogram.update(value).expect("representable");
            counts[oracle_cell::<i8>(i128::from(value))] += 1;
        }
        assert_eq!(histogram.snapshot().counts, &counts);
        // Octave sizes: MIN alone, then 64, 32, ..., 1 negatives, zero, then 1, 2, ..., 64.
        assert_eq!(
            counts,
            [1, 64, 32, 16, 8, 4, 2, 1, 1, 1, 2, 4, 8, 16, 32, 64]
        );
    }

    #[test]
    fn power_of_two_capacity_follows_the_word() {
        let _ = PowerOfTwoHistogram::<16, Checked, u32, i8>::new();
        let _ = PowerOfTwoHistogram::<64, Checked, u32, i32>::new();
    }

    #[test]
    fn every_u8_value_lands_in_its_oracle_bin_and_cell() {
        for (lower, upper) in [(0u8, 255u8), (0, 0), (17, 200), (255, 255), (1, 254)] {
            let bounds = HistogramBounds::<u8>::new(lower, upper).expect("valid");
            let mut histogram = LinearHistogram::<13, Checked, u32, u8>::new(bounds);
            let mut counts = [0u32; 13];
            let (mut below, mut above) = (0, 0);
            for value in u8::MIN..=u8::MAX {
                histogram.update(value).expect("representable");
                match oracle_class(lower.into(), upper.into(), 13, value.into()) {
                    OracleClass::Below => below += 1,
                    OracleClass::Above => above += 1,
                    OracleClass::Bin(index) => counts[index] += 1,
                }
            }
            let snapshot = histogram.snapshot();
            assert_eq!(snapshot.counts, &counts, "[{lower}, {upper}]");
            assert_eq!((snapshot.below, snapshot.above), (below, above));
        }
        let mut histogram = PowerOfTwoHistogram::<8, Checked, u32, u8>::new();
        let mut counts = [0u32; 8];
        for value in u8::MIN..=u8::MAX {
            histogram.update(value).expect("representable");
            counts[oracle_cell::<u8>(i128::from(value))] += 1;
        }
        assert_eq!(histogram.snapshot().counts, &counts);
        // Zero shares the lowest cell with one; then octaves of 2, 4, ..., 128 values.
        assert_eq!(counts, [2, 2, 4, 8, 16, 32, 64, 128]);
        assert_eq!(
            PowerOfTwoHistogram::<8, Checked, u32, u8>::bucket_bounds(0),
            HistogramBounds::new(0, 1).ok()
        );
        assert_eq!(
            PowerOfTwoHistogram::<8, Checked, u32, u8>::bucket_bounds(7),
            HistogramBounds::new(128, 255).ok()
        );
    }

    #[test]
    fn u8_bin_arithmetic_matches_the_oracle_at_large_bin_counts() {
        // u8 bins use u16 arithmetic up to 256 bins and u32 beyond, as i8 does.
        fn every_value<const BINS: usize>(lower: u8, upper: u8) {
            let bounds = HistogramBounds::<u8>::new(lower, upper).expect("valid");
            for value in u8::MIN..=u8::MAX {
                let mut histogram = LinearHistogram::<BINS, Checked, u32, u8>::new(bounds);
                histogram.update(value).expect("representable");
                let snapshot = histogram.snapshot();
                let expected = oracle_class(lower.into(), upper.into(), BINS, value.into());
                let actual = if snapshot.below == 1 {
                    OracleClass::Below
                } else if snapshot.above == 1 {
                    OracleClass::Above
                } else {
                    OracleClass::Bin(
                        snapshot
                            .counts
                            .iter()
                            .position(|&c| c == 1)
                            .expect("one bin"),
                    )
                };
                assert_eq!(actual, expected, "{value} in [{lower}, {upper}] x{BINS}");
            }
        }
        every_value::<1>(u8::MIN, u8::MAX);
        every_value::<255>(u8::MIN, u8::MAX);
        every_value::<256>(u8::MIN, u8::MAX);
        every_value::<257>(u8::MIN, u8::MAX);
        every_value::<1000>(3, 9);
        every_value::<4096>(100, 227);
    }

    #[test]
    fn a_full_range_u32_histogram_splits_exactly_at_the_middle() {
        // The full u32 span is 2^32, the same widest span as i32.
        let bounds = HistogramBounds::<u32>::new(0, u32::MAX).expect("valid");
        assert_eq!(bounds.span().get(), 1 << 32);
        let mut histogram = LinearHistogram::<2, Checked, u32, u32>::new(bounds);
        for value in [0, (1 << 31) - 1, 1 << 31, u32::MAX] {
            histogram.update(value).expect("representable");
        }
        assert_eq!(histogram.snapshot().counts, &[2, 2]);
        let mut cells = PowerOfTwoHistogram::<32, Checked, u32, u32>::new();
        for value in [0, 1, 2, 3, 4, (1 << 31) - 1, 1 << 31, u32::MAX] {
            cells.update(value).expect("representable");
        }
        let counts = cells.snapshot().counts;
        assert_eq!((counts[0], counts[1], counts[2]), (2, 2, 1));
        assert_eq!((counts[30], counts[31]), (1, 2));
    }

    #[test]
    fn unsigned_power_of_two_capacity_is_bits() {
        let _ = PowerOfTwoHistogram::<8, Checked, u32, u8>::new();
        let _ = PowerOfTwoHistogram::<32, Checked, u32, u32>::new();
    }

    /// Every `u8` value at every coarsening `N`, against the doubling-search cell scaled by
    /// `floor(cell * N / 8)`.
    fn every_u8_value_coarsens_exactly<const N: usize>() {
        let mut histogram = PowerOfTwoHistogram::<N, Checked, u32, u8>::new();
        let mut counts = [0u32; N];
        for value in u8::MIN..=u8::MAX {
            histogram.update(value).expect("representable");
            let bucket = oracle_cell::<u8>(i128::from(value)) * N / 8;
            counts[bucket] += 1;
            assert_eq!(
                PowerOfTwoHistogram::<N, Checked, u32, u8>::bucket_index(value),
                bucket,
                "{value} N={N}"
            );
        }
        assert_eq!(histogram.snapshot().counts, &counts, "N={N}");
    }

    #[test]
    fn every_u8_value_coarsens_exactly_at_every_bucket_count() {
        every_u8_value_coarsens_exactly::<1>();
        every_u8_value_coarsens_exactly::<2>();
        every_u8_value_coarsens_exactly::<3>();
        every_u8_value_coarsens_exactly::<4>();
        every_u8_value_coarsens_exactly::<5>();
        every_u8_value_coarsens_exactly::<6>();
        every_u8_value_coarsens_exactly::<7>();
        every_u8_value_coarsens_exactly::<8>();
    }
}

/// `ThresholdCrossings` and `ThresholdRuns` against per-sample side flags.
mod threshold_crossings_and_runs {
    use super::*;

    #[derive(Debug, PartialEq)]
    struct CrossingOracle {
        crossings: u32,
        rising: u32,
        falling: u32,
        first_high: bool,
        current_high: bool,
    }

    /// Equality is high. A crossing is a change of side between consecutive samples.
    fn crossing_oracle(values: &[i128], t: i128) -> Option<CrossingOracle> {
        let sides: Vec<bool> = values.iter().map(|&x| x >= t).collect();
        let (&first_high, &current_high) = (sides.first()?, sides.last()?);
        let rising = sides.windows(2).filter(|w| !w[0] && w[1]).count() as u32;
        let falling = sides.windows(2).filter(|w| w[0] && !w[1]).count() as u32;
        Some(CrossingOracle {
            crossings: rising + falling,
            rising,
            falling,
            first_high,
            current_high,
        })
    }

    /// Only samples strictly above `t` belong to a run: `(prefix, current, longest)`.
    fn run_oracle(values: &[i128], t: i128) -> Option<(u32, u32, u32)> {
        if values.is_empty() {
            return None;
        }
        let high: Vec<bool> = values.iter().map(|&x| x > t).collect();
        let prefix = high.iter().take_while(|&&h| h).count() as u32;
        let current = high.iter().rev().take_while(|&&h| h).count() as u32;
        let longest = high
            .split(|&h| !h)
            .map(|run| run.len() as u32)
            .max()
            .unwrap_or(0);
        Some((prefix, current, longest))
    }

    fn crossings_and_runs_against_oracle<S: Word>() {
        for t_wide in thresholds::<S>() {
            let t = S::word(t_wide);
            for (name, values) in threshold_sets::<S>(t_wide) {
                let wide: Vec<i128> = values.iter().map(|&x| x.wide()).collect();
                let mut crossings = ThresholdCrossings::<Checked, u32, S>::new(t);
                let mut runs = ThresholdRuns::<Checked, u32, S>::new(t);
                assert_eq!(crossings.snapshot(), None);
                assert_eq!(runs.snapshot(), None);
                for (index, &value) in values.iter().enumerate() {
                    crossings.update(value).expect("representable");
                    runs.update(value).expect("representable");
                    let prefix = &wide[..=index];
                    let want = crossing_oracle(prefix, t_wide).expect("non-empty");
                    let got = crossings.snapshot().expect("defined");
                    assert_eq!(
                        CrossingOracle {
                            crossings: got.crossings,
                            rising: got.rising,
                            falling: got.falling,
                            first_high: got.first_high,
                            current_high: got.current_high,
                        },
                        want,
                        "{name} t={t_wide} at {index}"
                    );
                    assert_eq!(got.samples as usize, index + 1);
                    assert_eq!(got.threshold, t);
                    assert_eq!(got.quality, Quality::Complete);
                    let want = run_oracle(prefix, t_wide).expect("non-empty");
                    let got = runs.snapshot().expect("defined");
                    assert_eq!(
                        (got.prefix_run, got.current_run, got.longest_run),
                        want,
                        "{name} t={t_wide} at {index}"
                    );
                    assert_eq!(got.samples as usize, index + 1);
                    assert_eq!(got.threshold, t);
                    assert_eq!(got.quality, Quality::Complete);
                }

                // Splitting anywhere and merging reproduces the whole, including a crossing at the
                // boundary and a run spanning it.
                for split in 0..=values.len() {
                    let mut left = ThresholdCrossings::<Checked, u32, S>::new(t);
                    let mut right = ThresholdCrossings::<Checked, u32, S>::new(t);
                    let mut left_runs = ThresholdRuns::<Checked, u32, S>::new(t);
                    let mut right_runs = ThresholdRuns::<Checked, u32, S>::new(t);
                    for &value in &values[..split] {
                        left.update(value).expect("representable");
                        left_runs.update(value).expect("representable");
                    }
                    for &value in &values[split..] {
                        right.update(value).expect("representable");
                        right_runs.update(value).expect("representable");
                    }
                    left.merge(&right).expect("representable");
                    left_runs.merge(&right_runs).expect("representable");
                    assert_eq!(left, crossings, "{name} t={t_wide} split {split}");
                    assert_eq!(left_runs, runs, "{name} t={t_wide} split {split}");
                }
            }
        }
    }

    #[test]
    fn crossings_and_runs_match_side_flags_at_every_width() {
        crossings_and_runs_against_oracle::<i8>();
        crossings_and_runs_against_oracle::<i16>();
        crossings_and_runs_against_oracle::<i32>();
        crossings_and_runs_against_oracle::<u8>();
        crossings_and_runs_against_oracle::<u16>();
        crossings_and_runs_against_oracle::<u32>();
    }

    /// At `MIN`, equality-high puts every sample high, so nothing crosses and every sample except
    /// `MIN` itself is strictly above. At `MAX`, a full swing crosses at every sample and nothing is
    /// strictly above.
    fn thresholds_at_the_extremes<S: Word>() {
        let swing: Vec<S> = (0..9)
            .map(|i| if i % 2 == 0 { S::MIN } else { S::MAX })
            .collect();
        let mut at_min = ThresholdCrossings::<Checked, u32, S>::new(S::MIN);
        let mut at_max = ThresholdCrossings::<Checked, u32, S>::new(S::MAX);
        let mut runs_at_min = ThresholdRuns::<Checked, u32, S>::new(S::MIN);
        let mut runs_at_max = ThresholdRuns::<Checked, u32, S>::new(S::MAX);
        for &value in &swing {
            at_min.update(value).expect("representable");
            at_max.update(value).expect("representable");
            runs_at_min.update(value).expect("representable");
            runs_at_max.update(value).expect("representable");
        }
        let low = at_min.snapshot().expect("defined");
        assert_eq!(
            (low.crossings, low.first_high, low.current_high),
            (0, true, true)
        );
        let high = at_max.snapshot().expect("defined");
        assert_eq!((high.crossings, high.rising, high.falling), (8, 4, 4));
        let runs = runs_at_min.snapshot().expect("defined");
        assert_eq!(
            (runs.prefix_run, runs.current_run, runs.longest_run),
            (0, 0, 1)
        );
        let runs = runs_at_max.snapshot().expect("defined");
        assert_eq!(
            (runs.prefix_run, runs.current_run, runs.longest_run),
            (0, 0, 0)
        );
    }

    #[test]
    fn thresholds_at_min_and_max_hold_at_every_width() {
        thresholds_at_the_extremes::<i8>();
        thresholds_at_the_extremes::<i16>();
        thresholds_at_the_extremes::<i32>();
        thresholds_at_the_extremes::<u8>();
        thresholds_at_the_extremes::<u16>();
        thresholds_at_the_extremes::<u32>();
    }

    /// Merging summaries of different thresholds is rejected and leaves the target unchanged.
    fn mismatched_thresholds_are_rejected<S: Word>() {
        let mut left = ThresholdCrossings::<Checked, u32, S>::new(S::ZERO);
        let mut right = ThresholdCrossings::<Checked, u32, S>::new(S::MAX);
        let mut left_runs = ThresholdRuns::<Checked, u32, S>::new(S::ZERO);
        let other = if S::MIN == S::ZERO { S::MAX } else { S::MIN };
        let mut right_runs = ThresholdRuns::<Checked, u32, S>::new(other);
        for value in [S::MIN, S::MAX, S::ZERO] {
            left.update(value).expect("representable");
            right.update(value).expect("representable");
            left_runs.update(value).expect("representable");
            right_runs.update(value).expect("representable");
        }
        let (before, before_runs) = (left, left_runs);
        assert_eq!(left.merge(&right), Err(Error::InvalidConfiguration));
        assert_eq!(
            left_runs.merge(&right_runs),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!((left, left_runs), (before, before_runs));
    }

    #[test]
    fn mismatched_thresholds_are_rejected_at_every_width() {
        mismatched_thresholds_are_rejected::<i8>();
        mismatched_thresholds_are_rejected::<i16>();
        mismatched_thresholds_are_rejected::<i32>();
        mismatched_thresholds_are_rejected::<u8>();
        mismatched_thresholds_are_rejected::<u16>();
        mismatched_thresholds_are_rejected::<u32>();
    }
}

/// `SuccessiveDifference` against an `i128` sum of absolute differences.
mod successive_difference {
    use super::*;

    fn successive_difference_against_oracle<S: Word>() {
        for (name, values) in threshold_sets::<S>(0) {
            let wide: Vec<i128> = values.iter().map(|&x| x.wide()).collect();
            let mut difference = SuccessiveDifference::<Checked, u32, S>::new();
            assert_eq!(difference.snapshot(), None);
            let mut sum = 0i128;
            for (index, &value) in values.iter().enumerate() {
                difference.update(value).expect("representable");
                if index > 0 {
                    sum += (wide[index] - wide[index - 1]).abs();
                }
                let got = difference.snapshot().expect("defined");
                assert_eq!(got.samples as usize, index + 1, "{name}");
                assert_eq!(got.differences as usize, index, "{name}");
                assert_eq!(i128::from(got.absolute_sum), sum, "{name} at {index}");
                assert_eq!(got.first_sample, values[0], "{name}");
                assert_eq!(got.last_sample, value, "{name}");
                // The signed differences telescope to `last - first`, in the signed difference type.
                let net: i64 = got.net_difference().into();
                assert_eq!(i128::from(net), wide[index] - wide[0], "{name} at {index}");
                assert_eq!(got.quality, Quality::Complete);
                match got.mean_absolute() {
                    None => assert_eq!(index, 0, "{name}"),
                    Some(mean) => assert_eq!(
                        (i128::from(mean.numerator), mean.denominator.get()),
                        (sum, index as u64),
                        "{name}"
                    ),
                }
            }

            // Splitting anywhere and merging reproduces the whole, including the boundary
            // difference between the two parts.
            for split in 0..=values.len() {
                let mut left = SuccessiveDifference::<Checked, u32, S>::new();
                let mut right = SuccessiveDifference::<Checked, u32, S>::new();
                for &value in &values[..split] {
                    left.update(value).expect("representable");
                }
                for &value in &values[split..] {
                    right.update(value).expect("representable");
                }
                left.merge(&right).expect("representable");
                assert_eq!(left, difference, "{name} split {split}");
            }
        }
    }

    #[test]
    fn successive_differences_match_a_wide_sum_at_every_width() {
        successive_difference_against_oracle::<i8>();
        successive_difference_against_oracle::<i16>();
        successive_difference_against_oracle::<i32>();
        successive_difference_against_oracle::<u8>();
        successive_difference_against_oracle::<u16>();
        successive_difference_against_oracle::<u32>();
    }

    /// Every full swing is `2^BITS - 1`, the largest difference, exactly.
    fn full_swing_differences<S: Word>() {
        let mut difference = SuccessiveDifference::<Checked, u32, S>::new();
        for i in 0..65 {
            difference
                .update(if i % 2 == 0 { S::MIN } else { S::MAX })
                .expect("representable");
        }
        let snapshot = difference.snapshot().expect("defined");
        let swing = (1u64 << S::BITS) - 1;
        assert_eq!(snapshot.absolute_sum, 64 * swing);
        // The signed difference type holds the largest difference in both directions.
        let up: i64 = S::MAX.difference(S::MIN).into();
        let down: i64 = S::MIN.difference(S::MAX).into();
        assert_eq!((up, down), (swing as i64, -(swing as i64)));
        let net: i64 = snapshot.net_difference().into();
        assert_eq!(net, 0, "65 samples start and end at MIN");
    }

    #[test]
    fn full_swing_differences_are_exact_at_every_width() {
        full_swing_differences::<i8>();
        full_swing_differences::<i16>();
        full_swing_differences::<i32>();
        full_swing_differences::<u8>();
        full_swing_differences::<u16>();
        full_swing_differences::<u32>();
    }

    #[test]
    fn unsigned_differences_are_signed_one_size_up() {
        fn same<T>(_: T, _: T) {}
        same::<<u8 as SampleWord>::Difference>(0, 0_i16);
        same::<<u16 as SampleWord>::Difference>(0, 0_i32);
        same::<<u32 as SampleWord>::Difference>(0, 0_i64);
        same::<<i8 as SampleWord>::Difference>(0, 0_i16);
        same::<<i16 as SampleWord>::Difference>(0, 0_i32);
        same::<<i32 as SampleWord>::Difference>(0, 0_i64);
        // A falling unsigned stream has a negative net change.
        let mut difference = SuccessiveDifference::<Checked, u32, u16>::new();
        for value in [u16::MAX, 40_000, 3, 0] {
            difference.update(value).expect("representable");
        }
        let snapshot = difference.snapshot().expect("defined");
        assert_eq!(snapshot.net_difference(), -i32::from(u16::MAX));
        assert_eq!(snapshot.absolute_sum, u64::from(u16::MAX));
    }
}

/// `RunningMoments` against `i128` sums and a two-pass variance.
mod moments {
    use super::*;

    /// Widens the word's mean ratio, whose type differs between signed and unsigned words.
    trait MomentsWord: Word {
        fn mean(snapshot: RawMomentsSnapshot<u32, Self>) -> (i128, u64);
    }

    macro_rules! moments_word {
    ($($word:ty),*) => {$(
        impl MomentsWord for $word {
            fn mean(snapshot: RawMomentsSnapshot<u32, Self>) -> (i128, u64) {
                let mean = snapshot.mean().expect("complete moments");
                (mean.numerator.into(), mean.denominator.get().into())
            }
        }
    )*};
}
    moments_word!(i8, i16, i32, u8, u16, u32);

    /// `N^2 * variance` by the two-pass definition `sum((N * x - sum(x))^2) / N`, which shares no
    /// arithmetic with the library's one-pass `N * sum(x^2) - sum(x)^2`. Returned multiplied by `N`,
    /// so it stays an integer: `N * (N * sum(x^2) - sum(x)^2)`.
    fn two_pass_scaled_variance(values: &[i128]) -> i128 {
        let n = values.len() as i128;
        let sum: i128 = values.iter().sum();
        values.iter().map(|&x| (n * x - sum).pow(2)).sum()
    }

    fn moments_against_oracle<S: MomentsWord>() {
        for (name, values) in adversarial::<S>() {
            let wide: Vec<i128> = values.iter().map(|&x| x.wide()).collect();
            let mut moments = RunningMoments::<Checked, u32, S>::new();
            assert_eq!(moments.snapshot(), None);
            let (mut sum, mut squares) = (0i128, 0i128);
            for (index, &value) in values.iter().enumerate() {
                moments.update(value).expect("proven not to overflow");
                sum += wide[index];
                squares += wide[index] * wide[index];
                let n = index as i128 + 1;
                let snapshot = moments.snapshot().expect("defined after a sample");
                assert_eq!(i128::from(snapshot.samples.get()), n, "{name}");
                assert_eq!(snapshot.sum.into(), sum, "{name} at {index}");
                assert_eq!(
                    snapshot.sum_of_squares.into(),
                    u128::try_from(squares).expect("non-negative"),
                    "{name} at {index}"
                );
                assert_eq!(snapshot.quality, Quality::Complete);
                assert_eq!(S::mean(snapshot), (sum, n as u64), "{name}");
                let variance = snapshot.population_variance().expect("complete moments");
                assert_eq!(variance.denominator.get(), (n * n) as u64, "{name}");
                assert_eq!(
                    variance.numerator as i128 * n,
                    two_pass_scaled_variance(&wide[..=index]),
                    "{name} at {index}"
                );
            }
            // Merging the two sides of every split reproduces the whole.
            for split in 0..=values.len() {
                let mut left = RunningMoments::<Checked, u32, S>::new();
                let mut right = RunningMoments::<Checked, u32, S>::new();
                for &value in &values[..split] {
                    left.update(value).expect("representable");
                }
                for &value in &values[split..] {
                    right.update(value).expect("representable");
                }
                left.merge(&right).expect("representable");
                assert_eq!(left, moments, "{name} split {split}");
            }
        }
    }

    #[test]
    fn moments_and_variance_match_a_two_pass_oracle_at_every_width() {
        moments_against_oracle::<i8>();
        moments_against_oracle::<i16>();
        moments_against_oracle::<i32>();
        moments_against_oracle::<u8>();
        moments_against_oracle::<u16>();
        moments_against_oracle::<u32>();
    }

    /// The `i32` square sum passes `u64::MAX` after four full-scale samples and stays exact in
    /// `u128`; the variance of a constant extreme is exactly zero.
    #[test]
    fn i32_square_sums_widen_past_u64() {
        let mut moments = RunningMoments::<Checked, u32, i32>::new();
        for count in 1..=64u32 {
            moments.update(i32::MIN).expect("u128 holds the square sum");
            let snapshot = moments.snapshot().expect("defined");
            assert_eq!(snapshot.sum_of_squares, u128::from(count) << 62);
            assert_eq!(snapshot.population_variance().map(|v| v.numerator), Some(0));
        }
        assert!(moments.snapshot().expect("defined").sum_of_squares > u128::from(u64::MAX));
    }

    /// The `u32` square sum passes `u64::MAX` after two full-scale samples and stays exact in `u128`;
    /// the sum stays in `u64` for `u32::MAX` samples.
    #[test]
    fn u32_square_sums_widen_past_u64() {
        let mut moments = RunningMoments::<Checked, u32, u32>::new();
        let square = u128::from(u32::MAX).pow(2);
        for count in 1..=64u32 {
            moments.update(u32::MAX).expect("u128 holds the square sum");
            let snapshot = moments.snapshot().expect("defined");
            assert_eq!(snapshot.sum_of_squares, u128::from(count) * square);
            assert_eq!(snapshot.sum, u64::from(count) * u64::from(u32::MAX));
            assert_eq!(snapshot.population_variance().map(|v| v.numerator), Some(0));
        }
        assert!(moments.snapshot().expect("defined").sum_of_squares > u128::from(u64::MAX));
        // The unsigned mean is an unsigned ratio.
        let mean = moments
            .snapshot()
            .expect("defined")
            .mean()
            .expect("complete");
        assert_eq!(
            (mean.numerator, mean.denominator.get()),
            (64 * u64::from(u32::MAX), 64)
        );
    }
}

/// `EwVariance` against its exact West recurrence and closed forms.
mod ew_variance {
    use super::*;

    /// `round(value / 2^shift)` with ties away from zero, exact for every `i128` (the magnitude is
    /// taken in `u128`, so `2^126` innovations do not overflow).
    fn round_ties_away_wide(value: i128, shift: u32) -> i128 {
        if shift == 0 {
            return value;
        }
        let magnitude = value.unsigned_abs();
        let quotient = magnitude >> shift;
        let remainder = magnitude & ((1u128 << shift) - 1);
        let rounded = quotient + u128::from(remainder >= 1u128 << (shift - 1));
        let rounded = i128::try_from(rounded).expect("no larger than the input");
        if value < 0 { -rounded } else { rounded }
    }

    /// The declared West recurrence, each step evaluated exactly in `i128` and rounded once by the
    /// declared ties-away policy: `m' = m + round((x - m) / 2^A)` and
    /// `v' = v + round(((x - m) * (x - m') - v) / 2^A)`, from `m = x, v = 0` at the first sample.
    fn ew_variance_against_oracle<S: Word, const A: u32, const F: u32>() {
        for (name, values) in adversarial::<S>() {
            let mut variance = EwVariance::<A, F, NearestTiesAway, Checked, u32, S>::new();
            let mut oracle: Option<(i128, i128)> = None;
            for &value in &values {
                variance.update(value).expect("proven not to overflow");
                let x = value.wide() << F;
                oracle = Some(match oracle {
                    None => (x, 0),
                    Some((mean, var)) => {
                        let next = mean + round_ties_away_wide(x - mean, A);
                        let innovation = (x - mean) * (x - next);
                        (next, var + round_ties_away_wide(innovation - var, A))
                    }
                });
                let (mean, var) = oracle.expect("set above");
                let snapshot = variance.snapshot().expect("defined after a sample");
                assert_eq!(i128::from(snapshot.mean_q), mean, "{name} A={A} F={F}");
                assert!(var >= 0, "{name}");
                assert_eq!(snapshot.variance_q, var as u128, "{name} A={A} F={F}");
                let (lower, upper) = (min_wide::<S>() << F, max_wide::<S>() << F);
                assert!((lower..=upper).contains(&mean), "{name}");
                assert_eq!(snapshot.fractional_bits, F);
                assert_eq!(snapshot.alpha_shift, A);
                assert_eq!(snapshot.quality, Quality::Approximate);
            }
            // A constant signal has exactly zero weighted variance.
            if values.windows(2).all(|pair| pair[0] == pair[1]) {
                assert_eq!(oracle.map(|(_, var)| var), Some(0), "{name}");
            }
        }
    }

    fn ew_variance_at_width<S: Word>() {
        ew_variance_against_oracle::<S, 0, 0>();
        ew_variance_against_oracle::<S, 1, 0>();
        ew_variance_against_oracle::<S, 3, 4>();
        ew_variance_against_oracle::<S, 4, 16>();
        ew_variance_against_oracle::<S, 8, 31>();
        ew_variance_against_oracle::<S, 1, 31>();
        // The largest accepted shift and format together.
        ew_variance_against_oracle::<S, 62, 31>();
    }

    #[test]
    fn ew_variance_matches_its_exact_recurrence_at_every_width() {
        ew_variance_at_width::<i8>();
        ew_variance_at_width::<i16>();
        ew_variance_at_width::<i32>();
        ew_variance_at_width::<u8>();
        ew_variance_at_width::<u16>();
        ew_variance_at_width::<u32>();
    }

    /// Closed forms that don't go through the recurrence. At `A = 0` the weight is one, so the mean
    /// is the latest sample and the variance stays zero. At `A = 1`, a constant run at `c` followed by
    /// one sample `c + 2k` moves the mean to `c + k` with innovation `2k * k`, so the variance is
    /// exactly `k^2` (in Q, `(k << F)^2`).
    macro_rules! ew_variance_closed_forms {
    ($($word:ty),*) => {$(
        for (name, values) in adversarial::<$word>() {
            let mut whole = EwVariance::<0, 7, NearestTiesAway, Checked, u32, $word>::new();
            for &value in &values {
                whole.update(value).expect("in range");
                let snapshot = whole.snapshot().expect("defined");
                assert_eq!(i128::from(snapshot.mean_q), i128::from(value) << 7, "{name}");
                assert_eq!(snapshot.variance_q, 0, "{name}");
            }
        }
        let low = <$word>::MIN;
        let k = (i128::from(<$word>::MAX) - i128::from(low)) / 2;
        let step = <$word>::try_from(i128::from(low) + 2 * k).expect("within the word");
        let mut integer = EwVariance::<1, 0, NearestTiesAway, Checked, u32, $word>::new();
        let mut q31 = EwVariance::<1, 31, NearestTiesAway, Checked, u32, $word>::new();
        for sample in [low, low, low, step] {
            integer.update(sample).expect("in range");
            q31.update(sample).expect("in range");
        }
        assert_eq!(
            integer.snapshot().expect("defined").variance_q,
            (k * k) as u128
        );
        assert_eq!(
            q31.snapshot().expect("defined").variance_q,
            ((k << 31) * (k << 31)) as u128
        );
        assert_eq!(
            i128::from(q31.snapshot().expect("defined").mean_q),
            (i128::from(low) + k) << 31
        );
    )*};
}

    #[test]
    fn ew_variance_meets_closed_forms_at_every_width() {
        ew_variance_closed_forms!(i8, i16, i32, u8, u16, u32);
    }

    #[test]
    fn ew_variance_formats_follow_one_rule_at_every_width() {
        use krabilorean::online::{EW_VARIANCE_MAX_ALPHA_SHIFT, ew_variance_max_fractional_bits};
        for bits in [8, 16, 32] {
            assert_eq!(ew_variance_max_fractional_bits(bits), 31);
        }
        assert_eq!(EW_VARIANCE_MAX_ALPHA_SHIFT, 62);
    }
}

/// Descriptor ids and representations carry the word, and the `i16` forms equal the metadata constants.
mod descriptors {
    use super::*;

    #[test]
    fn descriptors_carry_the_width_and_keep_i16_identities() {
        let i8_extrema = Extrema::<Checked, u32, i8>::new().descriptor();
        let i16_extrema = Extrema::<Checked, u32, i16>::new().descriptor();
        let i32_extrema = Extrema::<Checked, u32, i32>::new().descriptor();
        assert_eq!(i8_extrema.id, "org.krabilorean/online/extrema/i8-u32/v1");
        assert_eq!(i16_extrema.id, "org.krabilorean/online/extrema/i16-u32/v1");
        assert_eq!(i32_extrema.id, "org.krabilorean/online/extrema/i32-u32/v1");
        assert_eq!(i8_extrema.representation, Representation::I8);
        assert_eq!(i16_extrema.representation, Representation::I16);
        assert_eq!(i32_extrema.representation, Representation::I32);
        assert_eq!(
            Minimum::<Checked, u32, i8>::new().descriptor().id,
            "org.krabilorean/online/minimum/i8-u32/v1"
        );
        assert_eq!(
            Maximum::<Checked, u32, i32>::new().descriptor().id,
            "org.krabilorean/online/maximum/i32-u32/v1"
        );

        let mean = EwMean::<4, 8, NearestTiesAway, Saturating, u32, i8>::new();
        assert_eq!(
            mean.descriptor().id,
            "org.krabilorean/online/ew-mean/i8-u32-q/v1"
        );
        let mean = EwMean::<4, 8, NearestTiesAway, Saturating, u32, i16>::new();
        assert_eq!(
            mean.descriptor().id,
            "org.krabilorean/online/ew-mean/i16-u32-q/v1"
        );
        let mean = EwMean::<4, 8, NearestTiesAway, Saturating, u32, i32>::new();
        assert_eq!(
            mean.descriptor().id,
            "org.krabilorean/online/ew-mean/i32-u32-q/v1"
        );

        let bounds = HistogramBounds::<i8>::new(-5, 5).expect("valid");
        let histogram = LinearHistogram::<4, Checked, u32, i8>::new(bounds);
        let descriptor = histogram.descriptor();
        assert_eq!(
            descriptor.profile.id,
            "org.krabilorean/online/linear-histogram/inclusive-i8-u32/v1"
        );
        assert_eq!(
            (descriptor.lower, descriptor.upper, descriptor.bins),
            (-5i8, 5i8, 4)
        );
        let bounds = HistogramBounds::<i32>::new(-5, 5).expect("valid");
        let histogram = LinearHistogram::<4, Checked, u32, i32>::new(bounds);
        assert_eq!(
            histogram.descriptor().profile.id,
            "org.krabilorean/online/linear-histogram/inclusive-i32-u32/v1"
        );
        let bounds = HistogramBounds::new(-5, 5).expect("valid");
        let histogram = LinearHistogram::<4, Checked, u32, i16>::new(bounds);
        assert_eq!(
            histogram.descriptor().profile.id,
            "org.krabilorean/online/linear-histogram/inclusive-i16-u32/v1"
        );

        let p8 = PowerOfTwoHistogram::<16, Checked, u32, i8>::new().descriptor();
        let p16 = PowerOfTwoHistogram::<32, Checked, u32, i16>::new().descriptor();
        let p32 = PowerOfTwoHistogram::<64, Checked, u32, i32>::new().descriptor();
        assert_eq!(
            p8.profile.id,
            "org.krabilorean/online/power-of-two-histogram/signed-i8-u32/v2"
        );
        assert_eq!(
            p16.profile.id,
            "org.krabilorean/online/power-of-two-histogram/signed-i16-u32/v2"
        );
        assert_eq!(
            p32.profile.id,
            "org.krabilorean/online/power-of-two-histogram/signed-i32-u32/v2"
        );
        assert_eq!(
            (
                p8.full_resolution_buckets,
                p16.full_resolution_buckets,
                p32.full_resolution_buckets
            ),
            (16, 32, 64)
        );
    }

    #[test]
    fn threshold_and_difference_descriptors_carry_the_width() {
        use krabilorean::metadata::Descriptor;
        let ids = |c: Descriptor, r: Descriptor, d: Descriptor| [c.id, r.id, d.id];
        assert_eq!(
            ids(
                ThresholdCrossings::<Checked, u32, i8>::new(0).descriptor(),
                ThresholdRuns::<Checked, u32, i8>::new(0).descriptor(),
                SuccessiveDifference::<Checked, u32, i8>::new().descriptor(),
            ),
            [
                "org.krabilorean/online/threshold-crossings/inclusive-high-i8-u32/v2",
                "org.krabilorean/online/threshold-runs/strict-high-i8-u32/v2",
                "org.krabilorean/online/mean-absolute-successive-difference/i8-u32-u64/v2",
            ]
        );
        assert_eq!(
            ids(
                ThresholdCrossings::<Checked, u32, i16>::new(0).descriptor(),
                ThresholdRuns::<Checked, u32, i16>::new(0).descriptor(),
                SuccessiveDifference::<Checked, u32, i16>::new().descriptor(),
            ),
            [
                "org.krabilorean/online/threshold-crossings/inclusive-high-i16-u32/v2",
                "org.krabilorean/online/threshold-runs/strict-high-i16-u32/v2",
                "org.krabilorean/online/mean-absolute-successive-difference/i16-u32-u64/v2",
            ]
        );
        assert_eq!(
            ids(
                ThresholdCrossings::<Checked, u32, i32>::new(0).descriptor(),
                ThresholdRuns::<Checked, u32, i32>::new(0).descriptor(),
                SuccessiveDifference::<Checked, u32, i32>::new().descriptor(),
            ),
            [
                "org.krabilorean/online/threshold-crossings/inclusive-high-i32-u32/v2",
                "org.krabilorean/online/threshold-runs/strict-high-i32-u32/v2",
                "org.krabilorean/online/mean-absolute-successive-difference/i32-u32-u64/v2",
            ]
        );
        // The i16 forms equal the metadata constants, field for field.
        assert_eq!(
            ThresholdCrossings::<Checked, u32, i16>::new(0).descriptor(),
            krabilorean::metadata::ONLINE_THRESHOLD_CROSSINGS
        );
        assert_eq!(
            ThresholdRuns::<Checked, u32, i16>::new(0).descriptor(),
            krabilorean::metadata::ONLINE_THRESHOLD_RUNS
        );
        assert_eq!(
            SuccessiveDifference::<Checked, u32, i16>::new().descriptor(),
            krabilorean::metadata::ONLINE_SUCCESSIVE_DIFFERENCE
        );
    }

    #[test]
    fn moments_and_ew_variance_descriptors_carry_the_width() {
        use krabilorean::metadata::{
            ONLINE_POPULATION_VARIANCE, ONLINE_RAW_MOMENTS, adaptive_ew_variance,
        };
        let i8m = RunningMoments::<Checked, u32, i8>::new();
        let i16m = RunningMoments::<Checked, u32, i16>::new();
        let i32m = RunningMoments::<Checked, u32, i32>::new();
        assert_eq!(
            i8m.descriptor(),
            krabilorean::online::raw_moments_descriptor::<i8, u32>()
        );
        assert_eq!(i16m.descriptor(), ONLINE_RAW_MOMENTS);
        assert_eq!(
            i32m.descriptor(),
            krabilorean::online::raw_moments_descriptor::<i32, u32>()
        );
        assert_eq!(
            i8m.population_variance_descriptor(),
            krabilorean::online::population_variance_descriptor::<i8, u32>()
        );
        assert_eq!(
            i16m.population_variance_descriptor(),
            ONLINE_POPULATION_VARIANCE
        );
        assert_eq!(
            i32m.population_variance_descriptor(),
            krabilorean::online::population_variance_descriptor::<i32, u32>()
        );
        assert_eq!(
            ONLINE_RAW_MOMENTS.id,
            "org.krabilorean/online/raw-moments/i16-u32-i64-u64/v1"
        );
        assert_eq!(
            krabilorean::online::raw_moments_descriptor::<i32, u32>().id,
            "org.krabilorean/online/raw-moments/i32-u32-i64-u128/v1"
        );
        for descriptor in [
            krabilorean::online::raw_moments_descriptor::<i8, u32>(),
            krabilorean::online::raw_moments_descriptor::<i32, u32>(),
        ] {
            assert_eq!(descriptor.history, ONLINE_RAW_MOMENTS.history);
            assert_eq!(descriptor.representation, ONLINE_RAW_MOMENTS.representation);
        }
        for descriptor in [
            krabilorean::online::population_variance_descriptor::<i8, u32>(),
            krabilorean::online::population_variance_descriptor::<i32, u32>(),
        ] {
            assert_eq!(
                descriptor.representation,
                ONLINE_POPULATION_VARIANCE.representation
            );
        }

        let i8v = EwVariance::<3, 16, NearestTiesAway, Checked, u32, i8>::new();
        let i16v = EwVariance::<3, 16, NearestTiesAway, Checked, u32, i16>::new();
        let i32v = EwVariance::<3, 16, NearestTiesAway, Checked, u32, i32>::new();
        assert_eq!(i16v.descriptor(), adaptive_ew_variance(3));
        assert_eq!(
            i8v.descriptor().id,
            "org.krabilorean/online/ew-variance/west-i8-u32-q/v1"
        );
        assert_eq!(
            i32v.descriptor().id,
            "org.krabilorean/online/ew-variance/west-i32-u32-q/v1"
        );
        for descriptor in [i8v.descriptor(), i32v.descriptor()] {
            assert_eq!(descriptor.representation, i16v.descriptor().representation);
            assert_eq!(descriptor.history, i16v.descriptor().history);
        }
    }

    #[test]
    fn unsigned_descriptors_carry_the_width() {
        use krabilorean::metadata::{ONLINE_POWER_OF_TWO_HISTOGRAM, ONLINE_RAW_MOMENTS};
        let ids = |word: &str| {
            [
                format!("org.krabilorean/online/minimum/{word}-u32/v1"),
                format!("org.krabilorean/online/maximum/{word}-u32/v1"),
                format!("org.krabilorean/online/extrema/{word}-u32/v1"),
                format!("org.krabilorean/online/threshold-crossings/inclusive-high-{word}-u32/v2"),
                format!("org.krabilorean/online/threshold-runs/strict-high-{word}-u32/v2"),
                format!(
                    "org.krabilorean/online/mean-absolute-successive-difference/{word}-u32-u64/v2"
                ),
                format!("org.krabilorean/online/linear-histogram/inclusive-{word}-u32/v1"),
                format!("org.krabilorean/online/unsigned-power-of-two-histogram/{word}-u32/v1"),
                format!("org.krabilorean/online/ew-mean/{word}-u32-q/v1"),
                format!("org.krabilorean/online/ew-variance/west-{word}-u32-q/v1"),
            ]
        };
        fn actual<S: Word>() -> [&'static str; 10] {
            let bounds = HistogramBounds::<S>::new(S::ZERO, S::MAX).expect("valid");
            [
                Minimum::<Checked, u32, S>::new().descriptor().id,
                Maximum::<Checked, u32, S>::new().descriptor().id,
                Extrema::<Checked, u32, S>::new().descriptor().id,
                ThresholdCrossings::<Checked, u32, S>::new(S::ZERO)
                    .descriptor()
                    .id,
                ThresholdRuns::<Checked, u32, S>::new(S::ZERO)
                    .descriptor()
                    .id,
                SuccessiveDifference::<Checked, u32, S>::new()
                    .descriptor()
                    .id,
                LinearHistogram::<4, Checked, u32, S>::new(bounds)
                    .descriptor()
                    .profile
                    .id,
                PowerOfTwoHistogram::<4, Checked, u32, S>::new()
                    .descriptor()
                    .profile
                    .id,
                EwMean::<4, 8, NearestTiesAway, Checked, u32, S>::new()
                    .descriptor()
                    .id,
                EwVariance::<4, 8, NearestTiesAway, Checked, u32, S>::new()
                    .descriptor()
                    .id,
            ]
        }
        assert_eq!(actual::<u8>().map(str::to_owned), ids("u8"));
        assert_eq!(actual::<u16>().map(str::to_owned), ids("u16"));
        assert_eq!(actual::<u32>().map(str::to_owned), ids("u32"));
        assert_eq!(
            Extrema::<Checked, u32, u16>::new()
                .descriptor()
                .representation,
            Representation::U16
        );
        assert_eq!(
            RunningMoments::<Checked, u32, u8>::new().descriptor().id,
            "org.krabilorean/online/raw-moments/u8-u32-u64-u64/v1"
        );
        assert_eq!(
            RunningMoments::<Checked, u32, u32>::new().descriptor(),
            krabilorean::online::raw_moments_descriptor::<u32, u32>()
        );
        assert_eq!(
            krabilorean::online::raw_moments_descriptor::<u32, u32>().representation,
            Representation::UnsignedRatio
        );
        assert_eq!(
            krabilorean::online::raw_moments_descriptor::<u32, u32>().history,
            ONLINE_RAW_MOMENTS.history
        );
        assert_eq!(
            RunningMoments::<Checked, u32, u16>::new()
                .population_variance_descriptor()
                .id,
            "org.krabilorean/online/population-variance/u16-u32-u128-u64/v1"
        );
        let unsigned = PowerOfTwoHistogram::<4, Checked, u32, u16>::new().descriptor();
        assert_eq!(unsigned.full_resolution_buckets, 16);
        // The unsigned partition has its own semantic provenance, not the signed one's.
        assert_eq!(
            unsigned.profile.provenance,
            krabilorean::metadata::KRABILOREAN_UNSIGNED_LOG_HISTOGRAM_V1
        );
        assert_ne!(
            unsigned.profile.provenance,
            ONLINE_POWER_OF_TWO_HISTOGRAM.provenance
        );
        assert_eq!(
            unsigned.profile.history,
            ONLINE_POWER_OF_TWO_HISTOGRAM.history
        );
    }
}

/// `ExactCategoricalTable`, `HeavyHitters` and `OrdinalDrift` over every integer word, two
/// fixed-point words and both finite float words.
mod comparison_families {
    use std::collections::BTreeMap;

    use const_fixed::types::extra::{U16, U24};
    use const_fixed::{FixedI32, FixedU32};
    use krabilorean::Error;
    use krabilorean::distribution::{CountBounds, Quantile, ValueBounds};
    use krabilorean::float::Finite;
    use krabilorean::metadata::{ONLINE_BOUNDED_HEAVY_HITTERS, ONLINE_EXACT_CATEGORICAL};
    use krabilorean::online::{
        ExactCategoricalTable, HeavyHitters, OrdinalDrift, exact_categorical_descriptor,
        heavy_hitters_descriptor,
    };
    use krabilorean::policy::Checked;
    use krabilorean::sample::SampleValue;

    /// A deterministic stream over a small alphabet with ties, repeats and both `i16` extremes.
    fn stream(length: usize, seed: u32) -> Vec<i16> {
        const ALPHABET: [i16; 9] = [i16::MIN, -1_000, -7, -1, 0, 1, 7, 1_000, i16::MAX];
        let mut state = seed;
        (0..length)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                // Skew toward the low letters so some keys are heavy.
                let pick = ((state >> 16) % 23) as usize;
                ALPHABET[if pick < 9 { pick } else { pick % 4 }]
            })
            .collect()
    }

    // Strictly increasing maps from `i16`, each reaching the target's MIN and MAX.
    fn to_i32(x: i16) -> i32 {
        (i32::from(x) << 16) + (i32::from(x) + 32_768)
    }
    /// Strictly increasing on the stream's alphabet, which is all `i8` needs.
    fn to_i8(x: i16) -> i8 {
        match x {
            i16::MIN => i8::MIN,
            i16::MAX => i8::MAX,
            -1_000 => -100,
            1_000 => 100,
            x => i8::try_from(x).expect("small letters fit"),
        }
    }
    /// The `i8` map shifted by 128, so `i16::MIN` lands on 0 and `i16::MAX` on 255.
    fn to_u8(x: i16) -> u8 {
        u8::try_from(i16::from(to_i8(x)) + 128).expect("non-negative")
    }
    fn to_u32(x: i16) -> u32 {
        u32::try_from(i32::from(x) + 32_768).expect("non-negative") * 65_537
    }
    fn to_fixed_i32(x: i16) -> FixedI32<U16> {
        FixedI32::from_bits(to_i32(x))
    }
    fn to_fixed_u32(x: i16) -> FixedU32<U24> {
        FixedU32::from_bits(to_u32(x))
    }
    fn to_f32(x: i16) -> Finite<f32> {
        Finite::new(f32::from(x) / 8.0).expect("finite")
    }
    fn to_f64(x: i16) -> Finite<f64> {
        Finite::new(f64::from(x) * (f64::MAX / 32_768.0)).expect("finite")
    }

    /// Runs every check for one word, given its order-preserving map from `i16`.
    fn every_check<S: SampleValue>(map: fn(i16) -> S) {
        assert_eq!(map(i16::MIN), map(i16::MIN).min(S::MAX));
        for seed in [1, 7, 42, 2_024] {
            let samples = stream(400, seed);
            categorical::<S>(&samples, map);
            heavy_hitters::<S>(&samples, map);
            ordinal::<S>(&samples, map);
        }
        edge_cases::<S>(map);
    }

    fn categorical<S: SampleValue>(samples: &[i16], map: fn(i16) -> S) {
        // Capacity 9 holds the whole alphabet; capacity 5 must reject new keys.
        let mut wide = ExactCategoricalTable::<9, Checked, u32, S>::new();
        let mut narrow = ExactCategoricalTable::<5, Checked, u32, S>::new();
        let mut reference = ExactCategoricalTable::<5, Checked, u32, i16>::new();
        let mut oracle: BTreeMap<S, u32> = BTreeMap::new();
        let mut narrow_oracle: BTreeMap<S, u32> = BTreeMap::new();
        for &raw in samples {
            let sample = map(raw);
            wide.update(sample).expect("capacity holds the alphabet");
            *oracle.entry(sample).or_default() += 1;

            let before = narrow;
            let accepted = narrow.update(sample);
            let reference_accepted = reference.update(raw);
            assert_eq!(accepted, reference_accepted);
            if narrow_oracle.len() == 5 && !narrow_oracle.contains_key(&sample) {
                assert_eq!(accepted, Err(Error::CapacityExceeded));
                assert_eq!(
                    narrow, before,
                    "a rejected key leaves the table bit-identical"
                );
            } else {
                assert_eq!(accepted, Ok(()));
                *narrow_oracle.entry(sample).or_default() += 1;
            }
        }
        assert_eq!(categories(&wide), oracle.into_iter().collect::<Vec<_>>());
        assert_eq!(
            categories(&narrow),
            narrow_oracle.into_iter().collect::<Vec<_>>()
        );
        let mapped: Vec<_> = categories(&reference)
            .into_iter()
            .map(|(value, count)| (map(value), count))
            .collect();
        assert_eq!(categories(&narrow), mapped);
        assert_eq!(narrow.snapshot().samples, reference.snapshot().samples);

        // Merge is the sorted union of two halves, which must equal the whole stream's table.
        let (first, second) = samples.split_at(samples.len() / 2);
        let mut left = ExactCategoricalTable::<9, Checked, u32, S>::new();
        let mut right = ExactCategoricalTable::<9, Checked, u32, S>::new();
        for &raw in first {
            left.update(map(raw)).expect("fits");
        }
        for &raw in second {
            right.update(map(raw)).expect("fits");
        }
        left.merge(&right).expect("union fits");
        assert_eq!(categories(&left), categories(&wide));
        assert_eq!(left.snapshot().samples, wide.snapshot().samples);
    }

    fn categories<const N: usize, S: SampleValue>(
        table: &ExactCategoricalTable<N, Checked, u32, S>,
    ) -> Vec<(S, u32)> {
        let snapshot = table.snapshot();
        (0..snapshot.occupied)
            .map(|index| {
                let category = snapshot.category(index).expect("occupied");
                (category.value, category.count.get())
            })
            .collect()
    }

    fn heavy_hitters<S: SampleValue>(samples: &[i16], map: fn(i16) -> S) {
        const CAPACITY: usize = 3;
        let mut summary = HeavyHitters::<CAPACITY, Checked, u32, S>::new();
        let mut reference = HeavyHitters::<CAPACITY, Checked, u32, i16>::new();
        let mut truth: BTreeMap<S, u32> = BTreeMap::new();
        for (seen, &raw) in samples.iter().enumerate() {
            summary.update(map(raw)).expect("update");
            reference.update(raw).expect("update");
            *truth.entry(map(raw)).or_default() += 1;

            // The Misra-Gries guarantee, checked after every sample against exact counts.
            let snapshot = summary.snapshot();
            let n = u32::try_from(seen + 1).expect("small");
            assert!(snapshot.maximum_error <= n / (CAPACITY as u32 + 1));
            for (&key, &count) in &truth {
                let bounds = snapshot.estimate(key).expect("unsaturated");
                assert!(
                    bounds.minimum <= count && count <= bounds.maximum,
                    "{key:?}"
                );
                assert!(count - bounds.minimum <= snapshot.maximum_error);
                if snapshot.maximum_error == 0 {
                    assert_eq!(bounds.minimum, count, "exact before any reduction");
                }
            }
        }

        // Order isomorphism with the i16 form.
        let ours = summary.snapshot();
        let theirs = reference.snapshot();
        assert_eq!(
            (
                ours.occupied,
                ours.samples,
                ours.maximum_error,
                ours.quality
            ),
            (
                theirs.occupied,
                theirs.samples,
                theirs.maximum_error,
                theirs.quality
            )
        );
        for index in 0..ours.occupied {
            let mine = ours
                .candidate(index)
                .expect("unsaturated")
                .expect("occupied");
            let other = theirs
                .candidate(index)
                .expect("unsaturated")
                .expect("occupied");
            assert_eq!((mine.value, mine.count), (map(other.value), other.count));
        }
        match (
            ours.mode().expect("unsaturated"),
            theirs.mode().expect("unsaturated"),
        ) {
            (Some(mine), Some(other)) => {
                assert_eq!(mine.candidate.value, map(other.candidate.value));
                assert_eq!(mine.guaranteed, other.guaranteed);
            }
            (mine, other) => assert_eq!(mine.is_none(), other.is_none()),
        }
        for threshold in [i16::MIN, -7, 0, 1, i16::MAX] {
            assert_eq!(
                ours.tail_bounds(map(threshold)),
                theirs.tail_bounds(threshold)
            );
        }
        for (numerator, denominator) in [(0, 1), (1, 4), (1, 2), (1, 1)] {
            let quantile = Quantile::new(numerator, denominator).expect("in range");
            let mine = ours.quantile_bounds(quantile).expect("query");
            let other = theirs.quantile_bounds(quantile).expect("query");
            match (mine, other) {
                (Some(mine), Some(other)) => {
                    assert_eq!(mine.rank, other.rank);
                    let expected = if ours.maximum_error > 0 {
                        // After information loss the bounds are the word's whole domain.
                        ValueBounds::new(S::MIN, S::MAX).expect("ordered")
                    } else {
                        ValueBounds::new(map(other.values.lower()), map(other.values.upper()))
                            .expect("ordered")
                    };
                    assert_eq!(mine.values, expected);
                }
                (mine, other) => assert_eq!(mine.is_none(), other.is_none()),
            }
        }
    }

    fn ordinal<S: SampleValue>(samples: &[i16], map: fn(i16) -> S) {
        let mut drift = OrdinalDrift::<3, 8, Checked, u32, S>::new();
        let mut reference = OrdinalDrift::<3, 8, Checked, u32, i16>::new();
        for (seen, &raw) in samples.iter().enumerate() {
            drift.update(map(raw)).expect("update");
            reference.update(raw).expect("update");
            let snapshot = drift.snapshot();
            assert_eq!(snapshot, reference.snapshot());
            let mapped: Vec<S> = samples[..=seen].iter().map(|&x| map(x)).collect();
            for (horizon, length) in [(snapshot.short, 3), (snapshot.long, 8)] {
                let suffix = &mapped[mapped.len().saturating_sub(length)..];
                let (mut rising, mut falling, mut ties) = (0, 0, 0);
                for pair in suffix.windows(2) {
                    match pair[1].cmp(&pair[0]) {
                        core::cmp::Ordering::Greater => rising += 1,
                        core::cmp::Ordering::Less => falling += 1,
                        core::cmp::Ordering::Equal => ties += 1,
                    }
                }
                assert_eq!(
                    (
                        horizon.samples,
                        horizon.rising,
                        horizon.falling,
                        horizon.ties
                    ),
                    (suffix.len(), rising, falling, ties)
                );
            }
            assert_eq!(snapshot.samples_seen, seen as u32 + 1);
        }
    }

    /// Extremes, a constant signal, a full table and a merge that cannot fit.
    fn edge_cases<S: SampleValue>(map: fn(i16) -> S) {
        let mut table = ExactCategoricalTable::<2, Checked, u32, S>::new();
        table.update(S::MAX).expect("first key");
        table.update(S::MIN).expect("second key");
        table.update(S::MAX).expect("existing key while full");
        let before = table;
        assert_eq!(table.update(map(0)), Err(Error::CapacityExceeded));
        assert_eq!(table, before);
        let snapshot = table.snapshot();
        assert_eq!(
            snapshot.category(0).map(|c| (c.value, c.count.get())),
            Some((S::MIN, 1))
        );
        assert_eq!(
            snapshot.category(1).map(|c| (c.value, c.count.get())),
            Some((S::MAX, 2))
        );

        let mut other = ExactCategoricalTable::<2, Checked, u32, S>::new();
        other.update(map(0)).expect("key");
        assert_eq!(table.merge(&other), Err(Error::CapacityExceeded));
        assert_eq!(
            table, before,
            "a rejected merge leaves the table bit-identical"
        );
        table.reset();
        assert_eq!(table, ExactCategoricalTable::new());

        let mut constant = OrdinalDrift::<2, 4, Checked, u32, S>::new();
        for _ in 0..6 {
            constant.update(S::MIN).expect("update");
        }
        let snapshot = constant.snapshot();
        assert_eq!((snapshot.long.ties, snapshot.long.rising), (3, 0));
        assert_eq!(snapshot.long.balance.map(|b| b.numerator), Some(0));

        let mut heavy = HeavyHitters::<1, Checked, u32, S>::new();
        heavy.update(S::MIN).expect("update");
        heavy.update(S::MAX).expect("update");
        let snapshot = heavy.snapshot();
        assert_eq!((snapshot.occupied, snapshot.maximum_error), (0, 1));
        assert_eq!(
            snapshot.estimate(S::MAX),
            Ok(CountBounds {
                minimum: 0,
                maximum: 1
            })
        );
    }

    #[test]
    fn integer_words() {
        every_check::<i32>(to_i32);
        every_check::<u32>(to_u32);
        every_check::<i16>(|x| x);
        every_check::<i8>(to_i8);
        every_check::<u8>(to_u8);
        every_check::<u16>(|x| u16::try_from(i32::from(x) + 32_768).expect("in range"));
    }

    #[test]
    fn fixed_point_words() {
        every_check::<FixedI32<U16>>(to_fixed_i32);
        every_check::<FixedU32<U24>>(to_fixed_u32);
    }

    #[test]
    fn finite_floats() {
        every_check::<Finite<f32>>(to_f32);
        every_check::<Finite<f64>>(to_f64);
    }

    /// Negative zero is one key with zero, and keys are exact float values.
    #[test]
    fn float_keys_are_exact_values() {
        let mut table = ExactCategoricalTable::<4, Checked, u32, Finite<f64>>::new();
        let tenth = core::hint::black_box(1.0_f64) / 10.0;
        for value in [0.0, -0.0, 0.1, tenth, 0.1 + 0.2, 0.3] {
            table
                .update(Finite::new(value).expect("finite"))
                .expect("fits");
        }
        let snapshot = table.snapshot();
        // 1/10 rounds to the same double as 0.1, so it is the same key; 0.1 + 0.2 is not 0.3.
        let found: Vec<_> = (0..snapshot.occupied)
            .map(|index| snapshot.category(index).expect("occupied"))
            .map(|category| (category.value.get(), category.count.get()))
            .collect();
        assert_eq!(
            found,
            vec![(0.0, 2), (0.1, 2), (0.3, 1), (0.30000000000000004, 1)]
        );
        assert_eq!(found[0].0.to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn descriptors_carry_the_word() {
        assert_eq!(
            exact_categorical_descriptor::<i16, u32>(),
            ONLINE_EXACT_CATEGORICAL,
            "the i16 descriptor is unchanged"
        );
        assert_eq!(
            heavy_hitters_descriptor::<i16, u32>(),
            ONLINE_BOUNDED_HEAVY_HITTERS
        );
        assert_eq!(
            ONLINE_EXACT_CATEGORICAL.id,
            "org.krabilorean/online/exact-categorical/sorted-reject-new-i16-u32/v1"
        );
        assert_eq!(
            ONLINE_BOUNDED_HEAVY_HITTERS.id,
            "org.krabilorean/online/heavy-hitters/misra-gries-i16-u32/v1"
        );
        for (id, expected) in [
            (
                exact_categorical_descriptor::<i32, u32>().id,
                "org.krabilorean/online/exact-categorical/sorted-reject-new-i32-u32/v1",
            ),
            (
                exact_categorical_descriptor::<u32, u32>().id,
                "org.krabilorean/online/exact-categorical/sorted-reject-new-u32-u32/v1",
            ),
            (
                exact_categorical_descriptor::<Finite<f32>, u32>().id,
                "org.krabilorean/online/exact-categorical/sorted-reject-new-f32-u32/v1",
            ),
            (
                heavy_hitters_descriptor::<i32, u32>().id,
                "org.krabilorean/online/heavy-hitters/misra-gries-i32-u32/v1",
            ),
            (
                heavy_hitters_descriptor::<Finite<f64>, u32>().id,
                "org.krabilorean/online/heavy-hitters/misra-gries-f64-u32/v1",
            ),
        ] {
            assert_eq!(id, expected);
        }
        let fixed = exact_categorical_descriptor::<FixedI32<U16>, u32>().id;
        assert!(fixed.contains("i32q16"), "{fixed}");

        let table = ExactCategoricalTable::<4, Checked, u32, i32>::new();
        assert_eq!(
            table.descriptor().profile,
            exact_categorical_descriptor::<i32, u32>()
        );
        let heavy = HeavyHitters::<4, Checked, u32, u32>::new();
        assert_eq!(
            heavy.descriptor().profile,
            heavy_hitters_descriptor::<u32, u32>()
        );
    }
}
