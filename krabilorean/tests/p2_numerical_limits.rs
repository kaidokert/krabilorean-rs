//! Corpus-scoped numerical limits of the P² estimator pinned in `tests/data/p2-numerical-limits.csv`
//! (regression contracts for these corpora, not general bounds).
//!
//! Regenerate with `KRABILOREAN_UPDATE_P2_LIMITS=1 cargo test -p krabilorean --test p2_numerical_limits`.

mod common;

use common::float_p2::FloatP2;
use common::lcg::lcg32;

use krabilorean::Quality;
use krabilorean::distribution::Quantile;
use krabilorean::online::P2Quantile;

const QUANTILES: [(u32, u32); 7] = [
    (1, 1000),
    (1, 100),
    (1, 10),
    (1, 2),
    (9, 10),
    (99, 100),
    (999, 1000),
];
/// Awkward short lengths around the warm-up and the powers of two, and one long run.
const LENGTHS: [usize; 12] = [6, 7, 8, 9, 11, 16, 31, 32, 33, 64, 200, 8192];
const LENGTH: usize = 8192;
const RECORD: &str = "tests/data/p2-numerical-limits.csv";

struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = lcg32(self.0);
        // The high half: an LCG's low bits have short periods, which would pattern the corpora.
        self.0 >> 16
    }
    /// Uniform in `low..=high`.
    fn between(&mut self, low: i32, high: i32) -> i16 {
        (low + (self.next() % (high - low + 1) as u32) as i32) as i16
    }
}

fn corpus(name: &str, length: usize) -> Vec<i16> {
    let mut random = Lcg(0x1234_5678);
    let half = length / 2;
    (0..length)
        .map(|index| match name {
            "uniform" => random.between(-30_000, 30_000),
            "triangular" => random.between(-15_000, 15_000) + random.between(-15_000, 15_000),
            "constant" => 7,
            "two-values" => {
                if random.next().is_multiple_of(2) {
                    -3
                } else {
                    3
                }
            }
            "four-values" => [-100, 0, 1, 250][(random.next() % 4) as usize],
            "mostly-tied" => {
                if random.next().is_multiple_of(16) {
                    random.between(-20_000, 20_000)
                } else {
                    5
                }
            }
            "bimodal-even" => {
                let center = if random.next().is_multiple_of(2) {
                    -20_000
                } else {
                    20_000
                };
                center + random.between(-100, 100)
            }
            "bimodal-90-10" => {
                let center = if random.next().is_multiple_of(10) {
                    20_000
                } else {
                    -20_000
                };
                center + random.between(-100, 100)
            }
            "bimodal-alternating" => {
                let center = if index.is_multiple_of(2) {
                    -20_000
                } else {
                    20_000
                };
                center + random.between(-100, 100)
            }
            "regime-step" => {
                let center = if index < half { -20_000 } else { 20_000 };
                center + random.between(-100, 100)
            }
            "regime-step-late" => {
                let center = if index < length - length / 16 {
                    -20_000
                } else {
                    20_000
                };
                center + random.between(-100, 100)
            }
            "ramp-up" => ((index * 60_000 / length) as i32 - 30_000) as i16,
            "ramp-down" => (30_000 - (index * 60_000 / length) as i32) as i16,
            "alternating-extremes" => {
                if index.is_multiple_of(2) {
                    i16::MIN
                } else {
                    i16::MAX
                }
            }
            "impulse" => {
                if index == half {
                    i16::MAX
                } else {
                    0
                }
            }
            _ => unreachable!("unknown corpus {name}"),
        })
        .collect()
}

const CORPORA: [&str; 15] = [
    "uniform",
    "triangular",
    "constant",
    "two-values",
    "four-values",
    "mostly-tied",
    "bimodal-even",
    "bimodal-90-10",
    "bimodal-alternating",
    "regime-step",
    "regime-step-late",
    "ramp-up",
    "ramp-down",
    "alternating-extremes",
    "impulse",
];

/// Lower-rank exact order statistic, matching the warm-up's `floor(q * (n - 1))` selection.
fn exact(sorted: &[i16], numerator: u32, denominator: u32) -> i16 {
    let rank = u64::from(numerator) * (sorted.len() as u64 - 1) / u64::from(denominator);
    sorted[rank as usize]
}

struct Assessment {
    estimate_q16: i64,
    exact_q16: i64,
    /// How far the estimate's achieved rank lies from the requested rank, in parts per million.
    rank_error_ppm: u64,
    /// Absolute difference from the exact order statistic, in Q16 sample units.
    value_error_q16: u64,
    /// Distance to the nearest sample actually seen, in Q16 sample units.
    gap_q16: u64,
}

fn assess(sorted: &[i16], numerator: u32, denominator: u32, estimate_q16: i64) -> Assessment {
    let n = sorted.len() as u128;
    let scaled = |value: i16| i64::from(value) << 16;
    // Inputs are whole sample units, so rank is read at the nearest whole unit. Ranking the raw
    // fraction would call an estimate one Q16 step above a tied value 'past every copy of it'.
    let unit = (estimate_q16 + (1 << 15)).div_euclid(1 << 16) << 16;
    let below = sorted.partition_point(|value| scaled(*value) < unit);
    let through = sorted.partition_point(|value| scaled(*value) <= unit);
    // Compare fractions of `n * denominator` so that the requested rank stays exact.
    let target = u128::from(numerator) * n;
    let low = below as u128 * u128::from(denominator);
    let high = through as u128 * u128::from(denominator);
    let distance = if target < low {
        low - target
    } else {
        target.saturating_sub(high)
    };
    let rank_error_ppm = (distance * 1_000_000 / (n * u128::from(denominator))) as u64;
    let exact_q16 = scaled(exact(sorted, numerator, denominator));
    let nearest = |index: usize| {
        sorted
            .get(index)
            .map_or(u64::MAX, |value| scaled(*value).abs_diff(estimate_q16))
    };
    Assessment {
        estimate_q16,
        exact_q16,
        rank_error_ppm,
        value_error_q16: exact_q16.abs_diff(estimate_q16),
        gap_q16: nearest(below).min(below.checked_sub(1).map_or(u64::MAX, nearest)),
    }
}

fn estimator(numerator: u32, denominator: u32) -> P2Quantile<u32, i16> {
    P2Quantile::<u32, i16>::new(Quantile::new(numerator, denominator).unwrap()).unwrap()
}

fn render() -> String {
    let mut output = String::from(
        "corpus,samples,quantile,estimate_q16,exact_q16,rank_error_ppm,value_error_q16,nearest_sample_gap_q16\n",
    );
    for name in CORPORA {
        for length in LENGTHS {
            let samples = corpus(name, length);
            let mut sorted = samples.clone();
            sorted.sort_unstable();
            for (numerator, denominator) in QUANTILES {
                let mut fixed = estimator(numerator, denominator);
                for sample in &samples {
                    fixed.update(*sample).unwrap();
                }
                let estimate = fixed.snapshot().unwrap().estimate_q16;
                let row = assess(&sorted, numerator, denominator, estimate);
                output.push_str(&format!(
                    "{name},{length},{numerator}/{denominator},{},{},{},{},{}\n",
                    row.estimate_q16,
                    row.exact_q16,
                    row.rank_error_ppm,
                    row.value_error_q16,
                    row.gap_q16
                ));
            }
        }
    }
    output
}

#[test]
fn every_corpus_matches_its_pinned_limits() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(RECORD);
    let current = render();
    if std::env::var_os("KRABILOREAN_UPDATE_P2_LIMITS").is_some() {
        std::fs::write(&path, &current).unwrap();
        return;
    }
    let pinned = std::fs::read_to_string(&path).unwrap().replace('\r', "");
    for (pinned, current) in pinned.lines().zip(current.lines()) {
        assert_eq!(pinned, current);
    }
    assert_eq!(pinned.lines().count(), current.lines().count());
}

#[test]
fn the_rank_assessment_agrees_with_hand_computed_cases() {
    let sorted = [0_i16, 0, 10, 20, 30];
    let q16 = |value: i64| value << 16;
    // The median's target rank 2.5 of 5 lies inside the rank interval [2, 3] of sample 10.
    let inside = assess(&sorted, 1, 2, q16(10));
    assert_eq!(inside.rank_error_ppm, 0);
    assert_eq!(inside.value_error_q16, 0);
    assert_eq!(inside.gap_q16, 0);
    // Between 10 and 20 the rank interval is empty at 3, half a rank from 2.5: 0.5 / 5 = 10%.
    let between = assess(&sorted, 1, 2, q16(15));
    assert_eq!(between.rank_error_ppm, 100_000);
    assert_eq!(between.value_error_q16, q16(5) as u64);
    assert_eq!(between.gap_q16, q16(5) as u64);
    // Past every sample all five lie below, against the target 2.5.
    let above = assess(&sorted, 1, 2, q16(99));
    assert_eq!(above.rank_error_ppm, 500_000);
    assert_eq!(above.gap_q16, q16(69) as u64);
    // A negative fractional estimate reads at its nearest whole unit: -2.75 is -3, not -2.
    let negative = [-3_i16, -3, -2, -2, -1];
    let rounded = assess(&negative, 1, 5, -(11 << 14));
    assert_eq!(rounded.rank_error_ppm, 0);
    assert_eq!(rounded.gap_q16, 1 << 14);
    // A half-way estimate rounds up: -2.5 is -2, whose rank interval [2, 4] excludes the target 1.
    let halfway = assess(&negative, 1, 5, -(5 << 15));
    assert_eq!(halfway.rank_error_ppm, 200_000);
}

#[test]
fn the_estimate_between_two_even_modes_has_small_rank_error_and_large_value_error() {
    // The gap is 39,800 sample units wide and holds no samples at all. Rank alone can't see it,
    // which is why the record reports value error and the nearest-sample gap beside rank error.
    let samples = corpus("bimodal-even", LENGTH);
    let mut sorted = samples.clone();
    sorted.sort_unstable();
    let mut fixed = estimator(1, 2);
    for sample in &samples {
        fixed.update(*sample).unwrap();
    }
    let row = assess(&sorted, 1, 2, fixed.snapshot().unwrap().estimate_q16);
    let lower_mode_top = i64::from(*sorted.iter().filter(|v| **v < 0).max().unwrap()) << 16;
    let upper_mode_bottom = i64::from(*sorted.iter().filter(|v| **v > 0).min().unwrap()) << 16;
    assert!(
        row.estimate_q16 > lower_mode_top && row.estimate_q16 < upper_mode_bottom,
        "the pinned corpus puts this estimate between the modes: {}",
        row.estimate_q16
    );
    assert!(row.gap_q16 > 1000 << 16, "gap {}", row.gap_q16);
    assert!(
        row.value_error_q16 > 1000 << 16,
        "value {}",
        row.value_error_q16
    );
    assert!(row.rank_error_ppm < 10_000, "rank {}", row.rank_error_ppm);
}

#[test]
fn every_warm_up_length_selects_the_exact_lower_rank_order_statistic() {
    let input: [i16; 5] = [11, -7, 11, 300, -3200];
    for (numerator, denominator) in QUANTILES {
        let mut fixed = estimator(numerator, denominator);
        for length in 1..=5 {
            fixed.update(input[length - 1]).unwrap();
            let mut sorted = input[..length].to_vec();
            sorted.sort_unstable();
            let snapshot = fixed.snapshot().unwrap();
            assert_eq!(
                snapshot.estimate_q16,
                i64::from(exact(&sorted, numerator, denominator)) << 16,
                "{numerator}/{denominator} after {length}"
            );
            assert_eq!(snapshot.samples.get(), length as u32);
            assert_eq!(snapshot.markers.is_some(), length == 5);
            assert_eq!(snapshot.quality, Quality::Complete);
        }
    }
}

#[test]
fn awkward_lengths_past_warm_up_stay_ordered_and_turn_approximate() {
    for name in CORPORA {
        for length in [6, 7, 8, 9, 11, 16, 31, 32, 33, 64, 200] {
            let samples = corpus(name, length);
            for (numerator, denominator) in QUANTILES {
                let mut fixed = estimator(numerator, denominator);
                for sample in &samples {
                    fixed.update(*sample).unwrap();
                }
                let snapshot = fixed.snapshot().unwrap();
                let markers = snapshot.markers.expect("warmed up");
                assert_eq!(snapshot.quality, Quality::Approximate);
                assert_eq!(snapshot.samples.get(), length as u32);
                assert!(
                    markers.heights_q16.is_sorted(),
                    "{name} {length} {numerator}/{denominator}"
                );
                assert!(
                    markers.positions.is_sorted_by(|a, b| a < b),
                    "{name} {length} {numerator}/{denominator}"
                );
                assert_eq!(markers.positions[0].get(), 1);
                assert_eq!(markers.positions[4].get(), length as u32);
                let minimum = i64::from(*samples.iter().min().unwrap()) << 16;
                let maximum = i64::from(*samples.iter().max().unwrap()) << 16;
                assert_eq!(markers.heights_q16[0], minimum);
                assert_eq!(markers.heights_q16[4], maximum);
                assert!((minimum..=maximum).contains(&snapshot.estimate_q16));
            }
        }
    }
}

#[test]
fn constant_input_never_moves_any_marker_off_the_constant() {
    for (numerator, denominator) in QUANTILES {
        let mut fixed = estimator(numerator, denominator);
        for count in 1..=4096 {
            fixed.update(7).unwrap();
            let snapshot = fixed.snapshot().unwrap();
            assert_eq!(snapshot.estimate_q16, 7 << 16);
            if count >= 5 {
                assert_eq!(snapshot.markers.unwrap().heights_q16, [7 << 16; 5]);
            } else {
                assert!(snapshot.markers.is_none());
            }
        }
    }
}

#[test]
fn the_fixed_point_recurrence_tracks_a_floating_one_on_every_corpus() {
    // Both recurrences decide each adjustment from the same exact desired position, so what's left
    // is fixed-point rounding against float rounding. The limit is for these corpora.
    let mut worst = (0.0, "", 0, 0);
    for name in CORPORA {
        let samples = corpus(name, LENGTH);
        for (numerator, denominator) in QUANTILES {
            let mut fixed = estimator(numerator, denominator);
            let mut float = FloatP2::new(numerator, denominator);
            for sample in &samples {
                fixed.update(*sample).unwrap();
                float.update(f64::from(*sample));
            }
            let value = fixed.snapshot().unwrap().estimate_q16 as f64 / 65536.0;
            let difference = (value - float.estimate()).abs();
            if difference > worst.0 {
                worst = (difference, name, numerator, denominator);
            }
        }
    }
    assert!(worst.0 < 0.01, "{worst:?}");
}
