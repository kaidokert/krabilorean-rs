use core::num::{NonZeroU32, NonZeroU64};

use crate::Error;
use crate::arithmetic::{SignedRatio, UnsignedRatio, widen_count};
use crate::quality::Quality;
use crate::rolling::MAX_PROVEN_ROLLING_SAMPLES;
use crate::rolling::distribution::Distribution;
use crate::sample::WindowWord;
use crate::sealed::{SumOps, WindowLane};
use crate::view::SampleView;

/// Signed centered product-sum type at word `S` (`i64` for 8/16-bit words, `i128` for 32-bit words).
pub type RollingProductSum<S> = <<S as WindowWord>::Centered as WindowLane>::Wide;

/// Exact extrema of a non-empty rolling horizon of `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingExtrema<S> {
    /// Smallest retained sample.
    pub minimum: S,
    /// Largest retained sample.
    pub maximum: S,
}

/// Exact adjacent-difference summary for one rolling horizon.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingDifferences {
    /// Number of adjacent pairs.
    pub differences: u32,
    /// Sum of exact absolute adjacent differences.
    pub absolute_sum: u64,
    /// Exact mean absolute difference when at least one pair exists.
    pub mean_absolute: Option<UnsignedRatio>,
}

/// Exact threshold crossings within one rectangular rolling horizon of `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingCrossings<S> {
    /// Threshold where equality belongs to the high side.
    pub threshold: S,
    /// Total adjacent side changes.
    pub crossings: u32,
    /// Low-to-high changes.
    pub rising: u32,
    /// High-to-low changes.
    pub falling: u32,
}

/// Exact strict-high run lengths within one rectangular rolling horizon of `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingRuns<S> {
    /// Threshold where only strictly greater samples belong to a run.
    pub threshold: S,
    /// Strict-high samples at the start of the horizon.
    pub prefix: u32,
    /// Strict-high samples at the end of the horizon.
    pub suffix: u32,
    /// Longest strict-high run anywhere in the horizon.
    pub longest: u32,
}

/// Exact ordinary-least-squares line against zero-based sample positions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LinearTrend {
    /// Change in raw sample units per index step.
    pub slope: SignedRatio,
    /// Fitted value at index zero.
    pub intercept: SignedRatio,
}

/// Explicit normalized-autocorrelation state for one selected lag.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LagAutocorrelation {
    /// At least one pair exists and lag-zero energy is nonzero.
    Defined {
        /// Signed Q30 (`±1 -> ±2^30`) autocorrelation, truncated toward zero, normalized by full lag-zero energy.
        value_q30: i32,
        /// Quantization quality.
        quality: Quality,
    },
    /// Selected lag has no pair in the current partial horizon.
    InsufficientPairs,
    /// Every sample in the horizon is equal, so lag-zero energy is zero.
    ZeroVariance,
}

/// Exact centered covariance and normalized autocorrelation at one selected lag of a horizon.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SelectedLag<S: WindowWord> {
    /// Configured nonnegative lag.
    pub lag: u8,
    /// Number of retained pairs separated by this lag.
    pub pairs: u32,
    /// Sum of products of unscaled centered values `N * x[i] - sum`.
    pub centered_product_sum: RollingProductSum<S>,
    /// Exact mean centered pair product `sum((x[i] - mean)(x[i + lag] - mean)) / pairs` in squared raw units.
    pub covariance: Option<SignedRatio<RollingProductSum<S>>>,
    /// Normalized autocorrelation or its explicit undefined state.
    pub autocorrelation: LagAutocorrelation,
}

impl<S: WindowWord> SelectedLag<S> {
    pub(crate) const fn empty(lag: u8) -> Self {
        Self {
            lag,
            pairs: 0,
            centered_product_sum: <S::Centered as WindowLane>::ZERO_WIDE,
            covariance: None,
            autocorrelation: LagAutocorrelation::InsufficientPairs,
        }
    }
}

/// Exact scalar features for one non-empty rolling horizon of `S` samples (for fixed-point `S`,
/// moments, differences, and trend are in raw `2^-Frac` / `2^(-2*Frac)` units; see [`crate::fixed_point`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingScalars<S: WindowWord> {
    /// Non-empty horizon sample count (up to the configured horizon length).
    pub samples: NonZeroU32,
    /// Exact minimum and maximum.
    pub extrema: RollingExtrema<S>,
    /// Exact sample sum.
    pub sum: S::Sum,
    /// Exact sum of squared samples.
    pub sum_of_squares: S::SquareSum,
    /// Exact arithmetic mean.
    pub mean: S::Mean,
    /// Exact population variance `(N * sum(x^2) - sum(x)^2) / N^2`.
    pub population_variance: UnsignedRatio<S::SquareSum>,
    /// Adjacent-difference summary.
    pub differences: RollingDifferences,
    /// Threshold-crossing summary.
    pub crossings: RollingCrossings<S>,
    /// Strict-high run summary.
    pub runs: RollingRuns<S>,
    /// Exact least-squares trend when at least two samples are retained.
    pub trend: Option<LinearTrend>,
    /// Arithmetic quality.
    pub quality: Quality,
}

const _: () = assert!(
    core::mem::size_of::<Option<RollingScalars<i16>>>()
        == core::mem::size_of::<RollingScalars<i16>>()
        && core::mem::size_of::<Option<RollingScalars<i32>>>()
            == core::mem::size_of::<RollingScalars<i32>>()
);

/// Owned evaluated state for one rolling horizon.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct HorizonState<T: Copy, const LAGS: usize, S: WindowWord> {
    pub(crate) scalars: Option<RollingScalars<S>>,
    pub(crate) distribution: T,
    pub(crate) lags: [SelectedLag<S>; LAGS],
}

/// Borrowed evaluated result for one eager cache or deferred workspace.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HorizonResult<'a, D: Distribution<S> + 'a, const LAGS: usize, S: WindowWord> {
    /// Exact scalar features, or `None` when the horizon is empty.
    pub scalars: Option<RollingScalars<S>>,
    /// Type-selected distribution snapshot, or `()` when disabled.
    pub distribution: D::Snapshot<'a>,
    /// Selected lag artifacts in configured order.
    pub lags: &'a [SelectedLag<S>; LAGS],
}

/// Sample-read work counts for one rolling horizon (exact on success; upper bound on error).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EvaluationWork {
    /// Current horizon sample count.
    pub samples: usize,
    /// Reads used by scalar, run, crossing, difference, and trend evaluation.
    pub scalar_reads: u32,
    /// Reads used by the selected distribution.
    pub distribution_reads: u32,
    /// Centered pair products across selected lags.
    pub lag_pair_products: u32,
    /// Two sample reads per selected lag pair.
    pub lag_pair_reads: u32,
    /// Total calls to [`SampleView::sample`] on success (upper bound on error).
    pub total_sample_reads: u32,
}

pub(crate) const fn empty_state<S: WindowWord, D: Distribution<S>, const LAGS: usize>(
    selected_lags: &[u8; LAGS],
) -> HorizonState<D::State, LAGS, S> {
    let mut lags = [SelectedLag::empty(0); LAGS];
    let mut index = 0_usize;
    while index < LAGS {
        lags[index] = SelectedLag::empty(selected_lags[index]);
        index += 1;
    }
    HorizonState {
        scalars: None,
        distribution: D::EMPTY_STATE,
        lags,
    }
}

// Exact work on success for validated `samples <= MAX_PROVEN_ROLLING_SAMPLES` and strictly
// increasing `selected_lags` (`LAGS <= 256`): `total_sample_reads <= 66_304 << u32::MAX`.
pub(crate) const fn work_bounded<S: WindowWord, D: Distribution<S>, const LAGS: usize>(
    samples: usize,
    selected_lags: &[u8; LAGS],
) -> EvaluationWork {
    let count = samples as u32;
    let scalar_reads = count;
    let distribution_reads = if D::HAS_DISTRIBUTION { count } else { 0 };
    let mut lag_pair_products = 0_u32;
    let mut index = 0_usize;
    while index < LAGS {
        lag_pair_products += count.saturating_sub(selected_lags[index] as u32);
        index += 1;
    }
    let lag_pair_reads = lag_pair_products * 2;
    let total_sample_reads = scalar_reads + distribution_reads + lag_pair_reads;
    EvaluationWork {
        samples,
        scalar_reads,
        distribution_reads,
        lag_pair_products,
        lag_pair_reads,
        total_sample_reads,
    }
}

pub(crate) const fn work<S: WindowWord, D: Distribution<S>, const LAGS: usize>(
    samples: usize,
    selected_lags: &[u8; LAGS],
) -> Result<EvaluationWork, Error> {
    if samples > MAX_PROVEN_ROLLING_SAMPLES {
        return Err(Error::CapacityExceeded);
    }
    Ok(work_bounded::<S, D, LAGS>(samples, selected_lags))
}

// Exact least-squares line for `2 <= count <= MAX_PROVEN_ROLLING_SAMPLES`:
// `denom <= 357_908_480 < 2^29`, `|n * weighted_sum| < 2^55`, `|sum * sum_squared_indices| < 6.12e18 < i64::MAX`.
const fn calculate_trend(count: u32, sum: i64, weighted_sum: i64) -> Option<LinearTrend> {
    if count < 2 {
        return None;
    }
    let sum_indices = (count * (count - 1)) >> 1;
    // Callers bound `count <= MAX_PROVEN_ROLLING_SAMPLES` (256), so every `u32` product fits;
    // `sum_indices * (2 * count - 1)` is divisible by 3 and `3 * 0xAAAA_AAAB ≡ 1 (mod 2^32)`.
    let sum_squared_indices = (sum_indices * (2 * count - 1)).wrapping_mul(0xAAAA_AAAB);
    let denom_raw = count * sum_squared_indices - sum_indices * sum_indices;
    // `count >= 2`, so `count^2 * (count^2 - 1) / 12 >= 1`.
    let denominator = NonZeroU32::MIN.saturating_add(denom_raw - 1);
    let sum_indices_i64 = sum_indices as i64;
    let sum_squared_indices_i64 = sum_squared_indices as i64;
    let slope_numerator = (count as i64) * weighted_sum - sum_indices_i64 * sum;
    let intercept_numerator = sum * sum_squared_indices_i64 - sum_indices_i64 * weighted_sum;
    Some(LinearTrend {
        slope: SignedRatio {
            numerator: slope_numerator,
            denominator,
        },
        intercept: SignedRatio {
            numerator: intercept_numerator,
            denominator,
        },
    })
}

c0nst::c0nst! {
    #[inline(always)]
    #[allow(clippy::question_mark)]
    pub(crate) c0nst fn evaluate<
        S: [c0nst] WindowWord,
        D: [c0nst] Distribution<S>,
        V: [c0nst] SampleView<S> + ?Sized,
        const LAGS: usize,
    >(
        threshold: S,
        distribution: &D,
        selected_lags: &[u8; LAGS],
        samples: &V,
    ) -> Result<HorizonState<D::State, LAGS, S>, Error>
    where
        S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
        S::Sum: [c0nst] SumOps<S::SquareSum, S::Mean>,
    {
        let mut state = empty_state::<S, D, LAGS>(selected_lags);
        if let Err(error) = evaluate_into(threshold, distribution, selected_lags, samples, &mut state)
        {
            return Err(error);
        }
        Ok(state)
    }

    #[inline(always)]
    #[allow(clippy::question_mark)]
    pub(crate) c0nst fn evaluate_into<
        S: [c0nst] WindowWord,
        D: [c0nst] Distribution<S>,
        V: [c0nst] SampleView<S> + ?Sized,
        const LAGS: usize,
    >(
        threshold: S,
        distribution: &D,
        selected_lags: &[u8; LAGS],
        samples: &V,
        state: &mut HorizonState<D::State, LAGS, S>,
    ) -> Result<(), Error>
    where
        S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
        S::Sum: [c0nst] SumOps<S::SquareSum, S::Mean>,
    {
        let len = samples.len();
        if len > MAX_PROVEN_ROLLING_SAMPLES {
            return Err(Error::CapacityExceeded);
        }
        if let Err(error) =
            distribution.evaluate(samples, &mut state.distribution, crate::sealed::Internal::new())
        {
            return Err(error);
        }
        evaluate_scalars_and_lags::<S, V>(
            threshold,
            selected_lags,
            samples,
            len,
            &mut state.scalars,
            &mut state.lags,
        )
    }

    // Out of line and independent of `D` and `LAGS` so one kernel serves all distribution and lag counts.
    #[inline(never)]
    #[allow(clippy::question_mark)]
    c0nst fn evaluate_scalars_and_lags<
        S: [c0nst] WindowWord,
        V: [c0nst] SampleView<S> + ?Sized,
    >(
        threshold: S,
        selected_lags: &[u8],
        samples: &V,
        len: usize,
        scalars_out: &mut Option<RollingScalars<S>>,
        lags_out: &mut [SelectedLag<S>],
    ) -> Result<(), Error>
    where
        S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
        S::Sum: [c0nst] SumOps<S::SquareSum, S::Mean>,
    {
        let count = len as u32;
        let Some(nonzero_count) = NonZeroU32::new(count) else {
            *scalars_out = None;
            let mut lag_rest = selected_lags;
            let mut out_rest = lags_out;
            while let ([lag, next_lags @ ..], [slot, next_out @ ..]) = (lag_rest, out_rest) {
                *slot = SelectedLag::empty(*lag);
                lag_rest = next_lags;
                out_rest = next_out;
            }
            return Ok(());
        };

        let internal = crate::sealed::Internal::new();
        let Some(first) = samples.sample(0) else {
            return Err(Error::ViewContractViolation);
        };
        let first_i64 = first.to_i64();
        let mut minimum = first;
        let mut maximum = first;
        let mut sum = first_i64;
        let mut sum_of_squares = <S::Centered as WindowLane>::sample_square(first_i64);
        let mut weighted_sum = 0_i64;
        let mut previous = first;
        let mut absolute_sum = 0_u64;
        let mut crossings = 0_u32;
        let mut rising = 0_u32;
        let mut falling = 0_u32;
        let mut prefix = 0_u32;
        let mut prefix_open = true;
        let mut current_run = 0_u32;
        let mut longest = 0_u32;

        if first.above(threshold) {
            current_run = 1;
            longest = 1;
            prefix = 1;
        } else {
            prefix_open = false;
        }

        // `len <= MAX_PROVEN_ROLLING_SAMPLES (256)`: sums, squares, weighted sums, and differences fit without overflow.
        let mut index = 1_usize;
        while index < len {
            let Some(sample) = samples.sample(index) else {
                return Err(Error::ViewContractViolation);
            };
            if minimum.above(sample) {
                minimum = sample;
            }
            if sample.above(maximum) {
                maximum = sample;
            }
            let sample_i64 = sample.to_i64();
            sum += sample_i64;
            sum_of_squares = <S::Centered as WindowLane>::wrapping_add_unsigned(
                sum_of_squares,
                <S::Centered as WindowLane>::sample_square(sample_i64),
            );
            weighted_sum += (index as i64) * sample_i64;
            absolute_sum += crate::sealed::SampleWord::absolute_difference(sample, previous);
            let previous_high = previous.at_or_above(threshold);
            let current_high = sample.at_or_above(threshold);
            if previous_high != current_high {
                crossings += 1;
                if current_high {
                    rising += 1;
                } else {
                    falling += 1;
                }
            }
            previous = sample;

            if sample.above(threshold) {
                current_run += 1;
                if current_run > longest {
                    longest = current_run;
                }
                if prefix_open {
                    prefix += 1;
                }
            } else {
                prefix_open = false;
                current_run = 0;
            }
            index += 1;
        }

        let count_i64 = count as i64;
        let count_u64 = widen_count(nonzero_count);
        let word_sum =
            <S::Sum as SumOps<S::SquareSum, S::Mean>>::from_proven_window_sum(sum, internal);
        let mean = word_sum.mean(nonzero_count);
        let variance_numerator = <S::Centered as WindowLane>::proven_variance_numerator(
            count,
            sum_of_squares,
            sum,
            internal,
        );
        let variance_denominator = count_u64.saturating_mul(count_u64);
        let differences = count - 1;
        let mean_absolute = match NonZeroU64::new(differences as u64) {
            Some(denominator) => Some(UnsignedRatio {
                numerator: absolute_sum,
                denominator,
            }),
            None => None,
        };
        let trend = calculate_trend(count, sum, weighted_sum);

        *scalars_out = Some(RollingScalars {
            samples: nonzero_count,
            extrema: RollingExtrema { minimum, maximum },
            sum: word_sum,
            sum_of_squares,
            mean,
            population_variance: UnsignedRatio {
                numerator: variance_numerator,
                denominator: variance_denominator,
            },
            differences: RollingDifferences {
                differences,
                absolute_sum,
                mean_absolute,
            },
            crossings: RollingCrossings {
                threshold,
                crossings,
                rising,
                falling,
            },
            runs: RollingRuns {
                threshold,
                prefix,
                suffix: current_run,
                longest,
            },
            trend,
            quality: Quality::Complete,
        });

        if selected_lags.is_empty() {
            return Ok(());
        }
        // `sum((N * x[i] - sum)^2) = N * (N * sum(x^2) - sum^2) = N * variance_numerator`;
        // for `N <= 256`, this stays `<= 2^54 < u64::MAX` (8/16-bit) and `<= 2^86 < u128::MAX` (32-bit).
        let energy_is_zero = <S::Centered as WindowLane>::is_zero_unsigned(variance_numerator);
        let energy =
            <S::Centered as WindowLane>::scale_unsigned(variance_numerator, count, internal);
        let mut lag_rest = selected_lags;
        let mut out_rest = lags_out;
        while let ([lag, next_lags @ ..], [slot, next_out @ ..]) = (lag_rest, out_rest) {
            let lag = *lag;
            let lag_usize = lag as usize;
            if lag_usize >= len {
                *slot = SelectedLag::empty(lag);
                lag_rest = next_lags;
                out_rest = next_out;
                continue;
            }
            let pairs = len - lag_usize;
            let mut centered_product_sum = <S::Centered as WindowLane>::ZERO_WIDE;
            let mut pair_index = 0_usize;
            while pair_index < pairs {
                let Some(left) = samples.sample(pair_index) else {
                    return Err(Error::ViewContractViolation);
                };
                let Some(right) = samples.sample(pair_index + lag_usize) else {
                    return Err(Error::ViewContractViolation);
                };
                let left_centered = <S::Centered as WindowLane>::from_centered_i64(
                    count_i64 * left.to_i64() - sum,
                    internal,
                );
                let right_centered = <S::Centered as WindowLane>::from_centered_i64(
                    count_i64 * right.to_i64() - sum,
                    internal,
                );
                centered_product_sum = <S::Centered as WindowLane>::wrapping_add_wide(
                    centered_product_sum,
                    left_centered.product(right_centered),
                );
                pair_index += 1;
            }
            // `count <= 256` and `1 <= pairs <= 256`, so `count^2 * pairs <= 2^24` fits `NonZeroU32`.
            let cov_denom_raw = (count * count) * (pairs as u32);
            let covariance_denominator = NonZeroU32::MIN.saturating_add(cov_denom_raw - 1);
            let autocorrelation = if energy_is_zero {
                LagAutocorrelation::ZeroVariance
            } else {
                let value_q30 =
                    match <S::Centered as WindowLane>::ratio_to_q30(centered_product_sum, energy) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                LagAutocorrelation::Defined {
                    value_q30,
                    quality: Quality::Approximate,
                }
            };
            *slot = SelectedLag {
                lag,
                pairs: pairs as u32,
                centered_product_sum,
                covariance: Some(SignedRatio {
                    numerator: centered_product_sum,
                    denominator: covariance_denominator,
                }),
                autocorrelation,
            };
            lag_rest = next_lags;
            out_rest = next_out;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use super::{LagAutocorrelation, evaluate, work};
    use crate::rolling::MAX_PROVEN_ROLLING_SAMPLES;
    use crate::rolling::distribution::{NoDistribution, RollingPowerOfTwoHistogram};
    use crate::view::SampleView;
    use crate::{Error, Quality};

    struct CountingView<'a> {
        samples: &'a [i16],
        reads: Cell<usize>,
    }

    impl SampleView<i16> for CountingView<'_> {
        fn len(&self) -> usize {
            self.samples.len()
        }

        fn sample(&self, index: usize) -> Option<i16> {
            self.reads.set(self.reads.get().saturating_add(1));
            self.samples.get(index).copied()
        }
    }

    /// Fails at the `fail_at`-th call to `sample`.
    struct FailAtReadView<'a> {
        samples: &'a [i16],
        reads: Cell<usize>,
        fail_at: usize,
    }

    impl SampleView<i16> for FailAtReadView<'_> {
        fn len(&self) -> usize {
            self.samples.len()
        }

        fn sample(&self, index: usize) -> Option<i16> {
            let call = self.reads.get();
            self.reads.set(call + 1);
            if call == self.fail_at {
                None
            } else {
                self.samples.get(index).copied()
            }
        }
    }

    /// Mutates sample values on the lag-pair pass to violate view stability (`|num| > energy`).
    struct UnstableView {
        reads: Cell<usize>,
    }

    impl SampleView<i16> for UnstableView {
        fn len(&self) -> usize {
            2
        }

        fn sample(&self, index: usize) -> Option<i16> {
            let call = self.reads.get();
            self.reads.set(call + 1);
            if call < 2 {
                // Scalar pass sees `[0, 1]` -> `sum = 1, variance_numerator = 1, energy = 2`.
                Some(index as i16)
            } else {
                // Lag-pair pass sees `[100, 100]` -> `|centered_product_sum| >> energy`.
                Some(100)
            }
        }
    }

    #[test]
    fn declared_reads_equal_executed_reads_and_overflow_bounds_hold() {
        let lags = [0, 1, 3];
        let samples = [-32, 5, 5, 64];

        let scalar_view = CountingView {
            samples: &samples,
            reads: Cell::new(0),
        };
        let state = evaluate(0, &NoDistribution, &lags, &scalar_view).expect("valid bounded view");
        let scalar_work = work::<i16, NoDistribution, 3>(samples.len(), &lags).expect("work");
        assert_eq!(
            scalar_view.reads.get(),
            scalar_work.total_sample_reads as usize
        );
        assert_eq!(scalar_work.scalar_reads, samples.len() as u32);
        assert_eq!(scalar_work.total_sample_reads, 20);
        assert_eq!(
            state.lags[0].autocorrelation,
            LagAutocorrelation::Defined {
                value_q30: 1_073_741_824,
                quality: Quality::Approximate,
            }
        );

        let distribution_view = CountingView {
            samples: &samples,
            reads: Cell::new(0),
        };
        let distribution = RollingPowerOfTwoHistogram::<32, u32, i16>::new();
        evaluate(0, &distribution, &lags, &distribution_view).expect("valid bounded view");
        let distribution_work =
            work::<i16, RollingPowerOfTwoHistogram<32, u32, i16>, 3>(samples.len(), &lags)
                .expect("work");
        assert_eq!(
            distribution_view.reads.get(),
            distribution_work.total_sample_reads as usize
        );
        assert_eq!(distribution_work.distribution_reads, samples.len() as u32);
        assert_eq!(distribution_work.total_sample_reads, 24);

        // Zero-lag work executes the `selected_lags.is_empty()` path with zero lag reads.
        let no_lag_view = CountingView {
            samples: &samples,
            reads: Cell::new(0),
        };
        let no_lag_state = evaluate(0, &NoDistribution, &[], &no_lag_view).expect("valid");
        let no_lag_work = work::<i16, NoDistribution, 0>(samples.len(), &[]).expect("work");
        assert_eq!(no_lag_work.lag_pair_reads, 0);
        assert_eq!(no_lag_work.total_sample_reads, 4);
        assert_eq!(
            no_lag_view.reads.get(),
            no_lag_work.total_sample_reads as usize
        );
        assert_eq!(no_lag_state.scalars.unwrap().samples.get(), 4);

        // Horizons above MAX_PROVEN_ROLLING_SAMPLES are rejected with CapacityExceeded.
        assert_eq!(
            work::<i16, NoDistribution, 1>(MAX_PROVEN_ROLLING_SAMPLES + 1, &[0]),
            Err(Error::CapacityExceeded)
        );
    }

    #[test]
    fn capacity_contract_violations_and_unstable_views_return_errors() {
        let too_long = [0_i16; MAX_PROVEN_ROLLING_SAMPLES + 1];
        assert_eq!(
            evaluate(0, &NoDistribution, &[0], &too_long[..]),
            Err(Error::CapacityExceeded)
        );

        let samples = [1_i16, -2, 3];
        // Fail on: first sample (0), scalar loop (1), lag left (3), lag right (4).
        for fail_at in [0, 1, 3, 4] {
            let view = FailAtReadView {
                samples: &samples,
                reads: Cell::new(0),
                fail_at,
            };
            assert_eq!(
                evaluate(0, &NoDistribution, &[1], &view),
                Err(Error::ViewContractViolation),
                "fail_at={fail_at}"
            );
        }

        // Unstable view causing `|centered_product_sum| > energy` surfaces InvalidConfiguration.
        let unstable = UnstableView {
            reads: Cell::new(0),
        };
        assert_eq!(
            evaluate(0, &NoDistribution, &[0], &unstable),
            Err(Error::InvalidConfiguration)
        );
    }

    #[test]
    fn empty_single_constant_and_extreme_256_sample_horizons_hold() {
        let empty = evaluate(0_i16, &NoDistribution, &[0, 1], &[0_i16; 0][..]).unwrap();
        assert_eq!(empty.scalars, None);
        assert_eq!(empty.lags[0].pairs, 0);

        let single = evaluate(0_i16, &NoDistribution, &[0, 1], &[5_i16]).unwrap();
        let sc = single.scalars.expect("non-empty");
        assert_eq!(sc.samples.get(), 1);
        assert_eq!(sc.trend, None);
        assert_eq!(sc.differences.mean_absolute, None);
        assert_eq!(sc.runs.prefix, 1);
        assert_eq!(sc.runs.suffix, 1);
        assert_eq!(sc.runs.longest, 1);
        assert_eq!(
            single.lags[0].autocorrelation,
            LagAutocorrelation::ZeroVariance
        );
        assert_eq!(
            single.lags[1].autocorrelation,
            LagAutocorrelation::InsufficientPairs
        );

        // Worst-case trend & variance intermediates at 256 samples verified against exact i128 oracle.
        fn check_trend_and_var<S: crate::sample::WindowWord>(
            values: &[i128],
            sc: super::RollingScalars<S>,
        ) where
            S::SquareSum: Into<u128>,
        {
            let n = values.len() as i128;
            let sum: i128 = values.iter().sum();
            let sum_sq: u128 = values.iter().map(|&x| (x * x) as u128).sum();
            let weighted: i128 = values
                .iter()
                .enumerate()
                .map(|(i, &x)| (i as i128) * x)
                .sum();
            let expected_var = (n as u128) * sum_sq - sum.unsigned_abs() * sum.unsigned_abs();
            assert_eq!(sc.population_variance.numerator.into(), expected_var);
            assert_eq!(sc.population_variance.denominator.get(), (n * n) as u64);
            let sum_i = n * (n - 1) / 2;
            let sum_i2 = n * (n - 1) * (2 * n - 1) / 6;
            let denom = n * sum_i2 - sum_i * sum_i;
            let trend = sc.trend.expect("trend defined at N=256");
            assert_eq!(i128::from(trend.slope.denominator.get()), denom);
            assert_eq!(
                i128::from(trend.slope.numerator),
                n * weighted - sum_i * sum
            );
            assert_eq!(
                i128::from(trend.intercept.numerator),
                sum * sum_i2 - sum_i * weighted
            );
        }

        let all_u32_max = [u32::MAX; MAX_PROVEN_ROLLING_SAMPLES];
        let st_u32_max = evaluate(1_u32, &NoDistribution, &[0, 1], &all_u32_max[..]).unwrap();
        let v_u32_max: [i128; MAX_PROVEN_ROLLING_SAMPLES] =
            [i128::from(u32::MAX); MAX_PROVEN_ROLLING_SAMPLES];
        check_trend_and_var(&v_u32_max, st_u32_max.scalars.unwrap());

        let mut step_u32 = [0_u32; MAX_PROVEN_ROLLING_SAMPLES];
        let mut v_step_u32 = [0_i128; MAX_PROVEN_ROLLING_SAMPLES];
        for i in 0..MAX_PROVEN_ROLLING_SAMPLES {
            step_u32[i] = if i <= 170 { u32::MAX } else { 0 };
            v_step_u32[i] = i128::from(step_u32[i]);
        }
        let st_step_u32 = evaluate(1_u32, &NoDistribution, &[0, 1], &step_u32[..]).unwrap();
        let sc_step_u32 = st_step_u32.scalars.unwrap();
        assert_eq!(sc_step_u32.runs.prefix, 171);
        assert_eq!(sc_step_u32.runs.suffix, 0);
        assert_eq!(sc_step_u32.runs.longest, 171);
        check_trend_and_var(&v_step_u32, sc_step_u32);

        let all_i32_min = [i32::MIN; MAX_PROVEN_ROLLING_SAMPLES];
        let st_i32_min = evaluate(0_i32, &NoDistribution, &[0, 1], &all_i32_min[..]).unwrap();
        let v_i32_min = [i128::from(i32::MIN); MAX_PROVEN_ROLLING_SAMPLES];
        check_trend_and_var(&v_i32_min, st_i32_min.scalars.unwrap());

        let mut step_i32 = [0_i32; MAX_PROVEN_ROLLING_SAMPLES];
        let mut v_step_i32 = [0_i128; MAX_PROVEN_ROLLING_SAMPLES];
        for i in 0..MAX_PROVEN_ROLLING_SAMPLES {
            step_i32[i] = if i <= 170 { i32::MAX } else { i32::MIN };
            v_step_i32[i] = i128::from(step_i32[i]);
        }
        let st_step_i32 = evaluate(0_i32, &NoDistribution, &[0, 1], &step_i32[..]).unwrap();
        check_trend_and_var(&v_step_i32, st_step_i32.scalars.unwrap());

        let mut alt_i32 = [0_i32; MAX_PROVEN_ROLLING_SAMPLES];
        let mut v_alt_i32 = [0_i128; MAX_PROVEN_ROLLING_SAMPLES];
        for i in 0..MAX_PROVEN_ROLLING_SAMPLES {
            alt_i32[i] = if i % 2 == 0 { i32::MIN } else { i32::MAX };
            v_alt_i32[i] = i128::from(alt_i32[i]);
        }
        let st_alt_i32 = evaluate(0_i32, &NoDistribution, &[0, 1], &alt_i32[..]).unwrap();
        let sc_alt_i32 = st_alt_i32.scalars.unwrap();
        assert_eq!(sc_alt_i32.crossings.crossings, 255);
        check_trend_and_var(&v_alt_i32, sc_alt_i32);
        assert_eq!(
            st_alt_i32.lags[0].autocorrelation,
            LagAutocorrelation::Defined {
                value_q30: 1 << 30,
                quality: Quality::Approximate,
            }
        );
        assert_eq!(
            st_alt_i32.lags[1].autocorrelation,
            LagAutocorrelation::Defined {
                value_q30: -(255 << 22),
                quality: Quality::Approximate,
            }
        );

        let mut alt_u16 = [0_u16; MAX_PROVEN_ROLLING_SAMPLES];
        let mut v_alt_u16 = [0_i128; MAX_PROVEN_ROLLING_SAMPLES];
        for i in 0..MAX_PROVEN_ROLLING_SAMPLES {
            alt_u16[i] = if i % 2 == 0 { 0 } else { u16::MAX };
            v_alt_u16[i] = i128::from(alt_u16[i]);
        }
        let st_alt_u16 = evaluate(1_u16, &NoDistribution, &[0, 1], &alt_u16[..]).unwrap();
        check_trend_and_var(&v_alt_u16, st_alt_u16.scalars.unwrap());
        assert_eq!(
            st_alt_u16.lags[0].autocorrelation,
            LagAutocorrelation::Defined {
                value_q30: 1 << 30,
                quality: Quality::Approximate,
            }
        );
        assert_eq!(
            st_alt_u16.lags[1].autocorrelation,
            LagAutocorrelation::Defined {
                value_q30: -(255 << 22),
                quality: Quality::Approximate,
            }
        );
    }
}
