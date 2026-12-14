//! Fixed-point autocorrelation peak features over bounded windows up to [`MAX_PROVEN_PERIODICITY_SAMPLES`].
//!
//! Exact `i64` evaluation admits 8- and 16-bit words; personality evaluators admit any
//! [`PersonalityWord`] within their own magnitude and length envelopes.

use core::marker::PhantomData;
use core::mem::size_of;
use core::num::{NonZeroU8, NonZeroU32};

use super::{Cached, Fresh};
use crate::arithmetic::ratio_to_q30;
use crate::personality::{
    BinaryErrorBound32, BinaryShiftRounding, BlockCenteredArtifact32, BlockCenteredWindow32,
    BoundedCenteredArtifact64, BoundedCenteredWindow64, LimbCenteredArtifact32,
    LimbCenteredWindow32, NearestTiesAway, PersonalityWord, block_centered_artifact,
    block_centered_window,
};
use crate::sealed::Internal;
use crate::view::SampleView;
use crate::{Error, Quality};

/// Maximum window length (`256`) admitted by periodicity evaluators and the `i64` centered-product proof.
pub const MAX_PROVEN_PERIODICITY_SAMPLES: usize = 256;

const _: () = assert!(MAX_PROVEN_PERIODICITY_SAMPLES == crate::windowed::MAX_PROVEN_BASIC_SAMPLES);
const _: () = assert!(MAX_PROVEN_PERIODICITY_SAMPLES <= 1 << u8::BITS);

/// Returns whether exact `i64` periodicity is proven for `bits`-bit words (`2 * bits + 25 <= 64`).
pub const fn periodicity_word_admits(bits: u32) -> bool {
    crate::sample::window_wide_bits(bits) <= i64::BITS
}

const _: () = assert!(periodicity_word_admits(u16::BITS));
const _: () = assert!(!periodicity_word_admits(u32::BITS));

c0nst::c0nst! {
    /// Periodicity selection for a feature bank: [`NoPeriodicity`] or [`Periodicity`].
    pub c0nst trait BankPeriodicity: [c0nst] crate::sealed::BankPeriodicity + Copy {
        /// Whether exact periodicity evaluation is enabled.
        const ENABLED: bool;
        /// Shortest evaluated period, zero for [`NoPeriodicity`].
        const MIN_PERIOD: usize;
        /// Longest evaluated period, zero for [`NoPeriodicity`].
        const MAX_PERIOD: usize;
        /// Cached result of one horizon, zero-sized for [`NoPeriodicity`].
        #[doc(hidden)]
        type Cache: Copy;

        #[doc(hidden)]
        #[allow(private_interfaces)]
        fn empty(internal: Internal) -> Self::Cache;

        #[doc(hidden)]
        #[allow(private_interfaces)]
        fn refresh<S: [c0nst] PersonalityWord>(
            cache: &mut Self::Cache,
            samples: &(impl [c0nst] SampleView<S> + ?Sized),
            artifact: CenteredArtifact,
            revision: u64,
            samples_seen: u64,
            internal: Internal,
        ) -> Result<(), Error>;

        #[doc(hidden)]
        #[allow(private_interfaces)]
        fn read(
            cache: Self::Cache,
            current_revision: u64,
            current_samples: u64,
            internal: Internal,
        ) -> Option<Fresh<PeriodicityResult>>;

        #[doc(hidden)]
        #[allow(private_interfaces)]
        fn work(samples: usize, internal: Internal) -> Result<Option<PeriodicityWork>, Error>;
    }
}

/// Disabled exact-periodicity selection with zero per-horizon cache.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NoPeriodicity;

/// Enabled exact-periodicity selection over periods `MIN_PERIOD..=MAX_PERIOD`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Periodicity<const MIN_PERIOD: usize, const MAX_PERIOD: usize>;

c0nst::c0nst! {
    c0nst impl crate::sealed::BankPeriodicity for NoPeriodicity {}

    c0nst impl BankPeriodicity for NoPeriodicity {
        const ENABLED: bool = false;
        const MIN_PERIOD: usize = 0;
        const MAX_PERIOD: usize = 0;
        type Cache = ();

        #[inline(always)]
        fn empty(_: Internal) {}

        #[inline(always)]
        fn refresh<S: [c0nst] PersonalityWord>(
            _: &mut (),
            _: &(impl [c0nst] SampleView<S> + ?Sized),
            _: CenteredArtifact,
            _: u64,
            _: u64,
            _: Internal,
        ) -> Result<(), Error> {
            Ok(())
        }

        #[inline(always)]
        fn read(_: (), _: u64, _: u64, _: Internal) -> Option<Fresh<PeriodicityResult>> {
            None
        }

        #[inline(always)]
        fn work(_: usize, _: Internal) -> Result<Option<PeriodicityWork>, Error> {
            Ok(None)
        }
    }

    c0nst impl<const MIN_PERIOD: usize, const MAX_PERIOD: usize> crate::sealed::BankPeriodicity
        for Periodicity<MIN_PERIOD, MAX_PERIOD>
    {
    }

    c0nst impl<const MIN_PERIOD: usize, const MAX_PERIOD: usize> BankPeriodicity
        for Periodicity<MIN_PERIOD, MAX_PERIOD>
    {
        const ENABLED: bool = true;
        const MIN_PERIOD: usize = MIN_PERIOD;
        const MAX_PERIOD: usize = MAX_PERIOD;
        type Cache = Cached<PeriodicityResult>;

        #[inline(always)]
        fn empty(_: Internal) -> Self::Cache {
            Cached::empty()
        }

        #[inline(always)]
        fn refresh<S: [c0nst] PersonalityWord>(
            cache: &mut Self::Cache,
            samples: &(impl [c0nst] SampleView<S> + ?Sized),
            artifact: CenteredArtifact,
            revision: u64,
            samples_seen: u64,
            _: Internal,
        ) -> Result<(), Error> {
            if cache.is_older_revision(revision) {
                return Err(Error::ViewContractViolation);
            }
            let value = const_try!(evaluate_admitted_with_artifact::<MIN_PERIOD, MAX_PERIOD, S>(
                samples, artifact,
            ));
            *cache = Cached::new(value, revision, samples_seen);
            Ok(())
        }

        #[inline(always)]
        fn read(
            cache: Self::Cache,
            current_revision: u64,
            current_samples: u64,
            _: Internal,
        ) -> Option<Fresh<PeriodicityResult>> {
            cache.fresh(current_revision, current_samples)
        }

        #[inline(always)]
        fn work(samples: usize, _: Internal) -> Result<Option<PeriodicityWork>, Error> {
            Ok(Some(const_try!(work::<MIN_PERIOD, MAX_PERIOD>(samples))))
        }
    }
}

const _: () = assert!(size_of::<<NoPeriodicity as BankPeriodicity>::Cache>() == 0);

/// Reusable count, sum, and centered energy for exact periodicity evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CenteredArtifact {
    samples: u32,
    sum: i64,
    energy: u64,
}

impl CenteredArtifact {
    pub(crate) const fn from_scalar_sums(
        samples: NonZeroU32,
        sum: i64,
        sum_of_squares: u64,
    ) -> Result<Self, Error> {
        let count = samples.get() as u128;
        let abs_sum = sum.unsigned_abs() as u128;
        // `count <= u32::MAX` and `abs_sum <= 2^63`, so `count^2 * sum_of_squares < 2^128`
        // and `abs_sum^2 <= 2^126 < u128::MAX` never overflow.
        let left = (count * count) * (sum_of_squares as u128);
        let squared_sum = abs_sum * abs_sum;
        let Some(right) = count.checked_mul(squared_sum) else {
            return Err(Error::Overflow);
        };
        let Some(energy) = left.checked_sub(right) else {
            return Err(Error::Overflow);
        };
        if energy > u64::MAX as u128 {
            return Err(Error::Overflow);
        }
        Ok(Self {
            samples: samples.get(),
            sum,
            energy: energy as u64,
        })
    }

    /// Returns the represented sample count.
    pub const fn samples(self) -> u32 {
        self.samples
    }

    /// Returns the exact sample sum.
    pub const fn sum(self) -> i64 {
        self.sum
    }

    /// Returns the exact sum of squared centered values `N * x[i] - sum`.
    pub const fn energy(self) -> u64 {
        self.energy
    }
}

/// Sample view bound to its exact centered artifact for reused periodicity evaluation.
#[derive(Debug, Eq, PartialEq)]
pub struct CenteredWindow<'a, V: ?Sized, S> {
    samples: &'a V,
    artifact: CenteredArtifact,
    word: PhantomData<fn() -> S>,
}

impl<V: ?Sized, S> Copy for CenteredWindow<'_, V, S> {}

impl<V: ?Sized, S> Clone for CenteredWindow<'_, V, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V: ?Sized, S> CenteredWindow<'_, V, S> {
    /// Returns the owned centered artifact summary.
    pub const fn artifact(self) -> CenteredArtifact {
        self.artifact
    }
}

/// One full-energy-normalized autocorrelation peak.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PeriodicityPeak {
    /// Positive lag in samples.
    pub lag: NonZeroU8,
    /// Full-energy-normalized signed Q30 correlation.
    pub strength_q30: i32,
}

const _: () = assert!(size_of::<Option<PeriodicityPeak>>() == size_of::<PeriodicityPeak>());

/// Full-energy-normalized correlation at twice the strongest-positive lag.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HarmonicCorrelation {
    /// Twice the strongest-positive lag, below the window length.
    pub lag: NonZeroU8,
    /// Full-energy-normalized signed Q30 correlation; may be zero or negative.
    pub correlation_q30: i32,
}

const _: () = assert!(size_of::<Option<HarmonicCorrelation>>() == size_of::<HarmonicCorrelation>());

/// Defined fixed-point periodicity features for at least one candidate lag.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PeriodicityFeatures {
    /// Strongest strictly positive correlation; ties choose the lowest lag.
    pub strongest_positive: Option<PeriodicityPeak>,
    /// First strict interior local maximum in configured lag order; may be zero or negative.
    pub first_local_maximum: Option<PeriodicityPeak>,
    /// Correlation at twice the strongest-positive lag, when that lag has pairs.
    pub first_harmonic: Option<HarmonicCorrelation>,
    /// Number of candidate lags evaluated (`1..=255`).
    pub evaluated_lags: NonZeroU8,
    /// Fixed-point normalization quality.
    pub quality: Quality,
}

const _: () = assert!(size_of::<Option<PeriodicityFeatures>>() == size_of::<PeriodicityFeatures>());

/// Explicit periodicity evaluation state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PeriodicityResult {
    /// No candidate lag has at least one pair.
    InsufficientSamples,
    /// All current samples are equal.
    ZeroVariance,
    /// At least one configured candidate lag was evaluated.
    Defined(PeriodicityFeatures),
}

const _: () = assert!(size_of::<Option<PeriodicityResult>>() == size_of::<PeriodicityResult>());
const _: () =
    assert!(size_of::<Result<PeriodicityResult, Error>>() == size_of::<PeriodicityResult>());
const _: () =
    assert!(size_of::<Option<Fresh<PeriodicityResult>>>() == size_of::<Fresh<PeriodicityResult>>());

/// Exact bounded work counts for one periodicity evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PeriodicityWork {
    /// Reads required when constructing a fresh centered artifact.
    pub artifact_reads: usize,
    /// Centered pair products across configured candidate lags.
    pub lag_pair_products: usize,
    /// Pair sample reads, excluding a possible harmonic revisit.
    pub lag_pair_reads: usize,
    /// Maximum additional pair products for a harmonic revisit.
    pub maximum_harmonic_pair_products: usize,
}

/// Block-scaled periodicity plus its reusable artifact and worst lag-product error bound.
#[derive(Debug, Eq, PartialEq)]
pub struct BlockPeriodicityEvaluation<const SIGNIFICAND_BITS: u32, R> {
    /// Periodicity features computed over the rounded centered signal.
    pub result: PeriodicityResult,
    /// Shared scale, centered sum, energy, and energy error contract.
    pub artifact: BlockCenteredArtifact32<SIGNIFICAND_BITS, R>,
    /// Largest absolute lag-product error bound encountered during evaluation.
    pub maximum_lag_product_error: BinaryErrorBound32,
}

impl<const SIGNIFICAND_BITS: u32, R> Copy for BlockPeriodicityEvaluation<SIGNIFICAND_BITS, R> {}

impl<const SIGNIFICAND_BITS: u32, R> Clone for BlockPeriodicityEvaluation<SIGNIFICAND_BITS, R> {
    fn clone(&self) -> Self {
        *self
    }
}

/// Limb-exact periodicity plus its reusable two-limb artifact.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LimbPeriodicityEvaluation {
    /// Periodicity features computed from exact centered products.
    pub result: PeriodicityResult,
    /// Shared exact centered sum and energy.
    pub artifact: LimbCenteredArtifact32,
}

/// Exact primitive-64 periodicity plus its reusable bounded centered artifact.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BoundedPeriodicityEvaluation {
    /// Periodicity features computed from exact centered products.
    pub result: PeriodicityResult,
    /// Shared exact centered sum and energy.
    pub artifact: BoundedCenteredArtifact64,
}

const _: () = assert!(
    size_of::<Result<BlockPeriodicityEvaluation<12, NearestTiesAway>, Error>>()
        == size_of::<BlockPeriodicityEvaluation<12, NearestTiesAway>>()
);
const _: () = assert!(
    size_of::<Result<LimbPeriodicityEvaluation, Error>>() == size_of::<LimbPeriodicityEvaluation>()
);
const _: () = assert!(
    size_of::<Result<BoundedPeriodicityEvaluation, Error>>()
        == size_of::<BoundedPeriodicityEvaluation>()
);

/// Returns exact work dimensions for `samples` under `MIN_PERIOD..=MAX_PERIOD`.
pub const fn work<const MIN_PERIOD: usize, const MAX_PERIOD: usize>(
    samples: usize,
) -> Result<PeriodicityWork, Error> {
    let final_lag = const_try!(validate_bounds::<MIN_PERIOD, MAX_PERIOD>(samples));
    // `samples <= 256`, so `count * (hi + lo) <= 255 * 256 = 65_280`, `products <= 32_640`,
    // and `lag_pair_reads <= 65_280 <= u16::MAX`.
    let products = if MIN_PERIOD > final_lag {
        0
    } else {
        let count = (final_lag - MIN_PERIOD + 1) as u32;
        let hi = (samples - MIN_PERIOD) as u32;
        let lo = (samples - final_lag) as u32;
        ((count * (hi + lo)) / 2) as usize
    };
    Ok(PeriodicityWork {
        artifact_reads: samples * 2,
        lag_pair_products: products,
        lag_pair_reads: products * 2,
        maximum_harmonic_pair_products: samples.saturating_sub(MIN_PERIOD.saturating_mul(2)),
    })
}

const fn validate_bounds<const MIN_PERIOD: usize, const MAX_PERIOD: usize>(
    len: usize,
) -> Result<usize, Error> {
    if len > MAX_PROVEN_PERIODICITY_SAMPLES {
        return Err(Error::CapacityExceeded);
    }
    if MIN_PERIOD == 0 || MIN_PERIOD > MAX_PERIOD {
        return Err(Error::InvalidConfiguration);
    }
    let max_lag = len.saturating_sub(1);
    Ok(if MAX_PERIOD < max_lag {
        MAX_PERIOD
    } else {
        max_lag
    })
}

#[inline(always)]
const fn lag_u8(lag: usize) -> NonZeroU8 {
    // Callers validate `1 <= lag <= final_lag <= 255`.
    NonZeroU8::MIN.saturating_add((lag - 1) as u8)
}

#[inline(always)]
const fn lag_u32(lag: NonZeroU8) -> NonZeroU32 {
    NonZeroU32::MIN.saturating_add(lag.get() as u32 - 1)
}

const fn harmonic_lag(peak: PeriodicityPeak, len: usize) -> Option<NonZeroU8> {
    match peak.lag.checked_add(peak.lag.get()) {
        Some(lag) if (lag.get() as usize) < len => Some(lag),
        _ => None,
    }
}

// Callers reject zero energy before normalizing; this avoids `unwrap` in the panic-free core.
#[inline(always)]
const fn require_correlation(value: Option<i32>) -> Result<i32, Error> {
    match value {
        Some(strength) => Ok(strength),
        None => Err(Error::InvalidConfiguration),
    }
}

#[inline(always)]
const fn max_error(
    current: BinaryErrorBound32,
    candidate: BinaryErrorBound32,
) -> BinaryErrorBound32 {
    if candidate.numerator > current.numerator {
        candidate
    } else {
        current
    }
}

#[derive(Clone, Copy)]
struct PeakTracker {
    strongest: Option<PeriodicityPeak>,
    first_local: Option<PeriodicityPeak>,
    previous_previous: Option<(NonZeroU8, i32)>,
    previous: Option<(NonZeroU8, i32)>,
}

impl PeakTracker {
    const fn new() -> Self {
        Self {
            strongest: None,
            first_local: None,
            previous_previous: None,
            previous: None,
        }
    }

    const fn push(&mut self, lag: NonZeroU8, strength: i32) {
        if strength > 0 {
            let replace = match self.strongest {
                Some(peak) => strength > peak.strength_q30,
                None => true,
            };
            if replace {
                self.strongest = Some(PeriodicityPeak {
                    lag,
                    strength_q30: strength,
                });
            }
        }
        if self.first_local.is_none()
            && let (Some((_, left)), Some((middle_lag, middle))) =
                (self.previous_previous, self.previous)
            && middle > left
            && middle > strength
        {
            self.first_local = Some(PeriodicityPeak {
                lag: middle_lag,
                strength_q30: middle,
            });
        }
        self.previous_previous = self.previous;
        self.previous = Some((lag, strength));
    }

    const fn finish(
        self,
        first_harmonic: Option<HarmonicCorrelation>,
        evaluated_lags: NonZeroU8,
        quality: Quality,
    ) -> PeriodicityFeatures {
        PeriodicityFeatures {
            strongest_positive: self.strongest,
            first_local_maximum: self.first_local,
            first_harmonic,
            evaluated_lags,
            quality,
        }
    }
}

c0nst::c0nst! {
    /// Computes a block-scaled centered artifact for `1..=MAX_PROVEN_PERIODICITY_SAMPLES` samples.
    pub c0nst fn block_scaled_artifact<
        const SIGNIFICAND_BITS: u32,
        R: [c0nst] BinaryShiftRounding,
        S: [c0nst] PersonalityWord,
    >(
        samples: &(impl [c0nst] SampleView<S> + ?Sized),
        maximum_sample_magnitude: u32,
    ) -> Result<BlockCenteredArtifact32<SIGNIFICAND_BITS, R>, Error> {
        if samples.len() > MAX_PROVEN_PERIODICITY_SAMPLES {
            return Err(Error::CapacityExceeded);
        }
        block_centered_artifact(samples, maximum_sample_magnitude)
    }

    /// Binds `1..=MAX_PROVEN_PERIODICITY_SAMPLES` samples to a block-scaled centered window.
    pub c0nst fn block_scaled_window<
        'a,
        const SIGNIFICAND_BITS: u32,
        R: [c0nst] BinaryShiftRounding,
        S: [c0nst] PersonalityWord,
        V: [c0nst] SampleView<S> + ?Sized,
    >(
        samples: &'a V,
        maximum_sample_magnitude: u32,
    ) -> Result<BlockCenteredWindow32<'a, SIGNIFICAND_BITS, R, V, S>, Error> {
        if samples.len() > MAX_PROVEN_PERIODICITY_SAMPLES {
            return Err(Error::CapacityExceeded);
        }
        block_centered_window(samples, maximum_sample_magnitude)
    }

    /// Evaluates block-scaled periodicity while reusing a bound centered window.
    pub c0nst fn evaluate_block_scaled_with_artifact<
        const MIN_PERIOD: usize,
        const MAX_PERIOD: usize,
        const SIGNIFICAND_BITS: u32,
        R: [c0nst] BinaryShiftRounding,
        S: [c0nst] PersonalityWord,
        V: [c0nst] SampleView<S> + ?Sized,
    >(
        window: BlockCenteredWindow32<'_, SIGNIFICAND_BITS, R, V, S>,
    ) -> Result<BlockPeriodicityEvaluation<SIGNIFICAND_BITS, R>, Error> {
        let artifact = window.artifact();
        let len = artifact.samples().get() as usize;
        let final_lag = const_try!(validate_bounds::<MIN_PERIOD, MAX_PERIOD>(len));
        let empty_error = BinaryErrorBound32 {
            numerator: 0,
            binary_exponent: artifact.energy().absolute_error.binary_exponent,
        };
        if MIN_PERIOD > final_lag {
            return Ok(BlockPeriodicityEvaluation {
                result: PeriodicityResult::InsufficientSamples,
                artifact,
                maximum_lag_product_error: empty_error,
            });
        }
        if artifact.energy().significand == 0 {
            // Only truly constant signals round every centered sample to zero losslessly.
            if artifact.energy().quality.is_approximate() {
                return Err(Error::PrecisionBudgetExceeded);
            }
            return Ok(BlockPeriodicityEvaluation {
                result: PeriodicityResult::ZeroVariance,
                artifact,
                maximum_lag_product_error: empty_error,
            });
        }

        let mut tracker = PeakTracker::new();
        let mut maximum_error = empty_error;
        let mut quality = artifact.energy().quality.combine(Quality::Approximate);
        let mut lag = MIN_PERIOD;
        while lag <= final_lag {
            let lag_nz = lag_u8(lag);
            let correlation = const_try!(window.correlation(lag_u32(lag_nz)));
            let strength = const_try!(require_correlation(correlation.correlation_q30));
            maximum_error = max_error(maximum_error, correlation.centered_product.absolute_error);
            quality = quality.combine(correlation.quality);
            tracker.push(lag_nz, strength);
            lag += 1;
        }

        let first_harmonic = match tracker.strongest {
            Some(peak) => match harmonic_lag(peak, len) {
                Some(h_lag) => {
                    let correlation = const_try!(window.correlation(lag_u32(h_lag)));
                    let correlation_q30 =
                        const_try!(require_correlation(correlation.correlation_q30));
                    maximum_error =
                        max_error(maximum_error, correlation.centered_product.absolute_error);
                    quality = quality.combine(correlation.quality);
                    Some(HarmonicCorrelation {
                        lag: h_lag,
                        correlation_q30,
                    })
                }
                None => None,
            },
            None => None,
        };
        let evaluated_lags = lag_u8(final_lag - MIN_PERIOD + 1);
        Ok(BlockPeriodicityEvaluation {
            result: PeriodicityResult::Defined(tracker.finish(
                first_harmonic,
                evaluated_lags,
                quality,
            )),
            artifact,
            maximum_lag_product_error: maximum_error,
        })
    }

    /// Evaluates limb-exact periodicity while reusing a bound centered window.
    pub c0nst fn evaluate_limb_with_artifact<
        const MIN_PERIOD: usize,
        const MAX_PERIOD: usize,
        S: [c0nst] PersonalityWord,
        V: [c0nst] SampleView<S> + ?Sized,
    >(
        window: LimbCenteredWindow32<'_, V, S>,
    ) -> Result<LimbPeriodicityEvaluation, Error> {
        let artifact = window.artifact();
        let len = artifact.samples().get() as usize;
        let final_lag = const_try!(validate_bounds::<MIN_PERIOD, MAX_PERIOD>(len));
        if MIN_PERIOD > final_lag {
            return Ok(LimbPeriodicityEvaluation {
                result: PeriodicityResult::InsufficientSamples,
                artifact,
            });
        }
        if artifact.energy().is_zero() {
            return Ok(LimbPeriodicityEvaluation {
                result: PeriodicityResult::ZeroVariance,
                artifact,
            });
        }

        let mut tracker = PeakTracker::new();
        let mut lag = MIN_PERIOD;
        while lag <= final_lag {
            let lag_nz = lag_u8(lag);
            let correlation = const_try!(window.correlation(lag_u32(lag_nz)));
            let strength = const_try!(require_correlation(correlation.correlation_q30));
            tracker.push(lag_nz, strength);
            lag += 1;
        }

        let first_harmonic = match tracker.strongest {
            Some(peak) => match harmonic_lag(peak, len) {
                Some(h_lag) => {
                    let correlation = const_try!(window.correlation(lag_u32(h_lag)));
                    let correlation_q30 =
                        const_try!(require_correlation(correlation.correlation_q30));
                    Some(HarmonicCorrelation {
                        lag: h_lag,
                        correlation_q30,
                    })
                }
                None => None,
            },
            None => None,
        };
        let evaluated_lags = lag_u8(final_lag - MIN_PERIOD + 1);
        Ok(LimbPeriodicityEvaluation {
            result: PeriodicityResult::Defined(tracker.finish(
                first_harmonic,
                evaluated_lags,
                Quality::Approximate,
            )),
            artifact,
        })
    }

    /// Evaluates periodicity from exact primitive-64 products while reusing a bound centered window.
    pub c0nst fn evaluate_bounded_with_artifact<
        const MIN_PERIOD: usize,
        const MAX_PERIOD: usize,
        S: [c0nst] PersonalityWord,
        V: [c0nst] SampleView<S> + ?Sized,
    >(
        window: BoundedCenteredWindow64<'_, V, S>,
    ) -> Result<BoundedPeriodicityEvaluation, Error> {
        let artifact = window.artifact();
        let len = artifact.samples().get() as usize;
        let final_lag = const_try!(validate_bounds::<MIN_PERIOD, MAX_PERIOD>(len));
        if MIN_PERIOD > final_lag {
            return Ok(BoundedPeriodicityEvaluation {
                result: PeriodicityResult::InsufficientSamples,
                artifact,
            });
        }
        if artifact.energy() == 0 {
            return Ok(BoundedPeriodicityEvaluation {
                result: PeriodicityResult::ZeroVariance,
                artifact,
            });
        }

        let mut tracker = PeakTracker::new();
        let mut lag = MIN_PERIOD;
        while lag <= final_lag {
            let lag_nz = lag_u8(lag);
            let correlation = const_try!(window.correlation(lag_u32(lag_nz)));
            let strength = const_try!(require_correlation(correlation.correlation_q30));
            tracker.push(lag_nz, strength);
            lag += 1;
        }

        let first_harmonic = match tracker.strongest {
            Some(peak) => match harmonic_lag(peak, len) {
                Some(h_lag) => {
                    let correlation = const_try!(window.correlation(lag_u32(h_lag)));
                    let correlation_q30 =
                        const_try!(require_correlation(correlation.correlation_q30));
                    Some(HarmonicCorrelation {
                        lag: h_lag,
                        correlation_q30,
                    })
                }
                None => None,
            },
            None => None,
        };
        let evaluated_lags = lag_u8(final_lag - MIN_PERIOD + 1);
        Ok(BoundedPeriodicityEvaluation {
            result: PeriodicityResult::Defined(tracker.finish(
                first_harmonic,
                evaluated_lags,
                Quality::Approximate,
            )),
            artifact,
        })
    }

    /// Computes a block-scaled artifact and evaluates periodicity (rejects empty views with [`Error::EmptyInput`]).
    pub c0nst fn evaluate_block_scaled<
        const MIN_PERIOD: usize,
        const MAX_PERIOD: usize,
        const SIGNIFICAND_BITS: u32,
        R: [c0nst] BinaryShiftRounding,
        S: [c0nst] PersonalityWord,
    >(
        samples: &(impl [c0nst] SampleView<S> + ?Sized),
        maximum_sample_magnitude: u32,
    ) -> Result<BlockPeriodicityEvaluation<SIGNIFICAND_BITS, R>, Error> {
        const_try!(validate_bounds::<MIN_PERIOD, MAX_PERIOD>(samples.len()));
        let window = const_try!(block_scaled_window(samples, maximum_sample_magnitude));
        evaluate_block_scaled_with_artifact::<MIN_PERIOD, MAX_PERIOD, SIGNIFICAND_BITS, R, S, _>(
            window,
        )
    }

    /// Computes the reusable count, sum, and centered energy artifact in two bounded passes.
    pub c0nst fn centered_artifact<S: [c0nst] PersonalityWord>(
        samples: &(impl [c0nst] SampleView<S> + ?Sized),
    ) -> Result<CenteredArtifact, Error> {
        const {
            assert!(
                periodicity_word_admits(S::BITS),
                "exact periodicity is proven for 8- and 16-bit words only"
            );
        }
        let len = samples.len();
        if len > MAX_PROVEN_PERIODICITY_SAMPLES {
            return Err(Error::CapacityExceeded);
        }
        // `S::BITS <= 16` and `len <= 256`, so `|sum| < 2^24`, `|centered| < 2^24`,
        // `centered^2 < 2^48`, and `energy < 2^56 < u64::MAX`.
        let count = len as u32;
        let mut sum = 0_i64;
        let mut index = 0_usize;
        while index < len {
            let Some(sample) = samples.sample(index) else {
                return Err(Error::ViewContractViolation);
            };
            sum += sample.to_i64();
            index += 1;
        }
        let count_i64 = count as i64;
        let mut energy = 0_u64;
        let mut index = 0_usize;
        while index < len {
            let Some(sample) = samples.sample(index) else {
                return Err(Error::ViewContractViolation);
            };
            let centered = count_i64 * sample.to_i64() - sum;
            let mag = centered.unsigned_abs();
            energy += mag * mag;
            index += 1;
        }
        Ok(CenteredArtifact {
            samples: count,
            sum,
            energy,
        })
    }

    /// Binds `samples` to its exact centered artifact in two bounded passes.
    pub c0nst fn centered_window<
        'a,
        S: [c0nst] PersonalityWord,
        V: [c0nst] SampleView<S> + ?Sized,
    >(
        samples: &'a V,
    ) -> Result<CenteredWindow<'a, V, S>, Error> {
        let artifact = const_try!(centered_artifact(samples));
        Ok(CenteredWindow {
            samples,
            artifact,
            word: PhantomData,
        })
    }

    /// Evaluates exact periodicity over `MIN_PERIOD..=MAX_PERIOD` while reusing a bound centered window.
    pub c0nst fn evaluate_with_artifact<
        const MIN_PERIOD: usize,
        const MAX_PERIOD: usize,
        S: [c0nst] PersonalityWord,
        V: [c0nst] SampleView<S> + ?Sized,
    >(
        window: CenteredWindow<'_, V, S>,
    ) -> Result<PeriodicityResult, Error> {
        const {
            assert!(
                periodicity_word_admits(S::BITS),
                "exact periodicity is proven for 8- and 16-bit words only"
            );
        }
        evaluate_admitted_with_artifact::<MIN_PERIOD, MAX_PERIOD, S>(
            window.samples,
            window.artifact,
        )
    }

    pub(crate) c0nst fn evaluate_admitted_with_artifact<
        const MIN_PERIOD: usize,
        const MAX_PERIOD: usize,
        S: [c0nst] PersonalityWord,
    >(
        samples: &(impl [c0nst] SampleView<S> + ?Sized),
        artifact: CenteredArtifact,
    ) -> Result<PeriodicityResult, Error> {
        if !periodicity_word_admits(S::BITS) {
            return Err(Error::InvalidConfiguration);
        }
        let len = samples.len();
        let final_lag = const_try!(validate_bounds::<MIN_PERIOD, MAX_PERIOD>(len));
        if (artifact.samples as usize) != len {
            return Err(Error::ViewContractViolation);
        }
        if MIN_PERIOD > final_lag {
            return Ok(PeriodicityResult::InsufficientSamples);
        }
        if artifact.energy == 0 {
            return Ok(PeriodicityResult::ZeroVariance);
        }

        let mut tracker = PeakTracker::new();
        let mut lag = MIN_PERIOD;
        while lag <= final_lag {
            let lag_nz = lag_u8(lag);
            let strength = const_try!(correlation(samples, len, artifact, lag));
            tracker.push(lag_nz, strength);
            lag += 1;
        }

        let first_harmonic = match tracker.strongest {
            Some(peak) => match harmonic_lag(peak, len) {
                Some(h_lag) => Some(HarmonicCorrelation {
                    lag: h_lag,
                    correlation_q30: const_try!(correlation(
                        samples,
                        len,
                        artifact,
                        h_lag.get() as usize,
                    )),
                }),
                None => None,
            },
            None => None,
        };
        let evaluated_lags = lag_u8(final_lag - MIN_PERIOD + 1);
        Ok(PeriodicityResult::Defined(tracker.finish(
            first_harmonic,
            evaluated_lags,
            Quality::Approximate,
        )))
    }

    /// Computes the artifact and evaluates exact periodicity over `MIN_PERIOD..=MAX_PERIOD`.
    pub c0nst fn evaluate<
        const MIN_PERIOD: usize,
        const MAX_PERIOD: usize,
        S: [c0nst] PersonalityWord,
    >(
        samples: &(impl [c0nst] SampleView<S> + ?Sized),
    ) -> Result<PeriodicityResult, Error> {
        const_try!(validate_bounds::<MIN_PERIOD, MAX_PERIOD>(samples.len()));
        let window = const_try!(centered_window(samples));
        evaluate_with_artifact::<MIN_PERIOD, MAX_PERIOD, S, _>(window)
    }

    c0nst fn correlation<S: [c0nst] PersonalityWord>(
        samples: &(impl [c0nst] SampleView<S> + ?Sized),
        len: usize,
        artifact: CenteredArtifact,
        lag: usize,
    ) -> Result<i32, Error> {
        // Callers validate `S::BITS <= 16`, `len <= 256`, `1 <= lag < len`, and `energy > 0`,
        // so `|centered| < 2^25` and `|product_sum| < 2^58 < i64::MAX`.
        let pairs = len - lag;
        let count = artifact.samples as i64;
        let mut product_sum = 0_i64;
        let mut index = 0_usize;
        while index < pairs {
            let Some(left) = samples.sample(index) else {
                return Err(Error::ViewContractViolation);
            };
            let Some(right) = samples.sample(index + lag) else {
                return Err(Error::ViewContractViolation);
            };
            let left_c = count * left.to_i64() - artifact.sum;
            let right_c = count * right.to_i64() - artifact.sum;
            product_sum += left_c * right_c;
            index += 1;
        }
        ratio_to_q30(product_sum, artifact.energy)
    }
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use super::*;
    use crate::feature_bank::Fresh;
    use crate::personality::{
        BlockScalePlan, BlockScaled32, BoundedExact64, LimbExact32, NearestTiesAway, TowardZero,
    };

    fn assert_clone_eq<T: Clone + Eq + core::fmt::Debug>(value: T) {
        assert_eq!(value.clone(), value);
    }

    fn oracle_lag_product<S: PersonalityWord>(samples: &[S], lag: usize) -> (i128, i128) {
        let n = samples.len() as i128;
        let sum: i128 = samples.iter().map(|s| i128::from(s.to_i64())).sum();
        let centered: std::vec::Vec<i128> = samples
            .iter()
            .map(|s| n * i128::from(s.to_i64()) - sum)
            .collect();
        let energy: i128 = centered.iter().map(|c| c * c).sum();
        let prod: i128 = centered[..centered.len() - lag]
            .iter()
            .zip(&centered[lag..])
            .map(|(l, r)| l * r)
            .sum();
        (prod, energy)
    }

    fn oracle_q30<S: PersonalityWord>(samples: &[S], lag: usize) -> i32 {
        let (prod, energy) = oracle_lag_product(samples, lag);
        ((prod << 30) / energy) as i32
    }

    fn block_oracle_q30(samples: &[i32], shift: u32, nearest_ties_away: bool, lag: usize) -> i32 {
        assert!(shift > 0);
        let n = samples.len() as i128;
        let sum: i128 = samples.iter().map(|&s| i128::from(s)).sum();
        let rounded: std::vec::Vec<i128> = samples
            .iter()
            .map(|&s| {
                let value = n * i128::from(s) - sum;
                let mag = value.unsigned_abs();
                let shifted = if nearest_ties_away {
                    (mag + (1_u128 << (shift - 1))) >> shift
                } else {
                    mag >> shift
                };
                if value < 0 {
                    -(shifted as i128)
                } else {
                    shifted as i128
                }
            })
            .collect();
        let energy: i128 = rounded.iter().map(|&r| r * r).sum();
        let prod: i128 = rounded[..rounded.len() - lag]
            .iter()
            .zip(&rounded[lag..])
            .map(|(&l, &r)| l * r)
            .sum();
        ((prod << 30) / energy) as i32
    }

    struct PassFailingView<'a, S> {
        data: &'a [S],
        fail_at_call: usize,
        calls: Cell<usize>,
    }

    impl<S: Copy> SampleView<S> for PassFailingView<'_, S> {
        fn len(&self) -> usize {
            self.data.len()
        }

        fn sample(&self, index: usize) -> Option<S> {
            let n = self.calls.get();
            self.calls.set(n + 1);
            if n == self.fail_at_call {
                None
            } else {
                self.data.get(index).copied()
            }
        }
    }

    #[test]
    fn exact_periodicity_matches_i128_oracle_across_admitted_words_and_edges() {
        fn check_word<S: PersonalityWord>(base: i64, scale: i64) {
            let wave = [0_i64, 7, 10, 7, 0, -7, -10, -7];
            let samples: std::vec::Vec<S> = wave
                .into_iter()
                .cycle()
                .take(48)
                .map(|w| S::try_from_i64(base + w * scale).unwrap())
                .collect();

            let art = centered_artifact(&samples[..]).unwrap();
            let win = centered_window(&samples[..]).unwrap();
            assert_clone_eq(win);
            assert_eq!(win.artifact(), art);
            assert_eq!(art.samples(), 48);
            assert_eq!(art.sum(), samples.iter().map(|s| s.to_i64()).sum::<i64>());
            assert!(art.energy() > 0);

            let res = evaluate::<2, 20, S>(&samples[..]).unwrap();
            assert_eq!(res, evaluate_with_artifact::<2, 20, S, _>(win).unwrap());
            let expected_peak = PeriodicityPeak {
                lag: NonZeroU8::new(8).unwrap(),
                strength_q30: oracle_q30(&samples, 8),
            };
            let expected_harm = HarmonicCorrelation {
                lag: NonZeroU8::new(16).unwrap(),
                correlation_q30: oracle_q30(&samples, 16),
            };
            assert_eq!(
                res,
                PeriodicityResult::Defined(PeriodicityFeatures {
                    strongest_positive: Some(expected_peak),
                    first_local_maximum: Some(expected_peak),
                    first_harmonic: Some(expected_harm),
                    evaluated_lags: NonZeroU8::new(19).unwrap(),
                    quality: Quality::Approximate,
                })
            );

            // Full-scale extrema at MAX_PROVEN_PERIODICITY_SAMPLES (256) never overflow.
            let extreme: std::vec::Vec<S> = (0..MAX_PROVEN_PERIODICITY_SAMPLES)
                .map(|i| if i % 2 == 0 { S::MIN } else { S::MAX })
                .collect();
            let ext_peak = PeriodicityPeak {
                lag: NonZeroU8::new(2).unwrap(),
                strength_q30: oracle_q30(&extreme, 2),
            };
            assert_eq!(
                evaluate::<1, 4, S>(&extreme[..]).unwrap(),
                PeriodicityResult::Defined(PeriodicityFeatures {
                    strongest_positive: Some(ext_peak),
                    first_local_maximum: Some(ext_peak),
                    first_harmonic: Some(HarmonicCorrelation {
                        lag: NonZeroU8::new(4).unwrap(),
                        correlation_q30: oracle_q30(&extreme, 4),
                    }),
                    evaluated_lags: NonZeroU8::new(4).unwrap(),
                    quality: Quality::Approximate,
                })
            );
        }

        check_word::<i8>(0, 10);
        check_word::<u8>(120, 10);
        check_word::<i16>(0, 100);
        check_word::<u16>(30_000, 100);

        // All non-positive candidate lags yield `strongest_positive = None` and `first_harmonic = None`.
        let alt = [-10_i16, 10, -10, 10, -10, 10];
        assert_eq!(
            evaluate::<1, 1, i16>(&alt[..]).unwrap(),
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: None,
                first_local_maximum: None,
                first_harmonic: None,
                evaluated_lags: NonZeroU8::new(1).unwrap(),
                quality: Quality::Approximate,
            })
        );

        // Exact zero correlation (`strength == 0`) is NOT counted as `strongest_positive`.
        let zero_lag1 = [0_i16, 10, 0, -10, 0, 10, 0, -10];
        assert_eq!(oracle_q30(&zero_lag1, 1), 0);
        assert_eq!(
            evaluate::<1, 1, i16>(&zero_lag1[..]).unwrap(),
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: None,
                first_local_maximum: None,
                first_harmonic: None,
                evaluated_lags: NonZeroU8::new(1).unwrap(),
                quality: Quality::Approximate,
            })
        );

        // Negative strict interior local maximum is reported even when `strongest_positive` is `None`.
        let neg_peak_sig = [10_i16, 4, 10, 4, 10, 4, -4, -10, -4, -10, -4, -10];
        let neg_lag8 = oracle_q30(&neg_peak_sig, 8);
        assert!(neg_lag8 < 0);
        assert!(neg_lag8 > oracle_q30(&neg_peak_sig, 7) && neg_lag8 > oracle_q30(&neg_peak_sig, 9));
        assert_eq!(
            evaluate::<7, 9, i16>(&neg_peak_sig[..]).unwrap(),
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: None,
                first_local_maximum: Some(PeriodicityPeak {
                    lag: NonZeroU8::new(8).unwrap(),
                    strength_q30: neg_lag8,
                }),
                first_harmonic: None,
                evaluated_lags: NonZeroU8::new(3).unwrap(),
                quality: Quality::Approximate,
            })
        );

        // End-to-end signal with earlier smaller local max (lag 2) before taller global max (lag 4).
        let modulated: std::vec::Vec<i16> =
            [20_i16, 0, 10, 0].into_iter().cycle().take(24).collect();
        assert!(oracle_q30(&modulated, 4) > oracle_q30(&modulated, 2));
        assert_eq!(
            evaluate::<1, 6, i16>(&modulated[..]).unwrap(),
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: Some(PeriodicityPeak {
                    lag: NonZeroU8::new(4).unwrap(),
                    strength_q30: oracle_q30(&modulated, 4),
                }),
                first_local_maximum: Some(PeriodicityPeak {
                    lag: NonZeroU8::new(2).unwrap(),
                    strength_q30: oracle_q30(&modulated, 2),
                }),
                first_harmonic: Some(HarmonicCorrelation {
                    lag: NonZeroU8::new(8).unwrap(),
                    correlation_q30: oracle_q30(&modulated, 8),
                }),
                evaluated_lags: NonZeroU8::new(6).unwrap(),
                quality: Quality::Approximate,
            })
        );

        // Negative `first_harmonic.correlation_q30` at twice a positive peak lag.
        let neg_harm = [10_i16, 0, 10, 0, -10, 0, -10, 0];
        let nh_q30 = oracle_q30(&neg_harm, 4);
        assert!(nh_q30 < 0);
        assert_eq!(
            evaluate::<1, 3, i16>(&neg_harm[..]).unwrap(),
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: Some(PeriodicityPeak {
                    lag: NonZeroU8::new(2).unwrap(),
                    strength_q30: oracle_q30(&neg_harm, 2),
                }),
                first_local_maximum: Some(PeriodicityPeak {
                    lag: NonZeroU8::new(2).unwrap(),
                    strength_q30: oracle_q30(&neg_harm, 2),
                }),
                first_harmonic: Some(HarmonicCorrelation {
                    lag: NonZeroU8::new(4).unwrap(),
                    correlation_q30: nh_q30,
                }),
                evaluated_lags: NonZeroU8::new(3).unwrap(),
                quality: Quality::Approximate,
            })
        );

        // Ramp, impulse, and regime-change signals match the `i128` oracle.
        let ramp: [i16; 16] = core::array::from_fn(|i| i as i16);
        assert_eq!(
            evaluate::<1, 4, i16>(&ramp[..]).unwrap(),
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: Some(PeriodicityPeak {
                    lag: NonZeroU8::new(1).unwrap(),
                    strength_q30: oracle_q30(&ramp, 1),
                }),
                first_local_maximum: None,
                first_harmonic: Some(HarmonicCorrelation {
                    lag: NonZeroU8::new(2).unwrap(),
                    correlation_q30: oracle_q30(&ramp, 2),
                }),
                evaluated_lags: NonZeroU8::new(4).unwrap(),
                quality: Quality::Approximate,
            })
        );
        let mut impulse = [0_i16; 16];
        impulse[7] = 100;
        assert_eq!(
            evaluate::<1, 4, i16>(&impulse[..]).unwrap(),
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: None,
                first_local_maximum: None,
                first_harmonic: None,
                evaluated_lags: NonZeroU8::new(4).unwrap(),
                quality: Quality::Approximate,
            })
        );
        let regime = [
            10_i16, 10, 10, 10, 10, 10, 10, 10, -10, -10, -10, -10, -10, -10, -10, -10,
        ];
        assert_eq!(
            evaluate::<1, 4, i16>(&regime[..]).unwrap(),
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: Some(PeriodicityPeak {
                    lag: NonZeroU8::new(1).unwrap(),
                    strength_q30: oracle_q30(&regime, 1),
                }),
                first_local_maximum: None,
                first_harmonic: Some(HarmonicCorrelation {
                    lag: NonZeroU8::new(2).unwrap(),
                    correlation_q30: oracle_q30(&regime, 2),
                }),
                evaluated_lags: NonZeroU8::new(4).unwrap(),
                quality: Quality::Approximate,
            })
        );

        // Tight `u8` harmonic boundary (`peak.lag == 127` -> harmonic `254`) at len 254, 255, 256.
        for len in [254_usize, 255, 256] {
            let sig: std::vec::Vec<i16> = (0..len)
                .map(|i| if i % 127 == 0 { 100 } else { 0 })
                .collect();
            let expected_harm = (len > 254).then(|| HarmonicCorrelation {
                lag: NonZeroU8::new(254).unwrap(),
                correlation_q30: oracle_q30(&sig, 254),
            });
            assert_eq!(
                evaluate::<127, 127, i16>(&sig[..]).unwrap(),
                PeriodicityResult::Defined(PeriodicityFeatures {
                    strongest_positive: Some(PeriodicityPeak {
                        lag: NonZeroU8::new(127).unwrap(),
                        strength_q30: oracle_q30(&sig, 127),
                    }),
                    first_local_maximum: None,
                    first_harmonic: expected_harm,
                    evaluated_lags: NonZeroU8::new(1).unwrap(),
                    quality: Quality::Approximate,
                })
            );
        }

        // Empty-view contracts across exact, block-scaled, and `work`.
        let empty: [i16; 0] = [];
        let empty_art = centered_artifact(&empty[..]).unwrap();
        assert_eq!(
            (empty_art.samples(), empty_art.sum(), empty_art.energy()),
            (0, 0, 0)
        );
        assert_eq!(
            evaluate::<1, 4, i16>(&empty[..]),
            Ok(PeriodicityResult::InsufficientSamples)
        );
        assert_eq!(
            block_scaled_artifact::<16, NearestTiesAway, i16>(&empty[..], 0),
            Err(Error::EmptyInput)
        );
        assert_eq!(
            block_scaled_window::<16, NearestTiesAway, i16, _>(&empty[..], 0),
            Err(Error::EmptyInput)
        );
        assert_eq!(
            evaluate_block_scaled::<1, 4, 16, NearestTiesAway, i16>(&empty[..], 0),
            Err(Error::EmptyInput)
        );
        assert_eq!(
            work::<1, 4>(0).unwrap(),
            PeriodicityWork {
                artifact_reads: 0,
                lag_pair_products: 0,
                lag_pair_reads: 0,
                maximum_harmonic_pair_products: 0,
            }
        );
        assert_eq!(
            work::<{ usize::MAX }, { usize::MAX }>(10).unwrap(),
            PeriodicityWork {
                artifact_reads: 20,
                lag_pair_products: 0,
                lag_pair_reads: 0,
                maximum_harmonic_pair_products: 0,
            }
        );

        // Harmonic lag exceeding `len` or `u8::MAX` returns `first_harmonic = None`.
        let short_wave = [0_i16, 10, 0, -10, 0, 10, 0, -10];
        assert_eq!(
            evaluate::<4, 6, i16>(&short_wave[..]).unwrap(),
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: Some(PeriodicityPeak {
                    lag: NonZeroU8::new(4).unwrap(),
                    strength_q30: oracle_q30(&short_wave, 4),
                }),
                first_local_maximum: None,
                first_harmonic: None,
                evaluated_lags: NonZeroU8::new(3).unwrap(),
                quality: Quality::Approximate,
            })
        );

        let full_len: std::vec::Vec<i16> = (0..256_i16)
            .map(|i| if i % 128 == 0 { 100 } else { 0 })
            .collect();
        assert_eq!(
            evaluate::<128, 128, i16>(&full_len[..]).unwrap(),
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: Some(PeriodicityPeak {
                    lag: NonZeroU8::new(128).unwrap(),
                    strength_q30: oracle_q30(&full_len, 128),
                }),
                first_local_maximum: None,
                first_harmonic: None,
                evaluated_lags: NonZeroU8::new(1).unwrap(),
                quality: Quality::Approximate,
            })
        );

        // Tie-breaking (lowest lag wins), strict local maximum (plateaus excluded), and
        // earlier smaller local maximum distinct from later global maximum via `PeakTracker`.
        let mut tracker = PeakTracker::new();
        tracker.push(NonZeroU8::new(1).unwrap(), 100);
        tracker.push(NonZeroU8::new(2).unwrap(), 200);
        tracker.push(NonZeroU8::new(3).unwrap(), 200); // plateau, not a strict local max
        tracker.push(NonZeroU8::new(4).unwrap(), 150);
        tracker.push(NonZeroU8::new(5).unwrap(), 300); // first strict local max
        tracker.push(NonZeroU8::new(6).unwrap(), 250);
        tracker.push(NonZeroU8::new(7).unwrap(), 500); // strongest positive (tie)
        tracker.push(NonZeroU8::new(8).unwrap(), 500); // equal tie keeps lag 7
        let tracked = tracker.finish(None, NonZeroU8::new(8).unwrap(), Quality::Approximate);
        assert_eq!(
            tracked.strongest_positive,
            Some(PeriodicityPeak {
                lag: NonZeroU8::new(7).unwrap(),
                strength_q30: 500,
            })
        );
        assert_eq!(
            tracked.first_local_maximum,
            Some(PeriodicityPeak {
                lag: NonZeroU8::new(5).unwrap(),
                strength_q30: 300,
            })
        );

        // Invalid configuration (`MIN == 0` or `MIN > MAX`) is rejected across evaluators.
        assert_eq!(
            evaluate::<0, 4, i16>(&alt[..]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            evaluate::<5, 4, i16>(&alt[..]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            evaluate_block_scaled::<0, 4, 16, NearestTiesAway, i16>(&alt[..], 10),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            evaluate_limb_with_artifact::<5, 4, i16, _>(
                LimbExact32::centered_window(&alt[..], 10).unwrap()
            ),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            evaluate_bounded_with_artifact::<0, 4, i16, _>(
                BoundedExact64::<6>::centered_window(&alt[..], 10).unwrap()
            ),
            Err(Error::InvalidConfiguration)
        );

        // `work` matches the exact sum across edge lengths and rejects invalid bounds.
        assert_eq!(work::<0, 4>(10), Err(Error::InvalidConfiguration));
        assert_eq!(work::<5, 4>(10), Err(Error::InvalidConfiguration));
        assert_eq!(work::<1, 4>(257), Err(Error::CapacityExceeded));
        let empty_w = work::<4, 8>(3).unwrap();
        assert_eq!(
            empty_w,
            PeriodicityWork {
                artifact_reads: 6,
                lag_pair_products: 0,
                lag_pair_reads: 0,
                maximum_harmonic_pair_products: 0,
            }
        );
        for &(min_p, max_p, len) in &[(1, 1, 2), (2, 10, 16), (3, 31, 128), (1, 255, 256)] {
            let expected: usize = (min_p..=max_p.min(len - 1)).map(|l| len - l).sum();
            let got = match (min_p, max_p) {
                (1, 1) => work::<1, 1>(len).unwrap(),
                (2, 10) => work::<2, 10>(len).unwrap(),
                (3, 31) => work::<3, 31>(len).unwrap(),
                _ => work::<1, 255>(len).unwrap(),
            };
            assert_eq!(got.artifact_reads, len * 2);
            assert_eq!(got.lag_pair_products, expected);
            assert_eq!(got.lag_pair_reads, expected * 2);
            assert_eq!(
                got.maximum_harmonic_pair_products,
                len.saturating_sub(min_p * 2)
            );
        }
    }

    #[test]
    fn personality_evaluators_match_exact_and_cover_32bit_and_error_paths() {
        let waveform = [0_i16, 7, 10, 7, 0, -7, -10, -7];
        let samples: std::vec::Vec<i16> = waveform.into_iter().cycle().take(32).collect();
        let exact = evaluate::<2, 12, i16>(&samples[..]).unwrap();

        let block_art =
            block_scaled_artifact::<16, NearestTiesAway, i16>(&samples[..], 10).unwrap();
        let block =
            evaluate_block_scaled::<2, 12, 16, NearestTiesAway, i16>(&samples[..], 10).unwrap();
        assert_eq!(block.artifact, block_art);
        assert_eq!(block.clone(), block);
        assert_eq!(block.maximum_lag_product_error.numerator, 0);
        assert_eq!(block.result, exact);

        let limb_win = LimbExact32::centered_window(&samples[..], 10).unwrap();
        let limb = evaluate_limb_with_artifact::<2, 12, i16, _>(limb_win).unwrap();
        assert_eq!(limb.result, exact);

        let bounded_win = BoundedExact64::<32>::centered_window(&samples[..], 10).unwrap();
        let bounded = evaluate_bounded_with_artifact::<2, 12, i16, _>(bounded_win).unwrap();
        assert_eq!(bounded.result, exact);

        // Shifted block-scaled evaluation (both `NearestTiesAway` and `TowardZero`) tracks peak,
        // harmonic, Q30 values, and max error bound verified against independent `i128` oracles.
        let big: std::vec::Vec<i32> = [
            0_i32, 70_000, 100_000, 70_000, 0, -70_000, -100_000, -70_000,
        ]
        .into_iter()
        .cycle()
        .take(32)
        .collect();
        let shifted_win =
            block_scaled_window::<8, NearestTiesAway, i32, _>(&big[..], 100_000).unwrap();
        let shifted =
            evaluate_block_scaled::<2, 12, 8, NearestTiesAway, i32>(&big[..], 100_000).unwrap();
        let expected_exp = shifted.artifact.energy().absolute_error.binary_exponent;
        let mut expected_max_num = 0_u32;
        let mut lag16_num = 0_u32;
        for lag in (2_u8..=12).chain(core::iter::once(16_u8)) {
            let corr = shifted_win
                .correlation(NonZeroU32::new(u32::from(lag)).unwrap())
                .unwrap();
            let bound = corr.centered_product.absolute_error;
            assert_eq!(bound.binary_exponent, expected_exp);
            if bound.numerator > expected_max_num {
                expected_max_num = bound.numerator;
            }
            if lag == 16 {
                lag16_num = bound.numerator;
            }
            let (exact_prod, _) = oracle_lag_product(&big, usize::from(lag));
            let repr = i128::from(corr.centered_product.significand)
                << corr.centered_product.binary_exponent;
            let err_abs = (exact_prod - repr).unsigned_abs();
            assert!(bound.binary_exponent >= 0);
            assert!(err_abs <= u128::from(bound.numerator) << bound.binary_exponent);
        }
        assert!(expected_max_num > lag16_num);
        assert_eq!(
            shifted.maximum_lag_product_error,
            BinaryErrorBound32 {
                numerator: expected_max_num,
                binary_exponent: expected_exp,
            }
        );
        let shift_bits = shifted.artifact.plan().binary_shift().get();
        let lag8_q30 = block_oracle_q30(&big, shift_bits, true, 8);
        let lag16_q30 = block_oracle_q30(&big, shift_bits, true, 16);
        assert!((i64::from(lag8_q30) - i64::from(oracle_q30(&big, 8))).abs() < (1 << 24));
        assert!((i64::from(lag16_q30) - i64::from(oracle_q30(&big, 16))).abs() < (1 << 24));
        assert_eq!(
            shifted.result,
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: Some(PeriodicityPeak {
                    lag: NonZeroU8::new(8).unwrap(),
                    strength_q30: lag8_q30,
                }),
                first_local_maximum: Some(PeriodicityPeak {
                    lag: NonZeroU8::new(8).unwrap(),
                    strength_q30: lag8_q30,
                }),
                first_harmonic: Some(HarmonicCorrelation {
                    lag: NonZeroU8::new(16).unwrap(),
                    correlation_q30: lag16_q30,
                }),
                evaluated_lags: NonZeroU8::new(11).unwrap(),
                quality: Quality::Approximate,
            })
        );

        let tz_eval =
            evaluate_block_scaled::<2, 12, 8, TowardZero, i32>(&big[..], 100_000).unwrap();
        let tz_shift = tz_eval.artifact.plan().binary_shift().get();
        let tz_lag8_q30 = block_oracle_q30(&big, tz_shift, false, 8);
        let tz_lag16_q30 = block_oracle_q30(&big, tz_shift, false, 16);
        assert!(tz_eval.maximum_lag_product_error.numerator > 0);
        assert_eq!(
            tz_eval.result,
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: Some(PeriodicityPeak {
                    lag: NonZeroU8::new(8).unwrap(),
                    strength_q30: tz_lag8_q30,
                }),
                first_local_maximum: Some(PeriodicityPeak {
                    lag: NonZeroU8::new(8).unwrap(),
                    strength_q30: tz_lag8_q30,
                }),
                first_harmonic: Some(HarmonicCorrelation {
                    lag: NonZeroU8::new(16).unwrap(),
                    correlation_q30: tz_lag16_q30,
                }),
                evaluated_lags: NonZeroU8::new(11).unwrap(),
                quality: Quality::Approximate,
            })
        );

        // Non-constant signals quantized to zero energy refuse `ZeroVariance` with `PrecisionBudgetExceeded`.
        assert_eq!(
            evaluate_block_scaled::<1, 2, 2, TowardZero, i16>(&[0_i16, 1, 0, 0][..], 1),
            Err(Error::PrecisionBudgetExceeded)
        );
        let coarse_plan = BlockScalePlan::<12>::new(1_000_000, 16).unwrap();
        let coarse_win = BlockScaled32::<12, NearestTiesAway>::centered_window_with_plan(
            &[0_i16, 1, 0, -1][..],
            1,
            coarse_plan,
        )
        .unwrap();
        assert_eq!(
            evaluate_block_scaled_with_artifact::<1, 2, 12, NearestTiesAway, i16, _>(coarse_win),
            Err(Error::PrecisionBudgetExceeded)
        );

        // 32-bit unsigned samples agree across limb, bounded, and independent `i128` oracle.
        let big_u32: std::vec::Vec<u32> = [100_u32, 200, 300, 200]
            .into_iter()
            .cycle()
            .take(16)
            .collect();
        let limb_u32 = evaluate_limb_with_artifact::<1, 6, u32, _>(
            LimbExact32::centered_window(&big_u32[..], 300).unwrap(),
        )
        .unwrap();
        let bnd_u32 = evaluate_bounded_with_artifact::<1, 6, u32, _>(
            BoundedExact64::<16>::centered_window(&big_u32[..], 300).unwrap(),
        )
        .unwrap();
        let expected_u32 = PeriodicityResult::Defined(PeriodicityFeatures {
            strongest_positive: Some(PeriodicityPeak {
                lag: NonZeroU8::new(4).unwrap(),
                strength_q30: oracle_q30(&big_u32, 4),
            }),
            first_local_maximum: Some(PeriodicityPeak {
                lag: NonZeroU8::new(4).unwrap(),
                strength_q30: oracle_q30(&big_u32, 4),
            }),
            first_harmonic: Some(HarmonicCorrelation {
                lag: NonZeroU8::new(8).unwrap(),
                correlation_q30: oracle_q30(&big_u32, 8),
            }),
            evaluated_lags: NonZeroU8::new(6).unwrap(),
            quality: Quality::Approximate,
        });
        assert_eq!(limb_u32.result, expected_u32);
        assert_eq!(bnd_u32.result, expected_u32);

        // Harmonic absent (`strongest == None` and `2 * peak >= len`) across all 3 personalities.
        let alt = [-5_i16, 5, -5, 5];
        assert!(matches!(
            evaluate_block_scaled::<1, 1, 16, NearestTiesAway, i16>(&alt[..], 5)
                .unwrap()
                .result,
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: None,
                first_harmonic: None,
                ..
            })
        ));
        assert!(matches!(
            evaluate_limb_with_artifact::<1, 1, i16, _>(
                LimbExact32::centered_window(&alt[..], 5).unwrap()
            )
            .unwrap()
            .result,
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: None,
                first_harmonic: None,
                ..
            })
        ));
        assert!(matches!(
            evaluate_bounded_with_artifact::<1, 1, i16, _>(
                BoundedExact64::<4>::centered_window(&alt[..], 5).unwrap()
            )
            .unwrap()
            .result,
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: None,
                first_harmonic: None,
                ..
            })
        ));

        let no_harm_sig = [0_i16, 10, 0, -10, 0, 10];
        assert!(matches!(
            evaluate_block_scaled::<4, 5, 16, NearestTiesAway, i16>(&no_harm_sig[..], 10)
                .unwrap()
                .result,
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: Some(_),
                first_harmonic: None,
                ..
            })
        ));
        assert!(matches!(
            evaluate_limb_with_artifact::<4, 5, i16, _>(
                LimbExact32::centered_window(&no_harm_sig[..], 10).unwrap()
            )
            .unwrap()
            .result,
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: Some(_),
                first_harmonic: None,
                ..
            })
        ));
        assert!(matches!(
            evaluate_bounded_with_artifact::<4, 5, i16, _>(
                BoundedExact64::<6>::centered_window(&no_harm_sig[..], 10).unwrap()
            )
            .unwrap()
            .result,
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: Some(_),
                first_harmonic: None,
                ..
            })
        ));

        // InsufficientSamples and ZeroVariance across all 4 evaluators.
        let one = [7_i16];
        let flat = [7_i16; 8];
        assert_eq!(
            evaluate::<2, 8, i16>(&one[..]),
            Ok(PeriodicityResult::InsufficientSamples)
        );
        assert_eq!(
            evaluate::<1, 8, i16>(&flat[..]),
            Ok(PeriodicityResult::ZeroVariance)
        );
        assert_eq!(
            evaluate_block_scaled::<2, 8, 16, NearestTiesAway, i16>(&one[..], 7)
                .unwrap()
                .result,
            PeriodicityResult::InsufficientSamples
        );
        assert_eq!(
            evaluate_block_scaled::<1, 8, 16, NearestTiesAway, i16>(&flat[..], 7)
                .unwrap()
                .result,
            PeriodicityResult::ZeroVariance
        );
        assert_eq!(
            evaluate_limb_with_artifact::<2, 8, i16, _>(
                LimbExact32::centered_window(&one[..], 7).unwrap()
            )
            .unwrap()
            .result,
            PeriodicityResult::InsufficientSamples
        );
        assert_eq!(
            evaluate_limb_with_artifact::<1, 8, i16, _>(
                LimbExact32::centered_window(&flat[..], 7).unwrap()
            )
            .unwrap()
            .result,
            PeriodicityResult::ZeroVariance
        );
        assert_eq!(
            evaluate_bounded_with_artifact::<2, 8, i16, _>(
                BoundedExact64::<8>::centered_window(&one[..], 7).unwrap()
            )
            .unwrap()
            .result,
            PeriodicityResult::InsufficientSamples
        );
        assert_eq!(
            evaluate_bounded_with_artifact::<1, 8, i16, _>(
                BoundedExact64::<8>::centered_window(&flat[..], 7).unwrap()
            )
            .unwrap()
            .result,
            PeriodicityResult::ZeroVariance
        );

        // Oversized (> 256) and false magnitude envelope are rejected across all entry points.
        let over = [0_i16; 257];
        assert_eq!(centered_artifact(&over[..]), Err(Error::CapacityExceeded));
        assert_eq!(
            block_scaled_artifact::<16, NearestTiesAway, i16>(&over[..], 0),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(
            block_scaled_window::<16, NearestTiesAway, i16, _>(&over[..], 0),
            Err(Error::CapacityExceeded)
        );
        let over_block =
            BlockScaled32::<16, NearestTiesAway>::centered_window(&over[..], 0).unwrap();
        assert_eq!(
            evaluate_block_scaled_with_artifact::<1, 2, 16, NearestTiesAway, i16, _>(over_block),
            Err(Error::CapacityExceeded)
        );
        let over_limb = LimbExact32::centered_window(&over[..], 0).unwrap();
        assert_eq!(
            evaluate_limb_with_artifact::<1, 2, i16, _>(over_limb),
            Err(Error::CapacityExceeded)
        );
        let over_bnd = BoundedExact64::<257>::centered_window(&over[..], 0).unwrap();
        assert_eq!(
            evaluate_bounded_with_artifact::<1, 2, i16, _>(over_bnd),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(
            evaluate_block_scaled::<1, 4, 12, NearestTiesAway, i16>(&[0_i16, 100, -100][..], 99),
            Err(Error::CapacityExceeded)
        );
        // Bounds are validated before scanning the sample view or magnitude envelope.
        assert_eq!(
            evaluate_block_scaled::<0, 4, 12, NearestTiesAway, i16>(&[0_i16, 100, -100][..], 99),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            evaluate_block_scaled::<5, 4, 12, NearestTiesAway, i16>(&[0_i16; 0][..], 0),
            Err(Error::InvalidConfiguration)
        );

        // Pass-3 `window.correlation` read failures propagate across all 3 personality evaluators.
        let fail_block = PassFailingView {
            data: &samples,
            fail_at_call: samples.len() * 2,
            calls: Cell::new(0),
        };
        let bw = block_scaled_window::<16, NearestTiesAway, i16, _>(&fail_block, 10).unwrap();
        assert_eq!(
            evaluate_block_scaled_with_artifact::<2, 4, 16, NearestTiesAway, i16, _>(bw),
            Err(Error::ViewContractViolation)
        );
        let fail_limb = PassFailingView {
            data: &samples,
            fail_at_call: samples.len() * 2,
            calls: Cell::new(0),
        };
        let lw = LimbExact32::centered_window(&fail_limb, 10).unwrap();
        assert_eq!(
            evaluate_limb_with_artifact::<2, 4, i16, _>(lw),
            Err(Error::ViewContractViolation)
        );
        let fail_bnd = PassFailingView {
            data: &samples,
            fail_at_call: samples.len() * 2,
            calls: Cell::new(0),
        };
        let qw = BoundedExact64::<32>::centered_window(&fail_bnd, 10).unwrap();
        assert_eq!(
            evaluate_bounded_with_artifact::<2, 4, i16, _>(qw),
            Err(Error::ViewContractViolation)
        );
    }

    #[test]
    fn bank_periodicity_cache_and_contract_errors_are_enforced() {
        let token = Internal::new();
        const {
            assert!(!NoPeriodicity::ENABLED);
            assert!(NoPeriodicity::MIN_PERIOD == 0 && NoPeriodicity::MAX_PERIOD == 0);
            assert!(Periodicity::<2, 6>::ENABLED);
            assert!(Periodicity::<2, 6>::MIN_PERIOD == 2 && Periodicity::<2, 6>::MAX_PERIOD == 6);
        }

        NoPeriodicity::empty(token);
        let samples = [0_i16, 10, 0, -10, 0, 10, 0, -10];
        let art = centered_artifact(&samples[..]).unwrap();
        NoPeriodicity::refresh(&mut (), &samples[..], art, 1, 8, token).unwrap();
        NoPeriodicity::refresh(&mut (), &[0_i32; 257][..], art, 2, 257, token).unwrap();
        assert_eq!(NoPeriodicity::read((), 1, 8, token), None);
        assert_eq!(NoPeriodicity::work(8, token), Ok(None));
        assert_eq!(NoPeriodicity::work(257, token), Ok(None));

        let mut cache = Periodicity::<2, 6>::empty(token);
        assert_eq!(Periodicity::<2, 6>::read(cache, 3, 8, token), None);
        Periodicity::<2, 6>::refresh(&mut cache, &samples[..], art, 3, 8, token).unwrap();
        assert_eq!(Periodicity::<2, 6>::read(cache, 2, 8, token), None);
        assert_eq!(Periodicity::<2, 6>::read(cache, 3, 7, token), None);
        assert_eq!(
            Periodicity::<2, 6>::read(cache, 3, 8, token)
                .unwrap()
                .age_samples,
            0
        );
        let fresh = Periodicity::<2, 6>::read(cache, 5, 10, token).unwrap();
        assert_eq!(
            fresh,
            Fresh {
                value: evaluate::<2, 6, i16>(&samples[..]).unwrap(),
                evaluated_at_revision: 3,
                evaluated_at_samples: 8,
                age_samples: 2,
            }
        );

        // Failing or stale-revision `Periodicity::refresh` preserves populated cache bit-identically.
        let before_err = cache;
        assert_eq!(
            Periodicity::<2, 6>::refresh(&mut cache, &samples[..], art, 2, 8, token),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(cache, before_err);
        assert_eq!(
            Periodicity::<2, 6>::refresh(&mut cache, &samples[..4], art, 4, 9, token),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(cache, before_err);
        assert_eq!(
            Periodicity::<2, 6>::refresh(&mut cache, &[0_i16; 257][..], art, 4, 257, token),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(cache, before_err);
        assert_eq!(
            Periodicity::<2, 6>::refresh(&mut cache, &[0_i32; 8][..], art, 4, 9, token),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(cache, before_err);
        let mut bad_cfg_cache = cache;
        assert_eq!(
            Periodicity::<0, 4>::refresh(&mut bad_cfg_cache, &samples[..], art, 4, 9, token),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(bad_cfg_cache, before_err);

        assert_eq!(
            Periodicity::<2, 6>::work(8, token),
            Ok(Some(work::<2, 6>(8).unwrap()))
        );
        assert_eq!(
            Periodicity::<0, 4>::work(8, token),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            Periodicity::<2, 6>::work(257, token),
            Err(Error::CapacityExceeded)
        );

        // Internal `evaluate_admitted_with_artifact` rejects length mismatch, forged energy/sum,
        // and cross-word worst case without overflow.
        assert_eq!(
            evaluate_admitted_with_artifact::<1, 4, i16>(&samples[..4], art),
            Err(Error::ViewContractViolation)
        );
        let tiny_art = centered_artifact(&[0_i16, 0, 0, 0, 0, 0, 0, 1][..]).unwrap();
        assert_eq!(
            evaluate_admitted_with_artifact::<1, 4, i16>(&[10_000_i16; 8][..], tiny_art),
            Err(Error::InvalidConfiguration)
        );
        let mut u16_extreme = [u16::MAX; 256];
        u16_extreme[255] = u16::MAX - 1;
        let u16_art = centered_artifact(&u16_extreme[..]).unwrap();
        assert_eq!(
            evaluate_admitted_with_artifact::<1, 1, i16>(&[i16::MIN; 256][..], u16_art),
            Err(Error::InvalidConfiguration)
        );

        // Failing `SampleView` reads report `ViewContractViolation` on pass 1, pass 2, left, right,
        // and harmonic revisit; invalid bounds fail before reading the view.
        let fail_p1 = PassFailingView {
            data: &samples,
            fail_at_call: 0,
            calls: Cell::new(0),
        };
        assert_eq!(
            evaluate::<0, 4, i16>(&fail_p1),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            centered_artifact(&fail_p1),
            Err(Error::ViewContractViolation)
        );
        let fail_p2 = PassFailingView {
            data: &samples,
            fail_at_call: samples.len(),
            calls: Cell::new(0),
        };
        assert_eq!(
            centered_artifact(&fail_p2),
            Err(Error::ViewContractViolation)
        );
        let fail_left = PassFailingView {
            data: &samples,
            fail_at_call: samples.len() * 2,
            calls: Cell::new(0),
        };
        let left_win = centered_window(&fail_left).unwrap();
        assert_eq!(
            evaluate_with_artifact::<1, 4, i16, _>(left_win),
            Err(Error::ViewContractViolation)
        );
        let fail_right = PassFailingView {
            data: &samples,
            fail_at_call: samples.len() * 2 + 1,
            calls: Cell::new(0),
        };
        let right_win = centered_window(&fail_right).unwrap();
        assert_eq!(
            evaluate_with_artifact::<1, 4, i16, _>(right_win),
            Err(Error::ViewContractViolation)
        );
        // For `evaluate_with_artifact::<2, 2, i16, _>` on a 12-sample period-2 wave, `centered_window`
        // uses 24 calls, lag 2 reads 10 pairs (20 calls), then harmonic lag 4 fails on call 44.
        let harm_wave = [10_i16, -10, 10, -10, 10, -10, 10, -10, 10, -10, 10, -10];
        let fail_harm = PassFailingView {
            data: &harm_wave,
            fail_at_call: 44,
            calls: Cell::new(0),
        };
        let harm_win = centered_window(&fail_harm).unwrap();
        assert_eq!(
            evaluate_with_artifact::<2, 2, i16, _>(harm_win),
            Err(Error::ViewContractViolation)
        );

        assert_eq!(require_correlation(None), Err(Error::InvalidConfiguration));

        // `CenteredArtifact::from_scalar_sums` agrees with `centered_artifact` and refuses overflow.
        let sum_sq: u64 = samples
            .iter()
            .map(|&s| (i64::from(s) * i64::from(s)) as u64)
            .sum();
        assert_eq!(
            CenteredArtifact::from_scalar_sums(
                NonZeroU32::new(art.samples()).unwrap(),
                art.sum(),
                sum_sq,
            ),
            Ok(art)
        );
        assert_eq!(
            CenteredArtifact::from_scalar_sums(NonZeroU32::MAX, i64::MIN, u64::MAX),
            Err(Error::Overflow)
        );
        assert_eq!(
            CenteredArtifact::from_scalar_sums(NonZeroU32::new(4).unwrap(), 100, 1),
            Err(Error::Overflow)
        );
        assert_eq!(
            CenteredArtifact::from_scalar_sums(NonZeroU32::new(1_000_000).unwrap(), 0, u64::MAX),
            Err(Error::Overflow)
        );
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_periodicity_evaluates_at_compile_time() {
        const SUMMARY: (u8, u8, u8, u64, bool) = {
            let samples = [
                0_i16, 7, 10, 7, 0, -7, -10, -7, 0, 7, 10, 7, 0, -7, -10, -7, 0, 7, 10, 7, 0, -7,
                -10, -7,
            ];
            let art = match centered_artifact(&samples) {
                Ok(a) => a,
                Err(_) => panic!(),
            };
            let win = match centered_window(&samples) {
                Ok(w) => w,
                Err(_) => panic!(),
            };
            let exact = match evaluate::<2, 10, i16>(&samples) {
                Ok(res) => res,
                Err(_) => panic!(),
            };
            let reused = match evaluate_with_artifact::<2, 10, i16, _>(win) {
                Ok(res) => res,
                Err(_) => panic!(),
            };
            let block_art = match block_scaled_artifact::<16, NearestTiesAway, i16>(&samples, 10) {
                Ok(a) => a,
                Err(_) => panic!(),
            };
            let block = match evaluate_block_scaled::<2, 10, 16, NearestTiesAway, i16>(&samples, 10)
            {
                Ok(eval) => eval,
                Err(_) => panic!(),
            };
            let limb_win = match LimbExact32::centered_window(&samples, 10) {
                Ok(w) => w,
                Err(_) => panic!(),
            };
            let limb = match evaluate_limb_with_artifact::<2, 10, i16, _>(limb_win) {
                Ok(eval) => eval.result,
                Err(_) => panic!(),
            };
            let bnd_win = match BoundedExact64::<24>::centered_window(&samples, 10) {
                Ok(w) => w,
                Err(_) => panic!(),
            };
            let bounded = match evaluate_bounded_with_artifact::<2, 10, i16, _>(bnd_win) {
                Ok(eval) => eval.result,
                Err(_) => panic!(),
            };

            let token = Internal::new();
            NoPeriodicity::empty(token);
            if NoPeriodicity::refresh(&mut (), &samples, art, 1, 24, token).is_err()
                || NoPeriodicity::read((), 1, 24, token).is_some()
                || !matches!(NoPeriodicity::work(24, token), Ok(None))
            {
                panic!();
            }
            let mut cache = Periodicity::<2, 10>::empty(token);
            if Periodicity::<2, 10>::refresh(&mut cache, &samples, art, 5, 24, token).is_err()
                || Periodicity::<2, 10>::work(24, token).is_err()
            {
                panic!();
            }
            let fresh = match Periodicity::<2, 10>::read(cache, 7, 30, token) {
                Some(f) => f,
                None => panic!(),
            };

            match (exact, reused, block.result, limb, bounded, fresh.value) {
                (
                    PeriodicityResult::Defined(e),
                    PeriodicityResult::Defined(r),
                    PeriodicityResult::Defined(b),
                    PeriodicityResult::Defined(l),
                    PeriodicityResult::Defined(d),
                    PeriodicityResult::Defined(c),
                ) => match (
                    e.strongest_positive,
                    e.first_local_maximum,
                    e.first_harmonic,
                    r.strongest_positive,
                    b.strongest_positive,
                    l.strongest_positive,
                    d.strongest_positive,
                    c.strongest_positive,
                ) {
                    (
                        Some(ep),
                        Some(el),
                        Some(eh),
                        Some(rp),
                        Some(bp),
                        Some(lp),
                        Some(dp),
                        Some(cp),
                    ) => (
                        ep.lag.get(),
                        eh.lag.get(),
                        e.evaluated_lags.get(),
                        fresh.age_samples,
                        block_art.samples().get() == 24
                            && win.artifact().samples() == 24
                            && ep.lag.get() == el.lag.get()
                            && ep.strength_q30 == rp.strength_q30
                            && ep.strength_q30 == bp.strength_q30
                            && ep.strength_q30 == lp.strength_q30
                            && ep.strength_q30 == dp.strength_q30
                            && ep.strength_q30 == cp.strength_q30,
                    ),
                    _ => panic!(),
                },
                _ => panic!(),
            }
        };
        assert_eq!(SUMMARY, (8, 16, 9, 6, true));
    }
}
