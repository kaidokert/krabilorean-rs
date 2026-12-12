//! Const-friendly configuration and resource planning for adaptive profiles.

use core::mem::size_of;
use core::num::{NonZeroU16, NonZeroU32, NonZeroUsize};

use crate::Error;
use crate::capture::CaptureTriggerConfig;
use crate::histogram::bins_are_valid;
use crate::metadata::Complexity;
use crate::online::{
    EW_VARIANCE_MAX_ALPHA_SHIFT, HigherMomentWord, MAX_PROVEN_HIGHER_MOMENT_SAMPLES,
    PositiveDeviation, RetunePolicy, TRANSIENT_MAX_ALPHA_SHIFT, TransientConfig,
};
use crate::profiles::ServoAdaptiveProfile;
use crate::sample::SignedWord;

/// Validates the compile-time dimensions shared by [`servo_adaptive_plan`] and adaptive descriptors.
pub(crate) const fn adaptive_dimensions_are_valid<
    const ALPHA_SHIFT: u32,
    const SHORT: usize,
    const LONG: usize,
    const LAGS: usize,
    const BINS: usize,
    const CENTROIDS: usize,
    P: RetunePolicy,
>() -> bool {
    const MAX_ALPHA_SHIFT: u32 = if EW_VARIANCE_MAX_ALPHA_SHIFT < TRANSIENT_MAX_ALPHA_SHIFT {
        EW_VARIANCE_MAX_ALPHA_SHIFT
    } else {
        TRANSIENT_MAX_ALPHA_SHIFT
    };
    ALPHA_SHIFT <= MAX_ALPHA_SHIFT
        && SHORT >= 2
        && SHORT <= LONG
        && (LONG as u64).saturating_sub(1) <= u32::MAX as u64
        && LAGS > 0
        && bins_are_valid::<BINS>()
        && CENTROIDS >= 3
        && P::VALID
}

/// Validated dimensions and target-specific storage of one adaptive profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdaptiveProfilePlan {
    /// Bytes in the concrete profile on the compiling target.
    pub state_bytes: NonZeroUsize,
    /// Maximum updates before cumulative fourth-moment state requires reset or rotation.
    pub maximum_updates_before_reset: NonZeroU32,
    /// Positive cumulative lags evaluated per update.
    pub lags: NonZeroUsize,
    /// Recent samples retained for ordinal drift.
    pub ordinal_samples: NonZeroUsize,
    /// Linear bins in one adaptive histogram epoch.
    pub histogram_bins: NonZeroUsize,
    /// Adaptive centroid capacity.
    pub centroids: NonZeroUsize,
    /// Worst-case update class across selected features.
    pub update: Complexity,
    /// Worst-case snapshot class across selected features.
    pub snapshot: Complexity,
}

const _: () = assert!(size_of::<Option<AdaptiveProfilePlan>>() == size_of::<AdaptiveProfilePlan>());

/// Validates a [`ServoAdaptiveProfile`] configuration over `S` and reports its storage/work plan.
pub const fn servo_adaptive_plan<
    const ALPHA_SHIFT: u32,
    const SHORT: usize,
    const LONG: usize,
    const LAGS: usize,
    const BINS: usize,
    const CENTROIDS: usize,
    O: crate::policy::OverflowPolicy,
    P: RetunePolicy,
    S: SignedWord + HigherMomentWord,
>() -> Result<AdaptiveProfilePlan, Error> {
    if !adaptive_dimensions_are_valid::<ALPHA_SHIFT, SHORT, LONG, LAGS, BINS, CENTROIDS, P>() {
        return Err(Error::InvalidConfiguration);
    }
    let state_bytes = core::mem::size_of::<
        ServoAdaptiveProfile<
            ALPHA_SHIFT,
            SHORT,
            LONG,
            LAGS,
            BINS,
            CENTROIDS,
            PositiveDeviation,
            O,
            P,
            S,
        >,
    >();
    Ok(AdaptiveProfilePlan {
        // Validated non-zero dimensions and non-empty concrete state above.
        state_bytes: NonZeroUsize::MIN.saturating_add(state_bytes - 1),
        maximum_updates_before_reset: NonZeroU32::MIN
            .saturating_add(MAX_PROVEN_HIGHER_MOMENT_SAMPLES - 1),
        lags: NonZeroUsize::MIN.saturating_add(LAGS - 1),
        ordinal_samples: NonZeroUsize::MIN.saturating_add(LONG - 1),
        histogram_bins: NonZeroUsize::MIN.saturating_add(BINS - 1),
        centroids: NonZeroUsize::MIN.saturating_add(CENTROIDS - 1),
        update: Complexity::LinearInCapacity,
        snapshot: Complexity::LinearInCapacity,
    })
}

/// Rational and raw-sample inputs with their fixed-point capture thresholds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CaptureThresholdPlan {
    standard_deviation_samples: u16,
    variance_threshold_q32: u64,
    ordinal_divergence_threshold_q16: u32,
    transient: TransientConfig<PositiveDeviation>,
}

const _: () =
    assert!(size_of::<Option<CaptureThresholdPlan>>() == size_of::<CaptureThresholdPlan>());

impl CaptureThresholdPlan {
    /// Converts exact thresholds into [`CaptureTriggerConfig`] formats: `ordinal_numerator /
    /// ordinal_denominator` in `[0, 2]` truncates to Q16 (rejecting sub-LSB positive ratios), and
    /// `surprise_numerator / surprise_denominator` rounds nearest-ties-away to non-zero Q8.
    pub const fn new(
        standard_deviation_samples: u16,
        ordinal_numerator: u32,
        ordinal_denominator: u32,
        surprise_numerator: u16,
        surprise_denominator: u16,
        minimum_samples: u32,
    ) -> Result<Self, Error> {
        if ordinal_denominator == 0
            || (ordinal_numerator as u64) > (ordinal_denominator as u64) * 2
            || surprise_denominator == 0
            || surprise_numerator == 0
        {
            return Err(Error::InvalidConfiguration);
        }
        let deviation = standard_deviation_samples as u64;
        // Neither shift loses bits: `u16::MAX^2 < 2^32` and `(u32::MAX << 16) < 2^48`.
        let variance_threshold_q32 = (deviation * deviation) << 32;
        let ordinal = ((ordinal_numerator as u64) << 16) / ordinal_denominator as u64;
        if ordinal_numerator > 0 && ordinal == 0 {
            return Err(Error::InvalidConfiguration);
        }
        let surprise = (surprise_numerator as u32 * 256 + surprise_denominator as u32 / 2)
            / surprise_denominator as u32;
        if surprise > u16::MAX as u32 {
            return Err(Error::InvalidConfiguration);
        }
        let transient = match TransientConfig::new(minimum_samples, surprise as u16) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        Ok(Self {
            standard_deviation_samples,
            variance_threshold_q32,
            ordinal_divergence_threshold_q16: ordinal as u32,
            transient,
        })
    }

    /// Standard-deviation threshold in raw sample units.
    pub const fn standard_deviation_samples(self) -> u16 {
        self.standard_deviation_samples
    }

    /// Resulting variance threshold in Q32 squared raw sample units.
    pub const fn variance_threshold_q32(self) -> u64 {
        self.variance_threshold_q32
    }

    /// Absolute ordinal-balance divergence threshold in Q16.
    pub const fn ordinal_divergence_threshold_q16(self) -> u32 {
        self.ordinal_divergence_threshold_q16
    }

    /// Residual surprise multiplier in unsigned Q8.
    pub const fn surprise_multiplier_q8(self) -> NonZeroU16 {
        self.transient.surprise_multiplier_q8()
    }

    /// Minimum observations before residual surprise may assert.
    pub const fn minimum_samples(self) -> NonZeroU32 {
        self.transient.minimum_samples()
    }

    /// Builds the runtime trigger configuration using the validated values.
    pub const fn trigger_config(self) -> CaptureTriggerConfig<PositiveDeviation> {
        CaptureTriggerConfig::new(
            self.variance_threshold_q32 as u128,
            self.ordinal_divergence_threshold_q16,
            self.transient,
        )
    }
}

/// Converts a positive duration (ms) and sample rate (Hz) to a ceiling sample count.
pub const fn duration_samples(duration_ms: u32, sample_rate_hz: u32) -> Result<NonZeroU32, Error> {
    if duration_ms == 0 || sample_rate_hz == 0 {
        return Err(Error::InvalidConfiguration);
    }
    // `(u32::MAX as u64)^2 + 999 < u64::MAX`, so the ceiling division cannot overflow `u64`.
    let samples = ((duration_ms as u64) * (sample_rate_hz as u64)).div_ceil(1000);
    if samples > u32::MAX as u64 {
        return Err(Error::Overflow);
    }
    // Both inputs are positive, so `1 <= samples <= u32::MAX`.
    Ok(NonZeroU32::MIN.saturating_add(samples as u32 - 1))
}

#[cfg(test)]
mod tests {
    use super::{CaptureThresholdPlan, duration_samples, servo_adaptive_plan};
    use crate::Error;
    use crate::metadata::Complexity;
    use crate::online::{ExpandOnly, HysteresisMargin};
    use crate::policy::Checked;

    #[test]
    fn servo_adaptive_plan_validates_dimensions_and_reports_layout() {
        let plan = servo_adaptive_plan::<3, 4, 8, 2, 4, 4, Checked, ExpandOnly, i16>().unwrap();
        assert!(plan.state_bytes.get() > 0);
        assert_eq!(plan.lags.get(), 2);
        assert_eq!(plan.ordinal_samples.get(), 8);
        assert_eq!(plan.histogram_bins.get(), 4);
        assert_eq!(plan.centroids.get(), 4);
        assert_eq!(plan.update, Complexity::LinearInCapacity);
        assert_eq!(plan.snapshot, Complexity::LinearInCapacity);

        assert_eq!(
            servo_adaptive_plan::<63, 4, 8, 2, 4, 4, Checked, ExpandOnly, i16>(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            servo_adaptive_plan::<3, 1, 8, 2, 4, 4, Checked, ExpandOnly, i16>(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            servo_adaptive_plan::<3, 9, 8, 2, 4, 4, Checked, ExpandOnly, i16>(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            servo_adaptive_plan::<3, 4, 8, 0, 4, 4, Checked, ExpandOnly, i16>(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            servo_adaptive_plan::<3, 4, 8, 2, 0, 4, Checked, ExpandOnly, i16>(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            servo_adaptive_plan::<3, 4, 8, 2, 4, 2, Checked, ExpandOnly, i16>(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            servo_adaptive_plan::<3, 4, 8, 2, 4, 4, Checked, HysteresisMargin<50, 10>, i16>(),
            Err(Error::InvalidConfiguration)
        );
    }

    #[test]
    fn threshold_plans_shift_widest_inputs_validate_bounds_and_build_config() {
        let widest = CaptureThresholdPlan::new(u16::MAX, u32::MAX, u32::MAX, 1, 1, 2).unwrap();
        assert_eq!(widest.standard_deviation_samples(), u16::MAX);
        assert_eq!(widest.variance_threshold_q32(), 0xFFFE_0001 << 32);
        assert_eq!(widest.ordinal_divergence_threshold_q16(), 1 << 16);
        assert_eq!(widest.surprise_multiplier_q8().get(), 256);
        assert_eq!(widest.minimum_samples().get(), 2);

        let full_reversal = CaptureThresholdPlan::new(0, 2, 1, 1, 512, 4).unwrap();
        assert_eq!(full_reversal.ordinal_divergence_threshold_q16(), 2 << 16);
        assert_eq!(full_reversal.surprise_multiplier_q8().get(), 1);
        assert_eq!(full_reversal.trigger_config().variance_threshold_q32(), 0);

        let zero_ordinal = CaptureThresholdPlan::new(1, 0, 1, 3, 2, 2).unwrap();
        assert_eq!(zero_ordinal.ordinal_divergence_threshold_q16(), 0);
        assert_eq!(zero_ordinal.surprise_multiplier_q8().get(), 384);

        let below_one = CaptureThresholdPlan::new(1, u32::MAX - 1, u32::MAX, 1, 1, 2).unwrap();
        assert_eq!(below_one.variance_threshold_q32(), 1 << 32);
        assert_eq!(below_one.ordinal_divergence_threshold_q16(), 65_535);
        assert_eq!(
            below_one
                .trigger_config()
                .ordinal_divergence_threshold_q16(),
            65_535
        );

        assert_eq!(
            CaptureThresholdPlan::new(1, 0, 0, 1, 1, 2),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CaptureThresholdPlan::new(1, 3, 1, 1, 1, 2),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CaptureThresholdPlan::new(1, 1, 100_000, 1, 1, 2),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CaptureThresholdPlan::new(1, 1, 2, 1, 0, 2),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CaptureThresholdPlan::new(1, 1, 2, 0, 1, 2),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CaptureThresholdPlan::new(1, 1, 2, 1, 1, 1),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CaptureThresholdPlan::new(1, 1, 2, 1, 513, 2),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CaptureThresholdPlan::new(1, 1, 2, 256, 1, 2),
            Err(Error::InvalidConfiguration)
        );
    }

    #[test]
    fn duration_samples_rounds_up_and_rejects_invalid_or_overflowing_inputs() {
        assert_eq!(duration_samples(1, 1).unwrap().get(), 1);
        assert_eq!(duration_samples(1000, 250).unwrap().get(), 250);
        assert_eq!(duration_samples(1001, 1).unwrap().get(), 2);
        assert_eq!(duration_samples(60_000, 100_000).unwrap().get(), 6_000_000);
        assert_eq!(duration_samples(u32::MAX, 1).unwrap().get(), 4_294_968);
        assert_eq!(duration_samples(0, 100), Err(Error::InvalidConfiguration));
        assert_eq!(duration_samples(100, 0), Err(Error::InvalidConfiguration));
        assert_eq!(duration_samples(u32::MAX, 1001), Err(Error::Overflow));
    }
}
