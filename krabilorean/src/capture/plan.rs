//! Capture-trigger thresholds planned from raw-sample and rational inputs.

use core::mem::size_of;
use core::num::{NonZeroU16, NonZeroU32};

use super::CaptureTriggerConfig;
use crate::Error;
use crate::online::{PositiveDeviation, TransientConfig};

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

#[cfg(test)]
mod tests {
    use super::CaptureThresholdPlan;
    use crate::Error;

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
}
