//! Capture-trigger thresholds planned from raw-sample and rational inputs.

use core::mem::size_of;
use core::num::{NonZeroU16, NonZeroU32};

use super::CaptureTriggerConfig;
use crate::Error;
use crate::online::{
    Directional, PositiveDeviation, TransientConfig, TransientDirectionPolicy, TransientRulePolicy,
};

/// Rational and raw-sample capture thresholds for transient rule `T` (`standard_deviation_samples
/// = u32::MAX` disables the variance leg for up to 32-bit sample words).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CaptureThresholdPlan<T> {
    standard_deviation_samples: u32,
    ordinal_divergence_threshold_q16: u32,
    transient: TransientConfig<T>,
}

const _: () = assert!(
    size_of::<Option<CaptureThresholdPlan<PositiveDeviation>>>()
        == size_of::<CaptureThresholdPlan<PositiveDeviation>>()
);
const _: () = assert!(
    size_of::<CaptureThresholdPlan<Directional<crate::online::Rising>>>()
        == size_of::<CaptureThresholdPlan<PositiveDeviation>>()
);

/// Ordinal ratio `numerator / denominator` in `[0, 2]`, truncated to Q16; a positive ratio below
/// one LSB is rejected.
const fn ordinal_q16(numerator: u32, denominator: u32) -> Result<u32, Error> {
    if denominator == 0 || (numerator as u64) > (denominator as u64) * 2 {
        return Err(Error::InvalidConfiguration);
    }
    // `(u32::MAX << 16) < 2^48`, so the shift loses no bits.
    let ordinal = ((numerator as u64) << 16) / denominator as u64;
    if numerator > 0 && ordinal == 0 {
        return Err(Error::InvalidConfiguration);
    }
    Ok(ordinal as u32)
}

/// Surprise ratio `numerator / denominator` rounded nearest-ties-away to unsigned Q8.
const fn surprise_q8(numerator: u16, denominator: u16) -> Result<u16, Error> {
    if denominator == 0 || numerator == 0 {
        return Err(Error::InvalidConfiguration);
    }
    let surprise = (numerator as u32 * 256 + denominator as u32 / 2) / denominator as u32;
    if surprise > u16::MAX as u32 {
        return Err(Error::InvalidConfiguration);
    }
    Ok(surprise as u16)
}

impl CaptureThresholdPlan<PositiveDeviation> {
    /// Converts exact thresholds into [`CaptureTriggerConfig`] formats: `ordinal_numerator /
    /// ordinal_denominator` in `[0, 2]` truncates to Q16 (rejecting sub-LSB positive ratios), and
    /// `surprise_numerator / surprise_denominator` rounds nearest-ties-away to non-zero Q8.
    pub const fn new(
        standard_deviation_samples: u32,
        ordinal_numerator: u32,
        ordinal_denominator: u32,
        surprise_numerator: u16,
        surprise_denominator: u16,
        minimum_samples: u32,
    ) -> Result<Self, Error> {
        let ordinal = match ordinal_q16(ordinal_numerator, ordinal_denominator) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let surprise = match surprise_q8(surprise_numerator, surprise_denominator) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match TransientConfig::new(minimum_samples, surprise) {
            Ok(transient) => Ok(Self {
                standard_deviation_samples,
                ordinal_divergence_threshold_q16: ordinal,
                transient,
            }),
            Err(error) => Err(error),
        }
    }
}

impl<D: TransientDirectionPolicy> CaptureThresholdPlan<Directional<D>> {
    /// Converts exact thresholds as [`CaptureThresholdPlan::new`] does, for a [`Directional`]
    /// transient rule with `absolute_floor` in raw sample units (`<= 2^BITS - 1`, checked by
    /// [`CaptureTrigger::new`](super::CaptureTrigger::new) for the trigger's sample word).
    pub const fn directional(
        standard_deviation_samples: u32,
        ordinal_numerator: u32,
        ordinal_denominator: u32,
        surprise_numerator: u16,
        surprise_denominator: u16,
        minimum_samples: u32,
        absolute_floor: u32,
    ) -> Result<Self, Error> {
        let ordinal = match ordinal_q16(ordinal_numerator, ordinal_denominator) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let surprise = match surprise_q8(surprise_numerator, surprise_denominator) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match TransientConfig::directional(minimum_samples, surprise, absolute_floor) {
            Ok(transient) => Ok(Self {
                standard_deviation_samples,
                ordinal_divergence_threshold_q16: ordinal,
                transient,
            }),
            Err(error) => Err(error),
        }
    }
}

impl<T: TransientRulePolicy> CaptureThresholdPlan<T> {
    /// Standard-deviation threshold in raw sample units.
    pub const fn standard_deviation_samples(self) -> u32 {
        self.standard_deviation_samples
    }

    /// Resulting variance threshold in Q32 squared raw sample units.
    pub const fn variance_threshold_q32(self) -> u128 {
        let deviation = self.standard_deviation_samples as u64;
        // `(2^32 - 1)^2 < 2^64`, and the shift leaves the product below `2^96`.
        ((deviation * deviation) as u128) << 32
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

    /// Residual-surprise configuration, including the rule and any directional floor.
    pub const fn transient(self) -> TransientConfig<T> {
        self.transient
    }

    /// Builds the runtime trigger configuration using the validated values.
    pub const fn trigger_config(self) -> CaptureTriggerConfig<T> {
        CaptureTriggerConfig::new(
            self.variance_threshold_q32(),
            self.ordinal_divergence_threshold_q16,
            self.transient,
        )
    }
}

#[cfg(test)]
mod tests {
    use core::mem::size_of;

    use super::CaptureThresholdPlan;
    use crate::Error;
    use crate::arithmetic::NearestTiesAway;
    use crate::capture::CaptureTrigger;
    use crate::online::{
        Directional, Falling, PositiveDeviation, Rising, TransientDirection, TransientRule,
    };
    use crate::policy::Checked;

    #[test]
    fn threshold_plans_shift_widest_inputs_validate_bounds_and_build_config() {
        let widest =
            CaptureThresholdPlan::new(u32::from(u16::MAX), u32::MAX, u32::MAX, 1, 1, 2).unwrap();
        assert_eq!(widest.standard_deviation_samples(), u32::from(u16::MAX));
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
    fn widest_u32_deviation_fills_the_q32_variance_threshold() {
        let widest = CaptureThresholdPlan::new(u32::MAX, 1, 2, 1, 1, 2).unwrap();
        let squared = (u32::MAX as u128) * (u32::MAX as u128);
        assert_eq!(widest.standard_deviation_samples(), u32::MAX);
        assert_eq!(widest.variance_threshold_q32(), squared << 32);
        assert_eq!(
            widest.trigger_config().variance_threshold_q32(),
            squared << 32
        );
    }

    /// Counts the samples whose variance leg fires on full-scale alternation, with the ordinal
    /// leg at its largest threshold.
    fn variance_assertions<W: crate::sample::SampleWord + Copy>(
        standard_deviation_samples: u32,
        low: W,
        high: W,
    ) -> usize {
        let plan = CaptureThresholdPlan::new(standard_deviation_samples, 2, 1, 255, 1, 2).unwrap();
        let mut trigger =
            CaptureTrigger::<2, 3, 8, PositiveDeviation, NearestTiesAway, Checked, u32, W>::new(
                plan.trigger_config(),
            )
            .unwrap();
        (0..256)
            .filter(|index| {
                let sample = if index % 2 == 0 { low } else { high };
                trigger.update(sample).unwrap().reasons.elevated_variance
            })
            .count()
    }

    #[test]
    fn widest_deviation_disables_the_variance_leg_for_32_bit_words() {
        assert_eq!(variance_assertions(u32::MAX, i32::MIN, i32::MAX), 0);
        assert_eq!(variance_assertions(u32::MAX, u32::MIN, u32::MAX), 0);
        // The same signal fires the variance leg under a small threshold.
        assert!(variance_assertions(1, i32::MIN, i32::MAX) > 0);
        assert!(variance_assertions(1, u32::MIN, u32::MAX) > 0);
    }

    #[test]
    fn directional_plans_carry_their_rule_and_floor_into_the_trigger() {
        let rising =
            CaptureThresholdPlan::<Directional<Rising>>::directional(3, 1, 4, 5, 2, 8, 40).unwrap();
        assert_eq!(rising.variance_threshold_q32(), 9 << 32);
        assert_eq!(rising.ordinal_divergence_threshold_q16(), 1 << 14);
        assert_eq!(rising.surprise_multiplier_q8().get(), 640);
        assert_eq!(rising.minimum_samples().get(), 8);
        assert_eq!(rising.transient(), rising.trigger_config().transient());
        assert_eq!(
            rising.transient().rule(),
            TransientRule::Directional {
                direction: TransientDirection::Rising,
                absolute_floor: 40,
            }
        );

        let falling =
            CaptureThresholdPlan::<Directional<Falling>>::directional(3, 1, 4, 5, 2, 8, 7).unwrap();
        assert_eq!(
            falling.transient().rule(),
            TransientRule::Directional {
                direction: TransientDirection::Falling,
                absolute_floor: 7,
            }
        );
        assert_eq!(
            CaptureThresholdPlan::new(3, 1, 4, 5, 2, 8)
                .unwrap()
                .trigger_config()
                .transient()
                .rule(),
            TransientRule::PositiveDeviation
        );

        // The plan accepts any floor; the trigger checks it against its sample word.
        let wide_floor =
            CaptureThresholdPlan::<Directional<Rising>>::directional(3, 1, 4, 5, 2, 8, 1 << 16)
                .unwrap();
        assert_eq!(
            CaptureTrigger::<2, 3, 8, Directional<Rising>, NearestTiesAway, Checked, u32, i16>::new(
                wide_floor.trigger_config()
            )
            .err(),
            Some(Error::InvalidConfiguration)
        );
        assert!(
            CaptureTrigger::<2, 3, 8, Directional<Rising>, NearestTiesAway, Checked, u32, i32>::new(
                wide_floor.trigger_config()
            )
            .is_ok()
        );

        assert_eq!(
            CaptureThresholdPlan::<Directional<Rising>>::directional(3, 1, 0, 5, 2, 8, 40),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CaptureThresholdPlan::<Directional<Rising>>::directional(3, 1, 4, 0, 1, 8, 40),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CaptureThresholdPlan::<Directional<Falling>>::directional(3, 1, 4, 5, 2, 1, 40),
            Err(Error::InvalidConfiguration)
        );
    }

    #[test]
    fn plans_keep_their_niche_and_size_for_every_rule() {
        assert_eq!(
            size_of::<Option<CaptureThresholdPlan<PositiveDeviation>>>(),
            size_of::<CaptureThresholdPlan<PositiveDeviation>>()
        );
        assert_eq!(
            size_of::<Option<CaptureThresholdPlan<Directional<Falling>>>>(),
            size_of::<CaptureThresholdPlan<Directional<Falling>>>()
        );
        assert_eq!(
            size_of::<CaptureThresholdPlan<Directional<Rising>>>(),
            size_of::<CaptureThresholdPlan<PositiveDeviation>>()
        );
    }
}
