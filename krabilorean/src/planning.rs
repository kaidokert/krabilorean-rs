//! Const-friendly configuration and resource planning for adaptive profiles.

use core::mem::size_of;
use core::num::{NonZeroU32, NonZeroUsize};

use crate::Error;
use crate::histogram::bins_are_valid;
use crate::metadata::Complexity;
use crate::online::{
    EW_VARIANCE_MAX_ALPHA_SHIFT, HigherMomentWord, MAX_PROVEN_HIGHER_MOMENT_SAMPLES,
    PositiveDeviation, RetunePolicy, TRANSIENT_MAX_ALPHA_SHIFT,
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
    use super::{duration_samples, servo_adaptive_plan};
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
