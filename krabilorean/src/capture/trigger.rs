//! Bounded capture-trigger decisions combining EW central variance, EW residual surprise, and ordinal drift.

use core::num::NonZeroU128;

use crate::arithmetic::{RoundingPolicy, SignedRatio, divide_u128};
use crate::online::{
    EwVariance, OrdinalDrift, TransientConfig, TransientIndicator, TransientRulePolicy,
};
use crate::policy::{CounterWord, OverflowPolicy};
use crate::sample::SampleWord;
use crate::{Error, Quality};

/// Runtime strict thresholds for [`CaptureTrigger`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CaptureTriggerConfig<T> {
    variance_threshold_q32: u128,
    ordinal_divergence_threshold_q16: u32,
    transient: TransientConfig<T>,
}

const _: () = assert!(
    core::mem::size_of::<Option<CaptureTriggerConfig<crate::online::PositiveDeviation>>>()
        == core::mem::size_of::<CaptureTriggerConfig<crate::online::PositiveDeviation>>()
);

impl<T: TransientRulePolicy> CaptureTriggerConfig<T> {
    /// Creates strict capture thresholds (`0` triggers whenever Q32 variance or truncated-Q16 ordinal distance is non-zero).
    pub const fn new(
        variance_threshold_q32: u128,
        ordinal_divergence_threshold_q16: u32,
        transient: TransientConfig<T>,
    ) -> Self {
        Self {
            variance_threshold_q32,
            ordinal_divergence_threshold_q16,
            transient,
        }
    }

    /// Returns the strict EW central-variance threshold in Q32 squared raw [`SampleWord`] units (`+ 2 *` [`SampleWord::FRACTIONAL_BITS`] in squared sample units).
    pub const fn variance_threshold_q32(self) -> u128 {
        self.variance_threshold_q32
    }

    /// Returns the strict threshold on truncated unsigned Q16 `|short - long|` ordinal-balance distance.
    pub const fn ordinal_divergence_threshold_q16(self) -> u32 {
        self.ordinal_divergence_threshold_q16
    }

    /// Returns the residual-surprise configuration.
    pub const fn transient(self) -> TransientConfig<T> {
        self.transient
    }
}

/// Individual reason flags asserted on one accepted [`CaptureTrigger::update`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CaptureReasons {
    /// EW central variance strictly exceeded [`CaptureTriggerConfig::variance_threshold_q32`].
    pub elevated_variance: bool,
    /// Residual-surprise detector asserted `active`.
    pub transient: bool,
    /// Truncated unsigned Q16 `|short - long|` ordinal-balance distance strictly exceeded [`CaptureTriggerConfig::ordinal_divergence_threshold_q16`].
    pub ordinal_drift: bool,
}

/// Trigger decision returned for one accepted sample.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CaptureDecision<C> {
    /// `true` when any field of [`Self::reasons`] is asserted.
    pub triggered: bool,
    /// Per-detector trigger flags.
    pub reasons: CaptureReasons,
    /// Cumulative false-to-true aggregate episode count.
    pub events: C,
    /// `true` when both this sample and the immediately preceding sample triggered.
    pub continuing: bool,
    /// Combined approximation and counter-saturation quality.
    pub quality: Quality,
}

const _: () = assert!(
    core::mem::size_of::<Option<CaptureDecision<u8>>>()
        == core::mem::size_of::<CaptureDecision<u8>>()
        && core::mem::size_of::<Option<CaptureDecision<u16>>>()
            == core::mem::size_of::<CaptureDecision<u16>>()
        && core::mem::size_of::<Option<CaptureDecision<u32>>>()
            == core::mem::size_of::<CaptureDecision<u32>>()
        && core::mem::size_of::<Option<CaptureDecision<u64>>>()
            == core::mem::size_of::<CaptureDecision<u64>>()
        && core::mem::size_of::<Result<CaptureDecision<u32>, Error>>()
            == core::mem::size_of::<CaptureDecision<u32>>()
);

/// Current [`CaptureTrigger`] state and latest decision.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CaptureTriggerSnapshot<C, T> {
    /// Latest accepted sample decision, or `None` before the first sample.
    pub latest: Option<CaptureDecision<C>>,
    /// Total accepted sample count.
    pub samples: C,
    /// Active runtime configuration.
    pub config: CaptureTriggerConfig<T>,
}

const _: () = assert!(
    core::mem::size_of::<Option<CaptureTriggerSnapshot<u8, crate::online::PositiveDeviation>>>()
        == core::mem::size_of::<CaptureTriggerSnapshot<u8, crate::online::PositiveDeviation>>()
        && core::mem::size_of::<
            Option<CaptureTriggerSnapshot<u16, crate::online::PositiveDeviation>>,
        >() == core::mem::size_of::<CaptureTriggerSnapshot<u16, crate::online::PositiveDeviation>>(
        )
        && core::mem::size_of::<
            Option<CaptureTriggerSnapshot<u32, crate::online::PositiveDeviation>>,
        >() == core::mem::size_of::<CaptureTriggerSnapshot<u32, crate::online::PositiveDeviation>>(
        )
        && core::mem::size_of::<
            Option<CaptureTriggerSnapshot<u64, crate::online::PositiveDeviation>>,
        >() == core::mem::size_of::<CaptureTriggerSnapshot<u64, crate::online::PositiveDeviation>>(
        )
);

/// Composite trigger combining Q16 [`EwVariance`], Q16 [`TransientIndicator`], and [`OrdinalDrift`] (`O(LONG)` storage).
///
/// ```
/// use krabilorean::arithmetic::NearestTiesAway;
/// use krabilorean::capture::{CaptureTrigger, CaptureTriggerConfig};
/// use krabilorean::online::TransientConfig;
/// use krabilorean::policy::Checked;
///
/// let cfg = CaptureTriggerConfig::new(1 << 32, 16_384, TransientConfig::new(3, 512)?);
/// let mut trigger = CaptureTrigger::<2, 3, 8, _, NearestTiesAway, Checked, u32, i16>::new(cfg)?;
/// for x in [0_i16, 0, 0, 50] {
///     trigger.update(x)?;
/// }
/// assert!(trigger.snapshot().latest.expect("decided").triggered);
/// # Ok::<(), krabilorean::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CaptureTrigger<
    const ALPHA_SHIFT: u32,
    const SHORT: usize,
    const LONG: usize,
    T,
    R,
    O,
    C,
    W,
> {
    // The transient configuration lives only in `transient`; `config()` reassembles the whole.
    variance_threshold_q32: u128,
    ordinal_divergence_threshold_q16: u32,
    variance: EwVariance<ALPHA_SHIFT, 16, R, O, C, W>,
    transient: TransientIndicator<ALPHA_SHIFT, 16, T, R, O, C, W>,
    ordinal: OrdinalDrift<SHORT, LONG, O, C, W>,
    // The sample count lives in `variance`, and the episode count and whether the last sample
    // triggered live in `latest`.
    latest: Option<CaptureDecision<C>>,
}

/// Static descriptors and runtime thresholds of [`CaptureTrigger`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CaptureTriggerDescriptor {
    /// Configured residual-surprise detector descriptor.
    pub transient: crate::metadata::TransientDescriptor,
    /// EW central-variance descriptor compared against [`Self::variance_threshold_q32`].
    pub variance: crate::metadata::Descriptor,
    /// Long-horizon ordinal-balance descriptor.
    pub ordinal_drift: crate::metadata::Descriptor,
    /// EW shift shared by variance and transient detectors.
    pub alpha_shift: u32,
    /// Short ordinal horizon (`SHORT`).
    pub short_ordinal_samples: usize,
    /// Long ordinal horizon (`LONG`).
    pub long_ordinal_samples: usize,
    /// Strict variance threshold in Q32 squared raw sample units.
    pub variance_threshold_q32: u128,
    /// Strict truncated-Q16 `|short - long|` ordinal-balance threshold.
    pub ordinal_divergence_threshold_q16: u32,
}

impl<
    const A: u32,
    const S: usize,
    const L: usize,
    T: TransientRulePolicy,
    R,
    O,
    C: CounterWord,
    W: SampleWord,
> CaptureTrigger<A, S, L, T, R, O, C, W>
{
    /// Creates an empty trigger (`A <= 62` and `2 <= S < L`, checked at compile time), or
    /// [`Error::InvalidConfiguration`] if `config.transient()` is invalid for `C` and `W`.
    pub const fn new(config: CaptureTriggerConfig<T>) -> Result<Self, Error> {
        const { assert!(S < L, "CaptureTrigger needs SHORT < LONG") };
        let variance = EwVariance::new();
        let transient = match TransientIndicator::new(config.transient) {
            Ok(transient) => transient,
            Err(error) => return Err(error),
        };
        let ordinal = OrdinalDrift::new();
        Ok(Self {
            variance_threshold_q32: config.variance_threshold_q32,
            ordinal_divergence_threshold_q16: config.ordinal_divergence_threshold_q16,
            variance,
            transient,
            ordinal,
            latest: None,
        })
    }

    /// Returns the latest decision, sample count, and active configuration.
    pub const fn snapshot(&self) -> CaptureTriggerSnapshot<C, T>
    where
        C: Copy,
    {
        CaptureTriggerSnapshot {
            latest: self.latest,
            samples: self.variance.samples(),
            config: self.config(),
        }
    }

    /// Returns the active configuration.
    pub const fn config(&self) -> CaptureTriggerConfig<T> {
        CaptureTriggerConfig {
            variance_threshold_q32: self.variance_threshold_q32,
            ordinal_divergence_threshold_q16: self.ordinal_divergence_threshold_q16,
            transient: self.transient.config(),
        }
    }

    /// Returns the semantic descriptor for this trigger's word, counter, and thresholds.
    pub const fn descriptor(&self) -> CaptureTriggerDescriptor
    where
        O: OverflowPolicy,
    {
        CaptureTriggerDescriptor {
            transient: self.transient.descriptor(),
            variance: self.variance.descriptor(),
            ordinal_drift: crate::metadata::adaptive_ordinal_drift::<C>(L),
            alpha_shift: A,
            short_ordinal_samples: S,
            long_ordinal_samples: L,
            variance_threshold_q32: self.variance_threshold_q32,
            ordinal_divergence_threshold_q16: self.ordinal_divergence_threshold_q16,
        }
    }

    /// Clears component histories and episode counters while preserving configuration.
    pub const fn reset(&mut self) {
        self.variance.reset();
        self.transient.reset();
        self.ordinal.reset();
        self.latest = None;
    }
}

/// Truncated unsigned Q16 `|left - right|` for ordinal balances (`|numerator| <= denominator < 2^32`, so `|left - right| <= 2` fits `u32` in Q16).
const fn ordinal_balance_distance_q16(
    left: Option<SignedRatio>,
    right: Option<SignedRatio>,
) -> Option<u32> {
    let (Some(left), Some(right)) = (left, right) else {
        return None;
    };
    let numerator = (left.numerator as i128) * (right.denominator.get() as i128)
        - (right.numerator as i128) * (left.denominator.get() as i128);
    let denominator = NonZeroU128::MIN
        .saturating_add((left.denominator.get() as u128) * (right.denominator.get() as u128) - 1);
    let (q16, _) = divide_u128(numerator.unsigned_abs() << 16, denominator);
    Some(q16 as u32)
}

c0nst::c0nst! {
    impl<
        const A: u32,
        const S: usize,
        const L: usize,
        T: TransientRulePolicy,
        R: RoundingPolicy,
        O: OverflowPolicy,
        C: CounterWord,
        W: SampleWord,
    > CaptureTrigger<A, S, L, T, R, O, C, W>
    {
        /// Accepts `sample` across all three detectors transactionally in `O(LONG)` work and returns the [`CaptureDecision`].
        #[allow(clippy::question_mark)]
        pub c0nst fn update(&mut self, sample: W) -> Result<CaptureDecision<C>, Error>
        where
            R: [c0nst] RoundingPolicy,
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            W: [c0nst] SampleWord,
        {
            let mut next = *self;
            let variance = match next.variance.prepare(sample) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            let variance_q = variance.variance_q;
            let variance_quality = variance.quality;
            next.variance.commit(variance);

            let transient = match next.transient.prepare(sample) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            let transient_active = transient.active;
            let transient_quality = transient.quality;
            next.transient.commit(transient);

            match next.ordinal.update(sample) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
            let (active, events) = match next.latest {
                Some(latest) => (latest.triggered, latest.events),
                None => (false, C::ZERO),
            };

            let ordinal = next.ordinal.snapshot();
            let ordinal_drift = match ordinal_balance_distance_q16(
                ordinal.short.balance,
                ordinal.long.balance,
            ) {
                Some(distance) => distance > next.ordinal_divergence_threshold_q16,
                None => false,
            };
            let reasons = CaptureReasons {
                elevated_variance: variance_q > next.variance_threshold_q32,
                transient: transient_active,
                ordinal_drift,
            };
            let triggered =
                reasons.elevated_variance || reasons.transient || reasons.ordinal_drift;
            let continuing = triggered && active;
            let (events, saturated) = if triggered && !active {
                match C::add::<O>(events, C::ONE) {
                    Ok(next_events) => (next_events.value, next_events.saturated),
                    Err(error) => return Err(error),
                }
            } else {
                (events, false)
            };
            let decision = CaptureDecision {
                triggered,
                reasons,
                events,
                continuing,
                quality: variance_quality
                    .combine(transient_quality)
                    .combine(ordinal.quality)
                    .combine(Quality::from_flags(false, saturated)),
            };
            next.latest = Some(decision);
            *self = next;
            Ok(decision)
        }
    }
}

#[cfg(test)]
mod tests {
    use core::mem::size_of;
    use core::num::NonZeroU32;
    use std::vec::Vec;

    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};

    use super::*;
    use crate::arithmetic::NearestTiesAway;
    use crate::online::{Directional, Either, PositiveDeviation, Rising};
    use crate::policy::{Checked, Saturating};

    type Trigger<T, O, C> = CaptureTrigger<2, 3, 8, T, NearestTiesAway, O, C, i16>;

    fn ratio(numerator: i64, denominator: u32) -> Option<SignedRatio> {
        Some(SignedRatio {
            numerator,
            denominator: NonZeroU32::new(denominator).unwrap(),
        })
    }

    fn quiet() -> CaptureTriggerConfig<PositiveDeviation> {
        let transient = TransientConfig::new(3, u16::MAX).unwrap();
        CaptureTriggerConfig::new(u128::MAX, u32::MAX, transient)
    }

    #[test]
    fn ordinal_balance_distances_are_exact_at_extremes_and_none() {
        assert_eq!(ordinal_balance_distance_q16(None, ratio(0, 1)), None);
        assert_eq!(ordinal_balance_distance_q16(ratio(0, 1), None), None);
        assert_eq!(
            ordinal_balance_distance_q16(ratio(1, 1), ratio(1, 1)),
            Some(0)
        );
        assert_eq!(
            ordinal_balance_distance_q16(ratio(1, 1), ratio(-1, 1)),
            Some(2 << 16)
        );
        assert_eq!(
            ordinal_balance_distance_q16(
                ratio(i64::from(u32::MAX), u32::MAX),
                ratio(-i64::from(u32::MAX), u32::MAX)
            ),
            Some(2 << 16)
        );
        assert_eq!(
            ordinal_balance_distance_q16(ratio(1, 3), ratio(-1, 6)),
            Some(32_768)
        );
    }

    #[test]
    fn each_reason_episode_continuing_and_reset_work_independently() {
        let t_cfg = TransientConfig::<Directional<Either>>::directional(3, 512, 0).unwrap();

        let var_cfg = CaptureTriggerConfig::new(100, u32::MAX, quiet().transient());
        assert_eq!(var_cfg.variance_threshold_q32(), 100);
        assert_eq!(var_cfg.ordinal_divergence_threshold_q16(), u32::MAX);
        assert_eq!(var_cfg.transient(), quiet().transient());
        let mut var_trig = Trigger::<_, Checked, u32>::new(var_cfg).unwrap();
        assert_eq!(var_trig.descriptor().short_ordinal_samples, 3);
        assert_eq!(var_trig.descriptor().long_ordinal_samples, 8);
        assert_eq!(var_trig.snapshot().latest, None);
        assert!(!var_trig.update(0).unwrap().triggered);
        let d1 = var_trig.update(50).unwrap();
        assert!(d1.triggered && d1.reasons.elevated_variance && !d1.continuing && d1.events == 1);
        let d2 = var_trig.update(50).unwrap();
        assert!(d2.triggered && d2.continuing && d2.events == 1);

        let trans_cfg = CaptureTriggerConfig::new(u128::MAX, u32::MAX, t_cfg);
        let mut trans_trig = Trigger::<_, Checked, u32>::new(trans_cfg).unwrap();
        assert!(!trans_trig.update(0).unwrap().triggered);
        assert!(!trans_trig.update(0).unwrap().triggered);
        let dt = trans_trig.update(40).unwrap();
        assert!(dt.triggered && dt.reasons.transient && !dt.reasons.elevated_variance);

        let ord_cfg = CaptureTriggerConfig::new(u128::MAX, 16_384, quiet().transient());
        let mut ord_trig = Trigger::<_, Checked, u32>::new(ord_cfg).unwrap();
        for x in [50_i16, 40, 30, 20, 10, 0, 10, 20] {
            ord_trig.update(x).unwrap();
        }
        let d_ord = ord_trig.snapshot().latest.unwrap();
        assert!(d_ord.triggered && d_ord.reasons.ordinal_drift && !d_ord.reasons.transient);

        ord_trig.reset();
        assert_eq!(ord_trig.snapshot().samples, 0);
        assert_eq!(ord_trig.snapshot().latest, None);
    }

    #[test]
    fn the_configuration_is_stored_once_and_read_back_whole() {
        let config = CaptureTriggerConfig::new(
            7,
            9,
            TransientConfig::<Directional<Rising>>::directional(3, 512, 4).unwrap(),
        );
        let trigger = Trigger::<_, Checked, u32>::new(config).unwrap();
        assert_eq!(trigger.config(), config);
        assert_eq!(trigger.snapshot().config, config);
    }

    #[test]
    fn the_descriptor_reports_dimensions_and_thresholds() {
        let trigger = CaptureTrigger::<3, 4, 8, _, NearestTiesAway, Checked, u32, i16>::new(
            CaptureTriggerConfig::new(
                100,
                50,
                TransientConfig::<PositiveDeviation>::new(3, 512).unwrap(),
            ),
        )
        .unwrap();
        let trig_desc = trigger.descriptor();
        assert_eq!(trig_desc.alpha_shift, 3);
        assert_eq!(trig_desc.short_ordinal_samples, 4);
        assert_eq!(trig_desc.long_ordinal_samples, 8);
        assert_eq!(trig_desc.variance_threshold_q32, 100);
        assert_eq!(trig_desc.ordinal_divergence_threshold_q16, 50);
    }

    #[test]
    fn invalid_configs_and_counter_bounds_are_rejected() {
        let unreachable_warmup =
            CaptureTriggerConfig::new(u128::MAX, u32::MAX, TransientConfig::new(256, 512).unwrap());
        assert_eq!(
            Trigger::<_, Checked, u8>::new(unreachable_warmup),
            Err(Error::InvalidConfiguration)
        );
        assert!(Trigger::<_, Checked, u16>::new(unreachable_warmup).is_ok());
    }

    #[test]
    fn checked_rollbacks_saturation_counter_widths_and_words() {
        let mut full = Trigger::<_, Checked, u8>::new(quiet()).unwrap();
        for step in 0..255_u8 {
            full.update(i16::from(step % 7)).unwrap();
        }
        let before = full;
        assert_eq!(full.update(3), Err(Error::Overflow));
        assert_eq!(full, before);

        let active_cfg = CaptureTriggerConfig::new(
            0,
            0,
            TransientConfig::<Directional<Either>>::directional(2, 1, 0).unwrap(),
        );
        let mut base = Trigger::<_, Checked, u8>::new(active_cfg).unwrap();
        base.update(0).unwrap();

        let mut fail_transient = base;
        fail_transient.transient = {
            let mut t = TransientIndicator::new(active_cfg.transient()).unwrap();
            for _ in 0..255 {
                t.update(0).unwrap();
            }
            t
        };
        let snap_before = fail_transient;
        assert_eq!(fail_transient.update(10), Err(Error::Overflow));
        assert_eq!(fail_transient, snap_before);

        let mut fail_ordinal = base;
        fail_ordinal.ordinal = {
            let mut o = OrdinalDrift::new();
            for _ in 0..255 {
                o.update(0).unwrap();
            }
            o
        };
        let snap_before = fail_ordinal;
        assert_eq!(fail_ordinal.update(10), Err(Error::Overflow));
        assert_eq!(fail_ordinal, snap_before);

        let mut fail_samples = Trigger::<_, Checked, u8>::new(active_cfg).unwrap();
        for step in 0..255_u16 {
            fail_samples.update((step % 11) as i16).unwrap();
        }
        assert_eq!(fail_samples.snapshot().samples, u8::MAX);
        let snap_before = fail_samples;
        assert_eq!(fail_samples.update(10), Err(Error::Overflow));
        assert_eq!(fail_samples, snap_before);

        let quiet_at_the_event_bound = Some(CaptureDecision {
            triggered: false,
            reasons: CaptureReasons {
                elevated_variance: false,
                transient: false,
                ordinal_drift: false,
            },
            events: u8::MAX,
            continuing: false,
            quality: Quality::Approximate,
        });
        let mut fail_events = base;
        fail_events.latest = quiet_at_the_event_bound;
        let snap_before = fail_events;
        assert_eq!(fail_events.update(10), Err(Error::Overflow));
        assert_eq!(fail_events, snap_before);

        let mut sat = Trigger::<_, Saturating, u8>::new(active_cfg).unwrap();
        sat.latest = quiet_at_the_event_bound;
        for step in 0..260_u16 {
            let d = sat.update((step % 11) as i16).unwrap();
            if step > 255 {
                assert!(d.quality.is_saturated());
            }
        }
        assert_eq!(sat.snapshot().samples, u8::MAX);

        fn decisions<C: CounterWord>() -> Vec<(bool, u64, Quality)> {
            let cfg = CaptureTriggerConfig::new(
                1_u128 << 32,
                16_384,
                TransientConfig::new(3, 512).unwrap(),
            );
            let mut trigger = Trigger::<_, Checked, C>::new(cfg).unwrap();
            [0_i16, 0, 0, 0, 50, 50, 0, 0, 0, -60, 0, 0]
                .into_iter()
                .map(|x| {
                    let d = trigger.update(x).unwrap();
                    (d.triggered, d.events.to_u64(), d.quality)
                })
                .collect()
        }
        let narrow = decisions::<u8>();
        assert!(narrow.iter().any(|(t, _, _)| *t));
        assert_eq!(narrow, decisions::<u16>());
        assert_eq!(narrow, decisions::<u32>());
        assert_eq!(narrow, decisions::<u64>());

        let bytes = [
            size_of::<Trigger<PositiveDeviation, Checked, u8>>(),
            size_of::<Trigger<PositiveDeviation, Checked, u16>>(),
            size_of::<Trigger<PositiveDeviation, Checked, u32>>(),
            size_of::<Trigger<PositiveDeviation, Checked, u64>>(),
        ];
        assert!(bytes[0] <= bytes[1] && bytes[1] < bytes[2] && bytes[2] < bytes[3]);

        fn check_word<W: SampleWord>() {
            let mut trig =
                CaptureTrigger::<2, 2, 4, _, NearestTiesAway, Checked, u32, W>::new(quiet())
                    .unwrap();
            trig.update(W::MIN).unwrap();
            trig.update(W::MAX).unwrap();
            assert_eq!(trig.snapshot().samples, 2);
        }
        check_word::<i8>();
        check_word::<i16>();
        check_word::<i32>();
        check_word::<u8>();
        check_word::<u16>();
        check_word::<u32>();
        check_word::<FixedI8<U4>>();
        check_word::<FixedI16<U8>>();
        check_word::<FixedI32<U16>>();
        check_word::<FixedU8<U4>>();
        check_word::<FixedU16<U8>>();
        check_word::<FixedU32<U16>>();
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_capture_trigger_evaluates_at_compile_time() {
        const DECIDED: (bool, u32) = {
            let t = match TransientConfig::new(3, 512) {
                Ok(t) => t,
                Err(_) => panic!("valid"),
            };
            let cfg = CaptureTriggerConfig::new(1 << 32, 16_384, t);
            let mut trigger =
                match CaptureTrigger::<2, 3, 8, _, NearestTiesAway, Checked, u32, i16>::new(cfg) {
                    Ok(trigger) => trigger,
                    Err(_) => panic!("valid"),
                };
            assert!(trigger.update(0).is_ok());
            assert!(trigger.update(0).is_ok());
            assert!(trigger.update(0).is_ok());
            let d = match trigger.update(50) {
                Ok(d) => d,
                Err(_) => panic!("valid"),
            };
            (d.triggered, d.events)
        };
        assert_eq!(DECIDED, (true, 1));
    }
}
