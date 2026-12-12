//! Online exponentially weighted residual-surprise detector.

use core::marker::PhantomData;
use core::num::{NonZeroU16, NonZeroU32};

use super::Slot;
use crate::BitIndex;
use crate::arithmetic::{NearestTiesAway, RoundingPolicy, accepted_shift_i64};
use crate::metadata::{
    Complexity, ComposedId, Descriptor, FieldShape, FieldUnit, History, KRABILOREAN_ADAPTIVE_V1,
    Representation, word_id,
};
use crate::policy::{Arithmetic, CounterWord, OverflowPolicy};
use crate::sample::SampleWord;
use crate::{Error, Quality};

type Markers<R, O, S> = PhantomData<fn() -> (R, O, S)>;

word_id!(
    StrictTransientId<S: SampleWord, C: CounterWord>,
    "org.krabilorean/online/ew-residual-surprise",
    ["strict-", S::NAME, "-", C::NAME, "-q"],
    "v1"
);
word_id!(
    DirectionalTransientId<S: SampleWord, C: CounterWord>,
    "org.krabilorean/online/ew-residual-surprise",
    ["directional-", S::NAME, "-", C::NAME, "-q"],
    "v1"
);

/// Prediction-residual sign eligible to start or continue a transient episode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransientDirection {
    /// Strictly positive pre-update residuals (`sample_q > mean_q`).
    Rising,
    /// Strictly negative pre-update residuals (`sample_q < mean_q`).
    Falling,
    /// Non-zero residuals of either sign.
    Either,
}

/// Runtime description of a [`TransientRulePolicy`], reported by [`TransientConfig::rule`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransientRule {
    /// Two-sided surprise requiring pre-update `deviation_q > 0`.
    PositiveDeviation,
    /// Sign-filtered surprise with a strict threshold floor; can trigger when pre-update `deviation_q == 0`.
    Directional {
        /// Eligible residual sign.
        direction: TransientDirection,
        /// Strict threshold floor in raw [`SampleWord`] units (Q[`SampleWord::FRACTIONAL_BITS`] in sample units; `<= 2^BITS - 1`).
        absolute_floor: u32,
    },
}

/// Sealed residual-surprise decision rule of a [`TransientIndicator`].
pub trait TransientRulePolicy:
    crate::sealed::TransientRulePolicy + Copy + core::fmt::Debug + Eq
{
    /// Eligible residual sign, or `None` for [`PositiveDeviation`].
    const DIRECTION: Option<TransientDirection>;
}

/// Sealed eligible residual sign of a [`Directional`] rule.
pub trait TransientDirectionPolicy:
    crate::sealed::TransientDirectionPolicy + Copy + core::fmt::Debug + Eq
{
    /// The selected sign.
    const DIRECTION: TransientDirection;
}

/// Two-sided surprise requiring pre-update `deviation_q > 0`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PositiveDeviation;

/// Sign-filtered surprise with a strict threshold floor; can trigger when pre-update `deviation_q == 0`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Directional<D>(PhantomData<D>);

/// Strictly positive pre-update residuals (`sample_q > mean_q`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Rising;

/// Strictly negative pre-update residuals (`sample_q < mean_q`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Falling;

/// Non-zero residuals of either sign.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Either;

impl crate::sealed::TransientRulePolicy for PositiveDeviation {}
impl TransientRulePolicy for PositiveDeviation {
    const DIRECTION: Option<TransientDirection> = None;
}
impl<D: TransientDirectionPolicy> crate::sealed::TransientRulePolicy for Directional<D> {}
impl<D: TransientDirectionPolicy> TransientRulePolicy for Directional<D> {
    const DIRECTION: Option<TransientDirection> = Some(D::DIRECTION);
}
impl crate::sealed::TransientDirectionPolicy for Rising {}
impl TransientDirectionPolicy for Rising {
    const DIRECTION: TransientDirection = TransientDirection::Rising;
}
impl crate::sealed::TransientDirectionPolicy for Falling {}
impl TransientDirectionPolicy for Falling {
    const DIRECTION: TransientDirection = TransientDirection::Falling;
}
impl crate::sealed::TransientDirectionPolicy for Either {}
impl TransientDirectionPolicy for Either {
    const DIRECTION: TransientDirection = TransientDirection::Either;
}

/// Runtime decision parameters for [`TransientIndicator`] under rule `T`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TransientConfig<T> {
    minimum_samples: NonZeroU32,
    surprise_multiplier_q8: NonZeroU16,
    // `0` under `PositiveDeviation`, which has no floor.
    absolute_floor: u32,
    rule: PhantomData<T>,
}

const _: () = assert!(
    core::mem::size_of::<Option<TransientConfig<PositiveDeviation>>>()
        == core::mem::size_of::<TransientConfig<PositiveDeviation>>()
);

impl<T> TransientConfig<T> {
    const fn checked(
        minimum_samples: u32,
        surprise_multiplier_q8: u16,
        absolute_floor: u32,
    ) -> Result<Self, Error> {
        if minimum_samples < 2 {
            return Err(Error::InvalidConfiguration);
        }
        let minimum_samples = NonZeroU32::MIN.saturating_add(minimum_samples - 1);
        let Some(surprise_multiplier_q8) = NonZeroU16::new(surprise_multiplier_q8) else {
            return Err(Error::InvalidConfiguration);
        };
        Ok(Self {
            minimum_samples,
            surprise_multiplier_q8,
            absolute_floor,
            rule: PhantomData,
        })
    }
}

impl TransientConfig<PositiveDeviation> {
    /// Creates a [`PositiveDeviation`] configuration (`minimum_samples >= 2`, `surprise_multiplier_q8 >= 1`).
    pub const fn new(minimum_samples: u32, surprise_multiplier_q8: u16) -> Result<Self, Error> {
        Self::checked(minimum_samples, surprise_multiplier_q8, 0)
    }
}

impl<D: TransientDirectionPolicy> TransientConfig<Directional<D>> {
    /// Creates a [`Directional`] configuration (`minimum_samples >= 2`, `surprise_multiplier_q8 >= 1`; `absolute_floor <= 2^BITS - 1` checked by [`TransientIndicator::new`]).
    pub const fn directional(
        minimum_samples: u32,
        surprise_multiplier_q8: u16,
        absolute_floor: u32,
    ) -> Result<Self, Error> {
        Self::checked(minimum_samples, surprise_multiplier_q8, absolute_floor)
    }
}

impl<T: TransientRulePolicy> TransientConfig<T> {
    /// Returns the configured decision rule.
    pub const fn rule(self) -> TransientRule {
        match T::DIRECTION {
            None => TransientRule::PositiveDeviation,
            Some(direction) => TransientRule::Directional {
                direction,
                absolute_floor: self.absolute_floor,
            },
        }
    }

    /// Returns the minimum accepted sample count (`>= 2`) before a transient can assert.
    pub const fn minimum_samples(self) -> NonZeroU32 {
        self.minimum_samples
    }

    /// Returns the strict relative residual multiplier in unsigned Q8 (`deviation_q` product rounded nearest, ties away).
    pub const fn surprise_multiplier_q8(self) -> NonZeroU16 {
        self.surprise_multiplier_q8
    }
}

/// Current EW prediction baseline, latest residual, and transient episode counters.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TransientSnapshot<C: CounterWord> {
    /// Accepted sample count.
    pub samples: C::NonZero,
    /// Post-update EW mean in signed Q`fractional_bits`.
    pub mean_q: i64,
    /// Post-update EW mean absolute residual in signed Q`fractional_bits`.
    pub deviation_q: i64,
    /// Pre-update absolute residual for the latest sample in signed Q`fractional_bits` (`0` on the seeding sample).
    pub residual_q: i64,
    /// Strict threshold used for the latest decision in signed Q`fractional_bits` (`0` on the seeding sample).
    pub threshold_q: i64,
    /// False-to-true transient episode count.
    pub transient_events: C,
    /// Current consecutive active-transient sample count.
    pub current_run: C,
    /// Longest consecutive active-transient sample count observed.
    pub longest_run: C,
    /// Whether the latest sample triggered a transient decision.
    pub active: bool,
    /// Fractional bits of `mean_q`, `deviation_q`, `residual_q`, and `threshold_q` in sample units (`FRACTIONAL_BITS +` [`SampleWord::FRACTIONAL_BITS`]).
    pub fractional_bits: u32,
    /// Power-of-two EW shift where `alpha = 1 / 2^alpha_shift`.
    pub alpha_shift: u32,
    /// Approximation and counter-saturation quality.
    pub quality: Quality,
}

const _: () = assert!(
    core::mem::size_of::<Option<TransientSnapshot<u8>>>()
        == core::mem::size_of::<TransientSnapshot<u8>>()
        && core::mem::size_of::<Option<TransientSnapshot<u16>>>()
            == core::mem::size_of::<TransientSnapshot<u16>>()
        && core::mem::size_of::<Option<TransientSnapshot<u32>>>()
            == core::mem::size_of::<TransientSnapshot<u32>>()
        && core::mem::size_of::<Option<TransientSnapshot<u64>>>()
            == core::mem::size_of::<TransientSnapshot<u64>>()
);

/// Exponentially weighted residual-surprise detector (`O` governs `C` counters; residuals are measured against the pre-update EW mean and deviation).
///
/// ```
/// use krabilorean::arithmetic::NearestTiesAway;
/// use krabilorean::online::{Directional, Falling, TransientConfig, TransientIndicator};
/// use krabilorean::policy::Checked;
///
/// let cfg = TransientConfig::<Directional<Falling>>::directional(4, 512, 5)?;
/// let mut det = TransientIndicator::<3, 8, _, NearestTiesAway, Checked, u32, i16>::new(cfg)?;
/// for x in [100_i16, 100, 100, 90] {
///     det.update(x)?;
/// }
/// assert!(det.snapshot().expect("non-empty").active);
/// # Ok::<(), krabilorean::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TransientIndicator<const ALPHA_SHIFT: u32, const FRACTIONAL_BITS: u32, T, R, O, C, S> {
    config: TransientConfig<T>,
    samples: C,
    mean_q: i64,
    deviation_q: i64,
    residual_q: i64,
    threshold_q: i64,
    transient_events: C,
    current_run: C,
    longest_run: C,
    active: bool,
    quality: Quality,
    policies: Markers<R, O, S>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct TransientDelta<C> {
    samples: C,
    mean_q: i64,
    deviation_q: i64,
    residual_q: i64,
    threshold_q: i64,
    transient_events: C,
    current_run: C,
    longest_run: C,
    pub(crate) active: bool,
    pub(crate) quality: Quality,
}

/// Q16 [`TransientIndicator`] using [`NearestTiesAway`] rounding.
pub type Q16TransientIndicator<const ALPHA_SHIFT: u32, T, O, C, S> =
    TransientIndicator<ALPHA_SHIFT, 16, T, NearestTiesAway, O, C, S>;

/// Largest accepted `ALPHA_SHIFT` (`62`).
pub const TRANSIENT_MAX_ALPHA_SHIFT: u32 = 62;

const FAMILY_MAX_FRACTIONAL_BITS: u32 = 31;
const THRESHOLD_GROWTH_BITS: u32 = 8;

/// Returns `min(31, 55 - bits)`, the largest `FRACTIONAL_BITS` keeping `i64` Q-format residuals and Q8 threshold products in range (`31` for 8/16-bit words, `23` for 32-bit words).
pub const fn transient_max_fractional_bits(bits: u32) -> u32 {
    let headroom = 63_u32
        .saturating_sub(THRESHOLD_GROWTH_BITS)
        .saturating_sub(bits);
    if headroom < FAMILY_MAX_FRACTIONAL_BITS {
        headroom
    } else {
        FAMILY_MAX_FRACTIONAL_BITS
    }
}

const _: () = assert!(8 + transient_max_fractional_bits(8) + THRESHOLD_GROWTH_BITS <= 63);
const _: () = assert!(16 + transient_max_fractional_bits(16) + THRESHOLD_GROWTH_BITS <= 63);
const _: () = assert!(32 + transient_max_fractional_bits(32) + THRESHOLD_GROWTH_BITS <= 63);
const _: () = assert!(32 + transient_max_fractional_bits(32) + 1 + THRESHOLD_GROWTH_BITS > 63);
const _: () = assert!(transient_max_fractional_bits(8) == 31);
const _: () = assert!(transient_max_fractional_bits(16) == 31);
const _: () = assert!(transient_max_fractional_bits(32) == 23);

const fn validate_transient_format(
    alpha_shift: u32,
    fractional_bits: u32,
    bits: u32,
) -> Result<(), Error> {
    if alpha_shift <= TRANSIENT_MAX_ALPHA_SHIFT
        && fractional_bits <= transient_max_fractional_bits(bits)
    {
        Ok(())
    } else {
        Err(Error::InvalidConfiguration)
    }
}

const fn validate_transient(
    alpha_shift: u32,
    fractional_bits: u32,
    bits: u32,
    counter_max: u64,
    minimum_samples: NonZeroU32,
    absolute_floor: u32,
) -> Result<(), Error> {
    match validate_transient_format(alpha_shift, fractional_bits, bits) {
        Ok(()) => {}
        Err(error) => return Err(error),
    }
    if minimum_samples.get() as u64 > counter_max {
        return Err(Error::InvalidConfiguration);
    }
    if absolute_floor as u64 > u64::MAX >> (64 - bits) {
        return Err(Error::InvalidConfiguration);
    }
    Ok(())
}

/// Exact `(deviation_q * multiplier_q8 + 128) >> 8` for `0 <= deviation_q < 2^55` without `i128` multiplication.
const fn rounded_threshold_q(deviation_q: i64, multiplier_q8: NonZeroU16) -> i64 {
    // Split `deviation = hi * 2^32 + lo` so `hi * m * 2^24 + ((lo * m + 128) >> 8) < 2^63` stays in `u64`.
    let deviation = deviation_q as u64;
    let multiplier = multiplier_q8.get() as u64;
    let low = (deviation & 0xffff_ffff) * multiplier + 128;
    let high = (deviation >> 32) * (multiplier << 24);
    (high + (low >> 8)) as i64
}

/// Returns the positive-deviation family descriptor for `S` samples counted in `C` (`alpha = 2^-alpha_shift`).
pub const fn transient_descriptor<S: SampleWord, C: CounterWord>(alpha_shift: u32) -> Descriptor {
    Descriptor {
        id: ComposedId::<StrictTransientId<S, C>>::ID,
        history: History::ExponentiallyWeighted { alpha_shift },
        representation: Representation::Count,
        minimum_samples: 2,
        complexity: Complexity::Constant,
        provenance: KRABILOREAN_ADAPTIVE_V1,
        unit: FieldUnit::Count,
        shape: &FieldShape::Scalar,
    }
}

impl<const A: u32, const F: u32, T: TransientRulePolicy, R, O, C: CounterWord, S: SampleWord>
    TransientIndicator<A, F, T, R, O, C, S>
{
    const ALPHA: BitIndex<i64> = accepted_shift_i64(validate_transient_format(A, F, S::BITS), A);

    /// Creates empty state if `A <=` [`TRANSIENT_MAX_ALPHA_SHIFT`], `F <=` [`transient_max_fractional_bits`]`(S::BITS)`, `config.minimum_samples() <= C::MAX`, and any directional floor fits `2^S::BITS - 1`.
    pub const fn new(config: TransientConfig<T>) -> Result<Self, Error> {
        match validate_transient(
            A,
            F,
            S::BITS,
            u64::MAX >> (64 - C::BITS),
            config.minimum_samples,
            config.absolute_floor,
        ) {
            Ok(()) => Ok(Self {
                config,
                samples: C::ZERO,
                mean_q: 0,
                deviation_q: 0,
                residual_q: 0,
                threshold_q: 0,
                transient_events: C::ZERO,
                current_run: C::ZERO,
                longest_run: C::ZERO,
                active: false,
                quality: Quality::Approximate,
                policies: PhantomData,
            }),
            Err(error) => Err(error),
        }
    }

    /// Returns the active runtime configuration.
    pub const fn config(&self) -> TransientConfig<T> {
        self.config
    }

    /// Returns the configured semantic descriptor for this indicator.
    pub const fn descriptor(&self) -> crate::metadata::TransientDescriptor
    where
        O: OverflowPolicy,
    {
        let mut profile = transient_descriptor::<S, C>(A);
        if T::DIRECTION.is_some() {
            profile.id = ComposedId::<DirectionalTransientId<S, C>>::ID;
        }
        profile.minimum_samples = self.config.minimum_samples.get();
        crate::metadata::TransientDescriptor {
            saturating: O::SATURATING,
            profile,
            fractional_bits: F.saturating_add(S::FRACTIONAL_BITS),
            rule: self.config.rule(),
            minimum_samples: self.config.minimum_samples,
            surprise_multiplier_q8: self.config.surprise_multiplier_q8,
        }
    }

    /// Clears EW baselines and episode counters while preserving configuration.
    pub const fn reset(&mut self) {
        self.samples = C::ZERO;
        self.mean_q = 0;
        self.deviation_q = 0;
        self.residual_q = 0;
        self.threshold_q = 0;
        self.transient_events = C::ZERO;
        self.current_run = C::ZERO;
        self.longest_run = C::ZERO;
        self.active = false;
        self.quality = Quality::Approximate;
    }
}

c0nst::c0nst! {
    impl<const A: u32, const F: u32, T: TransientRulePolicy, R, O, C: CounterWord, S: SampleWord>
        TransientIndicator<A, F, T, R, O, C, S>
    {
        /// Returns `None` until the first sample is accepted.
        pub c0nst fn snapshot(&self) -> Option<TransientSnapshot<C>>
        where
            C: [c0nst] CounterWord,
        {
            match self.samples.into_nonzero() {
                Some(samples) => Some(TransientSnapshot {
                    samples,
                    mean_q: self.mean_q,
                    deviation_q: self.deviation_q,
                    residual_q: self.residual_q,
                    threshold_q: self.threshold_q,
                    transient_events: self.transient_events,
                    current_run: self.current_run,
                    longest_run: self.longest_run,
                    active: self.active,
                    fractional_bits: F.saturating_add(S::FRACTIONAL_BITS),
                    alpha_shift: A,
                    quality: self.quality,
                }),
                None => None,
            }
        }
    }

    impl<
        const A: u32,
        const F: u32,
        T: TransientRulePolicy,
        R: RoundingPolicy,
        O: OverflowPolicy,
        C: CounterWord,
        S: SampleWord,
    > TransientIndicator<A, F, T, R, O, C, S>
    {
        /// Evaluates `sample` against the pre-update EW baseline and updates state transactionally.
        #[allow(clippy::question_mark)]
        pub c0nst fn update(&mut self, sample: S) -> Result<(), Error>
        where
            R: [c0nst] RoundingPolicy,
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] SampleWord,
        {
            let delta = match self.prepare(sample) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            self.commit(delta);
            Ok(())
        }

        #[inline(always)]
        #[allow(clippy::question_mark)]
        pub(crate) c0nst fn prepare(&self, sample: S) -> Result<TransientDelta<C>, Error>
        where
            R: [c0nst] RoundingPolicy,
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] SampleWord,
        {
            let samples = match C::add::<O>(self.samples, C::ONE) {
                Ok(samples) => samples,
                Err(error) => return Err(error),
            };
            let sample_q = sample.to_i64() << F;
            if self.samples.into_nonzero().is_none() {
                return Ok(TransientDelta {
                    samples: samples.value,
                    mean_q: sample_q,
                    deviation_q: 0,
                    residual_q: 0,
                    threshold_q: 0,
                    transient_events: C::ZERO,
                    current_run: C::ZERO,
                    longest_run: C::ZERO,
                    active: false,
                    quality: Quality::from_flags(true, samples.saturated),
                });
            }

            // `S::BITS + F <= 55` keeps `mean_q` in `[S::MIN << F, S::MAX << F]` and `deviation_q` in `[0, 2^55)`.
            let signed_residual = sample_q - self.mean_q;
            let residual_q = signed_residual.abs();
            let relative_threshold_q =
                rounded_threshold_q(self.deviation_q, self.config.surprise_multiplier_q8);
            // `T::DIRECTION` is a constant, so each rule keeps only its own arm.
            let (eligible, threshold_q) = match T::DIRECTION {
                None => (self.deviation_q > 0, relative_threshold_q),
                Some(direction) => {
                    let eligible = match direction {
                        TransientDirection::Rising => signed_residual > 0,
                        TransientDirection::Falling => signed_residual < 0,
                        TransientDirection::Either => signed_residual != 0,
                    };
                    let floor_q = (self.config.absolute_floor as i64) << F;
                    let threshold_q = if relative_threshold_q >= floor_q {
                        relative_threshold_q
                    } else {
                        floor_q
                    };
                    (eligible, threshold_q)
                }
            };
            let active = samples.value.to_u64() >= self.config.minimum_samples.get() as u64
                && eligible
                && residual_q > threshold_q;

            let mean_q = self.mean_q + R::divide_power_of_two(signed_residual, Self::ALPHA);
            let deviation_q =
                self.deviation_q + R::divide_power_of_two(residual_q - self.deviation_q, Self::ALPHA);

            let events = if active && !self.active {
                match C::add::<O>(self.transient_events, C::ONE) {
                    Ok(events) => events,
                    Err(error) => return Err(error),
                }
            } else {
                Arithmetic {
                    value: self.transient_events,
                    saturated: false,
                }
            };
            let current = if active {
                match C::add::<O>(self.current_run, C::ONE) {
                    Ok(current) => current,
                    Err(error) => return Err(error),
                }
            } else {
                Arithmetic {
                    value: C::ZERO,
                    saturated: false,
                }
            };
            let longest_run = if current.value.to_u64() > self.longest_run.to_u64() {
                current.value
            } else {
                self.longest_run
            };
            let saturated = self.quality.is_saturated()
                || samples.saturated
                || events.saturated
                || current.saturated;
            Ok(TransientDelta {
                samples: samples.value,
                mean_q,
                deviation_q,
                residual_q,
                threshold_q,
                transient_events: events.value,
                current_run: current.value,
                longest_run,
                active,
                quality: Quality::from_flags(true, saturated),
            })
        }

        #[inline(always)]
        pub(crate) const fn commit(&mut self, delta: TransientDelta<C>) {
            self.samples = delta.samples;
            self.mean_q = delta.mean_q;
            self.deviation_q = delta.deviation_q;
            self.residual_q = delta.residual_q;
            self.threshold_q = delta.threshold_q;
            self.transient_events = delta.transient_events;
            self.current_run = delta.current_run;
            self.longest_run = delta.longest_run;
            self.active = delta.active;
            self.quality = delta.quality;
        }
    }

    c0nst impl<
        const A: u32,
        const F: u32,
        T: TransientRulePolicy,
        R: [c0nst] RoundingPolicy,
        O: [c0nst] OverflowPolicy,
        C: [c0nst] CounterWord,
        S: [c0nst] SampleWord,
    > Slot<S> for TransientIndicator<A, F, T, R, O, C, S>
    {
        type Delta = TransientDelta<C>;
        type Snapshot<'a>
            = Option<TransientSnapshot<C>>
        where
            Self: 'a;

        fn prepare(&self, sample: S) -> Result<Self::Delta, Error> {
            self.prepare(sample)
        }

        fn commit(&mut self, delta: Self::Delta) {
            self.commit(delta);
        }

        fn snapshot(&self) -> Self::Snapshot<'_> {
            TransientIndicator::snapshot(self)
        }

        fn reset(&mut self) {
            TransientIndicator::reset(self);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::vec;
    use std::vec::Vec;

    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};

    use super::*;
    use crate::policy::{Checked, Saturating};

    type Detector<T> = TransientIndicator<4, 8, T, NearestTiesAway, Checked, u32, i16>;

    fn dir_cfg<D: TransientDirectionPolicy>(floor: u32) -> TransientConfig<Directional<D>> {
        TransientConfig::<Directional<D>>::directional(4, 1536, floor).unwrap()
    }

    fn rounded_oracle(n: i128, divisor: i128) -> i128 {
        let q = n / divisor;
        let r = n % divisor;
        q + if 2 * r.abs() >= divisor {
            n.signum()
        } else {
            0
        }
    }

    #[test]
    fn split_threshold_product_matches_the_wide_product() {
        let mut deviations = vec![
            0_i64,
            1,
            127,
            128,
            255,
            256,
            0xffff_ffff,
            0x1_0000_0000,
            0x1_0000_0001,
            0x1_ffff_ffff,
            (1_i64 << 55) - (1_i64 << 23),
            (1_i64 << 55) - 1,
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..2_000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            deviations.push(((state >> 9) & ((1_u64 << 55) - 1)) as i64);
        }
        for deviation in deviations {
            for multiplier in [1_u16, 2, 127, 128, 255, 256, 257, 1_000, 32_768, u16::MAX] {
                let nz = NonZeroU16::new(multiplier).unwrap();
                let expected = ((i128::from(deviation) * i128::from(multiplier) + 128) >> 8) as i64;
                assert_eq!(rounded_threshold_q(deviation, nz), expected);
            }
        }
    }

    #[test]
    fn constant_baseline_departures_ties_and_closed_forms() {
        fn check_side<D: TransientDirectionPolicy>(sign: i16) {
            for (distance, expected) in [(0, false), (1, false), (3, false), (4, true)] {
                let mut det = Detector::new(dir_cfg::<D>(3)).unwrap();
                assert_eq!(det.snapshot(), None);
                for _ in 0..4 {
                    det.update(-80).unwrap();
                }
                det.update(-80 + sign * distance).unwrap();
                let snap = det.snapshot().unwrap();
                assert_eq!(snap.active, expected);
                assert_eq!(snap.threshold_q, 3 * 256);
                assert_eq!(snap.transient_events, u32::from(expected));
                assert_eq!(snap.alpha_shift, 4);
            }
        }
        check_side::<Rising>(1);
        check_side::<Falling>(-1);

        type Instant<T> = TransientIndicator<0, 0, T, NearestTiesAway, Checked, u32, i16>;
        let mut tie =
            Instant::new(TransientConfig::<Directional<Either>>::directional(2, 384, 0).unwrap())
                .unwrap();
        for sample in [0_i16, 2, 5] {
            tie.update(sample).unwrap();
        }
        let s = tie.snapshot().unwrap();
        assert_eq!((s.residual_q, s.threshold_q, s.active), (3, 3, false));

        let mut half =
            Instant::new(TransientConfig::<Directional<Either>>::directional(2, 128, 0).unwrap())
                .unwrap();
        for sample in [0_i16, 1, 2] {
            half.update(sample).unwrap();
        }
        let s = half.snapshot().unwrap();
        assert_eq!((s.threshold_q, s.active), (1, false));
    }

    #[test]
    fn positive_deviation_rule_accessors_and_reset() {
        let pos_cfg = TransientConfig::new(4, 1536).unwrap();
        assert_eq!(pos_cfg.rule(), TransientRule::PositiveDeviation);
        assert_eq!(pos_cfg.minimum_samples().get(), 4);
        assert_eq!(pos_cfg.surprise_multiplier_q8().get(), 1536);
        assert_eq!(
            dir_cfg::<Rising>(2).rule(),
            TransientRule::Directional {
                direction: TransientDirection::Rising,
                absolute_floor: 2,
            }
        );

        let mut pos = Q16TransientIndicator::<4, _, Checked, u32, i16>::new(pos_cfg).unwrap();
        let mut dir = Detector::new(dir_cfg::<Either>(0)).unwrap();
        for sample in [0_i16, 0, 0, 10] {
            pos.update(sample).unwrap();
            dir.update(sample).unwrap();
        }
        assert!(!pos.snapshot().unwrap().active);
        assert!(dir.snapshot().unwrap().active);
        pos.update(80).unwrap();
        assert!(pos.snapshot().unwrap().active);

        let mut rising = Detector::new(dir_cfg::<Rising>(2)).unwrap();
        let mut falling = Detector::new(dir_cfg::<Falling>(2)).unwrap();
        for sample in [-80_i16, -80, -80, -80, -60, -60, -90, -90, -80] {
            rising.update(sample).unwrap();
            falling.update(sample).unwrap();
            let (r, f) = (rising.snapshot().unwrap(), falling.snapshot().unwrap());
            assert_eq!((r.mean_q, r.deviation_q), (f.mean_q, f.deviation_q));
            assert!(!(r.active && f.active));
        }
        rising.reset();
        assert_eq!(rising.config(), dir_cfg::<Rising>(2));
        assert_eq!(rising.snapshot(), None);
    }

    fn stream<S: SampleWord>() -> Vec<S> {
        let (min, max) = (S::MIN.to_i64(), S::MAX.to_i64());
        let middle = min + (max - min) / 2;
        let half = (max - min) / 2;
        let around = |offsets: Vec<i64>| offsets.into_iter().map(|o| middle + o).collect();
        let raw: Vec<i64> = [
            around(vec![-80; 20]),
            around([-80, -79, -80, -81].repeat(8)),
            around(vec![-60; 8]),
            around(vec![-100; 10]),
            around((-40..40).collect()),
            [min, max].repeat(8),
            around(vec![0; 16]),
            (min..min + 24).collect(),
            (max - 24..=max).rev().collect(),
            vec![middle, middle + half, middle, middle - half, middle],
            vec![max, max, min, min, max],
        ]
        .concat();
        raw.into_iter()
            .map(|value| S::try_from_i64(value.clamp(min, max)).unwrap())
            .collect()
    }

    fn oracle_sweep_direction<
        S: SampleWord,
        D: TransientDirectionPolicy,
        const A: u32,
        const F: u32,
    >(
        samples: &[S],
        expected_direction: TransientDirection,
    ) {
        let span = ((1_u64 << S::BITS) - 1) as u32;
        for floor in [0, 3, span / 2, span] {
            for multiplier in [1_u16, 256, 1536, u16::MAX] {
                let config =
                    TransientConfig::<Directional<D>>::directional(4, multiplier, floor).unwrap();
                assert_eq!(
                    config.rule(),
                    TransientRule::Directional {
                        direction: expected_direction,
                        absolute_floor: floor,
                    }
                );
                let mut det =
                    TransientIndicator::<A, F, _, NearestTiesAway, Checked, u32, S>::new(config)
                        .unwrap();
                let (mut mean, mut deviation) = (0_i128, 0_i128);
                let (mut events, mut run, mut longest) = (0_u32, 0_u32, 0_u32);
                let mut previous = false;
                for (index, &sample) in samples.iter().enumerate() {
                    let value = i128::from(sample.to_i64()) * (1_i128 << F);
                    let (residual, threshold, active) = if index == 0 {
                        mean = value;
                        (0, 0, false)
                    } else {
                        let signed = value - mean;
                        let threshold = rounded_oracle(deviation * i128::from(multiplier), 256)
                            .max(i128::from(floor) * (1_i128 << F));
                        let eligible = match expected_direction {
                            TransientDirection::Rising => signed > 0,
                            TransientDirection::Falling => signed < 0,
                            TransientDirection::Either => signed != 0,
                        };
                        let active = index + 1 >= 4 && eligible && signed.abs() > threshold;
                        mean += rounded_oracle(signed, 1_i128 << A);
                        deviation += rounded_oracle(signed.abs() - deviation, 1_i128 << A);
                        (signed.abs(), threshold, active)
                    };
                    events += u32::from(active && !previous);
                    run = if active { run + 1 } else { 0 };
                    longest = longest.max(run);
                    previous = active;
                    det.update(sample).unwrap();
                    let s = det.snapshot().unwrap();
                    assert_eq!(s.samples.get(), (index + 1) as u32);
                    assert_eq!(
                        (i128::from(s.mean_q), i128::from(s.deviation_q)),
                        (mean, deviation)
                    );
                    assert_eq!(
                        (i128::from(s.residual_q), i128::from(s.threshold_q)),
                        (residual, threshold)
                    );
                    assert_eq!(
                        (s.active, s.transient_events, s.current_run, s.longest_run),
                        (active, events, run, longest)
                    );
                    assert_eq!(det.config(), config);
                    assert_eq!(s.fractional_bits, F + S::FRACTIONAL_BITS);
                }
            }
        }
    }

    fn oracle_sweep<S: SampleWord, const A: u32, const F: u32>() {
        let samples = stream::<S>();
        oracle_sweep_direction::<S, Rising, A, F>(&samples, TransientDirection::Rising);
        oracle_sweep_direction::<S, Falling, A, F>(&samples, TransientDirection::Falling);
        oracle_sweep_direction::<S, Either, A, F>(&samples, TransientDirection::Either);
    }

    fn sweep_word<S: SampleWord, const MAX_F: u32>() {
        assert_eq!(transient_max_fractional_bits(S::BITS), MAX_F);
        oracle_sweep::<S, 0, 0>();
        oracle_sweep::<S, 4, MAX_F>();
        oracle_sweep::<S, 62, MAX_F>();
    }

    #[test]
    fn every_word_matches_the_wider_integer_oracle() {
        sweep_word::<i8, 31>();
        sweep_word::<i16, 31>();
        sweep_word::<i32, 23>();
        sweep_word::<u8, 31>();
        sweep_word::<u16, 31>();
        sweep_word::<u32, 23>();
        sweep_word::<FixedI8<U4>, 31>();
        sweep_word::<FixedI16<U8>, 31>();
        sweep_word::<FixedI32<U16>, 23>();
        sweep_word::<FixedU8<U4>, 31>();
        sweep_word::<FixedU16<U8>, 31>();
        sweep_word::<FixedU32<U16>, 23>();
    }

    #[test]
    fn invalid_configs_formats_and_floors_are_rejected() {
        for (n, m) in [(0, 1), (1, 1), (2, 0)] {
            assert_eq!(TransientConfig::new(n, m), Err(Error::InvalidConfiguration));
            assert_eq!(
                TransientConfig::<Directional<Either>>::directional(n, m, 0),
                Err(Error::InvalidConfiguration)
            );
        }
        let valid = TransientConfig::new(2, 256).unwrap();
        assert_eq!(
            TransientIndicator::<63, 8, _, NearestTiesAway, Checked, u32, i8>::new(valid),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            TransientIndicator::<4, 32, _, NearestTiesAway, Checked, u32, i16>::new(valid),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            TransientIndicator::<4, 24, _, NearestTiesAway, Checked, u32, i32>::new(valid),
            Err(Error::InvalidConfiguration)
        );
        let too_many_for_u8 = TransientConfig::new(256, 256).unwrap();
        assert_eq!(
            TransientIndicator::<4, 8, _, NearestTiesAway, Checked, u8, i16>::new(too_many_for_u8),
            Err(Error::InvalidConfiguration)
        );
        let floor_256 = TransientConfig::<Directional<Rising>>::directional(2, 256, 256).unwrap();
        assert_eq!(
            TransientIndicator::<4, 8, _, NearestTiesAway, Checked, u32, i8>::new(floor_256),
            Err(Error::InvalidConfiguration)
        );
        let floor_65536 =
            TransientConfig::<Directional<Rising>>::directional(2, 256, 65_536).unwrap();
        assert_eq!(
            TransientIndicator::<4, 8, _, NearestTiesAway, Checked, u32, u16>::new(floor_65536),
            Err(Error::InvalidConfiguration)
        );
    }

    #[test]
    fn checked_rollbacks_saturation_slot_and_clone_hold() {
        let cfg = TransientConfig::<Directional<Either>>::directional(2, 256, 0).unwrap();
        let mut base =
            TransientIndicator::<4, 8, _, NearestTiesAway, Checked, u8, i16>::new(cfg).unwrap();
        base.update(0).unwrap();
        for field in 0..3 {
            let mut det = base;
            match field {
                0 => det.samples = u8::MAX,
                1 => det.transient_events = u8::MAX,
                _ => {
                    det.active = true;
                    det.current_run = u8::MAX;
                }
            }
            let before = det;
            assert_eq!(det.update(100), Err(Error::Overflow));
            assert_eq!(det, before);
        }

        let mut sat =
            TransientIndicator::<4, 8, _, NearestTiesAway, Saturating, u8, i16>::new(cfg).unwrap();
        sat.samples = u8::MAX;
        sat.update(0).unwrap();
        assert!(sat.snapshot().unwrap().quality.is_saturated());

        let mut sat_runs =
            TransientIndicator::<4, 8, _, NearestTiesAway, Saturating, u8, i16>::new(cfg).unwrap();
        sat_runs.update(0).unwrap();
        sat_runs.transient_events = u8::MAX;
        sat_runs.active = false;
        sat_runs.update(100).unwrap();
        assert!(sat_runs.snapshot().unwrap().quality.is_saturated());

        let mut sat_cur =
            TransientIndicator::<4, 8, _, NearestTiesAway, Saturating, u8, i16>::new(cfg).unwrap();
        sat_cur.update(0).unwrap();
        sat_cur.active = true;
        sat_cur.current_run = u8::MAX;
        sat_cur.update(100).unwrap();
        assert!(sat_cur.snapshot().unwrap().quality.is_saturated());

        let mut slot_det = Detector::new(cfg).unwrap();
        let delta = Slot::prepare(&slot_det, 10_i16).unwrap();
        Slot::commit(&mut slot_det, delta);
        assert!(Slot::snapshot(&slot_det).is_some());
        Slot::reset(&mut slot_det);
        assert!(Slot::snapshot(&slot_det).is_none());
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_transient_indicator_evaluates_at_compile_time() {
        const ACTIVE: (bool, u32) = {
            let cfg = match TransientConfig::<Directional<Rising>>::directional(3, 512, 2) {
                Ok(cfg) => cfg,
                Err(_) => panic!("valid"),
            };
            let mut det =
                match TransientIndicator::<3, 8, _, NearestTiesAway, Checked, u32, i16>::new(cfg) {
                    Ok(det) => det,
                    Err(_) => panic!("valid"),
                };
            assert!(det.update(10).is_ok());
            assert!(det.update(10).is_ok());
            assert!(det.update(40).is_ok());
            let snap = match det.snapshot() {
                Some(snap) => snap,
                None => panic!("non-empty"),
            };
            (snap.active, snap.transient_events)
        };
        assert_eq!(ACTIVE, (true, 1));
    }
}
