//! Online exponentially weighted mean and central variance.

use core::marker::PhantomData;

use super::Slot;
use crate::BitIndex;
use crate::arithmetic::{RoundingPolicy, accepted_shift_i64, accepted_shift_i128};
use crate::metadata::{
    Complexity, ComposedId, Descriptor, FieldShape, FieldUnit, History, KRABILOREAN_ADAPTIVE_V1,
    Representation, word_id,
};
use crate::policy::{CounterWord, OverflowPolicy};
use crate::sample::SampleWord;
use crate::{Error, Quality};

word_id!(
    EwVarianceId<S: SampleWord, C: CounterWord>,
    "org.krabilorean/online/ew-variance",
    ["west-", S::NAME, "-", C::NAME, "-q"],
    "v1"
);

/// Family descriptor of `S` samples counted in `C` (Q16 mean, Q32 variance) for `alpha_shift`.
pub const fn ew_variance_descriptor<S: SampleWord, C: CounterWord>(alpha_shift: u32) -> Descriptor {
    ew_variance_format_descriptor::<S, C>(alpha_shift, 16)
}

const fn ew_variance_format_descriptor<S: SampleWord, C: CounterWord>(
    alpha_shift: u32,
    fractional_bits: u32,
) -> Descriptor {
    Descriptor {
        id: ComposedId::<EwVarianceId<S, C>>::ID,
        history: History::ExponentiallyWeighted { alpha_shift },
        representation: Representation::UnsignedQ {
            fractional_bits: fractional_bits.saturating_mul(2),
        }
        .scaled(<S as SampleWord>::FRACTIONAL_BITS.saturating_mul(2)),
        minimum_samples: 1,
        complexity: Complexity::Constant,
        provenance: KRABILOREAN_ADAPTIVE_V1,
        unit: FieldUnit::SampleSquared,
        shape: &FieldShape::Scalar,
    }
}

type Policies<R, O, S> = PhantomData<fn() -> (R, O, S)>;

/// Exponentially weighted mean and central variance in declared fixed-point formats.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EwVarianceSnapshot<C: CounterWord> {
    /// Accepted sample count, which may saturate under a saturating policy.
    pub samples: C::NonZero,
    /// Weighted mean in Q`fractional_bits`.
    pub mean_q: i64,
    /// Non-negative weighted central variance in Q`2 * fractional_bits` squared sample units.
    pub variance_q: u128,
    /// Fractional bits in the mean, in sample units: the configured bits plus the word's
    /// [`SampleWord::FRACTIONAL_BITS`]. The variance has twice this count.
    pub fractional_bits: u32,
    /// Power-of-two smoothing shift where `alpha = 1 / 2^alpha_shift`.
    pub alpha_shift: u32,
    /// Approximation and saturation quality.
    pub quality: Quality,
}

const _: () = assert!(
    core::mem::size_of::<Option<EwVarianceSnapshot<u8>>>()
        == core::mem::size_of::<EwVarianceSnapshot<u8>>()
        && core::mem::size_of::<Option<EwVarianceSnapshot<u16>>>()
            == core::mem::size_of::<EwVarianceSnapshot<u16>>()
        && core::mem::size_of::<Option<EwVarianceSnapshot<u32>>>()
            == core::mem::size_of::<EwVarianceSnapshot<u32>>()
        && core::mem::size_of::<Option<EwVarianceSnapshot<u64>>>()
            == core::mem::size_of::<EwVarianceSnapshot<u64>>()
);

/// Exponentially weighted `i64` mean (raw-bit Q`FRACTIONAL_BITS`, `+ S::FRACTIONAL_BITS` in sample
/// units) and `u128` central variance (`O` governs `C` only): from `(x_q, 0)`,
/// `mean' = mean + R((x_q - mean) / 2^ALPHA_SHIFT)` and `var' = var + R(((x_q - mean)(x_q - mean') - var) / 2^ALPHA_SHIFT)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EwVariance<const ALPHA_SHIFT: u32, const FRACTIONAL_BITS: u32, R, O, C, S> {
    samples: C,
    mean_q: i64,
    variance_q: u128,
    quality: Quality,
    policies: Policies<R, O, S>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct EwVarianceDelta<C> {
    samples: C,
    mean_q: i64,
    pub(crate) variance_q: u128,
    pub(crate) quality: Quality,
}

const FAMILY_MAX_FRACTIONAL_BITS: u32 = 31;

/// Largest accepted `ALPHA_SHIFT` (`62`).
pub const EW_VARIANCE_MAX_ALPHA_SHIFT: u32 = 62;

/// Returns `min(31, 63 - bits)`, the largest `FRACTIONAL_BITS` keeping `i64` mean differences and
/// `i128` variance deltas in range for a `bits`-bit word.
pub const fn ew_variance_max_fractional_bits(bits: u32) -> u32 {
    let headroom = 63_u32.saturating_sub(bits);
    if headroom < FAMILY_MAX_FRACTIONAL_BITS {
        headroom
    } else {
        FAMILY_MAX_FRACTIONAL_BITS
    }
}

const fn ew_variance_fits(bits: u32, fractional_bits: u32) -> bool {
    match bits.checked_add(fractional_bits) {
        Some(total) => total <= 63,
        None => false,
    }
}

const _: () = assert!(ew_variance_fits(8, ew_variance_max_fractional_bits(8)));
const _: () = assert!(ew_variance_fits(16, ew_variance_max_fractional_bits(16)));
const _: () = assert!(ew_variance_fits(32, ew_variance_max_fractional_bits(32)));
const _: () = assert!(!ew_variance_fits(
    32,
    ew_variance_max_fractional_bits(32) + 1
));
const _: () = assert!(ew_variance_max_fractional_bits(32) == FAMILY_MAX_FRACTIONAL_BITS);
const _: () = assert!(ew_variance_max_fractional_bits(33) < FAMILY_MAX_FRACTIONAL_BITS);
const _: () = assert!(ew_variance_max_fractional_bits(16) == 31);
const _: () =
    assert!(ew_variance_max_fractional_bits(16) <= <i16 as SampleWord>::I64_Q_HEADROOM_BITS);

const fn validate_ew_variance(
    alpha_shift: u32,
    fractional_bits: u32,
    bits: u32,
) -> Result<(), Error> {
    if alpha_shift <= EW_VARIANCE_MAX_ALPHA_SHIFT
        && fractional_bits <= ew_variance_max_fractional_bits(bits)
    {
        Ok(())
    } else {
        Err(Error::InvalidConfiguration)
    }
}

impl<const ALPHA_SHIFT: u32, const FRACTIONAL_BITS: u32, R, O, C: CounterWord, S: SampleWord>
    Default for EwVariance<ALPHA_SHIFT, FRACTIONAL_BITS, R, O, C, S>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const ALPHA_SHIFT: u32, const FRACTIONAL_BITS: u32, R, O, C: CounterWord, S: SampleWord>
    EwVariance<ALPHA_SHIFT, FRACTIONAL_BITS, R, O, C, S>
{
    const ALPHA: BitIndex<i64> = accepted_shift_i64(
        validate_ew_variance(ALPHA_SHIFT, FRACTIONAL_BITS, S::BITS),
        ALPHA_SHIFT,
    );
    const WIDE_ALPHA: BitIndex<i128> = accepted_shift_i128(
        validate_ew_variance(ALPHA_SHIFT, FRACTIONAL_BITS, S::BITS),
        ALPHA_SHIFT,
    );

    /// Creates empty weighted state (`ALPHA_SHIFT <=` [`EW_VARIANCE_MAX_ALPHA_SHIFT`], `FRACTIONAL_BITS <=` [`ew_variance_max_fractional_bits`]`(S::BITS)`, checked at compile time).
    pub const fn new() -> Self {
        const {
            assert!(
                validate_ew_variance(ALPHA_SHIFT, FRACTIONAL_BITS, S::BITS).is_ok(),
                "EwVariance: ALPHA_SHIFT or FRACTIONAL_BITS is too large for the sample word"
            )
        };
        Self {
            samples: C::ZERO,
            mean_q: 0,
            variance_q: 0,
            quality: Quality::Approximate,
            policies: PhantomData,
        }
    }

    /// Returns the weighted-variance semantic descriptor.
    pub const fn descriptor(&self) -> Descriptor {
        ew_variance_format_descriptor::<S, C>(ALPHA_SHIFT, FRACTIONAL_BITS)
    }

    /// Accepted sample count, zero before the first sample.
    #[cfg(feature = "capture")]
    pub(crate) const fn samples(&self) -> C
    where
        C: Copy,
    {
        self.samples
    }

    /// Clears all weighted state.
    pub const fn reset(&mut self) {
        self.samples = C::ZERO;
        self.mean_q = 0;
        self.variance_q = 0;
        self.quality = Quality::Approximate;
    }
}

c0nst::c0nst! {
    impl<const A: u32, const F: u32, R, O, C: CounterWord, S: SampleWord>
        EwVariance<A, F, R, O, C, S>
    {
        /// Returns `None` until the first sample is accepted.
        pub c0nst fn snapshot(&self) -> Option<EwVarianceSnapshot<C>>
        where
            C: [c0nst] CounterWord,
        {
            match self.samples.into_nonzero() {
                Some(samples) => Some(EwVarianceSnapshot {
                    samples,
                    mean_q: self.mean_q,
                    variance_q: self.variance_q,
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
        R: RoundingPolicy,
        O: OverflowPolicy,
        C: CounterWord,
        S: SampleWord,
    > EwVariance<A, F, R, O, C, S>
    {
        /// Accepts one sample transactionally in constant time.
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

        #[allow(clippy::question_mark)]
        pub(crate) c0nst fn prepare(&self, sample: S) -> Result<EwVarianceDelta<C>, Error>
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
            let (mean_q, variance_q) = if self.samples.into_nonzero().is_none() {
                (sample_q, 0_u128)
            } else {
                let mean_delta = sample_q - self.mean_q;
                let mean_adjustment = R::divide_power_of_two(mean_delta, Self::ALPHA);
                let mean_q = self.mean_q + mean_adjustment;
                let residual_after = sample_q - mean_q;
                let innovation = (mean_delta as i128) * (residual_after as i128);
                let variance_delta = innovation - (self.variance_q as i128);
                let variance_adjustment =
                    R::divide_power_of_two_i128(variance_delta, Self::WIDE_ALPHA);
                // `R` rounds between `0` and the dividend, keeping `variance_q + variance_adjustment >= 0`.
                let variance_q = ((self.variance_q as i128) + variance_adjustment) as u128;
                (mean_q, variance_q)
            };
            Ok(EwVarianceDelta {
                samples: samples.value,
                mean_q,
                variance_q,
                quality: Quality::from_flags(true, self.quality.is_saturated() || samples.saturated),
            })
        }

        pub(crate) const fn commit(&mut self, delta: EwVarianceDelta<C>) {
            self.samples = delta.samples;
            self.mean_q = delta.mean_q;
            self.variance_q = delta.variance_q;
            self.quality = delta.quality;
        }
    }

    c0nst impl<
        const A: u32,
        const F: u32,
        R: [c0nst] RoundingPolicy,
        O: [c0nst] OverflowPolicy,
        C: [c0nst] CounterWord,
        S: [c0nst] SampleWord,
    > Slot<S> for EwVariance<A, F, R, O, C, S>
    {
        type Delta = EwVarianceDelta<C>;
        type Snapshot<'a>
            = Option<EwVarianceSnapshot<C>>
        where
            Self: 'a;

        fn prepare(&self, sample: S) -> Result<Self::Delta, Error> {
            self.prepare(sample)
        }

        fn commit(&mut self, delta: Self::Delta) {
            self.commit(delta);
        }

        fn snapshot(&self) -> Self::Snapshot<'_> {
            EwVariance::snapshot(self)
        }

        fn reset(&mut self) {
            EwVariance::reset(self);
        }
    }
}

#[cfg(test)]
mod tests {
    use core::marker::PhantomData;
    use core::mem::size_of;
    use core::num::NonZeroU32;

    use super::{EwVariance, ew_variance_fits, ew_variance_max_fractional_bits};
    use crate::arithmetic::NearestTiesAway;
    use crate::policy::{Checked, CounterWord, Saturating};
    use crate::sample::SampleWord;
    use crate::{Error, Quality};

    #[test]
    fn lifecycle_and_constant_signal_variance() {
        assert!(ew_variance_fits(32, 31));
        assert!(!ew_variance_fits(u32::MAX, 1));
        assert_eq!(ew_variance_max_fractional_bits(40), 23);
        let mut variance = EwVariance::<2, 8, NearestTiesAway, Checked, u32, i16>::new();
        assert_eq!(variance, EwVariance::default());
        assert_eq!(variance.snapshot(), None);
        for _ in 0..8 {
            variance.update(42).expect("representable");
        }
        let snap = variance.snapshot().expect("defined");
        assert_eq!(snap.samples, NonZeroU32::new(8).expect("nonzero"));
        assert_eq!(snap.mean_q, 42 << 8);
        assert_eq!(snap.variance_q, 0);
        assert_eq!(snap.fractional_bits, 8);
        assert_eq!(snap.alpha_shift, 2);
        assert_eq!(snap.quality, Quality::Approximate);
        variance.reset();
        assert_eq!(variance.snapshot(), None);
    }

    fn every_width_fails_transactionally<C: CounterWord, S: SampleWord>() {
        let full = EwVariance::<2, 31, NearestTiesAway, Checked, C, S> {
            samples: C::MAX,
            mean_q: 3,
            variance_q: 9,
            quality: Quality::Approximate,
            policies: PhantomData,
        };
        let mut variance = full;
        assert_eq!(variance.update(S::MAX), Err(Error::Overflow));
        assert_eq!(variance.update(S::MIN), Err(Error::Overflow));
        assert_eq!(variance, full);

        let mut saturating = EwVariance::<2, 31, NearestTiesAway, Saturating, C, S> {
            samples: C::MAX,
            mean_q: 0,
            variance_q: 0,
            quality: Quality::Approximate,
            policies: PhantomData,
        };
        saturating.update(S::MAX).expect("saturating accepts");
        let snapshot = saturating.snapshot().expect("defined");
        assert_eq!(C::nonzero_get(snapshot.samples), C::MAX);
        assert_eq!(snapshot.quality, Quality::ApproximateSaturated);
        saturating
            .update(S::MIN)
            .expect("already saturated update accepts");
        assert_eq!(
            saturating.snapshot().expect("defined").quality,
            Quality::ApproximateSaturated
        );
    }

    /// The variance update casts its result to `u128` unchecked. That is exact only while the
    /// rounding policy returns a quotient between zero and the dividend at every shift.
    #[test]
    fn rounding_stays_between_zero_and_the_dividend() {
        use const_num_traits::BitIndex;

        use crate::arithmetic::RoundingPolicy;

        let values = [
            0,
            1,
            -1,
            2,
            -2,
            3,
            -3,
            i64::MAX,
            i64::MIN + 1,
            i64::MIN,
            0x1234_5678_9abc_def0,
            -0x1234_5678_9abc_def1,
        ];
        for shift in 0..i64::BITS {
            let index = BitIndex::<i64>::new(shift).expect("below the width");
            for value in values {
                let quotient = NearestTiesAway::divide_power_of_two(value, index);
                assert!(
                    (0..=value).contains(&quotient) || (value..=0).contains(&quotient),
                    "{value} >> {shift} gave {quotient}"
                );
            }
        }
        for shift in 0..i128::BITS {
            let index = BitIndex::<i128>::new(shift).expect("below the width");
            for value in values.map(i128::from).into_iter().chain([
                i128::MAX,
                i128::MIN + 1,
                i128::MIN,
                (1 << 126) - 1,
                -(1 << 126),
            ]) {
                let quotient = NearestTiesAway::divide_power_of_two_i128(value, index);
                assert!(
                    (0..=value).contains(&quotient) || (value..=0).contains(&quotient),
                    "{value} >> {shift} gave {quotient}"
                );
            }
        }
    }

    fn checked_failure_for_counter<C: CounterWord>() {
        every_width_fails_transactionally::<C, i8>();
        every_width_fails_transactionally::<C, i16>();
        every_width_fails_transactionally::<C, i32>();
        every_width_fails_transactionally::<C, u8>();
        every_width_fails_transactionally::<C, u16>();
        every_width_fails_transactionally::<C, u32>();
    }

    #[test]
    fn checked_failure_is_transactional_at_every_counter_and_sample_word() {
        checked_failure_for_counter::<u8>();
        checked_failure_for_counter::<u16>();
        checked_failure_for_counter::<u32>();
        checked_failure_for_counter::<u64>();
        assert!(
            size_of::<EwVariance<4, 8, NearestTiesAway, Checked, u8, i16>>()
                <= size_of::<EwVariance<4, 8, NearestTiesAway, Checked, u32, i16>>()
        );
    }

    fn formats_follow_the_validator<S: SampleWord>() {
        assert_eq!(ew_variance_max_fractional_bits(S::BITS), 31);
        assert_eq!(super::validate_ew_variance(0, 31, S::BITS), Ok(()));
        assert_eq!(super::validate_ew_variance(62, 0, S::BITS), Ok(()));
        let _ = EwVariance::<0, 31, NearestTiesAway, Checked, u32, S>::new();
        let _ = EwVariance::<62, 0, NearestTiesAway, Checked, u32, S>::new();
        assert_eq!(
            super::validate_ew_variance(4, 32, S::BITS),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            super::validate_ew_variance(63, 4, S::BITS),
            Err(Error::InvalidConfiguration)
        );
    }

    #[test]
    fn accepted_formats_follow_the_validator_at_every_width() {
        formats_follow_the_validator::<i8>();
        formats_follow_the_validator::<i16>();
        formats_follow_the_validator::<i32>();
        formats_follow_the_validator::<u8>();
        formats_follow_the_validator::<u16>();
        formats_follow_the_validator::<u32>();
    }

    fn full_swing<const A: u32>() {
        let mut variance = EwVariance::<A, 31, NearestTiesAway, Checked, u32, i32>::new();
        for index in 0..64 {
            let sample = if index % 2 == 0 { i32::MIN } else { i32::MAX };
            variance.update(sample).expect("proven not to overflow");
        }
        let snapshot = variance.snapshot().expect("defined");
        assert!(snapshot.variance_q < 1_u128 << 126);
    }

    #[test]
    fn i32_full_swing_at_q31_never_overflows() {
        full_swing::<0>();
        full_swing::<1>();
        full_swing::<62>();
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_ew_variance_is_const_evaluable_on_nightly() {
        const SNAPSHOT: super::EwVarianceSnapshot<u16> = {
            let mut variance = EwVariance::<1, 4, NearestTiesAway, Checked, u16, i16>::new();
            assert!(variance.update(10).is_ok());
            assert!(variance.update(20).is_ok());
            match variance.snapshot() {
                Some(s) => s,
                None => unreachable!(),
            }
        };
        assert_eq!(SNAPSHOT.samples.get(), 2);
        assert_eq!(SNAPSHOT.mean_q, 15 << 4);
        assert_eq!(SNAPSHOT.variance_q, (50 << 8) / 2);
    }
}
