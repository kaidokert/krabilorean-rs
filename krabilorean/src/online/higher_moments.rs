//! Mergeable cumulative raw moments through order four and signed-Q16 skewness and excess kurtosis.
//!
//! | Words | Sum | [`MomentWord::SquareSum`] | [`HigherMomentWord::CubeSum`] | [`HigherMomentWord::FourthPowerSum`] |
//! |---|---|---|---|---|
//! | 8- and 16-bit | `i64` | `u64` | `i128` | `u128` |
//! | 32-bit | `i64` | `u128` | [`I256`] | [`U256`] |
//!
//! For sample count `N` (`samples`) and raw power sums `S1..S4` (`sum..sum_of_fourth_powers`):
//! - `c2 = N * S2 - S1^2`, `c3 = N^2 * S3 - 3 * N * S1 * S2 + 2 * S1^3`,
//!   `c4 = N^3 * S4 - 4 * N^2 * S1 * S3 + 6 * N * S1^2 * S2 - 3 * S1^4`;
//! - `root = floor(sqrt(c2 * 2^32))`;
//! - `skewness_q16 = sign(c3) * floor(|c3| * 2^32 / (c2 * root))`;
//! - `excess_kurtosis_q16 = floor(c4 * 2^16 / c2^2) - 3 * 2^16`.

use core::marker::PhantomData;
use core::num::NonZeroU128;

use super::{MergeSlot, Slot};
use crate::arithmetic::{I256, U256, bounded_quotient, divide_u128, isqrt};
use crate::metadata::{
    Complexity, ComposedId, Descriptor, FieldShape, FieldUnit, History, KRABILOREAN_ADAPTIVE_V1,
    Representation, word_id,
};
use crate::policy::{Accumulator, Arithmetic, CounterWord, OverflowPolicy};
use crate::sample::{MomentWord, SampleWord};
use crate::{Error, Quality};

/// Maximum accepted sample count (`2^14`) of [`HigherMoments`]; exceeding it returns [`Error::CapacityExceeded`].
pub const MAX_PROVEN_HIGHER_MOMENT_SAMPLES: u32 = 16_384;

const SAMPLE_BITS: u32 = 14;
const _: () = assert!(MAX_PROVEN_HIGHER_MOMENT_SAMPLES == 1 << SAMPLE_BITS);
const _: () = assert!(MAX_PROVEN_HIGHER_MOMENT_SAMPLES <= u16::MAX as u32);

/// Magnitude bit bound (`14 + power * bits`, for `bits >= 1`, `power >= 1`) on `<= 2^14` `power`-th powers.
#[inline]
pub const fn higher_moment_power_sum_bits(bits: u32, power: u32) -> u32 {
    bits.saturating_mul(power).saturating_add(SAMPLE_BITS)
}

const fn fourth_term_bits(bits: u32) -> u32 {
    bits.saturating_mul(4).saturating_add(4 * SAMPLE_BITS + 4)
}

const fn shifted_third_term_bits(bits: u32) -> u32 {
    bits.saturating_mul(3)
        .saturating_add(3 * SAMPLE_BITS + 3 + 32)
}

const fn shifted_second_term_bits(bits: u32) -> u32 {
    bits.saturating_mul(2).saturating_add(2 * SAMPLE_BITS + 32)
}

const _: () = assert!(higher_moment_power_sum_bits(16, 1) <= 63);
const _: () = assert!(higher_moment_power_sum_bits(16, 2) <= 64);
const _: () = assert!(higher_moment_power_sum_bits(16, 3) <= 127);
const _: () = assert!(higher_moment_power_sum_bits(16, 4) <= 128);
const _: () = assert!(fourth_term_bits(16) <= 127);
const _: () = assert!(shifted_third_term_bits(16) <= 128);
const _: () = assert!(shifted_second_term_bits(16) <= 128);
const _: () = assert!(higher_moment_power_sum_bits(32, 1) <= 63);
const _: () = assert!(higher_moment_power_sum_bits(32, 2) <= 128);
const _: () = assert!(higher_moment_power_sum_bits(32, 3) <= 255);
const _: () = assert!(higher_moment_power_sum_bits(32, 4) <= 256);
const _: () = assert!(fourth_term_bits(32) + 16 <= 256);
const _: () = assert!(shifted_third_term_bits(32) <= 256);
const _: () = assert!(shifted_second_term_bits(32) <= 128);
const _: () = assert!(higher_moment_power_sum_bits(32, 2) > 64);
const _: () = assert!(fourth_term_bits(32) > 127);

c0nst::c0nst! {
    /// Sealed sample word with bounded raw power-sum accumulators for [`HigherMoments`] (raw bits for fixed-point words).
    pub c0nst trait HigherMomentWord:
        [c0nst] MomentWord + [c0nst] crate::sealed::HigherMomentWord
    {
        /// Signed cube-sum accumulator.
        type CubeSum: Copy + Ord + core::fmt::Debug + Into<I256> + [c0nst] crate::sealed::CubeSum;
        /// Unsigned fourth-power-sum accumulator.
        type FourthPowerSum: Copy
            + Ord
            + core::fmt::Debug
            + Into<U256>
            + [c0nst] crate::sealed::FourthPowerSum<Self::SquareSum, Self::CubeSum>;
        /// Zero of [`Self::CubeSum`].
        const ZERO_CUBE_SUM: Self::CubeSum;
        /// Zero of [`Self::FourthPowerSum`].
        const ZERO_FOURTH_POWER_SUM: Self::FourthPowerSum;
    }
}

macro_rules! higher_moment_word {
    ($cube:ty, $zero_cube:expr, $fourth:ty, $zero_fourth:expr;
     $([$($generics:tt)*] $word:ty),* $(,)?) => {$(
        c0nst::c0nst! {
            c0nst impl<$($generics)*> crate::sealed::HigherMomentWord for $word {}

            c0nst impl<$($generics)*> HigherMomentWord for $word {
                type CubeSum = $cube;
                type FourthPowerSum = $fourth;
                const ZERO_CUBE_SUM: $cube = $zero_cube;
                const ZERO_FOURTH_POWER_SUM: $fourth = $zero_fourth;
            }
        }
    )*};
}

higher_moment_word!(i128, 0, u128, 0;
    [] i8, [] i16, [] u8, [] u16,
    [Frac: const_fixed::types::extra::LeEqU8] const_fixed::FixedI8<Frac>,
    [Frac: const_fixed::types::extra::LeEqU16] const_fixed::FixedI16<Frac>,
    [Frac: const_fixed::types::extra::LeEqU8] const_fixed::FixedU8<Frac>,
    [Frac: const_fixed::types::extra::LeEqU16] const_fixed::FixedU16<Frac>,
);
higher_moment_word!(I256, I256::ZERO, U256, U256::ZERO;
    [] i32, [] u32,
    [Frac: const_fixed::types::extra::LeEqU32] const_fixed::FixedI32<Frac>,
    [Frac: const_fixed::types::extra::LeEqU32] const_fixed::FixedU32<Frac>,
);

c0nst::c0nst! {
    #[inline]
    c0nst fn add_signed_wide<O: [c0nst] OverflowPolicy>(
        left: I256,
        right: I256,
    ) -> Result<Arithmetic<I256>, Error> {
        match left.checked_add(right) {
            Some(value) => Ok(Arithmetic {
                value,
                saturated: false,
            }),
            // Overflow requires matching operand signs.
            None if O::SATURATING => Ok(Arithmetic {
                value: if right.is_negative() {
                    I256::MIN
                } else {
                    I256::MAX
                },
                saturated: true,
            }),
            None => Err(Error::Overflow),
        }
    }

    #[inline]
    c0nst fn add_wide<O: [c0nst] OverflowPolicy>(
        left: U256,
        right: U256,
    ) -> Result<Arithmetic<U256>, Error> {
        match left.checked_add(right) {
            Some(value) => Ok(Arithmetic {
                value,
                saturated: false,
            }),
            None if O::SATURATING => Ok(Arithmetic {
                value: U256::MAX,
                saturated: true,
            }),
            None => Err(Error::Overflow),
        }
    }

    c0nst impl crate::sealed::CubeSum for i128 {
        #[inline(always)]
        fn add_cube<O: [c0nst] OverflowPolicy>(self, cube: i128) -> Result<Arithmetic<Self>, Error> {
            O::add_i128(self, cube)
        }

        #[inline(always)]
        fn add_sum<O: [c0nst] OverflowPolicy>(self, other: Self) -> Result<Arithmetic<Self>, Error> {
            O::add_i128(self, other)
        }
    }

    c0nst impl crate::sealed::CubeSum for I256 {
        #[inline]
        fn add_cube<O: [c0nst] OverflowPolicy>(self, cube: i128) -> Result<Arithmetic<Self>, Error> {
            add_signed_wide::<O>(self, I256::from_i128(cube))
        }

        #[inline]
        fn add_sum<O: [c0nst] OverflowPolicy>(self, other: Self) -> Result<Arithmetic<Self>, Error> {
            add_signed_wide::<O>(self, other)
        }
    }

    c0nst impl crate::sealed::FourthPowerSum<u64, i128> for u128 {
        #[inline(always)]
        fn square_sum(square: u64) -> u64 {
            square
        }

        #[inline(always)]
        fn add_power<O: [c0nst] OverflowPolicy>(self, fourth: u128) -> Result<Arithmetic<Self>, Error> {
            O::add_u128(self, fourth)
        }

        #[inline(always)]
        fn add_sum<O: [c0nst] OverflowPolicy>(self, other: Self) -> Result<Arithmetic<Self>, Error> {
            O::add_u128(self, other)
        }

        #[inline(always)]
        fn coefficients(
            self,
            samples: u32,
            sum: i64,
            sum_of_squares: u64,
            sum_of_cubes: i128,
        ) -> (Option<i32>, Option<i32>) {
            standardized_coefficients(samples, sum, sum_of_squares, sum_of_cubes, self)
        }
    }

    c0nst impl crate::sealed::FourthPowerSum<u128, I256> for U256 {
        #[inline(always)]
        fn square_sum(square: u64) -> u128 {
            square as u128
        }

        #[inline]
        fn add_power<O: [c0nst] OverflowPolicy>(self, fourth: u128) -> Result<Arithmetic<Self>, Error> {
            add_wide::<O>(self, U256::from_u128(fourth))
        }

        #[inline]
        fn add_sum<O: [c0nst] OverflowPolicy>(self, other: Self) -> Result<Arithmetic<Self>, Error> {
            add_wide::<O>(self, other)
        }

        #[inline]
        fn coefficients(
            self,
            samples: u32,
            sum: i64,
            sum_of_squares: u128,
            sum_of_cubes: I256,
        ) -> (Option<i32>, Option<i32>) {
            wide_coefficients(samples, sum, sum_of_squares, sum_of_cubes, self)
        }
    }
}

word_id!(
    HigherMomentsId<S: SampleWord, C: CounterWord>,
    "org.krabilorean/online/population-skewness-excess-kurtosis",
    [S::NAME, "-", C::NAME, "-q16"],
    "v1"
);

/// Semantic descriptor for signed-Q16 skewness (`samples >= 3`) and excess kurtosis (`samples >= 4`).
pub const fn higher_moments_descriptor<S: HigherMomentWord, C: CounterWord>() -> Descriptor {
    Descriptor {
        id: ComposedId::<HigherMomentsId<S, C>>::ID,
        history: History::Cumulative,
        representation: Representation::SignedQ {
            fractional_bits: 16,
        },
        minimum_samples: 3,
        complexity: Complexity::Constant,
        provenance: KRABILOREAN_ADAPTIVE_V1,
        unit: FieldUnit::Dimensionless,
        shape: &FieldShape::Record {
            components: &["skewness", "excess_kurtosis"],
        },
    }
}

/// Non-empty cumulative raw sums through order four and signed-Q16 skewness and excess kurtosis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HigherMomentsSnapshot<C: CounterWord, S: HigherMomentWord> {
    /// Accepted sample count.
    pub samples: C::NonZero,
    /// Raw sum (`2^-S::FRACTIONAL_BITS` sample units).
    pub sum: i64,
    /// Raw sum of squares (`2^(-2 * S::FRACTIONAL_BITS)` sample units).
    pub sum_of_squares: S::SquareSum,
    /// Raw sum of cubes (`2^(-3 * S::FRACTIONAL_BITS)` sample units).
    pub sum_of_cubes: S::CubeSum,
    /// Raw sum of fourth powers (`2^(-4 * S::FRACTIONAL_BITS)` sample units).
    pub sum_of_fourth_powers: S::FourthPowerSum,
    /// Population skewness in signed Q16, or `None` when `samples < 3`, zero variance, or saturated.
    pub skewness_q16: Option<i32>,
    /// Population excess kurtosis in signed Q16, or `None` when `samples < 4`, zero variance, or saturated.
    pub excess_kurtosis_q16: Option<i32>,
    /// Arithmetic and quantization quality.
    pub quality: Quality,
}

const _: () = assert!(
    core::mem::size_of::<Option<HigherMomentsSnapshot<u8, i16>>>()
        == core::mem::size_of::<HigherMomentsSnapshot<u8, i16>>()
        && core::mem::size_of::<Option<HigherMomentsSnapshot<u16, i16>>>()
            == core::mem::size_of::<HigherMomentsSnapshot<u16, i16>>()
        && core::mem::size_of::<Option<HigherMomentsSnapshot<u32, i16>>>()
            == core::mem::size_of::<HigherMomentsSnapshot<u32, i16>>()
        && core::mem::size_of::<Option<HigherMomentsSnapshot<u64, i16>>>()
            == core::mem::size_of::<HigherMomentsSnapshot<u64, i16>>()
        && core::mem::size_of::<Option<HigherMomentsSnapshot<u32, i32>>>()
            == core::mem::size_of::<HigherMomentsSnapshot<u32, i32>>()
);

/// Mergeable cumulative raw moments through order four up to [`MAX_PROVEN_HIGHER_MOMENT_SAMPLES`] samples.
///
/// ```
/// use krabilorean::online::HigherMoments;
/// use krabilorean::policy::Checked;
///
/// let mut moments = HigherMoments::<Checked, u32, i16>::new();
/// for sample in [-10_i16, 10, -10, 10] {
///     moments.update(sample)?;
/// }
/// let snap = moments.snapshot().expect("non-empty");
/// assert_eq!((snap.skewness_q16, snap.excess_kurtosis_q16), (Some(0), Some(-2 << 16)));
/// # Ok::<(), krabilorean::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HigherMoments<O, C, S: HigherMomentWord> {
    samples: C,
    accepted: u16,
    sum: i64,
    sum_of_squares: S::SquareSum,
    sum_of_cubes: S::CubeSum,
    sum_of_fourth_powers: S::FourthPowerSum,
    quality: Quality,
    policy: PhantomData<fn() -> O>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct HigherMomentsDelta<C, S: HigherMomentWord> {
    samples: C,
    accepted: u16,
    sum: i64,
    sum_of_squares: S::SquareSum,
    sum_of_cubes: S::CubeSum,
    sum_of_fourth_powers: S::FourthPowerSum,
    quality: Quality,
}

impl<O, C: CounterWord, S: HigherMomentWord> HigherMoments<O, C, S> {
    /// Creates empty higher-moment state.
    pub const fn new() -> Self {
        const { assert!(S::BITS <= 32) };
        Self {
            samples: C::ZERO,
            accepted: 0,
            sum: 0,
            sum_of_squares: <S as MomentWord>::ZERO_SQUARE_SUM,
            sum_of_cubes: S::ZERO_CUBE_SUM,
            sum_of_fourth_powers: S::ZERO_FOURTH_POWER_SUM,
            quality: Quality::Complete,
            policy: PhantomData,
        }
    }

    /// Clears all cumulative state.
    pub const fn reset(&mut self) {
        self.samples = C::ZERO;
        self.accepted = 0;
        self.sum = 0;
        self.sum_of_squares = <S as MomentWord>::ZERO_SQUARE_SUM;
        self.sum_of_cubes = S::ZERO_CUBE_SUM;
        self.sum_of_fourth_powers = S::ZERO_FOURTH_POWER_SUM;
        self.quality = Quality::Complete;
    }

    /// Semantic descriptor for this estimator's skewness and excess-kurtosis output.
    pub const fn descriptor(&self) -> Descriptor {
        const { higher_moments_descriptor::<S, C>() }
    }
}

impl<O, C: CounterWord, S: HigherMomentWord> Default for HigherMoments<O, C, S> {
    fn default() -> Self {
        Self::new()
    }
}

c0nst::c0nst! {
    impl<O: OverflowPolicy, C: CounterWord, S: HigherMomentWord> HigherMoments<O, C, S> {
        /// Accepts one sample transactionally; returns [`Error::CapacityExceeded`] past `2^14` accepted samples even when saturating.
        #[allow(clippy::question_mark)]
        pub c0nst fn update(&mut self, sample: S) -> Result<(), Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] HigherMomentWord,
            S::SquareSum: [c0nst] Accumulator,
            S::CubeSum: [c0nst] crate::sealed::CubeSum,
            S::FourthPowerSum: [c0nst] crate::sealed::FourthPowerSum<S::SquareSum, S::CubeSum>,
        {
            let delta = match self.prepare(sample) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            self.commit(delta);
            Ok(())
        }

        /// Appends a newer summary transactionally; returns [`Error::CapacityExceeded`] past `2^14` accepted samples even when saturating.
        #[allow(clippy::question_mark)]
        pub c0nst fn merge(&mut self, newer: &Self) -> Result<(), Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] HigherMomentWord,
            S::SquareSum: [c0nst] Accumulator,
            S::CubeSum: [c0nst] crate::sealed::CubeSum,
            S::FourthPowerSum: [c0nst] crate::sealed::FourthPowerSum<S::SquareSum, S::CubeSum>,
        {
            let delta = match self.prepare_merge(newer) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            self.commit_merge(delta);
            Ok(())
        }

        /// Returns `None` when empty; always marks [`Quality::Approximate`] for the Q16 moments.
        pub c0nst fn snapshot(&self) -> Option<HigherMomentsSnapshot<C, S>>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] HigherMomentWord,
            S::FourthPowerSum: [c0nst] crate::sealed::FourthPowerSum<S::SquareSum, S::CubeSum>,
        {
            let Some(samples) = self.samples.into_nonzero() else {
                return None;
            };
            let (skewness_q16, excess_kurtosis_q16) = if self.quality.is_saturated() {
                (None, None)
            } else {
                crate::sealed::FourthPowerSum::coefficients(
                    self.sum_of_fourth_powers,
                    self.accepted as u32,
                    self.sum,
                    self.sum_of_squares,
                    self.sum_of_cubes,
                )
            };
            Some(HigherMomentsSnapshot {
                samples,
                sum: self.sum,
                sum_of_squares: self.sum_of_squares,
                sum_of_cubes: self.sum_of_cubes,
                sum_of_fourth_powers: self.sum_of_fourth_powers,
                skewness_q16,
                excess_kurtosis_q16,
                quality: self.quality.combine(Quality::Approximate),
            })
        }

        #[inline]
        #[allow(clippy::question_mark)]
        pub(crate) c0nst fn prepare(&self, sample: S) -> Result<HigherMomentsDelta<C, S>, Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] HigherMomentWord,
            S::SquareSum: [c0nst] Accumulator,
            S::CubeSum: [c0nst] crate::sealed::CubeSum,
            S::FourthPowerSum: [c0nst] crate::sealed::FourthPowerSum<S::SquareSum, S::CubeSum>,
        {
            if self.accepted as u32 >= MAX_PROVEN_HIGHER_MOMENT_SAMPLES {
                return Err(Error::CapacityExceeded);
            }
            let samples = match C::add::<O>(self.samples, C::ONE) {
                Ok(samples) => samples,
                Err(error) => return Err(error),
            };
            let value = sample.to_i64();
            // `S::BITS <= 32`, so `|value| <= 2^32 - 1`, `x2 <= (2^32 - 1)^2 < 2^64`,
            // `|x3| < 2^96`, and `x4 < 2^128` without intermediate overflow.
            let mag = value.unsigned_abs();
            let x2 = mag * mag;
            let x3 = (value as i128) * (x2 as i128);
            let x4 = (x2 as u128) * (x2 as u128);
            let sum = match O::add_i64(self.sum, value) {
                Ok(sum) => sum,
                Err(error) => return Err(error),
            };
            let square_term =
                <S::FourthPowerSum as crate::sealed::FourthPowerSum<S::SquareSum, S::CubeSum>>::square_sum(x2);
            let squares = match <S::SquareSum as Accumulator>::add::<O>(self.sum_of_squares, square_term) {
                Ok(squares) => squares,
                Err(error) => return Err(error),
            };
            let cubes = match crate::sealed::CubeSum::add_cube::<O>(self.sum_of_cubes, x3) {
                Ok(cubes) => cubes,
                Err(error) => return Err(error),
            };
            let fourth = match crate::sealed::FourthPowerSum::add_power::<O>(self.sum_of_fourth_powers, x4) {
                Ok(fourth) => fourth,
                Err(error) => return Err(error),
            };
            let saturated = self.quality.is_saturated()
                || samples.saturated
                || sum.saturated
                || squares.saturated
                || cubes.saturated
                || fourth.saturated;
            Ok(HigherMomentsDelta {
                samples: samples.value,
                accepted: self.accepted + 1,
                sum: sum.value,
                sum_of_squares: squares.value,
                sum_of_cubes: cubes.value,
                sum_of_fourth_powers: fourth.value,
                quality: Quality::from_flags(false, saturated),
            })
        }

        pub(crate) const fn commit(&mut self, delta: HigherMomentsDelta<C, S>) {
            self.samples = delta.samples;
            self.accepted = delta.accepted;
            self.sum = delta.sum;
            self.sum_of_squares = delta.sum_of_squares;
            self.sum_of_cubes = delta.sum_of_cubes;
            self.sum_of_fourth_powers = delta.sum_of_fourth_powers;
            self.quality = delta.quality;
        }

        #[inline]
        #[allow(clippy::question_mark)]
        pub(crate) c0nst fn prepare_merge(&self, newer: &Self) -> Result<HigherMomentsDelta<C, S>, Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] HigherMomentWord,
            S::SquareSum: [c0nst] Accumulator,
            S::CubeSum: [c0nst] crate::sealed::CubeSum,
            S::FourthPowerSum: [c0nst] crate::sealed::FourthPowerSum<S::SquareSum, S::CubeSum>,
        {
            let accepted = (self.accepted as u32).saturating_add(newer.accepted as u32);
            if accepted > MAX_PROVEN_HIGHER_MOMENT_SAMPLES {
                return Err(Error::CapacityExceeded);
            }
            let samples = match C::add::<O>(self.samples, newer.samples) {
                Ok(samples) => samples,
                Err(error) => return Err(error),
            };
            let sum = match O::add_i64(self.sum, newer.sum) {
                Ok(sum) => sum,
                Err(error) => return Err(error),
            };
            let squares = match <S::SquareSum as Accumulator>::add::<O>(
                self.sum_of_squares,
                newer.sum_of_squares,
            ) {
                Ok(squares) => squares,
                Err(error) => return Err(error),
            };
            let cubes = match crate::sealed::CubeSum::add_sum::<O>(
                self.sum_of_cubes,
                newer.sum_of_cubes,
            ) {
                Ok(cubes) => cubes,
                Err(error) => return Err(error),
            };
            let fourth = match crate::sealed::FourthPowerSum::add_sum::<O>(
                self.sum_of_fourth_powers,
                newer.sum_of_fourth_powers,
            ) {
                Ok(fourth) => fourth,
                Err(error) => return Err(error),
            };
            let saturated = self.quality.is_saturated()
                || newer.quality.is_saturated()
                || samples.saturated
                || sum.saturated
                || squares.saturated
                || cubes.saturated
                || fourth.saturated;
            Ok(HigherMomentsDelta {
                samples: samples.value,
                accepted: accepted as u16,
                sum: sum.value,
                sum_of_squares: squares.value,
                sum_of_cubes: cubes.value,
                sum_of_fourth_powers: fourth.value,
                quality: Quality::from_flags(false, saturated),
            })
        }

        pub(crate) const fn commit_merge(&mut self, delta: HigherMomentsDelta<C, S>) {
            self.commit(delta);
        }
    }

    c0nst impl<O, C, S> Slot<S> for HigherMoments<O, C, S>
    where
        O: [c0nst] OverflowPolicy,
        C: [c0nst] CounterWord,
        S: [c0nst] HigherMomentWord,
        S::SquareSum: [c0nst] Accumulator,
        S::CubeSum: [c0nst] crate::sealed::CubeSum,
        S::FourthPowerSum: [c0nst] crate::sealed::FourthPowerSum<S::SquareSum, S::CubeSum>,
    {
        type Delta = HigherMomentsDelta<C, S>;
        type Snapshot<'a>
            = Option<HigherMomentsSnapshot<C, S>>
        where
            Self: 'a;

        fn prepare(&self, sample: S) -> Result<Self::Delta, Error> {
            self.prepare(sample)
        }

        fn commit(&mut self, delta: Self::Delta) {
            self.commit(delta);
        }

        fn snapshot(&self) -> Self::Snapshot<'_> {
            HigherMoments::snapshot(self)
        }

        fn reset(&mut self) {
            HigherMoments::reset(self);
        }
    }

    c0nst impl<O, C, S> MergeSlot<S> for HigherMoments<O, C, S>
    where
        O: [c0nst] OverflowPolicy,
        C: [c0nst] CounterWord,
        S: [c0nst] HigherMomentWord,
        S::SquareSum: [c0nst] Accumulator,
        S::CubeSum: [c0nst] crate::sealed::CubeSum,
        S::FourthPowerSum: [c0nst] crate::sealed::FourthPowerSum<S::SquareSum, S::CubeSum>,
    {
        type MergeDelta = HigherMomentsDelta<C, S>;

        fn prepare_merge(&self, newer: &Self) -> Result<Self::MergeDelta, Error> {
            self.prepare_merge(newer)
        }

        fn commit_merge(&mut self, delta: Self::MergeDelta) {
            self.commit_merge(delta);
        }
    }
}

const fn standardized_coefficients(
    samples: u32,
    sum: i64,
    sum_of_squares: u64,
    sum_of_cubes: i128,
    sum_of_fourth_powers: u128,
) -> (Option<i32>, Option<i32>) {
    if samples < 3 {
        return (None, None);
    }
    let n = samples as i128;
    let s1 = sum as i128;
    let s2 = sum_of_squares as i128;
    let s3 = sum_of_cubes;
    // `S4 < 2^78` for 8- and 16-bit words at `N <= 2^14`.
    let s4 = sum_of_fourth_powers as i128;
    let n2 = n.wrapping_mul(n);
    let s1_2 = s1.wrapping_mul(s1);

    let c2 = n.wrapping_mul(s2).wrapping_sub(s1_2);
    if c2 <= 0 {
        return (None, None);
    }
    let c3 = n2
        .wrapping_mul(s3)
        .wrapping_sub(n.wrapping_mul(s1).wrapping_mul(s2).wrapping_mul(3))
        .wrapping_add(s1_2.wrapping_mul(s1).wrapping_mul(2));

    let c2_u = c2 as u128;
    // `1 <= c2 < 2^58`, so `2^16 <= root_q16 < 2^45` and `1 <= c2_u * root_q16 < 2^103`.
    let root_q16 = isqrt(c2_u << 32);
    let skew_denominator = NonZeroU128::MIN.saturating_add(c2_u.wrapping_mul(root_q16) - 1);
    let (skew_quotient, _) = divide_u128(c3.unsigned_abs() << 32, skew_denominator);
    // `|skewness| < sqrt(N) <= 2^7`, so its Q16 magnitude fits `i32`.
    let skew_magnitude = skew_quotient as i32;
    let skewness = if c3 < 0 {
        skew_magnitude.wrapping_neg()
    } else {
        skew_magnitude
    };

    if samples < 4 {
        return (Some(skewness), None);
    }
    let c4 = n2
        .wrapping_mul(n)
        .wrapping_mul(s4)
        .wrapping_sub(n2.wrapping_mul(s1).wrapping_mul(s3).wrapping_mul(4))
        .wrapping_add(n.wrapping_mul(s1_2).wrapping_mul(s2).wrapping_mul(6))
        .wrapping_sub(s1_2.wrapping_mul(s1_2).wrapping_mul(3));
    // `1 <= c2^2 < 2^120` and `c4 = N^3 * sum((x - mean)^4) >= 0`.
    let kurtosis_denominator = NonZeroU128::MIN.saturating_add(c2_u.wrapping_mul(c2_u) - 1);
    let kurtosis_q16 = ratio_uq16(c4 as u128, kurtosis_denominator);
    let excess = (kurtosis_q16 as i32).wrapping_sub(3 << 16);
    (Some(skewness), Some(excess))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SignedWide {
    negative: bool,
    magnitude: U256,
}

impl SignedWide {
    #[inline]
    const fn new(negative: bool, magnitude: U256) -> Self {
        Self {
            negative: negative && !(magnitude.high == 0 && magnitude.low == 0),
            magnitude,
        }
    }

    #[inline]
    const fn combine(self, other: Self, add: bool) -> Self {
        let other_negative = other.negative == add;
        if self.negative == other_negative {
            return Self::new(self.negative, self.magnitude.wrapping_add(other.magnitude));
        }
        if self.magnitude.high > other.magnitude.high
            || (self.magnitude.high == other.magnitude.high
                && self.magnitude.low >= other.magnitude.low)
        {
            Self::new(self.negative, self.magnitude.wrapping_sub(other.magnitude))
        } else {
            Self::new(other_negative, other.magnitude.wrapping_sub(self.magnitude))
        }
    }
}

#[inline]
const fn wide_coefficients(
    samples: u32,
    sum: i64,
    sum_of_squares: u128,
    sum_of_cubes: I256,
    sum_of_fourth_powers: U256,
) -> (Option<i32>, Option<i32>) {
    if samples < 3 {
        return (None, None);
    }
    let n = samples as u128;
    let s1 = sum.unsigned_abs() as u128;
    let s1_negative = sum < 0;
    let s3 = sum_of_cubes.unsigned_abs();
    let s3_negative = sum_of_cubes.is_negative();
    let n2 = n.wrapping_mul(n);
    let s1_2 = s1.wrapping_mul(s1);

    // `N * S2 - S1^2 = sum_{i < j} (x_i - x_j)^2 >= 0`; zero iff all samples are equal.
    let c2 = n.wrapping_mul(sum_of_squares).wrapping_sub(s1_2);
    if c2 == 0 {
        return (None, None);
    }

    let c3 = SignedWide::new(s3_negative, mul_u128(s3, n2))
        .combine(
            SignedWide::new(
                s1_negative,
                widening_mul(n.wrapping_mul(s1).wrapping_mul(3), sum_of_squares),
            ),
            false,
        )
        .combine(
            SignedWide::new(s1_negative, mul_u128(widening_mul(s1_2, s1), 2)),
            true,
        );

    let root_q16 = isqrt(c2 << 32);
    let skew_magnitude = bounded_quotient(
        &mut [c3.magnitude.wrapping_shl(32), widening_mul(c2, root_q16)],
        32,
    ) as i32;
    let skewness = if c3.negative {
        skew_magnitude.wrapping_neg()
    } else {
        skew_magnitude
    };

    if samples < 4 {
        return (Some(skewness), None);
    }
    let n3 = n2.wrapping_mul(n);
    let c4 = SignedWide::new(false, mul_u128(sum_of_fourth_powers, n3))
        .combine(
            SignedWide::new(
                s1_negative != s3_negative,
                mul_u128(s3, n2.wrapping_mul(s1).wrapping_mul(4)),
            ),
            false,
        )
        .combine(
            SignedWide::new(
                false,
                mul_u128(widening_mul(s1_2, sum_of_squares), n.wrapping_mul(6)),
            ),
            true,
        )
        .combine(
            SignedWide::new(false, mul_u128(widening_mul(s1_2, s1_2), 3)),
            false,
        );
    let kurtosis_q16 = bounded_quotient(
        &mut [c4.magnitude.wrapping_shl(16), widening_mul(c2, c2)],
        32,
    ) as i32;
    (Some(skewness), Some(kurtosis_q16.wrapping_sub(3 << 16)))
}

/// `left * right` as a `U256`, through [`widening_mul_in_place`].
#[inline(always)]
const fn widening_mul(left: u128, right: u128) -> U256 {
    let mut words = [left, right];
    widening_mul_in_place(&mut words);
    let [low, high] = words;
    U256 { high, low }
}

/// `value * factor` modulo `2^256`, with the low word's product through [`widening_mul_in_place`].
#[inline(always)]
const fn mul_u128(value: U256, factor: u128) -> U256 {
    let low = widening_mul(value.low, factor);
    U256 {
        high: value.high.wrapping_mul(factor).wrapping_add(low.high),
        low: low.low,
    }
}

/// Replaces `[left, right]` with the low and high words of `left * right`.
#[cfg_attr(target_arch = "avr", inline(never))]
#[cfg_attr(not(target_arch = "avr"), inline(always))]
const fn widening_mul_in_place(words: &mut [u128; 2]) {
    // Out-of-line &mut workaround for AVR code-size and stack-arg bug (llvm#240184).
    let [left, right] = *words;
    let product = U256::widening_mul(left, right);
    *words = [product.low, product.high];
}

/// `floor(numerator * 2^16 / denominator)` for `numerator / denominator < 2^16`.
const fn ratio_uq16(numerator: u128, denominator: NonZeroU128) -> u32 {
    let (whole, mut remainder) = divide_u128(numerator, denominator);
    let denominator = denominator.get();
    let mut fraction = 0_u32;
    let mut step = 0_u32;
    // Comparing against `denominator - remainder` avoids forming `2 * remainder` when it exceeds `u128`.
    while step < 16 {
        fraction <<= 1;
        let complement = denominator.wrapping_sub(remainder);
        if remainder >= complement {
            remainder = remainder.wrapping_sub(complement);
            fraction |= 1;
        } else {
            remainder = remainder.wrapping_mul(2);
        }
        step += 1;
    }
    ((whole as u32) << 16) | fraction
}

#[cfg(test)]
mod tests {
    use core::cmp::Ordering;
    use core::marker::PhantomData;
    use core::num::NonZeroU128;

    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};

    use super::{
        HigherMomentWord, HigherMoments, HigherMomentsSnapshot, I256,
        MAX_PROVEN_HIGHER_MOMENT_SAMPLES, MergeSlot, SignedWide, Slot, U256, add_signed_wide,
        add_wide, fourth_term_bits, higher_moment_power_sum_bits, mul_u128, ratio_uq16,
        shifted_second_term_bits, shifted_third_term_bits, standardized_coefficients,
        wide_coefficients, widening_mul,
    };
    use crate::policy::{Checked, CounterWord, OverflowPolicy, Saturating};
    use crate::sample::SampleWord;
    use crate::{Error, Quality};

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Big {
        negative: bool,
        limbs: Vec<u32>,
    }

    impl Big {
        fn zero() -> Self {
            Self {
                negative: false,
                limbs: Vec::new(),
            }
        }

        fn from_u128(mut value: u128) -> Self {
            let mut limbs = Vec::new();
            while value != 0 {
                limbs.push(value as u32);
                value >>= 32;
            }
            Self {
                negative: false,
                limbs,
            }
        }

        fn from_i128(value: i128) -> Self {
            let mut big = Self::from_u128(value.unsigned_abs());
            big.negative = value < 0 && !big.limbs.is_empty();
            big
        }

        fn normalized(mut self) -> Self {
            while self.limbs.last() == Some(&0) {
                self.limbs.pop();
            }
            if self.limbs.is_empty() {
                self.negative = false;
            }
            self
        }

        fn compare_magnitude(left: &[u32], right: &[u32]) -> Ordering {
            left.len()
                .cmp(&right.len())
                .then_with(|| left.iter().rev().cmp(right.iter().rev()))
        }

        fn add_magnitude(left: &[u32], right: &[u32]) -> Vec<u32> {
            let mut out = Vec::with_capacity(left.len().max(right.len()) + 1);
            let mut carry = 0_u64;
            for index in 0..left.len().max(right.len()) {
                let sum = u64::from(*left.get(index).unwrap_or(&0))
                    + u64::from(*right.get(index).unwrap_or(&0))
                    + carry;
                out.push(sum as u32);
                carry = sum >> 32;
            }
            out.push(carry as u32);
            out
        }

        fn sub_magnitude(left: &[u32], right: &[u32]) -> Vec<u32> {
            let mut out = Vec::with_capacity(left.len());
            let mut borrow = 0_i64;
            for (index, &limb) in left.iter().enumerate() {
                let mut difference =
                    i64::from(limb) - i64::from(*right.get(index).unwrap_or(&0)) - borrow;
                borrow = 0;
                if difference < 0 {
                    difference += 1 << 32;
                    borrow = 1;
                }
                out.push(difference as u32);
            }
            assert_eq!(borrow, 0);
            out
        }

        fn add(&self, other: &Self) -> Self {
            if self.negative == other.negative {
                return Self {
                    negative: self.negative,
                    limbs: Self::add_magnitude(&self.limbs, &other.limbs),
                }
                .normalized();
            }
            match Self::compare_magnitude(&self.limbs, &other.limbs) {
                Ordering::Less => Self {
                    negative: other.negative,
                    limbs: Self::sub_magnitude(&other.limbs, &self.limbs),
                },
                _ => Self {
                    negative: self.negative,
                    limbs: Self::sub_magnitude(&self.limbs, &other.limbs),
                },
            }
            .normalized()
        }

        fn negated(&self) -> Self {
            Self {
                negative: !self.negative,
                limbs: self.limbs.clone(),
            }
            .normalized()
        }

        fn sub(&self, other: &Self) -> Self {
            self.add(&other.negated())
        }

        fn mul(&self, other: &Self) -> Self {
            let mut out = vec![0_u32; self.limbs.len() + other.limbs.len() + 1];
            for (i, &left) in self.limbs.iter().enumerate() {
                let mut carry = 0_u64;
                for (j, &right) in other.limbs.iter().enumerate() {
                    let value = u64::from(out[i + j]) + u64::from(left) * u64::from(right) + carry;
                    out[i + j] = value as u32;
                    carry = value >> 32;
                }
                let mut k = i + other.limbs.len();
                while carry != 0 {
                    let value = u64::from(out[k]) + carry;
                    out[k] = value as u32;
                    carry = value >> 32;
                    k += 1;
                }
            }
            Self {
                negative: self.negative != other.negative,
                limbs: out,
            }
            .normalized()
        }

        fn pow(&self, power: u32) -> Self {
            (0..power).fold(Self::from_u128(1), |product, _| product.mul(self))
        }

        fn shl(&self, bits: u32) -> Self {
            self.mul(&Self::from_u128(1).mul_power_of_two(bits))
        }

        fn mul_power_of_two(&self, bits: u32) -> Self {
            let mut limbs = vec![0_u32; (bits / 32) as usize];
            limbs.extend_from_slice(&self.limbs);
            let shifted = Self {
                negative: self.negative,
                limbs,
            };
            shifted.mul(&Self::from_u128(1 << (bits % 32)))
        }

        fn exact_div_small(&self, divisor: u32) -> Self {
            let mut out = vec![0_u32; self.limbs.len()];
            let mut remainder = 0_u64;
            for index in (0..self.limbs.len()).rev() {
                let value = (remainder << 32) | u64::from(self.limbs[index]);
                out[index] = (value / u64::from(divisor)) as u32;
                remainder = value % u64::from(divisor);
            }
            assert_eq!(remainder, 0);
            Self {
                negative: self.negative,
                limbs: out,
            }
            .normalized()
        }

        fn to_u128(&self) -> u128 {
            assert!(!self.negative && self.limbs.len() <= 4);
            self.limbs
                .iter()
                .rev()
                .fold(0_u128, |value, &limb| (value << 32) | u128::from(limb))
        }
    }

    fn floor_quotient(numerator: &Big, denominator: &Big) -> u64 {
        let (mut low, mut high) = (0_u64, 1_u64 << 40);
        while high - low > 1 {
            let middle = low + (high - low) / 2;
            if Big::compare_magnitude(
                &denominator.mul(&Big::from_u128(middle.into())).limbs,
                &numerator.limbs,
            ) == Ordering::Greater
            {
                high = middle;
            } else {
                low = middle;
            }
        }
        low
    }

    fn floor_sqrt(value: u128) -> u128 {
        let (mut low, mut high) = (0_u128, 1_u128 << 64);
        while high - low > 1 {
            let middle = low + (high - low) / 2;
            match middle.checked_mul(middle) {
                Some(square) if square <= value => low = middle,
                _ => high = middle,
            }
        }
        low
    }

    struct Expected {
        sums: [Big; 4],
        skewness_q16: Option<i32>,
        excess_kurtosis_q16: Option<i32>,
    }

    /// Independent two-pass deviation oracle: `sum((N * x - S1)^k) / N == c_k` for `k = 2, 3, 4`.
    fn oracle(values: &[i64]) -> Expected {
        let n = values.len() as u32;
        let sums = [1, 2, 3, 4].map(|power| {
            values.iter().fold(Big::zero(), |sum, &x| {
                sum.add(&Big::from_i128(x.into()).pow(power))
            })
        });
        let mut expected = Expected {
            sums,
            skewness_q16: None,
            excess_kurtosis_q16: None,
        };
        if n < 3 {
            return expected;
        }
        let n_big = Big::from_u128(n.into());
        let deviations: Vec<Big> = values
            .iter()
            .map(|&x| n_big.mul(&Big::from_i128(x.into())).sub(&expected.sums[0]))
            .collect();
        let central = |power: u32| {
            deviations
                .iter()
                .fold(Big::zero(), |sum, d| sum.add(&d.pow(power)))
                .exact_div_small(n)
        };
        let c2 = central(2);
        if c2.limbs.is_empty() {
            return expected;
        }
        let c3 = central(3);
        let root = floor_sqrt(c2.shl(32).to_u128());
        let magnitude = Big {
            negative: false,
            limbs: c3.limbs.clone(),
        };
        let skew = floor_quotient(&magnitude.shl(32), &c2.mul(&Big::from_u128(root)));
        let skew = i32::try_from(skew).expect("skewness fits i32");
        expected.skewness_q16 = Some(if c3.negative { -skew } else { skew });
        if n < 4 {
            return expected;
        }
        let c4 = central(4);
        assert!(!c4.negative);
        let kurtosis = floor_quotient(&c4.shl(16), &c2.mul(&c2));
        expected.excess_kurtosis_q16 =
            Some(i32::try_from(i64::try_from(kurtosis).unwrap() - (3 << 16)).unwrap());
        expected
    }

    fn unsigned_to_big(value: U256) -> Big {
        Big::from_u128(value.high)
            .mul_power_of_two(128)
            .add(&Big::from_u128(value.low))
    }

    fn signed_to_big(value: I256) -> Big {
        let magnitude = unsigned_to_big(value.unsigned_abs());
        if value.is_negative() {
            magnitude.negated()
        } else {
            magnitude
        }
    }

    fn check_expected<S: HigherMomentWord>(
        snapshot: &HigherMomentsSnapshot<u32, S>,
        expected: &Expected,
        len: usize,
        label: &str,
    ) {
        let context = format!("{} {label} after {len} samples", S::NAME);
        assert_eq!(snapshot.samples.get() as usize, len, "{context}");
        assert_eq!(
            Big::from_i128(snapshot.sum.into()),
            expected.sums[0],
            "{context}: sum"
        );
        assert_eq!(
            Big::from_u128(snapshot.sum_of_squares.into()),
            expected.sums[1],
            "{context}: squares"
        );
        assert_eq!(
            signed_to_big(snapshot.sum_of_cubes.into()),
            expected.sums[2],
            "{context}: cubes"
        );
        assert_eq!(
            unsigned_to_big(snapshot.sum_of_fourth_powers.into()),
            expected.sums[3],
            "{context}: fourth"
        );
        assert_eq!(
            snapshot.skewness_q16, expected.skewness_q16,
            "{context}: skewness"
        );
        assert_eq!(
            snapshot.excess_kurtosis_q16, expected.excess_kurtosis_q16,
            "{context}: kurtosis"
        );
        assert_eq!(snapshot.quality, Quality::Approximate, "{context}: quality");
    }

    fn streams<S: SampleWord>() -> Vec<(&'static str, Vec<i64>)> {
        let (min, max) = (S::MIN.to_i64(), S::MAX.to_i64());
        let span = max - min;
        let mid = min + span / 2;
        let mut random = Vec::new();
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..48 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            random.push(min + ((state >> 11) % (span as u64 + 1)) as i64);
        }
        vec![
            (
                "alternating extremes",
                (0..24)
                    .map(|i| if i % 2 == 0 { min } else { max })
                    .collect(),
            ),
            ("one impulse at maximum", {
                let mut v = vec![min; 31];
                v.push(max);
                v
            }),
            ("one impulse at minimum", {
                let mut v = vec![max; 31];
                v.push(min);
                v
            }),
            ("constant maximum", vec![max; 9]),
            ("constant minimum", vec![min; 9]),
            (
                "near-constant at maximum",
                (0..17).map(|i| max - i64::from(i % 3 == 0)).collect(),
            ),
            (
                "near-constant at mid-range",
                (0..17).map(|i| mid + i64::from(i % 5 == 0)).collect(),
            ),
            (
                "ramp over span",
                (0..33).map(|i| min + span / 32 * i).collect(),
            ),
            (
                "regime change",
                (0..32)
                    .map(|i| {
                        if i < 20 {
                            mid
                        } else {
                            max - i64::from(i % 2 == 1)
                        }
                    })
                    .collect(),
            ),
            ("pseudo-random", random),
        ]
    }

    fn sweep_streams<S: HigherMomentWord>() {
        let mut empty = HigherMoments::<Checked, u32, S>::default();
        assert_eq!(empty.snapshot(), None);
        empty.update(S::MIN).unwrap();
        assert!(empty.snapshot().is_some());
        empty.reset();
        assert_eq!(empty.snapshot(), None);

        for (label, values) in streams::<S>() {
            let words: Vec<S> = values
                .iter()
                .map(|&v| S::try_from_i64(v).unwrap())
                .collect();
            let mut whole = HigherMoments::<Checked, u32, S>::new();
            for (count, &word) in words.iter().enumerate() {
                whole.update(word).unwrap();
                let expected = oracle(&values[..=count]);
                let snapshot = whole.snapshot().expect("non-empty");
                check_expected(&snapshot, &expected, count + 1, label);
            }
            for split in 0..=words.len() {
                let mut left = HigherMoments::<Checked, u32, S>::new();
                let mut right = HigherMoments::<Checked, u32, S>::new();
                for &word in &words[..split] {
                    left.update(word).unwrap();
                }
                for &word in &words[split..] {
                    right.update(word).unwrap();
                }
                left.merge(&right).unwrap();
                assert_eq!(left, whole, "{} {label}: merge at {split}", S::NAME);
            }
        }
    }

    fn check_capacity_bound<S: HigherMomentWord>() {
        let (min, max) = (S::MIN, S::MAX);
        let cap = MAX_PROVEN_HIGHER_MOMENT_SAMPLES as usize;
        let larger = if min.to_i64().unsigned_abs() > max.to_i64().unsigned_abs() {
            min
        } else {
            max
        };
        let other = if larger == min { max } else { min };
        let values: Vec<S> = (0..cap)
            .map(|i| if i % 64 == 0 { other } else { larger })
            .collect();
        let raw: Vec<i64> = values.iter().map(|v| v.to_i64()).collect();
        let expected = oracle(&raw);

        fn run_policy<S: HigherMomentWord, O: OverflowPolicy + PartialEq + core::fmt::Debug>(
            values: &[S],
            expected: &Expected,
            larger: S,
            other: S,
        ) {
            let cap = values.len();
            let mut full = HigherMoments::<O, u32, S>::new();
            let mut half = HigherMoments::<O, u32, S>::new();
            let mut rest = HigherMoments::<O, u32, S>::new();
            for (index, &value) in values.iter().enumerate() {
                full.update(value).unwrap();
                if index < cap / 2 {
                    half.update(value).unwrap();
                } else {
                    rest.update(value).unwrap();
                }
            }
            let snapshot = full.snapshot().expect("non-empty");
            check_expected(&snapshot, expected, cap, "at capacity");
            let mut merged = half;
            merged.merge(&rest).unwrap();
            assert_eq!(merged, full);

            let before = full;
            assert_eq!(full.update(larger), Err(Error::CapacityExceeded));
            assert_eq!(full, before);
            let mut one = HigherMoments::<O, u32, S>::new();
            one.update(other).unwrap();
            assert_eq!(full.merge(&one), Err(Error::CapacityExceeded));
            assert_eq!(full, before);
        }

        run_policy::<S, Checked>(&values, &expected, larger, other);
        run_policy::<S, Saturating>(&values, &expected, larger, other);
    }

    #[test]
    fn out_of_line_products_match_the_wide_type() {
        let a = U256 {
            high: 3,
            low: u128::MAX,
        };
        assert_eq!(mul_u128(a, 6), a.checked_mul_u128(6).unwrap());
        assert_eq!(
            mul_u128(U256::MAX, 2),
            U256 {
                high: u128::MAX,
                low: u128::MAX - 1,
            }
        );
        for (left, right) in [
            (0, u128::MAX),
            (u128::MAX, u128::MAX),
            (1 << 64, 1 << 64),
            (3, 5),
        ] {
            assert_eq!(widening_mul(left, right), U256::widening_mul(left, right));
        }
    }

    #[test]
    fn every_sample_word_matches_the_big_integer_oracle() {
        sweep_streams::<i8>();
        sweep_streams::<i16>();
        sweep_streams::<i32>();
        sweep_streams::<u8>();
        sweep_streams::<u16>();
        sweep_streams::<u32>();
        sweep_streams::<FixedI8<U4>>();
        sweep_streams::<FixedI16<U8>>();
        sweep_streams::<FixedI32<U16>>();
        sweep_streams::<FixedU8<U4>>();
        sweep_streams::<FixedU16<U8>>();
        sweep_streams::<FixedU32<U16>>();

        check_capacity_bound::<i8>();
        check_capacity_bound::<u16>();
        check_capacity_bound::<i32>();
        check_capacity_bound::<FixedU32<U16>>();
    }

    #[test]
    fn wide_and_signed_wide_helpers_cover_all_branches() {
        let one = I256::from_i128(1);
        let minus_one = I256::from_i128(-1);
        assert_eq!(
            add_signed_wide::<Checked>(I256::MAX, one),
            Err(Error::Overflow)
        );
        assert_eq!(
            add_signed_wide::<Checked>(I256::MIN, minus_one),
            Err(Error::Overflow)
        );
        let high = add_signed_wide::<Saturating>(I256::MAX, one).unwrap();
        assert_eq!((high.value, high.saturated), (I256::MAX, true));
        let low = add_signed_wide::<Saturating>(I256::MIN, minus_one).unwrap();
        assert_eq!((low.value, low.saturated), (I256::MIN, true));
        let fine = add_signed_wide::<Saturating>(I256::MAX, minus_one).unwrap();
        assert!(!fine.saturated);

        assert_eq!(
            add_wide::<Checked>(U256::MAX, U256::from_u128(1)),
            Err(Error::Overflow)
        );
        let pinned = add_wide::<Saturating>(U256::MAX, U256::from_u128(1)).unwrap();
        assert_eq!((pinned.value, pinned.saturated), (U256::MAX, true));

        let zero = SignedWide::new(true, U256::ZERO);
        assert!(!zero.negative);
        let high_a = SignedWide::new(false, U256 { high: 2, low: 5 });
        let high_b = SignedWide::new(false, U256 { high: 1, low: 9 });
        let same_high_a = SignedWide::new(false, U256 { high: 2, low: 9 });
        let same_high_b = SignedWide::new(false, U256 { high: 2, low: 5 });
        assert_eq!(
            high_a.combine(high_b, false),
            SignedWide::new(
                false,
                U256 {
                    high: 0,
                    low: u128::MAX - 3
                }
            )
        );
        assert_eq!(
            high_b.combine(high_a, false),
            SignedWide::new(
                true,
                U256 {
                    high: 0,
                    low: u128::MAX - 3
                }
            )
        );
        assert_eq!(
            same_high_a.combine(same_high_b, false),
            SignedWide::new(false, U256 { high: 0, low: 4 })
        );
        assert_eq!(
            same_high_b.combine(same_high_a, false),
            SignedWide::new(true, U256 { high: 0, low: 4 })
        );
    }

    #[test]
    fn narrow_and_wide_derivations_agree_across_streams_and_extremes() {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut streams: [Vec<i64>; 6] = Default::default();
        for index in 0..120 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            streams[0].push(i64::from(state as i16));
            streams[1].push(i64::from(state as u16));
            streams[2].push(if index % 2 == 0 { -32_768 } else { 32_767 });
            streams[3].push(if index % 50 == 0 { 0 } else { 65_535 });
            streams[4].push(i64::from((state % 7) as i16) - 3);
            streams[5].push(if index % 3 == 0 { -32_768 } else { -32_767 });
        }
        for stream in &streams {
            let (mut sum, mut squares, mut cubes, mut fourth) = (0_i64, 0_u64, 0_i128, 0_u128);
            for (count, &x) in stream.iter().enumerate() {
                let x = i128::from(x);
                sum += x as i64;
                squares += (x * x) as u64;
                cubes += x * x * x;
                fourth += (x * x * x * x) as u128;
                let samples = count as u32 + 1;
                assert_eq!(
                    wide_coefficients(
                        samples,
                        sum,
                        u128::from(squares),
                        I256::from_i128(cubes),
                        U256::from_u128(fourth),
                    ),
                    standardized_coefficients(samples, sum, squares, cubes, fourth),
                );
            }
        }

        let count = MAX_PROVEN_HIGHER_MOMENT_SAMPLES;
        for (low, high, low_count) in [
            (-128_i64, 127_i64, count / 2),
            (0, 255, count / 2),
            (-32_768, 32_767, count / 2),
            (0, 65_535, count / 2),
            (-32_768, 32_767, 1),
            (-32_768, 32_767, count - 1),
            (0, 65_535, 1),
        ] {
            let high_count = count - low_count;
            let (l, h) = (i128::from(low), i128::from(high));
            let sum = (l * i128::from(low_count) + h * i128::from(high_count)) as i64;
            let squares =
                (l * l) as u64 * u64::from(low_count) + (h * h) as u64 * u64::from(high_count);
            let cubes = l * l * l * i128::from(low_count) + h * h * h * i128::from(high_count);
            let fourth = (l * l * l * l) as u128 * u128::from(low_count)
                + (h * h * h * h) as u128 * u128::from(high_count);
            let narrow = standardized_coefficients(count, sum, squares, cubes, fourth);
            assert!(matches!(narrow, (Some(_), Some(_))));
            assert_eq!(
                narrow,
                wide_coefficients(
                    count,
                    sum,
                    u128::from(squares),
                    I256::from_i128(cubes),
                    U256::from_u128(fourth),
                ),
            );
        }
    }

    #[test]
    fn ratio_uq16_and_32_bit_extremes_match_closed_form() {
        let ratio = |n: u128, d: u128| ratio_uq16(n, NonZeroU128::new(d).unwrap());
        assert_eq!(ratio(u128::from(u32::MAX), 65_536), u32::MAX);
        assert_eq!(ratio(7, 2), 7 << 15);
        assert_eq!(ratio(1, 3), 21_845);
        assert_eq!(ratio(u128::MAX - 1, u128::MAX), 65_535);
        assert_eq!(ratio(u128::MAX, u128::MAX), 1 << 16);

        fn coefficients(low: i64, high: i64, low_count: u32) -> (Option<i32>, Option<i32>) {
            let count = MAX_PROVEN_HIGHER_MOMENT_SAMPLES;
            let high_count = count - low_count;
            let (low, high) = (i128::from(low), i128::from(high));
            let sum = low * i128::from(low_count) + high * i128::from(high_count);
            let square = |x: i128| x.unsigned_abs() * x.unsigned_abs();
            let squares =
                square(low) * u128::from(low_count) + square(high) * u128::from(high_count);
            let cubes = low * low * low * i128::from(low_count)
                + high * high * high * i128::from(high_count);
            let fourth = U256::widening_mul(square(low), square(low))
                .checked_mul_u128(u128::from(low_count))
                .unwrap()
                .checked_add(
                    U256::widening_mul(square(high), square(high))
                        .checked_mul_u128(u128::from(high_count))
                        .unwrap(),
                )
                .unwrap();
            wide_coefficients(
                count,
                i64::try_from(sum).unwrap(),
                squares,
                I256::from_i128(cubes),
                fourth,
            )
        }
        let half = MAX_PROVEN_HIGHER_MOMENT_SAMPLES / 2;
        let even = (Some(0), Some(-2 << 16));
        assert_eq!(
            coefficients(i64::from(i32::MIN), i64::from(i32::MAX), half),
            even
        );
        assert_eq!(coefficients(0, i64::from(u32::MAX), half), even);
        let skewed = 8_387_839;
        let excess = 1_073_414_148;
        assert_eq!(
            coefficients(i64::from(i32::MIN), i64::from(i32::MAX), 1),
            (Some(-skewed), Some(excess))
        );
        assert_eq!(
            coefficients(0, i64::from(u32::MAX), MAX_PROVEN_HIGHER_MOMENT_SAMPLES - 1),
            (Some(skewed), Some(excess))
        );
    }

    #[test]
    fn checked_rollbacks_saturation_counter_widths_and_slot_delegation_hold() {
        assert_eq!(higher_moment_power_sum_bits(16, 4), 78);
        assert_eq!(higher_moment_power_sum_bits(32, 4), 142);
        assert_eq!(higher_moment_power_sum_bits(u32::MAX, 4), u32::MAX);
        assert_eq!(fourth_term_bits(32), 188);
        assert_eq!(shifted_third_term_bits(32), 173);
        assert_eq!(shifted_second_term_bits(32), 124);

        let mut checked_u8 = HigherMoments::<Checked, u8, i16>::new();
        let mut saturating_u8 = HigherMoments::<Saturating, u8, i16>::new();
        for step in 0..u16::from(u8::MAX) {
            let sample = (step as i16 % 11) - 5;
            checked_u8.update(sample).unwrap();
            saturating_u8.update(sample).unwrap();
        }
        let before_u8 = checked_u8;
        assert_eq!(checked_u8.update(3), Err(Error::Overflow));
        assert_eq!(checked_u8, before_u8);
        let mut one_u8 = HigherMoments::<Checked, u8, i16>::new();
        one_u8.update(3).unwrap();
        assert_eq!(checked_u8.merge(&one_u8), Err(Error::Overflow));
        assert_eq!(checked_u8, before_u8);

        saturating_u8.update(3).unwrap();
        let sat_snap = saturating_u8.snapshot().expect("non-empty");
        assert_eq!(sat_snap.samples.get(), u8::MAX);
        assert_eq!(sat_snap.skewness_q16, None);
        assert_eq!(sat_snap.excess_kurtosis_q16, None);
        assert_eq!(sat_snap.quality, Quality::ApproximateSaturated);
        saturating_u8.update(2).unwrap();

        let mut capped_u8 = HigherMoments::<Saturating, u8, i16>::new();
        for _ in 0..MAX_PROVEN_HIGHER_MOMENT_SAMPLES {
            capped_u8.update(1).unwrap();
        }
        let capped_before = capped_u8;
        assert_eq!(capped_u8.snapshot().unwrap().samples.get(), u8::MAX);
        assert_eq!(
            capped_u8.snapshot().unwrap().sum,
            i64::from(MAX_PROVEN_HIGHER_MOMENT_SAMPLES)
        );
        assert_eq!(capped_u8.update(1), Err(Error::CapacityExceeded));
        assert_eq!(capped_u8, capped_before);
        let mut one_sat_u8 = HigherMoments::<Saturating, u8, i16>::new();
        one_sat_u8.update(1).unwrap();
        assert_eq!(capped_u8.merge(&one_sat_u8), Err(Error::CapacityExceeded));
        assert_eq!(capped_u8, capped_before);
        let mut half_a = HigherMoments::<Saturating, u8, i16>::new();
        let mut half_b = HigherMoments::<Saturating, u8, i16>::new();
        for _ in 0..(MAX_PROVEN_HIGHER_MOMENT_SAMPLES / 2 + 1) {
            half_a.update(1).unwrap();
            half_b.update(1).unwrap();
        }
        let half_before = half_a;
        assert_eq!(half_a.merge(&half_b), Err(Error::CapacityExceeded));
        assert_eq!(half_a, half_before);
        capped_u8.reset();
        assert_eq!(capped_u8, HigherMoments::new());
        capped_u8.update(4).unwrap();
        assert_eq!(capped_u8, {
            let mut fresh = HigherMoments::<Saturating, u8, i16>::new();
            fresh.update(4).unwrap();
            fresh
        });

        fn run_counter<C: CounterWord>() -> (u64, Option<i32>, Option<i32>) {
            let mut m = HigherMoments::<Checked, C, i16>::new();
            for s in [-10_i16, 3, 7, 25, -4, 12] {
                m.update(s).unwrap();
            }
            let snap = m.snapshot().unwrap();
            (
                C::nonzero_get(snap.samples).to_u64(),
                snap.skewness_q16,
                snap.excess_kurtosis_q16,
            )
        }
        let expected = run_counter::<u32>();
        assert_eq!(run_counter::<u8>(), expected);
        assert_eq!(run_counter::<u16>(), expected);
        assert_eq!(run_counter::<u64>(), expected);

        let base_narrow = HigherMoments::<Checked, u32, i16> {
            samples: 4,
            accepted: 4,
            sum: 0,
            sum_of_squares: 0,
            sum_of_cubes: 0,
            sum_of_fourth_powers: 0,
            quality: Quality::Complete,
            policy: PhantomData,
        };
        let mut rhs_narrow = HigherMoments::<Checked, u32, i16>::new();
        rhs_narrow.update(2).unwrap();
        for boundary in [
            HigherMoments {
                sum: i64::MAX,
                ..base_narrow
            },
            HigherMoments {
                sum_of_squares: u64::MAX,
                ..base_narrow
            },
            HigherMoments {
                sum_of_cubes: i128::MAX,
                ..base_narrow
            },
            HigherMoments {
                sum_of_fourth_powers: u128::MAX,
                ..base_narrow
            },
        ] {
            let mut state = boundary;
            assert_eq!(state.update(2), Err(Error::Overflow));
            assert_eq!(state, boundary);
            assert_eq!(state.merge(&rhs_narrow), Err(Error::Overflow));
            assert_eq!(state, boundary);
        }

        let base_wide = HigherMoments::<Checked, u32, i32> {
            samples: 4,
            accepted: 4,
            sum: 0,
            sum_of_squares: 0,
            sum_of_cubes: I256::ZERO,
            sum_of_fourth_powers: U256::ZERO,
            quality: Quality::Complete,
            policy: PhantomData,
        };
        let mut rhs_wide = HigherMoments::<Checked, u32, i32>::new();
        rhs_wide.update(2).unwrap();
        for boundary in [
            HigherMoments {
                sum_of_squares: u128::MAX,
                ..base_wide
            },
            HigherMoments {
                sum_of_cubes: I256::MAX,
                ..base_wide
            },
            HigherMoments {
                sum_of_fourth_powers: U256::MAX,
                ..base_wide
            },
        ] {
            let mut state = boundary;
            assert_eq!(state.update(2), Err(Error::Overflow));
            assert_eq!(state, boundary);
            assert_eq!(state.merge(&rhs_wide), Err(Error::Overflow));
            assert_eq!(state, boundary);
        }

        let base_sat = HigherMoments::<Saturating, u32, i16> {
            samples: 4,
            accepted: 4,
            sum: 0,
            sum_of_squares: 0,
            sum_of_cubes: 0,
            sum_of_fourth_powers: 0,
            quality: Quality::Complete,
            policy: PhantomData,
        };
        let mut rhs_sat = HigherMoments::<Saturating, u32, i16>::new();
        rhs_sat.update(2).unwrap();
        for boundary in [
            HigherMoments {
                sum: i64::MAX,
                ..base_sat
            },
            HigherMoments {
                sum_of_squares: u64::MAX,
                ..base_sat
            },
            HigherMoments {
                sum_of_cubes: i128::MAX,
                ..base_sat
            },
            HigherMoments {
                sum_of_fourth_powers: u128::MAX,
                ..base_sat
            },
        ] {
            let mut u = boundary;
            u.update(2).unwrap();
            assert_eq!(u.snapshot().unwrap().quality, Quality::ApproximateSaturated);
            let mut m = boundary;
            m.merge(&rhs_sat).unwrap();
            assert_eq!(m.snapshot().unwrap().quality, Quality::ApproximateSaturated);
        }

        let prior_saturated = HigherMoments::<Saturating, u32, i16> {
            quality: Quality::Saturated,
            ..base_sat
        };
        let mut left_prop = prior_saturated;
        left_prop.merge(&rhs_sat).unwrap();
        assert_eq!(left_prop.snapshot().unwrap().samples.get(), 5);
        assert_eq!(
            left_prop.snapshot().unwrap().quality,
            Quality::ApproximateSaturated
        );
        let mut right_prop = rhs_sat;
        right_prop.merge(&prior_saturated).unwrap();
        assert_eq!(right_prop.snapshot().unwrap().samples.get(), 5);
        assert_eq!(
            right_prop.snapshot().unwrap().quality,
            Quality::ApproximateSaturated
        );

        let mut slot = HigherMoments::<Checked, u32, i16>::new();
        let d = <HigherMoments<Checked, u32, i16> as Slot<i16>>::prepare(&slot, 5).unwrap();
        <HigherMoments<Checked, u32, i16> as Slot<i16>>::commit(&mut slot, d);
        let md =
            <HigherMoments<Checked, u32, i16> as MergeSlot<i16>>::prepare_merge(&slot, &rhs_narrow)
                .unwrap();
        <HigherMoments<Checked, u32, i16> as MergeSlot<i16>>::commit_merge(&mut slot, md);
        let slot_snap = <HigherMoments<Checked, u32, i16> as Slot<i16>>::snapshot(&slot).unwrap();
        assert_eq!(slot_snap.samples.get(), 2);
        assert_eq!(slot_snap.sum, 7);
        assert_eq!(slot_snap.sum_of_squares, 29);
        assert_eq!(slot_snap.sum_of_cubes, 133);
        assert_eq!(slot_snap.sum_of_fourth_powers, 641);
        <HigherMoments<Checked, u32, i16> as Slot<i16>>::reset(&mut slot);
        assert_eq!(slot, HigherMoments::new());
        assert_eq!(slot.snapshot(), None);
        slot.update(3).unwrap();
        assert_eq!(slot.snapshot(), {
            let mut fresh = HigherMoments::<Checked, u32, i16>::new();
            fresh.update(3).unwrap();
            fresh.snapshot()
        });

        use core::mem::size_of;
        assert_eq!(
            size_of::<HigherMoments<Checked, u32, i8>>(),
            size_of::<HigherMoments<Checked, u32, i16>>()
        );
        assert!(
            size_of::<HigherMoments<Checked, u32, i32>>()
                > size_of::<HigherMoments<Checked, u32, i16>>()
        );
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_higher_moments_are_const_evaluable_on_nightly() {
        const SNAP_16: HigherMomentsSnapshot<u32, i16> = {
            let mut left = HigherMoments::<Checked, u32, i16>::new();
            let mut right = HigherMoments::<Checked, u32, i16>::new();
            assert!(left.update(-10).is_ok());
            assert!(left.update(0).is_ok());
            assert!(right.update(10).is_ok());
            assert!(right.update(30).is_ok());
            assert!(left.merge(&right).is_ok());
            match left.snapshot() {
                Some(snap) => snap,
                None => panic!("non-empty"),
            }
        };
        const SNAP_32: HigherMomentsSnapshot<u32, i32> = {
            let mut wide = HigherMoments::<Checked, u32, i32>::new();
            assert!(wide.update(-10).is_ok());
            assert!(wide.update(0).is_ok());
            assert!(wide.update(10).is_ok());
            assert!(wide.update(30).is_ok());
            match wide.snapshot() {
                Some(snap) => snap,
                None => panic!("non-empty"),
            }
        };
        assert_eq!(SNAP_16.samples.get(), 4);
        assert_eq!(SNAP_16.skewness_q16, SNAP_32.skewness_q16);
        assert_eq!(SNAP_16.excess_kurtosis_q16, SNAP_32.excess_kurtosis_q16);
    }
}
