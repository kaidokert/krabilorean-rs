//! Caller-selected arithmetic representations for bounded numerical kernels.
//!
//! Personalities select primitive instruction width and exact vs. block-scaled accumulation.

use core::marker::PhantomData;
use core::num::{NonZeroU32, NonZeroU64};

use const_num_traits::{BitIndex, BitIndexOps, WideningMul};

pub use crate::arithmetic::NearestTiesAway;
use crate::policy::CounterWord;
use crate::sample::SampleWord;
use crate::{Error, Quality};

c0nst::c0nst! {
    /// Statically selected arithmetic representation for bounded kernels.
    pub c0nst trait ArithmeticPersonality: [c0nst] crate::sealed::ArithmeticPersonality {
        /// Stable representation identity.
        const ID: &'static str;
        /// Whether accumulation and product arithmetic are unscaled and exact.
        const EXACT: bool;
        /// Bit width of the widest primitive integer used by the personality's kernels.
        const WIDEST_PRIMITIVE_BITS: u32;
        /// Static sample-count bound, when encoded by the personality.
        const MAXIMUM_SAMPLES: Option<u32>;
        /// Signed significand width including the sign bit, when scaled.
        const SIGNIFICAND_BITS: Option<u32>;
        /// Stable rounding-policy identity, when scaled.
        const ROUNDING: Option<&'static str>;
    }
}

/// Exact arithmetic using the widest primitive accumulator required by each algorithm.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WideExact;

/// Exact primitive 64-bit arithmetic admitted under a caller-proved sample-count envelope.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BoundedExact64<const MAX_SAMPLES: u32>;

/// Exact double-word arithmetic represented as two 32-bit limbs without primitive `u64`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LimbExact32;

/// Block-scaled 32-bit arithmetic with signed significands of `SIGNIFICAND_BITS` (`2..=16`) bits.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BlockScaled32<const SIGNIFICAND_BITS: u32, R = NearestTiesAway>(PhantomData<fn() -> R>);

impl WideExact {
    /// Returns an exact primitive-width product.
    pub const fn multiply_u32(left: u32, right: u32) -> u64 {
        (left as u64) * (right as u64)
    }

    /// Returns the static execution and accuracy contract.
    pub const fn descriptor() -> ArithmeticPersonalityDescriptor {
        personality_descriptor::<Self>()
    }
}

impl<const MAX_SAMPLES: u32> BoundedExact64<MAX_SAMPLES> {
    /// Validates that `MAX_SAMPLES` full-magnitude `S` words sum exactly in `i32`.
    pub const fn validate_sum_envelope<S: PersonalityWord>() -> Result<(), Error> {
        if MAX_SAMPLES == 0 || MAX_SAMPLES > i32::MAX as u32 / S::MAGNITUDE {
            Err(Error::InvalidConfiguration)
        } else {
            Ok(())
        }
    }

    /// Maximum accepted sample count encoded in the personality.
    pub const fn maximum_samples() -> u32 {
        MAX_SAMPLES
    }

    /// Returns the static execution and accuracy contract.
    pub const fn descriptor() -> ArithmeticPersonalityDescriptor {
        personality_descriptor::<Self>()
    }

    /// Proves the centered-variance envelope before any samples are evaluated.
    pub const fn variance_plan<S: PersonalityWord>(
        maximum_sample_magnitude: u32,
    ) -> Result<BoundedExact64Plan, Error> {
        BoundedExact64Plan::new::<S>(MAX_SAMPLES, maximum_sample_magnitude)
    }

    /// Evaluates exact population variance from a shared centered artifact, rejecting `MAX_SAMPLES
    /// == 0` or artifacts exceeding `MAX_SAMPLES`.
    pub const fn variance_with_artifact(
        artifact: BoundedCenteredArtifact64,
    ) -> Result<BoundedVariance64, Error> {
        if MAX_SAMPLES == 0 {
            return Err(Error::InvalidConfiguration);
        }
        if artifact.samples.get() > MAX_SAMPLES {
            return Err(Error::CapacityExceeded);
        }
        bounded_variance_with_artifact(artifact)
    }
}

c0nst::c0nst! {
    impl<const MAX_SAMPLES: u32> BoundedExact64<MAX_SAMPLES> {
        /// Evaluates exact centered population variance within a proved `u64` energy envelope.
        pub c0nst fn variance<S: [c0nst] PersonalityWord>(
            samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
            maximum_sample_magnitude: u32,
        ) -> Result<BoundedVariance64, Error> {
            bounded_exact_variance::<MAX_SAMPLES, S>(samples, maximum_sample_magnitude)
        }

        /// Evaluates exact variance using a reusable construction-time proof.
        pub c0nst fn variance_with_plan<S: [c0nst] PersonalityWord>(
            samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
            plan: BoundedExact64Plan,
        ) -> Result<BoundedVariance64, Error> {
            if plan.maximum_samples.get() != MAX_SAMPLES {
                return Err(Error::InvalidConfiguration);
            }
            bounded_exact_variance_with_plan(samples, plan)
        }

        /// Builds one exact centered artifact for shared retained-window reductions.
        pub c0nst fn centered_artifact<S: [c0nst] PersonalityWord>(
            samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
            maximum_sample_magnitude: u32,
        ) -> Result<BoundedCenteredArtifact64, Error> {
            let plan = crate::const_try!(BoundedExact64Plan::new::<S>(
                MAX_SAMPLES,
                maximum_sample_magnitude,
            ));
            bounded_centered_artifact_with_plan(samples, plan)
        }

        /// Builds one exact centered artifact using a reusable construction-time proof.
        pub c0nst fn centered_artifact_with_plan<S: [c0nst] PersonalityWord>(
            samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
            plan: BoundedExact64Plan,
        ) -> Result<BoundedCenteredArtifact64, Error> {
            if plan.maximum_samples.get() != MAX_SAMPLES {
                return Err(Error::InvalidConfiguration);
            }
            bounded_centered_artifact_with_plan(samples, plan)
        }

        /// Binds `samples` to its exact centered artifact for multi-lag correlation reuse.
        pub c0nst fn centered_window<'a, S, V>(
            samples: &'a V,
            maximum_sample_magnitude: u32,
        ) -> Result<BoundedCenteredWindow64<'a, V, S>, Error>
        where
            S: [c0nst] PersonalityWord,
            V: [c0nst] crate::view::SampleView<S> + ?Sized,
        {
            let plan = crate::const_try!(BoundedExact64Plan::new::<S>(
                MAX_SAMPLES,
                maximum_sample_magnitude,
            ));
            bounded_centered_window_with_plan(samples, plan)
        }

        /// Binds `samples` to its exact centered artifact using a reusable construction-time proof.
        pub c0nst fn centered_window_with_plan<'a, S, V>(
            samples: &'a V,
            plan: BoundedExact64Plan,
        ) -> Result<BoundedCenteredWindow64<'a, V, S>, Error>
        where
            S: [c0nst] PersonalityWord,
            V: [c0nst] crate::view::SampleView<S> + ?Sized,
        {
            if plan.maximum_samples.get() != MAX_SAMPLES {
                return Err(Error::InvalidConfiguration);
            }
            bounded_centered_window_with_plan(samples, plan)
        }
    }
}

impl LimbExact32 {
    /// Multiplies two `u32` words exactly into two 32-bit limbs without primitive `u64`.
    #[inline]
    pub const fn multiply_u32(left: u32, right: u32) -> DoubleWord32 {
        let a0 = left & 0xffff;
        let a1 = left >> 16;
        let b0 = right & 0xffff;
        let b1 = right >> 16;

        let p00 = a0 * b0;
        let p01 = a0 * b1;
        let p10 = a1 * b0;
        let p11 = a1 * b1;

        let (low, carry01) = p00.overflowing_add(p01 << 16);
        let (low, carry10) = low.overflowing_add(p10 << 16);
        let high = (p01 >> 16)
            .wrapping_add(p10 >> 16)
            .wrapping_add(p11)
            .wrapping_add(carry01 as u32)
            .wrapping_add(carry10 as u32);
        DoubleWord32 { low, high }
    }

    /// Returns the static execution and accuracy contract.
    pub const fn descriptor() -> ArithmeticPersonalityDescriptor {
        personality_descriptor::<Self>()
    }

    /// Creates an exact limb accumulator for unsigned 32-bit products, counting in `C`.
    pub const fn product_accumulator<C: CounterWord>(
        maximum_terms: C,
    ) -> LimbProductAccumulator32<C> {
        LimbProductAccumulator32::new(maximum_terms)
    }

    /// Proves from a sample-count and span bound that every centered `S` operand fits
    /// [`PersonalityWord::Operand`].
    pub const fn centered_range_plan<S: PersonalityWord>(
        maximum_samples: u32,
        maximum_sample_span: u32,
    ) -> Result<LimbCenteredRangePlan32, Error> {
        LimbCenteredRangePlan32::new::<S>(maximum_samples, maximum_sample_span)
    }
}

c0nst::c0nst! {
    impl LimbExact32 {
        /// Builds an exact centered artifact after proving every centered operand fits
        /// [`PersonalityWord::Operand`].
        pub c0nst fn centered_artifact<S: [c0nst] PersonalityWord>(
            samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
            maximum_sample_magnitude: u32,
        ) -> Result<LimbCenteredArtifact32, Error> {
            limb_centered_artifact(samples, maximum_sample_magnitude)
        }

        /// Binds `samples` to its limb-exact centered artifact for multi-lag correlation reuse.
        pub c0nst fn centered_window<'a, S, V>(
            samples: &'a V,
            maximum_sample_magnitude: u32,
        ) -> Result<LimbCenteredWindow32<'a, V, S>, Error>
        where
            S: [c0nst] PersonalityWord,
            V: [c0nst] crate::view::SampleView<S> + ?Sized,
        {
            limb_centered_window(samples, maximum_sample_magnitude)
        }

        /// Evaluates exact population variance through the limb-exact centered path.
        pub c0nst fn variance<S: [c0nst] PersonalityWord>(
            samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
            maximum_sample_magnitude: u32,
        ) -> Result<LimbVariance32, Error> {
            let count = crate::const_try!(validated_32_count::<S>(
                samples.len(),
                maximum_sample_magnitude,
            ));
            crate::const_try!(cube_u32(count));
            let artifact = crate::const_try!(limb_centered_artifact(
                samples,
                maximum_sample_magnitude,
            ));
            limb_variance_with_artifact(artifact)
        }
    }
}

impl<const SIGNIFICAND_BITS: u32, R: BinaryShiftRounding> BlockScaled32<SIGNIFICAND_BITS, R> {
    /// Plans an online block-moments accumulator of `S` samples, counting in `C`.
    pub const fn moments<C: CounterWord, S: PersonalityWord>(
        maximum_sample_magnitude: u32,
        maximum_samples: u32,
    ) -> Result<BlockMoments32<SIGNIFICAND_BITS, R, C, S>, Error> {
        BlockMoments32::new(maximum_sample_magnitude, maximum_samples)
    }

    /// Returns the static execution and accuracy contract.
    pub const fn descriptor() -> ArithmeticPersonalityDescriptor {
        personality_descriptor::<Self>()
    }
}

c0nst::c0nst! {
    impl<const SIGNIFICAND_BITS: u32, R: BinaryShiftRounding> BlockScaled32<SIGNIFICAND_BITS, R> {
        /// Builds a reusable centered artifact in two bounded passes.
        pub c0nst fn centered_artifact<S: [c0nst] PersonalityWord>(
            samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
            maximum_sample_magnitude: u32,
        ) -> Result<BlockCenteredArtifact32<SIGNIFICAND_BITS, R>, Error>
        where
            R: [c0nst] BinaryShiftRounding,
        {
            block_centered_artifact(samples, maximum_sample_magnitude)
        }

        /// Builds a centered artifact from observed extrema subject to a precision budget.
        pub c0nst fn centered_artifact_with_precision<S: [c0nst] PersonalityWord>(
            samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
            maximum_sample_magnitude: u32,
            precision: BlockPrecisionPolicy,
        ) -> Result<BlockCenteredArtifact32<SIGNIFICAND_BITS, R>, Error>
        where
            R: [c0nst] BinaryShiftRounding,
        {
            block_centered_artifact_with_precision(samples, maximum_sample_magnitude, precision)
        }

        /// Builds a centered artifact using one caller-approved fixed scale plan.
        pub c0nst fn centered_artifact_with_plan<S: [c0nst] PersonalityWord>(
            samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
            maximum_sample_magnitude: u32,
            plan: BlockScalePlan<SIGNIFICAND_BITS>,
        ) -> Result<BlockCenteredArtifact32<SIGNIFICAND_BITS, R>, Error>
        where
            R: [c0nst] BinaryShiftRounding,
        {
            block_centered_artifact_with_plan(samples, maximum_sample_magnitude, plan)
        }

        /// Binds `samples` to its centered block artifact for multi-lag correlation reuse.
        pub c0nst fn centered_window<'a, S, V>(
            samples: &'a V,
            maximum_sample_magnitude: u32,
        ) -> Result<BlockCenteredWindow32<'a, SIGNIFICAND_BITS, R, V, S>, Error>
        where
            R: [c0nst] BinaryShiftRounding,
            S: [c0nst] PersonalityWord,
            V: [c0nst] crate::view::SampleView<S> + ?Sized,
        {
            block_centered_window(samples, maximum_sample_magnitude)
        }

        /// Binds `samples` to a centered block artifact subject to `precision`.
        pub c0nst fn centered_window_with_precision<'a, S, V>(
            samples: &'a V,
            maximum_sample_magnitude: u32,
            precision: BlockPrecisionPolicy,
        ) -> Result<BlockCenteredWindow32<'a, SIGNIFICAND_BITS, R, V, S>, Error>
        where
            R: [c0nst] BinaryShiftRounding,
            S: [c0nst] PersonalityWord,
            V: [c0nst] crate::view::SampleView<S> + ?Sized,
        {
            block_centered_window_with_precision(samples, maximum_sample_magnitude, precision)
        }

        /// Binds `samples` to a centered block artifact using one caller-approved fixed scale plan.
        pub c0nst fn centered_window_with_plan<'a, S, V>(
            samples: &'a V,
            maximum_sample_magnitude: u32,
            plan: BlockScalePlan<SIGNIFICAND_BITS>,
        ) -> Result<BlockCenteredWindow32<'a, SIGNIFICAND_BITS, R, V, S>, Error>
        where
            R: [c0nst] BinaryShiftRounding,
            S: [c0nst] PersonalityWord,
            V: [c0nst] crate::view::SampleView<S> + ?Sized,
        {
            block_centered_window_with_plan(samples, maximum_sample_magnitude, plan)
        }

        /// Evaluates two-pass population variance under a caller-owned magnitude envelope.
        pub c0nst fn variance<S: [c0nst] PersonalityWord>(
            samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
            maximum_sample_magnitude: u32,
        ) -> Result<BlockVariance32, Error>
        where
            R: [c0nst] BinaryShiftRounding,
        {
            block_variance::<SIGNIFICAND_BITS, R, S>(samples, maximum_sample_magnitude)
        }
    }
}

/// Static machine-readable arithmetic-personality semantics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ArithmeticPersonalityDescriptor {
    /// Stable representation identity.
    pub id: &'static str,
    /// Whether accumulation and product arithmetic are unscaled and exact.
    pub exact: bool,
    /// Bit width of the widest primitive integer used by the personality's kernels.
    pub widest_primitive_bits: u32,
    /// Static sample-count bound, when encoded by the personality.
    pub maximum_samples: Option<u32>,
    /// Signed significand width including the sign bit, when scaled.
    pub significand_bits: Option<u32>,
    /// Stable rounding identity, when scaled.
    pub rounding: Option<&'static str>,
}

/// Returns the static descriptor for an arithmetic personality type `P`.
pub const fn personality_descriptor<P: ArithmeticPersonality>() -> ArithmeticPersonalityDescriptor {
    ArithmeticPersonalityDescriptor {
        id: P::ID,
        exact: P::EXACT,
        widest_primitive_bits: P::WIDEST_PRIMITIVE_BITS,
        maximum_samples: P::MAXIMUM_SAMPLES,
        significand_bits: P::SIGNIFICAND_BITS,
        rounding: P::ROUNDING,
    }
}

c0nst::c0nst! {
    c0nst impl crate::sealed::ArithmeticPersonality for WideExact {}
    c0nst impl ArithmeticPersonality for WideExact {
        const ID: &'static str = "org.krabilorean/arithmetic/wide-exact/v1";
        const EXACT: bool = true;
        const WIDEST_PRIMITIVE_BITS: u32 = 128;
        const MAXIMUM_SAMPLES: Option<u32> = None;
        const SIGNIFICAND_BITS: Option<u32> = None;
        const ROUNDING: Option<&'static str> = None;
    }

    c0nst impl<const MAX_SAMPLES: u32> crate::sealed::ArithmeticPersonality
        for BoundedExact64<MAX_SAMPLES> {}
    c0nst impl<const MAX_SAMPLES: u32> ArithmeticPersonality for BoundedExact64<MAX_SAMPLES> {
        const ID: &'static str = "org.krabilorean/arithmetic/bounded-exact-64/v1";
        const EXACT: bool = true;
        const WIDEST_PRIMITIVE_BITS: u32 = 64;
        const MAXIMUM_SAMPLES: Option<u32> = Some(MAX_SAMPLES);
        const SIGNIFICAND_BITS: Option<u32> = None;
        const ROUNDING: Option<&'static str> = None;
    }

    c0nst impl crate::sealed::ArithmeticPersonality for LimbExact32 {}
    c0nst impl ArithmeticPersonality for LimbExact32 {
        const ID: &'static str = "org.krabilorean/arithmetic/limb-exact-32/v1";
        const EXACT: bool = true;
        const WIDEST_PRIMITIVE_BITS: u32 = 32;
        const MAXIMUM_SAMPLES: Option<u32> = None;
        const SIGNIFICAND_BITS: Option<u32> = None;
        const ROUNDING: Option<&'static str> = None;
    }

    c0nst impl<const SIGNIFICAND_BITS: u32, R: [c0nst] BinaryShiftRounding>
        crate::sealed::ArithmeticPersonality for BlockScaled32<SIGNIFICAND_BITS, R> {}
    c0nst impl<const SIGNIFICAND_BITS: u32, R: [c0nst] BinaryShiftRounding> ArithmeticPersonality
        for BlockScaled32<SIGNIFICAND_BITS, R> {
        const ID: &'static str = "org.krabilorean/arithmetic/block-scaled-32/v1";
        const EXACT: bool = false;
        const WIDEST_PRIMITIVE_BITS: u32 = 32;
        const MAXIMUM_SAMPLES: Option<u32> = None;
        const SIGNIFICAND_BITS: Option<u32> = Some(SIGNIFICAND_BITS);
        const ROUNDING: Option<&'static str> = Some(R::ID);
    }

    /// Sealed integer sample word accepted by arithmetic personalities (`i8`, `i16`, `i32`, `u8`,
    /// `u16`, `u32`).
    ///
    /// | Word | [`Self::MAGNITUDE`] | [`personality_magnitude_32`] | [`Self::Operand`] | Limb product |
    /// |---|---|---|---|---|
    /// | `i8`, `u8` | `128`, `255` | `128`, `255` | `i8` | native `i32` |
    /// | `i16`, `u16` | `32_768`, `65_535` | `32_768`, `65_535` | `i16` | native `i32` |
    /// | `i32`, `u32` | `2^31`, `2^32 - 1` | `i32::MAX` | `i32` | two 32-bit limbs |
    pub c0nst trait PersonalityWord:
        [c0nst] SampleWord + [c0nst] crate::sealed::PersonalityWord
    {
        /// Largest magnitude `|x|` of a word: `|MIN|` for signed words, `MAX` for unsigned.
        const MAGNITUDE: u32;
        /// Signed type of the word's width holding one centered operand `N * x - sum(x)`.
        type Operand: Copy + Eq + Ord + core::fmt::Debug + Into<i32>;
        /// Unsigned type of the word's width holding any pairwise distance `|a - b|`.
        type Distance: Copy + Ord + core::fmt::Debug + Into<u32>;

        /// Exact `self` in `i32`, or `None` for a `u32` above `i32::MAX`.
        fn to_i32(self) -> Option<i32>;
        /// Narrows `value` to [`Self::Operand`], or returns `None` outside its range.
        fn operand(value: i32) -> Option<Self::Operand>;
        /// Exact widening of [`Self::Operand`] to `i32`.
        fn operand_to_i32(value: Self::Operand) -> i32;
        /// Exact distance `|self - other|`.
        fn distance(self, other: Self) -> Self::Distance;
        /// Exact widening of [`Self::Distance`] to `u32`.
        fn distance_to_u32(value: Self::Distance) -> u32;
    }
}

macro_rules! personality_word {
    ($($word:ty => $operand:ty, $distance:ty, $magnitude:expr, |$self_v:ident| $to_i32:expr, |$op_v:ident| $to_op:expr);*) => {$(
        c0nst::c0nst! {
            c0nst impl crate::sealed::PersonalityWord for $word {}
            c0nst impl PersonalityWord for $word {
                const MAGNITUDE: u32 = $magnitude;
                type Operand = $operand;
                type Distance = $distance;

                #[inline(always)]
                fn to_i32($self_v) -> Option<i32> {
                    $to_i32
                }

                #[inline(always)]
                fn operand($op_v: i32) -> Option<$operand> {
                    $to_op
                }

                #[inline(always)]
                fn operand_to_i32(value: $operand) -> i32 {
                    value as i32
                }

                #[inline(always)]
                fn distance(self, other: Self) -> $distance {
                    self.abs_diff(other)
                }

                #[inline(always)]
                fn distance_to_u32(value: $distance) -> u32 {
                    value as u32
                }
            }
        }
        const _: () = assert!(<$operand>::BITS == <$word as SampleWord>::BITS);
        const _: () = assert!(<$distance>::BITS == <$word as SampleWord>::BITS);
    )*};
}

personality_word!(
    i8 => i8, u8, i8::MIN.unsigned_abs() as u32,
        |self| Some(self as i32),
        |v| if v >= i8::MIN as i32 && v <= i8::MAX as i32 { Some(v as i8) } else { None };
    i16 => i16, u16, i16::MIN.unsigned_abs() as u32,
        |self| Some(self as i32),
        |v| if v >= i16::MIN as i32 && v <= i16::MAX as i32 { Some(v as i16) } else { None };
    i32 => i32, u32, i32::MIN.unsigned_abs(),
        |self| Some(self),
        |v| Some(v);
    u8 => i8, u8, u8::MAX as u32,
        |self| Some(self as i32),
        |v| if v >= i8::MIN as i32 && v <= i8::MAX as i32 { Some(v as i8) } else { None };
    u16 => i16, u16, u16::MAX as u32,
        |self| Some(self as i32),
        |v| if v >= i16::MIN as i32 && v <= i16::MAX as i32 { Some(v as i16) } else { None };
    u32 => i32, u32, u32::MAX,
        |self| if self <= i32::MAX as u32 { Some(self as i32) } else { None },
        |v| Some(v)
);

/// Largest sample magnitude admitted by 32-bit personalities for `S`: `min(S::MAGNITUDE, i32::MAX)`.
pub const fn personality_magnitude_32<S: PersonalityWord>() -> u32 {
    if S::MAGNITUDE > i32::MAX as u32 {
        i32::MAX as u32
    } else {
        S::MAGNITUDE
    }
}

/// Whether 32-bit personalities admit up to `maximum_samples` `S` samples of magnitude at most
/// `maximum_sample_magnitude` with exact `i32` counts and sums.
pub const fn personality_envelope_32<S: PersonalityWord>(
    maximum_samples: u32,
    maximum_sample_magnitude: u32,
) -> bool {
    maximum_samples <= i32::MAX as u32
        && maximum_sample_magnitude <= personality_magnitude_32::<S>()
        && (maximum_sample_magnitude == 0
            || maximum_samples <= i32::MAX as u32 / maximum_sample_magnitude)
}

/// Largest symmetric centered operand [`LimbExact32`] admits for `S`: `2^(BITS - 1) - 1`.
pub const fn limb_operand_magnitude<S: PersonalityWord>() -> u32 {
    (1_u32 << (S::BITS - 1)) - 1
}

/// Largest span `max(x) - min(x)` of two `S` words: `2^BITS - 1`.
pub const fn word_span<S: PersonalityWord>() -> u32 {
    if S::BITS >= u32::BITS {
        u32::MAX
    } else {
        (1_u32 << S::BITS) - 1
    }
}

/// Exact unsigned 64-bit value represented as two 32-bit limbs without primitive `u64`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(C)]
pub struct DoubleWord32 {
    /// Least-significant word.
    pub low: u32,
    /// Most-significant word.
    pub high: u32,
}

impl DoubleWord32 {
    /// Exact zero value.
    pub const ZERO: Self = Self { low: 0, high: 0 };

    /// Adds two double words, returning [`Error::Overflow`] on carry out.
    pub const fn checked_add(self, right: Self) -> Result<Self, Error> {
        let (low, low_carry) = self.low.overflowing_add(right.low);
        let high = match self.high.checked_add(right.high) {
            Some(value) => value,
            None => return Err(Error::Overflow),
        };
        let high = match high.checked_add(low_carry as u32) {
            Some(value) => value,
            None => return Err(Error::Overflow),
        };
        Ok(Self { low, high })
    }

    /// Subtracts two double words, returning [`Error::Overflow`] on unsigned underflow.
    pub const fn checked_sub(self, right: Self) -> Result<Self, Error> {
        let (low, borrow) = self.low.overflowing_sub(right.low);
        let high = match self.high.checked_sub(right.high) {
            Some(value) => value,
            None => return Err(Error::Overflow),
        };
        let high = match high.checked_sub(borrow as u32) {
            Some(value) => value,
            None => return Err(Error::Overflow),
        };
        Ok(Self { low, high })
    }

    /// Number of leading zero bits in the 64-bit limb value.
    pub const fn leading_zeros(self) -> u32 {
        if self.high == 0 {
            32 + self.low.leading_zeros()
        } else {
            self.high.leading_zeros()
        }
    }

    /// Returns whether both limbs are zero.
    pub const fn is_zero(self) -> bool {
        self.low == 0 && self.high == 0
    }

    /// Returns whether `self < right`.
    pub const fn is_less_than(self, right: Self) -> bool {
        self.high < right.high || (self.high == right.high && self.low < right.low)
    }

    /// Adds one 32-bit word without constructing a primitive `u64`.
    pub const fn checked_add_word(self, right: u32) -> Result<Self, Error> {
        let (low, carry) = self.low.overflowing_add(right);
        let high = match self.high.checked_add(carry as u32) {
            Some(value) => value,
            None => return Err(Error::Overflow),
        };
        Ok(Self { low, high })
    }

    /// Doubles the value, returning [`Error::Overflow`] if the top bit is set.
    pub const fn checked_double(self) -> Result<Self, Error> {
        if self.high & (1 << 31) != 0 {
            return Err(Error::Overflow);
        }
        Ok(self.double_proven())
    }

    /// Exact `self + right`; callers must hold `self + right <= u64::MAX`.
    const fn add_word_proven(self, right: u32) -> Self {
        let (low, carry) = self.low.overflowing_add(right);
        Self {
            low,
            high: self.high + carry as u32,
        }
    }

    /// Exact `self - right`; callers must hold `self >= right`.
    const fn sub_proven(self, right: Self) -> Self {
        let (low, borrow) = self.low.overflowing_sub(right.low);
        Self {
            low,
            high: self.high - right.high - borrow as u32,
        }
    }

    /// Exact `2 * self`; callers must hold `self.high < (1 << 31)`.
    const fn double_proven(self) -> Self {
        Self {
            low: self.low << 1,
            high: (self.high << 1) | (self.low >> 31),
        }
    }
}

/// Exact signed 64-bit value represented as two's-complement 32-bit limbs.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(C)]
pub struct SignedDoubleWord32 {
    /// Least-significant word.
    pub low: u32,
    /// Signed most-significant word.
    pub high: i32,
}

impl SignedDoubleWord32 {
    /// Exact zero value.
    pub const ZERO: Self = Self { low: 0, high: 0 };

    /// Returns whether the represented value is negative.
    pub const fn is_negative(self) -> bool {
        self.high < 0
    }

    /// Returns the exact absolute magnitude as unsigned limbs.
    pub const fn unsigned_abs(self) -> DoubleWord32 {
        if self.high >= 0 {
            DoubleWord32 {
                low: self.low,
                high: self.high as u32,
            }
        } else {
            let low = (!self.low).wrapping_add(1);
            let carry = (low == 0) as u32;
            DoubleWord32 {
                low,
                high: (!(self.high as u32)).wrapping_add(carry),
            }
        }
    }

    /// Constructs `-magnitude` if `negative`, else `magnitude`, or [`Error::Overflow`] out of range.
    pub const fn from_magnitude(negative: bool, magnitude: DoubleWord32) -> Result<Self, Error> {
        let sign = 1_u32 << 31;
        if negative {
            if magnitude.high > sign || (magnitude.high == sign && magnitude.low != 0) {
                return Err(Error::Overflow);
            }
        } else if magnitude.high >= sign {
            return Err(Error::Overflow);
        }
        Ok(Self::from_proven_magnitude(negative, magnitude))
    }

    /// Exact signed construction for a caller-proved in-range `(negative, magnitude)` pair.
    const fn from_proven_magnitude(negative: bool, magnitude: DoubleWord32) -> Self {
        if negative {
            let low = (!magnitude.low).wrapping_add(1);
            let carry = (low == 0) as u32;
            Self {
                low,
                high: (!magnitude.high).wrapping_add(carry) as i32,
            }
        } else {
            Self {
                low: magnitude.low,
                high: magnitude.high as i32,
            }
        }
    }

    /// Adds two signed double words, returning [`Error::Overflow`] on signed overflow.
    pub const fn checked_add(self, right: Self) -> Result<Self, Error> {
        let (low, carry) = self.low.overflowing_add(right.low);
        // Combine the low carry before checking sign flip so `-2^63` carries are not rejected.
        let high = (self.high as u32)
            .wrapping_add(right.high as u32)
            .wrapping_add(carry as u32) as i32;
        if (self.high < 0) == (right.high < 0) && (high < 0) != (self.high < 0) {
            return Err(Error::Overflow);
        }
        Ok(Self { low, high })
    }

    /// Adds one signed 32-bit word, returning [`Error::Overflow`] on signed overflow.
    pub const fn checked_add_i32(self, right: i32) -> Result<Self, Error> {
        let (low, carry) = self.low.overflowing_add(right as u32);
        let sign_extension = if right < 0 { u32::MAX } else { 0 };
        let high = (self.high as u32)
            .wrapping_add(sign_extension)
            .wrapping_add(carry as u32) as i32;
        if (self.high < 0) == (right < 0) && (high < 0) != (self.high < 0) {
            return Err(Error::Overflow);
        }
        Ok(Self { low, high })
    }

    /// Exact `self + right`; callers must hold the sum within the signed 64-bit range.
    const fn add_i32_proven(self, right: i32) -> Self {
        let (low, carry) = self.low.overflowing_add(right as u32);
        let sign_extension = if right < 0 { u32::MAX } else { 0 };
        Self {
            low,
            high: (self.high as u32)
                .wrapping_add(sign_extension)
                .wrapping_add(carry as u32) as i32,
        }
    }
}

/// Carrier selecting the 32-bit limb [`WideningMul`] implementation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(transparent)]
pub struct Limb32(pub u32);

c0nst::c0nst! {
    c0nst impl WideningMul for Limb32 {
        type Wide = DoubleWord32;

        #[inline]
        fn widening_mul(self, rhs: Self) -> Self::Wide {
            LimbExact32::multiply_u32(self.0, rhs.0)
        }
    }
}

/// Whether a counter word `bits` wide fits 32-bit personalities (`1..=32`) and counts to `maximum`.
pub const fn personality_counter_holds(bits: u32, maximum: u32) -> bool {
    bits > 0 && bits <= 32 && (bits == 32 || maximum >> bits == 0)
}

/// Exact sum of unsigned 32-bit products in two 32-bit limbs, counting products in `C`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LimbProductAccumulator32<C> {
    maximum_terms: C,
    terms: C,
    sum: DoubleWord32,
}

/// Exact sum of signed [`PersonalityWord::Operand`] products in two 32-bit limbs, counting in `C`.
#[derive(Debug, Eq, PartialEq)]
pub struct SignedLimbProductAccumulator32<C, S> {
    maximum_terms: C,
    terms: C,
    sum: SignedDoubleWord32,
    word: PhantomData<fn() -> S>,
}

impl<C: Copy, S> Copy for SignedLimbProductAccumulator32<C, S> {}

impl<C: Copy, S> Clone for SignedLimbProductAccumulator32<C, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C: CounterWord, S: PersonalityWord> SignedLimbProductAccumulator32<C, S> {
    /// Creates an empty accumulator with product-count bound `maximum_terms` (`C`: `u8`, `u16`, or `u32`).
    pub const fn new(maximum_terms: C) -> Self {
        const {
            assert!(
                personality_counter_holds(C::BITS, 0),
                "a 32-bit personality counts in u8, u16 or u32"
            )
        };
        Self {
            maximum_terms,
            terms: C::ZERO,
            sum: SignedDoubleWord32::ZERO,
            word: PhantomData,
        }
    }

    /// Number of accumulated products.
    pub const fn terms(self) -> C {
        self.terms
    }

    /// Exact signed two-limb sum.
    pub const fn sum(self) -> SignedDoubleWord32 {
        self.sum
    }
}

c0nst::c0nst! {
    impl<C: CounterWord, S: PersonalityWord> SignedLimbProductAccumulator32<C, S> {
        /// Adds one exact operand product transactionally.
        pub c0nst fn try_add_product(
            &mut self,
            left: S::Operand,
            right: S::Operand,
        ) -> Result<(), Error>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] PersonalityWord,
        {
            if self.terms.checked_sub(self.maximum_terms).is_some() {
                return Err(Error::CapacityExceeded);
            }
            let sum = crate::const_try!(limb_add_product::<S>(self.sum, left, right));
            // `self.terms < self.maximum_terms <= C::MAX`, so the increment is exact.
            self.terms = self.terms.saturating_add(C::ONE);
            self.sum = sum;
            Ok(())
        }
    }
}

impl<C: CounterWord> LimbProductAccumulator32<C> {
    const fn new(maximum_terms: C) -> Self {
        const {
            assert!(
                personality_counter_holds(C::BITS, 0),
                "a 32-bit personality counts in u8, u16 or u32"
            )
        };
        Self {
            maximum_terms,
            terms: C::ZERO,
            sum: DoubleWord32::ZERO,
        }
    }

    /// Number of accumulated products.
    pub const fn terms(self) -> C {
        self.terms
    }

    /// Exact two-limb sum.
    pub const fn sum(self) -> DoubleWord32 {
        self.sum
    }
}

c0nst::c0nst! {
    impl<C: CounterWord> LimbProductAccumulator32<C> {
        /// Adds one exact unsigned product transactionally.
        pub c0nst fn try_add_product(&mut self, left: u32, right: u32) -> Result<(), Error>
        where
            C: [c0nst] CounterWord,
        {
            if self.terms.checked_sub(self.maximum_terms).is_some() {
                return Err(Error::CapacityExceeded);
            }
            let product = LimbExact32::multiply_u32(left, right);
            let sum = crate::const_try!(self.sum.checked_add(product));
            // `self.terms < self.maximum_terms <= C::MAX`, so the increment is exact.
            self.terms = self.terms.saturating_add(C::ONE);
            self.sum = sum;
            Ok(())
        }
    }
}

/// One rounded signed value and whether nonzero low bits were discarded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RoundedI32 {
    /// Rounded integer.
    pub value: i32,
    /// Whether nonzero low bits were discarded.
    pub inexact: bool,
}

c0nst::c0nst! {
    /// Static rounding policy for binary block-significand downshifts.
    pub c0nst trait BinaryShiftRounding: [c0nst] crate::sealed::BinaryShiftRounding {
        /// Stable rounding-policy identity.
        const ID: &'static str;
        /// Maximum absolute rounding-error numerator.
        const MAX_ERROR_NUMERATOR: u32;
        /// Fraction bits in [`Self::MAX_ERROR_NUMERATOR`].
        const ERROR_FRACTION_BITS: u32;
        /// Divides `value` by `2^shift` according to this policy.
        fn round_shift(value: i32, shift: BitIndex<i32>) -> RoundedI32;
    }
}

/// Round scaled significands toward zero.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TowardZero;

c0nst::c0nst! {
    c0nst impl crate::sealed::BinaryShiftRounding for TowardZero {}

    c0nst impl BinaryShiftRounding for TowardZero {
        const ID: &'static str = "org.krabilorean/rounding/toward-zero/v1";
        const MAX_ERROR_NUMERATOR: u32 = 1;
        const ERROR_FRACTION_BITS: u32 = 0;

        #[inline]
        fn round_shift(value: i32, shift: BitIndex<i32>) -> RoundedI32 {
            RoundedI32 {
                value: value.shr_trunc(shift),
                // Shifting back restores `value` exactly iff no set bit was discarded.
                inexact: value.shr_index(shift).shl_index(shift) != value,
            }
        }
    }

    c0nst impl crate::sealed::BinaryShiftRounding for NearestTiesAway {}

    c0nst impl BinaryShiftRounding for NearestTiesAway {
        const ID: &'static str = "org.krabilorean/rounding/nearest-ties-away/v1";
        const MAX_ERROR_NUMERATOR: u32 = 1;
        const ERROR_FRACTION_BITS: u32 = 1;

        #[inline]
        fn round_shift(value: i32, shift: BitIndex<i32>) -> RoundedI32 {
            RoundedI32 {
                value: value.shr_round(shift),
                // Shifting back restores `value` exactly iff no set bit was discarded.
                inexact: value.shr_index(shift).shl_index(shift) != value,
            }
        }
    }
}

/// Caller-owned upper bound on block-scaling operand downshift.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockPrecisionPolicy {
    maximum_binary_shift: BitIndex<i32>,
}

const _: () = assert!(core::mem::size_of::<Option<BlockPrecisionPolicy>>() == 1);

const NO_SHIFT: BitIndex<i32> = match BitIndex::<i32>::new(0) {
    Some(shift) => shift,
    None => panic!("0 is a bit index of i32"),
};

const WIDEST_SHIFT: BitIndex<i32> = match BitIndex::<i32>::new(i32::BITS - 1) {
    Some(shift) => shift,
    None => panic!("31 is a bit index of i32"),
};

impl BlockPrecisionPolicy {
    /// Requires lossless representation (zero downshift).
    pub const fn lossless() -> Self {
        Self {
            maximum_binary_shift: NO_SHIFT,
        }
    }

    /// Allows at most `maximum_binary_shift` discarded low operand bits.
    pub const fn at_most_shift(maximum_binary_shift: BitIndex<i32>) -> Self {
        Self {
            maximum_binary_shift,
        }
    }

    /// Allows any downshift supported by the 32-bit block representation.
    pub const fn unrestricted() -> Self {
        Self {
            maximum_binary_shift: WIDEST_SHIFT,
        }
    }

    /// Largest accepted binary operand downshift.
    pub const fn maximum_binary_shift(self) -> BitIndex<i32> {
        self.maximum_binary_shift
    }

    /// Returns whether this policy admits `plan`.
    pub const fn admits<const SIGNIFICAND_BITS: u32>(
        self,
        plan: BlockScalePlan<SIGNIFICAND_BITS>,
    ) -> bool {
        plan.binary_shift.get() <= self.maximum_binary_shift.get()
    }
}

/// Proved common binary scale for a bounded sequence of signed products.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockScalePlan<const SIGNIFICAND_BITS: u32> {
    maximum_magnitude: u32,
    maximum_terms: NonZeroU32,
    binary_shift: BitIndex<i32>,
    maximum_rounded_magnitude: u32,
}

const _: () = assert!(
    core::mem::size_of::<Result<BlockScalePlan<12>, Error>>()
        == core::mem::size_of::<BlockScalePlan<12>>()
);

impl<const SIGNIFICAND_BITS: u32> BlockScalePlan<SIGNIFICAND_BITS> {
    /// Constructs the narrowest safe common scale for `maximum_magnitude` and `maximum_terms`.
    pub const fn new(maximum_magnitude: u32, maximum_terms: u32) -> Result<Self, Error> {
        if SIGNIFICAND_BITS < 2 || SIGNIFICAND_BITS > 16 {
            return Err(Error::InvalidConfiguration);
        }
        let Some(maximum_terms) = NonZeroU32::new(maximum_terms) else {
            return Err(Error::InvalidConfiguration);
        };
        let maximum_significand = (1_u32 << (SIGNIFICAND_BITS - 1)) - 1;
        let max_product = i32::MAX as u32 / maximum_terms.get();
        let max_error_headroom = u32::MAX / maximum_terms.get();
        let mut shift = NO_SHIFT;
        loop {
            let rounded = ceil_shift_u32(maximum_magnitude, shift.get());
            // `rounded <= maximum_significand <= 32_767`, so `rounded * rounded <= 1_073_676_289`.
            // Worst-case sealed per-term error numerator is `4 * rounded + 1`, so `4 * rounded <
            // max_error_headroom` proves accumulated `error_numerator` fits `u32`.
            if rounded <= maximum_significand
                && rounded * rounded <= max_product
                && (shift.get() == 0 || 4 * rounded < max_error_headroom)
            {
                return Ok(Self {
                    maximum_magnitude,
                    maximum_terms,
                    binary_shift: shift,
                    maximum_rounded_magnitude: rounded,
                });
            }
            shift = match BitIndex::<i32>::new(shift.get() + 1) {
                Some(next) => next,
                None => return Err(Error::Overflow),
            };
        }
    }

    /// Constructs a safe plan, rejecting it with [`Error::PrecisionBudgetExceeded`] if `precision`
    /// refuses its shift.
    pub const fn new_with_precision(
        maximum_magnitude: u32,
        maximum_terms: u32,
        precision: BlockPrecisionPolicy,
    ) -> Result<Self, Error> {
        let plan = crate::const_try!(Self::new(maximum_magnitude, maximum_terms));
        if precision.admits(plan) {
            Ok(plan)
        } else {
            Err(Error::PrecisionBudgetExceeded)
        }
    }

    /// Maximum accepted operand magnitude.
    pub const fn maximum_magnitude(self) -> u32 {
        self.maximum_magnitude
    }

    /// Maximum accepted product count.
    pub const fn maximum_terms(self) -> u32 {
        self.maximum_terms.get()
    }

    /// Binary downshift applied to each operand.
    pub const fn binary_shift(self) -> BitIndex<i32> {
        self.binary_shift
    }

    /// Conservative maximum magnitude after rounding.
    pub const fn maximum_rounded_magnitude(self) -> u32 {
        self.maximum_rounded_magnitude
    }

    /// Whether the declared envelope is represented without an operand downshift.
    pub const fn is_lossless(self) -> bool {
        self.binary_shift.get() == 0
    }

    /// Returns the runtime scale metadata for rounding policy `R`.
    pub const fn descriptor<R: BinaryShiftRounding>(self) -> BlockScaleDescriptor {
        BlockScaleDescriptor {
            personality: BlockScaled32::<SIGNIFICAND_BITS, R>::descriptor(),
            maximum_magnitude: self.maximum_magnitude,
            maximum_terms: self.maximum_terms.get(),
            binary_shift: self.binary_shift.get(),
            maximum_rounded_magnitude: self.maximum_rounded_magnitude,
            maximum_rounding_error_numerator: R::MAX_ERROR_NUMERATOR,
            rounding_error_fraction_bits: R::ERROR_FRACTION_BITS,
        }
    }
}

/// Runtime proof and rounding metadata for one common block scale.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockScaleDescriptor {
    /// Static personality semantics.
    pub personality: ArithmeticPersonalityDescriptor,
    /// Maximum admitted absolute operand value.
    pub maximum_magnitude: u32,
    /// Maximum admitted product count.
    pub maximum_terms: u32,
    /// Common operand downshift.
    pub binary_shift: u32,
    /// Proved maximum rounded operand magnitude.
    pub maximum_rounded_magnitude: u32,
    /// Per-operand absolute rounding-error numerator.
    pub maximum_rounding_error_numerator: u32,
    /// Fraction bits in the per-operand rounding-error numerator.
    pub rounding_error_fraction_bits: u32,
}

const fn ceil_shift_u32(value: u32, shift: u32) -> u32 {
    if shift == 0 {
        return value;
    }
    let quotient = value >> shift;
    let mask = u32::MAX >> (u32::BITS - shift);
    quotient + (value & mask != 0) as u32
}

/// Absolute error represented as `numerator * 2^binary_exponent`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BinaryErrorBound32 {
    /// Nonnegative error-bound significand.
    pub numerator: u32,
    /// Signed binary exponent applied to the numerator.
    pub binary_exponent: i32,
}

/// Scaled product sum `significand * 2^binary_exponent` with error bound and count in `C`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScaledProductSum32<C> {
    /// Sum of exact products of rounded significands.
    pub significand: i32,
    /// Common product exponent, twice the operand shift.
    pub binary_exponent: u32,
    /// Analytic absolute error bound against the unscaled exact product sum.
    pub absolute_error: BinaryErrorBound32,
    /// Number of accumulated products.
    pub terms: C,
    /// Complete only when no operand discarded a nonzero bit.
    pub quality: Quality,
}

/// Transactional 32-bit product accumulator over one common scale, counting in `C`.
#[derive(Debug, Eq, PartialEq)]
pub struct ProductAccumulator32<const SIGNIFICAND_BITS: u32, R, C> {
    plan: BlockScalePlan<SIGNIFICAND_BITS>,
    significand: i32,
    error_numerator: u32,
    terms: C,
    inexact: bool,
    rounding: PhantomData<fn() -> R>,
}

impl<const SIGNIFICAND_BITS: u32, R, C: Copy> Copy
    for ProductAccumulator32<SIGNIFICAND_BITS, R, C>
{
}

impl<const SIGNIFICAND_BITS: u32, R, C: Copy> Clone
    for ProductAccumulator32<SIGNIFICAND_BITS, R, C>
{
    fn clone(&self) -> Self {
        *self
    }
}

const _: () = assert!(
    core::mem::size_of::<Result<ProductAccumulator32<12, NearestTiesAway, u32>, Error>>()
        == core::mem::size_of::<ProductAccumulator32<12, NearestTiesAway, u32>>()
);

impl<const SIGNIFICAND_BITS: u32, R: BinaryShiftRounding, C: CounterWord>
    ProductAccumulator32<SIGNIFICAND_BITS, R, C>
{
    /// Creates an empty accumulator from a proved plan, rejecting plans `C` (`u8`, `u16`, or `u32`)
    /// cannot count.
    pub const fn new(plan: BlockScalePlan<SIGNIFICAND_BITS>) -> Result<Self, Error> {
        const {
            assert!(
                personality_counter_holds(C::BITS, 0),
                "a 32-bit personality counts in u8, u16 or u32"
            )
        };
        if !personality_counter_holds(C::BITS, plan.maximum_terms.get()) {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self::empty(plan))
    }
}

impl<const SIGNIFICAND_BITS: u32, R, C: CounterWord> ProductAccumulator32<SIGNIFICAND_BITS, R, C> {
    const fn empty(plan: BlockScalePlan<SIGNIFICAND_BITS>) -> Self {
        Self {
            plan,
            significand: 0,
            error_numerator: 0,
            terms: C::ZERO,
            inexact: false,
            rounding: PhantomData,
        }
    }

    /// Returns the immutable scale plan.
    pub const fn plan(&self) -> BlockScalePlan<SIGNIFICAND_BITS> {
        self.plan
    }
}

impl<const SIGNIFICAND_BITS: u32, R: BinaryShiftRounding, C: Copy>
    ProductAccumulator32<SIGNIFICAND_BITS, R, C>
{
    /// Returns the represented product sum and its analytic error envelope.
    pub const fn result(&self) -> ScaledProductSum32<C> {
        const { assert!(R::ERROR_FRACTION_BITS <= 15) };
        let product_exponent = 2 * self.plan.binary_shift.get();
        ScaledProductSum32 {
            significand: self.significand,
            binary_exponent: product_exponent,
            absolute_error: BinaryErrorBound32 {
                numerator: if self.inexact {
                    self.error_numerator
                } else {
                    0
                },
                binary_exponent: product_exponent as i32 - 2 * R::ERROR_FRACTION_BITS as i32,
            },
            terms: self.terms,
            quality: Quality::from_flags(self.inexact, false),
        }
    }
}

c0nst::c0nst! {
    impl<const SIGNIFICAND_BITS: u32, R: BinaryShiftRounding, C: CounterWord>
        ProductAccumulator32<SIGNIFICAND_BITS, R, C>
    {
        /// Adds one product transactionally, rejecting out-of-envelope operands or full capacity.
        pub c0nst fn try_add_product(&mut self, left: i32, right: i32) -> Result<(), Error>
        where
            R: [c0nst] BinaryShiftRounding,
            C: [c0nst] CounterWord,
        {
            if self.terms.to_u32_saturating() >= self.plan.maximum_terms.get()
                || left.unsigned_abs() > self.plan.maximum_magnitude
                || right.unsigned_abs() > self.plan.maximum_magnitude
            {
                return Err(Error::CapacityExceeded);
            }
            self.add_proven_product(left, right);
            Ok(())
        }

        /// Accumulates one product already checked against `self.plan`.
        c0nst fn add_proven_product(&mut self, left: i32, right: i32)
        where
            R: [c0nst] BinaryShiftRounding,
            C: [c0nst] CounterWord,
        {
            let left = R::round_shift(left, self.plan.binary_shift);
            let right = R::round_shift(right, self.plan.binary_shift);
            // `BlockScalePlan` proves rounded magnitudes fit `i16`, product sums fit `i32`,
            // accumulated error numerators fit `u32`, and `terms < maximum_terms <= C::MAX`.
            let left_i16 = left.value as i16;
            let right_i16 = right.value as i16;
            let product = (left_i16 as i32) * (right_i16 as i32);
            self.significand += product;
            self.error_numerator +=
                product_error_numerator::<R>(left_i16, right_i16, self.plan.binary_shift.get());
            self.terms = self.terms.saturating_add(C::ONE);
            self.inexact |= left.inexact || right.inexact;
        }
    }
}

const fn product_error_numerator<R: BinaryShiftRounding>(left: i16, right: i16, shift: u32) -> u32 {
    const {
        assert!(
            R::ERROR_FRACTION_BITS <= 1 && R::MAX_ERROR_NUMERATOR <= 1,
            "error-bound headroom assumes sealed binary-shift rounding constants"
        )
    };
    if shift == 0 {
        return 0;
    }
    let unit = 1_u32 << R::ERROR_FRACTION_BITS;
    let linear =
        (left.unsigned_abs() as u32 + right.unsigned_abs() as u32) * unit * R::MAX_ERROR_NUMERATOR;
    let square = R::MAX_ERROR_NUMERATOR * R::MAX_ERROR_NUMERATOR;
    linear + square
}

/// Exact signed ratio with 32-bit numerator and strictly positive 32-bit denominator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SignedRatio32 {
    /// Ratio numerator.
    pub numerator: i32,
    /// Ratio denominator.
    pub denominator: NonZeroU32,
}

const _: () =
    assert!(core::mem::size_of::<Option<SignedRatio32>>() == core::mem::size_of::<SignedRatio32>());

/// Non-empty count, exact sum, mean, and block-scaled sum of squares from [`BlockMoments32`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockMomentsSnapshot32<C: CounterWord> {
    /// Accepted sample count.
    pub samples: C::NonZero,
    /// Exact sample sum under the construction-time envelope.
    pub sum: i32,
    /// Exact cumulative mean ratio.
    pub mean: SignedRatio32,
    /// Scaled sum of squares and its error contract.
    pub sum_of_squares: ScaledProductSum32<C>,
    /// Aggregate arithmetic quality.
    pub quality: Quality,
}

const _: () = assert!(
    core::mem::size_of::<Option<BlockMomentsSnapshot32<u8>>>()
        == core::mem::size_of::<BlockMomentsSnapshot32<u8>>()
        && core::mem::size_of::<Option<BlockMomentsSnapshot32<u16>>>()
            == core::mem::size_of::<BlockMomentsSnapshot32<u16>>()
        && core::mem::size_of::<Option<BlockMomentsSnapshot32<u32>>>()
            == core::mem::size_of::<BlockMomentsSnapshot32<u32>>()
);

/// Bounded online moments of `S` samples using no primitive wider than 32 bits, counting in `C`.
#[derive(Debug, Eq, PartialEq)]
pub struct BlockMoments32<const SIGNIFICAND_BITS: u32, R, C, S> {
    sum: i32,
    squares: ProductAccumulator32<SIGNIFICAND_BITS, R, C>,
    word: PhantomData<fn() -> S>,
}

const _: () = assert!(
    core::mem::size_of::<Result<BlockMoments32<12, NearestTiesAway, u32, i16>, Error>>()
        == core::mem::size_of::<BlockMoments32<12, NearestTiesAway, u32, i16>>()
);

impl<const SIGNIFICAND_BITS: u32, R, C: Copy, S> Copy
    for BlockMoments32<SIGNIFICAND_BITS, R, C, S>
{
}

impl<const SIGNIFICAND_BITS: u32, R, C: Copy, S> Clone
    for BlockMoments32<SIGNIFICAND_BITS, R, C, S>
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<const SIGNIFICAND_BITS: u32, R, C: CounterWord, S> BlockMoments32<SIGNIFICAND_BITS, R, C, S> {
    /// Clears accumulated state without changing its proved envelope.
    pub const fn reset(&mut self) {
        self.sum = 0;
        self.squares = ProductAccumulator32::empty(self.squares.plan);
    }
}

impl<const SIGNIFICAND_BITS: u32, R: BinaryShiftRounding, C: CounterWord, S: PersonalityWord>
    BlockMoments32<SIGNIFICAND_BITS, R, C, S>
{
    /// Constructs empty moments after proving `i32` sum headroom and `C` counter capacity.
    pub const fn new(maximum_sample_magnitude: u32, maximum_samples: u32) -> Result<Self, Error> {
        const {
            assert!(
                personality_counter_holds(C::BITS, 0),
                "a 32-bit personality counts in u8, u16 or u32"
            )
        };
        if maximum_samples == 0
            || !personality_envelope_32::<S>(maximum_samples, maximum_sample_magnitude)
            || !personality_counter_holds(C::BITS, maximum_samples)
        {
            return Err(Error::InvalidConfiguration);
        }
        let plan = crate::const_try!(BlockScalePlan::new(
            maximum_sample_magnitude,
            maximum_samples,
        ));
        Ok(Self {
            sum: 0,
            squares: ProductAccumulator32::empty(plan),
            word: PhantomData,
        })
    }
}

c0nst::c0nst! {
    impl<const SIGNIFICAND_BITS: u32, R: BinaryShiftRounding, C: CounterWord, S: PersonalityWord>
        BlockMoments32<SIGNIFICAND_BITS, R, C, S>
    {
        /// Accepts one sample transactionally in constant work.
        pub c0nst fn update(&mut self, sample: S) -> Result<(), Error>
        where
            R: [c0nst] BinaryShiftRounding,
            C: [c0nst] CounterWord,
            S: [c0nst] PersonalityWord,
        {
            let Some(sample) = sample.to_i32() else {
                return Err(Error::CapacityExceeded);
            };
            if self.squares.terms.to_u32_saturating() >= self.squares.plan.maximum_terms.get()
                || sample.unsigned_abs() > self.squares.plan.maximum_magnitude
            {
                return Err(Error::CapacityExceeded);
            }
            // Construction proved `maximum_samples * maximum_sample_magnitude <= i32::MAX` and
            // `maximum_samples <= C::MAX`, so none of these updates can overflow.
            self.sum += sample;
            self.squares.add_proven_product(sample, sample);
            Ok(())
        }

        /// Appends compatible moments transactionally.
        pub c0nst fn merge(&mut self, newer: &Self) -> Result<(), Error>
        where
            C: [c0nst] CounterWord,
        {
            if self.squares.plan.maximum_magnitude != newer.squares.plan.maximum_magnitude
                || self.squares.plan.maximum_terms.get() != newer.squares.plan.maximum_terms.get()
            {
                return Err(Error::InvalidConfiguration);
            }
            let Some(samples) = self.squares.terms.checked_add(newer.squares.terms) else {
                return Err(Error::CapacityExceeded);
            };
            if samples.to_u32_saturating() > self.squares.plan.maximum_terms.get() {
                return Err(Error::CapacityExceeded);
            }
            // `samples <= maximum_terms <= C::MAX` and both envelopes match, so none of these
            // sums can overflow.
            self.sum += newer.sum;
            self.squares.significand += newer.squares.significand;
            self.squares.error_numerator += newer.squares.error_numerator;
            self.squares.terms = samples;
            self.squares.inexact |= newer.squares.inexact;
            Ok(())
        }

        /// Returns `None` until the first sample is accepted.
        pub c0nst fn snapshot(&self) -> Option<BlockMomentsSnapshot32<C>>
        where
            C: [c0nst] CounterWord,
        {
            let Some(samples) = self.squares.terms.into_nonzero() else {
                return None;
            };
            // `C::BITS <= 32` is asserted at construction and `samples >= 1`, so `denominator` is
            // exact.
            let denominator =
                NonZeroU32::MIN.saturating_add(self.squares.terms.to_u32_saturating() - 1);
            let squares = self.squares.result();
            Some(BlockMomentsSnapshot32 {
                samples,
                sum: self.sum,
                mean: SignedRatio32 {
                    numerator: self.sum,
                    denominator,
                },
                sum_of_squares: squares,
                quality: squares.quality,
            })
        }
    }
}

/// Ratio represented as `(numerator * 2^numerator_binary_exponent) / denominator`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScaledUnsignedRatio32 {
    /// Nonnegative numerator significand.
    pub numerator: u32,
    /// Binary exponent applied to the numerator.
    pub numerator_binary_exponent: u32,
    /// Strictly positive denominator.
    pub denominator: NonZeroU32,
    /// Absolute error bound on the un-divided numerator.
    pub numerator_absolute_error: BinaryErrorBound32,
}

const _: () = assert!(
    core::mem::size_of::<Option<ScaledUnsignedRatio32>>()
        == core::mem::size_of::<ScaledUnsignedRatio32>()
);

/// Exact centered population variance under a caller-proved 64-bit envelope.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BoundedVariance64 {
    /// Number of samples.
    pub samples: NonZeroU32,
    /// Exact mean ratio.
    pub mean: crate::arithmetic::SignedRatio,
    /// Exact sum of `(N * x[i] - sum(x))^2`.
    pub centered_energy: u64,
    /// Exact population variance with denominator `N^3`.
    pub population_variance: crate::arithmetic::UnsignedRatio,
    /// Always [`Quality::Complete`] on success.
    pub quality: Quality,
}

const _: () = assert!(
    core::mem::size_of::<Result<BoundedVariance64, Error>>()
        == core::mem::size_of::<BoundedVariance64>()
);

/// Reusable exact centered artifact for primitive 64-bit reductions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BoundedCenteredArtifact64 {
    samples: NonZeroU32,
    sum: i64,
    energy: u64,
}

const _: () = assert!(
    core::mem::size_of::<Option<BoundedCenteredArtifact64>>()
        == core::mem::size_of::<BoundedCenteredArtifact64>()
);

impl BoundedCenteredArtifact64 {
    /// Number of samples represented by the artifact.
    pub const fn samples(self) -> NonZeroU32 {
        self.samples
    }

    /// Exact sample sum used by the centered transform.
    pub const fn sum(self) -> i64 {
        self.sum
    }

    /// Exact sum of `(N * x[i] - sum(x))^2`.
    pub const fn energy(self) -> u64 {
        self.energy
    }
}

/// One exact primitive-64 lag correlation over a bounded centered artifact.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BoundedCorrelation64 {
    /// Positive lag in samples.
    pub lag: NonZeroU32,
    /// Number of paired products.
    pub pairs: NonZeroU32,
    /// Exact signed centered-product sum.
    pub centered_product: i64,
    /// Full-energy-normalized correlation truncated toward zero in signed Q30.
    pub correlation_q30: Option<i32>,
    /// Q30 normalization is approximate; the unnormalized product is exact.
    pub quality: Quality,
}

const _: () = assert!(
    core::mem::size_of::<Result<BoundedCorrelation64, Error>>()
        == core::mem::size_of::<BoundedCorrelation64>()
);

/// Reusable construction-time proof for exact centered variance in primitive 64-bit arithmetic.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BoundedExact64Plan {
    maximum_samples: NonZeroU32,
    maximum_sample_magnitude: u32,
    maximum_centered_magnitude: u64,
    maximum_centered_energy: u64,
}

const _: () = assert!(
    core::mem::size_of::<Option<BoundedExact64Plan>>()
        == core::mem::size_of::<BoundedExact64Plan>()
);

/// Sufficient caller proof for limb-exact centered operand admission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LimbCenteredRangePlan32 {
    maximum_samples: NonZeroU32,
    maximum_sample_span: u32,
    maximum_centered_magnitude: u32,
}

const _: () = assert!(
    core::mem::size_of::<Option<LimbCenteredRangePlan32>>()
        == core::mem::size_of::<LimbCenteredRangePlan32>()
);

impl LimbCenteredRangePlan32 {
    /// Proves `(maximum_samples - 1) * maximum_sample_span <= limb_operand_magnitude::<S>()`.
    pub const fn new<S: PersonalityWord>(
        maximum_samples: u32,
        maximum_sample_span: u32,
    ) -> Result<Self, Error> {
        let Some(maximum_samples) = NonZeroU32::new(maximum_samples) else {
            return Err(Error::InvalidConfiguration);
        };
        if maximum_sample_span > word_span::<S>() {
            return Err(Error::InvalidConfiguration);
        }
        let maximum_centered_magnitude =
            match (maximum_samples.get() - 1).checked_mul(maximum_sample_span) {
                Some(value) => value,
                None => return Err(Error::Overflow),
            };
        if maximum_centered_magnitude > limb_operand_magnitude::<S>() {
            return Err(Error::PrecisionBudgetExceeded);
        }
        Ok(Self {
            maximum_samples,
            maximum_sample_span,
            maximum_centered_magnitude,
        })
    }

    /// Largest runtime window covered by the proof.
    pub const fn maximum_samples(self) -> u32 {
        self.maximum_samples.get()
    }

    /// Largest declared `max(sample) - min(sample)` covered by the proof.
    pub const fn maximum_sample_span(self) -> u32 {
        self.maximum_sample_span
    }

    /// Conservative maximum centered magnitude proved by this plan.
    pub const fn maximum_centered_magnitude(self) -> u32 {
        self.maximum_centered_magnitude
    }
}

impl BoundedExact64Plan {
    /// Proves that `maximum_samples` `S` samples of magnitude `maximum_sample_magnitude` fit the
    /// exact 64-bit centered equation.
    pub const fn new<S: PersonalityWord>(
        maximum_samples: u32,
        maximum_sample_magnitude: u32,
    ) -> Result<Self, Error> {
        let Some(maximum_samples) = NonZeroU32::new(maximum_samples) else {
            return Err(Error::InvalidConfiguration);
        };
        if maximum_sample_magnitude > S::MAGNITUDE {
            return Err(Error::InvalidConfiguration);
        }
        let scaled = (maximum_samples.get() as u64) * (maximum_sample_magnitude as u64);
        let maximum_centered_magnitude = match scaled.checked_mul(2) {
            Some(value) => value,
            None => return Err(Error::Overflow),
        };
        let centered_square =
            match maximum_centered_magnitude.checked_mul(maximum_centered_magnitude) {
                Some(value) => value,
                None => return Err(Error::PrecisionBudgetExceeded),
            };
        let maximum_centered_energy =
            match centered_square.checked_mul(maximum_samples.get() as u64) {
                Some(value) => value,
                None => return Err(Error::PrecisionBudgetExceeded),
            };
        Ok(Self {
            maximum_samples,
            maximum_sample_magnitude,
            maximum_centered_magnitude,
            maximum_centered_energy,
        })
    }

    /// Maximum admitted sample count.
    pub const fn maximum_samples(self) -> u32 {
        self.maximum_samples.get()
    }

    /// Maximum admitted absolute sample value.
    pub const fn maximum_sample_magnitude(self) -> u32 {
        self.maximum_sample_magnitude
    }

    /// Conservative maximum centered magnitude used by the proof.
    pub const fn maximum_centered_magnitude(self) -> u64 {
        self.maximum_centered_magnitude
    }

    /// Conservative maximum centered energy used by the proof.
    pub const fn maximum_centered_energy(self) -> u64 {
        self.maximum_centered_energy
    }
}

/// Borrowed sample view bound to its [`BoundedCenteredArtifact64`] for multi-lag correlation.
#[derive(Debug, Eq, PartialEq)]
pub struct BoundedCenteredWindow64<'a, V: ?Sized, S> {
    samples: &'a V,
    artifact: BoundedCenteredArtifact64,
    word: PhantomData<fn() -> S>,
}

const _: () = assert!(
    core::mem::size_of::<Option<BoundedCenteredWindow64<'_, [i16], i16>>>()
        == core::mem::size_of::<BoundedCenteredWindow64<'_, [i16], i16>>()
);

impl<V: ?Sized, S> Copy for BoundedCenteredWindow64<'_, V, S> {}

impl<V: ?Sized, S> Clone for BoundedCenteredWindow64<'_, V, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V: ?Sized, S> BoundedCenteredWindow64<'_, V, S> {
    /// Returns the owned centered artifact summary.
    pub const fn artifact(self) -> BoundedCenteredArtifact64 {
        self.artifact
    }

    /// Evaluates exact population variance from the bound centered artifact.
    pub const fn variance(self) -> Result<BoundedVariance64, Error> {
        bounded_variance_with_artifact(self.artifact)
    }
}

c0nst::c0nst! {
    c0nst fn bounded_exact_variance<const MAX_SAMPLES: u32, S: [c0nst] PersonalityWord>(
        samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
        maximum_sample_magnitude: u32,
    ) -> Result<BoundedVariance64, Error> {
        let plan = crate::const_try!(BoundedExact64Plan::new::<S>(
            MAX_SAMPLES,
            maximum_sample_magnitude,
        ));
        bounded_exact_variance_with_plan(samples, plan)
    }

    c0nst fn bounded_exact_variance_with_plan<S: [c0nst] PersonalityWord>(
        samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
        plan: BoundedExact64Plan,
    ) -> Result<BoundedVariance64, Error> {
        let count = crate::const_try!(validated_bounded_count(samples.len(), plan));
        crate::const_try!(cube_u64(count));
        let artifact = crate::const_try!(bounded_centered_artifact_with_plan(samples, plan));
        bounded_variance_with_artifact(artifact)
    }

    /// Builds one exact centered artifact under a reusable primitive-64 proof.
    pub c0nst fn bounded_centered_artifact_with_plan<S: [c0nst] PersonalityWord>(
        samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
        plan: BoundedExact64Plan,
    ) -> Result<BoundedCenteredArtifact64, Error> {
        let nonzero_count = crate::const_try!(validated_bounded_count(samples.len(), plan));
        let count = nonzero_count.get();
        let len = count as usize;
        let max_mag = plan.maximum_sample_magnitude as u64;

        let mut sum = 0_i64;
        let mut index = 0_usize;
        while index < len {
            let sample = match samples.sample(index) {
                Some(value) => value.to_i64(),
                None => return Err(Error::ViewContractViolation),
            };
            if sample.unsigned_abs() > max_mag {
                return Err(Error::CapacityExceeded);
            }
            // `plan` proves `2 * count * max_mag <= u32::MAX`, so `|sum| <= i32::MAX`.
            sum += sample;
            index += 1;
        }
        let mut energy = 0_u64;
        let mut index = 0_usize;
        while index < len {
            let sample = match samples.sample(index) {
                Some(value) => value.to_i64(),
                None => return Err(Error::ViewContractViolation),
            };
            if sample.unsigned_abs() > max_mag {
                return Err(Error::CapacityExceeded);
            }
            // Checking `|sample| <= max_mag` in both passes keeps `|centered| <= u32::MAX` and
            // `energy <= maximum_centered_energy <= u64::MAX` even if a view mutates between passes.
            let centered = (count as i64) * sample - sum;
            let mag = centered.unsigned_abs();
            energy += mag * mag;
            index += 1;
        }
        Ok(BoundedCenteredArtifact64 {
            samples: nonzero_count,
            sum,
            energy,
        })
    }

    /// Binds `samples` to its exact centered artifact under a reusable primitive-64 proof.
    pub c0nst fn bounded_centered_window_with_plan<'a, S, V>(
        samples: &'a V,
        plan: BoundedExact64Plan,
    ) -> Result<BoundedCenteredWindow64<'a, V, S>, Error>
    where
        S: [c0nst] PersonalityWord,
        V: [c0nst] crate::view::SampleView<S> + ?Sized,
    {
        let artifact = crate::const_try!(bounded_centered_artifact_with_plan(samples, plan));
        Ok(BoundedCenteredWindow64 {
            samples,
            artifact,
            word: PhantomData,
        })
    }
}

/// Evaluates exact population variance from a bounded primitive-64 artifact.
pub const fn bounded_variance_with_artifact(
    artifact: BoundedCenteredArtifact64,
) -> Result<BoundedVariance64, Error> {
    let denominator = crate::const_try!(cube_u64(artifact.samples));
    Ok(BoundedVariance64 {
        samples: artifact.samples,
        mean: crate::arithmetic::SignedRatio {
            numerator: artifact.sum,
            denominator: artifact.samples,
        },
        centered_energy: artifact.energy,
        population_variance: crate::arithmetic::UnsignedRatio {
            numerator: artifact.energy,
            denominator,
        },
        quality: Quality::Complete,
    })
}

c0nst::c0nst! {
    impl<V: ?Sized, S> BoundedCenteredWindow64<'_, V, S> {
        /// Evaluates one exact lag correlation reusing the bound window's centered artifact.
        ///
        /// ```
        /// use core::num::NonZeroU32;
        /// use krabilorean::personality::BoundedExact64;
        ///
        /// let samples = [-4_i16, 0, 4, 8];
        /// let window = BoundedExact64::<8>::centered_window(&samples, 8)?;
        /// let lag1 = window.correlation(NonZeroU32::new(1).unwrap())?;
        /// let lag2 = window.correlation(NonZeroU32::new(2).unwrap())?;
        /// assert!(lag1.correlation_q30.is_some() && lag2.correlation_q30.is_some());
        /// # Ok::<(), krabilorean::Error>(())
        /// ```
        pub c0nst fn correlation(&self, lag: NonZeroU32) -> Result<BoundedCorrelation64, Error>
        where
            S: [c0nst] PersonalityWord,
            V: [c0nst] crate::view::SampleView<S>,
        {
            if self.artifact.energy > i64::MAX as u64 {
                return Err(Error::PrecisionBudgetExceeded);
            }
            let pairs = crate::const_try!(lag_pairs(self.artifact.samples, lag));
            if self.artifact.energy == 0 {
                return Ok(BoundedCorrelation64 {
                    lag,
                    pairs,
                    centered_product: 0,
                    correlation_q30: None,
                    quality: Quality::Approximate,
                });
            }
            let lag_offset = lag.get() as usize;
            let pair_count = pairs.get() as usize;
            // Non-zero energy implies `maximum_sample_magnitude >= 1`, so `count <= i32::MAX` and
            // `|artifact.sum| <= i32::MAX`; `count * sample - sum` therefore fits `i64`.
            let count = self.artifact.samples.get() as i64;
            let mut centered_product = 0_i64;
            let mut index = 0_usize;
            while index < pair_count {
                let left = match self.samples.sample(index) {
                    Some(sample) => count * sample.to_i64() - self.artifact.sum,
                    None => return Err(Error::ViewContractViolation),
                };
                let right = match self.samples.sample(index + lag_offset) {
                    Some(sample) => count * sample.to_i64() - self.artifact.sum,
                    None => return Err(Error::ViewContractViolation),
                };
                let product = match left.checked_mul(right) {
                    Some(value) => value,
                    None => return Err(Error::Overflow),
                };
                centered_product = match centered_product.checked_add(product) {
                    Some(value) => value,
                    None => return Err(Error::Overflow),
                };
                index += 1;
            }
            let correlation_q30 = Some(crate::const_try!(crate::arithmetic::ratio_to_q30(
                centered_product,
                self.artifact.energy,
            )));
            Ok(BoundedCorrelation64 {
                lag,
                pairs,
                centered_product,
                correlation_q30,
                quality: Quality::Approximate,
            })
        }
    }
}

/// Reusable exact centered artifact whose products multiply [`PersonalityWord::Operand`] values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LimbCenteredArtifact32 {
    samples: NonZeroU32,
    sum: i32,
    maximum_centered_magnitude: u32,
    energy: DoubleWord32,
}

const _: () = assert!(
    core::mem::size_of::<Option<LimbCenteredArtifact32>>()
        == core::mem::size_of::<LimbCenteredArtifact32>()
);

impl LimbCenteredArtifact32 {
    /// Number of samples represented by the artifact.
    pub const fn samples(self) -> NonZeroU32 {
        self.samples
    }

    /// Exact sample sum used by the centered transform.
    pub const fn sum(self) -> i32 {
        self.sum
    }

    /// Largest exact centered operand observed in this window.
    pub const fn maximum_centered_magnitude(self) -> u32 {
        self.maximum_centered_magnitude
    }

    /// Exact centered energy as two 32-bit limbs.
    pub const fn energy(self) -> DoubleWord32 {
        self.energy
    }
}

/// Exact limb-based population variance using no primitive integer wider than 32 bits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LimbVariance32 {
    /// Number of samples.
    pub samples: NonZeroU32,
    /// Exact mean ratio.
    pub mean: SignedRatio32,
    /// Exact sum of `(N * x[i] - sum(x))^2` as two 32-bit limbs.
    pub centered_energy: DoubleWord32,
    /// Exact population-variance denominator `N^3`.
    pub population_variance_denominator: NonZeroU32,
    /// Always [`Quality::Complete`] on success.
    pub quality: Quality,
}

const _: () = assert!(
    core::mem::size_of::<Result<LimbVariance32, Error>>() == core::mem::size_of::<LimbVariance32>()
);

/// One exact limb-based lag correlation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LimbCorrelation32 {
    /// Positive lag in samples.
    pub lag: NonZeroU32,
    /// Number of paired products.
    pub pairs: NonZeroU32,
    /// Exact signed centered-product sum as two 32-bit limbs.
    pub centered_product: SignedDoubleWord32,
    /// Full-energy-normalized correlation truncated toward zero in signed Q30.
    pub correlation_q30: Option<i32>,
    /// Q30 normalization is approximate; the unnormalized product is exact.
    pub quality: Quality,
}

const _: () = assert!(
    core::mem::size_of::<Result<LimbCorrelation32, Error>>()
        == core::mem::size_of::<LimbCorrelation32>()
);

/// Borrowed sample view bound to its [`LimbCenteredArtifact32`] for multi-lag correlation.
#[derive(Debug, Eq, PartialEq)]
pub struct LimbCenteredWindow32<'a, V: ?Sized, S> {
    samples: &'a V,
    artifact: LimbCenteredArtifact32,
    word: PhantomData<fn() -> S>,
}

const _: () = assert!(
    core::mem::size_of::<Option<LimbCenteredWindow32<'_, [i16], i16>>>()
        == core::mem::size_of::<LimbCenteredWindow32<'_, [i16], i16>>()
);

impl<V: ?Sized, S> Copy for LimbCenteredWindow32<'_, V, S> {}

impl<V: ?Sized, S> Clone for LimbCenteredWindow32<'_, V, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V: ?Sized, S> LimbCenteredWindow32<'_, V, S> {
    /// Returns the owned centered artifact summary.
    pub const fn artifact(self) -> LimbCenteredArtifact32 {
        self.artifact
    }

    /// Evaluates exact population variance from the bound limb artifact.
    pub const fn variance(self) -> Result<LimbVariance32, Error> {
        limb_variance_with_artifact(self.artifact)
    }
}

c0nst::c0nst! {
    /// Builds an exact centered artifact after observing and proving its word-width operand bound.
    pub c0nst fn limb_centered_artifact<S: [c0nst] PersonalityWord>(
        samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
        maximum_sample_magnitude: u32,
    ) -> Result<LimbCenteredArtifact32, Error> {
        let nonzero_count = crate::const_try!(validated_32_count::<S>(
            samples.len(),
            maximum_sample_magnitude,
        ));
        let count = nonzero_count.get();
        let (sum, minimum_centered, maximum_centered) = crate::const_try!(
            scan_32_centered_extrema(samples, count, maximum_sample_magnitude)
        );
        if S::operand(minimum_centered).is_none() || S::operand(maximum_centered).is_none() {
            return Err(Error::PrecisionBudgetExceeded);
        }
        let min_abs = minimum_centered.unsigned_abs();
        let max_abs = maximum_centered.unsigned_abs();
        let maximum_centered_magnitude = if min_abs > max_abs { min_abs } else { max_abs };

        if maximum_centered_magnitude == 0 {
            return Ok(LimbCenteredArtifact32 {
                samples: nonzero_count,
                sum,
                maximum_centered_magnitude,
                energy: DoubleWord32::ZERO,
            });
        }

        let len = count as usize;
        let mut energy = DoubleWord32::ZERO;
        let mut index = 0_usize;
        while index < len {
            let sample = crate::const_try!(admitted_sample(
                samples,
                index,
                maximum_sample_magnitude,
            ));
            let centered = crate::const_try!(centered_value(count, sample, sum));
            let Some(centered) = S::operand(centered) else {
                return Err(Error::PrecisionBudgetExceeded);
            };
            energy = crate::const_try!(limb_add_square::<S>(energy, centered));
            index += 1;
        }
        Ok(LimbCenteredArtifact32 {
            samples: nonzero_count,
            sum,
            maximum_centered_magnitude,
            energy,
        })
    }

    /// Binds `samples` to its limb-exact centered artifact for multi-lag correlation reuse.
    pub c0nst fn limb_centered_window<'a, S, V>(
        samples: &'a V,
        maximum_sample_magnitude: u32,
    ) -> Result<LimbCenteredWindow32<'a, V, S>, Error>
    where
        S: [c0nst] PersonalityWord,
        V: [c0nst] crate::view::SampleView<S> + ?Sized,
    {
        let artifact = crate::const_try!(limb_centered_artifact(
            samples,
            maximum_sample_magnitude,
        ));
        Ok(LimbCenteredWindow32 {
            samples,
            artifact,
            word: PhantomData,
        })
    }
}

/// Evaluates exact population variance from a limb-exact centered artifact.
pub const fn limb_variance_with_artifact(
    artifact: LimbCenteredArtifact32,
) -> Result<LimbVariance32, Error> {
    let denominator = crate::const_try!(cube_u32(artifact.samples));
    Ok(LimbVariance32 {
        samples: artifact.samples,
        mean: SignedRatio32 {
            numerator: artifact.sum,
            denominator: artifact.samples,
        },
        centered_energy: artifact.energy,
        population_variance_denominator: denominator,
        quality: Quality::Complete,
    })
}

c0nst::c0nst! {
    impl<V: ?Sized, S> LimbCenteredWindow32<'_, V, S> {
        /// Evaluates one exact limb-based lag correlation reusing the bound window's artifact.
        ///
        /// ```
        /// use core::num::NonZeroU32;
        /// use krabilorean::personality::LimbExact32;
        ///
        /// let samples = [-4_i16, 0, 4, 8];
        /// let window = LimbExact32::centered_window(&samples, 8)?;
        /// let lag1 = window.correlation(NonZeroU32::new(1).unwrap())?;
        /// let lag2 = window.correlation(NonZeroU32::new(2).unwrap())?;
        /// assert!(lag1.correlation_q30.is_some() && lag2.correlation_q30.is_some());
        /// # Ok::<(), krabilorean::Error>(())
        /// ```
        pub c0nst fn correlation(&self, lag: NonZeroU32) -> Result<LimbCorrelation32, Error>
        where
            S: [c0nst] PersonalityWord,
            V: [c0nst] crate::view::SampleView<S>,
        {
            let pairs = crate::const_try!(lag_pairs(self.artifact.samples, lag));
            if self.artifact.energy.is_zero() {
                return Ok(LimbCorrelation32 {
                    lag,
                    pairs,
                    centered_product: SignedDoubleWord32::ZERO,
                    correlation_q30: None,
                    quality: Quality::Approximate,
                });
            }
            let lag_offset = lag.get() as usize;
            let pair_count = pairs.get() as usize;
            // Wide words accumulate positive and negative magnitudes separately so canceling
            // prefixes cannot spuriously overflow `i64`; by AM-GM,
            // `positive + negative <= energy <= u64::MAX`.
            let mut positive = DoubleWord32::ZERO;
            let mut negative = DoubleWord32::ZERO;
            // Narrow words: `pairs < 2^32` products of magnitude `<= 2^30` keep every prefix
            // within `2^62`, so one signed sum is exact.
            let mut narrow = SignedDoubleWord32::ZERO;
            let sample_limit = recheck_limit::<S>(self.artifact.samples);
            let mut index = 0_usize;
            while index < pair_count {
                let left = crate::const_try!(sample_i32(self.samples, index));
                let right = crate::const_try!(sample_i32(self.samples, index + lag_offset));
                let left = crate::const_try!(rechecked_centered_value(
                    self.artifact.samples.get(),
                    sample_limit,
                    left,
                    self.artifact.sum,
                ));
                let right = crate::const_try!(rechecked_centered_value(
                    self.artifact.samples.get(),
                    sample_limit,
                    right,
                    self.artifact.sum,
                ));
                let Some(left) = S::operand(left) else {
                    return Err(Error::PrecisionBudgetExceeded);
                };
                let Some(right) = S::operand(right) else {
                    return Err(Error::PrecisionBudgetExceeded);
                };
                let left = S::operand_to_i32(left);
                let right = S::operand_to_i32(right);
                if 2 * S::BITS <= i32::BITS {
                    narrow = narrow.add_i32_proven(left.wrapping_mul(right));
                } else {
                    let magnitude =
                        LimbExact32::multiply_u32(left.unsigned_abs(), right.unsigned_abs());
                    if (left < 0) != (right < 0) {
                        negative = crate::const_try!(negative.checked_add(magnitude));
                    } else {
                        positive = crate::const_try!(positive.checked_add(magnitude));
                    }
                }
                index += 1;
            }
            let centered_product = if 2 * S::BITS <= i32::BITS {
                narrow
            } else {
                let (is_negative, magnitude) = if positive.is_less_than(negative) {
                    (true, negative.sub_proven(positive))
                } else {
                    (false, positive.sub_proven(negative))
                };
                crate::const_try!(SignedDoubleWord32::from_magnitude(is_negative, magnitude))
            };
            let correlation_q30 = Some(crate::const_try!(ratio_to_q30_limbs(
                centered_product,
                self.artifact.energy,
            )));
            Ok(LimbCorrelation32 {
                lag,
                pairs,
                centered_product,
                correlation_q30,
                quality: Quality::Approximate,
            })
        }
    }
}

const fn ratio_to_q30_limbs(
    numerator: SignedDoubleWord32,
    denominator: DoubleWord32,
) -> Result<i32, Error> {
    let magnitude = numerator.unsigned_abs();
    if denominator.is_zero() || denominator.is_less_than(magnitude) {
        return Err(Error::InvalidConfiguration);
    }
    if magnitude.low == denominator.low && magnitude.high == denominator.high {
        return Ok(if numerator.is_negative() {
            -(1_i32 << 30)
        } else {
            1_i32 << 30
        });
    }

    let mut remainder = magnitude;
    let mut fraction = 0_u32;
    let mut bit = 0_u32;
    while bit < 30 {
        fraction <<= 1;
        let complement = denominator.sub_proven(remainder);
        if !remainder.is_less_than(complement) {
            remainder = remainder.sub_proven(complement);
            fraction |= 1;
        } else {
            // `remainder < denominator - remainder`, so doubling cannot set bit 64.
            remainder = remainder.double_proven();
        }
        bit += 1;
    }
    let positive = fraction as i32;
    Ok(if numerator.is_negative() {
        -positive
    } else {
        positive
    })
}

/// Two-pass population variance using centered block-scaled products.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockVariance32 {
    /// Number of samples.
    pub samples: NonZeroU32,
    /// Exact mean ratio.
    pub mean: SignedRatio32,
    /// Sum of `(N * x[i] - sum(x))^2` in the selected representation.
    pub centered_energy: ScaledProductSum32<u32>,
    /// Population variance with denominator `N^3`.
    pub population_variance: ScaledUnsignedRatio32,
    /// Aggregate arithmetic quality.
    pub quality: Quality,
}

const _: () = assert!(
    core::mem::size_of::<Result<BlockVariance32, Error>>()
        == core::mem::size_of::<BlockVariance32>()
);

/// Reusable centered block artifact for shared block-scaled reductions.
#[derive(Debug, Eq, PartialEq)]
pub struct BlockCenteredArtifact32<const SIGNIFICAND_BITS: u32, R> {
    samples: NonZeroU32,
    sum: i32,
    plan: BlockScalePlan<SIGNIFICAND_BITS>,
    energy: ScaledProductSum32<u32>,
    rounding: PhantomData<fn() -> R>,
}

const _: () = assert!(
    core::mem::size_of::<Result<BlockCenteredArtifact32<12, NearestTiesAway>, Error>>()
        == core::mem::size_of::<BlockCenteredArtifact32<12, NearestTiesAway>>()
);

impl<const SIGNIFICAND_BITS: u32, R> Copy for BlockCenteredArtifact32<SIGNIFICAND_BITS, R> {}

impl<const SIGNIFICAND_BITS: u32, R> Clone for BlockCenteredArtifact32<SIGNIFICAND_BITS, R> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<const SIGNIFICAND_BITS: u32, R> BlockCenteredArtifact32<SIGNIFICAND_BITS, R> {
    /// Number of samples represented by the artifact.
    pub const fn samples(self) -> NonZeroU32 {
        self.samples
    }

    /// Exact sum used by the centered transform.
    pub const fn sum(self) -> i32 {
        self.sum
    }

    /// Common scale shared by energy and lag-product accumulators.
    pub const fn plan(self) -> BlockScalePlan<SIGNIFICAND_BITS> {
        self.plan
    }

    /// Scaled full-window centered energy.
    pub const fn energy(self) -> ScaledProductSum32<u32> {
        self.energy
    }
}

/// One block-scaled lag correlation and its unnormalized product error contract.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockCorrelation32 {
    /// Positive lag in samples.
    pub lag: NonZeroU32,
    /// Number of paired products.
    pub pairs: NonZeroU32,
    /// Scaled centered-product sum.
    pub centered_product: ScaledProductSum32<u32>,
    /// Correlation of the quantized centered signal in signed Q30.
    pub correlation_q30: Option<i32>,
    /// Aggregate arithmetic quality.
    pub quality: Quality,
}

const _: () = assert!(
    core::mem::size_of::<Result<BlockCorrelation32, Error>>()
        == core::mem::size_of::<BlockCorrelation32>()
);

/// Borrowed sample view bound to its [`BlockCenteredArtifact32`] for multi-lag correlation.
#[derive(Debug, Eq, PartialEq)]
pub struct BlockCenteredWindow32<'a, const SIGNIFICAND_BITS: u32, R, V: ?Sized, S> {
    samples: &'a V,
    artifact: BlockCenteredArtifact32<SIGNIFICAND_BITS, R>,
    word: PhantomData<fn() -> S>,
}

const _: () = assert!(
    core::mem::size_of::<Result<BlockCenteredWindow32<'_, 12, NearestTiesAway, [i16], i16>, Error>>(
    ) == core::mem::size_of::<BlockCenteredWindow32<'_, 12, NearestTiesAway, [i16], i16>>()
);

impl<const SIGNIFICAND_BITS: u32, R, V: ?Sized, S> Copy
    for BlockCenteredWindow32<'_, SIGNIFICAND_BITS, R, V, S>
{
}

impl<const SIGNIFICAND_BITS: u32, R, V: ?Sized, S> Clone
    for BlockCenteredWindow32<'_, SIGNIFICAND_BITS, R, V, S>
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<const SIGNIFICAND_BITS: u32, R, V: ?Sized, S>
    BlockCenteredWindow32<'_, SIGNIFICAND_BITS, R, V, S>
{
    /// Returns the owned centered artifact summary.
    pub const fn artifact(self) -> BlockCenteredArtifact32<SIGNIFICAND_BITS, R> {
        self.artifact
    }

    /// Evaluates population variance from the bound block artifact.
    pub const fn variance(self) -> Result<BlockVariance32, Error> {
        block_variance_with_artifact(self.artifact)
    }
}

c0nst::c0nst! {
    /// Builds a reusable centered block artifact in two bounded passes.
    pub c0nst fn block_centered_artifact<
        const SIGNIFICAND_BITS: u32,
        R: [c0nst] BinaryShiftRounding,
        S: [c0nst] PersonalityWord,
    >(
        samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
        maximum_sample_magnitude: u32,
    ) -> Result<BlockCenteredArtifact32<SIGNIFICAND_BITS, R>, Error> {
        block_centered_artifact_with_precision(
            samples,
            maximum_sample_magnitude,
            BlockPrecisionPolicy::unrestricted(),
        )
    }

    /// Builds a centered block artifact from observed extrema subject to `precision`.
    pub c0nst fn block_centered_artifact_with_precision<
        const SIGNIFICAND_BITS: u32,
        R: [c0nst] BinaryShiftRounding,
        S: [c0nst] PersonalityWord,
    >(
        samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
        maximum_sample_magnitude: u32,
        precision: BlockPrecisionPolicy,
    ) -> Result<BlockCenteredArtifact32<SIGNIFICAND_BITS, R>, Error> {
        if SIGNIFICAND_BITS < 2 || SIGNIFICAND_BITS > 16 {
            return Err(Error::InvalidConfiguration);
        }
        let nonzero_count = crate::const_try!(validated_32_count::<S>(
            samples.len(),
            maximum_sample_magnitude,
        ));
        let count = nonzero_count.get();
        let (sum, minimum_centered, maximum_centered) = crate::const_try!(
            scan_32_centered_extrema(samples, count, maximum_sample_magnitude)
        );
        let min_abs = minimum_centered.unsigned_abs();
        let max_abs = maximum_centered.unsigned_abs();
        let centered_magnitude = if min_abs > max_abs { min_abs } else { max_abs };
        let plan = crate::const_try!(BlockScalePlan::<SIGNIFICAND_BITS>::new_with_precision(
            centered_magnitude,
            count,
            precision,
        ));
        block_centered_artifact_after_sum(samples, maximum_sample_magnitude, nonzero_count, sum, plan)
    }

    /// Builds a centered block artifact using one caller-approved fixed scale plan.
    pub c0nst fn block_centered_artifact_with_plan<
        const SIGNIFICAND_BITS: u32,
        R: [c0nst] BinaryShiftRounding,
        S: [c0nst] PersonalityWord,
    >(
        samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
        maximum_sample_magnitude: u32,
        plan: BlockScalePlan<SIGNIFICAND_BITS>,
    ) -> Result<BlockCenteredArtifact32<SIGNIFICAND_BITS, R>, Error> {
        let nonzero_count = crate::const_try!(validated_32_count::<S>(
            samples.len(),
            maximum_sample_magnitude,
        ));
        let count = nonzero_count.get();
        if count > plan.maximum_terms() {
            return Err(Error::InvalidConfiguration);
        }
        let (sum, minimum_centered, maximum_centered) = crate::const_try!(
            scan_32_centered_extrema(samples, count, maximum_sample_magnitude)
        );
        let min_abs = minimum_centered.unsigned_abs();
        let max_abs = maximum_centered.unsigned_abs();
        let centered_magnitude = if min_abs > max_abs { min_abs } else { max_abs };
        if centered_magnitude > plan.maximum_magnitude() {
            return Err(Error::CapacityExceeded);
        }
        block_centered_artifact_after_sum(samples, maximum_sample_magnitude, nonzero_count, sum, plan)
    }

    /// Binds `samples` to its centered block artifact for multi-lag correlation reuse.
    pub c0nst fn block_centered_window<
        'a,
        const SIGNIFICAND_BITS: u32,
        R: [c0nst] BinaryShiftRounding,
        S: [c0nst] PersonalityWord,
        V: [c0nst] crate::view::SampleView<S> + ?Sized,
    >(
        samples: &'a V,
        maximum_sample_magnitude: u32,
    ) -> Result<BlockCenteredWindow32<'a, SIGNIFICAND_BITS, R, V, S>, Error> {
        block_centered_window_with_precision(
            samples,
            maximum_sample_magnitude,
            BlockPrecisionPolicy::unrestricted(),
        )
    }

    /// Binds `samples` to a centered block artifact subject to `precision`.
    pub c0nst fn block_centered_window_with_precision<
        'a,
        const SIGNIFICAND_BITS: u32,
        R: [c0nst] BinaryShiftRounding,
        S: [c0nst] PersonalityWord,
        V: [c0nst] crate::view::SampleView<S> + ?Sized,
    >(
        samples: &'a V,
        maximum_sample_magnitude: u32,
        precision: BlockPrecisionPolicy,
    ) -> Result<BlockCenteredWindow32<'a, SIGNIFICAND_BITS, R, V, S>, Error> {
        let artifact = crate::const_try!(block_centered_artifact_with_precision(
            samples,
            maximum_sample_magnitude,
            precision,
        ));
        Ok(BlockCenteredWindow32 {
            samples,
            artifact,
            word: PhantomData,
        })
    }

    /// Binds `samples` to a centered block artifact using one caller-approved fixed scale plan.
    pub c0nst fn block_centered_window_with_plan<
        'a,
        const SIGNIFICAND_BITS: u32,
        R: [c0nst] BinaryShiftRounding,
        S: [c0nst] PersonalityWord,
        V: [c0nst] crate::view::SampleView<S> + ?Sized,
    >(
        samples: &'a V,
        maximum_sample_magnitude: u32,
        plan: BlockScalePlan<SIGNIFICAND_BITS>,
    ) -> Result<BlockCenteredWindow32<'a, SIGNIFICAND_BITS, R, V, S>, Error> {
        let artifact = crate::const_try!(block_centered_artifact_with_plan(
            samples,
            maximum_sample_magnitude,
            plan,
        ));
        Ok(BlockCenteredWindow32 {
            samples,
            artifact,
            word: PhantomData,
        })
    }

    c0nst fn block_centered_artifact_after_sum<
        const SIGNIFICAND_BITS: u32,
        R: [c0nst] BinaryShiftRounding,
        S: [c0nst] PersonalityWord,
    >(
        samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
        maximum_sample_magnitude: u32,
        count: NonZeroU32,
        sum: i32,
        plan: BlockScalePlan<SIGNIFICAND_BITS>,
    ) -> Result<BlockCenteredArtifact32<SIGNIFICAND_BITS, R>, Error> {
        let mut energy = ProductAccumulator32::<SIGNIFICAND_BITS, R, u32>::empty(plan);
        let len = count.get() as usize;
        let mut index = 0_usize;
        while index < len {
            let sample = crate::const_try!(admitted_sample(
                samples,
                index,
                maximum_sample_magnitude,
            ));
            let centered = crate::const_try!(centered_value(count.get(), sample, sum));
            crate::const_try!(energy.try_add_product(centered, centered));
            index += 1;
        }
        Ok(BlockCenteredArtifact32 {
            samples: count,
            sum,
            plan,
            energy: energy.result(),
            rounding: PhantomData,
        })
    }
}

/// Evaluates population variance from a reusable centered block artifact.
pub const fn block_variance_with_artifact<const SIGNIFICAND_BITS: u32, R>(
    artifact: BlockCenteredArtifact32<SIGNIFICAND_BITS, R>,
) -> Result<BlockVariance32, Error> {
    let denominator = crate::const_try!(cube_u32(artifact.samples));
    // Centered energy is a sum of squares in `i32`, so it is nonnegative.
    let population_variance = ScaledUnsignedRatio32 {
        numerator: artifact.energy.significand as u32,
        numerator_binary_exponent: artifact.energy.binary_exponent,
        denominator,
        numerator_absolute_error: artifact.energy.absolute_error,
    };
    Ok(BlockVariance32 {
        samples: artifact.samples,
        mean: SignedRatio32 {
            numerator: artifact.sum,
            denominator: artifact.samples,
        },
        centered_energy: artifact.energy,
        population_variance,
        quality: artifact.energy.quality,
    })
}

c0nst::c0nst! {
    /// Evaluates two-pass block-scaled population variance under a sample-magnitude envelope.
    pub c0nst fn block_variance<
        const SIGNIFICAND_BITS: u32,
        R: [c0nst] BinaryShiftRounding,
        S: [c0nst] PersonalityWord,
    >(
        samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
        maximum_sample_magnitude: u32,
    ) -> Result<BlockVariance32, Error> {
        if SIGNIFICAND_BITS < 2 || SIGNIFICAND_BITS > 16 {
            return Err(Error::InvalidConfiguration);
        }
        let count = crate::const_try!(validated_32_count::<S>(
            samples.len(),
            maximum_sample_magnitude,
        ));
        crate::const_try!(cube_u32(count));
        let artifact = crate::const_try!(block_centered_artifact::<SIGNIFICAND_BITS, R, S>(
            samples,
            maximum_sample_magnitude,
        ));
        block_variance_with_artifact(artifact)
    }

    impl<const SIGNIFICAND_BITS: u32, R: BinaryShiftRounding, V: ?Sized, S>
        BlockCenteredWindow32<'_, SIGNIFICAND_BITS, R, V, S>
    {
        /// Evaluates one full-energy-normalized block-scaled lag correlation reusing the bound
        /// window's artifact.
        ///
        /// ```
        /// use core::num::NonZeroU32;
        /// use krabilorean::personality::{BlockScaled32, NearestTiesAway};
        ///
        /// let samples = [-4_i16, 0, 4, 8];
        /// let window = BlockScaled32::<12, NearestTiesAway>::centered_window(&samples, 8)?;
        /// let lag1 = window.correlation(NonZeroU32::new(1).unwrap())?;
        /// let lag2 = window.correlation(NonZeroU32::new(2).unwrap())?;
        /// assert!(lag1.correlation_q30.is_some() && lag2.correlation_q30.is_some());
        /// # Ok::<(), krabilorean::Error>(())
        /// ```
        pub c0nst fn correlation(&self, lag: NonZeroU32) -> Result<BlockCorrelation32, Error>
        where
            R: [c0nst] BinaryShiftRounding,
            S: [c0nst] PersonalityWord,
            V: [c0nst] crate::view::SampleView<S>,
        {
            let pairs = crate::const_try!(lag_pairs(self.artifact.samples, lag));
            let lag_offset = lag.get() as usize;
            let pair_count = pairs.get() as usize;
            let mut product =
                ProductAccumulator32::<SIGNIFICAND_BITS, R, u32>::empty(self.artifact.plan);
            let sample_limit = recheck_limit::<S>(self.artifact.samples);
            let mut index = 0_usize;
            while index < pair_count {
                let left = crate::const_try!(sample_i32(self.samples, index));
                let right = crate::const_try!(sample_i32(self.samples, index + lag_offset));
                let left = crate::const_try!(rechecked_centered_value(
                    self.artifact.samples.get(),
                    sample_limit,
                    left,
                    self.artifact.sum,
                ));
                let right = crate::const_try!(rechecked_centered_value(
                    self.artifact.samples.get(),
                    sample_limit,
                    right,
                    self.artifact.sum,
                ));
                crate::const_try!(product.try_add_product(left, right));
                index += 1;
            }
            let centered_product = product.result();
            // Centered energy is a sum of squares in `i32`, so it is nonnegative.
            let energy = self.artifact.energy.significand as u32;
            let correlation_q30 = if energy == 0 {
                None
            } else {
                Some(crate::const_try!(ratio_to_q30_i32(
                    centered_product.significand,
                    energy,
                )))
            };
            Ok(BlockCorrelation32 {
                lag,
                pairs,
                centered_product,
                correlation_q30,
                quality: self
                    .artifact
                    .energy
                    .quality
                    .combine(centered_product.quality)
                    .combine(Quality::Approximate),
            })
        }
    }
}

const fn validated_bounded_count(
    len: usize,
    plan: BoundedExact64Plan,
) -> Result<NonZeroU32, Error> {
    if len == 0 {
        return Err(Error::EmptyInput);
    }
    if (len as u64) > (plan.maximum_samples.get() as u64) {
        return Err(Error::CapacityExceeded);
    }
    Ok(NonZeroU32::MIN.saturating_add(len as u32 - 1))
}

const fn validated_32_count<S: PersonalityWord>(
    len: usize,
    maximum_sample_magnitude: u32,
) -> Result<NonZeroU32, Error> {
    if len == 0 {
        return Err(Error::EmptyInput);
    }
    if (len as u32) as usize != len {
        return Err(Error::CapacityExceeded);
    }
    let count = len as u32;
    if !personality_envelope_32::<S>(count, maximum_sample_magnitude) {
        return Err(Error::InvalidConfiguration);
    }
    Ok(NonZeroU32::MIN.saturating_add(count - 1))
}

c0nst::c0nst! {
    /// Pass-1 scan returning `(sum, minimum_centered, maximum_centered)` for 32-bit artifacts.
    c0nst fn scan_32_centered_extrema<S: [c0nst] PersonalityWord>(
        samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
        count: u32,
        maximum_sample_magnitude: u32,
    ) -> Result<(i32, i32, i32), Error> {
        let len = count as usize;
        let mut sum = 0_i32;
        let mut minimum = i32::MAX;
        let mut maximum = i32::MIN;
        let mut index = 0_usize;
        while index < len {
            let sample = crate::const_try!(admitted_sample(
                samples,
                index,
                maximum_sample_magnitude,
            ));
            // `personality_envelope_32` proves `count * maximum_sample_magnitude <= i32::MAX`.
            sum += sample;
            if sample < minimum {
                minimum = sample;
            }
            if sample > maximum {
                maximum = sample;
            }
            index += 1;
        }
        let minimum_centered = crate::const_try!(centered_value(count, minimum, sum));
        let maximum_centered = crate::const_try!(centered_value(count, maximum, sum));
        Ok((sum, minimum_centered, maximum_centered))
    }
}

const fn cube_u64(value: NonZeroU32) -> Result<NonZeroU64, Error> {
    // `floor(cuberoot(u64::MAX))` proves `value^3` fits `u64`.
    let count = value.get() as u64;
    if count > 2_642_245 {
        return Err(Error::Overflow);
    }
    Ok(NonZeroU64::MIN.saturating_add(count * count * count - 1))
}

/// Positive pair count `samples - lag`, or [`Error::InvalidConfiguration`] when `lag >= samples`.
const fn lag_pairs(samples: NonZeroU32, lag: NonZeroU32) -> Result<NonZeroU32, Error> {
    if lag.get() >= samples.get() {
        return Err(Error::InvalidConfiguration);
    }
    Ok(NonZeroU32::MIN.saturating_add(samples.get() - lag.get() - 1))
}

/// Exact `samples * sample - sum` for an admitted sample (`samples * |sample| <= i32::MAX`).
const fn centered_value(samples: u32, sample: i32, sum: i32) -> Result<i32, Error> {
    match (samples as i32).wrapping_mul(sample).checked_sub(sum) {
        Some(centered) => Ok(centered),
        None => Err(Error::Overflow),
    }
}

/// Largest sample magnitude whose product with `samples` fits `i32`, or `None` when every `S`
/// word fits. Rechecking against this limit avoids an overflow-checked 32-bit multiply per sample.
const fn recheck_limit<S: PersonalityWord>(samples: NonZeroU32) -> Option<u32> {
    let limit = i32::MAX as u32 / samples.get();
    if limit >= personality_magnitude_32::<S>() {
        None
    } else {
        Some(limit)
    }
}

/// [`centered_value`] for a sample re-read from a window view, guarded by [`recheck_limit`].
const fn rechecked_centered_value(
    samples: u32,
    sample_limit: Option<u32>,
    sample: i32,
    sum: i32,
) -> Result<i32, Error> {
    if let Some(limit) = sample_limit
        && sample.unsigned_abs() > limit
    {
        return Err(Error::Overflow);
    }
    centered_value(samples, sample, sum)
}

c0nst::c0nst! {
    #[inline(always)]
    c0nst fn sample_i32<S: [c0nst] PersonalityWord>(
        samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
        index: usize,
    ) -> Result<i32, Error> {
        let Some(sample) = samples.sample(index) else {
            return Err(Error::ViewContractViolation);
        };
        match sample.to_i32() {
            Some(value) => Ok(value),
            None => Err(Error::CapacityExceeded),
        }
    }

    #[inline(always)]
    c0nst fn admitted_sample<S: [c0nst] PersonalityWord>(
        samples: &(impl [c0nst] crate::view::SampleView<S> + ?Sized),
        index: usize,
        maximum_sample_magnitude: u32,
    ) -> Result<i32, Error> {
        let sample = crate::const_try!(sample_i32(samples, index));
        if sample.unsigned_abs() > maximum_sample_magnitude {
            return Err(Error::CapacityExceeded);
        }
        Ok(sample)
    }

    /// Exact `energy + centered^2`: native `i32` multiply when `2 * BITS <= 32` (requires
    /// `count <= i32::MAX` for the `add_word_proven` fast path), else two limbs.
    #[inline(always)]
    c0nst fn limb_add_square<S: [c0nst] PersonalityWord>(
        energy: DoubleWord32,
        centered: S::Operand,
    ) -> Result<DoubleWord32, Error> {
        let centered = S::operand_to_i32(centered);
        if 2 * S::BITS <= i32::BITS {
            // `count <= i32::MAX` and `centered^2 <= 2^30`, so total energy `< 2^61`.
            Ok(energy.add_word_proven(centered.wrapping_mul(centered).unsigned_abs()))
        } else {
            let magnitude = centered.unsigned_abs();
            energy.checked_add(LimbExact32::multiply_u32(magnitude, magnitude))
        }
    }

    /// Exact `sum + left * right`: native `i32` multiply when `2 * BITS <= 32`, else two limbs.
    #[inline(always)]
    c0nst fn limb_add_product<S: [c0nst] PersonalityWord>(
        sum: SignedDoubleWord32,
        left: S::Operand,
        right: S::Operand,
    ) -> Result<SignedDoubleWord32, Error> {
        let left = S::operand_to_i32(left);
        let right = S::operand_to_i32(right);
        if 2 * S::BITS <= i32::BITS {
            sum.checked_add_i32(left.wrapping_mul(right))
        } else {
            // `|left| * |right| <= 2^62 < 2^63`, so the product fits `SignedDoubleWord32`.
            let magnitude = LimbExact32::multiply_u32(left.unsigned_abs(), right.unsigned_abs());
            sum.checked_add(SignedDoubleWord32::from_proven_magnitude(
                (left < 0) != (right < 0),
                magnitude,
            ))
        }
    }
}

const fn cube_u32(value: NonZeroU32) -> Result<NonZeroU32, Error> {
    // `floor(cuberoot(u32::MAX))` proves `value^3` fits `u32`.
    let count = value.get();
    if count > 1_625 {
        return Err(Error::Overflow);
    }
    Ok(NonZeroU32::MIN.saturating_add(count * count * count - 1))
}

const fn ratio_to_q30_i32(numerator: i32, denominator: u32) -> Result<i32, Error> {
    let magnitude = numerator.unsigned_abs();
    if denominator == 0 || magnitude > denominator {
        return Err(Error::InvalidConfiguration);
    }
    if magnitude == denominator {
        return Ok(if numerator < 0 {
            -(1_i32 << 30)
        } else {
            1_i32 << 30
        });
    }
    let mut remainder = magnitude;
    let mut fraction = 0_u32;
    let mut bit = 0_u32;
    while bit < 30 {
        fraction <<= 1;
        let complement = denominator - remainder;
        if remainder >= complement {
            remainder -= complement;
            fraction |= 1;
        } else {
            // `remainder < denominator - remainder`, so `2 * remainder < denominator <= u32::MAX`.
            remainder <<= 1;
        }
        bit += 1;
    }
    let positive = fraction as i32;
    Ok(if numerator < 0 { -positive } else { positive })
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;
    use core::mem::size_of;
    use core::num::NonZeroU32;

    use super::*;
    use crate::view::{FunctionView, SampleView};

    const STABLE_PLAN: Result<BlockScalePlan<12>, Error> = BlockScalePlan::new(32_768, 64);

    #[cfg(feature = "nightly")]
    const ONE: BitIndex<i32> = match BitIndex::<i32>::new(1) {
        Some(shift) => shift,
        None => panic!("1 is a bit index of i32"),
    };
    #[cfg(feature = "nightly")]
    const NIGHTLY_ROUND: RoundedI32 = NearestTiesAway::round_shift(-7, ONE);
    #[cfg(feature = "nightly")]
    const NIGHTLY_BOUNDED_VARIANCE: Result<BoundedVariance64, Error> =
        BoundedExact64::<8>::variance(&[-4_i16, 0, 4, 8], 8);
    #[cfg(feature = "nightly")]
    const NIGHTLY_LIMB_VARIANCE: Result<LimbVariance32, Error> =
        LimbExact32::variance(&[-4_i16, 0, 4, 8], 8);
    #[cfg(feature = "nightly")]
    const NIGHTLY_BLOCK_VARIANCE: Result<BlockVariance32, Error> =
        BlockScaled32::<12, NearestTiesAway>::variance(&[-4_i16, 0, 4, 8], 8);
    #[cfg(feature = "nightly")]
    const NIGHTLY_MOMENTS: BlockMomentsSnapshot32<u8> = {
        let mut left = match BlockScaled32::<12, NearestTiesAway>::moments::<u8, i16>(100, 4) {
            Ok(value) => value,
            Err(_) => panic!("valid"),
        };
        let mut right = left;
        let _ = left.update(-10);
        let _ = right.update(30);
        let _ = left.merge(&right);
        match left.snapshot() {
            Some(snapshot) => snapshot,
            None => panic!("non-empty"),
        }
    };
    #[cfg(feature = "nightly")]
    const NIGHTLY_LIMB_SUMS: (DoubleWord32, SignedDoubleWord32) = {
        let mut unsigned = LimbExact32::product_accumulator(2_u8);
        let _ = unsigned.try_add_product(7, 9);
        let mut signed = SignedLimbProductAccumulator32::<u8, i16>::new(2);
        let _ = signed.try_add_product(-5, 6);
        (unsigned.sum(), signed.sum())
    };
    #[cfg(feature = "nightly")]
    const NIGHTLY_CORRELATIONS: (Option<i32>, Option<i32>, Option<i32>) = {
        let samples = [-4_i16, 0, 4, 8];
        let lag = NonZeroU32::MIN;
        let b_win = match BoundedExact64::<8>::centered_window(&samples, 8) {
            Ok(value) => value,
            Err(_) => panic!("valid"),
        };
        let b = match b_win.correlation(lag) {
            Ok(value) => value.correlation_q30,
            Err(_) => panic!("valid"),
        };
        let l_win = match LimbExact32::centered_window(&samples, 8) {
            Ok(value) => value,
            Err(_) => panic!("valid"),
        };
        let l = match l_win.correlation(lag) {
            Ok(value) => value.correlation_q30,
            Err(_) => panic!("valid"),
        };
        let s_win = match BlockScaled32::<12, NearestTiesAway>::centered_window(&samples, 8) {
            Ok(value) => value,
            Err(_) => panic!("valid"),
        };
        let s = match s_win.correlation(lag) {
            Ok(value) => value.correlation_q30,
            Err(_) => panic!("valid"),
        };
        (b, l, s)
    };

    fn cloned<T: Clone>(value: &T) -> T {
        value.clone()
    }

    fn positive_lag(lag: usize) -> NonZeroU32 {
        NonZeroU32::new(u32::try_from(lag).unwrap()).unwrap()
    }

    fn limbs_u64(value: DoubleWord32) -> u64 {
        u64::from(value.low) | (u64::from(value.high) << 32)
    }

    fn signed_limbs_i64(value: SignedDoubleWord32) -> i64 {
        (i64::from(value.high) << 32) | i64::from(value.low)
    }

    fn assert_bound_contains(error: u128, bound: BinaryErrorBound32) {
        if bound.binary_exponent >= 0 {
            assert!(error <= u128::from(bound.numerator) << bound.binary_exponent as u32);
        } else {
            assert!(
                error << bound.binary_exponent.unsigned_abs() <= u128::from(bound.numerator),
                "error={error}, bound={bound:?}"
            );
        }
    }

    fn exact_centered<S: SampleWord>(samples: &[S]) -> (i128, std::vec::Vec<i128>, i128, u64) {
        let count = samples.len() as i128;
        let values: std::vec::Vec<i128> = samples.iter().map(|x| i128::from(x.to_i64())).collect();
        let sum: i128 = values.iter().sum();
        let centered: std::vec::Vec<i128> = values.iter().map(|x| count * x - sum).collect();
        let energy = centered.iter().map(|c| c * c).sum();
        let magnitude = values
            .iter()
            .map(|x| x.unsigned_abs() as u64)
            .max()
            .unwrap_or(0);
        (sum, centered, energy, magnitude)
    }

    fn lag_product(centered: &[i128], lag: usize) -> i128 {
        centered[..centered.len() - lag]
            .iter()
            .zip(&centered[lag..])
            .map(|(left, right)| left * right)
            .sum()
    }

    struct PassMutatingView<'a, S> {
        first: &'a [S],
        second: &'a [S],
        reads: Cell<usize>,
    }

    impl<S: Copy> SampleView<S> for PassMutatingView<'_, S> {
        fn len(&self) -> usize {
            self.first.len()
        }

        fn sample(&self, index: usize) -> Option<S> {
            let count = self.reads.get();
            self.reads.set(count + 1);
            let slice = if count < self.first.len() {
                self.first
            } else {
                self.second
            };
            slice.get(index).copied()
        }
    }

    struct ThreePassView<'a, S> {
        first: &'a [S],
        second: &'a [S],
        third: &'a [S],
        reads: Cell<usize>,
    }

    impl<S: Copy> SampleView<S> for ThreePassView<'_, S> {
        fn len(&self) -> usize {
            self.first.len()
        }

        fn sample(&self, index: usize) -> Option<S> {
            let count = self.reads.get();
            self.reads.set(count + 1);
            let len = self.first.len();
            let slice = if count < len {
                self.first
            } else if count < 2 * len {
                self.second
            } else {
                self.third
            };
            slice.get(index).copied()
        }
    }

    struct BrokenView<'a, S> {
        samples: &'a [S],
        fail_on_call: usize,
        calls: Cell<usize>,
    }

    impl<S: Copy> SampleView<S> for BrokenView<'_, S> {
        fn len(&self) -> usize {
            self.samples.len()
        }

        fn sample(&self, index: usize) -> Option<S> {
            let call = self.calls.get();
            self.calls.set(call + 1);
            if call == self.fail_on_call {
                None
            } else {
                self.samples.get(index).copied()
            }
        }
    }

    struct CountingConstantView<S> {
        len: usize,
        value: S,
        reads: Cell<usize>,
    }

    impl<S: Copy> CountingConstantView<S> {
        fn new(len: usize, value: S) -> Self {
            Self {
                len,
                value,
                reads: Cell::new(0),
            }
        }
    }

    impl<S: Copy> SampleView<S> for CountingConstantView<S> {
        fn len(&self) -> usize {
            self.len
        }

        fn sample(&self, index: usize) -> Option<S> {
            self.reads.set(self.reads.get() + 1);
            (index < self.len).then_some(self.value)
        }
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_apis_evaluate_at_compile_time_on_nightly() {
        assert_eq!(
            NIGHTLY_ROUND,
            RoundedI32 {
                value: -4,
                inexact: true,
            }
        );
        assert_eq!(NIGHTLY_BOUNDED_VARIANCE.unwrap().centered_energy, 1_280);
        assert_eq!(
            limbs_u64(NIGHTLY_LIMB_VARIANCE.unwrap().centered_energy),
            1_280
        );
        assert_eq!(
            NIGHTLY_BLOCK_VARIANCE.unwrap().centered_energy.significand,
            1_280
        );
        assert_eq!(NIGHTLY_MOMENTS.samples.get(), 2);
        assert_eq!(NIGHTLY_MOMENTS.sum, 20);
        assert_eq!(limbs_u64(NIGHTLY_LIMB_SUMS.0), 63);
        assert_eq!(signed_limbs_i64(NIGHTLY_LIMB_SUMS.1), -30);
        assert_eq!(NIGHTLY_CORRELATIONS.0, NIGHTLY_CORRELATIONS.1);
        assert_eq!(NIGHTLY_CORRELATIONS.0, NIGHTLY_CORRELATIONS.2);
    }

    #[test]
    fn correlations_recheck_samples_only_when_a_word_can_overflow() {
        let nz = |n: u32| NonZeroU32::new(n).unwrap();
        // `65_535 * 32_768 <= i32::MAX`, so no `i16` sample needs a check.
        assert_eq!(recheck_limit::<i16>(nz(65_535)), None);
        assert_eq!(recheck_limit::<i16>(nz(65_536)), Some(32_767));
        assert_eq!(recheck_limit::<i8>(nz(16_777_215)), None);
        assert_eq!(recheck_limit::<i32>(nz(2)), Some(i32::MAX as u32 / 2));
        assert_eq!(
            rechecked_centered_value(2, Some(4), 5, 0),
            Err(Error::Overflow)
        );
        assert_eq!(rechecked_centered_value(2, Some(4), -4, 1), Ok(-9));
        assert_eq!(rechecked_centered_value(2, None, 5, 0), Ok(10));

        // Direct limb carry/borrow checks across `0`, `±2^32`, and `i32::MIN`.
        let mut acc = SignedDoubleWord32::ZERO;
        acc = acc.add_i32_proven(i32::MAX);
        acc = acc.add_i32_proven(i32::MAX);
        acc = acc.add_i32_proven(2);
        assert_eq!(signed_limbs_i64(acc), 1_i64 << 32);
        acc = acc.add_i32_proven(i32::MIN);
        acc = acc.add_i32_proven(i32::MIN);
        assert_eq!(signed_limbs_i64(acc), 0);
        acc = acc.add_i32_proven(-1);
        assert_eq!(signed_limbs_i64(acc), -1);
        acc = acc.add_i32_proven(1);
        assert_eq!(signed_limbs_i64(acc), 0);

        // Exercise narrow single-accumulator correlation crossing `±2^32`.
        let samples: [i16; 12] = [
            2_000, 2_000, 2_000, 2_000, 2_000, 2_000, -2_000, -2_000, -2_000, -2_000, -2_000,
            -2_000,
        ];
        let window = LimbExact32::centered_window(&samples, 2_000).unwrap();
        let corr = window.correlation(NonZeroU32::new(1).unwrap()).unwrap();
        assert_eq!(signed_limbs_i64(corr.centered_product), 5_184_000_000);
    }

    #[test]
    fn limb_product_matches_wide_oracle() {
        let edges = [0_u32, 1, 0xffff, 0x1_0000, 0x7fff_ffff, u32::MAX];
        for left in edges {
            for right in edges {
                let got = WideningMul::widening_mul(Limb32(left), Limb32(right));
                assert_eq!(got, LimbExact32::multiply_u32(left, right));
                assert_eq!(limbs_u64(got), u64::from(left) * u64::from(right));
            }
        }
    }

    #[test]
    fn double_word_operations_match_u64_and_i64_oracles() {
        let unsigned_edges = [
            0_u64,
            1,
            u64::from(u32::MAX),
            1_u64 << 32,
            (1_u64 << 63) - 1,
            1_u64 << 63,
            u64::MAX - 1,
            u64::MAX,
        ];
        let to_dw = |v: u64| DoubleWord32 {
            low: v as u32,
            high: (v >> 32) as u32,
        };
        for a in unsigned_edges {
            let da = to_dw(a);
            assert_eq!(da.leading_zeros(), a.leading_zeros());
            assert_eq!(da.is_zero(), a == 0);
            assert_eq!(
                da.checked_double().map(limbs_u64),
                a.checked_mul(2).ok_or(Error::Overflow)
            );
            for w in [0_u32, 1, u32::MAX] {
                assert_eq!(
                    da.checked_add_word(w).map(limbs_u64),
                    a.checked_add(u64::from(w)).ok_or(Error::Overflow)
                );
            }
            for b in unsigned_edges {
                let db = to_dw(b);
                assert_eq!(da.is_less_than(db), a < b);
                assert_eq!(
                    da.checked_add(db).map(limbs_u64),
                    a.checked_add(b).ok_or(Error::Overflow)
                );
                assert_eq!(
                    da.checked_sub(db).map(limbs_u64),
                    a.checked_sub(b).ok_or(Error::Overflow)
                );
            }
        }

        let signed_edges = [
            i64::MIN,
            i64::MIN + 1,
            i64::MIN + (1_i64 << 31),
            -(1_i64 << 32),
            -(1_i64 << 31),
            -1,
            0,
            1,
            1_i64 << 31,
            1_i64 << 32,
            i64::MAX - 1,
            i64::MAX,
        ];
        let to_sdw = |v: i64| SignedDoubleWord32 {
            low: v as u32,
            high: (v >> 32) as i32,
        };
        for a in signed_edges {
            let sa = to_sdw(a);
            assert_eq!(sa.is_negative(), a < 0);
            assert_eq!(limbs_u64(sa.unsigned_abs()), a.unsigned_abs());
            for b in signed_edges {
                let sb = to_sdw(b);
                assert_eq!(
                    sa.checked_add(sb).map(signed_limbs_i64),
                    a.checked_add(b).ok_or(Error::Overflow),
                    "{a} + {b}"
                );
            }
            for w in [i32::MIN, -1, 0, 1, i32::MAX] {
                assert_eq!(
                    sa.checked_add_i32(w).map(signed_limbs_i64),
                    a.checked_add(i64::from(w)).ok_or(Error::Overflow),
                    "{a} + {w}"
                );
            }
        }

        // `from_magnitude` exact boundaries around `i64::MIN` and `i64::MAX`.
        assert_eq!(
            SignedDoubleWord32::from_magnitude(true, to_dw(1_u64 << 63)).map(signed_limbs_i64),
            Ok(i64::MIN)
        );
        assert_eq!(
            SignedDoubleWord32::from_magnitude(true, to_dw((1_u64 << 63) + 1)),
            Err(Error::Overflow)
        );
        assert_eq!(
            SignedDoubleWord32::from_magnitude(true, to_dw(u64::MAX)),
            Err(Error::Overflow)
        );
        assert_eq!(
            SignedDoubleWord32::from_magnitude(false, to_dw(1_u64 << 63)),
            Err(Error::Overflow)
        );
        assert_eq!(
            SignedDoubleWord32::from_magnitude(false, to_dw(i64::MAX as u64)).map(signed_limbs_i64),
            Ok(i64::MAX)
        );
        assert_eq!(
            SignedDoubleWord32::from_magnitude(true, DoubleWord32::ZERO),
            Ok(SignedDoubleWord32::ZERO)
        );
    }

    #[test]
    fn personality_descriptors_and_metadata_match() {
        assert_eq!(
            WideExact::descriptor(),
            personality_descriptor::<WideExact>()
        );
        assert_eq!(
            BoundedExact64::<256>::descriptor(),
            personality_descriptor::<BoundedExact64<256>>()
        );
        assert_eq!(BoundedExact64::<256>::maximum_samples(), 256);
        assert_eq!(
            LimbExact32::descriptor(),
            personality_descriptor::<LimbExact32>()
        );
        assert_eq!(
            BlockScaled32::<11, NearestTiesAway>::descriptor(),
            personality_descriptor::<BlockScaled32<11, NearestTiesAway>>()
        );
        assert_eq!(
            BlockScaled32::<11, TowardZero>::descriptor(),
            personality_descriptor::<BlockScaled32<11, TowardZero>>()
        );
        assert_eq!(
            BlockScaled32::<11, NearestTiesAway>::descriptor().rounding,
            Some(NearestTiesAway::ID)
        );
        assert_eq!(
            BlockScaled32::<11, TowardZero>::descriptor().rounding,
            Some(TowardZero::ID)
        );

        let plan = BlockScalePlan::<12>::new(1_000, 16).unwrap();
        let desc = plan.descriptor::<NearestTiesAway>();
        assert_eq!(
            desc.personality,
            BlockScaled32::<12, NearestTiesAway>::descriptor()
        );
        assert_eq!(desc.maximum_magnitude, 1_000);
        assert_eq!(desc.maximum_terms, 16);
        assert_eq!(desc.binary_shift, plan.binary_shift().get());
        assert_eq!(
            desc.maximum_rounded_magnitude,
            plan.maximum_rounded_magnitude()
        );
        assert_eq!(
            desc.maximum_rounding_error_numerator,
            NearestTiesAway::MAX_ERROR_NUMERATOR
        );
        assert_eq!(
            desc.rounding_error_fraction_bits,
            NearestTiesAway::ERROR_FRACTION_BITS
        );
        assert_eq!(plan.maximum_magnitude(), 1_000);
        assert_eq!(plan.maximum_terms(), 16);
        assert!(BoundedExact64::<65_535>::validate_sum_envelope::<i16>().is_ok());
        assert_eq!(
            BoundedExact64::<65_536>::validate_sum_envelope::<i16>(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BoundedExact64::<0>::validate_sum_envelope::<i16>(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            WideExact::multiply_u32(u32::MAX, u32::MAX),
            u64::from(u32::MAX) * u64::from(u32::MAX)
        );
    }

    #[test]
    fn planner_proves_product_and_error_headroom() {
        assert!(STABLE_PLAN.is_ok());
        let plan = BlockScalePlan::<16>::new(i32::MAX as u32, 256).unwrap();
        let q = plan.maximum_rounded_magnitude();
        assert!(q <= i16::MAX as u32);
        assert!(q * q <= i32::MAX as u32 / 256);

        assert_eq!(
            BlockScalePlan::<1>::new(10, 1),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BlockScalePlan::<17>::new(10, 1),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BlockScalePlan::<12>::new(10, 0),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BlockScalePlan::<12>::new(0, 8)
                .unwrap()
                .binary_shift()
                .get(),
            0
        );
        // Exact error-headroom boundary for `rounded = 1` (`4 * 1 + 1 = 5 <= u32::MAX / N`).
        assert!(BlockScalePlan::<2>::new(2, 858_993_459).is_ok());
        assert_eq!(
            BlockScalePlan::<2>::new(2, 858_993_460),
            Err(Error::Overflow)
        );
        assert_eq!(
            BlockScalePlan::<1>::new_with_precision(10, 1, BlockPrecisionPolicy::unrestricted()),
            Err(Error::InvalidConfiguration)
        );
    }

    fn rounded_oracle(value: i32, shift: u32) -> (i64, i64, bool) {
        let value = i64::from(value);
        let divisor = 1_i64 << shift;
        let toward_zero = value / divisor;
        let remainder = value % divisor;
        let nearest = if 2 * remainder.abs() >= divisor {
            toward_zero + remainder.signum()
        } else {
            toward_zero
        };
        (toward_zero, nearest, remainder != 0)
    }

    #[test]
    fn round_shift_matches_wide_oracle_at_every_shift() {
        let edges = [
            i32::MIN,
            i32::MIN + 1,
            -(1 << 30) - 1,
            -3,
            -2,
            -1,
            0,
            1,
            2,
            3,
            (1 << 30) + 1,
            i32::MAX - 1,
            i32::MAX,
        ];
        for shift in 0..i32::BITS {
            let index = BitIndex::<i32>::new(shift).unwrap();
            let half = if shift == 0 { 0 } else { 1_i64 << (shift - 1) };
            let ties = [half, -half, 3 * half, -3 * half]
                .into_iter()
                .filter_map(|value| i32::try_from(value).ok());
            for value in edges.into_iter().chain(ties) {
                let (toward_zero, nearest, inexact) = rounded_oracle(value, shift);
                assert_eq!(
                    TowardZero::round_shift(value, index),
                    RoundedI32 {
                        value: i32::try_from(toward_zero).unwrap(),
                        inexact,
                    }
                );
                assert_eq!(
                    NearestTiesAway::round_shift(value, index),
                    RoundedI32 {
                        value: i32::try_from(nearest).unwrap(),
                        inexact,
                    }
                );
            }
        }
        assert!(BitIndex::<i32>::new(i32::BITS).is_none());
    }

    #[test]
    fn precision_policy_and_widest_shift_behavior() {
        let plan = BlockScalePlan::<8>::new(1 << 20, 4).unwrap();
        let shift = plan.binary_shift().get();
        let below = BitIndex::<i32>::new(shift - 1).unwrap();
        assert!(BlockPrecisionPolicy::at_most_shift(plan.binary_shift()).admits(plan));
        assert!(!BlockPrecisionPolicy::at_most_shift(below).admits(plan));
        assert!(!BlockPrecisionPolicy::lossless().admits(plan));
        assert!(BlockPrecisionPolicy::unrestricted().admits(plan));
        assert_eq!(
            BlockPrecisionPolicy::lossless()
                .maximum_binary_shift()
                .get(),
            0
        );
        assert_eq!(
            BlockPrecisionPolicy::unrestricted()
                .maximum_binary_shift()
                .get(),
            i32::BITS - 1
        );
        assert_eq!(
            BlockScalePlan::<8>::new_with_precision(1 << 20, 4, BlockPrecisionPolicy::lossless()),
            Err(Error::PrecisionBudgetExceeded)
        );
        let lossless =
            BlockScalePlan::<16>::new_with_precision(1_000, 64, BlockPrecisionPolicy::lossless())
                .unwrap();
        assert!(lossless.is_lossless());

        let widest = BlockScalePlan::<2>::new(1 << 31, 1).unwrap();
        assert_eq!(widest.binary_shift().get(), i32::BITS - 1);
        assert_eq!(widest.maximum_rounded_magnitude(), 1);
        let mut acc = ProductAccumulator32::<2, NearestTiesAway, u32>::new(widest).unwrap();
        assert_eq!(acc.plan(), widest);
        assert_eq!(cloned(&acc), acc);
        acc.try_add_product(i32::MIN, i32::MIN).unwrap();
        let result = acc.result();
        assert_eq!(result.significand, 1);
        assert_eq!(result.binary_exponent, 62);
        assert_eq!(result.absolute_error.binary_exponent, 60);
        assert_eq!(result.quality, Quality::Complete);
        assert_eq!(BlockScalePlan::<2>::new(u32::MAX, 1), Err(Error::Overflow));
    }

    #[test]
    fn product_accumulator_transactional_and_error_bounds() {
        let plan = BlockScalePlan::<12>::new(100, 1).unwrap();
        let mut acc = ProductAccumulator32::<12, NearestTiesAway, u32>::new(plan).unwrap();
        assert_eq!(acc.try_add_product(101, 0), Err(Error::CapacityExceeded));
        assert_eq!(acc.try_add_product(0, -101), Err(Error::CapacityExceeded));
        acc.try_add_product(50, 50).unwrap();
        let before = acc;
        assert_eq!(acc.try_add_product(50, 50), Err(Error::CapacityExceeded));
        assert_eq!(acc, before);

        let plan = BlockScalePlan::<10>::new(32_767, 64).unwrap();
        let mut acc = ProductAccumulator32::<10, NearestTiesAway, u32>::new(plan).unwrap();
        let mut exact = 0_i128;
        for index in -32_i32..32 {
            let left = index * 997;
            let right = (31 - index) * 509;
            acc.try_add_product(left, right).unwrap();
            exact += i128::from(left) * i128::from(right);
        }
        let result = acc.result();
        let represented = i128::from(result.significand) << result.binary_exponent;
        assert_bound_contains((exact - represented).unsigned_abs(), result.absolute_error);

        // Largest possible per-term error numerator fits `u32` without overflow.
        fn check_err<R: BinaryShiftRounding>() {
            let unit = 1_u32 << R::ERROR_FRACTION_BITS;
            let expected = 65_536 * unit * R::MAX_ERROR_NUMERATOR
                + R::MAX_ERROR_NUMERATOR * R::MAX_ERROR_NUMERATOR;
            assert_eq!(
                product_error_numerator::<R>(i16::MIN, i16::MIN, 1),
                expected
            );
            assert_eq!(product_error_numerator::<R>(i16::MIN, i16::MIN, 0), 0);
        }
        check_err::<TowardZero>();
        check_err::<NearestTiesAway>();
    }

    #[test]
    fn online_moments_merge_reset_and_error_paths() {
        let values = [i16::MIN, -17, 0, 9, 1_024, i16::MAX];
        let mut whole =
            BlockScaled32::<12>::moments::<u32, i16>(32_768, values.len() as u32).unwrap();
        let mut left = cloned(&whole);
        let mut right = whole;
        assert_eq!(whole.snapshot(), None);
        for sample in values {
            whole.update(sample).unwrap();
        }
        for &sample in &values[..3] {
            left.update(sample).unwrap();
        }
        for &sample in &values[3..] {
            right.update(sample).unwrap();
        }
        left.merge(&right).unwrap();
        assert_eq!(left.snapshot(), whole.snapshot());

        // Incompatible envelopes fail without mutating state.
        let before = left;
        let other_mag = BlockScaled32::<12>::moments::<u32, i16>(100, 6).unwrap();
        let other_len = BlockScaled32::<12>::moments::<u32, i16>(32_768, 5).unwrap();
        assert_eq!(left.merge(&other_mag), Err(Error::InvalidConfiguration));
        assert_eq!(left, before);
        assert_eq!(left.merge(&other_len), Err(Error::InvalidConfiguration));
        assert_eq!(left, before);

        // Merging exact and inexact halves propagates inexact quality.
        let mut exact_half = BlockScaled32::<8>::moments::<u32, i16>(32_768, 4).unwrap();
        let mut inexact_half = exact_half;
        exact_half.update(0).unwrap();
        inexact_half.update(3).unwrap();
        assert_eq!(exact_half.snapshot().unwrap().quality, Quality::Complete);
        assert_eq!(
            inexact_half.snapshot().unwrap().quality,
            Quality::Approximate
        );
        exact_half.merge(&inexact_half).unwrap();
        assert_eq!(exact_half.snapshot().unwrap().quality, Quality::Approximate);

        // Zero-magnitude envelope and `i32::MIN` rejection.
        let mut zero_mom = BlockScaled32::<12>::moments::<u16, i16>(0, 4).unwrap();
        zero_mom.update(0).unwrap();
        assert_eq!(zero_mom.update(1), Err(Error::CapacityExceeded));
        let zero_snap = zero_mom.snapshot().unwrap();
        assert_eq!(zero_snap.samples.get(), 1);
        assert_eq!(zero_snap.mean.numerator, 0);
        assert_eq!(zero_snap.mean.denominator.get(), 1);

        let mut i32_mom = BlockScaled32::<12>::moments::<u32, i32>(i32::MAX as u32, 1).unwrap();
        assert_eq!(i32_mom.update(i32::MIN), Err(Error::CapacityExceeded));

        assert_eq!(
            BlockScaled32::<12>::moments::<u32, i16>(100, 0),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BlockScaled32::<1>::moments::<u32, i16>(100, 4),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BlockScaled32::<2>::moments::<u32, i32>(2, i32::MAX as u32 / 2),
            Err(Error::Overflow)
        );

        let mut bounded = BlockScaled32::<12>::moments::<u32, i16>(100, 4).unwrap();
        bounded.update(50).unwrap();
        let before = bounded;
        assert_eq!(bounded.update(101), Err(Error::CapacityExceeded));
        assert_eq!(bounded, before);
        bounded.reset();
        assert_eq!(bounded.snapshot(), None);
    }

    #[test]
    fn counter_words_and_limb_accumulators() {
        assert!(personality_counter_holds(8, 255));
        assert!(!personality_counter_holds(8, 256));
        assert!(personality_counter_holds(16, 65_535));
        assert!(!personality_counter_holds(16, 65_536));
        assert!(personality_counter_holds(32, u32::MAX));
        assert!(!personality_counter_holds(64, 1));
        assert!(!personality_counter_holds(0, 0));

        assert_eq!(
            BlockScaled32::<12, NearestTiesAway>::moments::<u8, i16>(1_000, 256),
            Err(Error::InvalidConfiguration)
        );
        let plan = BlockScalePlan::<12>::new(1_000, 256).unwrap();
        assert_eq!(
            ProductAccumulator32::<12, NearestTiesAway, u8>::new(plan),
            Err(Error::InvalidConfiguration)
        );
        assert!(ProductAccumulator32::<12, NearestTiesAway, u16>::new(plan).is_ok());

        fn signal(step: u32) -> i16 {
            ((step.wrapping_mul(7919) % 2001) as i16) - 1000
        }
        fn fill<C: CounterWord>() -> BlockMoments32<12, NearestTiesAway, C, i16> {
            let mut moments =
                BlockScaled32::<12, NearestTiesAway>::moments::<C, i16>(1_000, 255).unwrap();
            for step in 0..255 {
                moments.update(signal(step)).unwrap();
            }
            moments
        }
        let mut narrow = fill::<u8>();
        let medium = fill::<u16>();
        let wide = fill::<u32>();
        let (a, m, b) = (
            narrow.snapshot().unwrap(),
            medium.snapshot().unwrap(),
            wide.snapshot().unwrap(),
        );
        assert_eq!(u32::from(a.samples.get()), b.samples.get());
        assert_eq!(u32::from(m.samples.get()), b.samples.get());
        assert_eq!((a.sum, a.mean, a.quality), (b.sum, b.mean, b.quality));
        assert_eq!((m.sum, m.mean, m.quality), (b.sum, b.mean, b.quality));
        assert_eq!(
            (
                a.sum_of_squares.significand,
                a.sum_of_squares.absolute_error
            ),
            (
                b.sum_of_squares.significand,
                b.sum_of_squares.absolute_error
            )
        );
        assert_eq!(u32::from(a.sum_of_squares.terms), b.sum_of_squares.terms);

        let before = narrow;
        assert_eq!(narrow.update(7), Err(Error::CapacityExceeded));
        assert_eq!(narrow, before);
        // Hits `checked_add == None` (`255 + 255` overflows `u8`).
        let half = fill::<u8>();
        assert_eq!(narrow.merge(&half), Err(Error::CapacityExceeded));
        assert_eq!(narrow, before);
        // Hits `samples <= u8::MAX` but `samples > maximum_terms` (`150 + 100 > 200`).
        let mut cap_a = BlockScaled32::<12, NearestTiesAway>::moments::<u8, i16>(10, 200).unwrap();
        let mut cap_b = cap_a;
        for _ in 0..150 {
            cap_a.update(1).unwrap();
        }
        for _ in 0..100 {
            cap_b.update(1).unwrap();
        }
        let cap_before = cap_a;
        assert_eq!(cap_a.merge(&cap_b), Err(Error::CapacityExceeded));
        assert_eq!(cap_a, cap_before);
        narrow.reset();
        assert_eq!(narrow.snapshot(), None);

        let mut unsigned = LimbExact32::product_accumulator(u8::MAX);
        let mut signed = SignedLimbProductAccumulator32::<u8, i16>::new(u8::MAX);
        assert_eq!(cloned(&signed), signed);
        for step in 0..255_u32 {
            unsigned.try_add_product(step, 3).unwrap();
            signed.try_add_product(signal(step), -2).unwrap();
        }
        assert_eq!((unsigned.terms(), signed.terms()), (u8::MAX, u8::MAX));
        assert_eq!(
            limbs_u64(unsigned.sum()),
            (0..255_u64).map(|step| step * 3).sum::<u64>()
        );
        let (u_before, s_before) = (unsigned, signed);
        assert_eq!(unsigned.try_add_product(1, 1), Err(Error::CapacityExceeded));
        assert_eq!(signed.try_add_product(1, 1), Err(Error::CapacityExceeded));
        assert_eq!((unsigned, signed), (u_before, s_before));

        // Overflow inside limb accumulators leaves state unchanged.
        let mut overflow_u = LimbExact32::product_accumulator(2_u8);
        overflow_u.try_add_product(u32::MAX, u32::MAX).unwrap();
        let before_u = overflow_u;
        assert_eq!(
            overflow_u.try_add_product(u32::MAX, u32::MAX),
            Err(Error::Overflow)
        );
        assert_eq!(overflow_u, before_u);

        let mut overflow_s = SignedLimbProductAccumulator32::<u8, i32>::new(4);
        overflow_s.try_add_product(i32::MIN, i32::MIN).unwrap();
        assert_eq!(signed_limbs_i64(overflow_s.sum()), 1_i64 << 62);
        let before_s = overflow_s;
        assert_eq!(
            overflow_s.try_add_product(i32::MIN, i32::MIN),
            Err(Error::Overflow)
        );
        assert_eq!(overflow_s, before_s);
        overflow_s.try_add_product(-1_i32, 100_i32).unwrap();
        assert_eq!(signed_limbs_i64(overflow_s.sum()), (1_i64 << 62) - 100);

        let mut min16_s = SignedLimbProductAccumulator32::<u8, i16>::new(2);
        min16_s.try_add_product(i16::MIN, i16::MIN).unwrap();
        assert_eq!(signed_limbs_i64(min16_s.sum()), 1_i64 << 30);

        let sizes = [
            size_of::<BlockMoments32<12, NearestTiesAway, u8, i16>>(),
            size_of::<BlockMoments32<12, NearestTiesAway, u16, i16>>(),
            size_of::<BlockMoments32<12, NearestTiesAway, u32, i16>>(),
        ];
        assert!(sizes[0] <= sizes[1] && sizes[1] <= sizes[2] && sizes[0] < sizes[2]);
    }

    #[test]
    fn personality_words_limits_distances_and_rejections() {
        assert_eq!(
            (
                i8::MAGNITUDE,
                personality_magnitude_32::<i8>(),
                limb_operand_magnitude::<i8>(),
                word_span::<i8>(),
                (-10_i8).distance(7_i8),
            ),
            (128, 128, 127, 255, 17_u8)
        );
        assert_eq!(
            (
                i16::MAGNITUDE,
                personality_magnitude_32::<i16>(),
                limb_operand_magnitude::<i16>(),
                word_span::<i16>(),
                (-10_i16).distance(7_i16),
            ),
            (32_768, 32_768, 32_767, 65_535, 17_u16)
        );
        assert_eq!(
            (
                i32::MAGNITUDE,
                personality_magnitude_32::<i32>(),
                limb_operand_magnitude::<i32>(),
                word_span::<i32>(),
                (-10_i32).distance(7_i32),
            ),
            (1 << 31, i32::MAX as u32, i32::MAX as u32, u32::MAX, 17_u32)
        );
        assert_eq!(
            (
                u8::MAGNITUDE,
                personality_magnitude_32::<u8>(),
                limb_operand_magnitude::<u8>(),
                20_u8.distance(3_u8),
            ),
            (255, 255, 127, 17_u8)
        );
        assert_eq!(
            (
                u16::MAGNITUDE,
                personality_magnitude_32::<u16>(),
                limb_operand_magnitude::<u16>(),
                20_u16.distance(3_u16),
            ),
            (65_535, 65_535, 32_767, 17_u16)
        );
        assert_eq!(
            (
                u32::MAGNITUDE,
                personality_magnitude_32::<u32>(),
                word_span::<u32>(),
                20_u32.distance(3_u32),
            ),
            (u32::MAX, i32::MAX as u32, u32::MAX, 17_u32)
        );
        assert_eq!(
            (
                i8::distance_to_u32(17_u8),
                i16::distance_to_u32(17_u16),
                i32::distance_to_u32(17_u32),
                u8::distance_to_u32(17_u8),
                u16::distance_to_u32(17_u16),
                u32::distance_to_u32(17_u32),
            ),
            (17, 17, 17, 17, 17, 17)
        );

        assert_eq!(i8::operand(i32::from(i8::MIN) - 1), None);
        assert_eq!(i8::operand(i32::from(i8::MIN)), Some(i8::MIN));
        assert_eq!(i8::operand(i32::from(i8::MAX)), Some(i8::MAX));
        assert_eq!(i8::operand(i32::from(i8::MAX) + 1), None);
        assert_eq!(u8::operand(i32::from(i8::MIN) - 1), None);
        assert_eq!(u8::operand(i32::from(i8::MIN)), Some(i8::MIN));
        assert_eq!(u8::operand(i32::from(i8::MAX)), Some(i8::MAX));
        assert_eq!(u8::operand(i32::from(i8::MAX) + 1), None);
        assert_eq!(i16::operand(i32::from(i16::MIN) - 1), None);
        assert_eq!(i16::operand(i32::from(i16::MIN)), Some(i16::MIN));
        assert_eq!(i16::operand(i32::from(i16::MAX)), Some(i16::MAX));
        assert_eq!(i16::operand(i32::from(i16::MAX) + 1), None);
        assert_eq!(u16::operand(i32::from(i16::MIN) - 1), None);
        assert_eq!(u16::operand(i32::from(i16::MIN)), Some(i16::MIN));
        assert_eq!(u16::operand(i32::from(i16::MAX)), Some(i16::MAX));
        assert_eq!(u16::operand(i32::from(i16::MAX) + 1), None);
        assert_eq!(i32::operand(i32::MIN), Some(i32::MIN));
        assert_eq!(u32::operand(i32::MAX), Some(i32::MAX));

        assert_eq!(
            LimbExact32::variance(&[i32::MIN][..], 1 << 31),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            LimbExact32::variance(&[3_000_000_000_u32][..], i32::MAX as u32),
            Err(Error::CapacityExceeded)
        );
        let mut moments = BlockScaled32::<12>::moments::<u32, u32>(i32::MAX as u32, 1).unwrap();
        assert_eq!(moments.update(u32::MAX), Err(Error::CapacityExceeded));

        assert_eq!(
            BoundedExact64Plan::new::<i32>(1, 1 << 31),
            Err(Error::PrecisionBudgetExceeded)
        );
        assert_eq!(
            BoundedExact64Plan::new::<u32>(u32::MAX, u32::MAX),
            Err(Error::Overflow)
        );
        assert_eq!(
            BoundedExact64Plan::new::<i8>(0, 10),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BoundedExact64Plan::new::<i8>(1, 129),
            Err(Error::InvalidConfiguration)
        );
        let plan = BoundedExact64Plan::new::<i32>(1, i32::MAX as u32).unwrap();
        let artifact = bounded_centered_artifact_with_plan(&[i32::MIN + 1][..], plan).unwrap();
        assert_eq!(artifact.samples().get(), 1);
        assert_eq!(artifact.sum(), i64::from(i32::MIN + 1));
    }

    fn windows<S: SampleWord>() -> std::vec::Vec<std::vec::Vec<S>> {
        let min = S::MIN.to_i64();
        let max = S::MAX.to_i64();
        let word = |value: i64| S::try_from_i64(value.clamp(min, max)).unwrap();
        let mid = min / 2 + max / 2;
        let mut out = std::vec::Vec::new();
        for len in [1_usize, 2, 3, 7, 31, 64] {
            out.push(std::vec![S::MIN; len]);
            out.push(std::vec![S::MAX; len]);
            out.push(std::vec![word(mid); len]);
            out.push(
                (0..len)
                    .map(|i| if i % 2 == 0 { S::MIN } else { S::MAX })
                    .collect(),
            );
            out.push(
                (0..len)
                    .map(|i| word(if i == len / 2 { mid + 1 } else { mid }))
                    .collect(),
            );
            out.push(
                (0..len)
                    .map(|i| if i == len / 3 { S::MAX } else { word(0) })
                    .collect(),
            );
            let step = (max / 64).max(1);
            out.push((0..len).map(|i| word(min + step * i as i64)).collect());
            let mut state = 0x9e37_79b9_u32 ^ len as u32;
            out.push(
                (0..len)
                    .map(|_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        word(min + (i64::from(state) % (max - min + 1).min(i64::from(u32::MAX))))
                    })
                    .collect(),
            );
            out.push(
                (0..len)
                    .map(|i| word(mid + (i as i64 * 5) % 7 - 3))
                    .collect(),
            );
        }
        out
    }

    fn check_word_suite<S: PersonalityWord>() {
        let mut admitted = [0_usize; 5];
        for samples in windows::<S>() {
            let (sum, centered, energy, mag_u64) = exact_centered(&samples);
            let count = samples.len() as u32;
            let magnitude = u32::try_from(mag_u64).unwrap();

            // BoundedExact64
            let centered_bound = 2 * u128::from(count) * u128::from(magnitude);
            let proof_fits = centered_bound
                .checked_mul(centered_bound)
                .and_then(|sq| sq.checked_mul(u128::from(count)))
                .is_some_and(|e| e <= u128::from(u64::MAX));
            let plan = BoundedExact64Plan::new::<S>(count, magnitude);
            if !proof_fits {
                assert_eq!(plan, Err(Error::PrecisionBudgetExceeded));
            } else {
                let window =
                    bounded_centered_window_with_plan(&samples[..], plan.unwrap()).unwrap();
                let artifact = window.artifact();
                assert_eq!(i128::from(artifact.sum()), sum);
                assert_eq!(i128::from(artifact.energy()), energy);
                let var = window.variance().unwrap();
                assert_eq!(var.samples.get(), count);
                assert_eq!(i128::from(var.mean.numerator), sum);
                assert_eq!(var.mean.denominator.get(), count);
                assert_eq!(i128::from(var.population_variance.numerator), energy);
                assert_eq!(
                    var.population_variance.denominator.get(),
                    u64::from(count).pow(3)
                );
                assert!(energy <= i128::from(i64::MAX));
                for lag in 1..samples.len() {
                    let res = window.correlation(positive_lag(lag)).unwrap();
                    let prod = lag_product(&centered, lag);
                    assert_eq!(i128::from(res.centered_product), prod);
                    let expected_q30 = (energy != 0).then(|| ((prod << 30) / energy) as i32);
                    assert_eq!(res.correlation_q30, expected_q30);
                }
                admitted[0] += 1;
            }

            let ok_32 = mag_u64 <= u64::from(personality_magnitude_32::<S>())
                && (mag_u64 == 0 || samples.len() as u64 <= i32::MAX as u64 / mag_u64);

            // LimbExact32
            let limb = LimbExact32::centered_window(&samples[..], magnitude);
            if !ok_32 {
                assert_eq!(limb, Err(Error::InvalidConfiguration));
            } else {
                let outside_operand = centered
                    .iter()
                    .any(|&c| i32::try_from(c).ok().and_then(S::operand).is_none());
                if outside_operand {
                    assert_eq!(limb, Err(Error::PrecisionBudgetExceeded));
                } else {
                    let window = limb.unwrap();
                    let artifact = window.artifact();
                    assert_eq!(i128::from(artifact.sum()), sum);
                    assert_eq!(u128::from(limbs_u64(artifact.energy())), energy as u128);
                    let var = LimbExact32::variance(&samples[..], magnitude).unwrap();
                    assert_eq!(var, window.variance().unwrap());
                    assert_eq!(var.samples.get(), count);
                    assert_eq!(i128::from(var.mean.numerator), sum);
                    assert_eq!(var.mean.denominator.get(), count);
                    assert_eq!(var.centered_energy, artifact.energy());
                    assert_eq!(var.population_variance_denominator.get(), count.pow(3));
                    for lag in 1..samples.len() {
                        let res = window.correlation(positive_lag(lag)).unwrap();
                        let prod = lag_product(&centered, lag);
                        assert_eq!(i128::from(signed_limbs_i64(res.centered_product)), prod);
                        let expected = (energy != 0).then(|| ((prod << 30) / energy) as i32);
                        assert_eq!(res.correlation_q30, expected);
                    }
                    admitted[1] += 1;
                }
            }

            // BlockScaled32 (8-bit and 16-bit)
            let win8 =
                BlockScaled32::<8, NearestTiesAway>::centered_window(&samples[..], magnitude);
            let art16 =
                BlockScaled32::<16, NearestTiesAway>::centered_artifact(&samples[..], magnitude);
            if !ok_32 {
                assert_eq!(win8.err(), Some(Error::InvalidConfiguration));
                assert_eq!(art16.err(), Some(Error::InvalidConfiguration));
            } else {
                let window = win8.unwrap();
                let artifact = window.artifact();
                assert_eq!(i128::from(artifact.sum()), sum);
                let e = artifact.energy();
                let repr = i128::from(e.significand) << e.binary_exponent;
                assert_bound_contains((energy - repr).unsigned_abs(), e.absolute_error);
                let bvar = window.variance().unwrap();
                assert_eq!(bvar.samples.get(), count);
                assert_eq!(i128::from(bvar.mean.numerator), sum);
                assert_eq!(bvar.mean.denominator.get(), count);
                assert_eq!(bvar.population_variance.numerator, e.significand as u32);
                assert_eq!(bvar.population_variance.denominator.get(), count.pow(3));
                for lag in 1..samples.len() {
                    let res = window.correlation(positive_lag(lag)).unwrap();
                    let r = i128::from(res.centered_product.significand)
                        << res.centered_product.binary_exponent;
                    assert_bound_contains(
                        (lag_product(&centered, lag) - r).unsigned_abs(),
                        res.centered_product.absolute_error,
                    );
                    let expected_q30 = (e.significand != 0).then(|| {
                        ((i64::from(res.centered_product.significand) << 30)
                            / i64::from(e.significand)) as i32
                    });
                    assert_eq!(res.correlation_q30, expected_q30);
                    assert_eq!(res.quality, Quality::Approximate);
                }
                admitted[2] += 1;

                let artifact = art16.unwrap();
                assert_eq!(i128::from(artifact.sum()), sum);
                let e = artifact.energy();
                let repr = i128::from(e.significand) << e.binary_exponent;
                assert_bound_contains((energy - repr).unsigned_abs(), e.absolute_error);
                admitted[3] += 1;
            }

            // BlockMoments32
            let mom = BlockScaled32::<16, TowardZero>::moments::<u32, S>(magnitude, count);
            if !ok_32 {
                assert_eq!(mom.err(), Some(Error::InvalidConfiguration));
            } else {
                let mut moments = mom.unwrap();
                for &sample in &samples {
                    moments.update(sample).unwrap();
                }
                let snap = moments.snapshot().unwrap();
                assert_eq!(snap.samples.get(), count);
                assert_eq!(i128::from(snap.sum), sum);
                assert_eq!(snap.mean.numerator, snap.sum);
                assert_eq!(snap.mean.denominator.get(), count);
                let sq: i128 = samples
                    .iter()
                    .map(|x| i128::from(x.to_i64()) * i128::from(x.to_i64()))
                    .sum();
                let repr = i128::from(snap.sum_of_squares.significand)
                    << snap.sum_of_squares.binary_exponent;
                assert_bound_contains(
                    (sq - repr).unsigned_abs(),
                    snap.sum_of_squares.absolute_error,
                );
                admitted[4] += 1;
            }
        }
        assert!(admitted.iter().all(|&n| n > 0), "{admitted:?}");
    }

    #[test]
    fn all_six_personality_words_match_wide_oracle() {
        check_word_suite::<i8>();
        check_word_suite::<i16>();
        check_word_suite::<i32>();
        check_word_suite::<u8>();
        check_word_suite::<u16>();
        check_word_suite::<u32>();
    }

    #[test]
    fn bounded_exact_paths_and_edge_errors() {
        let samples = [i16::MIN, -20_000, -1, 0, 7, 9_999, i16::MAX];
        let plan = BoundedExact64::<256>::variance_plan::<i16>(32_768).unwrap();
        assert_eq!(plan.maximum_samples(), 256);
        assert_eq!(plan.maximum_sample_magnitude(), 32_768);
        assert!(plan.maximum_centered_magnitude() > 0);
        assert!(plan.maximum_centered_energy() > 0);

        let v1 = BoundedExact64::<256>::variance(&samples, 32_768).unwrap();
        let v2 = BoundedExact64::<256>::variance_with_plan(&samples, plan).unwrap();
        let art = BoundedExact64::<256>::centered_artifact(&samples, 32_768).unwrap();
        let art2 = BoundedExact64::<256>::centered_artifact_with_plan(&samples, plan).unwrap();
        assert_eq!(art, art2);
        let win = BoundedExact64::<256>::centered_window(&samples, 32_768).unwrap();
        let win2 = BoundedExact64::<256>::centered_window_with_plan(&samples, plan).unwrap();
        assert_eq!(cloned(&win), win2);
        assert_eq!(win.artifact(), art);
        let v3 = BoundedExact64::<256>::variance_with_artifact(art).unwrap();
        assert_eq!(v1, v2);
        assert_eq!(v1, v3);
        assert_eq!(v1, win.variance().unwrap());
        assert_eq!(v1.population_variance.denominator.get(), 7_u64.pow(3));

        // `variance_with_artifact` rejects `MAX_SAMPLES == 0` and enforces `MAX_SAMPLES`.
        let two_art = BoundedExact64::<2>::centered_artifact(&[0_i16, 2][..], 2).unwrap();
        assert_eq!(
            BoundedExact64::<0>::variance_with_artifact(two_art),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BoundedExact64::<1>::variance_with_artifact(two_art),
            Err(Error::CapacityExceeded)
        );
        let one_art = BoundedExact64::<8>::centered_artifact(&[5_i16][..], 5).unwrap();
        assert_eq!(
            BoundedExact64::<1>::variance_with_artifact(one_art)
                .unwrap()
                .samples
                .get(),
            1
        );

        // Plan mismatch against `MAX_SAMPLES`.
        let wrong_plan = BoundedExact64::<64>::variance_plan::<i16>(32_768).unwrap();
        assert_eq!(
            BoundedExact64::<256>::variance_with_plan(&samples, wrong_plan),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BoundedExact64::<256>::centered_artifact_with_plan(&samples, wrong_plan),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BoundedExact64::<256>::centered_window_with_plan(&samples, wrong_plan),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BoundedExact64::<2_048>::variance_plan::<i16>(32_768),
            Err(Error::PrecisionBudgetExceeded)
        );
        assert_eq!(
            BoundedExact64::<2_048>::centered_artifact(&samples, 32_768),
            Err(Error::PrecisionBudgetExceeded)
        );
        assert_eq!(
            BoundedExact64::<2_048>::centered_window(&samples, 32_768),
            Err(Error::PrecisionBudgetExceeded)
        );
        assert_eq!(
            BoundedExact64::<2_048>::variance(&samples, 32_768),
            Err(Error::PrecisionBudgetExceeded)
        );

        // Empty, capacity exceeded, and view contract violations in pass 1 and pass 2.
        assert_eq!(
            BoundedExact64::<256>::variance(&[0_i16; 0][..], 32_768),
            Err(Error::EmptyInput)
        );
        assert_eq!(
            BoundedExact64::<2>::variance(&[1_i16, 2, 3][..], 10),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(
            BoundedExact64::<4>::variance(&[1_i16, 11][..], 10),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(
            BoundedExact64::<4>::centered_window(&[1_i16, 11][..], 10),
            Err(Error::CapacityExceeded)
        );
        let mutating = PassMutatingView {
            first: &[1_i16, 2],
            second: &[1_i16, 50],
            reads: Cell::new(0),
        };
        assert_eq!(
            BoundedExact64::<4>::centered_artifact(&mutating, 10),
            Err(Error::CapacityExceeded)
        );
        let broken_p1 = BrokenView {
            samples: &[1_i16, 2],
            fail_on_call: 0,
            calls: Cell::new(0),
        };
        assert_eq!(
            BoundedExact64::<4>::centered_artifact(&broken_p1, 10),
            Err(Error::ViewContractViolation)
        );
        let broken_p2 = BrokenView {
            samples: &[1_i16, 2],
            fail_on_call: 2,
            calls: Cell::new(0),
        };
        assert_eq!(
            BoundedExact64::<4>::centered_artifact(&broken_p2, 10),
            Err(Error::ViewContractViolation)
        );

        // One-shot variance checks `N^3` limit before loading any samples.
        let huge_zero = CountingConstantView::new(2_642_246, 0_i16);
        assert_eq!(
            BoundedExact64::<2_642_246>::variance(&huge_zero, 0),
            Err(Error::Overflow)
        );
        let huge_plan = BoundedExact64::<2_642_246>::variance_plan::<i16>(0).unwrap();
        assert_eq!(
            BoundedExact64::<2_642_246>::variance_with_plan(&huge_zero, huge_plan),
            Err(Error::Overflow)
        );
        assert_eq!(huge_zero.reads.get(), 0);
        let huge_zero_art = BoundedCenteredArtifact64 {
            samples: NonZeroU32::new(2_642_246).unwrap(),
            sum: 0,
            energy: 0,
        };
        assert_eq!(
            bounded_variance_with_artifact(huge_zero_art),
            Err(Error::Overflow)
        );

        // `BoundedCenteredWindow64::correlation` edge cases via interior-mutability views.
        assert_eq!(
            win.correlation(positive_lag(7)),
            Err(Error::InvalidConfiguration)
        );
        let huge_energy_view = PassMutatingView {
            first: &[-759_250_124_i32, -759_250_124],
            second: &[759_250_124_i32, 759_250_124],
            reads: Cell::new(0),
        };
        let huge_energy_win =
            BoundedExact64::<2>::centered_window(&huge_energy_view, 759_250_124).unwrap();
        assert_eq!(
            huge_energy_win.correlation(positive_lag(1)),
            Err(Error::PrecisionBudgetExceeded)
        );
        let broken_left = BrokenView {
            samples: &[0_i16, 1, 2],
            fail_on_call: 6,
            calls: Cell::new(0),
        };
        let win_bl = BoundedExact64::<4>::centered_window(&broken_left, 10).unwrap();
        assert_eq!(
            win_bl.correlation(positive_lag(1)),
            Err(Error::ViewContractViolation)
        );
        let broken_right = BrokenView {
            samples: &[0_i16, 1, 2],
            fail_on_call: 7,
            calls: Cell::new(0),
        };
        let win_br = BoundedExact64::<4>::centered_window(&broken_right, 10).unwrap();
        assert_eq!(
            win_br.correlation(positive_lag(1)),
            Err(Error::ViewContractViolation)
        );
        // Hostile pass-3 mutations trigger mul overflow, add overflow, and ratio_to_q30 rejection.
        let mul_ovf = ThreePassView {
            first: &[0_u32, 1, 0, 1],
            second: &[0_u32, 1, 0, 1],
            third: &[u32::MAX; 4],
            reads: Cell::new(0),
        };
        assert_eq!(
            BoundedExact64::<4>::centered_window(&mul_ovf, 1)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::Overflow)
        );
        let add_ovf = ThreePassView {
            first: &[0_u32, 1, 0, 1],
            second: &[0_u32, 1, 0, 1],
            third: &[700_000_000_u32; 4],
            reads: Cell::new(0),
        };
        assert_eq!(
            BoundedExact64::<4>::centered_window(&add_ovf, 1)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::Overflow)
        );
        let ratio_ovf = ThreePassView {
            first: &[0_u32, 1, 0, 1],
            second: &[0_u32, 1, 0, 1],
            third: &[100_u32; 4],
            reads: Cell::new(0),
        };
        assert_eq!(
            BoundedExact64::<4>::centered_window(&ratio_ovf, 1)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::InvalidConfiguration)
        );
    }

    #[test]
    fn limb_paths_and_edge_errors() {
        let plan = LimbExact32::centered_range_plan::<i16>(128, 258).unwrap();
        assert_eq!(plan.maximum_samples(), 128);
        assert_eq!(plan.maximum_sample_span(), 258);
        assert_eq!(plan.maximum_centered_magnitude(), 32_766);
        assert_eq!(
            LimbExact32::centered_range_plan::<i16>(128, 259),
            Err(Error::PrecisionBudgetExceeded)
        );
        assert_eq!(
            LimbExact32::centered_range_plan::<i16>(0, 10),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            LimbExact32::centered_range_plan::<u8>(1, 256),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            LimbExact32::centered_range_plan::<i32>(100_000, 100_000),
            Err(Error::Overflow)
        );

        // Constant window finishes in pass 1 and correlation performs zero reads.
        let reads = Cell::new(0_usize);
        let const_view = FunctionView::new(128, |_| {
            reads.set(reads.get() + 1);
            Some(12_345_i16)
        });
        let win = LimbExact32::centered_window(&const_view, 32_768).unwrap();
        let art = cloned(&win).artifact();
        assert_eq!(reads.get(), 128);
        assert_eq!(art.samples().get(), 128);
        assert_eq!(art.maximum_centered_magnitude(), 0);
        assert!(art.energy().is_zero());
        reads.set(0);
        let corr = win.correlation(positive_lag(1)).unwrap();
        assert_eq!(reads.get(), 0);
        assert_eq!(corr.correlation_q30, None);

        // Asymmetric `S::Operand::MIN` admission (`-128_i8`, `-32_768_i16`, `i32::MIN`).
        let i8_min_win = LimbExact32::centered_window(&[-43_i8, 21, 21][..], 43).unwrap();
        assert_eq!(cloned(&i8_min_win), i8_min_win);
        assert_eq!(i8_min_win.artifact().maximum_centered_magnitude(), 128);
        assert_eq!(limbs_u64(i8_min_win.artifact().energy()), 24_576);
        assert_eq!(
            signed_limbs_i64(
                i8_min_win
                    .correlation(positive_lag(1))
                    .unwrap()
                    .centered_product
            ),
            -4_096
        );
        assert_eq!(
            LimbExact32::centered_artifact(&[43_i8, -21, -21][..], 43),
            Err(Error::PrecisionBudgetExceeded)
        );
        assert_eq!(
            LimbExact32::centered_artifact(&[-44_i8, 21, 21][..], 44),
            Err(Error::PrecisionBudgetExceeded)
        );
        let i16_min_art =
            LimbExact32::centered_artifact(&[-10_923_i16, 5_461, 5_461][..], 10_923).unwrap();
        assert_eq!(i16_min_art.maximum_centered_magnitude(), 32_768);
        assert_eq!(limbs_u64(i16_min_art.energy()), 1_610_612_736);
        let i32_min_art = LimbExact32::centered_artifact(
            &[-536_870_912_i32, 536_870_912, 536_870_912][..],
            536_870_912,
        )
        .unwrap();
        assert_eq!(i32_min_art.maximum_centered_magnitude(), 1 << 31);
        assert_eq!(limbs_u64(i32_min_art.energy()), 6_917_529_027_641_081_856);
        // Peak `S::Operand::MIN * S::Operand::MIN` lag products (`2^30` for `i16`, `2^62` for `i32`).
        let peak_i16 =
            LimbExact32::centered_window(&[-6_554_i16, -6_554, 4_369, 4_369, 4_368][..], 6_554)
                .unwrap();
        let peak_i16_corr = peak_i16.correlation(positive_lag(1)).unwrap();
        assert_eq!(
            signed_limbs_i64(peak_i16_corr.centered_product),
            1_312_332_911
        );
        assert_eq!(peak_i16_corr.correlation_q30, Some(393_699_871));
        let peak_i32 = LimbExact32::centered_window(
            &[
                -429_496_729_i32,
                -429_496_729,
                286_331_154,
                286_331_154,
                286_331_153,
            ][..],
            429_496_729,
        )
        .unwrap();
        let peak_i32_corr = peak_i32.correlation(positive_lag(1)).unwrap();
        assert_eq!(
            signed_limbs_i64(peak_i32_corr.centered_product),
            5_636_505_132_440_427_631
        );
        assert_eq!(peak_i32_corr.correlation_q30, Some(393_705_335));

        // 32-bit limb products at extreme values.
        for x in [1_i32 << 16, 1_000_000_007, i32::MAX / 2] {
            let samples = [0, x];
            let w = LimbExact32::centered_window(&samples[..], x.unsigned_abs()).unwrap();
            let res = w.correlation(positive_lag(1)).unwrap();
            assert_eq!(
                i128::from(signed_limbs_i64(res.centered_product)),
                -(i128::from(x) * i128::from(x))
            );
            assert_eq!(res.correlation_q30, Some(-(1 << 29)));
        }

        // Prefix cancellation: negative prefix below `i64::MIN`, positive prefix above `i64::MAX`,
        // and exact positive/negative tie normalizing to `+0`.
        let m = 300_000_000_i32;
        let canceling = [-m, m, -m, m, m / 2, -m / 2];
        let cancel_win = LimbExact32::centered_window(&canceling[..], m as u32).unwrap();
        let cancel_res = cancel_win.correlation(positive_lag(1)).unwrap();
        assert_eq!(
            signed_limbs_i64(cancel_res.centered_product),
            -8_910_000_000_000_000_000
        );
        assert_eq!(cancel_res.correlation_q30, Some(-656_175_559));
        let pm = 195_000_000_i32;
        let pos_canceling = [-pm, pm, -pm, pm, -pm, pm, pm / 2, -pm / 2];
        let pos_win = LimbExact32::centered_window(&pos_canceling[..], pm as u32).unwrap();
        let pos_res = pos_win.correlation(positive_lag(2)).unwrap();
        assert_eq!(
            signed_limbs_i64(pos_res.centered_product),
            7_300_800_000_000_000_000
        );
        assert_eq!(pos_res.correlation_q30, Some(495_573_149));
        let tie_win = LimbExact32::centered_window(&[1_i16, 1, -1, 0, -1][..], 1).unwrap();
        let tie_res = tie_win.correlation(positive_lag(1)).unwrap();
        assert_eq!(tie_res.centered_product, SignedDoubleWord32::ZERO);
        assert_eq!(tie_res.correlation_q30, Some(0));

        // Empty and length > u32::MAX.
        assert_eq!(
            LimbExact32::centered_artifact(&[0_i16; 0][..], 10),
            Err(Error::EmptyInput)
        );
        #[cfg(target_pointer_width = "64")]
        {
            let huge = CountingConstantView::new(u32::MAX as usize + 1, 0_i16);
            assert_eq!(
                LimbExact32::centered_artifact(&huge, 0),
                Err(Error::CapacityExceeded)
            );
            assert_eq!(huge.reads.get(), 0);
        }

        // One-shot limb variance checks `N <= 1_625` before loading any samples, while artifact
        // construction succeeds for correlation.
        let wide_view = CountingConstantView::new(1_626, 0_i16);
        assert_eq!(LimbExact32::variance(&wide_view, 0), Err(Error::Overflow));
        assert_eq!(wide_view.reads.get(), 0);
        let wide_art = LimbExact32::centered_artifact(&wide_view, 0).unwrap();
        assert_eq!(limb_variance_with_artifact(wide_art), Err(Error::Overflow));

        // Pass-1 `centered_value` overflow on minimum and maximum.
        assert_eq!(
            LimbExact32::centered_artifact(
                &[-700_000_000_i32, 700_000_000, 700_000_000][..],
                700_000_000
            ),
            Err(Error::Overflow)
        );
        assert_eq!(
            LimbExact32::centered_artifact(
                &[700_000_000_i32, -700_000_000, -700_000_000][..],
                700_000_000
            ),
            Err(Error::Overflow)
        );
        // Pass-2 `centered_value` overflow, operand overflow, view failure, and energy overflow.
        let p2_centered_ovf = PassMutatingView {
            first: &[-700_000_000_i32, -700_000_000, -699_999_999],
            second: &[700_000_000_i32, -700_000_000, -699_999_999],
            reads: Cell::new(0),
        };
        assert_eq!(
            LimbExact32::centered_artifact(&p2_centered_ovf, 700_000_000),
            Err(Error::Overflow)
        );
        let p2_operand_ovf = PassMutatingView {
            first: &[0_i8, 1],
            second: &[100_i8, 1],
            reads: Cell::new(0),
        };
        assert_eq!(
            LimbExact32::centered_artifact(&p2_operand_ovf, 100),
            Err(Error::PrecisionBudgetExceeded)
        );
        let p2_broken = BrokenView {
            samples: &[0_i8, 1],
            fail_on_call: 2,
            calls: Cell::new(0),
        };
        assert_eq!(
            LimbExact32::centered_artifact(&p2_broken, 10),
            Err(Error::ViewContractViolation)
        );
        let energy_ovf = [
            357_913_941_i32,
            -357_913_941,
            357_913_941,
            -357_913_941,
            357_913_941,
            -357_913_941,
        ];
        assert_eq!(
            LimbExact32::centered_artifact(&energy_ovf[..], 357_913_941),
            Err(Error::Overflow)
        );
        assert_eq!(
            LimbExact32::variance(&[i16::MIN, i16::MAX, i16::MIN, i16::MAX][..], 32_768),
            Err(Error::PrecisionBudgetExceeded)
        );
        assert_eq!(
            LimbExact32::variance(&[0_i16; 0][..], 0),
            Err(Error::EmptyInput)
        );

        // `LimbCenteredWindow32::correlation` error paths via interior-mutability views.
        let win3 = LimbExact32::centered_window(&[0_i8, 1, 2][..], 10).unwrap();
        assert_eq!(
            win3.correlation(positive_lag(3)),
            Err(Error::InvalidConfiguration)
        );
        let broken_l = BrokenView {
            samples: &[0_i8, 1, 2],
            fail_on_call: 6,
            calls: Cell::new(0),
        };
        assert_eq!(
            LimbExact32::centered_window(&broken_l, 10)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::ViewContractViolation)
        );
        let broken_r = BrokenView {
            samples: &[0_i8, 1, 2],
            fail_on_call: 7,
            calls: Cell::new(0),
        };
        assert_eq!(
            LimbExact32::centered_window(&broken_r, 10)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::ViewContractViolation)
        );
        let op_left = ThreePassView {
            first: &[0_i8, 1, 2],
            second: &[0_i8, 1, 2],
            third: &[100_i8, 1, 2],
            reads: Cell::new(0),
        };
        assert_eq!(
            LimbExact32::centered_window(&op_left, 10)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::PrecisionBudgetExceeded)
        );
        let op_right = ThreePassView {
            first: &[0_i8, 1, 2],
            second: &[0_i8, 1, 2],
            third: &[0_i8, 100, 2],
            reads: Cell::new(0),
        };
        assert_eq!(
            LimbExact32::centered_window(&op_right, 10)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::PrecisionBudgetExceeded)
        );
        let ratio_bad = ThreePassView {
            first: &[0_i8, 1, 2],
            second: &[0_i8, 1, 2],
            third: &[10_i8, 10, 10],
            reads: Cell::new(0),
        };
        assert_eq!(
            LimbExact32::centered_window(&ratio_bad, 10)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::InvalidConfiguration)
        );
        let ovf_left = ThreePassView {
            first: &[0_i32, 1, 0, 1, 0, 1],
            second: &[0_i32, 1, 0, 1, 0, 1],
            third: &[i32::MAX, 0, 0, 0, 0, 0],
            reads: Cell::new(0),
        };
        assert_eq!(
            LimbExact32::centered_window(&ovf_left, 1)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::Overflow)
        );
        let ovf_right = ThreePassView {
            first: &[0_i32, 1, 0, 1, 0, 1],
            second: &[0_i32, 1, 0, 1, 0, 1],
            third: &[0, i32::MAX, 0, 0, 0, 0],
            reads: Cell::new(0),
        };
        assert_eq!(
            LimbExact32::centered_window(&ovf_right, 1)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::Overflow)
        );
        let ovf_unsigned = ThreePassView {
            first: &[0_i32, 1, 0, 1, 0, 1],
            second: &[0_i32, 1, 0, 1, 0, 1],
            third: &[357_913_941_i32; 6],
            reads: Cell::new(0),
        };
        assert_eq!(
            LimbExact32::centered_window(&ovf_unsigned, 1)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::Overflow)
        );

        // Valid `i32` window with `energy > 2^63`: lag 2 fits `i64`, lag 1 overflows final range.
        let high_energy = [-536_870_911_i32, 536_870_911, -536_870_911, 536_870_911];
        let high_win = LimbExact32::centered_window(&high_energy[..], 536_870_911).unwrap();
        assert!(limbs_u64(high_win.artifact().energy()) > (1_u64 << 63));
        assert!(high_win.correlation(positive_lag(2)).is_ok());
        assert_eq!(high_win.correlation(positive_lag(1)), Err(Error::Overflow));

        // `u32 > i32::MAX` rejected inside `LimbCenteredWindow32::correlation`.
        let u32_mut = ThreePassView {
            first: &[0_u32, 1, 2],
            second: &[0_u32, 1, 2],
            third: &[u32::MAX, 1, 2],
            reads: Cell::new(0),
        };
        assert_eq!(
            LimbExact32::centered_window(&u32_mut, 2)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::CapacityExceeded)
        );

        // `ratio_to_q30_limbs` exact edges (`0/0`, `±1`, `i64::MIN`, `> 1`).
        assert_eq!(
            ratio_to_q30_limbs(SignedDoubleWord32::ZERO, DoubleWord32::ZERO),
            Err(Error::InvalidConfiguration)
        );
        let one_dw = DoubleWord32 { low: 5, high: 1 };
        let pos_one = SignedDoubleWord32::from_magnitude(false, one_dw).unwrap();
        let neg_one = SignedDoubleWord32::from_magnitude(true, one_dw).unwrap();
        assert_eq!(ratio_to_q30_limbs(pos_one, one_dw), Ok(1 << 30));
        assert_eq!(ratio_to_q30_limbs(neg_one, one_dw), Ok(-(1 << 30)));
        let min_i64 = SignedDoubleWord32 {
            low: 0,
            high: i32::MIN,
        };
        assert_eq!(
            ratio_to_q30_limbs(
                min_i64,
                DoubleWord32 {
                    low: 0,
                    high: 1 << 31,
                }
            ),
            Ok(-(1 << 30))
        );
        assert_eq!(
            ratio_to_q30_limbs(
                min_i64,
                DoubleWord32 {
                    low: u32::MAX,
                    high: u32::MAX,
                }
            ),
            Ok(-(1 << 29))
        );
        assert_eq!(
            ratio_to_q30_limbs(pos_one, DoubleWord32 { low: 4, high: 1 }),
            Err(Error::InvalidConfiguration)
        );
    }

    #[test]
    fn block_paths_and_edge_errors() {
        let samples: std::vec::Vec<i16> = (0..128)
            .map(|index| 30_000 + (index % 7) as i16 - 3)
            .collect();
        let conservative = BlockScalePlan::<12>::new(2 * 128 * 32_768, 128).unwrap();
        let observed_win = BlockScaled32::<12>::centered_window_with_precision(
            samples.as_slice(),
            32_768,
            BlockPrecisionPolicy::at_most_shift(BitIndex::<i32>::new(4).unwrap()),
        )
        .unwrap();
        assert_eq!(cloned(&observed_win), observed_win);
        let observed = observed_win.artifact();
        assert_eq!(cloned(&observed), observed);
        assert_eq!(observed.samples().get(), 128);
        assert!(observed.plan().binary_shift().get() < conservative.binary_shift().get());
        assert!(observed.plan().binary_shift().get() <= 4);

        assert_eq!(
            BlockScaled32::<8>::centered_window_with_precision(
                samples.as_slice(),
                32_768,
                BlockPrecisionPolicy::lossless(),
            ),
            Err(Error::PrecisionBudgetExceeded)
        );

        // Fixed-plan centered artifact & window paths (both rounding policies).
        let fixed_win = BlockScaled32::<12>::centered_window_with_plan(
            samples.as_slice(),
            32_768,
            conservative,
        )
        .unwrap();
        let fixed = fixed_win.artifact();
        assert_eq!(fixed.plan(), conservative);
        let var = fixed_win.variance().unwrap();
        assert_eq!(var, block_variance_with_artifact(fixed).unwrap());
        assert_eq!(var.population_variance.denominator.get(), 128_u32.pow(3));

        // Fixed plan accepts when observed centered operands fit the plan, and rejects when they
        // exceed it.
        let unit_plan = BlockScalePlan::<2>::new(1, 2).unwrap();
        let zero_plan = BlockScalePlan::<2>::new(0, 2).unwrap();
        let offset_ok =
            BlockScaled32::<2>::centered_artifact_with_plan(&[99_i16, 100][..], 100, unit_plan)
                .unwrap();
        assert_eq!(offset_ok.energy().significand, 2);
        let const_ok =
            BlockScaled32::<2>::centered_artifact_with_plan(&[100_i16, 100][..], 100, zero_plan)
                .unwrap();
        assert_eq!(const_ok.energy().significand, 0);
        assert_eq!(
            BlockScaled32::<2>::centered_window_with_plan(&[98_i16, 100][..], 100, unit_plan),
            Err(Error::CapacityExceeded)
        );
        let small_plan = BlockScalePlan::<12>::new(10, 2).unwrap();
        assert!(
            BlockScaled32::<12>::centered_artifact_with_plan(&[5_i16, -5][..], 10, small_plan)
                .is_ok()
        );
        assert_eq!(
            BlockScaled32::<12>::centered_artifact_with_plan(&[6_i16, -5][..], 10, small_plan),
            Err(Error::CapacityExceeded)
        );

        let tz_prec = BlockScaled32::<12, TowardZero>::centered_artifact_with_precision(
            samples.as_slice(),
            32_768,
            BlockPrecisionPolicy::at_most_shift(BitIndex::<i32>::new(4).unwrap()),
        )
        .unwrap();
        let tz_plan = BlockScaled32::<12, TowardZero>::centered_artifact_with_plan(
            samples.as_slice(),
            32_768,
            conservative,
        )
        .unwrap();
        assert_eq!(tz_prec.sum(), tz_plan.sum());
        let tz_var = BlockScaled32::<10, TowardZero>::variance(samples.as_slice(), 32_768).unwrap();
        assert_eq!(tz_var.population_variance.denominator.get(), 128_u32.pow(3));

        // Variance wrapper, invalid width, empty, and 0-read `N > 1_625` pre-check.
        let short = [i16::MIN, -20_000, -1, 0, 7, 9_999, i16::MAX];
        let v = BlockScaled32::<10>::variance(&short, 32_768).unwrap();
        assert_eq!(v.population_variance.denominator.get(), 7_u32.pow(3));
        assert_eq!(
            BlockScaled32::<12>::variance(&[101_i16][..], 100),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(
            BlockScaled32::<1>::variance(&short, 32_768),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BlockScaled32::<17>::variance(&short, 32_768),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BlockScaled32::<1>::centered_artifact(&[0_i16; 0][..], 0),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BlockScaled32::<17>::centered_artifact(&[0_i16; 0][..], 0),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BlockScaled32::<12>::variance(&[0_i16; 0][..], 0),
            Err(Error::EmptyInput)
        );
        let wide_view = CountingConstantView::new(1_626, 0_i16);
        assert_eq!(
            BlockScaled32::<12>::variance(&wide_view, 0),
            Err(Error::Overflow)
        );
        assert_eq!(wide_view.reads.get(), 0);
        let wide_block = BlockScaled32::<12>::centered_artifact(&wide_view, 0).unwrap();
        assert_eq!(
            block_variance_with_artifact(wide_block),
            Err(Error::Overflow)
        );

        // Empty, length > u32::MAX, invalid envelope, and centered overflows in precision & plan paths.
        assert_eq!(
            BlockScaled32::<12>::centered_artifact(&[0_i16; 0][..], 10),
            Err(Error::EmptyInput)
        );
        assert_eq!(
            BlockScaled32::<12>::centered_artifact_with_plan(&[0_i16; 0][..], 10, conservative),
            Err(Error::EmptyInput)
        );
        #[cfg(target_pointer_width = "64")]
        {
            let huge = CountingConstantView::new(u32::MAX as usize + 1, 0_i16);
            assert_eq!(
                BlockScaled32::<12>::centered_artifact(&huge, 0),
                Err(Error::CapacityExceeded)
            );
            assert_eq!(
                BlockScaled32::<12>::centered_artifact_with_plan(&huge, 0, conservative),
                Err(Error::CapacityExceeded)
            );
            assert_eq!(huge.reads.get(), 0);
        }
        assert_eq!(
            BlockScaled32::<12>::centered_artifact(&[1_i32][..], 1 << 31),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BlockScaled32::<12>::centered_artifact_with_plan(&[1_i16, 2, 3][..], 10, small_plan),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BlockScaled32::<12>::centered_artifact_with_plan(&[1_i32][..], 1 << 31, small_plan),
            Err(Error::InvalidConfiguration)
        );
        let broken_plan = BrokenView {
            samples: &[1_i16, 2],
            fail_on_call: 0,
            calls: Cell::new(0),
        };
        assert_eq!(
            BlockScaled32::<12>::centered_artifact_with_plan(&broken_plan, 2, small_plan),
            Err(Error::ViewContractViolation)
        );

        // `centered_value` overflow in `with_precision` (min & max), `with_plan`, and `after_sum`.
        assert_eq!(
            BlockScaled32::<12>::centered_artifact(
                &[-700_000_000_i32, 700_000_000, 700_000_000][..],
                700_000_000,
            ),
            Err(Error::Overflow)
        );
        assert_eq!(
            BlockScaled32::<12>::centered_artifact(
                &[700_000_000_i32, -700_000_000, -700_000_000][..],
                700_000_000,
            ),
            Err(Error::Overflow)
        );
        let huge_plan = BlockScalePlan::<12>::new(3_000_000_000, 3).unwrap();
        assert_eq!(
            BlockScaled32::<12>::centered_artifact_with_plan(
                &[700_000_000_i32, -700_000_000, -700_000_000][..],
                700_000_000,
                huge_plan,
            ),
            Err(Error::Overflow)
        );
        let p2_centered_ovf = PassMutatingView {
            first: &[-700_000_000_i32, -700_000_000, -699_999_999],
            second: &[700_000_000_i32, -700_000_000, -699_999_999],
            reads: Cell::new(0),
        };
        assert_eq!(
            BlockScaled32::<12>::centered_artifact_with_plan(
                &p2_centered_ovf,
                700_000_000,
                huge_plan,
            ),
            Err(Error::Overflow)
        );
        let broken_after = BrokenView {
            samples: &[1_i16, 2],
            fail_on_call: 2,
            calls: Cell::new(0),
        };
        assert_eq!(
            BlockScaled32::<12>::centered_artifact(&broken_after, 10),
            Err(Error::ViewContractViolation)
        );
        let mutating_after = PassMutatingView {
            first: &[0_i16, 1],
            second: &[0_i16, 10],
            reads: Cell::new(0),
        };
        assert_eq!(
            BlockScaled32::<12>::centered_artifact(&mutating_after, 10),
            Err(Error::CapacityExceeded)
        );

        // `BlockCenteredWindow32::correlation` error paths and zero-energy branch.
        let win = BlockScaled32::<12>::centered_window(&[0_i16, 1, 2][..], 10).unwrap();
        assert_eq!(
            win.correlation(positive_lag(3)),
            Err(Error::InvalidConfiguration)
        );
        let broken_l = BrokenView {
            samples: &[0_i16, 1, 2],
            fail_on_call: 6,
            calls: Cell::new(0),
        };
        assert_eq!(
            BlockScaled32::<12>::centered_window(&broken_l, 10)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::ViewContractViolation)
        );
        let broken_r = BrokenView {
            samples: &[0_i16, 1, 2],
            fail_on_call: 7,
            calls: Cell::new(0),
        };
        assert_eq!(
            BlockScaled32::<12>::centered_window(&broken_r, 10)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::ViewContractViolation)
        );
        let cap_mut = ThreePassView {
            first: &[0_i16, 1, 2],
            second: &[0_i16, 1, 2],
            third: &[100_i16, 1, 2],
            reads: Cell::new(0),
        };
        assert_eq!(
            BlockScaled32::<12>::centered_window(&cap_mut, 10)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::CapacityExceeded)
        );
        let ovf_l = ThreePassView {
            first: &[0_i32, 1, 2],
            second: &[0_i32, 1, 2],
            third: &[i32::MAX, 0, 0],
            reads: Cell::new(0),
        };
        assert_eq!(
            BlockScaled32::<12>::centered_window(&ovf_l, 10)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::Overflow)
        );
        let ovf_r = ThreePassView {
            first: &[0_i32, 1, 2],
            second: &[0_i32, 1, 2],
            third: &[0, i32::MAX, 0],
            reads: Cell::new(0),
        };
        assert_eq!(
            BlockScaled32::<12>::centered_window(&ovf_r, 10)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::Overflow)
        );
        let u32_mut = ThreePassView {
            first: &[0_u32, 1, 2],
            second: &[0_u32, 1, 2],
            third: &[u32::MAX, 1, 2],
            reads: Cell::new(0),
        };
        assert_eq!(
            BlockScaled32::<12>::centered_window(&u32_mut, 2)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::CapacityExceeded)
        );
        // Zero-energy block returns `correlation_q30 = None`.
        let zero_win = BlockScaled32::<12>::centered_window(&[5_i16, 5, 5][..], 10).unwrap();
        let zero_corr = zero_win.correlation(positive_lag(1)).unwrap();
        assert_eq!(zero_corr.correlation_q30, None);
        // Hostile pass-3 view produces `|centered_product| > energy`, tripping `ratio_to_q30_i32`.
        let ratio_mut = ThreePassView {
            first: &[0_i16, 0, 0, 0, 0, 1],
            second: &[0_i16, 0, 0, 0, 0, 1],
            third: &[1_i16, 1, 1, 1, 1, 1],
            reads: Cell::new(0),
        };
        assert_eq!(
            BlockScaled32::<12>::centered_window(&ratio_mut, 1)
                .unwrap()
                .correlation(positive_lag(1)),
            Err(Error::InvalidConfiguration)
        );

        // `ratio_to_q30_i32` exact boundaries.
        assert_eq!(ratio_to_q30_i32(0, 0), Err(Error::InvalidConfiguration));
        assert_eq!(ratio_to_q30_i32(1, 1), Ok(1 << 30));
        assert_eq!(ratio_to_q30_i32(i32::MIN, 1 << 31), Ok(-(1 << 30)));
        assert_eq!(ratio_to_q30_i32(i32::MAX, i32::MAX as u32), Ok(1 << 30));
        assert_eq!(ratio_to_q30_i32(1, 2), Ok(1 << 29));
        assert_eq!(ratio_to_q30_i32(-1, 2), Ok(-(1 << 29)));
        assert_eq!(ratio_to_q30_i32(2, 1), Err(Error::InvalidConfiguration));
    }

    #[test]
    fn generated_block_bounded_and_limb_windows_match_wide_oracles() {
        fn check_block_i16<const BITS: u32, R: BinaryShiftRounding>(samples: &[i16]) {
            let max_mag = samples
                .iter()
                .map(|s| u32::from(s.unsigned_abs()))
                .max()
                .unwrap_or(0);
            let win = BlockScaled32::<BITS, R>::centered_window(samples, max_mag).unwrap();
            let art = win.artifact();
            let (sum, centered, exact_energy, _) = exact_centered(samples);
            assert_eq!(i128::from(art.sum()), sum);
            let energy = art.energy();
            let repr = i128::from(energy.significand) << energy.binary_exponent;
            assert_bound_contains((exact_energy - repr).unsigned_abs(), energy.absolute_error);
            for lag in 1..samples.len() {
                let res = win.correlation(positive_lag(lag)).unwrap();
                let r = i128::from(res.centered_product.significand)
                    << res.centered_product.binary_exponent;
                assert_bound_contains(
                    (lag_product(&centered, lag) - r).unsigned_abs(),
                    res.centered_product.absolute_error,
                );
                let expected_q30 = (energy.significand != 0).then(|| {
                    ((i64::from(res.centered_product.significand) << 30)
                        / i64::from(energy.significand)) as i32
                });
                assert_eq!(res.correlation_q30, expected_q30);
                if art.plan().is_lossless() && exact_energy != 0 {
                    assert_eq!(
                        res.correlation_q30,
                        Some(((lag_product(&centered, lag) << 30) / exact_energy) as i32)
                    );
                }
            }
        }

        let mut state = 0x31a5_7c9d_u32;
        for len in 2..=64 {
            let samples: std::vec::Vec<i16> = (0..len)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 16) as i16
                })
                .collect();
            check_block_i16::<8, NearestTiesAway>(&samples);
            check_block_i16::<12, NearestTiesAway>(&samples);
            check_block_i16::<16, NearestTiesAway>(&samples);
            check_block_i16::<8, TowardZero>(&samples);
        }

        let alternating: std::vec::Vec<i16> = (0..64)
            .map(|i| if i & 1 == 0 { i16::MIN } else { i16::MAX })
            .collect();
        let near_constant: std::vec::Vec<i16> = (0..64)
            .map(|i| if i == 37 { 30_001 } else { 30_000 })
            .collect();
        check_block_i16::<7, NearestTiesAway>(&alternating);
        check_block_i16::<7, NearestTiesAway>(&near_constant);
        check_block_i16::<16, TowardZero>(&alternating);
        check_block_i16::<16, TowardZero>(&near_constant);

        // 128-sample bounded exact shared window across all lags.
        let bounded_samples: std::vec::Vec<i16> = (0..128)
            .map(|i| ((i * 9_973 + i * i * 17) % 65_536 - 32_768) as i16)
            .collect();
        let win = BoundedExact64::<128>::centered_window(&bounded_samples[..], 32_768).unwrap();
        let art = win.artifact();
        let (sum, centered, exact_energy, _) = exact_centered(&bounded_samples);
        assert_eq!(i128::from(art.sum()), sum);
        assert_eq!(u128::from(art.energy()), exact_energy as u128);
        for lag in 1..bounded_samples.len() {
            let res = win.correlation(positive_lag(lag)).unwrap();
            let prod = lag_product(&centered, lag);
            assert_eq!(i128::from(res.centered_product), prod);
            assert_eq!(
                res.correlation_q30,
                Some(((prod << 30) / exact_energy) as i32)
            );
        }

        // Offset- and sign-invariance of limb-exact correlations across lengths 2..=64.
        let mut lstate = 0x8d31_6af5_u32;
        for len in 2..=64 {
            let base: std::vec::Vec<i16> = (0..len)
                .map(|_| {
                    lstate = lstate.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((lstate >> 24) as i16) - 128
                })
                .collect();
            let offset: std::vec::Vec<i16> = base.iter().map(|v| v + 20_000).collect();
            let negated: std::vec::Vec<i16> = base.iter().map(|v| -v).collect();
            let base_win = LimbExact32::centered_window(&base[..], 32_768).unwrap();
            let offset_win = LimbExact32::centered_window(&offset[..], 32_768).unwrap();
            let negated_win = LimbExact32::centered_window(&negated[..], 32_768).unwrap();
            assert_eq!(base_win.artifact().energy(), offset_win.artifact().energy());
            assert_eq!(
                base_win.artifact().energy(),
                negated_win.artifact().energy()
            );
            for lag in 1..len {
                let b = base_win.correlation(positive_lag(lag)).unwrap();
                let o = offset_win.correlation(positive_lag(lag)).unwrap();
                let n = negated_win.correlation(positive_lag(lag)).unwrap();
                assert_eq!(b, o);
                assert_eq!(b, n);
            }
        }
    }
}
