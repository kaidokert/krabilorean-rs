//! Sealed sample traits and accumulator width bounds.
//! Fixed-point words delegate raw-bit operations and accumulator widths to their integer word.
//!
//! | Word | [`MomentWord::Sum`] | [`MomentWord::SquareSum`] | [`SignedWord::ProductSum`] | [`MomentWord::MAX_COUNTER_BITS`] |
//! |---|---|---|---|---|
//! | `i8`, `i16` / `i32` | `i64` ([`sum_bits`]) | `u64` / `u128` ([`square_sum_bits`]) | `i64` / `i128` ([`product_sum_bits`]) | `50`, `34` / `32` |
//! | `u8`, `u16` / `u32` | `u64` ([`unsigned_sum_bits`]) | `u64` / `u128` ([`unsigned_square_sum_bits`]) | — | `48`, `32` / `32` |

use core::num::{NonZeroU32, NonZeroU64};

use crate::arithmetic::{SignedRatio, UnsignedRatio};
use crate::policy::Accumulator;

c0nst::c0nst! {
    /// Sealed trait for totally ordered sample types.
    pub c0nst trait SampleValue:
        [c0nst] crate::sealed::SampleValue + Copy + Ord + core::fmt::Debug + 'static
    {
        /// The value's identifier in semantic metadata (for example `"i16"`, `"i16q8"`, or `"f32"`).
        const NAME: &'static str;
        /// Smallest value.
        const MIN: Self;
        /// Largest value.
        const MAX: Self;
        /// Zero.
        const ZERO: Self;
    }

    /// Sealed trait for integer and fixed-point sample words with exact `i64` conversions and
    /// signed differences.
    pub c0nst trait SampleWord: [c0nst] crate::sealed::SampleWord + [c0nst] SampleValue {
        /// Width of the word in bits.
        const BITS: u32;
        /// Largest `F` for which `(2^BITS - 1) << F` (raw `MAX - MIN`) fits `i64`.
        const I64_Q_HEADROOM_BITS: u32;
        /// Fractional bits of sample units (`0` for integers, `Frac` for fixed-point words).
        const FRACTIONAL_BITS: u32;

        /// Exact widening of the raw value to `i64`.
        fn to_i64(self) -> i64;
        /// Exact narrowing of a raw value from `i64`, or `None` outside the word.
        fn try_from_i64(value: i64) -> Option<Self>;

        /// Signed raw difference type (`i16`, `i32`, or `i64` for 8-, 16-, or 32-bit words).
        type Difference: Copy + Ord + core::fmt::Debug + Into<i64>;

        /// Exact signed raw difference `self - other`.
        fn difference(self, other: Self) -> Self::Difference;
    }

    /// Sealed sample word with bounded raw-moment accumulators (see [module table](self)).
    pub c0nst trait MomentWord: [c0nst] SampleWord + [c0nst] crate::sealed::MomentWord {
        /// Sum accumulator for up to `2^MAX_COUNTER_BITS - 1` samples (signed or unsigned with `Self`).
        type Sum: Copy
            + Ord
            + core::fmt::Debug
            + Into<i128>
            + [c0nst] Accumulator
            + crate::sealed::IntegerName
            + [c0nst] crate::sealed::SumOps<Self::SquareSum, Self::Mean>;
        /// Unsigned sum-of-squares accumulator for up to `2^MAX_COUNTER_BITS - 1` samples.
        type SquareSum: Copy
            + Ord
            + core::fmt::Debug
            + Into<u128>
            + From<u64>
            + [c0nst] Accumulator
            + crate::sealed::IntegerName
            + [c0nst] crate::sealed::SquareSumOps;
        /// Exact mean ratio ([`SignedRatio`] or [`UnsignedRatio`]).
        type Mean: Copy + Eq + core::fmt::Debug;
        /// Widest counter bit width whose maximum sample count fits [`Self::Sum`] and [`Self::SquareSum`].
        const MAX_COUNTER_BITS: u32;
        /// Zero of [`Self::Sum`].
        const ZERO_SUM: Self::Sum;
        /// Zero of [`Self::SquareSum`].
        const ZERO_SQUARE_SUM: Self::SquareSum;

        /// Exact widening of one word into [`Self::Sum`].
        fn to_sum(self) -> Self::Sum;
    }

    /// Sealed signed sample word (`i8`, `i16`, `i32`, `FixedI8/16/32`) with bounded pair-product sums.
    pub c0nst trait SignedWord: [c0nst] MomentWord + [c0nst] crate::sealed::SignedWord {
        /// Signed product-sum accumulator for up to `2^MAX_PRODUCT_COUNTER_BITS - 1` pairs.
        type ProductSum: Copy
            + Ord
            + core::fmt::Debug
            + Into<i128>
            + From<i64>
            + [c0nst] Accumulator
            + crate::sealed::IntegerName
            + [c0nst] crate::sealed::ProductSumOps;
        /// Widest counter bit width whose maximum pair count fits [`Self::ProductSum`].
        const MAX_PRODUCT_COUNTER_BITS: u32;
        /// Zero of [`Self::ProductSum`].
        const ZERO_PRODUCT_SUM: Self::ProductSum;
    }

    /// Sealed sample word supporting linear and power-of-two histograms.
    pub c0nst trait HistogramWord: [c0nst] SampleWord + [c0nst] crate::sealed::HistogramWord {
        /// Full-resolution base-2 cell count: `2 * BITS` signed, `BITS` unsigned (raw `0` and `1` share cell `0`).
        const POWER_OF_TWO_CELLS: usize;

        /// Canonical base-2 cell index on raw `r = self.to_i64()`: signed `BITS - 1 - floor(log2(|r|))`
        /// (`r < 0`), `BITS` (`0`), `BITS + 1 + floor(log2(r))` (`r > 0`); unsigned `floor(log2(max(r, 1)))`.
        fn power_of_two_cell(self) -> usize;
        /// Inclusive bounds of a canonical power-of-two cell, or `None` past the last cell.
        fn power_of_two_cell_bounds(cell: usize) -> Option<crate::histogram::HistogramBounds<Self>>;
    }

    /// Sealed sample word for windowed profiles (`N <= 2^L =`
    /// [`MAX_PROVEN_BASIC_SAMPLES`](crate::windowed::MAX_PROVEN_BASIC_SAMPLES)):
    ///
    /// | Window quantity | Bits needed | 8- and 16-bit words | 32-bit words |
    /// |---|---|---|---|
    /// | centered sample `N * x - sum(x)` ([`Self::Centered`]) | [`window_centered_bits`]: `BITS + L + 1`, signed | `i32` | `i64` |
    /// | sum of squares, energy, variance numerator ([`MomentWord::SquareSum`]) | [`window_wide_bits`] `- 1`, unsigned | `u64` | `u128` |
    /// | centered product sum | [`window_wide_bits`]: `2 * BITS + 3 * L + 1`, signed | `i64` | `i128` |
    /// | sum `sum(x)`, accumulated in `i64` | `BITS + L + 1`, signed | `i64` | `i64` |
    /// | absolute successive difference sum | `BITS + L`, unsigned | `u64` | `u64` |
    pub c0nst trait WindowWord:
        [c0nst] MomentWord + [c0nst] HistogramWord + [c0nst] crate::sealed::WindowWord
    {
        /// Signed centered-sample workspace element (`N * x - sum(x)`: `i32` for 8/16-bit, `i64` for 32-bit).
        type Centered: [c0nst] crate::sealed::WindowLane<Unsigned = Self::SquareSum>;
    }
}

const WINDOW_LOG2: u32 = crate::windowed::MAX_PROVEN_BASIC_SAMPLES.ilog2();
const _: () = assert!(crate::windowed::MAX_PROVEN_BASIC_SAMPLES == 1 << WINDOW_LOG2);

/// Signed bit width (`bits + L + 1`) holding `N * x - sum(x)` for `N <= 2^L = MAX_PROVEN_BASIC_SAMPLES`
/// `bits`-bit words (`|sum_y (x - y)| < N * 2^bits <= 2^(bits + L)`).
pub const fn window_centered_bits(bits: u32) -> u32 {
    bits.saturating_add(WINDOW_LOG2).saturating_add(1)
}

/// Signed bit width (`2 * bits + 3 * L + 1`) holding any `N <= 2^L` centered product sum
/// (`window_wide_bits(bits) - 1` unsigned bits hold centered energy, `sum(x^2)`, and `N * sum(x^2)`).
pub const fn window_wide_bits(bits: u32) -> u32 {
    bits.saturating_mul(2)
        .saturating_add(WINDOW_LOG2.saturating_mul(3))
        .saturating_add(1)
}

macro_rules! window_word {
    ($centered:ty: $($word:ty),*) => {$(
        const _: () = assert!(
            <$centered as crate::sealed::WindowLane>::BITS
                >= window_centered_bits(<$word as SampleWord>::BITS)
        );
        const _: () = assert!(
            <$centered as crate::sealed::WindowLane>::WIDE_BITS
                >= window_wide_bits(<$word as SampleWord>::BITS)
        );
        const _: () = assert!(
            <$centered as crate::sealed::WindowLane>::UNSIGNED_BITS
                >= window_wide_bits(<$word as SampleWord>::BITS) - 1
        );
        const _: () = assert!(
            i64::BITS >= crate::windowed::shape::shape_sum_bits(<$word as SampleWord>::BITS)
        );
        const _: () = assert!(
            <$centered as crate::sealed::WindowLane>::WIDE_BITS
                >= crate::windowed::shape::shape_cube_sum_bits(<$word as SampleWord>::BITS)
        );
        c0nst::c0nst! {
            c0nst impl crate::sealed::WindowWord for $word {}
            c0nst impl WindowWord for $word {
                type Centered = $centered;
            }
        }
    )*};
}

window_word!(i32: i8, i16, u8, u16);
window_word!(i64: i32, u32);

macro_rules! fixed_window_word {
    ($($fixed:ident: $bits:ty, $leq:ident);*) => {$(
        c0nst::c0nst! {
            c0nst impl<Frac: const_fixed::types::extra::$leq> crate::sealed::WindowWord
                for const_fixed::$fixed<Frac>
            {
            }
            c0nst impl<Frac: const_fixed::types::extra::$leq> WindowWord
                for const_fixed::$fixed<Frac>
            {
                type Centered = <$bits as WindowWord>::Centered;
            }
        }
    )*};
}

fixed_window_word!(
    FixedI8: i8, LeEqU8;
    FixedI16: i16, LeEqU16;
    FixedI32: i32, LeEqU32;
    FixedU8: u8, LeEqU8;
    FixedU16: u16, LeEqU16;
    FixedU32: u32, LeEqU32
);

macro_rules! window_lane {
    (
        $(#[$correlation_attribute:meta])*
        $centered:ty,
        $wide:ty,
        $unsigned:ty,
        $ratio:path,
        $proven_ratio:path,
        |$sample:ident| $sample_square:expr,
        |$index:ident, $weighted:ident| $weighted_sample:expr,
        |$count:ident, $centered_sample:ident, $window_sum:ident| $centered_value:expr,
        |$sum:ident, $difference:ident| $add_cube:expr
    ) => {
        c0nst::c0nst! {
            c0nst impl crate::sealed::WindowLane for $centered {
                type Wide = $wide;
                type Unsigned = $unsigned;
                const ZERO: Self = 0;
                const ZERO_WIDE: $wide = 0;
                const ZERO_UNSIGNED: $unsigned = 0;
                const BITS: u32 = <$centered>::BITS;
                const WIDE_BITS: u32 = <$wide>::BITS;
                const UNSIGNED_BITS: u32 = <$unsigned>::BITS;

                #[inline(always)]
                fn from_i64(value: i64) -> Option<Self> {
                    if value >= (<$centered>::MIN as i64) && value <= (<$centered>::MAX as i64) {
                        Some(value as Self)
                    } else {
                        None
                    }
                }

                #[inline(always)]
                fn sample_square($sample: i64) -> $unsigned {
                    $sample_square
                }

                #[inline(always)]
                fn weighted_sample($index: u32, $weighted: i64) -> i64 {
                    $weighted_sample
                }

                #[inline(always)]
                fn centered_sample(
                    $count: u32,
                    $centered_sample: i64,
                    $window_sum: i64,
                    _: crate::sealed::Internal,
                ) -> Self {
                    $centered_value
                }

                #[inline(always)]
                fn square(self) -> $unsigned {
                    let wide = self as $wide;
                    (wide * wide) as $unsigned
                }

                #[inline(always)]
                fn product(self, other: Self) -> $wide {
                    (self as $wide) * (other as $wide)
                }

                #[inline(always)]
                fn add_wide(left: $wide, right: $wide) -> Option<$wide> {
                    left.checked_add(right)
                }

                #[inline(always)]
                fn wrapping_add_wide(left: $wide, right: $wide) -> $wide {
                    left.wrapping_add(right)
                }

                #[inline(always)]
                fn fits_wide(value: $unsigned) -> bool {
                    // On AVR, keep >64-bit sums on the checked path to avoid duplicating wide arithmetic.
                    !(cfg!(target_arch = "avr") && <$wide>::BITS > 64)
                        && value <= <$wide>::MAX as $unsigned
                }

                #[inline(always)]
                fn add_unsigned(left: $unsigned, right: $unsigned) -> Option<$unsigned> {
                    left.checked_add(right)
                }

                #[inline(always)]
                fn wrapping_add_unsigned(left: $unsigned, right: $unsigned) -> $unsigned {
                    left.wrapping_add(right)
                }

                #[inline(always)]
                fn add_cube($sum: $wide, $difference: i64) -> $wide {
                    $add_cube
                }

                #[inline(always)]
                #[allow(clippy::question_mark)]
                fn variance_numerator(
                    count: u32,
                    squares: $unsigned,
                    sum: i64,
                ) -> Option<$unsigned> {
                    let magnitude = sum.unsigned_abs() as $unsigned;
                    let Some(scaled_squares) = (count as $unsigned).checked_mul(squares) else {
                        return None;
                    };
                    let Some(sum_squared) = magnitude.checked_mul(magnitude) else {
                        return None;
                    };
                    scaled_squares.checked_sub(sum_squared)
                }

                #[inline(always)]
                fn proven_variance_numerator(
                    count: u32,
                    squares: $unsigned,
                    sum: i64,
                    _: crate::sealed::Internal,
                ) -> $unsigned {
                    // For `count <= 256`, `count * squares` and `|sum|^2` fit `$unsigned`
                    // (`< 2^48` for 8/16-bit, `< 2^80` for 32-bit).
                    let magnitude = sum.unsigned_abs() as $unsigned;
                    (count as $unsigned)
                        .wrapping_mul(squares)
                        .saturating_sub(magnitude.wrapping_mul(magnitude))
                }

                #[inline(always)]
                fn is_zero_unsigned(value: $unsigned) -> bool {
                    value == 0
                }

                #[inline(always)]
                fn scale_unsigned(
                    value: $unsigned,
                    factor: u32,
                    _: crate::sealed::Internal,
                ) -> $unsigned {
                    value.wrapping_mul(factor as $unsigned)
                }

                $(#[$correlation_attribute])*
                fn correlation(
                    centered: &[Self],
                    len: usize,
                    lag: usize,
                    energy: crate::sealed::CenteredEnergy<$unsigned>,
                ) -> Result<i32, crate::Error> {
                    crate::windowed::centered_correlation(centered, len, lag, energy)
                }

                #[inline(always)]
                fn ratio_to_q30(
                    numerator: $wide,
                    denominator: $unsigned,
                ) -> Result<i32, crate::Error> {
                    $ratio(numerator, denominator)
                }

                #[inline(always)]
                fn proven_ratio_to_q30(
                    numerator: $wide,
                    denominator: $unsigned,
                    _: crate::sealed::Internal,
                ) -> i32 {
                    $proven_ratio(numerator, denominator)
                }
            }
        }
    };
}

// Words of at most 16 bits: `|sample| <= 2^16`, so its square fits `i64`.
window_lane!(
    #[inline(never)]
    i32,
    i64,
    u64,
    crate::arithmetic::ratio_to_q30,
    crate::arithmetic::proven_ratio_to_q30,
    // `|sample| <= 2^16 - 1`, so its square fits `u32` without a 64-bit multiply.
    |sample| {
        let magnitude = sample.unsigned_abs() as u32;
        (magnitude * magnitude) as u64
    },
    // `index < 256` and `|sample| < 2^16`: `|index * sample| < 2^24`.
    |index, sample| ((index as i32) * (sample as i32)) as i64,
    // `count <= 256`, `|sample| < 2^16`, and `|sum| < 2^24`: `count * sample - sum` fits `±2^25`.
    |count, sample, sum| (count as i32) * (sample as i32) - (sum as i32),
    // `|difference| < 2^16`: `difference^3 < 2^48`, and `<= 255` cubes stay below `2^56`.
    |sum, difference| sum + (difference * difference) * difference
);
// 32-bit words: `|sample| < 2^32`, so the square of its magnitude fits `u64`.
window_lane!(
    i64,
    i128,
    u128,
    crate::arithmetic::ratio_to_q30_wide,
    crate::arithmetic::proven_ratio_to_q30_wide,
    |sample| {
        let magnitude = sample.unsigned_abs();
        (magnitude * magnitude) as u128
    },
    // `index < 256` and `|sample| < 2^32`: `|index * sample| < 2^40`.
    |index, sample| (index as i64) * sample,
    // `count <= 256`, `|sample| < 2^32`, and `|sum| < 2^40`: `count * sample - sum` fits `±2^41`.
    |count, sample, sum| (count as i64) * sample - sum,
    |sum, difference| {
        // `|difference| < 2^32`: `magnitude^2` fits `u64`, and `<= 255` cubes stay below `2^104`.
        let magnitude = difference.unsigned_abs();
        let cube = (((magnitude * magnitude) as u128) * (magnitude as u128)) as i128;
        sum + if difference < 0 { -cube } else { cube }
    }
);

/// Signed bit width (`bits + counter_bits`) holding the sum of `2^counter_bits - 1` signed
/// `bits`-bit words (`|sum| < 2^(bits + counter_bits - 1)`).
pub const fn sum_bits(bits: u32, counter_bits: u32) -> u32 {
    bits.saturating_add(counter_bits)
}

/// Unsigned bit width (`2 * bits - 2 + counter_bits`) holding the sum of `2^counter_bits - 1`
/// squared signed `bits`-bit words (`x^2 <= MIN^2 = 2^(2 * bits - 2)`).
pub const fn square_sum_bits(bits: u32, counter_bits: u32) -> u32 {
    bits.saturating_mul(2)
        .saturating_sub(2)
        .saturating_add(counter_bits)
}

/// Unsigned bit width (`bits + counter_bits`) holding the sum of `2^counter_bits - 1` unsigned
/// `bits`-bit words.
pub const fn unsigned_sum_bits(bits: u32, counter_bits: u32) -> u32 {
    bits.saturating_add(counter_bits)
}

/// Unsigned bit width (`2 * bits + counter_bits`) holding the sum of `2^counter_bits - 1` squared
/// unsigned `bits`-bit words.
pub const fn unsigned_square_sum_bits(bits: u32, counter_bits: u32) -> u32 {
    bits.saturating_mul(2).saturating_add(counter_bits)
}

/// Signed bit width (`2 * bits - 1 + counter_bits`) holding the sum of `2^counter_bits - 1`
/// products of signed `bits`-bit words (`|x * y| <= MIN^2 = 2^(2 * bits - 2)`).
pub const fn product_sum_bits(bits: u32, counter_bits: u32) -> u32 {
    bits.saturating_mul(2)
        .saturating_sub(1)
        .saturating_add(counter_bits)
}

const fn max_counter_bits(
    first_type_bits: u32,
    first_bits: u32,
    second_type_bits: u32,
    second_bits: u32,
) -> u32 {
    let first = first_type_bits.saturating_sub(first_bits);
    let second = second_type_bits.saturating_sub(second_bits);
    if first < second { first } else { second }
}

const fn i64_q_headroom_bits(bits: u32) -> u32 {
    63 - bits
}

macro_rules! integer_name {
    ($($type:ty),* $(,)?) => {$(
        impl crate::sealed::IntegerName for $type {
            const NAME: &'static str = stringify!($type);
        }
    )*};
}

integer_name!(i64, i128, u64, u128);

macro_rules! sum_ops {
    ($($sum:ty => $mean:ident: $($square:ty),*);* $(;)?) => {$($(
        c0nst::c0nst! {
            c0nst impl crate::sealed::SumOps<$square, $mean> for $sum {
                const MEAN_REPRESENTATION: crate::metadata::Representation =
                    crate::metadata::Representation::$mean;

                #[inline(always)]
                fn square(self, _: crate::sealed::Internal) -> $square {
                    (self * self) as $square
                }

                #[inline(always)]
                fn to_i128(self) -> i128 {
                    self as i128
                }

                #[inline(always)]
                fn magnitude(self) -> u128 {
                    sum_magnitude!($mean, self)
                }

                #[inline(always)]
                fn mean(self, samples: NonZeroU32) -> $mean {
                    sum_mean!($mean, self, samples)
                }

                #[inline(always)]
                fn from_window_sum(sum: i64) -> Option<Self> {
                    from_window_sum!($mean, sum)
                }

                #[inline(always)]
                fn from_proven_window_sum(sum: i64, _: crate::sealed::Internal) -> Self {
                    sum as Self
                }
            }
        }
    )*)*};
}

macro_rules! sum_magnitude {
    (SignedRatio, $sum:expr) => {
        $sum.unsigned_abs() as u128
    };
    (UnsignedRatio, $sum:expr) => {
        $sum as u128
    };
}

macro_rules! sum_mean {
    (SignedRatio, $sum:expr, $samples:expr) => {
        SignedRatio {
            numerator: $sum,
            denominator: $samples,
        }
    };
    (UnsignedRatio, $sum:expr, $samples:expr) => {
        UnsignedRatio {
            numerator: $sum,
            denominator: crate::arithmetic::widen_count($samples),
        }
    };
}

macro_rules! from_window_sum {
    (SignedRatio, $sum:expr) => {
        Some($sum)
    };
    (UnsignedRatio, $sum:expr) => {
        if $sum >= 0 { Some($sum as u64) } else { None }
    };
}

sum_ops!(i64 => SignedRatio: u64, u128; u64 => UnsignedRatio: u64, u128);

c0nst::c0nst! {
    c0nst impl crate::sealed::SquareSumOps for u64 {
        #[inline(always)]
        fn to_u128(self) -> u128 {
            self as u128
        }

        #[inline(always)]
        fn scaled(self, samples: NonZeroU32) -> Option<u128> {
            // Below `2^96`, so the product is exact.
            Some((samples.get() as u128) * (self as u128))
        }
    }

    c0nst impl crate::sealed::SquareSumOps for u128 {
        #[inline(always)]
        fn to_u128(self) -> u128 {
            self
        }

        #[inline(always)]
        fn scaled(self, samples: NonZeroU32) -> Option<u128> {
            (samples.get() as u128).checked_mul(self)
        }
    }

    c0nst impl crate::sealed::ProductSumOps for i64 {
        #[inline(always)]
        fn from_i64(product: i64) -> Self {
            product
        }

        #[inline(always)]
        fn to_i128(self) -> i128 {
            self as i128
        }
    }

    c0nst impl crate::sealed::ProductSumOps for i128 {
        #[inline(always)]
        fn from_i64(product: i64) -> Self {
            product as i128
        }

        #[inline(always)]
        fn to_i128(self) -> i128 {
            self
        }
    }
}

macro_rules! sample_word {
    (
        $word:ty, $width:ident, $difference:ty, $sum:ty, $square_sum:ty, $mean:ty,
        $sum_bits_fn:ident, $square_sum_bits_fn:ident
    ) => {
        const _: () = assert!(<$difference>::BITS > <$word>::BITS);
        const _: () = assert!(<$sum>::BITS >= $sum_bits_fn(<$word>::BITS, u32::BITS));
        const _: () = assert!(<$square_sum>::BITS >= $square_sum_bits_fn(<$word>::BITS, u32::BITS));

        c0nst::c0nst! {
            c0nst impl crate::sealed::SampleValue for $word {
                const REPRESENTATION: crate::metadata::Representation =
                    crate::metadata::Representation::$width;

                #[inline(always)]
                fn above(self, threshold: Self) -> bool {
                    self > threshold
                }

                #[inline(always)]
                fn at_or_above(self, threshold: Self) -> bool {
                    self >= threshold
                }
            }

            c0nst impl crate::sealed::SampleWord for $word {
                const RAW_MIN: i64 = <$word>::MIN as i64;
                const RAW_MAX: i64 = <$word>::MAX as i64;
                const FIXED_POINT: bool = false;

                #[inline(always)]
                fn from_raw_i64(raw: i64, _: crate::sealed::Internal) -> Self {
                    // Caller invariant `RAW_MIN <= raw <= RAW_MAX` makes narrowing lossless.
                    raw as $word
                }

                #[inline(always)]
                fn absolute_difference(self, other: Self) -> u64 {
                    self.abs_diff(other) as u64
                }
            }

            c0nst impl crate::sealed::MomentWord for $word {}

            c0nst impl SampleValue for $word {
                const NAME: &'static str = stringify!($word);
                const MIN: Self = <$word>::MIN;
                const MAX: Self = <$word>::MAX;
                const ZERO: Self = 0;
            }

            c0nst impl SampleWord for $word {
                const BITS: u32 = <$word>::BITS;
                const I64_Q_HEADROOM_BITS: u32 = i64_q_headroom_bits(<$word>::BITS);
                const FRACTIONAL_BITS: u32 = 0;

                #[inline(always)]
                fn to_i64(self) -> i64 {
                    self as i64
                }

                #[inline(always)]
                fn try_from_i64(value: i64) -> Option<Self> {
                    if value >= (<$word>::MIN as i64) && value <= (<$word>::MAX as i64) {
                        Some(value as Self)
                    } else {
                        None
                    }
                }

                type Difference = $difference;

                #[inline(always)]
                fn difference(self, other: Self) -> $difference {
                    // Both operands fit `Difference`, and so does their difference.
                    (self as $difference) - (other as $difference)
                }
            }

            c0nst impl MomentWord for $word {
                type Sum = $sum;
                type SquareSum = $square_sum;
                type Mean = $mean;
                const MAX_COUNTER_BITS: u32 = max_counter_bits(
                    <$sum>::BITS,
                    $sum_bits_fn(<$word>::BITS, 0),
                    <$square_sum>::BITS,
                    $square_sum_bits_fn(<$word>::BITS, 0),
                );
                const ZERO_SUM: $sum = 0;
                const ZERO_SQUARE_SUM: $square_sum = 0;

                #[inline(always)]
                fn to_sum(self) -> $sum {
                    self as $sum
                }
            }
        }
    };
}

const fn power_of_two_cells(bits: u32) -> usize {
    2 * bits as usize
}

const fn unsigned_power_of_two_cells(bits: u32) -> usize {
    bits as usize
}

macro_rules! signed_histogram_word {
    ($word:ty, $difference:ty) => {
        const _: () = assert!(power_of_two_cells(<$word>::BITS).is_power_of_two());

        c0nst::c0nst! {
            c0nst impl crate::sealed::HistogramWord for $word {
                const POWER_OF_TWO_PARTITION: crate::sealed::PowerOfTwoPartition =
                    crate::sealed::PowerOfTwoPartition::Signed;

                #[inline(always)]
                fn offset_from(self, lower: Self, _: crate::sealed::Internal) -> u64 {
                    // Both operands fit `$difference`, and so does their difference, which is
                    // non-negative under the caller's `self >= lower`.
                    ((self as $difference) - (lower as $difference)) as u64
                }

                #[inline(always)]
                fn span_values(
                    lower: Self,
                    upper: Self,
                    _: crate::sealed::Internal,
                ) -> NonZeroU64 {
                    // `lower <= upper`, so the span is in `1..=2^BITS` and `NonZeroU64::MIN` is
                    // unreachable.
                    let raw = ((upper as $difference) - (lower as $difference) + 1) as u64;
                    match NonZeroU64::new(raw) {
                        Some(span) => span,
                        None => NonZeroU64::MIN,
                    }
                }
            }

            c0nst impl HistogramWord for $word {
                const POWER_OF_TWO_CELLS: usize = power_of_two_cells(<$word>::BITS);

                #[inline(always)]
                fn power_of_two_cell(self) -> usize {
                    const BITS: u32 = <$word>::BITS;
                    if self == 0 {
                        return BITS as usize;
                    }
                    let magnitude = (self as $difference).unsigned_abs();
                    let exponent = (<$difference>::BITS - 1) - magnitude.leading_zeros();
                    if self < 0 {
                        (BITS - 1 - exponent) as usize
                    } else {
                        (BITS + 1 + exponent) as usize
                    }
                }

                fn power_of_two_cell_bounds(
                    cell: usize,
                ) -> Option<crate::histogram::HistogramBounds<Self>> {
                    const BITS: u32 = <$word>::BITS;
                    if cell < BITS as usize {
                        let exponent = BITS - 1 - (cell as u32);
                        let minimum: $difference = 1 << exponent;
                        let maximum: $difference = if exponent == BITS - 1 {
                            1 << exponent
                        } else {
                            (1 << (exponent + 1)) - 1
                        };
                        return Some(crate::histogram::HistogramBounds::from_ordered(
                            (-maximum) as Self,
                            (-minimum) as Self,
                        ));
                    }
                    if cell == BITS as usize {
                        return Some(crate::histogram::HistogramBounds::from_ordered(0, 0));
                    }
                    if cell < (2 * BITS) as usize {
                        let exponent = (cell as u32) - BITS - 1;
                        let lower: $difference = 1 << exponent;
                        let upper: $difference = (1 << (exponent + 1)) - 1;
                        return Some(crate::histogram::HistogramBounds::from_ordered(
                            lower as Self,
                            upper as Self,
                        ));
                    }
                    None
                }
            }
        }
    };
}

macro_rules! unsigned_histogram_word {
    ($word:ty) => {
        const _: () = assert!(unsigned_power_of_two_cells(<$word>::BITS).is_power_of_two());

        c0nst::c0nst! {
            c0nst impl crate::sealed::HistogramWord for $word {
                const POWER_OF_TWO_PARTITION: crate::sealed::PowerOfTwoPartition =
                    crate::sealed::PowerOfTwoPartition::Unsigned;

                #[inline(always)]
                fn offset_from(self, lower: Self, _: crate::sealed::Internal) -> u64 {
                    // Non-negative under the caller's `self >= lower`, and below `2^BITS`.
                    (self as u64) - (lower as u64)
                }

                #[inline(always)]
                fn span_values(
                    lower: Self,
                    upper: Self,
                    _: crate::sealed::Internal,
                ) -> NonZeroU64 {
                    // `lower <= upper`, so the span is in `1..=2^BITS <= 2^32` and
                    // `NonZeroU64::MIN` is unreachable.
                    let raw = (upper as u64) - (lower as u64) + 1;
                    match NonZeroU64::new(raw) {
                        Some(span) => span,
                        None => NonZeroU64::MIN,
                    }
                }
            }

            c0nst impl HistogramWord for $word {
                const POWER_OF_TWO_CELLS: usize = unsigned_power_of_two_cells(<$word>::BITS);

                #[inline(always)]
                fn power_of_two_cell(self) -> usize {
                    // `self | 1` puts zero in the cell of one; the exponent is below `BITS`.
                    (<$word>::BITS - 1 - (self | 1).leading_zeros()) as usize
                }

                fn power_of_two_cell_bounds(
                    cell: usize,
                ) -> Option<crate::histogram::HistogramBounds<Self>> {
                    if cell == 0 {
                        return Some(crate::histogram::HistogramBounds::from_ordered(0, 1));
                    }
                    if cell < <$word>::BITS as usize {
                        let lower: u64 = 1 << cell;
                        let upper: u64 = (1 << (cell + 1)) - 1;
                        return Some(crate::histogram::HistogramBounds::from_ordered(
                            lower as Self,
                            upper as Self,
                        ));
                    }
                    None
                }
            }
        }
    };
}

sample_word!(
    i8,
    I8,
    i16,
    i64,
    u64,
    SignedRatio,
    sum_bits,
    square_sum_bits
);
sample_word!(
    i16,
    I16,
    i32,
    i64,
    u64,
    SignedRatio,
    sum_bits,
    square_sum_bits
);
sample_word!(
    i32,
    I32,
    i64,
    i64,
    u128,
    SignedRatio,
    sum_bits,
    square_sum_bits
);
sample_word!(
    u8,
    U8,
    i16,
    u64,
    u64,
    UnsignedRatio,
    unsigned_sum_bits,
    unsigned_square_sum_bits
);
sample_word!(
    u16,
    U16,
    i32,
    u64,
    u64,
    UnsignedRatio,
    unsigned_sum_bits,
    unsigned_square_sum_bits
);
sample_word!(
    u32,
    U32,
    i64,
    u64,
    u128,
    UnsignedRatio,
    unsigned_sum_bits,
    unsigned_square_sum_bits
);

signed_histogram_word!(i8, i16);
signed_histogram_word!(i16, i32);
signed_histogram_word!(i32, i64);
unsigned_histogram_word!(u8);
unsigned_histogram_word!(u16);
unsigned_histogram_word!(u32);

macro_rules! reciprocal_word {
    ($($word:ty),+ => $reciprocal:ty, $bin:ident) => {$(
        c0nst::c0nst! {
            c0nst impl crate::sealed::ReciprocalWord for $word {
                type Reciprocal = $reciprocal;

                #[inline(always)]
                fn reciprocal_from_u64(m: u64, _: crate::sealed::Internal) -> $reciprocal {
                    m as $reciprocal
                }

                #[inline(always)]
                fn reciprocal_bin(offset: u64, m: $reciprocal, _: crate::sealed::Internal) -> usize {
                    $bin(offset, m)
                }
            }
        }
    )+};
}

reciprocal_word!(i8, u8 => u16, reciprocal_bin_16);
reciprocal_word!(i16, u16 => u32, reciprocal_bin_32);
reciprocal_word!(i32, u32 => u64, reciprocal_bin_64);

// Splits `m = hi * 2^BITS + lo` so `(offset * m) >> (2 * BITS)` uses two `BITS x BITS -> 2 * BITS`
// widening multiplies without overflow (`offset * hi <= (2^BITS - 1)^2` and `(offset * lo) >> BITS < 2^BITS`).
#[inline(always)]
const fn reciprocal_bin_16(offset: u64, m: u16) -> usize {
    let offset = offset as u8 as u16;
    ((offset * (m >> 8) + ((offset * (m & 0xFF)) >> 8)) >> 8) as usize
}

#[inline(always)]
const fn reciprocal_bin_32(offset: u64, m: u32) -> usize {
    let offset = offset as u16 as u32;
    ((offset * (m >> 16) + ((offset * (m & 0xFFFF)) >> 16)) >> 16) as usize
}

#[cfg(not(krabilorean_narrow_multiply))]
#[inline(always)]
const fn reciprocal_bin_64(offset: u64, m: u64) -> usize {
    let offset = offset as u32 as u64;
    ((offset * (m >> 32) + ((offset * (m & 0xFFFF_FFFF)) >> 32)) >> 32) as usize
}

#[cfg(krabilorean_narrow_multiply)]
#[inline(always)]
const fn reciprocal_bin_64(offset: u64, m: u64) -> usize {
    reciprocal_bin_64_limbs(offset, m)
}

// Column-wise 16x16->32 multiply-high for cores without a 32x32->64 multiply instruction.
#[cfg(any(krabilorean_narrow_multiply, test))]
#[inline(always)]
const fn reciprocal_bin_64_limbs(offset: u64, m: u64) -> usize {
    const fn product(a: u64, b: u64) -> u64 {
        (a as u16 as u32 * b as u16 as u32) as u64
    }
    let (o0, o1) = (offset, offset >> 16);
    let (m0, m1, m2, m3) = (m, m >> 16, m >> 32, m >> 48);
    let mut sum = product(o0, m0) >> 16;
    sum = (sum + product(o0, m1) + product(o1, m0)) >> 16;
    sum = (sum + product(o0, m2) + product(o1, m1)) >> 16;
    sum = (sum + product(o0, m3) + product(o1, m2)) >> 16;
    (sum + product(o1, m3)) as usize
}

macro_rules! fixed_reciprocal_word {
    ($($fixed:ident($bits:ty, $leq:ident)),+ $(,)?) => {$(
        c0nst::c0nst! {
            c0nst impl<Frac: const_fixed::types::extra::$leq> crate::sealed::ReciprocalWord
                for const_fixed::$fixed<Frac>
            {
                type Reciprocal = <$bits as crate::sealed::ReciprocalWord>::Reciprocal;

                #[inline(always)]
                fn reciprocal_from_u64(m: u64, internal: crate::sealed::Internal) -> Self::Reciprocal {
                    <$bits as crate::sealed::ReciprocalWord>::reciprocal_from_u64(m, internal)
                }

                #[inline(always)]
                fn reciprocal_bin(
                    offset: u64,
                    m: Self::Reciprocal,
                    internal: crate::sealed::Internal,
                ) -> usize {
                    <$bits as crate::sealed::ReciprocalWord>::reciprocal_bin(offset, m, internal)
                }
            }
        }
    )+};
}

fixed_reciprocal_word!(
    FixedI8(i8, LeEqU8),
    FixedI16(i16, LeEqU16),
    FixedI32(i32, LeEqU32),
    FixedU8(u8, LeEqU8),
    FixedU16(u16, LeEqU16),
    FixedU32(u32, LeEqU32),
);

macro_rules! fixed_sample_word {
    ($fixed:ident, $bits:ty, $leq:ident, $rep:ident, $prefix:literal, [$($frac:literal)*]) => {
        c0nst::c0nst! {
            c0nst impl<Frac: const_fixed::types::extra::$leq> crate::sealed::SampleValue
                for const_fixed::$fixed<Frac>
            {
                const REPRESENTATION: crate::metadata::Representation =
                    crate::metadata::Representation::$rep {
                        fractional_bits: <Frac as const_fixed::types::extra::Unsigned>::U32,
                    };

                #[inline(always)]
                fn above(self, threshold: Self) -> bool {
                    self.to_bits() > threshold.to_bits()
                }

                #[inline(always)]
                fn at_or_above(self, threshold: Self) -> bool {
                    self.to_bits() >= threshold.to_bits()
                }
            }

            c0nst impl<Frac: const_fixed::types::extra::$leq> crate::sealed::SampleWord
                for const_fixed::$fixed<Frac>
            {
                const RAW_MIN: i64 = <$bits as crate::sealed::SampleWord>::RAW_MIN;
                const RAW_MAX: i64 = <$bits as crate::sealed::SampleWord>::RAW_MAX;
                const FIXED_POINT: bool = true;

                #[inline(always)]
                fn from_raw_i64(raw: i64, internal: crate::sealed::Internal) -> Self {
                    Self::from_bits(<$bits as crate::sealed::SampleWord>::from_raw_i64(
                        raw, internal,
                    ))
                }

                #[inline(always)]
                fn absolute_difference(self, other: Self) -> u64 {
                    <$bits as crate::sealed::SampleWord>::absolute_difference(
                        self.to_bits(),
                        other.to_bits(),
                    )
                }
            }

            c0nst impl<Frac: const_fixed::types::extra::$leq> crate::sealed::MomentWord
                for const_fixed::$fixed<Frac>
            {
            }

            c0nst impl<Frac: const_fixed::types::extra::$leq> SampleValue
                for const_fixed::$fixed<Frac>
            {
                const NAME: &'static str = {
                    const NAMES: &[&str] = &[$(concat!($prefix, $frac)),*];
                    // Compile-time indexing: `Frac <= BITS` by its bound, and `NAMES` has `BITS + 1`
                    // entries.
                    NAMES[<Frac as const_fixed::types::extra::Unsigned>::USIZE]
                };
                const MIN: Self = Self::from_bits(<$bits>::MIN);
                const MAX: Self = Self::from_bits(<$bits>::MAX);
                const ZERO: Self = Self::from_bits(0);
            }

            c0nst impl<Frac: const_fixed::types::extra::$leq> SampleWord
                for const_fixed::$fixed<Frac>
            {
                const BITS: u32 = <$bits>::BITS;
                const I64_Q_HEADROOM_BITS: u32 = i64_q_headroom_bits(<$bits>::BITS);
                const FRACTIONAL_BITS: u32 = <Frac as const_fixed::types::extra::Unsigned>::U32;

                #[inline(always)]
                fn to_i64(self) -> i64 {
                    self.to_bits() as i64
                }

                #[inline(always)]
                fn try_from_i64(value: i64) -> Option<Self> {
                    match <$bits as SampleWord>::try_from_i64(value) {
                        Some(bits) => Some(Self::from_bits(bits)),
                        None => None,
                    }
                }

                type Difference = <$bits as SampleWord>::Difference;

                #[inline(always)]
                fn difference(self, other: Self) -> Self::Difference {
                    <$bits as SampleWord>::difference(self.to_bits(), other.to_bits())
                }
            }

            c0nst impl<Frac: const_fixed::types::extra::$leq> MomentWord
                for const_fixed::$fixed<Frac>
            {
                type Sum = <$bits as MomentWord>::Sum;
                type SquareSum = <$bits as MomentWord>::SquareSum;
                type Mean = <$bits as MomentWord>::Mean;
                const MAX_COUNTER_BITS: u32 = <$bits as MomentWord>::MAX_COUNTER_BITS;
                const ZERO_SUM: Self::Sum = <$bits as MomentWord>::ZERO_SUM;
                const ZERO_SQUARE_SUM: Self::SquareSum = <$bits as MomentWord>::ZERO_SQUARE_SUM;

                #[inline(always)]
                fn to_sum(self) -> Self::Sum {
                    <$bits as MomentWord>::to_sum(self.to_bits())
                }
            }

            c0nst impl<Frac: const_fixed::types::extra::$leq> crate::sealed::HistogramWord
                for const_fixed::$fixed<Frac>
            {
                const POWER_OF_TWO_PARTITION: crate::sealed::PowerOfTwoPartition =
                    <$bits as crate::sealed::HistogramWord>::POWER_OF_TWO_PARTITION;

                #[inline(always)]
                fn offset_from(self, lower: Self, internal: crate::sealed::Internal) -> u64 {
                    <$bits as crate::sealed::HistogramWord>::offset_from(
                        self.to_bits(),
                        lower.to_bits(),
                        internal,
                    )
                }

                #[inline(always)]
                fn span_values(
                    lower: Self,
                    upper: Self,
                    internal: crate::sealed::Internal,
                ) -> NonZeroU64 {
                    <$bits as crate::sealed::HistogramWord>::span_values(
                        lower.to_bits(),
                        upper.to_bits(),
                        internal,
                    )
                }
            }

            c0nst impl<Frac: const_fixed::types::extra::$leq> HistogramWord
                for const_fixed::$fixed<Frac>
            {
                const POWER_OF_TWO_CELLS: usize = <$bits as HistogramWord>::POWER_OF_TWO_CELLS;

                #[inline(always)]
                fn power_of_two_cell(self) -> usize {
                    <$bits as HistogramWord>::power_of_two_cell(self.to_bits())
                }

                fn power_of_two_cell_bounds(
                    cell: usize,
                ) -> Option<crate::histogram::HistogramBounds<Self>> {
                    match <$bits as HistogramWord>::power_of_two_cell_bounds(cell) {
                        Some(bounds) => Some(crate::histogram::HistogramBounds::from_ordered(
                            Self::from_bits(bounds.lower()),
                            Self::from_bits(bounds.upper()),
                        )),
                        None => None,
                    }
                }
            }
        }
    };
}

fixed_sample_word!(FixedI8, i8, LeEqU8, SignedQ, "i8q", [0 1 2 3 4 5 6 7 8]);
fixed_sample_word!(
    FixedI16,
    i16,
    LeEqU16,
    SignedQ,
    "i16q",
    [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16]
);
fixed_sample_word!(
    FixedI32,
    i32,
    LeEqU32,
    SignedQ,
    "i32q",
    [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32]
);
fixed_sample_word!(FixedU8, u8, LeEqU8, UnsignedQ, "u8q", [0 1 2 3 4 5 6 7 8]);
fixed_sample_word!(
    FixedU16,
    u16,
    LeEqU16,
    UnsignedQ,
    "u16q",
    [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16]
);
fixed_sample_word!(
    FixedU32,
    u32,
    LeEqU32,
    UnsignedQ,
    "u32q",
    [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32]
);

macro_rules! signed_word {
    ($word:ty => $product_sum:ty) => {
        const _: () = assert!(<$product_sum>::BITS >= product_sum_bits(<$word>::BITS, u32::BITS));

        c0nst::c0nst! {
            c0nst impl crate::sealed::SignedWord for $word {}

            c0nst impl SignedWord for $word {
                type ProductSum = $product_sum;
                const MAX_PRODUCT_COUNTER_BITS: u32 =
                    (<$product_sum>::BITS).saturating_sub(product_sum_bits(<$word>::BITS, 0));
                const ZERO_PRODUCT_SUM: $product_sum = 0;
            }
        }
    };
}

signed_word!(i8 => i64);
signed_word!(i16 => i64);
signed_word!(i32 => i128);

macro_rules! fixed_signed_word {
    ($($fixed:ident($bits:ty, $leq:ident)),+ $(,)?) => {$(
        c0nst::c0nst! {
            c0nst impl<Frac: const_fixed::types::extra::$leq> crate::sealed::SignedWord
                for const_fixed::$fixed<Frac>
            {
            }

            c0nst impl<Frac: const_fixed::types::extra::$leq> SignedWord
                for const_fixed::$fixed<Frac>
            {
                type ProductSum = <$bits as SignedWord>::ProductSum;
                const MAX_PRODUCT_COUNTER_BITS: u32 = <$bits as SignedWord>::MAX_PRODUCT_COUNTER_BITS;
                const ZERO_PRODUCT_SUM: Self::ProductSum = <$bits as SignedWord>::ZERO_PRODUCT_SUM;
            }
        }
    )+};
}

fixed_signed_word!(
    FixedI8(i8, LeEqU8),
    FixedI16(i16, LeEqU16),
    FixedI32(i32, LeEqU32),
);

#[cfg(test)]
mod tests {
    use super::{HistogramWord, MomentWord, SampleValue, SampleWord, SignedWord};

    trait Range {
        const LO: i128;
        const HI: i128;
    }

    macro_rules! range {
        ($($t:ty),*) => {$(
            impl Range for $t {
                const LO: i128 = <$t>::MIN as i128;
                const HI: i128 = <$t>::MAX as i128;
            }
        )*};
    }
    range!(i8, i16, i32, i64, i128, u8, u16, u32);

    trait UnsignedMax {
        const HI: u128;
    }

    impl UnsignedMax for u64 {
        const HI: u128 = u64::MAX as u128;
    }

    impl UnsignedMax for u128 {
        const HI: u128 = u128::MAX;
    }

    fn check_signed_moment_bounds<S>()
    where
        S: MomentWord + Range,
        S::Sum: Range,
        S::SquareSum: UnsignedMax,
    {
        let (min, max) = (S::LO, S::HI);
        assert_eq!(S::BITS, (max - min + 1).ilog2());
        assert!(S::MAX_COUNTER_BITS >= 32 && S::MAX_COUNTER_BITS < 64);
        let square = (min * min).unsigned_abs();
        let sums_hold = |n: u128| {
            let signed = i128::try_from(n).ok();
            signed
                .and_then(|n| min.checked_mul(n))
                .is_some_and(|sum| S::Sum::LO <= sum)
                && signed
                    .and_then(|n| max.checked_mul(n))
                    .is_some_and(|sum| sum <= S::Sum::HI)
                && square
                    .checked_mul(n)
                    .is_some_and(|total| total <= S::SquareSum::HI)
        };
        let largest = |bits: u32| (1_u128 << bits) - 1;
        assert!(sums_hold(largest(S::MAX_COUNTER_BITS)));
        assert!(!sums_hold(largest(S::MAX_COUNTER_BITS + 1)));
        assert_eq!(S::MIN.to_sum().into(), min);
        assert_eq!(S::MAX.to_sum().into(), max);
    }

    fn check_unsigned_moment_bounds<S>()
    where
        S: MomentWord + Range,
        S::Sum: UnsignedMax,
        S::SquareSum: UnsignedMax,
        S::Difference: Range,
    {
        let max = S::HI.unsigned_abs();
        assert_eq!(S::LO, 0);
        assert_eq!(max + 1, 1_u128 << S::BITS);
        assert!(S::MAX_COUNTER_BITS >= 32 && S::MAX_COUNTER_BITS < 64);
        let sums_hold = |n: u128| {
            max.checked_mul(n).is_some_and(|sum| sum <= S::Sum::HI)
                && (max * max)
                    .checked_mul(n)
                    .is_some_and(|total| total <= S::SquareSum::HI)
        };
        let largest = |bits: u32| (1_u128 << bits) - 1;
        assert!(sums_hold(largest(S::MAX_COUNTER_BITS)));
        assert!(!sums_hold(largest(S::MAX_COUNTER_BITS + 1)));
        assert!(S::Difference::LO <= -S::HI && S::HI <= S::Difference::HI);
        assert_eq!(S::MIN.to_sum().into(), 0);
        assert_eq!(S::MAX.to_sum().into(), S::HI);
    }

    #[test]
    fn moment_associated_types_hold_their_bounds_at_the_extremes() {
        check_signed_moment_bounds::<i8>();
        check_signed_moment_bounds::<i16>();
        check_signed_moment_bounds::<i32>();
        check_unsigned_moment_bounds::<u8>();
        check_unsigned_moment_bounds::<u16>();
        check_unsigned_moment_bounds::<u32>();

        assert_eq!(
            [
                <i8 as MomentWord>::MAX_COUNTER_BITS,
                <i16 as MomentWord>::MAX_COUNTER_BITS,
                <i32 as MomentWord>::MAX_COUNTER_BITS,
                <u8 as MomentWord>::MAX_COUNTER_BITS,
                <u16 as MomentWord>::MAX_COUNTER_BITS,
                <u32 as MomentWord>::MAX_COUNTER_BITS,
            ],
            [50, 34, 32, 48, 32, 32]
        );
        assert_eq!(super::max_counter_bits(64, 32, 128, 62), 32);
        assert_eq!(super::max_counter_bits(64, 16, 64, 30), 34);

        fn same<T>(_: T, _: T) {}
        same::<<i8 as MomentWord>::Sum>(0, 0_i64);
        same::<<i16 as MomentWord>::Sum>(0, 0_i64);
        same::<<i32 as MomentWord>::Sum>(0, 0_i64);
        same::<<i8 as MomentWord>::SquareSum>(0, 0_u64);
        same::<<i16 as MomentWord>::SquareSum>(0, 0_u64);
        same::<<i32 as MomentWord>::SquareSum>(0, 0_u128);
        same::<<u8 as MomentWord>::Sum>(0, 0_u64);
        same::<<u16 as MomentWord>::Sum>(0, 0_u64);
        same::<<u32 as MomentWord>::Sum>(0, 0_u64);
        same::<<u8 as MomentWord>::SquareSum>(0, 0_u64);
        same::<<u16 as MomentWord>::SquareSum>(0, 0_u64);
        same::<<u32 as MomentWord>::SquareSum>(0, 0_u128);
        assert_eq!(super::sum_bits(16, 32), 48);
        assert_eq!(super::square_sum_bits(16, 32), 62);
        assert_eq!(super::unsigned_sum_bits(16, 32), 48);
        assert_eq!(super::unsigned_square_sum_bits(16, 32), 64);
        assert_eq!(super::unsigned_square_sum_bits(32, 32), 96);
    }

    #[test]
    fn extremes_match_the_primitive_types() {
        assert_eq!(
            (<i8 as SampleValue>::MIN, <i8 as SampleValue>::MAX),
            (i8::MIN, i8::MAX)
        );
        assert_eq!(
            (<i16 as SampleValue>::MIN, <i16 as SampleValue>::MAX),
            (i16::MIN, i16::MAX)
        );
        assert_eq!(
            (<i32 as SampleValue>::MIN, <i32 as SampleValue>::MAX),
            (i32::MIN, i32::MAX)
        );
        assert_eq!(
            (<u8 as SampleValue>::MIN, <u8 as SampleValue>::MAX),
            (u8::MIN, u8::MAX)
        );
        assert_eq!(
            (<u16 as SampleValue>::MIN, <u16 as SampleValue>::MAX),
            (u16::MIN, u16::MAX)
        );
        assert_eq!(
            (<u32 as SampleValue>::MIN, <u32 as SampleValue>::MAX),
            (u32::MIN, u32::MAX)
        );
    }

    /// The headroom is the largest `F` for which the widest Q-format difference fits `i64`.
    fn check_headroom<S: SampleWord>(min: i128, max: i128) {
        let f = S::I64_Q_HEADROOM_BITS;
        assert_eq!(f, super::i64_q_headroom_bits(S::BITS));
        let widest = |bits: u32| (max - min) << bits;
        assert!(widest(f) <= i128::from(i64::MAX));
        assert!(widest(f + 1) > i128::from(i64::MAX));
        // A single Q-format sample fits as well.
        assert!(min << f >= i128::from(i64::MIN) && max << f <= i128::from(i64::MAX));
    }

    #[test]
    fn i64_q_headroom_is_tight() {
        check_headroom::<i8>(i8::MIN.into(), i8::MAX.into());
        check_headroom::<i16>(i16::MIN.into(), i16::MAX.into());
        check_headroom::<i32>(i32::MIN.into(), i32::MAX.into());
        assert_eq!(
            (
                <i8 as SampleWord>::I64_Q_HEADROOM_BITS,
                <i16 as SampleWord>::I64_Q_HEADROOM_BITS,
                <i32 as SampleWord>::I64_Q_HEADROOM_BITS,
            ),
            (55, 47, 31)
        );
    }

    #[test]
    fn unsigned_q_headroom_is_tight() {
        check_headroom::<u8>(0, u8::MAX.into());
        check_headroom::<u16>(0, u16::MAX.into());
        check_headroom::<u32>(0, u32::MAX.into());
        assert_eq!(
            (
                <u8 as SampleWord>::I64_Q_HEADROOM_BITS,
                <u16 as SampleWord>::I64_Q_HEADROOM_BITS,
                <u32 as SampleWord>::I64_Q_HEADROOM_BITS,
            ),
            (55, 47, 31)
        );
    }

    fn check_word_conversions_and_differences<S: HistogramWord + MomentWord>(
        expected_name: &str,
        expected_fractional_bits: u32,
        lo: i64,
        hi: i64,
    ) {
        assert_eq!(S::NAME, expected_name);
        assert_eq!(S::FRACTIONAL_BITS, expected_fractional_bits);
        assert_eq!(S::MIN.to_i64(), lo);
        assert_eq!(S::MAX.to_i64(), hi);
        assert_eq!(S::ZERO.to_i64(), 0);
        assert_eq!(S::MIN.to_sum().into(), i128::from(lo));
        assert_eq!(S::MAX.to_sum().into(), i128::from(hi));
        assert_eq!(S::try_from_i64(lo), Some(S::MIN));
        assert_eq!(S::try_from_i64(hi), Some(S::MAX));
        assert_eq!(S::try_from_i64(lo - 1), None);
        assert_eq!(S::try_from_i64(hi + 1), None);

        assert!(S::MAX.above(S::MIN));
        assert!(!S::MIN.above(S::MIN));
        assert!(S::MIN.at_or_above(S::MIN));
        assert!(!S::MIN.at_or_above(S::MAX));

        assert_eq!(S::MAX.difference(S::MIN).into(), hi - lo);
        assert_eq!(S::MIN.difference(S::MAX).into(), lo - hi);
        assert_eq!(S::MIN.difference(S::MIN).into(), 0);
        assert_eq!(S::MAX.absolute_difference(S::MIN), (hi - lo) as u64);
        assert_eq!(S::MIN.absolute_difference(S::MAX), (hi - lo) as u64);

        let internal = crate::sealed::Internal::new();
        assert_eq!(S::MAX.offset_from(S::MIN, internal), (hi - lo) as u64);
        assert_eq!(S::MIN.offset_from(S::MIN, internal), 0);
        assert_eq!(
            S::span_values(S::MIN, S::MAX, internal).get(),
            1_u64 << S::BITS
        );
        assert_eq!(S::span_values(S::MAX, S::MAX, internal).get(), 1);

        assert!(S::POWER_OF_TWO_CELLS.is_power_of_two());
        assert_eq!(S::power_of_two_cell_bounds(S::POWER_OF_TWO_CELLS), None);
        let mut next = lo;
        for cell in 0..S::POWER_OF_TWO_CELLS {
            let bounds = S::power_of_two_cell_bounds(cell).expect("cell in range");
            let (first, last) = (bounds.lower(), bounds.upper());
            assert_eq!(first.to_i64(), next, "cell {cell}");
            assert!(first <= last);
            assert_eq!(first.power_of_two_cell(), cell);
            assert_eq!(last.power_of_two_cell(), cell);
            next = last.to_i64() + 1;
        }
        assert_eq!(next, hi + 1);
    }

    #[test]
    fn conversions_and_differences_hold_at_every_word() {
        use const_fixed::types::extra::{U4, U8, U12, U15, U16, U24};
        use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};

        check_word_conversions_and_differences::<i8>("i8", 0, i8::MIN.into(), i8::MAX.into());
        check_word_conversions_and_differences::<i16>("i16", 0, i16::MIN.into(), i16::MAX.into());
        check_word_conversions_and_differences::<i32>("i32", 0, i32::MIN.into(), i32::MAX.into());
        check_word_conversions_and_differences::<u8>("u8", 0, 0, u8::MAX.into());
        check_word_conversions_and_differences::<u16>("u16", 0, 0, u16::MAX.into());
        check_word_conversions_and_differences::<u32>("u32", 0, 0, u32::MAX.into());
        check_word_conversions_and_differences::<FixedI8<U4>>(
            "i8q4",
            4,
            i8::MIN.into(),
            i8::MAX.into(),
        );
        check_word_conversions_and_differences::<FixedI16<U15>>(
            "i16q15",
            15,
            i16::MIN.into(),
            i16::MAX.into(),
        );
        check_word_conversions_and_differences::<FixedI32<U16>>(
            "i32q16",
            16,
            i32::MIN.into(),
            i32::MAX.into(),
        );
        check_word_conversions_and_differences::<FixedU8<U8>>("u8q8", 8, 0, u8::MAX.into());
        check_word_conversions_and_differences::<FixedU16<U12>>("u16q12", 12, 0, u16::MAX.into());
        check_word_conversions_and_differences::<FixedU32<U24>>("u32q24", 24, 0, u32::MAX.into());
        assert_eq!(0_i16.power_of_two_cell(), 16);
        assert_eq!(0_u16.power_of_two_cell(), 0);
        assert_eq!(super::power_of_two_cells(16), 32);
        assert_eq!(super::unsigned_power_of_two_cells(16), 16);
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_word_operations_are_const_evaluable_on_nightly() {
        const WIDE: i64 = <i16 as SampleWord>::to_i64(-12);
        const NARROW: Option<i16> = <i16 as SampleWord>::try_from_i64(WIDE);
        const DIFF: i32 = <i16 as SampleWord>::difference(10, -12);
        const SUM: i64 = <i16 as MomentWord>::to_sum(-12);
        const CELL: usize = <i16 as HistogramWord>::power_of_two_cell(-12);
        const BOUNDS: Option<crate::histogram::HistogramBounds<i16>> =
            <i16 as HistogramWord>::power_of_two_cell_bounds(CELL);
        assert_eq!(WIDE, -12);
        assert_eq!(NARROW, Some(-12));
        assert_eq!(DIFF, 22);
        assert_eq!(SUM, -12);
        assert_eq!(BOUNDS, crate::histogram::HistogramBounds::new(-15, -8).ok());
    }

    #[test]
    fn narrow_lane_products_match_i64_at_extreme_words() {
        use crate::rolling::MAX_PROVEN_ROLLING_SAMPLES;
        use crate::sealed::{Internal, WindowLane};
        let max = MAX_PROVEN_ROLLING_SAMPLES as i64;
        for sample in [
            i64::from(i8::MIN),
            i64::from(u8::MAX),
            i64::from(i16::MIN),
            i64::from(i16::MAX),
            i64::from(u16::MAX),
            0,
            -1,
        ] {
            assert_eq!(
                <i32 as WindowLane>::sample_square(sample),
                (sample * sample) as u64
            );
            for index in [0, 1, max - 1] {
                assert_eq!(
                    <i32 as WindowLane>::weighted_sample(index as u32, sample),
                    index * sample
                );
            }
            for count in [1, max] {
                for sum in [count * i64::from(i16::MIN), 0, count * i64::from(u16::MAX)] {
                    assert_eq!(
                        i64::from(<i32 as WindowLane>::centered_sample(
                            count as u32,
                            sample,
                            sum,
                            Internal::new()
                        )),
                        count * sample - sum
                    );
                }
            }
        }
        assert_eq!(
            <i64 as WindowLane>::weighted_sample(255, i64::from(u32::MAX)),
            255 * i64::from(u32::MAX)
        );
        assert_eq!(
            <i64 as WindowLane>::centered_sample(
                256,
                i64::from(i32::MIN),
                256 * i64::from(i32::MAX),
                Internal::new()
            ),
            256 * i64::from(i32::MIN) - 256 * i64::from(i32::MAX)
        );
    }

    #[test]
    fn window_bits_and_lanes_hold_at_the_extremes() {
        use crate::arithmetic::{SignedRatio, UnsignedRatio};
        use crate::sealed::{SquareSumOps, SumOps, WindowLane};

        assert_eq!(super::window_centered_bits(8), 17);
        assert_eq!(super::window_centered_bits(16), 25);
        assert_eq!(super::window_centered_bits(32), 41);
        assert_eq!(super::window_wide_bits(8), 41);
        assert_eq!(super::window_wide_bits(16), 57);
        assert_eq!(super::window_wide_bits(32), 89);

        assert_eq!(
            <i32 as WindowLane>::from_i64(i64::from(i32::MIN)),
            Some(i32::MIN)
        );
        assert_eq!(
            <i32 as WindowLane>::from_i64(i64::from(i32::MAX)),
            Some(i32::MAX)
        );
        assert_eq!(<i32 as WindowLane>::from_i64(i64::from(i32::MIN) - 1), None);
        assert_eq!(<i32 as WindowLane>::from_i64(i64::from(i32::MAX) + 1), None);
        assert_eq!(<i64 as WindowLane>::from_i64(i64::MIN), Some(i64::MIN));
        assert_eq!(<i64 as WindowLane>::from_i64(i64::MAX), Some(i64::MAX));

        assert_eq!(
            <i64 as SumOps<u64, SignedRatio>>::from_window_sum(-7),
            Some(-7)
        );
        assert_eq!(
            <u64 as SumOps<u64, UnsignedRatio>>::from_window_sum(7),
            Some(7)
        );
        assert_eq!(
            <u64 as SumOps<u64, UnsignedRatio>>::from_window_sum(-1),
            None
        );
        assert_eq!(SquareSumOps::to_u128(42_u64), 42_u128);
        assert_eq!(SquareSumOps::to_u128(42_u128), 42_u128);
        assert_eq!(<i64 as SumOps<u64, SignedRatio>>::to_i128(-42), -42_i128);
        assert_eq!(<u64 as SumOps<u64, UnsignedRatio>>::to_i128(42), 42_i128);
        assert_eq!(<i64 as crate::sealed::ProductSumOps>::from_i64(-9), -9_i64);
        assert_eq!(crate::sealed::ProductSumOps::to_i128(-9_i64), -9_i128);
        assert_eq!(
            <i128 as crate::sealed::ProductSumOps>::from_i64(-9),
            -9_i128
        );
        assert_eq!(crate::sealed::ProductSumOps::to_i128(-9_i128), -9_i128);
        assert_eq!(super::product_sum_bits(8, 32), 47);
        assert_eq!(super::product_sum_bits(16, 32), 63);
        assert_eq!(super::product_sum_bits(32, 32), 95);
        assert_eq!(<i8 as super::SignedWord>::MAX_PRODUCT_COUNTER_BITS, 49);
        assert_eq!(<i16 as super::SignedWord>::MAX_PRODUCT_COUNTER_BITS, 33);
        assert_eq!(<i32 as super::SignedWord>::MAX_PRODUCT_COUNTER_BITS, 65);
        assert_eq!(
            <const_fixed::FixedI16<const_fixed::types::extra::U8> as super::SignedWord>::ZERO_PRODUCT_SUM,
            0
        );
        assert_eq!(<i32 as WindowLane>::add_cube(10, -3), -17);
        assert_eq!(<i64 as WindowLane>::add_cube(10, -3), -17);
        assert_eq!(<i64 as WindowLane>::add_cube(0, 1_i64 << 31), 1_i128 << 93);
    }

    #[test]
    fn limb_multiply_high_matches_u128() {
        let edges = [
            0_u64,
            1,
            2,
            0xFFFF,
            0x1_0000,
            0x1_0001,
            0xFFFF_FFFF,
            0x1_0000_0000,
            0xFFFF_0000_FFFF,
            0x8000_0000_0000_0000,
            u64::MAX - 1,
            u64::MAX,
        ];
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut values = [0_u64; 64];
        for value in &mut values {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *value = state;
        }
        for &m in edges.iter().chain(values.iter()) {
            for &offset in edges.iter().chain(values.iter()) {
                let offset = offset & 0xFFFF_FFFF;
                let expected = ((u128::from(offset) * u128::from(m)) >> 64) as usize;
                assert_eq!(
                    super::reciprocal_bin_64_limbs(offset, m),
                    expected,
                    "{offset} {m}"
                );
                assert_eq!(
                    super::reciprocal_bin_64(offset, m),
                    expected,
                    "{offset} {m}"
                );
            }
        }
    }

    fn check_product_bounds<S>()
    where
        S: SignedWord + Range,
        S::ProductSum: Range,
    {
        let (min, max) = (S::LO, S::HI);
        let products_hold = |bits: u32| {
            let n = i128::try_from((1_u128 << bits) - 1).ok();
            n.and_then(|n| (min * max).checked_mul(n))
                .is_some_and(|sum| S::ProductSum::LO <= sum)
                && n.and_then(|n| (min * min).checked_mul(n))
                    .is_some_and(|sum| sum <= S::ProductSum::HI)
        };
        assert!(S::MAX_PRODUCT_COUNTER_BITS >= 32);
        assert!(products_hold(S::MAX_PRODUCT_COUNTER_BITS));
        assert!(!products_hold(S::MAX_PRODUCT_COUNTER_BITS + 1));
    }

    #[test]
    fn product_counter_bits_are_tight() {
        check_product_bounds::<i8>();
        check_product_bounds::<i16>();
        check_product_bounds::<i32>();
    }

    #[test]
    fn every_u8_value_has_its_doubling_search_cell() {
        for value in u8::MIN..=u8::MAX {
            let mut exponent = 0;
            while (1u32 << (exponent + 1)) <= u32::from(value) {
                exponent += 1;
            }
            assert_eq!(value.power_of_two_cell(), exponent, "{value}");
        }
    }

    fn abs_diff_matches<S: SignedWord + Into<i64>>(a: S, b: S) {
        let want = (i128::from(a.into()) - i128::from(b.into())).unsigned_abs();
        let got: u64 = crate::sealed::SampleWord::absolute_difference(a, b);
        assert_eq!(u128::from(got), want, "|{a:?} - {b:?}|");
    }

    #[test]
    fn abs_diff_is_exact_at_every_width() {
        for a in i8::MIN..=i8::MAX {
            for b in i8::MIN..=i8::MAX {
                abs_diff_matches(a, b);
            }
        }
        let edges16 = [i16::MIN, i16::MIN + 1, -1, 0, 1, i16::MAX - 1, i16::MAX];
        let edges32 = [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX];
        for a in edges16 {
            for b in edges16 {
                abs_diff_matches(a, b);
            }
        }
        for a in edges32 {
            for b in edges32 {
                abs_diff_matches(a, b);
            }
        }
        assert_eq!(
            crate::sealed::SampleWord::absolute_difference(i32::MIN, i32::MAX),
            u64::from(u32::MAX)
        );
        assert_eq!(
            crate::sealed::SampleWord::absolute_difference(i16::MAX, i16::MIN),
            u64::from(u16::MAX)
        );
    }

    fn cells_by_enumeration(min: i64, max: i64) -> usize {
        let mut negative = [false; 64];
        let mut positive = [false; 64];
        let mut zero = false;
        for value in min..=max {
            match value {
                0 => zero = true,
                v if v > 0 => positive[v.ilog2() as usize] = true,
                v => negative[v.unsigned_abs().ilog2() as usize] = true,
            }
        }
        usize::from(zero)
            + negative.iter().filter(|seen| **seen).count()
            + positive.iter().filter(|seen| **seen).count()
    }

    fn cells_by_octaves(min: i128, max: i128) -> usize {
        (min.unsigned_abs().ilog2() + 1 + max.unsigned_abs().ilog2() + 1 + 1) as usize
    }

    #[test]
    fn power_of_two_cells_match_the_partition() {
        assert_eq!(
            cells_by_enumeration(i8::MIN.into(), i8::MAX.into()),
            <i8 as HistogramWord>::POWER_OF_TWO_CELLS
        );
        assert_eq!(
            cells_by_enumeration(i16::MIN.into(), i16::MAX.into()),
            <i16 as HistogramWord>::POWER_OF_TWO_CELLS
        );
        assert_eq!(
            cells_by_octaves(i8::MIN.into(), i8::MAX.into()),
            cells_by_enumeration(i8::MIN.into(), i8::MAX.into())
        );
        assert_eq!(
            cells_by_octaves(i16::MIN.into(), i16::MAX.into()),
            cells_by_enumeration(i16::MIN.into(), i16::MAX.into())
        );
        assert_eq!(
            cells_by_octaves(i32::MIN.into(), i32::MAX.into()),
            <i32 as HistogramWord>::POWER_OF_TWO_CELLS
        );
        assert_eq!(<i16 as HistogramWord>::POWER_OF_TWO_CELLS, 32);
        assert_eq!(<i32 as HistogramWord>::POWER_OF_TWO_CELLS, 64);
    }

    #[test]
    fn word_owned_descriptor_fields_at_every_word() {
        use crate::metadata::{
            KRABILOREAN_LOG_HISTOGRAM_V2, KRABILOREAN_UNSIGNED_LOG_HISTOGRAM_V1, Provenance,
            Representation,
        };
        use crate::online;

        fn fields<S: HistogramWord + MomentWord>() -> (Representation, Representation, Provenance) {
            let minimum = online::minimum_descriptor::<S, u32>();
            assert_eq!(
                online::maximum_descriptor::<S, u32>().representation,
                minimum.representation
            );
            assert_eq!(
                online::extrema_descriptor::<S, u32>().representation,
                minimum.representation
            );
            (
                minimum.representation,
                online::raw_moments_descriptor::<S, u32>().representation,
                online::power_of_two_histogram_profile::<S, u32>().provenance,
            )
        }

        let signed = (Representation::SignedRatio, KRABILOREAN_LOG_HISTOGRAM_V2);
        let unsigned = (
            Representation::UnsignedRatio,
            KRABILOREAN_UNSIGNED_LOG_HISTOGRAM_V1,
        );
        for (word, representation, (mean, provenance)) in [
            (fields::<i8>(), Representation::I8, signed),
            (fields::<i16>(), Representation::I16, signed),
            (fields::<i32>(), Representation::I32, signed),
            (fields::<u8>(), Representation::U8, unsigned),
            (fields::<u16>(), Representation::U16, unsigned),
            (fields::<u32>(), Representation::U32, unsigned),
        ] {
            assert_eq!(word, (representation, mean, provenance));
        }
    }

    #[test]
    fn unit_and_shape_are_the_same_at_every_word() {
        use crate::arithmetic::NearestTiesAway;
        use crate::metadata::{FieldShape, FieldUnit};
        use crate::online::{self, EwMean, EwVariance};
        use crate::policy::Checked;

        fn units<S: HistogramWord + MomentWord>() -> [(FieldUnit, FieldShape); 12] {
            let mean = EwMean::<4, 8, NearestTiesAway, Checked, u32, S>::new();
            let variance = EwVariance::<4, 8, NearestTiesAway, Checked, u32, S>::new();
            [
                online::minimum_descriptor::<S, u32>(),
                online::maximum_descriptor::<S, u32>(),
                online::extrema_descriptor::<S, u32>(),
                online::raw_moments_descriptor::<S, u32>(),
                online::population_variance_descriptor::<S, u32>(),
                online::threshold_crossings_descriptor::<S, u32>(),
                online::threshold_runs_descriptor::<S, u32>(),
                online::successive_difference_descriptor::<S, u32>(),
                online::linear_histogram_profile::<S, u32>(),
                online::power_of_two_histogram_profile::<S, u32>(),
                mean.descriptor(),
                variance.descriptor(),
            ]
            .map(|descriptor| (descriptor.unit, *descriptor.shape))
        }

        let signed = units::<i16>();
        assert_eq!(units::<i8>(), signed);
        assert_eq!(units::<i32>(), signed);
        let mut unsigned = signed;
        unsigned[9].1 = FieldShape::Series {
            axis: "unsigned-logarithmic-bucket",
        };
        assert_eq!(units::<u8>(), unsigned);
        assert_eq!(units::<u16>(), unsigned);
        assert_eq!(units::<u32>(), unsigned);
    }

    #[test]
    fn composed_ids_are_pinned_at_every_word() {
        use crate::arithmetic::NearestTiesAway;
        use crate::online::{self, EwMean, EwVariance};
        use crate::policy::Checked;

        fn ids<S: HistogramWord + MomentWord>() -> [&'static str; 12] {
            let mean = EwMean::<4, 8, NearestTiesAway, Checked, u32, S>::new();
            let variance = EwVariance::<4, 8, NearestTiesAway, Checked, u32, S>::new();
            [
                online::minimum_descriptor::<S, u32>().id,
                online::maximum_descriptor::<S, u32>().id,
                online::extrema_descriptor::<S, u32>().id,
                online::raw_moments_descriptor::<S, u32>().id,
                online::population_variance_descriptor::<S, u32>().id,
                online::threshold_crossings_descriptor::<S, u32>().id,
                online::threshold_runs_descriptor::<S, u32>().id,
                online::successive_difference_descriptor::<S, u32>().id,
                online::linear_histogram_profile::<S, u32>().id,
                online::power_of_two_histogram_profile::<S, u32>().id,
                mean.descriptor().id,
                variance.descriptor().id,
            ]
        }

        assert_eq!(
            ids::<i8>(),
            [
                "org.krabilorean/online/minimum/i8-u32/v1",
                "org.krabilorean/online/maximum/i8-u32/v1",
                "org.krabilorean/online/extrema/i8-u32/v1",
                "org.krabilorean/online/raw-moments/i8-u32-i64-u64/v1",
                "org.krabilorean/online/population-variance/i8-u32-u128-u64/v1",
                "org.krabilorean/online/threshold-crossings/inclusive-high-i8-u32/v2",
                "org.krabilorean/online/threshold-runs/strict-high-i8-u32/v2",
                "org.krabilorean/online/mean-absolute-successive-difference/i8-u32-u64/v2",
                "org.krabilorean/online/linear-histogram/inclusive-i8-u32/v1",
                "org.krabilorean/online/power-of-two-histogram/signed-i8-u32/v2",
                "org.krabilorean/online/ew-mean/i8-u32-q/v1",
                "org.krabilorean/online/ew-variance/west-i8-u32-q/v1",
            ]
        );
        assert_eq!(
            ids::<i16>(),
            [
                "org.krabilorean/online/minimum/i16-u32/v1",
                "org.krabilorean/online/maximum/i16-u32/v1",
                "org.krabilorean/online/extrema/i16-u32/v1",
                "org.krabilorean/online/raw-moments/i16-u32-i64-u64/v1",
                "org.krabilorean/online/population-variance/i16-u32-u128-u64/v1",
                "org.krabilorean/online/threshold-crossings/inclusive-high-i16-u32/v2",
                "org.krabilorean/online/threshold-runs/strict-high-i16-u32/v2",
                "org.krabilorean/online/mean-absolute-successive-difference/i16-u32-u64/v2",
                "org.krabilorean/online/linear-histogram/inclusive-i16-u32/v1",
                "org.krabilorean/online/power-of-two-histogram/signed-i16-u32/v2",
                "org.krabilorean/online/ew-mean/i16-u32-q/v1",
                "org.krabilorean/online/ew-variance/west-i16-u32-q/v1",
            ]
        );
        assert_eq!(
            ids::<i32>(),
            [
                "org.krabilorean/online/minimum/i32-u32/v1",
                "org.krabilorean/online/maximum/i32-u32/v1",
                "org.krabilorean/online/extrema/i32-u32/v1",
                "org.krabilorean/online/raw-moments/i32-u32-i64-u128/v1",
                "org.krabilorean/online/population-variance/i32-u32-u128-u64/v1",
                "org.krabilorean/online/threshold-crossings/inclusive-high-i32-u32/v2",
                "org.krabilorean/online/threshold-runs/strict-high-i32-u32/v2",
                "org.krabilorean/online/mean-absolute-successive-difference/i32-u32-u64/v2",
                "org.krabilorean/online/linear-histogram/inclusive-i32-u32/v1",
                "org.krabilorean/online/power-of-two-histogram/signed-i32-u32/v2",
                "org.krabilorean/online/ew-mean/i32-u32-q/v1",
                "org.krabilorean/online/ew-variance/west-i32-u32-q/v1",
            ]
        );
        assert_eq!(
            ids::<u8>(),
            [
                "org.krabilorean/online/minimum/u8-u32/v1",
                "org.krabilorean/online/maximum/u8-u32/v1",
                "org.krabilorean/online/extrema/u8-u32/v1",
                "org.krabilorean/online/raw-moments/u8-u32-u64-u64/v1",
                "org.krabilorean/online/population-variance/u8-u32-u128-u64/v1",
                "org.krabilorean/online/threshold-crossings/inclusive-high-u8-u32/v2",
                "org.krabilorean/online/threshold-runs/strict-high-u8-u32/v2",
                "org.krabilorean/online/mean-absolute-successive-difference/u8-u32-u64/v2",
                "org.krabilorean/online/linear-histogram/inclusive-u8-u32/v1",
                "org.krabilorean/online/unsigned-power-of-two-histogram/u8-u32/v1",
                "org.krabilorean/online/ew-mean/u8-u32-q/v1",
                "org.krabilorean/online/ew-variance/west-u8-u32-q/v1",
            ]
        );
        assert_eq!(
            ids::<u16>(),
            [
                "org.krabilorean/online/minimum/u16-u32/v1",
                "org.krabilorean/online/maximum/u16-u32/v1",
                "org.krabilorean/online/extrema/u16-u32/v1",
                "org.krabilorean/online/raw-moments/u16-u32-u64-u64/v1",
                "org.krabilorean/online/population-variance/u16-u32-u128-u64/v1",
                "org.krabilorean/online/threshold-crossings/inclusive-high-u16-u32/v2",
                "org.krabilorean/online/threshold-runs/strict-high-u16-u32/v2",
                "org.krabilorean/online/mean-absolute-successive-difference/u16-u32-u64/v2",
                "org.krabilorean/online/linear-histogram/inclusive-u16-u32/v1",
                "org.krabilorean/online/unsigned-power-of-two-histogram/u16-u32/v1",
                "org.krabilorean/online/ew-mean/u16-u32-q/v1",
                "org.krabilorean/online/ew-variance/west-u16-u32-q/v1",
            ]
        );
        assert_eq!(
            ids::<u32>(),
            [
                "org.krabilorean/online/minimum/u32-u32/v1",
                "org.krabilorean/online/maximum/u32-u32/v1",
                "org.krabilorean/online/extrema/u32-u32/v1",
                "org.krabilorean/online/raw-moments/u32-u32-u64-u128/v1",
                "org.krabilorean/online/population-variance/u32-u32-u128-u64/v1",
                "org.krabilorean/online/threshold-crossings/inclusive-high-u32-u32/v2",
                "org.krabilorean/online/threshold-runs/strict-high-u32-u32/v2",
                "org.krabilorean/online/mean-absolute-successive-difference/u32-u32-u64/v2",
                "org.krabilorean/online/linear-histogram/inclusive-u32-u32/v1",
                "org.krabilorean/online/unsigned-power-of-two-histogram/u32-u32/v1",
                "org.krabilorean/online/ew-mean/u32-u32-q/v1",
                "org.krabilorean/online/ew-variance/west-u32-u32-q/v1",
            ]
        );
    }
}
