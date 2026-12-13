//! Explicit integer representations and rounding behavior.

use core::num::{NonZeroU32, NonZeroU64, NonZeroU128};

use const_num_traits::{BitIndex, BitIndexOps, Positive};

use crate::Error;

mod wide;

pub(crate) use wide::bounded_quotient;
pub use wide::{I256, U256};

/// Exact signed `numerator / denominator` ratio.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SignedRatio<N = i64> {
    /// Ratio numerator.
    pub numerator: N,
    /// Strictly positive ratio denominator.
    pub denominator: NonZeroU32,
}

const _: () =
    assert!(core::mem::size_of::<Option<SignedRatio>>() == core::mem::size_of::<SignedRatio>());

/// Exact unsigned `numerator / denominator` ratio (see [`UnsignedWideRatio`] for `N = u128`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnsignedRatio<N = u64> {
    /// Ratio numerator.
    pub numerator: N,
    /// Strictly positive ratio denominator.
    pub denominator: NonZeroU64,
}

const _: () =
    assert!(core::mem::size_of::<Option<UnsignedRatio>>() == core::mem::size_of::<UnsignedRatio>());

/// An exact unsigned ratio with a `u128` numerator, for complete cumulative variance headroom.
pub type UnsignedWideRatio = UnsignedRatio<u128>;

/// `count` as a `NonZeroU64`: what `NonZeroU64::from` returns, but callable in a `const fn`.
pub(crate) const fn widen_count(count: NonZeroU32) -> NonZeroU64 {
    NonZeroU64::MIN.saturating_add((count.get() - 1) as u64)
}

/// [`widen_count`] from `u64` to `u128`, for a [`divide_u128`] denominator.
pub(crate) const fn widen_divisor(divisor: NonZeroU64) -> NonZeroU128 {
    NonZeroU128::MIN.saturating_add((divisor.get() - 1) as u128)
}

c0nst::c0nst! {
    /// Static policy for division by a power of two.
    pub c0nst trait RoundingPolicy: [c0nst] crate::sealed::RoundingPolicy + Copy {
        /// Divides by `2^shift` according to the selected rounding rule.
        /// Infallible, as every `i64` divided by a power of two below `2^64` rounds to an `i64`.
        fn divide_power_of_two(value: i64, shift: BitIndex<i64>) -> i64;
        /// Wide (`i128`) counterpart of [`Self::divide_power_of_two`] (`shift < 128`, infallible).
        fn divide_power_of_two_i128(value: i128, shift: BitIndex<i128>) -> i128;
    }
}

/// A shift a constructor accepts, as a bit index of `i64`.
///
/// Evaluated in `const`: an invalid format panics at compile time when its update is instantiated.
pub(crate) const fn accepted_shift_i64(validated: Result<(), Error>, shift: u32) -> BitIndex<i64> {
    match (validated, BitIndex::<i64>::new(shift)) {
        (Ok(()), Some(shift)) => shift,
        _ => panic!("the constructor rejects this format"),
    }
}

/// [`accepted_shift_i64`] for the `i128` updates.
pub(crate) const fn accepted_shift_i128(
    validated: Result<(), Error>,
    shift: u32,
) -> BitIndex<i128> {
    match (validated, BitIndex::<i128>::new(shift)) {
        (Ok(()), Some(shift)) => shift,
        _ => panic!("the constructor rejects this format"),
    }
}

/// Round to the nearest integer, resolving exact ties away from zero.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NearestTiesAway;

c0nst::c0nst! {
    c0nst impl crate::sealed::RoundingPolicy for NearestTiesAway {}

    c0nst impl RoundingPolicy for NearestTiesAway {
        #[inline]
        fn divide_power_of_two(value: i64, shift: BitIndex<i64>) -> i64 {
            value.shr_round(shift)
        }

        #[inline]
        fn divide_power_of_two_i128(value: i128, shift: BitIndex<i128>) -> i128 {
            value.shr_round(shift)
        }
    }
}

/// `numerator / denominator` rounded to the nearest integer, ties away from zero.
#[allow(dead_code)]
#[inline(always)]
pub(crate) const fn divide_nearest_i128(numerator: i128, denominator: Positive<i128>) -> i128 {
    let magnitude = nearest_magnitude(numerator, denominator);
    if numerator.is_negative() {
        // At most `2^127`, which negates to `i128::MIN`.
        0_i128.wrapping_sub_unsigned(magnitude)
    } else {
        magnitude as i128
    }
}

/// The magnitude of [`divide_nearest_i128`]: `|numerator| / denominator` rounded half up.
#[allow(dead_code)]
#[inline(always)]
const fn nearest_magnitude(numerator: i128, denominator: Positive<i128>) -> u128 {
    let divisor = NonZeroU128::MIN.saturating_add(denominator.get().unsigned_abs() - 1);
    let (quotient, remainder) = divide_u128(numerator.unsigned_abs(), divisor);
    // `remainder < divisor`, so rounding up requires `remainder >= 1` (`divisor >= 2`, `quotient <= 2^126`).
    quotient + (remainder >= divisor.get() - remainder) as u128
}

/// [`divide_nearest_i128`] narrowed to `i64`, or `None` when out of range.
#[allow(dead_code)]
#[inline(always)]
pub(crate) const fn divide_nearest_i128_to_i64(
    numerator: i128,
    denominator: Positive<i128>,
) -> Option<i64> {
    let magnitude = nearest_magnitude(numerator, denominator);
    let negative = numerator.is_negative();
    // Avoid `i64::try_from(i128)`: AVR miscompiles `i128` constant-add carry (llvm#240185).
    if magnitude > i64::MAX as u128 + negative as u128 {
        return None;
    }
    let narrow = magnitude as u64;
    Some(if negative {
        0_i64.wrapping_sub_unsigned(narrow)
    } else {
        narrow as i64
    })
}

/// [`divide_nearest_i128_to_i64`] narrowed to `i32`.
#[allow(dead_code)]
#[inline(always)]
pub(crate) const fn divide_nearest_i128_to_i32(
    numerator: i128,
    denominator: Positive<i128>,
) -> Option<i32> {
    match divide_nearest_i128_to_i64(numerator, denominator) {
        Some(value) if value >= i32::MIN as i64 && value <= i32::MAX as i64 => Some(value as i32),
        _ => None,
    }
}

/// Exact left shift `value << shift` for `shift < 64`, or `None` on overflow or `shift >= 64`.
#[allow(dead_code)]
#[inline(always)]
pub(crate) const fn shl_exact_i128(value: i128, shift: u32) -> Option<i128> {
    if shift >= 64 {
        return None;
    }
    // Check high `i64` word only: AVR miscompiles `i128` constant-add carry (llvm#240185).
    let high = (value >> 64) as i64;
    let top = high >> (63 - shift);
    if top == 0 || top == -1 {
        Some(value << shift)
    } else {
        None
    }
}

/// Unsigned counterpart of [`shl_exact_i128`] for `shift < 64`.
#[allow(dead_code)]
#[inline(always)]
pub(crate) const fn shl_exact_u128(value: u128, shift: u32) -> Option<u128> {
    if shift >= 64 {
        return None;
    }
    let high = (value >> 64) as u64;
    if shift == 0 || high >> (64 - shift) == 0 {
        Some(value << shift)
    } else {
        None
    }
}

/// Quotient and remainder `(numerator / denominator, numerator % denominator)`.
#[inline(always)]
pub(crate) const fn divide_u128(numerator: u128, denominator: NonZeroU128) -> (u128, u128) {
    // Avoid `__udivti3` / `__umodti3` stack-divisor offset bug on `avr6` (llvm#240184).
    let mut operands = [numerator, denominator.get()];
    divide_u128_in_place(&mut operands);
    let [quotient, remainder] = operands;
    (quotient, remainder)
}

/// Checked truncating `(numerator / denominator, numerator % denominator)`.
#[allow(dead_code)]
#[inline(always)]
pub(crate) const fn checked_divide_i128(
    numerator: i128,
    denominator: i128,
) -> Option<(i128, i128)> {
    let Some(magnitude) = NonZeroU128::new(denominator.unsigned_abs()) else {
        return None;
    };
    let (quotient, remainder) = divide_u128(numerator.unsigned_abs(), magnitude);
    let quotient = if numerator.is_negative() != denominator.is_negative() {
        0_i128.wrapping_sub_unsigned(quotient)
    } else if quotient > i128::MAX as u128 {
        // Only `i128::MIN / -1` has a positive quotient of `2^127`.
        return None;
    } else {
        quotient as i128
    };
    // `|remainder| < |denominator| <= 2^127`, so it fits with either sign.
    let remainder = if numerator.is_negative() {
        0_i128.wrapping_sub_unsigned(remainder)
    } else {
        remainder as i128
    };
    Some((quotient, remainder))
}

/// Replaces `[numerator, denominator]` (`denominator != 0`) with `[quotient, remainder]`.
#[inline(never)]
const fn divide_u128_in_place(operands: &mut [u128; 2]) {
    let [numerator, denominator] = *operands;
    let numerator_high = (numerator >> 64) as u64;
    let numerator_low = numerator as u64;
    let denominator_high = (denominator >> 64) as u64;
    let denominator_low = denominator as u64;
    *operands = match NonZeroU64::new(denominator_high) {
        None => {
            // `divide_u128` passes a non-zero `u128`, so `denominator_low >= 1` when the high
            // word is zero.
            let divisor = NonZeroU64::MIN.saturating_add(denominator_low.saturating_sub(1));
            let quotient_high = numerator_high / divisor.get();
            let rest = numerator_high - quotient_high * divisor.get();
            let (quotient_low, remainder) = divide_two_words(rest, numerator_low, divisor);
            [
                ((quotient_high as u128) << 64) | quotient_low as u128,
                remainder as u128,
            ]
        }
        Some(high) => {
            let shift = high.leading_zeros();
            let top = NonZeroU64::MIN.saturating_add(
                ((high.get() << shift) | ((denominator_low >> 1) >> (63 - shift)))
                    .saturating_sub(1),
            );
            // Halving the numerator makes its high word smaller than `top >= 2^63`.
            let (estimate, _) = divide_two_words(
                numerator_high >> 1,
                (numerator_low >> 1) | (numerator_high << 63),
                top,
            );
            // Unscaled estimate is either the quotient or quotient + 1.
            let mut quotient = (estimate >> (63 - shift)).saturating_sub(1);
            // `quotient * denominator <= numerator`, so neither part of the product wraps.
            let product = quotient as u128 * denominator_low as u128
                + ((quotient.wrapping_mul(denominator_high) as u128) << 64);
            let mut remainder = numerator - product;
            if remainder >= denominator {
                quotient += 1;
                remainder -= denominator;
            }
            [quotient as u128, remainder]
        }
    };
}

/// Quotient and remainder of `(high * 2^64 + low) / divisor` for `high < divisor`.
#[inline(always)]
const fn divide_two_words(high: u64, low: u64, divisor: NonZeroU64) -> (u64, u64) {
    let shift = divisor.leading_zeros();
    let normalized = divisor.get() << shift;
    // The top bit is set, so the top half is at least `2^31`.
    let normalized_high = NonZeroU64::MIN.saturating_add((normalized >> 32).saturating_sub(1));
    // `high < divisor`, so no bit of `high` is shifted out.
    let top = (high << shift) | ((low >> 1) >> (63 - shift));
    let shifted_low = low << shift;
    let (digit_high, partial) = divide_digit(top, shifted_low >> 32, normalized, normalized_high);
    let (digit_low, remainder) = divide_digit(
        partial,
        shifted_low & DIGIT_MASK,
        normalized,
        normalized_high,
    );
    ((digit_high << 32) | digit_low, remainder >> shift)
}

const DIGIT_MASK: u64 = 0xFFFF_FFFF;

/// Quotient digit and remainder of `(top * 2^32 + digit) / divisor` for `digit < 2^32`,
/// `top < divisor`, and MSB-set `divisor` (`divisor_high == divisor >> 32`).
#[inline(always)]
const fn divide_digit(top: u64, digit: u64, divisor: u64, divisor_high: NonZeroU64) -> (u64, u64) {
    let divisor_low = divisor & DIGIT_MASK;
    let mut estimate = top / divisor_high.get();
    // Below `divisor_high < 2^32`.
    let mut rest = top - estimate * divisor_high.get();
    let mut step = 0;
    // `estimate * divisor_low` is formed only once `estimate < 2^32`, and `rest << 32` only while
    // `rest < 2^32`, so neither wraps.
    while step < 2
        && rest <= DIGIT_MASK
        && (estimate > DIGIT_MASK || estimate * divisor_low > ((rest << 32) | digit))
    {
        estimate -= 1;
        rest += divisor_high.get();
        step += 1;
    }
    // The true remainder is below `divisor`, so it is exact modulo `2^64`.
    let remainder = ((top << 32) | digit).wrapping_sub(estimate.wrapping_mul(divisor));
    (estimate, remainder)
}

/// Floor integer square root of `value`.
#[inline(never)]
pub(crate) const fn isqrt(value: u128) -> u128 {
    if value == 0 {
        return 0;
    }
    let mut remainder = value;
    let mut root = 0_u128;
    // The largest power of four not above `value`.
    let mut bit = 1_u128 << ((127 - value.leading_zeros()) & !1);
    while bit != 0 {
        // `root <= 1 << 127` and `bit <= 1 << 126` hold on every iteration, so `root + bit` fits
        // in `u128`.
        if remainder >= root + bit {
            remainder -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}

/// Wide (`i128` / `u128`) counterpart of [`ratio_to_q30`].
#[inline]
pub(crate) const fn ratio_to_q30_wide(numerator: i128, denominator: u128) -> Result<i32, Error> {
    if denominator == 0 || numerator.unsigned_abs() > denominator {
        return Err(Error::InvalidConfiguration);
    }
    Ok(proven_ratio_to_q30_wide(numerator, denominator))
}

/// Infallible wide signed Q30 ratio for caller-proven `denominator > 0` and `|numerator| <= denominator`.
pub(crate) const fn proven_ratio_to_q30_wide(numerator: i128, denominator: u128) -> i32 {
    let magnitude = numerator.unsigned_abs();
    let whole = magnitude == denominator;
    let mut remainder = if whole { 0 } else { magnitude };
    let mut fraction = 0_u32;
    let mut bit = 0_u32;

    while bit < 30 {
        fraction <<= 1;
        let complement = denominator - remainder;
        if remainder >= complement {
            remainder -= complement;
            fraction |= 1;
        } else {
            // `remainder < denominator - remainder`, so `2 * remainder < denominator <= u128::MAX`.
            remainder <<= 1;
        }
        bit += 1;
    }

    // At most `2^30`, which fits `i32` with either sign.
    let positive = ((whole as i64) << 30) + (fraction as i64);
    let signed = if numerator.is_negative() {
        -positive
    } else {
        positive
    };
    signed as i32
}

/// Truncating signed Q30 ratio `numerator / denominator` for ratios in `[-1, 1]` (`±1 -> ±2^30`).
#[inline]
pub(crate) const fn ratio_to_q30(numerator: i64, denominator: u64) -> Result<i32, Error> {
    if denominator == 0 || numerator.unsigned_abs() > denominator {
        return Err(Error::InvalidConfiguration);
    }
    Ok(proven_ratio_to_q30(numerator, denominator))
}

/// Infallible signed Q30 ratio for caller-proven `denominator > 0` and `|numerator| <= denominator`.
pub(crate) const fn proven_ratio_to_q30(numerator: i64, denominator: u64) -> i32 {
    let magnitude = numerator.unsigned_abs();
    let whole = magnitude == denominator;
    let mut remainder = if whole { 0 } else { magnitude };
    let mut fraction = 0_u32;
    let mut bit = 0_u32;

    while bit < 30 {
        fraction <<= 1;
        let complement = denominator - remainder;
        if remainder >= complement {
            remainder -= complement;
            fraction |= 1;
        } else {
            // `remainder < denominator - remainder`, so `2 * remainder < denominator <= u64::MAX`.
            remainder <<= 1;
        }
        bit += 1;
    }

    // At most `2^30`, which fits `i32` with either sign.
    let positive = ((whole as i64) << 30) + (fraction as i64);
    let signed = if numerator.is_negative() {
        -positive
    } else {
        positive
    };
    signed as i32
}

/// Truncated `log2(value)` in unsigned Q16 (31-bit mantissa); `0` for `value <= 1`.
pub(crate) const fn log2_q16_u32(value: u32) -> u32 {
    if value <= 1 {
        return 0;
    }
    let integer = 31_u32 - value.leading_zeros();
    (integer << 16) | fraction_q16_u32(value << (31 - integer))
}

/// Truncated `log2(value)` in unsigned Q16 (31-bit mantissa); `0` for `value <= 1`.
pub(crate) const fn log2_q16_u64(value: u64) -> u32 {
    if value <= u32::MAX as u64 {
        return log2_q16_u32(value as u32);
    }
    let integer = 63_u32 - value.leading_zeros();
    (integer << 16) | fraction_q16_u32((value >> (integer - 31)) as u32)
}

#[inline(always)]
const fn fraction_q16_u32(mut normalized: u32) -> u32 {
    let mut fraction = 0_u32;
    let mut bit = 0_u32;
    while bit < 16 {
        let mut squared = (normalized as u64) * (normalized as u64);
        if squared >= (1_u64 << 63) {
            squared >>= 1;
            fraction |= 1_u32 << (15 - bit);
        }
        normalized = (squared >> 31) as u32;
        bit += 1;
    }
    fraction
}

/// Truncated `log2(value)` in unsigned Q16 (63-bit mantissa); `0` for `value <= 1`.
pub(crate) const fn log2_q16_u128(value: u128) -> u32 {
    if value <= 1 {
        return 0;
    }
    let integer = 127_u32 - value.leading_zeros();
    let normalized_u128 = if integer <= 63 {
        value << (63 - integer)
    } else {
        value >> (integer - 63)
    };
    let mut normalized = normalized_u128 as u64;
    let mut fraction = 0_u32;
    let mut bit = 0_u32;
    while bit < 16 {
        let wide = normalized as u128;
        let squared = (wide * wide) >> 63;
        if squared >= (2_u128 << 63) {
            normalized = (squared >> 1) as u64;
            fraction |= 1_u32 << (15 - bit);
        } else {
            normalized = squared as u64;
        }
        bit += 1;
    }
    (integer << 16) | fraction
}

#[cfg(test)]
mod tests {
    use core::num::{NonZeroU32, NonZeroU64, NonZeroU128};

    use super::{
        BitIndex, NearestTiesAway, Positive, RoundingPolicy, accepted_shift_i64,
        accepted_shift_i128, checked_divide_i128, divide_nearest_i128, divide_nearest_i128_to_i32,
        divide_nearest_i128_to_i64, divide_u128, isqrt, log2_q16_u32, log2_q16_u128, ratio_to_q30,
        ratio_to_q30_wide, shl_exact_i128, shl_exact_u128, widen_count, widen_divisor,
    };
    use crate::Error;
    use const_num_traits::ShlExact;

    #[test]
    fn narrowed_nearest_quotients_match_try_from_at_every_boundary() {
        let edge = 1_i128 << 31;
        for denominator in [1_i128, 2, 3, 1 << 40, i128::MAX] {
            let positive = Positive::<i128>::new(denominator).expect("positive");
            let wide = 1_i128 << 63;
            for quotient in [
                0,
                1,
                edge - 2,
                edge - 1,
                edge,
                edge + 1,
                wide - 1,
                wide,
                wide + 1,
                1 << 100,
            ] {
                for numerator in [quotient, -quotient, quotient.saturating_mul(denominator)] {
                    for numerator in [numerator, -numerator, numerator.saturating_add(1)] {
                        assert_eq!(
                            divide_nearest_i128_to_i32(numerator, positive),
                            i32::try_from(divide_nearest_i128(numerator, positive)).ok(),
                            "{numerator} / {denominator}"
                        );
                        assert_eq!(
                            divide_nearest_i128_to_i64(numerator, positive),
                            i64::try_from(divide_nearest_i128(numerator, positive)).ok(),
                            "{numerator} / {denominator}"
                        );
                    }
                }
            }
        }
        let one = Positive::<i128>::new(1).expect("positive");
        assert_eq!(divide_nearest_i128_to_i32(i128::MIN, one), None);
        assert_eq!(divide_nearest_i128_to_i32(-edge, one), Some(i32::MIN));
        let wide = 1_i128 << 63;
        for numerator in [wide - 1, wide, wide + 1, -wide - 1, -wide, -wide + 1] {
            assert_eq!(
                divide_nearest_i128_to_i64(numerator, one),
                i64::try_from(numerator).ok(),
                "{numerator}"
            );
        }
    }

    #[test]
    fn exact_i128_shifts_match_shl_exact_at_every_boundary() {
        for shift in 0..64_u32 {
            let limit = 1_i128 << (127 - shift);
            for value in [
                0,
                1,
                -1,
                limit.wrapping_sub(1),
                limit,
                limit.wrapping_neg(),
                limit.wrapping_neg().wrapping_sub(1),
                i128::MAX,
                i128::MIN,
                393_216,
                -393_216,
            ] {
                assert_eq!(
                    shl_exact_i128(value, shift),
                    ShlExact::shl_exact(value, shift),
                    "{value} << {shift}"
                );
            }
        }
        assert_eq!(shl_exact_i128(1, 64), None);
    }

    #[test]
    fn exact_u128_shifts_match_shl_exact_at_every_boundary() {
        for shift in 0..64_u32 {
            let limit = 1_u128.checked_shl(128 - shift).unwrap_or(0);
            for value in [
                0,
                1,
                limit.wrapping_sub(1),
                limit,
                limit.wrapping_add(1),
                u128::MAX,
                1 << 127,
                393_216,
            ] {
                assert_eq!(
                    shl_exact_u128(value, shift),
                    ShlExact::shl_exact(value, shift),
                    "{value} << {shift}"
                );
            }
        }
        assert_eq!(shl_exact_u128(1, 64), None);
    }

    #[test]
    fn widened_counts_are_exact_at_the_extremes() {
        for count in [1, 2, u32::MAX - 1, u32::MAX] {
            let count = NonZeroU32::new(count).expect("nonzero");
            assert_eq!(widen_count(count), NonZeroU64::from(count));
        }
    }

    const ONE: BitIndex<i64> = accepted_shift_i64(Ok(()), 1);

    fn shift(shift: u32) -> BitIndex<i64> {
        BitIndex::<i64>::new(shift).expect("below the width")
    }

    fn wide_shift(shift: u32) -> BitIndex<i128> {
        BitIndex::<i128>::new(shift).expect("below the width")
    }

    #[test]
    fn ties_round_away_from_zero() {
        assert_eq!(NearestTiesAway::divide_power_of_two(5, ONE), 3);
        assert_eq!(NearestTiesAway::divide_power_of_two(-5, ONE), -3);
        assert_eq!(NearestTiesAway::divide_power_of_two(4, ONE), 2);
        assert_eq!(NearestTiesAway::divide_power_of_two(4, shift(0)), 4);
        assert_eq!(
            NearestTiesAway::divide_power_of_two_i128(4, wide_shift(0)),
            4
        );
    }

    /// Independent oracle: rounds the exact quotient from the magnitudes in `u128` and a
    /// doubled remainder: `2 * rest >= d` is `rest >= d - rest`.
    fn nearest_oracle(numerator: i128, denominator: i128) -> i128 {
        let n = numerator.unsigned_abs();
        let d = denominator.unsigned_abs();
        let whole = n / d;
        let rest = n % d;
        let rounded = whole + u128::from(rest >= d - rest && rest != 0);
        if numerator < 0 {
            0_i128.wrapping_sub_unsigned(rounded)
        } else {
            i128::try_from(rounded).expect("rounded magnitude fits")
        }
    }

    #[test]
    fn nearest_division_matches_the_magnitude_oracle() {
        let denominators = [
            1,
            2,
            3,
            7,
            1 << 16,
            (1 << 16) + 1,
            1 << 64,
            i128::MAX - 1,
            i128::MAX,
        ];
        for value in wide_values() {
            for denominator in denominators {
                let positive = Positive::<i128>::new(denominator).expect("positive");
                let base = value - value % denominator;
                let half = denominator / 2;
                for candidate in [
                    value,
                    base.wrapping_add(half),
                    base.wrapping_sub(half),
                    base.wrapping_add(half).wrapping_add(1),
                ] {
                    assert_eq!(
                        divide_nearest_i128(candidate, positive),
                        nearest_oracle(candidate, denominator),
                        "{candidate} / {denominator}"
                    );
                }
            }
        }
        let two = Positive::<i128>::new(2).expect("positive");
        assert_eq!(divide_nearest_i128(i128::MIN, two), i128::MIN / 2);
        assert_eq!(divide_nearest_i128(i128::MAX, two), i128::MAX / 2 + 1);
        assert_eq!(divide_nearest_i128(-3, two), -2);
        assert_eq!(divide_nearest_i128(3, two), 2);
        let one = Positive::<i128>::new(1).expect("positive");
        assert_eq!(divide_nearest_i128(i128::MIN, one), i128::MIN);
        assert_eq!(divide_nearest_i128(i128::MAX, one), i128::MAX);
        assert!(Positive::<i128>::new(0).is_none());
        assert!(Positive::<i128>::new(-1).is_none());
        assert!(Positive::<i128>::new(i128::MIN).is_none());
    }

    #[test]
    fn accepted_shifts_are_the_validated_ones() {
        assert_eq!(accepted_shift_i64(Ok(()), 63).get(), 63);
        assert_eq!(accepted_shift_i128(Ok(()), 127).get(), 127);
    }

    #[test]
    #[should_panic(expected = "the constructor rejects this format")]
    fn a_rejected_format_has_no_shift() {
        accepted_shift_i64(Err(Error::InvalidConfiguration), 3);
    }

    #[test]
    #[should_panic(expected = "the constructor rejects this format")]
    fn a_shift_of_the_full_width_is_rejected() {
        accepted_shift_i128(Ok(()), 128);
    }

    /// Independent oracle: the exact quotient `value / 2^shift` rounded to nearest, ties away
    /// from zero, from the magnitude in `u128`.
    fn ties_away_oracle(value: i128, shift: u32) -> i128 {
        if shift == 0 {
            return value;
        }
        let magnitude = value.unsigned_abs();
        let whole = magnitude >> shift;
        let rest = magnitude - (whole << shift);
        let rounded = whole + u128::from((rest >> (shift - 1)) != 0);
        let rounded = i128::try_from(rounded).expect("rounded magnitude fits");
        if value < 0 { -rounded } else { rounded }
    }

    fn wide_values() -> impl Iterator<Item = i128> {
        let edges = [
            i128::MIN,
            i128::MIN + 1,
            i128::MAX,
            i128::MAX - 1,
            0,
            1,
            -1,
            2,
            -2,
            3,
            -3,
            0xFFFF,
            -0xFFFF,
            0x1_0000,
            -0x1_0000,
            0xAF_0000_0000,
            -0xAF_0000_0000,
            375_809_638_400,
            -375_809_638_400,
            1 << 64,
            -(1 << 64),
            (1 << 126) - 1,
            -(1 << 126),
        ];
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mixed = (0..500).map(move |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let high = state;
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((u128::from(high) << 64) | u128::from(state)) as i128 >> (high % 128)
        });
        edges.into_iter().chain(mixed)
    }

    #[test]
    fn wide_rounding_matches_the_magnitude_oracle_at_every_shift() {
        for value in wide_values() {
            for shift in 0..i128::BITS {
                let tie = if shift == 0 { 0 } else { 1_i128 << (shift - 1) };
                let base = value >> shift << shift;
                for candidate in [
                    value,
                    base.wrapping_add(tie),
                    base.wrapping_add(tie).wrapping_sub(1),
                    base.wrapping_add(tie).wrapping_add(1),
                ] {
                    assert_eq!(
                        NearestTiesAway::divide_power_of_two_i128(candidate, wide_shift(shift)),
                        ties_away_oracle(candidate, shift),
                        "value {candidate:#x} shift {shift}"
                    );
                }
            }
        }
    }

    #[test]
    fn rounding_matches_the_magnitude_oracle_at_every_shift() {
        let narrow = wide_values().map(|value| value as i64).chain([
            i64::MIN,
            i64::MIN + 1,
            i64::MAX,
            i64::MAX - 1,
        ]);
        for value in narrow {
            for shift in 0..i64::BITS {
                let tie = if shift == 0 { 0 } else { 1_i64 << (shift - 1) };
                let base = value >> shift << shift;
                for candidate in [
                    value,
                    base.wrapping_add(tie),
                    base.wrapping_add(tie).wrapping_sub(1),
                    base.wrapping_add(tie).wrapping_add(1),
                ] {
                    assert_eq!(
                        NearestTiesAway::divide_power_of_two(candidate, self::shift(shift)),
                        ties_away_oracle(i128::from(candidate), shift) as i64,
                        "value {candidate:#x} shift {shift}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_widest_shifts_round_to_a_unit() {
        let widest = shift(i64::BITS - 1);
        for (value, rounded) in [
            (i64::MIN, -1),
            (i64::MIN + 1, -1),
            (-(1 << 62) - 1, -1),
            (-(1 << 62), -1),
            (-(1 << 62) + 1, 0),
            (0, 0),
            ((1 << 62) - 1, 0),
            (1 << 62, 1),
            (i64::MAX, 1),
        ] {
            assert_eq!(
                NearestTiesAway::divide_power_of_two(value, widest),
                rounded,
                "{value}"
            );
        }
        assert!(BitIndex::<i64>::new(i64::BITS).is_none());

        let widest_wide = wide_shift(i128::BITS - 1);
        for (value, rounded) in [
            (i128::MIN, -1),
            (-(1 << 126), -1),
            (-(1 << 126) + 1, 0),
            (0, 0),
            (1 << 126, 1),
            (i128::MAX, 1),
        ] {
            assert_eq!(
                NearestTiesAway::divide_power_of_two_i128(value, widest_wide),
                rounded,
                "{value}"
            );
        }
        assert_eq!(
            NearestTiesAway::divide_power_of_two_i128(i128::MIN, wide_shift(126)),
            -2
        );
        assert!(BitIndex::<i128>::new(i128::BITS).is_none());
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_rounding_is_const_evaluable_on_nightly() {
        const WIDE_ONE: BitIndex<i128> = accepted_shift_i128(Ok(()), 1);
        const ROUNDED_64: i64 = NearestTiesAway::divide_power_of_two(-5, ONE);
        const ROUNDED_128: i128 = NearestTiesAway::divide_power_of_two_i128(-5, WIDE_ONE);
        const Q30: Result<i32, Error> = ratio_to_q30(-1, 2);
        const Q30_WIDE: Result<i32, Error> = ratio_to_q30_wide(-1, 2);
        assert_eq!(ROUNDED_64, -3);
        assert_eq!(ROUNDED_128, -3);
        assert_eq!(Q30, Ok(-(1 << 29)));
        assert_eq!(Q30_WIDE, Ok(-(1 << 29)));
    }

    #[test]
    fn q30_ratio_handles_sign_and_endpoints() {
        assert_eq!(ratio_to_q30(0, 7), Ok(0));
        assert_eq!(ratio_to_q30(7, 7), Ok(1 << 30));
        assert_eq!(ratio_to_q30(-7, 7), Ok(-(1 << 30)));
        assert_eq!(ratio_to_q30(1, 2), Ok(1 << 29));
    }

    /// Independent oracle: `sign * floor(|n| * 2^30 / d)`, exact in `u128` for `d < 2^97`.
    fn q30_oracle(numerator: i128, denominator: u128) -> i32 {
        let magnitude = (numerator.unsigned_abs() << 30) / denominator;
        let magnitude = i64::try_from(magnitude).expect("fits i64");
        i32::try_from(if numerator < 0 { -magnitude } else { magnitude }).expect("fits i32")
    }

    #[test]
    fn narrow_q30_matches_the_oracle_over_the_whole_domain() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for bits in 1..=64_u32 {
            for _ in 0..80 {
                let denominator = (next() >> (64 - bits)) | (1 << (bits - 1));
                let random = u128::from(next()) % (u128::from(denominator) + 1);
                for magnitude in [0, 1, denominator - 1, denominator, random as u64] {
                    let signs = [
                        i64::try_from(magnitude).ok(),
                        0_i64.checked_sub_unsigned(magnitude),
                    ];
                    for numerator in signs.into_iter().flatten() {
                        assert_eq!(
                            ratio_to_q30(numerator, denominator),
                            Ok(q30_oracle(i128::from(numerator), u128::from(denominator))),
                            "{numerator}/{denominator}"
                        );
                    }
                }
            }
        }
        assert_eq!(ratio_to_q30(i64::MIN, 1 << 63), Ok(-(1 << 30)));
        assert_eq!(
            ratio_to_q30(i64::MIN, u64::MAX),
            Ok(q30_oracle(i128::from(i64::MIN), u128::from(u64::MAX)))
        );
        assert_eq!(
            ratio_to_q30(i64::MAX, u64::MAX),
            Ok(q30_oracle(i128::from(i64::MAX), u128::from(u64::MAX)))
        );
        assert_eq!(
            ratio_to_q30(i64::MIN, (1 << 63) - 1),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(ratio_to_q30(1, 0), Err(Error::InvalidConfiguration));
        assert_eq!(ratio_to_q30(-4, 3), Err(Error::InvalidConfiguration));
    }

    #[test]
    fn wide_q30_truncates_toward_zero_like_the_narrow_form() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for shift in [0_u32, 1, 7, 31, 32, 33, 62, 63, 64, 65, 88, 89] {
            for _ in 0..80 {
                let denominator =
                    (u128::from(next()) << 64 | u128::from(next())) >> (128 - shift - 1) | 1;
                let magnitude = (u128::from(next()) << 64 | u128::from(next())) % (denominator + 1);
                for numerator in [magnitude as i128, -(magnitude as i128)] {
                    let wide = ratio_to_q30_wide(numerator, denominator);
                    assert_eq!(
                        wide,
                        Ok(q30_oracle(numerator, denominator)),
                        "{numerator}/{denominator}"
                    );
                    if let (Ok(narrow_numerator), Ok(narrow_denominator)) =
                        (i64::try_from(numerator), u64::try_from(denominator))
                    {
                        assert_eq!(wide, ratio_to_q30(narrow_numerator, narrow_denominator));
                    }
                }
            }
        }
        assert_eq!(ratio_to_q30_wide(1 << 88, 1 << 88), Ok(1 << 30));
        assert_eq!(ratio_to_q30_wide(-(1 << 88), 1 << 88), Ok(-(1 << 30)));
        assert_eq!(ratio_to_q30_wide(0, 3), Ok(0));
        assert_eq!(ratio_to_q30_wide(1, 0), Err(Error::InvalidConfiguration));
        assert_eq!(ratio_to_q30_wide(4, 3), Err(Error::InvalidConfiguration));
    }

    #[test]
    fn isqrt_matches_core_at_squares_and_their_neighbours() {
        let mut roots = [0_u128; 140];
        for (index, root) in roots.iter_mut().enumerate().take(128) {
            *root = (1_u128 << (index / 2)) + index as u128;
        }
        roots[128..].copy_from_slice(&[
            0,
            1,
            2,
            3,
            4,
            5,
            255,
            256,
            65_535,
            65_536,
            u64::MAX as u128 - 1,
            u64::MAX as u128,
        ]);
        for root in roots {
            let square = root * root;
            for value in [
                square.saturating_sub(1),
                square,
                square.saturating_add(1),
                square + 2 * root,
            ] {
                assert_eq!(isqrt(value), value.isqrt(), "{value}");
            }
        }
        for shift in 0..128 {
            let value = 1_u128 << shift;
            for value in [value - 1, value, value | (value >> 1)] {
                assert_eq!(isqrt(value), value.isqrt(), "{value}");
            }
        }
        assert_eq!(isqrt(u128::MAX), u128::MAX.isqrt());
    }

    /// `divide_u128` against native `u128` division and remainder.
    fn check_u128_division(numerator: u128, denominator: u128) {
        let divisor = NonZeroU128::new(denominator).expect("non-zero");
        assert_eq!(
            divide_u128(numerator, divisor),
            (numerator / denominator, numerator % denominator),
            "{numerator:#x} / {denominator:#x}"
        );
    }

    /// Denominators at every boundary of the two branches and of the 32-bit digits, and every
    /// power of two.
    fn division_denominators() -> impl Iterator<Item = u128> {
        let edges = [
            1,
            2,
            3,
            7,
            10,
            (1 << 31) - 1,
            1 << 31,
            (1 << 32) - 1,
            1 << 32,
            (1 << 32) + 1,
            0x8000_0000_FFFF_FFFF,
            0x8000_0001_0000_0000,
            (1 << 63) - 1,
            1 << 63,
            u128::from(u64::MAX) - 1,
            u128::from(u64::MAX),
            1 << 64,
            (1 << 64) + 1,
            (1 << 64) + (1 << 63),
            0x8000_0000_0000_0000_FFFF_FFFF_FFFF_FFFF,
            (1 << 96) - 1,
            1 << 96,
            (1 << 127) - 1,
            1 << 127,
            (1 << 127) + 1,
            u128::MAX - 1,
            u128::MAX,
        ];
        edges.into_iter().chain((0..u128::BITS).map(|bit| 1 << bit))
    }

    #[test]
    fn u128_division_is_exact_at_the_edges() {
        for denominator in division_denominators() {
            let quotient_fills_64 = u128::from(u64::MAX).checked_mul(denominator);
            let numerators = [
                Some(0),
                Some(1),
                Some(denominator - 1),
                Some(denominator),
                denominator.checked_add(1),
                denominator.checked_mul(2),
                quotient_fills_64,
                quotient_fills_64.and_then(|value| value.checked_add(denominator - 1)),
                quotient_fills_64.and_then(|value| value.checked_add(denominator)),
                Some(u64::MAX.into()),
                Some(1 << 64),
                Some(1 << 127),
                Some(u128::MAX - 1),
                Some(u128::MAX),
            ];
            for numerator in numerators.into_iter().flatten() {
                check_u128_division(numerator, denominator);
            }
        }
        assert_eq!(divide_u128(u128::MAX, NonZeroU128::MIN), (u128::MAX, 0));
        assert_eq!(
            divide_u128(u128::MAX, NonZeroU128::MAX),
            (1, 0),
            "equal operands"
        );
    }

    #[test]
    fn u128_division_corrects_overestimated_digits() {
        for divisor_high in [1_u128 << 31, (1 << 31) + 1, (1 << 32) - 1] {
            for divisor_low in [0_u128, 1, (1 << 31) - 1, (1 << 32) - 1] {
                let normalized = divisor_high << 32 | divisor_low;
                for shift in [0, 1, 17, 31, 32, 63, 64, 65, 95] {
                    let denominator = normalized >> (shift % 64) << (shift / 64 * 64);
                    for top in [divisor_high - 1, divisor_high, (1 << 32) - 1] {
                        for low in [0_u128, 1, u128::from(u64::MAX)] {
                            check_u128_division(top << 96 | low, denominator);
                            check_u128_division(top << 64 | low, denominator);
                            check_u128_division((top << 96 | low) >> 1, denominator);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn u128_division_matches_native_division_on_generated_operands() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..200_000 {
            let numerator = (u128::from(next()) << 64 | u128::from(next())) >> (next() % 128);
            let denominator = (u128::from(next()) << 64 | u128::from(next())) >> (next() % 128);
            if denominator != 0 {
                check_u128_division(numerator, denominator);
                if let Some(product) = denominator.checked_mul(u128::from(next())) {
                    check_u128_division(product, denominator);
                    if let Some(end) = product.checked_add(denominator - 1) {
                        check_u128_division(end, denominator);
                    }
                }
            }
        }
    }

    #[test]
    fn i128_division_truncates_like_native_division() {
        let mut values = wide_values().collect::<Vec<_>>();
        values.extend([i128::MIN, i128::MIN + 1, i128::MAX, -1, 1, 0, 7, -7]);
        for &numerator in &values {
            for &denominator in &values {
                assert_eq!(
                    checked_divide_i128(numerator, denominator),
                    numerator
                        .checked_div(denominator)
                        .zip(numerator.checked_rem(denominator)),
                    "{numerator} / {denominator}"
                );
            }
        }
        assert_eq!(checked_divide_i128(i128::MIN, -1), None);
        assert_eq!(checked_divide_i128(1, 0), None);
        assert_eq!(checked_divide_i128(i128::MIN, 1), Some((i128::MIN, 0)));
        assert_eq!(checked_divide_i128(i128::MIN, i128::MIN), Some((1, 0)));
        assert_eq!(
            checked_divide_i128(i128::MAX, i128::MIN),
            Some((0, i128::MAX))
        );
    }

    #[test]
    fn u128_division_is_const_evaluable() {
        const DIVIDED: (u128, u128) = divide_u128(
            u128::MAX,
            match NonZeroU128::new((1 << 64) + 1) {
                Some(divisor) => divisor,
                None => NonZeroU128::MIN,
            },
        );
        assert_eq!(
            DIVIDED,
            (u128::MAX / ((1 << 64) + 1), u128::MAX % ((1 << 64) + 1))
        );
        assert_eq!(widen_divisor(NonZeroU64::MAX).get(), u128::from(u64::MAX));
    }

    #[test]
    fn binary_log_matches_powers_of_two_monotonicity_and_f64_oracle() {
        const LOG_ZERO: u32 = log2_q16_u128(0);
        const LOG_ONE: u32 = log2_q16_u128(1);
        const LOG_EIGHT: u32 = log2_q16_u128(8);
        assert_eq!((LOG_ZERO, LOG_ONE, LOG_EIGHT), (0, 0, 3 << 16));
        const LOG32_ZERO: u32 = log2_q16_u32(0);
        const LOG32_ONE: u32 = log2_q16_u32(1);
        const LOG32_EIGHT: u32 = log2_q16_u32(8);
        assert_eq!((LOG32_ZERO, LOG32_ONE, LOG32_EIGHT), (0, 0, 3 << 16));
        for exponent in 0..=31_u32 {
            assert_eq!(log2_q16_u32(1_u32 << exponent), exponent << 16);
        }
        let mut prev32 = 0_u32;
        for sample in (0_u32..=256).chain([65_535, u32::MAX]) {
            let actual = log2_q16_u32(sample);
            assert!(actual >= prev32, "non-monotonic u32 log2 at {sample}");
            prev32 = actual;
            if sample > 1 {
                let expected = (f64::from(sample).log2() * 65_536.0).floor() as u32;
                assert!(
                    actual <= expected && expected - actual <= 1,
                    "sample={sample} actual={actual} expected={expected}"
                );
            }
        }

        for exponent in 0..=127_u32 {
            assert_eq!(log2_q16_u128(1_u128 << exponent), exponent << 16);
        }
        assert_eq!(log2_q16_u128(u128::MAX), (127 << 16) | 0xFFFF);

        const LOG64_ZERO: u32 = super::log2_q16_u64(0);
        const LOG64_MAX: u32 = super::log2_q16_u64(u64::MAX);
        assert_eq!(LOG64_ZERO, 0);
        assert_eq!(LOG64_MAX, (63 << 16) | 0xFFFF);
        assert_eq!(
            super::log2_q16_u64(u64::from(u32::MAX)),
            log2_q16_u32(u32::MAX)
        );
        for exponent in 0..64_u32 {
            assert_eq!(super::log2_q16_u64(1_u64 << exponent), exponent << 16);
        }
        for sample in [3_u32, 5, 7, 10, 100, 65_537, u32::MAX] {
            assert_eq!(
                super::log2_q16_u64(u64::from(sample) << 32),
                log2_q16_u32(sample) + (32 << 16)
            );
        }
        let mut prev64 = 0_u32;
        for sample in [
            0_u64,
            1,
            u64::from(u32::MAX) - 1,
            u64::from(u32::MAX),
            1_u64 << 32,
            (1_u64 << 32) + 1,
            (1_u64 << 32) + 0x1234_5678,
            (3_u64 << 40) | 0xdead_beef,
            (1_u64 << 53) - 1,
            (1_u64 << 63) + 0x1234_5678_9abc,
            u64::MAX,
        ] {
            let actual = super::log2_q16_u64(sample);
            assert!(actual >= prev64, "non-monotonic at {sample}");
            prev64 = actual;
            if sample > 1 {
                let wide = log2_q16_u128(u128::from(sample));
                assert!(
                    actual <= wide && wide - actual <= 1,
                    "sample={sample} actual={actual} wide={wide}"
                );
            }
        }

        for (sample, expected) in [
            (3_u128, 103_872_u32),
            (5, 152_169),
            (7, 183_982),
            (10, 217_705),
            (100, 435_411),
        ] {
            assert_eq!(log2_q16_u128(sample), expected, "sample={sample}");
        }

        let mut previous = 0_u32;
        for sample in [
            0_u128,
            1,
            2,
            3,
            5,
            7,
            9,
            15,
            16,
            17,
            100,
            65_535,
            65_537,
            (1_u128 << 63) - 1,
            1_u128 << 63,
            (1_u128 << 63) + 1,
            u128::from(u64::MAX),
            (1_u128 << 64) + 123_456_789,
            (1_u128 << 96) + (1_u128 << 80),
            (1_u128 << 127) - 1,
            1_u128 << 127,
            u128::MAX,
        ] {
            let actual = log2_q16_u128(sample);
            assert!(actual >= previous, "non-monotonic at {sample}");
            previous = actual;
            if sample > 1 {
                let expected = ((sample as f64).log2() * 65_536.0).floor() as u32;
                if sample < (1_u128 << 53) {
                    assert_eq!(actual, expected, "sample={sample}");
                } else {
                    assert!(
                        actual <= expected && expected - actual <= 1,
                        "sample={sample} actual={actual} expected={expected}"
                    );
                }
            }
        }
    }
}
