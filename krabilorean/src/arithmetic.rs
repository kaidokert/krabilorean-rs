//! Explicit integer representations and rounding behavior.

use core::num::{NonZeroU32, NonZeroU64};

use const_num_traits::{BitIndex, BitIndexOps, Positive};

use crate::Error;

/// An exact signed ratio. No implicit division or rounding is performed.
///
/// The numerator is `i64` by default; a statistic that needs more headroom uses a wider integer
/// type.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SignedRatio<N = i64> {
    /// Ratio numerator.
    pub numerator: N,
    /// Strictly positive ratio denominator.
    pub denominator: NonZeroU32,
}

const _: () =
    assert!(core::mem::size_of::<Option<SignedRatio>>() == core::mem::size_of::<SignedRatio>());

/// An exact unsigned ratio. No implicit division or rounding is performed.
///
/// The numerator is `u64` by default; a statistic that needs more headroom uses a wider integer
/// type, such as [`UnsignedWideRatio`].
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
    // A non-zero `u32` widens to a non-zero `u64`, so the `MIN` arm is dead and folds away.
    match NonZeroU64::new(count.get() as u64) {
        Some(widened) => widened,
        None => NonZeroU64::MIN,
    }
}

c0nst::c0nst! {
    /// Static policy for division by a power of two.
    pub c0nst trait RoundingPolicy: [c0nst] crate::sealed::RoundingPolicy + Copy {
        /// Divides by `2^shift` according to the selected rounding rule.
        ///
        /// Every `i64` divided by a power of two below `2^64` rounds to an `i64`, so this cannot
        /// fail.
        fn divide_power_of_two(value: i64, shift: BitIndex<i64>) -> i64;
        /// Divides a wide value by `2^shift` according to the selected rounding rule.
        ///
        /// Every `i128` divided by a power of two below `2^128` rounds to an `i128`, so this
        /// cannot fail.
        fn divide_power_of_two_i128(value: i128, shift: BitIndex<i128>) -> i128;
    }
}

/// A constructor's accepted alpha shift as a shift of `i64`.
///
/// Called only in constants: a format whose validator fails cannot be constructed, and naming its
/// update stops the build here rather than leaving a runtime check behind.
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
///
/// A positive divisor rules out both a zero divisor and the one quotient that overflows,
/// `i128::MIN / -1`, so this cannot fail.
///
/// Kept out of line: each caller would otherwise expand its own 128-bit division.
#[allow(dead_code)]
#[inline(never)]
pub(crate) const fn divide_nearest_i128(numerator: i128, denominator: Positive<i128>) -> i128 {
    let denominator = denominator.get();
    // Neither wraps, because the divisor is positive.
    let quotient = numerator.wrapping_div(denominator);
    // One division: `quotient * denominator` is at most `|numerator|` in magnitude.
    let remainder = numerator.wrapping_sub(quotient.wrapping_mul(denominator));
    // `|remainder| < denominator`, so the rest of the divisor is positive, and the rounding goes
    // away from zero exactly when the remainder is at least that rest. A zero remainder never is.
    let magnitude = remainder.unsigned_abs();
    if magnitude < denominator.unsigned_abs() - magnitude {
        quotient
    } else if remainder > 0 {
        // A remainder this large needs `denominator >= 2`, so `|quotient| <= 2^126`.
        quotient + 1
    } else {
        quotient - 1
    }
}

/// The square root of `value`, rounded down.
///
/// Settles one bit of the root per step with shifts, additions, and comparisons. `core`'s
/// `u128::isqrt` divides at every width it recurses through, which is larger on Cortex-M and AVR
/// and relies on `u128` division on AVR.
///
/// Kept out of line: inlined, its `u128` loop state widens every caller's stack frame.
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
        // `root + bit <= 2 * sqrt(value) + 1`, far below `u128::MAX`.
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

/// [`ratio_to_q30`] for a wide numerator and denominator: converts a ratio in `[-1, 1]` to signed
/// Q30, truncated toward zero.
///
/// Uses shift-and-subtract long division rather than `u128` division or remainder.
pub(crate) const fn ratio_to_q30_wide(numerator: i128, denominator: u128) -> Result<i32, Error> {
    if denominator == 0 {
        return Err(Error::InvalidConfiguration);
    }

    let magnitude = numerator.unsigned_abs();
    if magnitude > denominator {
        return Err(Error::InvalidConfiguration);
    }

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
    Ok(signed as i32)
}

/// Converts a ratio in `[-1, 1]` to signed Q30, truncated toward zero, without a wide
/// intermediate.
///
/// Uses shift-and-subtract long division rather than 64-bit division or remainder: a magnitude at
/// most `denominator` has whole part `1` exactly when `magnitude == denominator`, and the 30
/// fractional bits follow from restoring long division.
pub(crate) const fn ratio_to_q30(numerator: i64, denominator: u64) -> Result<i32, Error> {
    if denominator == 0 {
        return Err(Error::InvalidConfiguration);
    }

    let magnitude = numerator.unsigned_abs();
    if magnitude > denominator {
        return Err(Error::InvalidConfiguration);
    }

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
    Ok(signed as i32)
}

#[cfg(test)]
mod tests {
    use core::num::{NonZeroU32, NonZeroU64};

    use super::{
        BitIndex, NearestTiesAway, Positive, RoundingPolicy, accepted_shift_i64,
        accepted_shift_i128, divide_nearest_i128, isqrt, ratio_to_q30, ratio_to_q30_wide,
        widen_count,
    };
    use crate::Error;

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
}
