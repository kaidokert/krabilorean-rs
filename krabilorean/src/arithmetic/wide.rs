//! Two-limb 256-bit integers for exact higher-moment accumulators.

/// Unsigned 256-bit integer stored as `high * 2^128 + low` (numeric `Ord` compares `high` first).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct U256 {
    /// Upper 128 bits.
    pub high: u128,
    /// Lower 128 bits.
    pub low: u128,
}

const LOW_64: u128 = u64::MAX as u128;

impl U256 {
    /// Zero.
    pub const ZERO: Self = Self { high: 0, low: 0 };

    /// Largest representable value (`2^256 - 1`).
    pub const MAX: Self = Self {
        high: u128::MAX,
        low: u128::MAX,
    };

    /// Widens `value` into 256 bits.
    #[inline]
    pub const fn from_u128(value: u128) -> Self {
        Self {
            high: 0,
            low: value,
        }
    }

    /// Narrows `self` to `u128`, or `None` when `high != 0`.
    #[inline]
    pub const fn to_u128(self) -> Option<u128> {
        if self.high == 0 { Some(self.low) } else { None }
    }

    /// Exact 256-bit product `left * right`.
    #[inline]
    pub const fn widening_mul(left: u128, right: u128) -> Self {
        let (left_high, left_low) = (left >> 64, left & LOW_64);
        let (right_high, right_low) = (right >> 64, right & LOW_64);
        let low_low = left_low * right_low;
        let low_high = left_low * right_high;
        let high_low = left_high * right_low;
        let high_high = left_high * right_high;
        // Three terms below `2^64` sum below `3 * 2^64 < 2^128`.
        let middle = (low_low >> 64) + (low_high & LOW_64) + (high_low & LOW_64);
        let high = high_high
            .wrapping_add(low_high >> 64)
            .wrapping_add(high_low >> 64)
            .wrapping_add(middle >> 64);
        Self {
            high,
            low: (low_low & LOW_64) | ((middle & LOW_64) << 64),
        }
    }

    /// Checked `self + other`, or `None` on overflow.
    #[inline]
    pub const fn checked_add(self, other: Self) -> Option<Self> {
        let (low, carry) = self.low.overflowing_add(other.low);
        let Some(high) = self.high.checked_add(other.high) else {
            return None;
        };
        let Some(high) = high.checked_add(carry as u128) else {
            return None;
        };
        Some(Self { high, low })
    }

    /// Checked `self - other`, or `None` on underflow.
    #[inline]
    pub const fn checked_sub(self, other: Self) -> Option<Self> {
        let (low, borrow) = self.low.overflowing_sub(other.low);
        let Some(high) = self.high.checked_sub(other.high) else {
            return None;
        };
        let Some(high) = high.checked_sub(borrow as u128) else {
            return None;
        };
        Some(Self { high, low })
    }

    /// Checked `self * factor`, or `None` on overflow.
    #[inline]
    pub const fn checked_mul_u128(self, factor: u128) -> Option<Self> {
        let low = Self::widening_mul(self.low, factor);
        let high = Self::widening_mul(self.high, factor);
        if high.high != 0 {
            return None;
        }
        match high.low.checked_add(low.high) {
            Some(upper) => Some(Self {
                high: upper,
                low: low.low,
            }),
            None => None,
        }
    }

    #[inline]
    pub(crate) const fn wrapping_add(self, other: Self) -> Self {
        let (low, carry) = self.low.overflowing_add(other.low);
        Self {
            high: self
                .high
                .wrapping_add(other.high)
                .wrapping_add(carry as u128),
            low,
        }
    }

    #[inline]
    pub(crate) const fn wrapping_sub(self, other: Self) -> Self {
        let (low, borrow) = self.low.overflowing_sub(other.low);
        Self {
            high: self
                .high
                .wrapping_sub(other.high)
                .wrapping_sub(borrow as u128),
            low,
        }
    }

    /// `self << shift` modulo `2^256` for `shift < 128`.
    #[inline]
    pub(crate) const fn wrapping_shl(self, shift: u32) -> Self {
        let shift = shift & 127;
        if shift == 0 {
            return self;
        }
        Self {
            high: (self.high << shift) | (self.low >> (128 - shift)),
            low: self.low << shift,
        }
    }

    /// Leading zero bits (`256` for zero).
    #[inline]
    pub const fn leading_zeros(self) -> u32 {
        if self.high == 0 {
            128 + self.low.leading_zeros()
        } else {
            self.high.leading_zeros()
        }
    }

    /// Exact `self * 2^shift`, or `None` when a set bit would be shifted out (`0` shifts by any amount).
    #[inline]
    pub const fn shl_exact(self, shift: u32) -> Option<Self> {
        if self.high == 0 && self.low == 0 {
            return Some(self);
        }
        if shift > self.leading_zeros() {
            return None;
        }
        // `self != 0`, so `shift <= leading_zeros() <= 255`.
        if shift == 0 {
            Some(self)
        } else if shift >= 128 {
            Some(Self {
                high: self.low << (shift - 128),
                low: 0,
            })
        } else {
            Some(Self {
                high: (self.high << shift) | (self.low >> (128 - shift)),
                low: self.low << shift,
            })
        }
    }
}

impl From<u128> for U256 {
    #[inline]
    fn from(value: u128) -> Self {
        Self::from_u128(value)
    }
}

/// Signed two's-complement 256-bit integer stored as `high * 2^128 + low` (numeric `Ord` compares `high` first).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct I256 {
    /// Signed upper 128 bits (`high < 0` iff the 256-bit value is negative).
    pub high: i128,
    /// Unsigned lower 128 bits.
    pub low: u128,
}

impl I256 {
    /// Zero.
    pub const ZERO: Self = Self { high: 0, low: 0 };

    /// Largest representable value (`2^255 - 1`).
    pub const MAX: Self = Self {
        high: i128::MAX,
        low: u128::MAX,
    };

    /// Smallest representable value (`-2^255`).
    pub const MIN: Self = Self {
        high: i128::MIN,
        low: 0,
    };

    /// Sign-extends `value` into 256 bits.
    #[inline]
    pub const fn from_i128(value: i128) -> Self {
        Self {
            high: if value < 0 { -1 } else { 0 },
            low: value as u128,
        }
    }

    /// Narrows `self` to `i128`, or `None` when outside `i128::MIN..=i128::MAX`.
    #[inline]
    pub const fn to_i128(self) -> Option<i128> {
        let value = self.low as i128;
        let extension = if value < 0 { -1 } else { 0 };
        if self.high == extension {
            Some(value)
        } else {
            None
        }
    }

    /// Returns whether `self < 0`.
    #[inline]
    pub const fn is_negative(self) -> bool {
        self.high < 0
    }

    /// Checked `self + other`, or `None` outside `MIN..=MAX`.
    #[inline]
    pub const fn checked_add(self, other: Self) -> Option<Self> {
        let (low, carry) = self.low.overflowing_add(other.low);
        let (high, overflow_a) = self.high.overflowing_add(other.high);
        let (high, overflow_b) = high.overflowing_add(carry as i128);
        if overflow_a != overflow_b {
            None
        } else {
            Some(Self { high, low })
        }
    }

    /// Exact magnitude `|self|`, including [`Self::MIN`] (`2^255`).
    #[inline]
    pub const fn unsigned_abs(self) -> U256 {
        if !self.is_negative() {
            return U256 {
                high: self.high as u128,
                low: self.low,
            };
        }
        let (low, carry) = (!self.low).overflowing_add(1);
        U256 {
            high: (!(self.high as u128)).wrapping_add(carry as u128),
            low,
        }
    }
}

impl From<i128> for I256 {
    #[inline]
    fn from(value: i128) -> Self {
        Self::from_i128(value)
    }
}

/// Replaces `[numerator, denominator]` (`denominator != 0`, `bits <= 64`, quotient `< 2^bits`) with
/// `[remainder, denominator]` and returns `floor(numerator / denominator)`.
#[cfg_attr(target_arch = "avr", inline(never))]
#[cfg_attr(not(target_arch = "avr"), inline)]
pub(crate) const fn bounded_quotient(operands: &mut [U256; 2], bits: u32) -> u64 {
    // Out-of-line &mut workaround for AVR code-size and stack-arg bug (llvm#240184).
    let [remainder, denominator] = operands;
    let mut quotient = 0_u64;
    let mut step = bits;
    while step > 0 {
        step -= 1;
        if let Some(part) = denominator.shl_exact(step)
            && let Some(rest) = remainder.checked_sub(part)
        {
            *remainder = rest;
            quotient |= 1_u64.wrapping_shl(step);
        }
    }
    quotient
}

#[cfg(test)]
mod tests {
    use super::{I256, U256, bounded_quotient};

    #[test]
    fn widening_mul_and_conversions_are_exact_at_extremes() {
        let max = U256::widening_mul(u128::MAX, u128::MAX);
        assert_eq!(
            max,
            U256 {
                high: u128::MAX - 1,
                low: 1,
            }
        );
        assert_eq!(
            U256::widening_mul(1 << 64, 1 << 64),
            U256 { high: 1, low: 0 }
        );
        assert_eq!(U256::widening_mul(0, u128::MAX), U256::ZERO);
        assert_eq!(
            U256::widening_mul(u128::from(u64::MAX), u128::from(u64::MAX)),
            U256::from(u128::from(u64::MAX) * u128::from(u64::MAX))
        );
        assert_eq!(U256::from(42_u128).to_u128(), Some(42));
        assert_eq!(U256 { high: 1, low: 0 }.to_u128(), None);
        assert_eq!(I256::from(-42_i128).to_i128(), Some(-42));
    }

    #[test]
    fn checked_arithmetic_and_exact_shifts_cover_all_overflow_paths() {
        assert_eq!(U256::MAX.checked_add(U256::from_u128(1)), None);
        assert_eq!(
            U256 {
                high: u128::MAX,
                low: 0,
            }
            .checked_add(U256 { high: 1, low: 0 }),
            None
        );
        assert_eq!(
            U256::from_u128(u128::MAX).checked_add(U256::from_u128(1)),
            Some(U256 { high: 1, low: 0 })
        );
        assert_eq!(U256::ZERO.checked_sub(U256::from_u128(1)), None);
        assert_eq!(U256::ZERO.checked_sub(U256 { high: 1, low: 0 }), None);
        assert_eq!(
            U256 { high: 1, low: 0 }.checked_sub(U256::from_u128(1)),
            Some(U256::from_u128(u128::MAX))
        );
        assert_eq!(U256::ZERO.leading_zeros(), 256);
        assert_eq!(U256 { high: 1, low: 0 }.leading_zeros(), 127);
        assert_eq!(U256::from_u128(5).shl_exact(0), Some(U256::from_u128(5)));
        assert_eq!(
            U256::from_u128(1).shl_exact(255),
            Some(U256 {
                high: 1 << 127,
                low: 0,
            })
        );
        assert_eq!(U256::from_u128(2).shl_exact(255), None);
        assert_eq!(
            U256::from_u128(3).shl_exact(127),
            Some(U256 {
                high: 1,
                low: 1 << 127,
            })
        );
        assert_eq!(U256::ZERO.shl_exact(1_000), Some(U256::ZERO));
        assert_eq!(U256::MAX.checked_mul_u128(2), None);
        // `high.high == 0`, but `high.low + low.high` overflows `u128`.
        assert_eq!(
            U256 {
                high: u128::MAX / 3,
                low: u128::MAX,
            }
            .checked_mul_u128(3),
            None
        );
        assert_eq!(
            U256 { high: 1, low: 0 }.checked_mul_u128(3),
            Some(U256 { high: 3, low: 0 })
        );
    }

    #[test]
    fn signed_addition_narrowing_and_magnitudes_hold_across_signs() {
        assert_eq!(
            I256::from_i128(-1),
            I256 {
                high: -1,
                low: u128::MAX,
            }
        );
        assert_eq!(I256::from_i128(-1).to_i128(), Some(-1));
        assert_eq!(I256::from_i128(0).to_i128(), Some(0));
        assert_eq!(I256::from_i128(i128::MIN).to_i128(), Some(i128::MIN));
        let past = I256::from_i128(i128::MAX)
            .checked_add(I256::from_i128(1))
            .unwrap();
        assert_eq!(
            past,
            I256 {
                high: 0,
                low: 1 << 127,
            }
        );
        assert_eq!(past.to_i128(), None);
        let below = I256::from_i128(i128::MIN)
            .checked_add(I256::from_i128(-1))
            .unwrap();
        assert_eq!(below.to_i128(), None);
        assert_eq!(below.unsigned_abs(), U256::from_u128((1 << 127) + 1));
        assert_eq!(
            I256::from_i128(5).checked_add(I256::from_i128(-7)),
            Some(I256::from_i128(-2))
        );
        assert_eq!(I256::MAX.checked_add(I256::from_i128(1)), None);
        assert_eq!(
            I256 {
                high: i128::MAX,
                low: 0,
            }
            .checked_add(I256 { high: 1, low: 0 }),
            None
        );
        assert_eq!(I256::MIN.checked_add(I256::from_i128(-1)), None);
        // Carry from `low` lifts `i128::MIN - 1` back to `i128::MIN`.
        assert_eq!(
            I256 {
                high: i128::MIN,
                low: 1,
            }
            .checked_add(I256::from_i128(-1)),
            Some(I256::MIN)
        );
        assert_eq!(I256::MIN.checked_add(I256::MAX), Some(I256::from_i128(-1)));
        assert_eq!(I256::from_i128(-7).unsigned_abs(), U256::from_u128(7));
        assert_eq!(
            I256::from_i128(i128::MIN).unsigned_abs(),
            U256::from_u128(1 << 127)
        );
        assert_eq!(
            I256::MIN.unsigned_abs(),
            U256 {
                high: 1 << 127,
                low: 0,
            }
        );
        assert_eq!(
            I256::MAX.unsigned_abs(),
            U256 {
                high: u128::MAX >> 1,
                low: u128::MAX,
            }
        );
        assert!(I256::MIN < below && below < I256::from_i128(-1));
        assert!(I256::from_i128(-1) < I256::ZERO && I256::ZERO < past && past < I256::MAX);
    }

    #[test]
    fn bounded_quotient_floors_up_to_requested_bits() {
        fn quotient(numerator: U256, denominator: U256, bits: u32) -> (u64, U256) {
            let mut operands = [numerator, denominator];
            let quotient = bounded_quotient(&mut operands, bits);
            assert_eq!(operands[1], denominator);
            (quotient, operands[0])
        }
        let ten = U256::from_u128(10);
        assert_eq!(
            quotient(U256::from_u128(99), ten, 32),
            (9, U256::from_u128(9))
        );
        assert_eq!(quotient(U256::from_u128(100), ten, 32), (10, U256::ZERO));
        assert_eq!(
            quotient(U256::from_u128((10 << 32) - 1), ten, 32),
            (u64::from(u32::MAX), U256::from_u128(9))
        );
        let huge = U256 {
            high: 1 << 100,
            low: 7,
        };
        assert_eq!(quotient(huge, huge, 32), (1, U256::ZERO));
        assert_eq!(
            quotient(U256::from_u128(5), huge, 32),
            (0, U256::from_u128(5))
        );
        assert_eq!(
            quotient(U256::from_u128(5), ten, 0),
            (0, U256::from_u128(5))
        );
    }

    #[test]
    fn wrapping_helpers_agree_in_range_and_wrap_modulo_2_256() {
        let a = U256 {
            high: 3,
            low: u128::MAX,
        };
        let one = U256::from_u128(1);
        assert_eq!(a.wrapping_add(one), a.checked_add(one).unwrap());
        assert_eq!(
            a.wrapping_sub(U256 {
                high: 1,
                low: u128::MAX,
            }),
            U256 { high: 2, low: 0 }
        );
        assert_eq!(a.wrapping_shl(5), a.shl_exact(5).unwrap());
        assert_eq!(a.wrapping_shl(0), a);
        assert_eq!(U256::MAX.wrapping_add(one), U256::ZERO);
        assert_eq!(U256::ZERO.wrapping_sub(one), U256::MAX);
        assert_eq!(
            U256 {
                high: 1 << 127,
                low: 1 << 127,
            }
            .wrapping_shl(1),
            U256 { high: 1, low: 0 }
        );
    }
}
