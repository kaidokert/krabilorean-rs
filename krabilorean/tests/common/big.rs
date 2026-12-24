//! Arbitrary-precision integers for oracles whose terms exceed `i128`.

use std::cmp::Ordering;

/// A signed arbitrary-precision integer: a sign and little-endian `u32` limbs without trailing
/// zeros. Zero has no limbs and is never negative.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Big {
    pub negative: bool,
    pub limbs: Vec<u32>,
}

impl Big {
    pub fn zero() -> Self {
        Self {
            negative: false,
            limbs: Vec::new(),
        }
    }

    pub fn from_u128(mut value: u128) -> Self {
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

    pub fn from_i128(value: i128) -> Self {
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

    /// `left - right` for `left >= right`.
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

    pub fn add(&self, other: &Self) -> Self {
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

    pub fn negated(&self) -> Self {
        Self {
            negative: !self.negative,
            limbs: self.limbs.clone(),
        }
        .normalized()
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.add(&other.negated())
    }

    pub fn mul(&self, other: &Self) -> Self {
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

    pub fn pow(&self, power: u32) -> Self {
        (0..power).fold(Self::from_u128(1), |product, _| product.mul(self))
    }

    pub fn mul_power_of_two(&self, bits: u32) -> Self {
        let mut limbs = vec![0_u32; (bits / 32) as usize];
        limbs.extend_from_slice(&self.limbs);
        let shifted = Self {
            negative: self.negative,
            limbs,
        };
        shifted.mul(&Self::from_u128(1 << (bits % 32)))
    }

    /// Exact division by a small positive divisor; panics on a remainder.
    pub fn exact_div(&self, divisor: u32) -> Self {
        let mut out = vec![0_u32; self.limbs.len()];
        let mut remainder = 0_u64;
        for index in (0..self.limbs.len()).rev() {
            let value = (remainder << 32) | u64::from(self.limbs[index]);
            out[index] = (value / u64::from(divisor)) as u32;
            remainder = value % u64::from(divisor);
        }
        assert_eq!(
            remainder, 0,
            "the dividend is not a multiple of the divisor"
        );
        Self {
            negative: self.negative,
            limbs: out,
        }
        .normalized()
    }

    pub fn to_u128(&self) -> Option<u128> {
        if self.negative || self.limbs.len() > 4 {
            return None;
        }
        Some(
            self.limbs
                .iter()
                .rev()
                .fold(0_u128, |value, &limb| (value << 32) | u128::from(limb)),
        )
    }

    /// Bit length of the magnitude.
    pub fn bits(&self) -> u32 {
        self.limbs
            .last()
            .map_or(0, |top| 32 * self.limbs.len() as u32 - top.leading_zeros())
    }

    pub fn compare(&self, other: &Self) -> Ordering {
        match (self.negative, other.negative) {
            (false, true) => Ordering::Greater,
            (true, false) => Ordering::Less,
            (false, false) => Self::compare_magnitude(&self.limbs, &other.limbs),
            (true, true) => Self::compare_magnitude(&other.limbs, &self.limbs),
        }
    }
}
