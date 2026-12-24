//! Online five-marker piecewise-parabolic quantile estimator in signed Q16 raw sample units.

use core::marker::PhantomData;
use core::num::{NonZeroU64, NonZeroU128};

use super::Slot;
use crate::distribution::Quantile;
use crate::metadata::{
    Complexity, ComposedId, Descriptor, FieldShape, FieldUnit, History, JAIN_CHLAMTAC_P2_1985,
    P2QuantileDescriptor, Representation, word_id,
};
use crate::policy::CounterWord;
use crate::sample::SampleWord;
use crate::{Error, Quality};

c0nst::c0nst! {
    /// Sealed integer or fixed-point sample word accepted by [`P2Quantile`].
    pub c0nst trait P2Word: [c0nst] SampleWord + [c0nst] crate::sealed::P2Word {}
}

macro_rules! impl_p2_word {
    ($([$($generics:tt)*] $word:ty),* $(,)?) => {$(
        c0nst::c0nst! {
            c0nst impl<$($generics)*> crate::sealed::P2Word for $word {}
            c0nst impl<$($generics)*> P2Word for $word {}
        }
    )*};
}

impl_p2_word!(
    [] i8, [] i16, [] i32, [] u8, [] u16, [] u32,
    [Frac: const_fixed::types::extra::LeEqU8] const_fixed::FixedI8<Frac>,
    [Frac: const_fixed::types::extra::LeEqU16] const_fixed::FixedI16<Frac>,
    [Frac: const_fixed::types::extra::LeEqU32] const_fixed::FixedI32<Frac>,
    [Frac: const_fixed::types::extra::LeEqU8] const_fixed::FixedU8<Frac>,
    [Frac: const_fixed::types::extra::LeEqU16] const_fixed::FixedU16<Frac>,
    [Frac: const_fixed::types::extra::LeEqU32] const_fixed::FixedU32<Frac>,
);

word_id!(
    P2Id<S: SampleWord, C: CounterWord>,
    "org.krabilorean/online/p2-quantile",
    [S::NAME, "-", C::NAME, "-q16"],
    "v2"
);

/// Semantic descriptor for a five-marker P² quantile estimator of `S` counted in `C`.
pub const fn p2_quantile_descriptor<S: P2Word, C: CounterWord>() -> Descriptor {
    Descriptor {
        id: ComposedId::<P2Id<S, C>>::ID,
        history: History::Cumulative,
        representation: Representation::SignedQ {
            fractional_bits: 16,
        }
        .scaled(<S as SampleWord>::FRACTIONAL_BITS),
        minimum_samples: 1,
        complexity: Complexity::Constant,
        provenance: JAIN_CHLAMTAC_P2_1985,
        unit: FieldUnit::Sample,
        shape: &FieldShape::Scalar,
    }
}

/// Five-marker state of [`P2Quantile`] once `samples >= 5`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct P2Markers<C: CounterWord> {
    /// Ordered marker heights in signed `Q16` raw sample units ([`P2QuantileSnapshot::fractional_bits`] in sample units).
    pub heights_q16: [i64; 5],
    /// Strictly increasing 1-based marker positions (`1 == positions[0] < ... < positions[4] == samples`).
    pub positions: [C::NonZero; 5],
}

const _: () = assert!(
    core::mem::size_of::<Option<P2Markers<u8>>>() == core::mem::size_of::<P2Markers<u8>>()
        && core::mem::size_of::<Option<P2Markers<u16>>>() == core::mem::size_of::<P2Markers<u16>>()
        && core::mem::size_of::<Option<P2Markers<u32>>>() == core::mem::size_of::<P2Markers<u32>>()
        && core::mem::size_of::<Option<P2Markers<u64>>>() == core::mem::size_of::<P2Markers<u64>>()
);

/// Non-empty [`P2Quantile`] estimate and five-marker state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct P2QuantileSnapshot<C: CounterWord> {
    /// Accepted sample count.
    pub samples: C::NonZero,
    /// Configured open-interval target quantile (`0 < quantile < 1`).
    pub quantile: Quantile,
    /// Quantile estimate in signed Q`fractional_bits` (`Q16` raw sample units).
    pub estimate_q16: i64,
    /// Five-marker grid once `samples >= 5`, or `None` during samples `1..=4`.
    pub markers: Option<P2Markers<C>>,
    /// Fractional bits of `estimate_q16` and [`P2Markers::heights_q16`] in sample units (`16` plus [`SampleWord::FRACTIONAL_BITS`]).
    pub fractional_bits: u32,
    /// [`Quality::Complete`] through sample `5` and [`Quality::Approximate`] afterward.
    pub quality: Quality,
}

const _: () = assert!(
    core::mem::size_of::<Option<P2QuantileSnapshot<u8>>>()
        == core::mem::size_of::<P2QuantileSnapshot<u8>>()
        && core::mem::size_of::<Option<P2QuantileSnapshot<u16>>>()
            == core::mem::size_of::<P2QuantileSnapshot<u16>>()
        && core::mem::size_of::<Option<P2QuantileSnapshot<u32>>>()
            == core::mem::size_of::<P2QuantileSnapshot<u32>>()
        && core::mem::size_of::<Option<P2QuantileSnapshot<u64>>>()
            == core::mem::size_of::<P2QuantileSnapshot<u64>>()
);

/// Path-dependent five-marker piecewise-parabolic streaming quantile estimator with checked `C` positions.
///
/// ```
/// use krabilorean::distribution::Quantile;
/// use krabilorean::online::P2Quantile;
///
/// let mut median = P2Quantile::<u32, u32>::new(Quantile::new(1, 2)?)?;
/// for sample in [4_000_000_000_u32, 7, 3_000_000_000, 12, 5] {
///     median.update(sample)?;
/// }
/// let snap = median.snapshot().expect("non-empty");
/// assert_eq!(snap.estimate_q16, 12 << 16);
/// # Ok::<(), krabilorean::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct P2Quantile<C: CounterWord, S> {
    quantile: Quantile,
    samples: C,
    markers_q16: [i64; 5],
    positions: [C::NonZero; 5],
    word: PhantomData<fn() -> S>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct P2QuantileDelta<C: CounterWord, S>(P2Quantile<C, S>);

impl<C: CounterWord, S: P2Word> P2Quantile<C, S> {
    /// Creates an empty estimator for `0 < quantile < 1`, rejecting `0` or `1` with [`Error::InvalidConfiguration`].
    pub const fn new(quantile: Quantile) -> Result<Self, Error> {
        const { assert!(S::BITS <= 32) };
        let numerator = quantile.numerator();
        let denominator = quantile.denominator().get();
        if numerator == 0 || numerator == denominator {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            quantile,
            samples: C::ZERO,
            markers_q16: [0; 5],
            positions: <C as crate::sealed::CounterWord>::ONE_TO_FIVE,
            word: PhantomData,
        })
    }

    /// Returns the configured open-interval target quantile.
    #[inline]
    pub const fn quantile(&self) -> Quantile {
        self.quantile
    }

    /// Clears all sample and marker state while retaining [`Self::quantile`].
    pub const fn reset(&mut self) {
        self.samples = C::ZERO;
        self.markers_q16 = [0; 5];
        self.positions = <C as crate::sealed::CounterWord>::ONE_TO_FIVE;
    }

    /// Semantic descriptor including this estimator's configured target quantile.
    pub const fn descriptor(&self) -> P2QuantileDescriptor {
        P2QuantileDescriptor {
            profile: const { p2_quantile_descriptor::<S, C>() },
            quantile: self.quantile,
        }
    }
}

#[derive(Clone, Copy)]
enum Step {
    Up,
    Down,
}

impl Step {
    #[inline(always)]
    const fn sign(self) -> i128 {
        match self {
            Self::Up => 1,
            Self::Down => -1,
        }
    }
}

#[inline(always)]
const fn divide_nearest<const NARROW: bool>(numerator: i128, denominator: NonZeroU128) -> i128 {
    let divisor = denominator.get();
    let (quotient, remainder) = if NARROW
        && numerator >= i64::MIN as i128
        && numerator <= i64::MAX as i128
        && divisor <= i64::MAX as u128
    {
        let n = numerator.unsigned_abs() as u64;
        let d = divisor as u64;
        ((n / d) as u128, (n % d) as u128)
    } else {
        crate::arithmetic::divide_u128(numerator.unsigned_abs(), denominator)
    };
    // `remainder < divisor`; rounding up requires `remainder >= 1`, so `divisor >= 2` and `quotient <= 2^126`.
    let rounded = quotient + (remainder >= divisor - remainder) as u128;
    if numerator < 0 {
        0_i128.wrapping_sub_unsigned(rounded)
    } else {
        rounded as i128
    }
}

#[inline(always)]
const fn parabolic<const NARROW: bool>(
    [q1, q2, q3]: [i64; 3],
    below: NonZeroU64,
    above: NonZeroU64,
    step: Step,
) -> Result<i64, Error> {
    let (q1, q2, q3) = (q1 as i128, q2 as i128, q3 as i128);
    let left = below.get() as i128;
    let right = above.get() as i128;
    let d = step.sign();
    // `left + d <= 2^64` and `0 <= q3 - q2 < 2^48`, so `(left + d) * (q3 - q2) < 2^112`.
    let Some(first) = ((left + d) * (q3 - q2)).checked_mul(left) else {
        return Err(Error::Overflow);
    };
    // `right - d <= 2^64` and `0 <= q2 - q1 < 2^48`, so `(right - d) * (q2 - q1) < 2^112`.
    let Some(second) = ((right - d) * (q2 - q1)).checked_mul(right) else {
        return Err(Error::Overflow);
    };
    let Some(sum) = first.checked_add(second) else {
        return Err(Error::Overflow);
    };
    let numerator = match step {
        Step::Up => sum,
        Step::Down => -sum,
    };
    let span = (below.get() as u128) + (above.get() as u128);
    let pair = (above.get() as u128) * (below.get() as u128);
    let Some(denom_raw) = pair.checked_mul(span) else {
        return Err(Error::Overflow);
    };
    // `span >= 2`, `above >= 1`, and `below >= 1`, so `denom_raw >= 2`.
    let denominator = NonZeroU128::MIN.saturating_add(denom_raw - 1);
    let adjustment = divide_nearest::<NARROW>(numerator, denominator);
    // `|adjustment| <= q3 - q1 < 2^48`, so `|q2 + adjustment| < 2^49 < i64::MAX`.
    Ok((q2 + adjustment) as i64)
}

#[inline(always)]
const fn linear<const NARROW: bool>(current: i64, adjacent: i64, spacing: NonZeroU64) -> i64 {
    let numerator = (adjacent as i128) - (current as i128);
    let divisor = NonZeroU128::MIN.saturating_add((spacing.get() - 1) as u128);
    let adjustment = divide_nearest::<NARROW>(numerator, divisor);
    ((current as i128) + adjustment) as i64
}

#[inline(always)]
const fn insert_warmup(markers: &mut [i64; 5], retained: u64, sample_q16: i64) {
    let [m0, m1, m2, m3, m4] = markers;
    let mut v = sample_q16;
    if retained == 0 {
        *m0 = v;
        return;
    }
    if v < *m0 {
        core::mem::swap(&mut v, m0);
    }
    if retained == 1 {
        *m1 = v;
        return;
    }
    if v < *m1 {
        core::mem::swap(&mut v, m1);
    }
    if retained == 2 {
        *m2 = v;
        return;
    }
    if v < *m2 {
        core::mem::swap(&mut v, m2);
    }
    if retained == 3 {
        *m3 = v;
        return;
    }
    if v < *m3 {
        core::mem::swap(&mut v, m3);
    }
    *m4 = v;
}

c0nst::c0nst! {
    /// The direction marker `MARKER` (1 to 3) moves in, if any.
    #[inline(always)]
    c0nst fn marker_step<C: [c0nst] CounterWord, const MARKER: usize>(
        desired_denominator: u128,
        desired: u128,
        positions: &[C::NonZero; 5],
    ) -> Option<Step> {
        let [p0, p1, p2, p3, p4] = *positions;
        let (lower_pos, pos, upper_pos) = match MARKER {
            1 => (p0, p1, p2),
            2 => (p1, p2, p3),
            _ => (p2, p3, p4),
        };
        let p_low = C::nonzero_get(lower_pos).to_u64();
        let p_cur = C::nonzero_get(pos).to_u64();
        let p_high = C::nonzero_get(upper_pos).to_u64();
        // `desired < 2^97` and `p_cur * desired_denominator < 2^97`, so both fit `i128`.
        let actual_scaled = (p_cur as u128) * desired_denominator;
        let delta = (desired as i128) - (actual_scaled as i128);
        let threshold = desired_denominator as i128;
        if delta >= threshold && p_high - p_cur > 1 {
            Some(Step::Up)
        } else if delta <= -threshold && p_cur - p_low > 1 {
            Some(Step::Down)
        } else {
            None
        }
    }

    /// Moves marker `MARKER` (1 to 3) one position in `step`'s direction, to its parabolic height
    /// or, when that leaves the neighbours, its linear one.
    #[cfg_attr(target_arch = "avr", inline(never))]
    #[cfg_attr(not(target_arch = "avr"), inline(always))]
    #[allow(clippy::question_mark)]
    c0nst fn adjust_marker<const NARROW: bool, C: [c0nst] CounterWord, const MARKER: usize>(
        markers: &mut [i64; 5],
        positions: &mut [C::NonZero; 5],
        step: Step,
    ) -> Result<(), Error> {
        // Out-of-line &mut workaround for AVR code-size and stack-arg bug (llvm#240184).
        let [m0, m1, m2, m3, m4] = markers;
        let [p0, p1, p2, p3, p4] = positions;
        let (lower_marker, marker, upper_marker, lower_pos, pos, upper_pos) = match MARKER {
            1 => (*m0, m1, *m2, *p0, p1, *p2),
            2 => (*m1, m2, *m3, *p1, p2, *p3),
            _ => (*m2, m3, *m4, *p2, p3, *p4),
        };
        let p_low = C::nonzero_get(lower_pos).to_u64();
        let p_cur = C::nonzero_get(*pos).to_u64();
        let p_high = C::nonzero_get(upper_pos).to_u64();
        // `1 <= p_low < p_cur < p_high`, so both spacings are `>= 1`.
        let above = NonZeroU64::MIN.saturating_add(p_high - p_cur - 1);
        let below = NonZeroU64::MIN.saturating_add(p_cur - p_low - 1);
        let candidate = match parabolic::<NARROW>([lower_marker, *marker, upper_marker], below, above, step) {
            Ok(candidate) => candidate,
            Err(error) => return Err(error),
        };
        *marker = if candidate > lower_marker && candidate < upper_marker {
            candidate
        } else {
            match step {
                Step::Up => linear::<NARROW>(*marker, upper_marker, above),
                Step::Down => linear::<NARROW>(*marker, lower_marker, below),
            }
        };
        *pos = match step {
            Step::Up => <C as crate::sealed::CounterWord>::step_up_bounded(*pos),
            Step::Down => <C as crate::sealed::CounterWord>::step_down_bounded(*pos),
        };
        Ok(())
    }

    #[inline(always)]
    c0nst fn step_marker<const NARROW: bool, C: [c0nst] CounterWord, const MARKER: usize>(
        desired_denominator: u128,
        desired: u128,
        markers: &mut [i64; 5],
        positions: &mut [C::NonZero; 5],
    ) -> Result<(), Error> {
        match marker_step::<C, MARKER>(desired_denominator, desired, positions) {
            Some(step) => adjust_marker::<NARROW, C, MARKER>(markers, positions, step),
            None => Ok(()),
        }
    }

    #[inline(always)]
    #[allow(clippy::question_mark)]
    c0nst fn advance_q16<const NARROW: bool, C: [c0nst] CounterWord>(
        quantile: Quantile,
        samples: &mut C,
        markers: &mut [i64; 5],
        positions: &mut [C::NonZero; 5],
        sample_q16: i64,
    ) -> Result<(), Error> {
        let Some(next_samples) = (*samples).checked_add(C::ONE) else {
            return Err(Error::Overflow);
        };
        let retained = (*samples).to_u64();
        if retained < 5 {
            insert_warmup(markers, retained, sample_q16);
            *samples = next_samples;
            return Ok(());
        }

        // `retained <= 2^64 - 2` and `q < d < 2^32`, so `d1 < d2 < d3 < 2 * d * (retained + 1) < 2^97`.
        let q = quantile.numerator() as u128;
        let d = quantile.denominator().get() as u128;
        let desired_denominator = 2 * d;
        let rq = (retained as u128) * q;
        let d1 = desired_denominator + rq;
        let d2 = desired_denominator + 2 * rq;
        // Add in `u64` with carry for AVR `u128` constant-add bug (llvm#240185).
        let (low, carry) = retained.overflowing_add(2);
        let d3 = ((low as u128) | ((carry as u128) << 64)) * d + rq;

        let [m0, m1, m2, m3, m4] = markers;
        let k = if sample_q16 < *m0 {
            *m0 = sample_q16;
            0_u8
        } else if sample_q16 >= *m4 {
            *m4 = sample_q16;
            3_u8
        } else if sample_q16 < *m1 {
            0_u8
        } else if sample_q16 < *m2 {
            1_u8
        } else if sample_q16 < *m3 {
            2_u8
        } else {
            3_u8
        };

        // `1 == p0 < p1 < p2 < p3 < p4 == samples < C::MAX`, so incrementing `(k + 1)..5` stays `<= C::MAX`.
        let [_, p1, p2, p3, p4] = positions;
        if k == 0 {
            *p1 = <C as crate::sealed::CounterWord>::step_up_bounded(*p1);
        }
        if k <= 1 {
            *p2 = <C as crate::sealed::CounterWord>::step_up_bounded(*p2);
        }
        if k <= 2 {
            *p3 = <C as crate::sealed::CounterWord>::step_up_bounded(*p3);
        }
        *p4 = <C as crate::sealed::CounterWord>::step_up_bounded(*p4);

        match step_marker::<NARROW, C, 1>(desired_denominator, d1, markers, positions) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        match step_marker::<NARROW, C, 2>(desired_denominator, d2, markers, positions) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        match step_marker::<NARROW, C, 3>(desired_denominator, d3, markers, positions) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        *samples = next_samples;
        Ok(())
    }

    #[cfg_attr(target_arch = "avr", inline(always))]
    #[cfg_attr(not(target_arch = "avr"), inline(never))]
    #[allow(clippy::question_mark)]
    c0nst fn ingest_q16<C: [c0nst] CounterWord>(
        quantile: Quantile,
        samples: &mut C,
        markers_q16: &mut [i64; 5],
        positions: &mut [C::NonZero; 5],
        sample_q16: i64,
    ) -> Result<(), Error> {
        // Out of line per counter word except on AVR (stack-arg bug llvm#240184).
        let mut next_samples = *samples;
        let mut next_markers = *markers_q16;
        let mut next_positions = *positions;
        match advance_q16::<true, C>(
            quantile,
            &mut next_samples,
            &mut next_markers,
            &mut next_positions,
            sample_q16,
        ) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        *samples = next_samples;
        *markers_q16 = next_markers;
        *positions = next_positions;
        Ok(())
    }

    impl<C: CounterWord, S: P2Word> P2Quantile<C, S> {
        /// Updates state transactionally (`±1` nearest-ties-away parabolic steps, linear fallback);
        /// returns [`Error::Overflow`] if `C` or `i128`/`u128` parabolic terms overflow.
        #[inline]
        pub c0nst fn update(&mut self, sample: S) -> Result<(), Error>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] P2Word,
        {
            ingest_q16::<C>(
                self.quantile,
                &mut self.samples,
                &mut self.markers_q16,
                &mut self.positions,
                sample.to_i64() << 16,
            )
        }

        /// Returns `None` when empty; reports sorted sample `floor(q * (samples - 1))` through sample `5`
        /// and `heights_q16[2]` from sample `6` onward.
        pub c0nst fn snapshot(&self) -> Option<P2QuantileSnapshot<C>>
        where
            C: [c0nst] CounterWord,
        {
            let Some(samples) = self.samples.into_nonzero() else {
                return None;
            };
            let n = C::nonzero_get(samples).to_u64();
            let (estimate_q16, quality) = if n <= 5 {
                // `1 <= n <= 5` and `0 < numerator < denominator`, so `scaled < 4 * den` and
                // `scaled / den`, the marker chosen below, is in `0..=3`.
                let scaled = (self.quantile.numerator() as u64) * (n - 1);
                let den = self.quantile.denominator().get() as u64;
                let [m0, m1, m2, m3, _] = self.markers_q16;
                let estimate = if scaled < den {
                    m0
                } else if scaled < 2 * den {
                    m1
                } else if scaled < 3 * den {
                    m2
                } else {
                    m3
                };
                (estimate, Quality::Complete)
            } else {
                let [_, _, m2, _, _] = self.markers_q16;
                (m2, Quality::Approximate)
            };
            Some(P2QuantileSnapshot {
                samples,
                quantile: self.quantile,
                estimate_q16,
                markers: if n >= 5 {
                    Some(P2Markers {
                        heights_q16: self.markers_q16,
                        positions: self.positions,
                    })
                } else {
                    None
                },
                fractional_bits: 16_u32.saturating_add(S::FRACTIONAL_BITS),
                quality,
            })
        }
    }

    c0nst impl<C, S> Slot<S> for P2Quantile<C, S>
    where
        C: [c0nst] CounterWord,
        S: [c0nst] P2Word,
    {
        type Delta = P2QuantileDelta<C, S>;
        type Snapshot<'a>
            = Option<P2QuantileSnapshot<C>>
        where
            Self: 'a;

        #[inline]
        #[allow(clippy::question_mark)]
        fn prepare(&self, sample: S) -> Result<Self::Delta, Error> {
            let mut next = *self;
            match advance_q16::<true, C>(
                next.quantile,
                &mut next.samples,
                &mut next.markers_q16,
                &mut next.positions,
                sample.to_i64() << 16,
            ) {
                Ok(()) => Ok(P2QuantileDelta(next)),
                Err(error) => Err(error),
            }
        }

        #[inline(always)]
        fn commit(&mut self, delta: Self::Delta) {
            *self = delta.0;
        }

        #[inline(always)]
        fn snapshot(&self) -> Self::Snapshot<'_> {
            P2Quantile::snapshot(self)
        }

        #[inline(always)]
        fn reset(&mut self) {
            P2Quantile::reset(self);
        }
    }
}

#[cfg(test)]
mod tests {
    use core::num::{NonZeroU32, NonZeroU64, NonZeroU128};

    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};

    use super::{P2Markers, P2Quantile, P2QuantileSnapshot, P2Word, Slot, divide_nearest};
    use crate::distribution::Quantile;
    use crate::policy::CounterWord;
    use crate::{Error, Quality};

    /// Independent rational `i128` oracle summing the two parabolic fractions separately.
    struct Oracle {
        p: (i128, i128),
        samples: u32,
        warmup: Vec<i128>,
        heights: [i128; 5],
        positions: [i128; 5],
        desired: [i128; 5],
    }

    fn round_away(numerator: i128, denominator: i128) -> i128 {
        let (numerator, denominator) = if denominator < 0 {
            (-numerator, -denominator)
        } else {
            (numerator, denominator)
        };
        let magnitude = (2 * numerator.abs() + denominator) / (2 * denominator);
        if numerator < 0 { -magnitude } else { magnitude }
    }

    impl Oracle {
        fn new(numerator: u32, denominator: u32) -> Self {
            let (q, d) = (i128::from(numerator), i128::from(denominator));
            Self {
                p: (q, d),
                samples: 0,
                warmup: Vec::new(),
                heights: [0; 5],
                positions: [1, 2, 3, 4, 5],
                desired: [2 * d, 2 * d + 4 * q, 2 * d + 8 * q, 6 * d + 4 * q, 10 * d],
            }
        }

        fn update(&mut self, x: i128) {
            self.samples += 1;
            if self.warmup.len() < 5 {
                self.warmup.push(x);
                self.warmup.sort();
                for (height, value) in self.heights.iter_mut().zip(&self.warmup) {
                    *height = value << 16;
                }
                return;
            }
            let x = x << 16;
            let h = &mut self.heights;
            let cell = if x < h[0] {
                h[0] = x;
                0
            } else if x >= h[4] {
                h[4] = x;
                3
            } else {
                (0..4).rev().find(|&i| h[i] <= x).unwrap()
            };
            for position in &mut self.positions[cell + 1..] {
                *position += 1;
            }
            let (q, d) = self.p;
            for (desired, step) in self.desired.iter_mut().zip([0, q, 2 * q, d + q, 2 * d]) {
                *desired += step;
            }
            for i in 1..4 {
                let (n, h) = (self.positions, self.heights);
                let behind = self.desired[i] - n[i] * 2 * d;
                let step: i128 = if behind >= 2 * d && n[i + 1] - n[i] > 1 {
                    1
                } else if behind <= -2 * d && n[i - 1] - n[i] < -1 {
                    -1
                } else {
                    continue;
                };
                let (a_num, a_den) = (
                    (n[i] - n[i - 1] + step) * (h[i + 1] - h[i]),
                    n[i + 1] - n[i],
                );
                let (b_num, b_den) = (
                    (n[i + 1] - n[i] - step) * (h[i] - h[i - 1]),
                    n[i] - n[i - 1],
                );
                let sum_num = a_num * b_den + b_num * a_den;
                let sum_den = a_den * b_den;
                let candidate = h[i] + round_away(step * sum_num, sum_den * (n[i + 1] - n[i - 1]));
                self.heights[i] = if h[i - 1] < candidate && candidate < h[i + 1] {
                    candidate
                } else {
                    let j = if step > 0 { i + 1 } else { i - 1 };
                    h[i] + round_away(step * (h[j] - h[i]), n[j] - n[i])
                };
                self.positions[i] += step;
            }
        }

        fn estimate(&self) -> i128 {
            if self.samples <= 5 {
                let (q, d) = self.p;
                let rank = q * (self.warmup.len() as i128 - 1) / d;
                self.warmup[rank as usize] << 16
            } else {
                self.heights[2]
            }
        }
    }

    const QUANTILES: [(u32, u32); 6] = [(1, 2), (1, 10), (3, 10), (9, 10), (1, 100), (999, 1000)];

    fn streams(min: i128, max: i128) -> Vec<Vec<i128>> {
        let span = max - min;
        let mid = min + span / 2;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = |len: usize| -> Vec<i128> {
            (0..len)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    min + i128::from(state >> 11) % (span + 1)
                })
                .collect()
        };
        let ramp = |len: i128| {
            (0..len)
                .map(|i| min + span * i / (len - 1))
                .collect::<Vec<_>>()
        };
        let mut regime = vec![min + span / 10; 300];
        regime.extend(vec![max - span / 10; 300]);
        let mut impulse = vec![mid; 200];
        impulse[100] = max;
        impulse[150] = min;
        vec![
            vec![max, min, max, min, max],
            vec![min; 5],
            vec![max; 5],
            vec![min, min, max, max, mid],
            vec![max, mid, min],
            (0..1000)
                .map(|i| if i % 2 == 0 { min } else { max })
                .collect(),
            vec![mid; 400],
            (0..400).map(|i| mid + i % 2).collect(),
            ramp(500),
            ramp(500).into_iter().rev().collect(),
            regime,
            impulse,
            random(2000),
        ]
    }

    fn check_word<S: P2Word>(
        values: &[i128],
        (numerator, denominator): (u32, u32),
        word: impl Fn(i128) -> S,
    ) -> Vec<P2QuantileSnapshot<u32>> {
        let quantile = Quantile::new(numerator, denominator).unwrap();
        let mut estimator = P2Quantile::<u32, S>::new(quantile).unwrap();
        assert_eq!(estimator.quantile(), quantile);
        assert_eq!(estimator.snapshot(), None);
        let mut oracle = Oracle::new(numerator, denominator);
        let (mut low, mut high) = (i128::MAX, i128::MIN);
        let mut snapshots = Vec::with_capacity(values.len());
        for (index, &value) in values.iter().enumerate() {
            estimator.update(word(value)).unwrap();
            oracle.update(value);
            low = low.min(value);
            high = high.max(value);
            let snapshot = estimator.snapshot().unwrap();
            let context = format!("p = {numerator}/{denominator}, sample {index}");
            assert_eq!(
                i128::from(snapshot.estimate_q16),
                oracle.estimate(),
                "{context}"
            );
            assert_eq!(snapshot.samples.get(), oracle.samples, "{context}");
            assert_eq!(
                snapshot.fractional_bits,
                16 + S::FRACTIONAL_BITS,
                "{context}"
            );
            if snapshot.samples.get() < 5 {
                assert_eq!(snapshot.markers, None, "{context}");
                assert_eq!(snapshot.quality, Quality::Complete, "{context}");
            } else {
                let markers = snapshot.markers.expect("five markers present");
                assert_eq!(
                    markers.heights_q16.map(i128::from),
                    oracle.heights,
                    "{context}"
                );
                assert_eq!(
                    markers.positions.map(|p| i128::from(p.get())),
                    oracle.positions,
                    "{context}"
                );
                assert_eq!(i128::from(markers.heights_q16[0]), low << 16, "{context}");
                assert_eq!(i128::from(markers.heights_q16[4]), high << 16, "{context}");
                assert!(markers.heights_q16.is_sorted(), "{context}");
                assert!(markers.positions.is_sorted_by(|a, b| a < b), "{context}");
                assert_eq!(markers.positions[0].get(), 1);
                assert_eq!(markers.positions[4], snapshot.samples);
                let expected_quality = if snapshot.samples.get() == 5 {
                    Quality::Complete
                } else {
                    Quality::Approximate
                };
                assert_eq!(snapshot.quality, expected_quality, "{context}");
            }
            let estimate = i128::from(snapshot.estimate_q16);
            assert!((low << 16..=high << 16).contains(&estimate), "{context}");
            snapshots.push(snapshot);
        }
        snapshots
    }

    #[test]
    fn every_word_matches_the_rational_oracle_and_agrees_on_shared_values() {
        macro_rules! run_word {
            ($word:ty, $raw:ty, $from:expr) => {{
                let (min, max) = (i128::from(<$raw>::MIN), i128::from(<$raw>::MAX));
                for values in streams(min, max) {
                    for quantile in QUANTILES {
                        check_word::<$word>(&values, quantile, |v| {
                            let f: fn($raw) -> $word = $from;
                            f(<$raw>::try_from(v).unwrap())
                        });
                    }
                }
            }};
        }
        run_word!(i8, i8, |v| v);
        run_word!(i16, i16, |v| v);
        run_word!(i32, i32, |v| v);
        run_word!(u8, u8, |v| v);
        run_word!(u16, u16, |v| v);
        run_word!(u32, u32, |v| v);
        run_word!(FixedI8<U4>, i8, FixedI8::from_bits);
        run_word!(FixedI16<U8>, i16, FixedI16::from_bits);
        run_word!(FixedI32<U16>, i32, FixedI32::from_bits);
        run_word!(FixedU8<U4>, u8, FixedU8::from_bits);
        run_word!(FixedU16<U8>, u16, FixedU16::from_bits);
        run_word!(FixedU32<U16>, u32, FixedU32::from_bits);

        let shared = streams(-128, 127).swap_remove(12);
        let i16_snaps = check_word::<i16>(&shared, (1, 2), |x| x as i16);
        assert_eq!(check_word::<i8>(&shared, (1, 2), |x| x as i8), i16_snaps);
        assert_eq!(check_word::<i32>(&shared, (1, 2), |x| x as i32), i16_snaps);
        let fixed_snaps =
            check_word::<FixedI8<U4>>(&shared, (1, 2), |x| FixedI8::from_bits(x as i8));
        assert!(fixed_snaps.iter().all(|s| s.fractional_bits == 20));
        assert_eq!(
            fixed_snaps
                .into_iter()
                .map(|s| P2QuantileSnapshot {
                    fractional_bits: 16,
                    ..s
                })
                .collect::<Vec<_>>(),
            i16_snaps
        );

        let unreduced_q = Quantile::new(1 << 30, 1 << 31).unwrap();
        let unreduced_snaps = check_word::<i16>(&shared, (1 << 30, 1 << 31), |x| x as i16);
        assert_eq!(
            unreduced_snaps
                .into_iter()
                .map(|s| P2QuantileSnapshot {
                    quantile: Quantile::new(1, 2).unwrap(),
                    ..s
                })
                .collect::<Vec<_>>(),
            i16_snaps
        );
        assert_eq!(unreduced_q.numerator(), 1 << 30);
    }

    /// At a 32-bit word the parabolic products reach far past `i64`: alternating extremes put the
    /// height differences near `2^48` with positions in the thousands.
    #[test]
    fn thirty_two_bit_extremes_stay_inside_the_wide_steps() {
        let values: Vec<i128> = (0..20_000)
            .map(|i| match i % 3 {
                0 => i128::from(i32::MIN),
                1 => i128::from(i32::MAX),
                _ => i128::from(i32::MAX) - i128::from(i as u32 * 7919 % 1_000_000),
            })
            .collect();
        let unsigned: Vec<i128> = values.iter().map(|x| x - i128::from(i32::MIN)).collect();
        for quantile in QUANTILES {
            check_word::<i32>(&values, quantile, |x| x as i32);
            check_word::<u32>(&unsigned, quantile, |x| x as u32);
        }
    }

    #[test]
    fn narrow_and_wide_nearest_divisions_agree_across_boundaries() {
        fn wide(numerator: i128, denominator: u128) -> i128 {
            let n = numerator.unsigned_abs();
            let (q, r) = (n / denominator, n % denominator);
            let rounded = q + u128::from(r >= denominator - r);
            if numerator < 0 {
                0_i128.wrapping_sub_unsigned(rounded)
            } else {
                rounded as i128
            }
        }
        let (min, max) = (i128::from(i64::MIN), i128::from(i64::MAX));
        let edges = [
            0,
            1,
            -1,
            2,
            -2,
            3,
            -3,
            7,
            -7,
            1 << 32,
            -(1 << 32),
            max - 1,
            max,
            max + 1,
            min + 1,
            min,
            min - 1,
            1 << 100,
            -(1 << 100),
            (1 << 112) + 3,
            -(1 << 112) - 3,
            i128::MIN,
            i128::MAX,
        ];
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut values = edges.to_vec();
        for _ in 0..400 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let magnitude = state % 120;
            let value = i128::from(state >> 1) >> (63 - magnitude.min(63));
            values.push(if state & 1 == 0 { value } else { -value });
            values.push(i128::from(state as i64) << (magnitude / 2));
        }
        for &numerator in &values {
            for &denominator in &edges {
                let Some(divisor) = NonZeroU128::new(denominator.unsigned_abs()) else {
                    continue;
                };
                let expected = wide(numerator, divisor.get());
                assert_eq!(divide_nearest::<true>(numerator, divisor), expected);
                assert_eq!(divide_nearest::<false>(numerator, divisor), expected);
            }
        }
    }

    fn u64_at<S: P2Word>(
        quantile: Quantile,
        positions: [u64; 5],
        heights_q16: [i64; 5],
    ) -> P2Quantile<u64, S> {
        let mut estimator = P2Quantile::<u64, S>::new(quantile).expect("valid");
        estimator.samples = positions[4];
        estimator.positions = positions.map(|p| NonZeroU64::new(p).unwrap());
        estimator.markers_q16 = heights_q16;
        estimator
    }

    fn u64_median_at<S: P2Word>(positions: [u64; 5], heights_q16: [i64; 5]) -> P2Quantile<u64, S> {
        u64_at(Quantile::new(1, 2).expect("valid"), positions, heights_q16)
    }

    fn long_run_word<S: P2Word>(
        numerator: u32,
        denominator: u32,
        samples: u32,
        heights: [i64; 5],
    ) -> P2Quantile<u32, S> {
        let quantile = Quantile::new(numerator, denominator).expect("valid");
        let mut estimator = P2Quantile::<u32, S>::new(quantile).expect("valid");
        let (q, d, r) = (
            u128::from(numerator),
            u128::from(denominator),
            u128::from(samples - 1),
        );
        let desired = [
            2 * d,
            2 * d + r * q,
            2 * d + 2 * r * q,
            (r + 2) * d + r * q,
            2 * d * (r + 1),
        ];
        estimator.samples = samples;
        estimator.positions = desired.map(|num| NonZeroU32::new((num / (2 * d)) as u32).unwrap());
        assert!(estimator.positions.is_sorted_by(|a, b| a < b));
        estimator.markers_q16 = heights.map(|value| value << 16);
        estimator
    }

    #[test]
    fn invalid_quantiles_counter_limits_and_parabolic_overflows_are_transactional() {
        assert_eq!(
            P2Quantile::<u32, i16>::new(Quantile::new(0, 4).unwrap()),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            P2Quantile::<u32, i16>::new(Quantile::new(4, 4).unwrap()),
            Err(Error::InvalidConfiguration)
        );

        fn check_counter_limit<C: CounterWord>() {
            let mut est = P2Quantile::<C, i16>::new(Quantile::new(1, 2).unwrap()).unwrap();
            for step in 0..C::MAX.to_u64() {
                est.update((step % 23) as i16 - 11).unwrap();
            }
            let full = est;
            assert_eq!(est.update(7), Err(Error::Overflow));
            assert_eq!(est, full);
            let snap = est.snapshot().unwrap();
            assert_eq!(C::nonzero_get(snap.samples), C::MAX);
            assert_eq!(C::nonzero_get(snap.markers.unwrap().positions[4]), C::MAX);
        }
        check_counter_limit::<u8>();
        check_counter_limit::<u16>();

        fn check_u32_limit<S: P2Word>(heights: [i64; 5], sample: S) {
            let mut est = long_run_word::<S>(1, 2, u32::MAX - 1, heights);
            est.positions[2] = NonZeroU32::new(est.positions[2].get() - 1).unwrap();
            est.update(sample).unwrap();
            let snap = est.snapshot().unwrap();
            assert_eq!(snap.samples.get(), u32::MAX);
            assert!(snap.markers.unwrap().heights_q16.is_sorted());
            let before = est;
            assert_eq!(est.update(sample), Err(Error::Overflow));
            assert_eq!(est, before);
            assert_eq!(
                <P2Quantile<u32, S> as Slot<S>>::prepare(&est, sample),
                Err(Error::Overflow)
            );
        }
        check_u32_limit::<i32>(
            [
                i64::from(i32::MIN),
                -1_000_000,
                0,
                1_000_000,
                i64::from(i32::MAX),
            ],
            0,
        );
        check_u32_limit::<u32>(
            [0, 1, 1 << 31, u32::MAX as i64 - 1, u32::MAX as i64],
            1 << 31,
        );

        let denominator = 1_u32 << 31;
        let mut reduced = long_run_word::<i16>(1, 2, u32::MAX - 1, [-32768, -10, 0, 10, 32767]);
        let mut unreduced = long_run_word::<i16>(
            denominator / 2,
            denominator,
            u32::MAX - 1,
            [-32768, -10, 0, 10, 32767],
        );
        reduced.positions[2] = NonZeroU32::new(reduced.positions[2].get() - 1).unwrap();
        unreduced.positions[2] = NonZeroU32::new(unreduced.positions[2].get() - 1).unwrap();
        reduced.update(0).unwrap();
        unreduced.update(0).unwrap();
        assert_eq!(unreduced.samples, u32::MAX);
        assert_eq!(
            P2QuantileSnapshot {
                quantile: reduced.quantile(),
                ..unreduced.snapshot().unwrap()
            },
            reduced.snapshot().unwrap()
        );

        let big_denom = u32::MAX;
        let mut max_denom = long_run_word::<i16>(
            big_denom / 2,
            big_denom,
            u32::MAX - 1,
            [-32768, -10, 0, 10, 32767],
        );
        max_denom.update(0).unwrap();
        assert_eq!(max_denom.samples, u32::MAX);
        let before_max = max_denom;
        assert_eq!(max_denom.update(0), Err(Error::Overflow));
        assert_eq!(max_denom, before_max);

        let spacing = 1_u64 << 33;
        let wide_positions = [
            1,
            1 + spacing,
            1 + 2 * spacing - 1,
            1 + 3 * spacing,
            1 + 4 * spacing,
        ];
        let wide_heights = [0, 1 << 16, 2 << 16, 3 << 16, 4 << 16];
        let mut wide_ok = u64_median_at::<i16>(wide_positions, wide_heights);
        let mut wide_unreduced = u64_at::<i16>(
            Quantile::new(1 << 30, 1 << 31).unwrap(),
            wide_positions,
            wide_heights,
        );
        wide_ok.update(2).unwrap();
        wide_unreduced.update(2).unwrap();
        let wide_snap = wide_ok.snapshot().unwrap();
        assert!(wide_snap.samples.get() > u64::from(u32::MAX));
        assert_eq!(
            wide_snap.markers.unwrap().positions[2].get(),
            1 + 2 * spacing
        );
        assert_eq!(
            P2QuantileSnapshot {
                quantile: wide_ok.quantile(),
                ..wide_unreduced.snapshot().unwrap()
            },
            wide_snap
        );

        let min_q16 = i64::from(i32::MIN) << 16;
        let max_q16 = i64::from(i32::MAX) << 16;

        let mut first_ovf = u64_median_at::<i32>(
            [1, (1 << 45) + 1, (1 << 45) + 3, (1 << 45) + 5, 1 << 60],
            [min_q16, min_q16, max_q16, max_q16, max_q16],
        );
        let before = first_ovf;
        assert_eq!(first_ovf.update(0), Err(Error::Overflow));
        assert_eq!(first_ovf, before);

        let mut second_ovf = u64_median_at::<i32>(
            [1, 2, (1 << 45) + 2, (1 << 45) + 4, 1 << 60],
            [min_q16, max_q16, max_q16, max_q16, max_q16],
        );
        let before = second_ovf;
        assert_eq!(second_ovf.update(0), Err(Error::Overflow));
        assert_eq!(second_ovf, before);

        let mid_span = 3_u64 << 38;
        let mut sum_ovf = u64_median_at::<i32>(
            [1, 1 + mid_span, 1 + 2 * mid_span, 1 + 3 * mid_span, 1 << 60],
            [min_q16, 0, max_q16, max_q16, max_q16],
        );
        let before = sum_ovf;
        assert_eq!(sum_ovf.update(0), Err(Error::Overflow));
        assert_eq!(sum_ovf, before);

        let mut denom_ovf = u64_median_at::<i32>(
            [1, 1 + (1 << 45), 1 + (2 << 45), 1 + (3 << 45), 1 << 60],
            [0; 5],
        );
        let before = denom_ovf;
        assert_eq!(denom_ovf.update(0), Err(Error::Overflow));
        assert_eq!(denom_ovf, before);

        let mut m2_ovf = u64_median_at::<i32>(
            [
                1,
                (1 << 58) + 1,
                (1 << 58) + 1 + (1 << 45),
                (1 << 58) + 1 + (2 << 45),
                1 << 60,
            ],
            [0; 5],
        );
        let before = m2_ovf;
        assert_eq!(m2_ovf.update(0), Err(Error::Overflow));
        assert_eq!(m2_ovf, before);

        let mut m3_ovf = u64_median_at::<i32>(
            [
                1,
                (1 << 58) + 1,
                (1 << 59) + 1,
                (1 << 59) + 1 + (1 << 45),
                1 << 60,
            ],
            [0; 5],
        );
        let before = m3_ovf;
        assert_eq!(m3_ovf.update(0), Err(Error::Overflow));
        assert_eq!(m3_ovf, before);
    }

    /// The slot's `prepare` takes the `i64` division whenever both operands fit; this replays every
    /// stream, word and quantile through it and through the `i128`-only step, and also the
    /// long-run states whose products leave `i64`.
    #[test]
    fn the_slot_step_matches_the_wide_only_step() {
        fn wide_step<S: P2Word, C: CounterWord>(
            mut wide: P2Quantile<C, S>,
            sample: S,
        ) -> Result<P2Quantile<C, S>, Error> {
            super::advance_q16::<false, C>(
                wide.quantile,
                &mut wide.samples,
                &mut wide.markers_q16,
                &mut wide.positions,
                sample.to_i64() << 16,
            )
            .map(|()| wide)
        }
        fn replay<S: P2Word, C: CounterWord>(
            start: P2Quantile<C, S>,
            samples: impl Iterator<Item = S>,
        ) {
            let (mut slot, mut wide) = (start, start);
            for (index, sample) in samples.enumerate() {
                let narrow = <P2Quantile<C, S> as Slot<S>>::prepare(&slot, sample);
                match (narrow, wide_step(wide, sample)) {
                    (Ok(delta), Ok(next)) => {
                        <P2Quantile<C, S> as Slot<S>>::commit(&mut slot, delta);
                        wide = next;
                        assert_eq!(slot, wide, "sample {index}");
                    }
                    (Err(a), Err(b)) => assert_eq!(a, b, "sample {index}"),
                    (a, b) => panic!("sample {index}: {:?} against {:?}", a.err(), b.err()),
                }
            }
        }
        macro_rules! run_word {
            ($word:ty, $raw:ty, $from:expr) => {{
                let (min, max) = (i128::from(<$raw>::MIN), i128::from(<$raw>::MAX));
                let from: fn($raw) -> $word = $from;
                for values in streams(min, max) {
                    for (numerator, denominator) in QUANTILES {
                        let quantile = Quantile::new(numerator, denominator).unwrap();
                        let start = P2Quantile::<u32, $word>::new(quantile).unwrap();
                        replay(
                            start,
                            values.iter().map(|&v| from(<$raw>::try_from(v).unwrap())),
                        );
                    }
                }
            }};
        }
        run_word!(i8, i8, |v| v);
        run_word!(i16, i16, |v| v);
        run_word!(i32, i32, |v| v);
        run_word!(u8, u8, |v| v);
        run_word!(u16, u16, |v| v);
        run_word!(u32, u32, |v| v);
        run_word!(FixedI8<U4>, i8, FixedI8::from_bits);
        run_word!(FixedI16<U8>, i16, FixedI16::from_bits);
        run_word!(FixedI32<U16>, i32, FixedI32::from_bits);
        run_word!(FixedU8<U4>, u8, FixedU8::from_bits);
        run_word!(FixedU16<U8>, u16, FixedU16::from_bits);
        run_word!(FixedU32<U16>, u32, FixedU32::from_bits);

        let extremes = [i32::MIN, i32::MAX, 0, i32::MAX - 7919, i32::MIN + 1];
        for (numerator, denominator) in QUANTILES {
            let start = long_run_word::<i32>(
                numerator,
                denominator,
                u32::MAX - 64,
                [-(1 << 31), -(1 << 20), 0, 1 << 20, (1 << 31) - 1],
            );
            replay(start, extremes.iter().copied().cycle().take(60));
        }
        for heights in [
            [0, 1, 2, 3, 4],
            [i64::from(i32::MIN), -1, 0, 1, i64::from(i32::MAX)],
        ] {
            let start = u64_median_at::<i32>(
                [1, 1 << 40, 1 << 41, (1 << 42) - 1, 1 << 42],
                heights.map(|h| h << 16),
            );
            replay(start, extremes.iter().copied().cycle().take(40));
        }
    }

    #[test]
    fn slot_delegation_reset_and_counter_word_parity_hold() {
        let q = Quantile::new(1, 2).unwrap();
        let mut slot = P2Quantile::<u32, i16>::new(q).unwrap();
        for sample in [50_i16, 10, 40, 20, 30, 60, 5] {
            let delta = <P2Quantile<u32, i16> as Slot<i16>>::prepare(&slot, sample).unwrap();
            <P2Quantile<u32, i16> as Slot<i16>>::commit(&mut slot, delta);
        }
        let mut direct = P2Quantile::<u32, i16>::new(q).unwrap();
        for sample in [50_i16, 10, 40, 20, 30, 60, 5] {
            direct.update(sample).unwrap();
        }
        assert_eq!(
            <P2Quantile<u32, i16> as Slot<i16>>::snapshot(&slot),
            direct.snapshot()
        );
        let snap = slot.snapshot().unwrap();
        assert_eq!(
            snap.markers,
            Some(P2Markers {
                heights_q16: direct.snapshot().unwrap().markers.unwrap().heights_q16,
                positions: direct.snapshot().unwrap().markers.unwrap().positions,
            })
        );
        <P2Quantile<u32, i16> as Slot<i16>>::reset(&mut slot);
        assert_eq!(slot, P2Quantile::<u32, i16>::new(q).unwrap());
        assert_eq!(slot.snapshot(), None);
        slot.update(17).unwrap();
        let mut fresh = P2Quantile::<u32, i16>::new(q).unwrap();
        fresh.update(17).unwrap();
        assert_eq!(slot, fresh);
        assert_eq!(slot.snapshot(), fresh.snapshot());

        direct.reset();
        assert_eq!(direct, P2Quantile::<u32, i16>::new(q).unwrap());
        assert_eq!(
            direct.descriptor().profile,
            super::p2_quantile_descriptor::<i16, u32>()
        );
        assert_eq!(direct.descriptor().quantile, q);

        fn run_counter<C: CounterWord>() -> (u64, i64, [i64; 5], [u64; 5]) {
            let mut est = P2Quantile::<C, i16>::new(Quantile::new(1, 2).unwrap()).unwrap();
            for step in 0..40_u64 {
                est.update(((step * 17 % 53) as i16) - 26).unwrap();
            }
            let snap = est.snapshot().unwrap();
            let markers = snap.markers.unwrap();
            (
                C::nonzero_get(snap.samples).to_u64(),
                snap.estimate_q16,
                markers.heights_q16,
                markers.positions.map(|p| C::nonzero_get(p).to_u64()),
            )
        }
        let ref_u32 = run_counter::<u32>();
        assert_eq!(run_counter::<u8>(), ref_u32);
        assert_eq!(run_counter::<u16>(), ref_u32);
        assert_eq!(run_counter::<u64>(), ref_u32);
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_p2_quantile_evaluates_at_compile_time() {
        const SNAP: P2QuantileSnapshot<u32> = {
            let q = match Quantile::new(1, 2) {
                Ok(q) => q,
                Err(_) => panic!("valid"),
            };
            let mut est = match P2Quantile::<u32, i16>::new(q) {
                Ok(est) => est,
                Err(_) => panic!("valid"),
            };
            let samples = [10_i16, -20, 30, 0, 5, 25, -10, 15];
            let mut i = 0;
            while i < samples.len() {
                assert!(est.update(samples[i]).is_ok());
                i += 1;
            }
            match est.snapshot() {
                Some(s) => s,
                None => panic!("non-empty"),
            }
        };
        assert_eq!(SNAP.samples.get(), 8);
        assert_eq!(SNAP.quality, Quality::Approximate);
        assert!(SNAP.markers.is_some());
    }
}
