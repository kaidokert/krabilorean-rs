//! Mergeable cumulative paired moments and signed-Q30 lag correlations.

use core::marker::PhantomData;
use core::num::NonZeroUsize;

use super::{MergeSlot, Slot};
use crate::arithmetic::isqrt;
use crate::metadata::{
    Complexity, ComposedId, Descriptor, FieldShape, FieldUnit, History, KRABILOREAN_ADAPTIVE_V1,
    Representation, word_id,
};
use crate::policy::{Accumulator, CounterWord, OverflowPolicy};
use crate::sample::{MomentWord, SampleWord, SignedWord};
use crate::sealed::{ProductSumOps, SquareSumOps, SumOps};
use crate::{Error, Quality};

word_id!(
    LagCorrelationsId<S: SampleWord, C: CounterWord>,
    "org.krabilorean/online/positive-lag-pearson",
    [S::NAME, "-", C::NAME, "-q30"],
    "v1"
);

/// Descriptor of cumulative signed-Q30 Pearson correlations of `S` samples at bounded positive
/// lags, with pairs counted in `C`.
pub const fn lag_correlations_descriptor<S: SignedWord, C: CounterWord>() -> Descriptor {
    Descriptor {
        id: ComposedId::<LagCorrelationsId<S, C>>::ID,
        history: History::Cumulative,
        representation: Representation::SignedQ {
            fractional_bits: 30,
        },
        minimum_samples: 3,
        complexity: Complexity::CapacitySquared,
        provenance: KRABILOREAN_ADAPTIVE_V1,
        unit: FieldUnit::Dimensionless,
        shape: &FieldShape::Series {
            axis: "positive-lag",
        },
    }
}

/// Cumulative paired moments and signed-Q30 Pearson correlation for one positive lag.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LagCorrelationSnapshot<C, S: SignedWord> {
    /// Positive sample lag (`1..=LAGS` in [`LagCorrelations::snapshot`]).
    pub lag: NonZeroUsize,
    /// Ordered pairs contributing to this lag.
    pub pairs: C,
    /// Sum of older values (`2^-S::FRACTIONAL_BITS` sample units).
    pub older_sum: S::Sum,
    /// Sum of newer values (`2^-S::FRACTIONAL_BITS` sample units).
    pub newer_sum: S::Sum,
    /// Sum of squared older values (`2^(-2 * S::FRACTIONAL_BITS)` squared sample units).
    pub older_sum_of_squares: S::SquareSum,
    /// Sum of squared newer values (`2^(-2 * S::FRACTIONAL_BITS)` squared sample units).
    pub newer_sum_of_squares: S::SquareSum,
    /// Sum of `older * newer` products (`2^(-2 * S::FRACTIONAL_BITS)` squared sample units).
    pub product_sum: S::ProductSum,
    /// Scale-invariant, mean-centered signed-Q30 Pearson correlation using a ceiling-Q16
    /// square-root denominator, or `None` if `pairs == 0`, zero-variation, or saturated.
    pub correlation_q30: Option<i32>,
    /// Arithmetic and normalization quality.
    pub quality: Quality,
}

const _: () = assert!(
    core::mem::size_of::<Option<LagCorrelationSnapshot<u32, i16>>>()
        == core::mem::size_of::<LagCorrelationSnapshot<u32, i16>>()
);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PairAccumulator<C, S: SignedWord> {
    pairs: C,
    older_sum: S::Sum,
    newer_sum: S::Sum,
    older_sum_of_squares: S::SquareSum,
    newer_sum_of_squares: S::SquareSum,
    product_sum: S::ProductSum,
}

impl<C: CounterWord, S: SignedWord> PairAccumulator<C, S> {
    const ZERO: Self = Self {
        pairs: C::ZERO,
        older_sum: S::ZERO_SUM,
        newer_sum: S::ZERO_SUM,
        older_sum_of_squares: S::ZERO_SQUARE_SUM,
        newer_sum_of_squares: S::ZERO_SQUARE_SUM,
        product_sum: S::ZERO_PRODUCT_SUM,
    };
}

/// Returns whether `counter_bits` (`1..=32`) keeps `S`'s paired sums and Q30 normalization in range.
pub const fn lag_correlations_hold<S: SignedWord>(counter_bits: u32) -> bool {
    counter_bits >= 1
        && counter_bits <= <S as MomentWord>::MAX_COUNTER_BITS
        && counter_bits <= <S as SignedWord>::MAX_PRODUCT_COUNTER_BITS
        && counter_bits <= u32::BITS
}

/// Mergeable cumulative paired moments and signed-Q30 correlations for positive lags `1..=LAGS`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LagCorrelations<const LAGS: usize, O, C, S: SignedWord> {
    samples: C,
    pairs: [PairAccumulator<C, S>; LAGS],
    prefix: [S; LAGS],
    prefix_len: usize,
    suffix: [S; LAGS],
    suffix_len: usize,
    quality: Quality,
    policy: PhantomData<fn() -> O>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LagCorrelationsDelta<const LAGS: usize, C, S: SignedWord> {
    samples: C,
    pairs: [PairAccumulator<C, S>; LAGS],
    prefix: [S; LAGS],
    prefix_len: usize,
    suffix: [S; LAGS],
    suffix_len: usize,
    quality: Quality,
}

const fn shift_left_fill<T: Copy>(mut slice: &mut [T], mut incoming: T) {
    while let [init @ .., last] = slice {
        core::mem::swap(last, &mut incoming);
        slice = init;
    }
}

const fn copy_slice<T: Copy>(mut dst: &mut [T], mut src: &[T]) {
    while let ([d, d_tail @ ..], [s, s_tail @ ..]) = (dst, src) {
        *d = *s;
        dst = d_tail;
        src = s_tail;
    }
}

const fn concatenated_prefix<const L: usize, S: SignedWord>(
    left_prefix: &[S],
    left_len: usize,
    right_prefix: &[S],
    right_len: usize,
) -> ([S; L], usize) {
    let mut result = [S::ZERO; L];
    let from_left = if left_len < L { left_len } else { L };
    let remaining = L - from_left;
    let from_right = if right_len < remaining {
        right_len
    } else {
        remaining
    };
    if let (Some((dst_left, dst_rest)), Some((src_left, _))) = (
        result.split_at_mut_checked(from_left),
        left_prefix.split_at_checked(from_left),
    ) {
        copy_slice(dst_left, src_left);
        if let Some((src_right, _)) = right_prefix.split_at_checked(from_right) {
            copy_slice(dst_rest, src_right);
        }
    }
    (result, from_left + from_right)
}

const fn concatenated_suffix<const L: usize, S: SignedWord>(
    left_suffix: &[S; L],
    left_len: usize,
    right_suffix: &[S; L],
    right_len: usize,
) -> ([S; L], usize) {
    let total = left_len.saturating_add(right_len);
    let keep = if total < L { total } else { L };
    let from_right = if right_len < keep { right_len } else { keep };
    let from_left = keep - from_right;
    let mut result = [S::ZERO; L];
    if let (Some((dst_left, dst_rest)), Some((left_valid, _))) = (
        result.split_at_mut_checked(from_left),
        left_suffix.split_at_checked(left_len),
    ) && let Some((_, src_left)) = left_valid.split_at_checked(left_len - from_left)
    {
        copy_slice(dst_left, src_left);
        if let Some((right_valid, _)) = right_suffix.split_at_checked(right_len)
            && let Some((_, src_right)) = right_valid.split_at_checked(right_len - from_right)
        {
            copy_slice(dst_rest, src_right);
        }
    }
    (result, keep)
}

impl<const LAGS: usize, O, C: CounterWord, S: SignedWord> Default
    for LagCorrelations<LAGS, O, C, S>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const LAGS: usize, O, C: CounterWord, S: SignedWord> LagCorrelations<LAGS, O, C, S> {
    /// Creates empty lag state (`LAGS >= 1` and [`lag_correlations_hold`]`::<S>(C::BITS)`, checked at compile time).
    pub const fn new() -> Self {
        const {
            assert!(
                lag_correlations_hold::<S>(C::BITS),
                "LagCorrelations sample and counter widths do not hold"
            )
        };
        const { assert!(LAGS >= 1, "LagCorrelations needs LAGS >= 1") };
        Self {
            samples: C::ZERO,
            pairs: [PairAccumulator::ZERO; LAGS],
            prefix: [S::ZERO; LAGS],
            prefix_len: 0,
            suffix: [S::ZERO; LAGS],
            suffix_len: 0,
            quality: Quality::Complete,
            policy: PhantomData,
        }
    }

    /// Returns the semantic descriptor for `S` samples and `C` pair counts.
    pub const fn descriptor(&self) -> Descriptor {
        const { lag_correlations_descriptor::<S, C>() }
    }

    /// Resets accumulated sample count, paired moments, and saturation quality.
    pub const fn reset(&mut self) {
        self.samples = C::ZERO;
        self.pairs = [PairAccumulator::ZERO; LAGS];
        self.prefix = [S::ZERO; LAGS];
        self.prefix_len = 0;
        self.suffix = [S::ZERO; LAGS];
        self.suffix_len = 0;
        self.quality = Quality::Complete;
    }

    const fn as_delta(&self) -> LagCorrelationsDelta<LAGS, C, S> {
        LagCorrelationsDelta {
            samples: self.samples,
            pairs: self.pairs,
            prefix: self.prefix,
            prefix_len: self.prefix_len,
            suffix: self.suffix,
            suffix_len: self.suffix_len,
            quality: self.quality,
        }
    }

    const fn commit_delta(&mut self, delta: LagCorrelationsDelta<LAGS, C, S>) {
        self.samples = delta.samples;
        self.pairs = delta.pairs;
        self.prefix = delta.prefix;
        self.prefix_len = delta.prefix_len;
        self.suffix = delta.suffix;
        self.suffix_len = delta.suffix_len;
        self.quality = delta.quality;
    }
}

c0nst::c0nst! {
    impl<C: CounterWord, S: SignedWord> PairAccumulator<C, S> {
        // Out of line so multiple `snapshot` call sites share one copy of the 128-bit normalization.
        #[inline(never)]
        c0nst fn correlation_q30(&self) -> Option<i32>
        where
            C: [c0nst] CounterWord,
            S::Sum: [c0nst] SumOps<S::SquareSum, S::Mean>,
            S::SquareSum: [c0nst] SquareSumOps,
            S::ProductSum: [c0nst] ProductSumOps,
        {
            const {
                assert!(
                    <S as SampleWord>::BITS <= 32,
                    "lag normalization is proven total only for words of at most 32 bits"
                );
            }
            // `lag_correlations_hold` caps `C::BITS <= 32`, so `pairs` fits `u32` losslessly.
            let pairs = self.pairs.to_u64() as u32;
            let older_sum = SumOps::to_i128(self.older_sum);
            let newer_sum = SumOps::to_i128(self.newer_sum);
            let older_sq = SquareSumOps::to_u128(self.older_sum_of_squares);
            let newer_sq = SquareSumOps::to_u128(self.newer_sum_of_squares);
            let product_sum = ProductSumOps::to_i128(self.product_sum);
            let normalized = if <S as SampleWord>::BITS > 16 {
                correlation_q30::<true>(pairs, older_sum, newer_sum, older_sq, newer_sq, product_sum)
            } else {
                correlation_q30::<false>(pairs, older_sum, newer_sum, older_sq, newer_sq, product_sum)
            };
            // Reachable unsaturated sums of `< 2^32` pairs of `<= 32`-bit words never overflow `correlation_q30`.
            match normalized {
                Ok(value) => value,
                Err(_) => None,
            }
        }

        #[allow(clippy::question_mark)]
        c0nst fn add<O: [c0nst] OverflowPolicy>(&mut self, older: S, newer: S) -> Result<bool, Error>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] SignedWord,
            S::Sum: [c0nst] Accumulator + [c0nst] SumOps<S::SquareSum, S::Mean>,
            S::SquareSum: [c0nst] Accumulator,
            S::ProductSum: [c0nst] Accumulator + [c0nst] ProductSumOps,
        {
            const { assert!(<S as SampleWord>::BITS <= 32) };
            let pairs = match C::add::<O>(self.pairs, C::ONE) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let older_wide = <S as MomentWord>::to_sum(older);
            let newer_wide = <S as MomentWord>::to_sum(newer);
            let older_sum = match Accumulator::add::<O>(self.older_sum, older_wide) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let newer_sum = match Accumulator::add::<O>(self.newer_sum, newer_wide) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let older_sq_term = <<S as MomentWord>::Sum as SumOps<_, _>>::square(
                older_wide,
                crate::sealed::Internal::new(),
            );
            let newer_sq_term = <<S as MomentWord>::Sum as SumOps<_, _>>::square(
                newer_wide,
                crate::sealed::Internal::new(),
            );
            let older_sq = match Accumulator::add::<O>(self.older_sum_of_squares, older_sq_term) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let newer_sq = match Accumulator::add::<O>(self.newer_sum_of_squares, newer_sq_term) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            // `|older|, |newer| <= 2^31`, so `older * newer` is in `-2^62 + 2^31 ..= 2^62` and fits `i64`.
            let product_term = <S::ProductSum as ProductSumOps>::from_i64(older.to_i64() * newer.to_i64());
            let product = match Accumulator::add::<O>(self.product_sum, product_term) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            *self = PairAccumulator {
                pairs: pairs.value,
                older_sum: older_sum.value,
                newer_sum: newer_sum.value,
                older_sum_of_squares: older_sq.value,
                newer_sum_of_squares: newer_sq.value,
                product_sum: product.value,
            };
            Ok(pairs.saturated
                || older_sum.saturated
                || newer_sum.saturated
                || older_sq.saturated
                || newer_sq.saturated
                || product.saturated)
        }

        #[allow(clippy::question_mark)]
        c0nst fn merge<O: [c0nst] OverflowPolicy>(&mut self, newer: Self) -> Result<bool, Error>
        where
            C: [c0nst] CounterWord,
            S::Sum: [c0nst] Accumulator,
            S::SquareSum: [c0nst] Accumulator,
            S::ProductSum: [c0nst] Accumulator,
        {
            let pairs = match C::add::<O>(self.pairs, newer.pairs) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let older_sum = match Accumulator::add::<O>(self.older_sum, newer.older_sum) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let newer_sum = match Accumulator::add::<O>(self.newer_sum, newer.newer_sum) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let older_sq =
                match Accumulator::add::<O>(self.older_sum_of_squares, newer.older_sum_of_squares) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
            let newer_sq =
                match Accumulator::add::<O>(self.newer_sum_of_squares, newer.newer_sum_of_squares) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
            let product = match Accumulator::add::<O>(self.product_sum, newer.product_sum) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            *self = PairAccumulator {
                pairs: pairs.value,
                older_sum: older_sum.value,
                newer_sum: newer_sum.value,
                older_sum_of_squares: older_sq.value,
                newer_sum_of_squares: newer_sq.value,
                product_sum: product.value,
            };
            Ok(pairs.saturated
                || older_sum.saturated
                || newer_sum.saturated
                || older_sq.saturated
                || newer_sq.saturated
                || product.saturated)
        }
    }

    impl<const LAGS: usize, O: OverflowPolicy, C: CounterWord, S: SignedWord>
        LagCorrelations<LAGS, O, C, S>
    {
        /// Accepts one sample transactionally in `O(LAGS)` work.
        #[allow(clippy::question_mark)]
        pub c0nst fn update(&mut self, sample: S) -> Result<(), Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] SignedWord,
            S::Sum: [c0nst] Accumulator + [c0nst] SumOps<S::SquareSum, S::Mean>,
            S::SquareSum: [c0nst] Accumulator,
            S::ProductSum: [c0nst] Accumulator + [c0nst] ProductSumOps,
        {
            let delta = match self.prepare_word(sample) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            self.commit_delta(delta);
            Ok(())
        }

        /// Appends a newer contiguous summary transactionally in `O(LAGS^2)` boundary work.
        #[allow(clippy::question_mark)]
        pub c0nst fn merge(&mut self, newer: &Self) -> Result<(), Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] SignedWord,
            S::Sum: [c0nst] Accumulator + [c0nst] SumOps<S::SquareSum, S::Mean>,
            S::SquareSum: [c0nst] Accumulator,
            S::ProductSum: [c0nst] Accumulator + [c0nst] ProductSumOps,
        {
            let delta = match self.prepare_merge_word(newer) {
                Ok(delta) => delta,
                Err(error) => return Err(error),
            };
            self.commit_delta(delta);
            Ok(())
        }

        /// Normalizes and returns one snapshot per positive lag (`1..=LAGS`).
        pub c0nst fn snapshot(&self) -> [LagCorrelationSnapshot<C, S>; LAGS]
        where
            C: [c0nst] CounterWord,
            S::Sum: [c0nst] SumOps<S::SquareSum, S::Mean>,
            S::SquareSum: [c0nst] SquareSumOps,
            S::ProductSum: [c0nst] ProductSumOps,
        {
            let saturated = self.quality.is_saturated();
            let quality = self.quality.combine(Quality::Approximate);
            let mut result = [LagCorrelationSnapshot {
                lag: NonZeroUsize::MIN,
                pairs: C::ZERO,
                older_sum: S::ZERO_SUM,
                newer_sum: S::ZERO_SUM,
                older_sum_of_squares: S::ZERO_SQUARE_SUM,
                newer_sum_of_squares: S::ZERO_SQUARE_SUM,
                product_sum: S::ZERO_PRODUCT_SUM,
                correlation_q30: None,
                quality,
            }; LAGS];
            let mut index = 0_usize;
            let mut dst: &mut [LagCorrelationSnapshot<C, S>] = &mut result;
            let mut src: &[PairAccumulator<C, S>] = &self.pairs;
            while let ([out, d_tail @ ..], [pair, s_tail @ ..]) = (dst, src) {
                let correlation_q30 = if saturated {
                    None
                } else {
                    pair.correlation_q30()
                };
                *out = LagCorrelationSnapshot {
                    lag: NonZeroUsize::MIN.saturating_add(index),
                    pairs: pair.pairs,
                    older_sum: pair.older_sum,
                    newer_sum: pair.newer_sum,
                    older_sum_of_squares: pair.older_sum_of_squares,
                    newer_sum_of_squares: pair.newer_sum_of_squares,
                    product_sum: pair.product_sum,
                    correlation_q30,
                    quality,
                };
                index += 1;
                dst = d_tail;
                src = s_tail;
            }
            result
        }

        #[allow(clippy::question_mark)]
        c0nst fn prepare_word(&self, sample: S) -> Result<LagCorrelationsDelta<LAGS, C, S>, Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] SignedWord,
            S::Sum: [c0nst] Accumulator + [c0nst] SumOps<S::SquareSum, S::Mean>,
            S::SquareSum: [c0nst] Accumulator,
            S::ProductSum: [c0nst] Accumulator + [c0nst] ProductSumOps,
        {
            // `new` holds `LAGS >= 1`; `prefix_len` and `suffix_len` never exceed `LAGS`.
            let sample_count = match C::add::<O>(self.samples, C::ONE) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let mut pairs = self.pairs;
            let mut saturated = self.quality.is_saturated() || sample_count.saturated;
            if let Some((active_suffix, _)) = self.suffix.split_at_checked(self.suffix_len) {
                let mut suffix_rest = active_suffix;
                let mut pairs_rest: &mut [PairAccumulator<C, S>] = &mut pairs;
                while let ([init @ .., older], [pair, pair_tail @ ..]) = (suffix_rest, pairs_rest) {
                    let step_sat = match pair.add::<O>(*older, sample) {
                        Ok(flag) => flag,
                        Err(error) => return Err(error),
                    };
                    saturated |= step_sat;
                    suffix_rest = init;
                    pairs_rest = pair_tail;
                }
            }
            let mut prefix = self.prefix;
            let mut prefix_len = self.prefix_len;
            if prefix_len < LAGS {
                if let Some((_, [slot, ..])) = prefix.split_at_mut_checked(prefix_len) {
                    *slot = sample;
                }
                prefix_len += 1;
            }
            let mut suffix = self.suffix;
            let mut suffix_len = self.suffix_len;
            if suffix_len < LAGS {
                if let Some((_, [slot, ..])) = suffix.split_at_mut_checked(suffix_len) {
                    *slot = sample;
                }
                suffix_len += 1;
            } else {
                shift_left_fill(&mut suffix, sample);
            }
            Ok(LagCorrelationsDelta {
                samples: sample_count.value,
                pairs,
                prefix,
                prefix_len,
                suffix,
                suffix_len,
                quality: Quality::from_flags(false, saturated),
            })
        }

        #[allow(clippy::question_mark)]
        c0nst fn prepare_merge_word(
            &self,
            newer: &Self,
        ) -> Result<LagCorrelationsDelta<LAGS, C, S>, Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] SignedWord,
            S::Sum: [c0nst] Accumulator + [c0nst] SumOps<S::SquareSum, S::Mean>,
            S::SquareSum: [c0nst] Accumulator,
            S::ProductSum: [c0nst] Accumulator + [c0nst] ProductSumOps,
        {
            if LAGS == 0
                || self.prefix_len > LAGS
                || self.suffix_len > LAGS
                || newer.prefix_len > LAGS
                || newer.suffix_len > LAGS
            {
                return Err(Error::InvalidConfiguration);
            }
            if newer.samples.into_nonzero().is_none() {
                return Ok(self.as_delta());
            }
            if self.samples.into_nonzero().is_none() {
                return Ok(newer.as_delta());
            }
            let samples = match C::add::<O>(self.samples, newer.samples) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let mut pairs = self.pairs;
            let mut saturated =
                self.quality.is_saturated() || newer.quality.is_saturated() || samples.saturated;
            let mut p_left: &mut [PairAccumulator<C, S>] = &mut pairs;
            let mut p_right: &[PairAccumulator<C, S>] = &newer.pairs;
            while let ([left_pair, l_tail @ ..], [right_pair, r_tail @ ..]) = (p_left, p_right) {
                let step_sat = match left_pair.merge::<O>(*right_pair) {
                    Ok(flag) => flag,
                    Err(error) => return Err(error),
                };
                saturated |= step_sat;
                p_left = l_tail;
                p_right = r_tail;
            }
            let mut lag_index = 0_usize;
            let mut p_rest: &mut [PairAccumulator<C, S>] = &mut pairs;
            while let [pair, p_tail @ ..] = p_rest {
                let lag = lag_index + 1;
                let right_limit = if lag < newer.prefix_len {
                    lag
                } else {
                    newer.prefix_len
                };
                let mut right_index = 0_usize;
                while right_index < right_limit {
                    let distance_into_left = lag - right_index;
                    if distance_into_left <= self.suffix_len {
                        if let (Some((_, [older, ..])), Some((_, [current, ..]))) = (
                            self.suffix
                                .split_at_checked(self.suffix_len - distance_into_left),
                            newer.prefix.split_at_checked(right_index),
                        ) {
                            let step_sat = match pair.add::<O>(*older, *current) {
                                Ok(flag) => flag,
                                Err(error) => return Err(error),
                            };
                            saturated |= step_sat;
                        }
                    }
                    right_index += 1;
                }
                lag_index += 1;
                p_rest = p_tail;
            }
            let (prefix, prefix_len) =
                concatenated_prefix(&self.prefix, self.prefix_len, &newer.prefix, newer.prefix_len);
            let (suffix, suffix_len) =
                concatenated_suffix(&self.suffix, self.suffix_len, &newer.suffix, newer.suffix_len);
            Ok(LagCorrelationsDelta {
                samples: samples.value,
                pairs,
                prefix,
                prefix_len,
                suffix,
                suffix_len,
                quality: Quality::from_flags(false, saturated),
            })
        }
    }

    c0nst impl<
        const LAGS: usize,
        O: [c0nst] OverflowPolicy,
        C: [c0nst] CounterWord,
        S: [c0nst] SignedWord,
    > Slot<S> for LagCorrelations<LAGS, O, C, S>
    where
        S::Sum: [c0nst] Accumulator + [c0nst] SumOps<S::SquareSum, S::Mean>,
        S::SquareSum: [c0nst] Accumulator + [c0nst] SquareSumOps,
        S::ProductSum: [c0nst] Accumulator + [c0nst] ProductSumOps,
    {
        type Delta = LagCorrelationsDelta<LAGS, C, S>;
        type Snapshot<'a>
            = [LagCorrelationSnapshot<C, S>; LAGS]
        where
            Self: 'a;

        fn prepare(&self, sample: S) -> Result<Self::Delta, Error> {
            self.prepare_word(sample)
        }

        fn commit(&mut self, delta: Self::Delta) {
            self.commit_delta(delta);
        }

        fn snapshot(&self) -> Self::Snapshot<'_> {
            LagCorrelations::snapshot(self)
        }

        fn reset(&mut self) {
            LagCorrelations::reset(self);
        }
    }

    c0nst impl<
        const LAGS: usize,
        O: [c0nst] OverflowPolicy,
        C: [c0nst] CounterWord,
        S: [c0nst] SignedWord,
    > MergeSlot<S> for LagCorrelations<LAGS, O, C, S>
    where
        S::Sum: [c0nst] Accumulator + [c0nst] SumOps<S::SquareSum, S::Mean>,
        S::SquareSum: [c0nst] Accumulator + [c0nst] SquareSumOps,
        S::ProductSum: [c0nst] Accumulator + [c0nst] ProductSumOps,
    {
        type MergeDelta = LagCorrelationsDelta<LAGS, C, S>;

        fn prepare_merge(&self, newer: &Self) -> Result<Self::MergeDelta, Error> {
            self.prepare_merge_word(newer)
        }

        fn commit_merge(&mut self, delta: Self::MergeDelta) {
            self.commit_delta(delta);
        }
    }
}

/// Combined variation width target for `i32` pre-scaling (`+1` bit per ceiling shift stays `<= 88`,
/// so `(scaled_older * scaled_newer) << 32 <= 2^120`).
const PRESCALED_COMBINED_VARIATION_BITS: u32 = 86;

#[allow(clippy::question_mark)]
const fn correlation_q30<const PRESCALE: bool>(
    pairs: u32,
    older_sum: i128,
    newer_sum: i128,
    older_sum_of_squares: u128,
    newer_sum_of_squares: u128,
    product_sum: i128,
) -> Result<Option<i32>, Error> {
    if pairs == 0 {
        return Ok(None);
    }
    let count = pairs as i128;
    let Some(scaled_products) = count.checked_mul(product_sum) else {
        return Err(Error::Overflow);
    };
    let Some(sum_product) = older_sum.checked_mul(newer_sum) else {
        return Err(Error::Overflow);
    };
    let Some(numerator) = scaled_products.checked_sub(sum_product) else {
        return Err(Error::Overflow);
    };
    let Some(older_scaled) = (pairs as u128).checked_mul(older_sum_of_squares) else {
        return Err(Error::Overflow);
    };
    let older_abs = older_sum.unsigned_abs();
    let Some(older_sq) = older_abs.checked_mul(older_abs) else {
        return Err(Error::Overflow);
    };
    let Some(older_variation) = older_scaled.checked_sub(older_sq) else {
        return Err(Error::Overflow);
    };
    let Some(newer_scaled) = (pairs as u128).checked_mul(newer_sum_of_squares) else {
        return Err(Error::Overflow);
    };
    let newer_abs = newer_sum.unsigned_abs();
    let Some(newer_sq) = newer_abs.checked_mul(newer_abs) else {
        return Err(Error::Overflow);
    };
    let Some(newer_variation) = newer_scaled.checked_sub(newer_sq) else {
        return Err(Error::Overflow);
    };
    if older_variation == 0 || newer_variation == 0 {
        return Ok(None);
    }
    let mut magnitude = numerator.unsigned_abs();
    let (older_variation, newer_variation) = if PRESCALE {
        let older_bits = 128 - older_variation.leading_zeros();
        let newer_bits = 128 - newer_variation.leading_zeros();
        let excess = (older_bits + newer_bits).saturating_sub(PRESCALED_COMBINED_VARIATION_BITS);
        let total_shift = excess + (excess & 1);
        // Split `total_shift` to equalize remaining significant bits without shifting past either MSB.
        let balanced = (older_bits + total_shift).saturating_sub(newer_bits) >> 1;
        let min_older = total_shift.saturating_sub(newer_bits - 1);
        let max_older = if total_shift < older_bits - 1 {
            total_shift
        } else {
            older_bits - 1
        };
        let clamped_low = if balanced > min_older {
            balanced
        } else {
            min_older
        };
        let older_shift = if clamped_low < max_older {
            clamped_low
        } else {
            max_older
        };
        let newer_shift = total_shift - older_shift;
        magnitude >>= total_shift >> 1;
        (
            ceil_shift(older_variation, older_shift),
            ceil_shift(newer_variation, newer_shift),
        )
    } else {
        (older_variation, newer_variation)
    };
    let denominator_q16 = match correlation_denominator_q16(older_variation, newer_variation) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let scaled = match ratio_fraction::<46>(magnitude, denominator_q16) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if scaled > (1_u128 << 30) {
        return Err(Error::Overflow);
    }
    let q30 = scaled as i32;
    Ok(Some(if numerator < 0 { -q30 } else { q30 }))
}

const fn correlation_denominator_q16(left: u128, right: u128) -> Result<u128, Error> {
    if left == 0 || right == 0 {
        return Err(Error::InvalidConfiguration);
    }
    let left_bits = 128 - left.leading_zeros();
    let right_bits = 128 - right.leading_zeros();
    let combined_bits = left_bits + right_bits;
    let q32_bits = combined_bits + 32;
    let excess = q32_bits.saturating_sub(120);
    let total_shift = excess + (excess & 1);
    let half = total_shift >> 1;
    let mut left_shift = if half < left_bits - 1 {
        half
    } else {
        left_bits - 1
    };
    let mut right_shift = total_shift - left_shift;
    if right_shift > right_bits - 1 {
        right_shift = right_bits - 1;
        left_shift = total_shift - right_shift;
    }
    let scaled_left = ceil_shift(left, left_shift);
    let scaled_right = ceil_shift(right, right_shift);
    // `scaled_left * scaled_right <= 2^(combined_bits - total_shift) <= 2^88`, so `<< 32 <= 2^120`.
    let product_q32 = (scaled_left * scaled_right) << 32;
    shl_exact_non_zero(ceil_sqrt(product_q32), half)
}

const fn shl_exact_non_zero(value: u128, shift: u32) -> Result<u128, Error> {
    if shift == 0 {
        return Ok(value);
    }
    if shift >= u128::BITS || (value >> (u128::BITS - shift)) != 0 {
        return Err(Error::Overflow);
    }
    Ok(value << shift)
}

/// `ceil(value / 2^shift)` without `u128` division (avoids `__udivti3` on `avr6`).
const fn ceil_shift(value: u128, shift: u32) -> u128 {
    if shift >= u128::BITS {
        (value != 0) as u128
    } else {
        (value >> shift) + (value.trailing_zeros() < shift) as u128
    }
}

/// `ceil(sqrt(value))` (`floor < 2^64`, so `floor * floor` and `floor + 1` never wrap).
const fn ceil_sqrt(value: u128) -> u128 {
    let floor = isqrt(value);
    floor + (floor * floor != value) as u128
}

// Top `BITS` fractional bits of `numerator / denominator` (`numerator <= denominator`); complements avoid `u128` shift overflow.
const fn ratio_fraction<const BITS: u32>(
    mut numerator: u128,
    denominator: u128,
) -> Result<u128, Error> {
    const { assert!(BITS <= u128::BITS) };
    if denominator == 0 || numerator > denominator {
        return Err(Error::InvalidConfiguration);
    }
    let mut result = 0_u128;
    let mut step = 0_u32;
    while step < BITS {
        result <<= 1;
        let complement = denominator - numerator;
        if numerator >= complement {
            numerator -= complement;
            result |= 1;
        } else {
            numerator <<= 1;
        }
        step += 1;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32};

    use super::{
        LagCorrelationSnapshot, LagCorrelations, MergeSlot, PairAccumulator, Slot, ceil_shift,
        correlation_denominator_q16, correlation_q30, lag_correlations_hold, ratio_fraction,
        shl_exact_non_zero,
    };
    use crate::Error;
    use crate::policy::{Checked, Saturating};
    use crate::sample::SignedWord;
    use crate::view::FunctionView;
    use crate::windowed::{AutocorrelationUndefined, CompactProfile, CompactWorkspace};

    const Q30: f64 = (1_u64 << 30) as f64;

    fn lcg(seed: u64) -> impl Iterator<Item = u64> {
        let mut state = seed;
        core::iter::from_fn(move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            Some(state >> 16)
        })
    }

    fn pearson_oracle(samples: &[i32], lag: usize) -> f64 {
        let older = &samples[..samples.len() - lag];
        let newer = &samples[lag..];
        let n = older.len() as f64;
        let older_mean = older.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let newer_mean = newer.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let (mut covariance, mut older_energy, mut newer_energy) = (0.0, 0.0, 0.0);
        for (&a, &b) in older.iter().zip(newer) {
            let (a, b) = (f64::from(a) - older_mean, f64::from(b) - newer_mean);
            covariance += a * b;
            older_energy += a * a;
            newer_energy += b * b;
        }
        covariance / (older_energy * newer_energy).sqrt()
    }

    #[test]
    fn partitions_and_fixed_point_words_match_single_pass_and_oracle() {
        let values = [7_i16, -2, 7, 11, -9, 0, 4, 4, -20, 31, -15];
        let mut whole = LagCorrelations::<4, Checked, u32, i16>::new();
        assert_eq!(whole, LagCorrelations::default());
        let mut fixed = LagCorrelations::<4, Checked, u32, FixedI16<U8>>::new();
        for value in values {
            whole.update(value).expect("lag update");
            fixed
                .update(FixedI16::from_bits(value))
                .expect("fixed update");
        }
        let expected = whole.snapshot();
        assert_eq!(
            expected.map(|s| s.correlation_q30),
            fixed.snapshot().map(|s| s.correlation_q30)
        );
        let wide: Vec<i32> = values.iter().map(|&x| i32::from(x)).collect();
        for lag in 1..=4 {
            let pairs = &expected[lag - 1];
            assert_eq!(pairs.lag.get(), lag);
            assert_eq!(pairs.pairs as usize, values.len() - lag);
            let oracle = pearson_oracle(&wide, lag);
            let actual = f64::from(pairs.correlation_q30.expect("varied")) / Q30;
            assert!(
                (actual - oracle).abs() < 1e-6,
                "lag {lag}: {actual} vs {oracle}"
            );
        }
        for split_a in 0..=values.len() {
            for split_b in split_a..=values.len() {
                let mut merged = LagCorrelations::<4, Checked, u32, i16>::new();
                for part in [
                    &values[..split_a],
                    &values[split_a..split_b],
                    &values[split_b..],
                ] {
                    let mut shard = LagCorrelations::<4, Checked, u32, i16>::new();
                    for &v in part {
                        shard.update(v).expect("shard");
                    }
                    merged.merge(&shard).expect("merge");
                }
                assert_eq!(merged.snapshot(), expected, "splits {split_a}, {split_b}");
            }
        }
    }

    #[test]
    fn every_signed_width_matches_on_shared_values_and_tracks_windowed() {
        let narrow: Vec<i8> = lcg(11)
            .take(128)
            .map(|v| v as i8)
            .chain([i8::MIN, i8::MAX, i8::MIN, 0, -1])
            .collect();
        let snapshots_i8 = {
            let mut l = LagCorrelations::<3, Checked, u32, i8>::new();
            for &x in &narrow {
                l.update(x).unwrap();
            }
            l.snapshot()
        };
        let snapshots_i16 = {
            let mut l = LagCorrelations::<3, Checked, u32, i16>::new();
            for &x in &narrow {
                l.update(i16::from(x)).unwrap();
            }
            l.snapshot()
        };
        let snapshots_i32 = {
            let mut l = LagCorrelations::<3, Checked, u32, i32>::new();
            for &x in &narrow {
                l.update(i32::from(x)).unwrap();
            }
            l.snapshot()
        };
        let snapshots_fx8 = {
            let mut l = LagCorrelations::<3, Checked, u16, FixedI8<U4>>::new();
            for &x in &narrow {
                l.update(FixedI8::from_bits(x)).unwrap();
            }
            l.snapshot()
        };
        let snapshots_fx32 = {
            let mut l = LagCorrelations::<3, Checked, u32, FixedI32<U16>>::new();
            for &x in &narrow {
                l.update(FixedI32::from_bits(i32::from(x))).unwrap();
            }
            l.snapshot()
        };
        fn widen<C: crate::policy::CounterWord, S: SignedWord>(
            s: &LagCorrelationSnapshot<C, S>,
        ) -> (usize, u64, i128, i128, u128, u128, i128, Option<i32>) {
            (
                s.lag.get(),
                s.pairs.to_u64(),
                s.older_sum.into(),
                s.newer_sum.into(),
                s.older_sum_of_squares.into(),
                s.newer_sum_of_squares.into(),
                s.product_sum.into(),
                s.correlation_q30,
            )
        }
        for lag in 0..3 {
            assert_eq!(widen(&snapshots_i8[lag]), widen(&snapshots_i16[lag]));
            assert_eq!(widen(&snapshots_i32[lag]), widen(&snapshots_i16[lag]));
            assert_eq!(widen(&snapshots_fx8[lag]), widen(&snapshots_i16[lag]));
            assert_eq!(widen(&snapshots_fx32[lag]), widen(&snapshots_i16[lag]));
        }

        // Leading impulse: online lag-1 newer side is constant (`None`), windowed is defined.
        let mut impulse = [0_i16; 32];
        impulse[0] = i16::MAX;
        let mut online_imp = LagCorrelations::<1, Checked, u32, i16>::new();
        for s in impulse {
            online_imp.update(s).unwrap();
        }
        assert_eq!(online_imp.snapshot()[0].correlation_q30, None);
        let profile = CompactProfile::<32, 1, u8, i16>::new([1]).unwrap();
        let mut ws = CompactWorkspace::new();
        let win_imp = profile
            .evaluate(&FunctionView::new(32, |i| impulse.get(i).copied()), &mut ws)
            .unwrap();
        assert_eq!(win_imp.autocorrelation.values_q30, Ok(&[-1_082_401][..]));

        let const_win = profile
            .evaluate(&FunctionView::new(16, |_| Some(5_i16)), &mut ws)
            .unwrap();
        assert_eq!(
            const_win.autocorrelation.values_q30,
            Err(AutocorrelationUndefined::ZeroVariance)
        );
    }

    #[test]
    fn full_scale_i32_and_extreme_sums_normalize_accurately() {
        const LEN: usize = 1 << 14;
        let noise: Vec<i32> = lcg(23).take(LEN).map(|v| v as i32).collect();
        let mut lags = LagCorrelations::<2, Checked, u32, i32>::new();
        for &s in &noise {
            lags.update(s).unwrap();
        }
        let snap = lags.snapshot();
        for lag in 1..=2 {
            let actual = f64::from(snap[lag - 1].correlation_q30.unwrap()) / Q30;
            let want = pearson_oracle(&noise, lag);
            assert!((actual - want).abs() < 4.0 / Q30);
        }

        // Asymmetric `i32` variations (`PRESCALE = true`).
        let pairs = 3_223_327_118_u32;
        let n = i128::from(pairs);
        let high = n / 2;
        let (max, min) = (i128::from(i32::MAX), i128::from(i32::MIN));
        let older_sum = high * max + (n - high) * min;
        let older_squares = (high * max * max + (n - high) * min * min) as u128;
        let got = correlation_q30::<true>(pairs, older_sum, 1, older_squares, 1, max)
            .unwrap()
            .unwrap();
        let want = (n * max - older_sum) as f64
            / (((n as u128 * older_squares - older_sum.unsigned_abs().pow(2)) as f64)
                * ((n - 1) as f64))
                .sqrt();
        assert!((f64::from(got) / Q30 - want).abs() < 4.0 / Q30);

        // Also test the clamp upper bound when older variation is tiny and newer variation is huge.
        let flipped = correlation_q30::<true>(pairs, 1, older_sum, 1, older_squares, max)
            .unwrap()
            .unwrap();
        assert_eq!(got, flipped);

        // Pinned regression vectors across `i8`, `i16`, `i32`.
        let mut i8_lags = LagCorrelations::<3, Checked, u32, i8>::new();
        for s in [0_i8, 7, -3, 12, 12, -40, 5, i8::MAX, i8::MIN, 1] {
            i8_lags.update(s).unwrap();
        }
        assert_eq!(
            i8_lags.snapshot().map(|l| l.correlation_q30),
            [Some(-509_126_307), Some(-260_915_328), Some(901_495_472)]
        );
        let mut i16_lags = LagCorrelations::<3, Checked, u32, i16>::new();
        for s in [0_i16, 7, -3, 12, 12, -40, 5, i16::MAX, i16::MIN, 1] {
            i16_lags.update(s).unwrap();
        }
        assert_eq!(
            i16_lags.snapshot().map(|l| l.correlation_q30),
            [Some(-536_805_184), Some(-1_046_821), Some(891_018_259)]
        );
        let mut older = LagCorrelations::<2, Checked, u32, i32>::new();
        let mut newer = LagCorrelations::<2, Checked, u32, i32>::new();
        for s in [i32::MIN, -5, 1_000_000, i32::MAX, 3] {
            older.update(s).unwrap();
        }
        for s in [-7, i32::MAX / 3, 0, -1_234_567, 99] {
            newer.update(s).unwrap();
        }
        older.merge(&newer).unwrap();
        assert_eq!(
            older.snapshot().map(|l| l.correlation_q30),
            [Some(-37_915_477), Some(-44_263_784)]
        );

        // Extreme corner sums at `u32::MAX` pairs across all 3 widths.
        fn sums(groups: &[(u32, i64, i64)]) -> (u32, i128, i128, u128, u128, i128) {
            let mut total = (0_u32, 0_i128, 0_i128, 0_u128, 0_u128, 0_i128);
            for &(count, ox, ny) in groups {
                let (n, x, y) = (i128::from(count), i128::from(ox), i128::from(ny));
                total.0 += count;
                total.1 += n * x;
                total.2 += n * y;
                total.3 += (n * x * x) as u128;
                total.4 += (n * y * y) as u128;
                total.5 += n * x * y;
            }
            total
        }
        let half = u32::MAX / 2;
        let rest = u32::MAX - half;
        for (min, max, prescale) in [
            (i64::from(i8::MIN), i64::from(i8::MAX), false),
            (i64::from(i16::MIN), i64::from(i16::MAX), false),
            (i64::from(i32::MIN), i64::from(i32::MAX), true),
        ] {
            for case in [
                &[(half, max, max), (rest, min, min)][..],
                &[(half, max, min), (rest, min, max)],
                &[(u32::MAX, min, min)],
                &[(u32::MAX - 1, min, 0), (1, max, 1)],
                &[(1, min, min), (1, max, max)],
            ] {
                let (n, sx, sy, sxx, syy, sxy) = sums(case);
                let got = if prescale {
                    correlation_q30::<true>(n, sx, sy, sxx, syy, sxy)
                } else {
                    correlation_q30::<false>(n, sx, sy, sxx, syy, sxy)
                }
                .unwrap();
                let ov = n as u128 * sxx - sx.unsigned_abs().pow(2);
                let nv = n as u128 * syy - sy.unsigned_abs().pow(2);
                if ov == 0 || nv == 0 {
                    assert_eq!(got, None);
                } else {
                    let want =
                        (i128::from(n) * sxy - sx * sy) as f64 / (ov as f64 * nv as f64).sqrt();
                    assert!((f64::from(got.unwrap()) / Q30 - want).abs() <= 4.0 / Q30);
                }
            }
        }
    }

    #[test]
    fn transactional_overflow_saturation_and_internal_arithmetic_guards() {
        macro_rules! check_width {
            ($($word:ty => $product_sum:ty),+ $(,)?) => {$({
                let mut lags = LagCorrelations::<2, Checked, u32, $word>::new();
                lags.update(<$word>::MAX).unwrap();
                lags.pairs[0].product_sum = <$product_sum>::MAX;
                let before = lags;
                assert_eq!(lags.update(<$word>::MAX), Err(Error::Overflow));
                assert_eq!(lags, before);
                let mut newer = LagCorrelations::<2, Checked, u32, $word>::new();
                newer.update(1).unwrap();
                assert_eq!(lags.merge(&newer), Err(Error::Overflow));
                assert_eq!(lags, before);

                let mut sat = LagCorrelations::<2, Saturating, u32, $word>::new();
                sat.update(<$word>::MAX).unwrap();
                sat.pairs[0].product_sum = <$product_sum>::MAX;
                sat.update(<$word>::MAX).unwrap();
                for lag in sat.snapshot() {
                    assert!(lag.quality.is_saturated());
                    assert_eq!(lag.correlation_q30, None);
                }
            })+};
        }
        check_width!(i8 => i64, i16 => i64, i32 => i128);

        // Exercise individual accumulator overflow arms on `add` and `merge`.
        let mut base = LagCorrelations::<1, Checked, u8, i8>::new();
        base.samples = u8::MAX;
        assert_eq!(base.update(1), Err(Error::Overflow));

        let mut pair_count_max = LagCorrelations::<1, Checked, u8, i8>::new();
        pair_count_max.update(1).unwrap();
        pair_count_max.pairs[0].pairs = u8::MAX;
        assert_eq!(pair_count_max.update(1), Err(Error::Overflow));

        let mut older_sum_max = LagCorrelations::<1, Checked, u32, i8>::new();
        older_sum_max.update(10).unwrap();
        older_sum_max.pairs[0].older_sum = i64::MAX;
        assert_eq!(older_sum_max.update(1), Err(Error::Overflow));

        let mut newer_sum_max = LagCorrelations::<1, Checked, u32, i8>::new();
        newer_sum_max.update(1).unwrap();
        newer_sum_max.pairs[0].newer_sum = i64::MAX;
        assert_eq!(newer_sum_max.update(10), Err(Error::Overflow));

        let mut older_sq_max = LagCorrelations::<1, Checked, u32, i8>::new();
        older_sq_max.update(10).unwrap();
        older_sq_max.pairs[0].older_sum_of_squares = u64::MAX;
        assert_eq!(older_sq_max.update(1), Err(Error::Overflow));

        let mut newer_sq_max = LagCorrelations::<1, Checked, u32, i8>::new();
        newer_sq_max.update(1).unwrap();
        newer_sq_max.pairs[0].newer_sum_of_squares = u64::MAX;
        assert_eq!(newer_sq_max.update(10), Err(Error::Overflow));

        let mut p = PairAccumulator::<u8, i8>::ZERO;
        p.pairs = u8::MAX;
        let mut one = PairAccumulator::<u8, i8>::ZERO;
        one.pairs = 1;
        assert_eq!(p.merge::<Checked>(one), Err(Error::Overflow));

        let mut p = PairAccumulator::<u32, i8>::ZERO;
        p.older_sum = i64::MAX;
        let mut one = PairAccumulator::<u32, i8>::ZERO;
        one.older_sum = 1;
        assert_eq!(p.merge::<Checked>(one), Err(Error::Overflow));

        let mut p = PairAccumulator::<u32, i8>::ZERO;
        p.newer_sum = i64::MAX;
        let mut one = PairAccumulator::<u32, i8>::ZERO;
        one.newer_sum = 1;
        assert_eq!(p.merge::<Checked>(one), Err(Error::Overflow));

        let mut p = PairAccumulator::<u32, i8>::ZERO;
        p.older_sum_of_squares = u64::MAX;
        let mut one = PairAccumulator::<u32, i8>::ZERO;
        one.older_sum_of_squares = 1;
        assert_eq!(p.merge::<Checked>(one), Err(Error::Overflow));

        let mut p = PairAccumulator::<u32, i8>::ZERO;
        p.newer_sum_of_squares = u64::MAX;
        let mut one = PairAccumulator::<u32, i8>::ZERO;
        one.newer_sum_of_squares = 1;
        assert_eq!(p.merge::<Checked>(one), Err(Error::Overflow));

        let mut p = PairAccumulator::<u32, i8>::ZERO;
        p.product_sum = i64::MAX;
        let mut one = PairAccumulator::<u32, i8>::ZERO;
        one.product_sum = 1;
        assert_eq!(p.merge::<Checked>(one), Err(Error::Overflow));

        // Corrupt `PairAccumulator` triggers `Err(_)` -> `None` arm in `PairAccumulator::correlation_q30`.
        let mut bad_pair = PairAccumulator::<u32, i32>::ZERO;
        bad_pair.pairs = 2;
        bad_pair.older_sum_of_squares = 1;
        bad_pair.newer_sum_of_squares = 1;
        bad_pair.product_sum = 10;
        assert_eq!(bad_pair.correlation_q30(), None);

        // Merge overflow on `samples` and cross-boundary `pair.add`.
        let mut left = LagCorrelations::<1, Checked, u8, i8>::new();
        left.samples = u8::MAX;
        let mut right = LagCorrelations::<1, Checked, u8, i8>::new();
        right.update(1).unwrap();
        assert_eq!(left.merge(&right), Err(Error::Overflow));

        let mut cross_left = LagCorrelations::<1, Checked, u32, i8>::new();
        cross_left.update(10).unwrap();
        cross_left.pairs[0].product_sum = i64::MAX;
        let mut cross_right = LagCorrelations::<1, Checked, u32, i8>::new();
        cross_right.update(10).unwrap();
        assert_eq!(cross_left.merge(&cross_right), Err(Error::Overflow));

        // Arithmetic guard arms in `correlation_q30`, `correlation_denominator_q16`, `ceil_shift`, `ratio_fraction`.
        assert_eq!(correlation_q30::<false>(0, 0, 0, 0, 0, 0), Ok(None));
        assert_eq!(correlation_q30::<false>(2, 0, 0, 0, 1, 0), Ok(None));
        assert_eq!(
            correlation_q30::<false>(u32::MAX, 0, 0, 1, 1, i128::MAX),
            Err(Error::Overflow)
        );
        assert_eq!(
            correlation_q30::<false>(2, i128::MAX, 2, 1, 1, 0),
            Err(Error::Overflow)
        );
        assert_eq!(
            correlation_q30::<false>(1, 1_i128 << 63, 1_i128 << 63, 1, 1, i128::MIN + 1),
            Err(Error::Overflow)
        );
        assert_eq!(
            correlation_q30::<false>(u32::MAX, 0, 0, u128::MAX, 1, 0),
            Err(Error::Overflow)
        );
        assert_eq!(
            correlation_q30::<false>(1, 1_i128 << 65, 0, u128::MAX, 1, 0),
            Err(Error::Overflow)
        );
        assert_eq!(
            correlation_q30::<false>(1, 2, 0, 1, 1, 0),
            Err(Error::Overflow)
        );
        assert_eq!(
            correlation_q30::<false>(u32::MAX, 0, 0, 1, u128::MAX, 0),
            Err(Error::Overflow)
        );
        assert_eq!(
            correlation_q30::<false>(1, 0, 1_i128 << 65, 1, u128::MAX, 0),
            Err(Error::Overflow)
        );
        assert_eq!(
            correlation_q30::<false>(1, 0, 2, 1, 1, 0),
            Err(Error::Overflow)
        );
        // Violation of Cauchy-Schwarz causing `magnitude > denominator_q16` or `scaled > 1 << 30`.
        assert_eq!(
            correlation_q30::<false>(2, 0, 0, 1, 1, 1_000_000),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            correlation_q30::<false>(2, 0, 0, 1, 1, 2),
            Err(Error::Overflow)
        );
        let wider = (1_u128 << 112) - 1;
        assert_eq!(
            correlation_q30::<false>(1, 0, 0, wider, wider, 0),
            Err(Error::Overflow)
        );

        let below = (1_u128 << 111) - 1;
        assert_eq!(correlation_denominator_q16(below, below), Ok(1 << 127));
        assert_eq!(
            correlation_denominator_q16(wider, wider),
            Err(Error::Overflow)
        );
        assert_eq!(
            correlation_denominator_q16(0, 1),
            Err(Error::InvalidConfiguration)
        );
        // Unequal shifts in both argument orders.
        assert!(correlation_denominator_q16(1_u128 << 100, 1).is_ok());
        assert!(correlation_denominator_q16(1, 1_u128 << 100).is_ok());
        assert_eq!(
            super::concatenated_prefix::<2, i8>(&[1], 2, &[3, 4], 1),
            ([0, 0], 2)
        );
        assert_eq!(
            super::concatenated_prefix::<2, i8>(&[1, 2], 0, &[3], 2),
            ([0, 0], 2)
        );
        assert_eq!(
            super::concatenated_suffix(&[1_i8, 2], 5, &[3, 4], 1),
            ([0, 0], 2)
        );
        assert_eq!(
            super::concatenated_suffix(&[1_i8, 2], 1, &[3, 4], 5),
            ([0, 0], 2)
        );

        assert_eq!(shl_exact_non_zero(5, 0), Ok(5));
        assert_eq!(shl_exact_non_zero(1, 128), Err(Error::Overflow));
        assert_eq!(ceil_shift(0, 128), 0);
        assert_eq!(ceil_shift(5, 128), 1);
        assert_eq!(ceil_shift(u128::MAX, 127), 2);
        assert_eq!(ratio_fraction::<46>(1, 0), Err(Error::InvalidConfiguration));
        assert_eq!(ratio_fraction::<46>(2, 1), Err(Error::InvalidConfiguration));
        assert_eq!(ratio_fraction::<46>(1, 2), Ok(1 << 45));
        assert_eq!(ratio_fraction::<128>(1, 1), Ok(u128::MAX));

        // Configuration, `Slot`, `MergeSlot`, `reset`, and corrupt length guards.
        assert!(!lag_correlations_hold::<i16>(0));
        assert!(lag_correlations_hold::<i16>(32));
        assert!(!lag_correlations_hold::<i16>(64));
        let mut slot = LagCorrelations::<2, Checked, u32, i16>::new();
        let d = Slot::prepare(&slot, 4).unwrap();
        Slot::commit(&mut slot, d);
        let d2 = Slot::prepare(&slot, -4).unwrap();
        Slot::commit(&mut slot, d2);
        assert_eq!(Slot::snapshot(&slot)[0].pairs, 1);
        let mut empty = LagCorrelations::<2, Checked, u32, i16>::new();
        let md = MergeSlot::prepare_merge(&slot, &empty).unwrap();
        MergeSlot::commit_merge(&mut slot, md);
        Slot::reset(&mut slot);
        assert_eq!(Slot::snapshot(&slot)[0].pairs, 0);

        let mut bad = empty;
        bad.suffix_len = 3;
        assert_eq!(empty.merge(&bad), Err(Error::InvalidConfiguration));
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_lag_correlations_evaluate_at_compile_time() {
        const CORR: Option<i32> = {
            let mut left = LagCorrelations::<2, Checked, u16, i16>::new();
            assert!(left.update(0).is_ok());
            assert!(left.update(1).is_ok());
            let mut right = LagCorrelations::<2, Checked, u16, i16>::new();
            assert!(right.update(2).is_ok());
            assert!(right.update(3).is_ok());
            assert!(left.merge(&right).is_ok());
            left.snapshot()[0].correlation_q30
        };
        assert_eq!(CORR, Some(1 << 30));
    }
}
