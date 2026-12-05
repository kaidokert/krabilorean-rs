//! Shared fixed-range linear histogram semantics.

use core::marker::PhantomData;
use core::num::NonZeroU64;

use crate::Error;
use crate::distribution::{Bucket, ValueBounds};
use crate::policy::CounterWord;
use crate::sample::HistogramWord;

/// Inclusive sample bounds `lower..=upper` with `lower <= upper` guaranteed by construction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HistogramBounds<S> {
    /// Lowest in-range sample, included in bin zero.
    lower: S,
    /// Highest in-range sample, included in the final bin.
    upper: S,
}

c0nst::c0nst! {
    impl<S: HistogramWord> HistogramBounds<S> {
        /// Creates inclusive bounds with a non-empty range (`lower <= upper`).
        #[inline]
        pub c0nst fn new(lower: S, upper: S) -> Result<Self, Error>
        where
            S: [c0nst] HistogramWord,
        {
            if lower.to_i64() > upper.to_i64() {
                Err(Error::InvalidConfiguration)
            } else {
                Ok(Self { lower, upper })
            }
        }

        /// Returns the number of distinct integer sample values in the range, in `1..=2^S::BITS`.
        pub c0nst fn span(self) -> NonZeroU64
        where
            S: [c0nst] HistogramWord,
        {
            S::span_values(self.lower, self.upper, crate::sealed::Internal::new())
        }

        /// Returns whether `self` and `other` have identical lower and upper bounds.
        pub c0nst fn eq_bounds(self, other: Self) -> bool
        where
            S: [c0nst] HistogramWord,
        {
            self.lower.to_i64() == other.lower.to_i64()
                && self.upper.to_i64() == other.upper.to_i64()
        }
    }
}

impl<S: Copy> HistogramBounds<S> {
    /// Crate-internal constructor for callers that have already established `lower <= upper`.
    pub(crate) const fn from_ordered(lower: S, upper: S) -> Self {
        Self { lower, upper }
    }

    /// Returns the inclusive lower bound.
    pub const fn lower(self) -> S {
        self.lower
    }

    /// Returns the inclusive upper bound.
    pub const fn upper(self) -> S {
        self.upper
    }
}

macro_rules! const_histogram_bounds {
    ($($word:ty => $method:ident),+ $(,)?) => {$(
        impl HistogramBounds<$word> {
            /// Creates inclusive bounds in constant evaluation on stable Rust.
            pub const fn $method(lower: $word, upper: $word) -> Result<Self, Error> {
                if lower > upper {
                    Err(Error::InvalidConfiguration)
                } else {
                    Ok(Self { lower, upper })
                }
            }
        }
    )+};
}

const_histogram_bounds!(
    i8 => from_i8,
    i16 => from_i16,
    i32 => from_i32,
    u8 => from_u8,
    u16 => from_u16,
    u32 => from_u32,
);

macro_rules! const_fixed_histogram_bounds {
    ($($fixed:ident ($leq:ident) => $method:ident),+ $(,)?) => {$(
        impl<Frac: const_fixed::types::extra::$leq> HistogramBounds<const_fixed::$fixed<Frac>> {
            /// Creates inclusive bounds in constant evaluation on stable Rust.
            pub const fn $method(
                lower: const_fixed::$fixed<Frac>,
                upper: const_fixed::$fixed<Frac>,
            ) -> Result<Self, Error> {
                if lower.to_bits() > upper.to_bits() {
                    Err(Error::InvalidConfiguration)
                } else {
                    Ok(Self { lower, upper })
                }
            }
        }
    )+};
}

const_fixed_histogram_bounds!(
    FixedI8(LeEqU8) => from_fixed_i8,
    FixedI16(LeEqU16) => from_fixed_i16,
    FixedI32(LeEqU32) => from_fixed_i32,
    FixedU8(LeEqU8) => from_fixed_u8,
    FixedU16(LeEqU16) => from_fixed_u16,
    FixedU32(LeEqU32) => from_fixed_u32,
);

/// The lowest-index bin holding the most samples, with its count.
///
/// A histogram has a mode exactly when it holds at least one in-range sample, so the count is
/// never zero. `C` is the histogram's counter word; `B` is the bin index (`u32` by default, since
/// configurable histograms cap bin counts at `u32::MAX`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HistogramMode<C: CounterWord, B = u32> {
    /// Lowest index among the bins with the largest count.
    pub bin: B,
    /// Samples in that bin.
    pub count: C::NonZero,
}

const _: () = assert!(
    core::mem::size_of::<Option<HistogramMode<u8>>>() == core::mem::size_of::<HistogramMode<u8>>()
        && core::mem::size_of::<Option<HistogramMode<u16>>>()
            == core::mem::size_of::<HistogramMode<u16>>()
        && core::mem::size_of::<Option<HistogramMode<u32>>>()
            == core::mem::size_of::<HistogramMode<u32>>()
        && core::mem::size_of::<Option<HistogramMode<u64>>>()
            == core::mem::size_of::<HistogramMode<u64>>()
);

c0nst::c0nst! {
    /// The lowest-index mode of `counts`, or `None` when every count is zero.
    #[inline]
    pub(crate) c0nst fn lowest_mode<C: [c0nst] CounterWord>(
        counts: &[C],
    ) -> Option<HistogramMode<C>> {
        let mut mode: Option<HistogramMode<C>> = None;
        let mut largest = C::ZERO;
        let mut rest = counts;
        let mut index = 0_u32;
        while let [count, tail @ ..] = rest {
            // `count > largest` exactly when `count - largest` neither underflows nor is zero.
            // Comparing in the counter's own width keeps 8- and 16-bit targets off `u64`
            // arithmetic.
            let exceeds = match count.checked_sub(largest) {
                Some(difference) => difference.into_nonzero().is_some(),
                None => false,
            };
            if exceeds {
                if let Some(nonzero) = count.into_nonzero() {
                    largest = *count;
                    mode = Some(HistogramMode {
                        bin: index,
                        count: nonzero,
                    });
                }
            }
            rest = tail;
            index = index.saturating_add(1);
        }
        mode
    }
}

/// Classification of one sample relative to histogram bounds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HistogramClass {
    Below,
    Bin(usize),
    Above,
}

/// Validates the compile-time bin count.
pub const fn bins_are_valid<const BINS: usize>() -> bool {
    BINS > 0 && BINS <= u32::MAX as usize && BINS <= usize::MAX - 2
}

/// Width in bits of the unsigned arithmetic that computes a linear bin for a `word_bits`-bit
/// sample word and `bins` bins: 16, 32, or 64.
///
/// The bin is `floor(offset * bins / span)` with `offset = sample - lower`. For a `w`-bit word,
/// `offset <= 2^w - 1` and `1 <= span <= 2^w`. An `n`-bit unsigned type with `n > w` holds the
/// span, and holds the product whenever `bins <= 2^(n - w)`, because then
/// `offset * bins <= (2^w - 1) * 2^(n - w) < 2^n`. The narrowest `n` in `{16, 32}` that meets both
/// is chosen, and 64 otherwise. Every width gives the same bin; a narrower one avoids a wider
/// software division on cores without a hardware divide instruction.
///
/// With `bins` up to the [`bins_are_valid`] cap of `u32::MAX`:
///
/// | Word | 16 bits | 32 bits | 64 bits |
/// |---|---|---|---|
/// | `i8`, `u8` | `bins <= 2^8` | `bins <= 2^24` | above |
/// | `i16`, `u16` | never | `bins <= 2^16` | above |
/// | `i32`, `u32` | never | never | always |
///
/// Because this selection is worst-case over every range of the word, [`classify`] rechecks the
/// 64-bit case against [`narrow_bin_last`] and still divides in `u32` when the configured range
/// fits.
pub(crate) const fn bin_arithmetic_bits(word_bits: u32, bins: u64) -> u32 {
    if word_bits < 16 && bins <= 1 << (16 - word_bits) {
        16
    } else if word_bits < 32 && bins <= 1 << (32 - word_bits) {
        32
    } else {
        64
    }
}

/// Largest `last = upper - lower` for which a linear bin over `bins` bins fits in `u32`
/// arithmetic.
///
/// Because `offset <= last`, `offset * bins <= u32::MAX` holds when `last <= u32::MAX / bins`, and
/// `span = last + 1 <= u32::MAX` holds when `last <= u32::MAX - 1`. Returns `0` when `bins == 0` so
/// unreached monomorphizations gated behind a fallible `BINS` check do not fail `const` evaluation.
pub(crate) const fn narrow_bin_last(bins: u64) -> u64 {
    if bins == 0 {
        return 0;
    }
    let product_limit = u32::MAX as u64 / bins;
    let span_limit = u32::MAX as u64 - 1;
    if product_limit < span_limit {
        product_limit
    } else {
        span_limit
    }
}

c0nst::c0nst! {
    /// Maps a sample to its inclusive integer-domain linear bin or out-of-range side.
    ///
    /// Callers must validate `BINS` with [`bins_are_valid`]. The bin is
    /// `floor((sample - lower) * BINS / span)`, computed in the width [`bin_arithmetic_bits`]
    /// selects for the word and `BINS`. In the 64-bit arm `offset < 2^S::BITS <= 2^32` and
    /// `BINS <= u32::MAX`, so the product is below `2^64` and `1 <= span <= 2^32`. When
    /// `upper - lower` is at most [`narrow_bin_last`], that arm divides in `u32` instead, skipping
    /// the 64-bit software division call at runtime on 32-bit targets.
    #[inline]
    pub(crate) c0nst fn classify<const BINS: usize, S: [c0nst] HistogramWord>(
        bounds: HistogramBounds<S>,
        sample: S,
    ) -> HistogramClass {
        if !sample.at_or_above(bounds.lower) {
            return HistogramClass::Below;
        }
        if sample.above(bounds.upper) {
            return HistogramClass::Above;
        }

        let offset = sample.offset_from(bounds.lower, crate::sealed::Internal::new());
        // `span - 1`, built into a nonzero span in each arm's own width: narrowing a wider
        // nonzero type drops the nonzero proof and leaves a division-by-zero panic path.
        let last = bounds
            .upper
            .offset_from(bounds.lower, crate::sealed::Internal::new());
        // Outer width is chosen at compile time for each word and `BINS`. In the 16- and 32-bit
        // arms, `bin_arithmetic_bits` proves that `offset`, `span >= 1`, and `offset * BINS` fit
        // the selected width, so no span saturates; the 64-bit arm rechecks `narrow_bin_last`
        // below. In every case `offset < span` implies `index < BINS`.
        let index = match const { bin_arithmetic_bits(S::BITS, BINS as u64) } {
            16 => {
                let span = core::num::NonZeroU16::MIN.saturating_add(last as u16);
                ((offset as u16 * BINS as u16) / span.get()) as usize
            }
            32 => {
                let span = core::num::NonZeroU32::MIN.saturating_add(last as u32);
                ((offset as u32 * BINS as u32) / span.get()) as usize
            }
            _ => {
                if last <= const { narrow_bin_last(BINS as u64) } {
                    // `offset <= last <= narrow_bin_last(BINS)`, so `offset`, `span`, and
                    // `offset * BINS` fit `u32`; `bins_are_valid` caps `BINS` at `u32::MAX`.
                    let span = core::num::NonZeroU32::MIN.saturating_add(last as u32);
                    ((offset as u32 * BINS as u32) / span.get()) as usize
                } else {
                    let span = NonZeroU64::MIN.saturating_add(last);
                    ((offset * BINS as u64) / span.get()) as usize
                }
            }
        };
        HistogramClass::Bin(index)
    }

    /// Returns the inclusive sample bounds of linear bin `bin`, at any width.
    ///
    /// Bin `k` holds the offsets `ceil(k * span / bins) ..= ceil((k + 1) * span / bins) - 1`.
    /// Returns `None` for an empty bin (more bins than distinct values in `bounds`) or an index
    /// past the last bin.
    pub(crate) c0nst fn linear_bin_bounds<S: [c0nst] HistogramWord>(
        bounds: HistogramBounds<S>,
        bins: usize,
        bin: usize,
    ) -> Option<HistogramBounds<S>> {
        if bins == 0 || bins > (u32::MAX as usize) || bin >= bins {
            return None;
        }
        // `upper - lower + 1`, not `bounds.span()`: the saturating nonzero construction hides that
        // the width is at most `2^32`, and the products below then compile to full 64-bit
        // multiplies.
        let width = bounds
            .upper
            .offset_from(bounds.lower, crate::sealed::Internal::new())
            + 1;
        let bins_u64 = bins as u64;
        let bin_u64 = bin as u64;
        let first_offset = (bin_u64 * width).div_ceil(bins_u64);
        let after_offset = ((bin_u64 + 1) * width).div_ceil(bins_u64);
        if first_offset >= after_offset {
            return None;
        }
        let base = bounds.lower.to_i64();
        // `0 <= first_offset < after_offset <= width`, so `lower <= upper` and both endpoints lie
        // within `bounds.lower..=bounds.upper` and always fit `S`.
        let lower = match S::try_from_i64(base + first_offset as i64) {
            Some(value) => value,
            None => bounds.lower,
        };
        let upper = match S::try_from_i64(base + (after_offset - 1) as i64) {
            Some(value) => value,
            None => bounds.upper,
        };
        Some(HistogramBounds::from_ordered(lower, upper))
    }

    /// Returns one complete-domain bucket from a linear histogram snapshot: the below-range
    /// bucket `S::MIN..=lower - 1`, the in-range bins, then the above-range bucket
    /// `upper + 1..=S::MAX`. An edge bucket is `None` when the bounds reach that end of the word.
    pub(crate) c0nst fn linear_bucket<C: Copy, S: [c0nst] HistogramWord>(
        bounds: HistogramBounds<S>,
        counts: &[C],
        below: C,
        above: C,
        index: usize,
    ) -> Option<Bucket<C, S>> {
        let bins = counts.len();
        if bins == 0 || bins > (u32::MAX as usize) {
            return None;
        }
        if index == 0 {
            if !bounds.lower.above(S::MIN) {
                return None;
            }
            // `bounds.lower > S::MIN`, so `bounds.lower - 1` lies within `S::MIN..=S::MAX`.
            let upper = match S::try_from_i64(bounds.lower.to_i64() - 1) {
                Some(value) => value,
                None => S::MIN,
            };
            return Some(Bucket {
                values: ValueBounds::from_ordered(S::MIN, upper),
                count: below,
            });
        }
        let bin = index - 1;
        if bin == bins {
            if !S::MAX.above(bounds.upper) {
                return None;
            }
            // `bounds.upper < S::MAX`, so `bounds.upper + 1` lies within `S::MIN..=S::MAX`.
            let lower = match S::try_from_i64(bounds.upper.to_i64() + 1) {
                Some(value) => value,
                None => S::MAX,
            };
            return Some(Bucket {
                values: ValueBounds::from_ordered(lower, S::MAX),
                count: above,
            });
        }
        let Some((_, [count, ..])) = counts.split_at_checked(bin) else {
            return None;
        };
        let bin_bounds = match linear_bin_bounds::<S>(bounds, bins, bin) {
            Some(bin_bounds) => bin_bounds,
            None => return None,
        };
        Some(Bucket {
            values: ValueBounds::from_histogram_bounds(bin_bounds),
            count: *count,
        })
    }
}

c0nst::c0nst! {
    /// Bounds storage and sample classification strategy for
    /// [`LinearHistogram`](crate::online::LinearHistogram).
    ///
    /// [`HistogramBounds`] stores bounds chosen at runtime and divides each in-range sample by the
    /// stored span. [`ConstBounds`] (for integer words) and [`ConstFixedBounds`] (for fixed-point
    /// words) encode the bounds in the type instead. Because they occupy zero bytes, a freshly
    /// constructed histogram is all zero bytes, allowing a `static` instance to reside in `.bss`
    /// with no `.data` initializer image in flash. With a compile-time constant span, the optimizer
    /// can replace runtime division with bit shifts (for power-of-two spans) or constant-reciprocal
    /// multiplication.
    ///
    /// Tradeoff: each distinct constant-bounds type monomorphizes its own `update` and `merge`
    /// code, whereas [`HistogramBounds`] histograms with identical `BINS`, overflow policy, counter
    /// word, and sample word share one implementation. Prefer constant bounds when the eliminated
    /// `.data` initializer (roughly `(BINS + 3) * size_of::<C>()` bytes per `static` histogram)
    /// saves more flash than the extra monomorphization costs, or when avoiding runtime division on
    /// the sample path matters more than code size.
    pub c0nst trait LinearBounds<S: [c0nst] HistogramWord>:
        [c0nst] crate::sealed::LinearBounds<S> + Copy
    {
        /// Returns the inclusive bounds for snapshots and bucket queries.
        fn bounds(&self) -> HistogramBounds<S>;
    }

    c0nst impl<S: [c0nst] HistogramWord> crate::sealed::LinearBounds<S> for HistogramBounds<S> {
        const VALID: () = ();

        #[inline(always)]
        fn classify<const BINS: usize>(&self, sample: S) -> HistogramClass {
            classify::<BINS, S>(*self, sample)
        }

        #[inline(always)]
        fn matches(&self, other: &Self) -> bool {
            self.eq_bounds(*other)
        }
    }

    c0nst impl<S: [c0nst] HistogramWord> LinearBounds<S> for HistogramBounds<S> {
        #[inline(always)]
        fn bounds(&self) -> HistogramBounds<S> {
            *self
        }
    }

    c0nst impl<const LOWER: i64, const UPPER: i64, S: [c0nst] HistogramWord>
        crate::sealed::LinearBounds<S> for ConstBounds<LOWER, UPPER>
    {
        const VALID: () = {
            assert!(
                !<S as crate::sealed::SampleWord>::FIXED_POINT,
                "ConstBounds requires an integer sample word; use ConstFixedBounds for fixed-point words"
            );
            assert!(
                raw_bounds_fit::<S>(LOWER, UPPER),
                "ConstBounds needs LOWER <= UPPER, both within the sample word"
            );
        };

        #[inline(always)]
        fn classify<const BINS: usize>(&self, sample: S) -> HistogramClass {
            let () = <Self as crate::sealed::LinearBounds<S>>::VALID;
            classify_raw::<LOWER, UPPER, BINS, S>(sample)
        }

        #[inline(always)]
        fn matches(&self, _: &Self) -> bool {
            let () = <Self as crate::sealed::LinearBounds<S>>::VALID;
            true
        }
    }

    c0nst impl<const LOWER: i64, const UPPER: i64, S: [c0nst] HistogramWord> LinearBounds<S>
        for ConstBounds<LOWER, UPPER>
    {
        #[inline(always)]
        fn bounds(&self) -> HistogramBounds<S> {
            let () = <Self as crate::sealed::LinearBounds<S>>::VALID;
            raw_bounds::<LOWER, UPPER, S>()
        }
    }

    c0nst impl<S: [c0nst] HistogramWord, const LOWER_BITS: i64, const UPPER_BITS: i64>
        crate::sealed::LinearBounds<S> for ConstFixedBounds<S, LOWER_BITS, UPPER_BITS>
    {
        const VALID: () = {
            assert!(
                <S as crate::sealed::SampleWord>::FIXED_POINT,
                "ConstFixedBounds requires a fixed-point sample word; use ConstBounds for integer words"
            );
            assert!(
                raw_bounds_fit::<S>(LOWER_BITS, UPPER_BITS),
                "ConstFixedBounds needs LOWER_BITS <= UPPER_BITS, both within the sample word's bits"
            );
        };

        #[inline(always)]
        fn classify<const BINS: usize>(&self, sample: S) -> HistogramClass {
            let () = <Self as crate::sealed::LinearBounds<S>>::VALID;
            classify_raw::<LOWER_BITS, UPPER_BITS, BINS, S>(sample)
        }

        #[inline(always)]
        fn matches(&self, _: &Self) -> bool {
            let () = <Self as crate::sealed::LinearBounds<S>>::VALID;
            true
        }
    }

    c0nst impl<S: [c0nst] HistogramWord, const LOWER_BITS: i64, const UPPER_BITS: i64>
        LinearBounds<S> for ConstFixedBounds<S, LOWER_BITS, UPPER_BITS>
    {
        #[inline(always)]
        fn bounds(&self) -> HistogramBounds<S> {
            let () = <Self as crate::sealed::LinearBounds<S>>::VALID;
            raw_bounds::<LOWER_BITS, UPPER_BITS, S>()
        }
    }

    /// Caller invariant: `raw_bounds_fit::<S>(LOWER, UPPER)`.
    #[inline(always)]
    c0nst fn raw_bounds<const LOWER: i64, const UPPER: i64, S: [c0nst] HistogramWord>(
    ) -> HistogramBounds<S> {
        let internal = crate::sealed::Internal::new();
        HistogramBounds::from_ordered(
            <S as crate::sealed::SampleWord>::from_raw_i64(LOWER, internal),
            <S as crate::sealed::SampleWord>::from_raw_i64(UPPER, internal),
        )
    }

    /// Classifies `sample` against compile-time raw bounds `LOWER..=UPPER` so the span is a
    /// compile-time constant. Callers hold [`raw_bounds_fit`] and [`bins_are_valid`].
    ///
    /// Because the span is at most `2^32`, `offset < 2^32`; with `BINS <= u32::MAX` the 64-bit
    /// product stays below `2^64`. The `u32` arm uses the same [`narrow_bin_last`] limit as
    /// [`classify`], and both divisors are nonzero constants.
    #[inline(always)]
    c0nst fn classify_raw<
        const LOWER: i64,
        const UPPER: i64,
        const BINS: usize,
        S: [c0nst] HistogramWord,
    >(
        sample: S,
    ) -> HistogramClass {
        let value = sample.to_i64();
        if value < LOWER {
            return HistogramClass::Below;
        }
        if value > UPPER {
            return HistogramClass::Above;
        }
        let offset = (value - LOWER) as u64;
        let index = if const { (UPPER - LOWER) as u64 <= narrow_bin_last(BINS as u64) } {
            // Both arms' `const` blocks are evaluated for every monomorphization; spans above
            // `u32::MAX` take the `u64` arm, so clamping here avoids compile-time `u32` overflow
            // without changing any runtime division.
            let span = const {
                let span = (UPPER - LOWER) as u64 + 1;
                if span > u32::MAX as u64 { u32::MAX } else { span as u32 }
            };
            (offset as u32 * BINS as u32) / span
        } else {
            ((offset * BINS as u64) / const { (UPPER - LOWER) as u64 + 1 }) as u32
        };
        HistogramClass::Bin(index as usize)
    }
}

const fn raw_bounds_fit<S: HistogramWord>(lower: i64, upper: i64) -> bool {
    lower <= upper
        && lower >= <S as crate::sealed::SampleWord>::RAW_MIN
        && upper <= <S as crate::sealed::SampleWord>::RAW_MAX
}

/// Inclusive bounds `LOWER..=UPPER` of an integer sample word, encoded in the type.
///
/// Zero-sized; see [`LinearBounds`] for `.bss` placement and flash tradeoffs. Constructing a
/// histogram or reading [`LinearBounds::bounds`] fails to compile unless the sample word is an
/// integer, `LOWER <= UPPER`, and both fit the sample word. Because this check runs during
/// monomorphization and `const` evaluation, `cargo check` alone does not report it on runtime call
/// sites.
///
/// ```
/// use krabilorean::histogram::ConstBounds;
/// use krabilorean::online::LinearHistogram;
/// use krabilorean::policy::Checked;
///
/// let mut histogram =
///     LinearHistogram::<32, Checked, u32, i16, ConstBounds<-256, 255>>::new(ConstBounds)
///         .expect("32 bins are valid");
/// histogram.update(-1).expect("no counter is full");
/// assert_eq!(histogram.snapshot().counts[15], 1);
/// ```
///
/// Fixed-point sample words require [`ConstFixedBounds`]:
///
/// ```compile_fail
/// use const_fixed::{FixedI16, types::extra::U8};
/// use krabilorean::histogram::ConstBounds;
/// use krabilorean::online::LinearHistogram;
/// use krabilorean::policy::Checked;
///
/// let _ = LinearHistogram::<4, Checked, u32, FixedI16<U8>, ConstBounds<-256, 255>>::new(ConstBounds);
/// ```
///
/// Bounds outside the sample word fail to compile:
///
/// ```compile_fail
/// use krabilorean::histogram::ConstBounds;
/// use krabilorean::online::LinearHistogram;
/// use krabilorean::policy::Checked;
///
/// let _ = LinearHistogram::<4, Checked, u32, i8, ConstBounds<-200, 7>>::new(ConstBounds);
/// ```
///
/// Reversed bounds fail to compile, both at histogram construction and via direct
/// [`LinearBounds::bounds`]:
///
/// ```compile_fail
/// use krabilorean::histogram::ConstBounds;
/// use krabilorean::online::LinearHistogram;
/// use krabilorean::policy::Checked;
///
/// let _ = LinearHistogram::<4, Checked, u32, i16, ConstBounds<7, -8>>::new(ConstBounds);
/// ```
///
/// ```compile_fail
/// use krabilorean::histogram::{ConstBounds, HistogramBounds, LinearBounds};
///
/// let _: HistogramBounds<i16> = ConstBounds::<7, -8>.bounds();
/// ```
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ConstBounds<const LOWER: i64, const UPPER: i64>;

impl<const LOWER: i64, const UPPER: i64> crate::sealed::ConstBounds for ConstBounds<LOWER, UPPER> {}

/// Inclusive bounds of a fixed-point sample word `S`, encoded in the type as raw bits.
///
/// Zero-sized; see [`LinearBounds`] for `.bss` placement and flash tradeoffs. Use
/// [`const_fixed_bounds!`](crate::const_fixed_bounds) to write this type from bounds in sample
/// units. Because Rust const generics cannot be fixed-point types, bounds are encoded as raw bits
/// so fractional endpoints (such as one `S::DELTA` below a power of two, keeping the raw span a
/// power of two) remain representable; `S` binds the fixed-point type so raw bits from one
/// fractional scale cannot be reused with another.
///
/// Constructing `ConstFixedBounds`, a histogram over it, or reading [`LinearBounds::bounds`] fails
/// to compile unless `S` is fixed-point, `LOWER_BITS <= UPPER_BITS`, and both fit `S`. Concrete
/// uses of [`Self::NEW`] and `const` evaluation report this under `cargo check`; generic uses and
/// runtime [`Self::new`] or [`Default::default`] calls defer it to monomorphization, so
/// `cargo check` alone does not report them.
///
/// ```
/// use const_fixed::{FixedI16, types::extra::U8};
/// use krabilorean::online::LinearHistogram;
/// use krabilorean::policy::Checked;
///
/// type Amps = FixedI16<U8>;
/// // -16.0 ..= 16.0 - DELTA spans 2^13 raw values.
/// type Range = krabilorean::const_fixed_bounds!(Amps, "-16", "15.99609375");
/// let histogram = LinearHistogram::<8, Checked, u32, Amps, Range>::new(Range::NEW)
///     .expect("8 bins are valid");
/// assert_eq!(histogram.bounds().lower(), Amps::lit("-16"));
/// ```
///
/// Integer sample words require [`ConstBounds`]:
///
/// ```compile_fail
/// use krabilorean::histogram::ConstFixedBounds;
/// use krabilorean::online::LinearHistogram;
/// use krabilorean::policy::Checked;
///
/// let _ = LinearHistogram::<4, Checked, u32, i16, ConstFixedBounds<i16, -8, 7>>::new(
///     ConstFixedBounds::NEW,
/// );
/// ```
///
/// Raw bits outside the word fail to compile:
///
/// ```compile_fail
/// use const_fixed::{FixedU8, types::extra::U4};
/// use krabilorean::histogram::ConstFixedBounds;
/// use krabilorean::online::LinearHistogram;
/// use krabilorean::policy::Checked;
///
/// type Word = FixedU8<U4>;
/// let _ = LinearHistogram::<4, Checked, u32, Word, ConstFixedBounds<Word, 0, 256>>::new(
///     ConstFixedBounds::NEW,
/// );
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConstFixedBounds<S, const LOWER_BITS: i64, const UPPER_BITS: i64>(
    PhantomData<fn() -> S>,
);

impl<S: HistogramWord, const LOWER_BITS: i64, const UPPER_BITS: i64>
    ConstFixedBounds<S, LOWER_BITS, UPPER_BITS>
{
    /// Validated bounds instance; concrete uses check bounds under `cargo check`.
    pub const NEW: Self = Self::new();

    /// Creates a validated bounds instance (checked in `const` evaluation or at monomorphization).
    pub const fn new() -> Self {
        let () = <Self as crate::sealed::LinearBounds<S>>::VALID;
        Self(PhantomData)
    }
}

impl<S: HistogramWord, const LOWER_BITS: i64, const UPPER_BITS: i64> Default
    for ConstFixedBounds<S, LOWER_BITS, UPPER_BITS>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<S, const LOWER_BITS: i64, const UPPER_BITS: i64> crate::sealed::ConstBounds
    for ConstFixedBounds<S, LOWER_BITS, UPPER_BITS>
{
}

/// Expands to [`ConstFixedBounds`](crate::histogram::ConstFixedBounds) for `Word` and inclusive
/// bounds in sample units.
///
/// `const_fixed_bounds!(Word, "lower", "upper")` parses each bound with `<Word>::lit` at compile
/// time (rounding inexact literals to the nearest representable value, with ties to even) and
/// extracts its raw bits, failing compilation if either literal is invalid or overflows `Word`.
/// The resulting type implements [`LinearBounds`](crate::histogram::LinearBounds) only for `Word`.
///
/// ```
/// use const_fixed::{FixedI16, types::extra::U8};
/// use krabilorean::histogram::ConstFixedBounds;
///
/// type Amps = FixedI16<U8>;
/// let _: krabilorean::const_fixed_bounds!(Amps, "-0.5", "0.49609375") =
///     ConstFixedBounds::<Amps, -128, 127>::NEW;
/// ```
///
/// Bounds parsed for one fractional scale cannot be used with another:
///
/// ```compile_fail,E0599
/// use const_fixed::{FixedI16, types::extra::{U4, U8}};
/// use krabilorean::online::LinearHistogram;
/// use krabilorean::policy::Checked;
///
/// type RangeU8 = krabilorean::const_fixed_bounds!(FixedI16<U8>, "0", "1");
/// let _ = LinearHistogram::<4, Checked, u32, FixedI16<U4>, RangeU8>::new(RangeU8::NEW);
/// ```
#[macro_export]
macro_rules! const_fixed_bounds {
    ($word:ty, $lower:literal, $upper:literal $(,)?) => {
        $crate::histogram::ConstFixedBounds<
            $word,
            { <$word>::lit($lower).to_bits() as i64 },
            { <$word>::lit($upper).to_bits() as i64 },
        >
    };
}

#[cfg(test)]
mod tests {
    use core::num::{NonZeroU8, NonZeroU32, NonZeroU64};

    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};

    use super::{
        HistogramBounds, HistogramClass, HistogramMode, bin_arithmetic_bits, bins_are_valid,
        classify, linear_bin_bounds, linear_bucket, lowest_mode, narrow_bin_last,
    };
    use crate::Error;
    use crate::distribution::ValueBounds;
    use crate::sample::HistogramWord;

    #[test]
    fn invalid_bounds_and_bin_counts_are_rejected() {
        assert_eq!(
            HistogramBounds::<i16>::new(10, -10),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            HistogramBounds::<u8>::new(20, 19),
            Err(Error::InvalidConfiguration)
        );
        let a = HistogramBounds::<i16>::new(-4, 3).expect("valid");
        let b = HistogramBounds::<i16>::new(-4, 4).expect("valid");
        assert!(a.eq_bounds(a));
        assert!(!a.eq_bounds(b));
        assert!(!bins_are_valid::<0>());
        assert!(bins_are_valid::<1>());
        assert!(bins_are_valid::<16>());

        const I8_BOUNDS: Result<HistogramBounds<i8>, Error> = HistogramBounds::from_i8(-4, 3);
        const I16_BOUNDS: Result<HistogramBounds<i16>, Error> = HistogramBounds::from_i16(-4, 3);
        const I32_BOUNDS: Result<HistogramBounds<i32>, Error> = HistogramBounds::from_i32(-4, 3);
        const U8_BOUNDS: Result<HistogramBounds<u8>, Error> = HistogramBounds::from_u8(1, 3);
        const U16_BOUNDS: Result<HistogramBounds<u16>, Error> = HistogramBounds::from_u16(1, 3);
        const U32_BOUNDS: Result<HistogramBounds<u32>, Error> = HistogramBounds::from_u32(1, 3);
        assert_eq!(I8_BOUNDS, HistogramBounds::from_i8(-4, 3));
        assert_eq!(I16_BOUNDS, HistogramBounds::from_i16(-4, 3));
        assert_eq!(I32_BOUNDS, HistogramBounds::from_i32(-4, 3));
        assert_eq!(U8_BOUNDS, HistogramBounds::from_u8(1, 3));
        assert_eq!(U16_BOUNDS, HistogramBounds::from_u16(1, 3));
        assert_eq!(U32_BOUNDS, HistogramBounds::from_u32(1, 3));
        assert_eq!(
            HistogramBounds::from_i8(3, -4),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            HistogramBounds::from_i16(3, -4),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            HistogramBounds::from_i32(3, -4),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            HistogramBounds::from_u8(4, 3),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            HistogramBounds::from_u16(4, 3),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            HistogramBounds::from_u32(4, 3),
            Err(Error::InvalidConfiguration)
        );

        const FIXED_I8_BOUNDS: Result<HistogramBounds<FixedI8<U4>>, Error> =
            HistogramBounds::from_fixed_i8(FixedI8::from_bits(-4), FixedI8::from_bits(3));
        const FIXED_I16_BOUNDS: Result<HistogramBounds<FixedI16<U8>>, Error> =
            HistogramBounds::from_fixed_i16(FixedI16::from_bits(-4), FixedI16::from_bits(3));
        const FIXED_I32_BOUNDS: Result<HistogramBounds<FixedI32<U16>>, Error> =
            HistogramBounds::from_fixed_i32(FixedI32::from_bits(-4), FixedI32::from_bits(3));
        const FIXED_U8_BOUNDS: Result<HistogramBounds<FixedU8<U4>>, Error> =
            HistogramBounds::from_fixed_u8(FixedU8::from_bits(1), FixedU8::from_bits(3));
        const FIXED_U16_BOUNDS: Result<HistogramBounds<FixedU16<U8>>, Error> =
            HistogramBounds::from_fixed_u16(FixedU16::from_bits(1), FixedU16::from_bits(3));
        const FIXED_U32_BOUNDS: Result<HistogramBounds<FixedU32<U16>>, Error> =
            HistogramBounds::from_fixed_u32(FixedU32::from_bits(1), FixedU32::from_bits(3));
        assert_eq!(
            FIXED_I8_BOUNDS,
            HistogramBounds::from_fixed_i8(FixedI8::<U4>::from_bits(-4), FixedI8::from_bits(3))
        );
        assert_eq!(
            FIXED_I8_BOUNDS,
            HistogramBounds::new(FixedI8::<U4>::from_bits(-4), FixedI8::from_bits(3))
        );
        assert_eq!(
            FIXED_I16_BOUNDS,
            HistogramBounds::from_fixed_i16(FixedI16::<U8>::from_bits(-4), FixedI16::from_bits(3))
        );
        assert_eq!(
            FIXED_I16_BOUNDS,
            HistogramBounds::new(FixedI16::<U8>::from_bits(-4), FixedI16::from_bits(3))
        );
        assert_eq!(
            FIXED_I32_BOUNDS,
            HistogramBounds::from_fixed_i32(FixedI32::<U16>::from_bits(-4), FixedI32::from_bits(3))
        );
        assert_eq!(
            FIXED_I32_BOUNDS,
            HistogramBounds::new(FixedI32::<U16>::from_bits(-4), FixedI32::from_bits(3))
        );
        assert_eq!(
            FIXED_U8_BOUNDS,
            HistogramBounds::from_fixed_u8(FixedU8::<U4>::from_bits(1), FixedU8::from_bits(3))
        );
        assert_eq!(
            FIXED_U8_BOUNDS,
            HistogramBounds::new(FixedU8::<U4>::from_bits(1), FixedU8::from_bits(3))
        );
        assert_eq!(
            FIXED_U16_BOUNDS,
            HistogramBounds::from_fixed_u16(FixedU16::<U8>::from_bits(1), FixedU16::from_bits(3))
        );
        assert_eq!(
            FIXED_U16_BOUNDS,
            HistogramBounds::new(FixedU16::<U8>::from_bits(1), FixedU16::from_bits(3))
        );
        assert_eq!(
            FIXED_U32_BOUNDS,
            HistogramBounds::from_fixed_u32(FixedU32::<U16>::from_bits(1), FixedU32::from_bits(3))
        );
        assert_eq!(
            FIXED_U32_BOUNDS,
            HistogramBounds::new(FixedU32::<U16>::from_bits(1), FixedU32::from_bits(3))
        );
        assert_eq!(
            HistogramBounds::from_fixed_i8(FixedI8::<U4>::from_bits(3), FixedI8::from_bits(-4)),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            HistogramBounds::from_fixed_i16(FixedI16::<U8>::from_bits(3), FixedI16::from_bits(-4)),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            HistogramBounds::from_fixed_i32(FixedI32::<U16>::from_bits(3), FixedI32::from_bits(-4)),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            HistogramBounds::from_fixed_u8(FixedU8::<U4>::from_bits(4), FixedU8::from_bits(3)),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            HistogramBounds::from_fixed_u16(FixedU16::<U8>::from_bits(4), FixedU16::from_bits(3)),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            HistogramBounds::from_fixed_u32(FixedU32::<U16>::from_bits(4), FixedU32::from_bits(3)),
            Err(Error::InvalidConfiguration)
        );
    }

    #[test]
    fn lowest_mode_picks_first_highest_nonzero_bin() {
        assert_eq!(lowest_mode::<u32>(&[0, 0, 0]), None);
        assert_eq!(
            lowest_mode::<u32>(&[0, 3, 5, 5, 2]),
            Some(HistogramMode {
                bin: 2,
                count: NonZeroU32::new(5).expect("nonzero"),
            })
        );
        assert_eq!(
            lowest_mode::<u8>(&[0, 3, 5, 5, 2]),
            Some(HistogramMode {
                bin: 2,
                count: NonZeroU8::new(5).expect("nonzero"),
            })
        );
    }

    #[test]
    fn linear_bin_bounds_partition_the_range_and_handle_empty_bins() {
        let bounds = HistogramBounds::<i16>::new(-4, 3).expect("valid bounds");
        assert_eq!(
            linear_bin_bounds(bounds, 4, 0),
            HistogramBounds::new(-4, -3).ok()
        );
        assert_eq!(
            linear_bin_bounds(bounds, 4, 1),
            HistogramBounds::new(-2, -1).ok()
        );
        assert_eq!(
            linear_bin_bounds(bounds, 4, 2),
            HistogramBounds::new(0, 1).ok()
        );
        assert_eq!(
            linear_bin_bounds(bounds, 4, 3),
            HistogramBounds::new(2, 3).ok()
        );
        assert_eq!(linear_bin_bounds(bounds, 4, 4), None);

        // More bins (4) than distinct values in the range (2): two bins are empty (`None`).
        let narrow = HistogramBounds::<i8>::new(10, 11).expect("valid bounds");
        assert_eq!(
            linear_bin_bounds(narrow, 4, 0),
            HistogramBounds::new(10, 10).ok()
        );
        assert_eq!(linear_bin_bounds(narrow, 4, 1), None);
        assert_eq!(
            linear_bin_bounds(narrow, 4, 2),
            HistogramBounds::new(11, 11).ok()
        );
        assert_eq!(linear_bin_bounds(narrow, 4, 3), None);

        let counts = [3_u32, 0, 5, 0];
        assert_eq!(
            linear_bucket::<u32, i8>(narrow, &counts, 2, 7, 0).map(|b| (b.values, b.count)),
            Some((ValueBounds::new(i8::MIN, 9).expect("valid"), 2))
        );
        assert_eq!(
            linear_bucket::<u32, i8>(narrow, &counts, 2, 7, 1).map(|b| (b.values, b.count)),
            Some((ValueBounds::new(10, 10).expect("valid"), 3))
        );
        assert_eq!(linear_bucket::<u32, i8>(narrow, &counts, 2, 7, 2), None);
        assert_eq!(
            linear_bucket::<u32, i8>(narrow, &counts, 2, 7, 3).map(|b| (b.values, b.count)),
            Some((ValueBounds::new(11, 11).expect("valid"), 5))
        );
        assert_eq!(linear_bucket::<u32, i8>(narrow, &counts, 2, 7, 4), None);
        assert_eq!(
            linear_bucket::<u32, i8>(narrow, &counts, 2, 7, 5).map(|b| (b.values, b.count)),
            Some((ValueBounds::new(12, i8::MAX).expect("valid"), 7))
        );
        assert_eq!(linear_bucket::<u32, i8>(narrow, &counts, 2, 7, 6), None);

        let full = HistogramBounds::<i8>::new(i8::MIN, i8::MAX).expect("valid");
        assert_eq!(linear_bucket::<u32, i8>(full, &counts, 0, 0, 0), None);
        assert_eq!(linear_bucket::<u32, i8>(full, &counts, 0, 0, 5), None);
        assert_eq!(linear_bin_bounds(full, 0, 0), None);
        assert_eq!(linear_bucket::<u32, i8>(full, &[], 0, 0, 0), None);
    }

    /// Every `(word_bits, bins)` pair that selects a 16- or 32-bit division holds the full-range
    /// span `2^word_bits` and the largest product `(2^word_bits - 1) * bins` in `u128` without
    /// exceeding that width's `MAX`.
    #[test]
    fn the_selected_bin_width_holds_every_intermediate() {
        for word_bits in [8_u32, 16, 32] {
            let max_span = 1_u128 << word_bits;
            let max_offset = max_span - 1;
            for bins in [
                1_u64,
                2,
                16,
                255,
                256,
                257,
                65_535,
                65_536,
                65_537,
                (1 << 24) - 1,
                1 << 24,
                (1 << 24) + 1,
                u64::from(u32::MAX),
            ] {
                let selected = bin_arithmetic_bits(word_bits, bins);
                let limit = match selected {
                    16 => u128::from(u16::MAX),
                    32 => u128::from(u32::MAX),
                    64 => u128::from(u64::MAX),
                    other => panic!("unexpected arithmetic width {other}"),
                };
                assert!(max_span <= limit, "word {word_bits} bins {bins}");
                assert!(
                    max_offset * u128::from(bins) <= limit,
                    "word {word_bits} bins {bins} selected {selected}"
                );
            }
        }
        assert_eq!(bin_arithmetic_bits(8, 256), 16);
        assert_eq!(bin_arithmetic_bits(8, 257), 32);
        assert_eq!(bin_arithmetic_bits(8, 1 << 24), 32);
        assert_eq!(bin_arithmetic_bits(8, (1 << 24) + 1), 64);
        assert_eq!(bin_arithmetic_bits(16, 1), 32);
        assert_eq!(bin_arithmetic_bits(16, 65_536), 32);
        assert_eq!(bin_arithmetic_bits(16, 65_537), 64);
        assert_eq!(bin_arithmetic_bits(32, 1), 64);
    }

    /// Independent oracle: `floor((sample - lower) * bins / (upper - lower + 1))` in `u128`.
    fn bin_oracle(lower: i64, upper: i64, bins: u128, sample: i64) -> HistogramClass {
        if sample < lower {
            return HistogramClass::Below;
        }
        if sample > upper {
            return HistogramClass::Above;
        }
        let offset = (sample - lower) as u128;
        let span = (upper - lower + 1) as u128;
        HistogramClass::Bin((offset * bins / span) as usize)
    }

    fn agrees_with_oracle<const BINS: usize, S: HistogramWord>(lower: S, upper: S) {
        let bounds = HistogramBounds::new(lower, upper).expect("valid bounds");
        let (lo, hi) = (lower.to_i64(), upper.to_i64());
        let span = hi - lo + 1;
        let mut samples = std::vec![S::MIN, S::MAX, S::ZERO, lower, upper];
        for bin in 0..=BINS.min(4096) as i64 {
            let edge = lo + (bin as u128 * span as u128).div_ceil(BINS as u128) as i64;
            samples.extend((edge - 1..=edge + 1).filter_map(S::try_from_i64));
        }
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..2_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            samples.extend(S::try_from_i64(
                S::MIN.to_i64() + (state % (1 << S::BITS)) as i64,
            ));
        }
        for sample in samples {
            assert_eq!(
                classify::<BINS, S>(bounds, sample),
                bin_oracle(lo, hi, BINS as u128, sample.to_i64()),
                "bins {BINS} bounds {lo}..={hi} sample {}",
                sample.to_i64()
            );
        }
    }

    #[test]
    fn every_bin_width_matches_the_wide_oracle() {
        agrees_with_oracle::<256, i8>(i8::MIN, i8::MAX);
        agrees_with_oracle::<257, i8>(i8::MIN, i8::MAX);
        agrees_with_oracle::<{ 1 << 24 }, i8>(i8::MIN, i8::MAX);
        agrees_with_oracle::<{ (1 << 24) + 1 }, i8>(i8::MIN, i8::MAX);
        agrees_with_oracle::<7, i8>(-3, 99);
        agrees_with_oracle::<16, i16>(i16::MIN, i16::MAX);
        agrees_with_oracle::<16, i16>(-20_000, 19_999);
        agrees_with_oracle::<65_536, i16>(i16::MIN, i16::MAX);
        agrees_with_oracle::<65_537, i16>(i16::MIN, i16::MAX);
        agrees_with_oracle::<65_536, i16>(-7, 12_345);
        agrees_with_oracle::<65_538, i16>(i16::MIN, i16::MAX);
        agrees_with_oracle::<16, i32>(i32::MIN, i32::MAX);
        agrees_with_oracle::<1_000, i32>(-1_000_003, 77);
        agrees_with_oracle::<256, u8>(u8::MIN, u8::MAX);
        agrees_with_oracle::<257, u8>(u8::MIN, u8::MAX);
        agrees_with_oracle::<{ 1 << 24 }, u8>(u8::MIN, u8::MAX);
        agrees_with_oracle::<{ (1 << 24) + 1 }, u8>(u8::MIN, u8::MAX);
        agrees_with_oracle::<7, u8>(3, 99);
        agrees_with_oracle::<16, u16>(u16::MIN, u16::MAX);
        agrees_with_oracle::<65_536, u16>(u16::MIN, u16::MAX);
        agrees_with_oracle::<65_537, u16>(u16::MIN, u16::MAX);
        agrees_with_oracle::<65_536, u16>(7, 12_345);
        agrees_with_oracle::<65_538, u16>(u16::MIN, u16::MAX);
        agrees_with_oracle::<16, u32>(u32::MIN, u32::MAX);
        agrees_with_oracle::<1_000, u32>(1_000_003, 4_000_000_077);
    }

    fn wide_bin(last: u64, bins: u64, offset: u64) -> usize {
        (offset * bins / (last + 1)) as usize
    }

    fn narrow_and_wide_bins_agree<const BINS: usize, S: HistogramWord>(lower: S, last: u64) {
        let lo = lower.to_i64();
        let hi = lo + last as i64;
        let upper = S::try_from_i64(hi).expect("the range fits the word");
        let bounds = HistogramBounds::new(lower, upper).expect("valid bounds");
        for offset in [0, 1, last.saturating_sub(1), last] {
            let sample = S::try_from_i64(lo + offset as i64).expect("in range");
            let expected = bin_oracle(lo, hi, BINS as u128, sample.to_i64());
            assert_eq!(
                expected,
                HistogramClass::Bin(wide_bin(last, BINS as u64, offset))
            );
            assert_eq!(
                classify::<BINS, S>(bounds, sample),
                expected,
                "bins {BINS} last {last} offset {offset}"
            );
        }
    }

    fn the_narrow_limit_is_exact<const BINS: usize>() {
        let narrow = narrow_bin_last(BINS as u64);
        for last in [narrow, narrow + 1] {
            narrow_and_wide_bins_agree::<BINS, i32>(i32::MIN, last);
            narrow_and_wide_bins_agree::<BINS, u32>(0, last);
            narrow_and_wide_bins_agree::<BINS, i32>(-7, last.min(u64::from(u32::MAX) / 2));
        }
        narrow_and_wide_bins_agree::<BINS, i32>(i32::MIN, u64::from(u32::MAX));
        narrow_and_wide_bins_agree::<BINS, u32>(0, u64::from(u32::MAX));
        agrees_with_oracle::<BINS, i32>(i32::MIN, i32::MAX);
        agrees_with_oracle::<BINS, u32>(u32::MIN, u32::MAX);
    }

    #[test]
    fn the_narrow_limit_keeps_span_and_product_within_u32() {
        for bins in [1_u64, 2, 3, 32, 1_000, 65_537, u64::from(u32::MAX)] {
            let narrow = u128::from(narrow_bin_last(bins));
            assert!(narrow < u128::from(u32::MAX), "bins {bins}");
            assert!(
                narrow * u128::from(bins) <= u128::from(u32::MAX),
                "bins {bins}"
            );
            let next = narrow + 1;
            assert!(
                next + 1 > u128::from(u32::MAX) || next * u128::from(bins) > u128::from(u32::MAX),
                "bins {bins}: {next} also fits"
            );
        }
        assert_eq!(narrow_bin_last(0), 0);
        assert_eq!(narrow_bin_last(1), u64::from(u32::MAX) - 1);
        assert_eq!(narrow_bin_last(32), (1 << 27) - 1);
        assert_eq!(narrow_bin_last(u64::from(u32::MAX)), 1);
    }

    #[test]
    fn both_sides_of_the_narrow_limit_match_the_wide_oracle() {
        the_narrow_limit_is_exact::<1>();
        the_narrow_limit_is_exact::<2>();
        the_narrow_limit_is_exact::<32>();
        the_narrow_limit_is_exact::<1_000>();
        the_narrow_limit_is_exact::<{ u32::MAX as usize }>();
    }

    #[test]
    fn inclusive_extrema_map_to_edge_bins() {
        let bounds = HistogramBounds::<i16>::new(-8, 7).expect("valid test bounds");
        assert_eq!(classify::<4, _>(bounds, -8), HistogramClass::Bin(0));
        assert_eq!(classify::<4, _>(bounds, 7), HistogramClass::Bin(3));
        assert_eq!(classify::<4, _>(bounds, -9), HistogramClass::Below);
        assert_eq!(classify::<4, _>(bounds, 8), HistogramClass::Above);
    }

    #[test]
    fn a_single_value_range_is_valid() {
        let bounds = HistogramBounds::<i16>::new(5, 5).expect("one included value is non-empty");
        assert_eq!(bounds.span(), NonZeroU64::MIN);
        assert_eq!(classify::<4, _>(bounds, 5), HistogramClass::Bin(0));
        assert_eq!(classify::<4, _>(bounds, 4), HistogramClass::Below);
        assert_eq!(classify::<4, _>(bounds, 6), HistogramClass::Above);
    }

    #[test]
    fn complete_i16_domain_always_maps_or_counts_outside() {
        let bounds = HistogramBounds::<i16>::new(-1000, 1000).expect("valid bounds");
        for value in i16::MIN..=i16::MAX {
            let class = classify::<17, _>(bounds, value);
            match class {
                HistogramClass::Below => assert!(value < bounds.lower()),
                HistogramClass::Above => assert!(value > bounds.upper()),
                HistogramClass::Bin(index) => {
                    assert!(value >= bounds.lower());
                    assert!(value <= bounds.upper());
                    assert!(index < 17);
                }
            }
        }
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_histogram_bounds_and_classify_are_const_evaluable_on_nightly() {
        const BOUNDS: HistogramBounds<i16> = match HistogramBounds::new(-8, 7) {
            Ok(bounds) => bounds,
            Err(_) => unreachable!(),
        };
        const SPAN: NonZeroU64 = BOUNDS.span();
        const SAME: bool = BOUNDS.eq_bounds(BOUNDS);
        const BIN: HistogramClass = classify::<4, i16>(BOUNDS, 0);
        const BIN_BOUNDS: Option<HistogramBounds<i16>> = linear_bin_bounds::<i16>(BOUNDS, 4, 2);
        assert_eq!((SPAN.get(), SAME), (16, true));
        assert_eq!(BIN, HistogramClass::Bin(2));
        assert_eq!(BIN_BOUNDS, HistogramBounds::new(0, 3).ok());
    }
}

#[cfg(test)]
mod const_bounds_tests {
    use std::vec::Vec;

    use const_fixed::types::extra::{U0, U4, U8, U16, U31};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};

    use super::{
        ConstBounds, ConstFixedBounds, HistogramBounds, HistogramClass, LinearBounds, classify,
        linear_bin_bounds, narrow_bin_last, raw_bounds_fit,
    };
    use crate::sample::HistogramWord;

    fn oracle(lower: i64, upper: i64, bins: usize, value: i64) -> HistogramClass {
        if value < lower {
            HistogramClass::Below
        } else if value > upper {
            HistogramClass::Above
        } else {
            let offset = (value - lower) as u128;
            let span = (upper - lower) as u128 + 1;
            HistogramClass::Bin((offset * bins as u128 / span) as usize)
        }
    }

    /// Exhaustive up to 16 bits; for 32-bit words, probes `+-2` neighborhoods around range and
    /// edge-bin boundaries where floor-division rounding transitions occur.
    fn samples<const BINS: usize, S: HistogramWord>(bounds: HistogramBounds<S>) -> Vec<S> {
        let (min, max) = (S::MIN.to_i64(), S::MAX.to_i64());
        if S::BITS <= 16 {
            return (min..=max).filter_map(S::try_from_i64).collect();
        }
        let mut raw = Vec::new();
        let bins = (0..BINS.min(64)).chain(BINS.saturating_sub(64)..BINS);
        for bin in bins {
            if let Some(edges) = linear_bin_bounds(bounds, BINS, bin) {
                raw.extend([edges.lower().to_i64(), edges.upper().to_i64()]);
            }
        }
        raw.extend([bounds.lower().to_i64(), bounds.upper().to_i64(), min, max]);
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..4096 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            raw.push(min + (state >> 16) as i64 % (max - min + 1));
        }
        raw.iter()
            .flat_map(|&value| (value - 2)..=(value + 2))
            .filter_map(S::try_from_i64)
            .collect()
    }

    fn check<const LOWER: i64, const UPPER: i64, const BINS: usize, S, B>(marker: B)
    where
        S: HistogramWord,
        B: LinearBounds<S>,
    {
        let runtime = HistogramBounds::new(
            S::try_from_i64(LOWER).expect("lower fits"),
            S::try_from_i64(UPPER).expect("upper fits"),
        )
        .expect("ordered");
        assert_eq!(marker.bounds(), runtime);
        for sample in samples::<BINS, S>(runtime) {
            let constant = crate::sealed::LinearBounds::classify::<BINS>(&marker, sample);
            assert_eq!(
                constant,
                classify::<BINS, S>(runtime, sample),
                "{LOWER}..={UPPER}, {BINS} bins"
            );
            assert_eq!(constant, oracle(LOWER, UPPER, BINS, sample.to_i64()));
        }
    }

    #[test]
    fn raw_bounds_validator_rejects_reversed_and_out_of_word_endpoints() {
        assert!(raw_bounds_fit::<i8>(-128, 127));
        assert!(raw_bounds_fit::<i8>(5, 5));
        assert!(!raw_bounds_fit::<i8>(6, 5));
        assert!(!raw_bounds_fit::<i8>(-129, 0));
        assert!(!raw_bounds_fit::<i8>(0, 128));
        assert!(raw_bounds_fit::<FixedU8<U4>>(0, 255));
        assert!(!raw_bounds_fit::<FixedU8<U4>>(-1, 255));
        assert!(!raw_bounds_fit::<FixedU8<U4>>(0, 256));
    }

    #[test]
    fn integer_constant_bounds_match_runtime_bounds_and_the_oracle() {
        check::<-128, 127, 1, i8, _>(ConstBounds::<-128, 127>);
        check::<-128, 127, 7, i8, _>(ConstBounds::<-128, 127>);
        check::<-128, 127, 256, i8, _>(ConstBounds::<-128, 127>);
        check::<-8, 7, 300, i8, _>(ConstBounds::<-8, 7>);
        check::<5, 5, 3, i8, _>(ConstBounds::<5, 5>);
        check::<0, 255, 16, u8, _>(ConstBounds::<0, 255>);
        check::<10, 200, 7, u8, _>(ConstBounds::<10, 200>);
        check::<-256, 255, 32, i16, _>(ConstBounds::<-256, 255>);
        check::<0, 15_999, 32, i16, _>(ConstBounds::<0, 15_999>);
        check::<-32_768, 32_767, 1000, i16, _>(ConstBounds::<-32_768, 32_767>);
        check::<0, 65_535, 65_536, u16, _>(ConstBounds::<0, 65_535>);
        check::<1, 65_534, { u32::MAX as usize }, u16, _>(ConstBounds::<1, 65_534>);
        check::<0, 2, 8, i32, _>(ConstBounds::<0, 2>);
        check::<-1_000_000, 1_000_000, 8, i32, _>(ConstBounds::<-1_000_000, 1_000_000>);
        check::<{ i32::MIN as i64 }, { i32::MAX as i64 }, 32, i32, _>(
            ConstBounds::<{ i32::MIN as i64 }, { i32::MAX as i64 }>,
        );
        check::<0, { u32::MAX as i64 }, 5, u32, _>(ConstBounds::<0, { u32::MAX as i64 }>);
        check::<7, { 1 << 31 }, 1000, u32, _>(ConstBounds::<7, { 1 << 31 }>);
        check::<0, { u32::MAX as i64 }, { u32::MAX as usize }, u32, _>(
            ConstBounds::<0, { u32::MAX as i64 }>,
        );
    }

    #[test]
    fn both_sides_of_the_narrow_limit_match_the_oracle() {
        const LAST: i64 = narrow_bin_last(32) as i64;
        check::<0, LAST, 32, u32, _>(ConstBounds::<0, LAST>);
        check::<0, { LAST + 1 }, 32, u32, _>(ConstBounds::<0, { LAST + 1 }>);
        check::<-1, { LAST - 1 }, 32, i32, _>(ConstBounds::<-1, { LAST - 1 }>);
        check::<-1, LAST, 32, i32, _>(ConstBounds::<-1, LAST>);
    }

    #[test]
    fn fixed_point_constant_bounds_match_runtime_bounds_and_the_oracle() {
        check::<-4096, 4095, 8, FixedI16<U8>, _>(
            ConstFixedBounds::<FixedI16<U8>, -4096, 4095>::NEW,
        );
        check::<-32_768, 32_767, 3, FixedI16<U8>, _>(
            ConstFixedBounds::<FixedI16<U8>, -32_768, 32_767>::NEW,
        );
        check::<0, 255, 16, FixedU8<U4>, _>(ConstFixedBounds::<FixedU8<U4>, 0, 255>::NEW);
        check::<-100, 100, 9, FixedI8<U4>, _>(ConstFixedBounds::<FixedI8<U4>, -100, 100>::NEW);
        check::<3, 60_000, 64, FixedU16<U16>, _>(ConstFixedBounds::<FixedU16<U16>, 3, 60_000>::NEW);
        check::<{ -(1 << 20) }, { (1 << 20) - 1 }, 32, FixedI32<U16>, _>(
            ConstFixedBounds::<FixedI32<U16>, { -(1 << 20) }, { (1 << 20) - 1 }>::NEW,
        );
        check::<0, { u32::MAX as i64 }, 32, FixedU32<U31>, _>(
            ConstFixedBounds::<FixedU32<U31>, 0, { u32::MAX as i64 }>::NEW,
        );
        check::<-5, 5, 2, FixedI8<U0>, _>(ConstFixedBounds::<FixedI8<U0>, -5, 5>::NEW);
    }

    #[test]
    fn the_fixed_bounds_macro_takes_the_bits_of_each_bound() {
        type Amps = FixedI16<U8>;
        type Range = crate::const_fixed_bounds!(Amps, "-16", "15.99609375");
        let marker: Range = Range::new();
        assert_eq!(marker, Range::default());
        assert_eq!(marker, ConstFixedBounds::<Amps, -4096, 4095>::NEW);
        let bounds: HistogramBounds<Amps> = marker.bounds();
        assert_eq!(bounds.lower(), Amps::lit("-16"));
        assert_eq!(bounds.upper(), Amps::lit("16") - Amps::DELTA);
        let _: crate::const_fixed_bounds!(FixedU32<U16>, "0", "65535.5",) =
            ConstFixedBounds::<FixedU32<U16>, 0, { 65_535 * 65_536 + 32_768 }>::NEW;
    }
}
