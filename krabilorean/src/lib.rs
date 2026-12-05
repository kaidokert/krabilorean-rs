#![cfg_attr(not(test), no_std)]
#![cfg_attr(feature = "nightly", feature(const_trait_impl))]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
//! Bounded time-series statistics and feature extraction for embedded systems.
//!
//! # Online extrema
//!
//! ```
//! use krabilorean::online::Extrema;
//! use krabilorean::policy::Checked;
//!
//! let mut extrema = Extrema::<Checked, u32, i16>::new();
//! for sample in [4_i16, -2, 7, 3] {
//!     extrema.update(sample)?;
//! }
//!
//! let snapshot = extrema.snapshot().expect("at least one sample");
//! assert_eq!((snapshot.samples, snapshot.minimum, snapshot.maximum), (4, -2, 7));
//! # Ok::<(), krabilorean::Error>(())
//! ```

pub mod arithmetic;
pub mod distribution;
pub mod error;
pub mod fixed_point;
pub mod float;
pub mod histogram;
pub mod interval;
pub mod online;
pub mod policy;
pub mod profiles;
pub mod quality;
pub mod sample;
pub mod view;
pub mod windowed;

/// A shift amount proved below the bit width of `T`, as taken by the rounding APIs so they need
/// no runtime range check.
pub use const_num_traits::BitIndex;
pub use error::Error;
pub use quality::Quality;

mod sealed {
    /// Proof of a call from inside the crate. Its field is private, so safe code in another crate
    /// can't build one, and so can't call a method that takes it. (`unsafe` code can conjure
    /// any zero-sized value; that is outside this guarantee.)
    #[derive(Clone, Copy)]
    pub struct Internal(());

    impl Internal {
        pub(crate) const fn new() -> Self {
            Self(())
        }
    }

    /// The name of an integer type as it appears in semantic ids: `i8` to `i128` and `u8` to
    /// `u128`. A sample word supplies its own name and its accumulator types' names this way.
    pub trait IntegerName {
        /// The type's name, such as `i16` or `u128`.
        const NAME: &'static str;
    }

    c0nst::c0nst! {
        pub c0nst trait OverflowPolicy {}

        /// Seal of `arithmetic::RoundingPolicy`.
        pub c0nst trait RoundingPolicy {}

        /// Seal of `policy::Accumulator`.
        pub c0nst trait Accumulator {}

        /// Seal of `policy::CounterWord`.
        pub c0nst trait CounterWord {}

        /// Seal of the public `ExactBucketView`.
        pub c0nst trait ExactBucketView {}

        /// Seal of `online::MergeableOnline`.
        pub c0nst trait MergeableOnline {}

        /// Seal of the public `SampleValue`, with the comparisons that comparison-only families need.
        /// Families read these instead of matching on a type, so a new sample type changes no family.
        pub c0nst trait SampleValue: Sized + IntegerName {
            /// `self > threshold`, compared by value in the type's own order.
            fn above(self, threshold: Self) -> bool;

            /// `self >= threshold`, compared by value in the type's own order.
            fn at_or_above(self, threshold: Self) -> bool;
        }

        /// Seal of the public `SampleWord`, with the exact operations families need from any integer
        /// or fixed-point word.
        pub c0nst trait SampleWord: [c0nst] SampleValue {
            /// Exact `|self - other|`, at most `2^BITS - 1`, widened to `u64`.
            fn absolute_difference(self, other: Self) -> u64;
            /// Lowest raw value of the word as `i64`: the value itself for an integer word, its
            /// bits for a fixed-point word.
            const RAW_MIN: i64;
            /// Highest raw value of the word as `i64`.
            const RAW_MAX: i64;
            /// Distinguishes fixed-point words from integer words so compile-time value markers
            /// (`Const*`) and raw-bit markers (`ConstFixed*`) cannot be mixed, preventing integer
            /// literals from silently acting as raw fixed-point bits.
            const FIXED_POINT: bool;
            /// Reconstructs the word whose raw value is `raw`. Callers must hold
            /// `RAW_MIN <= raw <= RAW_MAX`.
            fn from_raw_i64(raw: i64, internal: Internal) -> Self;
        }

        /// Seal of the public `MomentWord`.
        pub c0nst trait MomentWord: [c0nst] SampleWord {}

        /// Crate-internal kernels on a histogram word. They have preconditions the type system does
        /// not carry (`self >= lower` for `offset_from`, `lower <= upper` for `span_values`).
        /// Sealing stops other crates implementing them, and the [`Internal`] argument stops safe
        /// code in other crates calling them.
        pub c0nst trait HistogramWord: [c0nst] SampleWord {
            /// `self - lower` for `self >= lower`, exact in `u64`. Callers must hold
            /// `self >= lower`.
            fn offset_from(self, lower: Self, internal: Internal) -> u64;
            /// Number of distinct words in `lower..=upper`, in `1..=2^BITS`. Callers must hold
            /// `lower <= upper`.
            fn span_values(lower: Self, upper: Self, internal: Internal) -> core::num::NonZeroU64;
        }

        /// Exact operations on a moment sum type (`i64` for signed words, `u64` for unsigned ones)
        /// that the moment families need, given the word's square-sum type `SquareSum` and its mean
        /// type `Mean`. A word states them as bounds on its `Sum`.
        pub c0nst trait SumOps<SquareSum, Mean>: Copy {
            /// `self * self` for a sample widened into the sum type. Exact only under that
            /// precondition: a word's square is at most `MIN^2 <= 2^62` signed or `MAX^2 < 2^64`
            /// unsigned, and fits `SquareSum`. A larger sum, such as a snapshot's `sum`, would
            /// overflow, so the [`Internal`] argument stops safe code in other crates calling it.
            fn square(self, internal: Internal) -> SquareSum;
            /// `|self|` in `u128`.
            fn magnitude(self) -> u128;
            /// The exact mean `self / samples`.
            fn mean(self, samples: core::num::NonZeroU32) -> Mean;
            /// A window's exact `i64` sum in this type, or `None` if it doesn't fit. A window sum
            /// of an unsigned word is never negative, so it always fits.
            fn from_window_sum(sum: i64) -> Option<Self>;
        }

        /// Exact operations on a moment square-sum type (`u64` or `u128`).
        pub c0nst trait SquareSumOps: Copy {
            /// Exact widening to `u128`.
            fn to_u128(self) -> u128;
            /// `samples * self`, or `None` when it doesn't fit `u128`. A `u64` square sum times a
            /// `u32` count is below `2^96`, so it always fits; a `u128` one is checked, because a
            /// hand-built snapshot can hold any value.
            fn scaled(self, samples: core::num::NonZeroU32) -> Option<u128>;
        }

        /// Seal of the public `WindowWord`.
        pub c0nst trait WindowWord: [c0nst] MomentWord {}

        /// Exact windowed-profile arithmetic on a centered-sample type: `i32` for words of at most
        /// 16 bits, `i64` for 32-bit words. `Wide` holds every centered product sum and `Unsigned`
        /// every square sum, energy, and variance numerator of a window of at most
        /// `windowed::MAX_PROVEN_BASIC_SAMPLES` samples; `sample::window_wide_bits` states the
        /// bound and each word's invocation checks it at compile time.
        pub c0nst trait WindowLane: Copy + Eq + core::fmt::Debug {
            /// Signed product-sum type: `i64` or `i128`.
            type Wide: Copy + Eq + core::fmt::Debug + IntegerName;
            /// Unsigned square-sum type: `u64` or `u128`.
            type Unsigned: Copy + Eq + core::fmt::Debug;
            /// Zero centered sample, for workspace initialization.
            const ZERO: Self;
            /// Zero product sum.
            const ZERO_WIDE: Self::Wide;
            /// Zero square sum.
            const ZERO_UNSIGNED: Self::Unsigned;
            /// Bits of `Self`, `Wide`, and `Unsigned`, for the compile-time width checks.
            const BITS: u32;
            /// Bits of `Wide`.
            const WIDE_BITS: u32;
            /// Bits of `Unsigned`.
            const UNSIGNED_BITS: u32;
            /// `value` narrowed to the centered type, or `None` outside it.
            fn from_i64(value: i64) -> Option<Self>;
            /// `sample^2` for a sample of a word that uses this lane, widened to `i64`: exact for
            /// `|sample| <= 2^16` in the `i32` lane and `|sample| < 2^32` in the `i64` lane.
            fn sample_square(sample: i64) -> Self::Unsigned;
            /// Exact `self^2`.
            fn square(self) -> Self::Unsigned;
            /// Exact `self * other`.
            fn product(self, other: Self) -> Self::Wide;
            /// Checked `left + right`.
            fn add_wide(left: Self::Wide, right: Self::Wide) -> Option<Self::Wide>;
            /// Checked `left + right`.
            fn add_unsigned(left: Self::Unsigned, right: Self::Unsigned) -> Option<Self::Unsigned>;
            /// Checked `count * squares - sum^2`, the population variance numerator over `count^2`.
            fn variance_numerator(
                count: u32,
                squares: Self::Unsigned,
                sum: i64,
            ) -> Option<Self::Unsigned>;
            /// Direct biased autocorrelation at `lag` of the first `len` centered samples,
            /// normalized by `energy` to signed Q30.
            fn correlation(
                centered: &[Self],
                len: usize,
                lag: usize,
                energy: Self::Unsigned,
            ) -> Result<i32, crate::Error>;
            /// `numerator / denominator` in signed Q30, truncated toward zero. The ratio must lie
            /// in `[-1, 1]` and the denominator must be nonzero.
            fn ratio_to_q30(
                numerator: Self::Wide,
                denominator: Self::Unsigned,
            ) -> Result<i32, crate::Error>;
        }

        /// Seal of `online::ThresholdSource`: threshold compatibility and compile-time validity.
        pub c0nst trait ThresholdSource<S> {
            /// Whether two summaries with these thresholds can merge.
            fn matches(&self, other: &Self) -> bool;
            /// Fails compilation when evaluated for a representation invalid for `S`.
            const VALID: ();
        }

        /// Marker for bounds representations carried in the type, allowing `LinearHistogram` to
        /// provide `bounds()` alongside the stable `const fn` accessor on runtime bounds.
        pub trait ConstBounds {}

        /// Seal of `histogram::LinearBounds`: sample classification, compatibility, and validity.
        pub c0nst trait LinearBounds<S> {
            /// Maps `sample` to its linear bin among `BINS` or its out-of-range side.
            #[allow(private_interfaces)]
            fn classify<const BINS: usize>(&self, sample: S) -> crate::histogram::HistogramClass;
            /// Whether two histograms with these bounds can merge.
            fn matches(&self, other: &Self) -> bool;
            /// Fails compilation when evaluated for a representation invalid for `S`.
            const VALID: ();
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn unit_tests_may_use_std() {
        let values = std::vec![1_u8, 2, 3];
        assert_eq!(values.len(), 3);
    }
}
