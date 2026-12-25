#![cfg_attr(not(test), no_std)]
#![cfg_attr(feature = "nightly", feature(const_trait_impl))]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
//! Bounded time-series statistics and feature extraction, suitable for embedded systems.
//!
//! # Basic online statistics
//!
//! ```
//! use krabilorean::policy::Checked;
//! use krabilorean::profiles::core_merge_profile;
//!
//! let mut stats = core_merge_profile::<Checked, i16>();
//! for sample in [4_i16, -2, 7, 3] {
//!     stats.update(sample)?;
//! }
//!
//! let snapshot = stats.snapshot();
//! let extrema = snapshot.extrema.expect("at least one sample");
//! let moments = snapshot.moments.expect("at least one sample");
//! assert_eq!((extrema.minimum, extrema.maximum), (-2, 7));
//! assert_eq!((moments.samples.get(), moments.sum), (4, 12));
//! # Ok::<(), krabilorean::Error>(())
//! ```

// `?` is not available in `const fn` on MSRV.
macro_rules! const_try {
    ($value:expr) => {
        match $value {
            Ok(value) => value,
            Err(error) => return Err(error),
        }
    };
}
pub(crate) use const_try;

pub mod arithmetic;
#[cfg(feature = "capture")]
pub mod capture;
pub mod distribution;
pub mod error;
pub mod feature_bank;
pub mod fixed_point;
pub mod float;
pub mod histogram;
mod index;
pub mod interval;
pub mod metadata;
pub mod online;
pub mod personality;
pub mod planning;
pub mod policy;
pub mod profiles;
pub mod quality;
mod result_layout;
pub mod rolling;
pub mod sample;
pub mod stratified;
pub mod view;
pub mod windowed;

/// Bit index strictly below `T::BITS`.
pub use const_num_traits::BitIndex;
pub use error::Error;
pub use quality::Quality;

/// Writes `value` into every slot of `slice` in `const` contexts, where `<[T]>::fill` is not
/// available.
pub(crate) const fn fill_slice<T: Copy>(slice: &mut [T], value: T) {
    let mut rest = slice;
    while let [slot, tail @ ..] = rest {
        *slot = value;
        rest = tail;
    }
}

mod sealed {
    /// Crate-private call token.
    #[derive(Clone, Copy)]
    pub struct Internal(());

    impl Internal {
        pub(crate) const fn new() -> Self {
            Self(())
        }
    }

    /// Energy `sum(c^2)` of a window's centered samples `c`.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct CenteredEnergy<U>(U);

    impl<U: Copy> CenteredEnergy<U> {
        pub(crate) const fn new(energy: U) -> Self {
            Self(energy)
        }

        pub(crate) const fn get(self) -> U {
            self.0
        }
    }

    pub trait IntegerName {
        const NAME: &'static str;
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub enum PowerOfTwoPartition {
        Signed,
        Unsigned,
    }

    c0nst::c0nst! {
        pub c0nst trait OverflowPolicy {}

        pub c0nst trait SaturationFlag {
            /// Records `saturated` under the policy's invariant (`false` under [`crate::policy::Checked`]).
            fn new(saturated: bool) -> Self;
        }

        pub c0nst trait RoundingPolicy {}

        pub c0nst trait Accumulator {}

        pub c0nst trait CounterWord: [c0nst] const_num_traits::HasNonZero {
            const ONE_TO_FIVE: [Self::NonZero; 5];
            /// Exact `count - 1` for a non-zero counter.
            fn pred(count: Self::NonZero) -> Self;
            /// Exact `pos + 1`; callers must hold `pos < Self::MAX`.
            fn step_up_bounded(pos: Self::NonZero) -> Self::NonZero;
            /// Exact `pos - 1`; callers must hold `pos >= 2`.
            fn step_down_bounded(pos: Self::NonZero) -> Self::NonZero;
            /// Saturating `left + right`, preserving non-zero.
            fn saturating_add_nonzero(left: Self::NonZero, right: Self) -> Self::NonZero;
            /// Exact widening to `u32` for `u8`/`u16`/`u32`, saturating for `u64`.
            fn to_u32_saturating(self) -> u32;
        }

        pub c0nst trait ExactBucketView {}

        pub c0nst trait AdaptiveOnline {}

        pub c0nst trait MergeableOnline {}

        pub c0nst trait SampleValue: Sized {
            const REPRESENTATION: crate::metadata::Representation;

            /// `self > threshold`, compared by value in the type's own order.
            fn above(self, threshold: Self) -> bool;

            /// `self >= threshold`, compared by value in the type's own order.
            fn at_or_above(self, threshold: Self) -> bool;
        }

        pub c0nst trait SampleWord: [c0nst] SampleValue {
            /// Exact `|self - other|`, at most `2^BITS - 1`, widened to `u64`.
            fn absolute_difference(self, other: Self) -> u64;
            /// Lowest raw value of the word as `i64` (bits for fixed-point words).
            const RAW_MIN: i64;
            /// Highest raw value of the word as `i64`.
            const RAW_MAX: i64;
            /// `true` for fixed-point words (`ConstFixed*`), `false` for integer words (`Const*`).
            const FIXED_POINT: bool;
            /// Reconstructs the word whose raw value is `raw` (`RAW_MIN <= raw <= RAW_MAX`).
            fn from_raw_i64(raw: i64, internal: Internal) -> Self;
        }

        pub c0nst trait MomentWord: [c0nst] SampleWord {}

        pub c0nst trait SignedWord: [c0nst] MomentWord {}

        /// Stored span reciprocal (`2 * BITS` bits) and multiply-shift bin lookup for `PrecomputedBounds`.
        pub c0nst trait ReciprocalWord {
            type Reciprocal: Copy + Eq + core::fmt::Debug;
            /// Narrows `m < 2^(2 * BITS)` to `Self::Reciprocal`.
            fn reciprocal_from_u64(m: u64, internal: Internal) -> Self::Reciprocal;
            /// `(offset * m) >> (2 * BITS)` for `offset < 2^BITS`.
            fn reciprocal_bin(offset: u64, m: Self::Reciprocal, internal: Internal) -> usize;
        }

        pub c0nst trait HistogramWord: [c0nst] SampleWord + [c0nst] ReciprocalWord {
            const POWER_OF_TWO_PARTITION: PowerOfTwoPartition;
            /// `self - lower` in `u64`; callers must hold `self >= lower`.
            fn offset_from(self, lower: Self, internal: Internal) -> u64;
            /// Distinct representable values in `lower..=upper`; callers must hold `lower <= upper`.
            fn span_values(lower: Self, upper: Self, internal: Internal) -> core::num::NonZeroU64;
        }

        pub c0nst trait SumOps<SquareSum, Mean>: Copy {
            const MEAN_REPRESENTATION: crate::metadata::Representation;
            /// `self * self`; callers must pass a single widened sample.
            fn square(self, internal: Internal) -> SquareSum;
            fn to_i128(self) -> i128;
            /// `|self|` in `u128`.
            fn magnitude(self) -> u128;
            /// The exact mean `self / samples`.
            fn mean(self, samples: core::num::NonZeroU32) -> Mean;
            /// Narrows a window's exact `i64` sum to `Self`, or `None` if out of range.
            fn from_window_sum(sum: i64) -> Option<Self>;
            /// Narrows an in-range window sum (`sum >= 0` for unsigned words); callers hold the range proof.
            fn from_proven_window_sum(sum: i64, internal: Internal) -> Self;
        }

        pub c0nst trait ProductSumOps: Copy {
            fn from_i64(product: i64) -> Self;
            fn to_i128(self) -> i128;
        }

        pub c0nst trait SquareSumOps: Copy {
            /// Exact widening to `u128`.
            fn to_u128(self) -> u128;
            /// Checked `samples * self` in `u128`.
            fn scaled(self, samples: core::num::NonZeroU32) -> Option<u128>;
        }

        pub c0nst trait WindowWord: [c0nst] MomentWord {}

        /// Centered-sample arithmetic lane (`i32` or `i64`) backing `sample::WindowWord`.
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
            /// Bits of `Self`.
            const BITS: u32;
            /// Bits of `Wide`.
            const WIDE_BITS: u32;
            /// Bits of `Unsigned`.
            const UNSIGNED_BITS: u32;
            /// `value` narrowed to the centered type, or `None` outside it.
            fn from_i64(value: i64) -> Option<Self>;
            /// Exact `sample^2` for a single widened sample in this lane.
            fn sample_square(sample: i64) -> Self::Unsigned;
            /// Exact `index * sample` for `index < MAX_PROVEN_ROLLING_SAMPLES` in this lane.
            fn weighted_sample(index: u32, sample: i64) -> i64;
            /// Exact `count * sample - sum` for `count <= MAX_PROVEN_ROLLING_SAMPLES` in this lane.
            fn centered_sample(count: u32, sample: i64, sum: i64, internal: Internal) -> Self;
            /// Exact `self^2`.
            fn square(self) -> Self::Unsigned;
            /// Exact `self * other`.
            fn product(self, other: Self) -> Self::Wide;
            /// Checked `left + right`.
            fn add_wide(left: Self::Wide, right: Self::Wide) -> Option<Self::Wide>;
            /// Wrapping `left + right`; callers hold the range proof.
            fn wrapping_add_wide(left: Self::Wide, right: Self::Wide) -> Self::Wide;
            fn fits_wide(value: Self::Unsigned) -> bool;
            /// Checked `left + right`.
            fn add_unsigned(left: Self::Unsigned, right: Self::Unsigned) -> Option<Self::Unsigned>;
            /// Wrapping `left + right`; callers hold the range proof.
            fn wrapping_add_unsigned(left: Self::Unsigned, right: Self::Unsigned) -> Self::Unsigned;
            /// Exact `sum + difference^3` across at most 255 successive differences of this lane's words.
            fn add_cube(sum: Self::Wide, difference: i64) -> Self::Wide;
            /// Checked `count * squares - sum^2`, the population variance numerator over `count^2`.
            fn variance_numerator(
                count: u32,
                squares: Self::Unsigned,
                sum: i64,
            ) -> Option<Self::Unsigned>;
            /// Exact `count * squares - sum^2` for `1 <= count <= MAX_PROVEN_ROLLING_SAMPLES`.
            fn proven_variance_numerator(
                count: u32,
                squares: Self::Unsigned,
                sum: i64,
                internal: Internal,
            ) -> Self::Unsigned;
            /// Returns whether `value` is zero in this lane's unsigned width.
            fn is_zero_unsigned(value: Self::Unsigned) -> bool;
            /// Exact `value * factor` in this lane's unsigned width; callers hold the range proof.
            fn scale_unsigned(value: Self::Unsigned, factor: u32, internal: Internal)
            -> Self::Unsigned;
            /// Biased autocorrelation at `lag` of the first `len` centered samples, truncated to Q30.
            fn correlation(
                centered: &[Self],
                len: usize,
                lag: usize,
                energy: CenteredEnergy<Self::Unsigned>,
            ) -> Result<i32, crate::Error>;
            /// Truncating signed Q30 `numerator / denominator` for `denominator > 0` and ratio in `[-1, 1]`.
            fn ratio_to_q30(
                numerator: Self::Wide,
                denominator: Self::Unsigned,
            ) -> Result<i32, crate::Error>;
            /// Truncating signed Q30 `numerator / denominator` for caller-proven `denominator > 0` and `|numerator| <= denominator`.
            fn proven_ratio_to_q30(
                numerator: Self::Wide,
                denominator: Self::Unsigned,
                internal: Internal,
            ) -> i32;
        }

        pub c0nst trait ThresholdSource<S> {
            /// Whether two summaries with these thresholds can merge.
            fn matches(&self, other: &Self) -> bool;
            /// Fails compilation when evaluated for a representation invalid for `S`.
            const VALID: ();
        }

        /// Marker for type-encoded `LinearBounds` implementations.
        pub trait ConstBounds {}

        pub c0nst trait LinearBounds<S> {
            /// Maps `sample` to its linear bin among `BINS` or its out-of-range side.
            #[allow(private_interfaces)]
            fn classify<const BINS: usize>(
                &self,
                sample: S,
            ) -> crate::histogram::HistogramClass<BINS>;
            /// Whether two histograms with these bounds can merge.
            fn matches(&self, other: &Self) -> bool;
            /// Fails compilation when evaluated for a representation invalid for `S`.
            const VALID: ();
            /// Target `BINS` of a precomputed representation, or `0` when valid for any bin count.
            const BINS: usize;
        }

        pub c0nst trait ShapeSlot {}

        pub c0nst trait ShapeWord: [c0nst] WindowWord {
            const SHAPE_IDS: crate::windowed::shape::ShapeIds;
        }

        pub c0nst trait HigherMomentWord: [c0nst] MomentWord {}

        pub c0nst trait CubeSum: Copy {
            fn add_cube<O: [c0nst] crate::policy::OverflowPolicy>(
                self,
                cube: i128,
            ) -> Result<crate::policy::Arithmetic<Self>, crate::Error>;

            fn add_sum<O: [c0nst] crate::policy::OverflowPolicy>(
                self,
                other: Self,
            ) -> Result<crate::policy::Arithmetic<Self>, crate::Error>;
        }

        pub c0nst trait FourthPowerSum<SquareSum, CubeSum>: Copy {
            fn square_sum(square: u64) -> SquareSum;

            fn add_power<O: [c0nst] crate::policy::OverflowPolicy>(
                self,
                fourth: u128,
            ) -> Result<crate::policy::Arithmetic<Self>, crate::Error>;

            fn add_sum<O: [c0nst] crate::policy::OverflowPolicy>(
                self,
                other: Self,
            ) -> Result<crate::policy::Arithmetic<Self>, crate::Error>;

            fn coefficients(
                self,
                samples: u32,
                sum: i64,
                sum_of_squares: SquareSum,
                sum_of_cubes: CubeSum,
            ) -> (Option<i32>, Option<i32>);
        }

        pub c0nst trait P2Word: [c0nst] SampleWord {}

        pub c0nst trait RetunePolicy {
            /// Computes the next epoch's inclusive bounds clamped to `S`; callers must hold `RetunePolicy::VALID`.
            fn next_bounds<S: [c0nst] crate::sample::HistogramWord>(
                current: crate::histogram::HistogramBounds<S>,
                observed: crate::histogram::HistogramBounds<S>,
                internal: Internal,
            ) -> crate::histogram::HistogramBounds<S>;
        }

        pub c0nst trait RetunableBounds {}

        pub c0nst trait RollingDistribution<S>: Copy {
            const COUNTER_BITS: u32;
            const KIND: crate::rolling::distribution::RollingDistributionKind;
            const HAS_DISTRIBUTION: bool;
            const BUCKET_SLOTS: usize;
            type State: Copy + Eq + core::fmt::Debug;
            const EMPTY_STATE: Self::State;

            fn linear_bounds(&self) -> Option<crate::histogram::HistogramBounds<S>> {
                None
            }

            #[allow(private_interfaces)]
            fn evaluate(
                &self,
                samples: &crate::view::SampleRun<'_, S>,
                state: &mut Self::State,
                internal: Internal,
            ) -> Result<(), crate::Error>;
        }

        pub c0nst trait SpectralWord: [c0nst] SampleWord {}

        pub c0nst trait WindowFunction {
            /// Scales one conditioned sample by the window coefficient at `index` with stride `root_step`.
            fn apply(value: i64, index: usize, root_step: usize, internal: Internal) -> i64;
        }

        pub c0nst trait DcPolicy {
            /// Returns `samples * sample` (or minus `sum` under mean removal).
            fn centered<S: [c0nst] crate::sample::SampleWord>(
                sample: S,
                samples: usize,
                sum: i64,
                internal: Internal,
            ) -> i64;
        }

        pub c0nst trait SpectrumBackend {}

        pub c0nst trait ArithmeticPersonality {}
        pub c0nst trait BinaryShiftRounding {}
        pub c0nst trait PersonalityWord {}

        pub c0nst trait DiagnosticWord: [c0nst] crate::sample::SampleWord {
            const DIAGNOSTIC_IDS: crate::windowed::diagnostic::DiagnosticIds;
            const ZERO_DIFFERENCE: Self::Difference;
            /// Offset `self - MIN` into `0..2^BITS`.
            fn domain_offset(self, internal: Internal) -> u32;
            /// Exact widening of `Self::Difference` (`i16` or `i32`) to `i32`.
            fn difference_i32(difference: Self::Difference, internal: Internal) -> i32;
        }

        pub c0nst trait DiagnosticRatioOutput: Sized {
            /// Converts `ratio` into `Self`, truncating integer and fixed-point outputs toward zero.
            fn from_ratio(
                ratio: crate::arithmetic::UnsignedRatio,
                internal: Internal,
            ) -> Result<Self, crate::Error>;
        }

        pub c0nst trait BankDistribution {}
        pub c0nst trait BankPeriodicity {}
        pub c0nst trait BankQuantiles {}
        pub c0nst trait FractalSlot {}
    }

    pub trait TransientRulePolicy {}
    pub trait TransientDirectionPolicy {}
}

#[doc(hidden)]
pub mod __compile_fail_doctests {
    //! Compile-fail regression doctests.
    //!
    //! ```compile_fail,E0603
    //! use krabilorean::sample::HistogramWord;
    //! fn offset<S: HistogramWord>(a: S, b: S) -> u64 {
    //!     a.offset_from(b, krabilorean::sealed::Internal::new())
    //! }
    //! ```
    //!
    //! ```compile_fail,E0061
    //! use krabilorean::sample::HistogramWord;
    //! fn offset<S: HistogramWord>(a: S, b: S) -> u64 {
    //!     a.offset_from(b)
    //! }
    //! ```
    //!
    //! ```compile_fail,E0599
    //! use krabilorean::sample::MomentWord;
    //! fn square<S: MomentWord>(sum: S::Sum) -> S::SquareSum {
    //!     sum.square()
    //! }
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::online::Extrema;
    //! use krabilorean::policy::Checked;
    //! let _ = Extrema::<Checked, u32, f32>::new();
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::float::Finite;
    //! use krabilorean::online::RunningMoments;
    //! use krabilorean::policy::Checked;
    //! let _ = RunningMoments::<Checked, u32, Finite<f32>>::new();
    //! ```
    //!
    //! ```compile_fail
    //! use const_fixed::{FixedI16, types::extra::U8};
    //! use krabilorean::histogram::ConstBounds;
    //! use krabilorean::online::LinearHistogram;
    //! use krabilorean::policy::Checked;
    //! let _ = LinearHistogram::<4, Checked, u32, FixedI16<U8>, ConstBounds<-256, 255>>::new(ConstBounds);
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::histogram::ConstBounds;
    //! use krabilorean::online::LinearHistogram;
    //! use krabilorean::policy::Checked;
    //! let _ = LinearHistogram::<4, Checked, u32, i8, ConstBounds<-200, 7>>::new(ConstBounds);
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::histogram::ConstBounds;
    //! use krabilorean::online::LinearHistogram;
    //! use krabilorean::policy::Checked;
    //! let _ = LinearHistogram::<4, Checked, u32, i16, ConstBounds<7, -8>>::new(ConstBounds);
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::histogram::{ConstBounds, HistogramBounds, LinearBounds};
    //! let _: HistogramBounds<i16> = ConstBounds::<7, -8>.bounds();
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::histogram::ConstFixedBounds;
    //! use krabilorean::online::LinearHistogram;
    //! use krabilorean::policy::Checked;
    //! let _ = LinearHistogram::<4, Checked, u32, i16, ConstFixedBounds<i16, -8, 7>>::new(
    //!     ConstFixedBounds::NEW,
    //! );
    //! ```
    //!
    //! ```compile_fail
    //! use const_fixed::{FixedU8, types::extra::U4};
    //! use krabilorean::histogram::ConstFixedBounds;
    //! use krabilorean::online::LinearHistogram;
    //! use krabilorean::policy::Checked;
    //! type Word = FixedU8<U4>;
    //! let _ = LinearHistogram::<4, Checked, u32, Word, ConstFixedBounds<Word, 0, 256>>::new(
    //!     ConstFixedBounds::NEW,
    //! );
    //! ```
    //!
    //! ```compile_fail,E0599
    //! use const_fixed::{FixedI16, types::extra::{U4, U8}};
    //! use krabilorean::online::LinearHistogram;
    //! use krabilorean::policy::Checked;
    //! type RangeU8 = krabilorean::const_fixed_bounds!(FixedI16<U8>, "0", "1");
    //! let _ = LinearHistogram::<4, Checked, u32, FixedI16<U4>, RangeU8>::new(RangeU8::NEW);
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::histogram::{HistogramBounds, PrecomputedBounds};
    //! use krabilorean::online::LinearHistogram;
    //! use krabilorean::policy::Checked;
    //! let bounds = HistogramBounds::from_i16(0, 999).expect("ordered");
    //! let precomputed = PrecomputedBounds::<16, i16>::from_i16(bounds).expect("more values than bins");
    //! let _ = LinearHistogram::<32, Checked, u32, i16, _>::new(precomputed);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::histogram::HistogramBounds;
    //! use krabilorean::online::LinearHistogram;
    //! use krabilorean::policy::Checked;
    //! let bounds = HistogramBounds::from_i16(0, 10).unwrap();
    //! let _ = LinearHistogram::<0, Checked, u32, i16>::new(bounds);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! #[cfg(target_pointer_width = "64")]
    //! {
    //!     use krabilorean::histogram::HistogramBounds;
    //!     use krabilorean::online::LinearHistogram;
    //!     use krabilorean::policy::Checked;
    //!     let bounds = HistogramBounds::from_i16(0, 10).unwrap();
    //!     let _ = LinearHistogram::<{ u32::MAX as usize + 1 }, Checked, u8, i16>::new(bounds);
    //! }
    //! #[cfg(not(target_pointer_width = "64"))]
    //! const _: () = panic!("64-bit only");
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::histogram::{HistogramBounds, PrecomputedBounds};
    //! use krabilorean::windowed::BasicProfile;
    //! let bounds = HistogramBounds::from_i16(0, 999).expect("ordered");
    //! let precomputed = PrecomputedBounds::<16, i16>::from_i16(bounds).expect("more values than bins");
    //! let _ = BasicProfile::<64, 32, 4, u8, i16, _>::new(precomputed);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::histogram::HistogramBounds;
    //! use krabilorean::windowed::BasicProfile;
    //! let bounds = HistogramBounds::from_i16(0, 10).unwrap();
    //! let _ = BasicProfile::<0, 4, 2, u32, i16>::new(bounds);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::histogram::HistogramBounds;
    //! use krabilorean::windowed::BasicProfile;
    //! let bounds = HistogramBounds::from_i16(0, 10).unwrap();
    //! let _ = BasicProfile::<256, 4, 2, u8, i16>::new(bounds);
    //! ```
    //!
    //! ```compile_fail
    //! use const_fixed::{FixedI16, types::extra::U8};
    //! use krabilorean::online::{ConstThreshold, ThresholdCrossings};
    //! use krabilorean::policy::Checked;
    //! let _ = ThresholdCrossings::<Checked, u32, FixedI16<U8>, ConstThreshold<256>>::new(ConstThreshold);
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::online::{ConstThreshold, ThresholdRuns};
    //! use krabilorean::policy::Checked;
    //! let _ = ThresholdRuns::<Checked, u32, u8, ConstThreshold<256>>::new(ConstThreshold);
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::online::{ConstThreshold, ThresholdSource};
    //! let _: u8 = ThresholdSource::threshold(&ConstThreshold::<256>);
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::online::{ConstFixedThreshold, ThresholdRuns};
    //! use krabilorean::policy::Checked;
    //! let _ = ThresholdRuns::<Checked, u32, i16, ConstFixedThreshold<i16, 7>>::new(
    //!     ConstFixedThreshold::NEW,
    //! );
    //! ```
    //!
    //! ```compile_fail
    //! use const_fixed::{FixedU8, types::extra::U4};
    //! use krabilorean::online::{ConstFixedThreshold, ThresholdCrossings};
    //! use krabilorean::policy::Checked;
    //! type Word = FixedU8<U4>;
    //! let _ = ThresholdCrossings::<Checked, u32, Word, ConstFixedThreshold<Word, -1>>::new(
    //!     ConstFixedThreshold::NEW,
    //! );
    //! ```
    //!
    //! ```compile_fail,E0599
    //! use const_fixed::{FixedI16, types::extra::{U4, U8}};
    //! use krabilorean::online::ThresholdCrossings;
    //! use krabilorean::policy::Checked;
    //! type LimitU8 = krabilorean::const_fixed_threshold!(FixedI16<U8>, "1");
    //! let _ = ThresholdCrossings::<Checked, u32, FixedI16<U4>, LimitU8>::new(LimitU8::NEW);
    //! ```
    //!
    //! ```compile_fail,E0451
    //! use krabilorean::online::{EmptyOnlineProfile, OnlineBuilder};
    //! use krabilorean::policy::Checked;
    //! let mut profile = OnlineBuilder::<i16>::new().extrema::<Checked, u32>().build();
    //! profile.update(42).unwrap();
    //! let _ = EmptyOnlineProfile { profile };
    //! ```
    //!
    //! ```compile_fail,E0603
    //! use krabilorean::online::Slot;
    //! ```
    //!
    //! ```compile_fail,E0599
    //! use krabilorean::online::OnlineBuilder;
    //! use krabilorean::policy::Checked;
    //! let builder = OnlineBuilder::<i16>::new().ew_mean::<2, Checked, u32>();
    //! let mut left = builder.build();
    //! let right = left;
    //! left.merge(&right);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::online::RunningMoments;
    //! use krabilorean::policy::Checked;
    //! let _ = RunningMoments::<Checked, u64, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::online::SuccessiveDifference;
    //! use krabilorean::policy::Checked;
    //! let _ = SuccessiveDifference::<Checked, u64, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::windowed::Workspace;
    //! let workspace = Workspace::<256, 8, 8, u8, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::online::LagCorrelations;
    //! use krabilorean::policy::Checked;
    //! let _ = LagCorrelations::<1, Checked, u64, i16>::new();
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::online::LagCorrelations;
    //! use krabilorean::policy::Checked;
    //! let _ = LagCorrelations::<1, Checked, u32, u16>::new();
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::float::Finite;
    //! use krabilorean::online::CentroidHistogram;
    //! use krabilorean::policy::Checked;
    //! let _ = CentroidHistogram::<4, Checked, u32, Finite<f32>>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! #[cfg(target_pointer_width = "64")]
    //! {
    //!     use krabilorean::online::OrdinalDrift;
    //!     use krabilorean::policy::Checked;
    //!     let _ = OrdinalDrift::<2, { u32::MAX as usize + 2 }, Checked, u32, u8>::new();
    //! }
    //! #[cfg(not(target_pointer_width = "64"))]
    //! const _: () = panic!("64-bit only");
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::windowed::shape::ShapeBuilder;
    //! let _ = ShapeBuilder::<8, i16>::new().run_lengths().run_lengths();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::windowed::shape::ShapeBuilder;
    //! let _ = ShapeBuilder::<0, i16>::new().run_lengths().build();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::windowed::shape::ShapeBuilder;
    //! let _ = ShapeBuilder::<257, i16>::new().run_lengths().build();
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::arithmetic::NearestTiesAway;
    //! use krabilorean::float::Finite;
    //! use krabilorean::online::{TransientConfig, TransientIndicator};
    //! use krabilorean::policy::Checked;
    //! let cfg = TransientConfig::new(2, 256).unwrap();
    //! let _ = TransientIndicator::<4, 8, _, NearestTiesAway, Checked, u32, Finite<f32>>::new(cfg);
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::float::Finite;
    //! use krabilorean::online::HigherMoments;
    //! use krabilorean::policy::Checked;
    //! let _ = HigherMoments::<Checked, u32, Finite<f32>>::new();
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::distribution::Quantile;
    //! use krabilorean::float::Finite;
    //! use krabilorean::online::P2Quantile;
    //! let q = Quantile::new(1, 2).unwrap();
    //! let _ = P2Quantile::<u32, Finite<f32>>::new(q);
    //! ```
    //!
    //! ```compile_fail,E0277
    //! use krabilorean::online::{AdaptiveProcessor, Disabled, HigherMoments};
    //! use krabilorean::policy::Checked;
    //! let _ = AdaptiveProcessor::<i32, _, _, _, _, _, _, _, _>::new(
    //!     Disabled,
    //!     HigherMoments::<Checked, u32, i16>::new(),
    //!     Disabled,
    //!     Disabled,
    //!     Disabled,
    //!     Disabled,
    //!     Disabled,
    //!     Disabled,
    //! );
    //! ```
    //!
    //! ```compile_fail,E0277
    //! use krabilorean::online::{AdaptiveProcessor, Disabled, HigherMoments, LagCorrelations};
    //! use krabilorean::policy::Checked;
    //! let lags = LagCorrelations::<2, Checked, u32, i16>::new();
    //! let _ = AdaptiveProcessor::new(
    //!     Disabled,
    //!     lags,
    //!     HigherMoments::<Checked, u32, i16>::new(),
    //!     Disabled,
    //!     Disabled,
    //!     Disabled,
    //!     Disabled,
    //!     Disabled,
    //! );
    //! ```
    //!
    //! ```compile_fail,E0599
    //! use krabilorean::distribution::Quantile;
    //! use krabilorean::online::{AdaptiveProcessor, Disabled, P2Quantile};
    //! let q = Quantile::new(1, 2).unwrap();
    //! let mut left = AdaptiveProcessor::new(
    //!     Disabled,
    //!     Disabled,
    //!     Disabled,
    //!     Disabled,
    //!     Disabled,
    //!     Disabled,
    //!     P2Quantile::<u32, i16>::new(q).unwrap(),
    //!     Disabled,
    //! );
    //! let right = left;
    //! let _ = left.merge(&right);
    //! ```
    //!
    //! ```compile_fail,E0599
    //! use krabilorean::distribution::Quantile;
    //! use krabilorean::online::{AdaptiveBuilder, P2Quantile};
    //! let q = Quantile::new(1, 2).unwrap();
    //! let _ = AdaptiveBuilder::<i16>::new()
    //!     .quantile(P2Quantile::<u32, _>::new(q).unwrap())
    //!     .quantile(P2Quantile::<u32, _>::new(q).unwrap());
    //! ```
    //!
    //! ```compile_fail,E0277
    //! use krabilorean::online::{AdaptiveBuilder, Disabled};
    //! let _ = AdaptiveBuilder::<i16>::new().variance(Disabled);
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::histogram::{HistogramBounds, PrecomputedBounds};
    //! use krabilorean::policy::Checked;
    //! use krabilorean::profiles::{CoreMergeProfile, core_merge_profile};
    //! use krabilorean::stratified::Banded;
    //! let bounds = HistogramBounds::from_i16(0, 999).expect("ordered");
    //! let precomputed = PrecomputedBounds::<16, i16>::from_i16(bounds).expect("valid");
    //! let _ = Banded::<CoreMergeProfile<Checked, i16>, 32, u32, i16, _>::new(
    //!     precomputed,
    //!     core_merge_profile(),
    //! );
    //! ```
    //!
    //! ```compile_fail,E0277
    //! use krabilorean::distribution::Quantile;
    //! use krabilorean::online::{AdaptiveBuilder, P2Quantile};
    //! use krabilorean::stratified::Stratified;
    //! let q = Quantile::new(1, 2).unwrap();
    //! let p = AdaptiveBuilder::<i16>::new()
    //!     .quantile(P2Quantile::<u32, _>::new(q).unwrap())
    //!     .build();
    //! let _ = Stratified::<_, 2, u32>::new(p);
    //! ```
    //!
    //! ```compile_fail,E0451
    //! use core::num::NonZeroUsize;
    //! use krabilorean::stratified::GroupId;
    //! let _ = GroupId::<3> { one_based: NonZeroUsize::MIN };
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::policy::Checked;
    //! use krabilorean::profiles::{CoreMergeProfile, core_merge_profile};
    //! use krabilorean::stratified::Stratified;
    //! let _ = Stratified::<CoreMergeProfile<Checked, i16>, 0, u32>::new(core_merge_profile());
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::histogram::HistogramBounds;
    //! use krabilorean::policy::Checked;
    //! use krabilorean::profiles::{CoreMergeProfile, core_merge_profile};
    //! use krabilorean::stratified::Banded;
    //! let bounds = HistogramBounds::from_i16(0, 10).unwrap();
    //! let _ = Banded::<CoreMergeProfile<Checked, i16>, 0, u32, i16>::new(
    //!     bounds,
    //!     core_merge_profile(),
    //! );
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::histogram::{HistogramBounds, PrecomputedBounds};
    //! use krabilorean::online::{ExpandOnly, RetunableHistogram};
    //! use krabilorean::policy::Checked;
    //! let bounds = HistogramBounds::from_i16(0, 99).expect("ordered");
    //! let precomputed = PrecomputedBounds::<16, i16>::from_i16(bounds).expect("valid");
    //! let _ = RetunableHistogram::<8, Checked, ExpandOnly, u32, i16, _>::new(precomputed);
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::histogram::ConstBounds;
    //! use krabilorean::online::{ExpandOnly, RetunableHistogram};
    //! use krabilorean::policy::Checked;
    //! let _ = RetunableHistogram::<8, Checked, ExpandOnly, u32, i16, ConstBounds<0, 99>>::new(
    //!     ConstBounds,
    //! );
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::float::Finite;
    //! use krabilorean::histogram::HistogramBounds;
    //! use krabilorean::online::{ExpandOnly, RetunableHistogram};
    //! use krabilorean::policy::Checked;
    //! fn reject(bounds: HistogramBounds<Finite<f32>>) {
    //!     let _ = RetunableHistogram::<4, Checked, ExpandOnly, u32, Finite<f32>>::new(bounds);
    //! }
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::histogram::HistogramBounds;
    //! use krabilorean::online::{ExpandOnly, RetunableHistogram};
    //! use krabilorean::policy::Checked;
    //! let bounds = HistogramBounds::from_i16(0, 10).unwrap();
    //! let _ = RetunableHistogram::<0, Checked, ExpandOnly, u32, i16>::new(bounds);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! #[cfg(target_pointer_width = "64")]
    //! {
    //!     use krabilorean::histogram::HistogramBounds;
    //!     use krabilorean::online::{ExpandOnly, RetunableHistogram};
    //!     use krabilorean::policy::Checked;
    //!     let bounds = HistogramBounds::from_i16(0, 10).unwrap();
    //!     let _ = RetunableHistogram::<{ u32::MAX as usize + 1 }, Checked, ExpandOnly, u8, i16>::new(
    //!         bounds,
    //!     );
    //! }
    //! #[cfg(not(target_pointer_width = "64"))]
    //! const _: () = panic!("64-bit only");
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::histogram::HistogramBounds;
    //! use krabilorean::online::{HysteresisMargin, RetunableHistogram};
    //! use krabilorean::policy::Checked;
    //! let bounds = HistogramBounds::from_i16(0, 10).unwrap();
    //! let _ = RetunableHistogram::<4, Checked, HysteresisMargin<50, 20>, u32, i16>::new(bounds);
    //! ```
    //!
    //! ```compile_fail,E0599
    //! use krabilorean::histogram::HistogramBounds;
    //! use krabilorean::online::{ExpandOnly, RetunePolicy};
    //! let b = HistogramBounds::from_i16(0, 10).unwrap();
    //! let _ = ExpandOnly::next_bounds(b, b);
    //! ```
    //!
    //! ```compile_fail,E0599
    //! use krabilorean::histogram::HistogramBounds;
    //! use krabilorean::online::{AdaptiveBuilder, LinearHistogram};
    //! use krabilorean::policy::Checked;
    //! let bounds = HistogramBounds::from_i16(0, 10).unwrap();
    //! let mut proc = AdaptiveBuilder::<i16>::new()
    //!     .histogram(LinearHistogram::<4, Checked, u32, _>::new(bounds))
    //!     .build();
    //! let _ = proc.complete_histogram_epoch();
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::histogram::{HistogramBounds, PrecomputedBounds};
    //! use krabilorean::rolling::distribution::RollingLinearHistogram;
    //! let bounds = HistogramBounds::from_i16(0, 999).expect("ordered");
    //! let precomputed = PrecomputedBounds::<16, i16>::from_i16(bounds).expect("valid");
    //! let _ = RollingLinearHistogram::<32, u8, i16, _>::new(precomputed);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::histogram::HistogramBounds;
    //! use krabilorean::rolling::distribution::RollingLinearHistogram;
    //! let bounds = HistogramBounds::from_i16(0, 10).unwrap();
    //! let _ = RollingLinearHistogram::<0, u32, i16>::new(bounds);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! #[cfg(target_pointer_width = "64")]
    //! {
    //!     use krabilorean::histogram::HistogramBounds;
    //!     use krabilorean::rolling::distribution::RollingLinearHistogram;
    //!     let bounds = HistogramBounds::from_i16(0, 10).unwrap();
    //!     let _ = RollingLinearHistogram::<{ u32::MAX as usize + 1 }, u8, i16>::new(bounds);
    //! }
    //! #[cfg(not(target_pointer_width = "64"))]
    //! const _: () = panic!("64-bit only");
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::histogram::HistogramBounds;
    //! use krabilorean::policy::Checked;
    //! use krabilorean::rolling::{EagerRolling, linear_rolling_profile};
    //! let bounds = HistogramBounds::from_i16(-100, 100).unwrap();
    //! let profile = linear_rolling_profile::<4, 1, u8, i16>(0, bounds, [1]).unwrap();
    //! let mut ring = [0_i16; 256];
    //! let _ = EagerRolling::<_, _, _, _, Checked, u32, _>::new(&mut ring, [256], profile);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::histogram::HistogramBounds;
    //! use krabilorean::policy::Checked;
    //! use krabilorean::rolling::{DeferredRolling, linear_rolling_profile};
    //! let bounds = HistogramBounds::from_i16(-100, 100).unwrap();
    //! let profile = linear_rolling_profile::<4, 1, u8, i16>(0, bounds, [1]).unwrap();
    //! let mut ring = [0_i16; 256];
    //! let _ = DeferredRolling::<_, _, _, _, Checked, u32, _>::new(&mut ring, [256], profile);
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::float::Finite;
    //! use krabilorean::rolling::scalar_rolling_profile;
    //! let threshold = Finite::new(0.0_f32).unwrap();
    //! let _ = scalar_rolling_profile(threshold, [1]);
    //! ```
    //!
    //! ```compile_fail,E0502
    //! use krabilorean::policy::Checked;
    //! use krabilorean::rolling::{DeferredRolling, scalar_rolling_profile};
    //! use krabilorean::view::SampleView;
    //! let profile = scalar_rolling_profile(0_i16, [0]).unwrap();
    //! let mut ring = [0_i16; 4];
    //! let mut engine =
    //!     DeferredRolling::<_, _, _, _, Checked, u32, _>::new(&mut ring, [4], profile).unwrap();
    //! engine.update(1).unwrap();
    //! let snapshot = engine.snapshot();
    //! let view = snapshot.horizon_view(0).unwrap();
    //! engine.update(2).unwrap();
    //! let _ = view.sample(0);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::rolling::distribution::RollingExactCategorical;
    //! let _: RollingExactCategorical<0, u32, i16> = Default::default();
    //! ```
    //!
    //! ```compile_fail,E0061
    //! use krabilorean::rolling::distribution::Distribution;
    //! fn bypass<D: Distribution<i16>>(dist: &D) {
    //!     let mut state = D::EMPTY_STATE;
    //!     let _ = dist.evaluate(&[1_i16][..], &mut state);
    //! }
    //! ```
    //!
    //! ```compile_fail,E0061
    //! use krabilorean::rolling::distribution::Distribution;
    //! fn bypass<D: Distribution<i16>>(dist: &D) {
    //!     let state = D::EMPTY_STATE;
    //!     let _ = dist.snapshot(&state);
    //! }
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::windowed::spectral::{
    //!     DirectDft, Rectangular, RemoveMean, SpectralConfig, SpectralProfile,
    //! };
    //! let config = SpectralConfig::new(1_000, 2, 9, 10).unwrap();
    //! let _ = SpectralProfile::<DirectDft, Rectangular, RemoveMean, 8, i32>::new(config);
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::windowed::spectral::{
    //!     DirectDft, Rectangular, RemoveMean, SpectralConfig, SpectralProfile,
    //! };
    //! let config = SpectralConfig::new(1_000, 2, 9, 10).unwrap();
    //! let _ = SpectralProfile::<DirectDft, Rectangular, RemoveMean, 8, u32>::new(config);
    //! ```
    //!
    //! ```compile_fail
    //! use const_fixed::{FixedI16, types::extra::U8};
    //! use krabilorean::windowed::spectral::{
    //!     DirectDft, Rectangular, RemoveMean, SpectralConfig, SpectralProfile,
    //! };
    //! let config = SpectralConfig::new(1_000, 2, 9, 10).unwrap();
    //! let _ = SpectralProfile::<DirectDft, Rectangular, RemoveMean, 8, FixedI16<U8>>::new(config);
    //! ```
    //!
    //! ```compile_fail
    //! use krabilorean::float::Finite;
    //! use krabilorean::windowed::spectral::{
    //!     DirectDft, Rectangular, RemoveMean, SpectralConfig, SpectralProfile,
    //! };
    //! let config = SpectralConfig::new(1_000, 2, 9, 10).unwrap();
    //! let _ = SpectralProfile::<DirectDft, Rectangular, RemoveMean, 8, Finite<f32>>::new(config);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::windowed::spectral::DirectDftWorkspace;
    //! let _ = DirectDftWorkspace::<12>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::windowed::spectral::Radix2FftWorkspace;
    //! let _ = Radix2FftWorkspace::<256>::new();
    //! ```
    //!
    //! ```compile_fail,E0061
    //! use krabilorean::windowed::spectral::WindowFunction;
    //! fn bypass<W: WindowFunction>() -> i64 {
    //!     W::apply(1, 0, 16)
    //! }
    //! ```
    //!
    //! ```compile_fail,E0061
    //! use krabilorean::windowed::spectral::DcPolicy;
    //! fn bypass<D: DcPolicy>() -> i64 {
    //!     D::centered(1_i16, 8, 0)
    //! }
    //! ```
    //!
    //! ```compile_fail,E0061
    //! use krabilorean::windowed::spectral::{
    //!     DcPolicy, SpectralWord, SpectrumBackend, WindowFunction,
    //! };
    //! fn bypass<
    //!     B: SpectrumBackend<8>,
    //!     W: WindowFunction,
    //!     D: DcPolicy,
    //!     S: SpectralWord,
    //! >(
    //!     samples: &[S],
    //!     workspace: &mut B::Workspace,
    //! ) {
    //!     let _ = B::transform::<S, [S], W, D>(samples, 0, workspace);
    //! }
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::online::PowerOfTwoHistogram;
    //! use krabilorean::policy::Checked;
    //! let _ = PowerOfTwoHistogram::<17, Checked, u32, i8>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::online::HeavyHitters;
    //! use krabilorean::policy::Checked;
    //! let _ = HeavyHitters::<0, Checked, u32, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::online::LagCorrelations;
    //! use krabilorean::policy::Checked;
    //! let _ = LagCorrelations::<0, Checked, u32, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::online::OrdinalDrift;
    //! use krabilorean::policy::Checked;
    //! let _ = OrdinalDrift::<5, 4, Checked, u32, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::arithmetic::NearestTiesAway;
    //! use krabilorean::online::EwVariance;
    //! use krabilorean::policy::Checked;
    //! let _ = EwVariance::<4, 32, NearestTiesAway, Checked, u32, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::interval::IntervalHistory;
    //! use krabilorean::policy::Checked;
    //! use krabilorean::profiles::{CoreMergeProfile, core_merge_empty};
    //! let _ = IntervalHistory::<CoreMergeProfile<Checked, i16>, 0, u32>::from_empty(core_merge_empty());
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::arithmetic::NearestTiesAway;
    //! use krabilorean::online::EwMean;
    //! use krabilorean::policy::Checked;
    //! let _ = EwMean::<63, 16, NearestTiesAway, Checked, u32, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::online::ExactCategoricalTable;
    //! use krabilorean::policy::Checked;
    //! let _ = ExactCategoricalTable::<0, Checked, u32, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::online::CentroidHistogram;
    //! use krabilorean::policy::Checked;
    //! let _ = CentroidHistogram::<2, Checked, u32, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::policy::Checked;
    //! use krabilorean::rolling::{DeferredRolling, scalar_rolling_profile};
    //! let scalar = scalar_rolling_profile::<0, i16>(0, []).unwrap();
    //! let mut storage = [0_i16; 0];
    //! let _ = DeferredRolling::<_, _, _, _, Checked, u64, _>::new(&mut storage, [1_usize], scalar);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::rolling::distribution::RollingPowerOfTwoHistogram;
    //! let _ = RollingPowerOfTwoHistogram::<0, u32, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::policy::Checked;
    //! use krabilorean::rolling::{DeferredRolling, scalar_rolling_profile};
    //! let scalar = scalar_rolling_profile::<0, i16>(0, []).unwrap();
    //! let mut storage = [0_i16; 257];
    //! let _ = DeferredRolling::<_, _, _, _, Checked, u64, _>::new(&mut storage, [1_usize], scalar);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::policy::Checked;
    //! use krabilorean::rolling::{DeferredRolling, scalar_rolling_profile};
    //! let scalar = scalar_rolling_profile::<0, i16>(0, []).unwrap();
    //! let mut storage = [0_i16; 4];
    //! let _ = DeferredRolling::<_, 0, _, _, Checked, u64, _>::new(&mut storage, [], scalar);
    //! ```
    //!
    //! ```compile_fail,E0277
    //! use krabilorean::policy::Checked;
    //! use krabilorean::profiles::servo_interval_shape_profile;
    //! let _ = servo_interval_shape_profile::<4, 7, Checked, u32>();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::personality::{BlockScaled32, NearestTiesAway};
    //! let _ = BlockScaled32::<12, NearestTiesAway>::moments::<u64, i16>(100, 10);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::personality::{BlockScalePlan, NearestTiesAway, ProductAccumulator32};
    //! let plan = BlockScalePlan::<12>::new(100, 10).unwrap();
    //! let _ = ProductAccumulator32::<12, NearestTiesAway, u64>::new(plan);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::personality::LimbExact32;
    //! let _ = LimbExact32::product_accumulator(10_u64);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::personality::SignedLimbProductAccumulator32;
    //! let _ = SignedLimbProductAccumulator32::<u64, i16>::new(10);
    //! ```
    //!
    //! ```compile_fail,E0506
    //! use core::num::NonZeroU32;
    //! use krabilorean::personality::BoundedExact64;
    //! let mut samples = [0_i16, 2, 4, 6];
    //! let window = BoundedExact64::<8>::centered_window(&samples, 8).unwrap();
    //! samples[0] = 1;
    //! let _ = window.correlation(NonZeroU32::MIN);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::windowed::diagnostic::DiagnosticWorkspace;
    //! let _ = DiagnosticWorkspace::<257, 8, u16, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::windowed::diagnostic::DiagnosticWorkspace;
    //! let _ = DiagnosticWorkspace::<1, 4, u8, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0277
    //! use krabilorean::windowed::diagnostic::DiagnosticWorkspace;
    //! let _ = DiagnosticWorkspace::<8, 4, u8, i32>::new();
    //! ```
    //!
    //! ```compile_fail,E0599
    //! use const_fixed::types::I8F8;
    //! use krabilorean::windowed::fractal::FractalBuilder;
    //! let _ = FractalBuilder::<16, 2, I8F8>::new([1, 2]);
    //! ```
    //!
    //! ```compile_fail,E0599
    //! use krabilorean::windowed::fractal::FractalBuilder;
    //! let _ = FractalBuilder::<16, 0, i16>::new([]).unwrap().katz().katz();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::windowed::fractal::FractalBuilder;
    //! let _ = FractalBuilder::<16, 0, i16>::new([]).unwrap().sample_entropy::<0>(0);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::windowed::fractal::FractalBuilder;
    //! let _ = FractalBuilder::<16, 0, i16>::new([]).unwrap().sample_entropy::<9>(0);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::feature_bank::quantile::QuantileSketch;
    //! let _ = QuantileSketch::<3, u32, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::feature_bank::quantile::bucket_index;
    //! let _ = bucket_index::<0, i16>(0);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::feature_bank::quantile::bucket_index;
    //! let _ = bucket_index::<3, i16>(0);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::feature_bank::quantile::bucket_index;
    //! let _ = bucket_index::<512, i8>(0);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::feature_bank::adaptive::AdaptiveFeatureBank;
    //! use krabilorean::online::AdaptiveProcessor;
    //! let _ = AdaptiveFeatureBank::<AdaptiveProcessor<i16>, 0, i16>::new([], []);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::feature_bank::distribution::SparseHistogram;
    //! let _ = SparseHistogram::<4, 8, u32, i8>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::feature_bank::distribution::SparseHistogram;
    //! let _ = SparseHistogram::<0, 0, u32, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::feature_bank::distribution::PowerOfTwoHistogram;
    //! let _ = PowerOfTwoHistogram::<33, u32, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::feature_bank::distribution::LinearHistogram;
    //! use krabilorean::histogram::{HistogramBounds, PrecomputedBounds};
    //! let bounds = HistogramBounds::from_i16(0, 999).expect("ordered");
    //! let precomputed = PrecomputedBounds::<16, i16>::from_i16(bounds).expect("valid");
    //! let _ = LinearHistogram::<32, u32, i16, _>::new(precomputed);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::feature_bank::distribution::LinearHistogram;
    //! use krabilorean::histogram::HistogramBounds;
    //! let bounds = HistogramBounds::from_i16(0, 10).unwrap();
    //! let _ = LinearHistogram::<0, u32, i16>::new(bounds);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! #[cfg(target_pointer_width = "64")]
    //! {
    //!     use krabilorean::feature_bank::distribution::LinearHistogram;
    //!     use krabilorean::histogram::HistogramBounds;
    //!     let bounds = HistogramBounds::from_i16(0, 10).unwrap();
    //!     let _ = LinearHistogram::<{ u32::MAX as usize }, u8, i16>::new(bounds);
    //! }
    //! #[cfg(not(target_pointer_width = "64"))]
    //! const _: () = panic!("64-bit only");
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::feature_bank::periodicity::centered_artifact;
    //! let _ = centered_artifact(&[0_i32; 8][..]);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::feature_bank::periodicity::centered_window;
    //! let _ = centered_window(&[0_u32; 8][..]);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::feature_bank::periodicity::evaluate;
    //! let _ = evaluate::<1, 4, i32>(&[0_i32; 8][..]);
    //! ```
    //!
    //! ```compile_fail,E0277
    //! use const_fixed::FixedI16;
    //! use const_fixed::types::extra::U8;
    //! use krabilorean::feature_bank::runtime::BankWord;
    //! fn bank_word<S: BankWord>() {}
    //! bank_word::<FixedI16<U8>>();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use core::num::NonZeroU32;
    //! use krabilorean::feature_bank::derived::TailOutlierThresholds;
    //! use krabilorean::feature_bank::distribution::NoDistribution;
    //! use krabilorean::feature_bank::periodicity::Periodicity;
    //! use krabilorean::feature_bank::quantile::NoQuantiles;
    //! use krabilorean::feature_bank::runtime::{ChannelConfig, FeatureBank};
    //! use krabilorean::policy::Checked;
    //! use krabilorean::profiles::core_merge_profile;
    //! let one = NonZeroU32::MIN;
    //! let config = ChannelConfig {
    //!     channel_id: 1,
    //!     horizons: [8],
    //!     frame_every: one,
    //!     interval_every: one,
    //!     rolling_every: one,
    //!     periodicity_every: one,
    //!     rolling_threshold: 0_i32,
    //!     selected_lags: [],
    //!     tail_outliers: TailOutlierThresholds::new(-2, -1, 1, 2).unwrap(),
    //! };
    //! let mut storage = [[0_i32; 8]; 1];
    //! let _ = FeatureBank::<_, _, 1, 8, 1, 1, 0, NoQuantiles, Periodicity<1, 4>, i32>::new(
    //!     &mut storage,
    //!     [core_merge_profile::<Checked, i32>()],
    //!     NoDistribution::<u32>::new(),
    //!     [config],
    //! );
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use core::num::NonZeroU32;
    //! use krabilorean::feature_bank::derived::TailOutlierThresholds;
    //! use krabilorean::feature_bank::distribution::NoDistribution;
    //! use krabilorean::feature_bank::periodicity::NoPeriodicity;
    //! use krabilorean::feature_bank::quantile::NoQuantiles;
    //! use krabilorean::feature_bank::runtime::{ChannelConfig, FeatureBank};
    //! use krabilorean::policy::Checked;
    //! use krabilorean::profiles::core_merge_profile;
    //! let one = NonZeroU32::MIN;
    //! let config = ChannelConfig {
    //!     channel_id: 1,
    //!     horizons: [8],
    //!     frame_every: one,
    //!     interval_every: one,
    //!     rolling_every: one,
    //!     periodicity_every: one,
    //!     rolling_threshold: 0_i16,
    //!     selected_lags: [],
    //!     tail_outliers: TailOutlierThresholds::new(-2, -1, 1, 2).unwrap(),
    //! };
    //! let mut storage = [[0_i16; 8]; 1];
    //! let _ = FeatureBank::<_, _, 1, 8, 1, 0, 0, NoQuantiles, NoPeriodicity, i16>::new(
    //!     &mut storage,
    //!     [core_merge_profile::<Checked, i16>()],
    //!     NoDistribution::<u32>::new(),
    //!     [config],
    //! );
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use core::num::NonZeroU32;
    //! use krabilorean::feature_bank::derived::TailOutlierThresholds;
    //! use krabilorean::feature_bank::distribution::NoDistribution;
    //! use krabilorean::feature_bank::periodicity::NoPeriodicity;
    //! use krabilorean::feature_bank::quantile::NoQuantiles;
    //! use krabilorean::feature_bank::runtime::{ChannelConfig, FeatureBank};
    //! use krabilorean::policy::Checked;
    //! use krabilorean::profiles::core_merge_profile;
    //! let one = NonZeroU32::MIN;
    //! let config = ChannelConfig {
    //!     channel_id: 1,
    //!     horizons: [8],
    //!     frame_every: one,
    //!     interval_every: one,
    //!     rolling_every: one,
    //!     periodicity_every: one,
    //!     rolling_threshold: 0_i16,
    //!     selected_lags: [],
    //!     tail_outliers: TailOutlierThresholds::new(-2, -1, 1, 2).unwrap(),
    //! };
    //! let mut storage = [[0_i16; 0]; 1];
    //! let _ = FeatureBank::<_, _, 1, 0, 1, 1, 0, NoQuantiles, NoPeriodicity, i16>::new(
    //!     &mut storage,
    //!     [core_merge_profile::<Checked, i16>()],
    //!     NoDistribution::<u32>::new(),
    //!     [config],
    //! );
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use core::num::NonZeroU32;
    //! use krabilorean::feature_bank::derived::TailOutlierThresholds;
    //! use krabilorean::feature_bank::distribution::NoDistribution;
    //! use krabilorean::feature_bank::periodicity::NoPeriodicity;
    //! use krabilorean::feature_bank::quantile::NoQuantiles;
    //! use krabilorean::feature_bank::runtime::{ChannelConfig, FeatureBank};
    //! use krabilorean::policy::Checked;
    //! use krabilorean::profiles::core_merge_profile;
    //! let one = NonZeroU32::MIN;
    //! let config = ChannelConfig {
    //!     channel_id: 1,
    //!     horizons: [8],
    //!     frame_every: one,
    //!     interval_every: one,
    //!     rolling_every: one,
    //!     periodicity_every: one,
    //!     rolling_threshold: 0_i16,
    //!     selected_lags: [],
    //!     tail_outliers: TailOutlierThresholds::new(-2, -1, 1, 2).unwrap(),
    //! };
    //! let mut storage = [[0_i16; 257]; 1];
    //! let _ = FeatureBank::<_, _, 1, 257, 1, 1, 0, NoQuantiles, NoPeriodicity, i16>::new(
    //!     &mut storage,
    //!     [core_merge_profile::<Checked, i16>()],
    //!     NoDistribution::<u32>::new(),
    //!     [config],
    //! );
    //! ```
    //!
    //! ```compile_fail,E0277
    //! use krabilorean::feature_bank::diagnostic::DiagnosticCache;
    //! let _ = core::mem::size_of::<DiagnosticCache<16, 8, 1, u8, i32>>();
    //! ```
    //!
    //! ```compile_fail,E0277
    //! use krabilorean::feature_bank::spectral::SpectralCache;
    //! use krabilorean::windowed::spectral::{PeriodicHann, Radix2Fft, RemoveMean};
    //! let _ = core::mem::size_of::<SpectralCache<Radix2Fft, PeriodicHann, RemoveMean, 16, 1, i32>>();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use core::num::NonZeroU32;
    //! use krabilorean::feature_bank::diagnostic::DiagnosticCache;
    //! use krabilorean::windowed::diagnostic::{DiagnosticConfig, DiagnosticProfile};
    //! let profile = DiagnosticProfile::<16, 4, u8, i16>::new(
    //!     DiagnosticConfig::new(10, 1, -100, 100).unwrap(),
    //! )
    //! .unwrap();
    //! let _ = DiagnosticCache::<16, 4, 0, u8, i16>::new(profile, NonZeroU32::MIN);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use core::num::NonZeroU32;
    //! use krabilorean::feature_bank::fractal::FractalCache;
    //! use krabilorean::windowed::fractal::FractalBuilder;
    //! let profile = FractalBuilder::<16, 2, i16>::new([4, 8])
    //!     .unwrap()
    //!     .katz()
    //!     .build()
    //!     .unwrap();
    //! let _ = FractalCache::<16, 2, 0, _, _, _, _, _, _, i16>::new(profile, 0, NonZeroU32::MIN);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use core::num::NonZeroU32;
    //! use krabilorean::feature_bank::spectral::SpectralCache;
    //! use krabilorean::windowed::spectral::{
    //!     PeriodicHann, Radix2Fft, RemoveMean, SpectralConfig, SpectralProfile,
    //! };
    //! let profile = SpectralProfile::<Radix2Fft, PeriodicHann, RemoveMean, 16, i16>::new(
    //!     SpectralConfig::new(8_000, 1, 2, 10).unwrap(),
    //! )
    //! .unwrap();
    //! let _ = SpectralCache::<Radix2Fft, PeriodicHann, RemoveMean, 16, 0, i16>::new(
    //!     profile,
    //!     0,
    //!     NonZeroU32::MIN,
    //! );
    //! ```
    //!
    //! ```compile_fail,E0599
    //! use const_fixed::{FixedI16, types::extra::U8};
    //! use krabilorean::windowed::dynamics::GaussianMiProfile;
    //! let _ = GaussianMiProfile::<8, 2, FixedI16<U8>>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::windowed::dynamics::GaussianMiProfile;
    //! let _ = GaussianMiProfile::<8, 8, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::windowed::dynamics::GaussianMiProfile;
    //! let _ = GaussianMiProfile::<129, 1, i16>::new();
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::windowed::dynamics::FluctuationCrossoverProfile;
    //! let _ = FluctuationCrossoverProfile::<3>::new();
    //! ```
    //!
    //! ```compile_fail,E0423
    //! use krabilorean::windowed::dynamics::FluctuationCrossoverProfile;
    //! let _ = FluctuationCrossoverProfile::<3>;
    //! ```
    //!
    //! ```compile_fail,E0599
    //! use krabilorean::feature_bank::distribution::NoDistribution;
    //! use krabilorean::feature_bank::periodicity::NoPeriodicity;
    //! use krabilorean::feature_bank::quantile::NoQuantiles;
    //! use krabilorean::feature_bank::runtime::FeatureFrame;
    //! use krabilorean::policy::Checked;
    //! use krabilorean::profiles::CoreMergeProfile;
    //! type Profile = CoreMergeProfile<Checked, i16>;
    //! type Rows = NoDistribution<u32>;
    //! fn quantile(frame: &FeatureFrame<'_, '_, Profile, Rows, 1, 8, 1, 1, 0, NoQuantiles, NoPeriodicity, i16>) {
    //!     let _ = frame.cumulative_quantile();
    //! }
    //! ```
    //!
    //! ```compile_fail,E0599
    //! use krabilorean::feature_bank::distribution::NoDistribution;
    //! use krabilorean::feature_bank::periodicity::NoPeriodicity;
    //! use krabilorean::feature_bank::quantile::NoQuantiles;
    //! use krabilorean::feature_bank::runtime::FeatureFrame;
    //! use krabilorean::policy::Checked;
    //! use krabilorean::profiles::CoreMergeProfile;
    //! type Profile = CoreMergeProfile<Checked, i16>;
    //! type Rows = NoDistribution<u32>;
    //! fn periodicity(frame: &FeatureFrame<'_, '_, Profile, Rows, 1, 8, 1, 1, 0, NoQuantiles, NoPeriodicity, i16>) {
    //!     let _ = frame.periodicity(0);
    //! }
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use core::num::NonZeroU32;
    //! use krabilorean::feature_bank::derived::TailOutlierThresholds;
    //! use krabilorean::feature_bank::distribution::NoDistribution;
    //! use krabilorean::feature_bank::periodicity::NoPeriodicity;
    //! use krabilorean::feature_bank::quantile::Quantiles;
    //! use krabilorean::feature_bank::runtime::{ChannelConfig, FeatureBank};
    //! use krabilorean::policy::Checked;
    //! use krabilorean::profiles::core_merge_profile;
    //! let one = NonZeroU32::MIN;
    //! let config = ChannelConfig {
    //!     channel_id: 1,
    //!     horizons: [8],
    //!     frame_every: one,
    //!     interval_every: one,
    //!     rolling_every: one,
    //!     periodicity_every: one,
    //!     rolling_threshold: 0_i16,
    //!     selected_lags: [],
    //!     tail_outliers: TailOutlierThresholds::new(-2, -1, 1, 2).unwrap(),
    //! };
    //! let mut storage = [[0_i16; 8]; 1];
    //! let _ = FeatureBank::<_, _, 1, 8, 1, 1, 0, Quantiles<0>, NoPeriodicity, i16>::new(
    //!     &mut storage,
    //!     [core_merge_profile::<Checked, i16>()],
    //!     NoDistribution::<u32>::new(),
    //!     [config],
    //! );
    //! ```
}

#[cfg(test)]
mod tests {
    #[test]
    fn unit_tests_may_use_std() {
        let values = std::vec![1_u8, 2, 3];
        assert_eq!(values.len(), 3);
    }
}
