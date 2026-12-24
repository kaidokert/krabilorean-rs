//! Shared-artifact fixed-point diagnostics over one complete bounded sample window.
//!
//! Materializes caller-owned successive differences, complete-domain symbols, adjacent-symbol
//! transitions, and lagged symbol-pair counts, then reduces eight bounded diagnostics from them.

use const_fixed::types::{I16F16, U16F16, U32F32};
use core::marker::PhantomData;
use core::mem::size_of;
use core::num::{NonZeroU8, NonZeroU16, NonZeroU32, NonZeroU64};

use crate::arithmetic::{SignedRatio, UnsignedRatio, log2_q16_u32};
use crate::metadata::{
    Complexity, ComposedId, Descriptor, DiagnosticProfileDescriptor, FieldShape, FieldUnit,
    History, KRABILOREAN_DIAGNOSTIC_V1, Representation, word_id,
};
use crate::policy::CounterWord;
use crate::sample::SampleWord;
use crate::view::SampleView;
use crate::{Error, Quality};

/// Maximum diagnostic window length covered by its exact integer and symbol-table bounds.
pub const MAX_PROVEN_DIAGNOSTIC_SAMPLES: usize = 256;

const DIAGNOSTIC_LOG2: u32 = MAX_PROVEN_DIAGNOSTIC_SAMPLES.ilog2();
const _: () = assert!(MAX_PROVEN_DIAGNOSTIC_SAMPLES == 1 << DIAGNOSTIC_LOG2);

/// Returns whether `MAX_LEN`, `SYMBOLS`, and `C` satisfy all arithmetic, count, and layout bounds.
pub const fn capacities_are_valid<const MAX_LEN: usize, const SYMBOLS: usize, C: CounterWord>()
-> bool {
    MAX_LEN >= 2
        && MAX_LEN <= MAX_PROVEN_DIAGNOSTIC_SAMPLES
        && symbols_are_valid::<SYMBOLS>()
        && super::counter_holds::<C>(MAX_LEN - 1)
        && workspace_fits_target::<MAX_LEN, SYMBOLS, C>()
}

const fn symbols_are_valid<const SYMBOLS: usize>() -> bool {
    SYMBOLS >= 2 && SYMBOLS <= 256 && SYMBOLS.is_power_of_two()
}

const fn workspace_fits_target<const MAX_LEN: usize, const SYMBOLS: usize, C: CounterWord>() -> bool
{
    // Upper bound on `DiagnosticWorkspace` size: two `SYMBOLS x SYMBOLS` `C` matrices plus
    // `MAX_LEN` `i32` differences, `MAX_LEN` symbol bytes, and at most two alignment words.
    let matrix_bytes = 2_u64 * (SYMBOLS as u64) * (SYMBOLS as u64) * (size_of::<C>() as u64);
    let linear_bytes = (MAX_LEN as u64) * 5 + 2 * (size_of::<C>() as u64);
    matrix_bytes + linear_bytes <= isize::MAX as u64
}

/// Signed bits required to hold the sum of cubed successive differences for `bits`-wide samples.
pub const fn diagnostic_cube_sum_bits(bits: u32) -> u32 {
    bits.saturating_mul(3)
        .saturating_add(DIAGNOSTIC_LOG2)
        .saturating_add(1)
}

/// Unsigned bits required to hold the sum of squared forecast residuals for `bits`-wide samples.
pub const fn diagnostic_residual_square_sum_bits(bits: u32) -> u32 {
    bits.saturating_mul(2)
        .saturating_add(DIAGNOSTIC_LOG2)
        .saturating_add(2)
}

/// Returns whether `bits`-wide integer samples keep diagnostic differences in `i32`, cube sums in
/// `i64`, and squared forecast residuals in `u64`.
pub const fn diagnostic_word_admits(bits: u32) -> bool {
    bits > 0
        && diagnostic_cube_sum_bits(bits) <= i64::BITS
        && diagnostic_residual_square_sum_bits(bits) <= u64::BITS
        && bits < i32::BITS
}

const _: () = assert!(!diagnostic_word_admits(0));
const _: () = assert!(!diagnostic_word_admits(u32::BITS));

/// Word-dependent semantic IDs for [`DiagnosticProfile`].
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct DiagnosticIds {
    local_forecast_error: &'static str,
    pnn_change_rate: &'static str,
    long_stretches: &'static str,
    time_reversal: &'static str,
    outlier_timing: &'static str,
}

c0nst::c0nst! {
    /// Sealed 8- and 16-bit integer or fixed-point sample word admitted by [`DiagnosticProfile`].
    ///
    /// A fixed-point word is analysed on its raw bits, so its differences, forecast errors and
    /// time-reversal statistic are in raw `2^-FRACTIONAL_BITS` units, as each descriptor's
    /// representation records.
    pub c0nst trait DiagnosticWord:
        [c0nst] SampleWord + [c0nst] crate::sealed::DiagnosticWord
    {
    }
}

macro_rules! diagnostic_word {
    ($($word:ty => $offset:expr;)*) => {$(
        c0nst::c0nst! {
            c0nst impl DiagnosticWord for $word {}

            c0nst impl crate::sealed::DiagnosticWord for $word {
                const DIAGNOSTIC_IDS: DiagnosticIds = DiagnosticIds {
                    local_forecast_error: concat!(
                        "org.krabilorean/window/diagnostic/local-linear-forecast-error/",
                        stringify!($word),
                        "/v1"
                    ),
                    pnn_change_rate: concat!(
                        "org.krabilorean/window/diagnostic/pnn-strict-change-rate/",
                        stringify!($word),
                        "/v1"
                    ),
                    long_stretches: concat!(
                        "org.krabilorean/window/diagnostic/long-stretches/strict-",
                        stringify!($word),
                        "/v1"
                    ),
                    time_reversal: concat!(
                        "org.krabilorean/window/diagnostic/time-reversal/mean-cubed-lag1-",
                        stringify!($word),
                        "/v1"
                    ),
                    outlier_timing: concat!(
                        "org.krabilorean/window/diagnostic/outlier-timing/strict-threshold-",
                        stringify!($word),
                        "/v1"
                    ),
                };
                const ZERO_DIFFERENCE: <$word as SampleWord>::Difference = 0;

                #[inline(always)]
                fn domain_offset(self, _: crate::sealed::Internal) -> u32 {
                    $offset(self)
                }

                #[inline(always)]
                fn difference_i32(
                    difference: <$word as SampleWord>::Difference,
                    _: crate::sealed::Internal,
                ) -> i32 {
                    difference as i32
                }
            }
        }

        const _: () = assert!(diagnostic_word_admits(<$word>::BITS));
    )*};
}

const fn offset_i8(sample: i8) -> u32 {
    ((sample as u8) ^ 0x80) as u32
}

const fn offset_i16(sample: i16) -> u32 {
    ((sample as u16) ^ 0x8000) as u32
}

const fn offset_u8(sample: u8) -> u32 {
    sample as u32
}

const fn offset_u16(sample: u16) -> u32 {
    sample as u32
}

diagnostic_word!(
    i8 => offset_i8;
    i16 => offset_i16;
    u8 => offset_u8;
    u16 => offset_u16;
);

word_id!(
    DiagnosticForecastErrorId<S: SampleWord>,
    "org.krabilorean/window/diagnostic/local-linear-forecast-error",
    [S::NAME],
    "v1"
);
word_id!(
    DiagnosticPnnRateId<S: SampleWord>,
    "org.krabilorean/window/diagnostic/pnn-strict-change-rate",
    [S::NAME],
    "v1"
);
word_id!(
    DiagnosticLongStretchesId<S: SampleWord>,
    "org.krabilorean/window/diagnostic/long-stretches",
    ["strict-", S::NAME],
    "v1"
);
word_id!(
    DiagnosticTimeReversalId<S: SampleWord>,
    "org.krabilorean/window/diagnostic/time-reversal",
    ["mean-cubed-lag1-", S::NAME],
    "v1"
);
word_id!(
    DiagnosticOutlierTimingId<S: SampleWord>,
    "org.krabilorean/window/diagnostic/outlier-timing",
    ["strict-threshold-", S::NAME],
    "v1"
);

macro_rules! fixed_diagnostic_word {
    ($($fixed:ident, $bits:ty, $leq:ident, $offset:expr;)*) => {$(
        c0nst::c0nst! {
            c0nst impl<Frac: const_fixed::types::extra::$leq> DiagnosticWord
                for const_fixed::$fixed<Frac>
            {
            }

            c0nst impl<Frac: const_fixed::types::extra::$leq> crate::sealed::DiagnosticWord
                for const_fixed::$fixed<Frac>
            {
                const DIAGNOSTIC_IDS: DiagnosticIds = DiagnosticIds {
                    local_forecast_error: ComposedId::<DiagnosticForecastErrorId<Self>>::ID,
                    pnn_change_rate: ComposedId::<DiagnosticPnnRateId<Self>>::ID,
                    long_stretches: ComposedId::<DiagnosticLongStretchesId<Self>>::ID,
                    time_reversal: ComposedId::<DiagnosticTimeReversalId<Self>>::ID,
                    outlier_timing: ComposedId::<DiagnosticOutlierTimingId<Self>>::ID,
                };
                const ZERO_DIFFERENCE: <Self as SampleWord>::Difference = 0;

                #[inline(always)]
                fn domain_offset(self, _: crate::sealed::Internal) -> u32 {
                    $offset(self.to_bits())
                }

                #[inline(always)]
                fn difference_i32(
                    difference: <Self as SampleWord>::Difference,
                    _: crate::sealed::Internal,
                ) -> i32 {
                    difference as i32
                }
            }
        }

        const _: () = assert!(diagnostic_word_admits(<$bits>::BITS));
    )*};
}

fixed_diagnostic_word!(
    FixedI8, i8, LeEqU8, offset_i8;
    FixedI16, i16, LeEqU16, offset_i16;
    FixedU8, u8, LeEqU8, offset_u8;
    FixedU16, u16, LeEqU16, offset_u16;
);

/// Semantic descriptor of [`LocalForecastError`] over `S`.
pub const fn diagnostic_local_forecast_error_descriptor<S: DiagnosticWord>() -> Descriptor {
    Descriptor {
        id: <S as crate::sealed::DiagnosticWord>::DIAGNOSTIC_IDS.local_forecast_error,
        history: History::RectangularWindow,
        // The squared component carries twice these fractional bits.
        representation: const {
            Representation::UnsignedRatio.scaled(<S as SampleWord>::FRACTIONAL_BITS)
        },
        minimum_samples: 3,
        complexity: Complexity::LinearInSamples,
        provenance: KRABILOREAN_DIAGNOSTIC_V1,
        unit: FieldUnit::Mixed,
        shape: &FieldShape::Record {
            components: &["absolute", "squared"],
        },
    }
}

/// Semantic descriptor of [`PnnChangeRate`] over `S`.
pub const fn diagnostic_pnn_change_rate_descriptor<S: DiagnosticWord>() -> Descriptor {
    Descriptor {
        id: <S as crate::sealed::DiagnosticWord>::DIAGNOSTIC_IDS.pnn_change_rate,
        history: History::RectangularWindow,
        representation: Representation::UnsignedRatio,
        minimum_samples: 2,
        complexity: Complexity::LinearInSamples,
        provenance: KRABILOREAN_DIAGNOSTIC_V1,
        unit: FieldUnit::Dimensionless,
        shape: &FieldShape::Scalar,
    }
}

/// Semantic descriptor of [`LongStretches`] over `S`.
pub const fn diagnostic_long_stretches_descriptor<S: DiagnosticWord>() -> Descriptor {
    Descriptor {
        id: <S as crate::sealed::DiagnosticWord>::DIAGNOSTIC_IDS.long_stretches,
        history: History::RectangularWindow,
        representation: Representation::Count,
        minimum_samples: 1,
        complexity: Complexity::LinearInSamples,
        provenance: KRABILOREAN_DIAGNOSTIC_V1,
        unit: FieldUnit::Count,
        shape: &FieldShape::Record {
            components: &["above_mean", "decreasing_differences"],
        },
    }
}

/// Semantic descriptor of [`TimeReversalAsymmetry`] over `S`.
pub const fn diagnostic_time_reversal_descriptor<S: DiagnosticWord>() -> Descriptor {
    Descriptor {
        id: <S as crate::sealed::DiagnosticWord>::DIAGNOSTIC_IDS.time_reversal,
        history: History::RectangularWindow,
        representation: const {
            Representation::SignedRatio.scaled(<S as SampleWord>::FRACTIONAL_BITS.saturating_mul(3))
        },
        minimum_samples: 2,
        complexity: Complexity::LinearInSamples,
        provenance: KRABILOREAN_DIAGNOSTIC_V1,
        unit: FieldUnit::SampleCubed,
        shape: &FieldShape::Scalar,
    }
}

/// Semantic descriptor of [`OutlierTimings`] over `S`.
pub const fn diagnostic_outlier_timing_descriptor<S: DiagnosticWord>() -> Descriptor {
    Descriptor {
        id: <S as crate::sealed::DiagnosticWord>::DIAGNOSTIC_IDS.outlier_timing,
        history: History::RectangularWindow,
        representation: Representation::UnsignedRatio,
        minimum_samples: 1,
        complexity: Complexity::LinearInSamples,
        provenance: KRABILOREAN_DIAGNOSTIC_V1,
        unit: FieldUnit::Index,
        shape: &FieldShape::Record {
            components: &["negative", "positive"],
        },
    }
}

/// Diagnostic descriptors over `S` in [`DiagnosticValues`] field order.
pub const fn diagnostic_fields<S: DiagnosticWord>() -> [Descriptor; 8] {
    [
        diagnostic_local_forecast_error_descriptor::<S>(),
        diagnostic_pnn_change_rate_descriptor::<S>(),
        diagnostic_long_stretches_descriptor::<S>(),
        diagnostic_time_reversal_descriptor::<S>(),
        crate::metadata::DIAGNOSTIC_MOTIF_ENTROPY,
        crate::metadata::DIAGNOSTIC_HISTOGRAM_MUTUAL_INFORMATION,
        crate::metadata::DIAGNOSTIC_TRANSITION_STRUCTURE,
        diagnostic_outlier_timing_descriptor::<S>(),
    ]
}

// Exact `floor((rem * 2^frac_bits) / denominator)` for `rem < denominator` in pure `u64`.
const fn ratio_fraction_u64(mut rem: u64, denominator: u64, frac_bits: u32) -> u64 {
    let mut frac = 0_u64;
    let mut bit = 0_u32;
    while bit < frac_bits {
        let carry = rem >> 63;
        rem <<= 1;
        frac <<= 1;
        if carry != 0 || rem >= denominator {
            rem = rem.wrapping_sub(denominator);
            frac |= 1;
        }
        bit += 1;
    }
    frac
}

c0nst::c0nst! {
    /// Sealed output representation for [`unsigned_ratio_as`].
    pub c0nst trait UnsignedRatioOutput: [c0nst] crate::sealed::DiagnosticRatioOutput {}
}

macro_rules! int_ratio_outputs {
    ($($output:ty),+ $(,)?) => {
        $(
            c0nst::c0nst! {
                c0nst impl crate::sealed::DiagnosticRatioOutput for $output {
                    fn from_ratio(
                        ratio: UnsignedRatio,
                        _: crate::sealed::Internal,
                    ) -> Result<Self, Error> {
                        let quotient = ratio.numerator / ratio.denominator.get();
                        if quotient > (<$output>::MAX as u64) {
                            return Err(Error::Overflow);
                        }
                        Ok(quotient as $output)
                    }
                }

                c0nst impl UnsignedRatioOutput for $output {}
            }
        )+
    };
}

int_ratio_outputs!(u8, u16, u32);

c0nst::c0nst! {
    c0nst impl crate::sealed::DiagnosticRatioOutput for u64 {
        fn from_ratio(ratio: UnsignedRatio, _: crate::sealed::Internal) -> Result<Self, Error> {
            Ok(ratio.numerator / ratio.denominator.get())
        }
    }

    c0nst impl UnsignedRatioOutput for u64 {}

    c0nst impl crate::sealed::DiagnosticRatioOutput for usize {
        fn from_ratio(ratio: UnsignedRatio, _: crate::sealed::Internal) -> Result<Self, Error> {
            let quotient = ratio.numerator / ratio.denominator.get();
            // `usize::BITS` is at most 64 on supported targets; `as u64` is exact on 16/32/64-bit.
            if (usize::BITS < u64::BITS) && quotient > (usize::MAX as u64) {
                return Err(Error::Overflow);
            }
            Ok(quotient as usize)
        }
    }

    c0nst impl UnsignedRatioOutput for usize {}

    c0nst impl crate::sealed::DiagnosticRatioOutput for u128 {
        fn from_ratio(ratio: UnsignedRatio, _: crate::sealed::Internal) -> Result<Self, Error> {
            // Divide in `u64` to avoid 128-bit division helpers.
            Ok((ratio.numerator / ratio.denominator.get()) as u128)
        }
    }

    c0nst impl UnsignedRatioOutput for u128 {}

    c0nst impl crate::sealed::DiagnosticRatioOutput for U16F16 {
        fn from_ratio(ratio: UnsignedRatio, _: crate::sealed::Internal) -> Result<Self, Error> {
            let denominator = ratio.denominator.get();
            let int_part = ratio.numerator / denominator;
            if int_part > (u16::MAX as u64) {
                return Err(Error::Overflow);
            }
            let frac = ratio_fraction_u64(ratio.numerator % denominator, denominator, 16);
            Ok(Self::from_bits(((int_part as u32) << 16) | (frac as u32)))
        }
    }

    c0nst impl UnsignedRatioOutput for U16F16 {}

    c0nst impl crate::sealed::DiagnosticRatioOutput for U32F32 {
        fn from_ratio(ratio: UnsignedRatio, _: crate::sealed::Internal) -> Result<Self, Error> {
            let denominator = ratio.denominator.get();
            let int_part = ratio.numerator / denominator;
            if int_part > (u32::MAX as u64) {
                return Err(Error::Overflow);
            }
            let frac = ratio_fraction_u64(ratio.numerator % denominator, denominator, 32);
            Ok(Self::from_bits((int_part << 32) | frac))
        }
    }

    c0nst impl UnsignedRatioOutput for U32F32 {}

    c0nst impl crate::sealed::DiagnosticRatioOutput for f32 {
        fn from_ratio(ratio: UnsignedRatio, _: crate::sealed::Internal) -> Result<Self, Error> {
            Ok((ratio.numerator as f32) / (ratio.denominator.get() as f32))
        }
    }

    c0nst impl UnsignedRatioOutput for f32 {}

    c0nst impl crate::sealed::DiagnosticRatioOutput for f64 {
        fn from_ratio(ratio: UnsignedRatio, _: crate::sealed::Internal) -> Result<Self, Error> {
            Ok((ratio.numerator as f64) / (ratio.denominator.get() as f64))
        }
    }

    c0nst impl UnsignedRatioOutput for f64 {}

    /// Converts `ratio` into a supported integer, fixed-point, or float output; integer and
    /// fixed-point outputs truncate toward zero and return [`Error::Overflow`] on overflow.
    pub c0nst fn unsigned_ratio_as<T: [c0nst] UnsignedRatioOutput>(
        ratio: UnsignedRatio,
    ) -> Result<T, Error> {
        T::from_ratio(ratio, crate::sealed::Internal::new())
    }
}

/// Runtime parameters for [`DiagnosticProfile`] over `S`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DiagnosticConfig<S> {
    pnn_threshold: u32,
    delayed_lag: NonZeroU8,
    negative_outlier_threshold: S,
    positive_outlier_threshold: S,
}

const _: () =
    assert!(size_of::<Option<DiagnosticConfig<i16>>>() == size_of::<DiagnosticConfig<i16>>());

const fn maximum_span(bits: u32) -> u32 {
    u32::MAX >> (u32::BITS - bits)
}

c0nst::c0nst! {
    impl<S: DiagnosticWord> DiagnosticConfig<S> {
        /// Creates a configuration with `pnn_threshold <= 2^S::BITS - 1`, `delayed_lag` in
        /// `1..=255`, and `negative_outlier_threshold <= positive_outlier_threshold`.
        pub c0nst fn new(
            pnn_threshold: u32,
            delayed_lag: u8,
            negative_outlier_threshold: S,
            positive_outlier_threshold: S,
        ) -> Result<Self, Error>
        where
            S: [c0nst] DiagnosticWord,
        {
            let Some(delayed_lag) = NonZeroU8::new(delayed_lag) else {
                return Err(Error::InvalidConfiguration);
            };
            if pnn_threshold > maximum_span(S::BITS)
                || negative_outlier_threshold.to_i64() > positive_outlier_threshold.to_i64()
            {
                return Err(Error::InvalidConfiguration);
            }
            Ok(Self {
                pnn_threshold,
                delayed_lag,
                negative_outlier_threshold,
                positive_outlier_threshold,
            })
        }
    }
}

impl<S: Copy> DiagnosticConfig<S> {
    /// Returns the strict absolute successive-change threshold.
    pub const fn pnn_threshold(self) -> u32 {
        self.pnn_threshold
    }

    /// Returns the positive symbol-pair lag used for histogram mutual information.
    pub const fn delayed_lag(self) -> NonZeroU8 {
        self.delayed_lag
    }

    /// Returns the threshold below which samples are negative outliers.
    pub const fn negative_outlier_threshold(self) -> S {
        self.negative_outlier_threshold
    }

    /// Returns the threshold above which samples are positive outliers.
    pub const fn positive_outlier_threshold(self) -> S {
        self.positive_outlier_threshold
    }
}

/// Caller-owned reusable workspace for [`DiagnosticProfile`] over `S` with pair counter `C`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiagnosticWorkspace<const MAX_LEN: usize, const SYMBOLS: usize, C, S: DiagnosticWord> {
    differences: [S::Difference; MAX_LEN],
    symbols: [u8; MAX_LEN],
    transitions: [[C; SYMBOLS]; SYMBOLS],
    delayed_pairs: [[C; SYMBOLS]; SYMBOLS],
}

impl<const MAX_LEN: usize, const SYMBOLS: usize, C: CounterWord, S: DiagnosticWord>
    DiagnosticWorkspace<MAX_LEN, SYMBOLS, C, S>
{
    /// Creates a zeroed workspace; fails at compile time when [`capacities_are_valid`] is false.
    pub const fn new() -> Self {
        const {
            assert!(
                capacities_are_valid::<MAX_LEN, SYMBOLS, C>(),
                "diagnostic capacities must satisfy MAX_LEN in 2..=256, power-of-two SYMBOLS, and fitting C"
            );
        }
        Self {
            differences: [<S as crate::sealed::DiagnosticWord>::ZERO_DIFFERENCE; MAX_LEN],
            symbols: [0; MAX_LEN],
            transitions: [[C::ZERO; SYMBOLS]; SYMBOLS],
            delayed_pairs: [[C::ZERO; SYMBOLS]; SYMBOLS],
        }
    }

    const fn clear_matrices(&mut self) {
        crate::fill_slice(&mut self.transitions, [C::ZERO; SYMBOLS]);
        crate::fill_slice(&mut self.delayed_pairs, [C::ZERO; SYMBOLS]);
    }
}

impl<const MAX_LEN: usize, const SYMBOLS: usize, C: CounterWord, S: DiagnosticWord> Default
    for DiagnosticWorkspace<MAX_LEN, SYMBOLS, C, S>
{
    fn default() -> Self {
        Self::new()
    }
}

/// Bounded work and layout dimensions for one diagnostic evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DiagnosticRequirements {
    /// Samples in the evaluated window.
    pub samples: usize,
    /// Calls to [`SampleView::sample`].
    pub sample_reads: usize,
    /// Materialized signed successive differences.
    pub difference_writes: usize,
    /// Difference-artifact reads shared by scalar reductions.
    pub difference_reduction_reads: usize,
    /// Complete-domain symbol classifications.
    pub symbol_classifications: usize,
    /// Adjacent-symbol transition increments.
    pub transition_increments: usize,
    /// Delayed-symbol pair increments.
    pub delayed_pair_increments: usize,
    /// Cells scanned in each square count matrix.
    pub matrix_cells_per_scan: usize,
    /// Full square-matrix scans across transition and mutual-information reductions.
    pub matrix_scans: usize,
    /// Count-matrix cell reads across reduction scans (`matrix_cells_per_scan * matrix_scans`).
    pub matrix_cell_reads: usize,
    /// Count-matrix cells zeroed before evaluation.
    pub matrix_zero_writes: usize,
    /// Caller-owned workspace bytes.
    pub workspace_bytes: usize,
    /// Returned result bytes, excluding workspace backing storage.
    pub result_bytes: usize,
}

/// Local two-sample linear-extrapolation forecast error.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LocalForecastError<C> {
    /// Forecasts of `x[i]` from `2*x[i-1] - x[i-2]` (`N - 2`).
    pub forecasts: C,
    /// Sum of absolute forecast residuals.
    pub absolute_error_sum: u64,
    /// Sum of squared forecast residuals.
    pub squared_error_sum: u64,
    /// Mean errors when at least three samples are present.
    pub means: Option<ForecastErrorMeans>,
    /// Quality of the exact sums and rational means (`means.absolute_fixed` truncates toward zero).
    pub quality: Quality,
}

/// Mean forecast errors over one or more forecasts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ForecastErrorMeans {
    /// Exact mean absolute error.
    pub absolute: UnsignedRatio,
    /// Mean absolute error in unsigned Q32.32, truncated toward zero.
    pub absolute_fixed: U32F32,
    /// Exact mean squared error.
    pub squared: UnsignedRatio,
}

/// Strict pNN-style successive-change rate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PnnChangeRate<C> {
    /// Strict absolute-difference threshold in sample units.
    pub threshold: u32,
    /// Defined adjacent differences (`N - 1`).
    pub differences: C,
    /// Differences with magnitude strictly greater than `threshold`.
    pub exceeding: C,
    /// `exceeding / differences` when at least two samples are present.
    pub rate: Option<PnnRate>,
    /// Quality of the exact counts and rational rate (`rate.fixed` truncates toward zero).
    pub quality: Quality,
}

/// Exact and Q16.16 pNN rate over one or more differences.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PnnRate {
    /// Exact `exceeding / differences`.
    pub exact: UnsignedRatio,
    /// Truncated unsigned Q16.16 representation of `exact`.
    pub fixed: U16F16,
}

/// Longest strict stretches in the sample and difference artifacts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LongStretches<C> {
    /// Longest consecutive sample run strictly above the exact window mean.
    pub above_mean_samples: C,
    /// Longest run of consecutive strictly negative successive differences.
    pub decreasing_transitions: C,
    /// Arithmetic quality.
    pub quality: Quality,
}

/// Exact lag-one time-reversal asymmetry numerator and mean.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TimeReversalAsymmetry<C> {
    /// Cubed successive differences included in the sum (`N - 1`).
    pub differences: C,
    /// Exact sum of `(x[i+1] - x[i])^3`.
    pub sum_cubed_differences: i64,
    /// Exact mean cubed difference, or `None` with fewer than two samples.
    pub mean_cubed_difference: Option<SignedRatio>,
    /// Arithmetic quality.
    pub quality: Quality,
}

/// Entropy of adjacent two-symbol motifs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MotifEntropy<C: CounterWord> {
    /// Adjacent symbol pairs represented by the motif table (`N - 1`).
    pub motifs: C,
    /// Occupancy and entropy when at least two samples are present.
    pub distribution: Option<MotifDistribution<C>>,
    /// Fixed-point logarithm quality.
    pub quality: Quality,
}

/// Occupancy and entropy of a nonempty motif table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MotifDistribution<C: CounterWord> {
    /// Nonempty ordered symbol-pair cells.
    pub occupied_motifs: C::NonZero,
    /// Shannon entropy in unsigned Q16.16 bits.
    pub entropy_bits: U16F16,
}

/// One occupied ordered symbol transition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TransitionEdge<C: CounterWord> {
    /// Source symbol.
    pub from: u8,
    /// Destination symbol.
    pub to: u8,
    /// Transitions along this edge.
    pub count: C::NonZero,
}

/// Mutual information of complete-domain symbols at one positive lag.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LaggedHistogramMutualInformation<C: CounterWord> {
    /// Positive sample lag.
    pub lag: NonZeroU8,
    /// Mutual-information estimate when `samples > lag`.
    pub estimate: Option<MutualInformationEstimate<C>>,
    /// Fixed-point logarithm quality.
    pub quality: Quality,
}

/// Mutual information over one or more delayed symbol pairs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MutualInformationEstimate<C: CounterWord> {
    /// Delayed symbol pairs represented by the matrix (`N - lag`).
    pub pairs: C::NonZero,
    /// Mutual information in signed Q16.16 bits (preserves tiny negative truncation bias).
    pub bits: I16F16,
}

/// Structural reductions of the adjacent-symbol transition matrix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TransitionStructure<C: CounterWord> {
    /// Total adjacent transitions (`N - 1`).
    pub transitions: C,
    /// Transitions retaining the same symbol.
    pub self_transitions: C,
    /// Transitions to a larger symbol.
    pub upward_transitions: C,
    /// Transitions to a smaller symbol.
    pub downward_transitions: C,
    /// Nonempty ordered transition cells.
    pub occupied_edges: C,
    /// Lowest-row-major most frequent edge when at least two samples are present.
    pub strongest_edge: Option<TransitionEdge<C>>,
    /// Exact self-transition rate, or `None` with fewer than two samples.
    pub self_transition_rate: Option<UnsignedRatio>,
    /// Arithmetic quality.
    pub quality: Quality,
}

/// Timing summary for one strict outlier polarity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OutlierTiming {
    /// Number of strict outlier events (`0..=256`).
    pub events: u16,
    /// Sum of zero-based outlier indices.
    pub index_sum: u64,
    /// First/last/mean index when at least one event occurred.
    pub span: Option<OutlierSpan>,
    /// Consecutive inter-event gap summary when at least two events occurred.
    pub intervals: Option<OutlierIntervals>,
}

/// Positions of one or more outlier events.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OutlierSpan {
    /// First zero-based outlier index.
    pub first_index: u8,
    /// Last zero-based outlier index.
    pub last_index: u8,
    /// Exact mean outlier index.
    pub mean_index: UnsignedRatio,
}

/// Gaps between two or more outlier events.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OutlierIntervals {
    /// Exact mean distance between consecutive outlier indices.
    pub mean: UnsignedRatio,
    /// Longest distance between consecutive outlier indices.
    pub longest: NonZeroU8,
}

macro_rules! assert_counted_niches {
    ($($counter:ty),+ $(,)?) => {
        const _: () = {
            $(
                assert!(size_of::<Option<TransitionEdge<$counter>>>() == size_of::<TransitionEdge<$counter>>());
                assert!(size_of::<Option<MotifDistribution<$counter>>>() == size_of::<MotifDistribution<$counter>>());
                assert!(
                    size_of::<Option<MutualInformationEstimate<$counter>>>()
                        == size_of::<MutualInformationEstimate<$counter>>()
                );
            )+
        };
    };
}

const _: () = {
    assert!(MAX_PROVEN_DIAGNOSTIC_SAMPLES <= 1 << u8::BITS);
    assert!(MAX_PROVEN_DIAGNOSTIC_SAMPLES <= u16::MAX as usize);
    assert!(size_of::<Option<ForecastErrorMeans>>() == size_of::<ForecastErrorMeans>());
    assert!(size_of::<Option<PnnRate>>() == size_of::<PnnRate>());
    assert!(size_of::<Option<OutlierSpan>>() == size_of::<OutlierSpan>());
    assert!(size_of::<Option<OutlierIntervals>>() == size_of::<OutlierIntervals>());
};

assert_counted_niches!(u8, u16, u32, u64);

struct OutlierAccumulator {
    index_sum: u64,
    seen: Option<OutliersSeen>,
}

#[derive(Clone, Copy)]
struct OutliersSeen {
    events: NonZeroU16,
    first_index: u8,
    last_index: u8,
    extent: u8,
    longest_interval: Option<NonZeroU8>,
}

impl OutlierAccumulator {
    const fn empty() -> Self {
        Self {
            index_sum: 0,
            seen: None,
        }
    }

    // Callers pass strictly increasing `index` in `0..=255`, so `events <= 256` and `interval >= 1`.
    const fn observe(&mut self, index: u8) {
        self.index_sum += index as u64;
        self.seen = Some(match self.seen {
            None => OutliersSeen {
                events: NonZeroU16::MIN,
                first_index: index,
                last_index: index,
                extent: 0,
                longest_interval: None,
            },
            Some(seen) => {
                let gap = index - seen.last_index;
                let interval = NonZeroU8::MIN.saturating_add(gap - 1);
                let longest = match seen.longest_interval {
                    Some(prev) if prev.get() >= interval.get() => prev,
                    _ => interval,
                };
                OutliersSeen {
                    events: NonZeroU16::MIN.saturating_add(seen.events.get()),
                    first_index: seen.first_index,
                    last_index: index,
                    extent: index - seen.first_index,
                    longest_interval: Some(longest),
                }
            }
        });
    }

    const fn finish(self) -> OutlierTiming {
        let Some(seen) = self.seen else {
            return OutlierTiming {
                events: 0,
                index_sum: self.index_sum,
                span: None,
                intervals: None,
            };
        };
        let intervals = match seen.longest_interval {
            Some(longest) => Some(OutlierIntervals {
                mean: UnsignedRatio {
                    numerator: seen.extent as u64,
                    denominator: NonZeroU64::MIN.saturating_add((seen.events.get() - 2) as u64),
                },
                longest,
            }),
            None => None,
        };
        OutlierTiming {
            events: seen.events.get(),
            index_sum: self.index_sum,
            span: Some(OutlierSpan {
                first_index: seen.first_index,
                last_index: seen.last_index,
                mean_index: UnsignedRatio {
                    numerator: self.index_sum,
                    denominator: NonZeroU64::MIN.saturating_add((seen.events.get() - 1) as u64),
                },
            }),
            intervals,
        }
    }
}

/// Positive and negative strict-outlier timing summaries over `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OutlierTimings<S> {
    /// Samples strictly below this threshold contribute to `negative`.
    pub negative_threshold: S,
    /// Samples strictly above this threshold contribute to `positive`.
    pub positive_threshold: S,
    /// Negative-outlier timing.
    pub negative: OutlierTiming,
    /// Positive-outlier timing.
    pub positive: OutlierTiming,
    /// Arithmetic quality.
    pub quality: Quality,
}

/// Borrowed shared artifacts produced during one evaluation over `S`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DiagnosticArtifacts<'a, const SYMBOLS: usize, C, S: SampleWord> {
    /// Signed adjacent differences in chronological order.
    pub differences: &'a [S::Difference],
    /// Complete-domain equal-width symbol index for each sample.
    pub symbols: &'a [u8],
    /// Adjacent ordered symbol-pair counts.
    pub transitions: &'a [[C; SYMBOLS]; SYMBOLS],
    /// Ordered symbol-pair counts at the configured positive lag.
    pub delayed_pairs: &'a [[C; SYMBOLS]; SYMBOLS],
}

/// Complete diagnostic output for one stable window of `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DiagnosticResult<'a, const SYMBOLS: usize, C: CounterWord, S: SampleWord> {
    /// Number of samples represented by every field and artifact (`1..=256`).
    pub samples: NonZeroU16,
    /// Local linear forecast error.
    pub local_forecast_error: LocalForecastError<C>,
    /// Strict pNN-style change rate.
    pub pnn_change_rate: PnnChangeRate<C>,
    /// Longest strict stretches.
    pub long_stretches: LongStretches<C>,
    /// Lag-one time-reversal asymmetry.
    pub time_reversal_asymmetry: TimeReversalAsymmetry<C>,
    /// Entropy of adjacent two-symbol motifs.
    pub motif_entropy: MotifEntropy<C>,
    /// Lagged histogram mutual information.
    pub lagged_mutual_information: LaggedHistogramMutualInformation<C>,
    /// Adjacent-symbol transition structure.
    pub transition_structure: TransitionStructure<C>,
    /// Positive and negative strict-outlier timing.
    pub outlier_timings: OutlierTimings<S>,
    /// Shared materialized artifacts.
    pub artifacts: DiagnosticArtifacts<'a, SYMBOLS, C, S>,
}

const _: () = assert!(
    size_of::<Option<DiagnosticResult<'_, 4, u8, i16>>>()
        == size_of::<DiagnosticResult<'_, 4, u8, i16>>()
);

/// Owned scalar portion of [`DiagnosticResult`], excluding workspace borrows.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DiagnosticValues<C: CounterWord, S> {
    /// Number of represented samples (`1..=256`).
    pub samples: NonZeroU16,
    /// Local linear forecast error.
    pub local_forecast_error: LocalForecastError<C>,
    /// Strict pNN-style change rate.
    pub pnn_change_rate: PnnChangeRate<C>,
    /// Longest strict stretches.
    pub long_stretches: LongStretches<C>,
    /// Lag-one time-reversal asymmetry.
    pub time_reversal_asymmetry: TimeReversalAsymmetry<C>,
    /// Entropy of adjacent two-symbol motifs.
    pub motif_entropy: MotifEntropy<C>,
    /// Lagged histogram mutual information.
    pub lagged_mutual_information: LaggedHistogramMutualInformation<C>,
    /// Adjacent-symbol transition structure.
    pub transition_structure: TransitionStructure<C>,
    /// Positive and negative strict-outlier timing.
    pub outlier_timings: OutlierTimings<S>,
}

const _: () = assert!(
    size_of::<Option<DiagnosticValues<u8, i16>>>() == size_of::<DiagnosticValues<u8, i16>>()
);

impl<const SYMBOLS: usize, C: CounterWord, S: SampleWord> DiagnosticResult<'_, SYMBOLS, C, S> {
    /// Copies the scalar diagnostics without borrowing workspace artifacts.
    pub const fn values(self) -> DiagnosticValues<C, S> {
        DiagnosticValues {
            samples: self.samples,
            local_forecast_error: self.local_forecast_error,
            pnn_change_rate: self.pnn_change_rate,
            long_stretches: self.long_stretches,
            time_reversal_asymmetry: self.time_reversal_asymmetry,
            motif_entropy: self.motif_entropy,
            lagged_mutual_information: self.lagged_mutual_information,
            transition_structure: self.transition_structure,
            outlier_timings: self.outlier_timings,
        }
    }
}

/// Fixed-layout diagnostic profile over at most `MAX_LEN` samples of `S` and `SYMBOLS` symbols.
///
/// ```
/// use krabilorean::windowed::diagnostic::{
///     DiagnosticConfig, DiagnosticProfile, DiagnosticWorkspace,
/// };
///
/// let config = DiagnosticConfig::new(100, 1, 10_u8, 240)?;
/// let profile = DiagnosticProfile::<8, 4, u8, u8>::new(config)?;
/// let mut workspace = DiagnosticWorkspace::new();
/// let result = profile.evaluate(&[0_u8, 255, 0, 255][..], &mut workspace)?;
/// assert_eq!(result.artifacts.differences, &[255_i16, -255, 255]);
/// assert_eq!(result.artifacts.symbols, &[0, 3, 0, 3]);
/// # Ok::<(), krabilorean::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DiagnosticProfile<const MAX_LEN: usize, const SYMBOLS: usize, C, S> {
    config: DiagnosticConfig<S>,
    counter: PhantomData<fn() -> C>,
}

const _: () = assert!(
    size_of::<Option<DiagnosticProfile<16, 4, u8, i16>>>()
        == size_of::<DiagnosticProfile<16, 4, u8, i16>>()
);

impl<const MAX_LEN: usize, const SYMBOLS: usize, C: CounterWord, S: DiagnosticWord>
    DiagnosticProfile<MAX_LEN, SYMBOLS, C, S>
{
    /// Creates a profile if [`capacities_are_valid`] holds and `config.delayed_lag() < MAX_LEN`.
    pub const fn new(config: DiagnosticConfig<S>) -> Result<Self, Error> {
        if !capacities_are_valid::<MAX_LEN, SYMBOLS, C>()
            || config.delayed_lag.get() as usize >= MAX_LEN
        {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            config,
            counter: PhantomData,
        })
    }

    /// Returns the validated runtime configuration.
    pub const fn config(self) -> DiagnosticConfig<S> {
        self.config
    }

    /// Returns machine-readable static and runtime semantics.
    pub const fn descriptor(&self) -> DiagnosticProfileDescriptor<S> {
        let mut fields = diagnostic_fields::<S>();
        fields[5].minimum_samples = self.config.delayed_lag.get() as u32 + 1;
        DiagnosticProfileDescriptor {
            maximum_samples: MAX_LEN,
            symbols: SYMBOLS,
            pnn_threshold: self.config.pnn_threshold,
            delayed_lag: self.config.delayed_lag,
            negative_outlier_threshold: self.config.negative_outlier_threshold,
            positive_outlier_threshold: self.config.positive_outlier_threshold,
            fields,
        }
    }

    /// Returns exact work and layout dimensions for `samples` (`1..=MAX_LEN`).
    pub const fn requirements(&self, samples: usize) -> Result<DiagnosticRequirements, Error> {
        if samples == 0 {
            return Err(Error::EmptyInput);
        }
        if samples > MAX_LEN {
            return Err(Error::CapacityExceeded);
        }
        let delayed_pair_increments =
            samples.saturating_sub(self.config.delayed_lag.get() as usize);
        let matrix_cells_per_scan = SYMBOLS * SYMBOLS;
        let matrix_scans = if delayed_pair_increments == 0 { 1 } else { 3 };
        Ok(DiagnosticRequirements {
            samples,
            sample_reads: samples * 2,
            difference_writes: samples - 1,
            difference_reduction_reads: samples - 1,
            symbol_classifications: samples,
            transition_increments: samples - 1,
            delayed_pair_increments,
            matrix_cells_per_scan,
            matrix_scans,
            matrix_cell_reads: matrix_cells_per_scan * matrix_scans,
            matrix_zero_writes: matrix_cells_per_scan * 2,
            workspace_bytes: size_of::<DiagnosticWorkspace<MAX_LEN, SYMBOLS, C, S>>(),
            result_bytes: size_of::<DiagnosticResult<'static, SYMBOLS, C, S>>(),
        })
    }
}

c0nst::c0nst! {
    impl<const MAX_LEN: usize, const SYMBOLS: usize, C: CounterWord, S: DiagnosticWord>
        DiagnosticProfile<MAX_LEN, SYMBOLS, C, S>
    {
        /// Evaluates the complete diagnostic profile using caller-owned `workspace`.
        ///
        /// Returns [`Error::EmptyInput`] or [`Error::CapacityExceeded`] without modifying
        /// `workspace`; on [`Error::ViewContractViolation`], `workspace` contents are unspecified.
        /// The next evaluation does not depend on those contents, so the same `workspace` can be reused.
        #[inline(never)]
        pub c0nst fn evaluate<'a, V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            workspace: &'a mut DiagnosticWorkspace<MAX_LEN, SYMBOLS, C, S>,
        ) -> Result<DiagnosticResult<'a, SYMBOLS, C, S>, Error>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] DiagnosticWord,
        {
            let len = samples.len();
            if len > MAX_LEN {
                return Err(Error::CapacityExceeded);
            }
            let (symbol_slots, _) = workspace.symbols.split_at_mut(len);
            let Some((first_sym, mut sym_rest)) = symbol_slots.split_first_mut() else {
                return Err(Error::EmptyInput);
            };
            let diff_len = len - 1;
            let (diff_slots, _) = workspace.differences.split_at_mut(diff_len);

            let neg_thresh = self.config.negative_outlier_threshold.to_i64();
            let pos_thresh = self.config.positive_outlier_threshold.to_i64();
            let mut negative = OutlierAccumulator::empty();
            let mut positive = OutlierAccumulator::empty();

            let Some(mut previous) = samples.sample(0) else {
                return Err(Error::ViewContractViolation);
            };
            let first_val = previous.to_i64();
            let mut sum = first_val;
            *first_sym = classify_symbol::<SYMBOLS, S>(previous);
            if first_val < neg_thresh {
                negative.observe(0);
            }
            if first_val > pos_thresh {
                positive.observe(0);
            }

            let mut diff_rest = diff_slots;
            let mut index = 1_usize;
            while let ([sym_slot, stail @ ..], [diff_slot, dtail @ ..]) = (sym_rest, diff_rest) {
                let Some(sample) = samples.sample(index) else {
                    return Err(Error::ViewContractViolation);
                };
                let val = sample.to_i64();
                sum += val;
                *sym_slot = classify_symbol::<SYMBOLS, S>(sample);
                if val < neg_thresh {
                    negative.observe(index as u8);
                }
                if val > pos_thresh {
                    positive.observe(index as u8);
                }
                *diff_slot = sample.difference(previous);
                previous = sample;
                sym_rest = stail;
                diff_rest = dtail;
                index += 1;
            }

            let (difference_artifact, _) = workspace.differences.split_at(diff_len);
            let mut differences_c = C::ZERO;
            let mut exceeding_u32 = 0_u32;
            let mut exceeding_c = C::ZERO;
            let mut sum_cubed = 0_i64;
            let mut decreasing = C::ZERO;
            let mut longest_decreasing = C::ZERO;
            let mut previous_difference: Option<i32> = None;
            let mut forecasts_u32 = 0_u32;
            let mut forecasts_c = C::ZERO;
            let mut forecast_absolute_sum = 0_u64;
            let mut forecast_squared_sum = 0_u64;

            let mut d_scan = difference_artifact;
            while let [raw_diff, tail @ ..] = d_scan {
                let difference = <S as crate::sealed::DiagnosticWord>::difference_i32(
                    *raw_diff,
                    crate::sealed::Internal::new(),
                );
                differences_c = differences_c.saturating_add(C::ONE);
                if difference.unsigned_abs() > self.config.pnn_threshold {
                    exceeding_u32 += 1;
                    exceeding_c = exceeding_c.saturating_add(C::ONE);
                }
                let diff_i64 = difference as i64;
                sum_cubed += diff_i64 * diff_i64 * diff_i64;
                if difference < 0 {
                    decreasing = decreasing.saturating_add(C::ONE);
                    if decreasing.to_u64() > longest_decreasing.to_u64() {
                        longest_decreasing = decreasing;
                    }
                } else {
                    decreasing = C::ZERO;
                }
                if let Some(prev_diff) = previous_difference {
                    let magnitude = (difference - prev_diff).unsigned_abs() as u64;
                    forecasts_u32 += 1;
                    forecasts_c = forecasts_c.saturating_add(C::ONE);
                    forecast_absolute_sum += magnitude;
                    forecast_squared_sum += magnitude * magnitude;
                }
                previous_difference = Some(difference);
                d_scan = tail;
            }

            let count_i64 = len as i64;
            let mut above_mean = C::ZERO;
            let mut longest_above_mean = C::ZERO;
            let mut pass2 = 0_usize;
            while pass2 < len {
                let Some(sample) = samples.sample(pass2) else {
                    return Err(Error::ViewContractViolation);
                };
                if sample.to_i64() * count_i64 > sum {
                    above_mean = above_mean.saturating_add(C::ONE);
                    if above_mean.to_u64() > longest_above_mean.to_u64() {
                        longest_above_mean = above_mean;
                    }
                } else {
                    above_mean = C::ZERO;
                }
                pass2 += 1;
            }

            workspace.clear_matrices();
            let (symbol_slice, _) = workspace.symbols.split_at(len);
            let _ = increment_pairs::<SYMBOLS, C>(symbol_slice, 1, &mut workspace.transitions);
            let delayed_pairs_c = increment_pairs::<SYMBOLS, C>(
                symbol_slice,
                self.config.delayed_lag.get() as usize,
                &mut workspace.delayed_pairs,
            );

            let means = match NonZeroU64::new(forecasts_u32 as u64) {
                Some(denominator) => Some(ForecastErrorMeans {
                    absolute: UnsignedRatio {
                        numerator: forecast_absolute_sum,
                        denominator,
                    },
                    // `forecast_absolute_sum < 2^25 < 2^32`, so `<< 32` is exact in `u64`.
                    absolute_fixed: U32F32::from_bits(
                        (forecast_absolute_sum << 32) / denominator.get(),
                    ),
                    squared: UnsignedRatio {
                        numerator: forecast_squared_sum,
                        denominator,
                    },
                }),
                None => None,
            };
            let diff_u32 = diff_len as u32;
            let rate = match NonZeroU64::new(diff_u32 as u64) {
                Some(denominator) => Some(PnnRate {
                    exact: UnsignedRatio {
                        numerator: exceeding_u32 as u64,
                        denominator,
                    },
                    fixed: U16F16::from_bits(
                        (((exceeding_u32 as u64) << 16) / denominator.get()) as u32,
                    ),
                }),
                None => None,
            };
            let mean_cubed_difference = match NonZeroU32::new(diff_u32) {
                Some(denominator) => Some(SignedRatio {
                    numerator: sum_cubed,
                    denominator,
                }),
                None => None,
            };
            let (motif_entropy, transition_structure) =
                transition_features::<SYMBOLS, C>(&workspace.transitions, diff_u32, differences_c);
            let lagged_mutual_information = mutual_information::<SYMBOLS, C>(
                &workspace.delayed_pairs,
                self.config.delayed_lag,
                delayed_pairs_c,
            );

            let (differences, _) = workspace.differences.split_at(diff_len);
            let (symbols, _) = workspace.symbols.split_at(len);
            Ok(DiagnosticResult {
                samples: NonZeroU16::MIN.saturating_add((len - 1) as u16),
                local_forecast_error: LocalForecastError {
                    forecasts: forecasts_c,
                    absolute_error_sum: forecast_absolute_sum,
                    squared_error_sum: forecast_squared_sum,
                    means,
                    quality: Quality::Complete,
                },
                pnn_change_rate: PnnChangeRate {
                    threshold: self.config.pnn_threshold,
                    differences: differences_c,
                    exceeding: exceeding_c,
                    rate,
                    quality: Quality::Complete,
                },
                long_stretches: LongStretches {
                    above_mean_samples: longest_above_mean,
                    decreasing_transitions: longest_decreasing,
                    quality: Quality::Complete,
                },
                time_reversal_asymmetry: TimeReversalAsymmetry {
                    differences: differences_c,
                    sum_cubed_differences: sum_cubed,
                    mean_cubed_difference,
                    quality: Quality::Complete,
                },
                motif_entropy,
                lagged_mutual_information,
                transition_structure,
                outlier_timings: OutlierTimings {
                    negative_threshold: self.config.negative_outlier_threshold,
                    positive_threshold: self.config.positive_outlier_threshold,
                    negative: negative.finish(),
                    positive: positive.finish(),
                    quality: Quality::Complete,
                },
                artifacts: DiagnosticArtifacts {
                    differences,
                    symbols,
                    transitions: &workspace.transitions,
                    delayed_pairs: &workspace.delayed_pairs,
                },
            })
        }
    }
}

c0nst::c0nst! {
    c0nst fn classify_symbol<const SYMBOLS: usize, S: [c0nst] DiagnosticWord>(sample: S) -> u8 {
        let biased = crate::sealed::DiagnosticWord::domain_offset(
            sample,
            crate::sealed::Internal::new(),
        );
        (biased.wrapping_mul(SYMBOLS as u32) >> S::BITS) as u8
    }

    c0nst fn increment_pairs<const SYMBOLS: usize, C: [c0nst] CounterWord>(
        symbols: &[u8],
        lag: usize,
        matrix: &mut [[C; SYMBOLS]; SYMBOLS],
    ) -> C {
        if symbols.len() <= lag {
            return C::ZERO;
        }
        let pairs = symbols.len() - lag;
        let (mut left_rest, _) = symbols.split_at(pairs);
        let (_, mut right_rest) = symbols.split_at(lag);
        let mut count = C::ZERO;
        while let ([from, ltail @ ..], [to, rtail @ ..]) = (left_rest, right_rest) {
            let from_idx = *from as usize;
            let to_idx = *to as usize;
            if from_idx < SYMBOLS && to_idx < SYMBOLS {
                let (_, rows_from) = matrix.split_at_mut(from_idx);
                if let [row, ..] = rows_from {
                    let (_, cells_from) = row.split_at_mut(to_idx);
                    if let [cell, ..] = cells_from {
                        *cell = cell.saturating_add(C::ONE);
                    }
                }
            }
            count = count.saturating_add(C::ONE);
            left_rest = ltail;
            right_rest = rtail;
        }
        count
    }

    // Inline into `evaluate` so narrowed counts store directly into the returned result.
    #[inline(always)]
    c0nst fn transition_features<const SYMBOLS: usize, C: [c0nst] CounterWord>(
        matrix: &[[C; SYMBOLS]; SYMBOLS],
        transitions_u32: u32,
        transitions_c: C,
    ) -> (MotifEntropy<C>, TransitionStructure<C>) {
        let mut occupied = C::ZERO;
        let mut self_transitions = C::ZERO;
        let mut upward = C::ZERO;
        let mut downward = C::ZERO;
        let mut strongest: Option<TransitionEdge<C>> = None;
        let mut strongest_count = 0_u32;
        let mut weighted_logs = 0_u64;

        let mut from = 0_usize;
        let mut rows_rest: &[[C; SYMBOLS]] = matrix;
        while let [row, rtail @ ..] = rows_rest {
            let mut to = 0_usize;
            let mut cols_rest: &[C] = row;
            while let [cell, ctail @ ..] = cols_rest {
                let cell = *cell;
                if let Some(nz_cell) = cell.into_nonzero() {
                    let count = cell.to_u64() as u32;
                    occupied = occupied.saturating_add(C::ONE);
                    if from == to {
                        self_transitions = self_transitions.saturating_add(cell);
                    } else if to > from {
                        upward = upward.saturating_add(cell);
                    } else {
                        downward = downward.saturating_add(cell);
                    }
                    if count > strongest_count {
                        strongest_count = count;
                        strongest = Some(TransitionEdge {
                            from: from as u8,
                            to: to as u8,
                            count: nz_cell,
                        });
                    }
                    weighted_logs += (count as u64) * (log2_q16_u32(count) as u64);
                }
                to += 1;
                cols_rest = ctail;
            }
            from += 1;
            rows_rest = rtail;
        }

        let total_nz = NonZeroU64::new(transitions_u32 as u64);
        let distribution = match (occupied.into_nonzero(), total_nz) {
            (Some(occupied_motifs), Some(denominator)) => {
                // `log2_q16_u32` is monotone, so `transitions * log2(transitions) >= weighted_logs`.
                let total = denominator.get();
                let scaled = total * (log2_q16_u32(transitions_u32) as u64) - weighted_logs;
                Some(MotifDistribution {
                    occupied_motifs,
                    entropy_bits: U16F16::from_bits((scaled / denominator.get()) as u32),
                })
            }
            _ => None,
        };
        let self_transition_rate = match total_nz {
            Some(denominator) => Some(UnsignedRatio {
                numerator: self_transitions.to_u64(),
                denominator,
            }),
            None => None,
        };
        (
            MotifEntropy {
                motifs: transitions_c,
                distribution,
                quality: Quality::Approximate,
            },
            TransitionStructure {
                transitions: transitions_c,
                self_transitions,
                upward_transitions: upward,
                downward_transitions: downward,
                occupied_edges: occupied,
                strongest_edge: strongest,
                self_transition_rate,
                quality: Quality::Complete,
            },
        )
    }

    // Inline into `evaluate` so narrowed counts store directly into the returned result.
    #[inline(always)]
    c0nst fn mutual_information<const SYMBOLS: usize, C: [c0nst] CounterWord>(
        matrix: &[[C; SYMBOLS]; SYMBOLS],
        lag: NonZeroU8,
        pairs_c: C,
    ) -> LaggedHistogramMutualInformation<C> {
        let (Some(nonzero_pairs_c), Some(pairs_nz)) = (
            pairs_c.into_nonzero(),
            NonZeroU64::new(pairs_c.to_u64()),
        ) else {
            return LaggedHistogramMutualInformation {
                lag,
                estimate: None,
                quality: Quality::Approximate,
            };
        };
        let pairs = pairs_nz.get() as u32;
        let mut rows = [0_u32; SYMBOLS];
        let mut columns = [0_u32; SYMBOLS];

        let mut m_rest: &[[C; SYMBOLS]] = matrix;
        let mut r_rest: &mut [u32] = &mut rows;
        while let ([row, mtail @ ..], [row_total, rtail @ ..]) = (m_rest, r_rest) {
            let mut row_rest: &[C] = row;
            let mut c_rest: &mut [u32] = &mut columns;
            while let ([cell, ctail @ ..], [col_total, col_tail @ ..]) = (row_rest, c_rest) {
                let count = cell.to_u64() as u32;
                *row_total += count;
                *col_total += count;
                row_rest = ctail;
                c_rest = col_tail;
            }
            m_rest = mtail;
            r_rest = rtail;
        }

        let mut r_log_rest: &mut [u32] = &mut rows;
        while let [total, tail @ ..] = r_log_rest {
            *total = log2_q16_u32(*total);
            r_log_rest = tail;
        }
        let mut c_log_rest: &mut [u32] = &mut columns;
        while let [total, tail @ ..] = c_log_rest {
            *total = log2_q16_u32(*total);
            c_log_rest = tail;
        }

        let total_log = log2_q16_u32(pairs) as i64;
        let mut weighted = 0_i64;
        let mut m_scan: &[[C; SYMBOLS]] = matrix;
        let mut r_scan: &[u32] = &rows;
        while let ([row, mtail @ ..], [row_log, rtail @ ..]) = (m_scan, r_scan) {
            let mut row_rest: &[C] = row;
            let mut c_scan: &[u32] = &columns;
            while let ([cell, ctail @ ..], [col_log, col_tail @ ..]) = (row_rest, c_scan) {
                let count = cell.to_u64() as u32;
                if count != 0 {
                    let term = (log2_q16_u32(count) as i64) + total_log
                        - (*row_log as i64)
                        - (*col_log as i64);
                    weighted += term * (count as i64);
                }
                row_rest = ctail;
                c_scan = col_tail;
            }
            m_scan = mtail;
            r_scan = rtail;
        }

        let quotient = (weighted.unsigned_abs() / pairs_nz.get()) as i32;
        let bits = if weighted < 0 { -quotient } else { quotient };
        LaggedHistogramMutualInformation {
            lag,
            estimate: Some(MutualInformationEstimate {
                pairs: nonzero_pairs_c,
                bits: I16F16::from_bits(bits),
            }),
            quality: Quality::Approximate,
        }
    }
}

#[cfg(test)]
mod tests {
    use const_fixed::types::{I16F16, U16F16, U32F32};
    use core::cell::Cell;
    use core::mem::size_of;
    use core::num::NonZeroU64;

    use super::{
        DiagnosticConfig, DiagnosticProfile, DiagnosticResult, DiagnosticWord, DiagnosticWorkspace,
        MAX_PROVEN_DIAGNOSTIC_SAMPLES, OutlierTiming, capacities_are_valid,
        diagnostic_cube_sum_bits, diagnostic_fields, diagnostic_residual_square_sum_bits,
        diagnostic_word_admits, unsigned_ratio_as,
    };
    use crate::arithmetic::UnsignedRatio;
    use crate::metadata::{DIAGNOSTIC_FIELDS, Representation};
    use crate::policy::CounterWord;
    use crate::sample::SampleWord;
    use crate::view::SampleView;
    use crate::{Error, Quality};
    use const_fixed::types::extra::{U0, U3, U4, U5, U8, U12, U16};
    use const_fixed::{FixedI8, FixedI16, FixedU8, FixedU16};

    const fn ratio(numerator: u64, denominator: u64) -> UnsignedRatio {
        UnsignedRatio {
            numerator,
            denominator: NonZeroU64::new(denominator).unwrap(),
        }
    }

    fn oracle_symbol<const SYMBOLS: usize, S: SampleWord>(x: S) -> usize {
        let offset = i128::from(x.to_i64()) - i128::from(S::MIN.to_i64());
        usize::try_from((offset * SYMBOLS as i128) >> S::BITS).unwrap()
    }

    fn oracle_entropy(counts: impl Iterator<Item = u64>, total: usize) -> f64 {
        counts
            .filter(|&c| c != 0)
            .map(|c| {
                let p = c as f64 / total as f64;
                -p * p.log2()
            })
            .sum()
    }

    fn oracle_mi(joint: &[std::vec::Vec<u64>], pairs: usize) -> f64 {
        let rows: std::vec::Vec<u64> = joint.iter().map(|r| r.iter().sum()).collect();
        let cols: std::vec::Vec<u64> = (0..joint.len())
            .map(|t| joint.iter().map(|r| r[t]).sum())
            .collect();
        let n = pairs as f64;
        let mut out = 0.0;
        for (f, row) in joint.iter().enumerate() {
            for (t, &c) in row.iter().enumerate() {
                if c != 0 {
                    let p = c as f64 / n;
                    let indep = rows[f] as f64 * cols[t] as f64 / (n * n);
                    out += p * (p / indep).log2();
                }
            }
        }
        out
    }

    fn assert_timing(actual: OutlierTiming, expected: &[usize]) {
        assert_eq!(usize::from(actual.events), expected.len());
        let sum: u64 = expected.iter().map(|&i| i as u64).sum();
        assert_eq!(actual.index_sum, sum);
        match expected {
            [] => assert_eq!(actual.span, None),
            [first, .., last] | [first @ last] => {
                let span = actual.span.unwrap();
                assert_eq!(
                    (usize::from(span.first_index), usize::from(span.last_index)),
                    (*first, *last)
                );
                assert_eq!(
                    (span.mean_index.numerator, span.mean_index.denominator.get()),
                    (sum, expected.len() as u64)
                );
            }
        }
        if expected.len() < 2 {
            assert_eq!(actual.intervals, None);
        } else {
            let iv = actual.intervals.unwrap();
            let longest = expected.windows(2).map(|p| p[1] - p[0]).max().unwrap();
            assert_eq!(usize::from(iv.longest.get()), longest);
            assert_eq!(
                (iv.mean.numerator, iv.mean.denominator.get()),
                (
                    (expected[expected.len() - 1] - expected[0]) as u64,
                    expected.len() as u64 - 1
                )
            );
        }
    }

    fn check_window_in<
        const MAX_LEN: usize,
        const SYMBOLS: usize,
        C: CounterWord,
        S: DiagnosticWord,
    >(
        profile: &DiagnosticProfile<MAX_LEN, SYMBOLS, C, S>,
        samples: &[S],
        workspace: &mut DiagnosticWorkspace<MAX_LEN, SYMBOLS, C, S>,
    ) {
        let config = profile.config();
        let lag = usize::from(config.delayed_lag().get());
        let actual = profile.evaluate(samples, workspace).unwrap();
        let values = actual.values();
        assert_eq!(values.samples, actual.samples);
        assert_eq!(values.local_forecast_error, actual.local_forecast_error);
        assert_eq!(values.pnn_change_rate, actual.pnn_change_rate);
        assert_eq!(values.long_stretches, actual.long_stretches);
        assert_eq!(
            values.time_reversal_asymmetry,
            actual.time_reversal_asymmetry
        );
        assert_eq!(values.motif_entropy, actual.motif_entropy);
        assert_eq!(
            values.lagged_mutual_information,
            actual.lagged_mutual_information
        );
        assert_eq!(values.transition_structure, actual.transition_structure);
        assert_eq!(values.outlier_timings, actual.outlier_timings);

        assert_eq!(actual.local_forecast_error.quality, Quality::Complete);
        assert_eq!(actual.pnn_change_rate.quality, Quality::Complete);
        assert_eq!(actual.long_stretches.quality, Quality::Complete);
        assert_eq!(actual.time_reversal_asymmetry.quality, Quality::Complete);
        assert_eq!(actual.motif_entropy.quality, Quality::Approximate);
        assert_eq!(
            actual.lagged_mutual_information.quality,
            Quality::Approximate
        );
        assert_eq!(actual.transition_structure.quality, Quality::Complete);
        assert_eq!(actual.outlier_timings.quality, Quality::Complete);

        let x: std::vec::Vec<i128> = samples.iter().map(|v| i128::from(v.to_i64())).collect();
        let n = x.len();
        let diffs: std::vec::Vec<i128> = x.windows(2).map(|p| p[1] - p[0]).collect();
        let art_diffs: std::vec::Vec<i128> = actual
            .artifacts
            .differences
            .iter()
            .map(|&d| i128::from(d.into()))
            .collect();
        assert_eq!(art_diffs, diffs);

        let syms: std::vec::Vec<u8> = samples
            .iter()
            .map(|&v| u8::try_from(oracle_symbol::<SYMBOLS, S>(v)).unwrap())
            .collect();
        assert_eq!(actual.artifacts.symbols, syms);

        let mut trans = std::vec![std::vec![0_u64; SYMBOLS]; SYMBOLS];
        for pair in syms.windows(2) {
            trans[usize::from(pair[0])][usize::from(pair[1])] += 1;
        }
        let mut delayed = std::vec![std::vec![0_u64; SYMBOLS]; SYMBOLS];
        for i in 0..n.saturating_sub(lag) {
            delayed[usize::from(syms[i])][usize::from(syms[i + lag])] += 1;
        }
        let to_vec = |m: &[[C; SYMBOLS]; SYMBOLS]| -> std::vec::Vec<std::vec::Vec<u64>> {
            m.iter()
                .map(|r| r.iter().map(|c| c.to_u64()).collect())
                .collect()
        };
        assert_eq!(to_vec(actual.artifacts.transitions), trans);
        assert_eq!(to_vec(actual.artifacts.delayed_pairs), delayed);
        assert_eq!(usize::from(actual.samples.get()), n);

        let exceeding = diffs
            .iter()
            .filter(|d| d.unsigned_abs() > u128::from(config.pnn_threshold()))
            .count() as u64;
        assert_eq!(actual.pnn_change_rate.threshold, config.pnn_threshold());
        assert_eq!(actual.pnn_change_rate.exceeding.to_u64(), exceeding);
        assert_eq!(
            actual.pnn_change_rate.differences.to_u64(),
            diffs.len() as u64
        );
        match actual.pnn_change_rate.rate {
            None => assert!(diffs.is_empty()),
            Some(rate) => {
                assert_eq!(
                    (rate.exact.numerator, rate.exact.denominator.get()),
                    (exceeding, diffs.len() as u64)
                );
                assert_eq!(
                    u128::from(rate.fixed.to_bits()),
                    (u128::from(exceeding) << 16) / diffs.len() as u128
                );
            }
        }

        let residuals: std::vec::Vec<u128> = x
            .windows(3)
            .map(|w| (w[2] - 2 * w[1] + w[0]).unsigned_abs())
            .collect();
        let abs_sum: u128 = residuals.iter().sum();
        let sq_sum: u128 = residuals.iter().map(|r| r * r).sum();
        assert_eq!(
            actual.local_forecast_error.forecasts.to_u64(),
            residuals.len() as u64
        );
        assert_eq!(
            u128::from(actual.local_forecast_error.absolute_error_sum),
            abs_sum
        );
        assert_eq!(
            u128::from(actual.local_forecast_error.squared_error_sum),
            sq_sum
        );
        match actual.local_forecast_error.means {
            None => assert!(residuals.is_empty()),
            Some(means) => {
                let fc = residuals.len() as u64;
                assert_eq!(u128::from(means.absolute.numerator), abs_sum);
                assert_eq!(means.absolute.denominator.get(), fc);
                assert_eq!(u128::from(means.squared.numerator), sq_sum);
                assert_eq!(means.squared.denominator.get(), fc);
                assert_eq!(
                    u128::from(means.absolute_fixed.to_bits()),
                    (abs_sum << 32) / u128::from(fc)
                );
            }
        }

        let total: i128 = x.iter().sum();
        let (mut above, mut best_above) = (0_u64, 0_u64);
        for &v in &x {
            if v * (n as i128) > total {
                above += 1;
                best_above = best_above.max(above);
            } else {
                above = 0;
            }
        }
        let (mut dec, mut best_dec) = (0_u64, 0_u64);
        for &d in &diffs {
            if d < 0 {
                dec += 1;
                best_dec = best_dec.max(dec);
            } else {
                dec = 0;
            }
        }
        assert_eq!(
            actual.long_stretches.above_mean_samples.to_u64(),
            best_above
        );
        assert_eq!(
            actual.long_stretches.decreasing_transitions.to_u64(),
            best_dec
        );

        let cubes: i128 = diffs.iter().map(|d| d * d * d).sum();
        assert_eq!(
            actual.time_reversal_asymmetry.differences.to_u64(),
            diffs.len() as u64
        );
        assert_eq!(
            i128::from(actual.time_reversal_asymmetry.sum_cubed_differences),
            cubes
        );
        assert_eq!(
            actual
                .time_reversal_asymmetry
                .mean_cubed_difference
                .map(|m| (i128::from(m.numerator), m.denominator.get())),
            (!diffs.is_empty()).then_some((cubes, diffs.len() as u32))
        );

        let mut strongest: Option<(u8, u8, u64)> = None;
        let (mut self_t, mut up_t, mut down_t, mut occ) = (0_u64, 0_u64, 0_u64, 0_u64);
        for (f, row) in trans.iter().enumerate() {
            for (t, &c) in row.iter().enumerate() {
                if c != 0 {
                    occ += 1;
                    if f == t {
                        self_t += c;
                    } else if t > f {
                        up_t += c;
                    } else {
                        down_t += c;
                    }
                    if c > strongest.map_or(0, |e| e.2) {
                        strongest = Some((f as u8, t as u8, c));
                    }
                }
            }
        }
        let st = actual.transition_structure;
        assert_eq!(st.transitions.to_u64(), diffs.len() as u64);
        assert_eq!(
            (
                st.self_transitions.to_u64(),
                st.upward_transitions.to_u64(),
                st.downward_transitions.to_u64(),
                st.occupied_edges.to_u64(),
            ),
            (self_t, up_t, down_t, occ)
        );
        assert_eq!(
            st.strongest_edge
                .map(|e| (e.from, e.to, C::nonzero_get(e.count).to_u64())),
            strongest
        );
        assert_eq!(
            st.self_transition_rate
                .map(|r| (r.numerator, r.denominator.get())),
            (!diffs.is_empty()).then_some((self_t, diffs.len() as u64))
        );

        assert_eq!(actual.motif_entropy.motifs.to_u64(), diffs.len() as u64);
        if n >= 2 {
            let dist = actual.motif_entropy.distribution.unwrap();
            assert_eq!(C::nonzero_get(dist.occupied_motifs).to_u64(), occ);
            let expected = oracle_entropy(trans.iter().flatten().copied(), n - 1);
            let got = dist.entropy_bits.to_num::<f64>();
            assert!((got - expected).abs() < 4.0 / 65_536.0, "{got} {expected}");
        } else {
            assert_eq!(actual.motif_entropy.distribution, None);
        }

        assert_eq!(actual.lagged_mutual_information.lag, config.delayed_lag());
        if n > lag {
            let est = actual.lagged_mutual_information.estimate.unwrap();
            assert_eq!(C::nonzero_get(est.pairs).to_u64(), (n - lag) as u64);
            let expected = oracle_mi(&delayed, n - lag);
            let got = est.bits.to_num::<f64>();
            assert!((got - expected).abs() < 6.0 / 65_536.0, "{got} {expected}");
        } else {
            assert_eq!(actual.lagged_mutual_information.estimate, None);
        }

        assert_eq!(
            actual.outlier_timings.negative_threshold,
            config.negative_outlier_threshold()
        );
        assert_eq!(
            actual.outlier_timings.positive_threshold,
            config.positive_outlier_threshold()
        );
        let low = i128::from(config.negative_outlier_threshold().to_i64());
        let high = i128::from(config.positive_outlier_threshold().to_i64());
        let neg: std::vec::Vec<usize> = (0..n).filter(|&i| x[i] < low).collect();
        let pos: std::vec::Vec<usize> = (0..n).filter(|&i| x[i] > high).collect();
        assert_timing(actual.outlier_timings.negative, &neg);
        assert_timing(actual.outlier_timings.positive, &pos);
    }

    fn check_window<
        const MAX_LEN: usize,
        const SYMBOLS: usize,
        C: CounterWord,
        S: DiagnosticWord,
    >(
        profile: &DiagnosticProfile<MAX_LEN, SYMBOLS, C, S>,
        samples: &[S],
    ) {
        let mut workspace = DiagnosticWorkspace::default();
        check_window_in(profile, samples, &mut workspace);
    }

    #[test]
    fn unsigned_ratio_conversions_cover_all_types_and_overflows() {
        assert_eq!(unsigned_ratio_as::<u8>(ratio(7, 2)), Ok(3));
        assert_eq!(unsigned_ratio_as::<u16>(ratio(7, 2)), Ok(3));
        assert_eq!(unsigned_ratio_as::<u32>(ratio(7, 2)), Ok(3));
        assert_eq!(unsigned_ratio_as::<u64>(ratio(7, 2)), Ok(3));
        assert_eq!(unsigned_ratio_as::<usize>(ratio(7, 2)), Ok(3));
        assert_eq!(unsigned_ratio_as::<u128>(ratio(7, 2)), Ok(3));
        assert_eq!(
            unsigned_ratio_as::<U16F16>(ratio(3, 2)),
            Ok(U16F16::from_num(1.5))
        );
        assert_eq!(
            unsigned_ratio_as::<U32F32>(ratio(3, 2)),
            Ok(U32F32::from_num(1.5))
        );
        assert_eq!(unsigned_ratio_as::<f32>(ratio(3, 2)), Ok(1.5));
        assert_eq!(unsigned_ratio_as::<f64>(ratio(3, 2)), Ok(1.5));

        // Representable quotients whose raw operands exceed the output type.
        assert_eq!(unsigned_ratio_as::<u8>(ratio(32_640, 256)), Ok(127));
        assert_eq!(unsigned_ratio_as::<u16>(ratio(100_000, 100)), Ok(1_000));
        assert_eq!(
            unsigned_ratio_as::<U16F16>(ratio(100_000, 100)),
            Ok(U16F16::from_num(1_000))
        );
        assert_eq!(
            unsigned_ratio_as::<u32>(ratio(5_000_000_000, 200)),
            Ok(25_000_000)
        );
        assert_eq!(
            unsigned_ratio_as::<U32F32>(ratio(5_000_000_000, 200)),
            Ok(U32F32::from_num(25_000_000))
        );

        // Exact max-value boundaries and non-exact / carry-bit fixed-point truncation.
        assert_eq!(unsigned_ratio_as::<u8>(ratio(255, 1)), Ok(u8::MAX));
        assert_eq!(unsigned_ratio_as::<u16>(ratio(65_535, 1)), Ok(u16::MAX));
        assert_eq!(
            unsigned_ratio_as::<u32>(ratio(u64::from(u32::MAX), 1)),
            Ok(u32::MAX)
        );
        assert_eq!(unsigned_ratio_as::<u64>(ratio(u64::MAX, 1)), Ok(u64::MAX));
        assert_eq!(
            unsigned_ratio_as::<U16F16>(ratio(1, 3)),
            Ok(U16F16::from_bits(0x5555))
        );
        assert_eq!(
            unsigned_ratio_as::<U32F32>(ratio(1, 3)),
            Ok(U32F32::from_bits(0x5555_5555))
        );
        assert_eq!(
            unsigned_ratio_as::<U16F16>(ratio(u64::MAX - 1, u64::MAX)),
            Ok(U16F16::from_bits(0xFFFF))
        );
        assert_eq!(
            unsigned_ratio_as::<U32F32>(ratio(u64::MAX - 1, u64::MAX)),
            Ok(U32F32::from_bits(0xFFFF_FFFF))
        );

        // Quotient overflows.
        assert_eq!(unsigned_ratio_as::<u8>(ratio(256, 1)), Err(Error::Overflow));
        assert_eq!(
            unsigned_ratio_as::<u16>(ratio(1 << 16, 1)),
            Err(Error::Overflow)
        );
        assert_eq!(
            unsigned_ratio_as::<U16F16>(ratio(1 << 16, 1)),
            Err(Error::Overflow)
        );
        assert_eq!(
            unsigned_ratio_as::<u32>(ratio(1 << 32, 1)),
            Err(Error::Overflow)
        );
        assert_eq!(
            unsigned_ratio_as::<U32F32>(ratio(1 << 32, 1)),
            Err(Error::Overflow)
        );
        #[cfg(not(target_pointer_width = "64"))]
        assert_eq!(
            unsigned_ratio_as::<usize>(ratio(u64::MAX, 1)),
            Err(Error::Overflow)
        );
    }

    #[test]
    fn validators_requirements_and_descriptors_enforce_bounds() {
        assert_eq!(diagnostic_cube_sum_bits(8), 33);
        assert_eq!(diagnostic_cube_sum_bits(16), 57);
        assert_eq!(diagnostic_residual_square_sum_bits(8), 26);
        assert_eq!(diagnostic_residual_square_sum_bits(16), 42);
        assert!(!diagnostic_word_admits(0));
        assert!(diagnostic_word_admits(8));
        assert!(diagnostic_word_admits(16));
        assert!(!diagnostic_word_admits(32));

        assert!(capacities_are_valid::<2, 2, u8>());
        assert!(capacities_are_valid::<256, 8, u8>());
        assert!(!capacities_are_valid::<0, 8, u8>());
        assert!(!capacities_are_valid::<1, 4, u8>());
        assert!(!capacities_are_valid::<257, 8, u16>());
        assert!(!capacities_are_valid::<16, 1, u8>());
        assert!(!capacities_are_valid::<16, 3, u8>());
        assert!(!capacities_are_valid::<16, 512, u8>());

        assert_eq!(
            DiagnosticConfig::new(0, 0, -1_i16, 1),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            DiagnosticConfig::new(256, 1, 0_u8, 255),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            DiagnosticConfig::new(65_536, 1, -1_i16, 1),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            DiagnosticConfig::new(0, 1, 5_i16, 4),
            Err(Error::InvalidConfiguration)
        );
        assert!(DiagnosticConfig::new(255, 255, 10_u8, 10).is_ok());
        assert!(DiagnosticConfig::new(65_535, 255, 0_i16, 0).is_ok());

        let cfg = DiagnosticConfig::new(10, 4, -5_i16, 5).unwrap();
        assert_eq!(
            DiagnosticProfile::<4, 4, u8, i16>::new(cfg),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            DiagnosticProfile::<0, 4, u8, i16>::new(cfg),
            Err(Error::InvalidConfiguration)
        );
        let profile = DiagnosticProfile::<16, 4, u8, i16>::new(cfg).unwrap();
        assert_eq!(profile.config(), cfg);
        assert_eq!(profile.requirements(0), Err(Error::EmptyInput));
        assert_eq!(profile.requirements(17), Err(Error::CapacityExceeded));

        let short_req = profile.requirements(4).unwrap();
        assert_eq!(short_req.samples, 4);
        assert_eq!(short_req.sample_reads, 8);
        assert_eq!(short_req.difference_writes, 3);
        assert_eq!(short_req.difference_reduction_reads, 3);
        assert_eq!(short_req.symbol_classifications, 4);
        assert_eq!(short_req.transition_increments, 3);
        assert_eq!(short_req.delayed_pair_increments, 0);
        assert_eq!(short_req.matrix_cells_per_scan, 16);
        assert_eq!(short_req.matrix_scans, 1);
        assert_eq!(short_req.matrix_cell_reads, 16);
        assert_eq!(short_req.matrix_zero_writes, 32);
        assert_eq!(
            short_req.workspace_bytes,
            size_of::<DiagnosticWorkspace<16, 4, u8, i16>>()
        );
        assert_eq!(
            short_req.result_bytes,
            size_of::<DiagnosticResult<'static, 4, u8, i16>>()
        );

        let long_req = profile.requirements(10).unwrap();
        assert_eq!(long_req.samples, 10);
        assert_eq!(long_req.sample_reads, 20);
        assert_eq!(long_req.difference_writes, 9);
        assert_eq!(long_req.difference_reduction_reads, 9);
        assert_eq!(long_req.symbol_classifications, 10);
        assert_eq!(long_req.transition_increments, 9);
        assert_eq!(long_req.delayed_pair_increments, 6);
        assert_eq!(long_req.matrix_cells_per_scan, 16);
        assert_eq!(long_req.matrix_scans, 3);
        assert_eq!(long_req.matrix_cell_reads, 48);
        assert_eq!(long_req.matrix_zero_writes, 32);

        let mut expected_fields = DIAGNOSTIC_FIELDS;
        expected_fields[5].minimum_samples = 5;
        assert_eq!(profile.descriptor().fields, expected_fields);
        assert_eq!(
            diagnostic_fields::<u8>()[0].id,
            "org.krabilorean/window/diagnostic/local-linear-forecast-error/u8/v1"
        );
        assert_eq!(
            diagnostic_fields::<i8>()[1].id,
            "org.krabilorean/window/diagnostic/pnn-strict-change-rate/i8/v1"
        );
        assert_eq!(
            diagnostic_fields::<u16>()[7].id,
            "org.krabilorean/window/diagnostic/outlier-timing/strict-threshold-u16/v1"
        );
    }

    #[test]
    fn all_admitted_words_and_counter_widths_match_oracles() {
        fn run_word<C: CounterWord, S: DiagnosticWord>() {
            let min = S::MIN.to_i64();
            let max = S::MAX.to_i64();
            let span = (max - min) as u32;
            let low = S::try_from_i64(min + (span as i64) / 4).unwrap();
            let high = S::try_from_i64(max - (span as i64) / 4).unwrap();
            let cfg = DiagnosticConfig::new(span / 4, 3, low, high).unwrap();
            let profile =
                DiagnosticProfile::<MAX_PROVEN_DIAGNOSTIC_SAMPLES, 4, C, S>::new(cfg).unwrap();
            let mid = S::try_from_i64((min + max) / 2).unwrap();

            for len in [1_usize, 2, 3, 4, 5, 17, 256] {
                let constant = std::vec![mid; len];
                check_window(&profile, &constant);
                let alt: std::vec::Vec<S> = (0..len)
                    .map(|i| if i % 2 == 0 { S::MIN } else { S::MAX })
                    .collect();
                check_window(&profile, &alt);
                let ramp: std::vec::Vec<S> = (0..len)
                    .map(|i| {
                        let step = if len == 1 {
                            0
                        } else {
                            (span as i64) * (i as i64) / ((len - 1) as i64)
                        };
                        S::try_from_i64(min + step).unwrap()
                    })
                    .collect();
                check_window(&profile, &ramp);
                let desc: std::vec::Vec<S> = ramp.iter().copied().rev().collect();
                check_window(&profile, &desc);
            }
            // Non-monotone outlier gaps exercising both shorter and longer intervals.
            let irregular = [
                S::MIN,
                S::MIN,
                mid,
                mid,
                S::MIN,
                S::MAX,
                mid,
                S::MAX,
                S::MAX,
            ];
            check_window(&profile, &irregular);
        }

        run_word::<u8, i8>();
        run_word::<u8, i16>();
        run_word::<u8, u8>();
        run_word::<u8, u16>();
        run_word::<u16, i16>();
        run_word::<u32, i16>();
        run_word::<u64, i16>();
        run_word::<u8, FixedI8<U4>>();
        run_word::<u8, FixedI16<U8>>();
        run_word::<u8, FixedU8<U8>>();
        run_word::<u16, FixedU16<U0>>();
        run_word::<u32, FixedI16<U16>>();
    }

    #[test]
    fn fixed_point_words_match_their_integer_words_bit_for_bit() {
        fn run<I: DiagnosticWord, F: DiagnosticWord>() {
            let span = (I::MAX.to_i64() - I::MIN.to_i64()) as u32;
            let low = I::MIN.to_i64() + i64::from(span / 4);
            let high = I::MAX.to_i64() - i64::from(span / 4);
            let int_profile = DiagnosticProfile::<64, 8, u16, I>::new(
                DiagnosticConfig::new(
                    span / 8,
                    2,
                    I::try_from_i64(low).unwrap(),
                    I::try_from_i64(high).unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
            let fixed_profile = DiagnosticProfile::<64, 8, u16, F>::new(
                DiagnosticConfig::new(
                    span / 8,
                    2,
                    F::try_from_i64(low).unwrap(),
                    F::try_from_i64(high).unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
            let mut state = 0x9E37_79B9_u32;
            for len in [1_usize, 2, 3, 7, 33, 64] {
                let raw: std::vec::Vec<i64> = (0..len)
                    .map(|_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        I::MIN.to_i64() + i64::from(state >> 8) % (i64::from(span) + 1)
                    })
                    .collect();
                let ints: std::vec::Vec<I> =
                    raw.iter().map(|&x| I::try_from_i64(x).unwrap()).collect();
                let fixeds: std::vec::Vec<F> =
                    raw.iter().map(|&x| F::try_from_i64(x).unwrap()).collect();
                let mut int_workspace = DiagnosticWorkspace::new();
                let mut fixed_workspace = DiagnosticWorkspace::new();
                let int_result = int_profile.evaluate(&ints[..], &mut int_workspace);
                let fixed_result = fixed_profile.evaluate(&fixeds[..], &mut fixed_workspace);
                match (int_result, fixed_result) {
                    (Ok(a), Ok(b)) => {
                        let (a, b) = (a.values(), b.values());
                        assert_eq!(a.samples, b.samples, "len {len}");
                        assert_eq!(a.local_forecast_error, b.local_forecast_error, "len {len}");
                        assert_eq!(a.pnn_change_rate, b.pnn_change_rate, "len {len}");
                        assert_eq!(a.long_stretches, b.long_stretches, "len {len}");
                        assert_eq!(
                            a.time_reversal_asymmetry, b.time_reversal_asymmetry,
                            "len {len}"
                        );
                        assert_eq!(a.motif_entropy, b.motif_entropy, "len {len}");
                        assert_eq!(
                            a.lagged_mutual_information, b.lagged_mutual_information,
                            "len {len}"
                        );
                        assert_eq!(a.transition_structure, b.transition_structure, "len {len}");
                        let (x, y) = (a.outlier_timings, b.outlier_timings);
                        assert_eq!(
                            (x.negative_threshold.to_i64(), x.positive_threshold.to_i64()),
                            (y.negative_threshold.to_i64(), y.positive_threshold.to_i64()),
                            "len {len}"
                        );
                        assert_eq!(
                            (x.negative, x.positive),
                            (y.negative, y.positive),
                            "len {len}"
                        );
                        assert_eq!(x.quality, y.quality, "len {len}");
                    }
                    (Err(a), Err(b)) => assert_eq!(a, b, "len {len}"),
                    (a, b) => panic!("len {len}: {:?} against {:?}", a.err(), b.err()),
                }
            }
        }
        run::<i8, FixedI8<U3>>();
        run::<i16, FixedI16<U12>>();
        run::<u8, FixedU8<U8>>();
        run::<u16, FixedU16<U5>>();
    }

    #[test]
    fn fixed_point_descriptors_carry_the_word_and_its_scale() {
        let fields = diagnostic_fields::<FixedI16<U8>>();
        assert_eq!(
            fields[0].id,
            "org.krabilorean/window/diagnostic/local-linear-forecast-error/i16q8/v1"
        );
        assert_eq!(
            fields[0].representation,
            Representation::UnsignedRatioQ { fractional_bits: 8 }
        );
        assert_eq!(
            fields[1].id,
            "org.krabilorean/window/diagnostic/pnn-strict-change-rate/i16q8/v1"
        );
        assert_eq!(fields[1].representation, Representation::UnsignedRatio);
        assert_eq!(
            fields[2].id,
            "org.krabilorean/window/diagnostic/long-stretches/strict-i16q8/v1"
        );
        assert_eq!(
            fields[3].id,
            "org.krabilorean/window/diagnostic/time-reversal/mean-cubed-lag1-i16q8/v1"
        );
        assert_eq!(
            fields[3].representation,
            Representation::SignedRatioQ {
                fractional_bits: 24
            }
        );
        assert_eq!(
            diagnostic_fields::<FixedU16<U16>>()[7].id,
            "org.krabilorean/window/diagnostic/outlier-timing/strict-threshold-u16q16/v1"
        );
        assert_eq!(
            diagnostic_fields::<FixedU8<U0>>()[0].id,
            "org.krabilorean/window/diagnostic/local-linear-forecast-error/u8q0/v1"
        );
        assert_eq!(
            diagnostic_fields::<FixedU8<U0>>()[0].representation,
            Representation::UnsignedRatio
        );
        assert_eq!(diagnostic_fields::<i16>(), DIAGNOSTIC_FIELDS);
    }

    #[test]
    fn edge_cases_symbol_bounds_ties_reuse_and_negative_mi() {
        // SYMBOLS = 2 and strict ties (|diff| == threshold, sample == threshold, neg == pos,
        // row-major strongest_edge tie between (0, 1) and (1, 0)).
        let tie_cfg = DiagnosticConfig::new(200, 2, 100_u8, 100).unwrap();
        let sym2 = DiagnosticProfile::<16, 2, u8, u8>::new(tie_cfg).unwrap();
        let mut ws2 = DiagnosticWorkspace::new();
        let tie_samples = [0_u8, 200, 100, 0, 200];
        check_window_in(&sym2, &tie_samples, &mut ws2);
        let tie_res = sym2.evaluate(&tie_samples, &mut ws2).unwrap();
        assert_eq!(tie_res.pnn_change_rate.exceeding, 0);
        assert_eq!(tie_res.outlier_timings.negative.events, 2);
        assert_eq!(tie_res.outlier_timings.positive.events, 2);
        // Symbols are [0, 1, 0, 0, 1]: transitions (0,1)=2, (1,0)=1, (0,0)=1; check equal tie next.
        let equal_tie = [0_u8, 200, 0];
        check_window_in(&sym2, &equal_tie, &mut ws2);
        let eq_res = sym2.evaluate(&equal_tie, &mut ws2).unwrap();
        let edge = eq_res.transition_structure.strongest_edge.unwrap();
        assert_eq!((edge.from, edge.to, edge.count.get()), (0, 1, 1));

        // Reuse dirty workspace on shorter windows including len <= delayed_lag and len == 1.
        check_window_in(&sym2, &[100_u8, 200], &mut ws2);
        check_window_in(&sym2, &[100_u8], &mut ws2);
        let cloned = ws2.clone();
        assert_eq!(cloned, ws2);
        assert!(!std::format!("{ws2:?}").is_empty());

        // SYMBOLS = 256 (exact 1:1 mapping for u8).
        let sym256 = DiagnosticProfile::<16, 256, u8, u8>::new(
            DiagnosticConfig::new(10, 1, 5, 250).unwrap(),
        )
        .unwrap();
        let mut ws256 = std::boxed::Box::new(DiagnosticWorkspace::new());
        check_window_in(&sym256, &[0_u8, 1, 127, 128, 254, 255], &mut ws256);

        // MAX_LEN = 256 with C = u8: 256 all-outliers, 0..255 sparse gap, and 255 above-mean run.
        let ext_cfg = DiagnosticConfig::new(0, 1, 10_u8, 200).unwrap();
        let ext_prof = DiagnosticProfile::<256, 4, u8, u8>::new(ext_cfg).unwrap();
        let mut ws_ext = DiagnosticWorkspace::new();

        let all_pos = [255_u8; 256];
        check_window_in(&ext_prof, &all_pos, &mut ws_ext);
        let all_pos_res = ext_prof.evaluate(&all_pos, &mut ws_ext).unwrap();
        assert_eq!(all_pos_res.outlier_timings.positive.events, 256);
        assert_eq!(all_pos_res.outlier_timings.positive.index_sum, 32_640);
        assert_eq!(
            unsigned_ratio_as::<u8>(
                all_pos_res
                    .outlier_timings
                    .positive
                    .span
                    .unwrap()
                    .mean_index
            ),
            Ok(127)
        );

        let mut endpoints = [100_u8; 256];
        endpoints[0] = 0;
        endpoints[255] = 0;
        check_window_in(&ext_prof, &endpoints, &mut ws_ext);
        let end_res = ext_prof.evaluate(&endpoints, &mut ws_ext).unwrap();
        let end_iv = end_res.outlier_timings.negative.intervals.unwrap();
        assert_eq!(end_iv.longest.get(), 255);
        assert_eq!(end_iv.mean.numerator, 255);

        let mut above_255 = [1_u8; 256];
        above_255[0] = 0;
        check_window_in(&ext_prof, &above_255, &mut ws_ext);
        let above_res = ext_prof.evaluate(&above_255, &mut ws_ext).unwrap();
        assert_eq!(above_res.long_stretches.above_mean_samples, 255);

        // Independent 3x3 uniform count-15 table (135 pairs) exposes Q16 log truncation bias (< 0).
        let cycle = [0_u8, 0, 64, 64, 128, 128, 0, 128, 64];
        let mut indep = std::vec::Vec::with_capacity(136);
        for _ in 0..15 {
            indep.extend_from_slice(&cycle);
        }
        indep.push(0);
        check_window_in(&ext_prof, &indep, &mut ws_ext);
        let mi_res = ext_prof.evaluate(&indep[..], &mut ws_ext).unwrap();
        assert_eq!(
            mi_res.lagged_mutual_information.estimate.unwrap().bits,
            I16F16::from_bits(-1)
        );
    }

    struct FlakyView {
        len: usize,
        fail_at_call: usize,
        calls: Cell<usize>,
    }

    impl SampleView<i16> for FlakyView {
        fn len(&self) -> usize {
            self.len
        }

        fn sample(&self, index: usize) -> Option<i16> {
            let call = self.calls.get();
            self.calls.set(call + 1);
            if call == self.fail_at_call {
                None
            } else {
                Some((index as i16) * 10)
            }
        }
    }

    #[test]
    fn error_paths_and_workspace_preservation_hold() {
        let profile =
            DiagnosticProfile::<8, 4, u8, i16>::new(DiagnosticConfig::new(2, 2, -4, 4).unwrap())
                .unwrap();
        let mut workspace = DiagnosticWorkspace::new();
        profile
            .evaluate(&[-6_i16, -2, 1, 5, 4][..], &mut workspace)
            .unwrap();
        let before = workspace.clone();
        assert_eq!(
            profile.evaluate(&[] as &[i16], &mut workspace),
            Err(Error::EmptyInput)
        );
        assert_eq!(
            profile.evaluate(&[0_i16; 9][..], &mut workspace),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(workspace, before);

        // Fail on sample 0, middle of pass 1, and pass 2.
        for fail_at_call in [0_usize, 2, 5] {
            let view = FlakyView {
                len: 4,
                fail_at_call,
                calls: Cell::new(0),
            };
            assert_eq!(
                profile.evaluate(&view, &mut workspace),
                Err(Error::ViewContractViolation)
            );
        }
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn diagnostic_profile_evaluates_in_const() {
        const OUT: (u16, u8, u64, u32) = {
            let cfg = match DiagnosticConfig::new(2, 2, -4_i16, 4) {
                Ok(c) => c,
                Err(_) => panic!("valid"),
            };
            let profile = match DiagnosticProfile::<8, 4, u8, i16>::new(cfg) {
                Ok(p) => p,
                Err(_) => panic!("valid"),
            };
            let mut ws = DiagnosticWorkspace::new();
            let samples = [-6_i16, -2, 1, 5, 4];
            let res = match profile.evaluate(&samples, &mut ws) {
                Ok(r) => r,
                Err(_) => panic!("valid"),
            };
            let q = match unsigned_ratio_as::<u32>(ratio(7, 2)) {
                Ok(v) => v,
                Err(_) => panic!("valid"),
            };
            (
                res.samples.get(),
                res.pnn_change_rate.exceeding,
                res.local_forecast_error.absolute_error_sum,
                q,
            )
        };
        assert_eq!(OUT, (5, 3, 7, 3));
    }
}
