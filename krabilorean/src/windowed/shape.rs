//! Type-selected exact shape measures for complete sample windows (`N <= 256` = [`MAX_PROVEN_SHAPE_SAMPLES`]).
//!
//! | Quantity | Bits needed | Type | 8-bit | 16-bit | 32-bit |
//! |---|---|---|---|---|---|
//! | window sum, and each `N * x` | [`shape_sum_bits`]: `B + 9`, signed | `i64` | 17 | 25 | 41 |
//! | sum of cubed successive differences | [`shape_cube_sum_bits`]: `3 * B + 9`, signed | [`ShapeCubeSum`] | 33 | 57 | 105 |
//! | absolute successive difference | `B`, unsigned | `u64` | 8 | 16 | 32 |

use core::marker::PhantomData;
use core::mem::size_of;
use core::num::{NonZeroU16, NonZeroU32};

use crate::arithmetic::{SignedRatio, UnsignedRatio, widen_count};
use crate::histogram::{
    HistogramBounds, HistogramClass, HistogramMode, PrecomputedBounds, classify,
};
use crate::index::IndexBelow;
use crate::metadata::{
    Complexity, ComposedId, Descriptor, FieldShape, FieldUnit, History, KRABILOREAN_SHAPE_V1,
    Representation, ShapeProfileDescriptor, word_id,
};
use crate::sample::{SampleWord, WindowWord};
use crate::sealed::{IntegerName, WindowLane};
use crate::view::SampleView;
use crate::{Error, Quality};

/// Maximum proven window length of [`ShapeProfile`].
pub const MAX_PROVEN_SHAPE_SAMPLES: usize = 256;

const SHAPE_LOG2: u32 = MAX_PROVEN_SHAPE_SAMPLES.ilog2();
const _: () = assert!(MAX_PROVEN_SHAPE_SAMPLES == 1 << SHAPE_LOG2);
const _: () = assert!(MAX_PROVEN_SHAPE_SAMPLES <= u16::MAX as usize);

/// Returns whether `1 <= MAX_LEN <= MAX_PROVEN_SHAPE_SAMPLES`.
pub const fn shape_capacity_is_valid<const MAX_LEN: usize>() -> bool {
    MAX_LEN > 0 && MAX_LEN <= MAX_PROVEN_SHAPE_SAMPLES
}

/// Signed bit width (`bits + 9`) holding a `<= 256`-sample window sum and `N * x`.
pub const fn shape_sum_bits(bits: u32) -> u32 {
    bits.saturating_add(SHAPE_LOG2).saturating_add(1)
}

/// Signed bit width (`3 * bits + 9`) holding a `<= 256`-sample sum of cubed successive differences.
pub const fn shape_cube_sum_bits(bits: u32) -> u32 {
    bits.saturating_mul(3)
        .saturating_add(SHAPE_LOG2)
        .saturating_add(1)
}

/// Cube-sum accumulator width for a [`ShapeWord`] (`i64` for 8/16-bit, `i128` for 32-bit).
pub type ShapeCubeSum<S> = <<S as WindowWord>::Centered as WindowLane>::Wide;

const fn maximum_span(bits: u32) -> u32 {
    if bits >= u32::BITS {
        u32::MAX
    } else {
        (1 << bits) - 1
    }
}

/// Profile and slot semantic IDs for one sample word.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct ShapeIds {
    shape: &'static str,
    run_lengths: &'static str,
    difference_threshold: &'static str,
    time_reversal: &'static str,
    data_range_modes: &'static str,
}

macro_rules! literal_ids {
    ($word:ty, $cube:ty) => {
        ShapeIds {
            shape: concat!(
                "org.krabilorean/window/shape/",
                stringify!($word),
                "-exact/v1"
            ),
            run_lengths: concat!(
                "org.krabilorean/window/run-lengths/strict-",
                stringify!($word),
                "/v1"
            ),
            difference_threshold: concat!(
                "org.krabilorean/window/difference-threshold/strict-",
                stringify!($word),
                "/v1"
            ),
            time_reversal: concat!(
                "org.krabilorean/window/time-reversal/mean-cubed-lag1-",
                stringify!($word),
                "-",
                stringify!($cube),
                "/v1"
            ),
            data_range_modes: concat!(
                "org.krabilorean/window/data-range-mode/inclusive-",
                stringify!($word),
                "/v1"
            ),
        }
    };
}

macro_rules! composed_ids {
    ($word:ty) => {
        ShapeIds {
            shape: ComposedId::<WindowShapeId<$word>>::ID,
            run_lengths: ComposedId::<WindowRunLengthsId<$word>>::ID,
            difference_threshold: ComposedId::<WindowDifferenceThresholdId<$word>>::ID,
            time_reversal: ComposedId::<WindowTimeReversalId<$word>>::ID,
            data_range_modes: ComposedId::<WindowDataRangeModesId<$word>>::ID,
        }
    };
}

word_id!(
    WindowShapeId<S: WindowWord>,
    "org.krabilorean/window/shape",
    [S::NAME, "-exact"],
    "v1"
);
word_id!(
    WindowRunLengthsId<S: WindowWord>,
    "org.krabilorean/window/run-lengths",
    ["strict-", S::NAME],
    "v1"
);
word_id!(
    WindowDifferenceThresholdId<S: WindowWord>,
    "org.krabilorean/window/difference-threshold",
    ["strict-", S::NAME],
    "v1"
);
word_id!(
    WindowTimeReversalId<S: WindowWord>,
    "org.krabilorean/window/time-reversal",
    [
        "mean-cubed-lag1-",
        S::NAME,
        "-",
        <ShapeCubeSum<S> as IntegerName>::NAME
    ],
    "v1"
);
word_id!(
    WindowDataRangeModesId<S: WindowWord>,
    "org.krabilorean/window/data-range-mode",
    ["inclusive-", S::NAME],
    "v1"
);

/// Semantic descriptor of a [`ShapeProfile`] over `S` words.
pub const fn window_shape_descriptor<S: ShapeWord>() -> Descriptor {
    Descriptor {
        id: <S as crate::sealed::ShapeWord>::SHAPE_IDS.shape,
        history: History::RectangularWindow,
        representation: Representation::SignedRatio,
        minimum_samples: 1,
        complexity: Complexity::LinearInSamples,
        provenance: KRABILOREAN_SHAPE_V1,
        unit: FieldUnit::Mixed,
        shape: &FieldShape::Record {
            components: &[
                "run_lengths",
                "difference_threshold",
                "time_reversal_asymmetry",
                "data_range_modes",
            ],
        },
    }
}

/// Semantic descriptor of [`RunLengths`] over `S` words.
pub const fn window_run_lengths_descriptor<S: ShapeWord>() -> Descriptor {
    Descriptor {
        id: <S as crate::sealed::ShapeWord>::SHAPE_IDS.run_lengths,
        history: History::RectangularWindow,
        representation: Representation::Count,
        minimum_samples: 1,
        complexity: Complexity::LinearInSamples,
        provenance: KRABILOREAN_SHAPE_V1,
        unit: FieldUnit::Count,
        shape: &FieldShape::Record {
            components: &["above_mean", "decreasing_differences"],
        },
    }
}

/// Semantic descriptor of [`DifferenceThreshold`] over `S` words.
pub const fn window_difference_threshold_descriptor<S: ShapeWord>() -> Descriptor {
    Descriptor {
        id: <S as crate::sealed::ShapeWord>::SHAPE_IDS.difference_threshold,
        history: History::RectangularWindow,
        representation: Representation::UnsignedRatio,
        minimum_samples: 2,
        complexity: Complexity::LinearInSamples,
        provenance: KRABILOREAN_SHAPE_V1,
        unit: FieldUnit::Dimensionless,
        shape: &FieldShape::Scalar,
    }
}

/// Semantic descriptor of [`TimeReversalAsymmetry`] over `S` words.
pub const fn window_time_reversal_descriptor<S: ShapeWord>() -> Descriptor {
    Descriptor {
        id: <S as crate::sealed::ShapeWord>::SHAPE_IDS.time_reversal,
        history: History::RectangularWindow,
        representation: Representation::SignedRatio
            .scaled(<S as SampleWord>::FRACTIONAL_BITS.saturating_mul(3)),
        minimum_samples: 2,
        complexity: Complexity::LinearInSamples,
        provenance: KRABILOREAN_SHAPE_V1,
        unit: FieldUnit::SampleCubed,
        shape: &FieldShape::Scalar,
    }
}

/// Semantic descriptor of [`DataRangeModes`] over `S` words.
pub const fn window_data_range_modes_descriptor<S: ShapeWord>() -> Descriptor {
    Descriptor {
        id: <S as crate::sealed::ShapeWord>::SHAPE_IDS.data_range_modes,
        history: History::RectangularWindow,
        representation: Representation::UnsignedInteger,
        minimum_samples: 1,
        complexity: Complexity::LinearInSamples,
        provenance: KRABILOREAN_SHAPE_V1,
        unit: FieldUnit::Index,
        shape: &FieldShape::Record {
            components: &["mode_5", "mode_10"],
        },
    }
}

c0nst::c0nst! {
    /// Sample word supported by [`ShapeProfile`]; fixed-point words use raw `2^-FRACTIONAL_BITS` units.
    pub c0nst trait ShapeWord: [c0nst] WindowWord + [c0nst] crate::sealed::ShapeWord {}

    #[doc(hidden)]
    pub c0nst trait Slot<S>: [c0nst] crate::sealed::ShapeSlot {
        type Output: Copy;
        const SELECTED: bool;
        const READ_PASSES: usize;
        const DIFF_PASSES: usize;
        const CLASSIFICATION_PASSES: usize;

        fn difference_threshold(&self) -> Option<u32> {
            None
        }

        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            expected_len: usize,
        ) -> Result<Self::Output, Error>
        where
            S: [c0nst] ShapeWord,
            S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>;
    }
}

/// Disabled shape slot with zero configuration and `()` output.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Disabled;

c0nst::c0nst! {
    c0nst impl crate::sealed::ShapeSlot for Disabled {}

    c0nst impl<S> Slot<S> for Disabled {
        type Output = ();
        const SELECTED: bool = false;
        const READ_PASSES: usize = 0;
        const DIFF_PASSES: usize = 0;
        const CLASSIFICATION_PASSES: usize = 0;

        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            _samples: &V,
            _expected_len: usize,
        ) -> Result<Self::Output, Error>
        where
            S: [c0nst] ShapeWord,
            S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
        {
            Ok(())
        }
    }
}

/// Exact work and byte counts for one [`ShapeProfile`] evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Requirements {
    /// Window sample count.
    pub samples: usize,
    /// Exact [`SampleView::sample`] calls across selected slots.
    pub sample_reads: usize,
    /// Adjacent sample differences evaluated across selected slots.
    pub successive_differences: usize,
    /// Per-histogram sample-to-bin assignments across selected slots (`2 * samples` for [`DataRangeModes`]).
    pub histogram_classifications: usize,
    /// Persistent profile configuration size in bytes.
    pub profile_bytes: usize,
    /// Returned [`ShapeResult`] size in bytes.
    pub result_bytes: usize,
}

/// Selectable strict run-length slot.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RunLengths;

/// Exact strict run-length output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RunLengthsSnapshot {
    /// Longest consecutive sample run strictly above the exact window mean.
    pub longest_above_mean: u32,
    /// Longest consecutive run of strictly negative successive differences.
    pub longest_decreasing_transitions: u32,
    /// Arithmetic quality.
    pub quality: Quality,
}

/// Selectable strict successive-difference threshold slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DifferenceThreshold {
    threshold: u32,
}

impl DifferenceThreshold {
    const fn new(threshold: u32, bits: u32) -> Result<Self, Error> {
        if threshold > maximum_span(bits) {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self { threshold })
    }

    /// Returns the strict absolute-difference threshold in raw units (`2^-FRACTIONAL_BITS` sample units).
    pub const fn threshold(&self) -> u32 {
        self.threshold
    }
}

/// Exact strict successive-difference threshold output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DifferenceThresholdSnapshot {
    /// Configured strict threshold in raw units (`2^-FRACTIONAL_BITS` sample units).
    pub threshold: u32,
    /// Number of adjacent sample differences (`samples - 1`).
    pub differences: u32,
    /// Differences with `|x[i+1] - x[i]| > threshold`.
    pub exceeding: u32,
    /// Exact `exceeding / differences` rate, or `None` with fewer than two samples.
    pub rate: Option<UnsignedRatio>,
    /// Arithmetic quality.
    pub quality: Quality,
}

/// Selectable lag-one time-reversal asymmetry slot.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TimeReversalAsymmetry;

/// Exact lag-one time-reversal asymmetry output (accumulated in [`ShapeCubeSum`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TimeReversalSnapshot<C> {
    /// Number of cubed successive differences (`samples - 1`).
    pub differences: u32,
    /// Exact sum of `(x[i+1] - x[i])^3` in cubed raw units.
    pub sum_cubed_differences: C,
    /// Exact `sum_cubed_differences / differences`, or `None` with fewer than two samples.
    pub mean_cubed_difference: Option<SignedRatio<C>>,
    /// Arithmetic quality.
    pub quality: Quality,
}

/// Selectable five- and ten-bin data-range modal-bin slot.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DataRangeModes;

/// Lowest-index modal bin of one observed-range histogram.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModeBinSnapshot<S> {
    /// Inclusive observed window minimum.
    pub lower: S,
    /// Inclusive observed window maximum.
    pub upper: S,
    /// Number of equal raw-domain bins (`5` or `10`).
    pub bins: u8,
    /// Lowest-index modal bin and its non-zero sample count (`<= 256`).
    pub mode: HistogramMode<u16, u8>,
}

/// Exact five- and ten-bin data-range modal-bin output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DataRangeModesSnapshot<S> {
    /// Five-bin data-range mode.
    pub five: ModeBinSnapshot<S>,
    /// Ten-bin data-range mode.
    pub ten: ModeBinSnapshot<S>,
    /// Arithmetic quality.
    pub quality: Quality,
}

const fn lowest_mode_u8(counts: &[u16]) -> HistogramMode<u16, u8> {
    let mut best_bin = 0_u8;
    let mut largest = 0_u16;
    let mut rest = counts;
    let mut index = 0_u8;
    while let [count, tail @ ..] = rest {
        if *count > largest {
            largest = *count;
            best_bin = index;
        }
        rest = tail;
        index += 1;
    }
    HistogramMode {
        bin: best_bin,
        count: NonZeroU16::MIN.saturating_add(largest.saturating_sub(1)),
    }
}

#[inline(always)]
const fn increment_slot<const BINS: usize>(
    counts: &mut [u16; BINS],
    index: IndexBelow<BINS>,
) -> Result<(), Error> {
    let count = index.slot_mut(counts);
    match count.checked_add(1) {
        Some(next) => {
            *count = next;
            Ok(())
        }
        None => Err(Error::Overflow),
    }
}

c0nst::c0nst! {
    c0nst impl crate::sealed::ShapeSlot for RunLengths {}
    c0nst impl crate::sealed::ShapeSlot for DifferenceThreshold {}
    c0nst impl crate::sealed::ShapeSlot for TimeReversalAsymmetry {}
    c0nst impl crate::sealed::ShapeSlot for DataRangeModes {}

    c0nst impl<S: ShapeWord> Slot<S> for RunLengths {
        type Output = RunLengthsSnapshot;
        const SELECTED: bool = true;
        const READ_PASSES: usize = 2;
        const DIFF_PASSES: usize = 1;
        const CLASSIFICATION_PASSES: usize = 0;

        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            expected_len: usize,
        ) -> Result<Self::Output, Error>
        where
            S: [c0nst] ShapeWord,
            S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
        {
            eval_run_lengths(samples, expected_len)
        }
    }

    c0nst impl<S: ShapeWord> Slot<S> for DifferenceThreshold {
        type Output = DifferenceThresholdSnapshot;
        const SELECTED: bool = true;
        const READ_PASSES: usize = 1;
        const DIFF_PASSES: usize = 1;
        const CLASSIFICATION_PASSES: usize = 0;

        fn difference_threshold(&self) -> Option<u32> {
            Some(self.threshold)
        }

        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            expected_len: usize,
        ) -> Result<Self::Output, Error>
        where
            S: [c0nst] ShapeWord,
            S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
        {
            eval_difference_threshold(samples, expected_len, self.threshold)
        }
    }

    c0nst impl<S: ShapeWord> Slot<S> for TimeReversalAsymmetry {
        type Output = TimeReversalSnapshot<ShapeCubeSum<S>>;
        const SELECTED: bool = true;
        const READ_PASSES: usize = 1;
        const DIFF_PASSES: usize = 1;
        const CLASSIFICATION_PASSES: usize = 0;

        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            expected_len: usize,
        ) -> Result<Self::Output, Error>
        where
            S: [c0nst] ShapeWord,
            S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
        {
            eval_time_reversal(samples, expected_len)
        }
    }

    c0nst impl<S: ShapeWord> Slot<S> for DataRangeModes {
        type Output = DataRangeModesSnapshot<S>;
        const SELECTED: bool = true;
        const READ_PASSES: usize = 2;
        const DIFF_PASSES: usize = 0;
        const CLASSIFICATION_PASSES: usize = 2;

        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            expected_len: usize,
        ) -> Result<Self::Output, Error>
        where
            S: [c0nst] ShapeWord,
            S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
        {
            eval_data_range_modes(samples, expected_len)
        }
    }

    #[inline(always)]
    c0nst fn checked_view_len<S, V: [c0nst] SampleView<S> + ?Sized>(
        samples: &V,
        expected_len: usize,
    ) -> Result<usize, Error> {
        // Re-read `samples.len()` per slot so outlined loops elide slice bounds checks.
        let len = samples.len();
        if len != expected_len {
            return Err(Error::ViewContractViolation);
        }
        Ok(len)
    }

    #[inline(always)]
    c0nst fn eval_run_lengths<S: [c0nst] ShapeWord, V: [c0nst] SampleView<S> + ?Sized>(
        samples: &V,
        expected_len: usize,
    ) -> Result<RunLengthsSnapshot, Error> {
        let len = match checked_view_len(samples, expected_len) {
            Ok(len) => len,
            Err(error) => return Err(error),
        };
        let count = len as i64;
        let mut sum = 0_i64;
        let mut index = 0_usize;
        while index < len {
            let Some(sample) = samples.sample(index) else {
                return Err(Error::ViewContractViolation);
            };
            // `len <= 256` and `|sample| < 2^32`, so `|sum| < 2^40` and `count * sample` fit `i64`.
            sum += sample.to_i64();
            index += 1;
        }
        let mut current_above = 0_u32;
        let mut longest_above = 0_u32;
        let mut current_decreasing = 0_u32;
        let mut longest_decreasing = 0_u32;
        let mut previous: Option<S> = None;
        let mut index = 0_usize;
        while index < len {
            let Some(sample) = samples.sample(index) else {
                return Err(Error::ViewContractViolation);
            };
            if sample.to_i64() * count > sum {
                current_above += 1;
                if current_above > longest_above {
                    longest_above = current_above;
                }
            } else {
                current_above = 0;
            }
            if let Some(prev) = previous {
                if prev.above(sample) {
                    current_decreasing += 1;
                    if current_decreasing > longest_decreasing {
                        longest_decreasing = current_decreasing;
                    }
                } else {
                    current_decreasing = 0;
                }
            }
            previous = Some(sample);
            index += 1;
        }
        Ok(RunLengthsSnapshot {
            longest_above_mean: longest_above,
            longest_decreasing_transitions: longest_decreasing,
            quality: Quality::Complete,
        })
    }

    #[inline(always)]
    c0nst fn eval_difference_threshold<S: [c0nst] ShapeWord, V: [c0nst] SampleView<S> + ?Sized>(
        samples: &V,
        expected_len: usize,
        threshold: u32,
    ) -> Result<DifferenceThresholdSnapshot, Error> {
        let len = match checked_view_len(samples, expected_len) {
            Ok(len) => len,
            Err(error) => return Err(error),
        };
        let mut previous: Option<S> = None;
        let mut differences = 0_u32;
        let mut exceeding = 0_u32;
        let limit = threshold as u64;
        let mut index = 0_usize;
        while index < len {
            let Some(sample) = samples.sample(index) else {
                return Err(Error::ViewContractViolation);
            };
            if let Some(prev) = previous {
                differences += 1;
                if crate::sealed::SampleWord::absolute_difference(sample, prev) > limit {
                    exceeding += 1;
                }
            }
            previous = Some(sample);
            index += 1;
        }
        let rate = match NonZeroU32::new(differences) {
            Some(diff_count) => Some(UnsignedRatio {
                numerator: exceeding as u64,
                denominator: widen_count(diff_count),
            }),
            None => None,
        };
        Ok(DifferenceThresholdSnapshot {
            threshold,
            differences,
            exceeding,
            rate,
            quality: Quality::Complete,
        })
    }

    #[inline(always)]
    c0nst fn eval_time_reversal<S: [c0nst] ShapeWord, V: [c0nst] SampleView<S> + ?Sized>(
        samples: &V,
        expected_len: usize,
    ) -> Result<TimeReversalSnapshot<ShapeCubeSum<S>>, Error>
    where
        S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
    {
        let len = match checked_view_len(samples, expected_len) {
            Ok(len) => len,
            Err(error) => return Err(error),
        };
        let mut previous: Option<S> = None;
        let mut differences = 0_u32;
        let mut sum_cubed_differences = <S::Centered as WindowLane>::ZERO_WIDE;
        let mut index = 0_usize;
        while index < len {
            let Some(sample) = samples.sample(index) else {
                return Err(Error::ViewContractViolation);
            };
            if let Some(prev) = previous {
                differences += 1;
                let difference = sample.to_i64() - prev.to_i64();
                sum_cubed_differences =
                    <S::Centered as WindowLane>::add_cube(sum_cubed_differences, difference);
            }
            previous = Some(sample);
            index += 1;
        }
        let mean_cubed_difference = match NonZeroU32::new(differences) {
            Some(denominator) => Some(SignedRatio {
                numerator: sum_cubed_differences,
                denominator,
            }),
            None => None,
        };
        Ok(TimeReversalSnapshot {
            differences,
            sum_cubed_differences,
            mean_cubed_difference,
            quality: Quality::Complete,
        })
    }

    #[inline(always)]
    #[allow(clippy::question_mark)]
    c0nst fn increment_bin<const BINS: usize, S: [c0nst] ShapeWord>(
        counts: &mut [u16; BINS],
        bounds: HistogramBounds<S>,
        sample: S,
    ) -> Result<(), Error> {
        let HistogramClass::Bin(index) = classify::<BINS, S>(bounds, sample) else {
            return Err(Error::ViewContractViolation);
        };
        increment_slot(counts, index)
    }

    // Classifies `10` bins with one reciprocal over `lower..=upper` and halves `bin` for the `5`-bin
    // histogram (`floor(floor(10 * o / w) / 2) == floor(5 * o / w)`); spans `<= 10` divide per sample.
    #[inline(always)]
    #[allow(clippy::question_mark)]
    c0nst fn count_by_reciprocal<S: [c0nst] ShapeWord, V: [c0nst] SampleView<S> + ?Sized>(
        samples: &V,
        len: usize,
        bounds: HistogramBounds<S>,
        five: &mut [u16; 5],
        ten: &mut [u16; 10],
    ) -> Result<(), Error> {
        let Ok(precomputed) = PrecomputedBounds::<10, S>::new(bounds) else {
            let mut index = 0_usize;
            while index < len {
                let Some(sample) = samples.sample(index) else {
                    return Err(Error::ViewContractViolation);
                };
                match increment_bin::<5, S>(five, bounds, sample) {
                    Ok(()) => {}
                    Err(error) => return Err(error),
                }
                match increment_bin::<10, S>(ten, bounds, sample) {
                    Ok(()) => {}
                    Err(error) => return Err(error),
                }
                index += 1;
            }
            return Ok(());
        };
        let mut index = 0_usize;
        while index < len {
            let Some(sample) = samples.sample(index) else {
                return Err(Error::ViewContractViolation);
            };
            let HistogramClass::Bin(bin) =
                crate::sealed::LinearBounds::classify::<10>(&precomputed, sample)
            else {
                return Err(Error::ViewContractViolation);
            };
            match increment_slot(ten, bin) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
            match increment_slot(five, IndexBelow::clamped(bin.get() / 2)) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
            index += 1;
        }
        Ok(())
    }

    #[inline(always)]
    #[allow(clippy::question_mark)]
    c0nst fn eval_data_range_modes<S: [c0nst] ShapeWord, V: [c0nst] SampleView<S> + ?Sized>(
        samples: &V,
        expected_len: usize,
    ) -> Result<DataRangeModesSnapshot<S>, Error> {
        let len = match checked_view_len(samples, expected_len) {
            Ok(len) => len,
            Err(error) => return Err(error),
        };
        let Some(first) = samples.sample(0) else {
            return Err(Error::ViewContractViolation);
        };
        let mut lower = first;
        let mut upper = first;
        let mut index = 1_usize;
        while index < len {
            let Some(sample) = samples.sample(index) else {
                return Err(Error::ViewContractViolation);
            };
            if lower.above(sample) {
                lower = sample;
            }
            if sample.above(upper) {
                upper = sample;
            }
            index += 1;
        }
        let bounds = HistogramBounds::from_ordered(lower, upper);
        let mut five = [0_u16; 5];
        let mut ten = [0_u16; 10];
        match count_by_reciprocal::<S, V>(samples, len, bounds, &mut five, &mut ten) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        Ok(DataRangeModesSnapshot {
            five: ModeBinSnapshot {
                lower,
                upper,
                bins: 5,
                mode: lowest_mode_u8(&five),
            },
            ten: ModeBinSnapshot {
                lower,
                upper,
                bins: 10,
                mode: lowest_mode_u8(&ten),
            },
            quality: Quality::Complete,
        })
    }
}

macro_rules! impl_shape_word {
    ($([$($generics:tt)*] $word:ty => $ids:expr),+ $(,)?) => {$(
        c0nst::c0nst! {
            c0nst impl<$($generics)*> crate::sealed::ShapeWord for $word {
                const SHAPE_IDS: ShapeIds = $ids;
            }
            c0nst impl<$($generics)*> ShapeWord for $word {}
        }
    )+};
}

impl_shape_word!(
    [] i8 => literal_ids!(i8, i64),
    [] i16 => literal_ids!(i16, i64),
    [] i32 => literal_ids!(i32, i128),
    [] u8 => literal_ids!(u8, i64),
    [] u16 => literal_ids!(u16, i64),
    [] u32 => literal_ids!(u32, i128),
    [Frac: const_fixed::types::extra::LeEqU8] const_fixed::FixedI8<Frac> =>
        composed_ids!(const_fixed::FixedI8<Frac>),
    [Frac: const_fixed::types::extra::LeEqU16] const_fixed::FixedI16<Frac> =>
        composed_ids!(const_fixed::FixedI16<Frac>),
    [Frac: const_fixed::types::extra::LeEqU32] const_fixed::FixedI32<Frac> =>
        composed_ids!(const_fixed::FixedI32<Frac>),
    [Frac: const_fixed::types::extra::LeEqU8] const_fixed::FixedU8<Frac> =>
        composed_ids!(const_fixed::FixedU8<Frac>),
    [Frac: const_fixed::types::extra::LeEqU16] const_fixed::FixedU16<Frac> =>
        composed_ids!(const_fixed::FixedU16<Frac>),
    [Frac: const_fixed::types::extra::LeEqU32] const_fixed::FixedU32<Frac> =>
        composed_ids!(const_fixed::FixedU32<Frac>),
);

/// Type-state builder for [`ShapeProfile`].
///
/// ```
/// use krabilorean::windowed::shape::ShapeBuilder;
///
/// let profile = ShapeBuilder::<8, i32>::new()
///     .time_reversal_asymmetry()
///     .difference_threshold(3_000_000_000)?
///     .build();
/// let samples = [i32::MIN, i32::MAX, i32::MIN, 0];
/// let shape = profile.evaluate(&samples[..])?;
/// assert_eq!(shape.difference_threshold.exceeding, 2);
/// assert_eq!(shape.time_reversal_asymmetry.sum_cubed_differences, (1_i128 << 31).pow(3));
/// # Ok::<(), krabilorean::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ShapeBuilder<
    const MAX_LEN: usize,
    S,
    R = Disabled,
    D = Disabled,
    T = Disabled,
    M = Disabled,
> {
    runs: R,
    difference_threshold: D,
    time_reversal: T,
    modes: M,
    word: PhantomData<fn() -> S>,
}

impl<const MAX_LEN: usize, S> ShapeBuilder<MAX_LEN, S> {
    /// Creates a builder with all slots [`Disabled`].
    pub const fn new() -> Self {
        Self {
            runs: Disabled,
            difference_threshold: Disabled,
            time_reversal: Disabled,
            modes: Disabled,
            word: PhantomData,
        }
    }
}

impl<const MAX_LEN: usize, S> Default for ShapeBuilder<MAX_LEN, S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_LEN: usize, D: Copy, T: Copy, M: Copy, S>
    ShapeBuilder<MAX_LEN, S, Disabled, D, T, M>
{
    /// Selects strict above-mean and decreasing-transition [`RunLengths`].
    pub const fn run_lengths(self) -> ShapeBuilder<MAX_LEN, S, RunLengths, D, T, M> {
        ShapeBuilder {
            runs: RunLengths,
            difference_threshold: self.difference_threshold,
            time_reversal: self.time_reversal,
            modes: self.modes,
            word: PhantomData,
        }
    }
}

impl<const MAX_LEN: usize, R: Copy, T: Copy, M: Copy, S: ShapeWord>
    ShapeBuilder<MAX_LEN, S, R, Disabled, T, M>
{
    /// Selects [`DifferenceThreshold`] (`threshold <= 2^S::BITS - 1` in raw units).
    pub const fn difference_threshold(
        self,
        threshold: u32,
    ) -> Result<ShapeBuilder<MAX_LEN, S, R, DifferenceThreshold, T, M>, Error> {
        match DifferenceThreshold::new(threshold, <S as SampleWord>::BITS) {
            Ok(difference_threshold) => Ok(ShapeBuilder {
                runs: self.runs,
                difference_threshold,
                time_reversal: self.time_reversal,
                modes: self.modes,
                word: PhantomData,
            }),
            Err(error) => Err(error),
        }
    }
}

impl<const MAX_LEN: usize, R: Copy, D: Copy, M: Copy, S>
    ShapeBuilder<MAX_LEN, S, R, D, Disabled, M>
{
    /// Selects lag-one [`TimeReversalAsymmetry`].
    pub const fn time_reversal_asymmetry(
        self,
    ) -> ShapeBuilder<MAX_LEN, S, R, D, TimeReversalAsymmetry, M> {
        ShapeBuilder {
            runs: self.runs,
            difference_threshold: self.difference_threshold,
            time_reversal: TimeReversalAsymmetry,
            modes: self.modes,
            word: PhantomData,
        }
    }
}

impl<const MAX_LEN: usize, R: Copy, D: Copy, T: Copy, S>
    ShapeBuilder<MAX_LEN, S, R, D, T, Disabled>
{
    /// Selects five- and ten-bin [`DataRangeModes`].
    pub const fn data_range_modes(self) -> ShapeBuilder<MAX_LEN, S, R, D, T, DataRangeModes> {
        ShapeBuilder {
            runs: self.runs,
            difference_threshold: self.difference_threshold,
            time_reversal: self.time_reversal,
            modes: DataRangeModes,
            word: PhantomData,
        }
    }
}

impl<const MAX_LEN: usize, R: Copy, D: Copy, T: Copy, M: Copy, S>
    ShapeBuilder<MAX_LEN, S, R, D, T, M>
{
    /// Finishes the [`ShapeProfile`]; fails to compile unless [`shape_capacity_is_valid`] holds.
    pub const fn build(self) -> ShapeProfile<MAX_LEN, R, D, T, M, S> {
        const {
            assert!(
                shape_capacity_is_valid::<MAX_LEN>(),
                "shape MAX_LEN must be in 1..=MAX_PROVEN_SHAPE_SAMPLES"
            );
        }
        ShapeProfile {
            runs: self.runs,
            difference_threshold: self.difference_threshold,
            time_reversal: self.time_reversal,
            modes: self.modes,
            word: PhantomData,
        }
    }
}

/// Statically selected exact window-shape profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ShapeProfile<const MAX_LEN: usize, R, D, T, M, S> {
    runs: R,
    difference_threshold: D,
    time_reversal: T,
    modes: M,
    word: PhantomData<fn() -> S>,
}

/// Per-slot outputs returned by [`ShapeProfile::evaluate`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ShapeResult<R, D, T, M> {
    /// Strict run-length output, or `()` when disabled.
    pub run_lengths: R,
    /// Successive-difference threshold output, or `()` when disabled.
    pub difference_threshold: D,
    /// Time-reversal asymmetry output, or `()` when disabled.
    pub time_reversal_asymmetry: T,
    /// Data-range modal-bin output, or `()` when disabled.
    pub data_range_modes: M,
}

/// [`ShapeResult`] with each slot projected to its [`ShapeProfile::evaluate`] output.
pub type ShapeOutput<R, D, T, M, S> = ShapeResult<
    <R as Slot<S>>::Output,
    <D as Slot<S>>::Output,
    <T as Slot<S>>::Output,
    <M as Slot<S>>::Output,
>;

impl<const MAX_LEN: usize, R: Slot<S>, D: Slot<S>, T: Slot<S>, M: Slot<S>, S: ShapeWord>
    ShapeProfile<MAX_LEN, R, D, T, M, S>
{
    const PROFILE_DESCRIPTOR: Descriptor = window_shape_descriptor::<S>();

    const fn validate_len(&self, samples: usize) -> Result<(), Error> {
        if samples == 0 {
            return Err(Error::EmptyInput);
        }
        if samples > MAX_LEN {
            return Err(Error::CapacityExceeded);
        }
        Ok(())
    }

    /// Returns exact work and byte counts for `samples` (`1..=MAX_LEN`).
    pub const fn requirements(&self, samples: usize) -> Result<Requirements, Error> {
        match self.validate_len(samples) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let read_passes = R::READ_PASSES + D::READ_PASSES + T::READ_PASSES + M::READ_PASSES;
        let diff_passes = R::DIFF_PASSES + D::DIFF_PASSES + T::DIFF_PASSES + M::DIFF_PASSES;
        let class_passes = R::CLASSIFICATION_PASSES
            + D::CLASSIFICATION_PASSES
            + T::CLASSIFICATION_PASSES
            + M::CLASSIFICATION_PASSES;
        Ok(Requirements {
            samples,
            sample_reads: samples * read_passes,
            successive_differences: (samples - 1) * diff_passes,
            histogram_classifications: samples * class_passes,
            profile_bytes: size_of::<Self>(),
            result_bytes: size_of::<ShapeOutput<R, D, T, M, S>>(),
        })
    }
}

c0nst::c0nst! {
    impl<const MAX_LEN: usize, R: Slot<S>, D: Slot<S>, T: Slot<S>, M: Slot<S>, S: ShapeWord>
        ShapeProfile<MAX_LEN, R, D, T, M, S>
    {
        /// Returns the semantic profile description and selected runtime threshold.
        pub c0nst fn descriptor(&self) -> ShapeProfileDescriptor<S>
        where
            D: [c0nst] Slot<S>,
        {
            ShapeProfileDescriptor {
                profile: Self::PROFILE_DESCRIPTOR,
                maximum_samples: MAX_LEN,
                run_lengths: R::SELECTED,
                difference_threshold: self.difference_threshold.difference_threshold(),
                time_reversal_asymmetry: T::SELECTED,
                data_range_modes: M::SELECTED,
                word: PhantomData,
            }
        }

        /// Evaluates all selected slots over `samples` (`1..=MAX_LEN` samples).
        #[allow(clippy::question_mark)]
        pub c0nst fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
        ) -> Result<ShapeOutput<R, D, T, M, S>, Error>
        where
            S: [c0nst] ShapeWord,
            S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
            R: [c0nst] Slot<S>,
            D: [c0nst] Slot<S>,
            T: [c0nst] Slot<S>,
            M: [c0nst] Slot<S>,
        {
            let len = samples.len();
            match self.validate_len(len) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
            let run_lengths = match self.runs.evaluate(samples, len) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let difference_threshold = match self.difference_threshold.evaluate(samples, len) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let time_reversal_asymmetry = match self.time_reversal.evaluate(samples, len) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let data_range_modes = match self.modes.evaluate(samples, len) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            Ok(ShapeResult {
                run_lengths,
                difference_threshold,
                time_reversal_asymmetry,
                data_range_modes,
            })
        }
    }
}

impl<S: ShapeWord> ShapeProfileDescriptor<S> {
    /// Returns the four slot descriptors in output order (`RunLengths`, `DifferenceThreshold`,
    /// `TimeReversalAsymmetry`, `DataRangeModes`).
    #[must_use]
    pub const fn fields(&self) -> [Descriptor; 4] {
        [
            window_run_lengths_descriptor::<S>(),
            window_difference_threshold_descriptor::<S>(),
            window_time_reversal_descriptor::<S>(),
            window_data_range_modes_descriptor::<S>(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};

    use super::*;
    use crate::view::FunctionView;

    const N: usize = MAX_PROVEN_SHAPE_SAMPLES;

    #[derive(Debug, PartialEq)]
    struct Expected {
        longest_above_mean: u32,
        longest_decreasing: u32,
        differences: u32,
        exceeding: u32,
        sum_cubes: i128,
        five: (i128, i128, u8, u32),
        ten: (i128, i128, u8, u32),
    }

    fn mode<const BINS: usize>(xs: &[i128], lower: i128, upper: i128) -> (i128, i128, u8, u32) {
        let mut counts = [0_u32; BINS];
        let width = upper - lower + 1;
        for &x in xs {
            counts[usize::try_from((x - lower) * BINS as i128 / width).unwrap()] += 1;
        }
        let mut best = 0;
        for (index, &count) in counts.iter().enumerate() {
            if count > counts[best] {
                best = index;
            }
        }
        (lower, upper, u8::try_from(best).unwrap(), counts[best])
    }

    fn oracle(xs: &[i128], threshold: u32) -> Expected {
        let count = xs.len() as i128;
        let sum: i128 = xs.iter().sum();
        let (mut run, mut longest_above_mean) = (0, 0);
        for &x in xs {
            run = if x * count > sum { run + 1 } else { 0 };
            longest_above_mean = longest_above_mean.max(run);
        }
        let (mut run, mut longest_decreasing, mut exceeding, mut sum_cubes) = (0, 0, 0, 0_i128);
        for pair in xs.windows(2) {
            let difference = pair[1] - pair[0];
            run = if difference < 0 { run + 1 } else { 0 };
            longest_decreasing = longest_decreasing.max(run);
            if difference.unsigned_abs() > u128::from(threshold) {
                exceeding += 1;
            }
            sum_cubes += difference * difference * difference;
        }
        let lower = *xs.iter().min().unwrap();
        let upper = *xs.iter().max().unwrap();
        Expected {
            longest_above_mean,
            longest_decreasing,
            differences: u32::try_from(xs.len() - 1).unwrap(),
            exceeding,
            sum_cubes,
            five: mode::<5>(xs, lower, upper),
            ten: mode::<10>(xs, lower, upper),
        }
    }

    fn streams(min: i128, max: i128, threshold: i128) -> Vec<Vec<i128>> {
        let mid = min + (max - min) / 2;
        let span = max - min;
        let ramp = |len: usize| -> Vec<i128> {
            (0..len)
                .map(|i| min + span * i as i128 / (len as i128 - 1))
                .collect()
        };
        let mut state = 0x2545_f491_u64;
        let mut random = Vec::with_capacity(N);
        for _ in 0..N {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            random.push(min + i128::from(state >> 11) % (span + 1));
        }
        let ties = {
            let mut xs = vec![mid];
            for step in [
                threshold,
                threshold + 1,
                threshold - 1,
                -threshold,
                -threshold - 1,
            ] {
                xs.push((xs.last().unwrap() + step).clamp(min, max));
            }
            xs
        };
        let mut regime = vec![min + span / 8; N / 2];
        regime.extend(vec![max - span / 8; N / 2]);
        let mut impulse = vec![mid; 31];
        impulse[15] = max;
        vec![
            vec![min],
            vec![max],
            vec![min, max],
            vec![max, min],
            vec![min, max, min],
            (0..N).map(|i| if i % 2 == 0 { min } else { max }).collect(),
            vec![mid; N],
            (0..16).map(|i| mid + (i % 5) as i128).collect(),
            (0..N).map(|i| mid + (i % 2) as i128).collect(),
            ramp(N),
            ramp(N).into_iter().rev().collect(),
            ramp(7),
            ramp(255),
            impulse,
            regime,
            ties,
            random,
        ]
    }

    trait Bits: Sized {
        type Raw;
        fn from_bits(raw: Self::Raw) -> Self;
        fn to_bits(self) -> Self::Raw;
    }

    macro_rules! integer_bits {
        ($($word:ty),+) => {$(
            impl Bits for $word {
                type Raw = $word;
                fn from_bits(raw: $word) -> Self { raw }
                fn to_bits(self) -> $word { self }
            }
        )+};
    }

    integer_bits!(i8, i16, i32, u8, u16, u32);

    macro_rules! check_word {
        ($word:ty, $raw:ty, $cube:ty) => {{
            let (min, max) = (i128::from(<$raw>::MIN), i128::from(<$raw>::MAX));
            let span = u32::try_from(max - min).unwrap();
            let middle = span / 3;
            for threshold in [0, 1, middle, span - 1, span] {
                let profile = ShapeBuilder::<N, $word>::new()
                    .run_lengths()
                    .difference_threshold(threshold)
                    .unwrap()
                    .time_reversal_asymmetry()
                    .data_range_modes()
                    .build();
                for xs in streams(min, max, i128::from(middle.max(1))) {
                    let words: Vec<$word> = xs
                        .iter()
                        .map(|&x| <$word>::from_bits(<$raw>::try_from(x).unwrap()))
                        .collect();
                    let shape = profile.evaluate(&words[..]).unwrap();
                    let expected = oracle(&xs, threshold);
                    assert_eq!(
                        shape.run_lengths.longest_above_mean,
                        expected.longest_above_mean
                    );
                    assert_eq!(
                        shape.run_lengths.longest_decreasing_transitions,
                        expected.longest_decreasing
                    );
                    assert_eq!(shape.run_lengths.quality, crate::Quality::Complete);
                    let rate = shape.difference_threshold;
                    assert_eq!(rate.threshold, threshold);
                    assert_eq!(rate.differences, expected.differences);
                    assert_eq!(rate.exceeding, expected.exceeding);
                    match rate.rate {
                        Some(ratio) => {
                            assert_eq!(ratio.numerator, u64::from(expected.exceeding));
                            assert_eq!(ratio.denominator.get(), u64::from(expected.differences));
                        }
                        None => assert_eq!(expected.differences, 0),
                    }
                    let cubes = shape.time_reversal_asymmetry;
                    let sum: $cube = cubes.sum_cubed_differences;
                    assert_eq!(i128::from(sum), expected.sum_cubes);
                    assert_eq!(cubes.differences, expected.differences);
                    match cubes.mean_cubed_difference {
                        Some(mean) => {
                            assert_eq!(i128::from(mean.numerator), expected.sum_cubes);
                            assert_eq!(mean.denominator.get(), expected.differences);
                        }
                        None => assert_eq!(expected.differences, 0),
                    }
                    assert_eq!(shape.data_range_modes.quality, crate::Quality::Complete);
                    for (m, want, bins) in [
                        (shape.data_range_modes.five, expected.five, 5),
                        (shape.data_range_modes.ten, expected.ten, 10),
                    ] {
                        assert_eq!(
                            (
                                i128::from(m.lower.to_bits()),
                                i128::from(m.upper.to_bits()),
                                m.mode.bin,
                                u32::from(m.mode.count.get())
                            ),
                            want
                        );
                        assert_eq!(m.bins, bins);
                    }
                }
            }
            assert!(
                ShapeBuilder::<N, $word>::new()
                    .difference_threshold(span)
                    .is_ok()
            );
            if let Some(beyond) = span.checked_add(1) {
                assert_eq!(
                    ShapeBuilder::<N, $word>::new().difference_threshold(beyond),
                    Err(Error::InvalidConfiguration)
                );
            }
        }};
    }

    #[test]
    fn every_integer_and_fixed_point_word_matches_i128_oracle() {
        check_word!(i8, i8, i64);
        check_word!(i16, i16, i64);
        check_word!(i32, i32, i128);
        check_word!(u8, u8, i64);
        check_word!(u16, u16, i64);
        check_word!(u32, u32, i128);
        check_word!(FixedI8<U4>, i8, i64);
        check_word!(FixedI16<U8>, i16, i64);
        check_word!(FixedI32<U16>, i32, i128);
        check_word!(FixedU8<U4>, u8, i64);
        check_word!(FixedU16<U8>, u16, i64);
        check_word!(FixedU32<U16>, u32, i128);
    }

    #[test]
    fn reciprocal_binning_matches_division_oracle_across_narrow_and_wide_edges() {
        fn bin_oracle<S: ShapeWord>(samples: &[S], lower: S, upper: S) -> ([u16; 5], [u16; 10]) {
            let width = (upper.to_i64() - lower.to_i64()) as u128 + 1;
            let (mut five, mut ten) = ([0_u16; 5], [0_u16; 10]);
            for sample in samples {
                let offset = (sample.to_i64() - lower.to_i64()) as u128;
                five[(offset * 5 / width) as usize] += 1;
                ten[(offset * 10 / width) as usize] += 1;
            }
            (five, ten)
        }
        for (lower, upper) in [(i8::MIN, i8::MAX), (-5_i8, 4), (-100, 100), (3, 3)] {
            for sample in lower..=upper {
                let bounds = HistogramBounds::new(lower, upper).unwrap();
                let (mut five, mut ten) = ([0_u16; 5], [0_u16; 10]);
                count_by_reciprocal(&[sample], 1, bounds, &mut five, &mut ten).unwrap();
                assert_eq!((five, ten), bin_oracle(&[sample], lower, upper));
            }
        }
        for (lower, upper) in [
            (i64::from(i32::MIN), i64::from(i32::MAX)),
            (-91, 93),
            (i64::from(i32::MIN), i64::from(i32::MIN) + 9),
        ] {
            let width = upper - lower + 1;
            let (lo, hi) = (lower as i32, upper as i32);
            let bounds = HistogramBounds::new(lo, hi).unwrap();
            for k in 0..=10 {
                let start = (k * width + 9) / 10;
                for offset in [start - 1, start, start + 1] {
                    if (0..width).contains(&offset) {
                        let s = (lower + offset) as i32;
                        let (mut five, mut ten) = ([0_u16; 5], [0_u16; 10]);
                        count_by_reciprocal(&[s], 1, bounds, &mut five, &mut ten).unwrap();
                        assert_eq!((five, ten), bin_oracle(&[s], lo, hi));
                    }
                }
            }
        }
    }

    #[test]
    fn requirements_zero_sized_compile_out_and_broken_view_errors() {
        assert_eq!(maximum_span(8), 255);
        assert_eq!(maximum_span(16), 65_535);
        assert_eq!(maximum_span(32), u32::MAX);
        assert_eq!((shape_sum_bits(16), shape_cube_sum_bits(16)), (25, 57));
        assert_eq!((shape_sum_bits(32), shape_cube_sum_bits(32)), (41, 105));
        assert!(!shape_capacity_is_valid::<0>());
        assert!(shape_capacity_is_valid::<1>());
        assert!(shape_capacity_is_valid::<256>());
        assert!(!shape_capacity_is_valid::<257>());
        let dt = DifferenceThreshold::new(40, 16).unwrap();
        assert_eq!(dt.threshold(), 40);

        let empty = ShapeBuilder::<16, i16>::default().build();
        assert_eq!(empty, ShapeBuilder::<16, i16>::new().build());
        assert_eq!(core::mem::size_of_val(&empty), 0);
        assert_eq!(empty.requirements(4).unwrap().sample_reads, 0);
        let empty_out = empty.evaluate(&[1_i16, 2, 3, 4]).unwrap();
        assert_eq!(core::mem::size_of_val(&empty_out), 0);

        let full = ShapeBuilder::<256, i16>::new()
            .run_lengths()
            .difference_threshold(40)
            .unwrap()
            .time_reversal_asymmetry()
            .data_range_modes()
            .build();
        let req = full.requirements(7).unwrap();
        assert_eq!(
            (
                req.samples,
                req.sample_reads,
                req.successive_differences,
                req.histogram_classifications,
                req.profile_bytes
            ),
            (7, 42, 18, 14, 4)
        );
        assert_eq!(full.requirements(0), Err(Error::EmptyInput));
        assert_eq!(full.requirements(257), Err(Error::CapacityExceeded));
        assert_eq!(full.evaluate(&[]), Err(Error::EmptyInput));
        assert_eq!(full.evaluate(&[0_i16; 257]), Err(Error::CapacityExceeded));

        // Broken views failing on pass 1 (`index == 0` and `index == 2`) and on pass 2 (`run_lengths`, `data_range_modes`).
        let broken_first = FunctionView::new(4, |i| (i != 0).then_some(i as i16));
        let broken_mid = FunctionView::new(4, |i| (i != 2).then_some(i as i16));
        assert_eq!(
            ShapeBuilder::<8, i16>::new()
                .run_lengths()
                .build()
                .evaluate(&broken_mid),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(
            ShapeBuilder::<8, i16>::new()
                .difference_threshold(4)
                .unwrap()
                .build()
                .evaluate(&broken_mid),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(
            ShapeBuilder::<8, i16>::new()
                .time_reversal_asymmetry()
                .build()
                .evaluate(&broken_mid),
            Err(Error::ViewContractViolation)
        );
        let modes_only = ShapeBuilder::<8, i16>::new().data_range_modes().build();
        assert_eq!(
            modes_only.evaluate(&broken_first),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(
            modes_only.evaluate(&broken_mid),
            Err(Error::ViewContractViolation)
        );

        struct MutatingLenView {
            calls: Cell<usize>,
            second_len: usize,
        }
        impl SampleView<i16> for MutatingLenView {
            fn len(&self) -> usize {
                let c = self.calls.get();
                self.calls.set(c + 1);
                if c == 0 { 2 } else { self.second_len }
            }
            fn sample(&self, _index: usize) -> Option<i16> {
                Some(1)
            }
        }
        for bad_len in [0_usize, 3, 9, MAX_PROVEN_SHAPE_SAMPLES + 1] {
            let view = || MutatingLenView {
                calls: Cell::new(0),
                second_len: bad_len,
            };
            assert_eq!(view().sample(0), Some(1));
            assert_eq!(
                ShapeBuilder::<8, i16>::new()
                    .run_lengths()
                    .build()
                    .evaluate(&view()),
                Err(Error::ViewContractViolation)
            );
            assert_eq!(
                ShapeBuilder::<8, i16>::new()
                    .difference_threshold(4)
                    .unwrap()
                    .build()
                    .evaluate(&view()),
                Err(Error::ViewContractViolation)
            );
            assert_eq!(
                ShapeBuilder::<8, i16>::new()
                    .time_reversal_asymmetry()
                    .build()
                    .evaluate(&view()),
                Err(Error::ViewContractViolation)
            );
            assert_eq!(
                modes_only.evaluate(&view()),
                Err(Error::ViewContractViolation)
            );
        }

        // Pass-2 failures on `run_lengths` and `data_range_modes` (both `<= 10` span and `> 10` span).
        let calls = Cell::new(0_usize);
        let fail_pass2_runs = FunctionView::new(2, |i| {
            let c = calls.get();
            calls.set(c + 1);
            (c < 2).then_some(i as i16)
        });
        assert_eq!(
            ShapeBuilder::<8, i16>::new()
                .run_lengths()
                .build()
                .evaluate(&fail_pass2_runs),
            Err(Error::ViewContractViolation)
        );

        // Pass-2 `None` and out-of-range sample on `<= 10`-value fallback (`span = 2`).
        let calls = Cell::new(0_usize);
        let fail_pass2_short_none = FunctionView::new(2, |i| {
            let c = calls.get();
            calls.set(c + 1);
            (c < 2).then_some(i as i16)
        });
        assert_eq!(
            modes_only.evaluate(&fail_pass2_short_none),
            Err(Error::ViewContractViolation)
        );
        let calls = Cell::new(0_usize);
        let shift_pass2_short = FunctionView::new(2, |i| {
            let c = calls.get();
            calls.set(c + 1);
            Some(if c < 2 { i as i16 } else { 99 })
        });
        assert_eq!(
            modes_only.evaluate(&shift_pass2_short),
            Err(Error::ViewContractViolation)
        );

        // Pass-2 `None` and out-of-range sample on `PrecomputedBounds` path (`span = 101`).
        let calls = Cell::new(0_usize);
        let fail_pass2_wide_none = FunctionView::new(2, |i| {
            let c = calls.get();
            calls.set(c + 1);
            (c < 2).then_some((i * 100) as i16)
        });
        assert_eq!(
            modes_only.evaluate(&fail_pass2_wide_none),
            Err(Error::ViewContractViolation)
        );
        let calls = Cell::new(0_usize);
        let shift_pass2_wide = FunctionView::new(2, |i| {
            let c = calls.get();
            calls.set(c + 1);
            Some(if c < 2 { (i * 100) as i16 } else { 500 })
        });
        assert_eq!(
            modes_only.evaluate(&shift_pass2_wide),
            Err(Error::ViewContractViolation)
        );

        // Direct `increment_slot` and `count_by_reciprocal` overflow guards.
        let mut tiny = [u16::MAX];
        assert_eq!(
            increment_slot(&mut tiny, IndexBelow::ZERO),
            Err(Error::Overflow)
        );
        let mut five_max = [u16::MAX; 5];
        let mut ten_zero = [0_u16; 10];
        let short_bounds = HistogramBounds::new(0_i16, 1).unwrap();
        assert_eq!(
            count_by_reciprocal(&[0_i16], 1, short_bounds, &mut five_max, &mut ten_zero),
            Err(Error::Overflow)
        );
        let mut five_zero = [0_u16; 5];
        let mut ten_max = [u16::MAX; 10];
        assert_eq!(
            count_by_reciprocal(&[0_i16], 1, short_bounds, &mut five_zero, &mut ten_max),
            Err(Error::Overflow)
        );
        let wide_bounds = HistogramBounds::new(0_i16, 100).unwrap();
        let mut five_zero = [0_u16; 5];
        let mut ten_max = [u16::MAX; 10];
        assert_eq!(
            count_by_reciprocal(&[0_i16], 1, wide_bounds, &mut five_zero, &mut ten_max),
            Err(Error::Overflow)
        );
        let mut five_max = [u16::MAX; 5];
        let mut ten_zero = [0_u16; 10];
        assert_eq!(
            count_by_reciprocal(&[0_i16], 1, wide_bounds, &mut five_max, &mut ten_zero),
            Err(Error::Overflow)
        );
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_shape_profile_evaluates_at_compile_time() {
        const OUT: (u32, u32, i64, u8) = {
            let profile = match ShapeBuilder::<8, i16>::new()
                .run_lengths()
                .difference_threshold(2)
            {
                Ok(b) => b.time_reversal_asymmetry().data_range_modes().build(),
                Err(_) => panic!("valid"),
            };
            let samples = [-8_i16, -5, -2, 1, 4, 7, 10];
            let res = match profile.evaluate(samples.as_slice()) {
                Ok(r) => r,
                Err(_) => panic!("valid"),
            };
            (
                res.run_lengths.longest_above_mean,
                res.difference_threshold.exceeding,
                res.time_reversal_asymmetry.sum_cubed_differences,
                res.data_range_modes.five.mode.bin,
            )
        };
        assert_eq!(OUT, (3, 6, 162, 0));
    }
}
