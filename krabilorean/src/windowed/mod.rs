//! Bounded analysis of complete stable sample windows.

mod compact;
pub mod diagnostic;
pub mod dynamics;
pub mod fractal;
pub mod shape;
pub mod spectral;

pub use compact::{CompactProfile, CompactResult, CompactWorkspace, SelectedAutocorrelation};

use core::marker::PhantomData;
use core::mem::size_of;
use core::num::{NonZeroU8, NonZeroU32};

use crate::arithmetic::{UnsignedRatio, widen_count};
use crate::distribution::{Bucket, BucketView, ExactBucketView};
use crate::histogram::{
    HistogramBounds, HistogramClass, HistogramMode, LinearBounds, PrecomputedBounds,
    admit_linear_bounds, bins_are_valid, linear_bin_bounds, linear_bucket, lowest_mode,
};
use crate::metadata::{
    Complexity, ComposedId, Descriptor, FieldShape, FieldUnit, History, KRABILOREAN_V1,
    WindowProfileDescriptor, word_id,
};
use crate::policy::CounterWord;
use crate::sample::{HistogramWord, SampleWord, WindowWord};
use crate::sealed::{CenteredEnergy, SquareSumOps, WindowLane};
use crate::view::SampleView;
use crate::{Error, Quality};

word_id!(
    WindowBasicId<S: WindowWord>,
    "org.krabilorean/window/basic",
    [S::NAME, "-exact"],
    "v1"
);
word_id!(
    WindowCompactId<S: WindowWord>,
    "org.krabilorean/window/compact-scalars",
    [S::NAME, "-exact"],
    "v1"
);

/// Descriptor of [`BasicProfile`]'s scalar summary and histogram over `S` samples.
pub const fn window_basic_descriptor<S: WindowWord>() -> Descriptor {
    Descriptor {
        id: ComposedId::<WindowBasicId<S>>::ID,
        history: History::RectangularWindow,
        representation:
            <S::Sum as crate::sealed::SumOps<S::SquareSum, S::Mean>>::MEAN_REPRESENTATION
                .scaled(<S as SampleWord>::FRACTIONAL_BITS),
        minimum_samples: 1,
        complexity: Complexity::LinearInSamples,
        provenance: KRABILOREAN_V1,
        unit: FieldUnit::Mixed,
        shape: &FieldShape::IndexedRecord {
            leading: &[
                "samples",
                "minimum",
                "maximum",
                "sum",
                "sum_of_squares",
                "mean_numerator",
                "mean_denominator",
                "variance_numerator",
                "variance_denominator",
                "differences",
                "absolute_difference_sum",
                "mean_absolute_difference_numerator",
                "mean_absolute_difference_denominator",
                "histogram_below",
            ],
            indexed: "histogram_bin",
            trailing: &[
                "histogram_above",
                "histogram_mode_bin",
                "histogram_mode_count",
            ],
        },
    }
}

/// Descriptor of [`CompactProfile`]'s scalar summary over `S` samples.
pub const fn window_compact_descriptor<S: WindowWord>() -> Descriptor {
    Descriptor {
        id: ComposedId::<WindowCompactId<S>>::ID,
        history: History::RectangularWindow,
        representation:
            <S::Sum as crate::sealed::SumOps<S::SquareSum, S::Mean>>::MEAN_REPRESENTATION
                .scaled(<S as SampleWord>::FRACTIONAL_BITS),
        minimum_samples: 1,
        complexity: Complexity::LinearInSamples,
        provenance: KRABILOREAN_V1,
        unit: FieldUnit::Mixed,
        shape: &FieldShape::Record {
            components: &[
                "samples",
                "minimum",
                "maximum",
                "sum",
                "sum_of_squares",
                "mean_numerator",
                "mean_denominator",
                "variance_numerator",
                "variance_denominator",
                "differences",
                "absolute_difference_sum",
                "mean_absolute_difference_numerator",
                "mean_absolute_difference_denominator",
            ],
        },
    }
}

/// Maximum proven window length of [`BasicProfile`] and [`CompactProfile`] (see [`WindowWord`]).
pub const MAX_PROVEN_BASIC_SAMPLES: usize = 256;

/// Returns whether the counter word `C` holds every count up to `count`.
pub(crate) const fn counter_holds<C: CounterWord>(count: usize) -> bool {
    (count as u128) < (1_u128 << C::BITS)
}

/// Returns whether window capacities lie within [`MAX_PROVEN_BASIC_SAMPLES`] and `C` holds `MAX_LEN`.
pub const fn basic_capacities_are_valid<
    const MAX_LEN: usize,
    const BINS: usize,
    const LAGS: usize,
    C: CounterWord,
>() -> bool {
    MAX_LEN > 0
        && MAX_LEN <= MAX_PROVEN_BASIC_SAMPLES
        && bins_are_valid::<BINS>()
        && LAGS > 0
        && LAGS <= MAX_LEN
        && counter_holds::<C>(MAX_LEN)
}

/// Caller-owned [`BasicProfile`] workspace (`[S::Centered; MAX_LEN]`, `[C; BINS]`, `[i32; LAGS]`);
/// `C` must hold `MAX_LEN`.
///
/// ```
/// use krabilorean::windowed::Workspace;
/// let workspace = Workspace::<255, 8, 8, u8, i16>::new();
/// ```
pub struct Workspace<const MAX_LEN: usize, const BINS: usize, const LAGS: usize, C, S: WindowWord> {
    centered: [S::Centered; MAX_LEN],
    histogram: [C; BINS],
    autocorrelation_q30: [i32; LAGS],
}

impl<const MAX_LEN: usize, const BINS: usize, const LAGS: usize, C: CounterWord, S: WindowWord>
    Workspace<MAX_LEN, BINS, LAGS, C, S>
{
    /// Creates a zeroed workspace; fails to compile unless [`basic_capacities_are_valid`] holds.
    pub const fn new() -> Self {
        const {
            assert!(
                basic_capacities_are_valid::<MAX_LEN, BINS, LAGS, C>(),
                "basic window capacities are unproven, or C cannot count MAX_LEN samples"
            );
        }
        Self {
            centered: [<S::Centered as WindowLane>::ZERO; MAX_LEN],
            histogram: [C::ZERO; BINS],
            autocorrelation_q30: [0; LAGS],
        }
    }
}

impl<const MAX_LEN: usize, const BINS: usize, const LAGS: usize, C: CounterWord, S: WindowWord>
    Default for Workspace<MAX_LEN, BINS, LAGS, C, S>
{
    fn default() -> Self {
        Self::new()
    }
}

/// Predicted bounded costs for one evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Requirements {
    /// Number of samples in the selected window.
    pub samples: usize,
    /// Number of supported autocorrelation values (lag zero only if selected by the profile).
    pub evaluated_lags: usize,
    /// Exact calls to [`SampleView::sample`] made by the evaluator.
    pub sample_reads: usize,
    /// Maximum centered pair products; zero-energy windows can skip the product loops.
    pub autocorrelation_products: usize,
    /// Concrete workspace size for the selected capacities.
    pub workspace_bytes: usize,
    /// Size of the borrowed result object, excluding caller workspace.
    pub result_bytes: usize,
}

/// Exact scalar summary of a retained window (for fixed-point `S`, moments and differences are
/// in raw `2^-Frac` / `2^(-2*Frac)` units; see [`crate::fixed_point`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WindowSummary<C, S: WindowWord> {
    /// Window sample count.
    pub samples: C,
    /// Smallest sample.
    pub minimum: S,
    /// Largest sample.
    pub maximum: S,
    /// Exact sample sum ([`MomentWord::Sum`](crate::sample::MomentWord::Sum)).
    pub sum: S::Sum,
    /// Exact sum of squared samples ([`MomentWord::SquareSum`](crate::sample::MomentWord::SquareSum)).
    pub sum_of_squares: S::SquareSum,
    /// Exact arithmetic mean `sum / samples` ([`MomentWord::Mean`](crate::sample::MomentWord::Mean)).
    pub mean: S::Mean,
    /// Exact population variance `(N * sum(x^2) - sum(x)^2) / N^2`.
    pub population_variance: UnsignedRatio<S::SquareSum>,
    /// Number of defined successive differences.
    pub differences: C,
    /// Sum of absolute successive differences.
    pub absolute_difference_sum: u64,
    /// Exact mean absolute successive difference, when defined.
    pub mean_absolute_difference: Option<UnsignedRatio>,
    /// Scalar arithmetic quality.
    pub quality: Quality,
}

/// Borrowed exact window histogram; [`BucketView`] yields `[below, counts.., above]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WindowHistogram<'a, C: CounterWord, S> {
    /// Inclusive configured bounds.
    pub bounds: HistogramBounds<S>,
    /// Per-bin window counts, borrowed from the workspace.
    pub counts: &'a [C],
    /// Samples smaller than the lower bound.
    pub below: C,
    /// Samples greater than the upper bound.
    pub above: C,
    /// Window samples, the total of every bucket.
    pub samples: C,
    /// Lowest-index mode, or `None` when no sample is in range.
    pub mode: Option<HistogramMode<C>>,
}

c0nst::c0nst! {
    impl<C: CounterWord, S: HistogramWord> WindowHistogram<'_, C, S> {
        /// Inclusive sample bounds of in-range bin `bin`, or `None` if out of range or holding no
        /// representable value.
        pub c0nst fn bin_bounds(&self, bin: usize) -> Option<HistogramBounds<S>>
        where
            S: [c0nst] HistogramWord,
        {
            linear_bin_bounds::<S>(self.bounds, self.counts.len(), bin)
        }
    }

    c0nst impl<C: [c0nst] CounterWord, S: [c0nst] HistogramWord> BucketView<C, S>
        for WindowHistogram<'_, C, S>
    {
        fn bucket_slots(&self) -> usize {
            self.counts.len() + 2
        }

        fn bucket(&self, index: usize) -> Option<Bucket<C, S>> {
            linear_bucket::<C, S>(self.bounds, self.counts, self.below, self.above, index)
        }

        fn samples(&self) -> C {
            self.samples
        }

        fn quality(&self) -> Quality {
            Quality::Complete
        }
    }

    c0nst impl<C: [c0nst] CounterWord, S: [c0nst] HistogramWord> crate::sealed::ExactBucketView
        for WindowHistogram<'_, C, S>
    {
    }

    c0nst impl<C: [c0nst] CounterWord, S: [c0nst] HistogramWord> ExactBucketView<C, S>
        for WindowHistogram<'_, C, S>
    {
    }
}

/// Reason normalized autocorrelations are undefined.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AutocorrelationUndefined {
    /// Every sample has the same value, so lag-zero energy is zero.
    ZeroVariance,
}

/// Borrowed normalized Q30 autocorrelations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AutocorrelationSnapshot<'a> {
    /// Consecutive lag values starting at lag zero, represented as signed Q30.
    pub values_q30: &'a [i32],
    /// Lowest evaluated positive lag whose value is at most zero.
    pub first_non_positive: Option<NonZeroU8>,
    /// Lowest strict interior local minimum.
    pub first_local_minimum: Option<NonZeroU8>,
    /// Quantization quality.
    pub quality: Quality,
}

/// Defined or explicitly undefined autocorrelation output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Autocorrelation<'a> {
    /// A defined normalized Q30 curve and its scalar markers.
    Defined(AutocorrelationSnapshot<'a>),
    /// Normalization is undefined for the supplied window.
    Undefined(AutocorrelationUndefined),
}

/// Borrowed output of [`BasicProfile::evaluate`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WindowResult<'a, C: CounterWord, S: WindowWord> {
    /// Exact scalar summary.
    pub summary: WindowSummary<C, S>,
    /// Fixed-range histogram.
    pub histogram: WindowHistogram<'a, C, S>,
    /// Normalized autocorrelations.
    pub autocorrelation: Autocorrelation<'a>,
}

/// Window profile (`MAX_LEN <=` [`MAX_PROVEN_BASIC_SAMPLES`]) computing exact scalars, a
/// [`LinearHistogram`](crate::online::LinearHistogram)-matching histogram, and Q30 autocorrelations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BasicProfile<
    const MAX_LEN: usize,
    const BINS: usize,
    const LAGS: usize,
    C,
    S,
    B = HistogramBounds<S>,
> {
    histogram_bounds: B,
    counter: PhantomData<(C, fn() -> S)>,
}

impl<
    const MAX_LEN: usize,
    const BINS: usize,
    const LAGS: usize,
    C: CounterWord,
    S: WindowWord,
    B: LinearBounds<S>,
> BasicProfile<MAX_LEN, BINS, LAGS, C, S, B>
{
    /// Creates a profile after validating capacities with [`basic_capacities_are_valid`].
    pub const fn new(histogram_bounds: B) -> Result<Self, Error> {
        admit_linear_bounds::<BINS, S, B>();
        if !basic_capacities_are_valid::<MAX_LEN, BINS, LAGS, C>() {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            histogram_bounds,
            counter: PhantomData,
        })
    }

    /// Calculates exact work and storage requirements for a selected window length.
    pub const fn requirements(&self, samples: usize) -> Result<Requirements, Error> {
        if samples == 0 {
            return Err(Error::EmptyInput);
        }
        if samples > MAX_LEN {
            return Err(Error::CapacityExceeded);
        }
        let evaluated_lags = if LAGS < samples { LAGS } else { samples };
        // Widen to `u32` as `256 * 256` overflows 16-bit `usize`.
        let lags_u32 = evaluated_lags as u32;
        let products = lags_u32 * (samples as u32) - lags_u32 * (lags_u32 - 1) / 2;
        Ok(Requirements {
            samples,
            evaluated_lags,
            sample_reads: 2 * samples,
            autocorrelation_products: products as usize,
            workspace_bytes: size_of::<Workspace<MAX_LEN, BINS, LAGS, C, S>>(),
            result_bytes: size_of::<WindowResult<'static, C, S>>(),
        })
    }
}

impl<const MAX_LEN: usize, const BINS: usize, const LAGS: usize, C: CounterWord, S: WindowWord>
    BasicProfile<MAX_LEN, BINS, LAGS, C, S>
{
    /// Returns the inclusive fixed histogram bounds.
    pub const fn histogram_bounds(&self) -> HistogramBounds<S> {
        self.histogram_bounds
    }

    /// Returns the complete semantic descriptor, including all normative capacities and bounds.
    pub const fn descriptor(&self) -> WindowProfileDescriptor<S> {
        basic_descriptor::<MAX_LEN, BINS, LAGS, S>(self.histogram_bounds)
    }
}

impl<const MAX_LEN: usize, const BINS: usize, const LAGS: usize, C: CounterWord, S: WindowWord>
    BasicProfile<MAX_LEN, BINS, LAGS, C, S, PrecomputedBounds<BINS, S>>
{
    /// Returns the inclusive fixed histogram bounds.
    pub const fn histogram_bounds(&self) -> HistogramBounds<S> {
        self.histogram_bounds.bounds()
    }

    /// Returns the complete semantic descriptor, including all normative capacities and bounds.
    pub const fn descriptor(&self) -> WindowProfileDescriptor<S> {
        basic_descriptor::<MAX_LEN, BINS, LAGS, S>(self.histogram_bounds.bounds())
    }
}

const fn basic_descriptor<
    const MAX_LEN: usize,
    const BINS: usize,
    const LAGS: usize,
    S: WindowWord,
>(
    bounds: HistogramBounds<S>,
) -> WindowProfileDescriptor<S> {
    WindowProfileDescriptor {
        profile: const { window_basic_descriptor::<S>() },
        histogram_lower: bounds.lower(),
        histogram_upper: bounds.upper(),
        maximum_samples: MAX_LEN,
        bins: BINS,
        lags: LAGS,
    }
}

pub(super) struct HistogramAccum<'a, const BINS: usize, C, B> {
    bounds: &'a B,
    counts: &'a mut [C; BINS],
    below: &'a mut C,
    above: &'a mut C,
}

/// A window's scalar summary and the energy of the centered samples written beside it.
type CenteredScalars<C, S> = (
    WindowSummary<C, S>,
    CenteredEnergy<<<S as WindowWord>::Centered as WindowLane>::Unsigned>,
);

c0nst::c0nst! {
    impl<
        const MAX_LEN: usize,
        const BINS: usize,
        const LAGS: usize,
        C: CounterWord,
        S: WindowWord,
        B: LinearBounds<S> + crate::sealed::ConstBounds,
    > BasicProfile<MAX_LEN, BINS, LAGS, C, S, B>
    {
        /// Returns the inclusive fixed histogram bounds.
        pub c0nst fn histogram_bounds(&self) -> HistogramBounds<S>
        where
            S: [c0nst] HistogramWord,
            B: [c0nst] LinearBounds<S>,
        {
            self.histogram_bounds.bounds()
        }

        /// Returns the complete semantic descriptor, including all normative capacities and bounds.
        pub c0nst fn descriptor(&self) -> WindowProfileDescriptor<S>
        where
            S: [c0nst] HistogramWord,
            B: [c0nst] LinearBounds<S>,
        {
            basic_descriptor::<MAX_LEN, BINS, LAGS, S>(self.histogram_bounds.bounds())
        }
    }

    impl<
        const MAX_LEN: usize,
        const BINS: usize,
        const LAGS: usize,
        C: CounterWord,
        S: WindowWord,
        B: LinearBounds<S>,
    > BasicProfile<MAX_LEN, BINS, LAGS, C, S, B>
    {
        /// Evaluates a complete stable sample view using only caller-owned workspace.
        #[allow(clippy::question_mark)]
        pub c0nst fn evaluate<'a, V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            workspace: &'a mut Workspace<MAX_LEN, BINS, LAGS, C, S>,
        ) -> Result<WindowResult<'a, C, S>, Error>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] WindowWord,
            B: [c0nst] LinearBounds<S>,
            S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
            S::Sum: [c0nst] crate::sealed::SumOps<S::SquareSum, S::Mean>,
            S::SquareSum: [c0nst] SquareSumOps,
        {
            let len = samples.len();
            let requirements = match self.requirements(len) {
                Ok(requirements) => requirements,
                Err(error) => return Err(error),
            };
            crate::fill_slice(&mut workspace.histogram, C::ZERO);
            crate::fill_slice(&mut workspace.centered, <S::Centered as WindowLane>::ZERO);
            crate::fill_slice(&mut workspace.autocorrelation_q30, 0);
            let mut below = C::ZERO;
            let mut above = C::ZERO;
            let mut accum = HistogramAccum {
                bounds: &self.histogram_bounds,
                counts: &mut workspace.histogram,
                below: &mut below,
                above: &mut above,
            };
            let (summary, energy) = match basic_scalar::<BINS, C, S, B, V>(
                samples,
                &mut workspace.centered,
                &mut accum,
            ) {
                Ok(result) => result,
                Err(error) => return Err(error),
            };

            let autocorrelation = if energy.get().to_u128() == 0 {
                Autocorrelation::Undefined(AutocorrelationUndefined::ZeroVariance)
            } else {
                let Some((values, _)) = workspace
                    .autocorrelation_q30
                    .split_at_mut_checked(requirements.evaluated_lags)
                else {
                    return Err(Error::CapacityExceeded);
                };
                let mut rest = &mut *values;
                let mut lag = 0_usize;
                while let [slot, tail @ ..] = rest {
                    let value =
                        match S::Centered::correlation(&workspace.centered, len, lag, energy) {
                            Ok(value) => value,
                            Err(error) => return Err(error),
                        };
                    *slot = value;
                    rest = tail;
                    lag += 1;
                }

                let values: &[i32] = values;
                let first_non_positive = first_non_positive(values);
                let first_local_minimum = first_local_minimum(values);
                Autocorrelation::Defined(AutocorrelationSnapshot {
                    values_q30: values,
                    first_non_positive,
                    first_local_minimum,
                    quality: Quality::Approximate,
                })
            };

            let histogram = WindowHistogram {
                bounds: self.histogram_bounds.bounds(),
                counts: &workspace.histogram,
                below,
                above,
                samples: summary.samples,
                mode: lowest_mode(&workspace.histogram),
            };

            Ok(WindowResult {
                summary,
                histogram,
                autocorrelation,
            })
        }
    }

    // Keep at three reference arguments so `avr6` passes them in registers (`llvm#240184`).
    #[cfg_attr(target_arch = "avr", inline(never))]
    #[cfg_attr(not(target_arch = "avr"), inline(always))]
    c0nst fn basic_scalar<
        const BINS: usize,
        C: [c0nst] CounterWord,
        S: [c0nst] WindowWord,
        B: [c0nst] LinearBounds<S>,
        V: [c0nst] SampleView<S> + ?Sized,
    >(
        samples: &V,
        centered: &mut [S::Centered],
        accum: &mut HistogramAccum<'_, BINS, C, B>,
    ) -> Result<CenteredScalars<C, S>, Error>
    where
        S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
        S::Sum: [c0nst] crate::sealed::SumOps<S::SquareSum, S::Mean>,
    {
        scalar_centered::<BINS, C, S, B, V>(samples, centered, Some(accum))
    }

    // Keep `#[inline(always)]`: out of line, staging the returned `WindowSummary` adds a large stack copy.
    #[inline(always)]
    #[allow(clippy::question_mark)]
    pub(super) c0nst fn scalar_centered<
        const BINS: usize,
        C: [c0nst] CounterWord,
        S: [c0nst] WindowWord,
        B: [c0nst] LinearBounds<S>,
        V: [c0nst] SampleView<S> + ?Sized,
    >(
        samples: &V,
        centered: &mut [S::Centered],
        mut accum: Option<&mut HistogramAccum<'_, BINS, C, B>>,
    ) -> Result<CenteredScalars<C, S>, Error>
    where
        S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
        S::Sum: [c0nst] crate::sealed::SumOps<S::SquareSum, S::Mean>,
    {
        let len = samples.len();
        if len > centered.len() || len > (u32::MAX as usize) {
            return Err(Error::CapacityExceeded);
        }
        let count = len as u32;
        let Some(nonzero_count) = NonZeroU32::new(count) else {
            return Err(Error::EmptyInput);
        };
        let Some(first) = samples.sample(0) else {
            return Err(Error::ViewContractViolation);
        };
        if let Some(ref mut accum) = accum {
            match visit_histogram::<BINS, C, S, B>(accum, first) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        let mut minimum = first;
        let mut maximum = first;
        let mut sum = first.to_i64();
        let mut squares = <S::Centered as WindowLane>::sample_square(sum);
        let mut previous = first;
        let mut absolute_difference_sum = 0_u64;
        let mut index = 1_usize;
        while index < len {
            let Some(sample) = samples.sample(index) else {
                return Err(Error::ViewContractViolation);
            };
            if crate::sealed::SampleValue::above(minimum, sample) {
                minimum = sample;
            }
            if crate::sealed::SampleValue::above(sample, maximum) {
                maximum = sample;
            }
            let wide = sample.to_i64();
            let Some(next_sum) = sum.checked_add(wide) else {
                return Err(Error::Overflow);
            };
            sum = next_sum;
            let Some(next_squares) = <S::Centered as WindowLane>::add_unsigned(
                squares,
                <S::Centered as WindowLane>::sample_square(wide),
            ) else {
                return Err(Error::Overflow);
            };
            squares = next_squares;
            let difference = crate::sealed::SampleWord::absolute_difference(sample, previous);
            let Some(next_diff_sum) = absolute_difference_sum.checked_add(difference) else {
                return Err(Error::Overflow);
            };
            absolute_difference_sum = next_diff_sum;
            previous = sample;
            if let Some(ref mut accum) = accum {
                match visit_histogram::<BINS, C, S, B>(accum, sample) {
                    Ok(()) => {}
                    Err(error) => return Err(error),
                }
            }
            index += 1;
        }
        let mut energy = <S::Centered as WindowLane>::ZERO_UNSIGNED;
        let Some((centered_window, _)) = centered.split_at_mut_checked(len) else {
            return Err(Error::CapacityExceeded);
        };
        let mut centered_rest = centered_window;
        let mut index = 0_usize;
        while let [slot, tail @ ..] = centered_rest {
            let Some(sample) = samples.sample(index) else {
                return Err(Error::ViewContractViolation);
            };
            let Some(scaled) = (count as i64).checked_mul(sample.to_i64()) else {
                return Err(Error::Overflow);
            };
            let Some(centered_i64) = scaled.checked_sub(sum) else {
                return Err(Error::Overflow);
            };
            let Some(value) = <S::Centered as WindowLane>::from_i64(centered_i64) else {
                return Err(Error::Overflow);
            };
            *slot = value;
            let Some(next_energy) =
                <S::Centered as WindowLane>::add_unsigned(energy, value.square())
            else {
                return Err(Error::Overflow);
            };
            energy = next_energy;
            centered_rest = tail;
            index += 1;
        }
        // `count <= MAX_PROVEN_BASIC_SAMPLES <= 256`, so `count^2 <= 2^16` never saturates `u32`.
        let variance_denominator = widen_count(nonzero_count.saturating_mul(nonzero_count));
        let Some(variance_numerator) =
            <S::Centered as WindowLane>::variance_numerator(count, squares, sum)
        else {
            return Err(Error::Overflow);
        };
        let Some(window_sum) =
            <S::Sum as crate::sealed::SumOps<S::SquareSum, S::Mean>>::from_window_sum(sum)
        else {
            return Err(Error::Overflow);
        };
        let differences = nonzero_count.get() - 1;
        // The profiles' validators require `C` to hold `MAX_LEN`, so neither conversion fails.
        let Some(samples_c) = C::from_u64(count as u64) else {
            return Err(Error::Overflow);
        };
        let Some(differences_c) = C::from_u64(differences as u64) else {
            return Err(Error::Overflow);
        };
        let mean_absolute_difference = match NonZeroU32::new(differences) {
            Some(diff_count) => Some(UnsignedRatio {
                numerator: absolute_difference_sum,
                denominator: widen_count(diff_count),
            }),
            None => None,
        };
        Ok((
            WindowSummary {
                samples: samples_c,
                minimum,
                maximum,
                sum: window_sum,
                sum_of_squares: squares,
                mean: crate::sealed::SumOps::mean(window_sum, nonzero_count),
                population_variance: UnsignedRatio {
                    numerator: variance_numerator,
                    denominator: variance_denominator,
                },
                differences: differences_c,
                absolute_difference_sum,
                mean_absolute_difference,
                quality: Quality::Complete,
            },
            CenteredEnergy::new(energy),
        ))
    }

    #[inline(always)]
    c0nst fn visit_histogram<
        const BINS: usize,
        C: [c0nst] CounterWord,
        S: [c0nst] WindowWord,
        B: [c0nst] LinearBounds<S>,
    >(
        accum: &mut HistogramAccum<'_, BINS, C, B>,
        sample: S,
    ) -> Result<(), Error> {
        match crate::sealed::LinearBounds::classify::<BINS>(accum.bounds, sample) {
            HistogramClass::Below => {
                let Some(next) = accum.below.checked_add(C::ONE) else {
                    return Err(Error::Overflow);
                };
                *accum.below = next;
            }
            HistogramClass::Above => {
                let Some(next) = accum.above.checked_add(C::ONE) else {
                    return Err(Error::Overflow);
                };
                *accum.above = next;
            }
            HistogramClass::Bin(bin) => {
                let slot = bin.slot_mut(accum.counts);
                let Some(next) = slot.checked_add(C::ONE) else {
                    return Err(Error::Overflow);
                };
                *slot = next;
            }
        }
        Ok(())
    }

    // Keep `#[inline(always)]`: avoids staging wide arguments across a call boundary on small targets.
    #[inline(always)]
    pub(crate) c0nst fn centered_correlation<C: [c0nst] WindowLane>(
        centered: &[C],
        len: usize,
        lag: usize,
        energy: CenteredEnergy<C::Unsigned>,
    ) -> Result<i32, Error> {
        if lag > len {
            return Err(Error::InvalidConfiguration);
        }
        let Some((window, _)) = centered.split_at_checked(len) else {
            return Err(Error::CapacityExceeded);
        };
        let Some((_, later)) = window.split_at_checked(lag) else {
            return Err(Error::InvalidConfiguration);
        };
        let energy = energy.get();
        // Partial product sums over `window` cannot exceed `energy = sum(window^2)` in magnitude.
        let numerator = if C::fits_wide(energy) {
            bounded_product_sum(window, later)
        } else {
            match checked_product_sum(window, later) {
                Some(numerator) => numerator,
                None => return Err(Error::Overflow),
            }
        };
        C::ratio_to_q30(numerator, energy)
    }

    #[inline(always)]
    c0nst fn bounded_product_sum<C: [c0nst] WindowLane>(left: &[C], right: &[C]) -> C::Wide {
        let mut left = left;
        let mut right = right;
        let mut numerator = C::ZERO_WIDE;
        while let ([first, left_rest @ ..], [second, right_rest @ ..]) = (left, right) {
            numerator = C::wrapping_add_wide(numerator, first.product(*second));
            left = left_rest;
            right = right_rest;
        }
        numerator
    }

    /// [`bounded_product_sum`] with every addition checked, or `None` if one overflows.
    #[inline(always)]
    c0nst fn checked_product_sum<C: [c0nst] WindowLane>(
        left: &[C],
        right: &[C],
    ) -> Option<C::Wide> {
        let mut left = left;
        let mut right = right;
        let mut numerator = C::ZERO_WIDE;
        while let ([first, left_rest @ ..], [second, right_rest @ ..]) = (left, right) {
            let Some(next) = C::add_wide(numerator, first.product(*second)) else {
                return None;
            };
            numerator = next;
            left = left_rest;
            right = right_rest;
        }
        Some(numerator)
    }
}

// Lags run from zero to `LAGS - 1 < MAX_LEN <= 256`.
const _: () = assert!(MAX_PROVEN_BASIC_SAMPLES <= 1 << u8::BITS);

const fn first_non_positive(values: &[i32]) -> Option<NonZeroU8> {
    let mut rest = values;
    let mut lag = 1_usize;
    while let [_, tail @ ..] = rest {
        if let [value, ..] = tail
            && *value <= 0
        {
            return NonZeroU8::new(lag as u8);
        }
        rest = tail;
        lag += 1;
    }
    None
}

const fn first_local_minimum(values: &[i32]) -> Option<NonZeroU8> {
    let mut rest = values;
    let mut lag = 1_usize;
    while let [previous, tail @ ..] = rest {
        if let [value, next, ..] = tail
            && *value < *previous
            && *value < *next
        {
            return NonZeroU8::new(lag as u8);
        }
        rest = tail;
        lag += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arithmetic::ratio_to_q30;
    use crate::fixed_point::{
        FixedPointWord, magnitude_nearest, mean_nearest, standard_deviation_floor,
    };
    use crate::online::{RunningMoments, SuccessiveDifference};
    use crate::policy::Checked;
    use crate::sample::SampleWord;
    use crate::view::{FunctionView, SubView};
    use const_fixed::types::extra::{U8, U16, U24};
    use const_fixed::{FixedI16, FixedI32, FixedU16, FixedU32};

    const MAX: usize = MAX_PROVEN_BASIC_SAMPLES;
    const BINS: usize = 7;
    const LAGS: usize = 9;

    fn positive_u8(lag: usize) -> NonZeroU8 {
        NonZeroU8::new(u8::try_from(lag).expect("fits u8")).expect("positive")
    }

    fn value<S: SampleWord>(raw: i128) -> S {
        S::try_from_i64(i64::try_from(raw).expect("i64")).expect("in the word")
    }

    fn raw<S: SampleWord>(sample: S) -> i128 {
        i128::from(sample.to_i64())
    }

    fn wide_numerator(centered: &[i32], lag: usize) -> i64 {
        let mut total = 0_i128;
        let mut index = lag;
        while index < centered.len() {
            total += i128::from(centered[index - lag]) * i128::from(centered[index]);
            index += 1;
        }
        i64::try_from(total).expect("fits i64")
    }

    #[test]
    fn correlation_matches_wide_arithmetic_at_every_lag() {
        let centered = [
            7,
            -11,
            13,
            0,
            -17,
            19,
            i32::from(i16::MAX),
            i32::from(i16::MIN),
            1,
        ];
        let energy = u64::try_from(wide_numerator(&centered, 0)).expect("non-negative");
        for lag in 0..=centered.len() {
            assert_eq!(
                centered_correlation(&centered, centered.len(), lag, CenteredEnergy::new(energy)),
                ratio_to_q30(wide_numerator(&centered, lag), energy),
                "lag {lag}"
            );
        }
    }

    #[test]
    fn correlation_reads_only_the_selected_length() {
        let centered = [3, -5, 8, -13, i32::MAX, i32::MIN];
        let selected = &centered[..4];
        let energy = u64::try_from(wide_numerator(selected, 0)).expect("non-negative");
        for lag in 0..=selected.len() {
            assert_eq!(
                centered_correlation(&centered, selected.len(), lag, CenteredEnergy::new(energy)),
                centered_correlation(selected, selected.len(), lag, CenteredEnergy::new(energy)),
                "lag {lag}"
            );
        }
    }

    #[test]
    fn correlation_reports_each_error() {
        let centered = [1_i32, 2, 3];
        assert_eq!(
            centered_correlation(&centered, 3, 4, CenteredEnergy::new(14)),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            centered_correlation(&centered, 4, 1, CenteredEnergy::new(14)),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(
            centered_correlation(&centered, 4, 4, CenteredEnergy::new(14)),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(
            centered_correlation(&centered, 4, 5, CenteredEnergy::new(14)),
            Err(Error::InvalidConfiguration)
        );
    }

    #[test]
    fn correlation_reports_accumulator_overflow_but_not_a_large_product() {
        let extreme = [i32::MIN; 3];
        assert_eq!(
            centered_correlation(&extreme, 3, 0, CenteredEnergy::new(3 << 62)),
            Err(Error::Overflow)
        );
        assert!(centered_correlation(&extreme, 2, 1, CenteredEnergy::new(1 << 63)).is_ok());
    }

    fn oracle_product_sum<C: Copy + Into<i128>>(left: &[C], right: &[C]) -> Option<i128> {
        let mut acc = 0_i128;
        let mut carry = 0_i32;
        for (&left, &right) in left.iter().zip(right) {
            let product = left.into() * right.into();
            let (next, overflowed) = acc.overflowing_add(product);
            if overflowed {
                carry += if product > 0 { 1 } else { -1 };
            }
            acc = next;
        }
        (carry == 0).then_some(acc)
    }

    fn check_window<C>(window: &[C])
    where
        C: WindowLane + Into<i128>,
        C::Wide: Into<i128>,
        C::Unsigned: TryFrom<u128>,
    {
        let energy_exact: u128 = window
            .iter()
            .map(|&value| {
                let value: i128 = value.into();
                value.unsigned_abs() * value.unsigned_abs()
            })
            .sum();
        let energy = C::Unsigned::try_from(energy_exact).ok().unwrap();
        for lag in 0..=window.len() {
            let later = &window[lag..];
            let exact = oracle_product_sum(window, later);
            let checked = checked_product_sum(window, later).map(Into::<i128>::into);
            if let Some(checked) = checked {
                assert_eq!(Some(checked), exact, "lag {lag}");
            }
            if C::fits_wide(energy) {
                let bounded: i128 = bounded_product_sum(window, later).into();
                assert_eq!(Some(bounded), exact, "lag {lag}");
                assert_eq!(checked, exact, "lag {lag}");
            }
            let checked_result = match checked_product_sum(window, later) {
                Some(numerator) => C::ratio_to_q30(numerator, energy),
                None => Err(Error::Overflow),
            };
            assert_eq!(
                centered_correlation(window, window.len(), lag, CenteredEnergy::new(energy)),
                checked_result,
                "lag {lag}"
            );
        }
    }

    fn centered_samples<C: TryFrom<i128>>(samples: &[i128]) -> std::vec::Vec<C>
    where
        C::Error: core::fmt::Debug,
    {
        let count = samples.len() as i128;
        let sum: i128 = samples.iter().sum();
        samples
            .iter()
            .map(|&sample| C::try_from(count * sample - sum).unwrap())
            .collect()
    }

    fn test_windows(minimum: i128, maximum: i128) -> std::vec::Vec<std::vec::Vec<i128>> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let span = (maximum - minimum + 1) as u128;
        let mut random = |len: usize| -> std::vec::Vec<i128> {
            (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    minimum + (u128::from(state) % span) as i128
                })
                .collect()
        };
        let mut windows = std::vec::Vec::new();
        for len in [
            1,
            2,
            3,
            7,
            64,
            255,
            MAX_PROVEN_BASIC_SAMPLES,
            MAX_PROVEN_BASIC_SAMPLES + 1,
        ] {
            windows.push(random(len));
            windows.push(std::vec![maximum; len]);
            windows.push(
                (0..len)
                    .map(|index| if index % 2 == 0 { minimum } else { maximum })
                    .collect(),
            );
            let mut impulse = std::vec![minimum; len];
            impulse[len / 2] = maximum;
            windows.push(impulse);
            let mut impulse = std::vec![maximum; len];
            impulse[0] = minimum;
            windows.push(impulse);
            windows.push(
                (0..len)
                    .map(|index| minimum + (maximum - minimum) * index as i128 / len as i128)
                    .collect(),
            );
        }
        windows
    }

    #[test]
    fn both_loops_match_exact_arithmetic_at_every_sample_word() {
        let narrow = [
            (i128::from(i8::MIN), i128::from(i8::MAX)),
            (0, i128::from(u8::MAX)),
            (i128::from(i16::MIN), i128::from(i16::MAX)),
            (0, i128::from(u16::MAX)),
        ];
        for (minimum, maximum) in narrow {
            for window in test_windows(minimum, maximum) {
                check_window::<i32>(&centered_samples(&window));
            }
        }
        let wide = [
            (i128::from(i32::MIN), i128::from(i32::MAX)),
            (0, i128::from(u32::MAX)),
        ];
        for (minimum, maximum) in wide {
            for window in test_windows(minimum, maximum) {
                check_window::<i64>(&centered_samples(&window));
            }
        }
    }

    #[test]
    fn the_energy_bound_selects_the_loop_at_its_edge() {
        let at_bound_i32 = [2_147_483_647_i32, -2_147_483_525, 729_778, -17];
        let at_bound_i64 = [
            9_223_372_036_854_775_787_i64,
            -9_223_372_036_854_775_787,
            27_834_569_165,
            -3_239_542,
        ];
        let energy = |window: &[i128]| -> u128 {
            window.iter().map(|value| value.unsigned_abs().pow(2)).sum()
        };
        let wide_i32: std::vec::Vec<i128> = at_bound_i32.iter().map(|&v| v.into()).collect();
        let wide_i64: std::vec::Vec<i128> = at_bound_i64.iter().map(|&v| v.into()).collect();
        assert_eq!(energy(&wide_i32), i64::MAX as u128);
        assert_eq!(energy(&wide_i64), i128::MAX as u128);
        assert!(<i32 as WindowLane>::fits_wide(i64::MAX as u64));
        assert!(!<i32 as WindowLane>::fits_wide(i64::MAX as u64 + 1));
        assert!(<i64 as WindowLane>::fits_wide(i128::MAX as u128));
        assert!(!<i64 as WindowLane>::fits_wide(i128::MAX as u128 + 1));
        check_window(&at_bound_i32);
        check_window(&at_bound_i64);
        check_window(&[i32::MIN, i32::MIN]);
        check_window(&[i32::MIN, i32::MIN, 1]);
        check_window(&[i64::MIN, i64::MIN]);
        check_window(&[i64::MIN, i64::MIN, 1]);
    }

    struct Model {
        minimum: i128,
        maximum: i128,
        sum: i128,
        squares: i128,
        variance_numerator: i128,
        absolute_differences: i128,
        counts: [u32; BINS],
        below: u32,
        above: u32,
        mode: Option<usize>,
        correlations: Option<std::vec::Vec<i32>>,
    }

    fn q30(numerator: i128, denominator: i128) -> i32 {
        let magnitude = (numerator.unsigned_abs() << 30) / denominator.unsigned_abs();
        let magnitude = i64::try_from(magnitude).expect("at most 2^30");
        i32::try_from(if numerator < 0 { -magnitude } else { magnitude }).expect("i32")
    }

    fn model(samples: &[i128], lower: i128, upper: i128, lags: &[usize]) -> Model {
        let n = samples.len() as i128;
        let sum: i128 = samples.iter().sum();
        let squares: i128 = samples.iter().map(|x| x * x).sum();
        let mut counts = [0_u32; BINS];
        let (mut below, mut above) = (0, 0);
        for &x in samples {
            if x < lower {
                below += 1;
            } else if x > upper {
                above += 1;
            } else {
                counts[((x - lower) * BINS as i128 / (upper - lower + 1)) as usize] += 1;
            }
        }
        let mut mode = None;
        let mut best = 0;
        for (index, &count) in counts.iter().enumerate() {
            if count > best {
                best = count;
                mode = Some(index);
            }
        }
        let centered: std::vec::Vec<i128> = samples.iter().map(|x| n * x - sum).collect();
        let energy: i128 = centered.iter().map(|c| c * c).sum();
        let correlations = (energy != 0).then(|| {
            lags.iter()
                .map(|&lag| {
                    let numerator: i128 = (0..samples.len() - lag)
                        .map(|i| centered[i] * centered[i + lag])
                        .sum();
                    q30(numerator, energy)
                })
                .collect()
        });
        Model {
            minimum: *samples.iter().min().expect("non-empty"),
            maximum: *samples.iter().max().expect("non-empty"),
            sum,
            squares,
            variance_numerator: n * squares - sum * sum,
            absolute_differences: samples.windows(2).map(|w| (w[1] - w[0]).abs()).sum(),
            counts,
            below,
            above,
            mode,
            correlations,
        }
    }

    fn expected_first_non_positive(values: &[i32]) -> Option<usize> {
        (1..values.len()).find(|&lag| values[lag] <= 0)
    }

    fn expected_first_local_minimum(values: &[i32]) -> Option<usize> {
        (1..values.len().saturating_sub(1))
            .find(|&lag| values[lag] < values[lag - 1] && values[lag] < values[lag + 1])
    }

    fn wide<T: Into<u128>>(value: T) -> i128 {
        i128::try_from(value.into()).expect("i128")
    }

    fn check_summary<C: CounterWord, S: WindowWord>(
        summary: &WindowSummary<C, S>,
        m: &Model,
        words: &[S],
    ) where
        S::SquareSum: Into<u128>,
    {
        let n = words.len() as i128;
        assert_eq!(i128::from(summary.samples.to_u64()), n);
        assert_eq!(
            (raw(summary.minimum), raw(summary.maximum)),
            (m.minimum, m.maximum)
        );
        let sum: i128 = summary.sum.into();
        assert_eq!(sum, m.sum);
        assert_eq!(wide(summary.sum_of_squares), m.squares);
        let mut moments = RunningMoments::<Checked, u32, S>::new();
        for &word in words {
            moments.update(word).expect("update");
        }
        assert_eq!(
            Some(summary.mean),
            moments.snapshot().expect("samples").mean()
        );
        assert_eq!(
            wide(summary.population_variance.numerator),
            m.variance_numerator
        );
        assert_eq!(
            i128::from(summary.population_variance.denominator.get()),
            n * n
        );
        assert_eq!(i128::from(summary.differences.to_u64()), n - 1);
        assert_eq!(
            i128::from(summary.absolute_difference_sum),
            m.absolute_differences
        );
        match summary.mean_absolute_difference {
            None => assert_eq!(n, 1),
            Some(ratio) => assert_eq!(
                (
                    i128::from(ratio.numerator),
                    i128::from(ratio.denominator.get())
                ),
                (m.absolute_differences, n - 1)
            ),
        }
    }

    fn basic_against_model<S: WindowWord>(samples: &[i128], lower: i128, upper: i128)
    where
        S::SquareSum: Into<u128>,
    {
        let bounds = HistogramBounds::new(value::<S>(lower), value::<S>(upper)).expect("bounds");
        let profile = BasicProfile::<MAX, BINS, LAGS, u32, S>::new(bounds).expect("valid");
        assert_eq!(profile.histogram_bounds(), bounds);
        let words: std::vec::Vec<S> = samples.iter().map(|&x| value(x)).collect();
        let mut workspace = Workspace::<MAX, BINS, LAGS, u32, S>::default();
        let lags: std::vec::Vec<usize> = (0..LAGS.min(samples.len())).collect();
        let m = model(samples, lower, upper, &lags);
        let result = profile
            .evaluate(&words[..], &mut workspace)
            .expect("evaluates");
        check_summary(&result.summary, &m, &words);
        assert_eq!(result.histogram.counts, &m.counts);
        assert_eq!(
            (result.histogram.below, result.histogram.above),
            (m.below, m.above)
        );
        assert_eq!(
            result
                .histogram
                .mode
                .map(|mode| (usize::try_from(mode.bin).expect("usize"), mode.count.get())),
            m.mode.map(|bin| (bin, m.counts[bin]))
        );
        match result.autocorrelation {
            Autocorrelation::Undefined(AutocorrelationUndefined::ZeroVariance) => {
                assert_eq!(m.correlations, None);
            }
            Autocorrelation::Defined(snapshot) => {
                let expected = m.correlations.as_deref().expect("defined correlations");
                assert_eq!(snapshot.values_q30, expected);
                assert_eq!(
                    snapshot.first_non_positive,
                    expected_first_non_positive(expected).map(positive_u8)
                );
                assert_eq!(
                    snapshot.first_local_minimum,
                    expected_first_local_minimum(expected).map(positive_u8)
                );
            }
        }
    }

    fn compact_against_model<S: WindowWord>(samples: &[i128])
    where
        S::SquareSum: Into<u128>,
    {
        const SELECTED: [u8; 4] = [0, 1, 5, 200];
        let profile = CompactProfile::<MAX, 4, u32, S>::new(SELECTED).expect("valid");
        assert_eq!(profile.selected_lags(), &SELECTED);
        let words: std::vec::Vec<S> = samples.iter().map(|&x| value(x)).collect();
        let mut workspace = CompactWorkspace::<MAX, 4, S>::default();
        let lags: std::vec::Vec<u8> = SELECTED
            .into_iter()
            .filter(|&lag| usize::from(lag) < samples.len())
            .collect();
        let model_lags: std::vec::Vec<usize> = lags.iter().copied().map(usize::from).collect();
        let m = model(samples, 0, 0, &model_lags);
        let result = profile
            .evaluate(&words[..], &mut workspace)
            .expect("evaluates");
        check_summary(&result.summary, &m, &words);
        assert_eq!(result.autocorrelation.lags, &lags[..]);
        assert_eq!(
            result.autocorrelation.values_q30,
            m.correlations
                .as_deref()
                .ok_or(AutocorrelationUndefined::ZeroVariance)
        );
    }

    fn stream(lo: i128, hi: i128, length: usize, seed: u64) -> std::vec::Vec<i128> {
        let mut state = seed;
        let span = (hi - lo) as u128 + 1;
        (0..length)
            .map(|index| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                match index % 13 {
                    0 => lo,
                    1 => hi,
                    2..=4 => lo + ((u128::from(state >> 11) % span) as i128) / 64,
                    _ => lo + (u128::from(state >> 11) % span) as i128,
                }
            })
            .collect()
    }

    fn every_case<S: WindowWord>()
    where
        S::SquareSum: Into<u128>,
    {
        let (lo, hi) = (raw(S::MIN), raw(S::MAX));
        let quarter = (hi - lo) / 4;
        let (lower, upper) = (lo + quarter, hi - quarter);
        let mut cases: std::vec::Vec<std::vec::Vec<i128>> = std::vec![
            std::vec![lo],
            std::vec![hi],
            std::vec![lo, hi],
            std::vec![hi; MAX],
            std::vec![lo; MAX],
            (0..MAX).map(|i| if i % 2 == 0 { lo } else { hi }).collect(),
            (0..MAX).map(|i| if i == 0 { lo } else { hi }).collect(),
            (0..MAX)
                .map(|i| if i < MAX / 2 { lo } else { hi })
                .collect(),
            (0..MAX as i128)
                .map(|i| lo + (hi - lo) * i / (MAX as i128 - 1))
                .collect(),
            (0..37).map(|i| if i == 18 { hi } else { lower }).collect(),
        ];
        for (seed, length) in [(3, MAX), (5, 1), (7, 2), (11, 3), (13, 100), (17, 255)] {
            cases.push(stream(lo, hi, length, seed));
        }
        for samples in &cases {
            basic_against_model::<S>(samples, lower, upper);
            basic_against_model::<S>(samples, lo, hi);
            compact_against_model::<S>(samples);
        }
    }

    #[test]
    fn integer_and_fixed_point_words_match_exact_model() {
        every_case::<i32>();
        every_case::<u32>();
        every_case::<i16>();
        every_case::<u16>();
        every_case::<i8>();
        every_case::<u8>();
        every_case::<FixedI32<U16>>();
        every_case::<FixedU32<U24>>();
        every_case::<FixedI16<U8>>();
    }

    #[test]
    fn fixed_point_is_raw_bit_identical() {
        let bits: std::vec::Vec<i32> = stream(i128::from(i32::MIN), i128::from(i32::MAX), 200, 23)
            .into_iter()
            .map(|x| i32::try_from(x).expect("i32"))
            .collect();
        let fixed: std::vec::Vec<FixedI32<U16>> =
            bits.iter().map(|&b| FixedI32::from_bits(b)).collect();
        let integer = BasicProfile::<MAX, BINS, LAGS, u32, i32>::new(
            HistogramBounds::new(-1_000_000, 1_000_000).expect("bounds"),
        )
        .expect("valid");
        let fixed_profile = BasicProfile::<MAX, BINS, LAGS, u32, FixedI32<U16>>::new(
            HistogramBounds::new(
                FixedI32::from_bits(-1_000_000),
                FixedI32::from_bits(1_000_000),
            )
            .expect("bounds"),
        )
        .expect("valid");
        let mut a = Workspace::<MAX, BINS, LAGS, u32, i32>::new();
        let mut b = Workspace::<MAX, BINS, LAGS, u32, FixedI32<U16>>::new();
        let left = integer.evaluate(&bits[..], &mut a).expect("evaluates");
        let right = fixed_profile
            .evaluate(&fixed[..], &mut b)
            .expect("evaluates");
        assert_eq!(left.summary.sum, right.summary.sum);
        assert_eq!(left.summary.sum_of_squares, right.summary.sum_of_squares);
        assert_eq!(
            left.summary.population_variance,
            right.summary.population_variance
        );
        assert_eq!(left.histogram.counts, right.histogram.counts);
        assert_eq!(left.autocorrelation, right.autocorrelation);
    }

    #[test]
    fn errors_capacities_and_transactional_workspace() {
        let bounds = HistogramBounds::new(0_i32, 9).expect("bounds");
        assert_eq!(
            BasicProfile::<0, BINS, 1, u32, i32>::new(bounds),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BasicProfile::<257, BINS, 1, u32, i32>::new(bounds),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BasicProfile::<4, 0, 1, u32, i32>::new(bounds),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BasicProfile::<4, BINS, 0, u32, i32>::new(bounds),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BasicProfile::<4, BINS, LAGS, u32, i32>::new(bounds),
            Err(Error::InvalidConfiguration)
        );

        assert_eq!(
            CompactProfile::<0, 1, u32, i32>::new([0]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CompactProfile::<257, 1, u32, i32>::new([0]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CompactProfile::<256, 1, u8, i32>::new([0]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CompactProfile::<8, 0, u32, i32>::new([]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CompactProfile::<8, 1, u32, i32>::new([8]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CompactProfile::<8, 2, u32, i32>::new([2, 2]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CompactProfile::<8, 2, u32, i32>::new([3, 2]),
            Err(Error::InvalidConfiguration)
        );

        let profile = BasicProfile::<16, BINS, 4, u32, i32>::new(bounds).expect("valid");
        assert_eq!(profile.requirements(0), Err(Error::EmptyInput));
        assert_eq!(profile.requirements(17), Err(Error::CapacityExceeded));
        let req = profile.requirements(6).expect("valid");
        assert_eq!(req.samples, 6);
        assert_eq!(req.evaluated_lags, 4);
        assert_eq!(req.sample_reads, 12);
        assert_eq!(req.autocorrelation_products, 6 + 5 + 4 + 3);

        let mut workspace = Workspace::<16, BINS, 4, u32, i32>::new();
        assert_eq!(
            profile
                .evaluate(&[0_i32; 0][..], &mut workspace)
                .map(|_| ()),
            Err(Error::EmptyInput)
        );
        assert_eq!(
            profile
                .evaluate(&[0_i32; 17][..], &mut workspace)
                .map(|_| ()),
            Err(Error::CapacityExceeded)
        );
        let broken_first = FunctionView::new(4, |_index: usize| None);
        assert_eq!(
            profile.evaluate(&broken_first, &mut workspace).map(|_| ()),
            Err(Error::ViewContractViolation)
        );
        let broken_later = FunctionView::new(4, |index: usize| (index < 3).then_some(i32::MAX));
        assert_eq!(
            profile.evaluate(&broken_later, &mut workspace).map(|_| ()),
            Err(Error::ViewContractViolation)
        );

        let compact = CompactProfile::<16, 2, u32, u32>::new([0, 1]).expect("valid");
        #[allow(clippy::clone_on_copy)]
        let compact_copy = compact.clone();
        assert_eq!(compact_copy, compact);
        assert_eq!(compact.requirements(0), Err(Error::EmptyInput));
        assert_eq!(compact.requirements(17), Err(Error::CapacityExceeded));
        let mut workspace = CompactWorkspace::<16, 2, u32>::new();
        compact
            .evaluate(&[u32::MAX, 0, 7][..], &mut workspace)
            .expect("evaluates");
        let before = workspace.clone();
        let broken = FunctionView::new(5, |index: usize| (index < 4).then_some(u32::MAX));
        assert_eq!(
            compact.evaluate(&broken, &mut workspace).map(|_| ()),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(workspace, before);
    }

    #[test]
    fn views_and_workspace_widths_follow_the_word() {
        let samples = [i32::MIN, -1, 0, 1, i32::MAX];
        let sub = SubView::new(&samples, 1, 3).expect("in range");
        let profile = CompactProfile::<8, 1, u8, i32>::new([1]).expect("valid");
        let mut workspace = CompactWorkspace::<8, 1, i32>::new();
        let result = profile.evaluate(&sub, &mut workspace).expect("evaluates");
        assert_eq!(result.summary.sum, 0);

        let i16_profile = CompactProfile::<MAX, 1, u16, i16>::new([1]).expect("valid");
        let i32_profile = CompactProfile::<MAX, 1, u16, i32>::new([1]).expect("valid");
        let u8_profile = CompactProfile::<MAX, 1, u16, u8>::new([1]).expect("valid");
        assert_eq!(
            i16_profile.requirements(1).expect("valid").workspace_bytes,
            MAX * 4 + 4
        );
        assert_eq!(
            u8_profile.requirements(1).expect("valid").workspace_bytes,
            MAX * 4 + 4
        );
        assert_eq!(
            i32_profile.requirements(1).expect("valid").workspace_bytes,
            MAX * 8 + core::mem::align_of::<i64>()
        );
        let max_lag_profile = BasicProfile::<MAX, BINS, MAX, u16, i16>::new(
            HistogramBounds::new(-8, 7).expect("bounds"),
        )
        .expect("valid");
        assert_eq!(
            max_lag_profile
                .requirements(MAX)
                .expect("valid")
                .autocorrelation_products,
            32_896
        );
    }

    fn conversions_agree<S: WindowWord + FixedPointWord>()
    where
        S::Magnitude: core::fmt::Debug + PartialEq,
    {
        let (lo, hi) = (raw(S::MIN), raw(S::MAX));
        let samples: std::vec::Vec<S> = stream(lo, hi, 200, 29).into_iter().map(value).collect();
        let profile = CompactProfile::<MAX, 1, u16, S>::new([1]).expect("valid");
        let mut workspace = CompactWorkspace::<MAX, 1, S>::new();
        let summary = profile
            .evaluate(&samples[..], &mut workspace)
            .expect("evaluates")
            .summary;
        let mut moments = RunningMoments::<Checked, u32, S>::new();
        let mut diffs = SuccessiveDifference::<Checked, u32, S>::new();
        for &sample in &samples {
            moments.update(sample).expect("update");
            diffs.update(sample).expect("update");
        }
        let snapshot = moments.snapshot().expect("samples");
        let diff_snapshot = diffs.snapshot().expect("samples");
        assert_eq!(
            mean_nearest::<S>(summary.mean),
            mean_nearest::<S>(snapshot.mean().expect("complete"))
        );
        assert_eq!(
            standard_deviation_floor::<S, _>(summary.population_variance),
            standard_deviation_floor::<S, _>(snapshot.population_variance().expect("complete"))
        );
        assert_eq!(
            magnitude_nearest::<S>(summary.mean_absolute_difference.expect("defined")),
            magnitude_nearest::<S>(diff_snapshot.mean_absolute().expect("defined"))
        );
    }

    #[test]
    fn fixed_point_conversions_take_window_summaries() {
        conversions_agree::<FixedU32<U24>>();
        conversions_agree::<FixedI32<U16>>();
        conversions_agree::<FixedI16<U8>>();
        conversions_agree::<FixedU16<U8>>();
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_windowed_profiles_are_const_evaluable_on_nightly() {
        const BASIC_SUM: i64 = {
            let bounds = match HistogramBounds::<i16>::new(-20, 20) {
                Ok(bounds) => bounds,
                Err(_) => panic!("valid bounds"),
            };
            let profile = match BasicProfile::<8, 4, 3, u8, i16>::new(bounds) {
                Ok(profile) => profile,
                Err(_) => panic!("valid profile"),
            };
            let mut workspace = Workspace::<8, 4, 3, u8, i16>::new();
            let samples = [-10_i16, 4, 12, -2, 8];
            let result = match profile.evaluate(&samples, &mut workspace) {
                Ok(result) => result,
                Err(_) => panic!("valid evaluation"),
            };
            result.summary.sum
        };
        const COMPACT_SUM: i64 = {
            let profile = match CompactProfile::<8, 2, u8, i16>::new([0, 2]) {
                Ok(profile) => profile,
                Err(_) => panic!("valid profile"),
            };
            let mut workspace = CompactWorkspace::<8, 2, i16>::new();
            let samples = [-10_i16, 4, 12, -2, 8];
            let sub = match SubView::new(&samples, 1, 4) {
                Ok(sub) => sub,
                Err(_) => panic!("valid subview"),
            };
            let result = match profile.evaluate(&sub, &mut workspace) {
                Ok(result) => result,
                Err(_) => panic!("valid evaluation"),
            };
            result.summary.sum
        };
        assert_eq!(BASIC_SUM, 12);
        assert_eq!(COMPACT_SUM, 22);
    }
}

#[cfg(test)]
mod counter_word_tests {
    use super::{BasicProfile, WindowResult, Workspace};
    use crate::distribution::{BucketView, ExactDistributionQueries, Quantile, ValueBounds};
    use crate::histogram::HistogramBounds;
    use crate::policy::CounterWord;
    use crate::{Error, Quality};

    fn bounds() -> HistogramBounds<i16> {
        HistogramBounds::new(-8, 7).expect("valid")
    }

    #[test]
    fn u8_bins_hold_a_255_sample_window_in_one_bin() {
        let profile = BasicProfile::<255, 8, 8, u8, i16>::new(bounds()).expect("valid");
        let mut workspace = Workspace::new();
        let result = profile
            .evaluate(&[0_i16; 255][..], &mut workspace)
            .expect("evaluates");
        let bin = usize::try_from(result.histogram.mode.expect("mode").bin).expect("usize");
        assert_eq!(result.histogram.counts[bin], u8::MAX);
        assert_eq!(result.histogram.mode.expect("mode").count.get(), u8::MAX);
        assert_eq!(result.histogram.samples, u8::MAX);
        assert_eq!(result.summary.samples, u8::MAX);
        assert_eq!(result.summary.differences, 254);
        assert_eq!((result.histogram.below, result.histogram.above), (0, 0));
    }

    #[test]
    fn u8_tails_hold_a_255_sample_window() {
        let profile = BasicProfile::<255, 8, 8, u8, i16>::new(bounds()).expect("valid");
        let mut workspace = Workspace::new();
        let below = profile
            .evaluate(&[-9_i16; 255][..], &mut workspace)
            .expect("evaluates");
        assert_eq!((below.histogram.below, below.histogram.above), (u8::MAX, 0));
        assert_eq!(below.histogram.mode, None);
        let above = profile
            .evaluate(&[8_i16; 255][..], &mut workspace)
            .expect("evaluates");
        assert_eq!((above.histogram.below, above.histogram.above), (0, u8::MAX));
        assert_eq!(above.histogram.mode, None);
    }

    #[test]
    fn u16_bins_hold_a_256_sample_window_in_one_bin() {
        let profile = BasicProfile::<256, 8, 8, u16, i16>::new(bounds()).expect("valid");
        let mut workspace = Workspace::new();
        let result = profile
            .evaluate(&[0_i16; 256][..], &mut workspace)
            .expect("evaluates");
        let bin = usize::try_from(result.histogram.mode.expect("mode").bin).expect("usize");
        assert_eq!(result.histogram.counts[bin], 256);
        assert_eq!(result.histogram.mode.expect("mode").count.get(), 256);
    }

    #[test]
    fn the_counter_word_must_hold_max_len() {
        assert!(BasicProfile::<255, 8, 8, u8, i16>::new(bounds()).is_ok());
        assert_eq!(
            BasicProfile::<256, 8, 8, u8, i16>::new(bounds()),
            Err(Error::InvalidConfiguration)
        );
        assert!(BasicProfile::<256, 8, 8, u16, i16>::new(bounds()).is_ok());
    }

    #[test]
    fn every_counter_word_gives_the_same_window() {
        let samples: [i16; 200] =
            core::array::from_fn(|index| ((index * 7_919 + 13) % 21) as i16 - 10);
        let narrow = BasicProfile::<200, 8, 8, u8, i16>::new(bounds()).expect("valid");
        let wide = BasicProfile::<200, 8, 8, u32, i16>::new(bounds()).expect("valid");
        let (mut narrow_space, mut wide_space) = (Workspace::new(), Workspace::new());
        let left = narrow
            .evaluate(&samples[..], &mut narrow_space)
            .expect("evaluates");
        let right = wide
            .evaluate(&samples[..], &mut wide_space)
            .expect("evaluates");
        assert_eq!(widened(&left), widened(&right));
        assert_eq!(left.autocorrelation, right.autocorrelation);
        assert!(
            left.histogram
                .counts
                .iter()
                .map(|&count| u32::from(count))
                .eq(right.histogram.counts.iter().copied())
        );
    }

    /// Every count of a result widened to `u64`, with the summary's other scalars.
    fn widened<C: CounterWord>(result: &WindowResult<'_, C, i16>) -> [i128; 13] {
        let summary = result.summary;
        let histogram = result.histogram;
        let mode = histogram.mode.map_or((-1, 0), |mode| {
            (i128::from(mode.bin), C::nonzero_get(mode.count).to_u64())
        });
        [
            i128::from(summary.samples.to_u64()),
            i128::from(summary.differences.to_u64()),
            i128::from(summary.minimum),
            i128::from(summary.maximum),
            i128::from(summary.sum),
            i128::from(summary.sum_of_squares),
            i128::from(summary.absolute_difference_sum),
            i128::from(histogram.below.to_u64()),
            i128::from(histogram.above.to_u64()),
            i128::from(histogram.samples.to_u64()),
            mode.0,
            i128::from(mode.1),
            i128::from(summary.population_variance.numerator),
        ]
    }

    #[test]
    fn window_histogram_implements_bucket_view_and_bin_bounds() {
        let profile = BasicProfile::<16, 4, 2, u8, i16>::new(bounds()).expect("valid");
        let mut workspace = Workspace::new();
        let result = profile
            .evaluate(&[-10_i16, -8, -5, 0, 7, 12][..], &mut workspace)
            .expect("evaluates");
        let hist = result.histogram;
        assert_eq!(hist.bucket_slots(), 6);
        assert_eq!(hist.samples(), 6);
        assert_eq!(hist.quality(), Quality::Complete);
        assert_eq!(
            hist.bin_bounds(0),
            Some(HistogramBounds::new(-8, -5).expect("valid"))
        );
        assert_eq!(hist.bin_bounds(4), None);
        assert_eq!(
            hist.bucket(0).map(|b| (b.values, b.count)),
            Some((ValueBounds::new(i16::MIN, -9).expect("valid"), 1))
        );
        let median = Quantile::new(1, 2).expect("valid");
        assert_eq!(
            hist.quantile_bounds(median)
                .expect("valid")
                .map(|q| q.values),
            Some(ValueBounds::new(-8, -5).expect("valid"))
        );
    }

    #[test]
    fn rejected_windows_leave_the_workspace_bit_identical() {
        let profile = BasicProfile::<16, 8, 8, u8, i16>::new(bounds()).expect("valid");
        let mut workspace = Workspace::new();
        profile
            .evaluate(&[3_i16, -4, 7, 7, -8, 0, 1][..], &mut workspace)
            .expect("evaluates");
        let before = (
            workspace.centered,
            workspace.histogram,
            workspace.autocorrelation_q30,
        );
        assert_eq!(
            profile.evaluate(&[] as &[i16], &mut workspace).map(|_| ()),
            Err(Error::EmptyInput)
        );
        assert_eq!(
            profile
                .evaluate(&[0_i16; 17][..], &mut workspace)
                .map(|_| ()),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(
            (
                workspace.centered,
                workspace.histogram,
                workspace.autocorrelation_q30
            ),
            before
        );
    }
}

#[cfg(test)]
mod bounds_type_tests {
    use const_fixed::FixedI16;
    use const_fixed::types::extra::U8;

    use super::{BasicProfile, Workspace};
    use crate::Error;
    use crate::histogram::const_bounds_tests::samples;
    use crate::histogram::{
        ConstBounds, ConstFixedBounds, HistogramBounds, LinearBounds, PrecomputedBounds,
    };
    use crate::sample::WindowWord;

    const LEN: usize = 64;

    fn check<const BINS: usize, S: WindowWord, B: LinearBounds<S>>(
        runtime: HistogramBounds<S>,
        bounds: B,
    ) {
        assert_eq!(LinearBounds::bounds(&bounds), runtime);
        let reference = BasicProfile::<LEN, BINS, 4, u8, S>::new(runtime).expect("valid");
        let profile = BasicProfile::<LEN, BINS, 4, u8, S, B>::new(bounds).expect("valid");
        let mut expected = Workspace::new();
        let mut actual = Workspace::new();
        for window in samples::<BINS, S>(runtime).chunks(LEN) {
            let actual_result = profile.evaluate(window, &mut actual).expect("evaluates");
            let expected_result = reference
                .evaluate(window, &mut expected)
                .expect("evaluates");
            assert_eq!(actual_result, expected_result);
        }
        let empty: [S; 0] = [];
        assert_eq!(
            profile.evaluate(&empty[..], &mut actual).map(|_| ()),
            Err(Error::EmptyInput)
        );
        let long = [runtime.lower(); LEN + 1];
        assert_eq!(
            profile.evaluate(&long[..], &mut actual).map(|_| ()),
            Err(Error::CapacityExceeded)
        );
    }

    fn runtime<S: WindowWord>(lower: S, upper: S) -> HistogramBounds<S> {
        HistogramBounds::new(lower, upper).expect("ordered")
    }

    #[test]
    fn every_bounds_type_gives_the_runtime_bounds_results() {
        let supply = runtime::<i16>(0, 15_999);
        check::<32, i16, _>(
            supply,
            PrecomputedBounds::<32, i16>::new(supply).expect("valid"),
        );
        check::<32, i16, _>(supply, ConstBounds::<0, 15_999>);
        let power = runtime::<i16>(-256, 255);
        check::<32, i16, _>(
            power,
            PrecomputedBounds::<32, i16>::new(power).expect("valid"),
        );
        check::<32, i16, _>(power, ConstBounds::<-256, 255>);
        let narrow = runtime::<i32>(-1_000_000, 1_000_000);
        check::<8, i32, _>(
            narrow,
            PrecomputedBounds::<8, i32>::new(narrow).expect("valid"),
        );
        check::<8, i32, _>(narrow, ConstBounds::<-1_000_000, 1_000_000>);
        let full = runtime(i32::MIN, i32::MAX);
        check::<32, i32, _>(
            full,
            PrecomputedBounds::<32, i32>::new(full).expect("valid"),
        );
        check::<32, i32, _>(
            full,
            ConstBounds::<{ i32::MIN as i64 }, { i32::MAX as i64 }>,
        );
        let amps = runtime(
            FixedI16::<U8>::from_bits(-4096),
            FixedI16::<U8>::from_bits(4095),
        );
        check::<8, FixedI16<U8>, _>(
            amps,
            PrecomputedBounds::<8, FixedI16<U8>>::new(amps).expect("valid"),
        );
        check::<8, FixedI16<U8>, _>(amps, ConstFixedBounds::<FixedI16<U8>, -4096, 4095>::NEW);
    }

    #[test]
    fn accessors_and_const_items_work_for_every_bounds_type() {
        const SUPPLY: HistogramBounds<i16> = match HistogramBounds::from_i16(0, 15_999) {
            Ok(bounds) => bounds,
            Err(_) => panic!("ordered"),
        };
        const PRECOMPUTED: BasicProfile<LEN, 32, 4, u8, i16, PrecomputedBounds<32, i16>> =
            match PrecomputedBounds::from_i16(SUPPLY) {
                Ok(bounds) => match BasicProfile::new(bounds) {
                    Ok(profile) => profile,
                    Err(_) => panic!("valid"),
                },
                Err(_) => panic!("valid"),
            };
        const CONSTANT: BasicProfile<LEN, 32, 4, u8, i16, ConstBounds<0, 15_999>> =
            match BasicProfile::new(ConstBounds) {
                Ok(profile) => profile,
                Err(_) => panic!("valid"),
            };
        const BOUNDS: HistogramBounds<i16> = PRECOMPUTED.histogram_bounds();
        assert_eq!(BOUNDS, SUPPLY);
        assert_eq!(PRECOMPUTED.histogram_bounds(), SUPPLY);
        assert_eq!(CONSTANT.histogram_bounds(), SUPPLY);
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_basic_profile_evaluates_const_and_precomputed_bounds() {
        const SUMS: (i64, i64, HistogramBounds<i16>) = {
            let const_profile =
                match BasicProfile::<8, 4, 3, u8, i16, ConstBounds<-20, 20>>::new(ConstBounds) {
                    Ok(profile) => profile,
                    Err(_) => panic!("valid"),
                };
            let bounds = const_profile.histogram_bounds();
            let precomputed = match PrecomputedBounds::<4, i16>::new(bounds) {
                Ok(p) => p,
                Err(_) => panic!("valid"),
            };
            let pre_profile = match BasicProfile::<8, 4, 3, u8, i16, _>::new(precomputed) {
                Ok(profile) => profile,
                Err(_) => panic!("valid"),
            };
            let mut ws_a = Workspace::<8, 4, 3, u8, i16>::new();
            let mut ws_b = Workspace::<8, 4, 3, u8, i16>::new();
            let samples = [-10_i16, 4, 12, -2, 8];
            let a = match const_profile.evaluate(&samples, &mut ws_a) {
                Ok(r) => r.summary.sum,
                Err(_) => 0,
            };
            let b = match pre_profile.evaluate(&samples, &mut ws_b) {
                Ok(r) => r.summary.sum,
                Err(_) => 0,
            };
            (a, b, bounds)
        };
        assert_eq!(SUMS.0, 12);
        assert_eq!(SUMS.1, 12);
        assert_eq!(SUMS.2, HistogramBounds::new(-20, 20).expect("valid"));
    }
}
