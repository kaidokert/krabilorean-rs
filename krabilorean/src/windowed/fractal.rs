//! Bounded fixed-point multiscale, fractal-dimension, and sample-entropy analysis over one window.
//!
//! Algorithms are selected at compile time through [`FractalBuilder`]; unselected algorithms occupy
//! zero workspace, zero output bytes, and compile out.

use core::marker::PhantomData;
use core::mem::size_of;
use core::num::NonZeroU128;

use const_fixed::types::I16F16;
use const_num_traits::Positive;

use crate::arithmetic::{
    divide_nearest_i128_to_i32, divide_u128, isqrt, log2_q16_u128, shl_exact_i128, shl_exact_u128,
};
use crate::metadata::{
    Descriptor, FRACTAL_DFA, FRACTAL_HIGUCHI, FRACTAL_HURST, FRACTAL_KATZ, FRACTAL_PETROSIAN,
    FRACTAL_SAMPLE_ENTROPY, FractalProfileDescriptor,
};
use crate::personality::PersonalityWord;
use crate::sealed::Internal;
use crate::view::SampleView;
use crate::{Error, Quality};

/// Maximum window length covered by the fractal integer-lane headroom proofs.
pub const MAX_VALIDATED_FRACTAL_SAMPLES: usize = 128;

/// Maximum sample-entropy embedding dimension `m`.
pub const MAX_VALIDATED_SAMPLE_ENTROPY_EMBEDDING: usize = 8;

const LN_2_Q16: u64 = 45_426;

const fn growth_bits(samples: usize) -> u32 {
    match samples.checked_next_power_of_two() {
        Some(power) => power.trailing_zeros(),
        None => usize::BITS,
    }
}

/// Signed bits required for DFA integrated-series values over `samples` words of `bits` bits.
pub const fn dfa_integrated_bits(bits: u32, samples: usize) -> u32 {
    bits.saturating_add(growth_bits(samples).saturating_mul(2))
}

/// Signed bits required for DFA block-fit products and SSE numerators over `samples` words of `bits` bits.
pub const fn dfa_fit_bits(bits: u32, samples: usize) -> u32 {
    bits.saturating_mul(2)
        .saturating_add(growth_bits(samples).saturating_mul(9))
        .saturating_sub(3)
}

/// Unsigned bits required for R/S block variance numerators over `samples` words of `bits` bits.
pub const fn rescaled_range_variance_bits(bits: u32, samples: usize) -> u32 {
    bits.saturating_mul(2)
        .saturating_add(growth_bits(samples).saturating_mul(2))
}

/// Unsigned bits required for Q16 Higuchi offset lengths over `samples` words of `bits` bits.
pub const fn higuchi_length_bits(bits: u32, samples: usize) -> u32 {
    bits.saturating_add(growth_bits(samples)).saturating_add(16)
}

/// Unsigned bits required for Katz path lengths over `samples` words of `bits` bits.
pub const fn katz_path_bits(bits: u32, samples: usize) -> u32 {
    bits.saturating_add(growth_bits(samples))
}

/// Returns whether every fractal estimator fits its integer lanes for `samples` words of `bits` bits.
pub const fn fractal_word_admits(bits: u32, samples: usize) -> bool {
    bits > 0
        && bits <= u32::BITS
        && dfa_integrated_bits(bits, samples) <= 63
        && dfa_fit_bits(bits, samples) <= 127
        && rescaled_range_variance_bits(bits, samples) <= 96
        && higuchi_length_bits(bits, samples) <= 64
        && katz_path_bits(bits, samples) <= 64
}

const _: () = {
    assert!(!fractal_word_admits(0, MAX_VALIDATED_FRACTAL_SAMPLES));
    assert!(fractal_word_admits(
        u32::BITS,
        MAX_VALIDATED_FRACTAL_SAMPLES
    ));
    assert!(dfa_fit_bits(u32::BITS, MAX_VALIDATED_FRACTAL_SAMPLES) == 124);
    assert!(!fractal_word_admits(
        u32::BITS,
        2 * MAX_VALIDATED_FRACTAL_SAMPLES
    ));
};

/// Reason a selected fractal estimator has no defined value on a window.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FractalUndefined {
    /// Window length is below the estimator's required support.
    InsufficientSamples,
    /// Fewer than two configured scales are eligible for the window length.
    InsufficientScales,
    /// Fewer than two eligible scales have non-zero variation.
    ZeroVariation,
    /// Katz amplitude path length is zero.
    ZeroPathLength,
    /// No unordered pair of length-`m` templates matched within tolerance.
    NoTemplateMatches,
    /// Length-`m` templates matched, but none also matched at length `m + 1`.
    NoExtendedTemplateMatches,
    /// Regression denominator or log-ratio divisor is non-positive.
    DegenerateRegression,
    /// Katz dimension is defined but exceeds the signed Q16.16 range.
    DimensionOutOfRange,
}

/// Signed Q16.16 estimate with explicit support count and undefined reason.
// Flat fields let `Result<FractalResult<...>, Error>` pack its discriminant into `Quality`'s niche.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FractalEstimate {
    bits: I16F16,
    undefined: Option<FractalUndefined>,
    /// Scale points, transitions, or template pairs supporting the estimate.
    pub support: u32,
    /// Fixed-point numerical quality.
    pub quality: Quality,
}

impl FractalEstimate {
    const fn defined(bits: i32, support: u32) -> Self {
        Self {
            bits: I16F16::from_bits(bits),
            undefined: None,
            support,
            quality: Quality::Approximate,
        }
    }

    const fn undefined(reason: FractalUndefined, support: u32) -> Self {
        Self {
            bits: I16F16::ZERO,
            undefined: Some(reason),
            support,
            quality: Quality::Approximate,
        }
    }

    /// Returns the signed Q16.16 estimate, or the reason it is undefined.
    pub const fn value(&self) -> Result<I16F16, FractalUndefined> {
        match self.undefined {
            None => Ok(self.bits),
            Some(reason) => Err(reason),
        }
    }
}

/// One DFA scale point storing an exact squared-fluctuation rational.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DfaScalePoint {
    /// Configured non-overlapping block length.
    pub scale: usize,
    /// Sum of exact linear-detrending SSE numerators across blocks.
    pub squared_fluctuation_numerator: u128,
    /// Common block determinant multiplied by fitted sample count and squared window length.
    pub squared_fluctuation_denominator: u128,
    /// Whether the scale has positive residual and enters log-log regression.
    pub usable: bool,
}

const EMPTY_DFA_POINT: DfaScalePoint = DfaScalePoint {
    scale: 0,
    squared_fluctuation_numerator: 0,
    squared_fluctuation_denominator: 0,
    usable: false,
};

/// One R/S Hurst scale point storing mean rescaled range in unsigned Q16.16.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HurstScalePoint {
    /// Configured non-overlapping block length.
    pub scale: usize,
    /// Mean of defined block R/S ratios in unsigned Q16.16.
    pub mean_rescaled_range_q16: u64,
    /// Non-constant blocks contributing to the mean.
    pub valid_blocks: u32,
    /// Whether the point enters log-log regression.
    pub usable: bool,
}

const EMPTY_HURST_POINT: HurstScalePoint = HurstScalePoint {
    scale: 0,
    mean_rescaled_range_q16: 0,
    valid_blocks: 0,
    usable: false,
};

/// One Higuchi scale point storing normalized mean curve length in unsigned Q16.16.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HiguchiScalePoint {
    /// Configured stride `k`.
    pub scale: usize,
    /// Mean normalized length over usable offset subseries in unsigned Q16.16.
    pub mean_length_q16: u64,
    /// Usable offset subseries contributing to the mean.
    pub valid_offsets: u32,
    /// Whether the point enters log-log regression.
    pub usable: bool,
}

const EMPTY_HIGUCHI_POINT: HiguchiScalePoint = HiguchiScalePoint {
    scale: 0,
    mean_length_q16: 0,
    valid_offsets: 0,
    usable: false,
};

/// Caller-owned DFA integrated-series and scale-artifact workspace.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DfaWorkspace<const MAX_LEN: usize, const SCALES: usize> {
    integrated: [i64; MAX_LEN],
    points: [DfaScalePoint; SCALES],
}

impl<const MAX_LEN: usize, const SCALES: usize> DfaWorkspace<MAX_LEN, SCALES> {
    /// Creates a zeroed reusable DFA workspace.
    pub const fn new() -> Self {
        const {
            assert!(
                MAX_LEN > 0
                    && MAX_LEN <= MAX_VALIDATED_FRACTAL_SAMPLES
                    && SCALES >= 2
                    && SCALES < MAX_LEN,
                "DfaWorkspace requires 0 < MAX_LEN <= MAX_VALIDATED_FRACTAL_SAMPLES and 2 <= SCALES < MAX_LEN"
            );
        }
        Self {
            integrated: [0; MAX_LEN],
            points: [EMPTY_DFA_POINT; SCALES],
        }
    }

    /// Returns the scale artifact from the last completed evaluation.
    pub const fn points(&self) -> &[DfaScalePoint; SCALES] {
        &self.points
    }
}

impl<const MAX_LEN: usize, const SCALES: usize> Default for DfaWorkspace<MAX_LEN, SCALES> {
    fn default() -> Self {
        Self::new()
    }
}

/// Caller-owned R/S scale-artifact workspace.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HurstWorkspace<const SCALES: usize> {
    points: [HurstScalePoint; SCALES],
}

impl<const SCALES: usize> HurstWorkspace<SCALES> {
    /// Creates a zeroed reusable Hurst workspace.
    pub const fn new() -> Self {
        const {
            assert!(
                SCALES >= 2 && SCALES < MAX_VALIDATED_FRACTAL_SAMPLES,
                "HurstWorkspace requires 2 <= SCALES < MAX_VALIDATED_FRACTAL_SAMPLES"
            );
        }
        Self {
            points: [EMPTY_HURST_POINT; SCALES],
        }
    }

    /// Returns the scale artifact from the last completed evaluation.
    pub const fn points(&self) -> &[HurstScalePoint; SCALES] {
        &self.points
    }
}

impl<const SCALES: usize> Default for HurstWorkspace<SCALES> {
    fn default() -> Self {
        Self::new()
    }
}

/// Caller-owned Higuchi scale-artifact workspace.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HiguchiWorkspace<const SCALES: usize> {
    points: [HiguchiScalePoint; SCALES],
}

impl<const SCALES: usize> HiguchiWorkspace<SCALES> {
    /// Creates a zeroed reusable Higuchi workspace.
    pub const fn new() -> Self {
        const {
            assert!(
                SCALES >= 2 && SCALES < MAX_VALIDATED_FRACTAL_SAMPLES,
                "HiguchiWorkspace requires 2 <= SCALES < MAX_VALIDATED_FRACTAL_SAMPLES"
            );
        }
        Self {
            points: [EMPTY_HIGUCHI_POINT; SCALES],
        }
    }

    /// Returns the scale artifact from the last completed evaluation.
    pub const fn points(&self) -> &[HiguchiScalePoint; SCALES] {
        &self.points
    }
}

impl<const SCALES: usize> Default for HiguchiWorkspace<SCALES> {
    fn default() -> Self {
        Self::new()
    }
}

/// Caller-owned sample buffer for bounded quadratic sample entropy.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SampleEntropyWorkspace<const MAX_LEN: usize, S> {
    samples: [S; MAX_LEN],
}

impl<const MAX_LEN: usize, S: PersonalityWord> SampleEntropyWorkspace<MAX_LEN, S> {
    /// Creates a zeroed reusable sample-entropy workspace.
    pub const fn new() -> Self {
        const {
            assert!(MAX_LEN > 0, "SampleEntropyWorkspace requires MAX_LEN > 0");
        }
        Self {
            samples: [S::ZERO; MAX_LEN],
        }
    }
}

impl<const MAX_LEN: usize, S: PersonalityWord> Default for SampleEntropyWorkspace<MAX_LEN, S> {
    fn default() -> Self {
        Self::new()
    }
}

/// Disabled slot with zero storage, zero work, and `()` output.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Disabled;

/// Detrended fluctuation analysis slot using non-overlapping linear-detrended blocks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DetrendedFluctuation;

/// Rescaled-range Hurst slot using population standard deviation over non-overlapping blocks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RescaledRange;

/// Higuchi fractal-dimension slot using normalized offset-subseries lengths.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Higuchi;

/// Katz fractal-dimension slot using amplitude path length and first-sample displacement.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Katz;

/// Petrosian fractal-dimension slot using three-state first-difference sign changes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Petrosian;

/// Sample-entropy slot with compile-time embedding `EMBEDDING` and inclusive Chebyshev tolerance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SampleEntropy<const EMBEDDING: usize, S: PersonalityWord> {
    tolerance: S::Distance,
}

impl<const EMBEDDING: usize, S: PersonalityWord> SampleEntropy<EMBEDDING, S> {
    /// Returns the inclusive Chebyshev tolerance in raw sample units.
    pub const fn tolerance(self) -> S::Distance {
        self.tolerance
    }
}

c0nst::c0nst! {
    c0nst impl crate::sealed::FractalSlot for Disabled {}
    c0nst impl crate::sealed::FractalSlot for DetrendedFluctuation {}
    c0nst impl crate::sealed::FractalSlot for RescaledRange {}
    c0nst impl crate::sealed::FractalSlot for Higuchi {}
    c0nst impl crate::sealed::FractalSlot for Katz {}
    c0nst impl crate::sealed::FractalSlot for Petrosian {}
    c0nst impl<const EMBEDDING: usize, S: PersonalityWord> crate::sealed::FractalSlot
        for SampleEntropy<EMBEDDING, S>
    {
    }
}

/// DFA scalar output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DfaSnapshot {
    /// Log-log slope of `F(scale)` against `scale`.
    pub exponent: FractalEstimate,
}

/// Rescaled-range Hurst scalar output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HurstSnapshot {
    /// Log-log slope of mean `R/S` against `scale`.
    pub exponent: FractalEstimate,
}

/// Higuchi scalar output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HiguchiSnapshot {
    /// Log-log slope of `L(k)` against `1 / k`.
    pub dimension: FractalEstimate,
}

/// Katz scalar output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KatzSnapshot {
    /// Katz fractal dimension estimate.
    pub dimension: FractalEstimate,
    /// Exact sum of absolute successive differences.
    pub path_length: u64,
    /// Maximum absolute displacement from the first sample.
    pub maximum_displacement: u32,
}

/// Petrosian scalar output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PetrosianSnapshot {
    /// Petrosian fractal dimension estimate.
    pub dimension: FractalEstimate,
    /// Sign changes between consecutive three-state first differences.
    pub difference_sign_changes: u32,
}

/// Sample-entropy scalar output and exact template-match counts over `S`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SampleEntropySnapshot<S: PersonalityWord> {
    /// Sample entropy `ln(template_matches / extended_matches)` in Q16.16 nats.
    pub entropy_nats: FractalEstimate,
    /// Unordered pairs matching on all `embedding` components.
    pub template_matches: u64,
    /// Matching pairs that also match on the following component.
    pub extended_matches: u64,
    /// Compile-time embedding dimension `m`.
    pub embedding: usize,
    /// Inclusive Chebyshev tolerance in raw sample units.
    pub tolerance: S::Distance,
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SlotRequirements {
    sample_reads: usize,
    dfa_blocks: usize,
    hurst_blocks: usize,
    higuchi_offsets: usize,
    higuchi_differences: usize,
    template_pairs: usize,
    template_component_comparisons: usize,
    logarithm_refinement_steps: usize,
    integer_square_roots: usize,
}

impl SlotRequirements {
    const EMPTY: Self = Self {
        sample_reads: 0,
        dfa_blocks: 0,
        hurst_blocks: 0,
        higuchi_offsets: 0,
        higuchi_differences: 0,
        template_pairs: 0,
        template_component_comparisons: 0,
        logarithm_refinement_steps: 0,
        integer_square_roots: 0,
    };

    const fn checked_add(self, other: Self) -> Result<Self, Error> {
        let sample_reads = const_try!(checked_add(self.sample_reads, other.sample_reads));
        let dfa_blocks = const_try!(checked_add(self.dfa_blocks, other.dfa_blocks));
        let hurst_blocks = const_try!(checked_add(self.hurst_blocks, other.hurst_blocks));
        let higuchi_offsets = const_try!(checked_add(self.higuchi_offsets, other.higuchi_offsets));
        let higuchi_differences = const_try!(checked_add(
            self.higuchi_differences,
            other.higuchi_differences,
        ));
        let template_pairs = const_try!(checked_add(self.template_pairs, other.template_pairs));
        let comps = const_try!(checked_add(
            self.template_component_comparisons,
            other.template_component_comparisons,
        ));
        let log_steps = const_try!(checked_add(
            self.logarithm_refinement_steps,
            other.logarithm_refinement_steps,
        ));
        let sqrts = const_try!(checked_add(
            self.integer_square_roots,
            other.integer_square_roots,
        ));
        Ok(Self {
            sample_reads,
            dfa_blocks,
            hurst_blocks,
            higuchi_offsets,
            higuchi_differences,
            template_pairs,
            template_component_comparisons: comps,
            logarithm_refinement_steps: log_steps,
            integer_square_roots: sqrts,
        })
    }
}

c0nst::c0nst! {
    /// Sealed slot trait backing [`FractalProfile`], [`FractalWorkspace`], and [`FractalOutput`].
    #[doc(hidden)]
    pub c0nst trait Slot<const MAX_LEN: usize, const SCALES: usize, S: PersonalityWord>:
        [c0nst] crate::sealed::FractalSlot + Copy
    {
        type Workspace: Clone + core::fmt::Debug + Eq;
        type Output: Copy + core::fmt::Debug + Eq;

        const SELECTED: bool;
        const DESCRIPTOR: Option<Descriptor>;
        const MIN_SAMPLES: usize;
        const EMBEDDING: Option<usize>;
        const EMPTY_WORKSPACE: Self::Workspace;

        #[allow(private_interfaces)]
        fn tolerance_u32(&self, _internal: Internal) -> Option<u32>
        where
            S: [c0nst] PersonalityWord,
        {
            None
        }

        #[allow(private_interfaces)]
        fn same_slot(&self, _other: &Self, _internal: Internal) -> bool
        where
            S: [c0nst] PersonalityWord,
        {
            true
        }

        #[allow(private_interfaces)]
        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            expected_len: usize,
            scales: &[usize; SCALES],
            workspace: &mut Self::Workspace,
            internal: Internal,
        ) -> Result<Self::Output, Error>
        where
            S: [c0nst] PersonalityWord;
    }

    c0nst impl<const MAX_LEN: usize, const SCALES: usize, S: PersonalityWord>
        Slot<MAX_LEN, SCALES, S> for Disabled
    {
        type Workspace = ();
        type Output = ();

        const SELECTED: bool = false;
        const DESCRIPTOR: Option<Descriptor> = None;
        const MIN_SAMPLES: usize = 0;
        const EMBEDDING: Option<usize> = None;
        const EMPTY_WORKSPACE: Self::Workspace = ();

        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            _samples: &V,
            _expected_len: usize,
            _scales: &[usize; SCALES],
            _workspace: &mut Self::Workspace,
            _: Internal,
        ) -> Result<Self::Output, Error>
        where
            S: [c0nst] PersonalityWord,
        {
            Ok(())
        }
    }

    c0nst impl<const MAX_LEN: usize, const SCALES: usize, S: PersonalityWord>
        Slot<MAX_LEN, SCALES, S> for DetrendedFluctuation
    {
        type Workspace = DfaWorkspace<MAX_LEN, SCALES>;
        type Output = DfaSnapshot;

        const SELECTED: bool = true;
        const DESCRIPTOR: Option<Descriptor> = Some(FRACTAL_DFA);
        const MIN_SAMPLES: usize = 8;
        const EMBEDDING: Option<usize> = None;
        const EMPTY_WORKSPACE: Self::Workspace = DfaWorkspace::new();

        #[inline(never)]
        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            expected_len: usize,
            scales: &[usize; SCALES],
            workspace: &mut Self::Workspace,
            _: Internal,
        ) -> Result<Self::Output, Error>
        where
            S: [c0nst] PersonalityWord,
        {
            workspace.points = [EMPTY_DFA_POINT; SCALES];
            let len = const_try!(checked_view_len(samples, expected_len));
            if len < 8 {
                return Ok(DfaSnapshot {
                    exponent: FractalEstimate::undefined(FractalUndefined::InsufficientSamples, 0),
                });
            }
            let Some((integrated_slots, _)) = workspace.integrated.split_at_mut_checked(len) else {
                return Err(Error::CapacityExceeded);
            };

            // `len <= 128` and `|x| < 2^32`, so `sum` (`< 2^39`) and `integrated` (`< 2^44`) fit `i64`.
            let len_i64 = len as i64;
            let mut sum = 0_i64;
            let mut index = 0_usize;
            while index < len {
                sum += const_try!(load(samples, index)).to_i64();
                index += 1;
            }
            let mut integrated = 0_i64;
            let mut rest_mut = &mut *integrated_slots;
            index = 0;
            while let Some((slot, tail)) = rest_mut.split_first_mut() {
                integrated += const_try!(load(samples, index)).to_i64() * len_i64 - sum;
                *slot = integrated;
                rest_mut = tail;
                index += 1;
            }

            let len_sq = (len as u128) * (len as u128);
            let mut usable = 0_usize;
            let mut candidate = 0_usize;
            let mut scale_index = 0_usize;
            while scale_index < SCALES {
                let scale = scales[scale_index];
                workspace.points[scale_index].scale = scale;
                if dfa_scale_is_eligible(len, scale) {
                    candidate += 1;
                    let blocks = len / scale;
                    // `4 <= scale <= 64`, so `sx <= 2_016`, `sxx <= 85_344`, and `det <= 1_397_760` fit `u64`.
                    let s = scale as u64;
                    let sx = s * (s - 1) / 2;
                    let sxx = s * (s - 1) * (2 * s - 1) / 6;
                    let det = s * sxx - sx * sx;
                    let s_i128 = s as i128;
                    let sx_i128 = sx as i128;
                    let sxx_i128 = sxx as i128;
                    let det_i128 = det as i128;

                    let mut rest: &[i64] = &*integrated_slots;
                    let mut total_sse_numerator = 0_u128;
                    while let Some((block_slice, tail)) = rest.split_at_checked(scale) {
                        let mut sy = 0_i128;
                        let mut sxy = 0_i128;
                        let mut syy = 0_i128;
                        let mut elem_rest = block_slice;
                        // Counted in `u64` to avoid an `i128` constant `+ 1` (AVR llvm#240185).
                        let mut local = 0_u64;
                        while let Some((&y_val, next_elem)) = elem_rest.split_first() {
                            let y = y_val as i128;
                            sy += y;
                            sxy += (local as i128) * y;
                            syy += y * y;
                            elem_rest = next_elem;
                            local += 1;
                        }
                        // `dfa_fit_bits(32, 128) == 124 <= 127`; OLS SSE numerator is nonnegative.
                        let fitted =
                            s_i128 * (sxy * sxy) - 2 * sx_i128 * sxy * sy + sxx_i128 * (sy * sy);
                        total_sse_numerator += (syy * det_i128 - fitted) as u128;
                        rest = tail;
                    }
                    workspace.points[scale_index].squared_fluctuation_numerator =
                        total_sse_numerator;
                    workspace.points[scale_index].squared_fluctuation_denominator =
                        (det as u128) * (blocks as u128) * (scale as u128) * len_sq;
                    workspace.points[scale_index].usable = total_sse_numerator != 0;
                    if workspace.points[scale_index].usable {
                        usable += 1;
                    }
                }
                scale_index += 1;
            }
            let slope = if usable < 2 {
                None
            } else {
                const_try!(dfa_slope(&workspace.points))
            };
            Ok(DfaSnapshot {
                exponent: finish_multiscale_estimate(candidate, usable, slope),
            })
        }
    }

    c0nst impl<const MAX_LEN: usize, const SCALES: usize, S: PersonalityWord>
        Slot<MAX_LEN, SCALES, S> for RescaledRange
    {
        type Workspace = HurstWorkspace<SCALES>;
        type Output = HurstSnapshot;

        const SELECTED: bool = true;
        const DESCRIPTOR: Option<Descriptor> = Some(FRACTAL_HURST);
        const MIN_SAMPLES: usize = 8;
        const EMBEDDING: Option<usize> = None;
        const EMPTY_WORKSPACE: Self::Workspace = HurstWorkspace::new();

        #[inline(never)]
        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            expected_len: usize,
            scales: &[usize; SCALES],
            workspace: &mut Self::Workspace,
            _: Internal,
        ) -> Result<Self::Output, Error>
        where
            S: [c0nst] PersonalityWord,
        {
            workspace.points = [EMPTY_HURST_POINT; SCALES];
            let len = const_try!(checked_view_len(samples, expected_len));
            if len < 8 {
                return Ok(HurstSnapshot {
                    exponent: FractalEstimate::undefined(FractalUndefined::InsufficientSamples, 0),
                });
            }
            let mut candidate = 0_usize;
            let mut usable = 0_usize;
            let mut scale_index = 0_usize;
            while scale_index < SCALES {
                let scale = scales[scale_index];
                workspace.points[scale_index].scale = scale;
                if dfa_scale_is_eligible(len, scale) {
                    candidate += 1;
                    let blocks = len / scale;
                    let scale_i64 = scale as i64;
                    let scale_i128 = scale as i128;
                    let mut ratio_sum = 0_u128;
                    let mut valid_blocks = 0_u32;
                    let mut block = 0_usize;
                    while block < blocks {
                        let start = block * scale;
                        let mut sum = 0_i64;
                        let mut sum_squares = 0_i128;
                        let mut local = 0_usize;
                        while local < scale {
                            let value = const_try!(load(samples, start + local)).to_i64();
                            sum += value;
                            let wide = value as i128;
                            sum_squares += wide * wide;
                            local += 1;
                        }
                        let variance_numerator =
                            scale_i128 * sum_squares - (sum as i128) * (sum as i128);
                        if variance_numerator > 0 {
                            let mut cumulative = 0_i64;
                            let mut minimum = 0_i64;
                            let mut maximum = 0_i64;
                            local = 0;
                            while local < scale {
                                let value = const_try!(load(samples, start + local)).to_i64();
                                cumulative += value * scale_i64 - sum;
                                if cumulative < minimum {
                                    minimum = cumulative;
                                }
                                if cumulative > maximum {
                                    maximum = cumulative;
                                }
                                local += 1;
                            }
                            // Non-zero variance guarantees a non-constant block, so `maximum > minimum`
                            // and `isqrt(variance << 32) >= 2^16 > 0`.
                            let range = (maximum - minimum) as u128;
                            if let Some(ratio_q16) =
                                const_try!(rescaled_range_q16(&[range, variance_numerator as u128]))
                            {
                                ratio_sum += ratio_q16;
                                valid_blocks += 1;
                            }
                        }
                        block += 1;
                    }
                    if let Some(blocks_nz) = NonZeroU128::new(valid_blocks as u128) {
                        let rounded = ratio_sum + ((valid_blocks / 2) as u128);
                        let mean_q16 = divide_u128(rounded, blocks_nz).0 as u64;
                        workspace.points[scale_index].mean_rescaled_range_q16 = mean_q16;
                        workspace.points[scale_index].valid_blocks = valid_blocks;
                        workspace.points[scale_index].usable = mean_q16 != 0;
                        if workspace.points[scale_index].usable {
                            usable += 1;
                        }
                    }
                }
                scale_index += 1;
            }
            let slope = if usable < 2 {
                None
            } else {
                const_try!(hurst_slope(&workspace.points))
            };
            Ok(HurstSnapshot {
                exponent: finish_multiscale_estimate(candidate, usable, slope),
            })
        }
    }

    c0nst impl<const MAX_LEN: usize, const SCALES: usize, S: PersonalityWord>
        Slot<MAX_LEN, SCALES, S> for Higuchi
    {
        type Workspace = HiguchiWorkspace<SCALES>;
        type Output = HiguchiSnapshot;

        const SELECTED: bool = true;
        const DESCRIPTOR: Option<Descriptor> = Some(FRACTAL_HIGUCHI);
        const MIN_SAMPLES: usize = 3;
        const EMBEDDING: Option<usize> = None;
        const EMPTY_WORKSPACE: Self::Workspace = HiguchiWorkspace::new();

        #[inline(never)]
        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            expected_len: usize,
            scales: &[usize; SCALES],
            workspace: &mut Self::Workspace,
            _: Internal,
        ) -> Result<Self::Output, Error>
        where
            S: [c0nst] PersonalityWord,
        {
            workspace.points = [EMPTY_HIGUCHI_POINT; SCALES];
            let len = const_try!(checked_view_len(samples, expected_len));
            if len < 3 {
                return Ok(HiguchiSnapshot {
                    dimension: FractalEstimate::undefined(FractalUndefined::InsufficientSamples, 0),
                });
            }
            let mut candidate = 0_usize;
            let mut usable = 0_usize;
            let mut scale_index = 0_usize;
            while scale_index < SCALES {
                let scale = scales[scale_index];
                workspace.points[scale_index].scale = scale;
                if scale != 0 && scale < len {
                    candidate += 1;
                    let mut offset_lengths = 0_u128;
                    let mut valid_offsets = 0_u32;
                    let mut offset = 0_usize;
                    while offset < scale {
                        let transitions = (len - 1 - offset) / scale;
                        if transitions != 0 {
                            let mut sum = 0_u128;
                            let mut transition = 1_usize;
                            while transition <= transitions {
                                let current = offset + transition * scale;
                                let left = const_try!(load(samples, current));
                                let right = const_try!(load(samples, current - scale));
                                let difference = S::distance_to_u32(left.distance(right));
                                sum += difference as u128;
                                transition += 1;
                            }
                            let denominator =
                                (transitions as u128) * (scale as u128) * (scale as u128);
                            let length_q16 = const_try!(curve_length_q16(&[
                                sum,
                                (len - 1) as u128,
                                denominator,
                            ]));
                            offset_lengths += length_q16;
                            valid_offsets += 1;
                        }
                        offset += 1;
                    }
                    // `scale < len` ensures `valid_offsets >= 1`; `NonZeroU128::new` avoids `u128` constant add (AVR llvm#240185).
                    if let Some(offsets_nz) = NonZeroU128::new(valid_offsets as u128) {
                        let rounded = offset_lengths + ((valid_offsets / 2) as u128);
                        let mean_q16 = divide_u128(rounded, offsets_nz).0 as u64;
                        workspace.points[scale_index].mean_length_q16 = mean_q16;
                        workspace.points[scale_index].valid_offsets = valid_offsets;
                        workspace.points[scale_index].usable = mean_q16 != 0;
                        if workspace.points[scale_index].usable {
                            usable += 1;
                        }
                    }
                }
                scale_index += 1;
            }
            let slope = if usable < 2 {
                None
            } else {
                const_try!(higuchi_slope(&workspace.points))
            };
            Ok(HiguchiSnapshot {
                dimension: finish_multiscale_estimate(candidate, usable, slope),
            })
        }
    }

    c0nst impl<const MAX_LEN: usize, const SCALES: usize, S: PersonalityWord>
        Slot<MAX_LEN, SCALES, S> for Katz
    {
        type Workspace = ();
        type Output = KatzSnapshot;

        const SELECTED: bool = true;
        const DESCRIPTOR: Option<Descriptor> = Some(FRACTAL_KATZ);
        const MIN_SAMPLES: usize = 3;
        const EMBEDDING: Option<usize> = None;
        const EMPTY_WORKSPACE: Self::Workspace = ();

        #[inline]
        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            expected_len: usize,
            _scales: &[usize; SCALES],
            _workspace: &mut Self::Workspace,
            _: Internal,
        ) -> Result<Self::Output, Error>
        where
            S: [c0nst] PersonalityWord,
        {
            evaluate_katz(samples, expected_len)
        }
    }

    // Outlined independently of `MAX_LEN` and `SCALES` to avoid duplicating the loop per `(MAX_LEN, SCALES)` instantiation.
    #[inline(never)]
    c0nst fn evaluate_katz<S: [c0nst] PersonalityWord, V: [c0nst] SampleView<S> + ?Sized>(
        samples: &V,
        expected_len: usize,
    ) -> Result<KatzSnapshot, Error> {
        let len = const_try!(checked_view_len(samples, expected_len));
        if len < 3 {
            return Ok(KatzSnapshot {
                dimension: FractalEstimate::undefined(FractalUndefined::InsufficientSamples, 0),
                path_length: 0,
                maximum_displacement: 0,
            });
        }
        let first = const_try!(load(samples, 0));
        let mut previous = first;
        let mut path_length = 0_u64;
        let mut maximum_displacement = 0_u32;
        let mut index = 1_usize;
        while index < len {
            let sample = const_try!(load(samples, index));
            let step = S::distance_to_u32(sample.distance(previous));
            path_length += step as u64;
            let disp = S::distance_to_u32(sample.distance(first));
            if disp > maximum_displacement {
                maximum_displacement = disp;
            }
            previous = sample;
            index += 1;
        }
        let support = (len - 1) as u32;
        let dimension = if path_length == 0 {
            FractalEstimate::undefined(FractalUndefined::ZeroPathLength, support)
        } else {
            let steps = (len - 1) as u64;
            let numerator_ratio = steps * (maximum_displacement as u64);
            if numerator_ratio <= path_length {
                FractalEstimate::undefined(FractalUndefined::DegenerateRegression, support)
            } else {
                let log_steps = log2_q32_ratio(steps, 1) as i64;
                let denominator = log2_q32_ratio(numerator_ratio, path_length) as i64;
                if denominator == 0 {
                    // The ratio exceeds one by less than its Q32 logarithm resolves.
                    FractalEstimate::undefined(FractalUndefined::DimensionOutOfRange, support)
                } else {
                    divide_q16_estimate(log_steps, denominator, support)
                }
            }
        };
        Ok(KatzSnapshot {
            dimension,
            path_length,
            maximum_displacement,
        })
    }

    c0nst impl<const MAX_LEN: usize, const SCALES: usize, S: PersonalityWord>
        Slot<MAX_LEN, SCALES, S> for Petrosian
    {
        type Workspace = ();
        type Output = PetrosianSnapshot;

        const SELECTED: bool = true;
        const DESCRIPTOR: Option<Descriptor> = Some(FRACTAL_PETROSIAN);
        const MIN_SAMPLES: usize = 2;
        const EMBEDDING: Option<usize> = None;
        const EMPTY_WORKSPACE: Self::Workspace = ();

        #[inline]
        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            expected_len: usize,
            _scales: &[usize; SCALES],
            _workspace: &mut Self::Workspace,
            _: Internal,
        ) -> Result<Self::Output, Error>
        where
            S: [c0nst] PersonalityWord,
        {
            evaluate_petrosian(samples, expected_len)
        }
    }

    // Outlined independently of `MAX_LEN` and `SCALES` to avoid duplicating the loop per `(MAX_LEN, SCALES)` instantiation.
    #[inline(never)]
    c0nst fn evaluate_petrosian<S: [c0nst] PersonalityWord, V: [c0nst] SampleView<S> + ?Sized>(
        samples: &V,
        expected_len: usize,
    ) -> Result<PetrosianSnapshot, Error> {
        let len = const_try!(checked_view_len(samples, expected_len));
        if len < 2 {
            return Ok(PetrosianSnapshot {
                dimension: FractalEstimate::undefined(FractalUndefined::InsufficientSamples, 0),
                difference_sign_changes: 0,
            });
        }
        let mut previous = const_try!(load(samples, 0)).to_i64();
        let mut previous_sign = 0_i8;
        let mut changes = 0_u32;
        let mut index = 1_usize;
        while index < len {
            let sample = const_try!(load(samples, index)).to_i64();
            let sign = if sample > previous {
                1_i8
            } else if sample < previous {
                -1_i8
            } else {
                0_i8
            };
            if index > 1 && sign != previous_sign {
                changes += 1;
            }
            previous_sign = sign;
            previous = sample;
            index += 1;
        }
        let n = len as u64;
        let five_n = n * 5;
        let adjusted = five_n + (changes as u64) * 2;
        let log_n = log2_q16_u128(n as u128) as i64;
        let denominator = log_n + (log2_q16_u128(five_n as u128) as i64)
            - (log2_q16_u128(adjusted as u128) as i64);
        let dimension = divide_q16_estimate(log_n, denominator, (len - 1) as u32);
        Ok(PetrosianSnapshot {
            dimension,
            difference_sign_changes: changes,
        })
    }

    c0nst impl<
        const MAX_LEN: usize,
        const SCALES: usize,
        const EMBEDDING: usize,
        S: PersonalityWord,
    > Slot<MAX_LEN, SCALES, S> for SampleEntropy<EMBEDDING, S>
    {
        type Workspace = SampleEntropyWorkspace<MAX_LEN, S>;
        type Output = SampleEntropySnapshot<S>;

        const SELECTED: bool = true;
        const DESCRIPTOR: Option<Descriptor> = Some(FRACTAL_SAMPLE_ENTROPY);
        const MIN_SAMPLES: usize = EMBEDDING + 2;
        const EMBEDDING: Option<usize> = Some(EMBEDDING);
        const EMPTY_WORKSPACE: Self::Workspace = SampleEntropyWorkspace::new();

        fn tolerance_u32(&self, _: Internal) -> Option<u32>
        where
            S: [c0nst] PersonalityWord,
        {
            Some(S::distance_to_u32(self.tolerance))
        }

        fn same_slot(&self, other: &Self, _: Internal) -> bool
        where
            S: [c0nst] PersonalityWord,
        {
            S::distance_to_u32(self.tolerance) == S::distance_to_u32(other.tolerance)
        }

        #[inline]
        fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            expected_len: usize,
            _scales: &[usize; SCALES],
            workspace: &mut Self::Workspace,
            _: Internal,
        ) -> Result<Self::Output, Error>
        where
            S: [c0nst] PersonalityWord,
        {
            if const { pairs_fit_u32(MAX_LEN) } {
                evaluate_sample_entropy::<EMBEDDING, BoundedCount, S, V>(
                    samples,
                    expected_len,
                    self.tolerance,
                    &mut workspace.samples,
                )
            } else {
                evaluate_sample_entropy::<EMBEDDING, CheckedCount, S, V>(
                    samples,
                    expected_len,
                    self.tolerance,
                    &mut workspace.samples,
                )
            }
        }
    }

    // Outlined independently of `MAX_LEN` and `SCALES` to avoid duplicating the scan per `(MAX_LEN, SCALES)` instantiation.
    #[inline(never)]
    c0nst fn evaluate_sample_entropy<
        const EMBEDDING: usize,
        C: [c0nst] MatchCount,
        S: [c0nst] PersonalityWord,
        V: [c0nst] SampleView<S> + ?Sized,
    >(
        samples: &V,
        expected_len: usize,
        tolerance: S::Distance,
        storage: &mut [S],
    ) -> Result<SampleEntropySnapshot<S>, Error> {
        let len = const_try!(checked_view_len(samples, expected_len));
        let templates = len.saturating_sub(EMBEDDING);
        if EMBEDDING == 0 || EMBEDDING > MAX_VALIDATED_SAMPLE_ENTROPY_EMBEDDING || templates < 2 {
            return Ok(SampleEntropySnapshot {
                entropy_nats: FractalEstimate::undefined(FractalUndefined::InsufficientSamples, 0),
                template_matches: 0,
                extended_matches: 0,
                embedding: EMBEDDING,
                tolerance,
            });
        }
        let Some((window, _)) = storage.split_at_mut_checked(len) else {
            return Err(Error::CapacityExceeded);
        };
        let mut rest_mut = &mut *window;
        let mut index = 0_usize;
        while let Some((slot, tail)) = rest_mut.split_first_mut() {
            *slot = const_try!(load(samples, index));
            rest_mut = tail;
            index += 1;
        }
        let tolerance_u32 = S::distance_to_u32(tolerance);
        finish_sample_entropy_snapshot(
            count_template_matches::<EMBEDDING, C, S>(window, tolerance_u32),
            EMBEDDING,
            tolerance,
        )
    }

    #[inline(always)]
    c0nst fn count_template_matches<
        const EMBEDDING: usize,
        C: [c0nst] MatchCount,
        S: [c0nst] PersonalityWord,
    >(
        window: &[S],
        tolerance_u32: u32,
    ) -> Option<(u64, u64)> {
        let mut matches = C::ZERO;
        let mut extended = C::ZERO;
        let mut rest = window;
        while let [_, later @ ..] = rest {
            let Some((left_head, [left_next, ..])) = rest.split_first_chunk::<EMBEDDING>() else {
                break;
            };
            let mut right_rest = later;
            while let [_, next_right @ ..] = right_rest {
                let Some((right_head, [right_next, ..])) =
                    right_rest.split_first_chunk::<EMBEDDING>()
                else {
                    break;
                };
                let mut component = 0_usize;
                let mut matched = true;
                while component < EMBEDDING {
                    if S::distance_to_u32(left_head[component].distance(right_head[component]))
                        > tolerance_u32
                    {
                        matched = false;
                        break;
                    }
                    component += 1;
                }
                if matched {
                    let Some(next_matches) = matches.add(true) else {
                        return None;
                    };
                    matches = next_matches;
                    let ext =
                        S::distance_to_u32((*left_next).distance(*right_next)) <= tolerance_u32;
                    let Some(next_extended) = extended.add(ext) else {
                        return None;
                    };
                    extended = next_extended;
                }
                right_rest = next_right;
            }
            rest = later;
        }
        Some((matches.get(), extended.get()))
    }

    c0nst trait MatchCount: Copy {
        const ZERO: Self;
        fn add(self, matched: bool) -> Option<Self>;
        fn get(self) -> u64;
    }

    c0nst impl MatchCount for BoundedCount {
        const ZERO: Self = Self(0);
        fn add(self, matched: bool) -> Option<Self> {
            Some(Self(self.0.wrapping_add(matched as u32)))
        }
        fn get(self) -> u64 {
            self.0 as u64
        }
    }

    c0nst impl MatchCount for CheckedCount {
        const ZERO: Self = Self(0);
        fn add(self, matched: bool) -> Option<Self> {
            match self.0.checked_add(matched as u64) {
                Some(value) => Some(Self(value)),
                None => None,
            }
        }
        fn get(self) -> u64 {
            self.0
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
    c0nst fn load<S: [c0nst] PersonalityWord, V: [c0nst] SampleView<S> + ?Sized>(
        samples: &V,
        index: usize,
    ) -> Result<S, Error> {
        match samples.sample(index) {
            Some(sample) => Ok(sample),
            None => Err(Error::ViewContractViolation),
        }
    }
}

#[derive(Clone, Copy)]
struct BoundedCount(u32);

#[derive(Clone, Copy)]
struct CheckedCount(u64);

const fn finish_sample_entropy_snapshot<S: PersonalityWord>(
    counts: Option<(u64, u64)>,
    embedding: usize,
    tolerance: S::Distance,
) -> Result<SampleEntropySnapshot<S>, Error> {
    let Some((matches, extended)) = counts else {
        return Err(Error::Overflow);
    };
    let entropy_nats = if matches == 0 {
        FractalEstimate::undefined(FractalUndefined::NoTemplateMatches, 0)
    } else if matches > u32::MAX as u64 {
        return Err(Error::Overflow);
    } else if extended == 0 {
        FractalEstimate::undefined(FractalUndefined::NoExtendedTemplateMatches, matches as u32)
    } else if matches == extended {
        FractalEstimate::defined(0, matches as u32)
    } else {
        // `extended <= matches` and `log2_q16_u128` is monotone, so `delta_log2 >= 0`.
        let delta_log2 = (log2_q16_u128(matches as u128) - log2_q16_u128(extended as u128)) as u64;
        let bits = ((delta_log2 * LN_2_Q16) + (1_u64 << 15)) >> 16;
        FractalEstimate::defined(bits as i32, matches as u32)
    };
    Ok(SampleEntropySnapshot {
        entropy_nats,
        template_matches: matches,
        extended_matches: extended,
        embedding,
        tolerance,
    })
}

const fn dfa_requirements<const SCALES: usize>(
    samples: usize,
    scales: &[usize; SCALES],
) -> SlotRequirements {
    if samples < 8 {
        return SlotRequirements::EMPTY;
    }
    let mut blocks = 0_usize;
    let mut eligible = 0_usize;
    let mut index = 0_usize;
    while index < SCALES {
        let scale = scales[index];
        if dfa_scale_is_eligible(samples, scale) {
            blocks += samples / scale;
            eligible += 1;
        }
        index += 1;
    }
    SlotRequirements {
        sample_reads: samples * 2,
        dfa_blocks: blocks,
        logarithm_refinement_steps: if eligible < 2 { 0 } else { eligible * 48 },
        ..SlotRequirements::EMPTY
    }
}

const fn hurst_requirements<const SCALES: usize>(
    samples: usize,
    scales: &[usize; SCALES],
) -> SlotRequirements {
    if samples < 8 {
        return SlotRequirements::EMPTY;
    }
    let mut blocks = 0_usize;
    let mut reads = 0_usize;
    let mut eligible = 0_usize;
    let mut index = 0_usize;
    while index < SCALES {
        let scale = scales[index];
        if dfa_scale_is_eligible(samples, scale) {
            let count = samples / scale;
            blocks += count;
            reads += count * scale * 2;
            eligible += 1;
        }
        index += 1;
    }
    SlotRequirements {
        sample_reads: reads,
        hurst_blocks: blocks,
        logarithm_refinement_steps: if eligible < 2 { 0 } else { eligible * 32 },
        integer_square_roots: blocks,
        ..SlotRequirements::EMPTY
    }
}

const fn higuchi_requirements<const SCALES: usize>(
    samples: usize,
    scales: &[usize; SCALES],
) -> SlotRequirements {
    if samples < 3 {
        return SlotRequirements::EMPTY;
    }
    let mut offsets = 0_usize;
    let mut differences = 0_usize;
    let mut eligible = 0_usize;
    let mut index = 0_usize;
    while index < SCALES {
        let scale = scales[index];
        if scale != 0 && scale < samples {
            let scale_differences = samples - scale;
            eligible += 1;
            offsets += if scale < scale_differences {
                scale
            } else {
                scale_differences
            };
            differences += scale_differences;
        }
        index += 1;
    }
    SlotRequirements {
        sample_reads: differences * 2,
        higuchi_offsets: offsets,
        higuchi_differences: differences,
        logarithm_refinement_steps: if eligible < 2 { 0 } else { eligible * 32 },
        ..SlotRequirements::EMPTY
    }
}

const fn katz_requirements(samples: usize) -> SlotRequirements {
    if samples < 3 {
        return SlotRequirements::EMPTY;
    }
    SlotRequirements {
        sample_reads: samples,
        logarithm_refinement_steps: 64,
        ..SlotRequirements::EMPTY
    }
}

const fn petrosian_requirements(samples: usize) -> SlotRequirements {
    if samples < 2 {
        return SlotRequirements::EMPTY;
    }
    SlotRequirements {
        sample_reads: samples,
        logarithm_refinement_steps: 48,
        ..SlotRequirements::EMPTY
    }
}

const fn sample_entropy_requirements(
    samples: usize,
    embedding: usize,
) -> Result<SlotRequirements, Error> {
    let templates = samples.saturating_sub(embedding);
    if templates < 2 {
        return Ok(SlotRequirements::EMPTY);
    }
    let pairs = const_try!(choose_two(templates));
    let comps = const_try!(opt_overflow(
        pairs.checked_mul(const_try!(opt_overflow(embedding.checked_add(1)))),
    ));
    Ok(SlotRequirements {
        sample_reads: samples,
        template_pairs: pairs,
        template_component_comparisons: comps,
        logarithm_refinement_steps: if pairs == 1 { 0 } else { 32 },
        ..SlotRequirements::EMPTY
    })
}

/// Truncated `log2(numerator / denominator)` in unsigned Q32; `0` when `denominator == 0` or `numerator <= denominator`.
const fn log2_q32_ratio(numerator: u64, denominator: u64) -> u64 {
    let mut integer = 0_u64;
    let mut shifted = denominator;
    if denominator != 0 && numerator > denominator {
        while shifted <= numerator / 2 {
            shifted <<= 1;
            integer += 1;
        }
    }
    // `NonZeroU128::new` avoids a `u128` constant add (AVR llvm#240185).
    let Some(divisor) = NonZeroU128::new(if numerator > denominator {
        shifted as u128
    } else {
        0
    }) else {
        return 0;
    };
    let mut normalized = divide_u128((numerator as u128) << 63, divisor).0 as u64;
    let mut fraction = 0_u64;
    let mut bit = 0_u32;
    while bit < 32 {
        let wide = normalized as u128;
        let squared = (wide * wide) >> 63;
        if squared >= (2_u128 << 63) {
            normalized = (squared >> 1) as u64;
            fraction |= 1_u64 << (31 - bit);
        } else {
            normalized = squared as u64;
        }
        bit += 1;
    }
    (integer << 32) | fraction
}

#[inline(always)]
const fn opt_overflow<T: Copy>(value: Option<T>) -> Result<T, Error> {
    match value {
        Some(value) => Ok(value),
        None => Err(Error::Overflow),
    }
}

#[inline(always)]
const fn rescaled_range_q16(operands: &[u128; 2]) -> Result<Option<u128>, Error> {
    let mut operands = *operands;
    if const_try!(rescaled_range_q16_in_place(&mut operands)) {
        Ok(Some(operands[0]))
    } else {
        Ok(None)
    }
}

// Writes output through `operands` so 32-byte arguments stay behind a pointer on narrow ABIs.
const fn rescaled_range_q16_in_place(operands: &mut [u128; 2]) -> Result<bool, Error> {
    let [range, variance] = *operands;
    let root_q16 = isqrt(const_try!(opt_overflow(shl_exact_u128(variance, 32))));
    let Some(root) = NonZeroU128::new(root_q16) else {
        return Ok(false);
    };
    let shifted = const_try!(opt_overflow(shl_exact_u128(range, 32)));
    let rounded = const_try!(opt_overflow(shifted.checked_add(root_q16 / 2)));
    operands[0] = divide_u128(rounded, root).0;
    Ok(true)
}

#[inline(always)]
const fn curve_length_q16(operands: &[u128; 3]) -> Result<u128, Error> {
    let mut operands = *operands;
    if curve_length_q16_in_place(&mut operands) {
        Ok(operands[0])
    } else {
        Err(Error::Overflow)
    }
}

// Writes output through `operands` so 48-byte arguments stay behind a pointer on narrow ABIs.
const fn curve_length_q16_in_place(operands: &mut [u128; 3]) -> bool {
    let [sum, span, denominator] = *operands;
    let Some(divisor) = NonZeroU128::new(denominator) else {
        return false;
    };
    let Some(product) = sum.checked_mul(span) else {
        return false;
    };
    let Some(shifted) = shl_exact_u128(product, 16) else {
        return false;
    };
    let Some(rounded) = shifted.checked_add(denominator / 2) else {
        return false;
    };
    operands[0] = divide_u128(rounded, divisor).0;
    true
}

const fn pairs_fit_u32(max_len: usize) -> bool {
    let max_len = max_len as u64;
    match max_len.checked_mul(max_len.saturating_sub(1)) {
        Some(twice_pairs) => twice_pairs / 2 <= u32::MAX as u64,
        None => false,
    }
}

const fn finish_multiscale_estimate(
    candidate: usize,
    usable: usize,
    slope: Option<i32>,
) -> FractalEstimate {
    if usable < 2 {
        let reason = if candidate < 2 {
            FractalUndefined::InsufficientScales
        } else {
            FractalUndefined::ZeroVariation
        };
        FractalEstimate::undefined(reason, usable as u32)
    } else {
        match slope {
            Some(bits) => FractalEstimate::defined(bits, usable as u32),
            None => {
                FractalEstimate::undefined(FractalUndefined::DegenerateRegression, usable as u32)
            }
        }
    }
}

#[inline(always)]
const fn dfa_slope<const SCALES: usize>(
    points: &[DfaScalePoint; SCALES],
) -> Result<Option<i32>, Error> {
    let mut fit = LogLogFit::EMPTY;
    let mut index = 0_usize;
    while index < SCALES {
        let point = points[index];
        if point.usable {
            let x = log2_q16_u128(point.scale as u128) as i64;
            let log_ratio = (log2_q16_u128(point.squared_fluctuation_numerator) as i64)
                - (log2_q16_u128(point.squared_fluctuation_denominator) as i64);
            const_try!(fit.push(x, log_ratio / 2));
        }
        index += 1;
    }
    fit.slope()
}

#[inline(always)]
const fn hurst_slope<const SCALES: usize>(
    points: &[HurstScalePoint; SCALES],
) -> Result<Option<i32>, Error> {
    let mut fit = LogLogFit::EMPTY;
    let mut index = 0_usize;
    while index < SCALES {
        let point = points[index];
        if point.usable {
            let x = log2_q16_u128(point.scale as u128) as i64;
            let y = (log2_q16_u128(point.mean_rescaled_range_q16 as u128) as i64) - (16_i64 << 16);
            const_try!(fit.push(x, y));
        }
        index += 1;
    }
    fit.slope()
}

#[inline(always)]
const fn higuchi_slope<const SCALES: usize>(
    points: &[HiguchiScalePoint; SCALES],
) -> Result<Option<i32>, Error> {
    let mut fit = LogLogFit::EMPTY;
    let mut index = 0_usize;
    while index < SCALES {
        let point = points[index];
        if point.usable {
            let x = -(log2_q16_u128(point.scale as u128) as i64);
            let y = (log2_q16_u128(point.mean_length_q16 as u128) as i64) - (16_i64 << 16);
            const_try!(fit.push(x, y));
        }
        index += 1;
    }
    fit.slope()
}

struct LogLogFit {
    // Kept in `u64` rather than `i128` to avoid 128-bit constant increments on narrow targets.
    points: u64,
    sum_x: i128,
    sum_y: i128,
    sum_xy: i128,
    sum_xx: i128,
}

impl LogLogFit {
    const EMPTY: Self = Self {
        points: 0,
        sum_x: 0,
        sum_y: 0,
        sum_xy: 0,
        sum_xx: 0,
    };

    // Outlined so DFA, Hurst, and Higuchi share one copy of the `i128` OLS accumulation.
    #[inline(never)]
    const fn push(&mut self, x: i64, y: i64) -> Result<(), Error> {
        let x = x as i128;
        let y = y as i128;
        self.points = const_try!(opt_overflow(self.points.checked_add(1)));
        self.sum_x = const_try!(opt_overflow(self.sum_x.checked_add(x)));
        self.sum_y = const_try!(opt_overflow(self.sum_y.checked_add(y)));
        let xy = const_try!(opt_overflow(x.checked_mul(y)));
        self.sum_xy = const_try!(opt_overflow(self.sum_xy.checked_add(xy)));
        let xx = const_try!(opt_overflow(x.checked_mul(x)));
        self.sum_xx = const_try!(opt_overflow(self.sum_xx.checked_add(xx)));
        Ok(())
    }

    #[inline(never)]
    const fn slope(&self) -> Result<Option<i32>, Error> {
        if self.points < 2 {
            return Ok(None);
        }
        let count = self.points as i128;
        let n_sxy = const_try!(opt_overflow(count.checked_mul(self.sum_xy)));
        let sx_sy = const_try!(opt_overflow(self.sum_x.checked_mul(self.sum_y)));
        let numerator = const_try!(opt_overflow(n_sxy.checked_sub(sx_sy)));
        let n_sxx = const_try!(opt_overflow(count.checked_mul(self.sum_xx)));
        let sx_sx = const_try!(opt_overflow(self.sum_x.checked_mul(self.sum_x)));
        let denominator = const_try!(opt_overflow(n_sxx.checked_sub(sx_sx)));
        let Some(denominator) = Positive::<i128>::new(denominator) else {
            return Ok(None);
        };
        let scaled = const_try!(opt_overflow(shl_exact_i128(numerator, 16)));
        Ok(Some(const_try!(opt_overflow(divide_nearest_i128_to_i32(
            scaled,
            denominator,
        )))))
    }
}

#[inline(always)]
const fn divide_q16_estimate(
    numerator_q16: i64,
    denominator_q16: i64,
    support: u32,
) -> FractalEstimate {
    let Some(denominator) = Positive::<i128>::new(denominator_q16 as i128) else {
        return FractalEstimate::undefined(FractalUndefined::DegenerateRegression, support);
    };
    match divide_nearest_i128_to_i32((numerator_q16 as i128) << 16, denominator) {
        Some(bits) => FractalEstimate::defined(bits, support),
        None => FractalEstimate::undefined(FractalUndefined::DimensionOutOfRange, support),
    }
}

const fn scales_are_valid<const SCALES: usize>(scales: &[usize; SCALES], maximum: usize) -> bool {
    let mut index = 0_usize;
    let mut previous = 0_usize;
    while index < SCALES {
        let scale = scales[index];
        if scale == 0 || scale <= previous || scale >= maximum {
            return false;
        }
        previous = scale;
        index += 1;
    }
    true
}

const fn eligible_dfa_scales<const SCALES: usize>(
    scales: &[usize; SCALES],
    samples: usize,
) -> usize {
    let mut index = 0_usize;
    let mut count = 0_usize;
    while index < SCALES {
        if dfa_scale_is_eligible(samples, scales[index]) {
            count += 1;
        }
        index += 1;
    }
    count
}

const fn eligible_higuchi_scales<const SCALES: usize>(
    scales: &[usize; SCALES],
    samples: usize,
) -> usize {
    let mut index = 0_usize;
    let mut count = 0_usize;
    while index < SCALES {
        let scale = scales[index];
        if scale != 0 && scale < samples {
            count += 1;
        }
        index += 1;
    }
    count
}

const fn second_dfa_scale<const SCALES: usize>(scales: &[usize; SCALES]) -> usize {
    let mut index = 0_usize;
    let mut seen = 0_usize;
    while index < SCALES {
        if scales[index] >= 4 {
            seen += 1;
            if seen == 2 {
                return scales[index];
            }
        }
        index += 1;
    }
    5
}

const fn dfa_scale_is_eligible(samples: usize, scale: usize) -> bool {
    scale >= 4 && scale <= samples / 2
}

const fn choose_two(values: usize) -> Result<usize, Error> {
    match values.checked_mul(values.saturating_sub(1)) {
        Some(value) => Ok(value / 2),
        None => Err(Error::Overflow),
    }
}

const fn checked_add(left: usize, right: usize) -> Result<usize, Error> {
    match left.checked_add(right) {
        Some(value) => Ok(value),
        None => Err(Error::Overflow),
    }
}

/// Type-state builder for [`FractalProfile`] over `S` integer words (`i8`, `i16`, `i32`, `u8`, `u16`, `u32`).
///
/// ```
/// use krabilorean::windowed::fractal::{FractalBuilder, FractalWorkspace};
///
/// let profile = FractalBuilder::<16, 2, i32>::new([1, 2])?
///     .katz()
///     .sample_entropy::<1>(1_u32 << 20)?
///     .build()?;
/// let mut workspace = FractalWorkspace::new();
/// let samples = [i32::MIN, i32::MAX, i32::MIN, i32::MAX];
/// let result = profile.evaluate(&samples[..], &mut workspace)?;
/// assert_eq!(result.katz.path_length, 3 * u64::from(u32::MAX));
/// assert_eq!(result.sample_entropy.template_matches, 1);
/// # Ok::<(), krabilorean::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FractalBuilder<
    const MAX_LEN: usize,
    const SCALES: usize,
    S,
    D = Disabled,
    R = Disabled,
    H = Disabled,
    K = Disabled,
    P = Disabled,
    E = Disabled,
> {
    scales: [usize; SCALES],
    dfa: D,
    rescaled_range: R,
    higuchi: H,
    katz: K,
    petrosian: P,
    sample_entropy: E,
    word: PhantomData<fn() -> S>,
}

impl<const MAX_LEN: usize, const SCALES: usize, S: PersonalityWord>
    FractalBuilder<MAX_LEN, SCALES, S>
{
    /// Starts with every algorithm [`Disabled`] and validates a strictly increasing positive schedule.
    pub const fn new(scales: [usize; SCALES]) -> Result<Self, Error> {
        const {
            assert!(
                MAX_LEN == 0
                    || MAX_LEN > MAX_VALIDATED_FRACTAL_SAMPLES
                    || fractal_word_admits(S::BITS, MAX_LEN),
                "the fractal estimators over S at this length do not fit their lanes"
            );
        }
        if MAX_LEN == 0
            || MAX_LEN > MAX_VALIDATED_FRACTAL_SAMPLES
            || !scales_are_valid(&scales, MAX_LEN)
        {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            scales,
            dfa: Disabled,
            rescaled_range: Disabled,
            higuchi: Disabled,
            katz: Disabled,
            petrosian: Disabled,
            sample_entropy: Disabled,
            word: PhantomData,
        })
    }
}

impl<
    const MAX_LEN: usize,
    const SCALES: usize,
    S: PersonalityWord,
    R: Copy,
    H: Copy,
    K: Copy,
    P: Copy,
    E: Copy,
> FractalBuilder<MAX_LEN, SCALES, S, Disabled, R, H, K, P, E>
{
    /// Selects [`DetrendedFluctuation`].
    pub const fn detrended_fluctuation(
        self,
    ) -> FractalBuilder<MAX_LEN, SCALES, S, DetrendedFluctuation, R, H, K, P, E> {
        FractalBuilder {
            scales: self.scales,
            dfa: DetrendedFluctuation,
            rescaled_range: self.rescaled_range,
            higuchi: self.higuchi,
            katz: self.katz,
            petrosian: self.petrosian,
            sample_entropy: self.sample_entropy,
            word: PhantomData,
        }
    }
}

impl<
    const MAX_LEN: usize,
    const SCALES: usize,
    S: PersonalityWord,
    D: Copy,
    H: Copy,
    K: Copy,
    P: Copy,
    E: Copy,
> FractalBuilder<MAX_LEN, SCALES, S, D, Disabled, H, K, P, E>
{
    /// Selects [`RescaledRange`].
    pub const fn rescaled_range(
        self,
    ) -> FractalBuilder<MAX_LEN, SCALES, S, D, RescaledRange, H, K, P, E> {
        FractalBuilder {
            scales: self.scales,
            dfa: self.dfa,
            rescaled_range: RescaledRange,
            higuchi: self.higuchi,
            katz: self.katz,
            petrosian: self.petrosian,
            sample_entropy: self.sample_entropy,
            word: PhantomData,
        }
    }
}

impl<
    const MAX_LEN: usize,
    const SCALES: usize,
    S: PersonalityWord,
    D: Copy,
    R: Copy,
    K: Copy,
    P: Copy,
    E: Copy,
> FractalBuilder<MAX_LEN, SCALES, S, D, R, Disabled, K, P, E>
{
    /// Selects [`Higuchi`].
    pub const fn higuchi(self) -> FractalBuilder<MAX_LEN, SCALES, S, D, R, Higuchi, K, P, E> {
        FractalBuilder {
            scales: self.scales,
            dfa: self.dfa,
            rescaled_range: self.rescaled_range,
            higuchi: Higuchi,
            katz: self.katz,
            petrosian: self.petrosian,
            sample_entropy: self.sample_entropy,
            word: PhantomData,
        }
    }
}

impl<
    const MAX_LEN: usize,
    const SCALES: usize,
    S: PersonalityWord,
    D: Copy,
    R: Copy,
    H: Copy,
    P: Copy,
    E: Copy,
> FractalBuilder<MAX_LEN, SCALES, S, D, R, H, Disabled, P, E>
{
    /// Selects [`Katz`].
    pub const fn katz(self) -> FractalBuilder<MAX_LEN, SCALES, S, D, R, H, Katz, P, E> {
        FractalBuilder {
            scales: self.scales,
            dfa: self.dfa,
            rescaled_range: self.rescaled_range,
            higuchi: self.higuchi,
            katz: Katz,
            petrosian: self.petrosian,
            sample_entropy: self.sample_entropy,
            word: PhantomData,
        }
    }
}

impl<
    const MAX_LEN: usize,
    const SCALES: usize,
    S: PersonalityWord,
    D: Copy,
    R: Copy,
    H: Copy,
    K: Copy,
    E: Copy,
> FractalBuilder<MAX_LEN, SCALES, S, D, R, H, K, Disabled, E>
{
    /// Selects [`Petrosian`].
    pub const fn petrosian(self) -> FractalBuilder<MAX_LEN, SCALES, S, D, R, H, K, Petrosian, E> {
        FractalBuilder {
            scales: self.scales,
            dfa: self.dfa,
            rescaled_range: self.rescaled_range,
            higuchi: self.higuchi,
            katz: self.katz,
            petrosian: Petrosian,
            sample_entropy: self.sample_entropy,
            word: PhantomData,
        }
    }
}

impl<
    const MAX_LEN: usize,
    const SCALES: usize,
    S: PersonalityWord,
    D: Copy,
    R: Copy,
    H: Copy,
    K: Copy,
    P: Copy,
> FractalBuilder<MAX_LEN, SCALES, S, D, R, H, K, P, Disabled>
{
    /// Selects [`SampleEntropy`] with `EMBEDDING` in `1..=MAX_VALIDATED_SAMPLE_ENTROPY_EMBEDDING`.
    #[allow(clippy::type_complexity)]
    pub const fn sample_entropy<const EMBEDDING: usize>(
        self,
        tolerance: S::Distance,
    ) -> Result<FractalBuilder<MAX_LEN, SCALES, S, D, R, H, K, P, SampleEntropy<EMBEDDING, S>>, Error>
    {
        if EMBEDDING == 0 || EMBEDDING > MAX_VALIDATED_SAMPLE_ENTROPY_EMBEDDING {
            return Err(Error::InvalidConfiguration);
        }
        Ok(FractalBuilder {
            scales: self.scales,
            dfa: self.dfa,
            rescaled_range: self.rescaled_range,
            higuchi: self.higuchi,
            katz: self.katz,
            petrosian: self.petrosian,
            sample_entropy: SampleEntropy { tolerance },
            word: PhantomData,
        })
    }
}

impl<
    const MAX_LEN: usize,
    const SCALES: usize,
    S: PersonalityWord,
    D: Slot<MAX_LEN, SCALES, S>,
    R: Slot<MAX_LEN, SCALES, S>,
    H: Slot<MAX_LEN, SCALES, S>,
    K: Slot<MAX_LEN, SCALES, S>,
    P: Slot<MAX_LEN, SCALES, S>,
    E: Slot<MAX_LEN, SCALES, S>,
> FractalBuilder<MAX_LEN, SCALES, S, D, R, H, K, P, E>
{
    /// Finishes a non-empty selection after validating slot support at `MAX_LEN`.
    #[allow(clippy::type_complexity)]
    pub const fn build(
        self,
    ) -> Result<FractalProfile<MAX_LEN, SCALES, D, R, H, K, P, E, S>, Error> {
        if !(D::SELECTED || R::SELECTED || H::SELECTED || K::SELECTED || P::SELECTED || E::SELECTED)
        {
            return Err(Error::InvalidConfiguration);
        }
        if (D::SELECTED || R::SELECTED) && eligible_dfa_scales(&self.scales, MAX_LEN) < 2 {
            return Err(Error::InvalidConfiguration);
        }
        if H::SELECTED && eligible_higuchi_scales(&self.scales, MAX_LEN) < 2 {
            return Err(Error::InvalidConfiguration);
        }
        if MAX_LEN < K::MIN_SAMPLES || MAX_LEN < P::MIN_SAMPLES || MAX_LEN < E::MIN_SAMPLES {
            return Err(Error::InvalidConfiguration);
        }
        Ok(FractalProfile {
            scales: self.scales,
            dfa: self.dfa,
            rescaled_range: self.rescaled_range,
            higuchi: self.higuchi,
            katz: self.katz,
            petrosian: self.petrosian,
            sample_entropy: self.sample_entropy,
            word: PhantomData,
        })
    }
}

/// Statically selected collection of bounded fractal algorithms over `S`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FractalProfile<const MAX_LEN: usize, const SCALES: usize, D, R, H, K, P, E, S> {
    scales: [usize; SCALES],
    dfa: D,
    rescaled_range: R,
    higuchi: H,
    katz: K,
    petrosian: P,
    sample_entropy: E,
    word: PhantomData<fn() -> S>,
}

/// Per-slot caller-owned workspace for [`FractalProfile`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FractalWorkspace<
    const MAX_LEN: usize,
    const SCALES: usize,
    D: Slot<MAX_LEN, SCALES, S>,
    R: Slot<MAX_LEN, SCALES, S>,
    H: Slot<MAX_LEN, SCALES, S>,
    K: Slot<MAX_LEN, SCALES, S>,
    P: Slot<MAX_LEN, SCALES, S>,
    E: Slot<MAX_LEN, SCALES, S>,
    S: PersonalityWord,
> {
    /// DFA artifact storage, or `()` when disabled.
    pub dfa: D::Workspace,
    /// R/S artifact storage, or `()` when disabled.
    pub rescaled_range: R::Workspace,
    /// Higuchi artifact storage, or `()` when disabled.
    pub higuchi: H::Workspace,
    /// Katz workspace (`()`).
    pub katz: K::Workspace,
    /// Petrosian workspace (`()`).
    pub petrosian: P::Workspace,
    /// Sample-entropy buffer, or `()` when disabled.
    pub sample_entropy: E::Workspace,
}

impl<
    const MAX_LEN: usize,
    const SCALES: usize,
    S: PersonalityWord,
    D: Slot<MAX_LEN, SCALES, S>,
    R: Slot<MAX_LEN, SCALES, S>,
    H: Slot<MAX_LEN, SCALES, S>,
    K: Slot<MAX_LEN, SCALES, S>,
    P: Slot<MAX_LEN, SCALES, S>,
    E: Slot<MAX_LEN, SCALES, S>,
> FractalWorkspace<MAX_LEN, SCALES, D, R, H, K, P, E, S>
{
    /// Creates zeroed workspaces for the selected slot types.
    pub const fn new() -> Self {
        Self {
            dfa: D::EMPTY_WORKSPACE,
            rescaled_range: R::EMPTY_WORKSPACE,
            higuchi: H::EMPTY_WORKSPACE,
            katz: K::EMPTY_WORKSPACE,
            petrosian: P::EMPTY_WORKSPACE,
            sample_entropy: E::EMPTY_WORKSPACE,
        }
    }
}

impl<
    const MAX_LEN: usize,
    const SCALES: usize,
    S: PersonalityWord,
    D: Slot<MAX_LEN, SCALES, S>,
    R: Slot<MAX_LEN, SCALES, S>,
    H: Slot<MAX_LEN, SCALES, S>,
    K: Slot<MAX_LEN, SCALES, S>,
    P: Slot<MAX_LEN, SCALES, S>,
    E: Slot<MAX_LEN, SCALES, S>,
> Default for FractalWorkspace<MAX_LEN, SCALES, D, R, H, K, P, E, S>
{
    fn default() -> Self {
        Self::new()
    }
}

/// Per-slot scalar output returned by [`FractalProfile::evaluate`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FractalResult<D, R, H, K, P, E> {
    /// DFA output, or `()` when disabled.
    pub dfa: D,
    /// R/S Hurst output, or `()` when disabled.
    pub rescaled_range: R,
    /// Higuchi output, or `()` when disabled.
    pub higuchi: H,
    /// Katz output, or `()` when disabled.
    pub katz: K,
    /// Petrosian output, or `()` when disabled.
    pub petrosian: P,
    /// Sample-entropy output, or `()` when disabled.
    pub sample_entropy: E,
}

const _: () = {
    assert!(size_of::<Option<FractalEstimate>>() == size_of::<FractalEstimate>());
    assert!(
        size_of::<
            Result<
                FractalResult<
                    DfaSnapshot,
                    HurstSnapshot,
                    HiguchiSnapshot,
                    KatzSnapshot,
                    PetrosianSnapshot,
                    SampleEntropySnapshot<i16>,
                >,
                Error,
            >,
        >() == size_of::<
            FractalResult<
                DfaSnapshot,
                HurstSnapshot,
                HiguchiSnapshot,
                KatzSnapshot,
                PetrosianSnapshot,
                SampleEntropySnapshot<i16>,
            >,
        >()
    );
    assert!(
        size_of::<Result<FractalResult<(), (), (), KatzSnapshot, PetrosianSnapshot, ()>, Error>>()
            == size_of::<FractalResult<(), (), (), KatzSnapshot, PetrosianSnapshot, ()>>()
    );
};

/// Concrete [`FractalResult`] projected across six slot types.
pub type FractalOutput<const MAX_LEN: usize, const SCALES: usize, D, R, H, K, P, E, S> =
    FractalResult<
        <D as Slot<MAX_LEN, SCALES, S>>::Output,
        <R as Slot<MAX_LEN, SCALES, S>>::Output,
        <H as Slot<MAX_LEN, SCALES, S>>::Output,
        <K as Slot<MAX_LEN, SCALES, S>>::Output,
        <P as Slot<MAX_LEN, SCALES, S>>::Output,
        <E as Slot<MAX_LEN, SCALES, S>>::Output,
    >;

/// Exact maximum work and concrete byte layout for one [`FractalProfile`] evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FractalRequirements {
    /// Evaluated sample count.
    pub samples: usize,
    /// Exact maximum calls to [`SampleView::sample`].
    pub sample_reads: usize,
    /// Non-overlapping DFA linear fits.
    pub dfa_blocks: usize,
    /// Non-overlapping R/S blocks.
    pub hurst_blocks: usize,
    /// Higuchi offset subseries.
    pub higuchi_offsets: usize,
    /// Absolute differences accumulated by Higuchi.
    pub higuchi_differences: usize,
    /// Unordered template pairs inspected by sample entropy.
    pub sample_entropy_template_pairs: usize,
    /// Maximum Chebyshev component comparisons.
    pub sample_entropy_component_comparisons: usize,
    /// Maximum fixed-logarithm binary refinement steps.
    pub maximum_logarithm_refinement_steps: usize,
    /// Maximum integer square roots across Hurst blocks.
    pub maximum_integer_square_roots: usize,
    /// Persistent profile size in bytes.
    pub profile_bytes: usize,
    /// Caller-owned workspace size in bytes.
    pub workspace_bytes: usize,
    /// Returned scalar output size in bytes.
    pub result_bytes: usize,
}

impl<
    const MAX_LEN: usize,
    const SCALES: usize,
    S: PersonalityWord,
    D: Slot<MAX_LEN, SCALES, S>,
    R: Slot<MAX_LEN, SCALES, S>,
    H: Slot<MAX_LEN, SCALES, S>,
    K: Slot<MAX_LEN, SCALES, S>,
    P: Slot<MAX_LEN, SCALES, S>,
    E: Slot<MAX_LEN, SCALES, S>,
> FractalProfile<MAX_LEN, SCALES, D, R, H, K, P, E, S>
{
    /// Returns the configured strictly increasing scale schedule.
    pub const fn scales(&self) -> &[usize; SCALES] {
        &self.scales
    }

    /// Returns exact maximum work and concrete selected layouts for `samples` (`1..=MAX_LEN`).
    pub const fn requirements(&self, samples: usize) -> Result<FractalRequirements, Error> {
        const_try!(self.validate_len(samples));
        let dfa = if D::SELECTED {
            dfa_requirements(samples, &self.scales)
        } else {
            SlotRequirements::EMPTY
        };
        let rr = if R::SELECTED {
            hurst_requirements(samples, &self.scales)
        } else {
            SlotRequirements::EMPTY
        };
        let hig = if H::SELECTED {
            higuchi_requirements(samples, &self.scales)
        } else {
            SlotRequirements::EMPTY
        };
        let katz = if K::SELECTED {
            katz_requirements(samples)
        } else {
            SlotRequirements::EMPTY
        };
        let pet = if P::SELECTED {
            petrosian_requirements(samples)
        } else {
            SlotRequirements::EMPTY
        };
        let se = match E::EMBEDDING {
            Some(embedding) => const_try!(sample_entropy_requirements(samples, embedding)),
            None => SlotRequirements::EMPTY,
        };
        let work = const_try!(dfa.checked_add(rr));
        let work = const_try!(work.checked_add(hig));
        let work = const_try!(work.checked_add(katz));
        let work = const_try!(work.checked_add(pet));
        let work = const_try!(work.checked_add(se));
        Ok(FractalRequirements {
            samples,
            sample_reads: work.sample_reads,
            dfa_blocks: work.dfa_blocks,
            hurst_blocks: work.hurst_blocks,
            higuchi_offsets: work.higuchi_offsets,
            higuchi_differences: work.higuchi_differences,
            sample_entropy_template_pairs: work.template_pairs,
            sample_entropy_component_comparisons: work.template_component_comparisons,
            maximum_logarithm_refinement_steps: work.logarithm_refinement_steps,
            maximum_integer_square_roots: work.integer_square_roots,
            profile_bytes: size_of::<Self>(),
            workspace_bytes: size_of::<FractalWorkspace<MAX_LEN, SCALES, D, R, H, K, P, E, S>>(),
            result_bytes: size_of::<FractalOutput<MAX_LEN, SCALES, D, R, H, K, P, E, S>>(),
        })
    }

    const fn validate_len(&self, samples: usize) -> Result<(), Error> {
        if samples == 0 {
            return Err(Error::EmptyInput);
        }
        if samples > MAX_LEN {
            return Err(Error::CapacityExceeded);
        }
        Ok(())
    }
}

c0nst::c0nst! {
    impl<
        const MAX_LEN: usize,
        const SCALES: usize,
        S: PersonalityWord,
        D: Slot<MAX_LEN, SCALES, S>,
        R: Slot<MAX_LEN, SCALES, S>,
        H: Slot<MAX_LEN, SCALES, S>,
        K: Slot<MAX_LEN, SCALES, S>,
        P: Slot<MAX_LEN, SCALES, S>,
        E: Slot<MAX_LEN, SCALES, S>,
    > FractalProfile<MAX_LEN, SCALES, D, R, H, K, P, E, S>
    {
        pub(crate) c0nst fn same_config(&self, other: &Self) -> bool
        where
            S: [c0nst] PersonalityWord,
            E: [c0nst] Slot<MAX_LEN, SCALES, S>,
        {
            if !self.sample_entropy.same_slot(&other.sample_entropy, Internal::new()) {
                return false;
            }
            let mut i = 0_usize;
            while i < SCALES {
                if self.scales[i] != other.scales[i] {
                    return false;
                }
                i += 1;
            }
            true
        }

        /// Returns machine-readable static and runtime semantics for selected algorithms.
        pub c0nst fn descriptor(&self) -> FractalProfileDescriptor<'_>
        where
            S: [c0nst] PersonalityWord,
            E: [c0nst] Slot<MAX_LEN, SCALES, S>,
        {
            let token = Internal::new();
            let dfa_min = (second_dfa_scale(&self.scales) * 2) as u32;
            let dfa = match D::DESCRIPTOR {
                Some(mut d) => {
                    d.minimum_samples = dfa_min;
                    Some(d)
                }
                None => None,
            };
            let rescaled_range_hurst = match R::DESCRIPTOR {
                Some(mut d) => {
                    d.minimum_samples = dfa_min;
                    Some(d)
                }
                None => None,
            };
            let higuchi = match H::DESCRIPTOR {
                Some(mut d) => {
                    if let [_, second, ..] = self.scales.as_slice() {
                        d.minimum_samples = (*second + 1) as u32;
                    }
                    Some(d)
                }
                None => None,
            };
            let sample_entropy_embedding = E::EMBEDDING;
            let sample_entropy = match (E::DESCRIPTOR, sample_entropy_embedding) {
                (Some(mut d), Some(embedding)) => {
                    d.minimum_samples = (embedding + 2) as u32;
                    Some(d)
                }
                _ => None,
            };
            FractalProfileDescriptor {
                maximum_samples: MAX_LEN,
                scales: &self.scales,
                dfa,
                rescaled_range_hurst,
                higuchi,
                katz: K::DESCRIPTOR,
                petrosian: P::DESCRIPTOR,
                sample_entropy,
                sample_entropy_embedding,
                sample_entropy_tolerance: self.sample_entropy.tolerance_u32(token),
                fixed_fractional_bits: 16,
                logarithm_base: 2,
                sample_entropy_natural_log_output: E::SELECTED,
                checked_overflow: true,
            }
        }

        /// Evaluates all selected algorithms over one stable view using caller-owned `workspace`.
        ///
        /// Returns [`Error::EmptyInput`] or [`Error::CapacityExceeded`] without modifying
        /// `workspace`; on [`Error::ViewContractViolation`], `workspace` contents are unspecified.
        #[inline(never)]
        #[allow(clippy::type_complexity)]
        pub c0nst fn evaluate<V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            workspace: &mut FractalWorkspace<MAX_LEN, SCALES, D, R, H, K, P, E, S>,
        ) -> Result<FractalOutput<MAX_LEN, SCALES, D, R, H, K, P, E, S>, Error>
        where
            S: [c0nst] PersonalityWord,
            D: [c0nst] Slot<MAX_LEN, SCALES, S>,
            R: [c0nst] Slot<MAX_LEN, SCALES, S>,
            H: [c0nst] Slot<MAX_LEN, SCALES, S>,
            K: [c0nst] Slot<MAX_LEN, SCALES, S>,
            P: [c0nst] Slot<MAX_LEN, SCALES, S>,
            E: [c0nst] Slot<MAX_LEN, SCALES, S>,
        {
            let len = samples.len();
            const_try!(self.validate_len(len));
            let token = Internal::new();
            let katz = const_try!(self.katz.evaluate(
                samples,
                len,
                &self.scales,
                &mut workspace.katz,
                token,
            ));
            let petrosian = const_try!(self.petrosian.evaluate(
                samples,
                len,
                &self.scales,
                &mut workspace.petrosian,
                token,
            ));
            let dfa = const_try!(self.dfa.evaluate(
                samples,
                len,
                &self.scales,
                &mut workspace.dfa,
                token,
            ));
            let rescaled_range = const_try!(self.rescaled_range.evaluate(
                samples,
                len,
                &self.scales,
                &mut workspace.rescaled_range,
                token,
            ));
            let higuchi = const_try!(self.higuchi.evaluate(
                samples,
                len,
                &self.scales,
                &mut workspace.higuchi,
                token,
            ));
            let sample_entropy = const_try!(self.sample_entropy.evaluate(
                samples,
                len,
                &self.scales,
                &mut workspace.sample_entropy,
                token,
            ));
            Ok(FractalResult {
                dfa,
                rescaled_range,
                higuchi,
                katz,
                petrosian,
                sample_entropy,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use super::*;

    const CORPUS_TOLERANCE_Q16: f64 = 16.0;

    fn oracle_ols(points: &[(f64, f64)]) -> f64 {
        let n = points.len() as f64;
        let sx: f64 = points.iter().map(|p| p.0).sum();
        let sy: f64 = points.iter().map(|p| p.1).sum();
        let sxy: f64 = points.iter().map(|p| p.0 * p.1).sum();
        let sxx: f64 = points.iter().map(|p| p.0 * p.0).sum();
        (n * sxy - sx * sy) / (n * sxx - sx * sx)
    }

    struct OracleDfaPoint {
        scale: usize,
        usable: bool,
        f_sq: f64,
    }

    struct OracleHurstPoint {
        scale: usize,
        usable: bool,
        valid_blocks: u32,
        mean_rs: f64,
    }

    struct OracleHiguchiPoint {
        scale: usize,
        usable: bool,
        valid_offsets: u32,
        mean_l: f64,
    }

    fn oracle_dfa(
        samples: &[i64],
        scales: &[usize],
    ) -> (Result<f64, FractalUndefined>, std::vec::Vec<OracleDfaPoint>) {
        let n = samples.len();
        if n < 8 {
            return (
                Err(FractalUndefined::InsufficientSamples),
                std::vec::Vec::new(),
            );
        }
        let mean = samples.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
        let mut integrated = std::vec::Vec::with_capacity(n);
        let mut acc = 0.0;
        for &v in samples {
            acc += v as f64 - mean;
            integrated.push(acc);
        }
        let mut candidate = 0_usize;
        let mut pts = std::vec::Vec::new();
        let mut artifact = std::vec::Vec::with_capacity(scales.len());
        for &s in scales {
            if !dfa_scale_is_eligible(n, s) {
                artifact.push(OracleDfaPoint {
                    scale: s,
                    usable: false,
                    f_sq: 0.0,
                });
                continue;
            }
            candidate += 1;
            let blocks = n / s;
            let mut sq = 0.0;
            for block in integrated[..blocks * s].chunks_exact(s) {
                let sx: f64 = (0..s).map(|x| x as f64).sum();
                let sy: f64 = block.iter().sum();
                let sxx: f64 = (0..s).map(|x| (x * x) as f64).sum();
                let sxy: f64 = block.iter().enumerate().map(|(x, &y)| x as f64 * y).sum();
                let det = s as f64 * sxx - sx * sx;
                let slope = (s as f64 * sxy - sx * sy) / det;
                let intercept = (sy - slope * sx) / s as f64;
                for (x, &y) in block.iter().enumerate() {
                    let r = y - (intercept + slope * x as f64);
                    sq += r * r;
                }
            }
            let f_sq = sq / (blocks * s) as f64;
            let usable = sq > 1e-18;
            artifact.push(OracleDfaPoint {
                scale: s,
                usable,
                f_sq,
            });
            if usable {
                pts.push(((s as f64).log2(), f_sq.sqrt().log2()));
            }
        }
        let estimate = if pts.len() < 2 {
            Err(if candidate < 2 {
                FractalUndefined::InsufficientScales
            } else {
                FractalUndefined::ZeroVariation
            })
        } else {
            Ok(oracle_ols(&pts))
        };
        (estimate, artifact)
    }

    fn oracle_hurst(
        samples: &[i64],
        scales: &[usize],
    ) -> (
        Result<f64, FractalUndefined>,
        std::vec::Vec<OracleHurstPoint>,
    ) {
        let n = samples.len();
        if n < 8 {
            return (
                Err(FractalUndefined::InsufficientSamples),
                std::vec::Vec::new(),
            );
        }
        let mut candidate = 0_usize;
        let mut pts = std::vec::Vec::new();
        let mut artifact = std::vec::Vec::with_capacity(scales.len());
        for &s in scales {
            if !dfa_scale_is_eligible(n, s) {
                artifact.push(OracleHurstPoint {
                    scale: s,
                    usable: false,
                    valid_blocks: 0,
                    mean_rs: 0.0,
                });
                continue;
            }
            candidate += 1;
            let mut ratios = std::vec::Vec::new();
            for block in samples.chunks_exact(s) {
                let mean = block.iter().map(|&v| v as f64).sum::<f64>() / s as f64;
                let var = block
                    .iter()
                    .map(|&v| {
                        let d = v as f64 - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / s as f64;
                if var == 0.0 {
                    continue;
                }
                let (mut cum, mut lo, mut hi) = (0.0_f64, 0.0_f64, 0.0_f64);
                for &v in block {
                    cum += v as f64 - mean;
                    lo = lo.min(cum);
                    hi = hi.max(cum);
                }
                ratios.push((hi - lo) / var.sqrt());
            }
            if !ratios.is_empty() {
                let mean_rs = ratios.iter().sum::<f64>() / ratios.len() as f64;
                artifact.push(OracleHurstPoint {
                    scale: s,
                    usable: true,
                    valid_blocks: ratios.len() as u32,
                    mean_rs,
                });
                pts.push(((s as f64).log2(), mean_rs.log2()));
            } else {
                artifact.push(OracleHurstPoint {
                    scale: s,
                    usable: false,
                    valid_blocks: 0,
                    mean_rs: 0.0,
                });
            }
        }
        let estimate = if pts.len() < 2 {
            Err(if candidate < 2 {
                FractalUndefined::InsufficientScales
            } else {
                FractalUndefined::ZeroVariation
            })
        } else {
            Ok(oracle_ols(&pts))
        };
        (estimate, artifact)
    }

    fn oracle_higuchi(
        samples: &[i64],
        scales: &[usize],
    ) -> (
        Result<f64, FractalUndefined>,
        std::vec::Vec<OracleHiguchiPoint>,
    ) {
        let n = samples.len();
        if n < 3 {
            return (
                Err(FractalUndefined::InsufficientSamples),
                std::vec::Vec::new(),
            );
        }
        let mut candidate = 0_usize;
        let mut pts = std::vec::Vec::new();
        let mut artifact = std::vec::Vec::with_capacity(scales.len());
        for &k in scales {
            if k == 0 || k >= n {
                artifact.push(OracleHiguchiPoint {
                    scale: k,
                    usable: false,
                    valid_offsets: 0,
                    mean_l: 0.0,
                });
                continue;
            }
            candidate += 1;
            let mut lens = std::vec::Vec::new();
            for offset in 0..k {
                let q = (n - 1 - offset) / k;
                if q == 0 {
                    continue;
                }
                let sum: f64 = (1..=q)
                    .map(|j| (samples[offset + j * k] - samples[offset + (j - 1) * k]).abs() as f64)
                    .sum();
                lens.push(sum * ((n - 1) as f64) / ((q * k * k) as f64));
            }
            let mean_l = lens.iter().sum::<f64>() / lens.len() as f64;
            let usable = mean_l > 0.0;
            artifact.push(OracleHiguchiPoint {
                scale: k,
                usable,
                valid_offsets: lens.len() as u32,
                mean_l,
            });
            if usable {
                pts.push((-(k as f64).log2(), mean_l.log2()));
            }
        }
        let estimate = if pts.len() < 2 {
            Err(if candidate < 2 {
                FractalUndefined::InsufficientScales
            } else {
                FractalUndefined::ZeroVariation
            })
        } else {
            Ok(oracle_ols(&pts))
        };
        (estimate, artifact)
    }

    fn oracle_sample_entropy(window: &[i64], m: usize, tol: u64) -> (u64, u64) {
        let templates = window.len().saturating_sub(m);
        let within =
            |a: i64, b: i64| (i128::from(a) - i128::from(b)).unsigned_abs() <= u128::from(tol);
        let (mut matches, mut extended) = (0_u64, 0_u64);
        for l in 0..templates {
            for r in l + 1..templates {
                if (0..m).all(|k| within(window[l + k], window[r + k])) {
                    matches += 1;
                    if within(window[l + m], window[r + m]) {
                        extended += 1;
                    }
                }
            }
        }
        (matches, extended)
    }

    fn test_log_log_slope(points: &[(i64, i64)]) -> Result<Option<i32>, Error> {
        let mut fit = LogLogFit::EMPTY;
        for &(x, y) in points {
            fit.push(x, y)?;
        }
        fit.slope()
    }

    fn assert_close_q16_tol(
        actual: FractalEstimate,
        expected: Result<f64, FractalUndefined>,
        tolerance_q16: f64,
    ) {
        assert_eq!(actual.quality, Quality::Approximate);
        assert_eq!(actual.value().err(), expected.err());
        if let (Ok(got), Ok(want)) = (actual.value(), expected) {
            let diff = (f64::from(got.to_bits()) - want * 65_536.0).abs();
            assert!(diff <= tolerance_q16, "got={got} want={want} diff={diff}");
        }
    }

    fn assert_close_q16(actual: FractalEstimate, expected: Result<f64, FractalUndefined>) {
        assert_close_q16_tol(actual, expected, CORPUS_TOLERANCE_Q16);
    }

    #[test]
    fn width_predicates_and_const_builder_enforce_bounds() {
        assert_eq!(growth_bits(usize::MAX), usize::BITS);
        assert_eq!(dfa_integrated_bits(32, 128), 46);
        assert_eq!(dfa_fit_bits(32, 128), 124);
        assert_eq!(rescaled_range_variance_bits(32, 128), 78);
        assert_eq!(higuchi_length_bits(32, 128), 55);
        assert_eq!(katz_path_bits(32, 128), 39);
        assert!(!fractal_word_admits(0, 128));
        assert!(fractal_word_admits(8, 128));
        assert!(fractal_word_admits(16, 128));
        assert!(fractal_word_admits(32, 128));
        assert!(!fractal_word_admits(33, 128));
        assert_eq!(second_dfa_scale(&[1, 2]), 5);

        type Full<const M: usize> = FractalProfile<
            64,
            4,
            DetrendedFluctuation,
            RescaledRange,
            Higuchi,
            Katz,
            Petrosian,
            SampleEntropy<M, i16>,
            i16,
        >;
        type FullWs<const M: usize> = FractalWorkspace<
            64,
            4,
            DetrendedFluctuation,
            RescaledRange,
            Higuchi,
            Katz,
            Petrosian,
            SampleEntropy<M, i16>,
            i16,
        >;
        const fn build_full<const M: usize>(scales: [usize; 4]) -> Result<Full<M>, Error> {
            let builder = match FractalBuilder::<64, 4, i16>::new(scales) {
                Ok(b) => b,
                Err(e) => return Err(e),
            };
            let builder = match builder
                .detrended_fluctuation()
                .rescaled_range()
                .higuchi()
                .katz()
                .petrosian()
                .sample_entropy::<M>(3)
            {
                Ok(b) => b,
                Err(e) => return Err(e),
            };
            builder.build()
        }
        const FULL: Result<Full<2>, Error> = build_full::<2>([1, 4, 8, 16]);
        const BAD_M0: Result<Full<0>, Error> = build_full::<0>([1, 4, 8, 16]);
        const BAD_M9: Result<Full<9>, Error> = build_full::<9>([1, 4, 8, 16]);
        const CONST_WS: FullWs<2> = FractalWorkspace::new();
        const CONST_REQ32: Result<FractalRequirements, Error> = match FULL {
            Ok(p) => p.requirements(32),
            Err(e) => Err(e),
        };
        let profile = FULL.unwrap();
        assert_eq!(CONST_WS, FractalWorkspace::default());
        assert_eq!(CONST_REQ32, profile.requirements(32));
        assert_eq!(build_full::<2>([1, 4, 8, 16]), FULL);
        assert_eq!(build_full::<0>([1, 4, 8, 16]), BAD_M0);
        assert_eq!(build_full::<9>([1, 4, 8, 16]), BAD_M9);
        assert_eq!(
            build_full::<2>([0, 4, 8, 16]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(profile.scales(), &[1, 4, 8, 16]);
        assert_eq!(profile.sample_entropy.tolerance(), 3);
        assert_eq!(BAD_M0, Err(Error::InvalidConfiguration));
        assert_eq!(BAD_M9, Err(Error::InvalidConfiguration));

        assert_eq!(
            FractalBuilder::<0, 0, i16>::new([]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            FractalBuilder::<129, 0, i16>::new([]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            FractalBuilder::<16, 2, i16>::new([0, 4]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            FractalBuilder::<16, 2, i16>::new([4, 4]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            FractalBuilder::<16, 1, i16>::new([16]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            FractalBuilder::<16, 0, i16>::new([]).unwrap().build(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            FractalBuilder::<15, 2, i16>::new([4, 8])
                .unwrap()
                .detrended_fluctuation()
                .build(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            FractalBuilder::<16, 1, i16>::new([4])
                .unwrap()
                .higuchi()
                .build(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            FractalBuilder::<2, 0, i16>::new([]).unwrap().katz().build(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            FractalBuilder::<1, 0, i16>::new([])
                .unwrap()
                .petrosian()
                .build(),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            FractalBuilder::<3, 0, i16>::new([])
                .unwrap()
                .sample_entropy::<2>(0)
                .unwrap()
                .build(),
            Err(Error::InvalidConfiguration)
        );
        let min_se = FractalBuilder::<4, 0, i16>::new([])
            .unwrap()
            .sample_entropy::<2>(0)
            .unwrap()
            .build()
            .unwrap();
        assert_eq!(
            min_se.descriptor().sample_entropy.unwrap().minimum_samples,
            4
        );
        assert_eq!(min_se.requirements(4).unwrap().sample_reads, 4);

        let local = FractalBuilder::<32, 0, i16>::new([])
            .unwrap()
            .katz()
            .petrosian()
            .build()
            .unwrap();
        let local_desc = local.descriptor();
        assert_eq!(local_desc.dfa, None);
        assert_eq!(local_desc.rescaled_range_hurst, None);
        assert_eq!(local_desc.higuchi, None);
        assert_eq!(local_desc.katz, Some(FRACTAL_KATZ));
        assert_eq!(local_desc.petrosian, Some(FRACTAL_PETROSIAN));
        assert_eq!(local_desc.sample_entropy, None);
        assert_eq!(local_desc.sample_entropy_embedding, None);
        assert_eq!(local_desc.sample_entropy_tolerance, None);
        assert!(!local_desc.sample_entropy_natural_log_output);
        assert!(profile.descriptor().sample_entropy_natural_log_output);
        let local_req = local.requirements(16).unwrap();
        assert_eq!(local_req.workspace_bytes, 0);
        assert_eq!(local_req.sample_reads, 32);
        assert_eq!(local_req.maximum_logarithm_refinement_steps, 64 + 48);
        assert_eq!(local.requirements(1).unwrap().sample_reads, 0);
        assert_eq!(
            local
                .requirements(1)
                .unwrap()
                .maximum_logarithm_refinement_steps,
            0
        );
        assert_eq!(local.requirements(2).unwrap().sample_reads, 2);
        assert_eq!(
            local
                .requirements(2)
                .unwrap()
                .maximum_logarithm_refinement_steps,
            48
        );

        assert_eq!(profile.requirements(0), Err(Error::EmptyInput));
        assert_eq!(profile.requirements(65), Err(Error::CapacityExceeded));
        let req1 = profile.requirements(1).unwrap();
        assert_eq!(req1.sample_reads, 0);
        assert_eq!(req1.maximum_logarithm_refinement_steps, 0);
        let req2 = profile.requirements(2).unwrap();
        assert_eq!(req2.sample_reads, 2);
        assert_eq!(req2.higuchi_offsets, 0);
        assert_eq!(req2.maximum_logarithm_refinement_steps, 48);
        let req4 = profile.requirements(4).unwrap();
        assert_eq!(req4.dfa_blocks, 0);
        assert_eq!(req4.higuchi_offsets, 1);
        assert_eq!(req4.maximum_logarithm_refinement_steps, 64 + 48);
        let req8 = profile.requirements(8).unwrap();
        assert_eq!(req8.dfa_blocks, 2);
        assert_eq!(req8.hurst_blocks, 2);
        assert_eq!(
            req8.maximum_logarithm_refinement_steps,
            2 * 32 + 64 + 48 + 32
        );
        let full_req = profile.requirements(32).unwrap();
        assert_eq!(full_req.samples, 32);
        assert_eq!(full_req.dfa_blocks, 8 + 4 + 2);
        assert_eq!(full_req.hurst_blocks, 8 + 4 + 2);
        assert_eq!(full_req.higuchi_offsets, 29);
        assert_eq!(full_req.higuchi_differences, 99);
        assert_eq!(full_req.sample_entropy_template_pairs, 30 * 29 / 2);
        assert_eq!(
            full_req.sample_entropy_component_comparisons,
            30 * 29 / 2 * 3
        );
        assert_eq!(full_req.maximum_integer_square_roots, 14);
        assert_eq!(
            full_req.maximum_logarithm_refinement_steps,
            3 * 48 + 3 * 32 + 4 * 32 + 64 + 48 + 32
        );
        assert_eq!(full_req.profile_bytes, size_of::<Full<2>>());
        assert_eq!(full_req.workspace_bytes, size_of::<FullWs<2>>());
        assert_eq!(
            full_req.result_bytes,
            size_of::<
                FractalOutput<
                    64,
                    4,
                    DetrendedFluctuation,
                    RescaledRange,
                    Higuchi,
                    Katz,
                    Petrosian,
                    SampleEntropy<2, i16>,
                    i16,
                >,
            >()
        );

        assert_eq!(choose_two(usize::MAX), Err(Error::Overflow));
        assert_eq!(checked_add(usize::MAX, 1), Err(Error::Overflow));
        assert_eq!(
            sample_entropy_requirements(usize::MAX, 1),
            Err(Error::Overflow)
        );
        for max_req in [
            SlotRequirements {
                sample_reads: usize::MAX,
                ..SlotRequirements::EMPTY
            },
            SlotRequirements {
                template_component_comparisons: usize::MAX,
                ..SlotRequirements::EMPTY
            },
            SlotRequirements {
                logarithm_refinement_steps: usize::MAX,
                ..SlotRequirements::EMPTY
            },
            SlotRequirements {
                integer_square_roots: usize::MAX,
                ..SlotRequirements::EMPTY
            },
        ] {
            let one = SlotRequirements {
                sample_reads: 1,
                template_component_comparisons: 1,
                logarithm_refinement_steps: 1,
                integer_square_roots: 1,
                ..SlotRequirements::EMPTY
            };
            assert_eq!(max_req.checked_add(one), Err(Error::Overflow));
        }
    }

    #[test]
    fn all_six_words_match_independent_oracles_and_preserve_workspace_on_error() {
        fn run_word<S: PersonalityWord>() {
            let scales = [1, 2, 4, 8, 16, 32, 64];
            let min = S::MIN.to_i64();
            let max = S::MAX.to_i64();
            let span = (max - min) as u64;
            let sample_at = |frac_num: u64, frac_den: u64| -> S {
                let offset =
                    ((u128::from(span) * u128::from(frac_num)) / u128::from(frac_den)) as i64;
                S::try_from_i64(min + offset).unwrap()
            };
            let quarter_tol = sample_at(1, 4).distance(S::MIN);
            assert!(S::distance_to_u32(quarter_tol) > 0);

            let profile = FractalBuilder::<MAX_VALIDATED_FRACTAL_SAMPLES, 7, S>::new(scales)
                .unwrap()
                .detrended_fluctuation()
                .rescaled_range()
                .higuchi()
                .katz()
                .petrosian()
                .sample_entropy::<2>(quarter_tol)
                .unwrap()
                .build()
                .unwrap();

            let mut ws = FractalWorkspace::default();

            let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };

            // Evaluate descending lengths on one workspace to verify stale scale points clear.
            for len in [128_usize, 64, 17, 10, 8, 7, 5, 4, 3, 2, 1] {
                let constant = std::vec![sample_at(1, 2); len];
                let alternating: std::vec::Vec<S> = (0..len)
                    .map(|i| if i % 2 == 0 { S::MIN } else { S::MAX })
                    .collect();
                let step: std::vec::Vec<S> = (0..len)
                    .map(|i| if i < len / 2 { S::MIN } else { S::MAX })
                    .collect();
                let tail_jump: std::vec::Vec<S> = (0..len)
                    .map(|i| if i + 1 < len { S::MIN } else { S::MAX })
                    .collect();
                let ramp: std::vec::Vec<S> = (0..len)
                    .map(|i| sample_at(i as u64, (len - 1).max(1) as u64))
                    .collect();
                let random: std::vec::Vec<S> =
                    (0..len).map(|_| sample_at(next() % 1024, 1023)).collect();

                for window in [&constant, &alternating, &step, &tail_jump, &ramp, &random] {
                    let res = profile.evaluate(window.as_slice(), &mut ws).unwrap();
                    let raw: std::vec::Vec<i64> = window.iter().map(|s| s.to_i64()).collect();

                    let (exp_dfa, exp_dfa_pts) = oracle_dfa(&raw, &scales);
                    let (exp_hurst, exp_hurst_pts) = oracle_hurst(&raw, &scales);
                    let (exp_hig, exp_hig_pts) = oracle_higuchi(&raw, &scales);
                    assert_close_q16(res.dfa.exponent, exp_dfa);
                    assert_close_q16(res.rescaled_range.exponent, exp_hurst);
                    assert_close_q16(res.higuchi.dimension, exp_hig);

                    // Verify every scale-point artifact field against independent f64 oracles.
                    if len < 8 {
                        assert_eq!(ws.dfa.points(), &[EMPTY_DFA_POINT; 7]);
                        assert_eq!(ws.rescaled_range.points(), &[EMPTY_HURST_POINT; 7]);
                    } else {
                        for (got, want) in ws.dfa.points().iter().zip(&exp_dfa_pts) {
                            assert_eq!(got.scale, want.scale);
                            assert_eq!(got.usable, want.usable);
                            if want.usable {
                                let ratio = got.squared_fluctuation_numerator as f64
                                    / got.squared_fluctuation_denominator as f64;
                                let rel = (ratio - want.f_sq).abs() / want.f_sq.max(1.0);
                                assert!(rel <= 1e-9, "got={ratio} want={} rel={rel}", want.f_sq);
                            } else {
                                assert_eq!(got.squared_fluctuation_numerator, 0);
                            }
                        }
                        for (got, want) in ws.rescaled_range.points().iter().zip(&exp_hurst_pts) {
                            assert_eq!(got.scale, want.scale);
                            assert_eq!(got.usable, want.usable);
                            assert_eq!(got.valid_blocks, want.valid_blocks);
                            if want.usable {
                                let want_q16 = want.mean_rs * 65_536.0;
                                let diff = (got.mean_rescaled_range_q16 as f64 - want_q16).abs();
                                assert!(
                                    diff <= 2.0,
                                    "hurst pt got={} want={want_q16}",
                                    got.mean_rescaled_range_q16,
                                );
                            }
                        }
                    }
                    if len < 3 {
                        assert_eq!(ws.higuchi.points(), &[EMPTY_HIGUCHI_POINT; 7]);
                    } else {
                        for (got, want) in ws.higuchi.points().iter().zip(&exp_hig_pts) {
                            assert_eq!(got.scale, want.scale);
                            assert_eq!(got.usable, want.usable);
                            assert_eq!(got.valid_offsets, want.valid_offsets);
                            if want.usable {
                                let want_q16 = want.mean_l * 65_536.0;
                                let diff = (got.mean_length_q16 as f64 - want_q16).abs();
                                assert!(
                                    diff <= 2.0 + want_q16 * 1e-12,
                                    "higuchi pt got={} want={want_q16}",
                                    got.mean_length_q16
                                );
                            }
                        }
                    }

                    // Katz exact path length and displacement.
                    if len < 3 {
                        assert_eq!(
                            res.katz.dimension.value(),
                            Err(FractalUndefined::InsufficientSamples)
                        );
                        assert_eq!(res.katz.dimension.support, 0);
                    } else {
                        let exp_path: u64 = raw
                            .windows(2)
                            .map(|w| (i128::from(w[1]) - i128::from(w[0])).unsigned_abs() as u64)
                            .sum();
                        let exp_disp: u32 = raw[1..]
                            .iter()
                            .map(|&v| (i128::from(v) - i128::from(raw[0])).unsigned_abs() as u32)
                            .max()
                            .unwrap_or(0);
                        assert_eq!(res.katz.path_length, exp_path);
                        assert_eq!(res.katz.maximum_displacement, exp_disp);
                        if exp_path == 0 {
                            assert_eq!(
                                res.katz.dimension.value(),
                                Err(FractalUndefined::ZeroPathLength)
                            );
                        } else {
                            let num = ((len - 1) as f64).log2();
                            let den =
                                (((len - 1) as f64 * exp_disp as f64) / exp_path as f64).log2();
                            let exp = if den <= 0.0 {
                                Err(FractalUndefined::DegenerateRegression)
                            } else {
                                Ok(num / den)
                            };
                            assert_close_q16(res.katz.dimension, exp);
                        }
                    }

                    // Petrosian exact sign changes.
                    if len < 2 {
                        assert_eq!(
                            res.petrosian.dimension.value(),
                            Err(FractalUndefined::InsufficientSamples)
                        );
                        assert_eq!(res.petrosian.dimension.support, 0);
                    } else {
                        let signs: std::vec::Vec<_> =
                            raw.windows(2).map(|w| w[1].cmp(&w[0])).collect();
                        let exp_changes = signs.windows(2).filter(|p| p[0] != p[1]).count() as u32;
                        assert_eq!(res.petrosian.difference_sign_changes, exp_changes);
                        let n = len as f64;
                        let exp_p =
                            n.log2() / (n.log2() + (n / (n + 0.4 * f64::from(exp_changes))).log2());
                        assert_close_q16(res.petrosian.dimension, Ok(exp_p));
                    }

                    // Sample entropy exact template match counts.
                    let tol_u64 = u64::from(S::distance_to_u32(quarter_tol));
                    if len < 4 {
                        assert_eq!(
                            res.sample_entropy.entropy_nats.value(),
                            Err(FractalUndefined::InsufficientSamples)
                        );
                    } else {
                        let (exp_m, exp_e) = oracle_sample_entropy(&raw, 2, tol_u64);
                        assert_eq!(res.sample_entropy.template_matches, exp_m);
                        assert_eq!(res.sample_entropy.extended_matches, exp_e);
                        assert_eq!(res.sample_entropy.embedding, 2);
                        assert_eq!(res.sample_entropy.tolerance, quarter_tol);
                        let exp_se = if exp_m == 0 {
                            Err(FractalUndefined::NoTemplateMatches)
                        } else if exp_e == 0 {
                            Err(FractalUndefined::NoExtendedTemplateMatches)
                        } else {
                            Ok((exp_m as f64 / exp_e as f64).ln())
                        };
                        assert_close_q16(res.sample_entropy.entropy_nats, exp_se);
                    }
                }
            }

            // Rejected lengths leave workspace bit-identical.
            let before = ws.clone();
            assert_eq!(
                profile.evaluate(&[] as &[S], &mut ws),
                Err(Error::EmptyInput)
            );
            let over = std::vec![S::ZERO; MAX_VALIDATED_FRACTAL_SAMPLES + 1];
            assert_eq!(
                profile.evaluate(over.as_slice(), &mut ws),
                Err(Error::CapacityExceeded)
            );
            assert_eq!(ws, before);
            assert!(!std::format!("{ws:?}").is_empty());
        }

        run_word::<i8>();
        run_word::<i16>();
        run_word::<i32>();
        run_word::<u8>();
        run_word::<u16>();
        run_word::<u32>();

        // Closed-form Higuchi dimension on a straight 1D ramp is exact `1.0`.
        let hig_ramp = FractalBuilder::<64, 5, i16>::new([1, 2, 4, 8, 16])
            .unwrap()
            .higuchi()
            .build()
            .unwrap();
        let ramp_64: std::vec::Vec<i16> = (0..64).collect();
        let mut hws64 = FractalWorkspace::new();
        let h_ramp = hig_ramp.evaluate(ramp_64.as_slice(), &mut hws64).unwrap();
        assert_eq!(
            h_ramp.higuchi.dimension.value(),
            Ok(I16F16::from_bits(1 << 16))
        );

        // 32-bit extrema: all-MAX, single-drop impulse, and all-MIN at 128 samples.
        let full_u32 = FractalBuilder::<128, 4, u32>::new([1, 4, 8, 16])
            .unwrap()
            .detrended_fluctuation()
            .rescaled_range()
            .higuchi()
            .katz()
            .petrosian()
            .sample_entropy::<2>(1)
            .unwrap()
            .build()
            .unwrap();
        let mut ws_u32 = FractalWorkspace::new();
        let all_max = [u32::MAX; 128];
        let r_max = full_u32.evaluate(&all_max[..], &mut ws_u32).unwrap();
        assert_eq!(
            r_max.dfa.exponent.value(),
            Err(FractalUndefined::ZeroVariation)
        );
        assert_eq!(
            r_max.katz.dimension.value(),
            Err(FractalUndefined::ZeroPathLength)
        );
        let mut drop_one = [u32::MAX; 128];
        drop_one[127] = 0;
        let r_drop = full_u32.evaluate(&drop_one[..], &mut ws_u32).unwrap();
        let raw_drop: std::vec::Vec<i64> = drop_one.iter().map(|&v| i64::from(v)).collect();
        assert_close_q16(r_drop.dfa.exponent, oracle_dfa(&raw_drop, &[1, 4, 8, 16]).0);
        assert_close_q16(
            r_drop.higuchi.dimension,
            oracle_higuchi(&raw_drop, &[1, 4, 8, 16]).0,
        );
        let full_i32 = FractalBuilder::<128, 4, i32>::new([1, 4, 8, 16])
            .unwrap()
            .detrended_fluctuation()
            .rescaled_range()
            .higuchi()
            .katz()
            .petrosian()
            .sample_entropy::<2>(1)
            .unwrap()
            .build()
            .unwrap();
        let mut ws_i32 = FractalWorkspace::new();
        let r_min = full_i32
            .evaluate(&[i32::MIN; 128][..], &mut ws_i32)
            .unwrap();
        assert_eq!(
            r_min.rescaled_range.exponent.value(),
            Err(FractalUndefined::ZeroVariation)
        );

        // Partial zero variation (`candidate == 2, usable == 1`) yields `ZeroVariation` with `support == 1`.
        let block_const = [0_i16, 0, 0, 0, 10, 10, 10, 10, 0, 0, 0, 0, 10, 10, 10, 10];
        let dfa_rs = FractalBuilder::<16, 2, i16>::new([4, 8])
            .unwrap()
            .detrended_fluctuation()
            .rescaled_range()
            .build()
            .unwrap();
        let mut dfa_rs_ws = FractalWorkspace::new();
        let dfa_rs_res = dfa_rs.evaluate(&block_const[..], &mut dfa_rs_ws).unwrap();
        assert_eq!(
            dfa_rs_res.dfa.exponent.value(),
            Err(FractalUndefined::ZeroVariation)
        );
        assert_eq!(dfa_rs_res.dfa.exponent.support, 1);
        assert_eq!(
            dfa_rs_res.rescaled_range.exponent.value(),
            Err(FractalUndefined::ZeroVariation)
        );
        assert_eq!(dfa_rs_res.rescaled_range.exponent.support, 1);

        let hig_pzv = FractalBuilder::<8, 2, i16>::new([1, 2])
            .unwrap()
            .higuchi()
            .build()
            .unwrap();
        let mut hig_pzv_ws = FractalWorkspace::new();
        let hig_pzv_res = hig_pzv
            .evaluate(&[0_i16, 10, 0, 10, 0, 10, 0, 10][..], &mut hig_pzv_ws)
            .unwrap();
        assert_eq!(
            hig_pzv_res.higuchi.dimension.value(),
            Err(FractalUndefined::ZeroVariation)
        );
        assert_eq!(hig_pzv_res.higuchi.dimension.support, 1);

        // Explicit Katz DegenerateRegression: `d = 1`, `L = 4`, `N - 1 = 4` -> denominator `0`.
        let katz_only = FractalBuilder::<8, 0, i16>::new([])
            .unwrap()
            .katz()
            .build()
            .unwrap();
        let mut kws = FractalWorkspace::new();
        let kres = katz_only
            .evaluate(&[0_i16, 1, 0, 1, 0][..], &mut kws)
            .unwrap();
        assert_eq!(
            kres.katz.dimension.value(),
            Err(FractalUndefined::DegenerateRegression)
        );
        assert_eq!(
            katz_only
                .evaluate(&[0_i16, 20_000, 0][..], &mut kws)
                .unwrap()
                .katz
                .dimension
                .value(),
            Err(FractalUndefined::DegenerateRegression)
        );
        // Near-limit Katz (D ~= 27_725.54) fits `I16F16`.
        let near_limit = katz_only
            .evaluate(&[0_i16, 20_000, 1][..], &mut kws)
            .unwrap();
        let expected_near = 1.0 / (40_000.0_f64 / 39_999.0).log2();
        assert_close_q16_tol(near_limit.katz.dimension, Ok(expected_near), 12_000.0);
        // `log2((N-1)*d / L) < 2^-32` truncates to a zero Q32 denominator.
        let katz_u32 = FractalBuilder::<8, 0, u32>::new([])
            .unwrap()
            .katz()
            .build()
            .unwrap();
        let unresolved = katz_u32
            .evaluate(&[0_u32, u32::MAX, 1][..], &mut FractalWorkspace::new())
            .unwrap()
            .katz;
        assert_eq!(
            unresolved.dimension.value(),
            Err(FractalUndefined::DimensionOutOfRange)
        );
        assert_eq!(unresolved.dimension.support, 2);
        assert_eq!(unresolved.path_length, 2 * u64::from(u32::MAX) - 1);
        assert_eq!(unresolved.maximum_displacement, u32::MAX);

        // A Katz dimension above `I16F16::MAX` leaves the other selected estimates as they are
        // without Katz.
        let full_16 = FractalBuilder::<16, 3, i16>::new([1, 4, 8])
            .unwrap()
            .detrended_fluctuation()
            .rescaled_range()
            .higuchi()
            .katz()
            .petrosian()
            .sample_entropy::<2>(5)
            .unwrap()
            .build()
            .unwrap();
        let without_katz_16 = FractalBuilder::<16, 3, i16>::new([1, 4, 8])
            .unwrap()
            .detrended_fluctuation()
            .rescaled_range()
            .higuchi()
            .petrosian()
            .sample_entropy::<2>(5)
            .unwrap()
            .build()
            .unwrap();
        // Five samples reach the division; sixteen also leave DFA, R/S, Higuchi, and Petrosian defined.
        let short = &[0_i16, 10_000, 0, 10_000, 1][..];
        let full_len = &[
            0_i16, 20_000, 0, 20_000, 0, 20_000, 0, 20_000, 0, 20_000, 0, 20_000, 0, 20_000, 0,
            19_999,
        ][..];
        for (window, expect_multiscale) in [(short, false), (full_len, true)] {
            let mut full_ws = FractalWorkspace::new();
            let mut rest_ws = FractalWorkspace::new();
            let full = full_16.evaluate(window, &mut full_ws).unwrap();
            let rest = without_katz_16.evaluate(window, &mut rest_ws).unwrap();
            assert_eq!(
                full.katz.dimension.value(),
                Err(FractalUndefined::DimensionOutOfRange)
            );
            if expect_multiscale {
                assert!(full.dfa.exponent.value().is_ok());
                assert!(full.rescaled_range.exponent.value().is_ok());
                assert!(full.higuchi.dimension.value().is_ok());
                assert!(full.petrosian.dimension.value().is_ok());
            }
            assert_eq!(full.dfa, rest.dfa);
            assert_eq!(full.rescaled_range, rest.rescaled_range);
            assert_eq!(full.higuchi, rest.higuchi);
            assert_eq!(full.petrosian, rest.petrosian);
            assert_eq!(full.sample_entropy, rest.sample_entropy);
        }
        let katz_u8 = FractalBuilder::<128, 0, u8>::new([])
            .unwrap()
            .katz()
            .build()
            .unwrap();
        let mut u8_osc = [0_u8; 128];
        for (i, slot) in u8_osc.iter_mut().enumerate() {
            *slot = if i % 2 == 1 { 255 } else { 0 };
        }
        u8_osc[127] = 254;
        assert_eq!(
            katz_u8
                .evaluate(&u8_osc[..], &mut FractalWorkspace::new())
                .unwrap()
                .katz
                .dimension
                .value(),
            Err(FractalUndefined::DimensionOutOfRange)
        );

        // Higuchi InsufficientScales when only 1 scale is `< len`.
        let hig_only = FractalBuilder::<8, 2, i16>::new([2, 4])
            .unwrap()
            .higuchi()
            .build()
            .unwrap();
        let mut hws = FractalWorkspace::new();
        let hres = hig_only.evaluate(&[0_i16, 10, 5][..], &mut hws).unwrap();
        assert_close_q16(
            hres.higuchi.dimension,
            oracle_higuchi(&[0, 10, 5], &[2, 4]).0,
        );
        assert_eq!(
            hres.higuchi.dimension.value(),
            Err(FractalUndefined::InsufficientScales)
        );

        let _ = DfaWorkspace::<8, 2>::default();
        let _ = HurstWorkspace::<2>::default();
        let _ = HiguchiWorkspace::<2>::default();
        let _ = SampleEntropyWorkspace::<8, i16>::default();
    }

    #[derive(Clone, Copy)]
    struct FailCount;

    c0nst::c0nst! {
        c0nst impl MatchCount for FailCount {
            const ZERO: Self = Self;
            fn add(self, _matched: bool) -> Option<Self> {
                None
            }
            fn get(self) -> u64 {
                0
            }
        }
    }

    #[derive(Clone, Copy)]
    struct FailOnFalseCount;

    c0nst::c0nst! {
        c0nst impl MatchCount for FailOnFalseCount {
            const ZERO: Self = Self;
            fn add(self, matched: bool) -> Option<Self> {
                if matched { Some(Self) } else { None }
            }
            fn get(self) -> u64 {
                0
            }
        }
    }

    #[test]
    fn sample_entropy_matches_oracle_across_embeddings_and_counter_tiers() {
        let mut rng = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let window_128: std::vec::Vec<i16> = (0..128)
            .map(|i| if i < 64 { -1000 } else { 1000 } + ((next() % 5) as i16 - 2))
            .collect();
        let raw_128: std::vec::Vec<i64> = window_128.iter().map(|&v| i64::from(v)).collect();

        macro_rules! check_m {
            ($($m:literal),+) => {$(
                let expected = oracle_sample_entropy(&raw_128, $m, 2);
                assert_eq!(
                    count_template_matches::<$m, BoundedCount, i16>(&window_128, 2),
                    Some(expected)
                );
                assert_eq!(
                    count_template_matches::<$m, CheckedCount, i16>(&window_128, 2),
                    Some(expected)
                );
            )+};
        }
        check_m!(1, 2, 3, 4, 5, 6, 7, 8);

        // Inclusive extreme tolerance and NoTemplateMatches / NoExtendedTemplateMatches.
        let alt = [i16::MIN, i16::MAX, i16::MIN, i16::MAX, i16::MIN];
        assert_eq!(
            count_template_matches::<1, BoundedCount, i16>(&alt, u32::from(u16::MAX)),
            Some((6, 6))
        );
        assert_eq!(
            count_template_matches::<1, BoundedCount, i16>(&alt, u32::from(u16::MAX - 1)),
            Some((2, 2))
        );
        let se_strict = FractalBuilder::<8, 0, i16>::new([])
            .unwrap()
            .sample_entropy::<1>(0)
            .unwrap()
            .build()
            .unwrap();
        let mut ws = FractalWorkspace::new();
        assert_eq!(
            se_strict
                .evaluate(&[0_i16, 1, 2, 3][..], &mut ws)
                .unwrap()
                .sample_entropy
                .entropy_nats
                .value(),
            Err(FractalUndefined::NoTemplateMatches)
        );
        assert_eq!(
            se_strict
                .evaluate(&[0_i16, 1, 0, 2][..], &mut ws)
                .unwrap()
                .sample_entropy
                .entropy_nats
                .value(),
            Err(FractalUndefined::NoExtendedTemplateMatches)
        );

        // Counter tier threshold (`choose_two(92_682) <= u32::MAX < choose_two(92_683)`).
        assert!(pairs_fit_u32(0));
        assert!(pairs_fit_u32(MAX_VALIDATED_FRACTAL_SAMPLES));
        assert!(pairs_fit_u32(92_682));
        assert!(!pairs_fit_u32(92_683));
        assert!(!pairs_fit_u32(usize::MAX));
        assert!(CheckedCount(u64::MAX).add(true).is_none());
        assert_eq!(
            CheckedCount(u64::MAX).add(false).map(MatchCount::get),
            Some(u64::MAX)
        );
        assert_eq!(
            count_template_matches::<1, FailCount, i16>(&[0, 0, 0], 0),
            None
        );
        assert_eq!(FailCount::ZERO.get(), 0);
        assert_eq!(
            count_template_matches::<1, FailOnFalseCount, i16>(&[0, 1, 0, 2], 0),
            None
        );
        assert_eq!(FailOnFalseCount::ZERO.get(), 0);
        assert_eq!(
            finish_sample_entropy_snapshot::<i16>(None, 2, 0),
            Err(Error::Overflow)
        );
        assert_eq!(
            finish_sample_entropy_snapshot::<i16>(Some((u64::from(u32::MAX) + 1, 1)), 2, 0),
            Err(Error::Overflow)
        );
        let slot = SampleEntropy::<2, i16> { tolerance: 2 };
        let mut wide = std::boxed::Box::new(SampleEntropyWorkspace::<92_683, i16>::new());
        let mut narrow = SampleEntropyWorkspace::<MAX_VALIDATED_FRACTAL_SAMPLES, i16>::new();
        assert_eq!(
            Slot::<92_683, 1, i16>::evaluate(
                &slot,
                window_128.as_slice(),
                window_128.len(),
                &[1],
                &mut wide,
                Internal::new()
            ),
            Slot::<MAX_VALIDATED_FRACTAL_SAMPLES, 1, i16>::evaluate(
                &slot,
                window_128.as_slice(),
                window_128.len(),
                &[1],
                &mut narrow,
                Internal::new()
            )
        );

        // Direct Slot error checks: undersized workspace and invalid embedding.
        let mut small = SampleEntropyWorkspace::<4, i16>::new();
        assert_eq!(
            Slot::<4, 1, i16>::evaluate(
                &slot,
                &[0_i16; 5][..],
                5,
                &[1],
                &mut small,
                Internal::new()
            ),
            Err(Error::CapacityExceeded)
        );
        let mut ws8 = SampleEntropyWorkspace::<8, i16>::new();
        assert_eq!(
            Slot::<8, 1, i16>::evaluate(
                &SampleEntropy::<0, i16> { tolerance: 0 },
                &[0_i16; 8][..],
                8,
                &[1],
                &mut ws8,
                Internal::new()
            )
            .unwrap()
            .entropy_nats
            .value(),
            Err(FractalUndefined::InsufficientSamples)
        );
        assert_eq!(
            Slot::<16, 1, i16>::evaluate(
                &SampleEntropy::<9, i16> { tolerance: 0 },
                &[0_i16; 16][..],
                16,
                &[1],
                &mut SampleEntropyWorkspace::<16, i16>::new(),
                Internal::new()
            )
            .unwrap()
            .entropy_nats
            .value(),
            Err(FractalUndefined::InsufficientSamples)
        );
    }

    struct FlakyView {
        len: usize,
        fail_at: usize,
        calls: Cell<usize>,
    }

    impl SampleView<i16> for FlakyView {
        fn len(&self) -> usize {
            self.len
        }
        fn sample(&self, index: usize) -> Option<i16> {
            let call = self.calls.get();
            self.calls.set(call + 1);
            (call != self.fail_at).then_some((index as i16) * 7 - 20)
        }
    }

    struct CountingView<'a> {
        data: &'a [i16],
        reads: Cell<usize>,
    }

    impl SampleView<i16> for CountingView<'_> {
        fn len(&self) -> usize {
            self.data.len()
        }
        fn sample(&self, index: usize) -> Option<i16> {
            self.reads.set(self.reads.get() + 1);
            self.data.get(index).copied()
        }
    }

    struct MutatingLenView {
        initial: usize,
        mutated: usize,
        mutate_on: usize,
        len_calls: Cell<usize>,
    }

    impl SampleView<i16> for MutatingLenView {
        fn len(&self) -> usize {
            let call = self.len_calls.get();
            self.len_calls.set(call + 1);
            if call == self.mutate_on {
                self.mutated
            } else {
                self.initial
            }
        }
        fn sample(&self, index: usize) -> Option<i16> {
            Some(((index * 11) % 29) as i16 - 10)
        }
    }

    #[test]
    fn fixed_point_helpers_and_view_violations_cover_all_boundaries() {
        // `rescaled_range_q16` shift and zero-root boundaries.
        assert_eq!(rescaled_range_q16(&[1, (1 << 96) - 1]), Ok(Some(0)));
        assert_eq!(rescaled_range_q16(&[1, 1 << 96]), Err(Error::Overflow));
        assert_eq!(
            rescaled_range_q16(&[(1 << 96) - 1, 1]),
            Ok(Some((1 << 112) - (1 << 16)))
        );
        assert_eq!(rescaled_range_q16(&[1 << 96, 1]), Err(Error::Overflow));
        assert_eq!(rescaled_range_q16(&[1, 0]), Ok(None));

        // `curve_length_q16` shift, zero-denominator, and rounding boundaries.
        assert_eq!(
            curve_length_q16(&[(1 << 112) - 1, 1, 1]),
            Ok(u128::MAX - u128::from(u16::MAX))
        );
        assert_eq!(curve_length_q16(&[1 << 112, 1, 1]), Err(Error::Overflow));
        assert_eq!(
            curve_length_q16(&[1 << 56, 1 << 56, 1]),
            Err(Error::Overflow)
        );
        assert_eq!(curve_length_q16(&[u128::MAX, 2, 1]), Err(Error::Overflow));
        assert_eq!(
            curve_length_q16(&[(1 << 112) - 1, 1, 1 << 17]),
            Err(Error::Overflow)
        );
        assert_eq!(curve_length_q16(&[1, 1, 0]), Err(Error::Overflow));
        assert_eq!(curve_length_q16(&[3, 127, 2]), Ok(381 << 15));

        // `log2_q32_ratio` degenerate and exact-power boundaries.
        assert_eq!(log2_q32_ratio(1, 0), 0);
        assert_eq!(log2_q32_ratio(5, 5), 0);
        assert_eq!(log2_q32_ratio(8, 2), 2 << 32);

        // `LogLogFit`: <2 points, duplicate x, 2^111-1 / 2^111 / -2^111, i32 overflow.
        assert_eq!(test_log_log_slope(&[(0, 0)]), Ok(None));
        assert_eq!(test_log_log_slope(&[(4, 1), (4, 9)]), Ok(None));
        let (dx, dy) = (
            7 * 223 * 321_679 * 26_295_457_i64,
            319_020_217 * 616_318_177_i64,
        );
        assert_eq!(i128::from(dx) * i128::from(dy), (1 << 111) - 1);
        let shifted = i128::from(dy) << 16;
        let nearest =
            shifted / i128::from(dx) + i128::from(2 * (shifted % i128::from(dx)) >= i128::from(dx));
        assert_eq!(
            test_log_log_slope(&[(0, 0), (dx, dy)]),
            Ok(Some(i32::try_from(nearest).unwrap()))
        );
        assert_eq!(
            test_log_log_slope(&[(0, 0), (1 << 55, 1 << 56)]),
            Err(Error::Overflow)
        );
        assert_eq!(
            test_log_log_slope(&[(0, 0), (1 << 55, -(1 << 56))]),
            Ok(Some(-(2 << 16)))
        );
        assert_eq!(
            test_log_log_slope(&[(0, 0), (1, i64::MAX)]),
            Err(Error::Overflow)
        );

        // `divide_q16_estimate` and `finish_multiscale_estimate` degenerate/overflow branches.
        assert_eq!(
            divide_q16_estimate(i64::MAX, 1, 1).value(),
            Err(FractalUndefined::DimensionOutOfRange)
        );
        assert_eq!(
            divide_q16_estimate(1, 0, 2).value(),
            Err(FractalUndefined::DegenerateRegression)
        );
        assert_eq!(
            finish_multiscale_estimate(2, 2, None).value(),
            Err(FractalUndefined::DegenerateRegression)
        );

        // Undersized DFA workspace and duplicate scales passed directly to multiscale slots.
        let signal: std::vec::Vec<i16> = (0..16).map(|i| ((i * 13) % 17) as i16).collect();
        let mut small_dfa = DfaWorkspace::<4, 2>::new();
        assert_eq!(
            DetrendedFluctuation.evaluate(
                signal.as_slice(),
                signal.len(),
                &[4, 8],
                &mut small_dfa,
                Internal::new()
            ),
            Err(Error::CapacityExceeded)
        );
        let mut dfa_ws = DfaWorkspace::<16, 2>::new();
        assert_eq!(
            DetrendedFluctuation
                .evaluate(
                    signal.as_slice(),
                    signal.len(),
                    &[4, 4],
                    &mut dfa_ws,
                    Internal::new()
                )
                .unwrap()
                .exponent
                .value(),
            Err(FractalUndefined::DegenerateRegression)
        );

        // Exact `requirements(len).sample_reads` match actual reads on short and full windows.
        let full32 = FractalBuilder::<32, 4, i16>::new([1, 4, 8, 16])
            .unwrap()
            .detrended_fluctuation()
            .rescaled_range()
            .higuchi()
            .katz()
            .petrosian()
            .sample_entropy::<2>(5)
            .unwrap()
            .build()
            .unwrap();
        let data32: std::vec::Vec<i16> = (0..32).map(|i| ((i * 17 + 3) % 23) as i16 - 11).collect();
        let mut ws32 = FractalWorkspace::new();
        for len in [1_usize, 2, 3, 4, 7, 8, 16, 32] {
            let req = full32.requirements(len).unwrap();
            let view = CountingView {
                data: &data32[..len],
                reads: Cell::new(0),
            };
            let _ = full32.evaluate(&view, &mut ws32).unwrap();
            assert_eq!(view.reads.get(), req.sample_reads, "len={len}");
        }

        // Mutating `SampleView::len()` (upward to `usize::MAX` or downward) fails cleanly in every slot.
        let full = FractalBuilder::<16, 3, i16>::new([1, 4, 8])
            .unwrap()
            .detrended_fluctuation()
            .rescaled_range()
            .higuchi()
            .katz()
            .petrosian()
            .sample_entropy::<2>(5)
            .unwrap()
            .build()
            .unwrap();
        let mut ws = FractalWorkspace::new();
        for (mutate_on, mutated) in [
            (1_usize, usize::MAX),
            (2, 1),
            (3, usize::MAX),
            (4, 1000),
            (5, 1000),
            (6, usize::MAX),
        ] {
            let bad = MutatingLenView {
                initial: 16,
                mutated,
                mutate_on,
                len_calls: Cell::new(0),
            };
            assert_eq!(
                full.evaluate(&bad, &mut ws),
                Err(Error::ViewContractViolation)
            );
        }

        // ViewContractViolation in every selected slot (Katz, Petrosian, DFA, Hurst, Higuchi, SampleEntropy).
        let total_reads = full.requirements(16).unwrap().sample_reads;
        for fail_at in [0_usize, 1, 16, 17, 32, 49, 66, 70, 130, total_reads - 1] {
            let flaky = FlakyView {
                len: 16,
                fail_at,
                calls: Cell::new(0),
            };
            assert_eq!(
                full.evaluate(&flaky, &mut ws),
                Err(Error::ViewContractViolation)
            );
        }
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_fractal_profile_is_const_evaluable_on_nightly() {
        type FullResult = FractalResult<
            DfaSnapshot,
            HurstSnapshot,
            HiguchiSnapshot,
            KatzSnapshot,
            PetrosianSnapshot,
            SampleEntropySnapshot<i16>,
        >;
        const SAMPLES: [i16; 16] = [1, 4, 2, 7, 3, 9, 5, 11, 4, 8, 6, 12, 5, 10, 7, 13];
        const RESULT: (FullResult, usize, Option<u32>) = {
            let profile = match FractalBuilder::<16, 3, i16>::new([1, 4, 8]) {
                Ok(b) => b,
                Err(_) => panic!(),
            };
            let profile = match profile
                .detrended_fluctuation()
                .rescaled_range()
                .higuchi()
                .katz()
                .petrosian()
                .sample_entropy::<2>(3)
            {
                Ok(b) => b,
                Err(_) => panic!(),
            };
            let profile = match profile.build() {
                Ok(p) => p,
                Err(_) => panic!(),
            };
            let desc = profile.descriptor();
            let req = match profile.requirements(16) {
                Ok(r) => r,
                Err(_) => panic!(),
            };
            let mut ws = FractalWorkspace::new();
            let out = match profile.evaluate(SAMPLES.as_slice(), &mut ws) {
                Ok(o) => o,
                Err(_) => panic!(),
            };
            (out, req.sample_reads, desc.sample_entropy_tolerance)
        };

        let profile = FractalBuilder::<16, 3, i16>::new([1, 4, 8])
            .unwrap()
            .detrended_fluctuation()
            .rescaled_range()
            .higuchi()
            .katz()
            .petrosian()
            .sample_entropy::<2>(3)
            .unwrap()
            .build()
            .unwrap();
        let mut ws = FractalWorkspace::new();
        assert_eq!(profile.evaluate(&SAMPLES[..], &mut ws).unwrap(), RESULT.0);
        assert_eq!(profile.requirements(16).unwrap().sample_reads, RESULT.1);
        assert_eq!(profile.descriptor().sample_entropy_tolerance, RESULT.2);
    }
}
