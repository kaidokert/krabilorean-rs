//! Bounded retained-window Gaussian-MI, delay-embedding, and fluctuation-crossover analysis.
//!
//! Sample-reading profiles take raw integer bits `S: PersonalityWord` last (plus [`WindowWord`]
//! on [`GaussianMiProfile`]); [`FluctuationCrossoverProfile`] reduces scale points directly.

use core::marker::PhantomData;
use core::mem::size_of;
use core::num::{NonZeroU8, NonZeroU32, NonZeroU64, NonZeroU128, NonZeroUsize};

use const_fixed::types::{I16F16, U16F16};
use const_num_traits::Positive;

use crate::arithmetic::{
    UnsignedRatio, divide_nearest_i128_to_i64, divide_u128, isqrt, log2_q16_u128, shl_exact_i128,
    shl_exact_u128,
};
use crate::feature_bank::periodicity::{
    BlockPeriodicityEvaluation, BoundedPeriodicityEvaluation, LimbPeriodicityEvaluation,
    evaluate_block_scaled_with_artifact, evaluate_bounded_with_artifact,
    evaluate_limb_with_artifact, work as periodicity_work,
};
use crate::metadata::{
    DYNAMICS_EMBEDDING_DISTANCES, DYNAMICS_EMBEDDING_EXPONENTIAL_SHAPE,
    DYNAMICS_FLUCTUATION_CROSSOVER, DYNAMICS_GAUSSIAN_MI_CURVE, DYNAMICS_GAUSSIAN_MI_TIMESCALE,
    DelayEmbeddingProfileDescriptor, FluctuationArtifactKind,
    FluctuationCrossoverProfileDescriptor, GaussianMiProfileDescriptor,
};
use crate::personality::{
    BinaryErrorBound32, BinaryShiftRounding, BlockCenteredArtifact32, BlockCenteredWindow32,
    BlockPrecisionPolicy, BlockScalePlan, BlockScaled32, BlockVariance32,
    BoundedCenteredArtifact64, BoundedCenteredWindow64, BoundedExact64, BoundedExact64Plan,
    BoundedVariance64, DoubleWord32, LimbCenteredArtifact32, LimbCenteredWindow32, LimbExact32,
    LimbVariance32, NearestTiesAway, PersonalityWord, WideExact, block_centered_window_with_plan,
    block_centered_window_with_precision, bounded_centered_window_with_plan, limb_centered_window,
    personality_envelope_32,
};
use crate::sample::WindowWord;
use crate::sealed::{CenteredEnergy, Internal, SampleWord as SealedSampleWord, WindowLane};
use crate::view::SampleView;
use crate::windowed::fractal::{DfaScalePoint, HurstScalePoint};
use crate::{Error, Quality};

/// Largest retained window covered by the validated dynamics headroom proofs.
pub const MAX_VALIDATED_DYNAMICS_SAMPLES: usize = 128;

// Lags and embedding delays stay in `1..=127` (`NonZeroU8`), and `MAX_LEN <= 2^7`.
const _: () = assert!(MAX_VALIDATED_DYNAMICS_SAMPLES <= 1 << 7);

/// Returns whether `0 < LAGS < MAX_LEN <= MAX_VALIDATED_DYNAMICS_SAMPLES`.
pub const fn capacities_are_valid<const MAX_LEN: usize, const LAGS: usize>() -> bool {
    MAX_LEN > 0 && MAX_LEN <= MAX_VALIDATED_DYNAMICS_SAMPLES && LAGS > 0 && LAGS < MAX_LEN
}

/// Reason a requested dynamical reduction is undefined.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DynamicsUndefined {
    /// The sample view has too few samples for the requested reduction.
    InsufficientSamples,
    /// The centered window has zero energy.
    ZeroVariance,
    /// The selected lag has unit-magnitude correlation and infinite Gaussian mutual information.
    PerfectDependence,
    /// Every successive delay-embedding point is identical.
    ZeroPath,
    /// Fewer than four usable scale points remain for a two-segment fit.
    InsufficientScales,
    /// Global fit or every candidate split has a segment with no abscissa variation.
    DegenerateRegression,
    /// Global Q16 linear fit has zero residual or no split improves on it.
    NoCrossoverEvidence,
}

/// One positive-lag Gaussian mutual-information point.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GaussianMiPoint {
    /// Positive sample lag.
    pub lag: NonZeroU8,
    /// Approximate Gaussian mutual information in base-2 bits, or why it is undefined.
    pub value: Result<U16F16, DynamicsUndefined>,
}

const _: () = assert!(size_of::<Option<GaussianMiPoint>>() == size_of::<GaussianMiPoint>());

const EMPTY_GAUSSIAN_MI_POINT: GaussianMiPoint = GaussianMiPoint {
    lag: NonZeroU8::MIN,
    value: Err(DynamicsUndefined::InsufficientSamples),
};

/// Caller-owned centered values and Gaussian-MI curve storage for the exact personality.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GaussianMiWorkspace<const MAX_LEN: usize, const LAGS: usize, S: WindowWord> {
    centered: [S::Centered; MAX_LEN],
    points: [GaussianMiPoint; LAGS],
}

impl<const MAX_LEN: usize, const LAGS: usize, S: WindowWord> GaussianMiWorkspace<MAX_LEN, LAGS, S> {
    /// Creates empty reusable storage.
    pub const fn new() -> Self {
        Self {
            centered: [<S::Centered as WindowLane>::ZERO; MAX_LEN],
            points: [EMPTY_GAUSSIAN_MI_POINT; LAGS],
        }
    }
}

impl<const MAX_LEN: usize, const LAGS: usize, S: WindowWord> Default
    for GaussianMiWorkspace<MAX_LEN, LAGS, S>
{
    fn default() -> Self {
        Self::new()
    }
}

/// Caller-owned Gaussian-MI curve storage for shared-artifact personalities.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BlockGaussianMiWorkspace<const LAGS: usize> {
    points: [GaussianMiPoint; LAGS],
}

impl<const LAGS: usize> BlockGaussianMiWorkspace<LAGS> {
    /// Creates empty reusable storage.
    pub const fn new() -> Self {
        Self {
            points: [EMPTY_GAUSSIAN_MI_POINT; LAGS],
        }
    }
}

impl<const LAGS: usize> Default for BlockGaussianMiWorkspace<LAGS> {
    fn default() -> Self {
        Self::new()
    }
}

/// Borrowed Gaussian-MI curve and its first strict interior local minimum.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GaussianMiSnapshot<'a> {
    /// Consecutive positive-lag points starting at lag one.
    pub points: &'a [GaussianMiPoint],
    /// Lowest lag whose finite value is strictly below both finite neighbors.
    pub first_local_minimum: Option<NonZeroU8>,
    /// Aggregate fixed-point quality.
    pub quality: Quality,
}

const _: () = assert!(
    size_of::<Result<GaussianMiSnapshot<'static>, Error>>()
        == size_of::<GaussianMiSnapshot<'static>>()
);

/// Maximum work and concrete layout for one Gaussian-MI evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GaussianMiRequirements {
    /// Evaluated sample count.
    pub samples: usize,
    /// Positive lags evaluated.
    pub evaluated_lags: usize,
    /// Maximum sample-view reads.
    pub sample_reads: usize,
    /// Centered lag products.
    pub centered_products: usize,
    /// Maximum fixed-point logarithm refinement steps.
    pub logarithm_refinement_steps: usize,
    /// Concrete caller workspace bytes.
    pub workspace_bytes: usize,
    /// Borrowed result-handle bytes.
    pub result_bytes: usize,
}

/// Exact-centered Gaussian automutual-information profile over `S` samples.
///
/// ```
/// use krabilorean::windowed::dynamics::{GaussianMiProfile, GaussianMiWorkspace};
/// let profile = GaussianMiProfile::<8, 2, i32>::new();
/// let mut workspace = GaussianMiWorkspace::new();
/// let samples = [i32::MIN, i32::MAX, i32::MIN, i32::MAX];
/// let curve = profile.evaluate(&samples[..], &mut workspace).unwrap();
/// assert_eq!(curve.points.len(), 2);
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GaussianMiProfile<const MAX_LEN: usize, const LAGS: usize, S> {
    word: PhantomData<fn() -> S>,
}

impl<const MAX_LEN: usize, const LAGS: usize, S: PersonalityWord + WindowWord> Default
    for GaussianMiProfile<MAX_LEN, LAGS, S>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_LEN: usize, const LAGS: usize, S: PersonalityWord + WindowWord>
    GaussianMiProfile<MAX_LEN, LAGS, S>
{
    /// Constructs a profile after validating `0 < LAGS < MAX_LEN <= MAX_VALIDATED_DYNAMICS_SAMPLES`.
    pub const fn new() -> Self {
        const {
            assert!(
                capacities_are_valid::<MAX_LEN, LAGS>(),
                "GaussianMiProfile needs 0 < LAGS < MAX_LEN <= MAX_VALIDATED_DYNAMICS_SAMPLES"
            )
        };
        Self { word: PhantomData }
    }

    /// Returns the static semantic and arithmetic contract.
    pub const fn descriptor(&self) -> GaussianMiProfileDescriptor {
        GaussianMiProfileDescriptor {
            maximum_samples: MAX_LEN,
            positive_lags: LAGS,
            arithmetic: WideExact::descriptor(),
            block_scale: None,
            curve: DYNAMICS_GAUSSIAN_MI_CURVE,
            timescale: DYNAMICS_GAUSSIAN_MI_TIMESCALE,
        }
    }

    /// Returns maximum work and layout for `samples`, or an error if empty or above `MAX_LEN`.
    pub const fn requirements(&self, samples: usize) -> Result<GaussianMiRequirements, Error> {
        gaussian_requirements::<MAX_LEN, LAGS>(
            samples,
            false,
            size_of::<GaussianMiWorkspace<MAX_LEN, LAGS, S>>(),
            size_of::<GaussianMiSnapshot<'static>>(),
        )
    }
}

c0nst::c0nst! {
    impl<const MAX_LEN: usize, const LAGS: usize, S: PersonalityWord + WindowWord>
        GaussianMiProfile<MAX_LEN, LAGS, S>
    {
        /// Evaluates the exact-centered Gaussian-MI curve transactionally into `workspace`.
        #[inline(never)]
        pub c0nst fn evaluate<'a, V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            workspace: &'a mut GaussianMiWorkspace<MAX_LEN, LAGS, S>,
        ) -> Result<GaussianMiSnapshot<'a>, Error>
        where
            S: [c0nst] PersonalityWord + [c0nst] WindowWord,
            S::Centered: [c0nst] WindowLane,
        {
            let requirements = const_try!(self.requirements(samples.len()));
            let len = samples.len();
            // `len <= 128` and `|sample| <= 2^32`, so `|sum| <= 2^39` fits `i64`.
            let mut sum = 0_i64;
            let mut index = 0_usize;
            while index < len {
                let sample = const_try!(load(samples, index));
                sum += sample.to_i64();
                index += 1;
            }

            let mut centered = [<S::Centered as WindowLane>::ZERO; MAX_LEN];
            let mut energy = <S::Centered as WindowLane>::ZERO_UNSIGNED;
            let (centered_used, _) = centered.split_at_mut(len);
            let mut centered_rest = centered_used;
            let mut index = 0_usize;
            while let [slot, tail @ ..] = centered_rest {
                let sample = const_try!(load(samples, index));
                let value = <S::Centered as WindowLane>::centered_sample(
                    len as u32,
                    sample.to_i64(),
                    sum,
                    Internal::new(),
                );
                *slot = value;
                energy = <S::Centered as WindowLane>::wrapping_add_unsigned(energy, value.square());
                centered_rest = tail;
                index += 1;
            }

            let mut points = [EMPTY_GAUSSIAN_MI_POINT; LAGS];
            let (points_used, _) = points.split_at_mut(requirements.evaluated_lags);
            let zero_energy = <S::Centered as WindowLane>::is_zero_unsigned(energy);
            let mut points_rest = points_used;
            let mut offset = 0_usize;
            while let [slot, tail @ ..] = points_rest {
                let lag = lag_u8(offset + 1);
                *slot = if zero_energy {
                    GaussianMiPoint {
                        lag,
                        value: Err(DynamicsUndefined::ZeroVariance),
                    }
                } else {
                    let correlation_q30 = const_try!(<S::Centered as WindowLane>::correlation(
                        &centered,
                        len,
                        offset + 1,
                        CenteredEnergy::new(energy),
                    ));
                    const_try!(gaussian_mi_point(lag, correlation_q30))
                };
                points_rest = tail;
                offset += 1;
            }

            workspace.centered = centered;
            workspace.points = points;
            let (initialized, _) = workspace.points.split_at(requirements.evaluated_lags);
            Ok(GaussianMiSnapshot {
                points: initialized,
                first_local_minimum: gaussian_first_local_minimum(initialized),
                quality: Quality::Approximate,
            })
        }
    }
}

/// Block-scaled Gaussian-MI result plus its reusable centered artifact and error envelope.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockGaussianMiEvaluation<'a, const SIGNIFICAND_BITS: u32, R> {
    /// Gaussian-MI curve for the rounded centered signal.
    pub curve: GaussianMiSnapshot<'a>,
    /// Reusable centered block artifact.
    pub centered: BlockCenteredArtifact32<SIGNIFICAND_BITS, R>,
    /// Largest unnormalized lag-product error bound encountered.
    pub maximum_product_error: BinaryErrorBound32,
}

const _: () = assert!(
    size_of::<Result<BlockGaussianMiEvaluation<'static, 12, NearestTiesAway>, Error>>()
        == size_of::<BlockGaussianMiEvaluation<'static, 12, NearestTiesAway>>()
);

/// Caller-enveloped 32-bit block-scaled Gaussian-MI profile over `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockGaussianMiProfile<
    const MAX_LEN: usize,
    const LAGS: usize,
    const SIGNIFICAND_BITS: u32,
    R,
    S,
> {
    maximum_sample_magnitude: u32,
    plan: BlockScalePlan<SIGNIFICAND_BITS>,
    rounding: PhantomData<fn() -> R>,
    word: PhantomData<fn() -> S>,
}

impl<
    const MAX_LEN: usize,
    const LAGS: usize,
    const SIGNIFICAND_BITS: u32,
    R: BinaryShiftRounding,
    S: PersonalityWord,
> BlockGaussianMiProfile<MAX_LEN, LAGS, SIGNIFICAND_BITS, R, S>
{
    /// Constructs a block-scaled profile under a declared absolute sample envelope.
    pub const fn new(maximum_sample_magnitude: u32) -> Result<Self, Error> {
        Self::new_with_precision(
            maximum_sample_magnitude,
            BlockPrecisionPolicy::unrestricted(),
        )
    }

    /// Constructs a fixed-scale profile subject to `precision`.
    pub const fn new_with_precision(
        maximum_sample_magnitude: u32,
        precision: BlockPrecisionPolicy,
    ) -> Result<Self, Error> {
        if !capacities_are_valid::<MAX_LEN, LAGS>()
            || !personality_envelope_32::<S>(MAX_LEN as u32, maximum_sample_magnitude)
        {
            return Err(Error::InvalidConfiguration);
        }
        // `personality_envelope_32` proves `MAX_LEN * maximum_sample_magnitude <= i32::MAX`.
        let samples = MAX_LEN as u32;
        let centered_magnitude = samples * maximum_sample_magnitude * 2;
        let plan = const_try!(BlockScalePlan::new_with_precision(
            centered_magnitude,
            samples,
            precision,
        ));
        Ok(Self {
            maximum_sample_magnitude,
            plan,
            rounding: PhantomData,
            word: PhantomData,
        })
    }

    /// Returns the admitted absolute sample envelope.
    pub const fn maximum_sample_magnitude(&self) -> u32 {
        self.maximum_sample_magnitude
    }

    /// Returns the fixed scale and headroom proof used for every admitted window.
    pub const fn scale_plan(&self) -> BlockScalePlan<SIGNIFICAND_BITS> {
        self.plan
    }

    /// Returns the static semantic and arithmetic contract.
    pub const fn descriptor(&self) -> GaussianMiProfileDescriptor {
        GaussianMiProfileDescriptor {
            maximum_samples: MAX_LEN,
            positive_lags: LAGS,
            arithmetic: BlockScaled32::<SIGNIFICAND_BITS, R>::descriptor(),
            block_scale: Some(self.plan.descriptor::<R>()),
            curve: DYNAMICS_GAUSSIAN_MI_CURVE,
            timescale: DYNAMICS_GAUSSIAN_MI_TIMESCALE,
        }
    }

    /// Returns maximum work and layout for `samples`, or an error if empty or above `MAX_LEN`.
    pub const fn requirements(&self, samples: usize) -> Result<GaussianMiRequirements, Error> {
        gaussian_requirements::<MAX_LEN, LAGS>(
            samples,
            true,
            size_of::<BlockGaussianMiWorkspace<LAGS>>(),
            size_of::<BlockGaussianMiEvaluation<'static, SIGNIFICAND_BITS, R>>(),
        )
    }
}

c0nst::c0nst! {
    impl<
        const MAX_LEN: usize,
        const LAGS: usize,
        const SIGNIFICAND_BITS: u32,
        R: BinaryShiftRounding,
        S: PersonalityWord,
    > BlockGaussianMiProfile<MAX_LEN, LAGS, SIGNIFICAND_BITS, R, S>
    {
        /// Evaluates block-scaled Gaussian MI transactionally into `workspace`.
        #[inline(never)]
        pub c0nst fn evaluate<'a, V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            workspace: &'a mut BlockGaussianMiWorkspace<LAGS>,
        ) -> Result<BlockGaussianMiEvaluation<'a, SIGNIFICAND_BITS, R>, Error>
        where
            R: [c0nst] BinaryShiftRounding,
            S: [c0nst] PersonalityWord,
        {
            let requirements = const_try!(self.requirements(samples.len()));
            let window = const_try!(block_centered_window_with_plan::<SIGNIFICAND_BITS, R, S, V>(
                samples,
                self.maximum_sample_magnitude,
                self.plan,
            ));
            self.evaluate_with_artifact(window, workspace, requirements.evaluated_lags)
        }

        /// Evaluates Gaussian MI reusing a `window` matching this profile's `scale_plan()`.
        ///
        /// Raw sample admission is enforced when `window` is constructed. Leaves `workspace`
        /// unchanged on every error.
        pub c0nst fn evaluate_with_artifact<'a, V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            window: BlockCenteredWindow32<'_, SIGNIFICAND_BITS, R, V, S>,
            workspace: &'a mut BlockGaussianMiWorkspace<LAGS>,
            evaluated_lags: usize,
        ) -> Result<BlockGaussianMiEvaluation<'a, SIGNIFICAND_BITS, R>, Error>
        where
            R: [c0nst] BinaryShiftRounding,
            S: [c0nst] PersonalityWord,
        {
            if !same_block_plan(window.artifact().plan(), self.plan) {
                return Err(Error::InvalidConfiguration);
            }
            evaluate_block_gaussian_with_artifact(window, workspace, evaluated_lags)
        }
    }
}

const fn same_block_plan<const SIGNIFICAND_BITS: u32>(
    left: BlockScalePlan<SIGNIFICAND_BITS>,
    right: BlockScalePlan<SIGNIFICAND_BITS>,
) -> bool {
    left.maximum_magnitude() == right.maximum_magnitude()
        && left.maximum_terms() == right.maximum_terms()
        && left.binary_shift().get() == right.binary_shift().get()
        && left.maximum_rounded_magnitude() == right.maximum_rounded_magnitude()
}

c0nst::c0nst! {
    c0nst fn evaluate_block_gaussian_with_artifact<
        'a,
        S: [c0nst] PersonalityWord,
        V: [c0nst] SampleView<S> + ?Sized,
        const LAGS: usize,
        const SIGNIFICAND_BITS: u32,
        R: [c0nst] BinaryShiftRounding,
    >(
        window: BlockCenteredWindow32<'_, SIGNIFICAND_BITS, R, V, S>,
        workspace: &'a mut BlockGaussianMiWorkspace<LAGS>,
        evaluated_lags: usize,
    ) -> Result<BlockGaussianMiEvaluation<'a, SIGNIFICAND_BITS, R>, Error> {
        let mut points = [EMPTY_GAUSSIAN_MI_POINT; LAGS];
        let Some((points_used, _)) = points.split_at_mut_checked(evaluated_lags) else {
            return Err(Error::InvalidConfiguration);
        };
        let centered = window.artifact();
        if centered.energy().significand == 0 && centered.energy().quality.is_approximate() {
            return Err(Error::PrecisionBudgetExceeded);
        }
        let mut maximum_product_error = BinaryErrorBound32 {
            numerator: 0,
            binary_exponent: centered.energy().absolute_error.binary_exponent,
        };
        let mut points_rest = points_used;
        let mut offset = 0_usize;
        while let [slot, tail @ ..] = points_rest {
            let lag = lag_u8(offset + 1);
            let correlation = const_try!(window.correlation(lag_u32(lag)));
            if correlation.centered_product.absolute_error.numerator
                > maximum_product_error.numerator
            {
                maximum_product_error = correlation.centered_product.absolute_error;
            }
            *slot = match correlation.correlation_q30 {
                Some(value) => const_try!(gaussian_mi_point(lag, value)),
                None => GaussianMiPoint {
                    lag,
                    value: Err(DynamicsUndefined::ZeroVariance),
                },
            };
            points_rest = tail;
            offset += 1;
        }
        workspace.points = points;
        let (initialized, _) = workspace.points.split_at(evaluated_lags);
        Ok(BlockGaussianMiEvaluation {
            curve: GaussianMiSnapshot {
                points: initialized,
                first_local_minimum: gaussian_first_local_minimum(initialized),
                quality: centered.energy().quality.combine(Quality::Approximate),
            },
            centered,
            maximum_product_error,
        })
    }
}

/// One shared-artifact block-scaled retained-capture evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockRetainedCaptureEvaluation<'a, const SIGNIFICAND_BITS: u32, R> {
    /// Exact mean and block-scaled centered population variance.
    pub variance: BlockVariance32,
    /// Periodicity features and their maximum lag-product error.
    pub periodicity: BlockPeriodicityEvaluation<SIGNIFICAND_BITS, R>,
    /// Gaussian-MI curve, timescale, and maximum lag-product error.
    pub gaussian_mi: BlockGaussianMiEvaluation<'a, SIGNIFICAND_BITS, R>,
}

const _: () = assert!(
    size_of::<Result<BlockRetainedCaptureEvaluation<'static, 10, NearestTiesAway>, Error>>()
        == size_of::<BlockRetainedCaptureEvaluation<'static, 10, NearestTiesAway>>()
);

/// Maximum work and layout for a shared-artifact retained-capture profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockRetainedCaptureRequirements {
    /// Evaluated sample count.
    pub samples: usize,
    /// Maximum view reads, including a possible periodicity harmonic revisit.
    pub maximum_sample_reads: usize,
    /// Centered products across energy, Gaussian lags, periodicity lags, and harmonic revisit.
    pub maximum_centered_products: usize,
    /// Fixed caller workspace bytes.
    pub workspace_bytes: usize,
    /// Returned borrowed-handle bytes.
    pub result_bytes: usize,
}

/// Fixed-scale 32-bit profile sharing one artifact across variance, periodicity, and Gaussian MI.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockRetainedCaptureProfile<
    const MAX_LEN: usize,
    const LAGS: usize,
    const MIN_PERIOD: usize,
    const MAX_PERIOD: usize,
    const SIGNIFICAND_BITS: u32,
    R,
    S,
> {
    gaussian: BlockGaussianMiProfile<MAX_LEN, LAGS, SIGNIFICAND_BITS, R, S>,
}

impl<
    const MAX_LEN: usize,
    const LAGS: usize,
    const MIN_PERIOD: usize,
    const MAX_PERIOD: usize,
    const SIGNIFICAND_BITS: u32,
    R: BinaryShiftRounding,
    S: PersonalityWord,
> BlockRetainedCaptureProfile<MAX_LEN, LAGS, MIN_PERIOD, MAX_PERIOD, SIGNIFICAND_BITS, R, S>
{
    /// Constructs a fixed-scale retained-capture profile under `maximum_sample_magnitude` and `precision`.
    pub const fn new(
        maximum_sample_magnitude: u32,
        precision: BlockPrecisionPolicy,
    ) -> Result<Self, Error> {
        if MIN_PERIOD == 0 || MIN_PERIOD > MAX_PERIOD {
            return Err(Error::InvalidConfiguration);
        }
        let gaussian = const_try!(BlockGaussianMiProfile::new_with_precision(
            maximum_sample_magnitude,
            precision,
        ));
        Ok(Self { gaussian })
    }

    /// Returns the fixed common-scale proof shared by all reductions.
    pub const fn scale_plan(&self) -> BlockScalePlan<SIGNIFICAND_BITS> {
        self.gaussian.scale_plan()
    }

    /// Returns the Gaussian sub-profile semantic contract.
    pub const fn gaussian_descriptor(&self) -> GaussianMiProfileDescriptor {
        self.gaussian.descriptor()
    }

    /// Returns maximum work and concrete layout for one runtime view length.
    pub const fn requirements(
        &self,
        samples: usize,
    ) -> Result<BlockRetainedCaptureRequirements, Error> {
        retained_capture_requirements::<MAX_LEN, LAGS, MIN_PERIOD, MAX_PERIOD>(
            samples,
            size_of::<BlockRetainedCaptureEvaluation<'static, SIGNIFICAND_BITS, R>>(),
        )
    }
}

c0nst::c0nst! {
    impl<
        const MAX_LEN: usize,
        const LAGS: usize,
        const MIN_PERIOD: usize,
        const MAX_PERIOD: usize,
        const SIGNIFICAND_BITS: u32,
        R: BinaryShiftRounding,
        S: PersonalityWord,
    > BlockRetainedCaptureProfile<MAX_LEN, LAGS, MIN_PERIOD, MAX_PERIOD, SIGNIFICAND_BITS, R, S>
    {
        /// Evaluates variance, periodicity, and Gaussian MI transactionally from one fixed-scale artifact.
        #[inline(never)]
        pub c0nst fn evaluate<'a, V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            workspace: &'a mut BlockGaussianMiWorkspace<LAGS>,
        ) -> Result<BlockRetainedCaptureEvaluation<'a, SIGNIFICAND_BITS, R>, Error>
        where
            R: [c0nst] BinaryShiftRounding,
            S: [c0nst] PersonalityWord,
        {
            let requirements = const_try!(self.requirements(samples.len()));
            let window = const_try!(block_centered_window_with_plan::<SIGNIFICAND_BITS, R, S, V>(
                samples,
                self.gaussian.maximum_sample_magnitude(),
                self.gaussian.scale_plan(),
            ));
            let variance = const_try!(window.variance());
            let periodicity = const_try!(evaluate_block_scaled_with_artifact::<
                MIN_PERIOD,
                MAX_PERIOD,
                SIGNIFICAND_BITS,
                R,
                S,
                V,
            >(window));
            let gaussian_mi = const_try!(self.gaussian.evaluate_with_artifact(
                window,
                workspace,
                min_usize(requirements.samples - 1, LAGS),
            ));
            Ok(BlockRetainedCaptureEvaluation {
                variance,
                periodicity,
                gaussian_mi,
            })
        }
    }
}

/// Retained-capture profile that plans block scale per window from observed centered extrema.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObservedBlockRetainedCaptureProfile<
    const MAX_LEN: usize,
    const LAGS: usize,
    const MIN_PERIOD: usize,
    const MAX_PERIOD: usize,
    const SIGNIFICAND_BITS: u32,
    R,
    S,
> {
    maximum_sample_magnitude: u32,
    precision: BlockPrecisionPolicy,
    rounding: PhantomData<fn() -> R>,
    word: PhantomData<fn() -> S>,
}

impl<
    const MAX_LEN: usize,
    const LAGS: usize,
    const MIN_PERIOD: usize,
    const MAX_PERIOD: usize,
    const SIGNIFICAND_BITS: u32,
    R: BinaryShiftRounding,
    S: PersonalityWord,
>
    ObservedBlockRetainedCaptureProfile<
        MAX_LEN,
        LAGS,
        MIN_PERIOD,
        MAX_PERIOD,
        SIGNIFICAND_BITS,
        R,
        S,
    >
{
    /// Constructs an observed-window block profile under `maximum_sample_magnitude` and `precision`.
    pub const fn new(
        maximum_sample_magnitude: u32,
        precision: BlockPrecisionPolicy,
    ) -> Result<Self, Error> {
        if !capacities_are_valid::<MAX_LEN, LAGS>()
            || MIN_PERIOD == 0
            || MIN_PERIOD > MAX_PERIOD
            || SIGNIFICAND_BITS < 2
            || SIGNIFICAND_BITS > 16
            || !personality_envelope_32::<S>(MAX_LEN as u32, maximum_sample_magnitude)
        {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            maximum_sample_magnitude,
            precision,
            rounding: PhantomData,
            word: PhantomData,
        })
    }

    /// Returns the admitted absolute sample envelope.
    pub const fn maximum_sample_magnitude(&self) -> u32 {
        self.maximum_sample_magnitude
    }

    /// Returns the per-window maximum downshift policy.
    pub const fn precision(&self) -> BlockPrecisionPolicy {
        self.precision
    }

    /// Returns the Gaussian sub-profile contract (`block_scale: None` for per-window planning).
    pub const fn gaussian_descriptor(&self) -> GaussianMiProfileDescriptor {
        GaussianMiProfileDescriptor {
            maximum_samples: MAX_LEN,
            positive_lags: LAGS,
            arithmetic: BlockScaled32::<SIGNIFICAND_BITS, R>::descriptor(),
            block_scale: None,
            curve: DYNAMICS_GAUSSIAN_MI_CURVE,
            timescale: DYNAMICS_GAUSSIAN_MI_TIMESCALE,
        }
    }

    /// Returns maximum work and concrete layout for one runtime view length.
    pub const fn requirements(
        &self,
        samples: usize,
    ) -> Result<BlockRetainedCaptureRequirements, Error> {
        retained_capture_requirements::<MAX_LEN, LAGS, MIN_PERIOD, MAX_PERIOD>(
            samples,
            size_of::<BlockRetainedCaptureEvaluation<'static, SIGNIFICAND_BITS, R>>(),
        )
    }
}

c0nst::c0nst! {
    impl<
        const MAX_LEN: usize,
        const LAGS: usize,
        const MIN_PERIOD: usize,
        const MAX_PERIOD: usize,
        const SIGNIFICAND_BITS: u32,
        R: BinaryShiftRounding,
        S: PersonalityWord,
    >
        ObservedBlockRetainedCaptureProfile<
            MAX_LEN,
            LAGS,
            MIN_PERIOD,
            MAX_PERIOD,
            SIGNIFICAND_BITS,
            R,
            S,
        >
    {
        /// Evaluates variance, periodicity, and Gaussian MI from one per-window block artifact.
        ///
        /// Leaves `workspace` unchanged on every error.
        #[inline(never)]
        pub c0nst fn evaluate<'a, V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            workspace: &'a mut BlockGaussianMiWorkspace<LAGS>,
        ) -> Result<BlockRetainedCaptureEvaluation<'a, SIGNIFICAND_BITS, R>, Error>
        where
            R: [c0nst] BinaryShiftRounding,
            S: [c0nst] PersonalityWord,
        {
            let requirements = const_try!(self.requirements(samples.len()));
            let window = const_try!(block_centered_window_with_precision::<
                SIGNIFICAND_BITS,
                R,
                S,
                V,
            >(samples, self.maximum_sample_magnitude, self.precision));
            let variance = const_try!(window.variance());
            let periodicity = const_try!(evaluate_block_scaled_with_artifact::<
                MIN_PERIOD,
                MAX_PERIOD,
                SIGNIFICAND_BITS,
                R,
                S,
                V,
            >(window));
            let gaussian_mi = const_try!(evaluate_block_gaussian_with_artifact(
                window,
                workspace,
                min_usize(requirements.samples - 1, LAGS),
            ));
            Ok(BlockRetainedCaptureEvaluation {
                variance,
                periodicity,
                gaussian_mi,
            })
        }
    }
}

/// Gaussian-MI result from exact primitive-64 products under a bounded proof.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BoundedGaussianMiEvaluation<'a> {
    /// Approximate fixed-point Gaussian-MI curve over exact correlations.
    pub curve: GaussianMiSnapshot<'a>,
    /// Reusable exact centered primitive-64 artifact.
    pub centered: BoundedCenteredArtifact64,
}

const _: () = assert!(
    size_of::<Result<BoundedGaussianMiEvaluation<'static>, Error>>()
        == size_of::<BoundedGaussianMiEvaluation<'static>>()
);

/// One shared-artifact bounded primitive-64 retained-capture evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BoundedRetainedCaptureEvaluation<'a> {
    /// Exact mean and centered population-variance numerator.
    pub variance: BoundedVariance64,
    /// Periodicity from exact centered products.
    pub periodicity: BoundedPeriodicityEvaluation,
    /// Gaussian MI from exact centered correlations.
    pub gaussian_mi: BoundedGaussianMiEvaluation<'a>,
}

const _: () = assert!(
    size_of::<Result<BoundedRetainedCaptureEvaluation<'static>, Error>>()
        == size_of::<BoundedRetainedCaptureEvaluation<'static>>()
);

/// Retained-capture profile sharing one caller-proved exact primitive-64 centered artifact.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BoundedRetainedCaptureProfile<
    const MAX_LEN: usize,
    const LAGS: usize,
    const MIN_PERIOD: usize,
    const MAX_PERIOD: usize,
    S,
> {
    plan: BoundedExact64Plan,
    word: PhantomData<fn() -> S>,
}

impl<
    const MAX_LEN: usize,
    const LAGS: usize,
    const MIN_PERIOD: usize,
    const MAX_PERIOD: usize,
    S: PersonalityWord,
> BoundedRetainedCaptureProfile<MAX_LEN, LAGS, MIN_PERIOD, MAX_PERIOD, S>
{
    /// Constructs the profile after proving centered energy and lag products fit `i64`.
    pub const fn new(maximum_sample_magnitude: u32) -> Result<Self, Error> {
        if !capacities_are_valid::<MAX_LEN, LAGS>() || MIN_PERIOD == 0 || MIN_PERIOD > MAX_PERIOD {
            return Err(Error::InvalidConfiguration);
        }
        let plan = const_try!(BoundedExact64Plan::new::<S>(
            MAX_LEN as u32,
            maximum_sample_magnitude,
        ));
        if plan.maximum_centered_energy() > i64::MAX as u64 {
            return Err(Error::PrecisionBudgetExceeded);
        }
        Ok(Self {
            plan,
            word: PhantomData,
        })
    }

    /// Returns the construction-time exact primitive-64 proof.
    pub const fn plan(&self) -> BoundedExact64Plan {
        self.plan
    }

    /// Returns the Gaussian sub-profile contract.
    pub const fn gaussian_descriptor(&self) -> GaussianMiProfileDescriptor {
        let mut arithmetic = BoundedExact64::<1>::descriptor();
        arithmetic.maximum_samples = Some(MAX_LEN as u32);
        GaussianMiProfileDescriptor {
            maximum_samples: MAX_LEN,
            positive_lags: LAGS,
            arithmetic,
            block_scale: None,
            curve: DYNAMICS_GAUSSIAN_MI_CURVE,
            timescale: DYNAMICS_GAUSSIAN_MI_TIMESCALE,
        }
    }

    /// Returns maximum work and concrete layout for one runtime view length.
    pub const fn requirements(
        &self,
        samples: usize,
    ) -> Result<BlockRetainedCaptureRequirements, Error> {
        retained_capture_requirements::<MAX_LEN, LAGS, MIN_PERIOD, MAX_PERIOD>(
            samples,
            size_of::<BoundedRetainedCaptureEvaluation<'static>>(),
        )
    }
}

c0nst::c0nst! {
    impl<
        const MAX_LEN: usize,
        const LAGS: usize,
        const MIN_PERIOD: usize,
        const MAX_PERIOD: usize,
        S: PersonalityWord,
    > BoundedRetainedCaptureProfile<MAX_LEN, LAGS, MIN_PERIOD, MAX_PERIOD, S>
    {
        /// Evaluates variance, periodicity, and Gaussian MI from one exact primitive-64 artifact.
        ///
        /// Leaves `workspace` unchanged on every error.
        #[inline(never)]
        pub c0nst fn evaluate<'a, V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            workspace: &'a mut BlockGaussianMiWorkspace<LAGS>,
        ) -> Result<BoundedRetainedCaptureEvaluation<'a>, Error>
        where
            S: [c0nst] PersonalityWord,
        {
            let requirements = const_try!(self.requirements(samples.len()));
            let window = const_try!(bounded_centered_window_with_plan(samples, self.plan));
            let variance = const_try!(window.variance());
            let periodicity = const_try!(evaluate_bounded_with_artifact::<
                MIN_PERIOD,
                MAX_PERIOD,
                S,
                V,
            >(window));
            let gaussian_mi = const_try!(evaluate_bounded_gaussian_with_artifact(
                window,
                workspace,
                min_usize(requirements.samples - 1, LAGS),
            ));
            Ok(BoundedRetainedCaptureEvaluation {
                variance,
                periodicity,
                gaussian_mi,
            })
        }
    }

    c0nst fn evaluate_bounded_gaussian_with_artifact<
        'a,
        S: [c0nst] PersonalityWord,
        V: [c0nst] SampleView<S> + ?Sized,
        const LAGS: usize,
    >(
        window: BoundedCenteredWindow64<'_, V, S>,
        workspace: &'a mut BlockGaussianMiWorkspace<LAGS>,
        evaluated_lags: usize,
    ) -> Result<BoundedGaussianMiEvaluation<'a>, Error> {
        let centered = window.artifact();
        let mut points = [EMPTY_GAUSSIAN_MI_POINT; LAGS];
        let (points_used, _) = points.split_at_mut(evaluated_lags);
        let mut points_rest = points_used;
        let mut offset = 0_usize;
        while let [slot, tail @ ..] = points_rest {
            let lag = lag_u8(offset + 1);
            let correlation = const_try!(window.correlation(lag_u32(lag)));
            *slot = match correlation.correlation_q30 {
                Some(value) => const_try!(gaussian_mi_point(lag, value)),
                None => GaussianMiPoint {
                    lag,
                    value: Err(DynamicsUndefined::ZeroVariance),
                },
            };
            points_rest = tail;
            offset += 1;
        }
        workspace.points = points;
        let (initialized, _) = workspace.points.split_at(evaluated_lags);
        Ok(BoundedGaussianMiEvaluation {
            curve: GaussianMiSnapshot {
                points: initialized,
                first_local_minimum: gaussian_first_local_minimum(initialized),
                quality: Quality::Approximate,
            },
            centered,
        })
    }
}

/// Gaussian-MI result from exact native-centered products and two-limb accumulation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LimbGaussianMiEvaluation<'a> {
    /// Approximate fixed-point Gaussian-MI curve over exact correlations.
    pub curve: GaussianMiSnapshot<'a>,
    /// Reusable exact centered limb artifact.
    pub centered: LimbCenteredArtifact32,
}

const _: () = assert!(
    size_of::<Result<LimbGaussianMiEvaluation<'static>, Error>>()
        == size_of::<LimbGaussianMiEvaluation<'static>>()
);

/// One shared-artifact native-centered exact retained-capture evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LimbRetainedCaptureEvaluation<'a> {
    /// Exact mean and centered population-variance numerator.
    pub variance: LimbVariance32,
    /// Periodicity from exact centered products.
    pub periodicity: LimbPeriodicityEvaluation,
    /// Gaussian MI from exact centered correlations.
    pub gaussian_mi: LimbGaussianMiEvaluation<'a>,
}

const _: () = assert!(
    size_of::<Result<LimbRetainedCaptureEvaluation<'static>, Error>>()
        == size_of::<LimbRetainedCaptureEvaluation<'static>>()
);

/// Retained-capture profile requiring observed centered values to fit [`PersonalityWord::Operand`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LimbRetainedCaptureProfile<
    const MAX_LEN: usize,
    const LAGS: usize,
    const MIN_PERIOD: usize,
    const MAX_PERIOD: usize,
    S,
> {
    maximum_sample_magnitude: u32,
    word: PhantomData<fn() -> S>,
}

impl<
    const MAX_LEN: usize,
    const LAGS: usize,
    const MIN_PERIOD: usize,
    const MAX_PERIOD: usize,
    S: PersonalityWord,
> LimbRetainedCaptureProfile<MAX_LEN, LAGS, MIN_PERIOD, MAX_PERIOD, S>
{
    /// Constructs the native-centered profile under an absolute sample admission envelope.
    pub const fn new(maximum_sample_magnitude: u32) -> Result<Self, Error> {
        if !capacities_are_valid::<MAX_LEN, LAGS>()
            || MIN_PERIOD == 0
            || MIN_PERIOD > MAX_PERIOD
            || !personality_envelope_32::<S>(MAX_LEN as u32, maximum_sample_magnitude)
        {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            maximum_sample_magnitude,
            word: PhantomData,
        })
    }

    /// Returns the admitted absolute sample envelope.
    pub const fn maximum_sample_magnitude(&self) -> u32 {
        self.maximum_sample_magnitude
    }

    /// Returns the Gaussian sub-profile contract.
    pub const fn gaussian_descriptor(&self) -> GaussianMiProfileDescriptor {
        GaussianMiProfileDescriptor {
            maximum_samples: MAX_LEN,
            positive_lags: LAGS,
            arithmetic: LimbExact32::descriptor(),
            block_scale: None,
            curve: DYNAMICS_GAUSSIAN_MI_CURVE,
            timescale: DYNAMICS_GAUSSIAN_MI_TIMESCALE,
        }
    }

    /// Returns maximum work and concrete layout for one runtime view length.
    pub const fn requirements(
        &self,
        samples: usize,
    ) -> Result<BlockRetainedCaptureRequirements, Error> {
        retained_capture_requirements::<MAX_LEN, LAGS, MIN_PERIOD, MAX_PERIOD>(
            samples,
            size_of::<LimbRetainedCaptureEvaluation<'static>>(),
        )
    }
}

c0nst::c0nst! {
    impl<
        const MAX_LEN: usize,
        const LAGS: usize,
        const MIN_PERIOD: usize,
        const MAX_PERIOD: usize,
        S: PersonalityWord,
    > LimbRetainedCaptureProfile<MAX_LEN, LAGS, MIN_PERIOD, MAX_PERIOD, S>
    {
        /// Evaluates variance, periodicity, and Gaussian MI from one exact native-centered artifact.
        ///
        /// Returns [`Error::PrecisionBudgetExceeded`] if any centered value falls outside
        /// [`PersonalityWord::Operand`]. Leaves `workspace` unchanged on every error.
        #[inline(never)]
        pub c0nst fn evaluate<'a, V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            workspace: &'a mut BlockGaussianMiWorkspace<LAGS>,
        ) -> Result<LimbRetainedCaptureEvaluation<'a>, Error>
        where
            S: [c0nst] PersonalityWord,
        {
            let requirements = const_try!(self.requirements(samples.len()));
            let window = const_try!(limb_centered_window(samples, self.maximum_sample_magnitude));
            let variance = const_try!(window.variance());
            let periodicity = const_try!(evaluate_limb_with_artifact::<
                MIN_PERIOD,
                MAX_PERIOD,
                S,
                V,
            >(window));
            let gaussian_mi = const_try!(evaluate_limb_gaussian_with_artifact(
                window,
                workspace,
                min_usize(requirements.samples - 1, LAGS),
            ));
            Ok(LimbRetainedCaptureEvaluation {
                variance,
                periodicity,
                gaussian_mi,
            })
        }
    }

    c0nst fn evaluate_limb_gaussian_with_artifact<
        'a,
        S: [c0nst] PersonalityWord,
        V: [c0nst] SampleView<S> + ?Sized,
        const LAGS: usize,
    >(
        window: LimbCenteredWindow32<'_, V, S>,
        workspace: &'a mut BlockGaussianMiWorkspace<LAGS>,
        evaluated_lags: usize,
    ) -> Result<LimbGaussianMiEvaluation<'a>, Error> {
        let centered = window.artifact();
        let mut points = [EMPTY_GAUSSIAN_MI_POINT; LAGS];
        let (points_used, _) = points.split_at_mut(evaluated_lags);
        let mut points_rest = points_used;
        let mut offset = 0_usize;
        while let [slot, tail @ ..] = points_rest {
            let lag = lag_u8(offset + 1);
            let correlation = const_try!(window.correlation(lag_u32(lag)));
            *slot = match correlation.correlation_q30 {
                Some(value) => const_try!(gaussian_mi_point(lag, value)),
                None => GaussianMiPoint {
                    lag,
                    value: Err(DynamicsUndefined::ZeroVariance),
                },
            };
            points_rest = tail;
            offset += 1;
        }
        workspace.points = points;
        let (initialized, _) = workspace.points.split_at(evaluated_lags);
        Ok(LimbGaussianMiEvaluation {
            curve: GaussianMiSnapshot {
                points: initialized,
                first_local_minimum: gaussian_first_local_minimum(initialized),
                quality: Quality::Approximate,
            },
            centered,
        })
    }
}

const fn retained_capture_requirements<
    const MAX_LEN: usize,
    const LAGS: usize,
    const MIN_PERIOD: usize,
    const MAX_PERIOD: usize,
>(
    samples: usize,
    result_bytes: usize,
) -> Result<BlockRetainedCaptureRequirements, Error> {
    let gaussian = const_try!(gaussian_requirements::<MAX_LEN, LAGS>(
        samples,
        true,
        size_of::<BlockGaussianMiWorkspace<LAGS>>(),
        result_bytes,
    ));
    let periodicity = const_try!(periodicity_work::<MIN_PERIOD, MAX_PERIOD>(samples));
    // `samples <= 128` and `evaluated_lags <= 127`, so all counts fit `u16`.
    let artifact_reads = samples * 2;
    let gaussian_lag_reads = gaussian.sample_reads - artifact_reads;
    let periodic_reads =
        periodicity.lag_pair_reads + periodicity.maximum_harmonic_pair_products * 2;
    let maximum_sample_reads = artifact_reads + gaussian_lag_reads + periodic_reads;
    let maximum_centered_products = samples
        + gaussian.centered_products
        + periodicity.lag_pair_products
        + periodicity.maximum_harmonic_pair_products;
    Ok(BlockRetainedCaptureRequirements {
        samples,
        maximum_sample_reads,
        maximum_centered_products,
        workspace_bytes: size_of::<BlockGaussianMiWorkspace<LAGS>>(),
        result_bytes,
    })
}

const fn gaussian_requirements<const MAX_LEN: usize, const LAGS: usize>(
    samples: usize,
    block_scaled: bool,
    workspace_bytes: usize,
    result_bytes: usize,
) -> Result<GaussianMiRequirements, Error> {
    if samples == 0 {
        return Err(Error::EmptyInput);
    }
    if samples > MAX_LEN {
        return Err(Error::CapacityExceeded);
    }
    // Constructed profiles prove `0 < LAGS < MAX_LEN <= 128`, so every count stays below `2^15`.
    let evaluated_lags = min_usize(LAGS, samples - 1);
    let centered_products = evaluated_lags * samples - (evaluated_lags * (evaluated_lags + 1)) / 2;
    let base_reads = samples * 2;
    let sample_reads = if block_scaled {
        centered_products * 2 + base_reads
    } else {
        base_reads
    };
    Ok(GaussianMiRequirements {
        samples,
        evaluated_lags,
        sample_reads,
        centered_products,
        logarithm_refinement_steps: evaluated_lags * 16,
        workspace_bytes,
        result_bytes,
    })
}

#[inline(always)]
const fn min_usize(left: usize, right: usize) -> usize {
    if left < right { left } else { right }
}

#[inline(always)]
const fn lag_u8(lag: usize) -> NonZeroU8 {
    // Callers ensure `1 <= lag <= 127`.
    NonZeroU8::MIN.saturating_add((lag - 1) as u8)
}

#[inline(always)]
const fn lag_u32(lag: NonZeroU8) -> NonZeroU32 {
    NonZeroU32::MIN.saturating_add(lag.get() as u32 - 1)
}

const fn gaussian_mi_point(lag: NonZeroU8, correlation_q30: i32) -> Result<GaussianMiPoint, Error> {
    let magnitude = correlation_q30.unsigned_abs();
    let one = 1_u32 << 30;
    if magnitude > one {
        return Err(Error::InvalidConfiguration);
    }
    if magnitude == one {
        return Ok(GaussianMiPoint {
            lag,
            value: Err(DynamicsUndefined::PerfectDependence),
        });
    }
    let square = LimbExact32::multiply_u32(magnitude, magnitude);
    // `magnitude < 2^30`, so `square < 2^60` and `2^60 - square` cannot underflow.
    let (low, borrow) = 0_u32.overflowing_sub(square.low);
    let remainder = DoubleWord32 {
        low,
        high: (1_u32 << 28) - square.high - (borrow as u32),
    };
    // `1 <= remainder <= 2^60`, so `log2_q16_double_word(remainder) <= 60 << 16`.
    let scaled_log = (60_u32 << 16) - log2_q16_double_word(remainder);
    Ok(GaussianMiPoint {
        lag,
        value: Ok(U16F16::from_bits(scaled_log / 2)),
    })
}

const fn log2_q16_double_word(value: DoubleWord32) -> u32 {
    if value.high == 0 && value.low <= 1 {
        return 0;
    }
    let integer = 63_u32 - value.leading_zeros();
    let mut normalized = if integer >= 31 {
        double_word_shr_to_u32(value, integer - 31)
    } else {
        value.low << (31 - integer)
    };
    let mut fraction = 0_u32;
    let mut bit = 0_u32;
    while bit < 16 {
        let square = LimbExact32::multiply_u32(normalized, normalized);
        if square.high & 0x8000_0000 != 0 {
            normalized = square.high;
            fraction |= 1_u32 << (15 - bit);
        } else {
            normalized = (square.high << 1) | (square.low >> 31);
        }
        bit += 1;
    }
    (integer << 16) | fraction
}

const fn double_word_shr_to_u32(value: DoubleWord32, shift: u32) -> u32 {
    if shift == 0 {
        value.low
    } else if shift < 32 {
        (value.low >> shift) | (value.high << (32 - shift))
    } else {
        // Callers pass `shift = integer - 31 <= 32`, so `shift == 32` selects `value.high`.
        value.high
    }
}

const fn gaussian_first_local_minimum(points: &[GaussianMiPoint]) -> Option<NonZeroU8> {
    let mut rest = points;
    while let [previous, rest_after_prev @ ..] = rest {
        if let [point, next, ..] = rest_after_prev
            && let (Ok(prev_val), Ok(val), Ok(next_val)) = (previous.value, point.value, next.value)
            && val.to_bits() < prev_val.to_bits()
            && val.to_bits() < next_val.to_bits()
        {
            return Some(point.lag);
        }
        rest = rest_after_prev;
    }
    None
}

/// Caller-owned delay-embedding distance artifact storage.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DelayEmbeddingWorkspace<const MAX_LEN: usize> {
    distances_q16: [u64; MAX_LEN],
}

impl<const MAX_LEN: usize> DelayEmbeddingWorkspace<MAX_LEN> {
    /// Creates zeroed reusable storage.
    pub const fn new() -> Self {
        Self {
            distances_q16: [0; MAX_LEN],
        }
    }
}

impl<const MAX_LEN: usize> Default for DelayEmbeddingWorkspace<MAX_LEN> {
    fn default() -> Self {
        Self::new()
    }
}

/// Borrowed delay-embedding distance artifact and distribution summary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DelayEmbeddingSnapshot<'a> {
    /// Positive embedding delay in samples.
    pub delay: NonZeroU8,
    /// Successive two-dimensional Euclidean distances, unsigned Q16 sample units.
    pub distances_q16: &'a [u64],
    /// Sum of retained Q16 distance integers.
    pub distance_sum_q16: u64,
    /// Sum of squared retained Q16 distance integers.
    pub distance_square_sum_q32: u128,
    /// Smallest retained Q16 distance.
    pub minimum_q16: u64,
    /// Largest retained Q16 distance.
    pub maximum_q16: u64,
    /// Count of zero successive distances.
    pub zero_distances: u32,
    /// Exact mean of the retained Q16 integer distances.
    pub mean_q16: UnsignedRatio,
    /// Unsigned Q16 `|var / mean^2 - 1|`, or why it is undefined.
    pub exponential_shape_discrepancy: Result<U16F16, DynamicsUndefined>,
    /// Fixed-point square-root and ratio quality.
    pub quality: Quality,
}

/// Defined delay-embedding artifact or an explicit lack of sample support.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DelayEmbeddingEvaluation<'a> {
    /// A populated distance artifact and summary.
    Defined(DelayEmbeddingSnapshot<'a>),
    /// Why the requested artifact cannot be formed.
    Undefined(DynamicsUndefined),
}

const _: () = assert!(
    size_of::<Result<DelayEmbeddingEvaluation<'static>, Error>>()
        == size_of::<DelayEmbeddingEvaluation<'static>>()
);

/// Exact work and layout for one delay-embedding evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DelayEmbeddingRequirements {
    /// Evaluated sample count.
    pub samples: usize,
    /// Successive embedding distances produced.
    pub distances: usize,
    /// Exact sample-view reads.
    pub sample_reads: usize,
    /// Integer square roots, one per distance.
    pub integer_square_roots: usize,
    /// Caller-owned workspace bytes.
    pub workspace_bytes: usize,
    /// Borrowed output-handle bytes.
    pub result_bytes: usize,
}

/// Bits holding every unsigned Q16 delay-embedding distance for `bits`-bit words (`bits + 17`).
pub const fn embedding_distance_bits(bits: u32) -> u32 {
    bits.saturating_add(17)
}

/// Bits required before Q16 division in the exponential-shape discrepancy (`2 * bits + 63`).
pub const fn embedding_shape_bits(bits: u32) -> u32 {
    bits.saturating_mul(2).saturating_add(63)
}

/// Returns whether [`DelayEmbeddingProfile`] fits `u64` distances/sums and `u128` discrepancy arithmetic.
pub const fn embedding_admits_bits(bits: u32) -> bool {
    embedding_distance_bits(bits).saturating_add(7) <= u64::BITS
        && embedding_shape_bits(bits) <= u128::BITS
}

/// Two-dimensional delay-embedding distance profile over `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DelayEmbeddingProfile<const MAX_LEN: usize, S> {
    delay: NonZeroU8,
    word: PhantomData<fn() -> S>,
}

const _: () = assert!(size_of::<DelayEmbeddingProfile<128, i16>>() == 1);
const _: () = assert!(size_of::<Option<DelayEmbeddingProfile<128, i16>>>() == 1);

impl<const MAX_LEN: usize, S: PersonalityWord> DelayEmbeddingProfile<MAX_LEN, S> {
    /// Constructs a profile with `delay >= 1` and `delay + 2 <= MAX_LEN <= MAX_VALIDATED_DYNAMICS_SAMPLES`.
    pub const fn new(delay: usize) -> Result<Self, Error> {
        const {
            assert!(
                embedding_admits_bits(S::BITS),
                "the delay-embedding distances of S do not fit their u64 and u128 sums"
            );
        }
        if MAX_LEN < 3
            || MAX_LEN > MAX_VALIDATED_DYNAMICS_SAMPLES
            || delay == 0
            || delay > MAX_LEN - 2
        {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            delay: lag_u8(delay),
            word: PhantomData,
        })
    }

    /// Returns the selected embedding delay.
    pub const fn delay(self) -> NonZeroU8 {
        self.delay
    }

    /// Returns the static and runtime semantic contract for this delay.
    pub const fn descriptor(self) -> DelayEmbeddingProfileDescriptor {
        let minimum_samples = self.delay.get() as u32 + 2;
        let mut distances = DYNAMICS_EMBEDDING_DISTANCES;
        distances.minimum_samples = minimum_samples;
        let mut exponential_shape_discrepancy = DYNAMICS_EMBEDDING_EXPONENTIAL_SHAPE;
        exponential_shape_discrepancy.minimum_samples = minimum_samples;
        DelayEmbeddingProfileDescriptor {
            maximum_samples: MAX_LEN,
            delay: self.delay,
            distances,
            exponential_shape_discrepancy,
        }
    }

    /// Returns exact work and layout for `samples`, or an error if empty or above `MAX_LEN`.
    pub const fn requirements(&self, samples: usize) -> Result<DelayEmbeddingRequirements, Error> {
        if samples == 0 {
            return Err(Error::EmptyInput);
        }
        if samples > MAX_LEN {
            return Err(Error::CapacityExceeded);
        }
        let distances = samples.saturating_sub(self.delay.get() as usize + 1);
        Ok(DelayEmbeddingRequirements {
            samples,
            distances,
            sample_reads: distances * 4,
            integer_square_roots: distances,
            workspace_bytes: size_of::<DelayEmbeddingWorkspace<MAX_LEN>>(),
            result_bytes: size_of::<DelayEmbeddingEvaluation<'static>>(),
        })
    }
}

c0nst::c0nst! {
    impl<const MAX_LEN: usize, S: PersonalityWord> DelayEmbeddingProfile<MAX_LEN, S> {
        /// Evaluates the delay-embedding distance artifact transactionally into `workspace`.
        #[inline(never)]
        pub c0nst fn evaluate<'a, V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            workspace: &'a mut DelayEmbeddingWorkspace<MAX_LEN>,
        ) -> Result<DelayEmbeddingEvaluation<'a>, Error>
        where
            S: [c0nst] PersonalityWord,
        {
            let requirements = const_try!(self.requirements(samples.len()));
            let Some(nonzero_distances) = NonZeroUsize::new(requirements.distances) else {
                return Ok(DelayEmbeddingEvaluation::Undefined(
                    DynamicsUndefined::InsufficientSamples,
                ));
            };
            let delay = self.delay.get() as usize;
            let mut distances = [0_u64; MAX_LEN];
            let (distances_used, _) = distances.split_at_mut(requirements.distances);
            let mut sum = 0_u64;
            let mut square_sum = 0_u128;
            let mut minimum = u64::MAX;
            let mut maximum = 0_u64;
            let mut zero_distances = 0_u32;

            let mut rest = distances_used;
            let mut index = 0_usize;
            while let [slot, tail @ ..] = rest {
                let next = index + 1;
                let delayed = index + delay;
                let delayed_next = delayed + 1;
                let dx = <S as SealedSampleWord>::absolute_difference(
                    const_try!(load(samples, next)),
                    const_try!(load(samples, index)),
                ) as u128;
                let dy = <S as SealedSampleWord>::absolute_difference(
                    const_try!(load(samples, delayed_next)),
                    const_try!(load(samples, delayed)),
                ) as u128;
                // `dx, dy < 2^32`, so `(dx^2 + dy^2) << 32 < 2^97` and `distance < 2^49`.
                let scaled_squared = (dx * dx + dy * dy) << 32;
                let distance = isqrt(scaled_squared) as u64;
                *slot = distance;
                sum += distance;
                square_sum += (distance as u128) * (distance as u128);
                if distance < minimum {
                    minimum = distance;
                }
                if distance > maximum {
                    maximum = distance;
                }
                if distance == 0 {
                    zero_distances += 1;
                }
                rest = tail;
                index += 1;
            }

            let count = nonzero_distances.get() as u64;
            // `count <= 126` and `sum < 2^56`, so `count * square_sum >= sum^2` and `< 2^111`.
            let sum_square = (sum as u128) * (sum as u128);
            let variance_numerator = (count as u128) * square_sum - sum_square;
            let exponential_shape_discrepancy = if let Some(sum_square) = NonZeroU128::new(sum_square) {
                let difference = variance_numerator.abs_diff(sum_square.get());
                // `embedding_admits_bits` proves `difference << 16 < 2^127` and quotient `<= 124 << 16`.
                let bits = rounded_divide_u128(difference << 16, sum_square) as u32;
                Ok(U16F16::from_bits(bits))
            } else {
                Err(DynamicsUndefined::ZeroPath)
            };

            workspace.distances_q16 = distances;
            let (initialized, _) = workspace.distances_q16.split_at(requirements.distances);
            Ok(DelayEmbeddingEvaluation::Defined(DelayEmbeddingSnapshot {
                delay: self.delay,
                distances_q16: initialized,
                distance_sum_q16: sum,
                distance_square_sum_q32: square_sum,
                minimum_q16: minimum,
                maximum_q16: maximum,
                zero_distances,
                mean_q16: UnsignedRatio {
                    numerator: sum,
                    denominator: NonZeroU64::MIN.saturating_add(count - 1),
                },
                exponential_shape_discrepancy,
                quality: Quality::Approximate,
            }))
        }
    }
}

/// Defined two-segment fluctuation crossover.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FluctuationCrossover {
    /// Last configured scale assigned to the low-scale line.
    pub low_scale_end: usize,
    /// First configured scale assigned to the high-scale line.
    pub high_scale_start: usize,
    /// Low-scale Q16 log-log slope.
    pub low_slope: I16F16,
    /// High-scale Q16 log-log slope.
    pub high_slope: I16F16,
    /// Combined squared residual in Q32 coordinate units.
    pub combined_residual_q32: u128,
    /// Fractional residual reduction against one global line, unsigned Q16.
    pub residual_reduction: U16F16,
    /// Usable scale-point count.
    pub usable_points: u32,
    /// Fixed-point logarithm and regression quality.
    pub quality: Quality,
}

const _: () =
    assert!(size_of::<Option<FluctuationCrossover>>() == size_of::<FluctuationCrossover>());

/// Defined or explicitly undefined fluctuation crossover output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FluctuationCrossoverEvaluation {
    /// A minimum-residual two-segment fit.
    Defined(FluctuationCrossover),
    /// Why no crossover can be interpreted.
    Undefined(DynamicsUndefined),
}

const _: () = assert!(
    size_of::<Result<FluctuationCrossoverEvaluation, Error>>()
        == size_of::<FluctuationCrossoverEvaluation>()
);

/// Bounded work and layout for a fluctuation crossover reduction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FluctuationCrossoverRequirements {
    /// Configured artifact slots.
    pub scale_slots: usize,
    /// Maximum candidate split count.
    pub candidate_splits: usize,
    /// Maximum Q16 point inputs across global and candidate fits.
    pub point_visits: usize,
    /// Maximum fixed-point logarithm refinement steps.
    pub logarithm_refinement_steps: usize,
    /// Profile bytes.
    pub profile_bytes: usize,
    /// Returned result bytes.
    pub result_bytes: usize,
}

/// Reusable segmented-regression reducer over DFA or rescaled-range artifacts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FluctuationCrossoverProfile<const SCALES: usize> {
    _private: (),
}

const _: () = assert!(size_of::<FluctuationCrossoverProfile<4>>() == 0);

impl<const SCALES: usize> Default for FluctuationCrossoverProfile<SCALES> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const SCALES: usize> FluctuationCrossoverProfile<SCALES> {
    /// Constructs a reducer requiring `SCALES >= 4` slots for two two-point segments.
    pub const fn new() -> Self {
        const { assert!(SCALES >= 4, "FluctuationCrossoverProfile needs SCALES >= 4") };
        Self { _private: () }
    }

    /// Returns the bounded worst-case reduction work, or [`Error::Overflow`] if counts exceed `usize`.
    pub const fn requirements(&self) -> Result<FluctuationCrossoverRequirements, Error> {
        let candidate_splits = SCALES - 3;
        // `(SCALES - 3) * SCALES + SCALES == SCALES * (SCALES - 2)`; when it fits `usize`,
        // `SCALES * 48` also fits (either `SCALES <= 49` or `SCALES - 2 >= 48`).
        let Some(point_visits) = SCALES.checked_mul(SCALES - 2) else {
            return Err(Error::Overflow);
        };
        Ok(FluctuationCrossoverRequirements {
            scale_slots: SCALES,
            candidate_splits,
            point_visits,
            logarithm_refinement_steps: SCALES * 48,
            profile_bytes: size_of::<Self>(),
            result_bytes: size_of::<FluctuationCrossoverEvaluation>(),
        })
    }

    /// Returns the DFA-artifact crossover semantic contract.
    pub const fn dfa_descriptor(&self) -> FluctuationCrossoverProfileDescriptor {
        FluctuationCrossoverProfileDescriptor {
            scale_slots: SCALES,
            source: FluctuationArtifactKind::Dfa,
            crossover: DYNAMICS_FLUCTUATION_CROSSOVER,
        }
    }

    /// Returns the rescaled-range-artifact crossover semantic contract.
    pub const fn rescaled_range_descriptor(&self) -> FluctuationCrossoverProfileDescriptor {
        FluctuationCrossoverProfileDescriptor {
            scale_slots: SCALES,
            source: FluctuationArtifactKind::RescaledRange,
            crossover: DYNAMICS_FLUCTUATION_CROSSOVER,
        }
    }

    /// Fits a two-segment log-log crossover to usable DFA squared-fluctuation points.
    ///
    /// Returns [`Error::InvalidConfiguration`] if any usable point has non-increasing scale or
    /// zero rational numerator/denominator.
    #[inline(never)]
    pub const fn evaluate_dfa(
        &self,
        points: &[DfaScalePoint; SCALES],
    ) -> Result<FluctuationCrossoverEvaluation, Error> {
        let mut coordinates = [(0_i64, 0_i64, 0_usize); SCALES];
        let mut count = 0_usize;
        let mut prev_scale = 0_usize;
        let mut dst: &mut [(i64, i64, usize)] = &mut coordinates;
        let mut src: &[DfaScalePoint] = points;
        while let [point, tail @ ..] = src {
            if point.usable {
                if point.scale <= prev_scale
                    || point.squared_fluctuation_numerator == 0
                    || point.squared_fluctuation_denominator == 0
                {
                    return Err(Error::InvalidConfiguration);
                }
                prev_scale = point.scale;
                let x = log2_q16_u128(point.scale as u128) as i64;
                let y = (log2_q16_u128(point.squared_fluctuation_numerator) as i64
                    - log2_q16_u128(point.squared_fluctuation_denominator) as i64)
                    / 2;
                if let [slot, dst_tail @ ..] = dst {
                    *slot = (x, y, point.scale);
                    dst = dst_tail;
                    count += 1;
                }
            }
            src = tail;
        }
        evaluate_crossover(crate::const_try!(slice_prefix(&coordinates, count)))
    }

    /// Fits a two-segment log-log crossover to usable rescaled-range points.
    ///
    /// Returns [`Error::InvalidConfiguration`] if any usable point has non-increasing scale, zero
    /// rescaled range, or zero `valid_blocks`.
    #[inline(never)]
    pub const fn evaluate_rescaled_range(
        &self,
        points: &[HurstScalePoint; SCALES],
    ) -> Result<FluctuationCrossoverEvaluation, Error> {
        let mut coordinates = [(0_i64, 0_i64, 0_usize); SCALES];
        let mut count = 0_usize;
        let mut prev_scale = 0_usize;
        let mut dst: &mut [(i64, i64, usize)] = &mut coordinates;
        let mut src: &[HurstScalePoint] = points;
        while let [point, tail @ ..] = src {
            if point.usable {
                if point.scale <= prev_scale
                    || point.mean_rescaled_range_q16 == 0
                    || point.valid_blocks == 0
                {
                    return Err(Error::InvalidConfiguration);
                }
                prev_scale = point.scale;
                let x = log2_q16_u128(point.scale as u128) as i64;
                let y =
                    log2_q16_u128(point.mean_rescaled_range_q16 as u128) as i64 - (16_i64 << 16);
                if let [slot, dst_tail @ ..] = dst {
                    *slot = (x, y, point.scale);
                    dst = dst_tail;
                    count += 1;
                }
            }
            src = tail;
        }
        evaluate_crossover(crate::const_try!(slice_prefix(&coordinates, count)))
    }
}

// Checked prefix slice avoiding `split_at`'s panic path.
const fn slice_prefix<T>(slice: &[T], len: usize) -> Result<&[T], Error> {
    match slice.split_at_checked(len) {
        Some((head, _)) => Ok(head),
        None => Err(Error::InvalidConfiguration),
    }
}

const fn narrow_i32(value: i64) -> Result<i32, Error> {
    if value < i32::MIN as i64 || value > i32::MAX as i64 {
        Err(Error::Overflow)
    } else {
        Ok(value as i32)
    }
}

const fn evaluate_crossover(
    points: &[(i64, i64, usize)],
) -> Result<FluctuationCrossoverEvaluation, Error> {
    let count = points.len();
    if count < 4 {
        return Ok(FluctuationCrossoverEvaluation::Undefined(
            DynamicsUndefined::InsufficientScales,
        ));
    }
    let Some(global) = const_try!(fit_line(points)) else {
        return Ok(FluctuationCrossoverEvaluation::Undefined(
            DynamicsUndefined::DegenerateRegression,
        ));
    };
    let Some(global_residual) = NonZeroU128::new(global.residual) else {
        return Ok(FluctuationCrossoverEvaluation::Undefined(
            DynamicsUndefined::NoCrossoverEvidence,
        ));
    };
    let mut best: Option<(LineFit, LineFit, u128)> = None;
    let mut split = 2_usize;
    while split <= count - 2 {
        let (low_seg, high_seg) = points.split_at(split);
        let Some(low) = const_try!(fit_line(low_seg)) else {
            split += 1;
            continue;
        };
        let Some(high) = const_try!(fit_line(high_seg)) else {
            split += 1;
            continue;
        };
        let Some(residual) = low.residual.checked_add(high.residual) else {
            return Err(Error::Overflow);
        };
        let improves = match best {
            None => true,
            Some((_, _, best_residual)) => residual < best_residual,
        };
        if improves {
            best = Some((low, high, residual));
        }
        split += 1;
    }
    let Some((low, high, residual)) = best else {
        return Ok(FluctuationCrossoverEvaluation::Undefined(
            DynamicsUndefined::DegenerateRegression,
        ));
    };
    if residual >= global.residual {
        return Ok(FluctuationCrossoverEvaluation::Undefined(
            DynamicsUndefined::NoCrossoverEvidence,
        ));
    }
    let low_slope = const_try!(narrow_i32(low.slope_q16));
    let high_slope = const_try!(narrow_i32(high.slope_q16));
    let improvement = global.residual - residual;
    let Some(scaled) = shl_exact_u128(improvement, 16) else {
        return Err(Error::Overflow);
    };
    // `improvement <= global_residual`, so `reduction <= 1 << 16`.
    let reduction = rounded_divide_u128(scaled, global_residual) as u32;
    Ok(FluctuationCrossoverEvaluation::Defined(
        FluctuationCrossover {
            low_scale_end: low.last_scale,
            high_scale_start: high.first_scale,
            low_slope: I16F16::from_bits(low_slope),
            high_slope: I16F16::from_bits(high_slope),
            combined_residual_q32: residual,
            residual_reduction: U16F16::from_bits(reduction),
            usable_points: count as u32,
            quality: Quality::Approximate,
        },
    ))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct LineFit {
    first_scale: usize,
    last_scale: usize,
    slope_q16: i64,
    residual: u128,
}

const fn intercept_numerator_q16(sum_y: i128, projected_sum: i128) -> Result<i128, Error> {
    let Some(shifted) = shl_exact_i128(sum_y, 16) else {
        return Err(Error::Overflow);
    };
    match shifted.checked_sub(projected_sum) {
        Some(value) => Ok(value),
        None => Err(Error::Overflow),
    }
}

const fn round_shr_q16_i128(value: i128) -> i128 {
    let mag = value.unsigned_abs();
    // Adding a `bool` avoids constant `+ 1` on `u128` (AVR llvm#240185).
    let rounded = (mag >> 16) + (((mag & 0xffff) >= 0x8000) as u128);
    if value < 0 {
        0_i128.wrapping_sub_unsigned(rounded)
    } else {
        rounded as i128
    }
}

const fn fit_line(segment: &[(i64, i64, usize)]) -> Result<Option<LineFit>, Error> {
    // `NonZeroU128::new` avoids a `u128` constant add (AVR llvm#240185).
    let (&[(_, _, first_scale), .., (_, _, last_scale)], Some(count_q16)) =
        (segment, NonZeroU128::new((segment.len() as u128) << 16))
    else {
        return Ok(None);
    };
    let count = segment.len() as i128;
    let mut sum_x = 0_i128;
    let mut sum_y = 0_i128;
    let mut sum_xy = 0_i128;
    let mut sum_xx = 0_i128;
    let mut scan = segment;
    while let [(x, y, _), tail @ ..] = scan {
        let x = *x as i128;
        let y = *y as i128;
        sum_x += x;
        sum_y += y;
        let Some(next_xy) = sum_xy.checked_add(x * y) else {
            return Err(Error::Overflow);
        };
        let Some(next_xx) = sum_xx.checked_add(x * x) else {
            return Err(Error::Overflow);
        };
        sum_xy = next_xy;
        sum_xx = next_xx;
        scan = tail;
    }
    let Some(n_xy) = count.checked_mul(sum_xy) else {
        return Err(Error::Overflow);
    };
    let Some(sx_sy) = sum_x.checked_mul(sum_y) else {
        return Err(Error::Overflow);
    };
    let Some(numerator) = n_xy.checked_sub(sx_sy) else {
        return Err(Error::Overflow);
    };
    let Some(n_xx) = count.checked_mul(sum_xx) else {
        return Err(Error::Overflow);
    };
    // Cauchy-Schwarz guarantees `0 <= sum_x^2 <= count * sum_xx <= i128::MAX`.
    let denominator = n_xx - sum_x * sum_x;
    let Some(denominator) = Positive::<i128>::new(denominator) else {
        return Ok(None);
    };
    let Some(shifted_num) = shl_exact_i128(numerator, 16) else {
        return Err(Error::Overflow);
    };
    let Some(slope_q16) = divide_nearest_i128_to_i64(shifted_num, denominator) else {
        return Err(Error::Overflow);
    };
    // Cauchy-Schwarz (`sum_x^2 <= n_xx < 2^127`) keeps `|sum_x| < 2^63.5`, so `|slope_q16 * sum_x| < 2^126.5`.
    let projected_sum = (slope_q16 as i128) * sum_x;
    let intercept_numerator = const_try!(intercept_numerator_q16(sum_y, projected_sum));
    let intercept_mag = rounded_divide_u128(intercept_numerator.unsigned_abs(), count_q16);
    let intercept_neg = intercept_numerator.is_negative();
    // Avoid `i64::try_from(i128)`: AVR miscompiles `i128` constant-add carry (llvm#240185).
    if intercept_mag > i64::MAX as u128 + intercept_neg as u128 {
        return Err(Error::Overflow);
    }
    let intercept_q16 = if intercept_neg {
        0_i64.wrapping_sub_unsigned(intercept_mag as u64)
    } else {
        intercept_mag as i64
    };
    let mut residual = 0_u128;
    let mut scan = segment;
    while let [(x, y, _), tail @ ..] = scan {
        let predicted_delta = round_shr_q16_i128((slope_q16 as i128) * (*x as i128));
        let predicted = predicted_delta + (intercept_q16 as i128);
        let diff_abs = (*y as i128 - predicted).unsigned_abs();
        let Some(diff_sq) = diff_abs.checked_mul(diff_abs) else {
            return Err(Error::Overflow);
        };
        let Some(next_residual) = residual.checked_add(diff_sq) else {
            return Err(Error::Overflow);
        };
        residual = next_residual;
        scan = tail;
    }
    Ok(Some(LineFit {
        first_scale,
        last_scale,
        slope_q16,
        residual,
    }))
}

c0nst::c0nst! {
    c0nst fn load<S: [c0nst] crate::sample::SampleWord, V: [c0nst] SampleView<S> + ?Sized>(
        samples: &V,
        index: usize,
    ) -> Result<S, Error> {
        match samples.sample(index) {
            Some(sample) => Ok(sample),
            None => Err(Error::ViewContractViolation),
        }
    }
}

const fn rounded_divide_u128(numerator: u128, denominator: NonZeroU128) -> u128 {
    let (quotient, remainder) = divide_u128(numerator, denominator);
    // Adding a `bool` avoids constant `+ 1` on `u128` (AVR llvm#240185).
    quotient + (remainder >= denominator.get() - remainder) as u128
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use super::*;
    use crate::BitIndex;
    use crate::feature_bank::periodicity::{
        HarmonicCorrelation, PeriodicityFeatures, PeriodicityPeak, PeriodicityResult,
        evaluate as evaluate_periodicity,
    };
    use crate::personality::{TowardZero, limb_operand_magnitude, personality_magnitude_32};
    use crate::sample::SampleWord;
    use crate::view::FunctionView;

    const TEST_MAX_LEN: usize = 128;
    const TEST_LAGS: usize = 24;
    const TEST_MIN_PERIOD: usize = 2;
    const TEST_MAX_PERIOD: usize = 12;

    struct Oracle {
        sum: i128,
        centered: std::vec::Vec<i128>,
        energy: i128,
        magnitude: u32,
    }

    fn build_oracle<S: SampleWord>(samples: &[S]) -> Oracle {
        let count = samples.len() as i128;
        let values: std::vec::Vec<i128> = samples.iter().map(|x| i128::from(x.to_i64())).collect();
        let sum: i128 = values.iter().sum();
        let centered: std::vec::Vec<i128> = values.iter().map(|x| count * x - sum).collect();
        let energy = centered.iter().map(|c| c * c).sum();
        let magnitude = values
            .iter()
            .map(|x| u32::try_from(x.unsigned_abs()).unwrap())
            .max()
            .unwrap_or(0);
        Oracle {
            sum,
            centered,
            energy,
            magnitude,
        }
    }

    impl Oracle {
        fn lag_product(&self, lag: usize) -> i128 {
            self.centered[..self.centered.len() - lag]
                .iter()
                .zip(&self.centered[lag..])
                .map(|(left, right)| left * right)
                .sum()
        }

        fn correlation_q30(&self, lag: usize) -> i32 {
            i32::try_from((self.lag_product(lag) << 30) / self.energy).unwrap()
        }

        fn gaussian_mi(&self, lag: usize) -> Result<f64, DynamicsUndefined> {
            if self.energy == 0 {
                return Err(DynamicsUndefined::ZeroVariance);
            }
            let rho = i128::from(self.correlation_q30(lag));
            let remainder = (1_i128 << 60) - rho * rho;
            Ok(0.5 * (60.0 - (remainder as f64).log2()) * 65_536.0)
        }

        fn periodicity(&self) -> PeriodicityResult {
            let len = self.centered.len();
            let last = TEST_MAX_PERIOD.min(len.saturating_sub(1));
            if TEST_MIN_PERIOD > last {
                return PeriodicityResult::InsufficientSamples;
            }
            if self.energy == 0 {
                return PeriodicityResult::ZeroVariance;
            }
            let strengths: std::vec::Vec<(usize, i32)> = (TEST_MIN_PERIOD..=last)
                .map(|lag| (lag, self.correlation_q30(lag)))
                .collect();
            let mut strongest: Option<(usize, i32)> = None;
            for &(lag, strength) in &strengths {
                if strength > 0 && strongest.is_none_or(|(_, best)| strength > best) {
                    strongest = Some((lag, strength));
                }
            }
            let first_local = strengths
                .windows(3)
                .find(|run| run[1].1 > run[0].1 && run[1].1 > run[2].1)
                .map(|run| run[1]);
            let first_harmonic = strongest
                .map(|(lag, _)| 2 * lag)
                .filter(|&lag| lag < len)
                .map(|lag| HarmonicCorrelation {
                    lag: lag_u8(lag),
                    correlation_q30: self.correlation_q30(lag),
                });
            let peak = |(lag, strength_q30): (usize, i32)| PeriodicityPeak {
                lag: lag_u8(lag),
                strength_q30,
            };
            PeriodicityResult::Defined(PeriodicityFeatures {
                strongest_positive: strongest.map(peak),
                first_local_maximum: first_local.map(peak),
                first_harmonic,
                evaluated_lags: lag_u8(strengths.len()),
                quality: Quality::Approximate,
            })
        }
    }

    fn assert_bound_contains(error: u128, bound: BinaryErrorBound32) {
        if bound.binary_exponent >= 0 {
            assert!(error <= u128::from(bound.numerator) << (bound.binary_exponent as u32));
        } else {
            assert!(
                error << bound.binary_exponent.unsigned_abs() <= u128::from(bound.numerator),
                "error={error}, bound={bound:?}"
            );
        }
    }

    fn deterministic_signal(len: usize) -> std::vec::Vec<i16> {
        let mut state = 0x6a09_e667_u32;
        (0..len)
            .map(|index| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 19) as i16)
                    .wrapping_sub(3_000)
                    .wrapping_add((index as i16 % 9) * 37)
            })
            .collect()
    }

    fn adversarial_windows<S: SampleWord>() -> std::vec::Vec<std::vec::Vec<S>> {
        let min = S::MIN.to_i64();
        let max = S::MAX.to_i64();
        let word = |value: i64| S::try_from_i64(value.clamp(min, max)).unwrap();
        let mid = min / 2 + max / 2;
        let mut out = std::vec::Vec::new();
        for len in [1_usize, 2, 3, 7, 31, 64, 127, 128] {
            out.push(std::vec![S::MIN; len]);
            out.push(std::vec![S::MAX; len]);
            out.push(std::vec![word(mid); len]);
            out.push(
                (0..len)
                    .map(|i| if i % 2 == 0 { S::MIN } else { S::MAX })
                    .collect(),
            );
            out.push(
                (0..len)
                    .map(|i| word(if i == len / 2 { mid + 1 } else { mid }))
                    .collect(),
            );
            out.push(
                (0..len)
                    .map(|i| if i == len / 3 { S::MAX } else { word(0) })
                    .collect(),
            );
            let step = ((max - min) / len as i64).max(1);
            out.push((0..len).map(|i| word(min + step * i as i64)).collect());
            out.push(
                (0..len)
                    .map(|i| {
                        if i < len / 2 {
                            word(mid + (i as i64 % 3))
                        } else {
                            word(max - (i as i64 % 5))
                        }
                    })
                    .collect(),
            );
            let mut state = 0x9e37_79b9_u32 ^ len as u32;
            out.push(
                (0..len)
                    .map(|_| {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        word(min + (i64::from(state) % (max - min + 1).min(i64::from(u32::MAX))))
                    })
                    .collect(),
            );
            out.push(
                (0..len)
                    .map(|i| word(mid + [0, 2, 3, 1, -2, -3, -1][i % 7]))
                    .collect(),
            );
        }
        out
    }

    fn mi_bits(points: &[GaussianMiPoint]) -> std::vec::Vec<Result<u32, DynamicsUndefined>> {
        points
            .iter()
            .map(|point| point.value.map(|value| value.to_bits()))
            .collect()
    }

    fn admitted_32<S: PersonalityWord>(magnitude: u32) -> bool {
        magnitude <= personality_magnitude_32::<S>()
            && (magnitude == 0 || TEST_MAX_LEN as u64 * u64::from(magnitude) <= i32::MAX as u64)
    }

    fn check_exact_word<S: PersonalityWord + WindowWord>(
        samples: &[S],
        exact: &Oracle,
    ) -> std::vec::Vec<Result<u32, DynamicsUndefined>> {
        let profile = GaussianMiProfile::<TEST_MAX_LEN, TEST_LAGS, S>::default();
        let mut workspace = GaussianMiWorkspace::<TEST_MAX_LEN, TEST_LAGS, S>::default();
        let curve = profile.evaluate(samples, &mut workspace).unwrap();
        assert_eq!(curve.points.len(), TEST_LAGS.min(samples.len() - 1));
        assert_eq!(curve.quality, Quality::Approximate);
        for (offset, point) in curve.points.iter().enumerate() {
            let lag = offset + 1;
            assert_eq!(usize::from(point.lag.get()), lag);
            match (point.value, exact.gaussian_mi(lag)) {
                (Ok(value), Ok(expected)) => {
                    assert!((f64::from(value.to_bits()) - expected).abs() < 1.0);
                }
                (actual, expected) => assert_eq!(actual.err(), expected.err()),
            }
        }
        let values = mi_bits(curve.points);
        let minimum = values
            .windows(3)
            .position(|run| match *run {
                [Ok(left), Ok(middle), Ok(right)] => middle < left && middle < right,
                _ => false,
            })
            .map(|start| start + 2);
        assert_eq!(
            curve.first_local_minimum.map(|lag| usize::from(lag.get())),
            minimum
        );
        values
    }

    fn check_bounded_word<S: PersonalityWord>(
        samples: &[S],
        exact: &Oracle,
        curve: &[Result<u32, DynamicsUndefined>],
    ) -> bool {
        let profile = BoundedRetainedCaptureProfile::<
            TEST_MAX_LEN,
            TEST_LAGS,
            TEST_MIN_PERIOD,
            TEST_MAX_PERIOD,
            S,
        >::new(exact.magnitude);
        let centered_bound = 2 * TEST_MAX_LEN as u128 * u128::from(exact.magnitude);
        if centered_bound * centered_bound * TEST_MAX_LEN as u128 > i64::MAX as u128 {
            assert_eq!(profile, Err(Error::PrecisionBudgetExceeded));
            return false;
        }
        let profile = profile.unwrap();
        assert_eq!(profile.plan().maximum_sample_magnitude(), exact.magnitude);
        let mut workspace = BlockGaussianMiWorkspace::<TEST_LAGS>::default();
        let result = profile.evaluate(samples, &mut workspace).unwrap();
        assert_eq!(result.variance.samples.get() as usize, samples.len());
        assert_eq!(i128::from(result.variance.mean.numerator), exact.sum);
        assert_eq!(i128::from(result.variance.centered_energy), exact.energy);
        assert_eq!(result.periodicity.result, exact.periodicity());
        assert_eq!(mi_bits(result.gaussian_mi.curve.points), curve);
        true
    }

    fn check_limb_word<S: PersonalityWord>(
        samples: &[S],
        exact: &Oracle,
        curve: &[Result<u32, DynamicsUndefined>],
    ) -> bool {
        let profile = LimbRetainedCaptureProfile::<
            TEST_MAX_LEN,
            TEST_LAGS,
            TEST_MIN_PERIOD,
            TEST_MAX_PERIOD,
            S,
        >::new(exact.magnitude);
        if !admitted_32::<S>(exact.magnitude) {
            assert_eq!(profile, Err(Error::InvalidConfiguration));
            return false;
        }
        let profile = profile.unwrap();
        assert_eq!(profile.maximum_sample_magnitude(), exact.magnitude);
        let mut workspace = BlockGaussianMiWorkspace::<TEST_LAGS>::new();
        let result = profile.evaluate(samples, &mut workspace);
        let operand_max = i128::from(limb_operand_magnitude::<S>());
        let operand_min = -operand_max - 1;
        if exact
            .centered
            .iter()
            .any(|&c| c < operand_min || c > operand_max)
        {
            assert_eq!(result.err(), Some(Error::PrecisionBudgetExceeded));
            assert_eq!(workspace, BlockGaussianMiWorkspace::new());
            return false;
        }
        let result = result.unwrap();
        assert_eq!(i128::from(result.variance.mean.numerator), exact.sum);
        let energy = result.variance.centered_energy;
        assert_eq!(
            i128::from(energy.low) | (i128::from(energy.high) << 32),
            exact.energy
        );
        assert_eq!(result.periodicity.result, exact.periodicity());
        assert_eq!(mi_bits(result.gaussian_mi.curve.points), curve);
        true
    }

    fn check_block_word<const BITS: u32, R: BinaryShiftRounding, S: PersonalityWord>(
        samples: &[S],
        exact: &Oracle,
        curve: &[Result<u32, DynamicsUndefined>],
    ) -> bool {
        let gaussian =
            BlockGaussianMiProfile::<TEST_MAX_LEN, TEST_LAGS, BITS, R, S>::new(exact.magnitude);
        let capture = BlockRetainedCaptureProfile::<
            TEST_MAX_LEN,
            TEST_LAGS,
            TEST_MIN_PERIOD,
            TEST_MAX_PERIOD,
            BITS,
            R,
            S,
        >::new(exact.magnitude, BlockPrecisionPolicy::unrestricted());
        let observed = ObservedBlockRetainedCaptureProfile::<
            TEST_MAX_LEN,
            TEST_LAGS,
            TEST_MIN_PERIOD,
            TEST_MAX_PERIOD,
            BITS,
            R,
            S,
        >::new(exact.magnitude, BlockPrecisionPolicy::unrestricted());
        if !admitted_32::<S>(exact.magnitude) {
            assert_eq!(gaussian.err(), Some(Error::InvalidConfiguration));
            assert_eq!(capture.err(), Some(Error::InvalidConfiguration));
            assert_eq!(observed.err(), Some(Error::InvalidConfiguration));
            return false;
        }
        let (gaussian, capture, observed) =
            (gaussian.unwrap(), capture.unwrap(), observed.unwrap());
        let mut workspace = BlockGaussianMiWorkspace::<TEST_LAGS>::new();
        let gaussian_eval = gaussian.evaluate(samples, &mut workspace);
        let lossless = gaussian.scale_plan().is_lossless();
        if let Err(Error::PrecisionBudgetExceeded) = gaussian_eval {
            // Lossy block scaling rounded a non-constant signal's centered energy to zero.
            assert!(exact.energy > 0 && !lossless);
            assert_eq!(workspace, BlockGaussianMiWorkspace::new());
            assert_eq!(
                capture.evaluate(samples, &mut workspace).err(),
                Some(Error::PrecisionBudgetExceeded)
            );
            assert_eq!(workspace, BlockGaussianMiWorkspace::new());
            let mut obs_ws = BlockGaussianMiWorkspace::<TEST_LAGS>::new();
            let obs_res = observed.evaluate(samples, &mut obs_ws).unwrap();
            let energy = obs_res.variance.centered_energy;
            let represented = i128::from(energy.significand) << energy.binary_exponent;
            assert_bound_contains(
                (exact.energy - represented).unsigned_abs(),
                energy.absolute_error,
            );
            return true;
        }
        let evaluation = gaussian_eval.unwrap();
        if lossless {
            assert_eq!(mi_bits(evaluation.curve.points), curve);
        } else {
            assert_eq!(evaluation.curve.points.len(), curve.len());
        }

        let window = block_centered_window_with_plan::<BITS, R, S, _>(
            samples,
            gaussian.maximum_sample_magnitude(),
            gaussian.scale_plan(),
        )
        .unwrap();
        let mut largest = 0_u32;
        for lag in 1..=evaluation.curve.points.len() {
            let correlation = window.correlation(lag_u32(lag_u8(lag))).unwrap();
            let product = correlation.centered_product;
            let represented = i128::from(product.significand) << product.binary_exponent;
            assert_bound_contains(
                (exact.lag_product(lag) - represented).unsigned_abs(),
                product.absolute_error,
            );
            largest = largest.max(product.absolute_error.numerator);
        }
        assert_eq!(evaluation.maximum_product_error.numerator, largest);
        let gaussian_points = mi_bits(evaluation.curve.points);

        let mut obs_ws = BlockGaussianMiWorkspace::<TEST_LAGS>::new();
        for (result, fixed) in [
            (capture.evaluate(samples, &mut workspace).unwrap(), true),
            (observed.evaluate(samples, &mut obs_ws).unwrap(), false),
        ] {
            let energy = result.variance.centered_energy;
            let represented = i128::from(energy.significand) << energy.binary_exponent;
            assert_bound_contains(
                (exact.energy - represented).unsigned_abs(),
                energy.absolute_error,
            );
            assert_eq!(i128::from(result.variance.mean.numerator), exact.sum);
            if fixed {
                assert_eq!(mi_bits(result.gaussian_mi.curve.points), gaussian_points);
            }
            if lossless || (!fixed && result.periodicity.artifact.plan().is_lossless()) {
                assert_eq!(result.periodicity.result, exact.periodicity());
                assert_eq!(mi_bits(result.gaussian_mi.curve.points), curve);
            } else {
                assert_eq!(
                    matches!(
                        result.periodicity.result,
                        PeriodicityResult::InsufficientSamples
                    ),
                    matches!(exact.periodicity(), PeriodicityResult::InsufficientSamples)
                );
            }
        }
        true
    }

    fn check_embedding_word<S: PersonalityWord>(samples: &[S], delay: usize) -> bool {
        let profile = DelayEmbeddingProfile::<TEST_MAX_LEN, S>::new(delay).unwrap();
        assert_eq!(usize::from(profile.delay().get()), delay);
        let mut workspace = DelayEmbeddingWorkspace::<TEST_MAX_LEN>::default();
        let evaluation = profile.evaluate(samples, &mut workspace).unwrap();
        match evaluation {
            DelayEmbeddingEvaluation::Undefined(reason) => {
                assert!(samples.len() < delay + 2);
                assert_eq!(reason, DynamicsUndefined::InsufficientSamples);
                assert_eq!(workspace, DelayEmbeddingWorkspace::new());
                false
            }
            DelayEmbeddingEvaluation::Defined(snapshot) => {
                assert!(samples.len() >= delay + 2);
                assert_eq!(usize::from(snapshot.delay.get()), delay);
                let val = |idx: usize| i128::from(samples[idx].to_i64());
                let distances: std::vec::Vec<u128> = (0..samples.len() - delay - 1)
                    .map(|i| {
                        let dx = (val(i + 1) - val(i)).unsigned_abs();
                        let dy = (val(i + delay + 1) - val(i + delay)).unsigned_abs();
                        ((dx * dx + dy * dy) << 32).isqrt()
                    })
                    .collect();
                let produced: std::vec::Vec<u128> = snapshot
                    .distances_q16
                    .iter()
                    .map(|&d| u128::from(d))
                    .collect();
                assert_eq!(produced, distances);
                let count = distances.len() as u128;
                let sum: u128 = distances.iter().sum();
                let squares: u128 = distances.iter().map(|d| d * d).sum();
                assert_eq!(u128::from(snapshot.distance_sum_q16), sum);
                assert_eq!(snapshot.distance_square_sum_q32, squares);
                assert_eq!(
                    u128::from(snapshot.minimum_q16),
                    *distances.iter().min().unwrap()
                );
                assert_eq!(
                    u128::from(snapshot.maximum_q16),
                    *distances.iter().max().unwrap()
                );
                assert_eq!(
                    snapshot.zero_distances as usize,
                    distances.iter().filter(|&&d| d == 0).count()
                );
                assert_eq!(u128::from(snapshot.mean_q16.numerator), sum);
                assert_eq!(u128::from(snapshot.mean_q16.denominator.get()), count);
                let expected = if sum == 0 {
                    Err(DynamicsUndefined::ZeroPath)
                } else {
                    let num =
                        ((count * squares) as i128 - 2 * (sum * sum) as i128).unsigned_abs() << 16;
                    let den = sum * sum;
                    Ok(u32::try_from(num / den + u128::from(2 * (num % den) >= den)).unwrap())
                };
                assert_eq!(
                    snapshot.exponential_shape_discrepancy.map(|v| v.to_bits()),
                    expected
                );
                true
            }
        }
    }

    fn verify_word<S: PersonalityWord + WindowWord>() {
        let mut admitted = [0_usize; 7];
        for samples in adversarial_windows::<S>() {
            let exact = build_oracle(&samples);
            let curve = check_exact_word(&samples, &exact);
            let hits = [
                check_bounded_word(&samples, &exact, &curve),
                check_limb_word(&samples, &exact, &curve),
                check_block_word::<16, NearestTiesAway, S>(&samples, &exact, &curve),
                check_block_word::<8, TowardZero, S>(&samples, &exact, &curve),
                check_embedding_word(&samples, 1),
                check_embedding_word(&samples, 5),
                curve.iter().any(Result::is_ok),
            ];
            for (count, hit) in admitted.iter_mut().zip(hits) {
                *count += usize::from(hit);
            }
        }
        assert!(admitted.iter().all(|&c| c > 0), "{admitted:?}");
    }

    #[test]
    fn all_six_words_match_exact_oracles_and_personality_bounds() {
        verify_word::<i8>();
        verify_word::<i16>();
        verify_word::<i32>();
        verify_word::<u8>();
        verify_word::<u16>();
        verify_word::<u32>();
    }

    #[test]
    fn gaussian_mi_metamorphisms_read_counts_and_shared_artifacts_hold() {
        let base: std::vec::Vec<i16> = (0..48)
            .map(|i| ((i * i * 5 + i * 13) % 101) as i16 - 50)
            .collect();
        let offset: std::vec::Vec<_> = base.iter().map(|s| s + 7_000).collect();
        let negated: std::vec::Vec<_> = base.iter().map(|s| -*s).collect();
        let scaled: std::vec::Vec<_> = base.iter().map(|s| s * 17).collect();
        let eval = |s: &[i16]| {
            let p = GaussianMiProfile::<64, 16, i16>::new();
            let mut ws = GaussianMiWorkspace::new();
            mi_bits(p.evaluate(s, &mut ws).unwrap().points)
        };
        assert_eq!(eval(&base), eval(&offset));
        assert_eq!(eval(&base), eval(&negated));
        assert_eq!(eval(&base), eval(&scaled));

        // Cross-word power-of-two scaling is bit-identical across exact widths.
        let base8: std::vec::Vec<i8> = (0..48_i32)
            .map(|i| i8::try_from((i * i * 5 + i * 13) % 101 - 50).unwrap())
            .collect();
        let wide16: std::vec::Vec<i16> = base8.iter().map(|&x| i16::from(x) << 8).collect();
        let wide32: std::vec::Vec<i32> = base8.iter().map(|&x| i32::from(x) << 24).collect();
        let g8 = GaussianMiProfile::<64, 16, i8>::new();
        let g32 = GaussianMiProfile::<64, 16, i32>::new();
        let c8 = mi_bits(
            g8.evaluate(base8.as_slice(), &mut GaussianMiWorkspace::new())
                .unwrap()
                .points,
        );
        let c32 = mi_bits(
            g32.evaluate(wide32.as_slice(), &mut GaussianMiWorkspace::new())
                .unwrap()
                .points,
        );
        assert_eq!(c8, eval(&wide16));
        assert_eq!(c8, c32);

        // Observed view reads match exact and fixed-block capture requirements.
        let samples = deterministic_signal(64);
        let reads = Cell::new(0_usize);
        let view = FunctionView::new(samples.len(), |idx| {
            reads.set(reads.get() + 1);
            samples.get(idx).copied()
        });
        let gmi = GaussianMiProfile::<64, 11, i16>::new();
        let mut g_ws = GaussianMiWorkspace::new();
        gmi.evaluate(&view, &mut g_ws).unwrap();
        assert_eq!(
            reads.get(),
            gmi.requirements(samples.len()).unwrap().sample_reads
        );

        reads.set(0);
        let cap = BlockRetainedCaptureProfile::<64, 12, 2, 12, 10, NearestTiesAway, i16>::new(
            6_000,
            BlockPrecisionPolicy::at_most_shift(BitIndex::<i32>::new(12).unwrap()),
        )
        .unwrap();
        assert_eq!(
            cap.gaussian_descriptor().block_scale,
            Some(cap.scale_plan().descriptor::<NearestTiesAway>())
        );
        let mut b_ws = BlockGaussianMiWorkspace::new();
        let cap_res = cap.evaluate(&view, &mut b_ws).unwrap();
        assert_eq!(cap_res.gaussian_mi.centered.plan(), cap.scale_plan());
        assert_eq!(cap_res.periodicity.artifact.plan(), cap.scale_plan());
        assert_eq!(
            cap_res.variance.centered_energy,
            cap_res.gaussian_mi.centered.energy()
        );
        assert!(
            reads.get()
                <= cap
                    .requirements(samples.len())
                    .unwrap()
                    .maximum_sample_reads
        );

        // Observed-window scaling avoids 8-bit fixed-envelope underflow on `narrow_offset` and
        // uses a smaller shift than 12-bit fixed scaling.
        let fixed8 = BlockRetainedCaptureProfile::<128, 12, 2, 12, 8, NearestTiesAway, i16>::new(
            32_768,
            BlockPrecisionPolicy::unrestricted(),
        )
        .unwrap();
        let fixed12 = BlockRetainedCaptureProfile::<128, 12, 2, 12, 12, NearestTiesAway, i16>::new(
            32_768,
            BlockPrecisionPolicy::unrestricted(),
        )
        .unwrap();
        let obs =
            ObservedBlockRetainedCaptureProfile::<128, 12, 2, 12, 8, NearestTiesAway, i16>::new(
                32_768,
                BlockPrecisionPolicy::at_most_shift(BitIndex::<i32>::new(8).unwrap()),
            )
            .unwrap();
        assert_eq!(obs.maximum_sample_magnitude(), 32_768);
        assert_eq!(obs.precision().maximum_binary_shift().get(), 8);
        assert_eq!(obs.gaussian_descriptor().block_scale, None);
        let narrow_offset: std::vec::Vec<i16> = (0..128)
            .map(|i| 30_000 + (((i * 17 + i * i) % 13) as i16 - 6) * 20)
            .collect();
        let mut fw = BlockGaussianMiWorkspace::new();
        let mut ow = BlockGaussianMiWorkspace::new();
        assert_eq!(
            fixed8.evaluate(narrow_offset.as_slice(), &mut fw),
            Err(Error::PrecisionBudgetExceeded)
        );
        let fr = fixed12.evaluate(narrow_offset.as_slice(), &mut fw).unwrap();
        let or = obs.evaluate(narrow_offset.as_slice(), &mut ow).unwrap();
        assert!(
            or.gaussian_mi.centered.plan().binary_shift().get()
                < fr.gaussian_mi.centered.plan().binary_shift().get()
        );

        // Exact bounded and limb descriptors and oracle parity.
        let bounded = BoundedRetainedCaptureProfile::<128, 12, 2, 12, i16>::new(32_768).unwrap();
        let limb = LimbRetainedCaptureProfile::<128, 12, 2, 12, i16>::new(32_768).unwrap();
        assert!(bounded.gaussian_descriptor().arithmetic.exact);
        assert_eq!(
            bounded.gaussian_descriptor().arithmetic.maximum_samples,
            Some(128)
        );
        assert!(limb.gaussian_descriptor().arithmetic.exact);
        assert_eq!(
            bounded.requirements(128).unwrap().result_bytes,
            size_of::<BoundedRetainedCaptureEvaluation<'static>>()
        );
        assert_eq!(
            limb.requirements(128).unwrap().result_bytes,
            size_of::<LimbRetainedCaptureEvaluation<'static>>()
        );
        let exact_per = evaluate_periodicity::<2, 12, i16>(narrow_offset.as_slice()).unwrap();
        assert_eq!(
            bounded
                .evaluate(narrow_offset.as_slice(), &mut fw)
                .unwrap()
                .periodicity
                .result,
            exact_per
        );
        assert_eq!(
            limb.evaluate(narrow_offset.as_slice(), &mut ow)
                .unwrap()
                .periodicity
                .result,
            exact_per
        );
    }

    #[test]
    fn configuration_envelopes_artifact_checks_and_transactional_errors_hold() {
        type BGmi<const M: usize, const L: usize, const B: u32, S> =
            BlockGaussianMiProfile<M, L, B, NearestTiesAway, S>;
        type BCap<
            const M: usize,
            const L: usize,
            const P0: usize,
            const P1: usize,
            const B: u32,
            S,
        > = BlockRetainedCaptureProfile<M, L, P0, P1, B, NearestTiesAway, S>;
        type Obs<
            const M: usize,
            const L: usize,
            const P0: usize,
            const P1: usize,
            const B: u32,
            S,
        > = ObservedBlockRetainedCaptureProfile<M, L, P0, P1, B, NearestTiesAway, S>;
        type Bnd<const M: usize, const L: usize, const P0: usize, const P1: usize, S> =
            BoundedRetainedCaptureProfile<M, L, P0, P1, S>;
        type Lmb<const M: usize, const L: usize, const P0: usize, const P1: usize, S> =
            LimbRetainedCaptureProfile<M, L, P0, P1, S>;

        let any = BlockPrecisionPolicy::unrestricted();
        let lossless = BlockPrecisionPolicy::lossless();

        // Invalid dimensions, significand bits, period bounds, and envelopes.
        assert_eq!(
            BGmi::<8, 8, 12, i16>::new(100),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BGmi::<8, 2, 1, i16>::new(100),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BGmi::<8, 2, 17, i16>::new(100),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BGmi::<32, 8, 16, i32>::new_with_precision(1 << 20, lossless),
            Err(Error::PrecisionBudgetExceeded)
        );
        assert_eq!(
            BCap::<32, 8, 0, 8, 12, i16>::new(100, any),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BCap::<32, 8, 9, 8, 12, i16>::new(100, any),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            BCap::<32, 8, 2, 8, 10, i16>::new(6_000, lossless),
            Err(Error::PrecisionBudgetExceeded)
        );
        assert_eq!(
            Obs::<32, 8, 0, 8, 12, i16>::new(100, any),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            Obs::<32, 8, 2, 8, 1, i16>::new(100, any),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            Obs::<32, 8, 2, 8, 17, i16>::new(100, any),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            Bnd::<32, 8, 0, 8, i16>::new(100),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            Bnd::<32, 8, 2, 8, i8>::new(129),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            Bnd::<32, 8, 2, 8, i32>::new(1 << 23),
            Err(Error::PrecisionBudgetExceeded)
        );
        assert!(Bnd::<32, 8, 2, 8, i32>::new((1 << 23) - 1).is_ok());
        assert_eq!(
            Lmb::<32, 8, 0, 8, i16>::new(100),
            Err(Error::InvalidConfiguration)
        );
        let widest32 = i32::MAX as u32 / 32;
        assert!(BGmi::<32, 8, 12, i32>::new(widest32).is_ok());
        assert_eq!(
            BGmi::<32, 8, 12, i32>::new(widest32 + 1),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            DelayEmbeddingProfile::<0, i16>::new(1),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            DelayEmbeddingProfile::<2, i16>::new(1),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            DelayEmbeddingProfile::<129, i16>::new(1),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            DelayEmbeddingProfile::<8, i16>::new(0),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            DelayEmbeddingProfile::<8, i16>::new(7),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            DelayEmbeddingProfile::<8, i16>::new(8),
            Err(Error::InvalidConfiguration)
        );
        let emb_edge = DelayEmbeddingProfile::<8, i16>::new(6).unwrap();
        let mut edge_ws = DelayEmbeddingWorkspace::<8>::new();
        assert!(matches!(
            emb_edge
                .evaluate(&[0_i16, 1, 2, 3, 4, 5, 6, 7][..], &mut edge_ws)
                .unwrap(),
            DelayEmbeddingEvaluation::Defined(s) if s.distances_q16.len() == 1
        ));

        // Requirements empty and over-capacity errors.
        let gmi = GaussianMiProfile::<16, 4, i16>::new();
        assert_eq!(gmi.requirements(0), Err(Error::EmptyInput));
        assert_eq!(gmi.requirements(17), Err(Error::CapacityExceeded));
        let emb = DelayEmbeddingProfile::<16, i16>::new(3).unwrap();
        assert_eq!(emb.requirements(0), Err(Error::EmptyInput));
        assert_eq!(emb.requirements(17), Err(Error::CapacityExceeded));
        let bcap = BCap::<16, 4, 2, 8, 12, i16>::new(1_000, any).unwrap();
        assert_eq!(bcap.requirements(0), Err(Error::EmptyInput));
        assert_eq!(bcap.requirements(17), Err(Error::CapacityExceeded));

        // `BlockGaussianMiProfile::evaluate_with_artifact` rejects mismatched plans, oversized
        // windows, and lag counts above `LAGS`.
        let p_a = BGmi::<8, 4, 12, i16>::new(500).unwrap();
        assert_eq!(
            p_a.requirements(8).unwrap().result_bytes,
            size_of::<BlockGaussianMiEvaluation<'static, 12, NearestTiesAway>>()
        );
        let p_b = BGmi::<16, 4, 12, i16>::new(500).unwrap();
        let p_c = BGmi::<8, 4, 12, i16>::new(1_000).unwrap();
        let s10 = [10_i16, -20, 30, -40, 50, -60, 70, -80, 90, -100];
        let mut ws = BlockGaussianMiWorkspace::<4>::new();
        let w_b = block_centered_window_with_plan::<12, NearestTiesAway, i16, _>(
            &s10[..],
            500,
            p_b.scale_plan(),
        )
        .unwrap();
        assert_eq!(
            p_a.evaluate_with_artifact(w_b, &mut ws, 4),
            Err(Error::InvalidConfiguration)
        );
        let w_c = block_centered_window_with_plan::<12, NearestTiesAway, i16, _>(
            &s10[..8],
            1_000,
            p_c.scale_plan(),
        )
        .unwrap();
        assert_eq!(
            p_a.evaluate_with_artifact(w_c, &mut ws, 4),
            Err(Error::InvalidConfiguration)
        );
        let w_a = block_centered_window_with_plan::<12, NearestTiesAway, i16, _>(
            &s10[..8],
            500,
            p_a.scale_plan(),
        )
        .unwrap();
        assert_eq!(
            p_a.evaluate_with_artifact(w_a, &mut ws, 5),
            Err(Error::InvalidConfiguration)
        );
        let plan_same = BlockScalePlan::<12>::new(8 * 500 * 2, 8).unwrap();
        let p_small = BGmi::<4, 2, 12, i16>::new(500).unwrap();
        assert!(same_block_plan(p_a.scale_plan(), plan_same));
        assert!(!same_block_plan(p_a.scale_plan(), p_small.scale_plan()));

        // Transactional workspace preservation on `ViewContractViolation` and envelope failures.
        struct BrokenView<'a, S> {
            samples: &'a [S],
            broken: usize,
        }
        impl<S: SampleWord> SampleView<S> for BrokenView<'_, S> {
            fn len(&self) -> usize {
                self.samples.len()
            }
            fn sample(&self, index: usize) -> Option<S> {
                if index == self.broken {
                    None
                } else {
                    self.samples.get(index).copied()
                }
            }
        }
        let good = deterministic_signal(16);
        let broken = BrokenView {
            samples: &good,
            broken: 15,
        };
        let mut g_ws = GaussianMiWorkspace::<16, 4, i16>::new();
        gmi.evaluate(good.as_slice(), &mut g_ws).unwrap();
        let g_before = g_ws.clone();
        assert_eq!(
            gmi.evaluate(&broken, &mut g_ws),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(g_ws, g_before);

        let mut b_ws = BlockGaussianMiWorkspace::<4>::new();
        p_b.evaluate(&s10[..], &mut b_ws).unwrap();
        let b_before = b_ws.clone();
        let broken10 = BrokenView {
            samples: &s10,
            broken: 9,
        };
        assert_eq!(
            p_b.evaluate(&broken10, &mut b_ws),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(b_ws, b_before);
        let narrow_block = BGmi::<16, 4, 12, i16>::new(50).unwrap();
        assert_eq!(
            narrow_block.evaluate(&s10[..], &mut b_ws),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(b_ws, b_before);

        let mut e_ws = DelayEmbeddingWorkspace::<16>::new();
        emb.evaluate(good.as_slice(), &mut e_ws).unwrap();
        let e_before = e_ws.clone();
        assert_eq!(
            emb.evaluate(&broken, &mut e_ws),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(e_ws, e_before);

        // Embedding offset/sign invariance, scale stability, and bit formulas.
        assert_eq!(embedding_distance_bits(32), 49);
        assert_eq!(embedding_shape_bits(32), 127);
        assert!(embedding_admits_bits(32));
        assert!(!embedding_admits_bits(33));
        let base_e: std::vec::Vec<i16> = (0..40)
            .map(|i| ((i * i * 3 + i * 19) % 89) as i16 - 44)
            .collect();
        let emb_p = DelayEmbeddingProfile::<64, i16>::new(5).unwrap();
        let shape_of = |s: &[i16]| {
            let mut ws = DelayEmbeddingWorkspace::new();
            let mut out = None;
            if let DelayEmbeddingEvaluation::Defined(snap) = emb_p.evaluate(s, &mut ws).unwrap() {
                out = Some(snap.exponential_shape_discrepancy.unwrap().to_bits());
            }
            out.unwrap()
        };
        let base_shape = shape_of(&base_e);
        assert_eq!(
            shape_of(
                &base_e
                    .iter()
                    .map(|s| s + 1_000)
                    .collect::<std::vec::Vec<_>>()
            ),
            base_shape
        );
        assert_eq!(
            shape_of(&base_e.iter().map(|s| -*s).collect::<std::vec::Vec<_>>()),
            base_shape
        );
        let scaled_shape = shape_of(&base_e.iter().map(|s| s * 8).collect::<std::vec::Vec<_>>());
        assert!((i64::from(scaled_shape) - i64::from(base_shape)).abs() <= 1);
    }

    #[test]
    fn gaussian_helpers_and_double_word_log_cover_all_boundaries() {
        assert_eq!(
            gaussian_mi_point(NonZeroU8::MIN, 1 << 30).unwrap().value,
            Err(DynamicsUndefined::PerfectDependence)
        );
        assert_eq!(
            gaussian_mi_point(NonZeroU8::MIN, -(1 << 30)).unwrap().value,
            Err(DynamicsUndefined::PerfectDependence)
        );
        for beyond in [(1 << 30) + 1, -(1 << 30) - 1, i32::MIN] {
            assert_eq!(
                gaussian_mi_point(NonZeroU8::MIN, beyond),
                Err(Error::InvalidConfiguration)
            );
        }
        assert_eq!(
            gaussian_mi_point(NonZeroU8::MIN, 0).unwrap().value,
            Ok(U16F16::from_bits(0))
        );
        assert!(
            gaussian_mi_point(NonZeroU8::MIN, (1 << 30) - 1)
                .unwrap()
                .value
                .is_ok_and(|v| v > U16F16::from_bits(0))
        );

        // Exercise every shift branch in `log2_q16_double_word` and `double_word_shr_to_u32`.
        assert_eq!(log2_q16_double_word(DoubleWord32 { low: 0, high: 0 }), 0);
        assert_eq!(log2_q16_double_word(DoubleWord32 { low: 1, high: 0 }), 0);
        assert_eq!(
            log2_q16_double_word(DoubleWord32 { low: 2, high: 0 }),
            1 << 16
        );
        assert_eq!(
            log2_q16_double_word(DoubleWord32 {
                low: 1 << 31,
                high: 0,
            }),
            31 << 16
        );
        assert_eq!(
            log2_q16_double_word(DoubleWord32 { low: 0, high: 1 }),
            32 << 16
        );
        assert_eq!(
            log2_q16_double_word(DoubleWord32 {
                low: 0,
                high: 1 << 31,
            }),
            63 << 16
        );
        assert_eq!(
            log2_q16_double_word(DoubleWord32 {
                low: u32::MAX,
                high: u32::MAX,
            }),
            (63 << 16) | 0xffff
        );
    }

    #[test]
    fn crossover_profiles_cover_oracles_degenerate_paths_and_overflow_guards() {
        let scales = [1_usize, 2, 4, 8, 16, 32];
        let dfa_points: [DfaScalePoint; 6] = core::array::from_fn(|i| {
            let x = i as u32;
            let y = if x <= 2 { x } else { 2 * x - 3 };
            DfaScalePoint {
                scale: scales[i],
                squared_fluctuation_numerator: 1_u128 << (2 * y),
                squared_fluctuation_denominator: 1,
                usable: true,
            }
        });
        let hurst_points: [HurstScalePoint; 6] = core::array::from_fn(|i| {
            let x = i as u32;
            let y = if x <= 2 { x } else { 2 * x - 3 };
            HurstScalePoint {
                scale: scales[i],
                mean_rescaled_range_q16: (1_u64 << y) << 16,
                valid_blocks: 2,
                usable: true,
            }
        });
        let profile = FluctuationCrossoverProfile::<6>::default();
        assert_eq!(profile.requirements().unwrap().candidate_splits, 3);
        assert_eq!(profile.requirements().unwrap().point_visits, 24);
        assert_eq!(
            profile.requirements().unwrap().logarithm_refinement_steps,
            6 * 48
        );
        assert_eq!(
            FluctuationCrossoverProfile::<{ usize::MAX }>::new().requirements(),
            Err(Error::Overflow)
        );
        assert_ne!(
            profile.dfa_descriptor().source,
            profile.rescaled_range_descriptor().source
        );

        let expected_xover = FluctuationCrossoverEvaluation::Defined(FluctuationCrossover {
            low_scale_end: 4,
            high_scale_start: 8,
            low_slope: I16F16::from_bits(1 << 16),
            high_slope: I16F16::from_bits(2 << 16),
            combined_residual_q32: 0,
            residual_reduction: U16F16::from_bits(1 << 16),
            usable_points: 6,
            quality: Quality::Approximate,
        });
        assert_eq!(profile.evaluate_dfa(&dfa_points).unwrap(), expected_xover);
        assert_eq!(
            profile.evaluate_rescaled_range(&hurst_points).unwrap(),
            expected_xover
        );

        // Unusable slots are skipped; fewer than four usable slots yields `InsufficientScales`.
        let mut sparse_dfa = dfa_points;
        sparse_dfa[0].usable = false;
        sparse_dfa[1].usable = false;
        sparse_dfa[2].usable = false;
        assert_eq!(
            profile.evaluate_dfa(&sparse_dfa),
            Ok(FluctuationCrossoverEvaluation::Undefined(
                DynamicsUndefined::InsufficientScales
            ))
        );
        let mut sparse_hurst = hurst_points;
        sparse_hurst[0].usable = false;
        sparse_hurst[1].usable = false;
        sparse_hurst[2].usable = false;
        assert_eq!(
            profile.evaluate_rescaled_range(&sparse_hurst),
            Ok(FluctuationCrossoverEvaluation::Undefined(
                DynamicsUndefined::InsufficientScales
            ))
        );

        // Malformed usable points (zero/duplicate/decreasing scale, zero value, or zero blocks) are rejected.
        let mut bad_dfa = dfa_points;
        bad_dfa[0].scale = 0;
        assert_eq!(
            profile.evaluate_dfa(&bad_dfa),
            Err(Error::InvalidConfiguration)
        );
        bad_dfa = dfa_points;
        bad_dfa[1].scale = bad_dfa[0].scale;
        assert_eq!(
            profile.evaluate_dfa(&bad_dfa),
            Err(Error::InvalidConfiguration)
        );
        bad_dfa = dfa_points;
        bad_dfa[1].squared_fluctuation_numerator = 0;
        assert_eq!(
            profile.evaluate_dfa(&bad_dfa),
            Err(Error::InvalidConfiguration)
        );
        bad_dfa = dfa_points;
        bad_dfa[1].squared_fluctuation_denominator = 0;
        assert_eq!(
            profile.evaluate_dfa(&bad_dfa),
            Err(Error::InvalidConfiguration)
        );
        bad_dfa = dfa_points;
        bad_dfa.swap(2, 3);
        assert_eq!(
            profile.evaluate_dfa(&bad_dfa),
            Err(Error::InvalidConfiguration)
        );

        let mut bad_hurst = hurst_points;
        bad_hurst[0].scale = 0;
        assert_eq!(
            profile.evaluate_rescaled_range(&bad_hurst),
            Err(Error::InvalidConfiguration)
        );
        bad_hurst = hurst_points;
        bad_hurst[1].scale = bad_hurst[0].scale;
        assert_eq!(
            profile.evaluate_rescaled_range(&bad_hurst),
            Err(Error::InvalidConfiguration)
        );
        bad_hurst = hurst_points;
        bad_hurst[1].mean_rescaled_range_q16 = 0;
        assert_eq!(
            profile.evaluate_rescaled_range(&bad_hurst),
            Err(Error::InvalidConfiguration)
        );
        bad_hurst = hurst_points;
        bad_hurst[1].valid_blocks = 0;
        assert_eq!(
            profile.evaluate_rescaled_range(&bad_hurst),
            Err(Error::InvalidConfiguration)
        );
        bad_hurst = hurst_points;
        bad_hurst.swap(2, 3);
        assert_eq!(
            profile.evaluate_rescaled_range(&bad_hurst),
            Err(Error::InvalidConfiguration)
        );

        // Losing split with a slope outside `I16F16` does not abort a better representable split.
        let p5 = FluctuationCrossoverProfile::<5>::new();
        let steep_loser = [
            HurstScalePoint {
                scale: 65_536,
                mean_rescaled_range_q16: 1,
                valid_blocks: 1,
                usable: true,
            },
            HurstScalePoint {
                scale: 65_537,
                mean_rescaled_range_q16: 2,
                valid_blocks: 1,
                usable: true,
            },
            HurstScalePoint {
                scale: 131_072,
                mean_rescaled_range_q16: 1,
                valid_blocks: 1,
                usable: true,
            },
            HurstScalePoint {
                scale: 262_144,
                mean_rescaled_range_q16: 16,
                valid_blocks: 1,
                usable: true,
            },
            HurstScalePoint {
                scale: 524_288,
                mean_rescaled_range_q16: 16,
                valid_blocks: 1,
                usable: true,
            },
        ];
        assert!(matches!(
            p5.evaluate_rescaled_range(&steep_loser).unwrap(),
            FluctuationCrossoverEvaluation::Defined(c)
                if c.low_scale_end == 131_072 && c.high_scale_start == 262_144
        ));

        // Winning split whose slope exceeds `I16F16` (positive or negative) still overflows.
        assert_eq!(
            evaluate_crossover(&[(0, 0, 1), (1, 1 << 20, 2), (10, 0, 3), (20, 0, 4)]),
            Err(Error::Overflow)
        );
        assert_eq!(
            evaluate_crossover(&[(0, 0, 1), (10, 0, 2), (20, 0, 3), (21, -(1 << 20), 4)]),
            Err(Error::Overflow)
        );

        // Non-zero global residual where no split improves returns `NoCrossoverEvidence`.
        assert_eq!(
            evaluate_crossover(&[
                (32_768, 1, 1),
                (98_304, 2, 2),
                (131_072, 1, 3),
                (163_840, 0, 4),
            ]),
            Ok(FluctuationCrossoverEvaluation::Undefined(
                DynamicsUndefined::NoCrossoverEvidence
            ))
        );

        // Linear artifact has zero global residual -> `NoCrossoverEvidence`.
        let linear: [DfaScalePoint; 6] = core::array::from_fn(|i| DfaScalePoint {
            scale: 1 << i,
            squared_fluctuation_numerator: 1_u128 << (2 * i),
            squared_fluctuation_denominator: 1,
            usable: true,
        });
        assert_eq!(
            profile.evaluate_dfa(&linear),
            Ok(FluctuationCrossoverEvaluation::Undefined(
                DynamicsUndefined::NoCrossoverEvidence
            ))
        );

        // Degenerate global fit, degenerate low segment, and degenerate high segment.
        assert_eq!(fit_line(&[(0, 0, 1)]), Ok(None));
        assert_eq!(
            evaluate_crossover(&[(4, 0, 1), (4, 10, 1), (4, 20, 1), (4, 30, 1)]),
            Ok(FluctuationCrossoverEvaluation::Undefined(
                DynamicsUndefined::DegenerateRegression
            ))
        );
        assert_eq!(
            evaluate_crossover(&[(0, 0, 1), (0, 10, 1), (10, 0, 2), (10, 20, 2)]),
            Ok(FluctuationCrossoverEvaluation::Undefined(
                DynamicsUndefined::DegenerateRegression
            ))
        );
        assert_eq!(
            evaluate_crossover(&[(0, 0, 1), (5, 10, 2), (10, 0, 4), (10, 20, 4)]),
            Ok(FluctuationCrossoverEvaluation::Undefined(
                DynamicsUndefined::DegenerateRegression
            ))
        );

        // Step residual shift boundary (`2^56` fits, `2^57` overflows `shl_exact_u128(..., 16)`).
        let make_step = |height: i64| -> [(i64, i64, usize); 8] {
            core::array::from_fn(|i| ((i as i64) << 40, if i < 4 { 0 } else { height }, i + 1))
        };
        let below = make_step(1 << 56);
        assert_eq!(
            evaluate_crossover(&below).unwrap(),
            FluctuationCrossoverEvaluation::Defined(FluctuationCrossover {
                low_scale_end: 4,
                high_scale_start: 5,
                low_slope: I16F16::from_bits(0),
                high_slope: I16F16::from_bits(0),
                combined_residual_q32: 0,
                residual_reduction: U16F16::from_bits(1 << 16),
                usable_points: 8,
                quality: Quality::Approximate,
            })
        );
        assert_eq!(
            evaluate_crossover(&make_step(1 << 57)),
            Err(Error::Overflow)
        );

        // Combined segment residual overflow (`low.residual + high.residual > u128::MAX`) while
        // the global fit succeeds just below `u128::MAX`.
        let half_pad = [
            9_223_372_036_854_775_807_i64,
            4_294_967_295,
            92_681,
            408,
            18,
            5,
            3,
        ];
        let mut combined_ovf = std::vec::Vec::new();
        for &y in &half_pad {
            combined_ovf.push((0_i64, y, 1_usize));
            combined_ovf.push((0, -y, 1));
        }
        for &(x, y) in &[
            (0_i64, -3_i64),
            (32_768, 3),
            (65_536, 1),
            (98_304, 1),
            (131_072, -2),
            (163_840, -1),
        ] {
            combined_ovf.push((x, y, 2));
        }
        for &y in &half_pad {
            combined_ovf.push((163_840, y, 3));
            combined_ovf.push((163_840, -y, 3));
        }
        assert_eq!(evaluate_crossover(&combined_ovf), Err(Error::Overflow));
        let (dx, dy) = (
            7 * 223 * 321_679 * 26_295_457_i64,
            319_020_217 * 616_318_177_i64,
        );
        assert_eq!(i128::from(dx) * i128::from(dy), (1 << 111) - 1);
        let shifted = i128::from(dy) << 16;
        let nearest =
            shifted / i128::from(dx) + i128::from(2 * (shifted % i128::from(dx)) >= i128::from(dx));
        assert_eq!(
            fit_line(&[(0, 0, 1), (dx, dy, 2)]).map(|f| f.map(|v| v.slope_q16)),
            Ok(Some(i64::try_from(nearest).unwrap()))
        );
        assert_eq!(
            fit_line(&[(0, 0, 1), (1 << 55, 1 << 56, 2)]),
            Err(Error::Overflow)
        );
        assert_eq!(
            fit_line(&[(0, 0, 1), (1 << 55, -(1 << 56), 2)]).map(|f| f.map(|v| v.slope_q16)),
            Ok(Some(-(2 << 16)))
        );
        assert_eq!(
            fit_line(&[(0, i64::MAX, 1), (1, i64::MAX, 2)])
                .map(|f| f.map(|v| (v.slope_q16, v.residual))),
            Ok(Some((0, 0)))
        );

        // `fit_line` arithmetic overflow branches:
        // 1. `sum_xy` overflow (`2^126 + 2^126`).
        assert_eq!(
            fit_line(&[(i64::MIN, i64::MIN, 1), (i64::MIN, i64::MIN, 2)]),
            Err(Error::Overflow)
        );
        // 2. `sum_xx` overflow (`sum_xy = 0`, `sum_xx = 2^126 + 2^126`).
        assert_eq!(
            fit_line(&[(i64::MIN, 0, 1), (i64::MIN, 0, 2)]),
            Err(Error::Overflow)
        );
        // 3. `count * sum_xy` overflow (`count = 4`, `sum_xy = 2^125`).
        assert_eq!(
            fit_line(&[
                (1 << 62, 1 << 62, 1),
                (1 << 62, 1 << 62, 2),
                (0, 0, 3),
                (0, 0, 4),
            ]),
            Err(Error::Overflow)
        );
        // 4. `sum_x * sum_y` overflow (`sum_xy = 0`, `sum_x = sum_y = 2 * i64::MAX`).
        assert_eq!(
            fit_line(&[
                (i64::MAX, 0, 1),
                (i64::MAX, 0, 2),
                (0, i64::MAX, 3),
                (0, i64::MAX, 4),
            ]),
            Err(Error::Overflow)
        );
        // 5. `n_xy - sx_sy` overflow (`n_xy = 5 * 2^124`, `sx_sy = -2^126`, diff > `i128::MAX`).
        assert_eq!(
            fit_line(&[
                (1 << 62, 1 << 61, 1),
                (1 << 62, 1 << 61, 2),
                (0, -(1 << 62), 3),
                (0, -(1 << 62), 4),
                (0, -(1 << 62), 5),
            ]),
            Err(Error::Overflow)
        );
        // 6. `count * sum_xx` overflow (`sum_xy = 0`, `n_xy = 0`, `sum_xx = 3 * 2^124`).
        assert_eq!(
            fit_line(&[(1 << 62, 0, 1), (1 << 62, 0, 2), (1 << 62, 0, 3)]),
            Err(Error::Overflow)
        );
        // 7. `slope_q16` overflow (`i64` narrowed quotient).
        assert_eq!(
            fit_line(&[(0, 0, 1), (1, 1 << 50, 2)]),
            Err(Error::Overflow)
        );
        // 8. `intercept_q16` overflow (`|intercept| > i64::MAX`, negative and positive).
        assert_eq!(
            fit_line(&[(1 << 55, 0, 1), ((1 << 55) + 1, 1 << 14, 2)]),
            Err(Error::Overflow)
        );
        assert_eq!(
            fit_line(&[(-(1 << 55) - 1, 0, 1), (-(1 << 55), 1 << 14, 2)]),
            Err(Error::Overflow)
        );
        // 9. `diff_abs * diff_abs` overflow (`diff_abs > 2^64`).
        let u = 1_i64 << 42;
        let a = u + (u >> 6);
        let mut diff_sq_ovf = std::vec![(u, i64::MIN, 1_usize), (-a, i64::MIN, 2)];
        diff_sq_ovf.resize(302, (0, i64::MAX, 3));
        assert_eq!(fit_line(&diff_sq_ovf), Err(Error::Overflow));
        // 10. `residual + diff_sq` overflow (`18 * (2^62)^2 > u128::MAX`).
        let big = 1_i64 << 62;
        assert_eq!(
            fit_line(&[
                (0, big, 1),
                (0, -big, 2),
                (1, big, 3),
                (1, -big, 4),
                (2, big, 5),
                (2, -big, 6),
                (3, big, 7),
                (3, -big, 8),
                (4, big, 9),
                (4, -big, 10),
                (5, big, 11),
                (5, -big, 12),
                (6, big, 13),
                (6, -big, 14),
                (7, big, 15),
                (7, -big, 16),
                (8, big, 17),
                (8, -big, 18),
            ]),
            Err(Error::Overflow)
        );

        // `intercept_numerator_q16` boundary checks.
        assert_eq!(
            intercept_numerator_q16((1 << 111) - 1, 0),
            Ok(i128::MAX - i128::from(u16::MAX))
        );
        assert_eq!(intercept_numerator_q16(1 << 111, 0), Err(Error::Overflow));
        assert_eq!(intercept_numerator_q16(-(1 << 111), 0), Ok(i128::MIN));
        assert_eq!(
            intercept_numerator_q16(-(1 << 111) - 1, 0),
            Err(Error::Overflow)
        );
        assert_eq!(
            intercept_numerator_q16(-(1 << 111), 1),
            Err(Error::Overflow)
        );
        assert_eq!(intercept_numerator_q16(3, 1), Ok((3 << 16) - 1));

        // `round_shr_q16_i128` ties away from zero for positive and negative values.
        assert_eq!(round_shr_q16_i128(0x7fff), 0);
        assert_eq!(round_shr_q16_i128(0x8000), 1);
        assert_eq!(round_shr_q16_i128(-0x7fff), 0);
        assert_eq!(round_shr_q16_i128(-0x8000), -1);

        // `const` evaluation of `FluctuationCrossoverProfile` does not require the `nightly` feature.
        const CONST_XOVER: (usize, usize, i32, i32) = {
            let p = FluctuationCrossoverProfile::<6>::new();
            let pts = [
                DfaScalePoint {
                    scale: 1,
                    squared_fluctuation_numerator: 1,
                    squared_fluctuation_denominator: 1,
                    usable: true,
                },
                DfaScalePoint {
                    scale: 2,
                    squared_fluctuation_numerator: 4,
                    squared_fluctuation_denominator: 1,
                    usable: true,
                },
                DfaScalePoint {
                    scale: 4,
                    squared_fluctuation_numerator: 16,
                    squared_fluctuation_denominator: 1,
                    usable: true,
                },
                DfaScalePoint {
                    scale: 8,
                    squared_fluctuation_numerator: 64,
                    squared_fluctuation_denominator: 1,
                    usable: true,
                },
                DfaScalePoint {
                    scale: 16,
                    squared_fluctuation_numerator: 1024,
                    squared_fluctuation_denominator: 1,
                    usable: true,
                },
                DfaScalePoint {
                    scale: 32,
                    squared_fluctuation_numerator: 16384,
                    squared_fluctuation_denominator: 1,
                    usable: true,
                },
            ];
            match p.evaluate_dfa(&pts) {
                Ok(FluctuationCrossoverEvaluation::Defined(c)) => (
                    c.low_scale_end,
                    c.high_scale_start,
                    c.low_slope.to_bits(),
                    c.high_slope.to_bits(),
                ),
                _ => panic!(),
            }
        };
        assert_eq!(CONST_XOVER, (4, 8, 1 << 16, 2 << 16));
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_dynamics_profiles_evaluate_at_compile_time() {
        const OUT: (usize, u32, u32, u32, u32, u32, usize) = {
            let samples: &[i16] = &[10_i16, -20, 35, -15, 25, -30, 15, -10];
            let gmi = GaussianMiProfile::<16, 4, i16>::new();
            let mut g_ws = GaussianMiWorkspace::<16, 4, i16>::new();
            let g_len = match gmi.evaluate(samples, &mut g_ws) {
                Ok(s) => s.points.len(),
                Err(_) => panic!(),
            };

            let bgmi = match BlockGaussianMiProfile::<16, 4, 16, NearestTiesAway, i16>::new(100) {
                Ok(p) => p,
                Err(_) => panic!(),
            };
            let mut b_ws = BlockGaussianMiWorkspace::<4>::new();
            let b_val = match bgmi.evaluate(samples, &mut b_ws) {
                Ok(r) => match r.curve.points[0].value {
                    Ok(v) => v.to_bits(),
                    Err(_) => panic!(),
                },
                Err(_) => panic!(),
            };

            let bcap =
                match BlockRetainedCaptureProfile::<16, 4, 2, 4, 16, NearestTiesAway, i16>::new(
                    100,
                    BlockPrecisionPolicy::lossless(),
                ) {
                    Ok(p) => p,
                    Err(_) => panic!(),
                };
            let bc_val = match bcap.evaluate(samples, &mut b_ws) {
                Ok(r) => r.variance.samples.get(),
                Err(_) => panic!(),
            };

            let obs = match ObservedBlockRetainedCaptureProfile::<
                16,
                4,
                2,
                4,
                16,
                NearestTiesAway,
                i16,
            >::new(100, BlockPrecisionPolicy::lossless())
            {
                Ok(p) => p,
                Err(_) => panic!(),
            };
            let ob_val = match obs.evaluate(samples, &mut b_ws) {
                Ok(r) => r.variance.samples.get(),
                Err(_) => panic!(),
            };

            let bnd = match BoundedRetainedCaptureProfile::<16, 4, 2, 4, i16>::new(100) {
                Ok(p) => p,
                Err(_) => panic!(),
            };
            let bn_val = match bnd.evaluate(samples, &mut b_ws) {
                Ok(r) => r.variance.samples.get(),
                Err(_) => panic!(),
            };

            let lmb = match LimbRetainedCaptureProfile::<16, 4, 2, 4, i16>::new(100) {
                Ok(p) => p,
                Err(_) => panic!(),
            };
            let lm_val = match lmb.evaluate(samples, &mut b_ws) {
                Ok(r) => r.variance.samples.get(),
                Err(_) => panic!(),
            };

            let emb = match DelayEmbeddingProfile::<16, i16>::new(2) {
                Ok(p) => p,
                Err(_) => panic!(),
            };
            let mut e_ws = DelayEmbeddingWorkspace::<16>::new();
            let e_len = match emb.evaluate(samples, &mut e_ws) {
                Ok(DelayEmbeddingEvaluation::Defined(s)) => s.distances_q16.len(),
                _ => panic!(),
            };

            (g_len, b_val, bc_val, ob_val, bn_val, lm_val, e_len)
        };
        assert_eq!(OUT.0, 4);
        assert!(OUT.1 > 0);
        assert_eq!((OUT.2, OUT.3, OUT.4, OUT.5, OUT.6), (8, 8, 8, 8, 5));
    }

    #[test]
    fn slice_prefix_rejects_a_length_past_the_slice() {
        let data = [1_u8, 2, 3];
        assert_eq!(slice_prefix(&data, 2), Ok(&[1, 2][..]));
        assert_eq!(slice_prefix(&data, 3), Ok(&[1, 2, 3][..]));
        assert_eq!(slice_prefix(&data, 4), Err(Error::InvalidConfiguration));
    }
}
