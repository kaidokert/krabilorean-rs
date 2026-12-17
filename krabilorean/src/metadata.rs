//! Minimal machine-readable semantic descriptors.

use core::mem::size_of;
use core::num::{NonZeroU8, NonZeroU16, NonZeroU32};

/// History represented by an output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum History {
    /// All accepted samples since reset.
    Cumulative,
    /// Exponentially weighted history with `alpha = 1 / 2^alpha_shift`.
    ExponentiallyWeighted {
        /// Power-of-two smoothing shift.
        alpha_shift: u32,
    },
    /// One exact caller-selected rectangular window.
    RectangularWindow,
    /// Cumulative state since construction, explicit reset, or an automatic post-event reset.
    DetectionEpisode,
    /// A bounded sequence of manually rotated, caller-defined intervals.
    CallerDefinedIntervals,
    /// A bounded recent suffix whose maximum sample count is part of the descriptor.
    RecentWindow {
        /// Maximum retained observations.
        maximum_samples: usize,
    },
    /// Counts accumulated under one explicitly numbered adaptive-configuration epoch.
    ConfigurationEpoch,
}

/// Worst-case work classification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Complexity {
    /// Constant work independent of retained history and capacity.
    Constant,
    /// Work linear in the number of samples.
    LinearInSamples,
    /// Work linear in a compile-time capacity, such as histogram bin count.
    LinearInCapacity,
    /// Work quadratic in a compile-time capacity, such as bounded summary-to-summary reduction.
    CapacitySquared,
    /// Work proportional to samples multiplied by evaluated lags.
    SamplesTimesLags,
    /// Work proportional to samples multiplied by evaluated scales.
    SamplesTimesScales,
    /// Work proportional to samples times the base-two logarithm of samples.
    SamplesLogSamples,
}

/// Representation of a published numerical value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Representation {
    /// Signed 16-bit sample units.
    I16,
    /// Signed 8-bit sample units.
    I8,
    /// Signed 32-bit sample units.
    I32,
    /// Unsigned 8-bit sample units.
    U8,
    /// Unsigned 16-bit sample units.
    U16,
    /// Unsigned 32-bit sample units.
    U32,
    /// Exact signed numerator and positive denominator.
    SignedRatio,
    /// Exact unsigned numerator and positive denominator.
    UnsignedRatio,
    /// Exact wide unsigned numerator and positive denominator.
    UnsignedWideRatio,
    /// Signed fixed-point value with a declared fractional-bit count.
    SignedQ {
        /// Number of fractional bits.
        fractional_bits: u32,
    },
    /// Unsigned fixed-point value with a declared fractional-bit count.
    UnsignedQ {
        /// Number of fractional bits.
        fractional_bits: u32,
    },
    /// Unsigned event or sample count.
    Count,
    /// Exact unsigned integer whose scale is declared by its profile contract.
    UnsignedInteger,
    /// [`Self::SignedRatio`] scaled by `2^-fractional_bits`.
    SignedRatioQ {
        /// Number of fractional bits.
        fractional_bits: u32,
    },
    /// [`Self::UnsignedRatio`] scaled by `2^-fractional_bits`.
    UnsignedRatioQ {
        /// Number of fractional bits.
        fractional_bits: u32,
    },
    /// [`Self::UnsignedWideRatio`] scaled by `2^-fractional_bits`.
    UnsignedWideRatioQ {
        /// Number of fractional bits.
        fractional_bits: u32,
    },
    /// Finite IEEE 754 binary32 ([`Finite<f32>`](crate::float::Finite)).
    F32,
    /// Finite IEEE 754 binary64 ([`Finite<f64>`](crate::float::Finite)).
    F64,
}

impl Representation {
    /// Adds `fractional_bits` to Q-format and ratio representations, leaving integer, float, and
    /// count representations unchanged.
    pub const fn scaled(self, fractional_bits: u32) -> Self {
        if fractional_bits == 0 {
            return self;
        }
        match self {
            Self::SignedQ {
                fractional_bits: own,
            } => Self::SignedQ {
                fractional_bits: own.saturating_add(fractional_bits),
            },
            Self::UnsignedQ {
                fractional_bits: own,
            } => Self::UnsignedQ {
                fractional_bits: own.saturating_add(fractional_bits),
            },
            Self::SignedRatio => Self::SignedRatioQ { fractional_bits },
            Self::UnsignedRatio => Self::UnsignedRatioQ { fractional_bits },
            Self::UnsignedWideRatio => Self::UnsignedWideRatioQ { fractional_bits },
            Self::SignedRatioQ {
                fractional_bits: own,
            } => Self::SignedRatioQ {
                fractional_bits: own.saturating_add(fractional_bits),
            },
            Self::UnsignedRatioQ {
                fractional_bits: own,
            } => Self::UnsignedRatioQ {
                fractional_bits: own.saturating_add(fractional_bits),
            },
            Self::UnsignedWideRatioQ {
                fractional_bits: own,
            } => Self::UnsignedWideRatioQ {
                fractional_bits: own.saturating_add(fractional_bits),
            },
            Self::I8
            | Self::I16
            | Self::I32
            | Self::U8
            | Self::U16
            | Self::U32
            | Self::F32
            | Self::F64
            | Self::Count
            | Self::UnsignedInteger => self,
        }
    }
}

/// Revision-pinned origin of a semantic definition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Provenance {
    /// Project or publication owning the selected semantics.
    pub source: &'static str,
    /// Semantic revision within that source.
    pub revision: &'static str,
}

/// Semantic provenance for core online and windowed summaries.
pub const KRABILOREAN_V1: Provenance = Provenance {
    source: "krabilorean",
    revision: "dual-path-v1",
};

/// Semantic provenance for window-shape profiles.
pub const KRABILOREAN_SHAPE_V1: Provenance = Provenance {
    source: "krabilorean",
    revision: "window-shape-v1",
};

/// Semantic provenance for mergeable interval statistics and history.
pub const KRABILOREAN_INTERVAL_V1: Provenance = Provenance {
    source: "krabilorean",
    revision: "interval-merge-v1",
};

/// Semantic provenance for stratified profile groups.
pub const KRABILOREAN_STRATIFIED_V1: Provenance = Provenance {
    source: "krabilorean",
    revision: "stratified-v1",
};

/// Semantic provenance for bounded distribution summaries.
pub const KRABILOREAN_DISTRIBUTION_V1: Provenance = Provenance {
    source: "krabilorean",
    revision: "bounded-distributions-v1",
};

/// Semantic provenance for signed power-of-two histograms.
pub const KRABILOREAN_LOG_HISTOGRAM_V2: Provenance = Provenance {
    source: "krabilorean",
    revision: "signed-logarithmic-coarsening-v2",
};

/// Semantic provenance for unsigned power-of-two histograms.
pub const KRABILOREAN_UNSIGNED_LOG_HISTOGRAM_V1: Provenance = Provenance {
    source: "krabilorean",
    revision: "unsigned-logarithmic-coarsening-v1",
};

/// Semantic provenance for shared-ring rectangular rolling windows.
pub const KRABILOREAN_ROLLING_V1: Provenance = Provenance {
    source: "krabilorean",
    revision: "shared-ring-rolling-v1",
};

/// Semantic provenance for shared-artifact fixed-point diagnostics.
pub const KRABILOREAN_DIAGNOSTIC_V1: Provenance = Provenance {
    source: "krabilorean",
    revision: "fixed-diagnostic-profile-v1",
};

/// Semantic provenance for retained-window dynamical structure.
pub const KRABILOREAN_DYNAMICS_V1: Provenance = Provenance {
    source: "krabilorean",
    revision: "retained-dynamics-v1",
};

/// Semantic provenance for bounded fixed-point spectral analysis.
pub const KRABILOREAN_SPECTRAL_V1: Provenance = Provenance {
    source: "krabilorean",
    revision: "bounded-spectrum-v1",
};

/// Semantic provenance for bounded multiscale and fractal analysis.
pub const KRABILOREAN_FRACTAL_V1: Provenance = Provenance {
    source: "krabilorean",
    revision: "bounded-fractal-v1",
};

/// Semantic provenance for adaptive online characterization.
pub const KRABILOREAN_ADAPTIVE_V1: Provenance = Provenance {
    source: "krabilorean",
    revision: "adaptive-online-v1",
};

/// Semantic provenance for the five-marker P² streaming quantile estimator.
pub const JAIN_CHLAMTAC_P2_1985: Provenance = Provenance {
    source: "Jain and Chlamtac, Communications of the ACM 28(10)",
    revision: "1985-p2-five-marker",
};

/// Static portion of an output family's semantic contract.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Descriptor {
    /// Stable semantic identity.
    pub id: &'static str,
    /// History represented by the output.
    pub history: History,
    /// Output representation.
    pub representation: Representation,
    /// Minimum number of accepted samples for a defined value.
    pub minimum_samples: u32,
    /// Worst-case work classification.
    pub complexity: Complexity,
    /// Revision-pinned semantic origin.
    pub provenance: Provenance,
    /// Physical or mathematical unit of the output values.
    pub unit: FieldUnit,
    /// Structural layout of the output values.
    pub shape: &'static FieldShape,
}

/// Physical or mathematical unit of an output's values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FieldUnit {
    /// Input sample units.
    Sample,
    /// Squared input sample units.
    SampleSquared,
    /// Cubed input sample units.
    SampleCubed,
    /// Ratio of like quantities, such as a correlation or fraction.
    Dimensionless,
    /// Number of observations or events.
    Count,
    /// Sample, lag, or histogram-bin index.
    Index,
    /// Frequency-bin index.
    Bin,
    /// Information in bits.
    Bits,
    /// Information in nats.
    Nats,
    /// Record whose components carry different units.
    Mixed,
}

/// Structural layout of an output's values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FieldShape {
    /// Single value.
    Scalar,
    /// Ordered values along `axis`.
    Series {
        /// Axis meaning, such as `lag` or `frequency-bin`.
        axis: &'static str,
    },
    /// Named values in order.
    Record {
        /// Component names in order.
        components: &'static [&'static str],
    },
    /// Named values with `{indexed}_{position}` components between `leading` and `trailing`.
    IndexedRecord {
        /// Components before the indexed ones.
        leading: &'static [&'static str],
        /// Name prefix of the indexed components.
        indexed: &'static str,
        /// Components after the indexed ones.
        trailing: &'static [&'static str],
    },
}

/// Maximum byte length of a compile-time composed semantic ID.
pub(crate) const COMPOSED_ID_CAPACITY: usize = 76;

/// Components of a `{FAMILY}/{VARIANT...}/{VERSION}` semantic ID.
pub(crate) trait IdParts {
    /// Family path without a trailing `/`.
    const FAMILY: &'static str;
    /// Variant segments concatenated without separators.
    const VARIANT: &'static [&'static str];
    /// Semantic version, such as `v1`.
    const VERSION: &'static str;
}

/// Compile-time composed `&'static str` semantic ID for `P`.
pub(crate) struct ComposedId<P>(core::marker::PhantomData<P>);

impl<P: IdParts> ComposedId<P> {
    const BYTES: [u8; COMPOSED_ID_CAPACITY] = compose_id_bytes(P::FAMILY, P::VARIANT, P::VERSION);
    const LEN: usize = composed_id_len(P::FAMILY, P::VARIANT, P::VERSION);
    /// Composed semantic ID.
    pub(crate) const ID: &'static str =
        match core::str::from_utf8(Self::BYTES.split_at(Self::LEN).0) {
            Ok(id) => id,
            // Joined from valid `&str` slices, so the bytes are valid UTF-8.
            Err(_) => panic!("a composed semantic id is not UTF-8"),
        };
}

macro_rules! word_id {
    ($name:ident<$word:ident: $bound:path>, $family:literal, [$($part:expr),* $(,)?], $version:literal) => {
        struct $name<$word>(core::marker::PhantomData<$word>);

        impl<$word: $bound> crate::metadata::IdParts for $name<$word> {
            const FAMILY: &'static str = $family;
            const VARIANT: &'static [&'static str] = &[$($part),*];
            const VERSION: &'static str = $version;
        }
    };
    ($name:ident<$word:ident: $bound:path, $counter:ident: $counter_bound:path>, $family:literal, [$($part:expr),* $(,)?], $version:literal) => {
        struct $name<$word, $counter>(core::marker::PhantomData<($word, $counter)>);

        impl<$word: $bound, $counter: $counter_bound> crate::metadata::IdParts for $name<$word, $counter> {
            const FAMILY: &'static str = $family;
            const VARIANT: &'static [&'static str] = &[$($part),*];
            const VERSION: &'static str = $version;
        }
    };
}
pub(crate) use word_id;

const fn composed_id_len(family: &str, variant: &[&str], version: &str) -> usize {
    let mut len = family.len() + 1 + version.len() + 1;
    let mut part = 0;
    while part < variant.len() {
        len += variant[part].len();
        part += 1;
    }
    if len > COMPOSED_ID_CAPACITY {
        panic!("a composed semantic id exceeds COMPOSED_ID_CAPACITY");
    }
    len
}

const fn compose_id_bytes(
    family: &str,
    variant: &[&str],
    version: &str,
) -> [u8; COMPOSED_ID_CAPACITY] {
    let mut bytes = [0; COMPOSED_ID_CAPACITY];
    // Verify total length before copying so every write stays in bounds.
    let _ = composed_id_len(family, variant, version);
    let mut at = copy_id_part(&mut bytes, 0, family);
    at = copy_id_part(&mut bytes, at, "/");
    let mut part = 0;
    while part < variant.len() {
        at = copy_id_part(&mut bytes, at, variant[part]);
        part += 1;
    }
    at = copy_id_part(&mut bytes, at, "/");
    let _ = copy_id_part(&mut bytes, at, version);
    bytes
}

const fn copy_id_part(bytes: &mut [u8; COMPOSED_ID_CAPACITY], at: usize, part: &str) -> usize {
    let part = part.as_bytes();
    let mut index = 0;
    while index < part.len() {
        bytes[at + index] = part[index];
        index += 1;
    }
    at + part.len()
}

/// Runtime parameters needed to interpret a histogram configuration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HistogramDescriptor<S> {
    /// Static output-family contract.
    pub profile: Descriptor,
    /// Inclusive lower sample bound.
    pub lower: S,
    /// Inclusive upper sample bound.
    pub upper: S,
    /// Compile-time linear bin count.
    pub bins: usize,
}

/// Static identity and parameters of a [`RetunePolicy`](crate::online::RetunePolicy).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RetunePolicyDescriptor {
    /// Expands bounds to the union of current and observed ranges, never shrinking.
    ExpandOnly,
    /// Re-centers each epoch around the observed range widened by `percent` per side.
    Margin {
        /// Per-side margin percentage.
        percent: u16,
    },
    /// Re-centers with `margin_percent` when observations exit the `trigger_percent` inset.
    HysteresisMargin {
        /// Edge inset trigger percentage (`0..=49`).
        trigger_percent: u16,
        /// Per-side margin percentage.
        margin_percent: u16,
    },
}

const _: () =
    assert!(size_of::<Option<RetunePolicyDescriptor>>() == size_of::<RetunePolicyDescriptor>());

/// Runtime and static parameters needed to interpret a [`RetunableHistogram`](crate::online::RetunableHistogram).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RetunableHistogramDescriptor<S> {
    /// Static output-family contract.
    pub profile: Descriptor,
    /// Active epoch inclusive lower bound.
    pub lower: S,
    /// Active epoch inclusive upper bound.
    pub upper: S,
    /// Compile-time linear bin count.
    pub bins: usize,
    /// Active configuration epoch number.
    pub epoch: u32,
    /// Selected epoch-retuning policy.
    pub retune_policy: RetunePolicyDescriptor,
}

const _: () = assert!(
    size_of::<Option<RetunableHistogramDescriptor<i16>>>()
        == size_of::<RetunableHistogramDescriptor<i16>>()
);

/// Static and target-quantile semantics of a [`P2Quantile`](crate::online::P2Quantile).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct P2QuantileDescriptor {
    /// Static output-family contract.
    pub profile: Descriptor,
    /// Configured open-interval target quantile.
    pub quantile: crate::distribution::Quantile,
}

const _: () =
    assert!(size_of::<Option<P2QuantileDescriptor>>() == size_of::<P2QuantileDescriptor>());

/// Static parameters needed to interpret a power-of-two histogram.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PowerOfTwoHistogramDescriptor {
    /// Static output-family contract.
    pub profile: Descriptor,
    /// Number of retained ordered logarithmic buckets.
    pub buckets: usize,
    /// Canonical bucket count at full resolution for the sample word.
    pub full_resolution_buckets: usize,
}

/// Behavior when a categorical table has no free key slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FullTableBehavior {
    /// Reject a previously unseen key and preserve the complete state.
    RejectNew,
    /// Reduce all tracked counters to retain bounded heavy-hitter candidates.
    ReduceCounters,
}

/// Static and capacity parameters for a bounded categorical policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CategoricalDescriptor {
    /// Static output-family contract.
    pub profile: Descriptor,
    /// Maximum simultaneously retained keys.
    pub capacity: usize,
    /// Explicit behavior when every key slot is occupied.
    pub full_table: FullTableBehavior,
}

/// Runtime and static parameters needed to interpret the basic window profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WindowProfileDescriptor<S> {
    /// Static scalar output-family contract.
    pub profile: Descriptor,
    /// Inclusive histogram lower sample bound.
    pub histogram_lower: S,
    /// Inclusive histogram upper sample bound.
    pub histogram_upper: S,
    /// Maximum accepted window length.
    pub maximum_samples: usize,
    /// Linear histogram bin count.
    pub bins: usize,
    /// Maximum returned lag count, including lag zero.
    pub lags: usize,
}

/// Complete scalar-only retained-window profile and explicit correlation lag selection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CompactProfileDescriptor<'a> {
    /// Exact scalar output-family contract.
    pub profile: Descriptor,
    /// Maximum supported sample count.
    pub maximum_samples: usize,
    /// Strictly increasing configured lags; lags at least the input length are omitted.
    pub selected_lags: &'a [u8],
}

/// Runtime and static parameters needed to interpret a type-selected shape profile over `S`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ShapeProfileDescriptor<S> {
    /// Static profile contract.
    pub profile: Descriptor,
    /// Maximum accepted window length.
    pub maximum_samples: usize,
    /// Whether strict run lengths are selected.
    pub run_lengths: bool,
    /// Strict successive-difference threshold in raw `S` units, when selected.
    pub difference_threshold: Option<u32>,
    /// Whether lag-one time-reversal asymmetry is selected.
    pub time_reversal_asymmetry: bool,
    /// Whether five- and ten-bin data-range modes are selected.
    pub data_range_modes: bool,
    /// Sample word marker used by [`Self::fields`].
    pub word: core::marker::PhantomData<fn() -> S>,
}

/// Static and runtime parameters for a diagnostic profile over `S`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DiagnosticProfileDescriptor<S> {
    /// Maximum accepted window length.
    pub maximum_samples: usize,
    /// Equal-width complete-domain symbol count.
    pub symbols: usize,
    /// Strict absolute successive-change threshold in raw `S` units.
    pub pnn_threshold: u32,
    /// Positive symbol-pair lag used for mutual information.
    pub delayed_lag: NonZeroU8,
    /// Strict negative-outlier threshold.
    pub negative_outlier_threshold: S,
    /// Strict positive-outlier threshold.
    pub positive_outlier_threshold: S,
    /// Stable descriptors in [`DiagnosticValues`](crate::windowed::diagnostic::DiagnosticValues) field order.
    pub fields: [Descriptor; 8],
}

const _: () = assert!(
    size_of::<Option<DiagnosticProfileDescriptor<i16>>>()
        == size_of::<DiagnosticProfileDescriptor<i16>>()
);

/// Normative parameters for a Gaussian automutual-information profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GaussianMiProfileDescriptor {
    /// Maximum accepted rectangular-window length.
    pub maximum_samples: usize,
    /// Maximum consecutive positive lag.
    pub positive_lags: usize,
    /// Selected arithmetic execution and accuracy personality.
    pub arithmetic: crate::personality::ArithmeticPersonalityDescriptor,
    /// Fixed caller-approved block scale, or `None` when exact or observed per window.
    pub block_scale: Option<crate::personality::BlockScaleDescriptor>,
    /// Gaussian-MI curve contract.
    pub curve: Descriptor,
    /// First-strict-minimum timescale contract.
    pub timescale: Descriptor,
}

const _: () = assert!(
    size_of::<Option<GaussianMiProfileDescriptor>>() == size_of::<GaussianMiProfileDescriptor>()
);

/// Normative parameters for a delay-embedding distance profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DelayEmbeddingProfileDescriptor {
    /// Maximum accepted rectangular-window length.
    pub maximum_samples: usize,
    /// Positive two-dimensional embedding delay.
    pub delay: NonZeroU8,
    /// Successive Euclidean-distance artifact contract.
    pub distances: Descriptor,
    /// Exponential-shape moment-discrepancy contract.
    pub exponential_shape_discrepancy: Descriptor,
}

const _: () = assert!(
    size_of::<Option<DelayEmbeddingProfileDescriptor>>()
        == size_of::<DelayEmbeddingProfileDescriptor>()
);

/// Source artifact reduced by a fluctuation-crossover profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FluctuationArtifactKind {
    /// Linear-detrended squared-fluctuation points.
    Dfa,
    /// Population-standard-deviation rescaled-range points.
    RescaledRange,
}

/// Normative parameters for a fluctuation-crossover reduction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FluctuationCrossoverProfileDescriptor {
    /// Compile-time artifact slot count.
    pub scale_slots: usize,
    /// Selected source artifact.
    pub source: FluctuationArtifactKind,
    /// Segmented-regression crossover contract.
    pub crossover: Descriptor,
}

const _: () = assert!(
    size_of::<Option<FluctuationCrossoverProfileDescriptor>>()
        == size_of::<FluctuationCrossoverProfileDescriptor>()
);

/// Normative static and runtime parameters for a spectral profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpectralProfileDescriptor {
    /// Exact power-of-two transform length.
    pub transform_samples: usize,
    /// Declared input sample rate in hertz.
    pub sample_rate_hz: NonZeroU32,
    /// Inclusive highest non-DC bin in the low-frequency band.
    pub low_band_end_bin: NonZeroU8,
    /// Roll-off cumulative-power numerator.
    pub roll_off_numerator: NonZeroU32,
    /// Roll-off cumulative-power denominator.
    pub roll_off_denominator: NonZeroU32,
    /// Selected transform backend.
    pub backend: crate::windowed::spectral::SpectrumBackendKind,
    /// Asymptotic work class for the selected backend.
    pub transform_complexity: Complexity,
    /// Selected window function.
    pub window: crate::windowed::spectral::WindowKind,
    /// Selected DC conditioning policy.
    pub dc: crate::windowed::spectral::DcKind,
    /// Integer multiplier applied before DC conditioning and windowing.
    pub conditioned_input_scale: usize,
    /// Fractional bits in window and Fourier coefficients.
    pub coefficient_fractional_bits: u32,
    /// Whether the forward transform divides by its length.
    pub transform_normalized: bool,
    /// Power multiplier applied to non-DC/non-Nyquist bins.
    pub interior_power_multiplier: u8,
    /// Fixed coefficient-product rounding behavior.
    pub rounding: crate::windowed::spectral::SpectralRounding,
    /// Whether overflow is reported rather than saturated or wrapped.
    pub checked_overflow: bool,
    /// Spectral artifact and scalar descriptors in profile order.
    pub fields: [Descriptor; 8],
}

const _: () = assert!(
    size_of::<Option<SpectralProfileDescriptor>>() == size_of::<SpectralProfileDescriptor>()
);

/// Static and runtime parameters for a type-selected fractal profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FractalProfileDescriptor<'a> {
    /// Maximum accepted window length.
    pub maximum_samples: usize,
    /// Strictly increasing configured scale or stride schedule.
    pub scales: &'a [usize],
    /// Selected detrended-fluctuation contract.
    pub dfa: Option<Descriptor>,
    /// Selected rescaled-range Hurst contract.
    pub rescaled_range_hurst: Option<Descriptor>,
    /// Selected Higuchi contract.
    pub higuchi: Option<Descriptor>,
    /// Selected Katz contract.
    pub katz: Option<Descriptor>,
    /// Selected Petrosian contract.
    pub petrosian: Option<Descriptor>,
    /// Selected sample-entropy contract.
    pub sample_entropy: Option<Descriptor>,
    /// Type-selected sample-entropy embedding dimension.
    pub sample_entropy_embedding: Option<usize>,
    /// Inclusive raw-sample Chebyshev tolerance.
    pub sample_entropy_tolerance: Option<u32>,
    /// Fractional bits in every published estimate.
    pub fixed_fractional_bits: u32,
    /// Base used by internal log-log regression; slopes are base invariant.
    pub logarithm_base: u8,
    /// Whether sample entropy is converted from base two to natural-log nats.
    pub sample_entropy_natural_log_output: bool,
    /// Whether arithmetic failure is reported instead of wrapped or saturated.
    pub checked_overflow: bool,
}

const _: () = assert!(
    size_of::<Option<FractalProfileDescriptor<'_>>>() == size_of::<FractalProfileDescriptor<'_>>()
);

/// Static and capacity parameters for bounded interval history.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntervalHistoryDescriptor {
    /// Static coordinator contract.
    pub profile: Descriptor,
    /// Maximum retained completed intervals.
    pub retained_intervals: usize,
    /// Whether rotation boundaries are supplied explicitly by the caller.
    pub manual_rotation: bool,
    /// Whether a full history replaces its oldest interval.
    pub replace_oldest: bool,
}

/// Static parameters of a [`Stratified`](crate::stratified::Stratified) container.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StratifiedDescriptor {
    /// Contract of the per-group sample counts.
    pub samples: Descriptor,
    /// Number of groups.
    pub groups: usize,
}

/// Static parameters of a [`Banded`](crate::stratified::Banded) container.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BandedDescriptor<X> {
    /// Contract of the below-range, per-band, and above-range sample counts.
    pub samples: Descriptor,
    /// Number of bands.
    pub groups: usize,
    /// Inclusive lower key bound.
    pub lower: X,
    /// Inclusive upper key bound.
    pub upper: X,
}

/// Static and runtime parameters for the servo adaptive characterization profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdaptiveProfileDescriptor<S> {
    /// Configured transient semantics, or `None` when omitted by [`servo_adaptive_descriptor`](crate::profiles::servo_adaptive_descriptor).
    pub transient: Option<TransientDescriptor>,
    /// Stable descriptors in profile-slot order.
    pub fields: [Descriptor; 8],
    /// EW shift shared by variance and transient state.
    pub alpha_shift: u32,
    /// Short recent ordinal horizon.
    pub short_ordinal_samples: usize,
    /// Long recent ordinal horizon.
    pub long_ordinal_samples: usize,
    /// Number of positive cumulative correlation lags.
    pub correlation_lags: usize,
    /// Bins in the active histogram epoch.
    pub histogram_bins: usize,
    /// Initial inclusive lower histogram bound.
    pub histogram_lower: S,
    /// Initial inclusive upper histogram bound.
    pub histogram_upper: S,
    /// Selected epoch-retuning policy.
    pub retune_policy: RetunePolicyDescriptor,
    /// Adaptive-centroid capacity.
    pub centroid_capacity: usize,
    /// Selected P² quantile numerator.
    pub quantile_numerator: u32,
    /// Selected P² quantile denominator.
    pub quantile_denominator: NonZeroU32,
}

const _: () = assert!(
    size_of::<Option<AdaptiveProfileDescriptor<i16>>>()
        == size_of::<AdaptiveProfileDescriptor<i16>>()
);

/// Returns EW central-variance metadata for `i16` samples counted in `u32`.
pub const fn adaptive_ew_variance(alpha_shift: u32) -> Descriptor {
    crate::online::ew_variance_descriptor::<i16, u32>(alpha_shift)
}

/// Descriptor for `i16` population skewness and excess kurtosis counted in `u32`.
pub const ADAPTIVE_HIGHER_MOMENTS: Descriptor =
    crate::online::higher_moments_descriptor::<i16, u32>();

/// Cumulative Pearson correlation for bounded positive lags.
pub const ADAPTIVE_LAG_CORRELATION: Descriptor = Descriptor {
    id: "org.krabilorean/online/positive-lag-pearson/q30/v1",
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
};

word_id!(
    OrdinalDriftId<C: crate::policy::CounterWord>,
    "org.krabilorean/online/recent-ordinal-drift",
    ["signed-ratio-", C::NAME],
    "v1"
);

/// Returns recent ordinal-drift metadata for `maximum_samples` observations counted in `C`.
pub const fn adaptive_ordinal_drift<C: crate::policy::CounterWord>(
    maximum_samples: usize,
) -> Descriptor {
    Descriptor {
        id: ComposedId::<OrdinalDriftId<C>>::ID,
        history: History::RecentWindow { maximum_samples },
        representation: Representation::SignedRatio,
        minimum_samples: 2,
        complexity: Complexity::LinearInCapacity,
        provenance: KRABILOREAN_ADAPTIVE_V1,
        unit: FieldUnit::Dimensionless,
        shape: &FieldShape::Record {
            components: &["short", "long"],
        },
    }
}

/// Static and runtime semantics of an EW residual-surprise detector.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TransientDescriptor {
    /// Whether `C` counters saturate with quality instead of rejecting overflow.
    pub saturating: bool,
    /// Detector family contract, EW smoothing history, minimum input, complexity, and provenance.
    pub profile: Descriptor,
    /// Fractional bits in baseline, residual, and threshold values in sample units.
    pub fractional_bits: u32,
    /// Decision rule, including direction and absolute floor when directional.
    pub rule: crate::online::TransientRule,
    /// Minimum accepted sample count before a transient can assert.
    pub minimum_samples: NonZeroU32,
    /// Strict relative residual multiplier in unsigned Q8.
    pub surprise_multiplier_q8: NonZeroU16,
}

const _: () = assert!(size_of::<Option<TransientDescriptor>>() == size_of::<TransientDescriptor>());

/// Positive-deviation EW residual-surprise family descriptor for `i16` samples counted in `u32`.
pub const fn adaptive_transient(alpha_shift: u32) -> Descriptor {
    crate::online::transient_descriptor::<i16, u32>(alpha_shift)
}

/// Descriptor for `i16` retunable linear histograms counted in `u32`.
pub const ADAPTIVE_RETUNABLE_HISTOGRAM: Descriptor =
    crate::online::retunable_histogram_descriptor::<i16, u32>();

/// Descriptor for `i16` five-marker P² cumulative quantiles counted in `u32`.
pub const ADAPTIVE_P2_QUANTILE: Descriptor = crate::online::p2_quantile_descriptor::<i16, u32>();

/// Descriptor for `i16` closest-pair adaptive centroids counted in `u32`.
pub const ADAPTIVE_CENTROIDS: Descriptor =
    crate::online::adaptive_centroids_descriptor::<i16, u32>();

/// Runtime and static parameters needed to interpret a rolling engine over `S`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingProfileDescriptor<'a, S> {
    /// Static rolling feature-family contract.
    pub profile: Descriptor,
    /// Location at which bounded evaluation work is paid.
    pub personality: crate::rolling::RollingPersonality,
    /// Physical capacity of the single shared caller-owned ring.
    pub capacity: usize,
    /// Strictly increasing configured rectangular suffix lengths.
    pub horizons: &'a [usize],
    /// Equality-high crossing and strict-high run threshold.
    pub threshold: S,
    /// Strictly increasing selected covariance/autocorrelation lags.
    pub selected_lags: &'a [u8],
    /// Type-selected distribution family.
    pub distribution: crate::rolling::distribution::RollingDistributionKind,
    /// Compile-time bucket or category slots retained per evaluated horizon.
    pub distribution_slots: usize,
    /// Inclusive linear-histogram bounds when `distribution` is `Linear`, or `None` otherwise.
    pub distribution_bounds: Option<crate::histogram::HistogramBounds<S>>,
    /// Distribution counter width in bits, or `0` when no distribution is selected.
    pub distribution_counter_bits: u32,
    /// Accepted-sample counter width in bits.
    pub samples_seen_counter_bits: u32,
}

/// Descriptor for `i16` cumulative minimum counted in `u32`.
pub const ONLINE_MINIMUM: Descriptor = crate::online::minimum_descriptor::<i16, u32>();

/// Descriptor for `i16` cumulative maximum counted in `u32`.
pub const ONLINE_MAXIMUM: Descriptor = crate::online::maximum_descriptor::<i16, u32>();

/// Descriptor for `i16` fused cumulative extrema counted in `u32`.
pub const ONLINE_EXTREMA: Descriptor = crate::online::extrema_descriptor::<i16, u32>();

/// Descriptor for `i16` cumulative raw moments counted in `u32`.
pub const ONLINE_RAW_MOMENTS: Descriptor = crate::online::raw_moments_descriptor::<i16, u32>();

/// Descriptor for `i16` cumulative population variance counted in `u32`.
pub const ONLINE_POPULATION_VARIANCE: Descriptor =
    crate::online::population_variance_descriptor::<i16, u32>();

/// Descriptor for `i16` cumulative threshold crossings counted in `u32`.
pub const ONLINE_THRESHOLD_CROSSINGS: Descriptor =
    crate::online::threshold_crossings_descriptor::<i16, u32>();

/// Descriptor for `i16` cumulative strict threshold runs counted in `u32`.
pub const ONLINE_THRESHOLD_RUNS: Descriptor =
    crate::online::threshold_runs_descriptor::<i16, u32>();

/// Descriptor for manually rotated interval history counted in `u32`.
pub const ONLINE_INTERVAL_HISTORY: Descriptor =
    crate::interval::interval_history_descriptor::<u32>();

/// Descriptor for stratified group counts counted in `u32`.
pub const ONLINE_STRATIFIED: Descriptor = crate::stratified::stratified_descriptor::<u32>();

/// Descriptor for `i16` cumulative successive differences counted in `u32`.
pub const ONLINE_SUCCESSIVE_DIFFERENCE: Descriptor =
    crate::online::successive_difference_descriptor::<i16, u32>();

/// Base descriptor for `i16` cumulative linear histograms counted in `u32`.
pub const ONLINE_LINEAR_HISTOGRAM: Descriptor =
    crate::online::linear_histogram_profile::<i16, u32>();

/// Descriptor for `i16` signed power-of-two histograms counted in `u32`.
pub const ONLINE_POWER_OF_TWO_HISTOGRAM: Descriptor =
    crate::online::power_of_two_histogram_profile::<i16, u32>();

/// Descriptor for `i16` exact sparse categorical counts counted in `u32`.
pub const ONLINE_EXACT_CATEGORICAL: Descriptor =
    crate::online::exact_categorical_descriptor::<i16, u32>();

/// Descriptor for `i16` bounded heavy-hitter candidates counted in `u32`.
pub const ONLINE_BOUNDED_HEAVY_HITTERS: Descriptor =
    crate::online::heavy_hitters_descriptor::<i16, u32>();

/// Descriptor for the `i16` basic windowed scalar summary.
pub const WINDOW_BASIC: Descriptor = crate::windowed::window_basic_descriptor::<i16>();

/// Descriptor for the `i16` histogram-free compact windowed scalar summary.
pub const WINDOW_COMPACT: Descriptor = crate::windowed::window_compact_descriptor::<i16>();

/// Descriptor for the direct normalized autocorrelation artifact.
pub const WINDOW_AUTOCORRELATION_Q30: Descriptor = Descriptor {
    id: "org.krabilorean/window/autocorrelation/direct-biased-q30/v1",
    history: History::RectangularWindow,
    representation: Representation::SignedQ {
        fractional_bits: 30,
    },
    minimum_samples: 2,
    complexity: Complexity::SamplesTimesLags,
    provenance: KRABILOREAN_V1,
    unit: FieldUnit::Dimensionless,
    shape: &FieldShape::Series { axis: "lag" },
};

/// Descriptor for the exact `i16` shared-ring rolling feature collection.
pub const ROLLING_WINDOW: Descriptor = Descriptor {
    id: "org.krabilorean/rolling/shared-ring-i16-exact/v1",
    history: History::RectangularWindow,
    representation: Representation::SignedRatio,
    minimum_samples: 0,
    complexity: Complexity::SamplesTimesLags,
    provenance: KRABILOREAN_ROLLING_V1,
    unit: FieldUnit::Mixed,
    shape: &FieldShape::Series { axis: "horizon" },
};

/// Descriptor for the `i16` type-selected window-shape collection.
pub const WINDOW_SHAPE: Descriptor = crate::windowed::shape::window_shape_descriptor::<i16>();

/// Descriptor for `i16` strict above-mean and decreasing-transition run lengths.
pub const WINDOW_RUN_LENGTHS: Descriptor =
    crate::windowed::shape::window_run_lengths_descriptor::<i16>();

/// Descriptor for `i16` strict successive-change threshold rate.
pub const WINDOW_DIFFERENCE_THRESHOLD: Descriptor =
    crate::windowed::shape::window_difference_threshold_descriptor::<i16>();

/// Descriptor for `i16` mean cubed lag-one difference.
pub const WINDOW_TIME_REVERSAL_ASYMMETRY: Descriptor =
    crate::windowed::shape::window_time_reversal_descriptor::<i16>();

/// Descriptor for `i16` data-range five- and ten-bin modal indices.
pub const WINDOW_DATA_RANGE_MODES: Descriptor =
    crate::windowed::shape::window_data_range_modes_descriptor::<i16>();

/// Descriptor for `i16` two-sample local linear-extrapolation error.
pub const DIAGNOSTIC_LOCAL_FORECAST_ERROR: Descriptor =
    crate::windowed::diagnostic::diagnostic_local_forecast_error_descriptor::<i16>();

/// Descriptor for `i16` strict pNN-style successive-change rate.
pub const DIAGNOSTIC_PNN_CHANGE_RATE: Descriptor =
    crate::windowed::diagnostic::diagnostic_pnn_change_rate_descriptor::<i16>();

/// Descriptor for `i16` strict above-mean and decreasing-transition stretches.
pub const DIAGNOSTIC_LONG_STRETCHES: Descriptor =
    crate::windowed::diagnostic::diagnostic_long_stretches_descriptor::<i16>();

/// Descriptor for `i16` lag-one mean cubed successive difference.
pub const DIAGNOSTIC_TIME_REVERSAL: Descriptor =
    crate::windowed::diagnostic::diagnostic_time_reversal_descriptor::<i16>();

/// Descriptor for adjacent two-symbol motif entropy.
pub const DIAGNOSTIC_MOTIF_ENTROPY: Descriptor = Descriptor {
    id: "org.krabilorean/window/diagnostic/motif2-entropy/complete-domain-q16/v1",
    history: History::RectangularWindow,
    representation: Representation::UnsignedQ {
        fractional_bits: 16,
    },
    minimum_samples: 2,
    complexity: Complexity::CapacitySquared,
    provenance: KRABILOREAN_DIAGNOSTIC_V1,
    unit: FieldUnit::Bits,
    shape: &FieldShape::Scalar,
};

/// Descriptor for lagged complete-domain histogram mutual information.
pub const DIAGNOSTIC_HISTOGRAM_MUTUAL_INFORMATION: Descriptor = Descriptor {
    id: "org.krabilorean/window/diagnostic/histogram-mi/complete-domain-q16/v1",
    history: History::RectangularWindow,
    representation: Representation::SignedQ {
        fractional_bits: 16,
    },
    minimum_samples: 2,
    complexity: Complexity::CapacitySquared,
    provenance: KRABILOREAN_DIAGNOSTIC_V1,
    unit: FieldUnit::Bits,
    shape: &FieldShape::Scalar,
};

/// Descriptor for adjacent-symbol transition structure.
pub const DIAGNOSTIC_TRANSITION_STRUCTURE: Descriptor = Descriptor {
    id: "org.krabilorean/window/diagnostic/transition-structure/complete-domain/v1",
    history: History::RectangularWindow,
    representation: Representation::Count,
    minimum_samples: 1,
    complexity: Complexity::CapacitySquared,
    provenance: KRABILOREAN_DIAGNOSTIC_V1,
    unit: FieldUnit::Mixed,
    shape: &FieldShape::Record {
        components: &[
            "transitions",
            "self_transitions",
            "upward_transitions",
            "downward_transitions",
            "occupied_edges",
            "strongest_edge",
            "self_transition_rate",
        ],
    },
};

/// Descriptor for `i16` strict positive and negative outlier event timing.
pub const DIAGNOSTIC_OUTLIER_TIMING: Descriptor =
    crate::windowed::diagnostic::diagnostic_outlier_timing_descriptor::<i16>();

/// Diagnostic descriptors in [`DiagnosticValues`](crate::windowed::diagnostic::DiagnosticValues) field order.
pub const DIAGNOSTIC_FIELDS: [Descriptor; 8] = [
    DIAGNOSTIC_LOCAL_FORECAST_ERROR,
    DIAGNOSTIC_PNN_CHANGE_RATE,
    DIAGNOSTIC_LONG_STRETCHES,
    DIAGNOSTIC_TIME_REVERSAL,
    DIAGNOSTIC_MOTIF_ENTROPY,
    DIAGNOSTIC_HISTOGRAM_MUTUAL_INFORMATION,
    DIAGNOSTIC_TRANSITION_STRUCTURE,
    DIAGNOSTIC_OUTLIER_TIMING,
];

/// Descriptor for the positive-lag Gaussian mutual-information curve.
pub const DYNAMICS_GAUSSIAN_MI_CURVE: Descriptor = Descriptor {
    id: "org.krabilorean/window/dynamics/gaussian-mi/full-energy-q30-to-q16/v1",
    history: History::RectangularWindow,
    representation: Representation::UnsignedQ {
        fractional_bits: 16,
    },
    minimum_samples: 2,
    complexity: Complexity::SamplesTimesLags,
    provenance: KRABILOREAN_DYNAMICS_V1,
    unit: FieldUnit::Bits,
    shape: &FieldShape::Series {
        axis: "positive-lag",
    },
};

/// Descriptor for the first strict interior local minimum of Gaussian mutual information.
pub const DYNAMICS_GAUSSIAN_MI_TIMESCALE: Descriptor = Descriptor {
    id: "org.krabilorean/window/dynamics/gaussian-mi/first-strict-minimum/v1",
    history: History::RectangularWindow,
    representation: Representation::Count,
    minimum_samples: 4,
    complexity: Complexity::LinearInCapacity,
    provenance: KRABILOREAN_DYNAMICS_V1,
    unit: FieldUnit::Index,
    shape: &FieldShape::Scalar,
};

/// Descriptor for successive two-dimensional delay-embedding Euclidean distances.
pub const DYNAMICS_EMBEDDING_DISTANCES: Descriptor = Descriptor {
    id: "org.krabilorean/window/dynamics/embed2/successive-euclidean-q16/v1",
    history: History::RectangularWindow,
    representation: Representation::UnsignedQ {
        fractional_bits: 16,
    },
    minimum_samples: 3,
    complexity: Complexity::LinearInSamples,
    provenance: KRABILOREAN_DYNAMICS_V1,
    unit: FieldUnit::Sample,
    shape: &FieldShape::Series {
        axis: "embedding-step",
    },
};

/// Descriptor for the exponential-shape variance/mean-squared discrepancy.
pub const DYNAMICS_EMBEDDING_EXPONENTIAL_SHAPE: Descriptor = Descriptor {
    id: "org.krabilorean/window/dynamics/embed2/exponential-shape-moment-ratio-q16/v1",
    history: History::RectangularWindow,
    representation: Representation::UnsignedQ {
        fractional_bits: 16,
    },
    minimum_samples: 3,
    complexity: Complexity::LinearInSamples,
    provenance: KRABILOREAN_DYNAMICS_V1,
    unit: FieldUnit::Dimensionless,
    shape: &FieldShape::Scalar,
};

/// Descriptor for minimum-residual two-segment fluctuation scaling.
pub const DYNAMICS_FLUCTUATION_CROSSOVER: Descriptor = Descriptor {
    id: "org.krabilorean/window/dynamics/fluctuation-crossover/segmented-q16-ols/v1",
    history: History::RectangularWindow,
    representation: Representation::SignedQ {
        fractional_bits: 16,
    },
    minimum_samples: 4,
    complexity: Complexity::CapacitySquared,
    provenance: KRABILOREAN_DYNAMICS_V1,
    unit: FieldUnit::Mixed,
    shape: &FieldShape::Record {
        components: &[
            "low_scale_end",
            "high_scale_start",
            "low_slope",
            "high_slope",
            "combined_residual_q32",
            "residual_reduction",
            "usable_points",
        ],
    },
};

/// Descriptor for the reusable unnormalized one-sided power spectrum.
pub const SPECTRAL_POWER: Descriptor = Descriptor {
    id: "org.krabilorean/window/spectral/one-sided-power/q30-roots/v1",
    history: History::RectangularWindow,
    representation: Representation::UnsignedInteger,
    minimum_samples: 4,
    complexity: Complexity::CapacitySquared,
    provenance: KRABILOREAN_SPECTRAL_V1,
    unit: FieldUnit::SampleSquared,
    shape: &FieldShape::Series {
        axis: "frequency-bin",
    },
};

/// Descriptor for total non-DC and configured low-band power.
pub const SPECTRAL_BAND_POWER: Descriptor = Descriptor {
    id: "org.krabilorean/window/spectral/band-power/non-dc-u64/v1",
    history: History::RectangularWindow,
    representation: Representation::UnsignedInteger,
    minimum_samples: 4,
    complexity: Complexity::LinearInCapacity,
    provenance: KRABILOREAN_SPECTRAL_V1,
    unit: FieldUnit::SampleSquared,
    shape: &FieldShape::Record {
        components: &["total_non_dc_power", "low_band_power"],
    },
};

/// Descriptor for the strongest non-DC power bin.
pub const SPECTRAL_DOMINANT_BIN: Descriptor = Descriptor {
    id: "org.krabilorean/window/spectral/dominant-bin/non-dc-low-tie/v1",
    history: History::RectangularWindow,
    representation: Representation::UnsignedInteger,
    minimum_samples: 4,
    complexity: Complexity::LinearInCapacity,
    provenance: KRABILOREAN_SPECTRAL_V1,
    unit: FieldUnit::Bin,
    shape: &FieldShape::Scalar,
};

/// Descriptor for the first bin reaching half of non-DC power.
pub const SPECTRAL_MEDIAN_POWER_BIN: Descriptor = Descriptor {
    id: "org.krabilorean/window/spectral/median-power-bin/non-dc/v1",
    history: History::RectangularWindow,
    representation: Representation::UnsignedInteger,
    minimum_samples: 4,
    complexity: Complexity::LinearInCapacity,
    provenance: KRABILOREAN_SPECTRAL_V1,
    unit: FieldUnit::Bin,
    shape: &FieldShape::Scalar,
};

/// Descriptor for the power-weighted spectral centroid.
pub const SPECTRAL_CENTROID: Descriptor = Descriptor {
    id: "org.krabilorean/window/spectral/centroid-bin/non-dc-q16/v1",
    history: History::RectangularWindow,
    representation: Representation::UnsignedQ {
        fractional_bits: 16,
    },
    minimum_samples: 4,
    complexity: Complexity::LinearInCapacity,
    provenance: KRABILOREAN_SPECTRAL_V1,
    unit: FieldUnit::Bin,
    shape: &FieldShape::Scalar,
};

/// Descriptor for the power-weighted spectral population spread.
pub const SPECTRAL_SPREAD: Descriptor = Descriptor {
    id: "org.krabilorean/window/spectral/spread-bin/non-dc-q16/v1",
    history: History::RectangularWindow,
    representation: Representation::UnsignedQ {
        fractional_bits: 16,
    },
    minimum_samples: 4,
    complexity: Complexity::LinearInCapacity,
    provenance: KRABILOREAN_SPECTRAL_V1,
    unit: FieldUnit::Bin,
    shape: &FieldShape::Scalar,
};

/// Descriptor for the configured cumulative-power roll-off bin.
pub const SPECTRAL_ROLL_OFF: Descriptor = Descriptor {
    id: "org.krabilorean/window/spectral/roll-off-bin/non-dc-rational/v1",
    history: History::RectangularWindow,
    representation: Representation::UnsignedInteger,
    minimum_samples: 4,
    complexity: Complexity::LinearInCapacity,
    provenance: KRABILOREAN_SPECTRAL_V1,
    unit: FieldUnit::Bin,
    shape: &FieldShape::Scalar,
};

/// Descriptor for non-DC Shannon spectral entropy.
pub const SPECTRAL_ENTROPY: Descriptor = Descriptor {
    id: "org.krabilorean/window/spectral/entropy/non-dc-q16/v1",
    history: History::RectangularWindow,
    representation: Representation::UnsignedQ {
        fractional_bits: 16,
    },
    minimum_samples: 4,
    complexity: Complexity::LinearInCapacity,
    provenance: KRABILOREAN_SPECTRAL_V1,
    unit: FieldUnit::Bits,
    shape: &FieldShape::Scalar,
};

/// Spectral artifact and scalar descriptors in stable profile interpretation order.
pub const SPECTRAL_FIELDS: [Descriptor; 8] = [
    SPECTRAL_POWER,
    SPECTRAL_BAND_POWER,
    SPECTRAL_DOMINANT_BIN,
    SPECTRAL_MEDIAN_POWER_BIN,
    SPECTRAL_CENTROID,
    SPECTRAL_SPREAD,
    SPECTRAL_ROLL_OFF,
    SPECTRAL_ENTROPY,
];

/// Descriptor for linear-detrended fluctuation scaling exponent.
pub const FRACTAL_DFA: Descriptor = Descriptor {
    id: "org.krabilorean/window/fractal/dfa/nonoverlap-linear-q16/v1",
    history: History::RectangularWindow,
    representation: Representation::SignedQ {
        fractional_bits: 16,
    },
    minimum_samples: 10,
    complexity: Complexity::SamplesTimesScales,
    provenance: KRABILOREAN_FRACTAL_V1,
    unit: FieldUnit::Dimensionless,
    shape: &FieldShape::Scalar,
};

/// Descriptor for population-standard-deviation rescaled-range Hurst exponent.
pub const FRACTAL_HURST: Descriptor = Descriptor {
    id: "org.krabilorean/window/fractal/hurst/rescaled-range-population-q16/v1",
    history: History::RectangularWindow,
    representation: Representation::SignedQ {
        fractional_bits: 16,
    },
    minimum_samples: 10,
    complexity: Complexity::SamplesTimesScales,
    provenance: KRABILOREAN_FRACTAL_V1,
    unit: FieldUnit::Dimensionless,
    shape: &FieldShape::Scalar,
};

/// Descriptor for standard normalized-offset Higuchi fractal dimension.
pub const FRACTAL_HIGUCHI: Descriptor = Descriptor {
    id: "org.krabilorean/window/fractal/higuchi/normalized-offset-q16/v1",
    history: History::RectangularWindow,
    representation: Representation::SignedQ {
        fractional_bits: 16,
    },
    minimum_samples: 3,
    complexity: Complexity::SamplesTimesScales,
    provenance: KRABILOREAN_FRACTAL_V1,
    unit: FieldUnit::Dimensionless,
    shape: &FieldShape::Scalar,
};

/// Descriptor for amplitude-path Katz fractal dimension (values above signed Q16.16 yield `DimensionOutOfRange`).
pub const FRACTAL_KATZ: Descriptor = Descriptor {
    id: "org.krabilorean/window/fractal/katz/amplitude-path-q16/v1",
    history: History::RectangularWindow,
    representation: Representation::SignedQ {
        fractional_bits: 16,
    },
    minimum_samples: 3,
    complexity: Complexity::LinearInSamples,
    provenance: KRABILOREAN_FRACTAL_V1,
    unit: FieldUnit::Dimensionless,
    shape: &FieldShape::Scalar,
};

/// Descriptor for three-state first-difference Petrosian fractal dimension.
pub const FRACTAL_PETROSIAN: Descriptor = Descriptor {
    id: "org.krabilorean/window/fractal/petrosian/difference-sign-q16/v1",
    history: History::RectangularWindow,
    representation: Representation::SignedQ {
        fractional_bits: 16,
    },
    minimum_samples: 2,
    complexity: Complexity::LinearInSamples,
    provenance: KRABILOREAN_FRACTAL_V1,
    unit: FieldUnit::Dimensionless,
    shape: &FieldShape::Scalar,
};

/// Descriptor for unordered-pair inclusive-Chebyshev sample entropy in nats.
pub const FRACTAL_SAMPLE_ENTROPY: Descriptor = Descriptor {
    id: "org.krabilorean/window/fractal/sample-entropy/unordered-inclusive-nats-q16/v1",
    history: History::RectangularWindow,
    representation: Representation::SignedQ {
        fractional_bits: 16,
    },
    minimum_samples: 3,
    complexity: Complexity::CapacitySquared,
    provenance: KRABILOREAN_FRACTAL_V1,
    unit: FieldUnit::Nats,
    shape: &FieldShape::Scalar,
};

/// Static storage and work dimensions for one concrete distribution policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DistributionRequirements {
    /// Maximum exposed bucket or candidate slots.
    pub bucket_slots: usize,
    /// Bytes retained by the concrete state on the compiling target.
    pub state_bytes: usize,
    /// Bytes in its borrowed snapshot on the compiling target.
    pub snapshot_bytes: usize,
    /// Worst-case work for one accepted update.
    pub update: Complexity,
    /// Worst-case work for one merge.
    pub merge: Complexity,
    /// Worst-case work for mode, occupancy, quantile, or tail queries.
    pub query: Complexity,
    /// Whether bucket counts preserve every accepted sample exactly.
    pub exact: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn representation_scaled_updates_only_q_and_ratio_variants() {
        assert_eq!(
            Representation::SignedRatio.scaled(0),
            Representation::SignedRatio
        );
        assert_eq!(
            Representation::SignedQ { fractional_bits: 8 }.scaled(4),
            Representation::SignedQ {
                fractional_bits: 12
            }
        );
        assert_eq!(
            Representation::UnsignedQ { fractional_bits: 8 }.scaled(4),
            Representation::UnsignedQ {
                fractional_bits: 12
            }
        );
        assert_eq!(
            Representation::SignedRatio.scaled(4),
            Representation::SignedRatioQ { fractional_bits: 4 }
        );
        assert_eq!(
            Representation::UnsignedRatio.scaled(4),
            Representation::UnsignedRatioQ { fractional_bits: 4 }
        );
        assert_eq!(
            Representation::UnsignedWideRatio.scaled(4),
            Representation::UnsignedWideRatioQ { fractional_bits: 4 }
        );
        assert_eq!(
            Representation::SignedRatioQ { fractional_bits: 4 }.scaled(4),
            Representation::SignedRatioQ { fractional_bits: 8 }
        );
        assert_eq!(
            Representation::UnsignedRatioQ { fractional_bits: 4 }.scaled(4),
            Representation::UnsignedRatioQ { fractional_bits: 8 }
        );
        assert_eq!(
            Representation::UnsignedWideRatioQ { fractional_bits: 4 }.scaled(4),
            Representation::UnsignedWideRatioQ { fractional_bits: 8 }
        );
        for unchanged in [
            Representation::I8,
            Representation::I16,
            Representation::I32,
            Representation::U8,
            Representation::U16,
            Representation::U32,
            Representation::F32,
            Representation::F64,
            Representation::Count,
            Representation::UnsignedInteger,
        ] {
            assert_eq!(unchanged.scaled(8), unchanged);
        }
    }

    #[test]
    fn static_descriptors_compose_expected_ids() {
        assert_eq!(
            ONLINE_MINIMUM.id,
            "org.krabilorean/online/minimum/i16-u32/v1"
        );
        assert_eq!(
            ONLINE_MAXIMUM.id,
            "org.krabilorean/online/maximum/i16-u32/v1"
        );
        assert_eq!(
            ONLINE_EXTREMA.id,
            "org.krabilorean/online/extrema/i16-u32/v1"
        );
        assert_eq!(
            ONLINE_RAW_MOMENTS.id,
            "org.krabilorean/online/raw-moments/i16-u32-i64-u64/v1"
        );
        assert_eq!(
            ONLINE_POPULATION_VARIANCE.id,
            "org.krabilorean/online/population-variance/i16-u32-u128-u64/v1"
        );
        assert_eq!(
            ONLINE_THRESHOLD_CROSSINGS.id,
            "org.krabilorean/online/threshold-crossings/inclusive-high-i16-u32/v2"
        );
        assert_eq!(
            ONLINE_THRESHOLD_RUNS.id,
            "org.krabilorean/online/threshold-runs/strict-high-i16-u32/v2"
        );
        assert_eq!(
            ONLINE_INTERVAL_HISTORY.id,
            "org.krabilorean/online/interval-history/manual-oldest-replacement-u32/v1"
        );
        assert_eq!(
            ONLINE_STRATIFIED.id,
            "org.krabilorean/online/stratified/direct-index-u32/v1"
        );
        assert_eq!(
            ONLINE_SUCCESSIVE_DIFFERENCE.id,
            "org.krabilorean/online/mean-absolute-successive-difference/i16-u32-u64/v2"
        );
        assert_eq!(
            ONLINE_LINEAR_HISTOGRAM.id,
            "org.krabilorean/online/linear-histogram/inclusive-i16-u32/v1"
        );
        assert_eq!(
            ONLINE_POWER_OF_TWO_HISTOGRAM.id,
            "org.krabilorean/online/power-of-two-histogram/signed-i16-u32/v2"
        );
        assert_eq!(
            ONLINE_EXACT_CATEGORICAL.id,
            "org.krabilorean/online/exact-categorical/sorted-reject-new-i16-u32/v1"
        );
        assert_eq!(
            ONLINE_BOUNDED_HEAVY_HITTERS.id,
            "org.krabilorean/online/heavy-hitters/misra-gries-i16-u32/v1"
        );
        assert_eq!(WINDOW_BASIC.id, "org.krabilorean/window/basic/i16-exact/v1");
        assert_eq!(
            WINDOW_COMPACT.id,
            "org.krabilorean/window/compact-scalars/i16-exact/v1"
        );
        assert_eq!(WINDOW_SHAPE.id, "org.krabilorean/window/shape/i16-exact/v1");
        assert_eq!(
            WINDOW_RUN_LENGTHS.id,
            "org.krabilorean/window/run-lengths/strict-i16/v1"
        );
        assert_eq!(
            WINDOW_DIFFERENCE_THRESHOLD.id,
            "org.krabilorean/window/difference-threshold/strict-i16/v1"
        );
        assert_eq!(
            WINDOW_TIME_REVERSAL_ASYMMETRY.id,
            "org.krabilorean/window/time-reversal/mean-cubed-lag1-i16-i64/v1"
        );
        assert_eq!(
            WINDOW_DATA_RANGE_MODES.id,
            "org.krabilorean/window/data-range-mode/inclusive-i16/v1"
        );
        assert_eq!(
            adaptive_ew_variance(3).id,
            "org.krabilorean/online/ew-variance/west-i16-u32-q/v1"
        );
        assert_eq!(
            adaptive_ew_variance(3).representation,
            Representation::UnsignedQ {
                fractional_bits: 32
            }
        );
        assert_eq!(
            adaptive_ew_variance(3).history,
            History::ExponentiallyWeighted { alpha_shift: 3 }
        );
        assert_eq!(
            ADAPTIVE_HIGHER_MOMENTS.id,
            "org.krabilorean/online/population-skewness-excess-kurtosis/i16-u32-q16/v1"
        );
        assert_eq!(ADAPTIVE_LAG_CORRELATION.minimum_samples, 3);
        assert_eq!(
            adaptive_ordinal_drift::<u16>(16).id,
            "org.krabilorean/online/recent-ordinal-drift/signed-ratio-u16/v1"
        );
        assert_eq!(
            adaptive_ordinal_drift::<u16>(16).shape,
            &FieldShape::Record {
                components: &["short", "long"],
            }
        );
        assert_eq!(
            adaptive_transient(2).id,
            "org.krabilorean/online/ew-residual-surprise/strict-i16-u32-q/v1"
        );
        assert_eq!(
            ADAPTIVE_RETUNABLE_HISTOGRAM.id,
            "org.krabilorean/online/retunable-linear-histogram/epoch-i16-u32/v1"
        );
        assert_eq!(ADAPTIVE_RETUNABLE_HISTOGRAM.minimum_samples, 0);
        assert_eq!(
            ADAPTIVE_RETUNABLE_HISTOGRAM.complexity,
            Complexity::LinearInCapacity
        );
        assert_eq!(
            ADAPTIVE_P2_QUANTILE.id,
            "org.krabilorean/online/p2-quantile/i16-u32-q16/v2"
        );
        assert_eq!(
            ADAPTIVE_CENTROIDS.id,
            "org.krabilorean/online/adaptive-centroids/closest-pair-i16-u32-q16/v1"
        );
        assert_eq!(SPECTRAL_FIELDS.len(), 8);
        assert_eq!(
            SPECTRAL_DOMINANT_BIN.representation,
            Representation::UnsignedInteger
        );
        assert_eq!(
            SPECTRAL_MEDIAN_POWER_BIN.representation,
            Representation::UnsignedInteger
        );
        assert_eq!(
            SPECTRAL_ROLL_OFF.representation,
            Representation::UnsignedInteger
        );
    }

    #[test]
    fn longest_fixed_point_ids_fit_composed_capacity() {
        type F32Q32 = const_fixed::FixedI32<const_fixed::types::extra::U32>;
        let masd = crate::online::successive_difference_descriptor::<F32Q32, u32>();
        assert_eq!(masd.id.len(), COMPOSED_ID_CAPACITY);
        assert_eq!(
            masd.representation,
            Representation::UnsignedRatioQ {
                fractional_bits: 32
            }
        );

        let bytes = compose_id_bytes("org.krabilorean/test", &["i16", "-", "u32"], "v1");
        let len = composed_id_len("org.krabilorean/test", &["i16", "-", "u32"], "v1");
        assert_eq!(&bytes[..len], b"org.krabilorean/test/i16-u32/v1");
    }

    #[test]
    #[should_panic(expected = "COMPOSED_ID_CAPACITY")]
    fn composed_id_rejects_strings_longer_than_capacity() {
        let _ = composed_id_len(
            "org.krabilorean/excessively-long-family-name-for-overflow-check",
            &["very-long-variant-segment"],
            "v1",
        );
    }

    #[test]
    fn online_and_container_descriptors_and_requirements_match_contracts() {
        use const_fixed::FixedI16;
        use const_fixed::types::extra::U4;

        use crate::arithmetic::NearestTiesAway;
        use crate::capture::{CaptureTrigger, CaptureTriggerConfig};
        use crate::distribution::Quantile;
        use crate::float::Finite;
        use crate::histogram::{ConstBounds, HistogramBounds, PrecomputedBounds};
        use crate::interval::{IntervalHistory, interval_history_descriptor};
        use crate::online::{
            CentroidHistogram, Directional, EwMean, EwVariance, ExactCategoricalTable, ExpandOnly,
            Extrema, HeavyHitters, HigherMoments, HysteresisMargin, LagCorrelations,
            LinearHistogram, Margin, Maximum, Minimum, OrdinalDrift, P2Quantile, PositiveDeviation,
            PowerOfTwoHistogram, RetunableHistogram, Rising, RunningMoments, SuccessiveDifference,
            ThresholdCrossings, ThresholdRuns, TransientConfig, TransientIndicator,
            adaptive_centroids_descriptor, ew_variance_descriptor, exact_categorical_descriptor,
            extrema_descriptor, heavy_hitters_descriptor, higher_moments_descriptor,
            linear_histogram_profile, maximum_descriptor, minimum_descriptor,
            p2_quantile_descriptor, population_variance_descriptor, power_of_two_histogram_profile,
            raw_moments_descriptor, retunable_histogram_descriptor,
            successive_difference_descriptor, threshold_crossings_descriptor,
            threshold_runs_descriptor, transient_descriptor,
        };
        use crate::policy::{Checked, Saturating};
        use crate::profiles::core_merge_profile;
        use crate::stratified::{Banded, Stratified, banded_descriptor, stratified_descriptor};

        assert_eq!(
            Minimum::<Checked, u32, i16>::new().descriptor(),
            minimum_descriptor::<i16, u32>()
        );
        assert_eq!(
            Minimum::<Checked, u32, Finite<f32>>::new()
                .descriptor()
                .representation,
            Representation::F32
        );
        assert_eq!(
            Maximum::<Checked, u32, Finite<f64>>::new()
                .descriptor()
                .representation,
            Representation::F64
        );
        assert_eq!(
            Maximum::<Checked, u32, i16>::new().descriptor(),
            maximum_descriptor::<i16, u32>()
        );
        assert_eq!(
            Extrema::<Checked, u32, i16>::new().descriptor(),
            extrema_descriptor::<i16, u32>()
        );

        let moments = RunningMoments::<Checked, u32, i16>::new();
        assert_eq!(moments.descriptor(), raw_moments_descriptor::<i16, u32>());
        assert_eq!(
            moments.population_variance_descriptor(),
            population_variance_descriptor::<i16, u32>()
        );
        let fixed_moments = RunningMoments::<Checked, u32, FixedI16<U4>>::new();
        assert_eq!(
            fixed_moments.descriptor().representation,
            Representation::SignedRatioQ { fractional_bits: 4 }
        );
        assert_eq!(
            fixed_moments
                .population_variance_descriptor()
                .representation,
            Representation::UnsignedWideRatioQ { fractional_bits: 8 }
        );

        let ewma = EwMean::<3, 12, NearestTiesAway, Checked, u32, FixedI16<U4>>::new();
        assert_eq!(
            ewma.descriptor().id,
            "org.krabilorean/online/ew-mean/i16q4-u32-q/v1"
        );
        assert_eq!(
            ewma.descriptor().representation,
            Representation::SignedQ {
                fractional_bits: 16
            }
        );

        let ew_var = EwVariance::<3, 16, NearestTiesAway, Checked, u32, FixedI16<U4>>::new();
        assert_eq!(
            ew_var.descriptor(),
            ew_variance_descriptor::<FixedI16<U4>, u32>(3)
        );
        assert_eq!(
            ew_var.descriptor().representation,
            Representation::UnsignedQ {
                fractional_bits: 40
            }
        );

        assert_eq!(
            HigherMoments::<Checked, u32, i16>::new().descriptor(),
            higher_moments_descriptor::<i16, u32>()
        );
        assert_eq!(
            LagCorrelations::<2, Checked, u32, i16>::new().descriptor(),
            ADAPTIVE_LAG_CORRELATION
        );
        assert_eq!(
            OrdinalDrift::<4, 8, Checked, u16, i16>::new().descriptor(),
            adaptive_ordinal_drift::<u16>(8)
        );
        assert_eq!(
            SuccessiveDifference::<Checked, u32, i16>::new().descriptor(),
            successive_difference_descriptor::<i16, u32>()
        );
        assert_eq!(
            ThresholdCrossings::<Checked, u32, i16>::new(0).descriptor(),
            threshold_crossings_descriptor::<i16, u32>()
        );
        assert_eq!(
            ThresholdRuns::<Checked, u32, i16>::new(0).descriptor(),
            threshold_runs_descriptor::<i16, u32>()
        );

        let bounds = HistogramBounds::new(-10_i16, 10).unwrap();
        let runtime_hist = LinearHistogram::<4, Checked, u32, i16>::new(bounds).unwrap();
        assert_eq!(
            runtime_hist.descriptor().profile,
            linear_histogram_profile::<i16, u32>()
        );
        assert_eq!(runtime_hist.requirements().bucket_slots, 6);
        assert!(runtime_hist.requirements().exact);
        let sat_hist = LinearHistogram::<4, Saturating, u32, i16>::new(bounds).unwrap();
        assert!(!sat_hist.requirements().exact);

        let pre_bounds = PrecomputedBounds::<4, i16>::new(bounds).unwrap();
        let pre_hist =
            LinearHistogram::<4, Checked, u32, i16, PrecomputedBounds<4, i16>>::new(pre_bounds)
                .unwrap();
        assert_eq!(pre_hist.descriptor(), runtime_hist.descriptor());

        let const_hist =
            LinearHistogram::<4, Checked, u32, i16, ConstBounds<-10, 10>>::new(ConstBounds)
                .unwrap();
        assert_eq!(const_hist.descriptor(), runtime_hist.descriptor());

        let signed_pow2 = PowerOfTwoHistogram::<8, Checked, u32, i16>::new();
        assert_eq!(
            signed_pow2.descriptor().profile,
            power_of_two_histogram_profile::<i16, u32>()
        );
        assert_eq!(
            signed_pow2.descriptor().profile.complexity,
            Complexity::LinearInCapacity
        );
        assert_eq!(signed_pow2.descriptor().buckets, 8);
        assert_eq!(signed_pow2.requirements().bucket_slots, 8);
        assert!(signed_pow2.requirements().exact);
        let sat_pow2 = PowerOfTwoHistogram::<8, Saturating, u32, i16>::new();
        assert!(!sat_pow2.requirements().exact);
        let unsigned_pow2 = PowerOfTwoHistogram::<8, Checked, u32, u16>::new();
        assert_eq!(
            unsigned_pow2.descriptor().profile,
            power_of_two_histogram_profile::<u16, u32>()
        );
        assert_eq!(
            unsigned_pow2.descriptor().profile.provenance,
            KRABILOREAN_UNSIGNED_LOG_HISTOGRAM_V1
        );

        let cat = ExactCategoricalTable::<4, Checked, u32, i16>::new();
        assert_eq!(
            cat.descriptor().profile,
            exact_categorical_descriptor::<i16, u32>()
        );
        assert_eq!(cat.descriptor().full_table, FullTableBehavior::RejectNew);
        assert!(cat.requirements().exact);
        let sat_cat = ExactCategoricalTable::<4, Saturating, u32, i16>::new();
        assert!(!sat_cat.requirements().exact);

        let hh = HeavyHitters::<4, Checked, u32, i16>::new();
        assert_eq!(
            hh.descriptor().profile,
            heavy_hitters_descriptor::<i16, u32>()
        );
        assert_eq!(
            hh.descriptor().full_table,
            FullTableBehavior::ReduceCounters
        );
        assert!(!hh.requirements().exact);

        let centroids = CentroidHistogram::<4, Checked, u32, i16>::new();
        assert_eq!(
            centroids.descriptor(),
            adaptive_centroids_descriptor::<i16, u32>()
        );
        assert_eq!(
            centroids.descriptor().complexity,
            Complexity::CapacitySquared
        );
        assert_eq!(centroids.requirements().bucket_slots, 4);
        assert!(!centroids.requirements().exact);

        let median = Quantile::new(1, 2).unwrap();
        let p90 = Quantile::new(9, 10).unwrap();
        let p2 = P2Quantile::<u32, i16>::new(median).unwrap();
        assert_eq!(
            p2.descriptor(),
            P2QuantileDescriptor {
                profile: p2_quantile_descriptor::<i16, u32>(),
                quantile: median,
            }
        );
        let p2_high = P2Quantile::<u32, i16>::new(p90).unwrap();
        assert_ne!(p2.descriptor(), p2_high.descriptor());
        assert_eq!(p2_high.descriptor().quantile, p90);

        let mut retunable =
            RetunableHistogram::<4, Checked, ExpandOnly, u32, i16>::new(bounds).unwrap();
        assert_eq!(
            retunable.descriptor(),
            RetunableHistogramDescriptor {
                profile: retunable_histogram_descriptor::<i16, u32>(),
                lower: -10,
                upper: 10,
                bins: 4,
                epoch: 0,
                retune_policy: RetunePolicyDescriptor::ExpandOnly,
            }
        );
        retunable.update(25).unwrap();
        retunable.complete_epoch().unwrap();
        assert_eq!(retunable.descriptor().epoch, 1);
        assert_eq!(retunable.descriptor().upper, 25);

        let pre_retunable =
            RetunableHistogram::<4, Checked, ExpandOnly, u32, i16, PrecomputedBounds<4, i16>>::new(
                pre_bounds,
            )
            .unwrap();
        assert_eq!(
            pre_retunable.descriptor(),
            RetunableHistogramDescriptor {
                profile: retunable_histogram_descriptor::<i16, u32>(),
                lower: -10,
                upper: 10,
                bins: 4,
                epoch: 0,
                retune_policy: RetunePolicyDescriptor::ExpandOnly,
            }
        );

        let margin_retunable =
            RetunableHistogram::<4, Checked, Margin<15>, u32, i16>::new(bounds).unwrap();
        assert_eq!(
            margin_retunable.descriptor().retune_policy,
            RetunePolicyDescriptor::Margin { percent: 15 }
        );
        let hyst_retunable =
            RetunableHistogram::<4, Checked, HysteresisMargin<10, 20>, u32, i16>::new(bounds)
                .unwrap();
        assert_eq!(
            hyst_retunable.descriptor().retune_policy,
            RetunePolicyDescriptor::HysteresisMargin {
                trigger_percent: 10,
                margin_percent: 20,
            }
        );

        let strict_cfg = TransientConfig::new(4, 512).unwrap();
        let strict_tr = TransientIndicator::<
            3,
            16,
            PositiveDeviation,
            NearestTiesAway,
            Checked,
            u32,
            i16,
        >::new(strict_cfg)
        .unwrap();
        let strict_desc = strict_tr.descriptor();
        assert_eq!(
            strict_desc.profile.id,
            transient_descriptor::<i16, u32>(3).id
        );
        assert_eq!(strict_desc.profile.minimum_samples, 4);
        assert!(!strict_desc.saturating);

        let dir_cfg = TransientConfig::<Directional<Rising>>::directional(3, 512, 5).unwrap();
        let dir_tr = TransientIndicator::<
            3,
            16,
            Directional<Rising>,
            NearestTiesAway,
            Saturating,
            u32,
            i16,
        >::new(dir_cfg)
        .unwrap();
        let dir_desc = dir_tr.descriptor();
        assert_eq!(
            dir_desc.profile.id,
            "org.krabilorean/online/ew-residual-surprise/directional-i16-u32-q/v1"
        );
        assert!(dir_desc.saturating);

        let trigger = CaptureTrigger::<3, 4, 8, _, NearestTiesAway, Checked, u32, i16>::new(
            CaptureTriggerConfig::new(100, 50, strict_cfg),
        )
        .unwrap();
        let trig_desc = trigger.descriptor();
        assert_eq!(trig_desc.alpha_shift, 3);
        assert_eq!(trig_desc.short_ordinal_samples, 4);
        assert_eq!(trig_desc.long_ordinal_samples, 8);
        assert_eq!(trig_desc.variance_threshold_q32, 100);
        assert_eq!(trig_desc.ordinal_divergence_threshold_q16, 50);

        let history = IntervalHistory::<_, 4, u32>::new(core_merge_profile::<Checked, i16>());
        assert_eq!(
            history.descriptor().profile,
            interval_history_descriptor::<u32>()
        );
        assert_eq!(history.descriptor().retained_intervals, 4);

        let strat = Stratified::<_, 3, u32>::new(core_merge_profile::<Checked, i16>()).unwrap();
        assert_eq!(strat.descriptor().samples, stratified_descriptor::<u32>());
        assert_eq!(strat.descriptor().groups, 3);

        let banded =
            Banded::<_, 3, u32, i16>::new(bounds, core_merge_profile::<Checked, i16>()).unwrap();
        assert_eq!(banded.descriptor().samples, banded_descriptor::<i16, u32>());
        assert_eq!(banded.descriptor().lower, -10);
        assert_eq!(banded.descriptor().upper, 10);
    }

    #[test]
    fn rolling_and_windowed_descriptors_match_contracts() {
        use const_fixed::FixedI16;
        use const_fixed::types::extra::U4;

        use crate::histogram::{ConstBounds, HistogramBounds, PrecomputedBounds};
        use crate::policy::Checked;
        use crate::rolling::{
            DeferredRolling, EagerRolling, RollingPersonality, categorical_rolling_profile,
            linear_rolling_profile, linear_rolling_profile_with, power_of_two_rolling_profile,
            rolling_window_descriptor, scalar_rolling_profile,
        };
        use crate::windowed::shape::{
            ShapeBuilder, window_data_range_modes_descriptor,
            window_difference_threshold_descriptor, window_run_lengths_descriptor,
            window_shape_descriptor, window_time_reversal_descriptor,
        };
        use crate::windowed::spectral::{
            DirectDft, PeriodicHann, Radix2Fft, RemoveMean, SpectralConfig, SpectralProfile,
            SpectralRounding,
        };
        use crate::windowed::{
            BasicProfile, CompactProfile, window_basic_descriptor, window_compact_descriptor,
        };

        assert_eq!(rolling_window_descriptor::<i16>(), ROLLING_WINDOW);
        assert_eq!(ROLLING_WINDOW.unit, FieldUnit::Mixed);
        assert_eq!(
            rolling_window_descriptor::<i32>().id,
            "org.krabilorean/rolling/shared-ring-i32-exact/v1"
        );
        let scalar = scalar_rolling_profile::<1, i16>(0, [1]).unwrap();
        let mut storage_a = [0_i16; 8];
        let deferred =
            DeferredRolling::<8, 1, _, 1, Checked, u32, i16>::new(&mut storage_a, [4], scalar)
                .unwrap();
        assert_eq!(
            deferred.descriptor().personality,
            RollingPersonality::Deferred
        );
        assert_eq!(deferred.descriptor().capacity, 8);
        assert_eq!(deferred.descriptor().distribution_bounds, None);
        assert_eq!(deferred.descriptor().samples_seen_counter_bits, 32);

        let mut storage_b = [0_i16; 8];
        let eager = EagerRolling::<8, 1, _, 1, Checked, u16, i16>::new(&mut storage_b, [4], scalar)
            .unwrap();
        assert_eq!(eager.descriptor().personality, RollingPersonality::Eager);
        assert_eq!(eager.descriptor().distribution_bounds, None);
        assert_eq!(eager.descriptor().samples_seen_counter_bits, 16);

        let bounds = HistogramBounds::new(-10_i16, 10).unwrap();
        let wide_bounds = HistogramBounds::new(0_i16, 100).unwrap();
        let linear_a = linear_rolling_profile::<4, 1, u16, i16>(0, bounds, [1]).unwrap();
        let linear_b = linear_rolling_profile::<4, 1, u16, i16>(0, wide_bounds, [1]).unwrap();
        let mut storage_c = [0_i16; 8];
        let deferred_linear_a =
            DeferredRolling::<8, 1, _, 1, Checked, u32, i16>::new(&mut storage_c, [4], linear_a)
                .unwrap();
        let mut storage_d = [0_i16; 8];
        let deferred_linear_b =
            DeferredRolling::<8, 1, _, 1, Checked, u32, i16>::new(&mut storage_d, [4], linear_b)
                .unwrap();
        assert_eq!(
            deferred_linear_a.descriptor().distribution_bounds,
            Some(bounds)
        );
        assert_eq!(
            deferred_linear_b.descriptor().distribution_bounds,
            Some(wide_bounds)
        );
        assert_ne!(
            deferred_linear_a.descriptor(),
            deferred_linear_b.descriptor()
        );

        let pre_linear = linear_rolling_profile_with::<4, 1, u16, i16, PrecomputedBounds<4, i16>>(
            0,
            PrecomputedBounds::<4, i16>::new(bounds).unwrap(),
            [1],
        )
        .unwrap();
        let mut storage_e = [0_i16; 8];
        let eager_pre =
            EagerRolling::<8, 1, _, 1, Checked, u32, i16>::new(&mut storage_e, [4], pre_linear)
                .unwrap();
        assert_eq!(eager_pre.descriptor().distribution_bounds, Some(bounds));

        let const_linear = linear_rolling_profile_with::<4, 1, u16, i16, ConstBounds<-10, 10>>(
            0,
            ConstBounds,
            [1],
        )
        .unwrap();
        let mut storage_f = [0_i16; 8];
        let deferred_const = DeferredRolling::<8, 1, _, 1, Checked, u32, i16>::new(
            &mut storage_f,
            [4],
            const_linear,
        )
        .unwrap();
        assert_eq!(
            deferred_const.descriptor().distribution_bounds,
            Some(bounds)
        );

        let pow2_profile = power_of_two_rolling_profile::<8, 1, u16, i16>(0, [1]).unwrap();
        let mut storage_g = [0_i16; 8];
        let deferred_pow2 = DeferredRolling::<8, 1, _, 1, Checked, u32, i16>::new(
            &mut storage_g,
            [4],
            pow2_profile,
        )
        .unwrap();
        assert_eq!(deferred_pow2.descriptor().distribution_bounds, None);

        let cat_profile = categorical_rolling_profile::<4, 1, u16, i16>(0, [1]).unwrap();
        let mut storage_h = [0_i16; 8];
        let deferred_cat =
            DeferredRolling::<8, 1, _, 1, Checked, u32, i16>::new(&mut storage_h, [4], cat_profile)
                .unwrap();
        assert_eq!(deferred_cat.descriptor().distribution_bounds, None);

        let basic = BasicProfile::<16, 4, 2, u32, i16>::new(bounds).unwrap();
        assert_eq!(basic.descriptor().profile, window_basic_descriptor::<i16>());
        assert_eq!(
            window_basic_descriptor::<u16>().representation,
            Representation::UnsignedRatio
        );
        assert_eq!(
            window_compact_descriptor::<u32>().representation,
            Representation::UnsignedRatio
        );
        let pre_basic = BasicProfile::<16, 4, 2, u32, i16, PrecomputedBounds<4, i16>>::new(
            PrecomputedBounds::<4, i16>::new(bounds).unwrap(),
        )
        .unwrap();
        assert_eq!(pre_basic.descriptor(), basic.descriptor());
        let const_basic =
            BasicProfile::<16, 4, 2, u32, i16, ConstBounds<-10, 10>>::new(ConstBounds).unwrap();
        assert_eq!(const_basic.descriptor(), basic.descriptor());

        let compact = CompactProfile::<16, 2, u32, i16>::new([1, 2]).unwrap();
        assert_eq!(
            compact.descriptor().profile,
            window_compact_descriptor::<i16>()
        );
        assert_eq!(compact.descriptor().selected_lags, &[1, 2]);

        let shape_empty = ShapeBuilder::<16, i16>::new().build().unwrap();
        let empty_desc = shape_empty.descriptor();
        assert_eq!(empty_desc.profile, window_shape_descriptor::<i16>());
        assert_eq!(
            empty_desc.profile.representation,
            Representation::SignedRatio
        );
        assert_eq!(empty_desc.profile.unit, FieldUnit::Mixed);
        assert_eq!(
            empty_desc.profile.shape,
            &FieldShape::Record {
                components: &[
                    "run_lengths",
                    "difference_threshold",
                    "time_reversal_asymmetry",
                    "data_range_modes",
                ],
            }
        );
        assert_eq!(empty_desc.difference_threshold, None);
        assert!(!empty_desc.run_lengths);

        let shape_full = ShapeBuilder::<16, i16>::new()
            .run_lengths()
            .difference_threshold(5)
            .unwrap()
            .time_reversal_asymmetry()
            .data_range_modes()
            .build()
            .unwrap();
        let full_desc = shape_full.descriptor();
        assert_eq!(full_desc.difference_threshold, Some(5));
        assert!(full_desc.run_lengths);
        assert!(full_desc.time_reversal_asymmetry);
        assert!(full_desc.data_range_modes);
        assert_eq!(
            full_desc.fields(),
            [
                window_run_lengths_descriptor::<i16>(),
                window_difference_threshold_descriptor::<i16>(),
                window_time_reversal_descriptor::<i16>(),
                window_data_range_modes_descriptor::<i16>(),
            ]
        );
        assert_eq!(
            window_data_range_modes_descriptor::<i16>().representation,
            Representation::UnsignedInteger
        );
        assert_eq!(
            window_time_reversal_descriptor::<FixedI16<U4>>().representation,
            Representation::SignedRatioQ {
                fractional_bits: 12
            }
        );

        let cfg = SpectralConfig::new(1_000, 2, 17, 20).unwrap();
        let dft = SpectralProfile::<DirectDft, PeriodicHann, RemoveMean, 8, i16>::new(cfg).unwrap();
        let dft_desc = dft.descriptor();
        assert_eq!(dft_desc.transform_complexity, Complexity::CapacitySquared);
        assert_eq!(dft_desc.fields[0].complexity, Complexity::CapacitySquared);
        assert_eq!(dft_desc.rounding, SpectralRounding::NearestTiesAway);
        assert_eq!(dft_desc.fields, SPECTRAL_FIELDS);

        let fft = SpectralProfile::<Radix2Fft, PeriodicHann, RemoveMean, 8, i16>::new(cfg).unwrap();
        let fft_desc = fft.descriptor();
        assert_eq!(fft_desc.transform_complexity, Complexity::SamplesLogSamples);
        assert_eq!(fft_desc.fields[0].complexity, Complexity::SamplesLogSamples);

        let diag_cfg =
            crate::windowed::diagnostic::DiagnosticConfig::new(50, 2, -100_i16, 100).unwrap();
        let diag = crate::windowed::diagnostic::DiagnosticProfile::<16, 4, u8, i16>::new(diag_cfg)
            .unwrap();
        let diag_desc = diag.descriptor();
        assert_eq!(diag_desc.maximum_samples, 16);
        assert_eq!(diag_desc.symbols, 4);
        assert_eq!(diag_desc.pnn_threshold, 50);
        assert_eq!(diag_desc.delayed_lag.get(), 2);
        assert_eq!(diag_desc.negative_outlier_threshold, -100);
        assert_eq!(diag_desc.positive_outlier_threshold, 100);
        let mut expected_fields = DIAGNOSTIC_FIELDS;
        expected_fields[5].minimum_samples = 3;
        assert_eq!(diag_desc.fields, expected_fields);
        assert_eq!(diag_desc.fields[6].minimum_samples, 1);

        let frac = crate::windowed::fractal::FractalBuilder::<32, 4, i16>::new([1, 4, 8, 16])
            .unwrap()
            .detrended_fluctuation()
            .rescaled_range()
            .higuchi()
            .katz()
            .petrosian()
            .sample_entropy::<2>(250)
            .unwrap()
            .build()
            .unwrap();
        let frac_desc = frac.descriptor();
        assert_eq!(frac_desc.maximum_samples, 32);
        assert_eq!(frac_desc.scales, &[1, 4, 8, 16]);
        assert_eq!(frac_desc.dfa.unwrap().minimum_samples, 16);
        assert_eq!(frac_desc.rescaled_range_hurst.unwrap().minimum_samples, 16);
        assert_eq!(frac_desc.higuchi.unwrap().minimum_samples, 5);
        assert_eq!(frac_desc.katz, Some(FRACTAL_KATZ));
        assert_eq!(frac_desc.petrosian, Some(FRACTAL_PETROSIAN));
        assert_eq!(frac_desc.sample_entropy.unwrap().minimum_samples, 4);
        assert_eq!(frac_desc.sample_entropy_embedding, Some(2));
        assert_eq!(frac_desc.sample_entropy_tolerance, Some(250));
        assert_eq!(frac_desc.fixed_fractional_bits, 16);
        assert_eq!(frac_desc.logarithm_base, 2);
        assert!(frac_desc.sample_entropy_natural_log_output);
        assert!(frac_desc.checked_overflow);

        let gmi = crate::windowed::dynamics::GaussianMiProfile::<64, 12, i16>::new();
        let gmi_desc = gmi.descriptor();
        assert_eq!(gmi_desc.maximum_samples, 64);
        assert_eq!(gmi_desc.positive_lags, 12);
        assert!(gmi_desc.arithmetic.exact);
        assert_eq!(gmi_desc.block_scale, None);
        assert_eq!(gmi_desc.curve, DYNAMICS_GAUSSIAN_MI_CURVE);
        assert_eq!(gmi_desc.curve.unit, FieldUnit::Bits);
        assert_eq!(gmi_desc.timescale, DYNAMICS_GAUSSIAN_MI_TIMESCALE);

        let bgmi = crate::windowed::dynamics::BlockGaussianMiProfile::<
            64,
            12,
            9,
            crate::personality::NearestTiesAway,
            i16,
        >::new(2_000)
        .unwrap();
        let bgmi_desc = bgmi.descriptor();
        assert!(!bgmi_desc.arithmetic.exact);
        assert_eq!(bgmi_desc.arithmetic.significand_bits, Some(9));
        assert!(bgmi_desc.block_scale.is_some());

        let emb = crate::windowed::dynamics::DelayEmbeddingProfile::<64, i16>::new(7).unwrap();
        let emb_desc = emb.descriptor();
        assert_eq!(emb_desc.maximum_samples, 64);
        assert_eq!(emb_desc.delay.get(), 7);
        assert_eq!(emb_desc.distances.minimum_samples, 9);
        assert_eq!(emb_desc.exponential_shape_discrepancy.minimum_samples, 9);

        let xover = crate::windowed::dynamics::FluctuationCrossoverProfile::<6>::new();
        let dfa_x = xover.dfa_descriptor();
        let rs_x = xover.rescaled_range_descriptor();
        assert_eq!(dfa_x.scale_slots, 6);
        assert_eq!(dfa_x.source, FluctuationArtifactKind::Dfa);
        assert_eq!(rs_x.source, FluctuationArtifactKind::RescaledRange);
        assert_eq!(dfa_x.crossover, DYNAMICS_FLUCTUATION_CROSSOVER);
    }
}
