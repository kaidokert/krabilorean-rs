//! Bounded fixed-point power spectra (`N` a power of two in `4..=`[`MAX_PROVEN_SPECTRAL_SAMPLES`]).
//!
//! | Stage | Bound (`L = log2(N)`) | Lane |
//! |---|---|---|
//! | Window sum, `N * x[n]`, DC-conditioned `c[n]`, and windowed `y[n]` | `< 2^(BITS + L)` ([`spectral_conditioned_bits`]) | `i64` |
//! | DFT accumulators and FFT butterflies | `< 2^(BITS + 2L)` ([`spectral_transform_bits`]) | `i64` |
//! | One-sided folded bin power and energy | `< 2^(2 * (BITS + 2L) + 2)` | `u64` |

use core::marker::PhantomData;
use core::mem::size_of;
use core::num::{NonZeroU8, NonZeroU32, NonZeroU64};

use const_fixed::types::U16F16;

use crate::arithmetic::{divide_u128, isqrt, log2_q16_u128, widen_divisor};
use crate::metadata::SpectralProfileDescriptor;
use crate::sample::SampleWord;
use crate::sealed::Internal;
use crate::view::SampleView;
use crate::{Error, Quality};

/// Largest transform length covered by the fixed-point arithmetic proof.
pub const MAX_PROVEN_SPECTRAL_SAMPLES: usize = 128;

/// Maximum [`spectral_transform_bits`] admitted by the `i64` transform and `u64` power lanes.
pub const MAX_SPECTRAL_TRANSFORM_BITS: u32 = 30;

const ROOT_TABLE_LEN: usize = 128;
const Q30_ONE: i64 = 1_i64 << 30;
const Q30_HALF: i64 = 1_i64 << 29;

const _: () = assert!(MAX_PROVEN_SPECTRAL_SAMPLES / 2 <= u8::MAX as usize);
const _: () = assert!(MAX_PROVEN_SPECTRAL_SAMPLES <= ROOT_TABLE_LEN);
const _: () = assert!(ROOT_TABLE_LEN.is_power_of_two());

/// Returns whether `samples` is a power of two in `4..=`[`MAX_PROVEN_SPECTRAL_SAMPLES`].
pub const fn spectral_length_is_valid(samples: usize) -> bool {
    samples >= 4 && samples <= MAX_PROVEN_SPECTRAL_SAMPLES && samples.is_power_of_two()
}

/// `ceil(log2(samples))`, or `usize::BITS` when no `usize` power of two holds `samples`.
const fn growth_bits(samples: usize) -> u32 {
    match samples.checked_next_power_of_two() {
        Some(power) => power.trailing_zeros(),
        None => usize::BITS,
    }
}

/// Signed-magnitude bit bound (`bits + ceil(log2(samples))`) for DC-conditioned and windowed samples.
pub const fn spectral_conditioned_bits(bits: u32, samples: usize) -> u32 {
    bits.saturating_add(growth_bits(samples))
}

/// Signed-magnitude bit bound (`bits + 2 * ceil(log2(samples))`) for DFT/FFT accumulators and bins.
pub const fn spectral_transform_bits(bits: u32, samples: usize) -> u32 {
    bits.saturating_add(growth_bits(samples).saturating_mul(2))
}

/// Returns whether the `i64` transform and `u64` powers hold a `samples`-point transform over
/// `bits`-bit words ([`spectral_transform_bits`] `<=` [`MAX_SPECTRAL_TRANSFORM_BITS`]).
pub const fn spectral_word_admits(bits: u32, samples: usize) -> bool {
    spectral_transform_bits(bits, samples) <= MAX_SPECTRAL_TRANSFORM_BITS
}

const _: () = assert!(spectral_word_admits(u16::BITS, MAX_PROVEN_SPECTRAL_SAMPLES));
const _: () = assert!(!spectral_word_admits(u32::BITS, 4));

// `cos(2 * pi * k / 128)` for `k = 0..=32`, rounded to nearest Q30.
const QUARTER_COSINE_Q30: [i32; 33] = [
    1_073_741_824,
    1_072_448_455,
    1_068_571_464,
    1_062_120_190,
    1_053_110_176,
    1_041_563_127,
    1_027_506_862,
    1_010_975_242,
    992_008_094,
    970_651_112,
    946_955_747,
    920_979_082,
    892_783_698,
    862_437_520,
    830_013_654,
    795_590_213,
    759_250_125,
    721_080_937,
    681_174_602,
    639_627_258,
    596_538_995,
    552_013_618,
    506_158_392,
    459_083_786,
    410_903_207,
    361_732_726,
    311_690_799,
    260_897_982,
    209_476_638,
    157_550_647,
    105_245_103,
    52_686_014,
    0,
];

// Full-circle `cos(2 * pi * k / 128)` in Q30 built by quadrant symmetry to avoid runtime branch dispatch.
const COSINE_Q30: [i32; ROOT_TABLE_LEN] = {
    let mut table = [0; ROOT_TABLE_LEN];
    let mut k = 0;
    while k < ROOT_TABLE_LEN {
        let offset = k % 32;
        table[k] = match k / 32 {
            0 => QUARTER_COSINE_Q30[offset],
            1 => -QUARTER_COSINE_Q30[32 - offset],
            2 => -QUARTER_COSINE_Q30[offset],
            _ => QUARTER_COSINE_Q30[32 - offset],
        };
        k += 1;
    }
    table
};

c0nst::c0nst! {
    /// Sealed integer sample word (`i8`, `i16`, `u8`, `u16`) supported by [`SpectralProfile`].
    pub c0nst trait SpectralWord: [c0nst] SampleWord + [c0nst] crate::sealed::SpectralWord {}
}

macro_rules! spectral_word {
    ($($word:ty),*) => {$(
        const _: () = assert!(spectral_word_admits(
            <$word as SampleWord>::BITS,
            MAX_PROVEN_SPECTRAL_SAMPLES
        ));
        c0nst::c0nst! {
            c0nst impl crate::sealed::SpectralWord for $word {}
            c0nst impl SpectralWord for $word {}
        }
    )*};
}

spectral_word!(i8, i16, u8, u16);

/// Type-level transform backend identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpectrumBackendKind {
    /// Quadratic direct DFT with power-bin storage only.
    DirectDft,
    /// In-place radix-2 complex FFT over real input, folding bins `0..=N / 2`.
    Radix2Fft,
}

/// Type-level window-function identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WindowKind {
    /// Unit rectangular coefficients.
    Rectangular,
    /// Periodic Hann coefficients `0.5 - 0.5 * cos(2 * pi * n / N)`.
    PeriodicHann,
}

/// Type-level DC-conditioning identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DcKind {
    /// Retain the sample mean and DC bin.
    Keep,
    /// Subtract the exact window mean before applying the window function.
    RemoveMean,
}

/// Fixed coefficient-product rounding identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpectralRounding {
    /// Round to nearest integer; an exact half is rounded away from zero.
    NearestTiesAway,
}

/// Unit rectangular window policy.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Rectangular;

/// Periodic Hann window policy.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PeriodicHann;

/// Policy retaining the input DC component.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct KeepDc;

/// Policy subtracting the exact window mean (`N * x[n] - sum(x)`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RemoveMean;

c0nst::c0nst! {
    /// Sealed type-level window function.
    pub c0nst trait WindowFunction: [c0nst] crate::sealed::WindowFunction {
        /// Window policy identity.
        const KIND: WindowKind;
    }

    /// Sealed type-level DC conditioning policy.
    pub c0nst trait DcPolicy: [c0nst] crate::sealed::DcPolicy {
        /// DC policy identity.
        const KIND: DcKind;
    }

    c0nst impl crate::sealed::WindowFunction for Rectangular {
        #[inline(always)]
        fn apply(value: i64, _index: usize, _root_step: usize, _: Internal) -> i64 {
            value
        }
    }

    c0nst impl WindowFunction for Rectangular {
        const KIND: WindowKind = WindowKind::Rectangular;
    }

    c0nst impl crate::sealed::WindowFunction for PeriodicHann {
        #[inline(always)]
        fn apply(value: i64, index: usize, root_step: usize, _: Internal) -> i64 {
            multiply_q30(value, periodic_hann_q30(index * root_step))
        }
    }

    c0nst impl WindowFunction for PeriodicHann {
        const KIND: WindowKind = WindowKind::PeriodicHann;
    }

    c0nst impl crate::sealed::DcPolicy for KeepDc {
        #[inline(always)]
        fn centered<S: [c0nst] SampleWord>(
            sample: S,
            samples: usize,
            _sum: i64,
            _: Internal,
        ) -> i64 {
            sample.to_i64() * (samples as i64)
        }
    }

    c0nst impl DcPolicy for KeepDc {
        const KIND: DcKind = DcKind::Keep;
    }

    c0nst impl crate::sealed::DcPolicy for RemoveMean {
        #[inline(always)]
        fn centered<S: [c0nst] SampleWord>(
            sample: S,
            samples: usize,
            sum: i64,
            _: Internal,
        ) -> i64 {
            sample.to_i64() * (samples as i64) - sum
        }
    }

    c0nst impl DcPolicy for RemoveMean {
        const KIND: DcKind = DcKind::RemoveMean;
    }
}

/// Runtime parameters that do not alter spectral storage layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpectralConfig {
    sample_rate_hz: NonZeroU32,
    roll_off_numerator: NonZeroU32,
    roll_off_denominator: NonZeroU32,
    low_band_end_bin: NonZeroU8,
}

const _: () = assert!(size_of::<Option<SpectralConfig>>() == size_of::<SpectralConfig>());

impl SpectralConfig {
    /// Creates a configuration with non-zero sample rate, inclusive non-DC low-band endpoint
    /// (`1..=MAX_PROVEN_SPECTRAL_SAMPLES / 2`), and roll-off fraction (`0 < numerator <= denominator`).
    pub const fn new(
        sample_rate_hz: u32,
        low_band_end_bin: u8,
        roll_off_numerator: u32,
        roll_off_denominator: u32,
    ) -> Result<Self, Error> {
        match (
            NonZeroU32::new(sample_rate_hz),
            NonZeroU8::new(low_band_end_bin),
            NonZeroU32::new(roll_off_numerator),
            NonZeroU32::new(roll_off_denominator),
        ) {
            (
                Some(sample_rate_hz),
                Some(low_band_end_bin),
                Some(roll_off_numerator),
                Some(roll_off_denominator),
            ) => {
                if (low_band_end_bin.get() as usize) > MAX_PROVEN_SPECTRAL_SAMPLES / 2
                    || roll_off_numerator.get() > roll_off_denominator.get()
                {
                    return Err(Error::InvalidConfiguration);
                }
                Ok(Self {
                    sample_rate_hz,
                    roll_off_numerator,
                    roll_off_denominator,
                    low_band_end_bin,
                })
            }
            _ => Err(Error::InvalidConfiguration),
        }
    }

    /// Declared sample rate in hertz.
    pub const fn sample_rate_hz(self) -> NonZeroU32 {
        self.sample_rate_hz
    }

    /// Inclusive highest bin in the low-frequency band; bin zero is always excluded.
    pub const fn low_band_end_bin(self) -> NonZeroU8 {
        self.low_band_end_bin
    }

    /// Roll-off cumulative-power numerator.
    pub const fn roll_off_numerator(self) -> NonZeroU32 {
        self.roll_off_numerator
    }

    /// Roll-off cumulative-power denominator.
    pub const fn roll_off_denominator(self) -> NonZeroU32 {
        self.roll_off_denominator
    }
}

/// Exact work and storage dimensions for one [`SpectralProfile`] evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpectralRequirements {
    /// Exact transform length.
    pub samples: usize,
    /// One-sided bins, including DC and Nyquist.
    pub frequency_bins: usize,
    /// Reads used to compute the exact input sum (`0` for [`KeepDc`], `N` for [`RemoveMean`]).
    pub sum_sample_reads: usize,
    /// Conditioned sample evaluations performed by the selected backend.
    pub conditioned_sample_evaluations: usize,
    /// Direct real/imaginary DFT terms (`0` for [`Radix2Fft`]).
    pub direct_dft_terms: usize,
    /// Radix-2 complex butterflies (`0` for [`DirectDft`]).
    pub fft_butterflies: usize,
    /// Power-bin writes by the backend.
    pub power_bin_writes: usize,
    /// Maximum power-bin reads across primary, cumulative (median and roll-off), and spread reductions.
    pub maximum_feature_bin_reads: usize,
    /// Maximum fixed-logarithm binary refinement steps during entropy reduction.
    pub maximum_log2_refinement_steps: usize,
    /// Integer square roots during spread reduction.
    pub maximum_integer_square_roots: usize,
    /// Concrete caller-owned workspace size in bytes.
    pub workspace_bytes: usize,
    /// Borrowed [`SpectralResult`] size in bytes.
    pub result_bytes: usize,
}

/// Caller-owned scratch workspace for [`DirectDft`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DirectDftWorkspace<const N: usize> {
    powers: [u64; N],
}

impl<const N: usize> DirectDftWorkspace<N> {
    /// Creates a zeroed reusable workspace; fails to compile unless [`spectral_length_is_valid`] holds.
    pub const fn new() -> Self {
        const {
            assert!(
                spectral_length_is_valid(N),
                "spectral transform length N must be a power of two in 4..=128"
            );
        }
        Self { powers: [0; N] }
    }
}

impl<const N: usize> Default for DirectDftWorkspace<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// Caller-owned scratch workspace for [`Radix2Fft`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Radix2FftWorkspace<const N: usize> {
    real: [i64; N],
    imaginary: [i64; N],
    powers: [u64; N],
}

impl<const N: usize> Radix2FftWorkspace<N> {
    /// Creates a zeroed reusable workspace; fails to compile unless [`spectral_length_is_valid`] holds.
    pub const fn new() -> Self {
        const {
            assert!(
                spectral_length_is_valid(N),
                "spectral transform length N must be a power of two in 4..=128"
            );
        }
        Self {
            real: [0; N],
            imaginary: [0; N],
            powers: [0; N],
        }
    }
}

impl<const N: usize> Default for Radix2FftWorkspace<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// Low-RAM quadratic direct DFT backend.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DirectDft;

/// In-place `O(N log N)` radix-2 FFT backend.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Radix2Fft;

/// Borrowed backend transform output passed to the common reducer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct BackendSpectrum<'a> {
    powers: &'a [u64],
    time_domain_energy: u64,
}

c0nst::c0nst! {
    /// Sealed spectral execution backend.
    pub c0nst trait SpectrumBackend<const N: usize>: [c0nst] crate::sealed::SpectrumBackend {
        /// Caller-owned scratch layout selected by this backend.
        type Workspace;

        /// Backend identity.
        const KIND: SpectrumBackendKind;

        /// Asymptotic transform-work class.
        const COMPLEXITY: crate::metadata::Complexity;

        #[doc(hidden)]
        #[allow(private_interfaces)]
        fn transform<
            'a,
            S: [c0nst] SpectralWord,
            V: [c0nst] SampleView<S> + ?Sized,
            W: [c0nst] WindowFunction,
            D: [c0nst] DcPolicy,
        >(
            samples: &V,
            sum: i64,
            workspace: &'a mut Self::Workspace,
            internal: Internal,
        ) -> Result<BackendSpectrum<'a>, Error>;
    }

    c0nst impl crate::sealed::SpectrumBackend for DirectDft {}
    c0nst impl crate::sealed::SpectrumBackend for Radix2Fft {}

    c0nst impl<const N: usize> SpectrumBackend<N> for DirectDft {
        type Workspace = DirectDftWorkspace<N>;

        const KIND: SpectrumBackendKind = SpectrumBackendKind::DirectDft;
        const COMPLEXITY: crate::metadata::Complexity = crate::metadata::Complexity::CapacitySquared;

        #[inline(never)]
        #[allow(private_interfaces)]
        fn transform<
            'a,
            S: [c0nst] SpectralWord,
            V: [c0nst] SampleView<S> + ?Sized,
            W: [c0nst] WindowFunction,
            D: [c0nst] DcPolicy,
        >(
            samples: &V,
            sum: i64,
            workspace: &'a mut Self::Workspace,
            _: Internal,
        ) -> Result<BackendSpectrum<'a>, Error> {
            direct_dft_in_place::<S, V, W, D, N>(samples, sum, &mut workspace.powers)
        }
    }

    c0nst impl<const N: usize> SpectrumBackend<N> for Radix2Fft {
        type Workspace = Radix2FftWorkspace<N>;

        const KIND: SpectrumBackendKind = SpectrumBackendKind::Radix2Fft;
        const COMPLEXITY: crate::metadata::Complexity =
            crate::metadata::Complexity::SamplesLogSamples;

        #[inline(never)]
        #[allow(private_interfaces, clippy::question_mark)]
        fn transform<
            'a,
            S: [c0nst] SpectralWord,
            V: [c0nst] SampleView<S> + ?Sized,
            W: [c0nst] WindowFunction,
            D: [c0nst] DcPolicy,
        >(
            samples: &V,
            sum: i64,
            workspace: &'a mut Self::Workspace,
            _: Internal,
        ) -> Result<BackendSpectrum<'a>, Error> {
            let mut index = 0_usize;
            let mut real_rest: &mut [i64] = &mut workspace.real;
            while let [slot, tail @ ..] = real_rest {
                let value = match conditioned_sample::<S, V, W, D, N>(samples, index, sum) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                *slot = value;
                real_rest = tail;
                index += 1;
            }
            radix2_fft_in_place(
                &mut workspace.real,
                &mut workspace.imaginary,
                &mut workspace.powers,
            )
        }
    }
}

/// Exact rational frequency associated with a DFT bin.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BinFrequency {
    /// DFT bin index.
    pub bin: u8,
    /// Frequency numerator in hertz (`sample_rate_hz * bin`).
    pub numerator_hz: u64,
    /// Frequency denominator: the transform length `N = 2 * (bins - 1)`.
    pub denominator: NonZeroU32,
}

const _: () = assert!(size_of::<Option<BinFrequency>>() == size_of::<BinFrequency>());

/// Borrowed one-sided power-spectrum artifact.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PowerSpectrum<'a> {
    /// Unnormalized one-sided powers of the `N`-scaled, DC-conditioned, rounded windowed samples;
    /// interior positive-frequency bins are doubled.
    pub powers: &'a [u64],
    /// Sum of squares of the same windowed samples.
    pub time_domain_energy: u64,
    /// Sum of all one-sided powers.
    pub spectral_energy: u64,
    /// Declared sample rate in hertz.
    pub sample_rate_hz: NonZeroU32,
    /// Fixed-point approximation quality.
    pub quality: Quality,
}

const _: () = assert!(size_of::<Option<PowerSpectrum<'_>>>() == size_of::<PowerSpectrum<'_>>());

impl PowerSpectrum<'_> {
    /// Returns the exact rational hertz value for one present bin, or `None` when `bin` is out of
    /// range or `2 * (powers.len() - 1)` is not a supported transform length ([`spectral_length_is_valid`]).
    pub const fn frequency(&self, bin: u8) -> Option<BinFrequency> {
        let len = self.powers.len();
        let samples = len.saturating_sub(1).saturating_mul(2);
        if (bin as usize) >= len || !spectral_length_is_valid(samples) {
            return None;
        }
        Some(BinFrequency {
            bin,
            numerator_hz: (self.sample_rate_hz.get() as u64) * (bin as u64),
            denominator: NonZeroU32::MIN.saturating_add((samples as u32).saturating_sub(1)),
        })
    }
}

/// Owned scalar reductions derived from the one-sided non-DC spectrum.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpectralValues {
    /// Sum of bins 1 through Nyquist.
    pub total_non_dc_power: u64,
    /// Sum of bins 1 through the configured inclusive low-band endpoint.
    pub low_band_power: u64,
    /// Non-DC distribution summary, or `None` when every non-DC bin is zero.
    pub distribution: Option<SpectralDistribution>,
    /// Fixed-point reduction quality.
    pub quality: Quality,
}

const _: () = assert!(size_of::<Option<SpectralValues>>() == size_of::<SpectralValues>());

/// Location, spread, and entropy of a spectrum's non-DC power.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpectralDistribution {
    /// Largest-power non-DC bin; ties choose the lowest index.
    pub dominant_bin: NonZeroU8,
    /// First bin reaching half of cumulative non-DC power.
    pub median_power_bin: NonZeroU8,
    /// First bin reaching the configured cumulative non-DC roll-off fraction.
    pub roll_off_bin: NonZeroU8,
    /// Power-weighted mean bin in unsigned Q16.
    pub centroid_bins: U16F16,
    /// Power-weighted population standard deviation in bins, unsigned Q16.
    pub spread_bins: U16F16,
    /// Shannon entropy of the non-DC power distribution in bits, unsigned Q16.
    pub entropy_bits: U16F16,
}

const _: () =
    assert!(size_of::<Option<SpectralDistribution>>() == size_of::<SpectralDistribution>());

/// Complete borrowed spectrum and owned scalar feature result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpectralResult<'a> {
    /// Shared one-sided spectrum.
    pub spectrum: PowerSpectrum<'a>,
    /// Scalar reductions over non-DC bins.
    pub values: SpectralValues,
}

const _: () = assert!(size_of::<Option<SpectralResult<'_>>>() == size_of::<SpectralResult<'_>>());

impl SpectralResult<'_> {
    /// Returns the exact rational dominant non-DC frequency, or `None` when non-DC power is zero.
    pub const fn dominant_frequency(&self) -> Option<BinFrequency> {
        match self.values.distribution {
            Some(distribution) => self.spectrum.frequency(distribution.dominant_bin.get()),
            None => None,
        }
    }

    /// Returns the exact rational median-power frequency, or `None` when non-DC power is zero.
    pub const fn median_power_frequency(&self) -> Option<BinFrequency> {
        match self.values.distribution {
            Some(distribution) => self.spectrum.frequency(distribution.median_power_bin.get()),
            None => None,
        }
    }

    /// Returns the exact rational configured roll-off frequency, or `None` when non-DC power is zero.
    pub const fn roll_off_frequency(&self) -> Option<BinFrequency> {
        match self.values.distribution {
            Some(distribution) => self.spectrum.frequency(distribution.roll_off_bin.get()),
            None => None,
        }
    }
}

/// Type-selected fixed-point spectral profile over `S` samples (`i8`, `i16`, `u8`, or `u16`).
///
/// ```
/// use krabilorean::windowed::spectral::{
///     KeepDc, Radix2Fft, Radix2FftWorkspace, Rectangular, SpectralConfig, SpectralProfile,
/// };
/// let config = SpectralConfig::new(1_000, 2, 9, 10).unwrap();
/// let profile = SpectralProfile::<Radix2Fft, Rectangular, KeepDc, 8, u8>::new(config).unwrap();
/// let mut workspace = Radix2FftWorkspace::new();
/// let samples = [255_u8, 0, 255, 0, 255, 0, 255, 0];
/// let result = profile.evaluate(&samples[..], &mut workspace).unwrap();
/// assert_eq!(result.spectrum.powers.len(), 5);
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpectralProfile<B, W, D, const N: usize, S> {
    config: SpectralConfig,
    marker: PhantomData<(B, W, D)>,
    word: PhantomData<fn() -> S>,
}

const _: () = assert!(
    size_of::<Option<SpectralProfile<Radix2Fft, PeriodicHann, RemoveMean, 16, i16>>>()
        == size_of::<SpectralProfile<Radix2Fft, PeriodicHann, RemoveMean, 16, i16>>()
);

impl<B, W, D, const N: usize, S> SpectralProfile<B, W, D, N, S>
where
    B: SpectrumBackend<N>,
    W: WindowFunction,
    D: DcPolicy,
    S: SpectralWord,
{
    /// Creates a profile after validating `N` and `config.low_band_end_bin() <= N / 2`.
    pub const fn new(config: SpectralConfig) -> Result<Self, Error> {
        if !spectral_length_is_valid(N) || (config.low_band_end_bin.get() as usize) > N / 2 {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            config,
            marker: PhantomData,
            word: PhantomData,
        })
    }

    /// Returns the runtime profile parameters.
    pub const fn config(self) -> SpectralConfig {
        self.config
    }

    /// Returns machine-readable static and runtime semantics.
    pub const fn descriptor(&self) -> SpectralProfileDescriptor {
        let mut fields = crate::metadata::SPECTRAL_FIELDS;
        fields[0].complexity = B::COMPLEXITY;
        SpectralProfileDescriptor {
            transform_samples: N,
            sample_rate_hz: self.config.sample_rate_hz(),
            low_band_end_bin: self.config.low_band_end_bin(),
            roll_off_numerator: self.config.roll_off_numerator(),
            roll_off_denominator: self.config.roll_off_denominator(),
            backend: B::KIND,
            transform_complexity: B::COMPLEXITY,
            window: W::KIND,
            dc: D::KIND,
            conditioned_input_scale: N,
            coefficient_fractional_bits: 30,
            transform_normalized: false,
            interior_power_multiplier: 2,
            rounding: SpectralRounding::NearestTiesAway,
            checked_overflow: true,
            fields,
        }
    }

    /// Returns the exact rational hertz value for one configured one-sided bin, or `None` when
    /// `bin > N / 2`.
    pub const fn bin_frequency(&self, bin: u8) -> Option<BinFrequency> {
        if (bin as usize) > N / 2 {
            return None;
        }
        Some(BinFrequency {
            bin,
            numerator_hz: (self.config.sample_rate_hz.get() as u64) * (bin as u64),
            denominator: NonZeroU32::MIN.saturating_add((N as u32).saturating_sub(1)),
        })
    }

    /// Returns exact work and concrete workspace dimensions.
    pub const fn requirements(&self) -> SpectralRequirements {
        let bins = N / 2 + 1;
        let sum_sample_reads = match D::KIND {
            DcKind::Keep => 0,
            DcKind::RemoveMean => N,
        };
        let (conditioned_sample_evaluations, direct_dft_terms, fft_butterflies) = match B::KIND {
            SpectrumBackendKind::DirectDft => (N * bins, N * (bins - 1), 0),
            SpectrumBackendKind::Radix2Fft => (N, 0, (N / 2) * (N.trailing_zeros() as usize)),
        };
        SpectralRequirements {
            samples: N,
            frequency_bins: bins,
            sum_sample_reads,
            conditioned_sample_evaluations,
            direct_dft_terms,
            fft_butterflies,
            power_bin_writes: bins,
            maximum_feature_bin_reads: bins + (bins - 1) * 2,
            maximum_log2_refinement_steps: bins * 16,
            maximum_integer_square_roots: 1,
            workspace_bytes: size_of::<B::Workspace>(),
            result_bytes: size_of::<SpectralResult<'static>>(),
        }
    }
}

c0nst::c0nst! {
    impl<B, W, D, const N: usize, S> SpectralProfile<B, W, D, N, S>
    where
        B: SpectrumBackend<N>,
        W: WindowFunction,
        D: DcPolicy,
        S: SpectralWord,
    {
        /// Evaluates an exact-length sample view using caller-owned scratch `workspace`.
        ///
        /// Returns [`Error::InvalidConfiguration`] without modifying `workspace` when
        /// `samples.len() != N`; on [`Error::ViewContractViolation`], `workspace` contents are unspecified.
        #[inline(never)]
        #[allow(clippy::question_mark)]
        pub c0nst fn evaluate<'a, V: [c0nst] SampleView<S> + ?Sized>(
            &self,
            samples: &V,
            workspace: &'a mut B::Workspace,
        ) -> Result<SpectralResult<'a>, Error>
        where
            B: [c0nst] SpectrumBackend<N>,
            W: [c0nst] WindowFunction,
            D: [c0nst] DcPolicy,
            S: [c0nst] SpectralWord,
        {
            if samples.len() != N {
                return Err(Error::InvalidConfiguration);
            }
            let mut sum = 0_i64;
            if matches!(D::KIND, DcKind::RemoveMean) {
                let mut index = 0_usize;
                while index < N {
                    let Some(sample) = samples.sample(index) else {
                        return Err(Error::ViewContractViolation);
                    };
                    sum += sample.to_i64();
                    index += 1;
                }
            }
            let transformed = match B::transform::<S, V, W, D>(
                samples,
                sum,
                workspace,
                Internal::new(),
            ) {
                Ok(transformed) => transformed,
                Err(error) => return Err(error),
            };
            Ok(reduce_spectrum(&transformed, &self.config))
        }
    }

    #[inline(always)]
    #[allow(clippy::question_mark)]
    c0nst fn direct_dft_in_place<
        'a,
        S: [c0nst] SpectralWord,
        V: [c0nst] SampleView<S> + ?Sized,
        W: [c0nst] WindowFunction,
        D: [c0nst] DcPolicy,
        const N: usize,
    >(
        samples: &V,
        sum: i64,
        powers: &'a mut [u64],
    ) -> Result<BackendSpectrum<'a>, Error> {
        if !spectral_length_is_valid(N) {
            return Err(Error::InvalidConfiguration);
        }
        let Some((powers_out, _)) = powers.split_at_mut_checked(N / 2 + 1) else {
            return Err(Error::InvalidConfiguration);
        };
        let mut time_domain_energy = 0_u64;
        let mut dc_sum = 0_i64;
        let mut index = 0_usize;
        while index < N {
            let value = match conditioned_sample::<S, V, W, D, N>(samples, index, sum) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let abs = value.unsigned_abs();
            time_domain_energy += abs * abs;
            dc_sum += value;
            index += 1;
        }
        let root_step = ROOT_TABLE_LEN / N;
        let mut bin = 0_usize;
        let mut rest = &mut *powers_out;
        while let [slot, tail @ ..] = rest {
            if bin == 0 {
                let dc_abs = dc_sum.unsigned_abs();
                *slot = dc_abs * dc_abs;
            } else {
                let mut real = 0_i64;
                let mut imaginary = 0_i64;
                let mut index = 0_usize;
                while index < N {
                    let value = match conditioned_sample::<S, V, W, D, N>(samples, index, sum) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    let (cosine, sine) = root_q30(bin * index * root_step);
                    real += multiply_q30(value, cosine);
                    imaginary -= multiply_q30(value, sine);
                    index += 1;
                }
                *slot = one_sided_power(real, imaginary, bin, N);
            }
            rest = tail;
            bin += 1;
        }
        Ok(BackendSpectrum {
            powers: powers_out,
            time_domain_energy,
        })
    }

    #[inline(always)]
    c0nst fn conditioned_sample<
        S: [c0nst] SpectralWord,
        V: [c0nst] SampleView<S> + ?Sized,
        W: [c0nst] WindowFunction,
        D: [c0nst] DcPolicy,
        const N: usize,
    >(
        samples: &V,
        index: usize,
        sum: i64,
    ) -> Result<i64, Error> {
        let Some(sample) = samples.sample(index) else {
            return Err(Error::ViewContractViolation);
        };
        let centered = D::centered(sample, N, sum, Internal::new());
        Ok(W::apply(centered, index, ROOT_TABLE_LEN / N, Internal::new()))
    }
}

// Pass by reference so `avr6` stays inside its register argument window (`llvm#240184`).
const fn reduce_spectrum<'a>(
    transformed: &BackendSpectrum<'a>,
    config: &SpectralConfig,
) -> SpectralResult<'a> {
    let mut dc_power = 0_u64;
    let mut total_non_dc_power = 0_u64;
    let mut low_band_power = 0_u64;
    let mut dominant_bin: Option<NonZeroU8> = None;
    let mut dominant_power = 0_u64;
    let mut weighted_bins = 0_u128;
    let mut weighted_logs = 0_u128;
    let low_band_end = config.low_band_end_bin.get();
    let mut rest = transformed.powers;
    let mut bin = 0_u8;
    while let [power, tail @ ..] = rest {
        let power = *power;
        match NonZeroU8::new(bin) {
            None => dc_power = power,
            Some(non_dc_bin) => {
                total_non_dc_power += power;
                if bin <= low_band_end {
                    low_band_power += power;
                }
                if power > dominant_power {
                    dominant_bin = Some(non_dc_bin);
                    dominant_power = power;
                }
                let wide = power as u128;
                weighted_bins += wide * (bin as u128);
                if power != 0 {
                    weighted_logs += wide * (log2_q16_u128(wide) as u128);
                }
            }
        }
        rest = tail;
        bin += 1;
    }
    let spectral_energy = dc_power + total_non_dc_power;
    let distribution = match (dominant_bin, NonZeroU64::new(total_non_dc_power)) {
        (Some(dominant_bin), Some(total)) => Some(spectral_distribution(
            transformed.powers,
            *config,
            dominant_bin,
            total,
            weighted_bins,
            weighted_logs,
        )),
        _ => None,
    };
    SpectralResult {
        spectrum: PowerSpectrum {
            powers: transformed.powers,
            time_domain_energy: transformed.time_domain_energy,
            spectral_energy,
            sample_rate_hz: config.sample_rate_hz,
            quality: Quality::Approximate,
        },
        values: SpectralValues {
            total_non_dc_power,
            low_band_power,
            distribution,
            quality: Quality::Approximate,
        },
    }
}

// Inlined so `avr6` does not spill arguments past its register window (`llvm#240184`).
#[inline(always)]
const fn spectral_distribution(
    powers: &[u64],
    config: SpectralConfig,
    dominant_bin: NonZeroU8,
    total: NonZeroU64,
    weighted_bins: u128,
    weighted_logs: u128,
) -> SpectralDistribution {
    let (median_power_bin, roll_off_bin) = cumulative_bins(
        powers,
        total,
        config.roll_off_numerator.get(),
        config.roll_off_denominator.get(),
        dominant_bin,
    );
    let centroid_bits = ratio_q16(weighted_bins, total);
    let mut weighted_squared_deviation = 0_u128;
    let mut rest = powers;
    let mut bin = 0_u8;
    while let [power, tail @ ..] = rest {
        if bin != 0 {
            let difference = ((bin as i128) << 16) - (centroid_bits as i128);
            let magnitude = difference.unsigned_abs();
            weighted_squared_deviation += magnitude * magnitude * (*power as u128);
        }
        rest = tail;
        bin += 1;
    }
    let total_wide = widen_divisor(total);
    let (variance_q32, _) = divide_u128(weighted_squared_deviation, total_wide);
    let spread_bits = isqrt(variance_q32) as u32;
    let total_log = (total.get() as u128) * (log2_q16_u128(total.get() as u128) as u128);
    // `log2_q16_u128` is monotonically non-decreasing and each `power <= total`, so `weighted_logs <= total_log`.
    let entropy_scaled = total_log.saturating_sub(weighted_logs);
    let (entropy, _) = divide_u128(entropy_scaled, total_wide);
    SpectralDistribution {
        dominant_bin,
        median_power_bin,
        roll_off_bin,
        centroid_bins: U16F16::from_bits(centroid_bits),
        spread_bins: U16F16::from_bits(spread_bits),
        entropy_bits: U16F16::from_bits(entropy as u32),
    }
}

// Inlined so `avr6` does not spill arguments past its register window (`llvm#240184`).
#[inline(always)]
const fn cumulative_bins(
    powers: &[u64],
    total: NonZeroU64,
    roll_off_numerator: u32,
    roll_off_denominator: u32,
    fallback: NonZeroU8,
) -> (NonZeroU8, NonZeroU8) {
    let total = total.get() as u128;
    let roll_off_target = total * (roll_off_numerator as u128);
    let roll_off_denominator = roll_off_denominator as u128;
    let mut cumulative = 0_u64;
    let mut median = fallback;
    let mut roll_off = fallback;
    let mut found_median = false;
    let mut found_roll_off = false;
    let mut rest = powers;
    let mut bin = 0_u8;
    while let [power, tail @ ..] = rest {
        if let Some(non_dc_bin) = NonZeroU8::new(bin) {
            cumulative += *power;
            let reached = cumulative as u128;
            if !found_median && reached * 2 >= total {
                median = non_dc_bin;
                found_median = true;
            }
            if !found_roll_off && reached * roll_off_denominator >= roll_off_target {
                roll_off = non_dc_bin;
                found_roll_off = true;
            }
        }
        rest = tail;
        bin += 1;
    }
    (median, roll_off)
}

// Non-generic slice kernel shared across all `Radix2Fft` lengths, words, windows, and DC policies.
#[inline(never)]
const fn radix2_fft_in_place<'a>(
    real: &mut [i64],
    imaginary: &mut [i64],
    powers: &'a mut [u64],
) -> Result<BackendSpectrum<'a>, Error> {
    let samples = real.len();
    if !spectral_length_is_valid(samples) || imaginary.len() != samples {
        return Err(Error::InvalidConfiguration);
    }
    let bins = samples / 2 + 1;
    let Some((powers_out, _)) = powers.split_at_mut_checked(bins) else {
        return Err(Error::InvalidConfiguration);
    };
    let mut time_domain_energy = 0_u64;
    let mut r_scan: &[i64] = real;
    let mut i_scan = &mut *imaginary;
    while let ([r, r_tail @ ..], [i, i_tail @ ..]) = (r_scan, i_scan) {
        let abs = r.unsigned_abs();
        time_domain_energy += abs * abs;
        *i = 0;
        r_scan = r_tail;
        i_scan = i_tail;
    }
    bit_reverse(real);
    let mut width = 2_usize;
    let mut root_step = ROOT_TABLE_LEN >> 1;
    while width <= samples {
        let half = width >> 1;
        let mut real_rest = &mut *real;
        let mut imag_rest = &mut *imaginary;
        while let (Some((left_real, real_mid)), Some((left_imag, imag_mid))) = (
            real_rest.split_at_mut_checked(half),
            imag_rest.split_at_mut_checked(half),
        ) && let (Some((right_real, real_next)), Some((right_imag, imag_next))) = (
            real_mid.split_at_mut_checked(half),
            imag_mid.split_at_mut_checked(half),
        ) {
            let mut lr = left_real;
            let mut rr = right_real;
            let mut li = left_imag;
            let mut ri = right_imag;
            let mut offset = 0_usize;
            while let (
                [lr_slot, lr_tail @ ..],
                [rr_slot, rr_tail @ ..],
                [li_slot, li_tail @ ..],
                [ri_slot, ri_tail @ ..],
            ) = (lr, rr, li, ri)
            {
                let (cosine, sine) = root_q30(offset * root_step);
                let rr_val = *rr_slot;
                let ri_val = *ri_slot;
                let tr = complex_real_q30(rr_val, ri_val, cosine, sine);
                let ti = complex_imaginary_q30(rr_val, ri_val, cosine, sine);
                let lr_val = *lr_slot;
                let li_val = *li_slot;
                *lr_slot = lr_val + tr;
                *li_slot = li_val + ti;
                *rr_slot = lr_val - tr;
                *ri_slot = li_val - ti;
                lr = lr_tail;
                rr = rr_tail;
                li = li_tail;
                ri = ri_tail;
                offset += 1;
            }
            real_rest = real_next;
            imag_rest = imag_next;
        }
        width <<= 1;
        root_step >>= 1;
    }
    let mut real_out: &[i64] = real;
    let mut imag_out: &[i64] = imaginary;
    let mut power_rest = &mut *powers_out;
    let mut bin = 0_usize;
    while let ([r, r_tail @ ..], [i, i_tail @ ..], [p, p_tail @ ..]) =
        (real_out, imag_out, power_rest)
    {
        *p = one_sided_power(*r, *i, bin, samples);
        real_out = r_tail;
        imag_out = i_tail;
        power_rest = p_tail;
        bin += 1;
    }
    Ok(BackendSpectrum {
        powers: powers_out,
        time_domain_energy,
    })
}

const fn bit_reverse(real: &mut [i64]) {
    let samples = real.len();
    let mut target = 0_usize;
    let mut index = 1_usize;
    while index < samples {
        let mut bit = samples >> 1;
        while target & bit != 0 {
            target ^= bit;
            bit >>= 1;
        }
        target ^= bit;
        if index < target
            && let Some((left, [right_slot, ..])) = real.split_at_mut_checked(target)
            && let Some((_, [left_slot, ..])) = left.split_at_mut_checked(index)
        {
            core::mem::swap(left_slot, right_slot);
        }
        index += 1;
    }
}

#[inline(always)]
const fn root_q30(index: usize) -> (i32, i32) {
    let wrapped = index & (ROOT_TABLE_LEN - 1);
    let cosine = COSINE_Q30[wrapped];
    // `sin(2 * pi * k / 128) = cos(2 * pi * (k - 32) / 128)`.
    let sine = COSINE_Q30[(wrapped + ROOT_TABLE_LEN - 32) & (ROOT_TABLE_LEN - 1)];
    (cosine, sine)
}

#[inline(always)]
const fn periodic_hann_q30(root_index: usize) -> i32 {
    let (cosine, _) = root_q30(root_index);
    ((Q30_ONE - (cosine as i64)) >> 1) as i32
}

#[inline(always)]
const fn multiply_q30(value: i64, coefficient: i32) -> i64 {
    let product = value * (coefficient as i64);
    if product >= 0 {
        (product + Q30_HALF) >> 30
    } else {
        -((-product + Q30_HALF) >> 30)
    }
}

#[inline(always)]
const fn complex_real_q30(real: i64, imaginary: i64, cosine: i32, sine: i32) -> i64 {
    multiply_q30(real, cosine) + multiply_q30(imaginary, sine)
}

#[inline(always)]
const fn complex_imaginary_q30(real: i64, imaginary: i64, cosine: i32, sine: i32) -> i64 {
    multiply_q30(imaginary, cosine) - multiply_q30(real, sine)
}

#[inline(always)]
const fn one_sided_power(real: i64, imaginary: i64, bin: usize, samples: usize) -> u64 {
    let r = real.unsigned_abs();
    let i = imaginary.unsigned_abs();
    let raw = r * r + i * i;
    if bin != 0 && bin != samples / 2 {
        raw * 2
    } else {
        raw
    }
}

// Inlined so `avr6` does not spill arguments past its register window (`llvm#240184`).
#[inline(always)]
const fn ratio_q16(numerator: u128, denominator: NonZeroU64) -> u32 {
    let scaled = (numerator << 16) + ((denominator.get() >> 1) as u128);
    let (quotient, _) = divide_u128(scaled, widen_divisor(denominator));
    quotient as u32
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;
    use core::num::{NonZeroU8, NonZeroU32};

    use super::{
        DcKind, DcPolicy, DirectDft, DirectDftWorkspace, KeepDc, MAX_PROVEN_SPECTRAL_SAMPLES,
        MAX_SPECTRAL_TRANSFORM_BITS, PeriodicHann, PowerSpectrum, QUARTER_COSINE_Q30,
        ROOT_TABLE_LEN, Radix2Fft, Radix2FftWorkspace, Rectangular, RemoveMean, SpectralConfig,
        SpectralProfile, SpectralResult, SpectralWord, SpectrumBackend, WindowFunction, WindowKind,
        direct_dft_in_place, radix2_fft_in_place, root_q30, spectral_conditioned_bits,
        spectral_length_is_valid, spectral_transform_bits, spectral_word_admits,
    };
    use crate::sample::SampleWord;
    use crate::view::SampleView;
    use crate::{Error, Quality};

    const MAX_BIN_ERROR_SHARE: f64 = 50.0 / 1_000_000.0;
    const MAX_PARSEVAL_ERROR_SHARE: f64 = 50.0 / 1_000_000.0;

    struct Oracle {
        centered: Vec<i128>,
        window: Vec<f64>,
        rectangular: bool,
    }

    fn oracle<S: SampleWord>(samples: &[S], hann: bool, remove_mean: bool) -> Oracle {
        let count = samples.len() as i128;
        let values: Vec<i128> = samples.iter().map(|x| i128::from(x.to_i64())).collect();
        let sum: i128 = values.iter().sum();
        let centered = values
            .iter()
            .map(|x| count * x - if remove_mean { sum } else { 0 })
            .collect();
        let window = (0..samples.len())
            .map(|n| {
                if hann {
                    0.5 - 0.5 * (2.0 * core::f64::consts::PI * n as f64 / count as f64).cos()
                } else {
                    1.0
                }
            })
            .collect();
        Oracle {
            centered,
            window,
            rectangular: !hann,
        }
    }

    impl Oracle {
        fn len(&self) -> usize {
            self.centered.len()
        }

        fn ideal(&self, n: usize) -> f64 {
            self.centered[n] as f64 * self.window[n]
        }

        fn fold(&self, bin: usize) -> u128 {
            if bin == 0 || bin == self.len() / 2 {
                1
            } else {
                2
            }
        }

        fn magnitude(&self, bin: usize) -> f64 {
            let count = self.len();
            let (mut real, mut imaginary) = (0.0_f64, 0.0_f64);
            for n in 0..count {
                let angle = 2.0 * core::f64::consts::PI * ((bin * n) % count) as f64 / count as f64;
                real += self.ideal(n) * angle.cos();
                imaginary -= self.ideal(n) * angle.sin();
            }
            real.hypot(imaginary)
        }

        fn exact_power(&self, bin: usize) -> u128 {
            let count = self.len();
            let (mut real, mut imaginary) = (0_i128, 0_i128);
            for (n, &c) in self.centered.iter().enumerate() {
                match (4 * bin * n / count) % 4 {
                    0 => real += c,
                    1 => imaginary -= c,
                    2 => real -= c,
                    _ => imaginary += c,
                }
            }
            self.fold(bin) * (real * real + imaginary * imaginary).unsigned_abs()
        }

        fn transform_error(&self) -> f64 {
            let count = self.len() as f64;
            if self.rectangular {
                3.0 * count
            } else {
                4.0 * count
            }
        }

        fn hann_conditioning_error(&self, n: usize) -> f64 {
            0.5 + self.centered[n].unsigned_abs() as f64 / f64::from(1_u32 << 29)
        }
    }

    fn oracle_spectrum(samples: &[i16], hann: bool, remove_mean: bool) -> Vec<f64> {
        let exact = oracle(samples, hann, remove_mean);
        (0..=samples.len() / 2)
            .map(|bin| {
                let mag = exact.magnitude(bin);
                exact.fold(bin) as f64 * mag * mag
            })
            .collect()
    }

    fn assert_close(actual: &[u64], expected: &[f64], tolerance: f64) {
        assert_eq!(actual.len(), expected.len());
        let total: f64 = expected.iter().sum::<f64>().max(1.0);
        for (bin, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let share = (*actual as f64 - *expected).abs() / total;
            assert!(
                share <= tolerance,
                "bin={bin} actual={actual} expected={expected} error share={share}"
            );
        }
    }

    fn assert_parseval(powers: &[u64], time_energy: u64, samples: usize) {
        let frequency_energy: u128 = powers.iter().map(|power| u128::from(*power)).sum();
        let expected = u128::from(time_energy) * samples as u128;
        let difference = frequency_energy.abs_diff(expected) as f64;
        let share = difference / (expected as f64).max(1.0);
        assert!(
            share <= MAX_PARSEVAL_ERROR_SHARE,
            "Parseval error share={share}"
        );
    }

    fn mixed_32() -> [i16; 32] {
        [
            31, -17, 409, -812, 1200, 17, -300, 55, -91, 777, -1024, 2047, -63, 88, -512, 19, 3000,
            -2999, 401, -333, 222, -111, 73, -45, 28, -16, 9, -4, 2, -1, 0, 5,
        ]
    }

    fn check_reductions(result: &SpectralResult<'_>, config: SpectralConfig) -> bool {
        let powers = result.spectrum.powers;
        let non_dc: Vec<(u128, u128)> = powers
            .iter()
            .enumerate()
            .skip(1)
            .map(|(bin, &power)| (bin as u128, u128::from(power)))
            .collect();
        let total: u128 = non_dc.iter().map(|&(_, power)| power).sum();
        let low: u128 = non_dc
            .iter()
            .filter(|&&(bin, _)| bin <= u128::from(config.low_band_end_bin().get()))
            .map(|&(_, power)| power)
            .sum();
        assert_eq!(u128::from(result.values.total_non_dc_power), total);
        assert_eq!(u128::from(result.values.low_band_power), low);
        assert_eq!(
            u128::from(result.spectrum.spectral_energy),
            total + u128::from(powers[0])
        );
        let Some(distribution) = result.values.distribution else {
            assert_eq!(total, 0);
            assert_eq!(result.dominant_frequency(), None);
            assert_eq!(result.median_power_frequency(), None);
            assert_eq!(result.roll_off_frequency(), None);
            return false;
        };
        assert_ne!(total, 0);
        let largest = non_dc.iter().map(|&(_, power)| power).max().unwrap();
        let dominant = non_dc
            .iter()
            .find(|&&(_, power)| power == largest)
            .unwrap()
            .0;
        assert_eq!(u128::from(distribution.dominant_bin.get()), dominant);
        let first_reaching = |numerator: u128, denominator: u128| {
            let mut cumulative = 0;
            non_dc
                .iter()
                .find(|&&(_, power)| {
                    cumulative += power;
                    cumulative * denominator >= total * numerator
                })
                .unwrap()
                .0
        };
        assert_eq!(
            u128::from(distribution.median_power_bin.get()),
            first_reaching(1, 2)
        );
        assert_eq!(
            u128::from(distribution.roll_off_bin.get()),
            first_reaching(
                u128::from(config.roll_off_numerator().get()),
                u128::from(config.roll_off_denominator().get()),
            )
        );
        let weighted: u128 = non_dc.iter().map(|&(bin, power)| bin * power).sum();
        let centroid = ((weighted << 16) + total / 2) / total;
        assert_eq!(u128::from(distribution.centroid_bins.to_bits()), centroid);
        let deviation: u128 = non_dc
            .iter()
            .map(|&(bin, power)| {
                let difference = ((bin << 16) as i128 - centroid as i128).unsigned_abs();
                difference * difference * power
            })
            .sum();
        let variance = deviation / total;
        let spread = u128::from(distribution.spread_bins.to_bits());
        assert!(spread * spread <= variance && (spread + 1) * (spread + 1) > variance);
        let entropy: f64 = non_dc
            .iter()
            .filter(|&&(_, power)| power != 0)
            .map(|&(_, power)| {
                let share = power as f64 / total as f64;
                -share * share.log2()
            })
            .sum();
        let produced = f64::from(distribution.entropy_bits.to_bits()) / 65_536.0;
        assert!(
            (produced - entropy).abs() <= 2.0 / 65_536.0,
            "entropy {produced} against {entropy}"
        );
        true
    }

    fn check_profile<B, W, D, const N: usize, S>(samples: &[S]) -> bool
    where
        B: SpectrumBackend<N>,
        B::Workspace: Default,
        W: WindowFunction,
        D: DcPolicy,
        S: SpectralWord,
    {
        let config = SpectralConfig::new(1_000, ((N / 4).max(1)) as u8, 9, 10).unwrap();
        let profile = SpectralProfile::<B, W, D, N, S>::new(config).unwrap();
        let mut workspace = B::Workspace::default();
        let result = profile.evaluate(samples, &mut workspace).unwrap();
        let hann = matches!(W::KIND, WindowKind::PeriodicHann);
        let remove_mean = matches!(D::KIND, DcKind::RemoveMean);
        let exact = oracle(samples, hann, remove_mean);
        let powers = result.spectrum.powers;
        assert_eq!(powers.len(), N / 2 + 1);

        let bound = 1_u128 << (2 * spectral_transform_bits(S::BITS, N) + 1);
        let error = exact.transform_error();
        for (bin, &power) in powers.iter().enumerate() {
            assert!(u128::from(power) < bound, "bin {bin} power {power}");
            let magnitude = exact.magnitude(bin);
            let fold = exact.fold(bin) as f64;
            let low = fold * (magnitude - error).max(0.0).powi(2);
            let high = fold * (magnitude + error).powi(2);
            assert!(
                (low..=high).contains(&(power as f64)),
                "bin {bin}: {power} outside [{low}, {high}] (|X| = {magnitude})"
            );
        }

        let energy = u128::from(result.spectrum.time_domain_energy);
        if exact.rectangular {
            let squares: u128 = exact.centered.iter().map(|c| (c * c).unsigned_abs()).sum();
            assert_eq!(energy, squares);
            for bin in [0, N / 4, N / 2] {
                assert_eq!(u128::from(powers[bin]), exact.exact_power(bin), "bin {bin}");
            }
        } else {
            let (mut low, mut high) = (0.0, 0.0);
            for n in 0..N {
                let ideal = exact.ideal(n).abs();
                let slack = exact.hann_conditioning_error(n);
                low += (ideal - slack).max(0.0).powi(2);
                high += (ideal + slack).powi(2);
            }
            assert!((low..=high).contains(&(energy as f64)));
        }
        if remove_mean && exact.rectangular {
            assert_eq!(powers[0], 0);
        }
        check_reductions(&result, config)
    }

    fn check_length<const N: usize, S: SpectralWord>(samples: &[S]) -> usize {
        [
            check_profile::<DirectDft, Rectangular, RemoveMean, N, S>(samples),
            check_profile::<DirectDft, Rectangular, KeepDc, N, S>(samples),
            check_profile::<DirectDft, PeriodicHann, RemoveMean, N, S>(samples),
            check_profile::<DirectDft, PeriodicHann, KeepDc, N, S>(samples),
            check_profile::<Radix2Fft, Rectangular, RemoveMean, N, S>(samples),
            check_profile::<Radix2Fft, Rectangular, KeepDc, N, S>(samples),
            check_profile::<Radix2Fft, PeriodicHann, RemoveMean, N, S>(samples),
            check_profile::<Radix2Fft, PeriodicHann, KeepDc, N, S>(samples),
        ]
        .into_iter()
        .filter(|&defined| defined)
        .count()
    }

    fn windows<S: SampleWord>(len: usize) -> Vec<Vec<S>> {
        let min = S::MIN.to_i64();
        let max = S::MAX.to_i64();
        let word = |value: i64| S::try_from_i64(value.clamp(min, max)).unwrap();
        let mid = min / 2 + max / 2;
        let step = ((max - min) / len as i64).max(1);
        let mut state = 0x9e37_79b9_u32 ^ len as u32;
        vec![
            vec![S::MIN; len],
            vec![S::MAX; len],
            vec![word(mid); len],
            (0..len)
                .map(|i| word(if i == len / 2 { mid + 1 } else { mid }))
                .collect(),
            (0..len)
                .map(|i| if i % 2 == 0 { S::MIN } else { S::MAX })
                .collect(),
            (0..len)
                .map(|i| if i == len / 3 { S::MAX } else { S::MIN })
                .collect(),
            (0..len).map(|i| word(min + step * i as i64)).collect(),
            (0..len)
                .map(|i| {
                    if i < len / 2 {
                        word(mid + (i as i64 % 3))
                    } else {
                        word(max - (i as i64 % 5))
                    }
                })
                .collect(),
            (0..len)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    word(min + i64::from(state) % (max - min + 1))
                })
                .collect(),
            (0..len)
                .map(|i| if i % 4 < 2 { S::MAX } else { S::MIN })
                .collect(),
        ]
    }

    fn check_word<S: SpectralWord>() {
        let mut defined = 0;
        for samples in windows::<S>(4) {
            defined += check_length::<4, S>(&samples);
        }
        for samples in windows::<S>(8) {
            defined += check_length::<8, S>(&samples);
        }
        for samples in windows::<S>(32) {
            defined += check_length::<32, S>(&samples);
        }
        for samples in windows::<S>(128) {
            defined += check_length::<128, S>(&samples);
        }
        assert!(defined >= 4 * 8 * 7, "{defined}");
    }

    #[test]
    fn the_fft_kernel_refuses_lengths_it_cannot_transform() {
        let mut real = [0_i64; 256];
        let mut imaginary = [0_i64; 256];
        let mut powers = [0_u64; 129];
        for (samples, imaginary_len, powers_len) in [
            (256, 256, 129),
            (2, 2, 2),
            (12, 12, 7),
            (64, 32, 33),
            (64, 64, 32),
        ] {
            assert_eq!(
                radix2_fft_in_place(
                    &mut real[..samples],
                    &mut imaginary[..imaginary_len],
                    &mut powers[..powers_len],
                ),
                Err(Error::InvalidConfiguration),
                "{samples} {imaginary_len} {powers_len}"
            );
        }
        let result =
            radix2_fft_in_place(&mut real[..64], &mut imaginary[..64], &mut powers[..33]).unwrap();
        assert_eq!(result.powers.len(), 33);
        assert_eq!(result.time_domain_energy, 0);

        let mut short = [0_u64; 4];
        assert_eq!(
            direct_dft_in_place::<i16, [i16], Rectangular, KeepDc, 2>(&[0; 2], 0, &mut short),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            direct_dft_in_place::<i16, [i16], Rectangular, KeepDc, 8>(&[0; 8], 0, &mut short),
            Err(Error::InvalidConfiguration)
        );
    }

    #[test]
    fn roots_match_the_quarter_table_quadrants() {
        for index in 0..3 * ROOT_TABLE_LEN {
            let wrapped = index % ROOT_TABLE_LEN;
            let (quadrant, offset) = (wrapped / 32, wrapped % 32);
            let forward = QUARTER_COSINE_Q30[offset];
            let reverse = QUARTER_COSINE_Q30[32 - offset];
            let expected = match quadrant {
                0 => (forward, reverse),
                1 => (-reverse, forward),
                2 => (-forward, -reverse),
                _ => (reverse, -forward),
            };
            assert_eq!(root_q30(index), expected, "index {index}");
        }
    }

    fn qualify_length<const N: usize>() {
        let mut samples = [0_i16; N];
        let mut state = 0xa5_c3_19_7d_u32 ^ N as u32;
        for sample in &mut samples {
            state = state.wrapping_mul(22_695_477).wrapping_add(1);
            *sample = (state >> 16) as i16;
        }
        let config = SpectralConfig::new(48_000, ((N / 8).max(1)) as u8, 95, 100).unwrap();
        let direct =
            SpectralProfile::<DirectDft, PeriodicHann, RemoveMean, N, i16>::new(config).unwrap();
        let fft =
            SpectralProfile::<Radix2Fft, PeriodicHann, RemoveMean, N, i16>::new(config).unwrap();
        let mut direct_workspace = DirectDftWorkspace::new();
        let mut fft_workspace = Radix2FftWorkspace::new();
        let direct_result = direct.evaluate(&samples, &mut direct_workspace).unwrap();
        let fft_result = fft.evaluate(&samples, &mut fft_workspace).unwrap();
        let expected = oracle_spectrum(&samples, true, true);
        assert_close(
            direct_result.spectrum.powers,
            &expected,
            MAX_BIN_ERROR_SHARE,
        );
        assert_close(fft_result.spectrum.powers, &expected, MAX_BIN_ERROR_SHARE);
        assert_parseval(
            direct_result.spectrum.powers,
            direct_result.spectrum.time_domain_energy,
            N,
        );
        assert_parseval(
            fft_result.spectrum.powers,
            fft_result.spectrum.time_domain_energy,
            N,
        );
    }

    #[test]
    fn every_supported_radix_two_order_matches_independent_dft_and_parseval() {
        qualify_length::<4>();
        qualify_length::<8>();
        qualify_length::<16>();
        qualify_length::<32>();
        qualify_length::<64>();
        qualify_length::<128>();
    }

    #[test]
    fn both_backends_match_independent_dft_and_frequencies() {
        let tone = [
            1000_i16, 707, 0, -707, -1000, -707, 0, 707, 1000, 707, 0, -707, -1000, -707, 0, 707,
        ];
        let tone_config = SpectralConfig::new(1_600, 3, 95, 100).unwrap();
        let direct_tone =
            SpectralProfile::<DirectDft, Rectangular, RemoveMean, 16, i16>::new(tone_config)
                .unwrap();
        let fft_tone =
            SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, 16, i16>::new(tone_config)
                .unwrap();
        let mut direct_tone_ws = DirectDftWorkspace::new();
        let mut fft_tone_ws = Radix2FftWorkspace::new();
        let direct_tone_res = direct_tone.evaluate(&tone, &mut direct_tone_ws).unwrap();
        let fft_tone_res = fft_tone.evaluate(&tone, &mut fft_tone_ws).unwrap();
        assert_eq!(
            direct_tone_res.values.distribution.unwrap().dominant_bin,
            NonZeroU8::new(2).unwrap()
        );
        assert_eq!(
            fft_tone_res.values.distribution.unwrap().dominant_bin,
            NonZeroU8::new(2).unwrap()
        );

        let samples = mixed_32();
        let config = SpectralConfig::new(12_800, 5, 95, 100).unwrap();
        let direct =
            SpectralProfile::<DirectDft, Rectangular, RemoveMean, 32, i16>::new(config).unwrap();
        let fft =
            SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, 32, i16>::new(config).unwrap();
        let mut direct_workspace = DirectDftWorkspace::new();
        let mut fft_workspace = Radix2FftWorkspace::new();
        let direct_result = direct.evaluate(&samples, &mut direct_workspace).unwrap();
        let fft_result = fft.evaluate(&samples, &mut fft_workspace).unwrap();
        let expected = oracle_spectrum(&samples, false, true);

        assert_close(
            direct_result.spectrum.powers,
            &expected,
            MAX_BIN_ERROR_SHARE,
        );
        assert_close(fft_result.spectrum.powers, &expected, MAX_BIN_ERROR_SHARE);
        assert_close(
            direct_result.spectrum.powers,
            &fft_result
                .spectrum
                .powers
                .iter()
                .map(|value| *value as f64)
                .collect::<Vec<_>>(),
            MAX_BIN_ERROR_SHARE,
        );
        assert_parseval(
            direct_result.spectrum.powers,
            direct_result.spectrum.time_domain_energy,
            32,
        );
        assert_parseval(
            fft_result.spectrum.powers,
            fft_result.spectrum.time_domain_energy,
            32,
        );
        let bin3 = fft_result.spectrum.frequency(3).unwrap();
        assert_eq!(bin3.bin, 3);
        assert_eq!(bin3.numerator_hz, 38_400);
        assert_eq!(bin3.denominator.get(), 32);
        assert_eq!(fft.bin_frequency(3), Some(bin3));
        assert_eq!(fft.bin_frequency(17), None);
        assert_eq!(fft_result.spectrum.frequency(17), None);
        assert_eq!(
            fft_result.dominant_frequency().unwrap().denominator.get(),
            32
        );
        assert_eq!(
            fft_result
                .median_power_frequency()
                .unwrap()
                .denominator
                .get(),
            32
        );
        assert_eq!(
            fft_result.roll_off_frequency().unwrap().denominator.get(),
            32
        );

        // Degenerate, unsupported, or oversized slices have no valid frequency spacing.
        let rate = NonZeroU32::new(1_000).unwrap();
        for powers in [
            &[][..],
            &[42_u64][..],
            &[0_u64; 2][..],
            &[0_u64; 4][..],
            &[0_u64; 66][..],
        ] {
            let malformed = PowerSpectrum {
                powers,
                time_domain_energy: 0,
                spectral_energy: 0,
                sample_rate_hz: rate,
                quality: Quality::Approximate,
            };
            assert_eq!(malformed.frequency(0), None);
        }
    }

    #[test]
    fn constants_impulses_alternation_and_requirements_are_explicit() {
        const N: usize = 128;
        let config = SpectralConfig::new(25_600, 16, 95, 100).unwrap();
        let removed =
            SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, N, i16>::new(config).unwrap();
        let removed_direct =
            SpectralProfile::<DirectDft, Rectangular, RemoveMean, N, i16>::new(config).unwrap();
        let kept = SpectralProfile::<Radix2Fft, Rectangular, KeepDc, N, i16>::new(config).unwrap();
        let mut workspace = Radix2FftWorkspace::new();
        let mut direct_workspace = DirectDftWorkspace::new();

        let constant = [i16::MAX; N];
        let result = removed.evaluate(&constant, &mut workspace).unwrap();
        assert!(result.spectrum.powers.iter().all(|power| *power == 0));
        assert_eq!(result.values.distribution, None);
        assert_eq!(result.dominant_frequency(), None);
        assert_eq!(result.median_power_frequency(), None);
        assert_eq!(result.roll_off_frequency(), None);
        let direct_result = removed_direct
            .evaluate(&constant, &mut direct_workspace)
            .unwrap();
        assert!(
            direct_result
                .spectrum
                .powers
                .iter()
                .all(|power| *power == 0)
        );

        let kept_result = kept.evaluate(&constant, &mut workspace).unwrap();
        assert!(kept_result.spectrum.powers[0] > 0);
        assert_eq!(kept_result.values.total_non_dc_power, 0);
        assert_eq!(kept_result.values.distribution, None);

        let kept_req = kept.requirements();
        let removed_req = removed.requirements();
        let direct_req = removed_direct.requirements();
        assert_eq!(kept_req.sum_sample_reads, 0);
        assert_eq!(removed_req.sum_sample_reads, N);
        assert_eq!(direct_req.sum_sample_reads, N);
        assert_eq!(direct_req.conditioned_sample_evaluations, N * (N / 2 + 1));
        assert_eq!(direct_req.direct_dft_terms, N * (N / 2));
        assert_eq!(direct_req.fft_butterflies, 0);
        assert_eq!(removed_req.direct_dft_terms, 0);
        assert_eq!(removed_req.fft_butterflies, (N / 2) * 7);
        assert_eq!(direct_req.maximum_feature_bin_reads, 65 + 64 * 2);
        assert_eq!(direct_req.maximum_log2_refinement_steps, 65 * 16);
        assert_eq!(direct_req.maximum_integer_square_roots, 1);
        assert!(direct_req.workspace_bytes < removed_req.workspace_bytes);

        let mut impulse = [0_i16; N];
        impulse[3] = i16::MAX;
        let result = removed.evaluate(&impulse, &mut workspace).unwrap();
        assert!(result.values.distribution.is_some());
        assert_parseval(
            result.spectrum.powers,
            result.spectrum.time_domain_energy,
            N,
        );
        let direct_result = removed_direct
            .evaluate(&impulse, &mut direct_workspace)
            .unwrap();
        assert_close(
            direct_result.spectrum.powers,
            &oracle_spectrum(&impulse, false, true),
            MAX_BIN_ERROR_SHARE,
        );

        let alternating: [i16; N] =
            core::array::from_fn(|index| if index % 2 == 0 { i16::MIN } else { i16::MAX });
        let nyquist = (N / 2) as u8;
        let distribution = removed
            .evaluate(&alternating, &mut workspace)
            .unwrap()
            .values
            .distribution
            .unwrap();
        assert_eq!(distribution.dominant_bin.get(), nyquist);
        assert_eq!(distribution.median_power_bin.get(), nyquist);
        let direct_distribution = removed_direct
            .evaluate(&alternating, &mut direct_workspace)
            .unwrap()
            .values
            .distribution
            .unwrap();
        assert_eq!(direct_distribution.dominant_bin.get(), nyquist);
        assert_eq!(direct_distribution.median_power_bin.get(), nyquist);
    }

    #[test]
    fn all_admitted_words_match_exact_oracle_and_reductions() {
        check_word::<i8>();
        check_word::<i16>();
        check_word::<u8>();
        check_word::<u16>();
    }

    #[test]
    fn mean_removal_is_translation_and_width_invariant() {
        fn powers<B, W, const N: usize, S>(samples: &[S]) -> (Vec<u64>, u64)
        where
            B: SpectrumBackend<N>,
            B::Workspace: Default,
            W: WindowFunction,
            S: SpectralWord,
        {
            let config = SpectralConfig::new(1_000, 4, 9, 10).unwrap();
            let profile = SpectralProfile::<B, W, RemoveMean, N, S>::new(config).unwrap();
            let mut workspace = B::Workspace::default();
            let result = profile.evaluate(samples, &mut workspace).unwrap();
            (
                result.spectrum.powers.to_vec(),
                result.spectrum.time_domain_energy,
            )
        }
        fn check<B: SpectrumBackend<32>, W: WindowFunction>()
        where
            B::Workspace: Default,
        {
            for signed in windows::<i8>(32) {
                let unsigned: Vec<u8> =
                    signed.iter().map(|&x| (i16::from(x) + 128) as u8).collect();
                let wide: Vec<i16> = signed.iter().map(|&x| i16::from(x)).collect();
                let expected = powers::<B, W, 32, i8>(&signed);
                assert_eq!(powers::<B, W, 32, u8>(&unsigned), expected);
                assert_eq!(powers::<B, W, 32, i16>(&wide), expected);
            }
            for signed in windows::<i16>(32) {
                let unsigned: Vec<u16> = signed
                    .iter()
                    .map(|&x| (i32::from(x) + 32_768) as u16)
                    .collect();
                assert_eq!(
                    powers::<B, W, 32, u16>(&unsigned),
                    powers::<B, W, 32, i16>(&signed)
                );
            }
        }
        check::<DirectDft, Rectangular>();
        check::<DirectDft, PeriodicHann>();
        check::<Radix2Fft, Rectangular>();
        check::<Radix2Fft, PeriodicHann>();
    }

    #[test]
    fn width_formulas_and_configuration_validation() {
        let mut length = 4;
        while length <= MAX_PROVEN_SPECTRAL_SAMPLES {
            let growth = length.trailing_zeros();
            assert!(spectral_length_is_valid(length));
            for bits in [8, 16, 32] {
                assert_eq!(spectral_conditioned_bits(bits, length), bits + growth);
                assert_eq!(spectral_transform_bits(bits, length), bits + 2 * growth);
                assert_eq!(
                    spectral_word_admits(bits, length),
                    bits <= 16,
                    "{bits} {length}"
                );
            }
            length *= 2;
        }
        assert!(!spectral_length_is_valid(0));
        assert!(!spectral_length_is_valid(2));
        assert!(!spectral_length_is_valid(12));
        assert!(!spectral_length_is_valid(256));
        assert_eq!(
            spectral_transform_bits(16, MAX_PROVEN_SPECTRAL_SAMPLES),
            MAX_SPECTRAL_TRANSFORM_BITS
        );
        assert_eq!(spectral_transform_bits(16, 100), 30);
        assert!(!spectral_word_admits(16, 256));
        assert!(!spectral_word_admits(8, usize::MAX));

        assert_eq!(
            SpectralConfig::new(0, 4, 9, 10),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            SpectralConfig::new(1_000, 0, 9, 10),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            SpectralConfig::new(1_000, 65, 9, 10),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            SpectralConfig::new(1_000, 4, 0, 10),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            SpectralConfig::new(1_000, 4, 9, 0),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            SpectralConfig::new(1_000, 4, 11, 10),
            Err(Error::InvalidConfiguration)
        );

        let config = SpectralConfig::new(8_000, 4, 9, 10).unwrap();
        assert_eq!(config.sample_rate_hz().get(), 8_000);
        assert_eq!(config.low_band_end_bin().get(), 4);
        assert_eq!(config.roll_off_numerator().get(), 9);
        assert_eq!(config.roll_off_denominator().get(), 10);

        let profile =
            SpectralProfile::<DirectDft, PeriodicHann, KeepDc, 8, i16>::new(config).unwrap();
        assert_eq!(profile.config(), config);
        assert_eq!(
            SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, 256, i16>::new(config),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            SpectralProfile::<DirectDft, Rectangular, RemoveMean, 12, i16>::new(config),
            Err(Error::InvalidConfiguration)
        );
        let wide_band = SpectralConfig::new(1_000, 5, 9, 10).unwrap();
        assert_eq!(
            SpectralProfile::<DirectDft, PeriodicHann, KeepDc, 8, i16>::new(wide_band),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            DirectDftWorkspace::<8>::default(),
            DirectDftWorkspace::new()
        );
        assert_eq!(
            Radix2FftWorkspace::<8>::default(),
            Radix2FftWorkspace::new()
        );
    }

    struct BrokenView<'a, S> {
        samples: &'a [S],
    }

    impl<S: SampleWord> SampleView<S> for BrokenView<'_, S> {
        fn len(&self) -> usize {
            self.samples.len()
        }

        fn sample(&self, index: usize) -> Option<S> {
            if index + 1 == self.samples.len() {
                None
            } else {
                self.samples.get(index).copied()
            }
        }
    }

    struct FlakyView<'a, S> {
        samples: &'a [S],
        fail_after: usize,
        reads: Cell<usize>,
    }

    impl<S: SampleWord> SampleView<S> for FlakyView<'_, S> {
        fn len(&self) -> usize {
            self.samples.len()
        }

        fn sample(&self, index: usize) -> Option<S> {
            let count = self.reads.get();
            self.reads.set(count + 1);
            if count >= self.fail_after {
                None
            } else {
                self.samples.get(index).copied()
            }
        }
    }

    #[test]
    fn view_and_length_failures_are_typed_without_panicking() {
        let first = [10_i16, -20, 30, -40, 50, -60, 70, -80];
        let second = [1_i16, 2, 3, 4, 5, 6, 7, 8];
        let config = SpectralConfig::new(1_000, 2, 9, 10).unwrap();

        // RemoveMean rejects both wrong length and BrokenView before writing either workspace.
        let direct_rm =
            SpectralProfile::<DirectDft, PeriodicHann, RemoveMean, 8, i16>::new(config).unwrap();
        let mut direct_ws = DirectDftWorkspace::new();
        direct_rm.evaluate(&first, &mut direct_ws).unwrap();
        let direct_before = direct_ws.clone();
        assert_eq!(
            direct_rm.evaluate(&second[..7], &mut direct_ws),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(direct_ws, direct_before);
        assert_eq!(
            direct_rm.evaluate(&BrokenView { samples: &second }, &mut direct_ws),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(direct_ws, direct_before);

        let fft_rm =
            SpectralProfile::<Radix2Fft, PeriodicHann, RemoveMean, 8, i16>::new(config).unwrap();
        let mut fft_ws = Radix2FftWorkspace::new();
        fft_rm.evaluate(&first, &mut fft_ws).unwrap();
        let fft_before = fft_ws.clone();
        assert_eq!(
            fft_rm.evaluate(&second[..7], &mut fft_ws),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(fft_ws, fft_before);
        assert_eq!(
            fft_rm.evaluate(&BrokenView { samples: &second }, &mut fft_ws),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(fft_ws, fft_before);

        // KeepDc exercises view failures inside both backends directly.
        let direct_keep =
            SpectralProfile::<DirectDft, Rectangular, KeepDc, 8, i16>::new(config).unwrap();
        assert_eq!(
            direct_keep.evaluate(&BrokenView { samples: &second }, &mut direct_ws),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(direct_ws, direct_before);
        let flaky = FlakyView {
            samples: &second,
            fail_after: 10,
            reads: Cell::new(0),
        };
        assert_eq!(
            direct_keep.evaluate(&flaky, &mut direct_ws),
            Err(Error::ViewContractViolation)
        );

        let fft_keep =
            SpectralProfile::<Radix2Fft, Rectangular, KeepDc, 8, i16>::new(config).unwrap();
        assert_eq!(
            fft_keep.evaluate(&BrokenView { samples: &second }, &mut fft_ws),
            Err(Error::ViewContractViolation)
        );
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_spectral_profile_is_const_evaluable_on_nightly() {
        const CONFIG: SpectralConfig = match SpectralConfig::new(1_600, 2, 9, 10) {
            Ok(config) => config,
            Err(_) => panic!("valid config"),
        };
        const TONE: [i16; 8] = [1_000, 0, -1_000, 0, 1_000, 0, -1_000, 0];

        const FFT_OUT: (u8, u64, u64, usize) = {
            let profile =
                match SpectralProfile::<Radix2Fft, PeriodicHann, RemoveMean, 8, i16>::new(CONFIG) {
                    Ok(profile) => profile,
                    Err(_) => panic!("valid profile"),
                };
            let mut ws = Radix2FftWorkspace::new();
            let result = match profile.evaluate(&TONE, &mut ws) {
                Ok(result) => result,
                Err(_) => panic!("valid evaluate"),
            };
            let dominant = match result.dominant_frequency() {
                Some(freq) => freq.bin,
                None => 0,
            };
            let req = profile.requirements();
            (
                dominant,
                result.values.total_non_dc_power,
                result.spectrum.time_domain_energy,
                req.fft_butterflies,
            )
        };

        const DIRECT_OUT: (u8, u64, usize) = {
            let profile =
                match SpectralProfile::<DirectDft, Rectangular, KeepDc, 8, i16>::new(CONFIG) {
                    Ok(profile) => profile,
                    Err(_) => panic!("valid profile"),
                };
            let mut ws = DirectDftWorkspace::new();
            let result = match profile.evaluate(&TONE, &mut ws) {
                Ok(result) => result,
                Err(_) => panic!("valid evaluate"),
            };
            let dominant = match result.dominant_frequency() {
                Some(freq) => freq.bin,
                None => 0,
            };
            let req = profile.requirements();
            (
                dominant,
                result.values.total_non_dc_power,
                req.direct_dft_terms,
            )
        };

        assert_eq!(FFT_OUT.0, 2);
        assert!(FFT_OUT.1 > 0);
        assert!(FFT_OUT.2 > 0);
        assert_eq!(FFT_OUT.3, 12);
        assert_eq!(DIRECT_OUT.0, 2);
        assert!(DIRECT_OUT.1 > 0);
        assert_eq!(DIRECT_OUT.2, 32);
    }
}
