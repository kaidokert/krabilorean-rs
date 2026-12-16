//! Compile-time multi-channel feature-bank coordination.

use core::mem::size_of;
use core::num::NonZeroU32;

use const_num_traits::ConstZero;

use super::Cached;
pub use super::Fresh;
use super::derived::TailOutlierThresholds;
use super::distribution::{Distribution, DistributionKind};
use super::periodicity::{
    BankPeriodicity, BlockPeriodicityEvaluation, CenteredArtifact, Periodicity, PeriodicityResult,
    PeriodicityWork, evaluate_block_scaled, periodicity_word_admits,
};
use super::quantile::{BankQuantiles, QuantileSketchSnapshot, Quantiles};
use crate::Error;
use crate::index::IndexBelow;
use crate::interval::{IntervalHistory, IntervalSnapshot};
use crate::online::MergeableOnline;
use crate::personality::{BinaryShiftRounding, PersonalityWord};
use crate::policy::CounterWord;
use crate::rolling::distribution::NoDistribution as NoRollingDistribution;
use crate::rolling::evaluate::HorizonState;
use crate::rolling::{EvaluationWork, RollingScalars, SelectedLag};
use crate::sample::WindowWord;
use crate::sealed::{Internal, SquareSumOps, SumOps, WindowLane};
use crate::view::{SampleRun, SampleView};

const _: () = assert!(
    crate::rolling::MAX_PROVEN_ROLLING_SAMPLES
        == super::periodicity::MAX_PROVEN_PERIODICITY_SAMPLES
);

/// Stable schema identity for feature-bank frames.
pub const FEATURE_BANK_SCHEMA_ID: u32 = 0x4b_52_42_31;
/// Integer schema version for the current frame accessors.
pub const FEATURE_BANK_SCHEMA_VERSION: u16 = 1;

c0nst::c0nst! {
    /// Sample word supported by [`FeatureBank`]: `i8`, `i16`, `i32`, `u8`, `u16`, and `u32`.
    pub c0nst trait BankWord: [c0nst] WindowWord + [c0nst] PersonalityWord {}

    c0nst impl<S: [c0nst] WindowWord + [c0nst] PersonalityWord> BankWord for S {}
}

/// Runtime schedule and semantic configuration for one fixed-capacity channel of `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChannelConfig<const HORIZONS: usize, const LAGS: usize, S> {
    /// Caller-defined stable semantic channel identity.
    pub channel_id: u32,
    /// Strictly increasing exact rolling suffix lengths in `1..=CAPACITY`.
    pub horizons: [usize; HORIZONS],
    /// Accepted channel samples between emitted frames.
    pub frame_every: NonZeroU32,
    /// Accepted channel samples in one completed interval; must fit in `D::Counter`.
    pub interval_every: NonZeroU32,
    /// Accepted channel samples between rolling scalar evaluations.
    pub rolling_every: NonZeroU32,
    /// Accepted channel samples between periodicity evaluations; must be a multiple of `rolling_every`.
    pub periodicity_every: NonZeroU32,
    /// Threshold shared by rolling crossings and strict-high runs.
    pub rolling_threshold: S,
    /// Strictly increasing selected lags below `CAPACITY` for rolling autocorrelation.
    pub selected_lags: [u8; LAGS],
    /// Conservative distribution tail and outlier thresholds.
    pub tail_outliers: TailOutlierThresholds<S>,
}

/// Policy for an interval cadence change while a partial interval exists.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActiveIntervalPolicy {
    /// Reject a cadence change that would reinterpret a partial interval.
    Preserve,
    /// Explicitly discard only the active partial interval.
    Reset,
}

const _: () =
    assert!(size_of::<Option<ActiveIntervalPolicy>>() == size_of::<ActiveIntervalPolicy>());

/// Outcome of transactional channel reconfiguration with discarded count in counter word `C`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BankReconfiguration<C> {
    /// Whether any configuration value changed.
    pub changed: bool,
    /// Samples explicitly discarded from the active interval.
    pub discarded_active_samples: C,
    /// New per-channel configuration epoch.
    pub channel_configuration_epoch: u32,
    /// New bank-wide configuration epoch.
    pub bank_configuration_epoch: u32,
    /// New bank revision.
    pub bank_revision: u64,
}

const _: () =
    assert!(size_of::<Option<BankReconfiguration<u32>>>() == size_of::<BankReconfiguration<u32>>());

/// Outcome of a logical channel reset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BankReset {
    /// Samples logically removed from the channel ring.
    pub cleared_rolling_samples: usize,
    /// Whether the channel held any state.
    pub changed: bool,
    /// New channel revision.
    pub channel_revision: u64,
    /// New bank revision.
    pub bank_revision: u64,
}

const _: () = assert!(size_of::<Option<BankReset>>() == size_of::<BankReset>());

/// Observable coordinator state for one channel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChannelStatus {
    /// Zero-based physical channel index.
    pub channel_index: usize,
    /// Caller-defined semantic channel identity.
    pub channel_id: u32,
    /// Accepted samples since the last channel reset.
    pub samples_seen: u64,
    /// Samples currently retained by the physical ring.
    pub retained_samples: usize,
    /// Monotonic accepted-mutation revision.
    pub revision: u64,
    /// Monotonic configuration epoch.
    pub configuration_epoch: u32,
    /// Frames emitted since reset.
    pub frame_sequence: u64,
}

/// Version and provenance header copied into every borrowed frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FeatureFrameHeader {
    /// [`FEATURE_BANK_SCHEMA_ID`].
    pub schema_id: u32,
    /// [`FEATURE_BANK_SCHEMA_VERSION`].
    pub schema_version: u16,
    /// Bank configuration epoch.
    pub bank_configuration_epoch: u32,
    /// Channel configuration epoch.
    pub channel_configuration_epoch: u32,
    /// Zero-based physical channel index.
    pub channel_index: usize,
    /// Caller-defined semantic channel identity.
    pub channel_id: u32,
    /// One-based emitted-frame sequence.
    pub frame_sequence: u64,
    /// Accepted samples since channel reset.
    pub samples_seen: u64,
    /// Channel mutation revision represented by the frame.
    pub channel_revision: u64,
    /// Bank mutation revision represented by the frame.
    pub bank_revision: u64,
    /// Configured frame cadence.
    pub frame_every: NonZeroU32,
}

const _: () = assert!(size_of::<Option<FeatureFrameHeader>>() == size_of::<FeatureFrameHeader>());

/// Borrowed rolling scalar and selected-lag cache.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BankRollingResult<'a, const LAGS: usize, S: WindowWord> {
    /// Exact scalar features at the cached revision, or `None` when empty.
    pub scalars: Option<RollingScalars<S>>,
    /// Selected fixed-lag results at the cached revision.
    pub lags: &'a [SelectedLag<S>; LAGS],
}

/// Concrete compile-time storage dimensions of a [`FeatureBank`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FeatureBankRequirements {
    /// Static channel count.
    pub channels: usize,
    /// Samples in each physical ring.
    pub capacity_per_channel: usize,
    /// Rolling horizons per channel.
    pub horizons_per_channel: usize,
    /// Completed intervals retained per channel.
    pub intervals_per_channel: usize,
    /// Bytes in all caller-owned raw rings.
    pub raw_ring_bytes: usize,
    /// Bytes in all derived classification rings.
    pub classification_ring_bytes: usize,
    /// Bytes in the coordinator excluding caller-owned raw rings.
    pub bank_bytes: usize,
    /// Bytes in one channel state.
    pub channel_state_bytes: usize,
    /// Bytes in one borrowed frame handle.
    pub frame_handle_bytes: usize,
    /// Quantile buckets retained per history.
    pub quantile_buckets: usize,
}

/// Maximum bounded work paid by one channel under its configured cadences.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChannelWorkRequirements<const HORIZONS: usize> {
    /// Configured frame cadence in accepted channel samples.
    pub frame_every: NonZeroU32,
    /// Configured interval rotation cadence.
    pub interval_every: NonZeroU32,
    /// Configured rolling scalar cadence.
    pub rolling_every: NonZeroU32,
    /// Configured periodicity cadence.
    pub periodicity_every: NonZeroU32,
    /// Distribution classifications on every accepted sample, zero when disabled.
    pub distribution_classifications_per_update: usize,
    /// Distribution additions on every accepted sample, zero when disabled.
    pub distribution_additions_per_update: usize,
    /// Maximum rolling distribution removals after warm-up, zero when disabled.
    pub maximum_distribution_removals_per_update: usize,
    /// Rank-sketch additions on every accepted sample, zero when disabled.
    pub quantile_additions_per_update: usize,
    /// Maximum rank-sketch removals after warm-up, zero when disabled.
    pub maximum_quantile_removals_per_update: usize,
    /// Exact maximum scalar evaluator work per horizon on rolling cadence.
    pub rolling_evaluations: [EvaluationWork; HORIZONS],
    /// Exact periodicity work per horizon on periodicity cadence (zero artifact reads), or `None` when disabled.
    pub periodicity_evaluations: [Option<PeriodicityWork>; HORIZONS],
    /// Retained sample/classification visits needed to rebuild all rolling distributions, zero when disabled.
    pub maximum_distribution_rebuild_samples: usize,
    /// Retained raw-sample visits needed to rebuild all rank sketches, zero when disabled.
    pub maximum_quantile_rebuild_samples: usize,
}

#[derive(Clone, Copy)]
struct IntervalRing<S: Copy, const INTERVALS: usize> {
    active: S,
    completed: [S; INTERVALS],
}

impl<S: Copy, const INTERVALS: usize> IntervalRing<S, INTERVALS> {
    const fn new(empty: S) -> Self {
        Self {
            active: empty,
            completed: [empty; INTERVALS],
        }
    }

    const fn rotate(&mut self, (oldest, completed_len): (usize, usize), empty: S) {
        let oldest = IndexBelow::<INTERVALS>::clamped(oldest);
        let target = if completed_len >= INTERVALS {
            oldest
        } else {
            oldest.wrapping_add(completed_len)
        };
        *target.slot_mut(&mut self.completed) = self.active;
        self.active = empty;
    }

    const fn newest(&self, (oldest, completed_len): (usize, usize), age: usize) -> Option<&S> {
        if age >= completed_len {
            return None;
        }
        let offset = completed_len - (age + 1);
        Some(
            IndexBelow::<INTERVALS>::clamped(oldest)
                .wrapping_add(offset)
                .slot(&self.completed),
        )
    }

    const fn reset(&mut self, empty: S) {
        self.active = empty;
        self.completed = [empty; INTERVALS];
    }
}

#[derive(Clone, Copy)]
struct ChannelState<
    P: MergeableOnline,
    D: Distribution<S>,
    const CAPACITY: usize,
    const HORIZONS: usize,
    const INTERVALS: usize,
    const LAGS: usize,
    Q: BankQuantiles,
    T: BankPeriodicity,
    S: BankWord,
> {
    config: ChannelConfig<HORIZONS, LAGS, S>,
    cumulative_profile: P,
    intervals: IntervalHistory<P, INTERVALS, D::Counter>,
    classifications: [D::Class; CAPACITY],
    cumulative_distribution: D::State,
    interval_distributions: IntervalRing<D::State, INTERVALS>,
    rolling_distributions: [D::State; HORIZONS],
    cumulative_quantile: Q::Sketch<D::Counter, S>,
    interval_quantiles: IntervalRing<Q::Sketch<D::Counter, S>, INTERVALS>,
    rolling_quantiles: [Q::Sketch<D::Counter, S>; HORIZONS],
    rolling_cache: [Cached<HorizonState<(), LAGS, S>>; HORIZONS],
    periodicity_cache: [T::Cache; HORIZONS],
    retained: usize,
    next_write: usize,
    samples_seen: u64,
    revision: u64,
    configuration_epoch: u32,
    frame_sequence: u64,
}

impl<
    P: MergeableOnline,
    D: Distribution<S>,
    const CAPACITY: usize,
    const HORIZONS: usize,
    const INTERVALS: usize,
    const LAGS: usize,
    Q: BankQuantiles,
    T: BankPeriodicity,
    S: BankWord,
> ChannelState<P, D, CAPACITY, HORIZONS, INTERVALS, LAGS, Q, T, S>
{
    const fn status(&self, channel_index: usize) -> ChannelStatus {
        ChannelStatus {
            channel_index,
            channel_id: self.config.channel_id,
            samples_seen: self.samples_seen,
            retained_samples: self.retained,
            revision: self.revision,
            configuration_epoch: self.configuration_epoch,
            frame_sequence: self.frame_sequence,
        }
    }
}

c0nst::c0nst! {
    impl<
        P: MergeableOnline,
        D: Distribution<S>,
        const CAPACITY: usize,
        const HORIZONS: usize,
        const INTERVALS: usize,
        const LAGS: usize,
        Q: BankQuantiles,
        T: BankPeriodicity,
        S: BankWord,
    > ChannelState<P, D, CAPACITY, HORIZONS, INTERVALS, LAGS, Q, T, S>
    {
        c0nst fn new(
            mut profile: P,
            distribution: D,
            config: ChannelConfig<HORIZONS, LAGS, S>,
        ) -> Result<Self, Error>
        where
            P: [c0nst] MergeableOnline,
            D: [c0nst] Distribution<S>,
            D::Counter: [c0nst] CounterWord,
            Q: [c0nst] BankQuantiles,
            T: [c0nst] BankPeriodicity,
            S: [c0nst] BankWord,
        {
            let token = Internal::new();
            profile.reset();
            let intervals = IntervalHistory::new(profile);
            let class = const_try!(distribution.classify(S::ZERO, token));
            let distribution_state = distribution.empty_state(token);
            let quantile = Q::empty(token);
            Ok(Self {
                config,
                cumulative_profile: profile,
                intervals,
                classifications: [class; CAPACITY],
                cumulative_distribution: distribution_state,
                interval_distributions: IntervalRing::new(distribution_state),
                rolling_distributions: [distribution_state; HORIZONS],
                cumulative_quantile: quantile,
                interval_quantiles: IntervalRing::new(quantile),
                rolling_quantiles: [quantile; HORIZONS],
                rolling_cache: [Cached::empty(); HORIZONS],
                periodicity_cache: [T::empty(token); HORIZONS],
                retained: 0,
                next_write: 0,
                samples_seen: 0,
                revision: 0,
                configuration_epoch: 0,
                frame_sequence: 0,
            })
        }
    }
}

/// Fixed-capacity multi-channel feature bank over `S` borrowing caller-owned rings.
pub struct FeatureBank<
    'a,
    P: MergeableOnline,
    D: Distribution<S>,
    const CHANNELS: usize,
    const CAPACITY: usize,
    const HORIZONS: usize,
    const INTERVALS: usize,
    const LAGS: usize,
    Q: BankQuantiles,
    T: BankPeriodicity,
    S: BankWord,
> {
    storage: &'a mut [[S; CAPACITY]; CHANNELS],
    distribution: D,
    channels: [ChannelState<P, D, CAPACITY, HORIZONS, INTERVALS, LAGS, Q, T, S>; CHANNELS],
    revision: u64,
    configuration_epoch: u32,
}

impl<
    'a,
    P: MergeableOnline<Sample = S>,
    D: Distribution<S>,
    const CHANNELS: usize,
    const CAPACITY: usize,
    const HORIZONS: usize,
    const INTERVALS: usize,
    const LAGS: usize,
    Q: BankQuantiles,
    T: BankPeriodicity,
    S: BankWord,
> FeatureBank<'a, P, D, CHANNELS, CAPACITY, HORIZONS, INTERVALS, LAGS, Q, T, S>
{
    /// Returns current channel coordinator state.
    pub const fn channel_status(&self, channel_index: usize) -> Option<ChannelStatus> {
        match self.channels.split_at_checked(channel_index) {
            Some((_, [channel, ..])) => Some(channel.status(channel_index)),
            _ => None,
        }
    }

    /// Returns current bank revision.
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Returns current bank configuration epoch.
    pub const fn configuration_epoch(&self) -> u32 {
        self.configuration_epoch
    }

    /// Returns concrete compile-time storage dimensions.
    pub const fn requirements(&self) -> FeatureBankRequirements {
        FeatureBankRequirements {
            channels: CHANNELS,
            capacity_per_channel: CAPACITY,
            horizons_per_channel: HORIZONS,
            intervals_per_channel: INTERVALS,
            raw_ring_bytes: size_of::<[[S; CAPACITY]; CHANNELS]>(),
            classification_ring_bytes: size_of::<[[D::Class; CAPACITY]; CHANNELS]>(),
            bank_bytes: size_of::<Self>(),
            channel_state_bytes: size_of::<
                ChannelState<P, D, CAPACITY, HORIZONS, INTERVALS, LAGS, Q, T, S>,
            >(),
            frame_handle_bytes: size_of::<
                FeatureFrame<'_, 'a, P, D, CHANNELS, CAPACITY, HORIZONS, INTERVALS, LAGS, Q, T, S>,
            >(),
            quantile_buckets: Q::BUCKETS,
        }
    }
}

c0nst::c0nst! {
    impl<
        'a,
        P: MergeableOnline<Sample = S>,
        D: Distribution<S>,
        const CHANNELS: usize,
        const CAPACITY: usize,
        const HORIZONS: usize,
        const INTERVALS: usize,
        const LAGS: usize,
        Q: BankQuantiles,
        T: BankPeriodicity,
        S: BankWord,
    > FeatureBank<'a, P, D, CHANNELS, CAPACITY, HORIZONS, INTERVALS, LAGS, Q, T, S>
    {
        /// Creates an empty bank after validating static and runtime dimensions.
        pub c0nst fn new(
            storage: &'a mut [[S; CAPACITY]; CHANNELS],
            profiles: [P; CHANNELS],
            distribution: D,
            configs: [ChannelConfig<HORIZONS, LAGS, S>; CHANNELS],
        ) -> Result<Self, Error>
        where
            P: [c0nst] MergeableOnline<Sample = S>,
            D: [c0nst] Distribution<S>,
            D::Counter: [c0nst] CounterWord,
            Q: [c0nst] BankQuantiles,
            T: [c0nst] BankPeriodicity,
            S: [c0nst] BankWord,
        {
            const {
                assert!(
                    !T::ENABLED || periodicity_word_admits(S::BITS),
                    "exact periodicity is proven for 8- and 16-bit words only"
                );
            }
            let ([first_profile, ..], [first_config, ..]) =
                (profiles.as_slice(), configs.as_slice())
            else {
                return Err(Error::InvalidConfiguration);
            };
            if CAPACITY == 0
                || CAPACITY > crate::rolling::MAX_PROVEN_ROLLING_SAMPLES
                || !crate::rolling::distribution::rolling_counter_holds(D::Counter::BITS, CAPACITY)
                || HORIZONS == 0
                || (T::ENABLED
                    && (T::MIN_PERIOD == 0
                        || T::MIN_PERIOD > T::MAX_PERIOD
                        || T::MAX_PERIOD >= CAPACITY))
            {
                return Err(Error::InvalidConfiguration);
            }
            let mut index = 0_usize;
            while index < CHANNELS {
                const_try!(validate_config::<CAPACITY, HORIZONS, LAGS, D::Counter, S>(
                    &configs[index],
                ));
                index += 1;
            }
            let first = const_try!(ChannelState::new(
                *first_profile,
                distribution,
                *first_config,
            ));
            let mut channels = [first; CHANNELS];
            let mut index = 1_usize;
            while index < CHANNELS {
                channels[index] =
                    const_try!(ChannelState::new(profiles[index], distribution, configs[index]));
                index += 1;
            }
            Ok(Self {
                storage,
                distribution,
                channels,
                revision: 0,
                configuration_epoch: 0,
            })
        }

        /// Accepts one sample transactionally and emits a borrowed frame at the configured cadence.
        #[allow(clippy::type_complexity)]
        pub c0nst fn update(
            &mut self,
            channel_index: usize,
            sample: S,
        ) -> Result<
            Option<
                FeatureFrame<'_, 'a, P, D, CHANNELS, CAPACITY, HORIZONS, INTERVALS, LAGS, Q, T, S>,
            >,
            Error,
        >
        where
            P: [c0nst] MergeableOnline<Sample = S>,
            D: [c0nst] Distribution<S>,
            D::Counter: [c0nst] CounterWord,
            Q: [c0nst] BankQuantiles,
            T: [c0nst] BankPeriodicity,
            S: [c0nst] BankWord,
            S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
            S::Sum: [c0nst] SumOps<S::SquareSum, S::Mean>,
            S::SquareSum: [c0nst] SquareSumOps,
        {
            if channel_index >= CHANNELS {
                return Err(Error::InvalidConfiguration);
            }
            let token = Internal::new();
            let bank_revision = const_try!(opt_overflow(self.revision.checked_add(1)));
            // Stage all mutations in one prospective copy; commit only after every step succeeds.
            let mut prospective = self.channels[channel_index];
            let storage = &self.storage[channel_index];
            let revision = const_try!(opt_overflow(prospective.revision.checked_add(1)));
            let samples_seen = const_try!(opt_overflow(prospective.samples_seen.checked_add(1)));
            let target = prospective.next_write;
            let incoming_class = const_try!(self.distribution.classify(sample, token));

            let mut outgoing = [None; HORIZONS];
            let mut h = 0_usize;
            while h < HORIZONS {
                let horizon = prospective.config.horizons[h];
                if prospective.retained >= horizon {
                    let logical = prospective.retained - horizon;
                    let physical = physical_index::<CAPACITY>(
                        prospective.retained,
                        prospective.next_write,
                        logical,
                    );
                    if let (Some(old_sample), Some(old_class)) = (
                        slice_at(storage, physical),
                        slice_at(&prospective.classifications, physical),
                    ) {
                        outgoing[h] = Some((old_sample, old_class));
                    }
                }
                h += 1;
            }

            const_try!(prospective.cumulative_profile.update(sample));
            const_try!(prospective.intervals.update(sample));
            const_try!(self.distribution.add(
                &mut prospective.cumulative_distribution,
                incoming_class,
                token,
            ));
            const_try!(self.distribution.add(
                &mut prospective.interval_distributions.active,
                incoming_class,
                token,
            ));
            const_try!(Q::update(&mut prospective.cumulative_quantile, sample, token));
            const_try!(Q::update(
                &mut prospective.interval_quantiles.active,
                sample,
                token,
            ));

            let mut h = 0_usize;
            while h < HORIZONS {
                if let Some((outgoing_sample, outgoing_class)) = outgoing[h] {
                    const_try!(self.distribution.remove(
                        &mut prospective.rolling_distributions[h],
                        outgoing_class,
                        token,
                    ));
                    const_try!(Q::remove(
                        &mut prospective.rolling_quantiles[h],
                        outgoing_sample,
                        token,
                    ));
                }
                const_try!(self.distribution.add(
                    &mut prospective.rolling_distributions[h],
                    incoming_class,
                    token,
                ));
                const_try!(Q::update(&mut prospective.rolling_quantiles[h], sample, token));
                h += 1;
            }

            let interval_boundary = prospective.intervals.status().active_samples.to_u64()
                == prospective.config.interval_every.get() as u64;
            if interval_boundary {
                let cursor = prospective.intervals.ring_cursor();
                prospective
                    .interval_distributions
                    .rotate(cursor, self.distribution.empty_state(token));
                prospective.interval_quantiles.rotate(cursor, Q::empty(token));
                const_try!(prospective.intervals.rotate());
            }

            write_at(&mut prospective.classifications, target, incoming_class);
            prospective.retained = if prospective.retained < CAPACITY {
                prospective.retained + 1
            } else {
                CAPACITY
            };
            prospective.next_write = if target + 1 == CAPACITY { 0 } else { target + 1 };
            prospective.samples_seen = samples_seen;
            prospective.revision = revision;

            let view = ProspectiveRingView {
                storage,
                target,
                incoming: sample,
                retained: prospective.retained,
                next_write: prospective.next_write,
            };
            if samples_seen % (prospective.config.rolling_every.get() as u64) == 0 {
                // `validate_config` enforces `periodicity_every % rolling_every == 0`, so every
                // periodicity sample reuses the rolling scalars just evaluated here.
                let periodicity_due = T::ENABLED
                    && samples_seen % (prospective.config.periodicity_every.get() as u64) == 0;
                let (threshold, lags) = (
                    prospective.config.rolling_threshold,
                    prospective.config.selected_lags,
                );
                let mut h = 0_usize;
                while h < HORIZONS {
                    let configured = prospective.config.horizons[h];
                    let horizon = view.suffix(configured);
                    // Evaluated in place: `prospective` is discarded on error.
                    if let Some(state) = prospective.rolling_cache[h].store(
                        crate::rolling::evaluate::empty_state::<S, NoRollingDistribution, LAGS>(
                            &lags,
                        ),
                        revision,
                        samples_seen,
                    ) {
                        const_try!(crate::rolling::evaluate::evaluate_into(
                            threshold,
                            &NoRollingDistribution,
                            &lags,
                            horizon.run(),
                            state,
                        ));
                        let scalars = state.scalars;
                        if periodicity_due {
                            let artifact =
                                const_try!(centered_artifact_from_scalars(scalars.as_ref()));
                            const_try!(T::refresh(
                                &mut prospective.periodicity_cache[h],
                                &horizon,
                                artifact,
                                revision,
                                samples_seen,
                                token,
                            ));
                        }
                    }
                    h += 1;
                }
            }

            let emits = samples_seen % (prospective.config.frame_every.get() as u64) == 0;
            if emits {
                prospective.frame_sequence =
                    const_try!(opt_overflow(prospective.frame_sequence.checked_add(1)));
            }
            write_at(&mut self.storage[channel_index], target, sample);
            self.channels[channel_index] = prospective;
            self.revision = bank_revision;
            if emits {
                Ok(Some(FeatureFrame {
                    bank: self,
                    channel: &self.channels[channel_index],
                    storage: &self.storage[channel_index],
                    channel_index,
                }))
            } else {
                Ok(None)
            }
        }

        /// Returns exact configured cadences and maximum work counts for one channel.
        pub c0nst fn channel_work_requirements(
            &self,
            channel_index: usize,
        ) -> Result<ChannelWorkRequirements<HORIZONS>, Error>
        where
            T: [c0nst] BankPeriodicity,
        {
            if channel_index >= CHANNELS {
                return Err(Error::InvalidConfiguration);
            }
            let channel = &self.channels[channel_index];
            let token = Internal::new();
            let empty_evaluation = EvaluationWork {
                samples: 0,
                scalar_reads: 0,
                distribution_reads: 0,
                lag_pair_products: 0,
                lag_pair_reads: 0,
                total_sample_reads: 0,
            };
            let mut rolling_evaluations = [empty_evaluation; HORIZONS];
            let mut periodicity_evaluations = [None; HORIZONS];
            // Strictly increasing horizons in `1..=256` have `HORIZONS <= 256` and sum `<= 32_896`.
            let mut rebuild_samples = 0_usize;
            let mut index = 0_usize;
            while index < HORIZONS {
                let configured = channel.config.horizons[index];
                rolling_evaluations[index] =
                    crate::rolling::evaluate::work_bounded::<S, NoRollingDistribution, LAGS>(
                        configured,
                        &channel.config.selected_lags,
                    );
                if let Some(mut work) = const_try!(T::work(configured, token)) {
                    work.artifact_reads = 0;
                    periodicity_evaluations[index] = Some(work);
                }
                rebuild_samples += configured;
                index += 1;
            }
            let rolling_additions = HORIZONS + 2;
            let dist_enabled = !matches!(D::KIND, DistributionKind::Disabled);
            Ok(ChannelWorkRequirements {
                frame_every: channel.config.frame_every,
                interval_every: channel.config.interval_every,
                rolling_every: channel.config.rolling_every,
                periodicity_every: channel.config.periodicity_every,
                distribution_classifications_per_update: if dist_enabled { 1 } else { 0 },
                distribution_additions_per_update: if dist_enabled { rolling_additions } else { 0 },
                maximum_distribution_removals_per_update: if dist_enabled { HORIZONS } else { 0 },
                quantile_additions_per_update: if Q::BUCKETS == 0 { 0 } else { rolling_additions },
                maximum_quantile_removals_per_update: if Q::BUCKETS == 0 { 0 } else { HORIZONS },
                rolling_evaluations,
                periodicity_evaluations,
                maximum_distribution_rebuild_samples: if dist_enabled { rebuild_samples } else { 0 },
                maximum_quantile_rebuild_samples: if Q::BUCKETS == 0 { 0 } else { rebuild_samples },
            })
        }

        /// Reconfigures one channel transactionally, rebuilding every rolling history and cache.
        pub c0nst fn reconfigure(
            &mut self,
            channel_index: usize,
            config: ChannelConfig<HORIZONS, LAGS, S>,
            active_policy: ActiveIntervalPolicy,
        ) -> Result<BankReconfiguration<D::Counter>, Error>
        where
            P: [c0nst] MergeableOnline<Sample = S>,
            D: [c0nst] Distribution<S>,
            D::Counter: [c0nst] CounterWord,
            Q: [c0nst] BankQuantiles,
            T: [c0nst] BankPeriodicity,
            S: [c0nst] BankWord,
            S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
            S::Sum: [c0nst] SumOps<S::SquareSum, S::Mean>,
            S::SquareSum: [c0nst] SquareSumOps,
        {
            if channel_index >= CHANNELS {
                return Err(Error::InvalidConfiguration);
            }
            const_try!(validate_config::<CAPACITY, HORIZONS, LAGS, D::Counter, S>(&config));
            let current = self.channels[channel_index];
            if config_matches(&current.config, &config) {
                return Ok(BankReconfiguration {
                    changed: false,
                    discarded_active_samples: D::Counter::ZERO,
                    channel_configuration_epoch: current.configuration_epoch,
                    bank_configuration_epoch: self.configuration_epoch,
                    bank_revision: self.revision,
                });
            }
            let interval_changed =
                current.config.interval_every.get() != config.interval_every.get();
            let active_samples = current.intervals.status().active_samples;
            if interval_changed
                && active_samples.to_u64() > 0
                && matches!(active_policy, ActiveIntervalPolicy::Preserve)
            {
                return Err(Error::InvalidConfiguration);
            }
            let token = Internal::new();
            let bank_revision = const_try!(opt_overflow(self.revision.checked_add(1)));
            let bank_epoch = const_try!(opt_overflow(self.configuration_epoch.checked_add(1)));
            let mut prospective = current;
            prospective.configuration_epoch =
                const_try!(opt_overflow(prospective.configuration_epoch.checked_add(1)));
            prospective.revision = const_try!(opt_overflow(prospective.revision.checked_add(1)));
            prospective.config = config;
            let discarded = if interval_changed && active_samples.to_u64() > 0 {
                prospective.intervals.reset_active();
                prospective.interval_distributions.active = self.distribution.empty_state(token);
                prospective.interval_quantiles.active = Q::empty(token);
                active_samples
            } else {
                D::Counter::ZERO
            };
            const_try!(self.rebuild_rolling(channel_index, &mut prospective));
            self.channels[channel_index] = prospective;
            self.revision = bank_revision;
            self.configuration_epoch = bank_epoch;
            Ok(BankReconfiguration {
                changed: true,
                discarded_active_samples: discarded,
                channel_configuration_epoch: prospective.configuration_epoch,
                bank_configuration_epoch: bank_epoch,
                bank_revision,
            })
        }

        /// Logically clears one channel while retaining its configuration and epochs.
        pub c0nst fn reset_channel(&mut self, channel_index: usize) -> Result<BankReset, Error>
        where
            P: [c0nst] MergeableOnline<Sample = S>,
            D: [c0nst] Distribution<S>,
            D::Counter: [c0nst] CounterWord,
            Q: [c0nst] BankQuantiles,
            T: [c0nst] BankPeriodicity,
            S: [c0nst] BankWord,
        {
            if channel_index >= CHANNELS {
                return Err(Error::InvalidConfiguration);
            }
            let channel = &self.channels[channel_index];
            let (samples_seen, current_revision, retained) =
                (channel.samples_seen, channel.revision, channel.retained);
            if samples_seen == 0 {
                return Ok(BankReset {
                    cleared_rolling_samples: 0,
                    changed: false,
                    channel_revision: current_revision,
                    bank_revision: self.revision,
                });
            }
            // Validate revisions before mutating so reset commits in place without copying.
            let bank_revision = const_try!(opt_overflow(self.revision.checked_add(1)));
            let revision = const_try!(opt_overflow(current_revision.checked_add(1)));
            let token = Internal::new();
            let empty_sketch = Q::empty(token);
            let empty_distribution = self.distribution.empty_state(token);
            let channel = &mut self.channels[channel_index];
            channel.cumulative_profile.reset();
            channel.intervals.reset();
            channel.cumulative_distribution = empty_distribution;
            channel.interval_distributions.reset(empty_distribution);
            channel.rolling_distributions = [empty_distribution; HORIZONS];
            channel.cumulative_quantile = empty_sketch;
            channel.interval_quantiles.reset(empty_sketch);
            channel.rolling_quantiles = [empty_sketch; HORIZONS];
            channel.rolling_cache = [Cached::empty(); HORIZONS];
            channel.periodicity_cache = [T::empty(token); HORIZONS];
            channel.retained = 0;
            channel.next_write = 0;
            channel.samples_seen = 0;
            channel.frame_sequence = 0;
            channel.revision = revision;
            self.revision = bank_revision;
            Ok(BankReset {
                cleared_rolling_samples: retained,
                changed: true,
                channel_revision: revision,
                bank_revision,
            })
        }

        c0nst fn rebuild_rolling(
            &self,
            channel_index: usize,
            channel: &mut ChannelState<P, D, CAPACITY, HORIZONS, INTERVALS, LAGS, Q, T, S>,
        ) -> Result<(), Error>
        where
            D: [c0nst] Distribution<S>,
            D::Counter: [c0nst] CounterWord,
            Q: [c0nst] BankQuantiles,
            T: [c0nst] BankPeriodicity,
            S: [c0nst] BankWord,
            S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
            S::Sum: [c0nst] SumOps<S::SquareSum, S::Mean>,
            S::SquareSum: [c0nst] SquareSumOps,
        {
            let token = Internal::new();
            channel.rolling_distributions = [self.distribution.empty_state(token); HORIZONS];
            channel.rolling_quantiles = [Q::empty(token); HORIZONS];
            if channel.retained == 0 {
                channel.rolling_cache = [Cached::empty(); HORIZONS];
                channel.periodicity_cache = [T::empty(token); HORIZONS];
                return Ok(());
            }
            let storage = &self.storage[channel_index];
            let view = RingView {
                storage,
                retained: channel.retained,
                next_write: channel.next_write,
            };
            let (threshold, lags) = (
                channel.config.rolling_threshold,
                channel.config.selected_lags,
            );
            let (revision, samples_seen) = (channel.revision, channel.samples_seen);
            let mut h = 0_usize;
            while h < HORIZONS {
                let configured = channel.config.horizons[h];
                let suffix = view.suffix(configured);
                let start = channel.retained - suffix.len;
                let mut logical = start;
                while logical < channel.retained {
                    let physical =
                        physical_index::<CAPACITY>(channel.retained, channel.next_write, logical);
                    if let (Some(sample), Some(class)) = (
                        slice_at(storage, physical),
                        slice_at(&channel.classifications, physical),
                    ) {
                        const_try!(self.distribution.add(
                            &mut channel.rolling_distributions[h],
                            class,
                            token,
                        ));
                        const_try!(Q::update(&mut channel.rolling_quantiles[h], sample, token));
                    }
                    logical += 1;
                }
                // Evaluated in place: caller discards `channel` on error.
                if let Some(state) = channel.rolling_cache[h].store(
                    crate::rolling::evaluate::empty_state::<S, NoRollingDistribution, LAGS>(&lags),
                    revision,
                    samples_seen,
                ) {
                    const_try!(crate::rolling::evaluate::evaluate_into(
                        threshold,
                        &NoRollingDistribution,
                        &lags,
                        suffix.run(),
                        state,
                    ));
                    let scalars = state.scalars;
                    if T::ENABLED {
                        let artifact =
                            const_try!(centered_artifact_from_scalars(scalars.as_ref()));
                        const_try!(T::refresh(
                            &mut channel.periodicity_cache[h],
                            &suffix,
                            artifact,
                            revision,
                            samples_seen,
                            token,
                        ));
                    }
                }
                h += 1;
            }
            Ok(())
        }
    }
}

/// Stable borrowed feature frame whose lifetime prevents concurrent bank mutation.
pub struct FeatureFrame<
    'frame,
    'storage,
    P: MergeableOnline,
    D: Distribution<S>,
    const CHANNELS: usize,
    const CAPACITY: usize,
    const HORIZONS: usize,
    const INTERVALS: usize,
    const LAGS: usize,
    Q: BankQuantiles,
    T: BankPeriodicity,
    S: BankWord,
> {
    bank:
        &'frame FeatureBank<'storage, P, D, CHANNELS, CAPACITY, HORIZONS, INTERVALS, LAGS, Q, T, S>,
    channel: &'frame ChannelState<P, D, CAPACITY, HORIZONS, INTERVALS, LAGS, Q, T, S>,
    storage: &'frame [S; CAPACITY],
    channel_index: usize,
}

impl<
    'frame,
    'storage,
    P: MergeableOnline,
    D: Distribution<S>,
    const CHANNELS: usize,
    const CAPACITY: usize,
    const HORIZONS: usize,
    const INTERVALS: usize,
    const LAGS: usize,
    Q: BankQuantiles,
    T: BankPeriodicity,
    S: BankWord,
> Copy
    for FeatureFrame<'frame, 'storage, P, D, CHANNELS, CAPACITY, HORIZONS, INTERVALS, LAGS, Q, T, S>
{
}

impl<
    'frame,
    'storage,
    P: MergeableOnline,
    D: Distribution<S>,
    const CHANNELS: usize,
    const CAPACITY: usize,
    const HORIZONS: usize,
    const INTERVALS: usize,
    const LAGS: usize,
    Q: BankQuantiles,
    T: BankPeriodicity,
    S: BankWord,
> Clone
    for FeatureFrame<'frame, 'storage, P, D, CHANNELS, CAPACITY, HORIZONS, INTERVALS, LAGS, Q, T, S>
{
    fn clone(&self) -> Self {
        *self
    }
}

const _: () = {
    type Frame<'a> = FeatureFrame<
        'a,
        'a,
        crate::online::OnlineProcessor<i16>,
        super::distribution::NoDistribution<u32>,
        1,
        8,
        1,
        1,
        0,
        super::quantile::NoQuantiles,
        super::periodicity::NoPeriodicity,
        i16,
    >;
    assert!(size_of::<Option<Frame<'_>>>() == size_of::<Frame<'_>>());
    assert!(size_of::<Result<Frame<'_>, Error>>() == size_of::<Frame<'_>>());
};

impl<
    'frame,
    'storage,
    P: MergeableOnline,
    D: Distribution<S>,
    const CHANNELS: usize,
    const CAPACITY: usize,
    const HORIZONS: usize,
    const INTERVALS: usize,
    const LAGS: usize,
    Q: BankQuantiles,
    T: BankPeriodicity,
    S: BankWord,
> FeatureFrame<'frame, 'storage, P, D, CHANNELS, CAPACITY, HORIZONS, INTERVALS, LAGS, Q, T, S>
{
    /// Returns the copied frame identity and provenance header.
    pub const fn header(&self) -> FeatureFrameHeader {
        let channel = self.channel;
        FeatureFrameHeader {
            schema_id: FEATURE_BANK_SCHEMA_ID,
            schema_version: FEATURE_BANK_SCHEMA_VERSION,
            bank_configuration_epoch: self.bank.configuration_epoch,
            channel_configuration_epoch: channel.configuration_epoch,
            channel_index: self.channel_index,
            channel_id: channel.config.channel_id,
            frame_sequence: channel.frame_sequence,
            samples_seen: channel.samples_seen,
            channel_revision: channel.revision,
            bank_revision: self.bank.revision,
            frame_every: channel.config.frame_every,
        }
    }

    /// Returns the copied channel status represented by this frame.
    pub const fn channel_status(&self) -> ChannelStatus {
        self.channel.status(self.channel_index)
    }

    /// Borrows the cumulative type-selected online profile.
    pub const fn cumulative_profile(&self) -> &'frame P {
        &self.channel.cumulative_profile
    }

    /// Borrows active and completed interval profiles.
    pub const fn intervals(&self) -> IntervalSnapshot<'frame, P, INTERVALS, D::Counter> {
        self.channel.intervals.snapshot()
    }

    /// Borrows cadence-controlled scalar and selected-lag results with freshness metadata.
    pub const fn rolling_scalars(
        &self,
        horizon: usize,
    ) -> Option<Fresh<BankRollingResult<'frame, LAGS, S>>> {
        let channel = self.channel;
        let Some((_, [cached, ..])) = channel.rolling_cache.split_at_checked(horizon) else {
            return None;
        };
        let Some(fresh) = cached.fresh_ref(channel.revision, channel.samples_seen) else {
            return None;
        };
        Some(Fresh {
            value: BankRollingResult {
                scalars: fresh.value.scalars,
                lags: &fresh.value.lags,
            },
            evaluated_at_revision: fresh.evaluated_at_revision,
            evaluated_at_samples: fresh.evaluated_at_samples,
            age_samples: fresh.age_samples,
        })
    }

    /// Returns the configured tail/outlier thresholds represented by this frame.
    pub const fn tail_outlier_thresholds(&self) -> TailOutlierThresholds<S> {
        self.channel.config.tail_outliers
    }

    /// Borrows the exact current raw suffix for one rolling horizon.
    pub const fn raw_horizon(
        &self,
        horizon: usize,
    ) -> Option<BankHorizonView<'frame, CAPACITY, S>> {
        let channel = self.channel;
        let Some((_, [configured, ..])) = channel.config.horizons.split_at_checked(horizon) else {
            return None;
        };
        Some(
            RingView {
                storage: self.storage,
                retained: channel.retained,
                next_write: channel.next_write,
            }
            .suffix(*configured),
        )
    }

    pub(crate) const fn raw_horizon_at(
        &self,
        horizon: IndexBelow<HORIZONS>,
    ) -> BankHorizonView<'frame, CAPACITY, S> {
        let channel = self.channel;
        let configured = *horizon.slot(&channel.config.horizons);
        RingView {
            storage: self.storage,
            retained: channel.retained,
            next_write: channel.next_write,
        }
        .suffix(configured)
    }

    pub(crate) const fn configured_horizon_at(&self, horizon: IndexBelow<HORIZONS>) -> usize {
        *horizon.slot(&self.channel.config.horizons)
    }
}

c0nst::c0nst! {
    impl<
        'frame,
        'storage,
        P: MergeableOnline,
        D: Distribution<S>,
        const CHANNELS: usize,
        const CAPACITY: usize,
        const HORIZONS: usize,
        const INTERVALS: usize,
        const LAGS: usize,
        Q: BankQuantiles,
        T: BankPeriodicity,
        S: BankWord,
    > FeatureFrame<'frame, 'storage, P, D, CHANNELS, CAPACITY, HORIZONS, INTERVALS, LAGS, Q, T, S>
    {
        /// Borrows the exact cumulative selected distribution.
        pub c0nst fn cumulative_distribution(&self) -> D::Snapshot<'frame>
        where
            D: [c0nst] Distribution<S>,
        {
            self.bank
                .distribution
                .snapshot(&self.channel.cumulative_distribution, Internal::new())
        }

        /// Borrows the active-interval selected distribution.
        pub c0nst fn active_interval_distribution(&self) -> D::Snapshot<'frame>
        where
            D: [c0nst] Distribution<S>,
        {
            self.bank
                .distribution
                .snapshot(&self.channel.interval_distributions.active, Internal::new())
        }

        /// Borrows a completed-interval distribution by age, where zero is newest.
        pub c0nst fn completed_interval_distribution(
            &self,
            age: usize,
        ) -> Option<D::Snapshot<'frame>>
        where
            D: [c0nst] Distribution<S>,
        {
            let Some(state) = self
                .channel
                .interval_distributions
                .newest(self.channel.intervals.ring_cursor(), age)
            else {
                return None;
            };
            Some(self.bank.distribution.snapshot(state, Internal::new()))
        }

        /// Borrows the always-current selected distribution for one rolling horizon.
        pub c0nst fn rolling_distribution(&self, horizon: usize) -> Option<D::Snapshot<'frame>>
        where
            D: [c0nst] Distribution<S>,
        {
            let Some((_, [state, ..])) = self.channel.rolling_distributions.split_at_checked(horizon)
            else {
                return None;
            };
            Some(self.bank.distribution.snapshot(state, Internal::new()))
        }

        /// Evaluates block-scaled periodicity on demand for one horizon under a magnitude envelope.
        pub c0nst fn evaluate_block_scaled_periodicity<
            const MIN_PERIOD: usize,
            const MAX_PERIOD: usize,
            const SIGNIFICAND_BITS: u32,
            R: [c0nst] BinaryShiftRounding,
        >(
            &self,
            horizon: usize,
            maximum_sample_magnitude: u32,
        ) -> Result<BlockPeriodicityEvaluation<SIGNIFICAND_BITS, R>, Error>
        where
            S: [c0nst] BankWord,
        {
            let Some(samples) = self.raw_horizon(horizon) else {
                return Err(Error::InvalidConfiguration);
            };
            evaluate_block_scaled::<MIN_PERIOD, MAX_PERIOD, SIGNIFICAND_BITS, R, S>(
                &samples,
                maximum_sample_magnitude,
            )
        }
    }
}

impl<
    'frame,
    'storage,
    P: MergeableOnline,
    D: Distribution<S>,
    const CHANNELS: usize,
    const CAPACITY: usize,
    const HORIZONS: usize,
    const INTERVALS: usize,
    const LAGS: usize,
    const BUCKETS: usize,
    T: BankPeriodicity,
    S: BankWord,
>
    FeatureFrame<
        'frame,
        'storage,
        P,
        D,
        CHANNELS,
        CAPACITY,
        HORIZONS,
        INTERVALS,
        LAGS,
        Quantiles<BUCKETS>,
        T,
        S,
    >
{
    /// Borrows the cumulative complete-domain quantile sketch.
    pub const fn cumulative_quantile(
        &self,
    ) -> QuantileSketchSnapshot<'frame, BUCKETS, D::Counter, S> {
        self.channel.cumulative_quantile.snapshot()
    }

    /// Borrows the active-interval quantile sketch.
    pub const fn active_interval_quantile(
        &self,
    ) -> QuantileSketchSnapshot<'frame, BUCKETS, D::Counter, S> {
        self.channel.interval_quantiles.active.snapshot()
    }

    /// Borrows one completed-interval quantile sketch by age, where zero is newest.
    pub const fn completed_interval_quantile(
        &self,
        age: usize,
    ) -> Option<QuantileSketchSnapshot<'frame, BUCKETS, D::Counter, S>> {
        let Some(sketch) = self
            .channel
            .interval_quantiles
            .newest(self.channel.intervals.ring_cursor(), age)
        else {
            return None;
        };
        Some(sketch.snapshot())
    }

    /// Borrows the always-current quantile sketch for one rolling horizon.
    pub const fn rolling_quantile(
        &self,
        horizon: usize,
    ) -> Option<QuantileSketchSnapshot<'frame, BUCKETS, D::Counter, S>> {
        let Some((_, [sketch, ..])) = self.channel.rolling_quantiles.split_at_checked(horizon)
        else {
            return None;
        };
        Some(sketch.snapshot())
    }
}

impl<
    'frame,
    'storage,
    P: MergeableOnline,
    D: Distribution<S>,
    const CHANNELS: usize,
    const CAPACITY: usize,
    const HORIZONS: usize,
    const INTERVALS: usize,
    const LAGS: usize,
    Q: BankQuantiles,
    const MIN_PERIOD: usize,
    const MAX_PERIOD: usize,
    S: BankWord,
>
    FeatureFrame<
        'frame,
        'storage,
        P,
        D,
        CHANNELS,
        CAPACITY,
        HORIZONS,
        INTERVALS,
        LAGS,
        Q,
        Periodicity<MIN_PERIOD, MAX_PERIOD>,
        S,
    >
{
    /// Returns cadence-controlled periodicity with freshness metadata.
    pub const fn periodicity(&self, horizon: usize) -> Option<Fresh<PeriodicityResult>> {
        let channel = self.channel;
        let Some((_, [cached, ..])) = channel.periodicity_cache.split_at_checked(horizon) else {
            return None;
        };
        cached.fresh(channel.revision, channel.samples_seen)
    }
}

/// Chronological borrowed exact suffix of one bank channel ring of `S` samples.
#[derive(Clone, Copy, Debug)]
pub struct BankHorizonView<'a, const CAPACITY: usize, S> {
    storage: &'a [S; CAPACITY],
    retained: usize,
    next_write: usize,
    start: usize,
    len: usize,
}

impl<'a, const CAPACITY: usize, S: Copy> BankHorizonView<'a, CAPACITY, S> {
    const fn run(&self) -> SampleRun<'a, S> {
        let oldest = if self.retained == CAPACITY {
            self.next_write
        } else {
            0
        };
        SampleRun::from_proven_ring(self.storage, oldest, self.start, self.len, None)
    }
}

struct RingView<'a, const CAPACITY: usize, S> {
    storage: &'a [S; CAPACITY],
    retained: usize,
    next_write: usize,
}

impl<'a, const CAPACITY: usize, S> RingView<'a, CAPACITY, S> {
    const fn suffix(&self, configured: usize) -> BankHorizonView<'a, CAPACITY, S> {
        let len = if self.retained < configured {
            self.retained
        } else {
            configured
        };
        BankHorizonView {
            storage: self.storage,
            retained: self.retained,
            next_write: self.next_write,
            start: self.retained - len,
            len,
        }
    }
}

struct ProspectiveRingView<'a, const CAPACITY: usize, S> {
    storage: &'a [S; CAPACITY],
    target: usize,
    incoming: S,
    retained: usize,
    next_write: usize,
}

impl<'a, const CAPACITY: usize, S> ProspectiveRingView<'a, CAPACITY, S> {
    const fn suffix(&self, configured: usize) -> ProspectiveSuffix<'_, 'a, CAPACITY, S> {
        let len = if self.retained < configured {
            self.retained
        } else {
            configured
        };
        ProspectiveSuffix {
            source: self,
            start: self.retained - len,
            len,
        }
    }
}

struct ProspectiveSuffix<'view, 'storage, const CAPACITY: usize, S> {
    source: &'view ProspectiveRingView<'storage, CAPACITY, S>,
    start: usize,
    len: usize,
}

impl<'storage, const CAPACITY: usize, S: Copy> ProspectiveSuffix<'_, 'storage, CAPACITY, S> {
    const fn run(&self) -> SampleRun<'storage, S> {
        let source = self.source;
        // Every update retains at least the incoming sample and every horizon >= 1, so `len >= 1`.
        let older = self.len - 1;
        let oldest = if source.retained == CAPACITY {
            source.next_write
        } else {
            0
        };
        SampleRun::from_proven_ring(
            source.storage,
            oldest,
            self.start,
            older,
            Some(source.incoming),
        )
    }
}

c0nst::c0nst! {
    c0nst impl<const CAPACITY: usize, S: Copy> SampleView<S> for BankHorizonView<'_, CAPACITY, S> {
        fn len(&self) -> usize {
            self.len
        }

        fn sample(&self, index: usize) -> Option<S> {
            if index >= self.len {
                return None;
            }
            let physical =
                physical_index::<CAPACITY>(self.retained, self.next_write, self.start + index);
            slice_at(self.storage, physical)
        }
    }

    c0nst impl<const CAPACITY: usize, S: Copy> SampleView<S>
        for ProspectiveSuffix<'_, '_, CAPACITY, S>
    {
        fn len(&self) -> usize {
            self.len
        }

        fn sample(&self, index: usize) -> Option<S> {
            if index >= self.len {
                return None;
            }
            let physical = physical_index::<CAPACITY>(
                self.source.retained,
                self.source.next_write,
                self.start + index,
            );
            if physical == self.source.target {
                Some(self.source.incoming)
            } else {
                slice_at(self.source.storage, physical)
            }
        }
    }

    c0nst fn centered_artifact_from_scalars<S: [c0nst] WindowWord>(
        scalars: Option<&RollingScalars<S>>,
    ) -> Result<CenteredArtifact, Error>
    where
        S::Sum: [c0nst] SumOps<S::SquareSum, S::Mean>,
        S::SquareSum: [c0nst] SquareSumOps,
    {
        let Some(scalars) = scalars else {
            return Err(Error::InvalidConfiguration);
        };
        let sum = scalars.sum.to_i128();
        let sum_of_squares = scalars.sum_of_squares.to_u128();
        if sum > i64::MAX as i128 || sum_of_squares > u64::MAX as u128 {
            return Err(Error::Overflow);
        }
        CenteredArtifact::from_scalar_sums(scalars.samples, sum as i64, sum_of_squares as u64)
    }

    c0nst fn validate_config<
        const CAPACITY: usize,
        const HORIZONS: usize,
        const LAGS: usize,
        C: [c0nst] CounterWord,
        S,
    >(
        config: &ChannelConfig<HORIZONS, LAGS, S>,
    ) -> Result<(), Error> {
        if config.periodicity_every.get() % config.rolling_every.get() != 0
            || C::from_u64(config.interval_every.get() as u64).is_none()
        {
            return Err(Error::InvalidConfiguration);
        }
        let mut previous = 0_usize;
        let mut h = 0_usize;
        while h < HORIZONS {
            let horizon = config.horizons[h];
            if horizon > CAPACITY || horizon <= previous {
                return Err(Error::InvalidConfiguration);
            }
            previous = horizon;
            h += 1;
        }
        let mut previous_lag = 0_u8;
        let mut l = 0_usize;
        while l < LAGS {
            let lag = config.selected_lags[l];
            if (l > 0 && lag <= previous_lag) || (lag as usize) >= CAPACITY {
                return Err(Error::InvalidConfiguration);
            }
            previous_lag = lag;
            l += 1;
        }
        Ok(())
    }

    c0nst fn config_matches<const HORIZONS: usize, const LAGS: usize, S: [c0nst] BankWord>(
        left: &ChannelConfig<HORIZONS, LAGS, S>,
        right: &ChannelConfig<HORIZONS, LAGS, S>,
    ) -> bool {
        if left.channel_id != right.channel_id
            || left.frame_every.get() != right.frame_every.get()
            || left.interval_every.get() != right.interval_every.get()
            || left.rolling_every.get() != right.rolling_every.get()
            || left.periodicity_every.get() != right.periodicity_every.get()
            || left.rolling_threshold.to_i64() != right.rolling_threshold.to_i64()
            || left.tail_outliers.lower_outlier().to_i64()
                != right.tail_outliers.lower_outlier().to_i64()
            || left.tail_outliers.lower_tail().to_i64() != right.tail_outliers.lower_tail().to_i64()
            || left.tail_outliers.upper_tail().to_i64() != right.tail_outliers.upper_tail().to_i64()
            || left.tail_outliers.upper_outlier().to_i64()
                != right.tail_outliers.upper_outlier().to_i64()
        {
            return false;
        }
        let mut h = 0_usize;
        while h < HORIZONS {
            if left.horizons[h] != right.horizons[h] {
                return false;
            }
            h += 1;
        }
        let mut l = 0_usize;
        while l < LAGS {
            if left.selected_lags[l] != right.selected_lags[l] {
                return false;
            }
            l += 1;
        }
        true
    }
}

#[inline(always)]
const fn opt_overflow<T: Copy>(value: Option<T>) -> Result<T, Error> {
    match value {
        Some(value) => Ok(value),
        None => Err(Error::Overflow),
    }
}

#[inline(always)]
const fn slice_at<T: Copy>(slice: &[T], index: usize) -> Option<T> {
    match slice.split_at_checked(index) {
        Some((_, [value, ..])) => Some(*value),
        _ => None,
    }
}

#[inline(always)]
const fn write_at<T: Copy>(slice: &mut [T], index: usize, value: T) {
    if let Some((_, [slot, ..])) = slice.split_at_mut_checked(index) {
        *slot = value;
    }
}

// Preconditions maintained by `FeatureBank`: `retained <= CAPACITY`, `next_write < CAPACITY`,
// and `logical < retained`.
#[inline(always)]
const fn physical_index<const CAPACITY: usize>(
    retained: usize,
    next_write: usize,
    logical: usize,
) -> usize {
    let oldest = if retained == CAPACITY { next_write } else { 0 };
    let until_wrap = CAPACITY - oldest;
    if logical >= until_wrap {
        logical - until_wrap
    } else {
        oldest + logical
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;
    use crate::arithmetic::UnsignedRatio;
    use crate::distribution::{BucketView, Quantile};
    use crate::feature_bank::derived::tail_outlier_counts;
    use crate::feature_bank::distribution::{
        LinearHistogram, NoDistribution, PowerOfTwoHistogram, SparseHistogram,
    };
    use crate::feature_bank::periodicity::{self, NoPeriodicity};
    use crate::feature_bank::quantile::NoQuantiles;
    use crate::histogram::HistogramBounds;
    use crate::online::OnlineBuilder;
    use crate::personality::NearestTiesAway;
    use crate::policy::Checked;
    use crate::profiles::{CoreMergeProfile, core_merge_profile};
    use crate::rolling::{RollingCrossings, RollingDifferences, RollingExtrema, RollingRuns};

    fn clone_value<T: Clone>(value: T) -> T {
        value.clone()
    }

    type Profile<S> = CoreMergeProfile<Checked, S>;
    type StandardBank<'a> = FeatureBank<
        'a,
        Profile<i16>,
        PowerOfTwoHistogram<8, u32, i16>,
        2,
        16,
        3,
        3,
        2,
        Quantiles<16>,
        Periodicity<2, 7>,
        i16,
    >;

    fn standard_config(
        channel_id: u32,
        frame_every: u32,
        interval_every: u32,
    ) -> ChannelConfig<3, 2, i16> {
        ChannelConfig {
            channel_id,
            horizons: [4, 8, 16],
            frame_every: NonZeroU32::new(frame_every).unwrap(),
            interval_every: NonZeroU32::new(interval_every).unwrap(),
            rolling_every: const { NonZeroU32::new(2).unwrap() },
            periodicity_every: const { NonZeroU32::new(4).unwrap() },
            rolling_threshold: 0,
            selected_lags: [1, 3],
            tail_outliers: TailOutlierThresholds::new(-2_000, -500, 500, 2_000).unwrap(),
        }
    }

    fn assert_bucket_oracle<C: CounterWord, S: BankWord>(
        view: &impl BucketView<C, S>,
        samples: &[S],
    ) {
        assert_eq!(view.samples().to_u64(), samples.len() as u64);
        let mut total = 0_u64;
        for i in 0..view.bucket_slots() {
            if let Some(b) = view.bucket(i) {
                let expected = samples
                    .iter()
                    .filter(|&&s| {
                        b.values.lower().to_i64() <= s.to_i64()
                            && s.to_i64() <= b.values.upper().to_i64()
                    })
                    .count() as u64;
                assert_eq!(b.count.to_u64(), expected);
                total += b.count.to_u64();
            }
        }
        assert_eq!(total, samples.len() as u64);
    }

    #[test]
    fn two_channels_histories_cadences_and_frames_match_independent_oracles() {
        let mut storage = [[0_i16; 16]; 2];
        let mut bank = StandardBank::new(
            &mut storage,
            [core_merge_profile(), core_merge_profile()],
            PowerOfTwoHistogram::<8, u32, i16>::new(),
            [standard_config(101, 1, 5), standard_config(202, 5, 7)],
        )
        .unwrap();

        let req = bank.requirements();
        assert_eq!(req.channels, 2);
        assert_eq!(req.capacity_per_channel, 16);
        assert_eq!(req.horizons_per_channel, 3);
        assert_eq!(req.intervals_per_channel, 3);
        assert_eq!(req.raw_ring_bytes, size_of::<[[i16; 16]; 2]>());
        assert_eq!(req.quantile_buckets, 16);

        let work = bank.channel_work_requirements(0).unwrap();
        assert_eq!(work.distribution_classifications_per_update, 1);
        assert_eq!(work.distribution_additions_per_update, 5);
        assert_eq!(work.maximum_distribution_removals_per_update, 3);
        assert_eq!(work.quantile_additions_per_update, 5);
        assert_eq!(work.maximum_quantile_removals_per_update, 3);
        assert_eq!(work.maximum_distribution_rebuild_samples, 28);
        assert_eq!(work.maximum_quantile_rebuild_samples, 28);
        assert_eq!(work.rolling_evaluations[2].samples, 16);
        let expected_pw = periodicity::work::<2, 7>(16).unwrap();
        let actual_pw = work.periodicity_evaluations[2].unwrap();
        assert_eq!(actual_pw.artifact_reads, 0);
        assert_eq!(actual_pw.lag_pair_products, expected_pw.lag_pair_products);
        assert_eq!(actual_pw.lag_pair_reads, expected_pw.lag_pair_reads);
        assert_eq!(
            actual_pw.maximum_harmonic_pair_products,
            expected_pw.maximum_harmonic_pair_products
        );
        assert_eq!(
            bank.channel_work_requirements(2),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(bank.channel_status(2), None);

        let mut cumulative = [std::vec::Vec::new(), std::vec::Vec::new()];
        let mut rings = [VecDeque::new(), VecDeque::new()];
        let mut active = [std::vec::Vec::new(), std::vec::Vec::new()];
        let mut completed: [VecDeque<std::vec::Vec<i16>>; 2] = [VecDeque::new(), VecDeque::new()];
        let mut expected_bank_rev = 0_u64;

        for step in 0_i32..140 {
            let ch = (step as usize * 5 + 1) % 2;
            let sample = (((step * 7_919 + ch as i32 * 997) & 0xffff) - 32_768) as i16;
            cumulative[ch].push(sample);
            if rings[ch].len() == 16 {
                rings[ch].pop_front();
            }
            rings[ch].push_back(sample);
            active[ch].push(sample);
            let interval_every = if ch == 0 { 5 } else { 7 };
            if active[ch].len() == interval_every {
                if completed[ch].len() == 3 {
                    completed[ch].pop_front();
                }
                completed[ch].push_back(core::mem::take(&mut active[ch]));
            }
            expected_bank_rev += 1;

            let frame = bank.update(ch, sample).unwrap();
            let count = cumulative[ch].len();
            let frame_every = if ch == 0 { 1 } else { 5 };
            assert_eq!(frame.is_some(), count % frame_every == 0);
            let mut captured_status = None;
            if let Some(frame) = frame {
                let cloned = clone_value(frame);
                let header = cloned.header();
                let frame_status = cloned.channel_status();
                assert_eq!(header.schema_id, FEATURE_BANK_SCHEMA_ID);
                assert_eq!(header.schema_version, FEATURE_BANK_SCHEMA_VERSION);
                assert_eq!(header.channel_index, ch);
                assert_eq!(header.channel_id, if ch == 0 { 101 } else { 202 });
                assert_eq!(header.samples_seen, count as u64);
                assert_eq!(header.bank_revision, expected_bank_rev);
                assert_eq!(frame_status.channel_index, ch);
                assert_eq!(frame_status.channel_id, header.channel_id);
                assert_eq!(frame_status.samples_seen, header.samples_seen);
                assert_eq!(frame_status.revision, header.channel_revision);
                captured_status = Some(frame_status);

                assert_bucket_oracle(&frame.cumulative_distribution(), &cumulative[ch]);
                assert_bucket_oracle(&frame.active_interval_distribution(), &active[ch]);
                assert_bucket_oracle(&frame.cumulative_quantile(), &cumulative[ch]);
                assert_bucket_oracle(&frame.active_interval_quantile(), &active[ch]);
                assert_eq!(frame.completed_interval_distribution(3), None);
                assert_eq!(frame.completed_interval_quantile(3), None);
                assert_eq!(frame.rolling_distribution(3), None);
                assert_eq!(frame.rolling_quantile(3), None);
                assert_eq!(frame.rolling_scalars(3), None);
                assert!(frame.raw_horizon(3).is_none());
                assert_eq!(frame.periodicity(3), None);
                assert_eq!(
                    frame.evaluate_block_scaled_periodicity::<2, 7, 12, NearestTiesAway>(3, 32_768),
                    Err(Error::InvalidConfiguration)
                );

                let intervals = frame.intervals();
                if active[ch].is_empty() {
                    assert_eq!(intervals.active().snapshot().extrema, None);
                } else {
                    let act_ext = intervals.active().snapshot().extrema.unwrap();
                    assert_eq!(act_ext.minimum, *active[ch].iter().min().unwrap());
                    assert_eq!(act_ext.maximum, *active[ch].iter().max().unwrap());
                }
                for (age, interval) in completed[ch].iter().rev().enumerate() {
                    let cmp_ext = intervals
                        .completed_newest(age)
                        .unwrap()
                        .snapshot()
                        .extrema
                        .unwrap();
                    assert_eq!(cmp_ext.minimum, *interval.iter().min().unwrap());
                    assert_eq!(cmp_ext.maximum, *interval.iter().max().unwrap());
                    assert_bucket_oracle(
                        &frame.completed_interval_distribution(age).unwrap(),
                        interval,
                    );
                    assert_bucket_oracle(
                        &frame.completed_interval_quantile(age).unwrap(),
                        interval,
                    );
                }
                assert_eq!(intervals.status().completed_intervals, completed[ch].len());

                let extrema = frame.cumulative_profile().snapshot().extrema.unwrap();
                assert_eq!(extrema.minimum, *cumulative[ch].iter().min().unwrap());
                assert_eq!(extrema.maximum, *cumulative[ch].iter().max().unwrap());

                for (h_idx, horizon) in [4_usize, 8, 16].into_iter().enumerate() {
                    let skip = rings[ch].len().saturating_sub(horizon);
                    let expected: std::vec::Vec<i16> =
                        rings[ch].iter().skip(skip).copied().collect();
                    let raw = frame.raw_horizon(h_idx).unwrap();
                    let actual: std::vec::Vec<i16> =
                        (0..raw.len()).map(|i| raw.sample(i).unwrap()).collect();
                    assert_eq!(actual, expected);
                    assert_eq!(raw.sample(raw.len()), None);
                    assert_bucket_oracle(&frame.rolling_distribution(h_idx).unwrap(), &expected);
                    assert_bucket_oracle(&frame.rolling_quantile(h_idx).unwrap(), &expected);

                    let tails = tail_outlier_counts(
                        &frame.rolling_distribution(h_idx).unwrap(),
                        frame.tail_outlier_thresholds(),
                    )
                    .unwrap();
                    let exact_lt = expected.iter().filter(|&&v| v <= -500).count() as u32;
                    assert!(
                        tails.lower_tail.minimum <= exact_lt
                            && exact_lt <= tails.lower_tail.maximum
                    );

                    if count < 2 {
                        assert_eq!(frame.rolling_scalars(h_idx), None);
                    } else {
                        let rolling = frame.rolling_scalars(h_idx).unwrap();
                        assert_eq!(rolling.age_samples, (count % 2) as u64);
                        let eval_len = horizon.min(count - count % 2);
                        let sc = rolling.value.scalars.unwrap();
                        assert_eq!(sc.samples.get(), eval_len as u32);
                        if rolling.age_samples == 0 {
                            let mut oracle_state = crate::rolling::evaluate::empty_state::<
                                i16,
                                NoRollingDistribution,
                                2,
                            >(&[1, 3]);
                            crate::rolling::evaluate::evaluate_into(
                                0_i16,
                                &NoRollingDistribution,
                                &[1, 3],
                                SampleRun::from_slice(&expected),
                                &mut oracle_state,
                            )
                            .unwrap();
                            assert_eq!(rolling.value.scalars, oracle_state.scalars);
                            assert_eq!(rolling.value.lags, &oracle_state.lags);
                        }
                    }
                    if count < 4 {
                        assert_eq!(frame.periodicity(h_idx), None);
                    } else {
                        let per = frame.periodicity(h_idx).unwrap();
                        assert_eq!(per.age_samples, (count % 4) as u64);
                        if per.age_samples == 0 {
                            let expected_per =
                                periodicity::evaluate::<2, 7, i16>(expected.as_slice()).unwrap();
                            assert_eq!(per.value, expected_per);
                        }
                        let block = frame
                            .evaluate_block_scaled_periodicity::<2, 7, 12, NearestTiesAway>(
                                h_idx, 32_768,
                            )
                            .unwrap();
                        let expected_block =
                            evaluate_block_scaled::<2, 7, 12, NearestTiesAway, i16>(
                                expected.as_slice(),
                                32_768,
                            )
                            .unwrap();
                        assert_eq!(block, expected_block);
                    }
                }
            }
            if let Some(frame_status) = captured_status {
                assert_eq!(bank.channel_status(ch), Some(frame_status));
            }
        }
        assert_eq!(bank.revision(), expected_bank_rev);
    }

    #[test]
    fn reconfigure_reset_and_transactional_rollbacks_hold_across_configs_and_policies() {
        // `FeatureBank::new` resets caller profiles that already hold samples.
        let mut dirty = core_merge_profile();
        dirty.update(123).unwrap();
        let mut storage = [[0_i16; 16]; 2];
        let mut bank = StandardBank::new(
            &mut storage,
            [dirty, core_merge_profile()],
            PowerOfTwoHistogram::<8, u32, i16>::new(),
            [standard_config(1, 1, 5), standard_config(2, 1, 5)],
        )
        .unwrap();

        // Empty-channel `reconfigure` leaves caches empty, matching a fresh bank and `reset_channel`.
        let mut empty_changed = standard_config(1, 1, 5);
        empty_changed.selected_lags = [2, 4];
        let empty_reconf = bank
            .reconfigure(0, empty_changed, ActiveIntervalPolicy::Preserve)
            .unwrap();
        assert!(empty_reconf.changed);
        assert_eq!(empty_reconf.discarded_active_samples, 0);
        assert_eq!(bank.configuration_epoch(), 1);
        assert!(!bank.reset_channel(0).unwrap().changed);
        // No-op reconfigure keeps epochs and revision unchanged.
        let noop = bank
            .reconfigure(0, empty_changed, ActiveIntervalPolicy::Preserve)
            .unwrap();
        assert!(!noop.changed);
        assert_eq!(noop.bank_revision, bank.revision());

        // Single-field `config_matches` sensitivity across every `ChannelConfig` field.
        let base_cfg = empty_changed;
        let single_field_variants = [
            {
                let mut c = base_cfg;
                c.channel_id = 77;
                c
            },
            {
                let mut c = base_cfg;
                c.horizons = [3, 8, 16];
                c
            },
            {
                let mut c = base_cfg;
                c.frame_every = const { NonZeroU32::new(2).unwrap() };
                c
            },
            {
                let mut c = base_cfg;
                c.interval_every = const { NonZeroU32::new(6).unwrap() };
                c
            },
            {
                let mut c = base_cfg;
                c.rolling_every = const { NonZeroU32::new(4).unwrap() };
                c
            },
            {
                let mut c = base_cfg;
                c.periodicity_every = const { NonZeroU32::new(8).unwrap() };
                c
            },
            {
                let mut c = base_cfg;
                c.rolling_threshold = 9;
                c
            },
            {
                let mut c = base_cfg;
                c.selected_lags = [1, 4];
                c
            },
            {
                let mut c = base_cfg;
                c.tail_outliers = TailOutlierThresholds::new(-2_001, -500, 500, 2_000).unwrap();
                c
            },
            {
                let mut c = base_cfg;
                c.tail_outliers = TailOutlierThresholds::new(-2_000, -499, 500, 2_000).unwrap();
                c
            },
            {
                let mut c = base_cfg;
                c.tail_outliers = TailOutlierThresholds::new(-2_000, -500, 501, 2_000).unwrap();
                c
            },
            {
                let mut c = base_cfg;
                c.tail_outliers = TailOutlierThresholds::new(-2_000, -500, 500, 2_001).unwrap();
                c
            },
        ];
        for variant in single_field_variants {
            assert!(!config_matches(&base_cfg, &variant));
        }

        // First non-cadence update after empty reconfigure matches a fresh bank with `empty_changed`.
        let mut oracle = VecDeque::new();
        {
            let f0 = bank.update(0, 0).unwrap().unwrap();
            assert_eq!(
                f0.cumulative_profile().snapshot().extrema.unwrap().minimum,
                0
            );
            assert_eq!(
                f0.cumulative_profile().snapshot().extrema.unwrap().maximum,
                0
            );
            assert_eq!(f0.intervals().status().active_samples, 1);
            assert_eq!(f0.rolling_scalars(0), None);
            assert_eq!(f0.periodicity(0), None);
        }
        oracle.push_back(0);
        for sample in 1_i16..13 {
            oracle.push_back(sample);
            let _ = bank.update(0, sample).unwrap();
        }
        let before = bank.channel_status(0).unwrap();
        let mut invalid_cfg = empty_changed;
        invalid_cfg.horizons = [0, 8, 16];
        assert_eq!(
            bank.reconfigure(0, invalid_cfg, ActiveIntervalPolicy::Reset),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(bank.channel_status(0).unwrap(), before);

        let mut changed = standard_config(9, 1, 6);
        changed.horizons = [3, 7, 12];
        assert_eq!(
            bank.reconfigure(0, changed, ActiveIntervalPolicy::Preserve),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(bank.channel_status(0).unwrap(), before);

        let reconf = bank
            .reconfigure(0, changed, ActiveIntervalPolicy::Reset)
            .unwrap();
        assert!(reconf.changed);
        assert_eq!(reconf.discarded_active_samples, 3);
        assert_eq!(reconf.channel_configuration_epoch, 2);
        assert_eq!(reconf.bank_configuration_epoch, 2);

        let frame = bank.update(0, 13).unwrap().unwrap();
        oracle.push_back(13);
        assert_eq!(frame.intervals().status().active_samples, 1);
        assert_eq!(frame.intervals().status().completed_intervals, 2);
        assert_eq!(frame.active_interval_distribution().samples(), 1);
        assert_eq!(frame.active_interval_quantile().samples(), 1);
        assert_eq!(frame.cumulative_distribution().samples(), 14);
        for (idx, horizon) in [3_usize, 7, 12].into_iter().enumerate() {
            let skip = oracle.len().saturating_sub(horizon);
            let expected: std::vec::Vec<i16> = oracle.iter().skip(skip).copied().collect();
            assert_bucket_oracle(&frame.rolling_distribution(idx).unwrap(), &expected);
        }
        assert_eq!(frame.header().channel_id, 9);
        assert_eq!(frame.header().channel_configuration_epoch, 2);

        // Logical reset is idempotent and leaves channel identical to a fresh channel.
        let mut fresh_storage = [[0_i16; 16]; 2];
        let mut fresh = StandardBank::new(
            &mut fresh_storage,
            [core_merge_profile(), core_merge_profile()],
            PowerOfTwoHistogram::<8, u32, i16>::new(),
            [changed, standard_config(2, 1, 5)],
        )
        .unwrap();
        let epoch_before = bank.configuration_epoch();
        let rst = bank.reset_channel(0).unwrap();
        assert!(rst.changed);
        assert_eq!(rst.cleared_rolling_samples, 14);
        assert_eq!(bank.configuration_epoch(), epoch_before);
        let rev_after_reset = bank.revision();
        assert!(!bank.reset_channel(0).unwrap().changed);
        assert_eq!(bank.revision(), rev_after_reset);

        for i in 0_i16..20 {
            let s = (i * 37) % 23 - 11;
            let a = bank.update(0, s).unwrap().unwrap();
            let b = fresh.update(0, s).unwrap().unwrap();
            assert_eq!(a.header().samples_seen, b.header().samples_seen);
            assert_eq!(a.cumulative_profile(), b.cumulative_profile());
            assert_eq!(a.cumulative_distribution(), b.cumulative_distribution());
            assert_eq!(a.cumulative_quantile(), b.cumulative_quantile());
            assert_eq!(a.rolling_distribution(0), b.rolling_distribution(0));
            assert_eq!(
                a.rolling_scalars(0).map(|f| (f.value, f.age_samples)),
                b.rolling_scalars(0).map(|f| (f.value, f.age_samples))
            );
            assert_eq!(
                a.periodicity(0).map(|f| (f.value, f.age_samples)),
                b.periodicity(0).map(|f| (f.value, f.age_samples))
            );
        }

        // Reconfigure on a wrapped ring (`retained == CAPACITY`, `next_write != 0`) while keeping
        // `interval_every` fixed: `Preserve` succeeds and immediately rebuilds rolling + periodicity
        // caches (observed at sample 21 with `age_samples == 1` before the next cadence tick).
        let mut wrapped_oracle = VecDeque::new();
        for i in 0_i16..20 {
            if wrapped_oracle.len() == 16 {
                wrapped_oracle.pop_front();
            }
            wrapped_oracle.push_back((i * 37) % 23 - 11);
        }
        let pre_sample21 = wrapped_oracle.clone();
        let mut wrapped_cfg = changed;
        wrapped_cfg.horizons = [2, 6, 14];
        wrapped_cfg.rolling_every = const { NonZeroU32::new(4).unwrap() };
        wrapped_cfg.periodicity_every = const { NonZeroU32::new(4).unwrap() };
        let wrapped_reconf = bank
            .reconfigure(0, wrapped_cfg, ActiveIntervalPolicy::Preserve)
            .unwrap();
        assert!(wrapped_reconf.changed);
        assert_eq!(wrapped_reconf.discarded_active_samples, 0);
        // Push 4 more samples to hit an exact interval boundary (`20 + 4 = 24 = 4 * 6`), verifying
        // sample 21 exposes the freshly rebuilt caches (`age_samples == 1`) from reconfigure time.
        for i in 20_i16..24 {
            let s = (i * 37) % 23 - 11;
            wrapped_oracle.pop_front();
            wrapped_oracle.push_back(s);
            let f = bank.update(0, s).unwrap().unwrap();
            for (idx, horizon) in [2_usize, 6, 14].into_iter().enumerate() {
                let skip = wrapped_oracle.len() - horizon;
                let expected: std::vec::Vec<i16> =
                    wrapped_oracle.iter().skip(skip).copied().collect();
                assert_bucket_oracle(&f.rolling_distribution(idx).unwrap(), &expected);
                assert_bucket_oracle(&f.rolling_quantile(idx).unwrap(), &expected);
                if i == 20 {
                    let rebuilt_slice: std::vec::Vec<i16> = pre_sample21
                        .iter()
                        .skip(pre_sample21.len() - horizon)
                        .copied()
                        .collect();
                    let r = f.rolling_scalars(idx).unwrap();
                    assert_eq!(r.age_samples, 1);
                    let expected_sum: i64 = rebuilt_slice.iter().map(|&v| v as i64).sum();
                    assert_eq!(r.value.scalars.unwrap().sum, expected_sum);
                    let p = f.periodicity(idx).unwrap();
                    assert_eq!(p.age_samples, 1);
                    assert_eq!(
                        p.value,
                        periodicity::evaluate::<2, 7, i16>(rebuilt_slice.as_slice()).unwrap()
                    );
                }
            }
        }
        let mut boundary_cfg = wrapped_cfg;
        boundary_cfg.interval_every = const { NonZeroU32::new(4).unwrap() };
        let boundary_reconf = bank
            .reconfigure(0, boundary_cfg, ActiveIntervalPolicy::Preserve)
            .unwrap();
        assert!(boundary_reconf.changed);
        assert_eq!(boundary_reconf.discarded_active_samples, 0);

        // Revision, sample-counter, frame-sequence, and epoch overflow guards preserve full state.
        let mut ovf_store = [[0_i16; 16]; 2];
        let mut ovf_bank = StandardBank::new(
            &mut ovf_store,
            [core_merge_profile(), core_merge_profile()],
            PowerOfTwoHistogram::<8, u32, i16>::new(),
            [standard_config(1, 1, 5), standard_config(2, 1, 5)],
        )
        .unwrap();
        let _ = ovf_bank.update(0, 7).unwrap();
        let mut diff_cfg = standard_config(1, 1, 5);
        diff_cfg.rolling_threshold = 5;

        ovf_bank.revision = u64::MAX;
        let snap_st = ovf_bank.channel_status(0).unwrap();
        let snap_raw = *ovf_bank.storage;
        assert_eq!(ovf_bank.update(0, 1).map(|_| ()), Err(Error::Overflow));
        assert_eq!(
            ovf_bank.reconfigure(0, diff_cfg, ActiveIntervalPolicy::Preserve),
            Err(Error::Overflow)
        );
        assert_eq!(ovf_bank.reset_channel(0), Err(Error::Overflow));
        assert_eq!(ovf_bank.channel_status(0).unwrap(), snap_st);
        assert_eq!(*ovf_bank.storage, snap_raw);
        assert_eq!(ovf_bank.revision(), u64::MAX);
        ovf_bank.revision = 1;

        ovf_bank.channels[0].revision = u64::MAX;
        let snap_st = ovf_bank.channel_status(0).unwrap();
        assert_eq!(ovf_bank.update(0, 1).map(|_| ()), Err(Error::Overflow));
        assert_eq!(
            ovf_bank.reconfigure(0, diff_cfg, ActiveIntervalPolicy::Preserve),
            Err(Error::Overflow)
        );
        assert_eq!(ovf_bank.reset_channel(0), Err(Error::Overflow));
        assert_eq!(ovf_bank.channel_status(0).unwrap(), snap_st);
        assert_eq!(*ovf_bank.storage, snap_raw);
        ovf_bank.channels[0].revision = 1;

        ovf_bank.channels[0].samples_seen = u64::MAX;
        let snap_st = ovf_bank.channel_status(0).unwrap();
        assert_eq!(ovf_bank.update(0, 1).map(|_| ()), Err(Error::Overflow));
        assert_eq!(ovf_bank.channel_status(0).unwrap(), snap_st);
        assert_eq!(*ovf_bank.storage, snap_raw);
        ovf_bank.channels[0].samples_seen = 1;

        ovf_bank.channels[0].frame_sequence = u64::MAX;
        let snap_st = ovf_bank.channel_status(0).unwrap();
        assert_eq!(ovf_bank.update(0, 99).map(|_| ()), Err(Error::Overflow));
        assert_eq!(ovf_bank.channel_status(0).unwrap(), snap_st);
        assert_eq!(*ovf_bank.storage, snap_raw);
        assert_eq!(ovf_bank.revision(), 1);
        ovf_bank.channels[0].frame_sequence = 1;
        // Subsequent valid update confirms the aborted `frame_sequence` overflow wrote nothing.
        let post_ovf = ovf_bank.update(0, 11).unwrap().unwrap();
        assert_eq!(post_ovf.header().samples_seen, 2);
        assert_eq!(post_ovf.cumulative_distribution().samples(), 2);
        assert_eq!(
            post_ovf
                .cumulative_profile()
                .snapshot()
                .extrema
                .unwrap()
                .maximum,
            11
        );

        ovf_bank.configuration_epoch = u32::MAX;
        let snap_st = ovf_bank.channel_status(0).unwrap();
        assert_eq!(
            ovf_bank.reconfigure(0, diff_cfg, ActiveIntervalPolicy::Preserve),
            Err(Error::Overflow)
        );
        assert_eq!(ovf_bank.channel_status(0).unwrap(), snap_st);
        assert_eq!(ovf_bank.configuration_epoch(), u32::MAX);
        ovf_bank.configuration_epoch = 0;

        ovf_bank.channels[0].configuration_epoch = u32::MAX;
        let snap_st = ovf_bank.channel_status(0).unwrap();
        assert_eq!(
            ovf_bank.reconfigure(0, diff_cfg, ActiveIntervalPolicy::Preserve),
            Err(Error::Overflow)
        );
        assert_eq!(ovf_bank.channel_status(0).unwrap(), snap_st);

        // `MergeableOnline` (`P`) overflow and quantile-only (`Q`) overflow roll back cleanly.
        let narrow_profile = OnlineBuilder::<i16>::new().extrema::<Checked, u8>().build();
        let simple_cfg = ChannelConfig {
            channel_id: 3,
            horizons: [8],
            frame_every: NonZeroU32::MIN,
            interval_every: const { NonZeroU32::new(10).unwrap() },
            rolling_every: NonZeroU32::MIN,
            periodicity_every: NonZeroU32::MIN,
            rolling_threshold: 0_i16,
            selected_lags: [],
            tail_outliers: TailOutlierThresholds::new(-2, -1, 1, 2).unwrap(),
        };
        let mut p_store = [[0_i16; 8]; 1];
        let mut p_bank = FeatureBank::<
            _,
            NoDistribution<u32>,
            1,
            8,
            1,
            2,
            0,
            Quantiles<8>,
            NoPeriodicity,
            i16,
        >::new(
            &mut p_store,
            [narrow_profile],
            NoDistribution::new(),
            [simple_cfg],
        )
        .unwrap();
        for i in 0_i16..255 {
            let _ = p_bank.update(0, i).unwrap();
        }
        let p_st = p_bank.channel_status(0).unwrap();
        let p_raw = *p_bank.storage;
        assert_eq!(p_bank.update(0, 999).map(|_| ()), Err(Error::Overflow));
        assert_eq!(p_bank.channel_status(0).unwrap(), p_st);
        assert_eq!(*p_bank.storage, p_raw);

        let mut q_store = [[0_i16; 8]; 1];
        let mut q_bank = FeatureBank::<
            Profile<i16>,
            NoDistribution<u8>,
            1,
            8,
            1,
            2,
            0,
            Quantiles<8>,
            NoPeriodicity,
            i16,
        >::new(
            &mut q_store,
            [core_merge_profile()],
            NoDistribution::new(),
            [simple_cfg],
        )
        .unwrap();
        for i in 0_i16..255 {
            let _ = q_bank.update(0, i).unwrap();
        }
        let q_st = q_bank.channel_status(0).unwrap();
        let q_raw = *q_bank.storage;
        assert_eq!(q_bank.update(0, 999).map(|_| ()), Err(Error::Overflow));
        assert_eq!(q_bank.channel_status(0).unwrap(), q_st);
        assert_eq!(*q_bank.storage, q_raw);

        // Invalid channel indices and sparse capacity rollback preserve full bank state.
        assert_eq!(
            bank.update(2, 0).map(|_| ()),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            bank.reconfigure(2, changed, ActiveIntervalPolicy::Reset),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(bank.reset_channel(2), Err(Error::InvalidConfiguration));

        type SparseBank<'a> = FeatureBank<
            'a,
            Profile<i16>,
            SparseHistogram<2, 0, u32, i16>,
            1,
            8,
            1,
            2,
            0,
            NoQuantiles,
            NoPeriodicity,
            i16,
        >;
        let sp_cfg = ChannelConfig {
            channel_id: 7,
            horizons: [8],
            frame_every: NonZeroU32::MIN,
            interval_every: const { NonZeroU32::new(4).unwrap() },
            rolling_every: NonZeroU32::MIN,
            periodicity_every: NonZeroU32::MIN,
            rolling_threshold: 0,
            selected_lags: [],
            tail_outliers: TailOutlierThresholds::new(-2, -1, 1, 2).unwrap(),
        };
        let mut sp_store = [[0_i16; 8]; 1];
        let mut sp_bank = SparseBank::new(
            &mut sp_store,
            [core_merge_profile()],
            SparseHistogram::new(),
            [sp_cfg],
        )
        .unwrap();
        let _ = sp_bank.update(0, 0).unwrap();
        let _ = sp_bank.update(0, 1).unwrap();
        let sp_status = sp_bank.channel_status(0).unwrap();
        let sp_rev = sp_bank.revision();
        assert_eq!(
            sp_bank.update(0, 2).map(|_| ()),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(sp_bank.channel_status(0).unwrap(), sp_status);
        assert_eq!(sp_bank.revision(), sp_rev);
        let sp_frame = sp_bank.update(0, 1).unwrap().unwrap();
        assert_eq!(sp_frame.header().samples_seen, 3);
        assert_eq!(sp_frame.cumulative_distribution().samples(), 3);
    }

    #[test]
    fn words_counter_tiers_validation_and_disabled_policies_work() {
        // Disabled distribution, quantiles, and periodicity report zero work and zero overhead.
        type MinBank<'a, C, S> = FeatureBank<
            'a,
            Profile<S>,
            NoDistribution<C>,
            1,
            8,
            1,
            1,
            1,
            NoQuantiles,
            NoPeriodicity,
            S,
        >;
        let min_cfg = |interval: u32, lag: u8| ChannelConfig {
            channel_id: 1,
            horizons: [8],
            frame_every: NonZeroU32::MIN,
            interval_every: NonZeroU32::new(interval).unwrap(),
            rolling_every: NonZeroU32::MIN,
            periodicity_every: NonZeroU32::MIN,
            rolling_threshold: 0_i16,
            selected_lags: [lag],
            tail_outliers: TailOutlierThresholds::new(-2, -1, 1, 2).unwrap(),
        };
        let mut s8 = [[0_i16; 8]; 1];
        let mut min_bank = MinBank::<u8, i16>::new(
            &mut s8,
            [core_merge_profile()],
            NoDistribution::new(),
            [min_cfg(4, 1)],
        )
        .unwrap();
        let mw = min_bank.channel_work_requirements(0).unwrap();
        assert_eq!(mw.distribution_classifications_per_update, 0);
        assert_eq!(mw.distribution_additions_per_update, 0);
        assert_eq!(mw.maximum_distribution_removals_per_update, 0);
        assert_eq!(mw.quantile_additions_per_update, 0);
        assert_eq!(mw.maximum_quantile_removals_per_update, 0);
        assert_eq!(mw.maximum_distribution_rebuild_samples, 0);
        assert_eq!(mw.maximum_quantile_rebuild_samples, 0);
        assert_eq!(mw.periodicity_evaluations, [None]);
        let mr = min_bank.requirements();
        assert_eq!(mr.classification_ring_bytes, 0);
        assert_eq!(mr.quantile_buckets, 0);
        for v in [3_i16, -2, 5, 1] {
            let _ = min_bank.update(0, v).unwrap().unwrap();
        }
        // Reconfigure with `NoPeriodicity` (`T::ENABLED == false`) and reset.
        let mut min_cfg2 = min_cfg(4, 2);
        min_cfg2.horizons = [4];
        assert!(
            min_bank
                .reconfigure(0, min_cfg2, ActiveIntervalPolicy::Preserve)
                .unwrap()
                .changed
        );
        assert_eq!(
            min_bank.reset_channel(0).unwrap().cleared_rolling_samples,
            4
        );

        // Static and runtime config validation rejections (including `CAPACITY > 256`).
        let mut cap257 = [[0_i16; 257]; 1];
        assert_eq!(
            FeatureBank::<
                Profile<i16>,
                NoDistribution<u32>,
                1,
                257,
                1,
                1,
                1,
                NoQuantiles,
                NoPeriodicity,
                i16,
            >::new(
                &mut cap257,
                [core_merge_profile()],
                NoDistribution::new(),
                [min_cfg(4, 1)],
            )
            .map(|_| ()),
            Err(Error::InvalidConfiguration)
        );
        let mut zero_ch: [[i16; 8]; 0] = [];
        assert_eq!(
            FeatureBank::<
                Profile<i16>,
                NoDistribution<u32>,
                0,
                8,
                1,
                1,
                1,
                NoQuantiles,
                NoPeriodicity,
                i16,
            >::new(&mut zero_ch, [], NoDistribution::new(), [])
            .map(|_| ()),
            Err(Error::InvalidConfiguration)
        );
        let mut zero_cap = [[0_i16; 0]; 1];
        assert_eq!(
            FeatureBank::<
                Profile<i16>,
                NoDistribution<u32>,
                1,
                0,
                1,
                1,
                1,
                NoQuantiles,
                NoPeriodicity,
                i16,
            >::new(
                &mut zero_cap,
                [core_merge_profile()],
                NoDistribution::new(),
                [min_cfg(4, 0)],
            )
            .map(|_| ()),
            Err(Error::InvalidConfiguration)
        );
        let mut wide_u8 = [[0_i16; 256]; 1];
        let mut cfg256 = min_cfg(4, 1);
        cfg256.horizons = [256];
        assert_eq!(
            FeatureBank::<
                Profile<i16>,
                NoDistribution<u8>,
                1,
                256,
                1,
                1,
                1,
                NoQuantiles,
                NoPeriodicity,
                i16,
            >::new(
                &mut wide_u8,
                [core_merge_profile()],
                NoDistribution::new(),
                [cfg256],
            )
            .map(|_| ()),
            Err(Error::InvalidConfiguration)
        );
        let mut bad_per = [[0_i16; 8]; 1];
        assert_eq!(
            FeatureBank::<
                Profile<i16>,
                NoDistribution<u32>,
                1,
                8,
                1,
                1,
                1,
                NoQuantiles,
                Periodicity<1, 8>,
                i16,
            >::new(
                &mut bad_per,
                [core_merge_profile()],
                NoDistribution::new(),
                [min_cfg(4, 1)],
            )
            .map(|_| ()),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            FeatureBank::<
                Profile<i16>,
                NoDistribution<u32>,
                1,
                8,
                1,
                1,
                1,
                NoQuantiles,
                Periodicity<0, 3>,
                i16,
            >::new(
                &mut bad_per,
                [core_merge_profile()],
                NoDistribution::new(),
                [min_cfg(4, 1)],
            )
            .map(|_| ()),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            FeatureBank::<
                Profile<i16>,
                NoDistribution<u32>,
                1,
                8,
                1,
                1,
                1,
                NoQuantiles,
                Periodicity<4, 2>,
                i16,
            >::new(
                &mut bad_per,
                [core_merge_profile()],
                NoDistribution::new(),
                [min_cfg(4, 1)],
            )
            .map(|_| ()),
            Err(Error::InvalidConfiguration)
        );
        let zero_h_cfg = ChannelConfig {
            channel_id: 1,
            horizons: [],
            frame_every: NonZeroU32::MIN,
            interval_every: NonZeroU32::MIN,
            rolling_every: NonZeroU32::MIN,
            periodicity_every: NonZeroU32::MIN,
            rolling_threshold: 0_i16,
            selected_lags: [],
            tail_outliers: TailOutlierThresholds::new(-2, -1, 1, 2).unwrap(),
        };
        assert_eq!(
            FeatureBank::<
                Profile<i16>,
                NoDistribution<u32>,
                1,
                8,
                0,
                1,
                0,
                NoQuantiles,
                NoPeriodicity,
                i16,
            >::new(
                &mut bad_per,
                [core_merge_profile()],
                NoDistribution::new(),
                [zero_h_cfg],
            )
            .map(|_| ()),
            Err(Error::InvalidConfiguration)
        );

        // `validate_config` rejects non-multiple periodicity, uncountable interval, bad horizons, bad lags.
        let mut non_inc_h = standard_config(1, 1, 4);
        non_inc_h.horizons = [8, 8, 16];
        let mut st_val = [[0_i16; 16]; 2];
        assert_eq!(
            StandardBank::new(
                &mut st_val,
                [core_merge_profile(), core_merge_profile()],
                PowerOfTwoHistogram::<8, u32, i16>::new(),
                [non_inc_h, standard_config(2, 1, 4)],
            )
            .map(|_| ()),
            Err(Error::InvalidConfiguration)
        );
        let mut over_cap_h = standard_config(1, 1, 4);
        over_cap_h.horizons = [4, 8, 17];
        assert_eq!(
            StandardBank::new(
                &mut st_val,
                [core_merge_profile(), core_merge_profile()],
                PowerOfTwoHistogram::<8, u32, i16>::new(),
                [over_cap_h, standard_config(2, 1, 4)],
            )
            .map(|_| ()),
            Err(Error::InvalidConfiguration)
        );
        let mut bad_cadence = min_cfg(4, 1);
        bad_cadence.rolling_every = const { NonZeroU32::new(3).unwrap() };
        bad_cadence.periodicity_every = const { NonZeroU32::new(4).unwrap() };
        assert_eq!(
            MinBank::<u8, i16>::new(
                &mut s8,
                [core_merge_profile()],
                NoDistribution::new(),
                [bad_cadence],
            )
            .map(|_| ()),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            MinBank::<u8, i16>::new(
                &mut s8,
                [core_merge_profile()],
                NoDistribution::new(),
                [min_cfg(256, 1)],
            )
            .map(|_| ()),
            Err(Error::InvalidConfiguration)
        );
        let mut bad_h = min_cfg(4, 1);
        bad_h.horizons = [0];
        assert_eq!(
            MinBank::<u8, i16>::new(
                &mut s8,
                [core_merge_profile()],
                NoDistribution::new(),
                [bad_h],
            )
            .map(|_| ()),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            MinBank::<u8, i16>::new(
                &mut s8,
                [core_merge_profile()],
                NoDistribution::new(),
                [min_cfg(4, 8)],
            )
            .map(|_| ()),
            Err(Error::InvalidConfiguration)
        );
        let mut dup_lags = standard_config(1, 1, 4);
        dup_lags.selected_lags = [2, 2];
        let mut st2 = [[0_i16; 16]; 2];
        assert_eq!(
            StandardBank::new(
                &mut st2,
                [core_merge_profile(), core_merge_profile()],
                PowerOfTwoHistogram::<8, u32, i16>::new(),
                [dup_lags, standard_config(2, 1, 4)],
            )
            .map(|_| ()),
            Err(Error::InvalidConfiguration)
        );

        // `u8` bank overflows transactionally at 255 and uses less memory than `u16`/`u32`.
        type NarrowBank<'a, C> = FeatureBank<
            'a,
            Profile<i16>,
            PowerOfTwoHistogram<8, C, i16>,
            1,
            8,
            1,
            2,
            1,
            Quantiles<8>,
            Periodicity<1, 3>,
            i16,
        >;
        assert!(
            size_of::<MinBank<'static, u8, i16>>() < size_of::<NarrowBank<'static, u8>>()
                && size_of::<NarrowBank<'static, u8>>() < size_of::<NarrowBank<'static, u16>>()
                && size_of::<NarrowBank<'static, u16>>() < size_of::<NarrowBank<'static, u32>>()
        );
        let mut ns = [[0_i16; 8]; 1];
        let mut nb = NarrowBank::<u8>::new(
            &mut ns,
            [core_merge_profile()],
            PowerOfTwoHistogram::new(),
            [min_cfg(10, 1)],
        )
        .unwrap();
        for i in 0_i16..255 {
            let _ = nb.update(0, i).unwrap().unwrap();
        }
        let st_full = nb.channel_status(0).unwrap();
        assert_eq!(nb.update(0, 7).map(|_| ()), Err(Error::Overflow));
        assert_eq!(nb.channel_status(0).unwrap(), st_full);

        // All 6 `BankWord`s (`i8`, `u8`, `i16`, `u16`, `i32`, `u32`) with `LinearHistogram`.
        fn check_bank_word<S: BankWord>(lo: S, hi: S) {
            let bounds = HistogramBounds::new(lo, hi).unwrap();
            let dist = LinearHistogram::<4, u16, S>::new(bounds).unwrap();
            let cfg = ChannelConfig {
                channel_id: 1,
                horizons: [4, 8],
                frame_every: NonZeroU32::MIN,
                interval_every: const { NonZeroU32::new(4).unwrap() },
                rolling_every: NonZeroU32::MIN,
                periodicity_every: NonZeroU32::MIN,
                rolling_threshold: lo,
                selected_lags: [1],
                tail_outliers: TailOutlierThresholds::new(lo, lo, hi, hi).unwrap(),
            };
            let mut store = [[S::ZERO; 8]; 1];
            let mut b = FeatureBank::<
                Profile<S>,
                LinearHistogram<4, u16, S>,
                1,
                8,
                2,
                2,
                1,
                Quantiles<4>,
                NoPeriodicity,
                S,
            >::new(&mut store, [core_merge_profile()], dist, [cfg])
            .unwrap();
            let mut ring = VecDeque::new();
            for step in 0..10 {
                let val = if step % 2 == 0 { lo } else { hi };
                if ring.len() == 8 {
                    ring.pop_front();
                }
                ring.push_back(val);
                let frame = b.update(0, val).unwrap().unwrap();
                let slice: std::vec::Vec<S> = ring.iter().copied().collect();
                assert_bucket_oracle(&frame.rolling_distribution(1).unwrap(), &slice);
                assert_bucket_oracle(&frame.rolling_quantile(1).unwrap(), &slice);
                let est = frame
                    .rolling_quantile(1)
                    .unwrap()
                    .estimate(Quantile::new(1, 2).unwrap())
                    .unwrap()
                    .unwrap();
                assert!(est.values.lower() <= est.values.upper());
                let sc = frame.rolling_scalars(1).unwrap().value.scalars.unwrap();
                assert_eq!(sc.samples.get(), slice.len() as u32);
                assert_eq!(sc.extrema.minimum, lo);
                assert_eq!(sc.extrema.maximum, if step == 0 { lo } else { hi });
                let expected_sum: i128 = slice.iter().map(|v| v.to_i64() as i128).sum();
                assert_eq!(sc.sum.to_i128(), expected_sum);
                if step >= 4 {
                    let max_mag = lo.to_i64().unsigned_abs().max(hi.to_i64().unsigned_abs()) as u32;
                    let blk = frame
                        .evaluate_block_scaled_periodicity::<1, 3, 12, NearestTiesAway>(1, max_mag);
                    let expected_blk = evaluate_block_scaled::<1, 3, 12, NearestTiesAway, S>(
                        slice.as_slice(),
                        max_mag,
                    );
                    assert_eq!(blk, expected_blk);
                    if max_mag <= 1_000_000 {
                        assert!(blk.is_ok());
                    }
                }
            }
        }
        check_bank_word::<i8>(i8::MIN, i8::MAX);
        check_bank_word::<u8>(u8::MIN, u8::MAX);
        check_bank_word::<i16>(i16::MIN, i16::MAX);
        check_bank_word::<u16>(u16::MIN, u16::MAX);
        check_bank_word::<i32>(i32::MIN, i32::MAX);
        check_bank_word::<i32>(-100_000, 100_000);
        check_bank_word::<u32>(u32::MIN, u32::MAX);
        check_bank_word::<u32>(0, 200_000);

        // Exact periodicity on unsigned `u16` bank matches standalone `periodicity::evaluate`.
        let u16_cfg = ChannelConfig {
            channel_id: 1,
            horizons: [8],
            frame_every: NonZeroU32::MIN,
            interval_every: const { NonZeroU32::new(4).unwrap() },
            rolling_every: NonZeroU32::MIN,
            periodicity_every: NonZeroU32::MIN,
            rolling_threshold: 1000_u16,
            selected_lags: [1],
            tail_outliers: TailOutlierThresholds::new(10, 20, 30000, 40000).unwrap(),
        };
        let mut u16_store = [[0_u16; 8]; 1];
        let mut u16_bank = FeatureBank::<
            Profile<u16>,
            NoDistribution<u32>,
            1,
            8,
            1,
            1,
            1,
            NoQuantiles,
            Periodicity<1, 3>,
            u16,
        >::new(
            &mut u16_store,
            [core_merge_profile()],
            NoDistribution::new(),
            [u16_cfg],
        )
        .unwrap();
        let u16_seq = [
            100_u16, 60000, 100, 60000, 100, 60000, 100, 60000, 500, 60000,
        ];
        let mut u16_ring = VecDeque::new();
        for s in u16_seq {
            if u16_ring.len() == 8 {
                u16_ring.pop_front();
            }
            u16_ring.push_back(s);
            let f = u16_bank.update(0, s).unwrap().unwrap();
            let slice: std::vec::Vec<u16> = u16_ring.iter().copied().collect();
            assert_eq!(
                f.periodicity(0).unwrap().value,
                periodicity::evaluate::<1, 3, u16>(slice.as_slice()).unwrap()
            );
        }

        // Defensive internal branches (`opt_overflow`, `slice_at`, `write_at`, wrapped
        // `ProspectiveSuffix`, `centered_artifact_from_scalars` empty and separate overflow).
        assert_eq!(opt_overflow::<u64>(None), Err(Error::Overflow));
        assert_eq!(slice_at(&[1_u8], 1), None);
        let mut buf = [1_u8];
        write_at(&mut buf, 1, 9);
        assert_eq!(buf, [1_u8]);
        let ring = ProspectiveRingView {
            storage: &[10_i16, 20, 30, 40],
            target: 3,
            incoming: 99,
            retained: 4,
            next_write: 0,
        };
        let suf = ring.suffix(2);
        assert_eq!(suf.len(), 2);
        assert_eq!(suf.sample(0), Some(30));
        assert_eq!(suf.sample(1), Some(99));
        assert_eq!(suf.sample(2), None);
        // Wrapped prospective ring: logical `[30, 40, 10, 99]` (`next_write == 2`, `target == 1`).
        let wrapped = ProspectiveRingView {
            storage: &[10_i16, 20, 30, 40],
            target: 1,
            incoming: 99,
            retained: 4,
            next_write: 2,
        };
        let wsuf = wrapped.suffix(3);
        assert_eq!(wsuf.len(), 3);
        assert_eq!(wsuf.sample(0), Some(40));
        assert_eq!(wsuf.sample(1), Some(10));
        assert_eq!(wsuf.sample(2), Some(99));
        assert_eq!(wsuf.sample(3), None);
        let mut cur = wsuf.run().cursor();
        let mut wrun = std::vec::Vec::new();
        while let Some(v) = cur.next() {
            wrun.push(v);
        }
        assert_eq!(wrun, [40, 10, 99]);

        assert_eq!(
            centered_artifact_from_scalars::<i16>(None),
            Err(Error::InvalidConfiguration)
        );
        let mut huge_u32 = RollingScalars::<u32> {
            samples: NonZeroU32::MIN,
            extrema: RollingExtrema {
                minimum: 0,
                maximum: u32::MAX,
            },
            sum: u64::MAX,
            sum_of_squares: 0,
            mean: UnsignedRatio {
                numerator: 0,
                denominator: core::num::NonZeroU64::MIN,
            },
            population_variance: UnsignedRatio {
                numerator: 0,
                denominator: core::num::NonZeroU64::MIN,
            },
            differences: RollingDifferences {
                differences: 0,
                absolute_sum: 0,
                mean_absolute: None,
            },
            crossings: RollingCrossings {
                threshold: 0,
                crossings: 0,
                rising: 0,
                falling: 0,
            },
            runs: RollingRuns {
                threshold: 0,
                prefix: 0,
                suffix: 0,
                longest: 0,
            },
            trend: None,
            quality: crate::quality::Quality::Complete,
        };
        assert_eq!(
            centered_artifact_from_scalars(Some(&huge_u32)),
            Err(Error::Overflow)
        );
        huge_u32.sum = 0;
        huge_u32.sum_of_squares = u128::MAX;
        assert_eq!(
            centered_artifact_from_scalars(Some(&huge_u32)),
            Err(Error::Overflow)
        );
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_feature_bank_evaluates_at_compile_time() {
        const SUMMARY: (u64, u32, u32, u32, usize, u8, u32, usize) = {
            let mut storage = [[0_i16; 8]; 1];
            let cfg = ChannelConfig {
                channel_id: 42,
                horizons: [4, 8],
                frame_every: NonZeroU32::MIN,
                interval_every: const { NonZeroU32::new(4).unwrap() },
                rolling_every: NonZeroU32::MIN,
                periodicity_every: NonZeroU32::MIN,
                rolling_threshold: 0_i16,
                selected_lags: [1],
                tail_outliers: match TailOutlierThresholds::new(-100, -10, 10, 100) {
                    Ok(t) => t,
                    Err(_) => panic!(),
                },
            };
            let mut bank = match FeatureBank::<
                Profile<i16>,
                PowerOfTwoHistogram<8, u32, i16>,
                1,
                8,
                2,
                2,
                1,
                Quantiles<8>,
                Periodicity<1, 3>,
                i16,
            >::new(
                &mut storage,
                [core_merge_profile()],
                PowerOfTwoHistogram::new(),
                [cfg],
            ) {
                Ok(b) => b,
                Err(_) => panic!(),
            };
            let work = match bank.channel_work_requirements(0) {
                Ok(w) => w,
                Err(_) => panic!(),
            };
            let samples = [0_i16, 10, 0, -10, 0, 10, 0, -10];
            let mut i = 0_usize;
            while i < 7 {
                if bank.update(0, samples[i]).is_err() {
                    panic!();
                }
                i += 1;
            }
            let (hdr, dist_samples, cmp_samples, roll_samples, raw_len, per_lags, blk_samples) = {
                let frame = match bank.update(0, samples[7]) {
                    Ok(Some(f)) => f,
                    _ => panic!(),
                };
                let hdr = frame.header();
                let dist_samples = frame.cumulative_distribution().samples();
                let _ = frame.active_interval_distribution().samples();
                let cmp_samples = match frame.completed_interval_distribution(0) {
                    Some(d) => d.samples(),
                    None => panic!(),
                };
                let roll_samples = match frame.rolling_distribution(0) {
                    Some(d) => d.samples(),
                    None => panic!(),
                };
                let raw_len = match frame.raw_horizon(1) {
                    Some(v) => v.len(),
                    None => panic!(),
                };
                let per_lags = match frame.periodicity(1) {
                    Some(Fresh {
                        value: PeriodicityResult::Defined(f),
                        ..
                    }) => f.evaluated_lags.get(),
                    _ => panic!(),
                };
                let blk_samples = match frame
                    .evaluate_block_scaled_periodicity::<1, 3, 12, NearestTiesAway>(1, 32_768)
                {
                    Ok(b) => b.artifact.samples().get(),
                    Err(_) => panic!(),
                };
                (
                    hdr,
                    dist_samples,
                    cmp_samples,
                    roll_samples,
                    raw_len,
                    per_lags,
                    blk_samples,
                )
            };
            let mut cfg2 = cfg;
            cfg2.horizons = [3, 6];
            if bank
                .reconfigure(0, cfg2, ActiveIntervalPolicy::Preserve)
                .is_err()
            {
                panic!();
            }
            let cleared = match bank.reset_channel(0) {
                Ok(r) => r.cleared_rolling_samples,
                Err(_) => panic!(),
            };
            (
                hdr.samples_seen,
                dist_samples,
                cmp_samples,
                roll_samples,
                raw_len,
                per_lags,
                blk_samples,
                cleared + work.maximum_distribution_rebuild_samples,
            )
        };
        assert_eq!(SUMMARY, (8, 8, 4, 4, 8, 3, 8, 20));
    }
}
