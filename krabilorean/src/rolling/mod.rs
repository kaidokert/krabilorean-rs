//! Exact bounded rolling suffixes over one caller-owned sample ring.

pub mod distribution;
pub(crate) mod evaluate;

pub use evaluate::{
    EvaluationWork, HorizonResult, LagAutocorrelation, LinearTrend, RollingCrossings,
    RollingDifferences, RollingExtrema, RollingProductSum, RollingRuns, RollingScalars,
    SelectedLag,
};

use core::marker::PhantomData;
use core::mem::size_of;

use distribution::{Distribution, RollingDistributionKind};
use evaluate::{HorizonState, empty_state, evaluate, evaluate_into, work, work_bounded};

use crate::histogram::{HistogramBounds, LinearBounds};
use crate::index::IndexBelow;
use crate::metadata::{ComposedId, Descriptor, ROLLING_WINDOW, RollingProfileDescriptor, word_id};
use crate::policy::{CounterWord, OverflowPolicy};
use crate::sample::{SampleWord, WindowWord};
use crate::sealed::{SumOps, WindowLane};
use crate::view::{SampleRun, SampleView};
use crate::{Error, Quality};

/// Maximum ring length covered by the complete-domain rolling-arithmetic proof at every [`WindowWord`].
pub const MAX_PROVEN_ROLLING_SAMPLES: usize = 256;

word_id!(
    RollingWindowId<S: WindowWord>,
    "org.krabilorean/rolling",
    ["shared-ring-", S::NAME, "-exact"],
    "v1"
);

#[inline]
const fn is_i16(name: &str) -> bool {
    let name = name.as_bytes();
    name.len() == 3 && name[0] == b'i' && name[1] == b'1' && name[2] == b'6'
}

/// Family descriptor of a rolling engine over `S` samples.
pub const fn rolling_window_descriptor<S: WindowWord>() -> Descriptor {
    let mut descriptor = ROLLING_WINDOW;
    // Reuse the constant's static ID slice for `i16` to avoid emitting a duplicate buffer.
    if !is_i16(S::NAME) {
        descriptor.id = ComposedId::<RollingWindowId<S>>::ID;
    }
    descriptor.representation = descriptor
        .representation
        .scaled(<S as SampleWord>::FRACTIONAL_BITS);
    descriptor
}

/// Returns whether static ring capacity (`1..=256`) and horizon count (`>= 1`) are valid.
pub const fn rolling_capacities_are_valid<const CAPACITY: usize, const HORIZONS: usize>() -> bool {
    CAPACITY > 0 && CAPACITY <= MAX_PROVEN_ROLLING_SAMPLES && HORIZONS > 0
}

/// Work-placement strategy of a rolling engine.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RollingPersonality {
    /// Ingestion updates only ring metadata; queries evaluate into caller workspace.
    Deferred,
    /// Ingestion evaluates and commits all horizon caches; snapshots borrow cached state.
    Eager,
}

/// Observable shared-ring lifecycle state with accepted-sample count in `C`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingStatus<C> {
    /// Samples currently retained in the ring.
    pub retained_samples: usize,
    /// Accepted samples since the most recent effective reset.
    pub samples_seen: C,
    /// `Saturated` once `samples_seen` clamped at `C::MAX`; retained horizon results remain exact.
    pub quality: Quality,
    /// Monotonic state revision incremented by every accepted mutation.
    pub revision: u64,
    /// Monotonic epoch incremented only by effective horizon reconfiguration.
    pub configuration_epoch: u32,
    /// Next physical ring slot to receive an accepted sample.
    pub next_write_index: usize,
}

/// Result of an attempted horizon reconfiguration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Reconfiguration {
    /// Whether the horizon array changed.
    pub changed: bool,
    /// Configuration epoch after the operation.
    pub configuration_epoch: u32,
    /// State revision after the operation.
    pub revision: u64,
}

/// Result of a rolling reset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingReset {
    /// Samples logically removed from the ring.
    pub cleared_samples: usize,
    /// Whether non-empty state changed.
    pub changed: bool,
    /// State revision after the operation.
    pub revision: u64,
}

/// Current work and configuration for one horizon at its current warm-up length.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HorizonRequirements {
    /// Stable horizon index.
    pub horizon: usize,
    /// Configured rectangular suffix length.
    pub configured_samples: usize,
    /// Currently available suffix samples.
    pub current_samples: usize,
    /// Evaluator sample-read work at the current length (exact on success; upper bound on error).
    pub evaluation: EvaluationWork,
    /// Bytes in one owned evaluated horizon state.
    pub state_bytes: usize,
    /// Bytes in one borrowed result value, excluding borrowed state.
    pub result_bytes: usize,
}

/// Static storage and maximum work dimensions for one rolling engine.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingRequirements {
    /// Work-placement personality.
    pub personality: RollingPersonality,
    /// Caller-owned sample ring capacity.
    pub capacity: usize,
    /// Number of configured horizons.
    pub horizons: usize,
    /// Bytes in caller-owned sample storage.
    pub ring_bytes: usize,
    /// Bytes in the engine object, excluding caller ring storage.
    pub engine_bytes: usize,
    /// Bytes in one deferred workspace, or zero for eager engines.
    pub workspace_bytes: usize,
    /// Bytes in persistent eager horizon caches, or zero for deferred engines; `EagerRolling::update`
    /// and `reconfigure` stage one temporary cache of the same size before committing.
    pub cache_bytes: usize,
    /// Selected distribution identity.
    pub distribution: RollingDistributionKind,
    /// Distribution bucket or category capacity.
    pub distribution_slots: usize,
    /// Maximum sample reads paid by one successful eager update (upper bound on error), or zero
    /// for deferred engines.
    pub maximum_eager_update_reads: u32,
}

/// Exact rolling feature configuration shared by [`DeferredRolling`] and [`EagerRolling`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RollingProfile<D, const LAGS: usize, S> {
    threshold: S,
    distribution: D,
    selected_lags: [u8; LAGS],
}

impl<D: Distribution<S>, const LAGS: usize, S: WindowWord> RollingProfile<D, LAGS, S> {
    /// Creates a profile with strictly increasing `selected_lags`, or returns [`Error::InvalidConfiguration`].
    pub const fn new(
        threshold: S,
        distribution: D,
        selected_lags: [u8; LAGS],
    ) -> Result<Self, Error> {
        if !lags_are_strictly_increasing(&selected_lags) {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            threshold,
            distribution,
            selected_lags,
        })
    }

    /// Returns the crossing and run threshold.
    pub const fn threshold(&self) -> S {
        self.threshold
    }

    /// Returns selected lags in strictly increasing order.
    pub const fn selected_lags(&self) -> &[u8; LAGS] {
        &self.selected_lags
    }

    /// Returns the type-selected distribution identity.
    pub const fn distribution_kind(&self) -> RollingDistributionKind {
        D::KIND
    }

    /// Returns sample-read work for a horizon of `samples` samples (exact on success; upper bound
    /// on error), or [`Error::CapacityExceeded`] when `samples > MAX_PROVEN_ROLLING_SAMPLES`.
    pub const fn evaluation_work(&self, samples: usize) -> Result<EvaluationWork, Error> {
        work::<S, D, LAGS>(samples, &self.selected_lags)
    }
}

/// Rolling profile without distribution state.
pub type ScalarRollingProfile<const LAGS: usize, S> =
    RollingProfile<distribution::NoDistribution, LAGS, S>;

/// Builds a scalar-only [`RollingProfile`] over `S`.
///
/// ```
/// use krabilorean::policy::Checked;
/// use krabilorean::rolling::{DeferredRolling, DeferredWorkspace, scalar_rolling_profile};
///
/// let profile = scalar_rolling_profile(0_i32, [1])?;
/// let mut ring = [0_i32; 8];
/// let mut engine = DeferredRolling::<_, _, _, _, Checked, u32, _>::new(&mut ring, [8], profile)?;
/// let mut workspace = DeferredWorkspace::new(&profile);
/// for sample in [i32::MIN, i32::MAX, -3] {
///     engine.update(sample)?;
/// }
/// let result = engine.evaluate(0, &mut workspace)?;
/// let scalars = result.scalars.expect("non-empty");
/// assert_eq!(scalars.sum, i64::from(i32::MIN) + i64::from(i32::MAX) - 3);
/// assert_eq!(scalars.crossings.rising, 1);
/// # Ok::<(), krabilorean::Error>(())
/// ```
pub const fn scalar_rolling_profile<const LAGS: usize, S: WindowWord>(
    threshold: S,
    selected_lags: [u8; LAGS],
) -> Result<ScalarRollingProfile<LAGS, S>, Error> {
    RollingProfile::new(threshold, distribution::NoDistribution, selected_lags)
}

/// Rolling profile with an exact fixed linear histogram (`B`: [`LinearBounds`]).
pub type LinearRollingProfile<const BINS: usize, const LAGS: usize, C, S, B = HistogramBounds<S>> =
    RollingProfile<distribution::RollingLinearHistogram<BINS, C, S, B>, LAGS, S>;

/// Builds a [`RollingProfile`] with runtime-bounded linear histogram bins.
pub const fn linear_rolling_profile<
    const BINS: usize,
    const LAGS: usize,
    C: CounterWord,
    S: WindowWord,
>(
    threshold: S,
    bounds: HistogramBounds<S>,
    selected_lags: [u8; LAGS],
) -> Result<LinearRollingProfile<BINS, LAGS, C, S>, Error> {
    linear_rolling_profile_with(threshold, bounds, selected_lags)
}

/// Builds a [`RollingProfile`] with linear histogram bounds `B` ([`LinearBounds`]).
pub const fn linear_rolling_profile_with<
    const BINS: usize,
    const LAGS: usize,
    C: CounterWord,
    S: WindowWord,
    B: LinearBounds<S>,
>(
    threshold: S,
    bounds: B,
    selected_lags: [u8; LAGS],
) -> Result<LinearRollingProfile<BINS, LAGS, C, S, B>, Error> {
    match distribution::RollingLinearHistogram::new(bounds) {
        Ok(histogram) => RollingProfile::new(threshold, histogram, selected_lags),
        Err(error) => Err(error),
    }
}

/// Rolling profile with an exact `N`-bucket base-2 logarithmic histogram.
pub type PowerOfTwoRollingProfile<const N: usize, const LAGS: usize, C, S> =
    RollingProfile<distribution::RollingPowerOfTwoHistogram<N, C, S>, LAGS, S>;

/// Builds a [`RollingProfile`] with an `N`-bucket base-2 logarithmic histogram over `S`.
pub const fn power_of_two_rolling_profile<
    const N: usize,
    const LAGS: usize,
    C: CounterWord,
    S: WindowWord,
>(
    threshold: S,
    selected_lags: [u8; LAGS],
) -> Result<PowerOfTwoRollingProfile<N, LAGS, C, S>, Error> {
    RollingProfile::new(
        threshold,
        distribution::RollingPowerOfTwoHistogram::new(),
        selected_lags,
    )
}

/// Rolling profile with exact sorted reject-new categorical counts.
pub type CategoricalRollingProfile<const CATEGORIES: usize, const LAGS: usize, C, S> =
    RollingProfile<distribution::RollingExactCategorical<CATEGORIES, C, S>, LAGS, S>;

/// Builds a [`RollingProfile`] with exact reject-new categorical counts over `S`.
pub const fn categorical_rolling_profile<
    const CATEGORIES: usize,
    const LAGS: usize,
    C: CounterWord,
    S: WindowWord,
>(
    threshold: S,
    selected_lags: [u8; LAGS],
) -> Result<CategoricalRollingProfile<CATEGORIES, LAGS, C, S>, Error> {
    RollingProfile::new(
        threshold,
        distribution::RollingExactCategorical::new(),
        selected_lags,
    )
}

/// Chronological borrowed view of one current rolling horizon of `S` samples.
#[derive(Clone, Copy)]
pub struct HorizonView<'a, const CAPACITY: usize, S> {
    storage: &'a [S; CAPACITY],
    retained_len: usize,
    next_write: IndexBelow<CAPACITY>,
    len: usize,
}

impl<'a, const CAPACITY: usize, S: Copy> HorizonView<'a, CAPACITY, S> {
    /// Returns the view as chronological ring slices for rolling evaluation.
    const fn run(&self) -> SampleRun<'a, S> {
        let oldest = if self.retained_len == CAPACITY {
            self.next_write.get()
        } else {
            0
        };
        SampleRun::from_proven_ring(
            self.storage,
            oldest,
            self.retained_len - self.len,
            self.len,
            None,
        )
    }
}

impl<const CAPACITY: usize, S: Copy + core::fmt::Debug> core::fmt::Debug
    for HorizonView<'_, CAPACITY, S>
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut list = f.debug_list();
        let mut index = 0_usize;
        while index < self.len {
            if let Some(sample) = self.sample(index) {
                list.entry(&sample);
            }
            index += 1;
        }
        list.finish()
    }
}

c0nst::c0nst! {
    c0nst impl<const CAPACITY: usize, S: Copy> SampleView<S> for HorizonView<'_, CAPACITY, S> {
        fn len(&self) -> usize {
            self.len
        }

        fn sample(&self, index: usize) -> Option<S> {
            if index >= self.len {
                return None;
            }
            let oldest = if self.retained_len == CAPACITY {
                self.next_write
            } else {
                IndexBelow::ZERO
            };
            let offset = (self.retained_len - self.len) + index;
            Some(*oldest.wrapping_add(offset).slot(self.storage))
        }
    }
}

struct RingCore<'a, const CAPACITY: usize, const HORIZONS: usize, C, S> {
    storage: &'a mut [S; CAPACITY],
    horizons: [usize; HORIZONS],
    retained_len: usize,
    next_write: IndexBelow<CAPACITY>,
    samples_seen: C,
    quality: Quality,
    revision: u64,
    configuration_epoch: u32,
}

#[derive(Clone, Copy)]
struct PreparedUpdate<const CAPACITY: usize, C> {
    target: IndexBelow<CAPACITY>,
    retained_len: usize,
    next_write: IndexBelow<CAPACITY>,
    samples_seen: C,
    saturated: bool,
    revision: u64,
}

#[derive(Clone, Copy)]
struct PreparedReconfiguration<const HORIZONS: usize> {
    horizons: [usize; HORIZONS],
    configuration_epoch: u32,
    revision: u64,
}

impl<'a, const CAPACITY: usize, const HORIZONS: usize, C: CounterWord, S: Copy>
    RingCore<'a, CAPACITY, HORIZONS, C, S>
{
    const fn new(
        storage: &'a mut [S; CAPACITY],
        horizons: [usize; HORIZONS],
    ) -> Result<Self, Error> {
        const {
            assert!(
                rolling_capacities_are_valid::<CAPACITY, HORIZONS>(),
                "rolling ring needs 1 <= CAPACITY <= MAX_PROVEN_ROLLING_SAMPLES and HORIZONS >= 1"
            )
        };
        if let Err(error) = validate_configuration::<CAPACITY, HORIZONS>(&horizons) {
            return Err(error);
        }
        Ok(Self {
            storage,
            horizons,
            retained_len: 0,
            next_write: IndexBelow::ZERO,
            samples_seen: C::ZERO,
            quality: Quality::Complete,
            revision: 0,
            configuration_epoch: 0,
        })
    }

    const fn status(&self) -> RollingStatus<C> {
        RollingStatus {
            retained_samples: self.retained_len,
            samples_seen: self.samples_seen,
            quality: self.quality,
            revision: self.revision,
            configuration_epoch: self.configuration_epoch,
            next_write_index: self.next_write.get(),
        }
    }

    const fn commit_update(&mut self, sample: S, update: PreparedUpdate<CAPACITY, C>) {
        *update.target.slot_mut(self.storage) = sample;
        self.retained_len = update.retained_len;
        self.next_write = update.next_write;
        self.samples_seen = update.samples_seen;
        if update.saturated {
            self.quality = self.quality.combine(Quality::Saturated);
        }
        self.revision = update.revision;
    }

    const fn view(&self, horizon: usize) -> Option<HorizonView<'_, CAPACITY, S>> {
        if horizon >= HORIZONS {
            return None;
        }
        let configured = self.horizons[horizon];
        let len = if configured < self.retained_len {
            configured
        } else {
            self.retained_len
        };
        Some(self.view_length(len))
    }

    const fn view_length(&self, len: usize) -> HorizonView<'_, CAPACITY, S> {
        HorizonView {
            storage: self.storage,
            retained_len: self.retained_len,
            next_write: self.next_write,
            len,
        }
    }

    const fn prospective_run(&self, sample: S, configured: usize) -> SampleRun<'_, S> {
        let after_len = if self.retained_len < CAPACITY {
            self.retained_len + 1
        } else {
            CAPACITY
        };
        let len = if configured < after_len {
            configured
        } else {
            after_len
        };
        // `configured >= 1` and `after_len >= 1`, so `len >= 1` and `retained_from_old <= self.retained_len`.
        let retained_from_old = len - 1;
        let oldest = if self.retained_len == CAPACITY {
            self.next_write.get()
        } else {
            0
        };
        SampleRun::from_proven_ring(
            self.storage,
            oldest,
            self.retained_len - retained_from_old,
            retained_from_old,
            Some(sample),
        )
    }

    const fn prepare_reconfigure(
        &self,
        horizons: [usize; HORIZONS],
    ) -> Result<Option<PreparedReconfiguration<HORIZONS>>, Error> {
        if let Err(error) = validate_configuration::<CAPACITY, HORIZONS>(&horizons) {
            return Err(error);
        }
        if horizons_equal(&horizons, &self.horizons) {
            return Ok(None);
        }
        let Some(configuration_epoch) = self.configuration_epoch.checked_add(1) else {
            return Err(Error::Overflow);
        };
        let Some(revision) = self.revision.checked_add(1) else {
            return Err(Error::Overflow);
        };
        Ok(Some(PreparedReconfiguration {
            horizons,
            configuration_epoch,
            revision,
        }))
    }

    const fn commit_reconfigure(&mut self, prepared: PreparedReconfiguration<HORIZONS>) {
        self.horizons = prepared.horizons;
        self.configuration_epoch = prepared.configuration_epoch;
        self.revision = prepared.revision;
    }

    const fn reset(&mut self) -> Result<RollingReset, Error> {
        if self.retained_len == 0 {
            return Ok(RollingReset {
                cleared_samples: 0,
                changed: false,
                revision: self.revision,
            });
        }
        let Some(revision) = self.revision.checked_add(1) else {
            return Err(Error::Overflow);
        };
        let cleared_samples = self.retained_len;
        self.retained_len = 0;
        self.next_write = IndexBelow::ZERO;
        self.samples_seen = C::ZERO;
        self.quality = Quality::Complete;
        self.revision = revision;
        Ok(RollingReset {
            cleared_samples,
            changed: true,
            revision,
        })
    }
}

c0nst::c0nst! {
    impl<const CAPACITY: usize, const HORIZONS: usize, C: CounterWord, S: Copy>
        RingCore<'_, CAPACITY, HORIZONS, C, S>
    {
        #[allow(clippy::question_mark)]
        c0nst fn prepare_update<O: [c0nst] OverflowPolicy>(
            &self,
        ) -> Result<PreparedUpdate<CAPACITY, C>, Error>
        where
            C: [c0nst] CounterWord,
        {
            let Some(revision) = self.revision.checked_add(1) else {
                return Err(Error::Overflow);
            };
            let counted = match C::add::<O>(self.samples_seen, C::ONE) {
                Ok(counted) => counted,
                Err(error) => return Err(error),
            };
            let next_write = self.next_write.wrapping_next();
            let retained_len = if self.retained_len < CAPACITY {
                self.retained_len + 1
            } else {
                CAPACITY
            };
            Ok(PreparedUpdate {
                target: self.next_write,
                retained_len,
                next_write,
                samples_seen: counted.value,
                saturated: counted.saturated,
                revision,
            })
        }
    }
}

/// Caller-owned reusable workspace for [`DeferredRolling::evaluate`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeferredWorkspace<D: Distribution<S>, const LAGS: usize, S: WindowWord> {
    state: HorizonState<D::State, LAGS, S>,
    distribution: D,
}

impl<D: Distribution<S>, const LAGS: usize, S: WindowWord> DeferredWorkspace<D, LAGS, S> {
    /// Creates an empty workspace for `profile`.
    pub const fn new(profile: &RollingProfile<D, LAGS, S>) -> Self {
        Self {
            state: empty_state::<S, D, LAGS>(&profile.selected_lags),
            distribution: profile.distribution,
        }
    }
}

c0nst::c0nst! {
    impl<D: Distribution<S>, const LAGS: usize, S: WindowWord> DeferredWorkspace<D, LAGS, S> {
        /// Borrows the most recently committed evaluation (initially empty).
        pub c0nst fn snapshot(&self) -> HorizonResult<'_, D, LAGS, S>
        where
            D: [c0nst] Distribution<S>,
        {
            result(&self.distribution, &self.state)
        }
    }
}

/// Constant-time-ingestion rolling engine evaluating horizons on demand into caller workspace.
pub struct DeferredRolling<
    'a,
    const CAPACITY: usize,
    const HORIZONS: usize,
    D: Distribution<S>,
    const LAGS: usize,
    O,
    C,
    S: WindowWord,
> {
    core: RingCore<'a, CAPACITY, HORIZONS, C, S>,
    policy: PhantomData<fn() -> O>,
    profile: RollingProfile<D, LAGS, S>,
}

impl<
    'a,
    const CAPACITY: usize,
    const HORIZONS: usize,
    D: Distribution<S>,
    const LAGS: usize,
    O: OverflowPolicy,
    C: CounterWord,
    S: WindowWord,
> DeferredRolling<'a, CAPACITY, HORIZONS, D, LAGS, O, C, S>
{
    /// Creates an empty engine borrowing `storage` (invalid `CAPACITY`, `HORIZONS`, or distribution counter width fails at compile time; invalid horizons or lags return [`Error::InvalidConfiguration`]).
    pub const fn new(
        storage: &'a mut [S; CAPACITY],
        horizons: [usize; HORIZONS],
        profile: RollingProfile<D, LAGS, S>,
    ) -> Result<Self, Error> {
        const {
            assert!(
                distribution::rolling_counter_holds(
                    <D as crate::sealed::RollingDistribution<S>>::COUNTER_BITS,
                    CAPACITY,
                ),
                "the distribution's counter word cannot count a full ring"
            )
        };
        if let Err(error) = validate_lags::<CAPACITY, LAGS>(&profile.selected_lags) {
            return Err(error);
        }
        match RingCore::new(storage, horizons) {
            Ok(core) => Ok(Self {
                core,
                policy: PhantomData,
                profile,
            }),
            Err(error) => Err(error),
        }
    }

    /// Returns a stable snapshot borrowing the ring until the snapshot drops.
    pub const fn snapshot(&self) -> DeferredSnapshot<'_, 'a, CAPACITY, HORIZONS, D, LAGS, O, C, S> {
        DeferredSnapshot { engine: self }
    }

    /// Changes horizon lengths transactionally while retaining samples (no-op when unchanged);
    /// returns [`Error::InvalidConfiguration`] or [`Error::Overflow`] on epoch/revision exhaustion.
    pub const fn reconfigure(
        &mut self,
        horizons: [usize; HORIZONS],
    ) -> Result<Reconfiguration, Error> {
        match self.core.prepare_reconfigure(horizons) {
            Ok(Some(prepared)) => {
                self.core.commit_reconfigure(prepared);
                Ok(Reconfiguration {
                    changed: true,
                    configuration_epoch: self.core.configuration_epoch,
                    revision: self.core.revision,
                })
            }
            Ok(None) => Ok(Reconfiguration {
                changed: false,
                configuration_epoch: self.core.configuration_epoch,
                revision: self.core.revision,
            }),
            Err(error) => Err(error),
        }
    }

    /// Logically clears retained samples while preserving configuration (no-op when empty);
    /// returns [`Error::Overflow`] if `revision` would overflow.
    pub const fn reset(&mut self) -> Result<RollingReset, Error> {
        self.core.reset()
    }

    /// Returns observable lifecycle state.
    pub const fn status(&self) -> RollingStatus<C> {
        self.core.status()
    }

    /// Returns current work and dimensions for horizon `horizon`, or `None` if out of range.
    pub const fn horizon_requirements(&self, horizon: usize) -> Option<HorizonRequirements> {
        horizon_requirements(&self.core, &self.profile, horizon)
    }

    /// Returns static storage and maximum work dimensions.
    pub const fn requirements(&self) -> RollingRequirements {
        requirements::<Self, D, CAPACITY, HORIZONS, S>(
            RollingPersonality::Deferred,
            size_of::<DeferredWorkspace<D, LAGS, S>>(),
            0,
            0,
        )
    }

    /// Returns the immutable feature configuration.
    pub const fn profile(&self) -> &RollingProfile<D, LAGS, S> {
        &self.profile
    }

    /// Returns configured rectangular suffix lengths by horizon index.
    pub const fn horizons(&self) -> &[usize; HORIZONS] {
        &self.core.horizons
    }
}

c0nst::c0nst! {
    impl<
        const CAPACITY: usize,
        const HORIZONS: usize,
        D: Distribution<S>,
        const LAGS: usize,
        O: OverflowPolicy,
        C: CounterWord,
        S: WindowWord,
    > DeferredRolling<'_, CAPACITY, HORIZONS, D, LAGS, O, C, S>
    {
        /// Returns the complete machine-readable rolling semantic description.
        pub c0nst fn descriptor(&self) -> RollingProfileDescriptor<'_, S>
        where
            D: [c0nst] Distribution<S>,
        {
            descriptor::<D, CAPACITY, LAGS, S>(
                C::BITS,
                RollingPersonality::Deferred,
                &self.core.horizons,
                &self.profile,
            )
        }

        /// Appends one sample transactionally in constant time; returns [`Error::Overflow`] on
        /// checked `samples_seen` or `revision` exhaustion.
        #[allow(clippy::question_mark)]
        pub c0nst fn update(&mut self, sample: S) -> Result<(), Error>
        where
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
        {
            let prepared = match self.core.prepare_update::<O>() {
                Ok(prepared) => prepared,
                Err(error) => return Err(error),
            };
            self.core.commit_update(sample, prepared);
            Ok(())
        }

        /// Evaluates `horizon` transactionally into `workspace`, leaving `workspace` unchanged on
        /// [`Error::InvalidConfiguration`] (out-of-range horizon) or [`Error::CapacityExceeded`]
        /// (categorical overflow).
        #[allow(clippy::question_mark)]
        pub c0nst fn evaluate<'w>(
            &self,
            horizon: usize,
            workspace: &'w mut DeferredWorkspace<D, LAGS, S>,
        ) -> Result<HorizonResult<'w, D, LAGS, S>, Error>
        where
            D: [c0nst] Distribution<S>,
            S: [c0nst] WindowWord,
            S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
            S::Sum: [c0nst] SumOps<S::SquareSum, S::Mean>,
        {
            let Some(view) = self.core.view(horizon) else {
                return Err(Error::InvalidConfiguration);
            };
            let state = match evaluate(
                self.profile.threshold,
                &self.profile.distribution,
                &self.profile.selected_lags,
                view.run(),
            ) {
                Ok(state) => state,
                Err(error) => return Err(error),
            };
            workspace.distribution = self.profile.distribution;
            workspace.state = state;
            Ok(result(&workspace.distribution, &workspace.state))
        }
    }
}

/// Stable borrowed snapshot of a [`DeferredRolling`] engine's ring.
pub struct DeferredSnapshot<
    'a,
    'storage,
    const CAPACITY: usize,
    const HORIZONS: usize,
    D: Distribution<S>,
    const LAGS: usize,
    O,
    C,
    S: WindowWord,
> {
    engine: &'a DeferredRolling<'storage, CAPACITY, HORIZONS, D, LAGS, O, C, S>,
}

impl<
    const CAPACITY: usize,
    const HORIZONS: usize,
    D: Distribution<S>,
    const LAGS: usize,
    O,
    C,
    S: WindowWord,
> Clone for DeferredSnapshot<'_, '_, CAPACITY, HORIZONS, D, LAGS, O, C, S>
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<
    const CAPACITY: usize,
    const HORIZONS: usize,
    D: Distribution<S>,
    const LAGS: usize,
    O,
    C,
    S: WindowWord,
> Copy for DeferredSnapshot<'_, '_, CAPACITY, HORIZONS, D, LAGS, O, C, S>
{
}

impl<
    'a,
    const CAPACITY: usize,
    const HORIZONS: usize,
    D: Distribution<S>,
    const LAGS: usize,
    O: OverflowPolicy,
    C: CounterWord,
    S: WindowWord,
> DeferredSnapshot<'a, '_, CAPACITY, HORIZONS, D, LAGS, O, C, S>
{
    /// Returns lifecycle state at the snapshot borrow.
    pub const fn status(&self) -> RollingStatus<C> {
        self.engine.status()
    }

    /// Returns a chronological raw view of horizon `index`, or `None` if out of range.
    pub const fn horizon_view(&self, index: usize) -> Option<HorizonView<'a, CAPACITY, S>> {
        self.engine.core.view(index)
    }
}

/// Eager exact rolling engine maintaining cached results for every configured horizon on each update.
pub struct EagerRolling<
    'a,
    const CAPACITY: usize,
    const HORIZONS: usize,
    D: Distribution<S>,
    const LAGS: usize,
    O,
    C,
    S: WindowWord,
> {
    core: RingCore<'a, CAPACITY, HORIZONS, C, S>,
    policy: PhantomData<fn() -> O>,
    profile: RollingProfile<D, LAGS, S>,
    cache: [HorizonState<D::State, LAGS, S>; HORIZONS],
}

impl<
    'a,
    const CAPACITY: usize,
    const HORIZONS: usize,
    D: Distribution<S>,
    const LAGS: usize,
    O: OverflowPolicy,
    C: CounterWord,
    S: WindowWord,
> EagerRolling<'a, CAPACITY, HORIZONS, D, LAGS, O, C, S>
{
    /// Creates an empty eager engine borrowing `storage` (invalid `CAPACITY`, `HORIZONS`, or distribution counter width fails at compile time; invalid horizons or lags return [`Error::InvalidConfiguration`]).
    pub const fn new(
        storage: &'a mut [S; CAPACITY],
        horizons: [usize; HORIZONS],
        profile: RollingProfile<D, LAGS, S>,
    ) -> Result<Self, Error> {
        const {
            assert!(
                distribution::rolling_counter_holds(
                    <D as crate::sealed::RollingDistribution<S>>::COUNTER_BITS,
                    CAPACITY,
                ),
                "the distribution's counter word cannot count a full ring"
            )
        };
        if let Err(error) = validate_lags::<CAPACITY, LAGS>(&profile.selected_lags) {
            return Err(error);
        }
        let empty = empty_state::<S, D, LAGS>(&profile.selected_lags);
        match RingCore::new(storage, horizons) {
            Ok(core) => Ok(Self {
                core,
                policy: PhantomData,
                profile,
                cache: [empty; HORIZONS],
            }),
            Err(error) => Err(error),
        }
    }

    /// Returns a stable snapshot of raw ring views and cached horizon results.
    pub const fn snapshot(&self) -> EagerSnapshot<'_, 'a, CAPACITY, HORIZONS, D, LAGS, O, C, S> {
        EagerSnapshot { engine: self }
    }

    /// Logically clears the ring and every cached horizon (no-op when empty); returns
    /// [`Error::Overflow`] if `revision` would overflow.
    pub const fn reset(&mut self) -> Result<RollingReset, Error> {
        match self.core.reset() {
            Ok(reset) => {
                if reset.changed {
                    let empty = empty_state::<S, D, LAGS>(&self.profile.selected_lags);
                    self.cache = [empty; HORIZONS];
                }
                Ok(reset)
            }
            Err(error) => Err(error),
        }
    }

    /// Returns observable lifecycle state.
    pub const fn status(&self) -> RollingStatus<C> {
        self.core.status()
    }

    /// Returns current work and dimensions for horizon `horizon`, or `None` if out of range.
    pub const fn horizon_requirements(&self, horizon: usize) -> Option<HorizonRequirements> {
        horizon_requirements(&self.core, &self.profile, horizon)
    }

    /// Returns static storage and maximum work dimensions.
    pub const fn requirements(&self) -> RollingRequirements {
        // Valid engines satisfy `HORIZONS <= CAPACITY <= 256` and `LAGS <= CAPACITY`, so
        // `maximum_eager_update_reads <= 256 * 66_304 = 16_973_824 << u32::MAX`.
        let mut maximum_eager_update_reads = 0_u32;
        let mut index = 0_usize;
        while index < HORIZONS {
            let evaluation =
                work_bounded::<S, D, LAGS>(self.core.horizons[index], &self.profile.selected_lags);
            maximum_eager_update_reads += evaluation.total_sample_reads;
            index += 1;
        }
        requirements::<Self, D, CAPACITY, HORIZONS, S>(
            RollingPersonality::Eager,
            0,
            size_of::<[HorizonState<D::State, LAGS, S>; HORIZONS]>(),
            maximum_eager_update_reads,
        )
    }

    /// Returns the immutable feature configuration.
    pub const fn profile(&self) -> &RollingProfile<D, LAGS, S> {
        &self.profile
    }

    /// Returns configured rectangular suffix lengths by horizon index.
    pub const fn horizons(&self) -> &[usize; HORIZONS] {
        &self.core.horizons
    }
}

c0nst::c0nst! {
    impl<
        const CAPACITY: usize,
        const HORIZONS: usize,
        D: Distribution<S>,
        const LAGS: usize,
        O: OverflowPolicy,
        C: CounterWord,
        S: WindowWord,
    > EagerRolling<'_, CAPACITY, HORIZONS, D, LAGS, O, C, S>
    {
        /// Returns the complete machine-readable rolling semantic description.
        pub c0nst fn descriptor(&self) -> RollingProfileDescriptor<'_, S>
        where
            D: [c0nst] Distribution<S>,
        {
            descriptor::<D, CAPACITY, LAGS, S>(
                C::BITS,
                RollingPersonality::Eager,
                &self.core.horizons,
                &self.profile,
            )
        }

        /// Evaluates every prospective horizon, then commits the ring and caches transactionally;
        /// returns [`Error::Overflow`] (counter/revision exhaustion) or [`Error::CapacityExceeded`]
        /// (categorical overflow) with all state preserved.
        #[allow(clippy::question_mark)]
        pub c0nst fn update(&mut self, sample: S) -> Result<(), Error>
        where
            D: [c0nst] Distribution<S>,
            O: [c0nst] OverflowPolicy,
            C: [c0nst] CounterWord,
            S: [c0nst] WindowWord,
            S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
            S::Sum: [c0nst] SumOps<S::SquareSum, S::Mean>,
        {
            let prepared = match self.core.prepare_update::<O>() {
                Ok(prepared) => prepared,
                Err(error) => return Err(error),
            };
            let empty = empty_state::<S, D, LAGS>(&self.profile.selected_lags);
            let mut prospective = [empty; HORIZONS];
            let mut horizon = 0_usize;
            while horizon < HORIZONS {
                let configured = self.core.horizons[horizon];
                let run = self.core.prospective_run(sample, configured);
                if let Err(error) = evaluate_into(
                    self.profile.threshold,
                    &self.profile.distribution,
                    &self.profile.selected_lags,
                    run,
                    &mut prospective[horizon],
                ) {
                    return Err(error);
                }
                horizon += 1;
            }
            self.core.commit_update(sample, prepared);
            self.cache = prospective;
            Ok(())
        }

        /// Re-evaluates and commits a new horizon array transactionally while retaining samples
        /// (no-op when unchanged); returns [`Error::InvalidConfiguration`], [`Error::Overflow`],
        /// or [`Error::CapacityExceeded`] with all state preserved.
        #[allow(clippy::question_mark)]
        pub c0nst fn reconfigure(
            &mut self,
            horizons: [usize; HORIZONS],
        ) -> Result<Reconfiguration, Error>
        where
            D: [c0nst] Distribution<S>,
            S: [c0nst] WindowWord,
            S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
            S::Sum: [c0nst] SumOps<S::SquareSum, S::Mean>,
        {
            let prepared = match self.core.prepare_reconfigure(horizons) {
                Ok(Some(prepared)) => prepared,
                Ok(None) => {
                    return Ok(Reconfiguration {
                        changed: false,
                        configuration_epoch: self.core.configuration_epoch,
                        revision: self.core.revision,
                    });
                }
                Err(error) => return Err(error),
            };
            let empty = empty_state::<S, D, LAGS>(&self.profile.selected_lags);
            let mut prospective = [empty; HORIZONS];
            let mut horizon = 0_usize;
            while horizon < HORIZONS {
                let configured = prepared.horizons[horizon];
                let len = if configured < self.core.retained_len {
                    configured
                } else {
                    self.core.retained_len
                };
                let run = self.core.view_length(len).run();
                if let Err(error) = evaluate_into(
                    self.profile.threshold,
                    &self.profile.distribution,
                    &self.profile.selected_lags,
                    run,
                    &mut prospective[horizon],
                ) {
                    return Err(error);
                }
                horizon += 1;
            }
            self.core.commit_reconfigure(prepared);
            self.cache = prospective;
            Ok(Reconfiguration {
                changed: true,
                configuration_epoch: self.core.configuration_epoch,
                revision: self.core.revision,
            })
        }
    }
}

/// Stable borrowed snapshot of raw ring views and eager horizon caches.
pub struct EagerSnapshot<
    'a,
    'storage,
    const CAPACITY: usize,
    const HORIZONS: usize,
    D: Distribution<S>,
    const LAGS: usize,
    O,
    C,
    S: WindowWord,
> {
    engine: &'a EagerRolling<'storage, CAPACITY, HORIZONS, D, LAGS, O, C, S>,
}

impl<
    const CAPACITY: usize,
    const HORIZONS: usize,
    D: Distribution<S>,
    const LAGS: usize,
    O,
    C,
    S: WindowWord,
> Clone for EagerSnapshot<'_, '_, CAPACITY, HORIZONS, D, LAGS, O, C, S>
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<
    const CAPACITY: usize,
    const HORIZONS: usize,
    D: Distribution<S>,
    const LAGS: usize,
    O,
    C,
    S: WindowWord,
> Copy for EagerSnapshot<'_, '_, CAPACITY, HORIZONS, D, LAGS, O, C, S>
{
}

impl<
    'a,
    const CAPACITY: usize,
    const HORIZONS: usize,
    D: Distribution<S>,
    const LAGS: usize,
    O: OverflowPolicy,
    C: CounterWord,
    S: WindowWord,
> EagerSnapshot<'a, '_, CAPACITY, HORIZONS, D, LAGS, O, C, S>
{
    /// Returns lifecycle state at the snapshot borrow.
    pub const fn status(&self) -> RollingStatus<C> {
        self.engine.status()
    }

    /// Returns a chronological raw view of horizon `index`, or `None` if out of range.
    pub const fn horizon_view(&self, index: usize) -> Option<HorizonView<'a, CAPACITY, S>> {
        self.engine.core.view(index)
    }
}

c0nst::c0nst! {
    impl<
        'a,
        const CAPACITY: usize,
        const HORIZONS: usize,
        D: Distribution<S>,
        const LAGS: usize,
        O: OverflowPolicy,
        C: CounterWord,
        S: WindowWord,
    > EagerSnapshot<'a, '_, CAPACITY, HORIZONS, D, LAGS, O, C, S>
    {
        /// Returns one cached exact horizon result, or `None` if `index` is out of range.
        pub c0nst fn horizon(&self, index: usize) -> Option<HorizonResult<'a, D, LAGS, S>>
        where
            D: [c0nst] Distribution<S>,
        {
            if index >= HORIZONS {
                return None;
            }
            Some(result(
                &self.engine.profile.distribution,
                &self.engine.cache[index],
            ))
        }
    }
}

c0nst::c0nst! {
    c0nst fn result<'a, D: [c0nst] Distribution<S>, const LAGS: usize, S: WindowWord>(
        distribution: &D,
        state: &'a HorizonState<D::State, LAGS, S>,
    ) -> HorizonResult<'a, D, LAGS, S> {
        HorizonResult {
            scalars: state.scalars,
            distribution: distribution
                .snapshot(&state.distribution, crate::sealed::Internal::new()),
            lags: &state.lags,
        }
    }
}

const fn horizon_requirements<
    D: Distribution<S>,
    const CAPACITY: usize,
    const HORIZONS: usize,
    const LAGS: usize,
    C: CounterWord,
    S: WindowWord,
>(
    core: &RingCore<'_, CAPACITY, HORIZONS, C, S>,
    profile: &RollingProfile<D, LAGS, S>,
    horizon: usize,
) -> Option<HorizonRequirements> {
    if horizon >= HORIZONS {
        return None;
    }
    let configured_samples = core.horizons[horizon];
    let current_samples = if configured_samples < core.retained_len {
        configured_samples
    } else {
        core.retained_len
    };
    let evaluation = work_bounded::<S, D, LAGS>(current_samples, &profile.selected_lags);
    Some(HorizonRequirements {
        horizon,
        configured_samples,
        current_samples,
        evaluation,
        state_bytes: size_of::<HorizonState<D::State, LAGS, S>>(),
        result_bytes: size_of::<HorizonResult<'_, D, LAGS, S>>(),
    })
}

c0nst::c0nst! {
    c0nst fn descriptor<
        'a,
        D: [c0nst] Distribution<S>,
        const CAPACITY: usize,
        const LAGS: usize,
        S: WindowWord,
    >(
        samples_seen_counter_bits: u32,
        personality: RollingPersonality,
        horizons: &'a [usize],
        profile: &'a RollingProfile<D, LAGS, S>,
    ) -> RollingProfileDescriptor<'a, S> {
        RollingProfileDescriptor {
            profile: const { rolling_window_descriptor::<S>() },
            personality,
            capacity: CAPACITY,
            horizons,
            threshold: profile.threshold,
            selected_lags: &profile.selected_lags,
            distribution: D::KIND,
            distribution_slots: D::BUCKET_SLOTS,
            distribution_bounds: profile.distribution.linear_bounds(),
            distribution_counter_bits: D::COUNTER_BITS,
            samples_seen_counter_bits,
        }
    }
}

const fn requirements<
    Engine,
    D: Distribution<S>,
    const CAPACITY: usize,
    const HORIZONS: usize,
    S: WindowWord,
>(
    personality: RollingPersonality,
    workspace_bytes: usize,
    cache_bytes: usize,
    maximum_eager_update_reads: u32,
) -> RollingRequirements {
    RollingRequirements {
        personality,
        capacity: CAPACITY,
        horizons: HORIZONS,
        ring_bytes: size_of::<[S; CAPACITY]>(),
        engine_bytes: size_of::<Engine>(),
        workspace_bytes,
        cache_bytes,
        distribution: D::KIND,
        distribution_slots: D::BUCKET_SLOTS,
        maximum_eager_update_reads,
    }
}

const fn validate_configuration<const CAPACITY: usize, const HORIZONS: usize>(
    horizons: &[usize; HORIZONS],
) -> Result<(), Error> {
    let mut previous = 0_usize;
    let mut index = 0_usize;
    while index < HORIZONS {
        let horizon = horizons[index];
        if horizon == 0 || horizon > CAPACITY || (index > 0 && horizon <= previous) {
            return Err(Error::InvalidConfiguration);
        }
        previous = horizon;
        index += 1;
    }
    Ok(())
}

const fn validate_lags<const CAPACITY: usize, const LAGS: usize>(
    lags: &[u8; LAGS],
) -> Result<(), Error> {
    let mut index = 0_usize;
    while index < LAGS {
        if (lags[index] as usize) >= CAPACITY {
            return Err(Error::InvalidConfiguration);
        }
        index += 1;
    }
    Ok(())
}

const fn lags_are_strictly_increasing<const LAGS: usize>(lags: &[u8; LAGS]) -> bool {
    let mut previous = 0_u8;
    let mut index = 0_usize;
    while index < LAGS {
        let lag = lags[index];
        if index > 0 && lag <= previous {
            return false;
        }
        previous = lag;
        index += 1;
    }
    true
}

const fn horizons_equal<const HORIZONS: usize>(
    left: &[usize; HORIZONS],
    right: &[usize; HORIZONS],
) -> bool {
    let mut index = 0_usize;
    while index < HORIZONS {
        if left[index] != right[index] {
            return false;
        }
        index += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    extern crate alloc;

    use alloc::collections::{BTreeMap, VecDeque};
    use alloc::vec::Vec;

    use const_fixed::types::extra::{U4, U8, U16};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};

    use super::{
        DeferredRolling, DeferredWorkspace, EagerRolling, LagAutocorrelation,
        MAX_PROVEN_ROLLING_SAMPLES, RollingPersonality, RollingScalars, SelectedLag,
        categorical_rolling_profile, linear_rolling_profile, linear_rolling_profile_with,
        power_of_two_rolling_profile, rolling_capacities_are_valid, scalar_rolling_profile,
    };
    use crate::distribution::BucketView;
    use crate::histogram::{ConstBounds, ConstFixedBounds, HistogramBounds, PrecomputedBounds};
    use crate::online::PowerOfTwoHistogram;
    use crate::policy::{Checked, Saturating};
    use crate::rolling::distribution::RollingDistributionKind;
    use crate::sample::WindowWord;
    use crate::sealed::{SquareSumOps, SumOps};
    use crate::view::SampleView;
    use crate::{Error, Quality};

    fn collect_view<S: Copy + core::fmt::Debug + PartialEq, V: SampleView<S> + ?Sized>(
        view: &V,
    ) -> Vec<S> {
        let mut out = Vec::with_capacity(view.len());
        for i in 0..view.len() {
            out.push(view.sample(i).expect("in-range sample"));
        }
        assert_eq!(view.sample(view.len()), None);
        out
    }

    fn suffix<S: Copy>(model: &VecDeque<S>, horizon: usize) -> Vec<S> {
        let skip = model.len().saturating_sub(horizon);
        model.iter().skip(skip).copied().collect()
    }

    fn assert_scalars_against_i128<S: WindowWord>(
        actual: Option<RollingScalars<S>>,
        samples: &[S],
        threshold: S,
    ) {
        if samples.is_empty() {
            assert_eq!(actual, None);
            return;
        }
        let sc = actual.expect("non-empty");
        let n = samples.len() as i128;
        assert_eq!(sc.samples.get(), samples.len() as u32);
        let raw: Vec<i128> = samples.iter().map(|s| i128::from(s.to_i64())).collect();
        let min_v = *samples.iter().min().unwrap();
        let max_v = *samples.iter().max().unwrap();
        assert_eq!((sc.extrema.minimum, sc.extrema.maximum), (min_v, max_v));

        let sum: i128 = raw.iter().sum();
        let sum_sq: u128 = raw.iter().map(|&x| (x * x) as u128).sum();
        assert_eq!(sc.sum.to_i128(), sum);
        assert_eq!(sc.sum_of_squares.to_u128(), sum_sq);

        let var_num = (n as u128) * sum_sq - (sum.unsigned_abs() * sum.unsigned_abs());
        assert_eq!(sc.population_variance.numerator.to_u128(), var_num);
        assert_eq!(sc.population_variance.denominator.get(), (n * n) as u64);

        let mut abs_sum = 0_u64;
        let mut crossings = 0_u32;
        let mut rising = 0_u32;
        let mut falling = 0_u32;
        for w in samples.windows(2) {
            abs_sum +=
                (i128::from(w[1].to_i64()) - i128::from(w[0].to_i64())).unsigned_abs() as u64;
            let a = w[0] >= threshold;
            let b = w[1] >= threshold;
            if a != b {
                crossings += 1;
                if b {
                    rising += 1;
                } else {
                    falling += 1;
                }
            }
        }
        assert_eq!(sc.differences.differences, (samples.len() - 1) as u32);
        assert_eq!(sc.differences.absolute_sum, abs_sum);
        if samples.len() >= 2 {
            let ma = sc.differences.mean_absolute.expect("at least 2 samples");
            assert_eq!(ma.numerator, abs_sum);
            assert_eq!(ma.denominator.get(), (samples.len() - 1) as u64);
        } else {
            assert_eq!(sc.differences.mean_absolute, None);
        }
        assert_eq!(
            (
                sc.crossings.threshold,
                sc.crossings.crossings,
                sc.crossings.rising,
                sc.crossings.falling
            ),
            (threshold, crossings, rising, falling)
        );

        let mut prefix = 0_u32;
        let mut prefix_open = true;
        let mut run = 0_u32;
        let mut longest = 0_u32;
        for &s in samples {
            if s > threshold {
                run += 1;
                longest = longest.max(run);
                if prefix_open {
                    prefix += 1;
                }
            } else {
                prefix_open = false;
                run = 0;
            }
        }
        assert_eq!(
            (
                sc.runs.threshold,
                sc.runs.prefix,
                sc.runs.suffix,
                sc.runs.longest
            ),
            (threshold, prefix, run, longest)
        );

        if samples.len() < 2 {
            assert_eq!(sc.trend, None);
        } else {
            let trend = sc.trend.expect("at least 2 samples");
            let weighted: i128 = raw.iter().enumerate().map(|(i, &x)| (i as i128) * x).sum();
            let sum_i = n * (n - 1) / 2;
            let sum_i2 = n * (n - 1) * (2 * n - 1) / 6;
            let denom = n * sum_i2 - sum_i * sum_i;
            assert_eq!(
                i128::from(trend.slope.numerator),
                n * weighted - sum_i * sum
            );
            assert_eq!(i128::from(trend.slope.denominator.get()), denom);
            assert_eq!(
                i128::from(trend.intercept.numerator),
                sum * sum_i2 - sum_i * weighted
            );
            assert_eq!(i128::from(trend.intercept.denominator.get()), denom);
        }
        assert_eq!(sc.quality, Quality::Complete);
    }

    fn assert_lags_against_i128<S: WindowWord, const LAGS: usize>(
        actual: &[SelectedLag<S>; LAGS],
        samples: &[S],
        configured: [u8; LAGS],
    ) where
        super::RollingProductSum<S>: Into<i128>,
    {
        let raw: Vec<i128> = samples.iter().map(|s| i128::from(s.to_i64())).collect();
        let n = raw.len() as i128;
        let sum: i128 = raw.iter().sum();
        let centered: Vec<i128> = raw.iter().map(|&x| n * x - sum).collect();
        let energy: u128 = centered.iter().map(|&c| (c * c) as u128).sum();

        for (slot, &lag) in actual.iter().zip(configured.iter()) {
            assert_eq!(slot.lag, lag);
            let lag_usize = usize::from(lag);
            if lag_usize >= raw.len() {
                assert_eq!(slot.pairs, 0);
                assert_eq!(slot.covariance, None);
                assert_eq!(slot.autocorrelation, LagAutocorrelation::InsufficientPairs);
                continue;
            }
            let pairs = raw.len() - lag_usize;
            assert_eq!(slot.pairs, pairs as u32);
            let prod: i128 = (0..pairs)
                .map(|i| centered[i] * centered[i + lag_usize])
                .sum();
            assert_eq!(slot.centered_product_sum.into(), prod);
            let cov = slot.covariance.expect("at least one pair");
            assert_eq!(cov.numerator.into(), prod);
            assert_eq!(i128::from(cov.denominator.get()), n * n * (pairs as i128));
            match (prod.unsigned_abs() << 30).checked_div(energy) {
                None => assert_eq!(slot.autocorrelation, LagAutocorrelation::ZeroVariance),
                Some(mag) => {
                    let mag = mag as i32;
                    let expected_q30 = if prod < 0 { -mag } else { mag };
                    assert_eq!(
                        slot.autocorrelation,
                        LagAutocorrelation::Defined {
                            value_q30: expected_q30,
                            quality: Quality::Approximate,
                        }
                    );
                }
            }
        }
    }

    fn verify_word<S: WindowWord>()
    where
        super::RollingProductSum<S>: Into<i128>,
    {
        const CAP: usize = 12;
        let (min_i, max_i) = (S::MIN.to_i64(), S::MAX.to_i64());
        let span = max_i - min_i;
        let mid = S::try_from_i64(min_i + span / 2).unwrap();
        let q1 = S::try_from_i64(min_i + span / 4).unwrap();
        let q3 = S::try_from_i64(max_i - span / 4).unwrap();
        let bounds = HistogramBounds::new(q1, q3).unwrap();
        let stream = [
            S::MIN,
            q1,
            mid,
            mid,
            q3,
            S::MAX,
            S::MAX,
            mid,
            q1,
            S::MIN,
            mid,
            q3,
            S::MAX,
            S::MIN,
            q1,
            q3,
            mid,
            mid,
        ];
        let horizons = [1, 4, 12];
        let lags = [0, 1, 3];

        // 1. Eager vs Deferred + independent i128 VecDeque oracle (LinearHistogram).
        let lin_profile = linear_rolling_profile::<4, 3, u8, S>(mid, bounds, lags).unwrap();
        assert_eq!(lin_profile.threshold(), mid);
        assert_eq!(*lin_profile.selected_lags(), lags);
        assert_eq!(
            lin_profile.distribution_kind(),
            RollingDistributionKind::Linear
        );
        let mut ring_d = [S::ZERO; CAP];
        let mut ring_e = [S::ZERO; CAP];
        let mut deferred = DeferredRolling::<CAP, 3, _, 3, Checked, u32, S>::new(
            &mut ring_d,
            horizons,
            lin_profile,
        )
        .unwrap();
        let mut eager =
            EagerRolling::<CAP, 3, _, 3, Checked, u32, S>::new(&mut ring_e, horizons, lin_profile)
                .unwrap();
        let mut ws = DeferredWorkspace::new(&lin_profile);
        assert_eq!(ws.snapshot().scalars, None);
        let empty_res = deferred.evaluate(0, &mut ws).unwrap();
        assert_scalars_against_i128(empty_res.scalars, &[], mid);
        assert_lags_against_i128(empty_res.lags, &[], lags);

        let mut model = VecDeque::new();
        for &sample in &stream {
            deferred.update(sample).unwrap();
            eager.update(sample).unwrap();
            if model.len() == CAP {
                model.pop_front();
            }
            model.push_back(sample);

            assert_eq!(deferred.status(), eager.status());
            assert_eq!(deferred.snapshot().status(), eager.snapshot().status());
            for (h_idx, &h_len) in horizons.iter().enumerate() {
                let expected = suffix(&model, h_len);
                let d_view = deferred.snapshot().horizon_view(h_idx).unwrap();
                let e_view = eager.snapshot().horizon_view(h_idx).unwrap();
                assert_eq!(collect_view(&d_view), expected);
                assert_eq!(collect_view(&e_view), expected);

                let d_res = deferred.evaluate(h_idx, &mut ws).unwrap();
                let e_snap = eager.snapshot();
                assert_eq!(d_res, e_snap.horizon(h_idx).unwrap());
                assert_scalars_against_i128(d_res.scalars, &expected, mid);
                assert_lags_against_i128(d_res.lags, &expected, lags);
                assert_eq!(d_res.distribution.samples(), expected.len() as u8);
                assert_eq!(ws.snapshot(), e_snap.horizon(h_idx).unwrap());
            }
        }

        // 2. PowerOfTwo and ExactCategorical parity against deferred + independent oracles across wrap.
        let pow_profile = power_of_two_rolling_profile::<4, 2, u8, S>(mid, [0, 2]).unwrap();
        let mut ring_pd = [S::ZERO; 6];
        let mut ring_pe = [S::ZERO; 6];
        let mut deferred_p =
            DeferredRolling::<6, 2, _, 2, Checked, u32, S>::new(&mut ring_pd, [2, 6], pow_profile)
                .unwrap();
        let mut eager_p =
            EagerRolling::<6, 2, _, 2, Checked, u32, S>::new(&mut ring_pe, [2, 6], pow_profile)
                .unwrap();
        let mut ws_p = DeferredWorkspace::new(&pow_profile);
        let mut model_p = VecDeque::new();
        for &sample in &stream[..10] {
            deferred_p.update(sample).unwrap();
            eager_p.update(sample).unwrap();
            if model_p.len() == 6 {
                model_p.pop_front();
            }
            model_p.push_back(sample);
            for (h_idx, &h_len) in [2_usize, 6].iter().enumerate() {
                let d_res = deferred_p.evaluate(h_idx, &mut ws_p).unwrap();
                assert_eq!(d_res, eager_p.snapshot().horizon(h_idx).unwrap());
                let mut oracle = PowerOfTwoHistogram::<4, Checked, u8, S>::new();
                for x in suffix(&model_p, h_len) {
                    oracle.update(x).unwrap();
                }
                assert_eq!(d_res.distribution, oracle.snapshot());
            }
        }

        let cat_profile = categorical_rolling_profile::<5, 1, u8, S>(mid, [1]).unwrap();
        let mut ring_cd = [S::ZERO; 6];
        let mut ring_ce = [S::ZERO; 6];
        let mut deferred_c =
            DeferredRolling::<6, 1, _, 1, Checked, u32, S>::new(&mut ring_cd, [6], cat_profile)
                .unwrap();
        let mut eager_c =
            EagerRolling::<6, 1, _, 1, Checked, u32, S>::new(&mut ring_ce, [6], cat_profile)
                .unwrap();
        let mut ws_c = DeferredWorkspace::new(&cat_profile);
        let mut model_c = VecDeque::new();
        for &sample in &stream[..10] {
            deferred_c.update(sample).unwrap();
            eager_c.update(sample).unwrap();
            if model_c.len() == 6 {
                model_c.pop_front();
            }
            model_c.push_back(sample);
            let d_res = deferred_c.evaluate(0, &mut ws_c).unwrap();
            let e_snap = eager_c.snapshot();
            assert_eq!(d_res, e_snap.horizon(0).unwrap());
            let mut oracle = BTreeMap::<S, u8>::new();
            for x in &model_c {
                *oracle.entry(*x).or_insert(0) += 1;
            }
            let csnap = d_res.distribution;
            assert_eq!(csnap.samples(), model_c.len() as u8);
            assert_eq!(csnap.occupied, oracle.len());
            for (idx, (&val, &cnt)) in oracle.iter().enumerate() {
                let entry = csnap.category(idx).unwrap();
                assert_eq!((entry.value, entry.count.get()), (val, cnt));
            }
        }
    }

    #[test]
    fn every_window_word_matches_independent_i128_oracle() {
        verify_word::<i8>();
        verify_word::<i16>();
        verify_word::<i32>();
        verify_word::<u8>();
        verify_word::<u16>();
        verify_word::<u32>();
        verify_word::<FixedI8<U4>>();
        verify_word::<FixedI16<U8>>();
        verify_word::<FixedI32<U16>>();
        verify_word::<FixedU8<U4>>();
        verify_word::<FixedU16<U8>>();
        verify_word::<FixedU32<U16>>();
    }

    #[test]
    fn lifecycle_reconfigure_reset_saturation_and_transactional_rollbacks_hold() {
        let profile = scalar_rolling_profile(0_i16, [0, 1]).unwrap();
        let mut ring_d = [11_i16, 22, 33, 44];
        let mut deferred =
            DeferredRolling::<4, 2, _, 2, Checked, u64, i16>::new(&mut ring_d, [2, 4], profile)
                .unwrap();
        assert_eq!(deferred.profile(), &profile);
        assert_eq!(*deferred.horizons(), [2, 4]);
        assert!(deferred.snapshot().horizon_view(2).is_none());
        fn cloned<T: Clone>(value: &T) -> T {
            value.clone()
        }
        let d_snap_copy = deferred.snapshot();
        let d_snap_clone = cloned(&d_snap_copy);
        assert_eq!(d_snap_copy.status(), d_snap_clone.status());
        let mut ws = DeferredWorkspace::new(&profile);
        let ws_clone = ws.clone();
        assert_eq!(ws, ws_clone);
        assert_eq!(
            deferred.evaluate(2, &mut ws),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(deferred.horizon_requirements(2), None);

        let d_req = deferred.requirements();
        assert_eq!(d_req.personality, RollingPersonality::Deferred);
        assert_eq!(d_req.capacity, 4);
        assert_eq!(d_req.horizons, 2);
        assert_eq!(d_req.ring_bytes, core::mem::size_of::<[i16; 4]>());
        assert_eq!(
            d_req.engine_bytes,
            core::mem::size_of::<
                DeferredRolling<
                    '_,
                    4,
                    2,
                    super::distribution::NoDistribution,
                    2,
                    Checked,
                    u64,
                    i16,
                >,
            >()
        );
        assert_eq!(d_req.cache_bytes, 0);
        assert!(d_req.workspace_bytes > 0);
        assert_eq!(d_req.distribution, RollingDistributionKind::Disabled);
        assert_eq!(d_req.distribution_slots, 0);
        assert_eq!(d_req.maximum_eager_update_reads, 0);
        let h_req = deferred.horizon_requirements(0).unwrap();
        assert_eq!(
            (
                h_req.horizon,
                h_req.configured_samples,
                h_req.current_samples
            ),
            (0, 2, 0)
        );
        assert_eq!(
            profile.evaluation_work(MAX_PROVEN_ROLLING_SAMPLES + 1),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(
            profile.evaluation_work(2).unwrap().total_sample_reads,
            h_req.evaluation.total_sample_reads + 8
        );

        // Reset on empty is a no-op.
        let empty_reset = deferred.reset().unwrap();
        assert!(!empty_reset.changed);
        assert_eq!(empty_reset.cleared_samples, 0);

        // Reconfigure no-op vs change vs invalid.
        let noop_rec = deferred.reconfigure([2, 4]).unwrap();
        assert!(!noop_rec.changed);
        assert_eq!(noop_rec.configuration_epoch, 0);

        deferred.update(7).unwrap();
        assert_eq!(deferred.horizon_requirements(0).unwrap().current_samples, 1);
        let rec = deferred.reconfigure([1, 3]).unwrap();
        assert!(rec.changed);
        assert_eq!(rec.configuration_epoch, 1);
        assert_eq!(*deferred.horizons(), [1, 3]);
        deferred.update(8).unwrap();
        assert_eq!(deferred.horizon_requirements(0).unwrap().current_samples, 1);
        assert_eq!(
            std::format!("{:?}", deferred.snapshot().horizon_view(0).unwrap()),
            "[8]"
        );
        assert_eq!(
            std::format!("{:?}", deferred.snapshot().horizon_view(1).unwrap()),
            "[7, 8]"
        );
        for s in [9_i16, 10, 11] {
            deferred.update(s).unwrap();
        }
        assert_eq!(
            std::format!("{:?}", deferred.snapshot().horizon_view(0).unwrap()),
            "[11]"
        );
        assert_eq!(
            std::format!("{:?}", deferred.snapshot().horizon_view(1).unwrap()),
            "[9, 10, 11]"
        );
        assert_eq!(
            deferred.reconfigure([3, 3]),
            Err(Error::InvalidConfiguration)
        );

        let reset = deferred.reset().unwrap();
        assert!(reset.changed);
        assert_eq!(reset.cleared_samples, 4);
        assert_eq!(deferred.status().retained_samples, 0);
        assert_eq!(
            std::format!("{:?}", deferred.snapshot().horizon_view(0).unwrap()),
            "[]"
        );

        // Checked overflow on revision and u64 samples_seen preserves ring bit-identically.
        deferred.update(7).unwrap();
        deferred.core.revision = u64::MAX;
        let before_ring = *deferred.core.storage;
        let before_status = deferred.status();
        assert_eq!(deferred.update(8), Err(Error::Overflow));
        assert_eq!(deferred.reset(), Err(Error::Overflow));
        assert_eq!(*deferred.core.storage, before_ring);
        assert_eq!(deferred.status(), before_status);

        deferred.core.revision = 1;
        deferred.core.samples_seen = u64::MAX;
        assert_eq!(deferred.update(9), Err(Error::Overflow));
        assert_eq!(*deferred.core.storage, before_ring);

        deferred.core.samples_seen = u64::from(u32::MAX);
        deferred.update(10).unwrap();
        assert_eq!(deferred.status().samples_seen, u64::from(u32::MAX) + 1);

        // Saturating u8 samples_seen clamps quality while horizon values stay exact.
        let mut ring_sat = [0_i16; 4];
        let mut sat_engine =
            DeferredRolling::<4, 1, _, 2, Saturating, u8, i16>::new(&mut ring_sat, [4], profile)
                .unwrap();
        for i in 0..300_i16 {
            sat_engine.update(i).unwrap();
        }
        assert_eq!(sat_engine.status().samples_seen, 255);
        assert_eq!(sat_engine.status().quality, Quality::Saturated);
        let sat_res = sat_engine.evaluate(0, &mut ws).unwrap();
        let sat_sc = sat_res.scalars.unwrap();
        assert_eq!(sat_sc.sum, 296 + 297 + 298 + 299);
        assert_eq!(sat_sc.quality, Quality::Complete);

        // Eager reconfigure, categorical capacity rollback, and epoch/revision overflow rollbacks.
        let cat_profile = categorical_rolling_profile::<2, 1, u8, i16>(0, [0]).unwrap();
        let mut ring_e = [0_i16; 4];
        let mut eager =
            EagerRolling::<4, 2, _, 1, Checked, u64, i16>::new(&mut ring_e, [1, 2], cat_profile)
                .unwrap();
        assert_eq!(eager.profile(), &cat_profile);
        assert_eq!(*eager.horizons(), [1, 2]);
        assert_eq!(eager.snapshot().horizon(2), None);
        assert!(eager.snapshot().horizon_view(2).is_none());
        let e_req = eager.requirements();
        assert_eq!(e_req.personality, RollingPersonality::Eager);
        assert_eq!(e_req.ring_bytes, core::mem::size_of::<[i16; 4]>());
        assert!(e_req.engine_bytes > 0);
        assert!(e_req.cache_bytes > 0);
        assert_eq!(e_req.workspace_bytes, 0);
        assert_eq!(
            e_req.distribution,
            RollingDistributionKind::ExactCategorical
        );
        assert_eq!(e_req.distribution_slots, 2);
        assert_eq!(
            e_req.maximum_eager_update_reads,
            cat_profile.evaluation_work(1).unwrap().total_sample_reads
                + cat_profile.evaluation_work(2).unwrap().total_sample_reads
        );
        assert_eq!(eager.horizon_requirements(1).unwrap().configured_samples, 2);
        assert_eq!(eager.horizon_requirements(2), None);
        let e_snap_copy = eager.snapshot();
        let e_snap_clone = cloned(&e_snap_copy);
        assert_eq!(e_snap_copy.status(), e_snap_clone.status());

        // No-op reset and reconfigure on empty eager.
        assert!(!eager.reset().unwrap().changed);
        assert!(!eager.reconfigure([1, 2]).unwrap().changed);

        eager.update(1).unwrap();
        eager.update(2).unwrap();
        let prun = eager.core.prospective_run(99, 2);
        let mut pcursor = prun.cursor();
        assert_eq!(
            (pcursor.next(), pcursor.next(), pcursor.next()),
            (Some(2), Some(99), None)
        );
        assert_eq!(
            eager.snapshot().horizon(0).unwrap().distribution.samples(),
            1
        );
        assert_eq!(
            eager.snapshot().horizon(1).unwrap().distribution.samples(),
            2
        );
        // A third distinct sample fits length-2 horizon 1 (`[2, 3]`) but fails when expanded to length 3.
        eager.update(3).unwrap();
        let before_ring = *eager.core.storage;
        let before_cache = eager.cache;
        assert_eq!(eager.reconfigure([1, 3]), Err(Error::CapacityExceeded));
        assert_eq!(*eager.core.storage, before_ring);
        assert_eq!(eager.cache, before_cache);

        // Ring wrap evicts the oldest key and frees a category slot on DeferredRolling, while
        // DeferredRolling::evaluate preserves workspace bit-identically on categorical overflow.
        let mut ring_dc = [0_i16; 4];
        let mut dc = DeferredRolling::<4, 2, _, 1, Checked, u32, i16>::new(
            &mut ring_dc,
            [2, 3],
            cat_profile,
        )
        .unwrap();
        let mut ws_dc = DeferredWorkspace::new(&cat_profile);
        dc.update(10).unwrap();
        dc.update(20).unwrap();
        assert_eq!(
            dc.evaluate(0, &mut ws_dc).unwrap().distribution.samples(),
            2
        );
        let before_ws = ws_dc.clone();
        dc.update(30).unwrap();
        assert_eq!(dc.evaluate(1, &mut ws_dc), Err(Error::CapacityExceeded));
        assert_eq!(ws_dc, before_ws);
        // Horizon 0 (`[20, 30]`) has evicted `10` so a second distinct value succeeds.
        assert_eq!(
            dc.evaluate(0, &mut ws_dc)
                .unwrap()
                .distribution
                .category(0)
                .unwrap()
                .value,
            20
        );
        // Reusing one workspace across two distinct profiles of the same type updates distribution bounds.
        let lin_a =
            linear_rolling_profile::<4, 1, u8, i16>(0, HistogramBounds::new(0, 10).unwrap(), [0])
                .unwrap();
        let lin_b =
            linear_rolling_profile::<4, 1, u8, i16>(0, HistogramBounds::new(-50, 50).unwrap(), [0])
                .unwrap();
        let mut ring_ra = [0_i16; 2];
        let mut ring_rb = [0_i16; 2];
        let mut d_a =
            DeferredRolling::<2, 1, _, 1, Checked, u32, i16>::new(&mut ring_ra, [2], lin_a)
                .unwrap();
        let mut d_b =
            DeferredRolling::<2, 1, _, 1, Checked, u32, i16>::new(&mut ring_rb, [2], lin_b)
                .unwrap();
        d_a.update(5).unwrap();
        d_b.update(-25).unwrap();
        let mut shared_ws = DeferredWorkspace::new(&lin_a);
        assert_eq!(
            d_a.evaluate(0, &mut shared_ws).unwrap().distribution.bounds,
            HistogramBounds::new(0, 10).unwrap()
        );
        assert_eq!(
            d_b.evaluate(0, &mut shared_ws).unwrap().distribution.bounds,
            HistogramBounds::new(-50, 50).unwrap()
        );

        // Valid eager reconfiguration updates horizon lengths and caches.
        let mut ring_se = [0_i16; 4];
        let mut se =
            EagerRolling::<4, 2, _, 2, Checked, u64, i16>::new(&mut ring_se, [2, 4], profile)
                .unwrap();
        se.update(1).unwrap();
        se.update(2).unwrap();
        let se_rec = se.reconfigure([1, 3]).unwrap();
        assert!(se_rec.changed);
        assert_eq!(
            se.snapshot()
                .horizon(0)
                .unwrap()
                .scalars
                .unwrap()
                .samples
                .get(),
            1
        );
        assert_eq!(
            se.snapshot()
                .horizon(1)
                .unwrap()
                .scalars
                .unwrap()
                .samples
                .get(),
            2
        );

        // Update rollback on categorical capacity exceeded in eager mode.
        let mut ring_ec = [0_i16; 4];
        let mut ec =
            EagerRolling::<4, 1, _, 1, Checked, u32, i16>::new(&mut ring_ec, [3], cat_profile)
                .unwrap();
        ec.update(10).unwrap();
        ec.update(20).unwrap();
        let before_ec_ring = *ec.core.storage;
        let before_ec_cache = ec.cache;
        assert_eq!(ec.update(30), Err(Error::CapacityExceeded));
        assert_eq!(*ec.core.storage, before_ec_ring);
        assert_eq!(ec.cache, before_ec_cache);

        // Saturating EagerRolling: categorical overflow on the saturating step rolls back quality,
        // while accepted saturating updates keep horizon results Quality::Complete.
        let mut ring_esat = [0_i16; 3];
        let mut esat =
            EagerRolling::<3, 1, _, 1, Saturating, u8, i16>::new(&mut ring_esat, [3], cat_profile)
                .unwrap();
        for i in 0..255_u16 {
            esat.update((i % 2) as i16).unwrap();
        }
        assert_eq!(esat.status().samples_seen, 255);
        assert_eq!(esat.status().quality, Quality::Complete);
        // Next sample would saturate `samples_seen` AND overflow 2 categories -> full rollback!
        assert_eq!(esat.update(99), Err(Error::CapacityExceeded));
        assert_eq!(esat.status().quality, Quality::Complete);
        // Existing key succeeds and marks `status().quality` saturated while horizon stays Complete.
        esat.update(0).unwrap();
        assert_eq!(esat.status().samples_seen, 255);
        assert_eq!(esat.status().quality, Quality::Saturated);
        assert_eq!(
            esat.snapshot().horizon(0).unwrap().scalars.unwrap().quality,
            Quality::Complete
        );

        // Checked u8 samples_seen overflow on EagerRolling preserves ring and cache.
        let mut ring_eu8 = [0_i16; 2];
        let mut eu8 =
            EagerRolling::<2, 1, _, 1, Checked, u8, i16>::new(&mut ring_eu8, [2], cat_profile)
                .unwrap();
        eu8.core.samples_seen = u8::MAX;
        let before_eu8 = (*eu8.core.storage, eu8.status(), eu8.cache);
        assert_eq!(eu8.update(1), Err(Error::Overflow));
        assert_eq!((*eu8.core.storage, eu8.status(), eu8.cache), before_eu8);

        // Epoch and revision overflow rollbacks on eager reconfigure/reset/update.
        se.core.configuration_epoch = u32::MAX;
        let before_se = (*se.core.storage, se.status(), se.core.horizons, se.cache);
        assert_eq!(se.reconfigure([2, 4]), Err(Error::Overflow));
        assert_eq!(
            (*se.core.storage, se.status(), se.core.horizons, se.cache),
            before_se
        );

        se.core.configuration_epoch = 0;
        se.core.revision = u64::MAX;
        assert_eq!(se.reconfigure([2, 4]), Err(Error::Overflow));
        assert_eq!(se.update(3), Err(Error::Overflow));
        assert_eq!(se.reset(), Err(Error::Overflow));

        se.core.revision = 1;
        assert!(se.reset().unwrap().changed);
        assert_eq!(se.snapshot().horizon(0).unwrap().scalars, None);
    }

    #[test]
    fn constructors_validate_capacities_horizons_lags_and_bounds() {
        assert!(!rolling_capacities_are_valid::<0, 1>());
        assert!(!rolling_capacities_are_valid::<1, 0>());
        assert!(!rolling_capacities_are_valid::<
            { MAX_PROVEN_ROLLING_SAMPLES + 1 },
            1,
        >());
        assert!(rolling_capacities_are_valid::<MAX_PROVEN_ROLLING_SAMPLES, 1>());

        // Duplicate / non-increasing lags rejected.
        assert_eq!(
            scalar_rolling_profile(0_i16, [1, 1]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            scalar_rolling_profile(0_i16, [2, 1]),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            linear_rolling_profile::<0, 1, u8, i16>(0, HistogramBounds::new(-1, 1).unwrap(), [0]),
            Err(Error::InvalidConfiguration)
        );
        assert!(!rolling_capacities_are_valid::<0, 1>());
        assert!(!rolling_capacities_are_valid::<257, 1>());

        // Lag >= CAPACITY, zero horizon, > CAPACITY horizon, non-increasing horizons.
        let lag_profile = scalar_rolling_profile(0_i16, [4]).unwrap();
        let mut ring = [0_i16; 4];
        assert!(
            DeferredRolling::<4, 1, _, 1, Checked, u32, i16>::new(&mut ring, [4], lag_profile)
                .is_err()
        );
        assert!(
            EagerRolling::<4, 1, _, 1, Checked, u32, i16>::new(&mut ring, [4], lag_profile)
                .is_err()
        );

        let ok_profile = scalar_rolling_profile(0_i16, [0, 1]).unwrap();
        for bad_horizons in [[0, 2], [2, 5], [2, 2], [3, 2]] {
            assert!(
                DeferredRolling::<4, 2, _, 2, Checked, u32, i16>::new(
                    &mut ring,
                    bad_horizons,
                    ok_profile,
                )
                .is_err()
            );
            assert!(
                EagerRolling::<4, 2, _, 2, Checked, u32, i16>::new(
                    &mut ring,
                    bad_horizons,
                    ok_profile,
                )
                .is_err()
            );
        }

        // Minimal CAPACITY = 1, HORIZONS = 1 with both LAGS = 0 and LAGS = [0].
        let zero_lag = scalar_rolling_profile(0_i16, []).unwrap();
        let mut ring1 = [0_i16; 1];
        let mut d_nolag =
            DeferredRolling::<1, 1, _, 0, Checked, u32, i16>::new(&mut ring1, [1], zero_lag)
                .unwrap();
        let mut ws_nolag = DeferredWorkspace::new(&zero_lag);
        d_nolag.update(7).unwrap();
        assert_eq!(
            d_nolag
                .evaluate(0, &mut ws_nolag)
                .unwrap()
                .scalars
                .unwrap()
                .sum,
            7
        );
        let mut ring1e = [0_i16; 1];
        let mut e_nolag =
            EagerRolling::<1, 1, _, 0, Checked, u32, i16>::new(&mut ring1e, [1], zero_lag).unwrap();
        e_nolag.update(7).unwrap();
        assert_eq!(
            e_nolag.snapshot().horizon(0).unwrap().scalars.unwrap().sum,
            7
        );
        let mut ring1l = [0_i16; 1];
        let lag0_profile = scalar_rolling_profile(0_i16, [0]).unwrap();
        let mut e_lag0 =
            EagerRolling::<1, 1, _, 1, Checked, u32, i16>::new(&mut ring1l, [1], lag0_profile)
                .unwrap();
        e_lag0.update(7).unwrap();
        assert_eq!(
            e_lag0.snapshot().horizon(0).unwrap().lags[0].autocorrelation,
            LagAutocorrelation::ZeroVariance
        );

        // `linear_rolling_profile_with` works with PrecomputedBounds, ConstBounds, and ConstFixedBounds.
        let bounds = HistogramBounds::new(0_i16, 99).unwrap();
        let pre = PrecomputedBounds::<4, i16>::new(bounds).unwrap();
        let p1 = linear_rolling_profile_with::<4, 1, u8, i16, _>(0, pre, [1]).unwrap();
        let p2 =
            linear_rolling_profile_with::<4, 1, u8, i16, _>(0, ConstBounds::<0, 99>, [1]).unwrap();
        let mut r1 = [0_i16; 4];
        let mut r2 = [0_i16; 4];
        let mut e1 = EagerRolling::<4, 1, _, 1, Checked, u32, i16>::new(&mut r1, [4], p1).unwrap();
        let mut e2 = EagerRolling::<4, 1, _, 1, Checked, u32, i16>::new(&mut r2, [4], p2).unwrap();
        for s in [-5_i16, 0, 50, 99, 105] {
            e1.update(s).unwrap();
            e2.update(s).unwrap();
        }
        let h1 = e1.snapshot().horizon(0).unwrap();
        let h2 = e2.snapshot().horizon(0).unwrap();
        assert_eq!(h1.scalars, h2.scalars);
        assert_eq!(h1.lags, h2.lags);
        assert_eq!(h1.distribution, h2.distribution);

        let pf = linear_rolling_profile_with::<4, 1, u8, FixedI16<U8>, _>(
            FixedI16::<U8>::from_bits(0),
            ConstFixedBounds::<FixedI16<U8>, -256, 255>::NEW,
            [1],
        )
        .unwrap();
        let mut rf = [FixedI16::<U8>::from_bits(0); 4];
        let mut ef =
            EagerRolling::<4, 1, _, 1, Checked, u32, FixedI16<U8>>::new(&mut rf, [4], pf).unwrap();
        ef.update(FixedI16::<U8>::from_bits(64)).unwrap();
        assert_eq!(ef.snapshot().horizon(0).unwrap().distribution.samples(), 1);
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn deferred_and_eager_rolling_evaluate_in_const() {
        const RESULTS: (i64, i64, u8) = {
            let bounds = match HistogramBounds::from_i16(-10, 10) {
                Ok(b) => b,
                Err(_) => panic!("valid"),
            };
            let profile = match linear_rolling_profile::<4, 1, u8, i16>(0, bounds, [1]) {
                Ok(p) => p,
                Err(_) => panic!("valid"),
            };
            let mut ring_d = [0_i16; 4];
            let mut deferred = match DeferredRolling::<4, 1, _, 1, Checked, u32, i16>::new(
                &mut ring_d,
                [4],
                profile,
            ) {
                Ok(e) => e,
                Err(_) => panic!("valid"),
            };
            let mut ring_e = [0_i16; 4];
            let mut eager =
                match EagerRolling::<4, 1, _, 1, Checked, u32, i16>::new(&mut ring_e, [4], profile)
                {
                    Ok(e) => e,
                    Err(_) => panic!("valid"),
                };
            let Some(d_bounds) = deferred.descriptor().distribution_bounds else {
                panic!("linear bounds");
            };
            let Some(e_bounds) = eager.descriptor().distribution_bounds else {
                panic!("linear bounds");
            };
            assert!(d_bounds.lower() == -10 && d_bounds.upper() == 10);
            assert!(e_bounds.lower() == -10 && e_bounds.upper() == 10);
            let scalar = match scalar_rolling_profile::<1, i16>(0, [1]) {
                Ok(p) => p,
                Err(_) => panic!("valid"),
            };
            let mut ring_s = [0_i16; 4];
            let deferred_s = match DeferredRolling::<4, 1, _, 1, Checked, u32, i16>::new(
                &mut ring_s,
                [4],
                scalar,
            ) {
                Ok(e) => e,
                Err(_) => panic!("valid"),
            };
            assert!(deferred_s.descriptor().distribution_bounds.is_none());
            let mut ws = DeferredWorkspace::new(&profile);
            assert!(deferred.update(-5).is_ok());
            assert!(deferred.update(10).is_ok());
            assert!(eager.update(-5).is_ok());
            assert!(eager.update(10).is_ok());
            let d_sum = match deferred.evaluate(0, &mut ws) {
                Ok(r) => match r.scalars {
                    Some(sc) => sc.sum,
                    None => panic!("non-empty"),
                },
                Err(_) => panic!("eval"),
            };
            let (e_sum, e_samples) = match eager.snapshot().horizon(0) {
                Some(r) => match r.scalars {
                    Some(sc) => (sc.sum, r.distribution.samples),
                    None => panic!("non-empty"),
                },
                None => panic!("horizon"),
            };
            (d_sum, e_sum, e_samples)
        };
        assert_eq!(RESULTS, (5, 5, 2));
    }
}
