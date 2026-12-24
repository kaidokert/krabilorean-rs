//! Multi-channel feature-bank building blocks and reusable distribution policies.
//!
//! External caller-workspace caches ([`diagnostic::DiagnosticCache`], [`fractal::FractalCache`],
//! and [`spectral::SpectralCache`]) bind to one channel stream and require [`reset`](diagnostic::DiagnosticCache::reset)
//! or `reconfigure` before refreshing again after a channel reset or reconfiguration:
//!
//! ```
//! use core::num::NonZeroU32;
//! use krabilorean::feature_bank::derived::TailOutlierThresholds;
//! use krabilorean::feature_bank::diagnostic::{DiagnosticCache, DiagnosticRefresh};
//! use krabilorean::feature_bank::distribution::NoDistribution;
//! use krabilorean::feature_bank::periodicity::NoPeriodicity;
//! use krabilorean::feature_bank::quantile::NoQuantiles;
//! use krabilorean::feature_bank::runtime::{ActiveIntervalPolicy, ChannelConfig, FeatureBank};
//! use krabilorean::policy::Checked;
//! use krabilorean::profiles::core_merge_profile;
//! use krabilorean::windowed::diagnostic::{DiagnosticConfig, DiagnosticProfile, DiagnosticWorkspace};
//!
//! let mut cfg = ChannelConfig {
//!     channel_id: 1,
//!     horizons: [4],
//!     frame_every: NonZeroU32::MIN,
//!     interval_every: NonZeroU32::new(4).unwrap(),
//!     rolling_every: NonZeroU32::MIN,
//!     periodicity_every: NonZeroU32::MIN,
//!     rolling_threshold: 0_i16,
//!     selected_lags: [],
//!     tail_outliers: TailOutlierThresholds::new(-100, -10, 10, 100)?,
//! };
//! let mut storage = [[0_i16; 4]; 1];
//! let mut bank = FeatureBank::<_, _, 1, 4, 1, 1, 0, NoQuantiles, NoPeriodicity, i16>::new(
//!     &mut storage,
//!     [core_merge_profile::<Checked, i16>()],
//!     NoDistribution::<u32>::new(),
//!     [cfg],
//! )?;
//! let profile = DiagnosticProfile::<4, 4, u8, i16>::new(DiagnosticConfig::new(5, 1, -50, 50)?)?;
//! let mut cache = DiagnosticCache::<4, 4, 1, u8, i16>::new(profile, NonZeroU32::new(4).unwrap());
//! let mut workspace = DiagnosticWorkspace::new();
//!
//! for s in [-10_i16, 20, -15, 60] {
//!     let frame = bank.update(0, s)?.unwrap();
//!     let _ = cache.refresh_from_frame(&frame, &mut workspace)?;
//! }
//! let status = bank.channel_status(0).unwrap();
//! assert!(cache.horizon(0, status).is_some());
//!
//! // Reconfiguring or resetting the channel invalidates cached values until `cache.reset()`.
//! cfg.rolling_threshold = 5;
//! bank.reconfigure(0, cfg, ActiveIntervalPolicy::Preserve)?;
//! assert!(cache.horizon(0, bank.channel_status(0).unwrap()).is_none());
//! cache.reset();
//! let frame = bank.update(0, 10)?.unwrap();
//! assert_eq!(cache.refresh_from_frame(&frame, &mut workspace)?, DiagnosticRefresh::NotDue);
//! # Ok::<(), krabilorean::Error>(())
//! ```

/// Typed multi-channel coordinator for path-dependent adaptive online profiles.
pub mod adaptive;
/// Features derived conservatively from ordered distribution buckets.
pub mod derived;
pub mod diagnostic;
/// Incremental distributions shared across cumulative, interval, and rolling histories.
pub mod distribution;
pub mod fractal;
pub mod periodicity;
/// Complete-domain bounded rank sketch with exact eviction support.
pub mod quantile;
mod ring;
pub mod runtime;
pub mod spectral;

/// Cached feature value with source revision and accepted-sample age.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Fresh<T> {
    /// Cached feature value.
    pub value: T,
    /// Channel revision at evaluation.
    pub evaluated_at_revision: u64,
    /// Accepted channel sample count at evaluation.
    pub evaluated_at_samples: u64,
    /// Samples accepted since evaluation.
    pub age_samples: u64,
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Cached<T> {
    value: Option<T>,
    evaluated_at_revision: u64,
    evaluated_at_samples: u64,
}

impl<T: Copy> Cached<T> {
    pub(crate) const fn empty() -> Self {
        Self {
            value: None,
            evaluated_at_revision: 0,
            evaluated_at_samples: 0,
        }
    }

    pub(crate) const fn new(value: T, revision: u64, samples: u64) -> Self {
        Self {
            value: Some(value),
            evaluated_at_revision: revision,
            evaluated_at_samples: samples,
        }
    }

    // Stores `value` and returns it for evaluation in place, which keeps a second copy of a
    // horizon's state off the stack. Always `Some`; `Option::insert` is not `const`.
    pub(crate) const fn store(&mut self, value: T, revision: u64, samples: u64) -> Option<&mut T> {
        self.value = Some(value);
        self.evaluated_at_revision = revision;
        self.evaluated_at_samples = samples;
        self.value.as_mut()
    }

    pub(crate) const fn is_older_revision(&self, revision: u64) -> bool {
        self.value.is_some() && revision < self.evaluated_at_revision
    }

    pub(crate) const fn fresh_ref(
        &self,
        current_revision: u64,
        current_samples: u64,
    ) -> Option<Fresh<&T>> {
        let Some(value) = self.value.as_ref() else {
            return None;
        };
        if current_revision < self.evaluated_at_revision {
            return None;
        }
        let Some(age_samples) = current_samples.checked_sub(self.evaluated_at_samples) else {
            return None;
        };
        Some(Fresh {
            value,
            evaluated_at_revision: self.evaluated_at_revision,
            evaluated_at_samples: self.evaluated_at_samples,
            age_samples,
        })
    }

    pub(crate) const fn fresh(
        self,
        current_revision: u64,
        current_samples: u64,
    ) -> Option<Fresh<T>> {
        match self.fresh_ref(current_revision, current_samples) {
            Some(entry) => Some(Fresh {
                value: *entry.value,
                evaluated_at_revision: entry.evaluated_at_revision,
                evaluated_at_samples: entry.evaluated_at_samples,
                age_samples: entry.age_samples,
            }),
            None => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct FrameSource {
    channel_index: usize,
    channel_id: u32,
    channel_configuration_epoch: u32,
    revision_offset: u64,
}

impl FrameSource {
    pub(crate) const fn from_header(header: &runtime::FeatureFrameHeader) -> Self {
        Self {
            channel_index: header.channel_index,
            channel_id: header.channel_id,
            channel_configuration_epoch: header.channel_configuration_epoch,
            revision_offset: header.channel_revision.wrapping_sub(header.samples_seen),
        }
    }

    pub(crate) const fn matches(self, header: &runtime::FeatureFrameHeader) -> bool {
        self.channel_index == header.channel_index
            && self.channel_id == header.channel_id
            && self.channel_configuration_epoch == header.channel_configuration_epoch
            && self.revision_offset == header.channel_revision.wrapping_sub(header.samples_seen)
    }

    pub(crate) const fn matches_status(self, status: &runtime::ChannelStatus) -> bool {
        self.channel_index == status.channel_index
            && self.channel_id == status.channel_id
            && self.channel_configuration_epoch == status.configuration_epoch
            && self.revision_offset == status.revision.wrapping_sub(status.samples_seen)
    }
}
