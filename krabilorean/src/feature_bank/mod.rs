//! Multi-channel feature-bank building blocks and reusable distribution policies.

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

    pub(crate) const fn fresh_continuous(
        self,
        current_revision: u64,
        current_samples: u64,
    ) -> Option<Fresh<T>> {
        let Some(value) = self.value else {
            return None;
        };
        let Some(revision_delta) = current_revision.checked_sub(self.evaluated_at_revision) else {
            return None;
        };
        let Some(age_samples) = current_samples.checked_sub(self.evaluated_at_samples) else {
            return None;
        };
        if revision_delta != age_samples {
            return None;
        }
        Some(Fresh {
            value,
            evaluated_at_revision: self.evaluated_at_revision,
            evaluated_at_samples: self.evaluated_at_samples,
            age_samples,
        })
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
}
