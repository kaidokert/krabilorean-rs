//! Typed multi-channel coordinator for path-dependent adaptive online profiles.

use core::fmt;
use core::marker::PhantomData;
use core::mem::size_of;

use crate::Error;
use crate::online::AdaptiveOnline;

/// Stable schema identity for adaptive feature frames.
pub const ADAPTIVE_BANK_SCHEMA_ID: u32 = 0x4b_52_41_31;
/// Current adaptive frame schema version.
pub const ADAPTIVE_BANK_SCHEMA_VERSION: u16 = 1;

/// Observable per-channel adaptive state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdaptiveChannelStatus {
    /// Accepted samples since reset.
    pub samples_seen: u64,
    /// Monotonic accepted mutation revision.
    pub revision: u64,
    /// Caller-supplied stable channel identity.
    pub channel_id: u32,
}

/// Concrete storage dimensions for an adaptive bank.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdaptiveBankRequirements {
    /// Statically selected channels.
    pub channels: usize,
    /// Bytes in one typed profile.
    pub profile_bytes: usize,
    /// Bytes in the complete bank.
    pub bank_bytes: usize,
    /// Bytes in one borrowed [`AdaptiveFeatureFrame`], including its profile snapshot payload.
    pub frame_handle_bytes: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Channel<P> {
    profile: P,
    channel_id: u32,
    samples_seen: u64,
    revision: u64,
}

/// Fixed-channel coordinator for [`AdaptiveOnline`] profiles over `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdaptiveFeatureBank<P: AdaptiveOnline<Sample = S>, const CHANNELS: usize, S> {
    channels: [Channel<P>; CHANNELS],
    revision: u64,
    word: PhantomData<fn() -> S>,
}

impl<P: AdaptiveOnline<Sample = S>, const CHANNELS: usize, S> AdaptiveFeatureBank<P, CHANNELS, S> {
    /// Returns per-channel counters without numerical snapshots.
    pub const fn status(&self, channel_index: usize) -> Option<AdaptiveChannelStatus> {
        if channel_index >= CHANNELS {
            return None;
        }
        let channel = &self.channels[channel_index];
        Some(AdaptiveChannelStatus {
            samples_seen: channel.samples_seen,
            revision: channel.revision,
            channel_id: channel.channel_id,
        })
    }

    /// Returns static storage dimensions.
    pub const fn requirements(&self) -> AdaptiveBankRequirements {
        AdaptiveBankRequirements {
            channels: CHANNELS,
            profile_bytes: size_of::<P>(),
            bank_bytes: size_of::<Self>(),
            frame_handle_bytes: size_of::<AdaptiveFeatureFrame<'_, P>>(),
        }
    }
}

c0nst::c0nst! {
    impl<P: AdaptiveOnline<Sample = S>, const CHANNELS: usize, S>
        AdaptiveFeatureBank<P, CHANNELS, S>
    {
        /// Creates an empty bank by resetting one configured profile per channel.
        pub c0nst fn new(
            mut profiles: [P; CHANNELS],
            channel_ids: [u32; CHANNELS],
        ) -> Result<Self, Error>
        where
            P: [c0nst] AdaptiveOnline<Sample = S>,
        {
            if CHANNELS == 0 {
                return Err(Error::InvalidConfiguration);
            }
            let mut index = 0_usize;
            while index < CHANNELS {
                profiles[index].reset();
                index += 1;
            }
            let mut channels = [Channel {
                profile: profiles[0],
                channel_id: channel_ids[0],
                samples_seen: 0,
                revision: 0,
            }; CHANNELS];
            index = 1;
            while index < CHANNELS {
                channels[index] = Channel {
                    profile: profiles[index],
                    channel_id: channel_ids[index],
                    samples_seen: 0,
                    revision: 0,
                };
                index += 1;
            }
            Ok(Self {
                channels,
                revision: 0,
                word: PhantomData,
            })
        }

        /// Accepts one channel sample transactionally.
        pub c0nst fn update(&mut self, channel_index: usize, sample: S) -> Result<(), Error>
        where
            P: [c0nst] AdaptiveOnline<Sample = S>,
            S: Copy,
        {
            if channel_index >= CHANNELS {
                return Err(Error::InvalidConfiguration);
            }
            let channel = &mut self.channels[channel_index];
            let Some(samples_seen) = channel.samples_seen.checked_add(1) else {
                return Err(Error::Overflow);
            };
            let Some(channel_revision) = channel.revision.checked_add(1) else {
                return Err(Error::Overflow);
            };
            let Some(revision) = self.revision.checked_add(1) else {
                return Err(Error::Overflow);
            };
            const_try!(channel.profile.update(sample));
            channel.samples_seen = samples_seen;
            channel.revision = channel_revision;
            self.revision = revision;
            Ok(())
        }

        /// Returns one typed borrowed channel frame.
        // Inlined so the snapshot builds directly in the caller's stack frame.
        #[inline]
        pub c0nst fn frame(&self, channel_index: usize) -> Result<AdaptiveFeatureFrame<'_, P>, Error>
        where
            P: [c0nst] AdaptiveOnline<Sample = S>,
        {
            if channel_index >= CHANNELS {
                return Err(Error::InvalidConfiguration);
            }
            let channel = &self.channels[channel_index];
            Ok(AdaptiveFeatureFrame {
                schema_id: ADAPTIVE_BANK_SCHEMA_ID,
                schema_version: ADAPTIVE_BANK_SCHEMA_VERSION,
                bank_revision: self.revision,
                channel_index,
                channel_id: channel.channel_id,
                samples_seen: channel.samples_seen,
                channel_revision: channel.revision,
                features: channel.profile.snapshot(),
            })
        }

        /// Clears one channel and advances revisions only when state existed.
        pub c0nst fn reset_channel(
            &mut self,
            channel_index: usize,
        ) -> Result<AdaptiveChannelStatus, Error>
        where
            P: [c0nst] AdaptiveOnline<Sample = S>,
        {
            if channel_index >= CHANNELS {
                return Err(Error::InvalidConfiguration);
            }
            let channel = &mut self.channels[channel_index];
            if channel.samples_seen != 0 {
                let Some(channel_revision) = channel.revision.checked_add(1) else {
                    return Err(Error::Overflow);
                };
                let Some(bank_revision) = self.revision.checked_add(1) else {
                    return Err(Error::Overflow);
                };
                channel.profile.reset();
                channel.samples_seen = 0;
                channel.revision = channel_revision;
                self.revision = bank_revision;
            }
            Ok(AdaptiveChannelStatus {
                samples_seen: channel.samples_seen,
                revision: channel.revision,
                channel_id: channel.channel_id,
            })
        }
    }
}

/// Typed borrowed adaptive frame with exact freshness counters.
pub struct AdaptiveFeatureFrame<'a, P: AdaptiveOnline + 'a> {
    /// [`ADAPTIVE_BANK_SCHEMA_ID`].
    pub schema_id: u32,
    /// [`ADAPTIVE_BANK_SCHEMA_VERSION`].
    pub schema_version: u16,
    /// Bank-wide accepted-mutation revision.
    pub bank_revision: u64,
    /// Physical channel index.
    pub channel_index: usize,
    /// Caller-defined stable channel identity.
    pub channel_id: u32,
    /// Accepted channel samples since reset.
    pub samples_seen: u64,
    /// Channel accepted-mutation revision.
    pub channel_revision: u64,
    /// Typed adaptive features with their individual history contracts.
    pub features: P::Snapshot<'a>,
}

impl<'a, P: AdaptiveOnline + 'a> Clone for AdaptiveFeatureFrame<'a, P>
where
    P::Snapshot<'a>: Clone,
{
    fn clone(&self) -> Self {
        Self {
            schema_id: self.schema_id,
            schema_version: self.schema_version,
            bank_revision: self.bank_revision,
            channel_index: self.channel_index,
            channel_id: self.channel_id,
            samples_seen: self.samples_seen,
            channel_revision: self.channel_revision,
            features: self.features.clone(),
        }
    }
}

impl<'a, P: AdaptiveOnline + 'a> Copy for AdaptiveFeatureFrame<'a, P> where P::Snapshot<'a>: Copy {}

impl<'a, P: AdaptiveOnline + 'a> fmt::Debug for AdaptiveFeatureFrame<'a, P>
where
    P::Snapshot<'a>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdaptiveFeatureFrame")
            .field("schema_id", &self.schema_id)
            .field("schema_version", &self.schema_version)
            .field("bank_revision", &self.bank_revision)
            .field("channel_index", &self.channel_index)
            .field("channel_id", &self.channel_id)
            .field("samples_seen", &self.samples_seen)
            .field("channel_revision", &self.channel_revision)
            .field("features", &self.features)
            .finish()
    }
}

impl<'a, P: AdaptiveOnline + 'a> PartialEq for AdaptiveFeatureFrame<'a, P>
where
    P::Snapshot<'a>: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        (
            self.schema_id,
            self.schema_version,
            self.bank_revision,
            self.channel_index,
            self.channel_id,
            self.samples_seen,
            self.channel_revision,
            &self.features,
        ) == (
            other.schema_id,
            other.schema_version,
            other.bank_revision,
            other.channel_index,
            other.channel_id,
            other.samples_seen,
            other.channel_revision,
            &other.features,
        )
    }
}

impl<'a, P: AdaptiveOnline + 'a> Eq for AdaptiveFeatureFrame<'a, P> where P::Snapshot<'a>: Eq {}

#[cfg(test)]
mod tests {
    use const_fixed::types::I8F8;

    use super::*;
    use crate::arithmetic::NearestTiesAway;
    use crate::distribution::Quantile;
    use crate::online::{AdaptiveBuilder, EwVariance, P2Quantile};
    use crate::policy::Checked;

    #[test]
    fn adaptive_bank_tracks_channels_resets_and_rollbacks_transactionally() {
        let mut dirty = AdaptiveBuilder::<i16>::new()
            .variance(EwVariance::<3, 16, NearestTiesAway, Checked, u8, i16>::new())
            .build();
        dirty.update(100).unwrap();

        assert_eq!(
            AdaptiveFeatureBank::new([dirty; 0], []),
            Err(Error::InvalidConfiguration)
        );

        let clean = AdaptiveBuilder::<i16>::new()
            .variance(EwVariance::<3, 16, NearestTiesAway, Checked, u8, i16>::new())
            .build();
        let mut bank = AdaptiveFeatureBank::new([dirty, clean], [10, 20]).unwrap();

        let req = bank.requirements();
        assert_eq!(req.channels, 2);
        assert_eq!(req.profile_bytes, size_of_val(&clean));
        assert_eq!(req.bank_bytes, size_of_val(&bank));
        assert!(req.frame_handle_bytes >= size_of::<u64>() * 3);

        // Constructor resets incoming profiles.
        assert_eq!(
            bank.status(0),
            Some(AdaptiveChannelStatus {
                samples_seen: 0,
                revision: 0,
                channel_id: 10,
            })
        );
        assert_eq!(bank.status(2), None);
        assert!(bank.frame(0).unwrap().features.variance.is_none());
        assert_eq!(bank.frame(2), Err(Error::InvalidConfiguration));

        // Resetting an empty channel leaves revisions unchanged.
        assert_eq!(
            bank.reset_channel(0),
            Ok(AdaptiveChannelStatus {
                samples_seen: 0,
                revision: 0,
                channel_id: 10,
            })
        );
        assert_eq!(bank.reset_channel(2), Err(Error::InvalidConfiguration));

        bank.update(0, 10).unwrap();
        bank.update(0, 20).unwrap();
        bank.update(1, -5).unwrap();
        assert_eq!(bank.update(2, 0), Err(Error::InvalidConfiguration));

        let f0 = bank.frame(0).unwrap();
        assert_eq!(f0, f0.clone());
        assert!(!std::format!("{f0:?}").is_empty());
        assert_eq!(f0.schema_id, ADAPTIVE_BANK_SCHEMA_ID);
        assert_eq!(f0.schema_version, ADAPTIVE_BANK_SCHEMA_VERSION);
        assert_eq!(f0.bank_revision, 3);
        assert_eq!(f0.channel_index, 0);
        assert_eq!(f0.channel_id, 10);
        assert_eq!(f0.samples_seen, 2);
        assert_eq!(f0.channel_revision, 2);
        assert!(f0.features.variance.is_some());

        // Resetting a populated channel clears state and advances both revisions.
        let after_reset = bank.reset_channel(0).unwrap();
        assert_eq!(
            after_reset,
            AdaptiveChannelStatus {
                samples_seen: 0,
                revision: 3,
                channel_id: 10,
            }
        );
        assert_eq!(bank.frame(1).unwrap().bank_revision, 4);
        assert_eq!(bank.frame(1).unwrap().samples_seen, 1);

        // Underlying profile overflow leaves bank state bit-identical.
        for _ in 0..255 {
            bank.update(0, 1).unwrap();
        }
        let before_overflow = bank;
        assert_eq!(bank.update(0, 1), Err(Error::Overflow));
        assert_eq!(bank, before_overflow);

        // Revision and sample counter overflow guards remain transactional.
        let mut s_bank = AdaptiveFeatureBank::new([clean], [1]).unwrap();
        s_bank.channels[0].samples_seen = u64::MAX;
        let snap = s_bank;
        assert_eq!(s_bank.update(0, 1), Err(Error::Overflow));
        assert_eq!(s_bank, snap);

        let mut cr_bank = AdaptiveFeatureBank::new([clean], [1]).unwrap();
        cr_bank.channels[0].samples_seen = 1;
        cr_bank.channels[0].revision = u64::MAX;
        let snap = cr_bank;
        assert_eq!(cr_bank.update(0, 1), Err(Error::Overflow));
        assert_eq!(cr_bank.reset_channel(0), Err(Error::Overflow));
        assert_eq!(cr_bank, snap);

        let mut br_bank = AdaptiveFeatureBank::new([clean], [1]).unwrap();
        br_bank.revision = u64::MAX;
        // Empty-channel reset succeeds without advancing `bank.revision`.
        assert_eq!(
            br_bank.reset_channel(0),
            Ok(AdaptiveChannelStatus {
                samples_seen: 0,
                revision: 0,
                channel_id: 1,
            })
        );
        br_bank.channels[0].samples_seen = 1;
        let snap = br_bank;
        assert_eq!(br_bank.update(0, 1), Err(Error::Overflow));
        assert_eq!(br_bank.reset_channel(0), Err(Error::Overflow));
        assert_eq!(br_bank, snap);

        // Fixed-point profile word composition.
        let fp = AdaptiveBuilder::<I8F8>::new()
            .quantile(P2Quantile::<u32, I8F8>::new(Quantile::new(1, 2).unwrap()).unwrap())
            .build();
        let mut fp_bank = AdaptiveFeatureBank::new([fp], [7]).unwrap();
        for bits in [-128_i16, 0, 128, 256, 512] {
            fp_bank.update(0, I8F8::from_bits(bits)).unwrap();
        }
        assert!(fp_bank.frame(0).unwrap().features.quantile.is_some());
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_adaptive_bank_evaluates_at_compile_time() {
        const STATUS: (u64, u64, Option<AdaptiveChannelStatus>) = {
            let p = AdaptiveBuilder::<i16>::new()
                .variance(EwVariance::<3, 16, NearestTiesAway, Checked, u16, i16>::new())
                .build();
            let mut bank = match AdaptiveFeatureBank::new([p, p], [1, 2]) {
                Ok(b) => b,
                Err(_) => panic!(),
            };
            if bank.update(0, 10).is_err() || bank.update(1, 20).is_err() {
                panic!();
            }
            let rev = match bank.frame(0) {
                Ok(f) => f.bank_revision,
                Err(_) => panic!(),
            };
            let reset = match bank.reset_channel(0) {
                Ok(s) => s.revision,
                Err(_) => panic!(),
            };
            (rev, reset, bank.status(1))
        };
        assert_eq!(STATUS.0, 2);
        assert_eq!(STATUS.1, 2);
        assert_eq!(STATUS.2.unwrap().samples_seen, 1);
    }
}
