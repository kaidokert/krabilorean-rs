//! Caller-workspace spectral cache coordinated with stable feature-bank frames.

use core::mem::size_of;
use core::num::NonZeroU32;

pub use super::Fresh;
use super::distribution::Distribution;
use super::periodicity::BankPeriodicity;
use super::quantile::BankQuantiles;
use super::runtime::{BankWord, ChannelStatus, FeatureFrame};
use super::{Cached, FrameSource};
use crate::Error;
use crate::index::IndexBelow;
use crate::online::MergeableOnline;
use crate::view::SampleView;
use crate::windowed::spectral::{
    DcPolicy, SpectralProfile, SpectralRequirements, SpectralValues, SpectralWord, SpectrumBackend,
    WindowFunction,
};

/// Compile-time-disabled spectral cache selection.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NoSpectralCache;

impl NoSpectralCache {
    /// Returns zero persistent state bytes.
    pub const fn state_bytes(self) -> usize {
        0
    }

    /// Returns zero caller-workspace bytes.
    pub const fn workspace_bytes(self) -> usize {
        0
    }
}

const _: () = assert!(size_of::<NoSpectralCache>() == 0);

/// Outcome of attempting a cadence-controlled spectral refresh.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpectralRefresh {
    /// The frame is not on cadence or the selected horizon has not yet reached `N` retained samples.
    NotDue,
    /// The selected exact horizon was evaluated and committed.
    Refreshed(SpectralRequirements),
}

const _: () = assert!(
    size_of::<Option<SpectralRefresh>>() == size_of::<SpectralRefresh>()
        && size_of::<Result<SpectralRefresh, Error>>() == size_of::<SpectralRefresh>()
        && size_of::<Option<Fresh<SpectralValues>>>() == size_of::<Fresh<SpectralValues>>()
);

/// Concrete persistent and caller-workspace dimensions for one [`SpectralCache`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpectralCacheRequirements {
    /// Feature-bank horizon index evaluated by this cache.
    pub horizon_index: usize,
    /// Exact transform samples required at that horizon.
    pub transform_samples: usize,
    /// Persistent cache bytes.
    pub cache_bytes: usize,
    /// Caller-owned backend workspace bytes.
    pub workspace_bytes: usize,
}

/// Cadence-controlled scalar spectrum reductions for one exact horizon of a feature bank of `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpectralCache<B, W, D, const N: usize, const HORIZONS: usize, S>
where
    B: SpectrumBackend<N>,
    W: WindowFunction,
    D: DcPolicy,
    S: BankWord + SpectralWord,
{
    profile: SpectralProfile<B, W, D, N, S>,
    horizon_index: IndexBelow<HORIZONS>,
    every: NonZeroU32,
    configuration_epoch: u32,
    source: Option<FrameSource>,
    cached: Cached<SpectralValues>,
}

const _: () = {
    type Cache = SpectralCache<
        crate::windowed::spectral::Radix2Fft,
        crate::windowed::spectral::PeriodicHann,
        crate::windowed::spectral::RemoveMean,
        16,
        1,
        i16,
    >;
    assert!(size_of::<Option<Cache>>() == size_of::<Cache>());
    assert!(size_of::<Result<Cache, Error>>() == size_of::<Cache>());
};

impl<B, W, D, const N: usize, const HORIZONS: usize, S> SpectralCache<B, W, D, N, HORIZONS, S>
where
    B: SpectrumBackend<N>,
    W: WindowFunction,
    D: DcPolicy,
    S: BankWord + SpectralWord,
{
    /// Creates an empty cache for `horizon_index < HORIZONS`; fails to compile if `HORIZONS == 0`.
    pub const fn new(
        profile: SpectralProfile<B, W, D, N, S>,
        horizon_index: usize,
        every: NonZeroU32,
    ) -> Result<Self, Error> {
        const {
            assert!(HORIZONS > 0, "SpectralCache requires at least one horizon");
        }
        if horizon_index >= HORIZONS {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            profile,
            horizon_index: IndexBelow::clamped(horizon_index),
            every,
            configuration_epoch: 0,
            source: None,
            cached: Cached::empty(),
        })
    }

    /// Returns the selected spectral profile.
    pub const fn profile(&self) -> SpectralProfile<B, W, D, N, S>
    where
        B: Copy,
        W: Copy,
        D: Copy,
    {
        self.profile
    }

    /// Returns the selected feature-bank horizon index.
    pub const fn horizon_index(&self) -> usize {
        self.horizon_index.get()
    }

    /// Returns the accepted-sample refresh cadence.
    pub const fn every(&self) -> NonZeroU32 {
        self.every
    }

    /// Returns the cache configuration epoch.
    pub const fn configuration_epoch(&self) -> u32 {
        self.configuration_epoch
    }

    /// Returns exact persistent and caller-owned workspace dimensions.
    pub const fn requirements(&self) -> SpectralCacheRequirements {
        SpectralCacheRequirements {
            horizon_index: self.horizon_index.get(),
            transform_samples: N,
            cache_bytes: size_of::<Self>(),
            workspace_bytes: size_of::<B::Workspace>(),
        }
    }

    /// Clears cached values and channel binding while preserving profile, horizon, cadence, and epoch.
    pub const fn reset(&mut self) {
        self.source = None;
        self.cached = Cached::empty();
    }

    /// Returns the last committed spectrum with source revision and age for `status`, or `None` if empty,
    /// bound to another channel or epoch, or stale.
    pub const fn value(&self, status: ChannelStatus) -> Option<Fresh<SpectralValues>> {
        let Some(bound) = self.source else {
            return None;
        };
        if !bound.matches_status(&status) {
            return None;
        }
        self.cached.fresh(status.revision, status.samples_seen)
    }

    /// Updates profile, horizon, or cadence transactionally, returning `Ok(false)` on a no-op or `Ok(true)`
    /// after bumping `configuration_epoch` and clearing cached values; fails on invalid horizon or epoch overflow.
    pub const fn reconfigure(
        &mut self,
        profile: SpectralProfile<B, W, D, N, S>,
        horizon_index: usize,
        every: NonZeroU32,
    ) -> Result<bool, Error>
    where
        B: Copy,
        W: Copy,
        D: Copy,
    {
        if horizon_index >= HORIZONS {
            return Err(Error::InvalidConfiguration);
        }
        let cur = self.profile.config();
        let next = profile.config();
        let same_profile = cur.sample_rate_hz().get() == next.sample_rate_hz().get()
            && cur.low_band_end_bin().get() == next.low_band_end_bin().get()
            && cur.roll_off_numerator().get() == next.roll_off_numerator().get()
            && cur.roll_off_denominator().get() == next.roll_off_denominator().get();
        if same_profile
            && self.horizon_index.get() == horizon_index
            && self.every.get() == every.get()
        {
            return Ok(false);
        }
        let Some(epoch) = self.configuration_epoch.checked_add(1) else {
            return Err(Error::Overflow);
        };
        self.profile = profile;
        self.horizon_index = IndexBelow::clamped(horizon_index);
        self.every = every;
        self.configuration_epoch = epoch;
        self.source = None;
        self.cached = Cached::empty();
        Ok(true)
    }
}

c0nst::c0nst! {
    impl<B, W, D, const N: usize, const HORIZONS: usize, S>
        SpectralCache<B, W, D, N, HORIZONS, S>
    where
        B: SpectrumBackend<N>,
        W: WindowFunction,
        D: DcPolicy,
        S: BankWord + SpectralWord,
    {
        /// Evaluates and commits the selected exact-length horizon on cadence (returning [`SpectralRefresh::NotDue`]
        /// during warm-up), without touching `workspace` or cache on [`Error::InvalidConfiguration`] or [`Error::ViewContractViolation`].
        #[inline(never)]
        pub c0nst fn refresh_from_frame<
            P: MergeableOnline,
            DistributionPolicy: Distribution<S>,
            const CHANNELS: usize,
            const CAPACITY: usize,
            const INTERVALS: usize,
            const LAGS: usize,
            Q: BankQuantiles,
            T: BankPeriodicity,
        >(
            &mut self,
            frame: &FeatureFrame<
                '_,
                '_,
                P,
                DistributionPolicy,
                CHANNELS,
                CAPACITY,
                HORIZONS,
                INTERVALS,
                LAGS,
                Q,
                T,
                S,
            >,
            workspace: &mut B::Workspace,
        ) -> Result<SpectralRefresh, Error>
        where
            B: [c0nst] SpectrumBackend<N>,
            W: [c0nst] WindowFunction,
            D: [c0nst] DcPolicy,
            S: [c0nst] SpectralWord,
        {
            let header = frame.header();
            if self.every.get() % header.frame_every.get() != 0
                || frame.configured_horizon_at(self.horizon_index) != N
            {
                return Err(Error::InvalidConfiguration);
            }
            if let Some(bound) = self.source {
                if !bound.matches(&header) || self.cached.is_older_revision(header.channel_revision)
                {
                    return Err(Error::ViewContractViolation);
                }
            }
            if header.samples_seen % (self.every.get() as u64) != 0 {
                return Ok(SpectralRefresh::NotDue);
            }
            let view = frame.raw_horizon_at(self.horizon_index);
            if view.len() < N {
                return Ok(SpectralRefresh::NotDue);
            }
            let requirements = self.profile.requirements();
            let values = const_try!(self.profile.evaluate(&view, workspace)).values;
            self.source = Some(FrameSource::from_header(&header));
            self.cached = Cached::new(values, header.channel_revision, header.samples_seen);
            Ok(SpectralRefresh::Refreshed(requirements))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;
    use crate::feature_bank::derived::TailOutlierThresholds;
    use crate::feature_bank::distribution::NoDistribution;
    use crate::feature_bank::periodicity::NoPeriodicity;
    use crate::feature_bank::quantile::NoQuantiles;
    use crate::feature_bank::runtime::{ActiveIntervalPolicy, ChannelConfig, FeatureBank};
    use crate::policy::Checked;
    use crate::profiles::{CoreMergeProfile, core_merge_profile};
    use crate::windowed::spectral::{
        DirectDft, DirectDftWorkspace, KeepDc, PeriodicHann, Radix2Fft, Radix2FftWorkspace,
        Rectangular, RemoveMean, SpectralConfig,
    };

    type Online<S> = CoreMergeProfile<Checked, S>;
    type Bank<'a, S, const CHANNELS: usize = 1> = FeatureBank<
        'a,
        Online<S>,
        NoDistribution<u32>,
        CHANNELS,
        32,
        2,
        1,
        0,
        NoQuantiles,
        NoPeriodicity,
        S,
    >;

    fn bank_config<S: SpectralWord + BankWord>(
        channel_id: u32,
        frame_every: u32,
        lo: S,
        hi: S,
    ) -> ChannelConfig<2, 0, S> {
        ChannelConfig {
            channel_id,
            horizons: [16, 32],
            frame_every: NonZeroU32::new(frame_every).unwrap(),
            interval_every: const { NonZeroU32::new(8).unwrap() },
            rolling_every: const { NonZeroU32::new(4).unwrap() },
            periodicity_every: const { NonZeroU32::new(4).unwrap() },
            rolling_threshold: S::ZERO,
            selected_lags: [],
            tail_outliers: TailOutlierThresholds::new(lo, lo, hi, hi).unwrap(),
        }
    }

    #[test]
    fn spectral_cache_tracks_horizon_cadence_overlap_reconfigure_reset_and_oracle() {
        assert_eq!(NoSpectralCache.state_bytes(), 0);
        assert_eq!(NoSpectralCache.workspace_bytes(), 0);

        let profile = SpectralProfile::<Radix2Fft, PeriodicHann, RemoveMean, 16, i16>::new(
            SpectralConfig::new(8_000, 3, 9, 10).unwrap(),
        )
        .unwrap();
        assert_eq!(
            SpectralCache::<_, _, _, 16, 2, i16>::new(profile, 2, NonZeroU32::MIN),
            Err(Error::InvalidConfiguration)
        );
        // 50%-overlap hop (`every = 8` for `N = 16`): warm-up at sample 8 returns `NotDue`, then
        // samples 16, 24, 32, 40, 48 refresh and match standalone evaluation.
        let every = const { NonZeroU32::new(8).unwrap() };
        let mut cache = SpectralCache::<_, _, _, 16, 2, i16>::new(profile, 0, every).unwrap();
        assert_eq!(cache.profile(), profile);
        assert_eq!(cache.horizon_index(), 0);
        assert_eq!(cache.every(), every);
        assert_eq!(cache.configuration_epoch(), 0);
        let req = cache.requirements();
        assert_eq!(req.horizon_index, 0);
        assert_eq!(req.transform_samples, 16);
        assert_eq!(req.cache_bytes, size_of_val(&cache));
        assert_eq!(req.workspace_bytes, size_of::<Radix2FftWorkspace<16>>());

        let mut workspace = Radix2FftWorkspace::new();
        let mut storage = [[0_i16; 32]; 1];
        let mut bank = Bank::new(
            &mut storage,
            [core_merge_profile()],
            NoDistribution::new(),
            [bank_config(909, 1, -20_000, 20_000)],
        )
        .unwrap();
        assert_eq!(cache.value(bank.channel_status(0).unwrap()), None);
        let mut raw = VecDeque::new();

        for step in 1_i32..=48 {
            let sample = (((step * 7_919) & 0xffff) - 32_768) as i16;
            if raw.len() == 32 {
                raw.pop_front();
            }
            raw.push_back(sample);
            let frame = bank.update(0, sample).unwrap().unwrap();
            let hdr = frame.header();
            let st = frame.channel_status();
            let refresh = cache.refresh_from_frame(&frame, &mut workspace).unwrap();
            if step >= 16 && step % 8 == 0 {
                assert_eq!(refresh, SpectralRefresh::Refreshed(profile.requirements()));
                let suffix: std::vec::Vec<i16> = raw.iter().rev().take(16).copied().rev().collect();
                let mut oracle_ws = Radix2FftWorkspace::new();
                let expected = profile
                    .evaluate(suffix.as_slice(), &mut oracle_ws)
                    .unwrap()
                    .values;
                let cached = cache.value(st).unwrap();
                assert_eq!(cached.value, expected);
                assert_eq!(cached.age_samples, 0);
                assert_eq!(cached.evaluated_at_revision, hdr.channel_revision);
                assert_eq!(cached.evaluated_at_samples, hdr.samples_seen);
                assert_eq!(
                    cache
                        .profile()
                        .bin_frequency(cached.value.distribution.unwrap().dominant_bin.get())
                        .unwrap()
                        .denominator
                        .get(),
                    16
                );
                if step == 48 {
                    // Same-revision replay is idempotent.
                    assert_eq!(
                        cache.refresh_from_frame(&frame, &mut workspace),
                        Ok(SpectralRefresh::Refreshed(profile.requirements()))
                    );
                }
            } else {
                assert_eq!(refresh, SpectralRefresh::NotDue);
                if step > 16 {
                    let cached = cache.value(st).unwrap();
                    assert_eq!(cached.age_samples, (step % 8) as u64);
                    let mut older = st;
                    older.revision = cached.evaluated_at_revision - 1;
                    older.samples_seen = cached.evaluated_at_samples - 1;
                    assert_eq!(cache.value(older), None);
                    let mut shifted = st;
                    shifted.revision += 1;
                    assert_eq!(cache.value(shifted), None);
                    let mut other_ch = st;
                    other_ch.channel_index = 1;
                    assert_eq!(cache.value(other_ch), None);
                    let mut other_id = st;
                    other_id.channel_id = 999;
                    assert_eq!(cache.value(other_id), None);
                }
            }
        }
        let final_status = bank.channel_status(0).unwrap();

        // No-op, invalid horizon, single-field `reconfigure` checks, populated epoch overflow, `reset`.
        let populated = cache;
        assert!(!cache.reconfigure(profile, 0, every).unwrap());
        assert_eq!(cache, populated);
        assert_eq!(
            cache.reconfigure(profile, 2, every),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(cache, populated);

        let variants = [
            (
                SpectralProfile::new(SpectralConfig::new(16_000, 3, 9, 10).unwrap()).unwrap(),
                0,
                every,
            ),
            (
                SpectralProfile::new(SpectralConfig::new(8_000, 4, 9, 10).unwrap()).unwrap(),
                0,
                every,
            ),
            (
                SpectralProfile::new(SpectralConfig::new(8_000, 3, 8, 10).unwrap()).unwrap(),
                0,
                every,
            ),
            (
                SpectralProfile::new(SpectralConfig::new(8_000, 3, 9, 11).unwrap()).unwrap(),
                0,
                every,
            ),
            (profile, 1, every),
            (profile, 0, const { NonZeroU32::new(32).unwrap() }),
        ];
        for (idx, (p, h, e)) in variants.into_iter().enumerate() {
            let mut probe = populated;
            assert!(probe.reconfigure(p, h, e).unwrap(), "variant {idx}");
            assert_eq!(probe.profile(), p);
            assert_eq!(probe.horizon_index(), h);
            assert_eq!(probe.every(), e);
            assert_eq!(probe.configuration_epoch(), 1);
            assert_eq!(probe.value(final_status), None);
        }

        let mut ovf = populated;
        ovf.configuration_epoch = u32::MAX;
        let at_max = ovf;
        assert_eq!(ovf.reconfigure(profile, 1, every), Err(Error::Overflow));
        assert_eq!(ovf, at_max);

        cache.reset();
        assert_eq!(cache.configuration_epoch(), 0);
        assert_eq!(cache.value(final_status), None);
    }

    #[test]
    fn spectral_cache_enforces_transactional_errors_provenance_keep_dc_and_all_words() {
        // Populated cache + workspace stay bit-identical on mismatched configured horizon & cadence.
        let profile = SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, 32, i16>::new(
            SpectralConfig::new(8_000, 4, 9, 10).unwrap(),
        )
        .unwrap();
        let mut cache = SpectralCache::<_, _, _, 32, 2, i16>::new(
            profile,
            1,
            const { NonZeroU32::new(16).unwrap() },
        )
        .unwrap();
        let mut workspace = Radix2FftWorkspace::new();
        let mut storage = [[0_i16; 32]; 2];
        let mut bank = Bank::<i16, 2>::new(
            &mut storage,
            [core_merge_profile(), core_merge_profile()],
            NoDistribution::new(),
            [
                bank_config(10, 2, -20_000, 20_000),
                bank_config(20, 2, -20_000, 20_000),
            ],
        )
        .unwrap();
        // `frame_every = 2, every = 16` happy path: sample 16 warms up (`NotDue`), sample 32 refreshes.
        for step in 1_i16..=32 {
            let frame = bank.update(0, step * 50).unwrap();
            assert_eq!(frame.is_some(), step % 2 == 0);
            if let Some(f) = frame {
                let res = cache.refresh_from_frame(&f, &mut workspace).unwrap();
                assert_eq!(matches!(res, SpectralRefresh::Refreshed(_)), step == 32);
            }
        }
        let cache_before = cache;
        let ws_before = workspace.clone();

        // Wrong configured horizon (`horizons[1] = 24 != 32`) fails immediately without mutation.
        let mut bad_h_store = [[0_i16; 32]; 1];
        let mut bad_h_cfg = bank_config(10, 2, -20_000, 20_000);
        bad_h_cfg.horizons = [16, 24];
        let mut bad_h_bank = Bank::new(
            &mut bad_h_store,
            [core_merge_profile()],
            NoDistribution::new(),
            [bad_h_cfg],
        )
        .unwrap();
        let _ = bad_h_bank.update(0, 1).unwrap();
        let bad_h_frame = bad_h_bank.update(0, 2).unwrap().unwrap();
        assert_eq!(
            cache.refresh_from_frame(&bad_h_frame, &mut workspace),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(cache, cache_before);
        assert_eq!(workspace, ws_before);

        // Incompatible cadence (`16 % 3 != 0`) preserves populated cache and workspace.
        let mut s2 = [[0_i16; 32]; 1];
        let mut b2 = Bank::new(
            &mut s2,
            [core_merge_profile()],
            NoDistribution::new(),
            [bank_config(10, 3, -20_000, 20_000)],
        )
        .unwrap();
        assert!(b2.update(0, 1).unwrap().is_none());
        assert!(b2.update(0, 2).unwrap().is_none());
        let frame3 = b2.update(0, 3).unwrap().unwrap();
        assert_eq!(
            cache.refresh_from_frame(&frame3, &mut workspace),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(cache, cache_before);
        assert_eq!(workspace, ws_before);

        // Cross-channel frame (`channel_index = 1`) rejected on both refresh and read.
        for s in 1_i16..=32 {
            let _ = bank.update(1, s).unwrap();
        }
        assert_eq!(cache.value(bank.channel_status(1).unwrap()), None);
        let _ = bank.update(1, 33).unwrap();
        let ch1_frame = bank.update(1, 34).unwrap().unwrap();
        assert_eq!(
            cache.refresh_from_frame(&ch1_frame, &mut workspace),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(cache, cache_before);
        assert_eq!(workspace, ws_before);

        // Separate bank with different `channel_id` at `channel_index = 0` rejected.
        let mut s_diff_id = [[0_i16; 32]; 1];
        let mut b_diff_id = Bank::new(
            &mut s_diff_id,
            [core_merge_profile()],
            NoDistribution::new(),
            [bank_config(99, 2, -20_000, 20_000)],
        )
        .unwrap();
        let _ = b_diff_id.update(0, 1).unwrap();
        let diff_id_frame = b_diff_id.update(0, 2).unwrap().unwrap();
        assert_eq!(
            cache.refresh_from_frame(&diff_id_frame, &mut workspace),
            Err(Error::ViewContractViolation)
        );

        // Older channel revision rejected.
        let mut s_old = [[0_i16; 32]; 1];
        let mut b_old = Bank::new(
            &mut s_old,
            [core_merge_profile()],
            NoDistribution::new(),
            [bank_config(10, 2, -20_000, 20_000)],
        )
        .unwrap();
        let _ = b_old.update(0, 1).unwrap();
        let old_frame = b_old.update(0, 2).unwrap().unwrap();
        assert_eq!(
            cache.refresh_from_frame(&old_frame, &mut workspace),
            Err(Error::ViewContractViolation)
        );

        // `bank.reconfigure` invalidates queries and requires `cache.reset()`.
        let mut reconf_cfg = bank_config(10, 2, -20_000, 20_000);
        reconf_cfg.rolling_threshold = 7;
        let _ = bank
            .reconfigure(0, reconf_cfg, ActiveIntervalPolicy::Preserve)
            .unwrap();
        let st_reconf = bank.channel_status(0).unwrap();
        assert_eq!(cache.value(st_reconf), None);
        let _ = bank.update(0, 100).unwrap();
        let f_reconf = bank.update(0, 200).unwrap().unwrap();
        assert_eq!(
            cache.refresh_from_frame(&f_reconf, &mut workspace),
            Err(Error::ViewContractViolation)
        );
        cache.reset();
        assert_eq!(
            cache.refresh_from_frame(&f_reconf, &mut workspace),
            Ok(SpectralRefresh::NotDue)
        );

        // `bank.reset_channel` invalidates queries and requires `cache.reset()`.
        for step in 35_i16..=48 {
            if let Some(f) = bank.update(0, step * 10).unwrap() {
                let _ = cache.refresh_from_frame(&f, &mut workspace).unwrap();
            }
        }
        assert!(cache.value(bank.channel_status(0).unwrap()).is_some());
        let _ = bank.reset_channel(0).unwrap();
        for step in 1_i16..=32 {
            let frame = bank.update(0, step * 15).unwrap();
            if step == 32 {
                let f = frame.unwrap();
                assert_eq!(cache.value(f.channel_status()), None);
                assert_eq!(
                    cache.refresh_from_frame(&f, &mut workspace),
                    Err(Error::ViewContractViolation)
                );
                cache.reset();
                assert_eq!(
                    cache.refresh_from_frame(&f, &mut workspace),
                    Ok(SpectralRefresh::Refreshed(profile.requirements()))
                );
            }
        }

        // `DirectDft` + `KeepDc` across `i8`, `u8`, and `u16` match standalone evaluation.
        fn check_word<S: SpectralWord + BankWord>(lo: S, hi: S, a: S, b: S) {
            let dft = SpectralProfile::<DirectDft, Rectangular, KeepDc, 16, S>::new(
                SpectralConfig::new(4_000, 2, 8, 10).unwrap(),
            )
            .unwrap();
            let mut dc = SpectralCache::<_, _, _, 16, 2, S>::new(
                dft,
                0,
                const { NonZeroU32::new(16).unwrap() },
            )
            .unwrap();
            let mut dws = DirectDftWorkspace::new();
            let mut st = [[S::ZERO; 32]; 1];
            let mut bank = Bank::new(
                &mut st,
                [core_merge_profile()],
                NoDistribution::new(),
                [bank_config(1, 1, lo, hi)],
            )
            .unwrap();
            let mut seq = [S::ZERO; 16];
            for (i, slot) in seq.iter_mut().enumerate() {
                let v = if i % 2 == 0 { a } else { b };
                *slot = v;
                let f = bank.update(0, v).unwrap().unwrap();
                let res = dc.refresh_from_frame(&f, &mut dws).unwrap();
                assert_eq!(matches!(res, SpectralRefresh::Refreshed(_)), i == 15);
            }
            let mut oracle_ws = DirectDftWorkspace::new();
            let exp = dft.evaluate(&seq[..], &mut oracle_ws).unwrap().values;
            assert_eq!(
                dc.value(bank.channel_status(0).unwrap()).unwrap().value,
                exp
            );
        }
        check_word::<i8>(-100, 100, -40, 80);
        check_word::<u8>(10, 240, 40, 200);
        check_word::<u16>(100, 60_000, 1_000, 5_000);
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_spectral_cache_evaluates_at_compile_time() {
        const SUMMARY: (usize, u8, u64, u32) = {
            let cfg = match SpectralConfig::new(8_000, 2, 9, 10) {
                Ok(c) => c,
                Err(_) => panic!(),
            };
            let profile =
                match SpectralProfile::<DirectDft, Rectangular, RemoveMean, 8, i16>::new(cfg) {
                    Ok(p) => p,
                    Err(_) => panic!(),
                };
            let mut cache = match SpectralCache::<_, _, _, 8, 1, i16>::new(
                profile,
                0,
                const { NonZeroU32::new(8).unwrap() },
            ) {
                Ok(c) => c,
                Err(_) => panic!(),
            };
            let mut ws = DirectDftWorkspace::new();
            let mut storage = [[0_i16; 8]; 1];
            let bcfg = ChannelConfig {
                channel_id: 1,
                horizons: [8],
                frame_every: NonZeroU32::MIN,
                interval_every: const { NonZeroU32::new(8).unwrap() },
                rolling_every: NonZeroU32::MIN,
                periodicity_every: NonZeroU32::MIN,
                rolling_threshold: 0_i16,
                selected_lags: [],
                tail_outliers: match TailOutlierThresholds::new(-100, -10, 10, 100) {
                    Ok(t) => t,
                    Err(_) => panic!(),
                },
            };
            let mut bank = match FeatureBank::<
                Online<i16>,
                NoDistribution<u32>,
                1,
                8,
                1,
                1,
                0,
                NoQuantiles,
                NoPeriodicity,
                i16,
            >::new(
                &mut storage,
                [core_merge_profile()],
                NoDistribution::new(),
                [bcfg],
            ) {
                Ok(b) => b,
                Err(_) => panic!(),
            };
            let samples = [0_i16, 100, 0, -100, 0, 100, 0, -100];
            let mut i = 0;
            let mut bins = 0;
            while i < 8 {
                let frame = match bank.update(0, samples[i]) {
                    Ok(Some(f)) => f,
                    _ => panic!(),
                };
                match cache.refresh_from_frame(&frame, &mut ws) {
                    Ok(SpectralRefresh::Refreshed(r)) => bins = r.frequency_bins,
                    Ok(SpectralRefresh::NotDue) => {}
                    Err(_) => panic!(),
                }
                i += 1;
            }
            let st8 = match bank.channel_status(0) {
                Some(s) => s,
                None => panic!(),
            };
            let (dom_bin, age) = match cache.value(st8) {
                Some(f) => match f.value.distribution {
                    Some(d) => (d.dominant_bin.get(), f.age_samples),
                    None => panic!(),
                },
                None => panic!(),
            };
            if cache
                .reconfigure(profile, 0, const { NonZeroU32::new(16).unwrap() })
                .is_err()
            {
                panic!();
            }
            (bins, dom_bin, age, cache.configuration_epoch())
        };
        assert_eq!(SUMMARY, (5, 2, 0, 1));
    }
}
