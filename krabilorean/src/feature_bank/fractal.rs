//! Caller-workspace fractal cache coordinated with stable feature-bank frames.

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
use crate::windowed::fractal::{
    FractalOutput, FractalProfile, FractalRequirements, FractalWorkspace, Slot,
};

/// Compile-time-disabled fractal cache selection.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NoFractalCache;

impl NoFractalCache {
    /// Returns zero persistent state bytes.
    pub const fn state_bytes(self) -> usize {
        0
    }

    /// Returns zero caller-workspace bytes.
    pub const fn workspace_bytes(self) -> usize {
        0
    }
}

const _: () = assert!(size_of::<NoFractalCache>() == 0);

/// Outcome of attempting a cadence-controlled fractal refresh.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FractalRefresh {
    /// The frame is not on the configured accepted-sample cadence.
    NotDue,
    /// The selected exact horizon was evaluated and committed.
    Refreshed(FractalRequirements),
}

const _: () = assert!(
    size_of::<Option<FractalRefresh>>() == size_of::<FractalRefresh>()
        && size_of::<Result<FractalRefresh, Error>>() == size_of::<FractalRefresh>()
);

/// Concrete persistent and caller-workspace dimensions for one [`FractalCache`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FractalCacheRequirements {
    /// Selected feature-bank horizon index.
    pub horizon_index: usize,
    /// Maximum accepted profile window length.
    pub maximum_samples: usize,
    /// Configured multiscale point count.
    pub scales: usize,
    /// Persistent cache bytes.
    pub cache_bytes: usize,
    /// Caller-owned selected workspace bytes.
    pub workspace_bytes: usize,
}

/// Cadence-controlled fractal values for one horizon of a feature bank of `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FractalCache<
    const MAX_LEN: usize,
    const SCALES: usize,
    const HORIZONS: usize,
    D: Slot<MAX_LEN, SCALES, S>,
    R: Slot<MAX_LEN, SCALES, S>,
    H: Slot<MAX_LEN, SCALES, S>,
    K: Slot<MAX_LEN, SCALES, S>,
    P: Slot<MAX_LEN, SCALES, S>,
    E: Slot<MAX_LEN, SCALES, S>,
    S: BankWord,
> {
    profile: FractalProfile<MAX_LEN, SCALES, D, R, H, K, P, E, S>,
    horizon_index: IndexBelow<HORIZONS>,
    every: NonZeroU32,
    configuration_epoch: u32,
    source: Option<FrameSource>,
    cached: Cached<FractalOutput<MAX_LEN, SCALES, D, R, H, K, P, E, S>>,
}

const _: () = {
    type Output = FractalOutput<
        16,
        2,
        crate::windowed::fractal::Disabled,
        crate::windowed::fractal::Disabled,
        crate::windowed::fractal::Disabled,
        crate::windowed::fractal::Katz,
        crate::windowed::fractal::Disabled,
        crate::windowed::fractal::Disabled,
        i16,
    >;
    type Cache = FractalCache<
        16,
        2,
        1,
        crate::windowed::fractal::Disabled,
        crate::windowed::fractal::Disabled,
        crate::windowed::fractal::Disabled,
        crate::windowed::fractal::Katz,
        crate::windowed::fractal::Disabled,
        crate::windowed::fractal::Disabled,
        i16,
    >;
    assert!(size_of::<Option<Fresh<Output>>>() == size_of::<Fresh<Output>>());
    assert!(size_of::<Option<Cache>>() == size_of::<Cache>());
    assert!(size_of::<Result<Cache, Error>>() == size_of::<Cache>());
};

impl<
    const MAX_LEN: usize,
    const SCALES: usize,
    const HORIZONS: usize,
    D: Slot<MAX_LEN, SCALES, S>,
    R: Slot<MAX_LEN, SCALES, S>,
    H: Slot<MAX_LEN, SCALES, S>,
    K: Slot<MAX_LEN, SCALES, S>,
    P: Slot<MAX_LEN, SCALES, S>,
    E: Slot<MAX_LEN, SCALES, S>,
    S: BankWord,
> FractalCache<MAX_LEN, SCALES, HORIZONS, D, R, H, K, P, E, S>
{
    /// Creates an empty cache for `horizon_index < HORIZONS`; fails to compile if `HORIZONS == 0`.
    pub const fn new(
        profile: FractalProfile<MAX_LEN, SCALES, D, R, H, K, P, E, S>,
        horizon_index: usize,
        every: NonZeroU32,
    ) -> Result<Self, Error> {
        const {
            assert!(HORIZONS > 0, "FractalCache requires at least one horizon");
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

    /// Returns the selected fractal profile.
    pub const fn profile(&self) -> &FractalProfile<MAX_LEN, SCALES, D, R, H, K, P, E, S> {
        &self.profile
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

    /// Returns concrete cache and selected workspace dimensions.
    pub const fn requirements(&self) -> FractalCacheRequirements {
        FractalCacheRequirements {
            horizon_index: self.horizon_index.get(),
            maximum_samples: MAX_LEN,
            scales: SCALES,
            cache_bytes: size_of::<Self>(),
            workspace_bytes: size_of::<FractalWorkspace<MAX_LEN, SCALES, D, R, H, K, P, E, S>>(),
        }
    }

    /// Clears cached values and channel binding while preserving profile, horizon, cadence, and epoch.
    pub const fn reset(&mut self) {
        self.source = None;
        self.cached = Cached::empty();
    }

    /// Returns the last committed values with source revision and age for `status`, or `None` if empty,
    /// bound to another channel or epoch, or stale.
    #[allow(clippy::type_complexity)]
    pub const fn value(
        &self,
        status: ChannelStatus,
    ) -> Option<Fresh<FractalOutput<MAX_LEN, SCALES, D, R, H, K, P, E, S>>> {
        let Some(bound) = self.source else {
            return None;
        };
        if !bound.matches_status(&status) {
            return None;
        }
        self.cached.fresh(status.revision, status.samples_seen)
    }
}

c0nst::c0nst! {
    impl<
        const MAX_LEN: usize,
        const SCALES: usize,
        const HORIZONS: usize,
        D: Slot<MAX_LEN, SCALES, S>,
        R: Slot<MAX_LEN, SCALES, S>,
        H: Slot<MAX_LEN, SCALES, S>,
        K: Slot<MAX_LEN, SCALES, S>,
        P: Slot<MAX_LEN, SCALES, S>,
        E: Slot<MAX_LEN, SCALES, S>,
        S: BankWord,
    > FractalCache<MAX_LEN, SCALES, HORIZONS, D, R, H, K, P, E, S>
    {
        /// Updates profile, horizon, or cadence transactionally, returning `Ok(false)` on a no-op or `Ok(true)`
        /// after bumping `configuration_epoch` and clearing cached values; fails on invalid horizon or epoch overflow.
        pub c0nst fn reconfigure(
            &mut self,
            profile: FractalProfile<MAX_LEN, SCALES, D, R, H, K, P, E, S>,
            horizon_index: usize,
            every: NonZeroU32,
        ) -> Result<bool, Error>
        where
            S: [c0nst] BankWord,
            E: [c0nst] Slot<MAX_LEN, SCALES, S>,
        {
            if horizon_index >= HORIZONS {
                return Err(Error::InvalidConfiguration);
            }
            if self.profile.same_config(&profile)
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

        /// Evaluates and commits the selected raw suffix on cadence without modifying `workspace` or cache on
        /// [`Error::InvalidConfiguration`], [`Error::ViewContractViolation`], [`Error::CapacityExceeded`], or [`Error::Overflow`].
        #[inline(never)]
        pub c0nst fn refresh_from_frame<
            Online: MergeableOnline,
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
                Online,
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
            workspace: &mut FractalWorkspace<MAX_LEN, SCALES, D, R, H, K, P, E, S>,
        ) -> Result<FractalRefresh, Error>
        where
            S: [c0nst] BankWord,
            D: [c0nst] Slot<MAX_LEN, SCALES, S>,
            R: [c0nst] Slot<MAX_LEN, SCALES, S>,
            H: [c0nst] Slot<MAX_LEN, SCALES, S>,
            K: [c0nst] Slot<MAX_LEN, SCALES, S>,
            P: [c0nst] Slot<MAX_LEN, SCALES, S>,
            E: [c0nst] Slot<MAX_LEN, SCALES, S>,
        {
            let header = frame.header();
            if self.every.get() % header.frame_every.get() != 0 {
                return Err(Error::InvalidConfiguration);
            }
            if let Some(bound) = self.source {
                if !bound.matches(&header) || self.cached.is_older_revision(header.channel_revision)
                {
                    return Err(Error::ViewContractViolation);
                }
            }
            if header.samples_seen % (self.every.get() as u64) != 0 {
                return Ok(FractalRefresh::NotDue);
            }
            let view = frame.raw_horizon_at(self.horizon_index);
            let requirements = const_try!(self.profile.requirements(view.len()));
            let values = const_try!(self.profile.evaluate(&view, workspace));
            self.source = Some(FrameSource::from_header(&header));
            self.cached = Cached::new(values, header.channel_revision, header.samples_seen);
            Ok(FractalRefresh::Refreshed(requirements))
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
    use crate::windowed::fractal::FractalBuilder;

    const SCALES: [usize; 4] = [4, 8, 12, 16];

    type Online<S> = CoreMergeProfile<Checked, S>;
    type Bank<'a, S, const CHANNELS: usize = 1> = FeatureBank<
        'a,
        Online<S>,
        NoDistribution<u32>,
        CHANNELS,
        64,
        2,
        1,
        0,
        NoQuantiles,
        NoPeriodicity,
        S,
    >;

    fn bank_config<S: BankWord>(
        channel_id: u32,
        frame_every: u32,
        lo: S,
        hi: S,
    ) -> ChannelConfig<2, 0, S> {
        ChannelConfig {
            channel_id,
            horizons: [32, 64],
            frame_every: NonZeroU32::new(frame_every).unwrap(),
            interval_every: const { NonZeroU32::new(16).unwrap() },
            rolling_every: const { NonZeroU32::new(4).unwrap() },
            periodicity_every: const { NonZeroU32::new(4).unwrap() },
            rolling_threshold: S::ZERO,
            selected_lags: [],
            tail_outliers: TailOutlierThresholds::new(lo, lo, hi, hi).unwrap(),
        }
    }

    #[test]
    fn fractal_cache_tracks_horizon_cadence_reconfigure_reset_and_oracle() {
        assert_eq!(NoFractalCache.state_bytes(), 0);
        assert_eq!(NoFractalCache.workspace_bytes(), 0);

        let profile = FractalBuilder::<64, 4, i16>::new(SCALES)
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
        assert_eq!(
            FractalCache::<64, 4, 2, _, _, _, _, _, _, i16>::new(profile, 2, NonZeroU32::MIN),
            Err(Error::InvalidConfiguration)
        );
        let every = const { NonZeroU32::new(32).unwrap() };
        let mut cache =
            FractalCache::<64, 4, 2, _, _, _, _, _, _, i16>::new(profile, 1, every).unwrap();
        let mut workspace = FractalWorkspace::new();
        assert_eq!(cache.profile(), &profile);
        assert_eq!(cache.horizon_index(), 1);
        assert_eq!(cache.every(), every);
        assert_eq!(cache.configuration_epoch(), 0);
        let req = cache.requirements();
        assert_eq!(req.horizon_index, 1);
        assert_eq!(req.maximum_samples, 64);
        assert_eq!(req.scales, 4);
        assert_eq!(req.cache_bytes, size_of_val(&cache));
        assert_eq!(req.workspace_bytes, size_of_val(&workspace));

        // Workspace-free Katz+Petrosian selection reports exact zero workspace bytes.
        let zero_ws_profile = FractalBuilder::<64, 4, i16>::new(SCALES)
            .unwrap()
            .katz()
            .petrosian()
            .build()
            .unwrap();
        let zero_ws_cache =
            FractalCache::<64, 4, 2, _, _, _, _, _, _, i16>::new(zero_ws_profile, 0, every)
                .unwrap();
        assert_eq!(zero_ws_cache.requirements().workspace_bytes, 0);

        let mut storage = [[0_i16; 64]; 1];
        let mut bank = Bank::new(
            &mut storage,
            [core_merge_profile()],
            NoDistribution::new(),
            [bank_config(404, 1, -20_000, 20_000)],
        )
        .unwrap();
        assert_eq!(cache.value(bank.channel_status(0).unwrap()), None);
        let mut raw = VecDeque::new();
        for step in 1_i32..=96 {
            let sample = (((step * 7_919 + step * step * 17) & 0xffff) - 32_768) as i16;
            if raw.len() == 64 {
                raw.pop_front();
            }
            raw.push_back(sample);
            let frame = bank.update(0, sample).unwrap().unwrap();
            let hdr = frame.header();
            let st = frame.channel_status();
            let refresh = cache.refresh_from_frame(&frame, &mut workspace).unwrap();
            if step % 32 == 0 {
                let samples: std::vec::Vec<i16> = raw.iter().copied().collect();
                let exp_req = profile.requirements(samples.len()).unwrap();
                assert_eq!(refresh, FractalRefresh::Refreshed(exp_req));
                let mut oracle_ws = FractalWorkspace::new();
                let expected = profile
                    .evaluate(samples.as_slice(), &mut oracle_ws)
                    .unwrap();
                let cached = cache.value(st).unwrap();
                assert_eq!(cached.value, expected);
                assert_eq!(cached.age_samples, 0);
                assert_eq!(cached.evaluated_at_revision, hdr.channel_revision);
                assert_eq!(cached.evaluated_at_samples, hdr.samples_seen);
                if step == 96 {
                    // Same-revision replay is idempotent.
                    assert_eq!(
                        cache.refresh_from_frame(&frame, &mut workspace),
                        Ok(FractalRefresh::Refreshed(exp_req))
                    );
                }
            } else {
                assert_eq!(refresh, FractalRefresh::NotDue);
                if step > 32 {
                    let cached = cache.value(st).unwrap();
                    assert_eq!(cached.age_samples, (step % 32) as u64);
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

        // Wrapped short horizon (`horizon_index = 0`, 32 samples while ring holds 64) matches oracle.
        let mut short_cache =
            FractalCache::<64, 4, 2, _, _, _, _, _, _, i16>::new(profile, 0, every).unwrap();
        let mut short_ws = FractalWorkspace::new();
        let mut s_short = [[0_i16; 64]; 1];
        let mut b_short = Bank::new(
            &mut s_short,
            [core_merge_profile()],
            NoDistribution::new(),
            [bank_config(405, 1, -20_000, 20_000)],
        )
        .unwrap();
        let mut short_raw = VecDeque::new();
        for step in 1_i32..=96 {
            let sample = (((step * 3_571) & 0xffff) - 32_768) as i16;
            if short_raw.len() == 64 {
                short_raw.pop_front();
            }
            short_raw.push_back(sample);
            let frame = b_short.update(0, sample).unwrap().unwrap();
            let res = short_cache
                .refresh_from_frame(&frame, &mut short_ws)
                .unwrap();
            if step == 96 {
                assert!(matches!(res, FractalRefresh::Refreshed(_)));
                let suffix: std::vec::Vec<i16> =
                    short_raw.iter().rev().take(32).copied().rev().collect();
                let mut oracle_ws = FractalWorkspace::new();
                let expected = profile.evaluate(suffix.as_slice(), &mut oracle_ws).unwrap();
                assert_eq!(
                    short_cache.value(frame.channel_status()).unwrap().value,
                    expected
                );
            }
        }

        // No-op, invalid horizon, single-field `reconfigure` checks, populated epoch overflow, `reset`.
        let populated = cache;
        assert!(!cache.reconfigure(profile, 1, every).unwrap());
        assert_eq!(cache, populated);
        assert_eq!(
            cache.reconfigure(profile, 2, every),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(cache, populated);

        let diff_scales = FractalBuilder::<64, 4, i16>::new([4, 8, 12, 20])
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
        let diff_tol = FractalBuilder::<64, 4, i16>::new(SCALES)
            .unwrap()
            .detrended_fluctuation()
            .rescaled_range()
            .higuchi()
            .katz()
            .petrosian()
            .sample_entropy::<2>(251)
            .unwrap()
            .build()
            .unwrap();
        for (p, h, e) in [
            (diff_scales, 1, every),
            (diff_tol, 1, every),
            (profile, 0, every),
            (profile, 1, const { NonZeroU32::new(16).unwrap() }),
        ] {
            let mut probe = populated;
            assert!(probe.reconfigure(p, h, e).unwrap());
            assert_eq!(probe.profile(), &p);
            assert_eq!(probe.horizon_index(), h);
            assert_eq!(probe.every(), e);
            assert_eq!(probe.configuration_epoch(), 1);
            assert_eq!(probe.value(final_status), None);
        }

        let mut ovf = populated;
        ovf.configuration_epoch = u32::MAX;
        let at_max = ovf;
        assert_eq!(ovf.reconfigure(profile, 0, every), Err(Error::Overflow));
        assert_eq!(ovf, at_max);

        cache.reset();
        assert_eq!(cache.configuration_epoch(), 0);
        assert_eq!(cache.value(final_status), None);
    }

    #[test]
    fn fractal_cache_enforces_transactional_errors_provenance_and_all_six_words() {
        // Populated cache + workspace stay bit-identical on `CapacityExceeded`.
        let small = FractalBuilder::<16, 2, i16>::new([4, 8])
            .unwrap()
            .detrended_fluctuation()
            .build()
            .unwrap();
        let mut cache = FractalCache::<16, 2, 2, _, _, _, _, _, _, i16>::new(
            small,
            0,
            const { NonZeroU32::new(8).unwrap() },
        )
        .unwrap();
        let mut ws = FractalWorkspace::new();
        let mut storage = [[0_i16; 64]; 1];
        let mut bank = Bank::new(
            &mut storage,
            [core_merge_profile()],
            NoDistribution::new(),
            [bank_config(404, 1, -100, 100)],
        )
        .unwrap();
        for s in 1_i16..=16 {
            let f = bank.update(0, s * 3).unwrap().unwrap();
            let res = cache.refresh_from_frame(&f, &mut ws).unwrap();
            assert_eq!(matches!(res, FractalRefresh::Refreshed(_)), s % 8 == 0);
        }
        for s in 17_i16..=23 {
            let f = bank.update(0, s * 3).unwrap().unwrap();
            assert_eq!(
                cache.refresh_from_frame(&f, &mut ws),
                Ok(FractalRefresh::NotDue)
            );
        }
        let cache_before = cache;
        let ws_before = ws.clone();
        let f24 = bank.update(0, 72).unwrap().unwrap();
        assert_eq!(
            cache.refresh_from_frame(&f24, &mut ws),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(cache, cache_before);
        assert_eq!(ws, ws_before);

        // Incompatible cadence (`8 % 3 != 0`) preserves populated cache and workspace.
        let mut s2 = [[0_i16; 64]; 1];
        let mut b2 = Bank::new(
            &mut s2,
            [core_merge_profile()],
            NoDistribution::new(),
            [bank_config(404, 3, -100, 100)],
        )
        .unwrap();
        assert!(b2.update(0, 1).unwrap().is_none());
        assert!(b2.update(0, 2).unwrap().is_none());
        let f3 = b2.update(0, 3).unwrap().unwrap();
        assert_eq!(
            cache.refresh_from_frame(&f3, &mut ws),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(cache, cache_before);
        assert_eq!(ws, ws_before);

        // Katz `Error::Overflow` inside `evaluate` leaves populated cache and DFA workspace intact.
        let katz_dfa = FractalBuilder::<16, 2, i32>::new([4, 8])
            .unwrap()
            .detrended_fluctuation()
            .katz()
            .build()
            .unwrap();
        let mut katz_cache = FractalCache::<16, 2, 1, _, _, _, _, _, _, i32>::new(
            katz_dfa,
            0,
            const { NonZeroU32::new(5).unwrap() },
        )
        .unwrap();
        let mut katz_ws = FractalWorkspace::new();
        let mut k_store = [[0_i32; 5]; 1];
        let k_cfg = ChannelConfig {
            channel_id: 1,
            horizons: [5],
            frame_every: NonZeroU32::MIN,
            interval_every: const { NonZeroU32::new(5).unwrap() },
            rolling_every: NonZeroU32::MIN,
            periodicity_every: NonZeroU32::MIN,
            rolling_threshold: 0_i32,
            selected_lags: [],
            tail_outliers: TailOutlierThresholds::new(-100, -10, 10, 100).unwrap(),
        };
        let mut k_bank = FeatureBank::<
            Online<i32>,
            NoDistribution<u32>,
            1,
            5,
            1,
            1,
            0,
            NoQuantiles,
            NoPeriodicity,
            i32,
        >::new(
            &mut k_store,
            [core_merge_profile()],
            NoDistribution::new(),
            [k_cfg],
        )
        .unwrap();
        for s in [10_i32, -20, 30, -10, 40] {
            let f = k_bank.update(0, s).unwrap().unwrap();
            let _ = katz_cache.refresh_from_frame(&f, &mut katz_ws).unwrap();
        }
        assert!(
            katz_cache
                .value(k_bank.channel_status(0).unwrap())
                .is_some()
        );
        let katz_before = katz_cache;
        let katz_ws_before = katz_ws.clone();
        // Path length overflows Katz's log2 ratio on 5 full-scale `i32` extrema.
        let overflow_seq = [i32::MIN, i32::MAX, i32::MIN, i32::MAX, i32::MIN + 1];
        for (i, s) in overflow_seq.into_iter().enumerate() {
            let f = k_bank.update(0, s).unwrap().unwrap();
            let res = katz_cache.refresh_from_frame(&f, &mut katz_ws);
            if i < 4 {
                assert_eq!(res, Ok(FractalRefresh::NotDue));
            } else {
                assert_eq!(res, Err(Error::Overflow));
            }
        }
        assert_eq!(katz_cache, katz_before);
        assert_eq!(katz_ws, katz_ws_before);

        // Multi-channel binding, `channel_id` mismatch, older revision, `bank.reconfigure`, `bank.reset_channel`.
        let full = FractalBuilder::<64, 2, i16>::new([4, 8])
            .unwrap()
            .katz()
            .build()
            .unwrap();
        let mut bound = FractalCache::<64, 2, 2, _, _, _, _, _, _, i16>::new(
            full,
            0,
            const { NonZeroU32::new(4).unwrap() },
        )
        .unwrap();
        let mut full_ws = FractalWorkspace::new();
        let mut s_two = [[0_i16; 64]; 2];
        let mut b_two = Bank::<i16, 2>::new(
            &mut s_two,
            [core_merge_profile(), core_merge_profile()],
            NoDistribution::new(),
            [bank_config(10, 2, -100, 100), bank_config(20, 2, -100, 100)],
        )
        .unwrap();
        // `frame_every = 2, every = 4` happy path on channel 0.
        for step in 1_i16..=4 {
            let frame = b_two.update(0, step * 9).unwrap();
            assert_eq!(frame.is_some(), step % 2 == 0);
            if let Some(f) = frame {
                let r = bound.refresh_from_frame(&f, &mut full_ws).unwrap();
                assert_eq!(matches!(r, FractalRefresh::Refreshed(_)), step == 4);
            }
        }
        let bound_before = bound;
        let full_ws_before = full_ws.clone();

        for s in 1_i16..=4 {
            let _ = b_two.update(1, s).unwrap();
        }
        assert_eq!(bound.value(b_two.channel_status(1).unwrap()), None);
        let _ = b_two.update(1, 5).unwrap();
        let ch1_frame = b_two.update(1, 6).unwrap().unwrap();
        assert_eq!(
            bound.refresh_from_frame(&ch1_frame, &mut full_ws),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(bound, bound_before);
        assert_eq!(full_ws, full_ws_before);

        let mut s_diff_id = [[0_i16; 64]; 1];
        let mut b_diff_id = Bank::new(
            &mut s_diff_id,
            [core_merge_profile()],
            NoDistribution::new(),
            [bank_config(99, 2, -100, 100)],
        )
        .unwrap();
        let _ = b_diff_id.update(0, 1).unwrap();
        let diff_id_frame = b_diff_id.update(0, 2).unwrap().unwrap();
        assert_eq!(
            bound.refresh_from_frame(&diff_id_frame, &mut full_ws),
            Err(Error::ViewContractViolation)
        );

        let mut s_old = [[0_i16; 64]; 1];
        let mut b_old = Bank::new(
            &mut s_old,
            [core_merge_profile()],
            NoDistribution::new(),
            [bank_config(10, 2, -100, 100)],
        )
        .unwrap();
        let _ = b_old.update(0, 1).unwrap();
        let old_frame = b_old.update(0, 2).unwrap().unwrap();
        assert_eq!(
            bound.refresh_from_frame(&old_frame, &mut full_ws),
            Err(Error::ViewContractViolation)
        );

        let mut reconf_cfg = bank_config(10, 2, -100, 100);
        reconf_cfg.rolling_threshold = 7;
        let _ = b_two
            .reconfigure(0, reconf_cfg, ActiveIntervalPolicy::Preserve)
            .unwrap();
        let st_reconf = b_two.channel_status(0).unwrap();
        assert_eq!(bound.value(st_reconf), None);
        let _ = b_two.update(0, 45).unwrap();
        let f_reconf = b_two.update(0, 54).unwrap().unwrap();
        assert_eq!(
            bound.refresh_from_frame(&f_reconf, &mut full_ws),
            Err(Error::ViewContractViolation)
        );
        bound.reset();
        let _ = b_two.update(0, 63).unwrap();
        let f8 = b_two.update(0, 72).unwrap().unwrap();
        assert!(matches!(
            bound.refresh_from_frame(&f8, &mut full_ws).unwrap(),
            FractalRefresh::Refreshed(_)
        ));

        let _ = b_two.reset_channel(0).unwrap();
        for step in 1_i16..=8 {
            let frame = b_two.update(0, step * 5).unwrap();
            if step == 8 {
                let f = frame.unwrap();
                assert_eq!(bound.value(f.channel_status()), None);
                assert_eq!(
                    bound.refresh_from_frame(&f, &mut full_ws),
                    Err(Error::ViewContractViolation)
                );
                bound.reset();
                assert!(matches!(
                    bound.refresh_from_frame(&f, &mut full_ws).unwrap(),
                    FractalRefresh::Refreshed(_)
                ));
            }
        }

        // All six `BankWord`s (`i8`, `u8`, `i16`, `u16`, `i32`, `u32`) match standalone evaluation.
        fn check_word<S: BankWord>(lo: S, hi: S, seq: [S; 8]) {
            let p = FractalBuilder::<64, 2, S>::new([4, 8])
                .unwrap()
                .katz()
                .petrosian()
                .build()
                .unwrap();
            let mut c = FractalCache::<64, 2, 2, _, _, _, _, _, _, S>::new(
                p,
                0,
                const { NonZeroU32::new(8).unwrap() },
            )
            .unwrap();
            assert!(
                !c.reconfigure(p, 0, const { NonZeroU32::new(8).unwrap() })
                    .unwrap()
            );
            let mut w = FractalWorkspace::new();
            let mut st = [[S::ZERO; 64]; 1];
            let mut b = Bank::new(
                &mut st,
                [core_merge_profile()],
                NoDistribution::new(),
                [bank_config(1, 1, lo, hi)],
            )
            .unwrap();
            for (i, s) in seq.into_iter().enumerate() {
                let f = b.update(0, s).unwrap().unwrap();
                let res = c.refresh_from_frame(&f, &mut w).unwrap();
                assert_eq!(matches!(res, FractalRefresh::Refreshed(_)), i == 7);
            }
            let mut oracle_ws = FractalWorkspace::new();
            let exp = p.evaluate(&seq[..], &mut oracle_ws).unwrap();
            assert_eq!(c.value(b.channel_status(0).unwrap()).unwrap().value, exp);
        }
        check_word::<i8>(-50, 50, [-40, 20, -10, 30, -25, 15, -35, 45]);
        check_word::<u8>(10, 240, [20, 180, 40, 220, 60, 200, 80, 240]);
        check_word::<i16>(-1_000, 1_000, [-500, 300, -200, 600, -100, 400, -300, 700]);
        check_word::<u16>(
            100,
            60_000,
            [500, 40_000, 1_000, 50_000, 2_000, 45_000, 3_000, 55_000],
        );
        check_word::<i32>(
            -100_000,
            100_000,
            [
                10_000, -20_000, 30_000, -15_000, 5_000, 25_000, -5_000, 15_000,
            ],
        );
        check_word::<u32>(
            100,
            200_000,
            [
                1_000, 90_000, 5_000, 150_000, 20_000, 120_000, 10_000, 180_000,
            ],
        );
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_fractal_cache_evaluates_at_compile_time() {
        const SUMMARY: (usize, u32, u64, u64, u32) = {
            let profile = match FractalBuilder::<16, 2, i16>::new([4, 8]) {
                Ok(b) => match b.katz().petrosian().sample_entropy::<2>(20) {
                    Ok(b) => match b.build() {
                        Ok(p) => p,
                        Err(_) => panic!(),
                    },
                    Err(_) => panic!(),
                },
                Err(_) => panic!(),
            };
            let profile2 = match FractalBuilder::<16, 2, i16>::new([4, 8]) {
                Ok(b) => match b.katz().petrosian().sample_entropy::<2>(25) {
                    Ok(b) => match b.build() {
                        Ok(p) => p,
                        Err(_) => panic!(),
                    },
                    Err(_) => panic!(),
                },
                Err(_) => panic!(),
            };
            let mut cache = match FractalCache::<16, 2, 1, _, _, _, _, _, _, i16>::new(
                profile,
                0,
                const { NonZeroU32::new(8).unwrap() },
            ) {
                Ok(c) => c,
                Err(_) => panic!(),
            };
            let mut ws = FractalWorkspace::new();
            let mut storage = [[0_i16; 16]; 1];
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
                16,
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
            let samples = [0_i16, 20, -10, 30, -20, 10, -30, 40];
            let mut i = 0;
            let mut count = 0;
            while i < 8 {
                let frame = match bank.update(0, samples[i]) {
                    Ok(Some(f)) => f,
                    _ => panic!(),
                };
                match cache.refresh_from_frame(&frame, &mut ws) {
                    Ok(FractalRefresh::Refreshed(r)) => count = r.samples,
                    Ok(FractalRefresh::NotDue) => {}
                    Err(_) => panic!(),
                }
                i += 1;
            }
            let st8 = match bank.channel_status(0) {
                Some(s) => s,
                None => panic!(),
            };
            let (sign_changes, template_matches, age) = match cache.value(st8) {
                Some(f) => (
                    f.value.petrosian.difference_sign_changes,
                    f.value.sample_entropy.template_matches,
                    f.age_samples,
                ),
                None => panic!(),
            };
            match cache.reconfigure(profile2, 0, const { NonZeroU32::new(8).unwrap() }) {
                Ok(true) => {}
                _ => panic!(),
            }
            (
                count,
                sign_changes,
                template_matches,
                age,
                cache.configuration_epoch(),
            )
        };
        assert_eq!(SUMMARY, (8, 6, 6, 0, 1));
    }
}
