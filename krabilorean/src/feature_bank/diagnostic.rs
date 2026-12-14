//! Caller-workspace diagnostic cache coordinated with stable feature-bank frames.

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
use crate::policy::CounterWord;
use crate::view::SampleView;
use crate::windowed::diagnostic::{
    DiagnosticProfile, DiagnosticRequirements, DiagnosticValues, DiagnosticWord,
    DiagnosticWorkspace,
};

/// Compile-time-disabled diagnostic cache selection.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NoDiagnosticCache;

impl NoDiagnosticCache {
    /// Returns zero persistent state bytes.
    pub const fn state_bytes(self) -> usize {
        0
    }

    /// Returns zero caller-workspace bytes.
    pub const fn workspace_bytes(self) -> usize {
        0
    }
}

const _: () = assert!(size_of::<NoDiagnosticCache>() == 0);

/// Work performed by one successful all-horizon cache refresh.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DiagnosticCacheWork<const HORIZONS: usize> {
    /// Per-horizon diagnostic requirements in configured order.
    pub horizons: [DiagnosticRequirements; HORIZONS],
    /// Total exact sample-view reads across all horizons.
    pub total_sample_reads: usize,
    /// Total shared-difference artifact reads across all horizons.
    pub total_difference_reduction_reads: usize,
    /// Total transition and delayed-pair increments across all horizons.
    pub total_pair_increments: usize,
    /// Total matrix cell reads across all horizons.
    pub total_matrix_cell_reads: usize,
    /// Total matrix zero writes across all horizons.
    pub total_matrix_zero_writes: usize,
}

/// Outcome of attempting a cadence-controlled diagnostic refresh.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticRefresh<const HORIZONS: usize> {
    /// The frame is not on the configured accepted-sample cadence.
    NotDue,
    /// Every horizon was evaluated and committed atomically.
    Refreshed(DiagnosticCacheWork<HORIZONS>),
}

const _: () = assert!(
    size_of::<Option<DiagnosticRefresh<1>>>() == size_of::<DiagnosticRefresh<1>>()
        && size_of::<Result<DiagnosticRefresh<1>, Error>>() == size_of::<DiagnosticRefresh<1>>()
        && size_of::<Option<Fresh<DiagnosticValues<u8, i16>>>>()
            == size_of::<Fresh<DiagnosticValues<u8, i16>>>()
);

/// Concrete persistent and caller-workspace dimensions for one [`DiagnosticCache`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DiagnosticCacheRequirements {
    /// Rolling horizon slots.
    pub horizons: usize,
    /// Maximum samples accepted by each diagnostic evaluation.
    pub maximum_samples: usize,
    /// Complete-domain symbol count.
    pub symbols: usize,
    /// Persistent cache bytes.
    pub cache_bytes: usize,
    /// Caller-owned reusable workspace bytes.
    pub workspace_bytes: usize,
}

/// Cadence-controlled scalar diagnostics for every horizon of a feature bank of `S` samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DiagnosticCache<
    const MAX_LEN: usize,
    const SYMBOLS: usize,
    const HORIZONS: usize,
    C: CounterWord,
    S: DiagnosticWord + BankWord,
> {
    profile: DiagnosticProfile<MAX_LEN, SYMBOLS, C, S>,
    every: NonZeroU32,
    configuration_epoch: u32,
    source: Option<FrameSource>,
    cached: [Cached<DiagnosticValues<C, S>>; HORIZONS],
}

const _: () = assert!(
    size_of::<Option<DiagnosticCache<16, 4, 1, u8, i16>>>()
        == size_of::<DiagnosticCache<16, 4, 1, u8, i16>>()
        && size_of::<Result<DiagnosticCache<16, 4, 1, u8, i16>, Error>>()
            == size_of::<DiagnosticCache<16, 4, 1, u8, i16>>()
);

const EMPTY_REQUIREMENTS: DiagnosticRequirements = DiagnosticRequirements {
    samples: 0,
    sample_reads: 0,
    difference_writes: 0,
    difference_reduction_reads: 0,
    symbol_classifications: 0,
    transition_increments: 0,
    delayed_pair_increments: 0,
    matrix_cells_per_scan: 0,
    matrix_scans: 0,
    matrix_cell_reads: 0,
    matrix_zero_writes: 0,
    workspace_bytes: 0,
    result_bytes: 0,
};

#[inline(always)]
const fn accumulate_work<const HORIZONS: usize>(
    work: &mut DiagnosticCacheWork<HORIZONS>,
    slot: IndexBelow<HORIZONS>,
    req: DiagnosticRequirements,
) -> Result<(), Error> {
    let Some(sample_reads) = work.total_sample_reads.checked_add(req.sample_reads) else {
        return Err(Error::Overflow);
    };
    let Some(diff_reads) = work
        .total_difference_reduction_reads
        .checked_add(req.difference_reduction_reads)
    else {
        return Err(Error::Overflow);
    };
    let Some(pairs_after_trans) = work
        .total_pair_increments
        .checked_add(req.transition_increments)
    else {
        return Err(Error::Overflow);
    };
    let Some(pair_increments) = pairs_after_trans.checked_add(req.delayed_pair_increments) else {
        return Err(Error::Overflow);
    };
    let Some(cell_reads) = work
        .total_matrix_cell_reads
        .checked_add(req.matrix_cell_reads)
    else {
        return Err(Error::Overflow);
    };
    let Some(zero_writes) = work
        .total_matrix_zero_writes
        .checked_add(req.matrix_zero_writes)
    else {
        return Err(Error::Overflow);
    };
    *slot.slot_mut(&mut work.horizons) = req;
    work.total_sample_reads = sample_reads;
    work.total_difference_reduction_reads = diff_reads;
    work.total_pair_increments = pair_increments;
    work.total_matrix_cell_reads = cell_reads;
    work.total_matrix_zero_writes = zero_writes;
    Ok(())
}

impl<
    const MAX_LEN: usize,
    const SYMBOLS: usize,
    const HORIZONS: usize,
    C: CounterWord,
    S: DiagnosticWord + BankWord,
> DiagnosticCache<MAX_LEN, SYMBOLS, HORIZONS, C, S>
{
    /// Creates an empty diagnostic cache; fails to compile if `HORIZONS == 0`.
    pub const fn new(
        profile: DiagnosticProfile<MAX_LEN, SYMBOLS, C, S>,
        every: NonZeroU32,
    ) -> Self {
        const {
            assert!(
                HORIZONS > 0,
                "DiagnosticCache requires at least one horizon"
            );
        }
        Self {
            profile,
            every,
            configuration_epoch: 0,
            source: None,
            cached: [Cached::empty(); HORIZONS],
        }
    }

    /// Returns the selected diagnostic profile.
    pub const fn profile(&self) -> DiagnosticProfile<MAX_LEN, SYMBOLS, C, S> {
        self.profile
    }

    /// Returns the accepted-sample refresh cadence.
    pub const fn every(&self) -> NonZeroU32 {
        self.every
    }

    /// Returns the cache configuration epoch.
    pub const fn configuration_epoch(&self) -> u32 {
        self.configuration_epoch
    }

    /// Returns concrete cache and caller-workspace dimensions.
    pub const fn requirements(&self) -> DiagnosticCacheRequirements {
        DiagnosticCacheRequirements {
            horizons: HORIZONS,
            maximum_samples: MAX_LEN,
            symbols: SYMBOLS,
            cache_bytes: size_of::<Self>(),
            workspace_bytes: size_of::<DiagnosticWorkspace<MAX_LEN, SYMBOLS, C, S>>(),
        }
    }

    /// Clears cached values and channel binding while preserving profile, cadence, and epoch.
    pub const fn reset(&mut self) {
        self.source = None;
        self.cached = [Cached::empty(); HORIZONS];
    }

    /// Returns one cached horizon with source revision and age for `status`, or `None` if empty,
    /// bound to another channel or epoch, or stale.
    pub const fn horizon(
        &self,
        horizon: usize,
        status: ChannelStatus,
    ) -> Option<Fresh<DiagnosticValues<C, S>>> {
        let Some((_, [entry, ..])) = self.cached.split_at_checked(horizon) else {
            return None;
        };
        let Some(bound) = self.source else {
            return None;
        };
        if !bound.matches_status(&status) {
            return None;
        }
        entry.fresh(status.revision, status.samples_seen)
    }
}

c0nst::c0nst! {
    impl<
        const MAX_LEN: usize,
        const SYMBOLS: usize,
        const HORIZONS: usize,
        C: CounterWord,
        S: DiagnosticWord + BankWord,
    > DiagnosticCache<MAX_LEN, SYMBOLS, HORIZONS, C, S>
    {
        /// Updates profile or cadence transactionally, returning `Ok(false)` on a no-op or `Ok(true)`
        /// after bumping `configuration_epoch` and clearing cached values; fails with [`Error::Overflow`] on epoch overflow.
        pub c0nst fn reconfigure(
            &mut self,
            profile: DiagnosticProfile<MAX_LEN, SYMBOLS, C, S>,
            every: NonZeroU32,
        ) -> Result<bool, Error>
        where
            S: [c0nst] DiagnosticWord,
        {
            let cur = self.profile.config();
            let next = profile.config();
            if cur.pnn_threshold() == next.pnn_threshold()
                && cur.delayed_lag().get() == next.delayed_lag().get()
                && cur.negative_outlier_threshold().to_i64()
                    == next.negative_outlier_threshold().to_i64()
                && cur.positive_outlier_threshold().to_i64()
                    == next.positive_outlier_threshold().to_i64()
                && self.every.get() == every.get()
            {
                return Ok(false);
            }
            let Some(epoch) = self.configuration_epoch.checked_add(1) else {
                return Err(Error::Overflow);
            };
            self.profile = profile;
            self.every = every;
            self.configuration_epoch = epoch;
            self.source = None;
            self.cached = [Cached::empty(); HORIZONS];
            Ok(true)
        }

        /// Refreshes every exact raw horizon atomically on cadence without touching `workspace` or cache on
        /// [`Error::InvalidConfiguration`], [`Error::ViewContractViolation`], [`Error::CapacityExceeded`], or [`Error::Overflow`].
        #[inline(never)]
        pub c0nst fn refresh_from_frame<
            P: MergeableOnline,
            D: Distribution<S>,
            const CHANNELS: usize,
            const CAPACITY: usize,
            const INTERVALS: usize,
            const LAGS: usize,
            Q: BankQuantiles,
            T: BankPeriodicity,
        >(
            &mut self,
            frame: &FeatureFrame<'_, '_, P, D, CHANNELS, CAPACITY, HORIZONS, INTERVALS, LAGS, Q, T, S>,
            workspace: &mut DiagnosticWorkspace<MAX_LEN, SYMBOLS, C, S>,
        ) -> Result<DiagnosticRefresh<HORIZONS>, Error>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] DiagnosticWord,
        {
            let header = frame.header();
            if self.every.get() % header.frame_every.get() != 0 {
                return Err(Error::InvalidConfiguration);
            }
            if let Some(bound) = self.source {
                // All horizon slots commit together at one revision, so slot zero reflects every slot.
                if !bound.matches(&header)
                    || IndexBelow::<HORIZONS>::ZERO
                        .slot(&self.cached)
                        .is_older_revision(header.channel_revision)
                {
                    return Err(Error::ViewContractViolation);
                }
            }
            if header.samples_seen % (self.every.get() as u64) != 0 {
                return Ok(DiagnosticRefresh::NotDue);
            }

            // Validate every horizon's length and work totals before mutating `workspace`.
            let mut work = DiagnosticCacheWork {
                horizons: [EMPTY_REQUIREMENTS; HORIZONS],
                total_sample_reads: 0,
                total_difference_reduction_reads: 0,
                total_pair_increments: 0,
                total_matrix_cell_reads: 0,
                total_matrix_zero_writes: 0,
            };
            let mut h = 0_usize;
            while h < HORIZONS {
                let slot = IndexBelow::<HORIZONS>::clamped(h);
                let view = frame.raw_horizon_at(slot);
                let requirements = const_try!(self.profile.requirements(view.len()));
                const_try!(accumulate_work(&mut work, slot, requirements));
                h += 1;
            }

            let mut prospective = [Cached::empty(); HORIZONS];
            let mut h = 0_usize;
            while h < HORIZONS {
                let slot = IndexBelow::<HORIZONS>::clamped(h);
                let view = frame.raw_horizon_at(slot);
                let values = const_try!(self.profile.evaluate(&view, workspace)).values();
                *slot.slot_mut(&mut prospective) =
                    Cached::new(values, header.channel_revision, header.samples_seen);
                h += 1;
            }
            self.source = Some(FrameSource::from_header(&header));
            self.cached = prospective;
            Ok(DiagnosticRefresh::Refreshed(work))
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
    use crate::windowed::diagnostic::DiagnosticConfig;

    type Online<S> = CoreMergeProfile<Checked, S>;
    type Bank<'a, S, const CHANNELS: usize = 1> = FeatureBank<
        'a,
        Online<S>,
        NoDistribution<u32>,
        CHANNELS,
        16,
        2,
        1,
        0,
        NoQuantiles,
        NoPeriodicity,
        S,
    >;

    fn bank_config<S: DiagnosticWord + BankWord>(
        channel_id: u32,
        frame_every: u32,
        lo: S,
        hi: S,
    ) -> ChannelConfig<2, 0, S> {
        ChannelConfig {
            channel_id,
            horizons: [8, 16],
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
    fn rolling_diagnostic_cache_refreshes_reconfigures_resets_and_matches_oracle() {
        assert_eq!(NoDiagnosticCache.state_bytes(), 0);
        assert_eq!(NoDiagnosticCache.workspace_bytes(), 0);

        // Cover every overflow branch in `accumulate_work`.
        let one_req = DiagnosticRequirements {
            samples: 2,
            sample_reads: 1,
            difference_writes: 1,
            difference_reduction_reads: 1,
            symbol_classifications: 1,
            transition_increments: 1,
            delayed_pair_increments: 1,
            matrix_cells_per_scan: 1,
            matrix_scans: 1,
            matrix_cell_reads: 1,
            matrix_zero_writes: 1,
            workspace_bytes: 0,
            result_bytes: 0,
        };
        let zero_work = DiagnosticCacheWork {
            horizons: [EMPTY_REQUIREMENTS; 1],
            total_sample_reads: 0,
            total_difference_reduction_reads: 0,
            total_pair_increments: 0,
            total_matrix_cell_reads: 0,
            total_matrix_zero_writes: 0,
        };
        for idx in 0..6 {
            let mut w = zero_work;
            let mut r = one_req;
            match idx {
                0 => w.total_sample_reads = usize::MAX,
                1 => w.total_difference_reduction_reads = usize::MAX,
                2 => w.total_pair_increments = usize::MAX,
                3 => {
                    w.total_pair_increments = usize::MAX - 1;
                    r.transition_increments = 1;
                    r.delayed_pair_increments = 1;
                }
                4 => w.total_matrix_cell_reads = usize::MAX,
                _ => w.total_matrix_zero_writes = usize::MAX,
            }
            assert_eq!(
                accumulate_work(&mut w, IndexBelow::<1>::ZERO, r),
                Err(Error::Overflow)
            );
        }

        let profile = DiagnosticProfile::<16, 8, u8, i16>::new(
            DiagnosticConfig::new(1_000, 2, -20_000, 20_000).unwrap(),
        )
        .unwrap();
        let every = const { NonZeroU32::new(3).unwrap() };
        let mut cache = DiagnosticCache::<16, 8, 2, u8, i16>::new(profile, every);
        assert_eq!(cache.profile(), profile);
        assert_eq!(cache.every(), every);
        assert_eq!(cache.configuration_epoch(), 0);
        let req = cache.requirements();
        assert_eq!(req.horizons, 2);
        assert_eq!(req.maximum_samples, 16);
        assert_eq!(req.symbols, 8);
        assert_eq!(
            req.cache_bytes,
            size_of::<DiagnosticCache<16, 8, 2, u8, i16>>()
        );
        assert_eq!(
            req.workspace_bytes,
            size_of::<DiagnosticWorkspace<16, 8, u8, i16>>()
        );
        let mut workspace = DiagnosticWorkspace::new();
        let mut storage = [[0_i16; 16]; 1];
        let mut bank = Bank::new(
            &mut storage,
            [core_merge_profile()],
            NoDistribution::new(),
            [bank_config(7, 1, -20_000, 20_000)],
        )
        .unwrap();
        let empty_status = bank.channel_status(0).unwrap();
        assert_eq!(cache.horizon(0, empty_status), None);
        assert_eq!(cache.horizon(2, empty_status), None);
        let mut ring = VecDeque::new();

        for step in 1_i32..=24 {
            let sample = (((step * 7_919) & 0xffff) - 32_768) as i16;
            if ring.len() == 16 {
                ring.pop_front();
            }
            ring.push_back(sample);
            let frame = bank.update(0, sample).unwrap().unwrap();
            let hdr = frame.header();
            let st = frame.channel_status();
            let refresh = cache.refresh_from_frame(&frame, &mut workspace).unwrap();
            if step % 3 == 0 {
                let mut exp_horizons = [EMPTY_REQUIREMENTS; 2];
                let mut exp_reads = 0;
                let mut exp_diff = 0;
                let mut exp_pairs = 0;
                let mut exp_cells = 0;
                let mut exp_zeros = 0;
                for (h, horizon) in [8_usize, 16].into_iter().enumerate() {
                    let expected_slice: std::vec::Vec<i16> =
                        ring.iter().rev().take(horizon).copied().rev().collect();
                    let r = profile.requirements(expected_slice.len()).unwrap();
                    exp_horizons[h] = r;
                    exp_reads += r.sample_reads;
                    exp_diff += r.difference_reduction_reads;
                    exp_pairs += r.transition_increments + r.delayed_pair_increments;
                    exp_cells += r.matrix_cell_reads;
                    exp_zeros += r.matrix_zero_writes;

                    let mut oracle_ws = DiagnosticWorkspace::new();
                    let expected = profile
                        .evaluate(expected_slice.as_slice(), &mut oracle_ws)
                        .unwrap()
                        .values();
                    let cached = cache.horizon(h, st).unwrap();
                    assert_eq!(cached.value, expected);
                    assert_eq!(cached.age_samples, 0);
                    assert_eq!(cached.evaluated_at_revision, hdr.channel_revision);
                    assert_eq!(cached.evaluated_at_samples, hdr.samples_seen);
                }
                let expected_work = DiagnosticCacheWork {
                    horizons: exp_horizons,
                    total_sample_reads: exp_reads,
                    total_difference_reduction_reads: exp_diff,
                    total_pair_increments: exp_pairs,
                    total_matrix_cell_reads: exp_cells,
                    total_matrix_zero_writes: exp_zeros,
                };
                assert_eq!(refresh, DiagnosticRefresh::Refreshed(expected_work));
                // Same-revision replay is idempotent.
                if step == 24 {
                    assert_eq!(
                        cache.refresh_from_frame(&frame, &mut workspace),
                        Ok(DiagnosticRefresh::Refreshed(expected_work))
                    );
                }
            } else {
                assert_eq!(refresh, DiagnosticRefresh::NotDue);
                if step > 3 {
                    let c = cache.horizon(0, st).unwrap();
                    assert_eq!(c.age_samples, (step % 3) as u64);
                    // Stale revision, wrong channel, wrong id, or mismatched delta is refused.
                    let mut older = st;
                    older.revision = c.evaluated_at_revision - 1;
                    older.samples_seen = c.evaluated_at_samples - 1;
                    assert_eq!(cache.horizon(0, older), None);
                    let mut shifted = st;
                    shifted.revision += 1;
                    assert_eq!(cache.horizon(0, shifted), None);
                    let mut other_ch = st;
                    other_ch.channel_index = 1;
                    assert_eq!(cache.horizon(0, other_ch), None);
                    let mut other_id = st;
                    other_id.channel_id = 999;
                    assert_eq!(cache.horizon(0, other_id), None);
                }
            }
        }
        let final_status = bank.channel_status(0).unwrap();
        assert_eq!(cache.horizon(2, final_status), None);

        // Single-field `reconfigure` sensitivity, no-op preservation, `reset`, and populated epoch overflow.
        let populated = cache;
        assert!(!cache.reconfigure(profile, every).unwrap());
        assert_eq!(cache, populated);

        let variants = [
            (
                DiagnosticProfile::new(DiagnosticConfig::new(1_001, 2, -20_000, 20_000).unwrap())
                    .unwrap(),
                every,
            ),
            (
                DiagnosticProfile::new(DiagnosticConfig::new(1_000, 3, -20_000, 20_000).unwrap())
                    .unwrap(),
                every,
            ),
            (
                DiagnosticProfile::new(DiagnosticConfig::new(1_000, 2, -20_001, 20_000).unwrap())
                    .unwrap(),
                every,
            ),
            (
                DiagnosticProfile::new(DiagnosticConfig::new(1_000, 2, -20_000, 20_001).unwrap())
                    .unwrap(),
                every,
            ),
            (profile, const { NonZeroU32::new(4).unwrap() }),
        ];
        for (idx, (p, e)) in variants.into_iter().enumerate() {
            let mut probe = populated;
            assert!(probe.reconfigure(p, e).unwrap(), "variant {idx}");
            assert_eq!(probe.profile(), p);
            assert_eq!(probe.every(), e);
            assert_eq!(probe.configuration_epoch(), 1);
            assert_eq!(probe.horizon(0, final_status), None);
            assert_eq!(probe.horizon(1, final_status), None);
        }

        let mut ovf = populated;
        ovf.configuration_epoch = u32::MAX;
        let at_max = ovf;
        assert_eq!(
            ovf.reconfigure(profile, const { NonZeroU32::new(4).unwrap() }),
            Err(Error::Overflow)
        );
        assert_eq!(ovf, at_max);

        cache.reset();
        assert_eq!(cache.configuration_epoch(), 0);
        assert_eq!(cache.horizon(0, final_status), None);
        assert_eq!(cache.horizon(1, final_status), None);
    }

    #[test]
    fn diagnostic_cache_enforces_transactional_errors_provenance_and_admitted_words() {
        // Populated cache + workspace stay bit-identical on `CapacityExceeded` (Pass 1 guards workspace).
        let profile = DiagnosticProfile::<8, 4, u8, i16>::new(
            DiagnosticConfig::new(10, 2, -100, 100).unwrap(),
        )
        .unwrap();
        let mut cache = DiagnosticCache::<8, 4, 2, u8, i16>::new(
            profile,
            const { NonZeroU32::new(4).unwrap() },
        );
        let mut workspace = DiagnosticWorkspace::new();
        let mut storage = [[0_i16; 16]; 1];
        let mut bank = Bank::new(
            &mut storage,
            [core_merge_profile()],
            NoDistribution::new(),
            [bank_config(7, 1, -100, 100)],
        )
        .unwrap();
        for sample in 1_i16..=8 {
            let frame = bank.update(0, sample * 10).unwrap().unwrap();
            let res = cache.refresh_from_frame(&frame, &mut workspace).unwrap();
            assert_eq!(
                matches!(res, DiagnosticRefresh::Refreshed(_)),
                sample % 4 == 0
            );
        }
        for sample in 9_i16..=11 {
            let frame = bank.update(0, sample * 10).unwrap().unwrap();
            assert_eq!(
                cache.refresh_from_frame(&frame, &mut workspace),
                Ok(DiagnosticRefresh::NotDue)
            );
        }
        let cache_before = cache;
        let ws_before = workspace.clone();
        let frame12 = bank.update(0, 120).unwrap().unwrap();
        assert_eq!(
            cache.refresh_from_frame(&frame12, &mut workspace),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(cache, cache_before);
        assert_eq!(workspace, ws_before);

        // Incompatible cadence (`3 % 2 != 0`) preserves populated cache and workspace.
        let mut incompat = DiagnosticCache::<16, 4, 2, u8, i16>::new(
            DiagnosticProfile::new(DiagnosticConfig::new(10, 2, -100, 100).unwrap()).unwrap(),
            const { NonZeroU32::new(3).unwrap() },
        );
        let mut ws16 = DiagnosticWorkspace::new();
        let mut s_ok = [[0_i16; 16]; 1];
        let mut b_ok = Bank::new(
            &mut s_ok,
            [core_merge_profile()],
            NoDistribution::new(),
            [bank_config(7, 1, -100, 100)],
        )
        .unwrap();
        for s in 1_i16..=3 {
            let f = b_ok.update(0, s * 5).unwrap().unwrap();
            let _ = incompat.refresh_from_frame(&f, &mut ws16).unwrap();
        }
        let incompat_before = incompat;
        let ws16_before = ws16.clone();
        let mut s2 = [[0_i16; 16]; 1];
        let mut b2 = Bank::new(
            &mut s2,
            [core_merge_profile()],
            NoDistribution::new(),
            [bank_config(7, 2, -100, 100)],
        )
        .unwrap();
        assert!(b2.update(0, 1).unwrap().is_none());
        let frame2 = b2.update(0, 2).unwrap().unwrap();
        assert_eq!(
            incompat.refresh_from_frame(&frame2, &mut ws16),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(incompat, incompat_before);
        assert_eq!(ws16, ws16_before);

        // Multi-channel binding, `channel_id` mismatch, older revision, `bank.reconfigure`, and `bank.reset_channel`.
        let p16 = DiagnosticProfile::<16, 4, u8, i16>::new(
            DiagnosticConfig::new(10, 2, -100, 100).unwrap(),
        )
        .unwrap();
        let mut bound =
            DiagnosticCache::<16, 4, 2, u8, i16>::new(p16, const { NonZeroU32::new(4).unwrap() });
        let mut s_two = [[0_i16; 16]; 2];
        let mut b_two = Bank::<i16, 2>::new(
            &mut s_two,
            [core_merge_profile(), core_merge_profile()],
            NoDistribution::new(),
            [bank_config(10, 2, -100, 100), bank_config(20, 2, -100, 100)],
        )
        .unwrap();
        // `frame_every = 2, every = 4` happy path on channel 0.
        for step in 1_i16..=4 {
            let frame = b_two.update(0, step * 7).unwrap();
            assert_eq!(frame.is_some(), step % 2 == 0);
            if let Some(f) = frame {
                let r = bound.refresh_from_frame(&f, &mut ws16).unwrap();
                assert_eq!(matches!(r, DiagnosticRefresh::Refreshed(_)), step == 4);
            }
        }
        let bound_before = bound;
        let ws_bound = ws16.clone();

        // Cross-channel frame (`channel_index = 1`) rejected on both refresh and read.
        for s in 1_i16..=4 {
            let _ = b_two.update(1, s).unwrap();
        }
        assert_eq!(bound.horizon(0, b_two.channel_status(1).unwrap()), None);
        let _ = b_two.update(1, 5).unwrap();
        let ch1_frame = b_two.update(1, 6).unwrap().unwrap();
        assert_eq!(
            bound.refresh_from_frame(&ch1_frame, &mut ws16),
            Err(Error::ViewContractViolation)
        );
        assert_eq!(bound, bound_before);
        assert_eq!(ws16, ws_bound);

        // Separate bank with same `channel_index = 0` but different `channel_id` rejected.
        let mut s_diff_id = [[0_i16; 16]; 1];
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
            bound.refresh_from_frame(&diff_id_frame, &mut ws16),
            Err(Error::ViewContractViolation)
        );

        // Older revision from a matching `channel_index`/`channel_id` bank rejected.
        let mut s_old = [[0_i16; 16]; 1];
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
            bound.refresh_from_frame(&old_frame, &mut ws16),
            Err(Error::ViewContractViolation)
        );

        // `bank.reconfigure` invalidates queries and requires `cache.reset()`.
        let mut reconf_cfg = bank_config(10, 2, -100, 100);
        reconf_cfg.rolling_threshold = 5;
        let _ = b_two
            .reconfigure(0, reconf_cfg, ActiveIntervalPolicy::Preserve)
            .unwrap();
        let st_reconf = b_two.channel_status(0).unwrap();
        assert_eq!(bound.horizon(0, st_reconf), None);
        let _ = b_two.update(0, 35).unwrap();
        let f_post_reconf = b_two.update(0, 42).unwrap().unwrap();
        assert_eq!(
            bound.refresh_from_frame(&f_post_reconf, &mut ws16),
            Err(Error::ViewContractViolation)
        );
        bound.reset();
        assert_eq!(
            bound.refresh_from_frame(&f_post_reconf, &mut ws16),
            Ok(DiagnosticRefresh::NotDue)
        );
        let _ = b_two.update(0, 49).unwrap();
        let f8 = b_two.update(0, 56).unwrap().unwrap();
        assert!(matches!(
            bound.refresh_from_frame(&f8, &mut ws16).unwrap(),
            DiagnosticRefresh::Refreshed(_)
        ));

        // `bank.reset_channel` invalidates queries and requires `cache.reset()`.
        let _ = b_two.reset_channel(0).unwrap();
        for step in 1_i16..=8 {
            let frame = b_two.update(0, step * 3).unwrap();
            if step == 8 {
                let f = frame.unwrap();
                // Pre-reset cached values at `samples_seen == 8` are not served after reset.
                assert_eq!(bound.horizon(0, f.channel_status()), None);
                assert_eq!(
                    bound.refresh_from_frame(&f, &mut ws16),
                    Err(Error::ViewContractViolation)
                );
                bound.reset();
                assert!(matches!(
                    bound.refresh_from_frame(&f, &mut ws16).unwrap(),
                    DiagnosticRefresh::Refreshed(_)
                ));
            }
        }

        // `i8`, `u8`, and `u16` diagnostic caches match standalone evaluation.
        fn check_word<S: DiagnosticWord + BankWord>(lo: S, hi: S, seq: [S; 4]) {
            let p = DiagnosticProfile::<16, 4, u8, S>::new(
                DiagnosticConfig::new(1, 1, lo, hi).unwrap(),
            )
            .unwrap();
            let mut c =
                DiagnosticCache::<16, 4, 2, u8, S>::new(p, const { NonZeroU32::new(4).unwrap() });
            let mut ws = DiagnosticWorkspace::new();
            let mut st = [[S::ZERO; 16]; 1];
            let mut b = Bank::new(
                &mut st,
                [core_merge_profile()],
                NoDistribution::new(),
                [bank_config(1, 1, lo, hi)],
            )
            .unwrap();
            for (i, s) in seq.into_iter().enumerate() {
                let f = b.update(0, s).unwrap().unwrap();
                let res = c.refresh_from_frame(&f, &mut ws).unwrap();
                assert_eq!(matches!(res, DiagnosticRefresh::Refreshed(_)), i == 3);
            }
            let mut oracle_ws = DiagnosticWorkspace::new();
            let exp = p.evaluate(&seq[..], &mut oracle_ws).unwrap().values();
            let st4 = b.channel_status(0).unwrap();
            assert_eq!(c.horizon(0, st4).unwrap().value, exp);
            assert_eq!(c.horizon(1, st4).unwrap().value, exp);
        }
        check_word::<i8>(-50, 50, [-60, 0, 60, 10]);
        check_word::<u8>(20, 200, [10, 100, 220, 50]);
        check_word::<u16>(100, 50_000, [50, 10_000, 60_000, 20_000]);
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_diagnostic_cache_evaluates_at_compile_time() {
        const SUMMARY: (usize, u16, u64, u32) = {
            let cfg = match DiagnosticConfig::new(10, 1, -100, 100) {
                Ok(c) => c,
                Err(_) => panic!(),
            };
            let profile = match DiagnosticProfile::<16, 4, u8, i16>::new(cfg) {
                Ok(p) => p,
                Err(_) => panic!(),
            };
            let mut cache = DiagnosticCache::<16, 4, 2, u8, i16>::new(
                profile,
                const { NonZeroU32::new(4).unwrap() },
            );
            let mut ws = DiagnosticWorkspace::new();
            let mut storage = [[0_i16; 16]; 1];
            let bcfg = ChannelConfig {
                channel_id: 1,
                horizons: [4, 8],
                frame_every: NonZeroU32::MIN,
                interval_every: const { NonZeroU32::new(4).unwrap() },
                rolling_every: NonZeroU32::MIN,
                periodicity_every: NonZeroU32::MIN,
                rolling_threshold: 0_i16,
                selected_lags: [],
                tail_outliers: match TailOutlierThresholds::new(-100, -10, 10, 100) {
                    Ok(t) => t,
                    Err(_) => panic!(),
                },
            };
            let mut bank = match Bank::new(
                &mut storage,
                [core_merge_profile()],
                NoDistribution::new(),
                [bcfg],
            ) {
                Ok(b) => b,
                Err(_) => panic!(),
            };
            let samples = [-50_i16, 25, -10, 120];
            let mut i = 0;
            let mut reads = 0;
            while i < 4 {
                let frame = match bank.update(0, samples[i]) {
                    Ok(Some(f)) => f,
                    _ => panic!(),
                };
                match cache.refresh_from_frame(&frame, &mut ws) {
                    Ok(DiagnosticRefresh::Refreshed(w)) => reads = w.total_sample_reads,
                    Ok(DiagnosticRefresh::NotDue) => {}
                    Err(_) => panic!(),
                }
                i += 1;
            }
            let st4 = match bank.channel_status(0) {
                Some(s) => s,
                None => panic!(),
            };
            let (pos_outliers, age) = match cache.horizon(0, st4) {
                Some(f) => (f.value.outlier_timings.positive.events, f.age_samples),
                None => panic!(),
            };
            if cache
                .reconfigure(profile, const { NonZeroU32::new(8).unwrap() })
                .is_err()
            {
                panic!();
            }
            (reads, pos_outliers, age, cache.configuration_epoch())
        };
        assert_eq!(SUMMARY, (16, 1, 0, 1));
    }
}
