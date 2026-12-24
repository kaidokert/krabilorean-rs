//! Constant-time minimum-spacing rate gate over caller-supplied wrapping `u32` ticks;
//! fallible operations leave state bit-identical on error.

use crate::policy::CounterWord;
use crate::{Error, Quality};
use const_num_traits::Positive;

/// Largest supported forward distance, in ticks, between two times given to a gate.
///
/// A larger step cannot be told apart from time moving backward. See [`TimeGate`].
pub const MAX_TIME_STEP_TICKS: u32 = (1 << 31) - 1;

/// Runtime gate parameters that do not change its layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TimeGateConfig {
    // `1..=MAX_INTERVAL_TICKS` is exactly the positive `i32` range, which gives
    // `Option<TimeGateConfig>` a niche.
    interval_ticks: Positive<i32>,
}

const _: () = assert!(core::mem::size_of::<Option<TimeGateConfig>>() == 4);

impl TimeGateConfig {
    /// Largest supported minimum spacing between spent permits.
    pub const MAX_INTERVAL_TICKS: u32 = MAX_TIME_STEP_TICKS;

    /// Creates a configuration with a minimum spacing between spent permits.
    ///
    /// `interval_ticks` must be in `1..=MAX_INTERVAL_TICKS`, in the unit of the caller's `now`.
    pub const fn new(interval_ticks: u32) -> Result<Self, Error> {
        if interval_ticks > Self::MAX_INTERVAL_TICKS {
            return Err(Error::InvalidConfiguration);
        }
        match Positive::<i32>::new(interval_ticks as i32) {
            Some(interval_ticks) => Ok(Self { interval_ticks }),
            None => Err(Error::InvalidConfiguration),
        }
    }

    /// Minimum spacing between spent permits, in caller ticks.
    pub const fn interval_ticks(self) -> u32 {
        self.interval_ticks.to_unsigned()
    }
}

/// A gate operation the caller must handle. The gate's state is unchanged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GateError {
    /// `now` is more than [`MAX_TIME_STEP_TICKS`] ahead of `clock` (treated as backward time);
    /// call [`TimeGate::resync`] after an intentional clock jump.
    TimeWentBackward {
        /// The latest time the gate accepted.
        clock: u32,
        /// The rejected time.
        now: u32,
    },
    /// No attempt from [`TimeGate::begin`] is awaiting an outcome.
    NoPendingAttempt,
}

/// The answer to a request for a permit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GateDecision {
    /// The caller may proceed.
    Granted,
    /// A permit was spent less than one interval ago.
    SuppressedCooldown {
        /// Ticks until a request is granted, from 1 to the interval.
        remaining_ticks: u32,
    },
    /// An earlier attempt has not been committed or aborted.
    SuppressedPending,
}

/// The state of a gate at a given time.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GateStatus {
    /// The next request is granted.
    Open,
    /// An attempt awaits [`TimeGate::commit`] or [`TimeGate::abort`].
    Pending,
    /// A permit was spent less than one interval ago.
    CoolingDown {
        /// Ticks until a request is granted, from 1 to the interval.
        remaining_ticks: u32,
    },
}

/// Saturating operational accounting for one gate (`granted == committed + aborted + pending`
/// while `quality == Quality::Complete`; rejected [`GateError`] calls are not counted).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GateCounters<C> {
    /// Requests that were granted, by [`TimeGate::begin`] or [`TimeGate::try_spend`].
    pub granted: C,
    /// Permits spent, by [`TimeGate::commit`] or [`TimeGate::try_spend`].
    pub committed: C,
    /// Attempts released unspent by [`TimeGate::abort`].
    pub aborted: C,
    /// Requests refused during a cooldown.
    pub suppressed_cooldown: C,
    /// Requests refused while an attempt was pending.
    pub suppressed_pending: C,
    /// Explicit clock replacements by [`TimeGate::resync`].
    pub resyncs: C,
    /// `Saturated` once an increment found its counter at `C::MAX` and was lost.
    pub quality: Quality,
}

impl<C: CounterWord> GateCounters<C> {
    const ZERO: Self = Self {
        granted: C::ZERO,
        committed: C::ZERO,
        aborted: C::ZERO,
        suppressed_cooldown: C::ZERO,
        suppressed_pending: C::ZERO,
        resyncs: C::ZERO,
        quality: Quality::Complete,
    };
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Phase {
    Open,
    Pending,
    Cooling { spent_at: u32 },
}

/// A gate with no clock is always open, so the clock and phase share one value and the unclocked
/// state takes a spare tag of `Phase`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum State {
    Unclocked,
    Clocked { clock: u32, phase: Phase },
}

const _: () = assert!(
    core::mem::size_of::<State>() == core::mem::size_of::<Phase>() + core::mem::size_of::<u32>()
);

/// Constant-time minimum-spacing gate over caller-supplied wrapping `u32` ticks.
///
/// Adopts the first `now` as open, accepts forward steps in `0..=MAX_TIME_STEP_TICKS`, and
/// grants again at `spent_at.wrapping_add(interval)`. Use [`Self::begin`] with [`Self::commit`]
/// / [`Self::abort`] to spend permits only on success, or [`Self::try_spend`] to spend eagerly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TimeGate<C> {
    config: TimeGateConfig,
    state: State,
    counters: GateCounters<C>,
}

impl<C: CounterWord> TimeGate<C> {
    /// Creates an open gate with no observed timestamp yet.
    pub const fn new(config: TimeGateConfig) -> Self {
        Self {
            config,
            state: State::Unclocked,
            counters: GateCounters::ZERO,
        }
    }

    /// Requests a permit without spending it. Resolve a grant with [`Self::commit`] or
    /// [`Self::abort`].
    pub fn begin(&mut self, now: u32) -> Result<GateDecision, GateError> {
        let phase = self.phase_at(now)?;
        self.set(now, phase);
        let decision = self.decide(now);
        if decision == GateDecision::Granted {
            self.set(now, Phase::Pending);
        }
        Ok(decision)
    }

    /// Spends the permit from [`Self::begin`] and starts the cooldown at `now`.
    ///
    /// If this fails with [`GateError::TimeWentBackward`] the attempt stays pending.
    pub fn commit(&mut self, now: u32) -> Result<(), GateError> {
        if !self.is_pending() {
            return Err(GateError::NoPendingAttempt);
        }
        self.phase_at(now)?;
        self.set(now, Phase::Cooling { spent_at: now });
        increment(&mut self.counters.committed, &mut self.counters.quality);
        Ok(())
    }

    /// Releases the permit from [`Self::begin`] unspent; takes no timestamp.
    pub fn abort(&mut self) -> Result<(), GateError> {
        let State::Clocked {
            clock,
            phase: Phase::Pending,
        } = self.state
        else {
            return Err(GateError::NoPendingAttempt);
        };
        self.set(clock, Phase::Open);
        increment(&mut self.counters.aborted, &mut self.counters.quality);
        Ok(())
    }

    /// Requests a permit and, if granted, spends it now whatever the attempt's outcome.
    pub fn try_spend(&mut self, now: u32) -> Result<GateDecision, GateError> {
        let phase = self.phase_at(now)?;
        self.set(now, phase);
        let decision = self.decide(now);
        if decision == GateDecision::Granted {
            self.set(now, Phase::Cooling { spent_at: now });
            increment(&mut self.counters.committed, &mut self.counters.quality);
        }
        Ok(decision)
    }

    /// Advances the gate to `now` without requesting anything or changing any counter.
    pub fn observe(&mut self, now: u32) -> Result<GateStatus, GateError> {
        let phase = self.phase_at(now)?;
        self.set(now, phase);
        Ok(match phase {
            Phase::Open => GateStatus::Open,
            Phase::Pending => GateStatus::Pending,
            Phase::Cooling { spent_at } => GateStatus::CoolingDown {
                remaining_ticks: remaining(self.config, now, spent_at),
            },
        })
    }

    /// Replaces the gate's clock after a discontinuity; restarts any active cooldown from `now`
    /// while preserving `Open` or `Pending` phases.
    pub fn resync(&mut self, now: u32) {
        let phase = match self.phase() {
            Phase::Cooling { .. } => Phase::Cooling { spent_at: now },
            phase => phase,
        };
        self.set(now, phase);
        increment(&mut self.counters.resyncs, &mut self.counters.quality);
    }

    /// Clears the clock, phase, and counters while retaining `config`.
    pub const fn reset(&mut self) {
        *self = Self::new(self.config);
    }

    /// Returns the configuration.
    pub const fn config(&self) -> TimeGateConfig {
        self.config
    }

    /// Returns the accounting.
    pub const fn counters(&self) -> GateCounters<C> {
        self.counters
    }

    /// Whether an attempt awaits [`Self::commit`] or [`Self::abort`].
    pub const fn is_pending(&self) -> bool {
        matches!(
            self.state,
            State::Clocked {
                phase: Phase::Pending,
                ..
            }
        )
    }

    const fn phase(&self) -> Phase {
        match self.state {
            State::Unclocked => Phase::Open,
            State::Clocked { phase, .. } => phase,
        }
    }

    const fn set(&mut self, clock: u32, phase: Phase) {
        self.state = State::Clocked { clock, phase };
    }

    /// The phase at `now`, with an expired cooldown retired. Retiring it at the first time past its
    /// deadline keeps its elapsed time below one wrap: it is under the interval before that time,
    /// and the step to that time is at most `MAX_TIME_STEP_TICKS`.
    fn phase_at(&self, now: u32) -> Result<Phase, GateError> {
        if let State::Clocked { clock, .. } = self.state
            && now.wrapping_sub(clock) > MAX_TIME_STEP_TICKS
        {
            return Err(GateError::TimeWentBackward { clock, now });
        }
        Ok(match self.phase() {
            Phase::Cooling { spent_at }
                if now.wrapping_sub(spent_at) >= self.config.interval_ticks() =>
            {
                Phase::Open
            }
            phase => phase,
        })
    }

    /// Counts and returns the answer to a request in the current phase.
    fn decide(&mut self, now: u32) -> GateDecision {
        let phase = self.phase();
        let quality = &mut self.counters.quality;
        match phase {
            Phase::Open => {
                increment(&mut self.counters.granted, quality);
                GateDecision::Granted
            }
            Phase::Pending => {
                increment(&mut self.counters.suppressed_pending, quality);
                GateDecision::SuppressedPending
            }
            Phase::Cooling { spent_at } => {
                increment(&mut self.counters.suppressed_cooldown, quality);
                GateDecision::SuppressedCooldown {
                    remaining_ticks: remaining(self.config, now, spent_at),
                }
            }
        }
    }
}

/// Ticks left in a cooldown that [`TimeGate::phase_at`] kept, so the subtraction cannot wrap.
const fn remaining(config: TimeGateConfig, now: u32, spent_at: u32) -> u32 {
    config
        .interval_ticks()
        .wrapping_sub(now.wrapping_sub(spent_at))
}

fn increment<C: CounterWord>(counter: &mut C, quality: &mut Quality) {
    match counter.checked_add(C::ONE) {
        Some(value) => *counter = value,
        None => *quality = Quality::Saturated,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate(interval: u32) -> TimeGate<u32> {
        TimeGate::new(TimeGateConfig::new(interval).expect("valid interval"))
    }

    #[test]
    fn a_counter_saturates_visibly_and_stays_at_its_limit() {
        let mut gate = gate(10);
        gate.counters.suppressed_pending = u32::MAX - 1;
        assert_eq!(gate.begin(0), Ok(GateDecision::Granted));

        assert_eq!(gate.begin(0), Ok(GateDecision::SuppressedPending));
        assert_eq!(gate.counters().suppressed_pending, u32::MAX);
        assert_eq!(gate.counters().quality, Quality::Complete);

        assert_eq!(gate.begin(0), Ok(GateDecision::SuppressedPending));
        assert_eq!(gate.counters().suppressed_pending, u32::MAX);
        assert_eq!(gate.counters().quality, Quality::Saturated);
    }

    #[test]
    fn a_u64_gate_counts_past_u32_max() {
        let mut gate = TimeGate::<u64>::new(TimeGateConfig::new(10).expect("valid interval"));
        gate.counters.granted = u64::from(u32::MAX);
        assert_eq!(gate.begin(0), Ok(GateDecision::Granted));
        assert_eq!(gate.counters().granted, u64::from(u32::MAX) + 1);
        assert_eq!(gate.counters().quality, Quality::Complete);
    }

    #[test]
    fn every_counter_can_mark_the_gate_saturated() {
        type Field = fn(&mut GateCounters<u32>) -> &mut u32;
        type Drive = fn(&mut TimeGate<u32>);
        let fields: [(Field, Drive); 6] = [
            (
                |c| &mut c.granted,
                |g| {
                    assert_eq!(g.begin(0), Ok(GateDecision::Granted));
                },
            ),
            (
                |c| &mut c.committed,
                |g| {
                    assert_eq!(g.try_spend(0), Ok(GateDecision::Granted));
                },
            ),
            (
                |c| &mut c.aborted,
                |g| {
                    assert_eq!(g.begin(0), Ok(GateDecision::Granted));
                    assert_eq!(g.abort(), Ok(()));
                },
            ),
            (
                |c| &mut c.suppressed_cooldown,
                |g| {
                    assert_eq!(g.try_spend(0), Ok(GateDecision::Granted));
                    assert!(matches!(
                        g.begin(0),
                        Ok(GateDecision::SuppressedCooldown { .. })
                    ));
                },
            ),
            (
                |c| &mut c.suppressed_pending,
                |g| {
                    assert_eq!(g.begin(0), Ok(GateDecision::Granted));
                    assert_eq!(g.begin(0), Ok(GateDecision::SuppressedPending));
                },
            ),
            (|c| &mut c.resyncs, |g| g.resync(0)),
        ];
        for (field, drive) in fields {
            let mut gate = gate(10);
            *field(&mut gate.counters) = u32::MAX;
            drive(&mut gate);
            assert_eq!(*field(&mut gate.counters), u32::MAX);
            assert_eq!(gate.counters().quality, Quality::Saturated);
        }
    }

    #[test]
    fn config_state_machine_wraparound_errors_resync_and_reset_hold() {
        assert_eq!(TimeGateConfig::new(0), Err(Error::InvalidConfiguration));
        assert_eq!(
            TimeGateConfig::new(TimeGateConfig::MAX_INTERVAL_TICKS + 1),
            Err(Error::InvalidConfiguration)
        );
        let cfg = TimeGateConfig::new(10).unwrap();
        assert_eq!(cfg.interval_ticks(), 10);

        let mut g = TimeGate::<u8>::new(cfg);
        assert_eq!(g.config(), cfg);
        assert!(!g.is_pending());
        assert_eq!(g.commit(100), Err(GateError::NoPendingAttempt));
        assert_eq!(g.abort(), Err(GateError::NoPendingAttempt));
        assert_eq!(g.observe(u32::MAX - 4), Ok(GateStatus::Open));

        // Begin, suppress pending, backward commit rejected transactionally, then commit across wrap.
        assert_eq!(g.begin(u32::MAX - 4), Ok(GateDecision::Granted));
        assert!(g.is_pending());
        assert_eq!(g.observe(u32::MAX - 3), Ok(GateStatus::Pending));
        assert_eq!(
            g.try_spend(u32::MAX - 3),
            Ok(GateDecision::SuppressedPending)
        );
        let snap = g;
        assert_eq!(
            g.commit(u32::MAX - 4),
            Err(GateError::TimeWentBackward {
                clock: u32::MAX - 3,
                now: u32::MAX - 4,
            })
        );
        assert_eq!(g, snap);
        assert_eq!(g.commit(u32::MAX - 2), Ok(()));
        assert!(!g.is_pending());

        // Cooldown spans u32 rollover; remaining ticks shrink to exact expiry at (MAX - 2) + 10 = 7.
        assert_eq!(
            g.observe(u32::MAX),
            Ok(GateStatus::CoolingDown { remaining_ticks: 8 })
        );
        assert_eq!(
            g.try_spend(6),
            Ok(GateDecision::SuppressedCooldown { remaining_ticks: 1 })
        );
        // Resync while cooling restarts the full interval from `now`.
        g.resync(6);
        assert_eq!(
            g.observe(15),
            Ok(GateStatus::CoolingDown { remaining_ticks: 1 })
        );
        assert_eq!(g.observe(16), Ok(GateStatus::Open));
        assert_eq!(g.try_spend(16), Ok(GateDecision::Granted));

        // Backward time fails begin/try_spend/observe without mutating state.
        let before_err = g;
        assert_eq!(
            g.begin(15),
            Err(GateError::TimeWentBackward { clock: 16, now: 15 })
        );
        assert_eq!(
            g.try_spend(15),
            Err(GateError::TimeWentBackward { clock: 16, now: 15 })
        );
        assert_eq!(
            g.observe(15),
            Err(GateError::TimeWentBackward { clock: 16, now: 15 })
        );
        assert_eq!(g, before_err);

        // Resync in Open and Pending preserves phase, and reset clears everything.
        g.resync(100);
        assert_eq!(g.begin(110), Ok(GateDecision::Granted));
        g.resync(5);
        assert!(g.is_pending());
        assert_eq!(g.abort(), Ok(()));
        g.resync(20);
        assert_eq!(g.observe(20), Ok(GateStatus::Open));
        g.reset();
        assert_eq!(g, TimeGate::<u8>::new(cfg));
    }
}
