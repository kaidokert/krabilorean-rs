//! Statistical warm-up, a capture cooldown, and a publication budget on two signals with very
//! different sample rates, using only caller-supplied timestamps.
#![forbid(unsafe_code)]

use core::num::NonZeroU32;

use krabilorean::Error;
use krabilorean::capture::{
    ActivityDetector, CaptureCounters, CompletedCapture, DetectionConfig, DropNewest, GateCounters,
    GateDecision, GateError, NoCooldown, OwnedCaptureEngine, TimeGate, TimeGateConfig,
    TriggerDisposition,
};
use krabilorean::policy::Checked;

const PRE: usize = 3;
const POST: usize = 2;
const CAPTURE: usize = 6;
const BANKS: usize = 2;
const WARM_UP_SAMPLES: u32 = 8;
const CAPTURE_INTERVAL_MS: u32 = 5_000;
const PUBLISH_INTERVAL_MS: u32 = 20_000;
const SEND_RETRY_INTERVAL_MS: u32 = 1_000;

/// Starts close enough to `u32::MAX` that the scenario crosses rollover.
const START_MS: u32 = 0xFFFF_0000;
const DURATION_MS: u32 = 120_000;
const LINK_UP_AFTER_MS: u32 = 30_000;
const BURST_EVERY_MS: u32 = 4_000;
const BURST_LENGTH_MS: u32 = 2_000;

type Capture = OwnedCaptureEngine<PRE, POST, CAPTURE, BANKS, DropNewest, NoCooldown, u64, i16>;

/// A failure from one of the two layers the signal composes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SignalError {
    Capture(Error),
    Gate(GateError),
}

impl From<Error> for SignalError {
    fn from(value: Error) -> Self {
        Self::Capture(value)
    }
}

impl From<GateError> for SignalError {
    fn from(value: GateError) -> Self {
        Self::Gate(value)
    }
}

struct Signal {
    detector: ActivityDetector<Checked, u32, i16>,
    capture: Capture,
    capture_gate: TimeGate<u32>,
    publish_gate: TimeGate<u32>,
    retry_gate: TimeGate<u32>,
    triggers: u32,
    failed_sends: u32,
    last_capture_ms: Option<u32>,
    shortest_capture_gap_ms: Option<u32>,
}

impl Signal {
    const fn new() -> Result<Self, Error> {
        let detection = DetectionConfig::new(
            100,
            1_000,
            const { NonZeroU32::new(WARM_UP_SAMPLES).unwrap() },
            const { NonZeroU32::new(2).unwrap() },
            const { NonZeroU32::new(3).unwrap() },
        );
        let capture_gate = match TimeGateConfig::new(CAPTURE_INTERVAL_MS) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let publish_gate = match TimeGateConfig::new(PUBLISH_INTERVAL_MS) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let retry_gate = match TimeGateConfig::new(SEND_RETRY_INTERVAL_MS) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let capture = Capture::new(0);
        let detector = match ActivityDetector::new(detection) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        Ok(Self {
            detector,
            capture,
            capture_gate: TimeGate::<u32>::new(capture_gate),
            publish_gate: TimeGate::<u32>::new(publish_gate),
            retry_gate: TimeGate::<u32>::new(retry_gate),
            triggers: 0,
            failed_sends: 0,
            last_capture_ms: None,
            shortest_capture_gap_ms: None,
        })
    }

    /// Gives every gate the time, whichever of them this call goes on to use, so `on_sample` and
    /// `publish` share one clock and their times must not decrease across both. A quiet signal
    /// would otherwise leave a gate idle past its step limit. All of them advance or none do, so a
    /// bad time is rejected before it can consume a sample, and later calls at `now_ms` can't fail.
    fn advance(&mut self, now_ms: u32) -> Result<(), GateError> {
        let mut gates = [self.capture_gate, self.publish_gate, self.retry_gate];
        for gate in &mut gates {
            gate.observe(now_ms)?;
        }
        [self.capture_gate, self.publish_gate, self.retry_gate] = gates;
        Ok(())
    }

    /// Replaces every gate's clock after a known discontinuity, such as a timer restart.
    #[cfg(test)]
    fn resync(&mut self, now_ms: u32) {
        self.capture_gate.resync(now_ms);
        self.publish_gate.resync(now_ms);
        self.retry_gate.resync(now_ms);
    }

    /// Detects, asks the cooldown gate, and spends its permit only if a bank took the capture. A
    /// rejected time leaves the signal unchanged, and the sample unconsumed.
    fn on_sample(&mut self, sample: i16, now_ms: u32) -> Result<(), SignalError> {
        self.advance(now_ms)?;
        let detection = self.detector.update(sample)?;
        let mut granted = false;
        if detection.triggered {
            self.triggers = self.triggers.saturating_add(1);
            granted = self.capture_gate.begin(now_ms)? == GateDecision::Granted;
        }
        let update = self.capture.update(sample, granted);
        if granted {
            match update.trigger {
                TriggerDisposition::Accepted | TriggerDisposition::ReplacedOldest => {
                    self.capture_gate.commit(now_ms)?;
                    self.note_capture(now_ms);
                }
                _ => self.capture_gate.abort()?,
            }
        }
        Ok(())
    }

    /// Sends the oldest capture if the budget allows, and spends the budget only if it was sent.
    /// A capture that couldn't be sent stays retained for the next attempt.
    ///
    /// A free abort means the budget limits sends that worked, not attempts, and a failed attempt
    /// still costs airtime. So the retry gate spends on every attempt, whatever its outcome.
    fn publish(
        &mut self,
        now_ms: u32,
        send: impl FnOnce(&CompletedCapture<'_, i16>) -> bool,
    ) -> Result<(), SignalError> {
        self.advance(now_ms)?;
        let Some(capture) = self.capture.oldest() else {
            return Ok(());
        };
        if self.publish_gate.begin(now_ms)? != GateDecision::Granted {
            return Ok(());
        }
        if self.retry_gate.try_spend(now_ms)? != GateDecision::Granted {
            self.publish_gate.abort()?;
            return Ok(());
        }
        if send(&capture) {
            self.publish_gate.commit(now_ms)?;
            self.capture.release_oldest();
        } else {
            self.publish_gate.abort()?;
            self.failed_sends = self.failed_sends.saturating_add(1);
        }
        Ok(())
    }

    fn note_capture(&mut self, now_ms: u32) {
        if let Some(last) = self.last_capture_ms {
            let gap = now_ms.wrapping_sub(last);
            self.shortest_capture_gap_ms = Some(match self.shortest_capture_gap_ms {
                Some(shortest) if shortest < gap => shortest,
                _ => gap,
            });
        }
        self.last_capture_ms = Some(now_ms);
    }

    fn report(&self) -> SignalReport {
        SignalReport {
            triggers: self.triggers,
            failed_sends: self.failed_sends,
            shortest_capture_gap_ms: self.shortest_capture_gap_ms,
            capture: self.capture.counters(),
            capture_gate: self.capture_gate.counters(),
            publish_gate: self.publish_gate.counters(),
            retry_gate: self.retry_gate.counters(),
        }
    }

    #[cfg(test)]
    const fn ready_banks(&self) -> usize {
        self.capture.ready_banks()
    }

    #[cfg(test)]
    const fn is_capturing(&self) -> bool {
        self.capture.is_capturing()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SignalReport {
    triggers: u32,
    failed_sends: u32,
    shortest_capture_gap_ms: Option<u32>,
    capture: CaptureCounters<u64, DropNewest, NoCooldown>,
    capture_gate: GateCounters<u32>,
    publish_gate: GateCounters<u32>,
    retry_gate: GateCounters<u32>,
}

impl SignalReport {
    /// Every trigger, capture and send has to be accounted for by exactly one outcome.
    fn reconciles(&self) -> bool {
        let capture_gate = self.capture_gate;
        let publish_gate = self.publish_gate;
        let retry_gate = self.retry_gate;
        let capture = self.capture;
        let wide = u64::from;
        wide(self.triggers)
            == wide(capture_gate.granted)
                + wide(capture_gate.suppressed_cooldown)
                + wide(capture_gate.suppressed_pending)
            && wide(capture_gate.granted)
                == wide(capture_gate.committed) + wide(capture_gate.aborted)
            && wide(capture_gate.committed) == capture.accepted
            && wide(capture_gate.aborted) == capture.dropped_no_bank + capture.suppressed_active
            && wide(publish_gate.granted)
                == wide(publish_gate.committed) + wide(publish_gate.aborted)
            && wide(publish_gate.committed) == capture.released
            && wide(publish_gate.aborted)
                == wide(self.failed_sends) + wide(retry_gate.suppressed_cooldown)
            && wide(retry_gate.committed) == wide(publish_gate.committed) + wide(self.failed_sends)
    }
}

/// Bursts of activity every few seconds, independent of the rate they're sampled at.
const fn sample_at(index: u32, elapsed_ms: u32) -> i16 {
    if elapsed_ms % BURST_EVERY_MS >= BURST_LENGTH_MS {
        0
    } else if index.is_multiple_of(2) {
        1_000
    } else {
        -1_000
    }
}

/// Runs one signal at a fixed sample period, with the link down for the first part of the run.
fn run_scenario(period_ms: u32) -> Result<SignalReport, SignalError> {
    let mut signal = Signal::new()?;
    let mut index = 0_u32;
    let mut elapsed_ms = 0_u32;
    while elapsed_ms < DURATION_MS {
        let now_ms = START_MS.wrapping_add(elapsed_ms);
        signal.on_sample(sample_at(index, elapsed_ms), now_ms)?;
        signal.publish(now_ms, |_capture| elapsed_ms >= LINK_UP_AFTER_MS)?;
        index = index.wrapping_add(1);
        elapsed_ms = elapsed_ms.saturating_add(period_ms);
    }
    Ok(signal.report())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for (name, period_ms) in [("fast, 10 ms", 10), ("slow, 500 ms", 500)] {
        let report = run_scenario(period_ms).map_err(|error| format!("{error:?}"))?;
        assert!(report.reconciles(), "the accounting did not reconcile");
        println!(
            "{name}: triggers={} captures={} suppressed={} dropped={} shortest_gap_ms={:?} \
             published={} failed_sends={} retries_held={} budget_suppressed={}",
            report.triggers,
            report.capture_gate.committed,
            report.capture_gate.suppressed_cooldown,
            report.capture.dropped_no_bank,
            report.shortest_capture_gap_ms,
            report.publish_gate.committed,
            report.failed_sends,
            report.retry_gate.suppressed_cooldown,
            report.publish_gate.suppressed_cooldown,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scenario_reconciles_and_shows_each_rule_at_both_rates() {
        for period_ms in [10, 500] {
            let report = run_scenario(period_ms).expect("no errors");
            assert!(report.reconciles(), "{report:?}");
            assert!(report.capture_gate.committed > 1, "{report:?}");
            assert!(report.capture_gate.suppressed_cooldown > 0, "{report:?}");
            // The bank stays full while the link is down, so captures fail without spending.
            assert!(report.capture_gate.aborted > 0, "{report:?}");
            assert!(
                report.shortest_capture_gap_ms.expect("several captures") >= CAPTURE_INTERVAL_MS,
                "{report:?}"
            );
            // The retry gate limits failed attempts, which the budget doesn't.
            assert!(report.failed_sends > 1, "{report:?}");
            let attempts = u64::from(LINK_UP_AFTER_MS / SEND_RETRY_INTERVAL_MS + 1);
            assert!(u64::from(report.failed_sends) <= attempts, "{report:?}");
            assert!(report.retry_gate.suppressed_cooldown > 0, "{report:?}");
            assert_eq!(
                report.capture.released,
                u64::from(report.publish_gate.committed)
            );
            let budget = u64::from((DURATION_MS - LINK_UP_AFTER_MS) / PUBLISH_INTERVAL_MS);
            assert!(report.capture.released >= 2, "{report:?}");
            assert!(report.capture.released <= budget + 1, "{report:?}");
        }
    }

    #[test]
    fn warm_up_holds_back_detection_and_a_gate_grants_the_first_trigger_after_it() {
        let mut signal = Signal::new().expect("valid configuration");
        for index in 0..WARM_UP_SAMPLES - 1 {
            let sample = if index % 2 == 0 { 1_000 } else { -1_000 };
            signal.on_sample(sample, index).expect("no errors");
            assert_eq!(signal.report().triggers, 0);
        }
        signal
            .on_sample(-1_000, WARM_UP_SAMPLES)
            .expect("no errors");
        let report = signal.report();
        assert_eq!(report.triggers, 1);
        assert_eq!(report.capture_gate.committed, 1);
        assert!(signal.is_capturing());
        assert_eq!(signal.ready_banks(), 0);
    }

    #[test]
    fn a_failed_send_keeps_the_capture_and_spends_no_budget() {
        let mut signal = Signal::new().expect("valid configuration");
        let mut now = 0;
        let mut index = 0;
        while signal.ready_banks() == 0 {
            let sample = if index % 2 == 0 { 1_000 } else { -1_000 };
            signal.on_sample(sample, now).expect("no errors");
            index += 1;
            now += 1;
        }
        signal.publish(now, |_| false).expect("no errors");
        assert_eq!(signal.ready_banks(), 1);
        assert_eq!(signal.report().failed_sends, 1);
        assert_eq!(signal.report().publish_gate.committed, 0);

        // The retry gate holds this one back, so the link isn't even tried.
        signal
            .publish(now, |_| panic!("the retry gate should hold this attempt"))
            .expect("no errors");
        assert_eq!(signal.report().retry_gate.suppressed_cooldown, 1);

        // The budget is untouched, so a retry goes out as soon as the retry gate allows it.
        signal
            .publish(now + SEND_RETRY_INTERVAL_MS, |_| true)
            .expect("no errors");
        assert_eq!(signal.ready_banks(), 0);
        assert_eq!(signal.report().publish_gate.committed, 1);
        assert!(signal.report().reconciles());
    }

    const DAY_MS: u32 = 24 * 60 * 60 * 1_000;

    /// Drives alternating samples until the signal has spent one more capture permit.
    fn capture_once_more(signal: &mut Signal, now: &mut u32) {
        let target = signal.report().capture_gate.committed + 1;
        let mut index = 0_u32;
        while signal.report().capture_gate.committed < target {
            assert!(index < 1_000, "{:?}", signal.report());
            let sample = if index.is_multiple_of(2) {
                1_000
            } else {
                -1_000
            };
            signal.on_sample(sample, *now).expect("no errors");
            index += 1;
            *now = now.wrapping_add(1);
        }
    }

    /// Runs alternating samples until a capture is ready, then sends it through a failure and a retry.
    fn capture_and_publish(signal: &mut Signal, now: &mut u32) {
        capture_once_more(signal, now);
        for _ in 0..POST {
            signal.on_sample(0, *now).expect("no errors");
        }
        assert_eq!(signal.ready_banks(), 1);
        signal.publish(*now, |_| false).expect("no errors");
        *now = now.wrapping_add(SEND_RETRY_INTERVAL_MS);
        signal.publish(*now, |_| true).expect("no errors");
        assert_eq!(signal.ready_banks(), 0);
    }

    #[test]
    fn a_signal_that_stays_quiet_past_the_step_limit_still_captures_and_publishes() {
        let mut signal = Signal::new().expect("valid configuration");
        let mut now = 0_u32;
        // Every gate has a clock by now, so one left behind by the gap would read it as backward.
        capture_and_publish(&mut signal, &mut now);
        // Thirty days lands between 2^31 ms and a whole wrap, the span a skipped gate can't accept.
        for _ in 0..30 {
            now = now.wrapping_add(DAY_MS);
            signal.on_sample(0, now).expect("no errors");
        }
        capture_and_publish(&mut signal, &mut now);
        let report = signal.report();
        assert_eq!(report.capture_gate.committed, 2);
        assert_eq!(report.publish_gate.committed, 2);
        assert_eq!(report.failed_sends, 2);
        assert!(report.reconciles(), "{report:?}");
    }

    #[test]
    fn a_stale_time_on_the_triggering_sample_does_not_consume_it() {
        let mut signal = Signal::new().expect("valid configuration");
        let sample_at = |index: u32| {
            if index.is_multiple_of(2) {
                1_000
            } else {
                -1_000
            }
        };
        let last = WARM_UP_SAMPLES - 1;
        for index in 0..last {
            signal
                .on_sample(sample_at(index), 100 + index)
                .expect("no errors");
        }
        assert!(matches!(
            signal.on_sample(sample_at(last), 0),
            Err(SignalError::Gate(GateError::TimeWentBackward { .. }))
        ));
        assert_eq!(signal.report().triggers, 0);

        // The detector hasn't seen it, so the same sample at a good time is the one that triggers.
        signal
            .on_sample(sample_at(last), 100 + last)
            .expect("no errors");
        assert_eq!(signal.report().triggers, 1);
        assert_eq!(
            signal.report().capture.observed_samples,
            u64::from(WARM_UP_SAMPLES)
        );
    }

    #[test]
    fn a_stale_time_leaves_the_signal_unchanged_and_resync_recovers() {
        let mut signal = Signal::new().expect("valid configuration");
        let mut now = 1_000_u32;
        capture_once_more(&mut signal, &mut now);
        let before = signal.report();

        let stale = now - 500;
        for sample in [1_000, -1_000, 1_000] {
            assert!(matches!(
                signal.on_sample(sample, stale),
                Err(SignalError::Gate(GateError::TimeWentBackward { .. }))
            ));
        }
        assert!(matches!(
            signal.publish(stale, |_| panic!("no send on a bad time")),
            Err(SignalError::Gate(GateError::TimeWentBackward { .. }))
        ));
        assert_eq!(signal.report(), before);
        assert!(before.reconciles(), "{before:?}");

        // The caller knows the timer restarted, so it says so.
        signal.resync(stale);
        signal.on_sample(0, stale).expect("no errors");
        let after = signal.report();
        assert_eq!(
            after.capture.observed_samples,
            before.capture.observed_samples + 1
        );
        assert_eq!(after.capture_gate.resyncs, 1);
        assert_eq!(after.publish_gate.resyncs, 1);
        assert_eq!(after.retry_gate.resyncs, 1);
    }
}
