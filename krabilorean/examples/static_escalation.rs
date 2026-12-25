//! Three watched signals built entirely in a `static` initializer, with no application `unsafe`.
//!
//! Firmware would use its own container, such as `cortex_m::interrupt::Mutex<RefCell<_>>`; a host
//! `Mutex` keeps this example runnable.
#![forbid(unsafe_code)]

use std::sync::Mutex;

#[cfg(test)]
use krabilorean::capture::CaptureEngine;
use krabilorean::capture::{
    CaptureCounters, CaptureUpdate, CompletedCapture, DropNewest, FixedCooldown, OwnedCaptureEngine,
};
use krabilorean::{
    Error,
    arithmetic::NearestTiesAway,
    online::{
        Directional, Falling, Rising, TransientConfig, TransientIndicator, TransientSnapshot,
    },
    policy::Checked,
    view::SampleView,
    windowed::{CompactProfile, CompactWorkspace},
};

const PRE: usize = 15;
const POST: usize = 16;
const CAPTURE: usize = 32;
const BANKS: usize = 2;
const SIGNALS: usize = 3;

type Overload = DropNewest;
type Cooldown = FixedCooldown<32>;
type OwnedCapture = OwnedCaptureEngine<PRE, POST, CAPTURE, BANKS, Overload, Cooldown, u64, i16>;
#[cfg(test)]
type BorrowedCapture<'a> =
    CaptureEngine<'a, PRE, POST, CAPTURE, BANKS, Overload, Cooldown, u64, i16>;
type Detector<T> = TransientIndicator<4, 8, T, NearestTiesAway, Checked, u32, i16>;
type Profile = CompactProfile<CAPTURE, 1, u8, i16>;
type Workspace = CompactWorkspace<CAPTURE, 1, i16>;

/// The direction a signal watches, with its configuration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Watch {
    Rising(TransientConfig<Directional<Rising>>),
    Falling(TransientConfig<Directional<Falling>>),
}

/// A rising or a falling detector. The direction is a type parameter of the detector, so signals
/// that watch different directions share this enum to fit in one array.
#[derive(Clone, Debug, Eq, PartialEq)]
enum Transient {
    Rising(Detector<Directional<Rising>>),
    Falling(Detector<Directional<Falling>>),
}

impl Transient {
    const fn new(watch: Watch) -> Result<Self, Error> {
        match watch {
            Watch::Rising(config) => match Detector::new(config) {
                Ok(detector) => Ok(Self::Rising(detector)),
                Err(error) => Err(error),
            },
            Watch::Falling(config) => match Detector::new(config) {
                Ok(detector) => Ok(Self::Falling(detector)),
                Err(error) => Err(error),
            },
        }
    }

    fn update(&mut self, sample: i16) -> Result<(), Error> {
        match self {
            Self::Rising(detector) => detector.update(sample),
            Self::Falling(detector) => detector.update(sample),
        }
    }

    fn snapshot(&self) -> Option<TransientSnapshot<u32>> {
        match self {
            Self::Rising(detector) => detector.snapshot(),
            Self::Falling(detector) => detector.snapshot(),
        }
    }
}

macro_rules! configured {
    ($value:expr) => {
        match $value {
            Ok(value) => value,
            Err(error) => return Err(error),
        }
    };
}

/// Runtime parameters for the three signals and the selected autocorrelation lag.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Config {
    transients: [Watch; SIGNALS],
    lags: [u8; 1],
}

impl Config {
    const fn new() -> Result<Self, Error> {
        Ok(Self {
            transients: [
                Watch::Rising(configured!(TransientConfig::directional(32, 1536, 3))),
                Watch::Falling(configured!(TransientConfig::directional(32, 1536, 3))),
                Watch::Falling(configured!(TransientConfig::directional(32, 1536, 20))),
            ],
            lags: [1],
        })
    }
}

const CONFIG: Config = match Config::new() {
    Ok(config) => config,
    Err(_) => panic!("invalid static escalation configuration"),
};

/// One watched signal: its detector and whichever capture storage form the caller selected.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Signal<K> {
    transient: Transient,
    capture: K,
}

/// Complete escalation state, suitable for evaluation inside a `static` initializer.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Escalation {
    signals: [Signal<OwnedCapture>; SIGNALS],
    profile: Profile,
    workspace: Workspace,
}

impl Escalation {
    const fn new(config: Config) -> Result<Self, Error> {
        let [noise, rssi, slack] = config.transients;
        Ok(Self {
            signals: [
                Signal {
                    transient: configured!(Transient::new(noise)),
                    capture: OwnedCapture::new(0),
                },
                Signal {
                    transient: configured!(Transient::new(rssi)),
                    capture: OwnedCapture::new(0),
                },
                Signal {
                    transient: configured!(Transient::new(slack)),
                    capture: OwnedCapture::new(0),
                },
            ],
            profile: configured!(Profile::new(config.lags)),
            workspace: Workspace::new(),
        })
    }

    fn is_empty(&self) -> bool {
        signals_are_empty(&self.signals)
    }
}

/// The capture operations the lifecycle needs, implemented by both storage forms.
trait CaptureBackend {
    fn update(&mut self, sample: i16, trigger: bool) -> CaptureUpdate;
    fn oldest(&self) -> Option<CompletedCapture<'_, i16>>;
    fn release_oldest(&mut self) -> bool;
    fn counters(&self) -> CaptureCounters<u64, Overload, Cooldown>;
}

impl CaptureBackend for OwnedCapture {
    fn update(&mut self, sample: i16, trigger: bool) -> CaptureUpdate {
        OwnedCapture::update(self, sample, trigger)
    }
    fn oldest(&self) -> Option<CompletedCapture<'_, i16>> {
        OwnedCapture::oldest(self)
    }
    fn release_oldest(&mut self) -> bool {
        OwnedCapture::release_oldest(self)
    }
    fn counters(&self) -> CaptureCounters<u64, Overload, Cooldown> {
        OwnedCapture::counters(self)
    }
}

#[cfg(test)]
impl CaptureBackend for BorrowedCapture<'_> {
    fn update(&mut self, sample: i16, trigger: bool) -> CaptureUpdate {
        BorrowedCapture::update(self, sample, trigger)
    }
    fn oldest(&self) -> Option<CompletedCapture<'_, i16>> {
        BorrowedCapture::oldest(self)
    }
    fn release_oldest(&mut self) -> bool {
        BorrowedCapture::release_oldest(self)
    }
    fn counters(&self) -> CaptureCounters<u64, Overload, Cooldown> {
        BorrowedCapture::counters(self)
    }
}

fn signals_are_empty<K: CaptureBackend>(signals: &[Signal<K>; SIGNALS]) -> bool {
    signals.iter().all(|signal| {
        let counters = signal.capture.counters();
        signal.transient.snapshot().is_none()
            && signal.capture.oldest().is_none()
            && counters.observed_samples == 0
            && counters.triggers == 0
    })
}

const BASELINE_SAMPLES: usize = 96;
const STEP_SAMPLES: usize = 24;
const PERIOD: usize = BASELINE_SAMPLES + STEP_SAMPLES;
/// Enough events to fill both banks and force one `DropNewest` rejection.
const EVENTS: usize = BANKS + 1;
const STEPS: [i16; SIGNALS] = [40, -40, -40];

/// A pure description of the stream, so captures can be checked without trusting the engine.
const fn stream_sample(step: i16, index: usize) -> i16 {
    let dither = (index % 3) as i16 - 1;
    if index % PERIOD < BASELINE_SAMPLES {
        dither
    } else {
        dither + step
    }
}

/// What one signal's lifecycle retained, for reporting and comparison across storage forms.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SignalReport {
    counters: CaptureCounters<u64, Overload, Cooldown>,
    sums: [i128; BANKS],
    lag_one_q30: [Option<i32>; BANKS],
}

/// Feeds each signal through warm-up and events, then analyzes and releases each capture in order.
///
/// Returns `Ok(None)` if any capture differs from the stream or any count fails to reconcile.
fn run_lifecycle<K: CaptureBackend>(
    signals: &mut [Signal<K>; SIGNALS],
    profile: &Profile,
    workspace: &mut Workspace,
) -> Result<Option<[SignalReport; SIGNALS]>, Error> {
    let mut reports = [None; SIGNALS];
    for ((signal, step), report) in signals.iter_mut().zip(STEPS).zip(reports.iter_mut()) {
        *report = run_signal(signal, step, profile, workspace)?;
    }
    let [Some(first), Some(second), Some(third)] = reports else {
        return Ok(None);
    };
    Ok(Some([first, second, third]))
}

fn run_signal<K: CaptureBackend>(
    signal: &mut Signal<K>,
    step: i16,
    profile: &Profile,
    workspace: &mut Workspace,
) -> Result<Option<SignalReport>, Error> {
    for index in 0..PERIOD * EVENTS {
        let sample = stream_sample(step, index);
        // A detector error returns here, before capture state changes for this sample.
        signal.transient.update(sample)?;
        let triggered = signal
            .transient
            .snapshot()
            .is_some_and(|decision| decision.active && decision.current_run == 1);
        signal.capture.update(sample, triggered);
    }

    let mut sums = [0; BANKS];
    let mut lag_one_q30 = [None; BANKS];
    for (event, (sum, lag_one)) in sums.iter_mut().zip(lag_one_q30.iter_mut()).enumerate() {
        let Some(capture) = signal.capture.oldest() else {
            return Ok(None);
        };
        if !capture_matches_stream(&capture, step, event) {
            return Ok(None);
        }
        let result = profile.evaluate(&capture, workspace)?;
        if usize::from(result.summary.samples) != CAPTURE {
            return Ok(None);
        }
        *sum = i128::from(result.summary.sum);
        *lag_one = match result.autocorrelation.values_q30 {
            Ok(values) => values.first().copied(),
            Err(_) => None,
        };
        if !signal.capture.release_oldest() {
            return Ok(None);
        }
    }

    let counters = signal.capture.counters();
    let reconciled = counters.observed_samples == (PERIOD * EVENTS) as u64
        && counters.triggers
            == counters.accepted
                + counters.suppressed_active
                + counters.suppressed_cooldown
                + counters.dropped_no_bank
        && counters.accepted == BANKS as u64
        && counters.completed == BANKS as u64
        && counters.dropped_no_bank == 1
        && counters.released == BANKS as u64
        && signal.capture.oldest().is_none();
    if !reconciled {
        return Ok(None);
    }
    Ok(Some(SignalReport {
        counters,
        sums,
        lag_one_q30,
    }))
}

fn capture_matches_stream(capture: &CompletedCapture<'_, i16>, step: i16, event: usize) -> bool {
    let trigger_index = event * PERIOD + BASELINE_SAMPLES;
    capture.len() == CAPTURE
        && capture.pre_samples() == PRE
        && capture.post_samples() == POST
        && (0..CAPTURE)
            .all(|i| capture.sample(i) == Some(stream_sample(step, trigger_index + i - PRE)))
}

// The complete aggregate is evaluated by the compiler. Invalid capture dimensions are rejected
// during compilation, and this error arm reports any invalid runtime parameter the same way.
static ESCALATION: Mutex<Escalation> = Mutex::new(
    const {
        match Escalation::new(CONFIG) {
            Ok(state) => state,
            Err(_) => panic!("invalid static escalation"),
        }
    },
);

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut guard = ESCALATION.lock().map_err(|_| "escalation lock poisoned")?;
    let state = &mut *guard;
    assert!(state.is_empty(), "static initial state must be empty");

    let reports = run_lifecycle(&mut state.signals, &state.profile, &mut state.workspace)
        .map_err(|error| format!("numerical failure: {error:?}"))?
        .ok_or("a capture differed from the stream or its counts did not reconcile")?;
    assert_eq!(reports.len(), SIGNALS);

    for (name, report) in ["noise", "rssi", "slack"].into_iter().zip(reports) {
        let counters = report.counters;
        println!(
            "{name}: observed={} triggers={} accepted={} completed={} dropped={} released={} \
             sums={:?} lag1_q30={:?}",
            counters.observed_samples,
            counters.triggers,
            counters.accepted,
            counters.completed,
            counters.dropped_no_bank,
            counters.released,
            report.sums,
            report.lag_one_q30,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_escalation_aggregate_completes_its_lifecycle_like_the_borrowed_form() {
        let mut guard = ESCALATION.lock().expect("unpoisoned");
        let state = &mut *guard;
        assert_eq!(
            *state,
            Escalation::new(CONFIG).expect("valid configuration"),
            "const and runtime aggregate construction must be identical"
        );
        assert!(state.is_empty());
        let owned_reports = run_lifecycle(&mut state.signals, &state.profile, &mut state.workspace)
            .expect("representable")
            .expect("captures and counts reconcile");

        let mut pre = [[0_i16; PRE]; SIGNALS];
        let mut banks = [[[0_i16; CAPTURE]; BANKS]; SIGNALS];
        let [noise_pre, rssi_pre, slack_pre] = &mut pre;
        let [noise_banks, rssi_banks, slack_banks] = &mut banks;
        let [noise, rssi, slack] = CONFIG.transients;
        let mut signals: [Signal<BorrowedCapture<'_>>; SIGNALS] = [
            Signal {
                transient: Transient::new(noise).expect("valid"),
                capture: BorrowedCapture::new(noise_pre, noise_banks),
            },
            Signal {
                transient: Transient::new(rssi).expect("valid"),
                capture: BorrowedCapture::new(rssi_pre, rssi_banks),
            },
            Signal {
                transient: Transient::new(slack).expect("valid"),
                capture: BorrowedCapture::new(slack_pre, slack_banks),
            },
        ];
        assert!(signals_are_empty(&signals));
        let profile = Profile::new(CONFIG.lags).expect("valid lags");
        let mut workspace = Workspace::new();
        let borrowed_reports = run_lifecycle(&mut signals, &profile, &mut workspace)
            .expect("representable")
            .expect("captures and counts reconcile");

        assert_eq!(owned_reports, borrowed_reports);
        for report in owned_reports {
            assert_eq!(report.counters.accepted, 2);
            assert_eq!(report.counters.dropped_no_bank, 1);
            assert_eq!(report.counters.released, 2);
        }
    }
}
