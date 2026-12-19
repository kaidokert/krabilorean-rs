use core::num::NonZeroU32;

use crate::arithmetic::UnsignedWideRatio;
use crate::metadata::{
    Complexity, ComposedId, Descriptor, FieldShape, FieldUnit, History, KRABILOREAN_V1,
    Representation, word_id,
};
use crate::online::{
    Disabled, OnlineBuilder, OnlineProcessor, RawMomentsSnapshot, RunningMoments,
    ThresholdCrossings, ThresholdCrossingsSnapshot, ThresholdRuns, ThresholdRunsSnapshot,
};
use crate::policy::{CounterWord, OverflowPolicy};
use crate::sample::{MomentWord, SampleWord};
use crate::{Error, Quality};

use super::engine::{CaptureEngine, CaptureUpdate, CompletedCapture};
use super::policy::{CooldownPolicy, OverloadPolicy};

word_id!(
    ActivityDetectorId<S: SampleWord, C: CounterWord>,
    "org.krabilorean/online/activity-detector",
    ["variance-crossing-run-", S::NAME, "-", C::NAME],
    "v1"
);

const ACTIVITY_DETECTOR_FIELDS: Descriptor = Descriptor {
    id: "",
    history: History::DetectionEpisode,
    representation: Representation::UnsignedWideRatio,
    minimum_samples: 1,
    complexity: Complexity::Constant,
    provenance: KRABILOREAN_V1,
    unit: FieldUnit::Mixed,
    shape: &FieldShape::Record {
        components: &[
            "population_variance",
            "crossings",
            "current_run",
            "longest_run",
            "triggered",
        ],
    },
};

/// Descriptor for the composed variance-crossing-run activity detector over `S` counted in `C`.
pub const fn activity_detector_descriptor<S: SampleWord, C: CounterWord>() -> Descriptor {
    Descriptor {
        id: ComposedId::<ActivityDetectorId<S, C>>::ID,
        representation: Representation::UnsignedWideRatio
            .scaled(S::FRACTIONAL_BITS.saturating_mul(2)),
        ..ACTIVITY_DETECTOR_FIELDS
    }
}

/// Descriptor for the `i16` composed activity detector counted in `u32`.
pub const ONLINE_ACTIVITY_DETECTOR: Descriptor = activity_detector_descriptor::<i16, u32>();

/// Runtime trigger parameters that do not change detector layout, for samples of the word `S`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DetectionConfig<S> {
    activity_threshold: S,
    variance_threshold: u64,
    minimum_samples: NonZeroU32,
    minimum_crossings: NonZeroU32,
    minimum_run: NonZeroU32,
}

/// Machine-readable detector semantics and runtime thresholds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DetectionDescriptor<S> {
    /// Static numerical contract.
    pub profile: Descriptor,
    /// Complete runtime trigger configuration.
    pub config: DetectionConfig<S>,
}

impl<S: Copy> DetectionConfig<S> {
    /// Creates a detector configuration requiring exact population variance strictly greater than
    /// `variance_threshold` (squared raw `S` units) and at least `minimum_crossings` or a current
    /// strict-high run of `minimum_run`.
    pub const fn new(
        activity_threshold: S,
        variance_threshold: u64,
        minimum_samples: NonZeroU32,
        minimum_crossings: NonZeroU32,
        minimum_run: NonZeroU32,
    ) -> Self {
        Self {
            activity_threshold,
            variance_threshold,
            minimum_samples,
            minimum_crossings,
            minimum_run,
        }
    }

    /// Threshold used by crossing and strict-run summaries.
    pub const fn activity_threshold(self) -> S {
        self.activity_threshold
    }

    /// Strict population-variance threshold in squared raw `S` units.
    pub const fn variance_threshold(self) -> u64 {
        self.variance_threshold
    }

    /// Minimum samples in one detection episode.
    pub const fn minimum_samples(self) -> NonZeroU32 {
        self.minimum_samples
    }

    /// Minimum cumulative threshold crossings in an episode.
    pub const fn minimum_crossings(self) -> NonZeroU32 {
        self.minimum_crossings
    }

    /// Minimum current strict-high run in an episode.
    pub const fn minimum_run(self) -> NonZeroU32 {
        self.minimum_run
    }
}

/// Result of one online activity-detector update before any automatic reset, with its counts in
/// the counter word `C`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DetectionSnapshot<C> {
    /// Accepted samples in the current detection episode.
    pub samples: C,
    /// Exact cumulative population variance.
    pub population_variance: Option<UnsignedWideRatio>,
    /// Cumulative threshold crossings.
    pub crossings: C,
    /// Current strict-high run length.
    pub current_run: C,
    /// Longest strict-high run in the episode.
    pub longest_run: C,
    /// Whether this update met the complete trigger contract.
    pub triggered: bool,
    /// Combined numerical quality. Saturated summaries never assert a trigger.
    pub quality: Quality,
}

/// Whether a count in a counter word `counter_bits` wide can reach `minimum`.
const fn reachable(minimum: u32, counter_bits: u32) -> bool {
    counter_bits >= u32::BITS || minimum < (1 << counter_bits)
}

/// Transactional online variance, crossing, and run detector over `S` samples (counter word `C`
/// up to `u32`, per [`raw_moments_hold`](crate::online::raw_moments_hold); saturated summaries
/// never trigger).
///
/// ```
/// use core::num::NonZeroU32;
/// use krabilorean::capture::{ActivityDetector, DetectionConfig};
/// use krabilorean::policy::Checked;
/// let cfg = DetectionConfig::new(
///     5_i16,
///     4,
///     const { NonZeroU32::new(2).unwrap() },
///     const { NonZeroU32::new(1).unwrap() },
///     const { NonZeroU32::new(1).unwrap() },
/// );
/// let mut det = ActivityDetector::<Checked, u32, i16>::new(cfg).unwrap();
/// assert!(!det.update(0).unwrap().triggered);
/// assert!(det.update(10).unwrap().triggered);
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ActivityDetector<O: OverflowPolicy, C, S: MomentWord> {
    config: DetectionConfig<S>,
    moments: RunningMoments<O, C, S>,
    activity: Activity<O, C, S>,
}

/// The crossing and run summaries. The composed processor prepares both before committing either.
/// The moments stay outside it: their 8-byte sums would pad the processor and grow the detector.
type Activity<O, C, S> = OnlineProcessor<
    S,
    Disabled,
    Disabled,
    Disabled,
    Disabled,
    Disabled,
    ThresholdCrossings<O, C, S>,
    ThresholdRuns<O, C, S>,
>;

impl<O: OverflowPolicy, C: CounterWord, S: MomentWord> ActivityDetector<O, C, S> {
    /// Creates an empty detection episode.
    ///
    /// Fails with `InvalidConfiguration` when a configured minimum is above `C::MAX`: the counts
    /// could never reach it, so the detector could never trigger.
    pub const fn new(config: DetectionConfig<S>) -> Result<Self, Error> {
        if !Self::accepts(config) {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self::empty(config))
    }

    /// Whether `C` can count up to every configured minimum.
    const fn accepts(config: DetectionConfig<S>) -> bool {
        reachable(config.minimum_samples.get(), C::BITS)
            && reachable(config.minimum_crossings.get(), C::BITS)
            && reachable(config.minimum_run.get(), C::BITS)
    }

    /// Empty state for a configuration [`Self::accepts`] has checked.
    const fn empty(config: DetectionConfig<S>) -> Self {
        Self {
            config,
            moments: RunningMoments::new(),
            activity: OnlineBuilder::<S>::new()
                .threshold_crossings::<O, C>(config.activity_threshold)
                .threshold_runs::<O, C>(config.activity_threshold)
                .build(),
        }
    }

    /// Updates all numerical summaries transactionally and resets them after a trigger.
    pub fn update(&mut self, sample: S) -> Result<DetectionSnapshot<C>, Error> {
        // Both updates are transactional on their own. The moments advance a copy that is stored
        // only once the activity summaries have accepted the sample, so an error leaves every
        // field unchanged.
        let mut next_moments = self.moments;
        let moments = next_moments.update_snapshot(sample)?;
        self.activity.update(sample)?;
        self.moments = next_moments;

        // Both summaries have just accepted `sample`.
        let crossings = self.activity.crossings_slot().accepted_snapshot();
        let runs = self.activity.runs_slot().accepted_snapshot();
        let snapshot = self.classify(moments, crossings, runs);
        if snapshot.triggered {
            self.reset();
        }
        Ok(snapshot)
    }

    /// Clears the current episode while retaining configuration.
    pub fn reset(&mut self) {
        self.moments.reset();
        self.activity.reset();
    }

    /// Returns detector configuration.
    pub const fn config(&self) -> DetectionConfig<S> {
        self.config
    }

    /// Returns static semantics and complete runtime trigger parameters.
    pub const fn descriptor(&self) -> DetectionDescriptor<S> {
        DetectionDescriptor {
            profile: const { activity_detector_descriptor::<S, C>() },
            config: self.config,
        }
    }

    fn classify(
        &self,
        moments: RawMomentsSnapshot<C, S>,
        crossings: ThresholdCrossingsSnapshot<C, S>,
        runs: ThresholdRunsSnapshot<C, S>,
    ) -> DetectionSnapshot<C> {
        let variance = moments.population_variance();
        let quality = moments
            .quality
            .combine(crossings.quality)
            .combine(runs.quality);
        let enough_activity = crossings.crossings.to_u64()
            >= u64::from(self.config.minimum_crossings.get())
            || runs.current_run.to_u64() >= u64::from(self.config.minimum_run.get());
        let triggered = match variance {
            Some(value) => {
                let threshold_numerator = u128::from(self.config.variance_threshold)
                    .saturating_mul(u128::from(value.denominator.get()));
                quality == Quality::Complete
                    && C::nonzero_get(moments.samples).to_u64()
                        >= u64::from(self.config.minimum_samples.get())
                    && value.numerator > threshold_numerator
                    && enough_activity
            }
            None => false,
        };
        DetectionSnapshot {
            samples: C::nonzero_get(moments.samples),
            population_variance: variance,
            crossings: crossings.crossings,
            current_run: runs.current_run,
            longest_run: runs.longest_run,
            triggered,
            quality,
        }
    }
}

/// Combined detector and capture update, with the detector's counts in the counter word `C`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PipelineUpdate<C> {
    /// Numerical decision made from the current sample.
    pub detection: DetectionSnapshot<C>,
    /// Capture state-machine result for the same sample.
    pub capture: CaptureUpdate,
}

/// End-to-end online detection and caller-owned event capture over `S` trigger samples and `T`
/// frames (use [`Self::update`] when `T = S`, or [`Self::update_frame`] for multi-signal frames).
pub struct DetectedCapture<
    'a,
    const PRE: usize,
    const POST: usize,
    const CAPTURE: usize,
    const BANKS: usize,
    N: OverflowPolicy,
    K,
    O: OverloadPolicy,
    D: CooldownPolicy,
    C: CounterWord,
    S: MomentWord,
    T,
> {
    detector: ActivityDetector<N, K, S>,
    capture: CaptureEngine<'a, PRE, POST, CAPTURE, BANKS, O, D, C, T>,
}

impl<
    'a,
    const PRE: usize,
    const POST: usize,
    const CAPTURE: usize,
    const BANKS: usize,
    N: OverflowPolicy,
    K: CounterWord,
    O: OverloadPolicy,
    D: CooldownPolicy,
    C: CounterWord,
    S: MomentWord,
    T: Copy,
> DetectedCapture<'a, PRE, POST, CAPTURE, BANKS, N, K, O, D, C, S, T>
{
    /// Creates an integrated pipeline over caller-owned storage.
    pub const fn new(
        config: DetectionConfig<S>,
        pretrigger: &'a mut [T; PRE],
        banks: &'a mut [[T; CAPTURE]; BANKS],
    ) -> Result<Self, Error> {
        if !ActivityDetector::<N, K, S>::accepts(config) {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            detector: ActivityDetector::empty(config),
            capture: const_try!(CaptureEngine::new(pretrigger, banks)),
        })
    }

    /// Updates detection with `trigger_sample` first, then records `frame` under its trigger
    /// decision. A detection error leaves both the detector and the capture unchanged.
    pub fn update_frame(
        &mut self,
        trigger_sample: S,
        frame: T,
    ) -> Result<PipelineUpdate<K>, Error> {
        let detection = self.detector.update(trigger_sample)?;
        let capture = self.capture.update(frame, detection.triggered);
        Ok(PipelineUpdate { detection, capture })
    }

    /// Borrows the oldest completed capture.
    pub fn oldest(&self) -> Option<CompletedCapture<'_, T>> {
        self.capture.oldest()
    }

    /// Releases the oldest completed capture.
    pub fn release_oldest(&mut self) -> bool {
        self.capture.release_oldest()
    }

    /// Borrows the capture engine for accounting and state inspection.
    pub const fn capture(&self) -> &CaptureEngine<'a, PRE, POST, CAPTURE, BANKS, O, D, C, T> {
        &self.capture
    }

    /// Borrows the activity detector.
    pub const fn detector(&self) -> &ActivityDetector<N, K, S> {
        &self.detector
    }

    /// Resets the activity detector without discarding in-progress or ready captures.
    pub fn reset_detector(&mut self) {
        self.detector.reset();
    }
}

impl<
    const PRE: usize,
    const POST: usize,
    const CAPTURE: usize,
    const BANKS: usize,
    N: OverflowPolicy,
    K: CounterWord,
    O: OverloadPolicy,
    D: CooldownPolicy,
    C: CounterWord,
    S: MomentWord,
> DetectedCapture<'_, PRE, POST, CAPTURE, BANKS, N, K, O, D, C, S, S>
{
    /// Updates detection first, then records the same sample under its trigger decision.
    pub fn update(&mut self, sample: S) -> Result<PipelineUpdate<K>, Error> {
        self.update_frame(sample, sample)
    }
}

#[cfg(test)]
mod tests {
    use core::num::NonZeroU32;

    use super::{
        ActivityDetector, DetectedCapture, DetectionConfig, ONLINE_ACTIVITY_DETECTOR,
        activity_detector_descriptor,
    };
    use crate::capture::{DropNewest, NoCooldown, TriggerDisposition};
    use crate::metadata::History;
    use crate::policy::{Checked, Saturating};
    use crate::view::SampleView;
    use crate::{Error, Quality};

    fn nz(value: u32) -> NonZeroU32 {
        NonZeroU32::new(value).unwrap()
    }

    #[test]
    fn config_descriptor_triggers_reset_overflow_and_saturation_hold() {
        let cfg = DetectionConfig::new(5_i16, 4, nz(4), nz(2), nz(3));
        assert_eq!(cfg.activity_threshold(), 5);
        assert_eq!(cfg.variance_threshold(), 4);
        assert_eq!(cfg.minimum_samples(), nz(4));
        assert_eq!(cfg.minimum_crossings(), nz(2));
        assert_eq!(cfg.minimum_run(), nz(3));

        // Unreachable minima for u8 counter are rejected.
        let bad = DetectionConfig::new(0_i16, 0, nz(256), nz(1), nz(1));
        assert_eq!(
            ActivityDetector::<Checked, u8, i16>::new(bad),
            Err(Error::InvalidConfiguration)
        );
        let bad_cross = DetectionConfig::new(0_i16, 0, nz(1), nz(256), nz(1));
        assert_eq!(
            ActivityDetector::<Checked, u8, i16>::new(bad_cross),
            Err(Error::InvalidConfiguration)
        );
        let bad_run = DetectionConfig::new(0_i16, 0, nz(1), nz(1), nz(256));
        assert_eq!(
            ActivityDetector::<Checked, u8, i16>::new(bad_run),
            Err(Error::InvalidConfiguration)
        );

        let mut det = ActivityDetector::<Checked, u32, i16>::new(cfg).unwrap();
        assert_eq!(det.config(), cfg);
        let desc = det.descriptor();
        assert_eq!(desc.profile, ONLINE_ACTIVITY_DETECTOR);
        assert_eq!(desc.profile.history, History::DetectionEpisode);
        assert_eq!(
            activity_detector_descriptor::<u16, u8>().id,
            "org.krabilorean/online/activity-detector/variance-crossing-run-u16-u8/v1"
        );
        let fixed_desc = activity_detector_descriptor::<
            const_fixed::FixedI16<const_fixed::types::extra::U8>,
            u32,
        >();
        assert_eq!(
            fixed_desc.representation,
            crate::metadata::Representation::UnsignedWideRatio.scaled(16)
        );
        assert_eq!(desc.config, cfg);

        // Exact variance == variance_threshold tie does not trigger (strict > required).
        let tie_cfg = DetectionConfig::new(0_i16, 4, nz(2), nz(1), nz(1));
        let mut tie_det = ActivityDetector::<Checked, u32, i16>::new(tie_cfg).unwrap();
        assert!(!tie_det.update(0).unwrap().triggered);
        // Samples [0, 4] have exact population variance 4 == threshold -> no trigger.
        let tie = tie_det.update(4).unwrap();
        assert!(!tie.triggered);
        assert_eq!(tie.population_variance.unwrap().numerator, 16);
        assert_eq!(tie.population_variance.unwrap().denominator.get(), 4);

        // Triggers via strict-high run >= 3 and variance > 4, then automatically resets.
        for (sample, expect_trigger) in [(0, false), (10, false), (10, false), (10, true)] {
            let snap = det.update(sample).unwrap();
            assert_eq!(snap.triggered, expect_trigger);
            assert_eq!(snap.quality, Quality::Complete);
        }
        // Episode reset: first sample of new episode has samples == 1.
        let after = det.update(0).unwrap();
        assert_eq!(after.samples, 1);
        assert!(!after.triggered);
        det.reset();
        assert_eq!(det.update(10).unwrap().samples, 1);

        // Checked u8 overflows on 256th sample without mutating state.
        let quiet = DetectionConfig::new(100_i16, 1_000_000, nz(10), nz(10), nz(10));
        let mut narrow = ActivityDetector::<Checked, u8, i16>::new(quiet).unwrap();
        for _ in 0..u8::MAX {
            assert!(!narrow.update(0).unwrap().triggered);
        }
        let before = narrow;
        assert_eq!(narrow.update(0), Err(Error::Overflow));
        assert_eq!(narrow, before);

        // Saturating u8 loses Complete quality on 256th sample (population_variance() == None) and never triggers.
        let easy = DetectionConfig::new(0_i16, 0, nz(255), nz(1), nz(1));
        let mut sat = ActivityDetector::<Saturating, u8, i16>::new(easy).unwrap();
        for _ in 0..255 {
            assert!(!sat.update(0).unwrap().triggered);
        }
        let saturated = sat.update(100).unwrap();
        assert_eq!(saturated.quality, Quality::Saturated);
        assert_eq!(saturated.population_variance, None);
        assert!(!saturated.triggered);
    }

    #[test]
    fn detected_capture_pipeline_handles_single_multi_frame_and_errors() {
        let bad_cfg = DetectionConfig::new(0_i16, 0, nz(256), nz(1), nz(1));
        let mut pre = [0_i16; 2];
        let mut banks = [[0_i16; 4]; 1];
        assert!(
            DetectedCapture::<2, 1, 4, 1, Checked, u8, DropNewest, NoCooldown, u8, i16, i16>::new(
                bad_cfg, &mut pre, &mut banks
            )
            .is_err()
        );

        let cfg = DetectionConfig::new(5_i16, 4, nz(3), nz(1), nz(2));
        let mut bad_banks = [[0_i16; 3]; 1];
        assert!(
            DetectedCapture::<2, 1, 3, 1, Checked, u8, DropNewest, NoCooldown, u8, i16, i16>::new(
                cfg,
                &mut pre,
                &mut bad_banks
            )
            .is_err()
        );

        // Single-signal pipeline.
        let mut pipe = DetectedCapture::<
            2,
            1,
            4,
            1,
            Checked,
            u32,
            DropNewest,
            NoCooldown,
            u32,
            i16,
            i16,
        >::new(cfg, &mut pre, &mut banks)
        .unwrap();
        assert_eq!(pipe.detector().config(), cfg);
        assert_eq!(pipe.capture().ready_banks(), 0);
        assert!(pipe.oldest().is_none());
        assert!(!pipe.release_oldest());

        for (sample, disp) in [
            (0, TriggerDisposition::None),
            (10, TriggerDisposition::None),
            (10, TriggerDisposition::Accepted),
        ] {
            let step = pipe.update(sample).unwrap();
            assert_eq!(step.capture.trigger, disp);
        }
        assert!(pipe.capture().is_capturing());
        pipe.reset_detector();
        assert!(pipe.capture().is_capturing());
        assert_eq!(
            pipe.update(20).unwrap().capture.trigger,
            TriggerDisposition::None
        );
        pipe.reset_detector();
        let cap = pipe.oldest().unwrap();
        assert_eq!(cap.frames(), &[0, 10, 10, 20]);
        assert!(pipe.release_oldest());
        assert!(pipe.oldest().is_none());

        // Multi-signal frame pipeline + transactional error rollback before capture mutation.
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        struct Frame {
            trig: i16,
            aux: u16,
        }
        let mut fpre = [Frame { trig: 0, aux: 0 }; 1];
        let mut fbanks = [[Frame { trig: 0, aux: 0 }; 2]; 1];
        let narrow_cfg = DetectionConfig::new(100_i16, 1_000_000, nz(10), nz(10), nz(10));
        let mut fpipe = DetectedCapture::<
            1,
            0,
            2,
            1,
            Checked,
            u8,
            DropNewest,
            NoCooldown,
            u16,
            i16,
            Frame,
        >::new(narrow_cfg, &mut fpre, &mut fbanks)
        .unwrap();
        for step in 0..u8::MAX {
            fpipe
                .update_frame(
                    0,
                    Frame {
                        trig: 0,
                        aux: u16::from(step),
                    },
                )
                .unwrap();
        }
        let obs_before = fpipe.capture().counters().observed_samples;
        assert_eq!(obs_before, 255);
        assert_eq!(
            fpipe.update_frame(0, Frame { trig: 0, aux: 999 }),
            Err(Error::Overflow)
        );
        assert_eq!(fpipe.capture().counters().observed_samples, obs_before);
        assert_eq!(fpipe.capture().counters().quality, Quality::Complete);

        // Resetting the detector recovers from Checked overflow without losing capture state.
        fpipe.reset_detector();
        let recovered = fpipe.update_frame(0, Frame { trig: 0, aux: 1000 }).unwrap();
        assert_eq!(recovered.detection.samples, 1);
        assert_eq!(fpipe.capture().counters().observed_samples, 256);

        // Channel projection on completed multi-signal capture.
        let mut fpre2 = [Frame { trig: 0, aux: 0 }; 1];
        let mut fbanks2 = [[Frame { trig: 0, aux: 0 }; 2]; 1];
        let mut fpipe2 = DetectedCapture::<
            1,
            0,
            2,
            1,
            Checked,
            u32,
            DropNewest,
            NoCooldown,
            u32,
            i16,
            Frame,
        >::new(
            DetectionConfig::new(5_i16, 4, nz(2), nz(1), nz(1)),
            &mut fpre2,
            &mut fbanks2,
        )
        .unwrap();
        fpipe2.update_frame(0, Frame { trig: 0, aux: 10 }).unwrap();
        fpipe2
            .update_frame(10, Frame { trig: 10, aux: 20 })
            .unwrap();
        let done = fpipe2.oldest().unwrap();
        let aux = done.channel(|f| f.aux);
        assert_eq!(aux.len(), 2);
        assert_eq!(
            (aux.sample(0), aux.sample(1), aux.sample(2)),
            (Some(10), Some(20), None)
        );
    }
}
