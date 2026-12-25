//! Counter word `C` coverage across capture components through the public API.

use core::mem::size_of;

/// Counter-word coverage for the composite capture trigger.
mod trigger {
    use krabilorean::arithmetic::NearestTiesAway;
    use krabilorean::capture::{CaptureTrigger, CaptureTriggerConfig};
    use krabilorean::metadata::{Descriptor, adaptive_ordinal_drift};
    use krabilorean::online::{
        PositiveDeviation, TransientConfig, ew_variance_descriptor, transient_descriptor,
    };
    use krabilorean::policy::{Checked, Saturating};

    type Trigger<O, C> = CaptureTrigger<2, 3, 8, PositiveDeviation, NearestTiesAway, O, C, i16>;

    /// Thresholds no signal reaches, so the trigger only counts.
    fn quiet() -> CaptureTriggerConfig<PositiveDeviation> {
        let transient = TransientConfig::new(3, 512).expect("transient");
        CaptureTriggerConfig::new(u128::MAX, u32::MAX, transient)
    }

    /// With quiet thresholds and a constant signal no event is counted, so the saturated quality
    /// comes from the sample count alone.
    #[test]
    fn a_saturated_u8_trigger_reports_it_in_quality() {
        let mut trigger = Trigger::<Saturating, u8>::new(quiet()).expect("trigger");
        let mut latest = None;
        for _ in 0..300 {
            let decision = trigger.update(0).expect("update");
            assert!(!decision.triggered);
            latest = Some(decision);
        }
        assert_eq!(trigger.snapshot().samples, u8::MAX);
        assert!(latest.expect("decided").quality.is_saturated());
    }

    #[test]
    fn the_transient_warm_up_must_fit_the_counter() {
        let reachable = TransientConfig::new(255, 512).expect("transient");
        let unreachable = TransientConfig::new(256, 512).expect("transient");
        let config = |transient| CaptureTriggerConfig::new(u128::MAX, u32::MAX, transient);
        assert!(Trigger::<Checked, u8>::new(config(reachable)).is_ok());
        assert!(Trigger::<Checked, u8>::new(config(unreachable)).is_err());
        assert!(Trigger::<Checked, u16>::new(config(unreachable)).is_ok());
    }

    /// Every component descriptor of the trigger carries its counter word, and the policy shows in
    /// the transient descriptor.
    #[test]
    fn the_descriptor_names_the_counter() {
        macro_rules! ids {
            ($counter:ty, $suffix:literal) => {
                let descriptor = Trigger::<Checked, $counter>::new(quiet())
                    .expect("trigger")
                    .descriptor();
                assert_eq!(
                    descriptor.variance.id,
                    concat!(
                        "org.krabilorean/online/ew-variance/west-i16-",
                        $suffix,
                        "-q/v1"
                    )
                );
                assert_eq!(
                    descriptor.variance,
                    ew_variance_descriptor::<i16, $counter>(2)
                );
                assert_eq!(
                    descriptor.transient.profile.id,
                    concat!(
                        "org.krabilorean/online/ew-residual-surprise/strict-i16-",
                        $suffix,
                        "-q/v1"
                    )
                );
                // The trigger's descriptor carries the configured warm-up.
                assert_eq!(descriptor.transient.profile.minimum_samples, 3);
                assert_eq!(
                    descriptor.transient.profile,
                    Descriptor {
                        minimum_samples: 3,
                        ..transient_descriptor::<i16, $counter>(2)
                    }
                );
                assert!(!descriptor.transient.saturating);
                assert_eq!(
                    descriptor.ordinal_drift.id,
                    concat!(
                        "org.krabilorean/online/recent-ordinal-drift/signed-ratio-",
                        $suffix,
                        "/v1"
                    )
                );
                assert_eq!(
                    descriptor.ordinal_drift,
                    adaptive_ordinal_drift::<$counter>(8)
                );
                assert_eq!(
                    (
                        descriptor.alpha_shift,
                        descriptor.short_ordinal_samples,
                        descriptor.long_ordinal_samples
                    ),
                    (2, 3, 8)
                );
                assert!(
                    Trigger::<Saturating, $counter>::new(quiet())
                        .expect("trigger")
                        .descriptor()
                        .transient
                        .saturating
                );
            };
        }
        ids!(u8, "u8");
        ids!(u16, "u16");
        ids!(u32, "u32");
        ids!(u64, "u64");
    }
}

/// The variance, crossing and run activity detector. Its exact moments hold every count but
/// `u64`.
mod detector {
    use super::size_of;
    use core::num::NonZeroU32;
    use krabilorean::capture::{ActivityDetector, DetectionConfig};
    use krabilorean::policy::{Checked, CounterWord, Saturating};
    use krabilorean::{Error, Quality};

    /// A variance threshold no `i16` signal exceeds, so the detector only counts.
    fn quiet() -> DetectionConfig<i16> {
        DetectionConfig::new(
            0,
            u64::MAX,
            NonZeroU32::MIN,
            NonZeroU32::MIN,
            NonZeroU32::MIN,
        )
    }

    #[test]
    fn configured_minima_must_be_reachable() {
        let config = |samples, crossings, run| {
            DetectionConfig::new(
                0,
                4,
                NonZeroU32::new(samples).unwrap(),
                NonZeroU32::new(crossings).unwrap(),
                NonZeroU32::new(run).unwrap(),
            )
        };
        assert!(ActivityDetector::<Checked, u8, i16>::new(config(255, 255, 255)).is_ok());
        for unreachable in [config(256, 1, 1), config(1, 256, 1), config(1, 1, 256)] {
            assert_eq!(
                ActivityDetector::<Checked, u8, i16>::new(unreachable).err(),
                Some(Error::InvalidConfiguration)
            );
            assert!(ActivityDetector::<Checked, u16, i16>::new(unreachable).is_ok());
        }
        assert_eq!(
            ActivityDetector::<Checked, u16, i16>::new(config(65_536, 1, 1)).err(),
            Some(Error::InvalidConfiguration)
        );
        let largest = config(u32::MAX, u32::MAX, u32::MAX);
        assert!(ActivityDetector::<Checked, u32, i16>::new(largest).is_ok());
    }

    #[test]
    fn a_saturated_u8_detector_never_triggers() {
        // Thresholds a saturated episode would otherwise meet.
        let config = DetectionConfig::new(0, 0, NonZeroU32::MIN, NonZeroU32::MIN, NonZeroU32::MIN);
        let mut detector = ActivityDetector::<Saturating, u8, i16>::new(config).expect("detector");
        // A constant signal has zero variance, so nothing triggers and the episode keeps counting.
        let mut latest = None;
        for _ in 0..300 {
            latest = Some(detector.update(5).expect("update"));
        }
        let snapshot = latest.expect("updated");
        assert_eq!(snapshot.samples, u8::MAX);
        assert_eq!(snapshot.quality, Quality::Saturated);
        // A varying sample still cannot trigger: saturated moments refuse to form a variance.
        let snapshot = detector.update(-5).expect("update");
        assert_eq!(snapshot.population_variance, None);
        assert_eq!(snapshot.quality, Quality::Saturated);
        assert!(!snapshot.triggered);
    }

    /// The counter word changes the counts' storage, never a decision.
    #[test]
    fn narrow_and_wide_counters_detect_alike() {
        fn snapshots<C: CounterWord>() -> Vec<(bool, u64, u64, u64)> {
            let config = DetectionConfig::new(
                5,
                4,
                const { NonZeroU32::new(4).unwrap() },
                const { NonZeroU32::new(2).unwrap() },
                const { NonZeroU32::new(3).unwrap() },
            );
            let mut detector = ActivityDetector::<Checked, C, i16>::new(config).expect("detector");
            [0, 0, 40, -40, 40, 40, 40, 0, 1, 2, 40, -40]
                .into_iter()
                .map(|sample| {
                    let snapshot = detector.update(sample).expect("update");
                    (
                        snapshot.triggered,
                        snapshot.samples.to_u64(),
                        snapshot.crossings.to_u64(),
                        snapshot.longest_run.to_u64(),
                    )
                })
                .collect()
        }
        let narrow = snapshots::<u8>();
        assert!(narrow.iter().any(|(triggered, ..)| *triggered));
        assert_eq!(narrow, snapshots::<u16>());
        assert_eq!(narrow, snapshots::<u32>());
    }

    #[test]
    fn the_descriptor_names_the_counter() {
        macro_rules! id {
            ($counter:ty, $suffix:literal) => {
                assert_eq!(
                    ActivityDetector::<Checked, $counter, i16>::new(quiet())
                        .expect("detector")
                        .descriptor()
                        .profile
                        .id,
                    concat!(
                        "org.krabilorean/online/activity-detector/variance-crossing-run-i16-",
                        $suffix,
                        "/v1"
                    )
                );
            };
        }
        id!(u8, "u8");
        id!(u16, "u16");
        id!(u32, "u32");
    }

    #[test]
    fn narrower_counters_take_less_state() {
        let bytes = [
            size_of::<ActivityDetector<Checked, u8, i16>>(),
            size_of::<ActivityDetector<Checked, u16, i16>>(),
            size_of::<ActivityDetector<Checked, u32, i16>>(),
        ];
        assert!(bytes[0] < bytes[1] && bytes[1] < bytes[2], "{bytes:?}");
    }
}

/// The capture engine's and the time gate's operational counters. Both always saturate: a full
/// counter keeps its value and marks the counters' quality, and the capture or gate decision
/// itself never changes.
mod operational {
    use super::size_of;
    use krabilorean::Quality;
    use krabilorean::capture::{
        CaptureUpdate, DropNewest, FixedCooldown, GateDecision, NoCooldown, OwnedCaptureEngine,
        TimeGate, TimeGateConfig,
    };
    use krabilorean::policy::CounterWord;

    type Engine<C> = OwnedCaptureEngine<2, 1, 4, 2, DropNewest, FixedCooldown<3>, C, i16>;

    /// A trigger every seventh sample, so banks fill, cooldowns run and triggers drop.
    fn drive<C: CounterWord>(samples: usize) -> (Vec<CaptureUpdate>, Engine<C>) {
        let mut engine = Engine::<C>::new(0);
        let updates = (0..samples)
            .map(|step| engine.update(step as i16, step % 7 == 3))
            .collect();
        (updates, engine)
    }

    #[test]
    fn a_u8_engine_saturates_visibly_and_captures_alike() {
        let (narrow, engine) = drive::<u8>(300);
        let (wide, wide_engine) = drive::<u64>(300);
        assert_eq!(narrow, wide);
        assert_eq!(drive::<u16>(300).0, wide);
        assert_eq!(drive::<u32>(300).0, wide);
        let counters = engine.counters();
        assert_eq!(counters.observed_samples, u8::MAX);
        assert_eq!(counters.quality, Quality::Saturated);
        let wide = wide_engine.counters();
        assert_eq!(wide.observed_samples, 300);
        assert_eq!(wide.quality, Quality::Complete);
        assert_eq!(u64::from(counters.triggers), wide.triggers);
    }

    #[test]
    fn a_u8_engine_is_complete_up_to_its_limit() {
        let (_, engine) = drive::<u8>(255);
        let counters = engine.counters();
        assert_eq!(counters.observed_samples, 255);
        assert_eq!(counters.quality, Quality::Complete);
    }

    #[test]
    fn a_u8_gate_saturates_visibly_and_decides_alike() {
        fn grants<C: CounterWord>() -> (Vec<GateDecision>, TimeGate<C>) {
            let mut gate = TimeGate::<C>::new(TimeGateConfig::new(1).expect("interval"));
            let decisions = (0..300_u32)
                .map(|now| gate.try_spend(now).expect("in order"))
                .collect();
            (decisions, gate)
        }
        let (narrow, gate) = grants::<u8>();
        let (wide, wide_gate) = grants::<u32>();
        assert_eq!(narrow, wide);
        assert_eq!(grants::<u16>().0, wide);
        assert_eq!(grants::<u64>().0, wide);
        assert_eq!(gate.counters().granted, u8::MAX);
        assert_eq!(gate.counters().quality, Quality::Saturated);
        assert_eq!(wide_gate.counters().granted, 300);
        assert_eq!(wide_gate.counters().quality, Quality::Complete);
    }

    #[test]
    fn narrower_counters_take_less_state() {
        type Small<C> = OwnedCaptureEngine<0, 0, 1, 1, DropNewest, NoCooldown, C, i16>;
        let engine = [
            size_of::<Small<u8>>(),
            size_of::<Small<u16>>(),
            size_of::<Small<u32>>(),
            size_of::<Small<u64>>(),
        ];
        assert!(
            engine[0] < engine[1] && engine[1] < engine[2] && engine[2] < engine[3],
            "{engine:?}"
        );
        let gate = [
            size_of::<TimeGate<u8>>(),
            size_of::<TimeGate<u16>>(),
            size_of::<TimeGate<u32>>(),
            size_of::<TimeGate<u64>>(),
        ];
        assert!(
            gate[0] < gate[1] && gate[1] < gate[2] && gate[2] < gate[3],
            "{gate:?}"
        );
    }
}
