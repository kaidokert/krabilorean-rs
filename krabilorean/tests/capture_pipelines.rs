//! Event capture from trigger to bank, checked against independent queue and time models.

mod common;

mod engine {
    use super::common::lcg::lcg32;

    use core::num::NonZeroU32;
    use std::collections::VecDeque;
    use std::sync::Mutex;

    use krabilorean::Quality;
    use krabilorean::capture::{
        ActivityDetector, CaptureCounters, CaptureEngine, CaptureUpdate, CooldownPolicy,
        DetectedCapture, DetectionConfig, DropNewest, FixedCooldown, NoCooldown, NotCounted,
        OverloadKind, OverloadPolicy, OwnedCaptureEngine, ReplaceOldest, TriggerDisposition,
        capture_capacities_are_valid,
    };
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::metadata::History;
    use krabilorean::policy::Checked;
    use krabilorean::view::SampleView;
    use krabilorean::windowed::shape::ShapeBuilder;
    use krabilorean::windowed::{BasicProfile, Workspace};

    fn collect<V: SampleView<i16> + ?Sized>(view: &V) -> Vec<i16> {
        (0..view.len())
            .map(|index| view.sample(index).expect("valid test view"))
            .collect()
    }

    #[test]
    fn capacities_encode_pre_trigger_post_and_bank_count() {
        assert!(capture_capacities_are_valid::<3, 2, 6, 2>());
        assert!(capture_capacities_are_valid::<0, 0, 1, 1>());
        assert!(!capture_capacities_are_valid::<3, 2, 5, 2>());
        assert!(!capture_capacities_are_valid::<3, 2, 6, 0>());
        assert!(!capture_capacities_are_valid::<0, 0, 0, 1>());
        // Overflowing usize in the relation is a rejected configuration, not a wrapped acceptance.
        assert!(!capture_capacities_are_valid::<{ usize::MAX }, 1, 1, 1>());
        assert!(!capture_capacities_are_valid::<1, { usize::MAX }, 1, 1>());
    }

    #[test]
    fn descriptors_and_requirements_expose_every_normative_parameter() {
        let config = DetectionConfig::new(
            5,
            4,
            const { NonZeroU32::new(4).unwrap() },
            const { NonZeroU32::new(2).unwrap() },
            const { NonZeroU32::new(3).unwrap() },
        );
        let detector = ActivityDetector::<Checked, u32, i16>::new(config).expect("detector");
        let detector_descriptor = detector.descriptor();
        assert_eq!(
            detector_descriptor.profile.history,
            History::DetectionEpisode
        );
        assert_eq!(detector_descriptor.config.activity_threshold(), 5);
        assert_eq!(detector_descriptor.config.variance_threshold(), 4);
        assert_eq!(detector_descriptor.config.minimum_samples().get(), 4);
        assert_eq!(detector_descriptor.config.minimum_crossings().get(), 2);
        assert_eq!(detector_descriptor.config.minimum_run().get(), 3);

        let mut pre = [0_i16; 3];
        let mut banks = [[0_i16; 6]; 2];
        let engine = CaptureEngine::<3, 2, 6, 2, ReplaceOldest, FixedCooldown<7>, u64, i16>::new(
            &mut pre, &mut banks,
        );
        let descriptor = engine.descriptor();
        assert_eq!(descriptor.pre_samples, 3);
        assert_eq!(descriptor.post_samples, 2);
        assert_eq!(descriptor.capture_samples, 6);
        assert_eq!(descriptor.banks, 2);
        assert_eq!(descriptor.overload, OverloadKind::ReplaceOldest);
        assert_eq!(descriptor.cooldown_samples, 7);
        let requirements = engine.requirements();
        assert_eq!(requirements.pretrigger_bytes, 6);
        assert_eq!(requirements.bank_bytes, 24);
        assert_eq!(requirements.engine_bytes, core::mem::size_of_val(&engine));
        assert_eq!(requirements.maximum_trigger_sample_writes, 4);
        assert_eq!(requirements.maximum_bank_scan, 2);
    }

    #[test]
    fn ring_wraparound_preserves_exact_chronological_order() {
        let mut pre = [0_i16; 3];
        let mut banks = [[0_i16; 6]; 2];
        let mut capture = CaptureEngine::<3, 2, 6, 2, DropNewest, NoCooldown, u64, i16>::new(
            &mut pre, &mut banks,
        );

        for sample in [1, 2, 3, 4] {
            capture.update(sample, false);
        }
        assert_eq!(
            capture.update(5, true).trigger,
            TriggerDisposition::Accepted
        );
        capture.update(6, false);
        let completed = capture.update(7, false);
        assert!(completed.completed_bank.is_some());

        let ready = capture.oldest().expect("completed capture");
        assert_eq!(collect(&ready), vec![2, 3, 4, 5, 6, 7]);
        assert_eq!(ready.pre_samples(), 3);
        assert_eq!(ready.trigger_frame().copied(), Some(5));
        assert_eq!(ready.post_samples(), 2);
        assert_eq!(collect(&ready.pre_trigger()), vec![2, 3, 4]);
        assert_eq!(collect(&ready.post_trigger()), vec![6, 7]);
    }

    #[test]
    fn early_trigger_and_zero_history_have_short_but_valid_views() {
        let mut pre = [0_i16; 3];
        let mut banks = [[0_i16; 6]; 1];
        let mut capture = CaptureEngine::<3, 2, 6, 1, DropNewest, NoCooldown, u64, i16>::new(
            &mut pre, &mut banks,
        );
        capture.update(8, true);
        capture.update(9, false);
        capture.update(10, false);
        let ready = capture.oldest().expect("completed capture");
        assert_eq!(collect(&ready), vec![8, 9, 10]);
        assert_eq!(ready.pre_samples(), 0);
        assert_eq!(ready.trigger_frame().copied(), Some(8));

        let mut no_pre = [];
        let mut single = [[0_i16; 1]; 1];
        let mut immediate = CaptureEngine::<0, 0, 1, 1, DropNewest, NoCooldown, u64, i16>::new(
            &mut no_pre,
            &mut single,
        );
        let update = immediate.update(-4, true);
        assert!(update.completed_bank.is_some());
        assert_eq!(collect(&immediate.oldest().expect("ready")), vec![-4]);
    }

    #[test]
    fn active_and_cooldown_suppression_are_accounted_exactly() {
        let mut pre = [0_i16; 2];
        let mut banks = [[0_i16; 5]; 2];
        let mut capture = CaptureEngine::<2, 2, 5, 2, DropNewest, FixedCooldown<2>, u64, i16>::new(
            &mut pre, &mut banks,
        );
        capture.update(1, false);
        capture.update(2, false);
        assert_eq!(
            capture.update(3, true).trigger,
            TriggerDisposition::Accepted
        );
        assert_eq!(
            capture.update(4, true).trigger,
            TriggerDisposition::SuppressedActive
        );
        assert!(capture.update(5, false).completed_bank.is_some());
        assert_eq!(capture.cooldown_remaining(), 2);
        assert_eq!(
            capture.update(6, true).trigger,
            TriggerDisposition::SuppressedCooldown
        );
        assert_eq!(
            capture.update(7, true).trigger,
            TriggerDisposition::SuppressedCooldown
        );
        assert_eq!(capture.cooldown_remaining(), 0);
        assert_eq!(
            capture.update(8, true).trigger,
            TriggerDisposition::Accepted
        );

        let counters = capture.counters();
        assert_eq!(counters.observed_samples, 8);
        assert_eq!(counters.triggers, 5);
        assert_eq!(counters.accepted, 2);
        assert_eq!(counters.completed, 1);
        assert_eq!(counters.suppressed_active, 1);
        assert_eq!(counters.suppressed_cooldown, 2);
        assert_eq!(counters.dropped_no_bank, 0);
    }

    #[test]
    fn drop_newest_preserves_the_ready_bank() {
        let mut pre = [0_i16; 1];
        let mut banks = [[0_i16; 2]; 1];
        let mut capture = CaptureEngine::<1, 0, 2, 1, DropNewest, NoCooldown, u64, i16>::new(
            &mut pre, &mut banks,
        );
        capture.update(1, false);
        capture.update(2, true);
        capture.update(3, false);
        assert_eq!(
            capture.update(4, true).trigger,
            TriggerDisposition::DroppedNoBank
        );
        assert_eq!(
            collect(&capture.oldest().expect("original retained")),
            vec![1, 2]
        );
        assert_eq!(capture.counters().dropped_no_bank, 1);
        assert_eq!(capture.counters().replaced_ready, NotCounted);
    }

    #[test]
    fn replace_oldest_retains_fifo_order_for_surviving_banks() {
        let mut pre = [0_i16; 1];
        let mut banks = [[0_i16; 2]; 2];
        let mut capture = CaptureEngine::<1, 0, 2, 2, ReplaceOldest, NoCooldown, u64, i16>::new(
            &mut pre, &mut banks,
        );
        for (sample, trigger) in [
            (1, false),
            (2, true),
            (3, false),
            (4, true),
            (5, false),
            (6, true),
        ] {
            capture.update(sample, trigger);
        }
        assert_eq!(capture.ready_banks(), 2);
        assert_eq!(capture.counters().replaced_ready, 1);
        assert_eq!(capture.counters().dropped_no_bank, NotCounted);
        assert_eq!(
            collect(&capture.oldest().expect("second survives")),
            vec![3, 4]
        );
        assert!(capture.release_oldest());
        assert_eq!(
            collect(&capture.oldest().expect("replacement follows")),
            vec![5, 6]
        );
        assert!(capture.release_oldest());
        assert!(!capture.release_oldest());
        assert_eq!(capture.counters().released, 2);
    }

    #[test]
    fn detector_uses_exact_variance_crossings_and_current_run_then_resets() {
        let config = DetectionConfig::new(
            5,
            4,
            const { NonZeroU32::new(3).unwrap() },
            NonZeroU32::MIN,
            const { NonZeroU32::new(2).unwrap() },
        );
        let mut detector = ActivityDetector::<Checked, u32, i16>::new(config).expect("detector");
        assert!(!detector.update(0).expect("representable").triggered);
        assert!(!detector.update(0).expect("representable").triggered);
        let event = detector.update(10).expect("representable");
        assert!(event.triggered);
        assert_eq!(event.samples, 3);
        assert_eq!(event.crossings, 1);
        assert_eq!(event.current_run, 1);
        let variance = event.population_variance.expect("complete exact variance");
        assert_eq!(variance.numerator, 200);
        assert_eq!(variance.denominator.get(), 9);

        let after_reset = detector.update(1).expect("representable");
        assert_eq!(after_reset.samples, 1);
        assert!(!after_reset.triggered);
    }

    #[test]
    fn detected_capture_feeds_existing_window_profiles_without_copying() {
        let config = DetectionConfig::new(
            5,
            4,
            const { NonZeroU32::new(4).unwrap() },
            NonZeroU32::MIN,
            const { NonZeroU32::new(2).unwrap() },
        );
        let mut pre = [0_i16; 3];
        let mut banks = [[0_i16; 6]; 2];
        let mut pipeline = DetectedCapture::<
            3,
            2,
            6,
            2,
            Checked,
            u32,
            DropNewest,
            NoCooldown,
            u64,
            i16,
            i16,
        >::new(config, &mut pre, &mut banks)
        .expect("valid pipeline");
        let mut trigger_count = 0;
        for sample in [0, 0, 0, 10, 10, 0] {
            let update = pipeline.update(sample).expect("representable");
            trigger_count += usize::from(update.detection.triggered);
        }
        assert_eq!(trigger_count, 1);
        let capture = pipeline.oldest().expect("completed event");
        assert_eq!(collect(&capture), vec![0, 0, 0, 10, 10, 0]);
        assert_eq!(capture.trigger_frame().copied(), Some(10));

        let bounds = HistogramBounds::new(0, 10).expect("valid bounds");
        let basic = BasicProfile::<6, 5, 6, u8, i16>::new(bounds);
        let mut workspace = Workspace::<6, 5, 6, u8, i16>::new();
        let window = basic
            .evaluate(&capture, &mut workspace)
            .expect("capture is a stable view");
        assert_eq!(window.summary.samples, 6);
        assert_eq!(window.summary.sum, 20);
        assert_eq!(window.summary.maximum, 10);

        let shape = ShapeBuilder::<6, i16>::new()
            .run_lengths()
            .difference_threshold(5)
            .expect("valid threshold")
            .build();
        let shape_result = shape.evaluate(&capture).expect("stable view");
        assert_eq!(shape_result.run_lengths.longest_above_mean, 2);
        assert_eq!(shape_result.difference_threshold.exceeding, 2);
        assert!(pipeline.release_oldest());
    }

    #[derive(Debug)]
    struct ActiveModel {
        capture: Vec<i16>,
        remaining: usize,
        trigger_index: usize,
        bank: usize,
    }

    /// Independently stored queue model: plain vectors, with no rings or bank metadata. Its control
    /// flow follows the documented contract, so the hard-coded scenario tests above remain the
    /// separate anchor for that contract.
    #[derive(Debug)]
    struct Model {
        pre_capacity: usize,
        post: usize,
        banks: usize,
        cooldown_samples: u32,
        replace_oldest: bool,
        pre: VecDeque<i16>,
        active: Option<ActiveModel>,
        ready: VecDeque<(Vec<i16>, usize, usize)>,
        cooldown: u32,
        observed: u64,
        triggers: u64,
        accepted: u64,
        completed: u64,
        suppressed_active: u64,
        suppressed_cooldown: u64,
        dropped: u64,
        replaced: u64,
        released: u64,
    }

    impl Model {
        fn new(
            pre_capacity: usize,
            post: usize,
            banks: usize,
            cooldown_samples: u32,
            replace_oldest: bool,
        ) -> Self {
            Self {
                pre_capacity,
                post,
                banks,
                cooldown_samples,
                replace_oldest,
                pre: VecDeque::new(),
                active: None,
                ready: VecDeque::new(),
                cooldown: 0,
                observed: 0,
                triggers: 0,
                accepted: 0,
                completed: 0,
                suppressed_active: 0,
                suppressed_cooldown: 0,
                dropped: 0,
                replaced: 0,
                released: 0,
            }
        }

        fn finish(
            &mut self,
            capture: Vec<i16>,
            trigger_index: usize,
            bank: usize,
        ) -> Option<usize> {
            self.ready.push_back((capture, trigger_index, bank));
            self.completed += 1;
            self.cooldown = self.cooldown_samples;
            Some(bank)
        }

        /// The lowest-numbered bank no retained capture occupies.
        fn free_bank(&self) -> usize {
            (0..self.banks)
                .find(|bank| !self.ready.iter().any(|entry| entry.2 == *bank))
                .expect("the caller checked that a bank is free")
        }

        /// Applies one sample and predicts the engine's complete return value.
        fn update(&mut self, sample: i16, trigger: bool) -> CaptureUpdate {
            self.observed += 1;
            if trigger {
                self.triggers += 1;
            }
            let cooldown_at_start = self.cooldown;
            let mut disposition = TriggerDisposition::None;
            let mut completed_bank = None;
            if let Some(mut active) = self.active.take() {
                active.capture.push(sample);
                if trigger {
                    self.suppressed_active += 1;
                    disposition = TriggerDisposition::SuppressedActive;
                }
                if active.remaining == 1 {
                    completed_bank = self.finish(active.capture, active.trigger_index, active.bank);
                } else {
                    active.remaining -= 1;
                    self.active = Some(active);
                }
            } else if trigger && cooldown_at_start > 0 {
                self.suppressed_cooldown += 1;
                disposition = TriggerDisposition::SuppressedCooldown;
            } else if trigger && self.ready.len() >= self.banks && !self.replace_oldest {
                self.dropped += 1;
                disposition = TriggerDisposition::DroppedNoBank;
            } else if trigger {
                let bank = if self.ready.len() >= self.banks {
                    self.replaced += 1;
                    disposition = TriggerDisposition::ReplacedOldest;
                    self.ready.pop_front().expect("every bank is ready").2
                } else {
                    disposition = TriggerDisposition::Accepted;
                    self.free_bank()
                };
                let mut capture: Vec<i16> = self.pre.iter().copied().collect();
                let trigger_index = capture.len();
                capture.push(sample);
                self.accepted += 1;
                if self.post == 0 {
                    completed_bank = self.finish(capture, trigger_index, bank);
                } else {
                    self.active = Some(ActiveModel {
                        capture,
                        remaining: self.post,
                        trigger_index,
                        bank,
                    });
                }
            }
            if cooldown_at_start > 0 {
                self.cooldown = cooldown_at_start - 1;
            }
            self.pre.push_back(sample);
            while self.pre.len() > self.pre_capacity {
                self.pre.pop_front();
            }
            CaptureUpdate {
                trigger: disposition,
                completed_bank,
                ready_banks: self.ready.len(),
                capturing: self.active.is_some(),
                cooldown_remaining: self.cooldown,
            }
        }

        fn release(&mut self) -> bool {
            if self.ready.pop_front().is_some() {
                self.released += 1;
                true
            } else {
                false
            }
        }
    }

    /// A policy-selected counter read as a count; a counter the policy omits reads as zero.
    trait Count {
        fn count(self) -> u64;
    }

    impl Count for u64 {
        fn count(self) -> u64 {
            self
        }
    }

    impl Count for NotCounted {
        fn count(self) -> u64 {
            0
        }
    }

    /// The operations the model comparison needs from either storage form.
    trait Form {
        fn step(&mut self, sample: i16, trigger: bool) -> CaptureUpdate;
        fn release(&mut self) -> bool;
        fn ready(&self) -> usize;
        fn cooldown(&self) -> u32;
        fn capturing(&self) -> bool;
        type Overload: OverloadPolicy;
        type Cooldown: CooldownPolicy;
        fn counters(&self) -> CaptureCounters<u64, Self::Overload, Self::Cooldown>;
        fn ready_view(&self) -> Option<(Vec<i16>, usize, usize)>;
    }

    macro_rules! impl_form {
    ($engine:ident $(, $lifetime:lifetime)?) => {
        impl<
            $($lifetime,)?
            const PRE: usize,
            const POST: usize,
            const CAPTURE: usize,
            const BANKS: usize,
            O: OverloadPolicy,
            D: CooldownPolicy,
        > Form for $engine<$($lifetime,)? PRE, POST, CAPTURE, BANKS, O, D, u64, i16>
        {
            fn step(&mut self, sample: i16, trigger: bool) -> CaptureUpdate {
                self.update(sample, trigger)
            }
            fn release(&mut self) -> bool {
                self.release_oldest()
            }
            fn ready(&self) -> usize {
                self.ready_banks()
            }
            fn cooldown(&self) -> u32 {
                self.cooldown_remaining()
            }
            fn capturing(&self) -> bool {
                self.is_capturing()
            }
            type Overload = O;
            type Cooldown = D;
            fn counters(&self) -> CaptureCounters<u64, O, D> {
                $engine::counters(self)
            }
            fn ready_view(&self) -> Option<(Vec<i16>, usize, usize)> {
                self.oldest()
                    .map(|view| (collect(&view), view.pre_samples(), view.bank_index()))
            }
        }
    };
}

    impl_form!(CaptureEngine, 'a);

    impl_form!(OwnedCaptureEngine);

    /// Runs both storage forms and the model in lockstep, comparing after every operation.
    fn assert_forms_match_model<B: Form, W: Form<Overload = B::Overload, Cooldown = B::Cooldown>>(
        borrowed: &mut B,
        owned: &mut W,
        mut model: Model,
        trigger_mask: u32,
        steps: usize,
    ) -> Model
    where
        <B::Overload as OverloadPolicy>::Replaced<u64>: Count,
        <B::Overload as OverloadPolicy>::Dropped<u64>: Count,
        <B::Cooldown as CooldownPolicy>::Suppressed<u64>: Count,
    {
        let mut state = 0x1234_5678_u32;
        for step in 0..steps {
            state = lcg32(state);
            // A linear congruential generator's low bits have very short periods, so triggers
            // come from the high bits. Low-bit triggers would repeat exactly every 2^n steps
            // and could never land inside a post-trigger interval.
            let sample = (state >> 8) as i16;
            let trigger = (state >> 24) & trigger_mask == 0;
            let borrowed_update = borrowed.step(sample, trigger);
            let owned_update = owned.step(sample, trigger);
            let expected_update = model.update(sample, trigger);
            assert_eq!(borrowed_update, expected_update, "step={step}");
            assert_eq!(owned_update, expected_update, "step={step}");

            if step % 11 == 7 {
                let released = model.release();
                assert_eq!(borrowed.release(), released, "step={step}");
                assert_eq!(owned.release(), released, "step={step}");
            }

            let counters = borrowed.counters();
            assert_eq!(counters, owned.counters(), "step={step}");
            assert_eq!(counters.quality, Quality::Complete, "step={step}");
            assert_eq!(counters.observed_samples, model.observed, "step={step}");
            assert_eq!(counters.triggers, model.triggers, "step={step}");
            assert_eq!(counters.accepted, model.accepted, "step={step}");
            assert_eq!(counters.completed, model.completed, "step={step}");
            assert_eq!(
                counters.suppressed_active, model.suppressed_active,
                "step={step}"
            );
            assert_eq!(
                counters.suppressed_cooldown.count(),
                model.suppressed_cooldown,
                "step={step}"
            );
            assert_eq!(
                counters.dropped_no_bank.count(),
                model.dropped,
                "step={step}"
            );
            assert_eq!(
                counters.replaced_ready.count(),
                model.replaced,
                "step={step}"
            );
            assert_eq!(counters.released, model.released, "step={step}");
            assert_eq!(borrowed.ready(), model.ready.len(), "step={step}");
            assert_eq!(owned.ready(), model.ready.len(), "step={step}");
            assert_eq!(borrowed.cooldown(), model.cooldown, "step={step}");
            assert_eq!(owned.cooldown(), model.cooldown, "step={step}");
            assert_eq!(borrowed.capturing(), model.active.is_some(), "step={step}");
            assert_eq!(owned.capturing(), model.active.is_some(), "step={step}");
            let expected = model.ready.front().cloned();
            assert_eq!(borrowed.ready_view(), expected, "step={step}");
            assert_eq!(owned.ready_view(), expected, "step={step}");
        }
        model
    }

    #[test]
    fn deterministic_state_machine_matches_independent_queue_model() {
        let mut pre = [0_i16; 3];
        let mut banks = [[0_i16; 6]; 2];
        let mut borrowed = CaptureEngine::<3, 2, 6, 2, DropNewest, FixedCooldown<2>, u64, i16>::new(
            &mut pre, &mut banks,
        );
        let mut owned =
            OwnedCaptureEngine::<3, 2, 6, 2, DropNewest, FixedCooldown<2>, u64, i16>::new(0);
        let model = assert_forms_match_model(
            &mut borrowed,
            &mut owned,
            Model::new(3, 2, 2, 2, false),
            0x0f,
            2_000,
        );
        // The comparison is only meaningful if the run reached each path it claims to cover.
        assert!(model.accepted > 0 && model.completed > 0 && model.released > 0);
        assert!(model.suppressed_active > 0 && model.suppressed_cooldown > 0);
    }

    #[test]
    fn overload_paths_match_the_model_in_both_forms() {
        // Frequent triggers and rare releases keep every bank occupied.
        let mut pre = [0_i16; 3];
        let mut banks = [[0_i16; 6]; 2];
        let mut borrowed = CaptureEngine::<3, 2, 6, 2, DropNewest, NoCooldown, u64, i16>::new(
            &mut pre, &mut banks,
        );
        let mut owned = OwnedCaptureEngine::<3, 2, 6, 2, DropNewest, NoCooldown, u64, i16>::new(0);
        let model = assert_forms_match_model(
            &mut borrowed,
            &mut owned,
            Model::new(3, 2, 2, 0, false),
            0x01,
            2_000,
        );
        assert!(model.dropped > 0, "DropNewest overload was never reached");
        assert_eq!(model.replaced, 0);

        let mut pre = [0_i16; 3];
        let mut banks = [[0_i16; 6]; 2];
        let mut borrowed = CaptureEngine::<3, 2, 6, 2, ReplaceOldest, NoCooldown, u64, i16>::new(
            &mut pre, &mut banks,
        );
        let mut owned =
            OwnedCaptureEngine::<3, 2, 6, 2, ReplaceOldest, NoCooldown, u64, i16>::new(0);
        let model = assert_forms_match_model(
            &mut borrowed,
            &mut owned,
            Model::new(3, 2, 2, 0, true),
            0x01,
            2_000,
        );
        assert!(
            model.replaced > 0,
            "ReplaceOldest overload was never reached"
        );
        assert_eq!(model.dropped, 0);
    }

    #[test]
    fn uneven_dimensions_and_zero_sided_captures_match_the_model() {
        let mut pre = [0_i16; 15];
        let mut banks = [[0_i16; 32]; 2];
        let mut borrowed =
            CaptureEngine::<15, 16, 32, 2, DropNewest, FixedCooldown<32>, u64, i16>::new(
                &mut pre, &mut banks,
            );
        let mut owned =
            OwnedCaptureEngine::<15, 16, 32, 2, DropNewest, FixedCooldown<32>, u64, i16>::new(0);
        let model = assert_forms_match_model(
            &mut borrowed,
            &mut owned,
            Model::new(15, 16, 2, 32, false),
            0x07,
            5_000,
        );
        assert!(
            model.completed > 2 && model.suppressed_cooldown > 0 && model.suppressed_active > 0
        );

        let mut no_pre = [];
        let mut single = [[0_i16; 1]; 1];
        let mut borrowed = CaptureEngine::<0, 0, 1, 1, DropNewest, NoCooldown, u64, i16>::new(
            &mut no_pre,
            &mut single,
        );
        let mut owned = OwnedCaptureEngine::<0, 0, 1, 1, DropNewest, NoCooldown, u64, i16>::new(0);
        let model = assert_forms_match_model(
            &mut borrowed,
            &mut owned,
            Model::new(0, 0, 1, 0, false),
            0x03,
            1_000,
        );
        assert!(model.completed > 0 && model.dropped > 0);
    }

    type StaticEngine = OwnedCaptureEngine<15, 16, 32, 2, DropNewest, FixedCooldown<32>, u64, i16>;

    const CONST_ENGINE: StaticEngine = StaticEngine::new(0);

    static STATIC_ENGINE: Mutex<StaticEngine> = Mutex::new(StaticEngine::new(0));

    #[test]
    fn const_static_and_runtime_construction_are_identical() {
        let runtime = StaticEngine::new(0);
        assert_eq!(CONST_ENGINE, runtime);
        let mut guard = STATIC_ENGINE.lock().expect("unpoisoned");
        assert_eq!(*guard, runtime);

        // The same updates keep static and runtime state identical, including hidden fields.
        let mut runtime = runtime;
        for (sample, trigger) in [(1, false), (2, true), (3, true), (4, false)] {
            assert_eq!(
                guard.update(sample, trigger),
                runtime.update(sample, trigger)
            );
        }
        assert_eq!(*guard, runtime);
    }

    #[test]
    fn failed_releases_preserve_owned_state_and_a_dropped_trigger_preserves_the_capture() {
        let mut engine = OwnedCaptureEngine::<1, 0, 2, 1, DropNewest, NoCooldown, u64, i16>::new(0);
        let before = engine.clone();
        assert!(!engine.release_oldest());
        assert_eq!(engine, before, "failed release on a fresh engine");

        engine.update(1, false);
        engine.update(2, true);
        let retained = collect(&engine.oldest().expect("ready"));
        let counters = engine.counters();

        // A rejected trigger keeps the ready bank's samples and accepted-capture accounting.
        assert_eq!(
            engine.update(3, true).trigger,
            TriggerDisposition::DroppedNoBank
        );
        assert_eq!(collect(&engine.oldest().expect("ready")), retained);
        assert_eq!(engine.counters().accepted, counters.accepted);
        assert_eq!(engine.counters().dropped_no_bank, 1);

        assert!(engine.release_oldest());
        let released = engine.clone();
        assert!(!engine.release_oldest());
        assert_eq!(engine, released, "failed release after draining");
    }

    #[test]
    fn owned_form_reports_its_descriptor_and_inline_layout() {
        let mut pre = [0_i16; 15];
        let mut banks = [[0_i16; 32]; 2];
        let borrowed = CaptureEngine::<15, 16, 32, 2, DropNewest, FixedCooldown<32>, u64, i16>::new(
            &mut pre, &mut banks,
        );
        let owned = StaticEngine::new(0);

        // Storage ownership is not part of the semantic identity.
        assert_eq!(owned.descriptor(), borrowed.descriptor());
        assert_eq!(owned.descriptor().overload, OverloadKind::DropNewest);
        assert_eq!(owned.descriptor().cooldown_samples, 32);

        let owned_needs = owned.requirements();
        let borrowed_needs = borrowed.requirements();
        assert_eq!(owned_needs.pretrigger_bytes, 30);
        assert_eq!(owned_needs.bank_bytes, 128);
        assert_eq!(
            owned_needs.pretrigger_bytes,
            borrowed_needs.pretrigger_bytes
        );
        assert_eq!(owned_needs.bank_bytes, borrowed_needs.bank_bytes);
        assert_eq!(owned_needs.maximum_trigger_sample_writes, 16);
        assert_eq!(owned_needs.maximum_bank_scan, 2);
        assert_eq!(
            owned_needs.completed_view_bytes,
            borrowed_needs.completed_view_bytes
        );

        assert_eq!(owned_needs.instance_bytes, core::mem::size_of_val(&owned));
        assert_eq!(
            borrowed_needs.instance_bytes,
            core::mem::size_of_val(&borrowed)
        );
        assert_eq!(borrowed_needs.engine_bytes, borrowed_needs.instance_bytes);
        // The owned value holds both sample arrays; the borrowed one holds two references to them.
        assert!(
            owned_needs.instance_bytes
                >= owned_needs.engine_bytes + owned_needs.pretrigger_bytes + owned_needs.bank_bytes
        );
        assert_eq!(
            borrowed_needs.engine_bytes,
            owned_needs.engine_bytes + 2 * core::mem::size_of::<&mut [i16; 1]>()
        );
    }
}

mod frames {
    use core::mem::size_of;
    use core::num::NonZeroU32;

    use krabilorean::capture::{
        ActivityDetector, CaptureEngine, DetectedCapture, DetectionConfig, DropNewest,
        FixedCooldown, NoCooldown, OwnedCaptureEngine, TriggerDisposition,
    };
    use krabilorean::histogram::HistogramBounds;
    use krabilorean::policy::Checked;
    use krabilorean::view::SampleView;
    use krabilorean::windowed::{BasicProfile, Workspace};

    #[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
    struct ServoFrame {
        vin_mv: u16,
        duty: i16,
        pos_err: i16,
    }

    const ZERO_FRAME: ServoFrame = ServoFrame {
        vin_mv: 0,
        duty: 0,
        pos_err: 0,
    };

    type ServoCapture = OwnedCaptureEngine<4, 3, 8, 2, DropNewest, NoCooldown, u32, ServoFrame>;

    fn frame(tick: u16) -> ServoFrame {
        ServoFrame {
            vin_mv: 12_000 - tick * 10,
            duty: i16::try_from(tick).expect("small tick") * 100 - 500,
            pos_err: 3 - i16::try_from(tick).expect("small tick"),
        }
    }

    fn collect<S, V: SampleView<S> + ?Sized>(view: &V) -> Vec<S> {
        (0..view.len())
            .map(|index| view.sample(index).expect("in-range index"))
            .collect()
    }

    /// Feeds ticks `0..12` and triggers at tick 6.
    fn captured_servo() -> ServoCapture {
        let mut engine = ServoCapture::new(ZERO_FRAME);
        for tick in 0..12 {
            let update = engine.update(frame(tick), tick == 6);
            if tick == 6 {
                assert_eq!(update.trigger, TriggerDisposition::Accepted);
            }
        }
        engine
    }

    #[test]
    fn one_trigger_freezes_every_channel_of_the_frame_in_lockstep() {
        let engine = captured_servo();
        let capture = engine.oldest().expect("a ready capture");
        let expected = (2..10).map(frame).collect::<Vec<_>>();
        assert_eq!(capture.frames(), expected.as_slice());
        assert_eq!(collect(&capture), expected);
        assert_eq!(capture.trigger_frame(), Some(&frame(6)));
        assert_eq!(capture.pre_trigger().frames(), &expected[..4]);
        assert_eq!(capture.post_trigger().frames(), &expected[5..]);

        assert_eq!(
            collect(&capture.channel(|frame: &ServoFrame| frame.vin_mv)),
            expected
                .iter()
                .map(|frame| frame.vin_mv)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            collect(&capture.channel(|frame: &ServoFrame| frame.duty)),
            expected.iter().map(|frame| frame.duty).collect::<Vec<_>>()
        );
        assert_eq!(
            collect(
                &capture
                    .post_trigger()
                    .channel(|frame: &ServoFrame| frame.pos_err)
            ),
            expected[5..]
                .iter()
                .map(|frame| frame.pos_err)
                .collect::<Vec<_>>()
        );
        let projection = capture.channel(|frame: &ServoFrame| frame.vin_mv);
        assert_eq!(projection.sample(capture.frames().len()), None);
    }

    #[test]
    fn a_projected_channel_evaluates_like_a_copied_window() {
        let engine = captured_servo();
        let capture = engine.oldest().expect("a ready capture");
        let bounds = HistogramBounds::new(11_900, 12_000).expect("valid bounds");
        let profile = BasicProfile::<8, 5, 3, u8, u16>::new(bounds);

        let mut projected_space = Workspace::<8, 5, 3, u8, u16>::new();
        let projected = profile
            .evaluate(
                &capture.channel(|frame: &ServoFrame| frame.vin_mv),
                &mut projected_space,
            )
            .expect("the projection is a stable view");

        let copied = capture
            .frames()
            .iter()
            .map(|frame| frame.vin_mv)
            .collect::<Vec<_>>();
        let mut copied_space = Workspace::<8, 5, 3, u8, u16>::new();
        let reference = profile
            .evaluate(copied.as_slice(), &mut copied_space)
            .expect("a slice is a stable view");

        assert_eq!(projected.summary, reference.summary);
        assert_eq!(projected.summary.samples, 8);
        assert_eq!(projected.summary.maximum, 11_980);
        assert_eq!(projected.summary.minimum, 11_910);
    }

    #[test]
    fn a_u16_engine_captures_values_above_i16_max() {
        let mut pre = [0_u16; 2];
        let mut banks = [[0_u16; 4]; 1];
        let mut engine = CaptureEngine::<2, 1, 4, 1, DropNewest, FixedCooldown<2>, u64, u16>::new(
            &mut pre, &mut banks,
        );
        for (sample, trigger) in [(40_000, false), (50_000, false), (65_535, true), (1, false)] {
            engine.update(sample, trigger);
        }
        let capture = engine.oldest().expect("a ready capture");
        assert_eq!(collect(&capture), [40_000, 50_000, 65_535, 1]);
        assert_eq!(capture.trigger_frame(), Some(&65_535));
    }

    #[test]
    fn requirements_count_storage_in_frames() {
        let engine = ServoCapture::new(ZERO_FRAME);
        let needs = engine.requirements();
        assert_eq!(size_of::<ServoFrame>(), 6);
        assert_eq!(needs.pretrigger_bytes, 4 * 6);
        assert_eq!(needs.bank_bytes, 2 * 8 * 6);
        assert_eq!(needs.instance_bytes, size_of::<ServoCapture>());
        assert_eq!(
            needs.instance_bytes,
            needs.engine_bytes + needs.pretrigger_bytes + needs.bank_bytes
        );
    }

    #[test]
    fn the_descriptor_does_not_depend_on_the_frame() {
        let frames = ServoCapture::new(ZERO_FRAME).descriptor();
        let words =
            OwnedCaptureEngine::<4, 3, 8, 2, DropNewest, NoCooldown, u32, i16>::new(0).descriptor();
        assert_eq!(frames, words);
    }

    static SERVO: std::sync::Mutex<ServoCapture> =
        std::sync::Mutex::new(ServoCapture::new(ZERO_FRAME));

    #[test]
    fn a_static_engine_starts_from_the_zero_frame() {
        let engine = SERVO.lock().expect("unpoisoned");
        assert_eq!(*engine, ServoCapture::new(ServoFrame::default()));
        assert_eq!(engine.ready_banks(), 0);
        assert!(engine.oldest().is_none());
    }

    #[test]
    fn a_shifted_u16_detector_triggers_where_the_i16_detector_does() {
        // Variance, crossings and runs do not change when samples and threshold shift together.
        const SHIFT: i32 = 40_000;
        let signal: Vec<i16> = [
            0, 0, 0, 10, 10, 0, 3, -4, 12, 12, 12, 0, 0, 1, 2, 30, -30, 0,
        ]
        .into_iter()
        .cycle()
        .take(90)
        .collect();
        let narrow_config = DetectionConfig::<i16>::new(
            5,
            4,
            const { NonZeroU32::new(4).unwrap() },
            NonZeroU32::MIN,
            const { NonZeroU32::new(2).unwrap() },
        );
        let wide_config = DetectionConfig::<u16>::new(
            u16::try_from(5 + SHIFT).expect("fits"),
            4,
            const { NonZeroU32::new(4).unwrap() },
            NonZeroU32::MIN,
            const { NonZeroU32::new(2).unwrap() },
        );
        let mut narrow = ActivityDetector::<Checked, u32, i16>::new(narrow_config).expect("valid");
        let mut wide = ActivityDetector::<Checked, u32, u16>::new(wide_config).expect("valid");
        let mut triggers = 0;
        for sample in signal {
            let shifted = u16::try_from(i32::from(sample) + SHIFT).expect("fits");
            let expected = narrow.update(sample).expect("representable");
            let actual = wide.update(shifted).expect("representable");
            assert_eq!(actual, expected);
            triggers += usize::from(actual.triggered);
        }
        assert!(
            triggers > 2,
            "the signal must trigger repeatedly, got {triggers}"
        );
    }

    #[test]
    fn an_i32_variance_threshold_can_exceed_u32_max() {
        // Alternating +-100_000 has population variance 10^10, above `u32::MAX`.
        let triggered = |threshold: u64| {
            let config = DetectionConfig::<i32>::new(
                0,
                threshold,
                const { NonZeroU32::new(4).unwrap() },
                NonZeroU32::MIN,
                NonZeroU32::MIN,
            );
            let mut detector = ActivityDetector::<Checked, u32, i32>::new(config).expect("valid");
            [100_000, -100_000, 100_000, -100_000]
                .into_iter()
                .any(|sample| detector.update(sample).expect("representable").triggered)
        };
        assert!(triggered(9_999_999_999));
        assert!(!triggered(10_000_000_000));
    }

    type ServoPipeline<'a> =
        DetectedCapture<'a, 4, 3, 8, 2, Checked, u8, DropNewest, NoCooldown, u32, u16, ServoFrame>;

    /// Triggers on a supply step: population variance above 100 mV^2 and a run of two samples above
    /// 11_950 mV.
    fn servo_config() -> DetectionConfig<u16> {
        DetectionConfig::new(
            11_950,
            100,
            const { NonZeroU32::new(4).unwrap() },
            NonZeroU32::MIN,
            const { NonZeroU32::new(2).unwrap() },
        )
    }

    #[test]
    fn a_supply_trigger_captures_whole_servo_frames() {
        let mut pre = [ZERO_FRAME; 4];
        let mut banks = [[ZERO_FRAME; 8]; 2];
        let mut pipeline =
            ServoPipeline::new(servo_config(), &mut pre, &mut banks).expect("valid pipeline");
        let ticks: Vec<ServoFrame> = (0..12)
            .map(|tick| ServoFrame {
                vin_mv: if (4..6).contains(&tick) {
                    11_990
                } else {
                    11_900
                },
                duty: tick * 50,
                pos_err: -tick,
            })
            .collect();
        let mut trigger_tick = None;
        for (tick, frame) in ticks.iter().enumerate() {
            let update = pipeline
                .update_frame(frame.vin_mv, *frame)
                .expect("representable");
            if update.detection.triggered && trigger_tick.is_none() {
                trigger_tick = Some(tick);
            }
        }
        let trigger_tick = trigger_tick.expect("the supply step triggers");
        let capture = pipeline.oldest().expect("a completed capture");
        assert_eq!(capture.trigger_frame(), Some(&ticks[trigger_tick]));
        assert_eq!(
            capture.frames(),
            &ticks[trigger_tick - capture.pre_samples()..=trigger_tick + 3]
        );
        assert_eq!(
            collect(&capture.channel(|frame: &ServoFrame| frame.duty)),
            capture
                .frames()
                .iter()
                .map(|frame| frame.duty)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_rejected_detection_leaves_the_capture_unchanged() {
        let mut pre = [ZERO_FRAME; 4];
        let mut banks = [[ZERO_FRAME; 8]; 2];
        let mut pipeline =
            ServoPipeline::new(servo_config(), &mut pre, &mut banks).expect("valid pipeline");
        // A steady supply never triggers, so the `u8` sample count of the episode runs out.
        let steady = ServoFrame {
            vin_mv: 11_900,
            duty: 1,
            pos_err: 1,
        };
        for _ in 0..255 {
            pipeline
                .update_frame(steady.vin_mv, steady)
                .expect("counts fit");
        }
        let counters = pipeline.capture().counters();
        let detector = *pipeline.detector();
        assert!(pipeline.update_frame(steady.vin_mv, steady).is_err());
        assert_eq!(pipeline.capture().counters(), counters);
        assert_eq!(*pipeline.detector(), detector);
    }
}

mod time_gate {
    use krabilorean::capture::{
        CaptureEngine, DropNewest, FixedCooldown, GateCounters, GateDecision, GateError,
        GateStatus, MAX_TIME_STEP_TICKS, NoCooldown, OwnedCaptureEngine, TimeGate, TimeGateConfig,
        TriggerDisposition,
    };
    use krabilorean::{Error, Quality};

    fn gate(interval: u32) -> TimeGate<u32> {
        TimeGate::<u32>::new(TimeGateConfig::new(interval).expect("valid interval"))
    }

    fn suppressed(remaining_ticks: u32) -> Result<GateDecision, GateError> {
        Ok(GateDecision::SuppressedCooldown { remaining_ticks })
    }

    #[test]
    fn intervals_must_be_nonzero_and_below_half_the_clock_range() {
        assert_eq!(TimeGateConfig::new(0), Err(Error::InvalidConfiguration));
        assert_eq!(
            TimeGateConfig::new(1 << 31),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            TimeGateConfig::new(u32::MAX),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            TimeGateConfig::new(1).map(TimeGateConfig::interval_ticks),
            Ok(1)
        );
        assert_eq!(
            TimeGateConfig::new(TimeGateConfig::MAX_INTERVAL_TICKS)
                .map(TimeGateConfig::interval_ticks),
            Ok((1 << 31) - 1)
        );
    }

    #[test]
    fn a_gate_builds_in_a_static_initializer_and_has_a_small_fixed_state() {
        static GATE: TimeGate<u32> = TimeGate::<u32>::new(match TimeGateConfig::new(10) {
            Ok(config) => config,
            Err(_) => panic!("invalid interval"),
        });
        assert_eq!(GATE.config().interval_ticks(), 10);
        assert_eq!(GATE, gate(10));
        assert!(
            size_of::<TimeGate<u32>>() <= 48,
            "{}",
            size_of::<TimeGate<u32>>()
        );
    }

    #[test]
    fn the_first_request_is_granted_at_any_time() {
        for now in [0, 1, 1 << 31, u32::MAX] {
            let mut gate = gate(10);
            assert_eq!(gate.observe(now), Ok(GateStatus::Open));
            assert_eq!(gate.begin(now), Ok(GateDecision::Granted));
        }
    }

    #[test]
    fn a_request_at_exactly_the_deadline_is_granted_and_one_tick_before_is_not() {
        let mut gate = gate(10);
        assert_eq!(gate.try_spend(100), Ok(GateDecision::Granted));
        assert_eq!(gate.begin(100), suppressed(10));
        assert_eq!(gate.begin(109), suppressed(1));
        assert_eq!(gate.begin(110), Ok(GateDecision::Granted));
    }

    #[test]
    fn a_time_equal_to_the_latest_is_accepted() {
        let mut gate = gate(10);
        assert_eq!(gate.begin(5), Ok(GateDecision::Granted));
        assert_eq!(gate.begin(5), Ok(GateDecision::SuppressedPending));
        assert_eq!(gate.commit(5), Ok(()));
        assert_eq!(
            gate.observe(5),
            Ok(GateStatus::CoolingDown {
                remaining_ticks: 10
            })
        );
    }

    #[test]
    fn the_cooldown_survives_rollover_and_ends_at_the_right_tick() {
        for spent_at in [u32::MAX - 9, u32::MAX - 5, u32::MAX] {
            let mut gate = gate(10);
            assert_eq!(gate.try_spend(spent_at), Ok(GateDecision::Granted));
            assert_eq!(gate.begin(spent_at.wrapping_add(9)), suppressed(1));
            assert_eq!(
                gate.begin(spent_at.wrapping_add(10)),
                Ok(GateDecision::Granted)
            );
        }
    }

    #[test]
    fn an_aborted_attempt_spends_nothing_and_the_next_is_granted_at_once() {
        let mut gate = gate(10);
        assert_eq!(gate.begin(0), Ok(GateDecision::Granted));
        assert!(gate.is_pending());
        assert_eq!(gate.abort(), Ok(()));
        assert!(!gate.is_pending());
        assert_eq!(gate.observe(0), Ok(GateStatus::Open));
        assert_eq!(gate.begin(0), Ok(GateDecision::Granted));
        assert_eq!(gate.commit(1), Ok(()));
        let counters = gate.counters();
        assert_eq!((counters.granted, counters.committed), (2, 1));
        assert_eq!(counters.aborted, 1);
    }

    #[test]
    fn the_cooldown_starts_at_commit_not_at_the_request() {
        let mut gate = gate(10);
        assert_eq!(gate.begin(0), Ok(GateDecision::Granted));
        assert_eq!(gate.observe(100), Ok(GateStatus::Pending));
        assert_eq!(gate.commit(100), Ok(()));
        assert_eq!(gate.begin(109), suppressed(1));
        assert_eq!(gate.begin(110), Ok(GateDecision::Granted));
    }

    #[test]
    fn a_pending_attempt_never_expires_and_refuses_other_requests() {
        let mut gate = gate(10);
        assert_eq!(gate.begin(0), Ok(GateDecision::Granted));
        assert_eq!(gate.begin(1_000), Ok(GateDecision::SuppressedPending));
        assert_eq!(gate.try_spend(2_000), Ok(GateDecision::SuppressedPending));
        assert_eq!(gate.counters().suppressed_pending, 2);
        assert_eq!(gate.counters().granted, 1);
    }

    #[test]
    fn try_spend_is_the_explicit_way_to_spend_on_the_attempt() {
        let mut gate = gate(10);
        assert_eq!(gate.try_spend(0), Ok(GateDecision::Granted));
        assert!(!gate.is_pending());
        assert_eq!(gate.abort(), Err(GateError::NoPendingAttempt));
        assert_eq!(gate.try_spend(5), suppressed(5));
        let counters = gate.counters();
        assert_eq!((counters.granted, counters.committed), (1, 1));
        assert_eq!(counters.suppressed_cooldown, 1);
    }

    #[test]
    fn resolving_without_an_attempt_fails_and_changes_nothing() {
        let mut fresh = gate(10);
        let before = fresh;
        assert_eq!(fresh.commit(0), Err(GateError::NoPendingAttempt));
        assert_eq!(fresh.abort(), Err(GateError::NoPendingAttempt));
        assert_eq!(fresh, before);

        let mut cooling = gate(10);
        assert_eq!(cooling.try_spend(0), Ok(GateDecision::Granted));
        let before = cooling;
        assert_eq!(cooling.commit(5), Err(GateError::NoPendingAttempt));
        assert_eq!(cooling.abort(), Err(GateError::NoPendingAttempt));
        assert_eq!(cooling, before);
    }

    #[test]
    fn backward_time_fails_every_timed_operation_and_changes_nothing() {
        let backward = GateError::TimeWentBackward {
            clock: 100,
            now: 99,
        };
        let mut open = gate(10);
        assert_eq!(open.observe(100), Ok(GateStatus::Open));
        let mut pending = open;
        assert_eq!(pending.begin(100), Ok(GateDecision::Granted));
        let mut cooling = open;
        assert_eq!(cooling.try_spend(100), Ok(GateDecision::Granted));

        for mut gate in [open, pending, cooling] {
            let before = gate;
            assert_eq!(gate.begin(99), Err(backward));
            assert_eq!(gate.try_spend(99), Err(backward));
            assert_eq!(gate.observe(99), Err(backward));
            assert_eq!(gate, before);
        }
        let before = pending;
        assert_eq!(pending.commit(99), Err(backward));
        assert_eq!(pending, before);
        // A stale clock can't strand the attempt.
        assert_eq!(pending.abort(), Ok(()));
    }

    #[test]
    fn a_backward_jump_over_half_the_range_reads_as_forward_and_can_grant_early() {
        // This pins the documented limit of a wrapping clock, not a useful behaviour.
        let interval = 1_000_000;
        let mut high = gate(interval);
        assert_eq!(high.try_spend(3_000_000_000), Ok(GateDecision::Granted));
        assert_eq!(high.begin(0), Ok(GateDecision::Granted));

        // The same restart from the low half is caught.
        let mut low = gate(interval);
        assert_eq!(low.try_spend(1_000_000_000), Ok(GateDecision::Granted));
        assert_eq!(
            low.begin(0),
            Err(GateError::TimeWentBackward {
                clock: 1_000_000_000,
                now: 0
            })
        );
    }

    #[test]
    fn repeated_resync_holds_a_cooldown_closed() {
        let mut gate = gate(100);
        assert_eq!(gate.try_spend(0), Ok(GateDecision::Granted));
        for now in (50..1_000).step_by(50) {
            gate.resync(now);
            assert_eq!(gate.begin(now), suppressed(100));
        }
        assert_eq!(gate.begin(1_050), Ok(GateDecision::Granted));
        assert_eq!(gate.counters().resyncs, 19);
    }

    #[test]
    fn the_largest_step_is_forward_and_one_more_reads_as_backward() {
        assert_eq!(MAX_TIME_STEP_TICKS, (1 << 31) - 1);
        let mut gate = gate(10);
        assert_eq!(gate.observe(0), Ok(GateStatus::Open));
        assert_eq!(gate.observe(MAX_TIME_STEP_TICKS), Ok(GateStatus::Open));

        let clock = MAX_TIME_STEP_TICKS;
        let too_far = clock.wrapping_add(MAX_TIME_STEP_TICKS).wrapping_add(1);
        assert_eq!(
            gate.observe(too_far),
            Err(GateError::TimeWentBackward {
                clock,
                now: too_far
            })
        );
    }

    #[test]
    fn a_cooldown_expires_correctly_across_the_largest_interval_and_step() {
        let max = TimeGateConfig::MAX_INTERVAL_TICKS;
        let mut gate = gate(max);
        assert_eq!(gate.try_spend(7), Ok(GateDecision::Granted));
        assert_eq!(gate.begin(7_u32.wrapping_add(max - 1)), suppressed(1));
        // The next step is the largest allowed, landing almost a whole wrap after the spend.
        let far = 7_u32
            .wrapping_add(max - 1)
            .wrapping_add(MAX_TIME_STEP_TICKS);
        assert_eq!(gate.observe(far), Ok(GateStatus::Open));
        assert_eq!(gate.begin(far), Ok(GateDecision::Granted));
    }

    #[test]
    fn an_expired_cooldown_does_not_come_back_after_the_clock_wraps() {
        let quarter = 1_u32 << 30;
        let mut watched = gate(1_000);
        assert_eq!(watched.try_spend(0), Ok(GateDecision::Granted));
        // Each step is legal, and the last lands just after the spend's tick, one wrap on.
        for now in [quarter, 2 * quarter, 3 * quarter] {
            assert_eq!(watched.observe(now), Ok(GateStatus::Open));
        }
        assert_eq!(watched.observe(5), Ok(GateStatus::Open));
        assert_eq!(watched.begin(6), Ok(GateDecision::Granted));

        // The same holds when only granted requests carry the time forward.
        let mut requested = gate(1_000);
        assert_eq!(requested.try_spend(0), Ok(GateDecision::Granted));
        for now in [quarter, 2 * quarter, 3 * quarter, 5] {
            assert_eq!(requested.begin(now), Ok(GateDecision::Granted));
            assert_eq!(requested.abort(), Ok(()));
        }
    }

    #[test]
    fn observing_keeps_an_idle_gate_valid_through_a_long_gap() {
        const WEEK_MS: u32 = 7 * 24 * 60 * 60 * 1_000;
        let mut watched = gate(1_000);
        assert_eq!(watched.try_spend(0), Ok(GateDecision::Granted));
        let mut now = 0_u32;
        for _ in 0..52 {
            now = now.wrapping_add(WEEK_MS);
            assert_eq!(watched.observe(now), Ok(GateStatus::Open));
        }
        assert_eq!(watched.begin(now), Ok(GateDecision::Granted));

        // Without the observations, the same gap has aliased, and is detected or not by chance.
        // Pins the wrapping-clock ambiguity boundary.
        let mut unwatched = gate(1_000);
        assert_eq!(unwatched.try_spend(0), Ok(GateDecision::Granted));
        assert_eq!(
            unwatched.begin(1 << 31),
            Err(GateError::TimeWentBackward {
                clock: 0,
                now: 1 << 31
            })
        );
        let mut wrapped = gate(1_000);
        assert_eq!(wrapped.try_spend(0), Ok(GateDecision::Granted));
        // Exactly one wrap later, plus 1: indistinguishable from a step of 1.
        assert_eq!(wrapped.begin(1), suppressed(999));
    }

    #[test]
    fn resync_recovers_from_a_clock_restart_and_restarts_a_running_cooldown() {
        let mut cooling = gate(100);
        assert_eq!(cooling.try_spend(5_000), Ok(GateDecision::Granted));
        assert_eq!(
            cooling.begin(3),
            Err(GateError::TimeWentBackward {
                clock: 5_000,
                now: 3
            })
        );
        cooling.resync(3);
        assert_eq!(cooling.begin(3), suppressed(100));
        assert_eq!(cooling.begin(103), Ok(GateDecision::Granted));
        assert_eq!(cooling.counters().resyncs, 1);

        let mut open = gate(100);
        assert_eq!(open.observe(5_000), Ok(GateStatus::Open));
        open.resync(3);
        assert_eq!(open.observe(3), Ok(GateStatus::Open));

        let mut pending = gate(100);
        assert_eq!(pending.begin(5_000), Ok(GateDecision::Granted));
        pending.resync(3);
        assert_eq!(pending.observe(3), Ok(GateStatus::Pending));
        assert_eq!(pending.commit(3), Ok(()));
        assert_eq!(pending.begin(102), suppressed(1));
    }

    #[test]
    fn reset_returns_to_a_new_gate_from_any_state() {
        let new = gate(10);
        let mut open = new;
        assert_eq!(open.observe(100), Ok(GateStatus::Open));
        let mut pending = new;
        assert_eq!(pending.begin(100), Ok(GateDecision::Granted));
        let mut cooling = new;
        assert_eq!(cooling.try_spend(100), Ok(GateDecision::Granted));
        assert_eq!(cooling.begin(101), suppressed(9));

        for mut gate in [open, pending, cooling] {
            gate.reset();
            assert_eq!(gate, new);
            // The earlier clock is gone, so an older time is the first time again.
            assert_eq!(gate.begin(1), Ok(GateDecision::Granted));
        }
    }

    /// An independent model on an absolute, non-wrapping `u64` timeline: a deadline to compare
    /// against rather than a wrapped distance from the spend.
    #[derive(Default)]
    struct Model {
        interval: u64,
        last: Option<u64>,
        allowed_from: u64,
        pending: bool,
        granted: u32,
        committed: u32,
        aborted: u32,
        suppressed_cooldown: u32,
        suppressed_pending: u32,
        resyncs: u32,
    }

    impl Model {
        fn accept(&mut self, now: u64) -> Result<(), GateError> {
            if let Some(last) = self.last
                && now < last
            {
                return Err(GateError::TimeWentBackward {
                    clock: last as u32,
                    now: now as u32,
                });
            }
            self.last = Some(now);
            Ok(())
        }

        fn request(&mut self, now: u64) -> Result<GateDecision, GateError> {
            self.accept(now)?;
            Ok(if self.pending {
                self.suppressed_pending += 1;
                GateDecision::SuppressedPending
            } else if now < self.allowed_from {
                self.suppressed_cooldown += 1;
                GateDecision::SuppressedCooldown {
                    remaining_ticks: (self.allowed_from - now) as u32,
                }
            } else {
                self.granted += 1;
                GateDecision::Granted
            })
        }

        fn begin(&mut self, now: u64) -> Result<GateDecision, GateError> {
            let decision = self.request(now)?;
            if decision == GateDecision::Granted {
                self.pending = true;
            }
            Ok(decision)
        }

        fn try_spend(&mut self, now: u64) -> Result<GateDecision, GateError> {
            let decision = self.request(now)?;
            if decision == GateDecision::Granted {
                self.committed += 1;
                self.allowed_from = now + self.interval;
            }
            Ok(decision)
        }

        fn commit(&mut self, now: u64) -> Result<(), GateError> {
            if !self.pending {
                return Err(GateError::NoPendingAttempt);
            }
            self.accept(now)?;
            self.pending = false;
            self.committed += 1;
            self.allowed_from = now + self.interval;
            Ok(())
        }

        fn abort(&mut self) -> Result<(), GateError> {
            if !self.pending {
                return Err(GateError::NoPendingAttempt);
            }
            self.pending = false;
            self.aborted += 1;
            Ok(())
        }

        fn observe(&mut self, now: u64) -> Result<GateStatus, GateError> {
            self.accept(now)?;
            Ok(if self.pending {
                GateStatus::Pending
            } else if now < self.allowed_from {
                GateStatus::CoolingDown {
                    remaining_ticks: (self.allowed_from - now) as u32,
                }
            } else {
                GateStatus::Open
            })
        }

        fn reset(&mut self) {
            *self = Self {
                interval: self.interval,
                ..Self::default()
            };
        }

        fn resync(&mut self, now: u64) {
            // A cooldown still running at the last known time restarts in full.
            if self.last.is_some_and(|last| last < self.allowed_from) {
                self.allowed_from = now + self.interval;
            } else {
                self.allowed_from = 0;
            }
            self.last = Some(now);
            self.resyncs += 1;
        }

        fn counters(&self) -> GateCounters<u32> {
            GateCounters {
                granted: self.granted,
                committed: self.committed,
                aborted: self.aborted,
                suppressed_cooldown: self.suppressed_cooldown,
                suppressed_pending: self.suppressed_pending,
                resyncs: self.resyncs,
                quality: Quality::Complete,
            }
        }
    }

    struct Xorshift(u32);

    impl Xorshift {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }
    }

    /// Picks the next absolute time, favouring the boundaries where a wrong comparison would show.
    fn next_time(random: &mut Xorshift, last: u64, model: &Model) -> u64 {
        match random.next() % 10 {
            0 => last,
            1 => last + 1,
            2 | 3 => last + u64::from(random.next() % 16),
            4 => last + u64::from(random.next() % 4_096),
            5 => last + u64::from(random.next() % (MAX_TIME_STEP_TICKS / 4)),
            6 => last + u64::from(MAX_TIME_STEP_TICKS),
            // Backward, by up to the most a gate can recognize as backward.
            7 => last - u64::from(random.next() % (1 << 31)).max(1),
            // Exact ties with the deadline, and the tick before it.
            8 if model.allowed_from > last => model.allowed_from,
            9 if model.allowed_from > last => model.allowed_from - 1,
            _ => last + u64::from(random.next() % 64),
        }
    }

    #[test]
    fn the_gate_matches_an_independent_model_over_random_operations() {
        const OPERATIONS: u32 = 200_000;
        let intervals = [1, 7, 1_000, 1 << 20, TimeGateConfig::MAX_INTERVAL_TICKS];
        for (seed, &interval) in intervals.iter().enumerate() {
            // Counted per interval, so a path that one interval never reaches can't hide in a
            // total.
            let mut reached = [0_u32; 12];
            // The start puts rollover within reach of the random walk.
            let mut time = (5_u64 << 32) - 1_000;
            let mut random = Xorshift(0x9E37_79B9 ^ seed as u32);
            let mut gate = gate(interval);
            let mut model = Model {
                interval: u64::from(interval),
                ..Model::default()
            };
            for _ in 0..OPERATIONS {
                let candidate = next_time(&mut random, time, &model);
                let before = gate;
                let now = candidate as u32;
                let at_deadline = model.allowed_from != 0 && candidate == model.allowed_from;
                let failed = match random.next() % 64 {
                    0..=23 => {
                        let result = gate.begin(now);
                        assert_eq!(result, model.begin(candidate));
                        match result {
                            Ok(GateDecision::Granted) => {
                                reached[0] += 1;
                                reached[6] += u32::from(at_deadline);
                            }
                            Ok(GateDecision::SuppressedCooldown { .. }) => reached[1] += 1,
                            Ok(GateDecision::SuppressedPending) => reached[2] += 1,
                            Err(_) => reached[3] += 1,
                        }
                        result.is_err()
                    }
                    24..=39 => {
                        let result = gate.commit(now);
                        assert_eq!(result, model.commit(candidate));
                        reached[7] += u32::from(result.is_ok());
                        result.is_err()
                    }
                    40..=47 => {
                        let result = gate.abort();
                        assert_eq!(result, model.abort());
                        reached[8] += u32::from(result.is_ok());
                        result.is_err()
                    }
                    48..=55 => {
                        let result = gate.try_spend(now);
                        assert_eq!(result, model.try_spend(candidate));
                        reached[9] += u32::from(result == Ok(GateDecision::Granted));
                        result.is_err()
                    }
                    56..=61 => {
                        let result = gate.observe(now);
                        assert_eq!(result, model.observe(candidate));
                        if matches!(result, Ok(GateStatus::CoolingDown { .. })) {
                            reached[4] += 1;
                        }
                        result.is_err()
                    }
                    62 => {
                        gate.resync(now);
                        model.resync(candidate);
                        reached[5] += 1;
                        false
                    }
                    _ => {
                        gate.reset();
                        model.reset();
                        reached[10] += 1;
                        false
                    }
                };
                assert_eq!(gate.counters(), model.counters());
                assert_eq!(gate.is_pending(), model.pending);
                assert_eq!(
                    gate.counters().granted,
                    gate.counters().committed
                        + gate.counters().aborted
                        + u32::from(gate.is_pending())
                );
                if failed {
                    reached[11] += 1;
                    assert_eq!(gate, before, "an error changed the state");
                }
                time = model.last.unwrap_or(time);
            }
            assert!(
                reached.iter().all(|&count| count >= 10),
                "interval {interval}: {reached:?}"
            );
        }
    }

    #[test]
    fn a_capture_dropped_for_lack_of_a_bank_does_not_spend_the_cooldown() {
        let mut capture =
            OwnedCaptureEngine::<0, 0, 1, 1, DropNewest, NoCooldown, u64, i16>::new(0);
        let mut cooldown = gate(100);

        assert_eq!(cooldown.begin(0), Ok(GateDecision::Granted));
        assert_eq!(
            capture.update(1, true).trigger,
            TriggerDisposition::Accepted
        );
        assert_eq!(cooldown.commit(0), Ok(()));

        // The cooldown has passed but the only bank is still full, so this attempt fails.
        assert_eq!(cooldown.begin(100), Ok(GateDecision::Granted));
        assert_eq!(
            capture.update(2, true).trigger,
            TriggerDisposition::DroppedNoBank
        );
        assert_eq!(cooldown.abort(), Ok(()));

        // Once a bank is free, the next trigger is accepted without waiting out another interval.
        assert!(capture.release_oldest());
        assert_eq!(cooldown.begin(101), Ok(GateDecision::Granted));
        assert_eq!(
            capture.update(3, true).trigger,
            TriggerDisposition::Accepted
        );
        assert_eq!(cooldown.commit(101), Ok(()));
    }

    /// The ticks an always-triggering signal stays blocked after a capture, for one fixed cooldown.
    fn time_blocked_by_samples(period: u32) -> u32 {
        let mut pre = [0_i16; 0];
        let mut banks = [[0_i16; 1]; 1];
        let mut capture =
            CaptureEngine::<0, 0, 1, 1, DropNewest, FixedCooldown<100>, u64, i16>::new(
                &mut pre, &mut banks,
            );
        assert_eq!(
            capture.update(0, true).trigger,
            TriggerDisposition::Accepted
        );
        assert!(capture.release_oldest());
        let mut now = 0;
        loop {
            now += period;
            if capture.update(0, true).trigger == TriggerDisposition::Accepted {
                return now;
            }
        }
    }

    fn time_blocked_by_gate(period: u32) -> u32 {
        let mut gate = gate(1_000);
        assert_eq!(gate.try_spend(0), Ok(GateDecision::Granted));
        let mut now = 0;
        loop {
            now += period;
            if gate.try_spend(now) == Ok(GateDecision::Granted) {
                return now;
            }
        }
    }

    #[test]
    fn a_time_cooldown_lasts_the_same_at_every_rate_unlike_a_sample_cooldown() {
        // A fixed sample count spans different wall-clock durations at different rates.
        assert_eq!(time_blocked_by_samples(10), 1_010);
        assert_eq!(time_blocked_by_samples(500), 50_500);

        // In time, each rate recovers at the first sample at or after the deadline.
        assert_eq!(time_blocked_by_gate(10), 1_000);
        assert_eq!(time_blocked_by_gate(500), 1_000);
        assert_eq!(time_blocked_by_gate(300), 1_200);
    }

    #[test]
    fn irregular_arrivals_are_spaced_by_at_least_the_interval() {
        let mut random = Xorshift(0xDEAD_BEEF);
        let mut gate = gate(1_000);
        let mut now = u32::MAX - 50_000;
        let mut last_spent: Option<u32> = None;
        let mut spent = 0;
        for _ in 0..50_000 {
            now = now.wrapping_add(random.next() % 200);
            if gate.try_spend(now) == Ok(GateDecision::Granted) {
                if let Some(last) = last_spent {
                    let gap = now.wrapping_sub(last);
                    assert!(gap >= 1_000, "{gap}");
                    // Nothing waits longer than the deadline plus one arrival.
                    assert!(gap < 1_200, "{gap}");
                }
                last_spent = Some(now);
                spent += 1;
            }
        }
        assert!(spent > 100, "{spent}");
    }
}

mod trigger_thresholds {
    use krabilorean::Error;
    use krabilorean::arithmetic::NearestTiesAway;
    use krabilorean::capture::CaptureThresholdPlan;
    use krabilorean::capture::{CaptureTrigger, CaptureTriggerConfig};
    use krabilorean::online::TransientConfig;
    use krabilorean::policy::Checked;
    #[test]
    fn capture_ordinal_ratio_is_accepted_on_the_closed_range_zero_to_two() {
        let zero = CaptureThresholdPlan::new(1, 0, 1, 1, 1, 2).expect("zero ratio");
        assert_eq!(zero.ordinal_divergence_threshold_q16(), 0);

        let two = CaptureThresholdPlan::new(1, 2, 1, 1, 1, 2).expect("full reversal");
        assert_eq!(two.ordinal_divergence_threshold_q16(), 2 << 16);
        assert_eq!(
            two.trigger_config().ordinal_divergence_threshold_q16(),
            2 << 16
        );

        assert_eq!(
            CaptureThresholdPlan::new(1, 2_000_001, 1_000_000, 1, 1, 2),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CaptureThresholdPlan::new(1, 3, 1, 1, 1, 2),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CaptureThresholdPlan::new(1, 0, 0, 1, 1, 2),
            Err(Error::InvalidConfiguration)
        );
    }

    #[test]
    fn capture_ordinal_range_check_does_not_wrap_for_large_denominators() {
        // `2 * 2^31` is outside `u32`; a ratio just below two must still be accepted.
        let near_two = CaptureThresholdPlan::new(1, u32::MAX, 1 << 31, 1, 1, 2).expect("below two");
        assert_eq!(near_two.ordinal_divergence_threshold_q16(), 131_071);
        assert_eq!(
            CaptureThresholdPlan::new(1, u32::MAX, (1 << 31) - 1, 1, 1, 2),
            Err(Error::InvalidConfiguration)
        );
    }

    #[test]
    fn capture_ordinal_ratio_truncates_and_rejects_positive_ratios_below_one_lsb() {
        // A positive ratio that truncates to zero would silently disable the ordinal trigger.
        let one_lsb = CaptureThresholdPlan::new(1, 1, 1 << 16, 1, 1, 2).expect("one LSB");
        assert_eq!(one_lsb.ordinal_divergence_threshold_q16(), 1);
        assert_eq!(
            CaptureThresholdPlan::new(1, 1, (1 << 16) + 1, 1, 1, 2),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            CaptureThresholdPlan::new(1, 1, u32::MAX, 1, 1, 2),
            Err(Error::InvalidConfiguration)
        );
        let truncated =
            CaptureThresholdPlan::new(1, u32::MAX - 1, u32::MAX, 1, 1, 2).expect("valid");
        assert_eq!(truncated.ordinal_divergence_threshold_q16(), 65_535);
    }

    #[test]
    fn capture_surprise_rounds_nearest_ties_away_and_must_fit_nonzero_q8() {
        let tie = CaptureThresholdPlan::new(1, 1, 2, 1, 512, 2).expect("half LSB rounds up");
        assert_eq!(tie.surprise_multiplier_q8().get(), 1);
        let three_halves = CaptureThresholdPlan::new(1, 1, 2, 3, 2, 2).expect("valid");
        assert_eq!(three_halves.surprise_multiplier_q8().get(), 384);
        let largest = CaptureThresholdPlan::new(1, 1, 2, 255, 1, 2).expect("fits Q8");
        assert_eq!(largest.surprise_multiplier_q8().get(), 255 << 8);

        for (numerator, denominator) in [(1, 513), (0, 1), (1, 0), (256, 1), (257, 1)] {
            assert_eq!(
                CaptureThresholdPlan::new(1, 1, 2, numerator, denominator, 2),
                Err(Error::InvalidConfiguration),
                "surprise {numerator}/{denominator}"
            );
        }
    }

    #[test]
    fn a_positive_deviation_trigger_fires_on_a_step() {
        let transient = TransientConfig::new(3, 512).expect("transient config");
        let config = CaptureTriggerConfig::new(1_u128 << 32, 16_384, transient);
        let mut trigger =
            CaptureTrigger::<2, 3, 8, _, NearestTiesAway, Checked, u32, i16>::new(config)
                .expect("trigger");
        for value in [0, 0, 0, 0] {
            assert!(!trigger.update(value).expect("decision").triggered);
        }
        let mut saw_trigger = false;
        for value in [50, 50] {
            saw_trigger |= trigger.update(value).expect("decision").triggered;
        }
        assert!(saw_trigger);
    }
}

/// `CaptureTrigger` decisions against the standalone families it combines and an exact ordinal
/// model, fed into a `CaptureEngine` whose banks are checked against an independent model.
mod trigger_to_engine {
    use super::common::lcg::lcg32;

    use krabilorean::arithmetic::NearestTiesAway;
    use krabilorean::capture::{
        CaptureEngine, CaptureReasons, CaptureTrigger, CaptureTriggerConfig, DropNewest, NoCooldown,
    };
    use krabilorean::online::{EwVariance, PositiveDeviation, TransientConfig, TransientIndicator};
    use krabilorean::policy::Checked;
    use krabilorean::view::SampleView;

    type Trigger = CaptureTrigger<2, 3, 8, PositiveDeviation, NearestTiesAway, Checked, u32, i16>;

    const QUIET_VARIANCE: u128 = u128::MAX;

    const QUIET_ORDINAL: u32 = u32::MAX;

    fn quiet_transient() -> TransientConfig<PositiveDeviation> {
        TransientConfig::new(3, u16::MAX).expect("config")
    }

    fn loud_transient() -> TransientConfig<PositiveDeviation> {
        TransientConfig::new(3, 512).expect("config")
    }

    /// Quiet noise, a step, a ramp and a falling run, so each detector has something to see.
    fn stream() -> Vec<i16> {
        let mut state = 0x2468_ace1_u32;
        let mut samples = Vec::new();
        for index in 0..160_i16 {
            state = lcg32(state);
            let noise = i16::try_from(state >> 29).expect("fits") - 3;
            let level = match index {
                0..40 => 0,
                40..60 => 80,
                60..100 => (index - 60) * 4,
                100..120 => 300 - (index - 100) * 12,
                _ => 0,
            };
            samples.push(level + noise);
        }
        samples
    }

    /// Exact `(rising - falling) / comparisons` over adjacent pairs of `window`.
    fn balance(window: &[i16]) -> Option<(i128, i128)> {
        if window.len() < 2 {
            return None;
        }
        let signed: i128 = window
            .windows(2)
            .map(|pair| i128::from((pair[1] - pair[0]).signum()))
            .sum();
        Some((signed, i128::try_from(window.len() - 1).expect("fits")))
    }

    /// Truncated Q16 distance between the 3- and 8-sample balances of the stream so far.
    fn ordinal_distance_q16(seen: &[i16]) -> Option<u128> {
        let short = balance(&seen[seen.len().saturating_sub(3)..])?;
        let long = balance(&seen[seen.len().saturating_sub(8)..])?;
        let numerator = (short.0 * long.1 - long.0 * short.1).unsigned_abs();
        Some((numerator << 16) / u128::try_from(short.1 * long.1).expect("positive"))
    }

    /// Feeds `stream` through `trigger` and the standalone families, checking every reason.
    fn decisions(config: CaptureTriggerConfig<PositiveDeviation>) -> Vec<CaptureReasons> {
        let mut trigger = Trigger::new(config).expect("trigger");
        let mut variance = EwVariance::<2, 16, NearestTiesAway, Checked, u32, i16>::new();
        let mut transient = TransientIndicator::<
            2,
            16,
            PositiveDeviation,
            NearestTiesAway,
            Checked,
            u32,
            i16,
        >::new(config.transient())
        .expect("transient");
        let samples = stream();
        let mut reasons = Vec::new();
        let mut events = 0_u32;
        let mut previous = false;
        for (index, &sample) in samples.iter().enumerate() {
            let decision = trigger.update(sample).expect("decision");
            variance.update(sample).expect("variance");
            transient.update(sample).expect("transient");
            let expected = CaptureReasons {
                elevated_variance: variance.snapshot().expect("sample").variance_q
                    > config.variance_threshold_q32(),
                transient: transient.snapshot().expect("sample").active,
                ordinal_drift: ordinal_distance_q16(&samples[..=index]).is_some_and(|distance| {
                    distance > u128::from(config.ordinal_divergence_threshold_q16())
                }),
            };
            assert_eq!(decision.reasons, expected, "sample {index}");
            let triggered =
                expected.elevated_variance || expected.transient || expected.ordinal_drift;
            events += u32::from(triggered && !previous);
            assert_eq!(decision.triggered, triggered, "sample {index}");
            assert_eq!(decision.continuing, triggered && previous, "sample {index}");
            assert_eq!(decision.events, events, "sample {index}");
            previous = triggered;
            reasons.push(decision.reasons);
        }
        reasons
    }

    #[test]
    fn each_reason_matches_its_standalone_family() {
        let variance_only = decisions(CaptureTriggerConfig::new(
            200 << 32,
            QUIET_ORDINAL,
            quiet_transient(),
        ));
        let transient_only = decisions(CaptureTriggerConfig::new(
            QUIET_VARIANCE,
            QUIET_ORDINAL,
            loud_transient(),
        ));
        let ordinal_only = decisions(CaptureTriggerConfig::new(
            QUIET_VARIANCE,
            1 << 16,
            quiet_transient(),
        ));
        // Each configuration isolates one reason, and each reason fires somewhere but not always.
        for (reasons, pick) in [
            (&variance_only, 0),
            (&transient_only, 1),
            (&ordinal_only, 2),
        ] {
            let fired: Vec<[bool; 3]> = reasons
                .iter()
                .map(|r| [r.elevated_variance, r.transient, r.ordinal_drift])
                .collect();
            assert!(fired.iter().any(|flags| flags[pick]));
            assert!(fired.iter().any(|flags| !flags[pick]));
            assert!(
                fired
                    .iter()
                    .all(|flags| (0..3).all(|other| other == pick || !flags[other]))
            );
        }
        let combined = decisions(CaptureTriggerConfig::new(
            200 << 32,
            1 << 16,
            loud_transient(),
        ));
        assert_eq!(combined.len(), variance_only.len());
        assert_eq!(combined.len(), transient_only.len());
        assert_eq!(combined.len(), ordinal_only.len());
        for (index, reasons) in combined.iter().enumerate() {
            assert_eq!(
                *reasons,
                CaptureReasons {
                    elevated_variance: variance_only[index].elevated_variance,
                    transient: transient_only[index].transient,
                    ordinal_drift: ordinal_only[index].ordinal_drift,
                },
                "sample {index}"
            );
        }
    }

    #[test]
    fn trigger_decisions_drive_the_engine_like_an_index_model() {
        const PRE: usize = 3;
        const POST: usize = 4;
        let mut trigger = Trigger::new(CaptureTriggerConfig::new(
            QUIET_VARIANCE,
            QUIET_ORDINAL,
            loud_transient(),
        ))
        .expect("trigger");
        let mut pre = [0_i16; PRE];
        let mut banks = [[0_i16; PRE + 1 + POST]; 8];
        let mut engine = CaptureEngine::<
            PRE,
            POST,
            { PRE + 1 + POST },
            8,
            DropNewest,
            NoCooldown,
            u64,
            i16,
        >::new(&mut pre, &mut banks);
        let samples = stream();
        let mut fired = 0_u64;
        // Index model: a trigger while idle starts a capture whose last sample is `POST` later.
        let mut active_until: Option<usize> = None;
        let mut expected = Vec::new();
        for (index, &sample) in samples.iter().enumerate() {
            let decision = trigger.update(sample).expect("decision");
            engine.update(sample, decision.triggered);
            fired += u64::from(decision.triggered);
            let idle = active_until.is_none_or(|end| index > end);
            if decision.triggered && idle {
                active_until = Some(index + POST);
                if index + POST < samples.len() {
                    expected.push((index.saturating_sub(PRE), index));
                }
            }
        }
        assert!(!expected.is_empty());
        let counters = engine.counters();
        assert_eq!(counters.observed_samples, samples.len() as u64);
        assert_eq!(counters.triggers, fired);
        assert_eq!(counters.completed, expected.len() as u64);
        for (start, trigger_at) in expected {
            let capture = engine.oldest().expect("completed capture");
            let frames: Vec<i16> = (0..capture.len())
                .map(|index| capture.sample(index).expect("stable"))
                .collect();
            assert_eq!(frames, samples[start..=trigger_at + POST]);
            assert_eq!(capture.trigger_frame().copied(), Some(samples[trigger_at]));
            assert!(engine.release_oldest());
        }
        assert!(engine.oldest().is_none());
    }
}

/// `DetectedCapture::reset_detector`, and a `Saturating` narrow detector and engine against a
/// `Checked` wide reference fed the same samples.
mod detector_reset_and_saturation {
    use core::num::NonZeroU32;

    use krabilorean::Quality;
    use krabilorean::capture::{
        ActivityDetector, DetectedCapture, DetectionConfig, DropNewest, NoCooldown,
    };
    use krabilorean::policy::{Checked, Saturating};
    use krabilorean::view::SampleView;

    fn config() -> DetectionConfig<i16> {
        DetectionConfig::new(
            5,
            4,
            const { NonZeroU32::new(4).unwrap() },
            NonZeroU32::MIN,
            const { NonZeroU32::new(3).unwrap() },
        )
    }

    fn frames<V: SampleView<i16> + ?Sized>(view: &V) -> Vec<i16> {
        (0..view.len())
            .map(|index| view.sample(index).expect("stable"))
            .collect()
    }

    #[test]
    fn reset_detector_clears_only_the_detector() {
        let (mut pre, mut banks) = ([0_i16; 3], [[0_i16; 6]; 2]);
        let mut pipeline = DetectedCapture::<
            3,
            2,
            6,
            2,
            Checked,
            u32,
            DropNewest,
            NoCooldown,
            u64,
            i16,
            i16,
        >::new(config(), &mut pre, &mut banks)
        .expect("pipeline");
        // One completed capture, then a partial episode the detector is part-way through.
        for sample in [0, 0, 0, 10, 10, 0, 1, 2, 9] {
            pipeline.update(sample).expect("representable");
        }
        assert_ne!(
            *pipeline.detector(),
            ActivityDetector::new(config()).expect("detector")
        );
        let counters = pipeline.capture().counters();
        let ready = frames(&pipeline.oldest().expect("completed"));
        pipeline.reset_detector();
        assert_eq!(
            *pipeline.detector(),
            ActivityDetector::new(config()).expect("detector")
        );
        assert_eq!(pipeline.capture().counters(), counters);
        assert_eq!(frames(&pipeline.oldest().expect("completed")), ready);
        assert_eq!(ready, [0, 0, 0, 10, 10, 0]);

        // From here the pipeline's detector behaves as a fresh one fed the same samples.
        let mut fresh = ActivityDetector::<Checked, u32, i16>::new(config()).expect("detector");
        for sample in [0, 9, 0, 9, 0, 0, 0] {
            assert_eq!(
                pipeline.update(sample).expect("representable").detection,
                fresh.update(sample).expect("representable")
            );
        }
    }

    #[test]
    fn a_saturated_detector_stops_triggering_and_its_quality_reaches_the_pipeline() {
        let (mut pre, mut banks) = ([0_i16; 3], [[0_i16; 6]; 2]);
        let mut narrow = DetectedCapture::<
            3,
            2,
            6,
            2,
            Saturating,
            u8,
            DropNewest,
            NoCooldown,
            u8,
            i16,
            i16,
        >::new(config(), &mut pre, &mut banks)
        .expect("pipeline");
        let (mut wide_pre, mut wide_banks) = ([0_i16; 3], [[0_i16; 6]; 2]);
        let mut wide = DetectedCapture::<
            3,
            2,
            6,
            2,
            Checked,
            u32,
            DropNewest,
            NoCooldown,
            u64,
            i16,
            i16,
        >::new(config(), &mut wide_pre, &mut wide_banks)
        .expect("pipeline");

        // A quiet stream below the activity threshold never triggers, so the episode grows.
        for index in 0..300_u32 {
            let sample = i16::try_from(index % 3).expect("fits");
            let (narrow_update, wide_update) = (
                narrow.update(sample).expect("saturating accepts"),
                wide.update(sample).expect("headroom"),
            );
            let (detection, exact) = (narrow_update.detection, wide_update.detection);
            assert!(!detection.triggered && !exact.triggered);
            assert_eq!(u32::from(detection.samples), (index + 1).min(255));
            assert_eq!(
                (
                    u32::from(detection.crossings),
                    u32::from(detection.current_run),
                    u32::from(detection.longest_run)
                ),
                (exact.crossings, exact.current_run, exact.longest_run)
            );
            assert_eq!(narrow_update.capture, wide_update.capture);
            let expected = if index < 255 {
                Quality::Complete
            } else {
                Quality::Saturated
            };
            assert_eq!(detection.quality, expected, "sample {index}");
            assert_eq!(
                narrow.capture().counters().quality,
                expected,
                "sample {index}"
            );
            assert_eq!(exact.quality, Quality::Complete);
        }
        let (counters, exact) = (narrow.capture().counters(), wide.capture().counters());
        assert_eq!(
            (counters.observed_samples, exact.observed_samples),
            (u8::MAX, 300)
        );
        assert_eq!(u64::from(counters.triggers), exact.triggers);

        // Activity that the wide detector triggers on is held back by the saturated episode.
        let burst = [0, 100, 0, 100, 0, 100];
        let wide_triggers: Vec<bool> = burst
            .iter()
            .map(|&sample| wide.update(sample).expect("headroom").detection.triggered)
            .collect();
        assert!(wide_triggers.contains(&true));
        for &sample in &burst {
            let update = narrow.update(sample).expect("saturating accepts");
            assert!(!update.detection.triggered);
            assert_eq!(update.detection.quality, Quality::Saturated);
        }

        // Resetting the detector ends the saturated episode, but the engine's saturated
        // observation counter stays visible.
        narrow.reset_detector();
        let mut fresh = ActivityDetector::<Checked, u32, i16>::new(config()).expect("detector");
        for &sample in &burst {
            let (update, exact) = (
                narrow.update(sample).expect("saturating accepts"),
                fresh.update(sample).expect("headroom"),
            );
            assert_eq!(update.detection.triggered, exact.triggered);
            assert_eq!(update.detection.quality, Quality::Complete);
        }
        assert_eq!(narrow.capture().counters().quality, Quality::Saturated);
        assert!(narrow.capture().counters().triggers > 0);
    }
}
