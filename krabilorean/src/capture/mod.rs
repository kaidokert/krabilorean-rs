//! Bounded event detection and pre/post-trigger capture built on the numerical core
//! (enabled by the default `capture` feature); no module outside `capture` depends on it.

mod detector;
mod engine;
mod gate;
mod plan;
mod policy;
mod trigger;

pub use detector::{
    ActivityDetector, DetectedCapture, DetectionConfig, DetectionDescriptor, DetectionSnapshot,
    ONLINE_ACTIVITY_DETECTOR, PipelineUpdate, activity_detector_descriptor,
};
pub use engine::{
    CaptureCounters, CaptureDescriptor, CaptureEngine, CaptureRequirements, CaptureUpdate,
    CaptureView, ChannelView, CompletedCapture, OwnedCaptureEngine, TriggerDisposition,
    capture_capacities_are_valid,
};
pub use gate::{
    GateCounters, GateDecision, GateError, GateStatus, MAX_TIME_STEP_TICKS, TimeGate,
    TimeGateConfig,
};
pub use plan::CaptureThresholdPlan;
pub use policy::{
    CooldownPolicy, DropNewest, FixedCooldown, NoCooldown, NotCounted, OverloadKind,
    OverloadPolicy, PolicyCount, ReplaceOldest,
};
pub use trigger::{
    CaptureDecision, CaptureReasons, CaptureTrigger, CaptureTriggerConfig,
    CaptureTriggerDescriptor, CaptureTriggerSnapshot,
};

mod sealed {
    pub trait OverloadPolicy {}
    pub trait CooldownPolicy {}
    pub trait PolicyCount<C> {}
}

#[doc(hidden)]
pub mod __compile_fail_doctests {
    //! ```compile_fail,E0080
    //! use krabilorean::arithmetic::NearestTiesAway;
    //! use krabilorean::capture::{CaptureTrigger, CaptureTriggerConfig};
    //! use krabilorean::online::TransientConfig;
    //! use krabilorean::policy::Checked;
    //! let cfg = CaptureTriggerConfig::new(1, 1, TransientConfig::new(3, 512).unwrap());
    //! let _ = CaptureTrigger::<2, 8, 8, _, NearestTiesAway, Checked, u32, i16>::new(cfg);
    //! ```
    //!
    //! ```compile_fail,E0599
    //! use krabilorean::arithmetic::NearestTiesAway;
    //! use krabilorean::capture::{CaptureTrigger, CaptureTriggerConfig};
    //! use krabilorean::float::Finite;
    //! use krabilorean::online::TransientConfig;
    //! use krabilorean::policy::Checked;
    //! let cfg = CaptureTriggerConfig::new(1, 1, TransientConfig::new(2, 256).unwrap());
    //! let _ = CaptureTrigger::<4, 2, 4, _, NearestTiesAway, Checked, u32, Finite<f32>>::new(cfg);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use core::num::NonZeroU32;
    //! use krabilorean::capture::{ActivityDetector, DetectionConfig};
    //! use krabilorean::policy::Checked;
    //! let one = NonZeroU32::MIN;
    //! let config = DetectionConfig::new(5_i16, 4, one, one, one);
    //! let _ = ActivityDetector::<Checked, u64, i16>::new(config);
    //! ```
    //!
    //! ```compile_fail,E0716
    //! use std::sync::Mutex;
    //! use krabilorean::capture::{CaptureEngine, DropNewest, NoCooldown};
    //! type Engine = CaptureEngine<'static, 3, 2, 6, 2, DropNewest, NoCooldown, u64, i16>;
    //! static ENGINE: Mutex<Engine> =
    //!     Mutex::new(Engine::new(&mut [0; 3], &mut [[0; 6]; 2]));
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::capture::{CaptureEngine, DropNewest, NoCooldown};
    //! const _: () = {
    //!     let mut pre = [0_i16; 3];
    //!     let mut banks = [[0_i16; 5]; 2];
    //!     let engine = CaptureEngine::<3, 2, 5, 2, DropNewest, NoCooldown, u64, i16>::new(
    //!         &mut pre, &mut banks,
    //!     );
    //!     core::mem::forget(engine);
    //! };
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::capture::{DropNewest, NoCooldown, OwnedCaptureEngine};
    //! static BAD: OwnedCaptureEngine<15, 16, 31, 2, DropNewest, NoCooldown, u64, i16> =
    //!     OwnedCaptureEngine::new(0);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::capture::{DropNewest, NoCooldown, OwnedCaptureEngine};
    //! static BAD: OwnedCaptureEngine<15, 16, 33, 2, DropNewest, NoCooldown, u64, i16> =
    //!     OwnedCaptureEngine::new(0);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use krabilorean::capture::{DropNewest, NoCooldown, OwnedCaptureEngine};
    //! static BAD: OwnedCaptureEngine<15, 16, 32, 0, DropNewest, NoCooldown, u64, i16> =
    //!     OwnedCaptureEngine::new(0);
    //! ```
    //!
    //! ```compile_fail,E0080
    //! use core::num::NonZeroU32;
    //! use krabilorean::capture::{DetectedCapture, DetectionConfig, DropNewest, NoCooldown};
    //! use krabilorean::policy::Checked;
    //! let cfg = DetectionConfig::new(5_i16, 4, NonZeroU32::MIN, NonZeroU32::MIN, NonZeroU32::MIN);
    //! let mut pre = [0_i16; 2];
    //! let mut banks = [[0_i16; 3]; 1];
    //! let _ = DetectedCapture::<2, 1, 3, 1, Checked, u8, DropNewest, NoCooldown, u8, i16, i16>::new(
    //!     cfg, &mut pre, &mut banks,
    //! );
    //! ```
}
