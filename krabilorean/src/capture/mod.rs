//! Event capture built on the numerical core (enabled by the default `capture` feature);
//! no module outside `capture` depends on it.

mod plan;
mod trigger;

pub use plan::CaptureThresholdPlan;
pub use trigger::{
    CaptureDecision, CaptureReasons, CaptureTrigger, CaptureTriggerConfig,
    CaptureTriggerDescriptor, CaptureTriggerSnapshot,
};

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
}
