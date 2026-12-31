# Memory and Work Planning

Window dimensions, sample counts, state sizes (`size_of`), and complexity classes can be validated and inspected at compile time.

- **`duration_samples(duration_ms, sample_rate_hz)`** — converts real-world window durations to checked `NonZeroU32` sample counts in `const` contexts.
- **`servo_adaptive_plan::<...>()`** — validates a `ServoAdaptiveProfile` configuration and returns an `AdaptiveProfilePlan` with target-specific `state_bytes`, `maximum_updates_before_reset`, `lags`, `ordinal_samples`, `histogram_bins`, `centroids`, and `update` / `snapshot` complexity classes.
- **Windowed requirements** — profiles such as `GaussianMiProfile`, `DelayEmbeddingProfile`, `SpectralProfile`, and `FractalProfile` expose requirement structs reporting minimum lengths and workspace dimensions.
- **Shared intermediate artifacts** — `CenteredArtifact`, personality-specific centered artifacts (`BoundedCenteredArtifact64`, `LimbCenteredArtifact32`, `BlockCenteredArtifact32`), and retained-capture profiles compute one centered pass and reuse it across multiple windowed features.

```rust
use krabilorean::online::ExpandOnly;
use krabilorean::planning::{duration_samples, servo_adaptive_plan};
use krabilorean::policy::Checked;

// 25 ms at 4 kHz = 100 samples
let n = duration_samples(25, 4_000).unwrap();
assert_eq!(n.get(), 100);

// Validate and inspect an adaptive profile's RAM and work budget in const
const PLAN: krabilorean::planning::AdaptiveProfilePlan =
    match servo_adaptive_plan::<2, 8, 32, 4, 16, 8, Checked, ExpandOnly, i16>() {
        Ok(plan) => plan,
        Err(_) => panic!("invalid adaptive plan"),
    };

// Check that 8 adaptive profile channels fit in a 16 KiB state budget at compile time
// (covers profile state only; excludes any external rings or windowed workspaces).
const CHANNELS: usize = 8;
const BUDGET_BYTES: usize = 16 * 1024;
const _: () = assert!(PLAN.state_bytes.get() * CHANNELS <= BUDGET_BYTES);
assert_eq!(PLAN.histogram_bins.get(), 16);
```

[Planning API](https://docs.rs/krabilorean/latest/krabilorean/planning/index.html)
