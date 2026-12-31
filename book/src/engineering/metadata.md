# Feature Metadata and Provenance

Bare numeric values (`variance = 174`, `entropy = 2.71`, `dominant_bin = 8`) omit scale, window, and provenance. Online processors, windowed profiles, and capture, interval, rolling, and stratified types expose a `const fn descriptor()` describing their contract (`FeatureBank` does not):

| Metadata field | What it records |
| --- | --- |
| `History` | `Cumulative`, `ExponentiallyWeighted`, `RectangularWindow`, `DetectionEpisode`, `RecentWindow`, `CallerDefinedIntervals`, `ConfigurationEpoch` |
| `Representation` | Exact integer/ratio width, `SignedQ` / `UnsignedQ` fractional bits, `Count`, or `Finite<f32>` / `Finite<f64>` |
| `Complexity` | Coarse worst-case work class across update, merge, and snapshot (or `evaluate` for windowed profiles), readable at compile time (`Constant`, `LinearInSamples`, `SamplesTimesLags`, ...); use profile `requirements(...)` (e.g., `DiagnosticProfile::requirements(samples)`) for exact work budgeting |
| `Provenance` / `FieldUnit` | `Provenance` records source identity and revision; `FieldUnit` records the physical or dimensionless unit |

Serialization stays outside the crate; transmit descriptors on startup or schema negotiation so receivers can decode values unambiguously.

```rust
use krabilorean::metadata::{Complexity, History};
use krabilorean::online::RunningMoments;
use krabilorean::policy::Checked;

let moments = RunningMoments::<Checked, u32, i16>::new();
let desc = moments.descriptor();

assert_eq!(desc.history, History::Cumulative);
assert_eq!(desc.complexity, Complexity::Constant);
```

[Metadata API](https://docs.rs/krabilorean/latest/krabilorean/metadata/index.html)
