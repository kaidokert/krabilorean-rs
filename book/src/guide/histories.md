# Choosing a History Model

| Question | Model | Notes |
|---|---|---|
| What happened since reset? | [Online](https://docs.rs/krabilorean/latest/krabilorean/online/index.html) / [Profiles](https://docs.rs/krabilorean/latest/krabilorean/profiles/index.html) | Bounded per-sample update and sufficient state. |
| What happened in the last *N* samples? | [Rolling](https://docs.rs/krabilorean/latest/krabilorean/rolling/index.html) | One ring shared across horizons; eager or deferred evaluation. |
| What happened in recent completed cycles? | [IntervalHistory](https://docs.rs/krabilorean/latest/krabilorean/interval/index.html) | Rotates mergeable summaries at caller-chosen boundaries. |
| How do operating modes compare? | [Stratified](https://docs.rs/krabilorean/latest/krabilorean/stratified/index.html) | Separate accumulators per group ID or key band. |
| What is in this stable buffer? | [Windowed](https://docs.rs/krabilorean/latest/krabilorean/windowed/index.html) | Exact characterization over a caller-owned `SampleView` + workspace. |
| How do I coordinate multiple channels? | [FeatureBank](https://docs.rs/krabilorean/latest/krabilorean/feature_bank/index.html) | Coordinates histories and cached windowed features across channels. |
| How do I freeze samples around an event? | [Capture](https://docs.rs/krabilorean/latest/krabilorean/capture/index.html) | Bounded pre/post-trigger banks, detectors, and `TimeGate` cooldowns (`capture` feature). |

Check each profile's workspace requirements, `Quality`, and undefined states before acting on an output — an unavailable estimate is distinct from zero.
