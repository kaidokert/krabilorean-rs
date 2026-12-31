# KrabiLorean

A 10 kHz motor-current channel produces 864 million 16-bit readings per day (~1.7 GB raw). `krabilorean` computes online and windowed time-series features where measurements arrive — `no_std`, no heap allocation, statically bounded memory.

![Three sensors with the same mean: stuck, oscillating, and rising](figures/three-sensors.svg)

| Sensor | Samples | Mean | Variance | Total absolute change |
| --- | --- | ---: | ---: | ---: |
| A | `3, 3, 3, 3, 3, 3, 3, 3` | 3 | 0 | **0** |
| B | `1, 3, 5, 3, 1, 3, 5, 3` | 3 | 2 | **14** |
| C | `1, 1, 3, 3, 3, 3, 5, 5` | 3 | 2 | **4** |

All three share the same mean. B and C also have the same variance and histogram; only sample order differs. Summing absolute differences between consecutive readings separates all three in one pass (`0`, `14`, and `4`) without retaining history.

## Feature map

| Question | Start with |
| --- | --- |
| What is normal? | [1. Level and Spread](features/level-and-spread.md) |
| How often do extremes occur? | [2. Distributions and Quantiles](features/distributions.md) |
| Is it drifting, crossing, or spiking? | [3. Changes, Crossings, and Runs](features/changes-and-runs.md) |
| Does it repeat? | [4. Periodicity and Lag Correlation](features/periodicity.md) |
| How predictable is the pattern? | [5. Short Patterns and Motifs](features/motifs.md) |
| At which frequencies? | [6. Spectral Power](features/spectral.md) |
| Does roughness change across scales? | [7. Scale and Fractal Features](features/fractal.md) |
| What does its state-space path look like? | [8. Dynamics and State Space](features/dynamics.md) |
| What happened around a fault? | [Hardware-Trip Capture Banks](examples/caller-capture.md) |

## What the caller chooses

| Axis | Examples | Reference |
| --- | --- | --- |
| **Feature** | Moments, histograms, crossings, spectrum, dynamics | [Feature Field Guide](features/level-and-spread.md) |
| **History** | Since reset, last *N* samples, completed cycles, triggered bank | [Choosing a History Model](guide/histories.md) |
| **Cadence** | Every sample, periodic, on demand, on trigger | [Multi-Channel Feature Banks](guide/feature-banks.md) |
| **Arithmetic & policy** | Sample word, overflow policy, and arithmetic personality (`feature_bank` periodicity and `windowed::dynamics`) | [Engineering Guide](guide/sample-types.md) |

![Crate dataflow from samples through online, rolling, windowed, and capture modules to snapshots](figures/architecture.svg)

## Quick start

```rust
use krabilorean::policy::Checked;
use krabilorean::profiles::core_merge_profile;

let mut stats = core_merge_profile::<Checked, i16>();
for sample in [1, 3, 5, 3, 1, 3, 5, 3] {
    stats.update(sample).unwrap();
}

let snap = stats.snapshot();
let extrema = snap.extrema.unwrap();
let moments = snap.moments.unwrap();
assert_eq!((extrema.minimum, extrema.maximum), (1, 5));
assert_eq!((moments.samples.get(), moments.sum), (8, 24));
assert_eq!(snap.difference.unwrap().absolute_sum, 14);
```

Six views of sensor B:

![Six ways to read a repeating signal, from its mean to paths at different scales](figures/overview.svg)

- [API reference (docs.rs)](https://docs.rs/krabilorean)
- [Examples gallery](examples/index.md)
