# krabilorean-rs

[![crate](https://img.shields.io/crates/v/krabilorean.svg)](https://crates.io/crates/krabilorean)
[![documentation](https://docs.rs/krabilorean/badge.svg)](https://docs.rs/krabilorean/)
[![Rust](https://github.com/kaidokert/krabilorean-rs/actions/workflows/rust.yml/badge.svg)](https://github.com/kaidokert/krabilorean-rs/actions/workflows/rust.yml)
[![Coverage Status](https://coveralls.io/repos/github/kaidokert/krabilorean-rs/badge.svg?branch=main)](https://coveralls.io/github/kaidokert/krabilorean-rs?branch=main)


Online and windowed time-series statistics and feature extraction (`no_std`, no heap, suitable for embedded systems).

Most algorithms accept integer samples (`i8`/`u8` through `i32`/`u32`), fixed-point via [`const-fixed`](https://crates.io/crates/const-fixed), and floating-point via `float::Finite<T>` for order-only estimators.

- **Online:** extrema, running moments, EWMA/EW variance, linear and power-of-two histograms, categorical/heavy-hitter counts, quantiles, threshold crossings and runs, transients, and lag correlations.
- **Windowed & rolling:** exact rolling windows, shape and diagnostic features, autocorrelation, spectral (DFT/FFT), fractal, and dynamics features.
- **Capture:** bounded pre/post-trigger banks, activity detectors, and time-gated cooldowns.

Simple example that tracks a linear histogram of `u16` samples, online:

```rust
use krabilorean::{histogram::HistogramBounds, online::LinearHistogram, policy::Checked};

// 8 bins over 0..=4095 (e.g. a 12-bit ADC), with u32 counters.
let bounds = HistogramBounds::new(0_u16, 4095).unwrap();
let mut hist = LinearHistogram::<8, Checked, u32, _>::new(bounds);

for sample in [500, 1200, 1250, 4095, 5000] {
    hist.update(sample).unwrap();
}

let snap = hist.snapshot();
assert_eq!(snap.counts, &[1, 0, 2, 0, 0, 0, 0, 1]);
assert_eq!(snap.above, 1);
```

For more, see the [field guide](https://kaidokert.github.io/krabilorean-rs/), [crate reference docs](https://docs.rs/krabilorean), and [the examples](https://github.com/kaidokert/krabilorean-rs/tree/main/krabilorean/examples).

Feature design takes inspiration from [TSFEL](https://github.com/fraunhoferportugal/tsfel), [OnlineStats.jl](https://github.com/joshday/OnlineStats.jl), and [aeon](https://www.aeon-toolkit.org).

## License

Apache 2.0; see [`LICENSE`](LICENSE) for details.
