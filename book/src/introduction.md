# KrabiLorean

A sensor reports **1, 3, 5, 3** over and over. Its average is 3. A sensor stuck at 3 has the same average. Which features tell them apart?

![Six ways to read a repeating signal, from its mean to paths at different scales](figures/overview.svg)

`krabilorean` computes online and windowed time-series statistics with bounded storage, `no_std`, and no heap allocation.

## Quick start

```rust
use krabilorean::{histogram::HistogramBounds, online::LinearHistogram, policy::Checked};

let bounds = HistogramBounds::new(0_u16, 4095).unwrap();
let mut hist = LinearHistogram::<8, Checked, u32, _>::new(bounds);

for sample in [500, 1200, 1250, 4095, 5000] {
    hist.update(sample).unwrap();
}

let snap = hist.snapshot();
assert_eq!(snap.counts, &[1, 0, 2, 0, 0, 0, 0, 1]);
assert_eq!(snap.above, 1);
```

- [API reference (docs.rs)](https://docs.rs/krabilorean)
- [Examples gallery](examples/index.md)
- [Feature field guide](features/level-and-spread.md)
