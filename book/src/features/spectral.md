# 6. Spectral Power

![A single peak at frequency bin four](../figures/power.svg)

With a rectangular window and mean removed, the repeating signal puts all energy in bin 4. At 80 Hz sampling, bin 4 is `4 × 80 / 16 = 20 Hz`.

- **Backends** — fixed-point `DirectDft` or `Radix2Fft` for power-of-two lengths 4..=128, with rectangular or periodic Hann windowing and DC keep/remove.
- **Non-DC summaries** — total and low-band power, dominant bin, median and roll-off bins, spectral centroid, spread, and entropy. Zero non-DC power reports an explicit undefined state.

[Spectral analysis](https://docs.rs/krabilorean/latest/krabilorean/windowed/spectral/index.html)
