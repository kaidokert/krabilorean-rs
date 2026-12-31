# 7. Scale and Fractal Features

![The original path and a path connecting alternate readings](../figures/higuchi.svg)

Taking every second sample starting at index 0 alternates `1, 5, 1, 5`; starting at index 1 sees only `3, 3, 3, 3`. **Higuchi dimension** averages normalized path lengths across offsets at each stride and fits across scales.

- **Katz & Petrosian dimensions** — path length vs maximum displacement (Katz); sign changes in successive differences (Petrosian).
- **DFA & Rescaled range (R/S)** — fluctuation growth after local detrending, and range-to-std Hurst scaling across block sizes.
- **Fluctuation crossover** — `FluctuationCrossoverProfile` fits two separate scaling slopes (short-scale vs. long-scale) and reports the crossover scale where behavior changes (e.g., high-frequency sensor noise giving way to slow thermal drift).
- **Sample entropy** — natural log ratio (in nats) of matching templates that still match when extended by one sample.

Inspect usable scales, match counts, and undefined results before interpreting short-window estimates.

[Fractal analysis](https://docs.rs/krabilorean/latest/krabilorean/windowed/fractal/index.html) · [Fluctuation crossover](https://docs.rs/krabilorean/latest/krabilorean/windowed/dynamics/struct.FluctuationCrossoverProfile.html)
