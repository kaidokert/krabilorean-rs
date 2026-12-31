# 8. Dynamics and State Space

![Delay embedding of stuck, periodic, and noisy signals in 2D state space](../figures/dynamics.svg)

Plotting delayed pairs `(x_t, x_{t+τ})` (`DelayEmbeddingProfile::new(delay)`; `τ = 1` is shown above) turns a 1D time series into a trajectory in 2D state space: a stuck sensor collapses to a **point**, a repeating wave traces a **closed loop**, and unstructured noise fills a **cloud**.

- **Gaussian auto-mutual information (`GaussianMiProfile`)** — estimates lagged information `I(tau) = -0.5 * log2(1 - rho(tau)^2)` in base-2 bits (`U16F16`) under Gaussian assumptions and reports the first strict interior local minimum to guide delay selection. Both strong positive and strong negative correlations carry information.
- **Delay embedding (`DelayEmbeddingProfile`)** — characterizes successive Euclidean step distances along the embedded trajectory, including their distribution and zero-step counts.
- **Fluctuation crossover (`FluctuationCrossoverProfile`)** — fits two separate slopes (short- and long-timescale) and reports the split scale (also summarized in [Chapter 7](fractal.md)).

[Dynamics](https://docs.rs/krabilorean/latest/krabilorean/windowed/dynamics/index.html)
