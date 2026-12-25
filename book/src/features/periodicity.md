# 4. Periodicity and Lag Correlation

![Two copies shifted by four samples align at every point](../figures/lag.svg)

Shifting by 4 aligns all twelve overlapping samples; shifting by 2 swaps peaks and troughs — making lag 4 a candidate period.

- **Online lag correlations** — paired moments and correlation at configured offsets.
- **Window autocorrelation** — `BasicProfile` returns the configured lag prefix, first non-positive lag, and first local minimum; `CompactProfile` and rolling horizons evaluate selected lags only. Constant windows return an explicit zero-variance state.
- **Periodicity** — searches a configured lag range for the strongest positive peak and first local maximum with an optional harmonic check.

[Lag correlations](https://docs.rs/krabilorean/latest/krabilorean/online/struct.LagCorrelations.html) · [Windowed](https://docs.rs/krabilorean/latest/krabilorean/windowed/index.html) · [Periodicity](https://docs.rs/krabilorean/latest/krabilorean/feature_bank/periodicity/index.html)
