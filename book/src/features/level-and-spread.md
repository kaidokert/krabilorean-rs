# 1. Level and Spread

![Two cycles balance around a mean of three](../figures/mean.svg)

Both **1, 3, 5, 3** and a stuck **3, 3, 3, 3** have mean 3. The repeating signal has population variance 2 (squared distances 4, 0, 4, 0); the stuck one has variance 0.

- **Extrema and moments** — min, max, count, sum, sum of squares, exact rational mean, and population variance. Higher moments add cube/fourth-power sums, skewness, and excess kurtosis.
- **EWMA and EW variance** — recent readings carry more weight for tracking a drifting baseline.
- **Rolling linear trend** — fits slope (change per sample) and intercept over a sliding horizon.

[Online](https://docs.rs/krabilorean/latest/krabilorean/online/index.html) · [Rolling](https://docs.rs/krabilorean/latest/krabilorean/rolling/index.html)
