# 2. Distributions and Quantiles

![One 1, two 3s, and one 5 form a bar chart with mode 3](../figures/distributions.svg)

One cycle of **1, 3, 5, 3** has one `1`, two `3`s, and one `5` (mode `3`). Shuffling destroys the rhythm while leaving the distribution identical.

- **Histograms** — fixed linear buckets (with explicit `below`/`above` counts) or power-of-two buckets; retunable histograms change bounds between epochs; centroid histograms summarize clusters with weighted centers. `feature_bank::distribution::SparseHistogram` provides a sparse option inside a `FeatureBank` when a wide domain has few occupied bins.
- **Observed-range modes** — `DataRangeModes` bins a window into 5 or 10 equal intervals across its own observed `[min, max]` range to locate modal concentration.
- **Categories and heavy hitters** — exact table when distinct keys fit; heavy hitters track frequent candidates with a count error bound and guaranteed-mode flag.
- **Quantiles** — P² estimates a single quantile with five markers; the feature bank's rank sketch returns an interval, midpoint, and error bound.
- **Derived summaries** — occupancy, mode, entropy in bits, and conservative tail/outlier bounds.

[Distribution](https://docs.rs/krabilorean/latest/krabilorean/distribution/index.html) · [Rank sketch](https://docs.rs/krabilorean/latest/krabilorean/feature_bank/quantile/index.html) · [Derived features](https://docs.rs/krabilorean/latest/krabilorean/feature_bank/derived/index.html)
