# 5. Short Patterns and Motifs

![L H H H L forms LH, HH, HH and HL](../figures/motifs.svg)

Labeling values above `2` as `H` and the rest as `L`, the first five readings form four overlapping pairs: `LH`, `HH`, `HH`, `HL` — motif entropy **1.5 bits** (zero if all pairs were identical). The crate bins across the sample word's domain.

- **Motif entropy** — Shannon entropy of adjacent symbol pairs.
- **Transition structure** — stays, upward/downward moves, occupied edges, and most frequent edge.
- **Lagged mutual information** — how much knowing one symbol predicts the symbol *k* steps later.

[Symbol diagnostics](https://docs.rs/krabilorean/latest/krabilorean/windowed/diagnostic/index.html)
