# 3. Changes, Crossings, and Runs

![Two highlighted stretches each contain three samples above two](../figures/runs.svg)

At threshold `2`, the first nine readings cross up twice and down twice; each high run lasts 3 samples. A reading equal to the threshold ends a high run (crossings treat equality as the high side).

- **Successive differences** — total and mean absolute step size (`2` here), plus strict pNN-style change rate.
- **Crossings and runs** — rising/falling crossings, initial/current/longest high runs, longest stretch above window mean, and longest decreasing run.
- **Time reversal asymmetry** — mean cubed signed step; flips sign when the sequence is reversed.
- **Ordinal drift and transients** — compares short/long rise-fall-tie balance or residuals against an adaptive threshold; feeds `CaptureTrigger`.
- **Outlier timing and local forecast error** — positive/negative outlier spacing and linear extrapolation error from the last two points.

[Window shape](https://docs.rs/krabilorean/latest/krabilorean/windowed/shape/index.html) · [Diagnostics](https://docs.rs/krabilorean/latest/krabilorean/windowed/diagnostic/index.html) · [Adaptive](https://docs.rs/krabilorean/latest/krabilorean/online/index.html) · [Capture](https://docs.rs/krabilorean/latest/krabilorean/capture/index.html)
