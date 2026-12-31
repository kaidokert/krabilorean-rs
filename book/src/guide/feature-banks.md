# Multi-Channel Feature Banks

`FeatureBank` coordinates multiple channels over caller-owned ring storage (`[[S; CAPACITY]; CHANNELS]`), running cheap online updates every sample while caching slower rolling and periodic evaluations at per-channel cadences.

| Feature tier | Typical cadence | Mechanism |
| --- | --- | --- |
| Extrema and moments (plus any other configured online features) | Every sample | Online profile update |
| Rolling trend, crossings, and selected lags | Every *K* samples (`rolling_every`) | Shared ring, cached `Fresh<T>` / `Cached<T>` |
| Periodicity | Every *M* samples (`periodicity_every`) | Cached windowed reduction (`periodicity_every` must be a multiple of `rolling_every`) |
| Completed cycle summaries | Every *C* samples (`interval_every`) | `IntervalHistory` rotation |
| Waveform preservation | On trigger | External `capture` bank |

`FeatureBank::new` validates that `periodicity_every` is an integer multiple of `rolling_every` so periodicity reuses the rolling scalars just evaluated. Each channel tracks its own revision and configuration epoch. Cached outputs carry freshness metadata so downstream logic knows which sample revision produced a value. Changing channel settings at runtime via `BankReconfiguration` advances the channel's configuration epoch and invalidates stale cached results explicitly.

```rust
use core::num::NonZeroU32;
use krabilorean::feature_bank::derived::TailOutlierThresholds;
use krabilorean::feature_bank::distribution::NoDistribution;
use krabilorean::feature_bank::periodicity::NoPeriodicity;
use krabilorean::feature_bank::quantile::NoQuantiles;
use krabilorean::feature_bank::runtime::{ChannelConfig, FeatureBank};
use krabilorean::policy::Checked;
use krabilorean::profiles::core_merge_profile;

let one = NonZeroU32::MIN;
let cfg = ChannelConfig {
    channel_id: 1,
    horizons: [8],
    frame_every: one,
    interval_every: NonZeroU32::new(4).unwrap(),
    rolling_every: NonZeroU32::new(2).unwrap(),
    periodicity_every: NonZeroU32::new(4).unwrap(),
    rolling_threshold: 2_i16,
    selected_lags: [],
    tail_outliers: TailOutlierThresholds::new(-2, -1, 1, 2).unwrap(),
};

let mut storage = [[0_i16; 8]; 1];
let mut bank = FeatureBank::<_, _, 1, 8, 1, 1, 0, NoQuantiles, NoPeriodicity, i16>::new(
    &mut storage,
    [core_merge_profile::<Checked, i16>()],
    NoDistribution::<u32>::new(),
    [cfg],
)
.unwrap();

for (i, sample) in [1_i16, 3, 5, 3].into_iter().enumerate() {
    let frame = bank.update(0, sample).unwrap().unwrap();
    let expected_age = match i + 1 {
        1 => None,
        2 | 4 => Some(0), // freshly evaluated at rolling_every = 2
        3 => Some(1),     // cached from sample 2
        _ => unreachable!(),
    };
    assert_eq!(frame.rolling_scalars(0).map(|f| f.age_samples), expected_age);
}
```

[FeatureBank API](https://docs.rs/krabilorean/latest/krabilorean/feature_bank/index.html)
