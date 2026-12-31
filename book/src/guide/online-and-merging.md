# Online Streaming, Composition, and Merging

Every online estimator takes one sample at a time in bounded space. Compose multiple estimators into one pass with [`OnlineBuilder`](https://docs.rs/krabilorean/latest/krabilorean/online/struct.OnlineBuilder.html), and append consecutive segments in order with [`MergeableOnline`](https://docs.rs/krabilorean/latest/krabilorean/online/trait.MergeableOnline.html) (order-sensitive estimators like crossings and runs require consecutive segments in chronological order).

## Compose into one pass

```rust
use krabilorean::{online::OnlineBuilder, policy::Checked};

let mut proc = OnlineBuilder::<i16>::new()
    .extrema::<Checked, u32>()
    .moments::<Checked, u32>()
    .build();

for x in [1, 3, 5, 3] {
    proc.update(x).unwrap();
}

let snap = proc.snapshot();
assert_eq!(snap.extrema.unwrap().maximum, 5);
assert_eq!(snap.moments.unwrap().sum, 12);
```

## Merge two streams

```rust
use krabilorean::{online::RunningMoments, policy::Checked};

let mut a = RunningMoments::<Checked, u32, i16>::new();
let mut b = RunningMoments::<Checked, u32, i16>::new();
for x in [1, 3] { a.update(x).unwrap(); }
for x in [5, 3] { b.update(x).unwrap(); }

a.merge(&b).unwrap();
assert_eq!(a.snapshot().unwrap().sum, 12);
```

Exponentially weighted, transient, ordinal-drift, and P² processors depend on arrival order, so they do not merge. An `AdaptiveProcessor` is mergeable only when all of its slots are, so `ServoAdaptiveProfile`, which contains them, cannot be placed in `IntervalHistory`.

## Intervals and strata

- **`IntervalHistory`** rotates a mergeable processor across fixed or caller-triggered boundaries and retains the last `N` completed intervals.
- **`Stratified`** maintains independent mergeable processors per group ID or key range (e.g., operating modes or phase bins).

[Online](https://docs.rs/krabilorean/latest/krabilorean/online/index.html) · [Intervals](https://docs.rs/krabilorean/latest/krabilorean/interval/index.html) · [Stratified](https://docs.rs/krabilorean/latest/krabilorean/stratified/index.html)
