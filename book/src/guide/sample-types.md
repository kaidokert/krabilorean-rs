# Sample Types and Policies

## Sample types

| Type | Trait | Supported families |
|---|---|---|
| `i8`, `u8`, `i16`, `u16`, `i32`, `u32` | `SampleWord` | Arithmetic, histogram, rolling, and windowed families (check profile bounds; e.g. `SpectralProfile` accepts 8- and 16-bit integers) |
| `const_fixed::FixedI8/16/32`, `FixedU8/16/32` | `SampleWord` | Arithmetic, histogram, rolling, and windowed families (subject to each profile's word bounds) |
| `float::Finite<f32>`, `Finite<f64>` | `SampleValue` | Order/equality estimators (`Extrema`, crossings, runs, categorical, heavy hitters, ordinal drift) and `CaptureEngine` frames |

Raw `f32` and `f64` allow `NaN` and infinities, which break total ordering (`Ord`) and equality (`Eq`). `Finite<T>` rejects `NaN` and `±infinity` once at the boundary and canonicalizes `-0.0` to `+0.0`, so estimators stay panic-free and deterministic. Across integer, fixed-point, and `Finite<T>` inputs, features operate on raw-scale samples rather than z-normalizing each window, preserving physical magnitude and operating range.

```rust
use krabilorean::float::Finite;
use krabilorean::online::Extrema;
use krabilorean::policy::Checked;

let mut extrema = Extrema::<Checked, u32, Finite<f32>>::new();
for raw in [9.7_f32, 9.9, f32::NAN, 9.6, 10.2] {
    if let Some(sample) = Finite::new(raw) {
        extrema.update(sample).unwrap();
    }
}
let snap = extrema.snapshot().unwrap();
assert_eq!((snap.minimum.get(), snap.maximum.get()), (9.6, 10.2));
```

## Overflow policies

- **`Checked`** — computes prospective state first; returns `Err(Error::Overflow)` and leaves state bit-identical on failure.
- **`Saturating`** — clamps at the counter/accumulator limit and sets `Quality::Saturated` in snapshots (some derived outputs, such as skewness, become `None` once saturated).

## Quality

`Quality` tracks saturation and bounded approximation as two independent flags: `Complete`, `Saturated`, `Approximate`, or `ApproximateSaturated`. A result from block-scaled arithmetic or a rank sketch can be `Approximate` without saturating, or `ApproximateSaturated` if both occur.

[Sample traits](https://docs.rs/krabilorean/latest/krabilorean/sample/index.html) · [Float wrapper](https://docs.rs/krabilorean/latest/krabilorean/float/index.html) · [Policies](https://docs.rs/krabilorean/latest/krabilorean/policy/index.html)
