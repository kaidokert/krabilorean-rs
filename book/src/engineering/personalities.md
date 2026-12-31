# Arithmetic Personalities

Arithmetic personalities apply to `feature_bank` periodicity and `windowed::dynamics`, where sample type, arithmetic personality, and overflow policy are configured independently:

| Axis | Controls |
| --- | --- |
| [Sample type](../guide/sample-types.md) | Incoming measurement representation |
| **Arithmetic personality** | Register width and exact vs. block-scaled accumulation |
| [Overflow policy](../guide/sample-types.md) | Behavior at accumulator limits |

Personalities select primitive instruction width and exact vs. block-scaled accumulation at compile time:

| Personality | Exact? | Widest primitive | Typical target |
| --- | --- | ---: | --- |
| `WideExact` | Yes | 128-bit | 64-bit hosts or unconstrained targets |
| `BoundedExact64<MAX_SAMPLES>` | Yes | 64-bit | 32/64-bit MCUs with a known sample-count envelope |
| `LimbExact32` | Yes | 32-bit | Small 32-bit MCUs avoiding 64-bit runtime helpers |
| `BlockScaled32<BITS, R>` | Bounded loss | 32-bit | 32-bit MCUs trading explicit precision (`BinaryErrorBound32`) for speed |

```rust
use krabilorean::personality::{BlockScaled32, BoundedExact64, LimbExact32, WideExact};

assert!(WideExact::descriptor().exact);
assert_eq!(BoundedExact64::<1024>::maximum_samples(), 1024);
assert_eq!(LimbExact32::descriptor().widest_primitive_bits, 32);
assert!(!BlockScaled32::<12>::descriptor().exact);
```

[Personality API](https://docs.rs/krabilorean/latest/krabilorean/personality/index.html)
