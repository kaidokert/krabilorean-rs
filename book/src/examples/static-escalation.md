# Static Multi-Signal Escalation

Run locally:

```sh
cargo run -p krabilorean --example static_escalation
```

- Evaluates a multi-signal aggregate (three directional `TransientIndicator` detectors, three `OwnedCaptureEngine`s, a `CompactProfile`, and one shared `CompactWorkspace`) inside a `static` initializer.
- Rejects invalid configuration dimensions at compile time via `const { ... }`.
- Analyzes completed capture banks in place with the shared windowed workspace.

```rust,ignore
static ESCALATION: Mutex<Escalation> = Mutex::new(
    const {
        match Escalation::new(CONFIG) {
            Ok(state) => state,
            Err(_) => panic!("invalid static escalation"),
        }
    },
);
```

Firmware replaces `std::sync::Mutex` with its own interrupt-safe container (such as `cortex_m::interrupt::Mutex<RefCell<_>>`).

[Full source (`static_escalation.rs`)](https://github.com/kaidokert/krabilorean-rs/blob/main/krabilorean/examples/static_escalation.rs)
