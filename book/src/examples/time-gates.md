# Time-Gated Cooldowns and Budgets

Run locally:

```sh
cargo run -p krabilorean --example time_gates
```

- Keeps sample-count warm-up in `ActivityDetector` while enforcing wall-clock capture cooldowns, publish budgets, and send-retry throttling with `TimeGate`.
- Uses two-phase `begin` / `commit` / `abort` so dropped captures and failed sends leave the budget intact, while `retry_gate.try_spend` still rate-limits failed attempts.
- Handles `u32` millisecond clock rollover and backward-time rejection.

```rust,ignore
if self.publish_gate.begin(now_ms)? != GateDecision::Granted {
    return Ok(());
}
if self.retry_gate.try_spend(now_ms)? != GateDecision::Granted {
    self.publish_gate.abort()?;
    return Ok(());
}
if send(&capture) {
    self.publish_gate.commit(now_ms)?;
    self.capture.release_oldest();
} else {
    self.publish_gate.abort()?;
}
```

[Full source (`time_gates.rs`)](https://github.com/kaidokert/krabilorean-rs/blob/main/krabilorean/examples/time_gates.rs)
