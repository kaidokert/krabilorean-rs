# Hardware-Trip Capture Banks

Run locally:

```sh
cargo run -p krabilorean --example caller_trigger_capture
```

- Drives `OwnedCaptureEngine` directly from an application or hardware protection trip.
- Checks `TriggerDisposition::DroppedNoBank` when banks are full.
- Borrows `pre_trigger()`, `trigger_frame()`, and `post_trigger()` in place, then releases with `release_oldest()`.

```rust,ignore
type Capture = OwnedCaptureEngine<8, 8, 17, 1, DropNewest, NoCooldown, u32, u16>;

let mut capture = Capture::new(0);
for interval in intervals() {
    let update = capture.update(interval, protection_trips(interval));
    if update.trigger == TriggerDisposition::DroppedNoBank {
        return Err("the only bank was still held");
    }
}

let held = capture.oldest().ok_or("no capture is ready")?;
let before = held.pre_trigger().frames();
let after = held.post_trigger().frames();
let trip = *held.trigger_frame().ok_or("no trigger frame")?;
assert!(capture.release_oldest());
```

[Full source (`caller_trigger_capture.rs`)](https://github.com/kaidokert/krabilorean-rs/blob/main/krabilorean/examples/caller_trigger_capture.rs)
