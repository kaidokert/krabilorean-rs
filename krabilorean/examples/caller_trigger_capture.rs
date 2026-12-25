//! Freeze the samples around an event the application already detects, with no detector.
//!
//! A motor controller keeps the last 8 commutation intervals. When its protection logic trips,
//! the interval that tripped it and the 8 after it are frozen in a bank. The bank is read only
//! after the motor stops, then released for the next event.

use krabilorean::capture::{DropNewest, NoCooldown, OwnedCaptureEngine, TriggerDisposition};

/// 8 intervals before the trip, the trip interval, 8 after, one bank, `u32` counters.
type Capture = OwnedCaptureEngine<8, 8, 17, 1, DropNewest, NoCooldown, u32, u16>;

/// Commutation intervals in timer ticks: steady at 1,000, then a desync at step 40.
fn intervals() -> impl Iterator<Item = u16> {
    (0_u16..64).map(|step| match step {
        40 => 2_600,
        41..=48 => 1_000 + 100 * (step - 40),
        _ => 1_000 + step % 3,
    })
}

/// The application's own protection condition: an interval far above nominal.
fn protection_trips(interval: u16) -> bool {
    interval > 2_000
}

fn run() -> Result<(), &'static str> {
    let mut capture = Capture::new(0);
    for interval in intervals() {
        let update = capture.update(interval, protection_trips(interval));
        if update.trigger == TriggerDisposition::DroppedNoBank {
            return Err("the only bank was still held");
        }
    }

    // The motor has stopped: read the held bank. `oldest` borrows it in place.
    let held = capture.oldest().ok_or("no capture is ready")?;
    let before = held.pre_trigger().frames();
    let after = held.post_trigger().frames();
    let trip = *held.trigger_frame().ok_or("no trigger frame")?;
    println!("before the trip: {before:?}");
    println!("trip interval: {trip}");
    println!("after the trip: {after:?}");
    let all: Vec<u16> = intervals().collect();
    if before != &all[32..40] || after != &all[41..49] || trip != 2_600 {
        return Err("the capture does not hold 8 + 1 + 8 intervals around the trip");
    }

    if !capture.release_oldest() || capture.ready_banks() != 0 {
        return Err("the bank was not released");
    }
    Ok(())
}

fn main() {
    if let Err(message) = run() {
        eprintln!("{message}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_trip_freezes_eight_intervals_on_each_side() {
        assert_eq!(run(), Ok(()));
    }

    #[test]
    fn a_second_trip_is_dropped_while_the_bank_is_held() {
        let mut capture = Capture::new(0);
        for interval in intervals() {
            capture.update(interval, protection_trips(interval));
        }
        assert_eq!(capture.ready_banks(), 1);
        let update = capture.update(3_000, true);
        assert_eq!(update.trigger, TriggerDisposition::DroppedNoBank);
        let held = capture.oldest().expect("the first capture is still held");
        assert_eq!(held.trigger_frame(), Some(&2_600));
    }
}
