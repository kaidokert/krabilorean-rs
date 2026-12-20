//! Zero-sized capture policies.

use crate::Quality;
use crate::policy::CounterWord;

/// Machine-readable overload behavior.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OverloadKind {
    /// Retain every ready bank and drop the new trigger.
    DropNewest,
    /// Replace the oldest ready bank.
    ReplaceOldest,
}

/// Policy used when every bank is occupied and a new trigger is accepted.
pub trait OverloadPolicy: super::sealed::OverloadPolicy + Copy + core::fmt::Debug + Eq {
    /// Whether the oldest ready bank may be replaced.
    #[doc(hidden)]
    const REPLACE_OLDEST: bool;
    /// Machine-readable policy identity.
    const KIND: OverloadKind;
    /// Type of [`CaptureCounters::replaced_ready`](super::CaptureCounters::replaced_ready): `C`
    /// when the policy can replace a ready bank, [`NotCounted`] when it cannot.
    type Replaced<C: CounterWord>: PolicyCount<C>;
    /// Type of [`CaptureCounters::dropped_no_bank`](super::CaptureCounters::dropped_no_bank): `C`
    /// when the policy can drop a trigger, [`NotCounted`] when it replaces a ready bank instead.
    type Dropped<C: CounterWord>: PolicyCount<C>;
}

/// Drop a new trigger when no free bank exists.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DropNewest;

impl super::sealed::OverloadPolicy for DropNewest {}

impl OverloadPolicy for DropNewest {
    const REPLACE_OLDEST: bool = false;
    const KIND: OverloadKind = OverloadKind::DropNewest;
    type Replaced<C: CounterWord> = NotCounted;
    type Dropped<C: CounterWord> = C;
}

/// Replace the oldest ready bank when no free bank exists.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReplaceOldest;

impl super::sealed::OverloadPolicy for ReplaceOldest {}

impl OverloadPolicy for ReplaceOldest {
    const REPLACE_OLDEST: bool = true;
    const KIND: OverloadKind = OverloadKind::ReplaceOldest;
    type Replaced<C: CounterWord> = C;
    type Dropped<C: CounterWord> = NotCounted;
}

/// Type-selected cooldown applied after a capture becomes ready.
pub trait CooldownPolicy: super::sealed::CooldownPolicy + Copy + core::fmt::Debug + Eq {
    /// Number of subsequent samples during which triggers are suppressed.
    const SAMPLES: u32;
    /// Type of [`CaptureCounters::suppressed_cooldown`](super::CaptureCounters::suppressed_cooldown):
    /// `C` when the policy has a cooldown, [`NotCounted`] when it has none.
    type Suppressed<C: CounterWord>: PolicyCount<C>;
}

/// Do not suppress triggers after a completed capture.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NoCooldown;

impl super::sealed::CooldownPolicy for NoCooldown {}

impl CooldownPolicy for NoCooldown {
    const SAMPLES: u32 = 0;
    type Suppressed<C: CounterWord> = NotCounted;
}

/// Suppress triggers for a compile-time number of subsequent samples.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FixedCooldown<const SAMPLES: u32>;

impl<const SAMPLES: u32> super::sealed::CooldownPolicy for FixedCooldown<SAMPLES> {}

impl<const SAMPLES: u32> CooldownPolicy for FixedCooldown<SAMPLES> {
    const SAMPLES: u32 = SAMPLES;
    type Suppressed<C: CounterWord> = C;
}

/// A capture counter a policy keeps in the counter word `C`, or [`NotCounted`].
pub trait PolicyCount<C>: super::sealed::PolicyCount<C> + Copy + core::fmt::Debug + Eq {
    /// The initial count.
    #[doc(hidden)]
    const ZERO: Self;
    /// Adds one, or marks `quality` saturated when the count is already at `C::MAX`.
    #[doc(hidden)]
    fn increment(&mut self, quality: &mut Quality);
}

impl<C: CounterWord> super::sealed::PolicyCount<C> for C {}

impl<C: CounterWord> PolicyCount<C> for C {
    const ZERO: Self = C::ZERO;

    fn increment(&mut self, quality: &mut Quality) {
        match self.checked_add(C::ONE) {
            Some(value) => *self = value,
            None => *quality = Quality::Saturated,
        }
    }
}

/// The field type of a counter the selected policy can never increment. It holds no state.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NotCounted;

impl<C> super::sealed::PolicyCount<C> for NotCounted {}

impl<C> PolicyCount<C> for NotCounted {
    const ZERO: Self = Self;

    fn increment(&mut self, _quality: &mut Quality) {}
}

#[cfg(test)]
mod tests {
    use super::{NotCounted, PolicyCount};
    use crate::Quality;

    #[test]
    fn policy_counts_increment_saturate_and_skip_not_counted() {
        let mut quality = Quality::Complete;
        let mut count: u8 = u8::MAX - 1;
        <u8 as PolicyCount<u8>>::increment(&mut count, &mut quality);
        assert_eq!((count, quality), (u8::MAX, Quality::Complete));
        <u8 as PolicyCount<u8>>::increment(&mut count, &mut quality);
        assert_eq!((count, quality), (u8::MAX, Quality::Saturated));

        let mut none = NotCounted;
        let mut untouched = Quality::Complete;
        <NotCounted as PolicyCount<u8>>::increment(&mut none, &mut untouched);
        assert_eq!((none, untouched), (NotCounted, Quality::Complete));
    }
}
