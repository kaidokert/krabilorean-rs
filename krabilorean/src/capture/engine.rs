use core::mem::size_of;
use core::num::NonZeroUsize;

use crate::policy::CounterWord;
use crate::view::SampleView;
use crate::{Error, Quality};

#[cfg(doc)]
use super::policy::NotCounted;
use super::policy::{CooldownPolicy, OverloadKind, OverloadPolicy, PolicyCount};

/// Returns whether capture capacities describe `PRE + trigger + POST` samples and at least one
/// bank.
pub const fn capture_capacities_are_valid<
    const PRE: usize,
    const POST: usize,
    const CAPTURE: usize,
    const BANKS: usize,
>() -> bool {
    if BANKS == 0 || CAPTURE == 0 {
        return false;
    }
    let with_trigger = match PRE.checked_add(1) {
        Some(value) => value,
        None => return false,
    };
    match with_trigger.checked_add(POST) {
        Some(value) => value == CAPTURE,
        None => false,
    }
}

/// Complete normative capture configuration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CaptureDescriptor {
    /// Stable semantic identity of the ring-and-bank state machine and counter word (frame layout
    /// is reported separately by [`CaptureRequirements`]).
    pub id: &'static str,
    /// Maximum samples preceding a trigger.
    pub pre_samples: usize,
    /// Exact samples following a trigger.
    pub post_samples: usize,
    /// Per-bank capacity, equal to pre plus trigger plus post.
    pub capture_samples: usize,
    /// Number of capture banks.
    pub banks: usize,
    /// Full-bank behavior.
    pub overload: OverloadKind,
    /// Subsequent samples suppressing triggers after completion.
    pub cooldown_samples: u32,
}

/// Static storage and bounded-work requirements for one capture instantiation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CaptureRequirements {
    /// Rolling pre-trigger bytes: caller-owned for [`CaptureEngine`], inline for
    /// [`OwnedCaptureEngine`].
    pub pretrigger_bytes: usize,
    /// Capture-bank bytes: caller-owned for [`CaptureEngine`], inline for
    /// [`OwnedCaptureEngine`].
    pub bank_bytes: usize,
    /// Engine bookkeeping bytes, excluding pre-trigger and bank sample storage. For
    /// [`CaptureEngine`] this includes its two storage references.
    pub engine_bytes: usize,
    /// Complete `size_of` of the engine value. It equals `engine_bytes` for [`CaptureEngine`] and
    /// includes the inline sample storage for [`OwnedCaptureEngine`].
    pub instance_bytes: usize,
    /// Borrowed completed-view bytes.
    pub completed_view_bytes: usize,
    /// Maximum samples copied when accepting a trigger.
    pub maximum_trigger_sample_writes: usize,
    /// Maximum bank metadata entries inspected when seeking a free bank.
    pub maximum_bank_scan: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BankState {
    Free,
    Capturing,
    Ready,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct BankMeta {
    state: BankState,
    len: usize,
    trigger_index: usize,
}

impl BankMeta {
    const FREE: Self = Self {
        state: BankState::Free,
        len: 0,
        trigger_index: 0,
    };
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ActiveCapture {
    bank: usize,
    next: usize,
    // Zero-post captures complete immediately, so an active capture always has `remaining_post >= 1`.
    remaining_post: NonZeroUsize,
}

/// Whether a capture is collecting post-trigger samples, or the cooldown left when none is. A
/// capture starts only when the cooldown is 0 and arms it as it completes, so the two never
/// coexist, and the counter shares the space of the capture's fields.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Phase {
    Idle { cooldown_remaining: u32 },
    Active(ActiveCapture),
}

impl Phase {
    const IDLE: Self = Self::Idle {
        cooldown_remaining: 0,
    };
}

// The idle counter fits beside `remaining_post`, whose niche encodes `Idle`.
const _: () = assert!(size_of::<Phase>() == size_of::<ActiveCapture>());

/// How one asserted trigger was handled.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TriggerDisposition {
    /// No trigger was asserted for this sample.
    None,
    /// A free bank accepted the trigger.
    Accepted,
    /// The oldest ready bank was replaced and accepted the trigger.
    ReplacedOldest,
    /// A capture was already collecting post-trigger samples.
    SuppressedActive,
    /// The configured post-completion cooldown was active.
    SuppressedCooldown,
    /// Every bank was occupied and the overload policy retained existing captures.
    DroppedNoBank,
}

/// Result of one capture-engine sample update.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CaptureUpdate {
    /// Disposition of an asserted trigger.
    pub trigger: TriggerDisposition,
    /// Bank that became ready on this sample, if any.
    pub completed_bank: Option<usize>,
    /// Number of ready banks after the update.
    pub ready_banks: usize,
    /// Whether a bank is collecting post-trigger samples.
    pub capturing: bool,
    /// Remaining subsequent samples subject to cooldown.
    pub cooldown_remaining: u32,
}

/// Saturating, explicitly qualified operational accounting in the counter word `C`.
///
/// The overload policy `O` and cooldown policy `D` select whether `replaced_ready` and
/// `suppressed_cooldown` are kept: a policy that can never increment one stores [`NotCounted`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CaptureCounters<C: CounterWord, O: OverloadPolicy, D: CooldownPolicy> {
    /// Samples accepted by the capture engine.
    pub observed_samples: C,
    /// Asserted triggers, regardless of disposition.
    pub triggers: C,
    /// Triggers accepted into a bank, including replacements.
    pub accepted: C,
    /// Banks that became ready.
    pub completed: C,
    /// Triggers suppressed while collecting post-trigger samples.
    pub suppressed_active: C,
    /// Triggers suppressed during cooldown.
    pub suppressed_cooldown: D::Suppressed<C>,
    /// Triggers dropped because every bank was occupied.
    pub dropped_no_bank: C,
    /// Ready captures replaced by policy.
    pub replaced_ready: O::Replaced<C>,
    /// Ready captures explicitly released by the caller.
    pub released: C,
    /// `Saturated` once an increment found its counter at `C::MAX` and was lost.
    pub quality: Quality,
}

impl<C: CounterWord, O: OverloadPolicy, D: CooldownPolicy> CaptureCounters<C, O, D> {
    const ZERO: Self = Self {
        observed_samples: C::ZERO,
        triggers: C::ZERO,
        accepted: C::ZERO,
        completed: C::ZERO,
        suppressed_active: C::ZERO,
        suppressed_cooldown: PolicyCount::ZERO,
        dropped_no_bank: C::ZERO,
        replaced_ready: PolicyCount::ZERO,
        released: C::ZERO,
        quality: Quality::Complete,
    };
}

/// A bounded subview of frames in one completed bank.
#[derive(Debug)]
pub struct CaptureView<'a, T> {
    frames: &'a [T],
}

impl<T> Clone for CaptureView<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for CaptureView<'_, T> {}

impl<'a, T> CaptureView<'a, T> {
    /// The frames of the view, oldest first.
    pub const fn frames(&self) -> &'a [T] {
        self.frames
    }

    /// One channel of each frame, as a view of `S` samples.
    pub const fn channel<S, F: Fn(&T) -> S>(&self, project: F) -> ChannelView<'a, T, F> {
        ChannelView {
            frames: self.frames,
            project,
        }
    }
}

impl<T: Copy> SampleView<T> for CaptureView<'_, T> {
    fn len(&self) -> usize {
        self.frames.len()
    }

    fn sample(&self, index: usize) -> Option<T> {
        self.frames.get(index).copied()
    }
}

/// One channel of captured frames: `project` reads it from each frame on access, so nothing is
/// copied out of the bank.
#[derive(Clone, Copy, Debug)]
pub struct ChannelView<'a, T, F> {
    frames: &'a [T],
    project: F,
}

impl<T, S, F: Fn(&T) -> S> SampleView<S> for ChannelView<'_, T, F> {
    fn len(&self) -> usize {
        self.frames.len()
    }

    fn sample(&self, index: usize) -> Option<S> {
        self.frames.get(index).map(&self.project)
    }
}

/// Stable borrowed view of the oldest ready capture until released via `release_oldest`.
#[derive(Debug)]
pub struct CompletedCapture<'a, T> {
    frames: &'a [T],
    bank: usize,
    trigger_index: usize,
}

impl<T> Clone for CompletedCapture<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for CompletedCapture<'_, T> {}

impl<'a, T> CompletedCapture<'a, T> {
    /// Physical bank index, useful for caller-side diagnostics.
    pub const fn bank_index(&self) -> usize {
        self.bank
    }

    /// Number of samples preceding the trigger sample.
    pub const fn pre_samples(&self) -> usize {
        self.trigger_index
    }

    /// Number of samples following the trigger sample.
    pub const fn post_samples(&self) -> usize {
        self.frames
            .len()
            .saturating_sub(self.trigger_index.saturating_add(1))
    }

    /// Every captured frame, oldest first: the pre-trigger frames, the trigger frame and the
    /// post-trigger frames.
    pub const fn frames(&self) -> &'a [T] {
        self.frames
    }

    /// Trigger frame, when internal metadata is valid.
    pub const fn trigger_frame(&self) -> Option<&'a T> {
        match self.frames.split_at_checked(self.trigger_index) {
            Some((_, [frame, ..])) => Some(frame),
            _ => None,
        }
    }

    /// View of frames preceding the trigger.
    pub const fn pre_trigger(&self) -> CaptureView<'a, T> {
        match self.frames.split_at_checked(self.trigger_index) {
            Some((before, _)) => CaptureView { frames: before },
            None => CaptureView { frames: &[] },
        }
    }

    /// View of frames following the trigger.
    pub const fn post_trigger(&self) -> CaptureView<'a, T> {
        match self.frames.split_at_checked(self.trigger_index) {
            Some((_, [_, after @ ..])) => CaptureView { frames: after },
            _ => CaptureView { frames: &[] },
        }
    }

    /// One channel of every captured frame, as a view of `S` samples, for example
    /// `capture.channel(|frame: &Frame| frame.supply_mv)`.
    pub const fn channel<S, F: Fn(&T) -> S>(&self, project: F) -> ChannelView<'a, T, F> {
        ChannelView {
            frames: self.frames,
            project,
        }
    }
}

impl<T: Copy> SampleView<T> for CompletedCapture<'_, T> {
    fn len(&self) -> usize {
        self.frames.len()
    }

    fn sample(&self, index: usize) -> Option<T> {
        self.frames.get(index).copied()
    }
}

/// Capture bookkeeping and transition logic shared by [`CaptureEngine`] and [`OwnedCaptureEngine`].
#[derive(Clone, Debug, Eq, PartialEq)]
struct CaptureState<
    const PRE: usize,
    const POST: usize,
    const CAPTURE: usize,
    const BANKS: usize,
    O: OverloadPolicy,
    D: CooldownPolicy,
    C: CounterWord,
> {
    bank_meta: [BankMeta; BANKS],
    ready_queue: [usize; BANKS],
    ready_head: usize,
    ready_len: usize,
    pre_len: usize,
    pre_next: usize,
    phase: Phase,
    counters: CaptureCounters<C, O, D>,
}

impl<
    const PRE: usize,
    const POST: usize,
    const CAPTURE: usize,
    const BANKS: usize,
    O: OverloadPolicy,
    D: CooldownPolicy,
    C: CounterWord,
> CaptureState<PRE, POST, CAPTURE, BANKS, O, D, C>
{
    /// Empty state for capacities a constructor has already validated.
    const fn empty() -> Self {
        Self {
            bank_meta: [BankMeta::FREE; BANKS],
            ready_queue: [0; BANKS],
            ready_head: 0,
            ready_len: 0,
            pre_len: 0,
            pre_next: 0,
            phase: Phase::IDLE,
            counters: CaptureCounters::ZERO,
        }
    }

    const fn descriptor() -> CaptureDescriptor {
        CaptureDescriptor {
            id: match C::BITS {
                8 => "org.krabilorean/capture/pre-trigger-ring/banked-u8/v1",
                16 => "org.krabilorean/capture/pre-trigger-ring/banked-u16/v1",
                32 => "org.krabilorean/capture/pre-trigger-ring/banked-u32/v1",
                _ => "org.krabilorean/capture/pre-trigger-ring/banked-u64/v1",
            },
            pre_samples: PRE,
            post_samples: POST,
            capture_samples: CAPTURE,
            banks: BANKS,
            overload: O::KIND,
            cooldown_samples: D::SAMPLES,
        }
    }

    const fn requirements<T>(engine_bytes: usize, instance_bytes: usize) -> CaptureRequirements {
        CaptureRequirements {
            pretrigger_bytes: size_of::<[T; PRE]>(),
            bank_bytes: size_of::<[[T; CAPTURE]; BANKS]>(),
            engine_bytes,
            instance_bytes,
            completed_view_bytes: size_of::<CompletedCapture<'_, T>>(),
            maximum_trigger_sample_writes: PRE.saturating_add(1),
            maximum_bank_scan: BANKS,
        }
    }

    /// The stored counter, or 0 under `NoCooldown` without reading the phase.
    const fn cooldown_remaining(&self) -> u32 {
        match self.phase {
            Phase::Idle { cooldown_remaining } if D::SAMPLES > 0 => cooldown_remaining,
            _ => 0,
        }
    }

    const fn is_capturing(&self) -> bool {
        matches!(self.phase, Phase::Active(_))
    }

    fn update<T: Copy>(
        &mut self,
        pretrigger: &mut [T; PRE],
        banks: &mut [[T; CAPTURE]; BANKS],
        sample: T,
        trigger: bool,
    ) -> CaptureUpdate {
        increment_counter(
            &mut self.counters.observed_samples,
            &mut self.counters.quality,
        );
        if trigger {
            increment_counter(&mut self.counters.triggers, &mut self.counters.quality);
        }

        // Snapshot before the capture branches: a capture completing on this sample arms the
        // cooldown for the next sample, and the decrement further down must not consume it.
        let cooldown_at_start = self.cooldown_remaining();
        let mut completed_bank = None;
        let disposition;

        if let Phase::Active(active) = self.phase {
            completed_bank = self.write_post_sample(banks, active, sample);
            disposition = if trigger {
                increment_counter(
                    &mut self.counters.suppressed_active,
                    &mut self.counters.quality,
                );
                TriggerDisposition::SuppressedActive
            } else {
                TriggerDisposition::None
            };
        } else if trigger && cooldown_at_start > 0 {
            self.counters
                .suppressed_cooldown
                .increment(&mut self.counters.quality);
            disposition = TriggerDisposition::SuppressedCooldown;
        } else if trigger {
            let (handled, completed) = self.start_capture(pretrigger, banks, sample);
            disposition = handled;
            completed_bank = completed;
        } else {
            disposition = TriggerDisposition::None;
        }

        if cooldown_at_start > 0 {
            self.phase = Phase::Idle {
                cooldown_remaining: cooldown_at_start - 1,
            };
        }
        self.push_pretrigger(pretrigger, sample);
        CaptureUpdate {
            trigger: disposition,
            completed_bank,
            ready_banks: self.ready_len,
            capturing: self.is_capturing(),
            cooldown_remaining: self.cooldown_remaining(),
        }
    }

    fn oldest<'s, T>(&self, banks: &'s [[T; CAPTURE]; BANKS]) -> Option<CompletedCapture<'s, T>> {
        let bank = self.oldest_ready_index()?;
        let meta = self.bank_meta.get(bank)?;
        if meta.state != BankState::Ready {
            return None;
        }
        let storage = banks.get(bank)?;
        let frames = storage.get(..meta.len)?;
        Some(CompletedCapture {
            frames,
            bank,
            trigger_index: meta.trigger_index,
        })
    }

    fn release_oldest(&mut self) -> bool {
        let bank = match self.dequeue_ready() {
            Some(value) => value,
            None => return false,
        };
        let meta = match self.bank_meta.get_mut(bank) {
            Some(value) => value,
            None => return false,
        };
        if meta.state != BankState::Ready {
            return false;
        }
        *meta = BankMeta::FREE;
        increment_counter(&mut self.counters.released, &mut self.counters.quality);
        true
    }

    fn start_capture<T: Copy>(
        &mut self,
        pretrigger: &[T; PRE],
        banks: &mut [[T; CAPTURE]; BANKS],
        trigger_sample: T,
    ) -> (TriggerDisposition, Option<usize>) {
        let (bank, disposition) = match self.free_bank() {
            Some(bank) => (bank, TriggerDisposition::Accepted),
            None if O::REPLACE_OLDEST => match self.dequeue_ready() {
                Some(bank) => {
                    self.counters
                        .replaced_ready
                        .increment(&mut self.counters.quality);
                    (bank, TriggerDisposition::ReplacedOldest)
                }
                None => {
                    increment_counter(
                        &mut self.counters.dropped_no_bank,
                        &mut self.counters.quality,
                    );
                    return (TriggerDisposition::DroppedNoBank, None);
                }
            },
            None => {
                increment_counter(
                    &mut self.counters.dropped_no_bank,
                    &mut self.counters.quality,
                );
                return (TriggerDisposition::DroppedNoBank, None);
            }
        };

        let copied = self.copy_pretrigger(pretrigger, banks, bank);
        let trigger_slot = copied;
        let wrote_trigger = banks
            .get_mut(bank)
            .and_then(|storage| storage.get_mut(trigger_slot))
            .map(|slot| *slot = trigger_sample)
            .is_some();
        let (true, Some(meta)) = (wrote_trigger, self.bank_meta.get_mut(bank)) else {
            increment_counter(
                &mut self.counters.dropped_no_bank,
                &mut self.counters.quality,
            );
            return (TriggerDisposition::DroppedNoBank, None);
        };
        *meta = BankMeta {
            state: BankState::Capturing,
            len: copied.saturating_add(1),
            trigger_index: copied,
        };
        increment_counter(&mut self.counters.accepted, &mut self.counters.quality);
        match NonZeroUsize::new(POST) {
            None => (disposition, self.finish_capture(bank)),
            Some(remaining_post) => {
                self.phase = Phase::Active(ActiveCapture {
                    bank,
                    next: copied.saturating_add(1),
                    remaining_post,
                });
                (disposition, None)
            }
        }
    }

    fn write_post_sample<T: Copy>(
        &mut self,
        banks: &mut [[T; CAPTURE]; BANKS],
        active: ActiveCapture,
        sample: T,
    ) -> Option<usize> {
        let (Some(slot), Some(meta)) = (
            banks
                .get_mut(active.bank)
                .and_then(|storage| storage.get_mut(active.next)),
            self.bank_meta.get_mut(active.bank),
        ) else {
            self.phase = Phase::IDLE;
            return None;
        };
        *slot = sample;
        meta.len = active.next.saturating_add(1);
        match NonZeroUsize::new(active.remaining_post.get() - 1) {
            None => self.finish_capture(active.bank),
            Some(remaining_post) => {
                self.phase = Phase::Active(ActiveCapture {
                    bank: active.bank,
                    next: active.next.saturating_add(1),
                    remaining_post,
                });
                None
            }
        }
    }

    fn finish_capture(&mut self, bank: usize) -> Option<usize> {
        self.phase = Phase::IDLE;
        let meta = self.bank_meta.get_mut(bank)?;
        meta.state = BankState::Ready;
        if !self.enqueue_ready(bank) {
            *self.bank_meta.get_mut(bank)? = BankMeta::FREE;
            return None;
        }
        self.phase = Phase::Idle {
            cooldown_remaining: D::SAMPLES,
        };
        increment_counter(&mut self.counters.completed, &mut self.counters.quality);
        Some(bank)
    }

    fn copy_pretrigger<T: Copy>(
        &self,
        pretrigger: &[T; PRE],
        banks: &mut [[T; CAPTURE]; BANKS],
        bank: usize,
    ) -> usize {
        if PRE == 0 || self.pre_len == 0 {
            return 0;
        }
        let oldest = if self.pre_len == PRE {
            self.pre_next
        } else {
            0
        };
        let mut copied = 0;
        for offset in 0..self.pre_len {
            let source_index = wrapped_add::<PRE>(oldest, offset);
            let sample = match pretrigger.get(source_index).copied() {
                Some(value) => value,
                None => break,
            };
            let target = match banks
                .get_mut(bank)
                .and_then(|storage| storage.get_mut(offset))
            {
                Some(value) => value,
                None => break,
            };
            *target = sample;
            copied += 1;
        }
        copied
    }

    fn push_pretrigger<T: Copy>(&mut self, pretrigger: &mut [T; PRE], sample: T) {
        if PRE == 0 {
            return;
        }
        if let Some(slot) = pretrigger.get_mut(self.pre_next) {
            *slot = sample;
            self.pre_next = wrapped_add::<PRE>(self.pre_next, 1);
            self.pre_len = self.pre_len.saturating_add(1).min(PRE);
        }
    }

    fn free_bank(&self) -> Option<usize> {
        self.bank_meta
            .iter()
            .position(|meta| meta.state == BankState::Free)
    }

    fn oldest_ready_index(&self) -> Option<usize> {
        if self.ready_len == 0 {
            None
        } else {
            self.ready_queue.get(self.ready_head).copied()
        }
    }

    fn enqueue_ready(&mut self, bank: usize) -> bool {
        if self.ready_len >= BANKS {
            return false;
        }
        let tail = wrapped_add::<BANKS>(self.ready_head, self.ready_len);
        let slot = match self.ready_queue.get_mut(tail) {
            Some(value) => value,
            None => return false,
        };
        *slot = bank;
        self.ready_len += 1;
        true
    }

    fn dequeue_ready(&mut self) -> Option<usize> {
        if self.ready_len == 0 {
            return None;
        }
        let bank = self.ready_queue.get(self.ready_head).copied()?;
        self.ready_head = wrapped_add::<BANKS>(self.ready_head, 1);
        self.ready_len -= 1;
        Some(bank)
    }
}

/// Caller-owned bounded pre/post-trigger capture engine recording one `Copy` frame `T` per sample
/// (use [`OwnedCaptureEngine`] for static initializers).
pub struct CaptureEngine<
    'a,
    const PRE: usize,
    const POST: usize,
    const CAPTURE: usize,
    const BANKS: usize,
    O: OverloadPolicy,
    D: CooldownPolicy,
    C: CounterWord,
    T,
> {
    pretrigger: &'a mut [T; PRE],
    banks: &'a mut [[T; CAPTURE]; BANKS],
    state: CaptureState<PRE, POST, CAPTURE, BANKS, O, D, C>,
}

impl<
    'a,
    const PRE: usize,
    const POST: usize,
    const CAPTURE: usize,
    const BANKS: usize,
    O: OverloadPolicy,
    D: CooldownPolicy,
    C: CounterWord,
    T: Copy,
> CaptureEngine<'a, PRE, POST, CAPTURE, BANKS, O, D, C, T>
{
    /// Creates an empty engine over caller-owned history and capture banks.
    pub const fn new(
        pretrigger: &'a mut [T; PRE],
        banks: &'a mut [[T; CAPTURE]; BANKS],
    ) -> Result<Self, Error> {
        if !capture_capacities_are_valid::<PRE, POST, CAPTURE, BANKS>() {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            pretrigger,
            banks,
            state: CaptureState::empty(),
        })
    }

    /// Creates an empty engine, rejecting invalid dimensions during compilation via
    /// [`capture_capacities_are_valid`].
    ///
    /// ```
    /// use krabilorean::capture::{CaptureEngine, DropNewest, NoCooldown};
    /// const _: () = {
    ///     let mut pre = [0_i16; 3];
    ///     let mut banks = [[0_i16; 6]; 2];
    ///     let engine = CaptureEngine::<3, 2, 6, 2, DropNewest, NoCooldown, u64, i16>::new_validated(
    ///         &mut pre, &mut banks,
    ///     );
    ///     assert!(engine.ready_banks() == 0);
    ///     core::mem::forget(engine);
    /// };
    /// ```
    pub const fn new_validated(
        pretrigger: &'a mut [T; PRE],
        banks: &'a mut [[T; CAPTURE]; BANKS],
    ) -> Self {
        const {
            assert!(
                capture_capacities_are_valid::<PRE, POST, CAPTURE, BANKS>(),
                "capture capacities require CAPTURE == PRE + 1 + POST and at least one bank"
            );
        }
        Self {
            pretrigger,
            banks,
            state: CaptureState::empty(),
        }
    }

    /// Returns the full normative configuration.
    pub const fn descriptor(&self) -> CaptureDescriptor {
        CaptureState::<PRE, POST, CAPTURE, BANKS, O, D, C>::descriptor()
    }

    /// Returns concrete storage and worst-case bounded-work requirements.
    pub const fn requirements(&self) -> CaptureRequirements {
        CaptureState::<PRE, POST, CAPTURE, BANKS, O, D, C>::requirements::<T>(
            size_of::<Self>(),
            size_of::<Self>(),
        )
    }

    /// Accepts one frame and an independently computed trigger decision.
    pub fn update(&mut self, frame: T, trigger: bool) -> CaptureUpdate {
        self.state
            .update(self.pretrigger, self.banks, frame, trigger)
    }

    /// Returns operational accounting.
    pub const fn counters(&self) -> CaptureCounters<C, O, D> {
        self.state.counters
    }

    /// Number of captures waiting for analysis.
    pub const fn ready_banks(&self) -> usize {
        self.state.ready_len
    }

    /// Whether post-trigger samples are currently being collected.
    pub const fn is_capturing(&self) -> bool {
        self.state.is_capturing()
    }

    /// Remaining subsequent samples subject to cooldown.
    pub const fn cooldown_remaining(&self) -> u32 {
        self.state.cooldown_remaining()
    }

    /// Borrows the oldest ready capture without releasing its bank.
    pub fn oldest(&self) -> Option<CompletedCapture<'_, T>> {
        self.state.oldest(self.banks)
    }

    /// Releases the oldest ready bank for reuse.
    pub fn release_oldest(&mut self) -> bool {
        self.state.release_oldest()
    }
}

/// Capture engine holding its pre-trigger ring and banks inline, usable in static initializers.
///
/// ```
/// use std::sync::Mutex;
/// use krabilorean::capture::{DropNewest, FixedCooldown, OwnedCaptureEngine};
/// type Engine = OwnedCaptureEngine<15, 16, 32, 2, DropNewest, FixedCooldown<32>, u64, u16>;
/// static ENGINE: Mutex<Engine> = Mutex::new(Engine::new_validated(0));
/// assert_eq!(ENGINE.lock().map(|engine| engine.ready_banks()).ok(), Some(0));
/// ```
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OwnedCaptureEngine<
    const PRE: usize,
    const POST: usize,
    const CAPTURE: usize,
    const BANKS: usize,
    O: OverloadPolicy,
    D: CooldownPolicy,
    C: CounterWord,
    T,
> {
    pretrigger: [T; PRE],
    banks: [[T; CAPTURE]; BANKS],
    state: CaptureState<PRE, POST, CAPTURE, BANKS, O, D, C>,
}

impl<
    const PRE: usize,
    const POST: usize,
    const CAPTURE: usize,
    const BANKS: usize,
    O: OverloadPolicy,
    D: CooldownPolicy,
    C: CounterWord,
    T: Copy,
> OwnedCaptureEngine<PRE, POST, CAPTURE, BANKS, O, D, C, T>
{
    /// Creates an empty engine with every slot set to `zero_frame`, or [`Error::InvalidConfiguration`].
    pub const fn new(zero_frame: T) -> Result<Self, Error> {
        if !capture_capacities_are_valid::<PRE, POST, CAPTURE, BANKS>() {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            pretrigger: [zero_frame; PRE],
            banks: [[zero_frame; CAPTURE]; BANKS],
            state: CaptureState::empty(),
        })
    }

    /// Creates an empty engine with every frame slot set to `zero_frame`, rejecting invalid
    /// dimensions during compilation via [`capture_capacities_are_valid`].
    pub const fn new_validated(zero_frame: T) -> Self {
        const {
            assert!(
                capture_capacities_are_valid::<PRE, POST, CAPTURE, BANKS>(),
                "capture capacities require CAPTURE == PRE + 1 + POST and at least one bank"
            );
        }
        Self {
            pretrigger: [zero_frame; PRE],
            banks: [[zero_frame; CAPTURE]; BANKS],
            state: CaptureState::empty(),
        }
    }

    /// Returns the full normative configuration.
    pub const fn descriptor(&self) -> CaptureDescriptor {
        CaptureState::<PRE, POST, CAPTURE, BANKS, O, D, C>::descriptor()
    }

    /// Returns concrete storage and worst-case bounded-work requirements.
    pub const fn requirements(&self) -> CaptureRequirements {
        CaptureState::<PRE, POST, CAPTURE, BANKS, O, D, C>::requirements::<T>(
            size_of::<CaptureState<PRE, POST, CAPTURE, BANKS, O, D, C>>(),
            size_of::<Self>(),
        )
    }

    /// Accepts one frame and an independently computed trigger decision.
    pub fn update(&mut self, frame: T, trigger: bool) -> CaptureUpdate {
        self.state
            .update(&mut self.pretrigger, &mut self.banks, frame, trigger)
    }

    /// Returns operational accounting.
    pub const fn counters(&self) -> CaptureCounters<C, O, D> {
        self.state.counters
    }

    /// Number of captures waiting for analysis.
    pub const fn ready_banks(&self) -> usize {
        self.state.ready_len
    }

    /// Whether post-trigger samples are currently being collected.
    pub const fn is_capturing(&self) -> bool {
        self.state.is_capturing()
    }

    /// Remaining subsequent samples subject to cooldown.
    pub const fn cooldown_remaining(&self) -> u32 {
        self.state.cooldown_remaining()
    }

    /// Borrows the oldest ready capture without releasing its bank.
    pub fn oldest(&self) -> Option<CompletedCapture<'_, T>> {
        self.state.oldest(&self.banks)
    }

    /// Releases the oldest ready bank for reuse.
    pub fn release_oldest(&mut self) -> bool {
        self.state.release_oldest()
    }
}

fn wrapped_add<const CAPACITY: usize>(base: usize, offset: usize) -> usize {
    if CAPACITY == 0 {
        return 0;
    }
    let sum = base.saturating_add(offset);
    if sum >= CAPACITY { sum - CAPACITY } else { sum }
}

fn increment_counter<C: CounterWord>(counter: &mut C, quality: &mut Quality) {
    match counter.checked_add(C::ONE) {
        Some(value) => *counter = value,
        None => *quality = Quality::Saturated,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::vec::Vec;

    use super::{
        ActiveCapture, BankState, CaptureEngine, CaptureState, CompletedCapture,
        OwnedCaptureEngine, Phase, TriggerDisposition, capture_capacities_are_valid,
        increment_counter, wrapped_add,
    };
    use crate::capture::{
        CooldownPolicy, DropNewest, FixedCooldown, NoCooldown, OverloadKind, OverloadPolicy,
        ReplaceOldest,
    };
    use crate::view::SampleView;
    use crate::{Error, Quality};

    #[test]
    fn operational_counter_saturation_is_visible() {
        let mut counter = u64::MAX;
        let mut quality = Quality::Complete;
        increment_counter(&mut counter, &mut quality);
        assert_eq!(counter, u64::MAX);
        assert_eq!(quality, Quality::Saturated);
    }

    #[test]
    fn a_u64_counter_counts_past_u32_max() {
        let mut counter = u64::from(u32::MAX);
        let mut quality = Quality::Complete;
        increment_counter(&mut counter, &mut quality);
        assert_eq!(counter, u64::from(u32::MAX) + 1);
        assert_eq!(quality, Quality::Complete);
    }

    #[test]
    fn capacities_descriptors_requirements_and_constructors_hold() {
        assert!(capture_capacities_are_valid::<0, 0, 1, 1>());
        assert!(capture_capacities_are_valid::<3, 2, 6, 2>());
        assert!(!capture_capacities_are_valid::<3, 2, 6, 0>());
        assert!(!capture_capacities_are_valid::<0, 0, 0, 1>());
        assert!(!capture_capacities_are_valid::<3, 2, 5, 2>());
        assert!(!capture_capacities_are_valid::<{ usize::MAX }, 0, 1, 1>());
        assert!(!capture_capacities_are_valid::<1, { usize::MAX }, 1, 1>());

        let mut pre = [0_i16; 3];
        let mut bad_banks = [[0_i16; 5]; 2];
        assert!(
            CaptureEngine::<3, 2, 5, 2, DropNewest, NoCooldown, u32, i16>::new(
                &mut pre,
                &mut bad_banks
            )
            .is_err()
        );
        assert_eq!(
            OwnedCaptureEngine::<3, 2, 5, 2, DropNewest, NoCooldown, u32, i16>::new(0),
            Err(Error::InvalidConfiguration)
        );
        const _: () = assert!(
            OwnedCaptureEngine::<15, 16, 31, 2, DropNewest, NoCooldown, u64, i16>::new(0).is_err()
        );

        let mut banks = [[0_i16; 6]; 2];
        let borrowed =
            CaptureEngine::<3, 2, 6, 2, DropNewest, FixedCooldown<4>, u8, i16>::new_validated(
                &mut pre, &mut banks,
            );
        let owned =
            OwnedCaptureEngine::<3, 2, 6, 2, DropNewest, FixedCooldown<4>, u8, i16>::new_validated(
                0,
            );
        assert_eq!(borrowed.descriptor(), owned.descriptor());
        assert_eq!(
            borrowed.descriptor().id,
            "org.krabilorean/capture/pre-trigger-ring/banked-u8/v1"
        );
        assert_eq!(borrowed.descriptor().overload, OverloadKind::DropNewest);
        assert_eq!(borrowed.descriptor().cooldown_samples, 4);
        assert_eq!(
            OwnedCaptureEngine::<0, 0, 1, 1, DropNewest, NoCooldown, u16, i16>::new(0)
                .unwrap()
                .descriptor()
                .id,
            "org.krabilorean/capture/pre-trigger-ring/banked-u16/v1"
        );
        assert_eq!(
            OwnedCaptureEngine::<0, 0, 1, 1, DropNewest, NoCooldown, u32, i16>::new(0)
                .unwrap()
                .descriptor()
                .id,
            "org.krabilorean/capture/pre-trigger-ring/banked-u32/v1"
        );
        assert_eq!(
            OwnedCaptureEngine::<0, 0, 1, 1, DropNewest, NoCooldown, u64, i16>::new(0)
                .unwrap()
                .descriptor()
                .id,
            "org.krabilorean/capture/pre-trigger-ring/banked-u64/v1"
        );
        let breq = borrowed.requirements();
        let oreq = owned.requirements();
        assert_eq!(breq.pretrigger_bytes, 6);
        assert_eq!(breq.bank_bytes, 24);
        assert_eq!(oreq.pretrigger_bytes, 6);
        assert_eq!(oreq.bank_bytes, 24);
        assert!(oreq.instance_bytes > breq.instance_bytes);
    }

    fn run_lockstep<
        const PRE: usize,
        const POST: usize,
        const CAPTURE: usize,
        const BANKS: usize,
        O: OverloadPolicy,
        D: CooldownPolicy,
    >(
        ops: &[(i16, bool, bool)],
    ) {
        let mut pre = [0_i16; PRE];
        let mut banks = [[0_i16; CAPTURE]; BANKS];
        let mut borrowed =
            CaptureEngine::<PRE, POST, CAPTURE, BANKS, O, D, u32, i16>::new(&mut pre, &mut banks)
                .unwrap();
        let mut owned =
            OwnedCaptureEngine::<PRE, POST, CAPTURE, BANKS, O, D, u32, i16>::new(0).unwrap();

        let mut pre_model: VecDeque<i16> = VecDeque::new();
        let mut ready_model: VecDeque<(Vec<i16>, usize)> = VecDeque::new();
        let mut active_model: Option<(Vec<i16>, usize, usize)> = None;
        let mut cooldown = 0_u32;

        for &(sample, trigger, release) in ops {
            let b = borrowed.update(sample, trigger);
            let o = owned.update(sample, trigger);
            assert_eq!(b, o);
            assert_eq!(borrowed.counters(), owned.counters());
            assert_eq!(borrowed.ready_banks(), owned.ready_banks());
            assert_eq!(borrowed.is_capturing(), owned.is_capturing());
            assert_eq!(borrowed.cooldown_remaining(), owned.cooldown_remaining());

            let cd_start = cooldown;
            let disp;
            if let Some((mut buf, trig_idx, mut rem)) = active_model.take() {
                buf.push(sample);
                rem -= 1;
                if rem == 0 {
                    ready_model.push_back((buf, trig_idx));
                    cooldown = D::SAMPLES;
                } else {
                    active_model = Some((buf, trig_idx, rem));
                }
                disp = if trigger {
                    TriggerDisposition::SuppressedActive
                } else {
                    TriggerDisposition::None
                };
            } else if trigger && cd_start > 0 {
                disp = TriggerDisposition::SuppressedCooldown;
            } else if trigger {
                let mut accepted = None;
                if ready_model.len() < BANKS {
                    accepted = Some(TriggerDisposition::Accepted);
                } else if O::REPLACE_OLDEST && ready_model.pop_front().is_some() {
                    accepted = Some(TriggerDisposition::ReplacedOldest);
                }
                if let Some(d) = accepted {
                    let mut buf: Vec<i16> = pre_model.iter().copied().collect();
                    let trig_idx = buf.len();
                    buf.push(sample);
                    if POST == 0 {
                        ready_model.push_back((buf, trig_idx));
                        cooldown = D::SAMPLES;
                    } else {
                        active_model = Some((buf, trig_idx, POST));
                    }
                    disp = d;
                } else {
                    disp = TriggerDisposition::DroppedNoBank;
                }
            } else {
                disp = TriggerDisposition::None;
            }
            if cd_start > 0 {
                cooldown = cd_start - 1;
            }
            if PRE > 0 {
                if pre_model.len() == PRE {
                    pre_model.pop_front();
                }
                pre_model.push_back(sample);
            }

            assert_eq!(b.trigger, disp);
            assert_eq!(borrowed.ready_banks(), ready_model.len());
            assert_eq!(borrowed.is_capturing(), active_model.is_some());
            assert_eq!(borrowed.cooldown_remaining(), cooldown);

            assert_eq!(borrowed.oldest().is_some(), ready_model.front().is_some());
            assert_eq!(owned.oldest().is_some(), ready_model.front().is_some());
            if let (Some(bc), Some(oc), Some((exp_frames, exp_trig))) =
                (borrowed.oldest(), owned.oldest(), ready_model.front())
            {
                #[allow(clippy::clone_on_copy)]
                let bc_copy = bc.clone();
                assert_eq!(bc_copy.bank_index(), oc.bank_index());
                assert_eq!(bc.frames(), exp_frames.as_slice());
                assert_eq!(oc.frames(), exp_frames.as_slice());
                assert_eq!(bc.pre_samples(), *exp_trig);
                assert_eq!(bc.post_samples(), exp_frames.len() - exp_trig - 1);
                assert_eq!(bc.trigger_frame(), Some(&exp_frames[*exp_trig]));
                assert_eq!(bc.len(), exp_frames.len());
                assert_eq!(bc.sample(0), exp_frames.first().copied());
                assert_eq!(bc.sample(exp_frames.len()), None);
                #[allow(clippy::clone_on_copy)]
                let pre_view = bc.pre_trigger().clone();
                assert_eq!(pre_view.frames(), &exp_frames[..*exp_trig]);
                assert_eq!(pre_view.len(), *exp_trig);
                assert_eq!(pre_view.sample(*exp_trig), None);
                let pre_ch = pre_view.channel(|&v| i32::from(v) * 2);
                assert_eq!(pre_ch.len(), *exp_trig);
                assert_eq!(
                    pre_ch.sample(0),
                    exp_frames[..*exp_trig].first().map(|&v| i32::from(v) * 2)
                );
                let post_view = bc.post_trigger();
                assert_eq!(post_view.frames(), &exp_frames[*exp_trig + 1..]);
                let full_ch = bc.channel(|&v| v);
                assert_eq!(full_ch.sample(*exp_trig), Some(exp_frames[*exp_trig]));
            }

            if release {
                let expected = ready_model.pop_front().is_some();
                assert_eq!(borrowed.release_oldest(), expected);
                assert_eq!(owned.release_oldest(), expected);
            }
        }
    }

    #[test]
    fn borrowed_and_owned_match_vecdeque_model_across_policies_and_geometries() {
        let ops = [
            (1, true, false),  // early trigger (0 pre samples)
            (2, true, false),  // suppressed active
            (3, false, false), // completes bank 0, arms cooldown
            (4, true, false),  // suppressed cooldown (when FixedCooldown)
            (5, false, false), // cooldown expires
            (6, true, false),  // accepts bank 1 (wrapped pretrigger)
            (7, false, false),
            (8, false, false), // completes bank 1 (all banks full)
            (9, false, false),
            (10, false, false),
            (11, true, false), // DropNewest drops / ReplaceOldest replaces bank 0
            (12, false, false),
            (13, false, true), // release oldest
            (14, false, true), // release next
            (15, false, true), // release empty -> false
        ];
        run_lockstep::<3, 2, 6, 2, DropNewest, FixedCooldown<2>>(&ops);
        run_lockstep::<3, 2, 6, 2, DropNewest, NoCooldown>(&[
            (0, false, false),
            (1, true, false),
            (2, false, false),
            (3, false, true),
        ]);
        run_lockstep::<3, 2, 6, 2, ReplaceOldest, NoCooldown>(&ops);
        run_lockstep::<0, 0, 1, 1, DropNewest, NoCooldown>(&ops);
        run_lockstep::<0, 0, 1, 1, ReplaceOldest, FixedCooldown<1>>(&ops);
    }

    #[test]
    fn defensive_guards_stay_panic_free_on_corrupted_internal_state() {
        assert_eq!(wrapped_add::<0>(0, 1), 0);

        let bad_view = CompletedCapture {
            frames: &[1_i16, 2][..],
            bank: 0,
            trigger_index: 5,
        };
        assert_eq!(bad_view.trigger_frame(), None);
        assert!(bad_view.pre_trigger().frames().is_empty());
        assert!(bad_view.post_trigger().frames().is_empty());

        // Corrupted ready queue and BankMeta exercise every defensive early return without panicking.
        let pre = [0_i16; 2];
        let mut banks = [[0_i16; 4]; 1];
        let mut state = CaptureState::<2, 1, 4, 1, ReplaceOldest, NoCooldown, u32>::empty();
        state.ready_queue[0] = 0;
        state.ready_len = 1;
        // Bank 0 is still Free, not Ready.
        assert!(state.oldest(&banks).is_none());
        assert!(!state.release_oldest());

        // Ready queue pointing past BANKS.
        state.ready_queue[0] = 9;
        state.ready_len = 1;
        assert!(!state.release_oldest());

        // All banks marked Capturing while Idle -> ReplaceOldest finds no free or ready bank.
        state.bank_meta[0].state = BankState::Capturing;
        state.ready_len = 0;
        assert_eq!(
            state.start_capture(&pre, &mut banks, 7),
            (TriggerDisposition::DroppedNoBank, None)
        );

        // Trigger slot out of bounds (pre_len > CAPTURE) and copy_pretrigger break guards.
        let mut small_pre = [1_i16, 2, 3, 4];
        let mut small_banks = [[0_i16; 2]; 1];
        let mut s2 = CaptureState::<4, 0, 2, 1, DropNewest, NoCooldown, u32>::empty();
        s2.pre_len = 4;
        assert_eq!(
            s2.start_capture(&small_pre, &mut small_banks, 9),
            (TriggerDisposition::DroppedNoBank, None)
        );
        let mut s3 = CaptureState::<4, 0, 2, 1, DropNewest, NoCooldown, u32>::empty();
        s3.pre_len = 4;
        s3.pre_next = 99;
        assert_eq!(s3.copy_pretrigger(&small_pre, &mut small_banks, 0), 0);
        s3.push_pretrigger(&mut small_pre, 7);
        assert_eq!(s3.pre_next, 99);

        // write_post_sample with out-of-bounds `next`.
        let mut s4 = CaptureState::<2, 1, 4, 1, DropNewest, NoCooldown, u32>::empty();
        let active = ActiveCapture {
            bank: 0,
            next: 99,
            remaining_post: core::num::NonZeroUsize::MIN,
        };
        s4.phase = Phase::Active(active);
        assert_eq!(s4.write_post_sample(&mut banks, active, 1), None);
        assert_eq!(s4.phase, Phase::IDLE);

        // finish_capture when ready_queue is already full + enqueue_ready out-of-bounds head.
        let mut s5 = CaptureState::<2, 1, 4, 1, DropNewest, NoCooldown, u32>::empty();
        s5.ready_len = 1;
        assert_eq!(s5.finish_capture(0), None);
        assert_eq!(s5.bank_meta[0].state, BankState::Free);
        s5.ready_len = 0;
        s5.ready_head = 99;
        assert!(!s5.enqueue_ready(0));
    }
}
