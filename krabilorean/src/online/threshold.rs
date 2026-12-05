//! Threshold storage strategies for [`ThresholdCrossings`](super::ThresholdCrossings) and
//! [`ThresholdRuns`](super::ThresholdRuns).

use core::marker::PhantomData;

use crate::sample::{SampleValue, SampleWord};

c0nst::c0nst! {
    /// Threshold storage strategy for [`ThresholdCrossings`](super::ThresholdCrossings) and
    /// [`ThresholdRuns`](super::ThresholdRuns).
    ///
    /// By default, the threshold parameter `T` is the sample type `S` itself, storing a
    /// runtime-chosen threshold inside the summary. [`ConstThreshold`] (for integer words) and
    /// [`ConstFixedThreshold`] (for fixed-point words) encode the threshold in the type instead.
    /// Because they occupy zero bytes, a freshly constructed summary is all zero bytes even when
    /// the threshold is nonzero, allowing a `static` summary or composed processor to reside in
    /// `.bss` with no `.data` initializer image in flash. Two summaries sharing a
    /// constant-threshold type share the same threshold by construction, so merging them needs no
    /// runtime threshold comparison.
    ///
    /// Only runtime-threshold summaries (`T = S`) carry the inherent `const fn threshold()`
    /// accessor; for constant thresholds, read the threshold in sample units via
    /// [`ThresholdSource::threshold`] or from a non-empty snapshot's `threshold` field. Unlike
    /// [`LinearBounds`](crate::histogram::LinearBounds), where constant bounds replace runtime
    /// division, threshold classification is already a single comparison and each summary is only
    /// a few words wide: constant thresholds primarily avoid a `.data` initializer on `static`
    /// instances (and the threshold check in `merge`), while distinct constant-threshold types
    /// still monomorphize separate `update` and `merge` functions.
    pub c0nst trait ThresholdSource<S: [c0nst] SampleValue>:
        [c0nst] crate::sealed::ThresholdSource<S> + Copy
    {
        /// Returns the threshold in sample units.
        fn threshold(&self) -> S;
    }

    c0nst impl<S: [c0nst] SampleValue> crate::sealed::ThresholdSource<S> for S {
        const VALID: () = ();

        #[inline(always)]
        fn matches(&self, other: &Self) -> bool {
            !(crate::sealed::SampleValue::above(*self, *other)
                || crate::sealed::SampleValue::above(*other, *self))
        }
    }

    c0nst impl<S: [c0nst] SampleValue> ThresholdSource<S> for S {
        #[inline(always)]
        fn threshold(&self) -> S {
            *self
        }
    }

    c0nst impl<const VALUE: i64, S: [c0nst] SampleWord> crate::sealed::ThresholdSource<S>
        for ConstThreshold<VALUE>
    {
        const VALID: () = {
            assert!(
                !<S as crate::sealed::SampleWord>::FIXED_POINT,
                "ConstThreshold requires an integer sample word; use ConstFixedThreshold for fixed-point words"
            );
            assert!(
                raw_value_fits::<S>(VALUE),
                "ConstThreshold needs VALUE within the sample word"
            );
        };

        #[inline(always)]
        fn matches(&self, _: &Self) -> bool {
            let () = <Self as crate::sealed::ThresholdSource<S>>::VALID;
            true
        }
    }

    c0nst impl<const VALUE: i64, S: [c0nst] SampleWord> ThresholdSource<S>
        for ConstThreshold<VALUE>
    {
        #[inline(always)]
        fn threshold(&self) -> S {
            let () = <Self as crate::sealed::ThresholdSource<S>>::VALID;
            <S as crate::sealed::SampleWord>::from_raw_i64(VALUE, crate::sealed::Internal::new())
        }
    }

    c0nst impl<S: [c0nst] SampleWord, const BITS: i64> crate::sealed::ThresholdSource<S>
        for ConstFixedThreshold<S, BITS>
    {
        const VALID: () = {
            assert!(
                <S as crate::sealed::SampleWord>::FIXED_POINT,
                "ConstFixedThreshold requires a fixed-point sample word; use ConstThreshold for integer words"
            );
            assert!(
                raw_value_fits::<S>(BITS),
                "ConstFixedThreshold needs BITS within the sample word's bits"
            );
        };

        #[inline(always)]
        fn matches(&self, _: &Self) -> bool {
            let () = <Self as crate::sealed::ThresholdSource<S>>::VALID;
            true
        }
    }

    c0nst impl<S: [c0nst] SampleWord, const BITS: i64> ThresholdSource<S>
        for ConstFixedThreshold<S, BITS>
    {
        #[inline(always)]
        fn threshold(&self) -> S {
            let () = <Self as crate::sealed::ThresholdSource<S>>::VALID;
            <S as crate::sealed::SampleWord>::from_raw_i64(BITS, crate::sealed::Internal::new())
        }
    }
}

const fn raw_value_fits<S: SampleWord>(raw: i64) -> bool {
    raw >= <S as crate::sealed::SampleWord>::RAW_MIN
        && raw <= <S as crate::sealed::SampleWord>::RAW_MAX
}

/// Threshold `VALUE` of an integer sample word, encoded in the type.
///
/// Zero-sized; see [`ThresholdSource`] for `.bss` placement and code-sharing tradeoffs.
/// Constructing a summary or reading [`ThresholdSource::threshold`] fails to compile unless the
/// sample word is an integer and `VALUE` fits it. Because this check runs during monomorphization
/// and `const` evaluation, `cargo check` alone does not report it on runtime call sites.
///
/// ```
/// use krabilorean::online::{ConstThreshold, ThresholdCrossings};
/// use krabilorean::policy::Checked;
///
/// let mut sag = ThresholdCrossings::<Checked, u32, i16, ConstThreshold<4000>>::new(ConstThreshold);
/// for millivolts in [4100, 3900, 4050] {
///     sag.update(millivolts)?;
/// }
/// let snapshot = sag.snapshot().expect("three samples");
/// assert_eq!((snapshot.threshold, snapshot.falling, snapshot.rising), (4000, 1, 1));
/// # Ok::<(), krabilorean::Error>(())
/// ```
///
/// Fixed-point sample words require [`ConstFixedThreshold`]:
///
/// ```compile_fail
/// use const_fixed::{FixedI16, types::extra::U8};
/// use krabilorean::online::{ConstThreshold, ThresholdCrossings};
/// use krabilorean::policy::Checked;
///
/// let _ = ThresholdCrossings::<Checked, u32, FixedI16<U8>, ConstThreshold<256>>::new(ConstThreshold);
/// ```
///
/// Thresholds outside the sample word fail to compile, both at summary construction and via direct
/// [`ThresholdSource::threshold`]:
///
/// ```compile_fail
/// use krabilorean::online::{ConstThreshold, ThresholdRuns};
/// use krabilorean::policy::Checked;
///
/// let _ = ThresholdRuns::<Checked, u32, u8, ConstThreshold<256>>::new(ConstThreshold);
/// ```
///
/// ```compile_fail
/// use krabilorean::online::{ConstThreshold, ThresholdSource};
///
/// let _: u8 = ThresholdSource::threshold(&ConstThreshold::<256>);
/// ```
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ConstThreshold<const VALUE: i64>;

/// Threshold of a fixed-point sample word `S`, encoded in the type as raw bits.
///
/// Zero-sized; see [`ThresholdSource`] for `.bss` placement and code-sharing tradeoffs. Use
/// [`const_fixed_threshold!`](crate::const_fixed_threshold) to write this type from a threshold in
/// sample units. `S` binds the fixed-point type so raw bits from one fractional scale cannot be
/// reused with another.
///
/// Constructing `ConstFixedThreshold`, a summary over it, or reading
/// [`ThresholdSource::threshold`] fails to compile unless `S` is fixed-point and `BITS` fits `S`.
/// Concrete uses of [`Self::NEW`] and `const` evaluation report this under `cargo check`; generic
/// uses and runtime [`Self::new`] or [`Default::default`] calls defer it to monomorphization, so
/// `cargo check` alone does not report them.
///
/// ```
/// use const_fixed::{FixedI32, types::extra::U16};
/// use krabilorean::online::ThresholdRuns;
/// use krabilorean::policy::Checked;
///
/// type Accel = FixedI32<U16>;
/// type Limit = krabilorean::const_fixed_threshold!(Accel, "9.81");
/// let mut over = ThresholdRuns::<Checked, u32, Accel, Limit>::new(Limit::NEW);
/// over.update(Accel::lit("10.5"))?;
/// assert_eq!(over.snapshot().expect("one sample").threshold, Accel::lit("9.81"));
/// # Ok::<(), krabilorean::Error>(())
/// ```
///
/// Integer sample words require [`ConstThreshold`]:
///
/// ```compile_fail
/// use krabilorean::online::{ConstFixedThreshold, ThresholdRuns};
/// use krabilorean::policy::Checked;
///
/// let _ = ThresholdRuns::<Checked, u32, i16, ConstFixedThreshold<i16, 7>>::new(
///     ConstFixedThreshold::NEW,
/// );
/// ```
///
/// Raw bits outside the word fail to compile:
///
/// ```compile_fail
/// use const_fixed::{FixedU8, types::extra::U4};
/// use krabilorean::online::{ConstFixedThreshold, ThresholdCrossings};
/// use krabilorean::policy::Checked;
///
/// type Word = FixedU8<U4>;
/// let _ = ThresholdCrossings::<Checked, u32, Word, ConstFixedThreshold<Word, -1>>::new(
///     ConstFixedThreshold::NEW,
/// );
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConstFixedThreshold<S, const BITS: i64>(PhantomData<fn() -> S>);

impl<S: SampleWord, const BITS: i64> ConstFixedThreshold<S, BITS> {
    /// Validated threshold instance; concrete uses check the threshold under `cargo check`.
    pub const NEW: Self = Self::new();

    /// Creates a validated threshold instance (checked in `const` evaluation or at
    /// monomorphization).
    pub const fn new() -> Self {
        let () = <Self as crate::sealed::ThresholdSource<S>>::VALID;
        Self(PhantomData)
    }
}

impl<S: SampleWord, const BITS: i64> Default for ConstFixedThreshold<S, BITS> {
    fn default() -> Self {
        Self::new()
    }
}

/// Expands to [`ConstFixedThreshold`](crate::online::ConstFixedThreshold) for `Word` and a
/// threshold in sample units.
///
/// `const_fixed_threshold!(Word, "threshold")` parses the literal with `<Word>::lit` at compile
/// time (rounding inexact literals to the nearest representable value, with ties to even) and
/// extracts its raw bits, failing compilation if the literal is invalid or overflows `Word`. The
/// resulting type implements [`ThresholdSource`](crate::online::ThresholdSource) only for `Word`.
///
/// ```
/// use const_fixed::{FixedI16, types::extra::U8};
/// use krabilorean::online::ConstFixedThreshold;
///
/// type Amps = FixedI16<U8>;
/// let _: krabilorean::const_fixed_threshold!(Amps, "-0.5") =
///     ConstFixedThreshold::<Amps, -128>::NEW;
/// ```
///
/// Thresholds parsed for one fractional scale cannot be used with another:
///
/// ```compile_fail,E0599
/// use const_fixed::{FixedI16, types::extra::{U4, U8}};
/// use krabilorean::online::ThresholdCrossings;
/// use krabilorean::policy::Checked;
///
/// type LimitU8 = krabilorean::const_fixed_threshold!(FixedI16<U8>, "1");
/// let _ = ThresholdCrossings::<Checked, u32, FixedI16<U4>, LimitU8>::new(LimitU8::NEW);
/// ```
#[macro_export]
macro_rules! const_fixed_threshold {
    ($word:ty, $threshold:literal $(,)?) => {
        $crate::online::ConstFixedThreshold<
            $word,
            { <$word>::lit($threshold).to_bits() as i64 },
        >
    };
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use const_fixed::types::extra::{U0, U4, U8, U16, U31};
    use const_fixed::{FixedI8, FixedI16, FixedI32, FixedU8, FixedU16, FixedU32};

    use super::{ConstFixedThreshold, ConstThreshold, ThresholdSource, raw_value_fits};
    use crate::online::{OnlineBuilder, ThresholdCrossings, ThresholdRuns};
    use crate::policy::Checked;
    use crate::sample::SampleWord;

    /// Interleaves domain samples with `threshold` neighbors so sweeps exercise repeated crossings
    /// and run resets rather than a single monotonic transition.
    fn samples<S: SampleWord>(threshold: S) -> Vec<S> {
        let (min, max, at) = (S::MIN.to_i64(), S::MAX.to_i64(), threshold.to_i64());
        let raw: Vec<i64> = if S::BITS <= 16 {
            (min..=max).flat_map(|value| [value, at, at - 1]).collect()
        } else {
            let mut raw = Vec::new();
            let mut state = 0x9E37_79B9_7F4A_7C15_u64;
            for _ in 0..2048 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                raw.push(min + (state >> 16) as i64 % (max - min + 1));
            }
            raw.extend([at - 1, at, at + 1, min, max, at + 1, at - 1, at]);
            raw.iter().flat_map(|&value| [value, at]).collect()
        };
        raw.into_iter().filter_map(S::try_from_i64).collect()
    }

    fn check<S: SampleWord, T: ThresholdSource<S>>(marker: T, raw: i64) {
        let threshold = S::try_from_i64(raw).expect("the threshold fits");
        assert_eq!(marker.threshold(), threshold);
        let samples = samples(threshold);

        let mut crossings = ThresholdCrossings::<Checked, u32, S>::new(threshold);
        let mut constant = ThresholdCrossings::<Checked, u32, S, T>::new(marker);
        let mut runs = ThresholdRuns::<Checked, u32, S>::new(threshold);
        let mut constant_runs = ThresholdRuns::<Checked, u32, S, T>::new(marker);
        for &sample in &samples {
            assert_eq!(constant.update(sample), crossings.update(sample), "{raw}");
            assert_eq!(constant.snapshot(), crossings.snapshot(), "{raw}");
            assert_eq!(constant_runs.update(sample), runs.update(sample), "{raw}");
            assert_eq!(constant_runs.snapshot(), runs.snapshot(), "{raw}");
        }

        let (older, newer) = samples.split_at(samples.len() / 3);
        let mut split = ThresholdCrossings::<Checked, u32, S, T>::new(marker);
        let mut tail = split;
        let mut split_runs = ThresholdRuns::<Checked, u32, S, T>::new(marker);
        let mut tail_runs = split_runs;
        for &sample in older {
            split.update(sample).expect("update");
            split_runs.update(sample).expect("update");
        }
        for &sample in newer {
            tail.update(sample).expect("update");
            tail_runs.update(sample).expect("update");
        }
        split
            .merge(&tail)
            .expect("constant thresholds always match");
        split_runs
            .merge(&tail_runs)
            .expect("constant thresholds always match");
        assert_eq!(split.snapshot(), crossings.snapshot(), "{raw}");
        assert_eq!(split_runs.snapshot(), runs.snapshot(), "{raw}");
    }

    #[test]
    fn raw_threshold_validator_rejects_out_of_word_values() {
        assert!(raw_value_fits::<i8>(-128));
        assert!(raw_value_fits::<i8>(127));
        assert!(!raw_value_fits::<i8>(-129));
        assert!(!raw_value_fits::<i8>(128));
        assert!(raw_value_fits::<FixedU8<U4>>(0));
        assert!(raw_value_fits::<FixedU8<U4>>(255));
        assert!(!raw_value_fits::<FixedU8<U4>>(-1));
        assert!(!raw_value_fits::<FixedU8<U4>>(256));
    }

    #[test]
    fn integer_constant_thresholds_count_like_runtime_thresholds() {
        check::<i8, _>(ConstThreshold::<-128>, -128);
        check::<i8, _>(ConstThreshold::<127>, 127);
        check::<i8, _>(ConstThreshold::<-3>, -3);
        check::<u8, _>(ConstThreshold::<0>, 0);
        check::<u8, _>(ConstThreshold::<255>, 255);
        check::<u8, _>(ConstThreshold::<100>, 100);
        check::<i16, _>(ConstThreshold::<-32_768>, -32_768);
        check::<i16, _>(ConstThreshold::<32_767>, 32_767);
        check::<i16, _>(ConstThreshold::<4000>, 4000);
        check::<u16, _>(ConstThreshold::<0>, 0);
        check::<u16, _>(ConstThreshold::<65_535>, 65_535);
        check::<i32, _>(ConstThreshold::<{ i32::MIN as i64 }>, i32::MIN.into());
        check::<i32, _>(ConstThreshold::<{ i32::MAX as i64 }>, i32::MAX.into());
        check::<i32, _>(ConstThreshold::<-1_000_000>, -1_000_000);
        check::<u32, _>(ConstThreshold::<0>, 0);
        check::<u32, _>(ConstThreshold::<{ u32::MAX as i64 }>, u32::MAX.into());
        check::<u32, _>(ConstThreshold::<{ 1 << 31 }>, 1 << 31);
    }

    #[test]
    fn fixed_point_constant_thresholds_count_like_runtime_thresholds() {
        check::<FixedI8<U4>, _>(ConstFixedThreshold::<FixedI8<U4>, -128>::NEW, -128);
        check::<FixedI8<U4>, _>(ConstFixedThreshold::<FixedI8<U4>, 127>::NEW, 127);
        check::<FixedU8<U4>, _>(ConstFixedThreshold::<FixedU8<U4>, 40>::NEW, 40);
        check::<FixedI8<U0>, _>(ConstFixedThreshold::<FixedI8<U0>, 5>::NEW, 5);
        check::<FixedI16<U8>, _>(ConstFixedThreshold::<FixedI16<U8>, -32_768>::NEW, -32_768);
        check::<FixedI16<U8>, _>(ConstFixedThreshold::<FixedI16<U8>, 2560>::NEW, 2560);
        check::<FixedU16<U16>, _>(ConstFixedThreshold::<FixedU16<U16>, 65_535>::NEW, 65_535);
        check::<FixedI32<U16>, _>(
            ConstFixedThreshold::<FixedI32<U16>, { i32::MIN as i64 }>::NEW,
            i32::MIN.into(),
        );
        check::<FixedI32<U16>, _>(ConstFixedThreshold::<FixedI32<U16>, 642_908>::NEW, 642_908);
        check::<FixedU32<U31>, _>(
            ConstFixedThreshold::<FixedU32<U31>, { u32::MAX as i64 }>::NEW,
            u32::MAX.into(),
        );
    }

    #[test]
    fn the_fixed_threshold_macro_takes_the_bits_of_the_threshold() {
        type Accel = FixedI32<U16>;
        type Limit = crate::const_fixed_threshold!(Accel, "9.81");
        let marker: Limit = Limit::new();
        assert_eq!(marker, Limit::default());
        assert_eq!(
            ThresholdSource::<Accel>::threshold(&marker),
            Accel::lit("9.81")
        );
        let _: crate::const_fixed_threshold!(FixedU8<U4>, "15.9375",) =
            ConstFixedThreshold::<FixedU8<U4>, 255>::NEW;
    }

    #[test]
    fn constant_thresholds_carry_no_state() {
        let runtime = ThresholdCrossings::<Checked, u32, i16>::new(4000);
        let constant =
            ThresholdCrossings::<Checked, u32, i16, ConstThreshold<4000>>::new(ConstThreshold);
        assert_eq!(
            size_of_val(&runtime) - size_of_val(&constant),
            size_of::<i16>().next_multiple_of(align_of::<u32>())
        );
        assert_eq!(size_of::<ConstThreshold<4000>>(), 0);
        assert_eq!(size_of::<ConstFixedThreshold<FixedI16<U8>, 4000>>(), 0);
    }

    #[test]
    fn runtime_thresholds_keep_their_const_accessor_and_merge_check() {
        const CROSSINGS: ThresholdCrossings<Checked, u32, i16> = ThresholdCrossings::new(4000);
        const THRESHOLD: i16 = CROSSINGS.threshold();
        const RUNS: ThresholdRuns<Checked, u32, i16> = ThresholdRuns::new(-7);
        assert_eq!((THRESHOLD, RUNS.threshold()), (4000, -7));
        let mut other = ThresholdCrossings::<Checked, u32, i16>::new(4001);
        other.update(5).expect("update");
        let mut crossings = CROSSINGS;
        assert_eq!(
            crossings.merge(&other),
            Err(crate::Error::InvalidConfiguration)
        );
    }

    #[test]
    fn the_builder_selects_constant_thresholds_beside_runtime_thresholds() {
        let mut runtime = OnlineBuilder::<i16>::new()
            .threshold_crossings::<Checked, u32>(4000)
            .threshold_runs::<Checked, u32>(4000)
            .build();
        let mut constant = OnlineBuilder::<i16>::new()
            .threshold_crossings_with::<Checked, u32, _>(ConstThreshold::<4000>)
            .threshold_runs_with::<Checked, u32, _>(ConstThreshold::<4000>)
            .build();
        for sample in [3900, 4000, 4100, 3999, 4001, 4001] {
            runtime.update(sample).expect("update");
            constant.update(sample).expect("update");
        }
        let (runtime, constant) = (runtime.snapshot(), constant.snapshot());
        assert_eq!(constant.crossings, runtime.crossings);
        assert_eq!(constant.runs, runtime.runs);
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_constant_thresholds_are_const_evaluable_on_nightly() {
        const SNAPSHOT: (u8, u8, i16) = {
            let mut left =
                ThresholdCrossings::<Checked, u8, i16, ConstThreshold<10>>::new(ConstThreshold);
            let mut right = left;
            assert!(left.update(5).is_ok());
            assert!(right.update(10).is_ok());
            assert!(left.merge(&right).is_ok());
            let mut runs =
                ThresholdRuns::<Checked, u8, i16, ConstThreshold<10>>::new(ConstThreshold);
            assert!(runs.update(11).is_ok());
            match (left.snapshot(), runs.snapshot()) {
                (Some(c), Some(r)) => (c.rising, r.longest_run, r.threshold),
                _ => unreachable!(),
            }
        };
        assert_eq!(SNAPSHOT, (1, 1, 10));
    }
}
