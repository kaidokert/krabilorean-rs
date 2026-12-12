//! Fixed-capacity [`MergeableOnline`] profile groups indexed by [`GroupId`] or linear key [`Band`].

use core::marker::PhantomData;
use core::num::NonZeroUsize;

use crate::Error;
use crate::distribution::Occupancy;
use crate::histogram::{HistogramBounds, HistogramClass, LinearBounds, bins_are_valid};
use crate::metadata::{
    BandedDescriptor, Complexity, ComposedId, Descriptor, FieldShape, FieldUnit, History,
    KRABILOREAN_STRATIFIED_V1, Representation, StratifiedDescriptor, word_id,
};
use crate::online::{EmptyOnlineProfile, MergeableOnline};
use crate::policy::{Checked, CounterWord};
use crate::sample::HistogramWord;

word_id!(
    StratifiedId<C: CounterWord>,
    "org.krabilorean/online/stratified",
    ["direct-index-", C::NAME],
    "v1"
);

/// Descriptor of per-group sample counts for [`Stratified`] counted in `C`.
pub const fn stratified_descriptor<C: CounterWord>() -> Descriptor {
    Descriptor {
        id: ComposedId::<StratifiedId<C>>::ID,
        history: History::Cumulative,
        representation: Representation::Count,
        minimum_samples: 0,
        complexity: Complexity::Constant,
        provenance: KRABILOREAN_STRATIFIED_V1,
        unit: FieldUnit::Count,
        shape: &FieldShape::Series { axis: "group" },
    }
}

word_id!(
    BandedId<X: HistogramWord, C: CounterWord>,
    "org.krabilorean/online/stratified",
    ["linear-band-", X::NAME, "-", C::NAME],
    "v1"
);

/// Descriptor of below-range, per-band, and above-range sample counts for [`Banded`] over key `X` counted in `C`.
pub const fn banded_descriptor<X: HistogramWord, C: CounterWord>() -> Descriptor {
    Descriptor {
        id: ComposedId::<BandedId<X, C>>::ID,
        history: History::Cumulative,
        representation: Representation::Count,
        minimum_samples: 0,
        complexity: Complexity::Constant,
        provenance: KRABILOREAN_STRATIFIED_V1,
        unit: FieldUnit::Count,
        shape: &FieldShape::Series {
            axis: "linear-band",
        },
    }
}

/// Returns whether a [`Stratified`] container may hold `GROUPS` groups (`GROUPS >= 1`).
pub const fn stratified_groups_are_valid<const GROUPS: usize>() -> bool {
    GROUPS > 0
}

/// Validated zero-based group index strictly below `GROUPS`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct GroupId<const GROUPS: usize> {
    one_based: NonZeroUsize,
}

const _: () =
    assert!(core::mem::size_of::<Option<GroupId<1>>>() == core::mem::size_of::<GroupId<1>>());

impl<const GROUPS: usize> GroupId<GROUPS> {
    /// Returns group `index`, or `None` when `index >= GROUPS`.
    pub const fn new(index: usize) -> Option<Self> {
        if index < GROUPS {
            Some(Self {
                one_based: NonZeroUsize::MIN.saturating_add(index),
            })
        } else {
            None
        }
    }

    const fn from_clamped_nonempty(index: usize) -> Self {
        let last = GROUPS.saturating_sub(1);
        let clamped = if index < last { index } else { last };
        Self {
            one_based: NonZeroUsize::MIN.saturating_add(clamped),
        }
    }

    /// Returns the zero-based group index (`< GROUPS`).
    pub const fn get(self) -> usize {
        self.one_based.get() - 1
    }
}

const fn slot<const GROUPS: usize>(group: GroupId<GROUPS>) -> usize {
    // `GroupId` guarantees `GROUPS >= 1` and `index < GROUPS`, so clamping is an identity.
    let index = group.get();
    let last = GROUPS.saturating_sub(1);
    if index < last { index } else { last }
}

/// Static storage sizes and per-merge profile count for a [`Stratified`] or [`Banded`] container.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StratifiedRequirements {
    /// Number of profile groups.
    pub groups: usize,
    /// Bytes in one group profile (also the max transient profile scratch held by container `merge`).
    pub profile_bytes: usize,
    /// Bytes in the complete container value.
    pub container_bytes: usize,
    /// Profile merges performed by a successful container `merge` (`2 * GROUPS - 1`).
    pub merges: usize,
}

/// `GROUPS` identically configured [`MergeableOnline`] profiles indexed by [`GroupId`], with checked per-group sample counts.
///
/// ```
/// use krabilorean::policy::Checked;
/// use krabilorean::profiles::core_merge_profile;
/// use krabilorean::stratified::{GroupId, Stratified};
///
/// let g0 = GroupId::<2>::new(0).expect("in range");
/// let g1 = GroupId::<2>::new(1).expect("in range");
/// let mut groups = Stratified::<_, 2, u32>::new(core_merge_profile::<Checked, i16>())?;
/// groups.update(g0, -12)?;
/// groups.update(g0, 18)?;
/// groups.update(g1, 7)?;
/// assert_eq!((groups.group_samples(g0), groups.group_samples(g1)), (2, 1));
/// assert_eq!(groups.group(g0).snapshot().moments.expect("non-empty").sum, 6);
/// # Ok::<(), krabilorean::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Stratified<P, const GROUPS: usize, C> {
    groups: [P; GROUPS],
    samples: [C; GROUPS],
}

impl<P: MergeableOnline, const GROUPS: usize, C: CounterWord> Stratified<P, GROUPS, C> {
    /// Creates empty groups from an [`EmptyOnlineProfile`], usable in `const` contexts.
    pub const fn from_empty(template: EmptyOnlineProfile<P>) -> Result<Self, Error> {
        if !stratified_groups_are_valid::<GROUPS>() {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self::assemble_empty(template.into_profile()))
    }

    const fn assemble_empty(profile: P) -> Self {
        Self {
            groups: [profile; GROUPS],
            samples: [C::ZERO; GROUPS],
        }
    }

    /// Returns the static semantics and group count.
    pub const fn descriptor(&self) -> StratifiedDescriptor {
        StratifiedDescriptor {
            samples: const { stratified_descriptor::<C>() },
            groups: GROUPS,
        }
    }

    /// Returns static storage sizes and per-merge profile count.
    pub const fn requirements(&self) -> StratifiedRequirements {
        StratifiedRequirements {
            groups: GROUPS,
            profile_bytes: core::mem::size_of::<P>(),
            container_bytes: core::mem::size_of::<Self>(),
            merges: GROUPS.saturating_mul(2).saturating_sub(1),
        }
    }

    /// Borrows the profile of `group`.
    pub const fn group(&self, group: GroupId<GROUPS>) -> &P {
        &self.groups[slot(group)]
    }

    /// Returns accepted samples in `group` since construction or reset (including merged counts).
    pub const fn group_samples(&self, group: GroupId<GROUPS>) -> C {
        self.samples[slot(group)]
    }

    /// Borrows all group profiles in group order.
    pub const fn groups(&self) -> &[P; GROUPS] {
        &self.groups
    }
}

c0nst::c0nst! {
    impl<P: MergeableOnline, const GROUPS: usize, C: CounterWord> Stratified<P, GROUPS, C> {
        c0nst fn new_nonempty(mut profile: P) -> Self
        where
            P: [c0nst] MergeableOnline,
        {
            profile.reset();
            Self::assemble_empty(profile)
        }

        /// Creates `GROUPS` empty groups with `profile`'s configuration, resetting any prior state.
        pub c0nst fn new(profile: P) -> Result<Self, Error>
        where
            P: [c0nst] MergeableOnline,
        {
            if !stratified_groups_are_valid::<GROUPS>() {
                return Err(Error::InvalidConfiguration);
            }
            Ok(Self::new_nonempty(profile))
        }

        /// Updates `group` and its checked sample count transactionally.
        #[allow(clippy::question_mark)]
        pub c0nst fn update(&mut self, group: GroupId<GROUPS>, sample: P::Sample) -> Result<(), Error>
        where
            P: [c0nst] MergeableOnline,
            C: [c0nst] CounterWord,
        {
            let index = slot(group);
            let samples = match C::add::<Checked>(self.samples[index], C::ONE) {
                Ok(samples) => samples.value,
                Err(error) => return Err(error),
            };
            if let Err(error) = self.groups[index].update(sample) {
                return Err(error);
            }
            self.samples[index] = samples;
            Ok(())
        }

        /// Appends each group of `newer` into `self` with checked sample-count addition, transactionally.
        #[allow(clippy::question_mark)]
        pub c0nst fn merge(&mut self, newer: &Self) -> Result<(), Error>
        where
            P: [c0nst] MergeableOnline,
            C: [c0nst] CounterWord,
        {
            let mut index = 0;
            while index < GROUPS {
                if let Err(error) = C::add::<Checked>(self.samples[index], newer.samples[index]) {
                    return Err(error);
                }
                index += 1;
            }
            let last = GROUPS.saturating_sub(1);
            let mut probe_index = 0;
            while probe_index < last {
                let mut probe = self.groups[probe_index];
                if let Err(error) = probe.merge(&newer.groups[probe_index]) {
                    return Err(error);
                }
                probe_index += 1;
            }
            if let Err(error) = self.groups[last].merge(&newer.groups[last]) {
                return Err(error);
            }
            let mut commit = 0;
            while commit < last {
                let _ = self.groups[commit].merge(&newer.groups[commit]);
                commit += 1;
            }
            let mut count_index = 0;
            while count_index < GROUPS {
                if let Ok(samples) =
                    C::add::<Checked>(self.samples[count_index], newer.samples[count_index])
                {
                    self.samples[count_index] = samples.value;
                }
                count_index += 1;
            }
            Ok(())
        }

        /// Resets every group profile and sample count to its configured empty state.
        pub c0nst fn reset(&mut self)
        where
            P: [c0nst] MergeableOnline,
        {
            let mut index = 0;
            while index < GROUPS {
                self.groups[index].reset();
                self.samples[index] = C::ZERO;
                index += 1;
            }
        }

        /// Returns how many groups have accepted at least one sample out of `GROUPS`.
        pub c0nst fn occupancy(&self) -> Occupancy
        where
            C: [c0nst] CounterWord,
        {
            let mut occupied = 0;
            let mut index = 0;
            while index < GROUPS {
                if self.samples[index].into_nonzero().is_some() {
                    occupied += 1;
                }
                index += 1;
            }
            Occupancy {
                occupied,
                slots: GROUPS,
            }
        }
    }

    c0nst impl<P: [c0nst] MergeableOnline, const GROUPS: usize, C: [c0nst] CounterWord>
        crate::sealed::MergeableOnline for Stratified<P, GROUPS, C>
    {
    }

    c0nst impl<P: [c0nst] MergeableOnline, const GROUPS: usize, C: [c0nst] CounterWord>
        MergeableOnline for Stratified<P, GROUPS, C>
    {
        type Sample = (GroupId<GROUPS>, P::Sample);

        fn update(&mut self, sample: Self::Sample) -> Result<(), Error> {
            let (group, sample) = sample;
            Stratified::update(self, group, sample)
        }

        fn reset(&mut self) {
            Stratified::reset(self);
        }

        fn merge(&mut self, newer: &Self) -> Result<(), Error> {
            Stratified::merge(self, newer)
        }
    }
}

/// Classification of a key relative to a [`Banded`] container's bounds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Band<const GROUPS: usize> {
    /// Below the lower bound; counted in [`Banded::below`].
    Below,
    /// Within bounds, routed to this band's group.
    Group(GroupId<GROUPS>),
    /// Above the upper bound; counted in [`Banded::above`].
    Above,
}

const _: () = assert!(
    core::mem::size_of::<Option<Band<1>>>() == core::mem::size_of::<Band<1>>()
        && core::mem::size_of::<Result<Band<1>, Error>>() == core::mem::size_of::<Band<1>>()
);

/// Returns whether a [`Banded`] container may hold `GROUPS` linear bands ([`bins_are_valid`]).
pub const fn banded_groups_are_valid<const GROUPS: usize>() -> bool {
    bins_are_valid::<GROUPS>()
}

/// [`Stratified`] groups partitioned into `GROUPS` linear key bands over [`LinearBounds`], with checked `below` and `above` counts.
///
/// ```
/// use krabilorean::histogram::HistogramBounds;
/// use krabilorean::policy::Checked;
/// use krabilorean::profiles::core_merge_profile;
/// use krabilorean::stratified::{Band, Banded, GroupId};
///
/// let bounds = HistogramBounds::<i16>::new(0, 99)?;
/// let mut bands = Banded::<_, 4, u32, i16>::new(bounds, core_merge_profile::<Checked, i16>())?;
/// assert_eq!(bands.update(-5, 10)?, Band::Below);
/// assert_eq!(bands.update(80, 42)?, Band::Group(GroupId::new(3).expect("in range")));
/// assert_eq!((bands.below(), bands.above()), (1, 0));
/// # Ok::<(), krabilorean::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Banded<P, const GROUPS: usize, C, X, B = HistogramBounds<X>> {
    groups: Stratified<P, GROUPS, C>,
    below: C,
    above: C,
    bounds: B,
    key: PhantomData<fn(X)>,
}

impl<P: MergeableOnline, const GROUPS: usize, C: CounterWord, X: HistogramWord, B: LinearBounds<X>>
    Banded<P, GROUPS, C, X, B>
{
    /// Creates empty linear bands over `bounds` from an [`EmptyOnlineProfile`], usable in `const` contexts.
    pub const fn from_empty(bounds: B, template: EmptyOnlineProfile<P>) -> Result<Self, Error> {
        crate::histogram::admit_linear_bounds::<GROUPS, X, B>();
        if !banded_groups_are_valid::<GROUPS>() {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            groups: Stratified::assemble_empty(template.into_profile()),
            below: C::ZERO,
            above: C::ZERO,
            bounds,
            key: PhantomData,
        })
    }

    /// Returns static storage sizes and per-merge profile count.
    pub const fn requirements(&self) -> StratifiedRequirements {
        StratifiedRequirements {
            groups: GROUPS,
            profile_bytes: core::mem::size_of::<P>(),
            container_bytes: core::mem::size_of::<Self>(),
            merges: GROUPS.saturating_mul(2).saturating_sub(1),
        }
    }

    /// Borrows the underlying [`Stratified`] band groups.
    pub const fn groups(&self) -> &Stratified<P, GROUPS, C> {
        &self.groups
    }

    /// Borrows the profile of band `group`.
    pub const fn group(&self, group: GroupId<GROUPS>) -> &P {
        self.groups.group(group)
    }

    /// Returns accepted samples in band `group` since construction or reset (including merged counts).
    pub const fn group_samples(&self, group: GroupId<GROUPS>) -> C {
        self.groups.group_samples(group)
    }

    /// Returns samples whose key fell below the lower bound.
    pub const fn below(&self) -> C {
        self.below
    }

    /// Returns samples whose key fell above the upper bound.
    pub const fn above(&self) -> C {
        self.above
    }
}

c0nst::c0nst! {
    impl<P: MergeableOnline, const GROUPS: usize, C: CounterWord, X: HistogramWord, B: LinearBounds<X>>
        Banded<P, GROUPS, C, X, B>
    {
        /// Creates `GROUPS` empty linear bands over `bounds` with `profile`'s configuration, resetting prior state.
        pub c0nst fn new(bounds: B, profile: P) -> Result<Self, Error>
        where
            P: [c0nst] MergeableOnline,
        {
            crate::histogram::admit_linear_bounds::<GROUPS, X, B>();
            if !banded_groups_are_valid::<GROUPS>() {
                return Err(Error::InvalidConfiguration);
            }
            Ok(Self {
                groups: Stratified::new_nonempty(profile),
                below: C::ZERO,
                above: C::ZERO,
                bounds,
                key: PhantomData,
            })
        }

        /// Returns the configured inclusive key bounds.
        pub c0nst fn bounds(&self) -> HistogramBounds<X>
        where
            X: [c0nst] HistogramWord,
            B: [c0nst] LinearBounds<X>,
        {
            self.bounds.bounds()
        }

        /// Returns the static semantics, band count, and key bounds.
        pub c0nst fn descriptor(&self) -> BandedDescriptor<X>
        where
            X: [c0nst] HistogramWord,
            B: [c0nst] LinearBounds<X>,
        {
            let bounds = self.bounds.bounds();
            BandedDescriptor {
                samples: const { banded_descriptor::<X, C>() },
                groups: GROUPS,
                lower: bounds.lower(),
                upper: bounds.upper(),
            }
        }

        /// Returns the [`Band`] `key` maps to (`floor(offset * GROUPS / span)` when in range, where
        /// `offset = key - lower` and `span = upper - lower + 1` are in raw representable-key steps).
        pub c0nst fn classify(&self, key: X) -> Band<GROUPS>
        where
            X: [c0nst] HistogramWord,
            B: [c0nst] LinearBounds<X>,
        {
            match crate::sealed::LinearBounds::classify::<GROUPS>(&self.bounds, key) {
                HistogramClass::Below => Band::Below,
                HistogramClass::Above => Band::Above,
                // `Banded` enforces `GROUPS >= 1` and `LinearBounds::classify` guarantees `index < GROUPS`.
                HistogramClass::Bin(index) => {
                    Band::Group(GroupId::from_clamped_nonempty(index.get()))
                }
            }
        }

        /// Routes `sample` by `key` into its band (or increments [`Self::below`] / [`Self::above`]) transactionally.
        #[allow(clippy::question_mark)]
        pub c0nst fn update(&mut self, key: X, sample: P::Sample) -> Result<Band<GROUPS>, Error>
        where
            P: [c0nst] MergeableOnline,
            C: [c0nst] CounterWord,
            X: [c0nst] HistogramWord,
            B: [c0nst] LinearBounds<X>,
        {
            let band = self.classify(key);
            match band {
                Band::Below => match C::add::<Checked>(self.below, C::ONE) {
                    Ok(below) => self.below = below.value,
                    Err(error) => return Err(error),
                },
                Band::Above => match C::add::<Checked>(self.above, C::ONE) {
                    Ok(above) => self.above = above.value,
                    Err(error) => return Err(error),
                },
                Band::Group(group) => {
                    if let Err(error) = self.groups.update(group, sample) {
                        return Err(error);
                    }
                }
            }
            Ok(band)
        }

        /// Appends `newer` (requiring matching key bounds) transactionally across all bands and out-of-range counts.
        #[allow(clippy::question_mark)]
        pub c0nst fn merge(&mut self, newer: &Self) -> Result<(), Error>
        where
            P: [c0nst] MergeableOnline,
            C: [c0nst] CounterWord,
            X: [c0nst] HistogramWord,
            B: [c0nst] LinearBounds<X>,
        {
            if !crate::sealed::LinearBounds::matches(&self.bounds, &newer.bounds) {
                return Err(Error::InvalidConfiguration);
            }
            let below = match C::add::<Checked>(self.below, newer.below) {
                Ok(below) => below.value,
                Err(error) => return Err(error),
            };
            let above = match C::add::<Checked>(self.above, newer.above) {
                Ok(above) => above.value,
                Err(error) => return Err(error),
            };
            if let Err(error) = self.groups.merge(&newer.groups) {
                return Err(error);
            }
            self.below = below;
            self.above = above;
            Ok(())
        }

        /// Resets every band profile and sample/out-of-range count to its configured empty state.
        pub c0nst fn reset(&mut self)
        where
            P: [c0nst] MergeableOnline,
        {
            self.groups.reset();
            self.below = C::ZERO;
            self.above = C::ZERO;
        }

        /// Returns how many in-range bands have accepted at least one sample (`below`/`above` excluded).
        pub c0nst fn occupancy(&self) -> Occupancy
        where
            C: [c0nst] CounterWord,
        {
            self.groups.occupancy()
        }
    }

    c0nst impl<
        P: [c0nst] MergeableOnline,
        const GROUPS: usize,
        C: [c0nst] CounterWord,
        X: [c0nst] HistogramWord,
        B: [c0nst] LinearBounds<X>,
    > crate::sealed::MergeableOnline for Banded<P, GROUPS, C, X, B>
    {
    }

    c0nst impl<
        P: [c0nst] MergeableOnline,
        const GROUPS: usize,
        C: [c0nst] CounterWord,
        X: [c0nst] HistogramWord,
        B: [c0nst] LinearBounds<X>,
    > MergeableOnline for Banded<P, GROUPS, C, X, B>
    {
        type Sample = (X, P::Sample);

        fn update(&mut self, sample: Self::Sample) -> Result<(), Error> {
            let (key, sample) = sample;
            match Banded::update(self, key, sample) {
                Ok(_) => Ok(()),
                Err(error) => Err(error),
            }
        }

        fn reset(&mut self) {
            Banded::reset(self);
        }

        fn merge(&mut self, newer: &Self) -> Result<(), Error> {
            Banded::merge(self, newer)
        }
    }
}

#[cfg(all(test, feature = "nightly"))]
mod nightly_tests {
    use super::{Band, Banded, GroupId, Stratified};
    use crate::histogram::ConstBounds;
    use crate::policy::Checked;
    use crate::profiles::{CoreMergeProfile, core_merge_profile};

    #[test]
    fn c0nst_stratified_evaluates_in_const() {
        const SUMMARY: (u32, u32, usize, i64) = {
            let (Some(zero), Some(two)) = (GroupId::<3>::new(0), GroupId::<3>::new(2)) else {
                panic!("in range");
            };
            let Ok(mut older) =
                Stratified::<CoreMergeProfile<Checked, i16>, 3, u32>::new(core_merge_profile())
            else {
                panic!("valid group count");
            };
            let mut newer = older;
            assert!(older.update(zero, -4).is_ok());
            assert!(newer.update(zero, 10).is_ok());
            assert!(newer.update(two, 6).is_ok());
            assert!(older.merge(&newer).is_ok());
            let sum = match older.group(zero).snapshot().moments {
                Some(moments) => moments.sum,
                None => 0,
            };
            (
                older.group_samples(zero),
                older.group_samples(two),
                older.occupancy().occupied,
                sum,
            )
        };
        assert_eq!(SUMMARY, (2, 1, 2, 6));
    }

    #[test]
    fn c0nst_banded_evaluates_in_const() {
        type Bands = Banded<CoreMergeProfile<Checked, i16>, 4, u32, i16, ConstBounds<0, 99>>;
        const SUMMARY: (u32, u32, u32, usize, i16, i16) = {
            let Ok(mut older) = Bands::new(ConstBounds, core_merge_profile()) else {
                panic!("valid bands");
            };
            let mut newer = older;
            assert!(matches!(older.update(-1, 5), Ok(Band::Below)));
            assert!(matches!(newer.update(99, 5), Ok(Band::Group(_))));
            assert!(matches!(newer.update(100, 5), Ok(Band::Above)));
            assert!(older.merge(&newer).is_ok());
            let desc = older.descriptor();
            let Some(last) = GroupId::new(3) else {
                panic!("in range");
            };
            (
                older.below(),
                older.above(),
                older.group_samples(last),
                older.occupancy().occupied,
                desc.lower,
                desc.upper,
            )
        };
        assert_eq!(SUMMARY, (1, 1, 1, 1, 0, 99));
    }
}

#[cfg(test)]
mod tests {
    use core::mem::size_of;

    use const_fixed::FixedI16;
    use const_fixed::types::extra::U8;

    use super::{
        Band, Banded, GroupId, Stratified, banded_groups_are_valid, stratified_groups_are_valid,
    };
    use crate::Error;
    use crate::distribution::Occupancy;
    use crate::histogram::{
        ConstBounds, ConstFixedBounds, HistogramBounds, LinearBounds, PrecomputedBounds,
    };
    use crate::interval::IntervalHistory;
    use crate::online::{MergeableOnline, OnlineBuilder};
    use crate::policy::Checked;
    use crate::profiles::{
        CoreMergeProfile, FullMergeProfile, FullMergeProfileConfig, IntervalShapeProfile,
        core_merge_empty, core_merge_profile, interval_shape_empty, interval_shape_profile,
    };

    const GROUPS: usize = 3;
    const BANDS: usize = 4;
    const LOWER: i16 = -100;
    const UPPER: i16 = 106;

    type FullProfile = FullMergeProfile<5, Checked, i16>;
    type Groups = Stratified<FullProfile, GROUPS, u32>;
    type CoreProfile = CoreMergeProfile<Checked, i16>;
    type RuntimeBanded = Banded<CoreProfile, BANDS, u32, i16>;

    const CONST_GROUPS: Result<Stratified<CoreProfile, 4, u32>, Error> =
        Stratified::from_empty(core_merge_empty());
    const CONST_ZERO_GROUPS: Result<Stratified<CoreProfile, 0, u32>, Error> =
        Stratified::from_empty(core_merge_empty());

    const CONST_BANDS: Result<Banded<CoreProfile, BANDS, u32, i16, ConstBounds<-100, 106>>, Error> =
        Banded::from_empty(ConstBounds, core_merge_empty());
    const CONST_ZERO_BANDS: Result<
        Banded<CoreProfile, 0, u32, i16, ConstBounds<-100, 106>>,
        Error,
    > = Banded::from_empty(ConstBounds, core_merge_empty());

    fn full_profile_with(lower: i16, upper: i16) -> FullProfile {
        let bounds = HistogramBounds::new(lower, upper).expect("valid bounds");
        FullMergeProfileConfig::new(bounds, 3)
            .build::<5, Checked>()
            .expect("valid profile")
    }

    fn full_profile() -> FullProfile {
        full_profile_with(-10, 10)
    }

    fn gid(index: usize) -> GroupId<GROUPS> {
        GroupId::new(index).expect("in range")
    }

    fn bid(index: usize) -> GroupId<BANDS> {
        GroupId::new(index).expect("in range")
    }

    fn group_stream() -> Vec<(GroupId<GROUPS>, i16)> {
        [
            (0, -10),
            (1, 10),
            (0, -11),
            (1, 11),
            (0, 0),
            (0, 0),
            (0, 0),
            (1, 3),
            (1, -3),
            (1, 3),
            (1, -3),
            (0, 7),
            (2, i16::MIN),
            (2, i16::MAX),
            (0, 4),
            (1, 4),
            (2, 4),
            (0, -4),
            (2, 0),
            (1, 9),
            (0, 2),
            (2, 2),
            (2, 3),
            (2, 3),
        ]
        .into_iter()
        .map(|(g, s)| (gid(g), s))
        .collect()
    }

    fn build_stratified(samples: &[(GroupId<GROUPS>, i16)]) -> Groups {
        let mut groups = Groups::new(full_profile()).expect("valid");
        for &(g, s) in samples {
            groups.update(g, s).expect("headroom");
        }
        groups
    }

    fn oracle_groups(samples: &[(GroupId<GROUPS>, i16)]) -> [(FullProfile, u32); GROUPS] {
        core::array::from_fn(|idx| {
            let mut single = full_profile();
            let mut count = 0;
            for &(g, s) in samples {
                if g.get() == idx {
                    single.update(s).expect("headroom");
                    count += 1;
                }
            }
            (single, count)
        })
    }

    fn runtime_bounds() -> HistogramBounds<i16> {
        HistogramBounds::new(LOWER, UPPER).expect("ordered")
    }

    fn oracle_band(key: i16) -> Band<BANDS> {
        let (key, lower, upper) = (i64::from(key), i64::from(LOWER), i64::from(UPPER));
        if key < lower {
            Band::Below
        } else if key > upper {
            Band::Above
        } else {
            let idx = (key - lower) * BANDS as i64 / (upper - lower + 1);
            Band::Group(GroupId::new(idx as usize).expect("in range"))
        }
    }

    fn band_stream() -> Vec<(i16, i16)> {
        let mut out = vec![
            (LOWER, 1),
            (UPPER, 2),
            (LOWER - 1, 3),
            (UPPER + 1, 4),
            (i16::MIN, 5),
            (i16::MAX, 6),
            (-49, 7),
            (-48, 8),
            (3, 9),
            (4, 10),
            (55, 11),
            (56, 12),
            (0, 0),
            (0, 0),
            (0, 0),
            (90, i16::MAX),
            (90, i16::MIN),
            (90, 0),
        ];
        for step in 0..12_i16 {
            out.push((LOWER + step * 19, if step % 2 == 0 { 7 } else { -7 }));
        }
        out
    }

    fn build_banded<B: LinearBounds<i16>>(
        bounds: B,
        samples: &[(i16, i16)],
    ) -> Banded<CoreProfile, BANDS, u32, i16, B> {
        let mut banded =
            Banded::<CoreProfile, BANDS, u32, i16, B>::new(bounds, core_merge_profile())
                .expect("valid");
        for &(k, s) in samples {
            banded.update(k, s).expect("headroom");
        }
        banded
    }

    #[test]
    fn group_ids_capacities_requirements_and_const_templates_hold() {
        assert_eq!(GroupId::<3>::new(0).map(GroupId::get), Some(0));
        assert_eq!(GroupId::<3>::new(2).map(GroupId::get), Some(2));
        assert!(GroupId::<3>::new(0) < GroupId::<3>::new(2));
        assert_eq!(GroupId::<3>::new(3), None);
        assert_eq!(GroupId::<3>::new(usize::MAX), None);
        assert_eq!(GroupId::<0>::new(0), None);
        assert!(!stratified_groups_are_valid::<0>());
        assert!(stratified_groups_are_valid::<1>());
        assert!(!banded_groups_are_valid::<0>());
        assert!(banded_groups_are_valid::<1>());

        assert_eq!(
            Stratified::<FullProfile, 0, u32>::new(full_profile()),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            Stratified::<CoreProfile, 0, u32>::from_empty(core_merge_empty()),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            Banded::<CoreProfile, 0, u32, i16>::new(runtime_bounds(), core_merge_profile()),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            Banded::<CoreProfile, 0, u32, i16>::from_empty(runtime_bounds(), core_merge_empty()),
            Err(Error::InvalidConfiguration)
        );

        let groups = Groups::new(full_profile()).unwrap();
        let req = groups.requirements();
        assert_eq!(
            (
                req.groups,
                req.merges,
                req.profile_bytes,
                req.container_bytes
            ),
            (
                GROUPS,
                2 * GROUPS - 1,
                size_of::<FullProfile>(),
                size_of::<Groups>()
            )
        );
        let mut single = Stratified::<CoreProfile, 1, u32>::new(core_merge_profile()).unwrap();
        assert_eq!(single.requirements().merges, 1);
        let one_group = GroupId::<1>::new(0).unwrap();
        single.update(one_group, 4).unwrap();
        let other_single = single;
        single.merge(&other_single).unwrap();
        assert_eq!(single.group_samples(one_group), 2);

        let bands = RuntimeBanded::new(runtime_bounds(), core_merge_profile()).unwrap();
        let breq = bands.requirements();
        assert_eq!(
            (
                breq.groups,
                breq.merges,
                breq.profile_bytes,
                breq.container_bytes
            ),
            (
                BANDS,
                2 * BANDS - 1,
                size_of::<CoreProfile>(),
                size_of::<RuntimeBanded>()
            )
        );
        assert_eq!(bands.bounds(), runtime_bounds());
        assert_eq!(bands.groups().occupancy().slots, BANDS);

        assert_eq!(CONST_ZERO_GROUPS, Err(Error::InvalidConfiguration));
        assert_eq!(CONST_ZERO_BANDS, Err(Error::InvalidConfiguration));
        assert_eq!(
            Stratified::<CoreProfile, 4, u32>::from_empty(core_merge_empty()),
            CONST_GROUPS
        );
        assert_eq!(
            CONST_GROUPS,
            Stratified::<_, 4, u32>::new(core_merge_profile())
        );
        assert_eq!(
            Banded::<CoreProfile, BANDS, u32, i16, _>::from_empty(
                ConstBounds::<-100, 106>,
                core_merge_empty()
            ),
            CONST_BANDS
        );
        assert_eq!(CONST_BANDS, Ok(build_banded(ConstBounds::<-100, 106>, &[])));

        let mut dirty_core = core_merge_profile::<Checked, i16>();
        dirty_core.update(19).unwrap();
        assert_eq!(
            RuntimeBanded::new(runtime_bounds(), dirty_core).unwrap(),
            bands
        );
    }

    #[test]
    fn stratified_prefixes_three_way_merges_and_interval_history_match_oracle() {
        let samples = group_stream();
        let mut groups = Groups::new(full_profile()).unwrap();
        assert_eq!(
            groups.occupancy(),
            Occupancy {
                occupied: 0,
                slots: GROUPS
            }
        );
        for (accepted, &(g, s)) in samples.iter().enumerate() {
            groups.update(g, s).unwrap();
            let prefix = &samples[..=accepted];
            let oracle = oracle_groups(prefix);
            for (idx, (expected, count)) in oracle.iter().enumerate() {
                assert_eq!(groups.group(gid(idx)), expected);
                assert_eq!(groups.group_samples(gid(idx)), *count);
                assert_eq!(&groups.groups()[idx], expected);
            }
            let occupied = (0..GROUPS)
                .filter(|&idx| prefix.iter().any(|(grp, _)| grp.get() == idx))
                .count();
            assert_eq!(groups.occupancy().occupied, occupied);
        }

        let mut used = full_profile();
        used.update(5).unwrap();
        let fresh = Groups::new(full_profile()).unwrap();
        assert_eq!(Groups::new(used).unwrap(), fresh);
        groups.reset();
        assert_eq!(groups, fresh);

        let whole = build_stratified(&samples);
        for first in 0..=samples.len() {
            for second in first..=samples.len() {
                let mut merged = build_stratified(&samples[..first]);
                merged
                    .merge(&build_stratified(&samples[first..second]))
                    .unwrap();
                merged.merge(&build_stratified(&samples[second..])).unwrap();
                assert_eq!(merged, whole);
            }
        }

        let mut via_trait = Groups::new(full_profile()).unwrap();
        for &item in &samples {
            MergeableOnline::update(&mut via_trait, item).unwrap();
        }
        assert_eq!(via_trait, whole);
        let mut doubled = via_trait;
        MergeableOnline::merge(&mut doubled, &via_trait).unwrap();
        let twice: Vec<_> = samples.iter().chain(&samples).copied().collect();
        assert_eq!(doubled, build_stratified(&twice));
        MergeableOnline::reset(&mut doubled);
        assert_eq!(doubled, fresh);

        let mut history = IntervalHistory::<Groups, 2, u32>::new(fresh);
        for chunk in samples.chunks(8) {
            for &item in chunk {
                history.update(item).unwrap();
            }
            history.rotate().unwrap();
        }
        assert_eq!(
            history.merged_recent(2).unwrap(),
            build_stratified(&samples[8..])
        );
    }

    #[test]
    fn stratified_update_and_merge_errors_preserve_state() {
        let mut count_full =
            Stratified::<_, 2, u8>::new(core_merge_profile::<Checked, i16>()).unwrap();
        let g0 = GroupId::new(0).unwrap();
        let g1 = GroupId::new(1).unwrap();
        for s in 0..255 {
            count_full.update(g1, s).unwrap();
        }
        let before = count_full;
        assert_eq!(count_full.update(g1, 7), Err(Error::Overflow));
        assert_eq!(count_full, before);
        count_full.update(g0, 7).unwrap();
        assert_eq!(
            (count_full.group_samples(g0), count_full.group_samples(g1)),
            (1, 255)
        );

        let extrema_u8 = OnlineBuilder::<i16>::new().extrema::<Checked, u8>().build();
        let mut prof_full = Stratified::<_, 2, u32>::new(extrema_u8).unwrap();
        for s in 0..255 {
            prof_full.update(g0, s).unwrap();
        }
        let before_prof = prof_full;
        assert_eq!(prof_full.update(g0, 7), Err(Error::Overflow));
        assert_eq!(prof_full, before_prof);

        let mut older = Stratified::<_, 3, u8>::new(
            OnlineBuilder::<i16>::new()
                .extrema::<Checked, u32>()
                .build(),
        )
        .unwrap();
        let mut newer = older;
        for (g, count) in [(0, 3), (1, 4), (2, 200)] {
            let g = gid(g);
            for s in 0..count {
                older.update(g, s).unwrap();
                newer.update(g, -s).unwrap();
            }
        }
        let before_merge = older;
        assert_eq!(older.merge(&newer), Err(Error::Overflow));
        assert_eq!(older, before_merge);

        let mut mismatch = build_stratified(&group_stream());
        let other = Groups::new(full_profile_with(-20, 20)).unwrap();
        let before_mismatch = mismatch;
        assert_eq!(mismatch.merge(&other), Err(Error::InvalidConfiguration));
        assert_eq!(mismatch, before_mismatch);

        for failing_group in [1_usize, 2_usize] {
            let mut dest = Stratified::<_, 3, u32>::new(extrema_u8).unwrap();
            let mut src = dest;
            for _ in 0..3 {
                dest.update(gid(0), 5).unwrap();
                src.update(gid(0), -5).unwrap();
            }
            for s in 0..200 {
                dest.update(gid(failing_group), s).unwrap();
            }
            for s in 0..100 {
                src.update(gid(failing_group), s).unwrap();
            }
            let before_dest = dest;
            assert_eq!(dest.merge(&src), Err(Error::Overflow));
            assert_eq!(dest, before_dest);
        }
    }

    #[test]
    fn banded_classifies_every_i16_key_and_matches_oracle_across_bounds_types() {
        fn check_all_keys<B: LinearBounds<i16>>(bounds: B) {
            let b = Banded::<CoreProfile, BANDS, u32, i16, B>::new(bounds, core_merge_profile())
                .unwrap();
            for key in i16::MIN..=i16::MAX {
                assert_eq!(b.classify(key), oracle_band(key));
            }
        }

        check_all_keys(runtime_bounds());
        check_all_keys(PrecomputedBounds::<BANDS, i16>::new(runtime_bounds()).unwrap());
        check_all_keys(ConstBounds::<-100, 106>);

        let samples = band_stream();
        let mut runtime = RuntimeBanded::new(runtime_bounds(), core_merge_profile()).unwrap();
        let mut expected_groups: [(CoreProfile, u32); BANDS] = [(core_merge_profile(), 0); BANDS];
        let (mut exp_below, mut exp_above) = (0_u32, 0_u32);

        for (accepted, &(key, sample)) in samples.iter().enumerate() {
            let band = oracle_band(key);
            assert_eq!(runtime.update(key, sample), Ok(band));
            match band {
                Band::Below => exp_below += 1,
                Band::Above => exp_above += 1,
                Band::Group(g) => {
                    expected_groups[g.get()].0.update(sample).unwrap();
                    expected_groups[g.get()].1 += 1;
                }
            }
            for (idx, (prof, count)) in expected_groups.iter().enumerate() {
                assert_eq!(runtime.group(bid(idx)), prof);
                assert_eq!(runtime.group_samples(bid(idx)), *count);
            }
            assert_eq!((runtime.below(), runtime.above()), (exp_below, exp_above));
            let total = runtime.below()
                + runtime.above()
                + (0..BANDS)
                    .map(|i| runtime.group_samples(bid(i)))
                    .sum::<u32>();
            assert_eq!(total as usize, accepted + 1);
        }

        let pre = PrecomputedBounds::<BANDS, i16>::new(runtime_bounds()).unwrap();
        assert_eq!(build_banded(pre, &samples).groups(), runtime.groups());
        assert_eq!(
            build_banded(ConstBounds::<-100, 106>, &samples).groups(),
            runtime.groups()
        );

        for first in 0..=samples.len() {
            for second in first..=samples.len() {
                let mut merged = build_banded(runtime_bounds(), &samples[..first]);
                merged
                    .merge(&build_banded(runtime_bounds(), &samples[first..second]))
                    .unwrap();
                merged
                    .merge(&build_banded(runtime_bounds(), &samples[second..]))
                    .unwrap();
                assert_eq!(merged, runtime);
            }
        }

        type Amps = FixedI16<U8>;
        let fixed_const = Banded::<CoreProfile, BANDS, u32, Amps, _>::new(
            ConstFixedBounds::<Amps, -100, 106>::NEW,
            core_merge_profile(),
        )
        .unwrap();
        let fixed_bounds =
            HistogramBounds::new(Amps::from_bits(LOWER), Amps::from_bits(UPPER)).unwrap();
        assert_eq!(fixed_const.bounds(), fixed_bounds);
        assert_eq!(
            fixed_const.classify(Amps::from_bits(UPPER)),
            oracle_band(UPPER)
        );
    }

    #[test]
    fn banded_errors_trait_delegation_and_adaptive_profile_composition_hold() {
        let mut edge_full =
            Banded::<CoreProfile, BANDS, u8, i16>::new(runtime_bounds(), core_merge_profile())
                .unwrap();
        for _ in 0..255 {
            edge_full.update(LOWER - 1, 0).unwrap();
            edge_full.update(UPPER + 1, 0).unwrap();
        }
        let before_edge = edge_full;
        assert_eq!(edge_full.update(i16::MIN, 0), Err(Error::Overflow));
        assert_eq!(edge_full.update(i16::MAX, 0), Err(Error::Overflow));
        assert_eq!(
            MergeableOnline::update(&mut edge_full, (i16::MIN, 0)),
            Err(Error::Overflow)
        );
        assert_eq!(edge_full, before_edge);

        let extrema_u8 = OnlineBuilder::<i16>::new().extrema::<Checked, u8>().build();
        let mut prof_full =
            Banded::<_, BANDS, u32, i16>::new(runtime_bounds(), extrema_u8).unwrap();
        for s in 0..255 {
            prof_full.update(LOWER, s).unwrap();
        }
        let before_prof = prof_full;
        assert_eq!(prof_full.update(LOWER, 0), Err(Error::Overflow));
        assert_eq!(prof_full, before_prof);

        let mut older_bounds = build_banded(runtime_bounds(), &band_stream());
        let other_bounds = build_banded(
            HistogramBounds::new(LOWER, UPPER + 1).unwrap(),
            &band_stream(),
        );
        let before_bounds = older_bounds;
        assert_eq!(
            older_bounds.merge(&other_bounds),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(older_bounds, before_bounds);

        // Overflow on `below` in `Banded::merge`.
        let make_below = |n: usize| {
            let mut b =
                Banded::<CoreProfile, BANDS, u8, i16>::new(runtime_bounds(), core_merge_profile())
                    .unwrap();
            for _ in 0..n {
                b.update(LOWER - 1, 0).unwrap();
            }
            b
        };
        let mut b_old = make_below(200);
        let b_before = b_old;
        assert_eq!(b_old.merge(&make_below(100)), Err(Error::Overflow));
        assert_eq!(b_old, b_before);

        // Overflow on `above` in `Banded::merge`.
        let make_above = |n: usize| {
            let mut b =
                Banded::<CoreProfile, BANDS, u8, i16>::new(runtime_bounds(), core_merge_profile())
                    .unwrap();
            b.update(LOWER - 1, 0).unwrap();
            for _ in 0..n {
                b.update(UPPER + 1, 0).unwrap();
            }
            b
        };
        let mut a_old = make_above(200);
        let a_before = a_old;
        assert_eq!(a_old.merge(&make_above(100)), Err(Error::Overflow));
        assert_eq!(a_old, a_before);

        // Overflow in band `groups.merge` after `below` and `above` succeeded.
        let make_band = |n: usize| {
            let mut b =
                Banded::<CoreProfile, BANDS, u8, i16>::new(runtime_bounds(), core_merge_profile())
                    .unwrap();
            b.update(LOWER - 1, 0).unwrap();
            b.update(UPPER + 1, 0).unwrap();
            for _ in 0..n {
                b.update(UPPER, 0).unwrap();
            }
            b
        };
        let mut g_old = make_band(200);
        let g_before = g_old;
        assert_eq!(g_old.merge(&make_band(100)), Err(Error::Overflow));
        assert_eq!(g_old, g_before);

        let mut shape_bands = Banded::<IntervalShapeProfile<2, 4, i16>, 2, u32, i16>::from_empty(
            HistogramBounds::new(-50, 49).unwrap(),
            interval_shape_empty(),
        )
        .unwrap();
        let mut shape_other = Banded::<IntervalShapeProfile<2, 4, i16>, 2, u32, i16>::new(
            HistogramBounds::new(-50, 49).unwrap(),
            interval_shape_profile(),
        )
        .unwrap();
        MergeableOnline::update(&mut shape_bands, (-25, 10)).unwrap();
        MergeableOnline::update(&mut shape_other, (-25, 20)).unwrap();
        MergeableOnline::merge(&mut shape_bands, &shape_other).unwrap();
        assert_eq!(shape_bands.occupancy().occupied, 1);
        assert_eq!(
            shape_bands
                .group(GroupId::new(0).unwrap())
                .snapshot()
                .higher_moments
                .unwrap()
                .samples
                .get(),
            2
        );
        MergeableOnline::reset(&mut shape_bands);
        assert_eq!(shape_bands.occupancy().occupied, 0);
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_stratified_and_banded_evaluate_at_compile_time() {
        const STRAT: (u32, u32, usize, i64) = {
            let (Some(zero), Some(two)) = (GroupId::<3>::new(0), GroupId::<3>::new(2)) else {
                panic!("in range");
            };
            let Ok(mut older) =
                Stratified::<CoreMergeProfile<Checked, i16>, 3, u32>::new(core_merge_profile())
            else {
                panic!("valid");
            };
            let mut newer = older;
            assert!(MergeableOnline::update(&mut older, (zero, -4)).is_ok());
            assert!(newer.update(zero, 10).is_ok());
            assert!(newer.update(two, 6).is_ok());
            assert!(MergeableOnline::merge(&mut older, &newer).is_ok());
            let sum = match older.group(zero).snapshot().moments {
                Some(moments) => moments.sum,
                None => 0,
            };
            let out = (
                older.group_samples(zero),
                older.group_samples(two),
                older.occupancy().occupied,
                sum,
            );
            MergeableOnline::reset(&mut older);
            out
        };
        assert_eq!(STRAT, (2, 1, 2, 6));

        type Bands = Banded<CoreMergeProfile<Checked, i16>, 4, u32, i16, ConstBounds<0, 99>>;
        const BANDED: (u32, u32, u32, usize) = {
            let Ok(mut older) = Bands::new(ConstBounds, core_merge_profile()) else {
                panic!("valid");
            };
            let mut newer = older;
            assert!(matches!(older.update(-1, 5), Ok(Band::Below)));
            assert!(MergeableOnline::update(&mut newer, (99, 5)).is_ok());
            assert!(matches!(newer.update(100, 5), Ok(Band::Above)));
            assert!(MergeableOnline::merge(&mut older, &newer).is_ok());
            let Some(last) = GroupId::new(3) else {
                panic!("in range");
            };
            let out = (
                older.below(),
                older.above(),
                older.group_samples(last),
                older.occupancy().occupied,
            );
            MergeableOnline::reset(&mut older);
            out
        };
        assert_eq!(BANDED, (1, 1, 1, 1));
    }
}
