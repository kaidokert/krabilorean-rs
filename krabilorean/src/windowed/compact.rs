use core::marker::PhantomData;
use core::mem::size_of;

use super::{
    AutocorrelationUndefined, MAX_PROVEN_BASIC_SAMPLES, Requirements, WindowSummary, counter_holds,
    scalar_centered, window_compact_descriptor,
};
use crate::histogram::HistogramBounds;
use crate::metadata::CompactProfileDescriptor;
use crate::policy::CounterWord;
use crate::sample::WindowWord;
use crate::sealed::{SquareSumOps, WindowLane};
use crate::view::SampleView;
use crate::{Error, Quality};

/// Caller-owned [`CompactProfile`] workspace (`[S::Centered; MAX_LEN]` and `[i32; LAGS]`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompactWorkspace<const MAX_LEN: usize, const LAGS: usize, S: WindowWord> {
    centered: [S::Centered; MAX_LEN],
    correlations: [i32; LAGS],
}

impl<const N: usize, const L: usize, S: WindowWord> CompactWorkspace<N, L, S> {
    /// Creates a zeroed workspace.
    pub const fn new() -> Self {
        Self {
            centered: [<S::Centered as WindowLane>::ZERO; N],
            correlations: [0; L],
        }
    }
}

impl<const N: usize, const L: usize, S: WindowWord> Default for CompactWorkspace<N, L, S> {
    fn default() -> Self {
        Self::new()
    }
}

/// Normalized Q30 autocorrelations at caller-selected lags.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SelectedAutocorrelation<'a> {
    /// Supported selected lags in increasing order; requested lags `>=` window length are omitted.
    pub lags: &'a [u8],
    /// Values aligned with `lags`, or [`AutocorrelationUndefined::ZeroVariance`].
    pub values_q30: Result<&'a [i32], AutocorrelationUndefined>,
    /// Q30 quantization quality, also for an undefined curve.
    pub quality: Quality,
}

/// Borrowed output of [`CompactProfile::evaluate`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CompactResult<'a, C, S: WindowWord> {
    /// Same exact summary semantics as [`super::BasicProfile`].
    pub summary: WindowSummary<C, S>,
    /// Correlations normalized by full-window centered energy (biased normalization).
    pub autocorrelation: SelectedAutocorrelation<'a>,
}

/// Window profile computing [`BasicProfile`](super::BasicProfile) scalars and truncating Q30
/// autocorrelations at selected lags, without histogram storage.
#[derive(Debug, Eq, PartialEq)]
pub struct CompactProfile<const MAX_LEN: usize, const LAGS: usize, C, S> {
    selected_lags: [u8; LAGS],
    word: PhantomData<fn() -> (C, S)>,
}

impl<const N: usize, const L: usize, C, S> Clone for CompactProfile<N, L, C, S> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<const N: usize, const L: usize, C, S> Copy for CompactProfile<N, L, C, S> {}

impl<const N: usize, const L: usize, C: CounterWord, S: WindowWord> CompactProfile<N, L, C, S> {
    /// Creates a profile if `1 <= L <= N <=` [`MAX_PROVEN_BASIC_SAMPLES`], `C` holds `N`, and `selected_lags` is strictly increasing below `N`.
    pub const fn new(selected_lags: [u8; L]) -> Result<Self, Error> {
        if N == 0 || N > MAX_PROVEN_BASIC_SAMPLES || L == 0 || L > N || !counter_holds::<C>(N) {
            return Err(Error::InvalidConfiguration);
        }
        let mut remaining: &[u8] = &selected_lags;
        let mut previous = None;
        while let Some((&lag, tail)) = remaining.split_first() {
            if lag as usize >= N {
                return Err(Error::InvalidConfiguration);
            }
            if let Some(previous) = previous
                && lag <= previous
            {
                return Err(Error::InvalidConfiguration);
            }
            previous = Some(lag);
            remaining = tail;
        }
        Ok(Self {
            selected_lags,
            word: PhantomData,
        })
    }

    /// Returns the configured strictly increasing lag axis.
    pub const fn selected_lags(&self) -> &[u8; L] {
        &self.selected_lags
    }

    /// Complete configured metadata, including the selected lag axis.
    pub const fn descriptor(&self) -> CompactProfileDescriptor<'_> {
        CompactProfileDescriptor {
            profile: const { window_compact_descriptor::<S>() },
            maximum_samples: N,
            selected_lags: &self.selected_lags,
        }
    }

    /// Exact input reads and supported lag products; storage includes all declared capacity.
    /// Product counts are upper bounds for constant windows, whose zero-energy path skips them.
    pub const fn requirements(&self, samples: usize) -> Result<Requirements, Error> {
        if samples == 0 {
            return Err(Error::EmptyInput);
        }
        if samples > N {
            return Err(Error::CapacityExceeded);
        }
        let mut evaluated_lags = 0;
        let mut products = 0;
        let mut remaining: &[u8] = &self.selected_lags;
        while let Some((&lag, tail)) = remaining.split_first() {
            if (lag as usize) < samples {
                evaluated_lags += 1;
                products += samples - lag as usize;
            }
            remaining = tail;
        }
        Ok(Requirements {
            samples,
            evaluated_lags,
            sample_reads: 2 * samples,
            autocorrelation_products: products,
            workspace_bytes: size_of::<CompactWorkspace<N, L, S>>(),
            result_bytes: size_of::<CompactResult<'static, C, S>>(),
        })
    }
}

c0nst::c0nst! {
    impl<const N: usize, const L: usize, C: CounterWord, S: WindowWord> CompactProfile<N, L, C, S> {
        /// Evaluates `samples` into `workspace` transactionally, staging a local
        /// [`CompactWorkspace`] on the stack so errors leave `workspace` unchanged.
        #[allow(clippy::question_mark)]
        pub c0nst fn evaluate<'a, V: [c0nst] SampleView<S> + ?Sized>(
            &'a self,
            samples: &V,
            workspace: &'a mut CompactWorkspace<N, L, S>,
        ) -> Result<CompactResult<'a, C, S>, Error>
        where
            C: [c0nst] CounterWord,
            S: [c0nst] WindowWord,
            S::Centered: [c0nst] WindowLane<Unsigned = S::SquareSum>,
            S::Sum: [c0nst] crate::sealed::SumOps<S::SquareSum, S::Mean>,
            S::SquareSum: [c0nst] SquareSumOps,
        {
            let requirements = match self.requirements(samples.len()) {
                Ok(requirements) => requirements,
                Err(error) => return Err(error),
            };
            let mut next = CompactWorkspace::<N, L, S>::new();
            // No histogram is passed, so the bin count only has to be a valid one.
            let (summary, energy) = match scalar_centered::<1, C, S, HistogramBounds<S>, V>(
                samples,
                &mut next.centered,
                None,
            ) {
                Ok(result) => result,
                Err(error) => return Err(error),
            };
            let Some((lags, _)) = self.selected_lags.split_at_checked(requirements.evaluated_lags)
            else {
                return Err(Error::CapacityExceeded);
            };
            let defined = energy.get().to_u128() != 0;
            if defined {
                let mut lag_rest = lags;
                let mut corr_rest: &mut [i32] = &mut next.correlations;
                while let ([lag, lag_tail @ ..], [slot, corr_tail @ ..]) = (lag_rest, corr_rest) {
                    let value = match S::Centered::correlation(
                        &next.centered,
                        requirements.samples,
                        *lag as usize,
                        energy,
                    ) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                    *slot = value;
                    lag_rest = lag_tail;
                    corr_rest = corr_tail;
                }
            }
            *workspace = next;
            let values_q30 = if !defined {
                Err(AutocorrelationUndefined::ZeroVariance)
            } else {
                let Some((values, _)) = workspace
                    .correlations
                    .split_at_checked(requirements.evaluated_lags)
                else {
                    return Err(Error::CapacityExceeded);
                };
                Ok(values)
            };
            Ok(CompactResult {
                summary,
                autocorrelation: SelectedAutocorrelation {
                    lags,
                    values_q30,
                    quality: Quality::Approximate,
                },
            })
        }
    }
}
