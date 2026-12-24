//! A sample view that breaks its contract, for transactional-failure tests.

use krabilorean::sample::SampleWord;
use krabilorean::view::SampleView;

/// Reports the slice's length but returns `None` for the sample at `broken`.
pub struct BrokenView<'a, S> {
    samples: &'a [S],
    broken: usize,
}

impl<'a, S> BrokenView<'a, S> {
    pub const fn at(samples: &'a [S], broken: usize) -> Self {
        Self { samples, broken }
    }

    /// Fails at the last sample, after every other has been read.
    pub const fn last(samples: &'a [S]) -> Self {
        Self::at(samples, samples.len().wrapping_sub(1))
    }
}

impl<S: SampleWord> SampleView<S> for BrokenView<'_, S> {
    fn len(&self) -> usize {
        self.samples.len()
    }

    fn sample(&self, index: usize) -> Option<S> {
        if index == self.broken {
            None
        } else {
            self.samples.get(index).copied()
        }
    }
}
