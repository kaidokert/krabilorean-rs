//! Conservative distribution-derived features.

use core::mem::size_of;

use crate::arithmetic::log2_q16_u64;
use crate::distribution::{BucketView, CountBounds, ExactDistributionQueries, TailBounds};
use crate::policy::CounterWord;
use crate::sample::{SampleValue, SampleWord};
use crate::{Error, Quality};

/// Approximate bucket-identity Shannon entropy in unsigned Q16 bits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EntropyQ16 {
    /// Entropy in bits multiplied by `65_536`.
    pub bits_q16: u32,
    /// Fixed-point logarithm approximation quality.
    pub quality: Quality,
}

const _: () = {
    assert!(size_of::<Option<EntropyQ16>>() == size_of::<EntropyQ16>());
    assert!(size_of::<Result<Option<EntropyQ16>, Error>>() == size_of::<EntropyQ16>());
};

/// Ordered tail and strict-outlier thresholds in sample word `S`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TailOutlierThresholds<S> {
    lower_outlier: S,
    lower_tail: S,
    upper_tail: S,
    upper_outlier: S,
}

impl<S: Copy> TailOutlierThresholds<S> {
    /// Values strictly below this threshold are lower outliers.
    pub const fn lower_outlier(self) -> S {
        self.lower_outlier
    }

    /// Values at or below this threshold are in the lower tail.
    pub const fn lower_tail(self) -> S {
        self.lower_tail
    }

    /// Values at or above this threshold are in the upper tail.
    pub const fn upper_tail(self) -> S {
        self.upper_tail
    }

    /// Values strictly above this threshold are upper outliers.
    pub const fn upper_outlier(self) -> S {
        self.upper_outlier
    }
}

c0nst::c0nst! {
    impl<S: SampleValue> TailOutlierThresholds<S> {
        /// Creates thresholds in nondecreasing order.
        pub c0nst fn new(
            lower_outlier: S,
            lower_tail: S,
            upper_tail: S,
            upper_outlier: S,
        ) -> Result<Self, Error>
        where
            S: [c0nst] SampleValue,
        {
            if lower_outlier.above(lower_tail)
                || lower_tail.above(upper_tail)
                || upper_tail.above(upper_outlier)
            {
                return Err(Error::InvalidConfiguration);
            }
            Ok(Self {
                lower_outlier,
                lower_tail,
                upper_tail,
                upper_outlier,
            })
        }
    }
}

/// Conservative inclusive count bounds for tails and strict outliers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TailOutlierCounts<C> {
    /// Samples at or below `lower_tail`.
    pub lower_tail: CountBounds<C>,
    /// Samples at or above `upper_tail`.
    pub upper_tail: CountBounds<C>,
    /// Samples strictly below `lower_outlier`.
    pub lower_outliers: CountBounds<C>,
    /// Samples strictly above `upper_outlier`.
    pub upper_outliers: CountBounds<C>,
}

c0nst::c0nst! {
    /// Bucket-identity Shannon entropy in Q16 bits; fails with [`Error::Overflow`] if saturated
    /// or `samples * log2(samples)` exceeds `u64`, or [`Error::ViewContractViolation`] on bad counts.
    #[inline(never)]
    pub c0nst fn entropy_q16<C: [c0nst] CounterWord, S: Copy, V: [c0nst] BucketView<C, S> + ?Sized>(
        view: &V,
    ) -> Result<Option<EntropyQ16>, Error> {
        if view.quality().is_saturated() {
            return Err(Error::Overflow);
        }
        let samples = view.samples().to_u64();
        let log_samples = log2_q16_u64(samples) as u64;
        let Some(scaled_total) = samples.checked_mul(log_samples) else {
            return Err(Error::Overflow);
        };
        let mut weighted_logs = 0_u64;
        let mut total = 0_u64;
        let slots = view.bucket_slots();
        let mut index = 0_usize;
        while index < slots {
            if let Some(bucket) = view.bucket(index) {
                let count = bucket.count.to_u64();
                total = match total.checked_add(count) {
                    Some(next) if next <= samples => next,
                    _ => return Err(Error::ViewContractViolation),
                };
                // `count <= total <= samples` and `samples * log_samples` fit `u64`, so every
                // term and partial sum `<= total * log_samples <= scaled_total` fits `u64`.
                weighted_logs += count * (log2_q16_u64(count) as u64);
            }
            index += 1;
        }
        if total != samples {
            return Err(Error::ViewContractViolation);
        }
        if samples == 0 {
            return Ok(None);
        }
        // `total == samples` and `log2_q16_u64` is monotone, so `weighted_logs <= scaled_total`,
        // and `numerator / samples <= log_samples < 64 << 16 < u32::MAX`.
        let numerator = scaled_total - weighted_logs;
        Ok(Some(EntropyQ16 {
            bits_q16: (numerator / samples) as u32,
            quality: Quality::Approximate,
        }))
    }

    /// Computes conservative inclusive count bounds for tails and strict outliers.
    #[inline(never)]
    pub c0nst fn tail_outlier_counts<
        C: [c0nst] CounterWord,
        S: [c0nst] SampleWord,
        V: [c0nst] ExactDistributionQueries<C, S> + ?Sized,
    >(
        view: &V,
        thresholds: TailOutlierThresholds<S>,
    ) -> Result<TailOutlierCounts<C>, Error> {
        let none = CountBounds {
            minimum: C::ZERO,
            maximum: C::ZERO,
        };
        let lower_tail =
            const_try!(tail_bounds_out_of_line(view, thresholds.lower_tail)).at_or_below;
        let upper_tail =
            const_try!(tail_bounds_out_of_line(view, thresholds.upper_tail)).at_or_above;
        // `try_from_i64` is `None` only past the word's extremes, where no sample lies.
        let lower_outliers = match S::try_from_i64(thresholds.lower_outlier.to_i64() - 1) {
            Some(below) => const_try!(tail_bounds_out_of_line(view, below)).at_or_below,
            None => none,
        };
        let upper_outliers = match S::try_from_i64(thresholds.upper_outlier.to_i64() + 1) {
            Some(above) => const_try!(tail_bounds_out_of_line(view, above)).at_or_above,
            None => none,
        };
        Ok(TailOutlierCounts {
            lower_tail,
            upper_tail,
            lower_outliers,
            upper_outliers,
        })
    }

    // Outlined so four queries share one copy of the bucket scan.
    #[inline(never)]
    c0nst fn tail_bounds_out_of_line<
        C: [c0nst] CounterWord,
        S: [c0nst] SampleWord,
        V: [c0nst] ExactDistributionQueries<C, S> + ?Sized,
    >(
        view: &V,
        threshold: S,
    ) -> Result<TailBounds<C>, Error> {
        view.tail_bounds(threshold)
    }
}

#[cfg(test)]
mod tests {
    use const_fixed::types::{I8F8, U8F8};

    use super::*;
    use crate::distribution::{Bucket, ExactBucketView, ValueBounds};
    use crate::float::Finite;
    use crate::histogram::HistogramBounds;
    use crate::online::LinearHistogram;
    use crate::policy::{Checked, Saturating};

    struct CustomView<const N: usize, C = u64> {
        buckets: [Option<Bucket<C, i16>>; N],
        samples: C,
        quality: Quality,
    }

    impl<const N: usize, C: CounterWord> BucketView<C, i16> for CustomView<N, C> {
        fn bucket_slots(&self) -> usize {
            N
        }
        fn bucket(&self, index: usize) -> Option<Bucket<C, i16>> {
            self.buckets.get(index).copied().flatten()
        }
        fn samples(&self) -> C {
            self.samples
        }
        fn quality(&self) -> Quality {
            self.quality
        }
    }

    impl<const N: usize, C: CounterWord> crate::sealed::ExactBucketView for CustomView<N, C> {}
    impl<const N: usize, C: CounterWord> ExactBucketView<C, i16> for CustomView<N, C> {}

    fn single_bucket<C>(value: i16, count: C) -> Option<Bucket<C, i16>> {
        Some(Bucket {
            values: ValueBounds::new(value, value).unwrap(),
            count,
        })
    }

    #[test]
    fn thresholds_enforce_nondecreasing_order_across_sample_values() {
        let th = TailOutlierThresholds::new(-10_i16, -5, 5, 10).unwrap();
        assert_eq!(
            (
                th.lower_outlier(),
                th.lower_tail(),
                th.upper_tail(),
                th.upper_outlier()
            ),
            (-10, -5, 5, 10)
        );
        assert!(TailOutlierThresholds::new(0_i16, 0, 0, 0).is_ok());
        assert_eq!(
            TailOutlierThresholds::new(-4_i16, -5, 5, 10),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            TailOutlierThresholds::new(-10_i16, 6, 5, 10),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            TailOutlierThresholds::new(-10_i16, -5, 11, 10),
            Err(Error::InvalidConfiguration)
        );
        assert!(
            TailOutlierThresholds::new(
                Finite::new(-2.0_f32).unwrap(),
                Finite::new(-1.0_f32).unwrap(),
                Finite::new(1.0_f32).unwrap(),
                Finite::new(2.0_f32).unwrap(),
            )
            .is_ok()
        );
        assert!(
            TailOutlierThresholds::new(
                I8F8::from_bits(-512),
                I8F8::from_bits(-256),
                I8F8::from_bits(256),
                I8F8::from_bits(512),
            )
            .is_ok()
        );
    }

    #[test]
    fn entropy_matches_oracle_and_reports_saturation_view_and_overflow_errors() {
        let empty = CustomView::<2, u64> {
            buckets: [None, None],
            samples: 0,
            quality: Quality::Complete,
        };
        assert_eq!(entropy_q16(&empty), Ok(None));

        // Nonzero bucket under `samples == 0` is a view contract violation.
        let bad_empty = CustomView::<2, u64> {
            buckets: [single_bucket(0, 1), None],
            samples: 0,
            quality: Quality::Complete,
        };
        assert_eq!(entropy_q16(&bad_empty), Err(Error::ViewContractViolation));

        // Saturated view fails with `Overflow` even when a single bucket matches `samples`.
        let mut sat_hist =
            LinearHistogram::<2, Saturating, u8, i16>::new(HistogramBounds::new(0_i16, 1).unwrap())
                .unwrap();
        for _ in 0..300 {
            sat_hist.update(0).unwrap();
        }
        assert_eq!(entropy_q16(&sat_hist.snapshot()), Err(Error::Overflow));

        let single = CustomView {
            buckets: [single_bucket(0, 7_u8), None],
            samples: 7_u8,
            quality: Quality::Complete,
        };
        assert_eq!(
            entropy_q16(&single),
            Ok(Some(EntropyQ16 {
                bits_q16: 0,
                quality: Quality::Approximate,
            }))
        );

        let uniform_u16 = CustomView {
            buckets: [
                single_bucket(0, 5_u16),
                single_bucket(1, 5_u16),
                single_bucket(2, 5_u16),
                single_bucket(3, 5_u16),
            ],
            samples: 20_u16,
            quality: Quality::Complete,
        };
        assert_eq!(
            entropy_q16(&uniform_u16).unwrap().unwrap().bits_q16,
            2 << 16
        );

        let skewed_u32 = CustomView {
            buckets: [
                single_bucket(0, 2_u32),
                single_bucket(1, 1_u32),
                single_bucket(2, 3_u32),
                single_bucket(3, 4_u32),
            ],
            samples: 10_u32,
            quality: Quality::Complete,
        };
        let got = entropy_q16(&skewed_u32).unwrap().unwrap();
        let expected: f64 = [2.0_f64, 1.0, 3.0, 4.0]
            .iter()
            .map(|&c| {
                let p = c / 10.0;
                -p * p.log2()
            })
            .sum();
        assert!(((f64::from(got.bits_q16) / 65_536.0) - expected).abs() < 1e-4);

        // Large `u64` view above `u32::MAX` succeeds when `samples * log2(samples)` fits `u64`.
        let wide_ok = CustomView {
            buckets: [single_bucket(0, 1_u64 << 33), single_bucket(1, 1_u64 << 33)],
            samples: 1_u64 << 34,
            quality: Quality::Complete,
        };
        assert_eq!(entropy_q16(&wide_ok).unwrap().unwrap().bits_q16, 1 << 16);

        // Under-sum, over-sum, and `u64` sum wraparound all report `ViewContractViolation`.
        let under = CustomView {
            buckets: [single_bucket(0, 2_u64), single_bucket(1, 3_u64)],
            samples: 6,
            quality: Quality::Complete,
        };
        assert_eq!(entropy_q16(&under), Err(Error::ViewContractViolation));

        let over = CustomView {
            buckets: [single_bucket(0, 4_u64), single_bucket(1, 4_u64)],
            samples: 6,
            quality: Quality::Complete,
        };
        assert_eq!(entropy_q16(&over), Err(Error::ViewContractViolation));

        let wrap = CustomView {
            buckets: [single_bucket(0, 1_u64), single_bucket(1, u64::MAX)],
            samples: 1_000,
            quality: Quality::Complete,
        };
        assert_eq!(entropy_q16(&wrap), Err(Error::ViewContractViolation));

        // `samples * log2(samples)` exceeding `u64` reports `Overflow`.
        let scaled_overflow = CustomView {
            buckets: [
                single_bucket(0, 3_350_000_000_000_u64),
                single_bucket(1, 3_350_000_000_000_u64),
            ],
            samples: 6_700_000_000_000,
            quality: Quality::Complete,
        };
        assert_eq!(entropy_q16(&scaled_overflow), Err(Error::Overflow));
    }

    #[test]
    fn tail_outlier_counts_bound_signed_unsigned_fixed_point_and_error_views() {
        let bounds = HistogramBounds::new(-20_i16, 19).unwrap();
        let mut hist = LinearHistogram::<4, Checked, u32, i16>::new(bounds).unwrap();
        let samples = [-30_i16, -20, -15, -5, 0, 5, 15, 19, 30];
        for s in samples {
            hist.update(s).unwrap();
        }
        let snap = hist.snapshot();
        // Bins are `[-32768,-21](1), [-20,-11](2), [-10,-1](1), [0,9](2), [10,19](2), [20,32767](1)`.
        let th = TailOutlierThresholds::new(-20, -10, 10, 20).unwrap();
        let out = tail_outlier_counts(&snap, th).unwrap();
        assert_eq!(
            out.lower_outliers,
            CountBounds {
                minimum: 1,
                maximum: 1
            }
        );
        assert_eq!(
            out.lower_tail,
            CountBounds {
                minimum: 3,
                maximum: 4
            }
        );
        assert_eq!(
            out.upper_tail,
            CountBounds {
                minimum: 3,
                maximum: 3
            }
        );
        assert_eq!(
            out.upper_outliers,
            CountBounds {
                minimum: 0,
                maximum: 1
            }
        );

        let split_th = TailOutlierThresholds::new(-15, -5, 5, 15).unwrap();
        let split_out = tail_outlier_counts(&snap, split_th).unwrap();
        assert_eq!(
            split_out.lower_outliers,
            CountBounds {
                minimum: 1,
                maximum: 3
            }
        );
        assert_eq!(
            split_out.lower_tail,
            CountBounds {
                minimum: 3,
                maximum: 4
            }
        );
        assert_eq!(
            split_out.upper_tail,
            CountBounds {
                minimum: 3,
                maximum: 5
            }
        );
        assert_eq!(
            split_out.upper_outliers,
            CountBounds {
                minimum: 1,
                maximum: 3
            }
        );

        let check = |b: CountBounds<u32>, exact: usize| {
            assert!(b.minimum <= exact as u32 && exact as u32 <= b.maximum);
        };
        check(
            out.lower_tail,
            samples.iter().filter(|&&v| v <= -10).count(),
        );
        check(out.upper_tail, samples.iter().filter(|&&v| v >= 10).count());
        check(
            out.lower_outliers,
            samples.iter().filter(|&&v| v < -20).count(),
        );
        check(
            out.upper_outliers,
            samples.iter().filter(|&&v| v > 20).count(),
        );
        check(
            split_out.lower_outliers,
            samples.iter().filter(|&&v| v < -15).count(),
        );
        check(
            split_out.lower_tail,
            samples.iter().filter(|&&v| v <= -5).count(),
        );
        check(
            split_out.upper_tail,
            samples.iter().filter(|&&v| v >= 5).count(),
        );
        check(
            split_out.upper_outliers,
            samples.iter().filter(|&&v| v > 15).count(),
        );

        // Strict thresholds at `MIN` and `MAX` have zero possible outliers across signed/unsigned words.
        let extreme = TailOutlierThresholds::new(i16::MIN, -10, 10, i16::MAX).unwrap();
        let ext_out = tail_outlier_counts(&snap, extreme).unwrap();
        assert_eq!(
            ext_out.lower_outliers,
            CountBounds {
                minimum: 0,
                maximum: 0
            }
        );
        assert_eq!(
            ext_out.upper_outliers,
            CountBounds {
                minimum: 0,
                maximum: 0
            }
        );

        let mut u8_hist =
            LinearHistogram::<4, Checked, u16, u8>::new(HistogramBounds::new(0_u8, 255).unwrap())
                .unwrap();
        for s in [0_u8, 64, 128, 192, 255] {
            u8_hist.update(s).unwrap();
        }
        let u8_ext = tail_outlier_counts(
            &u8_hist.snapshot(),
            TailOutlierThresholds::new(0_u8, 63, 192, 255).unwrap(),
        )
        .unwrap();
        assert_eq!(
            u8_ext.lower_outliers,
            CountBounds {
                minimum: 0,
                maximum: 0
            }
        );
        assert_eq!(
            u8_ext.upper_outliers,
            CountBounds {
                minimum: 0,
                maximum: 0
            }
        );
        assert_eq!(
            u8_ext.lower_tail,
            CountBounds {
                minimum: 1,
                maximum: 1
            }
        );

        let mut u32_hist = LinearHistogram::<4, Checked, u32, u32>::new(
            HistogramBounds::new(0_u32, u32::MAX).unwrap(),
        )
        .unwrap();
        for s in [0_u32, 100, u32::MAX] {
            u32_hist.update(s).unwrap();
        }
        let u32_out = tail_outlier_counts(
            &u32_hist.snapshot(),
            TailOutlierThresholds::new(0_u32, 10, u32::MAX - 10, u32::MAX).unwrap(),
        )
        .unwrap();
        assert_eq!(
            u32_out.lower_outliers,
            CountBounds {
                minimum: 0,
                maximum: 0
            }
        );
        assert_eq!(
            u32_out.upper_outliers,
            CountBounds {
                minimum: 0,
                maximum: 0
            }
        );

        let mut i8_hist =
            LinearHistogram::<4, Checked, u8, i8>::new(HistogramBounds::new(-64_i8, 63).unwrap())
                .unwrap();
        for s in [-100_i8, 0, 100] {
            i8_hist.update(s).unwrap();
        }
        let i8_out = tail_outlier_counts(
            &i8_hist.snapshot(),
            TailOutlierThresholds::new(-64_i8, -32, 32, 63).unwrap(),
        )
        .unwrap();
        assert_eq!(
            i8_out.lower_outliers,
            CountBounds {
                minimum: 1,
                maximum: 1
            }
        );
        assert_eq!(
            i8_out.upper_outliers,
            CountBounds {
                minimum: 1,
                maximum: 1
            }
        );

        // Signed and unsigned fixed-point words step by one raw LSB.
        let fp_bounds = HistogramBounds::new(I8F8::from_bits(-256), I8F8::from_bits(255)).unwrap();
        let mut fp_hist = LinearHistogram::<4, Checked, u32, I8F8>::new(fp_bounds).unwrap();
        for bits in [-300_i16, -100, 0, 100, 300] {
            fp_hist.update(I8F8::from_bits(bits)).unwrap();
        }
        let fp_out = tail_outlier_counts(
            &fp_hist.snapshot(),
            TailOutlierThresholds::new(
                I8F8::from_bits(-256),
                I8F8::from_bits(-128),
                I8F8::from_bits(128),
                I8F8::from_bits(255),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            fp_out.lower_outliers,
            CountBounds {
                minimum: 1,
                maximum: 1
            }
        );
        assert_eq!(
            fp_out.upper_outliers,
            CountBounds {
                minimum: 1,
                maximum: 1
            }
        );

        let mut ufp_hist = LinearHistogram::<4, Checked, u16, U8F8>::new(
            HistogramBounds::new(U8F8::from_bits(0), U8F8::from_bits(u16::MAX)).unwrap(),
        )
        .unwrap();
        ufp_hist.update(U8F8::from_bits(0)).unwrap();
        ufp_hist.update(U8F8::from_bits(u16::MAX)).unwrap();
        let ufp_out = tail_outlier_counts(
            &ufp_hist.snapshot(),
            TailOutlierThresholds::new(
                U8F8::from_bits(0),
                U8F8::from_bits(100),
                U8F8::from_bits(u16::MAX - 100),
                U8F8::from_bits(u16::MAX),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            ufp_out.lower_outliers,
            CountBounds {
                minimum: 0,
                maximum: 0
            }
        );
        assert_eq!(
            ufp_out.upper_outliers,
            CountBounds {
                minimum: 0,
                maximum: 0
            }
        );

        // Saturation and contract violations propagate cleanly.
        let mut sat_hist =
            LinearHistogram::<2, Saturating, u8, i16>::new(HistogramBounds::new(0_i16, 1).unwrap())
                .unwrap();
        for _ in 0..300 {
            sat_hist.update(0).unwrap();
        }
        assert_eq!(
            tail_outlier_counts(&sat_hist.snapshot(), th),
            Err(Error::Overflow)
        );
        let bad = CustomView {
            buckets: [single_bucket(0, 1_u64)],
            samples: 2,
            quality: Quality::Complete,
        };
        assert_eq!(
            tail_outlier_counts(&bad, th),
            Err(Error::ViewContractViolation)
        );
    }

    #[cfg(feature = "nightly")]
    #[test]
    fn c0nst_derived_features_evaluate_at_compile_time() {
        const OUT: (Option<EntropyQ16>, TailOutlierCounts<u32>) = {
            let bounds = match HistogramBounds::from_i16(-20, 19) {
                Ok(b) => b,
                Err(_) => panic!(),
            };
            let mut hist = match LinearHistogram::<4, Checked, u32, i16>::new(bounds) {
                Ok(h) => h,
                Err(_) => panic!(),
            };
            let samples = [-25_i16, -15, -5, 5, 15, 25];
            let mut i = 0;
            while i < samples.len() {
                if hist.update(samples[i]).is_err() {
                    panic!();
                }
                i += 1;
            }
            let snap = hist.snapshot();
            let ent = match entropy_q16(&snap) {
                Ok(e) => e,
                Err(_) => panic!(),
            };
            let th = match TailOutlierThresholds::new(-20_i16, -10, 10, 19) {
                Ok(t) => t,
                Err(_) => panic!(),
            };
            let tails = match tail_outlier_counts(&snap, th) {
                Ok(t) => t,
                Err(_) => panic!(),
            };
            (ent, tails)
        };
        assert!(OUT.0.is_some());
        assert_eq!(OUT.1.lower_outliers.minimum, 1);
        assert_eq!(OUT.1.upper_outliers.minimum, 1);
    }
}
