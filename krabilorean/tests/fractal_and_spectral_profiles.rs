//! Fractal and spectral window profiles against independent floating-point equations and pinned
//! external vectors.

mod common;

mod fractal {
    use super::common::view::BrokenView;

    use krabilorean::Error;
    use krabilorean::windowed::fractal::{
        DetrendedFluctuation, FractalBuilder, FractalProfile, FractalUndefined, FractalWorkspace,
        Higuchi, Katz, MAX_VALIDATED_FRACTAL_SAMPLES, Petrosian, RescaledRange, SampleEntropy,
    };

    // Corpus-scoped regression threshold.
    const CORPUS_MAX_ESTIMATE_ERROR_Q16: u32 = 16;

    const SCALES: [usize; 6] = [1, 2, 4, 8, 16, 32];

    fn full_profile() -> FractalProfile<
        64,
        6,
        DetrendedFluctuation,
        RescaledRange,
        Higuchi,
        Katz,
        Petrosian,
        SampleEntropy<2, i16>,
        i16,
    > {
        FractalBuilder::<64, 6, i16>::new(SCALES)
            .unwrap()
            .detrended_fluctuation()
            .rescaled_range()
            .higuchi()
            .katz()
            .petrosian()
            .sample_entropy::<2>(250)
            .build()
            .unwrap()
    }

    fn regression(points: &[(f64, f64)]) -> Option<f64> {
        if points.len() < 2 {
            return None;
        }
        let count = points.len() as f64;
        let sx = points.iter().map(|point| point.0).sum::<f64>();
        let sy = points.iter().map(|point| point.1).sum::<f64>();
        let sxy = points.iter().map(|point| point.0 * point.1).sum::<f64>();
        let sxx = points.iter().map(|point| point.0 * point.0).sum::<f64>();
        let denominator = count * sxx - sx * sx;
        (denominator != 0.0).then_some((count * sxy - sx * sy) / denominator)
    }

    fn oracle_dfa(samples: &[i16], scales: &[usize]) -> Option<f64> {
        let mean =
            samples.iter().map(|value| f64::from(*value)).sum::<f64>() / samples.len() as f64;
        let mut integrated = Vec::with_capacity(samples.len());
        let mut total = 0.0;
        for sample in samples {
            total += f64::from(*sample) - mean;
            integrated.push(total);
        }
        let mut points = Vec::new();
        for scale in scales
            .iter()
            .copied()
            .filter(|scale| *scale >= 4 && *scale <= samples.len() / 2)
        {
            let blocks = samples.len() / scale;
            let mut squared = 0.0;
            for block in 0..blocks {
                let values = &integrated[block * scale..(block + 1) * scale];
                let sx = (0..scale).map(|x| x as f64).sum::<f64>();
                let sy = values.iter().sum::<f64>();
                let sxx = (0..scale).map(|x| (x * x) as f64).sum::<f64>();
                let sxy = values
                    .iter()
                    .enumerate()
                    .map(|(x, y)| x as f64 * y)
                    .sum::<f64>();
                let determinant = scale as f64 * sxx - sx * sx;
                let slope = (scale as f64 * sxy - sx * sy) / determinant;
                let intercept = (sy - slope * sx) / scale as f64;
                squared += values
                    .iter()
                    .enumerate()
                    .map(|(x, y)| {
                        let residual = y - (intercept + slope * x as f64);
                        residual * residual
                    })
                    .sum::<f64>();
            }
            let fluctuation = (squared / (blocks * scale) as f64).sqrt();
            if fluctuation > 0.0 {
                points.push(((scale as f64).log2(), fluctuation.log2()));
            }
        }
        regression(&points)
    }

    fn oracle_hurst(samples: &[i16], scales: &[usize]) -> Option<f64> {
        let mut points = Vec::new();
        for scale in scales
            .iter()
            .copied()
            .filter(|scale| *scale >= 4 && *scale <= samples.len() / 2)
        {
            let mut ratios = Vec::new();
            for block in samples.chunks_exact(scale) {
                let mean = block.iter().map(|value| f64::from(*value)).sum::<f64>() / scale as f64;
                let variance = block
                    .iter()
                    .map(|value| {
                        let deviation = f64::from(*value) - mean;
                        deviation * deviation
                    })
                    .sum::<f64>()
                    / scale as f64;
                if variance == 0.0 {
                    continue;
                }
                let mut cumulative = 0.0_f64;
                let mut minimum = 0.0_f64;
                let mut maximum = 0.0_f64;
                for value in block {
                    cumulative += f64::from(*value) - mean;
                    minimum = minimum.min(cumulative);
                    maximum = maximum.max(cumulative);
                }
                ratios.push((maximum - minimum) / variance.sqrt());
            }
            if !ratios.is_empty() {
                let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
                points.push(((scale as f64).log2(), mean.log2()));
            }
        }
        regression(&points)
    }

    fn oracle_higuchi(samples: &[i16], scales: &[usize]) -> Option<f64> {
        let mut points = Vec::new();
        for k in scales
            .iter()
            .copied()
            .filter(|k| *k != 0 && *k < samples.len())
        {
            let mut lengths = Vec::new();
            for offset in 0..k {
                let transitions = (samples.len() - 1).saturating_sub(offset) / k;
                if transitions == 0 {
                    continue;
                }
                let sum = (1..=transitions)
                    .map(|index| {
                        f64::from(
                            (i32::from(samples[offset + index * k])
                                - i32::from(samples[offset + (index - 1) * k]))
                            .unsigned_abs(),
                        )
                    })
                    .sum::<f64>();
                lengths.push(sum * (samples.len() - 1) as f64 / (transitions * k * k) as f64);
            }
            let length = lengths.iter().sum::<f64>() / lengths.len() as f64;
            if length > 0.0 {
                points.push((-(k as f64).log2(), length.log2()));
            }
        }
        regression(&points)
    }

    fn oracle_katz(samples: &[i16]) -> Option<f64> {
        let path = samples
            .windows(2)
            .map(|pair| f64::from((i32::from(pair[1]) - i32::from(pair[0])).unsigned_abs()))
            .sum::<f64>();
        let displacement = samples
            .iter()
            .map(|sample| f64::from((i32::from(*sample) - i32::from(samples[0])).unsigned_abs()))
            .fold(0.0_f64, f64::max);
        if path == 0.0 || displacement == 0.0 {
            None
        } else {
            let steps = (samples.len() - 1) as f64;
            Some(steps.log2() / (steps.log2() + (displacement / path).log2()))
        }
    }

    fn oracle_petrosian(samples: &[i16]) -> f64 {
        let signs: Vec<_> = samples
            .windows(2)
            .map(|pair| (i32::from(pair[1]) - i32::from(pair[0])).signum())
            .collect();
        let changes = signs.windows(2).filter(|pair| pair[0] != pair[1]).count() as f64;
        let n = samples.len() as f64;
        n.log2() / (n.log2() + (n / (n + 0.4 * changes)).log2())
    }

    fn oracle_sample_entropy(
        samples: &[i16],
        embedding: usize,
        tolerance: u32,
    ) -> (u64, u64, Option<f64>) {
        let templates = samples.len().saturating_sub(embedding);
        let mut matches = 0_u64;
        let mut extended = 0_u64;
        for left in 0..templates {
            for right in left + 1..templates {
                if (0..embedding).all(|component| {
                    (i32::from(samples[left + component]) - i32::from(samples[right + component]))
                        .unsigned_abs()
                        <= tolerance
                }) {
                    matches += 1;
                    if (i32::from(samples[left + embedding])
                        - i32::from(samples[right + embedding]))
                    .unsigned_abs()
                        <= tolerance
                    {
                        extended += 1;
                    }
                }
            }
        }
        let entropy =
            (matches != 0 && extended != 0).then(|| (matches as f64 / extended as f64).ln());
        (matches, extended, entropy)
    }

    fn q16_error(actual_bits: i32, expected: f64) -> u32 {
        (actual_bits as f64 - expected * 65_536.0).abs().round() as u32
    }

    fn qualify_sample_entropy_embedding<const EMBEDDING: usize>(samples: &[i16], tolerance: u16) {
        let profile = FractalBuilder::<128, 0, i16>::new([])
            .unwrap()
            .sample_entropy::<EMBEDDING>(tolerance)
            .build()
            .unwrap();
        let mut workspace = FractalWorkspace::new();
        let result = profile.evaluate(samples, &mut workspace).unwrap();
        let (matches, extended, entropy) =
            oracle_sample_entropy(samples, EMBEDDING, u32::from(tolerance));
        assert_eq!(result.sample_entropy.embedding, EMBEDDING);
        assert_eq!(result.sample_entropy.tolerance, tolerance);
        assert_eq!(result.sample_entropy.template_matches, matches);
        assert_eq!(result.sample_entropy.extended_matches, extended);
        match entropy {
            Some(expected) => assert!(
                q16_error(
                    result
                        .sample_entropy
                        .entropy_nats
                        .value()
                        .unwrap()
                        .to_bits(),
                    expected,
                ) <= CORPUS_MAX_ESTIMATE_ERROR_Q16
            ),
            None => assert!(result.sample_entropy.entropy_nats.value().is_err()),
        }
        assert_eq!(
            profile.descriptor().sample_entropy_embedding,
            Some(EMBEDDING)
        );
    }

    #[test]
    fn every_supported_sample_entropy_embedding_matches_the_independent_oracle() {
        let samples: Vec<i16> = (0..128)
            .map(|index| {
                let phase = index % 17;
                ((phase * phase * 37 + phase * 101) % 2_003) as i16 - 1_001
            })
            .collect();
        qualify_sample_entropy_embedding::<1>(&samples, 0);
        qualify_sample_entropy_embedding::<2>(&samples, 0);
        qualify_sample_entropy_embedding::<3>(&samples, 0);
        qualify_sample_entropy_embedding::<4>(&samples, 0);
        qualify_sample_entropy_embedding::<5>(&samples, 0);
        qualify_sample_entropy_embedding::<6>(&samples, 0);
        qualify_sample_entropy_embedding::<7>(&samples, 0);
        qualify_sample_entropy_embedding::<8>(&samples, 0);
    }

    #[test]
    fn every_estimator_matches_independent_wider_precision_equations() {
        let profile = full_profile();
        let mut corpora: Vec<Vec<i16>> = vec![
            (0_i32..64)
                .map(|index| (((index * 7_919 + index * index * 31) & 0xffff) - 32_768) as i16)
                .collect(),
            (0..64)
                .map(|index| {
                    ((index as f64 * core::f64::consts::TAU / 13.0).sin() * 12_000.0) as i16
                })
                .collect(),
            (0_i32..64)
                .map(|index| {
                    if index % 7 < 3 {
                        20_000 - index * 17
                    } else {
                        -12_000 + index * 29
                    }
                })
                .map(|value| value as i16)
                .collect(),
        ];
        for seed in 1_i32..=32 {
            corpora.push(
                (0_i32..64)
                    .map(|index| {
                        (((index * 7_919 + seed * 4_099 + index * index * (seed * 2 + 1)) & 0xffff)
                            - 32_768) as i16
                    })
                    .collect(),
            );
        }
        for samples in corpora {
            let mut workspace = FractalWorkspace::new();
            let result = profile.evaluate(&samples[..], &mut workspace).unwrap();
            let expected = [
                (
                    result.dfa.exponent.value().unwrap().to_bits(),
                    oracle_dfa(&samples, &SCALES).unwrap(),
                ),
                (
                    result.rescaled_range.exponent.value().unwrap().to_bits(),
                    oracle_hurst(&samples, &SCALES).unwrap(),
                ),
                (
                    result.higuchi.dimension.value().unwrap().to_bits(),
                    oracle_higuchi(&samples, &SCALES).unwrap(),
                ),
                (
                    result.katz.dimension.value().unwrap().to_bits(),
                    oracle_katz(&samples).unwrap(),
                ),
                (
                    result.petrosian.dimension.value().unwrap().to_bits(),
                    oracle_petrosian(&samples),
                ),
            ];
            for (actual, oracle) in expected {
                assert!(
                    q16_error(actual, oracle) <= CORPUS_MAX_ESTIMATE_ERROR_Q16,
                    "actual={} oracle={oracle} error_bits={}",
                    actual as f64 / 65_536.0,
                    q16_error(actual, oracle)
                );
            }
            let (matches, extended, entropy) = oracle_sample_entropy(&samples, 2, 250);
            assert_eq!(result.sample_entropy.template_matches, matches);
            assert_eq!(result.sample_entropy.extended_matches, extended);
            if let Some(expected) = entropy {
                assert!(
                    q16_error(
                        result
                            .sample_entropy
                            .entropy_nats
                            .value()
                            .unwrap()
                            .to_bits(),
                        expected
                    ) <= CORPUS_MAX_ESTIMATE_ERROR_Q16
                );
            } else {
                assert!(result.sample_entropy.entropy_nats.value().is_err());
            }
        }
    }

    #[test]
    fn every_feature_is_exactly_offset_invariant_for_representable_translations() {
        let profile = full_profile();
        let base: Vec<i16> = (0_i32..64)
            .map(|index| (((index * 997 + index * index * 13) % 20_000) - 10_000) as i16)
            .collect();
        let shifted: Vec<i16> = base.iter().map(|value| value + 1_234).collect();
        let mut first_workspace = FractalWorkspace::new();
        let mut second_workspace = FractalWorkspace::new();
        assert_eq!(
            profile.evaluate(&base[..], &mut first_workspace).unwrap(),
            profile
                .evaluate(&shifted[..], &mut second_workspace)
                .unwrap()
        );
        assert_eq!(first_workspace.dfa.points(), second_workspace.dfa.points());
        assert_eq!(
            first_workspace.rescaled_range.points(),
            second_workspace.rescaled_range.points()
        );
        assert_eq!(
            first_workspace.higuchi.points(),
            second_workspace.higuchi.points()
        );
    }

    // Generated by TSFEL's public Petrosian function at commit
    // e48b03e062bfa7326e906342faf210d79b07c097 of https://github.com/fraunhoferportugal/tsfel
    // (BSD-3-Clause).
    #[test]
    fn pinned_tsfel_petrosian_public_function_vectors_match_the_declared_definition() {
        let profile = FractalBuilder::<16, 0, i16>::new([])
            .unwrap()
            .petrosian()
            .build()
            .unwrap();
        let vectors = [
            (
                [0, 1, 2, 1, 0, -1, 0, 1, 2, 3, 2, 1, 0, 0, 1, 0],
                1.053_084_366_751_368_5,
            ),
            ([7; 16], 1.0),
        ];
        for (samples, expected) in vectors {
            let mut workspace = FractalWorkspace::new();
            let actual = profile
                .evaluate(&samples, &mut workspace)
                .unwrap()
                .petrosian
                .dimension
                .value()
                .unwrap()
                .to_bits();
            assert!(q16_error(actual, expected) <= CORPUS_MAX_ESTIMATE_ERROR_Q16);
        }
    }

    #[test]
    fn degeneracy_tolerance_ties_extrema_and_configuration_are_explicit() {
        let profile = FractalBuilder::<16, 3, i16>::new([1, 4, 8])
            .unwrap()
            .katz()
            .petrosian()
            .sample_entropy::<1>(10)
            .build()
            .unwrap();
        let mut workspace = FractalWorkspace::new();
        let constant = profile.evaluate(&[5; 16], &mut workspace).unwrap();
        assert_eq!(
            constant.katz.dimension.value(),
            Err(FractalUndefined::ZeroPathLength)
        );
        assert_eq!(
            constant.petrosian.dimension.value().unwrap().to_bits(),
            1 << 16
        );
        assert_eq!(
            constant
                .sample_entropy
                .entropy_nats
                .value()
                .unwrap()
                .to_bits(),
            0
        );

        let ties = [0, 10, 0, 10, 20, 10, 20, 30, 20, 30, 40, 30, 40, 50, 40, 50];
        let tied = profile.evaluate(&ties, &mut workspace).unwrap();
        let (matches, extended, _) = oracle_sample_entropy(&ties, 1, 10);
        assert_eq!(
            (
                tied.sample_entropy.template_matches,
                tied.sample_entropy.extended_matches
            ),
            (matches, extended)
        );

        let extrema = [
            i16::MIN,
            i16::MAX,
            i16::MIN,
            i16::MAX,
            0,
            -1,
            1,
            i16::MAX,
            i16::MIN,
            4,
            -4,
            8,
            -8,
            16,
            -16,
            0,
        ];
        assert!(profile.evaluate(&extrema, &mut workspace).is_ok());
        assert!(FractalBuilder::<129, 0, i16>::new([]).is_err());
        assert!(FractalBuilder::<16, 2, i16>::new([4, 4]).is_err());
        assert!(
            FractalBuilder::<16, 2, i16>::new([4, 8])
                .unwrap()
                .build()
                .is_err()
        );
        assert_eq!(MAX_VALIDATED_FRACTAL_SAMPLES, 128);
    }

    #[test]
    fn type_selection_changes_workspace_output_and_metadata() {
        let katz = FractalBuilder::<64, 0, i16>::new([])
            .unwrap()
            .katz()
            .build()
            .unwrap();
        let dfa = FractalBuilder::<64, 4, i16>::new([4, 8, 16, 32])
            .unwrap()
            .detrended_fluctuation()
            .build()
            .unwrap();
        assert_eq!(katz.requirements(64).unwrap().workspace_bytes, 0);
        assert!(dfa.requirements(64).unwrap().workspace_bytes > 64 * 8);
        assert!(katz.descriptor().katz.is_some());
        assert!(katz.descriptor().dfa.is_none());
        assert!(dfa.descriptor().dfa.is_some());
        assert!(dfa.descriptor().katz.is_none());
        assert_eq!(dfa.descriptor().scales, &[4, 8, 16, 32]);
        assert!(dfa.descriptor().checked_overflow);
    }

    /// Sixteen distinct samples for a [`BrokenView`] that fails at one index.
    const RAMP: [i16; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

    #[test]
    fn capacity_and_broken_view_failures_are_typed_without_panicking() {
        let profile = FractalBuilder::<16, 2, i16>::new([4, 8])
            .unwrap()
            .detrended_fluctuation()
            .build()
            .unwrap();
        let mut workspace = FractalWorkspace::new();
        assert_eq!(
            profile.evaluate(&[] as &[i16], &mut workspace),
            Err(Error::EmptyInput)
        );
        assert_eq!(
            profile.evaluate(&[0; 17], &mut workspace),
            Err(Error::CapacityExceeded)
        );
        assert_eq!(
            profile.evaluate(&BrokenView::at(&RAMP, 9), &mut workspace),
            Err(Error::ViewContractViolation)
        );
    }

    #[test]
    fn requirements_cover_declared_worst_case_work() {
        let profile = FractalBuilder::<64, 6, i16>::new(SCALES)
            .unwrap()
            .detrended_fluctuation()
            .rescaled_range()
            .higuchi()
            .katz()
            .petrosian()
            .sample_entropy::<2>(250)
            .build()
            .unwrap();
        let work = profile.requirements(64).unwrap();
        assert_eq!(work.dfa_blocks, 16 + 8 + 4 + 2);
        assert_eq!(work.hurst_blocks, work.dfa_blocks);
        assert_eq!(work.sample_entropy_template_pairs, 62 * 61 / 2);
        assert_eq!(
            work.sample_entropy_component_comparisons,
            work.sample_entropy_template_pairs * 3
        );
        assert!(work.higuchi_differences > 64);
        assert!(work.sample_reads > 64);
        assert!(work.maximum_logarithm_refinement_steps > 0);
        assert!(work.maximum_integer_square_roots >= work.hurst_blocks);
    }
}

mod spectral {
    use super::common::lcg::lcg32;
    use super::common::view::BrokenView;

    use krabilorean::Error;
    use krabilorean::windowed::spectral::{
        DirectDft, DirectDftWorkspace, KeepDc, PeriodicHann, Radix2Fft, Radix2FftWorkspace,
        Rectangular, RemoveMean, SpectralConfig, SpectralProfile,
    };

    // Corpus-scoped regression thresholds.
    const CORPUS_MAX_POWER_ERROR_PPM: u32 = 50;

    const CORPUS_MAX_PARSEVAL_ERROR_PPM: u32 = 50;

    const MAX_BIN_ERROR_SHARE: f64 = CORPUS_MAX_POWER_ERROR_PPM as f64 / 1_000_000.0;

    const MAX_PARSEVAL_ERROR_SHARE: f64 = CORPUS_MAX_PARSEVAL_ERROR_PPM as f64 / 1_000_000.0;

    // Generated with PocketFFT's public r2c interface at commit
    // c90e55b3d529f8efa40ed01a20de22405f45fc65 of https://github.com/mreineck/pocketfft
    // (BSD-3-Clause).
    const POCKETFFT_TONE_16: [f64; 9] = [
        0.0,
        0.0,
        32_763_051_845.186,
        0.0,
        0.0,
        0.0,
        186.814_001_979_057_9,
        0.0,
        0.0,
    ];

    const POCKETFFT_MIXED_32: [f64; 17] = [
        0.0,
        9_089_400_092.031_036,
        5_570_892_649.513_999,
        7_745_785_984.712_268,
        1_126_323_370.876_804_4,
        8_545_826_819.933_791,
        32_839_367_017.946_724,
        28_950_820_510.951_27,
        77_836_625_920.0,
        99_437_794_937.840_13,
        11_024_131_985.828_49,
        46_808_591_922.328_63,
        34_376_186_709.123_2,
        164_705_245_561.405_7,
        275_345_681_306.710_8,
        48_412_091_802.797_195,
        22_764_774_400.0,
    ];

    fn oracle_spectrum(samples: &[i16], hann: bool, remove_mean: bool) -> Vec<f64> {
        let count = samples.len();
        let sum: i64 = samples.iter().map(|sample| i64::from(*sample)).sum();
        let conditioned: Vec<f64> = samples
            .iter()
            .enumerate()
            .map(|(index, sample)| {
                let scaled = count as i64 * i64::from(*sample);
                let centered = if remove_mean { scaled - sum } else { scaled };
                let coefficient = if hann {
                    0.5 - 0.5 * (2.0 * std::f64::consts::PI * index as f64 / count as f64).cos()
                } else {
                    1.0
                };
                (centered as f64 * coefficient).round()
            })
            .collect();
        (0..=count / 2)
            .map(|bin| {
                let mut real = 0.0;
                let mut imaginary = 0.0;
                for (index, sample) in conditioned.iter().copied().enumerate() {
                    let angle =
                        2.0 * std::f64::consts::PI * bin as f64 * index as f64 / count as f64;
                    real += sample * angle.cos();
                    imaginary -= sample * angle.sin();
                }
                let raw = real * real + imaginary * imaginary;
                if bin != 0 && bin != count / 2 {
                    2.0 * raw
                } else {
                    raw
                }
            })
            .collect()
    }

    fn assert_close(actual: &[u64], expected: &[f64], tolerance: f64) {
        assert_eq!(actual.len(), expected.len());
        let total: f64 = expected.iter().sum::<f64>().max(1.0);
        for (bin, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let share = (*actual as f64 - *expected).abs() / total;
            assert!(
                share <= tolerance,
                "bin={bin} actual={actual} expected={expected} error share={share}"
            );
        }
    }

    fn assert_parseval(powers: &[u64], time_energy: u64, samples: usize) {
        let frequency_energy: u128 = powers.iter().map(|power| u128::from(*power)).sum();
        let expected = u128::from(time_energy) * samples as u128;
        let difference = frequency_energy.abs_diff(expected) as f64;
        let share = difference / (expected as f64).max(1.0);
        assert!(
            share <= MAX_PARSEVAL_ERROR_SHARE,
            "Parseval error share={share}"
        );
    }

    fn mixed_32() -> [i16; 32] {
        [
            31, -17, 409, -812, 1200, 17, -300, 55, -91, 777, -1024, 2047, -63, 88, -512, 19, 3000,
            -2999, 401, -333, 222, -111, 73, -45, 28, -16, 9, -4, 2, -1, 0, 5,
        ]
    }

    fn qualify_length<const N: usize>() {
        let mut samples = [0_i16; N];
        let mut state = 0xa5_c3_19_7d_u32 ^ N as u32;
        for sample in &mut samples {
            state = state.wrapping_mul(22_695_477).wrapping_add(1);
            *sample = (state >> 16) as i16;
        }
        let config = SpectralConfig::new(48_000, ((N / 8).max(1)) as u8, 95, 100).unwrap();
        let direct =
            SpectralProfile::<DirectDft, PeriodicHann, RemoveMean, N, i16>::new(config).unwrap();
        let fft =
            SpectralProfile::<Radix2Fft, PeriodicHann, RemoveMean, N, i16>::new(config).unwrap();
        let mut direct_workspace = DirectDftWorkspace::new();
        let mut fft_workspace = Radix2FftWorkspace::new();
        let direct_result = direct.evaluate(&samples, &mut direct_workspace).unwrap();
        let fft_result = fft.evaluate(&samples, &mut fft_workspace).unwrap();
        let expected = oracle_spectrum(&samples, true, true);
        assert_close(
            direct_result.spectrum.powers,
            &expected,
            MAX_BIN_ERROR_SHARE,
        );
        assert_close(fft_result.spectrum.powers, &expected, MAX_BIN_ERROR_SHARE);
        assert_parseval(
            direct_result.spectrum.powers,
            direct_result.spectrum.time_domain_energy,
            N,
        );
        assert_parseval(
            fft_result.spectrum.powers,
            fft_result.spectrum.time_domain_energy,
            N,
        );
    }

    #[test]
    fn every_supported_radix_two_order_meets_the_error_contract() {
        qualify_length::<4>();
        qualify_length::<8>();
        qualify_length::<16>();
        qualify_length::<32>();
        qualify_length::<64>();
        qualify_length::<128>();
    }

    #[test]
    fn both_backends_match_an_independent_dft_and_parseval() {
        const N: usize = 32;
        let samples = mixed_32();
        let config = SpectralConfig::new(12_800, 5, 95, 100).unwrap();
        let direct =
            SpectralProfile::<DirectDft, Rectangular, RemoveMean, N, i16>::new(config).unwrap();
        let fft =
            SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, N, i16>::new(config).unwrap();
        let mut direct_workspace = DirectDftWorkspace::new();
        let mut fft_workspace = Radix2FftWorkspace::new();
        let direct_result = direct.evaluate(&samples, &mut direct_workspace).unwrap();
        let fft_result = fft.evaluate(&samples, &mut fft_workspace).unwrap();
        let expected = oracle_spectrum(&samples, false, true);

        assert_close(
            direct_result.spectrum.powers,
            &expected,
            MAX_BIN_ERROR_SHARE,
        );
        assert_close(fft_result.spectrum.powers, &expected, MAX_BIN_ERROR_SHARE);
        assert_close(
            direct_result.spectrum.powers,
            &fft_result
                .spectrum
                .powers
                .iter()
                .map(|value| *value as f64)
                .collect::<Vec<_>>(),
            MAX_BIN_ERROR_SHARE,
        );
        assert_parseval(
            direct_result.spectrum.powers,
            direct_result.spectrum.time_domain_energy,
            N,
        );
        assert_parseval(
            fft_result.spectrum.powers,
            fft_result.spectrum.time_domain_energy,
            N,
        );
        assert_eq!(
            fft_result.spectrum.frequency(3).unwrap().numerator_hz,
            38_400
        );
        assert_eq!(
            fft_result.spectrum.frequency(3).unwrap().denominator.get(),
            32
        );
        assert_eq!(
            fft_result.dominant_frequency().unwrap().denominator.get(),
            32
        );
        assert_eq!(
            fft_result
                .median_power_frequency()
                .unwrap()
                .denominator
                .get(),
            32
        );
        assert_eq!(
            fft_result.roll_off_frequency().unwrap().denominator.get(),
            32
        );
    }

    #[test]
    fn periodic_hann_matches_the_independent_definition() {
        const N: usize = 64;
        let mut samples = [0_i16; N];
        let mut state = 0x12_34_56_78_u32;
        for sample in &mut samples {
            state = lcg32(state);
            *sample = (state >> 16) as i16;
        }
        let config = SpectralConfig::new(48_000, 8, 9, 10).unwrap();
        let profile =
            SpectralProfile::<Radix2Fft, PeriodicHann, RemoveMean, N, i16>::new(config).unwrap();
        let mut workspace = Radix2FftWorkspace::new();
        let result = profile.evaluate(&samples, &mut workspace).unwrap();
        let expected = oracle_spectrum(&samples, true, true);
        assert_close(result.spectrum.powers, &expected, MAX_BIN_ERROR_SHARE);
        assert_parseval(
            result.spectrum.powers,
            result.spectrum.time_domain_energy,
            N,
        );
    }

    #[test]
    fn pinned_pocketfft_black_box_vectors_bound_both_personalities() {
        let tone = [
            1000, 707, 0, -707, -1000, -707, 0, 707, 1000, 707, 0, -707, -1000, -707, 0, 707,
        ];
        let config = SpectralConfig::new(16_000, 3, 95, 100).unwrap();
        let direct =
            SpectralProfile::<DirectDft, Rectangular, RemoveMean, 16, i16>::new(config).unwrap();
        let fft =
            SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, 16, i16>::new(config).unwrap();
        let mut direct_workspace = DirectDftWorkspace::new();
        let mut fft_workspace = Radix2FftWorkspace::new();
        let direct_result = direct.evaluate(&tone, &mut direct_workspace).unwrap();
        let fft_result = fft.evaluate(&tone, &mut fft_workspace).unwrap();
        assert_close(
            direct_result.spectrum.powers,
            &POCKETFFT_TONE_16,
            MAX_BIN_ERROR_SHARE,
        );
        assert_close(
            fft_result.spectrum.powers,
            &POCKETFFT_TONE_16,
            MAX_BIN_ERROR_SHARE,
        );

        let mixed = mixed_32();
        let profile =
            SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, 32, i16>::new(config).unwrap();
        let mut workspace = Radix2FftWorkspace::new();
        let result = profile.evaluate(&mixed, &mut workspace).unwrap();
        assert_close(
            result.spectrum.powers,
            &POCKETFFT_MIXED_32,
            MAX_BIN_ERROR_SHARE,
        );
    }

    #[test]
    fn constants_impulses_alternation_and_extrema_have_explicit_behavior() {
        const N: usize = 128;
        let config = SpectralConfig::new(25_600, 16, 95, 100).unwrap();
        let removed =
            SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, N, i16>::new(config).unwrap();
        let removed_direct =
            SpectralProfile::<DirectDft, Rectangular, RemoveMean, N, i16>::new(config).unwrap();
        let kept = SpectralProfile::<Radix2Fft, Rectangular, KeepDc, N, i16>::new(config).unwrap();
        let mut workspace = Radix2FftWorkspace::new();
        let mut direct_workspace = DirectDftWorkspace::new();

        let constant = [i16::MAX; N];
        let result = removed.evaluate(&constant, &mut workspace).unwrap();
        assert!(result.spectrum.powers.iter().all(|power| *power == 0));
        assert_eq!(result.values.distribution, None);
        let direct_result = removed_direct
            .evaluate(&constant, &mut direct_workspace)
            .unwrap();
        assert!(
            direct_result
                .spectrum
                .powers
                .iter()
                .all(|power| *power == 0)
        );
        let result = kept.evaluate(&constant, &mut workspace).unwrap();
        assert!(result.spectrum.powers[0] > 0);
        assert_eq!(result.values.total_non_dc_power, 0);
        // Only mean removal reads the window once more for its sum.
        assert_eq!(kept.requirements().sum_sample_reads, 0);
        assert_eq!(removed.requirements().sum_sample_reads, N);
        assert_eq!(removed_direct.requirements().sum_sample_reads, N);

        let mut impulse = [0_i16; N];
        impulse[3] = i16::MAX;
        let result = removed.evaluate(&impulse, &mut workspace).unwrap();
        assert!(result.values.distribution.is_some());
        assert_parseval(
            result.spectrum.powers,
            result.spectrum.time_domain_energy,
            N,
        );
        let direct_result = removed_direct
            .evaluate(&impulse, &mut direct_workspace)
            .unwrap();
        assert_close(
            direct_result.spectrum.powers,
            &oracle_spectrum(&impulse, false, true),
            MAX_BIN_ERROR_SHARE,
        );

        let alternating: [i16; N] =
            core::array::from_fn(|index| if index % 2 == 0 { i16::MIN } else { i16::MAX });
        let result = removed.evaluate(&alternating, &mut workspace).unwrap();
        let nyquist = u8::try_from(N / 2).unwrap();
        let distribution = result.values.distribution.unwrap();
        assert_eq!(distribution.dominant_bin.get(), nyquist);
        assert_eq!(distribution.median_power_bin.get(), nyquist);
        let direct_result = removed_direct
            .evaluate(&alternating, &mut direct_workspace)
            .unwrap();
        let distribution = direct_result.values.distribution.unwrap();
        assert_eq!(distribution.dominant_bin.get(), nyquist);
        assert_eq!(distribution.median_power_bin.get(), nyquist);
    }

    #[test]
    fn scalar_reductions_match_batch_power_formulas() {
        const N: usize = 32;
        let samples = mixed_32();
        let config = SpectralConfig::new(3_200, 4, 3, 4).unwrap();
        let profile =
            SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, N, i16>::new(config).unwrap();
        let mut workspace = Radix2FftWorkspace::new();
        let result = profile.evaluate(&samples, &mut workspace).unwrap();
        let powers = result.spectrum.powers;
        let total: u64 = powers.iter().skip(1).sum();
        let low: u64 = powers.iter().take(5).skip(1).sum();
        let dominant = powers
            .iter()
            .copied()
            .enumerate()
            .skip(1)
            .max_by_key(|(bin, power)| (*power, core::cmp::Reverse(*bin)))
            .map(|(bin, _)| bin);
        let weighted: f64 = powers
            .iter()
            .copied()
            .enumerate()
            .skip(1)
            .map(|(bin, power)| bin as f64 * power as f64)
            .sum();
        let centroid = weighted / total as f64;
        let spread = (powers
            .iter()
            .copied()
            .enumerate()
            .skip(1)
            .map(|(bin, power)| (bin as f64 - centroid).powi(2) * power as f64)
            .sum::<f64>()
            / total as f64)
            .sqrt();
        let entropy = powers
            .iter()
            .copied()
            .skip(1)
            .filter(|power| *power != 0)
            .map(|power| {
                let probability = power as f64 / total as f64;
                -probability * probability.log2()
            })
            .sum::<f64>();
        let cumulative_bin = |numerator: u128, denominator: u128| {
            let mut cumulative = 0_u128;
            powers
                .iter()
                .copied()
                .enumerate()
                .skip(1)
                .find_map(|(bin, power)| {
                    cumulative += u128::from(power);
                    (cumulative * denominator >= u128::from(total) * numerator).then_some(bin)
                })
                .unwrap()
        };

        assert_eq!(result.values.total_non_dc_power, total);
        assert_eq!(result.values.low_band_power, low);
        let distribution = result.values.distribution.unwrap();
        let bin = |bin: core::num::NonZeroU8| usize::from(bin.get());
        assert_eq!(Some(bin(distribution.dominant_bin)), dominant);
        assert_eq!(bin(distribution.median_power_bin), cumulative_bin(1, 2));
        assert_eq!(bin(distribution.roll_off_bin), cumulative_bin(3, 4));
        assert!((distribution.centroid_bins.to_num::<f64>() - centroid).abs() < 2.0 / 65_536.0);
        assert!((distribution.spread_bins.to_num::<f64>() - spread).abs() < 2.0 / 65_536.0);
        assert!((distribution.entropy_bits.to_num::<f64>() - entropy).abs() < 4.0 / 65_536.0);
    }

    #[test]
    fn work_and_metadata_distinguish_personality_but_share_semantics() {
        let config = SpectralConfig::new(8_000, 4, 95, 100).unwrap();
        let direct =
            SpectralProfile::<DirectDft, Rectangular, RemoveMean, 32, i16>::new(config).unwrap();
        let fft =
            SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, 32, i16>::new(config).unwrap();
        let direct_work = direct.requirements();
        let fft_work = fft.requirements();
        assert_eq!(direct_work.conditioned_sample_evaluations, 32 * 17);
        assert_eq!(direct_work.direct_dft_terms, 32 * 16);
        assert_eq!(direct_work.fft_butterflies, 0);
        assert_eq!(fft_work.direct_dft_terms, 0);
        assert_eq!(fft_work.fft_butterflies, 16 * 5);
        assert_eq!(direct_work.maximum_feature_bin_reads, 49);
        assert_eq!(direct_work.maximum_log2_refinement_steps, 17 * 16);
        assert_eq!(direct_work.maximum_integer_square_roots, 1);
        assert!(direct_work.workspace_bytes < fft_work.workspace_bytes);
        assert_ne!(direct.descriptor().backend, fft.descriptor().backend);
        assert_ne!(
            direct.descriptor().transform_complexity,
            fft.descriptor().transform_complexity
        );
        assert_eq!(direct.descriptor().coefficient_fractional_bits, 30);
        assert_eq!(direct.descriptor().conditioned_input_scale, 32);
        assert!(!direct.descriptor().transform_normalized);
        assert_eq!(direct.descriptor().interior_power_multiplier, 2);
        assert!(direct.descriptor().checked_overflow);
        assert_eq!(
            direct.descriptor().fields[0].complexity,
            direct.descriptor().transform_complexity
        );
        assert_eq!(
            fft.descriptor().fields[0].complexity,
            fft.descriptor().transform_complexity
        );
        assert_eq!(
            direct.descriptor().fields[1..],
            fft.descriptor().fields[1..]
        );
        assert!(
            SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, 256, i16>::new(config).is_err()
        );
        assert!(
            SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, 12, i16>::new(config).is_err()
        );
        let oversized_band = SpectralConfig::new(8_000, 9, 95, 100).unwrap();
        assert!(
            SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, 16, i16>::new(oversized_band)
                .is_err()
        );
    }

    /// Sixteen distinct samples for a [`BrokenView`] that fails at one index.
    const RAMP: [i16; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

    #[test]
    fn exact_length_and_view_failures_are_typed_without_panicking() {
        let profile = SpectralProfile::<Radix2Fft, Rectangular, RemoveMean, 16, i16>::new(
            SpectralConfig::new(8_000, 4, 95, 100).unwrap(),
        )
        .unwrap();
        let mut workspace = Radix2FftWorkspace::new();
        assert_eq!(
            profile.evaluate(&[0_i16; 8], &mut workspace),
            Err(Error::InvalidConfiguration)
        );
        assert_eq!(
            profile.evaluate(&BrokenView::at(&RAMP, 7), &mut workspace),
            Err(Error::ViewContractViolation)
        );
    }
}

/// A `BrokenView` failing at any index is refused with `ViewContractViolation`. `evaluate`
/// documents the workspace contents as unspecified after that error, so the tests check that the
/// same workspace then evaluates a good window exactly as a fresh one does.
mod broken_views {
    use super::common::view::BrokenView;

    use krabilorean::Error;
    use krabilorean::windowed::fractal::{FractalBuilder, FractalWorkspace};
    use krabilorean::windowed::spectral::{
        DirectDft, DirectDftWorkspace, KeepDc, PeriodicHann, Radix2Fft, Radix2FftWorkspace,
        RemoveMean, SpectralConfig, SpectralProfile,
    };

    const GOOD: [i16; 16] = [
        40, -12, 300, 7, -250, 18, 99, -3, 61, -140, 5, 222, -17, 0, 88, -64,
    ];

    const OTHER: [i16; 16] = [-5, 9, -2, 14, 3, -30, 27, 1, -8, 16, 11, -21, 4, 6, -13, 2];

    macro_rules! check_fractal {
        ($profile:expr) => {{
            let profile = $profile;
            let mut reference = FractalWorkspace::new();
            let expected = profile.evaluate(&GOOD[..], &mut reference).expect("window");
            for broken in 0..OTHER.len() {
                let mut used = FractalWorkspace::new();
                for round in ["fresh", "after a good window"] {
                    assert_eq!(
                        profile.evaluate(&BrokenView::at(&OTHER, broken), &mut used),
                        Err(Error::ViewContractViolation),
                        "index {broken}, {round}"
                    );
                    assert_eq!(
                        profile.evaluate(&GOOD[..], &mut used),
                        Ok(expected),
                        "index {broken}, {round}"
                    );
                }
            }
        }};
    }

    #[test]
    fn a_fractal_workspace_is_reusable_after_a_broken_view_at_every_index() {
        let every_slot = FractalBuilder::<16, 2, i16>::new([4, 8])
            .expect("schedule")
            .detrended_fluctuation()
            .rescaled_range()
            .higuchi()
            .katz()
            .petrosian()
            .sample_entropy::<2>(250)
            .build()
            .expect("profile");
        check_fractal!(every_slot);
        // Without Katz or Petrosian no slot reads the whole view before writing the workspace.
        let writing_slots = FractalBuilder::<16, 2, i16>::new([4, 8])
            .expect("schedule")
            .detrended_fluctuation()
            .rescaled_range()
            .higuchi()
            .sample_entropy::<2>(250)
            .build()
            .expect("profile");
        check_fractal!(writing_slots);
    }

    macro_rules! check_spectral {
        ($backend:ty, $workspace:ty, $dc:ty) => {{
            let config = SpectralConfig::new(8_000, 4, 95, 100).expect("config");
            let profile = SpectralProfile::<$backend, PeriodicHann, $dc, 16, i16>::new(config)
                .expect("profile");
            let mut reference = <$workspace>::new();
            let expected = profile.evaluate(&GOOD[..], &mut reference).expect("window");
            let mut used = <$workspace>::new();
            for broken in 0..OTHER.len() {
                assert_eq!(
                    profile
                        .evaluate(&BrokenView::at(&OTHER, broken), &mut used)
                        .err(),
                    Some(Error::ViewContractViolation),
                    "index {broken}"
                );
                assert_eq!(
                    profile.evaluate(&GOOD[..], &mut used),
                    Ok(expected),
                    "index {broken}"
                );
            }
        }};
    }

    #[test]
    fn spectral_workspaces_are_reusable_after_a_broken_view_at_every_index() {
        check_spectral!(Radix2Fft, Radix2FftWorkspace<16>, RemoveMean);
        check_spectral!(Radix2Fft, Radix2FftWorkspace<16>, KeepDc);
        check_spectral!(DirectDft, DirectDftWorkspace<16>, RemoveMean);
        check_spectral!(DirectDft, DirectDftWorkspace<16>, KeepDc);
    }
}
