//! Compile-time niche pins for composite public `Result<T, Error>` types and `u8 < u32`
//! narrow-counter bounds; tests also bound `u8` windowed and cache layouts.

use crate::Error;

const _: () = {
    assert!(
        size_of::<Result<crate::windowed::WindowResult<'static, u8, i16>, Error>>()
            == size_of::<crate::windowed::WindowResult<'static, u8, i16>>()
    );
    assert!(
        size_of::<Result<crate::windowed::CompactResult<'static, u8, i16>, Error>>()
            == size_of::<crate::windowed::CompactResult<'static, u8, i16>>()
    );
    assert!(
        size_of::<Result<crate::windowed::diagnostic::DiagnosticResult<'static, 8, u8, i16>, Error>>(
        ) == size_of::<crate::windowed::diagnostic::DiagnosticResult<'static, 8, u8, i16>>()
    );
    assert!(
        size_of::<
            Result<
                crate::windowed::shape::ShapeResult<
                    crate::windowed::shape::RunLengthsSnapshot,
                    crate::windowed::shape::DifferenceThresholdSnapshot,
                    crate::windowed::shape::TimeReversalSnapshot<i64>,
                    crate::windowed::shape::DataRangeModesSnapshot<i16>,
                >,
                Error,
            >,
        >() == size_of::<
            crate::windowed::shape::ShapeResult<
                crate::windowed::shape::RunLengthsSnapshot,
                crate::windowed::shape::DifferenceThresholdSnapshot,
                crate::windowed::shape::TimeReversalSnapshot<i64>,
                crate::windowed::shape::DataRangeModesSnapshot<i16>,
            >,
        >()
    );
    assert!(
        size_of::<
            Result<
                crate::windowed::shape::ShapeResult<
                    crate::windowed::shape::RunLengthsSnapshot,
                    (),
                    (),
                    (),
                >,
                Error,
            >,
        >() == size_of::<
            crate::windowed::shape::ShapeResult<
                crate::windowed::shape::RunLengthsSnapshot,
                (),
                (),
                (),
            >,
        >()
    );
    assert!(
        size_of::<
            Result<
                crate::windowed::fractal::FractalResult<
                    crate::windowed::fractal::DfaSnapshot,
                    crate::windowed::fractal::HurstSnapshot,
                    crate::windowed::fractal::HiguchiSnapshot,
                    crate::windowed::fractal::KatzSnapshot,
                    crate::windowed::fractal::PetrosianSnapshot,
                    crate::windowed::fractal::SampleEntropySnapshot<i16>,
                >,
                Error,
            >,
        >() == size_of::<
            crate::windowed::fractal::FractalResult<
                crate::windowed::fractal::DfaSnapshot,
                crate::windowed::fractal::HurstSnapshot,
                crate::windowed::fractal::HiguchiSnapshot,
                crate::windowed::fractal::KatzSnapshot,
                crate::windowed::fractal::PetrosianSnapshot,
                crate::windowed::fractal::SampleEntropySnapshot<i16>,
            >,
        >()
    );
    assert!(
        size_of::<
            Result<
                crate::windowed::fractal::FractalResult<
                    (),
                    (),
                    (),
                    crate::windowed::fractal::KatzSnapshot,
                    crate::windowed::fractal::PetrosianSnapshot,
                    (),
                >,
                Error,
            >,
        >() == size_of::<
            crate::windowed::fractal::FractalResult<
                (),
                (),
                (),
                crate::windowed::fractal::KatzSnapshot,
                crate::windowed::fractal::PetrosianSnapshot,
                (),
            >,
        >()
    );
    assert!(
        size_of::<Result<crate::windowed::spectral::SpectralResult<'static>, Error>>()
            == size_of::<crate::windowed::spectral::SpectralResult<'static>>()
    );
    assert!(
        size_of::<Result<crate::windowed::dynamics::GaussianMiSnapshot<'static>, Error>>()
            == size_of::<crate::windowed::dynamics::GaussianMiSnapshot<'static>>()
    );
    assert!(
        size_of::<
            Result<
                crate::windowed::dynamics::BlockGaussianMiEvaluation<
                    'static,
                    12,
                    crate::arithmetic::NearestTiesAway,
                >,
                Error,
            >,
        >() == size_of::<
            crate::windowed::dynamics::BlockGaussianMiEvaluation<
                'static,
                12,
                crate::arithmetic::NearestTiesAway,
            >,
        >()
    );
    assert!(
        size_of::<Result<crate::windowed::dynamics::BoundedGaussianMiEvaluation<'static>, Error>>()
            == size_of::<crate::windowed::dynamics::BoundedGaussianMiEvaluation<'static>>()
    );
    assert!(
        size_of::<Result<crate::windowed::dynamics::LimbGaussianMiEvaluation<'static>, Error>>()
            == size_of::<crate::windowed::dynamics::LimbGaussianMiEvaluation<'static>>()
    );
    assert!(
        size_of::<
            Result<
                crate::windowed::dynamics::BlockRetainedCaptureEvaluation<
                    'static,
                    10,
                    crate::arithmetic::NearestTiesAway,
                >,
                Error,
            >,
        >() == size_of::<
            crate::windowed::dynamics::BlockRetainedCaptureEvaluation<
                'static,
                10,
                crate::arithmetic::NearestTiesAway,
            >,
        >()
    );
    assert!(
        size_of::<
            Result<crate::windowed::dynamics::BoundedRetainedCaptureEvaluation<'static>, Error>,
        >() == size_of::<crate::windowed::dynamics::BoundedRetainedCaptureEvaluation<'static>>()
    );
    assert!(
        size_of::<Result<crate::windowed::dynamics::LimbRetainedCaptureEvaluation<'static>, Error>>(
        ) == size_of::<crate::windowed::dynamics::LimbRetainedCaptureEvaluation<'static>>()
    );
    assert!(
        size_of::<Result<crate::windowed::dynamics::DelayEmbeddingEvaluation<'static>, Error>>()
            == size_of::<crate::windowed::dynamics::DelayEmbeddingEvaluation<'static>>()
    );
    assert!(
        size_of::<Result<crate::windowed::dynamics::FluctuationCrossoverEvaluation, Error>>()
            == size_of::<crate::windowed::dynamics::FluctuationCrossoverEvaluation>()
    );
    assert!(
        size_of::<Result<crate::feature_bank::periodicity::PeriodicityResult, Error>>()
            == size_of::<crate::feature_bank::periodicity::PeriodicityResult>()
    );
    assert!(
        size_of::<
            Result<
                crate::feature_bank::periodicity::BlockPeriodicityEvaluation<
                    12,
                    crate::arithmetic::NearestTiesAway,
                >,
                Error,
            >,
        >() == size_of::<
            crate::feature_bank::periodicity::BlockPeriodicityEvaluation<
                12,
                crate::arithmetic::NearestTiesAway,
            >,
        >()
    );
    assert!(
        size_of::<Result<crate::feature_bank::periodicity::BoundedPeriodicityEvaluation, Error>>()
            == size_of::<crate::feature_bank::periodicity::BoundedPeriodicityEvaluation>()
    );
    assert!(
        size_of::<Result<crate::feature_bank::periodicity::LimbPeriodicityEvaluation, Error>>()
            == size_of::<crate::feature_bank::periodicity::LimbPeriodicityEvaluation>()
    );
    assert!(
        size_of::<Result<crate::personality::BoundedVariance64, Error>>()
            == size_of::<crate::personality::BoundedVariance64>()
    );
    assert!(
        size_of::<Result<crate::personality::LimbVariance32, Error>>()
            == size_of::<crate::personality::LimbVariance32>()
    );
    assert!(
        size_of::<Result<crate::personality::BlockVariance32, Error>>()
            == size_of::<crate::personality::BlockVariance32>()
    );
    assert!(
        size_of::<Result<crate::personality::BoundedCorrelation64, Error>>()
            == size_of::<crate::personality::BoundedCorrelation64>()
    );
    assert!(
        size_of::<Result<crate::personality::LimbCorrelation32, Error>>()
            == size_of::<crate::personality::LimbCorrelation32>()
    );
    assert!(
        size_of::<Result<crate::personality::BlockCorrelation32, Error>>()
            == size_of::<crate::personality::BlockCorrelation32>()
    );
    assert!(
        size_of::<
            Result<
                crate::rolling::HorizonResult<
                    'static,
                    crate::rolling::distribution::RollingPowerOfTwoHistogram<8, u32, i16>,
                    2,
                    i16,
                >,
                Error,
            >,
        >() == size_of::<
            crate::rolling::HorizonResult<
                'static,
                crate::rolling::distribution::RollingPowerOfTwoHistogram<8, u32, i16>,
                2,
                i16,
            >,
        >()
    );
    assert!(
        size_of::<Result<crate::interval::Rotation<u32>, Error>>()
            == size_of::<crate::interval::Rotation<u32>>()
    );
    assert!(
        size_of::<Result<crate::feature_bank::diagnostic::DiagnosticRefresh<2>, Error>>()
            == size_of::<crate::feature_bank::diagnostic::DiagnosticRefresh<2>>()
    );
    assert!(
        size_of::<Result<crate::feature_bank::fractal::FractalRefresh, Error>>()
            == size_of::<crate::feature_bank::fractal::FractalRefresh>()
    );
    assert!(
        size_of::<Result<crate::feature_bank::spectral::SpectralRefresh, Error>>()
            == size_of::<crate::feature_bank::spectral::SpectralRefresh>()
    );
};

const _: () = {
    assert!(
        size_of::<crate::windowed::WindowHistogram<'static, u8, i16>>()
            < size_of::<crate::windowed::WindowHistogram<'static, u32, i16>>()
    );
    assert!(
        size_of::<crate::windowed::WindowSummary<u8, i16>>()
            < size_of::<crate::windowed::WindowSummary<u32, i16>>()
    );
    assert!(
        size_of::<crate::windowed::WindowResult<'static, u8, i16>>()
            < size_of::<crate::windowed::WindowResult<'static, u32, i16>>()
    );
    assert!(
        size_of::<crate::windowed::CompactResult<'static, u8, i16>>()
            < size_of::<crate::windowed::CompactResult<'static, u32, i16>>()
    );
    assert!(
        size_of::<crate::windowed::diagnostic::DiagnosticValues<u8, i16>>()
            < size_of::<crate::windowed::diagnostic::DiagnosticValues<u32, i16>>()
    );
    assert!(
        size_of::<crate::windowed::diagnostic::DiagnosticResult<'static, 8, u8, i16>>()
            < size_of::<crate::windowed::diagnostic::DiagnosticResult<'static, 8, u32, i16>>()
    );
    assert!(
        size_of::<crate::windowed::diagnostic::TransitionStructure<u8>>()
            < size_of::<crate::windowed::diagnostic::TransitionStructure<u32>>()
    );
    assert!(
        size_of::<crate::windowed::diagnostic::TransitionEdge<u8>>()
            < size_of::<crate::windowed::diagnostic::TransitionEdge<u32>>()
    );
    assert!(
        size_of::<crate::windowed::diagnostic::LongStretches<u8>>()
            < size_of::<crate::windowed::diagnostic::LongStretches<u32>>()
    );
    assert!(
        size_of::<crate::windowed::diagnostic::PnnChangeRate<u8>>()
            < size_of::<crate::windowed::diagnostic::PnnChangeRate<u32>>()
    );
    assert!(
        size_of::<crate::windowed::diagnostic::MotifEntropy<u8>>()
            < size_of::<crate::windowed::diagnostic::MotifEntropy<u32>>()
    );
    assert!(
        size_of::<crate::feature_bank::diagnostic::DiagnosticCache<64, 8, 2, u8, i16>>()
            < size_of::<crate::feature_bank::diagnostic::DiagnosticCache<64, 8, 2, u32, i16>>()
    );
};

// Windowed result sizes at `C = u8`, `S = i16` for 32-bit and 64-bit layout pins.
#[cfg(any(
    all(target_pointer_width = "32", not(target_arch = "avr")),
    target_pointer_width = "64"
))]
const fn windowed_layouts() -> [usize; 12] {
    use crate::windowed::diagnostic::{
        DiagnosticResult, DiagnosticValues, LongStretches, MotifEntropy, PnnChangeRate,
        TransitionEdge, TransitionStructure,
    };
    use crate::windowed::{CompactResult, WindowHistogram, WindowResult, WindowSummary};
    [
        size_of::<WindowHistogram<'static, u8, i16>>(),
        size_of::<WindowSummary<u8, i16>>(),
        size_of::<WindowResult<'static, u8, i16>>(),
        size_of::<CompactResult<'static, u8, i16>>(),
        size_of::<DiagnosticValues<u8, i16>>(),
        size_of::<DiagnosticResult<'static, 8, u8, i16>>(),
        size_of::<TransitionStructure<u8>>(),
        size_of::<TransitionEdge<u8>>(),
        size_of::<LongStretches<u8>>(),
        size_of::<PnnChangeRate<u8>>(),
        size_of::<MotifEntropy<u8>>(),
        size_of::<crate::feature_bank::diagnostic::DiagnosticCache<64, 8, 2, u8, i16>>(),
    ]
}

#[cfg(all(target_pointer_width = "32", not(target_arch = "avr")))]
const _: () = {
    let sizes = windowed_layouts();
    let pinned = [24, 80, 120, 104, 328, 352, 32, 3, 3, 32, 12, 744];
    let mut index = 0;
    while index < sizes.len() {
        assert!(sizes[index] == pinned[index]);
        index += 1;
    }
};

#[cfg(target_pointer_width = "64")]
const _: () = {
    let sizes = windowed_layouts();
    let pinned = [32, 80, 136, 120, 328, 376, 32, 3, 3, 32, 12, 744];
    let mut index = 0;
    while index < sizes.len() {
        assert!(sizes[index] == pinned[index]);
        index += 1;
    }
};
