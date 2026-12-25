//! Calibrated ADC channels: statistics in volts on fixed-point samples.
//!
//! A 12-bit ADC reads a battery cell through a 2:1 divider. The application applies its gain and
//! offset calibration in fixed point, so every sample is a voltage in `U8F24` (`FixedU32<U24>`,
//! about 0.06 µV per raw bit, 0 V to 256 V). A cell voltage is never negative, so the unsigned
//! word spends no bit on a sign. From there:
//!
//! - **cell voltage** during a discharge with periodic load-step sags. The undervoltage threshold
//!   is written as 3.300 V and the histogram as 0.1 V bands from 3.0 V to 4.2 V, with explicit
//!   counts below and above them. The minimum and maximum come back in volts.
//! - **reference channel noise.** A nominally 2.500 V reference read through the same chain; the
//!   population standard deviation is its noise in volts.

use const_fixed::types::U8F24;
use krabilorean::Error;
use krabilorean::fixed_point;
use krabilorean::histogram::HistogramBounds;
use krabilorean::online::{Extrema, LinearHistogram, RunningMoments, ThresholdCrossings};
use krabilorean::policy::Checked;

type Volts = U8F24;

/// Volts per ADC count: a 3.3 V reference over 4096 counts, times the 2:1 divider.
const GAIN: Volts = Volts::lit("0.00161132812");
/// Calibrated offset of the front end, subtracted from every reading.
const OFFSET: Volts = Volts::lit("0.012");

/// Applies the channel calibration to one raw 12-bit reading. The gain times the count is at most
/// 4095 * 0.0016 = 6.6 V, well inside `U8F24`; a reading below the offset has no voltage in an
/// unsigned word and is an error, not a clamp.
fn calibrate(counts: u16) -> Result<Volts, Error> {
    GAIN.checked_mul_int(u32::from(counts))
        .and_then(|volts| volts.checked_sub(OFFSET))
        .ok_or(Error::Overflow)
}

/// Deterministic ±3-count noise.
fn noise(seed: &mut u32) -> i32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*seed >> 29) as i32 - 3
}

/// Raw counts of a cell discharging from 4.15 V to 3.25 V, with a 0.25 V sag for 10 samples
/// every 200 samples.
fn cell_counts() -> impl Iterator<Item = u16> {
    let mut seed = 7;
    (0..1000).map(move |t| {
        let volts = 4.15 - 0.9 * f64::from(t) / 1000.0 - if t % 200 < 10 { 0.25 } else { 0.0 };
        let counts = ((volts + 0.012) / 0.001_611_328_12).round() as i32 + noise(&mut seed);
        counts as u16
    })
}

/// Raw counts of the 2.500 V reference.
fn reference_counts() -> impl Iterator<Item = u16> {
    let mut seed = 11;
    let nominal = ((2.5 + 0.012) / 0.001_611_328_12_f64).round() as i32;
    (0..500).map(move |_| (nominal + noise(&mut seed)) as u16)
}

#[derive(Debug)]
struct Report {
    minimum: Volts,
    maximum: Volts,
    undervoltage_entries: u32,
    bands: Vec<(Volts, Volts, u32)>,
    below: u32,
    above: u32,
    reference_mean: Volts,
    reference_noise: U8F24,
}

fn run() -> Result<Report, Error> {
    let missing = Error::EmptyInput;
    let mut extrema = Extrema::<Checked, u32, Volts>::new();
    let mut undervoltage = ThresholdCrossings::<Checked, u32, Volts>::new(Volts::lit("3.300"));
    let bounds =
        HistogramBounds::<Volts>::new(Volts::lit("3.0"), Volts::lit("4.2") - Volts::DELTA)?;
    let mut bands = LinearHistogram::<12, Checked, u32, Volts>::new(bounds);
    for counts in cell_counts() {
        let volts = calibrate(counts)?;
        extrema.update(volts)?;
        undervoltage.update(volts)?;
        bands.update(volts)?;
    }

    let mut reference = RunningMoments::<Checked, u32, Volts>::new();
    for counts in reference_counts() {
        reference.update(calibrate(counts)?)?;
    }

    let extrema = extrema.snapshot().ok_or(missing)?;
    let snapshot = bands.snapshot();
    let mut band_counts = Vec::new();
    for (band, &count) in snapshot.counts.iter().enumerate() {
        let bounds = snapshot.bin_bounds(band).ok_or(missing)?;
        band_counts.push((bounds.lower(), bounds.upper(), count));
    }
    let reference = reference.snapshot().ok_or(missing)?;
    Ok(Report {
        minimum: extrema.minimum,
        maximum: extrema.maximum,
        undervoltage_entries: undervoltage.snapshot().ok_or(missing)?.falling,
        bands: band_counts,
        below: snapshot.below,
        above: snapshot.above,
        reference_mean: fixed_point::mean_nearest(reference.mean().ok_or(missing)?)?,
        reference_noise: fixed_point::standard_deviation_floor::<Volts, _>(
            reference.population_variance().ok_or(missing)?,
        )?,
    })
}

fn main() {
    let report = match run() {
        Ok(report) => report,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    };
    println!("cell voltage, U8F24 volts:");
    println!("  range: {:.4} ..= {:.4} V", report.minimum, report.maximum);
    println!(
        "  dropped below 3.300 V: {} time(s)",
        report.undervoltage_entries
    );
    println!(
        "  0.1 V bands ({} below 3.0 V, {} at or above 4.2 V):",
        report.below, report.above
    );
    for (lower, upper, count) in &report.bands {
        println!("    {lower:.1} ..= {upper:.6} V: {count}");
    }
    println!("reference channel:");
    println!("  mean:  {:.6} V", report.reference_mean);
    println!("  noise: {:.6} V RMS", report.reference_noise);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adc_statistics_come_back_in_volts() {
        let report = run().expect("run");
        // The highest reading is about 4.15 V, just after the first sag. The lowest is the
        // sag at t = 800: 4.15 - 0.72 - 0.25 = 3.18 V, give or take the noise.
        assert!((report.maximum.to_num::<f64>() - 4.15).abs() < 0.02);
        assert!((report.minimum.to_num::<f64>() - 3.18).abs() < 0.02);
        assert_eq!(report.undervoltage_entries, 5);
        assert_eq!(
            report.bands.iter().map(|band| band.2).sum::<u32>() + report.below + report.above,
            1000
        );
        assert_eq!(report.bands[3].0, Volts::lit("3.3"));
        // Uniform noise over -3..=4 counts has a standard deviation of about 2.3 counts.
        let lsb = 0.001_611_328_12;
        assert!((report.reference_mean.to_num::<f64>() - 2.5).abs() < 2.0 * lsb);
        let noise_counts = report.reference_noise.to_num::<f64>() / lsb;
        assert!((1.5..3.0).contains(&noise_counts), "{noise_counts}");
    }
}
