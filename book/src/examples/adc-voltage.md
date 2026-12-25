# Calibrated ADC Voltage (Fixed-Point)

Run locally:

```sh
cargo run -p krabilorean --example fixed_adc_cell_voltage
```

- Passes `const_fixed::types::U8F24` directly as the sample word `S`.
- Uses `Volts::lit("4.2") - Volts::DELTA` for exact inclusive 0.1 V histogram bands.
- Converts `RunningMoments` outputs back into volts via `fixed_point::mean_nearest` and `fixed_point::standard_deviation_floor`.

```rust,ignore
type Volts = U8F24;

let mut extrema = Extrema::<Checked, u32, Volts>::new();
let mut undervoltage = ThresholdCrossings::<Checked, u32, Volts>::new(Volts::lit("3.300"));
let bounds = HistogramBounds::<Volts>::new(Volts::lit("3.0"), Volts::lit("4.2") - Volts::DELTA)?;
let mut bands = LinearHistogram::<12, Checked, u32, Volts>::new(bounds);

for counts in cell_counts() {
    let volts = calibrate(counts)?;
    extrema.update(volts)?;
    undervoltage.update(volts)?;
    bands.update(volts)?;
}
```

[Full source (`fixed_adc_cell_voltage.rs`)](https://github.com/kaidokert/krabilorean-rs/blob/main/krabilorean/examples/fixed_adc_cell_voltage.rs)
