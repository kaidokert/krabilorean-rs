//! Reference arithmetic restated independently of the library.

/// `numerator / denominator` in Q30, truncated toward zero. `denominator` must be positive.
pub fn q30(numerator: i128, denominator: i128) -> i32 {
    assert!(denominator > 0, "Q30 needs a positive denominator");
    let scaled = numerator
        .checked_mul(1 << 30)
        .expect("numerator * 2^30 fits i128");
    i32::try_from(scaled / denominator).expect("the quotient fits i32")
}

/// The power-of-two histogram cell of an `i16` sample, found by a doubling search: 16 holds zero,
/// cells below it negative magnitudes and cells above it positive ones, one per octave.
pub fn power_bucket(value: i16) -> usize {
    if value == 0 {
        return 16;
    }
    let magnitude = i32::from(value).unsigned_abs();
    let mut exponent = 0usize;
    let mut boundary = 2u32;
    while magnitude >= boundary {
        exponent += 1;
        boundary *= 2;
    }
    if value < 0 {
        15 - exponent
    } else {
        17 + exponent
    }
}

/// The linear histogram bin `floor((x - lower) * bins / (upper - lower + 1))` of an in-range `x`.
pub fn linear_bin(x: i128, lower: i128, upper: i128, bins: usize) -> usize {
    assert!(bins > 0, "a histogram has at least one bin");
    assert!((lower..=upper).contains(&x), "x is within the bounds");
    usize::try_from((x - lower) * bins as i128 / (upper - lower + 1)).expect("a bin index")
}
