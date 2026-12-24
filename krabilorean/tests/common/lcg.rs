//! Linear congruential steps for deterministic test inputs. Each returns the next state; callers
//! take the bits they need, preferring the high ones, since an LCG's low bits have short periods.

/// 32-bit linear congruential step.
pub const fn lcg32(state: u32) -> u32 {
    state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
}

/// 64-bit linear congruential step.
pub const fn lcg64(state: u64) -> u64 {
    state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407)
}
