//! Multi-channel feature-bank building blocks and reusable distribution policies.

/// Typed multi-channel coordinator for path-dependent adaptive online profiles.
pub mod adaptive;
/// Features derived conservatively from ordered distribution buckets.
pub mod derived;
/// Incremental distributions shared across cumulative, interval, and rolling histories.
pub mod distribution;
/// Complete-domain bounded rank sketch with exact eviction support.
pub mod quantile;
