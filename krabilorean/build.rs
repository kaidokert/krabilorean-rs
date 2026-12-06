//! Sets `krabilorean_narrow_multiply` on targets without a 32x32->64 multiply instruction.

use std::env;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(krabilorean_narrow_multiply)");
    println!("cargo::rerun-if-changed=build.rs");
    let target = env::var("TARGET").unwrap_or_default();
    if ["avr", "thumbv6m-", "thumbv8m.base-"]
        .iter()
        .any(|prefix| target.starts_with(prefix))
    {
        println!("cargo::rustc-cfg=krabilorean_narrow_multiply");
    }
}
