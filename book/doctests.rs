//! Compiles and runs the Rust code blocks in the mdBook pages via `cargo test --doc`.

#[cfg(doctest)]
mod book_doctests {
    #[doc = include_str!("src/introduction.md")]
    mod introduction {}

    #[doc = include_str!("src/guide/sample-types.md")]
    mod sample_types {}

    #[doc = include_str!("src/guide/online-and-merging.md")]
    mod online_and_merging {}
}
