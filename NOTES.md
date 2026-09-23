# Implementation decisions

- The existing empty `Sway` workspace is the repository root; no nested `sway` directory is created.
- Step 1 precedes the Cargo scaffold, so its build, Clippy and test checks use a temporary minimal crate at `/private/tmp/sway-toolchain-check`.
- Toolchain verified: stable Rust 1.96.0; Clippy and rustfmt are installed. The package declares Rust 1.80 as its minimum.
