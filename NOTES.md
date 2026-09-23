# Implementation decisions

- The existing empty `Sway` workspace is the repository root; no nested `sway` directory is created.
- Step 1 precedes the Cargo scaffold, so its build, Clippy and test checks use a temporary minimal crate at `/private/tmp/sway-toolchain-check`.
- Toolchain verified: stable Rust 1.96.0; Clippy and rustfmt are installed. The package declares the verified Rust 1.96 toolchain as its minimum (the spec permits 1.80 or newer); older toolchains are not tested.
- Dependency ranges follow Step 2, with reproducible versions in Cargo.lock: logos 0.15.1, ariadne 0.5.1, thiserror 2.0.20, serde_json 1.0.151, clap 4.6.7, serde 1.0.229, insta 1.48.0. No replacement for a requested version range was necessary. `tempfile` is an indirect insta dependency only; tests use std temporary paths.
- `.gitignore` excludes build products and pending snapshot files; Cargo.lock is committed for this executable.
- Parser diagnostics describe tokens using their Debug names. End-of-file spans are empty spans at the source length. Parentheses extend the enclosed expression span; there is no separate grouping AST node.
- Missing thresholds at EOF report P002; present non-Float thresholds report P003. Negative thresholds are non-Float syntax (unary minus), hence P003; zero/out-of-range Float thresholds are checked as E002.
- Empty answer lists yield an empty uniform distribution. Duplicate JSON keys follow serde_json's last-value behavior. Script structure must match predicate → subject → answer → number; probabilities are otherwise neither validated nor normalized.
