# Implementation decisions

- The existing empty `Sway` workspace is the repository root; no nested `sway` directory is created.
- Step 1 precedes the Cargo scaffold, so its build, Clippy and test checks use a temporary minimal crate at `/private/tmp/sway-toolchain-check`.
- Toolchain verified: stable Rust 1.96.0; Clippy and rustfmt are installed. The package declares the verified Rust 1.96 toolchain as its minimum (the spec permits 1.80 or newer); older toolchains are not tested.
- Dependency ranges follow Step 2, with reproducible versions in Cargo.lock: logos 0.15.1, ariadne 0.5.1, thiserror 2.0.20, serde_json 1.0.151, clap 4.6.7, serde 1.0.229, insta 1.48.0. No replacement for a requested version range was necessary. `tempfile` is an indirect insta dependency only; tests use std temporary paths.
- `.gitignore` excludes build products and pending snapshot files; Cargo.lock is committed for this executable.
- Parser diagnostics describe tokens using their Debug names. End-of-file spans are empty spans at the source length. Parentheses extend the enclosed expression span; there is no separate grouping AST node.
- Missing thresholds at EOF report P002; present non-Float thresholds report P003. Negative thresholds are non-Float syntax (unary minus), hence P003; zero/out-of-range Float thresholds are checked as E002.
- Empty answer lists yield an empty uniform distribution. Duplicate JSON keys follow serde_json's last-value behavior. Script structure must match predicate → subject → answer → number; probabilities are otherwise neither validated nor normalized.
- `Interpreter::with_source(&str)` precomputes byte offsets of line starts, preserving the specified `new`, `with_trace`, and `run` signatures. CLI callers always supply source; library callers omitting it get trace line 1.
- Trace records are written and flushed after selection, before executing the selected body, so a failing body still leaves its decision recorded. Trace/stdout write or flush failures use IO01. Output is flushed even when execution fails; an earlier runtime error takes precedence over a secondary flush failure.
- R004 also covers integer unary negation and MIN / -1 or MIN % -1 overflow, preventing Rust panics. Float operations otherwise use Rust/IEEE arithmetic, including overflow to infinity. Numeric comparisons promote mixed Int/Float operands; same-type strings and Bools support equality/inequality, while ordering is numeric only.
- `let` evaluates its initializer before replacing a current-scope binding. Single-statement arm bodies and synthetic else-if bodies receive block scopes, consistent with their Vec AST representation. Interpreter globals persist across multiple `run` calls.
- The specified positive i64 token parser rejects 9223372036854775808 before unary negation; construct i64::MIN as `-9223372036854775807 - 1` when needed.
