//! Meta test suite enforcing reference integrity and preventing assertion tampering across
//! OpenMultiPhysics's integration tests, unit tests, expected-value tables, cross-solver datasets,
//! and verification scorecard.
//!
//! Run in seconds with:
//! ```text
//! cargo test --release -p omp --test meta
//! ```
//!
//! What this suite guards against:
//! - Widening tolerances in integration tests, `omp-demos/src/expected/`, or `omp-core/src/scorecard.rs`.
//! - Altering pinned reference target values in assertions, expected tables, or cross-solver JSON datasets.
//! - Deleting assertions or `#[test]` functions, disabling blocks (`#[ignore]`, `#[cfg(any())]`, `if false`),
//!   or replacing checks with tautologies (`assert!(true)`, `assert_eq!(x, x)`).
//! - Introducing output-fitted references, missing literature/analytic provenance, or private-file leaks.

mod cross_solver_datasets_integrity;
mod expected_values_match_references;
mod manifest;
mod reference_manifest_ratchet;
mod scorecard_reference_formulas;
mod test_suite_anti_tampering;
