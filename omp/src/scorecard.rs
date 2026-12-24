//! Public Open V&V Accuracy Scorecard for OpenMultiPhysics (re-exported from `omp_core::scorecard`).

pub use omp_core::scorecard::*;

/// Runs the Open V&V Accuracy Scorecard after ensuring runtime hooks (demo registry, render, USD) are registered.
pub fn run_scorecard(opts: &ScorecardOptions, on_done: impl FnMut(&BenchmarkOutcome)) -> ScorecardReport {
    crate::init_runtime();
    omp_core::scorecard::run_scorecard(opts, on_done)
}
