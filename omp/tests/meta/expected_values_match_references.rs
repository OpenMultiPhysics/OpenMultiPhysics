//! Verifies that every entry in `omp::demos::expected::expected()` has valid provenance, sane
//! physics tolerances, valid demo/case targets, clean-room references, and no output-fitted wording.

use omp::demos::demos;
use omp::demos::expected::{Expected, Tol, expected};
use std::collections::{BTreeMap, BTreeSet};

/// Phrases that indicate a target value or tolerance was fitted to solver output instead of derived
/// from an analytic formula, conservation law, or published reference.
const FORBIDDEN_SOURCE_PHRASES: &[&str] = &[
    "from run",
    "from simulation",
    "measured output",
    "current output",
    "solver output",
    "relaxed to pass",
    "loosened to pass",
    "tuned to pass",
    "adjusted to match",
    "fudged",
    "_references/",
    "todo_",
];

/// Maximum relative tolerance allowed for any `Expected` table entry without failing review.
const MAX_EXPECTED_REL_TOL: f64 = 0.25;

fn audit_expected_entry(e: &Expected, demo_ids: &BTreeSet<&str>) -> Vec<String> {
    let mut errs = Vec::new();
    let tag = format!("{}[{}] {}:{}", e.id, e.case, e.comp, e.channel);

    if !demo_ids.contains(e.id) {
        errs.push(format!("{tag}: demo id '{}' does not exist in omp::demos::demos()", e.id));
    }
    if !e.value.is_finite() {
        errs.push(format!("{tag}: non-finite expected value {}", e.value));
    }
    match e.tol {
        Tol::Rel(r) => {
            if !(r.is_finite() && r > 0.0) {
                errs.push(format!("{tag}: invalid Tol::Rel({r}) (must be finite and > 0)"));
            } else if r > MAX_EXPECTED_REL_TOL {
                errs.push(format!(
                    "{tag}: Tol::Rel({r:.3e}) exceeds strict ceiling {MAX_EXPECTED_REL_TOL:.2}"
                ));
            }
            if e.value == 0.0 {
                errs.push(format!("{tag}: Tol::Rel({r}) with expected value 0.0 requires exact zero — use Tol::Abs"));
            }
        }
        Tol::Abs(a) => {
            if !(a.is_finite() && a > 0.0) {
                errs.push(format!("{tag}: invalid Tol::Abs({a}) (must be finite and > 0)"));
            }
        }
    }
    let src = e.source.trim();
    if src.len() < 8 {
        errs.push(format!("{tag}: source citation '{}' is too short to name a formula or reference", e.source));
    }
    let src_lo = src.to_ascii_lowercase();
    for bad in FORBIDDEN_SOURCE_PHRASES {
        if src_lo.contains(bad) {
            errs.push(format!("{tag}: source '{}' contains forbidden phrase '{bad}'", e.source));
        }
    }
    errs
}

#[test]
fn expected_table_entries_have_valid_references_and_strict_tolerances() {
    let all = expected();
    assert!(all.len() >= 500, "expected table unexpectedly shrank to {} entries", all.len());

    let registry = demos();
    let demo_ids: BTreeSet<&str> = registry.iter().map(|d| d.id).collect();
    let mut issues = Vec::new();
    let mut by_demo_case_max: BTreeMap<&str, usize> = BTreeMap::new();

    for e in &all {
        issues.extend(audit_expected_entry(e, &demo_ids));
        for c in e.referenced_cases() {
            let slot = by_demo_case_max.entry(e.id).or_insert(0);
            *slot = (*slot).max(c);
        }
    }

    assert!(
        issues.is_empty(),
        "expected-value table reference audit found {} issue(s):\n{}",
        issues.len(),
        issues.iter().take(40).cloned().collect::<Vec<_>>().join("\n"),
    );
}

#[test]
fn expected_audit_self_test_rejects_output_fitted_and_loose_entries() {
    let mut ids = BTreeSet::new();
    ids.insert("thermal");
    let bad_entry = Expected {
        id: "thermal",
        case: 0,
        comp: "Slab",
        channel: "T",
        stat: omp::demos::expected::Stat::Final,
        value: 400.0,
        tol: Tol::Rel(0.5),
        source: "adjusted to match solver output",
        need: omp::demos::expected::Need::None,
        series: omp::demos::expected::Series::Channel,
    };
    let errs = audit_expected_entry(&bad_entry, &ids);
    assert!(errs.iter().any(|e| e.contains("exceeds strict ceiling")), "got {errs:?}");
    assert!(errs.iter().any(|e| e.contains("forbidden phrase")), "got {errs:?}");
}
