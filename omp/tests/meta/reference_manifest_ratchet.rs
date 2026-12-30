//! Anti-tampering manifest ratchet: pins every reference target value, tolerance ceiling,
//! cross-solver dataset digest, and test assertion count across the repository in
//! `omp/tests/meta/reference_manifest.json`, plus self-tests proving every tampering vector is caught.

use crate::manifest::{
    PinnedCheck, PinnedExpected, PinnedScorecard, PinnedTestFile, ReferenceManifest, compute_current_manifest,
    diff_manifests, manifest_path, sha256_hex, summarize_test_source,
};
use std::collections::BTreeMap;
use std::fs;

#[test]
fn reference_manifest_matches_current_tree() {
    let path = manifest_path();
    let raw = fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "missing {}: {e}\nGenerate it with:\n  OMP_UPDATE_REFERENCE_MANIFEST=1 cargo test --release -p omp --test meta -- regenerate_reference_manifest --ignored --nocapture",
            path.display()
        )
    });
    let pinned: ReferenceManifest =
        serde_json::from_str(&raw).unwrap_or_else(|e| panic!("invalid JSON in {}: {e}", path.display()));
    let current = compute_current_manifest();
    let issues = diff_manifests(&pinned, &current);
    assert!(
        issues.is_empty(),
        "reference manifest detected {} potential assertion tampering / drift issue(s):\n{}\n\n\
         If a new test was added or a reference was legitimately corrected after verifying against \
         literature, regenerate and review the diff of `omp/tests/meta/reference_manifest.json` with:\n  \
         OMP_UPDATE_REFERENCE_MANIFEST=1 cargo test --release -p omp --test meta -- regenerate_reference_manifest --ignored --nocapture",
        issues.len(),
        issues.iter().take(40).cloned().collect::<Vec<_>>().join("\n"),
    );
}

fn sample_manifest() -> ReferenceManifest {
    let mut expected_entries = BTreeMap::new();
    expected_entries.insert(
        "thermal[0]|Slab|hot temperature mean|Final|Channel".into(),
        PinnedExpected { value: 400.0, tol_kind: "rel".into(), tol: 1e-4 },
    );
    let mut scorecard_benchmarks = BTreeMap::new();
    scorecard_benchmarks.insert(
        "thermal_1d_conduction".into(),
        PinnedScorecard { tol_pct: 1e-4, formula_sha256: sha256_hex(b"T_hot|K|T_0 + q L / k") },
    );
    let mut cross_solver_datasets = BTreeMap::new();
    cross_solver_datasets.insert("simscale_thermal".into(), sha256_hex(b"{\"ref\": 400.0}"));
    let mut integration_tests = BTreeMap::new();
    integration_tests.insert(
        "thermal/conduction_1d.rs".into(),
        PinnedTestFile {
            test_fns: 2,
            assertions: 4,
            checks: vec![
                PinnedCheck { helper: "assert_rel_close".into(), expected: Some(400.0), tol: Some(1e-4) },
                PinnedCheck { helper: "close".into(), expected: Some(350.0), tol: Some(1e-3) },
            ],
        },
    );
    ReferenceManifest {
        version: crate::manifest::MANIFEST_VERSION,
        expected_entries,
        scorecard_benchmarks,
        cross_solver_datasets,
        integration_tests,
    }
}

#[test]
fn tamper_self_test_catches_widened_tolerance_and_nudged_reference() {
    let pinned = sample_manifest();

    // 1. Widening a tolerance in a test file must fail.
    let mut widened = pinned.clone();
    widened.integration_tests.get_mut("thermal/conduction_1d.rs").unwrap().checks[0].tol = Some(1e-2);
    let errs = diff_manifests(&pinned, &widened);
    assert!(errs.iter().any(|e| e.contains("tolerance WIDENED")), "expected widened-tol failure, got {errs:?}");

    // 2. Tightening a tolerance strictly downward is allowed without false failure.
    let mut tightened = pinned.clone();
    tightened.integration_tests.get_mut("thermal/conduction_1d.rs").unwrap().checks[0].tol = Some(1e-5);
    assert!(diff_manifests(&pinned, &tightened).is_empty(), "tightening a tolerance must be allowed");

    // 3. Nudging an expected reference literal must fail.
    let mut nudged = pinned.clone();
    nudged.integration_tests.get_mut("thermal/conduction_1d.rs").unwrap().checks[0].expected = Some(396.5);
    let errs = diff_manifests(&pinned, &nudged);
    assert!(errs.iter().any(|e| e.contains("expected reference CHANGED")), "expected ref-change failure, got {errs:?}");

    // 4. Deleting an assertion or dropping a #[test] function must fail.
    let mut dropped = pinned.clone();
    dropped.integration_tests.get_mut("thermal/conduction_1d.rs").unwrap().assertions = 3;
    dropped.integration_tests.get_mut("thermal/conduction_1d.rs").unwrap().test_fns = 1;
    let errs = diff_manifests(&pinned, &dropped);
    assert!(errs.iter().any(|e| e.contains("assertion count DROPPED")), "got {errs:?}");
    assert!(errs.iter().any(|e| e.contains("#[test] function count DROPPED")), "got {errs:?}");
}

#[test]
fn tamper_self_test_catches_expected_scorecard_and_cross_solver_edits() {
    let pinned = sample_manifest();

    // 1. Mutating an Expected entry's value or widening its tolerance must fail.
    let mut bad_exp = pinned.clone();
    bad_exp.expected_entries.get_mut("thermal[0]|Slab|hot temperature mean|Final|Channel").unwrap().value = 398.0;
    assert!(diff_manifests(&pinned, &bad_exp).iter().any(|e| e.contains("reference value CHANGED")));

    let mut loose_exp = pinned.clone();
    loose_exp.expected_entries.get_mut("thermal[0]|Slab|hot temperature mean|Final|Channel").unwrap().tol = 5e-2;
    assert!(diff_manifests(&pinned, &loose_exp).iter().any(|e| e.contains("tolerance WIDENED")));

    // 2. Widening a scorecard benchmark's tol_pct must fail.
    let mut bad_sc = pinned.clone();
    bad_sc.scorecard_benchmarks.get_mut("thermal_1d_conduction").unwrap().tol_pct = 0.5;
    assert!(diff_manifests(&pinned, &bad_sc).iter().any(|e| e.contains("scorecard benchmark")));

    // 3. Altering published numbers in a cross-solver JSON dataset must fail.
    let mut bad_cs = pinned.clone();
    bad_cs.cross_solver_datasets.insert("simscale_thermal".into(), sha256_hex(b"{\"ref\": 395.0}"));
    assert!(diff_manifests(&pinned, &bad_cs).iter().any(|e| e.contains("cross-solver reference dataset MODIFIED")));
}

#[test]
fn tamper_self_test_extracts_multiline_and_negative_literals() {
    let src = r#"
        //! Reference: Fourier conduction T_hot = 400 K.
        #[test]
        fn check_slab() {
            // close(got, 999.0, 0.9, "commented out")
            assert_rel_close(
                last(&r, "Slab", "T"),
                400.0_f64,
                1e-4,
                "Fourier T_hot",
            );
            close(q_left, -2_000.0, 1.0e-3, "inflow");
            assert!(ok);
        }
    "#;
    let summary = summarize_test_source(src);
    assert_eq!(summary.test_fns, 1);
    assert_eq!(summary.assertions, 3);
    assert_eq!(summary.checks.len(), 2);
    assert_eq!(summary.checks[0].helper, "assert_rel_close");
    assert_eq!(summary.checks[0].expected, Some(400.0));
    assert_eq!(summary.checks[0].tol, Some(1e-4));
    assert_eq!(summary.checks[1].helper, "close");
    assert_eq!(summary.checks[1].expected, Some(-2000.0));
    assert_eq!(summary.checks[1].tol, Some(1e-3));
}
