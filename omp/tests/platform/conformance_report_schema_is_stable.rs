//! The conformance result file (`omp-conformance-v1`) keeps its keys: `dev.py conformance --compare` and people who send
//! a file around read it, so a key may be added but never renamed or removed. Pins the top-level keys, the keys of the
//! section items, the three outcome words, the exit codes and the parser of the GPU self-test output, and checks that a
//! run whose budget is spent starts no section and says so in `not_run`.

use omp::conformance::{
    EXIT_DONE, EXIT_NOT_MET, Options, Outcome, Profile, machine_slug, parse_selftest, run, slugify,
};
use serde_json::Value;
use std::collections::BTreeSet;
use std::time::Duration;

fn keys(v: &Value) -> BTreeSet<String> {
    v.as_object().map(|m| m.keys().cloned().collect()).unwrap_or_default()
}

fn want(list: &[&str]) -> BTreeSet<String> {
    list.iter().map(|s| s.to_string()).collect()
}

#[test]
fn conformance_report_schema_is_stable() {
    let report = run(&Options::new(Profile::Quick), &mut |_| {});
    let v = serde_json::to_value(&report).unwrap();
    assert_eq!(v["schema"], "omp-conformance-v1");
    assert_eq!(v["schema_version"], 1);
    assert_eq!(
        keys(&v),
        want(&[
            "capabilities",
            "disclaimer",
            "expected_values",
            "gpu_selftest",
            "not_run",
            "run",
            "schema",
            "schema_version",
            "scorecard",
            "summary",
            "timing"
        ]),
        "top-level keys changed"
    );
    assert_eq!(
        keys(&v["run"]),
        want(&["budget_s", "finished_utc", "id", "note", "options", "profile", "started_utc", "wall_s"]),
        "keys of run changed"
    );
    assert_eq!(
        keys(&v["summary"]),
        want(&["does_not_meet", "meets", "outcome", "sections", "skipped"]),
        "keys of summary changed"
    );
    assert_eq!(v["capabilities"]["schema"], "omp-capabilities-v1");
    assert!(v["capabilities"]["generated"]["exe"].is_null(), "the capabilities report is redacted");
    assert!(v["disclaimer"].as_str().is_some_and(|d| d.contains("Professional Engineer")));

    // the quick profile runs the scorecard and nothing else; the other sections are listed as not run
    let items = v["scorecard"]["items"].as_array().expect("scorecard items");
    assert!(!items.is_empty(), "the quick profile runs the scorecard");
    for it in items {
        assert_eq!(
            keys(it),
            want(&[
                "detail",
                "domain",
                "id",
                "measured",
                "outcome",
                "quantity",
                "reference",
                "rel_error_pct",
                "tol_pct",
                "unit",
                "wall_s"
            ]),
            "keys of a scorecard item changed"
        );
    }
    let not_run: BTreeSet<String> =
        v["not_run"].as_array().unwrap().iter().filter_map(|n| n["section"].as_str().map(str::to_string)).collect();
    assert_eq!(not_run, want(&["expected_values", "gpu_selftest", "timing"]));
    assert!(v["gpu_selftest"].is_null() && v["timing"].is_null() && v["expected_values"].is_null());

    // outcomes use the three words and the summary adds up
    let words: BTreeSet<&str> = ["meets criterion", "does not meet criterion", "skipped"].into();
    for it in items {
        let w = it["outcome"].as_str().unwrap();
        assert!(words.contains(w), "unknown outcome word '{w}'");
    }
    let total = v["summary"]["meets"].as_u64().unwrap()
        + v["summary"]["does_not_meet"].as_u64().unwrap()
        + v["summary"]["skipped"].as_u64().unwrap();
    assert_eq!(total as usize, items.len(), "summary counts every item once");
    let text = serde_json::to_string(&v).unwrap();
    assert!(!text.contains("\"PASS\"") && !text.contains("\"FAIL\""), "no pass / fail verdict words in the file");

    // the file reads back into the same value
    let back: omp::conformance::Report = serde_json::from_value(v.clone()).unwrap();
    assert_eq!(serde_json::to_value(&back).unwrap(), v);

    let expect_code = if report.summary.outcome == Outcome::DoesNotMeet { EXIT_NOT_MET } else { EXIT_DONE };
    assert_eq!(report.exit_code(), expect_code);
}

#[test]
fn conformance_run_with_a_spent_budget_starts_no_section() {
    let mut opts = Options::new(Profile::Package);
    opts.budget = Duration::ZERO;
    let report = run(&opts, &mut |_| {});
    assert!(report.scorecard.is_none() && report.gpu_selftest.is_none());
    assert!(report.timing.is_none() && report.expected_values.is_none());
    let sections: BTreeSet<String> = report.not_run.iter().map(|n| n.section.clone()).collect();
    assert_eq!(sections, want(&["expected_values", "gpu_selftest", "scorecard", "timing"]));
    assert!(report.not_run.iter().any(|n| n.section == "scorecard" && n.why == "budget"));
    // nothing was evaluated, so the run claims nothing and exits 0
    assert_eq!(report.summary.outcome, Outcome::Skipped);
    assert_eq!(report.exit_code(), EXIT_DONE);
}

#[test]
fn gpu_selftest_output_is_parsed_per_part() {
    let text = "\
=== omp-gpu --selftest [1/3: lbm] ===
omp-lbm v0.7.1 --selftest: runtimes=[wgpu], devices=1
  [PASS] selftest_copy_add<f32>: n=4096, max_err=0.000e0, time=149.82 ms
  [PASS] selftest_copy_add<f16> (FP16S scale=32768): n=4096, max_err=1.358e-6, time=11.30 ms
  [SKIP] selftest_atomic_f32_add: SHADER_FLOAT32_ATOMIC unsupported
omp-gpu --selftest [lbm] OK
=== omp-gpu --selftest [2/3: mpm] ===
  [FAIL] mpm_dam_break: angle off
omp-gpu --selftest [mpm] FAILED: angle off
=== omp-gpu --selftest [3/3: vbd] ===
  [PASS] CPU cloth drape: sag=0.1192 m
";
    let parts = parse_selftest(text);
    assert_eq!(parts.len(), 3);
    assert_eq!((parts[0].part.as_str(), parts[0].outcome), ("lbm", Outcome::Meets));
    assert_eq!(parts[0].checks.len(), 3);
    assert_eq!(parts[0].checks[0].max_err, Some(0.0));
    assert_eq!(parts[0].checks[1].max_err, Some(1.358e-6));
    assert_eq!(parts[0].checks[2].outcome, Outcome::Skipped);
    assert_eq!(parts[1].outcome, Outcome::DoesNotMeet);
    // no closing line: the helper stopped before it finished
    assert_eq!(parts[2].outcome, Outcome::DoesNotMeet);
}

#[test]
fn machine_slug_names_the_stack_not_the_host() {
    assert_eq!(slugify("Apple M4 Max"), "apple-m4-max");
    assert_eq!(slugify("  AMD Ryzen(TM) 9  "), "amd-ryzen-tm-9");
    let caps = omp::capabilities::probe_cached();
    let slug = machine_slug(caps);
    assert!(slug.starts_with(&slugify(&caps.host.os)), "slug {slug}");
    assert!(slug.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'));
}
