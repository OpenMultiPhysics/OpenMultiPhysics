//! The `omp-cli` executable end to end, on its success paths: `list` with filters, `check` on a good and on a broken model,
//! `run --save`, `show`, `export` to CSV and JSON, and `diff` with and without `--fail-on-regression`.
//!
//! Physics reference: the example `el_rc_step` is a 5 V step on R = 1 kOhm in series with C = 1 uF, so
//! v_C(t) = 5 V (1 - exp(-t / RC)). After 5 ms the capacitor voltage is 5 (1 - e^-5) = 4.9663 V; with R doubled
//! (written into a model file and run through the binary) tau = 2 ms and v_C(5 ms) = 5 (1 - e^-2.5) = 4.5896 V.
//! The run is a linear circuit with 500 fixed steps of 10 us, so the printed value (5 significant digits) matches
//! the closed form well inside 2e-3 relative; the tolerance leaves room for the integrator's step error only.
//!
//! The values come from the text a script or an agent would read (`run` output, the CSV file, the diff report),
//! not from the library, so the test fails when the command line and the engine disagree.

use crate::cli_support::*;

fn v_c(t: f64, tau: f64) -> f64 {
    5.0 * (1.0 - (-t / tau).exp())
}

/// Number of lines of `omp-cli list` output that describe an example (they start with the example index).
fn listed(out: &Out) -> usize {
    out.stdout
        .lines()
        .filter(|l| l.trim_start().chars().next().is_some_and(|c| c.is_ascii_digit()) && l.contains('['))
        .count()
}

#[test]
fn list_check_run_show_export_and_diff_work_end_to_end() {
    let dir = scratch("cli-binary");
    let d = dir.as_path();

    // list: filters narrow the table; an example appears under its dimension, physics and complexity
    let all = cli(d, &["list"]);
    all.succeeds(&["el_rc_step"]);
    let zero_d = cli(d, &["list", "--dim", "0D"]);
    zero_d.succeeds(&["el_rc_step"]);
    assert!(listed(&zero_d) < listed(&all) && listed(&zero_d) > 0, "{} of {}", listed(&zero_d), listed(&all));
    cli(d, &["list", "electrical", "--complexity", "simple", "--dim", "0D"]).succeeds(&["el_rc_step"]);
    let not_3d = cli(d, &["list", "electrical", "--dim", "3D"]);
    not_3d.succeeds(&[]);
    assert!(!not_3d.stdout.contains("el_rc_step"), "a 0D example is not listed under 3D");
    let mech = cli(d, &["list", "mechanics"]);
    mech.succeeds(&[]);
    assert!(!mech.stdout.contains("el_rc_step"), "an electrical example is not a mechanics example");

    // check: a good model has no issue (exit 0); a model without a reference node is an error (exit 2)
    cli(d, &["check", "el_rc_step"]).succeeds(&["0 issue(s)"]);
    let broken = write_json(d, "no_ground.json", &rc_model_without_ground());
    let c = cli(d, &["check", &broken]);
    assert_eq!(c.code, 2, "{}{}", c.stdout, c.stderr);
    assert!(c.stdout.contains("ERROR") && c.stdout.contains("Ground"), "{}", c.stdout);

    // run --save: the final capacitor voltage follows the closed form; the model and results are saved
    let a = path_str(d, "a.ompr");
    let run_a = cli(d, &["run", "el_rc_step", "--save", &a]);
    run_a.succeeds(&["== RC step response", "saved model with 1 result case(s) to"]);
    assert!(std::fs::metadata(&a).unwrap().len() > 0, "{a} written");
    let va = final_value(&run_a.stdout, "C1 | voltage");
    assert!((va - v_c(5e-3, 1e-3)).abs() < 2e-3 * v_c(5e-3, 1e-3), "v_C(5 ms) = {va}");

    // show: the saved file reports its case and channel count without running anything
    cli(d, &["show", &a]).succeeds(&["RC step response: 4 components, 1 result case(s)", "Case 1:", "101 samples"]);

    // export: CSV of the saved results (units in the header) and JSON of an example
    let csv = path_str(d, "a.csv");
    cli(d, &["export", &a, &csv, "--format", "csv"]).succeeds(&["exported"]);
    let text = std::fs::read_to_string(&csv).unwrap();
    let mut rows = text.lines().filter(|l| !l.starts_with('#'));
    let header: Vec<&str> = rows.next().expect("header").split(',').collect();
    assert_eq!(header[0], "time [s]");
    let col = header
        .iter()
        .position(|h| *h == "C1: voltage [V]")
        .unwrap_or_else(|| panic!("C1 voltage column in {header:?}"));
    let rows: Vec<Vec<f64>> =
        rows.filter(|l| !l.is_empty()).map(|l| l.split(',').map(|x| x.parse().unwrap()).collect()).collect();
    assert_eq!(rows.len(), 101, "t_end / out_dt + 1 samples");
    let last = rows.last().unwrap();
    assert!((last[0] - 5e-3).abs() < 1e-9, "last time {}", last[0]);
    assert!((last[col] - va).abs() < 1e-4, "CSV {} vs run output {va}", last[col]);
    let mid = rows.iter().find(|r| (r[0] - 1e-3).abs() < 1e-9).expect("a row at tau");
    assert!((mid[col] - v_c(1e-3, 1e-3)).abs() < 1e-3, "v_C(tau) = {} (closed form {})", mid[col], v_c(1e-3, 1e-3));

    let json_out = path_str(d, "model.json");
    cli(d, &["export", "el_rc_step", &json_out, "--format", "json"]).succeeds(&[]);
    let m: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json_out).unwrap()).unwrap();
    assert_eq!(m["name"], "RC step response");
    assert_eq!(m["components"].as_array().unwrap().len(), 4);
    // the format is also taken from the extension, and the exported file is a model the other commands read
    let inferred = path_str(d, "model2.json");
    cli(d, &["export", "el_rc_step", &inferred]).succeeds(&[]);
    cli(d, &["check", &inferred]).succeeds(&["0 issue(s)"]);

    // diff: a doubled resistance changes the capacitor voltage (tau = 2 ms); an identical pair has no difference
    let r2 = write_json(d, "r2k.json", &rc_model(2000.0));
    let b = path_str(d, "b.ompr");
    let run_b = cli(d, &["run", &r2, "--save", &b]);
    run_b.succeeds(&["saved model with 1 result case(s) to"]);
    let vb = final_value(&run_b.stdout, "C1 | voltage");
    assert!((vb - v_c(5e-3, 2e-3)).abs() < 2e-3 * v_c(5e-3, 2e-3), "v_C(5 ms) with 2 kOhm = {vb}");

    let same = cli(d, &["diff", &a, &a, "--fail-on-regression"]);
    same.succeeds(&["No semantic model or KPI differences found"]);

    let diff = cli(d, &["diff", &a, &b]);
    diff.succeeds(&["R1 [el_resistor]", "1000 -> 2000", "[REGRESS]", "C1 | voltage"]);
    let gated = cli(d, &["diff", &a, &b, "--fail-on-regression"]);
    gated.fails(2, &["diff failed:", "KPI regression(s) exceeded tolerance"]);
    assert!(gated.stdout.contains("[REGRESS]"), "the report is printed before the gate fails: {}", gated.stdout);
    // a relative tolerance of 1 can never be exceeded (the relative difference is taken against the larger value)
    cli(d, &["diff", &a, &b, "--kpi-tol", "1", "--fail-on-regression"]).succeeds(&["R1 [el_resistor]"]);

    let js = cli(d, &["diff", &a, &b, "--json"]);
    js.succeeds(&[]);
    let j: serde_json::Value = serde_json::from_str(&js.stdout).unwrap();
    assert_eq!(j["components"]["modified"][0]["name"], "R1");
    assert_eq!(j["components"]["modified"][0]["params"][0]["key"], "r");
    assert_eq!(j["components"]["modified"][0]["params"][0]["before"], "1000");
    assert_eq!(j["components"]["modified"][0]["params"][0]["after"], "2000");
    assert!(j["results"]["regression_count"].as_u64().unwrap() > 0, "{}", j["results"]);

    std::fs::remove_dir_all(&dir).ok();
}
