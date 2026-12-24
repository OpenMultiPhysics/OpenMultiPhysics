//! `omp-cli psycho`: the psychoacoustic metrics of one channel as text or JSON. The tests run the command as a child
//! process on the RC step example (a 5 ms transient of 101 samples; the first channel with enough samples is picked when
//! no channel is named, and its mean is removed) and pin the printed text, the JSON values and the exit codes.
//!
//! The metrics of this signal are deterministic: the text of the default run was recorded and is compared in full, so a
//! change in the wording, the number format or the choice of the channel shows up here.

use std::process::Command;

struct Out {
    code: i32,
    stdout: String,
    stderr: String,
}

fn run(args: &[&str]) -> Out {
    let o = Command::new(env!("CARGO_BIN_EXE_omp-cli")).args(args).output().expect("omp-cli runs");
    Out {
        code: o.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&o.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&o.stderr).into_owned(),
    }
}

const DEFAULT_TEXT: &str = "Psychoacoustics — V1 | voltage [V] (case 0, 20000.0 Hz, 101 samples, Free field):
  SPL:         LAeq = -146.02 dBA, LCeq = -146.02 dBC, LZeq = -146.02 dB
  Loudness:    0.00 sone (0.00 phon)
  Sharpness:   0.000 acum
  Roughness:   0.000 asper
  Fluctuation: 0.000 vacil
  Tonality:    TNR = -100.00 dB, PR = -100.00 dB (prominent=false, f = 0.0 Hz), DIN K_T = 0.00 dB, Aures = 0.000 tu
";

#[test]
fn default_run_prints_the_metrics_of_the_first_channel_and_says_that_it_ran_the_study() {
    let o = run(&["psycho", "el_rc_step"]);
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert_eq!(o.stdout, DEFAULT_TEXT);
    assert!(o.stderr.contains("no stored results in 'el_rc_step'; running study (1 case(s))..."), "{}", o.stderr);
}

#[test]
fn channel_field_and_the_extra_metrics_change_the_text() {
    let o = run(&["psycho", "el_rc_step", "--tv", "--epnl", "--field", "diffuse", "--channel", "R1"]);
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    let lines: Vec<&str> = o.stdout.lines().collect();
    assert_eq!(lines[0], "Psychoacoustics — R1 | voltage [V] (case 0, 20000.0 Hz, 101 samples, Diffuse field):");
    assert_eq!(lines[1], "  SPL:         LAeq = 78.15 dBA, LCeq = 89.39 dBC, LZeq = 95.98 dB");
    assert_eq!(lines[2], "  Loudness:    64.31 sone (100.07 phon)");
    assert_eq!(lines[3], "  Sharpness:   1.388 acum");
    assert_eq!(lines[4], "  Roughness:   0.622 asper");
    assert_eq!(lines[5], "  Fluctuation: 0.000 vacil");
    assert!(lines[6].starts_with("  Tonality:    TNR = 1.39 dB, PR = -0.03 dB (prominent=false, f = 1379.4 Hz)"), "{}", lines[6]);
    assert_eq!(lines[7], "  Time-varying loudness: N5 = 18.86 sone, N50 = 15.97 sone, N_max = 19.18 sone");
    assert_eq!(lines[8], "  EPNL:        65.37 EPNdB (PNLTM = 98.34 PNdB, D = -32.97 dB)");
    assert_eq!(lines.len(), 9, "{}", o.stdout);
}

#[test]
fn json_form_has_the_flat_keys() {
    let o = run(&["psycho", "el_rc_step", "--json", "--tv", "--epnl", "--channel", "voltage"]);
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    // the note about the study that was run is on stderr in every form
    assert!(o.stderr.contains("running study (1 case(s))"), "{}", o.stderr);
    let v: serde_json::Value = serde_json::from_str(&o.stdout).expect("JSON");
    assert_eq!(v["case"], 0);
    assert_eq!(v["channel"], "V1 | voltage [V]");
    assert_eq!(v["field"], "Free");
    assert_eq!(v["samples"], 101);
    assert_eq!(v["sample_rate_hz"], 20000.0);
    assert_eq!(v["prominent_tone"], false);
    for k in [
        "laeq_dba", "lceq_dbc", "lzeq_db_spl", "loudness_sone", "loudness_phon", "sharpness_acum", "roughness_asper",
        "fluctuation_vacil", "tnr_db", "pr_db", "tone_freq_hz", "din_kt_db", "aures_tu", "epnl_epndb",
    ] {
        assert!(v[k].is_number(), "{k} in {v}");
    }
    assert!((v["laeq_dba"].as_f64().unwrap() + 146.0206).abs() < 1e-3, "{v}");
    assert!((v["epnl_epndb"].as_f64().unwrap() + 29.968).abs() < 1e-2, "{v}");
    for k in ["n5_sone", "n50_sone", "n_max_sone"] {
        assert!(v["time_varying"][k].is_number(), "{k} in {v}");
    }
}

#[test]
fn bad_input_fails_with_the_reason_on_stderr_and_the_table_exit_code() {
    let o = run(&["psycho", "el_rc_step", "--field", "bad"]);
    assert_eq!(o.code, 1, "{}", o.stderr);
    assert!(o.stderr.contains("error: unknown field 'bad'; use free or diffuse"), "{}", o.stderr);

    let o = run(&["psycho", "el_rc_step", "--channel", "nonexistent"]);
    assert_eq!(o.code, 1, "{}", o.stderr);
    assert!(o.stderr.contains("error: no matching acoustic channel (available: V1 | voltage [V]"), "{}", o.stderr);

    // a case outside the model is refused before the study runs
    let o = run(&["psycho", "el_rc_step", "--case", "7"]);
    assert_eq!(o.code, 2, "{}", o.stderr);
    assert!(o.stderr.contains("--case needs a case number 0..0"), "{}", o.stderr);

    let o = run(&["psycho", "no_such_model.json"]);
    assert_eq!(o.code, 3, "{}", o.stderr);
    assert!(o.stderr.contains("cannot load 'no_such_model.json'"), "{}", o.stderr);

    let o = run(&["psycho", "el_rc_step", "--bogus"]);
    assert_eq!(o.code, 2, "{}", o.stderr);
    assert!(o.stderr.contains("unknown option '--bogus'"), "{}", o.stderr);

    let o = run(&["psycho"]);
    assert_eq!(o.code, 2, "{}", o.stderr);
    assert!(o.stderr.contains("give the model"), "{}", o.stderr);
}

#[test]
fn the_command_is_the_alias_of_an_operation_that_is_callable_but_not_listed() {
    assert!(!omp::mcp::tools::tool_defs().iter().any(|t| t.name == "psycho_report"));
    assert!(omp::mcp::tools::registry().callable_defs().iter().any(|t| t.name == "psycho_report"));
    assert!(omp::mcp::tools::registry().alias("psycho").is_some());
    let help = run(&["psycho", "--help"]);
    assert_eq!(help.code, 0);
    assert!(help.stdout.contains("usage: omp-cli psycho") && help.stdout.contains("channel"), "{}", help.stdout);
}
