//! `omp-cli` on bad input: each case checks the exit code and that stderr names what was wrong (the input, the option or
//! the value) and says what to do instead (the accepted values, the usage line, the command that lists the choices).
//! Scripts and CI jobs branch on the exit code (2 for a failed `check`, a rejected value of `list` and an unknown
//! command; 1 for everything that could not be loaded or written), and a person reads the message.
//!
//! Inputs: a model without a reference node (check reports an error), a missing file, corrupt JSON, a real `.ompr`
//! cut to 300 bytes, a case number out of range, an export format that does not exist, and an unknown subcommand.
//! The messages of `run` and `show` for a missing, unknown or unreadable input are checked in `cli_binary_run_show_errors`.

use crate::cli_support::*;

#[test]
fn bad_input_gives_an_exit_code_and_a_message_that_names_it() {
    let dir = scratch("cli-errors");
    let d = dir.as_path();

    // a model with an error: check lists it and exits 2
    let broken = write_json(d, "no_ground.json", &rc_model_without_ground());
    let c = cli(d, &["check", &broken]);
    assert_eq!(c.code, 2, "{}{}", c.stdout, c.stderr);
    assert!(c.stdout.contains("ERROR") && c.stdout.contains("issue(s)"), "{}", c.stdout);

    // a model with warnings only is still accepted (exit 0); the resistance below zero is a warning
    let mut weak = rc_model(1000.0);
    for comp in weak["components"].as_array_mut().unwrap() {
        if comp["kind"] == "el_resistor" {
            comp["params"]["r"] = serde_json::json!({"Num": -5.0});
        }
    }
    let warn = write_json(d, "negative_r.json", &weak);
    let w = cli(d, &["check", &warn]);
    assert_eq!(w.code, 0, "{}{}", w.stdout, w.stderr);
    assert!(w.stdout.contains("warning") && !w.stdout.contains("ERROR"), "{}", w.stdout);

    // missing file: names the file, the operating system's reason and what a valid argument is
    let missing = path_str(d, "nofile.json");
    cli(d, &["check", &missing])
        .fails(1, &["cannot load", "nofile.json", "example number or id from `omp-cli list`, or a model file"]);
    cli(d, &["export", &missing, &path_str(d, "o.csv"), "--format", "csv"]).fails(3, &["cannot load", "nofile.json"]);

    // corrupt JSON: names the file and where the parser stopped
    let bad = path_str(d, "bad.json");
    std::fs::write(&bad, "{\"name\": \"x\", \"components\": [").unwrap();
    cli(d, &["check", &bad]).fails(1, &["cannot load", "bad.json", "EOF"]);

    // an .ompr cut short
    let good = path_str(d, "good.ompr");
    cli(d, &["run", "el_rc_step", "--save", &good]).succeeds(&["saved model"]);
    let bytes = std::fs::read(&good).unwrap();
    let cut = path_str(d, "cut.ompr");
    std::fs::write(&cut, &bytes[..300]).unwrap();
    cli(d, &["check", &cut]).fails(1, &["cannot load", "cut.ompr", "truncated"]);
    cli(d, &["export", &cut, &path_str(d, "o.csv"), "--format", "csv"]).fails(1, &["cannot load", "cut.ompr"]);

    // export: format that does not exist, format that cannot be inferred, results that are not there
    let out = path_str(d, "o.csv");
    cli(d, &["export", "el_rc_step", &out, "--format", "bogus"])
        .fails(1, &["unknown export format 'bogus'", "csv", "json"]);
    cli(d, &["export", "el_rc_step", &path_str(d, "out.unknownext")])
        .fails(1, &["cannot infer export format", "out.unknownext", "--format"]);
    cli(d, &["export", "el_rc_step", &out, "--format", "csv", "--no-run"])
        .fails(1, &["el_rc_step", "no stored results", "--no-run", "run the study first"]);
    cli(d, &["export", &good, &out, "--format", "csv", "--case", "5"]).fails(1, &["case 5", "available cases"]);

    // run: a case number that does not exist, and options without their value
    cli(d, &["run", "el_rc_step", "--case", "7"]).fails(1, &["--case needs a case number 0..0"]);
    cli(d, &["run", "el_rc_step", "--case", "x"]).fails(1, &["--case needs a case number 0..0"]);
    cli(d, &["run", "el_rc_step", "--save"]).fails(1, &["--save needs a file name"]);

    // diff: unreadable operand, unknown option, a missing operand shows the usage
    cli(d, &["diff", &good, &missing]).fails(1, &["cannot load", "nofile.json"]);
    cli(d, &["diff", "--bogus", &good, &good])
        .fails(1, &["unknown option '--bogus' for `diff`", "usage: omp-cli diff"]);
    cli(d, &["diff", &good]).fails(1, &["usage: omp-cli diff"]);
    cli(d, &["diff", &good, &good, "--kpi-tol", "many"])
        .fails(1, &["--kpi-tol expects a non-negative finite number", "many"]);

    // list: a filter value that does not exist names the choices
    cli(d, &["list", "--dim", "9X"]).fails(2, &["unknown dimension '9X'", "0D, 1D, 2D or 3D"]);
    cli(d, &["list", "nonsense"]).fails(2, &["unknown physics 'nonsense'", "electrical", "mechanics"]);
    cli(d, &["list", "--complexity", "foo"])
        .fails(2, &["unknown complexity 'foo'", "simple, intermediate, advanced or flagship"]);

    // unknown subcommand: named, followed by the usage text
    cli(d, &["frobnicate"]).fails(2, &["unknown command 'frobnicate'", "usage: omp-cli <command>"]);

    std::fs::remove_dir_all(&dir).ok();
}
