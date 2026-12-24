//! `omp-cli post --mode mac|clt|expr`: structural post-processing from the command line. The tests run the command as a
//! child process and pin the printed text, the JSON keys and values, and the exit codes and messages of the error paths.
//!
//! Inputs: the modal comparison example (two cantilevers, eight modes in pairs near 10.48 Hz and 65.66 Hz; the MAC matrix
//! of a case with itself is the identity up to the 0.009 coupling of the near-degenerate pairs), the tetrahedral beam
//! under a static load (an FE mesh with eight frames, 1025 nodes), and the laminate [0/45/-45/90]s of AS4/3501-6, whose
//! effective moduli follow from classical laminate theory.

use std::path::{Path, PathBuf};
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

/// `omp-cli run <example> --save <file>` into a folder of its own; returns the file.
fn saved_results(example: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("omp_post_cli_{example}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join(format!("{example}.ompr"));
    let o = run(&["run", example, "--save", file.to_str().unwrap()]);
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    file
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn mac_text_prints_the_matrix_with_the_frequencies_of_the_first_set() {
    let f = saved_results("modal_herting_vs_full");
    let o = run(&["post", s(&f), "--mode", "mac"]);
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    let lines: Vec<&str> = o.stdout.lines().collect();
    assert_eq!(lines[0], "MAC matrix (8 x 8):");
    assert_eq!(lines[1], "  M 1 (   10.48 Hz):  1.000  0.000  0.000  0.000  0.009  0.000  0.000  0.000");
    assert_eq!(lines[5], "  M 5 (   65.66 Hz):  0.009  0.000  0.000  0.000  1.000  0.000  0.000  0.000");
    assert_eq!(lines.len(), 9, "{}", o.stdout);
}

#[test]
fn mac_json_has_the_frequencies_and_the_matrix_and_the_second_case_defaults_to_the_first() {
    let f = saved_results("modal_herting_vs_full");
    let o = run(&["post", s(&f), "--mode", "mac", "--json", "--case-b", "0"]);
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    let v: serde_json::Value = serde_json::from_str(&o.stdout).expect("JSON");
    assert_eq!(v["mode"], "mac");
    assert_eq!(v["frequencies_a_hz"].as_array().unwrap().len(), 8);
    assert!((v["frequencies_a_hz"][0].as_f64().unwrap() - 10.47737874).abs() < 1e-6, "{v}");
    assert_eq!(v["frequencies_a_hz"], v["frequencies_b_hz"]);
    assert_eq!(v["mac"].as_array().unwrap().len(), 8);
    assert!((v["mac"][0][0].as_f64().unwrap() - 1.0).abs() < 1e-12);
    assert!((v["mac"][0][4].as_f64().unwrap() - 0.009040857696).abs() < 1e-9);
    // a second file, the same one: the same matrix
    let o2 = run(&["post", s(&f), "--mode", "mac", "--json", "--other", s(&f)]);
    assert_eq!(o2.code, 0, "{}{}", o2.stdout, o2.stderr);
    assert_eq!(o2.stdout, o.stdout);
}

#[test]
fn clt_text_needs_no_file_and_prints_the_laminate_moduli() {
    let o = run(&["post", "--mode", "clt"]);
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    let lines: Vec<&str> = o.stdout.lines().collect();
    assert_eq!(lines[0], "CLT Laminate [0/45/-45/90]s (AS4/3501-6 Carbon/Epoxy, 8 plies, t = 1.000 mm, areal mass = 1.600 kg/m²):");
    assert_eq!(lines[1], "  Effective moduli: Ex = 58.180 GPa, Ey = 58.180 GPa, Gxy = 22.565 GPa, nuxy = 0.2892");
    assert_eq!(lines[2], "  Flexural moduli:  Ex_flex = 96.013 GPa, Ey_flex = 23.926 GPa, Gxy_flex = 18.067 GPa");
    assert!(lines[3].starts_with("  First-ply failure (TsaiWu): load factor = "), "{}", lines[3]);
    assert_eq!(lines.len(), 4);
}

#[test]
fn clt_json_with_loads_and_the_hashin_criterion() {
    let o = run(&["post", "--mode", "clt", "--json", "--nx", "1000", "--mx", "5", "--criterion", "hashin", "--stackup", "[0/90]s"]);
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    let v: serde_json::Value = serde_json::from_str(&o.stdout).expect("JSON");
    assert_eq!(v["mode"], "clt");
    assert_eq!(v["stackup"], "[0/90]s");
    assert_eq!(v["material"], "AS4/3501-6 Carbon/Epoxy");
    assert_eq!(v["ply_count"], 4);
    assert_eq!(v["fpf_criterion"], "Hashin");
    assert_eq!(v["fpf_critical_ply"], 2);
    assert_eq!(v["fpf_mode"], "Hashin Matrix Tension");
    assert!((v["fpf_load_factor"].as_f64().unwrap() - 11.6410888).abs() < 1e-5, "{v}");
    assert!((v["Ex_pa"].as_f64().unwrap() - 78.95496484e9).abs() < 1e3, "{v}");
    assert!((v["total_thickness_m"].as_f64().unwrap() - 0.0005).abs() < 1e-12);
    assert_eq!(v["A"].as_array().unwrap().len(), 3);
}

#[test]
fn expr_text_and_json_report_the_statistics_of_the_expression() {
    let f = saved_results("fea_basic");
    let o = run(&["post", s(&f), "--mode", "expr", "--expr", "umag*2"]);
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(o.stdout.starts_with("Mesh expression 'umag*2' (frame "), "{}", o.stdout);
    assert!(
        o.stdout.trim_end().ends_with(
            ", 1025 entities): min = 0.000000e0, max = 3.042174e-3, mean = 1.152089e-3, rms = 1.495585e-3"
        ),
        "{}",
        o.stdout
    );
    let j = run(&["post", s(&f), "--mode", "expr", "--expr", "x+1", "--json", "--frame", "0"]);
    assert_eq!(j.code, 0, "{}{}", j.stdout, j.stderr);
    let v: serde_json::Value = serde_json::from_str(&j.stdout).expect("JSON");
    assert_eq!(v["mode"], "expr");
    assert_eq!(v["expression"], "x+1");
    assert_eq!(v["count"], 1025);
    assert_eq!(v["min"], 1.0);
    assert_eq!(v["max"], 2.0);
    assert!((v["mean"].as_f64().unwrap() - 1.5).abs() < 1e-6);
    assert!((v["rms"].as_f64().unwrap() - 1.5288884853).abs() < 1e-8);
}

#[test]
fn bad_input_fails_with_the_reason_on_stderr() {
    let f = saved_results("modal_herting_vs_full");
    let g = saved_results("fea_basic");
    let cases: Vec<(Vec<&str>, i32, &str)> = vec![
        (vec!["post"], 2, "post_report: missing required argument 'mode'"),
        (vec!["post", "--mode", "foo"], 1, "error: unknown --mode 'foo' (use mac, clt, or expr)"),
        (vec!["post", "--mode", "mac"], 2, "give the model"),
        (vec!["post", "--mode", "expr", "--expr", "x"], 2, "give the model"),
        (vec!["post", s(&g), "--mode", "expr"], 1, "error: `post --mode expr` requires --expr <expression>"),
        (vec!["post", s(&g), "--mode", "expr", "--expr", "nonsense+1"], 1, "error: unknown mesh field 'nonsense'"),
        (vec!["post", s(&f), "--mode", "mac", "--case-a", "9"], 1, "error: no results for case 9 (available cases: 0)"),
        (vec!["post", s(&g), "--mode", "mac"], 1, "error: no modal mode shapes found in selected case(s)"),
        (vec!["post", "--mode", "clt", "--material", "foo"], 1, "unknown ply material preset 'foo'"),
        (vec!["post", "--mode", "clt", "--criterion", "foo"], 1, "unknown failure criterion 'foo'"),
        (vec!["post", "--mode", "clt", "--stackup", "xx"], 1, "error: stackup notation 'xx' missing opening '['"),
        (vec!["post", "--mode", "clt", "--nx", "abc"], 2, "argument 'nx' must be of type number"),
        (vec!["post", "no_such_file.ompr", "--mode", "mac"], 3, "cannot load 'no_such_file.ompr'"),
        (vec!["post", "--mode"], 2, "--mode requires a value"),
        (vec!["post", "--mode", "mac", "--bogus"], 2, "unknown option '--bogus'"),
    ];
    for (args, code, needle) in cases {
        let o = run(&args);
        assert_eq!(o.code, code, "{args:?}\n{}{}", o.stdout, o.stderr);
        assert!(o.stderr.contains(needle), "{args:?}\nwanted {needle:?}\n{}", o.stderr);
        assert!(o.stdout.is_empty(), "{args:?}: {}", o.stdout);
    }
}

#[test]
fn the_command_is_the_alias_of_an_operation_that_is_callable_but_not_listed() {
    assert!(!omp::mcp::tools::tool_defs().iter().any(|t| t.name == "post_report"));
    assert!(omp::mcp::tools::registry().callable_defs().iter().any(|t| t.name == "post_report"));
    assert!(omp::mcp::tools::registry().alias("post").is_some());
    let help = run(&["post", "--help"]);
    assert_eq!(help.code, 0);
    assert!(help.stdout.contains("usage: omp-cli post") && help.stdout.contains("stackup"), "{}", help.stdout);
}

#[test]
fn the_frame_of_the_expression_text_is_the_frame_that_was_used() {
    let f = saved_results("fea_basic");
    let last = run(&["post", s(&f), "--mode", "expr", "--expr", "x"]);
    assert_eq!(last.code, 0, "{}{}", last.stdout, last.stderr);
    let json_last = run(&["post", s(&f), "--mode", "expr", "--expr", "x", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&json_last.stdout).expect("JSON");
    let n = v["frame"].as_u64().expect("frame index");
    assert!(n > 0, "the default is the last frame of an FE run with several frames: {v}");
    assert!(last.stdout.starts_with(&format!("Mesh expression 'x' (frame {n}, 1025 entities)")), "{}", last.stdout);
    let first = run(&["post", s(&f), "--mode", "expr", "--expr", "x", "--frame", "0", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&first.stdout).expect("JSON");
    assert_eq!(v["frame"], 0);
}
