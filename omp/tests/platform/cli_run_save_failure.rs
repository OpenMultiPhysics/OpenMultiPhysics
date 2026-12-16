//! `omp-cli run --save <file>` when the file cannot be written: the run result is lost, so the command must say so and
//! exit with a non-zero code (after the other outputs of the call) (a script that saves results and then reads them would otherwise go on with no file).
//! The target is a path below a regular file, which no operating system can create.

use crate::cli_support::*;

#[test]
fn run_save_to_an_unwritable_path_is_an_error() {
    let dir = scratch("cli-save-failure");
    let d = dir.as_path();
    let blocker = path_str(d, "blocker.txt");
    std::fs::write(&blocker, "not a folder").unwrap();
    let target = format!("{blocker}/result.ompr");

    let out = cli(d, &["run", "el_rc_step", "--save", &target]);
    assert!(
        out.stderr.contains("result.ompr") || out.stderr.contains("blocker.txt"),
        "stderr names the file: {}",
        out.stderr
    );
    assert_ne!(
        out.code,
        0,
        "the results were not saved, so the exit code must not be 0\nstdout tail: {}\nstderr: {}",
        out.stdout.lines().last().unwrap_or(""),
        out.stderr
    );
    assert!(!out.stdout.contains("saved model with"), "{}", out.stdout);

    // a failed save does not skip an export given in the same call
    let csv = path_str(d, "kept.csv");
    let both = cli(d, &["run", "el_rc_step", "--save", &target, "--export", &csv]);
    assert_ne!(both.code, 0, "{}", both.stderr);
    assert!(
        std::fs::metadata(&csv).map(|m| m.len() > 0).unwrap_or(false),
        "the CSV export still ran\nstderr: {}",
        both.stderr
    );

    std::fs::remove_dir_all(&dir).ok();
}
