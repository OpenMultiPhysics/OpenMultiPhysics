//! The command line of the `omp-stream` executable: the endpoint, rate, speed, format, case and model arguments. Every
//! value that cannot be used exits with 2 and a message that names the option or value and, where the choices are a fixed
//! set, lists them; `--help` and `--list` exit with 0. One short run streams the RC example as fast as possible
//! (`--speed 0`) to a WebSocket server on an ephemeral loopback port with nobody connected, and checks the step count
//! printed at the end against the study: t_end / dt = 1 ms / 10 us = 100 steps.

use std::path::Path;
use std::process::Command;
use std::time::Duration;

struct Out {
    code: i32,
    stdout: String,
    stderr: String,
}

/// Runs `omp-stream args...` to the end; at most 300 s.
fn stream(args: &[&str]) -> Out {
    let exe = env!("CARGO_BIN_EXE_omp-cli");
    let mut c = Command::new(exe);
    c.current_dir(std::env::temp_dir()).args(args).env("OMP_MULTICALL", "omp-stream").env("RUST_BACKTRACE", "0");
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(c.output());
    });
    let o = rx
        .recv_timeout(Duration::from_secs(300))
        .unwrap_or_else(|_| panic!("omp-stream {args:?} ran longer than 300 s"))
        .expect("start omp-stream");
    Out {
        code: o.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&o.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&o.stderr).into_owned(),
    }
}

impl Out {
    fn fails(&self, needles: &[&str]) {
        assert_eq!(self.code, 2, "exit code\nstdout: {}\nstderr: {}", self.stdout, self.stderr);
        for n in needles {
            assert!(self.stderr.contains(n), "stderr should contain {n:?}\nstderr: {}", self.stderr);
        }
    }
}

#[test]
fn arguments_that_cannot_be_used_exit_2_and_say_why() {
    // no model, or two
    stream(&["--list"]).fails(&["omp-stream: no model given", "usage: omp-stream"]);
    stream(&["el_rc_step", "other_model", "--list"]).fails(&["more than one model given"]);

    // numbers: the offending text is quoted; a missing value names the option
    stream(&["el_rc_step", "--rate", "fast"]).fails(&["'fast' is not a number"]);
    stream(&["el_rc_step", "--speed", "x2"]).fails(&["'x2' is not a number"]);
    stream(&["el_rc_step", "--t-end", "soon"]).fails(&["'soon' is not a number"]);
    stream(&["el_rc_step", "--max-wall", "a minute"]).fails(&["'a minute' is not a number"]);
    stream(&["el_rc_step", "--case", "one"]).fails(&["--case needs a number"]);
    stream(&["el_rc_step", "--speed"]).fails(&["--speed needs a value"]);
    stream(&["el_rc_step", "--endpoint"]).fails(&["--endpoint needs a value"]);

    // format: the accepted names are listed
    stream(&["el_rc_step", "--format", "xml"]).fails(&["unknown format 'xml'", "json, bin, cdr"]);

    // an option that does not exist is named, and the usage follows
    stream(&["el_rc_step", "--bogus"]).fails(&[
        "unknown option '--bogus'",
        "usage: omp-stream",
        "--endpoint",
        "--rate",
    ]);

    // endpoint: the text is named and the schemes are listed (nothing is opened for an unknown scheme)
    stream(&["el_rc_step", "--endpoint", "bogus://x"]).fails(&[
        "bogus://x",
        "unknown endpoint",
        "ws-listen://HOST:PORT",
        "mqtt://",
    ]);
    stream(&["el_rc_step", "--endpoint", "ws-listen://127.0.0.1:99999"])
        .fails(&["ws-listen://127.0.0.1:99999", "'99999' is not a port number"]);
}

#[test]
fn unknown_model_is_named() {
    let missing = std::env::temp_dir().join("omp-test-no-such-model.json");
    assert!(!Path::new(&missing).exists());
    stream(&["no_such_example_id", "--list"]).fails(&["no_such_example_id"]);
    stream(&[missing.to_str().unwrap(), "--list"]).fails(&["omp-test-no-such-model.json"]);
}

#[test]
fn help_list_and_a_short_run() {
    // --help and no argument print the usage to stdout and exit 0
    for args in [&["--help"][..], &[][..]] {
        let o = stream(args);
        assert_eq!(o.code, 0, "{}", o.stderr);
        for needle in [
            "usage: omp-stream",
            "--endpoint",
            "--rate",
            "--speed",
            "--format json|bin|cdr",
            "--per-channel",
            "endpoints:",
            "ws-listen://HOST:PORT",
        ] {
            assert!(o.stdout.contains(needle), "{needle:?} missing in:\n{}", o.stdout);
        }
    }

    // --list: step, end time, the live input and the output channels of the RC example, then exit 0
    let l = stream(&["el_rc_step", "--list"]);
    assert_eq!(l.code, 0, "{}", l.stderr);
    let first = l.stdout.lines().next().unwrap();
    let nums: Vec<f64> = first
        .split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e'))
        .filter_map(|t| t.parse().ok())
        .collect();
    assert_eq!(nums.len(), 2, "dt and t_end on the first line: {first}");
    assert!((nums[0] - 1e-5).abs() < 1e-12 && (nums[1] - 5e-3).abs() < 1e-12, "{first}");
    assert!(l.stdout.contains("inputs (1):") && l.stdout.contains("u[0] V1 | Voltage [V]"), "{}", l.stdout);
    assert!(l.stdout.contains("outputs (") && l.stdout.contains("C1 | voltage [V]"), "{}", l.stdout);

    // a run to 1 ms of simulated time, as fast as possible, binary frames, a prefix, to a server nobody connects to
    let r = stream(&[
        "el_rc_step",
        "--t-end",
        "0.001",
        "--speed",
        "0",
        "--rate",
        "1000",
        "--format",
        "bin",
        "--prefix",
        "rig",
        "--endpoint",
        "ws-listen://127.0.0.1:0",
        "--max-wall",
        "120",
    ]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert!(r.stderr.contains("ws-listen 127.0.0.1:"), "the transport reports its address: {}", r.stderr);
    assert!(
        r.stderr.contains("1000 Hz frames") && r.stderr.contains("speed 0") && r.stderr.contains("Binary format"),
        "the settings are echoed: {}",
        r.stderr
    );
    assert!(r.stderr.contains("100 steps, 0.001 s simulated"), "t_end / dt = 100 steps: {}", r.stderr);
}
