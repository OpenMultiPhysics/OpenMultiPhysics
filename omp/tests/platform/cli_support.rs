//! Helpers of the tests that run the shipped executables (`omp-cli`, `omp-worker`, `omp-server`) as child processes:
//! a bounded run that captures exit code, stdout and stderr, a scratch folder, small model files, and a daemon handle
//! that reads the listening address from the first lines the daemon prints and stops it when dropped.
//! This file holds no test.

#![allow(dead_code)]

use serde_json::Value as Json;
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

/// Longest a child process may run in a test (the project bound for a single model run).
pub const LIMIT: Duration = Duration::from_secs(300);

/// What a finished process left behind.
pub struct Out {
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
}

impl Out {
    /// Asserts the exit code, then that stderr contains every needle (case-sensitive), with the whole output in the failure text.
    pub fn fails(&self, code: i32, needles: &[&str]) {
        assert_eq!(self.code, code, "exit code\nstdout: {}\nstderr: {}", self.stdout, self.stderr);
        for n in needles {
            assert!(
                self.stderr.contains(n),
                "stderr should contain {n:?}\nstderr: {}\nstdout: {}",
                self.stderr,
                self.stdout
            );
        }
    }

    /// Asserts exit code 0, then that stdout contains every needle.
    pub fn succeeds(&self, needles: &[&str]) {
        assert_eq!(self.code, 0, "exit code\nstdout: {}\nstderr: {}", self.stdout, self.stderr);
        for n in needles {
            assert!(
                self.stdout.contains(n),
                "stdout should contain {n:?}\nstdout: {}\nstderr: {}",
                self.stdout,
                self.stderr
            );
        }
    }
}

/// A new empty folder under the temporary directory.
pub fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "omp-test-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn command(exe: &str, dir: &Path, args: &[&str]) -> Command {
    let mut c = Command::new(exe);
    // the multi-call switch and the daemon tokens of the calling environment must not change what is tested
    c.current_dir(dir)
        .args(args)
        .env_remove("OMP_MULTICALL")
        .env_remove("OMP_WORKER_TOKEN")
        .env_remove("OMP_SERVER_TOKEN")
        .env("RUST_BACKTRACE", "0");
    c
}

/// Runs `exe args...` with an optional `OMP_MULTICALL` mode in `dir` to the end (at most [`LIMIT`]).
pub fn run_exe_mode(exe: &str, mode: Option<&str>, dir: &Path, args: &[&str]) -> Out {
    let mut c = command(exe, dir, args);
    if let Some(m) = mode {
        c.env("OMP_MULTICALL", m);
    }
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(c.output());
    });
    let o = rx
        .recv_timeout(LIMIT)
        .unwrap_or_else(|_| panic!("{exe} {args:?} ran longer than {LIMIT:?}"))
        .unwrap_or_else(|e| panic!("cannot start {exe}: {e}"));
    Out {
        code: o.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&o.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&o.stderr).into_owned(),
    }
}

/// Runs `exe args...` in `dir` to the end (at most [`LIMIT`]).
pub fn run_exe(exe: &str, dir: &Path, args: &[&str]) -> Out {
    run_exe_mode(exe, None, dir, args)
}

/// Runs `omp-cli args...` in `dir`.
pub fn cli(dir: &Path, args: &[&str]) -> Out {
    run_exe(env!("CARGO_BIN_EXE_omp-cli"), dir, args)
}

/// Full path of a file in `dir` as text, for use as a command-line argument.
pub fn path_str(dir: &Path, name: &str) -> String {
    dir.join(name).to_string_lossy().into_owned()
}

/// The example `el_rc_step` (5 V step, C = 1 uF, R = 1 kOhm, 5 ms) as a model value with resistance `r` ohm.
pub fn rc_model(r: f64) -> Json {
    let mut p = crate::common::demo_id("el_rc_step");
    let res = p.components.iter_mut().find(|c| c.kind == "el_resistor").expect("a resistor");
    res.params.insert("r".into(), crate::common::Value::Num(r));
    serde_json::to_value(&p).unwrap()
}

/// The RC model without its ground: the circuit has no reference node, which the model check reports as an error.
pub fn rc_model_without_ground() -> Json {
    let mut v = rc_model(1000.0);
    let ground: Vec<u64> = v["components"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["kind"] == "el_ground")
        .map(|c| c["id"].as_u64().unwrap())
        .collect();
    assert_eq!(ground.len(), 1, "the example has one ground");
    v["components"].as_array_mut().unwrap().retain(|c| c["kind"] != "el_ground");
    v["connections"].as_array_mut().unwrap().retain(|c| {
        !ground.contains(&c["a"]["comp"].as_u64().unwrap()) && !ground.contains(&c["b"]["comp"].as_u64().unwrap())
    });
    v
}

pub fn write_json(dir: &Path, name: &str, v: &Json) -> String {
    let p = dir.join(name);
    std::fs::write(&p, serde_json::to_string_pretty(v).unwrap()).unwrap();
    p.to_string_lossy().into_owned()
}

/// The number after `final` on the line of `omp-cli run` output that shows channel `chan` (for example `C1 | voltage`).
pub fn final_value(stdout: &str, chan: &str) -> f64 {
    let line = stdout
        .lines()
        .find(|l| l.contains(chan) && l.contains(" final "))
        .unwrap_or_else(|| panic!("no line with '{chan}' and 'final' in:\n{stdout}"));
    let tail = line.split(" final ").nth(1).unwrap();
    tail.split_whitespace().next().unwrap().parse().unwrap_or_else(|_| panic!("not a number after 'final': {line}"))
}

/// A daemon (`omp-worker`, `omp-server`) started on an ephemeral loopback port. Stopped when dropped.
pub struct Daemon {
    pub child: Child,
    pub url: String,
}

impl Daemon {
    /// Starts `exe args...` with an optional `OMP_MULTICALL` mode and waits until it prints its `http://host:port`
    /// address on stderr.
    pub fn start_mode(exe: &str, mode: Option<&str>, args: &[&str]) -> Daemon {
        let mut c = command(exe, &std::env::temp_dir(), args);
        if let Some(m) = mode {
            c.env("OMP_MULTICALL", m);
        }
        let mut child = c
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("cannot start {exe}: {e}"));
        let mut rd = std::io::BufReader::new(child.stderr.take().unwrap());
        let mut seen = String::new();
        loop {
            let mut line = String::new();
            let n = rd.read_line(&mut line).unwrap_or(0);
            if n == 0 {
                let _ = child.kill();
                panic!("{exe} {args:?} stopped before it printed its address; stderr: {seen}");
            }
            seen.push_str(&line);
            if let Some(i) = line.find("http://") {
                let url: String = line[i..].chars().take_while(|c| !c.is_whitespace()).collect();
                // keep reading what the daemon prints later so that it can never block on a full pipe
                std::thread::spawn(move || for _ in rd.lines() {});
                return Daemon { child, url };
            }
        }
    }

    /// Starts `exe args...` (the args must bind a loopback address, for example `--bind 127.0.0.1:0`) and waits until it
    /// prints its `http://host:port` address on stderr.
    pub fn start(exe: &str, args: &[&str]) -> Daemon {
        Self::start_mode(exe, None, args)
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
