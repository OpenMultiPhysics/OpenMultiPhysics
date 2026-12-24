//! Minimal protocol client for the lattice-Boltzmann convergence tests: spawns `omp-lbm`, sends one command
//! line (optionally followed by a little-endian `f32` payload) and returns the reply lines of the block.
#![allow(dead_code)]

use std::io::{BufRead, BufReader, BufWriter, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const LBM_EXE: &str = env!("CARGO_BIN_EXE_omp-lbm");

pub struct Lbm {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    finished: bool,
}

impl Lbm {
    pub fn spawn() -> Self {
        let mut child = Command::new(LBM_EXE)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("failed to spawn omp-lbm");
        let stdin = BufWriter::new(child.stdin.take().expect("child stdin"));
        let stdout = BufReader::new(child.stdout.take().expect("child stdout"));
        Self { child, stdin, stdout, finished: false }
    }

    /// Sends `line` and returns the body lines of the reply block (without the `@@OMP ` prefix and the final `END`).
    /// Panics on an `ERR` reply.
    pub fn send(&mut self, line: &str) -> Vec<String> {
        self.send_payload(line, &[])
    }

    /// As [`Lbm::send`], with `payload` written as little-endian `f32` right after the command line.
    pub fn send_payload(&mut self, line: &str, payload: &[f32]) -> Vec<String> {
        self.send_lines_payload(&[line], payload)
    }

    /// As [`Lbm::send_payload`] for a command with a header line before its payload, e.g. `OBJECT 0 poly 0` with
    /// `POLY <n>` and the `n` vertices.
    pub fn send_header_payload(&mut self, line: &str, header: &str, payload: &[f32]) -> Vec<String> {
        self.send_lines_payload(&[line, header], payload)
    }

    fn send_lines_payload(&mut self, text: &[&str], payload: &[f32]) -> Vec<String> {
        let line = text[0];
        for t in text {
            self.stdin.write_all(t.as_bytes()).expect("write command");
            self.stdin.write_all(b"\n").expect("write newline");
        }
        for v in payload {
            self.stdin.write_all(&v.to_le_bytes()).expect("write payload");
        }
        self.stdin.flush().expect("flush stdin");
        let mut lines = Vec::new();
        loop {
            let mut raw = Vec::new();
            let n = self.stdout.read_until(b'\n', &mut raw).expect("read reply");
            assert!(n > 0, "omp-lbm closed its output while answering `{line}`");
            let text = String::from_utf8_lossy(&raw).trim_end_matches(['\r', '\n']).to_string();
            let Some(body) = text.strip_prefix("@@OMP ") else { continue };
            assert!(!body.starts_with("ERR"), "`{line}` failed: {body}");
            if body == "END" {
                return lines;
            }
            lines.push(body.to_string());
        }
    }

    /// Sends `line` and returns its `ERR` reply (without the `@@OMP ` prefix). Panics when the command succeeds.
    pub fn send_err(&mut self, line: &str) -> String {
        self.stdin.write_all(line.as_bytes()).expect("write command");
        self.stdin.write_all(b"\n").expect("write newline");
        self.stdin.flush().expect("flush stdin");
        loop {
            let mut raw = Vec::new();
            let n = self.stdout.read_until(b'\n', &mut raw).expect("read reply");
            assert!(n > 0, "omp-lbm closed its output while answering `{line}`");
            let text = String::from_utf8_lossy(&raw).trim_end_matches(['\r', '\n']).to_string();
            let Some(body) = text.strip_prefix("@@OMP ") else { continue };
            if body.starts_with("ERR") {
                return body.to_string();
            }
            assert!(body != "END", "`{line}` succeeded, an ERR reply was expected");
        }
    }

    /// Ends the helper cleanly.
    pub fn quit(mut self) {
        let _ = self.stdin.write_all(b"QUIT\n");
        let _ = self.stdin.flush();
        self.finished = true;
        let status = self.child.wait().expect("wait for omp-lbm");
        assert!(status.success(), "omp-lbm exited with {status}");
    }
}

impl Drop for Lbm {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// Number of compute devices `omp-lbm` sees (0: the test skips).
pub fn device_count() -> usize {
    let mut cli = Lbm::spawn();
    let reply = cli.send("DEVICES");
    cli.quit();
    reply.first().and_then(|l| l.strip_prefix("DEVICES ")).and_then(|n| n.trim().parse().ok()).expect("DEVICES reply")
}

/// True when an environment-variable value is `1`, `true`, `yes` or `on` (trimmed, any letter case).
fn flag_value(val: Option<&str>) -> bool {
    val.map(|v| ["1", "true", "yes", "on"].iter().any(|t| v.trim().eq_ignore_ascii_case(t))).unwrap_or(false)
}

/// True when the environment demands a compute device: `OMP_REQUIRE_LBM` or `OMP_REQUIRE_DEVICE` is `1`, `true`,
/// `yes` or `on`, or `OMP_REQUIRE_DEVICE` is `gpu`. A machine without a device then fails the tests instead of skipping.
pub fn device_required() -> bool {
    let dev = std::env::var("OMP_REQUIRE_DEVICE").ok();
    flag_value(std::env::var("OMP_REQUIRE_LBM").ok().as_deref())
        || flag_value(dev.as_deref())
        || dev.as_deref().is_some_and(|v| v.trim().eq_ignore_ascii_case("gpu"))
}

/// Records that the running test skipped itself: prints one line `OMP-SKIP <test>: <reason>` to stderr, and appends the
/// same line to the file named by `OMP_SKIP_LOG` when that is set (same format as the `omp` test suites).
pub fn skip_note(test: &str, reason: &str) {
    let line = format!("OMP-SKIP {test}: {reason}");
    eprintln!("{line}");
    if let Ok(path) = std::env::var("OMP_SKIP_LOG") {
        // one write of the whole line (file in append mode), so parallel test threads cannot interleave lines
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = f.write_all(format!("{line}\n").as_bytes());
        }
    }
}

/// Gate for a test that needs a compute device, given the number of devices `omp-lbm` reports. Returns `true` when
/// there is one. Without one it panics when [`device_required`] holds (`OMP_REQUIRE_LBM=1`, `OMP_REQUIRE_DEVICE=1` or
/// `gpu`), and otherwise records a visible skip ([`skip_note`]) and returns `false`, so the caller returns early.
pub fn gate_device(test: &str, n_devices: usize) -> bool {
    if n_devices > 0 {
        return true;
    }
    if device_required() {
        panic!("{test}: no compute device, but OMP_REQUIRE_LBM / OMP_REQUIRE_DEVICE demands one");
    }
    skip_note(test, "no compute device (set OMP_REQUIRE_LBM=1 to fail instead of skip)");
    false
}

/// Returns `true` when a compute device exists, else fails or skips visibly as [`gate_device`] does.
pub fn require_device(test: &str) -> bool {
    gate_device(test, device_count())
}

/// Flow probes of a `STEP` reply: `(rho, ux, uy, uz)` of probe `i`.
pub fn probe(reply: &[String], i: usize) -> [f64; 4] {
    let prefix = format!("P {i} ");
    let line =
        reply.iter().find(|l| l.starts_with(&prefix)).unwrap_or_else(|| panic!("probe {i} missing in the reply"));
    let v: Vec<f64> = line.split_whitespace().skip(2).map(|t| t.parse().expect("probe value")).collect();
    assert!(v.len() >= 4 && v.iter().all(|x| x.is_finite()), "bad probe line `{line}`");
    [v[0], v[1], v[2], v[3]]
}

/// Force and torque `(fx, fy, fz, tx, ty, tz)` of object `id` from the `F` lines of a `STEP` reply.
pub fn force(reply: &[String], id: usize) -> [f64; 6] {
    let prefix = format!("F {id} ");
    let line =
        reply.iter().find(|l| l.starts_with(&prefix)).unwrap_or_else(|| panic!("force of object {id} missing in the reply"));
    let v: Vec<f64> = line.split_whitespace().skip(2).map(|t| t.parse().expect("force value")).collect();
    assert!(v.len() >= 6 && v.iter().all(|x| x.is_finite()), "bad force line `{line}`");
    [v[0], v[1], v[2], v[3], v[4], v[5]]
}

/// Curved-wall link counts of an `IBB STATS` reply: `(links, fallbacks)` in total and per object id.
pub fn ibb_stats(reply: &[String]) -> ((u64, u64), Vec<(u32, u64, u64)>) {
    let mut total = None;
    let mut per = Vec::new();
    for l in reply {
        let v: Vec<&str> = l.split_whitespace().collect();
        match v.first() {
            Some(&"IBB") if v.len() >= 3 => {
                total = Some((v[1].parse().expect("links"), v[2].parse().expect("fallbacks")))
            }
            Some(&"IBBOBJ") if v.len() == 4 => {
                per.push((v[1].parse().expect("id"), v[2].parse().expect("links"), v[3].parse().expect("fallbacks")))
            }
            _ => {}
        }
    }
    (total.expect("IBB line missing in the IBB STATS reply"), per)
}

/// Vertices `(x, y)` of a regular polygon of `n` corners on a circle of radius `r` about the origin
/// (counter-clockwise, `POLY` payload).
pub fn circle_poly(r: f64, n: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(2 * n);
    for k in 0..n {
        let a = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
        v.push((r * a.cos()) as f32);
        v.push((r * a.sin()) as f32);
    }
    v
}
