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
        self.stdin.write_all(line.as_bytes()).expect("write command");
        self.stdin.write_all(b"\n").expect("write newline");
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
    reply
        .first()
        .and_then(|l| l.strip_prefix("DEVICES "))
        .and_then(|n| n.trim().parse().ok())
        .expect("DEVICES reply")
}

/// Returns `true` when a compute device exists, else logs the skip and returns `false`.
pub fn require_device(test: &str) -> bool {
    if device_count() == 0 {
        eprintln!("skipping {test}: no compute device");
        return false;
    }
    true
}

/// Flow probes of a `STEP` reply: `(rho, ux, uy, uz)` of probe `i`.
pub fn probe(reply: &[String], i: usize) -> [f64; 4] {
    let prefix = format!("P {i} ");
    let line = reply.iter().find(|l| l.starts_with(&prefix)).unwrap_or_else(|| panic!("probe {i} missing in the reply"));
    let v: Vec<f64> = line.split_whitespace().skip(2).map(|t| t.parse().expect("probe value")).collect();
    assert!(v.len() >= 4 && v.iter().all(|x| x.is_finite()), "bad probe line `{line}`");
    [v[0], v[1], v[2], v[3]]
}
