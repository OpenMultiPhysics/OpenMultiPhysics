//! Client of the FluidX3D helper process (`omp-fluidx3d-<variant>`, protocol in `omp/cfd/PROTOCOL.md`):
//! locating the executable, starting it, sending commands and reading the reply blocks.
//!
//! The helper prints FluidX3D's own output on stderr; a thread keeps its last lines for error messages.
//! A second thread reads stdout, so a helper that dies (FluidX3D calls `exit()` on errors) or stops
//! answering ends a wait with an error instead of blocking the run.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Executable variants (lattice × temperature field).
pub fn variant(dim3: bool, thermal: bool) -> &'static str {
    match (dim3, thermal) {
        (false, false) => "omp-fluidx3d-2d",
        (false, true) => "omp-fluidx3d-2d-thermal",
        (true, false) => "omp-fluidx3d-3d",
        (true, true) => "omp-fluidx3d-3d-thermal",
    }
}

pub const VARIANTS: [&str; 4] = ["omp-fluidx3d-2d", "omp-fluidx3d-2d-thermal", "omp-fluidx3d-3d", "omp-fluidx3d-3d-thermal"];

/// Folders searched for the helper executables: `OMP_FLUIDX3D_DIR`, `lib/fluidx3d` of the package (and the
/// package root), and `build/fluidx3d/bin` of the source tree (development builds, `scripts/build_fluidx3d.sh`).
pub fn search_dirs() -> Vec<PathBuf> {
    let mut v = vec![];
    if let Some(d) = std::env::var_os("OMP_FLUIDX3D_DIR") {
        v.push(PathBuf::from(d));
    }
    for r in crate::platform::roots() {
        v.push(r.join("lib").join("fluidx3d"));
        v.push(r.clone());
    }
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../build/fluidx3d/bin")));
    v
}

/// Path of a helper executable, if installed.
pub fn locate(name: &str) -> Option<PathBuf> {
    let file = if cfg!(windows) { format!("{name}.exe") } else { name.to_string() };
    search_dirs().into_iter().map(|d| d.join(&file)).find(|p| p.is_file())
}

/// Installed helper variants and their paths.
pub fn available() -> Vec<(&'static str, PathBuf)> {
    VARIANTS.iter().filter_map(|v| locate(v).map(|p| (*v, p))).collect()
}

enum Msg {
    Line(String),
    /// payload with the line that announced it
    Bin(String, Vec<u8>),
    Eof,
}

/// A reply block: the protocol lines (without "@@OMP ") and its binary payloads (`payload`: the first one,
/// `more`: the following ones, in the order of their lines).
#[derive(Default, Debug)]
pub struct Reply {
    pub lines: Vec<String>,
    pub payload: Option<Vec<u8>>,
    pub more: Vec<Vec<u8>>,
    /// payloads of the immersed boundary marker sets: (fields of the IBMF line after the tag, bytes)
    pub ibm: Vec<(Vec<String>, Vec<u8>)>,
}

impl Reply {
    /// The fields of the first line starting with `tag` (tag excluded).
    pub fn first(&self, tag: &str) -> Option<Vec<&str>> {
        self.lines.iter().find_map(|l| {
            let mut it = l.split_whitespace();
            (it.next() == Some(tag)).then(|| it.collect())
        })
    }
    /// The fields of every line starting with `tag`.
    pub fn all(&self, tag: &str) -> Vec<Vec<&str>> {
        self.lines
            .iter()
            .filter_map(|l| {
                let mut it = l.split_whitespace();
                (it.next() == Some(tag)).then(|| it.collect())
            })
            .collect()
    }
}

pub struct Helper {
    pub name: &'static str,
    child: Child,
    stdin: std::io::BufWriter<ChildStdin>,
    rx: Receiver<Msg>,
    stderr: Arc<Mutex<Vec<String>>>,
    dead: bool,
}

/// Strips ANSI escapes and carriage returns of a FluidX3D console line.
fn clean(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c == '\u{1b}' {
            // CSI: ESC [ … final byte
            if it.peek() == Some(&'[') {
                it.next();
                for d in it.by_ref() {
                    if d.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
            continue;
        }
        if c == '\r' {
            out.clear();
            continue;
        }
        out.push(c);
    }
    out.trim_end().to_string()
}

impl Helper {
    /// Starts helper `name` (see [`variant`]).
    pub fn spawn(name: &'static str) -> Result<Helper, String> {
        let path = locate(name).ok_or_else(|| {
            let dirs: Vec<String> = search_dirs().iter().map(|d| d.display().to_string()).collect();
            format!("the FluidX3D CFD helper '{name}' was not found (build it with scripts/build_fluidx3d.sh, or set OMP_FLUIDX3D_DIR). Searched: {}", dirs.join("; "))
        })?;
        let mut cmd = Command::new(&path);
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(crate::mcp::config::CREATE_NO_WINDOW);
        }
        let mut child = cmd.spawn().map_err(|e| format!("cannot start {}: {e}", path.display()))?;
        let stdin = std::io::BufWriter::new(child.stdin.take().ok_or("helper stdin")?);
        let mut out = BufReader::new(child.stdout.take().ok_or("helper stdout")?);
        let err = child.stderr.take().ok_or("helper stderr")?;
        let stderr = Arc::new(Mutex::new(Vec::<String>::new()));
        let log = stderr.clone();
        std::thread::Builder::new()
            .name("fluidx3d-stderr".into())
            .spawn(move || {
                let r = BufReader::new(err);
                for line in r.split(b'\n').map_while(Result::ok) {
                    let l = clean(&String::from_utf8_lossy(&line));
                    if l.is_empty() {
                        continue;
                    }
                    if let Ok(mut v) = log.lock() {
                        v.push(l);
                        if v.len() > 400 {
                            v.drain(..200);
                        }
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("fluidx3d-stdout".into())
            .spawn(move || {
                let mut buf = Vec::new();
                loop {
                    buf.clear();
                    match out.read_until(b'\n', &mut buf) {
                        Ok(0) | Err(_) => {
                            let _ = tx.send(Msg::Eof);
                            return;
                        }
                        Ok(_) => {}
                    }
                    let line = String::from_utf8_lossy(&buf).trim_end_matches(['\r', '\n']).to_string();
                    let Some(rest) = line.find("@@OMP ").map(|i| line[i + 6..].to_string()) else { continue };
                    // lines followed by a payload, with the token that gives its size
                    let at = if rest.starts_with("FIELD ") || rest.starts_with("IBMF ") { Some(3) } else if rest.starts_with("VOLUME ") { Some(4) } else { None };
                    let bytes: usize = at.and_then(|k| rest.split_whitespace().nth(k).and_then(|b| b.parse().ok())).unwrap_or(0);
                    if rest.starts_with("IBMF ") {
                        // marker forces: the line goes with its payload (also an empty one)
                        let mut data = vec![0u8; bytes];
                        if bytes > 0 && out.read_exact(&mut data).is_err() {
                            let _ = tx.send(Msg::Eof);
                            return;
                        }
                        if tx.send(Msg::Bin(rest, data)).is_err() {
                            return;
                        }
                        continue;
                    }
                    if tx.send(Msg::Line(rest.clone())).is_err() {
                        return;
                    }
                    if bytes > 0 {
                        let mut data = vec![0u8; bytes];
                        if out.read_exact(&mut data).is_err() {
                            let _ = tx.send(Msg::Eof);
                            return;
                        }
                        if tx.send(Msg::Bin(rest, data)).is_err() {
                            return;
                        }
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Helper { name, child, stdin, rx, stderr, dead: false })
    }

    /// The last lines FluidX3D printed (stderr of the helper).
    pub fn console_tail(&self, n: usize) -> Vec<String> {
        self.stderr.lock().map(|v| v[v.len().saturating_sub(n)..].to_vec()).unwrap_or_default()
    }

    /// Takes the FluidX3D console lines printed so far (for the run log).
    pub fn take_console(&self) -> Vec<String> {
        self.stderr.lock().map(|mut v| std::mem::take(&mut *v)).unwrap_or_default()
    }

    fn failure(&mut self, what: &str) -> String {
        self.dead = true;
        let _ = self.child.kill();
        let _ = self.child.wait();
        std::thread::sleep(Duration::from_millis(50));
        let tail = self.console_tail(12);
        let errs: Vec<&String> = tail.iter().filter(|l| l.contains("Error") || l.contains("error")).collect();
        let detail = if errs.is_empty() { tail.join(" | ") } else { errs.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" | ") };
        format!("FluidX3D ({}) {what}{}", self.name, if detail.is_empty() { String::new() } else { format!(": {detail}") })
    }

    /// Sends a command line (and an optional float32 payload).
    pub fn send(&mut self, line: &str, payload: Option<&[f32]>) -> Result<(), String> {
        if self.dead {
            return Err(format!("FluidX3D ({}) is not running", self.name));
        }
        let mut ok = writeln!(self.stdin, "{line}").is_ok();
        if let Some(p) = payload {
            let mut bytes = Vec::with_capacity(4 * p.len());
            for v in p {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            ok = ok && self.stdin.write_all(&bytes).is_ok();
        }
        ok = ok && self.stdin.flush().is_ok();
        if !ok {
            return Err(self.failure("stopped"));
        }
        Ok(())
    }

    /// Waits for the reply block of the last command (up to `timeout`).
    pub fn reply(&mut self, timeout: Duration) -> Result<Reply, String> {
        let mut r = Reply::default();
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            match self.rx.recv_timeout(left) {
                Ok(Msg::Line(l)) => {
                    if l == "END" {
                        return Ok(r);
                    }
                    if let Some(e) = l.strip_prefix("ERR ") {
                        return Err(format!("FluidX3D ({}): {e}", self.name));
                    }
                    r.lines.push(l);
                }
                Ok(Msg::Bin(tag, b)) => {
                    if tag.starts_with("IBMF ") {
                        r.ibm.push((tag.split_whitespace().skip(1).map(str::to_string).collect(), b));
                    } else if r.payload.is_none() {
                        r.payload = Some(b);
                    } else {
                        r.more.push(b);
                    }
                }
                Ok(Msg::Eof) | Err(RecvTimeoutError::Disconnected) => return Err(self.failure("ended unexpectedly")),
                Err(RecvTimeoutError::Timeout) => return Err(self.failure(&format!("did not answer within {} s", timeout.as_secs()))),
            }
        }
    }

    /// Sends a command and waits for its reply.
    pub fn call(&mut self, line: &str, payload: Option<&[f32]>, timeout: Duration) -> Result<Reply, String> {
        self.send(line, payload)?;
        self.reply(timeout)
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        if !self.dead {
            let _ = writeln!(self.stdin, "QUIT");
            let _ = self.stdin.flush();
            for _ in 0..20 {
                if let Ok(Some(_)) = self.child.try_wait() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// OpenCL devices seen by an installed helper: (id, memory MB, is GPU, name).
pub fn devices() -> Result<Vec<(i32, u64, bool, String)>, String> {
    let name = VARIANTS.iter().find(|v| locate(v).is_some()).ok_or("no FluidX3D CFD helper installed (scripts/build_fluidx3d.sh)")?;
    let mut h = Helper::spawn(name)?;
    let r = h.call("DEVICES", None, Duration::from_secs(60))?;
    Ok(r.all("DEVICE")
        .into_iter()
        .filter(|f| f.len() >= 5)
        .map(|f| (f[0].parse().unwrap_or(-1), f[1].parse().unwrap_or(0), f[3] == "1", f[4..].join(" ")))
        .collect())
}

/// Decodes a little-endian float32 payload.
pub fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
