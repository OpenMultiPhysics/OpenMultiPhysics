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

/// Folders searched for the unified `omp-lbm` helper (`OMP_LBM_DIR`, `lib/lbm`, package roots,
/// and workspace `target/{release,debug}`).
pub fn lbm_search_dirs() -> Vec<PathBuf> {
    let mut v = vec![];
    if let Some(d) = std::env::var_os("OMP_LBM_DIR") {
        v.push(PathBuf::from(d));
    }
    for r in crate::platform::roots() {
        v.push(r.join("lib").join("lbm"));
        v.push(r.clone());
    }
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/release")));
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/debug")));
    v
}

/// Path of the unified `omp-lbm` Protocol v3 helper executable, if installed.
pub fn locate_lbm() -> Option<PathBuf> {
    let file = if cfg!(windows) { "omp-lbm.exe" } else { "omp-lbm" };
    lbm_search_dirs().into_iter().map(|d| d.join(file)).find(|p| p.is_file())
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
    /// payloads of the Lagrangian particle sets: (fields of the PART line after the tag, bytes)
    pub part: Vec<(Vec<String>, Vec<u8>)>,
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
        Self::spawn_path(name, &path)
    }

    /// Starts the appropriate CFD helper (`omp-lbm` when available, honoring `OMP_FLUIDX3D_DIR` override
    /// for legacy v2 runs when `!needs_v3`, falling back to FluidX3D when `!needs_v3`) and issues `HELLO`.
    pub fn spawn_for(dim3: bool, thermal: bool, needs_v3: bool) -> Result<(Helper, String), String> {
        let fx_name = variant(dim3, thermal);
        let fx_override = std::env::var_os("OMP_FLUIDX3D_DIR")
            .filter(|d| !d.is_empty())
            .and_then(|d| {
                let file = if cfg!(windows) { format!("{fx_name}.exe") } else { fx_name.to_string() };
                let p = PathBuf::from(d).join(file);
                p.is_file().then_some(p)
            });
        let mut h = if !needs_v3 && let Some(p) = fx_override {
            Self::spawn_path(fx_name, &p)?
        } else if let Some(p) = locate_lbm() {
            Self::spawn_path("omp-lbm", &p)?
        } else if !needs_v3 {
            Self::spawn(fx_name)?
        } else {
            let dirs: Vec<String> = lbm_search_dirs().iter().map(|d| d.display().to_string()).collect();
            return Err(format!(
                "the omp-lbm CFD helper (Protocol v3) was not found (build it with cargo build --release -p lbm, or set OMP_LBM_DIR). Searched: {}",
                dirs.join("; ")
            ));
        };
        let hello = h.call("HELLO", None, Duration::from_secs(60))?;
        let ver = hello.first("HELLO").map(|f| f.join(" ")).unwrap_or_default();
        if needs_v3 && !ver.contains("proto=3") {
            return Err(format!("the CFD helper '{}' does not support Protocol v3 ({ver})", h.name));
        }
        Ok((h, ver))
    }

    fn spawn_path(name: &'static str, path: &std::path::Path) -> Result<Helper, String> {
        let mut cmd = Command::new(path);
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
                    let at = if rest.starts_with("FIELD ") || rest.starts_with("IBMF ") || rest.starts_with("PART ") {
                        Some(3)
                    } else if rest.starts_with("VOLUME ") {
                        Some(4)
                    } else {
                        None
                    };
                    let bytes: usize = at.and_then(|k| rest.split_whitespace().nth(k).and_then(|b| b.parse().ok())).unwrap_or(0);
                    if rest.starts_with("IBMF ") || rest.starts_with("PART ") {
                        // marker forces / particle state: the line goes with its payload (also an empty one)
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
                    } else if tag.starts_with("PART ") {
                        r.part.push((tag.split_whitespace().skip(1).map(str::to_string).collect(), b));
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

/// Parsed entry of `@@OMP DEVICE` from `omp-lbm` (with `runtime`/`backend`) or legacy FluidX3D.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub id: i32,
    pub mem_mb: u64,
    pub compute_units: u32,
    pub is_gpu: bool,
    pub name: String,
    pub runtime: String,
    pub backend: String,
}

fn parse_device_line(f: &[&str]) -> Option<DeviceInfo> {
    if f.len() < 5 {
        return None;
    }
    let id = f[0].parse().unwrap_or(-1);
    let mem_mb = f[1].parse().unwrap_or(0);
    let compute_units = f[2].parse().unwrap_or(0);
    let is_gpu = f[3] == "1";
    let mut runtime = String::new();
    let mut backend = String::new();
    let mut name_parts = Vec::new();
    for &tok in &f[4..] {
        if let Some(v) = tok.strip_prefix("runtime=") {
            runtime = v.to_string();
        } else if let Some(v) = tok.strip_prefix("backend=") {
            backend = v.to_string();
        } else {
            name_parts.push(tok);
        }
    }
    Some(DeviceInfo {
        id,
        mem_mb,
        compute_units,
        is_gpu,
        name: name_parts.join(" "),
        runtime,
        backend,
    })
}

fn norm_dev_name(s: &str) -> String {
    let low = s.trim().to_ascii_lowercase();
    match low.rfind(" (") {
        Some(i) if low.ends_with(')') => low[..i].trim().to_string(),
        _ => low,
    }
}

/// Deduplicates physical GPUs reported under multiple runtimes/backends (e.g. `cuda` and `wgpu` aliases
/// on NVIDIA, or `vulkan` and `dx12` on Windows), preferring `cuda` over `wgpu` while keeping distinct
/// physical cards that share a backend.
pub fn deduplicate_gpus(infos: &[DeviceInfo]) -> Vec<(i32, u64)> {
    let gpus: Vec<&DeviceInfo> = infos.iter().filter(|d| d.is_gpu).collect();
    if gpus.is_empty() {
        return vec![];
    }
    let cuda_names: Vec<String> = gpus
        .iter()
        .filter(|d| d.runtime == "cuda")
        .map(|d| norm_dev_name(&d.name))
        .collect();
    let mut out: Vec<(i32, u64)> = vec![];
    // Track (normalized_name, runtime_or_backend) so two physical identical GPUs under one backend
    // are both kept while another backend's alias of the same physical card is dropped.
    let mut seen: Vec<(String, String)> = vec![];
    for d in &gpus {
        if d.runtime.is_empty() {
            out.push((d.id, d.mem_mb));
            continue;
        }
        let nn = norm_dev_name(&d.name);
        if d.runtime == "cuda" {
            seen.push((nn, "cuda".to_string()));
            out.push((d.id, d.mem_mb));
            continue;
        }
        if cuda_names.iter().any(|cn| cn == &nn || cn.contains(&nn) || nn.contains(cn)) {
            continue;
        }
        let bk = if d.backend.is_empty() { d.runtime.clone() } else { d.backend.clone() };
        if seen.iter().any(|(sn, sb)| sn == &nn && sb != &bk) {
            continue;
        }
        seen.push((nn, bk));
        out.push((d.id, d.mem_mb));
    }
    out
}

/// Compute devices seen by an installed CFD helper with parsed `runtime`/`backend` metadata.
pub fn device_infos() -> Result<Vec<DeviceInfo>, String> {
    let fx_override = std::env::var_os("OMP_FLUIDX3D_DIR")
        .filter(|d| !d.is_empty())
        .and_then(|d| {
            VARIANTS.iter().find_map(|v| {
                let file = if cfg!(windows) { format!("{v}.exe") } else { (*v).to_string() };
                let p = PathBuf::from(&d).join(file);
                p.is_file().then_some((*v, p))
            })
        });
    let mut h = if let Some((name, p)) = fx_override {
        Helper::spawn_path(name, &p)?
    } else if let Some(p) = locate_lbm() {
        Helper::spawn_path("omp-lbm", &p)?
    } else {
        let name = VARIANTS
            .iter()
            .find(|v| locate(v).is_some())
            .ok_or("no CFD helper installed (omp-lbm or FluidX3D, scripts/build_fluidx3d.sh)")?;
        Helper::spawn(name)?
    };
    let r = h.call("DEVICES", None, Duration::from_secs(60))?;
    Ok(r.all("DEVICE").into_iter().filter_map(|f| parse_device_line(&f)).collect())
}

/// Compute devices seen by an installed helper: `(id, memory MB, is GPU, name)`.
pub fn devices() -> Result<Vec<(i32, u64, bool, String)>, String> {
    Ok(device_infos()?
        .into_iter()
        .map(|d| (d.id, d.mem_mb, d.is_gpu, d.name))
        .collect())
}

/// Decodes a little-endian float32 payload.
pub fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
