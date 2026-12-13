//! Client of the `omp-lbm` Protocol v3 helper process (`lbm/PROTOCOL.md`):
//! locating the executable, starting it, sending commands and reading the reply blocks.
//!
//! The helper prints engine diagnostics on stderr; a thread keeps its last lines for error messages.
//! A second thread reads stdout, so a helper that exits or stops answering ends a wait with an
//! error instead of blocking the run.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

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

/// Flush and drain pipelined commands once queued stdin bytes exceed this threshold so pipe
/// buffers on macOS/Linux/Windows never fill up and deadlock large binary payloads.
const PIPELINE_FLUSH_BYTES: usize = 32 * 1024;

/// Writes a slice of `f32` in little-endian wire order directly into `w` with zero intermediate
/// allocation on little-endian hosts.
pub(crate) fn write_f32_le<W: Write>(w: &mut W, data: &[f32]) -> std::io::Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    #[cfg(target_endian = "little")]
    {
        w.write_all(bytemuck::cast_slice(data))
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in data {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
}

/// Wire size in bytes of one protocol command line (`line\n`) plus optional float32 binary payload.
#[inline]
fn command_wire_bytes(line: &str, payload: Option<&[f32]>) -> usize {
    line.len()
        .saturating_add(1)
        .saturating_add(payload.map_or(0, |p| p.len().saturating_mul(4)))
}

pub struct Helper {
    pub name: &'static str,
    child: Child,
    stdin: std::io::BufWriter<ChildStdin>,
    rx: Receiver<Msg>,
    stderr: Arc<Mutex<Vec<String>>>,
    dead: bool,
    in_flight: bool,
    pipelined: usize,
    pipelined_bytes: usize,
}

/// Strips ANSI escapes and carriage returns of an `omp-lbm` console line.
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
    /// Starts `omp-lbm`, issues `HELLO`, verifies Protocol v3, and returns `(helper, hello_line)`.
    pub fn spawn_lbm() -> Result<(Helper, String), String> {
        let path = locate_lbm().ok_or_else(|| {
            let dirs: Vec<String> = lbm_search_dirs().iter().map(|d| d.display().to_string()).collect();
            format!(
                "the omp-lbm CFD helper was not found (build it with cargo build --release -p lbm --bin omp-lbm, or set OMP_LBM_DIR). Searched: {}",
                dirs.join("; ")
            )
        })?;
        let mut h = Self::spawn_path("omp-lbm", &path)?;
        let hello = h.call("HELLO", None, Duration::from_secs(60))?;
        let ver = hello.first("HELLO").map(|f| f.join(" ")).unwrap_or_default();
        if !ver.contains("proto=3") {
            return Err(format!("the omp-lbm CFD helper does not report Protocol v3 ({ver})"));
        }
        Ok((h, ver))
    }

    fn spawn_path(name: &'static str, path: &std::path::Path) -> Result<Helper, String> {
        let mut cmd = Command::new(path);
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(crate::platform::CREATE_NO_WINDOW);
        }
        let mut child = cmd.spawn().map_err(|e| format!("cannot start {}: {e}", path.display()))?;
        let stdin = std::io::BufWriter::with_capacity(64 * 1024, child.stdin.take().ok_or("helper stdin")?);
        let mut out = BufReader::new(child.stdout.take().ok_or("helper stdout")?);
        let err = child.stderr.take().ok_or("helper stderr")?;
        let stderr = Arc::new(Mutex::new(Vec::<String>::new()));
        let log = stderr.clone();
        std::thread::Builder::new()
            .name("omp-lbm-stderr".into())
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
            .name("omp-lbm-stdout".into())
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
        Ok(Helper {
            name,
            child,
            stdin,
            rx,
            stderr,
            dead: false,
            in_flight: false,
            pipelined: 0,
            pipelined_bytes: 0,
        })
    }

    /// The last lines `omp-lbm` printed (stderr of the helper).
    pub fn console_tail(&self, n: usize) -> Vec<String> {
        self.stderr.lock().map(|v| v[v.len().saturating_sub(n)..].to_vec()).unwrap_or_default()
    }

    /// Takes the `omp-lbm` console lines printed so far (for the run log).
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
        format!("{} {what}{}", self.name, if detail.is_empty() { String::new() } else { format!(": {detail}") })
    }

    fn write_cmd(&mut self, line: &str, payload: Option<&[f32]>, flush: bool) -> Result<(), String> {
        if self.dead {
            return Err(format!("{} is not running", self.name));
        }
        let mut ok = writeln!(self.stdin, "{line}").is_ok();
        if ok
            && let Some(p) = payload
        {
            ok = write_f32_le(&mut self.stdin, p).is_ok();
        }
        if ok && flush {
            ok = self.stdin.flush().is_ok();
        }
        if !ok {
            return Err(self.failure("stopped"));
        }
        Ok(())
    }

    /// Sends a command line (and an optional float32 payload) and flushes stdin immediately.
    pub fn send(&mut self, line: &str, payload: Option<&[f32]>) -> Result<(), String> {
        self.write_cmd(line, payload, true)?;
        self.pipelined_bytes = 0;
        Ok(())
    }

    /// Queues a command line (and optional float32 payload) into the buffered stdin stream without
    /// waiting for its reply, reducing IPC roundtrips before `STEP`.
    ///
    /// Automatically flushes and drains queued replies whenever buffered bytes would exceed
    /// [`PIPELINE_FLUSH_BYTES`] (32 KB) so large binary payloads cannot fill OS pipe buffers.
    /// Returns any replies drained during an automatic flush so callers can inspect lines such as
    /// `TWALL`.
    pub fn send_pipelined(
        &mut self,
        line: &str,
        payload: Option<&[f32]>,
        timeout: Duration,
    ) -> Result<Vec<Reply>, String> {
        if self.in_flight {
            let _ = self.recv_async_timeout(timeout)?;
        }
        let wire_bytes = command_wire_bytes(line, payload);
        let mut drained = Vec::new();
        if self.pipelined > 0 && self.pipelined_bytes.saturating_add(wire_bytes) > PIPELINE_FLUSH_BYTES {
            drained = self.drain_pipelined(timeout)?;
        }
        if wire_bytes >= PIPELINE_FLUSH_BYTES {
            self.write_cmd(line, payload, true)?;
            self.pipelined += 1;
            self.pipelined_bytes = 0;
            let more = self.drain_pipelined(timeout)?;
            drained.extend(more);
        } else {
            self.write_cmd(line, payload, false)?;
            self.pipelined += 1;
            self.pipelined_bytes = self.pipelined_bytes.saturating_add(wire_bytes);
        }
        Ok(drained)
    }

    /// Flushes any queued pipelined commands and drains all of their replies in order.
    pub fn drain_pipelined(&mut self, timeout: Duration) -> Result<Vec<Reply>, String> {
        if self.pipelined == 0 {
            return Ok(Vec::new());
        }
        if self.dead {
            self.pipelined = 0;
            self.pipelined_bytes = 0;
            return Err(format!("{} is not running", self.name));
        }
        if self.stdin.flush().is_err() {
            self.pipelined = 0;
            self.pipelined_bytes = 0;
            return Err(self.failure("stopped"));
        }
        self.pipelined_bytes = 0;
        let n = self.pipelined;
        self.drain_n_pipelined(n, timeout)
    }

    fn drain_n_pipelined(&mut self, n: usize, timeout: Duration) -> Result<Vec<Reply>, String> {
        let mut replies = Vec::with_capacity(n);
        let mut first_err: Option<String> = None;
        for _ in 0..n {
            self.pipelined = self.pipelined.saturating_sub(1);
            match self.reply(timeout) {
                Ok(r) => replies.push(r),
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                    if self.dead {
                        self.pipelined = 0;
                        break;
                    }
                }
            }
        }
        if let Some(err) = first_err {
            Err(err)
        } else {
            Ok(replies)
        }
    }

    /// Waits for the reply block of one command (up to `timeout`).
    pub fn reply(&mut self, timeout: Duration) -> Result<Reply, String> {
        recv_reply_from(&self.rx, self.name, timeout).map_err(|kind| match kind {
            ReplyErr::Protocol(msg) => msg,
            ReplyErr::Fatal(what) => self.failure(&what),
        })
    }

    /// Sends a command, flushes any queued pipelined commands alongside it in one write, drains
    /// the pipelined replies in order, and returns `(pipelined_replies, reply)`.
    pub fn call_draining(
        &mut self,
        line: &str,
        payload: Option<&[f32]>,
        timeout: Duration,
    ) -> Result<(Vec<Reply>, Reply), String> {
        if self.in_flight {
            let _ = self.recv_async_timeout(timeout)?;
        }
        self.send(line, payload)?;
        let n_pipe = self.pipelined;
        let pre_res = if n_pipe > 0 {
            self.drain_n_pipelined(n_pipe, timeout)
        } else {
            Ok(Vec::new())
        };
        let main_res = if self.dead {
            Err(format!("{} is not running", self.name))
        } else {
            self.reply(timeout)
        };
        match (pre_res, main_res) {
            (Ok(pre), Ok(r)) => Ok((pre, r)),
            (Err(e), _) => Err(e),
            (Ok(_), Err(e)) => Err(e),
        }
    }

    /// Sends a command and waits for its reply. If a previous asynchronous command is still in
    /// flight or pipelined commands are queued, drains their replies first so the stdin/stdout
    /// protocol stream stays synchronized.
    pub fn call(&mut self, line: &str, payload: Option<&[f32]>, timeout: Duration) -> Result<Reply, String> {
        self.call_draining(line, payload, timeout).map(|(_, r)| r)
    }

    /// Whether an asynchronous command sent via [`Helper::send_async`] has an uncollected reply.
    pub fn is_in_flight(&self) -> bool {
        self.in_flight
    }

    /// Sends a command line asynchronously without blocking for its reply block, flushing any
    /// queued pipelined commands together with `cmd` in one stdin flush.
    ///
    /// Fails if a previous asynchronous command is still in flight so pipelined callers cannot
    /// double-send and desynchronize the `omp-lbm` stdin/stdout stream. Collect the reply with
    /// [`Helper::recv_async`], [`Helper::recv_async_timeout`], or [`Helper::recv_async_draining`].
    pub fn send_async(&mut self, cmd: &str) -> Result<(), String> {
        if self.in_flight {
            return Err(format!("{}: cannot send async command while a previous async command is still in flight", self.name));
        }
        self.send(cmd, None)?;
        self.in_flight = true;
        Ok(())
    }

    /// Collects the reply block of an in-flight asynchronous command (default 4-hour step timeout).
    pub fn recv_async(&mut self) -> Result<Reply, String> {
        self.recv_async_timeout(Duration::from_secs(4 * 3600))
    }

    /// Collects any queued pipelined replies followed by the in-flight asynchronous command reply.
    pub fn recv_async_draining(&mut self, timeout: Duration) -> Result<(Vec<Reply>, Reply), String> {
        if !self.in_flight {
            return Err(format!("{}: no async command is in flight", self.name));
        }
        self.in_flight = false;
        let n_pipe = self.pipelined;
        let pre_res = if n_pipe > 0 {
            self.drain_n_pipelined(n_pipe, timeout)
        } else {
            Ok(Vec::new())
        };
        let main_res = if self.dead {
            Err(format!("{} is not running", self.name))
        } else {
            self.reply(timeout)
        };
        match (pre_res, main_res) {
            (Ok(pre), Ok(r)) => Ok((pre, r)),
            (Err(e), _) => Err(e),
            (Ok(_), Err(e)) => Err(e),
        }
    }

    /// Collects the reply block of an in-flight asynchronous command with an explicit timeout.
    pub fn recv_async_timeout(&mut self, timeout: Duration) -> Result<Reply, String> {
        self.recv_async_draining(timeout).map(|(_, r)| r)
    }

    /// Best-effort bounded drain used on `Drop` so nearly-finished pipelined/async replies complete
    /// cleanly before `QUIT` without blocking teardown indefinitely.
    fn drain_brief(&mut self, count: usize, timeout: Duration) {
        let deadline = std::time::Instant::now() + timeout;
        let mut remaining = count;
        while remaining > 0 {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return;
            }
            match self.rx.recv_timeout(left) {
                Ok(Msg::Line(l)) if l == "END" || l.starts_with("ERR ") => {
                    remaining -= 1;
                }
                Ok(Msg::Line(_)) | Ok(Msg::Bin(_, _)) => continue,
                Ok(Msg::Eof) | Err(_) => return,
            }
        }
    }
}

enum ReplyErr {
    Protocol(String),
    Fatal(String),
}

fn recv_reply_from(rx: &Receiver<Msg>, name: &str, timeout: Duration) -> Result<Reply, ReplyErr> {
    let mut r = Reply::default();
    let deadline = std::time::Instant::now() + timeout;
    loop {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        match rx.recv_timeout(left) {
            Ok(Msg::Line(l)) => {
                if l == "END" {
                    return Ok(r);
                }
                if let Some(e) = l.strip_prefix("ERR ") {
                    return Err(ReplyErr::Protocol(format!("{name}: {e}")));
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
            Ok(Msg::Eof) | Err(RecvTimeoutError::Disconnected) => {
                return Err(ReplyErr::Fatal("ended unexpectedly".to_string()));
            }
            Err(RecvTimeoutError::Timeout) => {
                return Err(ReplyErr::Fatal(format!("did not answer within {} s", timeout.as_secs())));
            }
        }
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        if !self.dead {
            let pending = self.pipelined + usize::from(self.in_flight);
            if pending > 0 {
                let _ = self.stdin.flush();
                self.pipelined = 0;
                self.pipelined_bytes = 0;
                self.in_flight = false;
                self.drain_brief(pending, Duration::from_millis(250));
            }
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

/// Parsed entry of `@@OMP DEVICE` from `omp-lbm` (with `runtime`/`backend` metadata).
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

/// Compute devices seen by `omp-lbm` with parsed `runtime`/`backend` metadata.
pub fn device_infos() -> Result<Vec<DeviceInfo>, String> {
    let path = locate_lbm().ok_or_else(|| {
        let dirs: Vec<String> = lbm_search_dirs().iter().map(|d| d.display().to_string()).collect();
        format!(
            "the omp-lbm CFD helper was not found (build it with cargo build --release -p lbm --bin omp-lbm, or set OMP_LBM_DIR). Searched: {}",
            dirs.join("; ")
        )
    })?;
    let mut h = Helper::spawn_path("omp-lbm", &path)?;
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
    let n = b.len() / 4;
    if n == 0 {
        return Vec::new();
    }
    #[cfg(target_endian = "little")]
    {
        let mut out = vec![0.0_f32; n];
        bytemuck::cast_slice_mut::<f32, u8>(&mut out).copy_from_slice(&b[..n * 4]);
        out
    }
    #[cfg(not(target_endian = "little"))]
    {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_f32_le_and_f32s_roundtrip_bit_exact() {
        let input: [f32; 7] = [0.0, -0.0, 1.0, -3.25, 1.0e-30, 1.0e20, f32::MIN_POSITIVE];
        let mut buf = Vec::new();
        write_f32_le(&mut buf, &input).unwrap();
        assert_eq!(buf.len(), input.len() * 4);
        // Verify exact little-endian wire encoding against scalar to_le_bytes
        let mut expected = Vec::new();
        for v in input {
            expected.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(buf, expected);

        let decoded = f32s(&buf);
        assert_eq!(decoded.len(), input.len());
        for (a, b) in input.iter().zip(decoded.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Trailing partial bytes (<4) are ignored safely, empty slice returns empty Vec
        buf.extend_from_slice(&[0xAA, 0xBB]);
        assert_eq!(f32s(&buf).len(), input.len());
        assert!(f32s(&[]).is_empty());
        let mut empty_out = Vec::new();
        write_f32_le(&mut empty_out, &[]).unwrap();
        assert!(empty_out.is_empty());
    }

    #[test]
    fn pipelined_reply_stream_drains_in_order_and_handles_err_blocks() {
        let (tx, rx) = mpsc::channel();
        // Reply 1: POSE -> END
        tx.send(Msg::Line("END".into())).unwrap();
        // Reply 2: TWALL -> TWALL 3 128 + END
        tx.send(Msg::Line("TWALL 3 128".into())).unwrap();
        tx.send(Msg::Line("END".into())).unwrap();
        // Reply 3: PROBES -> ERR (terminates reply block without END)
        tx.send(Msg::Line("ERR bad probe".into())).unwrap();
        // Reply 4: STEP -> STEP 10 ... + END
        tx.send(Msg::Line("STEP 10 0.05 1.0".into())).unwrap();
        tx.send(Msg::Line("END".into())).unwrap();

        let timeout = Duration::from_secs(1);
        let r1 = recv_reply_from(&rx, "omp-lbm", timeout).ok().expect("r1 ok");
        assert!(r1.lines.is_empty());
        let r2 = recv_reply_from(&rx, "omp-lbm", timeout).ok().expect("r2 ok");
        assert_eq!(r2.first("TWALL"), Some(vec!["3", "128"]));
        let r3 = recv_reply_from(&rx, "omp-lbm", timeout);
        assert!(matches!(r3, Err(ReplyErr::Protocol(msg)) if msg.contains("bad probe")));
        // Stream remains synchronized for the subsequent STEP reply
        let r4 = recv_reply_from(&rx, "omp-lbm", timeout).ok().expect("r4 ok");
        assert_eq!(r4.first("STEP"), Some(vec!["10", "0.05", "1.0"]));

        // Verify wire-byte threshold accounting triggers flush on large payloads (> 32 KB)
        assert_eq!(command_wire_bytes("POSE 0", None), 7);
        let big = vec![0.0_f32; 9000];
        assert!(command_wire_bytes("IBM 0 900", Some(&big)) > PIPELINE_FLUSH_BYTES);
    }
}
