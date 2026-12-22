//! Shared helper subprocess spawning, stderr tail buffering, JSON-line stdout reader,
//! and graceful shutdown utilities.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStderr, ChildStdout, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Line message produced by [`spawn_line_stdout_reader`].
pub enum LineMsg {
    Line(String),
    Eof,
}

/// Strips ANSI CSI escape sequences and carriage-return overwrites from a helper console line.
pub fn strip_ansi_and_cr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c == '\u{1b}' {
            if it.peek() == Some(&'[') {
                it.next();
                for d in it.by_ref() {
                    if matches!(d as u32, 0x40..=0x7E) {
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

/// Spawns a helper process with piped stdin/stdout/stderr, cleared `OMP_GPU_MODE` and `OMP_MULTICALL`
/// (a multi-call launcher sets it for its own process only; the helper must dispatch by its own name or
/// by `subcmd`), optional multi-call subcommand argument, and `CREATE_NO_WINDOW` on Windows.
pub fn spawn_command(path: &Path, subcmd: Option<&str>) -> Result<Child, String> {
    let mut cmd = Command::new(path);
    cmd.env_remove("OMP_GPU_MODE").env_remove("OMP_MULTICALL");
    if let Some(arg) = subcmd {
        cmd.arg(arg);
    }
    cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(crate::locate::CREATE_NO_WINDOW);
    }
    cmd.spawn().map_err(|e| format!("cannot start {}: {e}", path.display()))
}

/// Spawns a background thread that drains `stderr` into a bounded tail buffer.
pub fn spawn_stderr_collector(
    thread_name: &str,
    err: ChildStderr,
    max_lines: usize,
    drain_lines: usize,
    strip_ansi: bool,
) -> Result<Arc<Mutex<Vec<String>>>, String> {
    let stderr = Arc::new(Mutex::new(Vec::<String>::new()));
    let log = stderr.clone();
    std::thread::Builder::new()
        .name(thread_name.to_string())
        .spawn(move || {
            let r = BufReader::new(err);
            for raw in r.split(b'\n').map_while(Result::ok) {
                let text = String::from_utf8_lossy(&raw);
                let line = if strip_ansi { strip_ansi_and_cr(&text) } else { text.trim().to_string() };
                if line.is_empty() {
                    continue;
                }
                if let Ok(mut v) = log.lock() {
                    v.push(line);
                    if v.len() > max_lines {
                        let end = drain_lines.min(v.len());
                        v.drain(..end);
                    }
                }
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(stderr)
}

/// Returns the last `n` captured stderr lines.
pub fn console_tail(stderr: &Arc<Mutex<Vec<String>>>, n: usize) -> Vec<String> {
    stderr.lock().map(|v| v[v.len().saturating_sub(n)..].to_vec()).unwrap_or_default()
}

/// Drains and returns all captured stderr lines.
pub fn take_console(stderr: &Arc<Mutex<Vec<String>>>) -> Vec<String> {
    stderr.lock().map(|mut v| std::mem::take(&mut *v)).unwrap_or_default()
}

/// Spawns a background thread that reads non-empty UTF-8 lines from `stdout` until EOF.
pub fn spawn_line_stdout_reader(thread_name: &str, stdout: ChildStdout) -> Result<Receiver<LineMsg>, String> {
    let (tx, rx) = mpsc::channel();
    let mut reader = BufReader::new(stdout);
    std::thread::Builder::new()
        .name(thread_name.to_string())
        .spawn(move || {
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => {
                        let _ = tx.send(LineMsg::Eof);
                        return;
                    }
                    Ok(_) => {
                        let trimmed = line.trim();
                        if !trimmed.is_empty() && tx.send(LineMsg::Line(trimmed.to_string())).is_err() {
                            return;
                        }
                    }
                }
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(rx)
}

/// Sends `quit_cmd`, waits up to `wait_timeout` for clean exit, and kills/reaps the child if it
/// does not exit in time.
pub fn shutdown_child(child: &mut Child, stdin: &mut impl Write, quit_cmd: &[u8], wait_timeout: Duration) {
    let _ = stdin.write_all(quit_cmd);
    let _ = stdin.flush();
    let deadline = Instant::now() + wait_timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) | Err(_) => return,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
        }
    }
}

/// Kills and reaps a failed helper child and formats an error message including captured stderr.
pub fn kill_and_format_error(
    child: &mut Child,
    stderr: &Arc<Mutex<Vec<String>>>,
    label: &str,
    what: &str,
    tail_n: usize,
    prefer_error_lines: bool,
) -> String {
    let _ = child.kill();
    let _ = child.wait();
    if prefer_error_lines {
        std::thread::sleep(Duration::from_millis(50));
    }
    let tail = console_tail(stderr, tail_n);
    let detail = if prefer_error_lines {
        let errs: Vec<&String> = tail.iter().filter(|l| l.contains("Error") || l.contains("error")).collect();
        if errs.is_empty() {
            tail.join(" | ")
        } else {
            errs.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" | ")
        }
    } else {
        tail.join(" | ")
    };
    if detail.is_empty() { format!("{label} {what}") } else { format!("{label} {what}: {detail}") }
}
