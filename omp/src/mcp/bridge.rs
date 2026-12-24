//! The link between a running OpenMultiPhysics window and MCP servers (`omp-mcp`).
//!
//! The app hosts a loopback-only TCP endpoint ([`Bridge`]); every request carries a token the app
//! made at launch and stored in a file only the user can read. A request is one line of JSON,
//! `{"token", "tool", "args"}`, answered by one line, `{"ok", "text" | "error"}`. The tools run
//! against the live model through [`UiAccess`]: the UI thread applies each edit, so MCP edits show
//! on the map at once and go through the normal change / undo path. [`Auto`] is the MCP-server side:
//! it uses the running app when there is one and an in-memory session otherwise.

use super::config;
use super::server::Backend;
use super::tools::{self, Access, EditFn, Effect};
use super::trace::{self, TraceStatus};
use serde_json::{Value as Json, json};
use std::io::{BufRead, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const MAX_LINE: usize = 16 << 20;
/// Ports tried from the preferred one upward when it is taken.
const PORT_TRIES: u16 = 16;

/// An edit waiting for the UI thread.
pub struct UiJob {
    pub label: String,
    pub f: EditFn,
    pub reply: Sender<Result<Json, String>>,
}

/// [`Access`] to the model of the open window: jobs go to the UI thread (which runs them
/// between frames) and the caller waits for the answer.
pub struct UiAccess {
    tx: Sender<UiJob>,
    wake: Arc<dyn Fn() + Send + Sync>,
}

/// An access for other threads and the queue the UI thread drains. `wake` asks the UI for a
/// repaint (so queued jobs run promptly).
pub fn ui_channel(wake: impl Fn() + Send + Sync + 'static) -> (Arc<UiAccess>, Receiver<UiJob>) {
    let (tx, rx) = channel();
    (Arc::new(UiAccess { tx, wake: Arc::new(wake) }), rx)
}

impl Access for UiAccess {
    fn edit(&self, label: &str, f: EditFn) -> Result<Json, String> {
        let (reply, rx) = channel();
        self.tx.send(UiJob { label: label.to_string(), f, reply }).map_err(|_| "the app is closing".to_string())?;
        (self.wake)();
        rx.recv_timeout(Duration::from_secs(60))
            .map_err(|_| "the app did not answer within 60 s (is the window busy or minimized?)".to_string())?
    }
}

/// The endpoint the app hosts.
pub struct Bridge {
    pub port: u16,
    stop: Arc<AtomicBool>,
    external_trace: Arc<Mutex<Option<String>>>,
}

fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

impl Bridge {
    /// Starts listening on `127.0.0.1` (the preferred port or the next free one), writes the
    /// port and a fresh token for MCP servers to find, and serves tool calls on `access`.
    pub fn start(access: Arc<dyn Access>, preferred: u16) -> Result<Bridge, String> {
        let mut listener = None;
        for port in (preferred..=u16::MAX).take(PORT_TRIES as usize) {
            if let Ok(l) = TcpListener::bind((Ipv4Addr::LOCALHOST, port)) {
                listener = Some(l);
                break;
            }
        }
        let listener = listener.ok_or_else(|| format!("no free port from {preferred} up"))?;
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();
        let token = config::new_token();
        let dir = config::control_dir();
        config::write_private(&dir.join("token"), &token).map_err(|e| format!("{}: {e}", dir.display()))?;
        config::write_private(&dir.join("current.port"), &format!("{port}\n{}\n", std::process::id()))
            .map_err(|e| e.to_string())?;
        let stop = Arc::new(AtomicBool::new(false));
        let external_trace: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let st = stop.clone();
        let ext = external_trace.clone();
        std::thread::Builder::new()
            .name("omp-mcp-bridge".into())
            .spawn(move || {
                for conn in listener.incoming() {
                    if st.load(Ordering::Relaxed) {
                        break;
                    }
                    let Ok(conn) = conn else { continue };
                    let (access, token, ext) = (access.clone(), token.clone(), ext.clone());
                    let _ = std::thread::Builder::new()
                        .stack_size(8 << 20)
                        .spawn(move || handle(conn, access, &token, ext));
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Bridge { port, stop, external_trace })
    }

    /// Stops listening and removes the port file (if it is still ours).
    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::Relaxed);
        let tid = self.external_trace.lock().ok().and_then(|mut g| g.take());
        if let Some(tid) = tid {
            let _ = trace::update_trace(&tid, |t| {
                if t.status == TraceStatus::Active {
                    t.finish(TraceStatus::Completed, None);
                }
            });
        }
        let _ =
            TcpStream::connect_timeout(&SocketAddr::from((Ipv4Addr::LOCALHOST, self.port)), Duration::from_millis(300));
        let f = config::control_dir().join("current.port");
        if std::fs::read_to_string(&f).ok().and_then(|t| t.lines().next().and_then(|l| l.trim().parse::<u16>().ok()))
            == Some(self.port)
        {
            let _ = std::fs::remove_file(f);
        }
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn reply(stream: &mut TcpStream, v: Json) {
    let _ = writeln!(stream, "{v}");
    let _ = stream.flush();
}

fn should_start_external_trace(tool: &str) -> bool {
    if matches!(tool, "trace_plan" | "trace_log" | "save_model" | "open_model" | "load_example" | "new_model") {
        return true;
    }
    tools::tool_def(tool).is_some_and(|d| matches!(d.effect, Effect::Edits | Effect::Replaces | Effect::Runs))
}

fn handle(mut stream: TcpStream, access: Arc<dyn Access>, token: &str, external_trace: Arc<Mutex<Option<String>>>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut line = String::new();
    {
        let mut r = std::io::BufReader::new(&stream).take(MAX_LINE as u64 + 1);
        if r.read_line(&mut line).is_err() || line.is_empty() {
            return;
        }
    }
    let Ok(req) = serde_json::from_str::<Json>(&line) else {
        return reply(&mut stream, json!({"ok": false, "error": "bad request"}));
    };
    if !same(req["token"].as_str().unwrap_or(""), token) {
        return reply(&mut stream, json!({"ok": false, "error": "bad token"}));
    }
    let tool = req["tool"].as_str().unwrap_or("").to_string();
    if tool == "__ping" {
        return reply(&mut stream, json!({"ok": true, "text": "OpenMultiPhysics"}));
    }
    // the open model as JSON, for `open_session { fork_default }` of a server that is connected to this app
    if tool == "__model_json" {
        let r = access.edit(
            "model copy",
            Box::new(|c| serde_json::to_string(&*c.project).map(Json::String).map_err(|e| e.to_string())),
        );
        return reply(
            &mut stream,
            match r {
                Ok(t) => json!({"ok": true, "text": t.as_str().unwrap_or("")}),
                Err(e) => json!({"ok": false, "error": e}),
            },
        );
    }
    let args = req.get("args").cloned().unwrap_or(Json::Null);

    // If no in-app assistant trace is active, lazily start/reuse a bridge session trace for external MCP clients
    let scoped_trace = if trace::global_active_trace_id().is_none() {
        let existing = external_trace.lock().ok().and_then(|g| g.clone());
        if let Some(tid) = existing {
            Some(tid)
        } else if should_start_external_trace(&tool) {
            let snap = trace::capture_snapshot(access.as_ref());
            let mut g = external_trace.lock().unwrap_or_else(|e| e.into_inner());
            let tid =
                g.get_or_insert_with(|| trace::ensure_external_trace("External MCP client", snap.as_ref())).clone();
            Some(tid)
        } else {
            None
        }
    } else {
        None
    };

    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = channel();
    let c2 = cancel.clone();
    // the tool runs on a thread of its own: this one watches for the client going away
    if std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            let _guard = scoped_trace.map(|tid| trace::enter_thread_trace(tid, None));
            drop(tx.send(tools::call_tool(&tools::SharedAccess(access.clone()), &tool, &args, &c2)));
        })
        .is_err()
    {
        return reply(&mut stream, json!({"ok": false, "error": "cannot start a thread"}));
    }
    let _ = stream.set_read_timeout(None);
    let _ = stream.set_nonblocking(true);
    let r = loop {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(r) => break r,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                let mut b = [0u8; 1];
                match stream.peek(&mut b) {
                    Ok(0) => cancel.store(true, Ordering::Relaxed),
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            || e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => cancel.store(true, Ordering::Relaxed),
                    Ok(_) => {}
                }
            }
            Err(_) => break Err("tool thread ended unexpectedly".into()),
        }
    };
    let _ = stream.set_nonblocking(false);
    reply(
        &mut stream,
        match r {
            Ok(t) => json!({"ok": true, "text": t}),
            Err(e) => json!({"ok": false, "error": e}),
        },
    );
}

// ---------------------------------------------------------------------------------------------
// client side (the MCP server)
// ---------------------------------------------------------------------------------------------

pub enum CallError {
    /// no app answers (not started, wrong port, stale token): the caller may work headless
    NotRunning(String),
    Failed(String),
}

/// Sends one tool call to the app at `127.0.0.1:port`.
pub fn call_remote(
    port: u16,
    token: &str,
    name: &str,
    args: &Json,
    cancel: &Arc<AtomicBool>,
) -> Result<String, CallError> {
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_millis(800))
        .map_err(|e| CallError::NotRunning(format!("no OpenMultiPhysics app listens on 127.0.0.1:{port} ({e})")))?;
    let _ = s.set_nodelay(true);
    writeln!(s, "{}", json!({"token": token, "tool": name, "args": args}))
        .map_err(|e| CallError::NotRunning(e.to_string()))?;
    let _ = s.set_read_timeout(Some(Duration::from_millis(100)));
    let mut buf: Vec<u8> = vec![];
    let mut chunk = [0u8; 8192];
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = s.shutdown(std::net::Shutdown::Both);
            return Err(CallError::Failed("cancelled".into()));
        }
        match s.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.contains(&b'\n') {
                    break;
                }
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut | std::io::ErrorKind::Interrupted
                ) => {}
            Err(e) => return Err(CallError::Failed(format!("lost the connection to the app: {e}"))),
        }
    }
    let v: Json = serde_json::from_slice(&buf).map_err(|_| CallError::Failed("the app closed the connection without answering; it may have quit or crashed — inspect the model before repeating an edit".into()))?;
    if v["ok"].as_bool() == Some(true) {
        return Ok(v["text"].as_str().unwrap_or("").to_string());
    }
    let e = v["error"].as_str().unwrap_or("unknown error").to_string();
    if e == "bad token" {
        return Err(CallError::NotRunning(
            "the app at that port does not accept this token (stale discovery files?)".into(),
        ));
    }
    Err(CallError::Failed(e))
}

/// Whether an app answers at `port` (bounded to 1.5 s so MCP `initialize` never stalls).
pub fn ping(port: u16, token: &str) -> bool {
    let cancel = Arc::new(AtomicBool::new(false));
    let c2 = cancel.clone();
    let (tx, rx) = channel();
    let token = token.to_string();
    let Ok(_) = std::thread::Builder::new().name("omp-mcp-ping".into()).spawn(move || {
        let _ = tx.send(call_remote(port, &token, "__ping", &Json::Null, &c2).is_ok());
    }) else {
        return false;
    };
    match rx.recv_timeout(Duration::from_millis(1500)) {
        Ok(ok) => ok,
        Err(_) => {
            cancel.store(true, Ordering::Relaxed);
            false
        }
    }
}

/// The MCP server's backend: the running app when there is one, else an in-memory session.
pub struct Auto {
    local: super::server::AccessBackend<tools::Local>,
    headless: bool,
    /// `--connect PORT` and the token (else the app's discovery files)
    explicit: Option<(u16, Option<String>)>,
    /// 0 not decided yet, 1 the app, 2 in-memory
    mode: AtomicU8,
    lock: Mutex<()>,
}

impl Auto {
    pub fn new(headless: bool, explicit: Option<(u16, Option<String>)>) -> Auto {
        Auto {
            local: super::server::AccessBackend(tools::Local::new()),
            headless,
            explicit,
            mode: AtomicU8::new(0),
            lock: Mutex::new(()),
        }
    }

    fn target(&self) -> Option<(u16, String)> {
        if let Some((port, tok)) = &self.explicit {
            let tok = tok
                .clone()
                .or_else(|| std::env::var("OMP_MCP_TOKEN").ok())
                .or_else(|| config::read_discovery().map(|d| d.1))?;
            return Some((*port, tok));
        }
        if let (Some(p), Some(t)) = (
            std::env::var("OMP_MCP_PORT").ok().and_then(|p| p.parse::<u16>().ok()),
            std::env::var("OMP_MCP_TOKEN").ok().or_else(|| config::read_discovery().map(|d| d.1)),
        ) {
            return Some((p, t));
        }
        config::read_discovery()
    }

    fn switched(&self, to: u8) -> Option<&'static str> {
        let prev = self.mode.swap(to, Ordering::Relaxed);
        match (prev, to) {
            (1, 2) => Some(
                "[note: the OpenMultiPhysics app is no longer reachable; now working on a separate in-memory model]\n",
            ),
            (2, 1) => Some(
                "[note: now connected to the running OpenMultiPhysics app; its open model is what the tools see]\n",
            ),
            (0, 2) if !self.headless => Some(
                "[note: no OpenMultiPhysics app is running (or its MCP endpoint is off): working on an in-memory model. Start the app and enable the endpoint in its Assistant window to edit the open model live]\n",
            ),
            _ => None,
        }
    }
}

impl Backend for Auto {
    fn call(&self, name: &str, args: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
        // calls are not interleaved between the app and the local session
        // (the job tools only read the table of jobs: a wait for a running job must not hold up the other calls)
        // calls that carry `session`, and the session tools, work on the sessions of this process: they never reach the app
        let own_session = args.get("session").and_then(Json::as_str).is_some_and(|s| !s.trim().is_empty())
            || matches!(name, "open_session" | "list_sessions" | "close_session");
        let _g = (!name.starts_with("job_") && !own_session).then(|| self.lock.lock().unwrap_or_else(|e| e.into_inner()));
        let mut note = None;
        if own_session {
            // sessions are always in-memory models of this process (the default one stays what it was)
            if name == "open_session" && args.get("fork_default").and_then(Json::as_bool) == Some(true) && !self.headless {
                if let Some((port, token)) = self.target() {
                    match call_remote(port, &token, "__model_json", &Json::Null, cancel) {
                        Ok(text) => {
                            let project: crate::model::Project = serde_json::from_str(&text)
                                .map_err(|e| format!("the app's model could not be read: {e}"))?;
                            return super::sessions::open_session_with(&self.local.0, args, Some((project, None)));
                        }
                        Err(CallError::Failed(e)) => return Err(e),
                        Err(CallError::NotRunning(_)) => {}
                    }
                }
            }
            return self.local.call(name, args, cancel);
        }
        if !self.headless {
            match self.target() {
                Some((port, token)) => match call_remote(port, &token, name, args, cancel) {
                    Ok(t) => {
                        let n = self.switched(1).unwrap_or("");
                        return Ok(format!("{n}{t}"));
                    }
                    Err(CallError::Failed(e)) => return Err(e),
                    Err(CallError::NotRunning(_)) => note = self.switched(2),
                },
                None => note = self.switched(2),
            }
        } else {
            self.mode.store(2, Ordering::Relaxed);
        }
        let r = self.local.call(name, args, cancel);
        match (note, r) {
            (Some(n), Ok(t)) => Ok(format!("{n}{t}")),
            (Some(n), Err(e)) => Err(format!("{n}{e}")),
            (None, r) => r,
        }
    }

    fn describe(&self) -> String {
        if self.headless {
            return "Headless session: tools work on an in-memory model (--headless).".into();
        }
        match self.target() {
            Some((p, t)) if ping(p, &t) => format!("Connected to the running OpenMultiPhysics app (127.0.0.1:{p}): tools edit its open model live and each change can be undone in the app."),
            _ => "No OpenMultiPhysics app is running (or its MCP endpoint is off): tools work on an in-memory model until the app starts; then they switch to its open model.".into(),
        }
    }
}
