//! MCP server: JSON-RPC 2.0 over stdio (one message per line), the MCP lifecycle
//! (`initialize`, `ping`, notifications) and the tools of [`super::tools`].
//!
//! Tool calls run on their own threads, so a long study does not block the connection and a
//! `notifications/cancelled` (or the client closing stdin) stops the solver.

use super::tools::{self, Access};
use serde_json::{Value as Json, json};
use std::collections::HashMap;
use std::io::{BufRead, Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// The newest protocol revision spoken; clients asking for another one known to us get it, any
/// other client is offered this one.
pub const PROTOCOL_VERSION: &str = "2025-11-25";
pub const SUPPORTED_VERSIONS: &[&str] = &[PROTOCOL_VERSION, "2025-06-18", "2025-03-26", "2024-11-05"];

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
/// Longest request line read (bytes).
const MAX_LINE: usize = 16 << 20;

/// Where tool calls go: a headless session, or a running app.
pub trait Backend: Send + Sync {
    fn call(&self, name: &str, args: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String>;
    /// A line for the `initialize` instructions (which session this is).
    fn describe(&self) -> String {
        String::new()
    }
}

/// A backend over any [`Access`] (an in-memory session).
pub struct AccessBackend<A: Access>(pub A);

impl<A: Access> Backend for AccessBackend<A> {
    fn call(&self, name: &str, args: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
        tools::call_tool(&self.0, name, args, cancel)
    }
    fn describe(&self) -> String {
        "Working on an in-memory model (headless session; no OpenMultiPhysics window is attached).".into()
    }
}

fn error(id: Json, code: i64, message: impl Into<String>) -> Json {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message.into()}})
}

fn result(id: Json, r: Json) -> Json {
    json!({"jsonrpc": "2.0", "id": id, "result": r})
}

/// The `tools/call` result.
fn tool_result(r: Result<String, String>) -> Json {
    let (text, is_error) = match r {
        Ok(t) => (t, false),
        Err(e) => (e, true),
    };
    json!({"content": [{"type": "text", "text": text}], "isError": is_error})
}

pub fn server_info() -> Json {
    json!({"name": "openmultiphysics", "title": "OpenMultiPhysics", "version": env!("CARGO_PKG_VERSION")})
}

fn initialize(params: &Json, backend: &dyn Backend) -> Json {
    let asked = params.get("protocolVersion").and_then(Json::as_str).unwrap_or(PROTOCOL_VERSION);
    let version = if SUPPORTED_VERSIONS.contains(&asked) { asked } else { PROTOCOL_VERSION };
    let mut instructions = super::prompt::SERVER_INSTRUCTIONS.to_string();
    let d = backend.describe();
    if !d.is_empty() {
        instructions += &format!("\n\n{d}");
    }
    json!({"protocolVersion": version, "capabilities": {"tools": {"listChanged": false}}, "serverInfo": server_info(), "instructions": instructions})
}

/// Handles everything but `tools/call`; `None` for notifications.
fn handle_sync(msg: &Json, backend: &dyn Backend) -> Option<Json> {
    let Some(o) = msg.as_object() else { return Some(error(Json::Null, INVALID_REQUEST, "message must be an object")) };
    let id = o.get("id").cloned();
    let Some(method) = o.get("method").and_then(Json::as_str) else {
        // a response to a request of ours (there are none) or junk
        return if o.contains_key("result") || o.contains_key("error") { None } else { Some(error(id.unwrap_or(Json::Null), INVALID_REQUEST, "missing `method`")) };
    };
    let params = o.get("params").cloned().unwrap_or(Json::Null);
    let id = id?;
    Some(match method {
        "initialize" => result(id, initialize(&params, backend)),
        "ping" | "logging/setLevel" => result(id, json!({})),
        "tools/list" => result(id, json!({"tools": tools::tool_defs().iter().map(|d| d.mcp()).collect::<Vec<_>>()})),
        "resources/list" => result(id, json!({"resources": []})),
        "resources/templates/list" => result(id, json!({"resourceTemplates": []})),
        "prompts/list" => result(id, json!({"prompts": []})),
        _ => error(id, METHOD_NOT_FOUND, format!("method `{method}` not found")),
    })
}

type Out<W> = Arc<Mutex<W>>;

fn send<W: Write>(out: &Out<W>, msg: &Json) {
    let mut w = out.lock().unwrap_or_else(|e| e.into_inner());
    let _ = writeln!(w, "{msg}");
    let _ = w.flush();
}

/// Serves newline-delimited JSON-RPC until `input` closes. Only protocol messages go to `output`.
pub fn serve<R: BufRead, W: Write + Send + 'static>(backend: Arc<dyn Backend>, mut input: R, output: W) -> std::io::Result<()> {
    let out: Out<W> = Arc::new(Mutex::new(output));
    let inflight: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>> = Arc::default();
    // tool calls run one after another, in the order they arrived (a client may pipeline them)
    let (jobs, queue) = std::sync::mpsc::channel::<(Json, String, Json, Arc<AtomicBool>)>();
    let worker = {
        let (backend, out, inflight) = (backend.clone(), out.clone(), inflight.clone());
        std::thread::Builder::new().stack_size(64 << 20).spawn(move || {
            for (id, name, args, cancel) in queue {
                let key = id.to_string();
                let r = if cancel.load(Ordering::Relaxed) { Err("cancelled".to_string()) } else { backend.call(&name, &args, &cancel) };
                inflight.lock().unwrap_or_else(|e| e.into_inner()).remove(&key);
                if !cancel.load(Ordering::Relaxed) || r.is_ok() {
                    send(&out, &result(id, tool_result(r)));
                }
            }
        })?
    };
    loop {
        let mut line = String::new();
        let n = (&mut input).take(MAX_LINE as u64 + 1).read_line(&mut line)?;
        if n == 0 {
            break;
        }
        if !line.ends_with('\n') && line.len() > MAX_LINE {
            // drain the rest of the oversized line
            let mut sink = vec![];
            while input.read_until(b'\n', &mut sink)? > 0 && !sink.ends_with(b"\n") {
                sink.clear();
            }
            send(&out, &error(Json::Null, INVALID_REQUEST, "request too large"));
            continue;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parsed = match serde_json::from_str::<Json>(line) {
            Ok(v) => v,
            Err(e) => {
                send(&out, &error(Json::Null, PARSE_ERROR, format!("parse error: {e}")));
                continue;
            }
        };
        let msgs = match parsed {
            Json::Array(a) if a.is_empty() => {
                send(&out, &error(Json::Null, INVALID_REQUEST, "empty batch"));
                continue;
            }
            Json::Array(a) => a,
            m => vec![m],
        };
        for msg in msgs {
            let method = msg.get("method").and_then(Json::as_str).unwrap_or("").to_string();
            let id = msg.get("id").cloned();
            match (method.as_str(), id) {
                ("notifications/cancelled", None) => {
                    if let Some(rid) = msg["params"].get("requestId")
                        && let Some(flag) = inflight.lock().unwrap_or_else(|e| e.into_inner()).get(&rid.to_string())
                    {
                        flag.store(true, Ordering::Relaxed);
                    }
                }
                ("tools/call", Some(id)) => {
                    let params = msg.get("params").cloned().unwrap_or(Json::Null);
                    let Some(name) = params.get("name").and_then(Json::as_str).map(str::to_string) else {
                        send(&out, &error(id, INVALID_PARAMS, "missing tool `name`"));
                        continue;
                    };
                    if tools::tool_def(&name).is_none() {
                        send(&out, &error(id, INVALID_PARAMS, format!("unknown tool `{name}`")));
                        continue;
                    }
                    let args = params.get("arguments").cloned().unwrap_or(Json::Null);
                    let cancel = Arc::new(AtomicBool::new(false));
                    let key = id.to_string();
                    inflight.lock().unwrap_or_else(|e| e.into_inner()).insert(key.clone(), cancel.clone());
                    let _ = jobs.send((id, name, args, cancel));
                }
                _ => {
                    if let Some(reply) = handle_sync(&msg, backend.as_ref()) {
                        send(&out, &reply);
                    }
                }
            }
        }
    }
    // the client closed its end: finish the calls already received, then stop
    drop(jobs);
    let _ = worker.join();
    Ok(())
}
