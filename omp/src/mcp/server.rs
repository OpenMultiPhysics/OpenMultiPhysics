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
    json!({"name": "openmultiphysics", "title": "OpenMultiPhysics", "version": crate::VERSION})
}

/// How long the server waits for background jobs to stop after its input closed.
const JOB_SHUTDOWN_GRACE: std::time::Duration = std::time::Duration::from_secs(5);

const COMPACT_TOOLS: &[&str] = &[
    "model_summary",
    "list_components",
    "describe_component",
    "get_component",
    "add_component",
    "remove_component",
    "rename_component",
    "move_component",
    "set_param",
    "set_params",
    "connect",
    "disconnect",
    "set_study",
    "validate_model",
    "run_study",
    "get_results",
    "list_geometries",
    "get_geometry",
    "inspect_geometry_topology",
    "create_geometry",
    "add_geometry_feature",
    "define_geometry_interface",
    "mesh_geometry",
    "bind_component_geometry",
    "cad_brep_batch",
    "cad_convert_to_model",
    "render_view",
    "arrange_layout",
    "list_examples",
    "load_example",
];

fn short_desc(s: &str, max_len: usize) -> String {
    let first = s.split(". ").next().unwrap_or(s).trim();
    if first.len() <= max_len {
        first.to_string()
    } else {
        let mut end = max_len.saturating_sub(1);
        while end > 0 && !first.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}…", &first[..end])
    }
}

fn strip_prop_descriptions(schema: &Json) -> Json {
    let mut out = schema.clone();
    if let Some(props) = out.get_mut("properties").and_then(Json::as_object_mut) {
        for v in props.values_mut() {
            if let Some(obj) = v.as_object_mut() {
                obj.remove("description");
                if let Some(items) = obj.get_mut("items").and_then(Json::as_object_mut) {
                    items.remove("description");
                }
            }
        }
    }
    out
}

fn compact_tool_list() -> Vec<Json> {
    let mut list = Vec::with_capacity(COMPACT_TOOLS.len() + 2);
    for &name in COMPACT_TOOLS {
        let Some(d) = tools::tool_def(name) else { continue };
        let ro = d.effect == tools::Effect::ReadOnly;
        let destructive = matches!(d.effect, tools::Effect::Replaces | tools::Effect::Files);
        let desc = if name == "set_study" {
            "Configure study kind, dt, t_end, integrator, gravity, solver (see omp_help for options).".to_string()
        } else {
            short_desc(d.description, 90)
        };
        let schema = if name == "set_study" {
            json!({
                "type": "object",
                "properties": {
                    "kind": {"type": "string"},
                    "t_end": {"type": "number"},
                    "dt": {"type": "number"},
                    "out_dt": {"type": "number"},
                    "integrator": {"type": "string"},
                    "gravity": {"type": "array", "items": {"type": "number"}}
                },
                "additionalProperties": true
            })
        } else {
            strip_prop_descriptions(&d.schema)
        };
        let mut entry = json!({
            "name": d.name,
            "description": desc,
            "inputSchema": schema,
        });
        if ro || destructive {
            let mut ann = serde_json::Map::new();
            if ro {
                ann.insert("readOnlyHint".into(), json!(true));
            }
            if destructive {
                ann.insert("destructiveHint".into(), json!(true));
            }
            entry["annotations"] = Json::Object(ann);
        }
        list.push(entry);
    }
    list.push(json!({
        "name": "omp_help",
        "description": "List all tools (optional filter) or inspect full description and schema for a tool.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tool": {"type": "string"},
                "filter": {"type": "string"}
            },
            "additionalProperties": false
        },
        "annotations": {"readOnlyHint": true}
    }));
    list.push(json!({
        "name": "omp_call",
        "description": "Invoke any OpenMultiPhysics tool by name (discover via omp_help), including environment.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tool": {"type": "string"},
                "arguments": {"type": "object"}
            },
            "required": ["tool"],
            "additionalProperties": false
        },
        "annotations": {"destructiveHint": true}
    }));
    list
}

fn handle_omp_help(args: &Json) -> Result<String, String> {
    if let Some(name) = args.get("tool").and_then(Json::as_str).map(str::trim).filter(|s| !s.is_empty()) {
        let Some(d) = tools::tool_def(name) else {
            return Err(format!("unknown tool '{name}'; call omp_help with no arguments to list all tools"));
        };
        let schema = serde_json::to_string_pretty(&d.schema).unwrap_or_default();
        return Ok(format!("{} — {}\n\ninputSchema:\n{}", d.name, d.description, schema));
    }
    let filter = args.get("filter").and_then(Json::as_str).unwrap_or("").trim().to_lowercase();
    let reg = tools::registry();
    let mcp_total = reg.mcp_defs().len();
    let mut mcp_count = 0usize;
    let mut unlisted_count = 0usize;
    let mut lines = Vec::new();
    // listed MCP tools first, followed by unlisted MCP-callable operations (e.g. environment)
    for (i, d) in reg.callable_defs().iter().enumerate() {
        if !filter.is_empty()
            && !d.name.to_lowercase().contains(&filter)
            && !d.description.to_lowercase().contains(&filter)
        {
            continue;
        }
        if i >= mcp_total {
            unlisted_count += 1;
            lines.push(format!("{} [unlisted]: {}", d.name, short_desc(d.description, 110)));
        } else {
            mcp_count += 1;
            lines.push(format!("{}: {}", d.name, short_desc(d.description, 110)));
        }
    }
    if lines.is_empty() {
        Ok(format!("no tools matching '{filter}'"))
    } else {
        let header = if unlisted_count == 0 {
            format!("{mcp_count} MCP tool(s)")
        } else {
            format!("{mcp_count} MCP tool(s) (+ {unlisted_count} unlisted callable op(s))")
        };
        Ok(format!(
            "{header} (call omp_help(tool=...) for full schema; invoke non-core tools via omp_call):\n{}",
            lines.join("\n")
        ))
    }
}

fn initialize(params: &Json, backend: &dyn Backend, compact: bool) -> Json {
    let asked = params.get("protocolVersion").and_then(Json::as_str).unwrap_or(PROTOCOL_VERSION);
    let version = if SUPPORTED_VERSIONS.contains(&asked) { asked } else { PROTOCOL_VERSION };
    let mut instructions = super::prompt::SERVER_INSTRUCTIONS.to_string();
    if compact {
        instructions += &format!(
            "\n\nCompact tool mode is active: the {} core modeling, geometry, CAD, rendering, study, and results tools are exposed directly. Use omp_help to list all OpenMultiPhysics tools or inspect any tool's full schema (including all set_study / add_geometry_feature / cad_brep_batch options), and use omp_call(tool, arguments) to invoke any additional tool.",
            COMPACT_TOOLS.len()
        );
    }
    let d = backend.describe();
    if !d.is_empty() {
        instructions += &format!("\n\n{d}");
    }
    json!({"protocolVersion": version, "capabilities": {"tools": {"listChanged": false}}, "serverInfo": server_info(), "instructions": instructions})
}

/// Handles everything but `tools/call`; `None` for notifications.
fn handle_sync(msg: &Json, backend: &dyn Backend, compact: bool) -> Option<Json> {
    let Some(o) = msg.as_object() else { return Some(error(Json::Null, INVALID_REQUEST, "message must be an object")) };
    let id = o.get("id").cloned();
    let Some(method) = o.get("method").and_then(Json::as_str) else {
        // a response to a request of ours (there are none) or junk
        return if o.contains_key("result") || o.contains_key("error") {
            None
        } else {
            Some(error(id.unwrap_or(Json::Null), INVALID_REQUEST, "missing `method`"))
        };
    };
    let params = o.get("params").cloned().unwrap_or(Json::Null);
    let id = id?;
    Some(match method {
        "initialize" => result(id, initialize(&params, backend, compact)),
        "ping" | "logging/setLevel" => result(id, json!({})),
        "tools/list" => {
            let list = if compact {
                compact_tool_list()
            } else {
                tools::tool_defs().iter().map(tools::list_entry).collect::<Vec<_>>()
            };
            result(id, json!({"tools": list}))
        }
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
pub fn serve<R: BufRead, W: Write + Send + 'static>(
    backend: Arc<dyn Backend>,
    input: R,
    output: W,
) -> std::io::Result<()> {
    serve_with_compact(backend, input, output, false)
}

/// Like [`serve`], optionally advertising a compact tool list (`--compact`, < 16 KB) plus
/// `omp_help` / `omp_call` dispatchers for clients with a small eager-tool schema budget.
pub fn serve_with_compact<R: BufRead, W: Write + Send + 'static>(
    backend: Arc<dyn Backend>,
    mut input: R,
    output: W,
    compact: bool,
) -> std::io::Result<()> {
    let out: Out<W> = Arc::new(Mutex::new(output));
    // checkpoints of earlier runs that nobody collected
    super::checkpoint::sweep_default();
    let inflight: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>> = Arc::default();
    // tool calls run one after another, in the order they arrived (a client may pipeline them)
    let (jobs, queue) = std::sync::mpsc::channel::<(Json, String, Json, Arc<AtomicBool>)>();
    let origin = omp_core::ops::job::new_origin();
    let worker = {
        let (backend, out, inflight) = (backend.clone(), out.clone(), inflight.clone());
        std::thread::Builder::new().stack_size(64 << 20).spawn(move || {
            omp_core::ops::job::set_origin(origin);
            for (id, name, args, cancel) in queue {
                let key = id.to_string();
                let r = if cancel.load(Ordering::Relaxed) {
                    Err("cancelled".to_string())
                } else if name == "omp_help" {
                    handle_omp_help(&args)
                } else if name == "omp_call" {
                    match args.get("tool").and_then(Json::as_str) {
                        Some(target) => {
                            let inner = args.get("arguments").cloned().unwrap_or_else(|| json!({}));
                            backend.call(target, &inner, &cancel)
                        }
                        None => Err("omp_call requires `tool` (string)".to_string()),
                    }
                } else {
                    backend.call(&name, &args, &cancel)
                };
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
                    if name != "omp_help" && name != "omp_call" && tools::tool_def(&name).is_none() {
                        send(&out, &error(id, INVALID_PARAMS, format!("unknown tool `{name}`")));
                        continue;
                    }
                    let args = params.get("arguments").cloned().unwrap_or(Json::Null);
                    let cancel = Arc::new(AtomicBool::new(false));
                    let key = id.to_string();
                    inflight.lock().unwrap_or_else(|e| e.into_inner()).insert(key.clone(), cancel.clone());
                    // the job tools (job_result may wait for a running job) run on a thread of their own: they must not
                    // queue behind the call that started the job, nor behind each other. In compact mode the tool is
                    // the `tool` argument of omp_call.
                    let (target, inner) = if name == "omp_call" {
                        let t = args.get("tool").and_then(Json::as_str).unwrap_or("").to_string();
                        (t, args.get("arguments").cloned().unwrap_or_else(|| json!({})))
                    } else {
                        (name.clone(), args.clone())
                    };
                    if target.starts_with("job_") {
                        let spawned = std::thread::Builder::new().name("omp-job-call".into()).spawn({
                            let (backend, out, inflight) = (backend.clone(), out.clone(), inflight.clone());
                            let (id, key, cancel) = (id.clone(), key.clone(), cancel.clone());
                            move || {
                                let r = backend.call(&target, &inner, &cancel);
                                inflight.lock().unwrap_or_else(|e| e.into_inner()).remove(&key);
                                if !cancel.load(Ordering::Relaxed) || r.is_ok() {
                                    send(&out, &result(id, tool_result(r)));
                                }
                            }
                        });
                        if spawned.is_err() {
                            inflight.lock().unwrap_or_else(|e| e.into_inner()).remove(&key);
                            send(&out, &error(id, -32603, "cannot start a thread for the call"));
                        }
                        continue;
                    }
                    let _ = jobs.send((id, name, args, cancel));
                }
                _ => {
                    if let Some(reply) = handle_sync(&msg, backend.as_ref(), compact) {
                        send(&out, &reply);
                    }
                }
            }
        }
    }
    // the client closed its end: finish the calls already received, then stop
    drop(jobs);
    let _ = worker.join();
    // stop the background jobs and give them a few seconds to notice (a job that is saving must not be cut off)
    let table = omp_core::ops::job::global();
    if table.cancel_origin(origin) > 0 {
        table.wait_origin_idle(origin, JOB_SHUTDOWN_GRACE);
    }
    Ok(())
}
