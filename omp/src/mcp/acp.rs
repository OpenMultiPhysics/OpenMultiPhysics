//! The assistant's way to use a coding agent through the Agent Client Protocol (ACP).
//!
//! The app is the ACP *client*: it starts the agent (Claude Code, Codex, Antigravity,
//! … — an ACP server on stdio, newline-delimited JSON-RPC 2.0), opens a session that lists `omp-mcp`
//! as an MCP server (so the agent edits the open model through the same tools as everywhere else),
//! sends the user's messages as prompts and shows the agent's replies and tool calls in the chat.
//! The agent signs in with its own account (no API key), and one agent process serves a whole
//! conversation ([`Slot`]).
//!
//! Permissions: the app does not offer file-system or terminal access to the agent, and answers
//! its permission requests itself: tools of OpenMultiPhysics are allowed, and so is reading an
//! attached file that the app saved for the agent (see below); anything else is refused.
//!
//! Attachments: pasted images go to the agent as `image` content blocks of `session/prompt` when
//! it advertises `promptCapabilities.image`; other files as embedded `resource` blocks (text or
//! base64 blob) when it advertises `promptCapabilities.embeddedContext`. Otherwise they are
//! saved as files and passed as `resource_link` blocks (a baseline capability), with the paths
//! named in the text. An OpenMultiPhysics model file is only named (with its saved path) so that
//! the agent opens it with the `open_model` tool.

use super::attach::{Attachment, FileKind, attach_dir};
use super::config::{self, AcpAgent, AcpCfg, AcpOption, Settings};
use super::llm::{Event, ToolCall, Turn};
use super::setup;
use super::summary::clip;
use super::trace::{self, AgentTrace, PlanStatus, PlanStep, TraceStatus, TraceStepKind};
use serde_json::{Value as Json, json};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

const CANCELLED: &str = "cancelled";
/// The name of the MCP server in the agent's session (tool names carry it).
const MCP_NAME: &str = "openmultiphysics";

/// Where the running agent process of a conversation is kept between messages.
pub type Slot = Arc<Mutex<Option<Conn>>>;

pub fn new_slot() -> Slot {
    Arc::new(Mutex::new(None))
}

/// Ends the agent process of a conversation.
pub fn close(slot: &Slot) {
    if let Ok(mut g) = slot.lock() {
        *g = None;
    }
}

/// A running agent: its process, the messages it sends and its session.
pub struct Conn {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<Json>,
    stderr: Arc<Mutex<String>>,
    next_id: u64,
    session_id: String,
    key: String,
    auth_methods: Vec<String>,
    /// the agent accepts `image` content blocks in prompts (`promptCapabilities.image`)
    image_ok: bool,
    /// ... and embedded `resource` blocks (`promptCapabilities.embeddedContext`)
    embedded_ok: bool,
    /// the instructions (system prompt) went with an earlier prompt
    instructed: bool,
    agent: AcpAgent,
    /// the session options the agent offers (model, thinking level)
    options: Vec<AcpOption>,
    /// the model is listed the older way (`models`) and set with `session/set_model`
    set_model: bool,
}

impl Drop for Conn {
    fn drop(&mut self) {
        kill_tree(&mut self.child);
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Ends the agent's whole process tree. On Windows an agent started through `cmd.exe` (a .cmd
/// launcher) runs as a grandchild that killing `cmd.exe` alone would leave running.
fn kill_tree(child: &mut Child) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = std::process::Command::new("taskkill")
            .args(["/PID", &child.id().to_string(), "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(config::CREATE_NO_WINDOW)
            .status();
    }
    #[cfg(unix)]
    {
        // the agent runs in its own process group (see `Conn::start`): npx → node → agent → omp-mcp
        let pg = child.id() as libc::pid_t;
        unsafe { libc::killpg(pg, libc::SIGTERM) };
        for _ in 0..20 {
            if matches!(child.try_wait(), Ok(Some(_))) && unsafe { libc::killpg(pg, 0) } != 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        unsafe { libc::killpg(pg, libc::SIGKILL) };
        forget_group(child.id());
    }
}

/// File of the agent process groups started by running apps: lines "app-pid group-id".
#[cfg(unix)]
fn groups_file() -> std::path::PathBuf {
    config::config_dir().join("acp").join("agents.pids")
}

#[cfg(unix)]
fn alive(pid: u32) -> bool {
    // 0: exists; EPERM: exists but owned by another user
    let ok = unsafe { libc::kill(pid as libc::pid_t, 0) } == 0;
    ok || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(unix)]
fn edit_groups(f: impl FnOnce(&mut Vec<(u32, u32)>)) {
    let path = groups_file();
    let mut v: Vec<(u32, u32)> = std::fs::read_to_string(&path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let mut it = l.split_whitespace().map(|s| s.parse::<u32>().ok());
            Some((it.next()??, it.next()??))
        })
        .collect();
    f(&mut v);
    let _ = std::fs::write(&path, v.iter().map(|(a, g)| format!("{a} {g}\n")).collect::<String>());
}

#[cfg(unix)]
fn remember_group(pg: u32) {
    edit_groups(|v| v.push((std::process::id(), pg)));
}

#[cfg(unix)]
fn forget_group(pg: u32) {
    edit_groups(|v| v.retain(|(_, g)| *g != pg));
}

/// Ends every agent process group this app started, also those held by a turn still running on a worker
/// thread (they would outlive the app: its exit does not drop them). Called when the app quits.
pub fn end_all() {
    #[cfg(unix)]
    {
        let me = std::process::id();
        edit_groups(|v| {
            v.retain(|(app, pg)| {
                if *app != me {
                    return true;
                }
                unsafe { libc::killpg(*pg as libc::pid_t, libc::SIGTERM) };
                false
            })
        });
    }
}

/// Ends the agent process groups left behind by an app that is no longer running (a crash or a
/// forced quit skips the clean shutdown). Called when the app starts.
pub fn reap_orphans() {
    #[cfg(unix)]
    edit_groups(|v| {
        v.retain(|(app, pg)| {
            if alive(*app) {
                return true;
            }
            unsafe { libc::killpg(*pg as libc::pid_t, libc::SIGKILL) };
            false
        })
    });
}

/// The message for an agent program that cannot be found. Node.js tools (npx, node, npm) point
/// to the install steps on the Info tab.
fn not_found(prog: &str, command_line: &str) -> String {
    let stem = prog.rsplit(['/', '\\']).next().unwrap_or(prog).to_ascii_lowercase();
    let stem = stem.trim_end_matches(".cmd").trim_end_matches(".exe").trim_end_matches(".bat");
    if matches!(stem, "npx" | "node" | "npm") {
        format!(
            "Node.js was not found (`{prog}` is needed to start `{command_line}`). Install Node.js (LTS) from https://nodejs.org, restart OpenMultiPhysics, and try again. The Info tab (ⓘ) of the assistant window has the steps"
        )
    } else {
        format!(
            "cannot find `{prog}`. Install it or enter its full path as the agent command in Settings; see the Info tab (ⓘ) for the setup steps"
        )
    }
}

/// How a request ended.
enum Pump {
    Done(Json),
    Rpc(Json),
    Cancelled,
    Dead(String),
    Timeout,
}

/// What a turn has shown so far, and the answers to the agent's requests.
struct Run<'a> {
    tx: &'a Sender<Event>,
    wake: &'a dyn Fn(),
    /// message text received and not yet shown
    text: String,
    /// thought text accumulated since the last reasoning trace entry
    thought: String,
    /// assistant reply text accumulated across this prompt turn for trace final summary
    reply_text: String,
    /// active durable trace ID for this prompt turn (if any)
    trace_id: Option<String>,
    tools: HashMap<String, Tool>,
    status: &'static str,
}

struct Tool {
    name: String,
    args: Json,
    /// every name and title the agent gave the call (for the permission check)
    ident: String,
    shown: bool,
    done: bool,
}

impl<'a> Run<'a> {
    fn emit(&self, e: Event) {
        let _ = self.tx.send(e);
        (self.wake)();
    }

    fn status(&mut self, s: &'static str) {
        if self.status != s {
            self.status = s;
            self.emit(Event::Status(s.into()));
        }
    }

    /// Flushes accumulated agent thought chunks into the active trace as a reasoning step.
    fn flush_thought(&mut self) {
        let raw = std::mem::take(&mut self.thought);
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Some(tid) = self.trace_id.as_deref() {
            let detail = clip(trimmed, 2000);
            let _ = trace::update_trace(tid, |t| {
                t.add_step(TraceStepKind::Reasoning, "Agent reasoning", detail, None, None, None, None, None);
            });
        }
    }

    /// Shows the text received so far as an assistant turn (with `calls` as its tool calls).
    fn flush(&mut self, calls: Vec<ToolCall>) {
        self.flush_thought();
        let text = std::mem::take(&mut self.text).trim().to_string();
        if !text.is_empty() {
            if !self.reply_text.is_empty() {
                self.reply_text.push('\n');
            }
            self.reply_text.push_str(&text);
        }
        if !text.is_empty() || !calls.is_empty() {
            self.emit(Event::Turn(Turn::Assistant { text, calls, blocks: vec![] }));
        }
    }

    fn show_call(&mut self, id: &str) {
        let Some(t) = self.tools.get_mut(id) else { return };
        if t.shown {
            return;
        }
        t.shown = true;
        let call = ToolCall {
            id: id.to_string(),
            name: t.name.clone(),
            args: if t.args.is_object() { t.args.clone() } else { json!({}) },
        };
        self.flush(vec![call]);
    }

    /// A `session/update` notification.
    fn update(&mut self, u: &Json) {
        match u["sessionUpdate"].as_str() {
            Some("agent_message_chunk") => {
                if let Some(t) = u["content"]["text"].as_str() {
                    self.text.push_str(t);
                }
                self.status("writing…");
            }
            Some("agent_thought_chunk") => {
                if let Some(t) = u["content"]["text"].as_str()
                    && self.thought.len() < 4000
                {
                    self.thought.push_str(t);
                }
                self.status("thinking…");
            }
            Some("plan") => {
                let steps: Vec<PlanStep> = u["entries"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|e| {
                        let title = e["content"].as_str().or_else(|| e["title"].as_str())?.trim();
                        if title.is_empty() {
                            return None;
                        }
                        let status = e["status"].as_str().map(PlanStatus::parse).unwrap_or(PlanStatus::Pending);
                        let note = e["note"].as_str().map(str::trim).unwrap_or("").to_string();
                        Some(PlanStep { title: title.to_string(), status, note })
                    })
                    .collect();
                if !steps.is_empty() {
                    self.emit(Event::Plan(steps.clone()));
                    if let Some(tid) = self.trace_id.as_deref() {
                        let _ = trace::update_trace(tid, |t| t.set_plan(steps));
                    }
                }
            }
            Some("tool_call") | Some("tool_call_update") => {
                let Some(id) = u["toolCallId"].as_str() else { return };
                let t = self.tools.entry(id.to_string()).or_insert_with(|| Tool {
                    name: String::new(),
                    args: json!({}),
                    ident: String::new(),
                    shown: false,
                    done: false,
                });
                let ident = identity(u);
                if !ident.is_empty() && !t.ident.contains(&ident) {
                    t.ident += " ";
                    t.ident += &ident;
                }
                if let Some(n) = tool_name(u) {
                    t.name = n;
                }
                if !u["rawInput"].is_null() && !t.shown {
                    t.args = u["rawInput"].clone();
                }
                let has_args = t.args.as_object().is_some_and(|o| !o.is_empty());
                let status = u["status"].as_str().unwrap_or("");
                let finished = matches!(status, "completed" | "failed");
                // shown once the arguments are known (they can follow the first message)
                if has_args || finished || status == "in_progress" {
                    self.show_call(id);
                }
                if finished {
                    let Some(t) = self.tools.get_mut(id) else { return };
                    if !t.done {
                        t.done = true;
                        let name = t.name.clone();
                        let content = content_text(u);
                        self.emit(Event::Turn(Turn::Tool {
                            id: id.to_string(),
                            name,
                            content,
                            is_error: status == "failed",
                        }));
                    }
                } else {
                    let name = self.tools.get(id).map(|t| t.name.clone()).unwrap_or_default();
                    self.emit(Event::Status(format!("running {name}…")));
                    self.status = "";
                }
            }
            _ => {}
        }
    }

    /// A request from the agent.
    fn request(&mut self, method: &str, params: &Json) -> Result<Json, (i64, String)> {
        if method != "session/request_permission" {
            return Err((-32601, format!("method not supported: {method}")));
        }
        let id = params["toolCall"]["toolCallId"].as_str().unwrap_or("");
        let mut ident = identity(&params["toolCall"]);
        if let Some(t) = self.tools.get(id) {
            ident += " ";
            ident += &t.ident;
        }
        let allowed = ident.to_lowercase().contains(MCP_NAME)
            || is_mcp_wrapper_for(&params["toolCall"], MCP_NAME)
            || reads_attachment(&params["toolCall"]);
        let options = params["options"].as_array().cloned().unwrap_or_default();
        let pick = |kinds: &[&str]| {
            kinds
                .iter()
                .find_map(|k| options.iter().find(|o| o["kind"] == *k))
                .and_then(|o| o["optionId"].as_str().map(str::to_string))
        };
        let chosen =
            if allowed { pick(&["allow_once", "allow_always"]) } else { pick(&["reject_once", "reject_always"]) };
        if !allowed {
            let title = params["toolCall"]["title"]
                .as_str()
                .or_else(|| self.tools.get(id).map(|t| t.name.as_str()))
                .unwrap_or("a tool")
                .to_string();
            let note = format!("blocked: the agent asked to use {title}; only OpenMultiPhysics tools are allowed here");
            if let Some(tid) = self.trace_id.as_deref() {
                let n = note.clone();
                let _ = trace::update_trace(tid, |t| {
                    t.add_step(TraceStepKind::Note, "Blocked non-OMP tool", n, None, None, Some(false), None, None);
                });
            }
            self.emit(Event::Turn(Turn::Note(note)));
        }
        Ok(match chosen {
            Some(o) => json!({"outcome": {"outcome": "selected", "optionId": o}}),
            None => json!({"outcome": {"outcome": "cancelled"}}),
        })
    }
}

/// Whether a generic MCP-call wrapper targets `server` (e.g. `call_mcp_tool` with `ServerName`).
fn is_mcp_wrapper_for(call: &Json, server: &str) -> bool {
    ["ServerName", "serverName", "server_name"]
        .iter()
        .filter_map(|k| call["rawInput"][*k].as_str())
        .any(|s| s.eq_ignore_ascii_case(server))
}

/// A permission request to read only files of [`attach_dir`] (the files attached to a message).
fn reads_attachment(call: &Json) -> bool {
    reads_only_in(call, &attach_dir())
}

/// Every path the request names (`locations` and the `rawInput` path keys together) must be an
/// absolute path that exists and, with symbolic links and `..` resolved, lies inside `dir`.
fn reads_only_in(call: &Json, dir: &std::path::Path) -> bool {
    if call["kind"] != "read" {
        return false;
    }
    let mut paths: Vec<&str> =
        call["locations"].as_array().into_iter().flatten().filter_map(|l| l["path"].as_str()).collect();
    paths.extend(["file_path", "path"].iter().filter_map(|k| call["rawInput"][*k].as_str()));
    let Ok(root) = dir.canonicalize() else { return false };
    !paths.is_empty()
        && paths.iter().all(|p| {
            let p = std::path::Path::new(p);
            p.is_absolute() && p.canonicalize().is_ok_and(|c| c.starts_with(&root))
        })
}

/// `file:` URI of an absolute path (spaces and other reserved characters percent-encoded).
/// Strips Windows verbatim prefixes (`\\?\`, `\\?\UNC\`) before encoding.
fn file_uri(p: &std::path::Path) -> String {
    let raw = p.to_string_lossy();
    let s = if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        format!("//{rest}").replace('\\', "/")
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        rest.replace('\\', "/")
    } else {
        raw.replace('\\', "/")
    };
    let mut out = String::from(if s.starts_with('/') { "file://" } else { "file:///" });
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"/:-_.~".contains(&b) {
            out.push(b as char);
        } else {
            out += &format!("%{b:02X}");
        }
    }
    out
}

/// The content blocks of a prompt: the attachments, then the text. Images go inline when the
/// agent takes them and other files as embedded resources when it takes those; the rest are
/// saved files sent as resource links, with their paths added to `text`. Models only get a note
/// with their saved path (for `open_model`).
fn prompt_blocks(
    attachments: &[Attachment],
    image_ok: bool,
    embedded_ok: bool,
    text: String,
) -> Result<Vec<Json>, String> {
    prompt_blocks_in(attachments, image_ok, embedded_ok, text, &attach_dir())
}

fn prompt_blocks_in(
    attachments: &[Attachment],
    image_ok: bool,
    embedded_ok: bool,
    text: String,
    dir: &std::path::Path,
) -> Result<Vec<Json>, String> {
    let mut blocks: Vec<Json> = vec![];
    let mut text = text;
    let mut linked: Vec<String> = vec![];
    for a in attachments {
        match a {
            Attachment::Image(i) if image_ok => {
                blocks.push(json!({"type": "image", "data": i.base64(), "mimeType": i.mime}))
            }
            Attachment::File(f) if f.kind == FileKind::Model => text += &format!("\n\n{}", f.as_text_in(dir)),
            Attachment::File(f) if matches!(f.kind, FileKind::Cad | FileKind::Mesh) => {
                let path = f.save(dir)?;
                let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                blocks.push(json!({"type": "resource_link", "uri": file_uri(&path), "name": name, "mimeType": f.mime}));
                text += &format!("\n\n{}", f.as_text_in(dir));
            }
            Attachment::File(f) if embedded_ok => {
                let path = f.save(dir)?;
                let mut res = json!({"uri": file_uri(&path), "mimeType": f.mime});
                match f.text() {
                    Some(t) => res["text"] = json!(t),
                    None => res["blob"] = json!(f.base64()),
                }
                blocks.push(json!({"type": "resource", "resource": res}));
            }
            other => {
                let path = other.save(dir)?;
                let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                let mime = match other {
                    Attachment::Image(i) => i.mime.to_string(),
                    Attachment::File(f) => f.mime.clone(),
                };
                blocks.push(json!({"type": "resource_link", "uri": file_uri(&path), "name": name, "mimeType": mime}));
                linked.push(path.display().to_string());
            }
        }
    }
    if !linked.is_empty() {
        text += &format!(
            "\n\n(The user attached {} file(s) that this agent cannot receive inline; read them with your file-reading tool: {}.)",
            linked.len(),
            linked.join(", ")
        );
    }
    blocks.push(json!({"type": "text", "text": text}));
    Ok(blocks)
}

/// Every name the agent gave a tool call, in one string.
fn identity(u: &Json) -> String {
    [
        &u["name"],
        &u["title"],
        &u["_meta"]["claudeCode"]["toolName"],
        &u["_meta"]["toolName"],
        &u["_meta"]["mcp"]["serverName"],
    ]
    .iter()
    .filter_map(|v| v.as_str())
    .collect::<Vec<_>>()
    .join(" ")
}

/// The tool's own name for the chat: `mcp__openmultiphysics__add_component`,
/// `mcp_openmultiphysics_add_component`, `openmultiphysics:add_component` or
/// `openmultiphysics/add_component` → `add_component`.
fn tool_name(u: &Json) -> Option<String> {
    let raw = [&u["_meta"]["claudeCode"]["toolName"], &u["_meta"]["toolName"], &u["name"], &u["title"]]
        .into_iter()
        .find_map(|v| v.as_str().filter(|s| !s.trim().is_empty()))?;
    let lower = raw.to_ascii_lowercase();
    let s = if let Some(r) = raw.strip_prefix("mcp__") {
        r.rsplit("__").next().unwrap_or(r)
    } else if let Some(rest) = lower.strip_prefix(&format!("mcp_{MCP_NAME}_")) {
        &raw[raw.len() - rest.len()..]
    } else if let Some((server, tool)) = raw.split_once(':')
        && server.to_lowercase().contains(MCP_NAME)
    {
        tool.trim()
    } else if let Some((server, tool)) = raw.split_once('/')
        && server.to_lowercase().contains(MCP_NAME)
    {
        tool.trim()
    } else if let Some((server, tool)) = raw.split_once("__")
        && server.to_lowercase().contains(MCP_NAME)
    {
        tool.trim()
    } else {
        raw
    };
    Some(s.to_string())
}

/// The text of a tool call's result.
fn content_text(u: &Json) -> String {
    let mut parts: Vec<String> = vec![];
    for c in u["content"].as_array().into_iter().flatten() {
        match c["type"].as_str() {
            Some("content") => {
                if let Some(t) = c["content"]["text"].as_str() {
                    parts.push(t.to_string());
                }
            }
            Some("diff") => parts.push(format!("diff of {}", c["path"].as_str().unwrap_or("a file"))),
            _ => {}
        }
    }
    if parts.is_empty() {
        match &u["rawOutput"] {
            Json::Null => {}
            Json::String(s) => parts.push(s.clone()),
            other => parts.push(other.to_string()),
        }
    }
    parts.join("\n")
}

fn rpc_message(e: &Json) -> String {
    let m = e["message"].as_str().unwrap_or("error");
    match e["data"].as_str().or_else(|| e["data"]["details"].as_str()) {
        Some(d) if !d.is_empty() => format!("{m}: {d}"),
        _ => m.to_string(),
    }
}

/// Runs `omp-mcp --version` (`args` first: `omp-cli mcp --version` in a build tree) once per binary build before ACP
/// `session/new`, so OS first-launch verification and dynamic library loading finish before the ACP server's MCP
/// preload deadline.
fn prewarm_mcp_exe(exe: &str, args: &[String], cancel: &AtomicBool) {
    static WARMED: OnceLock<Mutex<Option<(String, Option<SystemTime>)>>> = OnceLock::new();
    let mtime = std::fs::metadata(exe).and_then(|m| m.modified()).ok();
    let key = (exe.to_string(), mtime);
    let slot = WARMED.get_or_init(|| Mutex::new(None));
    if slot.lock().ok().is_some_and(|g| g.as_ref() == Some(&key)) {
        return;
    }
    let Some(path) = config::find_exe(exe) else { return };
    let version_args: Vec<String> = args.iter().cloned().chain(["--version".to_string()]).collect();
    let Ok(mut cmd) = config::command(&path, &version_args) else { return };
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    let Ok(mut child) = cmd.spawn() else { return };
    let start = Instant::now();
    let mut finished = false;
    while start.elapsed() < Duration::from_secs(20) {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return;
        }
        match child.try_wait() {
            Ok(Some(_)) => {
                finished = true;
                break;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(_) => break,
        }
    }
    if !finished {
        let _ = child.kill();
        let _ = child.wait();
    } else if let Ok(mut g) = slot.lock() {
        *g = Some(key);
    }
}

impl Conn {
    /// Starts the agent process.
    fn start(cfg: &AcpCfg, key: String) -> Result<Conn, String> {
        let argv = cfg.argv();
        let prog = argv.first().ok_or("no agent command is set (Settings)")?;
        let exe = config::find_exe(prog).ok_or_else(|| not_found(prog, &cfg.command_line()))?;
        let dir = config::config_dir().join("acp");
        let _ = std::fs::create_dir_all(&dir);
        // on Windows a .cmd / .bat (npx, …) runs through cmd.exe, and no console window opens
        let mut cmd =
            config::command(&exe, &argv[1..]).map_err(|e| format!("cannot start `{}`: {e}", cfg.command_line()))?;
        if cfg.agent == AcpAgent::Claude
            && let Some(t) = cfg.thinking_tokens
        {
            cmd.env("MAX_THINKING_TOKENS", t.to_string());
        }
        cmd.current_dir(&dir)
            .env("PATH", config::child_path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        // own process group, so that closing the agent ends everything it started (node, the agent, omp-mcp)
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        // the agent starts `omp-mcp` itself: a multi-call mode of this process must not reach it
        cmd.env_remove("OMP_MULTICALL");
        if cfg.account_only {
            for v in cfg.agent.key_env_vars() {
                cmd.env_remove(v);
            }
        }
        let mut child =
            cmd.spawn().map_err(|e| format!("cannot start `{}` ({}): {e}", cfg.command_line(), exe.display()))?;
        #[cfg(unix)]
        remember_group(child.id());
        let (Some(stdin), Some(stdout), Some(stderr)) = (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            let _ = child.kill();
            return Err("cannot connect to the agent's input and output".into());
        };
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if let Ok(v) = serde_json::from_str::<Json>(line.trim())
                    && tx.send(v).is_err()
                {
                    break;
                }
            }
        });
        let log = Arc::new(Mutex::new(String::new()));
        let log2 = log.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines() {
                let Ok(line) = line else { break };
                if let Ok(mut l) = log2.lock() {
                    l.push_str(&line);
                    l.push('\n');
                    if l.len() > 4000 {
                        let cut = l.len() - 3000;
                        let cut = (cut..l.len()).find(|i| l.is_char_boundary(*i)).unwrap_or(l.len());
                        l.drain(..cut);
                    }
                }
            }
        });
        Ok(Conn {
            child,
            stdin,
            rx,
            stderr: log,
            next_id: 1,
            session_id: String::new(),
            key,
            auth_methods: vec![],
            image_ok: false,
            embedded_ok: false,
            instructed: false,
            agent: cfg.agent,
            options: vec![],
            set_model: false,
        })
    }

    fn send(&mut self, v: &Json) -> Result<(), String> {
        let mut line = v.to_string();
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("cannot write to the agent: {e}"))
    }

    fn dead(&mut self) -> String {
        std::thread::sleep(Duration::from_millis(150));
        let tail = self.stderr.lock().map(|l| l.trim().to_string()).unwrap_or_default();
        let status = self.child.try_wait().ok().flatten().map(|s| format!(" ({s})")).unwrap_or_default();
        if tail.is_empty() {
            format!("the agent process ended unexpectedly{status}")
        } else {
            format!("the agent process ended unexpectedly{status}: {}", clip(&tail, 600))
        }
    }

    /// Sends a request and handles what the agent sends until its answer comes.
    fn call(
        &mut self,
        method: &str,
        params: Json,
        run: &mut Run,
        cancel: &AtomicBool,
        timeout: Option<Duration>,
    ) -> Pump {
        let id = self.next_id;
        self.next_id += 1;
        if let Err(e) = self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})) {
            return Pump::Dead(e);
        }
        let start = Instant::now();
        let mut cancel_sent: Option<Instant> = None;
        loop {
            if cancel.load(Ordering::Relaxed) {
                match cancel_sent {
                    None => {
                        if self.session_id.is_empty() {
                            return Pump::Cancelled;
                        }
                        let sid = self.session_id.clone();
                        let _ = self
                            .send(&json!({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": sid}}));
                        cancel_sent = Some(Instant::now());
                    }
                    // the agent should answer the cancelled prompt soon; if not, it is killed
                    Some(t) if t.elapsed() > Duration::from_secs(4) => return Pump::Cancelled,
                    _ => {}
                }
            }
            if let Some(t) = timeout
                && start.elapsed() > t
            {
                return Pump::Timeout;
            }
            match self.rx.recv_timeout(Duration::from_millis(100)) {
                Ok(m) => {
                    if let Some(meth) = m["method"].as_str() {
                        if m.get("id").is_some_and(|i| !i.is_null()) {
                            let reply = match run.request(meth, &m["params"]) {
                                Ok(r) => json!({"jsonrpc": "2.0", "id": m["id"], "result": r}),
                                Err((code, msg)) => {
                                    json!({"jsonrpc": "2.0", "id": m["id"], "error": {"code": code, "message": msg}})
                                }
                            };
                            if let Err(e) = self.send(&reply) {
                                return Pump::Dead(e);
                            }
                        } else if meth == "session/update"
                            && m["params"]["update"]["sessionUpdate"] == "config_option_update"
                        {
                            self.options = config_options(&m["params"]["update"]["configOptions"]);
                            run.emit(Event::Options(self.agent, self.options.clone()));
                        } else if meth == "session/update" {
                            run.update(&m["params"]["update"]);
                        }
                    } else if m["id"] == json!(id) {
                        return if m.get("error").is_some() {
                            Pump::Rpc(m["error"].clone())
                        } else {
                            Pump::Done(m["result"].clone())
                        };
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Pump::Dead(self.dead()),
            }
        }
    }

    /// Starts the agent, initializes the protocol and opens a session with `omp-mcp`.
    fn open(cfg: &AcpCfg, key: String, run: &mut Run, cancel: &AtomicBool) -> Result<Conn, String> {
        run.status("starting the agent…");
        let mut c = Conn::start(cfg, key)?;
        let init = json!({"protocolVersion": 1, "clientCapabilities": {}, "clientInfo": {"name": "openmultiphysics", "title": "OpenMultiPhysics", "version": crate::VERSION}});
        let r = c.call("initialize", init, run, cancel, Some(Duration::from_secs(120)));
        let r = c.finish(r, cfg)?;
        c.image_ok = r["agentCapabilities"]["promptCapabilities"]["image"].as_bool().unwrap_or(false);
        c.embedded_ok = r["agentCapabilities"]["promptCapabilities"]["embeddedContext"].as_bool().unwrap_or(false);
        c.auth_methods = r["authMethods"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|m| m["id"].as_str().map(str::to_string))
            .collect();
        let setup::McpCommand { exe: mcp_exe, args: mut mcp_args } = setup::mcp_command();
        prewarm_mcp_exe(&mcp_exe, &mcp_args, cancel);
        // Antigravity ACP has a ~16 KB eager-tool budget and does not enable lazy tools from
        // session/new mcpServers; --compact keeps all core tools eager and exposes omp_help/omp_call.
        if cfg.agent == AcpAgent::Antigravity {
            mcp_args.push("--compact".to_string());
        }
        let params = json!({
            "cwd": config::config_dir().join("acp").display().to_string(),
            // OMP_APP_PID: omp-mcp ends itself when this app is gone, even if the agent outlives it
            "mcpServers": [{"name": MCP_NAME, "command": mcp_exe, "args": mcp_args, "env": [{"name": "OMP_CONFIG_DIR", "value": config::config_dir().display().to_string()}, {"name": "OMP_APP_PID", "value": std::process::id().to_string()}]}],
        });
        let mut r = c.call("session/new", params.clone(), run, cancel, Some(Duration::from_secs(60)));
        // not signed in yet: let the agent use an account login it already has
        if let Pump::Rpc(e) = &r
            && e["code"] == -32000
            && let Some(m) = c.auth_methods.first().cloned()
        {
            run.status("signing in…");
            let a = c.call("authenticate", json!({"methodId": m}), run, cancel, Some(Duration::from_secs(120)));
            c.finish(a, cfg)?;
            r = c.call("session/new", params, run, cancel, Some(Duration::from_secs(60)));
        }
        let r = c.finish(r, cfg)?;
        c.session_id = r["sessionId"].as_str().ok_or("the agent did not open a session")?.to_string();
        c.options = config_options(&r["configOptions"]);
        if !c.options.iter().any(|o| o.category == "model")
            && let Some(m) = model_option(&r["models"])
        {
            c.options.insert(0, m);
            c.set_model = true;
        }
        Ok(c)
    }

    /// Sets the session options to the values picked in the settings or the defaults
    /// ([`AcpCfg::wanted`]), the model first (the
    /// thinking levels on offer can depend on it). A value the agent refuses is reported in the
    /// chat; the error is how the request ended when the agent cannot go on.
    fn apply_options(&mut self, cfg: &AcpCfg, run: &mut Run, cancel: &AtomicBool) -> Result<(), Pump> {
        let mut ids: Vec<(bool, String)> = self.options.iter().map(|o| (o.category != "model", o.id.clone())).collect();
        ids.sort();
        for (_, id) in ids {
            let Some(o) = self.options.iter().find(|o| o.id == id) else { continue };
            let Some(want) = cfg.wanted(o) else { continue };
            if o.current == want {
                continue;
            }
            let (name, legacy) = (o.name.clone(), self.set_model && o.category == "model");
            let sid = self.session_id.clone();
            let (method, params) = if legacy {
                ("session/set_model", json!({"sessionId": sid, "modelId": want}))
            } else {
                ("session/set_config_option", json!({"sessionId": sid, "configId": id, "value": want}))
            };
            match self.call(method, params, run, cancel, Some(Duration::from_secs(60))) {
                Pump::Done(r) => {
                    let mut new = config_options(&r["configOptions"]);
                    if new.is_empty() {
                        if let Some(o) = self.options.iter_mut().find(|o| o.id == id) {
                            o.current = want.clone();
                        }
                    } else {
                        // keep a model listed the older way
                        if self.set_model {
                            new.splice(0..0, self.options.iter().filter(|o| o.category == "model").cloned());
                        }
                        self.options = new;
                    }
                }
                Pump::Rpc(e) => run.emit(Event::Turn(Turn::Note(format!(
                    "error: the agent did not accept the {name} setting: {}",
                    rpc_message(&e)
                )))),
                other => return Err(other),
            }
        }
        Ok(())
    }

    /// The result of a request, or why there is none.
    fn finish(&mut self, p: Pump, cfg: &AcpCfg) -> Result<Json, String> {
        match p {
            Pump::Done(r) => Ok(r),
            Pump::Rpc(e) => {
                let auth = e["code"] == -32000 || rpc_message(&e).to_lowercase().contains("auth");
                Err(if auth {
                    format!("{} — not signed in? {}, then try again", rpc_message(&e), cfg.agent.login_hint())
                } else {
                    rpc_message(&e)
                })
            }
            Pump::Cancelled => Err(CANCELLED.into()),
            Pump::Dead(m) => Err(m),
            Pump::Timeout => Err("the agent did not answer in time".into()),
        }
    }
}

/// The model and thinking-level selectors of a `configOptions` list. Other options, such as
/// the permission mode, are left to the agent.
fn config_options(list: &Json) -> Vec<AcpOption> {
    list.as_array()
        .into_iter()
        .flatten()
        .filter_map(|o| {
            let id = o["id"].as_str()?;
            let category = o["category"].as_str().unwrap_or(id);
            if !matches!(category, "model" | "thought_level" | "effort" | "reasoning_effort") {
                return None;
            }
            // the values may be listed in groups
            let values: Vec<(String, String)> = o["options"]
                .as_array()?
                .iter()
                .flat_map(|v| v["options"].as_array().map(|g| g.iter().collect::<Vec<_>>()).unwrap_or_else(|| vec![v]))
                .filter_map(|v| {
                    let value = v["value"].as_str()?;
                    Some((value.to_string(), v["name"].as_str().unwrap_or(value).to_string()))
                })
                .collect();
            Some(AcpOption {
                id: id.into(),
                name: o["name"].as_str().unwrap_or(id).into(),
                category: category.into(),
                current: o["currentValue"].as_str().unwrap_or("").into(),
                values,
            })
        })
        .collect()
}

/// The model selector of a session's `models` state (agents without `configOptions`).
fn model_option(models: &Json) -> Option<AcpOption> {
    let values: Vec<(String, String)> = models["availableModels"]
        .as_array()?
        .iter()
        .filter_map(|m| {
            let id = m["modelId"].as_str()?;
            Some((id.to_string(), m["name"].as_str().unwrap_or(id).to_string()))
        })
        .collect();
    Some(AcpOption {
        id: "model".into(),
        name: "Model".into(),
        category: "model".into(),
        current: models["currentModelId"].as_str().unwrap_or("").into(),
        values,
    })
}

/// Starts the agent (unless it runs already) to learn which models and thinking levels it
/// offers, and keeps it for the next message.
pub fn connect(settings: &Settings, slot: &Slot, cancel: &Arc<AtomicBool>, tx: &Sender<Event>, wake: &dyn Fn()) {
    let cfg = &settings.acp;
    let key = cfg.process_key();
    let mut run = Run {
        tx,
        wake,
        text: String::new(),
        thought: String::new(),
        reply_text: String::new(),
        trace_id: None,
        tools: HashMap::new(),
        status: "",
    };
    let conn = slot.lock().ok().and_then(|mut g| g.take()).filter(|c| c.key == key);
    let opened = match conn {
        Some(c) => Ok(c),
        None => Conn::open(cfg, key, &mut run, cancel),
    };
    let result = opened.and_then(|mut c| {
        if let Err(p) = c.apply_options(cfg, &mut run, cancel) {
            c.finish(p, cfg)?;
        }
        run.emit(Event::Options(c.agent, c.options.clone()));
        if c.options.is_empty() {
            run.emit(Event::Turn(Turn::Note(format!("{} offers no model or thinking options", cfg.agent.label()))));
        }
        if !cancel.load(Ordering::Relaxed)
            && let Ok(mut g) = slot.lock()
        {
            *g = Some(c);
        }
        Ok(())
    });
    match result {
        Ok(()) => run.emit(Event::Done),
        Err(e) if e == CANCELLED => {}
        Err(e) => run.emit(Event::Failed(e)),
    }
}

/// The earlier conversation as text, for an agent that starts without it.
fn transcript(history: &[Turn]) -> String {
    let lines: Vec<String> = history
        .iter()
        .filter_map(|t| match t {
            Turn::User { text, attachments } if attachments.is_empty() => Some(format!("User: {}", clip(text, 1500))),
            Turn::User { text, attachments } => Some(format!(
                "User: {} [attached: {}]",
                clip(text, 1500),
                attachments.iter().map(|a| a.name()).collect::<Vec<_>>().join(", ")
            )),
            Turn::Assistant { text, .. } if !text.is_empty() => Some(format!("Assistant: {}", clip(text, 1500))),
            _ => None,
        })
        .collect();
    lines[lines.len().saturating_sub(10)..].join("\n")
}

/// One user message through the agent. `history` ends with the message; everything new is
/// reported through `tx` and `wake`. `trace_id`, when given, resumes recording into an existing
/// durable agent trace.
pub fn run(
    settings: &Settings,
    history: &[Turn],
    slot: &Slot,
    cancel: &Arc<AtomicBool>,
    tx: &Sender<Event>,
    wake: &dyn Fn(),
    trace_id: Option<String>,
) {
    let cfg = &settings.acp;
    let Some(Turn::User { text: user, attachments }) = history.last() else { return };
    let key = cfg.process_key();

    let provider_label = format!("ACP ({})", cfg.agent.label());
    let dir = trace::traces_dir();
    let tid = match trace_id.filter(|id| trace::load_trace(&dir, id).is_ok()) {
        Some(existing_id) => {
            let user_owned = user.clone();
            let _ = trace::update_trace(&existing_id, |t| {
                t.status = TraceStatus::Active;
                let clipped_prompt = clip(user_owned.trim(), 2000);
                let has_activity = t.steps.iter().any(|s| {
                    matches!(s.kind, TraceStepKind::AssistantReply | TraceStepKind::ToolCall | TraceStepKind::Run)
                });
                let has_other_prompt =
                    t.steps.iter().any(|s| s.kind == TraceStepKind::Prompt && s.detail != clipped_prompt);
                if !clipped_prompt.is_empty() && (has_activity || has_other_prompt) {
                    t.add_step(TraceStepKind::Prompt, "Follow-up prompt", clipped_prompt, None, None, None, None, None);
                }
            });
            existing_id
        }
        None => {
            let t = AgentTrace::new(user, &provider_label, None);
            let id = t.id.clone();
            let _ = trace::save_trace(&dir, &t);
            id
        }
    };

    let mut run = Run {
        tx,
        wake,
        text: String::new(),
        thought: String::new(),
        reply_text: String::new(),
        trace_id: Some(tid.clone()),
        tools: HashMap::new(),
        status: "",
    };
    run.emit(Event::Trace(tid.clone()));

    let tx_plan = Mutex::new(tx.clone());
    let _global_guard = trace::enter_global_trace(
        tid.clone(),
        Some(Arc::new(move |steps| {
            if let Ok(sender) = tx_plan.lock() {
                let _ = sender.send(Event::Plan(steps));
            }
        })),
    );

    // the agent of the conversation so far, unless the settings changed
    let mut conn = slot.lock().ok().and_then(|mut g| g.take()).filter(|c| c.key == key);
    let mut reused = conn.is_some();
    loop {
        let mut c = match conn.take() {
            Some(c) => c,
            None => match Conn::open(cfg, key.clone(), &mut run, cancel) {
                Ok(c) => c,
                Err(e) => {
                    if e == CANCELLED {
                        let _ = trace::update_trace(&tid, |t| t.finish(TraceStatus::Stopped, None));
                    } else {
                        let _ = trace::update_trace(&tid, |t| {
                            t.record_problem("acp_error", None, clip(&e, 160), clip(&e, 600));
                            t.finish(TraceStatus::Failed, Some(&e));
                        });
                        run.emit(Event::Failed(e));
                    }
                    return;
                }
            },
        };
        match c.apply_options(cfg, &mut run, cancel) {
            Ok(()) => run.emit(Event::Options(c.agent, c.options.clone())),
            // the process of an earlier message is gone: start another
            Err(Pump::Dead(_)) if reused => {
                reused = false;
                continue;
            }
            Err(p) => {
                if let Err(e) = c.finish(p, cfg) {
                    if e == CANCELLED {
                        let _ = trace::update_trace(&tid, |t| t.finish(TraceStatus::Stopped, None));
                    } else {
                        let _ = trace::update_trace(&tid, |t| {
                            t.record_problem("acp_error", None, clip(&e, 160), clip(&e, 600));
                            t.finish(TraceStatus::Failed, Some(&e));
                        });
                        run.emit(Event::Failed(e));
                    }
                }
                return;
            }
        }
        let mut prompt = String::new();
        if !c.instructed {
            prompt += super::prompt::SYSTEM_PROMPT;
            prompt += "\n\n";
            let before = transcript(&history[..history.len() - 1]);
            if !before.is_empty() {
                prompt += &format!("The conversation so far:\n{before}\n\n");
            }
            prompt += "The user's message:\n";
        }
        prompt += user;
        c.instructed = true;
        run.status("thinking…");
        let sid = c.session_id.clone();
        let blocks = match prompt_blocks(attachments, c.image_ok, c.embedded_ok, prompt) {
            Ok(b) => b,
            Err(e) => {
                let _ = trace::update_trace(&tid, |t| {
                    t.record_problem("acp_error", None, clip(&e, 160), clip(&e, 600));
                    t.finish(TraceStatus::Failed, Some(&e));
                });
                return run.emit(Event::Failed(e));
            }
        };
        let r = c.call("session/prompt", json!({"sessionId": sid, "prompt": blocks}), &mut run, cancel, None);
        let outcome = match r {
            // the process of an earlier message is gone: start another and send the message again
            Pump::Dead(_) if reused => {
                reused = false;
                continue;
            }
            Pump::Done(v) => {
                run.flush(vec![]);
                match v["stopReason"].as_str() {
                    Some("cancelled") => None,
                    Some("max_tokens") => Some(Err("the agent stopped at its token limit".to_string())),
                    Some("max_turn_requests") => {
                        Some(Err("the agent stopped after too many steps; ask it to continue".to_string()))
                    }
                    Some("refusal") => Some(Err("the agent declined to continue".to_string())),
                    _ => Some(Ok(())),
                }
            }
            other => {
                run.flush(vec![]);
                match c.finish(other, cfg) {
                    Err(e) if e == CANCELLED => None,
                    Err(e) => Some(Err(e)),
                    Ok(_) => Some(Ok(())),
                }
            }
        };
        run.flush_thought();
        // the process keeps the conversation: leave it for the next message unless stopped
        let keep = matches!(outcome, Some(Ok(()))) && !cancel.load(Ordering::Relaxed);
        if keep && let Ok(mut g) = slot.lock() {
            *g = Some(c);
        }
        let final_reply = run.reply_text.trim().to_string();
        match outcome {
            Some(Ok(())) => {
                let _ = trace::update_trace(&tid, |t| {
                    if !final_reply.is_empty() {
                        t.add_step(
                            TraceStepKind::AssistantReply,
                            "Assistant reply",
                            clip(&final_reply, 2000),
                            None,
                            None,
                            Some(true),
                            None,
                            None,
                        );
                    }
                    t.finish(TraceStatus::Completed, if final_reply.is_empty() { None } else { Some(&final_reply) });
                });
                run.emit(Event::Done);
            }
            Some(Err(e)) => {
                let _ = trace::update_trace(&tid, |t| {
                    t.record_problem("acp_error", None, clip(&e, 160), clip(&e, 600));
                    t.finish(TraceStatus::Failed, Some(&e));
                });
                run.emit(Event::Failed(e));
            }
            None => {
                let _ = trace::update_trace(&tid, |t| t.finish(TraceStatus::Stopped, None));
            }
        }
        return;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attachments_inline_embedded_or_as_files() {
        use crate::mcp::attach::{File, Image};
        let dir = std::env::temp_dir().join(format!("omp_acp_attach_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let img = Attachment::Image(Image::from_rgba(4, 4, vec![255; 64]).unwrap());
        let b = prompt_blocks_in(std::slice::from_ref(&img), true, false, "hi".into(), &dir).unwrap();
        assert_eq!(b.len(), 2);
        assert_eq!(b[0]["type"], "image");
        assert_eq!(b[0]["mimeType"], "image/png");
        assert_eq!(b[1]["text"], "hi");
        assert_eq!(prompt_blocks_in(&[], false, false, "hi".into(), &dir).unwrap().len(), 1);
        // a text file embedded as a text resource, a binary one as a blob
        let t = Attachment::File(File::new_in("a.csv", b"x,y\n".to_vec(), &dir).unwrap());
        let b = prompt_blocks_in(std::slice::from_ref(&t), false, true, "hi".into(), &dir).unwrap();
        assert_eq!(b[0]["type"], "resource");
        assert_eq!(b[0]["resource"]["text"], "x,y\n");
        assert!(b[0]["resource"]["uri"].as_str().unwrap().starts_with("file://"));
        let bin = Attachment::File(File::new_in("a.bin", vec![0, 1, 2], &dir).unwrap());
        let b = prompt_blocks_in(std::slice::from_ref(&bin), false, true, "hi".into(), &dir).unwrap();
        assert_eq!(b[0]["resource"]["blob"], "AAEC");
        // without embedded content: a resource link, and its path in the text
        let b = prompt_blocks_in(std::slice::from_ref(&bin), false, false, "hi".into(), &dir).unwrap();
        assert_eq!(b[0]["type"], "resource_link");
        assert!(b[1]["text"].as_str().unwrap().contains("cannot receive inline"));
        // CAD and mesh files are linked + described with import hints instead of dumped inline
        let step =
            Attachment::File(File::new_in("part.step", b"ISO-10303-21;\nEND-ISO-10303-21;\n".to_vec(), &dir).unwrap());
        let b = prompt_blocks_in(std::slice::from_ref(&step), false, true, "import this".into(), &dir).unwrap();
        assert_eq!(b[0]["type"], "resource_link");
        assert_eq!(b[0]["mimeType"], "model/step");
        assert!(b[1]["text"].as_str().unwrap().contains("cad_import_assembly"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_uri_encodes_spaces() {
        assert_eq!(file_uri(std::path::Path::new("/Users/a b/c.png")), "file:///Users/a%20b/c.png");
    }

    #[test]
    fn only_attachments_may_be_read() {
        let base = std::env::temp_dir().join(format!("omp_acp_perm_{}", std::process::id()));
        let dir = base.join("attachments");
        std::fs::create_dir_all(&dir).unwrap();
        let inside = dir.join("a.png");
        let outside = base.join("secret.txt");
        std::fs::write(&inside, b"x").unwrap();
        std::fs::write(&outside, b"y").unwrap();
        let read = |locs: &[&std::path::Path], raw: Option<&std::path::Path>| {
            let mut c = json!({"kind": "read", "locations": locs.iter().map(|p| json!({"path": p.display().to_string()})).collect::<Vec<_>>()});
            if let Some(r) = raw {
                c["rawInput"] = json!({"file_path": r.display().to_string()});
            }
            reads_only_in(&c, &dir)
        };
        assert!(read(&[&inside], None));
        assert!(read(&[&inside], Some(&inside)));
        assert!(!read(&[&outside], None));
        // a path that climbs out of the folder
        assert!(!read(&[&dir.join("..").join("secret.txt")], None));
        // one good location does not excuse a bad raw input
        assert!(!read(&[&inside], Some(&outside)));
        // a path that does not exist, no paths, relative paths, other kinds of request
        assert!(!read(&[&dir.join("missing.png")], None));
        assert!(!read(&[], None));
        assert!(!reads_only_in(&json!({"kind": "read", "rawInput": {"path": "a.png"}}), &dir));
        assert!(!reads_only_in(&json!({"kind": "edit", "locations": [{"path": inside.display().to_string()}]}), &dir));
        #[cfg(unix)]
        {
            // a link inside the folder that points outside it
            let link = dir.join("link.txt");
            std::os::unix::fs::symlink(&outside, &link).unwrap();
            assert!(!read(&[&link], None));
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn missing_node_points_to_info_tab() {
        for p in ["npx", "npx.cmd", "C:\\Program Files\\nodejs\\npx.cmd", "/usr/bin/node", "npm"] {
            let m = not_found(p, "npx -y x");
            assert!(m.contains("Node.js") && m.contains("Info tab"), "{p}: {m}");
        }
        let m = not_found("agy", "agy acp");
        assert!(m.contains("cannot find `agy`") && m.contains("Info tab"));
    }

    #[test]
    fn tool_name_strips_mcp_prefixes() {
        assert_eq!(
            tool_name(&json!({"name": "mcp__openmultiphysics__add_component"})).as_deref(),
            Some("add_component")
        );
        assert_eq!(tool_name(&json!({"name": "mcp_openmultiphysics_add_component"})).as_deref(), Some("add_component"));
        assert_eq!(tool_name(&json!({"name": "openmultiphysics:add_component"})).as_deref(), Some("add_component"));
        assert_eq!(tool_name(&json!({"name": "openmultiphysics/add_component"})).as_deref(), Some("add_component"));
        assert_eq!(tool_name(&json!({"name": "openmultiphysics__add_component"})).as_deref(), Some("add_component"));
    }
}
