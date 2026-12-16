//! The assistant's language-model side: Anthropic Messages API and OpenAI-compatible chat
//! completions (OpenAI, Ollama, LM Studio, vLLM, OpenRouter, …) with tool use, and the
//! tool-use loop that drives the tool layer on the live model.

use super::acp;
use super::attach::{Attachment, File, FileKind, clean_name, fmt_size};
use super::config::{AcpAgent, AcpOption, Provider, Settings};
use super::summary::clip;
use super::tools::{self, Access};
use super::trace::{self, AgentTrace, ModelLinkRole, PlanStep, TraceStatus, TraceStepKind};
use serde_json::{Value as Json, json};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub args: Json,
}

/// One entry of the conversation.
#[derive(Clone, Debug)]
pub enum Turn {
    /// the user's message with what is attached to it (pasted screenshots, files)
    User {
        text: String,
        attachments: Vec<Attachment>,
    },
    /// `blocks`: the reply's content as the Anthropic API sent it, kept when it has thinking
    /// blocks, which go back unchanged while the tool-use loop runs; empty otherwise
    Assistant {
        text: String,
        calls: Vec<ToolCall>,
        blocks: Vec<Json>,
    },
    Tool {
        id: String,
        name: String,
        content: String,
        is_error: bool,
    },
    /// shown to the user only (errors, "stopped")
    Note(String),
}

/// What the worker reports to the window.
pub enum Event {
    Turn(Turn),
    /// what the worker is doing now ("thinking…", "running add_component")
    Status(String),
    /// the session options an ACP agent offers now
    Options(AcpAgent, Vec<AcpOption>),
    /// updated live execution plan for the current trace
    Plan(Vec<PlanStep>),
    /// ID of the durable agent trace created or updated for this conversation
    Trace(String),
    Done,
    Failed(String),
}

struct Reply {
    text: String,
    thinking: String,
    calls: Vec<ToolCall>,
    blocks: Vec<Json>,
}

/// The conversation as the provider needs it: notes dropped, every tool call answered.
fn sanitize(h: &[Turn]) -> Vec<Turn> {
    let mut out: Vec<Turn> = vec![];
    let mut pending: Vec<(String, String)> = vec![];
    let flush = |out: &mut Vec<Turn>, pending: &mut Vec<(String, String)>| {
        for (id, name) in pending.drain(..) {
            out.push(Turn::Tool { id, name, content: "cancelled before it ran".into(), is_error: true });
        }
    };
    for t in h {
        match t {
            Turn::Note(_) => {}
            Turn::Tool { id, .. } => {
                if let Some(i) = pending.iter().position(|p| &p.0 == id) {
                    pending.remove(i);
                    out.push(t.clone());
                }
            }
            Turn::User { .. } => {
                flush(&mut out, &mut pending);
                out.push(t.clone());
            }
            Turn::Assistant { calls, text, .. } => {
                flush(&mut out, &mut pending);
                if text.is_empty() && calls.is_empty() {
                    continue;
                }
                pending = calls.iter().map(|c| (c.id.clone(), c.name.clone())).collect();
                out.push(t.clone());
            }
        }
    }
    flush(&mut out, &mut pending);
    compact(out)
}

/// Images and PDFs are sent with the latest message that has them only; earlier ones become a
/// short note in that message's text, so that a long conversation (and every step of the
/// tool-use loop) does not send them all again and run into the request size limit.
fn compact(mut h: Vec<Turn>) -> Vec<Turn> {
    let payload =
        |a: &Attachment| matches!(a, Attachment::Image(_) | Attachment::File(File { kind: FileKind::Pdf, .. }));
    let last = h.iter().rposition(|t| matches!(t, Turn::User { attachments, .. } if attachments.iter().any(payload)));
    for (i, t) in h.iter_mut().enumerate() {
        let Turn::User { text, attachments } = t else { continue };
        if Some(i) == last || !attachments.iter().any(payload) {
            continue;
        }
        let mut notes: Vec<String> = vec![];
        attachments.retain(|a| match a {
            Attachment::Image(im) => {
                notes.push(format!("image {}×{}", im.width, im.height));
                false
            }
            Attachment::File(f) if f.kind == FileKind::Pdf => {
                notes.push(format!("PDF {} ({})", clean_name(&f.name), fmt_size(f.data.len() as u64)));
                false
            }
            Attachment::File(_) => true,
        });
        *text = format!("{text}\n[sent earlier, not included again: {}]", notes.join(", "));
    }
    h
}

fn post_json(url: &str, headers: &[(&str, String)], body: &Json) -> Result<(u16, Json), String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(300)))
        .http_status_as_error(false)
        .build()
        .into();
    let mut req = agent.post(url);
    for (k, v) in headers {
        req = req.header(*k, v.as_str());
    }
    let mut resp = req.send_json(body).map_err(|e| format!("request to {url} failed: {e}"))?;
    let status = resp.status().as_u16();
    let text = resp.body_mut().read_to_string().map_err(|e| format!("reading the reply failed: {e}"))?;
    let v = serde_json::from_str(&text).unwrap_or_else(|_| json!({"raw": clip(&text, 500)}));
    Ok((status, v))
}

fn http_error(status: u16, v: &Json, key_hint: &str) -> String {
    let msg = v["error"]["message"]
        .as_str()
        .or_else(|| v["error"].as_str())
        .or_else(|| v["message"].as_str())
        .or_else(|| v["raw"].as_str())
        .unwrap_or("(no message)");
    let hint = match status {
        401 | 403 => format!(" — check the API key ({key_hint})"),
        404 => " — check the model name and the base URL".into(),
        429 => " — rate limit or quota reached; try again later".into(),
        _ => String::new(),
    };
    format!("HTTP {status}: {}{hint}", clip(msg, 600))
}

fn anthropic_messages(h: &[Turn]) -> Vec<Json> {
    let mut out: Vec<Json> = vec![];
    let turns = sanitize(h);
    // thinking blocks are replayed within the current tool-use loop only: earlier messages are
    // rebuilt without them, since `compact` may have changed the history they belong to
    let last_user = turns.iter().rposition(|t| matches!(t, Turn::User { .. }));
    for (i, t) in turns.into_iter().enumerate() {
        match t {
            Turn::User { text, attachments } => {
                if attachments.is_empty() {
                    out.push(json!({"role": "user", "content": text}));
                } else {
                    // what is attached first, then the question about it
                    let mut c: Vec<Json> = attachments
                        .iter()
                        .map(|a| match a {
                            Attachment::Image(i) => json!({"type": "image", "source": {"type": "base64", "media_type": i.mime, "data": i.base64()}}),
                            Attachment::File(f) if f.kind == FileKind::Pdf => json!({"type": "document", "title": f.name, "source": {"type": "base64", "media_type": "application/pdf", "data": f.base64()}}),
                            Attachment::File(f) => json!({"type": "text", "text": f.as_text()}),
                        })
                        .collect();
                    if !text.is_empty() {
                        c.push(json!({"type": "text", "text": text}));
                    }
                    out.push(json!({"role": "user", "content": c}));
                }
            }
            Turn::Assistant { blocks, .. } if !blocks.is_empty() && Some(i) > last_user => {
                out.push(json!({"role": "assistant", "content": blocks}))
            }
            Turn::Assistant { text, calls, .. } => {
                let mut c: Vec<Json> = vec![];
                if !text.is_empty() {
                    c.push(json!({"type": "text", "text": text}));
                }
                for call in calls {
                    c.push(json!({"type": "tool_use", "id": call.id, "name": call.name, "input": if call.args.is_object() { call.args } else { json!({}) }}));
                }
                out.push(json!({"role": "assistant", "content": c}));
            }
            Turn::Tool { id, content, is_error, .. } => {
                let block = json!({"type": "tool_result", "tool_use_id": id, "content": content, "is_error": is_error});
                // consecutive results share one user message
                if let Some(last) = out.last_mut()
                    && last["role"] == "user"
                    && let Some(a) = last["content"].as_array_mut()
                    && a.iter().all(|b| b["type"] == "tool_result")
                {
                    a.push(block);
                    continue;
                }
                out.push(json!({"role": "user", "content": [block]}));
            }
            Turn::Note(_) => {}
        }
    }
    out
}

fn anthropic(s: &Settings, h: &[Turn]) -> Result<Reply, String> {
    let key = s.api_key().ok_or_else(|| format!("no API key: {}", s.key_source()))?;
    let base = s.anthropic.base_url.trim_end_matches('/');
    let url = if base.ends_with("/v1") { format!("{base}/messages") } else { format!("{base}/v1/messages") };
    let tools: Vec<Json> = tools::tool_defs()
        .iter()
        .map(|d| json!({"name": d.name, "description": d.description, "input_schema": d.schema}))
        .collect();
    let mut body = json!({
        "model": s.anthropic.model,
        "max_tokens": s.max_tokens,
        // the tools and the system prompt are the same on every call: cache them
        "system": [{"type": "text", "text": super::prompt::SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "tools": tools,
        "messages": anthropic_messages(h),
    });
    if let Some(e) = s.effort() {
        body["output_config"] = json!({"effort": e});
        // Opus 4.5 takes an effort but no adaptive thinking
        if !s.anthropic.model.starts_with("claude-opus-4-5") {
            body["thinking"] = json!({"type": "adaptive"});
        }
    }
    let (status, v) = post_json(
        &url,
        &[("x-api-key", key), ("anthropic-version", "2023-06-01".into()), ("content-type", "application/json".into())],
        &body,
    )?;
    if status >= 400 {
        return Err(http_error(status, &v, "ANTHROPIC_API_KEY"));
    }
    let mut r = Reply { text: String::new(), thinking: String::new(), calls: vec![], blocks: vec![] };
    if let Some(a) = v["content"].as_array()
        && a.iter().any(|b| matches!(b["type"].as_str(), Some("thinking" | "redacted_thinking")))
    {
        r.blocks = a.clone();
    }
    for b in v["content"].as_array().into_iter().flatten() {
        match b["type"].as_str() {
            Some("text") => {
                if !r.text.is_empty() {
                    r.text.push('\n');
                }
                r.text += b["text"].as_str().unwrap_or("");
            }
            Some("thinking") => {
                if let Some(th) = b["thinking"].as_str().filter(|s| !s.trim().is_empty()) {
                    if !r.thinking.is_empty() {
                        r.thinking.push('\n');
                    }
                    r.thinking += th;
                }
            }
            Some("tool_use") => r.calls.push(ToolCall {
                id: b["id"].as_str().unwrap_or("").into(),
                name: b["name"].as_str().unwrap_or("").into(),
                args: b["input"].clone(),
            }),
            _ => {}
        }
    }
    if v["stop_reason"] == "max_tokens" {
        r.text += "\n[the reply was cut off at the token limit]";
    }
    Ok(r)
}

/// `pdf_ok`: the server takes PDFs as `file` content parts (OpenAI does; other servers get a note).
fn openai_messages(h: &[Turn], pdf_ok: bool) -> Vec<Json> {
    let mut out = vec![json!({"role": "system", "content": super::prompt::SYSTEM_PROMPT})];
    for t in sanitize(h) {
        match t {
            Turn::User { text, attachments } => {
                if attachments.is_empty() {
                    out.push(json!({"role": "user", "content": text}));
                } else {
                    let mut c: Vec<Json> = vec![];
                    if !text.is_empty() {
                        c.push(json!({"type": "text", "text": text}));
                    }
                    c.extend(attachments.iter().map(|a| match a {
                        Attachment::Image(i) => json!({"type": "image_url", "image_url": {"url": i.data_uri()}}),
                        Attachment::File(f) if f.kind == FileKind::Pdf && pdf_ok => json!({"type": "file", "file": {"filename": f.name, "file_data": format!("data:application/pdf;base64,{}", f.base64())}}),
                        Attachment::File(f) => json!({"type": "text", "text": f.as_text()}),
                    }));
                    out.push(json!({"role": "user", "content": c}));
                }
            }
            Turn::Assistant { text, calls, .. } => {
                let mut m = json!({"role": "assistant", "content": text});
                if !calls.is_empty() {
                    m["tool_calls"] = Json::Array(calls.iter().map(|c| json!({"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.args.to_string()}})).collect());
                }
                out.push(m);
            }
            Turn::Tool { id, content, .. } => out.push(json!({"role": "tool", "tool_call_id": id, "content": content})),
            Turn::Note(_) => {}
        }
    }
    out
}

/// Schemas for chat-completions servers: type lists (`["string", "integer"]`) are not accepted
/// everywhere, so those properties are left untyped.
fn flatten_schema(schema: &Json) -> Json {
    let mut s = schema.clone();
    if let Some(p) = s["properties"].as_object_mut() {
        for v in p.values_mut() {
            if v["type"].is_array()
                && let Some(o) = v.as_object_mut()
            {
                o.remove("type");
            }
        }
    }
    s
}

fn openai(s: &Settings, h: &[Turn]) -> Result<Reply, String> {
    let key = s.api_key();
    if key.is_none() && !s.is_local() {
        return Err(format!("no API key: {}", s.key_source()));
    }
    // PDFs are sent as file parts to OpenAI itself; other servers may not know them
    let pdf_ok = s.openai.base_url.contains("api.openai.com");
    let url = format!("{}/chat/completions", s.openai.base_url.trim_end_matches('/'));
    let tools: Vec<Json> = tools::tool_defs().iter().map(|d| json!({"type": "function", "function": {"name": d.name, "description": d.description, "parameters": flatten_schema(&d.schema)}})).collect();
    let mut body = json!({"model": s.openai.model, "messages": openai_messages(h, pdf_ok), "tools": tools, "max_tokens": s.max_tokens});
    if let Some(e) = s.effort() {
        body["reasoning_effort"] = json!(e);
    }
    if let Some(t) = s.openai.temperature {
        body["temperature"] = json!(t);
    }
    let mut headers = vec![("content-type", "application/json".to_string())];
    if let Some(k) = key {
        headers.push(("authorization", format!("Bearer {k}")));
    }
    let (status, v) = post_json(&url, &headers, &body)?;
    if status >= 400 {
        // newer OpenAI models take max_completion_tokens instead of max_tokens
        if status == 400 && v["error"]["message"].as_str().is_some_and(|m| m.contains("max_completion_tokens")) {
            let mut b2 = body.clone();
            b2.as_object_mut().map(|o| o.remove("max_tokens"));
            b2["max_completion_tokens"] = json!(s.max_tokens);
            let (st2, v2) = post_json(&url, &headers, &b2)?;
            if st2 >= 400 {
                return Err(http_error(st2, &v2, "OPENAI_API_KEY"));
            }
            return parse_openai(&v2);
        }
        return Err(http_error(status, &v, "OPENAI_API_KEY"));
    }
    parse_openai(&v)
}

fn parse_openai(v: &Json) -> Result<Reply, String> {
    let m = &v["choices"][0]["message"];
    if m.is_null() {
        return Err(format!("unexpected reply: {}", clip(&v.to_string(), 300)));
    }
    let thinking = m["reasoning_content"].as_str().or_else(|| m["reasoning"].as_str()).unwrap_or("").to_string();
    let mut r =
        Reply { text: m["content"].as_str().unwrap_or("").to_string(), thinking, calls: vec![], blocks: vec![] };
    for (i, c) in m["tool_calls"].as_array().into_iter().flatten().enumerate() {
        let args = match &c["function"]["arguments"] {
            Json::Object(_) => c["function"]["arguments"].clone(),
            Json::String(raw) if raw.trim().is_empty() => json!({}),
            Json::String(raw) => serde_json::from_str(raw).unwrap_or_else(|_| Json::String(raw.to_string())),
            _ => json!({}),
        };
        let id = c["id"].as_str().filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(|| format!("call_{i}"));
        r.calls.push(ToolCall { id, name: c["function"]["name"].as_str().unwrap_or("").into(), args });
    }
    if v["choices"][0]["finish_reason"] == "length" {
        r.text += "\n[the reply was cut off at the token limit]";
    }
    Ok(r)
}

/// One model call.
fn complete(s: &Settings, h: &[Turn]) -> Result<Reply, String> {
    let r = match s.provider {
        Provider::Anthropic => anthropic(s, h),
        Provider::OpenAi => openai(s, h),
        Provider::Acp => Err("the ACP agent runs its own loop".into()),
    };
    // a rejected request with an image or a PDF in it: the model may not accept them
    r.map_err(|e| {
        let rejected = ["HTTP 400", "HTTP 413", "HTTP 415", "HTTP 422"].iter().any(|c| e.starts_with(c));
        if rejected && h.iter().any(|t| matches!(t, Turn::User { attachments, .. } if attachments.iter().any(|a| matches!(a, Attachment::Image(_) | Attachment::File(File { kind: FileKind::Pdf, .. }))))) {
            format!("{e} — the conversation contains an image or a PDF: check that the model accepts it and that it is not too large, or start a new conversation (Clear) without it")
        } else {
            e
        }
    })
}

/// The tool-use loop for one user message: asks the model, runs the tool calls it makes against
/// `access`, and repeats until it answers in text (or `cancel`, an error or the step limit).
/// `history` ends with the user's message; everything new is reported through `tx` and `wake`.
/// `agent` holds the ACP agent process between messages. `trace_id`, when given, resumes recording
/// into an existing durable agent trace instead of creating a new one.
pub fn run_agent(
    settings: Settings,
    mut history: Vec<Turn>,
    access: Arc<dyn Access>,
    cancel: Arc<AtomicBool>,
    tx: Sender<Event>,
    wake: impl Fn(),
    agent: acp::Slot,
    trace_id: Option<String>,
) {
    // an ACP agent (signed in with its own account) runs the loop itself and edits the model
    // through omp-mcp and the app's endpoint, so `access` is not used
    if settings.provider == Provider::Acp {
        return acp::run(&settings, &history, &agent, &cancel, &tx, &wake, trace_id);
    }
    let send = |e: Event| {
        let _ = tx.send(e);
        wake();
    };

    let user_prompt = history
        .iter()
        .rev()
        .find_map(|t| if let Turn::User { text, .. } = t { Some(text.as_str()) } else { None })
        .unwrap_or("");
    let provider_label = match settings.provider {
        Provider::Anthropic => format!("Anthropic ({})", settings.anthropic.model),
        Provider::OpenAi => format!("OpenAI ({})", settings.openai.model),
        Provider::Acp => settings.acp.agent.label().to_string(),
    };
    let initial_snap = trace::capture_snapshot(access.as_ref());
    let dir = trace::traces_dir();
    let tid = match trace_id.filter(|id| trace::load_trace(&dir, id).is_ok()) {
        Some(existing_id) => {
            let prompt_owned = user_prompt.to_string();
            let snap_clone = initial_snap.clone();
            let _ = trace::update_trace(&existing_id, |t| {
                t.status = TraceStatus::Active;
                if let Some(s) = snap_clone.as_ref() {
                    let role = if t.model_links.is_empty() { ModelLinkRole::Initial } else { ModelLinkRole::Modified };
                    t.link_model(role, s);
                }
                let clipped_prompt = clip(prompt_owned.trim(), 2000);
                let has_activity = t.steps.iter().any(|s| {
                    matches!(s.kind, TraceStepKind::AssistantReply | TraceStepKind::ToolCall | TraceStepKind::Run)
                });
                let has_other_prompt =
                    t.steps.iter().any(|s| s.kind == TraceStepKind::Prompt && s.detail != clipped_prompt);
                if !clipped_prompt.is_empty() && (has_activity || has_other_prompt) {
                    let sha = snap_clone.as_ref().map(|s| s.sha256.clone());
                    t.add_step(TraceStepKind::Prompt, "Follow-up prompt", clipped_prompt, None, None, None, None, sha);
                }
            });
            existing_id
        }
        None => {
            let t = AgentTrace::new(user_prompt, &provider_label, initial_snap.as_ref());
            let id = t.id.clone();
            let _ = trace::save_trace(&dir, &t);
            id
        }
    };
    send(Event::Trace(tid.clone()));
    let tx_plan = Mutex::new(tx.clone());
    let _trace_guard = trace::enter_thread_trace(
        tid.clone(),
        Some(Arc::new(move |steps| {
            if let Ok(sender) = tx_plan.lock() {
                let _ = sender.send(Event::Plan(steps));
            }
        })),
    );

    let mut seen_calls: HashSet<String> = HashSet::new();
    for _ in 0..settings.max_steps.max(1) {
        if cancel.load(Ordering::Relaxed) {
            let _ = trace::update_trace(&tid, |t| t.finish(TraceStatus::Stopped, None));
            return;
        }
        send(Event::Status("thinking…".into()));
        let reply = match complete(&settings, &history) {
            Ok(r) => r,
            Err(e) => {
                let _ = trace::update_trace(&tid, |t| {
                    t.record_problem("llm_error", None, clip(&e, 160), clip(&e, 600));
                    t.finish(TraceStatus::Failed, Some(&e));
                });
                return send(Event::Failed(e));
            }
        };
        if cancel.load(Ordering::Relaxed) {
            let _ = trace::update_trace(&tid, |t| t.finish(TraceStatus::Stopped, None));
            return;
        }
        if !reply.thinking.trim().is_empty() {
            let thought = clip(reply.thinking.trim(), 1800);
            let _ = trace::update_trace(&tid, |t| {
                t.add_step(TraceStepKind::Reasoning, "Model reasoning", thought, None, None, None, None, None);
            });
        }
        // providers may repeat ids; keep them unique within a conversation
        let mut blocks = reply.blocks;
        let calls: Vec<ToolCall> = reply
            .calls
            .into_iter()
            .map(|mut c| {
                let sent = c.id.clone();
                while !seen_calls.insert(c.id.clone()) {
                    c.id.push('_');
                }
                if c.id != sent
                    && let Some(b) = blocks.iter_mut().find(|b| b["type"] == "tool_use" && b["id"] == sent.as_str())
                {
                    b["id"] = json!(c.id);
                }
                c
            })
            .collect();
        let text_trimmed = reply.text.trim().to_string();
        let turn = Turn::Assistant { text: text_trimmed.clone(), calls: calls.clone(), blocks };
        history.push(turn.clone());
        send(Event::Turn(turn));
        if calls.is_empty() {
            let _ = trace::update_trace(&tid, |t| {
                if !text_trimmed.is_empty() {
                    t.add_step(
                        TraceStepKind::AssistantReply,
                        "Assistant reply",
                        clip(&text_trimmed, 2000),
                        None,
                        None,
                        Some(true),
                        None,
                        None,
                    );
                }
                t.finish(TraceStatus::Completed, Some(&text_trimmed));
            });
            return send(Event::Done);
        }
        for c in calls {
            if cancel.load(Ordering::Relaxed) {
                let _ = trace::update_trace(&tid, |t| t.finish(TraceStatus::Stopped, None));
                return;
            }
            send(Event::Status(format!("running {}…", c.name)));
            let r = tools::call_tool(access.as_ref(), &c.name, &c.args, &cancel);
            let (content, is_error) = match r {
                Ok(t) => (t, false),
                Err(e) => (e, true),
            };
            let turn = Turn::Tool { id: c.id, name: c.name, content, is_error };
            history.push(turn.clone());
            send(Event::Turn(turn));
        }
    }
    let msg = format!(
        "stopped after {} steps without a final answer (raise the step limit in Settings, or ask it to continue)",
        settings.max_steps
    );
    let _ = trace::update_trace(&tid, |t| {
        t.record_problem("step_limit", None, clip(&msg, 160), msg.clone());
        t.finish(TraceStatus::Failed, Some(&msg));
    });
    send(Event::Failed(msg));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::attach::Image;

    fn with_image() -> Vec<Turn> {
        let img = Image::from_rgba(2, 2, vec![255; 16]).unwrap();
        vec![Turn::User { text: "what is this?".into(), attachments: vec![Attachment::Image(img)] }]
    }

    fn with_files() -> Vec<Turn> {
        let f = |n: &str, d: &[u8]| Attachment::File(File::new(n, d.to_vec()).unwrap());
        vec![Turn::User {
            text: "summarize".into(),
            attachments: vec![f("t.csv", b"a,b\n1,2\n"), f("p.pdf", b"%PDF-1.4 x"), f("b.bin", &[0, 1, 2])],
        }]
    }

    #[test]
    fn anthropic_image_block() {
        let m = anthropic_messages(&with_image());
        let c = m[0]["content"].as_array().unwrap();
        assert_eq!(c[0]["type"], "image");
        assert_eq!(c[0]["source"]["type"], "base64");
        assert_eq!(c[0]["source"]["media_type"], "image/png");
        assert!(c[0]["source"]["data"].as_str().is_some_and(|d| !d.is_empty()));
        assert_eq!(c[1], json!({"type": "text", "text": "what is this?"}));
        // a message without attachments stays a plain string
        let m = anthropic_messages(&[Turn::User { text: "hi".into(), attachments: vec![] }]);
        assert_eq!(m[0]["content"], "hi");
    }

    #[test]
    fn anthropic_file_blocks() {
        let m = anthropic_messages(&with_files());
        let c = m[0]["content"].as_array().unwrap();
        assert_eq!(c[0]["type"], "text");
        assert!(c[0]["text"].as_str().unwrap().starts_with("<file name=\"t.csv\">"));
        assert_eq!(c[1]["type"], "document");
        assert_eq!(c[1]["source"]["media_type"], "application/pdf");
        assert_eq!(c[2]["type"], "text");
        assert!(c[2]["text"].as_str().unwrap().contains("could not be sent"));
        assert_eq!(c[3], json!({"type": "text", "text": "summarize"}));
    }

    #[test]
    fn earlier_images_and_pdfs_are_not_sent_again() {
        let mut h = with_image();
        h.push(Turn::Assistant { text: "a plot".into(), calls: vec![], blocks: vec![] });
        h.extend(with_files());
        let m = anthropic_messages(&h);
        // the first message keeps its question and says what it had; the latest keeps its payloads
        assert_eq!(m[0]["content"], "what is this?\n[sent earlier, not included again: image 2×2]");
        let c = m[2]["content"].as_array().unwrap();
        assert!(c.iter().any(|b| b["type"] == "document"));
        // text files stay
        h.push(Turn::Assistant { text: "ok".into(), calls: vec![], blocks: vec![] });
        h.extend(with_image());
        let m = anthropic_messages(&h);
        let c = m[2]["content"].as_array().unwrap();
        assert!(
            c.iter().all(|b| b["type"] != "document")
                && c.iter().any(|b| b["type"] == "text" && b["text"].as_str().unwrap().starts_with("<file name="))
        );
        assert!(m[4]["content"].as_array().unwrap().iter().any(|b| b["type"] == "image"));
    }

    #[test]
    fn openai_image_url_block() {
        let m = openai_messages(&with_image(), false);
        let c = m[1]["content"].as_array().unwrap();
        assert_eq!(c[0]["type"], "text");
        assert_eq!(c[1]["type"], "image_url");
        assert!(c[1]["image_url"]["url"].as_str().is_some_and(|u| u.starts_with("data:image/png;base64,")));
    }

    #[test]
    fn openai_pdf_as_file_part_or_note() {
        let c = &openai_messages(&with_files(), true)[1]["content"];
        assert_eq!(c[2]["type"], "file");
        assert_eq!(c[2]["file"]["filename"], "p.pdf");
        assert!(c[2]["file"]["file_data"].as_str().unwrap().starts_with("data:application/pdf;base64,"));
        let c = &openai_messages(&with_files(), false)[1]["content"];
        assert_eq!(c[2]["type"], "text");
        assert!(c[2]["text"].as_str().unwrap().contains("PDF"));
        assert!(c[1]["text"].as_str().unwrap().starts_with("<file name="));
    }

    #[test]
    fn parse_openai_tool_call_argument_shapes() {
        let reply = parse_openai(&json!({
            "choices": [{
                "message": {
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "set_params", "arguments": "{\"component\":\"AirFilterPipe\",\"params\":\"{\\\"dx\\\": 0.02}\"}"}},
                        {"id": "c2", "function": {"name": "set_params", "arguments": {"component": "AirFilterPipe", "params": {"dx": 0.03}}}},
                        {"id": "c3", "function": {"name": "model_summary", "arguments": ""}},
                        {"id": "", "function": {"name": "set_params", "arguments": "\"{\\\"component\\\":\\\"AirFilterPipe\\\",\\\"params\\\":{\\\"dx\\\":0.04}}\""}}
                    ]
                }
            }]
        }))
        .unwrap();
        assert_eq!(reply.calls.len(), 4);
        assert_eq!(reply.calls[0].args, json!({"component": "AirFilterPipe", "params": "{\"dx\": 0.02}"}));
        assert_eq!(reply.calls[1].args, json!({"component": "AirFilterPipe", "params": {"dx": 0.03}}));
        assert_eq!(reply.calls[2].args, json!({}));
        assert_eq!(reply.calls[3].id, "call_3");
        assert!(reply.calls[3].args.is_string());
    }
}
