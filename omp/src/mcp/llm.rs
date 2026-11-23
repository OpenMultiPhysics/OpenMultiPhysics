//! The assistant's language-model side: Anthropic Messages API and OpenAI-compatible chat
//! completions (OpenAI, Ollama, LM Studio, vLLM, OpenRouter, …) with tool use, and the
//! tool-use loop that drives the tool layer on the live model.

use super::acp;
use super::config::{Provider, Settings};
use super::summary::clip;
use super::tools::{self, Access};
use serde_json::{Value as Json, json};
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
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
    User(String),
    Assistant { text: String, calls: Vec<ToolCall> },
    Tool { id: String, name: String, content: String, is_error: bool },
    /// shown to the user only (errors, "stopped")
    Note(String),
}

/// What the worker reports to the window.
pub enum Event {
    Turn(Turn),
    /// what the worker is doing now ("thinking…", "running add_component")
    Status(String),
    Done,
    Failed(String),
}

struct Reply {
    text: String,
    calls: Vec<ToolCall>,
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
            Turn::User(_) => {
                flush(&mut out, &mut pending);
                out.push(t.clone());
            }
            Turn::Assistant { calls, text } => {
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
    out
}

fn post_json(url: &str, headers: &[(&str, String)], body: &Json) -> Result<(u16, Json), String> {
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(300))).http_status_as_error(false).build().into();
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
    let msg = v["error"]["message"].as_str().or_else(|| v["error"].as_str()).or_else(|| v["message"].as_str()).or_else(|| v["raw"].as_str()).unwrap_or("(no message)");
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
    for t in sanitize(h) {
        match t {
            Turn::User(s) => out.push(json!({"role": "user", "content": s})),
            Turn::Assistant { text, calls } => {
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
    let tools: Vec<Json> = tools::tool_defs().iter().map(|d| json!({"name": d.name, "description": d.description, "input_schema": d.schema})).collect();
    let body = json!({
        "model": s.anthropic.model,
        "max_tokens": s.max_tokens,
        // the tools and the system prompt are the same on every call: cache them
        "system": [{"type": "text", "text": super::prompt::SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "tools": tools,
        "messages": anthropic_messages(h),
    });
    let (status, v) = post_json(&url, &[("x-api-key", key), ("anthropic-version", "2023-06-01".into()), ("content-type", "application/json".into())], &body)?;
    if status >= 400 {
        return Err(http_error(status, &v, "ANTHROPIC_API_KEY"));
    }
    let mut r = Reply { text: String::new(), calls: vec![] };
    for b in v["content"].as_array().into_iter().flatten() {
        match b["type"].as_str() {
            Some("text") => {
                if !r.text.is_empty() {
                    r.text.push('\n');
                }
                r.text += b["text"].as_str().unwrap_or("");
            }
            Some("tool_use") => r.calls.push(ToolCall { id: b["id"].as_str().unwrap_or("").into(), name: b["name"].as_str().unwrap_or("").into(), args: b["input"].clone() }),
            _ => {}
        }
    }
    if v["stop_reason"] == "max_tokens" {
        r.text += "\n[the reply was cut off at the token limit]";
    }
    Ok(r)
}

fn openai_messages(h: &[Turn]) -> Vec<Json> {
    let mut out = vec![json!({"role": "system", "content": super::prompt::SYSTEM_PROMPT})];
    for t in sanitize(h) {
        match t {
            Turn::User(s) => out.push(json!({"role": "user", "content": s})),
            Turn::Assistant { text, calls } => {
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
    let url = format!("{}/chat/completions", s.openai.base_url.trim_end_matches('/'));
    let tools: Vec<Json> = tools::tool_defs().iter().map(|d| json!({"type": "function", "function": {"name": d.name, "description": d.description, "parameters": flatten_schema(&d.schema)}})).collect();
    let body = json!({"model": s.openai.model, "messages": openai_messages(h), "tools": tools, "max_tokens": s.max_tokens});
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
    let mut r = Reply { text: m["content"].as_str().unwrap_or("").to_string(), calls: vec![] };
    for (i, c) in m["tool_calls"].as_array().into_iter().flatten().enumerate() {
        let raw = c["function"]["arguments"].as_str().unwrap_or("{}");
        let args = if raw.trim().is_empty() { json!({}) } else { serde_json::from_str(raw).unwrap_or_else(|_| Json::String(raw.to_string())) };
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
    match s.provider {
        Provider::Anthropic => anthropic(s, h),
        Provider::OpenAi => openai(s, h),
        Provider::Acp => Err("the ACP agent runs its own loop".into()),
    }
}

/// The tool-use loop for one user message: asks the model, runs the tool calls it makes against
/// `access`, and repeats until it answers in text (or `cancel`, an error or the step limit).
/// `history` ends with the user's message; everything new is reported through `tx` and `wake`.
/// `agent` holds the ACP agent process between messages.
pub fn run_agent(settings: Settings, mut history: Vec<Turn>, access: Arc<dyn Access>, cancel: Arc<AtomicBool>, tx: Sender<Event>, wake: impl Fn(), agent: acp::Slot) {
    // an ACP agent (signed in with its own account) runs the loop itself and edits the model
    // through omp-mcp and the app's endpoint, so `access` is not used
    if settings.provider == Provider::Acp {
        return acp::run(&settings, &history, &agent, &cancel, &tx, &wake);
    }
    let send = |e: Event| {
        let _ = tx.send(e);
        wake();
    };
    let mut seen_calls: HashSet<String> = HashSet::new();
    for _ in 0..settings.max_steps.max(1) {
        if cancel.load(Ordering::Relaxed) {
            return;
        }
        send(Event::Status("thinking…".into()));
        let reply = match complete(&settings, &history) {
            Ok(r) => r,
            Err(e) => return send(Event::Failed(e)),
        };
        if cancel.load(Ordering::Relaxed) {
            return;
        }
        // providers may repeat ids; keep them unique within a conversation
        let calls: Vec<ToolCall> = reply
            .calls
            .into_iter()
            .map(|mut c| {
                while !seen_calls.insert(c.id.clone()) {
                    c.id.push('_');
                }
                c
            })
            .collect();
        let turn = Turn::Assistant { text: reply.text.trim().to_string(), calls: calls.clone() };
        history.push(turn.clone());
        send(Event::Turn(turn));
        if calls.is_empty() {
            return send(Event::Done);
        }
        for c in calls {
            if cancel.load(Ordering::Relaxed) {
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
    send(Event::Failed(format!("stopped after {} steps without a final answer (raise the step limit in Settings, or ask it to continue)", settings.max_steps)));
}
