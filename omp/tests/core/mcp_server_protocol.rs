//! The stdio MCP server (`mcp::server::serve`) over in-memory buffers: JSON-RPC 2.0 framing, the lifecycle
//! (`initialize`, notifications, `ping`), `tools/list` in the full and the compact mode, `tools/call` with a result
//! and with `isError`, and the protocol errors (unknown method, unknown tool, malformed line, empty batch).
//!
//! Reference: the MCP specification (revision 2025-11-25 and the earlier revisions the server accepts) and JSON-RPC 2.0:
//! parse error -32700, invalid request -32600, method not found -32601, invalid params -32602; a tool result is
//! `{"content": [{"type": "text", "text": ...}], "isError": bool}`; a notification (no `id`) gets no reply; a reply
//! carries the `id` of its request. Tool calls run on a worker one after another, so the replies of the synchronous
//! methods and of the tool calls can interleave; the test therefore matches replies by `id`.

use omp::mcp::server::{AccessBackend, Backend, PROTOCOL_VERSION, SUPPORTED_VERSIONS, serve, serve_with_compact};
use omp::mcp::tools::{Local, tool_defs};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::io::{Cursor, Write};
use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
struct Sink(Arc<Mutex<Vec<u8>>>);

impl Write for Sink {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Feeds the lines to a fresh in-memory server and returns every line it wrote, parsed.
fn exchange_with(lines: &[String], compact: bool) -> Vec<Value> {
    let backend: Arc<dyn Backend> = Arc::new(AccessBackend(Local::new()));
    let sink = Sink::default();
    let mut input = lines.join("\n");
    input.push('\n');
    if compact {
        serve_with_compact(backend, Cursor::new(input.into_bytes()), sink.clone(), true).unwrap();
    } else {
        serve(backend, Cursor::new(input.into_bytes()), sink.clone()).unwrap();
    }
    let out = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
    out.lines().map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("not JSON ({e}): {l}"))).collect()
}

fn exchange(lines: &[String]) -> Vec<Value> {
    exchange_with(lines, false)
}

fn req(id: Value, method: &str, params: Value) -> String {
    json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}).to_string()
}

fn call_req(id: i64, name: &str, args: Value) -> String {
    req(json!(id), "tools/call", json!({"name": name, "arguments": args}))
}

fn reply<'a>(out: &'a [Value], id: Value) -> &'a Value {
    out.iter().find(|m| m["id"] == id).unwrap_or_else(|| panic!("no reply with id {id} in {out:?}"))
}

fn text_of(r: &Value) -> &str {
    r["result"]["content"][0]["text"].as_str().unwrap_or_else(|| panic!("no text content in {r}"))
}

#[test]
fn handshake_ping_and_notifications() {
    let out = exchange(&[
        req(
            json!(1),
            "initialize",
            json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}),
        ),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}).to_string(),
        req(json!("abc"), "ping", json!({})),
        req(json!(3), "initialize", json!({"protocolVersion": "1999-01-01"})),
        req(json!(4), "initialize", json!({})),
        req(json!(5), "logging/setLevel", json!({"level": "info"})),
        // a reply to a request of ours (the server sends none) is ignored
        json!({"jsonrpc": "2.0", "id": 77, "result": {}}).to_string(),
        // a cancellation of a request that is not running changes nothing
        json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 99}}).to_string(),
    ]);
    // one reply per request, none for the notifications and the stray response
    assert_eq!(out.len(), 5, "{out:?}");
    assert!(out.iter().all(|m| m["jsonrpc"] == "2.0"), "{out:?}");

    let init = reply(&out, json!(1));
    // a supported version the client asks for is granted ...
    assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(init["result"]["serverInfo"]["name"], "openmultiphysics");
    assert!(init["result"]["capabilities"]["tools"].is_object(), "{init}");
    let ins = init["result"]["instructions"].as_str().unwrap();
    assert!(ins.starts_with(omp::mcp::prompt::SERVER_INSTRUCTIONS), "the instructions are the server prompt");
    assert!(ins.contains("in-memory model") && !ins.contains("Compact tool mode"), "{ins}");
    // ... any other one is answered with the newest revision of the server
    assert!(SUPPORTED_VERSIONS.contains(&PROTOCOL_VERSION) && SUPPORTED_VERSIONS[0] == PROTOCOL_VERSION);
    assert_eq!(reply(&out, json!(3))["result"]["protocolVersion"], PROTOCOL_VERSION);
    assert_eq!(reply(&out, json!(4))["result"]["protocolVersion"], PROTOCOL_VERSION);

    // ping and setLevel return an empty result; a string id comes back as it was sent
    assert_eq!(reply(&out, json!("abc"))["result"], json!({}));
    assert_eq!(reply(&out, json!(5))["result"], json!({}));
}

#[test]
fn tools_list_full_and_compact() {
    let out = exchange(&[
        req(json!(1), "tools/list", json!({})),
        req(json!(2), "resources/list", json!({})),
        req(json!(3), "prompts/list", json!({})),
    ]);
    let tools = reply(&out, json!(1))["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), tool_defs().len());
    let names: BTreeSet<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(names.len(), tools.len(), "tool names are unique");
    assert_eq!(names, tool_defs().iter().map(|d| d.name).collect::<BTreeSet<_>>());
    for t in tools {
        let n = t["name"].as_str().unwrap();
        assert!(t["description"].as_str().is_some_and(|d| !d.is_empty()), "{n} has no description");
        assert_eq!(t["inputSchema"]["type"], "object", "{n}");
        assert!(
            t["annotations"]["readOnlyHint"].is_boolean() && t["annotations"]["destructiveHint"].is_boolean(),
            "{n}"
        );
    }
    // a read-only tool is flagged as such, a model-editing one is not
    let ro = |n: &str| tools.iter().find(|t| t["name"] == n).unwrap()["annotations"]["readOnlyHint"].as_bool().unwrap();
    assert!(ro("model_summary") && ro("describe_component") && !ro("add_component") && !ro("run_study"));
    // the schemas of the full list keep the descriptions of the properties (units are in them)
    let add = tools.iter().find(|t| t["name"] == "add_component").unwrap();
    assert!(add["inputSchema"]["properties"]["kind"]["description"].is_string());
    assert_eq!(reply(&out, json!(2))["result"]["resources"], json!([]));
    assert_eq!(reply(&out, json!(3))["result"]["prompts"], json!([]));
    let full_len = serde_json::to_string(&reply(&out, json!(1))["result"]).unwrap().len();

    // compact mode: the core tools with short schemas plus the two dispatchers
    let out = exchange_with(&[req(json!(1), "initialize", json!({})), req(json!(2), "tools/list", json!({}))], true);
    let ins = reply(&out, json!(1))["result"]["instructions"].as_str().unwrap();
    assert!(
        ins.contains("Compact tool mode is active") && ins.contains("omp_help") && ins.contains("omp_call"),
        "{ins}"
    );
    let small = reply(&out, json!(2))["result"]["tools"].as_array().unwrap();
    let cnames: BTreeSet<&str> = small.iter().map(|t| t["name"].as_str().unwrap()).collect();
    for core in
        ["model_summary", "add_component", "connect", "set_study", "run_study", "get_results", "omp_help", "omp_call"]
    {
        assert!(cnames.contains(core), "compact list lacks {core}: {cnames:?}");
    }
    assert!(!cnames.contains("cad_add_feature") && !cnames.contains("fatigue_analysis"), "{cnames:?}");
    assert!(small.len() < tools.len() / 3 && small.len() >= 20, "{} compact tools", small.len());
    // every compact entry is a real tool or a dispatcher
    for n in &cnames {
        assert!(*n == "omp_help" || *n == "omp_call" || tool_defs().iter().any(|d| d.name == *n), "{n}");
    }
    // the property descriptions are dropped to save context, the property names stay
    let add = small.iter().find(|t| t["name"] == "add_component").unwrap();
    assert!(add["inputSchema"]["properties"]["kind"].get("description").is_none());
    assert!(add["inputSchema"]["required"].as_array().unwrap().contains(&json!("kind")));
    let compact_len = serde_json::to_string(&reply(&out, json!(2))["result"]).unwrap().len();
    assert!(compact_len * 4 < full_len, "compact list {compact_len} bytes vs full list {full_len} bytes");
    assert!(compact_len < 20_000, "compact list is {compact_len} bytes");
}

#[test]
fn compact_dispatchers_reach_every_tool() {
    let out = exchange_with(
        &[
            call_req(1, "omp_help", json!({"filter": "cad_brep"})),
            call_req(2, "omp_help", json!({"tool": "connect"})),
            call_req(3, "omp_help", json!({"tool": "no_such_tool"})),
            call_req(4, "omp_call", json!({"tool": "new_model", "arguments": {"name": "Via omp_call"}})),
            call_req(5, "omp_call", json!({"tool": "model_summary"})),
            call_req(6, "omp_call", json!({"arguments": {}})),
            call_req(7, "omp_call", json!({"tool": "cad_list_kit_assets", "arguments": {"category": "components"}})),
        ],
        true,
    );
    let t1 = text_of(reply(&out, json!(1)));
    assert!(t1.contains("tool(s)") && t1.contains("cad_brep_command") && !t1.contains("run_study:"), "{t1}");
    let t2 = text_of(reply(&out, json!(2)));
    assert!(t2.starts_with("connect —") && t2.contains("inputSchema") && t2.contains("interface_a"), "{t2}");
    let r3 = reply(&out, json!(3));
    assert_eq!(r3["result"]["isError"], true);
    assert!(text_of(r3).contains("unknown tool 'no_such_tool'"), "{r3}");
    assert_eq!(reply(&out, json!(4))["result"]["isError"], false);
    assert!(text_of(reply(&out, json!(5))).contains("model 'Via omp_call'"), "calls run in order on one session");
    let r6 = reply(&out, json!(6));
    assert_eq!(r6["result"]["isError"], true);
    assert!(text_of(r6).contains("requires `tool`"), "{r6}");
    // a tool that is not in the compact list is reachable through omp_call
    let t7 = text_of(reply(&out, json!(7)));
    assert!(t7.contains("control_cabinet_din"), "{t7}");
}

#[test]
fn tool_calls_return_text_content_and_is_error() {
    let out = exchange(&[
        call_req(1, "new_model", json!({"name": "Protocol"})),
        call_req(2, "add_component", json!({"kind": "shaft", "name": "S"})),
        call_req(3, "model_summary", json!({})),
        // an error of the tool: a result with isError, not a JSON-RPC error
        call_req(4, "get_component", json!({"component": "Nothing"})),
        // the schema check reports the missing argument
        call_req(5, "add_component", json!({"name": "NoKind"})),
        // no `arguments` member at all is the same as {}
        req(json!(6), "tools/call", json!({"name": "list_geometries"})),
    ]);
    assert_eq!(out.len(), 6, "{out:?}");
    let ok_reply = reply(&out, json!(1));
    assert_eq!(ok_reply["result"]["isError"], false);
    assert_eq!(ok_reply["result"]["content"][0]["type"], "text");
    assert!(text_of(ok_reply).contains("new empty model 'Protocol'"));
    assert!(text_of(reply(&out, json!(2))).contains("added #1 'S' [shaft]"));
    // the three calls ran in the order sent, on the same session
    let summary = text_of(reply(&out, json!(3)));
    assert!(summary.contains("model 'Protocol'") && summary.contains("S [shaft]"), "{summary}");

    let bad = reply(&out, json!(4));
    assert!(bad.get("error").is_none(), "a failing tool is not a protocol error: {bad}");
    assert_eq!(bad["result"]["isError"], true);
    assert_eq!(bad["result"]["content"][0]["type"], "text");
    assert!(
        text_of(bad).contains("no component 'Nothing'") && text_of(bad).contains("S (#1)"),
        "the error lists the components: {bad}"
    );
    let missing = reply(&out, json!(5));
    assert_eq!(missing["result"]["isError"], true);
    assert!(text_of(missing).contains("missing required argument 'kind'"), "{missing}");
    assert_eq!(reply(&out, json!(6))["result"]["isError"], false);
}

#[test]
fn protocol_errors_do_not_stop_the_server() {
    let out = exchange(&[
        req(json!(1), "no/such/method", json!({})),
        call_req(2, "no_such_tool", json!({})),
        req(json!(3), "tools/call", json!({"arguments": {}})),
        "{this is not json".to_string(),
        "[]".to_string(),
        "42".to_string(),
        json!({"jsonrpc": "2.0", "id": 9}).to_string(),
        String::new(),
        json!([{"jsonrpc": "2.0", "id": 10, "method": "ping"}, {"jsonrpc": "2.0", "id": 11, "method": "ping"}])
            .to_string(),
        // the server still answers after all of that
        req(json!(12), "ping", json!({})),
    ]);
    let err = |id: Value| reply(&out, id)["error"].clone();

    let e = err(json!(1));
    assert_eq!(e["code"], -32601);
    assert!(e["message"].as_str().unwrap().contains("no/such/method"), "{e}");
    let e = err(json!(2));
    assert_eq!(e["code"], -32602);
    assert!(e["message"].as_str().unwrap().contains("unknown tool `no_such_tool`"), "{e}");
    let e = err(json!(3));
    assert_eq!(e["code"], -32602);
    assert!(e["message"].as_str().unwrap().contains("missing tool `name`"), "{e}");
    let e = err(json!(9));
    assert_eq!(e["code"], -32600);
    assert!(e["message"].as_str().unwrap().contains("missing `method`"), "{e}");

    // the errors that have no usable id are answered with a null id
    let null_id: Vec<&Value> = out.iter().filter(|m| m["id"].is_null()).collect();
    let codes: Vec<i64> = null_id.iter().map(|m| m["error"]["code"].as_i64().unwrap()).collect();
    assert_eq!(codes, vec![-32700, -32600, -32600], "parse error, empty batch, non-object message: {null_id:?}");
    assert!(null_id[0]["error"]["message"].as_str().unwrap().starts_with("parse error"));
    assert!(null_id[1]["error"]["message"].as_str().unwrap().contains("empty batch"));
    assert!(null_id[2]["error"]["message"].as_str().unwrap().contains("must be an object"));

    // a batch is answered message by message; the blank line is skipped
    assert_eq!(reply(&out, json!(10))["result"], json!({}));
    assert_eq!(reply(&out, json!(11))["result"], json!({}));
    assert_eq!(reply(&out, json!(12))["result"], json!({}));
    assert_eq!(out.len(), 10, "{out:?}");
}
