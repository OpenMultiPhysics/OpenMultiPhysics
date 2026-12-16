//! The single-user local server (`omp-server`) over HTTP on a loopback port: the bearer token rule, the 404 and 400 answers,
//! the session limit, and a full session: open an example, edit a component, start a run, wait for it, read its results,
//! export them, and remove the run.
//!
//! Physics reference: the example `el_rc_step` is a 5 V step through R = 1 kOhm into C = 1 uF, v_C(t) = 5 (1 - exp(-t/RC)),
//! study length 5 ms. After the resistor is edited through the REST API to 2 kOhm, tau = 2 ms and the final capacitor voltage
//! is 5 (1 - e^-2.5) = 4.5896 V (an unedited session gives 4.9663 V). The numbers are read from the JSON the browser front
//! end reads (`/runs/{id}/results`), so a wrong edit route, a run of the stale model or a unit mix-up shows as a wrong voltage.
//! The tolerance 2e-3 relative covers the 10 us fixed step of the circuit solver.

use crate::cli_support::{rc_model_without_ground, write_json};
use omp::cloud::client::{HttpReply, agent, http_request};
use omp::cloud::http::{self, Request, ServerOptions};
use omp::cloud::portal::{Portal, PortalConfig};
use serde_json::{Value as Json, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

struct Api {
    base: String,
    token: Option<String>,
    stop: Arc<AtomicBool>,
}

impl Api {
    fn start(token: Option<&str>, max_sessions: usize) -> Api {
        // every field is given, so that OMP_SERVER_TOKEN / OMP_SERVER_STATIC of the environment play no part
        let cfg = PortalConfig {
            bind: "127.0.0.1:0".into(),
            token: token.map(str::to_string),
            static_dir: None,
            max_runs: 1,
            max_sessions,
            max_body_mb: 16,
            cors_origin: None,
            session_ttl_min: 60,
            pool: None,
        };
        let portal = Portal::new(cfg);
        let h: Arc<http::Handler> = Arc::new(move |r: &Request| portal.handle(r));
        let (addr, stop) = http::spawn(ServerOptions::default(), h).expect("bind a loopback port");
        Api { base: format!("http://{addr}/api/v1"), token: token.map(str::to_string), stop }
    }

    fn send(&self, method: &str, path: &str, token: Option<&str>, body: Option<&Json>) -> HttpReply {
        let mut h: Vec<(String, String)> = vec![];
        if let Some(t) = token {
            h.push(("Authorization".into(), format!("Bearer {t}")));
        }
        let bytes = body.map(|b| serde_json::to_vec(b).unwrap());
        if bytes.is_some() {
            h.push(("Content-Type".into(), "application/json".into()));
        }
        http_request(
            &agent(Duration::from_secs(120)),
            method,
            &format!("{}{path}", self.base),
            &h,
            bytes.as_deref(),
            1 << 26,
        )
        .unwrap_or_else(|e| panic!("{method} {path}: {e}"))
    }

    /// A request with the right token: status and JSON body (`Null` when the body is not JSON).
    fn call(&self, method: &str, path: &str, body: Option<&Json>) -> (u16, Json) {
        let r = self.send(method, path, self.token.as_deref(), body);
        (r.status, serde_json::from_slice(&r.body).unwrap_or(Json::Null))
    }
}

impl Drop for Api {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

fn code(v: &Json) -> &str {
    v["error"]["code"].as_str().unwrap_or("")
}

fn message(v: &Json) -> String {
    v["error"]["message"].as_str().unwrap_or("").to_string()
}

#[test]
fn token_not_found_bad_request_and_session_limit() {
    let api = Api::start(Some("s3cret"), 2);

    // health is open; everything else needs the token, in the header or (for a GET) in the query
    let h = api.send("GET", "/health", None, None);
    assert_eq!(h.status, 200);
    let hv: Json = serde_json::from_slice(&h.body).unwrap();
    assert_eq!(hv["status"], "ok");
    assert!(!hv["version"].as_str().unwrap_or("").is_empty(), "{hv}");
    let denied = api.send("GET", "/examples", None, None);
    assert_eq!(denied.status, 401);
    assert_eq!(denied.header("www-authenticate"), Some("Bearer"));
    assert_eq!(code(&serde_json::from_slice(&denied.body).unwrap()), "unauthorized");
    assert_eq!(api.send("GET", "/examples", Some("wrong"), None).status, 401);
    assert_eq!(api.send("POST", "/sessions", None, Some(&json!({"example": "el_rc_step"}))).status, 401);
    assert_eq!(
        api.send("GET", "/examples?token=s3cret", None, None).status,
        200,
        "the token may come in the query of a GET"
    );
    assert_eq!(
        api.send("POST", "/sessions?token=s3cret", None, Some(&json!({"example": "el_rc_step"}))).status,
        401,
        "but not of a POST"
    );

    // the example list and one example
    let (st, ex) = api.call("GET", "/examples?q=el_rc_step", None);
    assert_eq!(st, 200);
    assert!(ex["examples"].as_array().unwrap().iter().any(|e| e["id"] == "el_rc_step"), "{ex}");
    let (st, one) = api.call("GET", "/examples/el_rc_step", None);
    assert_eq!((st, one["n_components"].as_u64()), (200, Some(4)), "{one}");

    // 404: unknown example, session, run, endpoint and API version
    let (st, v) = api.call("GET", "/examples/no_such_example", None);
    assert_eq!((st, code(&v)), (404, "not_found"), "{v}");
    assert!(message(&v).contains("no_such_example"), "the answer names the example: {v}");
    for path in ["/sessions/s-nope", "/sessions/s-nope/model", "/runs/r-nope", "/runs/r-nope/results", "/nothing/here"]
    {
        let (st, v) = api.call("GET", path, None);
        assert_eq!((st, code(&v)), (404, "not_found"), "{path}: {v}");
    }
    let (st, v) = api.call("DELETE", "/sessions/s-nope", None);
    assert_eq!((st, code(&v)), (404, "not_found"), "{v}");
    let (st, v) = api.call("POST", "/sessions", Some(&json!({"example": "no_such_example"})));
    assert_eq!((st, code(&v)), (404, "not_found"), "{v}");
    let other_version = http_request(
        &agent(Duration::from_secs(60)),
        "GET",
        &api.base.replace("/api/v1", "/api/v2/health"),
        &[("Authorization".into(), "Bearer s3cret".into())],
        None,
        1 << 20,
    )
    .unwrap();
    assert_eq!(other_version.status, 404, "an unknown API version is not served");
    assert!(other_version.text().contains("/api/v1"), "the answer says where the API is: {}", other_version.text());

    // 400: a session request that names nothing, and a body that is not JSON
    let (st, v) = api.call("POST", "/sessions", Some(&json!({})));
    assert_eq!((st, code(&v)), (400, "bad_request"), "{v}");
    assert!(message(&v).contains("example"), "the answer says what to give: {v}");
    let raw = http_request(
        &agent(Duration::from_secs(60)),
        "POST",
        &format!("{}/sessions", api.base),
        &[("Authorization".into(), "Bearer s3cret".into())],
        Some(b"{not json"),
        1 << 20,
    )
    .unwrap();
    assert_eq!(raw.status, 400, "{}", raw.text());

    // the session limit: two sessions fit, a third is refused with 429, closing one makes room
    let (s1, a) = api.call("POST", "/sessions", Some(&json!({"example": "el_rc_step"})));
    assert_eq!(s1, 201, "{a}");
    let (s2, b) = api.call("POST", "/sessions", Some(&json!({"example": "el_rc_step"})));
    assert_eq!(s2, 201, "{b}");
    let (st, v) = api.call("POST", "/sessions", Some(&json!({"empty": true})));
    assert_eq!((st, code(&v)), (429, "busy"), "{v}");
    let sid = a["session"].as_str().expect("session id").to_string();
    assert_eq!(api.send("DELETE", &format!("/sessions/{sid}"), Some("s3cret"), None).status, 204);
    assert_eq!(api.call("GET", &format!("/sessions/{sid}"), None).0, 404, "a closed session is gone");
    let (st, c) = api.call("POST", "/sessions", Some(&json!({"empty": true, "name": "blank"})));
    assert_eq!((st, c["name"].as_str(), c["components"].as_u64()), (201, Some("blank"), Some(0)), "{c}");
}

#[test]
fn session_edit_run_results_export_and_delete() {
    let api = Api::start(None, 8);

    let (st, s) = api.call("POST", "/sessions", Some(&json!({"example": "el_rc_step"})));
    assert_eq!(st, 201, "{s}");
    let sid = s["session"].as_str().unwrap().to_string();
    assert_eq!(s["components"], 4);
    assert!((s["study"]["t_end"].as_f64().unwrap() - 5e-3).abs() < 1e-12, "{s}");
    let (st, chk) = api.call("GET", &format!("/sessions/{sid}/check"), None);
    assert_eq!((st, chk["errors"].as_u64()), (200, Some(0)), "{chk}");

    // edit the resistor through the REST API, then run: the run uses the edited model
    let (st, patch) =
        api.call("PATCH", &format!("/sessions/{sid}/components/R1"), Some(&json!({"params": {"r": 2000.0}})));
    assert_eq!(st, 200, "{patch}");
    assert_eq!(patch["component"]["name"], "R1");
    let (st, run) = api.call("POST", &format!("/sessions/{sid}/runs"), Some(&json!({})));
    assert_eq!(st, 202, "{run}");
    let rid = run["run"].as_str().expect("run id").to_string();

    // the run finishes within the wait the server allows (a few seconds at most for 500 steps)
    let mut state = String::new();
    for _ in 0..20 {
        let (st, status) = api.call("GET", &format!("/runs/{rid}?wait=15"), None);
        assert_eq!(st, 200, "{status}");
        state = status["state"].as_str().unwrap_or("").to_string();
        if state == "done" || state == "failed" || state == "cancelled" {
            break;
        }
    }
    assert_eq!(state, "done", "run state");

    let (st, res) = api.call("GET", &format!("/runs/{rid}/results"), None);
    assert_eq!(st, 200, "{res}");
    let case = &res["cases"][0];
    assert!(case["error"].is_null(), "{case}");
    assert_eq!(case["samples"], 101);
    let chans = case["channels"].as_array().unwrap();
    let v = chans.iter().find(|c| c["component"] == "C1" && c["name"] == "voltage").expect("C1 voltage channel");
    assert_eq!(v["unit"], "V");
    let fin = v["final"].as_f64().unwrap();
    let want = 5.0 * (1.0 - (-2.5f64).exp());
    assert!((fin - want).abs() < 2e-3 * want, "v_C(5 ms) with the edited 2 kOhm = {fin}, closed form {want}");
    // the unedited model would end at 4.966 V: the run did use the edit
    assert!(fin < 4.8, "{fin}");

    // the listing of channels, the log and the CSV export of the finished run
    let (st, list) = api.call("GET", &format!("/runs/{rid}/cases/0/channels?q=voltage"), None);
    assert_eq!(st, 200);
    assert!(
        list["channels"].as_array().unwrap().iter().all(|c| c["name"].as_str().unwrap().contains("voltage")
            || c["component"].as_str().unwrap().to_lowercase().contains("voltage")),
        "{list}"
    );
    let (st, log) = api.call("GET", &format!("/runs/{rid}/log"), None);
    assert_eq!(st, 200);
    assert!(!log["lines"].as_array().unwrap().is_empty(), "the run left a log: {log}");
    let csv = api.send("GET", &format!("/runs/{rid}/export?format=csv"), None, None);
    assert_eq!(csv.status, 200);
    let text = csv.text();
    assert!(text.contains("C1: voltage [V]"), "{}", text.lines().take(4).collect::<Vec<_>>().join("\n"));

    // errors on the results routes: unknown format, case and endpoint
    let (st, v) = api.call("GET", &format!("/runs/{rid}/export?format=xyz"), None);
    assert_eq!((st, code(&v)), (400, "bad_request"), "{v}");
    assert!(message(&v).contains("xyz"), "{v}");
    let (st, v) = api.call("GET", &format!("/runs/{rid}/cases/9/channels"), None);
    assert_eq!((st, code(&v)), (404, "not_found"), "{v}");
    assert!(message(&v).contains("case 9"), "{v}");
    let (st, v) = api.call("GET", &format!("/runs/{rid}/bogus"), None);
    assert_eq!((st, code(&v)), (404, "not_found"), "{v}");

    // a run that asks for a case the model does not have is refused, and so is a model with an error
    let (st, v) = api.call("POST", &format!("/sessions/{sid}/runs"), Some(&json!({"cases": [5]})));
    assert_eq!((st, code(&v)), (400, "bad_request"), "{v}");
    assert!(message(&v).contains("case 5 out of range"), "{v}");
    let dir = crate::cli_support::scratch("server-rest");
    let path = write_json(&dir, "no_ground.json", &rc_model_without_ground());
    let broken = std::fs::read(&path).unwrap();
    let put = http_request(
        &agent(Duration::from_secs(60)),
        "PUT",
        &format!("{}/sessions/{sid}/model", api.base),
        &[("Content-Type".into(), "application/json".into())],
        Some(&broken),
        1 << 24,
    )
    .unwrap();
    assert_eq!(put.status, 200, "{}", put.text());
    let (st, v) = api.call("POST", &format!("/sessions/{sid}/runs"), Some(&json!({})));
    assert_eq!((st, code(&v)), (422, "invalid_model"), "{v}");
    let issues = v["issues"].as_array().expect("the issues are listed");
    assert!(issues.iter().any(|i| i.as_str().unwrap_or("").contains("Ground")), "{v}");
    std::fs::remove_dir_all(&dir).ok();

    // deleting a finished run forgets it; the session lists no run of it any more
    let (st, d) = api.call("DELETE", &format!("/runs/{rid}"), None);
    assert_eq!((st, d["run"].as_str()), (202, Some(rid.as_str())), "{d}");
    let (st, v) = api.call("GET", &format!("/runs/{rid}"), None);
    assert_eq!((st, code(&v)), (404, "not_found"), "{v}");
}
