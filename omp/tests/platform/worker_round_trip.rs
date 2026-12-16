//! `omp-worker` on localhost: a pool client sends a model to the daemon over HTTP and gets the same result as a local
//! run. The model is the RC step response of the example `el_rc_step` with the resistance made a case parameter, so
//! the study-evaluation path (case parameter overrides, as used by optimisation and DOE) is exercised as well as a plain
//! case run. Reference: v_C(t) = 5 V (1 - exp(-t / RC)) with C = 1 uF, so a doubled R doubles the time constant and
//! the voltage at 1 ms drops from 3.161 V to 1.967 V (checked against the local run to 1e-9; the worker runs the same code).
//! Also checks the token rule (health is open, everything else needs the bearer token) and the upload-by-hash route.

use crate::common::*;
use omp::cloud::client::{RemotePool, agent, http_request};
use omp::cloud::http::{self, Request, ServerOptions};
use omp::cloud::worker::{Worker, WorkerConfig};
use omp::model::{Case, CaseParam, Value};
use serde_json::{Value as Json, json};
use std::sync::Arc;
use std::time::Duration;

fn start(token: Option<&str>) -> (String, Arc<std::sync::atomic::AtomicBool>) {
    let cfg = WorkerConfig {
        bind: "127.0.0.1:0".into(),
        token: token.map(str::to_string),
        jobs: 2,
        max_queue: 8,
        max_body_mb: 64,
        max_job_secs: None,
    };
    let w = Worker::new(cfg);
    let h: Arc<http::Handler> = Arc::new(move |r: &Request| w.handle(r));
    let (addr, stop) = http::spawn(ServerOptions::default(), h).expect("bind a loopback port");
    (format!("http://{addr}"), stop)
}

/// The RC example with R = [Rval] (1 kOhm in the case, one case).
fn rc_model() -> Project {
    let mut p = demo_id("el_rc_step");
    if p.cases.cases.is_empty() {
        p.cases.cases.push(Case { name: "Case 1".into(), active: true });
    }
    p.cases.params.push(CaseParam {
        name: "Rval".into(),
        unit: "Ohm".into(),
        description: "resistance".into(),
        values: vec![1000.0; p.cases.cases.len()],
    });
    let r = p.components.iter_mut().find(|c| c.kind == "el_resistor").expect("a resistor");
    r.params.insert("r".into(), Value::Param("Rval".into()));
    p
}

fn v_at(r: &CaseResult, t: f64) -> f64 {
    let v = channel(r, "C1", "voltage");
    let k = r.time.iter().position(|x| *x >= t).expect("time reached");
    v[k]
}

#[test]
fn pool_client_matches_a_local_run() {
    let (url, stop) = start(None);
    let pool = RemotePool::new(&[url], None);
    assert_eq!(pool.capacity(), 2, "the worker reports its 2 job slots");
    let p = rc_model();
    let cancel = std::sync::atomic::AtomicBool::new(false);

    // plain case run
    let local = run(&p, 0);
    let remote = pool.run_cases(&p, &[0], &cancel).expect("remote run");
    assert_eq!(remote.len(), 1);
    assert!(remote[0].error.is_none(), "{:?}", remote[0].error);
    assert_eq!(remote[0].time.len(), local.time.len());
    let (a, b) = (channel(&local, "C1", "voltage"), channel(&remote[0], "C1", "voltage"));
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() < 1e-9, "{x} vs {y}");
    }

    // evaluation with an override, applied as case 0 like the studies do
    let ev = pool.eval(&p, 0, &[("Rval".to_string(), 2000.0)], omp::run::EvalMode::Full, &cancel).expect("remote eval");
    let mut q = p.clone();
    q.cases.params[0].values = vec![2000.0; q.cases.cases.len()];
    let want = run(&q, 0);
    let (e, w) = (v_at(&ev, 1e-3), v_at(&want, 1e-3));
    assert!((e - w).abs() < 1e-9, "{e} vs {w}");
    assert!(e < v_at(&local, 1e-3) - 1.0, "a doubled R charges more slowly: {e}");
    stop.store(true, std::sync::atomic::Ordering::SeqCst);
}

#[test]
fn token_and_upload_by_hash() {
    let (url, stop) = start(Some("s3cret"));
    let a = agent(Duration::from_secs(60));
    let get = |path: &str, tok: Option<&str>| {
        let h: Vec<(String, String)> =
            tok.map(|t| vec![("Authorization".to_string(), format!("Bearer {t}"))]).unwrap_or_default();
        http_request(&a, "GET", &format!("{url}{path}"), &h, None, 1 << 24).expect("reply")
    };
    assert_eq!(get("/v1/health", None).status, 200, "health is open");
    assert_eq!(get("/v1/jobs", None).status, 401);
    assert_eq!(get("/v1/jobs", Some("wrong")).status, 401);
    assert_eq!(get("/v1/jobs", Some("s3cret")).status, 200);

    let auth = vec![("Authorization".to_string(), "Bearer s3cret".to_string())];
    let body = serde_json::to_vec(&rc_model()).unwrap();
    let sha = omp::hash::sha256_hex(&body);
    // a body that does not match the hash is refused
    let bad =
        http_request(&a, "PUT", &format!("{url}/v1/models/{}", "0".repeat(64)), &auth, Some(&body), 1 << 20).unwrap();
    assert_eq!(bad.status, 400);
    let ok = http_request(&a, "PUT", &format!("{url}/v1/models/{sha}"), &auth, Some(&body), 1 << 20).unwrap();
    assert_eq!(ok.status, 204, "{}", ok.text());
    assert_eq!(http_request(&a, "HEAD", &format!("{url}/v1/models/{sha}"), &auth, None, 1 << 20).unwrap().status, 200);

    // run it by id and wait for the result
    let job = serde_json::to_vec(&json!({"model_id": sha, "cases": [0], "outputs": ["summary"]})).unwrap();
    let mut h = auth.clone();
    h.push(("Content-Type".to_string(), "application/json".to_string()));
    let r = http_request(&a, "POST", &format!("{url}/v1/jobs?wait=60"), &h, Some(&job), 1 << 26).unwrap();
    assert_eq!(r.status, 200, "{}", r.text());
    let v: Json = serde_json::from_slice(&r.body).unwrap();
    assert_eq!(v["state"], "done", "{v}");
    let cases = v["result"]["summary"]["cases"].as_array().expect("case summaries");
    assert_eq!(cases.len(), 1);
    assert!(cases[0]["error"].is_null(), "{}", cases[0]["error"]);
    assert!(cases[0]["samples"].as_u64().unwrap() > 10);
    stop.store(true, std::sync::atomic::Ordering::SeqCst);
}
