//! HTTP client side: a blocking request helper on `ureq`, a client of one `omp-worker`, and [`RemotePool`], the
//! executor that fans study evaluations out to a pool of workers (DOE, optimisation and Monte Carlo evaluate
//! through [`RemotePool::eval`] when `OMP_REMOTE_WORKERS` names workers; see [`super::remote_pool`]).

use super::http::percent_encode;
use super::worker::state_finished;
use crate::hash::sha256_hex;
use crate::model::Project;
use crate::run::{CaseResult, EvalMode};
use serde_json::{Value as Json, json};
use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// A reply of [`http_request`].
#[derive(Debug, Clone)]
pub struct HttpReply {
    pub status: u16,
    /// Header names in lower case.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpReply {
    pub fn header(&self, name: &str) -> Option<&str> {
        let n = name.to_ascii_lowercase();
        self.headers.iter().find(|(k, _)| *k == n).map(|(_, v)| v.as_str())
    }

    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    /// The `error.message` of a JSON error body, or the start of the text.
    pub fn error_text(&self) -> String {
        match serde_json::from_slice::<Json>(&self.body) {
            Ok(v) => v["error"]["message"]
                .as_str()
                .or_else(|| v["message"].as_str())
                .map(str::to_string)
                .unwrap_or_else(|| self.text()),
            Err(_) => self.text().chars().take(300).collect(),
        }
    }
}

/// Returns true when `url` targets a local loopback host (`127.0.0.1`, `localhost`, or `[::1]`).
fn is_loopback_url(url: &str) -> bool {
    let rest = url.strip_prefix("http://").or_else(|| url.strip_prefix("https://")).unwrap_or(url);
    let authority = rest.split('/').next().unwrap_or("");
    let host = if let Some(after_at) = authority.rsplit_once('@') { after_at.1 } else { authority };
    if host.starts_with("[::1]") {
        return true;
    }
    let bare = host.split(':').next().unwrap_or("");
    bare.eq_ignore_ascii_case("localhost") || bare == "127.0.0.1"
}

/// An agent with a global timeout that returns non-2xx replies as values instead of errors.
pub fn agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder().timeout_global(Some(timeout)).http_status_as_error(false).build().into()
}

/// An agent configured like [`agent`] but bypassing environment HTTP proxies (for loopback endpoints).
fn loopback_agent(timeout: Option<Duration>) -> ureq::Agent {
    ureq::Agent::config_builder().timeout_global(timeout).http_status_as_error(false).proxy(None).build().into()
}

/// One blocking HTTP request. `body` is sent for POST / PUT; replies larger than `max_body` bytes are an error.
pub fn http_request(
    agent: &ureq::Agent,
    method: &str,
    url: &str,
    headers: &[(String, String)],
    body: Option<&[u8]>,
    max_body: u64,
) -> Result<HttpReply, String> {
    let local_agent;
    let client = if is_loopback_url(url) {
        local_agent = loopback_agent(agent.config().timeouts().global);
        &local_agent
    } else {
        agent
    };
    macro_rules! with_headers {
        ($req:expr) => {{
            let mut r = $req;
            for (k, v) in headers {
                r = r.header(k.as_str(), v.as_str());
            }
            r
        }};
    }
    let fail = |e: ureq::Error| format!("{method} {url}: {e}");
    let mut resp = match method {
        "GET" => with_headers!(client.get(url)).call().map_err(fail)?,
        "HEAD" => with_headers!(client.head(url)).call().map_err(fail)?,
        "DELETE" => with_headers!(client.delete(url)).call().map_err(fail)?,
        "POST" => with_headers!(client.post(url)).send(body.unwrap_or(&[])).map_err(fail)?,
        "PUT" => with_headers!(client.put(url)).send(body.unwrap_or(&[])).map_err(fail)?,
        "PATCH" => with_headers!(client.patch(url)).send(body.unwrap_or(&[])).map_err(fail)?,
        other => return Err(format!("unsupported method {other}")),
    };
    let status = resp.status().as_u16();
    let hs: Vec<(String, String)> = resp
        .headers()
        .iter()
        .map(|(k, v)| (k.as_str().to_ascii_lowercase(), v.to_str().unwrap_or("").to_string()))
        .collect();
    let body = if method == "HEAD" {
        vec![]
    } else {
        resp.body_mut()
            .with_config()
            .limit(max_body)
            .read_to_vec()
            .map_err(|e| format!("{method} {url}: reading the reply failed: {e}"))?
    };
    Ok(HttpReply { status, headers: hs, body })
}

/// One worker of a pool.
pub struct WorkerEndpoint {
    pub url: String,
    capacity: AtomicUsize,
    inflight: AtomicUsize,
    healthy: AtomicBool,
    last_probe: Mutex<Option<Instant>>,
    /// Hashes of the models known to be on the worker.
    uploaded: Mutex<HashSet<String>>,
}

/// A pool of `omp-worker` daemons.
pub struct RemotePool {
    agent: ureq::Agent,
    token: Option<String>,
    workers: Vec<WorkerEndpoint>,
}

/// Guard that frees a worker slot.
struct Slot<'a>(&'a WorkerEndpoint);

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        self.0.inflight.fetch_sub(1, Ordering::Relaxed);
    }
}

/// How long a worker that failed stays out of the rotation before it is probed again.
const RETRY_AFTER: Duration = Duration::from_secs(20);

impl RemotePool {
    /// A pool of the workers at `urls` (`http://host:port`); each is probed for its capacity. A worker that does not
    /// answer is kept as unhealthy and probed again later.
    pub fn new(urls: &[String], token: Option<String>) -> RemotePool {
        let workers = urls
            .iter()
            .map(|u| WorkerEndpoint {
                url: u.trim().trim_end_matches('/').to_string(),
                capacity: AtomicUsize::new(1),
                inflight: AtomicUsize::new(0),
                healthy: AtomicBool::new(false),
                last_probe: Mutex::new(None),
                uploaded: Mutex::new(HashSet::new()),
            })
            .filter(|w| !w.url.is_empty())
            .collect();
        let pool = RemotePool { agent: agent(Duration::from_secs(120)), token, workers };
        for w in &pool.workers {
            pool.probe(w);
        }
        pool
    }

    /// The pool named by `OMP_REMOTE_WORKERS` (comma / semicolon / space separated URLs; `OMP_REMOTE_TOKEN` the bearer
    /// token), else by `<config dir>/cloud/workers.json` (`{"workers":[...],"token":"..."}`). `None` when no workers are set.
    pub fn from_settings() -> Option<RemotePool> {
        let mut urls: Vec<String> = std::env::var("OMP_REMOTE_WORKERS")
            .ok()
            .map(|s| s.split([',', ';', ' ']).map(str::trim).filter(|x| !x.is_empty()).map(str::to_string).collect())
            .unwrap_or_default();
        let mut token = std::env::var("OMP_REMOTE_TOKEN").ok().filter(|s| !s.is_empty());
        if urls.is_empty() {
            let f = crate::platform::config_dir().join("cloud").join("workers.json");
            if let Ok(s) = std::fs::read_to_string(&f)
                && let Ok(v) = serde_json::from_str::<Json>(&s)
            {
                urls = v["workers"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                    .unwrap_or_default();
                if token.is_none() {
                    token = v["token"].as_str().filter(|s| !s.is_empty()).map(str::to_string);
                }
            }
        }
        if urls.is_empty() { None } else { Some(RemotePool::new(&urls, token)) }
    }

    fn headers(&self) -> Vec<(String, String)> {
        let mut h = vec![];
        if let Some(t) = &self.token {
            h.push(("Authorization".to_string(), format!("Bearer {t}")));
        }
        h
    }

    fn probe(&self, w: &WorkerEndpoint) {
        *w.last_probe.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        let a = agent(Duration::from_secs(5));
        match http_request(&a, "GET", &format!("{}/v1/health", w.url), &[], None, 1 << 20) {
            Ok(r) if r.status == 200 => {
                let v: Json = serde_json::from_slice(&r.body).unwrap_or(Json::Null);
                w.capacity.store(v["capacity"].as_u64().unwrap_or(1).max(1) as usize, Ordering::Relaxed);
                w.healthy.store(true, Ordering::Relaxed);
            }
            _ => w.healthy.store(false, Ordering::Relaxed),
        }
    }

    /// Jobs the healthy workers run at the same time (0 when none is reachable).
    pub fn capacity(&self) -> usize {
        self.workers
            .iter()
            .filter(|w| w.healthy.load(Ordering::Relaxed))
            .map(|w| w.capacity.load(Ordering::Relaxed))
            .sum()
    }

    /// State of the pool for `GET /api/v1/pool`.
    pub fn status_json(&self) -> Json {
        let ws: Vec<Json> = self
            .workers
            .iter()
            .map(|w| {
                self.reprobe_if_due(w);
                let h = http_request(
                    &agent(Duration::from_secs(3)),
                    "GET",
                    &format!("{}/v1/health", w.url),
                    &[],
                    None,
                    1 << 20,
                )
                .ok()
                .filter(|r| r.status == 200)
                .and_then(|r| serde_json::from_slice::<Json>(&r.body).ok());
                json!({
                    "url": w.url,
                    "healthy": w.healthy.load(Ordering::Relaxed),
                    "capacity": w.capacity.load(Ordering::Relaxed),
                    "running": h.as_ref().and_then(|v| v["running"].as_u64()),
                    "queued": h.as_ref().and_then(|v| v["queued"].as_u64()),
                })
            })
            .collect();
        json!({"enabled": !self.workers.is_empty(), "workers": ws})
    }

    fn reprobe_if_due(&self, w: &WorkerEndpoint) {
        if w.healthy.load(Ordering::Relaxed) {
            return;
        }
        let due = w.last_probe.lock().unwrap_or_else(|e| e.into_inner()).is_none_or(|t| t.elapsed() > RETRY_AFTER);
        if due {
            self.probe(w);
        }
    }

    /// Takes a slot on the least busy healthy worker, waiting while all are full; `None` when no worker is healthy
    /// or the run was cancelled.
    fn acquire(&self, skip: &HashSet<usize>, cancel: &AtomicBool) -> Option<(usize, Slot<'_>)> {
        loop {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            let mut any = false;
            let mut best: Option<(usize, f64)> = None;
            for (i, w) in self.workers.iter().enumerate() {
                if skip.contains(&i) {
                    continue;
                }
                self.reprobe_if_due(w);
                if !w.healthy.load(Ordering::Relaxed) {
                    continue;
                }
                any = true;
                let cap = w.capacity.load(Ordering::Relaxed).max(1);
                let inf = w.inflight.load(Ordering::Relaxed);
                if inf < cap {
                    let load = inf as f64 / cap as f64;
                    if best.is_none_or(|b| load < b.1) {
                        best = Some((i, load));
                    }
                }
            }
            if !any {
                return None;
            }
            if let Some((i, _)) = best {
                let w = &self.workers[i];
                w.inflight.fetch_add(1, Ordering::Relaxed);
                return Some((i, Slot(w)));
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    /// Makes sure the worker has the model with hash `sha`.
    fn ensure_model(&self, w: &WorkerEndpoint, sha: &str, bytes: &[u8]) -> Result<(), String> {
        if w.uploaded.lock().unwrap_or_else(|e| e.into_inner()).contains(sha) {
            return Ok(());
        }
        let h = self.headers();
        let head = http_request(&self.agent, "HEAD", &format!("{}/v1/models/{sha}", w.url), &h, None, 1 << 20)?;
        if head.status != 200 {
            let mut hh = h.clone();
            hh.push(("Content-Type".into(), "application/json".into()));
            let put =
                http_request(&self.agent, "PUT", &format!("{}/v1/models/{sha}", w.url), &hh, Some(bytes), 1 << 20)?;
            if put.status != 204 && put.status != 200 {
                return Err(format!("{} refused the model: {}", w.url, put.error_text()));
            }
        }
        w.uploaded.lock().unwrap_or_else(|e| e.into_inner()).insert(sha.to_string());
        Ok(())
    }

    /// Runs `job` (the body of `POST /v1/jobs`, without the model) on a worker and returns its case results.
    /// Transport failures try the next worker; an `Err` means no worker could be used, and the caller should run locally.
    fn run_job(&self, project: &Project, job: Json, cancel: &AtomicBool) -> Result<Vec<CaseResult>, String> {
        let bytes = serde_json::to_vec(project).map_err(|e| e.to_string())?;
        let sha = sha256_hex(&bytes);
        let mut skip = HashSet::new();
        let mut last_err = String::from("no healthy worker");
        for _ in 0..self.workers.len().max(1) {
            let Some((wi, _slot)) = self.acquire(&skip, cancel) else {
                if cancel.load(Ordering::Relaxed) {
                    let mut r = crate::run::empty_result(project, 0);
                    r.error = Some(crate::run::STOPPED.to_string());
                    return Ok(vec![r]);
                }
                break;
            };
            let w = &self.workers[wi];
            match self.run_on(w, &sha, &bytes, &job, project, cancel) {
                Ok(r) => return Ok(r),
                Err(e) => {
                    last_err = format!("{}: {e}", w.url);
                    w.healthy.store(false, Ordering::Relaxed);
                    *w.last_probe.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
                    w.uploaded.lock().unwrap_or_else(|e| e.into_inner()).clear();
                    skip.insert(wi);
                }
            }
        }
        Err(last_err)
    }

    fn run_on(
        &self,
        w: &WorkerEndpoint,
        sha: &str,
        bytes: &[u8],
        job: &Json,
        project: &Project,
        cancel: &AtomicBool,
    ) -> Result<Vec<CaseResult>, String> {
        self.ensure_model(w, sha, bytes)?;
        let mut body = job.clone();
        body["model_id"] = json!(sha);
        let mut h = self.headers();
        h.push(("Content-Type".into(), "application/json".into()));
        let post = http_request(
            &self.agent,
            "POST",
            &format!("{}/v1/jobs", w.url),
            &h,
            Some(&serde_json::to_vec(&body).map_err(|e| e.to_string())?),
            1 << 20,
        )?;
        if post.status == 400 || post.status == 422 {
            // a model the worker cannot read is the model's problem, not the worker's: report it as a failed case
            let mut r = crate::run::empty_result(project, 0);
            r.error = Some(format!("the worker rejected the job: {}", post.error_text()));
            return Ok(vec![r]);
        }
        if post.status == 404 {
            // the worker lost the model (restart): upload again next time
            return Err("the worker does not know the model any more".into());
        }
        if post.status != 202 && post.status != 200 {
            return Err(format!("HTTP {}: {}", post.status, post.error_text()));
        }
        let id = serde_json::from_slice::<Json>(&post.body)
            .ok()
            .and_then(|v| v["id"].as_str().map(str::to_string))
            .ok_or("no job id in the reply")?;
        let mut cancelled = false;
        loop {
            if cancel.load(Ordering::Relaxed) && !cancelled {
                cancelled = true;
                let _ = http_request(
                    &self.agent,
                    "DELETE",
                    &format!("{}/v1/jobs/{id}", w.url),
                    &self.headers(),
                    None,
                    1 << 20,
                );
            }
            let st = http_request(
                &self.agent,
                "GET",
                &format!("{}/v1/jobs/{id}?wait=20", w.url),
                &self.headers(),
                None,
                16 << 20,
            )?;
            if st.status != 200 {
                return Err(format!("HTTP {}: {}", st.status, st.error_text()));
            }
            let v: Json = serde_json::from_slice(&st.body).map_err(|e| e.to_string())?;
            if state_finished(v["state"].as_str().unwrap_or("")) {
                break;
            }
        }
        let res = http_request(
            &self.agent,
            "GET",
            &format!("{}/v1/jobs/{id}/result", w.url),
            &self.headers(),
            None,
            4 << 30,
        )?;
        let _ = http_request(&self.agent, "DELETE", &format!("{}/v1/jobs/{id}", w.url), &self.headers(), None, 1 << 20);
        if res.status != 200 {
            return Err(format!("HTTP {}: {}", res.status, res.error_text()));
        }
        let v: Json = serde_json::from_slice(&res.body).map_err(|e| e.to_string())?;
        serde_json::from_value::<Vec<CaseResult>>(v["results"].clone())
            .map_err(|e| format!("cannot read the results: {e}"))
    }

    /// One study evaluation on a worker: case `base_case` with `overrides` applied, as case 0 (see
    /// `run::EvalRequest`). `Err` when no worker could be used.
    pub fn eval(
        &self,
        project: &Project,
        base_case: usize,
        overrides: &[(String, f64)],
        mode: EvalMode,
        cancel: &AtomicBool,
    ) -> Result<CaseResult, String> {
        let job = json!({
            "overrides": overrides,
            "base_case": base_case,
            "mode": if mode == EvalMode::KpiOnly { "kpi" } else { "full" },
            "outputs": ["results"],
        });
        let mut rs = self.run_job(project, job, cancel)?;
        rs.pop().ok_or_else(|| "the worker returned no result".to_string())
    }

    /// The given `cases` of the model on a worker (one job). `Err` when no worker could be used.
    pub fn run_cases(
        &self,
        project: &Project,
        cases: &[usize],
        cancel: &AtomicBool,
    ) -> Result<Vec<CaseResult>, String> {
        self.run_job(project, json!({"cases": cases, "outputs": ["results"]}), cancel)
    }
}

/// Query string of `pairs`, percent-encoded (for clients that build URLs).
pub fn query_string(pairs: &[(&str, &str)]) -> String {
    pairs.iter().map(|(k, v)| format!("{}={}", percent_encode(k), percent_encode(v))).collect::<Vec<_>>().join("&")
}
