//! `omp-server`: the single-user local web front end. REST API under `/api/v1` (examples, sessions with open models,
//! parameters, runs, results and plots) plus static files of the browser front end (`web/`). It runs on the engine
//! that `omp-cli` uses ([`super::job`]) and on the assistant tool layer ([`crate::mcp::tools`]) for model edits.
//!
//! The server belongs to one person: it has a single optional bearer token (a non-loopback bind needs it) and no
//! accounts, roles, quotas or multi-tenant isolation. A *session* is an open model held in memory (for example one
//! per browser tab), not a user; any client with the token sees every session. Plain HTTP only: for use beyond the
//! local machine, put a TLS proxy or an SSH tunnel in front.

use crate::mcp::tools::{self, Access, Effect, Local};
use crate::model::Project;
use crate::run::CaseResult;
use omp_core::cloud::client::RemotePool;
use omp_core::cloud::http::{self, Request, Response, Server, ServerOptions};
use omp_core::cloud::job::{self, ExecSpec, Job, JobQueue};
use omp_core::cloud::summary;
use serde_json::{Value as Json, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Settings of the local web front end.
#[derive(Clone)]
pub struct PortalConfig {
    pub bind: String,
    pub token: Option<String>,
    pub static_dir: Option<PathBuf>,
    pub max_runs: usize,
    pub max_sessions: usize,
    pub max_body_mb: usize,
    pub cors_origin: Option<String>,
    pub session_ttl_min: u64,
    pub pool: Option<Arc<RemotePool>>,
}

impl Default for PortalConfig {
    fn default() -> Self {
        PortalConfig {
            bind: "127.0.0.1:8080".into(),
            token: std::env::var("OMP_SERVER_TOKEN").ok().filter(|s| !s.is_empty()),
            static_dir: std::env::var_os("OMP_SERVER_STATIC").map(PathBuf::from),
            max_runs: 2,
            max_sessions: 64,
            max_body_mb: 256,
            cors_origin: None,
            session_ttl_min: 240,
            pool: None,
        }
    }
}

struct Session {
    id: String,
    acc: Local,
    last: Mutex<Instant>,
    modified: AtomicBool,
    runs: Mutex<Vec<String>>,
}

/// The state behind the routes.
pub struct Portal {
    cfg: PortalConfig,
    sessions: Mutex<HashMap<String, Arc<Session>>>,
    queue: Arc<JobQueue>,
    run_session: Mutex<HashMap<String, String>>,
    started: Instant,
    counter: Mutex<u64>,
}

type Res = Result<Response, Response>;

fn bad(msg: &str) -> Response {
    Response::error("bad_request", msg)
}

fn not_found(msg: &str) -> Response {
    Response::error("not_found", msg)
}

impl Portal {
    pub fn new(cfg: PortalConfig) -> Arc<Portal> {
        crate::init_runtime();
        let queue = JobQueue::start(cfg.max_runs, 64, "r");
        Arc::new(Portal {
            cfg,
            sessions: Mutex::new(HashMap::new()),
            queue,
            run_session: Mutex::new(HashMap::new()),
            started: Instant::now(),
            counter: Mutex::new(0),
        })
    }

    pub fn handle(&self, req: &Request) -> Response {
        self.prune();
        let seg = req.segments();
        if seg.first() == Some(&"api") {
            let open = req.method == "GET" && seg.get(1) == Some(&"v1") && seg.get(2) == Some(&"health");
            if !open && let Some(r) = http::check_token(req, self.cfg.token.as_deref()) {
                return r;
            }
            return match self.api(req, &seg) {
                Ok(r) | Err(r) => r,
            };
        }
        self.static_file(req)
    }

    fn prune(&self) {
        let ttl = Duration::from_secs(self.cfg.session_ttl_min * 60);
        let dead: Vec<String> = {
            let g = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
            g.iter()
                .filter(|(_, s)| s.last.lock().unwrap_or_else(|e| e.into_inner()).elapsed() > ttl)
                .map(|(k, _)| k.clone())
                .collect()
        };
        for id in dead {
            self.close_session(&id);
        }
    }

    fn close_session(&self, sid: &str) -> bool {
        let s = self.sessions.lock().unwrap_or_else(|e| e.into_inner()).remove(sid);
        let Some(s) = s else { return false };
        for r in s.runs.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            self.queue.cancel_or_forget(r);
            self.run_session.lock().unwrap_or_else(|e| e.into_inner()).remove(r);
        }
        true
    }

    fn next_id(&self, prefix: &str) -> String {
        let mut c = self.counter.lock().unwrap_or_else(|e| e.into_inner());
        *c += 1;
        format!("{prefix}-{:x}{:03x}", job::nanos() & 0xffff_ffff, *c & 0xfff)
    }

    fn session(&self, sid: &str) -> Result<Arc<Session>, Response> {
        let s = self
            .sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(sid)
            .cloned()
            .ok_or_else(|| not_found(&format!("no session {sid}")))?;
        *s.last.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
        Ok(s)
    }

    fn job_of(&self, rid: &str) -> Result<Arc<Job>, Response> {
        self.queue.get(rid).ok_or_else(|| not_found(&format!("no run {rid}")))
    }

    /// A copy of the session's model (the whole model, also while a subassembly is open).
    fn snapshot(&self, s: &Session) -> Result<Project, Response> {
        let slot: Arc<Mutex<Option<Project>>> = Arc::new(Mutex::new(None));
        let s2 = slot.clone();
        s.acc
            .edit(
                "snapshot",
                Box::new(move |c| {
                    *s2.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some(crate::subassembly::rooted(c.project).into_owned());
                    Ok(Json::Null)
                }),
            )
            .map_err(|e| Response::error("internal", &e))?;
        let p = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        p.ok_or_else(|| Response::error("internal", "no model"))
    }

    fn read<F: FnOnce(&Project) -> Json + Send + 'static>(&self, s: &Session, f: F) -> Res {
        s.acc
            .edit("read", Box::new(move |c| Ok(f(c.project))))
            .map(|v| Response::json(200, &v))
            .map_err(|e| Response::error("internal", &e))
    }

    fn set_model(&self, s: &Session, p: Project) -> Result<(), Response> {
        s.acc
            .edit(
                "open",
                Box::new(move |c| {
                    *c.project = p;
                    c.results.clear();
                    c.touched = true;
                    c.replaced = true;
                    Ok(Json::Null)
                }),
            )
            .map(|_| ())
            .map_err(|e| Response::error("internal", &e))
    }

    fn summary(&self, s: &Session) -> Res {
        let sid = s.id.clone();
        let modified = s.modified.load(Ordering::Relaxed);
        let has_results = s
            .runs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|r| self.queue.get(r).is_some_and(|j| j.state().finished()));
        self.read(s, move |p| summary_json(&sid, p, has_results, modified))
    }

    fn tool(&self, s: &Session, name: &str, args: Json) -> Result<String, Response> {
        let cancel = Arc::new(AtomicBool::new(false));
        s.modified.store(true, Ordering::Relaxed);
        tools::call_tool(&s.acc, name, &args, &cancel).map_err(|e| bad(&e))
    }

    // ------------------------------------------------------------------------------------------ routing

    fn api(&self, req: &Request, seg: &[&str]) -> Res {
        if seg.get(1) != Some(&"v1") {
            return Err(not_found("the API is under /api/v1"));
        }
        let m = req.method.as_str();
        let rest = &seg[2..];
        match (m, rest) {
            ("GET", ["health"]) => {
                let (running, queued) = self.queue.counts();
                Ok(Response::json(
                    200,
                    &json!({"status": "ok", "version": crate::VERSION, "uptime_s": self.started.elapsed().as_secs_f64(), "sessions": self.sessions.lock().unwrap_or_else(|e| e.into_inner()).len(), "runs_active": running, "runs_queued": queued}),
                ))
            }
            ("GET", ["version"]) => {
                static LINES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
                let lines = LINES.get_or_init(crate::versions::lines);
                Ok(Response::json(200, &json!({"omp": crate::VERSION, "chrono": crate::chrono::chrono_version(), "libraries": lines})))
            }
            ("GET", ["pool"]) => Ok(Response::json(200, &self.cfg.pool.as_ref().map(|p| p.status_json()).unwrap_or(json!({"enabled": false, "workers": []})))),
            ("GET", ["examples"]) => Ok(self.examples(req)),
            ("GET", ["examples", id]) => self.example(id, false),
            ("GET", ["examples", id, "model"]) => self.example(id, true),
            ("GET", ["library", "components"]) => Ok(library_list(req)),
            ("GET", ["library", "components", kind]) => library_kind(kind),
            ("POST", ["sessions"]) => self.open_session(req),
            ("GET", ["sessions"]) => {
                let ss: Vec<Arc<Session>> = self.sessions.lock().unwrap_or_else(|e| e.into_inner()).values().cloned().collect();
                let mut out = vec![];
                for s in ss {
                    if let Ok(r) = self.summary(&s) {
                        out.push(serde_json::from_slice::<Json>(&r.body).unwrap_or(Json::Null));
                    }
                }
                Ok(Response::json(200, &json!({"sessions": out})))
            }
            ("GET", ["sessions", sid]) => self.summary(&*self.session(sid)?),
            ("DELETE", ["sessions", sid]) => {
                if self.close_session(sid) {
                    Ok(Response::empty(204))
                } else {
                    Err(not_found(&format!("no session {sid}")))
                }
            }
            ("GET", ["sessions", sid, "model"]) => {
                let p = self.snapshot(&*self.session(sid)?)?;
                let r = Response::json(200, &serde_json::to_value(&p).unwrap_or(Json::Null));
                Ok(if req.q("download") == Some("1") { r.with_header("Content-Disposition", &format!("attachment; filename=\"{}.omp.json\"", file_safe(&p.name))) } else { r })
            }
            ("PUT", ["sessions", sid, "model"]) => {
                let s = self.session(sid)?;
                let p = job::load_model_bytes(&req.body).map_err(|e| Response::error("invalid_model", &e))?;
                self.set_model(&s, p)?;
                s.modified.store(true, Ordering::Relaxed);
                self.summary(&s)
            }
            ("GET", ["sessions", sid, "map"]) => self.read(&*self.session(sid)?, |p| map_json(p)),
            ("GET", ["sessions", sid, "check"]) => self.read(&*self.session(sid)?, |p| {
                let issues = crate::validate::validate(p);
                json!({
                    "errors": issues.iter().filter(|i| i.error).count(),
                    "warnings": issues.iter().filter(|i| !i.error).count(),
                    "issues": issues.iter().map(|i| json!({"error": i.error, "component": i.comp, "text": i.text(p)})).collect::<Vec<_>>(),
                })
            }),
            ("GET", ["sessions", sid, "params"]) => self.read(&*self.session(sid)?, |p| params_json(p)),
            ("PATCH", ["sessions", sid, "params"]) => self.patch_params(&*self.session(sid)?, req),
            ("PATCH", ["sessions", sid, "components", comp]) => self.patch_component(&*self.session(sid)?, comp, req),
            ("PUT", ["sessions", sid, "study"]) => {
                let s = self.session(sid)?;
                let text = self.tool(&s, "set_study", req.json().map_err(|e| bad(&e))?)?;
                Ok(Response::json(200, &json!({"ok": true, "text": text})))
            }
            ("POST", ["sessions", sid, "tools", name]) => {
                let s = self.session(sid)?;
                match tools::tool_def(name) {
                    None => return Err(bad(&format!("unknown tool '{name}'"))),
                    Some(d) if matches!(d.effect, Effect::Files | Effect::Runs) => {
                        return Err(Response::error("forbidden", &format!("tool '{name}' reads files or runs studies: use the runs and download endpoints")).tap_status(403));
                    }
                    Some(_) => {}
                }
                let text = self.tool(&s, name, req.json().map_err(|e| bad(&e))?)?;
                Ok(Response::json(200, &json!({"ok": true, "text": text})))
            }
            ("POST", ["sessions", sid, "runs"]) => self.start_run(&*self.session(sid)?, req),
            ("GET", ["sessions", sid, "runs"]) => {
                let s = self.session(sid)?;
                let ids = s.runs.lock().unwrap_or_else(|e| e.into_inner()).clone();
                let runs: Vec<Json> = ids.iter().filter_map(|r| self.queue.get(r)).map(|j| run_status(&j, sid)).collect();
                Ok(Response::json(200, &json!({"runs": runs})))
            }
            ("GET" | "DELETE", ["sessions", _, "runs", rid]) | ("GET" | "DELETE", ["runs", rid]) => self.run_one(m, rid, req),
            ("GET", ["runs", rid, tail @ ..]) => self.run_results(rid, tail, req),
            ("GET", ["sessions", _sid, "runs", rid, tail @ ..]) => self.run_results(rid, tail, req),
            _ => Err(not_found("unknown endpoint")),
        }
    }

    // ------------------------------------------------------------------------------------------ examples

    fn examples(&self, req: &Request) -> Response {
        let q = req.q("q");
        let dim = req.q("dim");
        let want = req.q("physics").and_then(crate::library::Physics::parse);
        let list = crate::demo_registry::list_examples_json(q, dim, want);
        Response::json(200, &json!({"examples": list}))
    }

    fn example(&self, id: &str, model_only: bool) -> Res {
        let p = job::example_project(id).map_err(|e| not_found(&e))?;
        if model_only {
            return Ok(Response::json(200, &serde_json::to_value(&p).unwrap_or(Json::Null)));
        }
        let (i, demo_id, topic, dim) =
            crate::demo_registry::example_meta(id).ok_or_else(|| not_found("no such example"))?;
        let mut v = summary_json("", &p, false, false);
        v["index"] = json!(i);
        v["id"] = json!(demo_id);
        v["topic"] = json!(topic);
        v["dim"] = json!(dim);
        v["description"] = json!(p.description);
        v["n_components"] = json!(p.components.len());
        v["n_connections"] = json!(p.connections.len());
        v.as_object_mut().map(|o| o.remove("session"));
        Ok(Response::json(200, &v))
    }

    // ------------------------------------------------------------------------------------------ sessions

    fn open_session(&self, req: &Request) -> Res {
        if self.sessions.lock().unwrap_or_else(|e| e.into_inner()).len() >= self.cfg.max_sessions {
            return Err(Response::error("busy", "too many open sessions"));
        }
        let p = if req.q("upload") == Some("1") {
            job::load_model_bytes(&req.body).map_err(|e| Response::error("invalid_model", &e))?
        } else {
            let b = req.json().map_err(|e| bad(&e))?;
            if let Some(e) = b["example"].as_str() {
                job::example_project(e).map_err(|e| not_found(&e))?
            } else if !b["model"].is_null() {
                job::load_model_value(b["model"].clone()).map_err(|e| Response::error("invalid_model", &e))?
            } else if b["empty"].as_bool() == Some(true) {
                Project { name: b["name"].as_str().unwrap_or("untitled").to_string(), ..Default::default() }
            } else {
                return Err(bad("give \"example\", \"model\" or \"empty\": true"));
            }
        };
        let s = Arc::new(Session {
            id: self.next_id("s"),
            acc: Local::new(),
            last: Mutex::new(Instant::now()),
            modified: AtomicBool::new(false),
            runs: Mutex::new(vec![]),
        });
        self.set_model(&s, p)?;
        self.sessions.lock().unwrap_or_else(|e| e.into_inner()).insert(s.id.clone(), s.clone());
        let mut r = self.summary(&s)?;
        r.status = 201;
        Ok(r)
    }

    fn patch_params(&self, s: &Session, req: &Request) -> Res {
        let b = req.json().map_err(|e| bad(&e))?;
        for n in b["add_cases"].as_array().cloned().unwrap_or_default() {
            self.tool(s, "add_case", json!({"name": n}))?;
        }
        if let Some(set) = b["set"].as_object() {
            let case = b["case"].as_u64().map(|c| c as usize);
            for (name, v) in set {
                let args = match (v, case) {
                    (Json::Array(_), _) => json!({"name": name, "values": v}),
                    (_, Some(k)) => {
                        // one case of a parameter: change that entry of the current values
                        let cur = self.read(s, |p| params_json(p))?;
                        let cur: Json = serde_json::from_slice(&cur.body).unwrap_or(Json::Null);
                        let mut vals: Vec<Json> = cur["params"]
                            .as_array()
                            .into_iter()
                            .chain(cur["choice_params"].as_array())
                            .flatten()
                            .find(|p| p["name"] == json!(name))
                            .and_then(|p| p["values"].as_array().cloned())
                            .ok_or_else(|| {
                                bad(&format!("'{name}' is not a case parameter yet: give a value for every case"))
                            })?;
                        if k >= vals.len() {
                            return Err(bad(&format!("case {k} out of range")));
                        }
                        vals[k] = v.clone();
                        json!({"name": name, "values": vals})
                    }
                    _ => json!({"name": name, "value": v}),
                };
                self.tool(s, "set_case_param", args)?;
            }
        }
        self.read(s, |p| params_json(p))
    }

    fn patch_component(&self, s: &Session, comp: &str, req: &Request) -> Res {
        let b = req.json().map_err(|e| bad(&e))?;
        let params = b["params"].clone();
        if !params.is_object() {
            return Err(bad("body needs \"params\": {key: value}"));
        }
        let cref = comp.parse::<u64>().map(|n| json!(n)).unwrap_or_else(|_| json!(comp));
        let note = self.tool(s, "set_params", json!({"component": cref, "params": params}))?;
        let c = comp.to_string();
        let comp_json = self.read(s, move |p| {
            let id = c.parse::<u32>().ok().or_else(|| p.components.iter().find(|x| x.name == c).map(|x| x.id));
            id.and_then(|id| p.comp(id)).map(comp_json).unwrap_or(Json::Null)
        })?;
        let cj: Json = serde_json::from_slice(&comp_json.body).unwrap_or(Json::Null);
        Ok(Response::json(200, &json!({"component": cj, "note": note})))
    }

    // ------------------------------------------------------------------------------------------ runs

    fn start_run(&self, s: &Session, req: &Request) -> Res {
        let b = req.json().map_err(|e| bad(&e))?;
        let project = self.snapshot(s)?;
        let issues = crate::subassembly::validate(&project);
        let errors: Vec<String> = issues.iter().filter(|i| i.error).map(|i| i.text(&project)).collect();
        if !errors.is_empty() {
            let mut r = Response::json(
                422,
                &json!({"error": {"code": "invalid_model", "message": format!("the model has {} error(s)", errors.len())}, "issues": errors}),
            );
            r.status = 422;
            return Err(r);
        }
        let ncases = project.cases.cases.len().max(1);
        let mut spec = ExecSpec::active(&project);
        if let Some(c) = b["cases"].as_array() {
            let cs: Vec<usize> = c.iter().filter_map(|x| x.as_u64().map(|v| v as usize)).collect();
            if let Some(bad_i) = cs.iter().find(|i| **i >= ncases) {
                return Err(bad(&format!("case {bad_i} out of range (the model has {ncases} cases)")));
            }
            spec.cases = cs;
        }
        if let Some(ov) = b["overrides"].as_array() {
            let mut v = vec![];
            for o in ov {
                match (o.get(0).and_then(|x| x.as_str()), o.get(1).and_then(|x| x.as_f64())) {
                    (Some(n), Some(x)) => v.push((n.to_string(), x)),
                    _ => return Err(bad("overrides are [name, number] pairs")),
                }
            }
            spec.base_case = spec.cases.first().copied().unwrap_or(0);
            spec.cases = vec![0];
            spec.overrides = Some(v);
        }
        if spec.cases.is_empty() {
            return Err(bad("no case to run (no active case)"));
        }
        if b["remote"].as_bool() == Some(true) {
            match &self.cfg.pool {
                Some(p) if p.capacity() > 0 => spec.remote = Some(p.clone()),
                _ => return Err(Response::error("conflict", "no worker pool is available")),
            }
        }
        let mut outputs = vec!["results".to_string()];
        if b["keep_frames"].as_bool() == Some(false) {
            outputs.push("light".into());
        }
        let job = self
            .queue
            .submit(Some(s.id.clone()), Arc::new(project), spec, outputs)
            .map_err(|e| Response::error("busy", &e))?;
        {
            let mut runs = s.runs.lock().unwrap_or_else(|e| e.into_inner());
            runs.push(job.id.clone());
            // old finished runs of a session are dropped (their results can be large)
            while runs.len() > 8 {
                let old = runs.remove(0);
                self.queue.cancel_or_forget(&old);
            }
        }
        self.run_session.lock().unwrap_or_else(|e| e.into_inner()).insert(job.id.clone(), s.id.clone());
        Ok(Response::json(202, &json!({"run": job.id, "state": job.state().name()})))
    }

    fn run_one(&self, m: &str, rid: &str, req: &Request) -> Res {
        let job = self.job_of(rid)?;
        let sid = self.run_session.lock().unwrap_or_else(|e| e.into_inner()).get(rid).cloned().unwrap_or_default();
        if m == "DELETE" {
            let finished = job.state().finished();
            self.queue.cancel_or_forget(rid);
            if finished {
                if let Some(sid) = self.run_session.lock().unwrap_or_else(|e| e.into_inner()).remove(rid)
                    && let Ok(s) = self.session(&sid)
                {
                    s.runs.lock().unwrap_or_else(|e| e.into_inner()).retain(|r| r != rid);
                }
                return Ok(Response::json(202, &json!({"run": rid, "state": "deleted"})));
            }
            return Ok(Response::json(202, &json!({"run": rid, "state": "cancelling"})));
        }
        let wait = req.q("wait").and_then(|w| w.parse::<f64>().ok()).unwrap_or(0.0).clamp(0.0, 30.0);
        if wait > 0.0 {
            job.wait_change(job.state(), Duration::from_secs_f64(wait));
        }
        Ok(Response::json(200, &run_status(&job, &sid)))
    }

    fn run_results(&self, rid: &str, tail: &[&str], req: &Request) -> Res {
        let job = self.job_of(rid)?;
        if let ["log"] = tail {
            let from = req.q("from").and_then(|f| f.parse().ok()).unwrap_or(0);
            let (lines, next) = job.log_from(from);
            return Ok(Response::json(200, &json!({"from": from, "lines": lines, "next": next})));
        }
        if !job.state().finished() {
            return Err(Response::error("conflict", "the run has not finished"));
        }
        let max_points = req.q("max_points").and_then(|v| v.parse().ok()).unwrap_or(2000usize).clamp(4, 200_000);
        match tail {
            ["results"] => Ok(Response::json(
                200,
                &job.with_results(|rs| json!({"cases": rs.iter().map(summary::case_summary).collect::<Vec<_>>()})),
            )),
            ["ompr"] => omp_core::cloud::worker::ompr_bytes(&job.project, &job.results())
                .map(|b| {
                    Response::bytes(200, "application/x-hdf5", b).with_header(
                        "Content-Disposition",
                        &format!("attachment; filename=\"{}.ompr\"", file_safe(&job.project.name)),
                    )
                })
                .map_err(|e| Response::error("internal", &e)),
            ["export"] => self.export(&job, req),
            ["cases", c, rest @ ..] => {
                let case: usize = c.parse().map_err(|_| bad("the case is a number"))?;
                job.with_results(|rs| {
                    let r = rs
                        .iter()
                        .find(|r| r.case == case)
                        .ok_or_else(|| not_found(&format!("no results for case {case}")))?;
                    case_endpoint(r, rest, req, max_points)
                })
            }
            _ => Err(not_found("unknown results endpoint")),
        }
    }

    fn export(&self, job: &Job, req: &Request) -> Res {
        let case = req.q("case").and_then(|c| c.parse::<usize>().ok());
        let fmt = req.q("format").unwrap_or("csv");
        let rs = job.results();
        let name = file_safe(&job.project.name);
        let dl = |ct: &str, ext: &str, body: Vec<u8>| {
            Response::bytes(200, ct, body)
                .with_header("Content-Disposition", &format!("attachment; filename=\"{name}.{ext}\""))
        };
        match fmt {
            "csv" => crate::export::export_csv_to_string(&rs, case, &crate::export::CsvOptions::default())
                .map(|s| dl("text/csv; charset=utf-8", "csv", s.into_bytes()))
                .map_err(|e| bad(&e)),
            "json" => {
                let r = crate::export::select_case(&rs, case).map_err(|e| bad(&e))?;
                Ok(Response::json(200, &serde_json::to_value(summary::light(r)).unwrap_or(Json::Null)))
            }
            "vtu" => {
                let r = crate::export::select_case(&rs, case).map_err(|e| bad(&e))?;
                crate::export::export_vtu_to_string(r, &crate::export::VtkOptions::default())
                    .map(|(x, _)| dl("application/xml", "vtu", x.into_bytes()))
                    .map_err(|e| bad(&e))
            }
            "hdf5" | "vtkhdf" => {
                let r = crate::export::select_case(&rs, case).map_err(|e| bad(&e))?;
                let tmp =
                    std::env::temp_dir().join(format!("omp-portal-{}-{}.vtkhdf", std::process::id(), job::nanos()));
                let res = crate::export::export_vtkhdf(&tmp, r, &crate::export::VtkOptions::default())
                    .and_then(|_| std::fs::read(&tmp).map_err(|e| e.to_string()));
                let _ = std::fs::remove_file(&tmp);
                res.map(|b| dl("application/x-hdf5", "vtkhdf", b)).map_err(|e| bad(&e))
            }
            other => Err(bad(&format!("unknown format '{other}' (csv, json, vtu, hdf5)"))),
        }
    }

    // ------------------------------------------------------------------------------------------ static files

    fn static_file(&self, req: &Request) -> Response {
        if req.method != "GET" && req.method != "HEAD" {
            return Response::error("not_found", "not found");
        }
        let Some(root) = static_root(&self.cfg) else {
            return Response::text(404, "omp-server: no web front end found (build web/ or pass --static-dir)\n");
        };
        let rel = req.path.trim_start_matches('/');
        if rel.split('/').any(|s| s == ".." || s.contains('\\') || s.contains('\0')) {
            return Response::error("bad_request", "bad path");
        }
        let mut file = root.join(if rel.is_empty() { "index.html" } else { rel });
        if file.is_dir() {
            file = file.join("index.html");
        }
        let read = std::fs::read(&file).ok().map(|b| (b, file.to_string_lossy().into_owned()));
        // single-page application routing: unknown paths without an extension get index.html
        let read = read.or_else(|| {
            if rel.rsplit('/').next().is_some_and(|l| l.contains('.')) {
                None
            } else {
                std::fs::read(root.join("index.html")).ok().map(|b| (b, "index.html".into()))
            }
        });
        match read {
            Some((b, name)) => Response::bytes(200, http::mime_of(&name), b),
            None => Response::text(404, "not found\n"),
        }
    }
}

trait TapStatus {
    fn tap_status(self, s: u16) -> Self;
}

impl TapStatus for Response {
    fn tap_status(mut self, s: u16) -> Self {
        self.status = s;
        self
    }
}

fn static_root(cfg: &PortalConfig) -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = vec![];
    if let Some(d) = &cfg.static_dir {
        cands.push(d.clone());
    }
    cands.push(PathBuf::from("web/dist"));
    cands.push(PathBuf::from("web"));
    if let Ok(exe) = std::env::current_exe()
        && let Some(d) = exe.parent()
    {
        cands.push(d.join("static"));
    }
    cands.into_iter().find(|d| d.join("index.html").is_file())
}

fn file_safe(s: &str) -> String {
    let t: String = s.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
    if t.is_empty() { "model".into() } else { t }
}

fn run_status(job: &Job, sid: &str) -> Json {
    let mut st = job.status_json();
    if let Some(o) = st.as_object_mut() {
        if let Some(id) = o.remove("id") {
            o.insert("run".into(), id);
        }
        o.insert("session".into(), json!(sid));
    }
    st
}

fn case_endpoint(r: &CaseResult, rest: &[&str], req: &Request, max_points: usize) -> Res {
    match rest {
        ["channels"] => Ok(Response::json(200, &json!({"channels": summary::channels_json(r, req.q("q"))}))),
        ["series"] => {
            let ch: Vec<String> = req
                .q("channels")
                .map(|c| c.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect())
                .unwrap_or_default();
            if ch.is_empty() {
                return Err(bad("channels=<index or Component|name>,... is required"));
            }
            summary::series_json(r, &ch, max_points).map(|v| Response::json(200, &v)).map_err(|e| bad(&e))
        }
        ["curves", k] => {
            let k: usize = k.parse().map_err(|_| bad("the curve is a number"))?;
            let c = r.curves.get(k).ok_or_else(|| not_found("no such curve"))?;
            let (x, y) = summary::decimate(&c.x, &c.y, max_points);
            Ok(Response::json(
                200,
                &json!({"component": c.comp, "name": c.name, "x_name": c.x_name, "x_unit": c.x_unit, "unit": c.unit, "x": x, "y": y, "log_x": c.log_x, "log_y": c.log_y}),
            ))
        }
        ["modes"] => Ok(Response::json(
            200,
            &json!({"modes": r.modes.iter().enumerate().map(|(i, m)| json!({"index": i, "freq_hz": m.freq, "damping": m.damping, "eff_mass": m.eff_mass, "frames": m.frames.len()})).collect::<Vec<_>>()}),
        )),
        ["modes", k] => {
            let k: usize = k.parse().map_err(|_| bad("the mode is a number"))?;
            let m = r.modes.get(k).ok_or_else(|| not_found("no such mode"))?;
            let frames: Vec<Json> =
                m.frames.iter().map(|f| json!({"t": f.t, "bodies": f.bodies, "nodes": f.nodes})).collect();
            Ok(Response::json(
                200,
                &json!({"index": k, "freq_hz": m.freq, "damping": m.damping, "eff_mass": m.eff_mass, "frames": frames}),
            ))
        }
        ["spectra"] => Ok(Response::json(
            200,
            &json!({"spectra": r.spectra.iter().enumerate().map(|(i, s)| json!({"index": i, "component": s.comp, "name": s.name, "unit": s.unit, "points": s.freq.len()})).collect::<Vec<_>>()}),
        )),
        ["spectra", k] => {
            let k: usize = k.parse().map_err(|_| bad("the spectrum is a number"))?;
            let s = r.spectra.get(k).ok_or_else(|| not_found("no such spectrum"))?;
            let (f, d) = summary::decimate(&s.freq, &s.data, max_points);
            Ok(Response::json(
                200,
                &json!({"index": k, "component": s.comp, "name": s.name, "unit": s.unit, "freq": f, "data": d}),
            ))
        }
        ["fields"] => Ok(Response::json(
            200,
            &json!({"fields": r.fields.iter().enumerate().map(|(i, f)| json!({"index": i, "component": f.comp, "name": f.name, "unit": f.unit, "freqs": f.freqs, "vertices": f.verts.len(), "triangles": f.tris.len()})).collect::<Vec<_>>()}),
        )),
        ["fields", k] => {
            // mesh plus the complex values at one frequency of the sweep (`?freq=<index>`, default 0)
            let k: usize = k.parse().map_err(|_| bad("the field is a number"))?;
            let f = r.fields.get(k).ok_or_else(|| not_found("no such field"))?;
            let fi: usize = req.q("freq").and_then(|v| v.parse().ok()).unwrap_or(0);
            let vals = f.values.get(fi).ok_or_else(|| not_found("no such frequency index"))?;
            let re: Vec<f32> = vals.iter().map(|v| v[0]).collect();
            let im: Vec<f32> = vals.iter().map(|v| v[1]).collect();
            Ok(Response::json(
                200,
                &json!({
                    "index": k, "component": f.comp, "name": f.name, "unit": f.unit, "freq_index": fi, "freq": f.freqs.get(fi),
                    "verts": f.verts, "tris": f.tris, "kinds": f.kinds, "lines": f.lines, "points": f.points, "re": re, "im": im,
                }),
            ))
        }
        ["frames"] => {
            let f0 = r.frame_at(0);
            Ok(Response::json(
                200,
                &json!({
                    "count": r.frame_count(), "t": r.frame_times(),
                    "bodies": f0.as_ref().map(|f| f.bodies.len()).unwrap_or(0), "nodes": f0.as_ref().map(|f| f.nodes.len()).unwrap_or(0),
                    "field_name": r.field_name,
                }),
            ))
        }
        ["frames", k] => {
            let k: usize = k.parse().map_err(|_| bad("the frame is a number"))?;
            let f =
                r.frame_at(k).ok_or_else(|| not_found("no such frame (empty when the run dropped its frames)"))?;
            Ok(Response::json(
                200,
                &json!({"index": k, "t": f.t, "bodies": f.bodies, "nodes": f.nodes, "field": f.field, "field_name": r.field_name, "stress": f.stress}),
            ))
        }
        ["plot.svg"] => {
            let spec: Vec<String> = req
                .q("channels")
                .map(|c| c.split(',').map(|s| s.trim().to_string()).collect())
                .unwrap_or_else(|| vec!["0".into()]);
            let mut idx = vec![];
            for s in &spec {
                idx.push(summary::find_channel(r, s).ok_or_else(|| bad(&format!("no channel '{s}'")))?);
            }
            let w = req.q("w").and_then(|v| v.parse().ok()).unwrap_or(900.0f64).clamp(200.0, 4000.0);
            let h = req.q("h").and_then(|v| v.parse().ok()).unwrap_or(420.0f64).clamp(120.0, 3000.0);
            Ok(Response::bytes(
                200,
                "image/svg+xml",
                plot_svg(r, &idx, w, h, req.q("title").unwrap_or(""), max_points).into_bytes(),
            ))
        }
        _ => Err(not_found("unknown results endpoint")),
    }
}

// ---------------------------------------------------------------------------------------------- JSON views

fn summary_json(sid: &str, p: &Project, has_results: bool, modified: bool) -> Json {
    json!({
        "session": sid, "name": p.name, "components": p.components.len(), "connections": p.connections.len(),
        "study": {"kind": format!("{:?}", p.study.kind), "t_end": p.study.t_end, "dt": p.study.dt, "out_dt": p.study.out_dt},
        "cases": p.cases.cases.iter().enumerate().map(|(i, c)| json!({"index": i, "name": c.name, "active": c.active})).collect::<Vec<_>>(),
        "params": p.cases.params.iter().map(|x| json!({"name": x.name, "unit": x.unit, "description": x.description, "values": x.values})).collect::<Vec<_>>(),
        "choice_params": p.cases.choice_params.iter().map(|x| json!({"name": x.name, "options": x.options, "values": x.values})).collect::<Vec<_>>(),
        "has_results": has_results, "modified": modified,
    })
}

fn params_json(p: &Project) -> Json {
    let s = summary_json("", p, false, false);
    json!({"params": s["params"], "choice_params": s["choice_params"], "cases": s["cases"]})
}

fn comp_json(c: &crate::model::Component) -> Json {
    let ifs: Vec<Json> = crate::library::def(&c.kind)
        .map(|d| d.interfaces.iter().map(|i| json!({"name": i.name, "domain": format!("{:?}", i.domain), "side": format!("{:?}", i.side)})).collect())
        .unwrap_or_else(|| c.sub.as_ref().map(|s| s.ports.iter().map(|i| json!({"name": i.name, "domain": format!("{:?}", i.domain), "side": format!("{:?}", i.side)})).collect()).unwrap_or_default());
    json!({
        "id": c.id, "kind": c.kind, "name": c.name, "pos": c.pos, "size": c.size, "interfaces": ifs,
        "params": c.params.iter().map(|(k, v)| (k.clone(), json!(v.display()))).collect::<serde_json::Map<String, Json>>(),
    })
}

fn map_json(p: &Project) -> Json {
    json!({
        "components": p.components.iter().map(comp_json).collect::<Vec<_>>(),
        "connections": p.connections.iter().map(|c| json!({"a": {"comp": c.a.comp, "interface": c.a.interface}, "b": {"comp": c.b.comp, "interface": c.b.interface}, "pts": c.pts})).collect::<Vec<_>>(),
        "notes": p.notes.iter().map(|n| json!({"pos": n.pos, "text": n.text})).collect::<Vec<_>>(),
    })
}

fn dim_str(d: crate::library::Dim) -> &'static str {
    match d {
        crate::library::Dim::D0 => "0D",
        crate::library::Dim::D1 => "1D",
        crate::library::Dim::D2 => "2D",
        crate::library::Dim::D3 => "3D",
    }
}

fn library_list(req: &Request) -> Response {
    let q = req.q("q").map(|s| s.to_lowercase());
    let dim = req.q("dim").map(|s| s.to_lowercase());
    let phys = req.q("physics").and_then(crate::library::Physics::parse);
    let list: Vec<Json> = crate::library::library()
        .iter()
        .filter(|d| {
            q.as_ref().is_none_or(|q| d.kind.to_lowercase().contains(q) || d.name.to_lowercase().contains(q) || d.description.to_lowercase().contains(q))
                && dim.as_ref().is_none_or(|x| dim_str(d.dim).to_lowercase() == *x)
                && phys.is_none_or(|w| d.physics().contains(&w))
        })
        .map(|d| json!({"kind": d.kind, "name": d.name, "dim": dim_str(d.dim), "category": d.cat.name(), "description": d.description}))
        .collect();
    Response::json(200, &json!({"components": list}))
}

fn library_kind(kind: &str) -> Res {
    let d = crate::library::def(kind).ok_or_else(|| not_found(&format!("no component kind '{kind}'")))?;
    Ok(Response::json(
        200,
        &json!({
            "kind": d.kind, "name": d.name, "dim": dim_str(d.dim), "category": d.cat.name(), "description": d.description,
            "interfaces": d.interfaces.iter().map(|i| json!({"name": i.name, "domain": format!("{:?}", i.domain), "side": format!("{:?}", i.side)})).collect::<Vec<_>>(),
            "attributes": d.params.iter().map(|p| json!({
                "key": p.key, "label": p.label, "group": p.group, "kind": crate::mcp::params::kind_str(&p.kind),
                "default": p.default.display(), "help": p.help,
                "choices": p.kind.choice_options(),
            })).collect::<Vec<_>>(),
        }),
    ))
}

// ---------------------------------------------------------------------------------------------- SVG plot

fn xml_esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn num_label(v: f64) -> String {
    if v == 0.0 {
        "0".into()
    } else if v.abs() < 1e-3 || v.abs() >= 1e5 {
        format!("{v:.2e}")
    } else {
        let s = format!("{v:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// A line plot of the channels `idx` of a case against time (stand-alone SVG).
pub fn plot_svg(r: &CaseResult, idx: &[usize], w: f64, h: f64, title: &str, max_points: usize) -> String {
    const COLORS: [&str; 8] = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"];
    let (ml, mr, mt, mb) = (72.0, 20.0, 34.0, 44.0);
    let time = r.time_cow();
    let series: Vec<(usize, Vec<f64>, Vec<f64>)> = idx
        .iter()
        .map(|&i| {
            let ch = r.channel_cow(i);
            let (x, y) = summary::decimate(&time, &ch, max_points);
            (i, x, y)
        })
        .collect();
    let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for (_, x, y) in &series {
        for (&a, &b) in x.iter().zip(y) {
            if a.is_finite() && b.is_finite() {
                x0 = x0.min(a);
                x1 = x1.max(a);
                y0 = y0.min(b);
                y1 = y1.max(b);
            }
        }
    }
    if !(x0 < x1) {
        x1 = x0 + 1.0;
    }
    if !(y0.is_finite() && y1.is_finite()) {
        y0 = 0.0;
        y1 = 1.0;
    }
    if y1 - y0 < 1e-12 * y0.abs().max(1e-300) || y1 == y0 {
        let d = if y0 == 0.0 { 1.0 } else { y0.abs() * 0.05 };
        y0 -= d;
        y1 += d;
    } else {
        let pad = 0.04 * (y1 - y0);
        y0 -= pad;
        y1 += pad;
    }
    let (pw, ph) = (w - ml - mr, h - mt - mb);
    let sx = |x: f64| ml + (x - x0) / (x1 - x0) * pw;
    let sy = |y: f64| mt + (1.0 - (y - y0) / (y1 - y0)) * ph;
    let mut s = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" font-family=\"sans-serif\" font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"#fff\"/>\n"
    );
    if !title.is_empty() {
        s.push_str(&format!(
            "<text x=\"{}\" y=\"20\" text-anchor=\"middle\" font-size=\"14\">{}</text>\n",
            w / 2.0,
            xml_esc(title)
        ));
    }
    for k in 0..=5 {
        let f = k as f64 / 5.0;
        let (xv, yv) = (x0 + f * (x1 - x0), y0 + f * (y1 - y0));
        s.push_str(&format!("<line x1=\"{:.1}\" y1=\"{mt}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#e5e5e5\"/><text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\">{}</text>\n", sx(xv), sx(xv), mt + ph, sx(xv), mt + ph + 16.0, num_label(xv)));
        s.push_str(&format!("<line x1=\"{ml}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#e5e5e5\"/><text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\">{}</text>\n", sy(yv), ml + pw, sy(yv), ml - 6.0, sy(yv) + 4.0, num_label(yv)));
    }
    s.push_str(&format!("<rect x=\"{ml}\" y=\"{mt}\" width=\"{pw}\" height=\"{ph}\" fill=\"none\" stroke=\"#888\"/>\n<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\">time [s]</text>\n", ml + pw / 2.0, h - 8.0));
    for (k, (i, x, y)) in series.iter().enumerate() {
        let col = COLORS[k % COLORS.len()];
        let mut d = String::new();
        let mut pen = false;
        for (&a, &b) in x.iter().zip(y) {
            if a.is_finite() && b.is_finite() {
                d.push_str(&format!("{}{:.2},{:.2} ", if pen { "L" } else { "M" }, sx(a), sy(b)));
                pen = true;
            } else {
                pen = false;
            }
        }
        s.push_str(&format!("<path d=\"{d}\" fill=\"none\" stroke=\"{col}\" stroke-width=\"1.5\"/>\n"));
        let ch = &r.channels[*i];
        s.push_str(&format!(
            "<rect x=\"{}\" y=\"{}\" width=\"10\" height=\"10\" fill=\"{col}\"/><text x=\"{}\" y=\"{}\">{}</text>\n",
            ml + 8.0,
            mt + 6.0 + k as f64 * 16.0,
            ml + 22.0,
            mt + 15.0 + k as f64 * 16.0,
            xml_esc(&format!("{} | {} [{}]", ch.comp, ch.name, ch.unit))
        ));
    }
    s.push_str("</svg>\n");
    s
}

// ---------------------------------------------------------------------------------------------- CLI

pub fn usage() -> &'static str {
    "usage: omp-server [--bind host:port] [--token secret] [--static-dir dir] [--max-runs N] [--max-sessions N]\n\
     \x20                 [--max-body-mb N] [--cors-origin origin] [--session-ttl-min N] [--workers url,url] [--worker-token secret]\n\
     \n\
     Single-user local web front end: REST API under /api/v1 (open models are sessions, one bearer token, no accounts\n\
     \x20or roles), static web front end for everything else.\n\
     A non-loopback --bind needs --token (or $OMP_SERVER_TOKEN)."
}

/// Parses `omp-server` arguments and serves until killed.
pub fn run_cli(args: &[String]) -> i32 {
    let mut cfg = PortalConfig::default();
    let mut workers: Vec<String> = vec![];
    let mut wtoken: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        if matches!(args[i].as_str(), "-h" | "--help") {
            println!("{}", usage());
            return 0;
        }
        let Some(v) = args.get(i + 1).cloned() else {
            eprintln!("omp-server: {} needs a value\n{}", args[i], usage());
            return 2;
        };
        let num = || v.parse::<usize>().map_err(|_| format!("{} needs a number", args[i]));
        let r: Result<(), String> = match args[i].as_str() {
            "--bind" => {
                cfg.bind = v.clone();
                Ok(())
            }
            "--token" => {
                cfg.token = Some(v.clone()).filter(|s| !s.is_empty());
                Ok(())
            }
            "--static-dir" => {
                cfg.static_dir = Some(PathBuf::from(&v));
                Ok(())
            }
            "--cors-origin" => {
                cfg.cors_origin = Some(v.clone());
                Ok(())
            }
            "--max-runs" => num().map(|n| cfg.max_runs = n),
            "--max-sessions" => num().map(|n| cfg.max_sessions = n),
            "--max-body-mb" => num().map(|n| cfg.max_body_mb = n),
            "--session-ttl-min" => num().map(|n| cfg.session_ttl_min = n as u64),
            "--workers" => {
                workers = v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
                Ok(())
            }
            "--worker-token" => {
                wtoken = Some(v.clone());
                Ok(())
            }
            o => Err(format!("unknown option '{o}'")),
        };
        if let Err(e) = r {
            eprintln!("omp-server: {e}\n{}", usage());
            return 2;
        }
        i += 2;
    }
    if !http::is_loopback_bind(&cfg.bind) && cfg.token.is_none() {
        eprintln!("omp-server: refusing to listen on {} without a token (--token or OMP_SERVER_TOKEN)", cfg.bind);
        return 2;
    }
    cfg.pool = if workers.is_empty() {
        omp_core::cloud::remote_pool()
    } else {
        Some(Arc::new(RemotePool::new(&workers, wtoken.or_else(|| std::env::var("OMP_REMOTE_TOKEN").ok()))))
    };
    let portal = Portal::new(cfg.clone());
    let server = match Server::bind(ServerOptions {
        bind: cfg.bind.clone(),
        max_body: cfg.max_body_mb << 20,
        cors_origin: cfg.cors_origin.clone(),
        ..Default::default()
    }) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("omp-server: cannot listen on {}: {e}", cfg.bind);
            return 1;
        }
    };
    let addr = server.local_addr().map(|a| a.to_string()).unwrap_or(cfg.bind.clone());
    eprintln!(
        "omp-server {}: http://{addr}  (token {}, static files: {})",
        crate::VERSION,
        if cfg.token.is_some() { "required" } else { "off" },
        static_root(&cfg).map(|p| p.display().to_string()).unwrap_or_else(|| "none found".into())
    );
    let p = portal.clone();
    server.serve(Arc::new(move |r: &Request| p.handle(r)), Arc::new(AtomicBool::new(false)));
    0
}
