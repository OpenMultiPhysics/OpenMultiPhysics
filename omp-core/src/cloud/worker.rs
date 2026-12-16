//! `omp-worker`: a stateless HTTP/JSON daemon that runs models for remote clients (DOE / optimisation /
//! Monte Carlo fan-out, `omp-server`, scripts). It keeps uploaded models and jobs only in memory. The routes
//! are listed below.
//!
//! * `GET /v1/health` (no token), `PUT|HEAD /v1/models/{sha256}`, `POST /v1/jobs[?wait=s]`,
//!   `GET /v1/jobs`, `GET /v1/jobs/{id}[?wait=s]`, `GET /v1/jobs/{id}/result`, `GET /v1/jobs/{id}/result.h5`,
//!   `DELETE /v1/jobs/{id}`.
//! * A job runs the cases of a model the way `omp-cli run` does, or, with `overrides`, evaluates one parameter
//!   set the way an optimisation evaluation does.

use super::http::{self, Request, Response, Server, ServerOptions};
use super::job::{self, ExecSpec, JobQueue, JobRequest, ModelStore};
use super::summary;
use crate::hash::sha256_hex;
use crate::run::EvalMode;
use serde_json::{Value as Json, json};
use std::sync::Arc;
use std::time::Duration;

/// Settings of a worker daemon.
#[derive(Clone, Debug)]
pub struct WorkerConfig {
    pub bind: String,
    pub token: Option<String>,
    /// Jobs run at the same time.
    pub jobs: usize,
    /// Jobs allowed to wait.
    pub max_queue: usize,
    pub max_body_mb: usize,
    /// Optional per-job wall-clock time limit in seconds (`None` = no limit).
    pub max_job_secs: Option<f64>,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        let max_job_secs = std::env::var("OMP_WORKER_MAX_JOB_SECS")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        WorkerConfig {
            bind: "127.0.0.1:7878".into(),
            token: std::env::var("OMP_WORKER_TOKEN").ok().filter(|s| !s.is_empty()),
            jobs: 1,
            max_queue: 64,
            max_body_mb: 512,
            max_job_secs,
        }
    }
}

/// The state behind the routes (shared by the connection threads).
pub struct Worker {
    pub cfg: WorkerConfig,
    pub queue: Arc<JobQueue>,
    pub models: ModelStore,
}

impl Worker {
    pub fn new(cfg: WorkerConfig) -> Arc<Worker> {
        let wall_limit = cfg.max_job_secs.filter(|s| s.is_finite() && *s > 0.0).map(Duration::from_secs_f64);
        let queue = JobQueue::start_with_timeout(cfg.jobs, cfg.max_queue, "j", wall_limit);
        Arc::new(Worker { cfg, queue, models: ModelStore::new(16) })
    }

    /// Answers one request.
    pub fn handle(&self, req: &Request) -> Response {
        let seg = req.segments();
        if seg.first() != Some(&"v1") {
            return Response::error("not_found", "unknown path (the API is under /v1)");
        }
        let health = req.method == "GET" && seg.get(1) == Some(&"health");
        if !health && let Some(r) = http::check_token(req, self.cfg.token.as_deref()) {
            return r;
        }
        match (req.method.as_str(), seg.get(1).copied(), seg.get(2).copied(), seg.get(3).copied()) {
            ("GET", Some("health"), None, _) => self.health(),
            ("PUT", Some("models"), Some(sha), None) => self.put_model(sha, req),
            ("HEAD", Some("models"), Some(sha), None) => {
                Response::empty(if self.models.contains(sha) { 200 } else { 404 })
            }
            ("POST", Some("jobs"), None, _) => self.submit(req),
            ("GET", Some("jobs"), None, _) => {
                let (running, queued) = self.queue.counts();
                Response::json(200, &json!({"running": running, "queued": queued}))
            }
            ("GET", Some("jobs"), Some(id), None) => self.status(id, req),
            ("GET", Some("jobs"), Some(id), Some("result")) => self.result(id),
            ("GET", Some("jobs"), Some(id), Some("result.h5")) => self.result_h5(id),
            ("DELETE", Some("jobs"), Some(id), None) => {
                if self.queue.cancel_or_forget(id) {
                    Response::json(202, &json!({"id": id, "state": "cancelling"}))
                } else {
                    Response::error("not_found", &format!("no job {id}"))
                }
            }
            _ => Response::error("not_found", "unknown endpoint"),
        }
    }

    fn health(&self) -> Response {
        let (running, queued) = self.queue.counts();
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        Response::json(
            200,
            &json!({"status": "ok", "version": crate::VERSION, "capacity": self.queue.capacity, "running": running, "queued": queued, "uptime_s": self.queue.uptime_s(), "cores": cores, "max_job_secs": self.cfg.max_job_secs}),
        )
    }

    fn put_model(&self, sha: &str, req: &Request) -> Response {
        if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Response::error("bad_request", "the model id is the SHA-256 of the body in hex");
        }
        let sha = sha.to_ascii_lowercase();
        if sha256_hex(&req.body) != sha {
            return Response::error("bad_request", "the body does not match the hash in the path");
        }
        if self.models.contains(&sha) {
            return Response::empty(204);
        }
        match job::load_model_bytes(&req.body) {
            Ok(p) => {
                self.models.put(&sha, p);
                Response::empty(204)
            }
            Err(e) => Response::error("invalid_model", &e),
        }
    }

    fn submit(&self, req: &Request) -> Response {
        let jr: JobRequest = match serde_json::from_slice(&req.body) {
            Ok(j) => j,
            Err(e) => return Response::error("bad_request", &format!("job request: {e}")),
        };
        let mut project = match job::resolve_model(&jr, &self.models) {
            Ok(p) => p,
            Err(e) => return Response::error("invalid_model", &e),
        };
        let ncases = project.cases.cases.len().max(1);
        let mode = match jr.mode.as_deref() {
            Some("kpi") | Some("kpi_only") => EvalMode::KpiOnly,
            _ => EvalMode::Full,
        };
        let spec = if let Some(ov) = jr.overrides.clone() {
            let base = jr.base_case.unwrap_or(0);
            if base >= ncases {
                return Response::error(
                    "bad_request",
                    &format!("base_case {base} out of range (the model has {ncases} cases)"),
                );
            }
            // evaluations of a pool share the machine: give each its share of the cores
            if self.cfg.jobs > 1 && project.study.threads == 0 {
                let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
                let mut p = (*project).clone();
                p.study.threads = (cores / self.cfg.jobs).max(1);
                project = Arc::new(p);
            }
            ExecSpec { cases: vec![0], overrides: Some(ov), base_case: base, mode, remote: None }
        } else {
            let mut spec = ExecSpec::active(&project);
            if let Some(c) = &jr.cases {
                if let Some(bad) = c.iter().find(|i| **i >= ncases) {
                    return Response::error(
                        "bad_request",
                        &format!("case {bad} out of range (the model has {ncases} cases)"),
                    );
                }
                spec.cases = c.clone();
            }
            spec.mode = mode;
            spec
        };
        if spec.cases.is_empty() {
            return Response::error("bad_request", "no case to run (no active case)");
        }
        let outputs = jr.outputs.clone().unwrap_or_else(|| vec!["results".into()]);
        let job = match self.queue.submit(jr.label.clone(), project, spec, outputs) {
            Ok(j) => j,
            Err(e) => return Response::error("busy", &e),
        };
        let wait = req.q("wait").and_then(|w| w.parse::<f64>().ok()).unwrap_or(0.0).clamp(0.0, 3600.0);
        if wait > 0.0 && job.wait(Duration::from_secs_f64(wait)).finished() {
            let mut st = job.status_json();
            st["result"] = result_json(&job);
            return Response::json(200, &st);
        }
        Response::json(202, &json!({"id": job.id, "state": job.state().name()}))
    }

    fn status(&self, id: &str, req: &Request) -> Response {
        let Some(job) = self.queue.get(id) else { return Response::error("not_found", &format!("no job {id}")) };
        let wait = req.q("wait").and_then(|w| w.parse::<f64>().ok()).unwrap_or(0.0).clamp(0.0, 55.0);
        if wait > 0.0 {
            job.wait(Duration::from_secs_f64(wait));
        }
        Response::json(200, &job.status_json())
    }

    fn result(&self, id: &str) -> Response {
        let Some(job) = self.queue.get(id) else { return Response::error("not_found", &format!("no job {id}")) };
        if !job.state().finished() {
            return Response::error("conflict", "the job has not finished");
        }
        Response::json(200, &result_json(&job))
    }

    fn result_h5(&self, id: &str) -> Response {
        let Some(job) = self.queue.get(id) else { return Response::error("not_found", &format!("no job {id}")) };
        if !job.state().finished() {
            return Response::error("conflict", "the job has not finished");
        }
        match ompr_bytes(&job.project, &job.results()) {
            Ok(b) => Response::bytes(200, "application/x-hdf5", b),
            Err(e) => Response::error("internal", &e),
        }
    }
}

/// `{"summary": {...}, "results": [...]}` of a finished job, as its `outputs` ask for.
pub fn result_json(job: &job::Job) -> Json {
    let results = job.results();
    let want = |k: &str| job.outputs.iter().any(|o| o == k);
    let mut out = json!({
        "state": job.state().name(),
        "summary": {"cases": results.iter().map(summary::case_summary).collect::<Vec<_>>()},
    });
    if want("full") {
        out["results"] = serde_json::to_value(&results).unwrap_or(Json::Null);
    } else if want("results") || !want("summary") {
        let lt: Vec<_> = results.iter().map(summary::light).collect();
        out["results"] = serde_json::to_value(&lt).unwrap_or(Json::Null);
    }
    out
}

/// The model with `results` as `.ompr` bytes (HDF5 container).
pub fn ompr_bytes(project: &crate::model::Project, results: &[crate::run::CaseResult]) -> Result<Vec<u8>, String> {
    let tmp = std::env::temp_dir().join(format!("omp-cloud-result-{}-{}.ompr", std::process::id(), job::nanos()));
    let r = crate::run::save_file_full(&tmp, project, Some(results), None, None)
        .and_then(|_| std::fs::read(&tmp).map_err(|e| e.to_string()));
    let _ = std::fs::remove_file(&tmp);
    r
}

/// Parses `omp-worker` arguments (`--bind`, `--token`, `--jobs`, `--max-queue`, `--max-body-mb`, `--max-job-secs`) and serves until killed.
pub fn run_cli(args: &[String]) -> i32 {
    let mut cfg = WorkerConfig::default();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut val = |name: &str| -> Result<String, String> {
            i += 1;
            args.get(i).cloned().ok_or_else(|| format!("{name} needs a value"))
        };
        let r: Result<(), String> = (|| {
            match a {
                "--bind" => cfg.bind = val("--bind")?,
                "--token" => cfg.token = Some(val("--token")?).filter(|s| !s.is_empty()),
                "--jobs" => cfg.jobs = val("--jobs")?.parse().map_err(|_| "--jobs needs a number".to_string())?,
                "--max-queue" => {
                    cfg.max_queue = val("--max-queue")?.parse().map_err(|_| "--max-queue needs a number".to_string())?
                }
                "--max-body-mb" => {
                    cfg.max_body_mb =
                        val("--max-body-mb")?.parse().map_err(|_| "--max-body-mb needs a number".to_string())?
                }
                "--max-job-secs" | "--job-timeout" => {
                    let s: f64 = val(a)?.parse().map_err(|_| format!("{a} needs a number"))?;
                    if !s.is_finite() || s < 0.0 {
                        return Err(format!("{a} needs a non-negative finite number (0 = no limit)"));
                    }
                    cfg.max_job_secs = (s > 0.0).then_some(s);
                }
                other => return Err(format!("unknown option '{other}'")),
            }
            Ok(())
        })();
        if let Err(e) = r {
            eprintln!("omp-worker: {e}\n{}", usage());
            return 2;
        }
        i += 1;
    }
    if !http::is_loopback_bind(&cfg.bind) && cfg.token.is_none() {
        eprintln!("omp-worker: refusing to listen on {} without a token (--token or OMP_WORKER_TOKEN)", cfg.bind);
        return 2;
    }
    let worker = Worker::new(cfg.clone());
    let server = match Server::bind(ServerOptions {
        bind: cfg.bind.clone(),
        max_body: cfg.max_body_mb << 20,
        ..Default::default()
    }) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("omp-worker: cannot listen on {}: {e}", cfg.bind);
            return 1;
        }
    };
    let addr = server.local_addr().map(|a| a.to_string()).unwrap_or(cfg.bind.clone());
    eprintln!(
        "omp-worker {}: listening on http://{addr} ({} job(s) at a time, token {})",
        crate::VERSION,
        cfg.jobs,
        if cfg.token.is_some() { "required" } else { "off" }
    );
    let w = worker.clone();
    server.serve(Arc::new(move |r: &Request| w.handle(r)), Arc::new(std::sync::atomic::AtomicBool::new(false)));
    0
}

pub fn usage() -> &'static str {
    "usage: omp-worker [--bind host:port] [--token secret] [--jobs N] [--max-queue N] [--max-body-mb N] [--max-job-secs N]\n\
     \n\
     \x20 --bind          address to listen on (default 127.0.0.1:7878; a non-loopback address needs a token)\n\
     \x20 --token         bearer token clients must send (default: $OMP_WORKER_TOKEN)\n\
     \x20 --jobs          jobs run at the same time (default 1; for evaluation fan-out use cores / OpenMP threads per evaluation)\n\
     \x20 --max-queue     jobs allowed to wait (default 64)\n\
     \x20 --max-body-mb   largest upload (default 512)\n\
     \x20 --max-job-secs  per-job wall-clock limit in seconds (default: $OMP_WORKER_MAX_JOB_SECS or 0 = no limit; alias --job-timeout)"
}

/// A job state check used by clients: whether `state` text names a finished state.
pub fn state_finished(state: &str) -> bool {
    matches!(state, "done" | "failed" | "cancelled")
}
