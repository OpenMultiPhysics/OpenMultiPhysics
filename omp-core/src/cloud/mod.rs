//! Remote execution and the local web front end: the stateless `omp-worker` daemon, the client that fans study
//! evaluations out to a pool of workers, a Slurm launcher for a personal worker pool, and `omp-server`, the
//! single-user local web front end. Everything here serves one person on their own machines: no accounts, roles or
//! multi-tenant isolation, and no queues, quotas or autoscaling.
//!
//! * [`http`] — small synchronous HTTP/1.1 server on `std::net` (no extra crates)
//! * [`job`] — model loading, case execution (same path as `omp-cli run`), job queue
//! * [`worker`] — `omp-worker` routes (`/v1/...`)
//! * [`client`] — `ureq` helper, [`client::RemotePool`] (the remote executor)
//! * [`cluster`] — Slurm `sbatch` script generator for a personal worker pool (`omp-cli cluster slurm`)
//! * [`portal`] — `omp-server` REST API (`/api/v1/...`): sessions are open models (one per browser tab), not users
//! * [`summary`] — JSON views of results
//!
//! Remote execution of study evaluations is off unless `OMP_REMOTE_WORKERS` (or `<config>/cloud/workers.json`)
//! names workers: [`remote_pool`] then returns the pool, which `run::eval_one` may use (see the integration snippet).

pub mod client;
pub mod cluster;
pub mod http;
pub mod job;
pub mod summary;
pub mod worker;

use std::path::Path;
use std::sync::{Arc, RwLock};

static POOL: RwLock<Option<Option<Arc<client::RemotePool>>>> = RwLock::new(None);

/// The pool of remote workers named by the settings, or `None` (the default: everything runs locally).
/// Cached after first read; call [`reload_remote_pool`] after changing `workers.json`.
pub fn remote_pool() -> Option<Arc<client::RemotePool>> {
    if let Ok(guard) = POOL.read()
        && let Some(cached) = guard.as_ref()
    {
        return cached.clone();
    }
    let loaded = client::RemotePool::from_settings().map(Arc::new);
    if let Ok(mut guard) = POOL.write() {
        if let Some(cached) = guard.as_ref() {
            return cached.clone();
        }
        *guard = Some(loaded.clone());
    }
    loaded
}

/// Re-reads worker settings from the environment and `workers.json`, replacing the cached pool.
pub fn reload_remote_pool() -> Option<Arc<client::RemotePool>> {
    let loaded = client::RemotePool::from_settings().map(Arc::new);
    if let Ok(mut guard) = POOL.write() {
        *guard = Some(loaded.clone());
    }
    loaded
}

/// Runs the active cases (or `cases`) of the model file `model` on the workers at `urls` (token from
/// `OMP_REMOTE_TOKEN`) and returns a text summary. `timeout_s` bounds the whole call (0 = no bound).
pub fn run_on_workers(
    model: &Path,
    urls: &[String],
    cases: Option<&[usize]>,
    timeout_s: f64,
) -> Result<String, String> {
    let (p, _) = job::load_arg(&model.to_string_lossy())?;
    let token = std::env::var("OMP_REMOTE_TOKEN").ok().filter(|s| !s.is_empty());
    let pool = client::RemotePool::new(urls, token);
    if pool.capacity() == 0 {
        return Err(format!("no worker answered at {}", urls.join(", ")));
    }
    let spec = job::ExecSpec::active(&p);
    let cases: Vec<usize> = cases.map(|c| c.to_vec()).unwrap_or(spec.cases);
    if cases.is_empty() {
        return Err("no case to run".into());
    }
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    if timeout_s > 0.0 {
        let c = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs_f64(timeout_s));
            c.store(true, std::sync::atomic::Ordering::Relaxed);
        });
    }
    // one job per case, so that a pool with several workers runs them at the same time
    let results: Vec<Result<crate::run::CaseResult, String>> = std::thread::scope(|s| {
        let hs: Vec<_> = cases
            .iter()
            .map(|&c| {
                let (pool, p, cancel) = (&pool, &p, &cancel);
                s.spawn(move || {
                    pool.run_cases(p, &[c], cancel).and_then(|mut v| v.pop().ok_or_else(|| "no result".to_string()))
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("thread failed".into()))).collect()
    });
    let mut out = format!("== {} on {} worker(s)\n", p.name, urls.len());
    let mut failed = 0;
    for r in results {
        match r {
            Ok(r) => {
                out.push_str(&format!(
                    "case {} '{}': {} samples, {:.2} s{}\n",
                    r.case,
                    r.case_name,
                    r.time.len(),
                    r.wall_time,
                    r.error.as_ref().map(|e| format!(", ERROR: {e}")).unwrap_or_default()
                ));
                if r.error.is_some() {
                    failed += 1;
                }
                for (i, ch) in r.channels.iter().enumerate().take(12) {
                    let (f, mn, mx) =
                        r.data.get(i).map(|d| summary::stats(d)).unwrap_or((f64::NAN, f64::NAN, f64::NAN));
                    out.push_str(&format!(
                        "   {} | {} final {f:.5e} [{mn:.4e}, {mx:.4e}] {}\n",
                        ch.comp, ch.name, ch.unit
                    ));
                }
            }
            Err(e) => {
                failed += 1;
                out.push_str(&format!("a case could not run: {e}\n"));
            }
        }
    }
    if failed > 0 {
        out.push_str(&format!("{failed} case(s) failed\n"));
    }
    Ok(out)
}

/// `omp-cli worker-run <model> --workers url,url [--cases 0,1] [--timeout s]`: [`run_on_workers`] from the command line.
pub fn run_cli(args: &[String]) -> Result<String, String> {
    let model = args
        .first()
        .ok_or("usage: omp-cli worker-run <model|example> --workers url[,url] [--cases 0,1] [--timeout seconds]")?;
    let mut urls: Vec<String> = vec![];
    let mut cases: Option<Vec<usize>> = None;
    let mut timeout = 0.0;
    let mut i = 1;
    while i < args.len() {
        let v = args.get(i + 1).ok_or_else(|| format!("{} needs a value", args[i]))?;
        match args[i].as_str() {
            "--workers" => urls = v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
            "--cases" => cases = Some(v.split(',').filter_map(|s| s.trim().parse().ok()).collect()),
            "--timeout" => timeout = v.parse().map_err(|_| "--timeout needs seconds".to_string())?,
            o => return Err(format!("unknown option {o}")),
        }
        i += 2;
    }
    if urls.is_empty() {
        if let Ok(s) = std::env::var("OMP_REMOTE_WORKERS") {
            urls = s.split([',', ';', ' ']).filter(|x| !x.is_empty()).map(str::to_string).collect();
        }
    }
    if urls.is_empty() {
        return Err("no workers: give --workers or set OMP_REMOTE_WORKERS".into());
    }
    run_on_workers(Path::new(model), &urls, cases.as_deref(), timeout)
}
