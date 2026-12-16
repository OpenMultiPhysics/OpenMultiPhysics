//! `omp-worker` job control over HTTP on a loopback port: the queue limit (a full queue answers 429 `busy`, a slot that
//! frees up is usable again), cancelling a waiting job and a running job, the result of a job that has not finished (409),
//! and the `?wait=` time limit of a submit and a status request (the answer comes back when the wait is over, with the job
//! still running).
//!
//! The job is the RC example stretched to 2000 s of simulated time at 10 us steps: 2e8 steps, about two minutes of CPU on
//! one core, so it is still running whenever the test looks at it, and a cancel that did not stop it would be noticed by
//! the deadline of 20 s below. No physics value is checked here; the numbers of
//! a finished run are checked by the round-trip test of the worker and by the REST test of the local server.

use omp::cloud::client::{HttpReply, agent, http_request};
use omp::cloud::http::{self, Request, ServerOptions};
use omp::cloud::worker::{Worker, WorkerConfig};
use serde_json::{Value as Json, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

struct Pool {
    url: String,
    stop: Arc<AtomicBool>,
    worker: Arc<Worker>,
}

impl Pool {
    fn start(jobs: usize, max_queue: usize) -> Pool {
        Self::start_with_timeout(jobs, max_queue, None)
    }

    fn start_with_timeout(jobs: usize, max_queue: usize, max_job_secs: Option<f64>) -> Pool {
        omp::init_runtime();
        let worker = Worker::new(WorkerConfig {
            bind: "127.0.0.1:0".into(),
            token: None,
            jobs,
            max_queue,
            max_body_mb: 16,
            max_job_secs,
        });
        let w = worker.clone();
        let h: Arc<http::Handler> = Arc::new(move |r: &Request| w.handle(r));
        let (addr, stop) = http::spawn(ServerOptions::default(), h).expect("bind a loopback port");
        Pool { url: format!("http://{addr}"), stop, worker }
    }

    fn req(&self, method: &str, path: &str, body: Option<&Json>) -> HttpReply {
        let h = vec![("Content-Type".to_string(), "application/json".to_string())];
        let bytes = body.map(|b| serde_json::to_vec(b).unwrap());
        http_request(
            &agent(Duration::from_secs(60)),
            method,
            &format!("{}{path}", self.url),
            &h,
            bytes.as_deref(),
            1 << 24,
        )
        .unwrap_or_else(|e| panic!("{method} {path}: {e}"))
    }

    fn json(&self, method: &str, path: &str, body: Option<&Json>) -> (u16, Json) {
        let r = self.req(method, path, body);
        (r.status, serde_json::from_slice(&r.body).unwrap_or(Json::Null))
    }

    fn submit(&self, path: &str) -> (u16, Json) {
        self.json("POST", path, Some(&long_job()))
    }

    /// (running, queued) as the worker reports them.
    fn counts(&self) -> (u64, u64) {
        let (st, v) = self.json("GET", "/v1/jobs", None);
        assert_eq!(st, 200, "{v}");
        (v["running"].as_u64().unwrap(), v["queued"].as_u64().unwrap())
    }

    fn until(&self, what: &str, mut ok: impl FnMut(&Pool) -> bool) {
        let end = Instant::now() + Duration::from_secs(20);
        while !ok(self) {
            assert!(Instant::now() < end, "timed out waiting for: {what}");
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // stop the job that may still be running, so that the test process does not go on computing it
        self.worker.queue.shutdown();
    }
}

fn long_job() -> Json {
    json!({"example": "el_rc_step", "study": {"t_end": 2000.0, "dt": 1e-5, "out_dt": 100.0}, "outputs": ["summary"]})
}

fn code(v: &Json) -> &str {
    v["error"]["code"].as_str().unwrap_or("")
}

#[test]
fn queue_limit_and_cancel_of_waiting_and_running_jobs() {
    let pool = Pool::start(1, 1);
    let (st, health) = pool.json("GET", "/v1/health", None);
    assert_eq!((st, health["capacity"].as_u64()), (200, Some(1)), "{health}");

    // the first job runs, the second waits (one place in the queue), the third is refused
    let (st, j1) = pool.submit("/v1/jobs");
    assert_eq!(st, 202, "{j1}");
    let id1 = j1["id"].as_str().unwrap().to_string();
    pool.until("the first job to run", |p| p.counts() == (1, 0));
    let (st, j2) = pool.submit("/v1/jobs");
    assert_eq!(st, 202, "{j2}");
    let id2 = j2["id"].as_str().unwrap().to_string();
    assert_eq!(pool.counts(), (1, 1));
    let (st, j3) = pool.submit("/v1/jobs");
    assert_eq!((st, code(&j3)), (429, "busy"), "{j3}");
    assert!(j3["error"]["message"].as_str().unwrap().contains("queue is full"), "the answer says why: {j3}");

    // the result of a job that has not finished is a conflict, not an empty result
    let (st, r) = pool.json("GET", &format!("/v1/jobs/{id1}/result"), None);
    assert_eq!((st, code(&r)), (409, "conflict"), "{r}");

    // cancelling the waiting job is immediate and frees its place
    let (st, c) = pool.json("DELETE", &format!("/v1/jobs/{id2}"), None);
    assert_eq!((st, c["state"].as_str()), (202, Some("cancelling")), "{c}");
    let (st, s2) = pool.json("GET", &format!("/v1/jobs/{id2}"), None);
    assert_eq!((st, s2["state"].as_str()), (200, Some("cancelled")), "{s2}");
    assert_eq!(pool.counts(), (1, 0));
    let (st, j3) = pool.submit("/v1/jobs");
    assert_eq!(st, 202, "the freed place is usable again: {j3}");
    let id3 = j3["id"].as_str().unwrap().to_string();

    // an unknown job is a 404 that names it
    let (st, v) = pool.json("DELETE", "/v1/jobs/j-nope", None);
    assert_eq!((st, code(&v)), (404, "not_found"), "{v}");
    assert!(v["error"]["message"].as_str().unwrap().contains("j-nope"), "{v}");
    assert_eq!(pool.json("GET", "/v1/jobs/j-nope", None).0, 404);

    // cancelling the running job stops it within the deadline (a full run would take about two minutes)
    assert_eq!(pool.json("DELETE", &format!("/v1/jobs/{id3}"), None).0, 202);
    let t0 = Instant::now();
    let (st, c) = pool.json("DELETE", &format!("/v1/jobs/{id1}"), None);
    assert_eq!((st, c["state"].as_str()), (202, Some("cancelling")), "{c}");
    pool.until("the running job to be cancelled", |p| {
        p.json("GET", &format!("/v1/jobs/{id1}"), None).1["state"] == "cancelled"
    });
    assert!(t0.elapsed() < Duration::from_secs(20), "cancel took {:?}", t0.elapsed());
    pool.until("the worker to be idle", |p| p.counts() == (0, 0));
}

#[test]
fn wait_time_limit_returns_the_job_still_running() {
    let pool = Pool::start(1, 4);

    // POST ?wait=: the job cannot finish within 0.5 s, so the answer is "accepted" with the job id, after about the wait
    let t0 = Instant::now();
    let (st, j) = pool.submit("/v1/jobs?wait=0.5");
    let waited = t0.elapsed();
    assert_eq!(st, 202, "{j}");
    assert!(waited >= Duration::from_millis(450) && waited < Duration::from_secs(15), "the submit waited {waited:?}");
    let id = j["id"].as_str().unwrap().to_string();
    assert!(matches!(j["state"].as_str(), Some("queued" | "running")), "{j}");

    // GET ?wait= on a running job: the status comes back after about the wait with state running and progress below 1
    pool.until("the job to run", |p| p.counts().0 == 1);
    let t1 = Instant::now();
    let (st, s) = pool.json("GET", &format!("/v1/jobs/{id}?wait=0.4"), None);
    let waited = t1.elapsed();
    assert_eq!((st, s["state"].as_str()), (200, Some("running")), "{s}");
    assert!(waited >= Duration::from_millis(350) && waited < Duration::from_secs(15), "the status waited {waited:?}");
    assert!(s["progress"].as_f64().unwrap() < 1.0, "{s}");
    assert_eq!(s["cases"][0]["state"], "running", "{s}");

    // a wait that is not a number is ignored (no wait), a status without wait answers at once
    let t2 = Instant::now();
    assert_eq!(pool.json("GET", &format!("/v1/jobs/{id}?wait=soon"), None).0, 200);
    assert!(t2.elapsed() < Duration::from_secs(5));

    assert_eq!(pool.json("DELETE", &format!("/v1/jobs/{id}"), None).0, 202);
    pool.until("the job to be cancelled", |p| p.json("GET", &format!("/v1/jobs/{id}"), None).1["state"] == "cancelled");
}

#[test]
fn job_exceeding_max_job_secs_times_out_and_fails() {
    let pool = Pool::start_with_timeout(1, 4, Some(0.5));
    let (st, health) = pool.json("GET", "/v1/health", None);
    assert_eq!(st, 200);
    assert_eq!(health["max_job_secs"].as_f64(), Some(0.5), "{health}");

    let t0 = Instant::now();
    let (st, j) = pool.submit("/v1/jobs");
    assert_eq!(st, 202, "{j}");
    let id = j["id"].as_str().unwrap().to_string();

    pool.until("the job to time out and fail", |p| {
        let s = p.json("GET", &format!("/v1/jobs/{id}"), None).1;
        s["state"].as_str().is_some_and(omp::cloud::worker::state_finished)
    });
    assert!(t0.elapsed() < Duration::from_secs(15), "job timeout took {:?}", t0.elapsed());
    let (st, status) = pool.json("GET", &format!("/v1/jobs/{id}"), None);
    assert_eq!((st, status["state"].as_str()), (200, Some("failed")), "timed-out job must fail: {status}");
    assert!(
        status["error"].as_str().unwrap_or("").contains("timed out"),
        "timeout error must explain why it stopped: {status}"
    );
    pool.until("the worker to be idle after timeout", |p| p.counts() == (0, 0));
}
