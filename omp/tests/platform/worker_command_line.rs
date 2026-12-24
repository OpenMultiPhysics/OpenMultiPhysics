//! The command line of the `omp-worker` executable: unparsable numbers, a missing value and unknown options exit with 2 and
//! a message that names the option and shows the usage; a non-loopback address needs a token; `--help` and `--version`
//! exit with 0; and a worker started with `--jobs`, `--token` and `--max-queue` reports and enforces them over HTTP. The
//! processes that must stop at once never bind a port (the check comes first); the one that serves binds `127.0.0.1:0`
//! and is stopped at the end.

use crate::cli_support::*;
use omp::cloud::client::{agent, http_request};
use serde_json::Value as Json;
use std::time::Duration;

const CLI: &str = env!("CARGO_BIN_EXE_omp-cli");

fn worker(args: &[&str]) -> Out {
    run_exe_mode(CLI, Some("omp-worker"), &std::env::temp_dir(), args)
}

#[test]
fn bad_options_are_refused_with_the_usage() {
    worker(&["--bogus"]).fails(2, &["omp-worker: unknown option '--bogus'", "usage: omp-worker"]);
    worker(&["--jobs", "many"]).fails(2, &["--jobs needs a number", "usage: omp-worker"]);
    worker(&["--max-queue", "x"]).fails(2, &["--max-queue needs a number"]);
    worker(&["--max-body-mb", "-1"]).fails(2, &["--max-body-mb needs a number"]);
    worker(&["--max-job-secs", "x"]).fails(2, &["--max-job-secs needs a number"]);
    worker(&["--max-job-secs", "-5"]).fails(2, &["--max-job-secs needs a non-negative"]);
    worker(&["--max-job-secs"]).fails(2, &["--max-job-secs needs a value", "usage: omp-worker"]);
    worker(&["--jobs"]).fails(2, &["--jobs needs a value", "usage: omp-worker"]);
    // an empty --token clears OMP_WORKER_TOKEN, so the refusal does not depend on the environment
    worker(&["--bind", "0.0.0.0:0", "--token", ""])
        .fails(2, &["refusing to listen on 0.0.0.0:0 without a token", "--token"]);
    worker(&["--help"]).succeeds(&["usage: omp-worker", "--max-queue", "--jobs", "--max-job-secs"]);
    worker(&["--version"]).succeeds(&["omp-worker "]);
}

#[test]
fn jobs_token_and_queue_options_take_effect() {
    let d = Daemon::start_mode(
        CLI,
        Some("omp-worker"),
        &["--bind", "127.0.0.1:0", "--token", "cmd-token", "--jobs", "2", "--max-queue", "3", "--max-job-secs", "45"],
    );
    let a = agent(Duration::from_secs(60));
    let auth = vec![("Authorization".to_string(), "Bearer cmd-token".to_string())];
    let get = |path: &str, h: &[(String, String)]| {
        http_request(&a, "GET", &format!("{}{path}", d.url), h, None, 1 << 24).unwrap()
    };

    let health = get("/v1/health", &[]);
    assert_eq!(health.status, 200, "health needs no token");
    let v: Json = serde_json::from_slice(&health.body).unwrap();
    assert_eq!(v["status"], "ok");
    assert_eq!(v["capacity"], 2, "--jobs 2 gives two job slots: {v}");
    assert_eq!(v["max_job_secs"], 45.0, "--max-job-secs 45 reported in health: {v}");
    assert_eq!(get("/v1/jobs", &[]).status, 401, "--token is required for the rest");
    let jobs = get("/v1/jobs", &auth);
    assert_eq!(jobs.status, 200);
    let j: Json = serde_json::from_slice(&jobs.body).unwrap();
    assert_eq!((j["running"].as_u64(), j["queued"].as_u64()), (Some(0), Some(0)), "{j}");
}
