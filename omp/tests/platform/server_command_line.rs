//! The command line of the `omp-server` executable: values that cannot be parsed and unknown options exit with 2 and a
//! message that names the option and shows the usage; a listening address that is not a loopback address needs a token;
//! and a server started with `--token` and `--max-sessions` enforces both over HTTP. The processes that must stop at once
//! never bind a port (the check comes first); the one that serves binds `127.0.0.1:0` and is stopped at the end.

use crate::cli_support::*;
use omp::cloud::client::{agent, http_request};
use serde_json::{Value as Json, json};
use std::time::Duration;

const CLI: &str = env!("CARGO_BIN_EXE_omp-cli");

fn server(args: &[&str]) -> Out {
    run_exe_mode(CLI, Some("omp-server"), &std::env::temp_dir(), args)
}

#[test]
fn bad_options_are_refused_with_the_usage() {
    server(&["--bogus", "1"]).fails(2, &["omp-server: unknown option '--bogus'", "usage: omp-server"]);
    server(&["--max-runs", "many"]).fails(2, &["--max-runs needs a number", "usage: omp-server"]);
    server(&["--max-sessions", "-3"]).fails(2, &["--max-sessions needs a number"]);
    server(&["--bind"]).fails(2, &["--bind needs a value", "usage: omp-server"]);
    // an empty --token clears OMP_SERVER_TOKEN, so the refusal does not depend on the environment
    server(&["--bind", "0.0.0.0:0", "--token", ""])
        .fails(2, &["refusing to listen on 0.0.0.0:0 without a token", "--token"]);
    server(&["--version"]).succeeds(&["omp-server "]);
    server(&["--help"]).succeeds(&["usage: omp-server", "--max-sessions", "A non-loopback --bind needs --token"]);
}

#[test]
fn token_and_session_limit_options_take_effect() {
    let d = Daemon::start_mode(
        CLI,
        Some("omp-server"),
        &["--bind", "127.0.0.1:0", "--token", "cmd-token", "--max-sessions", "1", "--max-runs", "1"],
    );
    let a = agent(Duration::from_secs(120));
    let auth = vec![
        ("Authorization".to_string(), "Bearer cmd-token".to_string()),
        ("Content-Type".to_string(), "application/json".to_string()),
    ];
    let get = |path: &str, h: &[(String, String)]| {
        http_request(&a, "GET", &format!("{}{path}", d.url), h, None, 1 << 24).unwrap()
    };
    let post = |path: &str, h: &[(String, String)], b: &Json| {
        http_request(&a, "POST", &format!("{}{path}", d.url), h, Some(&serde_json::to_vec(b).unwrap()), 1 << 24)
            .unwrap()
    };

    assert_eq!(get("/api/v1/health", &[]).status, 200, "health needs no token");
    assert_eq!(get("/api/v1/examples", &[]).status, 401, "--token is required for the rest");
    assert_eq!(get("/api/v1/examples", &auth).status, 200);

    let one = post("/api/v1/sessions", &auth, &json!({"example": "el_rc_step"}));
    assert_eq!(one.status, 201, "{}", one.text());
    let two = post("/api/v1/sessions", &auth, &json!({"example": "el_rc_step"}));
    assert_eq!(two.status, 429, "--max-sessions 1 allows one open model: {}", two.text());
    assert!(two.error_text().contains("sessions"), "{}", two.error_text());
}
