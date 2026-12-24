//! `omp-cli env`: the environment-variable registry on the command line.
//!
//! * `env list [--json] [--scope <s>] [--set-only]` prints the table (name, scope, kind, state, purpose). A secret is shown
//!   as set / not set, never with its value.
//! * `env check` compares the process environment with the table. Exit codes: 0 ok, 1 an unknown name or a name past its
//!   deprecation release is set, 2 usage.

use omp_env::{ALIASES, Scope, Var, VARS};
use serde_json::{Value, json};

const USAGE: &str = "usage: omp-cli env list [--json] [--scope run|build|script|test|ci|internal] [--set-only]\n       omp-cli env check [--json]";

/// What the process environment holds for one entry: the value and the name it was found under.
struct State {
    value: Option<String>,
    via: &'static str,
}

fn state_of(var: &Var) -> State {
    let read = |n: &str| std::env::var_os(n).map(|v| v.to_string_lossy().into_owned());
    if let Some(value) = read(var.name) {
        return State { value: Some(value), via: var.name };
    }
    for a in ALIASES.iter().filter(|a| a.canonical == var.name) {
        if let Some(value) = read(a.name) {
            return State { value: Some(value), via: a.name };
        }
    }
    State { value: None, via: var.name }
}

/// The names `OMP_REQUIRE_<capability id>` derived from the capabilities report (they are not entries of the table).
fn derived_names() -> Vec<String> {
    let caps = omp_core::capabilities::probe_core_cached();
    let mut ids: Vec<String> = Vec::new();
    for (gid, g) in &caps.groups {
        ids.push(gid.clone());
        ids.extend(g.entries.iter().map(|e| e.id.clone()));
    }
    // groups that only the application crate adds
    ids.push("gpu_render".to_string());
    ids.push("oidn".to_string());
    ids.sort();
    ids.dedup();
    ids.iter().map(|id| omp_core::capabilities::require_var(id)).collect()
}

pub fn run_cli(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("list") => list(&args[1..]),
        Some("check") => check(&args[1..]),
        _ => {
            eprintln!("{USAGE}");
            2
        }
    }
}

fn list(args: &[String]) -> i32 {
    let (mut json_out, mut set_only, mut scope) = (false, false, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--json" => json_out = true,
            "--set-only" => set_only = true,
            "--scope" => match it.next().and_then(|s| Scope::parse(s)) {
                Some(s) => scope = Some(s),
                None => {
                    eprintln!("--scope needs one of run, build, script, test, ci, internal\n{USAGE}");
                    return 2;
                }
            },
            _ => {
                eprintln!("unknown argument {a}\n{USAGE}");
                return 2;
            }
        }
    }
    let rows: Vec<(&Var, State)> = VARS
        .iter()
        .filter(|v| scope.is_none_or(|s| v.scope == s))
        .map(|v| (v, state_of(v)))
        .filter(|(_, st)| !set_only || st.value.is_some())
        .collect();
    if json_out {
        let items: Vec<Value> = rows.iter().map(|(v, st)| entry_json(v, st)).collect();
        println!("{}", serde_json::to_string_pretty(&json!({ "schema": "omp-env-v1", "variables": items })).unwrap_or_default());
        return 0;
    }
    let width = rows.iter().map(|(v, _)| v.name.len()).max().unwrap_or(0);
    for (v, st) in &rows {
        let state = match (&st.value, v.is_secret()) {
            _ if v.planned => not_read_yet(v),
            (None, true) => "not set".to_string(),
            (Some(_), true) => "set".to_string(),
            (None, false) => "-".to_string(),
            (Some(val), false) => {
                let alias = if st.via != v.name { format!(" (as {})", st.via) } else { String::new() };
                format!("={val}{alias}")
            }
        };
        println!("{:<width$}  {:<8}  {:<8}  {}  [{}]", v.name, v.scope.label(), kind_word(v), v.purpose, state);
    }
    0
}

/// What to tell about a name that no code reads yet: the names that are read today in its place.
fn not_read_yet(v: &Var) -> String {
    let old: Vec<&str> = v.aliases().map(|a| a.name).collect();
    if old.is_empty() {
        "not read by this version".to_string()
    } else {
        format!("not read by this version; use {}", old.join(" or "))
    }
}

fn kind_word(v: &Var) -> String {
    v.kind.describe()
}

fn entry_json(v: &Var, st: &State) -> Value {
    let mut o = json!({
        "name": v.name,
        "scope": v.scope.label(),
        "kind": v.kind.describe(),
        "group": v.group,
        "purpose": v.purpose,
        "default": v.default,
        "aliases": v.aliases().map(|a| a.name).collect::<Vec<_>>(),
        "set": st.value.is_some(),
        "planned": v.planned,
    });
    if st.value.is_some() {
        o["read_as"] = json!(st.via);
        if !v.is_secret() {
            o["value"] = json!(st.value);
        }
    }
    o
}

fn check(args: &[String]) -> i32 {
    let mut json_out = false;
    for a in args {
        match a.as_str() {
            "--json" => json_out = true,
            _ => {
                eprintln!("unknown argument {a}\n{USAGE}");
                return 2;
            }
        }
    }
    let scan = omp_env::scan_process_env(&derived_names());
    let past_release: Vec<_> = scan.deprecated_in_use.iter().filter(|d| d.active).collect();
    let notices: Vec<_> = scan.deprecated_in_use.iter().filter(|d| !d.active).collect();
    // an old name whose new name is not read yet is the name to use today: no notice for it
    let notices: Vec<_> = notices.into_iter().filter(|d| !omp_env::find(d.replacement).is_some_and(|v| v.planned)).collect();
    // a name that no code reads yet has no effect when set, which is what a misspelled name does
    let not_read: Vec<&Var> = scan.set.iter().copied().filter(|v| v.planned && std::env::var_os(v.name).is_some()).collect();
    let failing =
        !scan.unknown.is_empty() || !past_release.is_empty() || !scan.removed_in_use.is_empty() || !not_read.is_empty();
    if json_out {
        let report = json!({
            "schema": "omp-env-check-v1",
            "release": omp_env::CURRENT_VERSION,
            "set": scan.set.iter().map(|v| v.name).collect::<Vec<_>>(),
            "unknown": scan.unknown.iter().map(|u| json!({"name": u.name, "suggestion": u.suggestion})).collect::<Vec<_>>(),
            "deprecated": scan.deprecated_in_use.iter().map(|d| json!({
                "name": d.name, "replacement": d.replacement, "since": d.since, "removed": d.removed, "active": d.active,
            })).collect::<Vec<_>>(),
            "removed": scan.removed_in_use.iter().map(|(n, rel, with)| json!({"name": n, "release": rel, "replacement": with})).collect::<Vec<_>>(),
            "external_standard": scan.external_standard,
            "not_read": not_read.iter().map(|v| v.name).collect::<Vec<_>>(),
            "ok": !failing,
        });
        println!("{}", serde_json::to_string_pretty(&report).unwrap_or_default());
        return i32::from(failing);
    }
    for u in &scan.unknown {
        println!("unknown: {}", u.message());
    }
    for v in &not_read {
        println!("no effect: {} is set, {}", v.name, not_read_yet(v));
    }
    for d in &past_release {
        println!("deprecated: {}", d.message());
    }
    for (name, rel, with) in &scan.removed_in_use {
        println!("removed: {name} was removed in {rel}; use {with}");
    }
    for d in &notices {
        println!("note: {}", d.message());
    }
    if !scan.external_standard.is_empty() {
        println!("note: OpenMP standard variables set (read by the OpenMP runtimes): {}", scan.external_standard.join(", "));
    }
    if !failing {
        println!("ok: {} OMP_ / WBM_ variables set, none unknown", scan.set.len());
    }
    i32::from(failing)
}
