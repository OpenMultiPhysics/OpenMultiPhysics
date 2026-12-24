//! Named model sessions through the tool layer: `open_session`, `list_sessions`, `close_session`, the reserved `session`
//! argument, the limits and idle eviction of the hub, jobs per session, and the session line of replies.
//!
//! Each `Local::new()` is the default session of its own hub, so the tests do not share sessions. Tests that start jobs hold
//! the guard of the process-wide job table; every wait is bounded.

use crate::common::job_table_guard;
use crate::common::mcp::{call, ok};
use omp::mcp::server::{AccessBackend, Backend, serve_with_compact};
use omp::mcp::tools::{Local, list_entry_with, tool_defs};
use omp_core::ops::job::{JobLimits, JobTable};
use omp_core::ops::session::{Hub, Limits, SessionSource};
use serde_json::{Value, json};
use std::io::{Cursor, Write};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The id in "session s_xxxxxx ... opened".
fn id_of(reply: &str) -> String {
    reply.split_whitespace().nth(1).unwrap_or_else(|| panic!("no id in: {reply}")).to_string()
}

/// `args` with the session added.
fn on(session: &str, mut args: Value) -> Value {
    args["session"] = json!(session);
    args
}

/// A 100 V, 50 Hz sine across a 10 ohm resistor, built in `session` (or in the default session when empty).
fn sine_model(l: &Local, session: &str, t_end: f64) {
    let a = |args: Value| if session.is_empty() { args } else { on(session, args) };
    ok(l, "new_model", a(json!({})));
    ok(l, "add_component", a(json!({"kind": "el_vsource", "name": "V1", "x": 80, "y": 120, "params": {"wave": "Sine", "amp": 100, "freq": 50}})));
    ok(l, "add_component", a(json!({"kind": "el_resistor", "name": "R1", "x": 260, "y": 60, "params": {"r": 10}})));
    ok(l, "add_component", a(json!({"kind": "el_ground", "name": "GND", "x": 260, "y": 220})));
    let link = |p: &str, ip: &str, q: &str, iq: &str| json!({"a": p, "interface_a": ip, "b": q, "interface_b": iq});
    ok(l, "connect", a(json!({"links": [link("V1", "p", "R1", "p"), link("R1", "n", "GND", "p"), link("V1", "n", "GND", "p")]})));
    ok(l, "set_study", a(json!({"kind": "transient", "t_end": t_end, "dt": 1e-4, "out_dt": 1e-4})));
}

#[test]
fn two_sessions_hold_different_models_results_boards_and_roms() {
    let l = Local::new();
    let s1 = id_of(&ok(&l, "open_session", json!({"name": "alpha"})));
    let s2 = id_of(&ok(&l, "open_session", json!({})));
    assert_ne!(s1, s2);
    sine_model(&l, &s1, 0.05);
    // the model is in the first session only
    assert!(ok(&l, "model_summary", json!({"session": s1})).contains("R1"));
    assert!(!ok(&l, "model_summary", json!({"session": s2})).contains("R1"));
    assert!(!ok(&l, "model_summary", json!({})).contains("R1"));
    // a name works in place of the id
    assert!(ok(&l, "model_summary", json!({"session": "alpha"})).contains("R1"));
    // results of a run stay in their session
    ok(&l, "run_study", json!({"session": s1}));
    assert!(ok(&l, "get_results", json!({"session": s1})).contains("R1"));
    assert!(call(&l, "get_results", json!({"session": s2})).is_err());
    assert!(call(&l, "get_results", json!({})).is_err());
    // the PCB board is per session
    ok(&l, "import_pcb", json!({"session": s1, "preset": "sample_mixed_signal"}));
    let e = call(&l, "review_pcb", json!({"session": s2})).unwrap_err();
    assert!(e.contains("no PCB loaded"), "{e}");
    assert!(call(&l, "review_pcb", json!({})).unwrap_err().contains("no PCB loaded"));
    assert!(call(&l, "pcb_kpis", json!({"session": s1, "fidelity": "L0"})).is_ok());
    // the stored reduced-order models are per session, and a name can be used again in another one
    let train = |s: &str| {
        call(&l, "train_rom", on(s, json!({
            "name": "r", "param_names": ["x"], "bounds": [[0, 1]],
            "inputs": [[0.0], [0.25], [0.5], [0.75], [1.0]], "outputs": [[0.0], [1.0], [4.0], [9.0], [16.0]]
        })))
    };
    train(&s1).expect("train in s1");
    let e = call(&l, "predict_rom", on(&s2, json!({"name": "r", "params": [0.5]}))).unwrap_err();
    assert!(e.contains("no ROM 'r'"), "{e}");
    train(&s2).expect("the name is free in s2");
    assert!(call(&l, "predict_rom", on(&s2, json!({"name": "r", "params": [0.5]}))).is_ok());
}

#[test]
fn calls_without_session_work_as_before_and_say_which_session_when_several_are_open() {
    let l = Local::new();
    // no session open: replies are the plain texts of today
    let before = ok(&l, "model_summary", json!({}));
    assert!(!before.starts_with("session:"), "{before}");
    let s1 = id_of(&ok(&l, "open_session", json!({"name": "beta"})));
    // with a session open the replies of model_summary and of edits start with a session line
    let default = ok(&l, "model_summary", json!({}));
    assert!(default.starts_with("session: default\n"), "{default}");
    let edit = ok(&l, "add_component", json!({"kind": "el_ground", "name": "G0", "x": 10, "y": 10}));
    assert!(edit.starts_with("session: default\n"), "{edit}");
    let named = ok(&l, "model_summary", json!({"session": "beta"}));
    assert!(named.starts_with(&format!("session: {s1} (beta)\n")), "{named}");
    // read-only listings and the session tools have no such line
    assert!(!ok(&l, "list_components", json!({"query": "resistor"})).starts_with("session:"));
    assert!(!ok(&l, "list_sessions", json!({})).starts_with("session:"));
    // the default model is where the edit went
    assert!(ok(&l, "model_summary", json!({})).contains("G0"));
    assert!(!ok(&l, "model_summary", json!({"session": s1})).contains("G0"));
}

#[test]
fn fork_default_copies_the_model_and_later_edits_do_not_flow_either_way() {
    let l = Local::new();
    sine_model(&l, "", 0.05);
    let s = id_of(&ok(&l, "open_session", json!({"fork_default": true, "name": "copy"})));
    assert!(ok(&l, "model_summary", json!({"session": s})).contains("R1"));
    ok(&l, "add_component", json!({"session": s, "kind": "el_resistor", "name": "R_only_in_copy", "x": 300, "y": 300}));
    ok(&l, "add_component", json!({"kind": "el_resistor", "name": "R_only_in_default", "x": 340, "y": 300}));
    let copy = ok(&l, "model_summary", json!({"session": s}));
    let default = ok(&l, "model_summary", json!({}));
    assert!(copy.contains("R_only_in_copy") && !copy.contains("R_only_in_default"), "{copy}");
    assert!(default.contains("R_only_in_default") && !default.contains("R_only_in_copy"), "{default}");
    // one source at most
    let e = call(&l, "open_session", json!({"fork_default": true, "example": "x"})).unwrap_err();
    assert!(e.contains("at most one"), "{e}");
}

#[test]
fn unknown_session_is_an_error_that_lists_the_open_ones_and_leaves_the_default_alone() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "Default model"}));
    let e = call(&l, "add_component", json!({"session": "nope", "kind": "el_ground", "name": "G", "x": 1, "y": 1})).unwrap_err();
    assert!(e.contains("unknown session 'nope'") && e.contains("no session is open"), "{e}");
    let s = id_of(&ok(&l, "open_session", json!({"name": "gamma"})));
    let e = call(&l, "model_summary", json!({"session": "nope"})).unwrap_err();
    assert!(e.contains(&s) && e.contains("gamma") && e.contains("open_session"), "{e}");
    assert!(!ok(&l, "model_summary", json!({})).contains("G"), "the default model is untouched");
    // closed: the list shrinks and a late call says so
    assert!(ok(&l, "close_session", json!({"session": s})).contains("closed"));
    assert!(ok(&l, "list_sessions", json!({})).contains("no named sessions"));
    let e = call(&l, "model_summary", json!({"session": s})).unwrap_err();
    assert!(e.contains(&format!("session {s} is not open")) && e.contains("was closed"), "{e}");
}

#[test]
fn hub_limits_and_idle_eviction() {
    let limits = Limits { max_sessions: 2, max_bytes: 10 << 20, idle_ttl: Duration::from_secs(60) };
    let hub = Hub::new(limits);
    let (a, _) = hub.open(Some("a"), SessionSource::Empty).unwrap();
    let (b, _) = hub.open(None, SessionSource::Empty).unwrap();
    // the count limit names the sessions with their sizes and the way out
    let e = hub.open(None, SessionSource::Empty).map(|x| x.0).unwrap_err();
    assert!(e.contains("too many sessions (2 open, limit 2)") && e.contains(&a) && e.contains("close_session"), "{e}");
    // a name is unique
    assert!(hub.close(&b).is_ok());
    let e = hub.open(Some("a"), SessionSource::Empty).map(|x| x.0).unwrap_err();
    assert!(e.contains("already open"), "{e}");
    // the size limit
    let tiny = Hub::new(Limits { max_bytes: 10, ..limits });
    tiny.open(None, SessionSource::Empty).unwrap();
    let e = tiny.open(None, SessionSource::Empty).map(|x| x.0).unwrap_err();
    assert!(e.contains("would hold") && e.contains("close_session"), "{e}");
    // idle eviction without waiting: the clock is an argument
    let later = Instant::now() + Duration::from_secs(61);
    assert!(hub.evict_idle_at(Instant::now()).is_empty(), "not idle yet");
    assert_eq!(hub.evict_idle_at(later), vec![a.clone()]);
    let e = hub.get_at(&a, later).map(|_| ()).unwrap_err();
    assert!(e.contains(&format!("session {a} is not open")) && e.contains("idle for more than"), "{e}");
    assert!(hub.list_at(later).contains("no named sessions"));
}

#[test]
fn idle_eviction_spares_a_session_with_an_active_job() {
    let _t = job_table_guard();
    let hub = Hub::new(Limits { idle_ttl: Duration::from_secs(1), ..Limits::default() });
    let (id, local) = hub.open(None, SessionSource::Empty).unwrap();
    let gate = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let g = gate.clone();
    use omp_core::ops::Access;
    let job = omp_core::ops::job::global()
        .submit_in(
            "run_study",
            local.session_id(),
            &id,
            Box::new(move |ctl| {
                let t0 = Instant::now();
                while !g.load(std::sync::atomic::Ordering::Relaxed) && !ctl.cancelled() && t0.elapsed() < Duration::from_secs(60) {
                    std::thread::sleep(Duration::from_millis(2));
                }
                Ok("done".to_string())
            }),
        )
        .unwrap();
    let later = Instant::now() + Duration::from_secs(3600);
    assert!(hub.evict_idle_at(later).is_empty(), "a session with a job is not evicted");
    assert!(omp_core::ops::job::global().status(Some(&job)).unwrap().contains("running"));
    gate.store(true, std::sync::atomic::Ordering::Relaxed);
    let t0 = Instant::now();
    while omp_core::ops::job::global().active_for(local.session_id()).is_some() {
        assert!(t0.elapsed() < Duration::from_secs(60), "the job did not end");
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(hub.evict_idle_at(later), vec![id]);
}

#[test]
fn a_job_in_one_session_leaves_the_others_editable_and_is_listed_with_its_session() {
    let _t = job_table_guard();
    let l = Local::new();
    let s1 = id_of(&ok(&l, "open_session", json!({"name": "runner"})));
    let s2 = id_of(&ok(&l, "open_session", json!({})));
    sine_model(&l, &s1, 1000.0);
    let started = ok(&l, "run_study", json!({"session": s1, "background": true}));
    let job = started.split_whitespace().nth(1).unwrap().to_string();
    let t0 = Instant::now();
    while !ok(&l, "job_status", json!({"job": job})).contains(", running") {
        assert!(t0.elapsed() < Duration::from_secs(60), "the job never started");
        std::thread::sleep(Duration::from_millis(20));
    }
    // the session of the job is busy and says that only it is; the others are free
    let e = call(&l, "add_component", json!({"session": s1, "kind": "el_ground", "name": "G9", "x": 1, "y": 1})).unwrap_err();
    assert!(e.contains(&format!("job {job} (run_study) is running on this model")), "{e}");
    assert!(e.contains("the other sessions and the default model are not affected") && !e.contains("fork_default"), "{e}");
    ok(&l, "add_component", json!({"session": s2, "kind": "el_ground", "name": "G9", "x": 1, "y": 1}));
    ok(&l, "add_component", json!({"kind": "el_ground", "name": "G8", "x": 1, "y": 1}));
    // the job tools list it with its session
    let list = ok(&l, "job_status", json!({}));
    assert!(list.contains(&job) && list.contains(&s1), "{list}");
    assert!(ok(&l, "job_status", json!({"job": job})).contains(&format!("session: {s1}")));
    assert!(ok(&l, "list_sessions", json!({})).contains(&format!("{job} run_study")));
    // closing the session cancels the job and says so
    let r = ok(&l, "close_session", json!({"session": s1}));
    assert!(r.contains(&format!("cancelled job {job} (run_study)")) && !r.contains("did not stop"), "{r}");
    let st = ok(&l, "job_status", json!({"job": job}));
    assert!(st.contains("cancelled") && st.contains("exit code: 130"), "{st}");
    assert!(!ok(&l, "list_sessions", json!({})).contains(&s1));
}

/// A job that polls its cancel flag and stops with "cancelled", or ends by itself when `gate` is set.
fn cooperative(gate: &Arc<std::sync::atomic::AtomicBool>) -> omp_core::ops::job::JobRunner {
    let g = gate.clone();
    Box::new(move |ctl| {
        let t0 = Instant::now();
        while !g.load(std::sync::atomic::Ordering::Relaxed) && t0.elapsed() < Duration::from_secs(60) {
            if ctl.cancelled() {
                return Err("cancelled".to_string());
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok("done".to_string())
    })
}

#[test]
fn closing_a_session_cancels_its_running_and_queued_jobs_and_keeps_their_records() {
    use omp_core::ops::Access;
    let _t = job_table_guard();
    let hub = Hub::new(Limits::default());
    let (id, local) = hub.open(Some("batch"), SessionSource::Empty).unwrap();
    let (other_id, other) = hub.open(None, SessionSource::Empty).unwrap();
    let gate = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let table = omp_core::ops::job::global();
    let first = table.submit_in("run_doe", local.session_id(), &id, cooperative(&gate)).unwrap();
    let second = table.submit_in("run_study", local.session_id(), &id, cooperative(&gate)).unwrap();
    // a job of another session is not touched
    let spare = table.submit_in("run_study", other.session_id(), &other_id, cooperative(&gate)).unwrap();
    let t0 = Instant::now();
    while !table.status(Some(&first)).unwrap().contains(", running") {
        assert!(t0.elapsed() < Duration::from_secs(60), "the first job never started");
        std::thread::sleep(Duration::from_millis(5));
    }
    let r = hub.close("batch").unwrap();
    assert!(r.contains(&format!("cancelled jobs {first} (run_doe), {second} (run_study)")) && !r.contains("did not stop"), "{r}");
    for j in [&first, &second] {
        let st = table.status(Some(j)).unwrap();
        assert!(st.contains("cancelled") && st.contains("exit code: 130"), "{st}");
    }
    assert!(table.unfinished_for(local.session_id()).is_empty());
    assert!(hub.close(&id).unwrap_err().contains("already closed"));
    assert!(hub.list().contains(&other_id));
    assert!(!table.status(Some(&spare)).unwrap().contains("cancelled"), "the job of the other session must go on");
    gate.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(table.wait_owner_idle(other.session_id(), Duration::from_secs(60)));
}

#[test]
fn a_job_that_does_not_stop_in_time_does_not_hold_the_close_back() {
    use omp_core::ops::Access;
    let _t = job_table_guard();
    let hub = Hub::new(Limits::default());
    let (id, local) = hub.open(None, SessionSource::Empty).unwrap();
    let release = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let r2 = release.clone();
    // ignores the cancel flag until it is released
    let job = omp_core::ops::job::global()
        .submit_in(
            "run_study",
            local.session_id(),
            &id,
            Box::new(move |_ctl| {
                let t0 = Instant::now();
                while !r2.load(std::sync::atomic::Ordering::Relaxed) && t0.elapsed() < Duration::from_secs(60) {
                    std::thread::sleep(Duration::from_millis(2));
                }
                Ok("cancelled by the operation itself".to_string())
            }),
        )
        .unwrap();
    let r = hub.close_with_grace(&id, Duration::from_millis(100)).unwrap();
    assert!(r.contains(&format!("cancelled job {job} (run_study)")) && r.contains(&format!("{job} did not stop within")), "{r}");
    assert!(!hub.list().contains(&id), "the session is closed even though its job is still running");
    release.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(omp_core::ops::job::global().wait_owner_idle(local.session_id(), Duration::from_secs(60)));
    // the record stays readable after the late end
    let st = omp_core::ops::job::global().status(Some(&job)).unwrap();
    assert!(st.contains("cancelled") && st.contains("exit code: 130"), "{st}");
}

#[test]
fn closing_a_session_without_jobs_is_unchanged() {
    let _t = job_table_guard();
    let l = Local::new();
    let s = id_of(&ok(&l, "open_session", json!({})));
    let r = ok(&l, "close_session", json!({"session": s}));
    assert_eq!(r, format!("session {s} closed (model, results, PCB board and ROMs freed)"));
    assert!(call(&l, "close_session", json!({"session": s})).unwrap_err().contains("already closed"));
}

#[test]
fn session_tools_are_listed_and_session_is_in_no_schema_unless_asked_for() {
    let names: Vec<&str> = tool_defs().iter().map(|d| d.name).collect();
    for n in ["open_session", "list_sessions", "close_session"] {
        assert!(names.contains(&n), "{n}");
    }
    for d in tool_defs() {
        let props = d.schema["properties"].as_object().cloned().unwrap_or_default();
        assert!(!props.contains_key("background"), "{} lists background", d.name);
        assert!(d.name == "close_session" || !props.contains_key("session"), "{} lists session", d.name);
    }
    // asked for, the envelope is added to the tools that work on a model and to the ones that can run in the background
    let with = |n: &str| list_entry_with(tool_defs().iter().find(|d| d.name == n).unwrap(), true);
    assert!(with("model_summary")["inputSchema"]["properties"].get("session").is_some());
    assert!(with("model_summary")["inputSchema"]["properties"].get("background").is_none());
    assert!(with("run_study")["inputSchema"]["properties"].get("background").is_some());
    assert!(with("job_status")["inputSchema"]["properties"].get("session").is_none());
}

#[derive(Clone, Default)]
struct Sink(Arc<Mutex<Vec<u8>>>);

impl Write for Sink {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn compact_omp_call_carries_the_session_in_its_arguments() {
    let backend: Arc<dyn Backend> = Arc::new(AccessBackend(Local::new()));
    let sink = Sink::default();
    let req = |id: i64, name: &str, args: Value| {
        json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": name, "arguments": args}}).to_string()
    };
    // the session id is not known in advance: give a name
    let input = [
        req(1, "omp_call", json!({"tool": "open_session", "arguments": {"name": "viaomp"}})),
        req(2, "omp_call", json!({"tool": "new_model", "arguments": {"session": "viaomp", "name": "In the session"}})),
        req(3, "omp_call", json!({"tool": "model_summary", "arguments": {"session": "viaomp"}})),
        req(4, "omp_call", json!({"tool": "model_summary", "arguments": {}})),
    ]
    .join("\n")
        + "\n";
    serve_with_compact(backend, Cursor::new(input.into_bytes()), sink.clone(), true).unwrap();
    let out = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
    let replies: Vec<Value> = out.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let text = |id: i64| {
        let r = replies.iter().find(|m| m["id"] == json!(id)).unwrap();
        r["result"]["content"][0]["text"].as_str().unwrap().to_string()
    };
    assert!(text(1).contains("opened"), "{}", text(1));
    assert!(text(3).contains("In the session"), "{}", text(3));
    assert!(!text(4).contains("In the session"), "{}", text(4));
}

#[test]
fn job_table_unit_is_untouched_by_sessions() {
    // a private table still works without any session (owner 0, no name)
    let t = JobTable::new(JobLimits::default());
    let id = t.submit("run_study", 0, Box::new(|_| Ok("x".into()))).unwrap();
    assert!(t.wait_idle(Duration::from_secs(60)));
    assert!(t.status(Some(id.as_str())).unwrap().contains("session: default"));
}
