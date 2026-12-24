//! Background jobs through the tool layer: `background: true` starts a run as a job, `job_status` / `job_result` /
//! `job_cancel` read and stop it, the table is bounded, and operations that cannot run in the background say so.
//!
//! Every run takes seconds and every wait loop gives up after 60 s, so a failure never hangs the test binary. The jobs of
//! the process-wide table are exercised in one test (a second test would queue behind the first one's job); the limits are
//! checked on a private table with instant closures.

use crate::common::mcp::{call, ok};
use omp::mcp::cli_call;
use omp::mcp::tools::Local;
use omp_core::ops::job::{JobLimits, JobRunner, JobTable};
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// The tests that start jobs on the table of this process hold this: with one job running at a time, two of them would
/// queue behind each other and their waits would depend on the order the tests run in.
fn table_guard() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A 100 V, 50 Hz sine across a 10 ohm resistor; `t_end` sets how long the run takes.
fn sine_model(t_end: f64) -> Local {
    let l = Local::new();
    ok(&l, "new_model", json!({}));
    ok(
        &l,
        "add_component",
        json!({"kind": "el_vsource", "name": "V1", "x": 80, "y": 120, "params": {"wave": "Sine", "amp": 100, "freq": 50}}),
    );
    ok(&l, "add_component", json!({"kind": "el_resistor", "name": "R1", "x": 260, "y": 60, "params": {"r": 10}}));
    ok(&l, "add_component", json!({"kind": "el_ground", "name": "GND", "x": 260, "y": 220}));
    let link = |a: &str, ia: &str, b: &str, ib: &str| json!({"a": a, "interface_a": ia, "b": b, "interface_b": ib});
    ok(
        &l,
        "connect",
        json!({"links": [link("V1", "p", "R1", "p"), link("R1", "n", "GND", "p"), link("V1", "n", "GND", "p")]}),
    );
    ok(&l, "set_study", json!({"kind": "transient", "t_end": t_end, "dt": 1e-4, "out_dt": 1e-4}));
    l
}

/// The text with every number of a line that states a time or a speed against real time replaced by one '#'
/// (the count of printed digits changes with the value, so the digits alone are not enough).
fn blank_times(t: &str) -> String {
    let timed = |l: &str| [" s", "ms", "wall", "elapsed", "real-time"].iter().any(|k| l.contains(k));
    t.lines().map(|l| if timed(l) { blank_numbers(l) } else { l.to_string() }).collect::<Vec<_>>().join("\n")
}

/// `l` with each number (digits, decimal point, exponent) replaced by one '#'.
fn blank_numbers(l: &str) -> String {
    let c: Vec<char> = l.chars().collect();
    let mut out = String::with_capacity(l.len());
    let mut i = 0;
    while i < c.len() {
        if !c[i].is_ascii_digit() {
            out.push(c[i]);
            i += 1;
            continue;
        }
        out.push('#');
        while i < c.len() {
            let next_is_digit = c.get(i + 1).is_some_and(|d| d.is_ascii_digit());
            let exponent = c[i] == 'e' && (next_is_digit || matches!(c.get(i + 1), Some('-' | '+')));
            let sign = matches!(c[i], '-' | '+') && c[i - 1] == 'e' && next_is_digit;
            if c[i].is_ascii_digit() || (c[i] == '.' && next_is_digit) || exponent || sign {
                i += 1;
            } else {
                break;
            }
        }
    }
    out
}

/// Polls `job_status` until the job has left `running` / `queued`; fails after 60 s.
fn wait_finished(l: &Local, id: &str) -> String {
    let t0 = Instant::now();
    loop {
        let s = ok(l, "job_status", json!({"job": id}));
        assert!(!s.contains(", failed"), "job {id} failed:\n{s}\n{:?}", call(l, "job_result", json!({"job": id})));
        if !s.contains(", running") && !s.contains(", queued") {
            return s;
        }
        assert!(t0.elapsed() < Duration::from_secs(60), "job {id} did not finish within 60 s:\n{s}");
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Polls until the job runs; fails at once when it failed, after 60 s when it never starts.
fn wait_running(l: &Local, id: &str) {
    let t0 = Instant::now();
    loop {
        let s = ok(l, "job_status", json!({"job": id}));
        if s.contains(", running") {
            return;
        }
        assert!(!s.contains(", failed") && !s.contains(", done"), "job {id} ended early:\n{s}");
        assert!(t0.elapsed() < Duration::from_secs(60), "job {id} never started:\n{s}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn job_id(reply: &str) -> String {
    reply.split_whitespace().nth(1).unwrap_or_else(|| panic!("no job id in: {reply}")).to_string()
}

#[test]
fn background_run_cancel_and_listing() {
    let _t = table_guard();
    // a short study: the job result equals the foreground reply, timing values aside
    let l = sine_model(0.2);
    let foreground = ok(&l, "run_study", json!({}));
    let started = ok(&l, "run_study", json!({"background": true}));
    assert!(started.starts_with("job j"), "{started}");
    assert!(started.contains("job_status") && started.contains("job_result"), "{started}");
    let first = job_id(&started);
    let status = wait_finished(&l, &first);
    assert!(status.contains(", done") && status.contains("exit code: 0"), "{status}");
    let result = ok(&l, "job_result", json!({"job": first, "wait_s": 5}));
    assert_eq!(blank_times(&result), blank_times(&foreground));
    // reading does not delete: a second read returns the same text, and a page past the end is empty
    assert_eq!(ok(&l, "job_result", json!({"job": first})), result);
    assert_eq!(ok(&l, "job_result", json!({"job": first, "offset": 1_000_000})), "");

    // a long run (1000 s of model time at 0.1 ms steps) is cancelled once it runs
    let long = sine_model(1000.0);
    let second = job_id(&ok(&long, "run_study", json!({"background": true})));
    wait_running(&long, &second);
    // the result of a job that is still running is its state, not an error
    let waiting = ok(&long, "job_result", json!({"job": second, "wait_s": 0.2}));
    assert!(waiting.contains("not finished yet"), "{waiting}");
    let c = ok(&long, "job_cancel", json!({"job": second}));
    assert!(c.contains("cancel requested") || c.contains("cancelled"), "{c}");
    let status = wait_finished(&long, &second);
    assert!(status.contains(", cancelled") && status.contains("exit code: 130"), "{status}");
    // a cancelled job answers job_result with an error, so a client cannot mistake it for a finished run
    assert!(call(&long, "job_result", json!({"job": second})).is_err());
    assert!(ok(&long, "job_cancel", json!({"job": second})).contains("already finished"));

    // the listing shows both jobs
    let list = ok(&l, "job_status", json!({}));
    assert!(list.contains(&first) && list.contains(&second) && list.contains("run_study"), "{list}");
    assert!(list.contains("done") && list.contains("cancelled"), "{list}");

    // unknown ids and bad arguments say what to do
    let e = call(&l, "job_status", json!({"job": "j9999"})).unwrap_err();
    assert!(e.contains("no job") && e.contains("job_status") && e.contains("server process that started"), "{e}");
    assert!(call(&l, "job_result", json!({"job": first, "wait_s": 500})).is_err());
    assert!(call(&l, "job_result", json!({})).is_err());
}

#[test]
fn operations_that_cannot_run_in_the_background_refuse_it() {
    let l = sine_model(0.1);
    let e = call(&l, "model_summary", json!({"background": true})).unwrap_err();
    assert!(e.contains("cannot run in the background") && e.contains("run_study"), "{e}");
    // `background: false` is the plain call; the reserved `session` stays unavailable
    assert!(!ok(&l, "model_summary", json!({"background": false})).is_empty());
    assert!(call(&l, "model_summary", json!({"session": "a"})).is_err());
    // a one-shot command cannot hold a job
    let o = cli_call::run_call(&["model_summary".to_string(), "background=true".to_string()]);
    assert_eq!(o.code, 2, "{}{}", o.stdout, o.stderr);
}

#[test]
fn table_is_bounded_and_evicts_the_oldest_finished_job() {
    let limits = JobLimits { max_running: 1, max_queued: 2, max_finished: 3, max_text_bytes: 1 << 20 };
    let table = JobTable::new(limits);
    let instant = |text: &'static str| -> omp_core::ops::job::JobRunner { Box::new(move |_| Ok(text.to_string())) };
    let finished = |t: &JobTable, id: &str| {
        let t0 = Instant::now();
        while t.status(Some(id)).unwrap().contains(", running") || t.status(Some(id)).unwrap().contains(", queued") {
            assert!(t0.elapsed() < Duration::from_secs(60), "job {id} did not finish");
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    let mut ids = vec![];
    for i in 0..5 {
        let id = table.submit("run_study", 0, instant(["a", "b", "c", "d", "e"][i])).unwrap();
        finished(&table, &id);
        ids.push(id);
    }
    // five jobs ran, three are kept: the two oldest are gone and the newest are readable
    assert_eq!(table.len(), 3);
    assert_eq!(table.ids(), ids[2..].to_vec());
    assert!(table.status(Some(ids[0].as_str())).is_err());
    assert_eq!(table.result(&ids[4], Duration::ZERO, 0).unwrap(), "e");

    // one running job holds the slot; two more wait; a fourth is refused with the way out
    let gate = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let g = gate.clone();
    let blocker: omp_core::ops::job::JobRunner = Box::new(move |ctl| {
        let t0 = Instant::now();
        while !g.load(std::sync::atomic::Ordering::Relaxed) && !ctl.cancelled() && t0.elapsed() < Duration::from_secs(60) {
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok("released".to_string())
    });
    let b = table.submit("run_study", 0, blocker).unwrap();
    let q1 = table.submit("run_doe", 0, instant("q1")).unwrap();
    let q2 = table.submit("run_doe", 0, instant("q2")).unwrap();
    assert!(table.status(Some(q1.as_str())).unwrap().contains("queued"));
    let e = table.submit("run_doe", 0, instant("q3")).unwrap_err();
    assert!(e.contains("too many queued jobs (2)") && e.contains("job_cancel"), "{e}");
    // a queued job can be cancelled before it starts
    assert!(table.cancel(&q2).unwrap().contains("had not started"));
    gate.store(true, std::sync::atomic::Ordering::Relaxed);
    finished(&table, &b);
    finished(&table, &q1);
    assert_eq!(table.result(&q1, Duration::from_secs(5), 0).unwrap(), "q1");
    assert!(table.result(&q2, Duration::ZERO, 0).is_err());
    // a job cancelled in the queue shows as finished, not as waiting
    let st = table.status(Some(q2.as_str())).unwrap();
    assert!(st.contains("cancelled") && st.contains("never started") && !st.contains("waiting"), "{st}");
}

#[test]
fn long_results_are_paged_with_offset() {
    let table = JobTable::new(JobLimits::default());
    let big: String = (0..30_000).map(|i| char::from(b'a' + (i % 26) as u8)).collect();
    let text = big.clone();
    let id = table.submit("run_study", 0, Box::new(move |_| Ok(text))).unwrap();
    let first = table.result(&id, Duration::from_secs(10), 0).unwrap();
    assert!(first.contains("call job_result with offset=14000"), "{}", &first[first.len().saturating_sub(120)..]);
    let second = table.result(&id, Duration::ZERO, 14_000).unwrap();
    assert!(second.starts_with(&big[14_000..14_100]));
    let last = table.result(&id, Duration::ZERO, 28_000).unwrap();
    assert_eq!(last, big[28_000..]);
    // an offset near usize::MAX does not wrap around
    assert_eq!(table.result(&id, Duration::ZERO, usize::MAX).unwrap(), "");
}

/// A runner that waits for `gate` or for its cancel flag (at most 60 s) and then returns `text`.
fn gated(gate: &Arc<AtomicBool>, text: &'static str) -> JobRunner {
    let g = gate.clone();
    Box::new(move |ctl| {
        let t0 = Instant::now();
        while !g.load(Ordering::Relaxed) && !ctl.cancelled() && t0.elapsed() < Duration::from_secs(60) {
            std::thread::sleep(Duration::from_millis(2));
        }
        if ctl.cancelled() { Ok("cancelled\npartial".to_string()) } else { Ok(text.to_string()) }
    })
}

fn wait_idle(t: &JobTable) {
    assert!(t.wait_idle(Duration::from_secs(60)), "jobs still running:\n{}", t.status(None).unwrap());
}

#[test]
fn run_that_stops_at_its_time_limit_ends_timed_out_with_its_partial_result() {
    let _t = table_guard();
    let l = sine_model(1000.0);
    let id = job_id(&ok(&l, "run_study", json!({"background": true, "timeout_s": 1})));
    let status = wait_finished(&l, &id);
    assert!(status.contains(", timed out") && status.contains("exit code: 124"), "{status}");
    // the partial report stays readable (as an error: the run is not complete)
    let e = call(&l, "job_result", json!({"job": id})).unwrap_err();
    assert!(e.contains("partial result") && e.contains("stopped after the 1 s time limit"), "{e}");
}

#[test]
fn model_is_busy_while_a_job_is_active() {
    let _t = table_guard();
    let reg = omp::mcp::tools::registry();
    let l = sine_model(1000.0);
    let first = job_id(&ok(&l, "run_study", json!({"background": true})));
    wait_running(&l, &first);

    // what changes or runs the model is refused, and the error names the job and the way out
    for (tool, args) in [
        ("new_model", json!({})),
        ("add_component", json!({"kind": "el_resistor", "name": "R9", "x": 1, "y": 1})),
        ("run_study", json!({})),
        ("set_study", json!({"kind": "transient", "t_end": 1.0})),
    ] {
        let e = call(&l, tool, args).unwrap_err();
        assert!(
            e.contains(&format!("job {first} (run_study) is running on this model"))
                && e.contains("job_result")
                && e.contains("job_cancel"),
            "{tool}: {e}"
        );
    }
    // reading, the job tools and a second background call still work; another session is not affected
    assert!(ok(&l, "model_summary", json!({})).contains("V1"));
    assert!(ok(&l, "job_status", json!({})).contains(&first));
    let other = Local::new();
    ok(&other, "new_model", json!({}));
    let second = job_id(&ok(&l, "run_study", json!({"background": true})));
    assert!(ok(&l, "job_status", json!({"job": second})).contains(", queued"));
    // the operations that accept background are one list: the refusal text, the registry and the description agree
    let ops = reg.background_ops();
    assert!(ops.contains(&"run_study") && ops.contains(&"run_doe") && !ops.contains(&"model_summary"));
    let refusal = call(&l, "model_summary", json!({"background": true})).unwrap_err();
    assert!(ops.iter().all(|o| refusal.contains(o)), "{refusal}");
    let desc = omp::mcp::tools::tool_defs().iter().find(|d| d.name == "job_status").unwrap().description.to_string();
    assert!(desc.contains("busy") && desc.contains("run_study"), "{desc}");

    // stop both jobs: the queued one is cancelled before it starts, and the model is free again
    ok(&l, "job_cancel", json!({"job": second}));
    ok(&l, "job_cancel", json!({"job": first}));
    wait_finished(&l, &first);
    wait_finished(&l, &second);
    ok(&l, "add_component", json!({"kind": "el_resistor", "name": "R9", "x": 1, "y": 1}));
    ok(&l, "new_model", json!({}));
}

#[test]
fn panicking_job_fails_and_the_table_keeps_working() {
    let table = JobTable::new(JobLimits::default());
    let bad = table.submit("run_study", 0, Box::new(|_| -> Result<String, String> { panic!("boom") })).unwrap();
    wait_idle(&table);
    let st = table.status(Some(bad.as_str())).unwrap();
    assert!(st.contains(", failed") && st.contains("exit code: 1"), "{st}");
    let ok_id = table.submit("run_study", 0, Box::new(|_| Ok("fine".to_string()))).unwrap();
    wait_idle(&table);
    assert_eq!(table.result(&ok_id, Duration::ZERO, 0).unwrap(), "fine");
}

#[test]
fn eviction_drops_the_job_that_finished_longest_ago() {
    let limits = JobLimits { max_running: 2, max_queued: 4, max_finished: 2, max_text_bytes: 1 << 20 };
    let table = JobTable::new(limits);
    let gate = Arc::new(AtomicBool::new(false));
    // the slow job is the first submitted and the last to finish
    let slow = table.submit("run_study", 0, gated(&gate, "slow")).unwrap();
    let mut quick = vec![];
    for i in 0..4 {
        let id = table.submit("run_doe", 0, Box::new(move |_| Ok(format!("quick {i}")))).unwrap();
        let t0 = Instant::now();
        while !table.status(Some(id.as_str())).unwrap().contains("done") {
            assert!(t0.elapsed() < Duration::from_secs(60), "job {id} did not finish");
            std::thread::sleep(Duration::from_millis(2));
        }
        quick.push(id);
    }
    gate.store(true, Ordering::Relaxed);
    wait_idle(&table);
    // two are kept: the slow job (finished last) and the last quick one
    assert_eq!(table.len(), 2, "{}", table.status(None).unwrap());
    assert_eq!(table.result(&slow, Duration::ZERO, 0).unwrap(), "slow");
    assert_eq!(table.result(&quick[3], Duration::ZERO, 0).unwrap(), "quick 3");
    assert!(table.status(Some(quick[0].as_str())).is_err());
}

#[test]
fn cancel_all_stops_running_and_queued_jobs() {
    let table = JobTable::new(JobLimits::default());
    let gate = Arc::new(AtomicBool::new(false));
    let a = table.submit("run_study", 0, gated(&gate, "never")).unwrap();
    let b = table.submit("run_doe", 0, gated(&gate, "never")).unwrap();
    assert_eq!(table.cancel_all(), 2);
    assert!(table.wait_idle(Duration::from_secs(60)));
    for id in [&a, &b] {
        let st = table.status(Some(id.as_str())).unwrap();
        assert!(st.contains(", cancelled") && st.contains("exit code: 130"), "{st}");
    }
    assert_eq!(table.cancel_all(), 0);
    // jobs tagged with another origin are not touched by cancel_origin
    let c = table.submit("run_study", 0, gated(&gate, "kept")).unwrap();
    assert_eq!(table.cancel_origin(12345), 0);
    gate.store(true, Ordering::Relaxed);
    wait_idle(&table);
    assert_eq!(table.result(&c, Duration::ZERO, 0).unwrap(), "kept");
}

#[test]
fn job_result_wait_returns_when_the_job_finishes_and_ends_on_a_cancelled_request() {
    let table = JobTable::new(JobLimits::default());
    let gate = Arc::new(AtomicBool::new(false));
    let id = table.submit("run_study", 0, gated(&gate, "released")).unwrap();
    // the job is released from another thread while the call waits (the wait is 30 s, the release comes at once)
    let g = gate.clone();
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        g.store(true, Ordering::Relaxed);
    });
    let t0 = Instant::now();
    assert_eq!(table.result(&id, Duration::from_secs(30), 0).unwrap(), "released");
    assert!(t0.elapsed() < Duration::from_secs(25), "the wait did not end when the job finished");
    releaser.join().unwrap();

    // a request that is cancelled while it waits answers "cancelled" without the job being touched
    let gate2 = Arc::new(AtomicBool::new(false));
    let id2 = table.submit("run_study", 0, gated(&gate2, "later")).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let s2 = stop.clone();
    let stopper = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        s2.store(true, Ordering::Relaxed);
    });
    let t0 = Instant::now();
    let e = table.result_until(&id2, Duration::from_secs(30), 0, &stop).unwrap_err();
    assert_eq!(e, "cancelled");
    assert!(t0.elapsed() < Duration::from_secs(25));
    stopper.join().unwrap();
    assert!(table.status(Some(id2.as_str())).unwrap().contains(", running"));
    gate2.store(true, Ordering::Relaxed);
    wait_idle(&table);
}

#[test]
fn cancel_before_the_result_is_a_normal_finish_is_not_a_cancel() {
    // a job that completes normally although a cancel arrived late stays done
    let table = JobTable::new(JobLimits::default());
    let id = table.submit("run_study", 0, Box::new(|_| Ok("complete report".to_string()))).unwrap();
    wait_idle(&table);
    assert!(table.cancel(&id).unwrap().contains("already finished"));
    assert!(table.status(Some(id.as_str())).unwrap().contains(", done"));
}
