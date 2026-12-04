//! A controller sampling time that is not a multiple of the study step is reported in the run log.
//!
//! With ts = 12.5 ms on a 1 ms step the controller samples at the first step at or after each multiple of ts, so its
//! interval varies between 12 and 13 ms: the log carries a warning. ts = 10 ms (ten steps) needs none.

use crate::common::*;

fn log_of(ts: f64) -> Vec<String> {
    let mut p = pid_shaft_plant(1.0, 0.5, 10.0, 2.0, 0.0, 100.0);
    set_attr(&mut p, "ctl_pid", "ts", n(ts));
    p.study.t_end = 0.2;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    run(&p, 0).log
}

#[test]
fn incommensurate_sampling_time_warns() {
    let bad = log_of(0.0125);
    assert!(bad.iter().any(|l| l.contains("not a multiple")), "no sampling-time warning in the log: {bad:?}");
    let ok = log_of(0.01);
    assert!(!ok.iter().any(|l| l.contains("not a multiple")), "spurious sampling-time warning: {ok:?}");
}
