//! A controller message written while stepping reaches the run log.
//!
//! The set-point is the polynomial 1e300·t³, which overflows to infinity at t = (1.8e308/1e300)^(1/3) = 564.4 s.
//! The controller holds its output and says so once ("... not finite at t = 565 s ..."); that message is created
//! during the step loop (steps of 1 s), after the log of the assembly has been drained, and used to be lost.

use crate::common::*;

#[test]
fn non_finite_setpoint_warning_is_in_the_run_log() {
    let mut p = pid_shaft_plant(1.0, 0.5, 0.0, 1.0, 0.0, 1.0);
    set_attr(&mut p, "ctl_pid", "sp", f(FnSpec::Poly { c: vec![0.0, 0.0, 0.0, 1e300] }));
    p.study.t_end = 700.0;
    p.study.dt = 1.0;
    p.study.out_dt = 10.0;
    let r = run(&p, 0);
    let hits: Vec<&String> = r.log.iter().filter(|l| l.contains("not finite")).collect();
    assert_eq!(hits.len(), 1, "expected one non-finite warning in the run log: {:?}", r.log);
    assert!(hits[0].contains("Cruise"), "{}", hits[0]);
}
