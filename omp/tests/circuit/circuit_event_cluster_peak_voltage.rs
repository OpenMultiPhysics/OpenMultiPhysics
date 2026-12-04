//! Device peak values come only from solutions whose switch states are consistent. In `el_ev_charger_step` the ramp
//! down of the output setpoint starts at 0.0906 s: the Lk current of the first H-bridge (≈ -29 A, falling 32 A/µs)
//! reaches zero 0.9 µs into the 1 µs dead time, about 80 ns before the next gate edge, which puts several switching
//! events of the TR-BDF2 steps into one 50 µs period. A step that could not locate such a crossing within its
//! shortenings was accepted with both diodes of a leg left off while forward biased (the nodes held only by the
//! off-state conductance, Lk at -1533 V), and the peak blocking voltage of the partner devices read 1566 V.
//! A leg blocks at most V_link + V_f (the link is 800 V here; no stray inductance), so no device of the window
//! may be reported beyond its 1200 V rating. The window ends right after the event (0.0907 s, a few seconds).

use crate::common::*;

#[test]
fn event_cluster_in_the_dead_time_leaves_no_false_blocking_voltage_peak() {
    let mut p = demo_id("el_ev_charger_step");
    p.study.t_end = 0.0907;
    let r = run(&p, 0);
    let notes: Vec<&str> = r.log.iter().flat_map(|l| l.lines()).filter(|l| l.contains("exceeds the rat")).collect();
    assert!(notes.is_empty(), "rating notes in the event window: {notes:?}");
    // the same window with a finer step (the sensitivity of the artifact to the step length)
    p.study.circuit.step = 2.5e-7;
    let r = run(&p, 0);
    let notes: Vec<&str> = r.log.iter().flat_map(|l| l.lines()).filter(|l| l.contains("exceeds the rat")).collect();
    assert!(notes.is_empty(), "rating notes in the event window with h = 250 ns: {notes:?}");
}
