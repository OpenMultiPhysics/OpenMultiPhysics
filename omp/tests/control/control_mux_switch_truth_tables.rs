//! Signal Mux combine modes and Signal Switch conditions against their definitions. The bench generates A = 2 sin(2 pi t), B = t and
//! C = 1 (the signal graph is evaluated once per study step and holds its values, so the value recorded at time t is the one
//! computed for the previous step t - dt), and every mux output must equal its definition applied to the recorded A, B, C of the
//! same sample, to rounding:
//!   Weighted sum (1, 0.5, -2): A + 0.5 B - 2 C,   Average: (A + B + C)/3,   Min: min(A, B, C),   Max: max(A, B, C).
//! Two switches compare a constant selector 2 with the threshold 2 and pass +10 ('>=': equal counts, high input) or -10 ('>': strict,
//! low input), at every sample. Tolerances: 1e-12 for the algebra (double precision rounding of a handful of operations), 1e-9 for
//! the generator values (the expressions are evaluated at t - dt with t accumulated from a 0.05 s step).

use crate::common::*;

#[test]
fn mux_modes_and_switch_conditions_match_their_definitions_at_every_sample() {
    let r = run(&demo_id("ctl_signal_combiners_switch_conditions_trapezoidal_state_space"), 0);
    let t = r.time.clone();
    let (a, b, c) = (channel(&r, "Signal A", "out"), channel(&r, "Signal B", "out"), channel(&r, "Signal C", "out"));
    let (ws, avg, mn, mx) = (
        channel(&r, "Mux Weighted sum", "out"),
        channel(&r, "Mux Average", "out"),
        channel(&r, "Mux Min", "out"),
        channel(&r, "Mux Max", "out"),
    );
    let (ge, gt) = (channel(&r, "Switch >=", "out"), channel(&r, "Switch >", "out"));
    assert!(t.len() >= 80, "{} samples", t.len());
    let dt = t[1] - t[0];
    let mut n_min_from_a = 0;
    let mut n_min_from_b = 0;
    let mut n_max_from_a = 0;
    for i in 0..t.len() {
        let (ai, bi, ci) = (a[i], b[i], c[i]);
        close(ws[i], ai + 0.5 * bi - 2.0 * ci, 1e-12, &format!("weighted sum at t = {}", t[i]));
        close(avg[i], (ai + bi + ci) / 3.0, 1e-12, &format!("average at t = {}", t[i]));
        close(mn[i], ai.min(bi).min(ci), 1e-12, &format!("min at t = {}", t[i]));
        close(mx[i], ai.max(bi).max(ci), 1e-12, &format!("max at t = {}", t[i]));
        close(ge[i], 10.0, 1e-12, "switch >= (selector equals the threshold: high input)");
        close(gt[i], -10.0, 1e-12, "switch > (selector equals the threshold: low input)");
        // the generators themselves (previous-step values)
        let tp = (t[i] - dt).max(0.0);
        close(ai, 2.0 * (2.0 * std::f64::consts::PI * tp).sin(), 1e-9, "signal A");
        close(bi, tp, 1e-9, "signal B");
        close(ci, 1.0, 1e-12, "signal C");
        if mn[i] == ai && ai < bi.min(ci) {
            n_min_from_a += 1;
        }
        if mn[i] == bi && bi < ai.min(ci) {
            n_min_from_b += 1;
        }
        if mx[i] == ai && ai > bi.max(ci) {
            n_max_from_a += 1;
        }
    }
    // the bench exercises every branch of min / max (the winner changes between the inputs)
    assert!(
        n_min_from_a > 5 && n_min_from_b > 5 && n_max_from_a > 5,
        "branches exercised: {n_min_from_a} {n_min_from_b} {n_max_from_a}"
    );
    // end values of the sweep: A(3.95) = 2 sin(2 pi 3.95) = -0.618, B = 3.95
    close(*mn.last().unwrap(), -0.618034, 1e-6, "final min");
    close(*mx.last().unwrap(), 3.95, 1e-9, "final max");
}
