//! PID Controller driving a circuit current source (`ctl_pid` → `el_isource | dc`), signal path and action signs.
//! Plant: the source feeds a node with R = 100 Ω ‖ C = 100 µF to ground (RC = 10 ms), C·v' = I − v/R.
//! * Direct branch: source p → node, n → ground, I = K_p·(r − v), r = 6 V, K_p = 50 mS: v_ss = K_p·R·r/(1 + K_p·R) = 5 V,
//!   closed-loop time constant τ = C/(K_p + 1/R) = 1.67 ms.
//! * Reverse branch: source p → ground, n → node, so the source draws I out of the node, C·v' = −I − v/R; the output
//!   raises I and lowers v, so the action is Reverse: I = K_p·(v − r) with r = −6 V gives the mirror image, v_ss = −5 V.
//! Sampled-data reference (the controller samples v at the start of every Run Setup step and holds I over the step, as in
//! the component help): with a = exp(−dt/RC), v_(k+1) = a·v_k + K_p·R·(r − v_k)·(1 − a) for the exact response of the RC
//! node to a constant current. Tolerances: 2 mV on every one-step prediction from the measured state (the circuit solver
//! is second order at dt/RC = 0.5 %, local error ~1e-7 relative; a one-step shift of the sample or a wrong sign of the
//! action moves the prediction by ≥ 4 mV at the start), 1e-3 relative on the final voltages.

use crate::common::*;

/// Resistor R{tag} (100 Ω) and capacitor C{tag} (100 µF) in parallel, node p of both on the `p` side; the `n` pins go to ground.
fn rc_branch(m: &mut B, tag: &str, y: f32, ground: u32) -> u32 {
    let r = m.add("el_resistor", &format!("R{tag}"), 200.0, y, &[("r", n(100.0))]);
    let c = m.add("el_capacitor", &format!("C{tag}"), 300.0, y, &[("c", n(1e-4))]);
    m.con(r, "n", ground, "p");
    m.con(c, "n", ground, "p");
    m.con(c, "p", r, "p");
    r
}

#[test]
fn pid_drives_a_current_source_with_direct_and_reverse_action() {
    let (kp, rr, cc, dt) = (0.05, 100.0, 1e-4, 5e-5);
    let mut m = B::new("pid on current source", "");
    let g = m.add("el_ground", "GND", 0.0, 0.0, &[]);
    // direct branch
    let id = m.add("el_isource", "Idirect", 0.0, 0.0, &[("dc", n(0.0))]);
    let rd = rc_branch(&mut m, "d", 0.0, g);
    m.con(id, "p", rd, "p");
    m.con(id, "n", g, "p");
    m.add(
        "ctl_pid",
        "PIDd",
        0.0,
        -150.0,
        &[
            ("meas", pid_text("Rd | voltage")),
            ("sp", f(FnSpec::Const { v: 6.0 })),
            ("target", pid_text("Idirect | dc")),
            ("kp", n(kp)),
            ("u_min", n(0.0)),
            ("u_max", n(10.0)),
        ],
    );
    // reverse branch: the source draws current out of the node
    let ir = m.add("el_isource", "Ireverse", 0.0, 300.0, &[("dc", n(0.0))]);
    let rv = rc_branch(&mut m, "r", 300.0, g);
    m.con(ir, "p", g, "p");
    m.con(ir, "n", rv, "p");
    m.add(
        "ctl_pid",
        "PIDr",
        0.0,
        150.0,
        &[
            ("meas", pid_text("Rr | voltage")),
            ("sp", f(FnSpec::Const { v: -6.0 })),
            ("target", pid_text("Ireverse | dc")),
            ("action", ch("Reverse (more output lowers the measurement)")),
            ("kp", n(kp)),
            ("u_min", n(0.0)),
            ("u_max", n(10.0)),
        ],
    );
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.02;
    p.study.dt = dt;
    p.study.out_dt = dt;
    let r = run(&p, 0);

    let a = (-dt / (rr * cc)).exp();
    for (name, sp, v_ss) in [("Rd", 6.0, 5.0), ("Rr", -6.0, -5.0)] {
        let v = channel(&r, name, "voltage");
        let mut worst: f64 = 0.0;
        for q in 0..v.len() - 1 {
            let pred = a * v[q] + kp * rr * (sp - v[q]) * (1.0 - a);
            worst = worst.max((v[q + 1] - pred).abs());
        }
        assert!(worst < 2e-3, "{name}: largest one-step deviation from the sampled-data loop {worst} V");
        let ve = v[v.len() - 1];
        assert!(rel(ve, v_ss) < 1e-3, "{name}: final voltage {ve} V vs {v_ss} V");
    }
    // the controller output is the current of the source: positive for both (direct: into the node, reverse: out of it)
    for (pid, src_i, src, node) in [("PIDd", 0.05, "Idirect", "Rd"), ("PIDr", 0.05, "Ireverse", "Rr")] {
        let u = last(&r, pid, "output");
        assert!(rel(u, src_i) < 1e-3, "{pid}: output {u} A vs {src_i} A");
        assert!(
            rel(last(&r, src, "current"), u) < 1e-3,
            "{src}: current {} A vs controller output {u} A",
            last(&r, src, "current")
        );
        assert!(rel(last(&r, node, "current").abs(), u) < 1e-3, "{node}: current {} A", last(&r, node, "current"));
    }
}
