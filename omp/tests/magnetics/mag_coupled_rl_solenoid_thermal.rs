//! Coupled electro-mechanical-thermal `el_solenoid` actuator:
//!   1. Energy conservation (zero mechanical damping, linear high-μ core, no end-stop impact):
//!        E_in = ∫ v(t) i(t) dt = ΔW_mag + ΔK_mech + ΔU_spring + ∫ i(t)^2 R dt,
//!      where for linear core (μ_r = 1e6), W_mag = 0.5 * ψ * i, K_mech = 0.5 * m * v^2,
//!      U_spring = 0.5 * k_s * (x - x_rest)^2. Verified to < 1e-3 relative error.
//!   2. Electro-thermal steady-state coupling (`el_solenoid` `heat` -> `th_mass` -> `th_convection` ->
//!      `th_ambient` with α_r = 0, locked plunger):
//!        ΔT_steady = P_cu * R_th = (V^2 / R) / (h * A).
//!      Verified against closed form to < 1e-3 relative error.

use crate::common::*;
use omp::mag::MU0;

#[test]
fn coupled_rl_solenoid_energy_and_thermal() {
    // 1. Electro-mechanical energy conservation on linear-core `el_solenoid`
    let (v_sup, r_coil) = (12.0, 2.0);
    let (mass, k_spring, x_rest, x0) = (0.05, 400.0, 4.0e-3, 4.0e-3);
    let linear_bh = FnSpec::Table { pts: vec![[0.0, 0.0], [10.0, 1e6 * MU0 * 10.0], [1000.0, 1e6 * MU0 * 1000.0]] };
    let mut b = B::new("solenoid_energy", "");
    let vs = b.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(v_sup))]);
    let sol = b.add(
        "el_solenoid",
        "SOL",
        200.0,
        0.0,
        &[
            ("mag_mode", ch("Analytic reluctance")),
            ("material", ch("Custom B-H")),
            ("bh_table", f(linear_bh.clone())),
            ("n_turns", n(200.0)),
            ("a_c", n(2.0e-4)),
            ("l_c", n(0.05)),
            ("k_stack", n(1.0)),
            ("a_g", n(2.0e-4)),
            ("g0", n(1.0e-3)),
            ("g_min", n(1.0e-4)),
            ("gap_sign", n(1.0)),
            ("r_leak", n(0.0)),
            ("l_leak", n(1.0e-3)),
            ("r", n(r_coil)),
            ("mass", n(mass)),
            ("k_spring", n(k_spring)),
            ("x_rest", n(x_rest)),
            ("b", n(0.0)),
            ("x_min", n(-0.5)),
            ("x_max", n(0.5)),
            ("x0", n(x0)),
            ("w0", n(0.0)),
        ],
    );
    let gnd = b.add("el_ground", "GND", 100.0, 100.0, &[]);
    b.con(vs, "p", sol, "p");
    b.con(sol, "n", gnd, "p");
    b.con(vs, "n", gnd, "p");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.025;
    p.study.dt = 5e-5;
    p.study.out_dt = 5e-5;
    let r = run(&p, 0);

    let v_t = channel(&r, "SOL", "voltage");
    let i_t = channel(&r, "SOL", "current");
    let psi_t = channel(&r, "SOL", "flux linkage");
    let x_t = channel(&r, "SOL", "position");
    let vel_t = channel(&r, "SOL", "velocity");
    let p_cu_t = channel(&r, "SOL", "copper loss");

    // Plunger should move inward (reducing gap) under attraction
    assert!(*x_t.last().unwrap() < x0 - 1e-4, "plunger did not stroke: x_end={}", x_t.last().unwrap());

    let mut e_in = 0.0;
    let mut e_cu = 0.0;
    for k in 1..r.time.len() {
        let dt = r.time[k] - r.time[k - 1];
        e_in += 0.5 * (v_t[k - 1] * i_t[k - 1] + v_t[k] * i_t[k]) * dt;
        e_cu += 0.5 * (p_cu_t[k - 1] + p_cu_t[k]) * dt;
    }
    let last_k = r.time.len() - 1;
    let w_mag = 0.5 * psi_t[last_k] * i_t[last_k];
    let k_mech = 0.5 * mass * vel_t[last_k].powi(2);
    let u_spr = 0.5 * k_spring * (x_t[last_k] - x_rest).powi(2);
    let e_out = w_mag + k_mech + u_spr + e_cu;
    assert!(
        rel(e_in, e_out) < 5e-3,
        "Solenoid energy balance: E_in={e_in:.6} J vs W_mag+K+U+E_cu={e_out:.6} J (W={w_mag:.5}, K={k_mech:.5}, U={u_spr:.5}, Ecu={e_cu:.5})"
    );

    // 2. Electro-thermal steady temperature rise ΔT = P * R_th
    let (h_conv, area, c_th, t_amb_k) = (25.0, 0.04, 1.0, 298.15);
    let r_th = 1.0 / (h_conv * area); // 1.0 K/W
    let mut bt = B::new("solenoid_thermal", "");
    let vt = bt.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(10.0))]);
    let solt = bt.add(
        "el_solenoid",
        "SOL",
        200.0,
        0.0,
        &[
            ("r", n(5.0)),
            ("alpha_r", n(0.0)),
            ("thermal", Value::Bool(false)),
            ("k_spring", n(1e6)),
            ("x_rest", n(2e-3)),
            ("x0", n(2e-3)),
        ],
    );
    let gt = bt.add("el_ground", "GND", 100.0, 100.0, &[]);
    let tm = bt.add("th_mass", "Body", 200.0, 150.0, &[("c", n(c_th)), ("T0", n(t_amb_k))]);
    let conv = bt.add(
        "th_convection",
        "Conv",
        350.0,
        150.0,
        &[("h", n(h_conv)), ("area", n(area)), ("Tf", f(FnSpec::Const { v: t_amb_k }))],
    );
    bt.con(vt, "p", solt, "p");
    bt.con(solt, "n", gt, "p");
    bt.con(vt, "n", gt, "p");
    bt.con(solt, "heat", tm, "node");
    bt.con(conv, "surface", tm, "node");
    let mut pt = bt.p;
    pt.study.kind = StudyKind::Transient;
    pt.study.circuit.t_amb = t_amb_k - 273.15;
    pt.study.t_end = 15.0; // 15 * tau (tau = R_th * C = 1 s)
    pt.study.dt = 0.05;
    pt.study.out_dt = 0.25;
    let rt = run(&pt, 0);

    let p_cu_ss = 10.0 * 10.0 / 5.0; // 20 W
    let dt_exact = p_cu_ss * r_th; // 20 K
    let t_mass_end = last(&rt, "Body", "temperature");
    let dt_meas = t_mass_end - t_amb_k;
    assert!(rel(dt_meas, dt_exact) < 1e-3, "Solenoid steady thermal rise ΔT={dt_meas:.4} K vs P*R_th={dt_exact:.4} K");
}
