//! Discrete adjoint sensitivity validation for the lumped thermal network solver.
//!
//! Reference: central finite differences on a pure lumped thermal network constructed via
//! `Project` + `assemble::assemble` containing three thermal masses (`M1`, `M2`, `M3`), a fixed
//! temperature boundary (`Tamb`), a constant heat source (`Q1`), three conduction paths
//! (`Cond12`, `Cond2A`, `Cond3A`), a nonlinear `T^4` radiation path (`Rad1A`), and an advective
//! coolant stream (`Flow23`).
//!
//! Covers `steady_param_grads` and `transient_param_grads` (10 backward-Euler steps) for
//! `link_g`, `link_rad`, `link_adv`, `source_p`, and `fixed_t`. Tolerance: relative error < 1e-8
//! (exact discrete adjoint of the Newton-solved steady and backward-Euler equations).

use crate::common::*;
use omp::assemble::assemble;
use omp::thermal_net::{Runtime, SIGMA};

#[derive(Clone, Copy)]
struct ThermalParams {
    g12: f64,
    g2a: f64,
    g3a: f64,
    eps: f64,
    q_lpm: f64,
    p_src: f64,
    t_amb: f64,
}

impl Default for ThermalParams {
    fn default() -> Self {
        Self {
            g12: 3.5,
            g2a: 2.0,
            g3a: 4.0,
            eps: 0.85,
            q_lpm: 0.5,
            p_src: 120.0,
            t_amb: 290.0,
        }
    }
}

const RAD_AREA: f64 = 0.05;
const RAD_VIEW: f64 = 1.0;
const FLOW_RHO: f64 = 1000.0;
const FLOW_CP: f64 = 4180.0;

fn build_thermal_runtime(tp: ThermalParams) -> (omp::assemble::Built, Runtime) {
    let mut b = B::new("thermal_ad", "");
    let m1 = b.add("th_mass", "M1", 0.0, 0.0, &[("c", n(50.0)), ("T0", n(310.0))]);
    let m2 = b.add("th_mass", "M2", 150.0, 0.0, &[("c", n(80.0)), ("T0", n(300.0))]);
    let m3 = b.add("th_mass", "M3", 300.0, 0.0, &[("c", n(60.0)), ("T0", n(295.0))]);
    let tamb = b.add("th_temperature", "Tamb", 150.0, 150.0, &[("T", f(FnSpec::Const { v: tp.t_amb }))]);
    let q1 = b.add("th_heat_source", "Q1", 0.0, -100.0, &[("P", f(FnSpec::Const { v: tp.p_src }))]);
    let c12 = b.add(
        "th_conduction",
        "Cond12",
        75.0,
        0.0,
        &[("mode", ch("Thermal conductance")), ("g", n(tp.g12))],
    );
    let c2a = b.add(
        "th_conduction",
        "Cond2A",
        150.0,
        75.0,
        &[("mode", ch("Thermal conductance")), ("g", n(tp.g2a))],
    );
    let rad = b.add(
        "th_radiation",
        "Rad1A",
        75.0,
        100.0,
        &[("emissivity", n(tp.eps)), ("view", n(RAD_VIEW)), ("area", n(RAD_AREA))],
    );
    let adv = b.add(
        "th_flow",
        "Flow23",
        225.0,
        0.0,
        &[
            ("q", n(tp.q_lpm)),
            ("speed", f(FnSpec::Const { v: 1.0 })),
            ("rho", n(FLOW_RHO)),
            ("cp", n(FLOW_CP)),
        ],
    );
    let c3a = b.add(
        "th_conduction",
        "Cond3A",
        225.0,
        75.0,
        &[("mode", ch("Thermal conductance")), ("g", n(tp.g3a))],
    );

    b.con(q1, "node", m1, "node");
    b.con(c12, "a", m1, "node");
    b.con(c12, "b", m2, "node");
    b.con(c2a, "a", m2, "node");
    b.con(c2a, "b", tamb, "node");
    b.con(rad, "surface", m1, "node");
    b.con(rad, "env", tamb, "node");
    b.con(adv, "in", m2, "node");
    b.con(adv, "out", m3, "node");
    b.con(c3a, "a", m3, "node");
    b.con(c3a, "b", tamb, "node");

    let mut built = assemble(&b.p, 0).expect("assemble thermal network");
    let th = built.thermal.take().expect("thermal runtime present");
    (built, th)
}

fn assert_rel_close(got: f64, expected: f64, tol: f64, label: &str) {
    let denom = expected.abs().max(1e-12);
    let err = (got - expected).abs() / denom;
    assert!(
        err < tol,
        "{label}: adjoint = {got:.12e}, FD = {expected:.12e}, rel_err = {err:.3e} >= {tol:.1e}"
    );
}

#[test]
fn thermal_network_steady_and_transient_adjoints_match_fd() {
    let base = ThermalParams::default();
    let w_nodes = [1.0, 0.5, 0.3, 0.0]; // nodes: 0=M1, 1=M2, 2=M3, 3=Tamb

    // --- 1. Steady-state adjoint ---
    let (_b0, mut th_steady) = build_thermal_runtime(base);
    th_steady.steady().expect("steady solve");
    let grads_s = th_steady.steady_param_grads(&w_nodes).expect("steady_param_grads");
    assert_eq!(grads_s.link_g.len(), 5);
    assert_eq!(grads_s.source_p.len(), 1);
    assert_eq!(grads_s.fixed_t.len(), 1);

    let eval_steady = |tp: ThermalParams| -> f64 {
        let (_b, mut th) = build_thermal_runtime(tp);
        th.steady().expect("steady FD solve");
        w_nodes[0] * th.out[0] + w_nodes[1] * th.out[2] + w_nodes[2] * th.out[4]
    };

    // --- 2. Transient adjoint (10 backward-Euler steps of dt = 5 s) ---
    let dt = 5.0;
    let nsteps = 10;
    let w_final = [0.2, 0.4, 1.0, 0.0];
    let (_bt0, th_tr) = build_thermal_runtime(base);
    let grads_t = th_tr
        .transient_param_grads(0.0, dt, nsteps, &w_final)
        .expect("transient_param_grads");

    let eval_transient = |tp: ThermalParams| -> f64 {
        let (mut b, mut th) = build_thermal_runtime(tp);
        for k in 1..=nsteps {
            let t1 = (k as f64) * dt;
            th.after(&mut b.sim, None, t1, dt).expect("transient FD step");
        }
        w_final[0] * th.out[0] + w_final[1] * th.out[2] + w_final[2] * th.out[4]
    };

    let rad_factor = RAD_VIEW * SIGMA * RAD_AREA;
    let adv_factor = FLOW_RHO * FLOW_CP / 60_000.0;

    let checks: [(&str, f64, f64, f64, fn(&mut ThermalParams, f64)); 7] = [
        ("g12", 1e-5, grads_s.link_g[0], grads_t.link_g[0], |p, d| p.g12 += d),
        ("g2a", 1e-5, grads_s.link_g[1], grads_t.link_g[1], |p, d| p.g2a += d),
        ("eps (rad)", 1e-5, grads_s.link_rad[2] * rad_factor, grads_t.link_rad[2] * rad_factor, |p, d| p.eps += d),
        ("q_lpm (adv)", 1e-5, grads_s.link_adv[3] * adv_factor, grads_t.link_adv[3] * adv_factor, |p, d| p.q_lpm += d),
        ("g3a", 1e-5, grads_s.link_g[4], grads_t.link_g[4], |p, d| p.g3a += d),
        ("p_src", 1e-4, grads_s.source_p[0], grads_t.source_p[0], |p, d| p.p_src += d),
        ("t_amb", 1e-4, grads_s.fixed_t[0], grads_t.fixed_t[0], |p, d| p.t_amb += d),
    ];

    for (name, h, adj_s, adj_t, mutate) in checks {
        let mut tp_p = base;
        let mut tp_m = base;
        mutate(&mut tp_p, h);
        mutate(&mut tp_m, -h);

        let fd_s = (eval_steady(tp_p) - eval_steady(tp_m)) / (2.0 * h);
        assert_rel_close(adj_s, fd_s, 1e-8, &format!("steady dJ/d({name})"));

        let fd_t = (eval_transient(tp_p) - eval_transient(tp_m)) / (2.0 * h);
        assert_rel_close(adj_t, fd_t, 1e-8, &format!("transient dJ/d({name})"));
    }
}
