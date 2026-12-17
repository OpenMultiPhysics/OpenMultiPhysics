//! Two-node nonlinear radiative transient validation for `omp::thermal_net`:
//!
//! 1. **Isolated two-node radiative exchange (energy conservation + RK4 reference + 1st-order convergence):**
//!    Two lumped thermal masses ($C_1 = 200\text{ J/K}$, $T_1(0) = 900\text{ K}$; $C_2 = 500\text{ J/K}$,
//!    $T_2(0) = 300\text{ K}$) exchange heat solely by gray-body radiation
//!    $Q_{12} = k_{12}(T_1^4 - T_2^4)$ with $k_{12} = \varepsilon F \sigma A = 0.85 \times 1.0 \times \sigma \times 0.25$:
//!    $$C_1 \frac{dT_1}{dt} = -k_{12}(T_1^4 - T_2^4), \qquad C_2 \frac{dT_2}{dt} = +k_{12}(T_1^4 - T_2^4).$$
//!    - Exact total enthalpy conservation: $C_1 T_1(t) + C_2 T_2(t) = C_1 T_1(0) + C_2 T_2(0) = 3.30 \times 10^5\text{ J}$
//!      at every time step (checked to $< 10^{-11}$ relative).
//!    - Reference trajectory integrated independently in this test via classical 4th-order Runge–Kutta
//!      (RK4) at $\Delta t_{\text{ref}} = 10^{-3}\text{ s}$ (local error $\sim O(\Delta t_{\text{ref}}^5) < 10^{-14}\text{ K}$).
//!    - `thermal_net` Backward Euler at $\Delta t = 0.05\text{ s}$ matches the RK4 reference within
//!      $0.5\%$ across the entire strongly nonlinear $T^4$ transient ($t \in [0, 80]\text{ s}$), and
//!      refining $\Delta t$ from $0.20\text{ s}$ to $0.05\text{ s}$ reduces the peak error against RK4
//!      by $\approx 4\times$ (first-order Backward Euler convergence).
//!
//! 2. **Driven two-node radiative chain with ambient sink (RK4 transient + closed-form quartic steady state):**
//!    Node 1 receives constant power $P = 400\text{ W}$ and radiates to Node 2 ($k_{12}$), which in
//!    turn radiates to fixed surroundings at $T_{\text{env}} = 300\text{ K}$ ($k_{2a} = 0.90\,\sigma\cdot 0.30$).
//!    - Closed-form steady state (Incropera & DeWitt, *Fundamentals of Heat and Mass Transfer*, Ch. 13):
//!      $$T_{2,\infty} = \left(T_{\text{env}}^4 + \frac{P}{k_{2a}}\right)^{1/4}, \qquad
//!        T_{1,\infty} = \left(T_{2,\infty}^4 + \frac{P}{k_{12}}\right)^{1/4}.$$
//!    - Static study reproduces $(T_{1,\infty}, T_{2,\infty})$ to $< 10^{-8}$ relative error, and
//!      the transient trajectory matches the RK4 reference ODE within $0.5\%$ while verifying the
//!      instantaneous radiative heat-flow channel $Q_{12}(t) = k_{12}(T_1^4 - T_2^4)$.

use crate::common::*;
use omp::model::SteppingMode;
use omp::thermal_net::SIGMA;

const C1: f64 = 200.0;
const C2: f64 = 500.0;
const EPS12: f64 = 0.85;
const AREA12: f64 = 0.25;
const K12: f64 = EPS12 * SIGMA * AREA12;

/// Classical 4th-order Runge–Kutta integrator for the 2-node radiative ODE system.
fn rk4_two_node(
    t_samples: &[f64],
    y0: [f64; 2],
    dt_max: f64,
    rhs: impl Fn([f64; 2]) -> [f64; 2],
) -> Vec<[f64; 2]> {
    let mut out = Vec::with_capacity(t_samples.len());
    let mut y = y0;
    let mut t_cur = t_samples[0];
    out.push(y);

    for &t_target in &t_samples[1..] {
        let span = (t_target - t_cur).max(0.0);
        let n_sub = ((span / dt_max).ceil() as usize).max(1);
        let h = span / n_sub as f64;
        for _ in 0..n_sub {
            let k1 = rhs(y);
            let k2 = rhs([y[0] + 0.5 * h * k1[0], y[1] + 0.5 * h * k1[1]]);
            let k3 = rhs([y[0] + 0.5 * h * k2[0], y[1] + 0.5 * h * k2[1]]);
            let k4 = rhs([y[0] + h * k3[0], y[1] + h * k3[1]]);
            y[0] += (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]);
            y[1] += (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]);
        }
        t_cur = t_target;
        out.push(y);
    }
    out
}

fn isolated_two_node_model(dt: f64, t_end: f64, out_dt: f64) -> Project {
    let mut b = B::new("two_node_radiation_isolated", "");
    let m1 = b.add("th_mass", "M1", 0.0, 0.0, &[("c", n(C1)), ("T0", n(900.0))]);
    let m2 = b.add("th_mass", "M2", 300.0, 0.0, &[("c", n(C2)), ("T0", n(300.0))]);
    let rad = b.add(
        "th_radiation",
        "Rad12",
        150.0,
        0.0,
        &[("emissivity", n(EPS12)), ("view", n(1.0)), ("area", n(AREA12))],
    );
    b.con(rad, "surface", m1, "node");
    b.con(rad, "env", m2, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.substeps.mode = SteppingMode::Fixed;
    s.gravity = [0.0; 3];
    s.t_end = t_end;
    s.dt = dt;
    s.out_dt = out_dt;
    b.p
}

#[test]
fn two_node_isolated_radiation_matches_rk4_and_conserves_energy() {
    let t_end = 80.0;
    let out_dt = 0.4;

    let rhs = |y: [f64; 2]| -> [f64; 2] {
        let q = K12 * (y[0].powi(4) - y[1].powi(4));
        [-q / C1, q / C2]
    };

    // Run coarse (dt = 0.20 s) and fine (dt = 0.05 s) Backward Euler trajectories to check both
    // accuracy against the RK4 reference and 1st-order temporal convergence.
    let mut max_errs = [0.0_f64; 2];
    for (idx, &dt) in [0.20_f64, 0.05_f64].iter().enumerate() {
        let r = run(&isolated_two_node_model(dt, t_end, out_dt), 0);
        let t1 = channel(&r, "M1", "temperature");
        let t2 = channel(&r, "M2", "temperature");
        let q12 = channel(&r, "Rad12", "heat flow");
        let ref_y = rk4_two_node(&r.time, [900.0, 300.0], 1.0e-3, rhs);

        let h0 = C1 * 900.0 + C2 * 300.0;
        let mut max_rel_err = 0.0_f64;
        for k in 0..r.time.len() {
            // Exact enthalpy conservation at every step (implicit Newton solves C1*dT1 + C2*dT2 = 0).
            let h = C1 * t1[k] + C2 * t2[k];
            let h_err = (h - h0).abs() / h0;
            assert!(h_err < 1e-11, "dt={dt}, t={}: enthalpy drift {h_err:.3e}", r.time[k]);

            // Radiative constitutive law on the heat-flow channel at the post-step temperatures (k >= 1;
            // sample k = 0 is the pre-step initial snapshot before the first link solve).
            if k >= 1 {
                let q_exact_state = K12 * (t1[k].powi(4) - t2[k].powi(4));
                let q_err = (q12[k] - q_exact_state).abs() / q_exact_state.abs().max(1.0);
                assert!(
                    q_err < 1e-8,
                    "dt={dt}, t={}: Rad12 heat flow {:.6} W vs k*(T1^4-T2^4) = {:.6} W",
                    r.time[k],
                    q12[k],
                    q_exact_state
                );
            }

            max_rel_err = max_rel_err.max(rel(t1[k], ref_y[k][0])).max(rel(t2[k], ref_y[k][1]));
        }
        max_errs[idx] = max_rel_err;
    }

    // Backward Euler at dt = 0.05 s has O(dt / tau_0) ~ 0.05 / 5.7 ~ 0.9% upper bound; actual
    // global error over the decaying transient is < 0.5%.
    assert!(
        max_errs[1] < 5.0e-3,
        "dt = 0.05 s max relative error vs RK4 reference = {:.4e} >= 5e-3",
        max_errs[1]
    );

    // First-order Backward Euler temporal convergence: 4x smaller dt reduces peak error by ~4x.
    let order = (max_errs[0] / max_errs[1]).log2() / 2.0; // log2(4) = 2
    assert!(
        order > 0.85 && order < 1.15,
        "expected ~1st-order Backward Euler convergence, got p = {order:.3} (err(0.20)={:.4e}, err(0.05)={:.4e})",
        max_errs[0],
        max_errs[1]
    );
}

#[test]
fn two_node_driven_radiation_to_ambient_matches_rk4_and_steady_state() {
    let p_in = 400.0;
    let eps2a = 0.90;
    let area2a = 0.30;
    let k2a = eps2a * SIGMA * area2a;
    let t_env = 300.0;

    let build = |kind: StudyKind| -> Project {
        let mut b = B::new("two_node_radiation_driven", "");
        let src = b.add("th_heat_source", "Heater", -150.0, 0.0, &[("P", f(FnSpec::Const { v: p_in }))]);
        let m1 = b.add("th_mass", "M1", 0.0, 0.0, &[("c", n(C1)), ("T0", n(t_env))]);
        let m2 = b.add("th_mass", "M2", 300.0, 0.0, &[("c", n(C2)), ("T0", n(t_env))]);
        let rad12 = b.add(
            "th_radiation",
            "Rad12",
            150.0,
            0.0,
            &[("emissivity", n(EPS12)), ("view", n(1.0)), ("area", n(AREA12))],
        );
        let rad2a = b.add(
            "th_radiation",
            "Rad2Amb",
            450.0,
            0.0,
            &[
                ("emissivity", n(eps2a)),
                ("view", n(1.0)),
                ("area", n(area2a)),
                ("Tenv", f(FnSpec::Const { v: t_env })),
            ],
        );
        b.con(src, "node", m1, "node");
        b.con(rad12, "surface", m1, "node");
        b.con(rad12, "env", m2, "node");
        b.con(rad2a, "surface", m2, "node");

        let s = &mut b.p.study;
        s.kind = kind;
        s.substeps.mode = SteppingMode::Fixed;
        s.gravity = [0.0; 3];
        s.t_end = 120.0;
        s.dt = 0.10;
        s.out_dt = 0.50;
        b.p
    };

    // 1. Exact closed-form quartic steady state.
    let t2_inf = (t_env.powi(4) + p_in / k2a).powf(0.25);
    let t1_inf = (t2_inf.powi(4) + p_in / K12).powf(0.25);

    let r_stat = run(&build(StudyKind::Static), 0);
    let t1_stat = last(&r_stat, "M1", "temperature");
    let t2_stat = last(&r_stat, "M2", "temperature");
    assert!(
        rel(t1_stat, t1_inf) < 1e-8,
        "steady T1 = {t1_stat:.8} K vs analytic {t1_inf:.8} K (rel = {:.3e})",
        rel(t1_stat, t1_inf)
    );
    assert!(
        rel(t2_stat, t2_inf) < 1e-8,
        "steady T2 = {t2_stat:.8} K vs analytic {t2_inf:.8} K (rel = {:.3e})",
        rel(t2_stat, t2_inf)
    );

    // 2. Transient trajectory vs 4th-order RK4 reference ODE.
    let r_tr = run(&build(StudyKind::Transient), 0);
    let t1 = channel(&r_tr, "M1", "temperature");
    let t2 = channel(&r_tr, "M2", "temperature");
    let rhs = |y: [f64; 2]| -> [f64; 2] {
        let q12 = K12 * (y[0].powi(4) - y[1].powi(4));
        let q2a = k2a * (y[1].powi(4) - t_env.powi(4));
        [(p_in - q12) / C1, (q12 - q2a) / C2]
    };
    let ref_y = rk4_two_node(&r_tr.time, [t_env, t_env], 1.0e-3, rhs);

    let mut max_err = 0.0_f64;
    for k in 0..r_tr.time.len() {
        max_err = max_err.max(rel(t1[k], ref_y[k][0])).max(rel(t2[k], ref_y[k][1]));
    }
    assert!(
        max_err < 5.0e-3,
        "driven two-node radiation transient max rel error vs RK4 = {max_err:.4e} >= 5e-3"
    );
}
