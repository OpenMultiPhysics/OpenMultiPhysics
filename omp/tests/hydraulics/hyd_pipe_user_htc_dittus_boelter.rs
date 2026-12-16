//! User-code film coefficient of a pipe (`htc_model` = "User code (omp_htc)" with the module `builtin:physics`, which returns
//! the Dittus-Boelter coefficient h = 0.023 Re^0.8 Pr^0.4 k / D) in a heated water line.
//!
//! Water at 300 K enters a 20 mm pipe of 2 m (12 subvolumes, wall node held at 305 K) at 0.24 kg/s (14.45 L/min, Re about
//! 1.8e4). Each upwind cell is an ideal mixed volume that relaxes towards the wall: T_k = (T_{k-1} + (a/N) T_w)/(1 + a/N), so
//! the outlet temperature is T_out = T_w - (T_w - T_in)/(1 + a/N)^N with a = h pi D L/(m_dot c_p) and N = 12 (exact for the
//! cell chain, not a discretization error). Properties of water at the film temperature 302.5 K (Incropera, interpolated):
//! mu = 8.1e-4 Pa s, k = 0.6165 W/(m K), Pr = 5.5, c_p = 4179 J/(kg K), rho = 996.6 kg/m3: h = 3690 W/(m2 K), a = 0.463,
//! dT = T_out - T_in = 1.82 K. The observable is the wall heat flow Q = m_dot c_p dT (the outlet node of the line is a fixed
//! reservoir temperature, so its temperature channel does not show the liquid).
//!
//! Tolerance 2.5 % on dT: dT is proportional to h, and h ~ mu^-0.4 k^0.6 c_p^0.4 for fixed m_dot, so the 2-3 % spread of water
//! property tables and of the Vogel / Kell fits of the liquid model moves it by about 1 %. The built-in Gnielinski coefficient
//! is 5-7 % higher (Nu = 128 against 120 at the same Re and Pr; the built-in run gave Q = 1901 W, dT = 1.89 K), so the user
//! module is shown to replace it: the user-code run is at least 3 % below the built-in run and the built-in run reproduces
//! the Gnielinski reference (dT = 1.92 K) within the same 2.5 %.
//!
//! Needs a build with the user-code heat transfer hook of `hyd_pipe` (`omp/src/hyd/friction.rs`).

use crate::common::*;

/// Heat flow from the wall [W] and the mass flow [kg/s] of the heated line, with or without the user-code film coefficient.
fn heated_line(user: bool) -> (f64, f64) {
    let q_lpm = 14.45;
    let mut b = B::new("pipe", "user-code film coefficient");
    let src = b.add(
        "hyd_ambient",
        "Source",
        0.0,
        0.0,
        &[("mode", ch("Flow source")), ("q", f(FnSpec::Const { v: q_lpm })), ("T", f(FnSpec::Const { v: 300.0 }))],
    );
    let mut prm: Vec<(&str, Value)> = vec![("len", n(2.0)), ("d", n(20.0)), ("nsub", i(12))];
    if user {
        prm.push(("htc_model", ch("User code (omp_htc)")));
        prm.push(("htc_module", Value::Text("builtin:physics".into())));
    }
    let pipe = b.add("hyd_pipe", "Pipe", 200.0, 0.0, &prm);
    let out = b.add("hyd_ambient", "Outlet", 400.0, 0.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let wall = b.add("th_temperature", "Wall", 200.0, 150.0, &[("T", f(FnSpec::Const { v: 305.0 }))]);
    b.con(src, "node", pipe, "in");
    b.con(pipe, "out", out, "node");
    b.con(wall, "node", pipe, "heat");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 20.0; // 8 residence times of 2.6 s
    s.dt = 0.05;
    s.out_dt = 0.05;
    s.gravity = [0.0; 3];
    let r = run(&b.p, 0);
    let k = r.time.len() - 1;
    let settled = channel(&r, "Pipe", "heat from wall");
    assert!(
        (settled[k] - settled[k - r.time.len() / 10]).abs() < 1e-3 * settled[k],
        "the wall heat flow has not settled"
    );
    (last(&r, "Pipe", "heat from wall"), 996.6 * q_lpm / 60000.0)
}

/// Outlet-minus-inlet temperature of the 12-cell chain for the film coefficient `h` [W/(m2 K)] (exact for the upwind cells).
fn chain_rise(h: f64, mdot: f64) -> f64 {
    let (cp, d, l, n_sub) = (4179.0, 0.02, 2.0, 12.0);
    let a = h * std::f64::consts::PI * d * l / (mdot * cp);
    5.0 * (1.0 - (1.0 + a / n_sub).powf(-n_sub))
}

#[test]
fn pipe_user_htc_dittus_boelter() {
    let (q_user, mdot) = heated_line(true);
    let (q_built, _) = heated_line(false);
    let cp = 4179.0;
    let (d, mu, k, pr): (f64, f64, f64, f64) = (0.02, 8.1e-4, 0.6165, 5.5);
    let re = 4.0 * mdot / (std::f64::consts::PI * d * mu);
    let h_db = 0.023 * re.powf(0.8) * pr.powf(0.4) * k / d;
    let dt_db = chain_rise(h_db, mdot);
    let dt_user = q_user / (mdot * cp);
    assert!(
        rel(dt_user, dt_db) < 0.025,
        "user-code dT {dt_user} K vs Dittus-Boelter chain {dt_db} K (Re {re:.0}, h {h_db:.0})"
    );
    // Gnielinski reference of the built-in coefficient
    let f = (0.79 * re.ln() - 1.64).powi(-2);
    let nu_g = (f / 8.0) * (re - 1000.0) * pr / (1.0 + 12.7 * (f / 8.0).sqrt() * (pr.powf(2.0 / 3.0) - 1.0));
    let dt_g = chain_rise(nu_g * k / d, mdot);
    let dt_built = q_built / (mdot * cp);
    assert!(rel(dt_built, dt_g) < 0.025, "built-in dT {dt_built} K vs Gnielinski chain {dt_g} K");
    assert!(
        dt_user < 0.97 * dt_built,
        "the module did not replace the built-in coefficient: user {dt_user} K, built-in {dt_built} K"
    );
}
