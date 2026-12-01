//! Propulsion nozzle between two constant reservoirs: choked mass flow and thrust of a converging
//! nozzle, and thrust of a converging–diverging nozzle at its design area ratio, against the
//! isentropic ideal-gas relations.

mod common;
use common::*;

const P0: f64 = 5e5;
const PB: f64 = 1e5;
const T0: f64 = 300.0;
const AT: f64 = 1e-3;
const CD: f64 = 0.98;

/// Air supply (P0, T0) → nozzle (throat AT, exit `ae`) → ambient PB.
fn model(ae: f64) -> Project {
    let mut b = B::new("nozzle", "");
    let src = b.add("gas_ambient", "Supply", 80.0, 100.0, &[("p", f(FnSpec::Const { v: P0 })), ("T", f(FnSpec::Const { v: T0 }))]);
    let noz = b.add("gas_nozzle", "Nozzle", 260.0, 100.0, &[("a_t", n(AT)), ("a_e", n(ae)), ("cd", n(CD))]);
    let amb = b.add("gas_ambient", "Ambient", 440.0, 100.0, &[("p", f(FnSpec::Const { v: PB })), ("T", f(FnSpec::Const { v: T0 }))]);
    b.con(src, "node", noz, "in");
    b.con(noz, "out", amb, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.02;
    s.dt = 1e-3;
    s.out_dt = 1e-3;
    b.p
}

/// (γ, R) of the air of the Gas Setup at T0.
fn air() -> (f64, f64) {
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let y = mech.y_of_x("O2:1, N2:3.76").unwrap();
    let m = mech.mix(&y);
    (m.gamma(T0), m.r)
}

#[test]
fn converging_nozzle_choked_flow_and_thrust() {
    let (g, rg) = air();
    let res = run(&model(AT), 0);
    let md = last(&res, "Nozzle", "mass flow");
    let md_ideal = CD * AT * P0 * (g / (rg * T0)).sqrt() * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)));
    assert!(rel(md, md_ideal) < 0.02, "choked mass flow {md} vs {md_ideal}");
    // sonic exit: u* = sqrt(γ R T*), p* = p0 (2/(γ+1))^(γ/(γ−1))
    let ts = T0 * 2.0 / (g + 1.0);
    let us = (g * rg * ts).sqrt();
    let ps = P0 * (2.0 / (g + 1.0)).powf(g / (g - 1.0));
    let thrust_ideal = md * us + (ps - PB) * AT;
    let thrust = last(&res, "Nozzle", "thrust");
    assert!(rel(thrust, thrust_ideal) < 0.03, "thrust {thrust} vs {thrust_ideal}");
    assert!(rel(last(&res, "Nozzle", "exit velocity"), us) < 0.02);
    assert!(rel(last(&res, "Nozzle", "exit Mach number"), 1.0) < 0.01);
}

#[test]
fn converging_diverging_nozzle_at_design_area_ratio() {
    let (g, rg) = air();
    // exit Mach number for full expansion to the back pressure, and the area ratio that gives it
    let me = (2.0 / (g - 1.0) * ((P0 / PB).powf((g - 1.0) / g) - 1.0)).sqrt();
    let ar = (1.0 / me) * (2.0 / (g + 1.0) * (1.0 + 0.5 * (g - 1.0) * me * me)).powf((g + 1.0) / (2.0 * (g - 1.0)));
    assert!(ar > 1.2 && ar < 1.6, "area ratio {ar}");
    let res = run(&model(AT * ar), 0);
    let md = last(&res, "Nozzle", "mass flow");
    let md_ideal = CD * AT * P0 * (g / (rg * T0)).sqrt() * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)));
    assert!(rel(md, md_ideal) < 0.02, "mass flow {md} vs {md_ideal}");
    assert!(rel(last(&res, "Nozzle", "exit Mach number"), me) < 0.02, "exit Mach number");
    // perfectly expanded: p_e = p_b, thrust = ṁ·u_e
    let te = T0 / (1.0 + 0.5 * (g - 1.0) * me * me);
    let ue = me * (g * rg * te).sqrt();
    let thrust = last(&res, "Nozzle", "thrust");
    assert!(rel(thrust, md * ue) < 0.03, "thrust {thrust} vs {}", md * ue);
    // the diverging section raises the thrust (by ≈ 2 % here) above the converging nozzle's
    let conv = last(&run(&model(AT), 0), "Nozzle", "thrust");
    assert!(thrust > 1.01 * conv, "con-di {thrust} N vs converging {conv} N");
}
