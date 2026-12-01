//! Rocket nozzle example (gaseous H2/O2, O/F = 6, ṁ = 5.824 kg/s, throat radius 25 mm, Rao bell ε = 40) at
//! 30 km altitude (p_b = 1197 Pa), checked against the ideal-rocket equations and the steady analysis:
//!
//! * mass conservation: at the end of the run the throat and exit mass flows equal the injected 5.824 kg/s;
//! * choked throat: c* = p_c·A_t/ṁ of the transient finite-volume run agrees with the steady shifting-
//!   equilibrium c* from the same chamber state (CEA-style maximum mass flux throat) within 1.5 %, and lies
//!   between the frozen value and the ideal constant-γ value plus 3 %
//!   (Sutton & Biblarz eq. 3-32 with the frozen chamber γ: c* ≈ 2316 m/s; equilibrium ≈ 2360 m/s);
//! * thrust: C_F = F/(p_c·A_t) of the transient run agrees with the steady shifting-equilibrium C_F at the
//!   back pressure within 3 % (≈ 1.93) and exceeds the frozen one;
//! * the exit flow is supersonic (no normal shock in the nozzle once started at this back pressure).
//!
//! Tolerances: the transient chemistry is operator-split once per 10 µs step (the gas moves ≈ 4 cm between
//! equilibrium updates near the exit), the 150-cell MUSCL scheme is first order at the end cells and the
//! exit state is read at the last cell centre; the prototype puts these together at ≈ 1 % in C_F.

mod common;
use common::*;

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics.iter().find(|m| m.0 == comp && m.1 == name).map(|m| m.2).unwrap_or_else(|| panic!("metric {comp} / {name} missing"))
}

#[test]
fn rocket_nozzle_altitude_matches_steady_and_ideal_rocket() {
    if !omp::gas::cantera::available() {
        return;
    }
    let p = demo_id("rocket_nozzle");
    let r = run(&p, 1);
    assert!(r.error.is_none(), "run failed: {:?}", r.error);
    let mdot = 5.824;
    let (mt, me) = (last(&r, "Nozzle", "mass flow (throat)"), last(&r, "Nozzle", "mass flow (exit)"));
    assert!(rel(mt, mdot) < 1e-2, "throat mass flow {mt} kg/s vs injected {mdot}");
    assert!(rel(me, mdot) < 1e-2, "exit mass flow {me} kg/s vs injected {mdot}");
    // choked throat: c* of the transient run against the steady analysis and the ideal rocket
    let cs = last(&r, "Nozzle", "characteristic velocity c*");
    let cs_eq = metric(&r, "Nozzle (shifting equilibrium)", "characteristic velocity c*");
    let cs_fr = metric(&r, "Nozzle (frozen)", "characteristic velocity c*");
    let cs_id = metric(&r, "Nozzle", "ideal rocket: c*");
    assert!(rel(cs, cs_eq) < 1.5e-2, "c* transient {cs} vs steady equilibrium {cs_eq} m/s");
    assert!(cs_eq > cs_fr && cs_fr > 0.99 * cs_id && cs_eq < 1.03 * cs_id, "c* eq {cs_eq}, frozen {cs_fr}, ideal {cs_id}");
    // chamber pressure from the choked-flow relation p_c = ṁ·c*/A_t
    let at = std::f64::consts::PI * 0.025f64.powi(2);
    let pc = last(&r, "Nozzle", "chamber pressure");
    assert!(rel(pc, mdot * cs_eq / at) < 2e-2, "chamber pressure {pc} Pa vs ṁ·c*/A_t {}", mdot * cs_eq / at);
    // thrust coefficient at the back pressure
    let cf = last(&r, "Nozzle", "thrust coefficient");
    let cf_eq = metric(&r, "Nozzle (shifting equilibrium)", "thrust coefficient (back pressure)");
    let cf_fr = metric(&r, "Nozzle (frozen)", "thrust coefficient (back pressure)");
    assert!(rel(cf, cf_eq) < 3e-2, "C_F transient {cf} vs steady equilibrium {cf_eq}");
    assert!(cf_eq > cf_fr, "equilibrium C_F {cf_eq} should exceed frozen {cf_fr}");
    // started nozzle: supersonic exit, no shock
    assert!(last(&r, "Nozzle", "exit Mach number") > 3.0);
    assert_eq!(last(&r, "Nozzle", "shock position (from throat)"), 0.0);
    // thrust = ṁ·u_e + (p_e − p_b)·A_e
    let (ue, pe, pb) = (last(&r, "Nozzle", "exit velocity"), last(&r, "Nozzle", "exit pressure"), last(&r, "Nozzle", "back pressure"));
    let f = last(&r, "Nozzle", "thrust");
    assert!(rel(f, me * ue + (pe - pb) * 40.0 * at) < 2e-2, "thrust {f} N");
}
