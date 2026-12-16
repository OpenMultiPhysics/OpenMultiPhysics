//! Rocket nozzle example (gaseous H2/O2, O/F = 6, ṁ = 5.824 kg/s, throat radius 25 mm, Rao bell ε = 40) at
//! 30 km altitude (p_b = 1197 Pa), checked against independent Sutton & Biblarz (2017) ideal-rocket equations
//! (eqs. 3-25, 3-30, 3-32) evaluated directly in this test and against the steady analysis:
//!
//! * mass conservation: at the end of the run the throat and exit mass flows equal the injected 5.824 kg/s;
//! * independent Sutton & Biblarz ideal-rocket c* and C_F: computed directly from the HP-equilibrated chamber
//!   state (`h2o2.yaml`, `H2:2.646, O2:1`, 300 K, `p_c`), verifying both the solver's reported ideal-rocket
//!   metrics (< 0.5 %), the steady frozen solution (< 1 % / < 2 %), and the transient shifting-equilibrium FV
//!   solution (c* within 4 % and C_F within 6 % of constant-γ ideal rocket, and within 1.5 % / 3 % of steady
//!   shifting equilibrium);
//! * the exit flow is supersonic (no normal shock in the nozzle once started at this back pressure);
//! * thrust matches ṁ·u_e + (p_e − p_b)·A_e.

use crate::common::*;

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .map(|m| m.2)
        .unwrap_or_else(|| panic!("metric {comp} / {name} missing"))
}

/// Independent Sutton & Biblarz (2017, eqs. 3-25, 3-30, 3-32) constant-γ ideal-rocket `(c*, C_F, M_e)`.
fn sutton_biblarz_ideal(gamma: f64, r_gas: f64, t_c: f64, p_c: f64, eps: f64, p_b: f64) -> (f64, f64, f64) {
    let k = (2.0 / (gamma + 1.0)).powf((gamma + 1.0) / (gamma - 1.0));
    let big_gamma = gamma.sqrt() * k.sqrt();
    let cstar = (r_gas * t_c).sqrt() / big_gamma; // eq. 3-32

    // Supersonic exit Mach from isentropic area-Mach relation A_e / A_t = eps
    let (mut lo, mut hi) = (1.0_f64, 30.0_f64);
    for _ in 0..120 {
        let m = 0.5 * (lo + hi);
        let ar = (1.0 / m)
            * ((2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * m * m)).powf((gamma + 1.0) / (2.0 * (gamma - 1.0)));
        if ar < eps {
            lo = m;
        } else {
            hi = m;
        }
    }
    let m_e = 0.5 * (lo + hi);
    let pe_pc = (1.0 + 0.5 * (gamma - 1.0) * m_e * m_e).powf(-gamma / (gamma - 1.0));
    let cf_mom = ((2.0 * gamma * gamma / (gamma - 1.0)) * k * (1.0 - pe_pc.powf((gamma - 1.0) / gamma))).sqrt();
    let cf = cf_mom + (pe_pc - p_b / p_c) * eps; // eq. 3-30
    (cstar, cf, m_e)
}

#[test]
fn rocket_nozzle_altitude_matches_steady_and_ideal_rocket() {
    if !crate::require_cantera() {
        return;
    }
    let p = demo_id("rocket_nozzle");
    let r = run(&p, 1);
    assert!(r.error.is_none(), "run failed: {:?}", r.error);
    let mdot = 5.824;
    let eps = 40.0;
    let pb_ref = 1197.0;
    let (mt, me) = (last(&r, "Nozzle", "mass flow (throat)"), last(&r, "Nozzle", "mass flow (exit)"));
    assert!(rel(mt, mdot) < 1e-2, "throat mass flow {mt} kg/s vs injected {mdot}");
    assert!(rel(me, mdot) < 1e-2, "exit mass flow {me} kg/s vs injected {mdot}");

    let at = std::f64::consts::PI * 0.025f64.powi(2);
    let pc = last(&r, "Nozzle", "chamber pressure");

    // Independent HP-equilibrium chamber state and Sutton & Biblarz ideal-rocket (c*, C_F)
    let mech = omp::gas::thermo::load("h2o2.yaml", "").unwrap();
    let y_in = mech.y_of_x("H2:2.646, O2:1").unwrap();
    let mut chem = omp::gas::chem::Chem::new(mech.clone(), true).unwrap();
    let (t_c_eq, y_c_eq) = chem.equilibrate_hp(300.0, pc, &y_in).unwrap();
    let mix_c = mech.mix(&y_c_eq);
    let gamma_c = mix_c.gamma(t_c_eq);
    let (cstar_sb, cf_sb, mach_e_sb) = sutton_biblarz_ideal(gamma_c, mix_c.r, t_c_eq, pc, eps, pb_ref);
    assert!(cstar_sb > 2250.0 && cstar_sb < 2380.0, "independent ideal c* = {cstar_sb} m/s");
    assert!(cf_sb > 1.82 && cf_sb < 1.94, "independent ideal C_F = {cf_sb}");
    assert!(mach_e_sb > 4.0 && mach_e_sb < 4.5, "independent ideal M_e = {mach_e_sb}");

    // Choked throat: c* of transient FV, steady equilibrium, steady frozen, and solver ideal metric vs independent c*_SB
    let cs = last(&r, "Nozzle", "characteristic velocity c*");
    let cs_eq = metric(&r, "Nozzle (shifting equilibrium)", "characteristic velocity c*");
    let cs_fr = metric(&r, "Nozzle (frozen)", "characteristic velocity c*");
    let cs_id = metric(&r, "Nozzle", "ideal rocket: c*");
    assert!(rel(cs_id, cstar_sb) < 5e-3, "solver ideal c* {cs_id} vs Sutton & Biblarz {cstar_sb} m/s");
    assert!(rel(cs_fr, cstar_sb) < 1e-2, "frozen c* {cs_fr} vs Sutton & Biblarz {cstar_sb} m/s");
    assert!(rel(cs, cs_eq) < 1.5e-2, "c* transient {cs} vs steady equilibrium {cs_eq} m/s");
    assert!(
        cs_eq > cs_fr && cs > cstar_sb && rel(cs, cstar_sb) < 4e-2,
        "c* transient {cs}, eq {cs_eq}, frozen {cs_fr}, Sutton & Biblarz {cstar_sb}"
    );
    // Chamber pressure from choked-flow relation p_c = ṁ·c*/A_t
    assert!(rel(pc, mdot * cs_eq / at) < 2e-2, "chamber pressure {pc} Pa vs ṁ·c*/A_t {}", mdot * cs_eq / at);

    // Thrust coefficient C_F: transient FV, steady equilibrium, steady frozen, and solver ideal metric vs independent C_F,SB
    let cf = last(&r, "Nozzle", "thrust coefficient");
    let cf_eq = metric(&r, "Nozzle (shifting equilibrium)", "thrust coefficient (back pressure)");
    let cf_fr = metric(&r, "Nozzle (frozen)", "thrust coefficient (back pressure)");
    let cf_id = metric(&r, "Nozzle", "ideal rocket: C_F (back pressure)");
    assert!(rel(cf_id, cf_sb) < 5e-3, "solver ideal C_F {cf_id} vs Sutton & Biblarz {cf_sb}");
    assert!(rel(cf_fr, cf_sb) < 2e-2, "frozen C_F {cf_fr} vs Sutton & Biblarz {cf_sb}");
    assert!(rel(cf, cf_eq) < 3e-2, "C_F transient {cf} vs steady equilibrium {cf_eq}");
    assert!(
        cf_eq > cf_fr && cf > 0.99 * cf_sb && rel(cf, cf_sb) < 6e-2,
        "C_F transient {cf}, eq {cf_eq}, frozen {cf_fr}, Sutton & Biblarz {cf_sb}"
    );

    // Started nozzle: supersonic exit, no shock
    assert!(last(&r, "Nozzle", "exit Mach number") > 3.0);
    assert_eq!(last(&r, "Nozzle", "shock position (from throat)"), 0.0);
    // Thrust = ṁ·u_e + (p_e − p_b)·A_e
    let (ue, pe, pb) =
        (last(&r, "Nozzle", "exit velocity"), last(&r, "Nozzle", "exit pressure"), last(&r, "Nozzle", "back pressure"));
    let f = last(&r, "Nozzle", "thrust");
    assert!(rel(f, me * ue + (pe - pb) * eps * at) < 2e-2, "thrust {f} N");
}
