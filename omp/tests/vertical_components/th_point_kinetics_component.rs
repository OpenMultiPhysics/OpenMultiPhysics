//! Validation test for `th_point_kinetics` (academic 6-group point kinetics + passive thermosyphon).
//!
//! References: Duderstadt & Hamilton (1976); Keepin et al. (1957); Way & Wigner (1948);
//! Todreas & Kazimi (2011).
//! Verifies zero validation issues, exact equilibrium invariance at rho = 0, exact analytical
//! prompt-jump ratio `beta / (beta - rho)` without feedback, negative Doppler/coolant feedback
//! stabilization, and exact analytical steady-state thermosyphon flow rate.

use crate::support::{channel, curve, metric, single_comp_project};
use omp::mhd::comps::{PK_MODES, TH_POINT_KINETICS, defs, run_standalone, validate};
use omp::mhd::point_kinetics::{KEEPIN_U235_6GROUP, ThermosyphonConfig, prompt_jump_ratio};
use omp::model::Value;

#[test]
fn th_point_kinetics_prompt_jump_feedback_and_thermosyphon() {
    let comp_defs = defs();

    // 1. Default reactivity step (+0.25$) with negative Doppler + coolant feedback
    let p_fb = single_comp_project(&comp_defs, TH_POINT_KINETICS, "PkLoop", &[]);
    let mut issues = Vec::new();
    validate(&p_fb, &mut issues);
    assert!(issues.is_empty(), "expected 0 validation issues, got {issues:?}");

    let r_fb = run_standalone(&p_fb, 0).expect("PK feedback run");
    let n_ch = channel(&r_fb, "PkLoop", "normalized power");
    let t_ch = channel(&r_fb, "PkLoop", "coolant T");
    let m_ch = channel(&r_fb, "PkLoop", "natural circulation flow");
    assert_eq!(n_ch.len(), 601);
    assert_eq!(curve(&r_fb, "PkLoop", "normalized power").y.len(), 601);
    assert_eq!(curve(&r_fb, "PkLoop", "coolant T").y.len(), 601);
    assert_eq!(curve(&r_fb, "PkLoop", "natural circulation flow").y.len(), 601);

    // Exact analytical steady-state thermosyphon flow formula check
    let m_ss_exact = ThermosyphonConfig::default().steady_state_flow_kg_s(1.0e6);
    let m_ss_rep = metric(&r_fb, "PkLoop", "analytical steady-state flow");
    assert!((m_ss_rep - m_ss_exact).abs() / m_ss_exact < 1e-12, "m_ss {m_ss_rep} != {m_ss_exact}");
    assert!(t_ch.iter().all(|&t| t > 300.0 && t.is_finite()));
    assert!(m_ch.iter().all(|&m| m > 0.0 && m.is_finite()));

    // 2. Exact zero-reactivity steady state invariance
    let p_eq = single_comp_project(
        &comp_defs,
        TH_POINT_KINETICS,
        "PkZero",
        &[
            ("rho_step_dollars", Value::Num(0.0)),
            ("duration", Value::Num(10.0)),
            ("dt", Value::Num(0.1)),
        ],
    );
    let r_eq = run_standalone(&p_eq, 0).expect("PK steady run");
    let n_eq = metric(&r_eq, "PkZero", "final normalized power");
    let m_eq = metric(&r_eq, "PkZero", "final natural circulation flow");
    assert!((n_eq - 1.0).abs() < 1e-10, "zero-reactivity steady power drifted: {n_eq}");
    assert!((m_eq - m_ss_exact).abs() / m_ss_exact < 1e-10, "steady flow drifted: {m_eq} vs {m_ss_exact}");

    // 3. Zero-feedback +0.25$ prompt jump vs analytical beta / (beta - rho) = 4/3
    let p_nofb = single_comp_project(
        &comp_defs,
        TH_POINT_KINETICS,
        "PkNoFb",
        &[
            ("rho_step_dollars", Value::Num(0.25)),
            ("alpha_fuel", Value::Num(0.0)),
            ("alpha_coolant", Value::Num(0.0)),
            ("duration", Value::Num(0.5)),
            ("dt", Value::Num(0.01)),
        ],
    );
    let r_nofb = run_standalone(&p_nofb, 0).expect("PK no-feedback run");
    let beta_tot: f64 = KEEPIN_U235_6GROUP.iter().map(|g| g.beta).sum();
    let pj_exact = prompt_jump_ratio(0.25 * beta_tot, beta_tot);
    assert!((metric(&r_nofb, "PkNoFb", "prompt jump ratio") - pj_exact).abs() < 1e-12);
    // At t = 0.05 s (5 steps, well after prompt time Lambda/(beta-rho) ~ 0.01 s, before delayed growth)
    let n_after_jump = channel(&r_nofb, "PkNoFb", "normalized power")[5];
    assert!(
        (n_after_jump - pj_exact).abs() / pj_exact < 0.03,
        "prompt-jump n(0.05s) = {n_after_jump:.4} vs analytical {pj_exact:.4}"
    );

    // 4. Negative feedback turns over power compared to zero-feedback growth
    let n_fb_end = metric(&r_fb, "PkLoop", "final normalized power");
    let n_fb_peak = metric(&r_fb, "PkLoop", "peak normalized power");
    assert!(n_fb_peak > 1.25, "expected prompt jump > 1.25, got {n_fb_peak}");
    assert!(n_fb_end < n_fb_peak, "negative feedback must turn over power: peak {n_fb_peak} -> final {n_fb_end}");

    // 5. Passive decay-heat thermosyphon shutdown mode
    let p_dec = single_comp_project(
        &comp_defs,
        TH_POINT_KINETICS,
        "DecayLoop",
        &[
            ("mode", Value::Choice(PK_MODES[1].into())),
            ("duration", Value::Num(120.0)),
            ("dt", Value::Num(1.0)),
        ],
    );
    let mut issues_d = Vec::new();
    validate(&p_dec, &mut issues_d);
    assert!(issues_d.is_empty(), "decay mode validation issues: {issues_d:?}");
    let r_dec = run_standalone(&p_dec, 0).expect("decay thermosyphon run");
    let dec_flows = channel(&r_dec, "DecayLoop", "natural circulation flow");
    let dec_pow = channel(&r_dec, "DecayLoop", "normalized power");
    assert!(dec_flows.iter().all(|&m| m > 0.5), "passive circulation must remain active");
    assert!(dec_pow.last().unwrap() < dec_pow.first().unwrap(), "Way-Wigner decay heat must decrease with time");
}
