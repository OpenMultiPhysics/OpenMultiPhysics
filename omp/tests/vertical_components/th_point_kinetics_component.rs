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

#[test]
fn th_point_kinetics_fluid_interface_imports_coolant_properties_and_temp() {
    use omp::demos::{B, ch, n, yes};

    // Case A: cfd_domain with Water (20 °C) preset wired to th_point_kinetics.fluid
    let mut b_water = B::new("pk with water fluid domain", "");
    let pk_w = b_water.add(
        TH_POINT_KINETICS,
        "PkWater",
        0.0,
        0.0,
        &[("rho_step_dollars", n(0.0)), ("duration", n(10.0)), ("dt", n(0.1))],
    );
    let dom_w = b_water.add(
        "cfd_domain",
        "WaterDom",
        200.0,
        0.0,
        &[("fluid", ch("Water (20 °C)")), ("thermal", yes()), ("T0", n(293.15))],
    );
    b_water.con(pk_w, "fluid", dom_w, "objects");

    let mut issues = Vec::new();
    validate(&b_water.p, &mut issues);
    assert!(issues.is_empty(), "water fluid-domain validation issues: {issues:?}");

    let r_w = run_standalone(&b_water.p, 0).expect("PK water domain run");
    let cfg_w = ThermosyphonConfig {
        rho0_kg_m3: 998.2,
        cp_j_kg_k: 4182.0,
        beta_th_1_k: 2.07e-4,
        t_sink_k: 293.15,
        ..ThermosyphonConfig::default()
    };
    let m_w_exact = cfg_w.steady_state_flow_kg_s(1.0e6);
    let m_w_got = metric(&r_w, "PkWater", "final natural circulation flow");
    assert!(
        (m_w_got - m_w_exact).abs() / m_w_exact < 1e-10,
        "water preset flow {m_w_got} != analytical {m_w_exact}"
    );
    assert!((metric(&r_w, "PkWater", "coolant density") - 998.2).abs() < 1e-9);
    assert!((metric(&r_w, "PkWater", "coolant thermal expansion") - 2.07e-4).abs() < 1e-12);
    // Equilibrium cold-leg T_c0 = T_sink + P0/UA = 293.15 + 20 = 313.15 K, T_hot = T_c0 + P0/(m*cp)
    let tc_w_exact = 293.15 + 1.0e6 / 5.0e4 + 0.5 * 1.0e6 / (m_w_exact * 4182.0);
    let tc_w_got = metric(&r_w, "PkWater", "final coolant T");
    assert!(
        (tc_w_got - tc_w_exact).abs() < 1e-6,
        "water coolant T {tc_w_got} != exact {tc_w_exact}"
    );

    // Case B: Custom high-expansion hot coolant (rho=740, cp=5200, beta=2.2e-3, T0=550 K)
    let mut b_hot = B::new("pk with custom hot coolant domain", "");
    let pk_h = b_hot.add(
        TH_POINT_KINETICS,
        "PkHot",
        0.0,
        0.0,
        &[("rho_step_dollars", n(0.0)), ("duration", n(10.0)), ("dt", n(0.1))],
    );
    let dom_h = b_hot.add(
        "cfd_domain",
        "HotDom",
        200.0,
        0.0,
        &[
            ("fluid", ch("Custom")),
            ("rho", n(740.0)),
            ("cp", n(5200.0)),
            ("beta", n(2.2e-3)),
            ("thermal", yes()),
            ("T0", n(550.0)),
        ],
    );
    b_hot.con(pk_h, "fluid", dom_h, "objects");

    let mut issues_h = Vec::new();
    validate(&b_hot.p, &mut issues_h);
    assert!(issues_h.is_empty(), "custom hot fluid-domain validation issues: {issues_h:?}");

    let r_h = run_standalone(&b_hot.p, 0).expect("PK custom hot domain run");
    let cfg_h = ThermosyphonConfig {
        rho0_kg_m3: 740.0,
        cp_j_kg_k: 5200.0,
        beta_th_1_k: 2.2e-3,
        t_sink_k: 550.0,
        ..ThermosyphonConfig::default()
    };
    let m_h_exact = cfg_h.steady_state_flow_kg_s(1.0e6);
    let m_h_got = metric(&r_h, "PkHot", "final natural circulation flow");
    assert!(
        (m_h_got - m_h_exact).abs() / m_h_exact < 1e-10,
        "hot coolant flow {m_h_got} != analytical {m_h_exact}"
    );
    assert!(
        m_h_got > 1.5 * m_w_got,
        "higher thermal expansion coolant must drive stronger buoyancy flow ({m_h_got} vs {m_w_got} kg/s)"
    );
    let tc_h_got = metric(&r_h, "PkHot", "final coolant T");
    assert!(tc_h_got > 570.0 && tc_h_got < 590.0, "hot coolant equilibrium T {tc_h_got} K");
}
