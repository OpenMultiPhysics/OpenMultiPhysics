//! Validation test for `th_point_kinetics` (academic 6-group point kinetics + passive thermosyphon).
//!
//! References: Duderstadt & Hamilton (1976); Keepin et al. (1957); Way & Wigner (1948);
//! Todreas & Kazimi (2011).
//! Verifies zero validation issues, exact equilibrium invariance at rho = 0, exact analytical
//! prompt-jump ratio `beta / (beta - rho)` without feedback, negative Doppler/coolant feedback
//! stabilization, and the steady-state thermosyphon flow rate.
//!
//! Thermosyphon reference (Todreas & Kazimi 2011, natural circulation): at steady state the buoyancy head
//! `g rho beta dT dz` with `dT = Q / (m cp)` balances the quadratic loop friction `K m^2 / (2 rho A^2)`. The test
//! solves that balance by bisection from the loop inputs (`balanced_flow`), independently of the closed form in the
//! model, and pins three hand-computed values (python3, g = 9.80665 m/s^2, Q = 1 MW, dz = 6 m, A = 0.05 m^2, K = 12):
//! m = (2 g rho^2 beta Q dz A^2 / (cp K))^(1/3) = 13.198916 kg/s (rho 990, beta 4e-4, cp 4180),
//! 10.653543 kg/s (rho 998.2, beta 2.07e-4, cp 4182) and 17.842177 kg/s (rho 740, beta 2.2e-3, cp 5200).

use crate::support::{channel, curve, metric, single_comp_project};
use omp::mhd::comps::{PK_MODES, TH_POINT_KINETICS, defs, run_standalone, validate};
use omp::mhd::point_kinetics::{KEEPIN_U235_6GROUP, ThermosyphonConfig, prompt_jump_ratio};
use omp::model::Value;

/// Standard gravity [m/s^2].
const G: f64 = 9.80665;

/// Steady natural-circulation flow [kg/s] from the balance buoyancy = friction, solved by bisection:
/// `g rho beta (q / (m cp)) dz = k m^2 / (2 rho area^2)`. The left side falls and the right side rises with `m`.
fn balanced_flow(rho: f64, beta: f64, cp: f64, q: f64, dz: f64, area: f64, k: f64) -> f64 {
    let net = |m: f64| G * rho * beta * (q / (m * cp)) * dz - k * m * m / (2.0 * rho * area * area);
    let (mut lo, mut hi) = (1e-6, 1e6);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if net(mid) > 0.0 { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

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

    // Steady thermosyphon flow from the independent buoyancy = friction balance and the hand-computed value
    let geo = ThermosyphonConfig::default();
    let m_ss_exact = balanced_flow(990.0, 4.0e-4, 4180.0, 1.0e6, geo.delta_z_m, geo.flow_area_m2, geo.k_loss_total);
    assert!((m_ss_exact - 13.198916).abs() < 1e-5, "balance solver {m_ss_exact} vs hand value 13.198916 kg/s");
    let m_ss_rep = metric(&r_fb, "PkLoop", "analytical steady-state flow");
    assert!((m_ss_rep - m_ss_exact).abs() / m_ss_exact < 1e-12, "m_ss {m_ss_rep} != {m_ss_exact}");
    assert!(t_ch.iter().all(|&t| t > 300.0 && t.is_finite()));
    assert!(m_ch.iter().all(|&m| m > 0.0 && m.is_finite()));

    // 2. Exact zero-reactivity steady state invariance
    let p_eq = single_comp_project(
        &comp_defs,
        TH_POINT_KINETICS,
        "PkZero",
        &[("rho_step_dollars", Value::Num(0.0)), ("duration", Value::Num(10.0)), ("dt", Value::Num(0.1))],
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
        &[("mode", Value::Choice(PK_MODES[1].into())), ("duration", Value::Num(120.0)), ("dt", Value::Num(1.0))],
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
    let geo = ThermosyphonConfig::default();
    let m_w_exact = balanced_flow(998.2, 2.07e-4, 4182.0, 1.0e6, geo.delta_z_m, geo.flow_area_m2, geo.k_loss_total);
    assert!((m_w_exact - 10.653543).abs() < 1e-5, "balance solver {m_w_exact} vs hand value 10.653543 kg/s");
    let m_w_got = metric(&r_w, "PkWater", "final natural circulation flow");
    assert!((m_w_got - m_w_exact).abs() / m_w_exact < 1e-10, "water preset flow {m_w_got} != analytical {m_w_exact}");
    assert!((metric(&r_w, "PkWater", "coolant density") - 998.2).abs() < 1e-9);
    assert!((metric(&r_w, "PkWater", "coolant thermal expansion") - 2.07e-4).abs() < 1e-12);
    // Equilibrium cold-leg T_c0 = T_sink + P0/UA = 293.15 + 20 = 313.15 K, T_hot = T_c0 + P0/(m*cp)
    let tc_w_exact = 293.15 + 1.0e6 / 5.0e4 + 0.5 * 1.0e6 / (m_w_exact * 4182.0);
    let tc_w_got = metric(&r_w, "PkWater", "final coolant T");
    assert!((tc_w_got - tc_w_exact).abs() < 1e-6, "water coolant T {tc_w_got} != exact {tc_w_exact}");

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
    let m_h_exact = balanced_flow(740.0, 2.2e-3, 5200.0, 1.0e6, geo.delta_z_m, geo.flow_area_m2, geo.k_loss_total);
    assert!((m_h_exact - 17.842177).abs() < 1e-5, "balance solver {m_h_exact} vs hand value 17.842177 kg/s");
    let m_h_got = metric(&r_h, "PkHot", "final natural circulation flow");
    assert!((m_h_got - m_h_exact).abs() / m_h_exact < 1e-10, "hot coolant flow {m_h_got} != analytical {m_h_exact}");
    assert!(
        m_h_got > 1.5 * m_w_got,
        "higher thermal expansion coolant must drive stronger buoyancy flow ({m_h_got} vs {m_w_got} kg/s)"
    );
    let tc_h_got = metric(&r_h, "PkHot", "final coolant T");
    // Same equilibrium as the water case: T_sink + P0/UA + half the core rise P0/(m cp) = 550 + 20 + 5.39 K
    let tc_h_exact = 550.0 + 1.0e6 / 5.0e4 + 0.5 * 1.0e6 / (m_h_exact * 5200.0);
    assert!((tc_h_got - tc_h_exact).abs() < 1e-6, "hot coolant equilibrium T {tc_h_got} K vs exact {tc_h_exact} K");
}


// Merged from thermal/mhd_point_kinetics_thermosyphon.rs
mod merged_mhd_point_kinetics_thermosyphon {
    // General-purpose textbook 6-group point-kinetics (prompt-jump $n_1/n_0 = \beta/(\beta-\rho)$ &
    // Inhour asymptotic period $\omega$), Wigner–Way decay heat, and passive natural-circulation
    // thermosyphon steady-state flow balance.

    use omp::mhd::{
        DecayHeatCurve, PointKineticsParams, PointKineticsSolver, ThermosyphonConfig, ThermosyphonLoop, inhour_omega,
        prompt_jump_ratio,
    };

    #[test]
    fn point_kinetics_prompt_jump_inhour_and_thermosyphon_balance() {
        let mut params = PointKineticsParams::default();
        params.lambda_gen_s = 1.0e-4;
        params.alpha_fuel_1_k = 0.0;
        params.alpha_coolant_1_k = 0.0;

        let mut pk = PointKineticsSolver::new(params.clone(), 1.0);
        let beta = pk.beta_total();
        let rho0 = 0.25 * beta;
        let t_ref = params.t_coolant_ref_k;

        // Prompt jump: constant-precursor transient at t = 0.05 s and prompt plateau beta/(beta - rho) at t = 0.08 s
        let dt: f64 = 1.0e-3;
        let mut n_0p05 = 1.0;
        let mut n_0p08 = 1.0;
        let mut n_100 = 1.0;
        let mut n_150 = 1.0;
        let steps = (150.0 / dt).round() as usize;
        for _ in 1..=steps {
            let out = pk.step_ros2(rho0, t_ref, dt);
            if (out.time_s - 0.05).abs() < 0.5 * dt {
                n_0p05 = out.norm_power;
            }
            if (out.time_s - 0.08).abs() < 0.5 * dt {
                n_0p08 = out.norm_power;
            }
            if (out.time_s - 100.0).abs() < 0.5 * dt {
                n_100 = out.norm_power;
            }
            if (out.time_s - 150.0).abs() < 0.5 * dt {
                n_150 = out.norm_power;
            }
        }
        let pj_analytic = prompt_jump_ratio(rho0, beta);
        let tau_p = params.lambda_gen_s / (beta - rho0);
        let pj_transient_0p05 = pj_analytic - (rho0 / (beta - rho0)) * (-0.05 / tau_p).exp();
        assert!(
            (n_0p05 - pj_transient_0p05).abs() / pj_transient_0p05 < 0.005,
            "prompt jump transient n(0.05s)={n_0p05:.6} vs constant-precursor {pj_transient_0p05:.6}"
        );
        assert!(
            (n_0p08 - pj_analytic).abs() / pj_analytic < 0.005,
            "prompt jump plateau n(0.08s)={n_0p08:.6} vs analytic {pj_analytic:.6}"
        );

        let w_num = (n_150 / n_100).ln() / 50.0;
        let w_inhour = inhour_omega(rho0, params.lambda_gen_s, &params.groups);
        assert!((w_num - w_inhour).abs() / w_inhour < 0.005, "asymptotic omega {w_num:.6} /s vs Inhour {w_inhour:.6} /s");

        // Wigner-Way decay heat exact correlation and monotonic decay after shutdown
        let t_op = 1.0e7_f64;
        let dh = DecayHeatCurve::WignerWay { t_operation_s: t_op };
        for t_cool in [1.0_f64, 100.0, 10_000.0] {
            let exact = 0.0622 * (t_cool.powf(-0.2) - (t_cool + t_op).powf(-0.2));
            let got = dh.fraction(t_cool);
            assert!((got - exact).abs() < 1e-12, "Wigner-Way at t={t_cool} s: {got:.12e} vs exact {exact:.12e}");
        }
        assert!(dh.fraction(1.0) > dh.fraction(100.0) && dh.fraction(100.0) > dh.fraction(10_000.0));

        // Passive natural-circulation thermosyphon loop must converge to exact analytical mdot_ss
        let ts_cfg = ThermosyphonConfig::default();
        let q_const = 1.0e6;
        let mdot_ss_exact = ts_cfg.steady_state_flow_kg_s(q_const);
        let mut loop_sim = ThermosyphonLoop::new(ts_cfg, 1.0, 320.0);
        let mut last = loop_sim.step(q_const, 1.0);
        for _ in 0..800 {
            last = loop_sim.step(q_const, 1.0);
        }
        let rel_err = (last.mdot_kg_s - mdot_ss_exact).abs() / mdot_ss_exact;
        assert!(
            rel_err < 0.005,
            "thermosyphon flow {:.4} kg/s vs analytical steady balance {:.4} kg/s (err={rel_err:.4})",
            last.mdot_kg_s,
            mdot_ss_exact
        );
        assert!(
            (last.dp_buoyancy_pa - last.dp_friction_pa).abs() / last.dp_buoyancy_pa < 0.01,
            "buoyancy {} Pa vs friction {} Pa imbalance",
            last.dp_buoyancy_pa,
            last.dp_friction_pa
        );
    }
}


// Merged from thermal/options_thermal.rs
mod merged_point_kinetics_decay_heat {
    use crate::common::*;
    use omp::mhd::comps::{TH_POINT_KINETICS, defs, run_standalone, validate};

    /// Steady natural-circulation flow [kg/s] of the buoyancy-friction balance, by bisection.
    fn balanced_flow(rho: f64, beta: f64, cp: f64, q: f64, dz: f64, area: f64, k: f64) -> f64 {
        let net = |m: f64| 9.80665 * rho * beta * (q / (m * cp)) * dz - k * m * m / (2.0 * rho * area * area);
        let (mut lo, mut hi) = (1e-6, 1e6);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if net(mid) > 0.0 { lo = mid } else { hi = mid }
        }
        0.5 * (lo + hi)
    }

    fn way_wigner(t: f64, t_op: f64) -> f64 {
        0.0622 * (t.powf(-0.2) - (t + t_op).powf(-0.2))
    }

    #[test]
    fn point_kinetics_decay_heat_mode_follows_the_way_wigner_law() {
        let comp_defs = defs();
        let rows = [("th_point_kinetics", "mode", "Decay-heat thermosyphon (shutdown)")];
        for (kind, key, option) in rows {
            assert_eq!(kind, TH_POINT_KINETICS);
            for t_op in [86_400.0, 3_600.0] {
                let p = crate::support::single_comp_project(
                    &comp_defs,
                    kind,
                    "Decay",
                    &[
                        (key, Value::Choice(option.into())),
                        ("t_operation", Value::Num(t_op)),
                        ("duration", Value::Num(120.0)),
                        ("dt", Value::Num(1.0)),
                    ],
                );
                let mut issues = Vec::new();
                validate(&p, &mut issues);
                assert!(issues.is_empty(), "{option}: validation issues {issues:?}");
                let r = run_standalone(&p, 0).expect("decay run");
                let pow = crate::support::channel(&r, "Decay", "normalized power");
                // the first sample is the power at t = 1 s (the earliest the law is evaluated), then t = k dt
                assert!((pow[0] - way_wigner(1.0, t_op)).abs() < 1e-12, "T_op = {t_op}: P(1 s) = {} against {}", pow[0], way_wigner(1.0, t_op));
                for k in [1usize, 5, 30, 120] {
                    let exact = way_wigner(k as f64, t_op);
                    assert!((pow[k] - exact).abs() < 1e-12 * exact.max(1.0), "T_op = {t_op}, t = {k} s: {} against {exact}", pow[k]);
                }
                // initial flow: buoyancy-friction balance at the decay power of 1 s (defaults: rho 990, beta 4e-4, cp 4180,
                // dz 6 m, A 0.05 m2, K 12, P0 1 MW)
                let flow = crate::support::channel(&r, "Decay", "natural circulation flow");
                let exact_flow = balanced_flow(990.0, 4.0e-4, 4180.0, 1.0e6 * way_wigner(1.0, t_op), 6.0, 0.05, 12.0);
                measure(&format!("decay_initial_flow_top{t_op}"), flow[0], exact_flow);
                assert!((flow[0] - exact_flow).abs() < 1e-6 * exact_flow, "T_op = {t_op}: flow {} against {exact_flow} kg/s", flow[0]);
                assert!(pow[120] < pow[1], "decay heat must fall with time");
            }
        }
    }

}
