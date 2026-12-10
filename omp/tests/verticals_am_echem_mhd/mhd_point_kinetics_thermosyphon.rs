//! General-purpose textbook 6-group point-kinetics (prompt-jump $n_1/n_0 = \beta/(\beta-\rho)$ &
//! Inhour asymptotic period $\omega$), Wigner–Way decay heat, and passive natural-circulation
//! thermosyphon steady-state flow balance.

use omp::mhd::{
    DecayHeatCurve, PointKineticsParams, PointKineticsSolver, ThermosyphonConfig, ThermosyphonLoop,
    inhour_omega, prompt_jump_ratio,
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
    assert!(
        (w_num - w_inhour).abs() / w_inhour < 0.005,
        "asymptotic omega {w_num:.6} /s vs Inhour {w_inhour:.6} /s"
    );

    // Wigner-Way decay heat exact correlation and monotonic decay after shutdown
    let t_op = 1.0e7_f64;
    let dh = DecayHeatCurve::WignerWay { t_operation_s: t_op };
    for t_cool in [1.0_f64, 100.0, 10_000.0] {
        let exact = 0.0622 * (t_cool.powf(-0.2) - (t_cool + t_op).powf(-0.2));
        let got = dh.fraction(t_cool);
        assert!(
            (got - exact).abs() < 1e-12,
            "Wigner-Way at t={t_cool} s: {got:.12e} vs exact {exact:.12e}"
        );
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
