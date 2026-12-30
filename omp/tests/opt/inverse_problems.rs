//! Validation tests for the inverse problem analysis workflow (`omp::opt::inverse`).
//!
//! Validates all four inverse solver families and structural diagnostics against exact closed-form
//! analytical solutions:
//! 1. Standalone 1D steady heat conduction unknown Dirichlet temperature and inward Neumann heat
//!    flux via exact 2-jet inverse PINN (`InverseMethod::Pinn`).
//! 2. 1D transient heat conduction initial-condition profile recovery from interior space-time
//!    sensors via Sobolev-$H^1$-regularized PINO (`InverseMethod::Pino`).
//! 3. 2D finite-element heated wall (`pde_field_2d`) unknown boundary heat flux recovery, 95%
//!    credible interval, `Auto` method selection, and `apply_to_project` round-trip via
//!    regularized MAP Levenberg-Marquardt (`InverseMethod::MapGaussNewton`).
//! 4. Lumped steady thermal network unknown heat source and boundary temperature recovery via
//!    exact Tier-A discrete adjoint (`InverseMethod::Adjoint`).
//! 5. Structural non-identifiability detection (rank deficiency, condition number, and
//!    weakly identifiable parameter flags) on collinear heat sources entering only through their
//!    sum.
//! 6. Nonlinear transient thermal-network initial condition and thermal resistance recovery with
//!    posterior uncertainty via derivative-free ES-MDA (`InverseMethod::EsMda`).
//!
//! References:
//! - M. Raissi, P. Perdikaris, G. E. Karniadakis, *J. Comput. Phys.* 378 (2019) 686-707.
//! - Z. Li, H. Zheng, N. Kovachki, et al., arXiv:2111.03794 (2021) / *ACM-IMS J. Data Sci.* 1(3) (2024).
//! - A. N. Tikhonov, V. Y. Arsenin, *Solutions of Ill-Posed Problems*, Winston & Sons (1977).
//! - J. V. Beck, B. Blackwell, C. R. St. Clair Jr., *Inverse Heat Conduction*, Wiley (1985).
//! - A. Tarantola, *Inverse Problem Theory*, SIAM (2005).
//! - A. A. Emerick, A. C. Reynolds, *Comput. Geosci.* 55 (2013) 3-15.

use crate::common::*;
use omp::model::CaseParam;
use omp::opt::{
    BcKind, BoundarySide, InverseKnownBc, InverseMethod, InversePdeSpec, InverseSensor, InverseSettings, InverseSetup,
    InverseUnknown, RegularizationConfig, SensorTarget, UnknownRole, UnknownTarget, solve_inverse,
};
use std::f64::consts::PI;

fn rel_l2(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a.iter().zip(b).map(|(p, q)| (p - q) * (p - q)).sum();
    let den: f64 = b.iter().map(|q| q * q).sum();
    (num / den.max(1e-30)).sqrt()
}

#[test]
fn pinn_inverse_recovers_unknown_steady_heat_bc_and_flux() {
    // 1D steady heat conduction: k u''(x) + q = 0 on [0, 1], k = 2.0 W/(m*K), q = 8.0 W/m^3.
    // Exact solution: u(x) = 1.0 + 3.0 x - 2.0 x^2
    //   u''(x) = -4.0 => k u'' + q = 2(-4) + 8 = 0
    //   known right BC: u(1) = 2.0 K
    //   unknown left Dirichlet: u(0) = 1.0 K
    //   unknown left inward Neumann flux: q_in(0) = -k u'(0) = -2.0 * 3.0 = -6.0 W/m^2.
    let k_cond = 2.0_f64;
    let q_src = 8.0_f64;
    let u_exact = |x: f64| 1.0 + 3.0 * x - 2.0 * x * x;
    let t_left_true = 1.0_f64;
    let q_left_true = -6.0_f64;

    let sensor_xs = [0.15_f64, 0.30, 0.50, 0.70, 0.85];
    let sensors: Vec<InverseSensor> = sensor_xs
        .iter()
        .enumerate()
        .map(|(idx, &x)| InverseSensor {
            name: format!("T_s{idx}"),
            target: SensorTarget::SpatialPoint { coords: vec![x], channel: 0 },
            times: vec![],
            values: vec![u_exact(x)],
            noise_std: 0.01,
            weight: 1.0,
            unit: "K".into(),
        })
        .collect();

    let setup = InverseSetup {
        sensors,
        unknowns: vec![
            InverseUnknown {
                name: "T_left".into(),
                role: UnknownRole::BoundaryCondition,
                target: UnknownTarget::BoundaryProfile {
                    side: BoundarySide::Left,
                    bc_kind: BcKind::Dirichlet,
                    n_knots: 2,
                    domain: (0.0, 1.0),
                },
                lo: 0.0,
                hi: 5.0,
                initial: None,
                prior_mean: None,
                prior_std: None,
                unit: "K".into(),
            },
            InverseUnknown {
                name: "q_left".into(),
                role: UnknownRole::BoundaryCondition,
                target: UnknownTarget::BoundaryProfile {
                    side: BoundarySide::Left,
                    bc_kind: BcKind::Neumann,
                    n_knots: 2,
                    domain: (0.0, 1.0),
                },
                lo: -15.0,
                hi: 15.0,
                initial: None,
                prior_mean: None,
                prior_std: None,
                unit: "W/m^2".into(),
            },
        ],
        known_bcs: vec![InverseKnownBc {
            side: BoundarySide::Right,
            bc_kind: BcKind::Dirichlet,
            value: u_exact(1.0),
            robin_h: 0.0,
            is_initial: false,
            profile: vec![],
        }],
        pde: Some(InversePdeSpec::SteadyHeat1d { length: 1.0, k: k_cond, q: q_src }),
        regularization: RegularizationConfig {
            lambda_l2: 0.0,
            lambda_h1: 0.0,
            use_prior: false,
            discrepancy_check: true,
        },
        settings: InverseSettings {
            method: InverseMethod::Pinn,
            pinn_hidden: vec![20, 20],
            pinn_epochs: 600,
            pinn_lbfgs_iters: 150,
            pinn_collocation: 25,
            seed: 42,
            ..Default::default()
        },
    };

    let res = solve_inverse(None, &setup, &AtomicBool::new(false), None).expect("PINN inverse steady heat");
    assert!(res.converged, "PINN inverse did not converge");
    assert!(res.chi2_reduced.is_finite(), "chi2_reduced not finite: {}", res.chi2_reduced);
    assert!(!res.disclaimer.is_empty(), "V&V disclaimer must be populated");

    let t_left_est = res.estimates[0].value;
    let q_left_est = res.estimates[1].value;
    let pde_rmse = res.pde_rmse.expect("PINN reports PDE RMSE");
    measure("pinn_inv_t_left", t_left_est, t_left_true);
    measure("pinn_inv_q_left", q_left_est, q_left_true);
    measure("pinn_inv_pde_rmse", pde_rmse, 0.0);

    // 20x20 tanh PINN with exact 2-jet gradients and L-BFGS-B polish: boundary value and flux < 5%.
    assert!(
        rel(t_left_est, t_left_true) < 0.05,
        "PINN left Dirichlet u(0) = {t_left_est:.6} vs exact {t_left_true:.6}"
    );
    assert!(
        rel(q_left_est, q_left_true) < 0.05,
        "PINN left inward flux -k u'(0) = {q_left_est:.6} vs exact {q_left_true:.6}"
    );
    assert!(pde_rmse.is_finite() && pde_rmse < 0.1, "PINN PDE RMSE = {pde_rmse:.4e}");
}

#[test]
fn pino_inverse_recovers_initial_condition_profile() {
    // 1D transient heat conduction: u_t = alpha u_xx on [0, 1] x [0, 0.3], alpha = 0.1,
    // homogeneous Dirichlet BCs u(0, t) = u(1, t) = 0.
    // True initial condition: u0(x) = 1.0 sin(pi x) + 0.35 sin(2 pi x).
    // Exact analytical solution:
    //   u(x, t) = 1.0 exp(-alpha pi^2 t) sin(pi x) + 0.35 exp(-4 alpha pi^2 t) sin(2 pi x).
    let alpha = 0.1_f64;
    let t_end = 0.3_f64;
    let u0_exact = |x: f64| (PI * x).sin() + 0.35 * (2.0 * PI * x).sin();
    let u_exact = |x: f64, t: f64| {
        (-alpha * PI * PI * t).exp() * (PI * x).sin()
            + 0.35 * (-4.0 * alpha * PI * PI * t).exp() * (2.0 * PI * x).sin()
    };

    let sample_times = vec![0.10_f64, 0.20, 0.30];
    let sensor_xs = [0.15_f64, 0.25, 0.40, 0.50, 0.60, 0.75, 0.85];
    let sensors: Vec<InverseSensor> = sensor_xs
        .iter()
        .enumerate()
        .map(|(idx, &x)| InverseSensor {
            name: format!("x_{idx}"),
            target: SensorTarget::SpatialPoint { coords: vec![x], channel: 0 },
            times: sample_times.clone(),
            values: sample_times.iter().map(|&t| u_exact(x, t)).collect(),
            noise_std: 0.01,
            weight: 1.0,
            unit: "K".into(),
        })
        .collect();

    let setup = InverseSetup {
        sensors,
        unknowns: vec![InverseUnknown {
            name: "u0".into(),
            role: UnknownRole::InitialCondition,
            target: UnknownTarget::InitialProfile { n_knots: 20, domain: (0.0, 1.0) },
            lo: -2.0,
            hi: 2.0,
            initial: Some(0.0),
            prior_mean: Some(0.0),
            prior_std: None,
            unit: "K".into(),
        }],
        known_bcs: vec![
            InverseKnownBc {
                side: BoundarySide::Left,
                bc_kind: BcKind::Dirichlet,
                value: 0.0,
                robin_h: 0.0,
                is_initial: false,
                profile: vec![],
            },
            InverseKnownBc {
                side: BoundarySide::Right,
                bc_kind: BcKind::Dirichlet,
                value: 0.0,
                robin_h: 0.0,
                is_initial: false,
                profile: vec![],
            },
        ],
        pde: Some(InversePdeSpec::TransientHeat1d { length: 1.0, t_end, alpha, k: 1.0, source: 0.0 }),
        regularization: RegularizationConfig {
            lambda_l2: 1e-4,
            lambda_h1: 1e-2,
            use_prior: false,
            discrepancy_check: true,
        },
        settings: InverseSettings {
            method: InverseMethod::Pino,
            pino_grid_n: 20,
            pino_modes: 6,
            pino_width: 12,
            pino_epochs: 160,
            pino_tto: true,
            seed: 42,
            ..Default::default()
        },
    };

    let res = solve_inverse(None, &setup, &AtomicBool::new(false), None).expect("PINO inverse transient heat IC");
    assert!(res.converged, "PINO inverse did not converge");
    let est = &res.estimates[0];
    assert_eq!(est.profile_coords.len(), 20);
    assert_eq!(est.profile_values.len(), 20);

    let truth_prof: Vec<f64> = est.profile_coords.iter().map(|&x| u0_exact(x)).collect();
    let prof_rel_l2 = rel_l2(&est.profile_values, &truth_prof);
    let max_sensor_rmse = res.sensor_fits.iter().map(|sf| sf.rmse).fold(0.0_f64, f64::max);
    measure("pino_inv_ic_rel_l2", prof_rel_l2, 0.0);
    measure("pino_inv_ic_max_sensor_rmse", max_sensor_rmse, 0.0);

    // Backward heat conduction is severely ill-posed (mode 2 decays by exp(-4 alpha pi^2 t));
    // on-the-fly 16-sample PINO with Sobolev H1 regularization targets < 15% profile L2 error.
    assert!(prof_rel_l2 < 0.15, "recovered u0(x) relative L2 error {prof_rel_l2:.4e} >= 0.15");
    assert!(max_sensor_rmse < 0.05, "max sensor RMSE {max_sensor_rmse:.4e} >= 0.05");
}

#[test]
fn project_map_lm_recovers_2d_pde_boundary_flux_and_applies() {
    // 2D steady heated wall: Lx = 0.2 m, Ly = 0.1 m, k = 20 W/(m*K), top/bottom insulated,
    // right Robin h = 100 W/(m^2*K), T_inf = 300 K, left Neumann inward flux [q_wall].
    // Exact 1D-invariant analytical solution:
    //   T(x, y) = T_inf + q_wall * (1 / h + (Lx - x) / k).
    // For true q_wall = 4000 W/m^2: T(x) = 380.0 - 200.0 * x.
    let lx = 0.2_f64;
    let ly = 0.1_f64;
    let k_cond = 20.0_f64;
    let h_conv = 100.0_f64;
    let t_inf = 300.0_f64;
    let q_true = 4000.0_f64;
    let q_guess = 1500.0_f64;
    let t_exact = |x: f64| t_inf + q_true * (1.0 / h_conv + (lx - x) / k_cond);

    let mut bld = B::new("heated_wall_inverse", "");
    bld.add(
        "pde_field_2d",
        "Wall",
        200.0,
        100.0,
        &[
            ("shape", ch("Rectangle")),
            ("lx", n(lx)),
            ("ly", n(ly)),
            ("element", ch("P2 (Tri6)")),
            ("h", n(0.05)),
            ("physics", ch("Heat conduction")),
            ("c", Value::Text("20".into())),
            ("a", Value::Text("0".into())),
            ("f", Value::Text("0".into())),
            ("bc_left", ch("Neumann (flux)")),
            ("left_val", Value::Text("[q_wall]".into())),
            ("bc_right", ch("Robin (h, u∞)")),
            ("right_q", Value::Text("100".into())),
            ("right_val", Value::Text("300".into())),
            ("bc_bottom", ch("Zero flux")),
            ("bc_top", ch("Zero flux")),
            ("probe", v3(0.1, 0.05, 0.0)),
        ],
    );
    let mut project = bld.p;
    project.study.kind = StudyKind::Static;
    project.cases.params = vec![CaseParam {
        name: "q_wall".into(),
        unit: "W/m^2".into(),
        description: "unknown left boundary heat flux".into(),
        values: vec![q_guess],
    }];
    assert!(validation_errors(&project).is_empty(), "model check failed: {:?}", validation_errors(&project));

    let sensor_xs = [0.03_f64, 0.07, 0.10, 0.14, 0.17];
    let noise_k = [-0.15_f64, 0.20, -0.10, 0.15, -0.10];
    let sensors: Vec<InverseSensor> = sensor_xs
        .iter()
        .zip(&noise_k)
        .enumerate()
        .map(|(idx, (&x, &eps))| InverseSensor {
            name: format!("TC_{idx}"),
            target: SensorTarget::PdeFieldPoint { comp: "Wall".into(), x, y: 0.05 },
            times: vec![],
            values: vec![t_exact(x) + eps],
            noise_std: 0.5,
            weight: 1.0,
            unit: "K".into(),
        })
        .collect();

    let base_setup = InverseSetup {
        sensors,
        unknowns: vec![InverseUnknown {
            name: "q_wall".into(),
            role: UnknownRole::BoundaryCondition,
            target: UnknownTarget::CaseParam("q_wall".into()),
            lo: 0.0,
            hi: 8000.0,
            initial: Some(q_guess),
            prior_mean: None,
            prior_std: None,
            unit: "W/m^2".into(),
        }],
        known_bcs: vec![],
        pde: None,
        regularization: RegularizationConfig {
            lambda_l2: 1e-4,
            lambda_h1: 0.0,
            use_prior: false,
            discrepancy_check: true,
        },
        settings: InverseSettings { method: InverseMethod::MapGaussNewton, max_evals: 60, seed: 42, ..Default::default() },
    };

    let cancel = AtomicBool::new(false);
    let res = solve_inverse(Some(&project), &base_setup, &cancel, None).expect("MAP LM on 2D heated wall");
    assert!(res.converged, "MAP LM did not converge");
    let est = &res.estimates[0];
    measure("map_lm_pde2d_q_wall", est.value, q_true);
    measure("map_lm_pde2d_q_wall_std", est.std_err, f64::NAN);

    // P2 elements reproduce linear T(x) exactly; small +/-0.2 K sensor noise shifts q by < 0.01% (< 2% bound).
    assert!(rel(est.value, q_true) < 0.02, "recovered q_wall = {:.3} vs exact {q_true:.3}", est.value);
    assert!(
        est.ci95_lo <= q_true && q_true <= est.ci95_hi,
        "95% CI [{:.2}, {:.2}] should contain true q_wall = {q_true:.2}",
        est.ci95_lo,
        est.ci95_hi
    );
    assert!(
        res.identifiability.condition_number.is_finite() && res.identifiability.condition_number < 10.0,
        "1-parameter wall inverse should be well-conditioned, got cond = {:.3e}",
        res.identifiability.condition_number
    );

    // Verify Auto selects MAP Gauss-Newton cleanly for PdeFieldPoint project problems.
    let mut auto_setup = base_setup;
    auto_setup.settings.method = InverseMethod::Auto;
    let res_auto = solve_inverse(Some(&project), &auto_setup, &cancel, None).expect("Auto inverse on 2D heated wall");
    assert!(
        res_auto.method_used.contains("MAP Gauss-Newton"),
        "Auto selected unexpected method: {}",
        res_auto.method_used
    );
    assert!(rel(res_auto.estimates[0].value, q_true) < 0.02);

    // Apply recovered flux back to Project and confirm forward run reproduces the interior probe temperature.
    let applied = res.apply_to_project(&mut project).expect("apply_to_project");
    assert!(!applied.is_empty(), "apply_to_project returned no notes");
    let fwd = run(&project, 0);
    let t_probe = metric(&fwd, "Wall", "T probe");
    let t_probe_exact = t_exact(0.1);
    measure("map_lm_pde2d_after_apply_T_probe", t_probe, t_probe_exact);
    assert!(
        (t_probe - t_probe_exact).abs() < 0.5,
        "post-apply forward T(0.1, 0.05) = {t_probe:.4} K vs exact {t_probe_exact:.4} K"
    );
}

#[test]
fn project_tier_a_adjoint_recovers_thermal_net_bc() {
    // Steady two-resistor thermal network:
    //   Heater (P = q_in) -> Block --[R1 = 0.4 K/W]--> Sink --[R2 = 0.6 K/W]--> Ambient (T = t_amb).
    // Exact steady temperatures:
    //   T_Sink  = t_amb + q_in * R2
    //   T_Block = t_amb + q_in * (R1 + R2)
    // True unknowns: q_in = 75.0 W, t_amb = 300.0 K => T_Sink = 345.0 K, T_Block = 375.0 K.
    let r1 = 0.4_f64;
    let r2 = 0.6_f64;
    let q_true = 75.0_f64;
    let tamb_true = 300.0_f64;
    let t_sink_true = tamb_true + q_true * r2;
    let t_block_true = tamb_true + q_true * (r1 + r2);

    let mut bld = B::new("thermal_adjoint_inverse", "");
    let heater = bld.add("th_heat_source", "Heater", 60.0, 100.0, &[("P", f(FnSpec::Const { v: 20.0 }))]);
    let block = bld.add("th_mass", "Block", 220.0, 100.0, &[("c", n(100.0)), ("T0", n(295.0))]);
    let cond1 = bld.add("th_conduction", "R1", 360.0, 100.0, &[("mode", ch("Thermal resistance")), ("r", n(r1))]);
    let sink = bld.add("th_mass", "Sink", 500.0, 100.0, &[("c", n(200.0)), ("T0", n(295.0))]);
    let cond2 = bld.add("th_conduction", "R2", 640.0, 100.0, &[("mode", ch("Thermal resistance")), ("r", n(r2))]);
    let amb = bld.add("th_temperature", "Ambient", 780.0, 100.0, &[("T", f(FnSpec::Const { v: 280.0 }))]);

    bld.p.comp_mut(heater).unwrap().fn_exprs.insert("P.const.v".into(), "q_in".into());
    bld.p.comp_mut(amb).unwrap().fn_exprs.insert("T.const.v".into(), "t_amb".into());
    bld.con(heater, "node", block, "node");
    bld.con(block, "node", cond1, "a");
    bld.con(cond1, "b", sink, "node");
    bld.con(sink, "node", cond2, "a");
    bld.con(cond2, "b", amb, "node");

    let mut project = bld.p;
    project.study.kind = StudyKind::Static;
    project.cases.params = vec![
        CaseParam { name: "q_in".into(), unit: "W".into(), description: "unknown heater power".into(), values: vec![20.0] },
        CaseParam {
            name: "t_amb".into(),
            unit: "K".into(),
            description: "unknown boundary ambient temperature".into(),
            values: vec![280.0],
        },
    ];
    assert!(validation_errors(&project).is_empty(), "model check failed: {:?}", validation_errors(&project));

    let setup = InverseSetup {
        sensors: vec![
            InverseSensor {
                name: "T_Block".into(),
                target: SensorTarget::Channel { channel: "Block.temperature".into() },
                times: vec![],
                values: vec![t_block_true],
                noise_std: 0.1,
                weight: 1.0,
                unit: "K".into(),
            },
            InverseSensor {
                name: "T_Sink".into(),
                target: SensorTarget::Channel { channel: "Sink.temperature".into() },
                times: vec![],
                values: vec![t_sink_true],
                noise_std: 0.1,
                weight: 1.0,
                unit: "K".into(),
            },
        ],
        unknowns: vec![
            InverseUnknown {
                name: "q_in".into(),
                role: UnknownRole::SourceTerm,
                target: UnknownTarget::CaseParam("q_in".into()),
                lo: 0.0,
                hi: 150.0,
                initial: Some(20.0),
                prior_mean: None,
                prior_std: None,
                unit: "W".into(),
            },
            InverseUnknown {
                name: "t_amb".into(),
                role: UnknownRole::BoundaryCondition,
                target: UnknownTarget::CaseParam("t_amb".into()),
                lo: 250.0,
                hi: 350.0,
                initial: Some(280.0),
                prior_mean: None,
                prior_std: None,
                unit: "K".into(),
            },
        ],
        known_bcs: vec![],
        pde: None,
        regularization: RegularizationConfig {
            lambda_l2: 0.0,
            lambda_h1: 0.0,
            use_prior: false,
            discrepancy_check: true,
        },
        settings: InverseSettings { method: InverseMethod::Adjoint, max_evals: 80, seed: 42, ..Default::default() },
    };

    let res = solve_inverse(Some(&project), &setup, &AtomicBool::new(false), None).expect("Tier-A adjoint inverse");
    assert!(
        res.method_used.starts_with("Adjoint MAP"),
        "expected Tier-A Adjoint MAP path, got '{}' (log: {:?})",
        res.method_used,
        res.log
    );
    assert!(
        res.log.iter().any(|l| l.contains("Tier-A discrete adjoint")),
        "missing Tier-A discrete adjoint confirmation in log: {:?}",
        res.log
    );

    let q_est = res.estimates[0].value;
    let tamb_est = res.estimates[1].value;
    measure("adjoint_thermal_q_in", q_est, q_true);
    measure("adjoint_thermal_t_amb", tamb_est, tamb_true);

    // Exact linear steady thermal network with zero regularization: Tier-A adjoint L-BFGS-B recovers < 1%.
    assert!(rel(q_est, q_true) < 0.01, "adjoint q_in = {q_est:.6} W vs exact {q_true:.6} W");
    assert!(rel(tamb_est, tamb_true) < 0.01, "adjoint t_amb = {tamb_est:.6} K vs exact {tamb_true:.6} K");
}

#[test]
fn svd_identifiability_detects_collinear_unknowns() {
    // Two heat sources p1, p2 feed the same thermal node "Block" through two series resistances:
    //   T_Block = T_amb + (p1 + p2) * (R1 + R2)
    //   T_Mid   = T_amb + (p1 + p2) * R2
    // Both observations depend solely on the sum (p1 + p2), so the 2x2 sensitivity Jacobian has
    // exact rank 1 regardless of having M = 2 >= p = 2 measurements.
    let r1 = 0.4_f64;
    let r2 = 0.6_f64;
    let t_amb = 300.0_f64;
    let sum_true = 80.0_f64;

    let mut bld = B::new("collinear_heaters", "");
    let h1 = bld.add("th_heat_source", "Heater1", 60.0, 60.0, &[("P", f(FnSpec::Const { v: 20.0 }))]);
    let h2 = bld.add("th_heat_source", "Heater2", 60.0, 160.0, &[("P", f(FnSpec::Const { v: 30.0 }))]);
    let block = bld.add("th_mass", "Block", 240.0, 110.0, &[("c", n(100.0)), ("T0", n(t_amb))]);
    let c1 = bld.add("th_conduction", "R1", 380.0, 110.0, &[("mode", ch("Thermal resistance")), ("r", n(r1))]);
    let mid = bld.add("th_mass", "Mid", 520.0, 110.0, &[("c", n(100.0)), ("T0", n(t_amb))]);
    let c2 = bld.add("th_conduction", "R2", 660.0, 110.0, &[("mode", ch("Thermal resistance")), ("r", n(r2))]);
    let amb = bld.add("th_temperature", "Ambient", 800.0, 110.0, &[("T", f(FnSpec::Const { v: t_amb }))]);

    bld.p.comp_mut(h1).unwrap().fn_exprs.insert("P.const.v".into(), "p1".into());
    bld.p.comp_mut(h2).unwrap().fn_exprs.insert("P.const.v".into(), "p2".into());
    bld.con(h1, "node", block, "node");
    bld.con(h2, "node", block, "node");
    bld.con(block, "node", c1, "a");
    bld.con(c1, "b", mid, "node");
    bld.con(mid, "node", c2, "a");
    bld.con(c2, "b", amb, "node");

    let mut project = bld.p;
    project.study.kind = StudyKind::Static;
    project.cases.params = vec![
        CaseParam { name: "p1".into(), unit: "W".into(), description: "heater 1".into(), values: vec![20.0] },
        CaseParam { name: "p2".into(), unit: "W".into(), description: "heater 2".into(), values: vec![30.0] },
    ];

    let setup = InverseSetup {
        sensors: vec![
            InverseSensor {
                name: "T_Block".into(),
                target: SensorTarget::Channel { channel: "Block.temperature".into() },
                times: vec![],
                values: vec![t_amb + sum_true * (r1 + r2)],
                noise_std: 0.1,
                weight: 1.0,
                unit: "K".into(),
            },
            InverseSensor {
                name: "T_Mid".into(),
                target: SensorTarget::Channel { channel: "Mid.temperature".into() },
                times: vec![],
                values: vec![t_amb + sum_true * r2],
                noise_std: 0.1,
                weight: 1.0,
                unit: "K".into(),
            },
        ],
        unknowns: vec![
            InverseUnknown {
                name: "p1".into(),
                role: UnknownRole::SourceTerm,
                target: UnknownTarget::CaseParam("p1".into()),
                lo: 0.0,
                hi: 100.0,
                initial: Some(20.0),
                prior_mean: None,
                prior_std: None,
                unit: "W".into(),
            },
            InverseUnknown {
                name: "p2".into(),
                role: UnknownRole::SourceTerm,
                target: UnknownTarget::CaseParam("p2".into()),
                lo: 0.0,
                hi: 100.0,
                initial: Some(30.0),
                prior_mean: None,
                prior_std: None,
                unit: "W".into(),
            },
        ],
        known_bcs: vec![],
        pde: None,
        regularization: RegularizationConfig {
            lambda_l2: 1e-4,
            lambda_h1: 0.0,
            use_prior: false,
            discrepancy_check: true,
        },
        settings: InverseSettings { method: InverseMethod::MapGaussNewton, max_evals: 80, seed: 42, ..Default::default() },
    };

    let res = solve_inverse(Some(&project), &setup, &AtomicBool::new(false), None).expect("collinear LM inverse");
    let id = &res.identifiability;
    measure("svd_collinear_effective_rank", id.effective_rank as f64, 1.0);
    measure("svd_collinear_cond", id.condition_number, f64::NAN);

    assert!(id.effective_rank < 2, "collinear unknowns should have effective_rank < 2, got {}", id.effective_rank);
    assert!(id.condition_number > 1e4, "collinear condition_number = {:.3e}, expected > 1e4", id.condition_number);
    assert!(!id.weakly_identifiable.is_empty(), "collinear unknowns must be flagged as weakly identifiable");

    // The identifiable physical combination (p1 + p2) is still accurately recovered.
    let recovered_sum = res.estimates[0].value + res.estimates[1].value;
    measure("svd_collinear_recovered_sum", recovered_sum, sum_true);
    assert!(rel(recovered_sum, sum_true) < 0.01, "recovered p1 + p2 = {recovered_sum:.4} W vs exact {sum_true:.4} W");
}

#[test]
fn esmda_recovers_nonlinear_initial_condition_with_uncertainty() {
    // Transient lumped thermal cooling: C dT/dt = -(T - T_amb) / R, T(0) = T_init.
    // Exact analytical response (nonlinear in R and bilinear in (T_init, exp(-t/(R*C)))):
    //   T(t) = T_amb + (T_init - T_amb) * exp(-t / (R * C)).
    // Known: C = 50.0 J/K, T_amb = 300.0 K.
    // Unknowns: initial temperature T_init = 380.0 K (not directly measured; sensors start at t = 4 s)
    //           and thermal resistance R = 0.8 K/W (time constant tau = 40.0 s).
    let c_th = 50.0_f64;
    let t_amb = 300.0_f64;
    let t_init_true = 380.0_f64;
    let r_true = 0.8_f64;
    let t_exact = |t: f64| t_amb + (t_init_true - t_amb) * (-t / (r_true * c_th)).exp();

    let mut bld = B::new("transient_cooling_esmda", "");
    let body = bld.add("th_mass", "Body", 140.0, 100.0, &[("c", n(c_th)), ("T0", Value::Param("t_init".into()))]);
    let leak = bld.add("th_conduction", "Leak", 320.0, 100.0, &[("mode", ch("Thermal resistance")), ("r", Value::Param("r_th".into()))]);
    let amb = bld.add("th_temperature", "Ambient", 500.0, 100.0, &[("T", f(FnSpec::Const { v: t_amb }))]);
    bld.con(body, "node", leak, "a");
    bld.con(leak, "b", amb, "node");

    let mut project = bld.p;
    project.study.kind = StudyKind::Transient;
    project.study.t_end = 80.0;
    project.study.dt = 0.1;
    project.study.out_dt = 1.0;
    project.cases.params = vec![
        CaseParam { name: "t_init".into(), unit: "K".into(), description: "unknown initial temperature".into(), values: vec![360.0] },
        CaseParam { name: "r_th".into(), unit: "K/W".into(), description: "unknown thermal resistance".into(), values: vec![1.1] },
    ];
    assert!(validation_errors(&project).is_empty(), "model check failed: {:?}", validation_errors(&project));

    // Deterministic zero-mean measurement noise (sigma ~ 0.6 K) at 20 instants t in [4, 80] s.
    let times: Vec<f64> = (1..=20).map(|k| 4.0 * k as f64).collect();
    let mut state = 0xA5A5_1357_2468_9ACE_u64;
    let mut raw_noise: Vec<f64> = (0..times.len())
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            (u * 2.0 - 1.0) * 0.9
        })
        .collect();
    let mean_n = raw_noise.iter().sum::<f64>() / raw_noise.len() as f64;
    for v in &mut raw_noise {
        *v -= mean_n;
    }
    let values: Vec<f64> = times.iter().zip(&raw_noise).map(|(&t, &e)| t_exact(t) + e).collect();

    let setup = InverseSetup {
        sensors: vec![InverseSensor {
            name: "T_Body".into(),
            target: SensorTarget::Channel { channel: "Body.temperature".into() },
            times,
            values,
            noise_std: 0.6,
            weight: 1.0,
            unit: "K".into(),
        }],
        unknowns: vec![
            InverseUnknown {
                name: "t_init".into(),
                role: UnknownRole::InitialCondition,
                target: UnknownTarget::CaseParam("t_init".into()),
                lo: 320.0,
                hi: 440.0,
                initial: Some(360.0),
                prior_mean: Some(360.0),
                prior_std: Some(30.0),
                unit: "K".into(),
            },
            InverseUnknown {
                name: "r_th".into(),
                role: UnknownRole::MaterialProperty,
                target: UnknownTarget::CaseParam("r_th".into()),
                lo: 0.3,
                hi: 1.8,
                initial: Some(1.1),
                prior_mean: Some(1.1),
                prior_std: Some(0.4),
                unit: "K/W".into(),
            },
        ],
        known_bcs: vec![],
        pde: None,
        regularization: RegularizationConfig {
            lambda_l2: 0.0,
            lambda_h1: 0.0,
            use_prior: true,
            discrepancy_check: true,
        },
        settings: InverseSettings {
            method: InverseMethod::EsMda,
            esmda_ensemble: 64,
            esmda_steps: 5,
            seed: 42,
            ..Default::default()
        },
    };

    let res = solve_inverse(Some(&project), &setup, &AtomicBool::new(false), None).expect("ES-MDA transient cooling");
    assert!(res.converged, "ES-MDA did not complete cleanly");
    assert!(res.method_used.starts_with("ES-MDA"), "unexpected method label: {}", res.method_used);

    let est_t0 = &res.estimates[0];
    let est_r = &res.estimates[1];
    measure("esmda_t_init", est_t0.value, t_init_true);
    measure("esmda_t_init_std", est_t0.std_err, f64::NAN);
    measure("esmda_r_th", est_r.value, r_true);
    measure("esmda_r_th_std", est_r.std_err, f64::NAN);

    // 64-member 5-step ES-MDA with +/-0.9 K sensor noise and backward-Euler dt/tau = 2.5e-3:
    // T_init within 1.5% (< 5.7 K), R within 5% (< 0.04 K/W).
    assert!(rel(est_t0.value, t_init_true) < 0.015, "ES-MDA T_init = {:.3} K vs exact {t_init_true:.3} K", est_t0.value);
    assert!(rel(est_r.value, r_true) < 0.05, "ES-MDA R = {:.4} K/W vs exact {r_true:.4} K/W", est_r.value);

    for (est, truth) in [(est_t0, t_init_true), (est_r, r_true)] {
        assert!(est.std_err.is_finite() && est.std_err > 0.0, "{}: non-positive/non-finite std_err {}", est.name, est.std_err);
        assert!(
            est.ci95_lo.is_finite() && est.ci95_hi.is_finite() && est.ci95_lo < est.value && est.value < est.ci95_hi,
            "{}: invalid 95% CI [{:.4}, {:.4}] around {:.4}",
            est.name,
            est.ci95_lo,
            est.ci95_hi,
            est.value
        );
        // Posterior spread should remain consistent with truth (within 4 posterior standard deviations).
        assert!(
            (est.value - truth).abs() <= 4.0 * est.std_err,
            "{}: estimate {:.4} deviates from truth {:.4} by more than 4 std_err ({:.4})",
            est.name,
            est.value,
            truth,
            est.std_err
        );
    }
}
