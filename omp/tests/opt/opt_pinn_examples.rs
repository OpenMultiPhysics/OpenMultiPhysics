//! Physics validation tests for PINN ODE/PDE solving with Neumann/Robin/IC constraints
//! (`MlpPinn` + `PdeResidual` + `ConservationSpec::NeumannBc`) and end-to-end verification of
//! the four PINN surrogate optimization / Monte Carlo UQ demo models.
//!
//! Analytic references:
//! 1. Underdamped harmonic oscillator IVP:
//!    `u''(t) + 2*zeta*omega_n*u'(t) + omega_n^2*u(t) = 0` on `t in [0, 2.5]`
//!    with `omega_n = 2.0`, `zeta = 0.25`, `u(0) = 1`, `u'(0) = 0`:
//!    `omega_d = omega_n * sqrt(1 - zeta^2) = sqrt(3.75) ~= 1.9364916731`,
//!    `u(t) = exp(-zeta*omega_n*t) * (cos(omega_d*t) + (zeta/sqrt(1-zeta^2))*sin(omega_d*t))`.
//!    Source: Rao, *Mechanical Vibrations*, 6th ed., Sec. 2.6.2 (free vibration with viscous damping).
//! 2. 1D steady heat conduction with uniform generation and mixed Dirichlet/Neumann BCs:
//!    `T''(x) + 2 = 0` on `x in [0, 1]`, `T(0) = 0`, `T'(1) = 0`:
//!    integrating twice gives `T'(x) = 2*(1 - x)` and `T(x) = 2*x - x^2`, with peak `T(1) = 1`.
//!    Source: Incropera et al., *Fundamentals of Heat and Mass Transfer*, Sec. 3.5.1.

use crate::common::*;
use omp::opt::pinn::{Activation, ConservationSpec, MlpPinn, PdeResidual, PinnConfig};
use omp::opt::schema::{EvalStatus, SurrogateKind};
use omp::opt::{run_monte_carlo, run_optimization};

/// Closed-form `pinn_rlc_filter_opt` objective at filter values `(r, l, c)` with the fixed 1 kOhm load:
/// `H = 1 / ((1 + R G - w^2 L C) + j w (R C + L G))` with `G = 1/1000 S` (series R, L feeding the parallel C and load),
/// `J = (|H(1 kHz)| + 3.01 dB)^2 + 0.25 |H(100 Hz)|^2` with `|H|` in dB. Both frequencies are nodes of the 161-point
/// log grid 10 Hz .. 100 kHz, so the demo's `spectrum_at` reads them without interpolation. The nominal design
/// (100 Ohm, 0.1125 H, 225 nF) gives `J = 19.325 dB^2` (and 1.78 dB passband peaking, so it violates the 0.5 dB
/// constraint); a grid search over the design box under both constraints gives a minimum of about 0.005 dB^2.
fn rlc_response_error(r: f64, l: f64, c: f64) -> f64 {
    let g = 1.0e-3;
    let mag_db = |f: f64| {
        let w = 2.0 * std::f64::consts::PI * f;
        let re = 1.0 + r * g - w * w * l * c;
        let im = w * (r * c + l * g);
        -10.0 * (re * re + im * im).log10()
    };
    (mag_db(1000.0) + 3.01).powi(2) + 0.25 * mag_db(100.0).powi(2)
}

/// Nominal `pinn_rlc_filter_opt` design (R = 100 Ohm, L = 0.1125 H, C = 225 nF): `J = 19.325 dB^2`.
const RLC_NOMINAL: (f64, f64, f64) = (100.0, 0.1125, 2.25e-7);

/// Ideal plane-wave expansion-chamber maximum of `TL(300 Hz) = 10 log10(1 + (m - 1/m)^2 sin^2(k L) / 4)`,
/// `m = (d / 0.04)^2`, `c = sqrt(1.4 * 287.05 * 298.15) = 346.15 m/s` (Munjal, *Acoustics of Ducts and Mufflers*,
/// 2nd ed., Sec. 2.3), over `L in [0.12, 0.50] m`, `d in [0.08, 0.16] m` with `pi d^2 L / 4 <= 4.5 L`: the maximum lies
/// on the diameter cap `d = 0.16 m` (m = 16) at `L = 0.2238 m` with `TL = 17.55 dB` (the quarter-wave length
/// `L = 0.2885 m` with `d = 0.141 m` gives 15.91 dB, below the true optimum).
const MUFFLER_TL_OPT_DB: f64 = 17.55;

/// Steady resistor temperature [deg C] of `pinn_heatsink_thermal_opt` at sink area `a`, convection coefficient `h`
/// and pad resistance `r_tim`: 24 V across `R = 4.8 Ohm (1 + 0.004 (T_r - 25 C))`, heat through the pad into the sink,
/// leaving by convection `h a (T - T_a)` and radiation `eps sigma a (T^4 - T_a^4)` (eps 0.85, T_a = 298.15 K).
/// Solved by nested bisection (sink temperature from the heat flow, then the self-consistent heat flow).
fn heatsink_steady_resistor_c(a: f64, h: f64, r_tim: f64) -> f64 {
    let (ta, eps, sigma) = (298.15_f64, 0.85, 5.670374419e-8);
    let q_out = |t: f64| a * (h * (t - ta) + eps * sigma * (t.powi(4) - ta.powi(4)));
    let sink_temp = |q: f64| {
        let (mut lo, mut hi) = (ta, 1500.0);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if q_out(mid) < q {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    let (mut lo, mut hi) = (0.0_f64, 500.0);
    for _ in 0..200 {
        let q = 0.5 * (lo + hi);
        let t_r_c = sink_temp(q) + q * r_tim - 273.15;
        let q_elec = 24.0 * 24.0 / (4.8 * (1.0 + 0.004 * (t_r_c - 25.0)));
        if q < q_elec {
            lo = q;
        } else {
            hi = q;
        }
    }
    let q = 0.5 * (lo + hi);
    sink_temp(q) + q * r_tim - 273.15
}

#[test]
fn mlp_pinn_solves_damped_harmonic_oscillator_ode() {
    let omega_n = 2.0_f64;
    let zeta = 0.25_f64;
    let t_end = 2.5_f64;

    let n_col = 40;
    let collocation: Vec<Vec<f64>> = (0..=n_col).map(|i| vec![t_end * i as f64 / n_col as f64]).collect();
    let bc_x = vec![vec![0.0]];
    let bc_y = vec![1.0];
    let pde = PdeResidual::DampedOscillator { omega_n, zeta };
    let cons = ConservationSpec::NeumannBc { points: vec![vec![0.0]], normals: vec![vec![1.0]], targets: vec![0.0] };
    let cfg = PinnConfig {
        hidden: vec![24, 24],
        activation: Activation::Tanh,
        epochs: 800,
        lr: 5e-3,
        lbfgs_iters: 200,
        lambda_data: 1.0,
        lambda_pde: 10.0,
        lambda_bc: 5.0,
        lambda_cons: 5.0,
        seed: 7,
        residual_scale: None,
    };

    let pinn = MlpPinn::fit(1, &[], &[], &collocation, &bc_x, &bc_y, Some(&pde), Some(&cons), &cfg)
        .expect("MlpPinn fit DampedOscillator");

    // Tolerance justification: 2x24 Tanh PINN trained with AdamW + L-BFGS-B on 41 collocation
    // points and soft IC penalties introduces ~O(1e-3 - 1e-2) approximation residual over 0.8 cycles.
    let pde_rmse = pinn.eval_pde_rmse(&collocation, &pde);
    assert!(pde_rmse < 0.05, "DampedOscillator PDE RMSE = {pde_rmse:.4e}, expected < 0.05");

    let damp_root = (1.0 - zeta * zeta).sqrt();
    let omega_d = omega_n * damp_root;
    let n_eval = 50;
    let mut err_sq = 0.0;
    let mut ref_sq = 0.0;
    for k in 0..=n_eval {
        let t = t_end * k as f64 / n_eval as f64;
        let u_pred = pinn.predict(&[t]);
        let u_exact = (-zeta * omega_n * t).exp() * ((omega_d * t).cos() + (zeta / damp_root) * (omega_d * t).sin());
        err_sq += (u_pred - u_exact).powi(2);
        ref_sq += u_exact.powi(2);
    }
    let rel_l2 = (err_sq / ref_sq).sqrt();
    assert!(rel_l2 < 0.02, "DampedOscillator relative L2 error = {rel_l2:.4e}, expected < 0.02");
}

#[test]
fn mlp_pinn_solves_mixed_dirichlet_neumann_conduction() {
    let n_col = 24;
    let collocation: Vec<Vec<f64>> = (0..=n_col).map(|i| vec![i as f64 / n_col as f64]).collect();
    let bc_x = vec![vec![0.0]];
    let bc_y = vec![0.0];
    let pde = PdeResidual::SteadyHeat1D { q_over_k: 2.0 };
    let cons = ConservationSpec::NeumannBc { points: vec![vec![1.0]], normals: vec![vec![1.0]], targets: vec![0.0] };
    let cfg = PinnConfig {
        hidden: vec![24, 24],
        activation: Activation::Tanh,
        epochs: 800,
        lr: 5e-3,
        lbfgs_iters: 200,
        lambda_data: 1.0,
        lambda_pde: 10.0,
        lambda_bc: 5.0,
        lambda_cons: 5.0,
        seed: 42,
        residual_scale: None,
    };

    let pinn = MlpPinn::fit(1, &[], &[], &collocation, &bc_x, &bc_y, Some(&pde), Some(&cons), &cfg)
        .expect("MlpPinn fit SteadyHeat1D mixed BC");

    // 21-point uniform grid on [0, 1] compared against exact T(x) = 2x - x^2;
    // tolerance < 0.01 reflects soft penalty + 2x24 Tanh PINN approximation error.
    let n_grid = 20;
    let mut sse = 0.0;
    for k in 0..=n_grid {
        let x = k as f64 / n_grid as f64;
        let t_pred = pinn.predict(&[x]);
        let t_exact = 2.0 * x - x * x;
        sse += (t_pred - t_exact).powi(2);
    }
    let l2_err = (sse / (n_grid + 1) as f64).sqrt();
    assert!(l2_err < 0.01, "Mixed BC SteadyHeat1D L2 error = {l2_err:.4e}, expected < 0.01");

    // Adiabatic right boundary slope residual |T'(1)| < 0.02 (soft Neumann penalty tolerance).
    let slope_right = pinn.predict_grad(&[1.0])[0];
    assert!(slope_right.abs() < 0.02, "Mixed BC SteadyHeat1D T'(1) = {slope_right:.4e}, expected |T'(1)| < 0.02");
}

#[test]
fn pinn_demo_models_validate_and_run_cleanly() {
    let opt_ids = ["pinn_heatsink_thermal_opt", "pinn_muffler_acoustic_opt", "pinn_rlc_filter_opt"];
    let mc_id = "pinn_suspension_mc_uq";

    for id in opt_ids.iter().copied().chain(std::iter::once(mc_id)) {
        let proj = demo_id(id);
        let errors: Vec<String> = omp::validate::validate(&proj)
            .into_iter()
            .filter(|issue| issue.error)
            .map(|issue| issue.text(&proj))
            .collect();
        assert!(errors.is_empty(), "{id}: validation errors: {errors:?}");

        let q = omp::demos::layout_flow::quality(&proj);
        assert_eq!(q.overlap, 0, "{id}: layout box overlaps = {}", q.overlap);
        assert_eq!(q.line_box, 0, "{id}: layout lines through boxes = {}", q.line_box);
    }

    let cancel = AtomicBool::new(false);
    // Surrogate-quality failures are collected and asserted at the end, so that one weak output does not hide the
    // checks of the remaining outputs, demos and the Monte Carlo part.
    let mut surrogate_failures: Vec<String> = Vec::new();

    for id in opt_ids {
        let proj = demo_id(id);
        let res =
            run_optimization(&proj, &cancel, None).unwrap_or_else(|e| panic!("{id}: run_optimization failed: {e}"));

        let n_ok = res.candidates.iter().filter(|c| c.status == EvalStatus::Ok).count();
        assert!(n_ok > 0, "{id}: expected > 0 succeeded evaluations, got 0 (total {})", res.candidates.len());

        let n_feasible = res.candidates.iter().filter(|c| c.status == EvalStatus::Ok && c.feasible).count();
        assert!(n_feasible > 0, "{id}: expected > 0 feasible candidates, got 0");

        if id == "pinn_heatsink_thermal_opt" {
            assert!(!res.pareto_indices.is_empty(), "{id}: expected non-empty Pareto front");
            let mut min_area = f64::INFINITY;
            let mut min_temp = f64::INFINITY;
            let mut n_verified = 0usize;
            // No Pareto point may dominate another (minimise area and temperature).
            for &i in &res.pareto_indices {
                for &j in &res.pareto_indices {
                    let (a, b) = (&res.candidates[i].objectives, &res.candidates[j].objectives);
                    assert!(
                        i == j || !(a[0] <= b[0] && a[1] <= b[1] && (a[0] < b[0] || a[1] < b[1])),
                        "{id}: Pareto point {i} {a:?} dominates point {j} {b:?}"
                    );
                }
            }
            for &pi in &res.pareto_indices {
                let c = &res.candidates[pi];
                assert!(c.status == EvalStatus::Ok && c.feasible, "{id}: Pareto candidate {pi} must be feasible");
                let area = c.objectives[0];
                let temp = c.objectives[1];
                // Steady-state temperature at the candidate's own (area, h_conv, r_tim); the 500 s run leaves a residual
                // of at most exp(-500 s / tau) of the sink rise, tau = 270 J/K / G <= 135 s for feasible points
                // (G >= 100 W / 60 K). Measured residual up to 0.40 K (at 74.9 C, the least cooled point), so the
                // bound is 0.8 K; only verified (simulated, not surrogate) points are compared.
                if c.verified && c.params.len() == 3 {
                    assert!(
                        (area - c.params[0]).abs() < 1e-12,
                        "{id}: objective 'Heat sink area' {area} differs from a_hs {}",
                        c.params[0]
                    );
                    let t_ss = heatsink_steady_resistor_c(c.params[0], c.params[1], c.params[2]);
                    measure("heatsink_pareto_temp_vs_steady", temp, t_ss);
                    n_verified += 1;
                    assert!(
                        (temp - t_ss).abs() < 0.8,
                        "{id}: Pareto point {pi} temperature {temp:.2} C vs closed-form steady state {t_ss:.2} C"
                    );
                }
                assert!((0.04..=0.24).contains(&area), "{id}: Pareto area {area} m² out of [0.04, 0.24]");
                assert!((30.0..=85.0).contains(&temp), "{id}: Pareto temp {temp} °C out of [30, 85]");
                min_area = min_area.min(area);
                min_temp = min_temp.min(temp);
            }
            assert!(n_verified > 0, "{id}: no verified Pareto candidate to compare with the steady-state solution");
            assert!(min_area < 0.20, "{id}: minimum feasible Pareto area {min_area} m² >= 0.20");
            assert!(min_temp < 70.0, "{id}: minimum feasible Pareto temp {min_temp} °C >= 70.0");
        } else {
            let bi = res.best_index.unwrap_or_else(|| panic!("{id}: expected best_index.is_some()"));
            let best = &res.candidates[bi];
            assert!(best.status == EvalStatus::Ok && best.feasible, "{id}: best candidate must be feasible");
            if id == "pinn_muffler_acoustic_opt" {
                // Ideal plane-wave optimum under the 4.5 L cap is 17.55 dB (see MUFFLER_TL_OPT_DB)
                let tl = best.objectives[0];
                measure("muffler_best_tl_db", tl, MUFFLER_TL_OPT_DB);
                for (k, v) in best.params.iter().enumerate() {
                    measure(&format!("muffler_best_param{k}"), *v, f64::NAN);
                }
                // Measured +0.23 dB (1.3 %) above the ideal plane-wave value: the demo's duct model adds end corrections
                // the ideal formula omits. Band 0.5 dB (about 2x the deviation).
                assert!(
                    (tl - MUFFLER_TL_OPT_DB).abs() < 0.5,
                    "{id}: best 300 Hz TL = {tl:.2} dB vs ideal plane-wave optimum {MUFFLER_TL_OPT_DB} dB"
                );
                // The optimum sits on the diameter cap at the half-wave-type length L = 0.2238 m (measured 0.2230 m);
                // TL is flat near the maximum, so the length is only located within 3 mm.
                assert!((best.params[1] - 0.16).abs() < 2e-3, "{id}: optimum diameter {} m, expected the 0.16 m cap", best.params[1]);
                assert!((best.params[0] - 0.2238).abs() < 3e-3, "{id}: optimum length {} m vs 0.2238 m", best.params[0]);
            } else if id == "pinn_rlc_filter_opt" {
                // Nominal design error is 19.325 dB^2 (closed form, rlc_response_error); the analytic minimum under both
                // constraints is about 0.005 dB^2. The 28-evaluation search (before the demo's DOE was raised to 40 points) reached 0.371 dB^2 (1.9 % of the nominal
                // error); the bound is 1.0 dB^2, 2.7x that.
                let err = best.objectives[0];
                let nominal = rlc_response_error(RLC_NOMINAL.0, RLC_NOMINAL.1, RLC_NOMINAL.2);
                measure("rlc_best_err_db2", err, 0.0);
                measure("rlc_nominal_err_db2", nominal, 19.325);
                assert!((nominal - 19.325).abs() < 1e-3, "closed-form nominal error {nominal} dB^2 vs 19.325");
                assert!(
                    err.is_finite() && (0.0..1.0).contains(&err),
                    "{id}: best Butterworth error = {err:.3} dB² not below 1.0 dB² (nominal {nominal:.3} dB²)"
                );
                // Every simulated candidate reports the closed-form objective at its own design values.
                let mut n_cmp = 0usize;
                for c in res.candidates.iter().filter(|c| c.status == EvalStatus::Ok && c.verified) {
                    if c.params.len() != 3 || !c.objectives[0].is_finite() {
                        continue;
                    }
                    let exact = rlc_response_error(c.params[0], c.params[1], c.params[2]);
                    measure("rlc_cand_obj_vs_closed_form", c.objectives[0], exact);
                    assert!(
                        (c.objectives[0] - exact).abs() <= 1e-8 + 2e-8 * exact.abs(),
                        "{id}: candidate {} objective {} vs closed form {exact} at {:?}",
                        c.id,
                        c.objectives[0],
                        c.params
                    );
                    n_cmp += 1;
                }
                assert!(n_cmp > 0, "{id}: no simulated candidate to compare with the closed-form response");
            }
        }

        let pinn_diags: Vec<_> = res.surrogate_diag.iter().filter(|d| d.kind == SurrogateKind::MlpPinn).collect();
        assert!(
            !pinn_diags.is_empty(),
            "{id}: expected MlpPinn entries in surrogate_diag, got {:?}",
            res.surrogate_diag
        );
        for d in pinn_diags {
            // Every surrogate output of every demo must reach leave-one-out Q^2 > 0.7 and NRMSE < 0.35; there is no
            // per-output relaxation. An output that cannot be surrogate-fitted with the demo's DOE budget (the
            // squared-dB RLC objective needed more than its original 14 DOE points in 3D; the demo now uses 40) is a
            // defect of the demo setup (more DOE points or no surrogate for that output), not a reason to accept Q^2
            // near or below 0.
            let (q2_min, nrmse_max) = (0.7, 0.35);
            measure(&format!("pinn_q2_loo_{}", d.output_name.replace(' ', "_")), d.q2_loo, 1.0);
            measure(&format!("pinn_nrmse_{}", d.output_name.replace(' ', "_")), d.nrmse, 0.0);
            if !(d.q2_loo.is_finite() && d.q2_loo > q2_min) {
                surrogate_failures.push(format!(
                    "{id}: MlpPinn surrogate '{}' q2_loo = {:.4}, expected > {q2_min}",
                    d.output_name, d.q2_loo
                ));
            }
            if !(d.nrmse.is_finite() && d.nrmse >= 0.0 && d.nrmse < nrmse_max) {
                surrogate_failures.push(format!(
                    "{id}: MlpPinn surrogate '{}' nrmse = {:.4}, expected in [0, {nrmse_max})",
                    d.output_name, d.nrmse
                ));
            }
        }
    }

    let mc_proj = demo_id(mc_id);
    let mc_res =
        run_monte_carlo(&mc_proj, &cancel, None).unwrap_or_else(|e| panic!("{mc_id}: run_monte_carlo failed: {e}"));

    assert_eq!(mc_res.samples_x.len(), 512, "{mc_id}: expected 512 MC samples, got {}", mc_res.samples_x.len());
    assert_eq!(mc_res.output_names.len(), 3, "{mc_id}: expected 3 outputs, got {:?}", mc_res.output_names);
    assert_eq!(mc_res.stats.len(), 3, "{mc_id}: expected 3 KpiStats entries, got {}", mc_res.stats.len());

    let mc_pinn_diags: Vec<_> = mc_res.surrogate_diag.iter().filter(|d| d.kind == SurrogateKind::MlpPinn).collect();
    assert!(
        !mc_pinn_diags.is_empty(),
        "{mc_id}: expected MlpPinn entries in surrogate_diag, got {:?}",
        mc_res.surrogate_diag
    );
    for d in mc_pinn_diags {
        assert!(
            d.q2_loo.is_finite() && d.q2_loo > 0.7,
            "{mc_id}: MlpPinn surrogate '{}' q2_loo = {:.4}, expected > 0.7",
            d.output_name,
            d.q2_loo
        );
        assert!(
            d.nrmse.is_finite() && d.nrmse >= 0.0 && d.nrmse < 0.25,
            "{mc_id}: MlpPinn surrogate '{}' nrmse = {:.4}, expected in [0, 0.25)",
            d.output_name,
            d.nrmse
        );
    }

    for st in &mc_res.stats {
        assert_eq!(st.n, 512, "{mc_id}: KpiStats '{}' n = {}, expected 512", st.name, st.n);
        assert!(
            st.mean.is_finite() && st.std.is_finite() && st.std > 0.0,
            "{mc_id}: KpiStats '{}' invalid moments mean={}, std={}",
            st.name,
            st.mean,
            st.std
        );
        // Physical envelopes around the nominal quarter-car response (a_z ≈ 9.1 m/s², z_s ≈ 0.876 m, travel ≈ 0.108 m)
        match st.name.as_str() {
            "Peak vertical acceleration" => {
                assert!((6.0..=13.0).contains(&st.mean), "{mc_id}: mean peak accel {} m/s² outside [6, 13]", st.mean)
            }
            "Peak sprung height" => assert!(
                (0.84..=0.91).contains(&st.mean),
                "{mc_id}: mean peak sprung height {} m outside [0.84, 0.91]",
                st.mean
            ),
            "Suspension travel" => assert!(
                (0.07..=0.14).contains(&st.mean),
                "{mc_id}: mean suspension travel {} m outside [0.07, 0.14]",
                st.mean
            ),
            _ => {}
        }
        assert!(!st.sensitivities.is_empty(), "{mc_id}: KpiStats '{}' has empty Sobol sensitivities", st.name);
        for s in &st.sensitivities {
            assert!(
                s.sobol_first.is_finite() && s.sobol_total.is_finite(),
                "{mc_id}: KpiStats '{}' var '{}' non-finite Sobol ({}, {})",
                st.name,
                s.var_name,
                s.sobol_first,
                s.sobol_total
            );
            // Saltelli–Jansen finite-sample MC estimation uses two distinct estimators for S1 and ST;
            // on inactive/near-zero sensitivities, finite-sample variance can yield S1 > ST by ~0.01.
            assert!(
                0.0 <= s.sobol_first && s.sobol_first <= s.sobol_total + 0.02 && s.sobol_total <= 1.0,
                "{mc_id}: KpiStats '{}' var '{}' invalid Sobol bounds S1={} ST={}",
                st.name,
                s.var_name,
                s.sobol_first,
                s.sobol_total
            );
        }
        let s1_sum: f64 = st.sensitivities.iter().map(|s| s.sobol_first).sum();
        assert!(
            s1_sum.is_finite() && s1_sum > 0.0 && s1_sum <= 1.5,
            "{mc_id}: KpiStats '{}' sum(sobol_first) = {s1_sum:.4}, expected in (0.0, 1.5]",
            st.name
        );
    }

    assert!(surrogate_failures.is_empty(), "weak surrogates: {surrogate_failures:#?}");
}
