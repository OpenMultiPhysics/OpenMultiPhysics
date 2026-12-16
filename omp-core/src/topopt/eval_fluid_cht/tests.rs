use std::any::Any;
use std::f64::consts::PI;
use std::sync::atomic::AtomicBool;

use crate::geom::implicit::Implicit3D;
use crate::topopt::TopOptPhysics;
use crate::topopt::mma::BetaSchedule;

use super::*;

#[test]
fn stokes_poiseuille_analytical_and_mass_conservation() {
    let l = 2.0;
    let h = 0.5;
    let mu = 0.02;
    let u_mean = 0.1;
    let u_max = 1.5 * u_mean;
    let dp_exact = 12.0 * mu * u_mean * l / (h * h);
    let phi_exact = dp_exact * (u_mean * h);

    let mut prev_phi_err = f64::INFINITY;
    for &(nx, ny) in &[(16usize, 8usize), (32usize, 16usize)] {
        let mut prob = FluidChtProblem::new(nx, ny, l, h);
        prob.depth_m = 1.0;
        prob.rho_fluid_kg_m3 = 1000.0;
        prob.include_convection = true;
        prob.mu_pa_s = mu;
        prob.alpha_min = 0.0;
        for j in 0..ny {
            let yc = (j as f64 + 0.5) / ny as f64;
            prob.west_bc[j] = FlowBoundaryBc::Inlet { u_n: 4.0 * u_max * yc * (1.0 - yc), u_t: 0.0 };
            prob.east_bc[j] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 0 };
        }
        let rho = vec![1.0; prob.n_cells()];
        let mut cache = FluidChtSolverCache::default();
        let ev = eval_fluid_cht(&prob, &rho, false, &mut cache).unwrap();

        let dp_rel = (ev.pressure_drop_pa - dp_exact).abs() / dp_exact;
        let phi_rel = (ev.power_dissipation_w - phi_exact).abs() / phi_exact;
        assert!(
            dp_rel < 1e-9,
            "Poiseuille pressure drop mismatch on {nx}x{ny}: got {}, expected {} (rel={dp_rel:.3e})",
            ev.pressure_drop_pa,
            dp_exact
        );
        assert!(ev.mass_imbalance_rel < 1e-12, "Mass imbalance too large: {:.3e}", ev.mass_imbalance_rel);
        assert!(phi_rel < 0.06, "Phi error too high on {nx}x{ny}: {phi_rel:.3e}");
        if prev_phi_err.is_finite() {
            assert!(
                phi_rel < 0.30 * prev_phi_err,
                "Expected ~4x O(h^2) convergence in dissipation: {prev_phi_err:.3e} -> {phi_rel:.3e}"
            );
        }
        prev_phi_err = phi_rel;
    }
}

#[test]
fn coupled_discrete_adjoint_re_gt_zero_and_cht_vs_centered_fd() {
    let nx = 10;
    let ny = 8;
    let mut prob = FluidChtProblem::new(nx, ny, 0.10, 0.08);
    prob.depth_m = 0.005;
    prob.rho_fluid_kg_m3 = 1000.0;
    prob.mu_pa_s = 1e-3;
    prob.cp_j_kgk = 4180.0;
    prob.include_convection = true;
    prob.t_inlet_ref_k = 300.0;
    prob.alpha_min = 1e-2;
    prob.alpha_max = 1e4;
    prob.q_brinkman = 0.1;
    prob.k_solid_w_mk = 160.0;
    prob.k_fluid_w_mk = 0.6;
    prob.k_law = ThermalConductivityLaw::SimpFluid { p: 2.0 };
    prob.solver_opts.ks_rho = 15.0;
    prob.solver_opts.ks_t_scale_k = 10.0;

    for j in 2..6 {
        let s = (j - 2) as f64 + 0.5;
        let s_norm = s / 4.0;
        prob.west_bc[j] = FlowBoundaryBc::Inlet { u_n: 0.015 * 4.0 * s_norm * (1.0 - s_norm), u_t: 0.0 };
        prob.west_tbc[j] = ThermalBoundaryBc::FixedTemp { temp_k: 300.0 };
    }
    for j in 0..ny {
        if j < 3 {
            prob.east_bc[j] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 0 };
        } else if j >= 5 {
            prob.east_bc[j] = FlowBoundaryBc::Outlet { p_out_pa: 2.0, group: 1 };
        }
    }
    for i in 0..nx {
        prob.north_tbc[i] = ThermalBoundaryBc::Robin { h_w_m2k: 50.0, t_amb_k: 295.0 };
        if (3..=5).contains(&i) {
            prob.south_tbc[i] = ThermalBoundaryBc::HeatFlux { q_in_w_m2: 5000.0 };
        }
    }
    prob.outlet_targets_m3_s = vec![(0, 2.0e-7), (1, 3.0e-7)];
    prob.heated_mask.fill(false);
    for i in 2..8 {
        for j in 2..6 {
            let c = prob.cell_idx(i, j);
            prob.q_base_w_m2[c] = 20_000.0;
            prob.q_solid_w_m3[c] = 1.0e6;
            prob.q_fluid_w_m3[c] = 1.0e5;
            prob.heated_mask[c] = true;
        }
    }

    let mut seed = 42u64;
    let rho: Vec<f64> = (0..prob.n_cells())
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 11) as f64) / ((1u64 << 53) as f64);
            0.15 + 0.70 * u
        })
        .collect();

    let mut cache = FluidChtSolverCache::default();
    let base = eval_fluid_cht_all_sensitivities(&prob, &rho, &mut cache).unwrap();
    assert!(base.flow_residual_norm < 1e-10, "flow residual={:.3e}", base.flow_residual_norm);
    assert!(base.mass_imbalance_rel < 1e-12, "mass imbalance={:.3e}", base.mass_imbalance_rel);
    assert!(base.energy_imbalance_rel < 1e-12, "energy imbalance={:.3e}", base.energy_imbalance_rel);

    let h = 1e-5;
    let probes = [0usize, 5, 13, 24, 33, 45, 52, 67, 75, 79];
    let mut max_err = [0.0_f64; 6];
    for &c in &probes {
        let mut rp = rho.clone();
        let mut rm = rho.clone();
        rp[c] += h;
        rm[c] -= h;
        let ep = eval_fluid_cht(&prob, &rp, false, &mut cache).unwrap();
        let em = eval_fluid_cht(&prob, &rm, false, &mut cache).unwrap();

        let pairs = [
            (ep.power_dissipation_w, em.power_dissipation_w, base.d_phi_drho[c]),
            (ep.pressure_drop_pa, em.pressure_drop_pa, base.d_dp_drho[c]),
            (ep.ks_peak_temp_k, em.ks_peak_temp_k, base.d_tks_drho[c]),
            (ep.mean_heated_temp_k, em.mean_heated_temp_k, base.d_tmean_drho[c]),
            (ep.thermal_compliance_wk, em.thermal_compliance_wk, base.d_thermal_compliance_drho[c]),
            (ep.outlet_uniformity, em.outlet_uniformity, base.d_unif_drho[c]),
        ];
        for (k, &(vp, vm, adj)) in pairs.iter().enumerate() {
            let fd = (vp - vm) / (2.0 * h);
            let rel = (fd - adj).abs() / fd.abs().max(adj.abs()).max(1e-12);
            max_err[k] = max_err[k].max(rel);
        }
    }
    let labels = ["Phi", "dP", "T_KS", "T_mean", "C_T", "J_unif"];
    for (k, &err) in max_err.iter().enumerate() {
        assert!(err < 1e-6, "Coupled adjoint FD check failed for {}: rel err = {err:.3e}", labels[k]);
    }
}

#[test]
fn pipe_bend_and_diffuser_topopt_convergence() {
    let mut pipe = FluidChtProblem::pipe_bend_2d(16, 16, 0.28);
    pipe.topopt_cfg.max_iter = 40;
    pipe.topopt_cfg.q_brinkman_stages = vec![(0, 0.01), (20, 0.1)];
    let res_pipe = solve_fluid_cht_topopt(&pipe).unwrap();

    let mut pipe_qfin = pipe.clone();
    pipe_qfin.q_brinkman = 0.1;
    let mut cache = FluidChtSolverCache::default();
    let unif_pipe = eval_fluid_cht(&pipe_qfin, &vec![0.28; pipe.n_cells()], false, &mut cache).unwrap();

    assert!(
        res_pipe.final_vol_frac <= pipe.vol_frac_max + 1e-3,
        "pipe volume fraction violated: {}",
        res_pipe.final_vol_frac
    );
    assert!(
        res_pipe.eval.power_dissipation_w < 0.25 * unif_pipe.power_dissipation_w,
        "pipe bend dissipation did not drop enough: opt={} vs unif@q=0.1={}",
        res_pipe.eval.power_dissipation_w,
        unif_pipe.power_dissipation_w
    );
    assert!(res_pipe.eval.mass_imbalance_rel < 1e-12);

    let mut diff = FluidChtProblem::diffuser_2d(16, 16, 0.50);
    diff.topopt_cfg.max_iter = 35;
    diff.topopt_cfg.q_brinkman_stages = vec![(0, 0.01), (18, 0.1)];
    let res_diff = solve_fluid_cht_topopt(&diff).unwrap();
    let mut diff_qfin = diff.clone();
    diff_qfin.q_brinkman = 0.1;
    let unif_diff = eval_fluid_cht(&diff_qfin, &vec![0.50; diff.n_cells()], false, &mut cache).unwrap();
    assert!(res_diff.final_vol_frac <= diff.vol_frac_max + 1e-3);
    assert!(
        res_diff.eval.power_dissipation_w < 0.50 * unif_diff.power_dissipation_w,
        "diffuser dissipation did not drop enough: opt={} vs unif={}",
        res_diff.eval.power_dissipation_w,
        unif_diff.power_dissipation_w
    );
}

#[test]
fn cold_plate_cht_topopt_reduces_dp_and_tks() {
    let mut prob = FluidChtProblem::cold_plate_cht_2d(16, 10, 0.45);
    prob.topopt_cfg.max_iter = 35;
    prob.topopt_cfg.beta_schedule =
        BetaSchedule { beta_init: 1.0, beta_max: 4.0, factor: 2.0, step_iters: 15, start_iter: 10 };
    prob.topopt_cfg.q_brinkman_stages = vec![(0, 0.02), (18, 0.1)];
    let res = solve_fluid_cht_topopt(&prob).unwrap();

    let obj_start = res.objective_history[0];
    let obj_end = res.eval.objective_value;
    assert!(res.final_vol_frac <= prob.vol_frac_max + 1e-3);
    assert!(obj_end < 0.85 * obj_start, "cold plate Pareto objective did not improve enough: {obj_start} -> {obj_end}");
    assert!(res.eval.mass_imbalance_rel < 1e-12);
    assert!(res.eval.energy_imbalance_rel < 1e-12);
}

#[test]
fn cold_plate_cht_short_run_re20_reduces_smoothly() {
    let mut prob = FluidChtProblem::cold_plate_cht_2d(20, 12, 0.45);
    prob.include_convection = true;
    let mu = (prob.rho_fluid_kg_m3 * 0.02 * 0.024 / 20.0).clamp(1e-5, 1.0);
    let scale = (mu / prob.mu_pa_s).clamp(0.05, 50.0);
    prob.mu_pa_s = mu;
    prob.alpha_max = (prob.alpha_max * scale).clamp(1e4, 1e8);
    prob.objective = FluidChtObjective::WeightedPareto {
        w_dp: 0.5,
        w_tks: 0.5,
        dp_ref_pa: 0.0,
        dt_ref_k: 0.0,
        t_ref_k: prob.t_inlet_ref_k,
        w_phi: 0.0,
        phi_ref_w: 1.0,
        w_unif: 0.0,
        unif_ref: 1.0,
    };
    prob.topopt_cfg = FluidChtTopOptConfig {
        max_iter: 25,
        use_heaviside: true,
        beta_schedule: BetaSchedule { beta_init: 1.0, beta_max: 8.0, factor: 2.0, step_iters: 8, start_iter: 8 },
        q_brinkman_stages: vec![(0, 0.01), (12, 0.1)],
        ..FluidChtTopOptConfig::default()
    };
    let res = solve_fluid_cht_topopt(&prob).unwrap();
    let obj_start = res.objective_history[0];
    let obj_end = res.eval.objective_value;
    assert!(res.final_vol_frac <= prob.vol_frac_max + 1e-3);
    assert!(
        obj_end <= 0.70 * obj_start,
        "cold plate 25-iter Re=20 Pareto objective did not reduce >=30%: {obj_start} -> {obj_end}"
    );
    assert!(res.eval.mass_imbalance_rel < 1e-12);
    assert!(res.eval.energy_imbalance_rel < 1e-12);
}

#[test]
fn implicit_channel_cht_physics_topopt_trait_and_grads() {
    let cancel = AtomicBool::new(false);

    // Mode A: Dual-branch capsule manifold
    let phys_a = ImplicitChannelChtPhysics::cold_plate_capsules(14, 10, 0.50, 1).unwrap();
    let theta_a = phys_a.baseline().unwrap();
    let mut state_a: Box<dyn Any + Send> = Box::new(());
    let s0 = phys_a.eval_stage(0, &theta_a, true, &mut state_a, &cancel).unwrap();
    assert!(s0.is_feasible(), "baseline Mode A should pass Stage 0: {:?}", s0.constraints);
    let s1 = phys_a.eval_stage(1, &theta_a, true, &mut state_a, &cancel).unwrap();
    assert!(s1.snapshot.is_some());
    let g_dp = s1.objective_grads.get("pressure_drop_pa").unwrap();
    let g_tk = s1.objective_grads.get("peak_temp_k").unwrap();

    let h = 1e-6;
    for k in 0..theta_a.len() {
        let mut tp = theta_a.clone();
        let mut tm = theta_a.clone();
        tp[k] += h;
        tm[k] -= h;
        let mut sp_box: Box<dyn Any + Send> = Box::new(());
        let mut sm_box: Box<dyn Any + Send> = Box::new(());
        let ep = phys_a.eval_stage(1, &tp, false, &mut sp_box, &cancel).unwrap();
        let em = phys_a.eval_stage(1, &tm, false, &mut sm_box, &cancel).unwrap();
        let fd_dp = (ep.objectives["pressure_drop_pa"] - em.objectives["pressure_drop_pa"]) / (2.0 * h);
        let fd_tk = (ep.objectives["peak_temp_k"] - em.objectives["peak_temp_k"]) / (2.0 * h);
        let rel_dp = (fd_dp - g_dp[k]).abs() / fd_dp.abs().max(g_dp[k].abs()).max(1e-12);
        let rel_tk = (fd_tk - g_tk[k]).abs() / fd_tk.abs().max(g_tk[k].abs()).max(1e-12);
        assert!(rel_dp < 1e-5, "Mode A theta[{k}] dP FD mismatch: {rel_dp:.3e}");
        assert!(rel_tk < 1e-5, "Mode A theta[{k}] T_KS FD mismatch: {rel_tk:.3e}");
    }

    // Mode B: B-spline level-set channel
    let phys_b = ImplicitChannelChtPhysics::cold_plate_bspline(12, 8, 0.55, 4, 4).unwrap();
    let theta_b = phys_b.baseline().unwrap();
    let mut state_b: Box<dyn Any + Send> = Box::new(());
    let b0 = phys_b.eval_stage(0, &theta_b, true, &mut state_b, &cancel).unwrap();
    assert!(b0.is_feasible(), "baseline Mode B should pass Stage 0: {:?}", b0.constraints);
    let b1 = phys_b.eval_stage(1, &theta_b, true, &mut state_b, &cancel).unwrap();
    let gb_dp = b1.objective_grads.get("pressure_drop_pa").unwrap();
    let gb_tk = b1.objective_grads.get("peak_temp_k").unwrap();
    for k in [5usize, 6usize, 9usize, 10usize] {
        let mut tp = theta_b.clone();
        let mut tm = theta_b.clone();
        tp[k] += h;
        tm[k] -= h;
        let mut sp_box: Box<dyn Any + Send> = Box::new(());
        let mut sm_box: Box<dyn Any + Send> = Box::new(());
        let ep = phys_b.eval_stage(1, &tp, false, &mut sp_box, &cancel).unwrap();
        let em = phys_b.eval_stage(1, &tm, false, &mut sm_box, &cancel).unwrap();
        let fd_dp = (ep.objectives["pressure_drop_pa"] - em.objectives["pressure_drop_pa"]) / (2.0 * h);
        let fd_tk = (ep.objectives["peak_temp_k"] - em.objectives["peak_temp_k"]) / (2.0 * h);
        let rel_dp = (fd_dp - gb_dp[k]).abs() / fd_dp.abs().max(gb_dp[k].abs()).max(1e-12);
        let rel_tk = (fd_tk - gb_tk[k]).abs() / fd_tk.abs().max(gb_tk[k].abs()).max(1e-12);
        assert!(rel_dp < 1e-5, "Mode B theta[{k}] dP FD mismatch: {rel_dp:.3e}");
        assert!(rel_tk < 1e-5, "Mode B theta[{k}] T_KS FD mismatch: {rel_tk:.3e}");
    }
}

#[test]
fn tiny_velocity_low_delta_t_isothermal_and_pareto_adjoint_accuracy() {
    // 1. Tiny velocity: ensure Newton residual scaling does not stop at zero initial guess.
    let mut p_tiny = FluidChtProblem::new(8, 6, 0.08, 0.06);
    p_tiny.include_convection = true;
    p_tiny.alpha_min = 0.0;
    let u_max = 1.0e-13_f64;
    for j in 0..p_tiny.ny {
        let s = (j as f64 + 0.5) / p_tiny.ny as f64;
        p_tiny.west_bc[j] = FlowBoundaryBc::Inlet { u_n: 4.0 * u_max * s * (1.0 - s), u_t: 0.0 };
        p_tiny.east_bc[j] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 0 };
    }
    let mut cache = FluidChtSolverCache::default();
    let ev_tiny = eval_fluid_cht(&p_tiny, &vec![1.0; p_tiny.n_cells()], true, &mut cache).unwrap();
    let dp_exact = 8.0 * p_tiny.mu_pa_s * u_max * p_tiny.lx_m / (p_tiny.ly_m * p_tiny.ly_m);
    let dp_rel = (ev_tiny.pressure_drop_pa - dp_exact).abs() / dp_exact;
    assert!(dp_rel < 0.05, "tiny-velocity Poiseuille dP={:.3e} vs exact={:.3e}", ev_tiny.pressure_drop_pa, dp_exact);
    assert!(ev_tiny.t_cell.iter().all(|&t| t == p_tiny.t_inlet_ref_k));
    assert_eq!(ev_tiny.energy_imbalance_rel, 0.0);

    // 2. Low-Delta-T coupled CHT + combined WeightedPareto adjoint vs centered FD.
    let mut p_low = FluidChtProblem::cold_plate_cht_2d(8, 6, 0.50);
    for q in &mut p_low.q_base_w_m2 {
        *q *= 1.0e-3; // Delta T ~ 1e-3 K at T_ref = 300 K (O(rho cp T_shift) >> dT)
    }
    p_low.objective = FluidChtObjective::WeightedPareto {
        w_dp: 0.4,
        w_tks: 0.5,
        dp_ref_pa: 1.0,
        dt_ref_k: 1.0e-3,
        t_ref_k: p_low.t_inlet_ref_k,
        w_phi: 0.1,
        phi_ref_w: 1.0e-6,
        w_unif: 0.0,
        unif_ref: 1.0,
    };
    let mut rho = vec![0.45; p_low.n_cells()];
    rho[10] = 0.65;
    rho[21] = 0.30;
    cache.clear();
    let base = eval_fluid_cht(&p_low, &rho, true, &mut cache).unwrap();
    let h = 1.0e-4_f64;
    for &c in &[9usize, 15, 22, 31] {
        let mut rp = rho.clone();
        let mut rm = rho.clone();
        rp[c] += h;
        rm[c] -= h;
        let ep = eval_fluid_cht(&p_low, &rp, false, &mut cache).unwrap();
        let em = eval_fluid_cht(&p_low, &rm, false, &mut cache).unwrap();
        let fd = (ep.objective_value - em.objective_value) / (2.0 * h);
        let adj = base.d_objective_drho[c];
        let rel = (fd - adj).abs() / fd.abs().max(adj.abs()).max(1e-15);
        assert!(rel < 1e-5, "low-dT WeightedPareto cell {c}: adj={adj:.6e}, fd={fd:.6e}, rel={rel:.2e}");
    }
}

#[test]
fn stokes_3d_duct_poiseuille_and_gmres_simple_vs_lu() {
    let (nx, ny, nz) = (6usize, 6usize, 6usize);
    let (lx, ly, lz) = (1.2, 0.4, 0.4);
    let mu = 0.05;
    let u_mean = 0.1;
    // Exact Fourier series hydraulic conductance for square duct a x b
    let (a, b) = (ly, lz);
    let mut s_sum = 0.0;
    for k in 0..12 {
        let n = (2 * k + 1) as f64;
        s_sum += (0.5 * n * PI * a / b).tanh() / n.powi(5);
    }
    let q_exact = u_mean * a * b;
    let dp_exact = (12.0 * mu * lx * q_exact) / (a * b.powi(3) * (1.0 - (192.0 * b / (PI.powi(5) * a)) * s_sum));

    let mut p_lu = FluidChtProblem3D::new(nx, ny, nz, lx, ly, lz);
    p_lu.include_convection = false;
    p_lu.rho_fluid_kg_m3 = 0.0;
    p_lu.mu_pa_s = mu;
    p_lu.alpha_min = 0.0;
    p_lu.solver_backend = FluidChtSolverBackend3D::SparseLu;
    for j in 0..ny {
        let sy = (j as f64 + 0.5) / ny as f64;
        for k in 0..nz {
            let sz = (k as f64 + 0.5) / nz as f64;
            p_lu.west_bc[j * nz + k] = FlowBoundaryBc::Inlet {
                u_n: (9.0 / 4.0) * u_mean * 4.0 * sy * (1.0 - sy) * 4.0 * sz * (1.0 - sz),
                u_t: 0.0,
            };
            p_lu.east_bc[j * nz + k] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 0 };
        }
    }
    let mut p_gmres = p_lu.clone();
    p_gmres.solver_backend = FluidChtSolverBackend3D::GmresSimple;

    let rho_ones = vec![1.0; p_lu.n_cells()];
    let mut c_lu = FluidChtSolverCache3D::default();
    let mut c_gm = FluidChtSolverCache3D::default();
    let ev_lu = eval_fluid_cht_3d(&p_lu, &rho_ones, true, &mut c_lu).unwrap();
    let ev_gm = eval_fluid_cht_3d(&p_gmres, &rho_ones, true, &mut c_gm).unwrap();

    assert!(ev_lu.mass_imbalance_rel < 1e-12);
    assert!(ev_gm.mass_imbalance_rel < 1e-8);
    assert!((ev_lu.pressure_drop_pa - dp_exact).abs() / dp_exact < 0.08);
    assert!((ev_lu.pressure_drop_pa - ev_gm.pressure_drop_pa).abs() / ev_lu.pressure_drop_pa < 1e-7);
    assert!((ev_lu.power_dissipation_w - ev_gm.power_dissipation_w).abs() / ev_lu.power_dissipation_w < 1e-7);
    for (a, b) in ev_lu.d_objective_drho.iter().zip(&ev_gm.d_objective_drho) {
        assert!((a - b).abs() / b.abs().max(1e-12) < 1e-6);
    }
}

#[test]
fn cht_3d_flow_thermal_coupled_adjoint_vs_centered_fd() {
    let mut prob = FluidChtProblem3D::cold_plate_cht_3d(5, 4, 4, 0.50);
    prob.outlet_targets_m3_s = vec![(0, 1e-5)];
    // Add second outlet branch on North side to exercise multi-outlet uniformity adjoint
    for k in 0..prob.nz {
        prob.north_bc[3 * prob.nz + k] = FlowBoundaryBc::Outlet { p_out_pa: 0.0, group: 1 };
    }
    prob.outlet_targets_m3_s.push((1, 5e-6));
    prob.top_tbc = vec![ThermalBoundaryBc::Robin { h_w_m2k: 150.0, t_amb_k: 298.0 }; prob.nx * prob.ny];

    let nc = prob.n_cells();
    let rho: Vec<f64> = (0..nc).map(|c| 0.25 + 0.65 * ((c * 13 % 19) as f64 / 18.0)).collect();
    let mut cache = FluidChtSolverCache3D::default();
    let base = eval_fluid_cht_all_sensitivities_3d(&prob, &rho, &mut cache).unwrap();
    assert!(base.mass_imbalance_rel < 1e-10);
    assert!(base.energy_imbalance_rel < 1e-10);

    let h = 1.0e-5;
    for c in [prob.cell_idx(1, 1, 1), prob.cell_idx(2, 2, 0), prob.cell_idx(3, 2, 2)] {
        let mut rp = rho.clone();
        let mut rm = rho.clone();
        rp[c] += h;
        rm[c] -= h;
        let ep = eval_fluid_cht_3d(&prob, &rp, false, &mut cache).unwrap();
        let em = eval_fluid_cht_3d(&prob, &rm, false, &mut cache).unwrap();
        for (name, adj, vp, vm) in [
            ("phi", base.d_phi_drho[c], ep.power_dissipation_w, em.power_dissipation_w),
            ("dp", base.d_dp_drho[c], ep.pressure_drop_pa, em.pressure_drop_pa),
            ("tmean", base.d_tmean_drho[c], ep.mean_heated_temp_k, em.mean_heated_temp_k),
            ("tks", base.d_tks_drho[c], ep.ks_peak_temp_k, em.ks_peak_temp_k),
            ("tc", base.d_thermal_compliance_drho[c], ep.thermal_compliance_wk, em.thermal_compliance_wk),
            ("unif", base.d_unif_drho[c], ep.outlet_uniformity, em.outlet_uniformity),
        ] {
            let fd = (vp - vm) / (2.0 * h);
            let rel = (adj - fd).abs() / fd.abs().max(adj.abs()).max(1e-12);
            assert!(rel < 2e-4, "3D {name} FD mismatch at cell {c}: adj={adj:.6e}, fd={fd:.6e}, rel={rel:.2e}");
        }
    }

    // Verify GmresSimple coupled adjoint agrees with SparseLu
    let mut p_gm = prob.clone();
    p_gm.solver_backend = FluidChtSolverBackend3D::GmresSimple;
    let mut c_gm = FluidChtSolverCache3D::default();
    let gres = eval_fluid_cht_all_sensitivities_3d(&p_gm, &rho, &mut c_gm).unwrap();
    for (a, b) in base.d_tks_drho.iter().zip(&gres.d_tks_drho) {
        assert!((a - b).abs() / b.abs().max(1e-10) < 1e-4);
    }
}

#[test]
fn topopt_3d_pipe_bend_and_cold_plate_helmholtz() {
    let mut p_bend = FluidChtProblem3D::pipe_bend_3d(6, 6, 4, 0.35);
    p_bend.topopt_cfg.max_iter = 14;
    p_bend.filter_kind = FluidChtFilter3D::Cone;
    let res_bend = solve_fluid_cht_topopt_3d(&p_bend).unwrap();
    assert!(res_bend.eval.power_dissipation_w < res_bend.objective_history[0]);
    assert!(res_bend.final_vol_frac <= p_bend.vol_frac_max + 0.02);
    assert!(res_bend.eval.mass_imbalance_rel < 1e-10);

    let mut p_cp = FluidChtProblem3D::cold_plate_cht_3d(6, 5, 4, 0.45);
    p_cp.topopt_cfg.max_iter = 12;
    p_cp.topopt_cfg.use_heaviside = false;
    p_cp.filter_kind = FluidChtFilter3D::Helmholtz;
    let res_cp = solve_fluid_cht_topopt_3d(&p_cp).unwrap();
    assert!(res_cp.eval.energy_imbalance_rel < 1e-9);
    assert!(res_cp.final_vol_frac <= p_cp.vol_frac_max + 0.02);

    let vf = res_cp.to_volume_fields(&p_cp);
    assert_eq!(vf.density.len(), p_cp.n_cells());
    assert!(vf.extra_fields.contains_key("temperature"));
    assert!(vf.extra_fields.contains_key("velocity_mag"));
    assert!(matches!(res_cp.to_density_implicit_3d(&p_cp, 0.5), Implicit3D::DensityGrid3D { .. }));
}
