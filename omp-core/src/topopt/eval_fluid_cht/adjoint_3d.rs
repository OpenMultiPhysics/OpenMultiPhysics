//! 3D coupled discrete adjoint evaluation and Mode C continuum MMA topology optimization driver.

use std::collections::BTreeMap;

use crate::fe::{ElemShape, Mesh};
use crate::topopt::mma::{
    ConeFilter, DensityFilter, HeavisideProjection, MmaConfig, MmaSolver, UnstructuredHelmholtzFilter,
};

use super::adjoint_2d::{EvalGradMode, expand_q_brinkman_stages};
use super::flow_2d::objective_depends_on_temp;
use super::flow_3d::{
    EnergyAssembly3D, FluidChtEval3D, FluidChtFilter3D, FluidChtProblem3D, FluidChtResult3D, FluidChtSolverCache3D,
    MacLayout3D, bc_tangential_vel_3d, eval_alpha_and_faces_3d, is_problem_isothermal_3d, solve_primal_energy_3d,
    solve_primal_flow_3d,
};
use super::types::{FlowBoundaryBc, FluidChtObjective, FluidChtTopOptConfig, ThermalBoundaryBc, smooth_abs_and_deriv};

/// Evaluates 3D MAC Darcy–Brinkman flow and conjugate heat transfer at physical fluid density
/// `rho_phys` (`1` = fluid, `0` = solid), optionally computing exact coupled discrete adjoints.
pub fn eval_fluid_cht_3d(
    prob: &FluidChtProblem3D,
    rho_phys: &[f64],
    need_grads: bool,
    cache: &mut FluidChtSolverCache3D,
) -> Result<FluidChtEval3D, String> {
    let mode = if need_grads { EvalGradMode::ObjectiveOnly } else { EvalGradMode::None };
    eval_fluid_cht_3d_inner(prob, rho_phys, mode, cache)
}

/// Evaluates all individual 3D sensitivities (`Phi`, `dP`, `T_mean`, `T_KS`, `C_T`, `J_unif`)
/// in a single primal + factorized solve.
pub fn eval_fluid_cht_all_sensitivities_3d(
    prob: &FluidChtProblem3D,
    rho_phys: &[f64],
    cache: &mut FluidChtSolverCache3D,
) -> Result<FluidChtEval3D, String> {
    eval_fluid_cht_3d_inner(prob, rho_phys, EvalGradMode::AllSensitivities, cache)
}

fn eval_fluid_cht_3d_inner(
    prob: &FluidChtProblem3D,
    rho_phys: &[f64],
    mode: EvalGradMode,
    cache: &mut FluidChtSolverCache3D,
) -> Result<FluidChtEval3D, String> {
    prob.validate()?;
    let nc = prob.n_cells();
    if rho_phys.len() != nc {
        return Err(format!("rho_phys len {} != n_cells {nc}", rho_phys.len()));
    }

    let lay = MacLayout3D::new(prob.nx, prob.ny, prob.nz);
    let dims = lay.dims();
    let h = [prob.dx(), prob.dy(), prob.dz()];
    let inv_h = [1.0 / h[0], 1.0 / h[1], 1.0 / h[2]];
    let area = [h[1] * h[2], h[0] * h[2], h[0] * h[1]];
    let vcell = h[0] * h[1] * h[2];
    let need_grads = mode != EvalGradMode::None;
    let need_energy = matches!(mode, EvalGradMode::AllSensitivities | EvalGradMode::DpAndTks)
        || objective_depends_on_temp(prob.objective)
        || !is_problem_isothermal_3d(prob);

    let (_alpha_c, dalpha_c, a_faces) = eval_alpha_and_faces_3d(prob, &lay, rho_phys);
    let (w, fac_flow_opt, newton_iters, flow_residual_norm) =
        solve_primal_flow_3d(prob, &lay, &a_faces, need_grads, cache)?;
    let solver_backend_used =
        fac_flow_opt.as_ref().map(|f| f.backend_label().to_string()).unwrap_or_else(|| "lu/gmres".into());

    let energy = if need_energy {
        solve_primal_energy_3d(prob, &lay, &w, rho_phys, need_grads, cache)?
    } else {
        EnergyAssembly3D {
            t_cell: vec![prob.t_inlet_ref_k; nc],
            theta_t: vec![0.0; nc],
            k_cell: vec![prob.k_solid_w_mk; nc],
            dk_cell: vec![0.0; nc],
            fac_kt: None,
            energy_imbalance_rel: 0.0,
        }
    };

    // Interpolate cell-centered velocities
    let mut u_cell = vec![0.0; nc];
    let mut v_cell = vec![0.0; nc];
    let mut w_cell = vec![0.0; nc];
    for i in 0..lay.nx {
        for j in 0..lay.ny {
            for k in 0..lay.nz {
                let c = lay.cid(i, j, k);
                u_cell[c] = 0.5 * (w[lay.uid(i, j, k)] + w[lay.uid(i + 1, j, k)]);
                v_cell[c] = 0.5 * (w[lay.vid(i, j, k)] + w[lay.vid(i, j + 1, k)]);
                w_cell[c] = 0.5 * (w[lay.wid(i, j, k)] + w[lay.wid(i, j, k + 1)]);
            }
        }
    }

    // ---- Objective 1: 3D Viscous + Darcy-Brinkman Power Dissipation Phi [W] ----
    let mut phi_brink = 0.0;
    let mut dphi_dw = vec![0.0; lay.nw];
    let mut dphi_drho_direct = vec![0.0; nc];
    for axis in 0..3 {
        let perp = MacLayout3D::perp_axes(axis);
        let na = dims[axis];
        let off = lay.vel_offset(axis);
        for ia in 0..=na {
            let v_ctrl = if ia == 0 || ia == na { 0.5 * vcell } else { vcell };
            for i1 in 0..dims[perp[0]] {
                for i2 in 0..dims[perp[1]] {
                    let mut pf = [0usize; 3];
                    pf[axis] = ia;
                    pf[perp[0]] = i1;
                    pf[perp[1]] = i2;
                    let idx = lay.vel_idx(axis, pf);
                    let vel = w[idx];
                    let af = a_faces[axis][idx - off];
                    phi_brink += af * v_ctrl * vel * vel;
                    dphi_dw[idx] += 2.0 * af * v_ctrl * vel;
                    let u2v = vel * vel * v_ctrl;
                    if ia == 0 {
                        let mut pc = pf;
                        pc[axis] = 0;
                        let c = lay.cid(pc[0], pc[1], pc[2]);
                        dphi_drho_direct[c] += dalpha_c[c] * u2v;
                    } else if ia == na {
                        let mut pc = pf;
                        pc[axis] = na - 1;
                        let c = lay.cid(pc[0], pc[1], pc[2]);
                        dphi_drho_direct[c] += dalpha_c[c] * u2v;
                    } else {
                        let mut pc0 = pf;
                        pc0[axis] = ia - 1;
                        let mut pc1 = pf;
                        pc1[axis] = ia;
                        let c0 = lay.cid(pc0[0], pc0[1], pc0[2]);
                        let c1 = lay.cid(pc1[0], pc1[1], pc1[2]);
                        dphi_drho_direct[c0] += 0.5 * dalpha_c[c0] * u2v;
                        dphi_drho_direct[c1] += 0.5 * dalpha_c[c1] * u2v;
                    }
                }
            }
        }
    }

    let mut phi_visc = 0.0;
    let mu = prob.mu_pa_s;
    let use_quad = prob.solver_opts.use_quadratic_wall;
    // Normal strain-rate terms
    for i in 0..lay.nx {
        for j in 0..lay.ny {
            for k in 0..lay.nz {
                let pairs = [
                    (lay.uid(i + 1, j, k), lay.uid(i, j, k), inv_h[0]),
                    (lay.vid(i, j + 1, k), lay.vid(i, j, k), inv_h[1]),
                    (lay.wid(i, j, k + 1), lay.wid(i, j, k), inv_h[2]),
                ];
                for &(hi_idx, lo_idx, ih) in &pairs {
                    let g = (w[hi_idx] - w[lo_idx]) * ih;
                    phi_visc += 2.0 * mu * vcell * g * g;
                    let dg = 4.0 * mu * vcell * g * ih;
                    dphi_dw[hi_idx] += dg;
                    dphi_dw[lo_idx] -= dg;
                }
            }
        }
    }
    // Edge-centered shear strain-rate pairs (a, b) = (0,1), (0,2), (1,2)
    let mut shear_terms: Vec<(usize, f64)> = Vec::with_capacity(6);
    for (ax_a, ax_b) in [(0usize, 1usize), (0, 2), (1, 2)] {
        let ax_c = 3 - ax_a - ax_b;
        let na = dims[ax_a];
        let nb = dims[ax_b];
        let nc_ax = dims[ax_c];
        for ia in 0..=na {
            let wa = if ia == 0 || ia == na { 0.5 } else { 1.0 };
            for ib in 0..=nb {
                let wb = if ib == 0 || ib == nb { 0.5 } else { 1.0 };
                let vol_e = wa * wb * vcell;
                for ic in 0..nc_ax {
                    shear_terms.clear();
                    let mut const_g = 0.0;
                    let mut pos = [0usize; 3];
                    pos[ax_a] = ia;
                    pos[ax_b] = ib;
                    pos[ax_c] = ic;

                    // Derivative d(vel_a)/d(x_b) + d(vel_b)/d(x_a)
                    for &(vel_ax, deriv_ax, i_v, i_d, n_v, n_d) in
                        &[(ax_a, ax_b, ia, ib, na, nb), (ax_b, ax_a, ib, ia, nb, na)]
                    {
                        if i_d > 0 && i_d < n_d {
                            let p_hi = pos;
                            let mut p_lo = pos;
                            p_lo[deriv_ax] = i_d - 1;
                            shear_terms.push((lay.vel_idx(vel_ax, p_hi), inv_h[deriv_ax]));
                            shear_terms.push((lay.vel_idx(vel_ax, p_lo), -inv_h[deriv_ax]));
                        } else {
                            let is_max = i_d == n_d;
                            let sign = if is_max { -1.0 } else { 1.0 };
                            let v_base = if is_max { n_d - 1 } else { 0 };
                            let v_nbr = if is_max { n_d.saturating_sub(2) } else { 1 };
                            let (c_lo, c_hi, count) = if i_v == 0 {
                                (0usize, 0usize, 1usize)
                            } else if i_v == n_v {
                                (n_v - 1, n_v - 1, 1usize)
                            } else {
                                (i_v - 1, i_v, 2usize)
                            };
                            let frac = 1.0 / count as f64;
                            for slot in 0..count {
                                let cv = if slot == 0 { c_lo } else { c_hi };
                                let mut pc = [0usize; 3];
                                pc[vel_ax] = cv;
                                pc[deriv_ax] = if is_max { n_d - 1 } else { 0 };
                                pc[ax_c] = ic;
                                let bc = prob.bc_at_cell(deriv_ax, is_max, pc);
                                match bc {
                                    FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                                        let uw = bc_tangential_vel_3d(bc, deriv_ax, vel_ax);
                                        let mut p0 = pos;
                                        p0[deriv_ax] = v_base;
                                        if use_quad && n_d >= 2 {
                                            let mut p1 = pos;
                                            p1[deriv_ax] = v_nbr;
                                            shear_terms
                                                .push((lay.vel_idx(vel_ax, p0), sign * frac * 3.0 * inv_h[deriv_ax]));
                                            shear_terms.push((
                                                lay.vel_idx(vel_ax, p1),
                                                -sign * frac * (1.0 / 3.0) * inv_h[deriv_ax],
                                            ));
                                            const_g += -sign * frac * (8.0 / 3.0) * uw * inv_h[deriv_ax];
                                        } else {
                                            shear_terms
                                                .push((lay.vel_idx(vel_ax, p0), sign * frac * 2.0 * inv_h[deriv_ax]));
                                            const_g += -sign * frac * 2.0 * uw * inv_h[deriv_ax];
                                        }
                                    }
                                    FlowBoundaryBc::Outlet { .. } | FlowBoundaryBc::Symmetry => {}
                                }
                            }
                        }
                    }

                    let mut gval = const_g;
                    for &(idx, c) in &shear_terms {
                        gval += c * w[idx];
                    }
                    phi_visc += mu * vol_e * gval * gval;
                    let dg = 2.0 * mu * vol_e * gval;
                    for &(idx, c) in &shear_terms {
                        dphi_dw[idx] += dg * c;
                    }
                }
            }
        }
    }
    let power_dissipation_w = phi_brink + phi_visc;

    // ---- Objective 2: Flux-Weighted Pressure Drop \Delta P [Pa] + Mass Flows ----
    let mut ddp_dw = vec![0.0; lay.nw];
    let mut in_entries: Vec<(usize, Option<usize>, f64)> = Vec::new();
    let mut in_weight_sum = 0.0_f64;
    let mut mass_in_m3_s = 0.0_f64;
    let mut out_p_num = 0.0_f64;
    let mut out_a_den = 0.0_f64;
    let mut mass_out_m3_s = 0.0_f64;
    let mut outlet_flows_m3_s: BTreeMap<usize, f64> = BTreeMap::new();
    let mut outlet_dw_map: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();

    for axis in 0..3 {
        let perp = MacLayout3D::perp_axes(axis);
        for is_max in [false, true] {
            let f_coord = if is_max { dims[axis] } else { 0 };
            let c0 = if is_max { dims[axis] - 1 } else { 0 };
            let c1 = if dims[axis] >= 2 { Some(if is_max { dims[axis] - 2 } else { 1 }) } else { None };
            let sgn_in = if is_max { -1.0 } else { 1.0 };
            let sgn_out = if is_max { 1.0 } else { -1.0 };
            for i1 in 0..dims[perp[0]] {
                for i2 in 0..dims[perp[1]] {
                    let mut pf = [0usize; 3];
                    pf[axis] = f_coord;
                    pf[perp[0]] = i1;
                    pf[perp[1]] = i2;
                    let f_idx = lay.vel_idx(axis, pf);
                    let mut p0_pos = pf;
                    p0_pos[axis] = c0;
                    let p0_idx = lay.pid(p0_pos[0], p0_pos[1], p0_pos[2]);
                    let p1_opt = c1.map(|cc| {
                        let mut p1_pos = pf;
                        p1_pos[axis] = cc;
                        lay.pid(p1_pos[0], p1_pos[1], p1_pos[2])
                    });
                    match prob.bc_at(axis, is_max, i1, i2) {
                        FlowBoundaryBc::Inlet { u_n, .. } => {
                            let qf = u_n.abs() * area[axis];
                            mass_in_m3_s += sgn_in * w[f_idx] * area[axis];
                            in_entries.push((p0_idx, p1_opt, qf));
                            in_weight_sum += qf;
                        }
                        FlowBoundaryBc::Outlet { p_out_pa, group } => {
                            let qf = sgn_out * w[f_idx] * area[axis];
                            mass_out_m3_s += qf;
                            out_p_num += p_out_pa * area[axis];
                            out_a_den += area[axis];
                            *outlet_flows_m3_s.entry(group).or_insert(0.0) += qf;
                            outlet_dw_map.entry(group).or_default().push((f_idx, sgn_out * area[axis]));
                        }
                        FlowBoundaryBc::Wall | FlowBoundaryBc::Symmetry => {}
                    }
                }
            }
        }
    }
    let mut p_in = 0.0;
    if in_weight_sum > 0.0 {
        for &(p0, p1_opt, qf) in &in_entries {
            let wt = qf / in_weight_sum;
            if let Some(p1) = p1_opt {
                p_in += wt * (1.5 * w[p0] - 0.5 * w[p1]);
                ddp_dw[p0] += 1.5 * wt;
                ddp_dw[p1] -= 0.5 * wt;
            } else {
                p_in += wt * w[p0];
                ddp_dw[p0] += wt;
            }
        }
    }
    let p_out = if out_a_den > 0.0 { out_p_num / out_a_den } else { 0.0 };
    let pressure_drop_pa = p_in - p_out;
    let mass_imbalance_rel =
        (mass_in_m3_s - mass_out_m3_s).abs() / mass_in_m3_s.abs().max(mass_out_m3_s.abs()).max(1e-30);

    // ---- Objectives 3..5: Mean T, KS Peak T, Thermal Compliance ----
    let heated_indices: Vec<usize> = {
        let mut hv: Vec<usize> = prob.heated_mask.iter().enumerate().filter_map(|(c, &f)| f.then_some(c)).collect();
        if hv.is_empty() {
            hv = (0..nc).collect();
        }
        hv
    };
    let inv_nh = 1.0 / heated_indices.len() as f64;
    let mut sum_t = 0.0;
    let mut max_heated_temp_k = f64::NEG_INFINITY;
    let mut dtmean_dt = vec![0.0; nc];
    for &c in &heated_indices {
        let tc = energy.t_cell[c];
        sum_t += tc;
        max_heated_temp_k = max_heated_temp_k.max(tc);
        dtmean_dt[c] = inv_nh;
    }
    let mean_heated_temp_k = sum_t * inv_nh;

    let ks_rho = prob.solver_opts.ks_rho.max(1e-6);
    let t_scale = prob.solver_opts.ks_t_scale_k.abs().max(1e-6);
    let m_hat = max_heated_temp_k / t_scale;
    let mut dtks_dt = vec![0.0; nc];
    let mut s_exp = 0.0;
    for &c in &heated_indices {
        let e = (ks_rho * (energy.t_cell[c] / t_scale - m_hat)).exp();
        dtks_dt[c] = e;
        s_exp += e;
    }
    let ks_peak_temp_k = t_scale * (m_hat + s_exp.ln() / ks_rho);
    if s_exp > 0.0 {
        for &c in &heated_indices {
            dtks_dt[c] /= s_exp;
        }
    }

    let mut thermal_compliance_wk = 0.0;
    let mut dcomp_dt = vec![0.0; nc];
    let mut dcomp_drho_direct = vec![0.0; nc];
    for c in 0..nc {
        let qv = prob.q_solid_w_m3[c] + (prob.q_fluid_w_m3[c] - prob.q_solid_w_m3[c]) * rho_phys[c];
        let qc = qv * vcell;
        thermal_compliance_wk += qc * energy.theta_t[c];
        dcomp_dt[c] = qc;
        dcomp_drho_direct[c] = (prob.q_fluid_w_m3[c] - prob.q_solid_w_m3[c]) * vcell * energy.theta_t[c];
    }

    let mut outlet_uniformity = 0.0;
    let mut dunif_dw = vec![0.0; lay.nw];
    for &(grp, q_tgt) in &prob.outlet_targets_m3_s {
        let q_act = outlet_flows_m3_s.get(&grp).copied().unwrap_or(0.0);
        let diff = q_act - q_tgt;
        outlet_uniformity += diff * diff;
        if let Some(entries) = outlet_dw_map.get(&grp) {
            for &(idx, coeff) in entries {
                dunif_dw[idx] += 2.0 * diff * coeff;
            }
        }
    }

    let objective_value = match prob.objective {
        FluidChtObjective::PowerDissipation => power_dissipation_w,
        FluidChtObjective::PressureDrop => pressure_drop_pa,
        FluidChtObjective::MeanHeatedTemp => mean_heated_temp_k,
        FluidChtObjective::KsPeakTemp => ks_peak_temp_k,
        FluidChtObjective::ThermalCompliance => thermal_compliance_wk,
        FluidChtObjective::OutletUniformity => outlet_uniformity,
        FluidChtObjective::WeightedPareto {
            w_dp,
            w_tks,
            dp_ref_pa,
            dt_ref_k,
            t_ref_k,
            w_phi,
            phi_ref_w,
            w_unif,
            unif_ref,
        } => {
            w_dp * (pressure_drop_pa / dp_ref_pa.max(1e-18))
                + w_tks * ((ks_peak_temp_k - t_ref_k) / dt_ref_k.max(1e-18))
                + w_phi * (power_dissipation_w / phi_ref_w.max(1e-18))
                + w_unif * (outlet_uniformity / unif_ref.max(1e-30))
        }
    };

    let mut d_phi_drho = Vec::new();
    let mut d_dp_drho = Vec::new();
    let mut d_tmean_drho = Vec::new();
    let mut d_tks_drho = Vec::new();
    let mut d_thermal_compliance_drho = Vec::new();
    let mut d_unif_drho = Vec::new();
    let mut d_objective_drho = Vec::new();

    if need_grads {
        let fac_flow = fac_flow_opt.as_ref().ok_or("missing flow factorization for 3D adjoint")?;
        let rho_cp = prob.rho_fluid_kg_m3 * prob.cp_fluid_j_kgk;
        let eps_f = prob.solver_opts.smooth_upwind_eps
            * rho_cp.max(1.0)
            * prob.u_scale_ref()
            * area[0].max(area[1]).max(area[2]);

        let finalize_flow_adj = |lam_w: &[f64], direct_rho: &[f64]| -> Vec<f64> {
            let mut g = direct_rho.to_vec();
            for axis in 0..3 {
                let perp = MacLayout3D::perp_axes(axis);
                let na = dims[axis];
                for ia in 0..=na {
                    for i1 in 0..dims[perp[0]] {
                        for i2 in 0..dims[perp[1]] {
                            let mut pf = [0usize; 3];
                            pf[axis] = ia;
                            pf[perp[0]] = i1;
                            pf[perp[1]] = i2;
                            if (ia == 0 || ia == na)
                                && !matches!(prob.bc_at(axis, ia == na, i1, i2), FlowBoundaryBc::Outlet { .. })
                            {
                                continue;
                            }
                            let idx = lay.vel_idx(axis, pf);
                            let contrib = -lam_w[idx] * w[idx];
                            if ia == 0 {
                                let mut pc = pf;
                                pc[axis] = 0;
                                let c = lay.cid(pc[0], pc[1], pc[2]);
                                g[c] += dalpha_c[c] * contrib;
                            } else if ia == na {
                                let mut pc = pf;
                                pc[axis] = na - 1;
                                let c = lay.cid(pc[0], pc[1], pc[2]);
                                g[c] += dalpha_c[c] * contrib;
                            } else {
                                let mut pc0 = pf;
                                pc0[axis] = ia - 1;
                                let mut pc1 = pf;
                                pc1[axis] = ia;
                                let c0 = lay.cid(pc0[0], pc0[1], pc0[2]);
                                let c1 = lay.cid(pc1[0], pc1[1], pc1[2]);
                                g[c0] += 0.5 * dalpha_c[c0] * contrib;
                                g[c1] += 0.5 * dalpha_c[c1] * contrib;
                            }
                        }
                    }
                }
            }
            g
        };

        let compute_temp_coupling = |lam_t: &[f64], direct_rho: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let mut dj_dw = vec![0.0; lay.nw];
            let mut dj_drho = direct_rho.to_vec();
            let t_ref = prob.t_inlet_ref_k;

            for c in 0..nc {
                dj_drho[c] += lam_t[c] * (prob.q_fluid_w_m3[c] - prob.q_solid_w_m3[c]) * vcell;
            }
            for axis in 0..3 {
                let perp = MacLayout3D::perp_axes(axis);
                for ia in 1..dims[axis] {
                    for i1 in 0..dims[perp[0]] {
                        for i2 in 0..dims[perp[1]] {
                            let mut p_lo = [0usize; 3];
                            p_lo[axis] = ia - 1;
                            p_lo[perp[0]] = i1;
                            p_lo[perp[1]] = i2;
                            let mut p_hi = p_lo;
                            p_hi[axis] = ia;
                            let c_lo = lay.cid(p_lo[0], p_lo[1], p_lo[2]);
                            let c_hi = lay.cid(p_hi[0], p_hi[1], p_hi[2]);
                            let ks = energy.k_cell[c_lo] + energy.k_cell[c_hi];
                            let dkh_lo = 2.0 * energy.k_cell[c_hi] * energy.k_cell[c_hi] / (ks * ks);
                            let dkh_hi = 2.0 * energy.k_cell[c_lo] * energy.k_cell[c_lo] / (ks * ks);
                            let c_geom = -area[axis] / h[axis]
                                * (lam_t[c_lo] - lam_t[c_hi])
                                * (energy.theta_t[c_lo] - energy.theta_t[c_hi]);
                            dj_drho[c_lo] += c_geom * dkh_lo * energy.dk_cell[c_lo];
                            dj_drho[c_hi] += c_geom * dkh_hi * energy.dk_cell[c_hi];

                            let u_idx = lay.vel_idx(axis, p_hi);
                            let f_adv = rho_cp * area[axis] * w[u_idx];
                            let (_, dsf) = smooth_abs_and_deriv(f_adv, eps_f);
                            let dfp_df = 0.5 * (1.0 + dsf);
                            let dfm_df = 0.5 * (1.0 - dsf);
                            let df_du = rho_cp * area[axis];
                            let d_rt_lo_du = df_du * (dfp_df * energy.theta_t[c_lo] + dfm_df * energy.theta_t[c_hi]);
                            dj_dw[u_idx] += -lam_t[c_lo] * d_rt_lo_du + lam_t[c_hi] * d_rt_lo_du;
                        }
                    }
                }

                for is_max in [false, true] {
                    let sign_out = if is_max { 1.0 } else { -1.0 };
                    let f_coord = if is_max { dims[axis] } else { 0 };
                    let c_coord = if is_max { dims[axis] - 1 } else { 0 };
                    for i1 in 0..dims[perp[0]] {
                        for i2 in 0..dims[perp[1]] {
                            let mut pf = [0usize; 3];
                            pf[axis] = f_coord;
                            pf[perp[0]] = i1;
                            pf[perp[1]] = i2;
                            let mut pc = pf;
                            pc[axis] = c_coord;
                            let c = lay.cid(pc[0], pc[1], pc[2]);
                            let fbc = prob.bc_at(axis, is_max, i1, i2);
                            let tbc = prob.tbc_at(axis, is_max, i1, i2);
                            let u_idx = lay.vel_idx(axis, pf);
                            let f_out = sign_out * rho_cp * area[axis] * w[u_idx];
                            let df_du = sign_out * rho_cp * area[axis];
                            match tbc {
                                ThermalBoundaryBc::FixedTemp { temp_k } => {
                                    let dtheta = temp_k - t_ref;
                                    dj_drho[c] += -lam_t[c]
                                        * (energy.dk_cell[c] * area[axis] / (0.5 * h[axis]))
                                        * (energy.theta_t[c] - dtheta);
                                    if matches!(fbc, FlowBoundaryBc::Inlet { .. }) {
                                        let (_, dsf) = smooth_abs_and_deriv(f_out, eps_f);
                                        let dfp = 0.5 * (1.0 + dsf);
                                        let dfm = 0.5 * (1.0 - dsf);
                                        dj_dw[u_idx] += -lam_t[c] * df_du * (dfp * energy.theta_t[c] + dfm * dtheta);
                                    }
                                }
                                ThermalBoundaryBc::Adiabatic | ThermalBoundaryBc::HeatFlux { .. } => {
                                    if matches!(fbc, FlowBoundaryBc::Outlet { .. }) {
                                        let (_, dsf) = smooth_abs_and_deriv(f_out, eps_f);
                                        let dfp = 0.5 * (1.0 + dsf);
                                        dj_dw[u_idx] += -lam_t[c] * df_du * dfp * energy.theta_t[c];
                                    }
                                }
                                ThermalBoundaryBc::Robin { h_w_m2k, t_amb_k } => {
                                    let r_half = 0.5 * h[axis] / energy.k_cell[c];
                                    let u_eff = 1.0 / (1.0 / h_w_m2k.max(1e-12) + r_half);
                                    let dueff_dk = 0.5 * h[axis] * (u_eff / energy.k_cell[c]).powi(2);
                                    dj_drho[c] += -lam_t[c]
                                        * (dueff_dk * energy.dk_cell[c] * area[axis])
                                        * (energy.theta_t[c] - (t_amb_k - t_ref));
                                }
                            }
                        }
                    }
                }
            }
            (dj_dw, dj_drho)
        };

        match mode {
            EvalGradMode::None => {}
            EvalGradMode::ObjectiveOnly => match prob.objective {
                FluidChtObjective::PowerDissipation => {
                    let lam_w = fac_flow.solve_adj_multi(&[&dphi_dw])?.remove(0);
                    d_objective_drho = finalize_flow_adj(&lam_w, &dphi_drho_direct);
                }
                FluidChtObjective::PressureDrop => {
                    let lam_w = fac_flow.solve_adj_multi(&[&ddp_dw])?.remove(0);
                    d_objective_drho = finalize_flow_adj(&lam_w, &vec![0.0; nc]);
                }
                FluidChtObjective::OutletUniformity => {
                    let lam_w = fac_flow.solve_adj_multi(&[&dunif_dw])?.remove(0);
                    d_objective_drho = finalize_flow_adj(&lam_w, &vec![0.0; nc]);
                }
                FluidChtObjective::MeanHeatedTemp => {
                    let lam_t = energy.fac_kt.as_ref().unwrap().solve_adj_multi(&[&dtmean_dt])?.remove(0);
                    let (dw_t, dr_t) = compute_temp_coupling(&lam_t, &vec![0.0; nc]);
                    let lam_w = fac_flow.solve_adj_multi(&[&dw_t])?.remove(0);
                    d_objective_drho = finalize_flow_adj(&lam_w, &dr_t);
                }
                FluidChtObjective::KsPeakTemp => {
                    let lam_t = energy.fac_kt.as_ref().unwrap().solve_adj_multi(&[&dtks_dt])?.remove(0);
                    let (dw_t, dr_t) = compute_temp_coupling(&lam_t, &vec![0.0; nc]);
                    let lam_w = fac_flow.solve_adj_multi(&[&dw_t])?.remove(0);
                    d_objective_drho = finalize_flow_adj(&lam_w, &dr_t);
                }
                FluidChtObjective::ThermalCompliance => {
                    let lam_t = energy.fac_kt.as_ref().unwrap().solve_adj_multi(&[&dcomp_dt])?.remove(0);
                    let (dw_t, dr_t) = compute_temp_coupling(&lam_t, &dcomp_drho_direct);
                    let lam_w = fac_flow.solve_adj_multi(&[&dw_t])?.remove(0);
                    d_objective_drho = finalize_flow_adj(&lam_w, &dr_t);
                }
                FluidChtObjective::WeightedPareto {
                    w_dp,
                    w_tks,
                    dp_ref_pa,
                    dt_ref_k,
                    w_phi,
                    phi_ref_w,
                    w_unif,
                    unif_ref,
                    ..
                } => {
                    let a_dp = w_dp / dp_ref_pa.max(1e-18);
                    let a_t = w_tks / dt_ref_k.max(1e-18);
                    let a_p = w_phi / phi_ref_w.max(1e-18);
                    let a_u = w_unif / unif_ref.max(1e-30);
                    let mut tot_dw: Vec<f64> =
                        (0..lay.nw).map(|k| a_dp * ddp_dw[k] + a_p * dphi_dw[k] + a_u * dunif_dw[k]).collect();
                    let mut tot_dr: Vec<f64> = dphi_drho_direct.iter().map(|&v| a_p * v).collect();
                    if a_t != 0.0 {
                        let rhs_t: Vec<f64> = dtks_dt.iter().map(|&v| a_t * v).collect();
                        let lam_t = energy.fac_kt.as_ref().unwrap().solve_adj_multi(&[&rhs_t])?.remove(0);
                        let (dw_t, dr_t) = compute_temp_coupling(&lam_t, &tot_dr);
                        for (dst, &src) in tot_dw.iter_mut().zip(&dw_t) {
                            *dst += src;
                        }
                        tot_dr = dr_t;
                    }
                    let lam_w = fac_flow.solve_adj_multi(&[&tot_dw])?.remove(0);
                    d_objective_drho = finalize_flow_adj(&lam_w, &tot_dr);
                }
            },
            EvalGradMode::DpAndTks | EvalGradMode::AllSensitivities => {
                let t_rhses: Vec<&[f64]> =
                    if mode == EvalGradMode::DpAndTks { vec![&dtks_dt] } else { vec![&dtmean_dt, &dtks_dt, &dcomp_dt] };
                let lam_t_cols = energy.fac_kt.as_ref().unwrap().solve_adj_multi(&t_rhses)?;
                if mode == EvalGradMode::DpAndTks {
                    let (dw_tks, dr_tks) = compute_temp_coupling(&lam_t_cols[0], &vec![0.0; nc]);
                    let lam_w = fac_flow.solve_adj_multi(&[&ddp_dw, &dw_tks])?;
                    d_dp_drho = finalize_flow_adj(&lam_w[0], &vec![0.0; nc]);
                    d_tks_drho = finalize_flow_adj(&lam_w[1], &dr_tks);
                } else {
                    let zeros = vec![0.0; nc];
                    let (dw_tm, dr_tm) = compute_temp_coupling(&lam_t_cols[0], &zeros);
                    let (dw_tk, dr_tk) = compute_temp_coupling(&lam_t_cols[1], &zeros);
                    let (dw_tc, dr_tc) = compute_temp_coupling(&lam_t_cols[2], &dcomp_drho_direct);
                    let lam_w = fac_flow.solve_adj_multi(&[&dphi_dw, &ddp_dw, &dw_tm, &dw_tk, &dw_tc, &dunif_dw])?;
                    d_phi_drho = finalize_flow_adj(&lam_w[0], &dphi_drho_direct);
                    d_dp_drho = finalize_flow_adj(&lam_w[1], &zeros);
                    d_tmean_drho = finalize_flow_adj(&lam_w[2], &dr_tm);
                    d_tks_drho = finalize_flow_adj(&lam_w[3], &dr_tk);
                    d_thermal_compliance_drho = finalize_flow_adj(&lam_w[4], &dr_tc);
                    d_unif_drho = finalize_flow_adj(&lam_w[5], &zeros);
                    d_objective_drho = match prob.objective {
                        FluidChtObjective::PowerDissipation => d_phi_drho.clone(),
                        FluidChtObjective::PressureDrop => d_dp_drho.clone(),
                        FluidChtObjective::MeanHeatedTemp => d_tmean_drho.clone(),
                        FluidChtObjective::KsPeakTemp => d_tks_drho.clone(),
                        FluidChtObjective::ThermalCompliance => d_thermal_compliance_drho.clone(),
                        FluidChtObjective::OutletUniformity => d_unif_drho.clone(),
                        FluidChtObjective::WeightedPareto {
                            w_dp,
                            w_tks,
                            dp_ref_pa,
                            dt_ref_k,
                            w_phi,
                            phi_ref_w,
                            w_unif,
                            unif_ref,
                            ..
                        } => {
                            let a_dp = w_dp / dp_ref_pa.max(1e-18);
                            let a_t = w_tks / dt_ref_k.max(1e-18);
                            let a_p = w_phi / phi_ref_w.max(1e-18);
                            let a_u = w_unif / unif_ref.max(1e-30);
                            (0..nc)
                                .map(|c| {
                                    a_dp * d_dp_drho[c]
                                        + a_t * d_tks_drho[c]
                                        + a_p * d_phi_drho[c]
                                        + a_u * d_unif_drho[c]
                                })
                                .collect()
                        }
                    };
                }
            }
        }
    }

    Ok(FluidChtEval3D {
        u_faces: w[0..lay.nu].to_vec(),
        v_faces: w[lay.nu..lay.nu + lay.nv].to_vec(),
        w_faces: w[lay.nu + lay.nv..lay.n_vel].to_vec(),
        u_cell,
        v_cell,
        w_cell,
        p_cell: w[lay.n_vel..lay.nw].to_vec(),
        t_cell: energy.t_cell,
        power_dissipation_w,
        pressure_drop_pa,
        mean_heated_temp_k,
        ks_peak_temp_k,
        max_heated_temp_k,
        thermal_compliance_wk,
        outlet_flows_m3_s,
        outlet_uniformity,
        mass_in_m3_s,
        mass_out_m3_s,
        mass_imbalance_rel,
        energy_imbalance_rel: energy.energy_imbalance_rel,
        objective_value,
        newton_iters,
        flow_residual_norm,
        solver_backend_used,
        d_phi_drho,
        d_dp_drho,
        d_tmean_drho,
        d_tks_drho,
        d_thermal_compliance_drho,
        d_unif_drho,
        d_objective_drho,
    })
}

fn build_filter_3d(prob: &FluidChtProblem3D, r_min: f64) -> Result<DensityFilter, String> {
    let (dx, dy, dz) = (prob.dx(), prob.dy(), prob.dz());
    if r_min <= dx.min(dy).min(dz) {
        return Ok(DensityFilter::Identity { n_elems: prob.n_cells() });
    }
    match prob.filter_kind {
        FluidChtFilter3D::Cone => {
            let nc = prob.n_cells();
            let v = dx * dy * dz;
            let mut cents = Vec::with_capacity(nc);
            for i in 0..prob.nx {
                for j in 0..prob.ny {
                    for k in 0..prob.nz {
                        cents.push(prob.cell_center(i, j, k));
                    }
                }
            }
            Ok(DensityFilter::Cone(ConeFilter::new(&cents, &vec![v; nc], r_min)?))
        }
        FluidChtFilter3D::Helmholtz => {
            let (nx, ny, nz) = (prob.nx, prob.ny, prob.nz);
            let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
            for i in 0..=nx {
                for j in 0..=ny {
                    for k in 0..=nz {
                        nodes.push([i as f64 * dx, j as f64 * dy, k as f64 * dz]);
                    }
                }
            }
            let nid = |i: usize, j: usize, k: usize| ((i * (ny + 1) + j) * (nz + 1) + k) as u32;
            let mut elems = Vec::with_capacity(prob.n_cells());
            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..nz {
                        elems.push(vec![
                            nid(i, j, k),
                            nid(i + 1, j, k),
                            nid(i + 1, j + 1, k),
                            nid(i, j + 1, k),
                            nid(i, j, k + 1),
                            nid(i + 1, j, k + 1),
                            nid(i + 1, j + 1, k + 1),
                            nid(i, j + 1, k + 1),
                        ]);
                    }
                }
            }
            let mesh = Mesh { nodes, elems, shape: ElemShape::Hex8, ..Default::default() };
            Ok(DensityFilter::Helmholtz(UnstructuredHelmholtzFilter::new(&mesh, r_min)?))
        }
    }
}

fn project_fluid_density_3d(
    filter: &DensityFilter,
    cfg: &FluidChtTopOptConfig,
    fixed_density: &[Option<f64>],
    x_vec: &[f64],
    beta: f64,
) -> (Vec<f64>, Vec<f64>) {
    let x_tilde = filter.forward(x_vec);
    let mut rho_bar = if cfg.use_heaviside && beta > 1e-8 {
        HeavisideProjection::new(beta, cfg.heaviside_eta)
            .map(|hp| hp.forward(&x_tilde))
            .unwrap_or_else(|_| x_tilde.clone())
    } else {
        x_tilde.clone()
    };
    for (c, fd) in fixed_density.iter().enumerate() {
        if let Some(val) = fd {
            rho_bar[c] = val.clamp(0.0, 1.0);
        }
    }
    (x_tilde, rho_bar)
}

fn pullback_fluid_grad_3d(
    filter: &DensityFilter,
    cfg: &FluidChtTopOptConfig,
    fixed_density: &[Option<f64>],
    x_tilde: &[f64],
    grad_rho_bar: &[f64],
    beta: f64,
) -> Vec<f64> {
    let mut g_masked = grad_rho_bar.to_vec();
    for (c, fd) in fixed_density.iter().enumerate() {
        if fd.is_some() {
            g_masked[c] = 0.0;
        }
    }
    let g_tilde = if cfg.use_heaviside && beta > 1e-8 {
        HeavisideProjection::new(beta, cfg.heaviside_eta).map(|hp| hp.backward(x_tilde, &g_masked)).unwrap_or(g_masked)
    } else {
        g_masked
    };
    filter.backward(&g_tilde)
}

/// Runs Mode C continuum MMA/GCMMA topology optimization on a 3D [`FluidChtProblem3D`] with
/// 3D Cone or Helmholtz PDE density filtering, smoothed Heaviside continuation, and `q_brinkman`
/// continuation.
pub fn solve_fluid_cht_topopt_3d(prob: &FluidChtProblem3D) -> Result<FluidChtResult3D, String> {
    prob.validate()?;
    let mut work_prob = prob.clone();
    let nc = work_prob.n_cells();
    for (c, &ps) in work_prob.passive_solid.iter().enumerate() {
        if ps && work_prob.fixed_density[c].is_none() {
            work_prob.fixed_density[c] = Some(0.0);
        }
    }

    let r_min =
        work_prob.topopt_cfg.filter_radius_m.unwrap_or(1.5 * work_prob.dx().max(work_prob.dy()).max(work_prob.dz()));
    let filter = build_filter_3d(&work_prob, r_min)?;

    let design_idx = work_prob.design_indices();
    let n_des = design_idx.len() as f64;
    let mut x_min = vec![0.0_f64; nc];
    let mut x_max = vec![1.0_f64; nc];
    let mut x = vec![work_prob.vol_frac_max; nc];
    for (c, fd) in work_prob.fixed_density.iter().enumerate() {
        if let Some(val) = fd {
            let v = val.clamp(0.0, 1.0);
            x_min[c] = v;
            x_max[c] = v;
            x[c] = v;
        }
    }

    let has_vmin = work_prob.vol_frac_min.is_some();
    let m_con = if has_vmin { 2 } else { 1 };
    let mut mma_cfg = MmaConfig::with_bounds(x_min, x_max, m_con)?;
    mma_cfg.move_limit = work_prob.topopt_cfg.mma_move_limit.clamp(0.01, 1.0);
    mma_cfg.conservative = work_prob.topopt_cfg.use_gcmma;
    mma_cfg.max_inner_iter = work_prob.topopt_cfg.gcmma_max_inner.max(1);
    let mut mma = MmaSolver::new(mma_cfg)?;

    let q_schedule = expand_q_brinkman_stages(&work_prob.topopt_cfg.q_brinkman_stages);
    if let Some(&q0) = q_schedule.get(&0)
        && q0 > 0.0
    {
        work_prob.q_brinkman = q0;
    }

    let mut cache = FluidChtSolverCache3D::default();
    let init_eval = eval_fluid_cht_3d(&work_prob, &x, false, &mut cache)?;
    if let FluidChtObjective::WeightedPareto {
        ref mut dp_ref_pa,
        ref mut dt_ref_k,
        t_ref_k,
        ref mut phi_ref_w,
        ref mut unif_ref,
        ..
    } = work_prob.objective
    {
        if *dp_ref_pa <= 0.0 {
            *dp_ref_pa = init_eval.pressure_drop_pa.abs().max(1e-6);
        }
        if *dt_ref_k <= 0.0 {
            *dt_ref_k = (init_eval.ks_peak_temp_k - t_ref_k).abs().max(1e-3);
        }
        if *phi_ref_w <= 0.0 {
            *phi_ref_w = init_eval.power_dissipation_w.abs().max(1e-9);
        }
        if *unif_ref <= 0.0 {
            *unif_ref = init_eval.outlet_uniformity.abs().max(1e-18);
        }
    }
    let obj_scale = if matches!(work_prob.objective, FluidChtObjective::WeightedPareto { .. }) {
        1.0
    } else {
        init_eval.objective_value.abs().max(1e-9)
    };

    let mut objective_history = Vec::with_capacity(work_prob.topopt_cfg.max_iter);
    let mut vol_frac_history = Vec::with_capacity(work_prob.topopt_cfg.max_iter);
    let mut raw_morphs: Vec<(usize, f64, Vec<f64>)> = Vec::with_capacity(work_prob.topopt_cfg.max_iter + 1);
    let mut converged = false;
    let mut active_beta = 0.0_f64;

    for it in 0..work_prob.topopt_cfg.max_iter {
        let mut reset_needed = false;
        if let Some(&q_val) = q_schedule.get(&it)
            && q_val > 0.0
            && (work_prob.q_brinkman - q_val).abs() > 1e-14
        {
            let ratio = (work_prob.q_brinkman / q_val.max(1e-12)).max(q_val / work_prob.q_brinkman.max(1e-12));
            work_prob.q_brinkman = q_val;
            if ratio >= 2.2 {
                reset_needed = true;
            }
        }
        let target_beta = if !work_prob.topopt_cfg.use_heaviside || it < work_prob.topopt_cfg.beta_schedule.start_iter {
            0.0
        } else {
            work_prob.topopt_cfg.beta_schedule.beta_at(it)
        };
        if (target_beta - active_beta).abs() > 1e-12 {
            if it > 0 && active_beta > 0.0 && target_beta / active_beta >= 2.2 {
                reset_needed = true;
            }
            active_beta = target_beta;
        }
        if reset_needed {
            mma.reset_asymptotes();
        }

        let (x_tilde, rho_bar) =
            project_fluid_density_3d(&filter, &work_prob.topopt_cfg, &work_prob.fixed_density, &x, active_beta);
        let ev = eval_fluid_cht_3d(&work_prob, &rho_bar, true, &mut cache)?;

        let vf: f64 = design_idx.iter().map(|&c| rho_bar[c]).sum::<f64>() / n_des;
        objective_history.push(ev.objective_value);
        vol_frac_history.push(vf);
        raw_morphs.push((it, ev.objective_value, rho_bar.clone()));

        let f0 = ev.objective_value / obj_scale;
        let df0_raw: Vec<f64> = ev.d_objective_drho.iter().map(|&g| g / obj_scale).collect();
        let df0 = pullback_fluid_grad_3d(
            &filter,
            &work_prob.topopt_cfg,
            &work_prob.fixed_density,
            &x_tilde,
            &df0_raw,
            active_beta,
        );
        let mut dvf_drho = vec![0.0; nc];
        for &c in &design_idx {
            dvf_drho[c] = 1.0 / n_des;
        }
        let dvf_dx = pullback_fluid_grad_3d(
            &filter,
            &work_prob.topopt_cfg,
            &work_prob.fixed_density,
            &x_tilde,
            &dvf_drho,
            active_beta,
        );

        let mut g_vals = vec![vf - work_prob.vol_frac_max];
        let mut dg_vecs = vec![dvf_dx.clone()];
        if let Some(vmin) = work_prob.vol_frac_min {
            g_vals.push(vmin - vf);
            dg_vecs.push(dvf_dx.iter().map(|&d| -d).collect());
        }

        let x_new = if work_prob.topopt_cfg.use_gcmma {
            mma.step_gcmma(&x, f0, &df0, &g_vals, &dg_vecs, |xc| {
                let (_, rb) =
                    project_fluid_density_3d(&filter, &work_prob.topopt_cfg, &work_prob.fixed_density, xc, active_beta);
                let ev_try = eval_fluid_cht_3d(&work_prob, &rb, false, &mut cache)?;
                let vf_try: f64 = design_idx.iter().map(|&c| rb[c]).sum::<f64>() / n_des;
                let mut gt = vec![vf_try - work_prob.vol_frac_max];
                if let Some(vmin) = work_prob.vol_frac_min {
                    gt.push(vmin - vf_try);
                }
                Ok((ev_try.objective_value / obj_scale, gt))
            })?
        } else {
            mma.step(&x, f0, &df0, &g_vals, &dg_vecs)?
        };

        let max_dx = x_new.iter().zip(&x).map(|(&a, &b)| (a - b).abs()).fold(0.0_f64, f64::max);
        x = x_new;

        let vf_ok = vf <= work_prob.vol_frac_max + 2e-3 && work_prob.vol_frac_min.is_none_or(|vmin| vf >= vmin - 2e-3);
        let at_final_beta =
            !work_prob.topopt_cfg.use_heaviside || active_beta + 1e-6 >= work_prob.topopt_cfg.beta_schedule.beta_max;
        let at_final_q = q_schedule.keys().next_back().is_none_or(|&last_q_it| it >= last_q_it);
        if it >= 8 && max_dx < work_prob.topopt_cfg.tol_change && vf_ok && at_final_beta && at_final_q {
            converged = true;
            break;
        }
    }

    let (_, rho_phys) =
        project_fluid_density_3d(&filter, &work_prob.topopt_cfg, &work_prob.fixed_density, &x, active_beta);
    let eval = eval_fluid_cht_3d(&work_prob, &rho_phys, true, &mut cache)?;
    let final_vol_frac: f64 = design_idx.iter().map(|&c| rho_phys[c]).sum::<f64>() / n_des;
    let total_iters = objective_history.len();
    raw_morphs.push((total_iters, eval.objective_value, rho_phys.clone()));

    let morph_snapshots = if raw_morphs.len() <= 10 {
        raw_morphs
    } else {
        let mut thin = Vec::with_capacity(10);
        let last = raw_morphs.len() - 1;
        for m in 0..10 {
            let idx = (m * last) / 9;
            thin.push(raw_morphs[idx].clone());
        }
        thin
    };

    Ok(FluidChtResult3D {
        rho_design: x,
        rho_phys,
        eval,
        objective_history,
        vol_frac_history,
        final_vol_frac,
        iterations: total_iters,
        converged,
        morph_snapshots,
    })
}
