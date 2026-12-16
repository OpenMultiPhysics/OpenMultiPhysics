//! 2D primal evaluation, exact coupled discrete adjoints, and Mode C continuum MMA driver.

use std::collections::BTreeMap;

use faer::sparse::linalg::solvers::Lu;

use crate::topopt::driver::lu_solve_multi_cols;
use crate::topopt::mma::{ConeFilter, HeavisideProjection, MmaConfig, MmaSolver};

use super::flow_2d::{
    EnergyAssembly, eval_flow_residual_and_jac, is_problem_isothermal, objective_depends_on_temp, solve_primal_energy,
    solve_primal_flow,
};
use super::types::{
    FlowBoundaryBc, FluidChtEval, FluidChtObjective, FluidChtProblem, FluidChtResult, FluidChtSolverCache,
    FluidChtTopOptConfig, LU_ERR_MSG, MacLayout, ThermalBoundaryBc, eval_alpha_and_faces, smooth_abs_and_deriv,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EvalGradMode {
    None,
    ObjectiveOnly,
    AllSensitivities,
    DpAndTks,
}

pub(super) struct CachedFluidChtPrimal {
    rho_phys: Vec<f64>,
    q_brinkman: f64,
    energy_solved: bool,
    dalpha_c: Vec<f64>,
    au: Vec<f64>,
    av: Vec<f64>,
    w: Vec<f64>,
    lu_flow: Option<Lu<usize, f64>>,
    newton_iters: usize,
    flow_residual_norm: f64,
    energy: EnergyAssembly,
}

// =================================================================================================
// Primal Evaluation + Exact Coupled Discrete Adjoint
// =================================================================================================

/// Evaluates steady 2D MAC Darcy–Brinkman fluid flow and CHT energy equations on `rho_phys`,
/// optionally solving the exact coupled discrete adjoints (`d_objective_drho` and individual
/// functional sensitivities).
pub fn eval_fluid_cht(
    prob: &FluidChtProblem,
    rho_phys: &[f64],
    need_grads: bool,
    cache: &mut FluidChtSolverCache,
) -> Result<FluidChtEval, String> {
    let mode = if need_grads { EvalGradMode::ObjectiveOnly } else { EvalGradMode::None };
    eval_fluid_cht_inner(prob, rho_phys, mode, false, cache, None)
}

pub(super) fn eval_fluid_cht_inner(
    prob: &FluidChtProblem,
    rho_phys: &[f64],
    mode: EvalGradMode,
    force_flow_lu: bool,
    cache: &mut FluidChtSolverCache,
    primal_cache: Option<&mut Option<CachedFluidChtPrimal>>,
) -> Result<FluidChtEval, String> {
    prob.validate()?;
    let nc = prob.n_cells();
    if rho_phys.len() != nc {
        return Err(format!("rho_phys length {} != n_cells {nc}", rho_phys.len()));
    }

    let lay = MacLayout::new(prob.nx, prob.ny);
    let nx = lay.nx;
    let ny = lay.ny;
    let dx = prob.dx();
    let dy = prob.dy();
    let tz = prob.depth_m;
    let inv_dx = 1.0 / dx;
    let inv_dy = 1.0 / dy;
    let ax = dy * tz;
    let ay = dx * tz;
    let vcell = dx * dy * tz;

    let need_grads = mode != EvalGradMode::None;
    let need_energy_solve = matches!(mode, EvalGradMode::AllSensitivities | EvalGradMode::DpAndTks)
        || objective_depends_on_temp(prob.objective)
        || !is_problem_isothermal(prob);

    let mut local_slot: Option<CachedFluidChtPrimal> = None;
    let slot = primal_cache.unwrap_or(&mut local_slot);
    let cache_hit = slot.as_ref().is_some_and(|cp| {
        cp.q_brinkman == prob.q_brinkman && cp.rho_phys == rho_phys && (!need_energy_solve || cp.energy_solved)
    });

    if !cache_hit {
        let (_alpha_c, dalpha_c, au, av) = eval_alpha_and_faces(prob, &lay, rho_phys);
        let (w, lu_flow, newton_iters, flow_residual_norm) =
            solve_primal_flow(prob, &lay, &au, &av, need_grads || force_flow_lu, cache)?;
        let energy = if need_energy_solve {
            solve_primal_energy(prob, &lay, &w, rho_phys, cache)?
        } else {
            EnergyAssembly {
                t_cell: vec![prob.t_inlet_ref_k; nc],
                theta_t: vec![0.0; nc],
                lu_t: None,
                kc: Vec::new(),
                dkc: Vec::new(),
                dq_vol: vec![0.0; nc],
                energy_imbalance_rel: 0.0,
            }
        };
        *slot = Some(CachedFluidChtPrimal {
            rho_phys: rho_phys.to_vec(),
            q_brinkman: prob.q_brinkman,
            energy_solved: need_energy_solve,
            dalpha_c,
            au,
            av,
            w,
            lu_flow,
            newton_iters,
            flow_residual_norm,
            energy,
        });
    }

    let cp = slot.as_mut().expect("primal cache populated");
    if (need_grads || force_flow_lu) && cp.lu_flow.is_none() {
        let (_, j_fin) = eval_flow_residual_and_jac(prob, &lay, &cp.w, &cp.au, &cp.av, 1.0, true);
        let sym_slot = if !prob.include_convection || prob.rho_fluid_kg_m3 <= 0.0 {
            &mut cache.sym_stokes
        } else {
            &mut cache.sym_ns
        };
        cp.lu_flow = Some(sym_slot.factor_triplets(lay.nw, 0, &j_fin)?);
    }

    let w = &cp.w;
    let au = &cp.au;
    let av = &cp.av;
    let dalpha_c = &cp.dalpha_c;
    let energy = &cp.energy;
    let newton_iters = cp.newton_iters;
    let flow_residual_norm = cp.flow_residual_norm;

    let u_faces = w[0..lay.nu].to_vec();
    let v_faces = w[lay.nu..lay.nu + lay.nv].to_vec();
    let p_cell = w[lay.nu + lay.nv..lay.nw].to_vec();

    let mut u_cell = vec![0.0; nc];
    let mut v_cell = vec![0.0; nc];
    for i in 0..nx {
        for j in 0..ny {
            let c = lay.cid(i, j);
            u_cell[c] = 0.5 * (w[lay.uid(i, j)] + w[lay.uid(i + 1, j)]);
            v_cell[c] = 0.5 * (w[lay.vid(i, j)] + w[lay.vid(i, j + 1)]);
        }
    }

    // ---- Objective 1: Viscous + Brinkman Power Dissipation Phi [W] ----
    let mut phi_brink = 0.0_f64;
    let mut dphi_dw = vec![0.0; lay.nw];
    let mut dphi_drho_direct = vec![0.0; nc];

    for i in 0..=nx {
        for j in 0..ny {
            let idx = lay.uid(i, j);
            let u = w[idx];
            let wf = if i == 0 || i == nx { 0.5 } else { 1.0 };
            let au_ij = au[i * ny + j];
            phi_brink += wf * vcell * au_ij * u * u;
            dphi_dw[idx] += 2.0 * wf * vcell * au_ij * u;
            if i > 0 && i < nx {
                let c0 = lay.cid(i - 1, j);
                let c1 = lay.cid(i, j);
                dphi_drho_direct[c0] += 0.5 * wf * vcell * u * u * dalpha_c[c0];
                dphi_drho_direct[c1] += 0.5 * wf * vcell * u * u * dalpha_c[c1];
            } else if i == 0 {
                let c0 = lay.cid(0, j);
                dphi_drho_direct[c0] += wf * vcell * u * u * dalpha_c[c0];
            } else {
                let c0 = lay.cid(nx - 1, j);
                dphi_drho_direct[c0] += wf * vcell * u * u * dalpha_c[c0];
            }
        }
    }
    for i in 0..nx {
        for j in 0..=ny {
            let idx = lay.vid(i, j);
            let v = w[idx];
            let wf = if j == 0 || j == ny { 0.5 } else { 1.0 };
            let av_ij = av[i * (ny + 1) + j];
            phi_brink += wf * vcell * av_ij * v * v;
            dphi_dw[idx] += 2.0 * wf * vcell * av_ij * v;
            if j > 0 && j < ny {
                let c0 = lay.cid(i, j - 1);
                let c1 = lay.cid(i, j);
                dphi_drho_direct[c0] += 0.5 * wf * vcell * v * v * dalpha_c[c0];
                dphi_drho_direct[c1] += 0.5 * wf * vcell * v * v * dalpha_c[c1];
            } else if j == 0 {
                let c0 = lay.cid(i, 0);
                dphi_drho_direct[c0] += wf * vcell * v * v * dalpha_c[c0];
            } else {
                let c0 = lay.cid(i, ny - 1);
                dphi_drho_direct[c0] += wf * vcell * v * v * dalpha_c[c0];
            }
        }
    }

    let mut phi_visc = 0.0_f64;
    let mu = prob.mu_pa_s;
    for i in 0..nx {
        for j in 0..ny {
            let ue = lay.uid(i + 1, j);
            let uw = lay.uid(i, j);
            let vn = lay.vid(i, j + 1);
            let vs = lay.vid(i, j);
            let ux = (w[ue] - w[uw]) * inv_dx;
            let vy = (w[vn] - w[vs]) * inv_dy;
            phi_visc += 2.0 * mu * vcell * (ux * ux + vy * vy);
            let dux = 4.0 * mu * vcell * ux * inv_dx;
            let dvy = 4.0 * mu * vcell * vy * inv_dy;
            dphi_dw[ue] += dux;
            dphi_dw[uw] -= dux;
            dphi_dw[vn] += dvy;
            dphi_dw[vs] -= dvy;
        }
    }

    let use_quad_wall = prob.solver_opts.use_quadratic_wall;
    let mut shear_terms: Vec<(usize, f64)> = Vec::with_capacity(6);
    for i in 0..=nx {
        for j in 0..=ny {
            let wx = if i == 0 || i == nx { 0.5 } else { 1.0 };
            let wy = if j == 0 || j == ny { 0.5 } else { 1.0 };
            let area_v = wx * wy * vcell;
            shear_terms.clear();
            let mut const_g = 0.0;

            if j > 0 && j < ny {
                shear_terms.push((lay.uid(i, j), inv_dy));
                shear_terms.push((lay.uid(i, j - 1), -inv_dy));
            } else if j == 0 {
                let (b0, b1, count) = if i == 0 {
                    (prob.south_bc[0], prob.south_bc[0], 1)
                } else if i == nx {
                    (prob.south_bc[nx - 1], prob.south_bc[nx - 1], 1)
                } else {
                    (prob.south_bc[i - 1], prob.south_bc[i], 2)
                };
                let frac = 1.0 / count as f64;
                for k in 0..count {
                    let bc = if k == 0 { b0 } else { b1 };
                    match bc {
                        FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                            let uw = match bc {
                                FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                                _ => 0.0,
                            };
                            if use_quad_wall && ny >= 2 {
                                shear_terms.push((lay.uid(i, 0), frac * 3.0 * inv_dy));
                                shear_terms.push((lay.uid(i, 1), -frac * (1.0 / 3.0) * inv_dy));
                                const_g += -frac * (8.0 / 3.0) * uw * inv_dy;
                            } else {
                                shear_terms.push((lay.uid(i, 0), frac * 2.0 * inv_dy));
                                const_g += -frac * 2.0 * uw * inv_dy;
                            }
                        }
                        FlowBoundaryBc::Outlet { .. } | FlowBoundaryBc::Symmetry => {}
                    }
                }
            } else {
                let (b0, b1, count) = if i == 0 {
                    (prob.north_bc[0], prob.north_bc[0], 1)
                } else if i == nx {
                    (prob.north_bc[nx - 1], prob.north_bc[nx - 1], 1)
                } else {
                    (prob.north_bc[i - 1], prob.north_bc[i], 2)
                };
                let frac = 1.0 / count as f64;
                for k in 0..count {
                    let bc = if k == 0 { b0 } else { b1 };
                    match bc {
                        FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                            let uw = match bc {
                                FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                                _ => 0.0,
                            };
                            if use_quad_wall && ny >= 2 {
                                shear_terms.push((lay.uid(i, ny - 1), -frac * 3.0 * inv_dy));
                                shear_terms.push((lay.uid(i, ny - 2), frac * (1.0 / 3.0) * inv_dy));
                                const_g += frac * (8.0 / 3.0) * uw * inv_dy;
                            } else {
                                shear_terms.push((lay.uid(i, ny - 1), -frac * 2.0 * inv_dy));
                                const_g += frac * 2.0 * uw * inv_dy;
                            }
                        }
                        FlowBoundaryBc::Outlet { .. } | FlowBoundaryBc::Symmetry => {}
                    }
                }
            }

            if i > 0 && i < nx {
                shear_terms.push((lay.vid(i, j), inv_dx));
                shear_terms.push((lay.vid(i - 1, j), -inv_dx));
            } else if i == 0 {
                let (b0, b1, count) = if j == 0 {
                    (prob.west_bc[0], prob.west_bc[0], 1)
                } else if j == ny {
                    (prob.west_bc[ny - 1], prob.west_bc[ny - 1], 1)
                } else {
                    (prob.west_bc[j - 1], prob.west_bc[j], 2)
                };
                let frac = 1.0 / count as f64;
                for k in 0..count {
                    let bc = if k == 0 { b0 } else { b1 };
                    match bc {
                        FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                            let vw = match bc {
                                FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                                _ => 0.0,
                            };
                            if use_quad_wall && nx >= 2 {
                                shear_terms.push((lay.vid(0, j), frac * 3.0 * inv_dx));
                                shear_terms.push((lay.vid(1, j), -frac * (1.0 / 3.0) * inv_dx));
                                const_g += -frac * (8.0 / 3.0) * vw * inv_dx;
                            } else {
                                shear_terms.push((lay.vid(0, j), frac * 2.0 * inv_dx));
                                const_g += -frac * 2.0 * vw * inv_dx;
                            }
                        }
                        FlowBoundaryBc::Outlet { .. } | FlowBoundaryBc::Symmetry => {}
                    }
                }
            } else {
                let (b0, b1, count) = if j == 0 {
                    (prob.east_bc[0], prob.east_bc[0], 1)
                } else if j == ny {
                    (prob.east_bc[ny - 1], prob.east_bc[ny - 1], 1)
                } else {
                    (prob.east_bc[j - 1], prob.east_bc[j], 2)
                };
                let frac = 1.0 / count as f64;
                for k in 0..count {
                    let bc = if k == 0 { b0 } else { b1 };
                    match bc {
                        FlowBoundaryBc::Wall | FlowBoundaryBc::Inlet { .. } => {
                            let vw = match bc {
                                FlowBoundaryBc::Inlet { u_t, .. } => u_t,
                                _ => 0.0,
                            };
                            if use_quad_wall && nx >= 2 {
                                shear_terms.push((lay.vid(nx - 1, j), -frac * 3.0 * inv_dx));
                                shear_terms.push((lay.vid(nx - 2, j), frac * (1.0 / 3.0) * inv_dx));
                                const_g += frac * (8.0 / 3.0) * vw * inv_dx;
                            } else {
                                shear_terms.push((lay.vid(nx - 1, j), -frac * 2.0 * inv_dx));
                                const_g += frac * 2.0 * vw * inv_dx;
                            }
                        }
                        FlowBoundaryBc::Outlet { .. } | FlowBoundaryBc::Symmetry => {}
                    }
                }
            }

            let mut gval = const_g;
            for &(idx, c) in &shear_terms {
                gval += c * w[idx];
            }
            phi_visc += mu * area_v * gval * gval;
            let dg = 2.0 * mu * area_v * gval;
            for &(idx, c) in &shear_terms {
                dphi_dw[idx] += dg * c;
            }
        }
    }
    let power_dissipation_w = phi_brink + phi_visc;

    // ---- Objective 2: Flux-Weighted Pressure Drop \Delta P [Pa] ----
    let mut ddp_dw = vec![0.0; lay.nw];
    let mut in_entries: Vec<(usize, Option<usize>, f64)> = Vec::new();
    let mut in_weight_sum = 0.0_f64;
    let mut mass_in_m3_s = 0.0_f64;
    for j in 0..ny {
        if let FlowBoundaryBc::Inlet { u_n, .. } = prob.west_bc[j] {
            let qf = u_n.abs() * ax;
            mass_in_m3_s += w[lay.uid(0, j)] * ax;
            in_entries.push((lay.pid(0, j), (nx >= 2).then(|| lay.pid(1, j)), qf));
            in_weight_sum += qf;
        }
        if let FlowBoundaryBc::Inlet { u_n, .. } = prob.east_bc[j] {
            let qf = u_n.abs() * ax;
            mass_in_m3_s += -w[lay.uid(nx, j)] * ax;
            in_entries.push((lay.pid(nx - 1, j), (nx >= 2).then(|| lay.pid(nx - 2, j)), qf));
            in_weight_sum += qf;
        }
    }
    for i in 0..nx {
        if let FlowBoundaryBc::Inlet { u_n, .. } = prob.south_bc[i] {
            let qf = u_n.abs() * ay;
            mass_in_m3_s += w[lay.vid(i, 0)] * ay;
            in_entries.push((lay.pid(i, 0), (ny >= 2).then(|| lay.pid(i, 1)), qf));
            in_weight_sum += qf;
        }
        if let FlowBoundaryBc::Inlet { u_n, .. } = prob.north_bc[i] {
            let qf = u_n.abs() * ay;
            mass_in_m3_s += -w[lay.vid(i, ny)] * ay;
            in_entries.push((lay.pid(i, ny - 1), (ny >= 2).then(|| lay.pid(i, ny - 2)), qf));
            in_weight_sum += qf;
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

    let mut out_p_num = 0.0;
    let mut out_a_den = 0.0;
    let mut mass_out_m3_s = 0.0_f64;
    let mut outlet_flows_m3_s: BTreeMap<usize, f64> = BTreeMap::new();
    let mut outlet_dw_map: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();

    for j in 0..ny {
        if let FlowBoundaryBc::Outlet { p_out_pa, group } = prob.west_bc[j] {
            let idx = lay.uid(0, j);
            let qf = -w[idx] * ax;
            mass_out_m3_s += qf;
            out_p_num += p_out_pa * ax;
            out_a_den += ax;
            *outlet_flows_m3_s.entry(group).or_insert(0.0) += qf;
            outlet_dw_map.entry(group).or_default().push((idx, -ax));
        }
        if let FlowBoundaryBc::Outlet { p_out_pa, group } = prob.east_bc[j] {
            let idx = lay.uid(nx, j);
            let qf = w[idx] * ax;
            mass_out_m3_s += qf;
            out_p_num += p_out_pa * ax;
            out_a_den += ax;
            *outlet_flows_m3_s.entry(group).or_insert(0.0) += qf;
            outlet_dw_map.entry(group).or_default().push((idx, ax));
        }
    }
    for i in 0..nx {
        if let FlowBoundaryBc::Outlet { p_out_pa, group } = prob.south_bc[i] {
            let idx = lay.vid(i, 0);
            let qf = -w[idx] * ay;
            mass_out_m3_s += qf;
            out_p_num += p_out_pa * ay;
            out_a_den += ay;
            *outlet_flows_m3_s.entry(group).or_insert(0.0) += qf;
            outlet_dw_map.entry(group).or_default().push((idx, -ay));
        }
        if let FlowBoundaryBc::Outlet { p_out_pa, group } = prob.north_bc[i] {
            let idx = lay.vid(i, ny);
            let qf = w[idx] * ay;
            mass_out_m3_s += qf;
            out_p_num += p_out_pa * ay;
            out_a_den += ay;
            *outlet_flows_m3_s.entry(group).or_insert(0.0) += qf;
            outlet_dw_map.entry(group).or_default().push((idx, ay));
        }
    }
    let p_out = if out_a_den > 0.0 { out_p_num / out_a_den } else { 0.0 };
    let pressure_drop_pa = p_in - p_out;
    let mass_imbalance_rel =
        (mass_in_m3_s - mass_out_m3_s).abs() / mass_in_m3_s.abs().max(mass_out_m3_s.abs()).max(1e-30);

    // ---- Objective 3 & 4: Mean Heated Temperature & KS Peak Temperature + Thermal Compliance ----
    let heated_indices: Vec<usize> = {
        let mut h: Vec<usize> =
            prob.heated_mask.iter().enumerate().filter_map(|(c, &flag)| flag.then_some(c)).collect();
        if h.is_empty() {
            h = (0..nc).collect();
        }
        h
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
        let r = rho_phys[c];
        let qv = prob.q_solid_w_m3[c] + (prob.q_fluid_w_m3[c] - prob.q_solid_w_m3[c]) * r;
        let qc = qv * vcell + prob.q_base_w_m2[c] * (dx * dy);
        let dtemp = energy.theta_t[c];
        thermal_compliance_wk += qc * dtemp;
        dcomp_dt[c] = qc;
        dcomp_drho_direct[c] = energy.dq_vol[c] * vcell * dtemp;
    }

    // ---- Objective 5: Multi-Outlet Flow Uniformity ----
    let mut outlet_uniformity = 0.0;
    let mut dunif_dw = vec![0.0; lay.nw];
    for &(group, q_target) in &prob.outlet_targets_m3_s {
        let qg = outlet_flows_m3_s.get(&group).copied().unwrap_or(0.0);
        let diff = qg - q_target;
        outlet_uniformity += diff * diff;
        if let Some(entries) = outlet_dw_map.get(&group) {
            for &(idx, coef) in entries {
                dunif_dw[idx] += 2.0 * diff * coef;
            }
        }
    }

    let eval_obj_scalar = |obj: FluidChtObjective| -> f64 {
        match obj {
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
                let dpr = dp_ref_pa.abs().max(1e-12);
                let dtr = dt_ref_k.abs().max(1e-12);
                let phr = phi_ref_w.abs().max(1e-12);
                let ur = unif_ref.abs().max(1e-24);
                w_dp * (pressure_drop_pa / dpr)
                    + w_tks * ((ks_peak_temp_k - t_ref_k) / dtr)
                    + w_phi * (power_dissipation_w / phr)
                    + w_unif * (outlet_uniformity / ur)
            }
        }
    };
    let objective_value = eval_obj_scalar(prob.objective);

    if !need_grads {
        return Ok(FluidChtEval {
            u_faces,
            v_faces,
            u_cell,
            v_cell,
            p_cell,
            t_cell: energy.t_cell.clone(),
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
            d_phi_drho: Vec::new(),
            d_dp_drho: Vec::new(),
            d_tmean_drho: Vec::new(),
            d_tks_drho: Vec::new(),
            d_thermal_compliance_drho: Vec::new(),
            d_unif_drho: Vec::new(),
            d_objective_drho: Vec::new(),
        });
    }

    // ---- Coupled Discrete Adjoint Batch Helper ----
    let rcp = if prob.include_convection { prob.rho_fluid_kg_m3 * prob.cp_j_kgk } else { 0.0 };
    let eps_u = prob.solver_opts.smooth_upwind_eps * prob.u_scale_ref();
    let t_shift = prob.t_inlet_ref_k;
    let lu_flow_ref =
        cp.lu_flow.as_ref().ok_or_else(|| "internal error: flow LU missing for adjoint solve".to_string())?;

    let compute_coupled_sensitivities_batch = |specs: &[(&[f64], &[f64], &[f64])]| -> Result<Vec<Vec<f64>>, String> {
        let n_specs = specs.len();
        let mut t_rhs_cols: Vec<&[f64]> = Vec::new();
        let mut t_slot_for_spec: Vec<Option<usize>> = vec![None; n_specs];
        if let Some(ref _lu_t) = energy.lu_t {
            for (si, &(_dj_dw, dj_dt, _dj_drho_direct)) in specs.iter().enumerate() {
                if dj_dt.iter().any(|&v| v != 0.0) {
                    t_slot_for_spec[si] = Some(t_rhs_cols.len());
                    t_rhs_cols.push(dj_dt);
                }
            }
        }
        let lam_t_cols = if let Some(ref lu_t) = energy.lu_t {
            lu_solve_multi_cols(lu_t, &t_rhs_cols, true, LU_ERR_MSG)?
        } else {
            Vec::new()
        };

        let mut rhs_w_cols: Vec<Vec<f64>> = Vec::with_capacity(n_specs);
        for (si, &(dj_dw, _dj_dt, _dj_drho_direct)) in specs.iter().enumerate() {
            let mut rhs_w = dj_dw.to_vec();
            if let Some(t_idx) = t_slot_for_spec[si]
                && rcp > 0.0
            {
                let lam_t = &lam_t_cols[t_idx];
                // Subtract (dR_T / dw)^T lam_T using shifted temperature theta_T = T - t_shift
                // so O(rho cp T_shift) modes do not degrade low-delta-T adjoint conditioning.
                for i in 1..nx {
                    for j in 0..ny {
                        let cl = lay.cid(i - 1, j);
                        let cr = lay.cid(i, j);
                        let idx = lay.uid(i, j);
                        let c_adv = rcp * ax * w[idx];
                        let eps_c = rcp * ax * eps_u;
                        let (_, ds) = smooth_abs_and_deriv(c_adv, eps_c);
                        let dcp_du = 0.5 * rcp * ax * (1.0 + ds);
                        let dcm_du = 0.5 * rcp * ax * (1.0 - ds);
                        let df_du = dcp_du * energy.theta_t[cl] + dcm_du * energy.theta_t[cr];
                        rhs_w[idx] -= (lam_t[cl] - lam_t[cr]) * df_du;
                    }
                }
                for i in 0..nx {
                    for j in 1..ny {
                        let cb = lay.cid(i, j - 1);
                        let ct = lay.cid(i, j);
                        let idx = lay.vid(i, j);
                        let c_adv = rcp * ay * w[idx];
                        let eps_c = rcp * ay * eps_u;
                        let (_, ds) = smooth_abs_and_deriv(c_adv, eps_c);
                        let dcp_dv = 0.5 * rcp * ay * (1.0 + ds);
                        let dcm_dv = 0.5 * rcp * ay * (1.0 - ds);
                        let df_dv = dcp_dv * energy.theta_t[cb] + dcm_dv * energy.theta_t[ct];
                        rhs_w[idx] -= (lam_t[cb] - lam_t[ct]) * df_dv;
                    }
                }

                let mut add_bt_w = |c: usize, tbc: ThermalBoundaryBc, idx: usize, sign_out: f64, area_f: f64| {
                    let dtheta_b = match tbc {
                        ThermalBoundaryBc::FixedTemp { temp_k } => temp_k - t_shift,
                        _ => 0.0,
                    };
                    let vel_out = sign_out * w[idx];
                    let c_adv = rcp * area_f * vel_out;
                    let eps_c = rcp * area_f * eps_u;
                    let (_, ds) = smooth_abs_and_deriv(c_adv, eps_c);
                    let dcp = sign_out * 0.5 * rcp * area_f * (1.0 + ds);
                    let dcm = sign_out * 0.5 * rcp * area_f * (1.0 - ds);
                    rhs_w[idx] -= lam_t[c] * (dcp * energy.theta_t[c] + dcm * dtheta_b);
                };

                for j in 0..ny {
                    if matches!(prob.west_bc[j], FlowBoundaryBc::Outlet { .. }) {
                        add_bt_w(lay.cid(0, j), prob.west_tbc[j], lay.uid(0, j), -1.0, ax);
                    }
                    if matches!(prob.east_bc[j], FlowBoundaryBc::Outlet { .. }) {
                        add_bt_w(lay.cid(nx - 1, j), prob.east_tbc[j], lay.uid(nx, j), 1.0, ax);
                    }
                }
                for i in 0..nx {
                    if matches!(prob.south_bc[i], FlowBoundaryBc::Outlet { .. }) {
                        add_bt_w(lay.cid(i, 0), prob.south_tbc[i], lay.vid(i, 0), -1.0, ay);
                    }
                    if matches!(prob.north_bc[i], FlowBoundaryBc::Outlet { .. }) {
                        add_bt_w(lay.cid(i, ny - 1), prob.north_tbc[i], lay.vid(i, ny), 1.0, ay);
                    }
                }
            }
            rhs_w_cols.push(rhs_w);
        }

        let w_rhs_refs: Vec<&[f64]> = rhs_w_cols.iter().map(|v| v.as_slice()).collect();
        let lam_w_cols = lu_solve_multi_cols(lu_flow_ref, &w_rhs_refs, true, LU_ERR_MSG)?;

        let mut grads_out = Vec::with_capacity(n_specs);
        for (si, &(_dj_dw, _dj_dt, dj_drho_direct)) in specs.iter().enumerate() {
            let lam_w = &lam_w_cols[si];
            let mut grad = dj_drho_direct.to_vec();

            // -lam_w^T * dR_flow / drho (only active momentum Brinkman DOFs)
            for i in 0..=nx {
                for j in 0..ny {
                    if (i == 0 && !matches!(prob.west_bc[j], FlowBoundaryBc::Outlet { .. }))
                        || (i == nx && !matches!(prob.east_bc[j], FlowBoundaryBc::Outlet { .. }))
                    {
                        continue;
                    }
                    let idx = lay.uid(i, j);
                    let term = -lam_w[idx] * w[idx];
                    if i > 0 && i < nx {
                        let c0 = lay.cid(i - 1, j);
                        let c1 = lay.cid(i, j);
                        grad[c0] += 0.5 * term * dalpha_c[c0];
                        grad[c1] += 0.5 * term * dalpha_c[c1];
                    } else if i == 0 {
                        let c0 = lay.cid(0, j);
                        grad[c0] += term * dalpha_c[c0];
                    } else {
                        let c0 = lay.cid(nx - 1, j);
                        grad[c0] += term * dalpha_c[c0];
                    }
                }
            }
            for i in 0..nx {
                for j in 0..=ny {
                    if (j == 0 && !matches!(prob.south_bc[i], FlowBoundaryBc::Outlet { .. }))
                        || (j == ny && !matches!(prob.north_bc[i], FlowBoundaryBc::Outlet { .. }))
                    {
                        continue;
                    }
                    let idx = lay.vid(i, j);
                    let term = -lam_w[idx] * w[idx];
                    if j > 0 && j < ny {
                        let c0 = lay.cid(i, j - 1);
                        let c1 = lay.cid(i, j);
                        grad[c0] += 0.5 * term * dalpha_c[c0];
                        grad[c1] += 0.5 * term * dalpha_c[c1];
                    } else if j == 0 {
                        let c0 = lay.cid(i, 0);
                        grad[c0] += term * dalpha_c[c0];
                    } else {
                        let c0 = lay.cid(i, ny - 1);
                        grad[c0] += term * dalpha_c[c0];
                    }
                }
            }

            // -lam_T^T * dR_T / drho
            if let Some(t_idx) = t_slot_for_spec[si] {
                let lam_t = &lam_t_cols[t_idx];
                for i in 1..nx {
                    for j in 0..ny {
                        let cl = lay.cid(i - 1, j);
                        let cr = lay.cid(i, j);
                        let den = (energy.kc[cl] + energy.kc[cr]).max(1e-30);
                        let dkf_dkl = 2.0 * energy.kc[cr] * energy.kc[cr] / (den * den);
                        let dkf_dkr = 2.0 * energy.kc[cl] * energy.kc[cl] / (den * den);
                        let factor = -(lam_t[cl] - lam_t[cr]) * (energy.theta_t[cl] - energy.theta_t[cr]) * (ax / dx);
                        grad[cl] += factor * dkf_dkl * energy.dkc[cl];
                        grad[cr] += factor * dkf_dkr * energy.dkc[cr];
                    }
                }
                for i in 0..nx {
                    for j in 1..ny {
                        let cb = lay.cid(i, j - 1);
                        let ct = lay.cid(i, j);
                        let den = (energy.kc[cb] + energy.kc[ct]).max(1e-30);
                        let dkf_dkb = 2.0 * energy.kc[ct] * energy.kc[ct] / (den * den);
                        let dkf_dkt = 2.0 * energy.kc[cb] * energy.kc[cb] / (den * den);
                        let factor = -(lam_t[cb] - lam_t[ct]) * (energy.theta_t[cb] - energy.theta_t[ct]) * (ay / dy);
                        grad[cb] += factor * dkf_dkb * energy.dkc[cb];
                        grad[ct] += factor * dkf_dkt * energy.dkc[ct];
                    }
                }

                let mut bface_sens = |c: usize, tbc: ThermalBoundaryBc, area_f: f64, dn: f64| match tbc {
                    ThermalBoundaryBc::FixedTemp { temp_k } => {
                        grad[c] +=
                            -lam_t[c] * (energy.theta_t[c] - (temp_k - t_shift)) * (2.0 * area_f / dn) * energy.dkc[c];
                    }
                    ThermalBoundaryBc::Robin { h_w_m2k, t_amb_k } => {
                        if h_w_m2k > 0.0 {
                            let gw = 2.0 * energy.kc[c] / dn;
                            let du_dk = (h_w_m2k * h_w_m2k) / (h_w_m2k + gw).powi(2).max(1e-30) * (2.0 / dn);
                            grad[c] +=
                                -lam_t[c] * (energy.theta_t[c] - (t_amb_k - t_shift)) * area_f * du_dk * energy.dkc[c];
                        }
                    }
                    ThermalBoundaryBc::Adiabatic | ThermalBoundaryBc::HeatFlux { .. } => {}
                };

                for j in 0..ny {
                    bface_sens(lay.cid(0, j), prob.west_tbc[j], ax, dx);
                    bface_sens(lay.cid(nx - 1, j), prob.east_tbc[j], ax, dx);
                }
                for i in 0..nx {
                    bface_sens(lay.cid(i, 0), prob.south_tbc[i], ay, dy);
                    bface_sens(lay.cid(i, ny - 1), prob.north_tbc[i], ay, dy);
                }

                for c in 0..nc {
                    grad[c] += lam_t[c] * energy.dq_vol[c] * vcell;
                }
            }

            grads_out.push(grad);
        }
        Ok(grads_out)
    };

    let zeros_t = vec![0.0; nc];
    let zeros_w = vec![0.0; lay.nw];
    let zeros_r = vec![0.0; nc];

    let (d_phi_drho, d_dp_drho, d_tmean_drho, d_tks_drho, d_thermal_compliance_drho, d_unif_drho, d_objective_drho) =
        match mode {
            EvalGradMode::None => unreachable!(),
            EvalGradMode::DpAndTks => {
                let mut grads = compute_coupled_sensitivities_batch(&[
                    (&ddp_dw, &zeros_t, &zeros_r),
                    (&zeros_w, &dtks_dt, &zeros_r),
                ])?;
                let g_tks = grads.pop().unwrap();
                let g_dp = grads.pop().unwrap();
                let g_obj = match prob.objective {
                    FluidChtObjective::WeightedPareto { w_dp, w_tks, dp_ref_pa, dt_ref_k, .. } => {
                        let dpr = dp_ref_pa.abs().max(1e-12);
                        let dtr = dt_ref_k.abs().max(1e-12);
                        (0..nc).map(|c| (w_dp / dpr) * g_dp[c] + (w_tks / dtr) * g_tks[c]).collect()
                    }
                    FluidChtObjective::PressureDrop => g_dp.clone(),
                    FluidChtObjective::KsPeakTemp => g_tks.clone(),
                    _ => Vec::new(),
                };
                (vec![], g_dp, vec![], g_tks, vec![], vec![], g_obj)
            }
            EvalGradMode::AllSensitivities => {
                let mut grads = compute_coupled_sensitivities_batch(&[
                    (&dphi_dw, &zeros_t, &dphi_drho_direct),
                    (&ddp_dw, &zeros_t, &zeros_r),
                    (&zeros_w, &dtmean_dt, &zeros_r),
                    (&zeros_w, &dtks_dt, &zeros_r),
                    (&zeros_w, &dcomp_dt, &dcomp_drho_direct),
                    (&dunif_dw, &zeros_t, &zeros_r),
                ])?;
                let g_unif = grads.pop().unwrap();
                let g_comp = grads.pop().unwrap();
                let g_tks = grads.pop().unwrap();
                let g_tmean = grads.pop().unwrap();
                let g_dp = grads.pop().unwrap();
                let g_phi = grads.pop().unwrap();
                let g_obj = match prob.objective {
                    FluidChtObjective::PowerDissipation => g_phi.clone(),
                    FluidChtObjective::PressureDrop => g_dp.clone(),
                    FluidChtObjective::MeanHeatedTemp => g_tmean.clone(),
                    FluidChtObjective::KsPeakTemp => g_tks.clone(),
                    FluidChtObjective::ThermalCompliance => g_comp.clone(),
                    FluidChtObjective::OutletUniformity => g_unif.clone(),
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
                        let dpr = dp_ref_pa.abs().max(1e-12);
                        let dtr = dt_ref_k.abs().max(1e-12);
                        let phr = phi_ref_w.abs().max(1e-12);
                        let ur = unif_ref.abs().max(1e-24);
                        (0..nc)
                            .map(|c| {
                                (w_dp / dpr) * g_dp[c]
                                    + (w_tks / dtr) * g_tks[c]
                                    + (w_phi / phr) * g_phi[c]
                                    + (w_unif / ur) * g_unif[c]
                            })
                            .collect()
                    }
                };
                (g_phi, g_dp, g_tmean, g_tks, g_comp, g_unif, g_obj)
            }
            EvalGradMode::ObjectiveOnly => match prob.objective {
                FluidChtObjective::PowerDissipation => {
                    let g =
                        compute_coupled_sensitivities_batch(&[(&dphi_dw, &zeros_t, &dphi_drho_direct)])?.pop().unwrap();
                    (g.clone(), vec![], vec![], vec![], vec![], vec![], g)
                }
                FluidChtObjective::PressureDrop => {
                    let g = compute_coupled_sensitivities_batch(&[(&ddp_dw, &zeros_t, &zeros_r)])?.pop().unwrap();
                    (vec![], g.clone(), vec![], vec![], vec![], vec![], g)
                }
                FluidChtObjective::MeanHeatedTemp => {
                    let g = compute_coupled_sensitivities_batch(&[(&zeros_w, &dtmean_dt, &zeros_r)])?.pop().unwrap();
                    (vec![], vec![], g.clone(), vec![], vec![], vec![], g)
                }
                FluidChtObjective::KsPeakTemp => {
                    let g = compute_coupled_sensitivities_batch(&[(&zeros_w, &dtks_dt, &zeros_r)])?.pop().unwrap();
                    (vec![], vec![], vec![], g.clone(), vec![], vec![], g)
                }
                FluidChtObjective::ThermalCompliance => {
                    let g = compute_coupled_sensitivities_batch(&[(&zeros_w, &dcomp_dt, &dcomp_drho_direct)])?
                        .pop()
                        .unwrap();
                    (vec![], vec![], vec![], vec![], g.clone(), vec![], g)
                }
                FluidChtObjective::OutletUniformity => {
                    let g = compute_coupled_sensitivities_batch(&[(&dunif_dw, &zeros_t, &zeros_r)])?.pop().unwrap();
                    (vec![], vec![], vec![], vec![], vec![], g.clone(), g)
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
                    let dpr = dp_ref_pa.abs().max(1e-12);
                    let dtr = dt_ref_k.abs().max(1e-12);
                    let phr = phi_ref_w.abs().max(1e-12);
                    let ur = unif_ref.abs().max(1e-24);

                    let mut dj_dw = vec![0.0; lay.nw];
                    if w_dp != 0.0 {
                        let s = w_dp / dpr;
                        for k in 0..lay.nw {
                            dj_dw[k] += s * ddp_dw[k];
                        }
                    }
                    if w_phi != 0.0 {
                        let s = w_phi / phr;
                        for k in 0..lay.nw {
                            dj_dw[k] += s * dphi_dw[k];
                        }
                    }
                    if w_unif != 0.0 {
                        let s = w_unif / ur;
                        for k in 0..lay.nw {
                            dj_dw[k] += s * dunif_dw[k];
                        }
                    }

                    let mut dj_dt = vec![0.0; nc];
                    if w_tks != 0.0 {
                        let s = w_tks / dtr;
                        for c in 0..nc {
                            dj_dt[c] += s * dtks_dt[c];
                        }
                    }

                    let mut dj_drho_direct = vec![0.0; nc];
                    if w_phi != 0.0 {
                        let s = w_phi / phr;
                        for c in 0..nc {
                            dj_drho_direct[c] += s * dphi_drho_direct[c];
                        }
                    }

                    let g_obj =
                        compute_coupled_sensitivities_batch(&[(&dj_dw, &dj_dt, &dj_drho_direct)])?.pop().unwrap();
                    (vec![], vec![], vec![], vec![], vec![], vec![], g_obj)
                }
            },
        };

    Ok(FluidChtEval {
        u_faces,
        v_faces,
        u_cell,
        v_cell,
        p_cell,
        t_cell: energy.t_cell.clone(),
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
        d_phi_drho,
        d_dp_drho,
        d_tmean_drho,
        d_tks_drho,
        d_thermal_compliance_drho,
        d_unif_drho,
        d_objective_drho,
    })
}

/// Evaluates all individual sensitivities (`Phi`, `dP`, `T_mean`, `T_KS`, `C_T`, `J_unif`) in a
/// single primal factorization pass (for diagnostic verification and multi-objective evaluators).
pub fn eval_fluid_cht_all_sensitivities(
    prob: &FluidChtProblem,
    rho_phys: &[f64],
    cache: &mut FluidChtSolverCache,
) -> Result<FluidChtEval, String> {
    eval_fluid_cht_inner(prob, rho_phys, EvalGradMode::AllSensitivities, false, cache, None)
}

// =================================================================================================
// Mode C Continuum MMA Topology Optimization Driver
// =================================================================================================

fn project_fluid_density(
    filter: Option<&ConeFilter>,
    cfg: &FluidChtTopOptConfig,
    fixed_density: &[Option<f64>],
    x_vec: &[f64],
    beta: f64,
) -> (Vec<f64>, Vec<f64>) {
    let x_tilde = match filter {
        Some(f) => f.forward(x_vec),
        None => x_vec.to_vec(),
    };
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

fn pullback_fluid_grad(
    filter: Option<&ConeFilter>,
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
    match filter {
        Some(f) => f.backward(&g_tilde),
        None => g_tilde,
    }
}

/// Subdivides coarse >1.8x Darcy-Brinkman `q_f` continuation jumps into smooth geometric
/// intermediate stages so neither flow drag nor MMA asymptotes shock mid-optimization.
pub(super) fn expand_q_brinkman_stages(raw_stages: &[(usize, f64)]) -> BTreeMap<usize, f64> {
    let mut out = BTreeMap::new();
    if raw_stages.is_empty() {
        return out;
    }
    let mut sorted = raw_stages.to_vec();
    sorted.sort_by_key(|&(si, _)| si);
    for (idx, &(si, qv)) in sorted.iter().enumerate() {
        if idx > 0 {
            let (prev_si, prev_q) = sorted[idx - 1];
            let span = si.saturating_sub(prev_si);
            if span >= 4 && prev_q > 0.0 && qv > 0.0 {
                let ratio = (qv / prev_q).max(prev_q / qv);
                if ratio > 1.8 {
                    let n_sub = (span / 2).clamp(2, 6);
                    for k in 1..=n_sub {
                        let frac = k as f64 / n_sub as f64;
                        let offset = ((span as f64) * (0.2 + 0.8 * frac)).round() as usize;
                        let it_k = prev_si + offset.max(1);
                        let q_k = prev_q * (qv / prev_q).powf(frac);
                        out.insert(it_k, q_k);
                    }
                }
            }
        }
        out.insert(si, qv);
    }
    out
}

/// Solves a 2D Darcy–Brinkman fluid flow / CHT topology optimization problem using
/// [`ConeFilter`], smoothed [`HeavisideProjection`] (`BetaSchedule`), `q_f` continuation,
/// and [`MmaSolver`].
pub fn solve_fluid_cht_topopt(prob: &FluidChtProblem) -> Result<FluidChtResult, String> {
    prob.validate()?;
    let mut work_prob = prob.clone();
    let nc = work_prob.n_cells();
    for (c, &is_solid) in work_prob.passive_solid.iter().enumerate() {
        if is_solid {
            work_prob.fixed_density[c] = Some(0.0);
        }
    }
    let dx = work_prob.dx();
    let dy = work_prob.dy();
    let cell_area = dx * dy;

    let centroids: Vec<[f64; 3]> = (0..work_prob.nx)
        .flat_map(|i| (0..work_prob.ny).map(move |j| [(i as f64 + 0.5) * dx, (j as f64 + 0.5) * dy, 0.0]))
        .collect();
    let vols = vec![cell_area; nc];
    let r_min = work_prob.topopt_cfg.filter_radius_m.unwrap_or_else(|| 1.5 * dx.max(dy));
    let filter = if r_min > dx.min(dy) { Some(ConeFilter::new(&centroids, &vols, r_min)?) } else { None };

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

    let mut cache = FluidChtSolverCache::default();
    let mut primal_cache: Option<CachedFluidChtPrimal> = None;

    let beta0 = if !work_prob.topopt_cfg.use_heaviside || 0 < work_prob.topopt_cfg.beta_schedule.start_iter {
        0.0
    } else {
        work_prob.topopt_cfg.beta_schedule.beta_at(0)
    };
    let (_xt0, rb0) =
        project_fluid_density(filter.as_ref(), &work_prob.topopt_cfg, &work_prob.fixed_density, &x, beta0);
    let init_matches_iter0 = work_prob.topopt_cfg.max_iter > 0 && rb0 == x;

    // Auto-populate zero reference scales in WeightedPareto (and reuse primal state for iter 0 + obj_scale)
    let init_eval = eval_fluid_cht_inner(
        &work_prob,
        &x,
        EvalGradMode::None,
        init_matches_iter0,
        &mut cache,
        Some(&mut primal_cache),
    )?;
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
    let mut last_iter_ev: Option<(Vec<f64>, f64, FluidChtEval)> = None;

    let mut active_beta = 0.0_f64;
    for it in 0..work_prob.topopt_cfg.max_iter {
        let mut reset_needed = false;

        // Smooth q_brinkman continuation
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

        // Heaviside beta continuation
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
            project_fluid_density(filter.as_ref(), &work_prob.topopt_cfg, &work_prob.fixed_density, &x, active_beta);
        let ev = eval_fluid_cht_inner(
            &work_prob,
            &rho_bar,
            EvalGradMode::ObjectiveOnly,
            false,
            &mut cache,
            Some(&mut primal_cache),
        )?;

        let vf: f64 = design_idx.iter().map(|&c| rho_bar[c]).sum::<f64>() / n_des;
        objective_history.push(ev.objective_value);
        vol_frac_history.push(vf);
        raw_morphs.push((it, ev.objective_value, rho_bar.clone()));

        let f0 = ev.objective_value / obj_scale;
        let df0_raw: Vec<f64> = ev.d_objective_drho.iter().map(|&g| g / obj_scale).collect();
        let df0 = pullback_fluid_grad(
            filter.as_ref(),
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
        let dvf_dx = pullback_fluid_grad(
            filter.as_ref(),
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
            dg_vecs.push(dvf_dx.iter().map(|&v| -v).collect());
        }

        let x_new = if work_prob.topopt_cfg.use_gcmma {
            let filter_ref = filter.as_ref();
            let cfg_ref = &work_prob.topopt_cfg;
            let fixed_ref = &work_prob.fixed_density;
            let prob_ref = &work_prob;
            let design_ref = &design_idx;
            let cache_mut = &mut cache;
            let primal_cache_mut = &mut primal_cache;
            mma.step_gcmma(&x, f0, &df0, &g_vals, &dg_vecs, |x_cand| {
                let (_xt_c, rb_c) = project_fluid_density(filter_ref, cfg_ref, fixed_ref, x_cand, active_beta);
                let ev_c = eval_fluid_cht_inner(
                    prob_ref,
                    &rb_c,
                    EvalGradMode::None,
                    false,
                    cache_mut,
                    Some(primal_cache_mut),
                )?;
                let vf_c: f64 = design_ref.iter().map(|&c| rb_c[c]).sum::<f64>() / n_des;
                let mut g_c = vec![vf_c - prob_ref.vol_frac_max];
                if let Some(vmin) = prob_ref.vol_frac_min {
                    g_c.push(vmin - vf_c);
                }
                Ok((ev_c.objective_value / obj_scale, g_c))
            })?
        } else {
            mma.step(&x, f0, &df0, &g_vals, &dg_vecs)?
        };
        let dx_max = x.iter().zip(&x_new).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        x = x_new;

        let settled_continuation =
            it >= work_prob.topopt_cfg.beta_schedule.start_iter && q_schedule.keys().all(|&si| it > si);
        if settled_continuation
            && it >= 10
            && dx_max <= work_prob.topopt_cfg.tol_change
            && g_vals.iter().all(|&gv| gv <= 1e-4)
        {
            if dx_max == 0.0 {
                last_iter_ev = Some((rho_bar, work_prob.q_brinkman, ev));
            }
            converged = true;
            break;
        }
        if it + 1 == work_prob.topopt_cfg.max_iter && dx_max == 0.0 {
            last_iter_ev = Some((rho_bar, work_prob.q_brinkman, ev));
        }
    }

    let (_x_tilde, rho_phys) =
        project_fluid_density(filter.as_ref(), &work_prob.topopt_cfg, &work_prob.fixed_density, &x, active_beta);
    let eval = match last_iter_ev {
        Some((rb, qb, ev)) if qb == work_prob.q_brinkman && rb == rho_phys => ev,
        _ => eval_fluid_cht_inner(
            &work_prob,
            &rho_phys,
            EvalGradMode::ObjectiveOnly,
            false,
            &mut cache,
            Some(&mut primal_cache),
        )?,
    };
    let final_vol_frac: f64 = design_idx.iter().map(|&c| rho_phys[c]).sum::<f64>() / n_des;

    let iterations = objective_history.len();
    let mut morph_snapshots = Vec::new();
    const MAX_MORPH_FRAMES: usize = 10;
    if !raw_morphs.is_empty() {
        let n_raw = raw_morphs.len();
        let target_pre = MAX_MORPH_FRAMES.saturating_sub(1);
        if n_raw <= target_pre {
            morph_snapshots.extend(raw_morphs);
        } else {
            for k in 0..target_pre {
                let idx = (k * (n_raw - 1)) / target_pre.max(1);
                if morph_snapshots.last().is_none_or(|(it, _, _)| *it != raw_morphs[idx].0) {
                    morph_snapshots.push(raw_morphs[idx].clone());
                }
            }
        }
    }
    let final_iter_id = iterations.max(1);
    if morph_snapshots.last().is_some_and(|(it, _, _)| *it == final_iter_id) {
        morph_snapshots.pop();
    }
    morph_snapshots.push((final_iter_id, eval.objective_value, rho_phys.clone()));

    Ok(FluidChtResult {
        rho_design: x,
        rho_phys,
        eval,
        objective_history,
        vol_frac_history,
        final_vol_frac,
        iterations,
        converged,
        morph_snapshots,
    })
}
