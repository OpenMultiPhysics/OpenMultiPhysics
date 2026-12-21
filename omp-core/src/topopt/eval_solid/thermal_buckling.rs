//! Steady thermal conduction, coupled thermo-elasticity, and linearized buckling adjoint evaluators.

use rayon::prelude::*;

use crate::fe::{BFace, ElemShape};
use crate::pde::eigen::dense_gen_eig;
use crate::pde::quad;
use crate::pde::solid::cyclic::CyclicSymmetry;
use crate::pde::solid::mat::PlaneKind;
use crate::pde::sparse::CsrMatrix;

use super::rotor::edge_shape_01;
use super::solver::{
    ConductivityInterpolation, CyclicStaticReduction, LinearSolveSummary, MatrixKind, SolidSolverCache,
    SolidSolverOptions, StiffnessInterpolation, StressAggregation,
};
use super::structural::{assemble_and_factor_fixed_or_cyclic, qp_relax_factor};
use super::workspace::{
    SolidFemWorkspace, ks_upper_and_weights, pnorm_and_weights, quad_2x2_rule, quad_dot_sym, shape_eval,
    unit_constitutive_2d, unit_constitutive_3d, von_mises_sq_and_grad,
};

// =================================================================================================
// 5E. Steady Thermal Conduction & Coupled Thermo-Elasticity
// =================================================================================================

/// Robin convection boundary face/edge ($\mathbf{q}\cdot\hat{\mathbf{n}} = h(T - T_\infty)$).
#[derive(Clone, Debug)]
pub struct RobinFace {
    pub face: BFace,
    /// Convective heat transfer coefficient $h$ [W/(m²·K)].
    pub h_w_m2_k: f64,
    /// Ambient fluid temperature $T_\infty$ [K].
    pub t_inf_k: f64,
}

/// Output of [`eval_thermal_conduction_unstructured`].
#[derive(Clone, Debug)]
pub struct ThermalEvalResult {
    pub temperatures: Vec<f64>,
    /// Thermal compliance $\mathbf{q}_{\text{total}}^T \mathbf{T}$ [W·K].
    pub thermal_compliance: f64,
    pub ks_max_temp_k: f64,
    pub max_temp_k: f64,
    pub d_compliance_d_rho: Vec<f64>,
    pub d_ks_temp_d_rho: Vec<f64>,
    pub solve_info: LinearSolveSummary,
}

fn assemble_robin_faces(
    ws: &SolidFemWorkspace,
    robin_faces: &[RobinFace],
    trips: &mut Vec<(u32, u32, f64)>,
    q_rhs: &mut [f64],
) -> Result<(), String> {
    if robin_faces.is_empty() {
        return Ok(());
    }
    let edge_rule = quad::segment(5);
    let tri_rule = quad::triangle(4);
    for rf in robin_faces {
        if rf.h_w_m2_k == 0.0 {
            continue;
        }
        let fnodes = &rf.face.nodes;
        if ws.dim == 2 {
            let k = fnodes.len();
            if k != 2 && k != 3 {
                return Err(format!("2D Robin face expected 2 or 3 nodes, got {k}"));
            }
            for (s_pt, &wq) in edge_rule.pts.iter().zip(&edge_rule.w) {
                let (ne, dne) = edge_shape_01(k, s_pt[0]);
                let mut dx = [0.0; 2];
                for a in 0..k {
                    let p = ws.nodes[fnodes[a] as usize];
                    dx[0] += dne[a] * p[0];
                    dx[1] += dne[a] * p[1];
                }
                let ds = dx[0].hypot(dx[1]) * wq * ws.thickness;
                let h_ds = rf.h_w_m2_k * ds;
                for a in 0..k {
                    let na = fnodes[a];
                    q_rhs[na as usize] += h_ds * rf.t_inf_k * ne[a];
                    for b in 0..k {
                        trips.push((na, fnodes[b], h_ds * ne[a] * ne[b]));
                    }
                }
            }
        } else {
            let k = fnodes.len();
            if k != 3 && k != 4 && k != 6 {
                return Err(format!("3D Robin face expected 3, 4, or 6 nodes, got {k}"));
            }
            let ordered = if k == 4 { fnodes.to_vec() } else { order_tri_face_nodes(ws, &rf.face)? };
            let fshape = match k {
                3 => ElemShape::Tri3,
                4 => ElemShape::Quad4,
                _ => ElemShape::Tri6,
            };
            let (quad_pts, quad_w): (Vec<[f64; 3]>, Vec<f64>) = if k == 4 {
                let (qp, qw) = quad_2x2_rule();
                (qp.to_vec(), qw.to_vec())
            } else {
                (tri_rule.pts.clone(), tri_rule.w.clone())
            };
            let mut n_ref = [0.0; 10];
            let mut dn_ref = [[0.0; 3]; 10];
            for (xi, &wq) in quad_pts.iter().zip(&quad_w) {
                shape_eval(fshape, *xi, &mut n_ref, &mut dn_ref);
                let mut e1 = [0.0; 3];
                let mut e2 = [0.0; 3];
                for a in 0..k {
                    let p = ws.nodes[ordered[a] as usize];
                    for r in 0..3 {
                        e1[r] += p[r] * dn_ref[a][0];
                        e2[r] += p[r] * dn_ref[a][1];
                    }
                }
                let cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
                let d_area = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt() * wq;
                let h_ds = rf.h_w_m2_k * d_area;
                for a in 0..k {
                    let na = ordered[a];
                    q_rhs[na as usize] += h_ds * rf.t_inf_k * n_ref[a];
                    for b in 0..k {
                        trips.push((na, ordered[b], h_ds * n_ref[a] * n_ref[b]));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Ensures `Tet10` boundary facet nodes are ordered `[c0, c1, c2, mid(c0,c1), mid(c1,c2), mid(c2,c0)]`
/// regardless of whether `BFace` came from `Mesh::finalize` (`mid_edges` order) or manual construction.
fn order_tri_face_nodes(ws: &SolidFemWorkspace, face: &BFace) -> Result<Vec<u32>, String> {
    let fnodes = &face.nodes;
    if fnodes.len() == 3 {
        return Ok(fnodes.clone());
    }
    let c = [fnodes[0], fnodes[1], fnodes[2]];
    let mut mids = [u32::MAX; 3];
    if let Some(el) = ws.elems.get(face.elem as usize)
        && el.len() == 10
    {
        let tet_mids = ElemShape::Tet10.mid_edges();
        for (edge_idx, &(ea, eb)) in [(c[0], c[1]), (c[1], c[2]), (c[2], c[0])].iter().enumerate() {
            for (mi, &[la, lb]) in tet_mids.iter().enumerate() {
                let (ga, gb) = (el[la], el[lb]);
                if (ga == ea && gb == eb) || (ga == eb && gb == ea) {
                    mids[edge_idx] = el[4 + mi];
                }
            }
        }
    }
    if mids.iter().all(|&m| m != u32::MAX) {
        return Ok(vec![c[0], c[1], c[2], mids[0], mids[1], mids[2]]);
    }
    let cand = &fnodes[3..6];
    for (edge_idx, &(ea, eb)) in [(c[0], c[1]), (c[1], c[2]), (c[2], c[0])].iter().enumerate() {
        let pa = ws.nodes[ea as usize];
        let pb = ws.nodes[eb as usize];
        let mid_pt = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])];
        let best = *cand
            .iter()
            .min_by(|&&m1, &&m2| {
                let p1 = ws.nodes[m1 as usize];
                let p2 = ws.nodes[m2 as usize];
                let d1 = (p1[0] - mid_pt[0]).powi(2) + (p1[1] - mid_pt[1]).powi(2) + (p1[2] - mid_pt[2]).powi(2);
                let d2 = (p2[0] - mid_pt[0]).powi(2) + (p2[1] - mid_pt[1]).powi(2) + (p2[2] - mid_pt[2]).powi(2);
                d1.total_cmp(&d2)
            })
            .unwrap();
        mids[edge_idx] = best;
    }
    Ok(vec![c[0], c[1], c[2], mids[0], mids[1], mids[2]])
}

/// Evaluates steady 2D/3D heat conduction $\mathbf{K}_T(\bar{\rho})\mathbf{T} = \mathbf{q}_{\text{total}}$
/// with optional Robin convection faces and nonzero Dirichlet temperatures, returning thermal
/// compliance, KS peak temperature $T_{\max}$, and exact discrete adjoint sensitivities for both.
pub fn eval_thermal_conduction_unstructured(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    cond_interp: ConductivityInterpolation,
    nodal_heat_w: &[f64],
    elem_heat_gen_w_m3: Option<&[(f64, f64)]>,
    robin_faces: &[RobinFace],
    fixed_temps: &[(usize, f64)],
    ks_rho: f64,
    t_ref_scale: f64,
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<ThermalEvalResult, String> {
    if rho_phys.len() != ws.n_elems {
        return Err(format!("rho_phys length {} != n_elems {}", rho_phys.len(), ws.n_elems));
    }
    if nodal_heat_w.len() != ws.n_nodes {
        return Err(format!("nodal_heat_w length {} != n_nodes {}", nodal_heat_w.len(), ws.n_nodes));
    }
    if let Some(hg) = elem_heat_gen_w_m3
        && hg.len() != ws.n_elems
    {
        return Err(format!("elem_heat_gen length {} != n_elems {}", hg.len(), ws.n_elems));
    }

    let mut ks_cond = Vec::with_capacity(ws.n_elems);
    let mut dks_cond = Vec::with_capacity(ws.n_elems);
    for &r in rho_phys {
        let (k, dk) = cond_interp.eval(r);
        ks_cond.push(k);
        dks_cond.push(dk);
    }

    let mut robin_trips = Vec::new();
    let mut q_tot = nodal_heat_w.to_vec();
    if let Some(hg) = elem_heat_gen_w_m3 {
        if ws.m_scalar_load.iter().all(|v| v.is_empty()) {
            return Err("elem_heat_gen requires SolidFemWorkspace built with thermal operators".into());
        }
        for (ei, &(q_e, _)) in hg.iter().enumerate() {
            if q_e == 0.0 {
                continue;
            }
            for (a, &nd) in ws.elems[ei].iter().enumerate() {
                q_tot[nd as usize] += q_e * ws.m_scalar_load[ei][a];
            }
        }
    }
    assemble_robin_faces(ws, robin_faces, &mut robin_trips, &mut q_tot)?;

    let red = CyclicStaticReduction::new(ws.n_nodes, 1, fixed_temps, None)?;
    let (fac, rhs_list) = assemble_and_factor_fixed_or_cyclic(
        ws,
        MatrixKind::Thermal,
        &ks_cond,
        &robin_trips,
        &red,
        &[&q_tot],
        solver_opts,
        cache,
    )?;
    let (t_red, info_fwd) = fac.solve(&rhs_list[0])?;
    let temps = red.scatter(&t_red);

    let thermal_compliance: f64 = q_tot.iter().zip(&temps).map(|(q, t)| q * t).sum();
    let max_temp_k = temps.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let (ks_max_temp_k, dks_dt) = ks_upper_and_weights(&temps, ks_rho.max(1.0), t_ref_scale);

    let rhs_adj_comp = red.project_vector(&q_tot);
    let rhs_adj_ks = red.project_vector(&dks_dt);
    let (adj_sols, info_adj) = fac.solve_multi(&[rhs_adj_comp, rhs_adj_ks])?;
    let lam_comp = red.scatter_adjoint(&adj_sols[0]);
    let lam_ks = red.scatter_adjoint(&adj_sols[1]);

    let nn = ws.n_elem_nodes;
    let d_compliance_d_rho: Vec<f64> = (0..ws.n_elems)
        .into_par_iter()
        .map(|ei| {
            let mut te = vec![0.0; nn];
            let mut le = vec![0.0; nn];
            ws.gather_elem_scalar(ei, &temps, &mut te);
            ws.gather_elem_scalar(ei, &lam_comp, &mut le);
            let mut sens = -dks_cond[ei] * quad_dot_sym(&ws.kt_unit[ei], &le, &te);
            if let Some(hg) = elem_heat_gen_w_m3 {
                let dq = hg[ei].1;
                if dq != 0.0 {
                    let mq = &ws.m_scalar_load[ei];
                    for a in 0..nn {
                        sens += dq * mq[a] * (le[a] + te[a]);
                    }
                }
            }
            sens
        })
        .collect();

    let d_ks_temp_d_rho: Vec<f64> = (0..ws.n_elems)
        .into_par_iter()
        .map(|ei| {
            let mut te = vec![0.0; nn];
            let mut le = vec![0.0; nn];
            ws.gather_elem_scalar(ei, &temps, &mut te);
            ws.gather_elem_scalar(ei, &lam_ks, &mut le);
            let mut sens = -dks_cond[ei] * quad_dot_sym(&ws.kt_unit[ei], &le, &te);
            if let Some(hg) = elem_heat_gen_w_m3 {
                let dq = hg[ei].1;
                if dq != 0.0 {
                    let mq = &ws.m_scalar_load[ei];
                    for a in 0..nn {
                        sens += dq * mq[a] * le[a];
                    }
                }
            }
            sens
        })
        .collect();

    Ok(ThermalEvalResult {
        temperatures: temps,
        thermal_compliance,
        ks_max_temp_k,
        max_temp_k,
        d_compliance_d_rho,
        d_ks_temp_d_rho,
        solve_info: LinearSolveSummary {
            backend: info_fwd.backend,
            iterations: info_fwd.iterations + info_adj.iterations,
            relative_residual: info_fwd.relative_residual.max(info_adj.relative_residual),
        },
    })
}

/// Objective functional for coupled steady thermo-elasticity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ThermoElasticObjective {
    /// Mechanical compliance $\mathbf{f}_{\text{mech}}^T \mathbf{u}$ under combined mechanical + thermal loads.
    MechanicalCompliance,
    /// Total elastic + thermal work $\mathbf{u}^T \mathbf{K}_u \mathbf{u}$.
    TotalStrainWork,
    /// $qp$-relaxed KS or $P$-norm thermo-elastic von Mises stress (`agg`, `q_stress`).
    Stress(StressAggregation, f64),
}

/// Output of [`eval_thermo_elastic_unstructured`].
#[derive(Clone, Debug)]
pub struct ThermoElasticEvalResult {
    pub temperatures: Vec<f64>,
    pub displacements: Vec<f64>,
    pub objective: f64,
    pub max_temp_k: f64,
    pub max_stress_pa: f64,
    pub elem_von_mises_pa: Vec<f64>,
    /// Exact coupled two-field discrete adjoint sensitivity $dJ / d\bar{\rho}_e$.
    pub d_objective_d_rho: Vec<f64>,
    pub thermal_solve: LinearSolveSummary,
    pub mech_solve: LinearSolveSummary,
}

/// Coupled steady thermo-elastic evaluator solving $\mathbf{K}_T\mathbf{T} = \mathbf{q}$ followed
/// by $\mathbf{K}_u\mathbf{u} = \mathbf{f}_{\text{mech}} + \mathbf{f}_{\text{th}}(\mathbf{T}, \bar{\rho})$
/// and the exact two-field discrete adjoint ($\boldsymbol{\lambda}_u$, then $\boldsymbol{\lambda}_T$
/// driven by $\partial J/\partial\mathbf{T} + \mathbf{C}_{\text{th}}^T\boldsymbol{\lambda}_u$).
pub fn eval_thermo_elastic_unstructured(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    stiff_interp: StiffnessInterpolation,
    cond_interp: ConductivityInterpolation,
    t_ref_k: f64,
    nodal_heat_w: &[f64],
    elem_heat_gen_w_m3: Option<&[(f64, f64)]>,
    robin_faces: &[RobinFace],
    fixed_temps: &[(usize, f64)],
    mech_loads: &[f64],
    fixed_disps: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    objective: ThermoElasticObjective,
    solver_opts: &SolidSolverOptions,
    thermal_cache: &mut SolidSolverCache,
    mech_cache: &mut SolidSolverCache,
) -> Result<ThermoElasticEvalResult, String> {
    if rho_phys.len() != ws.n_elems {
        return Err(format!("rho_phys length {} != n_elems {}", rho_phys.len(), ws.n_elems));
    }
    if nodal_heat_w.len() != ws.n_nodes {
        return Err(format!("nodal_heat_w length {} != n_nodes {}", nodal_heat_w.len(), ws.n_nodes));
    }
    if mech_loads.len() != ws.ndof() {
        return Err(format!("mech_loads length {} != ndof {}", mech_loads.len(), ws.ndof()));
    }
    if let Some(hg) = elem_heat_gen_w_m3
        && hg.len() != ws.n_elems
    {
        return Err(format!("elem_heat_gen length {} != n_elems {}", hg.len(), ws.n_elems));
    }

    let mut ks_cond = Vec::with_capacity(ws.n_elems);
    let mut dks_cond = Vec::with_capacity(ws.n_elems);
    let mut moduli = Vec::with_capacity(ws.n_elems);
    let mut dmod = Vec::with_capacity(ws.n_elems);
    for &r in rho_phys {
        let (k, dk) = cond_interp.eval(r);
        let (e, de) = stiff_interp.eval(r);
        ks_cond.push(k);
        dks_cond.push(dk);
        moduli.push(e);
        dmod.push(de);
    }

    if ws.alpha_th != 0.0 && ws.cth_unit.iter().all(|v| v.is_empty()) {
        return Err(
            "eval_thermo_elastic_unstructured requires SolidFemWorkspace built with thermo-elastic operators".into()
        );
    }

    let mut robin_trips = Vec::new();
    let mut q_tot = nodal_heat_w.to_vec();
    if let Some(hg) = elem_heat_gen_w_m3 {
        if ws.m_scalar_load.iter().all(|v| v.is_empty()) {
            return Err("elem_heat_gen requires SolidFemWorkspace built with thermal operators".into());
        }
        for (ei, &(q_e, _)) in hg.iter().enumerate() {
            if q_e != 0.0 {
                for (a, &nd) in ws.elems[ei].iter().enumerate() {
                    q_tot[nd as usize] += q_e * ws.m_scalar_load[ei][a];
                }
            }
        }
    }
    assemble_robin_faces(ws, robin_faces, &mut robin_trips, &mut q_tot)?;
    let thermal_cyclic =
        cyclic.map(|cyc| CyclicSymmetry { n_sectors: cyc.n_sectors, pairs: cyc.pairs.clone(), dofs_per_node: 1 });
    let red_t = CyclicStaticReduction::new(ws.n_nodes, 1, fixed_temps, thermal_cyclic.as_ref())?;
    let (fac_t, rhs_t_list) = assemble_and_factor_fixed_or_cyclic(
        ws,
        MatrixKind::Thermal,
        &ks_cond,
        &robin_trips,
        &red_t,
        &[&q_tot],
        solver_opts,
        thermal_cache,
    )?;
    let (t_red, info_t_fwd) = fac_t.solve(&rhs_t_list[0])?;
    let temps = red_t.scatter(&t_red);
    let max_temp_k = temps.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let delta_t: Vec<f64> = temps.iter().map(|&t| t - t_ref_k).collect();

    let nn = ws.n_elem_nodes;
    let mut f_tot = mech_loads.to_vec();
    let mut dte = vec![0.0; nn];
    let mut fe_th = vec![0.0; ws.n_edof];
    for ei in 0..ws.n_elems {
        if ws.alpha_th == 0.0 {
            continue;
        }
        ws.gather_elem_scalar(ei, &delta_t, &mut dte);
        let scale = moduli[ei] * ws.alpha_th;
        let cth = &ws.cth_unit[ei];
        for r in 0..ws.n_edof {
            let mut s = 0.0;
            for a in 0..nn {
                s += cth[r * nn + a] * dte[a];
            }
            fe_th[r] = scale * s;
        }
        ws.scatter_add_elem_u(ei, &fe_th, &mut f_tot);
    }

    let red_u = CyclicStaticReduction::new(ws.n_nodes, ws.dpn, fixed_disps, cyclic)?;
    let (fac_u, rhs_u_list) = assemble_and_factor_fixed_or_cyclic(
        ws,
        MatrixKind::Stiffness,
        &moduli,
        &[],
        &red_u,
        &[&f_tot],
        solver_opts,
        mech_cache,
    )?;
    let (q_u, info_u_fwd) = fac_u.solve(&rhs_u_list[0])?;
    let u = red_u.scatter(&q_u);

    let e0_ref = match stiff_interp {
        StiffnessInterpolation::Simp { e0, .. } | StiffnessInterpolation::Ramp { e0, .. } => e0,
    };
    let eps0 = 1e-12;
    let d2 = unit_constitutive_2d(ws.nu, ws.plane);
    let d3 = unit_constitutive_3d(ws.nu);
    let alpha_fac = if ws.dim == 2 && ws.plane == PlaneKind::Strain { 1.0 + ws.nu } else { 1.0 };
    let d_alpha_2 = [
        (d2[0][0] + d2[0][1]) * alpha_fac * e0_ref * ws.alpha_th,
        (d2[1][0] + d2[1][1]) * alpha_fac * e0_ref * ws.alpha_th,
        (d2[2][0] + d2[2][1]) * alpha_fac * e0_ref * ws.alpha_th,
    ];
    let d_alpha_3 = [
        (d3[0][0] + d3[0][1] + d3[0][2]) * e0_ref * ws.alpha_th,
        (d3[1][0] + d3[1][1] + d3[1][2]) * e0_ref * ws.alpha_th,
        (d3[2][0] + d3[2][1] + d3[2][2]) * e0_ref * ws.alpha_th,
        0.0,
        0.0,
        0.0,
    ];

    let q_stress = match objective {
        ThermoElasticObjective::Stress(_, qs) => qs,
        _ => 0.0,
    };

    struct TeGp {
        sig0_3d_equiv: [f64; 6],
        svm0: f64,
        eta: f64,
        d_eta: f64,
    }
    let mut gp_data: Vec<Vec<TeGp>> = Vec::with_capacity(ws.n_elems);
    let mut all_stilde = Vec::new();
    let mut all_vols = Vec::new();
    let mut elem_von_mises_pa = vec![0.0; ws.n_elems];
    let mut max_stress_pa = 0.0_f64;
    let mut ue = vec![0.0; ws.n_edof];
    let vm_plane = if ws.dim == 2 && ws.plane == PlaneKind::Stress { Some(PlaneKind::Stress) } else { None };

    for ei in 0..ws.n_elems {
        let r = rho_phys[ei].clamp(0.0, 1.0);
        let (eta, d_eta) = qp_relax_factor(r, q_stress);
        ws.gather_elem_u(ei, &u, &mut ue);
        ws.gather_elem_scalar(ei, &delta_t, &mut dte);
        let n_gp = ws.gp_b[ei].len();
        let mut list = Vec::with_capacity(n_gp);
        let mut e_max = 0.0_f64;
        for q_idx in 0..n_gp {
            let dt_q: f64 = ws.gp_n[ei][q_idx].iter().zip(&dte).map(|(na, d)| na * d).sum();
            let sig_mech = ws.eval_stress_voigt_with_b(&ws.gp_b[ei][q_idx], &ue, e0_ref);
            let mut sig0 = [0.0; 6];
            if ws.dim == 2 {
                let sx = sig_mech[0] - d_alpha_2[0] * dt_q;
                let sy = sig_mech[1] - d_alpha_2[1] * dt_q;
                let txy = sig_mech[2] - d_alpha_2[2] * dt_q;
                if ws.plane == PlaneKind::Stress {
                    sig0[0] = sx;
                    sig0[1] = sy;
                    sig0[2] = txy;
                } else {
                    sig0[0] = sx;
                    sig0[1] = sy;
                    sig0[2] = ws.nu * (sx + sy) - e0_ref * ws.alpha_th * dt_q;
                    sig0[5] = txy;
                }
            } else {
                for r in 0..6 {
                    sig0[r] = sig_mech[r] - d_alpha_3[r] * dt_q;
                }
            }
            let (s2, _) = von_mises_sq_and_grad(&sig0, ws.nu, vm_plane);
            let svm0 = (s2 + eps0 * eps0).sqrt();
            let stilde = eta * svm0;
            e_max = e_max.max(stilde);
            max_stress_pa = max_stress_pa.max(stilde);
            all_stilde.push(stilde);
            all_vols.push(ws.gp_weights[ei][q_idx]);
            list.push(TeGp { sig0_3d_equiv: sig0, svm0, eta, d_eta });
        }
        elem_von_mises_pa[ei] = e_max;
        gp_data.push(list);
    }

    let mut dj_du = vec![0.0; ws.ndof()];
    let mut dj_dt = vec![0.0; ws.n_nodes];
    let mut dj_drho_expl = vec![0.0; ws.n_elems];

    let obj_val = match objective {
        ThermoElasticObjective::MechanicalCompliance => {
            dj_du.copy_from_slice(mech_loads);
            mech_loads.iter().zip(&u).map(|(f, ui)| f * ui).sum()
        }
        ThermoElasticObjective::TotalStrainWork => {
            let mut val = 0.0;
            for ei in 0..ws.n_elems {
                ws.gather_elem_u(ei, &u, &mut ue);
                let ku = quad_dot_sym(&ws.ke_unit[ei], &ue, &ue);
                val += moduli[ei] * ku;
                dj_drho_expl[ei] += dmod[ei] * ku;
                let mut fe_l = vec![0.0; ws.n_edof];
                let ke = &ws.ke_unit[ei];
                for r in 0..ws.n_edof {
                    let mut s = 0.0;
                    for c in 0..ws.n_edof {
                        s += ke[r * ws.n_edof + c] * ue[c];
                    }
                    fe_l[r] = 2.0 * moduli[ei] * s;
                }
                ws.scatter_add_elem_u(ei, &fe_l, &mut dj_du);
            }
            val
        }
        ThermoElasticObjective::Stress(agg, _) => {
            let (agg_val, gp_weights) = match agg {
                StressAggregation::Ks { rho_ks, sigma_ref } => ks_upper_and_weights(&all_stilde, rho_ks, sigma_ref),
                StressAggregation::PNorm { p_norm, volume_weighted } => {
                    let w_slice = volume_weighted.then_some(all_vols.as_slice());
                    pnorm_and_weights(&all_stilde, w_slice, p_norm)
                }
            };
            let mut cursor = 0usize;
            for ei in 0..ws.n_elems {
                let mut fe_u = vec![0.0; ws.n_edof];
                let mut fe_t = vec![0.0; nn];
                for (q_idx, sample) in gp_data[ei].iter().enumerate() {
                    let w = gp_weights[cursor];
                    cursor += 1;
                    dj_drho_expl[ei] += w * sample.d_eta * sample.svm0;
                    if w == 0.0 || sample.eta == 0.0 || sample.svm0 <= eps0 * 1.0001 {
                        continue;
                    }
                    let (_, vs) = von_mises_sq_and_grad(&sample.sig0_3d_equiv, ws.nu, vm_plane);
                    let scale = w * sample.eta / sample.svm0;
                    if ws.dim == 2 {
                        let (vx, vy, vz, vxy) = if ws.plane == PlaneKind::Stress {
                            (vs[0], vs[1], 0.0, vs[2])
                        } else {
                            (vs[0] + ws.nu * vs[2], vs[1] + ws.nu * vs[2], vs[2], vs[5])
                        };
                        let mut dt_vs = [0.0; 3];
                        for c in 0..3 {
                            dt_vs[c] = e0_ref * (d2[0][c] * vx + d2[1][c] * vy + d2[2][c] * vxy);
                        }
                        let bmat = &ws.gp_b[ei][q_idx];
                        for j in 0..ws.n_edof {
                            let s = bmat[j] * dt_vs[0]
                                + bmat[ws.n_edof + j] * dt_vs[1]
                                + bmat[2 * ws.n_edof + j] * dt_vs[2];
                            fe_u[j] += scale * s;
                        }
                        let dsig_dt =
                            -(vx * d_alpha_2[0] + vy * d_alpha_2[1] + vxy * d_alpha_2[2] + vz * e0_ref * ws.alpha_th);
                        for a in 0..nn {
                            fe_t[a] += scale * dsig_dt * ws.gp_n[ei][q_idx][a];
                        }
                    } else {
                        let mut dt_vs = [0.0; 6];
                        for c in 0..6 {
                            let mut s = 0.0;
                            for r in 0..6 {
                                s += d3[r][c] * vs[r];
                            }
                            dt_vs[c] = e0_ref * s;
                        }
                        let bmat = &ws.gp_b[ei][q_idx];
                        for j in 0..ws.n_edof {
                            let mut s = 0.0;
                            for r in 0..6 {
                                s += bmat[r * ws.n_edof + j] * dt_vs[r];
                            }
                            fe_u[j] += scale * s;
                        }
                        let dsig_dt: f64 = -(0..6).map(|r| vs[r] * d_alpha_3[r]).sum::<f64>();
                        for a in 0..nn {
                            fe_t[a] += scale * dsig_dt * ws.gp_n[ei][q_idx][a];
                        }
                    }
                }
                ws.scatter_add_elem_u(ei, &fe_u, &mut dj_du);
                for (a, &nd) in ws.elems[ei].iter().enumerate() {
                    dj_dt[nd as usize] += fe_t[a];
                }
            }
            agg_val
        }
    };

    let rhs_adj_u = red_u.project_vector(&dj_du);
    let (q_adj_u, info_u_adj) = fac_u.solve(&rhs_adj_u)?;
    let lam_u = red_u.scatter_adjoint(&q_adj_u);

    let mut rhs_t_adj_full = dj_dt;
    let mut le_u = vec![0.0; ws.n_edof];
    for ei in 0..ws.n_elems {
        if ws.alpha_th == 0.0 {
            continue;
        }
        ws.gather_elem_u(ei, &lam_u, &mut le_u);
        let scale = moduli[ei] * ws.alpha_th;
        let cth = &ws.cth_unit[ei];
        for a in 0..nn {
            let mut s = 0.0;
            for r in 0..ws.n_edof {
                s += cth[r * nn + a] * le_u[r];
            }
            rhs_t_adj_full[ws.elems[ei][a] as usize] += scale * s;
        }
    }
    let rhs_t_adj_red = red_t.project_vector(&rhs_t_adj_full);
    let (q_adj_t, info_t_adj) = fac_t.solve(&rhs_t_adj_red)?;
    let lam_t = red_t.scatter_adjoint(&q_adj_t);

    let d_objective_d_rho: Vec<f64> = (0..ws.n_elems)
        .into_par_iter()
        .map(|ei| {
            let mut ue_l = vec![0.0; ws.n_edof];
            let mut le_l = vec![0.0; ws.n_edof];
            let mut te_l = vec![0.0; nn];
            let mut lt_l = vec![0.0; nn];
            let mut dte_l = vec![0.0; nn];
            ws.gather_elem_u(ei, &u, &mut ue_l);
            ws.gather_elem_u(ei, &lam_u, &mut le_l);
            ws.gather_elem_scalar(ei, &temps, &mut te_l);
            ws.gather_elem_scalar(ei, &lam_t, &mut lt_l);
            ws.gather_elem_scalar(ei, &delta_t, &mut dte_l);

            let ku_u = quad_dot_sym(&ws.ke_unit[ei], &le_l, &ue_l);
            let mut l_cth_dt = 0.0;
            if ws.alpha_th != 0.0 {
                let cth = &ws.cth_unit[ei];
                for r in 0..ws.n_edof {
                    let mut s = 0.0;
                    for a in 0..nn {
                        s += cth[r * nn + a] * dte_l[a];
                    }
                    l_cth_dt += ws.alpha_th * le_l[r] * s;
                }
            }
            let kt_t = quad_dot_sym(&ws.kt_unit[ei], &lt_l, &te_l);
            let mut sens = dj_drho_expl[ei] - dmod[ei] * (ku_u - l_cth_dt) - dks_cond[ei] * kt_t;
            if let Some(hg) = elem_heat_gen_w_m3 {
                let dq = hg[ei].1;
                if dq != 0.0 {
                    for a in 0..nn {
                        sens += dq * ws.m_scalar_load[ei][a] * lt_l[a];
                    }
                }
            }
            sens
        })
        .collect();

    Ok(ThermoElasticEvalResult {
        temperatures: temps,
        displacements: u,
        objective: obj_val,
        max_temp_k,
        max_stress_pa,
        elem_von_mises_pa,
        d_objective_d_rho,
        thermal_solve: LinearSolveSummary {
            backend: info_t_fwd.backend,
            iterations: info_t_fwd.iterations + info_t_adj.iterations,
            relative_residual: info_t_fwd.relative_residual.max(info_t_adj.relative_residual),
        },
        mech_solve: LinearSolveSummary {
            backend: info_u_fwd.backend,
            iterations: info_u_fwd.iterations + info_u_adj.iterations,
            relative_residual: info_u_fwd.relative_residual.max(info_u_adj.relative_residual),
        },
    })
}

// =================================================================================================
// 5E. Linearized Buckling Analysis & Exact Discrete Adjoint
// =================================================================================================

/// Aggregation rule for linearized critical buckling load factors $\lambda_k$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BucklingAggregation {
    /// Lowest positive buckling load factor $\lambda_1 = 1/\mu_1$ (smooth when distinct).
    MinMode,
    /// Smooth Kreisselmeier–Steinhauser lower bound $\lambda_{\text{cr}} = 1/\mu_{\text{KS}}$ over
    /// the lowest `nev` positive buckling modes, where $\mu_k = 1/\lambda_k$
    /// (Ferrari & Sigmund 2019, *IJNME* 120:1483–1503). If `mu_ref` is `None`, auto-scales by
    /// $\mu_1$ while including its exact homogeneity chain-rule term in sensitivities.
    Ks { rho_ks: f64, mu_ref: Option<f64> },
}

/// Output of [`eval_buckling_unstructured`].
#[derive(Clone, Debug)]
pub struct BucklingEvalResult {
    /// Pre-stress static displacement field $\mathbf{u}$ (`ws.ndof()`).
    pub displacements: Vec<f64>,
    /// Lowest `nev` positive critical buckling load factors $\lambda_1 \le \lambda_2 \le \dots$.
    pub load_factors: Vec<f64>,
    /// $\mathbf{K}$-normalized buckling mode shapes $\boldsymbol{\phi}_k$ (`ws.ndof()`,
    /// $\boldsymbol{\phi}_k^T \mathbf{K} \boldsymbol{\phi}_k = 1$).
    pub mode_shapes: Vec<Vec<f64>>,
    /// Aggregated critical buckling load factor ($\lambda_1$ or $\lambda_{\text{KS}}$).
    pub agg_load_factor: f64,
    /// Exact discrete adjoint sensitivity $\frac{d\lambda_{\text{agg}}}{d\rho_e}$ (`ws.n_elems()`),
    /// including the stress-stiffening adjoint $\boldsymbol{\lambda}_b^T \frac{\partial (\mathbf{K}_G \boldsymbol{\phi})}{\partial \mathbf{u}}$.
    pub d_agg_d_rho: Vec<f64>,
    pub solve_info: LinearSolveSummary,
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn build_unit_geom_stiffness_2d(
    ws: &SolidFemWorkspace,
    ei: usize,
    ue: &[f64],
    thermal: Option<(&[f64], f64)>,
) -> Vec<f64> {
    let ned = ws.n_edof;
    let nn = ws.n_elem_nodes;
    let mut kg = vec![0.0; ned * ned];
    let d2 = unit_constitutive_2d(ws.nu, ws.plane);
    let alpha_eff = match thermal {
        Some((_, alpha)) if ws.plane == PlaneKind::Strain => alpha * (1.0 + ws.nu),
        Some((_, alpha)) => alpha,
        None => 0.0,
    };
    for (q, bmat) in ws.gp_b[ei].iter().enumerate() {
        let w = ws.gp_weights[ei][q];
        let mut eps = [0.0; 3];
        for r in 0..3 {
            let row = &bmat[r * ned..(r + 1) * ned];
            let mut s = 0.0;
            for j in 0..ned {
                s += row[j] * ue[j];
            }
            eps[r] = s;
        }
        if let Some((dte, _)) = thermal {
            let dt_q: f64 = ws.gp_n[ei][q].iter().zip(dte).map(|(na, d)| na * d).sum();
            let eps_th = alpha_eff * dt_q;
            eps[0] -= eps_th;
            eps[1] -= eps_th;
        }
        let sig = [
            d2[0][0] * eps[0] + d2[0][1] * eps[1] + d2[0][2] * eps[2],
            d2[1][0] * eps[0] + d2[1][1] * eps[1] + d2[1][2] * eps[2],
            d2[2][0] * eps[0] + d2[2][1] * eps[1] + d2[2][2] * eps[2],
        ];
        for a in 0..nn {
            let gx_a = bmat[2 * a];
            let gy_a = bmat[ned + 2 * a + 1];
            let s_gx = sig[0] * gx_a + sig[2] * gy_a;
            let s_gy = sig[2] * gx_a + sig[1] * gy_a;
            for b in 0..nn {
                let gx_b = bmat[2 * b];
                let gy_b = bmat[ned + 2 * b + 1];
                let v = w * (gx_b * s_gx + gy_b * s_gy);
                kg[(2 * a) * ned + (2 * b)] += v;
                kg[(2 * a + 1) * ned + (2 * b + 1)] += v;
            }
        }
    }
    kg
}

fn build_unit_geom_stiffness_3d(
    ws: &SolidFemWorkspace,
    ei: usize,
    ue: &[f64],
    thermal: Option<(&[f64], f64)>,
) -> Vec<f64> {
    let ned = ws.n_edof;
    let nn = ws.n_elem_nodes;
    let mut kg = vec![0.0; ned * ned];
    let d3 = unit_constitutive_3d(ws.nu);
    for (q, bmat) in ws.gp_b[ei].iter().enumerate() {
        let w = ws.gp_weights[ei][q];
        let mut eps = [0.0; 6];
        for r in 0..6 {
            let row = &bmat[r * ned..(r + 1) * ned];
            let mut s = 0.0;
            for j in 0..ned {
                s += row[j] * ue[j];
            }
            eps[r] = s;
        }
        if let Some((dte, alpha)) = thermal {
            let dt_q: f64 = ws.gp_n[ei][q].iter().zip(dte).map(|(na, d)| na * d).sum();
            let eps_th = alpha * dt_q;
            eps[0] -= eps_th;
            eps[1] -= eps_th;
            eps[2] -= eps_th;
        }
        let mut sig = [0.0; 6];
        for r in 0..6 {
            let mut s = 0.0;
            for c in 0..6 {
                s += d3[r][c] * eps[c];
            }
            sig[r] = s;
        }
        // Voigt order: [sxx, syy, szz, tyz, tzx, txy]
        for a in 0..nn {
            let gx_a = bmat[3 * a];
            let gy_a = bmat[ned + 3 * a + 1];
            let gz_a = bmat[2 * ned + 3 * a + 2];
            let s_x = sig[0] * gx_a + sig[5] * gy_a + sig[4] * gz_a;
            let s_y = sig[5] * gx_a + sig[1] * gy_a + sig[3] * gz_a;
            let s_z = sig[4] * gx_a + sig[3] * gy_a + sig[2] * gz_a;
            for b in 0..nn {
                let gx_b = bmat[3 * b];
                let gy_b = bmat[ned + 3 * b + 1];
                let gz_b = bmat[2 * ned + 3 * b + 2];
                let v = w * (gx_b * s_x + gy_b * s_y + gz_b * s_z);
                kg[(3 * a) * ned + (3 * b)] += v;
                kg[(3 * a + 1) * ned + (3 * b + 1)] += v;
                kg[(3 * a + 2) * ned + (3 * b + 2)] += v;
            }
        }
    }
    kg
}

/// Computes unit-modulus element thermal load vector
/// $\hat{\mathbf{f}}_{\text{th},e} = \int_{\Omega_e} \mathbf{B}^T \hat{\mathbf{D}} \boldsymbol{\varepsilon}_{\text{th}}\,d\Omega$
/// directly from workspace Gauss data (does not require `cth_unit` or nonzero `ws.alpha_th`).
fn build_unit_thermal_load_elem(ws: &SolidFemWorkspace, ei: usize, dte: &[f64], alpha: f64) -> Vec<f64> {
    let ned = ws.n_edof;
    let mut fe = vec![0.0; ned];
    if alpha == 0.0 || dte.iter().all(|&v| v == 0.0) {
        return fe;
    }
    if ws.dim == 2 {
        let d2 = unit_constitutive_2d(ws.nu, ws.plane);
        let alpha_eff = if ws.plane == PlaneKind::Strain { alpha * (1.0 + ws.nu) } else { alpha };
        let s0 = (d2[0][0] + d2[0][1]) * alpha_eff;
        let s1 = (d2[1][0] + d2[1][1]) * alpha_eff;
        let s2 = (d2[2][0] + d2[2][1]) * alpha_eff;
        for (q, bmat) in ws.gp_b[ei].iter().enumerate() {
            let dt_q: f64 = ws.gp_n[ei][q].iter().zip(dte).map(|(na, d)| na * d).sum();
            let wt = ws.gp_weights[ei][q] * dt_q;
            let st0 = s0 * wt;
            let st1 = s1 * wt;
            let st2 = s2 * wt;
            for j in 0..ned {
                fe[j] += bmat[j] * st0 + bmat[ned + j] * st1 + bmat[2 * ned + j] * st2;
            }
        }
    } else {
        let d3 = unit_constitutive_3d(ws.nu);
        let s_unit = [
            (d3[0][0] + d3[0][1] + d3[0][2]) * alpha,
            (d3[1][0] + d3[1][1] + d3[1][2]) * alpha,
            (d3[2][0] + d3[2][1] + d3[2][2]) * alpha,
            0.0,
            0.0,
            0.0,
        ];
        for (q, bmat) in ws.gp_b[ei].iter().enumerate() {
            let dt_q: f64 = ws.gp_n[ei][q].iter().zip(dte).map(|(na, d)| na * d).sum();
            let wt = ws.gp_weights[ei][q] * dt_q;
            for r in 0..3 {
                let sr = s_unit[r] * wt;
                let row = &bmat[r * ned..(r + 1) * ned];
                for j in 0..ned {
                    fe[j] += row[j] * sr;
                }
            }
        }
    }
    fe
}

fn k_orthonormalize(k_csr: &CsrMatrix<f64>, basis: &mut Vec<Vec<f64>>) {
    let n = k_csr.nrows();
    let mut kv = vec![0.0; n];
    let mut kept: Vec<Vec<f64>> = Vec::with_capacity(basis.len());
    for mut v in basis.drain(..) {
        for _pass in 0..2 {
            k_csr.spmv(&v, &mut kv);
            for q in &kept {
                let proj = dot_slice(q, &kv);
                for (vi, &qi) in v.iter_mut().zip(q) {
                    *vi -= proj * qi;
                }
            }
        }
        k_csr.spmv(&v, &mut kv);
        let k_norm2 = dot_slice(&v, &kv);
        if k_norm2 > 1e-24 && k_norm2.is_finite() {
            let inv = 1.0 / k_norm2.sqrt();
            for vi in &mut v {
                *vi *= inv;
            }
            kept.push(v);
        }
    }
    *basis = kept;
}

/// Solves linearized structural stability $(\mathbf{K} + \lambda \mathbf{K}_G(\mathbf{u}))\boldsymbol{\phi} = \mathbf{0}$
/// for the lowest `nev` positive critical buckling load factors $\lambda_1 \le \lambda_2 \le \dots$
/// and computes the exact discrete adjoint sensitivity of [`BucklingAggregation`] wrt element densities
/// `rho_phys` (supports 2D `Tri3`/`Tri6` and 3D `Tet4`/`Tet10`/`Hex8`, cyclic symmetry, and nonzero
/// prescribed boundary displacements).
pub fn eval_buckling_unstructured(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    stiff_interp: StiffnessInterpolation,
    stress_interp: Option<StiffnessInterpolation>,
    loads: &[f64],
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    nev: usize,
    agg: BucklingAggregation,
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<BucklingEvalResult, String> {
    eval_buckling_impl(
        ws,
        rho_phys,
        stiff_interp,
        stress_interp,
        loads,
        None,
        fixed_dofs,
        cyclic,
        nev,
        agg,
        solver_opts,
        cache,
    )
}

/// Solves linearized thermal-preload buckling
/// $(\mathbf{K} + \lambda \mathbf{K}_G(\boldsymbol{\sigma}_0))\boldsymbol{\phi} = \mathbf{0}$
/// with prebuckling stress $\boldsymbol{\sigma}_0 = \mathbf{D}(\mathbf{B}\mathbf{u} - \boldsymbol{\varepsilon}_{\text{th}})$
/// where $\boldsymbol{\varepsilon}_{\text{th}} = \alpha\,\Delta T(\mathbf{x})\,[1, 1, 0]^T$ (2D plane stress),
/// $(1+\nu)\alpha\,\Delta T(\mathbf{x})\,[1, 1, 0]^T$ (2D plane strain), or
/// $\alpha\,\Delta T(\mathbf{x})\,[1, 1, 1, 0, 0, 0]^T$ (3D).
///
/// The returned `load_factors[k]` multiply the reference temperature rise `nodal_delta_t` (and any
/// optional `mech_loads`), so the critical temperature rise is $\Delta T_{\text{cr}} = \lambda_1 \Delta T_{\text{ref}}$.
/// Computes exact discrete adjoint sensitivities including the thermal-load derivative term
/// $\boldsymbol{\lambda}_b^T \frac{\partial \mathbf{f}_{\text{th}}}{\partial \rho_e}$.
#[allow(clippy::too_many_arguments)]
pub fn eval_thermal_buckling_unstructured(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    stiff_interp: StiffnessInterpolation,
    stress_interp: Option<StiffnessInterpolation>,
    nodal_delta_t: &[f64],
    alpha: f64,
    mech_loads: Option<&[f64]>,
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    nev: usize,
    agg: BucklingAggregation,
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<BucklingEvalResult, String> {
    if nodal_delta_t.len() != ws.n_nodes {
        return Err(format!("nodal_delta_t len {} != n_nodes {}", nodal_delta_t.len(), ws.n_nodes));
    }
    let zero_loads: Vec<f64>;
    let base_loads = match mech_loads {
        Some(f) => f,
        None => {
            zero_loads = vec![0.0; ws.ndof()];
            &zero_loads
        }
    };
    eval_buckling_impl(
        ws,
        rho_phys,
        stiff_interp,
        stress_interp,
        base_loads,
        Some((nodal_delta_t, alpha)),
        fixed_dofs,
        cyclic,
        nev,
        agg,
        solver_opts,
        cache,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_buckling_impl(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    stiff_interp: StiffnessInterpolation,
    stress_interp: Option<StiffnessInterpolation>,
    loads: &[f64],
    thermal: Option<(&[f64], f64)>,
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    nev: usize,
    agg: BucklingAggregation,
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<BucklingEvalResult, String> {
    if rho_phys.len() != ws.n_elems {
        return Err(format!("rho_phys len {} != n_elems {}", rho_phys.len(), ws.n_elems));
    }
    if loads.len() != ws.ndof() {
        return Err(format!("loads len {} != ndof {}", loads.len(), ws.ndof()));
    }
    if nev == 0 {
        return Err("eval_buckling_unstructured requires nev >= 1".into());
    }
    if let BucklingAggregation::Ks { rho_ks, mu_ref } = agg {
        if !(rho_ks > 0.0 && rho_ks.is_finite()) {
            return Err("BucklingAggregation::Ks rho_ks must be > 0".into());
        }
        if let Some(r) = mu_ref
            && !(r > 0.0 && r.is_finite())
        {
            return Err("BucklingAggregation::Ks mu_ref must be > 0".into());
        }
    }

    let stress_law = stress_interp.unwrap_or(match stiff_interp {
        StiffnessInterpolation::Simp { p, e0, .. } => StiffnessInterpolation::Simp { p, e0, e_min: 0.0 },
        StiffnessInterpolation::Ramp { q, e0, .. } => StiffnessInterpolation::Ramp { q, e0, e_min: 0.0 },
    });

    let mut e_k = Vec::with_capacity(ws.n_elems);
    let mut de_k = Vec::with_capacity(ws.n_elems);
    let mut e_s = Vec::with_capacity(ws.n_elems);
    let mut de_s = Vec::with_capacity(ws.n_elems);
    for &r in rho_phys {
        let (ek, dek) = stiff_interp.eval(r);
        let (es, des) = stress_law.eval(r);
        e_k.push(ek);
        de_k.push(dek);
        e_s.push(es);
        de_s.push(des);
    }

    let red = CyclicStaticReduction::new(ws.n_nodes, ws.dpn, fixed_dofs, cyclic)?;
    let n_red = red.n_reduced;
    if n_red == 0 {
        return Err("all DOFs constrained; buckling system is empty".into());
    }

    let mut f_tot = loads.to_vec();
    let f_th_unit: Vec<Vec<f64>> = if let Some((nodal_dt, alpha)) = thermal {
        let nn = ws.n_elem_nodes;
        let units: Vec<Vec<f64>> = (0..ws.n_elems)
            .into_par_iter()
            .map(|ei| {
                let mut dte = vec![0.0; nn];
                ws.gather_elem_scalar(ei, nodal_dt, &mut dte);
                build_unit_thermal_load_elem(ws, ei, &dte, alpha)
            })
            .collect();
        for ei in 0..ws.n_elems {
            let ek = e_k[ei];
            if ek == 0.0 {
                continue;
            }
            let fe_s: Vec<f64> = units[ei].iter().map(|&v| ek * v).collect();
            ws.scatter_add_elem_u(ei, &fe_s, &mut f_tot);
        }
        units
    } else {
        Vec::new()
    };

    let (fac, rhs_reds) =
        assemble_and_factor_fixed_or_cyclic(ws, MatrixKind::Stiffness, &e_k, &[], &red, &[&f_tot], solver_opts, cache)?;
    let (q_u, solve_info) = fac.solve(&rhs_reds[0])?;
    let u_full = red.scatter(&q_u);

    let kg_unit: Vec<Vec<f64>> = (0..ws.n_elems)
        .into_par_iter()
        .map(|ei| {
            let mut ue = vec![0.0; ws.n_edof];
            ws.gather_elem_u(ei, &u_full, &mut ue);
            if let Some((nodal_dt, alpha)) = thermal {
                let mut dte = vec![0.0; ws.n_elem_nodes];
                ws.gather_elem_scalar(ei, nodal_dt, &mut dte);
                if ws.dim == 2 {
                    build_unit_geom_stiffness_2d(ws, ei, &ue, Some((&dte, alpha)))
                } else {
                    build_unit_geom_stiffness_3d(ws, ei, &ue, Some((&dte, alpha)))
                }
            } else if ws.dim == 2 {
                build_unit_geom_stiffness_2d(ws, ei, &ue, None)
            } else {
                build_unit_geom_stiffness_3d(ws, ei, &ue, None)
            }
        })
        .collect();

    let mut neg_kg_trips: Vec<(u32, u32, f64)> = Vec::with_capacity(ws.n_elems * ws.n_edof * ws.n_edof);
    for ei in 0..ws.n_elems {
        let es = e_s[ei];
        if es == 0.0 {
            continue;
        }
        let dofs = ws.elem_dofs(ei);
        let kg = &kg_unit[ei];
        for r in 0..ws.n_edof {
            let dr = dofs[r] as u32;
            for c in 0..ws.n_edof {
                let v = -es * kg[r * ws.n_edof + c];
                if v != 0.0 {
                    neg_kg_trips.push((dr, dofs[c] as u32, v));
                }
            }
        }
    }
    let neg_kg_red = red.restrict_triplets(&neg_kg_trips);

    let k_trips = ws.assemble_scaled_stiffness_triplets(&e_k);
    let k_red = red.restrict_triplets(&k_trips);

    let (mus, q_modes): (Vec<f64>, Vec<Vec<f64>>) = if n_red <= 300 {
        let mut a_dense = vec![vec![0.0; n_red]; n_red];
        for &(i, j, v) in &neg_kg_red {
            a_dense[i as usize][j as usize] += v;
        }
        let mut b_dense = vec![vec![0.0; n_red]; n_red];
        for &(i, j, v) in &k_red {
            b_dense[i as usize][j as usize] += v;
        }
        for i in 0..n_red {
            for j in (i + 1)..n_red {
                let aij = 0.5 * (a_dense[i][j] + a_dense[j][i]);
                let bij = 0.5 * (b_dense[i][j] + b_dense[j][i]);
                a_dense[i][j] = aij;
                a_dense[j][i] = aij;
                b_dense[i][j] = bij;
                b_dense[j][i] = bij;
            }
        }
        let (vals, vecs) = dense_gen_eig(&a_dense, &b_dense)?;
        let max_abs = vals.iter().fold(0.0_f64, |m, &v| m.max(v.abs())).max(1e-30);
        let mut out_m = Vec::new();
        let mut out_q = Vec::new();
        for (&val, vec) in vals.iter().zip(&vecs).rev() {
            if val > 1e-12 * max_abs {
                out_m.push(val);
                out_q.push(vec.clone());
                if out_m.len() == nev {
                    break;
                }
            }
        }
        (out_m, out_q)
    } else {
        let k_usize: Vec<(usize, usize, f64)> = k_red.iter().map(|&(i, j, v)| (i as usize, j as usize, v)).collect();
        let neg_kg_usize: Vec<(usize, usize, f64)> =
            neg_kg_red.iter().map(|&(i, j, v)| (i as usize, j as usize, v)).collect();
        let k_csr = CsrMatrix::<f64>::from_triplets(n_red, n_red, &k_usize)?;
        let neg_kg_csr = CsrMatrix::<f64>::from_triplets(n_red, n_red, &neg_kg_usize)?;

        let p = n_red.min((2 * nev + 8).max(16));
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(p);
        basis.push(q_u.clone());
        let mut rng: u64 = 0x517cc1b727220a95;
        for c in 1..p {
            let mut col = Vec::with_capacity(n_red);
            for _ in 0..n_red {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407 ^ (c as u64));
                let val = ((rng >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
                col.push(val);
            }
            basis.push(col);
        }
        k_orthonormalize(&k_csr, &mut basis);
        let mut p_eff = basis.len();
        if p_eff == 0 {
            return Err("buckling subspace basis vanished".into());
        }

        let mut shift = 0.0_f64;
        let mut z_cols = vec![vec![0.0; n_red]; p_eff];
        let mut final_vals = vec![0.0; p_eff];

        for it in 0..200 {
            for (j, qj) in basis.iter().enumerate() {
                neg_kg_csr.spmv(qj, &mut z_cols[j]);
            }
            let mut h_mat = vec![vec![0.0; p_eff]; p_eff];
            let mut g_mat = vec![vec![0.0; p_eff]; p_eff];
            for i in 0..p_eff {
                g_mat[i][i] = 1.0;
                for j in i..p_eff {
                    let hij = dot_slice(&basis[i], &z_cols[j]);
                    h_mat[i][j] = hij;
                    h_mat[j][i] = hij;
                }
            }
            let (vals, ritz_vecs) = dense_gen_eig(&h_mat, &g_mat)?;
            if vals[0] < -shift {
                shift = (-vals[0] * 1.25).max(1e-30);
            }

            // Rotate basis to descending eigenvalue order (largest positive mu first).
            let mut next_basis = Vec::with_capacity(p_eff);
            let mut desc_vals = Vec::with_capacity(p_eff);
            for c_rev in (0..p_eff).rev() {
                desc_vals.push(vals[c_rev]);
                let rv = &ritz_vecs[c_rev];
                let mut col = vec![0.0; n_red];
                for (r, &alpha) in rv.iter().enumerate() {
                    for (dst, &src) in col.iter_mut().zip(&basis[r]) {
                        *dst += alpha * src;
                    }
                }
                next_basis.push(col);
            }
            basis = next_basis;
            final_vals = desc_vals;

            // Check convergence on top positive modes via K^{-1}(-K_G) q_r vs mu_r q_r
            if it >= 2 {
                let n_chk = nev.min(p_eff);
                let mut chk_rhs = Vec::with_capacity(n_chk);
                for r in 0..n_chk {
                    let mut rhs = vec![0.0; n_red];
                    neg_kg_csr.spmv(&basis[r], &mut rhs);
                    chk_rhs.push(rhs);
                }
                let (w_cols, _) = fac.solve_multi(&chk_rhs)?;
                let mut max_rel = 0.0_f64;
                let mut kv = vec![0.0; n_red];
                for r in 0..n_chk {
                    if final_vals[r] <= 0.0 {
                        break;
                    }
                    let diff: Vec<f64> =
                        w_cols[r].iter().zip(&basis[r]).map(|(&wi, &qi)| wi - final_vals[r] * qi).collect();
                    k_csr.spmv(&diff, &mut kv);
                    let err_k = dot_slice(&diff, &kv).max(0.0).sqrt();
                    let rel = err_k / final_vals[r].abs().max(1e-30);
                    max_rel = max_rel.max(rel);
                }
                if max_rel < 1e-8 {
                    break;
                }
            }

            for (j, qj) in basis.iter().enumerate() {
                neg_kg_csr.spmv(qj, &mut z_cols[j]);
            }
            let (mut y_cols, _) = fac.solve_multi(&z_cols)?;
            if shift > 0.0 {
                for (yj, qj) in y_cols.iter_mut().zip(&basis) {
                    for (yi, &qi) in yj.iter_mut().zip(qj) {
                        *yi += shift * qi;
                    }
                }
            }
            k_orthonormalize(&k_csr, &mut y_cols);
            if y_cols.len() < p_eff {
                while y_cols.len() < p_eff {
                    let mut col = Vec::with_capacity(n_red);
                    for _ in 0..n_red {
                        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let val = ((rng >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
                        col.push(val);
                    }
                    y_cols.push(col);
                }
                k_orthonormalize(&k_csr, &mut y_cols);
            }
            if y_cols.is_empty() {
                break;
            }
            p_eff = y_cols.len();
            z_cols.resize(p_eff, vec![0.0; n_red]);
            basis = y_cols;
        }

        let max_abs = final_vals.iter().fold(0.0_f64, |m, &v| m.max(v.abs())).max(1e-30);
        let mut out_m = Vec::new();
        let mut out_q = Vec::new();
        for (&val, vec) in final_vals.iter().zip(&basis) {
            if val > 1e-12 * max_abs {
                out_m.push(val);
                out_q.push(vec.clone());
                if out_m.len() == nev {
                    break;
                }
            }
        }
        (out_m, out_q)
    };

    if mus.is_empty() {
        return Err("no compressive buckling modes found (all eigenvalues <= 0)".into());
    }
    let m_act = mus.len();
    let load_factors: Vec<f64> = mus.iter().map(|&m| 1.0 / m).collect();
    let mode_shapes: Vec<Vec<f64>> = q_modes.iter().map(|q| red.scatter_adjoint(q)).collect();

    let (ks_mu, mut d_ksmu_d_mu) = match agg {
        BucklingAggregation::MinMode => {
            let mut w = vec![0.0; m_act];
            w[0] = 1.0;
            (mus[0], w)
        }
        BucklingAggregation::Ks { rho_ks, mu_ref } => {
            let auto_ref = mu_ref.is_none();
            let ref_val = mu_ref.unwrap_or(mus[0]).max(1e-30);
            let scaled: Vec<f64> = mus.iter().map(|&m| m / ref_val).collect();
            let (ks_val, mut w) = ks_upper_and_weights(&scaled, rho_ks, 1.0);
            let ks_mu = ks_val * ref_val;
            if auto_ref {
                let w_dot_mu: f64 = w.iter().zip(&mus).map(|(wi, mi)| wi * mi).sum();
                w[0] += (ks_mu - w_dot_mu) / mus[0].max(1e-30);
            }
            (ks_mu, w)
        }
    };
    let agg_load_factor = 1.0 / ks_mu;
    for wi in &mut d_ksmu_d_mu {
        *wi *= -(1.0 / (ks_mu * ks_mu));
    }

    let mut d_agg_d_rho = vec![0.0; ws.n_elems];
    let mut g_u = vec![0.0; ws.ndof()];
    let d2 = if ws.dim == 2 { unit_constitutive_2d(ws.nu, ws.plane) } else { [[0.0; 3]; 3] };
    let d3 = if ws.dim == 3 { unit_constitutive_3d(ws.nu) } else { [[0.0; 6]; 6] };

    for k in 0..m_act {
        let ak = d_ksmu_d_mu[k];
        if ak == 0.0 {
            continue;
        }
        let phi_k = &mode_shapes[k];
        let mu_k = mus[k];
        let mut pe = vec![0.0; ws.n_edof];
        let mut fe_u = vec![0.0; ws.n_edof];
        for ei in 0..ws.n_elems {
            ws.gather_elem_u(ei, phi_k, &mut pe);
            let p_kg_p = quad_dot_sym(&kg_unit[ei], &pe, &pe);
            let p_k_p = quad_dot_sym(&ws.ke_unit[ei], &pe, &pe);
            d_agg_d_rho[ei] += ak * (-de_s[ei] * p_kg_p - mu_k * de_k[ei] * p_k_p);

            if e_s[ei] == 0.0 {
                continue;
            }
            fe_u.fill(0.0);
            let scale_es = -ak * e_s[ei];
            let ned = ws.n_edof;
            let nn = ws.n_elem_nodes;
            if ws.dim == 2 {
                for (q, bmat) in ws.gp_b[ei].iter().enumerate() {
                    let w = ws.gp_weights[ei][q];
                    let (mut dx_x, mut dx_y, mut dy_x, mut dy_y) = (0.0, 0.0, 0.0, 0.0);
                    for a in 0..nn {
                        let gx = bmat[2 * a];
                        let gy = bmat[ned + 2 * a + 1];
                        let px = pe[2 * a];
                        let py = pe[2 * a + 1];
                        dx_x += gx * px;
                        dx_y += gy * px;
                        dy_x += gx * py;
                        dy_y += gy * py;
                    }
                    let a_v = [dx_x * dx_x + dy_x * dy_x, dx_y * dx_y + dy_y * dy_y, 2.0 * (dx_x * dx_y + dy_x * dy_y)];
                    let mut d_a = [0.0; 3];
                    for r in 0..3 {
                        d_a[r] = d2[r][0] * a_v[0] + d2[r][1] * a_v[1] + d2[r][2] * a_v[2];
                    }
                    let wt = w * scale_es;
                    for j in 0..ned {
                        fe_u[j] += wt * (bmat[j] * d_a[0] + bmat[ned + j] * d_a[1] + bmat[2 * ned + j] * d_a[2]);
                    }
                }
            } else {
                for (q, bmat) in ws.gp_b[ei].iter().enumerate() {
                    let w = ws.gp_weights[ei][q];
                    let mut grad_p = [[0.0; 3]; 3];
                    for a in 0..nn {
                        let gx = bmat[3 * a];
                        let gy = bmat[ned + 3 * a + 1];
                        let gz = bmat[2 * ned + 3 * a + 2];
                        for c in 0..3 {
                            let pc = pe[3 * a + c];
                            grad_p[c][0] += gx * pc;
                            grad_p[c][1] += gy * pc;
                            grad_p[c][2] += gz * pc;
                        }
                    }
                    let mut a_ten = [[0.0; 3]; 3];
                    for r in 0..3 {
                        for s in r..3 {
                            let sum: f64 = (0..3).map(|c| grad_p[c][r] * grad_p[c][s]).sum();
                            a_ten[r][s] = sum;
                            a_ten[s][r] = sum;
                        }
                    }
                    let a_v = [
                        a_ten[0][0],
                        a_ten[1][1],
                        a_ten[2][2],
                        2.0 * a_ten[1][2],
                        2.0 * a_ten[2][0],
                        2.0 * a_ten[0][1],
                    ];
                    let mut d_a = [0.0; 6];
                    for r in 0..6 {
                        let mut s = 0.0;
                        for c in 0..6 {
                            s += d3[r][c] * a_v[c];
                        }
                        d_a[r] = s;
                    }
                    let wt = w * scale_es;
                    for j in 0..ned {
                        let mut s = 0.0;
                        for r in 0..6 {
                            s += bmat[r * ned + j] * d_a[r];
                        }
                        fe_u[j] += wt * s;
                    }
                }
            }
            ws.scatter_add_elem_u(ei, &fe_u, &mut g_u);
        }
    }

    let g_u_red = red.project_vector(&g_u);
    let (lam_b_red, _) = fac.solve(&g_u_red)?;
    let lam_b = red.scatter_adjoint(&lam_b_red);

    let mut ue = vec![0.0; ws.n_edof];
    let mut le = vec![0.0; ws.n_edof];
    for ei in 0..ws.n_elems {
        if de_k[ei] == 0.0 {
            continue;
        }
        ws.gather_elem_u(ei, &u_full, &mut ue);
        ws.gather_elem_u(ei, &lam_b, &mut le);
        let l_fth = if !f_th_unit.is_empty() { dot_slice(&le, &f_th_unit[ei]) } else { 0.0 };
        d_agg_d_rho[ei] -= de_k[ei] * (quad_dot_sym(&ws.ke_unit[ei], &le, &ue) - l_fth);
    }

    Ok(BucklingEvalResult {
        displacements: u_full,
        load_factors,
        mode_shapes,
        agg_load_factor,
        d_agg_d_rho,
        solve_info,
    })
}
