//! Unstructured compliance, qp-relaxed KS/P-norm von Mises stress, compliant mechanisms, and modal adjoints.

use std::f64::consts::PI;

use rayon::prelude::*;

use crate::pde::eigen::sym_eigs;
use crate::pde::solid::cyclic::CyclicSymmetry;
use crate::pde::sparse::CsrMatrix;

use super::solver::{
    CyclicStaticReduction, FactorizedSpd, FixedCscPattern, FixedCscPatternKey, LinearSolveSummary, MassInterpolation,
    MatrixKind, SolidSolverCache, SolidSolverOptions, StiffnessInterpolation, StressAggregation,
};
use super::workspace::{
    SolidFemWorkspace, ks_lower_and_weights, ks_upper_and_weights, pnorm_and_weights, quad_dot_sym,
    unit_constitutive_2d, unit_constitutive_3d, von_mises_sq_and_grad,
};

// =================================================================================================
// 5A. Multi-Load Compliance + Exact Self-Adjoint Sensitivity
// =================================================================================================

/// Single load case for multi-load compliance evaluation.
#[derive(Clone, Copy, Debug)]
pub struct LoadCase<'a> {
    pub forces: &'a [f64],
    pub weight: f64,
}

/// Output of [`eval_compliance_unstructured`].
#[derive(Clone, Debug)]
pub struct ComplianceResult {
    pub compliance: f64,
    pub case_compliances: Vec<f64>,
    pub displacements: Vec<Vec<f64>>,
    /// Exact self-adjoint derivative $\partial c / \partial E_e$ [J / Pa].
    pub d_compliance_de: Vec<f64>,
    pub solve_info: LinearSolveSummary,
}

pub(super) fn assemble_and_factor_fixed_or_cyclic(
    ws: &SolidFemWorkspace,
    kind: MatrixKind,
    elem_scales: &[f64],
    extra_trips: &[(u32, u32, f64)],
    red: &CyclicStaticReduction,
    rhs_vectors: &[&[f64]],
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<(FactorizedSpd, Vec<Vec<f64>>), String> {
    if red.n_reduced == 0 {
        return Ok((FactorizedSpd::Empty, vec![vec![]; rhs_vectors.len()]));
    }
    let (unit_mats, dpn, stride_1d, ndof) = match kind {
        MatrixKind::Stiffness => (&ws.ke_unit, ws.dpn, ws.n_edof, ws.ndof()),
        MatrixKind::Thermal => {
            if ws.kt_unit.iter().all(|v| v.is_empty()) {
                return Err("thermal evaluation requires SolidFemWorkspace built with thermal operators".into());
            }
            (&ws.kt_unit, 1usize, ws.n_elem_nodes, ws.n_nodes)
        }
    };

    if red.pure_dirichlet {
        let extra_key: Vec<(u32, u32, u64)> =
            extra_trips.iter().filter(|&&(_, _, v)| v != 0.0).map(|&(i, j, v)| (i, j, v.to_bits())).collect();

        let slot = match kind {
            MatrixKind::Stiffness => &mut cache.stiffness_pattern,
            MatrixKind::Thermal => &mut cache.thermal_pattern,
        };
        let needs_build = !matches!(
            slot.as_ref(),
            Some(pat)
                if pat.key.kind == kind
                    && pat.key.n_nodes == ws.n_nodes
                    && pat.key.n_elems == ws.n_elems
                    && pat.key.dpn == dpn
                    && pat.key.stride_1d == stride_1d
                    && pat.key.elems_hash == ws.elems_hash
                    && pat.key.n_reduced == red.n_reduced
                    && pat.key.dof_to_red == red.dof_to_red
                    && pat.key.extra_trips == extra_key
        );
        if needs_build {
            let key = FixedCscPatternKey {
                kind,
                n_nodes: ws.n_nodes,
                n_elems: ws.n_elems,
                dpn,
                stride_1d,
                elems_hash: ws.elems_hash,
                n_reduced: red.n_reduced,
                dof_to_red: red.dof_to_red.clone(),
                extra_trips: extra_key,
            };
            *slot = Some(FixedCscPattern::build(key, ws, red, extra_trips)?);
        }
        let pat = slot.as_mut().unwrap();
        pat.assemble_into(unit_mats, elem_scales);

        let rhs_list: Vec<Vec<f64>> = if red.zero_u_fixed {
            rhs_vectors.iter().map(|f| red.project_vector(f)).collect()
        } else {
            let mut k_u0 = vec![0.0; ndof];
            let mut ue0 = vec![0.0; stride_1d];
            let mut fe0 = vec![0.0; stride_1d];
            for ei in 0..ws.n_elems {
                let u_mat = &unit_mats[ei];
                if u_mat.is_empty() {
                    continue;
                }
                let mut any_nz = false;
                if kind == MatrixKind::Stiffness {
                    let mut p = 0;
                    for &nd in &ws.elems[ei] {
                        let base = nd as usize * ws.dpn;
                        for c in 0..ws.dpn {
                            let d = base + c;
                            let v = if red.is_fixed[d] { red.u_fixed[d] } else { 0.0 };
                            if v != 0.0 {
                                any_nz = true;
                            }
                            ue0[p] = v;
                            p += 1;
                        }
                    }
                } else {
                    for (a, &nd) in ws.elems[ei].iter().enumerate() {
                        let d = nd as usize;
                        let v = if red.is_fixed[d] { red.u_fixed[d] } else { 0.0 };
                        if v != 0.0 {
                            any_nz = true;
                        }
                        ue0[a] = v;
                    }
                }
                if !any_nz {
                    continue;
                }
                let s_e = elem_scales[ei];
                for r in 0..stride_1d {
                    let row = &u_mat[r * stride_1d..(r + 1) * stride_1d];
                    let mut sum = 0.0;
                    for c in 0..stride_1d {
                        sum += row[c] * ue0[c];
                    }
                    fe0[r] = s_e * sum;
                }
                if kind == MatrixKind::Stiffness {
                    ws.scatter_add_elem_u(ei, &fe0, &mut k_u0);
                } else {
                    for (a, &nd) in ws.elems[ei].iter().enumerate() {
                        k_u0[nd as usize] += fe0[a];
                    }
                }
            }
            for &(i, j, v) in extra_trips {
                let ju = j as usize;
                if red.is_fixed[ju] && red.u_fixed[ju] != 0.0 {
                    k_u0[i as usize] += v * red.u_fixed[ju];
                }
            }
            let mut f_eff = vec![0.0; ndof];
            rhs_vectors
                .iter()
                .map(|f| {
                    for d in 0..ndof {
                        f_eff[d] = f[d] - k_u0[d];
                    }
                    red.project_vector(&f_eff)
                })
                .collect()
        };

        let rbm_src = (dpn > 1).then_some((red, ws.nodes.as_slice()));
        let fac = FactorizedSpd::build_from_pattern(pat, dpn, rbm_src, solver_opts)?;
        return Ok((fac, rhs_list));
    }

    let mut trips = match kind {
        MatrixKind::Stiffness => ws.assemble_scaled_stiffness_triplets(elem_scales),
        MatrixKind::Thermal => ws.assemble_scaled_conductivity_triplets(elem_scales),
    };
    if !extra_trips.is_empty() {
        trips.extend_from_slice(extra_trips);
    }
    let k_red = red.restrict_triplets(&trips);
    let rhs_list: Vec<Vec<f64>> = if red.zero_u_fixed {
        rhs_vectors.iter().map(|f| red.project_vector(f)).collect()
    } else {
        rhs_vectors.iter().map(|f| red.lifted_rhs(&trips, f)).collect()
    };
    let rbm_src = (dpn > 1).then_some((red, ws.nodes.as_slice()));
    let fac = FactorizedSpd::build(red.n_reduced, &k_red, dpn, rbm_src, solver_opts, cache)?;
    Ok((fac, rhs_list))
}

/// Evaluates multi-load-case weighted structural compliance $c = \sum_l w_l \mathbf{f}_l^T \mathbf{u}_l$
/// and exact discrete sensitivity $\partial c / \partial E_e = -\sum_l w_l \boldsymbol{\lambda}_{l,e}^T \hat{\mathbf{K}}_e \mathbf{u}_{l,e}$
/// (using the self-adjoint shortcut $\boldsymbol{\lambda}_l = \mathbf{u}_l$ when all Dirichlet
/// displacements are zero, and solving separate adjoints $\mathbf{K}_r \boldsymbol{\lambda}_{r,l} = \mathbf{T}^T \mathbf{f}_l$
/// when any prescribed Dirichlet displacement is nonzero).
pub fn eval_compliance_unstructured(
    ws: &SolidFemWorkspace,
    elem_moduli: &[f64],
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    load_cases: &[LoadCase<'_>],
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<ComplianceResult, String> {
    if elem_moduli.len() != ws.n_elems {
        return Err(format!("elem_moduli length {} != n_elems {}", elem_moduli.len(), ws.n_elems));
    }
    if load_cases.is_empty() {
        return Err("eval_compliance_unstructured requires at least one load case".into());
    }
    let ndof = ws.ndof();
    for (li, lc) in load_cases.iter().enumerate() {
        if lc.forces.len() != ndof {
            return Err(format!("load case {li} length {} != ndof {ndof}", lc.forces.len()));
        }
    }

    let red = CyclicStaticReduction::new(ws.n_nodes, ws.dpn, fixed_dofs, cyclic)?;
    let f_refs: Vec<&[f64]> = load_cases.iter().map(|lc| lc.forces).collect();
    let (fac, rhs_list) = assemble_and_factor_fixed_or_cyclic(
        ws,
        MatrixKind::Stiffness,
        elem_moduli,
        &[],
        &red,
        &f_refs,
        solver_opts,
        cache,
    )?;
    let (q_list, mut solve_info) = fac.solve_multi(&rhs_list)?;

    let mut displacements = Vec::with_capacity(load_cases.len());
    let mut case_compliances = Vec::with_capacity(load_cases.len());
    let mut total_c = 0.0;
    for (lc, q) in load_cases.iter().zip(&q_list) {
        let u = red.scatter(q);
        let c_l: f64 = lc.forces.iter().zip(&u).map(|(f, ui)| f * ui).sum();
        case_compliances.push(c_l);
        total_c += lc.weight * c_l;
        displacements.push(u);
    }

    let adjoints_opt = if red.zero_u_fixed {
        None
    } else {
        let adj_rhs: Vec<Vec<f64>> = load_cases.iter().map(|lc| red.project_vector(lc.forces)).collect();
        let (adj_q_list, adj_info) = fac.solve_multi(&adj_rhs)?;
        solve_info.iterations += adj_info.iterations;
        solve_info.relative_residual = solve_info.relative_residual.max(adj_info.relative_residual);
        Some(adj_q_list.iter().map(|qa| red.scatter_adjoint(qa)).collect::<Vec<_>>())
    };

    let d_compliance_de: Vec<f64> = (0..ws.n_elems)
        .into_par_iter()
        .map(|ei| {
            let mut ue = vec![0.0; ws.n_edof];
            let mut le = vec![0.0; ws.n_edof];
            let ke = &ws.ke_unit[ei];
            let mut sum = 0.0;
            match &adjoints_opt {
                None => {
                    for (lc, u) in load_cases.iter().zip(&displacements) {
                        ws.gather_elem_u(ei, u, &mut ue);
                        sum -= lc.weight * quad_dot_sym(ke, &ue, &ue);
                    }
                }
                Some(adjs) => {
                    for ((lc, u), lam) in load_cases.iter().zip(&displacements).zip(adjs) {
                        ws.gather_elem_u(ei, u, &mut ue);
                        ws.gather_elem_u(ei, lam, &mut le);
                        sum -= lc.weight * quad_dot_sym(ke, &le, &ue);
                    }
                }
            }
            sum
        })
        .collect();

    Ok(ComplianceResult { compliance: total_c, case_compliances, displacements, d_compliance_de, solve_info })
}

/// Convenience wrapper applying [`StiffnessInterpolation`] chain rule to return `(ComplianceResult, d_c_d_rho)`.
pub fn eval_compliance_density(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    interp: StiffnessInterpolation,
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    load_cases: &[LoadCase<'_>],
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<(ComplianceResult, Vec<f64>), String> {
    if rho_phys.len() != ws.n_elems {
        return Err(format!("rho_phys length {} != n_elems {}", rho_phys.len(), ws.n_elems));
    }
    let mut moduli = Vec::with_capacity(ws.n_elems);
    let mut dmod = Vec::with_capacity(ws.n_elems);
    for &r in rho_phys {
        let (e, de) = interp.eval(r);
        moduli.push(e);
        dmod.push(de);
    }
    let res = eval_compliance_unstructured(ws, &moduli, fixed_dofs, cyclic, load_cases, solver_opts, cache)?;
    let dc_drho: Vec<f64> = res.d_compliance_de.iter().zip(&dmod).map(|(dc_de, de)| dc_de * de).collect();
    Ok((res, dc_drho))
}

// =================================================================================================
// 5B. qp-Relaxed KS / P-Norm von Mises Stress + Exact Discrete Adjoint
// =================================================================================================

/// Output of [`eval_ks_stress_unstructured`].
#[derive(Clone, Debug)]
pub struct StressEvalResult {
    pub aggregated_stress_pa: f64,
    pub max_stress_pa: f64,
    /// Peak $qp$-relaxed von Mises stress per element [Pa].
    pub elem_von_mises_pa: Vec<f64>,
    pub displacements: Vec<f64>,
    /// Exact discrete adjoint derivative $d\sigma_{\text{agg}} / d\bar{\rho}_e$ [Pa].
    pub d_stress_d_rho: Vec<f64>,
    pub solve_info: LinearSolveSummary,
}

/// Combined output of [`eval_compliance_and_ks_stress_unstructured`].
#[derive(Clone, Debug)]
pub struct ComplianceAndStressResult {
    pub compliance: f64,
    pub aggregated_stress_pa: f64,
    pub max_stress_pa: f64,
    /// Peak $qp$-relaxed von Mises stress per element [Pa].
    pub elem_von_mises_pa: Vec<f64>,
    pub displacements: Vec<f64>,
    /// Exact compliance sensitivity $dc / d\bar{\rho}_e$ [J] (empty when `need_grads == false`).
    pub d_compliance_d_rho: Vec<f64>,
    /// Exact discrete adjoint derivative $d\sigma_{\text{agg}} / d\bar{\rho}_e$ [Pa] (empty when `need_grads == false`).
    pub d_stress_d_rho: Vec<f64>,
    pub solve_info: LinearSolveSummary,
}

fn eval_compliance_and_ks_stress_impl(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    interp: StiffnessInterpolation,
    q_stress: f64,
    agg: StressAggregation,
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    loads: &[f64],
    need_compliance_grad: bool,
    need_grads: bool,
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<ComplianceAndStressResult, String> {
    if rho_phys.len() != ws.n_elems {
        return Err(format!("rho_phys length {} != n_elems {}", rho_phys.len(), ws.n_elems));
    }
    let ndof = ws.ndof();
    if loads.len() != ndof {
        return Err(format!("loads length {} != ndof {ndof}", loads.len()));
    }
    let e0_ref = match interp {
        StiffnessInterpolation::Simp { e0, .. } | StiffnessInterpolation::Ramp { e0, .. } => e0,
    };

    let mut moduli = Vec::with_capacity(ws.n_elems);
    let mut dmod = if need_grads { Vec::with_capacity(ws.n_elems) } else { Vec::new() };
    for &r in rho_phys {
        let (e, de) = interp.eval(r);
        moduli.push(e);
        if need_grads {
            dmod.push(de);
        }
    }

    let red = CyclicStaticReduction::new(ws.n_nodes, ws.dpn, fixed_dofs, cyclic)?;
    let (fac, rhs_list) = assemble_and_factor_fixed_or_cyclic(
        ws,
        MatrixKind::Stiffness,
        &moduli,
        &[],
        &red,
        &[loads],
        solver_opts,
        cache,
    )?;
    let (q, info_fwd) = fac.solve(&rhs_list[0])?;
    let u = red.scatter(&q);
    let compliance: f64 = loads.iter().zip(&u).map(|(f, ui)| f * ui).sum();

    let eps0 = 1e-12;
    let plane_opt = (ws.dim == 2).then_some(ws.plane);

    struct GpStressSample {
        sig0: [f64; 6],
        svm0: f64,
        eta: f64,
        d_eta: f64,
    }
    let mut gp_samples: Vec<Vec<GpStressSample>> = if need_grads { Vec::with_capacity(ws.n_elems) } else { Vec::new() };
    let mut all_stilde = Vec::new();
    let need_vols = matches!(agg, StressAggregation::PNorm { volume_weighted: true, .. });
    let mut all_vols = Vec::new();
    let mut elem_von_mises_pa = vec![0.0; ws.n_elems];
    let mut max_stress_pa = 0.0_f64;
    let mut ue = vec![0.0; ws.n_edof];

    for ei in 0..ws.n_elems {
        let r = rho_phys[ei].clamp(0.0, 1.0);
        let (eta, d_eta) = qp_relax_factor(r, q_stress);
        ws.gather_elem_u(ei, &u, &mut ue);
        let n_gp = ws.gp_b[ei].len();
        let mut e_samples = if need_grads { Vec::with_capacity(n_gp) } else { Vec::new() };
        let mut elem_max = 0.0_f64;
        for (q_idx, bmat) in ws.gp_b[ei].iter().enumerate() {
            let sig0 = ws.eval_stress_voigt_with_b(bmat, &ue, e0_ref);
            let (s2, _) = von_mises_sq_and_grad(&sig0, ws.nu, plane_opt);
            let svm0 = (s2 + eps0 * eps0).sqrt();
            let stilde = eta * svm0;
            elem_max = elem_max.max(stilde);
            max_stress_pa = max_stress_pa.max(stilde);
            all_stilde.push(stilde);
            if need_vols {
                all_vols.push(ws.gp_weights[ei][q_idx]);
            }
            if need_grads {
                e_samples.push(GpStressSample { sig0, svm0, eta, d_eta });
            }
        }
        elem_von_mises_pa[ei] = elem_max;
        if need_grads {
            gp_samples.push(e_samples);
        }
    }

    let (aggregated_stress_pa, gp_weights_agg) = match agg {
        StressAggregation::Ks { rho_ks, sigma_ref } => ks_upper_and_weights(&all_stilde, rho_ks, sigma_ref),
        StressAggregation::PNorm { p_norm, volume_weighted } => {
            let w_slice = volume_weighted.then_some(all_vols.as_slice());
            pnorm_and_weights(&all_stilde, w_slice, p_norm)
        }
    };

    if !need_grads {
        return Ok(ComplianceAndStressResult {
            compliance,
            aggregated_stress_pa,
            max_stress_pa,
            elem_von_mises_pa,
            displacements: u,
            d_compliance_d_rho: Vec::new(),
            d_stress_d_rho: Vec::new(),
            solve_info: info_fwd,
        });
    }

    let mut f_adj = vec![0.0; ndof];
    let mut d_explicit = vec![0.0; ws.n_elems];
    let mut gp_cursor = 0usize;
    let d2 = unit_constitutive_2d(ws.nu, ws.plane);
    let d3 = unit_constitutive_3d(ws.nu);
    let mut fe_adj = vec![0.0; ws.n_edof];

    for ei in 0..ws.n_elems {
        fe_adj.fill(0.0);
        for (q_idx, sample) in gp_samples[ei].iter().enumerate() {
            let w = gp_weights_agg[gp_cursor];
            gp_cursor += 1;
            d_explicit[ei] += w * sample.d_eta * sample.svm0;
            if w == 0.0 || sample.eta == 0.0 || sample.svm0 <= eps0 * 1.0001 {
                continue;
            }
            let (_, vs) = von_mises_sq_and_grad(&sample.sig0, ws.nu, plane_opt);
            let mut dt_vs = [0.0; 6];
            if ws.dim == 2 {
                for c in 0..3 {
                    dt_vs[c] = e0_ref * (d2[0][c] * vs[0] + d2[1][c] * vs[1] + d2[2][c] * vs[2]) / sample.svm0;
                }
            } else {
                for c in 0..6 {
                    let mut sum = 0.0;
                    for r in 0..6 {
                        sum += d3[r][c] * vs[r];
                    }
                    dt_vs[c] = e0_ref * sum / sample.svm0;
                }
            }
            let scale = w * sample.eta;
            let bmat = &ws.gp_b[ei][q_idx];
            for j in 0..ws.n_edof {
                let mut sum = 0.0;
                for r in 0..ws.n_voigt {
                    sum += bmat[r * ws.n_edof + j] * dt_vs[r];
                }
                fe_adj[j] += scale * sum;
            }
        }
        ws.scatter_add_elem_u(ei, &fe_adj, &mut f_adj);
    }

    let rhs_adj_stress = red.project_vector(&f_adj);
    let (lam_stress, lam_comp_opt, info_adj) = if need_compliance_grad && !red.zero_u_fixed {
        let rhs_adj_comp = red.project_vector(loads);
        let (sols, info_a) = fac.solve_multi(&[rhs_adj_stress, rhs_adj_comp])?;
        (red.scatter_adjoint(&sols[0]), Some(red.scatter_adjoint(&sols[1])), info_a)
    } else {
        let (q_adj, info_a) = fac.solve(&rhs_adj_stress)?;
        (red.scatter_adjoint(&q_adj), None, info_a)
    };

    let d_stress_d_rho: Vec<f64> = (0..ws.n_elems)
        .into_par_iter()
        .map(|ei| {
            let mut ue_l = vec![0.0; ws.n_edof];
            let mut le_l = vec![0.0; ws.n_edof];
            ws.gather_elem_u(ei, &u, &mut ue_l);
            ws.gather_elem_u(ei, &lam_stress, &mut le_l);
            let implicit = -dmod[ei] * quad_dot_sym(&ws.ke_unit[ei], &le_l, &ue_l);
            d_explicit[ei] + implicit
        })
        .collect();

    let d_compliance_d_rho = if need_compliance_grad {
        (0..ws.n_elems)
            .into_par_iter()
            .map(|ei| {
                let mut ue_l = vec![0.0; ws.n_edof];
                ws.gather_elem_u(ei, &u, &mut ue_l);
                let uku = match &lam_comp_opt {
                    None => quad_dot_sym(&ws.ke_unit[ei], &ue_l, &ue_l),
                    Some(lam_c) => {
                        let mut le_l = vec![0.0; ws.n_edof];
                        ws.gather_elem_u(ei, lam_c, &mut le_l);
                        quad_dot_sym(&ws.ke_unit[ei], &le_l, &ue_l)
                    }
                };
                -dmod[ei] * uku
            })
            .collect()
    } else {
        Vec::new()
    };

    Ok(ComplianceAndStressResult {
        compliance,
        aggregated_stress_pa,
        max_stress_pa,
        elem_von_mises_pa,
        displacements: u,
        d_compliance_d_rho,
        d_stress_d_rho,
        solve_info: LinearSolveSummary {
            backend: info_fwd.backend,
            iterations: info_fwd.iterations + info_adj.iterations,
            relative_residual: info_fwd.relative_residual.max(info_adj.relative_residual),
        },
    })
}

/// Evaluates $qp$-relaxed von Mises stress $\tilde{\sigma}_{e,q} = \eta(\bar{\rho}_e) \sigma_{\text{vM},0,e,q}$
/// with smooth overflow-safe KS or $P$-norm aggregation and exact discrete adjoint
/// $\mathbf{K}^T\boldsymbol{\lambda} = (\partial\sigma_{\text{agg}}/\partial\mathbf{u})^T$.
pub fn eval_ks_stress_unstructured(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    interp: StiffnessInterpolation,
    q_stress: f64,
    agg: StressAggregation,
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    loads: &[f64],
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<StressEvalResult, String> {
    let res = eval_compliance_and_ks_stress_impl(
        ws,
        rho_phys,
        interp,
        q_stress,
        agg,
        fixed_dofs,
        cyclic,
        loads,
        false,
        true,
        solver_opts,
        cache,
    )?;
    Ok(StressEvalResult {
        aggregated_stress_pa: res.aggregated_stress_pa,
        max_stress_pa: res.max_stress_pa,
        elem_von_mises_pa: res.elem_von_mises_pa,
        displacements: res.displacements,
        d_stress_d_rho: res.d_stress_d_rho,
        solve_info: res.solve_info,
    })
}

/// Evaluates structural compliance and $qp$-relaxed KS/$P$-norm von Mises stress from a single
/// stiffness assembly, factorization, and forward displacement solve, optionally computing both
/// exact discrete sensitivities when `need_grads == true`.
pub fn eval_compliance_and_ks_stress_unstructured(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    interp: StiffnessInterpolation,
    q_stress: f64,
    agg: StressAggregation,
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    loads: &[f64],
    need_grads: bool,
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<ComplianceAndStressResult, String> {
    eval_compliance_and_ks_stress_impl(
        ws,
        rho_phys,
        interp,
        q_stress,
        agg,
        fixed_dofs,
        cyclic,
        loads,
        true,
        need_grads,
        solver_opts,
        cache,
    )
}

#[inline]
pub(super) fn qp_relax_factor(rho: f64, q_s: f64) -> (f64, f64) {
    const DELTA: f64 = 1e-4;
    let r = rho.clamp(0.0, 1.0);
    if q_s == 0.0 {
        return (1.0, 0.0);
    }
    if q_s > 0.0 && q_s < 1.0 {
        let d_q = DELTA.powf(q_s);
        let denom = (1.0 + DELTA).powf(q_s) - d_q;
        let val = ((r + DELTA).powf(q_s) - d_q) / denom;
        let deriv = q_s * (r + DELTA).powf(q_s - 1.0) / denom;
        return (val, deriv);
    }
    if r <= 0.0 {
        return (0.0, 0.0);
    }
    if (q_s - 1.0).abs() < 1e-15 { (r, 1.0) } else { (r.powf(q_s), q_s * r.powf(q_s - 1.0)) }
}

// =================================================================================================
// 5C. Compliant Mechanisms + Exact Discrete Adjoint
// =================================================================================================

/// Input/output port spring stiffness added to the stiffness diagonal at `dof` [N/m].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortSpring {
    pub dof: usize,
    pub stiffness: f64,
}

/// Output of [`eval_compliant_mechanism_unstructured`].
#[derive(Clone, Debug)]
pub struct MechanismEvalResult {
    /// Output port displacement $u_{\text{out}} = \mathbf{L}^T \mathbf{u}$ [m].
    pub u_out: f64,
    pub input_compliance: f64,
    pub displacements: Vec<f64>,
    pub adjoint: Vec<f64>,
    /// Exact discrete adjoint derivative $\partial u_{\text{out}} / \partial E_e = -\boldsymbol{\lambda}_e^T \hat{\mathbf{K}}_e \mathbf{u}_e$.
    pub d_u_out_d_e: Vec<f64>,
    pub solve_info: LinearSolveSummary,
}

/// Evaluates compliant mechanism output displacement $u_{\text{out}} = \mathbf{L}^T\mathbf{u}$
/// with port spring stiffnesses $(k_{\text{in}}, k_{\text{out}})$ and exact adjoint sensitivity.
pub fn eval_compliant_mechanism_unstructured(
    ws: &SolidFemWorkspace,
    elem_moduli: &[f64],
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    input_loads: &[f64],
    output_extract: &[f64],
    port_springs: &[PortSpring],
    solver_opts: &SolidSolverOptions,
    cache: &mut SolidSolverCache,
) -> Result<MechanismEvalResult, String> {
    let ndof = ws.ndof();
    if elem_moduli.len() != ws.n_elems {
        return Err(format!("elem_moduli length {} != n_elems {}", elem_moduli.len(), ws.n_elems));
    }
    if input_loads.len() != ndof || output_extract.len() != ndof {
        return Err("input_loads and output_extract lengths must equal ndof".into());
    }

    let mut extra_trips = Vec::with_capacity(port_springs.len());
    for ps in port_springs {
        if ps.dof >= ndof {
            return Err(format!("port spring DOF {} out of range (ndof = {ndof})", ps.dof));
        }
        if ps.stiffness != 0.0 {
            extra_trips.push((ps.dof as u32, ps.dof as u32, ps.stiffness));
        }
    }

    let red = CyclicStaticReduction::new(ws.n_nodes, ws.dpn, fixed_dofs, cyclic)?;
    let (fac, mut rhs_list) = assemble_and_factor_fixed_or_cyclic(
        ws,
        MatrixKind::Stiffness,
        elem_moduli,
        &extra_trips,
        &red,
        &[input_loads],
        solver_opts,
        cache,
    )?;
    let rhs_fwd = rhs_list.pop().unwrap();
    let rhs_adj = red.project_vector(output_extract);
    let (sols, solve_info) = fac.solve_multi(&[rhs_fwd, rhs_adj])?;

    let u = red.scatter(&sols[0]);
    let lam = red.scatter_adjoint(&sols[1]);
    let u_out: f64 = output_extract.iter().zip(&u).map(|(l, ui)| l * ui).sum();
    let input_compliance: f64 = input_loads.iter().zip(&u).map(|(f, ui)| f * ui).sum();

    let d_u_out_d_e: Vec<f64> = (0..ws.n_elems)
        .into_par_iter()
        .map(|ei| {
            let mut ue = vec![0.0; ws.n_edof];
            let mut le = vec![0.0; ws.n_edof];
            ws.gather_elem_u(ei, &u, &mut ue);
            ws.gather_elem_u(ei, &lam, &mut le);
            -quad_dot_sym(&ws.ke_unit[ei], &le, &ue)
        })
        .collect();

    Ok(MechanismEvalResult { u_out, input_compliance, displacements: u, adjoint: lam, d_u_out_d_e, solve_info })
}

// =================================================================================================
// 5D. Modal Eigenfrequency Maximization (RAMP + Soft-Min KS)
// =================================================================================================

/// Output of [`eval_modal_unstructured`].
#[derive(Clone, Debug)]
pub struct ModalEvalResult {
    /// Eigenvalues $\lambda_k = \omega_k^2$ [rad²/s²] ascending.
    pub omega2: Vec<f64>,
    /// Natural frequencies $f_k = \sqrt{\lambda_k}/(2\pi)$ [Hz] ascending.
    pub freqs_hz: Vec<f64>,
    /// Smooth soft-min KS aggregation over lowest `nev` $\omega_k^2$ (prevents mode switching).
    pub ks_omega2: f64,
    /// $\mathbf{M}$-orthonormal mode shapes scattered to full mesh DOFs.
    pub mode_shapes: Vec<Vec<f64>>,
    /// Exact sensitivity $d\lambda_{\text{KS}} / d\bar{\rho}_e$ [rad²/s²].
    pub d_ks_omega2_d_rho: Vec<f64>,
    /// Exact per-mode sensitivity $d\omega_k^2 / d\bar{\rho}_e$ for each returned mode $k$.
    pub d_omega2_d_rho: Vec<Vec<f64>>,
}

/// Evaluates the lowest `nev` natural modes $\mathbf{K}\boldsymbol{\phi}_k = \omega_k^2\mathbf{M}\boldsymbol{\phi}_k$
/// via [`sym_eigs`], smooth soft-min KS aggregation over modes, and exact Rayleigh-quotient
/// eigenfrequency sensitivities.
pub fn eval_modal_unstructured(
    ws: &SolidFemWorkspace,
    rho_phys: &[f64],
    stiff_interp: StiffnessInterpolation,
    mass_interp: MassInterpolation,
    lumped_mass: bool,
    extra_nodal_masses: &[(usize, f64)],
    fixed_dofs: &[(usize, f64)],
    cyclic: Option<&CyclicSymmetry>,
    nev: usize,
    ks_rho: f64,
    eig_tol: f64,
    max_iter: usize,
) -> Result<ModalEvalResult, String> {
    if rho_phys.len() != ws.n_elems {
        return Err(format!("rho_phys length {} != n_elems {}", rho_phys.len(), ws.n_elems));
    }
    if nev == 0 {
        return Err("eval_modal_unstructured requires nev >= 1".into());
    }

    let mut moduli = Vec::with_capacity(ws.n_elems);
    let mut dmod = Vec::with_capacity(ws.n_elems);
    let mut densities = Vec::with_capacity(ws.n_elems);
    let mut ddens = Vec::with_capacity(ws.n_elems);
    for &r in rho_phys {
        let (e, de) = stiff_interp.eval(r);
        let (m, dm) = mass_interp.eval(r);
        moduli.push(e);
        dmod.push(de);
        densities.push(m);
        ddens.push(dm);
    }

    let k_trips = ws.assemble_scaled_stiffness_triplets(&moduli);
    let mut m_trips = ws.assemble_scaled_mass_triplets(&densities, lumped_mass);
    for &(node, mass_kg) in extra_nodal_masses {
        if node >= ws.n_nodes {
            return Err(format!("extra nodal mass node {node} out of range ({})", ws.n_nodes));
        }
        if mass_kg != 0.0 {
            for c in 0..ws.dpn {
                let d = (node * ws.dpn + c) as u32;
                m_trips.push((d, d, mass_kg));
            }
        }
    }

    let red = CyclicStaticReduction::new(ws.n_nodes, ws.dpn, fixed_dofs, cyclic)?;
    if red.n_reduced == 0 {
        return Err("all DOFs are constrained in modal evaluation".into());
    }
    let kr: Vec<(u32, u32, f64)> =
        red.restrict_triplets(&k_trips).into_iter().map(|(i, j, v)| (i as u32, j as u32, v)).collect();
    let mr: Vec<(u32, u32, f64)> =
        red.restrict_triplets(&m_trips).into_iter().map(|(i, j, v)| (i as u32, j as u32, v)).collect();

    let tk: f64 = kr.iter().filter(|e| e.0 == e.1).map(|e| e.2).sum();
    let tm: f64 = mr.iter().filter(|e| e.0 == e.1).map(|e| e.2).sum();
    let sigma = -1e-6 * tk.abs() / tm.abs().max(1e-300);

    let eig_res = sym_eigs(red.n_reduced, &kr, &mr, nev.min(red.n_reduced), sigma, None, eig_tol, max_iter)?;

    let m_ret = eig_res.values.len();
    let omega2 = eig_res.values;
    let freqs_hz: Vec<f64> = omega2.iter().map(|&w2| w2.max(0.0).sqrt() / (2.0 * PI)).collect();
    let lam_ref = omega2.first().copied().unwrap_or(1.0).abs().max(1.0);
    let (ks_omega2, mode_weights) = ks_lower_and_weights(&omega2, ks_rho.max(1.0), lam_ref);

    let mr_csr = CsrMatrix::<f64>::from_triplets(
        red.n_reduced,
        red.n_reduced,
        &mr.iter().map(|&(i, j, v)| (i as usize, j as usize, v)).collect::<Vec<_>>(),
    )?;
    let mut mode_shapes = Vec::with_capacity(m_ret);
    let mut mv = vec![0.0; red.n_reduced];
    for v_red in &eig_res.vectors {
        mr_csr.spmv(v_red, &mut mv);
        let mn = v_red.iter().zip(&mv).map(|(a, b)| a * b).sum::<f64>().max(1e-300).sqrt();
        let mut norm_v = v_red.clone();
        for x in &mut norm_v {
            *x /= mn;
        }
        mode_shapes.push(red.scatter_adjoint(&norm_v));
    }

    let d_omega2_d_rho: Vec<Vec<f64>> = (0..m_ret)
        .map(|k_idx| {
            let lam_k = omega2[k_idx];
            let phi = &mode_shapes[k_idx];
            (0..ws.n_elems)
                .into_par_iter()
                .map(|ei| {
                    let mut pe = vec![0.0; ws.n_edof];
                    ws.gather_elem_u(ei, phi, &mut pe);
                    let pkp = quad_dot_sym(&ws.ke_unit[ei], &pe, &pe);
                    let pmp = if lumped_mass {
                        let md = &ws.me_lumped_diag[ei];
                        pe.iter().zip(md).map(|(p, m)| p * p * m).sum()
                    } else {
                        quad_dot_sym(&ws.me_unit[ei], &pe, &pe)
                    };
                    dmod[ei] * pkp - lam_k * ddens[ei] * pmp
                })
                .collect()
        })
        .collect();

    let mut d_ks_omega2_d_rho = vec![0.0; ws.n_elems];
    for (k_idx, &wk) in mode_weights.iter().enumerate() {
        for ei in 0..ws.n_elems {
            d_ks_omega2_d_rho[ei] += wk * d_omega2_d_rho[k_idx][ei];
        }
    }

    Ok(ModalEvalResult { omega2, freqs_hz, ks_omega2, mode_shapes, d_ks_omega2_d_rho, d_omega2_d_rho })
}
