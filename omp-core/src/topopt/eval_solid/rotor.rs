//! Rotor centrifugal overspeed stress evaluator, magnet load transfer, and active-set gap contact.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::fe::{ElemShape, Mesh};
use crate::pde::quad;
use crate::pde::solid::cyclic::CyclicSymmetry;
use crate::pde::solid::mat::PlaneKind;

use super::solver::{CyclicStaticReduction, FactorizedSpd, LinearSolveSummary, SolidSolverCache, SolidSolverOptions};
use super::workspace::{
    SolidFemWorkspace, WorkspaceNeeds, eval_jacobian_2d, eval_jacobian_3d, hex_2x2x2_rule, ks_upper_and_weights,
    quad_2x2_rule, shape_eval, tet_quad_deg5, von_mises_sq_and_grad,
};

// =================================================================================================
// Rotor Centrifugal Overspeed Stress Evaluator + Magnet Load Transfer
// =================================================================================================

/// Magnet-to-iron centrifugal load transfer model.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum MagnetLoadModel {
    /// Full continuum mesh bonding iron and magnets together across shared nodes (baseline).
    Bonded,
    /// Solves on iron skeleton elements only, transferring each magnet component's exact net
    /// centrifugal force $\mathbf{F}_{c,k}$ as a distributed outward radial bearing traction onto
    /// the pocket's outer iron interface edges ($\hat{\mathbf{n}}_{\text{out}}\cdot\hat{\mathbf{r}} > 0.1$).
    #[default]
    NoTensionRadialTransfer,
    /// Iterative semi-smooth active-set unilateral compression-only penalty springs across split
    /// iron-magnet interface nodes (`2..=max_iters` passes, zero tension on opening gaps).
    ActiveSetGapContact { penalty_factor: f64, max_iters: usize },
}

/// Shaft-bore boundary condition for rotor sector stress evaluation.
#[derive(Clone, Debug, PartialEq)]
pub enum ShaftBoreBc {
    /// Zero radial & tangential displacement (`u_x = u_y = 0`) at the listed shaft-bore nodes.
    Fixed { nodes: Vec<usize> },
    /// Prescribed radial interference displacement $\mathbf{u} = \delta_r \hat{\mathbf{r}}$ at shaft-bore nodes.
    ShrinkFitRadial { nodes: Vec<usize>, radial_interference_m: f64 },
    /// Free inner bore (e.g. rotating annular disk benchmark): removes only the single $k=0$
    /// rigid-body rotation mode by fixing tangential $u_\theta = 0$ at one low-boundary node.
    SuppressRigidRotation { low_boundary_node: usize },
    /// Boreless solid disc ($r_i = 0$): fixes in-plane center displacements ($u_x = u_y = 0$) on
    /// `axis_nodes` (plus $u_z = 0$ at `axis_nodes[0]` in 3D to suppress rigid axial translation)
    /// and suppresses rigid-body rotation ($u_\theta = 0$) at `outer_tan_node` (which should lie
    /// on $\theta = 0$ or $\pi/2$ so the Cartesian constraint is purely tangential).
    BorelessSolidDisc { axis_nodes: Vec<usize>, outer_tan_node: usize },
}

/// Lamination steel material and geometry properties.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotorMaterialSpec {
    pub e_pa: f64,
    pub nu: f64,
    pub rho_kg_m3: f64,
    pub yield_pa: f64,
    pub thickness_m: f64,
    pub plane: PlaneKind,
}

/// Permanent magnet elastic and inertial properties.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MagnetMaterialSpec {
    pub e_pa: f64,
    pub nu: f64,
    pub rho_kg_m3: f64,
}

/// Configuration for [`solve_rotor_centrifugal_stress`].
#[derive(Clone, Debug)]
pub struct RotorStressConfig<'a> {
    pub iron_regions: &'a [u32],
    pub magnet_regions: &'a [u32],
    pub omega_rad_s: f64,
    pub lamination: RotorMaterialSpec,
    pub magnet: MagnetMaterialSpec,
    pub bore_bc: ShaftBoreBc,
    pub cyclic: Option<&'a CyclicSymmetry>,
    pub load_model: MagnetLoadModel,
    pub ks_rho: f64,
    pub solver: SolidSolverOptions,
}

/// Output of [`solve_rotor_centrifugal_stress`].
#[derive(Clone, Debug)]
pub struct RotorStressResult {
    /// Full nodal displacements (`dpn * mesh.nodes.len()`): `[ux_0, uy_0, ...]` in 2D or
    /// `[ux_0, uy_0, uz_0, ...]` in 3D [m].
    pub displacements: Vec<f64>,
    /// Peak Gauss-point von Mises stress per mesh element [Pa] (0 outside iron regions).
    pub elem_von_mises: Vec<f64>,
    /// Centroid in-plane Cauchy stress `[sxx, syy, txy]` per element [Pa] (0 outside active regions).
    pub elem_stress_voigt: Vec<[f64; 3]>,
    /// Centroid full 3D Cauchy stress `[sxx, syy, szz, tyz, tzx, txy]` per element [Pa]
    /// (populated for both 2D and 3D meshes; 0 outside active regions).
    pub elem_stress_voigt_3d: Vec<[f64; 6]>,
    /// Volume-weighted recovered nodal full 3D Cauchy stress `[sxx, syy, szz, tyz, tzx, txy]` [Pa]
    /// evaluated directly at element nodes (accurate at $r = 0$ on boreless solid discs; 0 on inactive nodes).
    pub nodal_stress_voigt_3d: Vec<[f64; 6]>,
    pub max_von_mises_pa: f64,
    pub p99_von_mises_pa: f64,
    pub ks_von_mises_pa: f64,
    pub safety_factor: f64,
    /// Maximum outward radial displacement $u_r$ [m] on the outer iron perimeter ($r \approx r_{\max}$).
    pub radial_expansion_m: f64,
    pub solve_info: LinearSolveSummary,
}

fn elem_volume_quad(shape: ElemShape) -> Result<(Vec<[f64; 3]>, Vec<f64>), String> {
    match shape {
        ElemShape::Tri3 => {
            let q = quad::triangle(2);
            Ok((q.pts, q.w))
        }
        ElemShape::Tri6 => {
            let q = quad::triangle(4);
            Ok((q.pts, q.w))
        }
        ElemShape::Tet4 => {
            let q = quad::tetrahedron(2);
            Ok((q.pts, q.w))
        }
        ElemShape::Tet10 => {
            let (pts, ws) = tet_quad_deg5();
            Ok((pts.to_vec(), ws.to_vec()))
        }
        ElemShape::Hex8 => {
            let (pts, ws) = hex_2x2x2_rule();
            Ok((pts.to_vec(), ws.to_vec()))
        }
        other => Err(format!("unsupported rotor element shape {other:?}")),
    }
}

/// Evaluates 2D (`Tri3` / `Tri6`) or 3D (`Tet4` / `Tet10` / `Hex8`) centrifugal overspeed stress
/// on a rotor or annular sector mesh with static $k=0$ cyclic symmetry and configurable
/// magnet-to-bridge load transfer.
pub fn solve_rotor_centrifugal_stress(mesh: &Mesh, cfg: &RotorStressConfig<'_>) -> Result<RotorStressResult, String> {
    let dim = match mesh.shape {
        ElemShape::Tri3 | ElemShape::Tri6 => 2usize,
        ElemShape::Tet4 | ElemShape::Tet10 | ElemShape::Hex8 => 3usize,
        other => {
            return Err(format!(
                "solve_rotor_centrifugal_stress supports Tri3, Tri6, Tet4, Tet10, Hex8 (got {other:?})"
            ));
        }
    };
    let dpn = dim;
    if cfg.iron_regions.is_empty() {
        return Err("solve_rotor_centrifugal_stress requires at least one iron region".into());
    }
    let iron_set: HashSet<u32> = cfg.iron_regions.iter().copied().collect();
    let mag_set: HashSet<u32> = cfg.magnet_regions.iter().copied().collect();
    let n_nodes = mesh.nodes.len();
    let n_elems = mesh.elems.len();
    let nn = mesh.shape.n_nodes();
    let thick = cfg.lamination.thickness_m;
    if dim == 2 && !(thick > 0.0 && thick.is_finite()) {
        return Err("lamination thickness must be positive for 2D rotor stress".into());
    }
    let eff_thick = if dim == 3 { 1.0 } else { thick };

    let mut iron_mask = vec![false; n_elems];
    let mut mag_mask = vec![false; n_elems];
    let mut any_mag = false;
    for ei in 0..n_elems {
        let reg = mesh.elem_region_of(ei);
        let is_iron = iron_set.contains(&reg);
        let is_mag = mag_set.contains(&reg);
        iron_mask[ei] = is_iron;
        if is_mag && !is_iron {
            mag_mask[ei] = true;
            any_mag = true;
        }
    }

    let (ws_iron, ws_mag) = match cfg.load_model {
        MagnetLoadModel::NoTensionRadialTransfer => {
            let ws_i = SolidFemWorkspace::new_with_needs(
                mesh,
                cfg.lamination.nu,
                cfg.lamination.plane,
                eff_thick,
                0.0,
                WorkspaceNeeds::ELASTIC_ONLY,
                Some(&iron_mask),
            )?;
            (ws_i, None)
        }
        MagnetLoadModel::Bonded => {
            if !any_mag || (cfg.magnet.nu - cfg.lamination.nu).abs() < 1e-14 {
                let mut combined_mask = iron_mask;
                for (ei, &m) in mag_mask.iter().enumerate() {
                    combined_mask[ei] |= m;
                }
                let ws_i = SolidFemWorkspace::new_with_needs(
                    mesh,
                    cfg.lamination.nu,
                    cfg.lamination.plane,
                    eff_thick,
                    0.0,
                    WorkspaceNeeds::ELASTIC_ONLY,
                    Some(&combined_mask),
                )?;
                (ws_i, None)
            } else {
                let ws_i = SolidFemWorkspace::new_with_needs(
                    mesh,
                    cfg.lamination.nu,
                    cfg.lamination.plane,
                    eff_thick,
                    0.0,
                    WorkspaceNeeds::ELASTIC_ONLY,
                    Some(&iron_mask),
                )?;
                let ws_m = SolidFemWorkspace::new_with_needs(
                    mesh,
                    cfg.magnet.nu,
                    cfg.lamination.plane,
                    eff_thick,
                    0.0,
                    WorkspaceNeeds::ELASTIC_ONLY,
                    Some(&mag_mask),
                )?;
                (ws_i, Some(ws_m))
            }
        }
        MagnetLoadModel::ActiveSetGapContact { .. } => {
            let ws_i = SolidFemWorkspace::new_with_needs(
                mesh,
                cfg.lamination.nu,
                cfg.lamination.plane,
                eff_thick,
                0.0,
                WorkspaceNeeds::ELASTIC_ONLY,
                Some(&iron_mask),
            )?;
            let ws_m = if any_mag {
                Some(SolidFemWorkspace::new_with_needs(
                    mesh,
                    cfg.magnet.nu,
                    cfg.lamination.plane,
                    eff_thick,
                    0.0,
                    WorkspaceNeeds::ELASTIC_ONLY,
                    Some(&mag_mask),
                )?)
            } else {
                None
            };
            (ws_i, ws_m)
        }
    };

    let bore_fixed = build_bore_dofs(&mesh.nodes, &cfg.bore_bc, dpn)?;
    let (q_pts, q_w) = elem_volume_quad(mesh.shape)?;
    let omega2 = cfg.omega_rad_s * cfg.omega_rad_s;

    let mut cache = SolidSolverCache::default();
    let (u_full, solve_info, active_iron_only_nodes) = match cfg.load_model {
        MagnetLoadModel::Bonded => {
            let mut active_nodes = vec![false; n_nodes];
            let mut trips = Vec::new();
            let mut f = vec![0.0; dpn * n_nodes];
            for ei in 0..n_elems {
                let reg = mesh.elem_region_of(ei);
                let is_iron = iron_set.contains(&reg);
                let is_mag = mag_set.contains(&reg);
                if !is_iron && !is_mag {
                    continue;
                }
                for &nd in &mesh.elems[ei] {
                    active_nodes[nd as usize] = true;
                }
                let (e_mod, rho, ws_ref) = if is_iron {
                    (cfg.lamination.e_pa, cfg.lamination.rho_kg_m3, &ws_iron)
                } else {
                    (cfg.magnet.e_pa, cfg.magnet.rho_kg_m3, ws_mag.as_ref().unwrap_or(&ws_iron))
                };
                let dofs = ws_ref.elem_dofs(ei);
                let ke = &ws_ref.ke_unit[ei];
                let ned = ws_ref.n_edof;
                for r in 0..ned {
                    for c in 0..ned {
                        trips.push((dofs[r] as u32, dofs[c] as u32, e_mod * ke[r * ned + c]));
                    }
                }
                add_centrifugal_elem_load(mesh, dim, ei, nn, eff_thick, rho * omega2, &q_pts, &q_w, &mut f);
            }
            let mut fixed = bore_fixed;
            for (ni, &act) in active_nodes.iter().enumerate() {
                if !act {
                    for c in 0..dpn {
                        fixed.push((dpn * ni + c, 0.0));
                    }
                }
            }
            let red = CyclicStaticReduction::new(n_nodes, dpn, &fixed, cfg.cyclic)?;
            let k_red = red.restrict_triplets(&trips);
            let rhs_red = red.lifted_rhs(&trips, &f);
            let fac =
                FactorizedSpd::build(red.n_reduced, &k_red, dpn, Some((&red, &mesh.nodes)), &cfg.solver, &mut cache)?;
            let (q, info) = fac.solve(&rhs_red)?;
            let u = red.scatter(&q);
            (u, info, active_nodes)
        }
        MagnetLoadModel::NoTensionRadialTransfer => {
            let mut iron_nodes = vec![false; n_nodes];
            let mut trips = Vec::new();
            let mut f = vec![0.0; dpn * n_nodes];
            for ei in 0..n_elems {
                let reg = mesh.elem_region_of(ei);
                if !iron_set.contains(&reg) {
                    continue;
                }
                for &nd in &mesh.elems[ei] {
                    iron_nodes[nd as usize] = true;
                }
                let dofs = ws_iron.elem_dofs(ei);
                let ke = &ws_iron.ke_unit[ei];
                let ned = ws_iron.n_edof;
                for r in 0..ned {
                    for c in 0..ned {
                        trips.push((dofs[r] as u32, dofs[c] as u32, cfg.lamination.e_pa * ke[r * ned + c]));
                    }
                }
                add_centrifugal_elem_load(
                    mesh,
                    dim,
                    ei,
                    nn,
                    eff_thick,
                    cfg.lamination.rho_kg_m3 * omega2,
                    &q_pts,
                    &q_w,
                    &mut f,
                );
            }

            if !mag_set.is_empty() {
                transfer_magnet_centrifugal_loads(
                    mesh,
                    dim,
                    &iron_set,
                    &mag_set,
                    eff_thick,
                    cfg.magnet.rho_kg_m3 * omega2,
                    &q_pts,
                    &q_w,
                    &mut f,
                )?;
            }

            let mut fixed = bore_fixed;
            for (ni, &act) in iron_nodes.iter().enumerate() {
                if !act {
                    for c in 0..dpn {
                        fixed.push((dpn * ni + c, 0.0));
                    }
                }
            }
            let red = CyclicStaticReduction::new(n_nodes, dpn, &fixed, cfg.cyclic)?;
            let k_red = red.restrict_triplets(&trips);
            let rhs_red = red.lifted_rhs(&trips, &f);
            let fac =
                FactorizedSpd::build(red.n_reduced, &k_red, dpn, Some((&red, &mesh.nodes)), &cfg.solver, &mut cache)?;
            let (q, info) = fac.solve(&rhs_red)?;
            let u = red.scatter(&q);
            (u, info, iron_nodes)
        }
        MagnetLoadModel::ActiveSetGapContact { penalty_factor, max_iters } => solve_rotor_active_set_gap_contact(
            mesh,
            dim,
            &ws_iron,
            ws_mag.as_ref(),
            &iron_set,
            &mag_set,
            cfg,
            eff_thick,
            &bore_fixed,
            omega2,
            &q_pts,
            &q_w,
            penalty_factor.max(1.0),
            max_iters.clamp(1, 20),
            &mut cache,
        )?,
    };

    let mut elem_von_mises = vec![0.0; n_elems];
    let mut elem_stress_voigt = vec![[0.0; 3]; n_elems];
    let mut elem_stress_voigt_3d = vec![[0.0; 6]; n_elems];
    let mut nodal_stress_acc = vec![[0.0; 6]; n_nodes];
    let mut nodal_weight_acc = vec![0.0; n_nodes];
    let node_ref_coords = elem_node_ref_coords(mesh.shape);
    let d2_iron = if dim == 2 { crate::topopt::eval_solid::workspace::unit_constitutive_2d(cfg.lamination.nu, cfg.lamination.plane) } else { [[0.0; 3]; 3] };
    let d2_mag = if dim == 2 { crate::topopt::eval_solid::workspace::unit_constitutive_2d(cfg.magnet.nu, cfg.lamination.plane) } else { [[0.0; 3]; 3] };
    let d3_iron = if dim == 3 { crate::topopt::eval_solid::workspace::unit_constitutive_3d(cfg.lamination.nu) } else { [[0.0; 6]; 6] };
    let d3_mag = if dim == 3 { crate::topopt::eval_solid::workspace::unit_constitutive_3d(cfg.magnet.nu) } else { [[0.0; 6]; 6] };
    let mut iron_gp_vm = Vec::new();
    let mut iron_gp_vol = Vec::new();
    let mut ue = vec![0.0; ws_iron.n_edof];
    let vm_plane = if dim == 2 { Some(cfg.lamination.plane) } else { None };

    for ei in 0..n_elems {
        let reg = mesh.elem_region_of(ei);
        let is_iron = iron_set.contains(&reg);
        let is_mag = mag_set.contains(&reg);
        if !is_iron && !(cfg.load_model == MagnetLoadModel::Bonded && is_mag) {
            continue;
        }
        let e_mod = if is_iron { cfg.lamination.e_pa } else { cfg.magnet.e_pa };
        let ws_ref = if is_iron { &ws_iron } else { ws_mag.as_ref().unwrap_or(&ws_iron) };
        ws_ref.gather_elem_u(ei, &u_full, &mut ue);
        let sig_cen = ws_ref.eval_stress_voigt_with_b(&ws_ref.b_centroid[ei], &ue, e_mod);
        if dim == 2 {
            let sz = if ws_ref.plane == PlaneKind::Strain { ws_ref.nu * (sig_cen[0] + sig_cen[1]) } else { 0.0 };
            elem_stress_voigt[ei] = [sig_cen[0], sig_cen[1], sig_cen[2]];
            elem_stress_voigt_3d[ei] = [sig_cen[0], sig_cen[1], sz, 0.0, 0.0, sig_cen[2]];
        } else {
            elem_stress_voigt[ei] = [sig_cen[0], sig_cen[1], sig_cen[5]];
            elem_stress_voigt_3d[ei] = sig_cen;
        }

        // Volume-weighted direct nodal stress recovery so r = 0 center stress avoids centroid lag.
        let el = &mesh.elems[ei];
        let elem_vol: f64 = ws_ref.gp_weights[ei].iter().sum::<f64>().max(1e-30);
        let mut coords = [[0.0; 3]; 10];
        for a in 0..nn {
            coords[a] = mesh.nodes[el[a] as usize];
        }
        for a in 0..nn {
            let xi_a = node_ref_coords[a];
            let s6 = if dim == 2 {
                if let Ok((_, dn, _, _)) = eval_jacobian_2d(mesh.shape, &coords[..nn], xi_a) {
                    let mut ex = 0.0;
                    let mut ey = 0.0;
                    let mut gxy = 0.0;
                    for b in 0..nn {
                        let ux = ue[2 * b];
                        let uy = ue[2 * b + 1];
                        ex += dn[b][0] * ux;
                        ey += dn[b][1] * uy;
                        gxy += dn[b][1] * ux + dn[b][0] * uy;
                    }
                    let d2 = if is_iron { &d2_iron } else { &d2_mag };
                    let sx = e_mod * (d2[0][0] * ex + d2[0][1] * ey + d2[0][2] * gxy);
                    let sy = e_mod * (d2[1][0] * ex + d2[1][1] * ey + d2[1][2] * gxy);
                    let txy = e_mod * (d2[2][0] * ex + d2[2][1] * ey + d2[2][2] * gxy);
                    let sz = if ws_ref.plane == PlaneKind::Strain { ws_ref.nu * (sx + sy) } else { 0.0 };
                    Some([sx, sy, sz, 0.0, 0.0, txy])
                } else {
                    None
                }
            } else if let Ok((_, dn, _, _)) = eval_jacobian_3d(mesh.shape, &coords[..nn], xi_a) {
                let mut eps = [0.0; 6];
                for b in 0..nn {
                    let ux = ue[3 * b];
                    let uy = ue[3 * b + 1];
                    let uz = ue[3 * b + 2];
                    eps[0] += dn[b][0] * ux;
                    eps[1] += dn[b][1] * uy;
                    eps[2] += dn[b][2] * uz;
                    eps[3] += dn[b][2] * uy + dn[b][1] * uz;
                    eps[4] += dn[b][2] * ux + dn[b][0] * uz;
                    eps[5] += dn[b][1] * ux + dn[b][0] * uy;
                }
                let d3 = if is_iron { &d3_iron } else { &d3_mag };
                let mut sv = [0.0; 6];
                for r in 0..6 {
                    let mut acc = 0.0;
                    for c in 0..6 {
                        acc += d3[r][c] * eps[c];
                    }
                    sv[r] = e_mod * acc;
                }
                Some(sv)
            } else {
                None
            };
            if let Some(sv) = s6 {
                let nid = el[a] as usize;
                for r in 0..6 {
                    nodal_stress_acc[nid][r] += elem_vol * sv[r];
                }
                nodal_weight_acc[nid] += elem_vol;
            }
        }

        let mut vm_peak = 0.0_f64;
        for (q, bmat) in ws_ref.gp_b[ei].iter().enumerate() {
            let sig = ws_ref.eval_stress_voigt_with_b(bmat, &ue, e_mod);
            let (s2, _) = von_mises_sq_and_grad(&sig, ws_ref.nu, vm_plane);
            let vm = s2.sqrt();
            vm_peak = vm_peak.max(vm);
            if is_iron {
                iron_gp_vm.push(vm);
                iron_gp_vol.push(ws_ref.gp_weights[ei][q]);
            }
        }
        if is_iron {
            elem_von_mises[ei] = vm_peak;
        }
    }

    let max_von_mises_pa = iron_gp_vm.iter().fold(0.0_f64, |a, &b| a.max(b));
    let p99_von_mises_pa = weighted_percentile(&iron_gp_vm, &iron_gp_vol, 0.99);
    let sig_ref = cfg.lamination.yield_pa.max(max_von_mises_pa).max(1.0);
    let (ks_von_mises_pa, _) = ks_upper_and_weights(&iron_gp_vm, cfg.ks_rho.max(1.0), sig_ref);
    let safety_factor = if max_von_mises_pa > 0.0 { cfg.lamination.yield_pa / max_von_mises_pa } else { f64::INFINITY };

    let mut r_max = 0.0_f64;
    for (ni, &act) in active_iron_only_nodes.iter().enumerate() {
        if act {
            let p = mesh.nodes[ni];
            r_max = r_max.max(p[0].hypot(p[1]));
        }
    }
    let outer_thresh = r_max * (1.0 - 1e-4);
    let mut radial_expansion_m = 0.0_f64;
    for (ni, &act) in active_iron_only_nodes.iter().enumerate() {
        if !act {
            continue;
        }
        let p = mesh.nodes[ni];
        let r = p[0].hypot(p[1]);
        if r > 1e-12 && r >= outer_thresh {
            let ur = (u_full[dpn * ni] * p[0] + u_full[dpn * ni + 1] * p[1]) / r;
            radial_expansion_m = radial_expansion_m.max(ur);
        }
    }

    let nodal_stress_voigt_3d: Vec<[f64; 6]> = nodal_stress_acc
        .into_iter()
        .zip(nodal_weight_acc)
        .map(|(acc, w)| if w > 0.0 { acc.map(|v| v / w) } else { [0.0; 6] })
        .collect();

    Ok(RotorStressResult {
        displacements: u_full,
        elem_von_mises,
        elem_stress_voigt,
        elem_stress_voigt_3d,
        nodal_stress_voigt_3d,
        max_von_mises_pa,
        p99_von_mises_pa,
        ks_von_mises_pa,
        safety_factor,
        radial_expansion_m,
        solve_info,
    })
}

fn elem_node_ref_coords(shape: ElemShape) -> &'static [[f64; 3]] {
    const TRI3: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    const TRI6: [[f64; 3]; 6] =
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.5, 0.0]];
    const TET4: [[f64; 3]; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    const TET10: [[f64; 3]; 10] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
    ];
    const HEX8: [[f64; 3]; 8] = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    match shape {
        ElemShape::Tri3 => &TRI3,
        ElemShape::Tri6 => &TRI6,
        ElemShape::Tet4 => &TET4,
        ElemShape::Tet10 => &TET10,
        ElemShape::Hex8 => &HEX8,
        _ => &[],
    }
}

fn build_bore_dofs(nodes: &[[f64; 3]], bc: &ShaftBoreBc, dpn: usize) -> Result<Vec<(usize, f64)>, String> {
    let n_nodes = nodes.len();
    let mut out = Vec::new();
    match bc {
        ShaftBoreBc::Fixed { nodes: ids } => {
            for &ni in ids {
                if ni >= n_nodes {
                    return Err(format!("shaft bore node {ni} out of range ({n_nodes})"));
                }
                for c in 0..dpn {
                    out.push((dpn * ni + c, 0.0));
                }
            }
        }
        ShaftBoreBc::ShrinkFitRadial { nodes: ids, radial_interference_m } => {
            for &ni in ids {
                if ni >= n_nodes {
                    return Err(format!("shrink-fit node {ni} out of range ({n_nodes})"));
                }
                let p = nodes[ni];
                let r = p[0].hypot(p[1]);
                let (ux, uy) = if r > 1e-15 {
                    (*radial_interference_m * p[0] / r, *radial_interference_m * p[1] / r)
                } else {
                    (0.0, 0.0)
                };
                out.push((dpn * ni, ux));
                out.push((dpn * ni + 1, uy));
            }
            if dpn == 3 && !ids.is_empty() {
                // Remove single rigid Z-translation nullspace without constraining Poisson axial strain.
                out.push((3 * ids[0] + 2, 0.0));
            }
        }
        ShaftBoreBc::SuppressRigidRotation { low_boundary_node } => {
            if *low_boundary_node >= n_nodes {
                return Err(format!("low_boundary_node {low_boundary_node} out of range ({n_nodes})"));
            }
            let p = nodes[*low_boundary_node];
            let r = p[0].hypot(p[1]);
            if r > 1e-15 && p[1].abs() <= p[0].abs() {
                out.push((dpn * (*low_boundary_node) + 1, 0.0));
            } else {
                out.push((dpn * (*low_boundary_node), 0.0));
            }
            if dpn == 3 {
                out.push((3 * (*low_boundary_node) + 2, 0.0));
            }
        }
        ShaftBoreBc::BorelessSolidDisc { axis_nodes, outer_tan_node } => {
            for &ni in axis_nodes {
                if ni >= n_nodes {
                    return Err(format!("axis node {ni} out of range ({n_nodes})"));
                }
                out.push((dpn * ni, 0.0));
                out.push((dpn * ni + 1, 0.0));
            }
            if *outer_tan_node >= n_nodes {
                return Err(format!("outer_tan_node {outer_tan_node} out of range ({n_nodes})"));
            }
            let p = nodes[*outer_tan_node];
            let r = p[0].hypot(p[1]);
            if r > 1e-15 && p[1].abs() <= p[0].abs() {
                out.push((dpn * (*outer_tan_node) + 1, 0.0));
            } else {
                out.push((dpn * (*outer_tan_node), 0.0));
            }
            if dpn == 3 {
                // Remove single rigid Z-translation nullspace without constraining Poisson axial strain.
                let z_node = axis_nodes.first().copied().unwrap_or(*outer_tan_node);
                out.push((3 * z_node + 2, 0.0));
            }
        }
    }
    Ok(out)
}

fn add_centrifugal_elem_load(
    mesh: &Mesh,
    dim: usize,
    ei: usize,
    nn: usize,
    eff_thick: f64,
    rho_omega2: f64,
    q_pts: &[[f64; 3]],
    q_w: &[f64],
    f: &mut [f64],
) {
    let el = &mesh.elems[ei];
    let mut coords = [[0.0; 3]; 10];
    for a in 0..nn {
        coords[a] = mesh.nodes[el[a] as usize];
    }
    let dpn = dim;
    for (xi, &w) in q_pts.iter().zip(q_w) {
        let eval = if dim == 2 {
            eval_jacobian_2d(mesh.shape, &coords[..nn], *xi).map(|(n, _, xq, d)| (n, xq, d))
        } else {
            eval_jacobian_3d(mesh.shape, &coords[..nn], *xi).map(|(n, _, xq, d)| (n, xq, d))
        };
        if let Ok((n, xq, det)) = eval {
            let wt = w * det * eff_thick * rho_omega2;
            for a in 0..nn {
                let nd = el[a] as usize;
                f[dpn * nd] += wt * n[a] * xq[0];
                f[dpn * nd + 1] += wt * n[a] * xq[1];
            }
        }
    }
}

/// Evaluates 1D quadratic/linear edge shape functions on $s \in [0, 1]$ (`[c0, c1]` or `[c0, c1, mid]`).
#[inline]
pub(super) fn edge_shape_01(n_edge_nodes: usize, s: f64) -> ([f64; 3], [f64; 3]) {
    if n_edge_nodes == 2 {
        ([1.0 - s, s, 0.0], [-1.0, 1.0, 0.0])
    } else {
        (
            [(1.0 - s) * (1.0 - 2.0 * s), s * (2.0 * s - 1.0), 4.0 * s * (1.0 - s)],
            [4.0 * s - 3.0, 4.0 * s - 1.0, 4.0 * (1.0 - 2.0 * s)],
        )
    }
}

#[inline]
fn facet_key(el: &[u32], local_corners: &[usize]) -> [u32; 4] {
    let mut k = [u32::MAX; 4];
    for (i, &lc) in local_corners.iter().enumerate().take(4) {
        k[i] = el[lc];
    }
    k[..local_corners.len().min(4)].sort_unstable();
    k
}

fn facet_nodes(shape: ElemShape, el: &[u32], fi: usize, local_corners: &[usize]) -> Vec<u32> {
    match shape {
        ElemShape::Tri3 | ElemShape::Tet4 | ElemShape::Hex8 => local_corners.iter().map(|&lc| el[lc]).collect(),
        ElemShape::Tri6 => vec![el[local_corners[0]], el[local_corners[1]], el[3 + fi]],
        ElemShape::Tet10 => {
            let mids = ElemShape::Tet10.mid_edges();
            let find_mid = |a: usize, b: usize| -> u32 {
                let m = mids.iter().position(|&[u, v]| (u == a && v == b) || (u == b && v == a)).unwrap_or(0);
                el[4 + m]
            };
            let (c0, c1, c2) = (local_corners[0], local_corners[1], local_corners[2]);
            vec![el[c0], el[c1], el[c2], find_mid(c0, c1), find_mid(c1, c2), find_mid(c2, c0)]
        }
        _ => local_corners.iter().map(|&lc| el[lc]).collect(),
    }
}

struct SharedPmIronFacet {
    pm_elem: usize,
    nodes: Vec<u32>,
    node_weights: Vec<f64>,
    area: f64,
    out_normal: [f64; 3],
    radial_proj: f64,
}

fn collect_pm_iron_interface_facets(
    mesh: &Mesh,
    dim: usize,
    eff_thick: f64,
    iron_set: &HashSet<u32>,
    mag_set: &HashSet<u32>,
) -> Vec<SharedPmIronFacet> {
    let lin = mesh.shape.linear();
    let faces = lin.faces();
    let n_lin_elem = lin.n_nodes();

    let mut map: HashMap<[u32; 4], Vec<(usize, u32, Vec<u32>)>> = HashMap::new();
    for (ei, el) in mesh.elems.iter().enumerate() {
        let reg = mesh.elem_region_of(ei);
        if !iron_set.contains(&reg) && !mag_set.contains(&reg) {
            continue;
        }
        for (fi, f) in faces.iter().enumerate() {
            let key = facet_key(el, f);
            let fnodes = facet_nodes(mesh.shape, el, fi, f);
            map.entry(key).or_default().push((ei, reg, fnodes));
        }
    }

    let edge_rule = quad::segment(5);
    let tri_rule = quad::triangle(4);
    let (q4_pts, q4_w) = quad_2x2_rule();
    let mut out = Vec::new();

    for owners in map.into_values() {
        if owners.len() != 2 {
            continue;
        }
        let pm_owner = if mag_set.contains(&owners[0].1) && iron_set.contains(&owners[1].1) {
            &owners[0]
        } else if mag_set.contains(&owners[1].1) && iron_set.contains(&owners[0].1) {
            &owners[1]
        } else {
            continue;
        };
        let pm_ei = pm_owner.0;
        let fnodes = pm_owner.2.clone();
        let k = fnodes.len();

        let mut pm_cen = [0.0; 3];
        for &nd in &mesh.elems[pm_ei][..n_lin_elem] {
            let p = mesh.nodes[nd as usize];
            pm_cen[0] += p[0] / n_lin_elem as f64;
            pm_cen[1] += p[1] / n_lin_elem as f64;
            pm_cen[2] += p[2] / n_lin_elem as f64;
        }
        let mut f_cen = [0.0; 3];
        let n_fc = if dim == 2 {
            2
        } else if k == 4 {
            4
        } else {
            3
        };
        for &nd in &fnodes[..n_fc] {
            let p = mesh.nodes[nd as usize];
            f_cen[0] += p[0] / n_fc as f64;
            f_cen[1] += p[1] / n_fc as f64;
            f_cen[2] += p[2] / n_fc as f64;
        }

        let mut node_weights = vec![0.0; k];
        let mut area = 0.0;
        let mut n_acc = [0.0; 3];

        if dim == 2 {
            for (s_pt, &wq) in edge_rule.pts.iter().zip(&edge_rule.w) {
                let (ne, dne) = edge_shape_01(k, s_pt[0]);
                let mut dx = [0.0; 2];
                for a in 0..k {
                    let p = mesh.nodes[fnodes[a] as usize];
                    dx[0] += dne[a] * p[0];
                    dx[1] += dne[a] * p[1];
                }
                let ds = dx[0].hypot(dx[1]) * wq * eff_thick;
                area += ds;
                n_acc[0] += dx[1] * wq * eff_thick;
                n_acc[1] += -dx[0] * wq * eff_thick;
                for a in 0..k {
                    node_weights[a] += ne[a] * ds;
                }
            }
        } else {
            let fshape = match k {
                3 => ElemShape::Tri3,
                4 => ElemShape::Quad4,
                _ => ElemShape::Tri6,
            };
            let (q_pts, q_w): (&[[f64; 3]], &[f64]) =
                if k == 4 { (&q4_pts, &q4_w) } else { (&tri_rule.pts, &tri_rule.w) };
            let mut n_ref = [0.0; 10];
            let mut dn_ref = [[0.0; 3]; 10];
            for (xi, &wq) in q_pts.iter().zip(q_w) {
                shape_eval(fshape, *xi, &mut n_ref, &mut dn_ref);
                let mut e1 = [0.0; 3];
                let mut e2 = [0.0; 3];
                for a in 0..k {
                    let p = mesh.nodes[fnodes[a] as usize];
                    for r in 0..3 {
                        e1[r] += p[r] * dn_ref[a][0];
                        e2[r] += p[r] * dn_ref[a][1];
                    }
                }
                let cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
                let norm_cr = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
                let d_area = norm_cr * wq;
                area += d_area;
                n_acc[0] += cr[0] * wq;
                n_acc[1] += cr[1] * wq;
                n_acc[2] += cr[2] * wq;
                for a in 0..k {
                    node_weights[a] += n_ref[a] * d_area;
                }
            }
        }

        let n_len = (n_acc[0] * n_acc[0] + n_acc[1] * n_acc[1] + n_acc[2] * n_acc[2]).sqrt();
        if area <= 1e-24 || n_len <= 1e-24 {
            continue;
        }
        let mut n_out = [n_acc[0] / n_len, n_acc[1] / n_len, n_acc[2] / n_len];
        let dot_dir =
            n_out[0] * (f_cen[0] - pm_cen[0]) + n_out[1] * (f_cen[1] - pm_cen[1]) + n_out[2] * (f_cen[2] - pm_cen[2]);
        if dot_dir < 0.0 {
            n_out = [-n_out[0], -n_out[1], -n_out[2]];
        }
        let r_xy = f_cen[0].hypot(f_cen[1]).max(1e-30);
        let proj = (n_out[0] * f_cen[0] + n_out[1] * f_cen[1]) / r_xy;
        out.push(SharedPmIronFacet {
            pm_elem: pm_ei,
            nodes: fnodes,
            node_weights,
            area,
            out_normal: n_out,
            radial_proj: proj,
        });
    }
    out
}

fn transfer_magnet_centrifugal_loads(
    mesh: &Mesh,
    dim: usize,
    iron_set: &HashSet<u32>,
    mag_set: &HashSet<u32>,
    eff_thick: f64,
    rho_pm_omega2: f64,
    q_pts: &[[f64; 3]],
    q_w: &[f64],
    f: &mut [f64],
) -> Result<(), String> {
    let n_elems = mesh.elems.len();
    let nn = mesh.shape.n_nodes();
    let faces = mesh.shape.linear().faces();

    let mut mag_facet_elems: HashMap<(u32, [u32; 4]), Vec<usize>> = HashMap::new();
    for (ei, el) in mesh.elems.iter().enumerate() {
        let reg = mesh.elem_region_of(ei);
        if !mag_set.contains(&reg) {
            continue;
        }
        for f_loc in faces {
            mag_facet_elems.entry((reg, facet_key(el, f_loc))).or_default().push(ei);
        }
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_elems];
    for list in mag_facet_elems.into_values() {
        if list.len() == 2 {
            adj[list[0]].push(list[1]);
            adj[list[1]].push(list[0]);
        }
    }

    let mut comp_of = vec![usize::MAX; n_elems];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    let mut queue = VecDeque::new();
    for ei in 0..n_elems {
        if !mag_set.contains(&mesh.elem_region_of(ei)) || comp_of[ei] != usize::MAX {
            continue;
        }
        let cid = comps.len();
        comp_of[ei] = cid;
        queue.push_back(ei);
        let mut mem = Vec::new();
        while let Some(cur) = queue.pop_front() {
            mem.push(cur);
            for &nb in &adj[cur] {
                if comp_of[nb] == usize::MAX {
                    comp_of[nb] = cid;
                    queue.push_back(nb);
                }
            }
        }
        comps.push(mem);
    }

    let shared_facets = collect_pm_iron_interface_facets(mesh, dim, eff_thick, iron_set, mag_set);
    let mut comp_facets: Vec<Vec<&SharedPmIronFacet>> = vec![Vec::new(); comps.len()];
    for fc in &shared_facets {
        let cid = comp_of[fc.pm_elem];
        if cid < comp_facets.len() {
            comp_facets[cid].push(fc);
        }
    }

    let dpn = dim;
    for (cid, mem) in comps.iter().enumerate() {
        let mut fc_tot = [0.0; 2];
        for &ei in mem {
            let el = &mesh.elems[ei];
            let mut coords = [[0.0; 3]; 10];
            for a in 0..nn {
                coords[a] = mesh.nodes[el[a] as usize];
            }
            for (xi, &w) in q_pts.iter().zip(q_w) {
                let eval = if dim == 2 {
                    eval_jacobian_2d(mesh.shape, &coords[..nn], *xi).map(|(_, _, xq, d)| (xq, d))
                } else {
                    eval_jacobian_3d(mesh.shape, &coords[..nn], *xi).map(|(_, _, xq, d)| (xq, d))
                };
                if let Ok((xq, det)) = eval {
                    let wt = w * det * eff_thick * rho_pm_omega2;
                    fc_tot[0] += wt * xq[0];
                    fc_tot[1] += wt * xq[1];
                }
            }
        }
        if fc_tot[0].hypot(fc_tot[1]) <= 0.0 {
            continue;
        }

        let mut outer: Vec<(&SharedPmIronFacet, f64)> =
            comp_facets[cid].iter().filter(|e| e.radial_proj > 0.1).map(|&e| (e, e.radial_proj)).collect();
        if outer.is_empty() {
            outer = comp_facets[cid]
                .iter()
                .filter(|e| e.radial_proj > 0.0)
                .map(|&e| (e, e.radial_proj.max(1e-3)))
                .collect();
        }
        if outer.is_empty() {
            return Err(format!(
                "magnet component {cid} has no radially outward iron interface facets to bear centrifugal load"
            ));
        }

        let total_weighted_area: f64 = outer.iter().map(|(fa, w_proj)| *w_proj * fa.area).sum();
        if total_weighted_area <= 1e-30 {
            return Err(format!("magnet component {cid} has zero outer contact area"));
        }
        for (fa, w_proj) in outer {
            let tx = (w_proj / total_weighted_area) * fc_tot[0];
            let ty = (w_proj / total_weighted_area) * fc_tot[1];
            for (&nd, &nw) in fa.nodes.iter().zip(&fa.node_weights) {
                let nu = nd as usize;
                f[dpn * nu] += nw * tx;
                f[dpn * nu + 1] += nw * ty;
            }
        }
    }
    Ok(())
}

fn solve_rotor_active_set_gap_contact(
    mesh: &Mesh,
    dim: usize,
    ws_iron: &SolidFemWorkspace,
    ws_mag: Option<&SolidFemWorkspace>,
    iron_set: &HashSet<u32>,
    mag_set: &HashSet<u32>,
    cfg: &RotorStressConfig<'_>,
    eff_thick: f64,
    bore_fixed: &[(usize, f64)],
    omega2: f64,
    q_pts: &[[f64; 3]],
    q_w: &[f64],
    penalty_factor: f64,
    max_iters: usize,
    cache: &mut SolidSolverCache,
) -> Result<(Vec<f64>, LinearSolveSummary, Vec<bool>), String> {
    let n_nodes = mesh.nodes.len();
    let n_elems = mesh.elems.len();
    let nn = mesh.shape.n_nodes();
    let dpn = dim;

    let mut is_iron_node = vec![false; n_nodes];
    let mut is_mag_node = vec![false; n_nodes];
    for ei in 0..n_elems {
        let reg = mesh.elem_region_of(ei);
        if iron_set.contains(&reg) {
            for &nd in &mesh.elems[ei] {
                is_iron_node[nd as usize] = true;
            }
        } else if mag_set.contains(&reg) {
            for &nd in &mesh.elems[ei] {
                is_mag_node[nd as usize] = true;
            }
        }
    }

    let mut dup_map: HashMap<usize, usize> = HashMap::new();
    let mut split_nodes = mesh.nodes.clone();
    let mut iface_nodes = Vec::new();
    for ni in 0..n_nodes {
        if is_iron_node[ni] && is_mag_node[ni] {
            let dup = split_nodes.len();
            split_nodes.push(mesh.nodes[ni]);
            dup_map.insert(ni, dup);
            iface_nodes.push(ni);
        }
    }

    let n_split = split_nodes.len();
    let ndof_split = dpn * n_split;
    let mut active_split = vec![false; n_split];
    for ni in 0..n_nodes {
        active_split[ni] = is_iron_node[ni] || (is_mag_node[ni] && !dup_map.contains_key(&ni));
    }
    for &dup in dup_map.values() {
        active_split[dup] = true;
    }

    let mut base_trips = Vec::new();
    let mut f = vec![0.0; ndof_split];
    for ei in 0..n_elems {
        let reg = mesh.elem_region_of(ei);
        let is_iron = iron_set.contains(&reg);
        let is_mag = mag_set.contains(&reg);
        if !is_iron && !is_mag {
            continue;
        }
        let (e_mod, rho, ws_ref) = if is_iron {
            (cfg.lamination.e_pa, cfg.lamination.rho_kg_m3, ws_iron)
        } else {
            (cfg.magnet.e_pa, cfg.magnet.rho_kg_m3, ws_mag.unwrap())
        };
        let mut dofs = Vec::with_capacity(ws_ref.n_edof);
        for &nd in &mesh.elems[ei] {
            let mnode = if is_mag { dup_map.get(&(nd as usize)).copied().unwrap_or(nd as usize) } else { nd as usize };
            for c in 0..dpn {
                dofs.push(dpn * mnode + c);
            }
        }
        let ke = &ws_ref.ke_unit[ei];
        let ned = ws_ref.n_edof;
        for r in 0..ned {
            for c in 0..ned {
                base_trips.push((dofs[r] as u32, dofs[c] as u32, e_mod * ke[r * ned + c]));
            }
        }
        let mut coords = [[0.0; 3]; 10];
        for a in 0..nn {
            coords[a] = mesh.nodes[mesh.elems[ei][a] as usize];
        }
        for (xi, &w) in q_pts.iter().zip(q_w) {
            let eval = if dim == 2 {
                eval_jacobian_2d(mesh.shape, &coords[..nn], *xi).map(|(n, _, xq, d)| (n, xq, d))
            } else {
                eval_jacobian_3d(mesh.shape, &coords[..nn], *xi).map(|(n, _, xq, d)| (n, xq, d))
            };
            if let Ok((n, xq, det)) = eval {
                let wt = w * det * eff_thick * rho * omega2;
                for a in 0..nn {
                    f[dofs[dpn * a]] += wt * n[a] * xq[0];
                    f[dofs[dpn * a + 1]] += wt * n[a] * xq[1];
                }
            }
        }
    }

    let shared_facets = collect_pm_iron_interface_facets(mesh, dim, eff_thick, iron_set, mag_set);
    let mut node_n: HashMap<usize, [f64; 3]> = HashMap::new();
    let mut node_area: HashMap<usize, f64> = HashMap::new();
    let mut h_sum = 0.0;
    for fc in &shared_facets {
        let h_char = if dim == 2 { (fc.area / eff_thick).max(1e-9) } else { fc.area.sqrt().max(1e-9) };
        h_sum += h_char;
        for (&nd, &w_area) in fc.nodes.iter().zip(&fc.node_weights) {
            let nu = nd as usize;
            let n_acc = node_n.entry(nu).or_insert([0.0, 0.0, 0.0]);
            n_acc[0] += w_area * fc.out_normal[0];
            n_acc[1] += w_area * fc.out_normal[1];
            n_acc[2] += w_area * fc.out_normal[2];
            *node_area.entry(nu).or_insert(0.0) += w_area;
        }
    }
    let h_avg = if !shared_facets.is_empty() { (h_sum / shared_facets.len() as f64).max(1e-9) } else { 1e-3 };
    let area_default = if dim == 2 { eff_thick * h_avg } else { h_avg * h_avg };
    for n in node_n.values_mut() {
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-30);
        n[0] /= l;
        n[1] /= l;
        n[2] /= l;
    }

    for &ni in &iface_nodes {
        let mi = dup_map[&ni];
        let area_trib = node_area.get(&ni).copied().unwrap_or(area_default);
        let kw = 1e-5 * cfg.magnet.e_pa * area_trib / h_avg;
        let d_ir = [dpn * ni, dpn * ni + 1, dpn * ni + 2];
        let d_pm = [dpn * mi, dpn * mi + 1, dpn * mi + 2];
        for a in 0..dpn {
            for b in 0..dpn {
                // Pre-populate 0.0 cross-component slots so the sparsity pattern
                // stays invariant across active-set passes even as contact nodes switch.
                let (v_self, v_cross) = if a == b { (kw, -kw) } else { (0.0, 0.0) };
                base_trips.push((d_ir[a] as u32, d_ir[b] as u32, v_self));
                base_trips.push((d_pm[a] as u32, d_pm[b] as u32, v_self));
                base_trips.push((d_ir[a] as u32, d_pm[b] as u32, v_cross));
                base_trips.push((d_pm[a] as u32, d_ir[b] as u32, v_cross));
            }
        }
    }

    let mut fixed = bore_fixed.to_vec();
    for (ni, &act) in active_split.iter().enumerate() {
        if !act {
            for c in 0..dpn {
                fixed.push((dpn * ni + c, 0.0));
            }
        }
    }

    let ext_cyclic = cfg.cyclic.map(|cyc| {
        let mut pairs = cyc.pairs.clone();
        for &(lo, hi) in &cyc.pairs {
            if let (Some(&dl), Some(&dh)) = (dup_map.get(&lo), dup_map.get(&hi)) {
                pairs.push((dl, dh));
            }
        }
        CyclicSymmetry { n_sectors: cyc.n_sectors, pairs, dofs_per_node: dpn }
    });
    let red = CyclicStaticReduction::new(n_split, dpn, &fixed, ext_cyclic.as_ref())?;

    let mut active_contact: HashSet<usize> = iface_nodes
        .iter()
        .copied()
        .filter(|&ni| {
            let nrm = node_n.get(&ni).copied().unwrap_or([0.0, 0.0, 0.0]);
            let p = mesh.nodes[ni];
            let r = p[0].hypot(p[1]).max(1e-30);
            (nrm[0] * p[0] + nrm[1] * p[1]) / r > 0.1
        })
        .collect();

    let kn_base = penalty_factor * cfg.lamination.e_pa / h_avg;
    let mut u_split = vec![0.0; ndof_split];
    let mut last_info = LinearSolveSummary::default();

    for _pass in 0..max_iters {
        let mut trips = base_trips.clone();
        for &ni in &active_contact {
            let mi = dup_map[&ni];
            let nrm = node_n.get(&ni).copied().unwrap_or([0.0, 0.0, 0.0]);
            let area_trib = node_area.get(&ni).copied().unwrap_or(area_default);
            let kn = kn_base * area_trib;
            let d_ir = [dpn * ni, dpn * ni + 1, dpn * ni + 2];
            let d_pm = [dpn * mi, dpn * mi + 1, dpn * mi + 2];
            for a in 0..dpn {
                for b in 0..dpn {
                    let v = kn * nrm[a] * nrm[b];
                    trips.push((d_ir[a] as u32, d_ir[b] as u32, v));
                    trips.push((d_pm[a] as u32, d_pm[b] as u32, v));
                    trips.push((d_ir[a] as u32, d_pm[b] as u32, -v));
                    trips.push((d_pm[a] as u32, d_ir[b] as u32, -v));
                }
            }
        }
        let k_red = red.restrict_triplets(&trips);
        let rhs_red = red.lifted_rhs(&trips, &f);
        let fac = FactorizedSpd::build(red.n_reduced, &k_red, dpn, Some((&red, &split_nodes)), &cfg.solver, cache)?;
        let (q, info) = fac.solve(&rhs_red)?;
        last_info = info;
        u_split = red.scatter(&q);

        let mut next_active = HashSet::new();
        for &ni in &iface_nodes {
            let mi = dup_map[&ni];
            let nrm = node_n.get(&ni).copied().unwrap_or([0.0, 0.0, 0.0]);
            let mut gn = 0.0;
            for c in 0..dpn {
                gn += (u_split[dpn * mi + c] - u_split[dpn * ni + c]) * nrm[c];
            }
            if gn > 0.0 {
                next_active.insert(ni);
            }
        }
        if next_active == active_contact {
            break;
        }
        active_contact = next_active;
    }

    Ok((u_split[..dpn * n_nodes].to_vec(), last_info, is_iron_node))
}

fn weighted_percentile(values: &[f64], weights: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut pairs: Vec<(f64, f64)> = values.iter().copied().zip(weights.iter().copied()).collect();
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = pairs.iter().map(|p| p.1.max(0.0)).sum();
    if total <= 0.0 {
        let idx = ((pairs.len() as f64 - 1.0) * q.clamp(0.0, 1.0)).round() as usize;
        return pairs[idx.min(pairs.len() - 1)].0;
    }
    let target = q.clamp(0.0, 1.0) * total;
    let mut cum = 0.0;
    for (v, w) in &pairs {
        cum += w.max(0.0);
        if cum >= target {
            return *v;
        }
    }
    pairs.last().unwrap().0
}
