//! Flagship 3D Lights-Out Parametric Implicit Assemblies & Spatially Graded TPMS Evaluators
//! (`omp::topopt::eval_assembly`).
//!
//! Provides two production 3D [`TopOptPhysics`] multi-stage feasibility-cascaded evaluators built
//! directly on differentiable implicit signed distance fields ([`crate::geom::implicit`]),
//! sub-millisecond 3D DFM/DfAM checking ([`crate::geom::dfm`]), conforming Bronson lattice-cleaving
//! tetrahedral meshing ([`crate::fe::implicit_mesh::mesh_implicit_multiregion_3d`]), and
//! unstructured 3D `Tet4` elasticity & modal solvers ([`crate::topopt::eval_solid`]):
//!
//! 1. **[`GearboxHousingTopOpt`]** (Mode A — Parametric Implicit Assembly):
//!    8-variable ribbed cast aluminum gearbox housing (`wall_t`, `rib_t`, `rib_h`, `fillet_r`,
//!    `boss_r`, `flange_t`, `housing_len_offset`, `housing_h_offset`) driving
//!    [`ribbed_gearbox_housing_3d`] through a 3-stage feasibility cascade:
//!    - **Stage 0 (gate, `< 5 ms`):** Lights-out SDF rebuild, 3D castability/DFM gate
//!      (wall thickness, hot-spot max thickness, fillet radius, draft angle, zero floating islands,
//!      zero trapped cavities), exact SDF volume quadrature mass $m = \rho \int_{\phi \le 0} dV$,
//!      100% rebuild telemetry (`exact_build = 1.0`), and 2D YZ mid-plane cross-section contour
//!      extraction into [`TopologySnapshot`].
//!    - **Stage 1 (gate):** 3D conforming `Tet4` static structural solve under opposing helical-gear
//!      radial + axial bearing reaction loads with pinned bottom mounting flange:
//!      $$\mathbf{K}\mathbf{u} = \mathbf{f}, \qquad c = \mathbf{f}^T\mathbf{u}, \qquad
//!        \sigma_{\text{vM}} = \sqrt{\tfrac{1}{2}\bigl[(\sigma_{xx}-\sigma_{yy})^2 +
//!        (\sigma_{yy}-\sigma_{zz})^2 + (\sigma_{zz}-\sigma_{xx})^2 +
//!        6(\tau_{yz}^2 + \tau_{xz}^2 + \tau_{xy}^2)\bigr]},$$
//!      enforcing $\max\sigma_{\text{vM}} \le \sigma_{\text{allow}}$ [MPa] and bearing-bore radial
//!      deflection $\delta_r = \max_{i \in \Gamma_{\text{bore}}}\sqrt{u_{y,i}^2 + u_{z,i}^2} \le \delta_{\max}$ [mm].
//!    - **Stage 2 (optional):** 3D fundamental modal eigenfrequency solve
//!      $\mathbf{K}\boldsymbol{\phi}_k = (2\pi f_k)^2 \mathbf{M}\boldsymbol{\phi}_k$
//!      enforcing $f_1 \ge f_{1,\min}$ [Hz] above gear-mesh excitation.
//! 2. **[`GradedTpmsPanelTopOpt`]** (Mode D — Spatially Graded Implicit TPMS Lattice):
//!    3D structural sandwich panel filled with spatially graded [`TpmsKind`] (`Gyroid`,
//!    `SchwarzP`, `Diamond`, `Lidinoid`) whose physical sheet thickness varies smoothly via
//!    Taubin gradient-normalized SDF
//!    $$\phi_{\text{TPMS}}(\mathbf{x}) = \frac{|F(\mathbf{x})|}{\|\nabla F(\mathbf{x})\|} - \frac{t(\mathbf{x})}{2},
//!      \qquad t(\mathbf{x}) = t_0 + c_x x + c_z z + c_{x^2} x^2 + c_r \|\mathbf{x}\|,$$
//!    with Stage 0 LPBF DfAM gate (minimum strut thickness, downward-facing overhang area fraction,
//!    zero floating islands, zero trapped powder voids) + mass, and Stage 1 3D `Tet4` bending /
//!    compression compliance and von Mises stress.
//!
//! # Units & Sign Conventions
//! - All geometry coordinates and thicknesses are in SI meters `[m]`.
//! - Elastic modulus `e_pa` and stresses are in Pascals `[Pa]` internally (`[MPa]` in constraints
//!   and metrics), density `rho_kg_m3` in `[kg/m^3]`, mass in `[kg]`, forces in `[N]`, compliance
//!   in `[J]`, deflections in `[mm]` in constraints/metrics, and natural frequencies in `[Hz]`.
//! - Signed distance functions satisfy $\phi(\mathbf{x}) < 0$ inside solid material and $> 0$ outside.
//!
//! # References
//! - A. H. Schoen, "Infinite periodic minimal surfaces without self-intersections", NASA TN D-5541, 1970.
//! - I. Maskery et al., "Insights into the mechanical properties of several triply periodic minimal
//!   surface lattice structures made by polymer additive manufacturing", *Polymer* 152:62–71, 2018.
//! - J. R. Bronson, J. A. Levine, R. T. Whitaker, "Lattice cleaving: A multimaterial tetrahedral
//!   meshing algorithm with guarantees", *IEEE TVCG* 20(2):223–237, 2014.

use std::any::Any;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::fe::implicit_mesh::mesh_implicit_multiregion_3d;
use crate::fe::{ElemShape, Mesh, MeshParams, tet_volume};
use crate::geom::dfm::{DfmSpec, evaluate_dfm_3d_on_grid};
use crate::geom::export_implicit::{
    IsoExtractMethod, SdfGrid3D, SurfaceMesh3D, extract_contours_2d, extract_surface_3d,
    extract_surface_3d_dual_contouring_from_grid, extract_surface_3d_from_grid,
    extract_surface_3d_with_method, fair_surface_taubin,
};
use crate::geom::implicit::{
    DomainRole, GearboxHousingParams, Implicit2D, Implicit3D, MultiRegionImplicit3D, RbfKernel,
    TpmsKind, ribbed_gearbox_housing_3d, shape_velocity_3d,
};
use crate::opt::samplers::SobolSeq;
use crate::pde::solid::mat::PlaneKind;
use crate::topopt::driver::count_inverted_tets;
use crate::topopt::eval_solid::{
    MassInterpolation, SolidFemWorkspace, SolidLinearSolver, SolidSolverCache, SolidSolverOptions,
    StiffnessInterpolation, StressAggregation, WorkspaceNeeds,
    eval_compliance_and_ks_stress_unstructured, eval_modal_unstructured,
};
use crate::topopt::{
    CadDomainSdf3D, ContourPoly, ConstraintMargin, EvalStageSpec, StageOutcome, SurfaceMeshPreview,
    TopOptAnnotation2D, TopOptAnnotation3D, TopOptPhysics, TopologySnapshot, VolumeField3D,
    build_surface_mesh_preview, build_surface_mesh_preview_multi,
};

// =================================================================================================
// Shared 3D Implicit Helpers (Volume Quadrature, Cross-Section Snapshot, Tet Validation)
// =================================================================================================

/// Pads a 3D bounding box outward by `pad` [m] on all six faces so exterior grid boundaries
/// strictly lie in void (`phi > 0`), guaranteeing watertight Marching Tetrahedra surfaces and
/// accurate exterior BFS flood-fill for trapped-cavity detection.
#[inline]
fn pad_bbox_3d(bbox: [[f64; 3]; 2], pad: f64) -> [[f64; 3]; 2] {
    let p = pad.abs();
    [
        [bbox[0][0] - p, bbox[0][1] - p, bbox[0][2] - p],
        [bbox[1][0] + p, bbox[1][1] + p, bbox[1][2] + p],
    ]
}

/// Retains only the largest 3-node face-connected component of strictly positive-volume `Tet4`
/// elements (`tet_volume > 1e-18`), compacting unreferenced nodes and rebuilding boundary facets.
///
/// Two tetrahedra sharing a triangular face share 3 non-collinear vertices (9 DOFs), so a single
/// face-connected component has no internal free-rotation hinge modes or floating rigid-body
/// islands; once pinned on `>= 3` non-collinear nodes, the elasticity stiffness matrix is strictly
/// symmetric positive definite (SPD).
///
/// Returns `(cleaned_mesh, pruned_elem_count, kept_fraction)`.
fn retain_largest_rigid_component(mesh: &Mesh) -> (Mesh, usize, f64) {
    let n_raw = mesh.elems.len();
    if n_raw == 0 || !matches!(mesh.shape, ElemShape::Tet4 | ElemShape::Tet10) {
        return (mesh.clone(), 0, 1.0);
    }

    let mut valid_idx = Vec::with_capacity(n_raw);
    for (ei, el) in mesh.elems.iter().enumerate() {
        if el.len() < 4 {
            continue;
        }
        let vol = tet_volume(
            mesh.nodes[el[0] as usize],
            mesh.nodes[el[1] as usize],
            mesh.nodes[el[2] as usize],
            mesh.nodes[el[3] as usize],
        );
        if vol.is_finite() && vol > 1e-18 {
            valid_idx.push(ei);
        }
    }
    let n_valid = valid_idx.len();
    if n_valid == 0 {
        let mut empty = mesh.clone();
        empty.elems.clear();
        empty.elem_region.clear();
        empty.compact();
        empty.finalize();
        return (empty, n_raw, 0.0);
    }

    // Build face-adjacency graph over the 4 triangular faces of each valid tetrahedron.
    const FACES: [[usize; 3]; 4] = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
    let mut face_owner: HashMap<[u32; 3], usize> = HashMap::with_capacity(n_valid * 2);
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_valid];
    for (local_i, &ei) in valid_idx.iter().enumerate() {
        let el = &mesh.elems[ei];
        for f in FACES {
            let mut key = [el[f[0]], el[f[1]], el[f[2]]];
            key.sort_unstable();
            if let Some(&prev) = face_owner.get(&key) {
                adj[local_i].push(prev);
                adj[prev].push(local_i);
            } else {
                face_owner.insert(key, local_i);
            }
        }
    }

    let mut visited = vec![false; n_valid];
    let mut best_comp: Vec<usize> = Vec::new();
    let mut queue = VecDeque::new();
    for start in 0..n_valid {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        queue.push_back(start);
        let mut comp = Vec::new();
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        if comp.len() > best_comp.len() {
            best_comp = comp;
        }
    }

    best_comp.sort_unstable();
    let kept = best_comp.len();
    let pruned = n_raw.saturating_sub(kept);
    let kept_frac = kept as f64 / n_raw as f64;

    if pruned == 0 {
        return (mesh.clone(), 0, 1.0);
    }

    let mut out = mesh.clone();
    out.elems = best_comp
        .iter()
        .map(|&li| mesh.elems[valid_idx[li]].clone())
        .collect();
    if mesh.elem_region.len() == n_raw {
        out.elem_region = best_comp
            .iter()
            .map(|&li| mesh.elem_region[valid_idx[li]])
            .collect();
    } else {
        out.elem_region.clear();
    }
    out.compact();
    out.finalize();
    (out, pruned, kept_frac)
}

/// Meshes a single-region 3D implicit solid into a strictly positive-volume, single face-connected
/// `Tet4` or `Tet10` mesh via [`mesh_implicit_multiregion_3d`], retrying once at finer resolution
/// if the first pass exhibits excessive disconnected fragmentation or inverted elements.
///
/// Returns `(clean_mesh, raw_inverted_tets, pruned_elems)`.
fn mesh_solid_connected_tet(
    eff_sdf: &Implicit3D,
    bbox: [[f64; 3]; 2],
    shape: ElemShape,
    size: f64,
    min_size: f64,
    refine_passes: usize,
    cancel: &AtomicBool,
) -> Result<(Mesh, usize, usize), String> {
    let sdf_fn = |p: [f64; 3]| eff_sdf.eval(p);
    let regs: [(u32, &(dyn Fn([f64; 3]) -> f64 + Sync)); 1] = [(1u32, &sdf_fn)];

    let run_once = |h: f64, h_min: f64, passes: usize| -> Result<(Mesh, usize, usize, f64), String> {
        let params = MeshParams {
            shape,
            size: h,
            min_size: h_min.min(h),
            growth: 1.35,
        };
        let raw = mesh_implicit_multiregion_3d(&regs, (bbox[0], bbox[1]), &params, passes, Some(cancel))?;
        let raw_inv = count_inverted_tets(&raw);
        let (clean, pruned, kept_frac) = retain_largest_rigid_component(&raw);
        Ok((clean, raw_inv, pruned, kept_frac))
    };

    const MIN_KEPT_FRAC: f64 = 0.98;
    let (mut clean, mut raw_inv, mut pruned, mut kept_frac) =
        run_once(size, min_size, refine_passes)?;

    let needs_retry = clean.elems.len() < 16 || kept_frac < MIN_KEPT_FRAC || raw_inv > 0;
    if needs_retry && !cancel.load(Ordering::Relaxed) {
        let retry_size = (0.76 * size).max(0.0022);
        let retry_min = (0.74 * min_size).min(0.72 * retry_size).max(0.0018);
        let retry_passes = refine_passes.max(1);
        if let Ok((c2, inv2, pr2, kf2)) = run_once(retry_size, retry_min, retry_passes)
            && c2.elems.len() >= 16
            && (clean.elems.len() < 16
                || (kf2 >= MIN_KEPT_FRAC && kept_frac < MIN_KEPT_FRAC)
                || (kf2 > kept_frac + 1e-3 && inv2 <= raw_inv)
                || (inv2 < raw_inv && kf2 >= kept_frac - 1e-3))
        {
            clean = c2;
            raw_inv = inv2;
            pruned = pr2;
            kept_frac = kf2;
        }
    }

    if kept_frac < MIN_KEPT_FRAC {
        return Err(format!(
            "3D {shape:?} mesh is fragmented: largest face-connected rigid component retains only {:.1}% of solid elements (< {:.1}% required; kept={}, pruned={pruned}, raw_inv={raw_inv})",
            kept_frac * 100.0,
            MIN_KEPT_FRAC * 100.0,
            clean.elems.len()
        ));
    }

    if clean.elems.len() < 12 || clean.nodes.len() < 10 {
        return Err(format!(
            "3D {shape:?} mesh produced insufficient face-connected solid elements ({} elems, {} nodes; raw_inv={raw_inv}, pruned={pruned})",
            clean.elems.len(),
            clean.nodes.len()
        ));
    }
    Ok((clean, raw_inv, pruned))
}

/// Convenience wrapper meshing a single-region 3D implicit solid into a connected `Tet4` mesh.
fn mesh_solid_connected_tet4(
    eff_sdf: &Implicit3D,
    bbox: [[f64; 3]; 2],
    size: f64,
    min_size: f64,
    refine_passes: usize,
    cancel: &AtomicBool,
) -> Result<(Mesh, usize, usize), String> {
    mesh_solid_connected_tet(eff_sdf, bbox, ElemShape::Tet4, size, min_size, refine_passes, cancel)
}

/// Axis plane selector for 2D cross-section snapshot extraction from a 3D SDF.
#[derive(Clone, Copy, Debug)]
enum SlicePlane {
    /// Constant `x = coord`, horizontal axis = Y, vertical axis = Z.
    YzAtX(f64),
    /// Constant `y = coord`, horizontal axis = X, vertical axis = Z.
    XzAtY(f64),
}

/// Extracts a 2D cross-section [`TopologySnapshot`] (scalar field grid + smooth Marching Squares
/// contours via [`extract_contours_2d`]) from a 3D [`Implicit3D`].
fn extract_cross_section_snapshot(
    sdf: &Implicit3D,
    bbox_3d: [[f64; 3]; 2],
    plane: SlicePlane,
    nu: usize,
    nv: usize,
    region_name: &str,
    primary_label: &str,
    summary_metrics: BTreeMap<String, f64>,
) -> TopologySnapshot {
    let nu = nu.max(8);
    let nv = nv.max(8);
    let (u_min, u_max, v_min, v_max) = match plane {
        SlicePlane::YzAtX(_) => (bbox_3d[0][1], bbox_3d[1][1], bbox_3d[0][2], bbox_3d[1][2]),
        SlicePlane::XzAtY(_) => (bbox_3d[0][0], bbox_3d[1][0], bbox_3d[0][2], bbox_3d[1][2]),
    };
    let du = (u_max - u_min) / (nu - 1) as f64;
    let dv = (v_max - v_min) / (nv - 1) as f64;

    // DensityGrid2D evaluates `iso - rho`, so storing `-phi` with `iso = 0.0` reproduces `phi` exactly.
    let mut neg_phi = vec![0.0f64; nu * nv];
    // TopologySnapshot primary_field is stored row-major `row * nx + col` (`v` outer, `u` inner)
    // as a smooth solid indicator in `[0, 1]` for clean UI rendering.
    let mut primary_field = vec![0.0f64; nu * nv];
    let eps_smooth = 0.75 * du.abs().min(dv.abs()).max(1e-6);

    for i in 0..nu {
        let u = u_min + i as f64 * du;
        for j in 0..nv {
            let v = v_min + j as f64 * dv;
            let p = match plane {
                SlicePlane::YzAtX(x0) => [x0, u, v],
                SlicePlane::XzAtY(y0) => [u, y0, v],
            };
            let phi = sdf.eval(p);
            neg_phi[i * nv + j] = -phi;
            // Smooth indicator: 1 inside solid (phi < 0), 0 outside (phi > 0)
            primary_field[j * nu + i] = 1.0 / (1.0 + (phi / eps_smooth).exp());
        }
    }

    let slice_2d = Implicit2D::DensityGrid2D {
        origin: [u_min, v_min],
        dx: du,
        dy: dv,
        nx: nu,
        ny: nv,
        rho: neg_phi,
        iso: 0.0,
    };
    let bbox_2d = [[u_min, v_min], [u_max, v_max]];
    let raw_contours = extract_contours_2d(&slice_2d, bbox_2d, nu - 1, nv - 1, 0.0, 0);
    let contours: Vec<ContourPoly> = raw_contours
        .into_iter()
        .map(|c| ContourPoly {
            region: region_name.to_string(),
            closed: c.closed,
            pts: c.points,
        })
        .collect();

    TopologySnapshot {
        bbox_2d: ([u_min, v_min], [u_max, v_max]),
        grid_nx: nu,
        grid_ny: nv,
        primary_field,
        primary_label: primary_label.to_string(),
        overlay_fields: BTreeMap::new(),
        contours,
        summary_metrics,
        mesh_3d: None,
        annotations_2d: Vec::new(),
        extrusion_thickness_m: None,
        cad_assembly_id: None,
        volume_field_3d: None,
        annotations_3d: Vec::new(),
    }
}

/// Converts a sampled [`SdfGrid3D`] into a smooth `[0, 1]` solid indicator [`VolumeField3D`]
/// (`density = 1 / (1 + exp(phi / eps))`, so the `0.5` iso-surface matches `phi = 0`).
fn sdf_grid_to_volume_field_3d(grid: &SdfGrid3D) -> VolumeField3D {
    let h = grid.dx.abs().min(grid.dy.abs()).min(grid.dz.abs()).max(1e-6);
    let eps = 0.65 * h;
    let density: Vec<f32> = grid
        .phi
        .iter()
        .map(|&phi| {
            if phi.is_finite() {
                (1.0 / (1.0 + (phi / eps).clamp(-40.0, 40.0).exp())) as f32
            } else {
                0.0
            }
        })
        .collect();
    VolumeField3D {
        nx: grid.nx,
        ny: grid.ny,
        nz: grid.nz,
        origin: [
            grid.bbox[0][0] as f32,
            grid.bbox[0][1] as f32,
            grid.bbox[0][2] as f32,
        ],
        spacing: [grid.dx as f32, grid.dy as f32, grid.dz as f32],
        density,
        extra_fields: BTreeMap::new(),
    }
}

/// Spatial-hash inverse-distance-weighted (IDW) interpolation from nodal scalar samples
/// `(node_idx, position, value)` onto 3D surface vertices `surf_verts`.
fn idw_map_nodes_to_surface(
    valid_nodes: &[(usize, [f64; 3], f64)],
    surf_verts: &[[f64; 3]],
) -> Vec<f32> {
    let n_verts = surf_verts.len();
    if n_verts == 0 || valid_nodes.is_empty() {
        return Vec::new();
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &(_, p, _) in valid_nodes {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let span = (hi[0] - lo[0])
        .max(hi[1] - lo[1])
        .max(hi[2] - lo[2])
        .max(1e-4);
    let cell_h = (span / 20.0).max(1e-4);
    let inv_h = 1.0 / cell_h;
    let cell_key = |p: [f64; 3]| -> (i32, i32, i32) {
        (
            ((p[0] - lo[0]) * inv_h).floor() as i32,
            ((p[1] - lo[1]) * inv_h).floor() as i32,
            ((p[2] - lo[2]) * inv_h).floor() as i32,
        )
    };
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(valid_nodes.len());
    for (vi, &(_, p, _)) in valid_nodes.iter().enumerate() {
        grid.entry(cell_key(p)).or_default().push(vi);
    }

    let mut out = Vec::with_capacity(n_verts);
    let mut cands: Vec<(f64, f64)> = Vec::with_capacity(32);
    for &vp in surf_verts {
        let (cx, cy, cz) = cell_key(vp);
        cands.clear();
        for radius in [1i32, 2i32] {
            for ix in (cx - radius)..=(cx + radius) {
                for iy in (cy - radius)..=(cy + radius) {
                    for iz in (cz - radius)..=(cz + radius) {
                        if let Some(bucket) = grid.get(&(ix, iy, iz)) {
                            for &vi in bucket {
                                let (_, np, ns) = valid_nodes[vi];
                                let dx = vp[0] - np[0];
                                let dy = vp[1] - np[1];
                                let dz = vp[2] - np[2];
                                cands.push((dx * dx + dy * dy + dz * dz, ns));
                            }
                        }
                    }
                }
            }
            if !cands.is_empty() {
                break;
            }
        }
        if cands.is_empty() {
            let mut best_d2 = f64::INFINITY;
            let mut best_s = 0.0_f64;
            for &(_, np, ns) in valid_nodes {
                let dx = vp[0] - np[0];
                let dy = vp[1] - np[1];
                let dz = vp[2] - np[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_s = ns;
                }
            }
            out.push(best_s as f32);
            continue;
        }
        cands.sort_by(|a, b| a.0.total_cmp(&b.0));
        let k_use = cands.len().min(4);
        if cands[0].0 < 1e-22 {
            out.push(cands[0].1 as f32);
        } else {
            let mut w_sum = 0.0_f64;
            let mut ws_sum = 0.0_f64;
            for &(d2, s) in cands.iter().take(k_use) {
                let w = 1.0 / (d2 + 1e-18);
                w_sum += w;
                ws_sum += w * s;
            }
            out.push((ws_sum / w_sum.max(1e-30)).max(0.0) as f32);
        }
    }
    out
}

/// Maps nodal 3D displacement magnitude `|u_i| * 1e3` [mm] onto 3D surface vertices `surf_verts`.
fn map_tet_disp_to_surface_verts(
    mesh: &Mesh,
    displacements: &[f64],
    surf_verts: &[[f64; 3]],
) -> Vec<f32> {
    let n_nodes = mesh.nodes.len();
    if surf_verts.is_empty() || n_nodes == 0 || displacements.len() < 3 * n_nodes {
        return Vec::new();
    }
    let mut valid_nodes = Vec::with_capacity(n_nodes);
    for ni in 0..n_nodes {
        let ux = displacements[3 * ni];
        let uy = displacements[3 * ni + 1];
        let uz = displacements[3 * ni + 2];
        let mag_mm = (ux * ux + uy * uy + uz * uz).sqrt() * 1e3;
        if mag_mm.is_finite() {
            valid_nodes.push((ni, mesh.nodes[ni], mag_mm));
        }
    }
    idw_map_nodes_to_surface(&valid_nodes, surf_verts)
}

/// Builds a multi-field [`SurfaceMeshPreview`] populated with `"Von Mises Stress"` [MPa] and
/// `"Displacement"` [mm] in `vertex_fields` (mirroring von Mises stress into legacy
/// `vertex_scalars`).
fn surface_preview_multi_from_fea(
    surf: &SurfaceMesh3D,
    color: [u8; 4],
    label: &str,
    mesh: &Mesh,
    vm_elem_mpa: &[f64],
    displacements: &[f64],
) -> (Option<SurfaceMeshPreview>, f64, bool) {
    if surf.tris.is_empty() {
        return (None, 0.0, false);
    }
    let area = surf.surface_area();
    let watertight = surf.is_watertight_manifold();
    let mut fields = BTreeMap::new();
    let vm_v = map_tet_stress_to_surface_verts(mesh, vm_elem_mpa, &surf.verts);
    if vm_v.len() == surf.verts.len() {
        fields.insert("Von Mises Stress".to_string(), (vm_v, "MPa".to_string()));
    }
    let disp_v = map_tet_disp_to_surface_verts(mesh, displacements, &surf.verts);
    if disp_v.len() == surf.verts.len() {
        fields.insert("Displacement".to_string(), (disp_v, "mm".to_string()));
    }
    let preview = build_surface_mesh_preview_multi(
        surf,
        color,
        label,
        fields,
        Some("Von Mises Stress"),
    );
    (Some(preview), area, watertight)
}

// =================================================================================================
// 3D Boundary Shape-Velocity Adjoint Sensitivity Engine (Choi & Kim 2005; Allaire et al. 2004)
// =================================================================================================

/// 3D boundary shape-velocity sensitivities computed on a cleaved tetrahedral mesh.
///
/// # Governing Equations
/// For a parameterized 3D implicit solid $\Omega(\boldsymbol{\theta}) = \{\mathbf{x} : \phi(\mathbf{x}, \boldsymbol{\theta}) \le 0\}$
/// with outward boundary normal velocity
/// $$V_{n,m}(\mathbf{x}) = -\frac{\partial\phi / \partial\theta_m}{\max(\|\nabla\phi(\mathbf{x})\|,\, 10^{-12})}
///   \quad [\text{m / unit }\theta_m],$$
/// Hadamard's shape derivative theorem gives:
/// - **Volume & Mass sensitivity:**
///   $$\frac{\partial V}{\partial\theta_m} = \int_{\Gamma} V_{n,m}\,dS, \qquad
///     \frac{\partial m}{\partial\theta_m} = \rho \int_{\Gamma} V_{n,m}\,dS.$$
/// - **Self-adjoint Structural Compliance sensitivity** (for fixed Dirichlet supports and fixed
///   external tractions, where $2W_e = \boldsymbol{\sigma}_e : \boldsymbol{\varepsilon}_e =
///   E\,\mathbf{u}_e^T \hat{\mathbf{K}}_e \mathbf{u}_e / V_e$ is twice the element strain energy
///   density):
///   $$\frac{\partial c}{\partial\theta_m} = -\int_{\Gamma_{\text{free}}}
///     (\boldsymbol{\sigma} : \boldsymbol{\varepsilon})\,V_{n,m}\,dS.$$
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ShapeGrads3D {
    /// Mass sensitivity `dm / d(theta_m)` [kg / unit_theta].
    pub d_mass_d_theta: Vec<f64>,
    /// Volume sensitivity `dV / d(theta_m)` [m^3 / unit_theta].
    pub d_vol_d_theta: Vec<f64>,
    /// Compliance sensitivity `dc / d(theta_m)` [J / unit_theta].
    pub d_compliance_d_theta: Vec<f64>,
    /// Total integrated exterior boundary surface area [m^2].
    pub boundary_area_m2: f64,
    /// Number of exterior boundary triangles integrated.
    pub n_boundary_faces: usize,
}

/// Evaluates 3D boundary shape-velocity sensitivities for mass, volume, and structural compliance
/// over the exterior boundary triangles of a cleaved `Tet4` or `Tet10` mesh.
///
/// Pre-builds `base = builder(theta)` and central-difference perturbed SDFs `builder(theta ± h e_m)`
/// once (mathematically identical to [`crate::geom::implicit::parameterized_shape_velocity_3d`] at
/// every face centroid, while avoiding redundant DAG rebuilds across thousands of boundary faces).
#[allow(clippy::too_many_arguments)]
pub fn compute_shape_grads_3d<F>(
    mesh: &Mesh,
    ws: &SolidFemWorkspace,
    displacements: &[f64],
    e_pa: f64,
    rho_kg_m3: f64,
    builder: F,
    theta: &[f64],
    grad_eps: f64,
    param_eps: f64,
) -> ShapeGrads3D
where
    F: Fn(&[f64]) -> Option<Implicit3D>,
{
    let n_param = theta.len();
    if n_param == 0 || mesh.elems.is_empty() || ws.n_elems == 0 {
        return ShapeGrads3D::default();
    }
    let Some(base_sdf) = builder(theta) else {
        return ShapeGrads3D::default();
    };

    // 1. Identify exterior boundary triangular faces (faces belonging to exactly one tetrahedron).
    const TET_FACES: [[usize; 3]; 4] = [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]];
    let mut face_owner: HashMap<[u32; 3], (usize, [u32; 3], usize)> =
        HashMap::with_capacity(mesh.elems.len() * 2);
    for (ei, el) in mesh.elems.iter().enumerate() {
        if el.len() < 4 {
            continue;
        }
        for f in TET_FACES {
            let tri = [el[f[0]], el[f[1]], el[f[2]]];
            let mut key = tri;
            key.sort_unstable();
            face_owner
                .entry(key)
                .and_modify(|entry| entry.2 += 1)
                .or_insert((ei, tri, 1));
        }
    }

    // 2. Precompute element energy density `2 * W_e = sigma_e : eps_e = E * (u_e^T K_hat_e u_e) / V_e` [Pa]
    //    for all tetrahedra that own at least one exterior boundary triangle.
    let mut bdy_faces: Vec<(usize, [f64; 3], f64)> = Vec::new();
    let mut elem_sed: HashMap<usize, f64> = HashMap::new();
    for (_, &(ei, tri, count)) in &face_owner {
        if count != 1 {
            continue;
        }
        let a = mesh.nodes[tri[0] as usize];
        let b = mesh.nodes[tri[1] as usize];
        let c = mesh.nodes[tri[2] as usize];
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let area: f64 = 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        if !area.is_finite() || area <= 1e-18 {
            continue;
        }
        let cen = [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ];
        bdy_faces.push((ei, cen, area));
        elem_sed.entry(ei).or_insert_with(|| {
            if ei >= ws.n_elems || ws.ke_unit[ei].is_empty() {
                return 0.0;
            }
            let vol = ws.elem_volumes[ei];
            if !(vol > 1e-18) {
                return 0.0;
            }
            let n_edof = ws.n_edof;
            let mut u_e = Vec::with_capacity(n_edof);
            for &nd in &ws.elems[ei] {
                let base = nd as usize * ws.dpn;
                if base + ws.dpn > displacements.len() {
                    return 0.0;
                }
                for d in 0..ws.dpn {
                    u_e.push(displacements[base + d]);
                }
            }
            let ke = &ws.ke_unit[ei];
            let mut uku = 0.0;
            for r in 0..n_edof {
                let ur = u_e[r];
                let row_off = r * n_edof;
                let mut sum_c = 0.0;
                for c in 0..n_edof {
                    sum_c += ke[row_off + c] * u_e[c];
                }
                uku += ur * sum_c;
            }
            (e_pa * uku / vol).max(0.0)
        });
    }

    if bdy_faces.is_empty() {
        return ShapeGrads3D::default();
    }

    // 3. Build perturbed SDF pairs once per design variable.
    let h = param_eps.max(1e-7);
    let mut work = theta.to_vec();
    let mut pert_pairs: Vec<Option<(Implicit3D, Implicit3D, f64)>> = Vec::with_capacity(n_param);
    for m in 0..n_param {
        let orig = work[m];
        let step = h * orig.abs().max(1e-2);
        work[m] = orig + step;
        let sp = builder(&work);
        work[m] = orig - step;
        let sm = builder(&work);
        work[m] = orig;
        pert_pairs.push(match (sp, sm) {
            (Some(p), Some(n)) => Some((p, n, step)),
            _ => None,
        });
    }

    // 4. Integrate boundary shape derivatives across all exterior faces.
    let mut d_vol = vec![0.0; n_param];
    let mut d_comp = vec![0.0; n_param];
    let mut total_area = 0.0;
    for &(ei, cen, area) in &bdy_faces {
        total_area += area;
        let g = base_sdf.grad(cen, grad_eps);
        let sed = elem_sed.get(&ei).copied().unwrap_or(0.0);
        for m in 0..n_param {
            if let Some((ref sp, ref sm, step)) = pert_pairs[m] {
                let dphi = (sp.eval(cen) - sm.eval(cen)) / (2.0 * step);
                let vn = shape_velocity_3d(dphi, g);
                if vn.is_finite() {
                    d_vol[m] += vn * area;
                    d_comp[m] -= sed * vn * area;
                }
            }
        }
    }
    let d_mass: Vec<f64> = d_vol.iter().map(|&dv| dv * rho_kg_m3).collect();

    ShapeGrads3D {
        d_mass_d_theta: d_mass,
        d_vol_d_theta: d_vol,
        d_compliance_d_theta: d_comp,
        boundary_area_m2: total_area,
        n_boundary_faces: bdy_faces.len(),
    }
}

/// Evaluates Stage-0 mass shape sensitivity `dm / d(theta_m) = rho * int_Gamma V_{n,m} dS`
/// directly on an extracted 3D iso-surface mesh [`SurfaceMesh3D`].
fn compute_mass_shape_grad_on_surface<F>(
    surf: &SurfaceMesh3D,
    rho_kg_m3: f64,
    builder: F,
    theta: &[f64],
    grad_eps: f64,
    param_eps: f64,
) -> Vec<f64>
where
    F: Fn(&[f64]) -> Option<Implicit3D>,
{
    let n_param = theta.len();
    if n_param == 0 || surf.tris.is_empty() {
        return vec![0.0; n_param];
    }
    let Some(base_sdf) = builder(theta) else {
        return vec![0.0; n_param];
    };
    let h = param_eps.max(1e-7);
    let mut work = theta.to_vec();
    let mut pert_pairs: Vec<Option<(Implicit3D, Implicit3D, f64)>> = Vec::with_capacity(n_param);
    for m in 0..n_param {
        let orig = work[m];
        let step = h * orig.abs().max(1e-2);
        work[m] = orig + step;
        let sp = builder(&work);
        work[m] = orig - step;
        let sm = builder(&work);
        work[m] = orig;
        pert_pairs.push(match (sp, sm) {
            (Some(p), Some(n)) => Some((p, n, step)),
            _ => None,
        });
    }
    let mut d_vol = vec![0.0; n_param];
    for t in &surf.tris {
        let a = surf.verts[t[0] as usize];
        let b = surf.verts[t[1] as usize];
        let c = surf.verts[t[2] as usize];
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let area = 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        if !area.is_finite() || area <= 1e-18 {
            continue;
        }
        let cen = [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ];
        let g = base_sdf.grad(cen, grad_eps);
        for m in 0..n_param {
            if let Some((ref sp, ref sm, step)) = pert_pairs[m] {
                let dphi = (sp.eval(cen) - sm.eval(cen)) / (2.0 * step);
                let vn = shape_velocity_3d(dphi, g);
                if vn.is_finite() {
                    d_vol[m] += vn * area;
                }
            }
        }
    }
    d_vol.into_iter().map(|dv| dv * rho_kg_m3).collect()
}

/// High-fidelity quadratic `Tet10` static stress + modal verification report returned by
/// `verify_candidate_high_fidelity_tet10` on [`GearboxHousingTopOpt`], [`GradedTpmsPanelTopOpt`],
/// and [`CustomSolid3DTopOpt`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AssemblyHighFidelityReport {
    pub label: String,
    pub elem_shape: String,
    pub n_nodes: usize,
    pub n_elems: usize,
    pub inverted_tets: usize,
    pub mass_kg: f64,
    pub volume_cm3: f64,
    pub compliance_j: f64,
    pub max_von_mises_mpa: f64,
    pub ks_von_mises_mpa: f64,
    pub max_disp_mm: f64,
    pub bore_deflection_mm: Option<f64>,
    pub modal_freqs_hz: Vec<f64>,
    pub watertight_surface: bool,
    pub surface_area_m2: f64,
    pub meets_stress_limit: bool,
    pub meets_deflection_limit: Option<bool>,
    pub meets_freq_limit: Option<bool>,
    pub elapsed_ms: f64,
    /// High-resolution 3D surface preview populated with multi-field `vertex_fields`
    /// (`"Von Mises Stress"` [MPa], `"Displacement"` [mm]).
    pub surface_preview: Option<SurfaceMeshPreview>,
}

/// Maps element-wise `Tet4` von Mises stress `vm_elem_mpa` [MPa] onto 3D surface vertices
/// `surf_verts` [m] using volume-weighted nodal averaging on `mesh` followed by spatial-hash
/// inverse-distance weighting (IDW) over the nearest `Tet4` mesh nodes.
///
/// Produces a smooth, non-negative `Vec<f32>` in `[MPa]` matching `surf_verts.len()`.
fn map_tet_stress_to_surface_verts(
    mesh: &Mesh,
    vm_elem_mpa: &[f64],
    surf_verts: &[[f64; 3]],
) -> Vec<f32> {
    let n_verts = surf_verts.len();
    let n_nodes = mesh.nodes.len();
    if n_verts == 0 || n_nodes == 0 || mesh.elems.is_empty() || vm_elem_mpa.is_empty() {
        return Vec::new();
    }

    // 1. Volume-weighted nodal averaging of element von Mises stresses [MPa].
    let mut node_sum = vec![0.0_f64; n_nodes];
    let mut node_vol = vec![0.0_f64; n_nodes];
    let n_el = mesh.elems.len().min(vm_elem_mpa.len());
    for ei in 0..n_el {
        let el = &mesh.elems[ei];
        if el.len() < 4 {
            continue;
        }
        let vm = vm_elem_mpa[ei];
        if !vm.is_finite() {
            continue;
        }
        let vol = tet_volume(
            mesh.nodes[el[0] as usize],
            mesh.nodes[el[1] as usize],
            mesh.nodes[el[2] as usize],
            mesh.nodes[el[3] as usize],
        )
        .abs()
        .max(1e-18);
        for &nd in el.iter().take(4) {
            let idx = nd as usize;
            if idx < n_nodes {
                node_sum[idx] += vol * vm;
                node_vol[idx] += vol;
            }
        }
    }

    let mut valid_nodes: Vec<(usize, [f64; 3], f64)> = Vec::with_capacity(n_nodes);
    for ni in 0..n_nodes {
        if node_vol[ni] > 0.0 {
            let p = mesh.nodes[ni];
            let s = (node_sum[ni] / node_vol[ni]).max(0.0);
            valid_nodes.push((ni, p, s));
        }
    }
    idw_map_nodes_to_surface(&valid_nodes, surf_verts)
}

/// Builds a compact [`SurfaceMeshPreview`] with smooth vertex normals (and optional physics scalar
/// overlay) from an already-extracted [`SurfaceMesh3D`] for interactive 3D orbit viewing and export.
///
/// Returns `(preview, surface_area_m2, is_watertight_manifold)`.
fn surface_preview_from_mesh(
    surf: &SurfaceMesh3D,
    color: [u8; 4],
    label: &str,
    vertex_scalars: Option<(Vec<f32>, &str, &str)>,
) -> (Option<SurfaceMeshPreview>, f64, bool) {
    if surf.tris.is_empty() {
        return (None, 0.0, false);
    }
    let area = surf.surface_area();
    let watertight = surf.is_watertight_manifold();
    let preview = build_surface_mesh_preview(surf, color, label, vertex_scalars);
    (Some(preview), area, watertight)
}

// =================================================================================================
// Flagship Demo #2A: 3D Lights-Out Cast Ribbed Gearbox Housing (`GearboxHousingTopOpt`)
// =================================================================================================

/// Cached per-candidate state passed from Stage 0 -> Stage 1 -> Stage 2 of [`GearboxHousingTopOpt`].
struct GearboxStageState {
    params: GearboxHousingParams,
    eff_sdf: Implicit3D,
    bbox: [[f64; 3]; 2],
    mass_kg: f64,
    ws: Option<SolidFemWorkspace>,
    fixed_dofs: Option<Vec<(usize, f64)>>,
    stage0_surf: Option<SurfaceMesh3D>,
    stage0_snapshot: Option<TopologySnapshot>,
}

/// Flagship 3D parametric implicit ribbed cast gearbox housing topology optimization problem
/// implementing [`TopOptPhysics`].
///
/// # Design Vector `theta` (8 continuous SI variables `[m]`)
/// 0. `wall_t` — nominal housing shell wall thickness (`[0.0035, 0.016]` m)
/// 1. `rib_t` — external stiffening rib thickness (`[0.0030, 0.012]` m)
/// 2. `rib_h` — external stiffening rib height (`[0.0030, 0.022]` m)
/// 3. `fillet_r` — outer housing fillet radius (`[0.0040, 0.020]` m, scales rib & boss blend `k`)
/// 4. `boss_r` — outer bearing boss radius (`[0.0250, 0.044]` m)
/// 5. `flange_t` — bottom mounting flange thickness (`[0.0050, 0.018]` m)
/// 6. `housing_len_offset` — axial housing length offset $\Delta L_x$ (`[-0.025, 0.025]` m)
/// 7. `housing_h_offset` — vertical housing height offset $\Delta L_z$ (`[-0.018, 0.018]` m)
///
/// # Cascade Stages
/// - **Stage 0 (gate):** Lights-out SDF rebuild (`ribbed_gearbox_housing_3d`), single shared
///   [`SdfGrid3D`] driving 3D castability/DFM gate (`evaluate_dfm_3d_on_grid`), sub-voxel island
///   check, solid volume quadrature, 3D surface preview (`extract_surface_3d_from_grid`), and 2D
///   YZ mid-plane contour snapshot.
/// - **Stage 1 (gate):** 3D conforming `Tet4` static elasticity under helical-gear radial + axial
///   bearing reaction loads (`eval_compliance_and_ks_stress_unstructured` on
///   `SolidFemWorkspace::new_elastic_only`).
/// - **Stage 2 (optional):** 3D fundamental modal eigenfrequency (`eval_modal_unstructured`)
///   enforcing $f_1 \ge f_{1,\min}$.
#[derive(Clone, Debug)]
pub struct GearboxHousingTopOpt {
    pub name: String,
    /// Baseline fixed envelope, rib counts, bore geometry, and flange bolt layout.
    pub base_params: GearboxHousingParams,
    /// Young's modulus $E$ [Pa] (default `71.0e9` Pa — cast AlSi10Mg / A356-T6 aluminum).
    pub e_pa: f64,
    /// Poisson's ratio $\nu$ (default `0.33`).
    pub nu: f64,
    /// Material mass density $\rho$ [kg/m^3] (default `2680.0` kg/m^3).
    pub rho_kg_m3: f64,
    /// Allowable peak von Mises stress $\sigma_{\text{allow}}$ [Pa] (default `160.0e6` Pa).
    pub sigma_allow_pa: f64,
    /// Maximum allowable bearing-bore radial deflection [mm] (default `0.15` mm).
    pub max_bore_deflection_mm: f64,
    /// Minimum required fundamental natural frequency $f_{1,\min}$ [Hz] (default `350.0` Hz).
    pub min_freq_hz: f64,
    /// Helical gear radial bearing reaction load magnitude per shaft [N] (default `6000.0` N).
    pub bearing_radial_load_n: f64,
    /// Helical gear axial thrust load magnitude per shaft [N] (default `1800.0` N).
    pub bearing_axial_load_n: f64,
    /// Minimum required cast fillet radius [m] (default `0.005` m).
    pub min_fillet_m: f64,
    /// 3D DFM / castability specification checked in Stage 0.
    pub dfm_spec: DfmSpec,
    /// Target 3D `Tet4` element size [m] (default `0.020` m).
    pub mesh_size_m: f64,
    /// Minimum adaptive 3D `Tet4` element size near interfaces [m] (default `0.014` m).
    pub mesh_min_size_m: f64,
    /// Number of Rivara longest-edge refinement passes for 3D meshing (default `1`).
    pub mesh_refine_passes: usize,
    /// Enable Stage 2 3D modal frequency check (default `true`).
    pub enable_modal_stage: bool,
    /// Number of lowest natural modes requested in Stage 2 (default `3`).
    pub modal_nev: usize,
    /// Linear solver configuration for 3D elasticity.
    pub solver_opts: SolidSolverOptions,
}

impl Default for GearboxHousingTopOpt {
    fn default() -> Self {
        let dfm_spec = DfmSpec {
            min_wall_m: Some(0.0045),
            max_wall_m: Some(0.068),
            min_curvature_radius_m: None,
            min_clearance_m: None,
            max_overhang_deg: None,
            build_dir: [0.0, 0.0, 1.0],
            baseplate_z: None,
            min_draft_deg: Some(0.0),
            draw_dir: [0.0, 0.0, 1.0],
            draft_two_part_mold: true,
            check_islands: true,
            check_trapped_voids: true,
            radial_bridge: None,
            grid_res_2d: [64, 64],
            grid_res_3d: [28, 22, 20],
        };
        Self {
            name: "3D Cast Ribbed Gearbox Housing".to_string(),
            base_params: GearboxHousingParams::default(),
            e_pa: 71.0e9,
            nu: 0.33,
            rho_kg_m3: 2680.0,
            sigma_allow_pa: 180.0e6,
            max_bore_deflection_mm: 0.15,
            min_freq_hz: 350.0,
            bearing_radial_load_n: 6000.0,
            bearing_axial_load_n: 1800.0,
            min_fillet_m: 0.005,
            dfm_spec,
            mesh_size_m: 0.016,
            mesh_min_size_m: 0.009,
            mesh_refine_passes: 1,
            enable_modal_stage: true,
            modal_nev: 3,
            solver_opts: SolidSolverOptions {
                solver: SolidLinearSolver::Auto,
                cg_rtol: 1e-7,
                cg_max_iter: 10_000,
                cholesky_threshold: 50_000,
            },
        }
    }
}

impl GearboxHousingTopOpt {
    /// Decodes the 8-variable design vector `theta` into a [`GearboxHousingParams`] struct.
    pub fn params_from_theta(&self, theta: &[f64]) -> Result<GearboxHousingParams, String> {
        if theta.len() != 8 {
            return Err(format!(
                "GearboxHousingTopOpt expects 8 design variables, got {}",
                theta.len()
            ));
        }
        if theta.iter().any(|v| !v.is_finite()) {
            return Err("GearboxHousingTopOpt received non-finite design parameter".into());
        }
        let mut p = self.base_params.clone();
        let wall_t = theta[0].max(0.0015);
        let rib_t = theta[1].max(0.0015);
        let rib_h = theta[2].max(0.001);
        let fillet_r = theta[3].max(0.001);
        let boss_r = theta[4].max(p.bearing_bore_radius + 0.003);
        let flange_t = theta[5].max(0.002);
        let dx_off = theta[6];
        let dz_off = theta[7];

        p.wall_thickness = wall_t;
        p.rib_thickness = rib_t;
        p.rib_height = rib_h;
        p.outer_fillet = fillet_r;
        // Scale smooth blend radii proportionally to outer fillet so C2 blends stay well-conditioned
        p.rib_blend_k = (0.30 * fillet_r).clamp(0.002, 0.008);
        p.boss_blend_k = (0.38 * fillet_r).clamp(0.0025, 0.010);
        p.bearing_boss_radius = boss_r;
        p.flange_thickness = flange_t;
        p.outer_size[0] = (self.base_params.outer_size[0] + dx_off).max(0.10);
        p.outer_size[2] = (self.base_params.outer_size[2] + dz_off).max(0.09);
        Ok(p)
    }

    /// Builds the 3D multi-region SDF and effective solid SDF for `theta`.
    pub fn build_implicit(&self, theta: &[f64]) -> Result<(GearboxHousingParams, MultiRegionImplicit3D, Implicit3D, [[f64; 3]; 2]), String> {
        let params = self.params_from_theta(theta)?;
        let multi = ribbed_gearbox_housing_3d(&params);
        let eff = multi
            .to_effective_implicit(0.0)
            .ok_or_else(|| "ribbed_gearbox_housing_3d produced an empty implicit stack".to_string())?;
        let raw_bbox = multi
            .bbox()
            .ok_or_else(|| "ribbed_gearbox_housing_3d produced no bounding box".to_string())?;
        // Pad outward so all 6 faces of `bbox` are strictly outside the solid (phi > 0)
        let pad = 0.014;
        let bbox = pad_bbox_3d(raw_bbox, pad);
        Ok((params, multi, eff, bbox))
    }

    /// Selects pinned bottom-flange Dirichlet DOFs (`u_x = u_y = u_z = 0`) and assembles the
    /// opposing helical-gear radial + axial bearing reaction force vector `f` [N].
    fn build_bcs_and_loads(
        &self,
        mesh: &Mesh,
        params: &GearboxHousingParams,
        eff_mesh_size: f64,
    ) -> Result<(Vec<(usize, f64)>, Vec<f64>, Vec<usize>), String> {
        let n_nodes = mesh.nodes.len();
        if n_nodes == 0 {
            return Err("gearbox 3D mesh has zero nodes".into());
        }
        let hx = 0.5 * params.outer_size[0];
        let hy = 0.5 * params.outer_size[1];
        let hz = 0.5 * params.outer_size[2];
        let inner_hx = (hx - params.wall_thickness).max(0.002);
        let inner_hy = (hy - params.wall_thickness).max(0.002);

        // 1. Pin bottom mounting flange perimeter nodes (`z <= -hz + 0.5 * flange_t` and outside
        // the interior cavity footprint `|x| >= inner_hx || |y| >= inner_hy`) so interior sump
        // floor nodes are not artificially over-pinned.
        let z_cut = -hz + (0.5 * params.flange_thickness).max(0.003);
        let mut pinned_nodes: Vec<usize> = (0..n_nodes)
            .filter(|&i| {
                let p = mesh.nodes[i];
                p[2] <= z_cut && (p[0].abs() >= inner_hx || p[1].abs() >= inner_hy)
            })
            .collect();
        if pinned_nodes.len() < 6 {
            // Fallback 1: all nodes in the bottom flange Z-slice if perimeter is too sparse.
            pinned_nodes = (0..n_nodes)
                .filter(|&i| mesh.nodes[i][2] <= z_cut)
                .collect();
        }
        if pinned_nodes.len() < 6 {
            // Fallback 2: pin the lowest 5% (at least 12) nodes so rigid-body modes are strictly removed.
            let mut by_z: Vec<(f64, usize)> = mesh
                .nodes
                .iter()
                .enumerate()
                .map(|(i, p)| (p[2], i))
                .collect();
            by_z.sort_by(|a, b| a.0.total_cmp(&b.0));
            let take_n = (n_nodes / 20).clamp(12, n_nodes);
            pinned_nodes = by_z.into_iter().take(take_n).map(|(_, i)| i).collect();
        }
        let mut is_pinned = vec![false; n_nodes];
        let mut fixed_dofs = Vec::with_capacity(pinned_nodes.len() * 3);
        for &ni in &pinned_nodes {
            is_pinned[ni] = true;
            fixed_dofs.push((3 * ni, 0.0));
            fixed_dofs.push((3 * ni + 1, 0.0));
            fixed_dofs.push((3 * ni + 2, 0.0));
        }

        // 2. Apply helical-gear bearing reactions on the two parallel shaft bearing bores,
        // splitting 0.5 * F_shaft equally onto the -X and +X end-wall bearing seats so mesh
        // node-count asymmetry between end walls cannot introduce spurious yaw/pitch moments.
        let bore_r = params.bearing_bore_radius;
        let bore_tol = (0.65 * eff_mesh_size).max(0.0045);
        let mut f_vec = vec![0.0f64; 3 * n_nodes];
        let mut all_bore_nodes = Vec::new();

        // Separating radial load (+/-Y) + tangential vertical load (+Z) + opposing axial thrust (+/-X)
        let f_rad_y = 0.65 * self.bearing_radial_load_n;
        let f_tan_z = 0.76 * self.bearing_radial_load_n;
        let f_ax_x = self.bearing_axial_load_n;
        let shaft_loads = [
            [f_ax_x, -f_rad_y, f_tan_z],
            [-f_ax_x, f_rad_y, -0.5 * f_tan_z],
        ];

        for (shaft_idx, &yc) in params.bearing_offsets_y.iter().enumerate() {
            let load = shaft_loads[shaft_idx % 2];
            let half_load = [0.5 * load[0], 0.5 * load[1], 0.5 * load[2]];

            for &sx in &[-1.0_f64, 1.0_f64] {
                let mut side_nodes: Vec<usize> = (0..n_nodes)
                    .filter(|&i| {
                        if is_pinned[i] {
                            return false;
                        }
                        let is_bdy = mesh.boundary.get(i).copied().unwrap_or(true);
                        if !is_bdy {
                            return false;
                        }
                        let p = mesh.nodes[i];
                        let r_bore = (p[1] - yc).hypot(p[2]);
                        p[0] * sx >= inner_hx - bore_tol && (r_bore - bore_r).abs() <= bore_tol
                    })
                    .collect();

                if side_nodes.len() < 6 {
                    // Fallback: nearest non-pinned boundary nodes around this end wall's bearing-bore
                    // ring (`x ≈ sx * hx`) so 0.5 * F_shaft is smoothly distributed without spikes.
                    let mut dists: Vec<(f64, usize)> = (0..n_nodes)
                        .filter(|&i| {
                            !is_pinned[i]
                                && mesh.boundary.get(i).copied().unwrap_or(true)
                                && mesh.nodes[i][0] * sx >= 0.0
                        })
                        .map(|i| {
                            let p = mesh.nodes[i];
                            let dr = (p[1] - yc).hypot(p[2]) - bore_r;
                            let dx = p[0] - sx * hx;
                            (dr.hypot(dx), i)
                        })
                        .collect();
                    if dists.is_empty() {
                        dists = (0..n_nodes)
                            .filter(|&i| !is_pinned[i])
                            .map(|i| {
                                let p = mesh.nodes[i];
                                let dr = (p[1] - yc).hypot(p[2]) - bore_r;
                                let dx = p[0] - sx * hx;
                                (dr.hypot(dx), i)
                            })
                            .collect();
                    }
                    dists.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let target_n = 8.min(dists.len());
                    side_nodes = dists.into_iter().take(target_n).map(|(_, i)| i).collect();
                }

                if side_nodes.is_empty() {
                    return Err(format!(
                        "failed to identify bearing-bore load nodes on {}X end wall for shaft {}",
                        if sx > 0.0 { "+" } else { "-" },
                        shaft_idx
                    ));
                }
                let inv = 1.0 / side_nodes.len() as f64;
                for &ni in &side_nodes {
                    f_vec[3 * ni] += half_load[0] * inv;
                    f_vec[3 * ni + 1] += half_load[1] * inv;
                    f_vec[3 * ni + 2] += half_load[2] * inv;
                }
                all_bore_nodes.extend_from_slice(&side_nodes);
            }
        }
        if all_bore_nodes.is_empty() {
            return Err("failed to identify any bearing-bore load nodes on 3D gearbox mesh".into());
        }
        all_bore_nodes.sort_unstable();
        all_bore_nodes.dedup();
        Ok((fixed_dofs, f_vec, all_bore_nodes))
    }

    fn run_stage0(
        &self,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        let t0 = Instant::now();
        if cancel.load(Ordering::Relaxed) {
            return Err("GearboxHousingTopOpt Stage 0 cancelled".into());
        }

        let (params, _multi, eff_sdf, bbox) = self.build_implicit(theta)?;
        // Sample ONE shared 3D SDF grid and reuse it for DFM, sub-voxel island connectivity,
        // solid volume quadrature, and Newton-projected Marching Tetrahedra surface extraction.
        let nx = self.dfm_spec.grid_res_3d[0].max(8);
        let ny = self.dfm_spec.grid_res_3d[1].max(8);
        let nz = self.dfm_spec.grid_res_3d[2].max(8);
        let grid = SdfGrid3D::sample(&eff_sdf, bbox, nx, ny, nz);

        let mut dfm_query_spec = self.dfm_spec.clone();
        dfm_query_spec.check_islands = false;
        let dfm = evaluate_dfm_3d_on_grid(&grid, &eff_sdf, None, &dfm_query_spec);
        let islands = if self.dfm_spec.check_islands {
            grid.count_islands_subvoxel(0.45)
        } else {
            0
        };

        // Enforce measured opposing-normal DFM wall thickness directly (sharp-corner chord
        // grazing is filtered inside `dfm.rs` via opposing normal + interior midpoint checks).
        let dfm_min_wall_m = if dfm.min_wall_m.is_finite() {
            dfm.min_wall_m
        } else {
            0.0
        };

        let vol_m3 = grid.solid_volume();
        if !(vol_m3 > 0.0) || !vol_m3.is_finite() {
            return Err("gearbox implicit volume quadrature returned non-positive volume".into());
        }
        let mass_kg = vol_m3 * self.rho_kg_m3;

        let mut constraints = Vec::new();
        if let Some(t_min) = self.dfm_spec.min_wall_m {
            constraints.push(ConstraintMargin::ge(
                "dfm_min_wall_mm",
                dfm_min_wall_m * 1e3,
                t_min * 1e3,
                "mm",
            ));
        }
        if let Some(t_max) = self.dfm_spec.max_wall_m {
            constraints.push(ConstraintMargin::le(
                "dfm_max_wall_mm",
                dfm.max_wall_m * 1e3,
                t_max * 1e3,
                "mm",
            ));
        }
        constraints.push(ConstraintMargin::ge(
            "dfm_fillet_radius_mm",
            params.outer_fillet * 1e3,
            self.min_fillet_m * 1e3,
            "mm",
        ));
        if let Some(min_dr) = self.dfm_spec.min_draft_deg {
            constraints.push(ConstraintMargin::ge(
                "dfm_draft_deg",
                dfm.min_draft_deg,
                min_dr,
                "deg",
            ));
        }
        if self.dfm_spec.check_islands {
            constraints.push(ConstraintMargin::le(
                "dfm_floating_islands",
                islands as f64,
                0.0,
                "count",
            ));
        }
        if self.dfm_spec.check_trapped_voids {
            constraints.push(ConstraintMargin::le(
                "dfm_trapped_cavities",
                dfm.trapped_voids as f64,
                0.0,
                "count",
            ));
        }

        let mut metrics = BTreeMap::new();
        metrics.insert("exact_build".to_string(), 1.0);
        metrics.insert("mass_kg".to_string(), mass_kg);
        metrics.insert("volume_cm3".to_string(), vol_m3 * 1e6);
        metrics.insert("dfm_min_wall_mm".to_string(), dfm_min_wall_m * 1e3);
        metrics.insert("dfm_ray_min_wall_mm".to_string(), dfm_min_wall_m * 1e3);
        metrics.insert("dfm_max_wall_mm".to_string(), dfm.max_wall_m * 1e3);
        metrics.insert("dfm_min_draft_deg".to_string(), dfm.min_draft_deg);
        metrics.insert("dfm_islands".to_string(), islands as f64);
        metrics.insert("dfm_trapped_voids".to_string(), dfm.trapped_voids as f64);

        // Extract watertight 3D surface preview (aluminum silver) from the shared grid +
        // YZ mid-plane (x = 0) 2D slice so the inspector can toggle [3D Geometry | 2D Slice].
        let surf = extract_surface_3d_from_grid(&grid, Some(&eff_sdf), 0.0, 1);
        let (mesh_3d, surf_area_m2, watertight) = surface_preview_from_mesh(
            &surf,
            [182, 192, 204, 255],
            "Gearbox Housing 3D",
            None,
        );
        let mut snap_summary = BTreeMap::new();
        snap_summary.insert("volume_m3".to_string(), vol_m3);
        snap_summary.insert("surface_area_m2".to_string(), surf_area_m2);
        snap_summary.insert("watertight".to_string(), if watertight { 1.0 } else { 0.0 });
        snap_summary.insert("mass_kg".to_string(), mass_kg);
        snap_summary.insert("exact_build".to_string(), 1.0);
        let mut snapshot = extract_cross_section_snapshot(
            &eff_sdf,
            bbox,
            SlicePlane::YzAtX(0.0),
            44,
            36,
            "gearbox_housing",
            "solid_yz_midplane",
            snap_summary,
        );
        // Attach 2D YZ engineering annotations (input/output bearing bores + fixed base flange).
        let hx = 0.5 * params.outer_size[0];
        let hz = 0.5 * params.outer_size[2];
        let hy = 0.5 * params.outer_size[1];
        snapshot.annotations_2d.push(TopOptAnnotation2D::FixedEdge {
            a: [-(hy + params.flange_width), -hz],
            b: [hy + params.flange_width, -hz],
            label: "Base Mounting Flange".to_string(),
        });
        for (idx, &yc) in params.bearing_offsets_y.iter().enumerate() {
            snapshot.annotations_2d.push(TopOptAnnotation2D::PinHole {
                center: [yc, 0.0],
                radius: params.bearing_bore_radius,
                keep_in_radius: Some(params.bearing_boss_radius),
                label: if idx == 0 {
                    "Input Pinion Bore".to_string()
                } else {
                    "Output Bull-Gear Bore".to_string()
                },
            });
        }
        // Attach 3D engineering annotations (base mounting flange, bearing shaft axes, bearing loads).
        snapshot.annotations_3d.push(TopOptAnnotation3D::FixedSupport {
            center: [0.0, 0.0, (-hz + 0.5 * params.flange_thickness) as f32],
            half_extents: [
                (hx + params.flange_width) as f32,
                (hy + params.flange_width) as f32,
                (0.5 * params.flange_thickness) as f32,
            ],
            label: "Base Flange".to_string(),
        });
        let bore_len = (2.0 * (hx + params.bearing_boss_protrusion)) as f32;
        for (idx, &yc) in params.bearing_offsets_y.iter().enumerate() {
            snapshot.annotations_3d.push(TopOptAnnotation3D::CylinderAxis {
                origin: [0.0, yc as f32, 0.0],
                axis: [1.0, 0.0, 0.0],
                radius: params.bearing_bore_radius as f32,
                length: bore_len,
                label: if idx == 0 {
                    "Input Shaft Bore".to_string()
                } else {
                    "Output Shaft Bore".to_string()
                },
            });
            let dir = if idx == 0 {
                [0.25_f32, -0.60, 0.76]
            } else {
                [-0.25_f32, 0.60, -0.38]
            };
            snapshot.annotations_3d.push(TopOptAnnotation3D::ForceArrow {
                origin: [hx as f32, yc as f32, 0.0],
                dir,
                label: format!("F_brg{:.0}N", self.bearing_radial_load_n),
            });
        }
        snapshot.volume_field_3d = Some(sdf_grid_to_volume_field_3d(&grid));
        snapshot.mesh_3d = mesh_3d;

        let mut objectives = BTreeMap::new();
        objectives.insert("mass_kg".to_string(), mass_kg);

        let mut objective_grads = BTreeMap::new();
        if need_grads {
            let g_mass = compute_mass_shape_grad_on_surface(
                &surf,
                self.rho_kg_m3,
                |t| self.build_implicit(t).ok().map(|(_, _, eff, _)| eff),
                theta,
                5e-4,
                1e-4,
            );
            objective_grads.insert("mass_kg".to_string(), g_mass);
        }

        *state = Box::new(GearboxStageState {
            params,
            eff_sdf,
            bbox,
            mass_kg,
            ws: None,
            fixed_dofs: None,
            stage0_surf: Some(surf),
            stage0_snapshot: Some(snapshot.clone()),
        });

        Ok(StageOutcome {
            objectives,
            objective_grads,
            constraints,
            constraint_grads: Vec::new(),
            metrics,
            snapshot: Some(snapshot),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    /// Runs high-fidelity quadratic `Tet10` static stress + modal verification for candidate
    /// `theta`, returning an [`AssemblyHighFidelityReport`] with a high-resolution multi-field
    /// [`SurfaceMeshPreview`] (`"Von Mises Stress"` [MPa], `"Displacement"` [mm]).
    pub fn verify_candidate_high_fidelity_tet10(
        &self,
        theta: &[f64],
        cancel: &AtomicBool,
    ) -> Result<AssemblyHighFidelityReport, String> {
        let t0 = Instant::now();
        if cancel.load(Ordering::Relaxed) {
            return Err("GearboxHousingTopOpt Tet10 verification cancelled".into());
        }
        let (params, _multi, eff_sdf, bbox) = self.build_implicit(theta)?;
        let wall_ref = params.wall_thickness.min(params.flange_thickness).max(0.004);
        let eff_size = (0.88 * self.mesh_size_m).clamp(0.0085, 0.0155);
        let eff_min_size = (0.88 * self.mesh_min_size_m)
            .min(1.05 * wall_ref)
            .clamp(0.0055, 0.72 * eff_size);
        let eff_refine = self.mesh_refine_passes.max(1);

        let (mesh, _raw_inv, _pruned) = mesh_solid_connected_tet(
            &eff_sdf,
            bbox,
            ElemShape::Tet10,
            eff_size,
            eff_min_size,
            eff_refine,
            cancel,
        )?;
        let inv_tets = count_inverted_tets(&mesh);
        let (fixed_dofs, f_vec, bore_nodes) =
            self.build_bcs_and_loads(&mesh, &params, eff_size)?;

        let needs = WorkspaceNeeds {
            mass: self.enable_modal_stage,
            thermal: false,
            thermo_elastic: false,
        };
        let ws = SolidFemWorkspace::new_with_needs(
            &mesh,
            self.nu,
            PlaneKind::Strain,
            1.0,
            0.0,
            needs,
            None,
        )?;
        let vol_m3: f64 = ws.elem_volumes.iter().sum();
        let mass_kg = vol_m3 * self.rho_kg_m3;
        let rho_ones = vec![1.0; ws.n_elems];
        let mut cache = SolidSolverCache::default();
        let res = eval_compliance_and_ks_stress_unstructured(
            &ws,
            &rho_ones,
            StiffnessInterpolation::Simp {
                p: 1.0,
                e0: self.e_pa,
                e_min: self.e_pa * 1e-9,
            },
            0.0,
            StressAggregation::Ks {
                rho_ks: 12.0,
                sigma_ref: self.sigma_allow_pa,
            },
            &fixed_dofs,
            None,
            &f_vec,
            false,
            &self.solver_opts,
            &mut cache,
        )?;

        let u = &res.displacements;
        let mut max_disp_m = 0.0_f64;
        for ni in 0..mesh.nodes.len() {
            let d = (u[3 * ni] * u[3 * ni]
                + u[3 * ni + 1] * u[3 * ni + 1]
                + u[3 * ni + 2] * u[3 * ni + 2])
                .sqrt();
            if d > max_disp_m {
                max_disp_m = d;
            }
        }
        let mut max_bore_defl_m = 0.0_f64;
        for &ni in &bore_nodes {
            let ur = u[3 * ni + 1].hypot(u[3 * ni + 2]);
            if ur > max_bore_defl_m {
                max_bore_defl_m = ur;
            }
        }
        let max_bore_defl_mm = max_bore_defl_m * 1e3;

        let modal_freqs_hz = if self.enable_modal_stage {
            eval_modal_unstructured(
                &ws,
                &rho_ones,
                StiffnessInterpolation::Simp {
                    p: 1.0,
                    e0: self.e_pa,
                    e_min: 1.0,
                },
                MassInterpolation::Linear {
                    rho0: self.rho_kg_m3,
                    rho_min: 1e-6,
                },
                true,
                &[],
                &fixed_dofs,
                None,
                self.modal_nev.max(1),
                8.0,
                1e-4,
                200,
            )
            .map(|m| m.freqs_hz)
            .unwrap_or_default()
        } else {
            Vec::new()
        };

        let mut surf = extract_surface_3d(&eff_sdf, bbox, 64, 50, 42, 0.0, 2);
        if !surf.tris.is_empty() {
            fair_surface_taubin(&mut surf, 2, 0.28, -0.29, 0.70);
        }
        let elem_vm_mpa: Vec<f64> = res.elem_von_mises_pa.iter().map(|&s| s * 1e-6).collect();
        let (surface_preview, surface_area_m2, watertight_surface) = surface_preview_multi_from_fea(
            &surf,
            [182, 192, 204, 255],
            "Gearbox Housing 3D (Tet10 Verified)",
            &mesh,
            &elem_vm_mpa,
            u,
        );

        let max_vm_mpa = res.max_stress_pa * 1e-6;
        let allow_mpa = self.sigma_allow_pa * 1e-6;
        let meets_freq_limit = modal_freqs_hz.first().map(|&f1| f1 >= self.min_freq_hz);

        Ok(AssemblyHighFidelityReport {
            label: format!("{} (Tet10)", self.name),
            elem_shape: "Tet10".to_string(),
            n_nodes: mesh.nodes.len(),
            n_elems: mesh.elems.len(),
            inverted_tets: inv_tets,
            mass_kg,
            volume_cm3: vol_m3 * 1e6,
            compliance_j: res.compliance,
            max_von_mises_mpa: max_vm_mpa,
            ks_von_mises_mpa: res.aggregated_stress_pa * 1e-6,
            max_disp_mm: max_disp_m * 1e3,
            bore_deflection_mm: Some(max_bore_defl_mm),
            modal_freqs_hz,
            watertight_surface,
            surface_area_m2,
            meets_stress_limit: max_vm_mpa <= allow_mpa,
            meets_deflection_limit: Some(max_bore_defl_mm <= self.max_bore_deflection_mm),
            meets_freq_limit,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            surface_preview,
        })
    }

    /// Extracts a crisp, Taubin-faired high-resolution (`68 x 52 x 44`, `project_iters = 3`) 3D
    /// surface mesh preview for the winning gearbox housing candidate `theta`, optionally colored
    /// by element-wise `Tet4` von Mises stress `vm_elem_mpa` [MPa].
    pub fn extract_winner_surface_high_res(
        &self,
        theta: &[f64],
        vm_elem_mpa: Option<(&Mesh, &[f64])>,
    ) -> Option<SurfaceMeshPreview> {
        let (_params, _multi, eff_sdf, bbox) = self.build_implicit(theta).ok()?;
        let mut surf = extract_surface_3d(&eff_sdf, bbox, 68, 52, 44, 0.0, 3);
        if surf.tris.is_empty() {
            return None;
        }
        fair_surface_taubin(&mut surf, 2, 0.28, -0.29, 0.70);
        let scalars = vm_elem_mpa.and_then(|(mesh, vm)| {
            let s = map_tet_stress_to_surface_verts(mesh, vm, &surf.verts);
            (!s.is_empty()).then_some((s, "Von Mises Stress", "MPa"))
        });
        let (preview, _, _) =
            surface_preview_from_mesh(&surf, [182, 192, 204, 255], "Gearbox Housing 3D", scalars);
        preview
    }

    /// Evaluates the winning gearbox housing candidate `theta` at high surface resolution
    /// (`68 x 52 x 44`, `project_iters = 3`, crease-preserving Taubin fairing) and maps Stage-1
    /// 3D `Tet4` von Mises stress [MPa] onto the surface vertices for final visualization.
    pub fn eval_winner_high_res_preview(
        &self,
        theta: &[f64],
    ) -> Option<(SurfaceMeshPreview, BTreeMap<String, f64>)> {
        let (params, _multi, eff_sdf, bbox) = self.build_implicit(theta).ok()?;
        let mut surf = extract_surface_3d(&eff_sdf, bbox, 68, 52, 44, 0.0, 3);
        if surf.tris.is_empty() {
            return None;
        }
        fair_surface_taubin(&mut surf, 2, 0.28, -0.29, 0.70);

        let vol_m3 = surf.volume().abs();
        let area_m2 = surf.surface_area();
        let watertight = surf.is_watertight_manifold();
        let mut summary = BTreeMap::new();
        summary.insert("volume_m3".to_string(), vol_m3);
        summary.insert("surface_area_m2".to_string(), area_m2);
        summary.insert("watertight".to_string(), if watertight { 1.0 } else { 0.0 });
        summary.insert("mass_kg".to_string(), vol_m3 * self.rho_kg_m3);
        summary.insert("exact_build".to_string(), 1.0);

        // Attempt Stage-1 Tet4 elasticity solve to attach smooth von Mises stress coloring [MPa].
        let cancel = AtomicBool::new(false);
        let wall_ref = params.wall_thickness.min(params.flange_thickness).max(0.004);
        let eff_size = self.mesh_size_m.clamp(0.009, 0.016);
        let eff_min_size = self
            .mesh_min_size_m
            .min(1.10 * wall_ref)
            .clamp(0.0060, 0.72 * eff_size);
        let eff_refine = if eff_size > 1.25 * wall_ref {
            self.mesh_refine_passes.max(1)
        } else {
            self.mesh_refine_passes
        };

        let mut stress_scalars: Option<(Vec<f32>, &str, &str)> = None;
        if let Ok((mesh, _, _)) = mesh_solid_connected_tet4(
            &eff_sdf,
            bbox,
            eff_size,
            eff_min_size,
            eff_refine,
            &cancel,
        ) && let Ok((fixed_dofs, f_vec, bore_nodes)) =
            self.build_bcs_and_loads(&mesh, &params, eff_size)
            && let Ok(ws) = SolidFemWorkspace::new_elastic_only(&mesh, self.nu, PlaneKind::Strain, 1.0)
        {
            let rho_ones = vec![1.0; ws.n_elems];
            let mut cache = SolidSolverCache::default();
            if let Ok(res) = eval_compliance_and_ks_stress_unstructured(
                &ws,
                &rho_ones,
                StiffnessInterpolation::Simp {
                    p: 1.0,
                    e0: self.e_pa,
                    e_min: self.e_pa * 1e-9,
                },
                0.0,
                StressAggregation::Ks {
                    rho_ks: 12.0,
                    sigma_ref: self.sigma_allow_pa,
                },
                &fixed_dofs,
                None,
                &f_vec,
                false,
                &self.solver_opts,
                &mut cache,
            ) && res.compliance.is_finite()
                && res.compliance > 0.0
            {
                let elem_vm_mpa: Vec<f64> =
                    res.elem_von_mises_pa.iter().map(|&s| s * 1e-6).collect();
                let verts_vm = map_tet_stress_to_surface_verts(&mesh, &elem_vm_mpa, &surf.verts);
                if !verts_vm.is_empty() {
                    stress_scalars = Some((verts_vm, "Von Mises Stress", "MPa"));
                }
                let mut max_bore_defl_m = 0.0_f64;
                for &ni in &bore_nodes {
                    let ur = res.displacements[3 * ni + 1].hypot(res.displacements[3 * ni + 2]);
                    if ur > max_bore_defl_m {
                        max_bore_defl_m = ur;
                    }
                }
                summary.insert("compliance_j".to_string(), res.compliance);
                summary.insert("max_von_mises_mpa".to_string(), res.max_stress_pa * 1e-6);
                summary.insert("bore_deflection_mm".to_string(), max_bore_defl_m * 1e3);
            }
        }

        let (preview_opt, _, _) = surface_preview_from_mesh(
            &surf,
            [182, 192, 204, 255],
            "Gearbox Housing 3D",
            stress_scalars,
        );
        preview_opt.map(|p| (p, summary))
    }

    fn run_stage1(
        &self,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        let t0 = Instant::now();
        if cancel.load(Ordering::Relaxed) {
            return Err("GearboxHousingTopOpt Stage 1 cancelled".into());
        }

        if state.downcast_ref::<GearboxStageState>().is_none() {
            let _ = self.run_stage0(theta, false, state, cancel)?;
        }
        let st = state
            .downcast_mut::<GearboxStageState>()
            .ok_or_else(|| "internal state downcast error in GearboxHousingTopOpt".to_string())?;

        // Wall-thickness-aware adaptive sizing so coarse external mesh settings still resolve
        // thin housing walls and bearing bosses into a single face-connected SPD Tet4 mesh.
        let wall_ref = st
            .params
            .wall_thickness
            .min(st.params.flange_thickness)
            .max(0.004);
        let eff_size = self.mesh_size_m.clamp(0.009, 0.016);
        let eff_min_size = self
            .mesh_min_size_m
            .min(1.10 * wall_ref)
            .clamp(0.0060, 0.72 * eff_size);
        let eff_refine = if eff_size > 1.25 * wall_ref {
            self.mesh_refine_passes.max(1)
        } else {
            self.mesh_refine_passes
        };

        let (mesh, raw_inv_tets, pruned_elems) = mesh_solid_connected_tet4(
            &st.eff_sdf,
            st.bbox,
            eff_size,
            eff_min_size,
            eff_refine,
            cancel,
        )?;
        let inv_tets = count_inverted_tets(&mesh);

        let (fixed_dofs, f_vec, bore_nodes) =
            self.build_bcs_and_loads(&mesh, &st.params, eff_size)?;
        let ws = SolidFemWorkspace::new_elastic_only(&mesh, self.nu, PlaneKind::Strain, 1.0)?;
        let mesh_vol: f64 = ws.elem_volumes.iter().sum();
        let mesh_mass_kg = mesh_vol * self.rho_kg_m3;
        if mesh_mass_kg > 0.0 && mesh_mass_kg.is_finite() {
            st.mass_kg = mesh_mass_kg;
        }

        let rho_ones = vec![1.0; ws.n_elems];
        let mut cache = SolidSolverCache::default();
        let res = eval_compliance_and_ks_stress_unstructured(
            &ws,
            &rho_ones,
            StiffnessInterpolation::Simp {
                p: 1.0,
                e0: self.e_pa,
                e_min: self.e_pa * 1e-9,
            },
            0.0,
            StressAggregation::Ks {
                rho_ks: 12.0,
                sigma_ref: self.sigma_allow_pa,
            },
            &fixed_dofs,
            None,
            &f_vec,
            false,
            &self.solver_opts,
            &mut cache,
        )?;

        let u = &res.displacements;
        let mut max_bore_defl_m = 0.0f64;
        for &ni in &bore_nodes {
            let ur = u[3 * ni + 1].hypot(u[3 * ni + 2]);
            if ur > max_bore_defl_m {
                max_bore_defl_m = ur;
            }
        }
        let max_bore_defl_mm = max_bore_defl_m * 1e3;

        let max_vm_mpa = res.max_stress_pa * 1e-6;
        let ks_vm_mpa = res.aggregated_stress_pa * 1e-6;
        let allow_mpa = self.sigma_allow_pa * 1e-6;
        if !res.compliance.is_finite()
            || !(res.compliance > 0.0)
            || !max_vm_mpa.is_finite()
            || !max_bore_defl_mm.is_finite()
        {
            return Err(format!(
                "3D gearbox Tet4 elasticity produced non-physical response (compliance={}, max_vm_mpa={}, bore_deflection_mm={})",
                res.compliance, max_vm_mpa, max_bore_defl_mm
            ));
        }

        let constraints = vec![
            ConstraintMargin::le("max_von_mises_mpa", max_vm_mpa, allow_mpa, "MPa"),
            ConstraintMargin::le(
                "bore_deflection_mm",
                max_bore_defl_mm,
                self.max_bore_deflection_mm,
                "mm",
            ),
        ];

        let mut objectives = BTreeMap::new();
        objectives.insert("mass_kg".to_string(), st.mass_kg);
        objectives.insert("compliance_j".to_string(), res.compliance);

        let mut metrics = BTreeMap::new();
        metrics.insert("compliance_j".to_string(), res.compliance);
        metrics.insert("max_von_mises_mpa".to_string(), max_vm_mpa);
        metrics.insert("ks_von_mises_mpa".to_string(), ks_vm_mpa);
        metrics.insert("bore_deflection_mm".to_string(), max_bore_defl_mm);
        metrics.insert("mesh_nodes".to_string(), ws.n_nodes as f64);
        metrics.insert("mesh_elems".to_string(), ws.n_elems as f64);
        metrics.insert("inverted_tets".to_string(), inv_tets as f64);
        metrics.insert("raw_inverted_tets".to_string(), raw_inv_tets as f64);
        metrics.insert("pruned_disconnected_elems".to_string(), pruned_elems as f64);
        metrics.insert("mesh_mass_kg".to_string(), st.mass_kg);

        let elem_vm_mpa: Vec<f64> = res.elem_von_mises_pa.iter().map(|&s| s * 1e-6).collect();
        let stage1_snapshot = st.stage0_snapshot.clone().map(|mut snap| {
            if let Some(surf) = st.stage0_surf.as_ref() {
                let (preview, _, _) = surface_preview_multi_from_fea(
                    surf,
                    [182, 192, 204, 255],
                    "Gearbox Housing 3D",
                    &mesh,
                    &elem_vm_mpa,
                    u,
                );
                if preview.is_some() {
                    snap.mesh_3d = preview;
                }
            }
            snap.summary_metrics
                .insert("mass_kg".to_string(), st.mass_kg);
            snap.summary_metrics
                .insert("compliance_j".to_string(), res.compliance);
            snap.summary_metrics
                .insert("max_von_mises_mpa".to_string(), max_vm_mpa);
            snap.summary_metrics
                .insert("bore_deflection_mm".to_string(), max_bore_defl_mm);
            snap
        });

        let mut objective_grads = BTreeMap::new();
        if need_grads {
            let sg = compute_shape_grads_3d(
                &mesh,
                &ws,
                u,
                self.e_pa,
                self.rho_kg_m3,
                |t| self.build_implicit(t).ok().map(|(_, _, eff, _)| eff),
                theta,
                5e-4,
                1e-4,
            );
            objective_grads.insert("mass_kg".to_string(), sg.d_mass_d_theta);
            objective_grads.insert("compliance_j".to_string(), sg.d_compliance_d_theta);
        }

        st.ws = Some(ws);
        st.fixed_dofs = Some(fixed_dofs);

        Ok(StageOutcome {
            objectives,
            objective_grads,
            constraints,
            constraint_grads: Vec::new(),
            metrics,
            snapshot: stage1_snapshot,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    fn run_stage2(
        &self,
        theta: &[f64],
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        let t0 = Instant::now();
        if cancel.load(Ordering::Relaxed) {
            return Err("GearboxHousingTopOpt Stage 2 cancelled".into());
        }

        let has_ws = state
            .downcast_ref::<GearboxStageState>()
            .is_some_and(|s| s.ws.is_some() && s.fixed_dofs.is_some());
        if !has_ws {
            let _ = self.run_stage1(theta, false, state, cancel)?;
        }
        let st = state
            .downcast_mut::<GearboxStageState>()
            .ok_or_else(|| "internal state downcast error in GearboxHousingTopOpt Stage 2".to_string())?;
        {
            let ws_mut = st
                .ws
                .as_mut()
                .ok_or_else(|| "missing SolidFemWorkspace for GearboxHousingTopOpt Stage 2".to_string())?;
            if ws_mut.me_lumped_diag.first().is_none_or(|d| d.is_empty()) {
                // Lazily populate exact HRZ-lumped Tet4 unit mass (V_e / 4 per node per DOF)
                // when Stage 1 constructed an elastic-only workspace.
                let n_edof = ws_mut.n_edof;
                let inv_nn = 1.0 / (ws_mut.n_elem_nodes.max(1) as f64);
                for (ei, &vol) in ws_mut.elem_volumes.iter().enumerate() {
                    ws_mut.me_lumped_diag[ei] = vec![vol * inv_nn; n_edof];
                }
            }
        }
        let ws = st
            .ws
            .as_ref()
            .ok_or_else(|| "missing SolidFemWorkspace for GearboxHousingTopOpt Stage 2".to_string())?;
        let fixed_dofs = st
            .fixed_dofs
            .as_ref()
            .ok_or_else(|| "missing fixed_dofs for GearboxHousingTopOpt Stage 2".to_string())?;

        let rho_ones = vec![1.0; ws.n_elems];
        let modal = eval_modal_unstructured(
            ws,
            &rho_ones,
            StiffnessInterpolation::Simp {
                p: 1.0,
                e0: self.e_pa,
                e_min: 1.0,
            },
            MassInterpolation::Linear {
                rho0: self.rho_kg_m3,
                rho_min: 1e-6,
            },
            true,
            &[],
            fixed_dofs,
            None,
            self.modal_nev.max(1),
            8.0,
            1e-4,
            200,
        )?;

        let f1_hz = modal.freqs_hz.first().copied().unwrap_or(0.0);
        let constraints = vec![ConstraintMargin::ge(
            "min_freq_hz",
            f1_hz,
            self.min_freq_hz,
            "Hz",
        )];

        let mut metrics = BTreeMap::new();
        for (idx, &f_hz) in modal.freqs_hz.iter().enumerate() {
            metrics.insert(format!("f{}_hz", idx + 1), f_hz);
        }

        Ok(StageOutcome {
            objectives: BTreeMap::new(),
            objective_grads: BTreeMap::new(),
            constraints,
            constraint_grads: Vec::new(),
            metrics,
            snapshot: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }
}

impl TopOptPhysics for GearboxHousingTopOpt {
    fn name(&self) -> &str {
        &self.name
    }

    fn stages(&self) -> Vec<EvalStageSpec> {
        let mut stages = vec![
            EvalStageSpec {
                name: "SDF Rebuild & Castability/DFM Gate".to_string(),
                nominal_ms: 4.0,
                gate: true,
            },
            EvalStageSpec {
                name: "3D Tet4 Bearing-Load Static Stress & Stiffness".to_string(),
                nominal_ms: 120.0,
                gate: true,
            },
        ];
        if self.enable_modal_stage {
            stages.push(EvalStageSpec {
                name: "3D Fundamental Modal Frequency".to_string(),
                nominal_ms: 160.0,
                gate: false,
            });
        }
        stages
    }

    fn objective_specs(&self) -> Vec<(String, bool, String)> {
        vec![
            ("mass_kg".to_string(), true, "kg".to_string()),
            ("compliance_j".to_string(), true, "J".to_string()),
        ]
    }

    fn var_bounds(&self) -> Vec<(String, f64, f64)> {
        vec![
            ("wall_t".to_string(), 0.0040, 0.014),
            ("rib_t".to_string(), 0.0038, 0.011),
            ("rib_h".to_string(), 0.0040, 0.020),
            ("fillet_r".to_string(), 0.0040, 0.020),
            ("boss_r".to_string(), 0.0255, 0.0355),
            ("flange_t".to_string(), 0.0055, 0.016),
            ("housing_len_offset".to_string(), -0.020, 0.020),
            ("housing_h_offset".to_string(), -0.014, 0.014),
        ]
    }

    fn baseline(&self) -> Option<Vec<f64>> {
        let b = &self.base_params;
        Some(vec![
            b.wall_thickness,
            b.rib_thickness,
            b.rib_height,
            b.outer_fillet,
            b.bearing_boss_radius,
            b.flange_thickness,
            0.0,
            0.0,
        ])
    }

    fn eval_stage(
        &self,
        stage_idx: usize,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        match stage_idx {
            0 => self.run_stage0(theta, need_grads, state, cancel),
            1 => self.run_stage1(theta, need_grads, state, cancel),
            2 if self.enable_modal_stage => self.run_stage2(theta, state, cancel),
            _ => Err(format!(
                "GearboxHousingTopOpt: invalid stage index {stage_idx}"
            )),
        }
    }
}

// =================================================================================================
// Lights-Out 3D Rebuild Reliability Benchmark
// =================================================================================================

/// Telemetry report returned by [`run_lights_out_rebuild_benchmark`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RebuildBenchmarkReport {
    pub n_samples: usize,
    pub exact_builds: usize,
    pub watertight_surfaces: usize,
    pub zero_inverted_tet_meshes: usize,
    pub total_elapsed_ms: f64,
    pub mean_rebuild_ms: f64,
    pub mean_surface_ms: f64,
    pub mean_tet_mesh_ms: f64,
    pub min_volume_cm3: f64,
    pub max_volume_cm3: f64,
}

/// Runs `n_samples` Sobol perturbations across the full 8-variable design box of
/// [`ribbed_gearbox_housing_3d`], verifying:
/// 1. **100% lights-out SDF rebuild** (finite field, positive enclosed volume),
/// 2. **Watertight closed 2-manifold surface extraction** via [`extract_surface_3d`], and
/// 3. **Zero-inverted 3D conforming `Tet4` meshing** via [`mesh_implicit_multiregion_3d`].
pub fn run_lights_out_rebuild_benchmark(n_samples: usize) -> RebuildBenchmarkReport {
    run_lights_out_rebuild_benchmark_impl(n_samples, None)
}

fn run_lights_out_rebuild_benchmark_impl(
    n_samples: usize,
    cancel: Option<&AtomicBool>,
) -> RebuildBenchmarkReport {
    struct SampleOutcome {
        exact_build: bool,
        watertight_surface: bool,
        zero_inverted_tet_mesh: bool,
        rebuild_ms: f64,
        surface_ms: f64,
        tet_ms: f64,
        vol_cm3: Option<f64>,
    }

    let t_total = Instant::now();
    let problem = GearboxHousingTopOpt::default();
    let bounds = problem.var_bounds();
    let d = bounds.len();
    let n = n_samples.max(1);

    let mut sobol = SobolSeq::new(d, true, 0x6E4B_0F2A_3109_5511);
    let unit_pts = sobol.draw(n);

    let mesh_params = MeshParams {
        shape: ElemShape::Tet4,
        size: 0.024,
        min_size: 0.018,
        growth: 1.4,
    };

    let eval_sample = |u: &Vec<f64>| -> SampleOutcome {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return SampleOutcome {
                exact_build: false,
                watertight_surface: false,
                zero_inverted_tet_mesh: false,
                rebuild_ms: 0.0,
                surface_ms: 0.0,
                tet_ms: 0.0,
                vol_cm3: None,
            };
        }

        let theta: Vec<f64> = bounds
            .iter()
            .enumerate()
            .map(|(j, &(_, lo, hi))| lo + u[j] * (hi - lo))
            .collect();

        let tr = Instant::now();
        let built = problem.build_implicit(&theta);
        let rebuild_ms = tr.elapsed().as_secs_f64() * 1e3;

        let Ok((_params, _multi, eff_sdf, bbox)) = built else {
            return SampleOutcome {
                exact_build: false,
                watertight_surface: false,
                zero_inverted_tet_mesh: false,
                rebuild_ms,
                surface_ms: 0.0,
                tet_ms: 0.0,
                vol_cm3: None,
            };
        };

        // Sanity probe: cavity center must be void (> 0) and outer corner of padded bbox must be void
        let c_val = eff_sdf.eval([0.0, 0.0, 0.0]);
        let far_val = eff_sdf.eval(bbox[1]);
        let exact_build = c_val.is_finite() && c_val > 0.0 && far_val.is_finite() && far_val > 0.0;

        // Watertight Marching Tetrahedra surface extraction
        let ts = Instant::now();
        let surf = extract_surface_3d(&eff_sdf, bbox, 22, 18, 16, 0.0, 1);
        let surface_ms = ts.elapsed().as_secs_f64() * 1e3;
        let vol_m3 = surf.volume();
        let (watertight_surface, vol_cm3) =
            if surf.is_watertight_manifold() && vol_m3.is_finite() && vol_m3 > 0.0 {
                (true, Some(vol_m3 * 1e6))
            } else {
                (false, None)
            };

        // Conforming 3D Tet4 lattice-cleaved mesh check
        let tm = Instant::now();
        let sdf_fn = |p: [f64; 3]| eff_sdf.eval(p);
        let regs: [(u32, &(dyn Fn([f64; 3]) -> f64 + Sync)); 1] = [(1u32, &sdf_fn)];
        let mesh_res =
            mesh_implicit_multiregion_3d(&regs, (bbox[0], bbox[1]), &mesh_params, 0, cancel);
        let tet_ms = tm.elapsed().as_secs_f64() * 1e3;
        let zero_inverted_tet_mesh = matches!(
            mesh_res,
            Ok(mesh) if !mesh.elems.is_empty() && count_inverted_tets(&mesh) == 0
        );

        SampleOutcome {
            exact_build,
            watertight_surface,
            zero_inverted_tet_mesh,
            rebuild_ms,
            surface_ms,
            tet_ms,
            vol_cm3,
        }
    };

    // Parallelize across independent Sobol samples when not already on a rayon worker thread;
    // `collect()` preserves deterministic index order for reduction.
    let outcomes: Vec<SampleOutcome> =
        if rayon::current_thread_index().is_none() && unit_pts.len() > 1 {
            use rayon::prelude::*;
            unit_pts.par_iter().map(eval_sample).collect()
        } else {
            unit_pts.iter().map(eval_sample).collect()
        };

    let mut exact_builds = 0usize;
    let mut watertight_surfaces = 0usize;
    let mut zero_inverted_tet_meshes = 0usize;
    let mut sum_rebuild_ms = 0.0f64;
    let mut sum_surface_ms = 0.0f64;
    let mut sum_tet_ms = 0.0f64;
    let mut min_vol_cm3 = f64::INFINITY;
    let mut max_vol_cm3 = 0.0f64;

    for o in &outcomes {
        if o.exact_build {
            exact_builds += 1;
        }
        if o.watertight_surface {
            watertight_surfaces += 1;
        }
        if o.zero_inverted_tet_mesh {
            zero_inverted_tet_meshes += 1;
        }
        sum_rebuild_ms += o.rebuild_ms;
        sum_surface_ms += o.surface_ms;
        sum_tet_ms += o.tet_ms;
        if let Some(v) = o.vol_cm3 {
            min_vol_cm3 = min_vol_cm3.min(v);
            max_vol_cm3 = max_vol_cm3.max(v);
        }
    }

    if !min_vol_cm3.is_finite() {
        min_vol_cm3 = 0.0;
    }

    RebuildBenchmarkReport {
        n_samples: n,
        exact_builds,
        watertight_surfaces,
        zero_inverted_tet_meshes,
        total_elapsed_ms: t_total.elapsed().as_secs_f64() * 1e3,
        mean_rebuild_ms: sum_rebuild_ms / n as f64,
        mean_surface_ms: sum_surface_ms / n as f64,
        mean_tet_mesh_ms: sum_tet_ms / n as f64,
        min_volume_cm3: min_vol_cm3,
        max_volume_cm3: max_vol_cm3,
    }
}

// =================================================================================================
// Flagship Demo #2B: Mode D Spatially Graded TPMS Sandwich Panel (`GradedTpmsPanelTopOpt`)
// =================================================================================================

/// Structural loading mode for [`GradedTpmsPanelTopOpt`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TpmsPanelLoadMode {
    /// Clamped at `x = -lx/2`, transverse shear load `-F_z` distributed at `x = +lx/2`.
    #[default]
    CantileverBend,
    /// Fixed at bottom skin `z = -lz/2`, uniform compressive load `-F_z` on top skin `z = +lz/2`.
    Compression,
    /// Simply supported along `x = ±lx/2` bottom edges, downward central load `-F_z` at `x ≈ 0, z = +lz/2`.
    ThreePointBend,
}

struct TpmsStageState {
    eff_sdf: Implicit3D,
    bbox: [[f64; 3]; 2],
    mass_kg: f64,
    stage0_surf: Option<SurfaceMesh3D>,
    stage0_snapshot: Option<TopologySnapshot>,
}

/// Mode D spatially graded 3D Triply Periodic Minimal Surface (TPMS) sandwich panel evaluator
/// implementing [`TopOptPhysics`].
///
/// # Design Vector `theta` (6 continuous parameters)
/// 0. `base_thickness` — nominal TPMS sheet thickness $t_0$ (`[0.0010, 0.0042]` m)
/// 1. `grade_x` — linear axial thickness grading $c_x$ (`[-0.03, 0.03]` m/m)
/// 2. `grade_z` — linear through-thickness grading $c_z$ (`[-0.04, 0.04]` m/m)
/// 3. `grade_x2` — quadratic axial grading $c_{x^2}$ (`[-0.8, 0.8]` 1/m)
/// 4. `grade_r` — radial thickness grading $c_r$ (`[-0.03, 0.03]` m/m)
/// 5. `skin_thickness` — top and bottom face-sheet thickness (`[0.0010, 0.0040]` m)
///
/// # Cascade Stages
/// - **Stage 0 (gate):** Single shared [`SdfGrid3D`] driving LPBF DfAM gate (minimum graded strut
///   thickness, downward-facing overhang area fraction relative to build direction `+Z` computed on
///   the Newton-projected zero-isosurface mesh, zero floating islands, zero trapped powder voids),
///   mass quadrature, 3D surface preview, and XZ mid-plane contour snapshot.
/// - **Stage 1 (gate):** 3D conforming `Tet4` elasticity solve
///   (`eval_compliance_and_ks_stress_unstructured` on `SolidFemWorkspace::new_elastic_only`)
///   emitting objectives `("mass_kg", "compliance_j")` and stress constraint
///   `max_von_mises_mpa <= sigma_allow_mpa`.
#[derive(Clone, Debug)]
pub struct GradedTpmsPanelTopOpt {
    pub name: String,
    /// TPMS lattice family (`Gyroid`, `SchwarzP`, `Diamond`, or `Lidinoid`).
    pub tpms_kind: TpmsKind,
    /// Panel envelope `[lx, ly, lz]` [m] centered at the origin (default `[0.08, 0.04, 0.024]` m).
    pub panel_size: [f64; 3],
    /// Periodic TPMS unit-cell dimensions `[cx, cy, cz]` [m] (default `[0.020, 0.020, 0.020]` m).
    pub cell_size: [f64; 3],
    /// Structural loading configuration (default [`TpmsPanelLoadMode::CantileverBend`]).
    pub load_mode: TpmsPanelLoadMode,
    /// Applied total structural load magnitude [N] (default `1200.0` N).
    pub load_n: f64,
    /// Young's modulus $E$ [Pa] (default `110.0e9` Pa — LPBF Ti-6Al-4V).
    pub e_pa: f64,
    /// Poisson's ratio $\nu$ (default `0.34`).
    pub nu: f64,
    /// Material mass density $\rho$ [kg/m^3] (default `4430.0` kg/m^3 — Ti-6Al-4V).
    pub rho_kg_m3: f64,
    /// Allowable peak von Mises stress [Pa] (default `450.0e6` Pa).
    pub sigma_allow_pa: f64,
    /// LPBF minimum printable strut / sheet wall thickness [m] (default `0.0008` m).
    pub min_strut_m: f64,
    /// LPBF critical overhang angle from vertical [deg] (default `45.0` deg).
    pub overhang_angle_deg: f64,
    /// Maximum allowed fraction `[%]` of non-baseplate surface exceeding `overhang_angle_deg`
    /// (self-bridging LPBF lattice criterion, default `30.0` %).
    pub max_overhang_area_pct: f64,
    /// Smooth fillet blend radius between TPMS core and face skins [m] (default `0.001` m).
    pub skin_blend_k: f64,
    /// 3D `Tet4` element size [m] (default `0.0045` m).
    pub mesh_size_m: f64,
    /// Minimum adaptive 3D `Tet4` element size [m] (default `0.0035` m).
    pub mesh_min_size_m: f64,
    /// Rivara refinement passes for 3D meshing (default `0`).
    pub mesh_refine_passes: usize,
    /// Linear solver configuration for 3D elasticity.
    pub solver_opts: SolidSolverOptions,
}

impl Default for GradedTpmsPanelTopOpt {
    fn default() -> Self {
        Self {
            name: "3D Graded TPMS Sandwich Panel".to_string(),
            tpms_kind: TpmsKind::Gyroid,
            panel_size: [0.080, 0.040, 0.024],
            cell_size: [0.024, 0.024, 0.024],
            load_mode: TpmsPanelLoadMode::CantileverBend,
            load_n: 1200.0,
            e_pa: 110.0e9,
            nu: 0.34,
            rho_kg_m3: 4430.0,
            sigma_allow_pa: 450.0e6,
            min_strut_m: 0.0010,
            overhang_angle_deg: 45.0,
            max_overhang_area_pct: 34.0,
            skin_blend_k: 0.0012,
            mesh_size_m: 0.0040,
            mesh_min_size_m: 0.0028,
            mesh_refine_passes: 1,
            solver_opts: SolidSolverOptions {
                solver: SolidLinearSolver::Auto,
                cg_rtol: 1e-7,
                cg_max_iter: 10_000,
                cholesky_threshold: 50_000,
            },
        }
    }
}

impl GradedTpmsPanelTopOpt {
    /// Evaluates the minimum graded TPMS sheet thickness $t(\mathbf{x})$ [m] across the panel
    /// envelope by sampling a `9 x 5 x 5` lattice of points inside the panel box.
    fn min_graded_thickness(&self, theta: &[f64]) -> f64 {
        let t0 = theta[0];
        let cx = theta[1];
        let cz = theta[2];
        let cx2 = theta[3];
        let cr = theta[4];
        let hx = 0.5 * self.panel_size[0];
        let hy = 0.5 * self.panel_size[1];
        let hz = 0.5 * self.panel_size[2];
        let mut t_min = f64::INFINITY;
        for i in 0..9 {
            let x = -hx + (2.0 * hx) * (i as f64 / 8.0);
            for j in 0..5 {
                let y = -hy + (2.0 * hy) * (j as f64 / 4.0);
                for k in 0..5 {
                    let z = -hz + (2.0 * hz) * (k as f64 / 4.0);
                    let r = (x * x + y * y + z * z).sqrt();
                    let t = t0 + cx * x + cz * z + cx2 * x * x + cr * r;
                    if t < t_min {
                        t_min = t;
                    }
                }
            }
        }
        t_min
    }

    /// Builds the 3D [`Implicit3D`] graded TPMS aerospace sandwich panel and padded bounding box
    /// for `theta`.
    ///
    /// Geometry comprises:
    /// - Spatially graded bicontinuous TPMS lattice core (`Gyroid` / `SchwarzP` / `Diamond` /
    ///   `Lidinoid`),
    /// - Top and bottom structural face sheets (`skin_t`),
    /// - Solid perimeter edge frame (`+/-X` end closure rails + upper/lower `+/-Y` edge lip rails
    ///   framing open `+/-Y` powder-evacuation lattice windows so LPBF powder drains freely with
    ///   zero trapped voids),
    /// - Four inset corner cylindrical mounting bosses (`r_boss = 5.5 mm`, `r_hole = 2.5 mm`)
    ///   smoothly blended via $C^2$ cubic `smin_cubic` with crisp vertical through-bolt holes.
    pub fn build_implicit(&self, theta: &[f64]) -> Result<(Implicit3D, [[f64; 3]; 2]), String> {
        if theta.len() != 6 {
            return Err(format!(
                "GradedTpmsPanelTopOpt expects 6 design variables, got {}",
                theta.len()
            ));
        }
        if theta.iter().any(|v| !v.is_finite()) {
            return Err("GradedTpmsPanelTopOpt received non-finite design parameter".into());
        }
        let hx = 0.5 * self.panel_size[0].abs().max(0.01);
        let hy = 0.5 * self.panel_size[1].abs().max(0.01);
        let hz = 0.5 * self.panel_size[2].abs().max(0.008);
        let skin_t = theta[5].abs().clamp(0.0005, 0.35 * hz);

        // Polynomial/radial grade coefficients matching `Implicit3D::Tpms`:
        // [c_x, c_y, c_z, c_x2, c_y2, c_z2, c_r]
        let grade = vec![theta[1], 0.0, theta[2], theta[3], 0.0, 0.0, theta[4]];
        let tpms = Implicit3D::Tpms {
            kind: self.tpms_kind,
            cell_size: self.cell_size,
            thickness: theta[0].max(1e-5),
            grade_coeffs: Some(grade),
        };
        let env_box = Implicit3D::Box {
            center: [0.0, 0.0, 0.0],
            half_extents: [hx, hy, hz],
        };
        let core = tpms.intersect(env_box.clone());

        // Top & bottom structural face sheets.
        let top_skin = Implicit3D::Box {
            center: [0.0, 0.0, hz - 0.5 * skin_t],
            half_extents: [hx, hy, 0.5 * skin_t],
        };
        let bot_skin = Implicit3D::Box {
            center: [0.0, 0.0, -hz + 0.5 * skin_t],
            half_extents: [hx, hy, 0.5 * skin_t],
        };

        // Open-windowed perimeter edge frame: upper/lower +/-X and +/-Y perimeter lip rails plus
        // 4 corner vertical mounting columns so BOTH +/-X and +/-Y mid-height bands remain open
        // for LPBF powder evacuation across Gyroid, Schwarz-P, Diamond, and Lidinoid lattices.
        let frame_w = 0.0024_f64.min(0.16 * hy).min(0.10 * hx).max(0.0010);
        let lip_h = (skin_t + 0.0012).min(0.28 * hz);
        let mut frame_items = vec![top_skin, bot_skin];
        // Upper & lower +/-X end lip rails (windowed mid-height so Schwarz-P X-channels drain)
        for &sx in &[-1.0_f64, 1.0_f64] {
            for &sz in &[-1.0_f64, 1.0_f64] {
                frame_items.push(Implicit3D::Box {
                    center: [sx * (hx - 0.5 * frame_w), 0.0, sz * (hz - 0.5 * lip_h)],
                    half_extents: [0.5 * frame_w, hy, 0.5 * lip_h],
                });
            }
        }
        // Upper & lower +/-Y perimeter lip rails
        for &sy in &[-1.0_f64, 1.0_f64] {
            for &sz in &[-1.0_f64, 1.0_f64] {
                frame_items.push(Implicit3D::Box {
                    center: [0.0, sy * (hy - 0.5 * frame_w), sz * (hz - 0.5 * lip_h)],
                    half_extents: [hx, 0.5 * frame_w, 0.5 * lip_h],
                });
            }
        }

        // Four corner cylindrical mounting bosses (`r_boss = 5.5 mm`, `r_hole = 2.5 mm` for
        // standard panel dimensions, scaled safely for smaller custom envelopes).
        let r_boss = 0.0055_f64.min(0.30 * hy).min(0.20 * hx).max(0.0020);
        let r_hole = 0.0025_f64.min(0.46 * r_boss).max(0.0008);
        let bx = (hx - r_boss - 0.0020).max(0.45 * hx);
        let by = (hy - r_boss - 0.0018).max(0.40 * hy);
        let mut boss_items = Vec::with_capacity(4);
        let mut hole_items = Vec::with_capacity(4);
        for &sx in &[-1.0_f64, 1.0_f64] {
            for &sy in &[-1.0_f64, 1.0_f64] {
                let cx = sx * bx;
                let cy = sy * by;
                boss_items.push(Implicit3D::Cylinder {
                    a: [cx, cy, -hz],
                    b: [cx, cy, hz],
                    radius: r_boss,
                });
                hole_items.push(Implicit3D::Cylinder {
                    a: [cx, cy, -hz - 0.004],
                    b: [cx, cy, hz + 0.004],
                    radius: r_hole,
                });
            }
        }
        frame_items.extend(boss_items);

        let skins_and_frame = Implicit3D::SmoothUnionAll {
            items: frame_items,
            k: 0.0,
        };
        let panel = if self.skin_blend_k > 0.0 {
            core.smooth_union(skins_and_frame, self.skin_blend_k)
        } else {
            core.union(skins_and_frame)
        };
        let holes = Implicit3D::SmoothUnionAll {
            items: hole_items,
            k: 0.0,
        };
        // Keep final geometry strictly clipped within outer envelope box, then pierce sharp
        // vertical through-bolt holes cleanly through both face skins and corner bosses.
        let clipped = panel.intersect(env_box).subtract(holes);

        let pad = 0.004;
        let bbox = pad_bbox_3d([[-hx, -hy, -hz], [hx, hy, hz]], pad);
        Ok((clipped, bbox))
    }

    /// Estimates the downward-facing overhang surface area fraction `[%]` exceeding
    /// `self.overhang_angle_deg` from vertical (`+Z`), excluding the build plate `z <= -hz + tol`,
    /// directly from a pre-extracted (Newton-projected) [`SurfaceMesh3D`].
    fn overhang_area_pct_from_surface(&self, surf: &SurfaceMesh3D) -> f64 {
        if surf.tris.is_empty() {
            return 0.0;
        }
        let hz = 0.5 * self.panel_size[2];
        let base_tol = 0.0015;
        // Normal n satisfies `-n_z > cos(90° - overhang_angle_deg) = sin(overhang_angle_deg)`
        let sin_lim = self.overhang_angle_deg.clamp(0.0, 90.0).to_radians().sin();
        let mut total_area = 0.0f64;
        let mut overhang_area = 0.0f64;
        for (ti, tri) in surf.tris.iter().enumerate() {
            let a = surf.verts[tri[0] as usize];
            let b = surf.verts[tri[1] as usize];
            let c = surf.verts[tri[2] as usize];
            let z_cen = (a[2] + b[2] + c[2]) / 3.0;
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cr = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let area = 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            if area <= 0.0 {
                continue;
            }
            if z_cen <= -hz + base_tol {
                continue;
            }
            total_area += area;
            let n = surf.normals[ti];
            if -n[2] > sin_lim {
                overhang_area += area;
            }
        }
        if total_area > 0.0 {
            100.0 * overhang_area / total_area
        } else {
            0.0
        }
    }

    fn build_bcs_and_loads(
        &self,
        mesh: &Mesh,
        eff_mesh_size: f64,
    ) -> Result<(Vec<(usize, f64)>, Vec<f64>), String> {
        let n_nodes = mesh.nodes.len();
        if n_nodes == 0 {
            return Err("TPMS panel 3D mesh has zero nodes".into());
        }
        let hx = 0.5 * self.panel_size[0];
        let hz = 0.5 * self.panel_size[2];
        let tol = (0.85 * eff_mesh_size).max(0.0025);

        let mut fixed_dofs = Vec::new();
        let mut is_fixed = vec![false; n_nodes];
        let mut f_vec = vec![0.0f64; 3 * n_nodes];

        match self.load_mode {
            TpmsPanelLoadMode::CantileverBend => {
                let mut clamp: Vec<usize> = (0..n_nodes)
                    .filter(|&i| mesh.nodes[i][0] <= -hx + tol)
                    .collect();
                if clamp.len() < 12 {
                    let mut by_x: Vec<(f64, usize)> = mesh
                        .nodes
                        .iter()
                        .enumerate()
                        .map(|(i, p)| (p[0], i))
                        .collect();
                    by_x.sort_by(|a, b| a.0.total_cmp(&b.0));
                    clamp = by_x
                        .into_iter()
                        .take(12.min(n_nodes / 4).max(6).min(n_nodes))
                        .map(|(_, i)| i)
                        .collect();
                }
                for &ni in &clamp {
                    is_fixed[ni] = true;
                    fixed_dofs.push((3 * ni, 0.0));
                    fixed_dofs.push((3 * ni + 1, 0.0));
                    fixed_dofs.push((3 * ni + 2, 0.0));
                }

                let mut tip: Vec<usize> = (0..n_nodes)
                    .filter(|&i| !is_fixed[i] && mesh.nodes[i][0] >= hx - tol)
                    .collect();
                if tip.len() < 12 {
                    let mut by_x: Vec<(f64, usize)> = mesh
                        .nodes
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| !is_fixed[i])
                        .map(|(i, p)| (p[0], i))
                        .collect();
                    by_x.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let take_n = 12.min(by_x.len());
                    tip = by_x
                        .into_iter()
                        .take(take_n)
                        .map(|(_, i)| i)
                        .collect();
                }
                if tip.is_empty() {
                    return Err("TPMS panel cantilever mesh has no free tip nodes".into());
                }
                let fz = -self.load_n / tip.len() as f64;
                for &ni in &tip {
                    f_vec[3 * ni + 2] += fz;
                }
            }
            TpmsPanelLoadMode::Compression => {
                let mut bot: Vec<usize> = (0..n_nodes)
                    .filter(|&i| mesh.nodes[i][2] <= -hz + tol)
                    .collect();
                if bot.len() < 12 {
                    let mut by_z: Vec<(f64, usize)> = mesh
                        .nodes
                        .iter()
                        .enumerate()
                        .map(|(i, p)| (p[2], i))
                        .collect();
                    by_z.sort_by(|a, b| a.0.total_cmp(&b.0));
                    bot = by_z
                        .into_iter()
                        .take(12.min(n_nodes / 4).max(6).min(n_nodes))
                        .map(|(_, i)| i)
                        .collect();
                }
                for &ni in &bot {
                    is_fixed[ni] = true;
                    fixed_dofs.push((3 * ni, 0.0));
                    fixed_dofs.push((3 * ni + 1, 0.0));
                    fixed_dofs.push((3 * ni + 2, 0.0));
                }
                let mut top: Vec<usize> = (0..n_nodes)
                    .filter(|&i| !is_fixed[i] && mesh.nodes[i][2] >= hz - tol)
                    .collect();
                if top.len() < 12 {
                    let mut by_z: Vec<(f64, usize)> = mesh
                        .nodes
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| !is_fixed[i])
                        .map(|(i, p)| (p[2], i))
                        .collect();
                    by_z.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let take_n = 12.min(by_z.len());
                    top = by_z
                        .into_iter()
                        .take(take_n)
                        .map(|(_, i)| i)
                        .collect();
                }
                if top.is_empty() {
                    return Err("TPMS panel compression mesh has no free top nodes".into());
                }
                let fz = -self.load_n / top.len() as f64;
                for &ni in &top {
                    f_vec[3 * ni + 2] += fz;
                }
            }
            TpmsPanelLoadMode::ThreePointBend => {
                // Require BOTH support lines (`x ≈ -hx, z ≈ -hz` and `x ≈ +hx, z ≈ -hz`) to have
                // at least 3 nodes independently so all 6 rigid-body modes are eliminated without
                // leaving a hinge mode or mutating three-point bending into a cantilever.
                let mut left_bot = Vec::new();
                for scale in [1.0_f64, 1.5, 2.0, 2.5, 3.0] {
                    let band = scale * tol;
                    left_bot = (0..n_nodes)
                        .filter(|&i| {
                            let p = mesh.nodes[i];
                            p[0] < 0.0 && p[0] <= -hx + band && p[2] <= -hz + band
                        })
                        .collect();
                    if left_bot.len() >= 3 {
                        break;
                    }
                }
                if left_bot.len() < 3 {
                    return Err(format!(
                        "ThreePointBend support line missing boundary nodes on left support (x ≈ -{hx:.4}, z ≈ -{hz:.4}): found {}, need >= 3 within {:.4} m",
                        left_bot.len(),
                        3.0 * tol
                    ));
                }

                let mut right_bot = Vec::new();
                for scale in [1.0_f64, 1.5, 2.0, 2.5, 3.0] {
                    let band = scale * tol;
                    right_bot = (0..n_nodes)
                        .filter(|&i| {
                            let p = mesh.nodes[i];
                            p[0] > 0.0 && p[0] >= hx - band && p[2] <= -hz + band
                        })
                        .collect();
                    if right_bot.len() >= 3 {
                        break;
                    }
                }
                if right_bot.len() < 3 {
                    return Err(format!(
                        "ThreePointBend support line missing boundary nodes on right support (x ≈ +{hx:.4}, z ≈ -{hz:.4}): found {}, need >= 3 within {:.4} m",
                        right_bot.len(),
                        3.0 * tol
                    ));
                }

                for &ni in &left_bot {
                    is_fixed[ni] = true;
                    fixed_dofs.push((3 * ni, 0.0));
                    fixed_dofs.push((3 * ni + 1, 0.0));
                    fixed_dofs.push((3 * ni + 2, 0.0));
                }
                for &ni in &right_bot {
                    is_fixed[ni] = true;
                    fixed_dofs.push((3 * ni + 2, 0.0));
                }
                let mut mid_top: Vec<usize> = (0..n_nodes)
                    .filter(|&i| !is_fixed[i] && mesh.nodes[i][0].abs() <= tol && mesh.nodes[i][2] >= hz - tol)
                    .collect();
                if mid_top.len() < 12 {
                    let mut dists: Vec<(f64, usize)> = mesh
                        .nodes
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| !is_fixed[i])
                        .map(|(i, p)| (p[0].hypot(p[2] - hz), i))
                        .collect();
                    dists.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let take_n = 12.min(dists.len());
                    mid_top = dists
                        .into_iter()
                        .take(take_n)
                        .map(|(_, i)| i)
                        .collect();
                }
                if mid_top.is_empty() {
                    return Err("TPMS panel three-point bend mesh has no free load nodes".into());
                }
                let fz = -self.load_n / mid_top.len() as f64;
                for &ni in &mid_top {
                    f_vec[3 * ni + 2] += fz;
                }
            }
        }

        Ok((fixed_dofs, f_vec))
    }

    fn run_stage0(
        &self,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        let t0 = Instant::now();
        if cancel.load(Ordering::Relaxed) {
            return Err("GradedTpmsPanelTopOpt Stage 0 cancelled".into());
        }

        let (eff_sdf, bbox) = self.build_implicit(theta)?;
        let hz = 0.5 * self.panel_size[2];
        let dfm_spec = DfmSpec {
            min_wall_m: None,
            max_wall_m: None,
            min_curvature_radius_m: None,
            min_clearance_m: None,
            max_overhang_deg: None,
            build_dir: [0.0, 0.0, 1.0],
            baseplate_z: Some(-hz),
            min_draft_deg: None,
            draw_dir: [0.0, 0.0, 1.0],
            draft_two_part_mold: false,
            check_islands: false,
            check_trapped_voids: true,
            radial_bridge: None,
            grid_res_2d: [48, 32],
            grid_res_3d: [30, 18, 16],
        };
        // Sample ONE shared 3D SDF grid and reuse it across DFM, sub-voxel island check,
        // solid volume quadrature, and Newton-projected Marching Tetrahedra surface extraction
        // (shared by overhang area calculation and 3D preview).
        let nx = dfm_spec.grid_res_3d[0].max(8);
        let ny = dfm_spec.grid_res_3d[1].max(8);
        let nz = dfm_spec.grid_res_3d[2].max(8);
        let grid = SdfGrid3D::sample(&eff_sdf, bbox, nx, ny, nz);
        let dfm = evaluate_dfm_3d_on_grid(&grid, &eff_sdf, None, &dfm_spec);
        let islands = grid.count_islands_subvoxel(0.45);
        let min_local_t_m = self.min_graded_thickness(theta).min(theta[5].abs());
        let surf = extract_surface_3d_from_grid(&grid, Some(&eff_sdf), 0.0, 1);
        let ov_area_pct = self.overhang_area_pct_from_surface(&surf);

        let vol_m3 = grid.solid_volume();
        if !(vol_m3 > 0.0) || !vol_m3.is_finite() {
            return Err("TPMS panel volume quadrature returned non-positive volume".into());
        }
        let mass_kg = vol_m3 * self.rho_kg_m3;
        let full_vol = self.panel_size[0] * self.panel_size[1] * self.panel_size[2];
        let rel_density = (vol_m3 / full_vol.max(1e-12)).clamp(0.0, 1.0);

        let constraints = vec![
            ConstraintMargin::ge(
                "dfam_min_strut_mm",
                min_local_t_m * 1e3,
                self.min_strut_m * 1e3,
                "mm",
            ),
            ConstraintMargin::le(
                "dfam_overhang_area_pct",
                ov_area_pct,
                self.max_overhang_area_pct,
                "%",
            ),
            ConstraintMargin::le(
                "dfam_floating_islands",
                islands as f64,
                0.0,
                "count",
            ),
            ConstraintMargin::le(
                "dfam_trapped_powder_voids",
                dfm.trapped_voids as f64,
                0.0,
                "count",
            ),
        ];

        let mut metrics = BTreeMap::new();
        metrics.insert("exact_build".to_string(), 1.0);
        metrics.insert("mass_kg".to_string(), mass_kg);
        metrics.insert("volume_cm3".to_string(), vol_m3 * 1e6);
        metrics.insert("relative_density".to_string(), rel_density);
        metrics.insert("min_strut_mm".to_string(), min_local_t_m * 1e3);
        metrics.insert("overhang_area_pct".to_string(), ov_area_pct);
        metrics.insert("dfam_islands".to_string(), islands as f64);
        metrics.insert("dfam_trapped_voids".to_string(), dfm.trapped_voids as f64);

        // Reuse the already-extracted watertight 3D TPMS surface preview (titanium) + XZ
        // mid-plane (y = 0) 2D slice so the inspector can toggle [3D Geometry | 2D Slice].
        let tpms_label = format!("Graded TPMS Panel 3D ({:?})", self.tpms_kind);
        let (mesh_3d, surf_area_m2, watertight) = surface_preview_from_mesh(
            &surf,
            [168, 178, 196, 255],
            &tpms_label,
            None,
        );
        let mut snap_summary = BTreeMap::new();
        snap_summary.insert("volume_m3".to_string(), vol_m3);
        snap_summary.insert("surface_area_m2".to_string(), surf_area_m2);
        snap_summary.insert("watertight".to_string(), if watertight { 1.0 } else { 0.0 });
        snap_summary.insert("relative_density".to_string(), rel_density);
        snap_summary.insert("mass_kg".to_string(), mass_kg);
        let mut snapshot = extract_cross_section_snapshot(
            &eff_sdf,
            bbox,
            SlicePlane::XzAtY(0.0),
            48,
            24,
            "tpms_panel",
            "solid_xz_midplane",
            snap_summary,
        );
        let hx = 0.5 * self.panel_size[0];
        let hy = 0.5 * self.panel_size[1];
        match self.load_mode {
            TpmsPanelLoadMode::CantileverBend => {
                snapshot.annotations_2d.push(TopOptAnnotation2D::FixedEdge {
                    a: [-hx, -hz],
                    b: [-hx, hz],
                    label: "Clamped Root".to_string(),
                });
                snapshot.annotations_2d.push(TopOptAnnotation2D::ForceArrow {
                    origin: [hx, hz],
                    dir: [0.0, -1.0],
                    label: format!("F = {:.0} N", self.load_n),
                });
                snapshot.annotations_3d.push(TopOptAnnotation3D::FixedSupport {
                    center: [-hx as f32, 0.0, 0.0],
                    half_extents: [0.002, hy as f32, hz as f32],
                    label: "Clamped Root".to_string(),
                });
                snapshot.annotations_3d.push(TopOptAnnotation3D::ForceArrow {
                    origin: [hx as f32, 0.0, hz as f32],
                    dir: [0.0, 0.0, -1.0],
                    label: format!("F = {:.0} N", self.load_n),
                });
            }
            TpmsPanelLoadMode::Compression => {
                snapshot.annotations_2d.push(TopOptAnnotation2D::FixedEdge {
                    a: [-hx, -hz],
                    b: [hx, -hz],
                    label: "Fixed Base".to_string(),
                });
                snapshot.annotations_2d.push(TopOptAnnotation2D::ForceArrow {
                    origin: [0.0, hz],
                    dir: [0.0, -1.0],
                    label: format!("F = {:.0} N", self.load_n),
                });
                snapshot.annotations_3d.push(TopOptAnnotation3D::FixedSupport {
                    center: [0.0, 0.0, -hz as f32],
                    half_extents: [hx as f32, hy as f32, 0.0015],
                    label: "Fixed Base".to_string(),
                });
                snapshot.annotations_3d.push(TopOptAnnotation3D::ForceArrow {
                    origin: [0.0, 0.0, hz as f32],
                    dir: [0.0, 0.0, -1.0],
                    label: format!("F = {:.0} N", self.load_n),
                });
            }
            TpmsPanelLoadMode::ThreePointBend => {
                snapshot.annotations_2d.push(TopOptAnnotation2D::ForceArrow {
                    origin: [0.0, hz],
                    dir: [0.0, -1.0],
                    label: format!("F = {:.0} N", self.load_n),
                });
                snapshot.annotations_3d.push(TopOptAnnotation3D::FixedSupport {
                    center: [-hx as f32, 0.0, -hz as f32],
                    half_extents: [0.002, hy as f32, 0.002],
                    label: "Left Support".to_string(),
                });
                snapshot.annotations_3d.push(TopOptAnnotation3D::FixedSupport {
                    center: [hx as f32, 0.0, -hz as f32],
                    half_extents: [0.002, hy as f32, 0.002],
                    label: "Right Support".to_string(),
                });
                snapshot.annotations_3d.push(TopOptAnnotation3D::ForceArrow {
                    origin: [0.0, 0.0, hz as f32],
                    dir: [0.0, 0.0, -1.0],
                    label: format!("F = {:.0} N", self.load_n),
                });
            }
        }
        snapshot.volume_field_3d = Some(sdf_grid_to_volume_field_3d(&grid));
        snapshot.mesh_3d = mesh_3d;

        let mut objectives = BTreeMap::new();
        objectives.insert("mass_kg".to_string(), mass_kg);

        let mut objective_grads = BTreeMap::new();
        if need_grads {
            let g_mass = compute_mass_shape_grad_on_surface(
                &surf,
                self.rho_kg_m3,
                |t| self.build_implicit(t).ok().map(|(eff, _)| eff),
                theta,
                2e-4,
                1e-4,
            );
            objective_grads.insert("mass_kg".to_string(), g_mass);
        }

        *state = Box::new(TpmsStageState {
            eff_sdf,
            bbox,
            mass_kg,
            stage0_surf: Some(surf),
            stage0_snapshot: Some(snapshot.clone()),
        });

        Ok(StageOutcome {
            objectives,
            objective_grads,
            constraints,
            constraint_grads: Vec::new(),
            metrics,
            snapshot: Some(snapshot),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    /// Runs high-fidelity quadratic `Tet10` static stress + modal verification for candidate
    /// `theta`, returning an [`AssemblyHighFidelityReport`] with a high-resolution multi-field
    /// [`SurfaceMeshPreview`] (`"Von Mises Stress"` [MPa], `"Displacement"` [mm]).
    pub fn verify_candidate_high_fidelity_tet10(
        &self,
        theta: &[f64],
        cancel: &AtomicBool,
    ) -> Result<AssemblyHighFidelityReport, String> {
        let t0 = Instant::now();
        if cancel.load(Ordering::Relaxed) {
            return Err("GradedTpmsPanelTopOpt Tet10 verification cancelled".into());
        }
        let (eff_sdf, bbox) = self.build_implicit(theta)?;
        let min_feat = theta
            .get(5)
            .copied()
            .unwrap_or(0.0028)
            .abs()
            .min(theta.first().copied().unwrap_or(0.0032).abs())
            .max(0.0018);
        let eff_size = (0.90 * self.mesh_size_m).clamp(0.0026, 0.0042);
        let eff_min_size = (0.90 * self.mesh_min_size_m)
            .min(0.95 * min_feat)
            .clamp(0.0019, 0.72 * eff_size);
        let eff_refine = self.mesh_refine_passes.max(1);

        let (mesh, _raw_inv, _pruned) = mesh_solid_connected_tet(
            &eff_sdf,
            bbox,
            ElemShape::Tet10,
            eff_size,
            eff_min_size,
            eff_refine,
            cancel,
        )?;
        let inv_tets = count_inverted_tets(&mesh);
        let (fixed_dofs, f_vec) = self.build_bcs_and_loads(&mesh, eff_size)?;
        let ws = SolidFemWorkspace::new_with_needs(
            &mesh,
            self.nu,
            PlaneKind::Strain,
            1.0,
            0.0,
            WorkspaceNeeds {
                mass: true,
                thermal: false,
                thermo_elastic: false,
            },
            None,
        )?;
        let vol_m3: f64 = ws.elem_volumes.iter().sum();
        let mass_kg = vol_m3 * self.rho_kg_m3;
        let rho_ones = vec![1.0; ws.n_elems];
        let mut cache = SolidSolverCache::default();
        let res = eval_compliance_and_ks_stress_unstructured(
            &ws,
            &rho_ones,
            StiffnessInterpolation::Simp {
                p: 1.0,
                e0: self.e_pa,
                e_min: self.e_pa * 1e-9,
            },
            0.0,
            StressAggregation::Ks {
                rho_ks: 12.0,
                sigma_ref: self.sigma_allow_pa,
            },
            &fixed_dofs,
            None,
            &f_vec,
            false,
            &self.solver_opts,
            &mut cache,
        )?;

        let u = &res.displacements;
        let mut max_disp_m = 0.0_f64;
        for ni in 0..mesh.nodes.len() {
            let d = (u[3 * ni] * u[3 * ni]
                + u[3 * ni + 1] * u[3 * ni + 1]
                + u[3 * ni + 2] * u[3 * ni + 2])
                .sqrt();
            if d > max_disp_m {
                max_disp_m = d;
            }
        }

        let modal_freqs_hz = eval_modal_unstructured(
            &ws,
            &rho_ones,
            StiffnessInterpolation::Simp {
                p: 1.0,
                e0: self.e_pa,
                e_min: 1.0,
            },
            MassInterpolation::Linear {
                rho0: self.rho_kg_m3,
                rho_min: 1e-6,
            },
            true,
            &[],
            &fixed_dofs,
            None,
            3,
            8.0,
            1e-4,
            200,
        )
        .map(|m| m.freqs_hz)
        .unwrap_or_default();

        let mut surf = extract_surface_3d(&eff_sdf, bbox, 70, 38, 24, 0.0, 2);
        if !surf.tris.is_empty() {
            fair_surface_taubin(&mut surf, 2, 0.28, -0.29, 0.70);
        }
        let elem_vm_mpa: Vec<f64> = res.elem_von_mises_pa.iter().map(|&s| s * 1e-6).collect();
        let tpms_label = format!("Graded TPMS Panel 3D ({:?}, Tet10 Verified)", self.tpms_kind);
        let (surface_preview, surface_area_m2, watertight_surface) = surface_preview_multi_from_fea(
            &surf,
            [168, 178, 196, 255],
            &tpms_label,
            &mesh,
            &elem_vm_mpa,
            u,
        );

        let max_vm_mpa = res.max_stress_pa * 1e-6;
        let allow_mpa = self.sigma_allow_pa * 1e-6;

        Ok(AssemblyHighFidelityReport {
            label: format!("{} (Tet10)", self.name),
            elem_shape: "Tet10".to_string(),
            n_nodes: mesh.nodes.len(),
            n_elems: mesh.elems.len(),
            inverted_tets: inv_tets,
            mass_kg,
            volume_cm3: vol_m3 * 1e6,
            compliance_j: res.compliance,
            max_von_mises_mpa: max_vm_mpa,
            ks_von_mises_mpa: res.aggregated_stress_pa * 1e-6,
            max_disp_mm: max_disp_m * 1e3,
            bore_deflection_mm: None,
            modal_freqs_hz,
            watertight_surface,
            surface_area_m2,
            meets_stress_limit: max_vm_mpa <= allow_mpa,
            meets_deflection_limit: None,
            meets_freq_limit: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            surface_preview,
        })
    }

    /// Extracts a crisp, Taubin-faired high-resolution (`76 x 42 x 26`, `project_iters = 3`) 3D
    /// surface mesh preview for the winning graded TPMS panel candidate `theta`, optionally
    /// colored by element-wise `Tet4` von Mises stress `vm_elem_mpa` [MPa].
    pub fn extract_winner_surface_high_res(
        &self,
        theta: &[f64],
        vm_elem_mpa: Option<(&Mesh, &[f64])>,
    ) -> Option<SurfaceMeshPreview> {
        let (eff_sdf, bbox) = self.build_implicit(theta).ok()?;
        let mut surf = extract_surface_3d(&eff_sdf, bbox, 76, 42, 26, 0.0, 3);
        if surf.tris.is_empty() {
            return None;
        }
        fair_surface_taubin(&mut surf, 2, 0.28, -0.29, 0.70);
        let scalars = vm_elem_mpa.and_then(|(mesh, vm)| {
            let s = map_tet_stress_to_surface_verts(mesh, vm, &surf.verts);
            (!s.is_empty()).then_some((s, "Von Mises Stress", "MPa"))
        });
        let tpms_label = format!("Graded TPMS Panel 3D ({:?})", self.tpms_kind);
        let (preview, _, _) =
            surface_preview_from_mesh(&surf, [168, 178, 196, 255], &tpms_label, scalars);
        preview
    }

    /// Evaluates the winning graded TPMS panel candidate `theta` at high surface resolution
    /// (`76 x 42 x 26`, `project_iters = 3`, crease-preserving Taubin fairing) and maps Stage-1
    /// 3D `Tet4` von Mises stress [MPa] onto the surface vertices for final visualization.
    pub fn eval_winner_high_res_preview(
        &self,
        theta: &[f64],
    ) -> Option<(SurfaceMeshPreview, BTreeMap<String, f64>)> {
        let (eff_sdf, bbox) = self.build_implicit(theta).ok()?;
        let mut surf = extract_surface_3d(&eff_sdf, bbox, 76, 42, 26, 0.0, 3);
        if surf.tris.is_empty() {
            return None;
        }
        fair_surface_taubin(&mut surf, 2, 0.28, -0.29, 0.70);

        let vol_m3 = surf.volume().abs();
        let area_m2 = surf.surface_area();
        let watertight = surf.is_watertight_manifold();
        let full_vol = self.panel_size[0] * self.panel_size[1] * self.panel_size[2];
        let rel_density = (vol_m3 / full_vol.max(1e-12)).clamp(0.0, 1.0);
        let mut summary = BTreeMap::new();
        summary.insert("volume_m3".to_string(), vol_m3);
        summary.insert("surface_area_m2".to_string(), area_m2);
        summary.insert("watertight".to_string(), if watertight { 1.0 } else { 0.0 });
        summary.insert("relative_density".to_string(), rel_density);
        summary.insert("mass_kg".to_string(), vol_m3 * self.rho_kg_m3);

        let cancel = AtomicBool::new(false);
        let min_feat = theta
            .get(5)
            .copied()
            .unwrap_or(0.0028)
            .abs()
            .min(theta.first().copied().unwrap_or(0.0032).abs())
            .max(0.0018);
        let eff_size = self.mesh_size_m.clamp(0.0028, 0.0042);
        let eff_min_size = self
            .mesh_min_size_m
            .min(0.95 * min_feat)
            .clamp(0.0020, 0.72 * eff_size);
        let eff_refine = if eff_size > 1.15 * min_feat {
            self.mesh_refine_passes.max(1)
        } else {
            self.mesh_refine_passes
        };

        let mut stress_scalars: Option<(Vec<f32>, &str, &str)> = None;
        if let Ok((mesh, _, _)) = mesh_solid_connected_tet4(
            &eff_sdf,
            bbox,
            eff_size,
            eff_min_size,
            eff_refine,
            &cancel,
        ) && let Ok((fixed_dofs, f_vec)) = self.build_bcs_and_loads(&mesh, eff_size)
            && let Ok(ws) = SolidFemWorkspace::new_elastic_only(&mesh, self.nu, PlaneKind::Strain, 1.0)
        {
            let rho_ones = vec![1.0; ws.n_elems];
            let mut cache = SolidSolverCache::default();
            if let Ok(res) = eval_compliance_and_ks_stress_unstructured(
                &ws,
                &rho_ones,
                StiffnessInterpolation::Simp {
                    p: 1.0,
                    e0: self.e_pa,
                    e_min: self.e_pa * 1e-9,
                },
                0.0,
                StressAggregation::Ks {
                    rho_ks: 12.0,
                    sigma_ref: self.sigma_allow_pa,
                },
                &fixed_dofs,
                None,
                &f_vec,
                false,
                &self.solver_opts,
                &mut cache,
            ) && res.compliance.is_finite()
                && res.compliance > 0.0
            {
                let elem_vm_mpa: Vec<f64> =
                    res.elem_von_mises_pa.iter().map(|&s| s * 1e-6).collect();
                let verts_vm = map_tet_stress_to_surface_verts(&mesh, &elem_vm_mpa, &surf.verts);
                if !verts_vm.is_empty() {
                    stress_scalars = Some((verts_vm, "Von Mises Stress", "MPa"));
                }
                summary.insert("compliance_j".to_string(), res.compliance);
                summary.insert("max_von_mises_mpa".to_string(), res.max_stress_pa * 1e-6);
            }
        }

        let tpms_label = format!("Graded TPMS Panel 3D ({:?})", self.tpms_kind);
        let (preview_opt, _, _) =
            surface_preview_from_mesh(&surf, [168, 178, 196, 255], &tpms_label, stress_scalars);
        preview_opt.map(|p| (p, summary))
    }

    fn run_stage1(
        &self,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        let t0 = Instant::now();
        if cancel.load(Ordering::Relaxed) {
            return Err("GradedTpmsPanelTopOpt Stage 1 cancelled".into());
        }

        if state.downcast_ref::<TpmsStageState>().is_none() {
            let _ = self.run_stage0(theta, false, state, cancel)?;
        }
        let st = state
            .downcast_mut::<TpmsStageState>()
            .ok_or_else(|| "internal state downcast error in GradedTpmsPanelTopOpt".to_string())?;

        // Sheet- and skin-thickness-aware adaptive sizing so coarse external mesh settings still
        // resolve the top/bottom skins and Gyroid/TPMS sheets into a single connected SPD Tet4 mesh.
        let min_feat = theta
            .get(5)
            .copied()
            .unwrap_or(0.0028)
            .abs()
            .min(theta.first().copied().unwrap_or(0.0032).abs())
            .max(0.0018);
        let eff_size = self.mesh_size_m.clamp(0.0028, 0.0042);
        let eff_min_size = self
            .mesh_min_size_m
            .min(0.95 * min_feat)
            .clamp(0.0020, 0.72 * eff_size);
        let eff_refine = if eff_size > 1.15 * min_feat {
            self.mesh_refine_passes.max(1)
        } else {
            self.mesh_refine_passes
        };

        let (mesh, raw_inv_tets, pruned_elems) = mesh_solid_connected_tet4(
            &st.eff_sdf,
            st.bbox,
            eff_size,
            eff_min_size,
            eff_refine,
            cancel,
        )?;
        let inv_tets = count_inverted_tets(&mesh);

        let (fixed_dofs, f_vec) = self.build_bcs_and_loads(&mesh, eff_size)?;
        let ws = SolidFemWorkspace::new_elastic_only(&mesh, self.nu, PlaneKind::Strain, 1.0)?;
        let mesh_vol: f64 = ws.elem_volumes.iter().sum();
        let mesh_mass = mesh_vol * self.rho_kg_m3;
        if mesh_mass > 0.0 && mesh_mass.is_finite() {
            st.mass_kg = mesh_mass;
        }

        let rho_ones = vec![1.0; ws.n_elems];
        let mut cache = SolidSolverCache::default();
        let res = eval_compliance_and_ks_stress_unstructured(
            &ws,
            &rho_ones,
            StiffnessInterpolation::Simp {
                p: 1.0,
                e0: self.e_pa,
                e_min: self.e_pa * 1e-9,
            },
            0.0,
            StressAggregation::Ks {
                rho_ks: 12.0,
                sigma_ref: self.sigma_allow_pa,
            },
            &fixed_dofs,
            None,
            &f_vec,
            false,
            &self.solver_opts,
            &mut cache,
        )?;

        let max_vm_mpa = res.max_stress_pa * 1e-6;
        let allow_mpa = self.sigma_allow_pa * 1e-6;
        if !res.compliance.is_finite()
            || !(res.compliance > 0.0)
            || !max_vm_mpa.is_finite()
        {
            return Err(format!(
                "3D TPMS panel Tet4 elasticity produced non-physical response (compliance={}, max_vm_mpa={})",
                res.compliance, max_vm_mpa
            ));
        }

        let constraints = vec![ConstraintMargin::le(
            "max_von_mises_mpa",
            max_vm_mpa,
            allow_mpa,
            "MPa",
        )];

        let mut objectives = BTreeMap::new();
        objectives.insert("mass_kg".to_string(), st.mass_kg);
        objectives.insert("compliance_j".to_string(), res.compliance);

        let mut metrics = BTreeMap::new();
        metrics.insert("compliance_j".to_string(), res.compliance);
        metrics.insert("max_von_mises_mpa".to_string(), max_vm_mpa);
        metrics.insert("ks_von_mises_mpa".to_string(), res.aggregated_stress_pa * 1e-6);
        metrics.insert("mesh_nodes".to_string(), ws.n_nodes as f64);
        metrics.insert("mesh_elems".to_string(), ws.n_elems as f64);
        metrics.insert("inverted_tets".to_string(), inv_tets as f64);
        metrics.insert("raw_inverted_tets".to_string(), raw_inv_tets as f64);
        metrics.insert("pruned_disconnected_elems".to_string(), pruned_elems as f64);
        metrics.insert("mesh_mass_kg".to_string(), st.mass_kg);

        let elem_vm_mpa: Vec<f64> = res.elem_von_mises_pa.iter().map(|&s| s * 1e-6).collect();
        let tpms_label = format!("Graded TPMS Panel 3D ({:?})", self.tpms_kind);
        let stage1_snapshot = st.stage0_snapshot.clone().map(|mut snap| {
            if let Some(surf) = st.stage0_surf.as_ref() {
                let (preview, _, _) = surface_preview_multi_from_fea(
                    surf,
                    [168, 178, 196, 255],
                    &tpms_label,
                    &mesh,
                    &elem_vm_mpa,
                    &res.displacements,
                );
                if preview.is_some() {
                    snap.mesh_3d = preview;
                }
            }
            snap.summary_metrics
                .insert("mass_kg".to_string(), st.mass_kg);
            snap.summary_metrics
                .insert("compliance_j".to_string(), res.compliance);
            snap.summary_metrics
                .insert("max_von_mises_mpa".to_string(), max_vm_mpa);
            snap
        });

        let mut objective_grads = BTreeMap::new();
        if need_grads {
            let sg = compute_shape_grads_3d(
                &mesh,
                &ws,
                &res.displacements,
                self.e_pa,
                self.rho_kg_m3,
                |t| self.build_implicit(t).ok().map(|(eff, _)| eff),
                theta,
                2e-4,
                1e-4,
            );
            objective_grads.insert("mass_kg".to_string(), sg.d_mass_d_theta);
            objective_grads.insert("compliance_j".to_string(), sg.d_compliance_d_theta);
        }

        Ok(StageOutcome {
            objectives,
            objective_grads,
            constraints,
            constraint_grads: Vec::new(),
            metrics,
            snapshot: stage1_snapshot,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }
}

impl TopOptPhysics for GradedTpmsPanelTopOpt {
    fn name(&self) -> &str {
        &self.name
    }

    fn stages(&self) -> Vec<EvalStageSpec> {
        vec![
            EvalStageSpec {
                name: "LPBF DfAM Gate & Mass Quadrature".to_string(),
                nominal_ms: 4.0,
                gate: true,
            },
            EvalStageSpec {
                name: "3D Tet4 Graded TPMS Static Compliance & Stress".to_string(),
                nominal_ms: 140.0,
                gate: true,
            },
        ]
    }

    fn objective_specs(&self) -> Vec<(String, bool, String)> {
        vec![
            ("mass_kg".to_string(), true, "kg".to_string()),
            ("compliance_j".to_string(), true, "J".to_string()),
        ]
    }

    fn var_bounds(&self) -> Vec<(String, f64, f64)> {
        vec![
            ("base_thickness".to_string(), 0.0020, 0.0052),
            ("grade_x".to_string(), -0.020, 0.020),
            ("grade_z".to_string(), -0.025, 0.025),
            ("grade_x2".to_string(), -0.45, 0.45),
            ("grade_r".to_string(), -0.020, 0.020),
            ("skin_thickness".to_string(), 0.0018, 0.0045),
        ]
    }

    fn baseline(&self) -> Option<Vec<f64>> {
        Some(vec![0.0034, 0.0, 0.0, 0.0, 0.0, 0.0030])
    }

    fn eval_stage(
        &self,
        stage_idx: usize,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        match stage_idx {
            0 => self.run_stage0(theta, need_grads, state, cancel),
            1 => self.run_stage1(theta, need_grads, state, cancel),
            _ => Err(format!(
                "GradedTpmsPanelTopOpt: invalid stage index {stage_idx}"
            )),
        }
    }
}

// =================================================================================================
// Generic 3D CAD Domain Topology Optimization Evaluator (`CustomSolid3DTopOpt`)
// =================================================================================================

/// Spatial node selector zone for 3D fixed supports and loads on [`CustomSolid3DTopOpt`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CustomSolid3DZone {
    /// Axis-aligned box `[min, max]` [m].
    Box { min: [f64; 3], max: [f64; 3] },
    /// Sphere centered at `center` with `radius` [m].
    Sphere { center: [f64; 3], radius: f64 },
    /// Half-space slice along coordinate `axis` (`0=X, 1=Y, 2=Z`) within `tol` [m] of `coord`.
    PlaneSlice {
        axis: usize,
        coord: f64,
        tol: f64,
    },
}

impl CustomSolid3DZone {
    #[inline]
    fn contains(&self, p: [f64; 3], pad: f64) -> bool {
        match *self {
            CustomSolid3DZone::Box { min, max } => {
                p[0] >= min[0].min(max[0]) - pad
                    && p[0] <= min[0].max(max[0]) + pad
                    && p[1] >= min[1].min(max[1]) - pad
                    && p[1] <= min[1].max(max[1]) + pad
                    && p[2] >= min[2].min(max[2]) - pad
                    && p[2] <= min[2].max(max[2]) + pad
            }
            CustomSolid3DZone::Sphere { center, radius } => {
                let r = radius.abs() + pad;
                let dx = p[0] - center[0];
                let dy = p[1] - center[1];
                let dz = p[2] - center[2];
                dx * dx + dy * dy + dz * dz <= r * r
            }
            CustomSolid3DZone::PlaneSlice { axis, coord, tol } => {
                let ax = axis.min(2);
                (p[ax] - coord).abs() <= tol.abs() + pad
            }
        }
    }

    fn center_and_extents(&self, bbox: [[f64; 3]; 2]) -> ([f32; 3], [f32; 3]) {
        match *self {
            CustomSolid3DZone::Box { min, max } => (
                [
                    (0.5 * (min[0] + max[0])) as f32,
                    (0.5 * (min[1] + max[1])) as f32,
                    (0.5 * (min[2] + max[2])) as f32,
                ],
                [
                    (0.5 * (max[0] - min[0]).abs().max(1e-3)) as f32,
                    (0.5 * (max[1] - min[1]).abs().max(1e-3)) as f32,
                    (0.5 * (max[2] - min[2]).abs().max(1e-3)) as f32,
                ],
            ),
            CustomSolid3DZone::Sphere { center, radius } => {
                let r = radius.abs().max(1e-3) as f32;
                ([center[0] as f32, center[1] as f32, center[2] as f32], [r, r, r])
            }
            CustomSolid3DZone::PlaneSlice { axis, coord, tol } => {
                let ax = axis.min(2);
                let mut cen = [
                    (0.5 * (bbox[0][0] + bbox[1][0])) as f32,
                    (0.5 * (bbox[0][1] + bbox[1][1])) as f32,
                    (0.5 * (bbox[0][2] + bbox[1][2])) as f32,
                ];
                let mut he = [
                    (0.5 * (bbox[1][0] - bbox[0][0]).abs()) as f32,
                    (0.5 * (bbox[1][1] - bbox[0][1]).abs()) as f32,
                    (0.5 * (bbox[1][2] - bbox[0][2]).abs()) as f32,
                ];
                cen[ax] = coord as f32;
                he[ax] = tol.abs().max(1e-3) as f32;
                (cen, he)
            }
        }
    }
}

/// Applied 3D structural load zone for [`CustomSolid3DTopOpt`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CustomSolid3DLoadZone {
    pub zone: CustomSolid3DZone,
    /// Total applied force vector `[Fx, Fy, Fz]` [N] distributed uniformly over matched nodes.
    pub force_n: [f64; 3],
    pub label: String,
}

/// Boundary condition & load specification for [`CustomSolid3DTopOpt`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CustomSolid3DBcSpec {
    /// Fixed Dirichlet support zones `(zone, label)` (`u_x = u_y = u_z = 0`).
    pub fixed_zones: Vec<(CustomSolid3DZone, String)>,
    /// Applied structural load zones.
    pub load_zones: Vec<CustomSolid3DLoadZone>,
}

/// Parametric Mode A / B / D implicit topology representation inside any 3D CAD envelope.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CustomSolid3DParamMode {
    /// Mode A: `n_capsules` Moving Morphable Void (`Capsule3D`) cutouts (`7 * n_capsules` vars:
    /// `[ax, ay, az, bx, by, bz, r]` per capsule) smoothly subtracted from the CAD `DesignZone`.
    ParametricCapsules {
        n_capsules: usize,
        radius_bounds: (f64, f64),
        blend_k: f64,
    },
    /// Mode B: 3D tensor-product uniform cubic [`Implicit3D::BSplineField3D`] level-set carved
    /// inside the CAD `DesignZone` (`grid[0] * grid[1] * grid[2]` control-weight variables).
    BSplineVoid {
        grid: [usize; 3],
        coeff_bounds: (f64, f64),
        blend_k: f64,
    },
    /// Mode B: 3D [`Implicit3D::RbfField3D`] level-set carved inside the CAD `DesignZone`
    /// (`centers.len()` weight variables).
    RbfVoid {
        centers: Vec<[f64; 3]>,
        radius: f64,
        kernel: RbfKernel,
        weight_bounds: (f64, f64),
        blend_k: f64,
    },
    /// Mode D: Spatially graded [`Implicit3D::Tpms`] lattice infill inside a thin outer shell
    /// conforming to the CAD `DesignZone` (`6` variables: `[t0, c_x, c_y, c_z, c_r, shell_t]`).
    GradedTpmsInfill {
        kind: TpmsKind,
        cell_size: [f64; 3],
        shell_thickness_bounds: (f64, f64),
        strut_thickness_bounds: (f64, f64),
        blend_k: f64,
    },
}

struct CustomSolidStageState {
    eff_sdf: Implicit3D,
    bbox: [[f64; 3]; 2],
    mass_kg: f64,
    ws: Option<SolidFemWorkspace>,
    fixed_dofs: Option<Vec<(usize, f64)>>,
    stage0_surf: Option<SurfaceMesh3D>,
    stage0_snapshot: Option<TopologySnapshot>,
}

/// Generic 3D CAD / [`MultiRegionImplicit3D`] topology optimization evaluator implementing
/// [`TopOptPhysics`].
///
/// Wraps any user-defined 3D CAD assembly (via [`crate::topopt::cad_assembly_to_multiregion_sdf_3d`])
/// or custom [`MultiRegionImplicit3D`] domain and optimizes its `DesignZone` with Mode A
/// (`ParametricCapsules`), Mode B (`BSplineField3D`, `RbfField3D`), or Mode D (`GradedTpmsInfill`)
/// while strictly preserving `PassiveSolid` keep-in bosses/flanges and `PassiveVoid` bolt holes.
#[derive(Clone, Debug)]
pub struct CustomSolid3DTopOpt {
    pub name: String,
    pub domain: MultiRegionImplicit3D,
    /// Padded 3D bounding box `[min, max]` [m].
    pub bbox: [[f64; 3]; 2],
    pub param_mode: CustomSolid3DParamMode,
    pub bc_spec: CustomSolid3DBcSpec,
    /// Young's modulus $E$ [Pa] (default `71.0e9` Pa).
    pub e_pa: f64,
    /// Poisson's ratio $\nu$ (default `0.33`).
    pub nu: f64,
    /// Material mass density $\rho$ [kg/m^3] (default `2700.0` kg/m^3).
    pub rho_kg_m3: f64,
    /// Allowable peak von Mises stress $\sigma_{\text{allow}}$ [Pa] (default `200.0e6` Pa).
    pub sigma_allow_pa: f64,
    /// Optional maximum allowable displacement [mm].
    pub max_disp_mm: Option<f64>,
    /// Optional minimum required fundamental natural frequency [Hz] (enables Stage 2 modal solve).
    pub min_freq_hz: Option<f64>,
    /// 3D DFM / DfAM check specification evaluated in Stage 0.
    pub dfm_spec: DfmSpec,
    /// Optional LPBF downward-facing overhang area limit [%] at `overhang_angle_deg`.
    pub max_overhang_area_pct: Option<f64>,
    /// Critical LPBF overhang angle from vertical `+Z` [deg] (default `45.0`).
    pub overhang_angle_deg: f64,
    /// Target 3D tetrahedral element size [m].
    pub mesh_size_m: f64,
    /// Minimum adaptive 3D tetrahedral element size [m].
    pub mesh_min_size_m: f64,
    /// Rivara refinement passes for 3D meshing.
    pub mesh_refine_passes: usize,
    /// Element order for Stage 1 FEA (`ElemShape::Tet4` or `ElemShape::Tet10`).
    pub elem_shape: ElemShape,
    /// Iso-surface extraction algorithm for preview & DFM (`MarchingTetrahedra` or `DualContouring`).
    pub extract_method: IsoExtractMethod,
    /// Linear solver configuration for 3D elasticity.
    pub solver_opts: SolidSolverOptions,
}

impl CustomSolid3DTopOpt {
    /// Constructs a [`CustomSolid3DTopOpt`] directly from a [`CadDomainSdf3D`] extracted by
    /// [`crate::topopt::cad_assembly_to_multiregion_sdf_3d`].
    pub fn from_cad_domain(
        name: impl Into<String>,
        cad: CadDomainSdf3D,
        param_mode: CustomSolid3DParamMode,
        bc_spec: CustomSolid3DBcSpec,
    ) -> Self {
        let span = (cad.bbox[1][0] - cad.bbox[0][0])
            .max(cad.bbox[1][1] - cad.bbox[0][1])
            .max(cad.bbox[1][2] - cad.bbox[0][2])
            .max(0.01);
        let mesh_size_m = (span / 10.0).clamp(0.0025, 0.025);
        let mesh_min_size_m = (0.65 * mesh_size_m).max(0.0018);
        let dfm_spec = DfmSpec {
            min_wall_m: Some((0.02 * span).clamp(0.001, 0.005)),
            max_wall_m: None,
            min_curvature_radius_m: None,
            min_clearance_m: None,
            max_overhang_deg: None,
            build_dir: [0.0, 0.0, 1.0],
            baseplate_z: Some(cad.bbox[0][2]),
            min_draft_deg: None,
            draw_dir: [0.0, 0.0, 1.0],
            draft_two_part_mold: false,
            check_islands: true,
            check_trapped_voids: false,
            radial_bridge: None,
            grid_res_2d: [48, 36],
            grid_res_3d: [24, 20, 18],
        };
        Self {
            name: name.into(),
            domain: cad.sdf,
            bbox: cad.bbox,
            param_mode,
            bc_spec,
            e_pa: 71.0e9,
            nu: 0.33,
            rho_kg_m3: 2700.0,
            sigma_allow_pa: 200.0e6,
            max_disp_mm: None,
            min_freq_hz: None,
            dfm_spec,
            max_overhang_area_pct: None,
            overhang_angle_deg: 45.0,
            mesh_size_m,
            mesh_min_size_m,
            mesh_refine_passes: 1,
            elem_shape: ElemShape::Tet4,
            extract_method: IsoExtractMethod::DualContouring,
            solver_opts: SolidSolverOptions {
                solver: SolidLinearSolver::Auto,
                cg_rtol: 1e-7,
                cg_max_iter: 10_000,
                cholesky_threshold: 50_000,
            },
        }
    }

    /// Tight inner (unpadded) bounding box of the domain's design regions.
    fn design_bbox(&self) -> [[f64; 3]; 2] {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for r in &self.domain.regions {
            if matches!(r.role, DomainRole::DesignZone) {
                for k in 0..3 {
                    lo[k] = lo[k].min(r.bbox[0][k]);
                    hi[k] = hi[k].max(r.bbox[1][k]);
                }
            }
        }
        if lo[0].is_finite() {
            [lo, hi]
        } else {
            self.bbox
        }
    }

    /// Compiles the parameterized 3D [`Implicit3D`] solid for `theta`, preserving all
    /// `PassiveSolid` keep-in bosses/mounts and `PassiveVoid` keep-out holes from `self.domain`.
    pub fn build_implicit(&self, theta: &[f64]) -> Result<(Implicit3D, [[f64; 3]; 2]), String> {
        let expected = self.var_bounds().len();
        if theta.len() != expected {
            return Err(format!(
                "CustomSolid3DTopOpt expects {expected} design variables, got {}",
                theta.len()
            ));
        }
        if theta.iter().any(|v| !v.is_finite()) {
            return Err("CustomSolid3DTopOpt received non-finite design variable".into());
        }

        let mut design_items: Vec<Implicit3D> = Vec::new();
        let mut keep_in_items: Vec<Implicit3D> = Vec::new();
        let mut keep_out_items: Vec<Implicit3D> = Vec::new();
        for r in &self.domain.regions {
            match r.role {
                DomainRole::PassiveVoid => keep_out_items.push(r.sdf.clone()),
                DomainRole::PassiveSolid => keep_in_items.push(r.sdf.clone()),
                _ => design_items.push(r.sdf.clone()),
            }
        }
        let design_env = if design_items.is_empty() {
            self.domain
                .to_effective_implicit(0.0)
                .ok_or_else(|| "CustomSolid3DTopOpt domain has no regions".to_string())?
        } else if design_items.len() == 1 {
            design_items.remove(0)
        } else {
            Implicit3D::SmoothUnionAll {
                items: design_items,
                k: 0.0,
            }
        };

        let dbb = self.design_bbox();
        let mut solid = match &self.param_mode {
            CustomSolid3DParamMode::ParametricCapsules {
                n_capsules,
                blend_k,
                ..
            } => {
                let nc = (*n_capsules).max(1);
                let mut caps = Vec::with_capacity(nc);
                for c in 0..nc {
                    let off = 7 * c;
                    caps.push(Implicit3D::Capsule3D {
                        a: [theta[off], theta[off + 1], theta[off + 2]],
                        b: [theta[off + 3], theta[off + 4], theta[off + 5]],
                        radius: theta[off + 6].abs().max(1e-4),
                    });
                }
                let voids = Implicit3D::SmoothUnionAll {
                    items: caps,
                    k: blend_k.abs(),
                };
                if *blend_k > 0.0 {
                    design_env.smooth_subtract(voids, *blend_k)
                } else {
                    design_env.subtract(voids)
                }
            }
            CustomSolid3DParamMode::BSplineVoid { grid, blend_k, .. } => {
                let bsp = Implicit3D::BSplineField3D {
                    min: dbb[0],
                    max: dbb[1],
                    nu: grid[0].max(2),
                    nv: grid[1].max(2),
                    nw: grid[2].max(2),
                    coeffs: theta.to_vec(),
                };
                if *blend_k > 0.0 {
                    design_env.smooth_subtract(bsp, *blend_k)
                } else {
                    design_env.subtract(bsp)
                }
            }
            CustomSolid3DParamMode::RbfVoid {
                centers,
                radius,
                kernel,
                blend_k,
                ..
            } => {
                let rbf = Implicit3D::RbfField3D {
                    centers: centers.clone(),
                    weights: theta.to_vec(),
                    radius: radius.abs().max(1e-4),
                    kernel: *kernel,
                    poly: [0.0; 4],
                };
                if *blend_k > 0.0 {
                    design_env.smooth_subtract(rbf, *blend_k)
                } else {
                    design_env.subtract(rbf)
                }
            }
            CustomSolid3DParamMode::GradedTpmsInfill {
                kind,
                cell_size,
                blend_k,
                ..
            } => {
                let t0 = theta[0].abs().max(1e-4);
                let grade = vec![theta[1], theta[2], theta[3], 0.0, 0.0, 0.0, theta[4]];
                let shell_t = theta[5].abs().max(1e-4);
                let tpms = Implicit3D::Tpms {
                    kind: *kind,
                    cell_size: *cell_size,
                    thickness: t0,
                    grade_coeffs: Some(grade),
                };
                let core = tpms.intersect(design_env.clone());
                let inner_core = Implicit3D::Offset {
                    inner: Box::new(design_env.clone()),
                    d: -shell_t,
                };
                let outer_skin = design_env.clone().subtract(inner_core);
                let k = blend_k.abs();
                let combined = if k > 0.0 {
                    core.smooth_union(outer_skin, k)
                } else {
                    core.union(outer_skin)
                };
                combined.intersect(design_env)
            }
        };

        if !keep_in_items.is_empty() {
            let keep_in = if keep_in_items.len() == 1 {
                keep_in_items.remove(0)
            } else {
                Implicit3D::SmoothUnionAll {
                    items: keep_in_items,
                    k: 0.0,
                }
            };
            solid = solid.union(keep_in);
        }
        if !keep_out_items.is_empty() {
            let keep_out = if keep_out_items.len() == 1 {
                keep_out_items.remove(0)
            } else {
                Implicit3D::SmoothUnionAll {
                    items: keep_out_items,
                    k: 0.0,
                }
            };
            solid = solid.subtract(keep_out);
        }

        let span = (self.bbox[1][0] - self.bbox[0][0])
            .max(self.bbox[1][1] - self.bbox[0][1])
            .max(self.bbox[1][2] - self.bbox[0][2])
            .max(0.01);
        let pad = (0.04 * span).max(0.002);
        let padded = pad_bbox_3d(self.bbox, pad);
        Ok((solid, padded))
    }

    fn build_bcs_and_loads(
        &self,
        mesh: &Mesh,
        eff_mesh_size: f64,
    ) -> Result<(Vec<(usize, f64)>, Vec<f64>), String> {
        let n_nodes = mesh.nodes.len();
        if n_nodes == 0 {
            return Err("CustomSolid3DTopOpt mesh has zero nodes".into());
        }
        let tol = (0.85 * eff_mesh_size).max(0.002);
        let mut is_fixed = vec![false; n_nodes];
        let mut fixed_dofs = Vec::new();
        let mut f_vec = vec![0.0; 3 * n_nodes];

        for (zone, _) in &self.bc_spec.fixed_zones {
            for ni in 0..n_nodes {
                if !is_fixed[ni] && zone.contains(mesh.nodes[ni], tol) {
                    is_fixed[ni] = true;
                    fixed_dofs.push((3 * ni, 0.0));
                    fixed_dofs.push((3 * ni + 1, 0.0));
                    fixed_dofs.push((3 * ni + 2, 0.0));
                }
            }
        }
        if fixed_dofs.len() < 9 {
            // Fallback: pin the lowest-X 5% (at least 6) nodes to eliminate rigid-body modes.
            let mut by_x: Vec<(f64, usize)> = mesh
                .nodes
                .iter()
                .enumerate()
                .map(|(i, p)| (p[0], i))
                .collect();
            by_x.sort_by(|a, b| a.0.total_cmp(&b.0));
            let take_n = (n_nodes / 20).clamp(6, n_nodes);
            for (_, ni) in by_x.into_iter().take(take_n) {
                if !is_fixed[ni] {
                    is_fixed[ni] = true;
                    fixed_dofs.push((3 * ni, 0.0));
                    fixed_dofs.push((3 * ni + 1, 0.0));
                    fixed_dofs.push((3 * ni + 2, 0.0));
                }
            }
        }

        let mut any_load = false;
        for lz in &self.bc_spec.load_zones {
            let mut matched: Vec<usize> = (0..n_nodes)
                .filter(|&i| !is_fixed[i] && lz.zone.contains(mesh.nodes[i], tol))
                .collect();
            if matched.is_empty() {
                let (cen, _) = lz.zone.center_and_extents(self.bbox);
                let mut dists: Vec<(f64, usize)> = (0..n_nodes)
                    .filter(|&i| !is_fixed[i])
                    .map(|i| {
                        let p = mesh.nodes[i];
                        let d2 = (p[0] - cen[0] as f64).powi(2)
                            + (p[1] - cen[1] as f64).powi(2)
                            + (p[2] - cen[2] as f64).powi(2);
                        (d2, i)
                    })
                    .collect();
                dists.sort_by(|a, b| a.0.total_cmp(&b.0));
                matched = dists.into_iter().take(6.min(n_nodes)).map(|(_, i)| i).collect();
            }
            if !matched.is_empty() {
                let inv = 1.0 / matched.len() as f64;
                for &ni in &matched {
                    f_vec[3 * ni] += lz.force_n[0] * inv;
                    f_vec[3 * ni + 1] += lz.force_n[1] * inv;
                    f_vec[3 * ni + 2] += lz.force_n[2] * inv;
                }
                any_load = true;
            }
        }
        if !any_load {
            // Fallback: apply -1000 N along -Z on max-X free nodes.
            let mut by_x: Vec<(f64, usize)> = (0..n_nodes)
                .filter(|&i| !is_fixed[i])
                .map(|i| (mesh.nodes[i][0], i))
                .collect();
            by_x.sort_by(|a, b| b.0.total_cmp(&a.0));
            let take_n = 8.min(by_x.len());
            if take_n == 0 {
                return Err("CustomSolid3DTopOpt mesh has no free load nodes".into());
            }
            let fz = -1000.0 / take_n as f64;
            for (_, ni) in by_x.into_iter().take(take_n) {
                f_vec[3 * ni + 2] += fz;
            }
        }
        Ok((fixed_dofs, f_vec))
    }

    fn build_annotations_3d(&self) -> Vec<TopOptAnnotation3D> {
        let mut anns = Vec::new();
        for (zone, lbl) in &self.bc_spec.fixed_zones {
            let (center, half_extents) = zone.center_and_extents(self.bbox);
            anns.push(TopOptAnnotation3D::FixedSupport {
                center,
                half_extents,
                label: lbl.clone(),
            });
        }
        for lz in &self.bc_spec.load_zones {
            let (origin, _) = lz.zone.center_and_extents(self.bbox);
            let fmag = (lz.force_n[0].powi(2) + lz.force_n[1].powi(2) + lz.force_n[2].powi(2))
                .sqrt()
                .max(1e-12);
            anns.push(TopOptAnnotation3D::ForceArrow {
                origin,
                dir: [
                    (lz.force_n[0] / fmag) as f32,
                    (lz.force_n[1] / fmag) as f32,
                    (lz.force_n[2] / fmag) as f32,
                ],
                label: if lz.label.is_empty() {
                    format!("F = {:.0} N", fmag)
                } else {
                    lz.label.clone()
                },
            });
        }
        for r in &self.domain.regions {
            let is_void = match r.role {
                DomainRole::PassiveSolid => false,
                DomainRole::PassiveVoid => true,
                _ => continue,
            };
            let center = [
                (0.5 * (r.bbox[0][0] + r.bbox[1][0])) as f32,
                (0.5 * (r.bbox[0][1] + r.bbox[1][1])) as f32,
                (0.5 * (r.bbox[0][2] + r.bbox[1][2])) as f32,
            ];
            let half_extents = [
                (0.5 * (r.bbox[1][0] - r.bbox[0][0]).abs()) as f32,
                (0.5 * (r.bbox[1][1] - r.bbox[0][1]).abs()) as f32,
                (0.5 * (r.bbox[1][2] - r.bbox[0][2]).abs()) as f32,
            ];
            anns.push(TopOptAnnotation3D::KeepZone {
                center,
                half_extents,
                is_void,
                label: r.name.clone(),
            });
        }
        anns
    }

    fn overhang_area_pct_from_surface(&self, surf: &SurfaceMesh3D) -> f64 {
        if surf.tris.is_empty() {
            return 0.0;
        }
        let z_base = self.dfm_spec.baseplate_z.unwrap_or(self.bbox[0][2]);
        let base_tol = 0.0015;
        let sin_lim = self.overhang_angle_deg.clamp(0.0, 90.0).to_radians().sin();
        let mut total = 0.0;
        let mut over = 0.0;
        for (ti, tri) in surf.tris.iter().enumerate() {
            let a = surf.verts[tri[0] as usize];
            let b = surf.verts[tri[1] as usize];
            let c = surf.verts[tri[2] as usize];
            if (a[2] + b[2] + c[2]) / 3.0 <= z_base + base_tol {
                continue;
            }
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cr = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let area = 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            if area <= 0.0 {
                continue;
            }
            total += area;
            if let Some(&n) = surf.normals.get(ti)
                && -n[2] > sin_lim
            {
                over += area;
            }
        }
        if total > 0.0 {
            100.0 * over / total
        } else {
            0.0
        }
    }

    fn run_stage0(
        &self,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        let t0 = Instant::now();
        if cancel.load(Ordering::Relaxed) {
            return Err("CustomSolid3DTopOpt Stage 0 cancelled".into());
        }
        let (eff_sdf, bbox) = self.build_implicit(theta)?;
        let nx = self.dfm_spec.grid_res_3d[0].max(8);
        let ny = self.dfm_spec.grid_res_3d[1].max(8);
        let nz = self.dfm_spec.grid_res_3d[2].max(8);
        let grid = SdfGrid3D::sample(&eff_sdf, bbox, nx, ny, nz);

        let mut dfm_query_spec = self.dfm_spec.clone();
        dfm_query_spec.check_islands = false;
        let dfm = evaluate_dfm_3d_on_grid(&grid, &eff_sdf, None, &dfm_query_spec);
        let islands = if self.dfm_spec.check_islands {
            grid.count_islands_subvoxel(0.45)
        } else {
            0
        };
        let surf = match self.extract_method {
            IsoExtractMethod::DualContouring => {
                extract_surface_3d_dual_contouring_from_grid(&grid, Some(&eff_sdf), 0.0)
            }
            IsoExtractMethod::MarchingTetrahedra => {
                extract_surface_3d_from_grid(&grid, Some(&eff_sdf), 0.0, 1)
            }
        };
        let vol_m3 = grid.solid_volume();
        if !(vol_m3 > 0.0) || !vol_m3.is_finite() {
            return Err("CustomSolid3DTopOpt volume quadrature returned non-positive volume".into());
        }
        let mass_kg = vol_m3 * self.rho_kg_m3;
        let ov_pct = self.overhang_area_pct_from_surface(&surf);

        let mut constraints = Vec::new();
        if let Some(t_min) = self.dfm_spec.min_wall_m {
            let meas = if dfm.min_wall_m.is_finite() {
                dfm.min_wall_m
            } else {
                0.0
            };
            constraints.push(ConstraintMargin::ge(
                "dfm_min_wall_mm",
                meas * 1e3,
                t_min * 1e3,
                "mm",
            ));
        }
        if let Some(max_ov) = self.max_overhang_area_pct {
            constraints.push(ConstraintMargin::le(
                "dfam_overhang_area_pct",
                ov_pct,
                max_ov,
                "%",
            ));
        }
        if self.dfm_spec.check_islands {
            constraints.push(ConstraintMargin::le(
                "dfm_floating_islands",
                islands as f64,
                0.0,
                "count",
            ));
        }
        if self.dfm_spec.check_trapped_voids {
            constraints.push(ConstraintMargin::le(
                "dfm_trapped_voids",
                dfm.trapped_voids as f64,
                0.0,
                "count",
            ));
        }

        let (mesh_3d, surf_area_m2, watertight) =
            surface_preview_from_mesh(&surf, [170, 186, 206, 255], &self.name, None);
        let mut snap_summary = BTreeMap::new();
        snap_summary.insert("volume_m3".to_string(), vol_m3);
        snap_summary.insert("surface_area_m2".to_string(), surf_area_m2);
        snap_summary.insert("watertight".to_string(), if watertight { 1.0 } else { 0.0 });
        snap_summary.insert("mass_kg".to_string(), mass_kg);
        snap_summary.insert("exact_build".to_string(), 1.0);

        let y_mid = 0.5 * (bbox[0][1] + bbox[1][1]);
        let mut snapshot = extract_cross_section_snapshot(
            &eff_sdf,
            bbox,
            SlicePlane::XzAtY(y_mid),
            40,
            28,
            "custom_solid_3d",
            "solid_xz_midplane",
            snap_summary,
        );
        snapshot.mesh_3d = mesh_3d;
        snapshot.volume_field_3d = Some(sdf_grid_to_volume_field_3d(&grid));
        snapshot.annotations_3d = self.build_annotations_3d();

        let mut metrics = BTreeMap::new();
        metrics.insert("exact_build".to_string(), 1.0);
        metrics.insert("mass_kg".to_string(), mass_kg);
        metrics.insert("volume_cm3".to_string(), vol_m3 * 1e6);
        metrics.insert("overhang_area_pct".to_string(), ov_pct);
        metrics.insert("dfm_islands".to_string(), islands as f64);

        let mut objectives = BTreeMap::new();
        objectives.insert("mass_kg".to_string(), mass_kg);
        let mut objective_grads = BTreeMap::new();
        if need_grads {
            let g_mass = compute_mass_shape_grad_on_surface(
                &surf,
                self.rho_kg_m3,
                |t| self.build_implicit(t).ok().map(|(eff, _)| eff),
                theta,
                (0.05 * self.mesh_size_m).max(1e-5),
                1e-4,
            );
            objective_grads.insert("mass_kg".to_string(), g_mass);
        }

        *state = Box::new(CustomSolidStageState {
            eff_sdf,
            bbox,
            mass_kg,
            ws: None,
            fixed_dofs: None,
            stage0_surf: Some(surf),
            stage0_snapshot: Some(snapshot.clone()),
        });

        Ok(StageOutcome {
            objectives,
            objective_grads,
            constraints,
            constraint_grads: Vec::new(),
            metrics,
            snapshot: Some(snapshot),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    fn run_stage1(
        &self,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        let t0 = Instant::now();
        if cancel.load(Ordering::Relaxed) {
            return Err("CustomSolid3DTopOpt Stage 1 cancelled".into());
        }
        if state.downcast_ref::<CustomSolidStageState>().is_none() {
            let _ = self.run_stage0(theta, false, state, cancel)?;
        }
        let st = state
            .downcast_mut::<CustomSolidStageState>()
            .ok_or_else(|| "internal state downcast error in CustomSolid3DTopOpt".to_string())?;

        let shape = if matches!(self.elem_shape, ElemShape::Tet10) {
            ElemShape::Tet10
        } else {
            ElemShape::Tet4
        };
        let (mesh, raw_inv_tets, pruned_elems) = mesh_solid_connected_tet(
            &st.eff_sdf,
            st.bbox,
            shape,
            self.mesh_size_m,
            self.mesh_min_size_m,
            self.mesh_refine_passes,
            cancel,
        )?;
        let inv_tets = count_inverted_tets(&mesh);
        let (fixed_dofs, f_vec) = self.build_bcs_and_loads(&mesh, self.mesh_size_m)?;

        let ws = SolidFemWorkspace::new_with_needs(
            &mesh,
            self.nu,
            PlaneKind::Strain,
            1.0,
            0.0,
            WorkspaceNeeds {
                mass: self.min_freq_hz.is_some(),
                thermal: false,
                thermo_elastic: false,
            },
            None,
        )?;
        let mesh_vol: f64 = ws.elem_volumes.iter().sum();
        let mesh_mass_kg = mesh_vol * self.rho_kg_m3;
        if mesh_mass_kg > 0.0 && mesh_mass_kg.is_finite() {
            st.mass_kg = mesh_mass_kg;
        }

        let rho_ones = vec![1.0; ws.n_elems];
        let mut cache = SolidSolverCache::default();
        let res = eval_compliance_and_ks_stress_unstructured(
            &ws,
            &rho_ones,
            StiffnessInterpolation::Simp {
                p: 1.0,
                e0: self.e_pa,
                e_min: self.e_pa * 1e-9,
            },
            0.0,
            StressAggregation::Ks {
                rho_ks: 12.0,
                sigma_ref: self.sigma_allow_pa,
            },
            &fixed_dofs,
            None,
            &f_vec,
            false,
            &self.solver_opts,
            &mut cache,
        )?;

        let u = &res.displacements;
        let mut max_disp_m = 0.0_f64;
        for ni in 0..mesh.nodes.len() {
            let d = (u[3 * ni] * u[3 * ni]
                + u[3 * ni + 1] * u[3 * ni + 1]
                + u[3 * ni + 2] * u[3 * ni + 2])
                .sqrt();
            if d > max_disp_m {
                max_disp_m = d;
            }
        }
        let max_disp_mm = max_disp_m * 1e3;
        let max_vm_mpa = res.max_stress_pa * 1e-6;
        let allow_mpa = self.sigma_allow_pa * 1e-6;
        if !res.compliance.is_finite() || !(res.compliance > 0.0) || !max_vm_mpa.is_finite() {
            return Err(format!(
                "CustomSolid3DTopOpt elasticity produced non-physical response (compliance={}, max_vm_mpa={})",
                res.compliance, max_vm_mpa
            ));
        }

        let mut constraints = vec![ConstraintMargin::le(
            "max_von_mises_mpa",
            max_vm_mpa,
            allow_mpa,
            "MPa",
        )];
        if let Some(lim_mm) = self.max_disp_mm {
            constraints.push(ConstraintMargin::le(
                "max_disp_mm",
                max_disp_mm,
                lim_mm,
                "mm",
            ));
        }

        let mut objectives = BTreeMap::new();
        objectives.insert("mass_kg".to_string(), st.mass_kg);
        objectives.insert("compliance_j".to_string(), res.compliance);

        let mut metrics = BTreeMap::new();
        metrics.insert("compliance_j".to_string(), res.compliance);
        metrics.insert("max_von_mises_mpa".to_string(), max_vm_mpa);
        metrics.insert("ks_von_mises_mpa".to_string(), res.aggregated_stress_pa * 1e-6);
        metrics.insert("max_disp_mm".to_string(), max_disp_mm);
        metrics.insert("mesh_nodes".to_string(), ws.n_nodes as f64);
        metrics.insert("mesh_elems".to_string(), ws.n_elems as f64);
        metrics.insert("inverted_tets".to_string(), inv_tets as f64);
        metrics.insert("raw_inverted_tets".to_string(), raw_inv_tets as f64);
        metrics.insert("pruned_disconnected_elems".to_string(), pruned_elems as f64);
        metrics.insert("mesh_mass_kg".to_string(), st.mass_kg);

        let elem_vm_mpa: Vec<f64> = res.elem_von_mises_pa.iter().map(|&s| s * 1e-6).collect();
        let stage1_snapshot = st.stage0_snapshot.clone().map(|mut snap| {
            if let Some(surf) = st.stage0_surf.as_ref() {
                let (preview, _, _) = surface_preview_multi_from_fea(
                    surf,
                    [170, 186, 206, 255],
                    &self.name,
                    &mesh,
                    &elem_vm_mpa,
                    u,
                );
                if preview.is_some() {
                    snap.mesh_3d = preview;
                }
            }
            snap.summary_metrics
                .insert("mass_kg".to_string(), st.mass_kg);
            snap.summary_metrics
                .insert("compliance_j".to_string(), res.compliance);
            snap.summary_metrics
                .insert("max_von_mises_mpa".to_string(), max_vm_mpa);
            snap.summary_metrics
                .insert("max_disp_mm".to_string(), max_disp_mm);
            snap
        });

        let mut objective_grads = BTreeMap::new();
        if need_grads {
            let sg = compute_shape_grads_3d(
                &mesh,
                &ws,
                u,
                self.e_pa,
                self.rho_kg_m3,
                |t| self.build_implicit(t).ok().map(|(eff, _)| eff),
                theta,
                (0.05 * self.mesh_size_m).max(1e-5),
                1e-4,
            );
            objective_grads.insert("mass_kg".to_string(), sg.d_mass_d_theta);
            objective_grads.insert("compliance_j".to_string(), sg.d_compliance_d_theta);
        }

        st.ws = Some(ws);
        st.fixed_dofs = Some(fixed_dofs);

        Ok(StageOutcome {
            objectives,
            objective_grads,
            constraints,
            constraint_grads: Vec::new(),
            metrics,
            snapshot: stage1_snapshot,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    fn run_stage2(
        &self,
        theta: &[f64],
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        let t0 = Instant::now();
        if cancel.load(Ordering::Relaxed) {
            return Err("CustomSolid3DTopOpt Stage 2 cancelled".into());
        }
        let has_ws = state
            .downcast_ref::<CustomSolidStageState>()
            .is_some_and(|s| s.ws.is_some() && s.fixed_dofs.is_some());
        if !has_ws {
            let _ = self.run_stage1(theta, false, state, cancel)?;
        }
        let st = state
            .downcast_ref::<CustomSolidStageState>()
            .ok_or_else(|| "internal state downcast error in CustomSolid3DTopOpt Stage 2".to_string())?;
        let ws = st
            .ws
            .as_ref()
            .ok_or_else(|| "missing SolidFemWorkspace for CustomSolid3DTopOpt Stage 2".to_string())?;
        let fixed_dofs = st
            .fixed_dofs
            .as_ref()
            .ok_or_else(|| "missing fixed_dofs for CustomSolid3DTopOpt Stage 2".to_string())?;
        let rho_ones = vec![1.0; ws.n_elems];
        let modal = eval_modal_unstructured(
            ws,
            &rho_ones,
            StiffnessInterpolation::Simp {
                p: 1.0,
                e0: self.e_pa,
                e_min: 1.0,
            },
            MassInterpolation::Linear {
                rho0: self.rho_kg_m3,
                rho_min: 1e-6,
            },
            true,
            &[],
            fixed_dofs,
            None,
            3,
            8.0,
            1e-4,
            200,
        )?;
        let f1_hz = modal.freqs_hz.first().copied().unwrap_or(0.0);
        let mut constraints = Vec::new();
        if let Some(fmin) = self.min_freq_hz {
            constraints.push(ConstraintMargin::ge("min_freq_hz", f1_hz, fmin, "Hz"));
        }
        let mut metrics = BTreeMap::new();
        for (i, &f) in modal.freqs_hz.iter().enumerate() {
            metrics.insert(format!("f{}_hz", i + 1), f);
        }
        Ok(StageOutcome {
            objectives: BTreeMap::new(),
            objective_grads: BTreeMap::new(),
            constraints,
            constraint_grads: Vec::new(),
            metrics,
            snapshot: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    /// Runs high-fidelity quadratic `Tet10` static stress + modal verification for candidate
    /// `theta` on this custom 3D CAD domain.
    pub fn verify_candidate_high_fidelity_tet10(
        &self,
        theta: &[f64],
        cancel: &AtomicBool,
    ) -> Result<AssemblyHighFidelityReport, String> {
        let t0 = Instant::now();
        if cancel.load(Ordering::Relaxed) {
            return Err("CustomSolid3DTopOpt Tet10 verification cancelled".into());
        }
        let (eff_sdf, bbox) = self.build_implicit(theta)?;
        let eff_size = (0.88 * self.mesh_size_m).max(0.0022);
        let eff_min_size = (0.88 * self.mesh_min_size_m).min(0.75 * eff_size).max(0.0018);
        let (mesh, _, _) = mesh_solid_connected_tet(
            &eff_sdf,
            bbox,
            ElemShape::Tet10,
            eff_size,
            eff_min_size,
            self.mesh_refine_passes.max(1),
            cancel,
        )?;
        let inv_tets = count_inverted_tets(&mesh);
        let (fixed_dofs, f_vec) = self.build_bcs_and_loads(&mesh, eff_size)?;
        let ws = SolidFemWorkspace::new_with_needs(
            &mesh,
            self.nu,
            PlaneKind::Strain,
            1.0,
            0.0,
            WorkspaceNeeds {
                mass: true,
                thermal: false,
                thermo_elastic: false,
            },
            None,
        )?;
        let vol_m3: f64 = ws.elem_volumes.iter().sum();
        let mass_kg = vol_m3 * self.rho_kg_m3;
        let rho_ones = vec![1.0; ws.n_elems];
        let mut cache = SolidSolverCache::default();
        let res = eval_compliance_and_ks_stress_unstructured(
            &ws,
            &rho_ones,
            StiffnessInterpolation::Simp {
                p: 1.0,
                e0: self.e_pa,
                e_min: self.e_pa * 1e-9,
            },
            0.0,
            StressAggregation::Ks {
                rho_ks: 12.0,
                sigma_ref: self.sigma_allow_pa,
            },
            &fixed_dofs,
            None,
            &f_vec,
            false,
            &self.solver_opts,
            &mut cache,
        )?;

        let u = &res.displacements;
        let mut max_disp_m = 0.0_f64;
        for ni in 0..mesh.nodes.len() {
            let d = (u[3 * ni] * u[3 * ni]
                + u[3 * ni + 1] * u[3 * ni + 1]
                + u[3 * ni + 2] * u[3 * ni + 2])
                .sqrt();
            if d > max_disp_m {
                max_disp_m = d;
            }
        }
        let max_disp_mm = max_disp_m * 1e3;
        let modal_freqs_hz = eval_modal_unstructured(
            &ws,
            &rho_ones,
            StiffnessInterpolation::Simp {
                p: 1.0,
                e0: self.e_pa,
                e_min: 1.0,
            },
            MassInterpolation::Linear {
                rho0: self.rho_kg_m3,
                rho_min: 1e-6,
            },
            true,
            &[],
            &fixed_dofs,
            None,
            3,
            8.0,
            1e-4,
            200,
        )
        .map(|m| m.freqs_hz)
        .unwrap_or_default();

        let surf = extract_surface_3d_with_method(&eff_sdf, bbox, 44, 36, 32, 0.0, 2, self.extract_method);
        let elem_vm_mpa: Vec<f64> = res.elem_von_mises_pa.iter().map(|&s| s * 1e-6).collect();
        let (surface_preview, surface_area_m2, watertight_surface) = surface_preview_multi_from_fea(
            &surf,
            [170, 186, 206, 255],
            &format!("{} (Tet10 Verified)", self.name),
            &mesh,
            &elem_vm_mpa,
            u,
        );
        let max_vm_mpa = res.max_stress_pa * 1e-6;
        let allow_mpa = self.sigma_allow_pa * 1e-6;
        let meets_freq_limit = self
            .min_freq_hz
            .and_then(|fmin| modal_freqs_hz.first().map(|&f1| f1 >= fmin));

        Ok(AssemblyHighFidelityReport {
            label: format!("{} (Tet10)", self.name),
            elem_shape: "Tet10".to_string(),
            n_nodes: mesh.nodes.len(),
            n_elems: mesh.elems.len(),
            inverted_tets: inv_tets,
            mass_kg,
            volume_cm3: vol_m3 * 1e6,
            compliance_j: res.compliance,
            max_von_mises_mpa: max_vm_mpa,
            ks_von_mises_mpa: res.aggregated_stress_pa * 1e-6,
            max_disp_mm,
            bore_deflection_mm: None,
            modal_freqs_hz,
            watertight_surface,
            surface_area_m2,
            meets_stress_limit: max_vm_mpa <= allow_mpa,
            meets_deflection_limit: self.max_disp_mm.map(|lim| max_disp_mm <= lim),
            meets_freq_limit,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            surface_preview,
        })
    }
}

impl TopOptPhysics for CustomSolid3DTopOpt {
    fn name(&self) -> &str {
        &self.name
    }

    fn stages(&self) -> Vec<EvalStageSpec> {
        let mut stages = vec![
            EvalStageSpec {
                name: "3D CAD SDF Rebuild & DFM Gate".to_string(),
                nominal_ms: 5.0,
                gate: true,
            },
            EvalStageSpec {
                name: format!("3D {:?} Static Compliance & Stress", self.elem_shape),
                nominal_ms: 140.0,
                gate: true,
            },
        ];
        if self.min_freq_hz.is_some() {
            stages.push(EvalStageSpec {
                name: "3D Fundamental Modal Frequency".to_string(),
                nominal_ms: 160.0,
                gate: false,
            });
        }
        stages
    }

    fn objective_specs(&self) -> Vec<(String, bool, String)> {
        vec![
            ("mass_kg".to_string(), true, "kg".to_string()),
            ("compliance_j".to_string(), true, "J".to_string()),
        ]
    }

    fn var_bounds(&self) -> Vec<(String, f64, f64)> {
        let dbb = self.design_bbox();
        match &self.param_mode {
            CustomSolid3DParamMode::ParametricCapsules {
                n_capsules,
                radius_bounds,
                ..
            } => {
                let nc = (*n_capsules).max(1);
                let mut out = Vec::with_capacity(7 * nc);
                for c in 0..nc {
                    for (tag, ax) in [("ax", 0), ("ay", 1), ("az", 2), ("bx", 0), ("by", 1), ("bz", 2)] {
                        out.push((format!("cap{c}_{tag}"), dbb[0][ax], dbb[1][ax]));
                    }
                    out.push((format!("cap{c}_r"), radius_bounds.0, radius_bounds.1));
                }
                out
            }
            CustomSolid3DParamMode::BSplineVoid {
                grid, coeff_bounds, ..
            } => {
                let (nu, nv, nw) = (grid[0].max(2), grid[1].max(2), grid[2].max(2));
                let mut out = Vec::with_capacity(nu * nv * nw);
                for i in 0..nu {
                    for j in 0..nv {
                        for k in 0..nw {
                            out.push((format!("bsp_{i}_{j}_{k}"), coeff_bounds.0, coeff_bounds.1));
                        }
                    }
                }
                out
            }
            CustomSolid3DParamMode::RbfVoid {
                centers,
                weight_bounds,
                ..
            } => (0..centers.len())
                .map(|k| (format!("rbf_w{k}"), weight_bounds.0, weight_bounds.1))
                .collect(),
            CustomSolid3DParamMode::GradedTpmsInfill {
                shell_thickness_bounds,
                strut_thickness_bounds,
                ..
            } => vec![
                ("tpms_t0".to_string(), strut_thickness_bounds.0, strut_thickness_bounds.1),
                ("tpms_grade_x".to_string(), -0.025, 0.025),
                ("tpms_grade_y".to_string(), -0.025, 0.025),
                ("tpms_grade_z".to_string(), -0.025, 0.025),
                ("tpms_grade_r".to_string(), -0.025, 0.025),
                ("shell_t".to_string(), shell_thickness_bounds.0, shell_thickness_bounds.1),
            ],
        }
    }

    fn baseline(&self) -> Option<Vec<f64>> {
        let dbb = self.design_bbox();
        let ctr = [
            0.5 * (dbb[0][0] + dbb[1][0]),
            0.5 * (dbb[0][1] + dbb[1][1]),
            0.5 * (dbb[0][2] + dbb[1][2]),
        ];
        match &self.param_mode {
            CustomSolid3DParamMode::ParametricCapsules {
                n_capsules,
                radius_bounds,
                ..
            } => {
                let nc = (*n_capsules).max(1);
                let span_x = (dbb[1][0] - dbb[0][0]).abs();
                let r0 = 0.5 * (radius_bounds.0 + radius_bounds.1);
                let mut v = Vec::with_capacity(7 * nc);
                for c in 0..nc {
                    let frac = (c as f64 + 0.5) / nc as f64;
                    let xc = dbb[0][0] + frac * span_x;
                    v.extend_from_slice(&[
                        xc - 0.1 * span_x,
                        ctr[1],
                        ctr[2],
                        xc + 0.1 * span_x,
                        ctr[1],
                        ctr[2],
                        r0,
                    ]);
                }
                Some(v)
            }
            CustomSolid3DParamMode::BSplineVoid {
                grid, coeff_bounds, ..
            } => {
                let n = grid[0].max(2) * grid[1].max(2) * grid[2].max(2);
                // Positive baseline keeps the initial CAD solid intact before carving voids.
                let init = (0.35 * coeff_bounds.1).clamp(coeff_bounds.0, coeff_bounds.1);
                Some(vec![init; n])
            }
            CustomSolid3DParamMode::RbfVoid {
                centers,
                weight_bounds,
                ..
            } => {
                let init = (0.35 * weight_bounds.1).clamp(weight_bounds.0, weight_bounds.1);
                Some(vec![init; centers.len()])
            }
            CustomSolid3DParamMode::GradedTpmsInfill {
                shell_thickness_bounds,
                strut_thickness_bounds,
                ..
            } => Some(vec![
                0.55 * (strut_thickness_bounds.0 + strut_thickness_bounds.1),
                0.0,
                0.0,
                0.0,
                0.0,
                0.55 * (shell_thickness_bounds.0 + shell_thickness_bounds.1),
            ]),
        }
    }

    fn eval_stage(
        &self,
        stage_idx: usize,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        match stage_idx {
            0 => self.run_stage0(theta, need_grads, state, cancel),
            1 => self.run_stage1(theta, need_grads, state, cancel),
            2 if self.min_freq_hz.is_some() => self.run_stage2(theta, state, cancel),
            _ => Err(format!(
                "CustomSolid3DTopOpt: invalid stage index {stage_idx}"
            )),
        }
    }
}

// =================================================================================================
// Unit Tests
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gearbox_lights_out_20_sample_rebuild_and_stage01_fea() {
        // 1. 20-sample lights-out rebuild benchmark asserting 20/20 valid watertight builds
        let report = run_lights_out_rebuild_benchmark(20);
        assert_eq!(report.n_samples, 20);
        assert_eq!(
            report.exact_builds, 20,
            "expected 20/20 exact SDF builds, got {}",
            report.exact_builds
        );
        assert_eq!(
            report.watertight_surfaces, 20,
            "expected 20/20 watertight manifold surfaces, got {}",
            report.watertight_surfaces
        );
        assert_eq!(
            report.zero_inverted_tet_meshes, 20,
            "expected 20/20 zero-inverted Tet4 meshes, got {}",
            report.zero_inverted_tet_meshes
        );
        assert!(report.min_volume_cm3 > 100.0 && report.max_volume_cm3 > report.min_volume_cm3);

        // 2. Stage 0 + Stage 1 3D Tet4 FEA completion on baseline gearbox housing
        let mut prob = GearboxHousingTopOpt::default();
        prob.mesh_size_m = 0.024;
        prob.mesh_min_size_m = 0.018;
        prob.mesh_refine_passes = 0;
        prob.enable_modal_stage = false;

        let theta = prob.baseline().expect("baseline exists");
        let cancel = AtomicBool::new(false);
        let mut state: Box<dyn Any + Send> = Box::new(());

        let s0 = prob
            .eval_stage(0, &theta, false, &mut state, &cancel)
            .expect("Stage 0 should succeed");
        assert!(
            s0.is_feasible(),
            "baseline gearbox Stage 0 DFM constraints should be feasible: {:?}",
            s0.constraints
        );
        assert_eq!(s0.metrics.get("exact_build").copied(), Some(1.0));
        assert!(s0.objectives["mass_kg"] > 0.5 && s0.objectives["mass_kg"] < 15.0);
        let snap = s0.snapshot.as_ref().expect("Stage 0 snapshot expected");
        assert!(!snap.contours.is_empty(), "YZ cross-section contours expected");

        let s1 = prob
            .eval_stage(1, &theta, false, &mut state, &cancel)
            .expect("Stage 1 3D Tet4 FEA should succeed");
        let comp = s1.objectives["compliance_j"];
        assert!(comp.is_finite() && comp > 0.0, "positive compliance expected, got {comp}");
        assert!(
            s1.metrics["max_von_mises_mpa"].is_finite() && s1.metrics["max_von_mises_mpa"] > 0.0
        );
        assert_eq!(s1.metrics["inverted_tets"], 0.0);
    }

    #[test]
    fn graded_tpms_panel_stage0_and_stage1_completion() {
        let mut panel = GradedTpmsPanelTopOpt::default();
        panel.mesh_size_m = 0.0055;
        panel.mesh_min_size_m = 0.0045;
        panel.mesh_refine_passes = 0;

        let theta = panel.baseline().expect("baseline exists");
        let cancel = AtomicBool::new(false);
        let mut state: Box<dyn Any + Send> = Box::new(());

        let s0 = panel
            .eval_stage(0, &theta, false, &mut state, &cancel)
            .expect("TPMS Stage 0 should succeed");
        assert!(
            s0.is_feasible(),
            "baseline TPMS panel Stage 0 DfAM should pass: {:?}",
            s0.constraints
        );
        assert!(s0.objectives["mass_kg"] > 0.0);
        assert!(s0.snapshot.is_some());

        let s1 = panel
            .eval_stage(1, &theta, true, &mut state, &cancel)
            .expect("TPMS Stage 1 3D Tet4 FEA should succeed");
        assert!(s1.objectives["compliance_j"].is_finite() && s1.objectives["compliance_j"] > 0.0);
        assert!(s1.metrics["max_von_mises_mpa"] > 0.0);
        assert_eq!(s1.objective_grads["mass_kg"].len(), 6);
        assert_eq!(s1.objective_grads["compliance_j"].len(), 6);
        // Increasing nominal TPMS strut thickness increases mass and decreases compliance.
        assert!(s1.objective_grads["mass_kg"][0] > 0.0);
        assert!(s1.objective_grads["compliance_j"][0] < 0.0);
    }

    #[test]
    fn custom_solid_3d_bspline_and_tet10_verification() {
        use crate::geom::implicit::ImplicitRegion3D;
        let dom = MultiRegionImplicit3D::new(vec![
            ImplicitRegion3D {
                id: 1,
                name: "bracket_body".to_string(),
                role: DomainRole::DesignZone,
                sdf: Implicit3D::Box {
                    center: [0.04, 0.015, 0.015],
                    half_extents: [0.04, 0.015, 0.015],
                },
                bbox: [[0.0, 0.0, 0.0], [0.08, 0.03, 0.03]],
            },
            ImplicitRegion3D {
                id: 2,
                name: "fixed_mount".to_string(),
                role: DomainRole::PassiveSolid,
                sdf: Implicit3D::Box {
                    center: [0.006, 0.015, 0.015],
                    half_extents: [0.006, 0.015, 0.015],
                },
                bbox: [[0.0, 0.0, 0.0], [0.012, 0.03, 0.03]],
            },
            ImplicitRegion3D {
                id: 3,
                name: "bolt_hole".to_string(),
                role: DomainRole::PassiveVoid,
                sdf: Implicit3D::Cylinder {
                    a: [0.006, 0.015, -0.005],
                    b: [0.006, 0.015, 0.035],
                    radius: 0.003,
                },
                bbox: [[0.0, 0.0, 0.0], [0.012, 0.03, 0.03]],
            },
        ]);
        let cad = CadDomainSdf3D {
            sdf: dom,
            bbox: [[0.0, 0.0, 0.0], [0.08, 0.03, 0.03]],
            volume_m3: 0.08 * 0.03 * 0.03,
            part_names: vec![
                "bracket_body".to_string(),
                "fixed_mount".to_string(),
                "bolt_hole".to_string(),
            ],
        };
        let bc = CustomSolid3DBcSpec {
            fixed_zones: vec![(
                CustomSolid3DZone::PlaneSlice {
                    axis: 0,
                    coord: 0.0,
                    tol: 0.004,
                },
                "Fixed Root".to_string(),
            )],
            load_zones: vec![CustomSolid3DLoadZone {
                zone: CustomSolid3DZone::PlaneSlice {
                    axis: 0,
                    coord: 0.08,
                    tol: 0.005,
                },
                force_n: [0.0, 0.0, -500.0],
                label: "Tip Load".to_string(),
            }],
        };
        let mut prob = CustomSolid3DTopOpt::from_cad_domain(
            "Custom 3D Bracket",
            cad,
            CustomSolid3DParamMode::BSplineVoid {
                grid: [3, 2, 2],
                coeff_bounds: (-0.01, 0.01),
                blend_k: 0.002,
            },
            bc,
        );
        prob.mesh_size_m = 0.012;
        prob.mesh_min_size_m = 0.009;
        prob.mesh_refine_passes = 0;

        let theta = prob.baseline().expect("baseline exists");
        let cancel = AtomicBool::new(false);
        let mut state: Box<dyn Any + Send> = Box::new(());

        let s0 = prob
            .eval_stage(0, &theta, true, &mut state, &cancel)
            .expect("CustomSolid3DTopOpt Stage 0 should succeed");
        let snap = s0.snapshot.as_ref().expect("Stage 0 snapshot expected");
        assert!(snap.volume_field_3d.is_some());
        assert!(!snap.annotations_3d.is_empty());

        let s1 = prob
            .eval_stage(1, &theta, true, &mut state, &cancel)
            .expect("CustomSolid3DTopOpt Stage 1 should succeed");
        assert!(s1.objectives["compliance_j"] > 0.0);
        assert_eq!(s1.objective_grads["compliance_j"].len(), theta.len());

        let hf = prob
            .verify_candidate_high_fidelity_tet10(&theta, &cancel)
            .expect("Tet10 high-fidelity verification should succeed");
        assert_eq!(hf.elem_shape, "Tet10");
        assert!(hf.compliance_j > 0.0 && hf.max_von_mises_mpa > 0.0);
        let prev = hf.surface_preview.expect("high-res preview expected");
        assert!(prev.vertex_fields.contains_key("Von Mises Stress"));
        assert!(prev.vertex_fields.contains_key("Displacement"));
    }
}
