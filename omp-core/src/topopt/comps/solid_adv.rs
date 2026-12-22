//! Model-map runner and masked 2D `Tri3` mesh builder for `topopt_solid_adv`.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use crate::fe::{ElemShape, Mesh};
use crate::params::P;
use crate::pde::solid::mat::PlaneKind;
use crate::run::CaseResult;
use crate::topopt::driver::{CustomMmaStep, DensityMmaConfig, DensityMmaEval, run_custom_mma_loop, run_density_mma};
use crate::topopt::eval_solid::{
    ConductivityInterpolation, LoadCase, MassInterpolation, PortSpring, SolidFemWorkspace, SolidSolverCache,
    SolidSolverOptions, StiffnessInterpolation, StressAggregation, eval_compliance_and_ks_stress_unstructured,
    eval_compliance_density, eval_compliant_mechanism_unstructured, eval_modal_unstructured,
    eval_thermal_conduction_unstructured,
};
use crate::topopt::map_extract::{extract_solid_2d_from_map, find_connected_part};
use crate::topopt::mma::{
    BuildDirection, ConeFilter, DensityFilter, HeavisideProjection, LangelaarAmFilter, RobustTriplet,
};
use crate::topopt::{
    ConstraintMargin, TopOptAnnotation2D, TopologySnapshot, cad_assembly_to_domain_2d, extract_density_contours_2d,
};

use super::helpers::{
    attach_extruded_3d_preview, build_continuum_study_result, col_to_row_major, grid_row_major_to_field,
    mirror_y_col_major, push_curve, push_metric, push_scalar_channel, sharp_beta_schedule, snapshot_to_field,
};
use super::params::TopoptSolidAdvParams;

// ------------------------------------------------------------------------------------ 4. topopt_solid_adv

/// Compacted 2D structured `Tri3` mesh over an arbitrary 4-connected active cell mask on
/// `bbox = ([x0, y0], [x1, y1])`. Inactive cells (such as an L-bracket's upper-right cutout or
/// void regions outside a linked CAD silhouette) are omitted completely so there are zero
/// disconnected DOFs or phantom cutout triangles in the FEM stiffness matrix.
struct MaskedTriMesh {
    nx: usize,
    ny: usize,
    mesh: Mesh,
    centroids: Vec<[f64; 3]>,
    cell_vols: Vec<f64>,
    active_coords: Vec<(usize, usize)>,
    grid_to_node: Vec<Option<usize>>,
}

impl MaskedTriMesh {
    fn build(nx: usize, ny: usize, bbox: ([f64; 2], [f64; 2]), raw_active: Option<&[bool]>) -> Result<Self, String> {
        let n_grid = nx * ny;
        let mut active = match raw_active {
            Some(m) if m.len() == n_grid => m.to_vec(),
            _ => vec![true; n_grid],
        };
        // Keep only the largest 4-connected active component so FEM matrices are never singular.
        let mut visited = vec![false; n_grid];
        let mut best_comp: Vec<usize> = Vec::new();
        let mut queue = std::collections::VecDeque::new();
        let mut cur_comp = Vec::new();
        for ix in 0..nx {
            for iy in 0..ny {
                let idx = ix * ny + iy;
                if !active[idx] || visited[idx] {
                    continue;
                }
                visited[idx] = true;
                cur_comp.clear();
                queue.push_back((ix, iy));
                while let Some((cx, cy)) = queue.pop_front() {
                    cur_comp.push(cx * ny + cy);
                    for (nx_i, ny_i, ok) in [
                        (cx.wrapping_sub(1), cy, cx > 0),
                        (cx + 1, cy, cx + 1 < nx),
                        (cx, cy.wrapping_sub(1), cy > 0),
                        (cx, cy + 1, cy + 1 < ny),
                    ] {
                        if !ok {
                            continue;
                        }
                        let nidx = nx_i * ny + ny_i;
                        if active[nidx] && !visited[nidx] {
                            visited[nidx] = true;
                            queue.push_back((nx_i, ny_i));
                        }
                    }
                }
                if cur_comp.len() > best_comp.len() {
                    best_comp = cur_comp.clone();
                }
            }
        }
        if best_comp.is_empty() {
            return Err("active 2D TopOpt domain contains zero cells".into());
        }
        active.fill(false);
        for idx in best_comp {
            active[idx] = true;
        }

        let lx = (bbox.1[0] - bbox.0[0]).max(1e-9);
        let ly = (bbox.1[1] - bbox.0[1]).max(1e-9);
        let dx = lx / nx as f64;
        let dy = ly / ny as f64;
        let cell_vol = dx * dy;

        let mut nodes: Vec<[f64; 3]> = Vec::new();
        let mut grid_to_node = vec![None; (nx + 1) * (ny + 1)];
        let mut get_or_add_node = |gx: usize, gy: usize| -> u32 {
            let gidx = gx * (ny + 1) + gy;
            if let Some(id) = grid_to_node[gidx] {
                return id as u32;
            }
            let id = nodes.len();
            nodes.push([bbox.0[0] + gx as f64 * dx, bbox.0[1] + gy as f64 * dy, 0.0]);
            grid_to_node[gidx] = Some(id);
            id as u32
        };

        let mut active_coords = Vec::new();
        let mut elems = Vec::new();
        let mut centroids = Vec::new();
        for ix in 0..nx {
            for iy in 0..ny {
                let gcell = ix * ny + iy;
                if !active[gcell] {
                    continue;
                }
                active_coords.push((ix, iy));
                let n00 = get_or_add_node(ix, iy);
                let n10 = get_or_add_node(ix + 1, iy);
                let n11 = get_or_add_node(ix + 1, iy + 1);
                let n01 = get_or_add_node(ix, iy + 1);
                elems.push(vec![n00, n10, n11]);
                elems.push(vec![n00, n11, n01]);
                centroids.push([bbox.0[0] + (ix as f64 + 0.5) * dx, bbox.0[1] + (iy as f64 + 0.5) * dy, 0.0]);
            }
        }
        let n_active = active_coords.len();
        let mut mesh =
            Mesh { nodes, elems, shape: ElemShape::Tri3, elem_region: vec![0; 2 * n_active], ..Default::default() };
        mesh.finalize();
        Ok(Self { nx, ny, mesh, centroids, cell_vols: vec![cell_vol; n_active], active_coords, grid_to_node })
    }

    #[inline]
    fn n_active(&self) -> usize {
        self.active_coords.len()
    }

    #[inline]
    fn node_at(&self, gx: usize, gy: usize) -> Option<usize> {
        if gx <= self.nx && gy <= self.ny { self.grid_to_node[gx * (self.ny + 1) + gy] } else { None }
    }

    fn scatter_active_to_grid(&self, active_vals: &[f64], fill: f64) -> Vec<f64> {
        let mut out = vec![fill; self.nx * self.ny];
        for (&(ix, iy), &v) in self.active_coords.iter().zip(active_vals) {
            out[ix * self.ny + iy] = v;
        }
        out
    }

    fn gather_grid_to_active(&self, grid_col: &[f64]) -> Vec<f64> {
        self.active_coords.iter().map(|&(ix, iy)| grid_col[ix * self.ny + iy]).collect()
    }

    fn cell_disp_fields_mm(&self, u: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n_grid = self.nx * self.ny;
        let mut ux = vec![0.0_f64; n_grid];
        let mut uy = vec![0.0_f64; n_grid];
        let mut mag = vec![0.0_f64; n_grid];
        for &(ix, iy) in &self.active_coords {
            let corners = [
                self.node_at(ix, iy),
                self.node_at(ix + 1, iy),
                self.node_at(ix + 1, iy + 1),
                self.node_at(ix, iy + 1),
            ];
            let mut sx = 0.0;
            let mut sy = 0.0;
            let mut cnt = 0.0;
            for n_opt in corners {
                if let Some(n) = n_opt
                    && 2 * n + 1 < u.len()
                {
                    sx += u[2 * n];
                    sy += u[2 * n + 1];
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 {
                let vx = (sx / cnt) * 1e3;
                let vy = (sy / cnt) * 1e3;
                let c = ix * self.ny + iy;
                ux[c] = vx;
                uy[c] = vy;
                mag[c] = vx.hypot(vy);
            }
        }
        (ux, uy, mag)
    }

    fn cell_mode_mag(&self, phi: &[f64]) -> Vec<f64> {
        let n_grid = self.nx * self.ny;
        let mut out = vec![0.0_f64; n_grid];
        let mut peak = 0.0_f64;
        for &(ix, iy) in &self.active_coords {
            let corners = [
                self.node_at(ix, iy),
                self.node_at(ix + 1, iy),
                self.node_at(ix + 1, iy + 1),
                self.node_at(ix, iy + 1),
            ];
            let mut sm = 0.0;
            let mut cnt = 0.0;
            for n_opt in corners {
                if let Some(n) = n_opt
                    && 2 * n + 1 < phi.len()
                {
                    sm += phi[2 * n].hypot(phi[2 * n + 1]);
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 {
                let v = sm / cnt;
                out[ix * self.ny + iy] = v;
                peak = peak.max(v);
            }
        }
        if peak > 1e-30 {
            for v in &mut out {
                *v /= peak;
            }
        }
        out
    }
}

#[inline]
fn apply_passive_density(rho_bar: &[f64], passive: &[Option<bool>]) -> Vec<f64> {
    rho_bar
        .iter()
        .zip(passive)
        .map(|(&r, p)| match p {
            Some(true) => 1.0,
            Some(false) => 1e-4,
            None => r,
        })
        .collect()
}

#[inline]
fn mask_passive_grad(grad: &mut [f64], passive: &[Option<bool>]) {
    for (g, p) in grad.iter_mut().zip(passive) {
        if p.is_some() {
            *g = 0.0;
        }
    }
}

#[inline]
fn expand_cells_to_tris(cell_rho: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(2 * cell_rho.len());
    for &r in cell_rho {
        out.push(r);
        out.push(r);
    }
    out
}

#[inline]
fn reduce_tris_to_cells(tri_grad: &[f64]) -> Vec<f64> {
    let nc = tri_grad.len() / 2;
    let mut out = Vec::with_capacity(nc);
    for c in 0..nc {
        out.push(tri_grad[2 * c] + tri_grad[2 * c + 1]);
    }
    out
}

pub(super) fn run_topopt_solid_adv(
    p: &P<'_>,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    progress: Option<&dyn Fn(f64, &str)>,
    log: &mut dyn FnMut(&str),
) -> Result<(), String> {
    let t0 = Instant::now();
    let comp = p.comp.name.as_str();
    let tp = TopoptSolidAdvParams::try_read(p)?;
    let prob_str = tp.problem;
    let cad_asset_raw = tp.cad_asset;
    let cad_asset = cad_asset_raw.trim();
    let nx = tp.nx.clamp(6, 120) as usize;
    let ny = tp.ny.clamp(4, 80) as usize;
    let vol_frac = tp.vol_frac.clamp(0.05, 0.95);
    let r_min_cells = tp.r_min.max(0.5);
    let sigma_allow_mpa = tp.sigma_allow_mpa;
    let max_iter = tp.max_iter.clamp(2, 200) as usize;

    let connected_part = find_connected_part(p.project, p.comp.id, "part", &["fe_solid", "fe_shell"]);
    let part_cad_asset =
        connected_part.and_then(|pt| pt.cad_link.as_ref()).map(|l| l.assembly_id.trim()).filter(|s| !s.is_empty());
    let effective_cad_asset = if !cad_asset.is_empty() { Some(cad_asset) } else { part_cad_asset };

    let is_connected_map = prob_str.contains("Connected Part");
    let is_l_bracket = prob_str.contains("L-Bracket");
    let ny = if is_l_bracket && effective_cad_asset.is_none() { nx.max(ny).clamp(8, 80) } else { ny };
    let is_compliant = prob_str.contains("Compliant");
    let is_nominal_gripper = prob_str.contains("Nominal");
    let is_stress = prob_str.contains("Stress") || is_connected_map;
    let is_am = prob_str.contains("AM Overhang");
    let is_modal = prob_str.contains("Modal");
    let is_thermal = prob_str.contains("Thermal");

    let ext_opt = connected_part.map(|pt| extract_solid_2d_from_map(p.project, p.case, pt, nx, ny));

    let (default_lx, default_ly, default_thickness) = if is_l_bracket {
        (0.16, 0.16, 0.010)
    } else if is_compliant {
        (0.10, 0.05, 0.005)
    } else if is_modal {
        (0.24, 0.08, 0.010)
    } else if is_thermal {
        (0.10, 0.10 * (ny as f64 / nx as f64).clamp(0.4, 1.2), 0.005)
    } else {
        (0.20, 0.10, 0.010)
    };
    let thickness =
        ext_opt.as_ref().map(|e| e.thickness).filter(|&v| v.is_finite() && v > 1e-4).unwrap_or(default_thickness);

    let n_grid = nx * ny;
    let mut bbox = ([0.0, 0.0], [default_lx, default_ly]);
    let mut active_mask = vec![true; n_grid];
    let mut grid_passive: Vec<Option<bool>> = vec![None; n_grid];
    let mut cad_fixed_cells: Vec<(usize, usize)> = Vec::new();
    let mut cad_load_cells: Vec<(usize, usize)> = Vec::new();
    let mut cad_assembly_id: Option<String> = None;

    let ext_has_void_cutout = ext_opt
        .as_ref()
        .is_some_and(|e| e.passive_col_major.len() == n_grid && e.passive_col_major.iter().any(|&v| v == 2));

    if let Some(cad_id) = effective_cad_asset {
        let cad_mask = cad_assembly_to_domain_2d(p.project, cad_id, nx, ny)?;
        bbox = cad_mask.bbox;
        if cad_mask.passive.len() == n_grid {
            for (c, &pv) in cad_mask.passive.iter().enumerate() {
                match pv {
                    Some(false) => active_mask[c] = false,
                    Some(true) => grid_passive[c] = Some(true),
                    None => {}
                }
            }
        }
        cad_fixed_cells = cad_mask.fixed_cells;
        cad_load_cells = cad_mask.load_cells;
        cad_assembly_id = Some(cad_id.to_string());
    } else if let Some(ref ext) = ext_opt
        && (is_connected_map || ((is_l_bracket || is_stress || is_am) && ext_has_void_cutout))
    {
        bbox = ([0.0, 0.0], [ext.lx, ext.ly]);
        if ext.passive_col_major.len() == n_grid {
            for (c, &pv) in ext.passive_col_major.iter().enumerate() {
                match pv {
                    2 => active_mask[c] = false,
                    1 if is_connected_map => grid_passive[c] = Some(true),
                    _ => {}
                }
            }
        }
    } else if is_l_bracket {
        // True L-shaped continuum domain: omit the upper-right quadrant triangles completely
        // so the re-entrant corner at (0.4 L, 0.4 L) is a sharp physical boundary.
        let cut_x = ((0.40 * nx as f64).round() as usize).clamp(2, nx - 2);
        let cut_y = ((0.40 * ny as f64).round() as usize).clamp(2, ny - 2);
        for ix in 0..nx {
            for iy in 0..ny {
                if ix >= cut_x && iy >= cut_y {
                    active_mask[ix * ny + iy] = false;
                }
            }
        }
    }

    let lx = (bbox.1[0] - bbox.0[0]).max(1e-6);
    let ly = (bbox.1[1] - bbox.0[1]).max(1e-6);
    let dx = lx / nx as f64;
    let dy = ly / ny as f64;

    let l_cut_x = ((0.40 * nx as f64).round() as usize).clamp(2, nx - 2);
    let l_cut_y = ((0.40 * ny as f64).round() as usize).clamp(2, ny - 2);
    let l_pin_x = bbox.0[0] + 0.90 * lx;
    let l_pin_y = bbox.0[1] + 0.5 * (l_cut_y as f64 * dy);
    let l_pin_r_boss = (0.075 * lx).max(1.5 * dx.max(dy));
    let l_pin_r_hole = 0.45 * l_pin_r_boss;

    if is_l_bracket && cad_assembly_id.is_none() {
        // Top bolted mounting flange (1 row) + solid circular pin boss around right tip load.
        for ix in 0..l_cut_x {
            grid_passive[ix * ny + (ny - 1)] = Some(true);
        }
        for ix in 0..nx {
            let xc = bbox.0[0] + (ix as f64 + 0.5) * dx;
            for iy in 0..ny {
                let c = ix * ny + iy;
                if !active_mask[c] {
                    continue;
                }
                let yc = bbox.0[1] + (iy as f64 + 0.5) * dy;
                if (xc - l_pin_x).hypot(yc - l_pin_y) <= l_pin_r_boss {
                    grid_passive[c] = Some(true);
                }
            }
        }
    }

    // Compliant gripper passive workpiece jaw cutout + solid actuator lug + solid jaw tip pad.
    let jaw_ix0 = ((0.80 * nx as f64).round() as usize).min(nx.saturating_sub(2)).max(2);
    let jaw_iy = ((0.20 * ny as f64).round() as usize).clamp(2, ny.saturating_sub(2).max(2));
    if is_compliant && cad_assembly_id.is_none() {
        for ix in 0..nx {
            for iy in 0..ny {
                let c = ix * ny + iy;
                if ix >= jaw_ix0 && iy < jaw_iy {
                    grid_passive[c] = Some(false);
                } else if (ix >= jaw_ix0 && iy == jaw_iy) || (ix <= 1 && iy == 0) {
                    grid_passive[c] = Some(true);
                }
            }
        }
    }

    let mm = MaskedTriMesh::build(nx, ny, bbox, Some(&active_mask))?;
    let n_active = mm.n_active();
    let passive_active: Vec<Option<bool>> =
        mm.active_coords.iter().map(|&(ix, iy)| grid_passive[ix * ny + iy]).collect();
    let r_min_m = r_min_cells * dx.max(dy);
    let cone = ConeFilter::new(&mm.centroids, &mm.cell_vols, r_min_m)?;

    let solver_opts = SolidSolverOptions::default();
    let mut cache = SolidSolverCache::default();

    let x0: Vec<f64> = passive_active
        .iter()
        .map(|p| match p {
            Some(true) => 1.0,
            Some(false) => 0.0,
            None => vol_frac,
        })
        .collect();
    let mut rho_phys_active = apply_passive_density(&x0, &passive_active);
    let obj_hist: Vec<f64>;
    let mut secondary_fields: Vec<(String, String, String, Vec<f64>)> = Vec::new();
    let mut constraints_final = Vec::new();
    let mut extra_metrics: BTreeMap<String, f64> = BTreeMap::new();
    let obj_label: &str;
    let obj_unit: &str;

    let region_name = if is_thermal {
        "copper_spreader"
    } else if is_compliant {
        "compliant_flexure"
    } else {
        "structural_steel"
    };

    // Lightweight per-iteration morph capture (downsampled to 10 crisp frames at completion).
    type RawMorph = (usize, f64, Vec<f64>, Option<(String, Vec<f64>)>, BTreeMap<String, f64>);
    let mut raw_morphs: Vec<RawMorph> = Vec::with_capacity(max_iter + 1);
    let mut annotations: Vec<TopOptAnnotation2D> = Vec::new();

    // Helper to collect fixed DOFs and nodal loads for structural bracket / L-bracket / CAD / map modes.
    let build_struct_bcs = |ws: &SolidFemWorkspace, f_x_n: f64, f_y_n: f64| -> (Vec<(usize, f64)>, Vec<f64>) {
        let mut fixed = Vec::new();
        let mut loads = vec![0.0; ws.ndof()];

        if is_connected_map && let Some(ref ext) = ext_opt {
            let mut fixed_dofs = std::collections::BTreeSet::new();
            for sup in &ext.supports {
                for &(ix, iy) in &sup.nodes {
                    if let Some(n) = mm.node_at(ix, iy) {
                        if sup.cx {
                            fixed_dofs.insert(2 * n);
                        }
                        if sup.cy {
                            fixed_dofs.insert(2 * n + 1);
                        }
                    }
                }
            }
            for d in fixed_dofs {
                fixed.push((d, 0.0));
            }
            for frc in &ext.forces {
                let valid_nodes: Vec<usize> = frc.nodes.iter().filter_map(|&(ix, iy)| mm.node_at(ix, iy)).collect();
                if !valid_nodes.is_empty() {
                    let nf = valid_nodes.len() as f64;
                    for n in valid_nodes {
                        loads[2 * n] += frc.fx / nf;
                        loads[2 * n + 1] += frc.fy / nf;
                    }
                }
            }
        }

        if fixed.is_empty() && !cad_fixed_cells.is_empty() {
            let mut fixed_nodes = std::collections::BTreeSet::new();
            for &(ix, iy) in &cad_fixed_cells {
                for (gx, gy) in [(ix, iy), (ix + 1, iy), (ix + 1, iy + 1), (ix, iy + 1)] {
                    if let Some(n) = mm.node_at(gx, gy) {
                        fixed_nodes.insert(n);
                    }
                }
            }
            for n in fixed_nodes {
                fixed.push((2 * n, 0.0));
                fixed.push((2 * n + 1, 0.0));
            }
        }
        if fixed.is_empty() {
            if is_l_bracket {
                for gx in 0..=l_cut_x {
                    if let Some(n) = mm.node_at(gx, ny) {
                        fixed.push((2 * n, 0.0));
                        fixed.push((2 * n + 1, 0.0));
                    }
                }
            } else {
                for gy in 0..=ny {
                    if let Some(n) = mm.node_at(0, gy) {
                        fixed.push((2 * n, 0.0));
                        fixed.push((2 * n + 1, 0.0));
                    }
                }
            }
        }
        if fixed.is_empty() {
            // General fallback for arbitrary CAD masks: clamp leftmost active column of nodes.
            if let Some(min_x) = mm.active_coords.iter().map(|&(ix, _)| ix).min() {
                for gy in 0..=ny {
                    if let Some(n) = mm.node_at(min_x, gy) {
                        fixed.push((2 * n, 0.0));
                        fixed.push((2 * n + 1, 0.0));
                    }
                }
            }
        }

        let has_map_loads = loads.iter().any(|&v| v.abs() > 0.0);
        if !has_map_loads {
            let mut load_nodes: Vec<usize> = Vec::new();
            if !cad_load_cells.is_empty() {
                let mut lset = std::collections::BTreeSet::new();
                for &(ix, iy) in &cad_load_cells {
                    for (gx, gy) in [(ix, iy), (ix + 1, iy), (ix + 1, iy + 1), (ix, iy + 1)] {
                        if let Some(n) = mm.node_at(gx, gy) {
                            lset.insert(n);
                        }
                    }
                }
                load_nodes.extend(lset);
            } else if is_l_bracket {
                for (nid_i, pt) in mm.mesh.nodes.iter().enumerate() {
                    if (pt[0] - l_pin_x).hypot(pt[1] - l_pin_y) <= 0.65 * l_pin_r_boss {
                        load_nodes.push(nid_i);
                    }
                }
                if load_nodes.is_empty()
                    && let Some((best_n, _)) = mm.mesh.nodes.iter().enumerate().min_by(|(_, a), (_, b)| {
                        (a[0] - l_pin_x).hypot(a[1] - l_pin_y).total_cmp(&(b[0] - l_pin_x).hypot(b[1] - l_pin_y))
                    })
                {
                    load_nodes.push(best_n);
                }
            } else {
                let mid_y = ny / 2;
                let mut ys = vec![mid_y.saturating_sub(1), mid_y, (mid_y + 1).min(ny)];
                ys.sort_unstable();
                ys.dedup();
                for gy in ys {
                    if let Some(n) = mm.node_at(nx, gy) {
                        load_nodes.push(n);
                    }
                }
            }
            if load_nodes.is_empty()
                && let Some(max_x) = mm.active_coords.iter().map(|&(ix, _)| ix).max()
            {
                for gy in 0..=ny {
                    if let Some(n) = mm.node_at(max_x + 1, gy) {
                        load_nodes.push(n);
                    }
                }
            }
            if !load_nodes.is_empty() {
                let nf = load_nodes.len() as f64;
                for n in load_nodes {
                    loads[2 * n] += f_x_n / nf;
                    loads[2 * n + 1] += f_y_n / nf;
                }
            }
        }
        (fixed, loads)
    };

    let ext_wired_force_xy: Option<(f64, f64)> = ext_opt.as_ref().and_then(|e| {
        if e.forces.is_empty() {
            return None;
        }
        let mut sx = 0.0;
        let mut sy = 0.0;
        for f in &e.forces {
            if f.fx.is_finite() {
                sx += f.fx;
            }
            if f.fy.is_finite() {
                sy += f.fy;
            }
        }
        (sx.hypot(sy) > 1e-12).then_some((sx, sy))
    });
    let fmt_force_label = |fx: f64, fy: f64| -> String {
        let mag = fx.hypot(fy);
        if mag >= 1e3 { format!("F = {:.1} kN", mag * 1e-3) } else { format!("F = {:.1} N", mag) }
    };
    let force_arrow_dir = |fx: f64, fy: f64, scale: f64| -> [f64; 2] {
        let mag = fx.hypot(fy);
        if mag > 1e-12 { [scale * fx / mag, scale * fy / mag] } else { [0.0, -scale] }
    };

    if is_stress {
        obj_label = "compliance";
        obj_unit = "J";
        let e0 = ext_opt.as_ref().map(|e| e.e0).filter(|&v| v.is_finite() && v > 0.0).unwrap_or(200.0e9);
        let nu = ext_opt.as_ref().map(|e| e.nu).filter(|&v| v.is_finite() && v > 0.0 && v < 0.499).unwrap_or(0.30);
        let ws = SolidFemWorkspace::new_elastic_only(&mm.mesh, nu, PlaneKind::Stress, thickness)?;
        let interp = StiffnessInterpolation::Simp { p: 3.0, e0, e_min: 1e-9 * e0 };
        let (f_x, f_y) = ext_wired_force_xy.unwrap_or((0.0, if is_l_bracket { -3000.0 } else { -4000.0 }));
        let (fixed, loads) = build_struct_bcs(&ws, f_x, f_y);

        if let Some(ref ext) = ext_opt {
            log(&format!(
                "{comp}: connected part '{}' (E = {:.1} GPa, nu = {:.3}, t = {:.1} mm, F = [{:.1}, {:.1}] N, {} support(s), {} force(s))",
                ext.part_name,
                e0 * 1e-9,
                nu,
                thickness * 1e3,
                f_x,
                f_y,
                ext.supports.len(),
                ext.forces.len(),
            ));
        }

        if is_connected_map
            && let Some(ref ext) = ext_opt
            && (!ext.supports.is_empty() || !ext.forces.is_empty())
        {
            for sup in &ext.supports {
                annotations.push(TopOptAnnotation2D::FixedEdge {
                    a: [sup.bbox_xy[0] - ext.bounds_lo[0], sup.bbox_xy[1] - ext.bounds_lo[1]],
                    b: [sup.bbox_xy[2] - ext.bounds_lo[0], sup.bbox_xy[3] - ext.bounds_lo[1]],
                    label: sup.name.clone(),
                });
            }
            for frc in &ext.forces {
                annotations.push(TopOptAnnotation2D::ForceArrow {
                    origin: [frc.center_xy[0] - ext.bounds_lo[0], frc.center_xy[1] - ext.bounds_lo[1]],
                    dir: force_arrow_dir(frc.fx, frc.fy, 0.20 * ly),
                    label: fmt_force_label(frc.fx, frc.fy),
                });
            }
        } else if is_l_bracket {
            annotations.push(TopOptAnnotation2D::FixedEdge {
                a: [bbox.0[0], bbox.1[1]],
                b: [bbox.0[0] + l_cut_x as f64 * dx, bbox.1[1]],
                label: "Top Mounting Flange".into(),
            });
            annotations.push(TopOptAnnotation2D::PinHole {
                center: [l_pin_x, l_pin_y],
                radius: l_pin_r_hole,
                keep_in_radius: Some(l_pin_r_boss),
                label: "Loaded Pin Boss".into(),
            });
            annotations.push(TopOptAnnotation2D::ForceArrow {
                origin: [l_pin_x, l_pin_y],
                dir: force_arrow_dir(f_x, f_y, 0.20 * ly),
                label: fmt_force_label(f_x, f_y),
            });
        } else {
            annotations.push(TopOptAnnotation2D::FixedEdge {
                a: [bbox.0[0], bbox.0[1]],
                b: [bbox.0[0], bbox.1[1]],
                label: "Fixed Support".into(),
            });
            annotations.push(TopOptAnnotation2D::ForceArrow {
                origin: [bbox.1[0], 0.5 * (bbox.0[1] + bbox.1[1])],
                dir: force_arrow_dir(f_x, f_y, 0.22 * ly),
                label: fmt_force_label(f_x, f_y),
            });
        }

        let sigma_allow_pa = sigma_allow_mpa * 1e6;
        let agg = StressAggregation::Ks { rho_ks: 10.0, sigma_ref: sigma_allow_pa };
        let mut cfg = DensityMmaConfig::direct(max_iter, 2, 0.15);
        cfg.beta_schedule = Some(sharp_beta_schedule(max_iter));
        cfg.reset_on_beta_jump = true;
        cfg.progress_label = Some(if is_l_bracket {
            "L-Bracket qp-KS stress MMA iteration".into()
        } else {
            "Stress-constrained MMA iteration".into()
        });
        let filter = DensityFilter::Cone(cone);

        let mut c_scale = 1.0_f64;
        let mut last_stress_mpa = 0.0_f64;
        let mut last_ks_mpa = 0.0_f64;
        let mut last_vm_active = vec![0.0; n_active];
        let dg0_dcell: Vec<f64> =
            passive_active.iter().map(|p| if p.is_some() { 0.0 } else { 1.0 / (n_active as f64 * vol_frac) }).collect();

        let out = run_density_mma(
            &cfg,
            &filter,
            &x0,
            Some(cancel),
            progress,
            |_| false,
            |_| true,
            |it, rho_bar, _| {
                let rho_eff = apply_passive_density(rho_bar, &passive_active);
                let rho_tri = expand_cells_to_tris(&rho_eff);
                let comb = eval_compliance_and_ks_stress_unstructured(
                    &ws,
                    &rho_tri,
                    interp,
                    0.5,
                    agg,
                    &fixed,
                    None,
                    &loads,
                    true,
                    &solver_opts,
                    &mut cache,
                )?;
                if it == 0 {
                    c_scale = comb.compliance.abs().max(1e-12);
                }
                last_stress_mpa = comb.max_stress_pa * 1e-6;
                last_ks_mpa = comb.aggregated_stress_pa * 1e-6;
                for c in 0..n_active {
                    last_vm_active[c] = comb.elem_von_mises_pa[2 * c].max(comb.elem_von_mises_pa[2 * c + 1]) * 1e-6;
                }
                let vf_cur = rho_eff.iter().sum::<f64>() / n_active as f64;
                if raw_morphs.last().is_none_or(|(id, _, _, _, _)| *id != it) {
                    let vm_grid = mm.scatter_active_to_grid(&last_vm_active, 0.0);
                    raw_morphs.push((
                        it,
                        comb.compliance,
                        mm.scatter_active_to_grid(&rho_eff, 0.0),
                        Some(("von_mises_mpa".into(), vm_grid)),
                        BTreeMap::from([
                            ("max_von_mises_mpa".into(), last_stress_mpa),
                            ("ks_von_mises_mpa".into(), last_ks_mpa),
                            ("volume_fraction".into(), vf_cur),
                        ]),
                    ));
                }

                let f0 = comb.compliance / c_scale;
                let mut df0_dcell: Vec<f64> =
                    reduce_tris_to_cells(&comb.d_compliance_d_rho).into_iter().map(|v| v / c_scale).collect();
                mask_passive_grad(&mut df0_dcell, &passive_active);
                let g0 = vf_cur / vol_frac - 1.0;
                let g1 = comb.aggregated_stress_pa / sigma_allow_pa - 1.0;
                let mut dg1_dcell: Vec<f64> =
                    reduce_tris_to_cells(&comb.d_stress_d_rho).into_iter().map(|v| v / sigma_allow_pa).collect();
                mask_passive_grad(&mut dg1_dcell, &passive_active);

                Ok(DensityMmaEval {
                    mma_obj: f0,
                    record_obj: comb.compliance,
                    grad_rho_bar: df0_dcell,
                    constraints: vec![g0, g1],
                    constraint_grads_rho_bar: vec![dg0_dcell.clone(), dg1_dcell],
                })
            },
        )?;
        rho_phys_active = apply_passive_density(&out.rho_bar, &passive_active);
        obj_hist = out.history;

        let vf_end = rho_phys_active.iter().sum::<f64>() / n_active as f64;
        constraints_final.push(ConstraintMargin::le("volume_fraction", vf_end, vol_frac, "-"));
        constraints_final.push(ConstraintMargin::le("ks_von_mises_mpa", last_ks_mpa, sigma_allow_mpa, "MPa"));
        extra_metrics.insert("max_von_mises_mpa".into(), last_stress_mpa);
        extra_metrics.insert("ks_von_mises_mpa".into(), last_ks_mpa);
        extra_metrics.insert("volume_fraction".into(), vf_end);
        let vm_grid = mm.scatter_active_to_grid(&last_vm_active, 0.0);
        secondary_fields.push((
            "2D von Mises stress".into(),
            "MPa".into(),
            "von_mises_mpa".into(),
            col_to_row_major(nx, ny, &vm_grid),
        ));
    } else if is_am {
        obj_label = "compliance";
        obj_unit = "J";
        let e0 = ext_opt.as_ref().map(|e| e.e0).filter(|&v| v.is_finite() && v > 0.0).unwrap_or(200.0e9);
        let nu = ext_opt.as_ref().map(|e| e.nu).filter(|&v| v.is_finite() && v > 0.0 && v < 0.499).unwrap_or(0.30);
        let ws = SolidFemWorkspace::new_elastic_only(&mm.mesh, nu, PlaneKind::Stress, thickness)?;
        let interp = StiffnessInterpolation::Simp { p: 3.0, e0, e_min: 1e-9 * e0 };
        let am_filter = LangelaarAmFilter::new_2d(nx, ny, BuildDirection::PosY)?;
        let (f_x, f_y) = ext_wired_force_xy.unwrap_or((0.0, if is_l_bracket { -3000.0 } else { -2000.0 }));
        let (fixed, loads) = build_struct_bcs(&ws, f_x, f_y);

        if let Some(ref ext) = ext_opt {
            log(&format!(
                "{comp}: connected part '{}' (E = {:.1} GPa, nu = {:.3}, t = {:.1} mm, F = [{:.1}, {:.1}] N)",
                ext.part_name,
                e0 * 1e-9,
                nu,
                thickness * 1e3,
                f_x,
                f_y,
            ));
        }

        if is_l_bracket {
            annotations.push(TopOptAnnotation2D::FixedEdge {
                a: [bbox.0[0], bbox.1[1]],
                b: [bbox.0[0] + l_cut_x as f64 * dx, bbox.1[1]],
                label: "Top Mounting Flange".into(),
            });
            annotations.push(TopOptAnnotation2D::PinHole {
                center: [l_pin_x, l_pin_y],
                radius: l_pin_r_hole,
                keep_in_radius: Some(l_pin_r_boss),
                label: "Loaded Pin Boss".into(),
            });
            annotations.push(TopOptAnnotation2D::ForceArrow {
                origin: [l_pin_x, l_pin_y],
                dir: force_arrow_dir(f_x, f_y, 0.20 * ly),
                label: fmt_force_label(f_x, f_y),
            });
        } else {
            annotations.push(TopOptAnnotation2D::FixedEdge {
                a: [bbox.0[0], bbox.0[1]],
                b: [bbox.0[0], bbox.1[1]],
                label: "Fixed Support".into(),
            });
            annotations.push(TopOptAnnotation2D::ForceArrow {
                origin: [bbox.1[0], 0.5 * (bbox.0[1] + bbox.1[1])],
                dir: force_arrow_dir(f_x, f_y, 0.22 * ly),
                label: fmt_force_label(f_x, f_y),
            });
        }
        annotations.push(TopOptAnnotation2D::FixedEdge {
            a: [bbox.0[0], bbox.0[1]],
            b: [bbox.1[0], bbox.0[1]],
            label: "AM Build Plate (+Y, 45 deg)".into(),
        });

        let beta_sched = sharp_beta_schedule(max_iter);
        let mut c_scale = 1.0_f64;
        let mut last_am_diff = 0.0_f64;
        let mut last_disp_mag_col = vec![0.0_f64; n_grid];
        let dg0_dxi_active: Vec<f64> =
            passive_active.iter().map(|p| if p.is_some() { 0.0 } else { 1.0 / (n_active as f64 * vol_frac) }).collect();

        let (_, hist, _) = run_custom_mma_loop(
            &x0,
            max_iter,
            1,
            0.18,
            11,
            1e-3,
            1e-3,
            Some(cancel),
            progress,
            Some(if is_l_bracket {
                "L-Bracket Langelaar AM overhang MMA iteration"
            } else {
                "Langelaar AM overhang MMA iteration"
            }),
            |it, x_cur| {
                let x_tilde = cone.forward(x_cur);
                let beta = beta_sched.beta_at(it);
                let proj = HeavisideProjection::new(beta, 0.5)?;
                let x_proj = proj.forward(&x_tilde);
                let x_proj_grid = mm.scatter_active_to_grid(&x_proj, 0.0);
                let (xi_grid, am_state) = am_filter.forward_with_state(&x_proj_grid);
                let xi_raw = mm.gather_grid_to_active(&xi_grid);
                rho_phys_active = apply_passive_density(&xi_raw, &passive_active);
                let rho_tri = expand_cells_to_tris(&rho_phys_active);

                let (comp_res, dc_dtri) = eval_compliance_density(
                    &ws,
                    &rho_tri,
                    interp,
                    &fixed,
                    None,
                    &[LoadCase { forces: &loads, weight: 1.0 }],
                    &solver_opts,
                    &mut cache,
                )?;
                if it == 0 {
                    c_scale = comp_res.compliance.abs().max(1e-12);
                }
                if let Some(u0) = comp_res.displacements.first() {
                    let (_, _, mag_col) = mm.cell_disp_fields_mm(u0);
                    last_disp_mag_col = mag_col;
                }
                last_am_diff =
                    x_proj.iter().zip(&rho_phys_active).map(|(a, b)| (a - b).abs()).sum::<f64>() / n_active as f64;
                let vf_cur = rho_phys_active.iter().sum::<f64>() / n_active as f64;
                if raw_morphs.last().is_none_or(|(id, _, _, _, _)| *id != it) {
                    raw_morphs.push((
                        it,
                        comp_res.compliance,
                        mm.scatter_active_to_grid(&rho_phys_active, 0.0),
                        Some(("disp_mag_mm".into(), last_disp_mag_col.clone())),
                        BTreeMap::from([
                            ("volume_fraction".into(), vf_cur),
                            ("am_filter_mean_shift".into(), last_am_diff),
                        ]),
                    ));
                }

                let f0 = comp_res.compliance / c_scale;
                let mut df0_dxi_act: Vec<f64> =
                    reduce_tris_to_cells(&dc_dtri).into_iter().map(|v| v / c_scale).collect();
                mask_passive_grad(&mut df0_dxi_act, &passive_active);
                let df0_dxi_grid = mm.scatter_active_to_grid(&df0_dxi_act, 0.0);
                let df0_dproj_act = mm.gather_grid_to_active(&am_filter.backward_with_state(&am_state, &df0_dxi_grid));
                let df0_dx = cone.backward(&proj.backward(&x_tilde, &df0_dproj_act));

                let g0 = vf_cur / vol_frac - 1.0;
                let dg0_dxi_grid = mm.scatter_active_to_grid(&dg0_dxi_active, 0.0);
                let dg0_dproj_act = mm.gather_grid_to_active(&am_filter.backward_with_state(&am_state, &dg0_dxi_grid));
                let dg0_dx = cone.backward(&proj.backward(&x_tilde, &dg0_dproj_act));

                Ok(CustomMmaStep {
                    mma_obj: f0,
                    record_obj: comp_res.compliance,
                    grad_x: df0_dx,
                    constraints: vec![g0],
                    constraint_grads_x: vec![dg0_dx],
                })
            },
        )?;
        obj_hist = hist;
        let vf_end = rho_phys_active.iter().sum::<f64>() / n_active as f64;
        constraints_final.push(ConstraintMargin::le("printed_volume_fraction", vf_end, vol_frac, "-"));
        extra_metrics.insert("volume_fraction".into(), vf_end);
        extra_metrics.insert("am_filter_mean_shift".into(), last_am_diff);
        secondary_fields.push((
            "2D displacement magnitude".into(),
            "mm".into(),
            "disp_mag_mm".into(),
            col_to_row_major(nx, ny, &last_disp_mag_col),
        ));
    } else if is_compliant {
        obj_label = "output_displacement";
        obj_unit = "m";
        let e0 = ext_opt.as_ref().map(|e| e.e0).filter(|&v| v.is_finite() && v > 0.0).unwrap_or(3.0e9);
        let nu = ext_opt.as_ref().map(|e| e.nu).filter(|&v| v.is_finite() && v > 0.0 && v < 0.499).unwrap_or(0.30);
        let ws = SolidFemWorkspace::new_elastic_only(&mm.mesh, nu, PlaneKind::Stress, thickness)?;
        let interp = StiffnessInterpolation::Simp { p: 3.0, e0, e_min: 1e-9 * e0 };
        let mut fixed = Vec::new();
        // Bottom symmetry plane along the connected spine (y = 0, x <= jaw_x0): u_y = 0.
        // The workpiece jaw slot (x > jaw_x0) is open air so upper/lower jaws clamp freely.
        for gx in 0..=jaw_ix0 {
            if let Some(n) = mm.node_at(gx, 0) {
                fixed.push((2 * n + 1, 0.0));
            }
        }
        // Top-left support corner clamped.
        for gy in ny.saturating_sub(1)..=ny {
            if let Some(n) = mm.node_at(0, gy) {
                fixed.push((2 * n, 0.0));
                fixed.push((2 * n + 1, 0.0));
            }
        }
        let n_in = mm.node_at(0, 0).ok_or_else(|| "compliant gripper missing actuator node (0, 0)".to_string())?;
        let n_out = mm.node_at(nx, jaw_iy).ok_or_else(|| "compliant gripper missing jaw tip node".to_string())?;
        let dof_in = 2 * n_in;
        let dof_out = 2 * n_out + 1; // vertical jaw closing (u_y < 0 pinches workpiece at y = 0)

        let f_in_val = ext_opt
            .as_ref()
            .and_then(|e| {
                let pick = e
                    .forces
                    .iter()
                    .find(|f| {
                        let tag = format!("{} {}", f.name, f.part_iface).to_ascii_lowercase();
                        tag.contains("actuator") || tag.contains("input") || tag.contains("_in") || tag.contains("in_")
                    })
                    .or_else(|| e.forces.first());
                pick.and_then(|f| {
                    let v = if f.fx.abs() > 1e-12 { f.fx } else { f.fx.hypot(f.fy) };
                    (v.is_finite() && v.abs() > 1e-12).then_some(v)
                })
            })
            .unwrap_or(1.0);

        let (k_in, k_out) = if let Some(ref ext) = ext_opt
            && !ext.springs.is_empty()
        {
            let mut in_idx: Option<usize> = None;
            let mut out_idx: Option<usize> = None;
            for (idx, sp) in ext.springs.iter().enumerate() {
                let tag = format!("{} {}", sp.name, sp.part_iface).to_ascii_lowercase();
                let iface_l = sp.part_iface.to_ascii_lowercase();
                if in_idx.is_none()
                    && (tag.contains("actuator")
                        || tag.contains("input")
                        || tag.contains("_in")
                        || tag.contains("in_")
                        || iface_l == "in")
                {
                    in_idx = Some(idx);
                } else if out_idx.is_none()
                    && (tag.contains("jaw")
                        || tag.contains("workpiece")
                        || tag.contains("output")
                        || tag.contains("out"))
                {
                    out_idx = Some(idx);
                }
            }
            if in_idx.is_none() {
                in_idx = (0..ext.springs.len()).find(|&idx| Some(idx) != out_idx);
            }
            if out_idx.is_none() {
                out_idx = (0..ext.springs.len()).find(|&idx| Some(idx) != in_idx);
            }
            let ki =
                in_idx.map(|i| ext.springs[i].k).filter(|&k| k.is_finite() && k > 0.0).unwrap_or(0.1 * e0 * thickness);
            let ko = out_idx
                .map(|i| ext.springs[i].k)
                .filter(|&k| k.is_finite() && k > 0.0)
                .unwrap_or(0.02 * e0 * thickness);
            (ki, ko)
        } else {
            (0.1 * e0 * thickness, 0.02 * e0 * thickness)
        };

        if let Some(ref ext) = ext_opt {
            log(&format!(
                "{comp}: connected part '{}' (E = {:.2} GPa, nu = {:.3}, t = {:.1} mm, F_in = {:.2} N, k_in = {:.3e} N/m, k_out = {:.3e} N/m)",
                ext.part_name,
                e0 * 1e-9,
                nu,
                thickness * 1e3,
                f_in_val,
                k_in,
                k_out,
            ));
        }

        let mut f_in = vec![0.0; ws.ndof()];
        f_in[dof_in] = f_in_val;
        let mut l_out = vec![0.0; ws.ndof()];
        l_out[dof_out] = 1.0;
        let springs = [PortSpring { dof: dof_in, stiffness: k_in }, PortSpring { dof: dof_out, stiffness: k_out }];

        let jaw_x0_m = bbox.0[0] + jaw_ix0 as f64 * dx;
        let jaw_y_m = bbox.0[1] + jaw_iy as f64 * dy;
        annotations.push(TopOptAnnotation2D::SymmetryAxis {
            a: [bbox.0[0], 0.0],
            b: [bbox.1[0], 0.0],
            label: "Symmetry Axis (y = 0)".into(),
        });
        annotations.push(TopOptAnnotation2D::FixedEdge {
            a: [bbox.0[0], ly - dy],
            b: [bbox.0[0], ly],
            label: "Clamped Anchor".into(),
        });
        annotations.push(TopOptAnnotation2D::FixedEdge {
            a: [bbox.0[0], -ly],
            b: [bbox.0[0], -(ly - dy)],
            label: String::new(),
        });
        annotations.push(TopOptAnnotation2D::ForceArrow {
            origin: [bbox.0[0], 0.0],
            dir: [0.16 * lx, 0.0],
            label: "Actuator F_in".into(),
        });
        annotations.push(TopOptAnnotation2D::ForceArrow {
            origin: [bbox.1[0], jaw_y_m],
            dir: [0.0, -0.22 * ly],
            label: "Jaw Clamp".into(),
        });
        annotations.push(TopOptAnnotation2D::ForceArrow {
            origin: [bbox.1[0], -jaw_y_m],
            dir: [0.0, 0.22 * ly],
            label: String::new(),
        });
        annotations.push(TopOptAnnotation2D::PortZone {
            min: [jaw_x0_m, -jaw_y_m],
            max: [bbox.1[0], jaw_y_m],
            label: "Workpiece Slot".into(),
            color: [245, 158, 11, 90],
        });

        let beta_sched = sharp_beta_schedule(max_iter);
        let triplet = RobustTriplet::new(0.62, 0.50, 0.38)?;

        let mut u_scale = 1.0_f64;
        let mut last_u_out = 0.0_f64;
        let mut last_vf_dil = vol_frac;
        let mut last_u_vec = vec![0.0_f64; ws.ndof()];
        let mut cache_e = cache;
        let mut cache_i = SolidSolverCache::default();
        let mut cache_d = SolidSolverCache::default();
        let zeros = vec![0.0; n_active];
        let dg0_d: Vec<f64> =
            passive_active.iter().map(|p| if p.is_some() { 0.0 } else { 1.0 / (n_active as f64 * vol_frac) }).collect();

        let eval_field = |rho_c: &[f64], cache: &mut SolidSolverCache| -> Result<(f64, Vec<f64>, Vec<f64>), String> {
            let rho_eff = apply_passive_density(rho_c, &passive_active);
            let rho_tri = expand_cells_to_tris(&rho_eff);
            let mut moduli = Vec::with_capacity(rho_tri.len());
            let mut dmod = Vec::with_capacity(rho_tri.len());
            for &r in &rho_tri {
                let (e, de) = interp.eval(r);
                moduli.push(e);
                dmod.push(de);
            }
            let r = eval_compliant_mechanism_unstructured(
                &ws,
                &moduli,
                &fixed,
                None,
                &f_in,
                &l_out,
                &springs,
                &solver_opts,
                cache,
            )?;
            let du_dtri: Vec<f64> = r.d_u_out_d_e.iter().zip(&dmod).map(|(a, b)| a * b).collect();
            let mut g_cell = reduce_tris_to_cells(&du_dtri);
            mask_passive_grad(&mut g_cell, &passive_active);
            Ok((r.u_out, g_cell, r.displacements))
        };

        let (_, hist, _) = run_custom_mma_loop(
            &x0,
            max_iter,
            1,
            0.15,
            11,
            1e-3,
            1e-3,
            Some(cancel),
            progress,
            Some(if is_nominal_gripper {
                "Compliant gripper (nominal 1-field) MMA iteration"
            } else {
                "Compliant micro-gripper (robust 3-field) MMA iteration"
            }),
            |it, x_cur| {
                let x_tilde = cone.forward(x_cur);
                let beta = beta_sched.beta_at(it);

                if is_nominal_gripper {
                    let proj = HeavisideProjection::new(beta, 0.5)?;
                    let rho_nom = proj.forward(&x_tilde);
                    let (u_nom, g_nom, u_vec) = eval_field(&rho_nom, &mut cache_i)?;
                    if it == 0 {
                        u_scale = u_nom.abs().max(1e-9);
                    }
                    rho_phys_active = apply_passive_density(&rho_nom, &passive_active);
                    last_u_out = u_nom;
                    last_vf_dil = rho_phys_active.iter().sum::<f64>() / n_active as f64;
                    last_u_vec = u_vec;

                    if raw_morphs.last().is_none_or(|(id, _, _, _, _)| *id != it) {
                        let (_, _, mag_half) = mm.cell_disp_fields_mm(&last_u_vec);
                        raw_morphs.push((
                            it,
                            u_nom,
                            mm.scatter_active_to_grid(&rho_phys_active, 0.0),
                            Some(("disp_mag_mm".into(), mag_half)),
                            BTreeMap::from([
                                ("output_displacement_m".into(), last_u_out),
                                ("volume_fraction".into(), last_vf_dil),
                            ]),
                        ));
                    }

                    let df_nom: Vec<f64> = g_nom.into_iter().map(|v| v / u_scale).collect();
                    let df0_dx = cone.backward(&proj.backward(&x_tilde, &df_nom));
                    let g0 = last_vf_dil / vol_frac - 1.0;
                    let dg0_dx = cone.backward(&proj.backward(&x_tilde, &dg0_d));

                    Ok(CustomMmaStep {
                        mma_obj: u_nom / u_scale,
                        record_obj: u_nom,
                        grad_x: df0_dx,
                        constraints: vec![g0],
                        constraint_grads_x: vec![dg0_dx],
                    })
                } else {
                    let (rho_e, rho_i, rho_d) = triplet.forward(beta, &x_tilde);
                    let ((res_e, res_i), res_d) = if rayon::current_thread_index().is_none() {
                        rayon::join(
                            || rayon::join(|| eval_field(&rho_e, &mut cache_e), || eval_field(&rho_i, &mut cache_i)),
                            || eval_field(&rho_d, &mut cache_d),
                        )
                    } else {
                        (
                            (eval_field(&rho_e, &mut cache_e), eval_field(&rho_i, &mut cache_i)),
                            eval_field(&rho_d, &mut cache_d),
                        )
                    };
                    let (u_e, g_e, _) = res_e?;
                    let (u_i, g_i, u_vec_i) = res_i?;
                    let (u_d, g_d, _) = res_d?;

                    // Minimize robust average u_out (< 0 means jaw clamps shut onto workpiece).
                    let u_comb = 0.4 * u_e + 0.4 * u_i + 0.2 * u_d;
                    if it == 0 {
                        u_scale = u_i.abs().max(1e-9);
                    }
                    rho_phys_active = apply_passive_density(&rho_i, &passive_active);
                    let rho_d_eff = apply_passive_density(&rho_d, &passive_active);
                    last_u_out = u_i;
                    last_vf_dil = rho_d_eff.iter().sum::<f64>() / n_active as f64;
                    last_u_vec = u_vec_i;
                    if raw_morphs.last().is_none_or(|(id, _, _, _, _)| *id != it) {
                        let (_, _, mag_half) = mm.cell_disp_fields_mm(&last_u_vec);
                        raw_morphs.push((
                            it,
                            u_i,
                            mm.scatter_active_to_grid(&rho_phys_active, 0.0),
                            Some(("disp_mag_mm".into(), mag_half)),
                            BTreeMap::from([
                                ("output_displacement_m".into(), last_u_out),
                                ("dilated_volume_fraction".into(), last_vf_dil),
                            ]),
                        ));
                    }

                    let df_e: Vec<f64> = g_e.into_iter().map(|v| 0.4 * v / u_scale).collect();
                    let df_i: Vec<f64> = g_i.into_iter().map(|v| 0.4 * v / u_scale).collect();
                    let df_d: Vec<f64> = g_d.into_iter().map(|v| 0.2 * v / u_scale).collect();
                    let df0_dx = cone.backward(&triplet.backward(beta, &x_tilde, &df_e, &df_i, &df_d));

                    let g0 = last_vf_dil / vol_frac - 1.0;
                    let dg0_dx = cone.backward(&triplet.backward(beta, &x_tilde, &zeros, &zeros, &dg0_d));

                    Ok(CustomMmaStep {
                        mma_obj: u_comb / u_scale,
                        record_obj: u_i,
                        grad_x: df0_dx,
                        constraints: vec![g0],
                        constraint_grads_x: vec![dg0_dx],
                    })
                }
            },
        )?;
        obj_hist = hist;
        let con_name = if is_nominal_gripper { "volume_fraction" } else { "dilated_volume_fraction" };
        constraints_final.push(ConstraintMargin::le(con_name, last_vf_dil, vol_frac, "-"));
        extra_metrics.insert("output_displacement_m".into(), last_u_out);
        extra_metrics.insert("dilated_volume_fraction".into(), last_vf_dil);
        extra_metrics.insert("volume_fraction".into(), rho_phys_active.iter().sum::<f64>() / n_active as f64);

        let (ux_half, uy_half, mag_half) = mm.cell_disp_fields_mm(&last_u_vec);
        let ux_full = mirror_y_col_major(nx, ny, &ux_half, false);
        let uy_full = mirror_y_col_major(nx, ny, &uy_half, true);
        let mag_full = mirror_y_col_major(nx, ny, &mag_half, false);
        let ny_full = 2 * ny;
        secondary_fields.push((
            "2D displacement magnitude".into(),
            "mm".into(),
            "disp_mag_mm".into(),
            col_to_row_major(nx, ny_full, &mag_full),
        ));
        secondary_fields.push((
            "2D displacement ux".into(),
            "mm".into(),
            "disp_ux_mm".into(),
            col_to_row_major(nx, ny_full, &ux_full),
        ));
        secondary_fields.push((
            "2D displacement uy".into(),
            "mm".into(),
            "disp_uy_mm".into(),
            col_to_row_major(nx, ny_full, &uy_full),
        ));
    } else if is_modal {
        obj_label = "fundamental_freq_hz";
        obj_unit = "Hz";
        let e0 = ext_opt.as_ref().map(|e| e.e0).filter(|&v| v.is_finite() && v > 0.0).unwrap_or(70.0e9);
        let nu = ext_opt.as_ref().map(|e| e.nu).filter(|&v| v.is_finite() && v > 0.0 && v < 0.499).unwrap_or(0.33);
        let rho0 = ext_opt.as_ref().map(|e| e.rho).filter(|&v| v.is_finite() && v > 0.0).unwrap_or(2700.0);
        if let Some(ref ext) = ext_opt {
            log(&format!(
                "{comp}: connected part '{}' (E = {:.1} GPa, nu = {:.3}, rho = {:.0} kg/m^3, t = {:.1} mm)",
                ext.part_name,
                e0 * 1e-9,
                nu,
                rho0,
                thickness * 1e3,
            ));
        }
        let ws = SolidFemWorkspace::new(&mm.mesh, nu, PlaneKind::Stress, thickness, 0.0)?;
        let stiff = StiffnessInterpolation::Ramp { q: 8.0, e0, e_min: 1e-6 * e0 };
        let mass = MassInterpolation::Pedersen { p_low: 6.0, threshold: 0.1, rho0, rho_min: 1e-6 * rho0 };
        let (fixed, _) = build_struct_bcs(&ws, 0.0, 0.0);
        let tip_node = mm.node_at(nx, ny / 2).unwrap_or_else(|| mm.mesh.nodes.len().saturating_sub(1));
        let tip_mass = 0.25 * rho0 * lx * ly * thickness;
        let extra_masses = [(tip_node, tip_mass)];

        annotations.push(TopOptAnnotation2D::FixedEdge {
            a: [bbox.0[0], bbox.0[1]],
            b: [bbox.0[0], bbox.1[1]],
            label: "Clamped Root".into(),
        });
        annotations.push(TopOptAnnotation2D::PinHole {
            center: [bbox.1[0], 0.5 * (bbox.0[1] + bbox.1[1])],
            radius: 0.07 * ly,
            keep_in_radius: None,
            label: "Tip Mass".into(),
        });

        let mut cfg = DensityMmaConfig::direct(max_iter, 1, 0.15);
        cfg.beta_schedule = Some(sharp_beta_schedule(max_iter));
        cfg.reset_on_beta_jump = true;
        cfg.progress_label = Some("Modal eigenfrequency MMA iteration".into());
        let filter = DensityFilter::Cone(cone);
        let mut lam_scale = 1.0_f64;
        let mut last_f1 = 0.0_f64;
        let mut last_f2 = 0.0_f64;
        let mut last_mode1_col = vec![0.0_f64; n_grid];
        let dg0_dcell: Vec<f64> =
            passive_active.iter().map(|p| if p.is_some() { 0.0 } else { 1.0 / (n_active as f64 * vol_frac) }).collect();

        let out = run_density_mma(
            &cfg,
            &filter,
            &x0,
            Some(cancel),
            progress,
            |_| false,
            |_| true,
            |it, rho_bar, _| {
                let rho_eff = apply_passive_density(rho_bar, &passive_active);
                let rho_tri = expand_cells_to_tris(&rho_eff);
                let mres = eval_modal_unstructured(
                    &ws,
                    &rho_tri,
                    stiff,
                    mass,
                    true,
                    &extra_masses,
                    &fixed,
                    None,
                    2,
                    8.0,
                    1e-6,
                    200,
                )?;
                if it == 0 {
                    lam_scale = mres.ks_omega2.abs().max(1.0);
                }
                last_f1 = mres.freqs_hz.first().copied().unwrap_or(0.0);
                last_f2 = mres.freqs_hz.get(1).copied().unwrap_or(0.0);
                if let Some(phi1) = mres.mode_shapes.first() {
                    last_mode1_col = mm.cell_mode_mag(phi1);
                }
                let vf_cur = rho_eff.iter().sum::<f64>() / n_active as f64;
                if raw_morphs.last().is_none_or(|(id, _, _, _, _)| *id != it) {
                    raw_morphs.push((
                        it,
                        last_f1,
                        mm.scatter_active_to_grid(&rho_eff, 0.0),
                        Some(("mode1_disp".into(), last_mode1_col.clone())),
                        BTreeMap::from([
                            ("f1_hz".into(), last_f1),
                            ("f2_hz".into(), last_f2),
                            ("volume_fraction".into(), vf_cur),
                        ]),
                    ));
                }

                // Maximize ks_omega2 -> minimize -ks_omega2 / lam_scale
                let f0 = -mres.ks_omega2 / lam_scale;
                let mut df0_dcell: Vec<f64> =
                    reduce_tris_to_cells(&mres.d_ks_omega2_d_rho).into_iter().map(|v| -v / lam_scale).collect();
                mask_passive_grad(&mut df0_dcell, &passive_active);
                let g0 = vf_cur / vol_frac - 1.0;

                Ok(DensityMmaEval {
                    mma_obj: f0,
                    record_obj: last_f1,
                    grad_rho_bar: df0_dcell,
                    constraints: vec![g0],
                    constraint_grads_rho_bar: vec![dg0_dcell.clone()],
                })
            },
        )?;
        rho_phys_active = apply_passive_density(&out.rho_bar, &passive_active);
        obj_hist = out.history;
        let vf_end = rho_phys_active.iter().sum::<f64>() / n_active as f64;
        constraints_final.push(ConstraintMargin::le("volume_fraction", vf_end, vol_frac, "-"));
        extra_metrics.insert("f1_hz".into(), last_f1);
        extra_metrics.insert("f2_hz".into(), last_f2);
        extra_metrics.insert("volume_fraction".into(), vf_end);
        secondary_fields.push((
            "2D mode-1 eigenmode".into(),
            "-".into(),
            "mode1_disp".into(),
            col_to_row_major(nx, ny, &last_mode1_col),
        ));
    } else {
        // Thermal Heat Spreader 2D: solve for temperature rise dT = T - T_sink (Dirichlet dT = 0)
        // so thermal_compliance = q^T (T - T_sink) measures pure conductive thermal resistance
        // without the constant Q * T_sink offset; add +T_sink when reporting absolute temperatures.
        let t_sink_k = ext_opt
            .as_ref()
            .and_then(|e| {
                e.thermal_bcs
                    .iter()
                    .find(|tb| tb.kind == "temperature_bc" && tb.value.is_finite() && tb.value > 0.0)
                    .map(|tb| tb.value)
            })
            .unwrap_or(300.0);
        let k0 = ext_opt.as_ref().map(|e| e.k_solid).filter(|&v| v.is_finite() && v > 0.0).unwrap_or(200.0);
        let k_min = (1e-3 * k0).max(1e-4);
        let q_vol_w_m3 = ext_opt
            .as_ref()
            .and_then(|e| {
                e.thermal_bcs
                    .iter()
                    .find(|tb| tb.kind == "heat_source" && tb.value.is_finite() && tb.value > 0.0)
                    .map(|tb| tb.value)
                    .or_else(|| {
                        e.thermal_bcs
                            .iter()
                            .find(|tb| tb.kind == "heat_flux_bc" && tb.value.is_finite() && tb.value > 0.0)
                            .map(|tb| tb.value / thickness)
                    })
            })
            .unwrap_or(2.0e5);
        if let Some(ref ext) = ext_opt {
            log(&format!(
                "{comp}: connected part '{}' (k = {:.1} W/(m*K), T_sink = {:.1} K, q''' = {:.3e} W/m^3, t = {:.1} mm)",
                ext.part_name,
                k0,
                t_sink_k,
                q_vol_w_m3,
                thickness * 1e3,
            ));
        }
        obj_label = "thermal_compliance";
        obj_unit = "W*K";
        let ws = SolidFemWorkspace::new(&mm.mesh, 0.30, PlaneKind::Stress, thickness, 0.0)?;
        let cond = ConductivityInterpolation::Simp { p: 3.0, k0, k_min };
        let mut fixed_temps = Vec::new();
        for gy in 0..=ny {
            let y = bbox.0[1] + gy as f64 * dy;
            if y >= bbox.0[1] + 0.4 * ly
                && y <= bbox.0[1] + 0.6 * ly
                && let Some(n) = mm.node_at(0, gy)
            {
                fixed_temps.push((n, 0.0));
            }
        }
        if fixed_temps.is_empty()
            && let Some(n) = mm.node_at(0, ny / 2)
        {
            fixed_temps.push((n, 0.0));
        }
        let nodal_q = vec![0.0; ws.n_nodes];
        let elem_q = vec![(q_vol_w_m3, 0.0_f64); ws.n_elems];

        annotations.push(TopOptAnnotation2D::PortZone {
            min: [bbox.0[0], bbox.0[1] + 0.4 * ly],
            max: [bbox.0[0] + 0.04 * lx, bbox.0[1] + 0.6 * ly],
            label: format!("Heat Sink ({t_sink_k:.0} K)"),
            color: [56, 189, 248, 190],
        });
        annotations.push(TopOptAnnotation2D::PortZone {
            min: bbox.0,
            max: bbox.1,
            label: "Uniform Heat Load".into(),
            color: [239, 68, 68, 45],
        });

        let mut cfg = DensityMmaConfig::direct(max_iter, 1, 0.20);
        cfg.beta_schedule = Some(sharp_beta_schedule(max_iter));
        cfg.reset_on_beta_jump = true;
        cfg.progress_label = Some("Thermal heat spreader MMA iteration".into());
        let filter = DensityFilter::Cone(cone);
        let mut ct_scale = 1.0_f64;
        let mut last_tmax = t_sink_k;
        let mut last_temp_grid = vec![t_sink_k; n_grid];
        let dg0_dcell: Vec<f64> =
            passive_active.iter().map(|p| if p.is_some() { 0.0 } else { 1.0 / (n_active as f64 * vol_frac) }).collect();

        let out = run_density_mma(
            &cfg,
            &filter,
            &x0,
            Some(cancel),
            progress,
            |_| false,
            |_| true,
            |it, rho_bar, _| {
                let rho_eff = apply_passive_density(rho_bar, &passive_active);
                let rho_tri = expand_cells_to_tris(&rho_eff);
                let tres = eval_thermal_conduction_unstructured(
                    &ws,
                    &rho_tri,
                    cond,
                    &nodal_q,
                    Some(&elem_q),
                    &[],
                    &fixed_temps,
                    12.0,
                    20.0,
                    &solver_opts,
                    &mut cache,
                )?;
                if it == 0 {
                    ct_scale = tres.thermal_compliance.abs().max(1e-12);
                }
                last_tmax = t_sink_k + tres.max_temp_k;
                last_temp_grid.fill(t_sink_k);
                for &(ix, iy) in &mm.active_coords {
                    let corners = [
                        mm.node_at(ix, iy),
                        mm.node_at(ix + 1, iy),
                        mm.node_at(ix + 1, iy + 1),
                        mm.node_at(ix, iy + 1),
                    ];
                    let mut st = 0.0;
                    let mut cnt = 0.0;
                    for n_opt in corners {
                        if let Some(n) = n_opt
                            && n < tres.temperatures.len()
                        {
                            st += tres.temperatures[n];
                            cnt += 1.0;
                        }
                    }
                    if cnt > 0.0 {
                        last_temp_grid[ix * ny + iy] = t_sink_k + st / cnt;
                    }
                }
                let vf_cur = rho_eff.iter().sum::<f64>() / n_active as f64;
                if raw_morphs.last().is_none_or(|(id, _, _, _, _)| *id != it) {
                    raw_morphs.push((
                        it,
                        tres.thermal_compliance,
                        mm.scatter_active_to_grid(&rho_eff, 0.0),
                        Some(("temperature_k".into(), last_temp_grid.clone())),
                        BTreeMap::from([("max_temp_k".into(), last_tmax), ("volume_fraction".into(), vf_cur)]),
                    ));
                }

                let f0 = tres.thermal_compliance / ct_scale;
                let mut df0_dcell: Vec<f64> =
                    reduce_tris_to_cells(&tres.d_compliance_d_rho).into_iter().map(|v| v / ct_scale).collect();
                mask_passive_grad(&mut df0_dcell, &passive_active);
                let g0 = vf_cur / vol_frac - 1.0;

                Ok(DensityMmaEval {
                    mma_obj: f0,
                    record_obj: tres.thermal_compliance,
                    grad_rho_bar: df0_dcell,
                    constraints: vec![g0],
                    constraint_grads_rho_bar: vec![dg0_dcell.clone()],
                })
            },
        )?;
        rho_phys_active = apply_passive_density(&out.rho_bar, &passive_active);
        obj_hist = out.history;
        let vf_end = rho_phys_active.iter().sum::<f64>() / n_active as f64;
        constraints_final.push(ConstraintMargin::le("volume_fraction", vf_end, vol_frac, "-"));
        extra_metrics.insert("max_temp_k".into(), last_tmax);
        extra_metrics.insert("volume_fraction".into(), vf_end);
        secondary_fields.push((
            "2D temperature field".into(),
            "K".into(),
            "temperature_k".into(),
            col_to_row_major(nx, ny, &last_temp_grid),
        ));
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let init_obj = obj_hist.first().copied().unwrap_or(0.0);
    let final_obj = obj_hist.last().copied().unwrap_or(0.0);
    let max_viol = constraints_final.iter().map(|c| c.violation).fold(f64::NEG_INFINITY, f64::max);
    let max_viol = if max_viol.is_finite() { max_viol } else { 0.0 };
    let feasible = constraints_final.iter().all(ConstraintMargin::is_feasible);

    let iters: Vec<f64> = (1..=obj_hist.len()).map(|i| i as f64).collect();
    push_curve(res, comp, obj_label, "iteration", "-", obj_unit, iters, obj_hist.clone());

    push_metric(res, comp, "initial_objective", init_obj, obj_unit);
    push_metric(res, comp, "final_objective", final_obj, obj_unit);
    push_metric(res, comp, "max_constraint_violation", max_viol, "-");
    push_metric(res, comp, "constraints_satisfied", if feasible { 1.0 } else { 0.0 }, "-");
    push_metric(res, comp, "iterations", obj_hist.len() as f64, "-");
    for (k, &v) in &extra_metrics {
        let u = if k.ends_with("_mpa") {
            "MPa"
        } else if k.ends_with("_hz") {
            "Hz"
        } else if k.ends_with("_k") {
            "K"
        } else if k.ends_with("_m") {
            "m"
        } else {
            "-"
        };
        push_metric(res, comp, k.clone(), v, u);
    }
    push_scalar_channel(res, comp, "final_objective", obj_unit, final_obj);
    push_scalar_channel(res, comp, "max_constraint_violation", "-", max_viol);

    // Mirror half-symmetry compliant gripper across y = 0 for all snapshots, fields, and 3D extrusion.
    let (disp_bbox, disp_nx, disp_ny) =
        if is_compliant { (([bbox.0[0], -ly], [bbox.1[0], ly]), nx, 2 * ny) } else { (bbox, nx, ny) };
    let make_display_snap = |rho_col_raw: &[f64],
                             ov_opt: Option<&(String, Vec<f64>)>,
                             summary: BTreeMap<String, f64>|
     -> TopologySnapshot {
        let rho_col = if is_compliant { mirror_y_col_major(nx, ny, rho_col_raw, false) } else { rho_col_raw.to_vec() };
        let mut overlay_fields = BTreeMap::new();
        if let Some((ov_key, ov_col_raw)) = ov_opt
            && ov_col_raw.len() == n_grid
        {
            let ov_col = if is_compliant {
                mirror_y_col_major(nx, ny, ov_col_raw, ov_key.contains("uy"))
            } else {
                ov_col_raw.clone()
            };
            overlay_fields.insert(ov_key.clone(), col_to_row_major(disp_nx, disp_ny, &ov_col));
        }
        TopologySnapshot {
            bbox_2d: disp_bbox,
            grid_nx: disp_nx,
            grid_ny: disp_ny,
            primary_field: col_to_row_major(disp_nx, disp_ny, &rho_col),
            primary_label: "physical_density".into(),
            overlay_fields,
            contours: extract_density_contours_2d(disp_bbox, disp_nx, disp_ny, &rho_col, 0.5, region_name),
            summary_metrics: summary,
            annotations_2d: annotations.clone(),
            cad_assembly_id: cad_assembly_id.clone(),
            ..Default::default()
        }
    };

    // Downsample captured intermediate morphs to up to 9 pre-final frames (+ final = 10 frames).
    let mut morph_steps: Vec<(usize, f64, TopologySnapshot)> = Vec::new();
    const MAX_PRE_FRAMES: usize = 9;
    let final_iter_id = obj_hist.len().max(1);
    if !raw_morphs.is_empty() {
        let n_raw = raw_morphs.len();
        let chosen_indices: Vec<usize> = if n_raw <= MAX_PRE_FRAMES {
            (0..n_raw).collect()
        } else {
            (0..MAX_PRE_FRAMES).map(|k| (k * (n_raw - 1)) / MAX_PRE_FRAMES.max(1)).collect()
        };
        for idx in chosen_indices {
            let (it_id, obj_val, ref rho_col_raw, ref ov_opt, ref sum_map) = raw_morphs[idx];
            if it_id == final_iter_id {
                continue;
            }
            if morph_steps.last().is_none_or(|(id, _, _)| *id != it_id) {
                morph_steps.push((it_id, obj_val, make_display_snap(rho_col_raw, ov_opt.as_ref(), sum_map.clone())));
            }
        }
    }

    let final_rho_grid = mm.scatter_active_to_grid(&rho_phys_active, 0.0);
    let final_rho_disp = if is_compliant { mirror_y_col_major(nx, ny, &final_rho_grid, false) } else { final_rho_grid };
    let rho_rm = col_to_row_major(disp_nx, disp_ny, &final_rho_disp);
    let contours_final = extract_density_contours_2d(disp_bbox, disp_nx, disp_ny, &final_rho_disp, 0.5, region_name);
    let mut overlays = BTreeMap::new();
    for (sec_name, sec_unit, ov_key, sec_rm) in secondary_fields {
        if let Some(f_sec) =
            grid_row_major_to_field(comp, sec_name, sec_unit, disp_bbox, disp_nx, disp_ny, &sec_rm, vec![])
        {
            res.pde_fields.push(f_sec);
        }
        overlays.insert(ov_key, sec_rm);
    }

    let mut snap = TopologySnapshot {
        bbox_2d: disp_bbox,
        grid_nx: disp_nx,
        grid_ny: disp_ny,
        primary_field: rho_rm,
        primary_label: "physical_density".into(),
        overlay_fields: overlays,
        contours: contours_final,
        summary_metrics: extra_metrics.clone(),
        annotations_2d: annotations,
        cad_assembly_id,
        ..Default::default()
    };

    let (extrude_color, extrude_ov): ([u8; 4], Option<(&str, &str)>) = if is_stress {
        ([168, 178, 192, 245], Some(("von_mises_mpa", "MPa")))
    } else if is_am {
        ([176, 184, 196, 245], Some(("disp_mag_mm", "mm")))
    } else if is_compliant {
        ([120, 152, 210, 245], Some(("disp_mag_mm", "mm")))
    } else if is_modal {
        ([186, 194, 204, 245], Some(("mode1_disp", "-")))
    } else {
        ([204, 126, 78, 245], Some(("temperature_k", "K")))
    };
    attach_extruded_3d_preview(&mut snap, thickness, extrude_color, &prob_str, extrude_ov, res, p.comp.id);

    if let Some(f_rho) = snapshot_to_field(comp, "2D density field", "-", &snap, false) {
        res.pde_fields.push(f_rho);
    }

    if morph_steps.last().is_some_and(|(id, _, _)| *id == final_iter_id) {
        morph_steps.pop();
    }
    morph_steps.push((final_iter_id, final_obj, snap));

    let minimize_obj = !is_modal;
    res.topopt = Some(build_continuum_study_result(
        prob_str.clone(),
        obj_label,
        obj_unit,
        minimize_obj,
        &obj_hist,
        constraints_final,
        extra_metrics,
        morph_steps,
        elapsed_ms,
    ));

    log(&format!(
        "{comp}: {prob_str} ({nx}x{ny}, Vf={vol_frac:.2}): {obj_label} {init_obj:.4e} -> {final_obj:.4e} {obj_unit}, max_viol={max_viol:+.4e}, {} iters",
        obj_hist.len()
    ));
    Ok(())
}
