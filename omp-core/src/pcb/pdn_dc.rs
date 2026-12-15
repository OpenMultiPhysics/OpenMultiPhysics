//! L1 2D Tri3 Sheet-Conductance FEM Plane IR Drop Solver (`pdn_dc`).
//!
//! # Governing Equations
//! - **2D steady-state current continuity** on each copper plane `l` of thickness `t_l` [m] and
//!   temperature-dependent conductivity `σ(T) = 1 / (ρ_20 [1 + α_Cu (T - 20 °C)])` [S/m]:
//!   `-∇ · (σ_s ∇V) = J_inj`, where sheet conductance `σ_s = σ(T) · t_l` [S].
//! - **Inter-layer vias** connecting layer `a` to layer `b` are stamped as lumped conductances
//!   `G_via = σ(T) · A_barrel / h_via` [S] between the closest mesh nodes on layers `a` and `b`.
//! - **VRM voltage sources** enforce `V = V_vrm` (Dirichlet or series `R_vrm` Norton branch);
//!   **load current sinks** inject `-I_load` [A] distributed over the load footprint nodes.
//! - **Per-element Joule heating**: `P_e = ∫_{Ω_e} σ_s |∇V|² dA` [W], exported directly to
//!   `thermal.rs` for fixed-point electro-thermal coupling.
//! - **Conservation check**: global power balance `∑ P_elem + ∑ P_via = ∑ I_vrm (V_vrm - V_node) + ∑ I_vrm V_node - ∑ I_load V_load`.

use super::board::{BBox2, Point2, point_in_poly};
use faer::Mat;
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
use faer::sparse::{SparseColMat, Triplet};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Copper resistivity at 20 °C [Ω·m].
pub const RHO_CU_20C: f64 = 1.724e-8;
/// Copper temperature coefficient of resistivity [1/K].
pub const ALPHA_CU: f64 = 0.00393;

/// Copper resistivity `ρ(T)` [Ω·m] at temperature `temp_c` [°C].
#[inline]
pub fn copper_resistivity(temp_c: f64) -> f64 {
    RHO_CU_20C * (1.0 + ALPHA_CU * (temp_c - 20.0)).max(0.2)
}

/// One copper plane layer participating in a multi-layer power rail IR-drop solve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PdnPlaneLayer {
    pub name: String,
    /// Copper thickness [mm].
    pub thickness_mm: f64,
    /// Optional cutout polygons [mm] removed from the plane.
    #[serde(default)]
    pub cutouts_mm: Vec<Vec<Point2>>,
}

/// VRM voltage source attached to a specific layer and region.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PdnVrmSource {
    pub name: String,
    pub layer_idx: usize,
    /// Terminal position [mm] (or edge boundary if `edge_x_min` is true).
    pub pos_mm: Point2,
    /// Connection pad radius [mm].
    pub radius_mm: f64,
    /// Nominal output voltage [V].
    pub voltage_v: f64,
    /// Output resistance [Ω] (`0.0` = ideal Dirichlet voltage clamp).
    pub r_out_ohm: f64,
    /// If true, clamp the entire `x = x_min` edge (useful for exact 1D/rectangular benchmarks).
    #[serde(default)]
    pub clamp_left_edge: bool,
}

/// Current sink load attached to a specific layer and region.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PdnLoadSink {
    pub name: String,
    pub layer_idx: usize,
    pub pos_mm: Point2,
    pub radius_mm: f64,
    /// Drawn DC current [A] (positive = current leaving the rail).
    pub current_a: f64,
    /// If true, distribute the load uniformly along the `x = x_max` right edge.
    #[serde(default)]
    pub along_right_edge: bool,
}

/// Via connecting two plane layers of the same power rail.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PdnInterLayerVia {
    pub pos_mm: Point2,
    pub layer_a: usize,
    pub layer_b: usize,
    pub drill_mm: f64,
    pub plating_mm: f64,
    pub height_mm: f64,
}

/// Complete problem definition for L1 2D/multi-layer DC IR drop.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PdnDcProblem {
    pub bbox_mm: BBox2,
    pub nx: usize,
    pub ny: usize,
    pub layers: Vec<PdnPlaneLayer>,
    pub vrms: Vec<PdnVrmSource>,
    pub loads: Vec<PdnLoadSink>,
    pub vias: Vec<PdnInterLayerVia>,
    /// Uniform initial temperature [°C] (overridden per node if `node_temp_c` is supplied).
    pub temp_c: f64,
}

/// Per-via DC current & power loss summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViaCurrentResult {
    pub pos_mm: Point2,
    pub current_a: f64,
    pub resistance_ohm: f64,
    pub joule_w: f64,
}

/// Output of the L1 DC plane IR-drop FEM solve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PdnDcResult {
    pub nx: usize,
    pub ny: usize,
    pub n_layers: usize,
    /// Nodal voltage `V` [V] for every grid node `(layer, iy, ix)` (`NaN` inside cutouts).
    pub nodal_v: Vec<f64>,
    /// Maximum voltage on the rail [V].
    pub v_max_v: f64,
    /// Minimum voltage on the rail [V].
    pub v_min_v: f64,
    /// Worst IR voltage drop `V_vrm - V_min` [mV].
    pub worst_ir_drop_mv: f64,
    /// Peak sheet current density `|J|` [A/mm²] across all copper elements.
    pub max_current_density_a_mm2: f64,
    /// Location of peak current density hotspot [mm].
    pub hotspot_mm: Point2,
    /// Total copper plane + via Joule dissipation [W].
    pub total_joule_w: f64,
    /// Net electrical power supplied by VRMs minus delivered to loads [W] (conservation check).
    pub net_power_balance_w: f64,
    /// Per-grid-cell Joule heating summed over layers `[ny-1][nx-1]` [W] for thermal coupling.
    pub cell_joule_w: Vec<f64>,
    /// Per-via current and dissipation results.
    pub via_currents: Vec<ViaCurrentResult>,
}

/// Solves the 2D Tri3 sheet-conductance FEM IR-drop problem, optionally using a per-cell
/// temperature field `cell_temp_c` (length `(nx-1)*(ny-1)`) for electro-thermal iteration.
pub fn solve_pdn_dc(
    prob: &PdnDcProblem,
    cell_temp_c: Option<&[f64]>,
) -> Result<PdnDcResult, String> {
    let nx = prob.nx.max(3);
    let ny = prob.ny.max(3);
    let n_layers = prob.layers.len();
    if n_layers == 0 {
        return Err("PdnDcProblem must have at least one plane layer".into());
    }
    if prob.vrms.is_empty() {
        return Err("PdnDcProblem requires at least one VRM voltage source".into());
    }

    let w_mm = prob.bbox_mm.width().max(1.0);
    let h_mm = prob.bbox_mm.height().max(1.0);
    let dx_mm = w_mm / ((nx - 1) as f64);
    let dy_mm = h_mm / ((ny - 1) as f64);
    let dx_m = dx_mm * 1e-3;
    let dy_m = dy_mm * 1e-3;
    let nodes_per_layer = nx * ny;
    let total_nodes = n_layers * nodes_per_layer;

    let node_id = |l: usize, ix: usize, iy: usize| l * nodes_per_layer + iy * nx + ix;
    let node_xy = |ix: usize, iy: usize| -> Point2 {
        [
            prob.bbox_mm.min[0] + (ix as f64) * dx_mm,
            prob.bbox_mm.min[1] + (iy as f64) * dy_mm,
        ]
    };

    // Determine active cells per layer (excluding plane cutouts).
    let n_cells_xy = (nx - 1) * (ny - 1);
    let mut cell_active = vec![true; n_layers * n_cells_xy];
    let mut node_active = vec![false; total_nodes];

    for (l, layer) in prob.layers.iter().enumerate() {
        for iy in 0..(ny - 1) {
            for ix in 0..(nx - 1) {
                let cx = prob.bbox_mm.min[0] + (ix as f64 + 0.5) * dx_mm;
                let cy = prob.bbox_mm.min[1] + (iy as f64 + 0.5) * dy_mm;
                let in_cutout = layer
                    .cutouts_mm
                    .iter()
                    .any(|hole| point_in_poly([cx, cy], hole));
                let cidx = l * n_cells_xy + iy * (nx - 1) + ix;
                if in_cutout {
                    cell_active[cidx] = false;
                } else {
                    node_active[node_id(l, ix, iy)] = true;
                    node_active[node_id(l, ix + 1, iy)] = true;
                    node_active[node_id(l, ix, iy + 1)] = true;
                    node_active[node_id(l, ix + 1, iy + 1)] = true;
                }
            }
        }
    }

    // Identify Dirichlet nodes (ideal VRMs with `r_out_ohm <= 0`).
    let mut dirichlet_v: Vec<Option<f64>> = vec![None; total_nodes];
    let mut vrm_norton_nodes: Vec<(usize, f64, f64)> = Vec::new();
    for vrm in &prob.vrms {
        if vrm.layer_idx >= n_layers {
            continue;
        }
        let mut matched = Vec::new();
        for iy in 0..ny {
            for ix in 0..nx {
                let id = node_id(vrm.layer_idx, ix, iy);
                if !node_active[id] {
                    continue;
                }
                let hit = if vrm.clamp_left_edge {
                    ix == 0
                } else {
                    let p = node_xy(ix, iy);
                    (p[0] - vrm.pos_mm[0]).hypot(p[1] - vrm.pos_mm[1]) <= vrm.radius_mm.max(0.75 * dx_mm.max(dy_mm))
                };
                if hit {
                    matched.push(id);
                }
            }
        }
        if matched.is_empty() {
            // Fall back to nearest active node on the layer.
            let mut best = (usize::MAX, f64::INFINITY);
            for iy in 0..ny {
                for ix in 0..nx {
                    let id = node_id(vrm.layer_idx, ix, iy);
                    if !node_active[id] {
                        continue;
                    }
                    let p = node_xy(ix, iy);
                    let d = (p[0] - vrm.pos_mm[0]).hypot(p[1] - vrm.pos_mm[1]);
                    if d < best.1 {
                        best = (id, d);
                    }
                }
            }
            if best.0 != usize::MAX {
                matched.push(best.0);
            }
        }
        if vrm.r_out_ohm <= 1e-12 {
            for id in matched {
                dirichlet_v[id] = Some(vrm.voltage_v);
            }
        } else {
            let g_each = 1.0 / (vrm.r_out_ohm * (matched.len() as f64));
            for id in matched {
                vrm_norton_nodes.push((id, g_each, vrm.voltage_v));
            }
        }
    }

    // Build compact unknown map for active non-Dirichlet nodes.
    let mut unk_map = vec![usize::MAX; total_nodes];
    let mut n_unk = 0usize;
    for id in 0..total_nodes {
        if node_active[id] && dirichlet_v[id].is_none() {
            unk_map[id] = n_unk;
            n_unk += 1;
        }
    }
    if n_unk == 0 {
        return Err("PDN plane has no free nodes after boundary conditions".into());
    }

    let mut triplets: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(n_layers * n_cells_xy * 18);
    let mut rhs = vec![0.0_f64; n_unk];

    // Store Tri3 elements `(nodes, sigma_s, t_m, cell_xy_idx, center_mm)` for post-processing.
    let mut tris: Vec<([usize; 3], f64, f64, usize, Point2)> = Vec::with_capacity(2 * n_layers * n_cells_xy);
    let tri_area = 0.5 * dx_m * dy_m;
    let inv_4a = 1.0 / (4.0 * tri_area);

    // Local coordinates for the two right triangles in every rectangle cell `[0,dx] x [0,dy]`.
    // Tri 1: (0,0)-(dx,0)-(dx,dy), Tri 2: (0,0)-(dx,dy)-(0,dy).
    let b1 = [-dy_m, dy_m, 0.0];
    let c1 = [0.0, -dx_m, dx_m];
    let b2 = [0.0, dy_m, -dy_m];
    let c2 = [-dx_m, 0.0, dx_m];

    let mut stamp_tri = |nodes: [usize; 3], b: [f64; 3], c: [f64; 3], sigma_s: f64| {
        for i in 0..3 {
            let ui = unk_map[nodes[i]];
            if ui == usize::MAX {
                continue;
            }
            for j in 0..3 {
                let val = sigma_s * (b[i] * b[j] + c[i] * c[j]) * inv_4a;
                let uj = unk_map[nodes[j]];
                if uj != usize::MAX {
                    triplets.push(Triplet::new(ui, uj, val));
                } else if let Some(vd) = dirichlet_v[nodes[j]] {
                    rhs[ui] -= val * vd;
                }
            }
        }
    };

    for (l, layer) in prob.layers.iter().enumerate() {
        let t_m = layer.thickness_mm.max(1e-3) * 1e-3;
        for iy in 0..(ny - 1) {
            for ix in 0..(nx - 1) {
                let c_xy = iy * (nx - 1) + ix;
                if !cell_active[l * n_cells_xy + c_xy] {
                    continue;
                }
                let t_c = cell_temp_c
                    .and_then(|arr| arr.get(c_xy).copied())
                    .unwrap_or(prob.temp_c);
                let sigma_s = t_m / copper_resistivity(t_c);

                let n00 = node_id(l, ix, iy);
                let n10 = node_id(l, ix + 1, iy);
                let n01 = node_id(l, ix, iy + 1);
                let n11 = node_id(l, ix + 1, iy + 1);
                let center = [
                    prob.bbox_mm.min[0] + (ix as f64 + 0.5) * dx_mm,
                    prob.bbox_mm.min[1] + (iy as f64 + 0.5) * dy_mm,
                ];
                stamp_tri([n00, n10, n11], b1, c1, sigma_s);
                stamp_tri([n00, n11, n01], b2, c2, sigma_s);
                tris.push(([n00, n10, n11], sigma_s, t_m, c_xy, center));
                tris.push(([n00, n11, n01], sigma_s, t_m, c_xy, center));
            }
        }
    }

    // Stamp Norton VRM branches.
    for &(id, g, v_src) in &vrm_norton_nodes {
        let u = unk_map[id];
        if u != usize::MAX {
            triplets.push(Triplet::new(u, u, g));
            rhs[u] += g * v_src;
        }
    }

    // Stamp inter-layer via conductances.
    let mut via_links: Vec<(usize, usize, f64, Point2)> = Vec::new();
    for via in &prob.vias {
        if via.layer_a >= n_layers || via.layer_b >= n_layers || via.layer_a == via.layer_b {
            continue;
        }
        let ix = (((via.pos_mm[0] - prob.bbox_mm.min[0]) / dx_mm).round() as isize)
            .clamp(0, (nx - 1) as isize) as usize;
        let iy = (((via.pos_mm[1] - prob.bbox_mm.min[1]) / dy_mm).round() as isize)
            .clamp(0, (ny - 1) as isize) as usize;
        let na = node_id(via.layer_a, ix, iy);
        let nb = node_id(via.layer_b, ix, iy);
        if !node_active[na] || !node_active[nb] {
            continue;
        }
        let r_out = 0.5 * via.drill_mm.max(0.05) * 1e-3;
        let r_in = (r_out - via.plating_mm.max(0.005) * 1e-3).max(0.0);
        let a_barrel = PI * (r_out * r_out - r_in * r_in);
        let c_xy = iy.min(ny - 2) * (nx - 1) + ix.min(nx - 2);
        let t_c = cell_temp_c
            .and_then(|arr| arr.get(c_xy).copied())
            .unwrap_or(prob.temp_c);
        let g_via = a_barrel / (copper_resistivity(t_c) * via.height_mm.max(0.05) * 1e-3);

        let ua = unk_map[na];
        let ub = unk_map[nb];
        if ua != usize::MAX {
            triplets.push(Triplet::new(ua, ua, g_via));
            if ub != usize::MAX {
                triplets.push(Triplet::new(ua, ub, -g_via));
            } else if let Some(vb) = dirichlet_v[nb] {
                rhs[ua] += g_via * vb;
            }
        }
        if ub != usize::MAX {
            triplets.push(Triplet::new(ub, ub, g_via));
            if ua != usize::MAX {
                triplets.push(Triplet::new(ub, ua, -g_via));
            } else if let Some(va) = dirichlet_v[na] {
                rhs[ub] += g_via * va;
            }
        }
        via_links.push((na, nb, g_via, via.pos_mm));
    }

    // Stamp load current sinks (`-I` leaving rail).
    let mut load_injections: Vec<(usize, f64)> = Vec::new();
    for load in &prob.loads {
        if load.layer_idx >= n_layers {
            continue;
        }
        let mut weights: Vec<(usize, f64)> = Vec::new();
        if load.along_right_edge {
            for iy in 0..ny {
                let id = node_id(load.layer_idx, nx - 1, iy);
                if node_active[id] && unk_map[id] != usize::MAX {
                    // Trapezoidal edge integration weights (`0.5` at corners, `1.0` interior).
                    let w = if iy == 0 || iy == ny - 1 { 0.5 } else { 1.0 };
                    weights.push((id, w));
                }
            }
        } else {
            let rad = load.radius_mm.max(0.75 * dx_mm.max(dy_mm));
            for iy in 0..ny {
                for ix in 0..nx {
                    let id = node_id(load.layer_idx, ix, iy);
                    if !node_active[id] || unk_map[id] == usize::MAX {
                        continue;
                    }
                    let p = node_xy(ix, iy);
                    if (p[0] - load.pos_mm[0]).hypot(p[1] - load.pos_mm[1]) <= rad {
                        weights.push((id, 1.0));
                    }
                }
            }
            if weights.is_empty() {
                let ix = (((load.pos_mm[0] - prob.bbox_mm.min[0]) / dx_mm).round() as isize)
                    .clamp(0, (nx - 1) as isize) as usize;
                let iy = (((load.pos_mm[1] - prob.bbox_mm.min[1]) / dy_mm).round() as isize)
                    .clamp(0, (ny - 1) as isize) as usize;
                let id = node_id(load.layer_idx, ix, iy);
                if node_active[id] && unk_map[id] != usize::MAX {
                    weights.push((id, 1.0));
                }
            }
        }
        let w_sum: f64 = weights.iter().map(|&(_, w)| w).sum();
        if w_sum > 0.0 {
            for (id, w) in weights {
                let i_node = load.current_a * (w / w_sum);
                rhs[unk_map[id]] -= i_node;
                load_injections.push((id, i_node));
            }
        }
    }

    // Solve sparse system with `faer` LU.
    let a_mat = SparseColMat::<usize, f64>::try_new_from_triplets(n_unk, n_unk, &triplets)
        .map_err(|e| format!("PDN DC sparse assembly failed: {e:?}"))?;
    let sym = SymbolicLu::try_new(a_mat.symbolic())
        .map_err(|e| format!("PDN DC symbolic LU failed: {e:?}"))?;
    let lu = Lu::try_new_with_symbolic(sym, a_mat.as_ref())
        .map_err(|e| format!("PDN DC numeric LU failed: {e:?}"))?;
    let b_mat = Mat::<f64>::from_fn(n_unk, 1, |i, _| rhs[i]);
    let sol = Solve::solve(&lu, &b_mat);

    let mut nodal_v = vec![f64::NAN; total_nodes];
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for id in 0..total_nodes {
        if !node_active[id] {
            continue;
        }
        let v = if let Some(vd) = dirichlet_v[id] {
            vd
        } else {
            sol[(unk_map[id], 0)]
        };
        nodal_v[id] = v;
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }

    // Post-process element gradients, current density hotspots, and per-cell Joule heating.
    let mut cell_joule_w = vec![0.0_f64; n_cells_xy];
    let mut total_plane_joule = 0.0;
    let mut max_j_a_mm2 = 0.0_f64;
    let mut hotspot_mm = prob.bbox_mm.center();

    for (idx_t, &(nodes, sigma_s, t_m, c_xy, center)) in tris.iter().enumerate() {
        let (b, c) = if idx_t % 2 == 0 { (b1, c1) } else { (b2, c2) };
        let v0 = nodal_v[nodes[0]];
        let v1 = nodal_v[nodes[1]];
        let v2 = nodal_v[nodes[2]];
        let dv_dx = (b[0] * v0 + b[1] * v1 + b[2] * v2) / (2.0 * tri_area);
        let dv_dy = (c[0] * v0 + c[1] * v1 + c[2] * v2) / (2.0 * tri_area);
        let grad2 = dv_dx * dv_dx + dv_dy * dv_dy;
        let p_elem = sigma_s * grad2 * tri_area;
        total_plane_joule += p_elem;
        cell_joule_w[c_xy] += p_elem;

        // Volumetric current density |J| = (σ_s / t_m) |∇V| [A/m²] -> [A/mm²] = * 1e-6.
        let j_a_mm2 = (sigma_s / t_m) * grad2.sqrt() * 1e-6;
        if j_a_mm2 > max_j_a_mm2 {
            max_j_a_mm2 = j_a_mm2;
            hotspot_mm = center;
        }
    }

    let mut via_currents = Vec::with_capacity(via_links.len());
    let mut total_via_joule = 0.0;
    for (na, nb, g_via, pos) in via_links {
        let dv = nodal_v[na] - nodal_v[nb];
        let i_via = g_via * dv;
        let p_via = i_via * dv;
        total_via_joule += p_via;
        via_currents.push(ViaCurrentResult {
            pos_mm: pos,
            current_a: i_via,
            resistance_ohm: 1.0 / g_via.max(1e-18),
            joule_w: p_via,
        });
    }

    // Power conservation: sum of `(V_vrm_ref - V_load_i) * I_load_i` equals total Joule loss for
    // ideal single-voltage VRM; for Norton VRMs include VRM internal drop cleanly.
    let v_ref = prob.vrms[0].voltage_v;
    let p_loads_drop: f64 = load_injections
        .iter()
        .map(|&(id, i_l)| (v_ref - nodal_v[id]) * i_l)
        .sum();
    let p_vrm_internal: f64 = vrm_norton_nodes
        .iter()
        .map(|&(id, g, vs)| {
            let dv = vs - nodal_v[id];
            g * dv * dv
        })
        .sum();
    let total_joule_w = total_plane_joule + total_via_joule;
    let net_power_balance_w = p_loads_drop - p_vrm_internal;

    Ok(PdnDcResult {
        nx,
        ny,
        n_layers,
        nodal_v,
        v_max_v: v_max,
        v_min_v: v_min,
        worst_ir_drop_mv: ((v_ref - v_min) * 1e3).max(0.0),
        max_current_density_a_mm2: max_j_a_mm2,
        hotspot_mm,
        total_joule_w,
        net_power_balance_w,
        cell_joule_w,
        via_currents,
    })
}
