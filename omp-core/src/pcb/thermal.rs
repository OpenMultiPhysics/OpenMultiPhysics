//! L1 2.5D Layered PCB Thermal Conduction & Electro-Thermal Fixed-Point Solver (`thermal`).
//!
//! # Governing Equations
//! - **Orthotropic effective layer thermal conductivity** from local copper area fraction `f_cu(x, y)`:
//!   - In-plane (parallel rule): `k_xy = f_cu k_Cu + (1 - f_cu) k_FR4` [W/(m·K)]
//!   - Through-plane (series rule): `k_z = (f_cu / k_Cu + (1 - f_cu) / k_FR4)⁻¹` [W/(m·K)]
//!   Across the board stackup (layers `l = 0..L-1` of thickness `t_l`), the 2.5D multi-layer FEM
//!   discretizes each layer with 2D Tri3 in-plane conduction `-∇_xy · (k_xy t_l ∇_xy T_l)` coupled
//!   vertically to adjacent layers via inter-layer thermal conductance `G_z = A_node / R_z`
//!   (dielectric conduction in parallel with local thermal via barrels `G_via = k_Cu A_barrel / h`).
//! - **Top and bottom face boundary conditions**: Robin convection `h_top, h_bot` [W/(m²·K)] plus
//!   linearized surface radiation `h_rad = 4 ε σ T_avg³` [W/(m²·K)] to ambient `T_amb` [K].
//! - **Energy conservation**: `∑ Q_conv_rad = ∑ P_sources + ∑ P_joule` closes to machine precision
//!   for the converged linearized radiation coefficient.
//! - **Lee–Song–Au–Moran / Yovanovich (1995) analytical spreading resistance** for a circular heat
//!   source of radius `a` on an isotropic plate of radius `b`, thickness `t`, conductivity `k`, and
//!   convection `h` on the opposite face is provided for closed-form benchmarking.
//! - **Electro-thermal coupling** (`solve_electro_thermal`): fixed-point iteration coupling
//!   `pdn_dc::solve_pdn_dc` (copper resistivity `ρ(T)` → Joule loss `P_e`) with `solve_board_thermal`
//!   (`P_e` → temperature field `T(x, y)`).

use super::board::{BBox2, BoardModel, Point2};
use super::pdn_dc::{PdnDcProblem, PdnDcResult, solve_pdn_dc};
use faer::Mat;
use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
use faer::sparse::{SparseColMat, Triplet};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Stefan–Boltzmann constant `σ` [W/(m²·K⁴)].
pub const SIGMA_SB: f64 = 5.670_374_419e-8;
/// Copper thermal conductivity [W/(m·K)].
pub const K_CU: f64 = 385.0;
/// Standard FR-4 epoxy-glass thermal conductivity [W/(m·K)].
pub const K_FR4: f64 = 0.35;

/// One physical thermal stratum in the 2.5D layered PCB model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThermalLayer {
    pub name: String,
    /// Layer thickness [mm].
    pub thickness_mm: f64,
    /// In-plane effective thermal conductivity `k_xy` [W/(m·K)].
    pub k_xy_w_mk: f64,
    /// Through-plane effective thermal conductivity `k_z` [W/(m·K)].
    pub k_z_w_mk: f64,
}

impl ThermalLayer {
    /// Builds an orthotropic thermal layer from copper area fraction `f_cu ∈ [0, 1]`.
    pub fn from_copper_fraction(name: impl Into<String>, thickness_mm: f64, f_cu: f64) -> Self {
        let f = f_cu.clamp(0.0, 1.0);
        let k_xy = f * K_CU + (1.0 - f) * K_FR4;
        let k_z = 1.0 / (f / K_CU + (1.0 - f) / K_FR4);
        Self {
            name: name.into(),
            thickness_mm,
            k_xy_w_mk: k_xy,
            k_z_w_mk: k_z,
        }
    }
}

/// Footprint / package surface heat source [W].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThermalHeatSource {
    pub name: String,
    /// Thermal layer index (typically `0` for top `F.Cu`, `L-1` for bottom `B.Cu`).
    pub layer_idx: usize,
    pub bbox_mm: BBox2,
    pub power_w: f64,
}

/// Through-board thermal via array or single thermal via.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThermalViaCluster {
    pub pos_mm: Point2,
    pub count: usize,
    pub drill_mm: f64,
    pub plating_mm: f64,
}

/// Complete 2.5D layered PCB thermal problem.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoardThermalProblem {
    pub bbox_mm: BBox2,
    pub nx: usize,
    pub ny: usize,
    pub layers: Vec<ThermalLayer>,
    pub sources: Vec<ThermalHeatSource>,
    pub thermal_vias: Vec<ThermalViaCluster>,
    /// Top-face convective heat transfer coefficient `h_top` [W/(m²·K)].
    pub h_top_w_m2k: f64,
    /// Bottom-face convective heat transfer coefficient `h_bot` [W/(m²·K)].
    pub h_bot_w_m2k: f64,
    /// Surface emissivity `ε` on top and bottom solder mask (typical 0.80–0.90; `0.0` disables radiation).
    pub emissivity: f64,
    /// Ambient temperature [°C].
    pub ambient_c: f64,
}

impl BoardThermalProblem {
    /// Builds a 2.5D layered thermal problem directly from a [`BoardModel`].
    pub fn from_board(board: &BoardModel, nx: usize, ny: usize, ambient_c: f64) -> Self {
        let mut layers = Vec::new();
        // Group stackup into lumped copper+adjacent dielectric strata or preserve each stackup layer.
        for l in &board.stackup.layers {
            if l.is_copper() {
                let f_cu = board.copper_fraction_on_layer(&l.name);
                layers.push(ThermalLayer::from_copper_fraction(&l.name, l.thickness_mm, f_cu));
            } else {
                layers.push(ThermalLayer {
                    name: l.name.clone(),
                    thickness_mm: l.thickness_mm,
                    k_xy_w_mk: l.k_th_w_mk.max(0.15),
                    k_z_w_mk: l.k_th_w_mk.max(0.15),
                });
            }
        }
        if layers.is_empty() {
            layers.push(ThermalLayer::from_copper_fraction("Board", 1.6, 0.25));
        }

        let mut sources = Vec::new();
        for fp in &board.footprints {
            if fp.power_w > 1e-4 {
                let layer_idx = if fp.layer == "B.Cu" {
                    layers.len() - 1
                } else {
                    0
                };
                sources.push(ThermalHeatSource {
                    name: fp.refdes.clone(),
                    layer_idx,
                    bbox_mm: fp.bbox(),
                    power_w: fp.power_w,
                });
            }
        }

        let thermal_vias = board
            .vias
            .iter()
            .map(|v| ThermalViaCluster {
                pos_mm: v.pos_mm,
                count: 1,
                drill_mm: v.drill_mm,
                plating_mm: v.plating_mm,
            })
            .collect();

        Self {
            bbox_mm: board.bbox_mm(),
            nx,
            ny,
            layers,
            sources,
            thermal_vias,
            h_top_w_m2k: 12.0,
            h_bot_w_m2k: 8.0,
            emissivity: 0.85,
            ambient_c,
        }
    }
}

/// Output of the 2.5D layered PCB thermal solver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoardThermalResult {
    pub nx: usize,
    pub ny: usize,
    pub n_layers: usize,
    /// Nodal temperatures [°C] indexed by `layer * (nx * ny) + iy * nx + ix`.
    pub nodal_temp_c: Vec<f64>,
    /// Mean cell temperatures [°C] across layers `[ny-1][nx-1]` for electro-thermal feedback.
    pub cell_temp_c: Vec<f64>,
    pub t_max_c: f64,
    pub t_min_c: f64,
    pub t_mean_top_c: f64,
    pub hotspot_mm: Point2,
    /// Total applied heat input [W].
    pub total_power_in_w: f64,
    /// Total heat rejected via top/bottom convection and radiation [W] (energy balance check).
    pub total_power_out_w: f64,
    /// Peak temperature per named heat source [°C].
    pub source_peak_temp_c: Vec<(String, f64)>,
}

/// Solves the 2.5D layered PCB steady-state thermal problem, optionally adding per-cell Joule heat
/// `extra_cell_joule_w` (length `(nx-1)*(ny-1)`) from `pdn_dc`.
pub fn solve_board_thermal(
    prob: &BoardThermalProblem,
    extra_cell_joule_w: Option<&[f64]>,
) -> Result<BoardThermalResult, String> {
    let nx = prob.nx.max(3);
    let ny = prob.ny.max(3);
    let nl = prob.layers.len();
    if nl == 0 {
        return Err("BoardThermalProblem must have at least one layer".into());
    }

    let w_mm = prob.bbox_mm.width().max(1.0);
    let h_mm = prob.bbox_mm.height().max(1.0);
    let dx_mm = w_mm / ((nx - 1) as f64);
    let dy_mm = h_mm / ((ny - 1) as f64);
    let dx_m = dx_mm * 1e-3;
    let dy_m = dy_mm * 1e-3;
    let nodes_per_layer = nx * ny;
    let total_nodes = nl * nodes_per_layer;
    let node_id = |l: usize, ix: usize, iy: usize| l * nodes_per_layer + iy * nx + ix;
    let node_xy = |ix: usize, iy: usize| -> Point2 {
        [
            prob.bbox_mm.min[0] + (ix as f64) * dx_mm,
            prob.bbox_mm.min[1] + (iy as f64) * dy_mm,
        ]
    };

    // Nodal surface area weights (lumped control-volume area per node).
    let mut node_area = vec![0.0_f64; nodes_per_layer];
    for iy in 0..ny {
        let wy = if iy == 0 || iy == ny - 1 { 0.5 } else { 1.0 };
        for ix in 0..nx {
            let wx = if ix == 0 || ix == nx - 1 { 0.5 } else { 1.0 };
            node_area[iy * nx + ix] = wx * wy * dx_m * dy_m;
        }
    }

    // Build fixed heat-load vector `q_in` [W] for all nodes.
    let mut q_in = vec![0.0_f64; total_nodes];
    let mut source_nodes: Vec<(String, Vec<usize>)> = Vec::with_capacity(prob.sources.len());
    let mut total_power_in_w = 0.0;

    for src in &prob.sources {
        let l = src.layer_idx.min(nl - 1);
        // Exact cell-overlap quadrature over `src.bbox_mm` so boundary nodes receive exact
        // consistent nodal heat loads without inflating the patch area.
        let mut cell_overlaps: Vec<(usize, usize, f64)> = Vec::new();
        let mut ov_total = 0.0_f64;
        for iy in 0..(ny - 1) {
            let cy0 = prob.bbox_mm.min[1] + (iy as f64) * dy_mm;
            let cy1 = cy0 + dy_mm;
            let oy = (cy1.min(src.bbox_mm.max[1]) - cy0.max(src.bbox_mm.min[1])).max(0.0);
            if oy <= 0.0 {
                continue;
            }
            for ix in 0..(nx - 1) {
                let cx0 = prob.bbox_mm.min[0] + (ix as f64) * dx_mm;
                let cx1 = cx0 + dx_mm;
                let ox = (cx1.min(src.bbox_mm.max[0]) - cx0.max(src.bbox_mm.min[0])).max(0.0);
                if ox > 0.0 {
                    let a = ox * oy;
                    ov_total += a;
                    cell_overlaps.push((ix, iy, a));
                }
            }
        }
        let mut hit = Vec::new();
        if ov_total > 1e-12 {
            for (ix, iy, a) in cell_overlaps {
                let q4 = 0.25 * src.power_w * (a / ov_total);
                let corners = [
                    node_id(l, ix, iy),
                    node_id(l, ix + 1, iy),
                    node_id(l, ix, iy + 1),
                    node_id(l, ix + 1, iy + 1),
                ];
                for id in corners {
                    q_in[id] += q4;
                    hit.push(id);
                }
            }
            hit.sort_unstable();
            hit.dedup();
        } else {
            let c = src.bbox_mm.center();
            let ix = (((c[0] - prob.bbox_mm.min[0]) / dx_mm).round() as isize)
                .clamp(0, (nx - 1) as isize) as usize;
            let iy = (((c[1] - prob.bbox_mm.min[1]) / dy_mm).round() as isize)
                .clamp(0, (ny - 1) as isize) as usize;
            let id = node_id(l, ix, iy);
            q_in[id] += src.power_w;
            hit.push(id);
        }
        total_power_in_w += src.power_w;
        source_nodes.push((src.name.clone(), hit));
    }

    if let Some(joule) = extra_cell_joule_w {
        let n_cells = (nx - 1) * (ny - 1);
        // Distribute plane Joule loss evenly across the middle layer (or layer 0 if 1-layer).
        let target_l = nl / 2;
        for iy in 0..(ny - 1) {
            for ix in 0..(nx - 1) {
                let cidx = iy * (nx - 1) + ix;
                if cidx < n_cells && cidx < joule.len() {
                    let q4 = 0.25 * joule[cidx];
                    q_in[node_id(target_l, ix, iy)] += q4;
                    q_in[node_id(target_l, ix + 1, iy)] += q4;
                    q_in[node_id(target_l, ix, iy + 1)] += q4;
                    q_in[node_id(target_l, ix + 1, iy + 1)] += q4;
                    total_power_in_w += joule[cidx];
                }
            }
        }
    }

    // Precompute thermal via nodal extra through-conductance `g_via_extra[ix, iy]` [W/K per m of height].
    let mut via_ka_node = vec![0.0_f64; nodes_per_layer];
    for vc in &prob.thermal_vias {
        let ix = (((vc.pos_mm[0] - prob.bbox_mm.min[0]) / dx_mm).round() as isize)
            .clamp(0, (nx - 1) as isize) as usize;
        let iy = (((vc.pos_mm[1] - prob.bbox_mm.min[1]) / dy_mm).round() as isize)
            .clamp(0, (ny - 1) as isize) as usize;
        let r_out = 0.5 * vc.drill_mm.max(0.05) * 1e-3;
        let r_in = (r_out - vc.plating_mm.max(0.005) * 1e-3).max(0.0);
        let a_barrel = PI * (r_out * r_out - r_in * r_in) * (vc.count as f64);
        via_ka_node[iy * nx + ix] += K_CU * a_barrel;
    }

    // Precompute fixed conduction triplets (in-plane Tri3 + vertical inter-layer coupling).
    let tri_area = 0.5 * dx_m * dy_m;
    let inv_4a = 1.0 / (4.0 * tri_area);
    let b1 = [-dy_m, dy_m, 0.0];
    let c1 = [0.0, -dx_m, dx_m];
    let b2 = [0.0, dy_m, -dy_m];
    let c2 = [-dx_m, 0.0, dx_m];

    let mut base_triplets: Vec<Triplet<usize, usize, f64>> =
        Vec::with_capacity(total_nodes * 10);

    for (l, layer) in prob.layers.iter().enumerate() {
        let kt = layer.k_xy_w_mk.max(1e-4) * (layer.thickness_mm.max(1e-3) * 1e-3);
        let mut stamp_tri = |nodes: [usize; 3], b: [f64; 3], c: [f64; 3]| {
            for i in 0..3 {
                for j in 0..3 {
                    let val = kt * (b[i] * b[j] + c[i] * c[j]) * inv_4a;
                    base_triplets.push(Triplet::new(nodes[i], nodes[j], val));
                }
            }
        };
        for iy in 0..(ny - 1) {
            for ix in 0..(nx - 1) {
                let n00 = node_id(l, ix, iy);
                let n10 = node_id(l, ix + 1, iy);
                let n01 = node_id(l, ix, iy + 1);
                let n11 = node_id(l, ix + 1, iy + 1);
                stamp_tri([n00, n10, n11], b1, c1);
                stamp_tri([n00, n11, n01], b2, c2);
            }
        }
    }

    // Vertical inter-layer thermal conductance between mid-planes of layers `l` and `l + 1`.
    for l in 0..(nl.saturating_sub(1)) {
        let la = &prob.layers[l];
        let lb = &prob.layers[l + 1];
        let half_ta = 0.5 * la.thickness_mm.max(1e-3) * 1e-3;
        let half_tb = 0.5 * lb.thickness_mm.max(1e-3) * 1e-3;
        let r_per_area = half_ta / la.k_z_w_mk.max(1e-3) + half_tb / lb.k_z_w_mk.max(1e-3);
        let dz_tot = (half_ta + half_tb).max(1e-6);
        for iy in 0..ny {
            for ix in 0..nx {
                let xy = iy * nx + ix;
                let g_mat = node_area[xy] / r_per_area;
                let g_via = via_ka_node[xy] / dz_tot;
                let g = g_mat + g_via;
                let na = node_id(l, ix, iy);
                let nb = node_id(l + 1, ix, iy);
                base_triplets.push(Triplet::new(na, na, g));
                base_triplets.push(Triplet::new(nb, nb, g));
                base_triplets.push(Triplet::new(na, nb, -g));
                base_triplets.push(Triplet::new(nb, na, -g));
            }
        }
    }

    // Fixed-point Picard loop for linearized radiation `h_rad(T) = ε σ (T + T_amb)(T² + T_amb²)`.
    let t_amb_k = prob.ambient_c + 273.15;
    let mut temp_k = vec![t_amb_k + 10.0; total_nodes];
    let n_rad_iters = if prob.emissivity > 1e-4 { 6 } else { 1 };
    let mut cached_sym: Option<SymbolicLu<usize>> = None;

    for _iter in 0..n_rad_iters {
        let mut trips = base_triplets.clone();
        let mut rhs = q_in.clone();

        for xy in 0..nodes_per_layer {
            let area = node_area[xy];
            // Top face (layer 0).
            let id_top = xy;
            let h_rad_top = if prob.emissivity > 1e-4 {
                let ts = temp_k[id_top].max(200.0);
                prob.emissivity * SIGMA_SB * (ts + t_amb_k) * (ts * ts + t_amb_k * t_amb_k)
            } else {
                0.0
            };
            let g_top = (prob.h_top_w_m2k.max(0.0) + h_rad_top) * area;
            trips.push(Triplet::new(id_top, id_top, g_top));
            rhs[id_top] += g_top * t_amb_k;

            // Bottom face (layer nl - 1).
            let id_bot = (nl - 1) * nodes_per_layer + xy;
            let h_rad_bot = if prob.emissivity > 1e-4 {
                let ts = temp_k[id_bot].max(200.0);
                prob.emissivity * SIGMA_SB * (ts + t_amb_k) * (ts * ts + t_amb_k * t_amb_k)
            } else {
                0.0
            };
            let g_bot = (prob.h_bot_w_m2k.max(0.0) + h_rad_bot) * area;
            trips.push(Triplet::new(id_bot, id_bot, g_bot));
            rhs[id_bot] += g_bot * t_amb_k;
        }

        let a_mat = SparseColMat::<usize, f64>::try_new_from_triplets(total_nodes, total_nodes, &trips)
            .map_err(|e| format!("thermal sparse assembly failed: {e:?}"))?;
        let sym = match &cached_sym {
            Some(s) => s.clone(),
            None => {
                let s = SymbolicLu::try_new(a_mat.symbolic())
                    .map_err(|e| format!("thermal symbolic LU failed: {e:?}"))?;
                cached_sym = Some(s.clone());
                s
            }
        };
        let lu = Lu::try_new_with_symbolic(sym, a_mat.as_ref())
            .map_err(|e| format!("thermal numeric LU failed: {e:?}"))?;
        let b_mat = Mat::<f64>::from_fn(total_nodes, 1, |i, _| rhs[i]);
        let sol = Solve::solve(&lu, &b_mat);

        let mut max_diff = 0.0_f64;
        for i in 0..total_nodes {
            let t_new = sol[(i, 0)];
            max_diff = max_diff.max((t_new - temp_k[i]).abs());
            temp_k[i] = t_new;
        }
        if max_diff < 1e-4 {
            break;
        }
    }

    // Compute outgoing convective + radiative heat flux for global energy conservation check.
    let mut total_power_out_w = 0.0;
    for xy in 0..nodes_per_layer {
        let area = node_area[xy];
        let tt = temp_k[xy];
        let tb = temp_k[(nl - 1) * nodes_per_layer + xy];
        total_power_out_w += area * (prob.h_top_w_m2k * (tt - t_amb_k)
            + prob.emissivity * SIGMA_SB * (tt.powi(4) - t_amb_k.powi(4)));
        total_power_out_w += area * (prob.h_bot_w_m2k * (tb - t_amb_k)
            + prob.emissivity * SIGMA_SB * (tb.powi(4) - t_amb_k.powi(4)));
    }

    let nodal_temp_c: Vec<f64> = temp_k.iter().map(|&tk| tk - 273.15).collect();
    let mut t_max_c = f64::NEG_INFINITY;
    let mut t_min_c = f64::INFINITY;
    let mut hotspot_mm = prob.bbox_mm.center();
    let mut top_sum = 0.0;
    let mut top_area = 0.0;

    for l in 0..nl {
        for iy in 0..ny {
            for ix in 0..nx {
                let id = node_id(l, ix, iy);
                let tc = nodal_temp_c[id];
                if tc > t_max_c {
                    t_max_c = tc;
                    hotspot_mm = node_xy(ix, iy);
                }
                t_min_c = t_min_c.min(tc);
                if l == 0 {
                    let a = node_area[iy * nx + ix];
                    top_sum += tc * a;
                    top_area += a;
                }
            }
        }
    }

    let mut cell_temp_c = vec![0.0_f64; (nx - 1) * (ny - 1)];
    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            let mut sum = 0.0;
            for l in 0..nl {
                sum += 0.25
                    * (nodal_temp_c[node_id(l, ix, iy)]
                        + nodal_temp_c[node_id(l, ix + 1, iy)]
                        + nodal_temp_c[node_id(l, ix, iy + 1)]
                        + nodal_temp_c[node_id(l, ix + 1, iy + 1)]);
            }
            cell_temp_c[iy * (nx - 1) + ix] = sum / (nl as f64);
        }
    }

    let source_peak_temp_c = source_nodes
        .into_iter()
        .map(|(name, ids)| {
            let peak = ids
                .iter()
                .map(|&id| nodal_temp_c[id])
                .fold(f64::NEG_INFINITY, f64::max);
            (name, peak)
        })
        .collect();

    Ok(BoardThermalResult {
        nx,
        ny,
        n_layers: nl,
        nodal_temp_c,
        cell_temp_c,
        t_max_c,
        t_min_c,
        t_mean_top_c: top_sum / top_area.max(1e-18),
        hotspot_mm,
        total_power_in_w,
        total_power_out_w,
        source_peak_temp_c,
    })
}

/// Lee, Song, Au & Moran / Yovanovich (1995) analytical thermal spreading resistance `R_sp` [K/W]
/// (maximum-temperature basis) for a circular heat source of radius `a_m` on a circular plate of
/// radius `b_m`, thickness `t_m`, isotropic conductivity `k_w_mk`, and uniform heat transfer
/// coefficient `h_w_m2k` on the sink face.
///
/// Total resistance from source peak to ambient is `R_total = R_1D + R_sp`, where
/// `R_1D = t / (k π b²) + 1 / (h π b²)`.
pub fn lee_yovanovich_spreading_resistance(
    a_m: f64,
    b_m: f64,
    t_m: f64,
    k_w_mk: f64,
    h_w_m2k: f64,
) -> (f64, f64) {
    let a = a_m.max(1e-6);
    let b = b_m.max(a * 1.001);
    let t = t_m.max(1e-6);
    let k = k_w_mk.max(1e-4);
    let h = h_w_m2k.max(1e-4);

    let eps = a / b;
    let tau = t / b;
    let bi = h * b / k;
    let lambda_c = PI + 1.0 / (PI.sqrt() * eps);
    let phi_c = ((lambda_c * tau).tanh() + lambda_c / bi)
        / (1.0 + (lambda_c / bi) * (lambda_c * tau).tanh());
    let psi_max = (1.0 - eps) / PI.sqrt() * phi_c;
    let r_sp = psi_max / (k * a * PI.sqrt());
    let r_1d = t / (k * PI * b * b) + 1.0 / (h * PI * b * b);
    (r_sp, r_1d + r_sp)
}

/// Result of coupled electro-thermal fixed-point iteration (`pdn_dc` ↔ `thermal`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ElectroThermalResult {
    pub iterations: usize,
    pub max_temp_delta_k: f64,
    pub pdn: PdnDcResult,
    pub thermal: BoardThermalResult,
}

/// Coupled electro-thermal fixed-point solver: iterates plane IR drop (`ρ_Cu(T)` → Joule loss)
/// and 2.5D board thermal conduction (`T(x, y)`) until convergence (`max |ΔT| < tol_k`).
pub fn solve_electro_thermal(
    pdn_prob: &PdnDcProblem,
    th_prob: &BoardThermalProblem,
    max_iters: usize,
    tol_k: f64,
) -> Result<ElectroThermalResult, String> {
    if pdn_prob.nx != th_prob.nx || pdn_prob.ny != th_prob.ny {
        return Err("electro-thermal coupling requires matching (nx, ny) grids".into());
    }
    let n_cells = (pdn_prob.nx.max(3) - 1) * (pdn_prob.ny.max(3) - 1);
    let mut cell_t = vec![th_prob.ambient_c; n_cells];
    let mut last_delta = f64::INFINITY;
    let mut iters = 0usize;

    let mut pdn_res = solve_pdn_dc(pdn_prob, Some(&cell_t))?;
    let mut th_res = solve_board_thermal(th_prob, Some(&pdn_res.cell_joule_w))?;

    for it in 1..=max_iters.max(1) {
        iters = it;
        last_delta = cell_t
            .iter()
            .zip(&th_res.cell_temp_c)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        cell_t = th_res.cell_temp_c.clone();
        if last_delta <= tol_k {
            break;
        }
        pdn_res = solve_pdn_dc(pdn_prob, Some(&cell_t))?;
        th_res = solve_board_thermal(th_prob, Some(&pdn_res.cell_joule_w))?;
    }

    Ok(ElectroThermalResult {
        iterations: iters,
        max_temp_delta_k: last_delta,
        pdn: pdn_res,
        thermal: th_res,
    })
}
