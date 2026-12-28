//! Spatially-resolved 3D solid FE ↔ LBM conjugate heat transfer (`TWALL_FIELD` / `@@OMP QFIELD`).
//!
//! Bridges a 3D `fe_solid` thermal surface (nodal positions, areas, and temperatures $T_j$ [K])
//! with `omp-lbm`'s per-voxel Dirichlet thermal shell:
//! 1. **Push (`TWALL_FIELD`)**: interpolates FE surface nodal temperatures onto a compact 3D
//!    structured grid covering the body's bounding box in lattice coordinates
//!    $T_{\text{lat}} = 1 + (T - T_0) / T_{\text{span}}$ and emits the `TWALL_FIELD` command +
//!    binary `f32` payload.
//! 2. **Pull (`@@OMP QFIELD`)**: decodes the per-bin lattice heat rates $q_{\text{bin}}$ emitted
//!    by `omp-lbm`, converts to physical power
//!    $Q_{\text{bin}} = q_{\text{bin}} \rho c_p T_{\text{span}} \Delta x^3 d / \Delta t_{\text{lbm}}$ [W],
//!    and distributes them conservatively back to the FE surface nodes by area weight so that
//!    $\sum_j Q_j = \sum_b Q_b = Q_{\text{total}}$ to machine precision.

use super::super::geom::V3;

/// Spatially-resolved CHT coupling state for one immersed 3D solid body (`TWALL_FIELD`).
#[derive(Clone, Debug)]
pub struct ChtFieldCoupler {
    /// Helper object id (`0..=255`).
    pub obj_id: u8,
    /// Optional Chrono multiphysics solid handle for live `mp_nodes_temp_subset` queries.
    pub mp_id: Option<i32>,
    /// Coupled FE surface node indices (parallel with `node_pos_world`, `node_area`).
    pub node_ids: Vec<i32>,
    /// World-frame coordinates [m] of the coupled FE surface nodes.
    pub node_pos_world: Vec<V3>,
    /// Lumped tributary surface area [m²] per coupled FE surface node (`> 0`).
    pub node_area: Vec<f64>,
    /// Structured 3D coupling grid dimensions `[nx, ny, nz]`.
    pub dims: [u32; 3],
    /// Grid origin `(ox, oy, oz)` in global lattice cell coordinates.
    pub origin_lat: [f32; 3],
    /// Isotropic grid spacing `dx` in lattice cell units (`>= 1.0`).
    pub grid_dx_lat: f32,
    /// Normalized area-weighted `(node_local_idx, weight)` contributors per bin (`sum(weight) == 1`
    /// for non-empty bins; empty bins fall back to `nearest_populated[bin]`).
    bin_nodes: Vec<Vec<(usize, f64)>>,
    /// For every grid bin `0..nx*ny*nz`, the index of the nearest bin that contains at least one
    /// FE surface node (guarantees smooth wall temperatures everywhere on the shell and exact
    /// energy conservation when folding `QFIELD` back to FE nodes).
    nearest_populated: Vec<usize>,
    /// Latest decoded physical power [W] per grid bin.
    pub last_q_bins_w: Vec<f64>,
    /// Latest conservatively distributed physical power [W] per FE surface node.
    pub last_q_nodes_w: Vec<f64>,
    /// Latest local convective heat flux `q'' = Q_node / A_node` [W/m²] per FE surface node.
    pub last_q_flux_w_m2: Vec<f64>,
}

impl ChtFieldCoupler {
    /// Builds a 3D structured coupling grid spanning `node_pos_world` inside a CFD domain whose
    /// box origin is `dom_lo` [m] and cell size is `dom_dx` [m].
    ///
    /// `max_grid_dim` caps the longest grid axis (clamped to `2..=64`; typical 8–24) while keeping
    /// the bin spacing `>= 1.0` lattice cell.
    #[allow(clippy::too_many_arguments)]
    pub fn from_surface_nodes(
        obj_id: u8,
        mp_id: Option<i32>,
        node_ids: Vec<i32>,
        node_pos_world: Vec<V3>,
        node_area: Vec<f64>,
        dom_lo: V3,
        dom_dx: f64,
        max_grid_dim: u32,
    ) -> Result<Self, String> {
        let n_nodes = node_pos_world.len();
        if n_nodes == 0 || node_ids.len() != n_nodes || node_area.len() != n_nodes {
            return Err("ChtFieldCoupler: non-empty matching node_ids, node_pos_world, and node_area required".into());
        }
        if !(dom_dx.is_finite() && dom_dx > 0.0) {
            return Err("ChtFieldCoupler: dom_dx must be positive".into());
        }

        let inv_dx = 1.0 / dom_dx;
        let mut pmin = [f64::INFINITY; 3];
        let mut pmax = [f64::NEG_INFINITY; 3];
        let mut lat_pts = Vec::with_capacity(n_nodes);
        for &p in &node_pos_world {
            let lp = [(p[0] - dom_lo[0]) * inv_dx, (p[1] - dom_lo[1]) * inv_dx, (p[2] - dom_lo[2]) * inv_dx];
            for a in 0..3 {
                pmin[a] = pmin[a].min(lp[a]);
                pmax[a] = pmax[a].max(lp[a]);
            }
            lat_pts.push(lp);
        }

        let cap = max_grid_dim.clamp(2, 64) as f64;
        let span = [
            (pmax[0] - pmin[0]).max(1.0),
            (pmax[1] - pmin[1]).max(1.0),
            (pmax[2] - pmin[2]).max(1.0),
        ];
        let max_span = span[0].max(span[1]).max(span[2]);
        let grid_dx = (max_span / cap).max(1.0);
        // Pad half a bin on each side so surface nodes sit cleanly inside outer bin centers.
        let origin = [pmin[0] - 0.5 * grid_dx, pmin[1] - 0.5 * grid_dx, pmin[2] - 0.5 * grid_dx];
        let dims = [
            (((pmax[0] - origin[0]) / grid_dx).ceil() as u32).clamp(1, 64),
            (((pmax[1] - origin[1]) / grid_dx).ceil() as u32).clamp(1, 64),
            (((pmax[2] - origin[2]) / grid_dx).ceil() as u32).clamp(1, 64),
        ];
        let n_bins = (dims[0] as usize) * (dims[1] as usize) * (dims[2] as usize);
        let mut raw_bins: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_bins];
        for (ni, lp) in lat_pts.iter().enumerate() {
            let ix = (((lp[0] - origin[0]) / grid_dx).floor() as isize).clamp(0, dims[0] as isize - 1) as usize;
            let iy = (((lp[1] - origin[1]) / grid_dx).floor() as isize).clamp(0, dims[1] as isize - 1) as usize;
            let iz = (((lp[2] - origin[2]) / grid_dx).floor() as isize).clamp(0, dims[2] as isize - 1) as usize;
            let b = (iz * (dims[1] as usize) + iy) * (dims[0] as usize) + ix;
            let a = node_area[ni].max(1.0e-18);
            raw_bins[b].push((ni, a));
        }

        let mut populated_coords: Vec<(usize, [f64; 3])> = Vec::new();
        let mut bin_nodes = vec![Vec::new(); n_bins];
        for (b, entries) in raw_bins.into_iter().enumerate() {
            if entries.is_empty() {
                continue;
            }
            let sum_a: f64 = entries.iter().map(|&(_, a)| a).sum::<f64>().max(1.0e-30);
            bin_nodes[b] = entries.into_iter().map(|(ni, a)| (ni, a / sum_a)).collect();
            let ix = b % (dims[0] as usize);
            let iy = (b / (dims[0] as usize)) % (dims[1] as usize);
            let iz = b / ((dims[0] as usize) * (dims[1] as usize));
            populated_coords.push((b, [ix as f64 + 0.5, iy as f64 + 0.5, iz as f64 + 0.5]));
        }

        let mut nearest_populated = vec![0usize; n_bins];
        for b in 0..n_bins {
            if !bin_nodes[b].is_empty() {
                nearest_populated[b] = b;
                continue;
            }
            let ix = (b % (dims[0] as usize)) as f64 + 0.5;
            let iy = ((b / (dims[0] as usize)) % (dims[1] as usize)) as f64 + 0.5;
            let iz = (b / ((dims[0] as usize) * (dims[1] as usize))) as f64 + 0.5;
            let mut best = populated_coords[0].0;
            let mut best_d2 = f64::INFINITY;
            for &(pb, pc) in &populated_coords {
                let d2 = (ix - pc[0]).powi(2) + (iy - pc[1]).powi(2) + (iz - pc[2]).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = pb;
                }
            }
            nearest_populated[b] = best;
        }

        Ok(Self {
            obj_id,
            mp_id,
            node_ids,
            node_pos_world,
            node_area,
            dims,
            origin_lat: [origin[0] as f32, origin[1] as f32, origin[2] as f32],
            grid_dx_lat: grid_dx as f32,
            bin_nodes,
            nearest_populated,
            last_q_bins_w: vec![0.0; n_bins],
            last_q_nodes_w: vec![0.0; n_nodes],
            last_q_flux_w_m2: vec![0.0; n_nodes],
        })
    }

    /// Number of bins in the 3D coupling grid.
    #[inline]
    pub fn n_bins(&self) -> usize {
        (self.dims[0] as usize) * (self.dims[1] as usize) * (self.dims[2] as usize)
    }

    /// Interpolates physical FE surface nodal temperatures `node_temps_k` [K] onto the 3D grid in
    /// lattice units `T_lat = 1 + (T - t0) / t_span` and returns `(command_line, f32_payload)`
    /// ready for `omp-lbm` (`TWALL_FIELD`).
    pub fn build_twall_field_cmd(&self, node_temps_k: &[f64], t0: f64, t_span: f64) -> (String, Vec<f32>) {
        let n_bins = self.n_bins();
        let inv_span = 1.0 / t_span.max(1.0e-12);
        let mut bin_t = vec![t0; n_bins];
        for (b, entries) in self.bin_nodes.iter().enumerate() {
            if entries.is_empty() {
                continue;
            }
            let mut sum_t = 0.0;
            for &(ni, w) in entries {
                let tk = node_temps_k.get(ni).copied().filter(|x| x.is_finite()).unwrap_or(t0);
                sum_t += w * tk;
            }
            bin_t[b] = sum_t;
        }
        let mut vals = Vec::with_capacity(n_bins);
        for b in 0..n_bins {
            let tk = bin_t[self.nearest_populated[b]];
            vals.push((1.0 + (tk - t0) * inv_span) as f32);
        }
        let cmd = format!(
            "TWALL_FIELD {} {} {} {} {:e} {:e} {:e} {:e}",
            self.obj_id,
            self.dims[0],
            self.dims[1],
            self.dims[2],
            self.origin_lat[0],
            self.origin_lat[1],
            self.origin_lat[2],
            self.grid_dx_lat,
        );
        (cmd, vals)
    }

    /// Decodes a `@@OMP QFIELD` binary payload (mean per-step lattice heat per bin) into physical
    /// per-bin power [W], conservatively distributed nodal power `last_q_nodes_w` [W], and local
    /// convective heat flux `last_q_flux_w_m2` [W/m²]. Returns total heat rate `Σ Q_bin` [W].
    ///
    /// Conversion matches `@@OMP F` identically:
    /// `Q_bin [W] = q_lat * rho * cp * t_span * dx^3 * depth / dt_lbm` (where `depth = 1.0` in 3D,
    /// `span / dx` in 2D).
    #[allow(clippy::too_many_arguments)]
    pub fn unpack_qfield(
        &mut self,
        raw_bytes: &[u8],
        rho: f64,
        cp: f64,
        t_span: f64,
        dx: f64,
        depth: f64,
        dt_lbm: f64,
    ) -> f64 {
        let n_bins = self.n_bins();
        let n_nodes = self.node_ids.len();
        self.last_q_bins_w.resize(n_bins, 0.0);
        self.last_q_bins_w.fill(0.0);
        self.last_q_nodes_w.resize(n_nodes, 0.0);
        self.last_q_nodes_w.fill(0.0);
        self.last_q_flux_w_m2.resize(n_nodes, 0.0);
        self.last_q_flux_w_m2.fill(0.0);

        let scale_w = rho * cp * t_span * dx * dx * dx * depth / dt_lbm.max(1.0e-30);
        let mut q_total = 0.0_f64;
        for (b, chunk) in raw_bytes.chunks_exact(4).take(n_bins).enumerate() {
            let q_lat = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
            if !q_lat.is_finite() {
                continue;
            }
            let qw = q_lat * scale_w;
            self.last_q_bins_w[b] = qw;
            q_total += qw;
            let target_bin = self.nearest_populated[b];
            for &(ni, w) in &self.bin_nodes[target_bin] {
                self.last_q_nodes_w[ni] += qw * w;
            }
        }
        for ni in 0..n_nodes {
            let a = self.node_area[ni];
            self.last_q_flux_w_m2[ni] = if a > 1.0e-30 { self.last_q_nodes_w[ni] / a } else { 0.0 };
        }
        q_total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cht_field_roundtrip_interpolation_and_exact_flux_conservation() {
        let node_ids = vec![10, 11, 12, 13];
        let pos = vec![
            [0.05, 0.05, 0.05],
            [0.15, 0.05, 0.05],
            [0.25, 0.05, 0.05],
            [0.35, 0.05, 0.05],
        ];
        let area = vec![0.01, 0.02, 0.02, 0.01];
        let mut cpl =
            ChtFieldCoupler::from_surface_nodes(3, None, node_ids, pos, area, [0.0; 3], 0.05, 8).expect("coupler");

        let temps = [300.0, 320.0, 340.0, 360.0];
        let (cmd, vals) = cpl.build_twall_field_cmd(&temps, 300.0, 50.0);
        assert!(cmd.starts_with("TWALL_FIELD 3 "));
        assert_eq!(vals.len(), cpl.n_bins());
        // Min/max lattice temperature bounded by [1.0, 2.2]
        let tmin = vals.iter().copied().fold(f32::INFINITY, f32::min);
        let tmax = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!((tmin - 1.0).abs() < 1e-5);
        assert!((tmax - 2.2).abs() < 1e-5);

        // Synthetic QFIELD payload with arbitrary non-zero heat across all bins (including empty ones)
        let mut raw = Vec::with_capacity(cpl.n_bins() * 4);
        let mut expected_lat = 0.0_f64;
        for b in 0..cpl.n_bins() {
            let q = 0.01 * ((b + 1) as f32);
            expected_lat += q as f64;
            raw.extend_from_slice(&q.to_le_bytes());
        }
        let q_tot = cpl.unpack_qfield(&raw, 1.2, 1005.0, 50.0, 0.05, 1.0, 0.001);
        let sum_bins: f64 = cpl.last_q_bins_w.iter().sum();
        let sum_nodes: f64 = cpl.last_q_nodes_w.iter().sum();
        let expected_w = expected_lat * 1.2 * 1005.0 * 50.0 * 0.05_f64.powi(3) / 0.001;
        assert!((q_tot - expected_w).abs() < 1e-6 * expected_w.abs());
        assert!((sum_bins - q_tot).abs() < 1e-12 * q_tot.abs());
        assert!((sum_nodes - q_tot).abs() < 1e-11 * q_tot.abs());
    }
}
