//! Probe sampling stencils (nearest cell or bilinear / trilinear) and `VFORCE` volume-force accumulator sets.

use std::collections::BTreeMap;

/// Maps protocol cell coordinates `(x, y, z)` (cell `i` spans `[i, i+1)`) to the nearest
/// clamped cell index `(cz * ny + cy) * nx + cx`.
#[inline]
pub fn nearest_cell(x: f32, y: f32, z: f32, nx: u32, ny: u32, nz: u32) -> usize {
    let clamp_axis = |v: f32, limit: u32| -> usize {
        let f = (v as f64).floor();
        if f < 0.0 {
            0
        } else if f >= limit as f64 {
            (limit - 1) as usize
        } else {
            f as usize
        }
    };
    let cx = clamp_axis(x, nx);
    let cy = clamp_axis(y, ny);
    let cz = if nz == 1 { 0 } else { clamp_axis(z, nz) };
    (cz * (ny as usize) + cy) * (nx as usize) + cx
}

/// Samples `(rho, ux, uy, uz, T)` at each probe point (with `T = 1.0` in non-thermal mode).
pub fn sample_probes(probes: &[[f32; 3]], nx: u32, ny: u32, nz: u32, rho: &[f32], u: &[f32]) -> Vec<[f32; 5]> {
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    probes
        .iter()
        .map(|&[px, py, pz]| {
            let c = nearest_cell(px, py, pz, nx, ny, nz);
            [rho[c], u[c], u[n_cells + c], u[2 * n_cells + c], 1.0_f32]
        })
        .collect()
}

/// Number of cells in a probe sampling stencil (the 2 x 2 x 2 cells around the point; 4 used in 2D).
pub const PROBE_STENCIL: usize = 8;

/// Unused stencil entry.
pub const PROBE_NONE: u32 = u32::MAX;

/// Sampling stencil of one probe point: `PROBE_STENCIL` global cell indices with geometric weights.
///
/// Entry 0 is always the cell that contains the point (the nearest-cell sample of [`nearest_cell`]). With `linear`
/// the other entries are the remaining cells of the bilinear (2D) / trilinear (3D) stencil about the cell centers
/// `i + 1/2`; a point exactly at a cell center has the single entry of weight 1. Cells beyond a non-periodic box
/// face are left out (wrapped across periodic faces); unused entries hold [`PROBE_NONE`] and weight 0. The weights
/// are renormalized when the stencil is evaluated, after the entries that are not fluid have been left out.
pub fn probe_stencil(
    p: [f32; 3],
    nx: u32,
    ny: u32,
    nz: u32,
    periodic: [bool; 3],
    linear: bool,
) -> ([u32; PROBE_STENCIL], [f32; PROBE_STENCIL]) {
    let dims = [nx, ny, nz];
    let n_axes = if nz == 1 { 2 } else { 3 };
    let contain = |v: f32, n: u32| -> i64 {
        let f = (v as f64).floor();
        if f < 0.0 { 0 } else if f >= n as f64 { n as i64 - 1 } else { f as i64 }
    };
    // per axis: (index, weight) with the containing index first
    let mut axes: [Vec<(u32, f64)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for a in 0..3 {
        if a >= n_axes {
            axes[a].push((0, 1.0));
            continue;
        }
        let n = dims[a] as i64;
        let c = contain(p[a], dims[a]);
        let mut list: Vec<(i64, f64)> = vec![(c, 0.0)];
        if linear {
            let s = p[a] as f64 - 0.5;
            let i0 = s.floor();
            let f = s - i0;
            for (i, w) in [(i0 as i64, 1.0 - f), (i0 as i64 + 1, f)] {
                if w <= 0.0 {
                    continue;
                }
                let idx = if (0..n).contains(&i) {
                    i
                } else if periodic[a] {
                    i.rem_euclid(n)
                } else {
                    continue;
                };
                if let Some(e) = list.iter_mut().find(|e| e.0 == idx) {
                    e.1 += w;
                } else {
                    list.push((idx, w));
                }
            }
            if list.iter().all(|e| e.1 <= 0.0) {
                list[0].1 = 1.0;
            }
        } else {
            list[0].1 = 1.0;
        }
        axes[a] = list.into_iter().map(|(i, w)| (i as u32, w)).collect();
    }
    let mut cells = [PROBE_NONE; PROBE_STENCIL];
    let mut weights = [0.0_f32; PROBE_STENCIL];
    let mut k = 0;
    for (iz, &(z, wz)) in axes[2].iter().enumerate() {
        for (iy, &(y, wy)) in axes[1].iter().enumerate() {
            for (ix, &(x, wx)) in axes[0].iter().enumerate() {
                let w = wx * wy * wz;
                let first = ix == 0 && iy == 0 && iz == 0;
                if (first || w > 0.0) && k < PROBE_STENCIL {
                    cells[k] = (z * ny + y) * nx + x;
                    weights[k] = w as f32;
                    k += 1;
                }
            }
        }
    }
    (cells, weights)
}

/// Stencils of all probes, flattened (`PROBE_STENCIL` entries per probe).
pub fn probe_stencils(
    probes: &[[f32; 3]],
    nx: u32,
    ny: u32,
    nz: u32,
    periodic: [bool; 3],
    linear: bool,
) -> (Vec<u32>, Vec<f32>) {
    let mut cells = Vec::with_capacity(probes.len() * PROBE_STENCIL);
    let mut weights = Vec::with_capacity(probes.len() * PROBE_STENCIL);
    for &p in probes {
        let (c, w) = probe_stencil(p, nx, ny, nz, periodic, linear);
        cells.extend_from_slice(&c);
        weights.extend_from_slice(&w);
    }
    (cells, weights)
}

/// Floats per probe of a gathered stencil for `stride` output channels: for each of the `PROBE_STENCIL` entries
/// its `stride` values and its state (0: not gathered, 1: fluid, 2: left out, i.e. solid or free-surface gas).
#[inline]
pub const fn probe_gather_len(stride: usize) -> usize {
    PROBE_STENCIL * (stride + 1)
}

/// Copies into `acc` the stencil entries that one sub-domain gathered (state != 0).
pub fn merge_probe_gather(acc: &mut [f32], part: &[f32], stride: usize) {
    for e in 0..PROBE_STENCIL {
        let b = e * (stride + 1);
        if part[b + stride] != 0.0 {
            acc[b..b + stride + 1].copy_from_slice(&part[b..b + stride + 1]);
        }
    }
}

/// Probe values from a gathered stencil `g` and its weights `w`: the weighted mean over the fluid entries
/// (weights renormalized), or the values of entry 0 (the containing cell) when it is left out or no weight remains.
/// Every probe path (single-domain, multi-domain, host) ends here, so all return the same bits for the same cells.
pub fn finish_probe_gather(g: &[f32], w: &[f32], stride: usize) -> Vec<f32> {
    let mut num = vec![0.0_f32; stride];
    let mut den = 0.0_f32;
    for e in 0..PROBE_STENCIL {
        let b = e * (stride + 1);
        if g[b + stride] == 1.0 && w[e] > 0.0 {
            for (n, v) in num.iter_mut().zip(&g[b..b + stride]) {
                *n += w[e] * v;
            }
            den += w[e];
        }
    }
    if g[stride] != 1.0 || den <= 0.0 { g[..stride].to_vec() } else { num.iter().map(|v| v / den).collect() }
}

/// Stored per-cell volume force contributions for one `VFORCE` set id.
#[derive(Clone, Debug, Default)]
pub struct VForceSet {
    pub cells: Vec<usize>,
    pub forces: Vec<[f32; 3]>,
}

impl VForceSet {
    /// Builds a `VForceSet` by summing all `(x, y, z, fx, fy, fz)` records falling into the same cell.
    pub fn from_payload(payload: &[f32], nx: u32, ny: u32, nz: u32) -> Self {
        let mut acc: BTreeMap<usize, [f32; 3]> = BTreeMap::new();
        for chunk in payload.chunks_exact(6) {
            let c = nearest_cell(chunk[0], chunk[1], chunk[2], nx, ny, nz);
            let entry = acc.entry(c).or_insert([0.0; 3]);
            entry[0] += chunk[3];
            entry[1] += chunk[4];
            if nz > 1 {
                entry[2] += chunk[5];
            }
        }
        let mut cells = Vec::with_capacity(acc.len());
        let mut forces = Vec::with_capacity(acc.len());
        for (c, f) in acc {
            cells.push(c);
            forces.push(f);
        }
        Self { cells, forces }
    }

    /// Subtracts this set's stored forces from an SoA `f_field` (`3 * n_cells`).
    pub fn subtract_from(&self, f_field: &mut [f32], n_cells: usize) {
        for (&c, &f) in self.cells.iter().zip(self.forces.iter()) {
            f_field[c] -= f[0];
            f_field[n_cells + c] -= f[1];
            f_field[2 * n_cells + c] -= f[2];
        }
    }

    /// Adds this set's stored forces into an SoA `f_field` (`3 * n_cells`).
    pub fn add_to(&self, f_field: &mut [f32], n_cells: usize) {
        for (&c, &f) in self.cells.iter().zip(self.forces.iter()) {
            f_field[c] += f[0];
            f_field[n_cells + c] += f[1];
            f_field[2 * n_cells + c] += f[2];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_cell_clamps_and_collapses_2d() {
        assert_eq!(nearest_cell(-1.2, 0.4, 9.0, 8, 4, 1), 0);
        assert_eq!(nearest_cell(100.0, 3.9, 5.0, 8, 4, 1), 3 * 8 + 7);
        assert_eq!(nearest_cell(2.5, 1.5, 2.5, 8, 4, 4), (2 * 4 + 1) * 8 + 2);
    }

    #[test]
    fn vforce_accumulates_and_diffs_soa() {
        let payload = [1.2_f32, 0.5, 0.5, 0.1, 0.2, 0.3, 1.8, 0.9, 0.5, 0.4, -0.1, 0.0];
        let set = VForceSet::from_payload(&payload, 4, 4, 1);
        assert_eq!(set.cells, vec![1]);
        assert!((set.forces[0][0] - 0.5).abs() < 1e-6);
        assert!((set.forces[0][1] - 0.1).abs() < 1e-6);
        assert!(set.forces[0][2].abs() < 1e-6);

        let set_3d = VForceSet::from_payload(&payload, 4, 4, 2);
        assert_eq!(set_3d.cells, vec![1]);
        assert!((set_3d.forces[0][2] - 0.3).abs() < 1e-6);

        let n_cells = 16;
        let mut f_field = vec![0.0_f32; 3 * n_cells];
        set.add_to(&mut f_field, n_cells);
        assert!((f_field[1] - 0.5).abs() < 1e-6);
        set.subtract_from(&mut f_field, n_cells);
        assert!(f_field.iter().all(|&v| v.abs() < 1e-7));
    }
    #[test]
    fn probe_stencil_cell_center_nearest_and_bilinear() {
        let per = [false, false, false];
        // a cell center: one entry of weight 1, in both modes
        let (c, w) = probe_stencil([2.5, 1.5, 0.5], 8, 4, 1, per, true);
        assert_eq!((c[0], w[0]), (8 + 2, 1.0));
        assert!(c[1..].iter().all(|&x| x == PROBE_NONE));
        // nearest: the containing cell only
        let (c, w) = probe_stencil([2.9, 1.2, 0.5], 8, 4, 1, per, false);
        assert_eq!((c[0], w[0]), (8 + 2, 1.0));
        assert_eq!(c[1], PROBE_NONE);
        // bilinear: containing cell first, weights sum to 1
        let (c, w) = probe_stencil([2.75, 1.25, 0.5], 8, 4, 1, per, true);
        assert_eq!(c[0], 8 + 2);
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((w[0] - 0.75 * 0.75).abs() < 1e-6);
        assert_eq!(c.iter().filter(|&&x| x != PROBE_NONE).count(), 4);
        // beyond a closed face: dropped; across a periodic face: wrapped
        let (c, _) = probe_stencil([0.2, 1.5, 0.5], 8, 4, 1, per, true);
        assert_eq!(c.iter().filter(|&&x| x != PROBE_NONE).count(), 1);
        let (c, w) = probe_stencil([0.2, 1.5, 0.5], 8, 4, 1, [true, false, false], true);
        assert_eq!(c[1], 8 + 7);
        assert!((w[1] - 0.3).abs() < 1e-6);
        // trilinear
        let (c, w) = probe_stencil([2.6, 1.7, 3.1], 8, 4, 6, per, true);
        assert_eq!(c.iter().filter(|&&x| x != PROBE_NONE).count(), 8);
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn probe_gathers_merge_and_fall_back_to_containing_cell() {
        let stride = 2;
        let mut w = [0.0_f32; PROBE_STENCIL];
        w[0] = 0.25;
        w[1] = 0.5;
        w[2] = 0.25;
        // entry 0 and 2 gathered by one part, entry 1 (solid) by another
        let mut acc = vec![0.0_f32; probe_gather_len(stride)];
        let mut a = vec![0.0_f32; probe_gather_len(stride)];
        a[..3].copy_from_slice(&[1.0, 2.0, 1.0]);
        a[6..9].copy_from_slice(&[3.0, 6.0, 1.0]);
        let mut b = vec![0.0_f32; probe_gather_len(stride)];
        b[3..6].copy_from_slice(&[9.0, 9.0, 2.0]);
        merge_probe_gather(&mut acc, &a, stride);
        merge_probe_gather(&mut acc, &b, stride);
        // renormalized over entries 0 and 2: (0.25 * 1 + 0.25 * 3) / 0.5 = 2, (0.25 * 2 + 0.25 * 6) / 0.5 = 4
        assert_eq!(finish_probe_gather(&acc, &w, stride), vec![2.0, 4.0]);
        // containing cell left out: its own values
        acc[2] = 2.0;
        assert_eq!(finish_probe_gather(&acc, &w, stride), vec![1.0, 2.0]);
        // a single entry of weight 1 returns the cell value exactly
        let mut one = vec![0.0_f32; probe_gather_len(stride)];
        one[..3].copy_from_slice(&[0.1, 0.7, 1.0]);
        let mut w1 = [0.0_f32; PROBE_STENCIL];
        w1[0] = 1.0;
        assert_eq!(finish_probe_gather(&one, &w1, stride), vec![0.1, 0.7]);
    }
}
