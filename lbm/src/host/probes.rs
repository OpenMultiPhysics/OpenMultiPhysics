//! Nearest-cell probe coordinates and `VFORCE` volume-force accumulator sets.

use std::collections::BTreeMap;

/// Maps protocol cell coordinates `(x, y, z)` (cell `i` spans `[i, i+1)`) to the nearest
/// clamped cell index `(cz * ny + cy) * nx + cx` (`omp/cfd/omp_fluidx3d.cpp:1535`).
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
pub fn sample_probes(
    probes: &[[f32; 3]],
    nx: u32,
    ny: u32,
    nz: u32,
    rho: &[f32],
    u: &[f32],
) -> Vec<[f32; 5]> {
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    probes
        .iter()
        .map(|&[px, py, pz]| {
            let c = nearest_cell(px, py, pz, nx, ny, nz);
            [rho[c], u[c], u[n_cells + c], u[2 * n_cells + c], 1.0_f32]
        })
        .collect()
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
}
