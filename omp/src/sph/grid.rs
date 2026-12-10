//! O(N) uniform-grid spatial hash neighbor search with counting sort for 2D (3x3 stencil)
//! and 3D (3x3x3 stencil) SPH particle sets.
//!
//! Static boundary particles are indexed once in a dedicated static grid, while dynamic fluid
//! and moving-body boundary particles are re-indexed each substep with zero heap reallocations
//! once warmed up (Teschner et al. 2003, VMV).

#[derive(Clone, Debug, Default)]
pub struct SpatialGrid {
    dim3: bool,
    inv_cell: f64,
    mask: usize,
    offsets: Vec<u32>,
    counts: Vec<u32>,
    part_cell: Vec<[i32; 3]>,
    part_bucket: Vec<u32>,
    sorted_id: Vec<u32>,
    sorted_cell: Vec<[i32; 3]>,
}

impl SpatialGrid {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn cell_of(pos: [f64; 3], inv_cell: f64, dim3: bool) -> [i32; 3] {
        let ix = (pos[0] * inv_cell).floor().clamp(-1.0e9, 1.0e9) as i32;
        let iy = (pos[1] * inv_cell).floor().clamp(-1.0e9, 1.0e9) as i32;
        let iz = if dim3 {
            (pos[2] * inv_cell).floor().clamp(-1.0e9, 1.0e9) as i32
        } else {
            0
        };
        [ix, iy, iz]
    }

    #[inline]
    fn hash_cell(c: [i32; 3], mask: usize) -> usize {
        let h = (c[0] as u32)
            .wrapping_mul(73_856_093)
            ^ (c[1] as u32).wrapping_mul(19_349_663)
            ^ (c[2] as u32).wrapping_mul(83_492_791);
        (h as usize) & mask
    }

    /// Rebuild the spatial hash over `pos` using cell width `cell_size` (typically `R = 2h`).
    pub fn build(&mut self, pos: &[[f64; 3]], cell_size: f64, dim3: bool) {
        self.dim3 = dim3;
        let cell_size = cell_size.max(1e-12);
        self.inv_cell = 1.0 / cell_size;
        let n = pos.len();
        if n == 0 {
            self.sorted_id.clear();
            self.sorted_cell.clear();
            self.offsets.clear();
            self.mask = 0;
            return;
        }

        let table_size = (2 * n).next_power_of_two().max(64);
        self.mask = table_size - 1;

        self.counts.resize(table_size, 0);
        self.counts.fill(0);
        self.offsets.resize(table_size + 1, 0);
        self.part_cell.resize(n, [0; 3]);
        self.part_bucket.resize(n, 0);
        self.sorted_id.resize(n, 0);
        self.sorted_cell.resize(n, [0; 3]);

        // Pass 1: cell coords & bucket counts.
        for (i, &p) in pos.iter().enumerate() {
            let c = Self::cell_of(p, self.inv_cell, dim3);
            let b = Self::hash_cell(c, self.mask);
            self.part_cell[i] = c;
            self.part_bucket[i] = b as u32;
            self.counts[b] += 1;
        }

        // Pass 2: exclusive prefix sum into offsets, keeping counts as cursor.
        let mut acc = 0u32;
        for b in 0..table_size {
            self.offsets[b] = acc;
            acc += self.counts[b];
            self.counts[b] = self.offsets[b];
        }
        self.offsets[table_size] = acc;

        // Pass 3: counting-sort scatter into cache-contiguous sorted arrays.
        for i in 0..n {
            let b = self.part_bucket[i] as usize;
            let dst = self.counts[b] as usize;
            self.counts[b] = (dst + 1) as u32;
            self.sorted_id[dst] = i as u32;
            self.sorted_cell[dst] = self.part_cell[i];
        }
    }

    pub fn is_empty(&self) -> bool {
        self.sorted_id.is_empty()
    }

    /// Visit every particle `j` within `r^2 < r_sup2` of query point `q`.
    /// Passes `(j, r_vec = q - pos[j], r2)` to `f`.
    #[inline]
    pub fn for_each_neighbor<F>(&self, pos: &[[f64; 3]], q: [f64; 3], r_sup2: f64, mut f: F)
    where
        F: FnMut(usize, [f64; 3], f64),
    {
        if self.sorted_id.is_empty() {
            return;
        }
        let c = Self::cell_of(q, self.inv_cell, self.dim3);
        let z_range = if self.dim3 { -1..=1 } else { 0..=0 };

        for dz in z_range {
            let nz = c[2] + dz;
            for dy in -1..=1 {
                let ny = c[1] + dy;
                for dx in -1..=1 {
                    let nc = [c[0] + dx, ny, nz];
                    let b = Self::hash_cell(nc, self.mask);
                    let start = self.offsets[b] as usize;
                    let end = self.offsets[b + 1] as usize;
                    for slot in start..end {
                        if self.sorted_cell[slot] != nc {
                            continue;
                        }
                        let j = self.sorted_id[slot] as usize;
                        let pj = pos[j];
                        let rx = q[0] - pj[0];
                        let ry = q[1] - pj[1];
                        let rz = if self.dim3 { q[2] - pj[2] } else { 0.0 };
                        let r2 = rx * rx + ry * ry + rz * rz;
                        if r2 < r_sup2 {
                            f(j, [rx, ry, rz], r2);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_hash_matches_bruteforce_2d_and_3d() {
        for &dim3 in &[false, true] {
            let mut pts = Vec::new();
            let mut seed = 0x1234_5678_9abc_def0u64;
            let mut next_f64 = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((seed >> 11) as f64) / ((1u64 << 53) as f64);
                -1.2 + 2.4 * u
            };
            for _ in 0..350 {
                let x = next_f64();
                let y = next_f64();
                let z = if dim3 { next_f64() } else { 0.0 };
                pts.push([x, y, z]);
            }
            let r_sup = 0.25;
            let r_sup2 = r_sup * r_sup;
            let mut grid = SpatialGrid::new();
            grid.build(&pts, r_sup, dim3);

            for (i, &q) in pts.iter().enumerate() {
                let mut got = Vec::new();
                grid.for_each_neighbor(&pts, q, r_sup2, |j, _, _| got.push(j));
                got.sort_unstable();

                let mut expected = Vec::new();
                for (j, &p) in pts.iter().enumerate() {
                    let dx = q[0] - p[0];
                    let dy = q[1] - p[1];
                    let dz = if dim3 { q[2] - p[2] } else { 0.0 };
                    if dx * dx + dy * dy + dz * dz < r_sup2 {
                        expected.push(j);
                    }
                }
                assert_eq!(got, expected, "mismatch at i={i}, dim3={dim3}");
            }
        }
    }
}
