//! O(N) uniform-grid spatial neighbor search for 2D and 3D SPH particle sets.
//!
//! Uses a bounded dense 2D/3D cell array (zero hash collisions and contiguous X-row stencil
//! reads) whenever the active particle bounding box fits within a compact cell budget, and
//! seamlessly falls back to a packed `u64` spatial hash (Teschner et al. 2003, VMV) with
//! cache-friendly power-of-two table sizing (`max(n / 4, 64)` in 3D) for unbounded splashes.
//! All buffers are retained and reused across substeps with zero heap allocations after warmup.

#[derive(Clone, Debug, Default)]
pub struct SpatialGrid {
    dim3: bool,
    cell_size: f64,
    inv_cell: f64,

    // Bounded dense grid mode
    dense: bool,
    c_min: [i32; 3],
    c_max: [i32; 3],
    dims: [usize; 3],

    // Open-hash fallback mode
    mask: usize,
    use_u64_key: bool,
    offsets: Vec<u32>,
    counts: Vec<u32>,
    part_cell: Vec<[i32; 3]>,
    part_bucket: Vec<u32>,
    sorted_id: Vec<u32>,
    sorted_key: Vec<u64>,
    sorted_cell: Vec<[i32; 3]>,
}

const KEY_BOUND: i32 = 1_048_575;
const KEY_BIAS: i32 = 1_048_576;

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
    fn pack_cell(c: [i32; 3]) -> u64 {
        let ux = (c[0] + KEY_BIAS) as u64;
        let uy = (c[1] + KEY_BIAS) as u64;
        let uz = (c[2] + KEY_BIAS) as u64;
        ux | (uy << 21) | (uz << 42)
    }

    #[inline]
    fn in_key_bounds(c: [i32; 3], dim3: bool) -> bool {
        c[0].abs() <= KEY_BOUND && c[1].abs() <= KEY_BOUND && (!dim3 || c[2].abs() <= KEY_BOUND)
    }

    #[inline]
    fn hash_cell(c: [i32; 3], mask: usize) -> usize {
        let h = (c[0] as u32)
            .wrapping_mul(73_856_093)
            ^ (c[1] as u32).wrapping_mul(19_349_663)
            ^ (c[2] as u32).wrapping_mul(83_492_791);
        (h as usize) & mask
    }

    /// Rebuild the spatial index over `pos` using cell width `cell_size` (typically `R = 2h`).
    pub fn build(&mut self, pos: &[[f64; 3]], cell_size: f64, dim3: bool) {
        self.dim3 = dim3;
        let cell_size = cell_size.max(1e-12);
        self.cell_size = cell_size;
        self.inv_cell = 1.0 / cell_size;
        let n = pos.len();
        if n == 0 {
            self.sorted_id.clear();
            self.sorted_key.clear();
            self.sorted_cell.clear();
            self.offsets.clear();
            self.dense = false;
            self.mask = 0;
            return;
        }

        self.part_cell.resize(n, [0; 3]);
        self.part_bucket.resize(n, 0);
        self.sorted_id.resize(n, 0);

        let mut c_min = [i32::MAX; 3];
        let mut c_max = [i32::MIN; 3];
        let mut all_finite = true;
        for (i, &p) in pos.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || (dim3 && !p[2].is_finite()) {
                all_finite = false;
            }
            let c = Self::cell_of(p, self.inv_cell, dim3);
            self.part_cell[i] = c;
            c_min[0] = c_min[0].min(c[0]);
            c_max[0] = c_max[0].max(c[0]);
            c_min[1] = c_min[1].min(c[1]);
            c_max[1] = c_max[1].max(c[1]);
            if dim3 {
                c_min[2] = c_min[2].min(c[2]);
                c_max[2] = c_max[2].max(c[2]);
            } else {
                c_min[2] = 0;
                c_max[2] = 0;
            }
        }

        let nx = (c_max[0] as i64) - (c_min[0] as i64) + 1;
        let ny = (c_max[1] as i64) - (c_min[1] as i64) + 1;
        let nz = if dim3 {
            (c_max[2] as i64) - (c_min[2] as i64) + 1
        } else {
            1
        };
        let max_dense = (8 * n).max(4096).min(4_000_000) as i64;
        let use_dense = all_finite
            && nx > 0
            && ny > 0
            && nz > 0
            && nx
                .checked_mul(ny)
                .and_then(|v| v.checked_mul(nz))
                .is_some_and(|tot| tot <= max_dense);

        if use_dense {
            self.dense = true;
            self.c_min = c_min;
            self.c_max = c_max;
            let nx_u = nx as usize;
            let ny_u = ny as usize;
            let nz_u = nz as usize;
            self.dims = [nx_u, ny_u, nz_u];
            let table_size = nx_u * ny_u * nz_u;

            self.counts.resize(table_size, 0);
            self.counts.fill(0);
            self.offsets.resize(table_size + 1, 0);

            for i in 0..n {
                let c = self.part_cell[i];
                let bx = (c[0] - c_min[0]) as usize;
                let by = (c[1] - c_min[1]) as usize;
                let bz = if dim3 { (c[2] - c_min[2]) as usize } else { 0 };
                let b = (bz * ny_u + by) * nx_u + bx;
                self.part_bucket[i] = b as u32;
                self.counts[b] += 1;
            }

            let mut acc = 0u32;
            for b in 0..table_size {
                self.offsets[b] = acc;
                acc += self.counts[b];
                self.counts[b] = self.offsets[b];
            }
            self.offsets[table_size] = acc;

            for i in 0..n {
                let b = self.part_bucket[i] as usize;
                let dst = self.counts[b] as usize;
                self.counts[b] = (dst + 1) as u32;
                self.sorted_id[dst] = i as u32;
            }
        } else {
            self.dense = false;
            let raw_sz = if dim3 { (n / 4).max(64) } else { (n / 2).max(64) };
            let table_size = raw_sz.next_power_of_two();
            self.mask = table_size - 1;
            let use_u64 = Self::in_key_bounds(c_min, dim3) && Self::in_key_bounds(c_max, dim3);
            self.use_u64_key = use_u64;

            self.counts.resize(table_size, 0);
            self.counts.fill(0);
            self.offsets.resize(table_size + 1, 0);
            if use_u64 {
                self.sorted_key.resize(n, 0);
            } else {
                self.sorted_cell.resize(n, [0; 3]);
            }

            for i in 0..n {
                let c = self.part_cell[i];
                let b = Self::hash_cell(c, self.mask);
                self.part_bucket[i] = b as u32;
                self.counts[b] += 1;
            }

            let mut acc = 0u32;
            for b in 0..table_size {
                self.offsets[b] = acc;
                acc += self.counts[b];
                self.counts[b] = self.offsets[b];
            }
            self.offsets[table_size] = acc;

            for i in 0..n {
                let b = self.part_bucket[i] as usize;
                let dst = self.counts[b] as usize;
                self.counts[b] = (dst + 1) as u32;
                self.sorted_id[dst] = i as u32;
                if use_u64 {
                    self.sorted_key[dst] = Self::pack_cell(self.part_cell[i]);
                } else {
                    self.sorted_cell[dst] = self.part_cell[i];
                }
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.sorted_id.is_empty()
    }

    /// Visit every particle `j` within `r^2 < r_sup2` of query point `q`.
    /// Passes `(j, r_vec = q - pos[j], r2)` to `f`.
    #[inline]
    pub fn for_each_neighbor<F>(&self, pos: &[[f64; 3]], q: [f64; 3], r_sup2: f64, f: F)
    where
        F: FnMut(usize, [f64; 3], f64),
    {
        if self.dim3 {
            self.for_each_neighbor_dim::<true, F>(pos, q, r_sup2, f);
        } else {
            self.for_each_neighbor_dim::<false, F>(pos, q, r_sup2, f);
        }
    }

    #[inline]
    fn for_each_neighbor_dim<const DIM3: bool, F>(
        &self,
        pos: &[[f64; 3]],
        q: [f64; 3],
        r_sup2: f64,
        mut f: F,
    ) where
        F: FnMut(usize, [f64; 3], f64),
    {
        if self.sorted_id.is_empty() || r_sup2 <= 0.0 {
            return;
        }
        if !q[0].is_finite() || !q[1].is_finite() || (DIM3 && !q[2].is_finite()) {
            return;
        }
        let c = Self::cell_of(q, self.inv_cell, DIM3);
        let c_lo = [c[0] - 1, c[1] - 1, if DIM3 { c[2] - 1 } else { 0 }];
        let c_hi = [c[0] + 1, c[1] + 1, if DIM3 { c[2] + 1 } else { 0 }];
        self.scan_cell_box::<DIM3, F>(pos, q, r_sup2, c_lo, c_hi, &mut f);
    }

    /// Visit every particle `j` within `radius` (`r^2 < radius^2`) of `q`, supporting radii
    /// larger than `cell_size` (e.g., scaled flow probes) without falling back to an `O(N)` scan.
    #[inline]
    pub fn for_each_neighbor_radius<F>(
        &self,
        pos: &[[f64; 3]],
        q: [f64; 3],
        radius: f64,
        mut f: F,
    ) where
        F: FnMut(usize, [f64; 3], f64),
    {
        if self.sorted_id.is_empty() || radius <= 0.0 || !radius.is_finite() {
            return;
        }
        let r2_lim = radius * radius;
        if radius <= self.cell_size * (1.0 + 1e-12) {
            self.for_each_neighbor(pos, q, r2_lim, f);
            return;
        }
        if self.dim3 {
            self.for_each_neighbor_radius_dim::<true, F>(pos, q, radius, r2_lim, &mut f);
        } else {
            self.for_each_neighbor_radius_dim::<false, F>(pos, q, radius, r2_lim, &mut f);
        }
    }

    fn for_each_neighbor_radius_dim<const DIM3: bool, F>(
        &self,
        pos: &[[f64; 3]],
        q: [f64; 3],
        radius: f64,
        r2_lim: f64,
        f: &mut F,
    ) where
        F: FnMut(usize, [f64; 3], f64),
    {
        if !q[0].is_finite() || !q[1].is_finite() || (DIM3 && !q[2].is_finite()) {
            return;
        }
        let r_pad = radius * (1.0 + 1e-9);
        let c_lo = Self::cell_of([q[0] - r_pad, q[1] - r_pad, q[2] - r_pad], self.inv_cell, DIM3);
        let c_hi = Self::cell_of([q[0] + r_pad, q[1] + r_pad, q[2] + r_pad], self.inv_cell, DIM3);
        let sx = (c_hi[0] as i64 - c_lo[0] as i64 + 1).max(0) as usize;
        let sy = (c_hi[1] as i64 - c_lo[1] as i64 + 1).max(0) as usize;
        let sz = if DIM3 {
            (c_hi[2] as i64 - c_lo[2] as i64 + 1).max(0) as usize
        } else {
            1
        };
        let n_cells = sx.saturating_mul(sy).saturating_mul(sz);
        if n_cells > pos.len().max(256) {
            for (j, &pj) in pos.iter().enumerate() {
                let rx = q[0] - pj[0];
                let ry = q[1] - pj[1];
                let rz = if DIM3 { q[2] - pj[2] } else { 0.0 };
                let r2 = rx * rx + ry * ry + rz * rz;
                if r2 < r2_lim {
                    f(j, [rx, ry, rz], r2);
                }
            }
            return;
        }
        self.scan_cell_box::<DIM3, F>(pos, q, r2_lim, c_lo, c_hi, f);
    }

    #[inline]
    fn scan_cell_box<const DIM3: bool, F>(
        &self,
        pos: &[[f64; 3]],
        q: [f64; 3],
        r2_lim: f64,
        c_lo: [i32; 3],
        c_hi: [i32; 3],
        f: &mut F,
    ) where
        F: FnMut(usize, [f64; 3], f64),
    {
        if self.dense {
            let x0 = c_lo[0].max(self.c_min[0]);
            let x1 = c_hi[0].min(self.c_max[0]);
            if x0 > x1 {
                return;
            }
            let y0 = c_lo[1].max(self.c_min[1]);
            let y1 = c_hi[1].min(self.c_max[1]);
            if y0 > y1 {
                return;
            }
            let (z0, z1) = if DIM3 {
                let a = c_lo[2].max(self.c_min[2]);
                let b = c_hi[2].min(self.c_max[2]);
                if a > b {
                    return;
                }
                (a, b)
            } else {
                (0, 0)
            };
            let nx = self.dims[0];
            let ny = self.dims[1];
            let bx0 = (x0 - self.c_min[0]) as usize;
            let bx1 = (x1 - self.c_min[0]) as usize;

            for iz in z0..=z1 {
                let bz = if DIM3 { (iz - self.c_min[2]) as usize } else { 0 };
                for iy in y0..=y1 {
                    let by = (iy - self.c_min[1]) as usize;
                    let row_base = (bz * ny + by) * nx;
                    // Adjacent cells along X occupy contiguous bucket indices in `offsets`.
                    let start = self.offsets[row_base + bx0] as usize;
                    let end = self.offsets[row_base + bx1 + 1] as usize;
                    for slot in start..end {
                        let j = self.sorted_id[slot] as usize;
                        let pj = pos[j];
                        let rx = q[0] - pj[0];
                        let ry = q[1] - pj[1];
                        let rz = if DIM3 { q[2] - pj[2] } else { 0.0 };
                        let r2 = rx * rx + ry * ry + rz * rz;
                        if r2 < r2_lim {
                            f(j, [rx, ry, rz], r2);
                        }
                    }
                }
            }
        } else if self.use_u64_key {
            let z_lo = if DIM3 { c_lo[2] } else { 0 };
            let z_hi = if DIM3 { c_hi[2] } else { 0 };
            for dz in z_lo..=z_hi {
                if DIM3 && dz.abs() > KEY_BOUND {
                    continue;
                }
                for dy in c_lo[1]..=c_hi[1] {
                    if dy.abs() > KEY_BOUND {
                        continue;
                    }
                    for dx in c_lo[0]..=c_hi[0] {
                        if dx.abs() > KEY_BOUND {
                            continue;
                        }
                        let nc = [dx, dy, dz];
                        let key = Self::pack_cell(nc);
                        let b = Self::hash_cell(nc, self.mask);
                        let start = self.offsets[b] as usize;
                        let end = self.offsets[b + 1] as usize;
                        for slot in start..end {
                            if self.sorted_key[slot] != key {
                                continue;
                            }
                            let j = self.sorted_id[slot] as usize;
                            let pj = pos[j];
                            let rx = q[0] - pj[0];
                            let ry = q[1] - pj[1];
                            let rz = if DIM3 { q[2] - pj[2] } else { 0.0 };
                            let r2 = rx * rx + ry * ry + rz * rz;
                            if r2 < r2_lim {
                                f(j, [rx, ry, rz], r2);
                            }
                        }
                    }
                }
            }
        } else {
            let z_lo = if DIM3 { c_lo[2] } else { 0 };
            let z_hi = if DIM3 { c_hi[2] } else { 0 };
            for dz in z_lo..=z_hi {
                for dy in c_lo[1]..=c_hi[1] {
                    for dx in c_lo[0]..=c_hi[0] {
                        let nc = [dx, dy, dz];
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
                            let rz = if DIM3 { q[2] - pj[2] } else { 0.0 };
                            let r2 = rx * rx + ry * ry + rz * rz;
                            if r2 < r2_lim {
                                f(j, [rx, ry, rz], r2);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Return `true` as soon as any indexed particle lies strictly within `r^2 < r2_lim` of `q`.
    #[inline]
    pub fn any_neighbor_within(&self, pos: &[[f64; 3]], q: [f64; 3], r2_lim: f64) -> bool {
        if self.sorted_id.is_empty() || r2_lim <= 0.0 || !r2_lim.is_finite() {
            return false;
        }
        if self.dim3 {
            self.any_neighbor_within_dim::<true>(pos, q, r2_lim)
        } else {
            self.any_neighbor_within_dim::<false>(pos, q, r2_lim)
        }
    }

    fn any_neighbor_within_dim<const DIM3: bool>(
        &self,
        pos: &[[f64; 3]],
        q: [f64; 3],
        r2_lim: f64,
    ) -> bool {
        if !q[0].is_finite() || !q[1].is_finite() || (DIM3 && !q[2].is_finite()) {
            return false;
        }
        let r_pad = r2_lim.sqrt() * (1.0 + 1e-9);
        let c_lo = Self::cell_of([q[0] - r_pad, q[1] - r_pad, q[2] - r_pad], self.inv_cell, DIM3);
        let c_hi = Self::cell_of([q[0] + r_pad, q[1] + r_pad, q[2] + r_pad], self.inv_cell, DIM3);
        let sx = (c_hi[0] as i64 - c_lo[0] as i64 + 1).max(0) as usize;
        let sy = (c_hi[1] as i64 - c_lo[1] as i64 + 1).max(0) as usize;
        let sz = if DIM3 {
            (c_hi[2] as i64 - c_lo[2] as i64 + 1).max(0) as usize
        } else {
            1
        };
        if sx.saturating_mul(sy).saturating_mul(sz) > pos.len().max(256) {
            return pos.iter().any(|&pj| {
                let rx = q[0] - pj[0];
                let ry = q[1] - pj[1];
                let rz = if DIM3 { q[2] - pj[2] } else { 0.0 };
                rx * rx + ry * ry + rz * rz < r2_lim
            });
        }

        if self.dense {
            let x0 = c_lo[0].max(self.c_min[0]);
            let x1 = c_hi[0].min(self.c_max[0]);
            if x0 > x1 {
                return false;
            }
            let y0 = c_lo[1].max(self.c_min[1]);
            let y1 = c_hi[1].min(self.c_max[1]);
            if y0 > y1 {
                return false;
            }
            let (z0, z1) = if DIM3 {
                let a = c_lo[2].max(self.c_min[2]);
                let b = c_hi[2].min(self.c_max[2]);
                if a > b {
                    return false;
                }
                (a, b)
            } else {
                (0, 0)
            };
            let nx = self.dims[0];
            let ny = self.dims[1];
            let bx0 = (x0 - self.c_min[0]) as usize;
            let bx1 = (x1 - self.c_min[0]) as usize;

            for iz in z0..=z1 {
                let bz = if DIM3 { (iz - self.c_min[2]) as usize } else { 0 };
                for iy in y0..=y1 {
                    let by = (iy - self.c_min[1]) as usize;
                    let row_base = (bz * ny + by) * nx;
                    let start = self.offsets[row_base + bx0] as usize;
                    let end = self.offsets[row_base + bx1 + 1] as usize;
                    for slot in start..end {
                        let j = self.sorted_id[slot] as usize;
                        let pj = pos[j];
                        let rx = q[0] - pj[0];
                        let ry = q[1] - pj[1];
                        let rz = if DIM3 { q[2] - pj[2] } else { 0.0 };
                        if rx * rx + ry * ry + rz * rz < r2_lim {
                            return true;
                        }
                    }
                }
            }
            false
        } else if self.use_u64_key {
            let z_lo = if DIM3 { c_lo[2] } else { 0 };
            let z_hi = if DIM3 { c_hi[2] } else { 0 };
            for dz in z_lo..=z_hi {
                if DIM3 && dz.abs() > KEY_BOUND {
                    continue;
                }
                for dy in c_lo[1]..=c_hi[1] {
                    if dy.abs() > KEY_BOUND {
                        continue;
                    }
                    for dx in c_lo[0]..=c_hi[0] {
                        if dx.abs() > KEY_BOUND {
                            continue;
                        }
                        let nc = [dx, dy, dz];
                        let key = Self::pack_cell(nc);
                        let b = Self::hash_cell(nc, self.mask);
                        let start = self.offsets[b] as usize;
                        let end = self.offsets[b + 1] as usize;
                        for slot in start..end {
                            if self.sorted_key[slot] != key {
                                continue;
                            }
                            let j = self.sorted_id[slot] as usize;
                            let pj = pos[j];
                            let rx = q[0] - pj[0];
                            let ry = q[1] - pj[1];
                            let rz = if DIM3 { q[2] - pj[2] } else { 0.0 };
                            if rx * rx + ry * ry + rz * rz < r2_lim {
                                return true;
                            }
                        }
                    }
                }
            }
            false
        } else {
            let z_lo = if DIM3 { c_lo[2] } else { 0 };
            let z_hi = if DIM3 { c_hi[2] } else { 0 };
            for dz in z_lo..=z_hi {
                for dy in c_lo[1]..=c_hi[1] {
                    for dx in c_lo[0]..=c_hi[0] {
                        let nc = [dx, dy, dz];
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
                            let rz = if DIM3 { q[2] - pj[2] } else { 0.0 };
                            if rx * rx + ry * ry + rz * rz < r2_lim {
                                return true;
                            }
                        }
                    }
                }
            }
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_pts(dim3: bool, count: usize) -> Vec<[f64; 3]> {
        let mut pts = Vec::with_capacity(count);
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f64 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 11) as f64) / ((1u64 << 53) as f64);
            -1.2 + 2.4 * u
        };
        for _ in 0..count {
            let x = next_f64();
            let y = next_f64();
            let z = if dim3 { next_f64() } else { 0.0 };
            pts.push([x, y, z]);
        }
        pts
    }

    fn check_against_bruteforce(pts: &[[f64; 3]], cell_size: f64, query_r: f64, dim3: bool) {
        let r2_lim = query_r * query_r;
        let mut grid = SpatialGrid::new();
        grid.build(pts, cell_size, dim3);

        for (i, &q) in pts.iter().enumerate() {
            let mut got = Vec::new();
            if (query_r - cell_size).abs() < 1e-12 {
                grid.for_each_neighbor(pts, q, r2_lim, |j, _, _| got.push(j));
            } else {
                grid.for_each_neighbor_radius(pts, q, query_r, |j, _, _| got.push(j));
            }
            got.sort_unstable();
            let mut dedup = got.clone();
            dedup.dedup();
            assert_eq!(got.len(), dedup.len(), "duplicate neighbor reported at i={i}");

            let mut expected = Vec::new();
            for (j, &p) in pts.iter().enumerate() {
                let dx = q[0] - p[0];
                let dy = q[1] - p[1];
                let dz = if dim3 { q[2] - p[2] } else { 0.0 };
                if dx * dx + dy * dy + dz * dz < r2_lim {
                    expected.push(j);
                }
            }
            assert_eq!(got, expected, "mismatch at i={i}, dim3={dim3}, query_r={query_r}");

            let q_off = [q[0] + 0.03, q[1] - 0.02, if dim3 { q[2] + 0.01 } else { 0.0 }];
            let got_any = grid.any_neighbor_within(pts, q_off, r2_lim);
            let exp_any = pts.iter().any(|&p| {
                let dx = q_off[0] - p[0];
                let dy = q_off[1] - p[1];
                let dz = if dim3 { q_off[2] - p[2] } else { 0.0 };
                dx * dx + dy * dy + dz * dz < r2_lim
            });
            assert_eq!(got_any, exp_any, "any_neighbor_within mismatch at i={i}");
        }
    }

    #[test]
    fn spatial_hash_matches_bruteforce_2d_and_3d() {
        for &dim3 in &[false, true] {
            let pts = random_pts(dim3, 350);
            // Bounded dense grid mode
            check_against_bruteforce(&pts, 0.25, 0.25, dim3);
            // Radius larger and smaller than cell_size
            check_against_bruteforce(&pts, 0.25, 0.45, dim3);
            check_against_bruteforce(&pts, 0.25, 0.09, dim3);

            // Force hash-mode fallback via far outlier particle
            let mut sparse = pts;
            sparse.push([500.0, -500.0, if dim3 { 500.0 } else { 0.0 }]);
            check_against_bruteforce(&sparse, 0.25, 0.25, dim3);
            check_against_bruteforce(&sparse, 0.25, 0.45, dim3);
        }
    }
}
