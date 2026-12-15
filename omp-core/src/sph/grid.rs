//! O(N) uniform-grid spatial neighbor search for 2D and 3D SPH particle sets.
//!
//! Uses a bounded dense 2D/3D cell array (zero hash collisions and contiguous X-row stencil
//! reads) whenever the active particle bounding box fits within a compact cell budget, and
//! seamlessly falls back to a packed `u64` spatial hash (Teschner et al. 2003, VMV) with
//! cache-friendly power-of-two table sizing (`max(n / 4, 64)` in 3D) for unbounded splashes.
//! All buffers are retained and reused across substeps with zero heap allocations after warmup.

use rayon::prelude::*;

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
    // Persistent per-chunk bucket routing buffers for deterministic parallel scatter
    chunk_bins: Vec<Vec<Vec<(u32, u32)>>>,
}

const KEY_BOUND: i32 = 1_048_575;
const KEY_BIAS: i32 = 1_048_576;
const PAR_BUILD_MIN_3D: usize = 256;
const PAR_BUILD_MIN_2D: usize = 2048;
const PAR_CELL_CHUNK: usize = 1024;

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
        let par_min = if dim3 { PAR_BUILD_MIN_3D } else { PAR_BUILD_MIN_2D };
        if pos.len() < par_min {
            self.build_serial(pos, cell_size, dim3);
            return;
        }
        self.build_parallel(pos, cell_size, dim3);
    }

    fn build_serial(&mut self, pos: &[[f64; 3]], cell_size: f64, dim3: bool) {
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

    fn build_parallel(&mut self, pos: &[[f64; 3]], cell_size: f64, dim3: bool) {
        self.dim3 = dim3;
        let cell_size = cell_size.max(1e-12);
        self.cell_size = cell_size;
        let inv_cell = 1.0 / cell_size;
        self.inv_cell = inv_cell;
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

        let n_threads = rayon::current_num_threads().max(1);
        let cell_chunk = (n / (n_threads * 2)).clamp(64, PAR_CELL_CHUNK);
        let (c_min, c_max, all_finite) = self
            .part_cell
            .par_chunks_mut(cell_chunk)
            .zip(pos.par_chunks(cell_chunk))
            .map(|(cell_chunk, pos_chunk)| {
                let mut lmin = [i32::MAX; 3];
                let mut lmax = [i32::MIN; 3];
                let mut finite = true;
                for (cell_out, &p) in cell_chunk.iter_mut().zip(pos_chunk) {
                    if !p[0].is_finite() || !p[1].is_finite() || (dim3 && !p[2].is_finite()) {
                        finite = false;
                    }
                    let c = Self::cell_of(p, inv_cell, dim3);
                    *cell_out = c;
                    lmin[0] = lmin[0].min(c[0]);
                    lmax[0] = lmax[0].max(c[0]);
                    lmin[1] = lmin[1].min(c[1]);
                    lmax[1] = lmax[1].max(c[1]);
                    if dim3 {
                        lmin[2] = lmin[2].min(c[2]);
                        lmax[2] = lmax[2].max(c[2]);
                    }
                }
                if !dim3 {
                    lmin[2] = 0;
                    lmax[2] = 0;
                }
                (lmin, lmax, finite)
            })
            .reduce(
                || ([i32::MAX; 3], [i32::MIN; 3], true),
                |(a_min, a_max, a_fin), (b_min, b_max, b_fin)| {
                    (
                        [a_min[0].min(b_min[0]), a_min[1].min(b_min[1]), a_min[2].min(b_min[2])],
                        [a_max[0].max(b_max[0]), a_max[1].max(b_max[1]), a_max[2].max(b_max[2])],
                        a_fin && b_fin,
                    )
                },
            );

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

        let (table_size, nx_u, ny_u, mask, use_u64) = if use_dense {
            self.dense = true;
            self.c_min = c_min;
            self.c_max = c_max;
            let nx_u = nx as usize;
            let ny_u = ny as usize;
            let nz_u = nz as usize;
            self.dims = [nx_u, ny_u, nz_u];
            (nx_u * ny_u * nz_u, nx_u, ny_u, 0usize, false)
        } else {
            self.dense = false;
            let raw_sz = if dim3 { (n / 4).max(64) } else { (n / 2).max(64) };
            let table_size = raw_sz.next_power_of_two();
            self.mask = table_size - 1;
            let use_u64 = Self::in_key_bounds(c_min, dim3) && Self::in_key_bounds(c_max, dim3);
            self.use_u64_key = use_u64;
            if use_u64 {
                self.sorted_key.resize(n, 0);
            } else {
                self.sorted_cell.resize(n, [0; 3]);
            }
            (table_size, 0usize, 0usize, self.mask, use_u64)
        };

        self.counts.resize(table_size, 0);
        self.offsets.resize(table_size + 1, 0);

        let n_chunks = n_threads.min(n / cell_chunk.max(1)).clamp(1, 16);
        if n_chunks <= 1 || table_size <= 1 {
            self.counts.fill(0);
            if use_dense {
                for i in 0..n {
                    let c = self.part_cell[i];
                    let bx = (c[0] - c_min[0]) as usize;
                    let by = (c[1] - c_min[1]) as usize;
                    let bz = if dim3 { (c[2] - c_min[2]) as usize } else { 0 };
                    let b = (bz * ny_u + by) * nx_u + bx;
                    self.part_bucket[i] = b as u32;
                    self.counts[b] += 1;
                }
            } else {
                for i in 0..n {
                    let b = Self::hash_cell(self.part_cell[i], mask);
                    self.part_bucket[i] = b as u32;
                    self.counts[b] += 1;
                }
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
                if !use_dense {
                    if use_u64 {
                        self.sorted_key[dst] = Self::pack_cell(self.part_cell[i]);
                    } else {
                        self.sorted_cell[dst] = self.part_cell[i];
                    }
                }
            }
            return;
        }

        // Partition buckets into disjoint contiguous ranges so histogramming and scattering
        // run in parallel in 100% safe Rust while preserving exact serial particle ordering.
        let n_parts_req = n_chunks.min(table_size);
        let buckets_per_part = table_size.div_ceil(n_parts_req);
        let actual_parts = table_size.div_ceil(buckets_per_part);
        let chunk_sz = n.div_ceil(n_chunks);
        let actual_chunks = n.div_ceil(chunk_sz);

        if self.chunk_bins.len() < actual_chunks {
            self.chunk_bins.resize_with(actual_chunks, Vec::new);
        }
        for bins in &mut self.chunk_bins[..actual_chunks] {
            if bins.len() < actual_parts {
                bins.resize_with(actual_parts, Vec::new);
            }
            for bvec in &mut bins[..actual_parts] {
                bvec.clear();
            }
        }

        // Parallel bucket key computation + routing into coarse bucket partitions
        {
            let part_cell = &self.part_cell;
            let part_bucket = &mut self.part_bucket;
            let chunk_bins = &mut self.chunk_bins[..actual_chunks];
            part_cell
                .par_chunks(chunk_sz)
                .zip(part_bucket.par_chunks_mut(chunk_sz))
                .zip(chunk_bins.par_iter_mut())
                .enumerate()
                .for_each(|(ci, ((c_chunk, pb_chunk), bins))| {
                    let base = ci * chunk_sz;
                    if use_dense {
                        for (local_i, (&c, pb)) in c_chunk.iter().zip(pb_chunk.iter_mut()).enumerate() {
                            let bx = (c[0] - c_min[0]) as usize;
                            let by = (c[1] - c_min[1]) as usize;
                            let bz = if dim3 { (c[2] - c_min[2]) as usize } else { 0 };
                            let b = (bz * ny_u + by) * nx_u + bx;
                            *pb = b as u32;
                            bins[b / buckets_per_part].push((b as u32, (base + local_i) as u32));
                        }
                    } else {
                        for (local_i, (&c, pb)) in c_chunk.iter().zip(pb_chunk.iter_mut()).enumerate() {
                            let b = Self::hash_cell(c, mask);
                            *pb = b as u32;
                            bins[b / buckets_per_part].push((b as u32, (base + local_i) as u32));
                        }
                    }
                });
        }

        // Parallel histogram over disjoint bucket ranges
        {
            let bins_ref = &self.chunk_bins[..actual_chunks];
            let mut count_slices: Vec<&mut [u32]> = Vec::with_capacity(actual_parts);
            let mut rem = &mut self.counts[..table_size];
            for p in 0..actual_parts {
                let b0 = p * buckets_per_part;
                let b1 = ((p + 1) * buckets_per_part).min(table_size);
                let (head, tail) = rem.split_at_mut(b1 - b0);
                count_slices.push(head);
                rem = tail;
            }
            count_slices.into_par_iter().enumerate().for_each(|(p, cslice)| {
                cslice.fill(0);
                let b0 = p * buckets_per_part;
                for c in 0..actual_chunks {
                    for &(b, _) in &bins_ref[c][p] {
                        cslice[b as usize - b0] += 1;
                    }
                }
            });
        }

        // Prefix sum into offsets and per-bucket write cursors
        let mut acc = 0u32;
        for b in 0..table_size {
            self.offsets[b] = acc;
            acc += self.counts[b];
            self.counts[b] = self.offsets[b];
        }
        self.offsets[table_size] = acc;

        // Parallel deterministic scatter into disjoint sorted output ranges (chunk order 0..actual_chunks)
        let bins_ref = &self.chunk_bins[..actual_chunks];
        let offsets = &self.offsets;
        let part_cell = &self.part_cell;

        let mut count_slices: Vec<&mut [u32]> = Vec::with_capacity(actual_parts);
        let mut id_slices: Vec<&mut [u32]> = Vec::with_capacity(actual_parts);
        let mut rem_c = &mut self.counts[..table_size];
        let mut rem_id = &mut self.sorted_id[..n];
        for p in 0..actual_parts {
            let b0 = p * buckets_per_part;
            let b1 = ((p + 1) * buckets_per_part).min(table_size);
            let (hc, tc) = rem_c.split_at_mut(b1 - b0);
            rem_c = tc;
            count_slices.push(hc);
            let len = (offsets[b1] - offsets[b0]) as usize;
            let (hi, ti) = rem_id.split_at_mut(len);
            rem_id = ti;
            id_slices.push(hi);
        }

        if use_dense {
            count_slices
                .into_par_iter()
                .zip(id_slices.into_par_iter())
                .enumerate()
                .for_each(|(p, (cslice, id_slice))| {
                    let b0 = p * buckets_per_part;
                    let off0 = offsets[b0];
                    for c in 0..actual_chunks {
                        for &(b, id) in &bins_ref[c][p] {
                            let lb = b as usize - b0;
                            let dst = (cslice[lb] - off0) as usize;
                            cslice[lb] += 1;
                            id_slice[dst] = id;
                        }
                    }
                });
        } else if use_u64 {
            let mut key_slices: Vec<&mut [u64]> = Vec::with_capacity(actual_parts);
            let mut rem_k = &mut self.sorted_key[..n];
            for p in 0..actual_parts {
                let b0 = p * buckets_per_part;
                let b1 = ((p + 1) * buckets_per_part).min(table_size);
                let len = (offsets[b1] - offsets[b0]) as usize;
                let (hk, tk) = rem_k.split_at_mut(len);
                rem_k = tk;
                key_slices.push(hk);
            }
            count_slices
                .into_par_iter()
                .zip(id_slices.into_par_iter())
                .zip(key_slices.into_par_iter())
                .enumerate()
                .for_each(|(p, ((cslice, id_slice), key_slice))| {
                    let b0 = p * buckets_per_part;
                    let off0 = offsets[b0];
                    for c in 0..actual_chunks {
                        for &(b, id) in &bins_ref[c][p] {
                            let lb = b as usize - b0;
                            let dst = (cslice[lb] - off0) as usize;
                            cslice[lb] += 1;
                            id_slice[dst] = id;
                            key_slice[dst] = Self::pack_cell(part_cell[id as usize]);
                        }
                    }
                });
        } else {
            let mut cell_slices: Vec<&mut [[i32; 3]]> = Vec::with_capacity(actual_parts);
            let mut rem_cell = &mut self.sorted_cell[..n];
            for p in 0..actual_parts {
                let b0 = p * buckets_per_part;
                let b1 = ((p + 1) * buckets_per_part).min(table_size);
                let len = (offsets[b1] - offsets[b0]) as usize;
                let (hc, tc) = rem_cell.split_at_mut(len);
                rem_cell = tc;
                cell_slices.push(hc);
            }
            count_slices
                .into_par_iter()
                .zip(id_slices.into_par_iter())
                .zip(cell_slices.into_par_iter())
                .enumerate()
                .for_each(|(p, ((cslice, id_slice), cell_slice))| {
                    let b0 = p * buckets_per_part;
                    let off0 = offsets[b0];
                    for c in 0..actual_chunks {
                        for &(b, id) in &bins_ref[c][p] {
                            let lb = b as usize - b0;
                            let dst = (cslice[lb] - off0) as usize;
                            cslice[lb] += 1;
                            id_slice[dst] = id;
                            cell_slice[dst] = part_cell[id as usize];
                        }
                    }
                });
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

    #[test]
    fn parallel_build_matches_serial_on_4096_particles() {
        for &dim3 in &[false, true] {
            let dense_pts = random_pts(dim3, 4096);
            let mut hash_u64_pts = dense_pts.clone();
            hash_u64_pts[4095] = [500.0, -500.0, if dim3 { 500.0 } else { 0.0 }];
            let mut hash_cell_pts = dense_pts.clone();
            hash_cell_pts[4095] = [5.0e6, -5.0e6, if dim3 { 5.0e6 } else { 0.0 }];

            for (label, pts) in [
                ("dense", &dense_pts),
                ("hash_u64", &hash_u64_pts),
                ("hash_cell", &hash_cell_pts),
            ] {
                let mut g_ser = SpatialGrid::new();
                g_ser.build_serial(pts, 0.15, dim3);
                let mut g_par = SpatialGrid::new();
                g_par.build(pts, 0.15, dim3);

                assert_eq!(g_par.dense, g_ser.dense, "{label} dense mode mismatch (dim3={dim3})");
                assert_eq!(g_par.c_min, g_ser.c_min, "{label} c_min mismatch");
                assert_eq!(g_par.c_max, g_ser.c_max, "{label} c_max mismatch");
                assert_eq!(g_par.dims, g_ser.dims, "{label} dims mismatch");
                assert_eq!(g_par.mask, g_ser.mask, "{label} mask mismatch");
                assert_eq!(g_par.use_u64_key, g_ser.use_u64_key, "{label} use_u64_key mismatch");
                assert_eq!(g_par.offsets, g_ser.offsets, "{label} cell offsets/counts mismatch");
                assert_eq!(g_par.sorted_id, g_ser.sorted_id, "{label} sorted_id mismatch");
                if !g_ser.dense {
                    if g_ser.use_u64_key {
                        assert_eq!(g_par.sorted_key, g_ser.sorted_key, "{label} sorted_key mismatch");
                    } else {
                        assert_eq!(g_par.sorted_cell, g_ser.sorted_cell, "{label} sorted_cell mismatch");
                    }
                }

                let r2 = 0.15 * 0.15;
                for idx in (0..pts.len()).step_by(16) {
                    let q = pts[idx];
                    let mut n_ser = Vec::new();
                    let mut n_par = Vec::new();
                    g_ser.for_each_neighbor(pts, q, r2, |j, _, _| n_ser.push(j));
                    g_par.for_each_neighbor(pts, q, r2, |j, _, _| n_par.push(j));
                    assert_eq!(n_par, n_ser, "{label} neighbor set mismatch at idx={idx} (dim3={dim3})");
                }
            }
        }
    }
}
