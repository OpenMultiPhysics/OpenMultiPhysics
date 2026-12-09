//! Cartesian sub-domain decomposition, device selection validation, and global/AABB mapping.

use crate::gpu::devices::DeviceInfo;
use crate::gpu::{BackendKind, RuntimeKind};
use crate::lattice::LatticeKind;

/// Minimum interior extent per axis whenever an axis is split (`D_a > 1`).
pub const MIN_SPLIT_INTERIOR: u32 = 4;

/// Physical bounds and topology of one sub-domain in a Cartesian `Dx x Dy x Dz` grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubDomainSpec {
    /// Linear sub-domain id `0..S-1` ordered `(dz * Dy + dy) * Dx + dx`.
    pub sid: usize,
    /// Cartesian sub-domain coordinates `[dx, dy, dz]`.
    pub coords: [u32; 3],
    /// Global interior starting cell `[ox, oy, oz]`.
    pub origin: [u32; 3],
    /// Interior extent `[inx, iny, inz]` (no halo layers).
    pub interior: [u32; 3],
    /// Halo width `[hx, hy, hz]` (`0` along unsplit axes, `halo_width` along split axes).
    pub halo: [u32; 3],
    /// Total padded extent `[inx + 2*hx, iny + 2*hy, inz + 2*hz]`.
    pub padded: [u32; 3],
    /// Index into the case's selected device slice `0..device_count-1`.
    pub device_slot: usize,
    /// Periodic-wrapped neighbor sub-domain ids ordered `[-X, +X, -Y, +Y, -Z, +Z]`.
    /// Points to `sid` along any axis with `D_a == 1`.
    pub neighbors: [usize; 6],
}

impl SubDomainSpec {
    /// Total padded cell count `(nx_pad * ny_pad * nz_pad)`.
    #[inline]
    pub fn padded_cells(&self) -> u64 {
        (self.padded[0] as u64) * (self.padded[1] as u64) * (self.padded[2] as u64)
    }

    /// Total interior cell count `(inx * iny * inz)`.
    #[inline]
    pub fn interior_cells(&self) -> u64 {
        (self.interior[0] as u64) * (self.interior[1] as u64) * (self.interior[2] as u64)
    }
}

/// Complete Cartesian domain decomposition across one or more devices.
#[derive(Clone, Debug, PartialEq)]
pub struct DomainGrid {
    /// Global lattice dimensions `[Nx, Ny, Nz]`.
    pub global: [u32; 3],
    /// Split counts `[Dx, Dy, Dz]`.
    pub split: [u32; 3],
    /// Configured halo width on split axes (`1` or `2`).
    pub halo_width: u32,
    /// Ordered list of `Dx * Dy * Dz` sub-domains.
    pub subdomains: Vec<SubDomainSpec>,
    /// Global X interior start offset per `dx in 0..Dx`.
    pub x_starts: Vec<u32>,
    /// Global X interior extent per `dx in 0..Dx`.
    pub x_sizes: Vec<u32>,
    /// Global Y interior start offset per `dy in 0..Dy`.
    pub y_starts: Vec<u32>,
    /// Global Y interior extent per `dy in 0..Dy`.
    pub y_sizes: Vec<u32>,
    /// Global Z interior start offset per `dz in 0..Dz`.
    pub z_starts: Vec<u32>,
    /// Global Z interior extent per `dz in 0..Dz`.
    pub z_sizes: Vec<u32>,
    /// Per-device relative throughput weights used to construct this decomposition
    /// (uniform `1.0` per device when unweighted).
    pub device_weights: Vec<f64>,
}

impl DomainGrid {
    /// Linear sub-domain id from Cartesian sub-domain coordinates `(dx, dy, dz)`.
    #[inline]
    pub fn subdomain_index(&self, dx: u32, dy: u32, dz: u32) -> usize {
        ((dz as usize) * (self.split[1] as usize) + (dy as usize)) * (self.split[0] as usize)
            + (dx as usize)
    }

    /// Maps a global interior cell `(gx, gy, gz)` to `(sid, lx, ly, lz)` in padded local
    /// coordinates (including halo offset).
    pub fn global_to_owner(&self, gx: u32, gy: u32, gz: u32) -> (usize, u32, u32, u32) {
        assert!(
            gx < self.global[0] && gy < self.global[1] && gz < self.global[2],
            "global_to_owner: ({gx}, {gy}, {gz}) out of bounds {:?}",
            self.global
        );
        let dx = axis_owner(gx, &self.x_starts, &self.x_sizes);
        let dy = axis_owner(gy, &self.y_starts, &self.y_sizes);
        let dz = axis_owner(gz, &self.z_starts, &self.z_sizes);
        let sid = self.subdomain_index(dx as u32, dy as u32, dz as u32);
        let sub = &self.subdomains[sid];
        (
            sid,
            (gx - sub.origin[0]) + sub.halo[0],
            (gy - sub.origin[1]) + sub.halo[1],
            (gz - sub.origin[2]) + sub.halo[2],
        )
    }

    /// Returns all sub-domain ids (sorted ascending) whose interior `[origin, origin + interior)`
    /// intersects the inclusive cell AABB `[min_cell, max_cell]`, wrapping along periodic axes.
    pub fn overlapping_subdomains_aabb(
        &self,
        min_cell: [i32; 3],
        max_cell: [i32; 3],
        periodic: [bool; 3],
    ) -> Vec<usize> {
        let xs = axis_aabb_overlap(
            min_cell[0],
            max_cell[0],
            self.global[0],
            periodic[0],
            &self.x_starts,
            &self.x_sizes,
        );
        if xs.is_empty() {
            return Vec::new();
        }
        let ys = axis_aabb_overlap(
            min_cell[1],
            max_cell[1],
            self.global[1],
            periodic[1],
            &self.y_starts,
            &self.y_sizes,
        );
        if ys.is_empty() {
            return Vec::new();
        }
        let zs = axis_aabb_overlap(
            min_cell[2],
            max_cell[2],
            self.global[2],
            periodic[2],
            &self.z_starts,
            &self.z_sizes,
        );
        if zs.is_empty() {
            return Vec::new();
        }

        let mut out = Vec::with_capacity(xs.len() * ys.len() * zs.len());
        for &dz in &zs {
            for &dy in &ys {
                for &dx in &xs {
                    out.push(self.subdomain_index(dx as u32, dy as u32, dz as u32));
                }
            }
        }
        out
    }
}

/// Validates explicit `devices=` / scalar `device` selection and enforces a single `RuntimeKind`
/// across all sub-domains.
pub fn validate_device_selection(
    all_devices: &[DeviceInfo],
    dev_arg: i64,
    devices_list: Option<&[usize]>,
) -> Result<Vec<DeviceInfo>, String> {
    if all_devices.is_empty() {
        return Err("INIT: no compute device available".to_string());
    }

    if let Some(ids) = devices_list {
        if ids.is_empty() {
            return Err("INIT: devices= list must not be empty".to_string());
        }
        for &id in ids {
            if id >= all_devices.len() {
                return Err(format!(
                    "INIT: unknown device {id} in devices= ({} available)",
                    all_devices.len()
                ));
            }
        }
        let runtime = all_devices[ids[0]].runtime;
        for &id in &ids[1..] {
            if all_devices[id].runtime != runtime {
                return Err(format!(
                    "INIT: devices= mixes runtimes ({runtime} and {}); all sub-domains of a case must share one runtime",
                    all_devices[id].runtime
                ));
            }
        }
        return Ok(ids.iter().map(|&id| all_devices[id].clone()).collect());
    }

    let selected_idx = if dev_arg == -1 {
        select_auto_device(all_devices)
    } else if dev_arg >= 0 && (dev_arg as usize) < all_devices.len() {
        dev_arg as usize
    } else {
        return Err(format!(
            "INIT: unknown device {dev_arg} ({} available)",
            all_devices.len()
        ));
    };

    Ok(vec![all_devices[selected_idx].clone()])
}

/// Estimates relative per-device LBM throughput weights for heterogeneous multi-GPU splitting.
///
/// * If `devices.len() <= 1`, or all selected devices share the same `id` (intra-GPU splitting
///   such as `devices=0,0`) or identical hardware metadata `(runtime, backend, is_discrete,
///   is_gpu, compute_units, memory_mb, name)`, returns uniform `vec![1.0; devices.len()]` so
///   homogeneous runs keep exact uniform partitions.
/// * Otherwise combines a device-class multiplier (`4.0` discrete GPU, `1.0` integrated/virtual
///   GPU, `0.25` CPU) with `compute_units` (when exposed as `> 0` on every device) and clamped
///   `memory_mb` (`max(256)`), normalized so the weights sum to `devices.len() as f64`:
///   - with CU counts on all devices: `class_mult * CU^0.75 * mem_mb^0.25`
///   - without CU counts: `class_mult * sqrt(mem_mb)`
pub fn estimate_device_weights(devices: &[DeviceInfo]) -> Vec<f64> {
    if devices.len() <= 1 {
        return vec![1.0; devices.len()];
    }

    let first = &devices[0];
    let all_same_id = devices.iter().all(|d| d.id == first.id);
    let all_identical_hw = devices.iter().all(|d| {
        d.runtime == first.runtime
            && d.backend == first.backend
            && d.is_discrete == first.is_discrete
            && d.is_gpu == first.is_gpu
            && d.compute_units == first.compute_units
            && d.memory_mb == first.memory_mb
            && d.name == first.name
    });
    if all_same_id || all_identical_hw {
        return vec![1.0; devices.len()];
    }

    let all_have_cu = devices.iter().all(|d| d.compute_units > 0);
    let mut raw = Vec::with_capacity(devices.len());
    for d in devices {
        let class_mult = if d.is_gpu && d.is_discrete {
            4.0_f64
        } else if d.is_gpu {
            1.0_f64
        } else {
            0.25_f64
        };
        let mem_mb = d.memory_mb.max(256) as f64;
        let score = if all_have_cu {
            class_mult * (d.compute_units as f64).powf(0.75) * mem_mb.powf(0.25)
        } else {
            class_mult * mem_mb.sqrt()
        };
        raw.push(score);
    }

    let sum: f64 = raw.iter().sum();
    if !(sum.is_finite() && sum > 0.0) {
        return vec![1.0; devices.len()];
    }
    let scale = (devices.len() as f64) / sum;
    raw.into_iter().map(|w| w * scale).collect()
}

/// Partitions an axis of length `n` into `weights.len()` contiguous slabs, guaranteeing at least
/// `min_interior` cells per slab and distributing the remaining `n - d * min_interior` cells
/// proportionally to `weights` using largest-remainder rounding.
///
/// Guarantees:
/// * `sum(sizes) == n` exactly and `starts` are contiguous starting at `0`.
/// * Every slab satisfies `sizes[i] >= min_interior`.
/// * Equal weights produce the exact same split as [`partition_axis`].
pub fn partition_axis_weighted(
    n: u32,
    weights: &[f64],
    min_interior: u32,
) -> Result<(Vec<u32>, Vec<u32>), String> {
    if weights.is_empty() {
        return Err("INIT: device weights must not be empty".to_string());
    }
    if weights.len() > u32::MAX as usize {
        return Err("INIT: too many device weights".to_string());
    }
    for (i, &w) in weights.iter().enumerate() {
        if !(w.is_finite() && w > 0.0) {
            return Err(format!(
                "INIT: device weight at index {i} ({w}) must be finite and > 0"
            ));
        }
    }
    let d = weights.len() as u32;
    let min_needed = (d as u64).saturating_mul(min_interior as u64);
    if (n as u64) < min_needed {
        return Err(format!(
            "INIT: axis extent {n} cannot hold {d} slabs with minimum interior < {min_interior} (need at least {min_needed})"
        ));
    }

    if is_uniform_weights(weights) {
        return Ok(partition_axis(n, d));
    }

    let sum_w: f64 = weights.iter().sum();
    if !(sum_w.is_finite() && sum_w > 0.0) {
        return Err("INIT: device weights sum must be finite and > 0".to_string());
    }

    let rem_cells = n - d * min_interior;
    let mut extra = vec![0_u32; weights.len()];
    let mut fracs: Vec<(usize, f64)> = Vec::with_capacity(weights.len());
    let mut assigned: u64 = 0;

    for (i, &w) in weights.iter().enumerate() {
        let exact = (rem_cells as f64) * (w / sum_w);
        let fl = (exact.floor().max(0.0) as u64).min(rem_cells as u64);
        extra[i] = fl as u32;
        assigned += fl;
        fracs.push((i, exact - (fl as f64)));
    }

    // Defensive clamp in case floating-point rounding ever over-assigns by 1.
    while assigned > rem_cells as u64 {
        if let Some((idx, _)) = fracs
            .iter()
            .filter(|&&(i, _)| extra[i] > 0)
            .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        {
            extra[*idx] -= 1;
            assigned -= 1;
        } else {
            break;
        }
    }

    let leftover = (rem_cells as u64).saturating_sub(assigned) as usize;
    if leftover > 0 {
        fracs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(idx, _) in fracs.iter().take(leftover) {
            extra[idx] += 1;
        }
    }

    let mut starts = Vec::with_capacity(weights.len());
    let mut sizes = Vec::with_capacity(weights.len());
    let mut cursor = 0_u32;
    for ex in extra {
        let len = min_interior + ex;
        starts.push(cursor);
        sizes.push(len);
        cursor += len;
    }
    debug_assert_eq!(cursor, n);
    Ok((starts, sizes))
}

fn is_uniform_weights(weights: &[f64]) -> bool {
    if weights.len() <= 1 {
        return true;
    }
    let w0 = weights[0];
    let tol = 1e-12 * w0.abs().max(1.0);
    weights.iter().all(|&w| (w - w0).abs() <= tol)
}

/// Plans a validated Cartesian decomposition satisfying all §11.1 bounds:
/// 1. `Dx * Dy * Dz >= device_count`
/// 2. `Q * padded_cells <= i32::MAX`
/// 3. Largest single buffer bytes `<= 0.9 * min(max_binding_bytes, max_buffer_bytes)`
/// 4. `interior[a] >= 4` on every split axis (`D_a > 1`); `Dz == 1, Hz == 0` when `gz == 1`
/// 5. `halo[a] = halo_width` when `D_a > 1`, else `0`
#[allow(clippy::too_many_arguments)]
pub fn plan_decomposition(
    gx: u32,
    gy: u32,
    gz: u32,
    lattice: LatticeKind,
    fp16s: bool,
    halo_width: u32,
    device_count: usize,
    explicit_split: Option<[u32; 3]>,
    max_binding_bytes: u64,
    max_buffer_bytes: u64,
) -> Result<DomainGrid, String> {
    plan_decomposition_ext(
        gx,
        gy,
        gz,
        lattice,
        fp16s,
        halo_width,
        device_count,
        explicit_split,
        max_binding_bytes,
        max_buffer_bytes,
        None,
    )
}

/// Variant of [`plan_decomposition`] that also enforces buffer limits on the thermal DDF buffer
/// (`thermal_q * 4 * padded_cells`) when `thermal_q` is `Some`.
#[allow(clippy::too_many_arguments)]
pub fn plan_decomposition_ext(
    gx: u32,
    gy: u32,
    gz: u32,
    lattice: LatticeKind,
    fp16s: bool,
    halo_width: u32,
    device_count: usize,
    explicit_split: Option<[u32; 3]>,
    max_binding_bytes: u64,
    max_buffer_bytes: u64,
    thermal_q: Option<usize>,
) -> Result<DomainGrid, String> {
    plan_decomposition_weighted(
        gx,
        gy,
        gz,
        lattice,
        fp16s,
        halo_width,
        device_count,
        explicit_split,
        max_binding_bytes,
        max_buffer_bytes,
        thermal_q,
        None,
        None,
    )
}

/// Performance-weighted variant of [`plan_decomposition_ext`] supporting heterogeneous multi-GPU
/// weights (`device_weights`) and per-device buffer caps (`per_device_caps` of
/// `(max_binding_bytes, max_buffer_bytes)` per device slot, falling back to the global caps when
/// `None`).
///
/// Weighting rules preserving Cartesian grid validity:
/// * Uniform weights (`None` or all equal) use exact uniform partitioning on every axis.
/// * Non-uniform weights on a single split axis with `split[axis] == device_count` partition that
///   axis directly with [`partition_axis_weighted`] using `device_weights`.
/// * Non-uniform weights on a multi-axis split or when `total_sub > device_count` weight the
///   outermost split axis (matching the contiguous `device_slot = (sid * device_count) / total_sub`
///   assignment) by the per-slab aggregated device weight
///   `sum_{sid in slab} (device_weights[dev(sid)] / subs_on_dev[dev(sid)])`, while keeping inner
///   axes uniform so neighbor face extents remain identical along every seam.
/// * Every individual sub-domain is validated against `Q * padded_cells <= i32::MAX`,
///   `interior[a] >= MIN_SPLIT_INTERIOR`, and `max_buf_bytes <= 0.9 * cap(sub.device_slot)`.
#[allow(clippy::too_many_arguments)]
pub fn plan_decomposition_weighted(
    gx: u32,
    gy: u32,
    gz: u32,
    lattice: LatticeKind,
    fp16s: bool,
    halo_width: u32,
    device_count: usize,
    explicit_split: Option<[u32; 3]>,
    max_binding_bytes: u64,
    max_buffer_bytes: u64,
    thermal_q: Option<usize>,
    device_weights: Option<&[f64]>,
    per_device_caps: Option<&[(u64, u64)]>,
) -> Result<DomainGrid, String> {
    plan_decomposition_weighted_with_min_interior(
        gx,
        gy,
        gz,
        lattice,
        fp16s,
        halo_width,
        device_count,
        explicit_split,
        max_binding_bytes,
        max_buffer_bytes,
        thermal_q,
        device_weights,
        per_device_caps,
        MIN_SPLIT_INTERIOR,
    )
}

/// Variant of [`plan_decomposition_weighted`] that enforces a custom `min_interior` floor
/// (`max(min_interior, MIN_SPLIT_INTERIOR)`) on every split axis — used by `finalize_grid_for_start`
/// when widened halos (`h >= 3`, e.g. two-sided IBM) require `interior >= 2 * h`.
#[allow(clippy::too_many_arguments)]
pub fn plan_decomposition_weighted_with_min_interior(
    gx: u32,
    gy: u32,
    gz: u32,
    lattice: LatticeKind,
    fp16s: bool,
    halo_width: u32,
    device_count: usize,
    explicit_split: Option<[u32; 3]>,
    max_binding_bytes: u64,
    max_buffer_bytes: u64,
    thermal_q: Option<usize>,
    device_weights: Option<&[f64]>,
    per_device_caps: Option<&[(u64, u64)]>,
    min_interior: u32,
) -> Result<DomainGrid, String> {
    if gx == 0 || gy == 0 || gz == 0 {
        return Err(format!(
            "INIT: lattice dimensions must be non-zero, got ({gx}, {gy}, {gz})"
        ));
    }
    if device_count == 0 {
        return Err("INIT: device_count must be >= 1".to_string());
    }
    if halo_width != 1 && halo_width != 2 {
        return Err(format!(
            "INIT: halo_width must be 1 or 2, got {halo_width}"
        ));
    }

    let min_interior = min_interior.max(MIN_SPLIT_INTERIOR);

    let resolved_weights = match device_weights {
        Some(ws) => {
            if ws.len() != device_count {
                return Err(format!(
                    "INIT: weights count ({}) must match device count ({device_count})",
                    ws.len()
                ));
            }
            for (i, &w) in ws.iter().enumerate() {
                if !(w.is_finite() && w > 0.0) {
                    return Err(format!(
                        "INIT: device weight at index {i} ({w}) must be finite and > 0"
                    ));
                }
            }
            ws.to_vec()
        }
        None => vec![1.0; device_count],
    };

    if let Some(caps) = per_device_caps {
        if caps.len() != device_count {
            return Err(format!(
                "INIT: per-device caps count ({}) must match device count ({device_count})",
                caps.len()
            ));
        }
    }

    let global_cap = effective_buffer_cap(max_binding_bytes, max_buffer_bytes);
    let global = [gx, gy, gz];

    match explicit_split {
        Some(s) => build_and_validate_grid(
            global,
            s,
            lattice,
            fp16s,
            halo_width,
            device_count,
            global_cap,
            thermal_q,
            &resolved_weights,
            per_device_caps,
            min_interior,
        ),
        None => auto_choose_split_weighted(
            global,
            lattice,
            fp16s,
            halo_width,
            device_count,
            global_cap,
            thermal_q,
            &resolved_weights,
            per_device_caps,
            min_interior,
        ),
    }
}

fn select_auto_device(devices: &[DeviceInfo]) -> usize {
    if let Some(pos) = devices
        .iter()
        .position(|d| d.runtime == RuntimeKind::Cuda && d.is_gpu)
    {
        return pos;
    }
    if let Some(pos) = devices
        .iter()
        .position(|d| d.is_gpu && d.backend != BackendKind::Cpu)
    {
        return pos;
    }
    if let Some(pos) = devices.iter().position(|d| d.is_gpu) {
        return pos;
    }
    0
}

fn effective_buffer_cap(max_binding_bytes: u64, max_buffer_bytes: u64) -> Option<u64> {
    match (max_binding_bytes > 0, max_buffer_bytes > 0) {
        (true, true) => Some(max_binding_bytes.min(max_buffer_bytes)),
        (true, false) => Some(max_binding_bytes),
        (false, true) => Some(max_buffer_bytes),
        (false, false) => None,
    }
}

/// Worst-case per-subdomain `(padded_cells, Q * padded_cells, max_single_buffer_bytes)`.
pub fn worst_case_subdomain_metrics_ext(
    global: [u32; 3],
    split: [u32; 3],
    lattice: LatticeKind,
    fp16s: bool,
    halo_width: u32,
    thermal_q: Option<usize>,
) -> (u64, u64, u64) {
    let mut padded_cells: u64 = 1;
    for a in 0..3 {
        let max_interior = global[a].div_ceil(split[a]) as u64;
        let ha = if split[a] > 1 { halo_width as u64 } else { 0 };
        padded_cells = padded_cells.saturating_mul(max_interior + 2 * ha);
    }
    let q = lattice.q() as u64;
    let q_elems = q.saturating_mul(padded_cells);
    let ddf_elem_bytes = if fp16s { 2_u64 } else { 4_u64 };
    let fi_bytes = q_elems.saturating_mul(ddf_elem_bytes);
    let vec3_bytes = padded_cells.saturating_mul(3 * 4);
    let gi_bytes = thermal_q.map_or(0_u64, |tq| {
        (tq as u64).saturating_mul(padded_cells).saturating_mul(4)
    });
    let max_buf_bytes = fi_bytes.max(vec3_bytes).max(gi_bytes);
    (padded_cells, q_elems, max_buf_bytes)
}

fn cap_for_device(
    device_slot: usize,
    per_device_caps: Option<&[(u64, u64)]>,
    global_cap: Option<u64>,
) -> Option<u64> {
    if let Some(caps) = per_device_caps {
        let (max_bind, max_buf) = caps[device_slot];
        effective_buffer_cap(max_bind, max_buf)
    } else {
        global_cap
    }
}

fn subdomain_metrics(
    sub: &SubDomainSpec,
    lattice: LatticeKind,
    fp16s: bool,
    thermal_q: Option<usize>,
) -> (u64, u64, u64) {
    let padded_cells = sub.padded_cells();
    let q = lattice.q() as u64;
    let q_elems = q.saturating_mul(padded_cells);
    let ddf_elem_bytes = if fp16s { 2_u64 } else { 4_u64 };
    let fi_bytes = q_elems.saturating_mul(ddf_elem_bytes);
    let vec3_bytes = padded_cells.saturating_mul(3 * 4);
    let gi_bytes = thermal_q.map_or(0_u64, |tq| {
        (tq as u64).saturating_mul(padded_cells).saturating_mul(4)
    });
    let max_buf_bytes = fi_bytes.max(vec3_bytes).max(gi_bytes);
    (padded_cells, q_elems, max_buf_bytes)
}

#[allow(clippy::too_many_arguments)]
fn build_and_validate_grid(
    global: [u32; 3],
    split: [u32; 3],
    lattice: LatticeKind,
    fp16s: bool,
    halo_width: u32,
    device_count: usize,
    global_cap: Option<u64>,
    thermal_q: Option<usize>,
    device_weights: &[f64],
    per_device_caps: Option<&[(u64, u64)]>,
    min_interior: u32,
) -> Result<DomainGrid, String> {
    if split[0] == 0 || split[1] == 0 || split[2] == 0 {
        return Err(format!(
            "INIT: split dimensions must be >= 1, got {},{},{}",
            split[0], split[1], split[2]
        ));
    }
    if global[2] == 1 && split[2] != 1 {
        return Err(format!(
            "INIT: 2D domain (Nz=1) requires split Dz=1, got Dz={}",
            split[2]
        ));
    }
    for (axis, name) in [(0, 'X'), (1, 'Y'), (2, 'Z')] {
        if split[axis] > 1 && (global[axis] / split[axis]) < min_interior {
            return Err(format!(
                "INIT: split axis {name}={} gives minimum interior {} < {min_interior} for N{name}={}",
                split[axis],
                global[axis] / split[axis],
                global[axis]
            ));
        }
    }

    let total_sub = (split[0] as u64)
        .saturating_mul(split[1] as u64)
        .saturating_mul(split[2] as u64);
    if total_sub < device_count as u64 {
        return Err(format!(
            "INIT: split={},{},{} produces {total_sub} sub-domains, fewer than {device_count} requested devices",
            split[0], split[1], split[2]
        ));
    }

    let grid = build_grid_weighted(
        global,
        split,
        halo_width,
        device_count,
        device_weights,
        min_interior,
    )?;

    for sub in &grid.subdomains {
        for (axis, name) in [(0, 'X'), (1, 'Y'), (2, 'Z')] {
            if split[axis] > 1 && sub.interior[axis] < min_interior {
                return Err(format!(
                    "INIT: sub-domain {} {name}-interior {} < {min_interior}",
                    sub.sid, sub.interior[axis]
                ));
            }
        }
        let (padded_cells, q_elems, max_buf_bytes) =
            subdomain_metrics(sub, lattice, fp16s, thermal_q);
        if q_elems > i32::MAX as u64 {
            return Err(format!(
                "INIT: sub-domain {} Q * padded_cells ({} * {padded_cells} = {q_elems}) exceeds i32::MAX ({})",
                sub.sid,
                lattice.q(),
                i32::MAX
            ));
        }
        if let Some(cap) = cap_for_device(sub.device_slot, per_device_caps, global_cap) {
            // Check `max_buf_bytes <= 0.9 * cap` in exact integer arithmetic (`* 10 <= * 9`).
            if max_buf_bytes.saturating_mul(10) > cap.saturating_mul(9) {
                return Err(format!(
                    "INIT: sub-domain {} (device slot {}) largest buffer ({max_buf_bytes} bytes) exceeds 90% of device buffer limit ({cap} bytes)",
                    sub.sid, sub.device_slot
                ));
            }
        }
    }

    Ok(grid)
}

#[allow(clippy::too_many_arguments)]
fn auto_choose_split_weighted(
    global: [u32; 3],
    lattice: LatticeKind,
    fp16s: bool,
    halo_width: u32,
    device_count: usize,
    global_cap: Option<u64>,
    thermal_q: Option<usize>,
    device_weights: &[f64],
    per_device_caps: Option<&[(u64, u64)]>,
    min_interior: u32,
) -> Result<DomainGrid, String> {
    let mut split = [1_u32, 1_u32, 1_u32];
    loop {
        if let Ok(grid) = build_and_validate_grid(
            global,
            split,
            lattice,
            fp16s,
            halo_width,
            device_count,
            global_cap,
            thermal_q,
            device_weights,
            per_device_caps,
            min_interior,
        ) {
            return Ok(grid);
        }

        // Split the eligible axis (`Dz == 1` when `Nz == 1`) with the largest remaining
        // sub-domain interior extent that still maintains `interior >= min_interior`.
        let mut best_axis: Option<usize> = None;
        let mut best_extent: u32 = 0;
        for axis in 0..3 {
            if axis == 2 && global[2] == 1 {
                continue;
            }
            let next_d = split[axis] + 1;
            if global[axis] / next_d < min_interior {
                continue;
            }
            let cur_extent = global[axis].div_ceil(split[axis]);
            if cur_extent > best_extent {
                best_extent = cur_extent;
                best_axis = Some(axis);
            }
        }

        match best_axis {
            Some(axis) => split[axis] += 1,
            None => {
                // Surface the exact failing constraint on the final attempted split.
                return build_and_validate_grid(
                    global,
                    split,
                    lattice,
                    fp16s,
                    halo_width,
                    device_count,
                    global_cap,
                    thermal_q,
                    device_weights,
                    per_device_caps,
                    min_interior,
                );
            }
        }
    }
}

fn partition_axis(n: u32, d: u32) -> (Vec<u32>, Vec<u32>) {
    let base = n / d;
    let rem = n % d;
    let mut starts = Vec::with_capacity(d as usize);
    let mut sizes = Vec::with_capacity(d as usize);
    let mut cursor = 0_u32;
    for i in 0..d {
        let len = base + u32::from(i < rem);
        starts.push(cursor);
        sizes.push(len);
        cursor += len;
    }
    (starts, sizes)
}

fn build_grid_weighted(
    global: [u32; 3],
    split: [u32; 3],
    halo_width: u32,
    device_count: usize,
    device_weights: &[f64],
    min_interior: u32,
) -> Result<DomainGrid, String> {
    let total_sub = (split[0] as usize) * (split[1] as usize) * (split[2] as usize);
    let sid_of = |dx: u32, dy: u32, dz: u32| -> usize {
        ((dz as usize) * (split[1] as usize) + (dy as usize)) * (split[0] as usize) + (dx as usize)
    };

    let weighted_axis: Option<(usize, Vec<f64>)> = if total_sub > 1
        && device_weights.len() == device_count
        && !is_uniform_weights(device_weights)
    {
        // Weight the outermost split axis matching the contiguous `device_slot` ordering.
        // For a single split axis with `split[axis] == device_count`, each slab maps 1-to-1
        // to its device slot so `slab_weights == device_weights`.
        let outer_axis = (0..3).rev().find(|&a| split[a] > 1);
        outer_axis.map(|axis| {
            let mut subs_on_dev = vec![0_usize; device_count];
            for sid in 0..total_sub {
                let dev = (sid * device_count) / total_sub;
                subs_on_dev[dev] += 1;
            }
            let mut slab_weights = vec![0.0_f64; split[axis] as usize];
            for dz in 0..split[2] {
                for dy in 0..split[1] {
                    for dx in 0..split[0] {
                        let sid = sid_of(dx, dy, dz);
                        let dev = (sid * device_count) / total_sub;
                        let coords = [dx, dy, dz];
                        slab_weights[coords[axis] as usize] +=
                            device_weights[dev] / (subs_on_dev[dev] as f64);
                    }
                }
            }
            (axis, slab_weights)
        })
    } else {
        None
    };

    let partition_for = |axis: usize| -> Result<(Vec<u32>, Vec<u32>), String> {
        if let Some((w_axis, ref w_vec)) = weighted_axis {
            if axis == w_axis {
                return partition_axis_weighted(global[axis], w_vec, min_interior);
            }
        }
        Ok(partition_axis(global[axis], split[axis]))
    };

    let (x_starts, x_sizes) = partition_for(0)?;
    let (y_starts, y_sizes) = partition_for(1)?;
    let (z_starts, z_sizes) = partition_for(2)?;

    let hx = if split[0] > 1 { halo_width } else { 0 };
    let hy = if split[1] > 1 { halo_width } else { 0 };
    let hz = if split[2] > 1 { halo_width } else { 0 };
    let halo = [hx, hy, hz];

    let mut subdomains = Vec::with_capacity(total_sub);

    for dz in 0..split[2] {
        for dy in 0..split[1] {
            for dx in 0..split[0] {
                let sid = sid_of(dx, dy, dz);
                let inx = x_sizes[dx as usize];
                let iny = y_sizes[dy as usize];
                let inz = z_sizes[dz as usize];
                let interior = [inx, iny, inz];
                let padded = [inx + 2 * hx, iny + 2 * hy, inz + 2 * hz];

                let xm = (dx + split[0] - 1) % split[0];
                let xp = (dx + 1) % split[0];
                let ym = (dy + split[1] - 1) % split[1];
                let yp = (dy + 1) % split[1];
                let zm = (dz + split[2] - 1) % split[2];
                let zp = (dz + 1) % split[2];

                let neighbors = [
                    sid_of(xm, dy, dz),
                    sid_of(xp, dy, dz),
                    sid_of(dx, ym, dz),
                    sid_of(dx, yp, dz),
                    sid_of(dx, dy, zm),
                    sid_of(dx, dy, zp),
                ];

                // Contiguous mapping keeps adjacent sub-domains co-located on the same GPU
                // whenever `total_sub > device_count` and equals `sid` when `total_sub == device_count`.
                let device_slot = (sid * device_count) / total_sub;

                subdomains.push(SubDomainSpec {
                    sid,
                    coords: [dx, dy, dz],
                    origin: [
                        x_starts[dx as usize],
                        y_starts[dy as usize],
                        z_starts[dz as usize],
                    ],
                    interior,
                    halo,
                    padded,
                    device_slot,
                    neighbors,
                });
            }
        }
    }

    Ok(DomainGrid {
        global,
        split,
        halo_width,
        subdomains,
        x_starts,
        x_sizes,
        y_starts,
        y_sizes,
        z_starts,
        z_sizes,
        device_weights: device_weights.to_vec(),
    })
}

fn axis_owner(coord: u32, starts: &[u32], sizes: &[u32]) -> usize {
    let idx = starts.partition_point(|&s| s <= coord).saturating_sub(1);
    debug_assert!(coord >= starts[idx] && coord < starts[idx] + sizes[idx]);
    idx
}

fn axis_aabb_overlap(
    min_c: i32,
    max_c: i32,
    global_n: u32,
    periodic: bool,
    starts: &[u32],
    sizes: &[u32],
) -> Vec<usize> {
    if min_c > max_c || global_n == 0 {
        return Vec::new();
    }
    let n = global_n as i64;
    let lo = min_c as i64;
    let hi = max_c as i64;

    if !periodic {
        let clo = lo.max(0);
        let chi = hi.min(n - 1);
        if clo > chi {
            return Vec::new();
        }
        return (0..starts.len())
            .filter(|&i| {
                let s0 = starts[i] as i64;
                let s1 = s0 + (sizes[i] as i64) - 1;
                s0 <= chi && s1 >= clo
            })
            .collect();
    }

    if hi - lo + 1 >= n {
        return (0..starts.len()).collect();
    }

    let w_lo = lo.rem_euclid(n);
    let w_hi = hi.rem_euclid(n);

    (0..starts.len())
        .filter(|&i| {
            let s0 = starts[i] as i64;
            let s1 = s0 + (sizes[i] as i64) - 1;
            if w_lo <= w_hi {
                s0 <= w_hi && s1 >= w_lo
            } else {
                // Wrapped interval covers `[w_lo, n - 1] U [0, w_hi]`.
                s1 >= w_lo || s0 <= w_hi
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::DeviceCapabilities;

    fn mock_dev(id: usize, runtime: RuntimeKind, backend: BackendKind, is_gpu: bool) -> DeviceInfo {
        DeviceInfo {
            id,
            runtime,
            backend,
            runtime_index: id,
            memory_mb: 8192,
            compute_units: 32,
            is_gpu,
            is_discrete: is_gpu,
            name: format!("dev-{id}"),
            capabilities: DeviceCapabilities {
                shader_f16: true,
                shader_float32_atomic: true,
                max_storage_buffer_binding_size: 4 * 1024 * 1024 * 1024,
                max_buffer_size: 4 * 1024 * 1024 * 1024,
                max_workgroups_per_dim: 65535,
            },
            wgpu_selector: None,
        }
    }

    #[test]
    fn single_domain_has_zero_halo_and_self_neighbors() {
        let grid = plan_decomposition(
            64,
            32,
            16,
            LatticeKind::D3Q19,
            true,
            1,
            1,
            None,
            1 << 32,
            1 << 32,
        )
        .expect("single domain plans");
        assert_eq!(grid.split, [1, 1, 1]);
        assert_eq!(grid.subdomains.len(), 1);
        let s = &grid.subdomains[0];
        assert_eq!(s.halo, [0, 0, 0]);
        assert_eq!(s.interior, [64, 32, 16]);
        assert_eq!(s.padded, [64, 32, 16]);
        assert_eq!(s.neighbors, [0, 0, 0, 0, 0, 0]);
        assert_eq!(s.device_slot, 0);
    }

    #[test]
    fn remainder_distribution_and_2d_z_zero_halo() {
        let grid = plan_decomposition(
            17,
            15,
            1,
            LatticeKind::D2Q9,
            false,
            2,
            4,
            Some([2, 2, 1]),
            1 << 32,
            1 << 32,
        )
        .expect("2D 2x2 plans");
        assert_eq!(grid.x_sizes, vec![9, 8]);
        assert_eq!(grid.x_starts, vec![0, 9]);
        assert_eq!(grid.y_sizes, vec![8, 7]);
        assert_eq!(grid.y_starts, vec![0, 8]);
        assert_eq!(grid.z_sizes, vec![1]);
        assert_eq!(grid.z_starts, vec![0]);

        for s in &grid.subdomains {
            assert_eq!(s.halo, [2, 2, 0]);
            assert_eq!(s.padded[2], 1);
        }
        assert_eq!(grid.global_to_owner(9, 8, 0), (3, 2, 2, 0));
        assert_eq!(grid.global_to_owner(16, 14, 0), (3, 9, 8, 0));
    }

    #[test]
    fn auto_split_triggers_for_i32_max_and_buffer_cap() {
        // 512 x 512 x 512 = 134_217_728; Q=19 -> 2_550_136_832 > i32::MAX (2_147_483_647)
        let grid_i32 = plan_decomposition(
            512,
            512,
            512,
            LatticeKind::D3Q19,
            true,
            1,
            1,
            None,
            1 << 40,
            1 << 40,
        )
        .expect("auto split resolves i32::MAX");
        assert!(grid_i32.subdomains.len() >= 2);
        for s in &grid_i32.subdomains {
            assert!(19 * s.padded_cells() <= i32::MAX as u64);
        }

        // 128^3 D3Q19 FP32 -> single fi = 19 * 2_097_152 * 4 = 159_383_552 bytes.
        // Cap = 100 MiB -> 0.9 * cap = 90 MiB -> forces >= 2 sub-domains.
        let grid_cap = plan_decomposition(
            128,
            128,
            128,
            LatticeKind::D3Q19,
            false,
            1,
            1,
            None,
            100 * 1024 * 1024,
            100 * 1024 * 1024,
        )
        .expect("auto split resolves buffer cap");
        assert!(grid_cap.subdomains.len() >= 2);
        for s in &grid_cap.subdomains {
            let fi_bytes = 19 * s.padded_cells() * 4;
            assert!(fi_bytes * 10 <= (100 * 1024 * 1024_u64) * 9);
        }
    }

    #[test]
    fn explicit_split_rejects_invalid_cases() {
        // interior < 4
        let err_small = plan_decomposition(
            7,
            16,
            16,
            LatticeKind::D3Q19,
            true,
            1,
            2,
            Some([2, 1, 1]),
            1 << 32,
            1 << 32,
        )
        .unwrap_err();
        assert!(err_small.contains("< 4"));

        // fewer sub-domains than devices
        let err_devs = plan_decomposition(
            32,
            32,
            32,
            LatticeKind::D3Q19,
            true,
            1,
            4,
            Some([2, 1, 1]),
            1 << 32,
            1 << 32,
        )
        .unwrap_err();
        assert!(err_devs.contains("fewer than"));

        // 2D Dz > 1
        let err_2d = plan_decomposition(
            32,
            32,
            1,
            LatticeKind::D2Q9,
            false,
            1,
            2,
            Some([1, 1, 2]),
            1 << 32,
            1 << 32,
        )
        .unwrap_err();
        assert!(err_2d.contains("Dz=1"));
    }

    #[test]
    fn validate_device_selection_rejects_mixed_runtimes_and_bad_indices() {
        let devs = vec![
            mock_dev(0, RuntimeKind::Cuda, BackendKind::Cuda, true),
            mock_dev(1, RuntimeKind::Wgpu, BackendKind::Vulkan, true),
            mock_dev(2, RuntimeKind::Cuda, BackendKind::Cuda, true),
        ];

        let same_rt = validate_device_selection(&devs, -1, Some(&[0, 2])).expect("same cuda");
        assert_eq!(same_rt.len(), 2);

        let mixed = validate_device_selection(&devs, -1, Some(&[0, 1])).unwrap_err();
        assert!(mixed.contains("mixes runtimes"));

        let oob = validate_device_selection(&devs, -1, Some(&[5])).unwrap_err();
        assert!(oob.contains("unknown device"));

        let auto = validate_device_selection(&devs, -1, None).expect("auto selects cuda 0");
        assert_eq!(auto[0].id, 0);
    }

    #[test]
    fn periodic_aabb_overlap_wraps_across_boundary() {
        let grid = plan_decomposition(
            20,
            20,
            1,
            LatticeKind::D2Q9,
            false,
            1,
            4,
            Some([2, 2, 1]),
            1 << 32,
            1 << 32,
        )
        .expect("2x2 grid");
        // x split: [0..10), [10..20); y split: [0..10), [10..20)
        // Box [-1..1] in X wraps [19..19] U [0..1], touching both dx=0 and dx=1, while y=[2..4] is dy=0 only.
        assert_eq!(
            grid.overlapping_subdomains_aabb([-1, 2, 0], [1, 4, 0], [true, true, false]),
            vec![0, 1]
        );
        // Non-periodic clamps [-1..1] to [0..1], so only dx=0 (sid 0).
        assert_eq!(
            grid.overlapping_subdomains_aabb([-1, 2, 0], [1, 4, 0], [false, false, false]),
            vec![0]
        );
        // Box spanning corner in both X and Y periodically hits all 4.
        assert_eq!(
            grid.overlapping_subdomains_aabb([-1, -1, 0], [1, 1, 0], [true, true, false]),
            vec![0, 1, 2, 3]
        );
    }

    #[test]
    fn estimate_device_weights_homogeneous_and_heterogeneous() {
        // Intra-GPU duplicate ids -> uniform
        let d0 = mock_dev(0, RuntimeKind::Wgpu, BackendKind::Metal, true);
        assert_eq!(estimate_device_weights(&[d0.clone(), d0.clone()]), vec![1.0, 1.0]);

        // Two distinct ids with identical hardware metadata -> uniform
        let mut d1 = d0.clone();
        d1.id = 1;
        d1.runtime_index = 1;
        assert_eq!(estimate_device_weights(&[d0.clone(), d1]), vec![1.0, 1.0]);

        // Heterogeneous discrete GPU + integrated GPU (no CU counts, wgpu)
        let mut dgpu = mock_dev(0, RuntimeKind::Wgpu, BackendKind::Vulkan, true);
        dgpu.is_discrete = true;
        dgpu.compute_units = 0;
        dgpu.memory_mb = 4096;
        dgpu.name = "RTX 4080".to_string();

        let mut igpu = mock_dev(1, RuntimeKind::Wgpu, BackendKind::Vulkan, true);
        igpu.is_discrete = false;
        igpu.compute_units = 0;
        igpu.memory_mb = 4096;
        igpu.name = "Radeon Graphics".to_string();

        let ws = estimate_device_weights(&[dgpu, igpu]);
        assert_eq!(ws.len(), 2);
        assert!((ws[0] + ws[1] - 2.0).abs() < 1e-12);
        assert!((ws[0] / ws[1] - 4.0).abs() < 1e-12);

        // Heterogeneous CUDA GPUs with SM counts and VRAM
        let mut fast = mock_dev(0, RuntimeKind::Cuda, BackendKind::Cuda, true);
        fast.compute_units = 128;
        fast.memory_mb = 24576;
        fast.name = "RTX 4090".to_string();

        let mut slow = mock_dev(1, RuntimeKind::Cuda, BackendKind::Cuda, true);
        slow.compute_units = 28;
        slow.memory_mb = 12288;
        slow.name = "RTX 3060".to_string();

        let ws_cu = estimate_device_weights(&[fast, slow]);
        assert!((ws_cu[0] + ws_cu[1] - 2.0).abs() < 1e-12);
        assert!(ws_cu[0] > 3.0 * ws_cu[1]);
    }

    #[test]
    fn partition_axis_weighted_uniform_85_15_and_min_interior() {
        // Uniform weights match partition_axis bit-for-bit
        for n in [8_u32, 17, 100, 255] {
            for d in [2_usize, 3, 4] {
                if n >= (d as u32) * MIN_SPLIT_INTERIOR {
                    let expected = partition_axis(n, d as u32);
                    let got = partition_axis_weighted(n, &vec![1.0; d], MIN_SPLIT_INTERIOR)
                        .expect("uniform weighted partition");
                    assert_eq!(got, expected, "n={n}, d={d}");
                }
            }
        }

        // 85 / 15 weighted split: allocates min_interior=4 to each, splits remaining 92 by 85/15
        // 92 * 0.85 = 78.2, 92 * 0.15 = 13.8 -> largest remainder gives +1 to slab 1 -> [82, 18]
        let (starts, sizes) =
            partition_axis_weighted(100, &[0.85, 0.15], MIN_SPLIT_INTERIOR).expect("85/15");
        assert_eq!(sizes, vec![82, 18]);
        assert_eq!(starts, vec![0, 82]);
        assert_eq!(sizes.iter().sum::<u32>(), 100);

        // Min-interior clamping on small axis with extreme 99/1 weights
        let (starts_c, sizes_c) =
            partition_axis_weighted(10, &[99.0, 1.0], MIN_SPLIT_INTERIOR).expect("clamped");
        assert_eq!(sizes_c, vec![6, 4]);
        assert_eq!(starts_c, vec![0, 6]);
        assert!(sizes_c.iter().all(|&s| s >= MIN_SPLIT_INTERIOR));
    }

    #[test]
    fn weighted_multi_axis_split_and_owner_aabb_queries() {
        // 2x2x1 split across 2 heterogeneous devices [0.85, 0.15]:
        // Outermost split axis is Y (dy=0 -> dev 0, dy=1 -> dev 1), X stays uniform [20, 20].
        let grid = plan_decomposition_weighted(
            40,
            100,
            1,
            LatticeKind::D2Q9,
            false,
            2,
            2,
            Some([2, 2, 1]),
            1 << 32,
            1 << 32,
            None,
            Some(&[0.85, 0.15]),
            None,
        )
        .expect("2x2x1 weighted");

        assert_eq!(grid.x_sizes, vec![20, 20]);
        assert_eq!(grid.y_sizes, vec![82, 18]);
        assert_eq!(grid.y_starts, vec![0, 82]);
        assert_eq!(grid.device_weights, vec![0.85, 0.15]);

        // Device 0 owns dy=0 (sid 0,1) with 40*82 cells; device 1 owns dy=1 (sid 2,3) with 40*18 cells.
        let dev0_cells: u64 = grid
            .subdomains
            .iter()
            .filter(|s| s.device_slot == 0)
            .map(SubDomainSpec::interior_cells)
            .sum();
        let dev1_cells: u64 = grid
            .subdomains
            .iter()
            .filter(|s| s.device_slot == 1)
            .map(SubDomainSpec::interior_cells)
            .sum();
        assert_eq!(dev0_cells, 40 * 82);
        assert_eq!(dev1_cells, 40 * 18);

        // global_to_owner across non-uniform Y seam (y=81 -> dy=0, y=82 -> dy=1)
        assert_eq!(grid.global_to_owner(5, 81, 0), (0, 7, 83, 0));
        assert_eq!(grid.global_to_owner(25, 81, 0), (1, 7, 83, 0));
        assert_eq!(grid.global_to_owner(5, 82, 0), (2, 7, 2, 0));
        assert_eq!(grid.global_to_owner(25, 99, 0), (3, 7, 19, 0));

        // overlapping_subdomains_aabb on non-uniform slabs (seam at y=82 and periodic wrap)
        assert_eq!(
            grid.overlapping_subdomains_aabb([2, 81, 0], [10, 83, 0], [false, false, false]),
            vec![0, 2]
        );
        assert_eq!(
            grid.overlapping_subdomains_aabb([2, -1, 0], [10, 1, 0], [false, true, false]),
            vec![0, 2]
        );
        assert_eq!(
            grid.overlapping_subdomains_aabb([2, 85, 0], [30, 95, 0], [false, false, false]),
            vec![2, 3]
        );
    }

    #[test]
    fn per_device_buffer_caps_allow_asymmetric_slabs_and_reject_overflow() {
        // 100 x 16 x 16 D3Q19 FP32 with split [2,1,1], h=1, weights [0.85, 0.15] -> x_sizes [82, 18]
        // sub 0 padded: 84 * 16 * 16 = 21_504 cells -> fi = 19 * 21_504 * 4 = 1_634_304 B
        // sub 1 padded: 20 * 16 * 16 =  5_120 cells -> fi = 19 *  5_120 * 4 =   389_120 B
        let big_cap = 2 * 1024 * 1024_u64; // 0.9 * 2 MiB = 1_887_436 B (fits sub 0)
        let small_cap = 512 * 1024_u64; // 0.9 * 512 KiB = 471_859 B (fits sub 1, NOT sub 0)

        let grid = plan_decomposition_weighted(
            100,
            16,
            16,
            LatticeKind::D3Q19,
            false,
            1,
            2,
            Some([2, 1, 1]),
            small_cap,
            small_cap,
            None,
            Some(&[0.85, 0.15]),
            Some(&[(big_cap, big_cap), (small_cap, small_cap)]),
        )
        .expect("per-device caps fit asymmetric slabs");
        assert_eq!(grid.x_sizes, vec![82, 18]);

        // Swapping caps puts the big slab on the small-cap device -> must reject
        let err = plan_decomposition_weighted(
            100,
            16,
            16,
            LatticeKind::D3Q19,
            false,
            1,
            2,
            Some([2, 1, 1]),
            big_cap,
            big_cap,
            None,
            Some(&[0.85, 0.15]),
            Some(&[(small_cap, small_cap), (big_cap, big_cap)]),
        )
        .unwrap_err();
        assert!(err.contains("exceeds 90%"));
    }

    #[test]
    fn weighted_decomposition_rejects_invalid_weights() {
        assert!(partition_axis_weighted(100, &[], MIN_SPLIT_INTERIOR).is_err());
        assert!(partition_axis_weighted(100, &[0.0, 1.0], MIN_SPLIT_INTERIOR).is_err());
        assert!(partition_axis_weighted(100, &[-1.0, 2.0], MIN_SPLIT_INTERIOR).is_err());
        assert!(partition_axis_weighted(100, &[f64::NAN, 1.0], MIN_SPLIT_INTERIOR).is_err());
        assert!(partition_axis_weighted(100, &[f64::INFINITY, 1.0], MIN_SPLIT_INTERIOR).is_err());
        assert!(partition_axis_weighted(7, &[0.8, 0.2], MIN_SPLIT_INTERIOR).is_err());

        // Count mismatch
        let err_cnt = plan_decomposition_weighted(
            64,
            64,
            1,
            LatticeKind::D2Q9,
            false,
            1,
            2,
            None,
            1 << 32,
            1 << 32,
            None,
            Some(&[1.0, 2.0, 3.0]),
            None,
        )
        .unwrap_err();
        assert!(err_cnt.contains("must match device count"));
    }

    #[test]
    fn weighted_decomposition_respects_widened_min_interior() {
        // With default min_interior=4, nx=24 and weights [16, 1] gives [19, 5] (5 < 6, fails h=3).
        let base = plan_decomposition_weighted(
            24,
            16,
            1,
            LatticeKind::D2Q9,
            false,
            2,
            2,
            Some([2, 1, 1]),
            1 << 32,
            1 << 32,
            None,
            Some(&[16.0, 1.0]),
            None,
        )
        .expect("default min_interior=4");
        assert_eq!(base.x_sizes, vec![19, 5]);

        // With widened min_interior=6 (h=3 two-sided IBM), remaining 12 cells split by 16:1
        // (11.294 / 0.706 -> largest remainder gives +1 to slab 1) -> [17, 7], both >= 6.
        let widened_16 = plan_decomposition_weighted_with_min_interior(
            24,
            16,
            1,
            LatticeKind::D2Q9,
            false,
            2,
            2,
            Some([2, 1, 1]),
            1 << 32,
            1 << 32,
            None,
            Some(&[16.0, 1.0]),
            None,
            6,
        )
        .expect("widened min_interior=6 with 16:1");
        assert_eq!(widened_16.x_sizes, vec![17, 7]);
        assert!(widened_16.subdomains.iter().all(|s| s.interior[0] >= 6));

        // More extreme 30:1 weights clamp the small slab strictly to the widened floor [18, 6].
        let widened_30 = plan_decomposition_weighted_with_min_interior(
            24,
            16,
            1,
            LatticeKind::D2Q9,
            false,
            2,
            2,
            Some([2, 1, 1]),
            1 << 32,
            1 << 32,
            None,
            Some(&[30.0, 1.0]),
            None,
            6,
        )
        .expect("widened min_interior=6 with 30:1");
        assert_eq!(widened_30.x_sizes, vec![18, 6]);
        assert_eq!(widened_30.x_starts, vec![0, 18]);
    }
}
