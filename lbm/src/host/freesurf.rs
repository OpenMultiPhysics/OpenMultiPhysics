//! Host free-surface Volume-of-Fluid (VOF) state, `FILL` (`clear`/`box`/`poly`/`mesh`)
//! & `SURFTENS` handlers, initial 1-cell `FS_INTERFACE` barrier finalization, `@@OMP FS` report
//! types, and feature compatibility errors (`lbm/PROTOCOL.md`).
//!
//! References:
//! - C. Körner, M. Thies, T. Hofmann, N. Thürey, U. Rüde, "Lattice Boltzmann model for free
//!   surface flow for modeling foaming," J. Stat. Phys. 121(1–2), 179–196, 2005.
//! - M. Schwarz, H.-P. Seidel, "Fast parallel surface and solid voxelization on GPUs,"
//!   ACM Trans. Graph. 29(6), 179, 2010 (top-left CCW edge inclusion for watertight ray parity).

use crate::flags::{FS_FLUID, FS_GAS, FS_INTERFACE, FS_MASK, is_fluid_or_moving};
use crate::lattice::LatticeKind;

/// Tiny fixed sub-cell jitter avoiding co-planar triangle/polygon edge alignment with
/// integer, half-integer, or quarter-integer sub-cell ray coordinates.
const FILL_JITTER: [f32; 3] = [0.000314159_f32, 0.000271828_f32, 0.000141421_f32];

/// Sub-cell super-sampling resolution along each axis for smooth initial `FILL poly` (2D `4x4`)
/// and near-surface `FILL mesh` (3D `4x4x4`) volume fractions.
const FILL_SUB_N: usize = 4;

/// Free-surface per-step diagnostics emitted by `@@OMP FS <liquid_volume> <liquid_mass> <interface_area>`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FsStepReport {
    pub liquid_volume: f64,
    pub liquid_mass: f64,
    pub interface_area: f64,
}

/// Configured initial liquid fill region accumulated before `START` with `max` composition.
#[derive(Clone, Debug, PartialEq)]
pub enum FillRegion {
    /// Axis-aligned liquid box `[min, max]` in global protocol cell coordinates (`z` ignored in 2D).
    Box { min: [f32; 3], max: [f32; 3] },
    /// Closed 2D polygon vertices `[x0, y0, x1, y1, ...]` in global protocol cell coordinates.
    Poly { verts: Vec<f32> },
    /// Closed 3D triangle mesh `[x0, y0, z0, x1, y1, z1, x2, y2, z2, ...]` in global cell coordinates.
    Mesh { tris: Vec<f32> },
}

/// Host-side Free Surface VOF state (`fs=0|1`, `FILL`, `SURFTENS`, `CONTACT_ANGLE`, `WAVE`).
#[derive(Clone, Debug, PartialEq)]
pub struct FreeSurfState {
    pub enabled: bool,
    pub sigma: f32,
    pub contact_angle_deg: f32,
    pub regions: Vec<FillRegion>,
    pub wave_makers: Vec<WaveMaker>,
}

/// One discrete harmonic component of a regular Airy or JONSWAP ocean-wave spectrum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaveComponent {
    pub amp: f64,
    pub omega: f64,
    pub k: f64,
    pub phase: f64,
}

/// Active wave-maker boundary condition (`WAVE <face> <amp> <period> <depth> <jonswap_gamma> <n_comp>`).
#[derive(Clone, Debug, PartialEq)]
pub struct WaveMaker {
    pub face: u32,
    pub amp: f64,
    pub period: f64,
    pub depth: f64,
    pub jonswap_gamma: f64,
    pub n_comp: u32,
    pub v_ax: u32,
    pub v_sign: i32,
    pub z_swl: f64,
    pub g_lat: f64,
    pub inward_sign: f64,
    pub comps: Vec<WaveComponent>,
}

impl Default for FreeSurfState {
    fn default() -> Self {
        Self::new(false)
    }
}

impl FreeSurfState {
    /// Creates free-surface host state (`sigma = 0.0`, `contact_angle = 90.0` deg, empty fill/wave lists).
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            sigma: 0.0,
            contact_angle_deg: 90.0,
            regions: Vec::new(),
            wave_makers: Vec::new(),
        }
    }

    /// Resets configured `FILL` regions (`FILL clear`) before `START`.
    pub fn clear(&mut self, started: bool) -> Result<(), String> {
        if !self.enabled {
            return Err(err_disabled("FILL"));
        }
        if started {
            return Err("FILL: cannot modify initial liquid fill after START".to_string());
        }
        self.regions.clear();
        Ok(())
    }

    /// Adds an axis-aligned liquid region (`FILL box x0 y0 z0 x1 y1 z1`) before `START`.
    ///
    /// Per `lbm/PROTOCOL.md`, `z0` and `z1` are ignored in 2D (`nz == 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_box(
        &mut self,
        x0: f32,
        y0: f32,
        z0: f32,
        x1: f32,
        y1: f32,
        z1: f32,
        nz: u32,
        started: bool,
    ) -> Result<(), String> {
        if !self.enabled {
            return Err(err_disabled("FILL"));
        }
        if started {
            return Err("FILL: cannot modify initial liquid fill after START".to_string());
        }
        if ![x0, y0, z0, x1, y1, z1].iter().all(|v| v.is_finite()) {
            return Err("FILL box: coordinates must be finite".to_string());
        }
        if x0 > x1 || y0 > y1 || (nz > 1 && z0 > z1) {
            return Err("FILL box: expected x0 <= x1, y0 <= y1, z0 <= z1".to_string());
        }
        self.regions.push(FillRegion::Box {
            min: [x0, y0, if nz == 1 { 0.0 } else { z0 }],
            max: [x1, y1, if nz == 1 { 1.0 } else { z1 }],
        });
        Ok(())
    }

    /// Adds a closed 2D polygon fill region (`FILL poly` + `POLY <nvert>`) before `START`.
    pub fn add_poly(&mut self, verts: Vec<f32>, nz: u32, started: bool) -> Result<(), String> {
        if !self.enabled {
            return Err(err_disabled("FILL"));
        }
        if started {
            return Err("FILL: cannot modify initial liquid fill after START".to_string());
        }
        if nz != 1 {
            return Err("FILL poly: only supported in 2D (Nz == 1)".to_string());
        }
        if verts.len() % 2 != 0 || verts.len() < 6 {
            return Err("FILL poly: requires at least 3 2D vertices".to_string());
        }
        if verts.iter().any(|v| !v.is_finite()) {
            return Err("FILL poly: vertex coordinates must be finite".to_string());
        }
        self.regions.push(FillRegion::Poly { verts });
        Ok(())
    }

    /// Adds a closed 3D triangle mesh fill region (`FILL mesh` + `MESH <ntri>`) before `START`.
    pub fn add_mesh(&mut self, tris: Vec<f32>, nz: u32, started: bool) -> Result<(), String> {
        if !self.enabled {
            return Err(err_disabled("FILL"));
        }
        if started {
            return Err("FILL: cannot modify initial liquid fill after START".to_string());
        }
        if nz <= 1 {
            return Err("FILL mesh: only supported in 3D (Nz > 1)".to_string());
        }
        if tris.len() % 9 != 0 || tris.is_empty() {
            return Err("FILL mesh: requires at least 1 triangle (9 f32 per triangle)".to_string());
        }
        if tris.iter().any(|v| !v.is_finite()) {
            return Err("FILL mesh: triangle coordinates must be finite".to_string());
        }
        self.regions.push(FillRegion::Mesh { tris });
        Ok(())
    }

    /// Updates surface tension coefficient (`SURFTENS sigma`, allowed before or after `START`).
    pub fn set_sigma(&mut self, sigma: f32) -> Result<(), String> {
        if !self.enabled {
            return Err(err_disabled("SURFTENS"));
        }
        if !sigma.is_finite() || sigma < 0.0 {
            return Err("SURFTENS: sigma must be finite and >= 0".to_string());
        }
        self.sigma = sigma;
        Ok(())
    }

    /// Sets Young wetting wall contact angle `\theta_w` [deg] (`0..=180`, default `90.0` = neutral).
    pub fn set_contact_angle(&mut self, deg: f32) -> Result<(), String> {
        if !self.enabled {
            return Err(err_disabled("CONTACT_ANGLE"));
        }
        if !deg.is_finite() || !(0.0..=180.0).contains(&deg) {
            return Err("CONTACT_ANGLE: angle must be finite in [0, 180] degrees".to_string());
        }
        self.contact_angle_deg = deg;
        Ok(())
    }

    /// Configures or clears (`amp == 0 || n_comp == 0`) a regular/JONSWAP wave-maker BC on `face`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_wave(
        &mut self,
        face: u32,
        amp: f64,
        period: f64,
        depth: f64,
        jonswap_gamma: f64,
        n_comp: u32,
        f_vol: [f32; 3],
        dims: [u32; 3],
    ) -> Result<(), String> {
        if !self.enabled {
            return Err(err_disabled("WAVE"));
        }
        if face >= 6 {
            return Err(format!("WAVE: invalid face index {face}"));
        }
        if dims[2] == 1 && face >= 4 {
            return Err("WAVE: face z0/z1 is not valid in 2D".to_string());
        }
        if !amp.is_finite()
            || !period.is_finite()
            || !depth.is_finite()
            || !jonswap_gamma.is_finite()
            || amp < 0.0
            || period <= 0.0
            || depth <= 0.0
            || jonswap_gamma < 0.0
        {
            return Err("WAVE: invalid wave parameters".to_string());
        }
        self.wave_makers.retain(|w| w.face != face);
        if amp == 0.0 || n_comp == 0 {
            return Ok(());
        }
        let wm = WaveMaker::new(face, amp, period, depth, jonswap_gamma, n_comp, f_vol, dims);
        self.wave_makers.push(wm);
        Ok(())
    }

    /// Evaluates initial liquid fill fractions `\varphi in [0, 1]` across all `FILL` regions
    /// using `max` composition, leaving `CELL_SOLID` and `CELL_EQUIL` cells at `0.0`.
    pub fn fill_phi_host(&self, nx: u32, ny: u32, nz: u32, flags: &[u32]) -> Vec<f32> {
        let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
        assert_eq!(flags.len(), n_cells, "flags length mismatch");
        let mut phi = vec![0.0_f32; n_cells];
        if !self.enabled || n_cells == 0 {
            return phi;
        }

        for region in &self.regions {
            match region {
                FillRegion::Box { min, max } => {
                    apply_box_fill(nx, ny, nz, *min, *max, flags, &mut phi);
                }
                FillRegion::Poly { verts } => {
                    if nz == 1 {
                        apply_poly_fill(nx, ny, verts, flags, &mut phi);
                    }
                }
                FillRegion::Mesh { tris } => {
                    if nz > 1 {
                        apply_mesh_fill(nx, ny, nz, tris, flags, &mut phi);
                    }
                }
            }
        }

        for (n, p) in phi.iter_mut().enumerate() {
            if !is_fluid_or_moving(flags[n]) {
                *p = 0.0;
            } else {
                *p = p.clamp(0.0, 1.0);
            }
        }
        phi
    }

    /// Materializes initial `(host_phi, host_mass)` from configured `FILL` regions and updates
    /// `flags`, `rho`, and `init_u` in place at `START`:
    /// - Establishes initial `FS_FLUID`, `FS_INTERFACE`, and `FS_GAS` phase bits on active cells.
    /// - Enforces the continuous 1-cell `FS_INTERFACE` barrier separating `FS_FLUID` from `FS_GAS`
    ///   across all `Q - 1` periodic lattice directions (promoting barrier-adjacent `FS_FLUID`
    ///   cells to `FS_INTERFACE` with `\varphi = 1, m = \rho`).
    /// - Sets `\varphi = 0, m = 0` on `CELL_SOLID` / `CELL_EQUIL` cells and resets `FS_GAS` cells to
    ///   `\rho = 1, u = 0, \varphi = 0, m = 0`.
    pub fn finalize_initial_fields(
        &self,
        nx: u32,
        ny: u32,
        nz: u32,
        lattice: LatticeKind,
        flags: &mut [u32],
        rho: &mut [f32],
        init_u: &mut [f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
        assert_eq!(flags.len(), n_cells, "flags length mismatch");
        assert_eq!(rho.len(), n_cells, "rho length mismatch");
        assert_eq!(init_u.len(), 3 * n_cells, "init_u length mismatch");

        let mut phi = self.fill_phi_host(nx, ny, nz, flags);
        let mut mass = vec![0.0_f32; n_cells];
        if n_cells == 0 {
            return (phi, mass);
        }

        for n in 0..n_cells {
            flags[n] &= !FS_MASK;
            if !is_fluid_or_moving(flags[n]) {
                phi[n] = 0.0;
                continue;
            }
            let p = phi[n];
            if p >= 1.0 - 1.0e-6 {
                phi[n] = 1.0;
                flags[n] |= FS_FLUID;
            } else if p <= 1.0e-6 {
                phi[n] = 0.0;
                flags[n] |= FS_GAS;
            } else {
                flags[n] |= FS_INTERFACE;
            }
        }

        // Enforce 1-cell FS_INTERFACE barrier across all Q-1 lattice links.
        let vels = lattice.velocities();
        let nx_i = nx as i64;
        let ny_i = ny as i64;
        let nz_i = nz as i64;
        let mut to_interface = Vec::new();
        for z in 0..nz_i {
            for y in 0..ny_i {
                for x in 0..nx_i {
                    let n = ((z * ny_i + y) * nx_i + x) as usize;
                    if !is_fluid_or_moving(flags[n]) || (flags[n] & FS_MASK) != FS_FLUID {
                        continue;
                    }
                    let mut touches_gas = false;
                    for c in &vels[1..] {
                        let gx = (x + c[0] as i64).rem_euclid(nx_i) as usize;
                        let gy = (y + c[1] as i64).rem_euclid(ny_i) as usize;
                        let gz = (z + c[2] as i64).rem_euclid(nz_i) as usize;
                        let nb = (gz * (ny as usize) + gy) * (nx as usize) + gx;
                        if is_fluid_or_moving(flags[nb]) && (flags[nb] & FS_MASK) == FS_GAS {
                            touches_gas = true;
                            break;
                        }
                    }
                    if touches_gas {
                        to_interface.push(n);
                    }
                }
            }
        }
        for n in to_interface {
            flags[n] = (flags[n] & !FS_MASK) | FS_INTERFACE;
            phi[n] = 1.0;
        }

        for n in 0..n_cells {
            if !is_fluid_or_moving(flags[n]) {
                phi[n] = 0.0;
                mass[n] = 0.0;
                continue;
            }
            match flags[n] & FS_MASK {
                FS_FLUID => {
                    phi[n] = 1.0;
                    mass[n] = rho[n];
                }
                FS_INTERFACE => {
                    mass[n] = phi[n] * rho[n];
                }
                _ => {
                    phi[n] = 0.0;
                    mass[n] = 0.0;
                    rho[n] = 1.0;
                    init_u[n] = 0.0;
                    init_u[n_cells + n] = 0.0;
                    init_u[2 * n_cells + n] = 0.0;
                }
            }
        }

        (phi, mass)
    }
}

// ============================================================================
// Sub-Cell Voxelization Helpers (`box`, `poly`, `mesh`)
// ============================================================================

fn apply_box_fill(
    nx: u32,
    ny: u32,
    nz: u32,
    min: [f32; 3],
    max: [f32; 3],
    flags: &[u32],
    phi: &mut [f32],
) {
    let x0 = min[0] as f64;
    let y0 = min[1] as f64;
    let z0 = min[2] as f64;
    let x1 = max[0] as f64;
    let y1 = max[1] as f64;
    let z1 = max[2] as f64;

    let ix_start = (x0.floor().max(0.0) as u32).min(nx);
    let iy_start = (y0.floor().max(0.0) as u32).min(ny);
    let iz_start = if nz == 1 {
        0
    } else {
        (z0.floor().max(0.0) as u32).min(nz)
    };
    let ix_end = (x1.ceil().max(0.0) as u32).min(nx);
    let iy_end = (y1.ceil().max(0.0) as u32).min(ny);
    let iz_end = if nz == 1 {
        1
    } else {
        (z1.ceil().max(0.0) as u32).min(nz)
    };

    for z in iz_start..iz_end {
        let fz = if nz == 1 {
            1.0
        } else {
            (z1.min(z as f64 + 1.0) - z0.max(z as f64)).clamp(0.0, 1.0)
        };
        if fz == 0.0 {
            continue;
        }
        for y in iy_start..iy_end {
            let fy = (y1.min(y as f64 + 1.0) - y0.max(y as f64)).clamp(0.0, 1.0);
            if fy == 0.0 {
                continue;
            }
            for x in ix_start..ix_end {
                let n = ((z as usize * ny as usize) + y as usize) * nx as usize + x as usize;
                if !is_fluid_or_moving(flags[n]) {
                    continue;
                }
                let fx = (x1.min(x as f64 + 1.0) - x0.max(x as f64)).clamp(0.0, 1.0);
                let frac = (fx * fy * fz) as f32;
                if frac > phi[n] {
                    phi[n] = frac;
                }
            }
        }
    }
}

fn poly_contains_point(px: f64, py: f64, verts_j: &[[f64; 2]]) -> bool {
    let nv = verts_j.len();
    let mut inside = false;
    for k in 0..nv {
        let a = verts_j[k];
        let b = verts_j[(k + 1) % nv];
        let cond = (a[1] <= py) != (b[1] <= py);
        if cond {
            let x_hit = a[0] + (py - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if px < x_hit {
                inside = !inside;
            }
        }
    }
    inside
}

fn apply_poly_fill(nx: u32, ny: u32, verts: &[f32], flags: &[u32], phi: &mut [f32]) {
    let mut pmin = [f64::INFINITY; 2];
    let mut pmax = [f64::NEG_INFINITY; 2];
    let mut vj = Vec::with_capacity(verts.len() / 2);
    for c in verts.chunks_exact(2) {
        let p = [c[0] as f64 + FILL_JITTER[0] as f64, c[1] as f64 + FILL_JITTER[1] as f64];
        pmin[0] = pmin[0].min(p[0]);
        pmin[1] = pmin[1].min(p[1]);
        pmax[0] = pmax[0].max(p[0]);
        pmax[1] = pmax[1].max(p[1]);
        vj.push(p);
    }

    let x0 = (pmin[0].floor().max(0.0) as u32).min(nx);
    let y0 = (pmin[1].floor().max(0.0) as u32).min(ny);
    let x1 = (pmax[0].ceil().max(0.0) as u32).min(nx);
    let y1 = (pmax[1].ceil().max(0.0) as u32).min(ny);
    let inv_sub = 1.0 / (FILL_SUB_N as f64);
    let inv_area = 1.0_f32 / ((FILL_SUB_N * FILL_SUB_N) as f32);

    for y in y0..y1 {
        for x in x0..x1 {
            let n = (y as usize) * (nx as usize) + (x as usize);
            if !is_fluid_or_moving(flags[n]) {
                continue;
            }
            let mut hits = 0_u32;
            for sy in 0..FILL_SUB_N {
                let py = (y as f64) + (sy as f64 + 0.5) * inv_sub;
                for sx in 0..FILL_SUB_N {
                    let px = (x as f64) + (sx as f64 + 0.5) * inv_sub;
                    if poly_contains_point(px, py, &vj) {
                        hits += 1;
                    }
                }
            }
            let frac = (hits as f32) * inv_area;
            if frac > phi[n] {
                phi[n] = frac;
            }
        }
    }
}

fn ray_z_hits_column(
    px: f64,
    py: f64,
    tri_ids: &[usize],
    tris_j: &[[f64; 9]],
    hits: &mut Vec<f64>,
) {
    hits.clear();
    for &ti in tri_ids {
        let t = &tris_j[ti];
        let (x0, y0, z0) = (t[0], t[1], t[2]);
        let (mut x1, mut y1, mut z1) = (t[3], t[4], t[5]);
        let (mut x2, mut y2, mut z2) = (t[6], t[7], t[8]);

        let min_x = x0.min(x1).min(x2);
        let max_x = x0.max(x1).max(x2);
        let min_y = y0.min(y1).min(y2);
        let max_y = y0.max(y1).max(y2);
        if px < min_x || px > max_x || py < min_y || py > max_y {
            continue;
        }

        let mut det = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if det == 0.0 {
            continue;
        }
        if det < 0.0 {
            std::mem::swap(&mut x1, &mut x2);
            std::mem::swap(&mut y1, &mut y2);
            std::mem::swap(&mut z1, &mut z2);
            det = -det;
        }

        let dx01 = x1 - x0;
        let dy01 = y1 - y0;
        let dx12 = x2 - x1;
        let dy12 = y2 - y1;
        let dx20 = x0 - x2;
        let dy20 = y0 - y2;

        let e01 = dx01 * (py - y0) - dy01 * (px - x0);
        let e12 = dx12 * (py - y1) - dy12 * (px - x1);
        let e20 = dx20 * (py - y2) - dy20 * (px - x2);

        let tl01 = dy01 < 0.0 || (dy01 == 0.0 && dx01 < 0.0);
        let tl12 = dy12 < 0.0 || (dy12 == 0.0 && dx12 < 0.0);
        let tl20 = dy20 < 0.0 || (dy20 == 0.0 && dx20 < 0.0);

        let in01 = e01 > 0.0 || (tl01 && e01 == 0.0);
        let in12 = e12 > 0.0 || (tl12 && e12 == 0.0);
        let in20 = e20 > 0.0 || (tl20 && e20 == 0.0);

        if in01 && in12 && in20 {
            let z_hit = z0 + (e20 * (z1 - z0) + e01 * (z2 - z0)) / det;
            hits.push(z_hit);
        }
    }
    hits.sort_by(f64::total_cmp);
}

#[inline]
fn ray_parity_below(pz: f64, sorted_hits: &[f64]) -> bool {
    let mut cnt = 0usize;
    for &h in sorted_hits {
        if h < pz {
            cnt += 1;
        } else {
            break;
        }
    }
    (cnt & 1) == 1
}

fn apply_mesh_fill(nx: u32, ny: u32, nz: u32, tris: &[f32], flags: &[u32], phi: &mut [f32]) {
    let n_tris = tris.len() / 9;
    let mut tris_j = Vec::with_capacity(n_tris);
    let mut gmin = [f64::INFINITY; 3];
    let mut gmax = [f64::NEG_INFINITY; 3];

    for c in tris.chunks_exact(9) {
        let tj = [
            c[0] as f64 + FILL_JITTER[0] as f64,
            c[1] as f64 + FILL_JITTER[1] as f64,
            c[2] as f64 + FILL_JITTER[2] as f64,
            c[3] as f64 + FILL_JITTER[0] as f64,
            c[4] as f64 + FILL_JITTER[1] as f64,
            c[5] as f64 + FILL_JITTER[2] as f64,
            c[6] as f64 + FILL_JITTER[0] as f64,
            c[7] as f64 + FILL_JITTER[1] as f64,
            c[8] as f64 + FILL_JITTER[2] as f64,
        ];
        for k in 0..3 {
            gmin[0] = gmin[0].min(tj[3 * k]);
            gmin[1] = gmin[1].min(tj[3 * k + 1]);
            gmin[2] = gmin[2].min(tj[3 * k + 2]);
            gmax[0] = gmax[0].max(tj[3 * k]);
            gmax[1] = gmax[1].max(tj[3 * k + 1]);
            gmax[2] = gmax[2].max(tj[3 * k + 2]);
        }
        tris_j.push(tj);
    }

    let x0 = (gmin[0].floor().max(0.0) as u32).min(nx);
    let y0 = (gmin[1].floor().max(0.0) as u32).min(ny);
    let z0 = (gmin[2].floor().max(0.0) as u32).min(nz);
    let x1 = (gmax[0].ceil().max(0.0) as u32).min(nx);
    let y1 = (gmax[1].ceil().max(0.0) as u32).min(ny);
    let z1 = (gmax[2].ceil().max(0.0) as u32).min(nz);
    if x0 >= x1 || y0 >= y1 || z0 >= z1 {
        return;
    }

    let bx = (x1 - x0) as usize;
    let by = (y1 - y0) as usize;
    let bz = (z1 - z0) as usize;
    let mut col_tris: Vec<Vec<usize>> = vec![Vec::new(); bx * by];
    let mut surf_cells = vec![false; bx * by * bz];
    let mut col_has_surf = vec![false; bx * by];

    for (ti, t) in tris_j.iter().enumerate() {
        let tx_min = t[0].min(t[3]).min(t[6]);
        let tx_max = t[0].max(t[3]).max(t[6]);
        let ty_min = t[1].min(t[4]).min(t[7]);
        let ty_max = t[1].max(t[4]).max(t[7]);
        let tz_min = t[2].min(t[5]).min(t[8]);
        let tz_max = t[2].max(t[5]).max(t[8]);

        let c_x0 = ((tx_min - 1.0e-4).floor().max(x0 as f64) as u32).min(x1);
        let c_x1 = (((tx_max + 1.0e-4).floor() as i64 + 1).clamp(x0 as i64, x1 as i64)) as u32;
        let c_y0 = ((ty_min - 1.0e-4).floor().max(y0 as f64) as u32).min(y1);
        let c_y1 = (((ty_max + 1.0e-4).floor() as i64 + 1).clamp(y0 as i64, y1 as i64)) as u32;
        for yy in c_y0..c_y1 {
            for xx in c_x0..c_x1 {
                let c_idx = (yy - y0) as usize * bx + (xx - x0) as usize;
                col_tris[c_idx].push(ti);
            }
        }

        let s_x0 = ((tx_min - 0.5).floor().max(x0 as f64) as u32).min(x1);
        let s_x1 = (((tx_max + 0.5).ceil().max(x0 as f64) as u32)).min(x1);
        let s_y0 = ((ty_min - 0.5).floor().max(y0 as f64) as u32).min(y1);
        let s_y1 = (((ty_max + 0.5).ceil().max(y0 as f64) as u32)).min(y1);
        let s_z0 = ((tz_min - 0.5).floor().max(z0 as f64) as u32).min(z1);
        let s_z1 = (((tz_max + 0.5).ceil().max(z0 as f64) as u32)).min(z1);
        for zz in s_z0..s_z1 {
            for yy in s_y0..s_y1 {
                for xx in s_x0..s_x1 {
                    let c_idx = (yy - y0) as usize * bx + (xx - x0) as usize;
                    col_has_surf[c_idx] = true;
                    surf_cells[(zz - z0) as usize * (bx * by) + c_idx] = true;
                }
            }
        }
    }

    let mut hits = Vec::new();
    let inv_sub = 1.0 / (FILL_SUB_N as f64);
    let inv_vol = 1.0_f32 / ((FILL_SUB_N * FILL_SUB_N * FILL_SUB_N) as f32);
    let mut sub_counts = vec![0_u32; bz];

    for yy in y0..y1 {
        for xx in x0..x1 {
            let c_idx = (yy - y0) as usize * bx + (xx - x0) as usize;
            let tri_ids = &col_tris[c_idx];
            if tri_ids.is_empty() {
                continue;
            }

            // Coarse 1x1 ray sweep for strictly interior / non-surface cells in this (x, y) column
            ray_z_hits_column(xx as f64 + 0.5, yy as f64 + 0.5, tri_ids, &tris_j, &mut hits);
            for zz in z0..z1 {
                let dz = (zz - z0) as usize;
                if surf_cells[dz * (bx * by) + c_idx] {
                    continue;
                }
                let n = ((zz as usize * ny as usize) + yy as usize) * nx as usize + xx as usize;
                if is_fluid_or_moving(flags[n]) && ray_parity_below(zz as f64 + 0.5, &hits) {
                    phi[n] = 1.0;
                }
            }

            if !col_has_surf[c_idx] {
                continue;
            }

            // 4x4x4 super-sampling strictly on surface cells near triangle AABBs
            sub_counts.fill(0);
            for sy in 0..FILL_SUB_N {
                let py = (yy as f64) + (sy as f64 + 0.5) * inv_sub;
                for sx in 0..FILL_SUB_N {
                    let px = (xx as f64) + (sx as f64 + 0.5) * inv_sub;
                    ray_z_hits_column(px, py, tri_ids, &tris_j, &mut hits);
                    if hits.is_empty() {
                        continue;
                    }
                    for zz in z0..z1 {
                        let dz = (zz - z0) as usize;
                        if !surf_cells[dz * (bx * by) + c_idx] {
                            continue;
                        }
                        let mut c_sz = 0_u32;
                        for sz in 0..FILL_SUB_N {
                            let pz = (zz as f64) + (sz as f64 + 0.5) * inv_sub;
                            if ray_parity_below(pz, &hits) {
                                c_sz += 1;
                            }
                        }
                        sub_counts[dz] += c_sz;
                    }
                }
            }

            for zz in z0..z1 {
                let dz = (zz - z0) as usize;
                if !surf_cells[dz * (bx * by) + c_idx] {
                    continue;
                }
                let n = ((zz as usize * ny as usize) + yy as usize) * nx as usize + xx as usize;
                if !is_fluid_or_moving(flags[n]) {
                    continue;
                }
                let frac = (sub_counts[dz] as f32) * inv_vol;
                if frac > phi[n] {
                    phi[n] = frac;
                }
            }
        }
    }
}

// ============================================================================
// §12 Feature Compatibility Error Constructors
// ============================================================================

/// Error returned when a free-surface command (`FILL`, `SURFTENS`) is issued with `fs=0`.
#[inline]
pub fn err_disabled(cmd: &str) -> String {
    format!("{cmd}: free surface is not enabled (fs=1 required)")
}

/// Exact §12 error when `INIT` specifies both `fs=1` and `thermal=1`.
#[inline]
pub fn err_init_thermal() -> String {
    "INIT: free surface (fs=1) cannot be combined with the thermal lattice (thermal=1)".to_string()
}

/// Exact §12 error when `SCALARS` is called while `fs=1`.
#[inline]
pub fn err_scalars() -> String {
    "SCALARS: transported scalars are not supported with free surface (fs=1)".to_string()
}

/// Exact §12 error when `SOURCE` is called while `fs=1`.
#[inline]
pub fn err_source() -> String {
    "SOURCE: sources are not supported with free surface (fs=1)".to_string()
}

/// Exact §12 error when `QWALL` is called while `fs=1`.
#[inline]
pub fn err_qwall() -> String {
    "QWALL: wall heat sources are not supported with free surface (fs=1)".to_string()
}

/// Exact §12 error when `REACT` is called while `fs=1`.
#[inline]
pub fn err_react() -> String {
    "REACT: reactions are not supported with free surface (fs=1)".to_string()
}

/// Exact §12 error when `POSE` gives nonzero `v` or `w` while `fs=1`.
#[inline]
pub fn err_moving_pose() -> String {
    "POSE: moving voxelized solids are not supported with free surface (fs=1)".to_string()
}

/// Exact §12 error when `IBM` is called while `fs=1`.
#[inline]
pub fn err_ibm() -> String {
    "IBM: immersed boundary markers are not supported with free surface (fs=1)".to_string()
}

/// Exact §12 error when `PSEED ... coupled` is called while `fs=1`.
#[inline]
pub fn err_coupled_particles() -> String {
    "PSEED: two-way coupled particles are not supported with free surface (fs=1); use passive"
        .to_string()
}

/// Exact §12 error when `SAVE` / `RESTORE` is called while `fs=1`.
#[inline]
pub fn err_save_restore() -> String {
    "SAVE: free surface (fs=1) is not supported with strong coupling (SAVE/RESTORE)".to_string()
}

/// Validates `INIT` feature compatibility (`fs=1` mutually exclusive with `thermal=1`).
#[inline]
pub fn validate_init(fs: bool, thermal: bool) -> Result<(), String> {
    if fs && thermal {
        return Err(err_init_thermal());
    }
    Ok(())
}

/// Formats an inner engine compatibility message with the protocol `@@OMP ERR ` prefix.
#[inline]
pub fn format_omp_err(msg: &str) -> String {
    format!("@@OMP ERR {msg}")
}

/// Solves linear Airy dispersion `\omega^2 = g k \tanh(k d)` for wave number `k > 0`.
pub fn solve_airy_dispersion(omega: f64, depth: f64, g: f64) -> f64 {
    if omega <= 0.0 || depth <= 0.0 || g <= 0.0 {
        return 0.0;
    }
    let w2 = omega * omega;
    let k_deep = w2 / g;
    let k_shallow = omega / (g * depth).sqrt();
    let mut k = k_deep.max(k_shallow).max(1e-8);
    for _ in 0..20 {
        let kd = k * depth;
        let th = if kd > 20.0 { 1.0 } else { kd.tanh() };
        let sech2 = if kd > 20.0 {
            0.0
        } else {
            let c = kd.cosh();
            1.0 / (c * c)
        };
        let f = g * k * th - w2;
        let df = g * (th + kd * sech2);
        if df.abs() < 1e-18 {
            break;
        }
        let k_next = (k - f / df).max(1e-10);
        if (k_next - k).abs() <= 1e-13 * k {
            k = k_next;
            break;
        }
        k = k_next;
    }
    k
}

/// Infers vertical axis (`0..3`), upward direction (`+1` / `-1`), and gravity magnitude from `f_vol`.
pub fn gravity_vertical_axis(f_vol: [f32; 3], nz: u32) -> (u32, i32, f64) {
    let gx = f_vol[0] as f64;
    let gy = f_vol[1] as f64;
    let gz = f_vol[2] as f64;
    let g_mag = (gx * gx + gy * gy + gz * gz).sqrt();
    if g_mag <= 1e-12 {
        return if nz == 1 { (1, 1, 0.0) } else { (2, 1, 0.0) };
    }
    if gy.abs() >= gx.abs() && (nz == 1 || gy.abs() >= gz.abs()) {
        (1, if gy <= 0.0 { 1 } else { -1 }, g_mag)
    } else if nz > 1 && gz.abs() >= gx.abs() {
        (2, if gz <= 0.0 { 1 } else { -1 }, g_mag)
    } else {
        (0, if gx <= 0.0 { 1 } else { -1 }, g_mag)
    }
}

impl WaveMaker {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        face: u32,
        amp: f64,
        period: f64,
        depth: f64,
        jonswap_gamma: f64,
        n_comp: u32,
        f_vol: [f32; 3],
        dims: [u32; 3],
    ) -> Self {
        let (v_ax, v_sign, g_mag_raw) = gravity_vertical_axis(f_vol, dims[2]);
        let g_lat = if g_mag_raw > 1e-12 { g_mag_raw } else { 1.0e-4 };
        let inward_sign = if (face & 1) == 0 { 1.0 } else { -1.0 };
        let n_v = dims[v_ax as usize] as f64;
        let z_swl = if v_sign > 0 { depth } else { (n_v - depth).max(0.0) };

        let mut comps = Vec::new();
        if n_comp <= 1 || jonswap_gamma <= 0.0 {
            let omega = 2.0 * std::f64::consts::PI / period;
            let k = solve_airy_dispersion(omega, depth, g_lat);
            comps.push(WaveComponent {
                amp,
                omega,
                k,
                phase: 0.0,
            });
        } else {
            let m = n_comp as usize;
            let fp = 1.0 / period;
            let f_lo = 0.5 * fp;
            let f_hi = 2.5 * fp;
            let df = (f_hi - f_lo) / (m as f64);
            let mut weights = Vec::with_capacity(m);
            let mut freqs = Vec::with_capacity(m);
            let mut sum_w = 0.0_f64;
            for idx in 0..m {
                let f = f_lo + (idx as f64 + 0.5) * df;
                let ratio = f / fp;
                let sigma = if f <= fp { 0.07 } else { 0.09 };
                let r_exp = (-0.5 * ((ratio - 1.0) / sigma).powi(2)).exp();
                let s_val = f.powi(-5)
                    * (-1.25 * (fp / f).powi(4)).exp()
                    * jonswap_gamma.powf(r_exp);
                let w = s_val * df;
                weights.push(w);
                freqs.push(f);
                sum_w += w;
            }
            let sum_safe = sum_w.max(1e-30);
            let mut rng: u64 = 0x9E37_79B9_7F4A_7C15 ^ ((face as u64 + 1) * 0xBF58_476D_1CE4_E5B9);
            for (f, w) in freqs.into_iter().zip(weights.into_iter()) {
                rng ^= rng >> 30;
                rng = rng.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                rng ^= rng >> 27;
                rng = rng.wrapping_mul(0x94D0_49BB_1331_11EB);
                rng ^= rng >> 31;
                let u01 = ((rng >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
                let phase = 2.0 * std::f64::consts::PI * u01;
                let omega = 2.0 * std::f64::consts::PI * f;
                let k = solve_airy_dispersion(omega, depth, g_lat);
                let a_m = amp * (w / sum_safe).sqrt();
                comps.push(WaveComponent {
                    amp: a_m,
                    omega,
                    k,
                    phase,
                });
            }
        }

        Self {
            face,
            amp,
            period,
            depth,
            jonswap_gamma,
            n_comp,
            v_ax,
            v_sign,
            z_swl,
            g_lat,
            inward_sign,
            comps,
        }
    }

    /// Updates `z_swl` from initial filled liquid column on `face` (if water touches `face` at `START`).
    pub fn refine_swl_from_phi(&mut self, dims: [u32; 3], flags: &[u32], phi: &[f32]) {
        let ax = (self.face / 2) as usize;
        let hi_side = (self.face & 1) == 1;
        let g_a = if hi_side { dims[ax].saturating_sub(2) } else { 1 };
        let nv = dims[self.v_ax as usize];
        if nv == 0 || dims[ax] < 3 {
            return;
        }
        let other = (0..3).find(|&i| i != ax && i != self.v_ax as usize).unwrap_or(2);
        let g_o = dims[other] / 2;
        let mut h_sum = 0.0_f64;
        let mut lo_fluid: Option<usize> = None;
        let mut hi_fluid: Option<usize> = None;
        for kv in 0..(nv as usize) {
            let mut p = [0usize; 3];
            p[ax] = g_a as usize;
            p[self.v_ax as usize] = kv;
            p[other] = g_o as usize;
            let idx = (p[2] * (dims[1] as usize) + p[1]) * (dims[0] as usize) + p[0];
            if is_fluid_or_moving(flags[idx]) {
                lo_fluid.get_or_insert(kv);
                hi_fluid = Some(kv + 1);
                h_sum += phi[idx] as f64;
            }
        }
        if h_sum > 0.5 {
            if self.v_sign > 0 {
                if let Some(lo_f) = lo_fluid {
                    self.z_swl = lo_f as f64 + h_sum;
                }
            } else if let Some(hi_f) = hi_fluid {
                self.z_swl = hi_f as f64 - h_sum;
            }
        }
    }

    /// Evaluates `(z_surf, prof_uv)` (`2 * n_prof` floats: `u_n(k)` followed by `u_v(k)`) at `t`.
    pub fn eval_profile(&self, t: u64, n_prof: u32) -> (f32, Vec<f32>) {
        let tf = t as f64;
        let tau_r = (tf / self.period).clamp(0.0, 1.0);
        let ramp = 0.5 * (1.0 - (std::f64::consts::PI * tau_r).cos());
        let mut eta = 0.0_f64;
        for c in &self.comps {
            eta += c.amp * (c.omega * tf + c.phase).sin();
        }
        eta *= ramp;
        let z_surf = self.z_swl + (self.v_sign as f64) * eta;

        let np = n_prof as usize;
        let mut prof = vec![0.0_f32; 2 * np];
        let d = self.depth.max(1e-6);
        let stretch_den = (d + eta).max(0.1 * d);
        for kv in 0..np {
            let z_rel = ((kv as f64 + 0.5) - self.z_swl) * (self.v_sign as f64);
            if z_rel < -d || z_rel > eta + 0.5 {
                continue;
            }
            let zp = (d * (z_rel + d) / stretch_den).clamp(0.0, d);
            let zw = zp - d;
            let mut u_n = 0.0_f64;
            let mut u_v = 0.0_f64;
            for c in &self.comps {
                let kd = c.k * d;
                let (fac_h, fac_v) = if kd > 20.0 {
                    let e = (c.k * zw).exp();
                    (e, e)
                } else {
                    let sh = kd.sinh().max(1e-12);
                    ((c.k * zp).cosh() / sh, (c.k * zp).sinh() / sh)
                };
                let arg = c.omega * tf + c.phase;
                let aw = c.amp * c.omega;
                u_n += aw * fac_h * arg.sin();
                u_v += aw * fac_v * arg.cos();
            }
            prof[kv] = (self.inward_sign * ramp * u_n) as f32;
            prof[np + kv] = ((self.v_sign as f64) * ramp * u_v) as f32;
        }
        (z_surf as f32, prof)
    }
}

// ============================================================================
// CPU Unit Tests (`FILL`, Barrier Invariant, `SURFTENS`, §12 Compatibility)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flags::{CELL_FLUID, CELL_EQUIL, CELL_SOLID};

    fn make_cube_mesh(bmin: [f32; 3], bmax: [f32; 3]) -> Vec<f32> {
        let [x0, y0, z0] = bmin;
        let [x1, y1, z1] = bmax;
        let v = [
            [x0, y0, z0], // 0
            [x1, y0, z0], // 1
            [x1, y1, z0], // 2
            [x0, y1, z0], // 3
            [x0, y0, z1], // 4
            [x1, y0, z1], // 5
            [x1, y1, z1], // 6
            [x0, y1, z1], // 7
        ];
        // Outward-facing watertight cube triangulation (12 triangles)
        let faces = [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        let mut tris = Vec::with_capacity(faces.len() * 9);
        for [a, b, c] in faces {
            tris.extend_from_slice(&v[a]);
            tris.extend_from_slice(&v[b]);
            tris.extend_from_slice(&v[c]);
        }
        tris
    }

    fn make_uv_sphere_mesh(center: [f32; 3], radius: f32, n_lat: usize, n_lon: usize) -> Vec<f32> {
        let mut tris = Vec::new();
        let pt = |i_lat: usize, i_lon: usize| -> [f32; 3] {
            let th = std::f64::consts::PI * (i_lat as f64) / (n_lat as f64);
            let ph = 2.0 * std::f64::consts::PI * ((i_lon % n_lon) as f64) / (n_lon as f64);
            [
                center[0] + (radius as f64 * th.sin() * ph.cos()) as f32,
                center[1] + (radius as f64 * th.sin() * ph.sin()) as f32,
                center[2] + (radius as f64 * th.cos()) as f32,
            ]
        };
        for i in 0..n_lat {
            for j in 0..n_lon {
                let p00 = pt(i, j);
                let p10 = pt(i + 1, j);
                let p11 = pt(i + 1, j + 1);
                let p01 = pt(i, j + 1);
                if i > 0 {
                    tris.extend_from_slice(&p00);
                    tris.extend_from_slice(&p10);
                    tris.extend_from_slice(&p01);
                }
                if i + 1 < n_lat {
                    tris.extend_from_slice(&p10);
                    tris.extend_from_slice(&p11);
                    tris.extend_from_slice(&p01);
                }
            }
        }
        tris
    }

    #[test]
    fn fill_box_exact_fraction_max_composition_and_clear() {
        let mut fs = FreeSurfState::new(true);
        // Partial box spanning [1.5, 4.25] x [2.0, 4.0] in 2D (z0/z1 ignored)
        fs.add_box(1.5, 2.0, 99.0, 4.25, 4.0, -5.0, 1, false).unwrap();
        // Overlapping box with max composition
        fs.add_box(3.0, 2.0, 0.0, 5.0, 4.0, 0.0, 1, false).unwrap();

        let (nx, ny, nz) = (8, 6, 1);
        let flags = vec![CELL_FLUID; (nx * ny) as usize];
        let phi = fs.fill_phi_host(nx, ny, nz, &flags);
        assert!((phi[(2 * nx + 1) as usize] - 0.5).abs() < 1e-6);
        assert!((phi[(2 * nx + 2) as usize] - 1.0).abs() < 1e-6);
        assert!((phi[(2 * nx + 3) as usize] - 1.0).abs() < 1e-6);
        assert!((phi[(2 * nx + 4) as usize] - 1.0).abs() < 1e-6);
        assert!(phi[(2 * nx + 5) as usize].abs() < 1e-6);

        fs.clear(false).unwrap();
        assert!(fs.regions.is_empty());
        let phi_empty = fs.fill_phi_host(nx, ny, nz, &flags);
        assert!(phi_empty.iter().all(|&p| p == 0.0));
        assert!(fs.clear(true).is_err());
    }

    #[test]
    fn fill_poly_4x4_supersampling_and_2d_guard() {
        let mut fs = FreeSurfState::new(true);
        let poly = vec![2.0, 2.0, 8.0, 2.0, 8.0, 6.25, 2.0, 6.25];
        assert!(fs.add_poly(poly.clone(), 4, false).is_err());
        fs.add_poly(poly, 1, false).unwrap();

        let (nx, ny) = (12_u32, 10_u32);
        let flags = vec![CELL_FLUID; (nx * ny) as usize];
        let phi = fs.fill_phi_host(nx, ny, 1, &flags);
        // Interior cell (4, 4) = 1.0; partial top cell (4, 6) = 1/4 = 0.25; exterior (1, 1) = 0.0
        assert!((phi[(4 * nx + 4) as usize] - 1.0).abs() < 1e-6);
        assert!((phi[(6 * nx + 4) as usize] - 0.25).abs() < 1e-6);
        assert!(phi[(1 * nx + 1) as usize].abs() < 1e-6);
    }

    #[test]
    fn fill_mesh_3d_cube_and_smooth_sphere() {
        let mut fs = FreeSurfState::new(true);
        let cube = make_cube_mesh([2.0, 2.0, 2.0], [6.5, 6.0, 6.0]);
        assert!(fs.add_mesh(cube.clone(), 1, false).is_err());
        fs.add_mesh(cube, 10, false).unwrap();

        let n = 10_u32;
        let flags = vec![CELL_FLUID; (n * n * n) as usize];
        let phi = fs.fill_phi_host(n, n, n, &flags);
        let vol: f64 = phi.iter().map(|&p| p as f64).sum();
        let exact_cube_vol = 4.5 * 4.0 * 4.0;
        assert!(
            (vol - exact_cube_vol).abs() < 1.0,
            "mesh cube vol={vol} exact={exact_cube_vol}"
        );

        let mut fs_sph = FreeSurfState::new(true);
        let r = 6.0_f32;
        let sph = make_uv_sphere_mesh([10.0, 10.0, 10.0], r, 20, 40);
        fs_sph.add_mesh(sph, 20, false).unwrap();
        let flags3 = vec![CELL_FLUID; 20 * 20 * 20];
        let phi3 = fs_sph.fill_phi_host(20, 20, 20, &flags3);
        let vol3: f64 = phi3.iter().map(|&p| p as f64).sum();
        let exact_sph_vol = (4.0 / 3.0) * std::f64::consts::PI * (r as f64).powi(3);
        assert!(
            ((vol3 - exact_sph_vol) / exact_sph_vol).abs() < 0.03,
            "sphere vol={vol3} exact={exact_sph_vol}"
        );
        // Surface cells have smooth fractional fills in (0, 1)
        assert!(phi3.iter().any(|&p| p > 0.05 && p < 0.95));
    }

    #[test]
    fn finalize_enforces_one_cell_interface_barrier_across_all_q_links() {
        let mut fs = FreeSurfState::new(true);
        // Integer-aligned box creates sharp 1.0 | 0.0 step that MUST receive a 1-cell barrier
        fs.add_box(2.0, 2.0, 2.0, 7.0, 7.0, 7.0, 10, false).unwrap();
        for kind in [LatticeKind::D2Q9, LatticeKind::D3Q19, LatticeKind::D3Q27] {
            let (nx, ny, nz) = if kind == LatticeKind::D2Q9 {
                (10, 10, 1)
            } else {
                (10, 10, 10)
            };
            let n_cells = (nx * ny * nz) as usize;
            let mut flags = vec![CELL_FLUID; n_cells];
            // Solid floor & farfield ceiling
            for z in 0..nz {
                for x in 0..nx {
                    flags[((z * ny) * nx + x) as usize] = CELL_SOLID;
                    flags[((z * ny + (ny - 1)) * nx + x) as usize] = CELL_EQUIL;
                }
            }
            let mut rho = vec![1.02_f32; n_cells];
            let mut u = vec![0.03_f32; 3 * n_cells];
            let (phi, mass) = fs.finalize_initial_fields(
                nx, ny, nz, kind, &mut flags, &mut rho, &mut u,
            );

            let vels = kind.velocities();
            for z in 0..(nz as i64) {
                for y in 0..(ny as i64) {
                    for x in 0..(nx as i64) {
                        let n = ((z * ny as i64 + y) * nx as i64 + x) as usize;
                        if !is_fluid_or_moving(flags[n]) {
                            assert_eq!(phi[n], 0.0);
                            assert_eq!(mass[n], 0.0);
                            continue;
                        }
                        let ph = flags[n] & FS_MASK;
                        if ph == FS_FLUID {
                            assert_eq!(phi[n], 1.0);
                            assert!((mass[n] - rho[n]).abs() < 1e-6);
                            for c in &vels[1..] {
                                let gx = (x + c[0] as i64).rem_euclid(nx as i64) as usize;
                                let gy = (y + c[1] as i64).rem_euclid(ny as i64) as usize;
                                let gz = (z + c[2] as i64).rem_euclid(nz as i64) as usize;
                                let nb = (gz * ny as usize + gy) * nx as usize + gx;
                                if is_fluid_or_moving(flags[nb]) {
                                    assert_ne!(
                                        flags[nb] & FS_MASK,
                                        FS_GAS,
                                        "barrier violated on {:?} link",
                                        kind
                                    );
                                }
                            }
                        } else if ph == FS_GAS {
                            assert_eq!(phi[n], 0.0);
                            assert_eq!(mass[n], 0.0);
                            assert_eq!(rho[n], 1.0);
                            assert_eq!(u[n], 0.0);
                            assert_eq!(u[n_cells + n], 0.0);
                            assert_eq!(u[2 * n_cells + n], 0.0);
                        } else {
                            assert_eq!(ph, FS_INTERFACE);
                            assert!((mass[n] - phi[n] * rho[n]).abs() < 1e-6);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn surftens_and_section12_compatibility_messages() {
        let mut fs_off = FreeSurfState::new(false);
        assert_eq!(
            fs_off.set_sigma(0.01).unwrap_err(),
            "SURFTENS: free surface is not enabled (fs=1 required)"
        );
        assert_eq!(
            fs_off.add_box(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1, false).unwrap_err(),
            "FILL: free surface is not enabled (fs=1 required)"
        );

        let mut fs_on = FreeSurfState::new(true);
        assert!(fs_on.set_sigma(-1e-4).is_err());
        assert!(fs_on.set_sigma(f32::NAN).is_err());
        assert!(fs_on.set_sigma(0.025).is_ok());
        assert!((fs_on.sigma - 0.025).abs() < 1e-8);

        assert_eq!(
            format_omp_err(&err_init_thermal()),
            "@@OMP ERR INIT: free surface (fs=1) cannot be combined with the thermal lattice (thermal=1)"
        );
        assert_eq!(
            format_omp_err(&err_scalars()),
            "@@OMP ERR SCALARS: transported scalars are not supported with free surface (fs=1)"
        );
        assert_eq!(
            format_omp_err(&err_source()),
            "@@OMP ERR SOURCE: sources are not supported with free surface (fs=1)"
        );
        assert_eq!(
            format_omp_err(&err_qwall()),
            "@@OMP ERR QWALL: wall heat sources are not supported with free surface (fs=1)"
        );
        assert_eq!(
            format_omp_err(&err_react()),
            "@@OMP ERR REACT: reactions are not supported with free surface (fs=1)"
        );
        assert_eq!(
            format_omp_err(&err_moving_pose()),
            "@@OMP ERR POSE: moving voxelized solids are not supported with free surface (fs=1)"
        );
        assert_eq!(
            format_omp_err(&err_ibm()),
            "@@OMP ERR IBM: immersed boundary markers are not supported with free surface (fs=1)"
        );
        assert_eq!(
            format_omp_err(&err_coupled_particles()),
            "@@OMP ERR PSEED: two-way coupled particles are not supported with free surface (fs=1); use passive"
        );
        assert_eq!(
            format_omp_err(&err_save_restore()),
            "@@OMP ERR SAVE: free surface (fs=1) is not supported with strong coupling (SAVE/RESTORE)"
        );
        assert!(validate_init(true, true).is_err());
        assert!(validate_init(true, false).is_ok());
        assert!(validate_init(false, true).is_ok());
    }

    #[test]
    fn contact_angle_and_wave_dispersion_jonswap_checks() {
        let mut fs = FreeSurfState::new(true);
        assert!(fs.set_contact_angle(35.0).is_ok());
        assert!((fs.contact_angle_deg - 35.0).abs() < 1e-6);
        assert!(fs.set_contact_angle(-5.0).is_err());
        assert!(fs.set_contact_angle(185.0).is_err());

        // Airy dispersion check: omega^2 == g * k * tanh(k * d)
        let g = 1.0e-4;
        let d = 32.0;
        let period = 400.0;
        let omega = 2.0 * std::f64::consts::PI / period;
        let k = solve_airy_dispersion(omega, d, g);
        assert!((g * k * (k * d).tanh() - omega * omega).abs() < 1e-14);

        // JONSWAP spectral energy normalization preserves total variance sum a_m^2 == amp^2.
        let wm = WaveMaker::new(0, 2.5, period, d, 3.3, 16, [0.0, -1.0e-4, 0.0], [128, 64, 1]);
        assert_eq!(wm.comps.len(), 16);
        let energy: f64 = wm.comps.iter().map(|c| c.amp * c.amp).sum();
        assert!((energy - 2.5 * 2.5).abs() < 1e-10);
    }
}
