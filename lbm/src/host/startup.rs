//! Startup of a lattice (`STARTUP ramp=<steps> hydro=<0|1>`).
//!
//! An impulsive start sends a pressure wave of amplitude `Δρ = ρ0 · U / c_s` (Joukowsky) through the box: a fluid
//! at rest next to far-field faces held at speed `U`, or a uniform stream at `U` next to a no-slip body that
//! appears at `t = 0`. With `U = 0.1` that is 17 % of the density, an order of magnitude above the stagnation
//! pressure `ρ0 U² / 2` the flow settles to. The equilibrium far-field faces fix both `ρ` and `u`, so the wave
//! reflects at them and rings through the box for many acoustic transit times.
//!
//! The ramp replaces the impulsive start by a smooth acceleration of the whole stream, as in a wind tunnel that
//! spins up: the fluid starts at rest, the far-field faces approach their velocity with the quintic smooth step
//! `s(t / T)` and the fluid gets the uniform volume force `ρ0 · U · ds/dt` of that acceleration (the fictitious
//! force of a frame that accelerates against the stream). A uniform stream `s(t) · U` is then an exact solution
//! of the lattice without bodies, so the faces launch no wave; a body sees the pressure of an accelerating stream
//! (`ρ0 · V · dU/dt` plus added mass), which is the physical load of the spin-up and of order `D / (c_s T)` of
//! the impulsive one.
//!
//! A fluid that carries its weight on the lattice (non-thermal volume force: free surface, or a confined fluid)
//! starts in hydrostatic equilibrium `c_s² ∇ρ = f`, so it does not fall onto its floor and ring at `ρ g H`.
//!
//! A free-surface liquid with surface tension starts with the Young–Laplace pressure of its surface,
//! `Δp = σ κ` (`ρ = 1 + 3 σ κ` in lattice units, the density the free-surface step imposes at the interface), so
//! a drop does not first get squeezed to its pressure and ring at `σ κ`.

use crate::flags::{FS_GAS, FS_INTERFACE, FS_MASK, MASK_BOUNDARY, CELL_SOLID, is_fluid_or_moving};

/// Number of far-field and frame-acceleration updates over one ramp. The staircase of the far-field velocity
/// leaves a ripple of about `1.9 / RAMP_UPDATES` of the impulsive pressure jump (D2Q9 test runs: no visible
/// difference between 64 updates and one per step, a 8× larger ripple with 16).
pub const RAMP_UPDATES: u64 = 128;

/// Startup settings and the state of the ramp (host side of `STARTUP`).
#[derive(Clone, Copy, Debug, Default)]
pub struct StartupState {
    /// Ramp length in LBM flow steps (`0`: no ramp, the far field and `INITFLOW` act from the first step).
    pub ramp: u64,
    /// Hydrostatic initial density (non-thermal lattices with a volume force only).
    pub hydro: bool,
    /// Young–Laplace initial pressure of free-surface liquid regions (`fs=1`, `σ > 0`).
    pub laplace: bool,
    /// The far field and `INITFLOW` are not ramped (`farfield=0`: a free stream that starts from zero by
    /// itself); the ramp then acts on the fan force of the porous zones only.
    pub ff_fixed: bool,
    /// Uniform frame-acceleration force density currently added to every cell of `f_field`.
    pub acc_applied: [f32; 3],
    /// Factor of the far-field velocity currently held by the far-field face cells.
    pub s_applied: f32,
    /// The far field holds its final velocity and `f_field` no ramp force.
    pub done: bool,
    /// `acc_applied`, `s_applied` and `done` at the last `SAVE` (the device snapshot holds that state).
    pub acc_saved: [f32; 3],
    pub s_saved: f32,
    pub done_saved: bool,
}

impl StartupState {
    /// Whether flow step `t_flow` still needs a ramp update (inside the ramp, or the final update after it).
    #[inline]
    pub fn pending(&self) -> bool {
        self.ramp > 0 && !self.done
    }

    /// Whether the far field and the initial flow follow the ramp (they start at rest).
    #[inline]
    pub fn ramps_farfield(&self) -> bool {
        self.ramp > 0 && !self.ff_fixed
    }
}

/// Quintic smooth step `s(x) = 10x³ − 15x⁴ + 6x⁵` on `[0, 1]` (`s' = s'' = 0` at both ends), clamped outside.
#[inline]
pub fn smoothstep5(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * x * (x * (6.0 * x - 15.0) + 10.0)
}

/// Ramp factor `s(t / ramp)` at flow step `t` (`1` without a ramp).
#[inline]
pub fn ramp_factor(t: u64, ramp: u64) -> f64 {
    if ramp == 0 {
        1.0
    } else {
        smoothstep5(t as f64 / ramp as f64)
    }
}

/// Length of one ramp update interval in flow steps.
#[inline]
pub fn ramp_chunk_len(ramp: u64) -> u64 {
    ramp.div_ceil(RAMP_UPDATES).max(1)
}

/// Update interval `[t0, t1)` of the ramp that contains flow step `t < ramp`.
#[inline]
pub fn ramp_chunk(t: u64, ramp: u64) -> (u64, u64) {
    let len = ramp_chunk_len(ramp);
    let t0 = (t / len) * len;
    (t0, (t0 + len).min(ramp).max(t0 + 1))
}

/// Far-field factor and acceleration factor of the update interval `[t0, t1)`: the faces hold `s` at the middle
/// of the interval, the fluid gets the mean acceleration `(s(t1) − s(t0)) / (t1 − t0)` per step (both in units
/// of the target velocity), so the fluid reaches `s(t1) · U` at the end of the interval exactly.
#[inline]
pub fn chunk_factors(t0: u64, t1: u64, ramp: u64) -> (f64, f64) {
    if ramp == 0 {
        return (1.0, 0.0);
    }
    let s0 = ramp_factor(t0, ramp);
    let s1 = ramp_factor(t1, ramp);
    let mid = smoothstep5(0.5 * (t0 + t1) as f64 / ramp as f64);
    (mid, (s1 - s0) / (t1.saturating_sub(t0)).max(1) as f64)
}

/// Hydrostatic density of a single-phase lattice under the uniform force density `f` (lattice units, Guo forcing
/// with a force density independent of `ρ`): `c_s² ∇ρ = f`, so `ρ = 1 + 3 f · (x − x̄)` with `x̄` the box center
/// (mean density 1 for a fluid that starts at 1). Added to the density of every cell that is not solid, far-field
/// equilibrium cells included, so an open face holds the same profile on top of its prescribed density.
pub fn hydrostatic_single_phase(dims: [u32; 3], flags: &[u32], f: [f32; 3], rho: &mut [f32]) {
    let (nx, ny, nz) = (dims[0] as usize, dims[1] as usize, dims[2] as usize);
    let c = [
        0.5 * dims[0] as f64,
        0.5 * dims[1] as f64,
        0.5 * dims[2] as f64,
    ];
    let f = [f[0] as f64, f[1] as f64, f[2] as f64];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let n = (z * ny + y) * nx + x;
                if (flags[n] & MASK_BOUNDARY) == CELL_SOLID {
                    continue;
                }
                let d = f[0] * (x as f64 + 0.5 - c[0])
                    + f[1] * (y as f64 + 0.5 - c[1])
                    + f[2] * (z as f64 + 0.5 - c[2]);
                rho[n] = (rho[n] as f64 + 3.0 * d) as f32;
            }
        }
    }
}

#[inline]
fn is_liquid(flag: u32) -> bool {
    is_fluid_or_moving(flag) && (flag & FS_MASK) != FS_GAS
}

/// Labels the face-connected liquid regions (`FS_FLUID` / `FS_INTERFACE` cells that are not solid): region id
/// per cell (`u32::MAX`: not liquid) and the number of regions.
fn label_liquid_regions(dims: [u32; 3], flags: &[u32]) -> (Vec<u32>, u32) {
    let n_cells = flags.len();
    let nd = if dims[2] > 1 { 3 } else { 2 };
    let mut label = vec![u32::MAX; n_cells];
    let mut stack: Vec<usize> = Vec::new();
    let mut next = 0u32;
    for seed in 0..n_cells {
        if label[seed] != u32::MAX || !is_liquid(flags[seed]) {
            continue;
        }
        label[seed] = next;
        stack.push(seed);
        while let Some(n) = stack.pop() {
            let p = coords(n, dims);
            for a in 0..nd {
                for s in [-1i64, 1] {
                    let mut d = [0i64; 3];
                    d[a] = s;
                    if let Some(m) = shifted(p, d, dims)
                        && label[m] == u32::MAX
                        && is_liquid(flags[m])
                    {
                        label[m] = next;
                        stack.push(m);
                    }
                }
            }
        }
        next += 1;
    }
    (label, next)
}

/// Hydrostatic density of the free-surface liquid under the uniform force density `f`, column by column along
/// the axis of the largest force component `a`: a run of liquid cells (`FS_FLUID` / `FS_INTERFACE`) that rests on
/// a solid cell (wall face or object) gets `ρ = 1 + 3 |f_a| · d`, `d` the depth of the cell center below the free
/// surface `η_s`. A run that ends at gas takes its own top as `η_s` (its top interface cell filled to `φ` from
/// below), so a tilted or wavy surface starts with zero gauge pressure along it. A run capped by a solid (liquid
/// under a floating hull, an overhang or a lid) takes the mean free-surface level of the open runs of its
/// connected liquid region, so it has the pressure of the open liquid at the same height (`d < 0` above that level,
/// a liquid held up under a cup); a region without any open run (a full closed tank) takes the lid as `η_s`.
/// Runs that do not rest on a solid (a falling drop, a periodic or open axis) keep `ρ = 1`: a liquid in free fall
/// has no pressure gradient. `ρ ≥ 0.5`. Masses follow (`m = ρ` liquid, `m = φ ρ` interface). The force
/// components across the column and the Laplace pressure of curved surfaces ([`laplace_free_surface`]) are not
/// included. Returns the number of cells set.
pub fn hydrostatic_free_surface(
    dims: [u32; 3],
    flags: &[u32],
    f: [f32; 3],
    phi: &[f32],
    rho: &mut [f32],
    mass: &mut [f32],
) -> usize {
    let mut a = 0usize;
    for k in 1..3 {
        if f[k].abs() > f[a].abs() {
            a = k;
        }
    }
    let g = f[a] as f64;
    if g == 0.0 || !g.is_finite() {
        return 0;
    }
    let stride = [
        1usize,
        dims[0] as usize,
        (dims[0] as usize) * (dims[1] as usize),
    ];
    let (b, c) = match a {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let len = dims[a] as usize;
    // height η runs against the force: the force points to −a (g < 0) → η = i, else η = len − 1 − i
    let up_pos = g < 0.0;
    let g_abs = g.abs();
    let (label, n_regions) = label_liquid_regions(dims, flags);
    // the supported runs of liquid: (column base, bottom η, top η, free-surface level or None when capped)
    let mut runs: Vec<(usize, usize, usize, Option<f64>)> = Vec::new();
    let mut level_sum = vec![0.0f64; n_regions as usize];
    let mut level_n = vec![0usize; n_regions as usize];
    for ib in 0..dims[b] as usize {
        for ic in 0..dims[c] as usize {
            let base = ib * stride[b] + ic * stride[c];
            let idx = |eta: usize| -> usize {
                let i = if up_pos { eta } else { len - 1 - eta };
                base + i * stride[a]
            };
            let mut eta = 0usize;
            while eta < len {
                if !is_liquid(flags[idx(eta)]) {
                    eta += 1;
                    continue;
                }
                let bottom = eta;
                let mut top = eta;
                while top + 1 < len && is_liquid(flags[idx(top + 1)]) {
                    top += 1;
                }
                eta = top + 1;
                // supported: the cell below the run is a solid wall or object
                if bottom == 0 || (flags[idx(bottom - 1)] & MASK_BOUNDARY) != CELL_SOLID {
                    continue;
                }
                // open: the cell above the run is not solid (gas); capped: a solid or the end of the box
                let open = top + 1 < len && (flags[idx(top + 1)] & MASK_BOUNDARY) != CELL_SOLID;
                let surface = if open {
                    let nt = idx(top);
                    let eta_s = if (flags[nt] & FS_MASK) == FS_INTERFACE {
                        top as f64 + (phi[nt] as f64).clamp(0.0, 1.0)
                    } else {
                        top as f64 + 1.0
                    };
                    let r = label[nt] as usize;
                    level_sum[r] += eta_s;
                    level_n[r] += 1;
                    Some(eta_s)
                } else {
                    None
                };
                runs.push((base, bottom, top, surface));
            }
        }
    }
    let mut count = 0usize;
    for (base, bottom, top, surface) in runs {
        let idx = |eta: usize| -> usize {
            let i = if up_pos { eta } else { len - 1 - eta };
            base + i * stride[a]
        };
        let eta_s = match surface {
            Some(e) => e,
            None => {
                let r = label[idx(top)] as usize;
                if level_n[r] > 0 {
                    level_sum[r] / level_n[r] as f64
                } else {
                    top as f64 + 1.0
                }
            }
        };
        for k in bottom..=top {
            let n = idx(k);
            let mut depth = eta_s - (k as f64 + 0.5);
            if surface.is_some() {
                depth = depth.max(0.0);
            }
            let r = ((1.0 + 3.0 * g_abs * depth) as f32).max(0.5);
            rho[n] = r;
            mass[n] = if (flags[n] & FS_MASK) == FS_INTERFACE {
                phi[n] * r
            } else {
                r
            };
            count += 1;
        }
    }
    count
}

/// Mean curvature over its surface assigned to one connected liquid region by [`laplace_free_surface`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaplaceRegion {
    /// Liquid and interface cells of the region.
    pub cells: usize,
    /// Interface cells of the region.
    pub surface_cells: usize,
    /// Mean curvature `κ̄` of its surface [1/cell] (positive for a drop, negative for a bubble in the liquid).
    pub kappa: f64,
    /// `κ̄` comes from a sphere / circle fit of a closed surface (else from the height-function curvature).
    pub from_geometry: bool,
}

#[inline]
fn lin(p: [usize; 3], dims: [u32; 3]) -> usize {
    (p[2] * dims[1] as usize + p[1]) * dims[0] as usize + p[0]
}

#[inline]
fn coords(n: usize, dims: [u32; 3]) -> [usize; 3] {
    let (nx, ny) = (dims[0] as usize, dims[1] as usize);
    [n % nx, (n / nx) % ny, n / (nx * ny)]
}

/// Neighbor of `p` displaced by `d`, `None` outside the box.
#[inline]
fn shifted(p: [usize; 3], d: [i64; 3], dims: [u32; 3]) -> Option<usize> {
    let mut q = [0usize; 3];
    for a in 0..3 {
        let v = p[a] as i64 + d[a];
        if v < 0 || v >= dims[a] as i64 {
            return None;
        }
        q[a] = v as usize;
    }
    Some(lin(q, dims))
}

/// Height-function curvature `κ = ∇·n̂` (`n̂` pointing out of the liquid) of the interface cell `n`, the method
/// of the free-surface step (Popinet 2009, `kernels/freesurf.rs`): the axis `a` of the largest component of the
/// fill-level gradient (central differences), the liquid heights `h = Σ φ` of the 7-cell columns along `a`
/// through the 3 (2D) or 3 × 3 (3D) cells around `n`, and
/// `κ = −h'' / (1 + h'²)^{3/2}` (2D) or
/// `κ = −(h_xx (1 + h_y²) + h_yy (1 + h_x²) − 2 h_xy h_x h_y) / (1 + h_x² + h_y²)^{3/2}` (3D).
/// The same formula holds with the liquid on either side of the surface, so a drop gets `κ > 0` and a bubble
/// `κ < 0` (`1/R` in 2D, `2/R` in 3D). `None` when a column leaves the box, meets a solid cell or does not cross
/// the surface (the steady-state free-surface step falls back to a PLIC fit there; the mean over a surface does
/// not need those cells).
pub fn hf_curvature(dims: [u32; 3], flags: &[u32], phi: &[f32], n: usize) -> Option<f64> {
    let d3 = dims[2] > 1;
    let nd = if d3 { 3 } else { 2 };
    let p = coords(n, dims);
    let val = |d: [i64; 3]| -> Option<f64> {
        let m = shifted(p, d, dims)?;
        if !is_fluid_or_moving(flags[m]) {
            return None;
        }
        Some((phi[m] as f64).clamp(0.0, 1.0))
    };
    let mut g = [0.0f64; 3];
    for (a, ga) in g.iter_mut().enumerate().take(nd) {
        let mut e = [0i64; 3];
        e[a] = 1;
        let hi = val(e)?;
        e[a] = -1;
        let lo = val(e)?;
        *ga = hi - lo;
    }
    let mut a = 0usize;
    for k in 1..nd {
        if g[k].abs() > g[a].abs() {
            a = k;
        }
    }
    if g[a] == 0.0 {
        return None;
    }
    let tang: Vec<usize> = (0..nd).filter(|&b| b != a).collect();
    let column = |o: [i64; 2]| -> Option<f64> {
        let mut first = 0.0;
        let mut last = 0.0;
        let mut h = 0.0;
        for t in -3i64..=3 {
            let mut d = [0i64; 3];
            d[a] = t;
            for (i, &b) in tang.iter().enumerate() {
                d[b] = o[i];
            }
            let v = val(d)?;
            if t == -3 {
                first = v;
            }
            if t == 3 {
                last = v;
            }
            h += v;
        }
        // the column must go from liquid to gas (or back) to hold the height of the surface
        if (first > 0.5) == (last > 0.5) {
            return None;
        }
        Some(h)
    };
    if !d3 {
        let hm = column([-1, 0])?;
        let h0 = column([0, 0])?;
        let hp = column([1, 0])?;
        let hx = 0.5 * (hp - hm);
        let hxx = hp - 2.0 * h0 + hm;
        Some(-hxx / (1.0 + hx * hx).powf(1.5))
    } else {
        let mut h = [[0.0f64; 3]; 3];
        for (i, row) in h.iter_mut().enumerate() {
            for (j, hij) in row.iter_mut().enumerate() {
                *hij = column([i as i64 - 1, j as i64 - 1])?;
            }
        }
        let hx = 0.5 * (h[2][1] - h[0][1]);
        let hy = 0.5 * (h[1][2] - h[1][0]);
        let hxx = h[2][1] - 2.0 * h[1][1] + h[0][1];
        let hyy = h[1][2] - 2.0 * h[1][1] + h[1][0];
        let hxy = 0.25 * (h[2][2] - h[2][0] - h[0][2] + h[0][0]);
        let num = hxx * (1.0 + hy * hy) + hyy * (1.0 + hx * hx) - 2.0 * hxy * hx * hy;
        Some(-num / (1.0 + hx * hx + hy * hy).powf(1.5))
    }
}

/// Signed curvature of a closed sphere (3D) or circle (2D) surface from its geometry: the surface cells `surf`
/// lie within 1.25 cells of their mean distance from their centroid, and no face neighbor of a surface cell is
/// solid or outside the box. The radius follows from the enclosed volume, liquid `Σ φ` for a drop (the centroid
/// cell is liquid) or gas `Σ (1 − φ)` for a bubble, over the ball of the mean distance plus 2 cells:
/// `V = 4/3 π R³` (3D), `V = π R²` (2D, per cell of depth), accurate to `O(Δx²)` (test run: 0.05 % at
/// `R = 5`). Returns `+κ` for a drop and `−κ` for a bubble, `κ = 2/R` (3D) or `1/R` (2D).
pub fn sphere_fit_curvature(
    dims: [u32; 3],
    flags: &[u32],
    phi: &[f32],
    surf: &[usize],
) -> Option<f64> {
    let d3 = dims[2] > 1;
    let nd = if d3 { 3 } else { 2 };
    if surf.len() < 8 {
        return None;
    }
    let mut c = [0.0f64; 3];
    for &n in surf {
        let p = coords(n, dims);
        // closed: every face neighbor inside the box and not solid
        for a in 0..nd {
            for s in [-1i64, 1] {
                let mut d = [0i64; 3];
                d[a] = s;
                let m = shifted(p, d, dims)?;
                if (flags[m] & MASK_BOUNDARY) == CELL_SOLID {
                    return None;
                }
            }
        }
        for a in 0..nd {
            c[a] += p[a] as f64 + 0.5;
        }
    }
    let inv = 1.0 / surf.len() as f64;
    for ca in c.iter_mut().take(nd) {
        *ca *= inv;
    }
    if !d3 {
        c[2] = 0.5;
    }
    let dist = |n: usize| -> f64 {
        let p = coords(n, dims);
        (0..nd)
            .map(|a| (p[a] as f64 + 0.5 - c[a]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let r_mean = surf.iter().map(|&n| dist(n)).sum::<f64>() * inv;
    if surf.iter().any(|&n| (dist(n) - r_mean).abs() > 1.25) {
        return None;
    }
    let pc = [
        c[0].floor() as usize,
        c[1].floor() as usize,
        if d3 { c[2].floor() as usize } else { 0 },
    ];
    let nc = lin(pc, dims);
    if !is_fluid_or_moving(flags[nc]) {
        return None;
    }
    let drop = phi[nc] >= 0.5;
    let rb = r_mean + 2.0;
    let lo = |a: usize| ((c[a] - rb).floor().max(0.0)) as usize;
    let hi = |a: usize| ((c[a] + rb).ceil() as usize).min(dims[a] as usize);
    let (z0, z1) = if d3 { (lo(2), hi(2)) } else { (0, 1) };
    let mut vol = 0.0f64;
    for z in z0..z1 {
        for y in lo(1)..hi(1) {
            for x in lo(0)..hi(0) {
                let n = lin([x, y, z], dims);
                if !is_fluid_or_moving(flags[n]) {
                    continue;
                }
                let r2 = (x as f64 + 0.5 - c[0]).powi(2)
                    + (y as f64 + 0.5 - c[1]).powi(2)
                    + if d3 {
                        (z as f64 + 0.5 - c[2]).powi(2)
                    } else {
                        0.0
                    };
                if r2 > rb * rb {
                    continue;
                }
                let f = (phi[n] as f64).clamp(0.0, 1.0);
                vol += if drop { f } else { 1.0 - f };
            }
        }
    }
    if vol <= 0.0 {
        return None;
    }
    let (r, k) = if d3 {
        let r = (3.0 * vol / (4.0 * std::f64::consts::PI)).cbrt();
        (r, 2.0 / r)
    } else {
        let r = (vol / std::f64::consts::PI).sqrt();
        (r, 1.0 / r)
    };
    // the volume radius must agree with the shell it came from
    if (r - r_mean).abs() > 1.5 {
        return None;
    }
    Some(if drop { k } else { -k })
}

/// Young–Laplace initial pressure of the free-surface liquid (`σ` in lattice units): every connected liquid
/// region (`FS_FLUID` / `FS_INTERFACE` cells, face-connected) gets `ρ += 3 σ κ̄`, `κ̄` the mean curvature of its
/// surface, so its pressure matches the density `1 + 3 σ κ` the free-surface step imposes at the interface.
/// `κ̄` is the cell-weighted mean over the connected pieces of the region's surface (interface cells,
/// 8- / 26-connected): a closed sphere or circle by [`sphere_fit_curvature`] (a scene drop or bubble), any
/// other piece by the mean of [`hf_curvature`] over its cells. A free drop is then uniform at `1 + 3 σ κ̄`; on top
/// of the hydrostatic start (call [`hydrostatic_free_surface`] first) a drop resting on a wall gets hydrostatic
/// plus Laplace pressure. A flat pool gets `κ̄ ≈ 0`. The change is limited to `|Δρ| ≤ 0.5`; masses follow
/// (`m = ρ` liquid, `m = φ ρ` interface). A region that crosses a periodic face is treated as two.
pub fn laplace_free_surface(
    dims: [u32; 3],
    flags: &[u32],
    phi: &[f32],
    sigma: f32,
    rho: &mut [f32],
    mass: &mut [f32],
) -> Vec<LaplaceRegion> {
    let n_cells = (dims[0] as usize) * (dims[1] as usize) * (dims[2] as usize);
    let mut out = Vec::new();
    if sigma <= 0.0 || !sigma.is_finite() || flags.len() != n_cells {
        return out;
    }
    let d3 = dims[2] > 1;
    let nd = if d3 { 3 } else { 2 };
    const NONE: u32 = u32::MAX;
    let mut label = vec![NONE; n_cells];
    let mut surf_seen = vec![false; n_cells];
    let mut stack: Vec<usize> = Vec::new();
    let mut next = 0u32;
    for seed in 0..n_cells {
        if label[seed] != NONE || !is_liquid(flags[seed]) {
            continue;
        }
        // 1. the region: face-connected liquid cells
        let mut cells: Vec<usize> = Vec::new();
        label[seed] = next;
        stack.push(seed);
        while let Some(n) = stack.pop() {
            cells.push(n);
            let p = coords(n, dims);
            for a in 0..nd {
                for s in [-1i64, 1] {
                    let mut d = [0i64; 3];
                    d[a] = s;
                    if let Some(m) = shifted(p, d, dims)
                        && label[m] == NONE
                        && is_liquid(flags[m])
                    {
                        label[m] = next;
                        stack.push(m);
                    }
                }
            }
        }
        // 2. the pieces of its surface: interface cells of the region, 8- / 26-connected
        let mut k_sum = 0.0f64;
        let mut w_sum = 0.0f64;
        let mut n_surf = 0usize;
        let mut geometric = true;
        for &s0 in &cells {
            if surf_seen[s0] || (flags[s0] & FS_MASK) != FS_INTERFACE {
                continue;
            }
            let mut surf: Vec<usize> = Vec::new();
            surf_seen[s0] = true;
            stack.push(s0);
            while let Some(n) = stack.pop() {
                surf.push(n);
                let p = coords(n, dims);
                let zr = if d3 { -1i64..=1 } else { 0i64..=0 };
                for dz in zr {
                    for dy in -1i64..=1 {
                        for dx in -1i64..=1 {
                            if let Some(m) = shifted(p, [dx, dy, dz], dims)
                                && !surf_seen[m]
                                && label[m] == next
                                && (flags[m] & FS_MASK) == FS_INTERFACE
                            {
                                surf_seen[m] = true;
                                stack.push(m);
                            }
                        }
                    }
                }
            }
            n_surf += surf.len();
            let k_piece = match sphere_fit_curvature(dims, flags, phi, &surf) {
                Some(k) => Some(k),
                None => {
                    geometric = false;
                    let (mut s, mut c) = (0.0f64, 0usize);
                    for &n in &surf {
                        if let Some(k) = hf_curvature(dims, flags, phi, n) {
                            s += k;
                            c += 1;
                        }
                    }
                    if c > 0 { Some(s / c as f64) } else { None }
                }
            };
            if let Some(k) = k_piece {
                k_sum += k * surf.len() as f64;
                w_sum += surf.len() as f64;
            }
        }
        let kappa = if w_sum > 0.0 { k_sum / w_sum } else { 0.0 };
        let d_rho = (3.0 * sigma as f64 * kappa).clamp(-0.5, 0.5);
        if d_rho != 0.0 {
            for &n in &cells {
                let r = rho[n] + d_rho as f32;
                rho[n] = r;
                mass[n] = if (flags[n] & FS_MASK) == FS_INTERFACE {
                    (phi[n] as f64).clamp(0.0, 1.0) as f32 * r
                } else {
                    r
                };
            }
        }
        out.push(LaplaceRegion {
            cells: cells.len(),
            surface_cells: n_surf,
            kappa,
            from_geometry: geometric && w_sum > 0.0,
        });
        next += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flags::{CELL_FLUID, FS_FLUID, CELL_EQUIL};

    #[test]
    fn smoothstep_ends_and_monotone() {
        assert_eq!(smoothstep5(0.0), 0.0);
        assert_eq!(smoothstep5(1.0), 1.0);
        assert!((smoothstep5(0.5) - 0.5).abs() < 1e-12);
        let mut prev = 0.0;
        for i in 1..=100 {
            let s = smoothstep5(i as f64 / 100.0);
            assert!(s >= prev);
            prev = s;
        }
        // zero slope at both ends
        assert!(smoothstep5(1e-3) < 1e-8);
        assert!(1.0 - smoothstep5(1.0 - 1e-3) < 1e-8);
    }

    #[test]
    fn chunks_cover_the_ramp_and_accelerate_to_the_target() {
        for ramp in [1u64, 7, 128, 519, 1039, 100_000] {
            let mut t = 0u64;
            let mut u = 0.0f64;
            while t < ramp {
                let (t0, t1) = ramp_chunk(t, ramp);
                assert_eq!(t0, t);
                assert!(t1 > t0 && t1 <= ramp);
                let (mid, acc) = chunk_factors(t0, t1, ramp);
                assert!((0.0..=1.0).contains(&mid));
                u += acc * (t1 - t0) as f64;
                t = t1;
            }
            assert!((u - 1.0).abs() < 1e-12, "ramp {ramp}: velocity {u}");
            assert!(ramp.div_ceil(ramp_chunk_len(ramp)) <= RAMP_UPDATES);
        }
    }

    #[test]
    fn single_phase_gradient_balances_the_force() {
        let dims = [4u32, 6, 5];
        let n = 4 * 6 * 5;
        let mut flags = vec![CELL_FLUID; n];
        flags[0] = CELL_SOLID;
        flags[1] = CELL_EQUIL;
        let mut rho = vec![1.0f32; n];
        // a far-field face cell with its own prescribed density keeps it, the profile on top
        rho[1] = 1.01;
        let f = [0.0f32, -2e-5, 1e-5];
        let mut flat = vec![1.0f32; n];
        hydrostatic_single_phase(dims, &flags, f, &mut flat);
        hydrostatic_single_phase(dims, &flags, f, &mut rho);
        assert_eq!(rho[0], 1.0);
        assert!(((rho[1] - flat[1]) as f64 - 0.01).abs() < 1e-6);
        rho[1] = flat[1];
        let at = |x: usize, y: usize, z: usize| rho[(z * 6 + y) * 4 + x] as f64;
        assert!(((at(2, 3, 2) - at(2, 2, 2)) - 3.0 * -2e-5).abs() < 1e-6);
        assert!(((at(2, 2, 3) - at(2, 2, 2)) - 3.0 * 1e-5).abs() < 1e-6);
        let mean: f64 = rho.iter().skip(1).map(|&r| r as f64).sum::<f64>() / (n - 1) as f64;
        assert!((mean - 1.0).abs() < 1e-5);
    }

    #[test]
    fn free_surface_column_on_a_floor_and_a_falling_drop() {
        // two columns along z (x = 0: tank on a floor, x = 1: a drop with gas below it)
        let dims = [2u32, 1, 12];
        let n = 2 * 12;
        let idx = |x: usize, z: usize| z * 2 + x;
        let mut flags = vec![CELL_FLUID | FS_GAS; n];
        let mut phi = vec![0.0f32; n];
        flags[idx(0, 0)] = CELL_SOLID;
        for z in 1..7 {
            flags[idx(0, z)] = CELL_FLUID | FS_FLUID;
            phi[idx(0, z)] = 1.0;
        }
        flags[idx(0, 7)] = CELL_FLUID | FS_INTERFACE;
        phi[idx(0, 7)] = 0.5;
        flags[idx(1, 4)] = CELL_FLUID | FS_INTERFACE;
        phi[idx(1, 4)] = 1.0;
        for z in 5..8 {
            flags[idx(1, z)] = CELL_FLUID | FS_FLUID;
            phi[idx(1, z)] = 1.0;
        }
        flags[idx(1, 8)] = CELL_FLUID | FS_INTERFACE;
        phi[idx(1, 8)] = 0.5;
        let mut rho = vec![1.0f32; n];
        let mut mass: Vec<f32> = phi.clone();
        let g = 1e-3f32;
        let set = hydrostatic_free_surface(dims, &flags, [0.0, 0.0, -g], &phi, &mut rho, &mut mass);
        assert_eq!(set, 7);
        // surface at η = 7.5: the cell at z = 1 (center 1.5) is 6 cells deep
        assert!((rho[idx(0, 1)] as f64 - (1.0 + 3.0 * 1e-3 * 6.0)).abs() < 1e-6);
        assert_eq!(mass[idx(0, 1)], rho[idx(0, 1)]);
        // the interface cell's center lies at the surface
        assert!((rho[idx(0, 7)] - 1.0).abs() < 1e-6);
        assert!((mass[idx(0, 7)] - 0.5 * rho[idx(0, 7)]).abs() < 1e-7);
        // the drop is in free fall: no gradient
        for z in 4..9 {
            assert_eq!(rho[idx(1, z)], 1.0);
        }
        // the same tank with the force along +z and the floor on top
        let mut flags2 = vec![CELL_FLUID | FS_GAS; 12];
        let mut phi2 = vec![0.0f32; 12];
        flags2[11] = CELL_SOLID;
        for z in 5..11 {
            flags2[z] = CELL_FLUID | FS_FLUID;
            phi2[z] = 1.0;
        }
        flags2[4] = CELL_FLUID | FS_INTERFACE;
        phi2[4] = 0.5;
        let mut rho2 = vec![1.0f32; 12];
        let mut mass2 = phi2.clone();
        hydrostatic_free_surface(
            [1, 1, 12],
            &flags2,
            [0.0, 0.0, g],
            &phi2,
            &mut rho2,
            &mut mass2,
        );
        assert!((rho2[10] as f64 - (1.0 + 3.0 * 1e-3 * 6.0)).abs() < 1e-6);
    }

    /// Fill levels and phase flags of a ball (2D: disk) of radius `r` at `c` (`bubble`: gas ball in liquid),
    /// with sub-sampled overlap fractions and the one-cell interface barrier of the free-surface start.
    fn ball_field(dims: [u32; 3], c: [f64; 3], r: f64, bubble: bool) -> (Vec<u32>, Vec<f32>) {
        let d3 = dims[2] > 1;
        let n_cells = (dims[0] * dims[1] * dims[2]) as usize;
        let ss = 6usize;
        let mut phi = vec![0.0f32; n_cells];
        for n in 0..n_cells {
            let p = coords(n, dims);
            let mut inside = 0usize;
            let nz_s = if d3 { ss } else { 1 };
            for iz in 0..nz_s {
                for iy in 0..ss {
                    for ix in 0..ss {
                        let x = p[0] as f64 + (ix as f64 + 0.5) / ss as f64 - c[0];
                        let y = p[1] as f64 + (iy as f64 + 0.5) / ss as f64 - c[1];
                        let z = if d3 {
                            p[2] as f64 + (iz as f64 + 0.5) / ss as f64 - c[2]
                        } else {
                            0.0
                        };
                        if x * x + y * y + z * z < r * r {
                            inside += 1;
                        }
                    }
                }
            }
            let f = inside as f32 / (ss * ss * nz_s) as f32;
            phi[n] = if bubble { 1.0 - f } else { f };
        }
        let mut flags: Vec<u32> = phi
            .iter()
            .map(|&f| {
                CELL_FLUID
                    | if f >= 1.0 {
                        FS_FLUID
                    } else if f > 0.0 {
                        FS_INTERFACE
                    } else {
                        FS_GAS
                    }
            })
            .collect();
        let snapshot = flags.clone();
        for n in 0..n_cells {
            if (snapshot[n] & FS_MASK) != FS_FLUID {
                continue;
            }
            let p = coords(n, dims);
            let zr = if d3 { -1i64..=1 } else { 0i64..=0 };
            let mut gas_nb = false;
            for dz in zr {
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        if let Some(m) = shifted(p, [dx, dy, dz], dims) {
                            gas_nb |= (snapshot[m] & FS_MASK) == FS_GAS;
                        }
                    }
                }
            }
            if gas_nb {
                flags[n] = CELL_FLUID | FS_INTERFACE;
            }
        }
        (flags, phi)
    }

    fn mean_hf(dims: [u32; 3], flags: &[u32], phi: &[f32]) -> (f64, usize) {
        let (mut s, mut c) = (0.0, 0usize);
        for n in 0..flags.len() {
            if (flags[n] & FS_MASK) == FS_INTERFACE
                && let Some(k) = hf_curvature(dims, flags, phi, n)
            {
                s += k;
                c += 1;
            }
        }
        (s / c.max(1) as f64, c)
    }

    #[test]
    fn height_function_curvature_of_circles_and_spheres() {
        // 2D drop and bubble, R = 10: κ = ±1/R (numpy port of this routine: +1.050/R and −0.976/R; mean
        // within 1–4 % for R = 5 … 20 over the partly filled cells alone)
        let d2 = [48u32, 48, 1];
        let (fl, ph) = ball_field(d2, [24.3, 23.7, 0.5], 10.0, false);
        let (k, c) = mean_hf(d2, &fl, &ph);
        assert!(c > 40, "valid cells {c}");
        assert!((k * 10.0 - 1.0).abs() < 0.08, "2D drop κR = {}", k * 10.0);
        let (fl, ph) = ball_field(d2, [24.3, 23.7, 0.5], 10.0, true);
        let (k, _) = mean_hf(d2, &fl, &ph);
        assert!((k * 10.0 + 1.0).abs() < 0.08, "2D bubble κR = {}", k * 10.0);
        // 3D drop and bubble, R = 8: κ = ±2/R
        let d3 = [32u32, 32, 32];
        let (fl, ph) = ball_field(d3, [16.2, 15.7, 16.4], 8.0, false);
        let (k, c) = mean_hf(d3, &fl, &ph);
        assert!(c > 300, "valid cells {c}");
        assert!((k * 4.0 - 1.0).abs() < 0.05, "3D drop κR/2 = {}", k * 4.0);
        let (fl, ph) = ball_field(d3, [16.2, 15.7, 16.4], 8.0, true);
        let (k, _) = mean_hf(d3, &fl, &ph);
        assert!((k * 4.0 + 1.0).abs() < 0.05, "3D bubble κR/2 = {}", k * 4.0);
        // a flat surface has no curvature
        let mut flags = vec![CELL_FLUID | FS_GAS; 16 * 16];
        let mut phi = vec![0.0f32; 16 * 16];
        for y in 0..8 {
            for x in 0..16 {
                flags[y * 16 + x] = CELL_FLUID | if y == 7 { FS_INTERFACE } else { FS_FLUID };
                phi[y * 16 + x] = if y == 7 { 0.4 } else { 1.0 };
            }
        }
        let k = hf_curvature([16, 16, 1], &flags, &phi, 7 * 16 + 8).unwrap();
        assert!(k.abs() < 1e-12);
    }

    #[test]
    fn sphere_fit_gives_exact_curvature_and_sign() {
        let surface = |flags: &[u32]| -> Vec<usize> {
            (0..flags.len())
                .filter(|&n| (flags[n] & FS_MASK) == FS_INTERFACE)
                .collect()
        };
        for (dims, c, r) in [
            ([40u32, 40, 1], [20.3, 19.6, 0.5], 6.0),
            ([40, 40, 1], [20.3, 19.6, 0.5], 12.0),
            ([28, 28, 28], [14.2, 13.7, 14.4], 6.0),
        ] {
            let nd = if dims[2] > 1 { 2.0 } else { 1.0 };
            let exact = nd / r;
            let (fl, ph) = ball_field(dims, c, r, false);
            let k = sphere_fit_curvature(dims, &fl, &ph, &surface(&fl)).expect("drop is a sphere");
            assert!(
                (k / exact - 1.0).abs() < 0.01,
                "drop R = {r}: κ = {k} vs {exact}"
            );
            let (fl, ph) = ball_field(dims, c, r, true);
            let k =
                sphere_fit_curvature(dims, &fl, &ph, &surface(&fl)).expect("bubble is a sphere");
            assert!(
                (k / -exact - 1.0).abs() < 0.01,
                "bubble R = {r}: κ = {k} vs {}",
                -exact
            );
        }
        // an ellipse (axes 15.6 and 9.2) is not a circle
        let dims = [48u32, 48, 1];
        let n_cells = 48 * 48;
        let mut phi = vec![0.0f32; n_cells];
        for (n, f) in phi.iter_mut().enumerate() {
            let p = coords(n, dims);
            let mut inside = 0;
            for iy in 0..6 {
                for ix in 0..6 {
                    let x = (p[0] as f64 + (ix as f64 + 0.5) / 6.0 - 24.0) / 15.6;
                    let y = (p[1] as f64 + (iy as f64 + 0.5) / 6.0 - 24.0) / 9.2;
                    if x * x + y * y < 1.0 {
                        inside += 1;
                    }
                }
            }
            *f = inside as f32 / 36.0;
        }
        let flags: Vec<u32> = phi
            .iter()
            .map(|&f| {
                CELL_FLUID
                    | if f >= 1.0 {
                        FS_FLUID
                    } else if f > 0.0 {
                        FS_INTERFACE
                    } else {
                        FS_GAS
                    }
            })
            .collect();
        assert!(sphere_fit_curvature(dims, &flags, &phi, &surface(&flags)).is_none());
    }

    #[test]
    fn laplace_start_of_drops_bubbles_and_pools() {
        let sigma = 0.01f32;
        // free 2D drop, R = 10: ρ = 1 + 3σ/R everywhere in the drop, from the geometry
        let dims = [48u32, 48, 1];
        let (fl, ph) = ball_field(dims, [24.3, 23.7, 0.5], 10.0, false);
        let mut rho = vec![1.0f32; fl.len()];
        let mut mass: Vec<f32> = ph.iter().map(|&f| f.min(1.0)).collect();
        let regs = laplace_free_surface(dims, &fl, &ph, sigma, &mut rho, &mut mass);
        assert_eq!(regs.len(), 1);
        assert!(regs[0].from_geometry);
        let exact = 1.0 + 3.0 * sigma as f64 / 10.0;
        let center = 23 * 48 + 24;
        assert!(
            (rho[center] as f64 - exact).abs() < 1e-3 * (exact - 1.0),
            "ρ = {}",
            rho[center]
        );
        for n in 0..fl.len() {
            match fl[n] & FS_MASK {
                FS_INTERFACE => {
                    assert!((rho[n] - rho[center]).abs() < 1e-7);
                    assert!((mass[n] - ph[n] * rho[n]).abs() < 1e-6);
                }
                FS_FLUID => assert_eq!(mass[n], rho[n]),
                _ => assert_eq!(rho[n], 1.0),
            }
        }
        // 3D bubble in a liquid box closed by walls: the liquid is under-pressured by 2σ/R
        let dims = [28u32, 28, 28];
        let (mut fl, ph) = ball_field(dims, [14.2, 13.7, 14.4], 6.0, true);
        for n in 0..fl.len() {
            let p = coords(n, dims);
            if p.iter().any(|&v| v == 0 || v == 27) {
                fl[n] = CELL_SOLID;
            }
        }
        let mut rho = vec![1.0f32; fl.len()];
        let mut mass = rho.clone();
        let regs = laplace_free_surface(dims, &fl, &ph, sigma, &mut rho, &mut mass);
        assert_eq!(regs.len(), 1);
        assert!(regs[0].from_geometry && regs[0].kappa < 0.0);
        let exact = 1.0 - 3.0 * sigma as f64 * 2.0 / 6.0;
        let corner = lin([2, 2, 2], dims);
        assert!(
            (rho[corner] as f64 - exact).abs() < 1e-2 * (1.0 - exact),
            "ρ = {}",
            rho[corner]
        );
        // flat pool on a floor: nothing to add (and the hydrostatic profile stays as it is)
        let (nx, ny) = (24usize, 16usize);
        let mut flags = vec![CELL_FLUID | FS_GAS; nx * ny];
        let mut phi = vec![0.0f32; nx * ny];
        for x in 0..nx {
            flags[x] = CELL_SOLID;
            for y in 1..8 {
                flags[y * nx + x] = CELL_FLUID | if y == 7 { FS_INTERFACE } else { FS_FLUID };
                phi[y * nx + x] = if y == 7 { 0.5 } else { 1.0 };
            }
        }
        let mut rho = vec![1.0f32; nx * ny];
        let mut mass = phi.clone();
        hydrostatic_free_surface(
            [nx as u32, ny as u32, 1],
            &flags,
            [0.0, -1e-3, 0.0],
            &phi,
            &mut rho,
            &mut mass,
        );
        let before = rho.clone();
        let regs = laplace_free_surface(
            [nx as u32, ny as u32, 1],
            &flags,
            &phi,
            sigma,
            &mut rho,
            &mut mass,
        );
        assert_eq!(regs.len(), 1);
        assert!(!regs[0].from_geometry);
        assert!(regs[0].kappa.abs() < 1e-9);
        assert_eq!(rho, before);
        // no surface tension: untouched
        let mut rho2 = rho.clone();
        assert!(
            laplace_free_surface(
                [nx as u32, ny as u32, 1],
                &flags,
                &phi,
                0.0,
                &mut rho2,
                &mut mass
            )
            .is_empty()
        );
        assert_eq!(rho2, rho);
    }

    #[test]
    fn sessile_drop_gets_hydrostatic_plus_laplace_pressure() {
        // half disk R = 10 resting on a floor (y = 0 solid): curvature from the height function (the surface is
        // not closed), ρ = hydrostatic + 3σκ̄ with κ̄ close to 1/R
        let (nx, ny) = (48usize, 24usize);
        let dims = [nx as u32, ny as u32, 1];
        let (mut fl, ph) = ball_field(dims, [24.0, 1.0, 0.5], 10.0, false);
        for x in 0..nx {
            fl[x] = CELL_SOLID;
        }
        let mut rho = vec![1.0f32; fl.len()];
        let mut mass: Vec<f32> = ph.iter().map(|&f| f.min(1.0)).collect();
        let g = 1e-5f32;
        hydrostatic_free_surface(dims, &fl, [0.0, -g, 0.0], &ph, &mut rho, &mut mass);
        let hydro = rho.clone();
        let sigma = 0.01f32;
        let regs = laplace_free_surface(dims, &fl, &ph, sigma, &mut rho, &mut mass);
        assert_eq!(regs.len(), 1);
        assert!(!regs[0].from_geometry);
        let k = regs[0].kappa;
        assert!(
            k > 0.0 && (k * 10.0 - 1.0).abs() < 0.2,
            "sessile κR = {}",
            k * 10.0
        );
        let n = nx + 24;
        assert!(hydro[n] > 1.0);
        assert!(((rho[n] - hydro[n]) as f64 - 3.0 * sigma as f64 * k).abs() < 1e-6);
    }

    #[test]
    fn liquid_under_a_hull_has_the_pressure_of_the_open_liquid() {
        // 2D tank 12 × 12, force −y, floor y = 0; liquid up to η = 7.5 (interface row y = 7, φ = 0.5); a hull
        // (solid) over x = 6 … 8, y = 5 … 9 caps the columns below it at y = 4
        let (nx, ny) = (12usize, 12usize);
        let dims = [nx as u32, ny as u32, 1];
        let at = |x: usize, y: usize| y * nx + x;
        let mut flags = vec![CELL_FLUID | FS_GAS; nx * ny];
        let mut phi = vec![0.0f32; nx * ny];
        for x in 0..nx {
            flags[at(x, 0)] = CELL_SOLID;
            for y in 1..8 {
                flags[at(x, y)] = CELL_FLUID | if y == 7 { FS_INTERFACE } else { FS_FLUID };
                phi[at(x, y)] = if y == 7 { 0.5 } else { 1.0 };
            }
        }
        for x in 6..9 {
            for y in 5..10 {
                flags[at(x, y)] = CELL_SOLID;
                phi[at(x, y)] = 0.0;
            }
        }
        let mut rho = vec![1.0f32; nx * ny];
        let mut mass = phi.clone();
        let g = 1e-3f32;
        hydrostatic_free_surface(dims, &flags, [0.0, -g, 0.0], &phi, &mut rho, &mut mass);
        for y in 1..5 {
            let open = rho[at(2, y)];
            let under = rho[at(7, y)];
            assert!(
                (under - open).abs() < 1e-6,
                "y = {y}: under the hull {under} vs open {open}"
            );
            assert!((open as f64 - (1.0 + 3.0 * 1e-3 * (7.5 - (y as f64 + 0.5)))).abs() < 1e-6);
        }
        // a full closed tank (no free surface) takes its lid as the surface
        let mut flags2 = vec![CELL_FLUID | FS_FLUID; 3 * 6];
        let phi2 = vec![1.0f32; 3 * 6];
        for x in 0..3 {
            flags2[x] = CELL_SOLID;
            flags2[5 * 3 + x] = CELL_SOLID;
        }
        let mut rho2 = vec![1.0f32; 18];
        let mut mass2 = phi2.clone();
        hydrostatic_free_surface(
            [3, 6, 1],
            &flags2,
            [0.0, -g, 0.0],
            &phi2,
            &mut rho2,
            &mut mass2,
        );
        // the top liquid cell (y = 4, center 4.5) lies half a cell below the lid at η = 5
        assert!((rho2[4 * 3 + 1] as f64 - (1.0 + 3.0 * 1e-3 * 0.5)).abs() < 1e-6);
    }
}
