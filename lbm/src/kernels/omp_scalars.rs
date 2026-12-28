//! CubeCL transported-scalar and passive-enthalpy finite-volume kernels
//! (`sc_step`, `sc_bflux`, `sc_mass`, `sc_set`) coupled conservatively to Esoteric Pull LBM
//! mass fluxes.
//!
//! Buffer layouts (`lbm/PROTOCOL.md`):
//! - `y`, `yn`: `(ns + nt) * N` `f32` SoA scalar planes (`ns <= 16` species mass fractions `Y_k`,
//!   optional passive temperature deviation `theta = T - 1` at plane `ns` when `nt == 1`).
//! - `sid`: `N` `u32` per-cell 1-based source row index (`0` = no source).
//! - `tab`: `n_rows * (3 + ns)` `f32` source table `[S, H, T_src_m1, Y_src_0..Y_src_{ns-1}]`.
//! - `mcell`: `N` `f32` cell lattice mass (`1.0` on `CELL_SOLID`).
//! - `cmax_bits`: `1` `Atomic<u32>` holding max non-negative `f32` positivity rate as `u32` bits.
//! - `bcells`: `nb` `u32` linear indices of fluid cells adjacent to `CELL_EQUIL` farfield cells.
//! - `bacc`: `nb * 2 * (ns + nt)` `f32` net boundary flux and inflow-only accumulators.
//!
//! References:
//! - B. van Leer, "Towards the ultimate conservative difference scheme. II. Monotonicity and
//!   conservation combined in a second-order scheme," J. Comput. Phys. 14, 361–370, 1974.
//! - P. V. Danckwerts, "Continuous flow systems: Distribution of residence times,"
//!   Chem. Eng. Sci. 2, 1–13, 1953 (Danckwerts inflow/outflow boundary conditions).

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::flags::{CELL_EQUIL, CELL_FLUID, CELL_MOVING, CELL_SOLID, MASK_BOUNDARY};
use crate::gpu::staging::HostStaging;
use crate::kernels::core::{
    CoreLaunchCfg, InteriorBox, box_dispatch, calc_feq_shifted, decode_ddf_elem, esoteric_slot, lattice_cx, lattice_cy,
    lattice_cz, lattice_neighbor_indices, lattice_neighbor_indices_linear, lattice_q, lattice_w, load_neighbor_idx,
    store_neighbor_idx,
};
use crate::kernels::les;
use crate::lattice::opposite;

pub const SC_MAX_SPECIES: u32 = 16;
pub const SC_MAX_PLANES: usize = 17;

const SC_LIST_WORKGROUP: u32 = 128;
const SC_MAX_GRID_X: u32 = 32768;
const SC_MASS_WORKGROUP: u32 = 256;
const SC_MASS_MAX_GROUPS: u32 = 32768;

/// Scalar transport parameters for `sc_step`, `sc_bflux`, `sc_mass`, and `sc_set`.
///
/// Effective lattice scalar diffusivity:
/// - Molecular: `D_y` (species), `D_t` (passive temperature), equivalent to LBM scalar relaxation
///   time `tau_s = 3 * D_mol + 0.5`.
/// - Subgrid LES (`sc_t > 0` with `cfg.les`): `D_eff = D_mol + nu_sgs / sc_t` where
///   `nu_sgs = (tau_eff - tau_0) / 3` from Smagorinsky–Lilly LES (equivalent to
///   `tau_s = 3 * (D_mol + D_t) + 0.5`).
/// - Constant volumetric source (`has_vol_src`): `tab[vol_src_off + k]` adds `s_lat` per LBM step
///   to species `k` in fluid cells (with `s_lat = dt_phys`, evolves Local Mean Age of Air
///   `d(tau)/dt + u·grad(tau) = div(D_eff grad(tau)) + 1`).
#[derive(Clone, Copy, Debug)]
pub struct ScalarsLaunchCfg {
    pub ns: u32,
    pub nt: u32,
    pub d_y: f32,
    pub d_t: f32,
    /// Turbulent Schmidt number `Sc_t` (`<= 0` disables subgrid scalar diffusivity `nu_sgs / Sc_t`).
    pub sc_t: f32,
    /// Offset in `tab` where the `ns` per-species volumetric source rates `s_lat` are stored.
    pub vol_src_off: u32,
    /// Whether any species has a nonzero constant volumetric source (`SCALAR_SOURCE`).
    pub has_vol_src: bool,
}

impl ScalarsLaunchCfg {
    #[inline]
    pub const fn new(ns: u32, nt: u32, d_y: f32, d_t: f32) -> Self {
        Self { ns, nt, d_y, d_t, sc_t: 0.0, vol_src_off: 0, has_vol_src: false }
    }
}

#[inline]
fn list_dispatch(n_items: u32) -> (CubeCount, CubeDim) {
    let n_groups = n_items.div_ceil(SC_LIST_WORKGROUP).max(1);
    let gx = n_groups.min(SC_MAX_GRID_X);
    let gy = n_groups.div_ceil(SC_MAX_GRID_X);
    (CubeCount::Static(gx, gy, 1), CubeDim::new_1d(SC_LIST_WORKGROUP))
}

#[cube]
fn sc_is_fluid_flag(f: u32) -> bool {
    let bo = f & comptime!(MASK_BOUNDARY);
    bo == comptime!(CELL_FLUID) || bo == comptime!(CELL_MOVING)
}

#[cube]
fn sc_vl_ratio(num: f32, den: f32, eps: f32) -> f32 {
    let mut res = 2.0_f32;
    if den.abs() >= eps {
        let r = num / den;
        let ar = r.abs();
        res = (r + ar) / (1.0_f32 + ar);
    }
    res
}

#[cube]
fn sc_vl(y_u: f32, y_d: f32, y_uu: f32) -> f32 {
    sc_vl_ratio(y_u - y_uu, y_d - y_u, 1.0e-12_f32)
}

#[cube]
fn sc_at(px: u32, py: u32, pz: u32, dx: i32, dy: i32, dz: i32, nx: u32, ny: u32, nz: u32) -> usize {
    let nx_i = nx as i32;
    let ny_i = ny as i32;
    let nz_i = nz as i32;
    let x = ((((px as i32) + dx) % nx_i) + nx_i) % nx_i;
    let y = ((((py as i32) + dy) % ny_i) + ny_i) % ny_i;
    let z = ((((pz as i32) + dz) % nz_i) + nz_i) % nz_i;
    ((z as usize) * (ny as usize) + (y as usize)) * (nx as usize) + (x as usize)
}

#[cube]
fn sc_src(n: usize, sid: &[u32], tab: &[f32], ns: u32) -> f32 {
    let si = sid[n] as usize;
    let mut res = 0.0_f32;
    if si > 0usize {
        res = tab[(si - 1usize) * (3usize + (ns as usize))];
    }
    res
}

#[cube]
fn sc_cell_fluxes_sgs<F: Float>(
    n: usize,
    j: &Sequence<usize>,
    fi: &[F],
    flags: &[u32],
    sid: &[u32],
    tab: &[f32],
    ns: u32,
    n_cells: usize,
    j_flux: &mut Array<f32>,
    tau0: f32,
    inv_sc_t: f32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] compute_sgs: bool,
) -> (f32, f32) {
    let q = comptime!(lattice_q(lattice));
    let mut f_in = Array::<f32>::new(27usize);
    let mut m = 0.0_f32;
    let mut jx = 0.0_f32;
    let mut jy = 0.0_f32;
    let mut jz = 0.0_f32;

    #[unroll]
    for i in 0usize..q {
        let src_cell = *Sequence::<usize>::index(j, comptime!(load_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, parity));
        let v = decode_ddf_elem::<F>(fi[src_cell + slot * n_cells], fp16s);
        f_in[i] = v;
        m += v + comptime!(lattice_w(lattice, i));
        if comptime!(compute_sgs) {
            jx += comptime!(lattice_cx(lattice, i) as f32) * v;
            jy += comptime!(lattice_cy(lattice, i) as f32) * v;
            jz += comptime!(lattice_cz(lattice, i) as f32) * v;
        }
    }

    let sn = sc_src(n, sid, tab, ns);
    j_flux[0usize] = 0.0_f32;

    #[unroll]
    for i in 1usize..q {
        let q_cell = *Sequence::<usize>::index(j, i);
        if (flags[q_cell] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
            j_flux[i] = 0.0_f32;
        } else {
            let out_cell = *Sequence::<usize>::index(j, comptime!(store_neighbor_idx(i)));
            let out_slot = comptime!(esoteric_slot(i, parity));
            let f_out = decode_ddf_elem::<F>(fi[out_cell + out_slot * n_cells], fp16s);
            let f_opp = f_in[comptime!(opposite(i))];
            let sq = sc_src(q_cell, sid, tab, ns);
            j_flux[i] = f_out - f_opp - (sq - sn) * comptime!(lattice_w(lattice, i));
        }
    }

    let mut d_turb = 0.0_f32;
    if comptime!(compute_sgs) {
        let rho = m.max(1.0e-6_f32);
        let sum_f = rho - 1.0_f32;
        let inv_r = 1.0_f32 / rho;
        let ux = jx * inv_r;
        let uy = jy * inv_r;
        let uz = jz * inv_r;
        let u2 = ux * ux + uy * uy + uz * uz;

        let mut pi_xx = 0.0_f32;
        let mut pi_yy = 0.0_f32;
        let mut pi_zz = 0.0_f32;
        let mut pi_xy = 0.0_f32;
        let mut pi_xz = 0.0_f32;
        let mut pi_yz = 0.0_f32;
        #[unroll]
        for i in 0usize..q {
            let cx = comptime!(lattice_cx(lattice, i) as f32);
            let cy = comptime!(lattice_cy(lattice, i) as f32);
            let cz = comptime!(lattice_cz(lattice, i) as f32);
            let w = comptime!(lattice_w(lattice, i));
            let feq_i = calc_feq_shifted(sum_f, rho, ux, uy, uz, u2, w, cx, cy, cz);
            let fneq = f_in[i] - feq_i;
            pi_xx += comptime!((lattice_cx(lattice, i) * lattice_cx(lattice, i)) as f32) * fneq;
            pi_yy += comptime!((lattice_cy(lattice, i) * lattice_cy(lattice, i)) as f32) * fneq;
            pi_zz += comptime!((lattice_cz(lattice, i) * lattice_cz(lattice, i)) as f32) * fneq;
            pi_xy += comptime!((lattice_cx(lattice, i) * lattice_cy(lattice, i)) as f32) * fneq;
            pi_xz += comptime!((lattice_cx(lattice, i) * lattice_cz(lattice, i)) as f32) * fneq;
            pi_yz += comptime!((lattice_cy(lattice, i) * lattice_cz(lattice, i)) as f32) * fneq;
        }
        let pi_norm = (pi_xx * pi_xx
            + pi_yy * pi_yy
            + pi_zz * pi_zz
            + 2.0_f32 * (pi_xy * pi_xy + pi_xz * pi_xz + pi_yz * pi_yz))
            .sqrt();
        let tau_eff = les::tau_smagorinsky(tau0, rho, pi_norm).clamp(0.51_f32, 5.0_f32);
        let nu_sgs = (tau_eff - tau0).max(0.0_f32) * comptime!(1.0_f32 / 3.0_f32);
        d_turb = nu_sgs * inv_sc_t;
    }

    (m, d_turb)
}

#[cube]
fn sc_cell_fluxes<F: Float>(
    n: usize,
    j: &Sequence<usize>,
    fi: &[F],
    flags: &[u32],
    sid: &[u32],
    tab: &[f32],
    ns: u32,
    n_cells: usize,
    j_flux: &mut Array<f32>,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
) -> f32 {
    let (m, _) = sc_cell_fluxes_sgs::<F>(
        n, j, fi, flags, sid, tab, ns, n_cells, j_flux, 0.5_f32, 0.0_f32, lattice, fp16s, parity, false,
    );
    m
}

#[cube]
fn sc_link_limiters(
    n: usize,
    px: u32,
    py: u32,
    pz: u32,
    cx: i32,
    cy: i32,
    cz: i32,
    q_cell: usize,
    j_l: f32,
    m_u: f32,
    flags: &[u32],
    y: &[f32],
    tab: &[f32],
    vol_src_off: u32,
    ns: u32,
    nt: u32,
    dt: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    n_cells: usize,
    #[comptime] has_vol_src: bool,
) -> (f32, f32, usize, f32, bool) {
    let out = j_l > 0.0_f32;
    let uu = if out {
        sc_at(px, py, pz, -cx, -cy, -cz, nx, ny, nz)
    } else {
        sc_at(px, py, pz, 2_i32 * cx, 2_i32 * cy, 2_i32 * cz, nx, ny, nz)
    };
    let ok = (flags[uu] & comptime!(MASK_BOUNDARY)) != comptime!(CELL_SOLID)
        && (flags[q_cell] & comptime!(MASK_BOUNDARY)) != comptime!(CELL_EQUIL);
    let i_u = if out { n } else { q_cell };
    let i_d = if out { q_cell } else { n };
    let lw = (1.0_f32 - j_l.abs() * dt / m_u.max(1.0e-6_f32)).max(0.0_f32);

    let mut lim = if ok { 2.0_f32 } else { 0.0_f32 };
    if ok && ns > 0u32 {
        // Accumulate rest-species differences directly (`ΔY_rest = -Σ ΔY_k`) rather than
        // subtracting sequentially from `1.0_f32` so 1-ULP rounding in an inert background
        // species cannot flip the shared van Leer limiter depending on species plane order.
        // Species with a constant volumetric source (`SCALAR_SOURCE`, e.g., Local Mean Age of Air)
        // are unbounded passive scalars rather than mass fractions and use an independent limiter.
        let mut dr_d = 0.0_f32;
        let mut dr_u = 0.0_f32;
        let mut s_abs = 0.0_f32;
        let mut s_y = 0.0_f32;
        let mut any_mf = false;
        let mut k = 0usize;
        let ns_u = ns as usize;
        let voff = vol_src_off as usize;
        while k < ns_u {
            let mut is_vol = false;
            if comptime!(has_vol_src) {
                is_vol = tab[voff + k] != 0.0_f32;
            }
            if !is_vol {
                any_mf = true;
                let plane = k * n_cells;
                let y_u = y[plane + i_u];
                let y_d = y[plane + i_d];
                let y_uu = y[plane + uu];
                let dy_d = y_d - y_u;
                let dy_u = y_u - y_uu;
                lim = lim.min(sc_vl_ratio(dy_u, dy_d, 1.0e-12_f32));
                dr_d -= dy_d;
                dr_u -= dy_u;
                s_abs += dy_d.abs();
                s_y += y_u.abs().max(y_d.abs());
            }
            k += 1usize;
        }
        if any_mf {
            let rest_eps = (1.0e-5_f32 * s_abs).max(1.0e-5_f32 * s_y).max(1.0e-12_f32);
            lim = lim.min(sc_vl_ratio(dr_u, dr_d, rest_eps));
        }
    }

    let ps = lim * lw;
    let mut pt = 0.0_f32;
    if ok && nt > 0u32 {
        let plane = (ns as usize) * n_cells;
        pt = sc_vl(y[plane + i_u], y[plane + i_d], y[plane + uu]).min(2.0_f32) * lw;
    }
    (ps, pt, uu, lw, ok)
}

/// Conservative link-flux van Leer FVM substep (`y -> yn`) over all cells.
///
/// Storage buffers: `fi`, `flags`, `y`, `yn`, `sid`, `tab`, `mcell`, `d_turb` (8 buffers total).
#[cube(launch_unchecked)]
pub fn sc_step_kernel<F: Float>(
    fi: &[F],
    flags: &[u32],
    y: &[f32],
    yn: &mut [f32],
    sid: &[u32],
    tab: &[f32],
    mcell: &[f32],
    d_turb: &[f32],
    ns: u32,
    nt: u32,
    d_y: f32,
    d_t: f32,
    dt: f32,
    vol_src_off: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] use_sc_t: bool,
    #[comptime] has_vol_src: bool,
) {
    let lx = ABSOLUTE_POS_X;
    let ly = ABSOLUTE_POS_Y;
    let lz = ABSOLUTE_POS_Z;
    if lx >= inx || ly >= iny || lz >= inz {
        terminate!();
    }
    let x = hx + lx;
    let y_coord = hy + ly;
    let z = hz + lz;

    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let nz_u = nz as usize;
    let n_cells = nx_u * ny_u * nz_u;
    let n = (z as usize * ny_u + y_coord as usize) * nx_u + x as usize;
    let nsc = (ns + nt) as usize;
    let bo = flags[n] & comptime!(MASK_BOUNDARY);

    if bo == comptime!(CELL_EQUIL) {
        let mut k = 0usize;
        while k < nsc {
            let idx = k * n_cells + n;
            yn[idx] = y[idx];
            k += 1usize;
        }
        terminate!();
    }

    let j = lattice_neighbor_indices(x, y_coord, z, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));

    if bo == comptime!(CELL_SOLID) {
        let mut acc = Array::<f32>::new(SC_MAX_PLANES);
        let mut k = 0usize;
        while k < nsc {
            acc[k] = 0.0_f32;
            k += 1usize;
        }
        let mut cnt = 0u32;
        #[unroll]
        for i in 1usize..q {
            let nb = *Sequence::<usize>::index(&j, i);
            if sc_is_fluid_flag(flags[nb]) {
                cnt += 1u32;
                let mut k2 = 0usize;
                while k2 < nsc {
                    acc[k2] += y[k2 * n_cells + nb];
                    k2 += 1usize;
                }
            }
        }
        let mut k3 = 0usize;
        while k3 < nsc {
            let idx = k3 * n_cells + n;
            yn[idx] = if cnt > 0u32 { acc[k3] / (cnt as f32) } else { y[idx] };
            k3 += 1usize;
        }
        terminate!();
    }

    let mut j_flux = Array::<f32>::new(27usize);
    let mn = sc_cell_fluxes::<F>(n, &j, fi, flags, sid, tab, ns, n_cells, &mut j_flux, lattice, fp16s, parity);
    let mut dturb_n = 0.0_f32;
    if comptime!(use_sc_t) {
        dturb_n = d_turb[n];
    }

    let mut a_acc = Array::<f32>::new(SC_MAX_PLANES);
    let mut k0 = 0usize;
    while k0 < nsc {
        a_acc[k0] = 0.0_f32;
        k0 += 1usize;
    }

    let mut sj = 0.0_f32;
    let naxes = if nz > 1u32 { 6usize } else { 4usize };
    let ns_u = ns as usize;
    let voff = vol_src_off as usize;

    #[unroll]
    for i in 1usize..q {
        let q_cell = *Sequence::<usize>::index(&j, i);
        let bq = flags[q_cell] & comptime!(MASK_BOUNDARY);
        if bq != comptime!(CELL_SOLID) {
            let j_l = j_flux[i];
            let out = j_l > 0.0_f32;
            let m_u = if out { mn } else { mcell[q_cell] };
            let cx = comptime!(lattice_cx(lattice, i));
            let cy = comptime!(lattice_cy(lattice, i));
            let cz = comptime!(lattice_cz(lattice, i));
            let (ps, pt, uu, lw, ok) = sc_link_limiters(
                n,
                x,
                y_coord,
                z,
                cx,
                cy,
                cz,
                q_cell,
                j_l,
                m_u,
                flags,
                y,
                tab,
                vol_src_off,
                ns,
                nt,
                dt,
                nx,
                ny,
                nz,
                n_cells,
                has_vol_src,
            );
            let axis = i <= naxes;
            let no_d = !axis || bq == comptime!(CELL_EQUIL);
            let mut dturb_face = 0.0_f32;
            if comptime!(use_sc_t) {
                if !no_d {
                    dturb_face = 0.5_f32 * (dturb_n + d_turb[q_cell]);
                }
            }
            let gy = if no_d { 0.0_f32 } else { d_y + dturb_face };
            let gt = if no_d { 0.0_f32 } else { d_t + dturb_face };

            let mut k = 0usize;
            while k < nsc {
                let plane = k * n_cells;
                let y_p = y[plane + n];
                let y_n = y[plane + q_cell];
                let y_u = if out { y_p } else { y_n };
                let y_d = if out { y_n } else { y_p };
                let th = k >= ns_u;
                let lim = if th {
                    pt
                } else if comptime!(has_vol_src) {
                    if tab[voff + k] != 0.0_f32 {
                        if ok { sc_vl(y_u, y_d, y[plane + uu]).min(2.0_f32) * lw } else { 0.0_f32 }
                    } else {
                        ps
                    }
                } else {
                    ps
                };
                let diff_g = if th { gt } else { gy };
                let yf = y_u + 0.5_f32 * lim * (y_d - y_u);
                a_acc[k] += j_l * (y_p - yf) + diff_g * (y_n - y_p);
                k += 1usize;
            }
            sj += j_l;
        }
    }

    let mut rt = mn - dt * sj;
    let si = sid[n] as usize;
    if si > 0usize {
        let e = (si - 1usize) * (3usize + ns_u);
        let src_m = tab[e];
        rt += dt * src_m;
        let mut ks = 0usize;
        while ks < ns_u {
            a_acc[ks] += src_m * (tab[e + 3usize + ks] - y[ks * n_cells + n]);
            ks += 1usize;
        }
        if nt > 0u32 {
            a_acc[ns_u] += src_m * (tab[e + 2usize] - y[ns_u * n_cells + n]) + tab[e + 1usize];
        }
    }

    let inv_rt = 1.0_f32 / rt.max(1.0e-6_f32);
    let mut kw = 0usize;
    while kw < nsc {
        let idx = kw * n_cells + n;
        let mut s_vol = 0.0_f32;
        if comptime!(has_vol_src) {
            if kw < ns_u {
                s_vol = tab[voff + kw];
            }
        }
        yn[idx] = y[idx] + dt * (a_acc[kw] * inv_rt + s_vol);
        kw += 1usize;
    }
}

/// Accumulates convective far-field scalar boundary fluxes (`net` and `inflow`) over listed
/// boundary fluid cells `cells[0..nb]`.
#[cube(launch_unchecked)]
pub fn sc_bflux_kernel<F: Float>(
    fi: &[F],
    flags: &[u32],
    y: &[f32],
    cells: &[u32],
    acc: &mut [f32],
    sid: &[u32],
    tab: &[f32],
    mcell: &[f32],
    nb: u32,
    ns: u32,
    nt: u32,
    dt: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
) {
    let ib_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(SC_LIST_WORKGROUP) + UNIT_POS;
    if ib_u32 >= nb {
        terminate!();
    }
    let ib = ib_u32 as usize;
    let n = cells[ib] as usize;
    if !sc_is_fluid_flag(flags[n]) {
        terminate!();
    }

    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let n_cells = nx_u * ny_u * (nz as usize);
    let px = (n % nx_u) as u32;
    let py = ((n / nx_u) % ny_u) as u32;
    let pz = (n / (nx_u * ny_u)) as u32;
    if px < hx || px >= hx + inx || py < hy || py >= hy + iny || pz < hz || pz >= hz + inz {
        terminate!();
    }

    let j = lattice_neighbor_indices(px, py, pz, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));
    let mut j_flux = Array::<f32>::new(27usize);
    let mn = sc_cell_fluxes::<F>(n, &j, fi, flags, sid, tab, ns, n_cells, &mut j_flux, lattice, fp16s, parity);

    let ns_u = ns as usize;
    let nsc = (ns + nt) as usize;
    let acc_base = ib * (2usize * nsc);

    #[unroll]
    for i in 1usize..q {
        let q_cell = *Sequence::<usize>::index(&j, i);
        if (flags[q_cell] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_EQUIL) {
            let j_l = j_flux[i];
            let out = j_l > 0.0_f32;
            let m_u = if out { mn } else { mcell[q_cell] };
            let cx = comptime!(lattice_cx(lattice, i));
            let cy = comptime!(lattice_cy(lattice, i));
            let cz = comptime!(lattice_cz(lattice, i));
            let (ps, pt, _, _, _) = sc_link_limiters(
                n, px, py, pz, cx, cy, cz, q_cell, j_l, m_u, flags, y, tab, 0u32, ns, nt, dt, nx, ny, nz, n_cells,
                false,
            );
            let mut k = 0usize;
            while k < nsc {
                let plane = k * n_cells;
                let y_p = y[plane + n];
                let y_n = y[plane + q_cell];
                let y_u = if out { y_p } else { y_n };
                let y_d = if out { y_n } else { y_p };
                let lim = if k >= ns_u { pt } else { ps };
                let yf = y_u + 0.5_f32 * lim * (y_d - y_u);
                let fl = dt * j_l * yf;
                acc[acc_base + k] += fl;
                if fl < 0.0_f32 {
                    acc[acc_base + nsc + k] -= fl;
                }
                k += 1usize;
            }
        }
    }
}

/// Computes per-cell lattice mass `mcell[n]` (and optional Smagorinsky–Lilly subgrid scalar
/// diffusivity `d_turb[n] = nu_sgs / Sc_t` when `use_sc_t` is true) and reduces the maximum
/// positivity rate `(2 * sum_out J_i + sum_axes D_eff) / max(m, 1e-6)` into `cmax_bits[0]` via
/// `u32` bit-max.
#[cube(launch_unchecked)]
pub fn sc_mass_kernel<F: Float>(
    fi: &[F],
    flags: &[u32],
    mcell: &mut [f32],
    cmax_bits: &[Atomic<u32>],
    sid: &[u32],
    tab: &[f32],
    d_turb: &mut [f32],
    d_max: f32,
    tau0: f32,
    inv_sc_t: f32,
    ns: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] subgrid: bool,
    #[comptime] use_sc_t: bool,
) {
    let n_cells = flags.len();
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let hx_u = hx as usize;
    let hy_u = hy as usize;
    let hz_u = hz as usize;
    let inx_u = inx as usize;
    let iny_u = iny as usize;
    let n_sub = inx_u * iny_u * (inz as usize);
    let total_threads = CUBE_COUNT * (comptime!(SC_MASS_WORKGROUP as usize));
    let naxes = if nz > 1u32 { 6usize } else { 4usize };
    let q = comptime!(lattice_q(lattice));
    let mut local_max_bits = 0u32;
    let mut j_flux = Array::<f32>::new(27usize);

    let mut tid = ABSOLUTE_POS;
    while tid < n_sub {
        let n = if comptime!(subgrid) {
            let lx = tid % inx_u;
            let rem = tid / inx_u;
            let ly = rem % iny_u;
            let lz = rem / iny_u;
            let x = hx_u + lx;
            let y = hy_u + ly;
            let z = hz_u + lz;
            (z * ny_u + y) * nx_u + x
        } else {
            tid
        };
        let bo = flags[n] & comptime!(MASK_BOUNDARY);
        if bo == comptime!(CELL_SOLID) {
            mcell[n] = 1.0_f32;
            if comptime!(use_sc_t) {
                d_turb[n] = 0.0_f32;
            }
        } else {
            let j = lattice_neighbor_indices_linear(n, nx, ny, nz, lattice);
            let (m, dt_n) = sc_cell_fluxes_sgs::<F>(
                n, &j, fi, flags, sid, tab, ns, n_cells, &mut j_flux, tau0, inv_sc_t, lattice, fp16s, parity, use_sc_t,
            );
            mcell[n] = m;
            if comptime!(use_sc_t) {
                d_turb[n] = if bo == comptime!(CELL_EQUIL) { 0.0_f32 } else { dt_n };
            }

            if bo != comptime!(CELL_EQUIL) {
                let d_eff = if comptime!(use_sc_t) { d_max + dt_n } else { d_max };
                let mut so = 0.0_f32;
                let mut sg = 0.0_f32;
                #[unroll]
                for i in 1usize..q {
                    let q_cell = *Sequence::<usize>::index(&j, i);
                    if (flags[q_cell] & comptime!(MASK_BOUNDARY)) != comptime!(CELL_SOLID) {
                        so += j_flux[i].max(0.0_f32);
                        if i <= naxes {
                            sg += d_eff;
                        }
                    }
                }
                let mut cm = (2.0_f32 * so + sg) / m.max(1.0e-6_f32);
                if !(cm < 1.0e30_f32) {
                    cm = 1.0e30_f32;
                }
                if cm > 0.0_f32 {
                    let bits = u32::reinterpret(cm);
                    if bits > local_max_bits {
                        local_max_bits = bits;
                    }
                }
            }
        }
        tid += total_threads;
    }

    comptime!(assert_eq!(SC_MASS_WORKGROUP, 256));
    let mut shared = Shared::<[u32]>::new_slice(256usize);
    let upos = UNIT_POS as usize;
    shared[upos] = local_max_bits;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0usize {
        if upos < stride {
            let other = shared[upos + stride];
            if other > shared[upos] {
                shared[upos] = other;
            }
        }
        sync_cube();
        stride /= 2usize;
    }

    if UNIT_POS == 0u32 && shared[0usize] > 0u32 {
        cmax_bits[0usize].fetch_max(shared[0usize]);
    }
}

/// Writes scalar planes `y[k * N + cells[i]] = v[i * nsc + k]` for `i in 0..n_listed`.
#[cube(launch_unchecked)]
pub fn sc_set_kernel(y: &mut [f32], cells: &[u32], v: &[f32], n_listed: u32, nsc: u32, n_cells: u32) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(SC_LIST_WORKGROUP) + UNIT_POS;
    if i_u32 >= n_listed {
        terminate!();
    }
    let i = i_u32 as usize;
    let c = cells[i] as usize;
    let n_tot = n_cells as usize;
    let nsc_u = nsc as usize;
    let mut k = 0usize;
    while k < nsc_u {
        y[k * n_tot + c] = v[i * nsc_u + k];
        k += 1usize;
    }
}

/// Dispatches one conservative scalar advection-diffusion substep (`y -> yn`) inside `ibox`,
/// with optional Smagorinsky–Lilly subgrid scalar diffusivity (`d_turb`) and constant volumetric
/// species sources (`SCALAR_SOURCE`, packed in `tab` at `sc_cfg.vol_src_off`).
#[allow(clippy::too_many_arguments)]
pub fn launch_sc_step_sub_ext(
    client: &Client,
    cfg: CoreLaunchCfg,
    sc_cfg: ScalarsLaunchCfg,
    t: u64,
    dt: f32,
    fi: &Handle,
    flags: &Handle,
    y: &Handle,
    yn: &Handle,
    sid: &Handle,
    tab: &Handle,
    tab_len: usize,
    mcell: &Handle,
    d_turb: Option<&Handle>,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    let nsc = (sc_cfg.ns + sc_cfg.nt) as usize;
    if n_cells == 0 || nsc == 0 || ibox.cells() == 0 {
        return;
    }
    debug_assert!(ibox.hx + ibox.inx <= cfg.nx && ibox.hy + ibox.iny <= cfg.ny && ibox.hz + ibox.inz <= cfg.nz);
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let (cube_count, cube_dim) = box_dispatch(ibox);
    let tab_elems = tab_len.max(1);
    let use_sc_t = cfg.les && sc_cfg.sc_t > 0.0 && d_turb.is_some();
    let (dturb_h, dturb_len) = match d_turb {
        Some(h) if use_sc_t => (h.clone(), n_cells),
        _ => (mcell.clone(), n_cells),
    };

    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
            sc_step_kernel::launch_unchecked::<F>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(y.clone(), nsc * n_cells),
                BufferArg::from_raw_parts(yn.clone(), nsc * n_cells),
                BufferArg::from_raw_parts(sid.clone(), n_cells),
                BufferArg::from_raw_parts(tab.clone(), tab_elems),
                BufferArg::from_raw_parts(mcell.clone(), n_cells),
                BufferArg::from_raw_parts(dturb_h, dturb_len),
                sc_cfg.ns,
                sc_cfg.nt,
                sc_cfg.d_y,
                sc_cfg.d_t,
                dt,
                sc_cfg.vol_src_off,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                ibox.hx,
                ibox.hy,
                ibox.hz,
                ibox.inx,
                ibox.iny,
                ibox.inz,
                lattice,
                fp16s_flag,
                parity,
                use_sc_t,
                sc_cfg.has_vol_src,
            );
        });
    }
}

/// Dispatches one conservative scalar advection-diffusion substep (`y -> yn`) inside `ibox`.
pub fn launch_sc_step_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    sc_cfg: ScalarsLaunchCfg,
    t: u64,
    dt: f32,
    fi: &Handle,
    flags: &Handle,
    y: &Handle,
    yn: &Handle,
    sid: &Handle,
    tab: &Handle,
    tab_len: usize,
    mcell: &Handle,
    ibox: InteriorBox,
) {
    launch_sc_step_sub_ext(client, cfg, sc_cfg, t, dt, fi, flags, y, yn, sid, tab, tab_len, mcell, None, ibox);
}

/// Dispatches one conservative scalar advection-diffusion substep (`y -> yn`).
pub fn launch_sc_step(
    client: &Client,
    cfg: CoreLaunchCfg,
    sc_cfg: ScalarsLaunchCfg,
    t: u64,
    dt: f32,
    fi: &Handle,
    flags: &Handle,
    y: &Handle,
    yn: &Handle,
    sid: &Handle,
    tab: &Handle,
    tab_len: usize,
    mcell: &Handle,
) {
    launch_sc_step_sub_ext(
        client,
        cfg,
        sc_cfg,
        t,
        dt,
        fi,
        flags,
        y,
        yn,
        sid,
        tab,
        tab_len,
        mcell,
        None,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Dispatches `sc_bflux_kernel` over `nb` listed boundary cells filtered to interior box `ibox`.
pub fn launch_sc_bflux_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    sc_cfg: ScalarsLaunchCfg,
    t: u64,
    dt: f32,
    fi: &Handle,
    flags: &Handle,
    y: &Handle,
    cells: &Handle,
    acc: &Handle,
    nb: u32,
    sid: &Handle,
    tab: &Handle,
    tab_len: usize,
    mcell: &Handle,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    let nsc = (sc_cfg.ns + sc_cfg.nt) as usize;
    if n_cells == 0 || nb == 0 || nsc == 0 || ibox.cells() == 0 {
        return;
    }
    debug_assert!(ibox.hx + ibox.inx <= cfg.nx && ibox.hy + ibox.iny <= cfg.ny && ibox.hz + ibox.inz <= cfg.nz);
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let (cube_count, cube_dim) = list_dispatch(nb);
    let tab_elems = tab_len.max(1);
    let nb_u = nb as usize;

    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
            sc_bflux_kernel::launch_unchecked::<F>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(y.clone(), nsc * n_cells),
                BufferArg::from_raw_parts(cells.clone(), nb_u),
                BufferArg::from_raw_parts(acc.clone(), 2 * nsc * nb_u),
                BufferArg::from_raw_parts(sid.clone(), n_cells),
                BufferArg::from_raw_parts(tab.clone(), tab_elems),
                BufferArg::from_raw_parts(mcell.clone(), n_cells),
                nb,
                sc_cfg.ns,
                sc_cfg.nt,
                dt,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                ibox.hx,
                ibox.hy,
                ibox.hz,
                ibox.inx,
                ibox.iny,
                ibox.inz,
                lattice,
                fp16s_flag,
                parity,
            );
        });
    }
}

/// Dispatches `sc_bflux_kernel` over `nb` fluid cells adjacent to `CELL_EQUIL` farfield boundaries.
pub fn launch_sc_bflux(
    client: &Client,
    cfg: CoreLaunchCfg,
    sc_cfg: ScalarsLaunchCfg,
    t: u64,
    dt: f32,
    fi: &Handle,
    flags: &Handle,
    y: &Handle,
    cells: &Handle,
    acc: &Handle,
    nb: u32,
    sid: &Handle,
    tab: &Handle,
    tab_len: usize,
    mcell: &Handle,
) {
    launch_sc_bflux_sub(
        client,
        cfg,
        sc_cfg,
        t,
        dt,
        fi,
        flags,
        y,
        cells,
        acc,
        nb,
        sid,
        tab,
        tab_len,
        mcell,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Enqueues `sc_mass_kernel` over interior box `ibox`, updating `mcell` (and optional `d_turb`
/// when `cfg.les && sc_t > 0.0`) on device and accumulating the maximum positivity rate bits into
/// caller-managed `cmax_handle` (reset to `0` first) without forcing a blocking CPU-GPU sync.
#[allow(clippy::too_many_arguments)]
pub fn enqueue_sc_mass_sub_ext(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    mcell: &Handle,
    cmax_handle: &Handle,
    d_max: f32,
    sid: &Handle,
    tab: &Handle,
    tab_len: usize,
    ns: u32,
    d_turb: Option<&Handle>,
    sc_t: f32,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    let n_sub = ibox.cells();
    if n_cells == 0 || n_sub == 0 {
        return;
    }
    debug_assert!(ibox.hx + ibox.inx <= cfg.nx && ibox.hy + ibox.iny <= cfg.ny && ibox.hz + ibox.inz <= cfg.nz);
    let subgrid = !(ibox.hx == 0
        && ibox.hy == 0
        && ibox.hz == 0
        && ibox.inx == cfg.nx
        && ibox.iny == cfg.ny
        && ibox.inz == cfg.nz);
    HostStaging::write_bytes(client, cmax_handle, bytemuck::cast_slice(&[0_u32]));
    let n_groups = (n_sub as u32).div_ceil(SC_MASS_WORKGROUP).clamp(1, SC_MASS_MAX_GROUPS);
    let cube_dim = CubeDim::new_1d(SC_MASS_WORKGROUP);
    let cube_count = CubeCount::Static(n_groups, 1, 1);
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let tab_elems = tab_len.max(1);
    let use_sc_t = cfg.les && sc_t > 0.0 && d_turb.is_some();
    let inv_sc_t = if use_sc_t { 1.0_f32 / sc_t } else { 0.0_f32 };
    // Never alias `mcell` with `d_turb`: both are `&mut [f32]` storage bindings in `sc_mass_kernel`,
    // and aliasing two read-write storage buffers fails WebGPU/Metal bind-group validation.
    let dummy_dturb = d_turb.is_none().then(|| client.empty(std::mem::size_of::<f32>()));
    let (dturb_h, dturb_len) = match d_turb {
        Some(h) => (h.clone(), n_cells),
        None => (dummy_dturb.as_ref().expect("allocated dummy buffer").clone(), 1),
    };

    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
            sc_mass_kernel::launch_unchecked::<F>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(mcell.clone(), n_cells),
                BufferArg::from_raw_parts(cmax_handle.clone(), 1),
                BufferArg::from_raw_parts(sid.clone(), n_cells),
                BufferArg::from_raw_parts(tab.clone(), tab_elems),
                BufferArg::from_raw_parts(dturb_h, dturb_len),
                d_max,
                cfg.tau0,
                inv_sc_t,
                ns,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                ibox.hx,
                ibox.hy,
                ibox.hz,
                ibox.inx,
                ibox.iny,
                ibox.inz,
                lattice,
                fp16s_flag,
                parity,
                subgrid,
                use_sc_t,
            );
        });
    }
}

/// Enqueues `sc_mass_kernel` over interior box `ibox`, updating `mcell` on device and accumulating
/// the maximum positivity rate bits into caller-managed `cmax_handle` (reset to `0` first) without
/// forcing a blocking CPU-GPU sync.
pub fn enqueue_sc_mass_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    mcell: &Handle,
    cmax_handle: &Handle,
    d_max: f32,
    sid: &Handle,
    tab: &Handle,
    tab_len: usize,
    ns: u32,
    ibox: InteriorBox,
) {
    enqueue_sc_mass_sub_ext(
        client, cfg, t, fi, flags, mcell, cmax_handle, d_max, sid, tab, tab_len, ns, None, 0.0, ibox,
    );
}

/// Non-blocking full-grid version of [`enqueue_sc_mass_sub`].
pub fn enqueue_sc_mass(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    mcell: &Handle,
    cmax_handle: &Handle,
    d_max: f32,
    sid: &Handle,
    tab: &Handle,
    tab_len: usize,
    ns: u32,
) {
    enqueue_sc_mass_sub_ext(
        client,
        cfg,
        t,
        fi,
        flags,
        mcell,
        cmax_handle,
        d_max,
        sid,
        tab,
        tab_len,
        ns,
        None,
        0.0,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Updates `mcell` (and optional `d_turb`) over interior box `ibox` and returns the interior
/// maximum positivity rate `(2 * sum_out J_i + sum_axes D_eff) / M`.
#[allow(clippy::too_many_arguments)]
pub fn launch_sc_mass_sub_ext(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    mcell: &Handle,
    d_max: f32,
    sid: &Handle,
    tab: &Handle,
    tab_len: usize,
    ns: u32,
    d_turb: Option<&Handle>,
    sc_t: f32,
    ibox: InteriorBox,
) -> Result<f32, String> {
    let n_cells = cfg.cells();
    let n_sub = ibox.cells();
    if n_cells == 0 || n_sub == 0 {
        return Ok(0.0);
    }
    let cmax_handle = HostStaging::upload_slice(client, &[0_u32]);
    enqueue_sc_mass_sub_ext(
        client, cfg, t, fi, flags, mcell, &cmax_handle, d_max, sid, tab, tab_len, ns, d_turb, sc_t, ibox,
    );
    let bits_vec = HostStaging::read_typed::<u32>(client, cmax_handle)?;
    let bits = bits_vec.first().copied().unwrap_or(0);
    Ok(f32::from_bits(bits))
}

/// Updates `mcell` over interior box `ibox` and returns the interior maximum positivity rate
/// `(2 * sum_out J_i + sum_axes D) / M`.
pub fn launch_sc_mass_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    mcell: &Handle,
    d_max: f32,
    sid: &Handle,
    tab: &Handle,
    tab_len: usize,
    ns: u32,
    ibox: InteriorBox,
) -> Result<f32, String> {
    launch_sc_mass_sub_ext(client, cfg, t, fi, flags, mcell, d_max, sid, tab, tab_len, ns, None, 0.0, ibox)
}

/// Updates `mcell` on device and returns the maximum positivity rate `(2 * sum_out J_i + sum_axes D) / M`.
pub fn launch_sc_mass(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    mcell: &Handle,
    d_max: f32,
    sid: &Handle,
    tab: &Handle,
    tab_len: usize,
    ns: u32,
) -> Result<f32, String> {
    launch_sc_mass_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        mcell,
        d_max,
        sid,
        tab,
        tab_len,
        ns,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    )
}

/// Dispatches `sc_set_kernel` to write `nsc` scalar planes on `n_listed` cells.
pub fn launch_sc_set(client: &Client, n_cells: usize, y: &Handle, cells: &Handle, v: &Handle, n_listed: u32, nsc: u32) {
    if n_cells == 0 || n_listed == 0 || nsc == 0 {
        return;
    }
    let listed = n_listed as usize;
    let nsc_u = nsc as usize;
    let (cube_count, cube_dim) = list_dispatch(n_listed);

    unsafe {
        sc_set_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(y.clone(), nsc_u * n_cells),
            BufferArg::from_raw_parts(cells.clone(), listed),
            BufferArg::from_raw_parts(v.clone(), listed * nsc_u),
            n_listed,
            nsc,
            n_cells as u32,
        );
    }
}
