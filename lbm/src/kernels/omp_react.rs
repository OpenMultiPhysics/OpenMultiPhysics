//! CubeCL Westbrook–Dryer Arrhenius chemistry kernels (`ch_react`) unified over
//! non-thermal (`thermal = false`, isothermal or passive scalar `theta`) and active thermal
//! lattice (`thermal = true`, `D2Q5`/`D3Q7` `gi`) modes via `#[comptime] thermal: bool`.
//!
//! Table layout (`tab: &[f32]`, `lbm/PROTOCOL.md`):
//! - `[0] nr` (`1..=4`), `[1] p [Pa]`, `[2] dt_s [s/step]`, `[3] theta_cap`,
//!   `[4] theta_lo`, `[5] theta_hi`, `[6] 1/W_rest`, `[7] smax` (max substeps).
//! - `[8..72)`: 64-entry `T(theta) [K]` lookup table over `[theta_lo, theta_hi]`.
//! - `[72..72+ns)`: `1/W_k` for species `0..ns`.
//! - `[72+ns ..]`: `nr` reaction rows of `10 + ns` floats:
//!   `[ln A, Ta, m, n, fuel_idx, o2_idx, W_F, W_O, s_O, dtheta, s_0..s_{ns-1}]`.
//!
//! Outputs:
//! - `acc`: `CH_MAX_REACTIONS` (`4`) atomic `f32` accumulators of fuel mass burned per reaction.
//! - `smax_bits`: `1` `Atomic<u32>` holding maximum substeps taken (`f32` bits, non-negative).
//!
//! References:
//! - C. K. Westbrook, F. L. Dryer, "Simplified reaction mechanisms for the oxidation of
//!   hydrocarbon fuels in flames," Combust. Sci. Technol. 27, 31–43, 1981.

use cubecl::prelude::*;
use cubecl::server::Handle;
use half::f16;

use crate::flags::{CELL_FLUID, MASK_BOUNDARY, CELL_MOVING, CELL_TEMP_FIXED};
use crate::kernels::core::{
    CoreLaunchCfg, InteriorBox, lattice_neighbor_indices_linear, decode_ddf_elem, encode_ddf_elem,
    esoteric_slot, load_neighbor_idx,
};

pub const CH_MAX_REACTIONS: usize = 4;
pub const CH_MAX_SPECIES: usize = 16;

const CH_WORKGROUP: u32 = 256;
const CH_MAX_GRID_X: u32 = 32768;

#[inline]
fn cell_grid_256(n_cells: usize) -> (CubeCount, CubeDim) {
    let n_groups = (n_cells as u32).div_ceil(CH_WORKGROUP).max(1);
    let gx = n_groups.min(CH_MAX_GRID_X);
    let gy = n_groups.div_ceil(CH_MAX_GRID_X);
    (CubeCount::Static(gx, gy, 1), CubeDim::new_1d(CH_WORKGROUP))
}

#[cube]
fn ch_atomic_add_f32_cas(target: &[Atomic<u32>], idx: usize, delta: f32) {
    let mut old = target[idx].load();
    loop {
        let new_f = f32::reinterpret(old) + delta;
        let new = u32::reinterpret(new_f);
        let prev = target[idx].compare_exchange_weak(old, new);
        if prev == old {
            break;
        }
        old = prev;
    }
}

#[cube]
fn ch_is_fluid_flag(f: u32) -> bool {
    let bo = f & comptime!(MASK_BOUNDARY);
    bo == comptime!(CELL_FLUID) || bo == comptime!(CELL_MOVING)
}

#[cube]
fn thermal_w(#[comptime] q_t: usize, i: usize) -> f32 {
    if i == 0usize {
        if comptime!(q_t == 5usize) {
            0.5_f32
        } else {
            0.25_f32
        }
    } else {
        0.125_f32
    }
}

#[cube]
fn ch_temp_k(th: f32, tab: &[f32]) -> f32 {
    let u = ((th - tab[4usize]) / (tab[5usize] - tab[4usize]) * 63.0_f32).clamp(0.0_f32, 62.999_f32);
    let i = u as usize;
    let f = u - (i as f32);
    tab[8usize + i] * (1.0_f32 - f) + tab[9usize + i] * f
}

#[cube]
fn ch_rho_gas(y: &Array<f32>, ns: usize, temp_k: f32, tab: &[f32]) -> f32 {
    let mut rest = 1.0_f32;
    let mut inv = 0.0_f32;
    let mut k = 0usize;
    while k < ns {
        let yk = y[k];
        rest -= yk;
        inv += yk * tab[72usize + k];
        k += 1usize;
    }
    inv += rest.max(0.0_f32) * tab[6usize];
    tab[1usize] / (8314.462618_f32 * temp_k.max(50.0_f32) * inv.max(1.0e-6_f32))
}

#[cube]
fn ch_lambda(y: &Array<f32>, temp_k: f32, rho: f32, tab: &[f32], r_off: usize) -> f32 {
    let f_idx = tab[r_off + 4usize] as usize;
    let o_idx = tab[r_off + 5usize] as usize;
    let s_o = tab[r_off + 8usize];
    let w_f = tab[r_off + 6usize];
    let w_o = tab[r_off + 7usize];

    let yf = y[f_idx].max(1.0e-12_f32);
    let yo = y[o_idx].max(1.0e-12_f32 * s_o);
    let z = yf.min(yo / s_o);

    let l = tab[r_off]
        - tab[r_off + 1usize] / temp_k.max(50.0_f32)
        + tab[r_off + 2usize] * (rho * yf / w_f).ln()
        + tab[r_off + 3usize] * (rho * yo / w_o).ln()
        + (w_f / (rho * z)).ln();
    l.min(69.0_f32).exp()
}

#[cube]
fn ch_z(y: &Array<f32>, tab: &[f32], r_off: usize) -> f32 {
    let f_idx = tab[r_off + 4usize] as usize;
    let o_idx = tab[r_off + 5usize] as usize;
    let s_o = tab[r_off + 8usize];
    y[f_idx].min(y[o_idx] / s_o).max(0.0_f32)
}

#[cube]
fn neg_log1p_neg(x: f32) -> f32 {
    let dx = -x;
    let u = 1.0_f32 + dx;
    let mut res = x;
    if u != 1.0_f32 {
        res = -(u.ln() * (dx / (u - 1.0_f32)));
    }
    res
}

#[cube]
fn ch_apply(
    y: &mut Array<f32>,
    dz: &mut Array<f32>,
    ns: usize,
    nr: usize,
    tab: &[f32],
    rows_off: usize,
    rl: usize,
) -> f32 {
    let mut a = Array::<f32>::new(CH_MAX_REACTIONS);
    #[unroll]
    for q in 0usize..CH_MAX_REACTIONS {
        a[q] = 1.0_f32;
    }

    let mut k = 0usize;
    while k < ns {
        let mut d = 0.0_f32;
        let mut q = 0usize;
        while q < nr {
            let s_qk = tab[rows_off + q * rl + 10usize + k];
            d += (-s_qk).max(0.0_f32) * dz[q];
            q += 1usize;
        }
        if d > y[k] {
            let f = y[k].max(0.0_f32) / d;
            let mut q2 = 0usize;
            while q2 < nr {
                if tab[rows_off + q2 * rl + 10usize + k] < 0.0_f32 {
                    a[q2] = a[q2].min(f);
                }
                q2 += 1usize;
            }
        }
        k += 1usize;
    }

    let mut qs = 0usize;
    while qs < nr {
        dz[qs] *= a[qs];
        qs += 1usize;
    }

    let mut kw = 0usize;
    while kw < ns {
        let mut dy = 0.0_f32;
        let mut qw = 0usize;
        while qw < nr {
            dy += tab[rows_off + qw * rl + 10usize + kw] * dz[qw];
            qw += 1usize;
        }
        y[kw] = (y[kw] + dy).max(0.0_f32);
        kw += 1usize;
    }

    let mut dth = 0.0_f32;
    let mut qt = 0usize;
    while qt < nr {
        dth += tab[rows_off + qt * rl + 9usize] * dz[qt];
        qt += 1usize;
    }
    dth
}

#[cube]
fn ch_cell(
    y: &mut Array<f32>,
    th_in: f32,
    ns: usize,
    dts: f32,
    tab: &[f32],
    burned: &mut Array<f32>,
) -> (f32, u32) {
    let nr = tab[0usize] as usize;
    let rl = 10usize + ns;
    let smax = tab[7usize] as u32;
    let rows_off = 72usize + ns;
    let cap = tab[3usize];

    let mut yh = Array::<f32>::new(CH_MAX_SPECIES);
    let mut lam = Array::<f32>::new(CH_MAX_REACTIONS);
    let mut zz = Array::<f32>::new(CH_MAX_REACTIONS);
    let mut dz = Array::<f32>::new(CH_MAX_REACTIONS);

    let mut th = th_in;
    let mut left = dts;
    let mut it = 0u32;

    while left > 0.0_f32 && it < smax {
        it += 1u32;
        let mut k = 0usize;
        while k < ns {
            yh[k] = y[k];
            k += 1usize;
        }

        let temp_k = ch_temp_k(th, tab);
        let rho = ch_rho_gas(&yh, ns, temp_k, tab);
        let mut h = left;

        let mut q = 0usize;
        while q < nr {
            let r_off = rows_off + q * rl;
            let l_q = ch_lambda(&yh, temp_k, rho, tab, r_off);
            let z_q = ch_z(&yh, tab, r_off);
            lam[q] = l_q;
            zz[q] = z_q;
            let qz = z_q * tab[r_off + 9usize];
            if it < smax && qz > cap && l_q > 0.0_f32 {
                h = h.min(neg_log1p_neg(cap / qz) / l_q);
            }
            q += 1usize;
        }

        let mut qp = 0usize;
        while qp < nr {
            dz[qp] = zz[qp] * (1.0_f32 - (-lam[qp] * 0.5_f32 * h).exp());
            qp += 1usize;
        }
        let dth_half = ch_apply(&mut yh, &mut dz, ns, nr, tab, rows_off, rl);
        let thh = th + dth_half;

        let temp_h = ch_temp_k(thh, tab);
        let rho_h = ch_rho_gas(&yh, ns, temp_h, tab);

        let mut qc = 0usize;
        while qc < nr {
            let r_off = rows_off + qc * rl;
            let l_mid = ch_lambda(&yh, temp_h, rho_h, tab, r_off);
            dz[qc] = zz[qc] * (1.0_f32 - (-l_mid * h).exp());
            qc += 1usize;
        }
        th += ch_apply(y, &mut dz, ns, nr, tab, rows_off, rl);

        let mut qb = 0usize;
        while qb < nr {
            burned[qb] += dz[qb];
            qb += 1usize;
        }

        left -= h;
        if left < 1.0e-6_f32 * dts {
            left = 0.0_f32;
        }
    }

    (th, it)
}

#[cube]
fn ch_cell_react<F: Float>(
    flags: &[u32],
    y_buf: &mut [f32],
    mcell: &[f32],
    tab: &[f32],
    gi: &mut [F],
    v: &mut Array<f32>,
    ns: u32,
    nt: u32,
    k_steps: f32,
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
    #[comptime] q_t: usize,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] thermal: bool,
    #[comptime] subgrid: bool,
) -> f32 {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(CH_WORKGROUP) + UNIT_POS) as usize;
    let n_cells = flags.len();
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let inx_u = inx as usize;
    let iny_u = iny as usize;
    let n_sub = inx_u * iny_u * (inz as usize);
    let nr = tab[0usize] as usize;
    #[unroll]
    for q in 0usize..CH_MAX_REACTIONS {
        v[q] = 0.0_f32;
    }
    let mut it_f = 0.0_f32;

    let mut active = false;
    let mut n = 0usize;
    if tid < n_sub {
        n = if comptime!(subgrid) {
            let lx = tid % inx_u;
            let rem = tid / inx_u;
            let ly = rem % iny_u;
            let lz = rem / iny_u;
            ((hz as usize + lz) * ny_u + (hy as usize + ly)) * nx_u + (hx as usize + lx)
        } else {
            tid
        };
        active = if comptime!(thermal) {
            ch_is_fluid_flag(flags[n]) && (flags[n] & comptime!(CELL_TEMP_FIXED)) == 0u32
        } else {
            ch_is_fluid_flag(flags[n])
        };
    }

    if active {
        let ns_u = ns as usize;
        let mut y_loc = Array::<f32>::new(CH_MAX_SPECIES);
        let mut k = 0usize;
        while k < ns_u {
            y_loc[k] = y_buf[k * n_cells + n];
            k += 1usize;
        }

        if comptime!(thermal) {
            let j = lattice_neighbor_indices_linear(n, nx, ny, nz, lattice);
            let mut g_in = Array::<f32>::new(7usize);
            let mut th0 = 0.0_f32;
            #[unroll]
            for i in 0usize..q_t {
                let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                let slot = comptime!(esoteric_slot(i, parity));
                let g_val = decode_ddf_elem::<F>(gi[src_cell + slot * n_cells], fp16s);
                g_in[i] = g_val;
                th0 += g_val;
            }

            let (th1, it) = ch_cell(&mut y_loc, th0, ns_u, k_steps * tab[2usize], tab, v);
            let mut kw = 0usize;
            while kw < ns_u {
                y_buf[kw * n_cells + n] = y_loc[kw];
                kw += 1usize;
            }

            let m = mcell[n];
            let dt_lat = m * (th1 - th0);
            if dt_lat != 0.0_f32 {
                #[unroll]
                for i in 0usize..q_t {
                    let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                    let slot = comptime!(esoteric_slot(i, parity));
                    let updated = g_in[i] + dt_lat * thermal_w(q_t, i);
                    gi[src_cell + slot * n_cells] = encode_ddf_elem::<F>(updated, fp16s);
                }
            }

            let mut qb = 0usize;
            while qb < nr {
                v[qb] *= m;
                qb += 1usize;
            }
            it_f = it as f32;
        } else {
            let th0 = if nt > 0u32 {
                y_buf[ns_u * n_cells + n]
            } else {
                0.0_f32
            };
            let (th1, it) = ch_cell(&mut y_loc, th0, ns_u, k_steps * tab[2usize], tab, v);

            let mut kw = 0usize;
            while kw < ns_u {
                y_buf[kw * n_cells + n] = y_loc[kw];
                kw += 1usize;
            }
            if nt > 0u32 && th1 != th0 {
                y_buf[ns_u * n_cells + n] = th1;
            }

            let m = mcell[n];
            let mut qb = 0usize;
            while qb < nr {
                v[qb] *= m;
                qb += 1usize;
            }
            it_f = it as f32;
        }
    }

    it_f
}

/// Chemistry substep kernel using `Atomic<u32>` CAS float accumulation (`!SHADER_FLOAT32_ATOMIC`).
#[cube(launch_unchecked)]
pub fn ch_react_cas_kernel<F: Float>(
    flags: &[u32],
    y_buf: &mut [f32],
    mcell: &[f32],
    tab: &[f32],
    acc: &[Atomic<u32>],
    smax_bits: &[Atomic<u32>],
    gi: &mut [F],
    ns: u32,
    nt: u32,
    k_steps: f32,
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
    #[comptime] q_t: usize,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] thermal: bool,
    #[comptime] subgrid: bool,
) {
    let mut v = Array::<f32>::new(CH_MAX_REACTIONS);
    let it_f = ch_cell_react::<F>(
        flags, y_buf, mcell, tab, gi, &mut v, ns, nt, k_steps, nx, ny, nz, hx, hy, hz, inx, iny,
        inz, lattice, q_t, fp16s, parity, thermal, subgrid,
    );

    comptime!(assert_eq!(CH_WORKGROUP, 256));
    let mut red = Shared::<[f32]>::new_slice(256usize);
    let lid = UNIT_POS as usize;
    let nr = tab[0usize] as usize;

    let mut q = 0usize;
    while q < nr {
        red[lid] = v[q];
        sync_cube();
        let mut s = 128usize;
        while s > 0usize {
            if lid < s {
                red[lid] += red[lid + s];
            }
            sync_cube();
            s /= 2usize;
        }
        if lid == 0usize && red[0usize] > 0.0_f32 {
            ch_atomic_add_f32_cas(acc, q, red[0usize]);
        }
        sync_cube();
        q += 1usize;
    }

    red[lid] = it_f;
    sync_cube();
    let mut s = 128usize;
    while s > 0usize {
        if lid < s {
            let a = red[lid];
            let b = red[lid + s];
            if b > a {
                red[lid] = b;
            }
        }
        sync_cube();
        s /= 2usize;
    }
    if lid == 0usize && red[0usize] > 0.0_f32 {
        smax_bits[0usize].fetch_max(u32::reinterpret(red[0usize]));
    }
}

/// Chemistry substep kernel using native `Atomic<f32>::fetch_add`.
#[cube(launch_unchecked)]
pub fn ch_react_native_kernel<F: Float>(
    flags: &[u32],
    y_buf: &mut [f32],
    mcell: &[f32],
    tab: &[f32],
    acc: &[Atomic<f32>],
    smax_bits: &[Atomic<u32>],
    gi: &mut [F],
    ns: u32,
    nt: u32,
    k_steps: f32,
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
    #[comptime] q_t: usize,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] thermal: bool,
    #[comptime] subgrid: bool,
) {
    let mut v = Array::<f32>::new(CH_MAX_REACTIONS);
    let it_f = ch_cell_react::<F>(
        flags, y_buf, mcell, tab, gi, &mut v, ns, nt, k_steps, nx, ny, nz, hx, hy, hz, inx, iny,
        inz, lattice, q_t, fp16s, parity, thermal, subgrid,
    );

    comptime!(assert_eq!(CH_WORKGROUP, 256));
    let mut red = Shared::<[f32]>::new_slice(256usize);
    let lid = UNIT_POS as usize;
    let nr = tab[0usize] as usize;

    let mut q = 0usize;
    while q < nr {
        red[lid] = v[q];
        sync_cube();
        let mut s = 128usize;
        while s > 0usize {
            if lid < s {
                red[lid] += red[lid + s];
            }
            sync_cube();
            s /= 2usize;
        }
        if lid == 0usize && red[0usize] > 0.0_f32 {
            acc[q].fetch_add(red[0usize]);
        }
        sync_cube();
        q += 1usize;
    }

    red[lid] = it_f;
    sync_cube();
    let mut s = 128usize;
    while s > 0usize {
        if lid < s {
            let a = red[lid];
            let b = red[lid + s];
            if b > a {
                red[lid] = b;
            }
        }
        sync_cube();
        s /= 2usize;
    }
    if lid == 0usize && red[0usize] > 0.0_f32 {
        smax_bits[0usize].fetch_max(u32::reinterpret(red[0usize]));
    }
}

/// Dispatches `ch_react` over interior box `ibox` for non-thermal (`thermal = false`, `gi` ignored)
/// or thermal (`thermal = true`, `gi` updated at Esoteric Pull parity `t`) modes.
#[allow(clippy::too_many_arguments)]
pub fn launch_ch_react_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    native_f32_atomic: bool,
    thermal: bool,
    t: u64,
    ns: u32,
    nt: u32,
    k_steps: f32,
    flags: &Handle,
    y_buf: &Handle,
    mcell: &Handle,
    tab: &Handle,
    tab_len: usize,
    acc: &Handle,
    smax_bits: &Handle,
    gi: Option<&Handle>,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    let n_sub = ibox.cells();
    let nsc = (ns + nt) as usize;
    if n_cells == 0 || n_sub == 0 || nsc == 0 || k_steps <= 0.0 {
        return;
    }
    debug_assert!(
        ibox.hx + ibox.inx <= cfg.nx
            && ibox.hy + ibox.iny <= cfg.ny
            && ibox.hz + ibox.inz <= cfg.nz
    );
    let subgrid = !(ibox.hx == 0
        && ibox.hy == 0
        && ibox.hz == 0
        && ibox.inx == cfg.nx
        && ibox.iny == cfg.ny
        && ibox.inz == cfg.nz);

    let (cube_count, cube_dim) = cell_grid_256(n_sub);
    let lattice = cfg.lattice_code();
    let q_t = cfg.lattice.thermal_counterpart().q();
    let parity = (t & 1) != 0;
    let tab_elems = tab_len.max(1);

    let dummy_gi;
    let (gi_handle, gi_len, use_f16) = if thermal {
        let g = gi.expect("thermal ch_react requires gi handle");
        (g, q_t * n_cells, false)
    } else {
        dummy_gi = client.empty(4);
        (&dummy_gi, 1usize, false)
    };

    unsafe {
        match (native_f32_atomic, use_f16) {
            (true, true) => {
                ch_react_native_kernel::launch_unchecked::<f16>(
                    client,
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(flags.clone(), n_cells),
                    BufferArg::from_raw_parts(y_buf.clone(), nsc * n_cells),
                    BufferArg::from_raw_parts(mcell.clone(), n_cells),
                    BufferArg::from_raw_parts(tab.clone(), tab_elems),
                    BufferArg::from_raw_parts(acc.clone(), CH_MAX_REACTIONS),
                    BufferArg::from_raw_parts(smax_bits.clone(), 1),
                    BufferArg::from_raw_parts(gi_handle.clone(), gi_len),
                    ns,
                    nt,
                    k_steps,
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
                    q_t,
                    true,
                    parity,
                    thermal,
                    subgrid,
                );
            }
            (true, false) => {
                ch_react_native_kernel::launch_unchecked::<f32>(
                    client,
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(flags.clone(), n_cells),
                    BufferArg::from_raw_parts(y_buf.clone(), nsc * n_cells),
                    BufferArg::from_raw_parts(mcell.clone(), n_cells),
                    BufferArg::from_raw_parts(tab.clone(), tab_elems),
                    BufferArg::from_raw_parts(acc.clone(), CH_MAX_REACTIONS),
                    BufferArg::from_raw_parts(smax_bits.clone(), 1),
                    BufferArg::from_raw_parts(gi_handle.clone(), gi_len),
                    ns,
                    nt,
                    k_steps,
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
                    q_t,
                    false,
                    parity,
                    thermal,
                    subgrid,
                );
            }
            (false, true) => {
                ch_react_cas_kernel::launch_unchecked::<f16>(
                    client,
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(flags.clone(), n_cells),
                    BufferArg::from_raw_parts(y_buf.clone(), nsc * n_cells),
                    BufferArg::from_raw_parts(mcell.clone(), n_cells),
                    BufferArg::from_raw_parts(tab.clone(), tab_elems),
                    BufferArg::from_raw_parts(acc.clone(), CH_MAX_REACTIONS),
                    BufferArg::from_raw_parts(smax_bits.clone(), 1),
                    BufferArg::from_raw_parts(gi_handle.clone(), gi_len),
                    ns,
                    nt,
                    k_steps,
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
                    q_t,
                    true,
                    parity,
                    thermal,
                    subgrid,
                );
            }
            (false, false) => {
                ch_react_cas_kernel::launch_unchecked::<f32>(
                    client,
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(flags.clone(), n_cells),
                    BufferArg::from_raw_parts(y_buf.clone(), nsc * n_cells),
                    BufferArg::from_raw_parts(mcell.clone(), n_cells),
                    BufferArg::from_raw_parts(tab.clone(), tab_elems),
                    BufferArg::from_raw_parts(acc.clone(), CH_MAX_REACTIONS),
                    BufferArg::from_raw_parts(smax_bits.clone(), 1),
                    BufferArg::from_raw_parts(gi_handle.clone(), gi_len),
                    ns,
                    nt,
                    k_steps,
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
                    q_t,
                    false,
                    parity,
                    thermal,
                    subgrid,
                );
            }
        }
    }
}

/// Dispatches `ch_react` over all cells for non-thermal (`thermal = false`, `gi` ignored) or
/// thermal (`thermal = true`, `gi` updated at Esoteric Pull parity `t`) modes.
#[allow(clippy::too_many_arguments)]
pub fn launch_ch_react(
    client: &Client,
    cfg: CoreLaunchCfg,
    native_f32_atomic: bool,
    thermal: bool,
    t: u64,
    ns: u32,
    nt: u32,
    k_steps: f32,
    flags: &Handle,
    y_buf: &Handle,
    mcell: &Handle,
    tab: &Handle,
    tab_len: usize,
    acc: &Handle,
    smax_bits: &Handle,
    gi: Option<&Handle>,
) {
    launch_ch_react_sub(
        client,
        cfg,
        native_f32_atomic,
        thermal,
        t,
        ns,
        nt,
        k_steps,
        flags,
        y_buf,
        mcell,
        tab,
        tab_len,
        acc,
        smax_bits,
        gi,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}
