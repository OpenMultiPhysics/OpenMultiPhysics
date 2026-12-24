//! Transfer kernels between a coarse lattice and a nested refinement level of half its spacing (factor 2).
//!
//! Both levels use acoustic scaling (`dx_f = dx_c / 2`, `dt_f = dt_c / 2`), so lattice velocities and densities
//! are equal on the two levels, the lattice viscosity doubles (`tau_f - 1/2 = 2 (tau_c - 1/2)`) and a body force
//! halves. The coupling is the cell-centred scheme of Dupuis & Chopard (*Phys. Rev. E* 67, 066707, 2003), in the
//! form that carries the complete non-equilibrium populations between the levels (Lagrava, Malaspinas, Latt &
//! Chopard, *J. Comput. Phys.* 231, 4808, 2012):
//!
//! * the coarse lattice runs everywhere; its cells under the level are overwritten after every coarse step by the
//!   average of their 2^D fine children (restriction):
//!   `f_c = f_eq(<rho>, <rho u> / <rho>) + <f_neq_f> / s`, `s = tau_f / (2 tau_c)`;
//! * the outermost layer of fine cells (one cell deep, the ghost layer) is never collided by the fine lattice; before
//!   each of the two fine sub-steps it receives post-collision populations rebuilt from the surrounding coarse cells:
//!   `f*_f = f_eq(rho, u) + (1 - 1/tau_f) s f_neq_c + S_i(F_f)`, with `rho`, `rho u` and `f_neq_c` reconstructed
//!   linearly about the parent cell (central-difference gradients, children at offsets of a quarter coarse cell)
//!   and linearly in time between the coarse pre-collision states at `t` and `t + 1`.
//!
//! With a Guo body force (Guo, Zheng & Shi, *Phys. Rev. E* 65, 046308, 2002) the first moment of `f_neq` is
//! `-F/2` on each level; it is taken out before the rescaling and put back with the force of the receiving level,
//! so that a uniform force does not produce a velocity jump at the interface. With the Smagorinsky subgrid model
//! (`les`) the coarse relaxation time is the local effective one and the fine one is matched to the same viscosity.
//!
//! Populations are stored shifted (`f_i - w_i`) in the esoteric-pull layout (Lehmann et al., *Computation* 10, 92,
//! 2022) like the rest of the engine; non-equilibrium parts do not depend on the shift.

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::kernels::core::{
    CoreLaunchCfg, LATTICE_D2Q9, calc_feq_shifted, decode_ddf_elem, encode_ddf_elem, esoteric_slot,
    lattice_cx, lattice_cy, lattice_cz, lattice_neighbor_indices, lattice_q, lattice_w, load_neighbor_idx,
    store_neighbor_idx,
};
use crate::flags::{CELL_SOLID, MASK_BOUNDARY};
use crate::kernels::les;

/// `f32` values per snapshot entry: `rho - 1, rho ux, rho uy, rho uz, tau, f_neq[0..q)` (the density deviation
/// keeps the FP32 resolution of the shifted populations).
pub const fn level_snap_stride(q: usize) -> usize {
    q + 5
}

/// `u32` words per ghost entry: fine cell, snapshot entries of the parent and of its six axis neighbours
/// (`x-, x+, y-, y+, z-, z+`; the parent again where an axis has no neighbour), and the child-offset signs
/// (bit `a` set: the child lies on the positive side of the parent along axis `a`).
pub const LEVEL_GHOST_STRIDE: usize = 9;

/// Pre-collision moments of the listed coarse cells: density, momentum `rho u` with the Guo half-force shift,
/// effective relaxation time and the non-equilibrium populations.
#[cube(launch_unchecked)]
pub fn level_snapshot_kernel<F: Float>(
    fi: &[F],
    cells: &[u32],
    out: &mut [f32],
    n_list: u32,
    fx: f32,
    fy: f32,
    fz: f32,
    tau0: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] les: bool,
) {
    let k = ABSOLUTE_POS;
    if k >= n_list as usize {
        terminate!();
    }
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let n_cells = nx_u * ny_u * (nz as usize);
    let n = cells[k] as usize;
    let x = (n % nx_u) as u32;
    let y = ((n / nx_u) % ny_u) as u32;
    let z = (n / (nx_u * ny_u)) as u32;
    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));

    let mut f_in = Sequence::<f32>::new();
    let mut sum_f = 0.0_f32;
    let mut jx = 0.0_f32;
    let mut jy = 0.0_f32;
    let mut jz = 0.0_f32;
    #[unroll]
    for i in 0usize..q {
        let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, parity));
        let v = decode_ddf_elem::<F>(fi[src_cell + slot * n_cells], fp16s);
        f_in.push(v);
        sum_f += v;
        jx += comptime!(lattice_cx(lattice, i) as f32) * v;
        jy += comptime!(lattice_cy(lattice, i) as f32) * v;
        jz += comptime!(lattice_cz(lattice, i) as f32) * v;
    }
    let rho = 1.0_f32 + sum_f;
    let ux = (jx + 0.5_f32 * fx) / rho;
    let uy = (jy + 0.5_f32 * fy) / rho;
    let uz = (jz + 0.5_f32 * fz) / rho;
    let u2 = ux * ux + uy * uy + uz * uz;
    let base = k * comptime!(level_snap_stride(q));
    out[base] = sum_f;
    out[base + 1usize] = jx + 0.5_f32 * fx;
    out[base + 2usize] = jy + 0.5_f32 * fy;
    out[base + 3usize] = jz + 0.5_f32 * fz;

    let mut pxx = 0.0_f32;
    let mut pyy = 0.0_f32;
    let mut pzz = 0.0_f32;
    let mut pxy = 0.0_f32;
    let mut pxz = 0.0_f32;
    let mut pyz = 0.0_f32;
    #[unroll]
    for i in 0usize..q {
        let cx = comptime!(lattice_cx(lattice, i) as f32);
        let cy = comptime!(lattice_cy(lattice, i) as f32);
        let cz = comptime!(lattice_cz(lattice, i) as f32);
        let w = comptime!(lattice_w(lattice, i));
        let feq_i = calc_feq_shifted(sum_f, rho, ux, uy, uz, u2, w, cx, cy, cz);
        let fneq = *Sequence::<f32>::index(&f_in, i) - feq_i;
        out[base + 5usize + i] = fneq;
        if comptime!(les) {
            pxx += cx * cx * fneq;
            pyy += cy * cy * fneq;
            pzz += cz * cz * fneq;
            pxy += cx * cy * fneq;
            pxz += cx * cz * fneq;
            pyz += cy * cz * fneq;
        }
    }
    let mut tau = tau0;
    if comptime!(les) {
        // same Guo correction of the second moment as the collision kernel
        pxx += ux * fx;
        pyy += uy * fy;
        pzz += uz * fz;
        pxy += 0.5_f32 * (ux * fy + uy * fx);
        pxz += 0.5_f32 * (ux * fz + uz * fx);
        pyz += 0.5_f32 * (uy * fz + uz * fy);
        let norm = (pxx * pxx + pyy * pyy + pzz * pzz + 2.0_f32 * (pxy * pxy + pxz * pxz + pyz * pyz)).sqrt();
        tau = les::tau_smagorinsky(tau0, rho, norm).clamp(0.51_f32, 5.0_f32);
    }
    out[base + 4usize] = tau;
}

/// Linear reconstruction of snapshot component `c` at a child: parent value plus the central-difference
/// gradient times the child offset (`hx = +-1/8` is the offset of a quarter cell over the two-cell difference).
#[cube]
fn level_interp(s: &[f32], e: &Sequence<usize>, c: usize, hx: f32, hy: f32, hz: f32) -> f32 {
    let p = *Sequence::<usize>::index(e, 0usize);
    let xm = *Sequence::<usize>::index(e, 1usize);
    let xp = *Sequence::<usize>::index(e, 2usize);
    let ym = *Sequence::<usize>::index(e, 3usize);
    let yp = *Sequence::<usize>::index(e, 4usize);
    let zm = *Sequence::<usize>::index(e, 5usize);
    let zp = *Sequence::<usize>::index(e, 6usize);
    s[p + c] + hx * (s[xp + c] - s[xm + c]) + hy * (s[yp + c] - s[ym + c]) + hz * (s[zp + c] - s[zm + c])
}

/// Writes the post-collision populations of the fine ghost cells for the fine step with load parity `parity`,
/// rebuilt from the coarse snapshots `s0` (time `t`) and `s1` (time `t + 1`) at the time fraction `alpha`.
#[cube(launch_unchecked)]
pub fn level_ghost_kernel<F: Float>(
    fi: &mut [F],
    ghost: &[u32],
    s0: &[f32],
    s1: &[f32],
    n_ghost: u32,
    alpha: f32,
    fx: f32,
    fy: f32,
    fz: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
) {
    let g = ABSOLUTE_POS;
    if g >= n_ghost as usize {
        terminate!();
    }
    let q = comptime!(lattice_q(lattice));
    let stride = comptime!(level_snap_stride(q));
    let gb = g * comptime!(LEVEL_GHOST_STRIDE);
    let n = ghost[gb] as usize;
    let mut e = Sequence::<usize>::new();
    #[unroll]
    for a in 0usize..7usize {
        e.push(ghost[gb + 1usize + a] as usize * stride);
    }
    let sg = ghost[gb + 8usize];
    let hx = if (sg & 1u32) != 0u32 { 0.125_f32 } else { -0.125_f32 };
    let hy = if (sg & 2u32) != 0u32 { 0.125_f32 } else { -0.125_f32 };
    let hz = if (sg & 4u32) != 0u32 { 0.125_f32 } else { -0.125_f32 };
    let a0 = 1.0_f32 - alpha;

    let drho = a0 * level_interp(s0, &e, 0usize, hx, hy, hz) + alpha * level_interp(s1, &e, 0usize, hx, hy, hz);
    let rho = 1.0_f32 + drho;
    let jx = a0 * level_interp(s0, &e, 1usize, hx, hy, hz) + alpha * level_interp(s1, &e, 1usize, hx, hy, hz);
    let jy = a0 * level_interp(s0, &e, 2usize, hx, hy, hz) + alpha * level_interp(s1, &e, 2usize, hx, hy, hz);
    let jz = a0 * level_interp(s0, &e, 3usize, hx, hy, hz) + alpha * level_interp(s1, &e, 3usize, hx, hy, hz);
    let tau_c = a0 * level_interp(s0, &e, 4usize, hx, hy, hz) + alpha * level_interp(s1, &e, 4usize, hx, hy, hz);
    let ux = jx / rho;
    let uy = jy / rho;
    let uz = jz / rho;
    let u2 = ux * ux + uy * uy + uz * uz;
    let tau_f = 2.0_f32 * tau_c - 0.5_f32;
    let s = tau_f / (2.0_f32 * tau_c);
    let omega = 1.0_f32 / tau_f;
    let keep = 1.0_f32 - omega;
    let guo = 1.0_f32 - 0.5_f32 * omega;

    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let n_cells = nx_u * ny_u * (nz as usize);
    let x = (n % nx_u) as u32;
    let y = ((n / nx_u) % ny_u) as u32;
    let z = (n / (nx_u * ny_u)) as u32;
    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let next_parity = comptime!(!parity);
    #[unroll]
    for i in 0usize..q {
        let cx = comptime!(lattice_cx(lattice, i) as f32);
        let cy = comptime!(lattice_cy(lattice, i) as f32);
        let cz = comptime!(lattice_cz(lattice, i) as f32);
        let w = comptime!(lattice_w(lattice, i));
        let c = comptime!(5usize + i);
        let fneq_c = a0 * level_interp(s0, &e, c, hx, hy, hz) + alpha * level_interp(s1, &e, c, hx, hy, hz);
        // first moment -F/2 of each level: coarse force 2 F_f
        let cf = cx * fx + cy * fy + cz * fz;
        let fneq_f = s * (fneq_c + comptime!(3.0_f32 * w) * cf) - comptime!(1.5_f32 * w) * cf;
        let feq_i = calc_feq_shifted(drho, rho, ux, uy, uz, u2, w, cx, cy, cz);
        let cu = cx * ux + cy * uy + cz * uz;
        let s_i = guo
            * w
            * ((3.0_f32 * (cx - ux) + 9.0_f32 * cu * cx) * fx
                + (3.0_f32 * (cy - uy) + 9.0_f32 * cu * cy) * fy
                + (3.0_f32 * (cz - uz) + 9.0_f32 * cu * cz) * fz);
        let dst_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, next_parity));
        fi[dst_cell + slot * n_cells] = encode_ddf_elem::<F>(feq_i + keep * fneq_f + s_i, fp16s);
    }
}

/// Overwrites the pre-collision populations (load parity `parity_c`) of the listed coarse cells with the
/// restriction of their 2^D fine children (load parity `parity_f`). `list` holds `(coarse cell, first child)`.
/// Solid children are left out; a cell whose children are all solid gets the equilibrium at rest. `d_out[k]`
/// receives the density of the coarse populations as stored (after rounding) minus the fine mass
/// `sum(rho_child) / 2^D` of the cell.
#[cube(launch_unchecked)]
pub fn level_restrict_kernel<F: Float>(
    fc: &mut [F],
    ff: &[F],
    flags_f: &[u32],
    list: &[u32],
    d_out: &mut [f32],
    n_list: u32,
    fx: f32,
    fy: f32,
    fz: f32,
    tau0_f: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    nxf: u32,
    nyf: u32,
    nzf: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity_c: bool,
    #[comptime] parity_f: bool,
    #[comptime] les: bool,
) {
    let k = ABSOLUTE_POS;
    if k >= n_list as usize {
        terminate!();
    }
    let q = comptime!(lattice_q(lattice));
    let nch = comptime!(if lattice == LATTICE_D2Q9 { 4usize } else { 8usize });
    let nxf_u = nxf as usize;
    let nyf_u = nyf as usize;
    let nf_cells = nxf_u * nyf_u * (nzf as usize);
    let base_f = list[2usize * k + 1usize] as usize;

    let mut acc = Array::<f32>::new(27usize);
    #[unroll]
    for i in 0usize..q {
        acc[i] = 0.0_f32;
    }
    let mut fl = Array::<f32>::new(27usize);
    let mut s_rho = 0.0_f32;
    let mut s_jx = 0.0_f32;
    let mut s_jy = 0.0_f32;
    let mut s_jz = 0.0_f32;
    let mut s_tau = 0.0_f32;
    let mut count = 0.0_f32;
    #[unroll]
    for ch in 0usize..nch {
        let ox = comptime!(ch & 1usize);
        let oy = comptime!((ch >> 1usize) & 1usize);
        let oz = comptime!((ch >> 2usize) & 1usize);
        let nf = base_f + ox + oy * nxf_u + oz * nxf_u * nyf_u;
        if (flags_f[nf] & comptime!(MASK_BOUNDARY)) != comptime!(CELL_SOLID) {
            let x = (nf % nxf_u) as u32;
            let y = ((nf / nxf_u) % nyf_u) as u32;
            let z = (nf / (nxf_u * nyf_u)) as u32;
            let j = lattice_neighbor_indices(x, y, z, nxf, nyf, nzf, lattice);
            let mut sum_f = 0.0_f32;
            let mut jx = 0.0_f32;
            let mut jy = 0.0_f32;
            let mut jz = 0.0_f32;
            #[unroll]
            for i in 0usize..q {
                let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                let slot = comptime!(esoteric_slot(i, parity_f));
                let v = decode_ddf_elem::<F>(ff[src_cell + slot * nf_cells], fp16s);
                fl[i] = v;
                sum_f += v;
                jx += comptime!(lattice_cx(lattice, i) as f32) * v;
                jy += comptime!(lattice_cy(lattice, i) as f32) * v;
                jz += comptime!(lattice_cz(lattice, i) as f32) * v;
            }
            let rho = 1.0_f32 + sum_f;
            let ux = (jx + 0.5_f32 * fx) / rho;
            let uy = (jy + 0.5_f32 * fy) / rho;
            let uz = (jz + 0.5_f32 * fz) / rho;
            let u2 = ux * ux + uy * uy + uz * uz;
            let mut pxx = 0.0_f32;
            let mut pyy = 0.0_f32;
            let mut pzz = 0.0_f32;
            let mut pxy = 0.0_f32;
            let mut pxz = 0.0_f32;
            let mut pyz = 0.0_f32;
            #[unroll]
            for i in 0usize..q {
                let cx = comptime!(lattice_cx(lattice, i) as f32);
                let cy = comptime!(lattice_cy(lattice, i) as f32);
                let cz = comptime!(lattice_cz(lattice, i) as f32);
                let w = comptime!(lattice_w(lattice, i));
                let fneq = fl[i] - calc_feq_shifted(sum_f, rho, ux, uy, uz, u2, w, cx, cy, cz);
                acc[i] += fneq;
                if comptime!(les) {
                    pxx += cx * cx * fneq;
                    pyy += cy * cy * fneq;
                    pzz += cz * cz * fneq;
                    pxy += cx * cy * fneq;
                    pxz += cx * cz * fneq;
                    pyz += cy * cz * fneq;
                }
            }
            let mut tau = tau0_f;
            if comptime!(les) {
                pxx += ux * fx;
                pyy += uy * fy;
                pzz += uz * fz;
                pxy += 0.5_f32 * (ux * fy + uy * fx);
                pxz += 0.5_f32 * (ux * fz + uz * fx);
                pyz += 0.5_f32 * (uy * fz + uz * fy);
                let norm = (pxx * pxx + pyy * pyy + pzz * pzz + 2.0_f32 * (pxy * pxy + pxz * pxz + pyz * pyz)).sqrt();
                tau = les::tau_smagorinsky(tau0_f, rho, norm).clamp(0.51_f32, 5.0_f32);
            }
            s_rho += sum_f;
            s_jx += jx + 0.5_f32 * fx;
            s_jy += jy + 0.5_f32 * fy;
            s_jz += jz + 0.5_f32 * fz;
            s_tau += tau;
            count += 1.0_f32;
        }
    }
    // representation difference of the cell's mass, density of the stored coarse populations against the fine
    // mass of its children (density deviations; solid children count as zero mass)
    let m_f = (s_rho + count - comptime!(nch as f32)) * comptime!(1.0_f32 / nch as f32);
    if count == 0.0_f32 {
        count = 1.0_f32;
        s_tau = tau0_f;
    }
    let inv = 1.0_f32 / count;
    let drho = s_rho * inv;
    let rho = 1.0_f32 + drho;
    let ux = s_jx * inv / rho;
    let uy = s_jy * inv / rho;
    let uz = s_jz * inv / rho;
    let u2 = ux * ux + uy * uy + uz * uz;
    let tau_f = s_tau * inv;
    let tau_c = 0.5_f32 * tau_f + 0.25_f32;
    let inv_s = 2.0_f32 * tau_c / tau_f;

    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let n_cells = nx_u * ny_u * (nz as usize);
    let n = list[2usize * k] as usize;
    let x = (n % nx_u) as u32;
    let y = ((n / nx_u) % ny_u) as u32;
    let z = (n / (nx_u * ny_u)) as u32;
    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let mut rho_st = 0.0_f32;
    #[unroll]
    for i in 0usize..q {
        let cx = comptime!(lattice_cx(lattice, i) as f32);
        let cy = comptime!(lattice_cy(lattice, i) as f32);
        let cz = comptime!(lattice_cz(lattice, i) as f32);
        let w = comptime!(lattice_w(lattice, i));
        // first moment -F_f/2 of the fine level out, -F_c/2 = -F_f of the coarse level in
        let cf = cx * fx + cy * fy + cz * fz;
        let fneq_c = (acc[i] * inv + comptime!(1.5_f32 * w) * cf) * inv_s - comptime!(3.0_f32 * w) * cf;
        let feq_i = calc_feq_shifted(drho, rho, ux, uy, uz, u2, w, cx, cy, cz);
        let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, parity_c));
        let e = encode_ddf_elem::<F>(feq_i + fneq_c, fp16s);
        fc[src_cell + slot * n_cells] = e;
        rho_st += decode_ddf_elem::<F>(e, fp16s);
    }
    d_out[k] = rho_st - m_f;
}

/// Adds the momentum `(dx, dy, dz)` to the pre-collision populations (load parity `parity`) of the cells
/// `offset .. offset + n` of a level that are not solid, as `3 w_i c_i . dj` (mass and higher moments unchanged).
/// Used when the uniform force changes: the Guo velocity `u = (j + F/2) / rho` of each level then moves by half its
/// own force change, `dF_c / 2` on the coarse lattice and `dF_c / 4` on the level; the shift `dF_c / 4` keeps the
/// two levels at the same velocity.
#[cube(launch_unchecked)]
pub fn level_shift_kernel<F: Float>(
    fi: &mut [F],
    flags: &[u32],
    offset: u32,
    n: u32,
    dx: f32,
    dy: f32,
    dz: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
) {
    let k = ABSOLUTE_POS;
    if k >= n as usize {
        terminate!();
    }
    let c = offset as usize + k;
    if (flags[c] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
        terminate!();
    }
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let n_cells = nx_u * ny_u * (nz as usize);
    let x = (c % nx_u) as u32;
    let y = ((c / nx_u) % ny_u) as u32;
    let z = (c / (nx_u * ny_u)) as u32;
    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));
    #[unroll]
    for i in 0usize..q {
        let cx = comptime!(lattice_cx(lattice, i) as f32);
        let cy = comptime!(lattice_cy(lattice, i) as f32);
        let cz = comptime!(lattice_cz(lattice, i) as f32);
        let w = comptime!(lattice_w(lattice, i));
        let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, parity));
        let at = src_cell + slot * n_cells;
        let v = decode_ddf_elem::<F>(fi[at], fp16s);
        fi[at] = encode_ddf_elem::<F>(v + comptime!(3.0_f32 * w) * (cx * dx + cy * dy + cz * dz), fp16s);
    }
}

/// Mass of the level against the lattice under it, per listed coarse cell (`list` as for the restriction):
/// `dm[k] = sum(rho_child) / 2^D - rho_c` over the non-solid children (load parity `parity_f`) and the coarse
/// cell (load parity `parity_c`). Before the restriction it is the mass the level gained over the step beyond
/// what the lattice moved into the same cells.
#[cube(launch_unchecked)]
pub fn level_mass_delta_kernel<F: Float>(
    fc: &[F],
    ff: &[F],
    flags_f: &[u32],
    list: &[u32],
    dm: &mut [f32],
    n_list: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    nxf: u32,
    nyf: u32,
    nzf: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity_c: bool,
    #[comptime] parity_f: bool,
) {
    let k = ABSOLUTE_POS;
    if k >= n_list as usize {
        terminate!();
    }
    let q = comptime!(lattice_q(lattice));
    let nch = comptime!(if lattice == LATTICE_D2Q9 { 4usize } else { 8usize });
    let nxf_u = nxf as usize;
    let nyf_u = nyf as usize;
    let nf_cells = nxf_u * nyf_u * (nzf as usize);
    let base_f = list[2usize * k + 1usize] as usize;
    // density deviations (populations are stored shifted by w_i) and the number of fluid children
    let mut m_f = 0.0_f32;
    let mut cnt = 0.0_f32;
    #[unroll]
    for ch in 0usize..nch {
        let ox = comptime!(ch & 1usize);
        let oy = comptime!((ch >> 1usize) & 1usize);
        let oz = comptime!((ch >> 2usize) & 1usize);
        let nf = base_f + ox + oy * nxf_u + oz * nxf_u * nyf_u;
        if (flags_f[nf] & comptime!(MASK_BOUNDARY)) != comptime!(CELL_SOLID) {
            let x = (nf % nxf_u) as u32;
            let y = ((nf / nxf_u) % nyf_u) as u32;
            let z = (nf / (nxf_u * nyf_u)) as u32;
            let j = lattice_neighbor_indices(x, y, z, nxf, nyf, nzf, lattice);
            let mut sum_f = 0.0_f32;
            #[unroll]
            for i in 0usize..q {
                let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                let slot = comptime!(esoteric_slot(i, parity_f));
                sum_f += decode_ddf_elem::<F>(ff[src_cell + slot * nf_cells], fp16s);
            }
            m_f += sum_f;
            cnt += 1.0_f32;
        }
    }
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let n_cells = nx_u * ny_u * (nz as usize);
    let n = list[2usize * k] as usize;
    let x = (n % nx_u) as u32;
    let y = ((n / nx_u) % ny_u) as u32;
    let z = (n / (nx_u * ny_u)) as u32;
    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let mut rho_c = 0.0_f32;
    #[unroll]
    for i in 0usize..q {
        let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, parity_c));
        rho_c += decode_ddf_elem::<F>(fc[src_cell + slot * n_cells], fp16s);
    }
    dm[k] = (m_f - rho_c * comptime!(nch as f32) + cnt - comptime!(nch as f32)) * comptime!(1.0_f32 / nch as f32);
}

/// Threads of the single cube that reduces the mass differences of a level (the reductions below assume 256).
pub const LEVEL_MASS_UNITS: u32 = 256;

/// Mass excess of a level over one coarse step (one cube): `C = sum(dm) + d_prev[0] + corr[0] + sum(app) / 2^D`,
/// the level's gain over the lattice's transfer into it during the step, the representation difference of the
/// cells under it at the end of the previous step, and what the previous correction `corr[0]` missed after
/// rounding (`app`: the density each ring cell actually received). `corr[0]` receives `C` for
/// [`level_ring_fix_kernel`], `corr[1]` accumulates it.
#[cube(launch_unchecked)]
pub fn level_mass_total_kernel(
    dm: &[f32],
    d_prev: &[f32],
    app: &[f32],
    corr: &mut [f32],
    n_dm: u32,
    n_app: u32,
    inv_nch: f32,
) {
    let upos = UNIT_POS as usize;
    let mut part = 0.0_f32;
    let mut ii = upos;
    while ii < n_dm as usize {
        part += dm[ii];
        ii += 256usize;
    }
    let mut part_a = 0.0_f32;
    let mut ia = upos;
    while ia < n_app as usize {
        part_a += app[ia];
        ia += 256usize;
    }
    let mut sh = Shared::<[f32]>::new_slice(256usize);
    sh[upos] = part + part_a * inv_nch;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if upos < stride {
            let other = sh[upos + stride];
            sh[upos] += other;
        }
        sync_cube();
        stride /= 2usize;
    }
    if UNIT_POS == 0u32 {
        let total = sh[0usize] + d_prev[0usize] + corr[0usize];
        let acc = corr[1usize];
        corr[0usize] = total;
        corr[1usize] = acc + total;
    }
}

/// Takes the excess `C = corr[0]` out of the listed fine cells (the non-solid ring next to the ghost layer): adds
/// `drho = -2^D C / n_ring` as `w_i * drho` to their pre-collision populations (load parity `parity_f`), which
/// leaves their momentum and non-equilibrium part unchanged. `app[r]` receives the density change of ring cell `r`
/// after rounding.
#[cube(launch_unchecked)]
pub fn level_ring_fix_kernel<F: Float>(
    ff: &mut [F],
    corr: &[f32],
    ring: &[u32],
    app: &mut [f32],
    n_ring: u32,
    nxf: u32,
    nyf: u32,
    nzf: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity_f: bool,
) {
    let r = ABSOLUTE_POS;
    if r >= n_ring as usize {
        terminate!();
    }
    let c0 = corr[0usize];
    let drho = c0 * comptime!(if lattice == LATTICE_D2Q9 { -4.0_f32 } else { -8.0_f32 }) / (n_ring as f32);
    let q = comptime!(lattice_q(lattice));
    let nxf_u = nxf as usize;
    let nyf_u = nyf as usize;
    let nf_cells = nxf_u * nyf_u * (nzf as usize);
    let c = ring[r] as usize;
    let x = (c % nxf_u) as u32;
    let y = ((c / nxf_u) % nyf_u) as u32;
    let z = (c / (nxf_u * nyf_u)) as u32;
    let j = lattice_neighbor_indices(x, y, z, nxf, nyf, nzf, lattice);
    let mut got = 0.0_f32;
    #[unroll]
    for i in 0usize..q {
        let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, parity_f));
        let at = src_cell + slot * nf_cells;
        let v = decode_ddf_elem::<F>(ff[at], fp16s);
        let e = encode_ddf_elem::<F>(v + comptime!(lattice_w(lattice, i)) * drho, fp16s);
        ff[at] = e;
        got += decode_ddf_elem::<F>(e, fp16s) - v;
    }
    app[r] = got;
}

/// `out[0] = sign * sum(a[0..n))` (one cube).
#[cube(launch_unchecked)]
pub fn level_mass_sum_kernel(a: &[f32], out: &mut [f32], n: u32, sign: f32) {
    let upos = UNIT_POS as usize;
    let mut part = 0.0_f32;
    let mut ii = upos;
    while ii < n as usize {
        part += a[ii];
        ii += comptime!(LEVEL_MASS_UNITS as usize);
    }
    let mut sh = Shared::<[f32]>::new_slice(256usize);
    sh[upos] = part;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if upos < stride {
            let other = sh[upos + stride];
            sh[upos] += other;
        }
        sync_cube();
        stride /= 2usize;
    }
    let total = sh[0usize];
    if UNIT_POS == 0u32 {
        out[0usize] = sign * total;
    }
}

#[inline]
fn list_dispatch(m: u32) -> (CubeCount, CubeDim) {
    (CubeCount::Static(m.div_ceil(128).max(1), 1, 1), CubeDim::new_1d(128))
}

/// Launches [`level_snapshot_kernel`] on the coarse lattice at step `t` (pre-collision state of step `t`).
pub fn launch_level_snapshot(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    cells: &Handle,
    n: u32,
    out: &Handle,
) {
    if n == 0 {
        return;
    }
    let q = cfg.q();
    let n_cells = cfg.cells();
    let m = n as usize;
    let (count, dim) = list_dispatch(n);
    let parity = (t & 1) != 0;
    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
            level_snapshot_kernel::launch_unchecked::<F>(
                client,
                count,
                dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(cells.clone(), m),
                BufferArg::from_raw_parts(out.clone(), m * level_snap_stride(q)),
                n,
                cfg.f_vol[0],
                cfg.f_vol[1],
                cfg.f_vol[2],
                cfg.tau0,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                cfg.lattice_code(),
                fp16s_flag,
                parity,
                cfg.les,
            );
        });
    }
}

/// Launches [`level_ghost_kernel`] on the fine lattice (`cfg`: fine configuration, `t`: fine step).
#[allow(clippy::too_many_arguments)]
pub fn launch_level_ghost(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    ghost: &Handle,
    n_ghost: u32,
    s0: &Handle,
    s1: &Handle,
    n_snap: u32,
    alpha: f32,
) {
    if n_ghost == 0 {
        return;
    }
    let q = cfg.q();
    let n_cells = cfg.cells();
    let (count, dim) = list_dispatch(n_ghost);
    let parity = (t & 1) != 0;
    let snap_len = n_snap as usize * level_snap_stride(q);
    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
            level_ghost_kernel::launch_unchecked::<F>(
                client,
                count,
                dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(ghost.clone(), n_ghost as usize * LEVEL_GHOST_STRIDE),
                BufferArg::from_raw_parts(s0.clone(), snap_len),
                BufferArg::from_raw_parts(s1.clone(), snap_len),
                n_ghost,
                alpha,
                cfg.f_vol[0],
                cfg.f_vol[1],
                cfg.f_vol[2],
                cfg.nx,
                cfg.ny,
                cfg.nz,
                cfg.lattice_code(),
                fp16s_flag,
                parity,
            );
        });
    }
}

/// Launches [`level_restrict_kernel`]: coarse step `t_c` and fine step `t_f` are the steps whose pre-collision
/// states are read and written.
#[allow(clippy::too_many_arguments)]
pub fn launch_level_restrict(
    client: &Client,
    ccfg: CoreLaunchCfg,
    fcfg: CoreLaunchCfg,
    t_c: u64,
    t_f: u64,
    fc: &Handle,
    ff: &Handle,
    flags_f: &Handle,
    list: &Handle,
    d_out: &Handle,
    n: u32,
) {
    if n == 0 {
        return;
    }
    let q = ccfg.q();
    let (count, dim) = list_dispatch(n);
    unsafe {
        crate::dispatch_fp!(ccfg.fp16s, |F, fp16s_flag| {
            level_restrict_kernel::launch_unchecked::<F>(
                client,
                count,
                dim,
                BufferArg::from_raw_parts(fc.clone(), q * ccfg.cells()),
                BufferArg::from_raw_parts(ff.clone(), q * fcfg.cells()),
                BufferArg::from_raw_parts(flags_f.clone(), fcfg.cells()),
                BufferArg::from_raw_parts(list.clone(), 2 * n as usize),
                BufferArg::from_raw_parts(d_out.clone(), n as usize),
                n,
                fcfg.f_vol[0],
                fcfg.f_vol[1],
                fcfg.f_vol[2],
                fcfg.tau0,
                ccfg.nx,
                ccfg.ny,
                ccfg.nz,
                fcfg.nx,
                fcfg.ny,
                fcfg.nz,
                ccfg.lattice_code(),
                fp16s_flag,
                (t_c & 1) != 0,
                (t_f & 1) != 0,
                ccfg.les,
            );
        });
    }
}

/// Launches [`level_shift_kernel`] on every cell of a level at its step `t` (in chunks within the dispatch limit).
pub fn launch_level_shift(client: &Client, cfg: CoreLaunchCfg, t: u64, fi: &Handle, flags: &Handle, dj: [f32; 3]) {
    let q = cfg.q();
    let n_cells = cfg.cells();
    let parity = (t & 1) != 0;
    const CHUNK: usize = 65_535 * 128;
    let mut offset = 0_usize;
    while offset < n_cells {
        let n = (n_cells - offset).min(CHUNK) as u32;
        let (count, dim) = list_dispatch(n);
        unsafe {
            crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
                level_shift_kernel::launch_unchecked::<F>(
                    client,
                    count,
                    dim,
                    BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                    BufferArg::from_raw_parts(flags.clone(), n_cells),
                    offset as u32,
                    n,
                    dj[0],
                    dj[1],
                    dj[2],
                    cfg.nx,
                    cfg.ny,
                    cfg.nz,
                    cfg.lattice_code(),
                    fp16s_flag,
                    parity,
                );
            });
        }
        offset += n as usize;
    }
}

/// Launches [`level_mass_delta_kernel`] (coarse step `t_c`, fine step `t_f`).
#[allow(clippy::too_many_arguments)]
pub fn launch_level_mass_delta(
    client: &Client,
    ccfg: CoreLaunchCfg,
    fcfg: CoreLaunchCfg,
    t_c: u64,
    t_f: u64,
    fc: &Handle,
    ff: &Handle,
    flags_f: &Handle,
    list: &Handle,
    dm: &Handle,
    n: u32,
) {
    if n == 0 {
        return;
    }
    let q = ccfg.q();
    let (count, dim) = list_dispatch(n);
    unsafe {
        crate::dispatch_fp!(ccfg.fp16s, |F, fp16s_flag| {
            level_mass_delta_kernel::launch_unchecked::<F>(
                client,
                count,
                dim,
                BufferArg::from_raw_parts(fc.clone(), q * ccfg.cells()),
                BufferArg::from_raw_parts(ff.clone(), q * fcfg.cells()),
                BufferArg::from_raw_parts(flags_f.clone(), fcfg.cells()),
                BufferArg::from_raw_parts(list.clone(), 2 * n as usize),
                BufferArg::from_raw_parts(dm.clone(), n as usize),
                n,
                ccfg.nx,
                ccfg.ny,
                ccfg.nz,
                fcfg.nx,
                fcfg.ny,
                fcfg.nz,
                ccfg.lattice_code(),
                fp16s_flag,
                (t_c & 1) != 0,
                (t_f & 1) != 0,
            );
        });
    }
}

/// Launches [`level_mass_total_kernel`] (`corr` holds two floats: the last correction and its running sum; `app`
/// the `n_app` ring densities of the last correction; `nch` children per coarse cell).
#[allow(clippy::too_many_arguments)]
pub fn launch_level_mass_total(
    client: &Client,
    dm: &Handle,
    n_dm: u32,
    d_prev: &Handle,
    app: &Handle,
    n_app: u32,
    corr: &Handle,
    nch: u32,
) {
    if n_dm == 0 {
        return;
    }
    unsafe {
        level_mass_total_kernel::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(LEVEL_MASS_UNITS),
            BufferArg::from_raw_parts(dm.clone(), n_dm as usize),
            BufferArg::from_raw_parts(d_prev.clone(), 1),
            BufferArg::from_raw_parts(app.clone(), n_app.max(1) as usize),
            BufferArg::from_raw_parts(corr.clone(), 2),
            n_dm,
            n_app,
            1.0 / nch as f32,
        );
    }
}

/// Launches [`level_ring_fix_kernel`] on the level at its step `t_f` (`corr` as for [`level_mass_total_kernel`]).
#[allow(clippy::too_many_arguments)]
pub fn launch_level_ring_fix(
    client: &Client,
    fcfg: CoreLaunchCfg,
    t_f: u64,
    ff: &Handle,
    corr: &Handle,
    ring: &Handle,
    app: &Handle,
    n_ring: u32,
) {
    if n_ring == 0 {
        return;
    }
    let (count, dim) = list_dispatch(n_ring);
    unsafe {
        crate::dispatch_fp!(fcfg.fp16s, |F, fp16s_flag| {
            level_ring_fix_kernel::launch_unchecked::<F>(
                client,
                count,
                dim,
                BufferArg::from_raw_parts(ff.clone(), fcfg.q() * fcfg.cells()),
                BufferArg::from_raw_parts(corr.clone(), 2),
                BufferArg::from_raw_parts(ring.clone(), n_ring as usize),
                BufferArg::from_raw_parts(app.clone(), n_ring as usize),
                n_ring,
                fcfg.nx,
                fcfg.ny,
                fcfg.nz,
                fcfg.lattice_code(),
                fp16s_flag,
                (t_f & 1) != 0,
            );
        });
    }
}

/// Launches [`level_mass_sum_kernel`]: `out[0] = sign * sum(a[0..n))`.
pub fn launch_level_mass_sum(client: &Client, a: &Handle, n: u32, out: &Handle, sign: f32) {
    if n == 0 {
        return;
    }
    unsafe {
        level_mass_sum_kernel::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(LEVEL_MASS_UNITS),
            BufferArg::from_raw_parts(a.clone(), n as usize),
            BufferArg::from_raw_parts(out.clone(), 1),
            n,
            sign,
        );
    }
}
