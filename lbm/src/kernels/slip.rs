//! Free-slip (symmetry) lattice faces by specular reflection.
//!
//! The outermost cell layer of a `slip` face is a solid layer at rest, like a `wall` face, so that a population sent
//! into it comes back as by halfway bounce-back. After each collision the populations sent into that layer are
//! exchanged pairwise so that each comes back mirrored instead of reversed: the population that cell `M` sends along
//! `(t, +n)` (tangential part `t`, outward normal `n`) returns to `F = M + t` along `(t, -n)`, and the one that `F`
//! sends along `(-t, +n)` returns to `M` along `(-t, -n)`. This is specular reflection on the plane half a cell
//! outside the last fluid layer (Succi, *The Lattice Boltzmann Equation*, Oxford 2001, sec. 6.2; Krueger et al.,
//! *The Lattice Boltzmann Method*, Springer 2017, sec. 5.3.3): zero normal velocity and zero shear stress on that
//! plane. The exchange is a permutation of stored populations, so it conserves mass exactly; it keeps the tangential
//! momentum, and it maps an equilibrium with zero normal velocity onto itself, so a uniform stream parallel to the
//! face stays uniform. Populations along the normal (`t = 0`) are reflected onto themselves (bounce-back).
//!
//! Where slip faces meet, a population is reflected on each of them (see [`slip_pairs`]). A pair is exchanged only
//! when both cells are not solid (fluid, or far-field / inlet / outlet cells) and the cell between them is still the
//! solid face layer; otherwise the population is bounced back, for example next to an object cell. A population sent
//! into the layer of a `wall` face is bounced back. Neighbors wrap only across periodic axes.

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::flags::{CELL_SOLID, MASK_BOUNDARY};
use crate::kernels::core::{CoreLaunchCfg, esoteric_slot, lattice_cx, lattice_cy, lattice_cz, lattice_q};

/// `u32` entries per pair: cells `M`, `F`, their face-layer neighbors `GM`, `GF`, and the two stored-population
/// element indices for an even and for an odd collision step.
pub const SLIP_PAIR_STRIDE: usize = 8;

const SLIP_WORKGROUP: u32 = 128;
const SLIP_MAX_GROUPS: u32 = 32768;

/// Element index of the population that cell `n` stores along direction `i` in a collision with parity `parity`
/// (Esoteric Pull: odd directions go to the neighbor, even ones stay in the cell; the slot is the one of the next
/// parity). Neighbors wrap on every axis, as in the collision kernel.
fn stored_index(lattice: u32, n: [u32; 3], dims: [u32; 3], n_cells: usize, i: usize, parity: bool) -> usize {
    let c = [lattice_cx(lattice, i), lattice_cy(lattice, i), lattice_cz(lattice, i)];
    let mut p = n;
    if i % 2 == 1 {
        for a in 0..3 {
            p[a] = ((n[a] as i64 + c[a] as i64).rem_euclid(dims[a] as i64)) as u32;
        }
    }
    let cell = ((p[2] as usize * dims[1] as usize) + p[1] as usize) * dims[0] as usize + p[0] as usize;
    cell + esoteric_slot(i, !parity) * n_cells
}

/// Exchange pairs of the `slip` faces (`slip[f]` for the faces `x0 x1 y0 y1 z0 z1`), `SLIP_PAIR_STRIDE` entries
/// each. `walled[f]`: the face is a `wall` / `twall` (a population sent into its layer is bounced back); `periodic[a]`:
/// neighbors wrap on axis `a`.
///
/// A population that cell `M` sends along `c` into the layer of the slip faces of the axes `S` (the axes on which
/// `M + c` lies in a slip layer) is reflected on each of them: it arrives at `T = M + c` with the components on `S`
/// removed, along `c` with the components on `S` reversed. The population `T` sends back along the opposite of that
/// direction takes the same path to `M`, so the two are exchanged. With `S` covering all non-zero components of `c`
/// (a normal or, at an edge or corner, a doubly or triply reflected population) `T = M` and the pair is a
/// bounce-back. A population sent into a `wall` layer is not paired.
pub fn slip_pairs(cfg: CoreLaunchCfg, slip: [bool; 6], walled: [bool; 6], periodic: [bool; 3]) -> Vec<u32> {
    let lattice = cfg.lattice_code();
    let dims = [cfg.nx, cfg.ny, cfg.nz];
    let n_cells = cfg.cells();
    let q = lattice_q(lattice);
    let n_axes = if cfg.nz == 1 { 2 } else { 3 };
    let (sx, sy) = (dims[0] as usize, dims[1] as usize);
    let lin = |p: [u32; 3]| ((p[2] as usize * sy + p[1] as usize) * sx + p[0] as usize) as u32;
    let cvec = |i: usize| [lattice_cx(lattice, i), lattice_cy(lattice, i), lattice_cz(lattice, i)];
    let dir = |c: [i32; 3]| (0..q).find(|&i| cvec(i) == c);
    // cells next to a slip layer
    let mut cells = std::collections::BTreeSet::new();
    for f in 0..2 * n_axes {
        let a = f / 2;
        if !slip[f] || dims[a] < 3 {
            continue;
        }
        let row = if f % 2 == 0 { 1 } else { dims[a] - 2 };
        let (b, c) = ((a + 1) % 3, (a + 2) % 3);
        for vc in 0..dims[c] {
            for vb in 0..dims[b] {
                let mut m = [0_u32; 3];
                m[a] = row;
                m[b] = vb;
                m[c] = vc;
                // not a cell of a slip or wall layer of another axis (a far-field, inlet or outlet cell is kept)
                let layer = (0..n_axes).any(|ax| {
                    let side = if m[ax] == 0 {
                        2 * ax
                    } else if m[ax] == dims[ax] - 1 {
                        2 * ax + 1
                    } else {
                        return false;
                    };
                    !periodic[ax] && (slip[side] || walled[side])
                });
                if !layer {
                    cells.insert((m[2], m[1], m[0]));
                }
            }
        }
    }
    let mut out = Vec::new();
    for &(mz, my, mx) in &cells {
        let m = [mx, my, mz];
        for i in 1..q {
            let c = cvec(i);
            // the cell the population is sent into, and the axes of slip layers it lies in
            let mut g = [0_i64; 3];
            let mut s_axes = [false; 3];
            let mut into_wall = false;
            let mut outside = false;
            for a in 0..3 {
                let v = m[a] as i64 + c[a] as i64;
                let n = dims[a] as i64;
                g[a] = if periodic[a] { v.rem_euclid(n) } else { v };
                if !(0..n).contains(&g[a]) {
                    outside = true;
                    continue;
                }
                if a < n_axes && c[a] != 0 && !periodic[a] {
                    let side = if g[a] == 0 { Some(2 * a) } else if g[a] == n - 1 { Some(2 * a + 1) } else { None };
                    if let Some(f) = side {
                        if slip[f] {
                            s_axes[a] = true;
                        } else if walled[f] {
                            into_wall = true;
                        }
                    }
                }
            }
            if outside || into_wall || !s_axes.iter().any(|&v| v) {
                continue;
            }
            let mut t = m;
            let mut d = c;
            for a in 0..3 {
                if s_axes[a] {
                    d[a] = -c[a];
                } else {
                    t[a] = g[a] as u32;
                }
            }
            let back = [-d[0], -d[1], -d[2]];
            let Some(k2) = dir(back) else { continue };
            // one entry per unordered couple
            if (lin(t), k2) < (lin(m), i) {
                continue;
            }
            let gc = lin([g[0] as u32, g[1] as u32, g[2] as u32]);
            // the layer cell the population of `T` is sent into
            let mut back_cell = m;
            for a in 0..3 {
                if s_axes[a] {
                    back_cell[a] = g[a] as u32;
                }
            }
            out.extend([
                lin(m),
                lin(t),
                gc,
                lin(back_cell),
                stored_index(lattice, m, dims, n_cells, i, false) as u32,
                stored_index(lattice, t, dims, n_cells, k2, false) as u32,
                stored_index(lattice, m, dims, n_cells, i, true) as u32,
                stored_index(lattice, t, dims, n_cells, k2, true) as u32,
            ]);
        }
    }
    out
}

/// Exchanges the stored populations of each pair whose cells are not solid and whose face-layer neighbors are.
#[cube(launch_unchecked)]
pub fn slip_exchange_kernel<F: Float>(fi: &mut [F], flags: &[u32], pairs: &[u32], n_pairs: u32, stride: u32, odd: u32) {
    let mut p = ABSOLUTE_POS as u32;
    while p < n_pairs {
        let b = (p as usize) * comptime!(SLIP_PAIR_STRIDE);
        let solid = comptime!(CELL_SOLID);
        let mask = comptime!(MASK_BOUNDARY);
        let fm = flags[pairs[b] as usize] & mask;
        let ff = flags[pairs[b + 1usize] as usize] & mask;
        let gm = flags[pairs[b + 2usize] as usize] & mask;
        let gf = flags[pairs[b + 3usize] as usize] & mask;
        if fm != solid && ff != solid && gm == solid && gf == solid {
            let o = if odd != 0u32 { 2usize } else { 0usize };
            let ia = pairs[b + 4usize + o] as usize;
            let ib = pairs[b + 5usize + o] as usize;
            let va = fi[ia];
            fi[ia] = fi[ib];
            fi[ib] = va;
        }
        p += stride;
    }
}

/// Start-up fill: the lattice was seeded with the populations each cell sends out before the first step, the
/// solid face layer with those of a fluid at rest. Every population that a cell receives from the face layer in the
/// first step becomes the mirror image of what its partner sent (or its own, reversed, where the pair is not
/// exchanged), and the populations sent into the layer are exchanged as after a collision. `odd`: parity of the step
/// before the first one.
#[cube(launch_unchecked)]
pub fn slip_seed_kernel<F: Float>(fi: &mut [F], flags: &[u32], pairs: &[u32], n_pairs: u32, stride: u32, odd: u32) {
    let mut p = ABSOLUTE_POS as u32;
    while p < n_pairs {
        let b = (p as usize) * comptime!(SLIP_PAIR_STRIDE);
        let solid = comptime!(CELL_SOLID);
        let mask = comptime!(MASK_BOUNDARY);
        let fm = flags[pairs[b] as usize] & mask;
        let ff = flags[pairs[b + 1usize] as usize] & mask;
        let gm = flags[pairs[b + 2usize] as usize] & mask;
        let gf = flags[pairs[b + 3usize] as usize] & mask;
        let (o, on) = if odd != 0u32 { (2usize, 0usize) } else { (0usize, 2usize) };
        // sent into the layer in the step before the first one, and received from it in the first one
        let ia = pairs[b + 4usize + o] as usize;
        let ib = pairs[b + 5usize + o] as usize;
        let ja = pairs[b + 4usize + on] as usize;
        let jb = pairs[b + 5usize + on] as usize;
        let va = fi[ia];
        let vb = fi[ib];
        if fm != solid && ff != solid && gm == solid && gf == solid {
            fi[jb] = va;
            fi[ja] = vb;
            fi[ia] = vb;
            fi[ib] = va;
        } else {
            if fm != solid && gm == solid {
                fi[ja] = va;
            }
            if ff != solid && gf == solid {
                fi[jb] = vb;
            }
        }
        p += stride;
    }
}

/// Runs the start-up fill once after the lattice was seeded for step `t0`.
pub fn launch_slip_seed(
    client: &Client,
    cfg: CoreLaunchCfg,
    t0: u64,
    fi: &Handle,
    flags: &Handle,
    pairs: &Handle,
    n_pairs: u32,
) {
    if n_pairs == 0 {
        return;
    }
    let groups = n_pairs.div_ceil(SLIP_WORKGROUP).clamp(1, SLIP_MAX_GROUPS);
    let stride = groups * SLIP_WORKGROUP;
    let (q, n_cells) = (cfg.q(), cfg.cells());
    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F| {
            slip_seed_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(groups, 1, 1),
                CubeDim::new_1d(SLIP_WORKGROUP),
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(pairs.clone(), n_pairs as usize * SLIP_PAIR_STRIDE),
                n_pairs,
                stride,
                u32::from((t0.wrapping_add(1) & 1) != 0),
            );
        });
    }
}

/// Runs the exchange after the collision of step `t` (the parity of that step).
pub fn launch_slip_exchange(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    pairs: &Handle,
    n_pairs: u32,
) {
    if n_pairs == 0 {
        return;
    }
    let groups = n_pairs.div_ceil(SLIP_WORKGROUP).clamp(1, SLIP_MAX_GROUPS);
    let stride = groups * SLIP_WORKGROUP;
    let (q, n_cells) = (cfg.q(), cfg.cells());
    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F| {
            slip_exchange_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(groups, 1, 1),
                CubeDim::new_1d(SLIP_WORKGROUP),
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(pairs.clone(), n_pairs as usize * SLIP_PAIR_STRIDE),
                n_pairs,
                stride,
                u32::from((t & 1) != 0),
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::LatticeKind;

    fn cfg(lattice: LatticeKind, nx: u32, ny: u32, nz: u32) -> CoreLaunchCfg {
        CoreLaunchCfg { lattice, fp16s: false, les: false, nx, ny, nz, tau0: 0.8, f_vol: [0.0; 3], tau_b: 0.0 }
    }

    /// Asserts that no stored population belongs to two pairs (for one parity).
    fn assert_disjoint(p: &[u32], what: &str) {
        let n = p.len() / SLIP_PAIR_STRIDE;
        for o in [4, 6] {
            let mut idx: Vec<u32> = Vec::new();
            for k in 0..n {
                let (a, b) = (p[k * 8 + o], p[k * 8 + o + 1]);
                idx.push(a);
                if b != a {
                    idx.push(b);
                }
            }
            let len = idx.len();
            idx.sort_unstable();
            idx.dedup();
            assert_eq!(idx.len(), len, "{what}: an exchanged population appears in two pairs");
        }
    }

    #[test]
    fn pairs_are_disjoint_and_counted() {
        // per cell: the normal direction and the tangential couples (1 in 2D, 2 in D3Q19, 4 in D3Q27)
        for (lat, nz, per_pair) in [(LatticeKind::D2Q9, 1, 2), (LatticeKind::D3Q19, 6, 3), (LatticeKind::D3Q27, 6, 5)] {
            let c = cfg(lat, 8, 7, nz);
            let p = slip_pairs(c, [false, false, false, true, false, false], [false; 6], [true, false, true]);
            assert_eq!(p.len() / SLIP_PAIR_STRIDE, 8 * nz as usize * per_pair, "{lat:?}");
            assert_disjoint(&p, &format!("{lat:?}, one face"));
            // slip on y and z (edges), and slip with a wall
            let p = slip_pairs(c, [false, false, true, true, true, true], [false; 6], [true, false, false]);
            assert_disjoint(&p, &format!("{lat:?}, edges"));
            let walled = [false, false, false, false, true, true];
            let p = slip_pairs(c, [false, false, true, true, false, false], walled, [false; 3]);
            assert_disjoint(&p, &format!("{lat:?}, slip and wall"));
        }
    }
}
