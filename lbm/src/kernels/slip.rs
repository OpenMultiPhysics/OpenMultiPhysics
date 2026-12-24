//! Free-slip (symmetry) lattice faces by specular reflection.
//!
//! The outermost cell layer of a `slip` face is a solid layer at rest, like a `wall` face. Right after each collision
//! the populations sent into that layer are placed where the cells next to the layer read them in the next step,
//! mirrored instead of reversed: the population that cell `M` sends along `(t, +n)` (tangential part `t`, outward
//! normal `n`) arrives at `F = M + t` along `(t, -n)`, and the one that `F` sends along `(-t, +n)` arrives at `M` along
//! `(-t, -n)`. This is specular reflection on the plane half a cell outside the last fluid layer (Succi, *The Lattice
//! Boltzmann Equation*, Oxford 2001, sec. 6.2; Krueger et al., *The Lattice Boltzmann Method*, Springer 2017, sec.
//! 5.3.3): zero normal velocity and zero shear stress on that plane. A population takes one step from cell to cell
//! across the plane, as it does across the symmetry plane of the mirrored problem, so the lattice next to the face
//! evolves as that half of the mirrored lattice, transients included. The exchange copies stored populations
//! without arithmetic: it conserves mass exactly, keeps the tangential momentum and maps an equilibrium with zero
//! normal velocity onto itself, so a uniform stream parallel to the face stays uniform. Populations along the
//! normal (`t = 0`) are reflected onto themselves (bounce-back).
//!
//! Where slip faces meet, a population is reflected on each of them (see [`slip_pairs`]). A pair is exchanged only
//! when both cells are not solid (fluid, or far-field / inlet / outlet cells) and the layer cells the two populations
//! are sent into still belong to the face layer (`CELL_SLIP_LAYER`); where only one of them qualifies, its population
//! is bounced back within the step. Objects continue into the layer as their mirror images (see
//! `crate::host::objects::add_slip_images`): a population sent into such a cell meets the object there, with its
//! curved-wall link and its share of the object's force, and is not exchanged. A population sent into the layer of a
//! `wall` face is bounced back. Neighbors wrap only across periodic axes.

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::flags::{CELL_SLIP_LAYER, CELL_SOLID, MASK_BOUNDARY};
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

/// The pairs of `pairs` (as built by [`slip_pairs`], ordered by their first cell) with a cell, or a face-layer cell
/// they send into, among `changed`: those whose exchange a move of an object changes. Every cell of a pair lies within
/// one cell of its first cell, so only the pairs that start next to a changed cell are looked at.
pub fn slip_pairs_touching(pairs: &[u32], dims: [u32; 3], changed: &[u32]) -> Vec<u32> {
    let n_pairs = pairs.len() / SLIP_PAIR_STRIDE;
    let first = |p: usize| pairs[p * SLIP_PAIR_STRIDE];
    let (sx, sy, sz) = (dims[0] as i64, dims[1] as i64, dims[2] as i64);
    let reach_z = if sz > 1 { 1 } else { 0 };
    let mut hit = std::collections::BTreeSet::new();
    for &c in changed {
        let (cx, cy, cz) = (c as i64 % sx, (c as i64 / sx) % sy, c as i64 / (sx * sy));
        for dz in -reach_z..=reach_z {
            for dy in -1..=1_i64 {
                for dx in -1..=1_i64 {
                    let m = (((cz + dz).rem_euclid(sz) * sy + (cy + dy).rem_euclid(sy)) * sx + (cx + dx).rem_euclid(sx))
                        as u32;
                    let (mut lo, mut hi) = (0, n_pairs);
                    while lo < hi {
                        let mid = (lo + hi) / 2;
                        if first(mid) < m { lo = mid + 1 } else { hi = mid }
                    }
                    for p in lo..n_pairs {
                        if first(p) != m {
                            break;
                        }
                        if pairs[p * SLIP_PAIR_STRIDE..p * SLIP_PAIR_STRIDE + 4].contains(&c) {
                            hit.insert(p);
                        }
                    }
                }
            }
        }
    }
    let mut out = Vec::with_capacity(hit.len() * SLIP_PAIR_STRIDE);
    for p in hit {
        out.extend_from_slice(&pairs[p * SLIP_PAIR_STRIDE..(p + 1) * SLIP_PAIR_STRIDE]);
    }
    out
}

/// After the collision of a step with parity `odd`: each population of a pair that was sent into the layer is placed
/// where its partner cell reads it in the next step (one step, as across the symmetry plane of the mirrored problem);
/// where the pair is not exchanged, where the cell itself reads it (bounce-back). Reads the slots of this step's
/// stores and writes those of the next step's loads, which no pair shares, so the pairs run in any order.
#[cube(launch_unchecked)]
pub fn slip_exchange_kernel<F: Float>(fi: &mut [F], flags: &[u32], pairs: &[u32], n_pairs: u32, stride: u32, odd: u32) {
    let mut p = ABSOLUTE_POS as u32;
    while p < n_pairs {
        let b = (p as usize) * comptime!(SLIP_PAIR_STRIDE);
        let solid = comptime!(CELL_SOLID);
        let mask = comptime!(MASK_BOUNDARY);
        let layer = comptime!(CELL_SLIP_LAYER);
        let fm = flags[pairs[b] as usize] & mask;
        let ff = flags[pairs[b + 1usize] as usize] & mask;
        let gm = flags[pairs[b + 2usize] as usize] & layer;
        let gf = flags[pairs[b + 3usize] as usize] & layer;
        let (o, on) = if odd != 0u32 { (2usize, 0usize) } else { (0usize, 2usize) };
        // sent into the layer in this step, and received from it in the next one
        let ia = pairs[b + 4usize + o] as usize;
        let ib = pairs[b + 5usize + o] as usize;
        let ja = pairs[b + 4usize + on] as usize;
        let jb = pairs[b + 5usize + on] as usize;
        if fm != solid && ff != solid && gm != 0u32 && gf != 0u32 {
            fi[jb] = fi[ia];
            fi[ja] = fi[ib];
        } else {
            if fm != solid && gm != 0u32 {
                fi[ja] = fi[ia];
            }
            if ff != solid && gf != 0u32 {
                fi[jb] = fi[ib];
            }
        }
        p += stride;
    }
}

/// Runs the exchange after the collision of step `t` (the parity of that step). At `START`, called for the step
/// before the first one, it turns the populations seeded in the layer (those of a fluid at rest) into the mirror
/// images of what the adjacent cells were seeded to send.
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

    #[test]
    fn pairs_touching_cells() {
        let dims = [8, 7, 6];
        let c = cfg(LatticeKind::D3Q19, dims[0], dims[1], dims[2]);
        let p = slip_pairs(c, [false, false, true, true, true, true], [false; 6], [true, false, false]);
        let firsts: Vec<u32> = p.chunks_exact(SLIP_PAIR_STRIDE).map(|r| r[0]).collect();
        assert!(firsts.windows(2).all(|w| w[0] <= w[1]), "pairs not ordered by their first cell");
        let lin = |x: u32, y: u32, z: u32| (z * dims[1] + y) * dims[0] + x;
        // next to a face, in a face layer, at an edge of the layers, at the periodic seam, far from the faces
        for (cell, any) in [
            (lin(3, 1, 1), true),
            (lin(5, 0, 2), true),
            (lin(4, 0, 0), true),
            (lin(0, 1, 3), true),
            (lin(7, 5, 4), true),
            (lin(3, 3, 3), false),
        ] {
            let got = slip_pairs_touching(&p, dims, &[cell]);
            let want: Vec<u32> =
                p.chunks_exact(SLIP_PAIR_STRIDE).filter(|r| r[..4].contains(&cell)).flatten().copied().collect();
            assert_eq!(got, want, "pairs touching cell {cell}");
            assert_eq!(!got.is_empty(), any, "cell {cell}");
        }
    }
}
