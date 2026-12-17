//! Electromagnetic energy, co-energy, Maxwell Stress Tensor (MST), Arkkio air-gap torque,
//! Coulomb–Eggs virtual work, inductance matrices, and FE nodal Maxwell/Lorentz force extraction.
//!
//! All quantities are in SI units: energy [J], force [N], torque [N·m], inductance [H].

use super::NU0;
use super::axi::{AxiModel, AxiSolution};
use super::fem2d::{Fem2dModel, Fem2dSolution, edge1d_quad5, eval_tri_gp, tri3_quad, tri6_quad};
use crate::fe::{ElemShape, Mesh};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

/// Total force and torque summary from any extraction method.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EmLoad {
    /// Force vector `[Fx, Fy, Fz]` [N] (in 2D axi, `[0.0, 0.0, Fz]`).
    pub force: [f64; 3],
    /// Torque vector `[Tx, Ty, Tz]` [N·m] (in 2D planar, `[0.0, 0.0, Tz]`).
    pub torque: [f64; 3],
}

/// Evaluates stored energy $W$ and co-energy $W'$ [J] integrated only over elements in `regions`.
pub fn energy_in_regions_2d(model: &Fem2dModel, sol: &Fem2dSolution, regions: &[u32]) -> Result<(f64, f64), String> {
    let reg_set: HashSet<u32> = regions.iter().copied().collect();
    let q3 = tri3_quad();
    let q7 = tri6_quad();
    let qpts: &[(f64, f64, f64)] = if model.is_tri6 { &q7 } else { &q3 };
    let mut w_tot = 0.0;
    let mut wp_tot = 0.0;

    for (ei, elem) in model.elems.iter().enumerate() {
        let rid = model.mesh.elem_region_of(ei);
        if !reg_set.contains(&rid) {
            continue;
        }
        let prop = model.region_of(ei);
        let coords: Vec<[f64; 2]> = elem.iter().map(|&k| model.nodes[k]).collect();
        let m_vec = if let Some(pm) = &prop.mat.pm {
            let dir = model.elem_pm_dir[ei].or(prop.pm_dir).unwrap_or([0.0, 1.0]);
            let dl = dir[0].hypot(dir[1]).max(1e-12);
            let mm = pm.magnetization(prop.temp_c);
            Some((mm * dir[0] / dl, mm * dir[1] / dl, prop.mat.nu_pm().unwrap()))
        } else {
            None
        };
        for &(xi, eta, wq) in qpts {
            let (_, dn, _, detj) = eval_tri_gp(&coords, model.is_tri6, xi, eta)?;
            let wt = wq * detj * model.depth;
            let mut gx = 0.0;
            let mut gy = 0.0;
            for (a, &na) in elem.iter().enumerate() {
                gx += dn[a][0] * sol.az[na];
                gy += dn[a][1] * sol.az[na];
            }
            let bx = gy;
            let by = -gx;
            let b = bx.hypot(by);
            if let Some((mx, my, np)) = m_vec {
                let hx = np * bx - mx;
                let hy = np * by - my;
                let w_d = 0.5 * (hx * hx + hy * hy) / np;
                let wp_d = bx * hx + by * hy - w_d;
                w_tot += wt * w_d;
                wp_tot += wt * wp_d;
            } else {
                let w_d = prop.mat.bh.energy_density(b);
                let h = prop.mat.bh.h_of_b(b);
                let wp_d = prop.mat.bh.coenergy_density(h);
                w_tot += wt * w_d;
                wp_tot += wt * wp_d;
            }
        }
    }
    Ok((w_tot, wp_tot))
}

/// Evaluates Maxwell Stress Tensor (MST) force `[Fx, Fy, 0]` and torque `Tz` around `center`
/// along a circular air-gap contour of radius `radius` [m] sampled at `n_pts` points.
///
/// Uses vacuum $\nu_0$ on the air contour:
/// $$\mathbf{t} = \frac{1}{\mu_0}\left[(\mathbf{B}\cdot\mathbf{n})\,\mathbf{B} - \frac{1}{2}|\mathbf{B}|^2\,\mathbf{n}\right].$$
pub fn mst_circle_2d(
    model: &Fem2dModel,
    sol: &Fem2dSolution,
    center: [f64; 2],
    radius: f64,
    n_pts: usize,
) -> Result<EmLoad, String> {
    let n = n_pts.max(32);
    let dth = (2.0 * PI) / n as f64;
    let ds = radius * dth;
    let mut fx = 0.0;
    let mut fy = 0.0;
    let mut tz = 0.0;
    let mut hits = 0usize;

    for k in 0..n {
        let th = (k as f64 + 0.5) * dth;
        let (s, c) = th.sin_cos();
        let pt = [center[0] + radius * c, center[1] + radius * s];
        let Some(samp) = model.eval_field_at(sol, pt) else {
            continue;
        };
        hits += 1;
        let bx = samp.b[0];
        let by = samp.b[1];
        let b2 = bx * bx + by * by;
        let bn = bx * c + by * s;
        let tx = NU0 * (bn * bx - 0.5 * b2 * c);
        let ty = NU0 * (bn * by - 0.5 * b2 * s);
        let w = ds * model.depth;
        fx += w * tx;
        fy += w * ty;
        tz += w * (radius * c * ty - radius * s * tx);
    }
    if hits == 0 {
        return Err("MST circular contour lies entirely outside the 2D mesh".into());
    }
    Ok(EmLoad { force: [fx, fy, 0.0], torque: [0.0, 0.0, tz] })
}

/// Evaluates Maxwell Stress Tensor (MST) force & torque along an arbitrary 2D polyline contour
/// `pts` (outward normal is the right-hand normal `(dy, -dx)/len` for a CCW closed loop).
pub fn mst_polyline_2d(
    model: &Fem2dModel,
    sol: &Fem2dSolution,
    pts: &[[f64; 2]],
    center: [f64; 2],
    closed: bool,
    n_sub: usize,
) -> Result<EmLoad, String> {
    if pts.len() < 2 {
        return Err("MST contour needs at least 2 points".into());
    }
    let n_seg = if closed { pts.len() } else { pts.len() - 1 };
    let n_sub = n_sub.max(1);
    let gp = edge1d_quad5();
    let mut fx = 0.0;
    let mut fy = 0.0;
    let mut tz = 0.0;

    for i in 0..n_seg {
        let pa = pts[i];
        let pb = pts[(i + 1) % pts.len()];
        let dx = pb[0] - pa[0];
        let dy = pb[1] - pa[1];
        let len = dx.hypot(dy);
        if len <= 1e-24 {
            continue;
        }
        // Outward normal for CCW boundary: rotate tangent +90 deg clockwise = (dy, -dx)
        let nx = dy / len;
        let ny = -dx / len;
        let seg_l = len / n_sub as f64;
        for sub in 0..n_sub {
            let s0 = sub as f64 / n_sub as f64;
            let s1 = (sub + 1) as f64 / n_sub as f64;
            for &(tq, wq) in &gp {
                let s = s0 + tq * (s1 - s0);
                let pt = [pa[0] + s * dx, pa[1] + s * dy];
                let Some(samp) = model.eval_field_at(sol, pt) else {
                    continue;
                };
                let bx = samp.b[0];
                let by = samp.b[1];
                let b2 = bx * bx + by * by;
                let bn = bx * nx + by * ny;
                let tx = NU0 * (bn * bx - 0.5 * b2 * nx);
                let ty = NU0 * (bn * by - 0.5 * b2 * ny);
                let w = wq * seg_l * model.depth;
                fx += w * tx;
                fy += w * ty;
                tz += w * ((pt[0] - center[0]) * ty - (pt[1] - center[1]) * tx);
            }
        }
    }
    Ok(EmLoad { force: [fx, fy, 0.0], torque: [0.0, 0.0, tz] })
}

/// Evaluates axisymmetric Maxwell Stress Tensor axial force $F_z$ [N] along a meridional contour
/// `pts` (`[r, z]`, outward normal `(dz, -dr)/len` for CCW loop enclosing the body).
pub fn mst_polyline_axi(
    model: &AxiModel,
    sol: &AxiSolution,
    pts: &[[f64; 2]],
    closed: bool,
    n_sub: usize,
) -> Result<EmLoad, String> {
    if pts.len() < 2 {
        return Err("axisymmetric MST contour needs at least 2 points".into());
    }
    let n_seg = if closed { pts.len() } else { pts.len() - 1 };
    let n_sub = n_sub.max(1);
    let gp = edge1d_quad5();
    let two_pi = 2.0 * PI;
    let mut fz = 0.0;

    for i in 0..n_seg {
        let pa = pts[i];
        let pb = pts[(i + 1) % pts.len()];
        let dr = pb[0] - pa[0];
        let dz = pb[1] - pa[1];
        let len = dr.hypot(dz);
        if len <= 1e-24 {
            continue;
        }
        let nr = dz / len;
        let nz = -dr / len;
        let seg_l = len / n_sub as f64;
        for sub in 0..n_sub {
            let s0 = sub as f64 / n_sub as f64;
            let s1 = (sub + 1) as f64 / n_sub as f64;
            for &(tq, wq) in &gp {
                let s = s0 + tq * (s1 - s0);
                let pt = [pa[0] + s * dr, pa[1] + s * dz];
                if pt[0] <= 0.0 {
                    continue;
                }
                let Some(samp) = model.eval_field_at(sol, pt) else {
                    continue;
                };
                let br = samp.b[0];
                let bz = samp.b[1];
                let b2 = br * br + bz * bz;
                let bn = br * nr + bz * nz;
                let tz = NU0 * (bn * bz - 0.5 * b2 * nz);
                fz += wq * seg_l * two_pi * pt[0] * tz;
            }
        }
    }
    Ok(EmLoad { force: [0.0, 0.0, fz], torque: [0.0, 0.0, 0.0] })
}

/// Evaluates Arkkio's annular air-gap torque formula:
/// $$T_z = \text{sym\_mult} \cdot \frac{L_{\text{eff}}}{\mu_0 (r_{\text{out}} - r_{\text{in}})} \iint_{\Omega_{\text{gap}}} r\, B_r B_\theta\, d\Omega.$$
///
/// If `gap_regions` is `Some(regs)`, integrates over elements in those regions; otherwise integrates
/// over all elements whose centroid radius lies strictly in `(r_in, r_out)`.
pub fn arkkio_torque_2d(
    model: &Fem2dModel,
    sol: &Fem2dSolution,
    center: [f64; 2],
    r_in: f64,
    r_out: f64,
    gap_regions: Option<&[u32]>,
    sym_mult: f64,
) -> Result<f64, String> {
    let dr = r_out - r_in;
    if dr <= 0.0 {
        return Err("Arkkio air-gap requires r_out > r_in".into());
    }
    let reg_set: Option<HashSet<u32>> = gap_regions.map(|s| s.iter().copied().collect());
    let q3 = tri3_quad();
    let q7 = tri6_quad();
    let qpts: &[(f64, f64, f64)] = if model.is_tri6 { &q7 } else { &q3 };
    let mut tz = 0.0;

    for (ei, elem) in model.elems.iter().enumerate() {
        let cx = (model.nodes[elem[0]][0] + model.nodes[elem[1]][0] + model.nodes[elem[2]][0]) / 3.0;
        let cy = (model.nodes[elem[0]][1] + model.nodes[elem[1]][1] + model.nodes[elem[2]][1]) / 3.0;
        let rc = (cx - center[0]).hypot(cy - center[1]);
        let in_band = rc > r_in && rc < r_out;
        let include = match &reg_set {
            Some(rs) => in_band && rs.contains(&model.mesh.elem_region_of(ei)),
            None => in_band,
        };
        if !include {
            continue;
        }
        let coords: Vec<[f64; 2]> = elem.iter().map(|&k| model.nodes[k]).collect();
        for &(xi, eta, wq) in qpts {
            let (_, dn, xq, detj) = eval_tri_gp(&coords, model.is_tri6, xi, eta)?;
            let rx = xq[0] - center[0];
            let ry = xq[1] - center[1];
            let r = rx.hypot(ry);
            if r <= 1e-18 {
                continue;
            }
            let er_x = rx / r;
            let er_y = ry / r;
            let et_x = -er_y;
            let et_y = er_x;
            let mut gx = 0.0;
            let mut gy = 0.0;
            for (a, &na) in elem.iter().enumerate() {
                gx += dn[a][0] * sol.az[na];
                gy += dn[a][1] * sol.az[na];
            }
            let bx = gy;
            let by = -gx;
            let br = bx * er_x + by * er_y;
            let bt = bx * et_x + by * et_y;
            tz += wq * detj * r * br * bt;
        }
    }
    Ok(sym_mult * (model.depth * NU0 / dr) * tz)
}

/// Identifies all nodes belonging to `body_regions` and the immediate 1-element air-gap shell
/// surrounding those nodes.
pub fn body_and_air_layer(model: &Fem2dModel, body_regions: &[u32]) -> (HashSet<usize>, Vec<usize>) {
    let reg_set: HashSet<u32> = body_regions.iter().copied().collect();
    let mut body_nodes = HashSet::new();
    for (ei, elem) in model.elems.iter().enumerate() {
        if reg_set.contains(&model.mesh.elem_region_of(ei)) {
            for &n in elem {
                body_nodes.insert(n);
            }
        }
    }
    let mut layer = Vec::new();
    for (ei, elem) in model.elems.iter().enumerate() {
        if reg_set.contains(&model.mesh.elem_region_of(ei)) {
            continue;
        }
        if elem.iter().any(|n| body_nodes.contains(n)) {
            layer.push(ei);
        }
    }
    (body_nodes, layer)
}

/// Coulomb–Eggs virtual-work force `[Fx, Fy, 0]` and torque `Tz` around `center` on `body_regions`
/// in a 2D planar model.
pub fn virtual_work_2d(
    model: &Fem2dModel,
    sol: &Fem2dSolution,
    body_regions: &[u32],
    center: [f64; 2],
) -> Result<EmLoad, String> {
    let (body_nodes, layer) = body_and_air_layer(model, body_regions);
    if layer.is_empty() {
        return Err("virtual-work shell around body_regions is empty".into());
    }
    let q3 = tri3_quad();
    let q7 = tri6_quad();
    let qpts: &[(f64, f64, f64)] = if model.is_tri6 { &q7 } else { &q3 };

    let mut fx = 0.0;
    let mut fy = 0.0;
    let mut tz = 0.0;

    for &ei in &layer {
        let elem = &model.elems[ei];
        let prop = model.region_of(ei);
        let coords: Vec<[f64; 2]> = elem.iter().map(|&k| model.nodes[k]).collect();
        let nloc = elem.len();

        // Nodal virtual displacements on this element for Fx, Fy, Tz
        let mut vx_x = vec![0.0; nloc];
        let mut vy_y = vec![0.0; nloc];
        let mut v_rot = vec![[0.0; 2]; nloc];
        for (a, &na) in elem.iter().enumerate() {
            if body_nodes.contains(&na) {
                vx_x[a] = 1.0;
                vy_y[a] = 1.0;
                v_rot[a] = [-(model.nodes[na][1] - center[1]), model.nodes[na][0] - center[0]];
            }
        }

        for &(xi, eta, wq) in qpts {
            let (_, dn, _, detj) = eval_tri_gp(&coords, model.is_tri6, xi, eta)?;
            let wt = wq * detj * model.depth;
            let mut gx = 0.0;
            let mut gy = 0.0;
            for (a, &na) in elem.iter().enumerate() {
                gx += dn[a][0] * sol.az[na];
                gy += dn[a][1] * sol.az[na];
            }
            let b2 = gx * gx + gy * gy;
            let (nu, w_d) = if let Some(np) = prop.mat.nu_pm() {
                (np, 0.5 * np * b2)
            } else {
                (prop.mat.bh.eval_nu_dnu(b2).0, prop.mat.bh.energy_density(b2.sqrt()))
            };

            // Fx: v = (s_x, 0) => grad_v = [[ds_x/dx, ds_x/dy], [0, 0]], div_v = ds_x/dx
            let mut dsx_dx = 0.0;
            let mut dsx_dy = 0.0;
            let mut dsy_dx = 0.0;
            let mut dsy_dy = 0.0;
            let mut gr = [[0.0; 2]; 2];
            for a in 0..nloc {
                dsx_dx += vx_x[a] * dn[a][0];
                dsx_dy += vx_x[a] * dn[a][1];
                dsy_dx += vy_y[a] * dn[a][0];
                dsy_dy += vy_y[a] * dn[a][1];
                gr[0][0] += v_rot[a][0] * dn[a][0];
                gr[0][1] += v_rot[a][0] * dn[a][1];
                gr[1][0] += v_rot[a][1] * dn[a][0];
                gr[1][1] += v_rot[a][1] * dn[a][1];
            }
            fx += wt * (nu * (gx * (dsx_dx * gx + dsx_dy * gy)) - w_d * dsx_dx);
            fy += wt * (nu * (gy * (dsy_dx * gx + dsy_dy * gy)) - w_d * dsy_dy);
            let g_gr_g = gx * (gr[0][0] * gx + gr[0][1] * gy) + gy * (gr[1][0] * gx + gr[1][1] * gy);
            let div_rot = gr[0][0] + gr[1][1];
            tz += wt * (nu * g_gr_g - w_d * div_rot);
        }
    }

    Ok(EmLoad { force: [fx, fy, 0.0], torque: [0.0, 0.0, tz] })
}

/// Coulomb–Eggs virtual-work axial force $F_z$ [N] on `body_regions` in a 2D axisymmetric model.
pub fn virtual_work_axi_fz(model: &AxiModel, sol: &AxiSolution, body_regions: &[u32]) -> Result<f64, String> {
    let reg_set: HashSet<u32> = body_regions.iter().copied().collect();
    let mut body_nodes = HashSet::new();
    for (ei, elem) in model.elems.iter().enumerate() {
        if reg_set.contains(&model.mesh.elem_region_of(ei)) {
            for &n in elem {
                body_nodes.insert(n);
            }
        }
    }
    let mut layer = Vec::new();
    for (ei, elem) in model.elems.iter().enumerate() {
        if !reg_set.contains(&model.mesh.elem_region_of(ei)) && elem.iter().any(|n| body_nodes.contains(n)) {
            layer.push(ei);
        }
    }
    if layer.is_empty() {
        return Err("axisymmetric virtual-work shell around body_regions is empty".into());
    }

    let q3 = tri3_quad();
    let q7 = tri6_quad();
    let qpts: &[(f64, f64, f64)] = if model.is_tri6 { &q7 } else { &q3 };
    let two_pi = 2.0 * PI;
    let mut fz = 0.0;

    for &ei in &layer {
        let elem = &model.elems[ei];
        let coords: Vec<[f64; 2]> = elem.iter().map(|&k| model.nodes[k]).collect();
        let vz_flag: Vec<f64> = elem.iter().map(|n| if body_nodes.contains(n) { 1.0 } else { 0.0 }).collect();
        // Look up material from region
        let rid = model.mesh.elem_region_of(ei);
        let prop = model.regions.get(&rid);

        for &(xi, eta, wq) in qpts {
            let (_, dn, xq, detj) = eval_tri_gp(&coords, model.is_tri6, xi, eta)?;
            let rq = xq[0].max(1e-12);
            let mut gr = 0.0;
            let mut gz = 0.0;
            let mut dvz_dr = 0.0;
            let mut dvz_dz = 0.0;
            for (a, &na) in elem.iter().enumerate() {
                gr += dn[a][0] * sol.u[na];
                gz += dn[a][1] * sol.u[na];
                dvz_dr += vz_flag[a] * dn[a][0];
                dvz_dz += vz_flag[a] * dn[a][1];
            }
            let b2 = (gr * gr + gz * gz) / (rq * rq);
            let (nu, w_d) = if let Some(p) = prop {
                if let Some(np) = p.mat.nu_pm() {
                    (np, 0.5 * np * b2)
                } else {
                    (p.mat.bh.eval_nu_dnu(b2).0, p.mat.bh.energy_density(b2.sqrt()))
                }
            } else {
                (NU0, 0.5 * NU0 * b2)
            };
            // grad_v = [[0, 0], [dvz_dr, dvz_dz]], div_v = dvz_dz
            let g_gv_g = gz * (dvz_dr * gr + dvz_dz * gz);
            fz += wq * detj * two_pi * rq * ((nu / (rq * rq)) * g_gv_g - w_d * dvz_dz);
        }
    }
    Ok(fz)
}

/// Extracts nodal electromagnetic forces `[Fx, Fy, 0]` [N] on every mesh node in a 2D planar model:
/// * Volumetric Lorentz force $\mathbf{J} \times \mathbf{B} = (-J_z B_y, J_z B_x, 0)$ inside
///   conducting/winding elements;
/// * Nodal Maxwell virtual-work surface forces on boundary nodes of `body_regions` (sums exactly
///   to `virtual_work_2d`).
pub fn nodal_forces_2d(model: &Fem2dModel, sol: &Fem2dSolution, body_regions: &[u32]) -> Result<Vec<[f64; 3]>, String> {
    let mut fnodes = vec![[0.0; 3]; model.nodes.len()];
    let q3 = tri3_quad();
    let q7 = tri6_quad();
    let qpts: &[(f64, f64, f64)] = if model.is_tri6 { &q7 } else { &q3 };

    // 1. Volumetric Lorentz J x B force in current-carrying regions (only when no virtual-work air-layer encloses the body)
    let (body_nodes, layer) = body_and_air_layer(model, body_regions);
    let body_set: HashSet<u32> = body_regions.iter().copied().collect();
    if layer.is_empty() {
        for (ei, elem) in model.elems.iter().enumerate() {
            if !body_set.contains(&model.mesh.elem_region_of(ei)) {
                continue;
            }
            let jz = sol.elem_jz.get(ei).copied().unwrap_or(0.0);
            if jz.abs() <= 1e-12 {
                continue;
            }
            let coords: Vec<[f64; 2]> = elem.iter().map(|&k| model.nodes[k]).collect();
            for &(xi, eta, wq) in qpts {
                let (nv, dn, _, detj) = eval_tri_gp(&coords, model.is_tri6, xi, eta)?;
                let mut gx = 0.0;
                let mut gy = 0.0;
                for (a, &na) in elem.iter().enumerate() {
                    gx += dn[a][0] * sol.az[na];
                    gy += dn[a][1] * sol.az[na];
                }
                let bx = gy;
                let by = -gx;
                let lx = -jz * by;
                let ly = jz * bx;
                let wt = wq * detj * model.depth;
                for (a, &na) in elem.iter().enumerate() {
                    fnodes[na][0] += wt * nv[a] * lx;
                    fnodes[na][1] += wt * nv[a] * ly;
                }
            }
        }
    }

    // 2. Nodal Maxwell virtual-work forces on boundary of body_regions
    for &ei in &layer {
        let elem = &model.elems[ei];
        let prop = model.region_of(ei);
        let coords: Vec<[f64; 2]> = elem.iter().map(|&k| model.nodes[k]).collect();
        for &(xi, eta, wq) in qpts {
            let (_, dn, _, detj) = eval_tri_gp(&coords, model.is_tri6, xi, eta)?;
            let wt = wq * detj * model.depth;
            let mut gx = 0.0;
            let mut gy = 0.0;
            for (a, &na) in elem.iter().enumerate() {
                gx += dn[a][0] * sol.az[na];
                gy += dn[a][1] * sol.az[na];
            }
            let b2 = gx * gx + gy * gy;
            let (nu, w_d) = if let Some(np) = prop.mat.nu_pm() {
                (np, 0.5 * np * b2)
            } else {
                (prop.mat.bh.eval_nu_dnu(b2).0, prop.mat.bh.energy_density(b2.sqrt()))
            };
            for (a, &na) in elem.iter().enumerate() {
                if !body_nodes.contains(&na) {
                    continue;
                }
                let dnx = dn[a][0];
                let dny = dn[a][1];
                fnodes[na][0] += wt * (nu * gx * (dnx * gx + dny * gy) - w_d * dnx);
                fnodes[na][1] += wt * (nu * gy * (dnx * gx + dny * gy) - w_d * dny);
            }
        }
    }

    Ok(fnodes)
}

/// Extracts nodal electromagnetic forces `[Fr, 0, Fz]` [N] on every mesh node in an axisymmetric model.
pub fn nodal_forces_axi(model: &AxiModel, sol: &AxiSolution, body_regions: &[u32]) -> Result<Vec<[f64; 3]>, String> {
    let mut fnodes = vec![[0.0; 3]; model.nodes.len()];
    let q3 = tri3_quad();
    let q7 = tri6_quad();
    let qpts: &[(f64, f64, f64)] = if model.is_tri6 { &q7 } else { &q3 };
    let two_pi = 2.0 * PI;

    for (ei, elem) in model.elems.iter().enumerate() {
        let jphi = sol.elem_jphi.get(ei).copied().unwrap_or(0.0);
        if jphi.abs() <= 1e-12 {
            continue;
        }
        let coords: Vec<[f64; 2]> = elem.iter().map(|&k| model.nodes[k]).collect();
        for &(xi, eta, wq) in qpts {
            let (nv, dn, xq, detj) = eval_tri_gp(&coords, model.is_tri6, xi, eta)?;
            let rq = xq[0].max(1e-12);
            let mut gr = 0.0;
            let mut gz = 0.0;
            for (a, &na) in elem.iter().enumerate() {
                gr += dn[a][0] * sol.u[na];
                gz += dn[a][1] * sol.u[na];
            }
            let br = -gz / rq;
            let bz = gr / rq;
            // J x B = (0, J_phi, 0) x (Br, 0, Bz) = (J_phi Bz, 0, -J_phi Br)
            let fr = jphi * bz;
            let fz = -jphi * br;
            let wt = wq * detj * two_pi * rq;
            for (a, &na) in elem.iter().enumerate() {
                fnodes[na][0] += wt * nv[a] * fr;
                fnodes[na][2] += wt * nv[a] * fz;
            }
        }
    }

    let reg_set: HashSet<u32> = body_regions.iter().copied().collect();
    let mut body_nodes = HashSet::new();
    for (ei, elem) in model.elems.iter().enumerate() {
        if reg_set.contains(&model.mesh.elem_region_of(ei)) {
            for &n in elem {
                body_nodes.insert(n);
            }
        }
    }
    for (ei, elem) in model.elems.iter().enumerate() {
        let rid = model.mesh.elem_region_of(ei);
        if reg_set.contains(&rid) || !elem.iter().any(|n| body_nodes.contains(n)) {
            continue;
        }
        let prop = model.regions.get(&rid);
        let coords: Vec<[f64; 2]> = elem.iter().map(|&k| model.nodes[k]).collect();
        for &(xi, eta, wq) in qpts {
            let (nv, dn, xq, detj) = eval_tri_gp(&coords, model.is_tri6, xi, eta)?;
            let rq = xq[0].max(1e-12);
            let mut gr = 0.0;
            let mut gz = 0.0;
            for (a, &na) in elem.iter().enumerate() {
                gr += dn[a][0] * sol.u[na];
                gz += dn[a][1] * sol.u[na];
            }
            let b2 = (gr * gr + gz * gz) / (rq * rq);
            let (nu, w_d) = if let Some(p) = prop {
                if let Some(np) = p.mat.nu_pm() {
                    (np, 0.5 * np * b2)
                } else {
                    (p.mat.bh.eval_nu_dnu(b2).0, p.mat.bh.energy_density(b2.sqrt()))
                }
            } else {
                (NU0, 0.5 * NU0 * b2)
            };
            let wt = wq * detj * two_pi * rq;
            for (a, &na) in elem.iter().enumerate() {
                if !body_nodes.contains(&na) {
                    continue;
                }
                let dnr = dn[a][0];
                let dnz = dn[a][1];
                fnodes[na][0] +=
                    wt * ((nu / (rq * rq)) * gr * (dnr * gr + dnz * gz) + (nu * b2 - w_d) * (nv[a] / rq) - w_d * dnr);
                fnodes[na][2] += wt * ((nu / (rq * rq)) * gz * (dnr * gr + dnz * gz) - w_d * dnz);
            }
        }
    }
    Ok(fnodes)
}

/// Returns `true` if `body_regions` shares at least one tetrahedral facet with `air_regions`.
pub fn has_air_interface_3d(mesh: &Mesh, body_regions: &[u32], air_regions: &[u32]) -> bool {
    if body_regions.is_empty() || air_regions.is_empty() {
        return false;
    }
    let body_set: HashSet<u32> = body_regions.iter().copied().collect();
    let air_set: HashSet<u32> = air_regions.iter().copied().collect();
    let faces = ElemShape::Tet4.faces();
    let mut body_faces: HashSet<[u32; 3]> = HashSet::new();
    for (ei, e) in mesh.elems.iter().enumerate() {
        if e.len() < 4 || !body_set.contains(&mesh.elem_region_of(ei)) {
            continue;
        }
        for f in faces {
            let mut key = [e[f[0]], e[f[1]], e[f[2]]];
            key.sort_unstable();
            body_faces.insert(key);
        }
    }
    if body_faces.is_empty() {
        return false;
    }
    for (ei, e) in mesh.elems.iter().enumerate() {
        let rid = mesh.elem_region_of(ei);
        if e.len() < 4 || body_set.contains(&rid) || !air_set.contains(&rid) {
            continue;
        }
        for f in faces {
            let mut key = [e[f[0]], e[f[1]], e[f[2]]];
            key.sort_unstable();
            if body_faces.contains(&key) {
                return true;
            }
        }
    }
    false
}

/// Extracts nodal electromagnetic forces `[Fx, Fy, Fz]` [N] on every mesh node of a 3D Tet4/Tet10
/// domain for `body_regions`:
/// * Maxwell Stress Tensor surface tractions across interface facets shared with `air_regions`
///   (evaluating $\mathbf{B}$ strictly in the air element), split equally (`1/3` each) onto the
///   three facet vertices so the nodal sum matches the facet force and the nodal moment about any
///   point matches the facet-centroid moment identically;
/// * Volumetric Lorentz force $\mathbf{J} \times \mathbf{B}$ inside `body_regions` elements (when
///   `elem_je` is `Some` and no MST air-interface facets enclose `body_regions`), split equally
///   (`1/4` each) onto the four tetrahedral vertices so force and centroid moment match
///   `lorentz_force_and_torque` identically.
pub fn nodal_forces_3d(
    mesh: &Mesh,
    elem_b: &[[f64; 3]],
    elem_je: Option<&[[f64; 3]]>,
    body_regions: &[u32],
    air_regions: &[u32],
) -> Vec<[f64; 3]> {
    let mut fnodes = vec![[0.0; 3]; mesh.nodes.len()];
    let body_set: HashSet<u32> = body_regions.iter().copied().collect();
    let air_set: HashSet<u32> = air_regions.iter().copied().collect();

    let sub3 = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let add3 = |a: [f64; 3], b: [f64; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    let scale3 = |a: [f64; 3], s: f64| [a[0] * s, a[1] * s, a[2] * s];
    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross3 =
        |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let mst_traction = |b: [f64; 3], n_area: [f64; 3]| -> [f64; 3] {
        let bn = dot3(b, n_area);
        let b2 = dot3(b, b);
        [
            NU0 * (bn * b[0] - 0.5 * b2 * n_area[0]),
            NU0 * (bn * b[1] - 0.5 * b2 * n_area[1]),
            NU0 * (bn * b[2] - 0.5 * b2 * n_area[2]),
        ]
    };

    // 1. MST interface facet tractions (body vs air)
    let mut face_map: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
    let faces = ElemShape::Tet4.faces();
    for (ei, e) in mesh.elems.iter().enumerate() {
        if e.len() < 4 {
            continue;
        }
        for f in faces {
            let mut key = [e[f[0]], e[f[1]], e[f[2]]];
            key.sort_unstable();
            face_map.entry(key).or_default().push(ei);
        }
    }
    let elem_cen = |ei: usize| {
        let e = &mesh.elems[ei];
        scale3(
            add3(
                add3(mesh.nodes[e[0] as usize], mesh.nodes[e[1] as usize]),
                add3(mesh.nodes[e[2] as usize], mesh.nodes[e[3] as usize]),
            ),
            0.25,
        )
    };
    let mut n_mst_faces = 0usize;
    for (tri, list) in face_map {
        if list.len() != 2 {
            continue;
        }
        let r0 = mesh.elem_region_of(list[0]);
        let r1 = mesh.elem_region_of(list[1]);
        let (air_e, body_e) = if air_set.contains(&r0) && body_set.contains(&r1) {
            (list[0], list[1])
        } else if air_set.contains(&r1) && body_set.contains(&r0) {
            (list[1], list[0])
        } else {
            continue;
        };
        if air_e >= elem_b.len() {
            continue;
        }
        n_mst_faces += 1;
        let p0 = mesh.nodes[tri[0] as usize];
        let p1 = mesh.nodes[tri[1] as usize];
        let p2 = mesh.nodes[tri[2] as usize];
        let mut n_area = scale3(cross3(sub3(p1, p0), sub3(p2, p0)), 0.5);
        if dot3(n_area, sub3(elem_cen(air_e), elem_cen(body_e))) < 0.0 {
            n_area = scale3(n_area, -1.0);
        }
        let df3 = scale3(mst_traction(elem_b[air_e], n_area), 1.0 / 3.0);
        for &nd in &tri {
            let o = &mut fnodes[nd as usize];
            o[0] += df3[0];
            o[1] += df3[1];
            o[2] += df3[2];
        }
    }

    // 2. Volumetric Lorentz J x B inside body elements (only when no MST air-interface encloses the body)
    if n_mst_faces == 0
        && let Some(je) = elem_je
    {
        for (ei, e) in mesh.elems.iter().enumerate() {
            if !body_set.contains(&mesh.elem_region_of(ei)) || ei >= je.len() || ei >= elem_b.len() || e.len() < 4 {
                continue;
            }
            let p0 = mesh.nodes[e[0] as usize];
            let p1 = mesh.nodes[e[1] as usize];
            let p2 = mesh.nodes[e[2] as usize];
            let p3 = mesh.nodes[e[3] as usize];
            let vol = dot3(sub3(p1, p0), cross3(sub3(p2, p0), sub3(p3, p0))).abs() / 6.0;
            if vol <= 0.0 {
                continue;
            }
            let df4 = scale3(cross3(je[ei], elem_b[ei]), 0.25 * vol);
            for &nd in &e[..4] {
                let o = &mut fnodes[nd as usize];
                o[0] += df4[0];
                o[1] += df4[1];
                o[2] += df4[2];
            }
        }
    }

    fnodes
}

/// Convenience wrapper for 2D planar inductance matrix extraction.
pub fn inductance_matrix_2d(
    model: &mut Fem2dModel,
    sol: &Fem2dSolution,
    incremental: bool,
) -> Result<Vec<Vec<f64>>, String> {
    model.inductance_matrix(sol, incremental)
}

/// Convenience wrapper for 2D axisymmetric inductance matrix extraction.
pub fn inductance_matrix_axi(
    model: &mut AxiModel,
    sol: &AxiSolution,
    incremental: bool,
) -> Result<Vec<Vec<f64>>, String> {
    model.inductance_matrix(sol, incremental)
}
